#!/usr/bin/env python3
"""Создаёт пары X и Y с одной камерой и известным главным предметом из архива 3D-FRONT."""

import argparse
import gzip
import json
import logging
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import orjson
import pairs as p
from common import digest, run, save, sha256


def render(job):
    try:
        src = orjson.loads(p.FRONT.read(job["source"]))
        room = next(r for r in src["scene"]["room"] if r["instanceid"] == job["room"])
        walls, floors = p.building(src)
        floor, h = p.floor_polygon(room, floors)
        items = {i["uid"]: i for i in src["furniture"]}
        objects, boxes = p.furniture(room["children"], items)
        cam = job["cam"]
        *_, ids, classes = p.trace(walls, objects, cam, 96)
        ctr = np.bincount(ids, minlength=len(boxes) + 1)
        a = max(
            (b for b in boxes if b["jid"] == job["anchor"]),
            key=lambda b: ctr[b["instance"]],
        )
        close = [
            ("coffee table", "tea table", "side table"),
            ("nightstand",),
            ("dining chair",),
        ][job["task"]]
        group = [
            b
            for b in boxes
            if b["instance"] == a["instance"]
            or (
                any(w in b["category"].lower() for w in close)
                and np.linalg.norm(np.subtract(a["center_m"], b["center_m"])) < 2.25
            )
        ]
        keep = [b["instance"] for b in group]
        mat = (
            np.stack([classes, np.isin(ids, keep), ids == a["instance"]], -1)
            .reshape(96, 96, 3)
            .astype("uint8")
        )
        if digest(cv2.imencode(".png", mat)[1]) != job["sha256"]:
            return "projection"
        if PLANS:
            return mat
        obj = p.Geometry()
        for b in group:
            verts, faces, uv = p.model_data(b["jid"])
            v = verts - (verts.min(0) + verts.max(0)) * 0.5
            scale = np.asarray(b["size_m"]) / np.maximum(np.ptp(verts, axis=0), 1e-8)
            v = (v * scale) @ np.asarray(b["local_to_world"]).T + b["center_m"]
            obj.add(
                v.astype("f"),
                faces,
                uv,
                b["instance"],
                (b["jid"], True),
                [133, 156, 177],
            )
        obj.build()
        lamp = np.array([floor.centroid.x, h + 2.48, floor.centroid.y], "f")
        img = p.render(walls, obj, cam, lamp, int(job["sha256"][:8], 16))
        if not img:
            return "render"
        y = img["y"]
        z = (img["instances_y"] == a["instance"]).astype("uint8")
        m = img["mask_y"] > 0
        if (
            not 0.08 < m.mean() < 0.48
            or z.mean() < 0.042
            or np.mean(m & (img["layout_x"] == 1)) < 0.022
        ):
            return "area"
        if z[[0, -1], :].sum() + z[:, [0, -1]].sum() > 125:
            return "cut"
        if (
            np.mean(y[z > 0].max(-1) < 22) > 0.45
            or np.mean(y[z > 0].min(-1) > 245) > 0.55
        ):
            return "exposure"
        if (img["depth_x"][~m] != img["depth_y"][~m]).any():
            raise AssertionError("depth")
        rough = np.zeros_like(z)
        for b in group:
            pts = cv2.findNonZero((img["instances_y"] == b["instance"]).astype("uint8"))
            if pts is not None:
                cv2.fillConvexPoly(rough, cv2.convexHull(pts), 255)
        radius = 18 + int(job["sha256"][:4], 16) % 28
        rough = cv2.dilate(
            rough, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
        )
        if not np.all(rough[m]) or (rough > 0).mean() > 0.68:
            return "coverage"
        img.update(rough=rough, anchor=z * 255)
        folder = p.DEST / "_system/candidates" / job["house"]
        folder.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for k in (
            "x",
            "y",
            "anchor",
            "rough",
            "mask_y",
            "layout_x",
            "depth_x",
            "depth_y",
        ):
            f = folder / (k + ".png")
            assert cv2.imwrite(str(f), img[k])
            hashes[k] = sha256(f)
        return dict(
            id=job["house"],
            task=job["task"],
            camera=cam,
            area=float(m.mean()),
            sha=hashes,
            opening=[int((img["layout_x"] == k).sum()) for k in (4, 5)],
            floor_y=h,
            floor=p.shapely.geometry.mapping(floor),
            anchor=a,
            group=group,
            signature=job["signature"],
            source_hash=job["sha256"],
        )
    except (
        ValueError,
        KeyError,
        IndexError,
        StopIteration,
        TypeError,
        p.shapely.errors.GEOSException,
    ) as e:
        return type(e).__name__


def init(archives, dest, plans):
    global PLANS
    PLANS = plans
    p.worker_init(archives, dest)


def produce(args, meta):
    out = args.output_dir
    cfg = json.loads((args.recipe / "archives.json").read_text())
    for a in cfg:
        path = args.archives / a["path"]
        assert path.stat().st_size == a["size"] and sha256(path) == a["sha256"]
    meta.update(archives=cfg, recipe={}, renderer=sha256(Path(p.__file__)), splits={})
    all_ids = set()
    all_signatures = set()
    images = set()
    mode = args.maps
    cv2.setNumThreads(1)
    for name, n in [("train", 1536), ("validation", 120), ("test", 100)]:
        f = args.recipe / (name + ".jsonl.gz")
        meta["recipe"][name] = sha256(f)
        with gzip.open(f, "rb") as stream:
            jobs = [orjson.loads(x) for x in stream]
        if not mode:
            by = {}
            for j in sorted(
                jobs, key=lambda r: digest(("rgb-v3" + r["sha256"]).encode())
            ):
                by.setdefault(j["house"], j)
            jobs = list(by.values())
        rows = []
        stats = Counter()
        with ProcessPoolExecutor(
            args.workers, initializer=init, initargs=(args.archives, out, mode)
        ) as pool:
            chunk = args.workers * 3
            for start in range(0, len(jobs), chunk):
                group = jobs[start : start + chunk]
                for j, rec in zip(group, pool.map(render, group)):
                    if mode:
                        assert isinstance(rec, np.ndarray), rec
                        path = out / j["file"]
                        path.parent.mkdir(parents=True, exist_ok=True)
                        assert (
                            cv2.imwrite(str(path), rec) and sha256(path) == j["sha256"]
                        )
                        rows.append(j)
                    elif isinstance(rec, str):
                        stats[rec] += 1
                    elif len(rows) < n:
                        if any(rec["sha"][k] in images for k in ["x", "y"]):
                            stats["duplicate"] += 1
                            continue
                        src = out / "_system/candidates" / rec["id"]
                        dest = out / name / rec["id"]
                        dest.parent.mkdir(exist_ok=True)
                        src.rename(dest)
                        images.update([rec["sha"][k] for k in ["x", "y"]])
                        rows.append(rec)
                logging.info(
                    "%s %d / %d, пропуски %s",
                    name,
                    len(rows),
                    len(jobs) if mode else n,
                    stats,
                )
                if not mode and len(rows) >= n:
                    break
        assert len(rows) == (len(jobs) if mode else n), (name, len(rows), stats)
        ids = {r["house" if mode else "id"] for r in rows}
        signatures = {r["signature"] for r in rows}
        assert not ids & all_ids and not signatures & all_signatures
        all_ids.update(ids)
        all_signatures.update(signatures)
        subsets = {name: rows}
        if not mode and name == "validation":
            subsets = {
                "calibration": rows[:48],
                "validation": rows[48:90],
                "tune": rows[90:],
            }
        for sub, subset in subsets.items():
            if not mode and sub != name:
                (out / sub).mkdir()
                for r in subset:
                    (out / name / r["id"]).rename(out / sub / r["id"])
            index = out / (sub + ".jsonl")
            index.write_bytes(b"".join(orjson.dumps(r) + b"\n" for r in subset))
            if not mode:
                for r in subset:
                    for k, h in r["sha"].items():
                        path = out / sub / r["id"] / (k + ".png")
                        assert sha256(path) == h
                        mat = cv2.imread(str(path), -1)
                        assert mat.shape[:2] == (512, 512)
                        assert mat.dtype == (
                            np.uint16 if k.startswith("depth") else np.uint8
                        )
                write = [
                    dict(
                        id=r["id"],
                        task=r["task"],
                        x=str(Path(sub) / r["id"] / "x.png"),
                        sha=r["sha"]["x"],
                    )
                    for r in subset
                ]
                save(out / (sub + "_x.json"), write)
            meta["splits"][sub] = dict(
                n=len(subset),
                tasks=dict(Counter(str(r["task"]) for r in subset)),
                index=sha256(index),
                x_index=None if mode else sha256(out / (sub + "_x.json")),
                skipped_source=dict(stats),
            )
    if not mode:
        tiles = []
        ordered = sorted(
            [orjson.loads(s) for s in (out / "train.jsonl").read_bytes().splitlines()],
            key=lambda r: r["area"],
        )
        for r in [ordered[0], ordered[-1]] + random.Random(629).sample(ordered, 10):
            fs = out / "train" / r["id"]
            tiles.append(
                np.hstack(
                    [
                        cv2.resize(cv2.imread(str(fs / (k + ".png"))), (194, 194))
                        for k in ["x", "y", "rough"]
                    ]
                )
            )
        assert cv2.imwrite(
            str(out / "train.jpg"),
            np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)]),
        )
    meta.update(disjoint=True, unique_rgb=len(images), apartments=len(all_ids))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archives", type=Path, required=True)
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--recipe", type=Path, default=Path("config/scenes"))
    cli.add_argument("--workers", type=int, default=16)
    cli.add_argument("--maps", action="store_true")
    args = cli.parse_args()
    with run(args, __file__, __doc__) as meta:
        produce(args, meta)
