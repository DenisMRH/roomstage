#!/usr/bin/env python3
"""Считает метрики на видимых поверхностях, отдельно проверяет масштаб и парные различия."""

import argparse
import csv
import logging
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from common import append, lines, read, run, sha256
from PIL import Image
from shapely.geometry import Polygon, shape
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation,
    AutoTokenizer,
    Mask2FormerForUniversalSegmentation,
    SiglipModel,
)

SEG = "facebook/mask2former-swin-base-ade-semantic"
ZOE = "Intel/zoedepth-nyu"
SIG = "google/siglip-base-patch16-224"
FURN = [
    7,
    10,
    15,
    17,
    19,
    22,
    23,
    24,
    27,
    28,
    30,
    31,
    33,
    35,
    36,
    39,
    44,
    57,
    62,
    64,
    66,
    69,
    75,
    82,
    85,
    89,
    97,
    99,
    110,
    117,
    131,
    132,
    134,
    135,
    143,
]
LABEL = [23, 7, 15]
TEXT = [
    "a realistic photograph of a room interior",
    "a computer generated 3d rendering of a room interior",
]
SURF = {"wall": (0, 2), "floor": (3, 1), "window": (8, 4), "door": (14, 5)}
yy, xx = np.indices((512, 512))
FIT = (xx // 16 + yy // 16) % 2 == 0
log = logging.getLogger("measure")


def dump(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def getimg(p):
    with Image.open(p) as im:
        return im.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)


def widen(m, k):
    return (
        cv2.dilate(
            m.astype("uint8"),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k * 2 + 1, k * 2 + 1)),
        )
        > 0
    )


def edge(m):
    return (
        cv2.morphologyEx(
            m.astype("uint8"), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)
        )
        > 0
    )


def boundary(a, b, v):
    a = edge(a) & v
    b = edge(b) & v
    if not a.any():
        return None
    if not b.any():
        return 0.0
    p = widen(a, 5)[b].mean()
    r = widen(b, 5)[a].mean()
    return 2 * p * r / (p + r) if p + r else 0.0


def mean(xs):
    vals = [t for t in xs if t is not None and np.isfinite(t)]
    return float(np.mean(vals)) if vals else None


def structure(sx, sy, layout, gt, d, v):
    res = {
        k: boundary(sx == q, sy == q, v) if (layout == z).any() else None
        for k, (q, z) in SURF.items()
    }
    res["f1"] = mean(res.values())
    valid = v & (gt > 0) & (d > 0) & np.isfinite(d)
    fit = valid & FIT
    val = valid & ~FIT
    ok = min(fit.sum(), val.sum()) >= 128
    scale = np.median(gt[fit] / d[fit]) if ok else 1.0
    res.update(
        absrel=float(np.mean(np.abs(scale * d[val] - gt[val]) / gt[val]))
        if ok
        else None,
        scale=float(scale),
        pixels=int(val.sum()),
        visible=float(v.mean()),
    )
    return res


def extent(mask, depth, r):
    # Скрытая задняя грань может занизить оценку размера.
    cam = r["camera"]
    inner = cv2.erode(mask.astype("uint8"), np.ones((7, 7), np.uint8))
    j, i = np.nonzero((inner > 0) & (depth > 0))
    if len(i) < 350:
        return None
    ray = np.column_stack(
        ((i - cam["cx"]) / cam["fx"], (j - cam["cy"]) / cam["fx"], np.ones(len(i)))
    )
    xyz = (
        np.array(cam["eye"])
        + (ray @ np.array(cam["camera_to_world"]).T) * depth[j, i, None]
    )
    cloud = xyz[:, [0, 2]]
    radius = np.linalg.norm(cloud - np.median(cloud, axis=0), axis=1)
    cloud = cloud[radius <= np.percentile(radius, 98)].astype("f")
    rect = cv2.minAreaRect(cloud)
    box = Polygon(cv2.boxPoints(rect))
    floor = shape(r["floor"]).buffer(0.02)
    size = max(rect[1])
    if size <= 0.05:
        return None
    height = float(np.percentile(xyz[:, 1], 98) - r["floor_y"])
    return (
        float(size),
        int(floor.covers(box)),
        float(max(0, 1 - floor.intersection(box).area / max(1e-6, box.area))),
        height,
        int(floor.covers(box.buffer(0.075 * size))),
        list(box.exterior.coords),
    )


def component(sem, task):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(
        (sem == LABEL[task]).astype("uint8")
    )
    if n < 2:
        return np.zeros_like(sem, dtype=bool)
    return lab == (int(stats[1:, -1].argmax()) + 1)


def sizebox(a):
    return max(a["size_m"][0], a["size_m"][2])


def ranges(data):
    stats = defaultdict(list)
    for r in lines(data / "train.jsonl"):
        stats[r["task"]].append(sizebox(r["anchor"]))
    return {k: np.percentile(v, [5, 50, 95]).tolist() for k, v in stats.items()}


def measure(r, x, im, ref, res, layout, gt, ranges, shared=None, truth=None, edit=None):
    sx = ref[0]
    sem, z, photo = res
    domain = layout > 0
    v = domain & ~widen(np.isin(sem, FURN), 6)
    diff = cv2.absdiff(np.asarray(x), np.asarray(im))
    anchor = sem == LABEL[r["task"]]
    changed = float((anchor & (diff.mean(2) > 12)).mean())
    base = structure(sx, sem, layout, gt, z, v)
    common = structure(sx, sem, layout, gt, z, shared) if shared is not None else base
    hit = int(changed >= 0.02)
    joint = int(
        hit
        and (base["f1"] or 0) >= 0.85
        and base["absrel"] is not None
        and base["absrel"] <= 0.1
        and base["visible"] >= 0.3
    )
    comp = component(sem, r["task"])
    dim = extent(comp, z * base["scale"], r) if base["absrel"] is not None else None
    lo, _, hi = ranges[r["task"]]
    src = structure(sx, sx, layout, gt, ref[1], v)
    scale_x = src["scale"]
    delta = (
        mean(
            [
                np.mean(
                    np.abs(z[v] * base["scale"] - ref[1][v] * scale_x)
                    / np.maximum(ref[1][v] * scale_x, 0.05)
                )
            ]
        )
        if v.any()
        else None
    )
    inside = edit & v if edit is not None else v
    o = dict(
        **base,
        success=hit,
        strict=int(0.035 <= anchor.mean() <= 0.55),
        fraction=changed,
        joint=joint,
        photo=float(photo),
        common_f1=common["f1"],
        common_absrel=common["absrel"],
        common_visible=common["visible"],
        depth_shift=delta,
        edit_mae=float(diff[inside].mean()) if inside.any() else None,
        mae=float(diff[v].mean()) if v.any() else None,
        estimated_m=None,
        inside_floor=None,
        spill=None,
        plausible=None,
        true_m=None,
        matched=None,
        ape=None,
        oracle_ape=None,
        height_m=None,
        buffer_inside=None,
        true_height_m=None,
        height_ape=None,
    )
    if dim is not None:
        o.update(
            estimated_m=dim[0],
            inside_floor=dim[1],
            spill=dim[2],
            plausible=int(lo <= dim[0] <= hi),
            height_m=dim[3],
            buffer_inside=dim[4],
        )
    if truth is not None:
        true = sizebox(r["anchor"])
        iou = (comp & truth[0]).sum() / max(1, (comp | truth[0]).sum())
        oracle = extent(truth[0], truth[1], r)
        height = r["anchor"]["size_m"][1]
        o.update(
            true_m=true,
            true_height_m=height,
            height_ape=abs(dim[3] / height - 1)
            if dim is not None and iou >= 0.5
            else None,
            matched=int(iou >= 0.5 and dim is not None),
            ape=abs(dim[0] / true - 1) if dim is not None and iou >= 0.5 else None,
            oracle_ape=abs(oracle[0] / true - 1) if oracle else None,
        )
    return o


class Instruments:
    def __init__(self, w):
        self.seg, self.zoe, self.sig = [
            cls.from_pretrained(w / m, local_files_only=True, use_safetensors=True)
            .eval()
            .cuda()
            for m, cls in zip(
                [SEG, ZOE, SIG],
                [
                    Mask2FormerForUniversalSegmentation,
                    AutoModelForDepthEstimation,
                    SiglipModel,
                ],
            )
        ]
        self.pre = [
            AutoImageProcessor.from_pretrained(
                w / m, use_fast=False, local_files_only=True
            )
            for m in (SEG, ZOE, SIG)
        ]
        self.ids = AutoTokenizer.from_pretrained(
            w / SIG, use_fast=True, local_files_only=True
        )(
            TEXT, padding="max_length", max_length=64, return_tensors="pt"
        ).input_ids.cuda()

    @torch.inference_mode()
    def batch(self, images):
        def px(i, **kw):
            return self.pre[i](
                images=images, return_tensors="pt", **kw
            ).pixel_values.cuda()

        seg = self.pre[0].post_process_semantic_segmentation(
            self.seg(pixel_values=px(0)), target_sizes=[(512, 512)] * len(images)
        )
        depth = self.zoe(pixel_values=px(1, do_pad=False)).predicted_depth
        z = torch.nn.functional.interpolate(
            depth[:, None], (512, 512), mode="bilinear", align_corners=False
        )[:, 0]
        v = self.sig(input_ids=self.ids, pixel_values=px(2)).logits_per_image
        assert torch.isfinite(z).all() and z.min() > 0 and torch.isfinite(v).all()
        return list(
            zip(
                [s.cpu().numpy().astype("uint8") for s in seg],
                z.cpu().numpy(),
                (v[:, 0] - v[:, 1]).cpu().tolist(),
            )
        )

    def all(self, ims):
        return [
            obs for j in range(0, len(ims), 6) for obs in self.batch(ims[j : j + 6])
        ]


def process(args, meta):
    data = args.data
    out = args.output_dir
    folder = out / "_system"
    split = args.split
    rows = lines(data / (split + ".jsonl"))
    m = read(data / "_system/manifest.json")
    assert (
        m["status"] == "verified"
        and sha256(data / (split + ".jsonl")) == m["splits"][split]["index"]
    )
    assert sha256(data / "train.jsonl") == m["splits"]["train"]["index"]
    ref_range = ranges(data)
    meta.update(ranges_m=ref_range, sources=m["splits"][split], text=TEXT, runs={})
    jobs = defaultdict(list)
    for run_dir in args.runs:
        system = run_dir / "_system"
        info = read(system / "manifest.json")
        assert (
            info["status"] == "verified"
            and info["index"] == m["splits"][split]["x_index"]
        )
        assert info["records"] == sha256(system / "records.jsonl")
        meta["runs"][run_dir.name] = sha256(system / "manifest.json")
        for j in lines(system / "records.jsonl"):
            key = (j["id"], j["repeat"])
            assert not any(k["mode"] == j["mode"] for k in jobs[key])
            j["root"] = run_dir
            jobs[key].append(j)
    tools = Instruments(args.weights)
    scores = []
    rawscores = []
    for ri, r in enumerate(rows):
        if ri % args.shards != args.shard:
            continue
        base = data / split / r["id"]

        def path(k, base=base, r=r):
            f = base / (k + ".png")
            assert sha256(f) == r["sha"][k]
            return str(f)

        x = getimg(path("x"))
        layout = cv2.imread(path("layout_x"), -1)
        gt = cv2.imread(path("depth_x"), -1).astype("f") / 1000
        head = dict(id=r["id"], task=r["task"])
        if split == "calibration":
            y = getimg(path("y"))
            ref, obs = tools.all([x, y])
            truth = (
                cv2.imread(path("anchor"), -1) > 0,
                cv2.imread(path("depth_y"), -1).astype("f") / 1000,
            )
            row = measure(r, x, y, ref, obs, layout, gt, ref_range, truth=truth)
            scores.append(
                dict(
                    **head,
                    mode="Y",
                    **row,
                    x_absrel=structure(ref[0], ref[0], layout, gt, ref[1], gt > 0)[
                        "absrel"
                    ],
                )
            )
        else:
            ref = tools.all([x])[0]
            for rep in range(args.repeats):
                items = jobs[r["id"], rep]
                assert {i["mode"] for i in items} == set(args.modes), r["id"]
                assert (
                    len({i["seed"] for i in items})
                    == len({i["mask_hash"] for i in items})
                    == 1
                )
                images = []
                raw = []
                for j in items:
                    f = j["root"] / j["path"]
                    assert sha256(f) == j["sha"] and j["x_hash"] == r["sha"]["x"]
                    images.append(getimg(f))
                    q = j["root"] / "_system/raw" / f.name
                    assert sha256(q) == j["raw_hash"]
                    if args.raw:
                        raw.append(getimg(q))
                mask = items[0]["root"] / "_system/masks" / (r["id"] + ".png")
                assert sha256(mask) == items[0]["mask_hash"]
                edit = cv2.imread(str(mask), 0) > 0
                for im in images:
                    assert np.array_equal(np.array(im)[~edit], np.array(x)[~edit])
                for seq, buffer in [(images, scores), (raw, rawscores)]:
                    if not seq:
                        continue
                    results = tools.all(seq)
                    shared = layout > 0
                    for j, obs in zip(items, results):
                        if j["mode"] != "A0":
                            shared &= ~widen(np.isin(obs[0], FURN), 6)
                    for j, im, obs in zip(items, seq, results):
                        row = measure(
                            r,
                            x,
                            im,
                            ref,
                            obs,
                            layout,
                            gt,
                            ref_range,
                            shared=shared,
                            edit=edit,
                        )
                        if (
                            buffer is scores
                            and row["estimated_m"] is not None
                            and rep == 0
                        ):
                            d = extent(
                                component(obs[0], r["task"]), obs[1] * row["scale"], r
                            )
                            append(
                                folder / "footprints.jsonl",
                                dict(
                                    **head,
                                    repeat=rep,
                                    mode=j["mode"],
                                    footprint=d[-1],
                                    floor=r["floor"],
                                    height=d[3],
                                    size=d[0],
                                ),
                            )
                        buffer.append(
                            dict(
                                **head,
                                repeat=rep,
                                mode=j["mode"],
                                seed=j["seed"],
                                abstain=j["abstain"],
                                mask=float(edit.mean()),
                                seconds=j["seconds"],
                                sha=j["sha"] if buffer is scores else j["raw_hash"],
                                **row,
                            )
                        )
        if ri % 5 == 0:
            log.info(
                "Обработано до комнаты %d/%d, оценок %d", ri + 1, len(rows), len(scores)
            )
    assert len(scores) > 0
    dump(out / "metrics.csv", scores)
    if rawscores:
        dump(out / "raw.csv", rawscores)
    meta.update(
        records=len(scores),
        hash=sha256(out / "metrics.csv"),
        raw_records=len(rawscores),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument(
        "--split", choices=["calibration", "validation", "tune", "test"], required=True
    )
    cli.add_argument("--runs", nargs="*", type=Path, default=[])
    cli.add_argument("--modes", nargs="+", default=["A0", "A", "B", "C", "D"])
    cli.add_argument("--repeats", type=int, default=1)
    cli.add_argument("--shards", type=int, default=1)
    cli.add_argument("--shard", type=int, default=0)
    cli.add_argument("--raw", action="store_true")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    with run(args, __file__, __doc__) as meta:
        process(args, meta)
