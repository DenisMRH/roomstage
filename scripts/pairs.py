#!/usr/bin/env python3
"""Собирает пары пустых и меблированных комнат из 3D-FRONT на CPU."""

from __future__ import annotations

import functools
import io
import multiprocessing
import os
import zipfile

import cv2
import numpy as np
import orjson
import shapely
import trimesh
from embreex import rtcore_scene
from embreex.mesh_construction import TriangleMesh
from scipy.spatial.transform import Rotation

SIZE = 512


def worker_init(archives, dest):
    """Каждый процесс открывает собственные файловые дескрипторы ZIP."""
    global FRONT, FILES, INFO, DEST, TEXTURES
    cv2.setNumThreads(1)
    if hasattr(os, "sched_getaffinity"):
        allowed = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(
            0,
            {
                allowed[
                    (multiprocessing.current_process()._identity or (os.getpid(),))[0]
                    % len(allowed)
                ]
            },
        )
    DEST = dest
    FRONT = zipfile.ZipFile(archives / "3D-FRONT.zip")
    FILES, INFO, TEXTURES = {}, {}, {}
    for path in sorted(archives.glob("3D-*.zip")):
        if path.name == "3D-FRONT.zip":
            continue
        z = zipfile.ZipFile(path)
        for name in z.namelist():
            if "__MACOSX" in name or name.endswith("/"):
                continue
            parts = name.split("/")
            if parts[-1] == "model_info.json":
                for item in orjson.loads(z.read(name)):
                    INFO[item["model_id"]] = item.get("category") or ""
            if len(parts) < 2:
                continue
            if "FRONT-texture" in path.name:
                if parts[-1].lower().endswith((".png", ".jpg", ".jpeg")):
                    TEXTURES[parts[-2]] = z, name
            else:
                FILES[parts[-2], parts[-1]] = z, name


def read_image(src):
    z, name = src
    image = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Повреждённая текстура " + name)
    h, w = image.shape[:2]
    if max(h, w) > 1024:
        factor = 1024 / max(h, w)
        image = cv2.resize(
            image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA
        )
    return image


@functools.lru_cache(64)
def texture(jid, model):
    source = FILES.get((jid, "texture.png")) if model else TEXTURES.get(jid)
    return read_image(source) if source else None


@functools.lru_cache(24)
def model_data(jid):
    z, name = FILES[jid, "raw_model.obj"]
    mesh = trimesh.load(
        io.BytesIO(z.read(name)),
        file_type="obj",
        force="mesh",
        process=False,
        skip_materials=True,
    )
    verts = np.asarray(mesh.vertices, dtype="f")
    uv = getattr(mesh.visual, "uv", None)
    if uv is None or len(uv) != len(verts) or not np.isfinite(uv).all():
        raise ValueError("Нет UV " + jid)
    return verts, np.asarray(mesh.faces, dtype=np.int32), np.asarray(uv, dtype="f")


def array(vals, cols):
    return np.asarray(vals, dtype="f").reshape(-1, cols)


def transform(verts, child):
    rot = Rotation.from_quat(child["rot"]).as_matrix().astype("f")
    pos = np.array(child["pos"], "f")
    return (verts * np.asarray(child["scale"], "f")) @ rot.T + pos, rot


def structure_kind(kind):
    kind = kind.lower()
    if "window" in kind:
        return 4
    if "door" in kind or kind == "hole":
        return 5
    if kind == "floor":
        return 1
    if "ceiling" in kind:
        return 3
    if "wall" in kind:
        return 2
    return 6


class Geometry:
    """Треугольники, координаты текстур и класс или идентификатор экземпляра."""

    def __init__(self):
        self.tris, self.uv, self.group, self.material = [], [], [], []

    def add(self, vertices, faces, uv, label, key, color):
        if len(faces) == 0:
            return
        self.tris.append(vertices[faces])
        self.uv.append(uv[faces])
        self.group.append(np.full(len(faces), len(self.material), np.int32))
        self.material.append((label, key, color))

    def build(self):
        self.scene = rtcore_scene.EmbreeScene()
        self.group = np.concatenate(self.group)
        self.uv = np.concatenate(self.uv)
        self.labels = np.array([x[0] for x in self.material], np.uint16)[self.group]
        tris = np.concatenate(self.tris)
        self.tris = TriangleMesh(self.scene, tris)

    def albedo(self, hit, mask):
        pix = np.flatnonzero(mask)
        tri = hit["primID"][pix]
        mat = self.group[tri]
        uv = self.uv[tri]
        coord = (
            uv[:, 0]
            + (uv[:, 1] - uv[:, 0]) * hit["u"][pix, None]
            + (uv[:, 2] - uv[:, 0]) * hit["v"][pix, None]
        )
        result = np.empty((len(tri), 3), np.uint8)
        order = np.argsort(mat, kind="stable")
        off = 0
        for group, count in enumerate(np.bincount(mat)):
            if not count:
                continue
            idx = order[off : off + count]
            off += count
            _, key, color = self.material[group]
            image = texture(*key) if key else None
            if image is None:
                result[idx] = color
            else:
                h, w = image.shape[:2]
                xy = (coord[idx] * (w, -h)).astype("f")
                for j in range(0, len(idx), 30000):
                    result[idx[j : j + 30000]] = cv2.remap(
                        image,
                        xy[j : j + 30000, None, :],
                        None,
                        cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_WRAP,
                    )[:, 0]
        return result


def building(d):
    geo = Geometry()
    mat = {m["uid"]: m for m in d["material"]}
    children = {c["ref"]: c for r in d["scene"]["room"] for c in r["children"]}
    floors = {}
    for m in d["mesh"]:
        kind = m.get("type", "").strip()
        if kind in (
            "Cabinet",
            "Front",
            "Back",
            "CustomizedPersonalizedModel",
        ) or not m.get("faces"):
            continue
        verts = array(m["xyz"], 3)
        if m["uid"] in children:
            verts, _ = transform(verts, children[m["uid"]])
        faces = np.asarray(m["faces"], np.int32).reshape(-1, 3)
        label = structure_kind(kind)
        if label == 1:
            floors[m["uid"]] = verts[faces]
        uv = array(m.get("uv") or [], 2)
        if len(uv) != len(verts):
            uv = verts[:, [0, 2]]
        material = mat.get(m.get("material"), {})
        jid = material.get("jid")
        if jid not in TEXTURES and material.get("texture"):
            jid = material["texture"].split("/")[-2]
        key = (jid, False) if jid in TEXTURES and not material.get("useColor") else None
        color = (material.get("color") or [236, 233, 228])[:3][::-1]
        if label == 1 and not key and min(color) > 230:
            color = [163, 183, 198]
        if material.get("UVTransform"):
            trans = array(material["UVTransform"], 3)
            uv = uv @ trans[:2, :2] + trans[2, :2]
        geo.add(verts, faces, uv, label, key, color)
    geo.build()
    return geo, floors


def furniture(children, items):
    geo = Geometry()
    boxes = []
    for child in children:
        obj = items.get(child["ref"])
        if not obj:
            continue
        jid = obj["jid"]
        title = (obj.get("title") or "").lower()
        category = INFO.get(jid) or obj.get("category") or title
        if title.startswith(("door/", "window/", "build element/")):
            continue
        if (
            not obj.get("valid")
            or (jid, "raw_model.obj") not in FILES
            or (jid, "texture.png") not in FILES
        ):
            continue
        try:
            verts, faces, uv = model_data(jid)
        except (ValueError, KeyError, IndexError):
            continue
        v, rot = transform(verts, child)
        dims = np.ptp(verts, axis=0) * np.abs(child["scale"])
        if not np.isfinite(v).all() or max(dims) > 5.8 or max(dims) < 0.07:
            continue
        center = (verts.max(0) + verts.min(0)) * 0.5
        center = transform(center, child)[0]
        instance = len(boxes) + 1
        boxes.append(
            dict(
                instance=instance,
                jid=jid,
                category=category,
                title=title,
                center_m=center.tolist(),
                size_m=dims.tolist(),
                local_to_world=rot.tolist(),
                low_m=v.min(0).tolist(),
                high_m=v.max(0).tolist(),
            )
        )
        geo.add(v, faces, uv, instance, (jid, True), [133, 156, 177])
    if len(boxes) < 3:
        return None, []
    geo.build()
    return geo, boxes


def unit(x):
    return x / np.maximum(1e-8, np.linalg.norm(x, axis=-1, keepdims=True))


@functools.lru_cache(4)
def grid(n):
    rng = (np.arange(n, dtype="f") + 0.5 - n / 2) * (SIZE / n)
    return np.stack(np.meshgrid(rng, rng), axis=-1).reshape(-1, 2)


def rays(cam, n):
    rot = np.array(cam["camera_to_world"], "f")
    direction = grid(n) @ (rot[:, :2].T / cam["fx"]) + rot[:, 2]
    eye = np.full_like(direction, cam["eye"])
    return eye, direction


def trace(walls, objects, cam, n):
    eye, direction = rays(cam, n)
    a, b = [g.scene.run(eye, direction, output=1) for g in (walls, objects)]
    valid = (a["primID"] >= 0) & (a["tfar"] < 60)
    change = (b["primID"] >= 0) & (b["tfar"] < 60) & (b["tfar"] + 0.0005 < a["tfar"])
    z = np.where(valid, a["tfar"], 0)
    depth = np.where(change, b["tfar"], z)
    ids = np.where(change, objects.labels[b["primID"]], 0).astype(np.uint16)
    classes = np.where(valid, walls.labels[a["primID"]], 0).astype(np.uint8)
    return eye, direction, a, b, z, depth, ids, classes


def floor_polygon(room, floors):
    tris = [floors[c["ref"]] for c in room["children"] if c["ref"] in floors]
    if not tris:
        return None
    xyz = np.concatenate(tris)
    height = np.median(xyz[:, :, 1])
    polygons = shapely.polygons(xyz[:, :, [0, 2]])
    floor = shapely.union_all(
        polygons[shapely.area(polygons) > 1e-6], grid_size=0.001
    ).buffer(0)
    if floor.geom_type == "MultiPolygon":
        floor = max(floor.geoms, key=lambda x: x.area)
    if floor.is_empty or not 7 <= floor.area <= 85:
        return None
    return floor, float(height)


def lighting(walls, objects, points, normal, valid, lamp, seed):
    """Мягкая видимость полусферы и протяжённого источника под потолком."""
    rng = np.random.default_rng(seed)
    idx = np.arange(SIZE * SIZE).reshape(SIZE, SIZE)[::2, ::2].ravel()
    ok = valid[idx]
    p, n = points[idx[ok]], normal[idx[ok]]
    origin = p + 0.003 * n

    def dist(d):
        hits = walls.scene.run(origin, d, output=1)["tfar"]
        if objects is not None:
            np.minimum(hits, objects.scene.run(origin, d, output=1)["tfar"], out=hits)
        return hits

    ao = np.zeros(len(p), "f")
    sun = np.zeros_like(ao)
    for i in range(16):
        v = unit(n + unit(rng.standard_normal(n.shape, dtype="f")))
        ao += np.minimum(dist(v) / 0.95, 1)
        if i < 8:
            light = lamp + (rng.random(p.shape, dtype="f") - 0.5) * np.array(
                [1.65, 0.04, 1.65], "f"
            )
            d = light - origin
            sun += (
                (dist(d) > 0.998)
                * np.maximum((unit(d) * n).sum(1), 0)
                / (1 + 0.055 * (d * d).sum(1))
            )
    a = np.ones(len(idx), "f")
    a[ok] = (
        0.36
        + 0.465 * ao / 16
        + 0.36 * sun / 8
        + 0.07 * np.clip(n[:, 1], -1, 1)
        + 0.05 * np.clip(n[:, 0] * 0.4 + n[:, 2], -1, 1)
    )
    smoothed = cv2.bilateralFilter(a.reshape(SIZE // 2, SIZE // 2), 9, 0.19, 3.8)
    smoothed = cv2.bilateralFilter(smoothed, 11, 0.065, 4.0)
    return cv2.resize(smoothed, (SIZE, SIZE)).reshape(-1, 1)


def render(walls, objects, cam, lamp, seed):
    eye, direction, a, b, dx, dy, ids, classes = trace(walls, objects, cam, SIZE)
    changed = ids > 0
    valid = dx > 0
    if not 0.075 <= changed.mean() <= 0.56 or np.mean(~valid) > 0.25:
        return
    base = np.full((SIZE * SIZE, 3), [255, 247, 233], dtype=np.uint8)
    base[valid] = walls.albedo(a, valid)
    normal = unit(a["Ng"])
    normal[(normal * direction).sum(1) > 0] *= -1

    def shade(depth, visible, geo):
        coeff = lighting(
            walls, geo, eye + direction * depth[:, None], normal, visible, lamp, seed
        )
        color = base.astype("f") * coeff
        color[~visible] = base[~visible]
        return np.clip(color, 0, 255).astype(np.uint8).reshape(SIZE, SIZE, 3)

    empty = shade(dx, valid, None)
    base[changed] = objects.albedo(b, changed)
    normal[changed] = unit(b["Ng"][changed])
    normal[(normal * direction).sum(1) > 0] *= -1
    full = shade(dy, dy > 0, objects)
    if (
        empty.std() < 14
        or full.std() < 17
        or np.abs(full.astype("f") - empty).reshape(-1, 3)[changed].mean() < 19
    ):
        return
    gray = cv2.cvtColor(empty, cv2.COLOR_BGR2GRAY)
    edge = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.1), 30, 85)
    if np.count_nonzero(edge) < 100:
        return
    return {
        "x": empty,
        "y": full,
        "canny_x": edge,
        "depth_x": np.rint(dx * 1000).reshape(SIZE, SIZE).astype(np.uint16),
        "depth_y": np.rint(dy * 1000).reshape(SIZE, SIZE).astype(np.uint16),
        "layout_x": classes.reshape(SIZE, SIZE),
        "instances_y": ids.reshape(SIZE, SIZE),
        "mask_y": changed.reshape(SIZE, SIZE).astype(np.uint8) * 255,
    }
