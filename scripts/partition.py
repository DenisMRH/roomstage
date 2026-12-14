#!/usr/bin/env python3
"""Отделяет дополнительную серию S от A0 и A–D, не меняя сами PNG и общую область сравнения."""

import argparse
import os
import shutil
from pathlib import Path

from common import append, lines, read, run, save, sha256


def link(source, dest):
    if dest.exists():
        assert sha256(dest) == sha256(source)
        return
    try:
        os.link(source, dest)
    except OSError:
        shutil.copyfile(source, dest)


def partition(args, meta):
    out = args.output_dir
    roots = {k: out / k for k in ("primary", "schedule")}
    seen = set()
    index = None
    groups = {}
    for p in roots.values():
        for folder in ("images", "_system/raw", "_system/masks"):
            (p / folder).mkdir(parents=True)
    meta["sources"] = {}
    for d in args.runs:
        tmp = d / "_system"
        full = read(tmp / "manifest.json")
        meta["sources"][d.name] = sha256(tmp / "manifest.json")
        assert full["status"] == "verified" and full["records"] == sha256(
            tmp / "records.jsonl"
        )
        assert not index or index == full["index"]
        index = full["index"]
        for r in lines(tmp / "records.jsonl"):
            k = r["id"], r["repeat"]
            assert (*k, r["mode"]) not in seen
            seen.add((*k, r["mode"]))
            assert groups.setdefault(k, (r["seed"], r["mask_hash"], r["x_hash"])) == (
                r["seed"],
                r["mask_hash"],
                r["x_hash"],
            )
            assert r["mode"] in ["A0", "A", "B", "C", "D", "S"]
            p = roots["schedule" if r["mode"] == "S" else "primary"]
            f = Path(r["path"])
            assert f.parts == ("images", f.name)
            assert (
                sha256(d / f) == r["sha"]
                and sha256(tmp / "raw" / f.name) == r["raw_hash"]
            )
            mp = tmp / "masks" / (r["id"] + ".png")
            assert sha256(mp) == r["mask_hash"]
            link(d / f, p / f)
            link(tmp / "raw" / f.name, p / "_system/raw" / f.name)
            link(mp, p / "_system/masks" / mp.name)
            append(p / "_system/records.jsonl", r)
    assert len(seen) == len(groups) * 6 and groups
    meta["groups"] = len(groups)
    meta["index"] = index
    for p in roots.values():
        save(
            p / "_system/manifest.json",
            dict(
                purpose=__doc__,
                status="verified",
                index=index,
                records=sha256(p / "_system/records.jsonl"),
                sources=meta["sources"],
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument("--output-dir", required=True, type=Path)
    a = p.parse_args()
    with run(a, __file__, __doc__) as meta:
        partition(a, meta)
