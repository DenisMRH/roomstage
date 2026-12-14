#!/usr/bin/env python3
"""Проверяет полноту тестовой серии и пересчитывает метрики по квартирам без доступа к GPU."""

import argparse
import csv
import hashlib
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from common import read, run, sha256

MODES = ["A0", "A", "B", "C", "D"]
METRICS = [
    "f1",
    "absrel",
    "success",
    "strict",
    "joint",
    "photo",
    "common_f1",
    "common_absrel",
    "visible",
    "abstain",
    "floor",
    "wall",
    "window",
    "door",
    "depth_shift",
    "mae",
    "edit_mae",
    "estimated_m",
    "plausible",
    "inside_floor",
    "buffer_inside",
    "seconds",
]


def read_csv(p):
    with open(p, encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p, rows):
    with open(p, "w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def num(v):
    return float(v) if v not in (None, "", "nan") else np.nan


def mean(values):
    a = np.array(list(values), float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else np.nan


def check(rows):
    assert len(rows) == 2000
    index = defaultdict(dict)
    tasks = {}
    for r in rows:
        k = r["id"]
        j = int(r["repeat"])
        mode = r["mode"]
        assert mode in MODES and 0 <= j < 4 and (j, mode) not in index[k]
        assert int(r["seed"]) == int(
            hashlib.sha256(f"interior-v1|{k}|0|{j}".encode()).hexdigest()[:8], 16
        )
        assert tasks.setdefault(k, r["task"]) == r["task"]
        assert len(r["sha"]) == 64
        assert bool(int(r["joint"])) == (
            int(r["success"]) == 1
            and num(r["f1"]) >= 0.85
            and num(r["absrel"]) <= 0.10
            and num(r["visible"]) >= 0.3
        )
        assert int(r["success"]) == int(num(r["fraction"]) >= 0.02)
        assert not int(r["abstain"]) or not int(r["success"])
        index[k][j, mode] = r
    assert len(index) == 100 and all(
        len(a) == 20 and len({v["mask"] for v in a.values()}) == 1
        for a in index.values()
    )
    assert [list(tasks.values()).count(str(k)) for k in range(3)] == [48, 34, 18]
    return index


def calc(rows, replicates=5000):
    data = check(rows)
    keys = sorted(data)
    summaries = []
    diffs = []
    rng = np.random.default_rng(20261214)
    draw = rng.integers(0, len(keys), size=(replicates, len(keys)))
    for m in MODES:
        obj = dict(mode=m, n=400, rooms=len(keys))
        for metric in METRICS:
            v = [mean(num(data[k][i, m][metric]) for i in range(4)) for k in keys]
            obj[metric] = mean(v)
            obj["n_" + metric] = int(np.isfinite(v).sum())
        summaries.append(obj)
    for a, b in [("D", "A"), ("A", "A0"), ("B", "A"), ("C", "A")]:
        for metric in METRICS:
            # Сравниваем только повторы с измерениями в обоих режимах.
            d = np.array(
                [
                    mean(
                        num(data[k][i, a][metric]) - num(data[k][i, b][metric])
                        for i in range(4)
                    )
                    for k in keys
                ]
            )
            if not np.isfinite(d).any():
                continue
            sampled = d[draw]
            n = np.isfinite(sampled).sum(1)
            lo, hi = np.quantile(
                np.nansum(sampled, axis=1)[n > 0] / n[n > 0], [0.025, 0.975]
            )
            diffs.append(
                dict(
                    a=a,
                    b=b,
                    metric=metric,
                    n=int(np.isfinite(d).sum()),
                    delta=mean(d),
                    low=lo,
                    high=hi,
                )
            )
    return summaries, diffs


def bytask(rows):
    result = []
    for mode in MODES:
        for task in range(3):
            r = [a for a in rows if a["mode"] == mode and int(a["task"]) == task]
            result.append(
                dict(
                    mode=mode,
                    task=task,
                    rooms=len(r) // 4,
                    n_attempts=len(r),
                    measured=sum(math.isfinite(num(t["estimated_m"])) for t in r),
                    **{
                        k: mean(num(a[k]) for a in r)
                        for k in [
                            "success",
                            "strict",
                            "joint",
                            "photo",
                            "f1",
                            "absrel",
                            "estimated_m",
                            "height_m",
                            "plausible",
                            "inside_floor",
                            "buffer_inside",
                        ]
                    },
                )
            )
    return result


def main(args, meta):
    root = args.output_dir
    if args.shards:
        for d in args.shards:
            assert read(d / "_system/manifest.json")["status"] == "verified"
            assert (
                sha256(d / "metrics.csv") == read(d / "_system/manifest.json")["hash"]
            )
    for suffix in ["test", "raw"]:
        sources = (
            [
                d / ("metrics.csv" if suffix == "test" else "raw.csv")
                for d in args.shards
            ]
            if args.shards
            else [args.results / (suffix + ".csv")]
        )
        meta[suffix] = [sha256(s) for s in sources]
        rows = [r for s in sources for r in read_csv(s)]
        rows.sort(key=lambda r: (r["id"], int(r["repeat"]), MODES.index(r["mode"])))
        summary, delta = calc(rows)
        if args.shards:
            write_csv(root / (suffix + ".csv"), rows)
        write_csv(root / (suffix + "_summary.csv"), summary)
        write_csv(root / (suffix + "_contrasts.csv"), delta)
        if suffix == "test":
            write_csv(root / "categories.csv", bytask(rows))
        print(suffix)
        for obj in summary:
            print(
                obj["mode"],
                *(
                    f"{f}={obj[f]:.4f}"
                    for f in ["success", "strict", "f1", "absrel", "joint", "photo"]
                ),
            )
    meta["outputs"] = {p.name: sha256(p) for p in root.glob("*.csv")}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--shards", type=Path, nargs="*")
    a = p.parse_args()
    with run(a, __file__, __doc__) as meta:
        main(a, meta)
