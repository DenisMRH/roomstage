#!/usr/bin/env python3
"""Проверяет первичные таблицы, воспроизводимость выбора и оценку дополнительных вариантов S и CLIP."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from common import lines, read, run, sha256
from summary import bytask, calc, check, mean, num, read_csv, write_csv


def interval(values):
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    means = np.random.default_rng(20261214).choice(a, size=(5000, len(a))).mean(1)
    return [float(a.mean()), *map(float, np.percentile(means, [2.5, 97.5]))]


def supplement(main, extra, selected, ranks):
    index = check(main)
    by = {(k, j, m): v for k, d in index.items() for (j, m), v in d.items()}
    assert len(extra) == 400 and len(selected) == 100 and len(ranks) == 800
    for row in extra:
        k, j = row["id"], int(row["repeat"])
        assert row["mode"] == "S" and (k, j, "S") not in by
        assert (
            by[k, j, "A"]["seed"] == row["seed"]
            and by[k, j, "A"]["mask"] == row["mask"]
        )
        by[k, j, "S"] = row
    rank = {}
    best = {}
    for r in ranks:
        key = (r["id"], int(r["repeat"]), r["mode"])
        assert (
            key not in rank and r["mode"] in ("A0", "S") and r["sha"] == by[key]["sha"]
        )
        rank[key] = float(r["utility"])
    for r in selected:
        k = r["id"]
        key = k, int(r["repeat"]), r["mode"]
        assert k not in best and by[key]["sha"] == r["sha"]
        assert rank[key] == max(rank[k, j, m] for j in range(4) for m in ("A0", "S"))
        best[k] = key
    assert index.keys() == best.keys()
    fields = ["success", "strict", "joint", "photo", "absrel", "f1", "visible"]
    out = []
    for metric in fields:
        pairs = []
        for k in sorted(index):
            a0, a, s = [
                mean(num(by[k, i, m][metric]) for i in range(4))
                for m in ("A0", "A", "S")
            ]
            chosen = num(by[best[k]][metric])
            pairs.append([a0, a, s, chosen, (a0 + s) / 2])
        a0, a, s, chosen, mix = np.array(pairs).T
        for first, base, value, ref in [
            ("S", "A", s, a),
            ("S", "A0", s, a0),
            ("CLIP", "uniform", chosen, mix),
        ]:
            delta, lo, hi = interval(value - ref)
            out.append(
                dict(
                    a=first,
                    b=base,
                    metric=metric,
                    score=mean(value),
                    reference=mean(ref),
                    delta=delta,
                    low=lo,
                    high=hi,
                )
            )
    return out


def compare(expected, actual):
    rows = read_csv(expected)
    assert len(rows) == len(actual), expected
    for a, b in zip(rows, actual):
        assert a.keys() == b.keys(), expected
        for k, v in b.items():
            if str(v) == a[k]:
                continue
            assert np.isclose(
                float(a[k]), float(v), atol=1e-7, rtol=1e-7, equal_nan=True
            ), (expected, k, a[k], v)


def validate(root, final=False):
    d = root / "results"
    c = root / "config"
    m = read(c / "final.json")
    assert sha256(c / "protocol.json") == m["protocol"]
    assert sha256(root / "models/planner.safetensors") == m["planner"]
    assert (
        m["planner"]
        == max(lines(d / "plan_long.jsonl"), key=lambda r: r["iou"])["sha256"]
    )
    for name, v in m["files"].items():
        assert sha256(root / "models" / v["name"]) == v["sha256"]
    for name in ("area", "global"):
        info = read(d / (name + ".json"))
        epochs = lines(d / (name + "_epochs.jsonl"))
        assert info["best"] == min(epochs, key=lambda x: x["inside"])
        assert (
            info["steps_done"]
            == len(lines(d / (name + "_steps.jsonl")))
            == epochs[-1]["step"]
        )
        assert info["reload_max"] <= 1e-4
    sets = []
    seen = set()
    signatures = set()
    splits = read(c / "splits.json")
    for k, n in [("train", 30000), ("validation", 1156), ("test", 1214)]:
        f = c / "scenes" / (k + ".jsonl.gz")
        assert sha256(f) == splits["recipe"][k]
        with gzip.open(f, "rb") as stream:
            rows = [json.loads(x) for x in stream]
        houses = {r["house"] for r in rows}
        sig = {r["signature"] for r in rows}
        png = {r["sha256"] for r in rows}
        assert len(png) == len(rows) == n and not (png & seen or sig & signatures)
        assert all(not (houses & a) for a in sets)
        sets.append(houses)
        seen.update(png)
        signatures.update(sig)
    assert [len(a) for a in sets] == [5511, 161, 165]
    assert sum(r["n"] for r in splits["splits"].values()) == 1756
    calibration = read_csv(d / "calibration.csv")
    assert len(calibration) == 48
    assert len({r["id"] for r in calibration}) == 48
    for part, n, nm in [("validation", 42, 5), ("tune", 30, 2), ("schedule", 42, 1)]:
        rows = read_csv(d / (part + ".csv"))
        assert len(rows) == len({(r["id"], r["mode"]) for r in rows}) == n * nm
        assert len({r["id"] for r in rows}) == n
    if not final:
        return
    test = read_csv(d / "test.csv")
    assert set(check(test)) <= sets[2]
    assert not set(check(test)) & {r["id"] for r in calibration}
    for sub in ["test", "raw"]:
        rows = read_csv(d / (sub + ".csv"))
        a, b = calc(rows)
        compare(d / (sub + "_summary.csv"), a)
        compare(d / (sub + "_contrasts.csv"), b)
    compare(d / "categories.csv", bytask(test))
    compare(
        d / "additional.csv",
        supplement(
            test,
            read_csv(d / "schedule_test.csv"),
            read_csv(d / "choices.csv"),
            read_csv(d / "candidates.csv"),
        ),
    )
    if (root / "gallery" / "_system" / "index.json").exists():
        for filename, h in read(root / "gallery" / "_system/index.json").items():
            assert sha256(root / "gallery/images" / filename) == h
    print("Все контрольные суммы и агрегаты сверены.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--supplement", action="store_true")
    p.add_argument("--output-dir", type=Path, default=Path("work/additional"))
    a = p.parse_args()
    if a.supplement:
        with run(a, __file__, __doc__) as meta:
            inputs = [
                a.root / "results" / f
                for f in [
                    "test.csv",
                    "schedule_test.csv",
                    "choices.csv",
                    "candidates.csv",
                ]
            ]
            values = supplement(*(read_csv(f) for f in inputs))
            write_csv(a.output_dir / "additional.csv", values)
            meta.update(
                inputs=[sha256(f) for f in inputs],
                output=sha256(a.output_dir / "additional.csv"),
            )
    else:
        validate(a.root, True)
