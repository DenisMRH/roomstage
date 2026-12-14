#!/usr/bin/env python3
"""Фиксирует выбор контрольной точки, веса адаптера и окон управления до доступа к тесту."""

import argparse
import shutil
from pathlib import Path

import pandas as pd
from common import lines, read, run, save, sha256

GRID = {"late": [0.28, 0.22, 0.45], "mid": [0.50, 0.35, 0.20]}
OFF = [0.0, 0.0, 0.45]


def checkpoint(d):
    d = Path(d)
    m = read(d / "_system/manifest.json")
    t = lines(d / "_system/epochs.jsonl")
    assert m["status"] == "verified" and min(t, key=lambda r: r["inside"]) == m["best"]
    f = d / ("epoch_%d.safetensors" % m["best"]["epoch"])
    assert sha256(f) == m["best"]["sha256"]
    return f


def validate(frame, expected, n):
    assert len(frame) == len(expected) * n and set(frame["mode"]) == set(expected)
    assert not frame.duplicated(["id", "mode"]).any()
    assert frame.groupby("id").size().eq(len(expected)).all()
    assert frame.groupby("id").seed.nunique().eq(1).all()
    assert frame.groupby("id")["mask"].nunique().eq(1).all()
    assert frame["id"].nunique() == n


def select(frame, allow_base=False):
    scores = frame.groupby("mode")[["f1", "absrel", "success", "photo"]].mean()
    if not allow_base:
        scores = scores.drop("A0")
    ok = scores[(scores.f1 >= 0.85) & (scores.absrel <= 0.1)]
    pool = ok if len(ok) else scores
    ordered = pool.sort_values(
        ["success", "photo", "absrel"], ascending=[False, False, True], kind="stable"
    )
    return ordered.index[0], bool(len(ok))


def choose_control(frame):
    a = frame.groupby("mode")[["joint", "f1", "absrel", "photo"]].mean()
    a["geometry"] = a.f1 - a.absrel
    return a.sort_values(
        ["joint", "geometry", "photo"], ascending=False, kind="stable"
    ).index[0]


def folds(frame):
    validate(frame, GRID, 30)
    # Группы привязаны к исходному порядку квартир.
    assert len(frame["position"].unique()) == 30
    f = frame["position"] % 5
    result = []
    for k in range(5):
        best = choose_control(frame[f != k])
        held = frame[(f == k) & (frame["mode"] == best)]
        assert len(held) == 6 and not set(held.id) & set(frame[f != k].id)
        result.append(
            dict(
                fold=k,
                control=best,
                n=len(held),
                **held[["f1", "absrel", "photo", "success", "joint"]].mean().to_dict(),
            )
        )
    return pd.DataFrame(result)


def prepare(args, meta):
    root = args.output_dir
    meta["protocol"] = sha256(args.protocol)
    if args.phase == "candidates":
        modes = {"A0": dict(adapter=None, alpha=0.0, control=OFF)}
        files = {}
        for name, src in [("area", args.area), ("global", args.full)]:
            f = checkpoint(src)
            files[name] = dict(name=name + ".safetensors", sha256=sha256(f))
            for a in (0.5, 1.0):
                modes[name + str(round(a * 10))] = dict(
                    adapter=name, alpha=a, control=OFF
                )
            shutil.copyfile(f, root / files[name]["name"])
        cfg = dict(
            planner=sha256(args.planner),
            inputs={
                k: v["x_index"]
                for k, v in read(args.data / "_system/manifest.json")["splits"].items()
            },
            files=files,
            modes=modes,
        )
        shutil.copyfile(args.planner, root / "planner.safetensors")
    else:
        cfg = read(args.previous)
        meta["previous"] = sha256(args.previous)
        df = pd.read_csv(args.metrics)
        meta["metrics"] = sha256(args.metrics)
        if args.phase == "adapter":
            validate(df, cfg["modes"], 42)
            key, passed = select(df)
            cfg["chosen"] = key
            cfg["thresholds_met"] = passed
            cfg["best_with_base"] = select(df, True)[0]
            cfg["modes"] = {
                k: dict(cfg["modes"][key], control=v) for k, v in GRID.items()
            }
        else:
            pos = {r["id"]: i for i, r in enumerate(read(args.data / "tune_x.json"))}
            df["position"] = df["id"].map(pos)
            cv = folds(df)
            cv.to_csv(root / "folds.csv", index=False)
            df.to_csv(root / "tune.csv", index=False)
            best = choose_control(df)
            d, c, t = GRID[best]
            core = cfg["modes"][best]
            cfg.update(
                selected_control=best,
                files={core["adapter"]: cfg["files"][core["adapter"]]},
                modes=dict(
                    A0=dict(adapter=None, alpha=0.0, control=OFF),
                    A=dict(core, control=OFF),
                    B=dict(core, control=[d, 0.0, t]),
                    C=dict(core, control=[0.0, c, t]),
                    D=core,
                ),
            )
            cfg["protocol"] = meta["protocol"]
            cfg["code"] = {
                k: sha256(Path(__file__).with_name(k))
                for k in ("predict.py", "measure.py", "adapter.py", "selection.py")
            }
    save(root / "config.json", cfg)
    meta["output"] = sha256(root / "config.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=["candidates", "adapter", "control"])
    cli.add_argument("--output-dir", required=True, type=Path)
    cli.add_argument("--area", type=Path)
    cli.add_argument("--full", type=Path)
    cli.add_argument("--planner", type=Path)
    cli.add_argument("--protocol", type=Path, default=Path("config/protocol.json"))
    cli.add_argument("--metrics", type=Path)
    cli.add_argument("--previous", type=Path)
    cli.add_argument("--data", type=Path, default=Path("data/rgb"))
    args = cli.parse_args()
    with run(args, __file__, __doc__) as meta:
        prepare(args, meta)
