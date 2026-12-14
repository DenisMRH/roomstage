#!/usr/bin/env python3
"""Собирает проверяемое сравнение и локальную форму слепой оценки на фиксированных комнатах."""

import argparse
import json
import secrets
import shutil
from pathlib import Path

from common import digest, lines, read, run, save, sha256
from PIL import Image
from summary import MODES, check, read_csv


def panel(args, meta):
    out = args.output_dir
    assets = out / "images"
    assets.mkdir()
    rows = read_csv(args.metrics)
    check(rows)
    modes_to_show = MODES.copy()
    if args.schedule:
        secondary = read_csv(args.schedule)
        assert len(secondary) == 400 and all(r["mode"] == "S" for r in secondary)
        rows.extend(secondary)
        modes_to_show.append("S")
        meta["secondary"] = sha256(args.schedule)
    table = {(r["id"], int(r["repeat"]), r["mode"]): r for r in rows}
    files = {}
    for r in args.runs:
        m = read(r / "_system/manifest.json")
        assert m["status"] == "verified" and m["records"] == sha256(
            r / "_system/records.jsonl"
        )
        for row in lines(r / "_system/records.jsonl"):
            key = row["id"], row["repeat"], row["mode"]
            if row["mode"] == "S" and not args.schedule:
                continue
            assert row["sha"] == table[key]["sha"] and key not in files
            files[key] = r / "images" / Path(row["path"]).name
    assert set(files) == set(table)

    def order(k):
        return digest(("roomstage-gallery|" + k).encode())

    x = sorted(read(args.data / "test_x.json"), key=lambda a: order(a["id"]))
    selected = (
        x
        if args.full
        else [r for t in range(3) for r in [v for v in x if v["task"] == t][:5]]
    )
    selected.sort(key=lambda a: order(a["id"]))
    examples = []
    refs = {}
    for r in selected:
        k = r["id"]
        src = args.data / r["x"]
        assert sha256(src) == r["sha"]
        for rep in range(4) if args.full else [0]:
            ident = k[:8] + "_" + str(rep)
            item = dict(key=ident, task=r["task"], id=k, repeat=rep, metrics={})
            for name in ["X"] + modes_to_show:
                f = src if name == "X" else files[k, rep, name]
                if name != "X":
                    record = table[k, rep, name]
                    assert sha256(f) == record["sha"]
                    item["seed"] = record["seed"]
                    item["metrics"][name] = {
                        n: record[n]
                        for n in (
                            "success",
                            "f1",
                            "absrel",
                            "photo",
                            "joint",
                            "abstain",
                        )
                    }
                dest = assets / (ident + "_" + name + ".jpg")
                Image.open(f).convert("RGB").save(
                    dest, quality=95, subsampling=0, optimize=True
                )
                refs[dest.name] = sha256(dest)
            examples.append(item)
    template = Path(__file__).with_name("gallery.html")
    (out / "index.html").write_text(
        template.read_text().replace("/*DATA*/", json.dumps(examples))
    )
    save(out / "panel.json", examples)
    save(out / "_system/index.json", refs)
    meta.update(
        rooms=len(selected),
        count=len(examples),
        images=len(refs),
        index=sha256(out / "_system/index.json"),
        source=sha256(args.metrics),
        template=sha256(template),
        output=sha256(out / "index.html"),
    )
    if args.blind:
        survey_page(out, assets, examples)


def survey_page(out, assets, examples):
    folder = out / "blind"
    folder.mkdir()
    survey = []
    key = []
    for i, r in enumerate([x for x in examples if x["repeat"] == 0][:15]):
        modes = MODES.copy()
        secrets.SystemRandom().shuffle(modes)
        for j, m in enumerate(["X"] + modes):
            shutil.copyfile(
                assets / (r["key"] + "_" + m + ".jpg"), folder / f"{i}_{j}.jpg"
            )
            if j:
                key.append(dict(room=i, position=j, id=r["id"], mode=m))
        survey.append(r["task"])
    (folder / "index.html").write_text(
        Path(__file__)
        .with_name("blind.html")
        .read_text()
        .replace("/*TASKS*/", json.dumps(survey))
    )
    save(out / "_system/blind_key.json", key)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/rgb"))
    p.add_argument(
        "--survey", type=Path, help="Взять готовую галерею для опроса без GPU"
    )
    p.add_argument("--metrics", type=Path)
    p.add_argument("--runs", type=Path, nargs="+")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--schedule", type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--blind", action="store_true")
    a = p.parse_args()
    with run(a, __file__, __doc__) as meta:
        if a.survey:
            source = a.survey / "panel.json"
            examples = read(source)
            refs = read(a.survey / "_system/index.json")
            for f, h in refs.items():
                assert sha256(a.survey / "images" / f) == h
            survey_page(a.output_dir, a.survey / "images", examples)
            meta.update(
                source=sha256(source),
                key=sha256(a.output_dir / "_system/blind_key.json"),
                page=sha256(a.output_dir / "blind/index.html"),
            )
        else:
            if not a.runs or not a.metrics:
                p.error("Нужны --runs и --metrics или --survey")
            panel(a, meta)
