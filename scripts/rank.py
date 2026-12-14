#!/usr/bin/env python3
"""Выбирает одну готовую расстановку по текстовым признакам CLIP, не читая Y и метрики теста."""

import argparse
import collections
import logging
import shutil
from pathlib import Path

import numpy as np
import torch
from common import lines, read, run, sha256
from PIL import Image
from summary import write_csv
from transformers import CLIPModel, CLIPProcessor

MODEL = "openai/clip-vit-large-patch14"
OBJECTS = [
    "a complete three seat sofa with arms and backrest",
    "a full bed with bedding and pillows",
    "a dining table surrounded by chairs",
]
ROOMS = ["living room", "bedroom", "dining room"]


def prompts(k):
    obj, room = OBJECTS[k], ROOMS[k]
    return [
        f"an interior photograph of a furnished {room} with {obj}, realistic perspective and natural light",
        f"a detailed {obj} in a real {room} with realistic textures, shadows and floor contact",
        f"an empty unfurnished {room}, bare floor with no furniture",
        "a crude artificial computer rendering with distorted plastic furniture, floating shapes and artifacts",
        "an extreme close-up of cut off furniture and clutter obstructing the camera",
    ]


def utility(logits):
    return logits[:, :2].mean(1) - logits[:, 2:] @ np.array([0.50, 0.30, 0.20])


def choose(rows):
    return max(rows, key=lambda r: (r["utility"], -r["repeat"], r["mode"] == "A0"))


@torch.inference_mode()
def main(args, meta):
    path = args.weights / MODEL
    processor = CLIPProcessor.from_pretrained(
        path, use_fast=False, local_files_only=True
    )
    net = (
        CLIPModel.from_pretrained(path, use_safetensors=True, local_files_only=True)
        .eval()
        .to(args.device)
    )
    grouped = collections.defaultdict(list)
    for source in args.runs:
        tmp = source / "_system"
        rec = read(tmp / "manifest.json")
        assert (
            rec["status"] == "verified"
            and sha256(tmp / "records.jsonl") == rec["records"]
        )
        for r in lines(tmp / "records.jsonl"):
            if r["mode"] in args.modes:
                grouped[r["id"]].append((r, source / r["path"]))
    assert len(grouped) > 0
    result = []
    choices = []
    if args.copy:
        (args.output_dir / "images").mkdir()
    for i, (key, items) in enumerate(sorted(grouped.items())):
        items.sort(key=lambda x: (x[0]["repeat"], x[0]["mode"]))
        task = items[0][0]["task"]
        assert {r["mode"] for r, _ in items} == set(args.modes)
        assert len({(r["task"], r["mask_hash"], r["x_hash"]) for r, _ in items}) == 1
        assert (
            len({(r["mode"], r["repeat"]) for r, _ in items})
            == len(items)
            == len(args.modes) * args.repeats
        )
        assert len({r["seed"] for r, _ in items}) == args.repeats
        assert all(sha256(p) == r["sha"] for r, p in items)
        ims = [Image.open(f).convert("RGB") for _, f in items]
        inputs = processor(
            text=prompts(task), images=ims, return_tensors="pt", padding=True
        ).to(args.device)
        scores = utility(net(**inputs).logits_per_image.float().cpu().numpy())
        assert np.isfinite(scores).all()
        row = [
            dict(
                id=key,
                task=task,
                repeat=r["repeat"],
                seed=r["seed"],
                mode=r["mode"],
                utility=float(v),
                sha=r["sha"],
            )
            for (r, f), v in zip(items, scores)
        ]
        winner = choose(row)
        choices.append(winner)
        result.extend(row)
        if args.copy:
            shutil.copyfile(
                items[row.index(winner)][1], args.output_dir / "images" / (key + ".png")
            )
        if i % 10 == 0:
            logging.info("Сравнено комнат %d/%d", i + 1, len(grouped))
    write_csv(args.output_dir / "candidates.csv", result)
    write_csv(args.output_dir / "choices.csv", choices)
    meta.update(
        n=len(choices),
        candidate_count=len(result),
        model=MODEL,
        template=[prompts(k) for k in range(3)],
        hashes={p.name: sha256(p) for p in args.output_dir.glob("*.csv")},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--modes", nargs="+", default=["A0", "S"])
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--copy", action="store_true")
    a = p.parse_args()
    with run(a, __file__, __doc__) as meta:
        main(a, meta)
