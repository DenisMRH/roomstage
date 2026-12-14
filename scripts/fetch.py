#!/usr/bin/env python3
"""Получает файлы базовых моделей указанных ревизий и сверяет контрольные суммы."""

import argparse
from pathlib import Path

from common import read, run, sha256
from huggingface_hub import hf_hub_download


def fetch(args, meta):
    spec = read(args.config)
    meta.update(source=sha256(args.config), models={}, files=0)
    for name, info in spec.items():
        if args.inference and name in (
            "Intel/zoedepth-nyu",
            "google/siglip-base-patch16-224",
        ):
            continue
        for k, h in info["files"].items():
            p = args.output_dir / name / k
            if not p.exists():
                hf_hub_download(
                    repo_id=name,
                    filename=k,
                    revision=info["revision"],
                    local_dir=args.output_dir / name,
                )
            if sha256(p) != h:
                raise ValueError(f"Контрольная сумма не совпала для {p}")
            meta["files"] += 1
        meta["models"][name] = info["revision"]
        print(name, info["revision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("weights"))
    parser.add_argument("--config", type=Path, default=Path("config/bases.json"))
    parser.add_argument("--inference", action="store_true")
    a = parser.parse_args()
    with run(a, __file__, __doc__) as meta:
        fetch(a, meta)
