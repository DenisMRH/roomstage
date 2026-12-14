#!/usr/bin/env python3
"""Сводит отдельные выгрузки слепой оценки по ключу той же сессии, сохраняя пропуски."""

import argparse
import itertools
from collections import defaultdict
from pathlib import Path

from common import read, run, sha256
from summary import mean, read_csv, write_csv


def collect(files, key):
    lookup = {(x["room"], x["position"]): x for x in key}
    assert len(key) == len(lookup) > 0
    by = defaultdict(list)
    for f in files:
        seen = set()
        for row in read_csv(f):
            pair = int(row["room"]), int(row["position"])
            if pair in seen or pair not in lookup:
                raise ValueError("Неожиданная строка или повтор позиции")
            seen.add(pair)
            if not row["realism"]:
                continue
            rating = int(row["realism"])
            assert 1 <= rating <= 5
            record = lookup[pair]
            by[record["mode"], record["id"]].append((rating, row))
    if not by:
        raise ValueError("Нет заполненных оценок")
    results = []
    for mode in sorted({m for m, k in by}):
        groups = [g for (m, k), g in by.items() if m == mode]
        dist = [
            abs(a[0] - b[0]) for g in groups for a, b in itertools.combinations(g, 2)
        ]
        results.append(
            dict(
                mode=mode,
                rooms=len(groups),
                ratings=sum(map(len, groups)),
                three_or_more=sum(len(g) >= 3 for g in groups),
                realism=mean(mean(r[0] for r in g) for g in groups),
                mean_pair_difference=mean(dist),
                **{
                    name: mean(
                        mean(
                            int(r[1][name] == "Да")
                            for r in g
                            if r[1][name] in ("Да", "Нет")
                        )
                        for g in groups
                    )
                    for name in ("furniture", "scale_error", "passage")
                },
            )
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--csv", type=Path, nargs="+", required=True)
    args = p.parse_args()
    with run(args, __file__, __doc__) as meta:
        rows = collect(args.csv, read(args.key))
        target = args.output_dir / "ratings.csv"
        write_csv(target, rows)
        meta.update(
            responses=len(args.csv),
            inputs=[sha256(f) for f in args.csv],
            output=sha256(target),
        )
