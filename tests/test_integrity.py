"""Проверяет разделение выборок, восстановление чисел и чувствительность расчёта к ошибкам входа."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check import validate
from common import read
from summary import check, mean, num, read_csv


class Integrity(unittest.TestCase):
    def test_splits_and_weights(self):
        validate(ROOT)

    def test_calibration_gate(self):
        items = read_csv(ROOT / "results/calibration.csv")
        good = [r for r in items if int(r["matched"])]
        self.assertGreaterEqual(len(good), max(20, len(items) * 0.5))
        self.assertLessEqual(np.median([float(r["ape"]) for r in good]), 0.15)
        self.assertEqual(len(good), sum(bool(r["ape"]) for r in items))

    def test_all_attempts_or_none(self):
        values = read_csv(ROOT / "results/test.csv")
        self.assertEqual(len(check(values)), 100)
        with self.assertRaises(AssertionError):
            check(values[:-1])
        invalid = [values[1], *values[1:]]
        with self.assertRaises(AssertionError):
            check(invalid)
        with self.assertRaises(AssertionError):
            check([dict(values[0], seed=-2), *values[1:]])

    def test_common_region(self):
        grouped = check(read_csv(ROOT / "results/test.csv"))
        for group in grouped.values():
            for repeat in range(4):
                visible = [group[repeat, k] for k in "ABCD"]
                self.assertEqual(len({r["common_visible"] for r in visible}), 1)
                self.assertTrue(
                    all(
                        num(r["common_visible"]) <= num(r["visible"]) + 1e-7
                        for r in visible
                    )
                )

    def test_names(self):
        for p in (ROOT / "config").glob("*.json"):
            self.assertNotIn("BEGIN PRIVATE KEY", p.read_text())
        cfg = read(ROOT / "config/extended.json")
        self.assertEqual(set(cfg["modes"]), {"A0", "A", "B", "C", "D", "S"})
        self.assertEqual(cfg["modes"]["S"]["cutoff"], 10)
        self.assertIsNone(cfg["modes"]["A0"]["adapter"])
        self.assertEqual(
            cfg["modes"]["D"]["control"][:2],
            [cfg["modes"]["B"]["control"][0], cfg["modes"]["C"]["control"][1]],
        )

    def test_selection(self):
        d = ROOT / "results"
        rows = read_csv(d / "validation.csv")
        grouped = {
            k: [r for r in rows if r["mode"] == k]
            for k in sorted({r["mode"] for r in rows})
            if k != "A0"
        }

        def metric(k, f):
            return mean(num(row[f]) for row in grouped[k])

        valid = [
            k
            for k in grouped
            if metric(k, "f1") >= 0.85 and metric(k, "absrel") <= 0.10
        ]
        best = max(
            valid or grouped,
            key=lambda k: (
                metric(k, "success"),
                metric(k, "photo"),
                -metric(k, "absrel"),
            ),
        )
        self.assertEqual(read(ROOT / "config/final.json")["chosen"], best)
        tune = read_csv(d / "tune.csv")

        def select(skip=-1):
            def score(m):
                a = [
                    row
                    for row in tune
                    if row["mode"] == m and int(row["position"]) % 5 != skip
                ]

                def avg(k):
                    return mean(num(row[k]) for row in a)

                return (avg("joint"), avg("f1") - avg("absrel"), avg("photo"))

            return max(["mid", "late"], key=score)

        for r in read_csv(d / "folds.csv"):
            self.assertEqual(select(int(r["fold"])), r["control"])
        self.assertEqual(select(), read(ROOT / "config/final.json")["selected_control"])

    def test_metrics_and_gallery(self):
        validate(ROOT, True)
        for path in [
            "gallery/index.html",
            "examples/room.png",
            "models/planner.safetensors",
            "models/area.safetensors",
        ]:
            self.assertTrue((ROOT / path).stat().st_size > 256)


if __name__ == "__main__":
    unittest.main()
