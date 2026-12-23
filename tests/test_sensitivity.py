"""Regression tests for the fixed-routine comparison and its public inputs."""
import copy
from pathlib import Path
import subprocess
import sys
import unittest
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scoring"))
import sensitivity as s
from report import read_rows


class SensitivityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs, cls.rows, cls.stats = s.compare()
        cls.inputs = s.read(s.DATA / "routines.json")

    def test_full_cross_product(self):
        tracks, _ = s.design()
        self.assertEqual(len(self.pairs), 240)
        self.assertEqual({(r["routine"], r["track"]) for r in self.pairs},
                         {(rid, t) for rid in s.IDS for t in tracks})
        s.verify_snapshot("pairs.csv", self.pairs)
        s.verify_snapshot("by_routine.csv", self.rows)

    def test_main_and_two_seed_means(self):
        archived = [read_rows(ROOT / "data" / f"seed{seed}.csv") for seed in (42, 43)]
        for pair in self.pairs:
            track = pair["track"]
            if pair["routine"] == "House":
                for key in s.COLUMNS:
                    self.assertAlmostEqual(pair[key], float(archived[0][track, "A"][key]), places=10)
            b = sum(float(row[track, "B"]["bas"]) for row in archived) / 2
            self.assertAlmostEqual(b, pair["b_bas"], places=10)
        self.assertEqual([r["b_tracks_higher_bas"] for r in self.rows[:2]], [11, 12])
        self.assertAlmostEqual(self.rows[1]["b_minus_fixed_bas"], 0.02513542080724)

    def test_directions_and_weighting(self):
        self.assertEqual([self.stats["b_better_routines"][k] for k in s.COLUMNS], [13, 16, 15, 9, 0])
        self.assertEqual(self.stats["higher_bas_than_b"], ["F05", "F10", "F14"])
        self.assertEqual(self.stats["bas_ties"], [])
        for key in s.COLUMNS:
            self.assertAlmostEqual(self.stats["fixed_mean"][key], sum(p[key] for p in self.pairs) / 240)

    def test_invalid_records(self):
        for field, value in [("routine", "House"), ("accent_frames", [2]),
                             ("accent_frames", self.inputs[0]["accent_frames"]),
                             ("foot_slide_cm_s", float("nan"))]:
            rows = copy.deepcopy(self.inputs)
            rows[1][field] = value
            with self.assertRaises(ValueError):
                s.validate_inputs(rows)
        rows = copy.deepcopy(self.inputs)
        rows[0]["jerk_p95_m_s3"] += 1
        with self.assertRaises(ValueError):
            s.verify_main(s.validate_inputs(rows))

    def test_mismatch_and_output_protection(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["bas"] += 0.01
        with self.assertRaisesRegex(ValueError, "Mismatch"):
            s.verify_snapshot("by_routine.csv", rows)
        for name in ("sensitivity.py", "verify_all.py"):
            proc = subprocess.run([sys.executable, "-B", s.HERE / name, "--out", s.DATA],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 2)
            self.assertIn("output directory", proc.stderr)

    def test_chart_matches_published_copy(self):
        svg = s.render(self.rows, self.stats)
        ElementTree.fromstring(svg)
        self.assertEqual(svg, (ROOT / "docs/baseline_sensitivity.svg").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
