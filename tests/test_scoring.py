"""Offline checks for the released motions and the scoring pipeline."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCORING = ROOT / "scoring"
sys.path.insert(0, str(SCORING))
import controls
import motion_metrics as metrics
import report
import rescore


class MetricsTest(unittest.TestCase):
    def test_one_to_one_inclusive_tolerance(self):
        scores = metrics._timing_metrics(np.array([0.1, 0.15, 1.0]), np.array([0.1, 1.1]))
        self.assertEqual(scores["matched_beat_count"], 2)
        self.assertAlmostEqual(scores["beat_f1"], 4 / 5)
        self.assertEqual(scores["motion_beat_hit_rate"], 1)
        self.assertAlmostEqual(scores["music_beat_hit_rate"], 2 / 3)
        self.assertAlmostEqual(scores["median_abs_beat_error_ms"], 50)
        self.assertAlmostEqual(scores["bas"], (1 + np.exp(-0.125) + np.exp(-0.5)) / 3)

    def test_static_motion_and_no_matches(self):
        events = metrics._detect_motion_beats(np.zeros((20, 24, 3)), 30)
        scores = metrics._timing_metrics(np.array([0.1]), events)
        self.assertEqual(scores["bas"], 0)
        self.assertEqual(scores["beat_f1"], 0)
        self.assertIsNone(scores["motion_beat_hit_rate"])
        self.assertIsNone(scores["median_abs_beat_error_ms"])

    def test_contact_and_reference_distances(self):
        joints = np.zeros((8, 24, 3))
        joints[:, :, 0] = np.arange(8)[:, None] / 30
        mask = np.array([0, 0, 1, 1, 1, 0, 0, 0], dtype=bool)
        reference = joints.copy()
        reference[mask, :, 0] += 0.002
        reference[~mask] = -30
        scores = metrics.score_motion(joints, 30, [], feet=[7, 10, 8, 11], up_axis=2,
                                      floor_height=0, anchor_mask=mask, reference_joints=reference)
        self.assertAlmostEqual(scores["foot_slide_cm_s"], 100)
        self.assertAlmostEqual(scores["anchor_max_position_error_mm"], 2)
        self.assertEqual(scores["transition_frame_count"], 2)
        self.assertAlmostEqual(scores["transition_speed_jump_p95_m_s"], 0)


class ReleaseTest(unittest.TestCase):
    def test_every_plan_matches_its_motion(self):
        plans = controls.archived_plans()
        _, design = report.design()
        self.assertEqual(set(plans), {(t, k, z) for t, k in design if k != "A" for z in report.SEEDS})
        for (case, method, seed), plan in plans.items():
            mask = np.zeros(600, dtype=bool)
            for _, first, stop, _ in plan["clips"]:
                self.assertTrue(0 <= first < stop <= 600)
                self.assertFalse(mask[first:stop].any())
                mask[first:stop] = True
            self.assertEqual(int(mask.sum()), plan["fixed"])
            with np.load(SCORING / f"seed{seed}" / f"{case}_{method}.npz", allow_pickle=False) as data:
                self.assertTrue(np.array_equal(mask, data["anchor_mask"]))
                self.assertEqual(data["joints"].shape, (600, 24, 3))
                self.assertNotIn("motion_beats_s", data.files)

    def test_demo_inputs(self):
        cases = json.loads((SCORING / "manifest.json").read_text(encoding="utf-8"))["cases"]
        for case in cases:
            if case["id"] in ("E01", "E08", "E10"):
                path = ROOT / "studio-data" / case["audio"]
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), case["audio_sha256"])

    def test_benchmark_from_joints(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            subprocess.run([sys.executable, "-B", str(SCORING / "rescore.py"), "--out", temp],
                           check=True, cwd=temp, stdout=subprocess.PIPE)
            result = json.loads((out / "table1.json").read_text(encoding="utf-8"))
            self.assertEqual(result["n_generated"], 68)
            self.assertEqual(result["tracks_B_above_A"], 11)
            for key, bas in (("A", 0.2287), ("B", 0.2728), ("C1", 0.2575)):
                self.assertEqual(round(result["table_1"][key]["bas"], 4), bas)
            # A partial run must never yield a main table, even if one seed is complete.
            csv = out / "seed43" / "per_clip.csv"
            lines = csv.read_bytes().splitlines(keepends=True)
            csv.write_bytes(b"".join(lines[:-1]))
            with self.assertRaises(ValueError):
                report.aggregate(out)

    def test_fixed_playback_export(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "playback"
            for entry in ("run_eval_batch", "export_and_score"):
                subprocess.run([sys.executable, "-B", str(ROOT / "experiments" / f"{entry}.py"),
                                "--run-dir", str(out), "--conditions", "A"], check=True, cwd=ROOT,
                               stdout=subprocess.PIPE)
            for seed in report.SEEDS:
                actual = report.read_rows(out / "results" / f"seed{seed}" / "per_clip.csv")
                stored = report.read_rows(ROOT / "data" / f"seed{seed}.csv")
                self.assertEqual(len(actual), 15)
                for key, row in actual.items():
                    self.assertEqual(key[1], "A")
                    for column, value in row.items():
                        other = stored[key][column]
                        if value != other:
                            self.assertAlmostEqual(float(value), float(other), delta=rescore.TOLERANCE)


if __name__ == "__main__":
    unittest.main()
