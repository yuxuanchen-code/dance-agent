"""Regression checks for the standalone report audit. All outputs are temporary."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scoring/check_report.py"
sys.path.insert(0, str(SCRIPT.parent))
import check_report


class AuditTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)

    def cli(self, *args):
        return subprocess.run([sys.executable, "-B", "-O", str(SCRIPT), *args],
                              cwd=self.temp, capture_output=True, text=True)

    def test_all_checks_without_score_tables(self):
        # Supply only motion, plan and control records. Exclude all reference CSVs.
        clone = self.temp / "copy"
        for relative in ("scoring/manifest.json", "scoring/beats.json", "scoring/baseline_A.json",
                         "data/features.jsonl", "data/controls/action_control_summary.json",
                         "data/controls/retriever_ablation.json"):
            target = clone / relative
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(ROOT / relative, target)
        for seed in ("seed42", "seed43"):
            shutil.copytree(ROOT / "scoring" / seed, clone / "scoring" / seed)
        result = self.cli(clone)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        out = clone / "scoring/recomputed/checks.csv"
        with out.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 72)
        self.assertTrue(all(r["Check"] == "PASS" and r["Measured"] == r["Report"] for r in rows))
        self.assertEqual(sum(r["Evidence"].startswith("archived") for r in rows), 27)
        values = {r["Quantity"]: r["Measured"] for r in rows}
        self.assertEqual(values["B BAS"], "0.2728")
        self.assertEqual(values["B internal gap (s)"], "1.53")
        self.assertEqual(values["Speed gain"], "73.5%")
        self.assertEqual(values["torso_turn full torso_turn"], "262.53")

        # A changed underlying body measurement must fail even with intact aggregates.
        source = clone / "data/controls/action_control_summary.json"
        body = json.loads(source.read_text(encoding="utf-8"))
        body["per_case"]["E01"]["torso_turn"]["full"]["torso_yaw_deg_s"] += 3
        source.write_text(json.dumps(body), encoding="utf-8")
        result = self.cli(clone)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("71 of 72", result.stdout)
        self.assertIn("torso_turn full torso_turn", result.stdout)
        self.assertIn("262.53,263.53,FAIL", out.read_text(encoding="utf-8-sig"))

    def test_default_clone_and_custom_csv(self):
        # Running from an unrelated working directory must still find the data.
        out = self.temp / "new folder" / "checks.csv"
        result = self.cli("--csv", out)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("72 of 72", result.stdout)
        self.assertTrue(out.is_file())

    def test_duplicate_plan_rejected_under_optimization(self):
        (self.temp / "data").mkdir()
        (self.temp / "scoring").mkdir()
        for name in ("manifest.json", "beats.json"):
            shutil.copyfile(ROOT / "scoring" / name, self.temp / "scoring" / name)
        lines = (ROOT / "data/features.jsonl").read_text(encoding="utf-8").splitlines()
        lines[-1] = lines[1]
        (self.temp / "data/features.jsonl").write_text("\n".join(lines), encoding="utf-8")
        result = self.cli(self.temp)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Duplicate placement record", result.stderr)
        self.assertFalse((self.temp / "scoring/recomputed/checks.csv").exists())

    def test_modified_fixed_pose_rejected(self):
        with np.load(ROOT / "scoring/seed42/E15_A.npz", allow_pickle=False) as f:
            joints = f["joints"]
        joints[0, 0, 0] += 0.5
        path = self.temp / "A.npz"
        np.savez(path, joints=joints, fps=30)
        _, beats, _, digest = check_report.load_design(ROOT)
        with self.assertRaisesRegex(ValueError, "E15 House"):
            check_report.measure_clip(path, beats["E15"], None, digest)

    def test_saved_outputs_protect_unrelated_files(self):
        for name in ("input.csv", "input.json"):
            path = self.temp / name
            path.write_text("original", encoding="utf-8")
            with self.assertRaises(ValueError):
                check_report.save_csv(path, [])
            self.assertEqual(path.read_text(encoding="utf-8"), "original")


if __name__ == "__main__":
    unittest.main()
