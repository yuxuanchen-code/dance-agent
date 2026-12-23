"""Small local tests for the release library paths. No downloads or weights."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dance_agent.motion_retrieval import retriever
from dance_agent.pipeline import parse_args
from scripts import build_library

try:
    import numpy as np
except ImportError:
    np = None


class LibraryTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.samples = self.root / build_library.CAPTIONS
        row = {"clip_id": "sample", "caption": "左臂向上抬起。"}
        self.samples.write_text(json.dumps(row) + "\n", encoding="utf-8")

    @unittest.skipIf(np is None, "Indexing needs NumPy")
    def test_intervals_are_half_open(self):
        from dance_agent.build_atomicdance_index import build_index, iter_clip_index, load_clip, open_motion

        (self.root / "names.json").write_text('["example"]', encoding="utf-8")
        np.save(self.root / "motion.npy", np.zeros((1, 8, 151), dtype=np.float32))
        np.save(self.root / "labels.npy", np.array([[0, 1, 1, 2, 2, 0, 1, 1]]))
        index = self.root / "index"
        build_index(self.root, index)
        rows = list(iter_clip_index(index / "clips.jsonl"))
        self.assertEqual([(c["atomic_label"], c["start_frame"], c["end_frame"]) for c in rows],
                         [(1, 1, 3), (2, 3, 5), (1, 6, 8)])
        self.assertEqual(load_clip(open_motion(self.root), rows[-1])[0].shape, (2, 151))

    def test_json_and_jsonl_preserve_order(self):
        source = (self.root / f"{build_library.HITS}.jsonl")
        source.write_text('{"id":2}\n{"id":1}\n', encoding="utf-8")
        build_library.publish_array(self.root)
        self.assertEqual(build_library.read_lines(source), json.loads(source.with_suffix(".json").read_text()))

    def test_curated_features_are_required_and_verified(self):
        style = self.samples.with_name("style_features.json")
        with patch.object(retriever, "DEFAULT_SAMPLES", self.samples):
            with self.assertRaisesRegex(ValueError, "Missing"):
                retriever.MotionRetriever(self.samples, backend="rules")
            style.write_text(json.dumps({"samples_sha256": hashlib.sha256(self.samples.read_bytes()).hexdigest(),
                                         "clips": {"sample": {"speed_m_s": 0.3, "music_bpm": 115}}}),
                             encoding="utf-8")
            model = retriever.MotionRetriever(self.samples, backend="rules")
            self.assertAlmostEqual(model._styles["sample"].speed, 0.3)
            self.samples.write_text(self.samples.read_text() + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "do not match"):
                retriever.MotionRetriever(self.samples, backend="rules")

    def test_one_completion_seed_per_plan(self):
        args = ["--audio", str(self.root / build_library.CAPTIONS), "--output-dir", str(self.root / "out"),
                "--seed", "43"]
        self.assertEqual(parse_args(args).edge_seeds, [43])
        self.assertEqual(parse_args(args + ["--edge-seeds", "42", "43"]).edge_seeds, [42, 43])


if __name__ == "__main__":
    unittest.main()
