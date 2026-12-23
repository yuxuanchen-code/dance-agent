import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .retriever import MotionRetriever, QwenTextIndex


class MotionRequirementsTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        samples = Path(directory.name) / "samples.jsonl"
        rows = [
            {"clip_id": "split", "caption": "左臂向上抬起，右臂向下回落。"},
            {"clip_id": "reverse", "caption": "右臂向下回落后向上抬起。"},
            {"clip_id": "bilateral", "caption": "双臂向上抬起后向下回落。"},
            {"clip_id": "left", "caption": "左臂向上抬起后向下回落。"},
            {"clip_id": "right", "caption": "右臂向上抬起后向下回落。"},
            {"clip_id": "rise-first", "caption": "身体向上抬起后下沉，左腿抬脚移步。",
             "motion_pattern": ["下沉", "起身"]},
            {"clip_id": "sink-first", "caption": "身体下沉后抬起。"},
            {"clip_id": "step", "caption": "右腿抬脚移步。"},
            {"clip_id": "split-ordered", "caption": "左臂向上抬起，然后右臂向下回落。"},
            {"clip_id": "single-back", "caption": "左臂向后摆动。"},
            {"clip_id": "both-back", "caption": "双臂向后摆动。"},
            {"clip_id": "both-close", "caption": "双臂向内收拢。"},
        ]
        samples.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                           encoding="utf-8")
        self.samples = samples
        self.hybrid = MotionRetriever(samples)
        scores = patch.object(QwenTextIndex, "similarities",
                              return_value=[0.96, 0.95, 0.94, 0.93, 0.65, 0.90, 0.65, 0.99, 0.97, 0.65, 0.94, 0.65])
        scores.start()
        self.addCleanup(scores.stop)

    def test_both_actions_must_be_on_requested_side_and_in_order(self):
        for query in ("右胳膊向上提起来，随后往下落",
                      "右胳膊向上提起来，随后手臂往下落",
                      "右手往上提起，然后放低"):
            with self.subTest(query=query):
                all_scores = self.hybrid.search(query, top_k=None)
                self.assertEqual(len(all_scores), 12)
                self.assertEqual(all_scores[0].sample["clip_id"], "right")
                self.assertGreater(all_scores[0].score, 0)
                self.assertTrue(all(hit.score == 0 for hit in all_scores[1:]))

    def test_independent_actions_can_specify_different_sides(self):
        results = self.hybrid.search("左胳膊往上提起来，右胳膊往下落")
        self.assertEqual({result.sample["clip_id"] for result in results}, {"split", "split-ordered"})

    def test_one_arm_requires_one_side_throughout_the_sequence(self):
        for query, expected in (("一只手往后划一把", {"single-back"}),
                                ("一只手先抬起来再放下", {"left", "right"})):
            with self.subTest(query=query):
                self.assertEqual({hit.sample["clip_id"] for hit in self.hybrid.search(query)}, expected)

    def test_motion_destination_does_not_change_the_subject(self):
        results = self.hybrid.search("两个胳膊往身体中间合回来")
        self.assertEqual([result.sample["clip_id"] for result in results], ["both-close"])

    def test_caption_order_can_exclude_a_conflicting_global_tag(self):
        results = self.hybrid.search("上半身压低之后再起身")
        self.assertEqual([result.sample["clip_id"] for result in results], ["sink-first"])

    def test_compound_caption_can_express_order(self):
        results = self.hybrid.search("把脚抬离地面后迈出一小步")
        self.assertEqual([result.sample["clip_id"] for result in results], ["step", "rise-first"])

    def test_unknown_action_evidence_returns_no_match(self):
        for query in ("用右脚向前踢两下", "用左手拍一下右肩"):
            with self.subTest(query=query):
                self.assertEqual(self.hybrid.search(query), [])
                self.assertTrue(all(hit.score == 0 for hit in self.hybrid.search(query, top_k=None)))

    def test_embedding_only_keeps_semantic_ranking(self):
        retriever = MotionRetriever(self.samples, backend="embedding")
        self.assertEqual(retriever.search("右胳膊向上提起来，随后往下落", top_k=1)[0].sample["clip_id"],
                         "step")


class StyleRetrievalTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "style_samples.jsonl"
        profiles = [
            ("fast-large", 2.7, 160, "大", ["连续流动"]),
            ("slow-small", 0.1, 78, "小", ["柔和"]),
            ("fast-small", 2.0, 130, "小", ["顿挫"]),
            ("slow-large", 0.3, 105, "大", ["松弛"]),
            ("fast-music", 0.15, 175, "中", ["柔和"]),
            ("fast-motion", 2.6, 70, "中", ["干脆"]),
        ]
        rows = [
            {"clip_id": clip_id, "caption": "身体向一侧转动。", "motion_speed_m_s": speed,
             "music_bpm": bpm, "amplitude": amplitude, "texture_tags": textures}
            for clip_id, speed, bpm, amplitude, textures in profiles
        ]
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        self.samples_path = path
        self.hybrid = MotionRetriever(path)
        scores = patch.object(QwenTextIndex, "similarities", return_value=[0.52, 0.72, 0.91, 0.94, 0.65, 0.63])
        scores.start()
        self.addCleanup(scores.stop)

    def test_style_prioritizes_measured_pace_and_amplitude(self):
        for query, expected in (("节奏偏快、动作较大的舞蹈", "fast-large"),
                                ("动作幅度小一点，节奏慢一点", "slow-small"),
                                ("动作连贯，节奏偏快", "fast-large")):
            with self.subTest(query=query):
                self.assertEqual(self.hybrid.search(query, top_k=1)[0].sample["clip_id"], expected)

    def test_music_tempo_and_movement_speed_can_differ(self):
        for query, expected in (("音乐节奏偏快，动作偏慢", "fast-music"),
                                ("动作偏快，配乐节奏偏慢", "fast-motion")):
            with self.subTest(query=query):
                self.assertEqual(self.hybrid.search(query, top_k=1)[0].sample["clip_id"], expected)

    def test_texture_and_amplitude_weight_can_be_adjusted(self):
        query = "动作松弛，幅度小"
        previous = MotionRetriever(self.samples_path, style_feature_weight=0.88)
        with patch("dance_agent.motion_retrieval.retriever.style_score", return_value=0.5):
            for retriever, expected in ((self.hybrid, 0.6 * 0.5 + 0.4 * 0.52),
                                        (previous, 0.88 * 0.5 + 0.12 * 0.52)):
                result = next(match for match in retriever.search(query, top_k=None)
                              if match.sample["clip_id"] == "fast-large")
                self.assertAlmostEqual(result.score, expected)


class DanceBriefTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "dance_brief.jsonl"
        def anchor(kind, offset):
            return {"type": kind, "motion_minus_music_frames": offset, "pose_shift_m": 0.4}

        rows = [
            ("hold-off", "小", ["干脆"], ["短停"], [anchor("pose_hold", 5)], 95),
            ("hold-on", "小", ["干脆"], ["短停"], [anchor("pose_hold", 1)], 95),
            ("accent-off", "大", [], ["展开"], [anchor("turn_endpoint", 5)], 150),
            ("accent-on", "大", [], ["展开"], [anchor("turn_endpoint", 0)], 150),
            ("reverse", "中", ["干脆"], ["收回", "展开", "下沉"], [], 110),
            ("phrase", "中", [], ["下沉", "展开", "收回"], [], 110),
        ]
        with path.open("w", encoding="utf-8") as output:
            for clip_id, amplitude, textures, stages, anchors, bpm in rows:
                sample = {"clip_id": clip_id, "caption": "身体轻微移动。", "amplitude": amplitude,
                          "texture_tags": textures, "motion_pattern": stages, "anchors": anchors, "music_bpm": bpm}
                print(json.dumps(sample, ensure_ascii=False), file=output)
        self.retriever = MotionRetriever(path)

    def test_abstract_examples_rank_by_evidence_and_use_style_captions(self):
        cases = (
            ("动作幅度小一点，重拍上有短暂停顿，收势干脆。", "hold-on"),
            ("配乐偏快，身体动作舒展，重拍上有明显的发力。", "accent-on"),
            ("先压低身体蓄力，再向上展开，最后干脆地收回来。", "phrase"),
        )
        with patch.object(QwenTextIndex, "similarities", return_value=[0.93, 0.62, 0.94, 0.62, 0.96, 0.6]) as score:
            for query, expected in cases:
                with self.subTest(query=query):
                    best = self.retriever.search(query, top_k=1)[0]
                    self.assertEqual(best.sample["clip_id"], expected)
                    score.assert_called_with(query, style=True)
        self.assertIsNone(self.retriever.style_details("hold-off")["hold_offset"])
        self.assertEqual(self.retriever.style_details("hold-on")["hold_offset"], 1)
        self.assertEqual(self.retriever.style_details("accent-on")["accent_offset"], 0)


class GenreRetrievalTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "genres.jsonl"
        rows = [
            {"clip_id": "la", "source_genre": "LA-style Hip-Hop", "source_genre_code": "gLH",
             "caption": "双臂小幅摆动。", "amplitude": "小", "motion_speed_m_s": 0.2},
            {"clip_id": "middle", "source_genre": "Middle Hip-Hop",
             "caption": "双臂大幅展开。", "amplitude": "大", "motion_speed_m_s": 1.5},
            {"clip_id": "pop", "source_genre": "Popping", "caption": "双臂大幅展开。",
             "amplitude": "大", "motion_speed_m_s": 2.4},
            {"clip_id": "unlabelled", "caption": "身体向上抬起。"},
        ]
        with path.open("w", encoding="utf-8") as output:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=output)
        self.retriever = MotionRetriever(path)

    def test_hiphop_aliases_and_known_subtypes(self):
        for alias in ("hiphop", "Hip Hop", "HIP‑HOP", "嘻哈", "找一段 hiphop 舞蹈"):
            with self.subTest(alias=alias):
                results = self.retriever.search(alias)
                self.assertEqual([hit.sample["clip_id"] for hit in results], ["la", "middle"])
        self.assertEqual(self.retriever.search("LA-style Hip-Hop")[0].sample["clip_id"], "la")
        self.assertEqual(self.retriever.search("gLH")[0].sample["clip_id"], "la")

    def test_genre_filters_then_style_ranks(self):
        with patch.object(QwenTextIndex, "similarities", return_value=[0.8, 0.7, 0.99, 0.96]) as encode:
            ranked = self.retriever.search("hiphop，节奏快、动作大", top_k=None)
        self.assertEqual([hit.sample["clip_id"] for hit in ranked[:2]], ["middle", "la"])
        self.assertTrue(all(hit.score == 0 for hit in ranked[2:]))
        encode.assert_called_once_with("节奏快、动作大", style=True)

    def test_selection_intersects_with_explicit_text_and_supports_browsing(self):
        results = self.retriever.search("", genre="Popping")
        self.assertEqual([hit.sample["clip_id"] for hit in results], ["pop"])
        self.assertEqual(self.retriever.search("hiphop，节奏快", genre="Popping"), [])
        self.assertEqual(self.retriever.search("嘻哈", genre="Middle Hip-Hop")[0].sample["clip_id"], "middle")
        with self.assertRaisesRegex(ValueError, "未知舞种"):
            self.retriever.search("", genre="Waltz")


if __name__ == "__main__":
    unittest.main()
