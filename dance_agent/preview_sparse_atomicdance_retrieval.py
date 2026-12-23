"""Retrieve spaced, beat-aligned action clips with an optional text instruction."""

import argparse
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

if __package__:
    from .build_atomicdance_index import DEFAULT_TRAIN_DIR, PROJECT_ROOT, load_clip, open_motion
    from .retrieve_atomicdance_to_beats import (DEFAULT_INDEX, action_accent_percentiles, prepare_clips,
                                             rank_candidates, read_analysis)
else:
    from build_atomicdance_index import DEFAULT_TRAIN_DIR, PROJECT_ROOT, load_clip, open_motion
    from retrieve_atomicdance_to_beats import (DEFAULT_INDEX, action_accent_percentiles, prepare_clips,
                                              rank_candidates, read_analysis)


FPS = 30
VIDEO_SIZE = 600
RECENT_NEIGHBORS = 3
DEFAULT_MOTION_CHANGE = DEFAULT_INDEX.with_name("motion_change.json")
SCORE_WEIGHTS = {"music": 0.70, "novelty": 0.15, "motion_consistency": 0.15}
SAMPLING_TEMPERATURE = 0.045
BASE_FIXED_FRACTION = 0.50
DEFAULT_MAX_FIXED_FRACTION = 0.56
DEFAULT_TAIL_WEIGHT = 0.12
DEFAULT_TEXT_WEIGHT = 0.30
TEXT_PRIORITY_RATIO = 0.80
DEFAULT_TEXT_SAMPLES = DEFAULT_INDEX.with_name("samples_with_captions.jsonl")
TAIL_WINDOW_FRAMES = 2 * FPS
TAIL_ALTERNATIVE_FRAMES = FPS // 2


def repetition_cost(item, chosen, history):
    """Penalize clips resembling recent history or actual timeline neighbors."""
    before = sorted((row for row in chosen if row["target_end_frame"] <= item["target_start_frame"]),
                    key=lambda row: -row["target_end_frame"])
    after = sorted((row for row in chosen if row["target_start_frame"] >= item["target_end_frame"]),
                   key=lambda row: row["target_start_frame"])
    current = item["clip"]
    source = current["source_name"].split("_slice", 1)[0]
    overlaps = []
    for neighbors in (before + list(reversed(history)), after):
        for distance, row in enumerate(neighbors[:RECENT_NEIGHBORS], 1):
            other = row["clip"]
            same_clip = current["clip_id"] == other["clip_id"]
            same_source = source == other["source_name"].split("_slice", 1)[0]
            same_label = current["atomic_label"] == other["atomic_label"]
            if same_clip or same_source or same_label:
                penalty = max(1.0 * same_clip, 0.55 * same_source, 0.35 * same_label) / distance
                overlaps.append({"clip_id": other["clip_id"], "same_clip": same_clip,
                                 "same_source": same_source, "same_label": same_label, "penalty": penalty})
    return sum(row["penalty"] for row in overlaps), overlaps


def change_similarity(first, second):
    maximum = max(first, second)
    return min(first, second) / maximum if maximum > 0 else 1.0


def score_segment(item, chosen, history, motion_changes, music_reference):
    pressure, repeats = repetition_cost(item, chosen, history)
    change = motion_changes[item["clip"]["clip_id"]]
    consistency = min((change_similarity(change, motion_changes[other["clip"]["clip_id"]]) for other in chosen), default=1.0)
    components = {"music": min(1.0, item["score"] / music_reference),
                  "novelty": 1.0 - min(1.0, pressure), "motion_consistency": consistency}
    score = sum(SCORE_WEIGHTS[name] * component for name, component in components.items())
    return {**item, "plan_score": score, "score_components": components, "repeated_with": repeats,
            "motion_change_m_s": change}


def plan_segments(analysis, clips, count, gap_frames, tolerance=1.0, *,
                  motion_changes, max_fixed_fraction=DEFAULT_MAX_FIXED_FRACTION,
                  tail_weight=DEFAULT_TAIL_WEIGHT, history=(), seed=None,
                  text_scores=None, text_weight=DEFAULT_TEXT_WEIGHT):
    """Choose qualified placements until the remaining music offers no worthwhile addition."""
    last_frame = math.floor(float(analysis["duration_seconds"]) * FPS + 1e-7)
    last_eligible_frame = last_frame - gap_frames
    free = [(gap_frames, last_eligible_frame)] if last_frame > 2 * gap_frames else []
    budget = math.floor(last_frame * max_fixed_fraction)
    base_budget = min(budget, math.floor(last_frame * BASE_FIXED_FRACTION))
    remaining = base_budget
    adding_coverage = False
    chosen = []
    used = set()
    floor_score = None
    music_reference = None
    seed = seed if seed is not None else random.SystemRandom().randrange(2**32)
    rng = random.Random(seed)
    pool_limit = max(8, math.ceil(last_frame / FPS * 3))
    sampled_pool_sizes = []
    strengths = action_accent_percentiles(clips)
    last_selected_end = 0
    placements = {}
    best_text_score = max(text_scores.values(), default=0.0) if text_scores is not None else 0.0

    def ranked_in(region, min_end=None):
        key = (region, min_end)
        if key not in placements:
            _, ranked, _ = rank_candidates(
                analysis, clips, FPS, tolerance, None, frame_window=region,
                min_end_frame=min_end, accent_percentiles=strengths,
            )
            placements[key] = [item for item in ranked if item["score"] > 0]
        return [item for item in placements[key]
                if item["clip"]["clip_id"] not in used and item["clip"]["num_frames"] <= remaining]

    def tail_coverage(end):
        return max(0.0, 1.0 - (last_eligible_frame - end) / TAIL_WINDOW_FRAMES)

    def selection_score(item):
        return item["selection_gain"] + item["tail_bonus"] + item.get("text_bonus", 0.0)

    while free and (count is None or len(chosen) < count):
        options = [(item, region) for region in free for item in ranked_in(region)]
        regular_count = len(options)
        if music_reference is None and options:
            # Keep the same music-score scale even when later rounds have less available space.
            music_reference = max(item["score"] for item, _ in options)

        # A clip's best unrestricted alignment can occur much earlier in the song.
        # Also consider valid placements close to the end of the available timeline.
        near_end = last_eligible_frame - TAIL_ALTERNATIVE_FRAMES
        if adding_coverage and tail_weight > 0 and last_selected_end < near_end:
            tail_region = next((region for region in free if region[1] == last_eligible_frame), None)
            if tail_region is not None and tail_region[0] < near_end:
                existing = {(item["clip"]["clip_id"], item["target_start_frame"]) for item, _ in options}
                options.extend((item, tail_region) for item in ranked_in(tail_region, near_end)
                               if (item["clip"]["clip_id"], item["target_start_frame"]) not in existing)

        peers = []
        for other in chosen:
            neighbors = [peer for peer in chosen if peer is not other]
            previous = score_segment(other, neighbors, history, motion_changes, music_reference)["plan_score"]
            peers.append((other, neighbors, previous))
        scored_options = []
        for item, region in options:
            scored = score_segment(item, chosen, history, motion_changes, music_reference)
            # Include the impact on existing segments when adding this candidate to the plan.
            peer_change = sum(score_segment(other, [*neighbors, item], history, motion_changes, music_reference)["plan_score"] - previous
                              for other, neighbors, previous in peers)
            gain = scored["plan_score"] + peer_change
            tail_bonus = 0.0
            if adding_coverage:
                tail_bonus = tail_weight * max(0.0, tail_coverage(item["target_end_frame"]) - tail_coverage(last_selected_end))
            scored_options.append(({**scored, "selection_gain": gain, "tail_bonus": tail_bonus}, region))
        if floor_score is None and regular_count:
            # Base the cutoff on feasible placements for this track, before filling its timeline.
            regular_scores = [item["selection_gain"] for item, _ in scored_options[:regular_count]]
            floor_score = max(0.0, float(np.quantile(regular_scores, 0.75)))
        if text_scores is not None:
            for item, _ in scored_options:
                score = text_scores.get(item["clip"]["clip_id"], 0.0)
                item["text_score"] = score
                item["text_bonus"] = text_weight * score / best_text_score if best_text_score else 0.0
                item["text_priority_match"] = score > 0 and score >= TEXT_PRIORITY_RATIO * best_text_score
        options = [(item, region) for item, region in scored_options
                   if item["selection_gain"] > 0 and selection_score(item) >= floor_score]
        if not options:
            if adding_coverage or budget == base_budget:
                break
            # First lay out the regular plan, then use the extra budget for additional placements.
            # This keeps a long closing clip from taking the budget for the earlier part of the song.
            remaining += budget - base_budget
            adding_coverage = True
            continue
        if text_scores is not None and text_weight > 0:
            # Widen the text pool only if it cannot supply an eligible placement in this round.
            strong = [(item, region) for item, region in options if item["text_priority_match"]]
            supported = [(item, region) for item, region in options if item["text_score"] > 0]
            options = strong or supported or options
        options.sort(key=lambda option: (-selection_score(option[0]), -option[0]["main_beat_matches"]))
        shortlist = []
        shortlisted = set()
        for item, region in options:
            clip_id = item["clip"]["clip_id"]
            if clip_id not in shortlisted:
                shortlist.append((item, region))
                shortlisted.add(clip_id)
            if len(shortlist) >= pool_limit:
                break
        highest = selection_score(shortlist[0][0])
        weights = [math.exp((selection_score(item) - highest) / SAMPLING_TEMPERATURE) for item, _ in shortlist]
        item, region = rng.choices(shortlist, weights=weights, k=1)[0]
        sampled_pool_sizes.append(len(shortlist))
        chosen.append(item)
        last_selected_end = max(last_selected_end, item["target_end_frame"])
        remaining -= item["clip"]["num_frames"]
        used.add(item["clip"]["clip_id"])
        free.remove(region)
        for start, end in (
            (region[0], item["target_start_frame"] - gap_frames),
            (item["target_end_frame"] + gap_frames, region[1]),
        ):
            if start < end:
                free.append((start, end))
    final = [score_segment(item, [other for other in chosen if other is not item], history, motion_changes, music_reference)
             for item in chosen]
    settings = {"max_fixed_fraction": max_fixed_fraction, "fixed_frame_budget": budget,
                "base_fixed_frame_budget": base_budget,
                "selection_score_floor": floor_score, "seed": seed, "candidate_pool_limit": pool_limit,
                "sampled_pool_sizes": sampled_pool_sizes, "score_weights": SCORE_WEIGHTS,
                "tail_weight": tail_weight, "tail_window_frames": TAIL_WINDOW_FRAMES,
                "tail_alternative_frames": TAIL_ALTERNATIVE_FRAMES,
                "music_score_reference": music_reference}
    return sorted(final, key=lambda item: item["target_start_frame"]), settings


def timeline_plan(analysis, segments, gap_frames, requested, settings, history):
    duration = float(analysis["duration_seconds"])
    total_frames = math.ceil(duration * FPS - 1e-7)
    blank_intervals = []
    cursor = 0
    for segment in [*segments, {"target_start_frame": total_frames, "target_end_frame": total_frames}]:
        start = segment["target_start_frame"]
        if start > cursor:
            blank_intervals.append({"start_frame": cursor, "end_frame": start,
                                    "start_seconds": round(cursor / FPS, 6), "end_seconds": round(start / FPS, 6)})
        cursor = segment["target_end_frame"]
    return {"track": analysis["name"], "source": analysis["source"], "audio_duration_seconds": duration,
            "fps": FPS, "total_frames": total_frames, "min_gap_frames": gap_frames,
            "max_segments": requested, "playback_rate": 1.0, **settings,
            "recent_clip_ids": [item["clip"]["clip_id"] for item in history],
            "segments": segments, "blank_intervals": blank_intervals}


def source_audio(analysis, work):
    if analysis.get("source_archive"):
        destination = work / "source.wav"
        with ZipFile(analysis["source_archive"]) as archive:
            with archive.open(analysis["source_member"]) as original, destination.open("wb") as target:
                shutil.copyfileobj(original, target)
        return destination
    return Path(analysis["source"])


def decode_frames(video):
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-threads", "1", "-i", str(video), "-map", "0:v:0",
         "-pix_fmt", "rgb24", "-f", "rawvideo", "-threads", "1", "-"], stdout=subprocess.PIPE,
    )


def encode_timeline(parts, analysis, audio, video):
    """Use explicit frame counts for every action and white gap."""
    frame_bytes = VIDEO_SIZE * VIDEO_SIZE * 3
    white = b"\xff" * frame_bytes
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{VIDEO_SIZE}x{VIDEO_SIZE}", "-framerate", str(FPS), "-i", "pipe:0",
        "-ss", str(analysis.get("source_start_seconds", 0)), "-t", str(analysis["duration_seconds"]),
        "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-g", "1",
        "-crf", "17", "-threads", "2", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart", str(video),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for action, count in parts:
            if action is None:
                for _ in range(count):
                    encoder.stdin.write(white)
                continue
            with decode_frames(action) as decoder:
                for _ in range(count):
                    pixels = decoder.stdout.read(frame_bytes)
                    if len(pixels) != frame_bytes:
                        raise ValueError("Rendered action ended before its planned frame count")
                    encoder.stdin.write(pixels)
                if decoder.stdout.read(1) or decoder.wait() != 0:
                    raise ValueError("Rendered action differs from its planned frame count")
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise ValueError("Could not encode the preview timeline")


def verify_preview(video, occupied, expected_marks, duration):
    """Check the encoded gaps, highlighted frames, and full audio duration."""
    frame_bytes = VIDEO_SIZE * VIDEO_SIZE * 3
    marks = []
    frame = 0
    with decode_frames(video) as decoder:
        while pixels := decoder.stdout.read(frame_bytes):
            if len(pixels) != frame_bytes or frame >= len(occupied):
                raise ValueError("Unexpected video frame size or count")
            rgb = np.frombuffer(pixels, dtype=np.uint8)
            if not occupied[frame]:
                if rgb.min() < 253:
                    raise ValueError(f"Expected a white frame at {frame}")
            else:
                if np.count_nonzero(rgb < 225) < 150:
                    raise ValueError(f"Expected a rendered action at frame {frame}")
                red, green, blue = rgb.reshape(VIDEO_SIZE, VIDEO_SIZE, 3).astype(np.int16).transpose(2, 0, 1)
                if np.count_nonzero((red > 145) & (red - green > 24) & (green - blue > 75) & (blue < 90)) > 65:
                    marks.append(frame)
            frame += 1
        if decoder.wait() != 0 or frame != len(occupied) or marks != expected_marks:
            raise ValueError("Encoded video does not match the timeline and selected beat markers")
    audio_duration = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(video)], text=True,
    ).strip()
    if not audio_duration or abs(float(audio_duration) - duration) > 1 / FPS:
        raise ValueError("Preview audio duration does not match the analyzed music")


def render_preview(analysis, segments, output, gap_frames, requested, *, settings, history=()):
    if __package__:
        from .atomicdance_motion import AtomicDanceDecoder
        from .render_atomicdance_clips import anchor_frame_styles
        from .smoke_common import render_skeleton_video
    else:
        from atomicdance_motion import AtomicDanceDecoder
        from render_atomicdance_clips import anchor_frame_styles
        from smoke_common import render_skeleton_video

    plan = timeline_plan(analysis, segments, gap_frames, requested, settings, history)
    duration = plan["audio_duration_seconds"]
    total_frames = plan["total_frames"]
    occupied = np.zeros(total_frames, dtype=bool)
    expected_marks = []
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Choose a new preview directory: {output}")
    with TemporaryDirectory(prefix="atomicdance-sparse-render-") as scratch, TemporaryDirectory(prefix=".sparse-preview-", dir=output.parent) as final:
        work, staged = Path(scratch), Path(final) / "preview"
        staged.mkdir()
        audio = source_audio(analysis, work)
        decoder = AtomicDanceDecoder(DEFAULT_TRAIN_DIR.parent) if segments else None
        motion = open_motion(DEFAULT_TRAIN_DIR) if segments else None
        parts = []
        cursor = 0

        def append_white(end):
            if end > cursor:
                parts.append((None, end - cursor))

        for i, segment in enumerate(segments):
            start, end = segment["target_start_frame"], segment["target_end_frame"]
            if start - cursor < gap_frames or end > total_frames - gap_frames:
                raise ValueError("Action interval violates the reserved timeline gap")
            append_white(start)
            clip = segment["clip"]
            joints = decoder(load_clip(motion, clip)[0])
            if len(joints) != end - start:
                raise ValueError(f"Planned duration differs from motion for {clip['clip_id']}")
            marks = [match["matched_clip_frame"] for match in segment["matches"]]
            styles = anchor_frame_styles({**clip, "anchors": [{"clip_frame": f} for f in marks]})
            expected_marks.extend(start + f for f in sorted(styles))
            video_part = work / f"action-{i:02d}.mp4"
            render_skeleton_video(joints, decoder.parents, video_part, clip["clip_id"], fps=FPS, frame_styles=styles)
            parts.append((video_part, end - start))
            occupied[start:end] = True
            cursor = end
            print(clip["clip_id"], f"{start / FPS:.2f}-{end / FPS:.2f}s", flush=True)
        append_white(total_frames)

        video = staged / "preview.mp4"
        encode_timeline(parts, analysis, audio, video)
        verify_preview(video, occupied, expected_marks, duration)
        (staged / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                          encoding="utf-8")
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path, help="Music analysis JSON")
    parser.add_argument("--track", required=True, help="Exact analyzed audio name")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX, help="JSON action library with beat anchors")
    parser.add_argument("--motion-change", type=Path, default=DEFAULT_MOTION_CHANGE, help="Measured motion change JSON")
    parser.add_argument("--segments", type=int, help="Optional cap on the number of retrieved segments")
    parser.add_argument("--seed", type=int, help="Random seed for sampling from similar beat matches")
    parser.add_argument("--max-fixed-fraction", type=float, default=DEFAULT_MAX_FIXED_FRACTION,
                        help="Maximum share of the timeline occupied by retrieved motion")
    parser.add_argument("--tail-weight", type=float, default=DEFAULT_TAIL_WEIGHT,
                        help="Bonus for reducing the unfilled tail; use 0 to disable")
    parser.add_argument("--gap-seconds", type=float, default=0.5, help="Minimum white gap, including both ends")
    parser.add_argument("--instruction", default="", help="Optional movement, style, or genre instruction")
    parser.add_argument("--text-samples", type=Path, default=DEFAULT_TEXT_SAMPLES, help="Text retrieval JSONL")
    parser.add_argument("--text-backend", choices=("hybrid", "embedding", "rules"), default="hybrid")
    parser.add_argument("--text-model-dir", type=Path, help="Local embedding checkpoint used for text retrieval")
    parser.add_argument("--text-device", default="cuda", help="Device for text retrieval")
    parser.add_argument("--text-weight", type=float, default=DEFAULT_TEXT_WEIGHT,
                        help="Maximum text bonus among rhythm-qualified placements")
    parser.add_argument("--style-feature-weight", type=float,
                        help="Feature weight for texture and amplitude in hybrid retrieval (default: 0.60)")
    parser.add_argument("--plan-only", action="store_true", help="Write the timeline JSON for EDGE without rendering")
    recent = parser.add_mutually_exclusive_group()
    recent.add_argument("--recent-plan", type=Path, help="Use the last clips of an earlier plan as recent history")
    recent.add_argument("--recent-clip-id", action="append", default=[],
                        help="Replay a saved recent_clip_ids entry, from oldest to newest; repeat for each ID")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if (args.segments is not None and args.segments < 1) or not math.isfinite(args.gap_seconds) or args.gap_seconds <= 0:
        parser.error("Expected a positive gap and, when provided, a positive segment cap")
    if not math.isfinite(args.max_fixed_fraction) or not 0 < args.max_fixed_fraction <= 1:
        parser.error("Expected --max-fixed-fraction in (0, 1]")
    if not math.isfinite(args.tail_weight) or not 0 <= args.tail_weight <= 1:
        parser.error("Expected --tail-weight in [0, 1]")
    if not math.isfinite(args.text_weight) or not 0 <= args.text_weight <= 1:
        parser.error("Expected --text-weight in [0, 1]")
    analysis = next((row for row in read_analysis([args.analysis]) if row["name"] == args.track), None)
    if analysis is None:
        parser.error(f"Unknown analyzed track: {args.track}")
    clips = list(prepare_clips(json.loads(args.index.read_text(encoding="utf-8"))))
    measured = json.loads(args.motion_change.read_text(encoding="utf-8"))
    motion_changes = measured["clips"]
    if measured["fps"] != FPS or any(
        clip["clip_id"] not in motion_changes or not math.isfinite(motion_changes[clip["clip_id"]])
        or motion_changes[clip["clip_id"]] < 0 for clip, _ in clips
    ):
        parser.error("Finite, nonnegative motion change values must cover the action library at 30 FPS")
    gap = math.ceil(args.gap_seconds * FPS)
    history = ()
    if args.recent_plan is not None:
        history = json.loads(args.recent_plan.read_text(encoding="utf-8"))["segments"][-RECENT_NEIGHBORS:]
    elif args.recent_clip_id:
        clip_by_id = {clip["clip_id"]: clip for clip, _ in clips}
        if len(args.recent_clip_id) > RECENT_NEIGHBORS or any(clip_id not in clip_by_id for clip_id in args.recent_clip_id):
            parser.error(f"Expected up to {RECENT_NEIGHBORS} known recent clip IDs")
        history = [{"clip": clip_by_id[clip_id]} for clip_id in args.recent_clip_id]
    instruction = args.instruction.strip()
    text_scores = None
    ranked_text = {}
    if instruction:
        sys.path.insert(0, str(PROJECT_ROOT))
        from dance_agent.motion_retrieval.retriever import DEFAULT_STYLE_FEATURE_WEIGHT, MotionRetriever

        feature_weight = DEFAULT_STYLE_FEATURE_WEIGHT if args.style_feature_weight is None else args.style_feature_weight
        try:
            retriever = MotionRetriever(args.text_samples, backend=args.text_backend, model_dir=args.text_model_dir,
                                        device=args.text_device, style_feature_weight=feature_weight)
            clip_ids = {clip["clip_id"] for clip, _ in clips}
            ranked_text = {match.sample["clip_id"]: match for match in retriever.search(instruction, top_k=None)
                           if match.sample["clip_id"] in clip_ids}
            text_scores = {clip_id: match.score for clip_id, match in ranked_text.items()}
        except (OSError, ValueError, RuntimeError) as error:
            parser.error(str(error))
    segments, settings = plan_segments(analysis, clips, args.segments, gap, seed=args.seed, motion_changes=motion_changes,
                                       max_fixed_fraction=args.max_fixed_fraction, tail_weight=args.tail_weight, history=history,
                                       text_scores=text_scores, text_weight=args.text_weight)
    if instruction:
        for item in segments:
            match = ranked_text.get(item["clip"]["clip_id"])
            if match is not None:
                item["text_caption"] = match.sample["caption"]
                item["source_genre"] = match.sample.get("source_genre")
        settings.update(instruction=instruction, text_backend=args.text_backend, text_weight=args.text_weight,
                        style_feature_weight=feature_weight,
                        text_samples=str(args.text_samples.resolve()),
                        text_priority_ratio=TEXT_PRIORITY_RATIO,
                        text_preferred_segments=sum(item["text_priority_match"] for item in segments),
                        text_matched_segments=sum(item["text_score"] > 0 for item in segments),
                        text_fallback_segments=sum(item["text_score"] == 0 for item in segments))
    if args.plan_only:
        plan = timeline_plan(analysis, segments, gap, args.segments, settings, history)
        serialized = json.dumps(plan, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        args.output_dir.mkdir(parents=True, exist_ok=False)
        (args.output_dir / "plan.json").write_text(serialized, encoding="utf-8")
        print((args.output_dir / "plan.json").resolve())
    else:
        render_preview(analysis, segments, args.output_dir, gap, args.segments, settings=settings, history=history)
        print((args.output_dir / "preview.mp4").resolve())


if __name__ == "__main__":
    main()
