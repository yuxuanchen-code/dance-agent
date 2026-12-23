"""Retrieve AtomicDance clips on the beat grid produced by music_analysis."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .build_atomicdance_index import PROJECT_ROOT, anchor_bounds, iter_clip_index
else:
    from build_atomicdance_index import PROJECT_ROOT, anchor_bounds, iter_clip_index


DEFAULT_INDEX = PROJECT_ROOT / "data" / "atomicdance_train_curated" / "pose_hits_music_calibrated.json"
MAIN_REWARD = 2.0
OBSERVED_SUBBEAT_REWARD = 1.0
INFERRED_SUBBEAT_REWARD = 0.85
UNMATCHED_ACTION_COST = 0.70
FALLBACK_ACTION_WEIGHT = 0.65
ACCENT_MISMATCH_COST = 0.45


@dataclass(frozen=True)
class Beat:
    seconds: float
    kind: str
    observed: bool
    downbeat: bool
    strength: float = 0.5

    @property
    def reward(self):
        if self.kind == "main":
            return MAIN_REWARD
        return OBSERVED_SUBBEAT_REWARD if self.observed else INFERRED_SUBBEAT_REWARD


def aist_music_id(name):
    match = re.search(r"(?:^|_)(m[A-Z]{2}[0-5])(?:_|$)", name)
    return match.group(1) if match else None


def read_music_beats(analysis, fps):
    """Read main beats and subdivisions, keeping main beats at coincident times."""
    duration = float(analysis["duration_seconds"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Expected a positive finite music duration")
    grid = analysis.get("beat_grid") or [{"time_seconds": time} for time in analysis.get("beats_seconds", [])]
    subdivisions = analysis.get("subbeats", ())
    main_strength = {row["time_seconds"]: row.get("strength", 0.5) for row in subdivisions if row.get("main_beat")}
    events = [
        Beat(float(row["time_seconds"]), "main", True, bool(row.get("downbeat")),
             float(main_strength.get(row["time_seconds"], row.get("strength", 0.5))))
        for row in grid
    ]
    events.extend(
        Beat(float(row["time_seconds"]), "subbeat", bool(row.get("observed")), False, float(row.get("strength", 0.5)))
        for row in subdivisions if not row.get("main_beat")
    )
    chosen = []
    for beat in sorted(events, key=lambda event: (-event.reward, not event.downbeat, event.seconds)):
        if math.isfinite(beat.seconds) and 0 <= beat.seconds < duration and all(
            abs(beat.seconds - earlier.seconds) >= 0.5 / fps for earlier in chosen
        ):
            chosen.append(beat)
    return sorted(chosen, key=lambda beat: beat.seconds)


def match_gains(frames, first, last, center, weight, rewards, tolerance):
    """Score real beat times against an action's observed window at one placement."""
    outside = np.maximum(0, np.maximum(first - frames, frames - last))
    span = max(center - first, last - center) + tolerance
    timing_cost = 0.25 * outside / tolerance + 0.20 * np.abs(frames - center) / span
    # Skipping an action forfeits this credit. Skipping any music beat is free.
    gain = weight * (rewards + UNMATCHED_ACTION_COST - timing_cost)
    return np.where(outside <= tolerance + 1e-9, gain, 0.0)


def ordered_assignment(gains):
    """Find the best ordered one-to-one matching, allowing gaps on both sides."""
    count, beats = gains.shape
    scores = np.zeros((count + 1, beats + 1))
    choices = np.zeros_like(scores, dtype=np.int8)
    for i in range(1, count + 1):
        for j in range(1, beats + 1):
            skip_action, skip_beat = scores[i - 1, j], scores[i, j - 1]
            use_pair = scores[i - 1, j - 1] + gains[i - 1, j - 1] if gains[i - 1, j - 1] > 0 else -1
            if use_pair >= max(skip_action, skip_beat):
                scores[i, j], choices[i, j] = use_pair, 2
            elif skip_action >= skip_beat:
                scores[i, j], choices[i, j] = skip_action, 0
            else:
                scores[i, j], choices[i, j] = skip_beat, 1

    pairs = []
    i, j = count, beats
    while i and j:
        decision = int(choices[i, j])
        if decision == 2:
            pairs.append((i - 1, j - 1))
        i -= decision != 1
        j -= decision != 0
    return float(scores[-1, -1]), pairs[::-1]


def best_placement(windows, positions, rewards, groups, starts, tolerance, *, accent_rewards=None):
    """Search integer clip starts while preserving the clip's original timing."""
    independent_scores, independent_beats = [], []
    for i, (first, last, center, weight) in enumerate(windows):
        if accent_rewards is None:
            # With equal rewards in a tier, only the nearest beat on each side can win.
            options = []
            for group in groups:
                right = np.searchsorted(positions[group], starts + center)
                options.extend((group[np.maximum(0, right - 1)], group[np.minimum(len(group) - 1, right)]))
            indices = np.array(options)
            gain = match_gains(positions[indices] - starts, first, last, center, weight, rewards[indices], tolerance)
        else:
            # Accent fit makes individual beats differ within a tier. Check each feasible beat.
            left = np.searchsorted(positions, starts + first - tolerance - 1e-9)
            right = np.searchsorted(positions, starts + last + tolerance + 1e-9, side="right")
            width = int((right - left).max())
            if not width:
                independent_scores.append(np.zeros(len(starts)))
                independent_beats.append(np.zeros(len(starts), dtype=int))
                continue
            possible = left + np.arange(width)[:, None]
            indices = np.minimum(possible, len(positions) - 1)
            gain = match_gains(positions[indices] - starts, first, last, center, weight, accent_rewards[i, indices], tolerance)
            gain[possible >= right] = 0.0
        best = np.argmax(gain, axis=0)
        column = np.arange(len(starts))
        independent_scores.append(gain[best, column])
        independent_beats.append(indices[best, column])

    independent_scores = np.array(independent_scores)
    independent_beats = np.array(independent_beats)
    upper = independent_scores.sum(axis=0)
    best_score, best_start, best_pairs = 0.0, None, []
    for slot in np.argsort(-upper, kind="stable"):
        if upper[slot] <= best_score + 1e-9:
            break
        start = int(starts[slot])
        actions = np.flatnonzero(independent_scores[:, slot])
        beats = independent_beats[actions, slot]
        if np.all(np.diff(beats) > 0):
            return float(upper[slot]), start, list(zip(actions.tolist(), beats.tolist()))

        # Only competing projections need the exact ordered matching.
        left = int(np.searchsorted(positions, start + min(row[0] for row in windows) - tolerance - 1e-9))
        right = np.searchsorted(positions, start + max(row[1] for row in windows) + tolerance + 1e-9, side="right")
        gains = np.array([
            match_gains(positions[left:right] - start, first, last, center, weight,
                        rewards[left:right] if accent_rewards is None else accent_rewards[i, left:right], tolerance)
            for i, (first, last, center, weight) in enumerate(windows)
        ])
        score, pairs = ordered_assignment(gains)
        if score > best_score:
            best_score, best_start = score, start
            best_pairs = [(i, j + left) for i, j in pairs]
    return best_score, best_start, best_pairs


def prepare_clips(records):
    for clip in records:
        count = int(clip["num_frames"])
        windows = []
        for anchor in clip["anchors"]:
            first, last = anchor_bounds(anchor)
            center = anchor["clip_frame"]
            if not 0 <= first <= center <= last < count:
                raise ValueError(f"Invalid action window for {clip['clip_id']}")
            weight = 1.0 if anchor["quality"] == "salient" else FALLBACK_ACTION_WEIGHT
            windows.append((first, last, center, weight))
        if windows:
            yield clip, windows


def action_accent_percentiles(clips):
    """Compare the scores on a common percentile scale within each detector type."""
    by_type = defaultdict(list)
    for clip, _ in clips:
        for anchor in clip["anchors"]:
            by_type[anchor["type"]].append(anchor["score"])
    distributions = {kind: np.sort(scores) for kind, scores in by_type.items()}
    by_clip = {}
    for clip, _ in clips:
        percentiles = []
        for anchor in clip["anchors"]:
            scores = distributions[anchor["type"]]
            left = np.searchsorted(scores, anchor["score"], side="left")
            right = np.searchsorted(scores, anchor["score"], side="right")
            percentiles.append((left + right) / (2 * len(scores)))
        by_clip[clip["clip_id"]] = np.array(percentiles)
    return by_clip


def rank_candidates(analysis, clips, fps, tolerance, top_k, *, frame_window=None,
                    min_end_frame=None, accent_percentiles=None):
    beats = read_music_beats(analysis, fps)
    duration_frames = math.floor(float(analysis["duration_seconds"]) * fps + 1e-7)
    first_frame, end_frame = frame_window if frame_window is not None else (0, duration_frames)
    if not 0 <= first_frame <= end_frame <= duration_frames:
        raise ValueError("Retrieval window must lie inside the analyzed audio")
    name = analysis["name"]
    music_id = analysis.get("music_id") or aist_music_id(name)
    positions = np.array([beat.seconds for beat in beats]) * fps
    rewards = np.array([beat.reward for beat in beats])
    beat_strength = np.array([beat.strength for beat in beats])
    groups = [np.flatnonzero(rewards == reward) for reward in np.unique(rewards)]
    ranked = []
    for clip, windows in clips:
        source = clip["source_name"].split("_slice", 1)[0]
        if source == name or (music_id and music_id == aist_music_id(source)):
            continue
        count = clip["num_frames"]
        earliest = first_frame if min_end_frame is None else max(first_frame, min_end_frame - count)
        if earliest + count > end_frame or not beats:
            continue
        if clip["fps"] != fps:
            raise ValueError(f"Unexpected frame rate for {clip['clip_id']}")
        starts = np.arange(earliest, end_frame - count + 1)
        accents = accent_percentiles[clip["clip_id"]] if accent_percentiles is not None else None
        mismatch = np.abs(accents[:, None] - beat_strength) if accents is not None else None
        accent_rewards = rewards - ACCENT_MISMATCH_COST * mismatch if mismatch is not None else None
        gain, start, pairs = best_placement(windows, positions, rewards, groups, starts, tolerance,
                                           accent_rewards=accent_rewards)
        if not pairs:
            continue
        total_weight = sum(window[3] for window in windows)
        score = (gain - UNMATCHED_ACTION_COST * total_weight) / total_weight ** 0.75
        matches = []
        for i, j in pairs:
            beat, target = beats[j], positions[j]
            first, last, center, _ = windows[i]
            action_frame = min(last, max(first, math.floor(target - start + 0.5)))
            timeline_frame = start + action_frame
            matches.append({
                "anchor_index": i,
                "motion_clip_frame": center,
                "matched_clip_frame": action_frame,
                "target_frame": timeline_frame,
                "beat_seconds": beat.seconds,
                "beat_type": beat.kind,
                "observed_subbeat": beat.observed if beat.kind == "subbeat" else None,
                "downbeat": beat.downbeat,
                "error_seconds": round(timeline_frame / fps - beat.seconds, 6),
                **({"motion_accent_percentile": float(accents[i]), "music_beat_strength": beat.strength,
                    "accent_difference": float(mismatch[i, j])} if mismatch is not None else {}),
            })
        ranked.append({
            "clip": {key: clip[key] for key in ("clip_id", "atomic_label", "sample_index", "source_name", "start_frame", "end_frame", "num_frames")},
            "target_start_frame": start,
            "target_end_frame": start + count,
            "target_start_seconds": round(start / fps, 6),
            "target_end_seconds": round((start + count) / fps, 6),
            "score": float(score),
            "action_anchor_count": len(windows),
            "matched_anchor_count": len(matches),
            "main_beat_matches": sum(match["beat_type"] == "main" for match in matches),
            "matches": matches,
        })
    ranked.sort(key=lambda item: (-item["score"], -item["main_beat_matches"], item["clip"]["clip_id"]))
    return beats, ranked[:top_k], len(ranked)


def read_analysis(paths):
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        yield from (data if isinstance(data, list) else [data])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path, nargs="+", help="One or more music analysis JSONs")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX, help="AtomicDance anchor JSON or JSONL")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=8, help="Randomly select from this many ranked clips")
    parser.add_argument("--seed", type=int, help="Seed for reproducible random selection")
    parser.add_argument("--tolerance-frames", type=float, default=1.0, help="Maximum distance from the action window, in 30 FPS frames")
    args = parser.parse_args()
    if args.top_k < 1 or not math.isfinite(args.tolerance_frames) or args.tolerance_frames < 0.5:
        parser.error("Expected --top-k >= 1 and a finite --tolerance-frames >= 0.5")
    if args.output.exists():
        parser.error(f"Choose a new output file: {args.output}")
    try:
        records = (json.loads(args.index.read_text(encoding="utf-8"))
                   if args.index.suffix == ".json" else iter_clip_index(args.index))
        clips = list(prepare_clips(records))
        seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2**32)
        rng = random.Random(seed)
        tracks = []
        for analysis in read_analysis(args.analysis):
            beats, candidates, count = rank_candidates(analysis, clips, 30, args.tolerance_frames, args.top_k)
            selected_rank = rng.randint(1, len(candidates)) if candidates else None
            tracks.append({
                "name": analysis["name"],
                "source": analysis.get("source"),
                "source_start_seconds": analysis.get("source_start_seconds", 0),
                "source_archive": analysis.get("source_archive"),
                "source_member": analysis.get("source_member"),
                "duration_seconds": analysis["duration_seconds"],
                "beat_backend": analysis.get("beat_backend"),
                "main_beats": sum(beat.kind == "main" for beat in beats),
                "subbeats": sum(beat.kind == "subbeat" for beat in beats),
                "matching_clip_count": count,
                "selected_rank": selected_rank,
                "candidates": candidates,
            })
            print(analysis["name"], "matching clips", count, "selected rank", selected_rank, flush=True)
        result = {"fps": 30, "seed": seed, "top_k": args.top_k, "tolerance_frames": args.tolerance_frames, "tracks": tracks}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".beat-retrieval-", dir=args.output.parent) as directory:
            staged = Path(directory) / args.output.name
            staged.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
            args.output.hardlink_to(staged)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{error}\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
