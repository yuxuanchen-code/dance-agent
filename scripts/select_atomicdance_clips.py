"""Select AtomicDance train clips using limits on decoded joint motion at 30 fps."""

import argparse
from collections import Counter, defaultdict
from itertools import islice
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import torch

from dance_agent.atomicdance_motion import FPS, MOTION_DIM, AtomicDanceDecoder
from dance_agent.build_atomicdance_index import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_TRAIN_DIR,
    PROJECT_ROOT,
    iter_clip_index,
    load_clip,
    open_motion,
)


DEFAULT_CURATED_DIR = PROJECT_ROOT / "data" / "atomicdance_train_curated"
DEFAULT_LIMITS = {
    "max_root_step_m": 0.10,
    "max_joint_step_m": 0.50,
    "max_isolated_step_m": 0.14,
    "max_joint_reversal_m": 0.10,
}
LABELS = range(1, 101)


def continuity_metrics(joints):
    """Return the largest displacements within a clip, with no endpoint wrap."""
    if not np.isfinite(joints).all():
        return None
    displacements = np.diff(joints, axis=0)
    frame_steps = np.linalg.norm(displacements, axis=-1)
    padded_steps = np.pad(frame_steps, ((1, 1), (0, 0)))
    preceding = padded_steps[:-2]
    following = padded_steps[2:]
    # Sustained movement has comparable speeds on adjacent steps.
    isolated_steps = frame_steps - 1.5 * np.maximum(preceding, following)
    # An out-and-back spike covers much more distance than its endpoint displacement.
    # Compare it with the steps immediately outside that two-step interval.
    two_step_distance = np.linalg.norm(displacements[:-1] + displacements[1:], axis=-1)
    detour = (frame_steps[:-1] + frame_steps[1:] - two_step_distance) * 0.5
    reversals = detour - np.maximum(preceding[:-1], following[1:])
    return {
        "max_root_step_m": float(frame_steps[:, 0].max(initial=0)),
        "max_joint_step_m": float(frame_steps.max(initial=0)),
        "max_isolated_step_m": float(isolated_steps.max(initial=0)),
        "max_joint_reversal_m": float(reversals.max(initial=0)),
    }


def evaluate_clips(motion, records, decode, batch_size=256):
    """Batch independent FK frames, then measure each original interval separately."""
    pending = iter(records)
    while batch := list(islice(pending, batch_size)):
        clips = [load_clip(motion, record)[0] for record in batch]
        joints = decode(np.concatenate(clips, axis=0))
        offset = 0
        for record, clip in zip(batch, clips):
            end = offset + len(clip)
            yield record, continuity_metrics(joints[offset:end])
            offset = end


def select_from_class(candidates, count, limits):
    def rank(record):
        score = max(record["continuity"][name] / limit for name, limit in limits.items())
        return score, record["clip_id"]

    seen_sources = set()
    distinct_sources = []
    remaining = []
    for record in sorted(candidates, key=rank):
        # Multiple packed windows can come from the same original dance.
        source = re.sub(r"_slice[0-9]+$", "", record["source_name"])
        if source in seen_sources:
            remaining.append(record)
        else:
            seen_sources.add(source)
            distinct_sources.append(record)
    return (distinct_sources + remaining)[:count]


def curate(index_path, data_root, output_dir, per_label, limits):
    if per_label < 1:
        raise ValueError("Clips per label must be at least 1")
    if any(not np.isfinite(limit) or limit <= 0 for limit in limits.values()):
        raise ValueError("Continuity limits must be positive and finite")
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")

    motion = open_motion(data_root / "train")
    if motion.ndim != 3 or motion.shape[-1] != MOTION_DIM:
        raise ValueError(f"Expected packed motion with {MOTION_DIM} channels, got {motion.shape}")

    counts = Counter()
    rejected = Counter()
    eligible = defaultdict(list)
    clip_ids = set()
    decode = AtomicDanceDecoder(data_root)
    for record, metrics in evaluate_clips(motion, iter_clip_index(index_path), decode):
        label = record["atomic_label"]
        clip_id = record["clip_id"]
        if label not in LABELS or clip_id in clip_ids:
            raise ValueError(f"Invalid class or duplicate ID in input index: {clip_id}")
        clip_ids.add(clip_id)
        counts[label] += 1
        if metrics is None:
            rejected["nonfinite_joints"] += 1
            continue
        violations = [name for name, limit in limits.items() if metrics[name] > limit]
        if violations:
            rejected.update(violations)
            continue
        eligible[label].append({**record, "continuity": metrics})

    shortages = {label: len(eligible[label]) for label in LABELS if len(eligible[label]) < per_label}
    if shortages:
        detail = ", ".join(f"{label}: {count}" for label, count in shortages.items())
        raise ValueError(f"Fewer than {per_label} eligible clips for classes {detail}")

    selected = [
        record
        for label in LABELS
        for record in select_from_class(eligible[label], per_label, limits)
    ]
    stats = {
        "fps": FPS,
        "per_label": per_label,
        "candidate_count": len(clip_ids),
        "eligible_count": sum(len(eligible[label]) for label in LABELS),
        "selected_count": len(selected),
        "continuity_limits": limits,
        "threshold_violations": dict(rejected),
        "classes": {
            label: {
                "candidates": counts[label],
                "eligible": len(eligible[label]),
                "selected": per_label,
            }
            for label in LABELS
        },
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".atomicdance-curation-", dir=output_dir.parent) as scratch:
        staged = Path(scratch) / "selection"
        staged.mkdir()
        with (staged / "clips.jsonl").open("w", encoding="utf-8") as destination:
            for record in selected:
                destination.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        with (staged / "stats.json").open("w", encoding="utf-8") as destination:
            json.dump(stats, destination, indent=2)
            destination.write("\n")
        staged.rename(output_dir)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=DEFAULT_OUTPUT_DIR / "clips.jsonl")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_TRAIN_DIR.parent)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CURATED_DIR)
    parser.add_argument("--per-label", type=int, default=20)
    parser.add_argument("--max-root-step-m", type=float, default=DEFAULT_LIMITS["max_root_step_m"])
    parser.add_argument("--max-joint-step-m", type=float, default=DEFAULT_LIMITS["max_joint_step_m"])
    parser.add_argument(
        "--max-isolated-step-m", type=float, default=DEFAULT_LIMITS["max_isolated_step_m"],
        help="Limit on a joint step's excess over 1.5 times the larger neighboring step",
    )
    parser.add_argument(
        "--max-joint-reversal-m", type=float, default=DEFAULT_LIMITS["max_joint_reversal_m"],
        help="Limit on half the two-step detour minus the larger adjacent step outside it",
    )
    args = parser.parse_args()
    limits = {name: getattr(args, name) for name in DEFAULT_LIMITS}
    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        stats = curate(args.index, args.data_root, args.output_dir, args.per_label, limits)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    print(f"{stats['candidate_count']} evaluated, {stats['eligible_count']} eligible, "
          f"{stats['selected_count']} selected in {args.output_dir}")


if __name__ == "__main__":
    main()
