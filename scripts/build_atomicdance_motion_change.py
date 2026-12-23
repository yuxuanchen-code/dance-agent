"""Measure the average short-window motion change of each curated clip."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from dance_agent.atomicdance_motion import FPS, AtomicDanceDecoder
from dance_agent.build_atomicdance_index import DEFAULT_TRAIN_DIR, iter_clip_index, load_clip, open_motion
from scripts.find_atomicdance_pose_hits import ENDPOINT_LOCAL_S, rms_distance, smooth_positions
from scripts.select_atomicdance_clips import DEFAULT_CURATED_DIR


def mean_motion_change(joints, fps=FPS):
    """Average the RMS difference between consecutive short-window joint velocities."""
    if len(joints) < 5 or not np.isfinite(joints).all():
        raise ValueError("Expected at least five finite poses")
    poses = smooth_positions(joints)[1:-1].astype(float)
    step = min(max(1, round(ENDPOINT_LOCAL_S * fps)), (len(poses) - 1) // 2)
    before = poses[step:-step] - poses[:-2 * step]
    after = poses[2 * step:] - poses[step:-step]
    return float(rms_distance(after - before).mean() * fps / step)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=DEFAULT_CURATED_DIR / "clips.jsonl")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_TRAIN_DIR.parent)
    parser.add_argument("--output", type=Path, default=DEFAULT_CURATED_DIR / "motion_change.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output file: {args.output}")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    clips = sorted(iter_clip_index(args.index), key=lambda row: (row["sample_index"], row["start_frame"]))
    motion = open_motion(args.data_root / "train")
    decoder = AtomicDanceDecoder(args.data_root)
    changes = {}
    for i, clip in enumerate(clips, 1):
        changes[clip["clip_id"]] = mean_motion_change(decoder(load_clip(motion, clip)[0]))
        if i % 500 == 0:
            print(f"Measured {i}/{len(clips)} clips", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".motion-change-", dir=args.output.parent) as directory:
        staged = Path(directory) / args.output.name
        staged.write_text(json.dumps({"fps": FPS, "window_frames": round(ENDPOINT_LOCAL_S * FPS),
                                      "clips": changes}, allow_nan=False) + "\n", encoding="utf-8")
        args.output.hardlink_to(staged)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
