"""Measure joint speed and source music tempo for the curated motion library."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .retriever import DEFAULT_SAMPLES, _read_samples


OUTPUT = DEFAULT_SAMPLES.with_name("style_features.json")
PROJECT = Path(__file__).resolve().parents[2]
# Root, ankles, chest, and wrists cover both traveling and in-place movements.
SPEED_JOINTS = [0, 7, 8, 9, 20, 21]


def estimate_bpm(beat_frames, fps):
    intervals = np.diff(beat_frames)
    if len(intervals) < 3:
        return None
    median = np.median(intervals)
    consistent = intervals[np.abs(intervals - median) <= 2]
    if len(consistent) < 3 or len(consistent) / len(intervals) < 0.65:
        return None
    return round(60 * fps / float(consistent.mean()), 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    sys.path.append(str(PROJECT / "repos" / "pytorch3d"))
    from dance_agent.atomicdance_motion import FPS, AtomicDanceDecoder
    from dance_agent.build_atomicdance_index import DEFAULT_TRAIN_DIR, load_clip, open_motion
    from scripts.find_atomicdance_pose_hits import smooth_positions, source_beat_frames

    torch.set_num_threads(min(2, torch.get_num_threads()))
    motion = open_motion()
    music = np.load(DEFAULT_TRAIN_DIR / "music.npy", mmap_mode="r", allow_pickle=False)
    decoder = AtomicDanceDecoder(DEFAULT_TRAIN_DIR.parent)
    samples = sorted(_read_samples(args.samples), key=lambda row: (row["sample_index"], row["start_frame"]))
    profiles = {}
    tempos = {}
    for count, sample in enumerate(samples, 1):
        fps = sample.get("fps", FPS)
        poses = smooth_positions(decoder(load_clip(motion, sample)[0]))
        if len(poses) < 2 or not np.isfinite(poses).all():
            raise ValueError(f"Invalid joint positions in {sample['clip_id']}")
        velocity = np.diff(poses[:, SPEED_JOINTS], axis=0) * fps
        speed = round(float(np.linalg.norm(velocity, axis=-1).mean()), 4)
        source = sample["sample_index"], fps
        if source not in tempos:
            tempos[source] = estimate_bpm(source_beat_frames(music, sample), fps)
        profiles[sample["clip_id"]] = {"speed_m_s": speed, "music_bpm": tempos[source]}
        if count % 250 == 0:
            print(f"Measured {count}/{len(samples)}", flush=True)

    data = {"samples_sha256": hashlib.sha256(args.samples.read_bytes()).hexdigest(), "clips": profiles}
    with NamedTemporaryFile("w", encoding="utf-8", dir=args.output.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            json.dump(data, output, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            output.write("\n")
            output.close()
            os.replace(temporary, args.output)
        finally:
            temporary.unlink(missing_ok=True)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
