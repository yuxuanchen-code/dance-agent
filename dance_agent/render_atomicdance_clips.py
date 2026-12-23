"""Render indexed AtomicDance train clips as EDGE skeleton MP4s on CPU."""

import argparse
from collections import defaultdict
from pathlib import Path
import random
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .build_atomicdance_index import DEFAULT_OUTPUT_DIR, DEFAULT_TRAIN_DIR, iter_clip_index, load_clip, open_motion
    from .smoke_common import render_skeleton_video
else:
    from build_atomicdance_index import DEFAULT_OUTPUT_DIR, DEFAULT_TRAIN_DIR, iter_clip_index, load_clip, open_motion
    from smoke_common import render_skeleton_video


ANCHOR_COLOR = "#d99d00"


def select_clips(index_path, clip_ids, labels, count, seed, per_label=1):
    if per_label < 1:
        raise ValueError("Clips per label must be at least 1")
    if clip_ids:
        if per_label != 1:
            raise ValueError("--per-label is only used when sampling clips")
        requested = list(dict.fromkeys(clip_ids))
        wanted = set(requested)
        found = {
            record["clip_id"]: record
            for record in iter_clip_index(index_path)
            if record["clip_id"] in wanted
        }
        if missing := wanted.difference(found):
            raise ValueError(f"Unknown clip IDs: {', '.join(sorted(missing))}")
        return [found[clip_id] for clip_id in requested]

    by_label = defaultdict(list)
    for record in iter_clip_index(index_path):
        by_label[record["atomic_label"]].append(record)

    rng = random.Random(seed)
    if labels:
        chosen = list(dict.fromkeys(labels))
        if missing := set(chosen).difference(by_label):
            raise ValueError(f"Labels absent from index: {sorted(missing)}")
    else:
        if not 1 <= count <= len(by_label):
            raise ValueError(f"Count must be between 1 and {len(by_label)}")
        chosen = rng.sample(sorted(by_label), count)
    selected = []
    for label in chosen:
        candidates = by_label[label]
        if len(candidates) < per_label:
            raise ValueError(f"Label {label} has {len(candidates)} clips but {per_label} were requested")
        selected.extend(rng.sample(candidates, per_label))
    return selected


def anchor_frame_styles(record):
    if "anchors" not in record:
        raise ValueError(f"Missing anchors for {record['clip_id']}; choose an index with motion anchors")
    styles = {}
    num_frames = record["num_frames"]
    for anchor in record["anchors"]:
        frame = anchor["clip_frame"]
        if not 0 <= frame < num_frames:
            raise ValueError(f"Invalid anchor frame for {record['clip_id']}")
        styles[frame] = (ANCHOR_COLOR, 4, f"frame {frame:03d} | beat")
    return styles


def render_clips(records, data_root, output_dir, *, mark_anchors=False):
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    if any(not re.fullmatch(r"train_\d+_\d+", record["clip_id"], re.ASCII) for record in records):
        raise ValueError("Expected clip IDs of the form train_<sample_index>_<start_frame>")

    if __package__:
        from .atomicdance_motion import FPS, MOTION_DIM, AtomicDanceDecoder
    else:
        from atomicdance_motion import FPS, MOTION_DIM, AtomicDanceDecoder

    motion = open_motion(data_root / "train")
    if motion.ndim != 3 or motion.shape[-1] != MOTION_DIM:
        raise ValueError(f"Expected packed motion with {MOTION_DIM} channels, got {motion.shape}")

    decode = AtomicDanceDecoder(data_root)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".atomicdance-preview-", dir=output_dir.parent) as scratch:
        staged = Path(scratch) / "videos"
        staged.mkdir()
        videos = []
        for record in records:
            clip, label = load_clip(motion, record)
            joints = decode(clip)
            if not np.isfinite(joints).all():
                raise ValueError(f"Non-finite joints in {record['clip_id']}")
            clip_id = record["clip_id"]
            filename = f"{clip_id}.mp4"
            title = f"AtomicDance | class {label} | {clip_id}\n{record['source_name']}"
            frame_styles = anchor_frame_styles(record) if mark_anchors else None
            motion_label = "no detected anchor" if mark_anchors and not frame_styles else None
            render_skeleton_video(
                joints, decode.parents, staged / filename, title, fps=FPS,
                frame_styles=frame_styles, motion_label=motion_label,
            )
            videos.append(filename)
            print(f"{filename} | class {label} | {len(clip)} frames", flush=True)

        if len(videos) > 1:
            playlist = staged / "concat.txt"
            playlist.write_text("".join(f"file '{name}'\n" for name in videos), encoding="ascii")
            subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-f", "concat", "-safe", "1", "-i", str(playlist),
                    "-c:v", "copy", "-movflags", "+faststart", str(staged / "preview.mp4"),
                ],
                check=True,
            )
            playlist.unlink()
        staged.rename(output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selectors = parser.add_mutually_exclusive_group()
    selectors.add_argument("--clip-id", nargs="+", help="One or more clip IDs, in playback order")
    selectors.add_argument("--label", type=int, nargs="+", help="Sample clips from the requested labels")
    selectors.add_argument("--count", type=int, default=4, help="Sample this many distinct classes (default: 4)")
    parser.add_argument("--per-label", type=int, default=1, help="Clips to sample per label (default: 1)")
    parser.add_argument("--seed", type=int, default=42, help="Seed for sampling clips or classes")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_TRAIN_DIR.parent)
    parser.add_argument("--index", type=Path, default=DEFAULT_OUTPUT_DIR / "clips.jsonl")
    parser.add_argument("--mark-anchors", action="store_true", help="Highlight the final anchor frames")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the MP4s")
    args = parser.parse_args()

    try:
        records = select_clips(args.index, args.clip_id, args.label, args.count, args.seed, args.per_label)
        render_clips(records, args.data_root, args.output_dir, mark_anchors=args.mark_anchors)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"{error}\n")
    print(f"Videos saved to {args.output_dir}")


if __name__ == "__main__":
    main()
