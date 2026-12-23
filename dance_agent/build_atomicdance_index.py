"""Index contiguous nonzero labels in the packed AtomicDance train split."""

import argparse
from collections import Counter
from itertools import pairwise
import json
from pathlib import Path
import tempfile

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_DIR = PROJECT_ROOT / "AtomicDance" / "atomic_aistpp" / "train"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "atomicdance_train"


def open_motion(train_dir=DEFAULT_TRAIN_DIR):
    """Memory-map the original motion array in read-only mode."""
    return np.load(Path(train_dir) / "motion.npy", mmap_mode="r", allow_pickle=False)


def iter_clip_index(index_path=DEFAULT_OUTPUT_DIR / "clips.jsonl", atomic_label=None):
    """Read JSONL records, optionally filtering by an integer class label."""
    with Path(index_path).open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            if atomic_label is None or record["atomic_label"] == atomic_label:
                yield record


def load_clip(motion, record):
    """Return (motion view, atomic label) for a record and its source array."""
    sample = record["sample_index"]
    start = record["start_frame"]
    end = record["end_frame"]
    if not 0 <= sample < motion.shape[0] or not 0 <= start < end <= motion.shape[1]:
        raise ValueError(f"Clip bounds are invalid: {record['clip_id']}")
    if record["num_frames"] != end - start:
        raise ValueError(f"Clip length does not match its bounds: {record['clip_id']}")
    clip = motion[sample, start:end]
    if clip.shape[0] != record["num_frames"]:
        raise ValueError(f"Motion slice has the wrong length: {record['clip_id']}")
    return clip, record["atomic_label"]


def anchor_bounds(event):
    """Return the inclusive frame bounds of an observed action accent."""
    if "hold_start_frame" in event:
        return event["hold_start_frame"], event["hold_end_frame"]
    return event["endpoint_start_frame"], event["endpoint_end_frame"]


def iter_intervals(sample_labels):
    """Yield (label, inclusive start, exclusive end) in frame order."""
    changes = np.flatnonzero(sample_labels[1:] != sample_labels[:-1]) + 1
    boundaries = [0, *changes.tolist(), len(sample_labels)]
    for start, end in pairwise(boundaries):
        label = int(sample_labels[start])
        if label:
            yield label, start, end


def build_index(train_dir, output_dir):
    """Validate packed train data and publish the index and counts together."""
    motion = open_motion(train_dir)
    labels = np.load(train_dir / "labels.npy", mmap_mode="r", allow_pickle=False)
    with (train_dir / "names.json").open(encoding="utf-8") as source:
        names = json.load(source)
    if (
        motion.ndim != 3
        or labels.ndim != 2
        or motion.shape[:2] != labels.shape
        or motion.shape[1] == 0
        or not isinstance(names, list)
        or len(names) != motion.shape[0]
        or not all(isinstance(name, str) for name in names)
    ):
        raise ValueError("Expected matching motion (samples, frames, channels), "
                         "labels (samples, frames), and one name per sample.")
    if labels.dtype.kind not in "iu" or np.any((labels < 0) | (labels > 100)):
        raise ValueError("Expected integer labels from 0 through 100.")

    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    frame_counts = Counter()
    with tempfile.TemporaryDirectory(prefix=".atomicdance-", dir=output_dir.parent) as scratch:
        staged = Path(scratch) / "index"
        staged.mkdir()
        with (staged / "clips.jsonl").open("w", encoding="utf-8") as index:
            for sample, (name, sample_labels) in enumerate(zip(names, labels)):
                for label, start, end in iter_intervals(sample_labels):
                    record = {
                        "clip_id": f"train_{sample:05d}_{start:03d}",
                        "atomic_label": label,
                        "sample_index": sample,
                        "source_name": name,
                        "start_frame": start,
                        "end_frame": end,
                        "num_frames": end - start,
                    }
                    if not np.all(sample_labels[start:end] == label):
                        raise ValueError(f"Clip labels do not match: {record['clip_id']}")
                    load_clip(motion, record)
                    index.write(json.dumps(record, ensure_ascii=False) + "\n")
                    counts[label] += 1
                    frame_counts[record["num_frames"]] += 1

        stats = {
            "split": "train",
            "motion_shape": list(motion.shape),
            "labels_shape": list(labels.shape),
            "name_count": len(names),
            "clip_count": sum(counts.values()),
            "clips_by_atomic_label": {label: counts[label] for label in range(1, 101)},
            "clips_by_num_frames": dict(sorted(frame_counts.items())),
        }
        with (staged / "stats.json").open("w", encoding="utf-8") as destination:
            json.dump(stats, destination, indent=2)
            destination.write("\n")
        staged.rename(output_dir)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    try:
        stats = build_index(args.train_dir, args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    print(f"Indexed {stats['clip_count']} clips in {args.output_dir}")


if __name__ == "__main__":
    main()
