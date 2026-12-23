"""Recompute the two complete C3 benchmark runs and check every original CSV cell."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

from report import SEEDS, aggregate, design, print_table, read_rows


HERE = Path(__file__).resolve().parent
TOLERANCE = 1e-9


def verify_house(expected):
    """Check exact joint positions before scoring. Playback uses a single House take."""
    spec = json.loads((HERE / "baseline_A.json").read_text(encoding="utf-8"))
    if (spec["origin_id"], spec["style"]) != ("E15", "House"):
        raise ValueError("Expected E15 House playback.")
    for z in SEEDS:
        for track, method in sorted(expected):
            if method != "A":
                continue
            path = HERE / f"seed{z}" / f"{track}_A.npz"
            with np.load(path, allow_pickle=False) as arrays:
                joints = arrays["joints"].astype("<f4", copy=False)
                digest = hashlib.sha256(joints.tobytes()).hexdigest()
                if (digest != spec["track_sha256"] or joints.shape != (600, 24, 3)
                        or float(arrays["fps"].item()) != 30):
                    raise ValueError(f"House baseline mismatch in {path}")
    print("Fixed playback verified against E15 House for both seeds.", flush=True)


def verify(reference, actual, expected):
    a, b = read_rows(reference), read_rows(actual)
    if a.keys() != expected or b.keys() != expected:
        raise ValueError(f"Track or condition mismatch between {reference} and {actual}")
    largest = 0.0
    for key, row in a.items():
        if b[key].keys() != row.keys():
            raise ValueError(f"Score column mismatch in {actual} {key}")
        for field, value in row.items():
            other = b[key][field]
            if value == other:
                continue
            try:
                error = abs(float(value) - float(other))
            except ValueError:
                error = math.inf
            if not math.isfinite(error) or error > TOLERANCE:
                raise ValueError(f"{key} {field} expected {value!r}, got {other!r}")
            largest = max(largest, error)
    return {"rows": len(a), "max_abs_error": largest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "recomputed",
                        help="Output folder (default: recomputed beside this script)")
    args = parser.parse_args()
    _, expected = design()
    verify_house(expected)
    if args.out.resolve() == HERE:
        parser.error("Choose an output directory separate from the stored trajectories.")
    checks = {}
    for seed in SEEDS:
        label = f"seed{seed}"
        folder = args.out / label
        subprocess.run([
            sys.executable, "-B", str(HERE / "evaluate.py"), "score",
            "--manifest", str(HERE / "manifest.json"), "--beats", str(HERE / "beats.json"),
            "--motions", str(HERE / label), "--out", str(folder),
            "--fps", "30", "--feet", "7", "10", "8", "11", "--up-axis", "z",
            "--floor-height", "0", "--root-index", "0",
        ], check=True)
        check = verify(HERE.parent / "data" / f"{label}.csv", folder / "per_clip.csv", expected)
        checks[label] = check
        print(f"{label} verified, {check['rows']} rows, max absolute error {check['max_abs_error']:.3g}", flush=True)
    result = aggregate(args.out)
    (args.out / "table1.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print_table(result)
    report = {"abs_tolerance": TOLERANCE, "checks": checks}
    (args.out / "verification.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"Scoring or verification failed. {error}")
