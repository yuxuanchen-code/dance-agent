"""Recompute the two complete C3 benchmark runs and check every original CSV cell."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
SEEDS = (42, 43)
TOLERANCE = 1e-9


def read_rows(path):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["case_id"], row["condition"])
            if key in rows or None in row or None in row.values():
                raise ValueError(f"Duplicate or incomplete score row in {path} {key}")
            rows[key] = row
    return rows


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
    meta = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    expected = {(c["id"], k) for c in meta["cases"] for k in ("A", "B", *c["prompts"])}
    if tuple(meta["seeds"]) != SEEDS or len(meta["cases"]) != 15 or len(expected) != 49:
        raise ValueError("Expected the original 15-track, two-seed manifest")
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
        print(f"{label} verified, {check['rows']} rows, max absolute error {check['max_abs_error']:.3g}")
    report = {"abs_tolerance": TOLERANCE, "checks": checks}
    (args.out / "verification.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"Scoring or verification failed. {error}")
