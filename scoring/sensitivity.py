"""Keep each of 16 routines fixed across 15 tracks and compare with music-only B."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from baseline_plot import render
from motion_metrics import _detect_motion_beats, _timing_metrics, score_motion
from report import COLUMNS, SEEDS, design

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "sensitivity"
IDS = ("House", "HipHop", *(f"F{i:02d}" for i in range(1, 15)))
PHYSICAL = COLUMNS[3:]
TOL = 1e-9


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def motion_scores(joints, beats):
    return score_motion(joints, 30, beats, feet=[7, 10, 8, 11], up_axis=2, floor_height=0)


def describe_fixed(joints):
    """Summarize one fixed routine. No target track or prompt enters this step."""
    x = np.asarray(joints, dtype=np.float64)
    if x.shape != (600, 24, 3) or not np.isfinite(x).all():
        raise ValueError("Expected 600 frames of 24 finite 3D joint positions.")
    accents = _detect_motion_beats(np.diff(x, axis=0) * 30, 30)
    stats = motion_scores(x, [])
    return {"accent_frames": np.round(accents * 30, 1).tolist(),
            **{k: stats[k] for k in PHYSICAL}}


def load_joints(path):
    with np.load(path, allow_pickle=False) as f:
        x = f["joints"]
        if (x.shape != (600, 24, 3) or float(f["fps"].item()) != 30
                or not np.isfinite(x).all()):
            raise ValueError(f"Invalid 20-second motion in {path}")
        return x


def validate_inputs(rows):
    """Reject missing, duplicated, out-of-range or unlabelled candidate records."""
    if not isinstance(rows, list) or len(rows) != len(IDS):
        raise ValueError("Expected 16 fixed routines.")
    found = set()
    for row in rows:
        if set(row) != {"routine", "genre", "accent_frames", *PHYSICAL}:
            raise ValueError("Unexpected fixed-routine fields.")
        rid = row["routine"]
        if rid not in IDS or rid in found:
            raise ValueError(f"Unexpected or duplicate routine {rid}")
        found.add(rid)
        if not isinstance(row["genre"], str) or not row["genre"].strip():
            raise ValueError(f"Missing genre for {rid}")
        pos = np.asarray(row["accent_frames"], dtype=float)
        if (pos.ndim != 1 or pos.size == 0 or not np.all(np.isfinite(pos))
                or np.any(np.diff(pos) <= 0) or pos[0] < 1.5 or pos[-1] > 597.5
                or np.any(pos % 1 != 0.5)):
            raise ValueError(f"Invalid motion accents for {rid}")
        for field in PHYSICAL:
            if not math.isfinite(row[field]) or row[field] < 0:
                raise ValueError(f"Invalid {field} for {rid}")
    if len({tuple(r["accent_frames"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate motion accent sequence.")
    return {r["routine"]: r for r in rows}


def verify_main(records):
    spec = read(HERE / "baseline_A.json")
    if (spec["origin_id"], spec["style"]) != ("E15", "House"):
        raise ValueError("The main baseline must be E15 House.")
    x = load_joints(HERE / "seed42" / "E15_A.npz")
    if hashlib.sha256(x.astype("<f4", copy=False).tobytes()).hexdigest() != spec["track_sha256"]:
        raise ValueError("E15 joints differ from the benchmark.")
    actual = describe_fixed(x)
    saved = records["House"]
    if (saved["genre"] != "House" or saved["accent_frames"] != actual["accent_frames"]
            or any(abs(actual[k] - saved[k]) > TOL for k in PHYSICAL)):
        raise ValueError("House measurements do not match the retained motion.")


def average(scores):
    return {key: mean(r[key] for r in scores) for key in COLUMNS}


def compare():
    tracks, _ = design()
    beats = read(HERE / "beats.json")["beats"]
    if set(beats) != set(tracks):
        raise ValueError("Missing or extra track in the beat reference.")
    records = validate_inputs(read(DATA / "routines.json"))
    verify_main(records)
    # Each B take is scored once. Average scores, never joints, across seeds.
    music_only = {}
    for track in tracks:
        times = np.asarray(beats[track], dtype=float)
        if (times.ndim != 1 or not times.size or not np.all(np.isfinite(times))
                or np.any(np.diff(times) <= 0) or times[0] < 0 or times[-1] >= 20):
            raise ValueError(f"Invalid beats for {track}")
        music_only[track] = average([
            motion_scores(load_joints(HERE / f"seed{z}" / f"{track}_B.npz"), times)
            for z in SEEDS
        ])
    b = average(music_only.values())
    pairs, summary = [], []
    for rid in IDS:
        ref = records[rid]
        events = np.asarray(ref["accent_frames"]) / 30
        scores = []
        for track in tracks:
            timing = _timing_metrics(np.asarray(beats[track], dtype=float), events)
            fixed = {k: ref[k] if k in PHYSICAL else timing[k] for k in COLUMNS}
            scores.append(fixed)
            pairs.append({"routine": rid, "track": track, **fixed,
                          "b_bas": music_only[track]["bas"],
                          "b_minus_fixed_bas": music_only[track]["bas"] - fixed["bas"]})
        avg = average(scores)
        wins = sum(music_only[t]["bas"] > s["bas"] for t, s in zip(tracks, scores))
        summary.append({"routine": rid, "genre": ref["genre"], **avg,
                        "b_minus_fixed_bas": b["bas"] - avg["bas"], "b_tracks_higher_bas": wins})
    avg = average(summary)
    # Each candidate counts once, regardless of style or how often it beats B.
    counts = {k: sum(r[k] > b[k] if k in PHYSICAL else r[k] < b[k] for r in summary)
              for k in COLUMNS}
    results = {
        "tracks": len(tracks), "seeds": list(SEEDS), "routines": len(summary), "pairs": len(pairs),
        "music_only": b, "fixed_mean": avg,
        "b_minus_fixed_mean": {k: b[k] - avg[k] for k in COLUMNS},
        "b_better_routines": counts,
        "bas_ties": [r["routine"] for r in summary if r["bas"] == b["bas"]],
        "higher_bas_than_b": [r["routine"] for r in summary if r["bas"] > b["bas"]],
    }
    return pairs, summary, results


def verify_snapshot(name, rows):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        stored = list(csv.DictReader(stream))
    if len(rows) != len(stored):
        raise ValueError(f"Unexpected row count in {name}")
    for n, (new, ref) in enumerate(zip(rows, stored), 2):
        if new.keys() != ref.keys():
            raise ValueError(f"Unexpected columns at {name} line {n}")
        for k, value in new.items():
            if isinstance(value, str):
                match = value == ref[k]
            else:
                match = math.isclose(value, float(ref[k]), abs_tol=TOL, rel_tol=0)
            if not match:
                raise ValueError(f"Mismatch at {name} line {n}, column {k}")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "recomputed" / "sensitivity")
    args = parser.parse_args()
    try:
        pairs, summary, result = compare()
        verify_snapshot("pairs.csv", pairs)
        verify_snapshot("by_routine.csv", summary)
        out = args.out.resolve()
        if out == DATA.resolve() or DATA.resolve() in out.parents:
            parser.error("Choose an output directory outside the reference data.")
        out.mkdir(exist_ok=True, parents=True)
        (out / "baseline_sensitivity.svg").write_text(render(summary, result), encoding="utf-8")
        write_csv(out / "pairs.csv", pairs)
        write_csv(out / "by_routine.csv", summary)
        (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Sensitivity check failed. {exc}\n")
    print("Verified 16 fixed routines × 15 tracks. B averages seeds 42 and 43 within track.")
    print(f"Music-only B     BAS {result['music_only']['bas']:.4f}")
    for row in summary[:2]:
        print(f"{row['routine']:16} BAS {row['bas']:.4f}    B gain {row['b_minus_fixed_bas']:+.4f}"
              f"    B higher on {row['b_tracks_higher_bas']}/15 tracks")
    print(f"All fixed means  BAS {result['fixed_mean']['bas']:.4f}    "
          f"B gain {result['b_minus_fixed_mean']['bas']:+.4f}")
    print("Routines outperformed by B, based on each 15-track average")
    for k in COLUMNS:
        print(f"  {k:25} {result['b_better_routines'][k]:>2}/16")
    print("Higher BAS than B    " + ", ".join(result["higher_bas_than_b"]))
    print(f"Results in {args.out}")


if __name__ == "__main__":
    main()
