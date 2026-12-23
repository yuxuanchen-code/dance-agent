"""Aggregate a complete, paired benchmark from two per-clip score files."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
SEEDS = (42, 43)
COLUMNS = ("bas", "motion_beat_hit_rate", "beat_f1", "jerk_p95_m_s3", "foot_slide_cm_s")


def read_rows(path):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["case_id"], row["condition"])
            if key in rows or None in row or None in row.values():
                raise ValueError(f"Duplicate or incomplete score row in {path} {key}")
            rows[key] = row
    return rows


def design():
    meta = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    tracks = [c["id"] for c in meta["cases"]]
    expected = {(c["id"], k) for c in meta["cases"] for k in ("A", "B", *c["prompts"])}
    if (tuple(meta["seeds"]) != SEEDS or len(set(tracks)) != 15 or len(tracks) != 15
            or len(expected) != 49):
        raise ValueError("Expected 15 distinct tracks, two seeds and 49 rows per seed.")
    return tracks, expected


def aggregate(folder):
    tracks, expected = design()
    runs = {z: read_rows(folder / f"seed{z}" / "per_clip.csv") for z in SEEDS}
    for seed, rows in runs.items():
        if rows.keys() != expected:
            raise ValueError(f"Seed {seed} is incomplete or has unexpected conditions. "
                             "The report needs the full 15-track run, including C2 on E08–E11.")
    for case in tracks:
        if runs[42][case, "A"] != runs[43][case, "A"]:
            raise ValueError(f"Fixed playback differs between seeds for {case}.")

    def number(row, name):
        value = float(row[name])
        if not math.isfinite(value):
            raise ValueError(f"Invalid {name} in {row['case_id']} {row['condition']}")
        return value

    def track_average(track, method, name):
        seeds = (42,) if method == "A" else SEEDS
        return mean(number(runs[z][track, method], name) for z in seeds)

    main = {}
    for method in ("A", "B", "C1"):
        main[method] = {
            name: mean(track_average(t, method, name) for t in tracks)
            for name in COLUMNS
        }
    generated = [r for rows in runs.values() for (_, k), r in rows.items() if k != "A"]
    return {
        "n_tracks": len(tracks),
        "seeds": list(SEEDS),
        "table_1": main,
        "bas_gain_B_over_A": main["B"]["bas"] - main["A"]["bas"],
        "bas_gain_C1_over_B": main["C1"]["bas"] - main["B"]["bas"],
        "tracks_B_above_A": sum(track_average(t, "B", "bas") > track_average(t, "A", "bas")
                                for t in tracks),
        "jerk_reduction_B_vs_A": 1 - main["B"]["jerk_p95_m_s3"] / main["A"]["jerk_p95_m_s3"],
        "n_generated": len(generated),
        "max_anchor_error_mm": max(number(r, "anchor_max_position_error_mm") for r in generated),
        "mean_boundary_jump_p95_m_s": {
            k: mean(track_average(t, k, "transition_speed_jump_p95_m_s") for t in tracks)
            for k in ("B", "C1")
        },
    }


def print_table(result):
    print("\nTable 1    15 tracks, seeds 42 and 43, fixed A counted once per track")
    print("Method       BAS    Hit rate    Beat F1    Jerk P95 (m/s^3)    Slide (cm/s)")
    for k, cols in result["table_1"].items():
        bas, hit, f1, jerk, slide = (cols[c] for c in COLUMNS)
        print(f"{k:6} {bas:9.4f} {hit:11.2%} {f1:10.4f} {jerk:18.2f} {slide:15.2f}")
    print(f"\nB beats A on BAS for {result['tracks_B_above_A']}/{result['n_tracks']} tracks "
          f"(mean change {result['bas_gain_B_over_A']:+.4f}).")
    print(f"C1 minus B on BAS  {result['bas_gain_C1_over_B']:+.4f}")
    print(f"B vs A jerk reduction  {result['jerk_reduction_B_vs_A']:.1%}")
    print(f"Maximum fixed-joint error over {result['n_generated']} generated clips  "
          f"{result['max_anchor_error_mm']:.6f} mm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "recomputed",
                        help="Directory containing seed42/per_clip.csv and seed43/per_clip.csv")
    args = parser.parse_args()
    try:
        print_table(aggregate(args.results))
    except (ValueError, OSError, KeyError, ZeroDivisionError) as exc:
        parser.exit(2, f"Cannot aggregate the experiment. {exc}\n")


if __name__ == "__main__":
    main()

