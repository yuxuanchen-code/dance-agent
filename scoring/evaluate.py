"""Score the C3 benchmark from exported 3D joint tracks and optional blind votes."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean

import numpy as np

from blind_ratings import summarize_votes
from motion_metrics import score_motion


PACK = Path(__file__).resolve().parent
CONDITIONS = ("A", "B", "C1", "C2")
PAIRS = (("A", "B"), ("B", "C1"), ("C1", "C2"))
LABEL_COLUMNS = {"case_id", "condition", "expected_genre", "predicted_genre", "matches_expected_genre"}


def read_manifest(path):
    with path.open(encoding="utf-8") as file:
        manifest = json.load(file)
    cases = manifest["cases"]
    duration = float(manifest["clip_duration_s"])
    if not math.isfinite(duration) or duration <= 0 or not cases:
        raise ValueError("The manifest needs a positive duration and at least one case.")
    names = [case["id"] for case in cases]
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in names):
        raise ValueError("Case IDs may contain letters, digits, hyphens and underscores.")
    if len(set(names)) != len(names):
        raise ValueError("The track manifest has duplicate case IDs.")
    return cases, duration


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare(args):
    from beat_reference import prepare_beats

    cases, _ = read_manifest(args.manifest)
    result = prepare_beats(cases, args.manifest.parent)
    write_json(args.output, result)
    print(f"Reference beats saved to {args.output}")


def score_clip(path, args, duration, beats, accents, expected_genre):
    with np.load(path, allow_pickle=False) as data:
        joints = data["joints"] if "joints" in data else data["full_pose"]
        fps = float(data["fps"].item()) if "fps" in data else args.fps
        if not math.isclose(fps, args.fps, abs_tol=1e-6):
            raise ValueError(f"Motion runs at {fps:g} fps. Scoring expects {args.fps:g} fps.")
        if joints.ndim != 3 or joints.shape[-1] != 3:
            raise ValueError("Expected joint positions of shape [frames, joints, 3].")
        frames, joint_count, _ = joints.shape
        if abs(frames - duration * fps) > 0.5:
            raise ValueError(f"Expected a {duration:g} s motion, received {frames} frames.")
        metrics = score_motion(
            joints,
            fps,
            beats,
            feet=args.feet,
            up_axis="xyz".index(args.up_axis),
            floor_height=args.floor_height,
            root_index=args.root_index,
            motion_beats_s=data.get("motion_beats_s"),
            accent_candidates_s=accents,
            anchor_mask=data.get("anchor_mask"),
            reference_joints=data.get("reference_joints"),
            transition_frames=data.get("transition_frames"),
        )
        predicted = str(data["predicted_genre"].item()) if expected_genre and "predicted_genre" in data else None
    genre_record = {}
    if expected_genre:
        actual_label = re.sub(r"[^a-z]", "", predicted.lower()) if predicted else ""
        target_label = re.sub(r"[^a-z]", "", expected_genre.lower())
        genre_record = {
            "expected_genre": expected_genre,
            "predicted_genre": predicted,
            "matches_expected_genre": actual_label == target_label if predicted else None,
        }
    return metrics, genre_record, joint_count


def summarize_conditions(rows, keys):
    summary = {}
    for condition in CONDITIONS:
        group = [row for row in rows if row["condition"] == condition]
        if not group:
            continue
        metrics = {}
        for key in keys:
            values = [row[key] for row in group if row[key] is not None]
            metrics[key] = {"mean": mean(values) if values else None, "n": len(values)}
        summary[condition] = {"n_clips": len(group), "metrics": metrics}
    return summary


def summarize_pairs(rows, keys):
    lookup = {(row["case_id"], row["condition"]): row for row in rows}
    case_ids = sorted({row["case_id"] for row in rows})
    summary = {}
    for baseline, comparison in PAIRS:
        pairs = [
            (lookup[(case_id, baseline)], lookup[(case_id, comparison)])
            for case_id in case_ids
            if (case_id, baseline) in lookup and (case_id, comparison) in lookup
        ]
        if not pairs:
            continue
        metrics = {}
        for key in keys:
            deltas = [end[key] - start[key] for start, end in pairs if start[key] is not None and end[key] is not None]
            metrics[key] = {"mean_delta": mean(deltas) if deltas else None, "n": len(deltas)}
        summary[f"{comparison}_minus_{baseline}"] = {"n_pairs": len(pairs), "metrics": metrics}
    return summary


def score(args):
    if not math.isfinite(args.fps) or args.fps <= 0 or not math.isfinite(args.floor_height):
        raise ValueError("Frame rate must be positive and floor height finite.")
    cases, duration = read_manifest(args.manifest)
    with args.beats.open(encoding="utf-8") as file:
        beat_data = json.load(file)
    inputs = [
        (case, condition, args.motions / f"{case['id']}_{condition}.npz")
        for case in cases
        for condition in (CONDITIONS if "C2" in case["prompts"] else CONDITIONS[:3])
    ]
    missing = [path.name for _, _, path in inputs if not path.is_file()]
    if missing and not args.allow_missing:
        raise ValueError(f"Missing {len(missing)} motion files, including {', '.join(missing)}. Use --allow-missing to score a subset.")
    rows = []
    genre_rows = []
    joint_count = None
    for case, condition, path in inputs:
        if not path.is_file():
            continue
        case_id = case["id"]
        expected_genre = case.get("expected_audio_genre") if condition == "B" else None
        try:
            metrics, genre, joints = score_clip(
                path, args, duration, beat_data["beats"][case_id],
                case.get("accent_candidates_s"), expected_genre,
            )
        except (KeyError, OSError, ValueError) as error:
            raise ValueError(f"{path.name}：{error}") from error
        if joint_count is not None and joints != joint_count:
            raise ValueError(f"{path.name} has a different joint count. Use the same skeleton and joint order.")
        joint_count = joints
        rows.append({"case_id": case_id, "condition": condition, **metrics, **genre})
        if genre:
            genre_rows.append({"case_id": case_id, **genre})
    if not rows:
        raise ValueError(f"No motion files to score in {args.motions}.")
    votes = summarize_votes(args.votes, cases) if args.votes else None
    names = list(dict.fromkeys(key for row in rows for key in row))
    keys = [key for key in names if key not in LABEL_COLUMNS]
    analysis = {
        "expected_clips": len(inputs),
        "scored_clips": len(rows),
        "missing_clips": missing,
        "clip_duration_s": duration,
        "fps": args.fps,
        "joint_count": joint_count,
        "up_axis": args.up_axis,
        "floor_height_m": args.floor_height,
        "foot_joint_indices": args.feet,
        "root_joint_index": args.root_index,
        "beat_reference_method": beat_data.get("method"),
        "conditions": summarize_conditions(rows, keys),
        "matched_deltas": summarize_pairs(rows, keys),
        "audio_to_genre": genre_rows,
    }
    if votes is not None:
        analysis["blind_votes"] = votes
    write_json(args.out / "summary.json", analysis)
    with (args.out / "per_clip.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Scored {len(rows)}/{len(inputs)} clips. Output in {args.out}")


def blind(args):
    cases, _ = read_manifest(args.manifest)
    write_json(args.output, summarize_votes(args.votes, cases))
    print(f"Blind ratings saved to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    paths = argparse.ArgumentParser(add_help=False)
    paths.add_argument("--manifest", type=Path, default=PACK / "cases.json")

    beat_cmd = sub.add_parser("prepare-beats", parents=[paths], help="Extract reference beats from audio")
    beat_cmd.add_argument("--output", type=Path, default=Path("beats.generated.json"))
    beat_cmd.set_defaults(run=prepare)

    score_cmd = sub.add_parser("score", parents=[paths], help="Calculate motion scores and optional blind ratings")
    score_cmd.add_argument("--motions", type=Path, required=True, help="Directory with motion files such as E01_A.npz")
    score_cmd.add_argument("--out", type=Path, default=Path("results"))
    score_cmd.add_argument("--beats", type=Path, default=PACK / "beats.json")
    score_cmd.add_argument("--votes", type=Path)
    score_cmd.add_argument("--allow-missing", action="store_true", help="Score only available motion files")
    score_cmd.add_argument("--fps", type=float, default=30)
    score_cmd.add_argument("--up-axis", choices="xyz", default="z")
    score_cmd.add_argument("--floor-height", type=float, default=0, help="Vertical floor coordinate in meters")
    score_cmd.add_argument("--feet", type=int, nargs=4, default=[7, 10, 8, 11], metavar=("L_ANKLE", "L_TOE", "R_ANKLE", "R_TOE"))
    score_cmd.add_argument("--root-index", type=int, default=0)
    score_cmd.set_defaults(run=score)

    blind_cmd = sub.add_parser("blind", parents=[paths], help="Summarize blind style preferences")
    blind_cmd.add_argument("--votes", type=Path, required=True)
    blind_cmd.add_argument("--output", type=Path, default=Path("blind_summary.json"))
    blind_cmd.set_defaults(run=blind)
    args = parser.parse_args()
    try:
        args.run(args)
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Scoring failed. {error}\n")


if __name__ == "__main__":
    main()
