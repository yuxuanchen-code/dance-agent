"""Measure paired style changes and describe the saved control experiments."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
ENDS = [7, 8, 10, 11, 20, 21, 22, 23]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def archived_plans():
    header, *rows = map(json.loads, (DATA / "features.jsonl").read_text(encoding="utf-8").splitlines())
    if header["manifest_sha256"] != hashlib.sha256((HERE / "manifest.json").read_bytes()).hexdigest():
        raise ValueError("Motion plans do not belong to this test manifest.")
    plans = {(r["case_id"], r["condition"], r["seed"]): r for r in rows}
    if len(plans) != len(rows) or len(plans) != 68:
        raise ValueError("Expected 68 distinct plans.")
    return plans


def motion_controls(run_dir=None):
    """Measure speed and reach from final joint positions, using plans only for labels and intervals."""
    plans = archived_plans() if run_dir is None else {}
    meta = read(HERE / "manifest.json")
    texture, genres = {}, {}
    for case in meta["cases"]:
        cid = case["id"]
        for seed in meta["seeds"]:
            for key, prompt in case["prompts"].items():
                if cid not in ("E08", "E09", "E10", "E11"):
                    continue
                label = f"seed{seed}"
                if run_dir:
                    plan = read(run_dir / "raw" / label / cid / key / "retrieval" / "plan.json")
                    if plan["seed"] != seed or plan["instruction"] != prompt["text"]:
                        raise ValueError(f"Seed or prompt mismatch in {cid} {key} {label}")
                    clips = [(s["clip"]["clip_id"], s["target_start_frame"], s["target_end_frame"],
                              s.get("source_genre")) for s in plan["segments"]]
                    path = run_dir / "exported" / label / f"{cid}_{key}.npz"
                else:
                    clips = plans[cid, key, seed]["clips"]
                    path = HERE / label / f"{cid}_{key}.npz"
                with np.load(path, allow_pickle=False) as file:
                    joints = file["joints"].astype(np.float64)
                    known = file["anchor_mask"].reshape(-1)
                    fps = float(file["fps"].item())
                mask = np.zeros(600, dtype=bool)
                for _, start, end, _ in clips:
                    if not 0 <= start < end <= 600 or mask[start:end].any():
                        raise ValueError(f"Invalid interval in {path}")
                    mask[start:end] = True
                if (joints.shape != (600, 24, 3) or not np.isfinite(joints).all()
                        or fps != 30 or not np.array_equal(mask, known)):
                    raise ValueError(f"Invalid motion or mask in {path}")
                axis = prompt["style_axis"]
                if axis == "genre":
                    wanted = prompt["genre"].lower()
                    hits = sum(wanted in (genre or "").lower().replace("-", "") for *_, genre in clips)
                    genres[cid, key, seed] = (hits, len(clips))
                else:
                    speed = np.linalg.norm(np.diff(joints, axis=0) * fps, axis=2).mean()
                    reach = np.linalg.norm(joints[:, ENDS] - joints[:, :1], axis=2).mean()
                    texture[cid, seed, axis] = np.array([speed, reach])
    relaxed, crisp = [
        np.stack([texture[t, z, axis] for t in ("E08", "E09") for z in (42, 43)])
        for axis in ("relaxed_small", "crisp_large")
    ]
    prompt_delta = np.abs(crisp[:, 0] - relaxed[:, 0]).mean()
    seed_delta = np.mean([np.abs(a[1::2, 0] - a[::2, 0]).mean() for a in (relaxed, crisp)])
    print("Motion measurements on E08 and E09, paired by prompt meaning")
    print(f"Relaxed {relaxed[:, 0].mean():.3f} m/s, crisp {crisp[:, 0].mean():.3f} m/s "
          f"({crisp[:, 0].mean() / relaxed[:, 0].mean() - 1:+.1%})")
    print(f"Absolute change from prompt {prompt_delta:.3f} m/s, seed {seed_delta:.3f} m/s")
    if seed_delta:
        print(f"Prompt / seed change  {prompt_delta / seed_delta:.2f}x")
    print(f"Mean change in reach  {100 * (crisp[:, 1] - relaxed[:, 1]).mean():+.2f} cm")
    print("Source genre labels on E10 and E11")
    for (track, key, seed), (hits, total) in sorted(genres.items()):
        print(f"{track} {key} {seed}   {hits}/{total}")


def summarize_controls(folder):
    """Aggregate one measurement per track and one observation per retrieval query."""
    body = read(folder / "action_control_summary.json")["per_case"]
    print("\nBody control    B fixed   cue fixed   B full   cue full")
    for name, field in (("no_leg", "leg_speed_m_s"), ("leg_lift", "arm_leg_ratio"),
                        ("arm_open", "wrist_span_m"), ("torso_turn", "torso_yaw_deg_s")):
        values = [mean(track[k][part][field] for track in body.values())
                  for part in ("fixed", "full") for k in ("baseline_B", name)]
        print(f"{name:14}", " ".join(f"{v:9.3f}" for v in values))
    data = read(folder / "retriever_ablation.json")
    print(f"\nRetrieval coverage and action keyword hits in the top {data['top_k']}")
    for name, result in data["backends"].items():
        queries = result["per_query"]
        actions = [q for q in queries if q["kind"] == "action"]
        hits = sum(round(q["hits"] * q["action_prec"]) for q in actions)
        covered = sum(q["hits"] > 0 for q in queries)
        print(f"{name:10} {covered}/{len(queries)} queries    {hits}/{sum(q['hits'] for q in actions)} labels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="Use a fresh complete generation and its two control runs")
    args = parser.parse_args()
    try:
        motion_controls(args.run_dir)
        folder = args.run_dir / "results" if args.run_dir else DATA / "controls"
        print(f"\nAggregating recorded per-case and per-query measurements in {folder}")
        summarize_controls(folder)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"Control analysis failed. {exc}\n")

