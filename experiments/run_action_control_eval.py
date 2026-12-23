"""Measure four body-part instructions on the three control tracks."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from _actions import ACTION_SPECS
from _benchmark import CAPTIONS, MANIFEST, generate, options, read_json, write_json


CASES = ["E01", "E08", "E10"]
SEED = 42
ARMS = [16, 17, 18, 19, 20, 21, 22, 23]
LEGS = [4, 5, 7, 8, 10, 11]
L_SHOULDER, R_SHOULDER = 16, 17
L_WRIST, R_WRIST = 20, 21


def load_captions(samples) -> dict:
    caps = {}
    with samples.open(encoding="utf-8-sig") as f:
        for line in f:
            row = json.loads(line)
            caps[row["clip_id"]] = row
    return caps


def analyze_clip(rdir: Path, caps: dict, spec: dict | None, cid: str, seed: int) -> dict:
    mpath = rdir / "edge" / "motion.npz"
    ppath = rdir / "retrieval" / "plan.json"
    if not mpath.is_file() or not ppath.is_file():
        raise FileNotFoundError(f"Missing control input at {rdir}")

    with np.load(mpath, allow_pickle=False) as d:
        j = d["joints"].astype(np.float64)
        mask = d["known_mask"].astype(bool)
        fps = float(d["fps"].item())

    if j.shape != (600, 24, 3) or not np.isfinite(j).all() or mask.shape != (600,) or fps != 30:
        raise ValueError(f"Invalid 20-second clip at {mpath}")
    vel = np.linalg.norm(np.diff(j, axis=0) * fps, axis=-1)  # (T-1, 24)
    wrist_span = np.linalg.norm(j[:, L_WRIST] - j[:, R_WRIST], axis=-1)  # (T,)
    sh_vec = j[:, R_SHOULDER, :2] - j[:, L_SHOULDER, :2]  # (T, 2)
    yaw = np.unwrap(np.arctan2(sh_vec[:, 1], sh_vec[:, 0]))
    yaw_speed_deg = np.abs(np.diff(yaw)) * fps * (180.0 / np.pi)  # (T-1,)

    m_vel = mask[:-1] & mask[1:]
    g_vel = (~mask[:-1]) & (~mask[1:])
    all_vel = np.ones(len(vel), dtype=bool)

    def _region(v_sel, p_sel):
        if not v_sel.any():
            return None
        arm = float(vel[v_sel][:, ARMS].mean())
        leg = float(vel[v_sel][:, LEGS].mean())
        return {
            "arm_speed_m_s": round(arm, 4),
            "leg_speed_m_s": round(leg, 4),
            "arm_leg_ratio": round(arm / max(leg, 1e-6), 3),
            "wrist_span_m": round(float(wrist_span[p_sel].mean()), 4),
            "torso_yaw_deg_s": round(float(yaw_speed_deg[v_sel].mean()), 2),
        }

    plan = read_json(ppath)
    if (plan["track"] != cid or plan["seed"] != seed
            or plan.get("instruction") != (spec["instruction"] if spec else None)):
        raise ValueError(f"Unexpected control condition at {ppath}")
    segs = plan.get("segments", [])
    n_segs = len(segs)
    matched_segs = plan.get("text_matched_segments")
    fallback_segs = plan.get("text_fallback_segments")

    target_hits = 0
    avoid_hits = 0
    for s in segs:
        c = caps[s["clip"]["clip_id"]]
        text = str(c.get("caption", "")) + " " + " ".join(c.get("action_tags", []))
        if spec:
            if spec["match_keywords"] and any(k in text for k in spec["match_keywords"]):
                target_hits += 1
            if spec["avoid_keywords"] and any(k in text for k in spec["avoid_keywords"]):
                avoid_hits += 1

    return {
        "n_segments": n_segs,
        "text_matched_segments": matched_segs,
        "text_fallback_segments": fallback_segs,
        "target_caption_hit_rate": round(target_hits / n_segs, 3) if (spec and n_segs) else None,
        "avoid_caption_rate": round(avoid_hits / n_segs, 3) if (spec and spec["avoid_keywords"] and n_segs) else None,
        "full": _region(all_vel, np.ones(len(j), dtype=bool)),
        "fixed": _region(m_vel, mask),
        "edge_gap": _region(g_vel, ~mask),
    }


def score_all(cases, seed, run_dir, samples):
    caps = load_captions(samples)
    results = {"seed": seed, "cases": cases, "per_case": {}, "aggregate": {}}

    groups = [("baseline_B", None)] + [(s["key"], s) for s in ACTION_SPECS]
    by_group = {k: [] for k, _ in groups}

    for cid in cases:
        results["per_case"][cid] = {}
        for gkey, spec in groups:
            if gkey == "baseline_B":
                rdir = run_dir / "raw" / f"seed{seed}" / cid / "B"
            else:
                rdir = run_dir / "action_control" / f"seed{seed}" / cid / gkey
            rec = analyze_clip(rdir, caps, spec, cid, seed)
            results["per_case"][cid][gkey] = rec
            by_group[gkey].append(rec)

    def _avg(items, path_fn):
        vals = [path_fn(x) for x in items if path_fn(x) is not None]
        return round(mean(vals), 3) if vals else None

    for gkey, items in by_group.items():
        agg = {"n": len(items)}
        agg["target_caption_hit_rate"] = _avg(items, lambda x: x["target_caption_hit_rate"])
        agg["avoid_caption_rate"] = _avg(items, lambda x: x["avoid_caption_rate"])
        agg["text_fallback_total"] = sum(x["text_fallback_segments"] or 0 for x in items)
        for region in ("full", "fixed", "edge_gap"):
            agg[region] = {
                m: _avg(items, lambda x, r=region, k=m: (x[r] or {}).get(k))
                for m in ("arm_speed_m_s", "leg_speed_m_s", "arm_leg_ratio", "wrist_span_m", "torso_yaw_deg_s")
            }
        results["aggregate"][gkey] = agg
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser, gpu=True)
    parser.add_argument("--score-only", action="store_true", help="Reuse all 12 existing control runs")
    parser.add_argument("--samples", type=Path, default=CAPTIONS, help="Caption file for offline scoring")
    args = parser.parse_args()
    if not args.score_only and args.samples != CAPTIONS:
        parser.error("Use --samples only with --score-only.")
    if not args.samples.is_file():
        parser.error(f"Missing {args.samples}. Build the AtomicDance library first.")
    out = args.run_dir / "results" / "action_control_summary.json"
    if out.exists():
        parser.error(f"{out} exists. Use a fresh run directory.")
    tracks = {case["id"]: case for case in read_json(MANIFEST)["cases"]}
    for cid in CASES:
        baseline = args.run_dir / "raw" / f"seed{SEED}" / cid / "B"
        if not all((baseline / path).is_file() for path in ("edge/motion.npz", "retrieval/plan.json")):
            parser.error(f"Missing {baseline}. Complete the main batch first.")
    if not args.score_only:
        for cid in CASES:
            for spec in ACTION_SPECS:
                key = spec["key"]
                dest = args.run_dir / "action_control" / f"seed{SEED}" / cid / key
                generate(tracks[cid], key, SEED, spec["instruction"], dest, args)
    results = score_all(CASES, SEED, args.run_dir, args.samples)
    write_json(out, results)
    print(f"Scored 12 control clips and three audio-only baselines. Saved {out}")


if __name__ == "__main__":
    main()
