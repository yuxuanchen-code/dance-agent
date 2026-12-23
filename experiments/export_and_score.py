"""Export 30 fps world-space joints, reconstruct anchor references and score each seed."""
import argparse
import csv
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from _benchmark import BEATS, MANIFEST, ROOT, SCORING, check_house, options, read_json, selected


FEET = [7, 10, 8, 11]


def reference_joints(plan, known):
    """Decode anchors again from source clips, independently of the model output."""
    from dance_agent.atomicdance_motion import AtomicDanceDecoder
    from dance_agent.build_atomicdance_index import DEFAULT_TRAIN_DIR
    from dance_agent.run_edge_retrieval_inpaint import make_reference

    n = len(known)
    raw, placed, _, _ = make_reference(plan, DEFAULT_TRAIN_DIR, n)
    if not np.array_equal(known, placed.numpy()):
        raise ValueError("The retrieved intervals and output anchor mask differ.")
    decoder = AtomicDanceDecoder(DEFAULT_TRAIN_DIR.parent)
    rotations = decoder._ax_from_6v(raw[:, 7:].reshape(1, n, 24, 6))
    joints = decoder._skeleton.forward(rotations, raw[None, :, 4:7])[0].numpy()
    return joints.astype(np.float32)


def export_motion(folder, dst, case, condition, seed):
    if condition == "A":
        # E15 is already in the scoring coordinate system, including floor calibration.
        src = folder / "motion.npz"
        check_house(src)
        with dst.open("xb") as f:
            f.write(src.read_bytes())
        return
    plan = read_json(folder / "retrieval" / "plan.json")
    prompt = None if condition == "B" else case["prompts"][condition]["text"]
    if (plan["track"] != case["id"] or plan["seed"] != seed or plan.get("instruction") != prompt
            or plan["total_frames"] != 600 or plan["fps"] != 30):
        raise ValueError(f"Case, seed, prompt or timing mismatch at {folder}")
    with np.load(folder / "edge" / "motion.npz", allow_pickle=False) as data:
        joints = data["joints"].astype(np.float32)
        known = data["known_mask"].astype(bool)
        fps = float(data["fps"].item())
    if (joints.shape != (600, 24, 3) or not np.isfinite(joints).all()
            or known.shape != (600,) or fps != 30):
        raise ValueError(f"Invalid 20-second trajectory at {folder}")
    reference = reference_joints(plan, known)
    if reference.shape != joints.shape or not np.isfinite(reference).all():
        raise ValueError(f"Invalid reference at {folder}")
    # Translate both arrays by the same constant to preserve the measured anchor error.
    floor = float(np.percentile(joints[:, FEET, 2], 2))
    joints[:, :, 2] -= floor
    reference[:, :, 2] -= floor
    with dst.open("xb") as f:
        np.savez_compressed(f, joints=joints, fps=np.int64(30), anchor_mask=known,
                            reference_joints=reference)


def score(motions, output, expected):
    command = [
        sys.executable, str(SCORING / "evaluate.py"), "score",
        "--manifest", str(MANIFEST), "--beats", str(BEATS),
        "--motions", str(motions), "--out", str(output),
        "--fps", "30", "--up-axis", "z", "--floor-height", "0",
        "--feet", *map(str, FEET),
    ]
    if len(expected) < 49:
        command.append("--allow-missing")
    subprocess.run(command, check=True, cwd=ROOT)
    with (output / "per_clip.csv").open(encoding="utf-8-sig", newline="") as f:
        scored = [(r["case_id"], r["condition"]) for r in csv.DictReader(f)]
    if len(scored) != len(expected) or set(scored) != expected:
        raise ValueError(f"Incomplete scoring for {motions}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser, batch=True)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    pairs = selected(args)
    expected = {(case["id"], key) for case, key in pairs}
    root = args.run_dir
    targets = [Path(sub) / f"seed{seed}" for seed in args.seeds for sub in ("exported", "results")]
    for target in targets:
        if (root / target).exists():
            raise SystemExit(f"{root / target} exists. Choose a fresh --run-dir for another experiment.")
    if not (root / "raw").is_dir():
        raise SystemExit(f"No batch at {root}. Run experiments/run_eval_batch.py first.")

    # Validate every selected input and both tables before publishing any scores.
    with TemporaryDirectory(prefix="pending-", dir=root) as tmp:
        staging = Path(tmp)
        for seed in args.seeds:
            motions = staging / "exported" / f"seed{seed}"
            motions.mkdir(parents=True)
            for case, key in pairs:
                source_seed = args.seeds[0] if key == "A" else seed
                folder = root / "raw" / f"seed{source_seed}" / case["id"] / key
                export_motion(folder, motions / f"{case['id']}_{key}.npz", case, key, seed)
            score(motions, staging / "results" / f"seed{seed}", expected)
        for target in targets:
            dest = root / target
            dest.parent.mkdir(parents=True, exist_ok=True)
            (staging / target).rename(dest)
            print(f"Saved {dest}")


if __name__ == "__main__":
    main()
