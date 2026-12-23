"""Build the AtomicDance retrieval library or verify it against the experiment."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
INDEX = DATA / "atomicdance_train"
CURATED = DATA / "atomicdance_train_curated"
AIST = ROOT / "AtomicDance" / "atomic_aistpp"
HITS = "pose_hits_music_calibrated"
CAPTIONS = "samples_with_captions.jsonl"

# Project the reference library onto portable fields. Absolute paths, serialization
# whitespace and unrelated metadata have no effect on these comparisons.
REFERENCE = {
    "selection": "b149b9677775d01b5084237eefb498cfcd1f4e6849b91fedac0f48de750d2e69",
    "accents": "891fb6a35d46ffda9c65885e0d767a50a5ea59eeb925f5db58029a2c57229eb7",
    "captions": "28d655a34c7f73aefffa662ebdb7a285c74bdc6f08fbf0a716d85934d9fc708c",
    "style": "95719b662e4266b91ac9aec61b2d1c8db25778c07fa88caa094b16b5ff3dcccd",
    "motion_change": "6853732f0a80579b334e85205948496d8fdbf19d7096605f269058396a58f1e5",
}


def read_lines(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def publish_array(directory):
    """The planner uses a JSON array and the caption builder reads JSONL."""
    rows = read_lines(directory / f"{HITS}.jsonl")
    with (directory / f"{HITS}.json").open("x", encoding="utf-8") as f:
        json.dump(rows, f, allow_nan=False, ensure_ascii=False)
        f.write("\n")


def digest(value):
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate(directory, style_file=None):
    clips = read_lines(directory / "clips.jsonl")
    hits = read_lines(directory / f"{HITS}.jsonl")
    captions = directory / CAPTIONS
    rows = read_lines(captions)
    changes = json.loads((directory / "motion_change.json").read_text(encoding="utf-8"))
    style_file = style_file or directory / "style_features.json"
    style = json.loads(style_file.read_text(encoding="utf-8"))
    if hits != json.loads((directory / f"{HITS}.json").read_text(encoding="utf-8")):
        raise ValueError("The JSON and JSONL accents disagree.")
    if hashlib.sha256(captions.read_bytes()).hexdigest() != style["samples_sha256"]:
        raise ValueError("Style measurements belong to another caption file.")
    if Counter(c["atomic_label"] for c in clips) != {i: 20 for i in range(1, 101)}:
        raise ValueError("Expected 20 clips per label across labels 1 to 100.")
    ids = {c["clip_id"] for c in clips}
    if len(ids) != len(clips) or ids != changes["clips"].keys() or ids != style["clips"].keys():
        raise ValueError("Duplicate or missing clip IDs in the library.")
    if changes["fps"] != 30 or changes["window_frames"] != 3:
        raise ValueError("Motion change needs a three-frame window at 30 fps.")
    for clip, hit, row in zip(clips, hits, rows, strict=True):
        key = clip["clip_id"]
        if any(hit[k] != v for k, v in clip.items()) or any(row[k] != v for k, v in hit.items()):
            raise ValueError(f"Index, accent or caption metadata mismatch for {key}.")
        if row["fps"] != 30 or row["motion_change_m_s"] != changes["clips"][key]:
            raise ValueError(f"Inconsistent sample rate or motion change for {key}.")
        if not row["caption"] or not row["caption_en"] or not math.isfinite(style["clips"][key]["speed_m_s"]):
            raise ValueError(f"Missing description or speed for {key}.")
        for a in hit["anchors"]:
            if (not 0 <= a["clip_frame"] < row["num_frames"]
                    or a["sample_frame"] != row["start_frame"] + a["clip_frame"]):
                raise ValueError(f"Invalid accent offset for {key}.")
    print(f"{len(rows)} clips, {sum(bool(c['anchors']) for c in rows)} with accents, "
          f"{sum(len(c['anchors']) for c in rows)} accents.")
    actual = {
        "selection": digest([[c["clip_id"], c["atomic_label"], c["source_name"],
                              c["start_frame"], c["end_frame"]] for c in rows]),
        "accents": digest([[c["clip_id"], c["music_beat_frames"],
                            [a["clip_frame"] for a in c["anchors"]]] for c in rows]),
        "captions": digest([[c["clip_id"], c["caption"], c["caption_en"]] for c in rows]),
        "style": digest(style["clips"]),
        "motion_change": digest([[c["clip_id"], round(c["motion_change_m_s"], 4)] for c in rows]),
    }
    for name, current in actual.items():
        print(f"{name} {'MATCH' if REFERENCE[name] == current else 'DIFF'}  {current}")
    return actual == REFERENCE


def build():
    for directory in (INDEX, CURATED):
        if directory.exists():
            raise FileExistsError(f"{directory} already exists. Use --check-only or move it before rebuilding.")
    required = [AIST / "normalizer.pt", ROOT / "repos/EDGE/vis.py", ROOT / "repos/EDGE/dataset/quaternion.py",
                *(AIST / "train" / name for name in ("motion.npy", "music.npy", "labels.npy", "names.json"))]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing library inputs. See docs/library.md.\n" + "\n".join(missing))

    env = os.environ.copy()
    paths = [str(ROOT / "repos/pytorch3d")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env.setdefault("MPLCONFIGDIR", str(ROOT / "cache/matplotlib"))

    def run(module, *args):
        print(f"Running {module}", flush=True)
        subprocess.run([sys.executable, "-u", "-m", module, *args], cwd=ROOT, env=env, check=True)

    DATA.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=DATA, prefix=".library-") as scratch:
        raw = Path(scratch) / INDEX.name
        curated = Path(scratch) / CURATED.name
        run("dance_agent.build_atomicdance_index", "--output-dir", raw)
        stats = json.loads((raw / "stats.json").read_text(encoding="utf-8"))
        if stats["name_count"] != 17733 or stats["clip_count"] != 21651:
            raise ValueError("Expected 17,733 train windows and 21,651 nonzero label spans. "
                             "Check the AtomicDance release and array order.")
        run("scripts.select_atomicdance_clips", "--index", raw / "clips.jsonl", "--output-dir", curated)
        run("scripts.find_atomicdance_pose_hits", "--index", curated / "clips.jsonl",
            "--all", "--output", curated / f"{HITS}.jsonl")
        publish_array(curated)
        run("scripts.build_atomicdance_motion_change", "--index", curated / "clips.jsonl",
            "--output", curated / "motion_change.json")
        run("scripts.build_atomicdance_caption_samples", "--curated-dir", curated)
        run("dance_agent.motion_retrieval.build_style_features", "--samples", curated / CAPTIONS,
            "--output", curated / "style_features.json")
        matches = validate(curated)
        raw.rename(INDEX)
        curated.rename(CURATED)
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true",
                        help="Inspect the curated library without writing files or importing ML packages")
    args = parser.parse_args()
    if args.check_only and not CURATED.is_dir():
        parser.exit(1, "No curated library. Run python -m scripts.build_library first.\n")
    try:
        matches = validate(CURATED) if args.check_only else build()
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Library validation or build failed. {exc}\n")
    if not matches:
        parser.exit(2, "The library is internally consistent but differs from the reference. "
                       "Inspect the DIFF lines and see docs/library.md.\n")
    print("All library fingerprints match the reference.")


if __name__ == "__main__":
    main()
