"""Paths and checks shared by the 20-second experiments."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
SCORING = ROOT / "scoring"
MANIFEST = SCORING / "manifest.json"
BEATS = SCORING / "beats.json"
RUN_DIR = ROOT / "runs" / "c3_eval_15tracks"
CAPTIONS = ROOT / "data" / "atomicdance_train_curated" / "samples_with_captions.jsonl"
HOUSE = SCORING / "seed42" / "E15_A.npz"
HOUSE_SHA256 = "1a37e1993749bd0e0c106edfce2b1d164ee94a1161fc3dd0ec82e6cc978f2f6c"
CONDITIONS = ("A", "B", "C1", "C2")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_house(path=HOUSE):
    meta = read_json(SCORING / "baseline_A.json")
    if meta["origin_id"] != "E15" or meta["style"] != "House" or digest(path) != HOUSE_SHA256:
        raise SystemExit(f"Expected the published E15 House recording at {path}.")


def check_audio(case, root):
    path = root / case["audio"]
    if not path.is_file() or digest(path) != case["audio_sha256"]:
        raise SystemExit(f"Missing or mismatched excerpt {path}. Run prepare_benchmark.py first.")
    return path


def run_folder(arg):
    folder = Path(arg).expanduser().resolve()
    if folder == ROOT or (ROOT in folder.parents and ROOT / "runs" not in folder.parents):
        raise argparse.ArgumentTypeError("Use a subfolder of runs/ or a path outside this checkout.")
    return folder


def options(parser, *, batch=False, gpu=False):
    parser.add_argument("--run-dir", type=run_folder, default=RUN_DIR,
                        help="Shared directory for excerpts, generation and derived scores")
    if batch:
        parser.add_argument("--cases", nargs="+", metavar="ID", help="Limit to particular tracks")
        parser.add_argument("--seeds", type=int, nargs="+", choices=[42, 43], default=[42, 43])
        parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    if gpu:
        parser.add_argument("--gpu", type=int, help="Optional GPU index. Defaults to the visible devices.")
        parser.add_argument("--text-python", type=Path,
                            help="Override DANCE_TEXT_PYTHON for prompt retrieval")


def selected(args):
    cases = read_json(MANIFEST)["cases"]
    valid = {c["id"] for c in cases}
    if args.cases and set(args.cases) - valid:
        raise SystemExit(f"Unknown case IDs {sorted(set(args.cases) - valid)}")
    if args.cases:
        cases = [c for c in cases if c["id"] in args.cases]
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.conditions)) != len(args.conditions):
        raise SystemExit("Specify each seed and condition at most once.")
    pairs = [(c, k) for c in cases for k in args.conditions if k in ("A", "B") or k in c["prompts"]]
    if not pairs:
        raise SystemExit("No applicable clips. The second prompt is defined only on E08 through E11.")
    return pairs


def generate(case, condition, seed, instruction, dest, args):
    """Run exactly one retrieval/EDGE seed pair, without replacing earlier runs."""
    audio = check_audio(case, args.run_dir)
    command = [
        sys.executable, "-m", "dance_agent", "--audio", str(audio),
        "--seed", str(seed), "--edge-seeds", str(seed),
        "--beat-backend", "librosa", "--text-backend", "hybrid",
        "--output-dir", str(dest),
    ]
    if instruction:
        command += ["--instruction", instruction]
        if args.text_python:
            command += ["--text-python", str(args.text_python.expanduser().absolute())]
    if args.gpu is not None:
        command += ["--gpu", str(args.gpu)]

    if dest.exists():
        done = dest / "timing.json"
        files = ("run.json", "edge/motion.npz", "edge/video.mp4", "retrieval/plan.json", "edge/summary.json")
        if done.is_file() and all((dest / f).is_file() for f in files):
            record = read_json(done)
            if (record.get("returncode") == 0 and record.get("command") == command
                    and read_json(dest / "run.json").get("status") == "complete"):
                print(f"Reusing {dest}")
                return
        raise SystemExit(f"Different or incomplete run at {dest}. Use a new --run-dir.")

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Running {case['id']} {condition}, seed {seed}", flush=True)
    start = time.perf_counter()
    proc = subprocess.run(command, cwd=ROOT)
    if dest.is_dir():
        write_json(dest / "timing.json", {
            "case_id": case["id"], "condition": condition, "seed": seed, "gpu": args.gpu,
            "instruction": instruction or None, "beat_backend": "librosa", "text_backend": "hybrid",
            "command": command, "returncode": proc.returncode,
            "wall_time_s": round(time.perf_counter() - start, 3),
        })
    proc.check_returncode()

