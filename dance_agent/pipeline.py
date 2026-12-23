"""Plan and complete an AtomicDance skeleton timeline from audio and optional text."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
EDGE_PYTHON = Path(sys.executable)
TEXT_PYTHON = Path(os.environ.get("DANCE_TEXT_PYTHON") or sys.executable).expanduser()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True, help="Source WAV or other ffmpeg-readable audio")
    parser.add_argument("--instruction", default="", help="Optional movement, texture, or dance-genre description")
    parser.add_argument("--output-dir", type=Path, required=True, help="New run directory")
    parser.add_argument("--start", type=float, default=0, help="Offset in the original audio, in seconds")
    parser.add_argument("--duration", type=float, help="Maximum selected duration, in seconds")
    parser.add_argument("--beat-backend", choices=("librosa", "beat-this"), default="librosa")
    parser.add_argument("--reference-bpm", type=float, help="Known BPM for the librosa backend")
    parser.add_argument("--beat-checkpoint", help="Optional Beat This checkpoint name or absolute file path")
    parser.add_argument("--gpu", type=int, help="CUDA device index to expose to child processes")
    parser.add_argument("--seed", type=int, default=42, help="Retrieval seed")
    parser.add_argument("--edge-seeds", type=int, nargs="+", help="One or more completion seeds, defaults to --seed")
    parser.add_argument("--edge-python", type=Path, default=EDGE_PYTHON)
    parser.add_argument("--text-python", type=Path, default=TEXT_PYTHON)
    parser.add_argument("--music-python", type=Path, help="Python with the selected beat backend, defaults to EDGE Python")
    parser.add_argument("--text-backend", choices=("hybrid", "embedding", "rules"), default="hybrid")
    parser.add_argument("--text-device", default="cuda", help="Text encoder device inside the visible GPU set")
    parser.add_argument("--text-model-dir", type=Path, help="Optional local Qwen3 embedding directory")
    parser.add_argument("--text-weight", type=float, help="Override the planner's text bonus")
    parser.add_argument("--style-feature-weight", type=float, help="Override the soft texture and amplitude feature weight")
    parser.add_argument("--max-fixed-fraction", type=float, help="Override the maximum fixed share")
    parser.add_argument("--gap-seconds", type=float, help="Override the minimum space between fixed intervals")
    parser.add_argument("--recent-plan", type=Path, help="Use the last clips of this plan in the repetition penalty")
    parser.add_argument("--plan-only", action="store_true", help="Stop after creating retrieval/plan.json")
    parser.add_argument("--sparse-preview", action="store_true", help="Also render a preview of only the retrieved motion")
    args = parser.parse_args(argv)
    args.edge_seeds = args.edge_seeds or [args.seed]
    if not args.audio.is_file():
        parser.error(f"Audio file not found: {args.audio}")
    if not math.isfinite(args.start) or args.start < 0:
        parser.error("--start must be finite and nonnegative")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be finite and positive")
    if args.gpu is not None and args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    if args.reference_bpm is not None and (args.beat_backend != "librosa" or not math.isfinite(args.reference_bpm)
                                           or args.reference_bpm <= 0):
        parser.error("--reference-bpm must be positive and is used with --beat-backend librosa")
    return args


def write_manifest(path, manifest):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_pipeline(args):
    output = args.output_dir.resolve()
    source = args.audio.resolve()
    instruction = args.instruction.strip()
    library = PROJECT / "data" / "atomicdance_train_curated"
    required = ["pose_hits_music_calibrated.json", "motion_change.json"]
    if instruction:
        required.extend(["samples_with_captions.jsonl", "style_features.json"])
    missing = [name for name in required if not (library / name).is_file()]
    if missing:
        raise ValueError(f"Missing {', '.join(missing)} in {library}. Run python -m scripts.build_library.")
    if not args.plan_only:
        for path in (PROJECT / "repos/EDGE/EDGE.py", PROJECT / "downloads/edge_checkpoint.pt",
                     PROJECT / "AtomicDance/atomic_aistpp/train/motion.npy",
                     PROJECT / "AtomicDance/atomic_aistpp/normalizer.pt"):
            if not path.is_file():
                raise ValueError(f"Missing completion input {path}. See docs/library.md and the README.")
    edge_python = args.edge_python.expanduser().absolute()
    music_python = args.music_python.expanduser().absolute() if args.music_python else edge_python
    use_text_encoder = bool(instruction and args.text_backend != "rules")
    planner_python = args.text_python.expanduser().absolute() if use_text_encoder else edge_python
    interpreters = {music_python, planner_python}
    if not args.plan_only:
        interpreters.add(edge_python)
    for interpreter in interpreters:
        if not interpreter.is_file() or not os.access(interpreter, os.X_OK):
            raise ValueError(f"Python interpreter not executable: {interpreter}")
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        raise ValueError("ffmpeg and ffprobe must be on PATH")

    env = os.environ.copy()
    if args.gpu is not None:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env.setdefault("JUKEMIRLIB_CACHE_DIR", str(PROJECT / "models" / "jukemirlib"))
    env.setdefault("MPLCONFIGDIR", str(PROJECT / "cache" / "matplotlib"))
    env.setdefault("WANDB_MODE", "offline")
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    if args.sparse_preview or not args.plan_only:
        paths = [str(PROJECT / "repos" / "pytorch3d")]
        if env.get("PYTHONPATH"):
            paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(paths)

    output.mkdir(parents=True, exist_ok=False)
    state_path = output / "run.json"
    manifest = {"input_audio": str(source), "source_start_seconds": args.start,
                "requested_duration_seconds": args.duration, "instruction": instruction or None,
                "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"), "status": "running",
                "stages": [], "artifacts": {}}
    write_manifest(state_path, manifest)

    def stage(name, command, cwd=PROJECT):
        state = {"stage": name, "status": "running", "cwd": str(cwd), "command": list(map(str, command))}
        manifest["stages"].append(state)
        write_manifest(state_path, manifest)
        print(f"[{name}]", flush=True)
        subprocess.run(state["command"], cwd=cwd, env=env, check=True)
        state["status"] = "complete"
        write_manifest(state_path, manifest)

    try:
        audio = output / "input" / f"{source.stem}.wav"
        audio.parent.mkdir()
        if source.suffix.casefold() == ".wav" and args.start == 0 and args.duration is None:
            shutil.copyfile(source, audio)
        else:
            command = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-ss", args.start, "-i", source]
            if args.duration is not None:
                command += ["-t", args.duration]
            stage("prepare_audio", [*command, "-map", "0:a:0", "-c:a", "pcm_s16le", audio])
        manifest["artifacts"]["audio"] = str(audio)

        analysis_dir = output / "music"
        command = [music_python, "-u", HERE / "music_analysis" / "analyze_music.py", audio,
                   "--backend", args.beat_backend, "--output", analysis_dir]
        if args.reference_bpm is not None:
            command += ["--reference-bpm", args.reference_bpm]
        if args.beat_checkpoint:
            command += ["--checkpoint", args.beat_checkpoint]
        stage("music_analysis", command)
        analysis = analysis_dir / "clip-01" / "analysis.json"
        manifest["artifacts"]["analysis"] = str(analysis)

        retrieval = output / "retrieval"
        command = [planner_python, "-u", HERE / "preview_sparse_atomicdance_retrieval.py", analysis,
                   "--track", audio.stem, "--seed", args.seed, "--output-dir", retrieval]
        if instruction:
            command += ["--instruction", instruction, "--text-backend", args.text_backend,
                        "--text-device", args.text_device]
            if args.text_model_dir is not None:
                command += ["--text-model-dir", args.text_model_dir.resolve()]
        for flag, value in (("--text-weight", args.text_weight), ("--style-feature-weight", args.style_feature_weight),
                            ("--max-fixed-fraction", args.max_fixed_fraction), ("--gap-seconds", args.gap_seconds),
                            ("--recent-plan", args.recent_plan.resolve() if args.recent_plan is not None else None)):
            if value is not None:
                command += [flag, value]
        if not args.sparse_preview:
            command.append("--plan-only")
        stage("retrieval", command)
        plan = retrieval / "plan.json"
        manifest["artifacts"]["plan"] = str(plan)
        if args.sparse_preview:
            manifest["artifacts"]["retrieval_preview"] = str(retrieval / "preview.mp4")

        if not args.plan_only:
            completion = output / "edge"
            stage("edge_completion", [edge_python, "-u", HERE / "run_edge_retrieval_inpaint.py",
                                      "--plan", plan, "--output-dir", completion, "--seeds", *args.edge_seeds],
                  cwd=PROJECT / "repos" / "EDGE")
            for key, name in (("motion", "motion.npz"), ("video", "video.mp4"), ("summary", "summary.json")):
                manifest["artifacts"][key] = str(completion / name)
        manifest["status"] = "complete"
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        manifest["status"] = "failed"
        manifest["error"] = str(error)
        if manifest["stages"] and manifest["stages"][-1]["status"] == "running":
            manifest["stages"][-1]["status"] = "failed"
        raise
    finally:
        write_manifest(state_path, manifest)

    return {"run": str(state_path), **manifest["artifacts"]}


def main(argv=None):
    try:
        result = run_pipeline(parse_args(argv))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Dance Agent: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return 0
