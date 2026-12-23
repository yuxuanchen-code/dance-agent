"""Verify local downloads and two Python environments without running generation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def require(ok, message):
    if not ok:
        raise SystemExit(f"Setup check failed. {message}")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sources():
    for row in (HERE / "revisions.tsv").read_text().splitlines():
        name, _, commit, patch, target, expected = row.split("\t")
        source = ROOT / "repos" / name
        require((source / ".git").exists(), f"Missing repos/{name}. Run bash environment/checkout.sh.")

        def git(*args):
            return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()

        require(git("rev-parse", "HEAD") == commit, f"Expected {name} at {commit}.")
        changed = git("diff", "--no-ext-diff", "--name-only", "HEAD").splitlines()
        require(changed == ([] if patch == "-" else [target]),
                f"Check tracked changes in repos/{name}. Expected patch {patch}.")
        if patch != "-":
            require(digest(source / target) == expected, f"Unexpected {name}/{target}. Check {patch}.")
        print(f"OK  {name} {commit}  {patch}")


def weights():
    for spec in json.loads((HERE / "checkpoints.json").read_text()):
        path = ROOT / spec["path"]
        require(path.is_file(), f"Missing {spec['path']}. See docs/setup.md.")
        require(path.stat().st_size == spec["bytes"], f"Incorrect size for {spec['path']}.")
        require(digest(path) == spec["sha256"], f"SHA-256 mismatch for {spec['path']}.")
        print(f"OK  {spec['path']}")
    for item in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        require((ROOT / "models/Qwen3-Embedding-0.6B" / item).is_file(), f"Missing Qwen {item}.")


def media():
    """Check the exact encoders selected by the skeleton video renderer."""
    encoders = set()
    for name, flags in (("ffprobe", ["-version"]), ("ffmpeg", ["-hide_banner", "-encoders"])):
        exe = shutil.which(name)
        require(exe, f"Missing {name} on PATH. See docs/setup.md.")
        try:
            result = subprocess.run([exe, *flags], capture_output=True, text=True,
                                    errors="replace", timeout=20)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SystemExit(f"Setup check failed. Cannot run {name}. {exc}") from exc
        require(result.returncode == 0, f"Cannot run {name}. {result.stderr.strip()}")
        if name == "ffmpeg":
            # A build can offer other H.264 or AAC encoders under different names.
            for line in result.stdout.splitlines():
                columns = line.split()
                if len(columns) >= 2 and columns[0][0] in ("V", "A"):
                    encoders.add((columns[0][0], columns[1]))
    missing = [codec for kind, codec in (("V", "libx264"), ("A", "aac"))
               if (kind, codec) not in encoders]
    require(not missing, f"Missing FFmpeg encoders {', '.join(missing)}. See docs/setup.md.")
    print("OK  ffprobe and FFmpeg encoders libx264 and aac")


def runtime():
    media()
    text = os.environ.get("DANCE_TEXT_PYTHON", "")
    require(text and Path(text).is_file() and os.access(text, os.X_OK),
            "Set DANCE_TEXT_PYTHON to the text environment's Python executable.")
    cache = ROOT / "models/jukemirlib"
    env = dict(os.environ, MPLBACKEND="Agg")
    env.setdefault("JUKEMIRLIB_CACHE_DIR", str(cache))
    require(Path(env["JUKEMIRLIB_CACHE_DIR"]).resolve() == cache.resolve(),
            "Point JUKEMIRLIB_CACHE_DIR at models/jukemirlib.")
    common = """
import sys, torch, transformers
print(sys.version.split()[0], torch.__version__, transformers.__version__, flush=True)
if sys.version_info[:2] != (3, 10) or not torch.cuda.is_available():
    raise SystemExit("Expected Python 3.10 and a visible CUDA GPU.")
"""
    edge = """
import librosa, numpy, soundfile, jukemirlib
from pytorch3d.transforms import rotation_6d_to_matrix
sys.path.insert(0, "repos/EDGE")
from EDGE import EDGE
if (torch.__version__, transformers.__version__, librosa.__version__, numpy.__version__) != (
        "2.4.0+cu121", "4.35.2", "0.9.2", "1.23.5"):
    raise SystemExit("Check the EDGE environment versions.")
"""
    qwen = """
from transformers import AutoConfig, AutoTokenizer, Qwen3Model
if (torch.__version__, transformers.__version__) != ("2.8.0+cu128", "4.52.1"):
    raise SystemExit("Check the text environment versions.")
if not torch.cuda.is_bf16_supported():
    raise SystemExit("Qwen GPU retrieval needs BF16 support.")
model = "models/Qwen3-Embedding-0.6B"
if AutoConfig.from_pretrained(model, local_files_only=True).model_type != "qwen3":
    raise SystemExit("Expected a Qwen3 model.")
AutoTokenizer.from_pretrained(model, local_files_only=True)
"""
    for name, python, code in (("EDGE", sys.executable, edge), ("Qwen", text, qwen)):
        print(f"Checking {name}", flush=True)
        result = subprocess.run([python, "-B", "-c", common + code], cwd=ROOT, env=env)
        require(result.returncode == 0, f"Check the {name} environment. See docs/setup.md.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sources-only", action="store_true", help="Check revisions and patches only")
    group.add_argument("--weights-only", action="store_true", help="Check model files only")
    group.add_argument("--media-only", action="store_true", help="Check FFmpeg encoders and ffprobe only")
    args = parser.parse_args()
    if args.media_only:
        media()
    elif args.sources_only:
        sources()
    elif args.weights_only:
        weights()
    else:
        sources()
        weights()
        for filename in ("manifest.json", "normalizer.pt", "train/motion.npy", "train/labels.npy",
                         "train/music.npy", "train/names.json"):
            path = ROOT / "AtomicDance/atomic_aistpp" / filename
            require(path.is_file() and path.stat().st_size, f"Missing {path.relative_to(ROOT)}.")
        runtime()
    print("Requested setup checks passed.")


if __name__ == "__main__":
    main()
