# Rebuild the generation environment

Use this route for new motion synthesis. The [demo and CPU scoring commands](../README.md) run independently of these downloads. Run each block from the repository root in Bash on Linux x86-64. You need Git, curl, Conda, an NVIDIA GPU with BF16 support and a driver compatible with both [PyTorch CUDA builds](https://pytorch.org/get-started/previous-versions/). The four weight files alone take about 12.7 GB. The recorded [completion script](../dance_agent/run_edge_retrieval_inpaint.py) caps PyTorch allocations at 58% of the visible GPU memory. Check that limit if the Jukebox feature extraction step runs out of memory.

| Stage | Recorded Python | PyTorch | Key libraries |
| --- | --- | --- | --- |
| Music, library, EDGE and rendering | 3.10.22 | 2.4.0+cu121 | NumPy 1.23.5, SciPy 1.10.1, librosa 0.9.2, PyTorch3D 0.7.9, Transformers 4.35.2 |
| Qwen3 text retrieval | 3.10.19 | 2.8.0+cu128 | Transformers 4.52.1 |

The setup uses Python 3.10 and pins the main libraries in [edge.txt](../environment/edge.txt) and [text.txt](../environment/text.txt). Transitive packages and Python patch versions can vary. GPU kernels and precision can also affect regenerated outputs. Use the released trajectories for exact score comparisons.

## 1. Install EDGE and the audio feature extractor

Start in a fresh shell. If you activated the CPU scoring environment with `source .venv/bin/activate`, run `deactivate` before switching to Conda. Create the two Conda environments once. On later visits, use the activation block in [step 2](#2-isolate-text-retrieval), then [verify the setup](#5-verify-and-continue).

```bash
conda create -n dance-edge -c conda-forge python=3.10 pip ffmpeg libsndfile -y
conda activate dance-edge
python environment/check.py --media-only
bash environment/checkout.sh
python -m pip install pip==24.3.1 setuptools==75.8.0 wheel==0.45.1
python -m pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 \
    --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r environment/edge.txt
PYTORCH3D_NO_EXTENSION=1 python -m pip install --no-build-isolation ./repos/pytorch3d
python -m pip install --no-build-isolation --no-deps -e ./repos/jukebox -e ./repos/jukemirlib
python -m pip check
```

**Video encoding.** The media check runs `ffprobe` and checks the encoder list from `ffmpeg`. Both must be on the active shell's `PATH`. [Rendering](../dance_agent/smoke_common.py) uses the exact encoders `libx264` for H.264 video and `aac` for audio. If either is missing, select an FFmpeg build with both encoders in `dance-edge` and repeat `python environment/check.py --media-only`. This check needs no model downloads or GPU.

[checkout.sh](../environment/checkout.sh) fetches the four [pinned revisions](../environment/revisions.tsv) into `repos/`. It keeps existing directories intact and checks the resulting files. If verification fails, inspect `git -C repos/NAME status` and move any conflicting checkout aside before retrying. The [three patches](../environment/patches/) enforce binary masks and restore fixed frames at the last EDGE step, set the jukemirlib model cache, and relax two outdated Jukebox dependency pins. The benchmark uses its own [overlapping-window sampler](../dance_agent/run_edge_retrieval_inpaint.py) with the EDGE model. Installing the local audio packages with `--no-deps` avoids fetching an unpinned Git dependency. Their dependencies are in the EDGE environment.

**Optional compiled PyTorch3D.** The generation path uses PyTorch3D rotation transforms. The command above skips native kernels, so the upstream extension warning is expected. For the full build, replace the `PYTORCH3D_NO_EXTENSION=1` line with the block below. Install a compatible C++ compiler and CUDA toolkit first. The recorded build used toolkit 12.5 with the CUDA 12.1 PyTorch wheel and compute capability 9.0. Select the actual GPU architecture on your machine.

```bash
python -m pip install ninja
export TORCH_CUDA_ARCH_LIST="$(python -c 'import torch; print(".".join(map(str, torch.cuda.get_device_capability())))')"
MAX_JOBS=4 python -m pip install --no-build-isolation ./repos/pytorch3d
python -c 'import torch, pytorch3d._C'
```

## 2. Isolate text retrieval

Qwen3 requires a newer Transformers release. The pipeline launches the text encoder as a subprocess and keeps EDGE in the active environment.

```bash
conda create -n dance-text -c conda-forge python=3.10 pip -y
conda activate dance-text
python -m pip install pip==24.3.1 setuptools==75.8.0 wheel==0.45.1
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r environment/text.txt
python -m pip check
```

Run this next block now and each time you open a fresh shell at the repository root.

```bash
conda activate dance-text
export DANCE_TEXT_PYTHON="$(python -c 'import sys; print(sys.executable)')"
conda activate dance-edge
export JUKEMIRLIB_CACHE_DIR="$PWD/models/jukemirlib"
```

## 3. Fetch the four model files

Use the [EDGE checkpoint](https://drive.google.com/file/d/1BAR712cVEqB8GR37fcEihRV_xOC-fZrZ/view?usp=share_link) from [the pinned project](https://github.com/Stanford-TML/EDGE/tree/17c3428669ed6733edd9d8c66f7dc62060b8e46d), the Jukebox 5B audio model and [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3). If Google Drive limits automated downloads, save the linked checkpoint manually at `downloads/edge_checkpoint.pt`.

```bash
mkdir -p downloads models/jukemirlib
gdown 1BAR712cVEqB8GR37fcEihRV_xOC-fZrZ -O downloads/edge_checkpoint.pt
for file in vqvae.pth.tar prior_level_2.pth.tar; do
    curl -fL --retry 3 -C - -o "models/jukemirlib/$file" \
        "https://openaipublic.blob.core.windows.net/jukebox/models/5b/$file"
done
"$DANCE_TEXT_PYTHON" - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    "Qwen/Qwen3-Embedding-0.6B",
    revision="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    local_dir="models/Qwen3-Embedding-0.6B",
    allow_patterns=["*.json", "*.txt", "model.safetensors"],
)
PY
python environment/check.py --weights-only
```

The checker verifies [file sizes and SHA-256 hashes](../environment/checkpoints.json) before loading any checkpoint. The EDGE and Jukebox hashes come from the recorded run. The Qwen hash comes from the [pinned weight file](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/blob/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/model.safetensors). Only use files from trusted sources.

## 4. Prepare motion and evaluation inputs

**Retrieval library.** Download the [processed atomic dataset](https://drive.google.com/file/d/1ETsaetMMWeKV3_E3Lr40BdybAsUAG8WM/view?usp=sharing) from [AtomicDance](https://github.com/oceanflowlab/AtomicDance). Extract the archive and place its `atomic_aistpp` folder directly under `AtomicDance/`. Use the training split with its matching normalizer. Keep its row order, since each caption refers to a specific sample and frame range.

```text
AtomicDance/atomic_aistpp/
  manifest.json
  normalizer.pt
  train/
    labels.npy
    motion.npy
    music.npy
    names.json
```

**Evaluation music.** The [single-case example](experiments.md#generate-one-test-case) uses the E08 excerpt bundled in the viewer. For all 15 tracks, obtain the [original 7.7-hour archive](https://drive.google.com/file/d/1zQvWG9I0H4U3Zrm8d_QD_ehenZvqfQfS/view?usp=sharing) from [FineDance](https://github.com/li-ronghui/FineDance). Extract `music_wav/` and pass that directory to `experiments/prepare_benchmark.py --music-wav` as described in the [experiment guide](experiments.md). Preserve the original waveforms and sample rates. The [manifest](../scoring/manifest.json) identifies the 15 recordings, the 10–30 second windows, prompts and excerpt hashes. The [fixed House baseline](../scoring/baseline_A.json) already uses the bundled E15 trajectory. Keep these datasets and weights local and follow each provider's terms.

## 5. Verify and continue

```bash
python environment/check.py
```

This checks Git revisions, patched files, model hashes, the AtomicDance input layout, FFmpeg encoders, ffprobe, both Python environments and CUDA visibility. It does not synthesize motion or check evaluation audio. [Build the motion library](library.md#build-and-validate) once. If you already built it, use `python -m scripts.build_library --check-only`. Continue with [one test track](experiments.md#generate-one-test-case) or [all 15 tracks](experiments.md#generate-and-score-all-tracks).
