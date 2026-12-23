# Rebuild the motion library

Use this step for new B and C generations and for the retrieval ablation. The viewer, archived scoring and fixed House playback can run independently. The library uses the **AtomicDance AIST++ training split**. FineDance supplies the evaluation music.

## Build and validate

Complete the [environment setup](setup.md) and obtain the [processed AtomicDance training files](setup.md#4-prepare-motion-and-evaluation-inputs). Run from the repository root in the EDGE environment. Choose one of the two commands below.

**First build.** This creates the index and checks all five fingerprints automatically.

```bash
python -m scripts.build_library
```

**Existing library.** If you already built the index, validate it without rewriting the files.

```bash
python -m scripts.build_library --check-only
```

The build reads `AtomicDance/atomic_aistpp/normalizer.pt` and `train/{motion.npy,music.npy,labels.npy,names.json}` beneath the same directory. Use the original array order. Each source row combines normalized 151-channel motion, 35-channel music features and integer labels at 30 fps. The source decoder uses EDGE's SMPL skeleton and PyTorch3D. Building the library runs on CPU and needs no Qwen or diffusion inference.

The builder stages work under `data/` and refuses to overwrite an existing `atomicdance_train/` or `atomicdance_train_curated/`. For a clean rebuild, move both generated directories aside first. The rest of `data/` contains viewer assets.

| Step | Output | Reference check |
| --- | --- | --- |
| Index contiguous nonzero label spans | `atomicdance_train/clips.jsonl`, `stats.json` | 17,733 windows and 21,651 spans |
| Reject discontinuities, prefer distinct sources within each label | `atomicdance_train_curated/clips.jsonl`, `stats.json` | 20,840 eligible spans and 2,000 selected clips across 100 labels |
| Find motion accents and calibrate their timing against source music | `pose_hits_music_calibrated.jsonl` and `.json` | 1,781 clips with 3,423 accents |
| Measure changes in joint velocity | `motion_change.json` | Three-frame window at 30 fps |
| Describe trajectories using joint rules | `samples_with_captions.jsonl` | Chinese and English descriptions for all 2,000 clips |
| Measure joint speed and estimate source tempo | `style_features.json` | 2,000 speed estimates and 1,999 reliable tempo estimates |

After selection, all outputs go under `data/atomicdance_train_curated/`. The planner reads the JSON array of accents. Captioning reads the equivalent JSONL. The builder checks both against the selected clip IDs and frame intervals. Each `clip_frame` is relative to the start of its clip. Adding `start_frame` gives the source `sample_frame`. End frames are exclusive.

The validator prints five SHA-256 comparisons with the original experiment. It checks the ordered clip selection, beat and accent frame indices, bilingual captions, stored style measurements and motion change rounded to four decimals. The fingerprints exclude local paths. They verify selected fields of the library and do not guarantee identical GPU output.

- Exit code `0` means all five fingerprints match.
- Exit code `1` indicates missing inputs, a failed stage or inconsistent files.
- Exit code `2` means the library is internally consistent but differs from the reference. It remains available for inspection. If selection differs, check the training release, row order and normalizer. If later stages differ, check the pinned PyTorch, NumPy and PyTorch3D versions before comparing scores.

The style file also records a hash of the exact local caption JSONL. Default text retrieval rejects a missing or mismatched style file. To regenerate only that file from a verified local caption index, run `python -m dance_agent.motion_retrieval.build_style_features` in the EDGE environment, then repeat the check.

## Inspect one plan

The following command uses the first E08 prompt and stops before diffusion. Set `DANCE_TEXT_PYTHON` as in [text setup](setup.md#2-isolate-text-retrieval). Each command needs a fresh output directory.

```bash
python -m dance_agent --audio studio-data/audio/E08.wav \
  --instruction '慵懒的 hip-hop，动作松弛，幅度小。' \
  --seed 42 --plan-only --output-dir runs/plan-e08-c1
```

Inspect `runs/plan-e08-c1/retrieval/plan.json` for scheduled clips, matched accent frames, text scores and blank intervals. Omit `--instruction` to get the music-only planner. The planner keeps the source playback speed, reserves at least 0.5 s between placements and at both ends, and caps the fixed share at 56%. Text can add up to 0.30 to placement scores.

For a pure style request, the [hybrid retriever](../dance_agent/motion_retrieval/retriever.py) normally gives measured motion features a weight of 0.60 and the text similarity the remaining weight. If it detects an explicit pace, pause, beat or sequence of stages in such a request, it raises the feature weight to at least 0.88. Prompts about specific body parts and actions follow separate matching rules. All three retrieval backends use the same source-genre filter when a prompt names a recognized genre.

The launcher defaults to the active Python for EDGE and music. Use `--edge-python` or `--music-python` to override them. For hybrid and embedding queries, `--text-python` takes priority over `DANCE_TEXT_PYTHON` and then the active Python. The encoder prefers `models/Qwen3-Embedding-0.6B/`. If absent, it requests `Qwen/Qwen3-Embedding-0.6B` at revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`. Caption vectors are cached under `cache/motion_retrieval/`.

Remove `--plan-only` and use a new directory to generate motion. The launcher uses one completion seed matching `--seed` unless `--edge-seeds` is supplied. EDGE fills the gaps in overlapping 150-frame windows with a stride of 75 frames and 75 sampling steps. The output includes `edge/video.mp4`, `edge/summary.json` and `edge/motion.npz`. The archive contains 24-joint Z-up coordinates, 151-channel motion, the fixed-frame mask, skeleton parents and frame rate. Continue to [benchmark generation and scoring](experiments.md) for the matched comparisons.

## Local code checks

These tests use temporary fixtures and mock embedding scores. They do not download data or load models. The packed-array test uses NumPy.

```bash
python -m unittest dance_agent.motion_retrieval.test_retriever scripts.test_library
```
