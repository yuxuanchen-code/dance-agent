# Reproduce the 20-second benchmark

Run these commands from the repository root. For the archived motion scores, use `python scoring/rescore.py` in the CPU environment described in the [README](../README.md). This page covers fresh generation, plus a separate CPU check of fixed playback.

## Experiment design

Each test excerpt spans 10.00–30.00 seconds of its source recording. The [manifest](../scoring/manifest.json) records track IDs, file hashes, prompts, frame counts and seeds. One motion has 600 frames at 30 fps. The same two seeds, 42 and 43, control clip sampling and EDGE completion.

| Condition | Tracks per seed | What changes |
| --- | ---: | --- |
| A | 15 | Each track plays against one fixed House routine. Only the music changes. |
| B | 15 | The planner selects and places clips from the music. EDGE fills the gaps. |
| C1 | 15 | The planner also receives the first prompt for this track. |
| C2 | 4 | E08–E11 get an alternate prompt with the same audio, library and seed. |

**A is a selected fixed baseline.** We evaluated 16 playback candidates on these tracks and chose E15 House for its low hit rate, high jerk and high foot slide. The comparison measures performance relative to that particular routine. Its jerk and foot slide are constant across songs. Both seeds reuse the same motion. The E15 routine identifier and the E15 music case refer to different assets.

The batch verifies the [House metadata](../scoring/baseline_A.json) and the saved [joint sequence](../scoring/seed42/E15_A.npz) before copying it. This file already includes floor calibration. No separate AIST++ download is required for playback.

## Check A on CPU

With NumPy installed, these two commands reproduce 15 rows per seed from the fixed joints and the archived reference beats. Read `runs/house-check/results/seed42/per_clip.csv` and the corresponding `seed43` file. The mean BAS should be about 0.22872.

```bash
python experiments/run_eval_batch.py --run-dir runs/house-check --conditions A
python experiments/export_and_score.py --run-dir runs/house-check --conditions A
```

## Generate one test case

For B and C, first complete the [generation setup](setup.md), including the AtomicDance library, EDGE, music encoder and text encoder. Activate the EDGE environment and set `DANCE_TEXT_PYTHON` to the absolute path of the text environment's Python. Both generation commands accept `--text-python` and `--gpu` as overrides.

The viewer already includes the original E01, E08 and E10 excerpts. Try E08 with its two prompts before running the full set.

```bash
python experiments/prepare_benchmark.py --demo-audio --run-dir runs/one-track
python experiments/run_eval_batch.py --run-dir runs/one-track --cases E08 --seeds 42
python experiments/export_and_score.py --run-dir runs/one-track --cases E08 --seeds 42
```

Expect four rows in `runs/one-track/results/seed42/per_clip.csv`. For each generated condition, inspect `raw/seed42/E08/<condition>/retrieval/plan.json` and `edge/video.mp4` under the same run. A uses the stored joint file directly.

## Generate and score all tracks

Obtain the original WAV files through the [FineDance project](https://github.com/li-ronghui/FineDance) and point `--music-wav` at the extracted `music_wav` directory. The IDs in E01–E15 order are `098 161 065 012 063 204 211 198 092 132 193 179 143 036 137`. Keep the leading zeroes in filenames such as `098.wav`. The experiment uses the audio only.

```bash
python experiments/prepare_benchmark.py --music-wav /path/to/FineDance/music_wav
python experiments/run_eval_batch.py
python experiments/export_and_score.py
python scoring/report.py --results runs/c3_eval_15tracks/results
```

Preparation writes PCM16 excerpts to `runs/c3_eval_15tracks/audio/` at their original sample rates and checks each SHA-256 digest. Existing excerpts are checked before reuse. To audit beat extraction separately, run the following in the EDGE environment.

```bash
python experiments/prepare_benchmark.py --verify-only --recompute-beats
```

This uses librosa 0.9.2 with a mono percussive signal at 22,050 Hz, onset FFT length 2,048, hop length 256 and beat tracker tightness 100. It writes `beats.regenerated.json` under the run directory and checks each timestamp to six decimal places. Scoring always uses the [frozen beat file](../scoring/beats.json). The planner analyzes its WAV independently.

A complete run produces 68 new trajectories and 30 fixed-playback rows across the two seeds. For each generated sequence the exporter decodes the reference clips from AtomicDance, checks their placed intervals against the output mask, and shifts both sets of joints by the same floor estimate. The estimate is the second percentile of ankle and toe heights across the clip.

| Output under `runs/c3_eval_15tracks/` | Contents |
| --- | --- |
| `raw/seed42/E08/C1/` | Example input, retrieval plan, EDGE motion, preview and timing |
| `exported/seed42/E08_C1.npz` | Scoring joints, frame rate, fixed-frame mask and reference joints |
| `results/seed42/per_clip.csv` | 49 rows, one per track and condition |
| `results/seed43/per_clip.csv` | Same design with the second seed |
| `results/seed*/summary.json` | Per-condition and paired summaries |

For a subset, pass identical `--cases`, `--conditions` and `--seeds` to batch and export. Reserve the main report command for complete runs. Use a new `--run-dir` throughout for another experiment. A repeated batch can reuse completed clips with matching recorded commands. Export stops if a selected output directory already exists. Hardware and numerical differences can affect a fresh generation.

## Body cues and retrieval ablation

After the main run, generate the 12 body-control clips in the EDGE environment, run the retrieval ablation with the text interpreter, then print the control tables.

```bash
python experiments/run_action_control_eval.py
"$DANCE_TEXT_PYTHON" experiments/run_retriever_ablation.py
python scoring/controls.py --run-dir runs/c3_eval_15tracks
```

- **Body control** compares four [Chinese cues](../experiments/_actions.py) on E01, E08 and E10 with their seed-42 B outputs. It records arm and leg speeds, their ratio, wrist separation and shoulder-line yaw speed. For fixed-only and gap-only velocities, both endpoints must belong to the same region. The full-clip measurements include transitions. See `results/action_control_summary.json`.
- **Retrieval** evaluates rules, Qwen embeddings and hybrid retrieval on 19 track prompts plus four body cues. There are 23 query instances and 19 distinct strings. Coverage counts nonempty results. Genre precision checks source labels and action precision checks caption or tag keywords, including exclusions for the leg restriction. Each uses up to ten returned clips per query. The timing field depends on the machine. See `results/retriever_ablation.json`.
- **Paired prompts** use E08–E09 for movement speed and reach and E10–E11 for source genre counts. The analysis groups prompts by meaning because their order varies between tracks.

For the archived control measurements, run `python scoring/controls.py` with no arguments.
