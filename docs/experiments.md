# Reproduce the 20-second benchmark

Run these commands from the repository root. For the archived motion scores, use `python scoring/rescore.py` in the CPU environment described in the [README](../README.md). This page covers fresh generation, plus a separate CPU check of fixed playback.

The README and this guide use the same default run for the full benchmark. If you already finished that run, go straight to `python scoring/report.py --results runs/c3_eval_15tracks/results` or the [control experiments](#body-cues-and-retrieval-ablation). For a new run, use a fresh folder in every command. See [repeating and resuming runs](#repeating-and-resuming-runs).

## Experiment design

Each test excerpt spans 10.00–30.00 seconds of its source recording. The [manifest](../scoring/manifest.json) records track IDs, file hashes, prompts, frame counts and seeds. One motion has 600 frames at 30 fps. The same two seeds, 42 and 43, control clip sampling and EDGE completion.

| Condition | Tracks per seed | What changes |
| --- | ---: | --- |
| A | 15 | Each track plays against one fixed House routine. Only the music changes. |
| B | 15 | The planner selects and places clips from the music. EDGE fills the gaps. |
| C1 | 15 | The planner also receives the first prompt for this track. |
| C2 | 4 | E08–E11 get an alternate prompt with the same audio, library and seed. |

**A is a selected fixed baseline.** We evaluated 16 playback candidates on these tracks and chose E15 House for its low hit rate, high jerk and high foot slide. The comparison measures performance relative to that particular routine. Its jerk and foot slide are constant across songs. Both seeds reuse the same motion. The E15 routine identifier and the E15 music case refer to different assets. [Compare all 16 fixed routines](sensitivity.md) with `python scoring/sensitivity.py` in the CPU environment.

The batch verifies the [House metadata](../scoring/baseline_A.json) and the saved [joint sequence](../scoring/seed42/E15_A.npz) before copying it. This file already includes floor calibration. No separate AIST++ download is required for playback.

## Check A on CPU

With NumPy installed, these two commands reproduce 15 rows per seed from the fixed joints and the archived reference beats. Read `runs/house-check/results/seed42/per_clip.csv` and the corresponding `seed43` file. The mean BAS should be about 0.22872.

```bash
python experiments/run_eval_batch.py --run-dir runs/house-check --conditions A
python experiments/export_and_score.py --run-dir runs/house-check --conditions A
```

## Generate one test case

For B and C, complete the [generation setup](setup.md) and [build or verify the library](library.md#build-and-validate). Activate the EDGE environment and set `DANCE_TEXT_PYTHON` to the absolute path of the text environment's Python. The batch runner accepts `--text-python` and `--gpu` as overrides.

The viewer includes the original E01, E08 and E10 excerpts. Try E08 with its two prompts before running the full set. The batch runner reads the exact Chinese prompts from [the manifest](../scoring/manifest.json), including the genre in C1. Shortening or translating a prompt can change the ranking. Use the commands below when comparing with the published E08 scores.

```bash
python experiments/prepare_benchmark.py --demo-audio --run-dir runs/one-track
python experiments/run_eval_batch.py --run-dir runs/one-track --cases E08 --seeds 42
python experiments/export_and_score.py --run-dir runs/one-track --cases E08 --seeds 42
```

Expect four rows in `runs/one-track/results/seed42/per_clip.csv`. Compare them with the E08 rows in [seed42.csv](../data/seed42.csv). For each generated condition, inspect `retrieval/plan.json` and `edge/video.mp4` under `runs/one-track/raw/seed42/E08/<condition>/`. A uses the stored joint file directly.

You can also check the reference beats for the three bundled tracks before running inference. In the EDGE environment, run `python experiments/prepare_benchmark.py --demo-audio --run-dir runs/one-track --recompute-beats`. This verifies the WAV hashes, extracts beat times with librosa and compares them to the published timestamps.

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

For a subset, pass identical `--cases`, `--conditions` and `--seeds` to batch and export. Reserve the main report command for complete runs. Hardware and numerical differences can affect a fresh generation.

## Repeating and resuming runs

| Situation | How to continue |
| --- | --- |
| Retry an interrupted batch | Read `run.json` and `timing.json` in the failed clip directory if available. Fix the error, then move the incomplete clip directory, such as `raw/seed42/E08/C1/`, aside for inspection. Repeat the same batch command. Completed clips with matching recorded commands are reused. |
| Reprint scores after a successful export | Read the saved CSVs or run `python scoring/report.py --results runs/c3_eval_15tracks/results` for the full benchmark. The exporter refuses to overwrite either `exported/seed*/` or `results/seed*/` for a selected seed. |
| Export existing motions again | Preserve the original run. Copy its `raw/` directory to a fresh run folder and run the same export command with the new `--run-dir` and original selection. |
| Change prompts, model inputs, software or seeds | Start a new experiment. Use a fresh `--run-dir` for preparation, batch, export and any controls. Point `scoring/report.py --results` at that folder's `results/`. |
| Repeat beat extraction or a control experiment | The beat and control scripts protect existing JSON outputs. Preserve those files elsewhere before rerunning the same analysis, or start a new run. |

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

All three retrieval backends apply the [same genre filter](../dance_agent/motion_retrieval/retriever.py) for recognized genre requests. A matching source label tells us that the planner selected a phrase in the requested genre. This check cannot isolate the text encoder's contribution or establish the genre of the generated transitions.

For the archived control measurements, run `python scoring/controls.py` with no arguments.
