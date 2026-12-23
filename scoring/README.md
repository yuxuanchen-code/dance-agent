# Reproduce the motion scores

Run the commands from the [repository root](../README.md) with Python 3.12 and NumPy from [requirements.txt](../requirements.txt). No music download, GPU or network access is needed for the archived scores.

```bash
python scoring/verify_all.py
```

The complete check exits with a nonzero status on failure. These commands also work individually.

| Command | Scope |
| --- | --- |
| `python scoring/rescore.py` | Verify the House joints, score both seeds and reproduce Table 1. |
| `python scoring/check_report.py` | Check 72 reported values independently and write `scoring/recomputed/checks.csv`. |
| `python scoring/controls.py` | Print prompt, genre, body and retrieval results. |
| `python scoring/sensitivity.py` | Reproduce the [16-routine comparison](../docs/sensitivity.md) and draw the chart. |

## Files and checks

| File | Role |
| --- | --- |
| [manifest.json](manifest.json) | FineDance source IDs, cut times, WAV hashes, original prompts and seeds |
| [beats.json](beats.json) | Reference music events in seconds from the start of each cut, computed with librosa 0.9.2 |
| [baseline_A.json](baseline_A.json) | E15 House source recording, 60 fps source frames [60, 1260) sampled every other frame, floor calibration and joint checksum |
| [seed42/](seed42/) and [seed43/](seed43/) | Final 600 × 24 × 3 world-space joint positions in metres, z up, 30 fps. Generated files also contain a fixed-frame mask and reference positions. |
| [seed42.csv](../data/seed42.csv) and [seed43.csv](../data/seed43.csv) | Per-clip values checked after scoring |
| [features.jsonl](../data/features.jsonl) | Manifest digest and 68 retrieval plans with clip IDs, frame intervals and source genre information |

[rescore.py](rescore.py) checks all 30 A entries against the E15 joint checksum. It then calls [evaluate.py](evaluate.py) on each set of 49 motion files. The saved CSVs are comparison targets only. Numeric differences over 1e−9, changed labels, missing cases or duplicate rows fail verification.

The default output for `verify_all.py` and `rescore.py` is `scoring/recomputed/`. Pass `--out runs/check` to use another folder. The following files come from `rescore.py`.

- `seed42/per_clip.csv` and `seed43/per_clip.csv` contain fresh scores. Each folder also has `summary.json` with condition means and paired changes.
- `table1.json` reports equally weighted track means, BAS differences, the number of B wins over A, and fixed-frame and boundary diagnostics. It counts the identical A only once per track.
- `verification.json` lists the row count and largest numerical difference per seed.

To aggregate an existing complete run, use `python scoring/report.py --results scoring/recomputed`. The two subfolders must have all 49 rows each, including C2 on E08–E11. A subset can be scored with [the experiment scripts](../docs/experiments.md) but cannot supply Table 1.

## How the 72 report checks work

[check_report.py](check_report.py) implements the calculations separately from the scoring functions and does not read their output tables. It compares each measured value to the report at the displayed precision. Each row of `checks.csv` gives the section, quantity, expected and measured values, status and evidence. The same tracks contribute to multiple checks, so the number of checks does not measure sample size.

| Evidence | Quantities | Examples |
| --- | ---: | --- |
| Final joints, beat events, prompts, masks and retrieval plans | 45 | The 15 Table 1 cells, timing comparisons, placement statistics, anchor error, E10 wrist separation and paired prompt effects |
| Saved per-track body measurements | 22 | The 16 Table 2 cells and six leg-control checks |
| Saved per-query retrieval records | 5 | Coverage and action-label hits by backend |

For example, B uses 6.10 phrases on average and C1 uses 11.03. Their internal gaps average 1.53 s and 0.84 s, respectively. We average the gaps inside each sequence before averaging across sequences. Leading and trailing frames are excluded. The fixed shares are 50.84% and 49.59%. At E10 frame 282 (9.4 s) with seed 42, wrist separation rounds to 72 cm for C1 and 5 cm for C2.

Use `python scoring/check_report.py --csv runs/audit.csv` for another destination. On its own the program returns 0 on success, 1 on a numerical mismatch and 2 on an invalid input or output. The last 27 values require a [fresh control experiment](../docs/experiments.md#body-cues-and-retrieval-ablation) to measure again from source. The CPU audit aggregates the saved records.

## Metric definitions

All scores use the full 20 seconds at the original frame rate. Changing the avatar, camera, playback speed or highlighted interval leaves them unchanged. [motion_metrics.py](motion_metrics.py) implements the following definitions.

**Motion accents.** Compute the magnitude of each joint’s velocity from consecutive frames, then average across joints. Smooth this speed curve with a Gaussian of standard deviation five frames at 30 fps. An accent is a strict local minimum inside the curve. Velocity samples are timed halfway between poses. The detector uses the final joint positions independently of the retrieval plan.

**Music and matches.** The beat tracker uses the percussive component of a mono signal at 22,050 Hz. The frozen events are automatic estimates. For one-to-one matching, assign music beats and motion accents in chronological order within ±100 ms. Maximize the number of pairs, then minimize total absolute timing error. Let M be the number of pairs, D the number of motion accents and B the number of music beats.

| Metric | Computation | Interpretation |
| --- | --- | --- |
| Beat Alignment Score (BAS) | For every music beat find its nearest motion accent at distance d seconds. Average `exp(−0.5 × (d / 0.10)²)`. | Higher means closer timing. A motion accent can serve multiple beats in this metric. |
| Accent hit rate | M / D | Fraction of detected motion accents landing on music beats. |
| Music beat coverage | M / B | Fraction of music beats paired with a motion accent. |
| Beat F1 | 2M / (B + D) | Rewards both precision and coverage. |
| Jerk P95 | 95th percentile of the norm of third differences of positions multiplied by fps³ across joints and frames. | Lower means fewer abrupt changes in acceleration, in m/s³. Sharp intended hits can raise jerk too. |
| Foot slide | Mean horizontal speed in cm/s during estimated contact. An ankle or toe must be within 5 cm of the floor at both endpoints, with vertical speed at most 0.20 m/s. | Lower means less horizontal movement during estimated contact. Fast footwork and contact errors can affect this estimate. |
| Boundary jump P95 | At each fixed/generated boundary, take the larger adjacent change in the velocity vector for each joint and report the 95th percentile of the magnitudes. | Smaller jumps indicate smoother joins, in m/s. A has no generated joins. |
| Fixed-joint error | Mean and maximum Euclidean distance to the reference positions over fixed frames, in mm. | Checks whether completion preserves the selected poses. |

The scorer uses pelvis index 0 and foot indices 7, 10, 8 and 11. The supplemental PFC proxy combines normalized pelvis acceleration with the product of the smaller horizontal ankle/toe displacement on each foot. Undefined quantities are blank in CSV and null in JSON. For instance, E03 A has no one-to-one matches, so its matched timing error has no median. Its hit rate is zero.

## What the control analysis measures

[controls.py](controls.py) reads the original prompt assignments. It groups E08 and E09 by the relaxed or sharp instruction, checks that the recorded masks match the planned intervals, and measures speed and reach from the output joints. The speed comparison averages over two songs and two paired seeds.

- **Prompt change** averages the absolute speed difference between prompts with music and seed held constant. **Seed change** holds music and prompt constant and changes only the seed. The ratio compares 0.496 m/s with 0.125 m/s using unrounded values.
- **Reach** is mean distance from the pelvis to the two wrists, hands, ankles and toes. It increases by 5.76 cm for the sharp prompts.
- **Genre** checks the recorded labels of retrieved phrases on E10 and E11. These counts describe selection. Genre filtering is shared across the retrieval backends. These counts cannot isolate the contribution of the text embedding or classify the generated transitions.
- **Body control and retrieval ablation** use archived [per-case measurements](../data/controls/action_control_summary.json) and [per-query measurements](../data/controls/retriever_ablation.json). The CPU command averages these records. To regenerate them from model outputs and a rebuilt index, follow the [control experiment instructions](../docs/experiments.md).

The script [prepare_page.py](prepare_page.py) rebuilds the browser data files in place from the archived inputs. It is unnecessary for scoring. Keep the original demo data unchanged when evaluating a new run.
