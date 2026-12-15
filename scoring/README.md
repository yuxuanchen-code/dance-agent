# Dance Agent Demo scoring

From the `Demo` folder, run either command with Python 3.9+ and NumPy. Both work offline on a CPU.

| Command | Result |
|---|---|
| `python3 scoring/rescore.py` | Recalculate the motion scores and check them against `data/seed42.csv` and `data/seed43.csv`. |
| `python3 scoring/prepare_page.py` | Rebuild `stage/skeletons.js`, `data/page.js`, `selected.csv`, `additional.csv` and `all.csv` from the bundled data. |

On Windows, use `py -3` in place of `python3`. The scoring script writes per-clip scores, summaries and a verification report to `scoring/recomputed/`. Add `--out PATH` to choose another folder. Numeric values must agree within an absolute tolerance of 1e-9.

## Data and conditions

The [manifest](manifest.json) lists 15 FineDance test tracks and the original Chinese prompts. Each excerpt runs from 10 to 30 seconds. The page and CSV exports use English translations. Scores use [music beats](beats.json) and 600 frames of 3D joint positions per clip at 30 fps.

- **A · Fixed playback** uses the same 20-second House recording on every track. We chose E15 after comparing candidate scores for this demo. [Source frames and checksums](baseline_A.json)
- **B · Audio** selects and arranges motion clips using the music.
- **C1 · Audio and text** adds a style instruction. **C2** changes that instruction for E08–E11.

Each seed contributes 49 rows. Both seeds share the 15 fixed A clips, giving 83 distinct clips across 98 rows. The demo shows 10 tracks from seed 42, with 30 A/B/C1 videos and four C2 comparisons.

## Reading the scores

| Metric | Interpretation |
|---|---|
| BAS, beat F1, motion accent hit rate | Higher means closer alignment. F1 and hit rate use one-to-one matches within ±100 ms. |
| Jerk P95, transition speed jump P95 | Lower means smoother motion across the clip or at the edges of fixed segments, respectively. |
| Foot slide, PFC | Foot slide measures horizontal speed during estimated contact. PFC combines root acceleration and foot displacement. |
| Anchor position error | Lower error in millimeters means the generated motion follows the fixed frames more closely. A has no anchors or transitions. |

E03 A has no matched beats. Its hit rate and F1 are zero. Its median matched-beat error is undefined, so summaries of that error for A and paired B–A differences use 14 tracks. BAS uses all 15.
