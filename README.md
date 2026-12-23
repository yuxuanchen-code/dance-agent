# Dance Agent

**Can a dancer hit the same beat with a relaxed groove or a sharp accent?** Dance Agent takes music and an optional instruction, retrieves short motion phrases and aligns their internal accents with the music. EDGE fills the gaps while keeping the selected poses fixed.

[Compare dances](https://yuxuanchen-code.github.io/dance-agent/) · [Switch avatars](https://yuxuanchen-code.github.io/dance-agent/studio.html) · [Explore all scores](https://yuxuanchen-code.github.io/dance-agent/index.html#results)

[![One dancer on E08 at 8.8 seconds, with music only, relaxed hip-hop and sharp accents](docs/compare.png)](https://yuxuanchen-code.github.io/dance-agent/index.html?track=E08)

*E08 at 8.8 s, seed 42. The relaxed prompt keeps the hands close to the torso. With sharp accents the arms open and one knee lifts. The speed labels average all 20 seconds.*

## Start here

| Goal | What you need | Entry point |
| --- | --- | --- |
| Watch the comparison offline | Desktop Chrome with WebGL 2 | Extract the full archive and open [index.html](index.html) or [studio.html](studio.html). See the [viewer guide](docs/viewer.md). |
| Reproduce the main table | CPU, Python 3.12 and NumPy | Run [rescore.py](scoring/rescore.py) on the included joint trajectories and beat times. |
| Generate new dances | Linux, an NVIDIA GPU, model weights and source data | Follow [environment and models](docs/setup.md), [motion library](docs/library.md) and [experiment commands](docs/experiments.md) in order. |

The browser replays saved dances. Switching avatars changes the rendering only. All scores use the original 24-joint skeleton before retargeting.

## Reproduce the main result on CPU

Run these commands from the repository root on macOS or Linux. The [CPU requirements](requirements.txt) pin NumPy 2.3.5 for Python 3.12. Once NumPy is installed, scoring works offline.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scoring/rescore.py
```

The last command checks the fixed House recording, detects accents from the final motion and recomputes **98 score rows**. It compares every field with the archived CSVs and exits with an error on a mismatch. Look in `scoring/recomputed/` for `table1.json`, `verification.json` and the two sets of per-clip scores. The web demo keeps its original files.

### Table 1 · Full 20-second clips, 15 tracks

| Condition | BAS ↑ | Accent hit rate ↑ | Beat F1 ↑ | Jerk P95 ↓ (m/s³) | Foot slide ↓ (cm/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · Fixed House playback | 0.2287 | 34.39% | 0.2260 | 1580.15 | **54.73** |
| B · Music only | **0.2728** | **48.51%** | **0.3178** | **1217.61** | 56.40 |
| C1 · Music and prompt | 0.2575 | 44.43% | 0.2816 | 1300.10 | 59.26 |

**Timing.** B improved BAS over A on 11 of 15 tracks. The mean difference was +0.0441 and jerk fell by 22.9%. A had the lowest estimated foot slide. Adding the first prompt reduced mean BAS by 0.0153 relative to B.

**Baseline selection.** A replays [one E15 House recording](scoring/baseline_A.json) at its original speed on every track. We selected it after comparing 16 routines on these tracks for low hit rate, high jerk and high foot slide. The comparison measures performance against this specific choice. It can overstate the gain relative to a randomly selected routine.

**Prompt control.** Run `python scoring/controls.py` to compare the two instructions for each track and seed. On E08 and E09, mean joint speed was **0.675 m/s** for relaxed movement and **1.171 m/s** for sharp movement (+73.5%). This comparison pairs prompts by meaning because their order flips on E09. The same command checks the source genres on E10 and E11 and summarizes saved body-control and retrieval measurements. See [metric definitions and evidence](scoring/README.md).

## How the experiment works

1. **Listen.** The planner uses librosa to find beats and musical accents. For evaluation we use [15 FineDance excerpts](scoring/manifest.json), each from 10 to 30 seconds at 30 motion frames per second.
2. **Select and place.** The motion library contains 2,000 training phrases from AtomicDance. With a prompt, rules, Qwen3-Embedding-0.6B and motion features guide retrieval. If the accent lies 12 frames into a phrase, a target beat at frame 68 puts its start at frame 56. The timing preserves the original motion speed.
3. **Complete.** The planner writes fixed intervals into a mask. [Constrained EDGE sampling](dance_agent/run_edge_retrieval_inpaint.py) fills the gaps in overlapping windows of 150 frames with a stride of 75 frames. After 75 DDIM steps, the system smooths velocity changes in the generated frames on each side of an anchor.
4. **Compare.** A, B and C1 share the same music. E08–E11 also have a second prompt, C2. For each generated condition, retrieval and completion use the same seed, 42 or 43. Table 1 averages seeds within each track and weights tracks equally. We count the identical A once per track and reserve C2 for paired prompt comparisons.

**Why 98 rows?** Each seed has 15 A, 15 B, 15 C1 and 4 C2 rows. Across both seeds there are 68 generated motions and 30 applications of the same fixed routine. The Compare playlist shows 10 tracks from seed 42. The Results tab covers the full benchmark.

## Regenerate from the source music

Use a separate GPU environment. The recorded motion stack used Python 3.10.22, PyTorch 2.4.0+cu121 and librosa 0.9.2. The text stack used Python 3.10.19, PyTorch 2.8.0+cu128 and Transformers 4.52.1. The [setup guide](docs/setup.md) identifies the [source revisions](environment/revisions.tsv), local patches, [weight checksums](environment/checkpoints.json) and model locations. It also explains how to set `DANCE_TEXT_PYTHON`.

After setup, run the following in the motion environment. Replace the FineDance path with the directory of original WAV files. The [benchmark guide](docs/experiments.md) covers obtaining the inputs, trying a subset and running the two additional control experiments.

```bash
python environment/check.py
python -m scripts.build_library
python experiments/prepare_benchmark.py --music-wav /path/to/FineDance/music_wav
python experiments/run_eval_batch.py
python experiments/export_and_score.py
python scoring/report.py --results runs/c3_eval_15tracks/results
```

The preparation step verifies the 15 excerpts against published hashes. The complete dataset and model weights are separate downloads. The generation commands use pretrained models with a rebuilt retrieval index. No fine-tuning step is required. The existing demo includes three WAVs for Avatar studio and audio in its comparison videos. Fresh GPU output may vary with hardware and libraries. The CPU check above uses the exact saved outputs.

To try a single instruction after setup and library construction, use an included track and a new output directory.

```bash
python -m dance_agent --audio studio-data/audio/E08.wav \
  --instruction '动作松弛，幅度小' --seed 42 --edge-seeds 42 \
  --output-dir runs/relaxed-example
```

Omit `--instruction` for music alone. Inspect `retrieval/plan.json` for the chosen phrases and `edge/video.mp4` for the completed dance.

## Verification and acknowledgements

Run `python -m unittest discover -s tests` for the scoring checks and `python -m unittest dance_agent.motion_retrieval.test_retriever scripts.test_library` for the retrieval and library tests. On macOS, `shasum -a 256 -c SHA256SUMS.txt` checks the original release files.

Developed for **CSC5051 Natural Language Processing · C3 · Fall 2026**. See [credits and source terms](CREDITS.md) for datasets, models, avatars and software.
