# Dance Agent study materials

## Music and movement

- The evaluation uses 20-second music excerpts from [FineDance](https://github.com/li-ronghui/FineDance), Ronghui Li et al., *FineDance: A Fine-grained Choreography Dataset for 3D Full Body Dance Generation*, ICCV 2023. The [FineDance license](https://github.com/li-ronghui/FineDance/blob/main/LICENSE) covers the source material.
- The fixed routine uses [AIST++](https://google.github.io/aistplusplus_dataset/) motion annotations by Google LLC, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See Ruilong Li et al., *AI Choreographer: Music Conditioned 3D Dance Generation with AIST++*, ICCV 2021. We excerpted, resampled and retargeted the motion. See the [source frames](scoring/baseline_A.json) and [motion processing notes](stage/TRACKS.md). The [fixed-routine comparison](docs/sensitivity.md) uses motion accent times and two motion statistics derived from 16 AIST++ routines, including the main House routine.
- We used the [AIST Dance Video Database](https://aistdancedb.ongaaccel.jp/). Shuhei Tsuchida, Satoru Fukayama, Masahiro Hamasaki and Masataka Goto, *AIST Dance Video Database: Multi-genre, Multi-dancer, and Multi-camera Database for Dance Information Processing*, ISMIR 2019.
- The planner retrieves [AtomicDance](https://github.com/oceanflowlab/AtomicDance) phrases using [Qwen3 embeddings](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) and motion features. [EDGE](https://github.com/Stanford-TML/EDGE) completes the transitions.

## Viewer

The default avatar is VRM1_Constraint_Twist_Sample v1.0.1, © 2022 pixiv Inc. The file contains its [VRM 1.0 permissions](https://vrm.dev/licenses/1.0/). The viewer uses [Three.js](https://github.com/mrdoob/three.js), [three-vrm](https://github.com/pixiv/three-vrm) and [Inter](lib/LICENSE-Inter.txt).

The second built-in avatar is [Sakurada Fumiriya](https://vroid.pixiv.help/hc/en-us/articles/360014788554-Sakurada-Fumiriya), released under [CC0](https://creativecommons.org/publicdomain/zero/1.0/) by the VRoid project at pixiv. The [VRM source](https://github.com/madjin/vrm-samples/blob/master/vroid/beta/Sakurada_Fumiriya.vrm) retains its original rig and mesh in the viewer. We reduced texture resolution for the web.

## Third-party implementations

The generation code uses [Jukebox](https://github.com/rodrigo-castellon/jukebox), [jukemirlib](https://github.com/rodrigo-castellon/jukemirlib), [PyTorch3D](https://github.com/facebookresearch/pytorch3d) and [librosa](https://github.com/librosa/librosa). See the [generation setup](docs/setup.md) for revisions, local changes and asset locations. The upstream projects provide their own terms for using their code, weights and datasets.

Dance Agent was developed for C3 in CSC5051 Natural Language Processing, Fall 2026.
