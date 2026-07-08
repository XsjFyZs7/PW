<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

<h1 align="center">PointWorld</h1>

<p align="center">
Training and Evaluation Pipeline for "PointWorld: Scaling 3D World Models for In-The-Wild Robotic Manipulation".
</p>

<p align="center">
  <a href="https://github.com/NVlabs/PointWorld"><img src="https://img.shields.io/badge/Code-NVlabs%2FPointWorld-0969da.svg" alt="Code Repository"></a>
  <a href="https://point-world.github.io/"><img src="https://img.shields.io/badge/Project-Website-2ea44f.svg" alt="Project Website"></a>
  <a href="https://arxiv.org/pdf/2601.03782"><img src="https://img.shields.io/badge/Paper-PDF-1f6feb.svg" alt="Paper PDF"></a>
  <a href="https://arxiv.org/abs/2601.03782"><img src="https://img.shields.io/badge/arXiv-2601.03782-b31b1b.svg" alt="arXiv"></a>
  <a href="https://youtu.be/XPOsCwrYdk0"><img src="https://img.shields.io/badge/Video-YouTube-red.svg" alt="Video"></a>
  <img src="https://img.shields.io/badge/Branch-main-blue.svg" alt="main branch">
</p>

<p align="center">
  <a href="https://wenlong.page">Wenlong Huang</a><sup>1,†</sup>,
  <a href="https://scholar.google.com/citations?user=48Y9F-YAAAAJ&hl=en">Yu-Wei Chao</a><sup>2</sup>,
  <a href="https://cs.gmu.edu/~amousavi/">Arsalan Mousavian</a><sup>2</sup>,
  <a href="https://mingyuliu.net/">Ming-Yu Liu</a><sup>2</sup>,
  <a href="https://homes.cs.washington.edu/~fox/">Dieter Fox</a><sup>2</sup>,
  <a href="https://kaichun-mo.github.io/">Kaichun Mo</a><sup>2,*</sup>,
  <a href="https://profiles.stanford.edu/fei-fei-li">Li Fei-Fei</a><sup>1,*</sup>
  <br/>
  <sup>1</sup>Stanford University, <sup>2</sup>NVIDIA
  <br/>
  <sup>*</sup>Equal advising &nbsp;|&nbsp; <sup>†</sup>Work done partly at NVIDIA
</p>

<p align="center">
  <a href="https://point-world.github.io/">
    <img src="https://point-world.github.io/media/preview-card-1080p.jpg" alt="PointWorld teaser" width="100%"/>
  </a>
</p>

<p align="center"><em>
PointWorld is a large pre-trained 3D world model that predicts full-scene 3D point flows from partially observable RGB-D captures and robot actions, also represented as 3D point flows.
</em></p>

If you find this work useful in your research, please cite using the following BibTeX:

```bibtex
@article{huang2026pointworld,
  title={PointWorld: Scaling 3D World Models for In-The-Wild Robotic Manipulation},
  author={Huang, Wenlong and Chao, Yu-Wei and Mousavian, Arsalan and Liu, Ming-Yu and Fox, Dieter and Mo, Kaichun and Li, Fei-Fei},
  journal={arXiv preprint arXiv:2601.03782},
  year={2026}
}
```

<a id="table-of-contents"></a>
## 🗂️ Table of Contents

- [Important Notes](#important-notes)
- [PointWorld + PI Head Quick Guide](#pointworld--pi-head-quick-guide)
- [Setup](#setup)
- [Datasets And Checkpoints](#datasets-and-checkpoints)
- [Training](#training)
- [Evaluation](#evaluation)
- [Visualization](#visualization)
- [Known Limitations](#known-limitations)
- [Reference Projects And Papers](#reference-projects-and-papers)
- [Acknowledgements](#acknowledgements)
- [Contributing](#contributing)

<a id="important-notes"></a>
## 📌 Important Notes

- Released datasets and pretrained checkpoints are hosted on Hugging Face:
  - DROID generated H5 package: https://huggingface.co/datasets/nvidia/PointWorld-DROID
  - BEHAVIOR generated H5 package: https://huggingface.co/datasets/nvidia/PointWorld-BEHAVIOR
  - pretrained PointWorld checkpoints: https://huggingface.co/nvidia/PointWorld_models
- `main` is the training/evaluation code branch for release.
- `data` is the dataset preparation pipeline branch.
- Please first prepare the data using the `data` branch. Then return to `main` for training and evaluation.

<a id="pointworld--pi-head-quick-guide"></a>
## PointWorld + PI Head Quick Guide

This branch adds an optional Franka action head. Keep these two ideas separate:

| Part | Predicts | Used for |
|---|---|---|
| PointWorld | future scene point trajectories | world / scene dynamics |
| PI-style action head | future robot action chunk | robot policy output |

Action head switch:

```bash
--enable_action_head=true
```

Current action format:

```text
10 steps x 7D = [dx, dy, dz, d_rx, d_ry, d_rz, gripper]
```

Simple model picture:

```text
RGB-D / point cloud / robot state
        |
PointWorld scene encoder + current robot tokens
        |
PI-style flow-matching head
        |
future Franka delta EEF actions
```

Important detail: the action head only uses current scene/robot tokens. It does
not read future `robot_flows`, so it avoids leaking the answer during training.

Main files:

| File | Purpose |
|---|---|
| `pointworld/base.py` | connects PointWorld and the optional action head |
| `pointworld/pi_action_head.py` | flow-matching action head and 7D action target builder |
| `pointworld/losses.py` | adds `action_loss` into the total loss when enabled |
| `arguments.py` | CLI flags such as `--enable_action_head` |
| `tests/test_pi_action_head.py` | lightweight smoke tests |

Minimum data needed for action training:

| Key | Meaning |
|---|---|
| `scene_flows`, `scene_features`, camera tensors | scene observation for PointWorld |
| `robot_flows`, `robot_features` | robot geometry/state tokens |
| `right_gripper_pose` | Franka EEF pose `[x, y, z, qx, qy, qz, qw]` |
| `right_gripper_open` | gripper open/close label |

Useful command:

```bash
python train.py \
  --domains=droid \
  --data_dirs=/path/to/droid/wds \
  --norm_stats_path=stats/droid \
  --enable_action_head=true \
  --action_horizon=10
```

For the server, use branch `codex/pointworld-pi-head` and the Docker container
`pointworld_pi_yz`. Keep code/data/models mounted with `-v`; do not write large
artifacts into the image.

<a id="setup"></a>
## 🛠️ Setup

### Environment

The `main` branch provides a self-contained conda setup with no local editable dependencies.
Recommended baseline for reproducibility in `main`:
- Linux `x86_64`
- Python `3.10`
- NVIDIA driver compatible with CUDA 12.4 wheels

Recommended setup:

```bash
# from repo root
conda env create -n pointworld-env -f environments/train_eval.yml
conda activate pointworld-env
# used by the dataset/checkpoint download commands below
python -m pip install huggingface_hub==0.26.2
# timm is used for PTv3 DropPath; install without pulling extra transitive deps
python -m pip install timm==1.0.19 --no-deps
# flash-attn imports torch at build time, so install it after the base env exists
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
# keep urdfpy-compatible graph deps on a Python 3.10-safe networkx release
python -m pip install networkx==3.4.2 --no-deps
```

If you also need visualization extras:

```bash
conda env update -n pointworld-env -f environments/train_eval_viz.yml --prune
# used by the dataset/checkpoint download commands below
python -m pip install huggingface_hub==0.26.2
# timm is used for PTv3 DropPath; install without pulling extra transitive deps
python -m pip install timm==1.0.19 --no-deps
# flash-attn imports torch at build time, so install it after the base env exists
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
# keep urdfpy-compatible graph deps on a Python 3.10-safe networkx release
python -m pip install networkx==3.4.2 --no-deps
```

Dependency layout:
- `environments/requirements.txt`: canonical base dependency list for train/eval.
- `environments/train_eval_viz.yml`: optional visualization extras (`matplotlib`, `open3d`, `viser`).

### Third-Party Dependency (DINOv3)

Request access via the [official DINOv3 release page](https://github.com/facebookresearch/dinov3) first, then use the provided download URL.

```bash
git submodule update --init --recursive
mkdir -p third_party/dinov3/checkpoints
wget -O third_party/dinov3/checkpoints/<dinov3_vitl16_pretrain_*.pth> \
  "<URL_FROM_DINOV3_ACCESS_EMAIL>"
```

### Dataset Path Convention

Use this directory layout for generated datasets consumed by `main`:
- DROID WDS: `/path/to/droid/wds`
- BEHAVIOR WDS: `/path/to/behavior/wds`

The `arguments.py` defaults now follow this convention under `LOCAL_DATASET_DIR`:
- `droid` -> `${LOCAL_DATASET_DIR}/droid/wds`
- `behavior` -> `${LOCAL_DATASET_DIR}/behavior/wds`

<a id="datasets-and-checkpoints"></a>
## 📦 Datasets And Checkpoints

This branch consumes local WebDataset (WDS) shards and model checkpoints. It does
not consume the packaged Hugging Face archives directly.

### Released Dataset Packages

The generated H5/JSON datasets are distributed as packaged archives:

- DROID: https://huggingface.co/datasets/nvidia/PointWorld-DROID
- BEHAVIOR: https://huggingface.co/datasets/nvidia/PointWorld-BEHAVIOR

Each dataset repo includes `recover_dataset_from_parts.sh`. After downloading a
dataset package from Hugging Face, restore it with that script, then use the
`data` branch to run `data_integrity_check.py` and `convert_wds.py`.
DROID full-dataset restoration is multi-terabyte scale, but the DROID flow
package is split into independent shards. You can restore a small subset of
DROID flow shards or BEHAVIOR task packages for development and smoke tests,
then generate a local WDS manifest from that subset. Use the full package when
you need full-dataset evaluation. For DROID filtered metrics on a subset, make
sure the subset test clips are covered by the released confidence file described
below; arbitrary DROID flow shards are still useful for restore, conversion, and
unfiltered evaluation smoke tests.

Expected restored roots:

```text
/path/to/pointworld_droid_restored/droid
/path/to/pointworld_behavior_restored/behavior
```

Expected WDS roots consumed by this branch:

```text
/path/to/droid/wds
/path/to/behavior/wds
```

For DROID filtered metrics, the released DROID package includes an
expert-confidence artifact:

```text
droid/confidence/expert_confidence-seed=42.h5
```

After converting DROID H5 to WDS, copy that file into the generated WDS test
split as:

```text
/path/to/droid/wds/test/expert_confidence-seed=42.h5
```

Use the `data` branch README for the full restore, integrity-check, and H5-to-WDS
conversion commands, including subset restore examples.

### Released Pretrained Checkpoints

Pretrained checkpoints are hosted at:

```text
https://huggingface.co/nvidia/PointWorld_models
```

Download them into `pretrained_checkpoints/` while preserving the repo directory
layout.

Example:

```bash
huggingface-cli download nvidia/PointWorld_models \
  --local-dir pretrained_checkpoints \
  --include "small-droid/model-best.pt" \
  --include "large-droid/model-best.pt" \
  --include "large-droid+behavior/model-best.pt" \
  --include "filter_droid_test_split/model-last.pt"
```

The released scene-flow checkpoints are:

- `small-droid/model-best.pt`: DROID-only.
- `large-droid/model-best.pt`: DROID-only.
- `large-droid+behavior/model-best.pt`: DROID + BEHAVIOR.

The `filter_droid_test_split/model-last.pt` checkpoint is included for the
DROID confidence/filtering workflow; it is not one of the scene-flow checkpoints
used in the evaluation examples below.

<a id="training"></a>
## 🏋️ Training

### PTv3 Architecture Variant

PointWorld release now supports three PTv3 variants:
- `small`
- `base` (default)
- `large`

Set the variant explicitly with `--ptv3_size=<small|base|large>` in training/evaluation commands when needed.

### Single-Domain Training (DROID)

```bash
python train.py \
  --domains=droid \
  --data_dirs=/path/to/droid/wds \
  --norm_stats_path=stats/droid \
  --batch_size=<BATCH_SIZE> \
  --num_workers=<NUM_WORKERS> \
  --eval_num_workers=<EVAL_NUM_WORKERS> \
  --eval_freq=-1
```

Replace `/path/to/droid/wds` and worker/batch settings with values that match your machine.

### DROID Training With The PI-Style Action Head

```bash
python train.py \
  --domains=droid \
  --data_dirs=/path/to/droid/wds \
  --norm_stats_path=stats/droid \
  --enable_action_head=true \
  --action_horizon=10 \
  --action_loss_weight=1.0 \
  --batch_size=<BATCH_SIZE> \
  --num_workers=<NUM_WORKERS> \
  --eval_num_workers=<EVAL_NUM_WORKERS> \
  --eval_freq=-1
```

Watch `action_loss`, `action_loss_weighted`, and `total_loss_with_action` in logs.

### Single-Domain Training (BEHAVIOR)

```bash
python train.py \
  --domains=behavior \
  --data_dirs=/path/to/behavior/wds \
  --norm_stats_path=stats/droid_behavior \
  --batch_size=<BATCH_SIZE> \
  --num_workers=<NUM_WORKERS> \
  --eval_num_workers=<EVAL_NUM_WORKERS> \
  --eval_freq=-1
```

### Multi-Domain Training (DROID + BEHAVIOR)

```bash
python train.py \
  --domains=droid,behavior \
  --data_dirs=/path/to/droid/wds,/path/to/behavior/wds \
  --norm_stats_path=stats/droid_behavior \
  --batch_size=<BATCH_SIZE> \
  --num_workers=<NUM_WORKERS> \
  --eval_num_workers=<EVAL_NUM_WORKERS> \
  --eval_freq=-1
```

### DDP Training Template

```bash
torchrun \
  --standalone \
  --nproc_per_node=<NUM_GPUS> \
  train.py \
  --distributed=true \
  <your_train_args>
```

<a id="evaluation"></a>
## 📊 Evaluation

By default, release evaluation targets the `test` split.

Small WDS subsets are useful for validating that download, recovery,
conversion, checkpoint loading, and evaluation all work end-to-end. Treat
subset metrics as smoke-test outputs, not benchmark numbers.

### DROID Expert Confidence For Filtered Metrics

For DROID filtered metrics, use the released expert-confidence artifact from the
DROID dataset package:

```text
droid/confidence/expert_confidence-seed=42.h5
```

After converting DROID H5 to WDS in the `data` branch, copy it to:

```text
/path/to/droid/wds/test/expert_confidence-seed=42.h5
```

Regenerating confidence annotations from scratch is optional. Use the released
artifact when reproducing the results in the paper. The released confidence file
covers the DROID evaluation split, not every arbitrary flow shard. If you are
testing on a DROID subset, build the subset's WDS manifest from clips present in
that confidence file before running filtered metrics, or use the subset for
unfiltered pipeline smoke testing.

### 1. DROID Evaluation (Annotation-Aware)

The main DROID metric we focus on is:

- `full_eval/test/filtered_l2_moved/mean`

This metric uses the expert-confidence artifact to focus evaluation on reliable
moving-point regions and reduce noise from ambiguous/static parts of the scene.

To evaluate a released DROID checkpoint, set `MODEL_PATH` to any released
DROID-capable scene-flow checkpoint:

```bash
MODEL_PATH=pretrained_checkpoints/large-droid/model-best.pt
# or:
# MODEL_PATH=pretrained_checkpoints/small-droid/model-best.pt
# MODEL_PATH=pretrained_checkpoints/large-droid+behavior/model-best.pt
```

```bash
python eval.py \
  --model_path "${MODEL_PATH}" \
  --domains=droid \
  --data_dirs=/path/to/droid/wds \
  --confidence_thres=0.8 \
  --batch_size=1 \
  --eval_num_batches=-1
```

For quicker iteration, you can set `--eval_num_batches=<N>` (for example `100`) instead of full-dataset evaluation.

### Action-Head Evaluation

`eval.py` still reports scene-flow metrics. With `--enable_action_head=true`, it
also samples action chunks, but this repo does not yet include Franka rollout
success metrics.

```bash
python eval.py \
  --model_path "${MODEL_PATH}" \
  --domains=droid \
  --data_dirs=/path/to/droid/wds \
  --enable_action_head=true \
  --batch_size=1 \
  --eval_num_batches=100
```

For action-head development, run:

```bash
python -m py_compile \
  pointworld/pi_action_head.py \
  pointworld/base.py \
  pointworld/losses.py \
  arguments.py \
  tests/test_pi_action_head.py

python -m pytest tests/test_pi_action_head.py -q
```

### 2. BEHAVIOR Evaluation (Simulation-Only)

BEHAVIOR evaluation does not require the expert-confidence annotation because the data is noiseless.
Use the DROID+BEHAVIOR checkpoint for BEHAVIOR evaluation:

```bash
MODEL_PATH=pretrained_checkpoints/large-droid+behavior/model-best.pt
```

```bash
python eval.py \
  --model_path "${MODEL_PATH}" \
  --domains=behavior \
  --data_dirs=/path/to/behavior/wds \
  --norm_stats_path=stats/droid_behavior \
  --batch_size=1 \
  --eval_num_batches=-1
```

<a id="visualization"></a>
## 🎞️ Visualization

PointWorld visualization is built on top of [`viser`](https://github.com/nerfstudio-project/viser), which provides the live 3D viewer and GUI controls.

Use evaluation-time visualization by setting `--eval_viz_num > 0`:

```bash
python eval.py \
  --model_path "${MODEL_PATH}" \
  --domains=droid \
  --data_dirs=/path/to/droid/wds \
  --batch_size=1 \
  --eval_num_batches=100 \
  --eval_viz_num=8 \
  --viewer_port=8080
```

When running, open `http://localhost:8080` in your browser.

Visualization includes these controls:
- `Frame`: step through temporal evolution (frame-by-frame) across the sequence.
- `Ground-truth`: switch between model prediction and GT trajectories.
- `Upsample`: toggle between coarse and upsampled point rendering.
- `Scene flow density` and `Robot flow density`: reduce/increase the number of rendered flow vectors.
- `Scene Flow Thickness` and `Robot Flow Thickness`: adjust vector thickness for readability.
- `Point size`: adjust rendered point cloud size.
- `Full overlay opacity`: control overlay transparency.

Runtime behavior:
- After each visualized sample, the CLI prompts `Press ENTER to continue ...` (type `q` to stop).
- This prompt requires an interactive TTY (a real terminal stdin). If stdin is redirected/captured, the prompt may fail.
- In headless setups, SSH with a terminal attached and forward the viewer port if needed.

If you want to run evaluation without visualization, set `--eval_skip_viz=true` (or leave `--eval_viz_num=-1`).

<a id="known-limitations"></a>
## ⚠️ Known Limitations

- Eval outputs are not deterministic on GPU; small run-to-run variation is expected even with fixed seeds.
- Partial-batch comparisons (`eval_num_batches < full dataset`) are sensitive to `num_workers` and `eval_num_workers`; match these settings when comparing runs.
- The PI-style action head is experimental. It has smoke-test coverage, but no
  released Franka real-robot success benchmark in this repository yet.
- The action head currently supports Franka single-arm delta EEF 7D actions.
  Joint-space actions and bimanual actions require a new target builder and
  action-space config.
- The v0.1 action head uses current PointWorld tokens only. Scene-dynamics
  reranking or model-predictive control is a future step, not part of this
  initial implementation.

<a id="reference-projects-and-papers"></a>
## Reference Projects And Papers

| Project / Paper | What it informs |
|---|---|
| [PointWorld](https://point-world.github.io/) / [arXiv:2601.03782](https://arxiv.org/abs/2601.03782) | 3D world representation and future scene point-flow prediction. |
| [NVlabs/PointWorld](https://github.com/NVlabs/PointWorld) | Upstream release used as the base codebase. |
| [starVLA/starVLA](https://github.com/starVLA/starVLA) | PI/GR00T-style action heads, policy-server workflow, and Franka action-space conventions. |
| [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) | π0/π0.5-style flow-based VLA policies and action-chunk generation. |
| [huggingface/lerobot](https://github.com/huggingface/lerobot) | Robot dataset, policy, and evaluation ecosystem for action-learning baselines. |
| [YanjieZe/3D-Diffusion-Policy](https://github.com/YanjieZe/3D-Diffusion-Policy) | 3D point-cloud policy baseline and real-robot manipulation reference. |
| [zql-kk/FlowPolicy](https://github.com/zql-kk/FlowPolicy) | Flow-matching policy idea for 3D observation conditioned robot action generation. |
| [geyan21/ManiFlow_Policy](https://github.com/geyan21/ManiFlow_Policy) | Manipulation policy design using flow matching / consistency flow training. |



<a id="acknowledgements"></a>
## 🙏 Acknowledgements

We gratefully acknowledge the authors and maintainers of third-party projects that this repository depends on or adapts.
Modifications have been made where noted, and the original license terms remain in effect.

Third-party OSS attribution and license references for distributed or adapted code are documented in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

| Repository / Project | Usage in this repo | License |
|---|---|---|
| [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) | Scene encoder backbone submodule (`third_party/dinov3/`) | [DINOv3 License](third_party/dinov3/LICENSE.md) |
| [Pointcept/PointTransformerV3](https://github.com/Pointcept/PointTransformerV3) | Vendored/adapted PTv3 components (`ptv3/`) | [MIT](ptv3/LICENSE) |
| [facebookresearch/sonata](https://github.com/facebookresearch/sonata) | PTv3 lineage reference for adapted components | [Apache-2.0](https://github.com/facebookresearch/sonata/blob/main/LICENSE) |
| [StanfordVL/OmniGibson](https://github.com/StanfordVL/OmniGibson) | Adapted transform utilities (`transform_utils.py`) | [MIT](https://github.com/StanfordVL/OmniGibson/blob/main/LICENSE) |
| [UT-Austin-RPL/deoxys_control](https://github.com/UT-Austin-RPL/deoxys_control) | Additional adapted transform routines noted in `transform_utils.py` | [Apache-2.0](https://github.com/UT-Austin-RPL/deoxys_control/blob/main/LICENSE) |

<a id="contributing"></a>
## 🤝 Contributing

All external contributions must follow `CONTRIBUTING.md` in this repository.
In particular, commits must be signed off (`git commit -s`) to satisfy DCO requirements.
