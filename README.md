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
- [Experimental PointWorld + PI Action Head](#experimental-pointworld--pi-action-head)
- [Model Architecture](#model-architecture)
- [Data Schema](#data-schema)
- [Setup](#setup)
- [Datasets And Checkpoints](#datasets-and-checkpoints)
- [Training](#training)
- [Evaluation](#evaluation)
- [Visualization](#visualization)
- [Server And Docker Workflow](#server-and-docker-workflow)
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

<a id="experimental-pointworld--pi-action-head"></a>
## Experimental PointWorld + PI Action Head

This private branch adds an optional robot action-trajectory head on top of
PointWorld. The original PointWorld release predicts future 3D scene point
flows conditioned on an observed scene and a robot motion trajectory. It is a
world/dynamics model, not a robot policy. The extension in this branch adds a
PI-style flow-matching head that predicts the robot's own future action chunk.

The extension is feature-gated and disabled by default:

```bash
--enable_action_head=true
```

Current v0.1 action space is Franka single-arm delta end-effector control:

```text
action[t] = [dx, dy, dz, d_rx, d_ry, d_rz, gripper]
```

where `d_rx,d_ry,d_rz` is a rotation-vector delta and `gripper` is `-1` for
close and `1` for open. The default horizon is 10 future steps.

### Why the action head is not attached after scene dynamics

PointWorld's scene dynamics predictor consumes the future robot point-flow
trajectory (`robot_flows`) as a condition. If an action head directly reads the
scene-dynamics output during training, it can leak future robot motion into the
policy target. This branch avoids that leakage in v0.1:

```text
current RGB-D / point cloud / robot state
        |
PointWorld scene encoder + current robot tokens
        |
PI-style flow-matching action head
        |
future 10-step delta EEF / gripper action chunk
```

The original PointWorld dynamics path is still kept:

```text
current scene + candidate robot trajectory
        |
PointWorld dynamics predictor
        |
future scene point trajectories / confidence
```

A later closed-loop version can sample candidate action chunks, convert them to
robot point flows, run PointWorld as a world model, and use scene-dynamics costs
for reranking or safety filtering.

<a id="model-architecture"></a>
## Model Architecture

### Original PointWorld path

The original model has three main pieces:

1. `SceneFeatureEncoder` builds per-scene-point features from RGB-D camera
   inputs and point metadata.
2. Robot point-flow tokens are built from future robot geometry, projected into
   the PointWorld channel dimension, and given temporal embeddings.
3. `DynamicsPredictor` uses PTv3 to fuse scene and robot tokens, then predicts
   relative future scene point motion and uncertainty:

```text
outputs["scene_flows"]          # (B, T, Ns, 3)
outputs["scene_relative_norm"]  # normalized relative scene flow
outputs["log_var"]              # aleatoric uncertainty
outputs["confidence"]           # confidence derived from log_var
```

The release horizon is fixed at:

```text
CONTEXT_HORIZON = 1
PRED_HORIZON = 10
T = 11
```

### PI-style action head path

The action extension lives in `pointworld/pi_action_head.py` and is connected in
`BaseModel` when `--enable_action_head=true`.

Inputs to the action head:

```text
condition_tokens = concat(scene_feat0, robot_feat[:, 0])
condition_mask   = concat(scene_exists0, robot_exists[:, 0])
```

Only current-step robot tokens are used. The head does not read future
`robot_flows` and does not read PointWorld's scene-dynamics prediction.

Training objective:

1. Build 7D delta-EEF labels from `right_gripper_pose` and `right_gripper_open`.
2. Normalize deltas with `--action_xyz_scale` and `--action_rot_scale`.
3. Sample flow-matching time `t`.
4. Interpolate from Gaussian noise to the target action chunk.
5. Predict velocity with a Transformer decoder conditioned on PointWorld tokens.
6. Add `action_loss_weight * action_loss` to the original scene-flow loss.

Inference output when the head is enabled:

```text
outputs["normalized_actions"]  # (B, action_horizon, 7)
outputs["delta_ee_actions"]    # denormalized Franka delta-EEF actions
```

<a id="data-schema"></a>
## Data Schema

### Core PointWorld batch keys

The release dataloader builds padded tensors with existence masks:

| Key | Shape | Meaning |
|---|---:|---|
| `scene_flows` | `(B, T, Ns, 3)` | Scene point positions. Future scene positions are masked for context. |
| `scene_features` | `(B, T, Ns, Ds)` | Gathered scene features such as colors, normals, gripper-open, distance-to-robot. |
| `scene_exists` | `(B, T, Ns)` | Valid scene-point mask after padding. |
| `robot_flows` | `(B, T, Nr, 3)` | Robot mesh/point positions through the trajectory. |
| `robot_features` | `(B, T, Nr, Fr)` | Robot point features such as colors, normals, gripper-open, velocity, acceleration. |
| `robot_exists` | `(B, T, Nr)` | Valid robot-point mask after padding. |
| `gt_scene_flows` | `(B, T, Ns, 3)` | Supervision target for future scene point positions. |
| `gt_scene_flows_relative` | `(B, T, Ns, 3)` | Relative scene point displacement target. |
| `__domain__` | `List[str]` | Domain string, e.g. `droid` or `behavior`. |

### Action-head supervision keys

The v0.1 action head requires Franka end-effector labels already present in the
release pipeline:

| Key | Shape | Meaning |
|---|---:|---|
| `right_gripper_pose` | `(B, T, 7)` | EEF pose `[x, y, z, qx, qy, qz, qw]`. |
| `right_gripper_open` | `(B, T, 1)` or `(B, T)` | Gripper open/close state. |

The target builder converts them into:

```text
delta_xyz[t]    = pose[t+1, :3] - pose[t, :3]
delta_rot[t]    = rotvec(quat[t+1] * inverse(quat[t]))
gripper[t]      = 1 if open else -1
target[t]       = [delta_xyz, delta_rot, gripper]
```

Default normalization:

```text
xyz normalized by 0.05 meters
rotation normalized by 0.25 radians
gripper kept in [-1, 1]
```

Relevant CLI knobs:

```bash
--action_horizon=10
--action_xyz_scale=0.05
--action_rot_scale=0.25
--action_clip_norm=1.0
--action_condition_max_tokens=1024
```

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

The action head is trained jointly with the original scene-flow objective. The
original PointWorld loss remains active; `action_loss` is added only when the
head is enabled and action labels are present in the batch.

```bash
python train.py \
  --domains=droid \
  --data_dirs=/path/to/droid/wds \
  --norm_stats_path=stats/droid \
  --enable_action_head=true \
  --action_horizon=10 \
  --action_dim=7 \
  --action_loss_weight=1.0 \
  --action_head_hidden_dim=256 \
  --action_head_num_layers=4 \
  --action_head_num_heads=8 \
  --action_num_inference_steps=4 \
  --batch_size=<BATCH_SIZE> \
  --num_workers=<NUM_WORKERS> \
  --eval_num_workers=<EVAL_NUM_WORKERS> \
  --eval_freq=-1
```

The main action-head logs are:

```text
action_loss
action_loss_weighted
total_loss_with_action
```

Practical training notes:

- Start from a released or locally trained PointWorld checkpoint if possible,
  then fine-tune with `--enable_action_head=true`.
- Keep `--action_condition_max_tokens` modest for first runs; 512 or 1024 is a
  useful smoke-test range.
- The v0.1 action target is delta EEF, not joint action. If your controller uses
  joint commands, add a separate target builder and set a matching action space.
- The current head is randomly initialized unless you add checkpoint-loading
  logic for action-head weights.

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

Release `eval.py` still reports the original PointWorld scene-flow metrics. When
`--enable_action_head=true`, the model additionally samples action chunks and
adds them to the output dictionary, but there is not yet a benchmark rollout
metric for Franka control success in this repository.

```bash
python eval.py \
  --model_path "${MODEL_PATH}" \
  --domains=droid \
  --data_dirs=/path/to/droid/wds \
  --enable_action_head=true \
  --batch_size=1 \
  --eval_num_batches=100
```

For action-head development, run the lightweight smoke tests:

```bash
python -m py_compile \
  pointworld/pi_action_head.py \
  pointworld/base.py \
  pointworld/losses.py \
  arguments.py \
  tests/test_pi_action_head.py

python -m pytest tests/test_pi_action_head.py -q
```

If `pytest` is unavailable in a temporary Docker image, the tests can be invoked
directly:

```bash
python - <<'PY'
import runpy
ns = runpy.run_path("tests/test_pi_action_head.py")
for name in [
    "test_build_delta_ee_action_targets_from_gripper_pose",
    "test_delta_ee_normalization_round_trip",
    "test_flow_matching_action_head_loss_and_sampling_shapes",
]:
    ns[name]()
    print(f"PASS {name}")
PY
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

<a id="server-and-docker-workflow"></a>
## Server And Docker Workflow

For the current server setup, keep code, model weights, results, and datasets on
mounted host directories instead of writing them into the Docker image.

Example:

```bash
docker run -dit \
  --name pointworld_pi_yz \
  --gpus all \
  --ipc=host \
  --shm-size=128g \
  -v /home/yangzhao/code/PointWorld:/home/yangzhao/code/PointWorld \
  -v /home/models:/home/models \
  -v /home/results:/home/results \
  -v /home/pub_envs:/home/pub_envs \
  -v /home/datasets:/home/datasets \
  -v /home/datasets_2:/home/datasets_2 \
  starvla-cuda1263:shm-fix \
  bash
```

The current development branch is:

```bash
git checkout codex/pointworld-pi-head
```

The StarVLA image already contains PyTorch, CUDA, timm, and flash-attn. For
PointWorld imports, install the missing lightweight/runtime packages inside the
new container:

```bash
python -m pip install --no-cache-dir \
  addict==2.4.0 \
  spconv-cu124==2.3.8 \
  pytorch_kinematics==0.7.5 \
  webdataset==1.0.2 \
  torch-scatter \
  -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
```

Do not develop on `main`. Use feature branches and push regularly:

```bash
git checkout -B codex/pointworld-pi-head origin/main
git push -u origin codex/pointworld-pi-head
```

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
