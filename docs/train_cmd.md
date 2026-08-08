# Train Command（P1-A 训练管线测试与稳定性测试）

本文档基于 `arguments.py` 与 `docs/wam_todo.md` 的 P1-A 设计编写，给出：

- 管线逻辑 smoke test 命令（极短步数、可重复、关闭 wandb）
- P1-A 稳定性/收敛基线命令（分组学习率、`λ_world`、`delta_q`、`goal_conditioned`）
- 一组对照命令（`λ_world=0` 等 ablation）用于判断 world regularization 是否起效

> 运行目录统一使用：`/home/wangyuhan/PointWorld`
> 所有命令默认使用单卡训练；多卡请在最外层自行用 `torchrun` / `accelerate` 启动，并加 `--distributed=true`。

---

## 0. 当前默认使用的本地路径（不需要手动修改）

- WDS 数据目录（评估默认集，FrankaNav part1~4 train:test=9:1 全局 split）：`/home/datasets/FrankaNav/Tests/droid/wds_frankanav_allparts`
- 数据域：`droid`
- norm stats：`stats/droid`（仓库内 JSON：`/home/wangyuhan/PointWorld/stats/droid/norm_stats.json`）
- 训练启动用预训练 checkpoint：`/home/models/PointWorld/PointWorld_models/large-droid+behavior/model-best.pt`
- 评估默认 ckpt（version1 训练产物）：`/home/results/wangyuhan/pwa_ckpts/version1/model-last.pt`
- 默认单卡：`CUDA_VISIBLE_DEVICES=5`

---

## 1. 环境变量

所有命令都建议至少显式设置以下变量（按需选择）：

```bash
export WANDB_MODE=disabled        # 开发/逻辑测试阶段关闭 wandb（避免同步开销与污染线上项目）
# export WANDB_MODE=online        # 稳定性/正式实验改为 online
# export WANDB_API_KEY=xxx        # 如果没做过 wandb login，建议直接用环境变量
export CUDA_VISIBLE_DEVICES=5    # 固定单卡运行（默认使用 5 号卡）
```

> 如果显存不够，优先把：
> - `--batch_size` 从 2 降到 1（smoke），从 8 降到 4/2（stable）
> - `--num_workers` 同步降低到 batch_size 附近或更小，避免 dataloader 撑爆主机内存

---

---

## 2. 推荐执行总览（三条轨道，不要混跑）

P1-A 命令分成 **三条独立轨道**，不要在同一个 run 里混合目标：

| 轨道 | 目标 | wandb | 典型步数 | 对应章节 | 推荐顺序 |
|---|---|---|---|---|---|
| Track 1：逻辑测试 Smoke | 验证数据/模型/损失/分组 lr 分支跑通，不追求收敛 | disabled | 80 ~ 120 steps | 第 3 节 | 最先跑 |
| Track 2：正式基线 Stable Baseline | 跑 P1-A 默认配置，作为后续所有 ablation 的共同对照 | online | 长步数训练 | 第 4 节 | Track 1 通过后再跑 |
| Track 3：消融实验 Ablation | 验证 `λ_world`、world regularization 权重等变量是否真实起作用 | online | 与 baseline 保持一致的步数/种子 | 第 5 节 | Stable Baseline 确定后再跑 |

推荐的完整执行顺序：

1. Track 1.1 → 1.2 → 1.3（冒烟三件套：先保证“能跑、会存、分组优化能动”）
2. Track 2.1（稳定 baseline：`λ_world=0.1` + 10:3:1 分组 lr + 阶段解冻）
3. Track 3.1（对照：`λ_world=0`，仅删 world regularization）
4. Track 3.2（探索：`λ_world=0.2`，看更强正则对目标域是否更好）

> Track 1 固定 `WANDB_MODE=disabled`；Track 2/3 建议 `WANDB_MODE=online`，方便在同一个 wandb project 下直接对齐比较。

---

## 3. Track 1：逻辑测试 Smoke（推荐先跑）

这组命令的目标不是收敛，而是验证：

- P1-A 数据/模型/损失/分组 lr 分支能不能跑通
- checkpoint 能不能正常保存
- `goal_conditioned_action + delta_q + fusion_trunk + world_loss_weight` 组合不报错

### 3.1 P1-A 标准最小跑通（goal-conditioned + delta_q + world loss + fusion trunk）

```bash
export WANDB_MODE=disabled
export CUDA_VISIBLE_DEVICES=5

DOMAIN="droid"
DATA_DIR="/home/datasets/FrankaNav/Tests/droid_wds_ep_00152_back_side"
NORM_STATS_DIR="stats/droid"
CKPT="/home/models/PointWorld/PointWorld_models/large-droid+behavior/model-best.pt"
EXP_NAME="p1a_smoke_p1a_delta_q_goal_world_$(date +%Y%m%d_%H%M%S)"

python3 train.py \
  --domains="${DOMAIN}" \
  --data_dirs="${DATA_DIR}" \
  --norm_stats_path="${NORM_STATS_DIR}" \
  --model_path="${CKPT}" \
  --device=cuda \
  --ptv3_size=large \
  --predictor_dim=256 \
  --enable_action_head=true \
  --goal_conditioned_action=true \
  --action_target=delta_q \
  --action_horizon=10 \
  --action_dim=7 \
  --train_scene_loss=true \
  --world_loss_weight=0.1 \
  --freeze_pointworld_backbone=false \
  --fusion_trunk_num_layers=3 \
  --fusion_trunk_num_heads=8 \
  --fusion_trunk_dropout=0.1 \
  --lr_action_ratio=10.0 \
  --lr_encoder_ratio=3.0 \
  --lr_world_ratio=1.0 \
  --action_warmup_steps=20 \
  --unfreeze_encoder_after_steps=40 \
  --unfreeze_world_after_steps=60 \
  --batch_size=2 \
  --num_workers=4 \
  --grad_clip_max_norm=5.0 \
  --seed=0 \
  --deterministic_train=false \
  --disable_compile=true \
  --max_train_steps=80 \
  --exp_name="${EXP_NAME}" \
  --log_dir="train_logs"
```

### 3.2 世界正则对照（`λ_world=0`，smoke 版本）

这是 P1-A 必须的最小对照：同样结构，但关闭 `world_loss_weight`，用来判断 world regularization 到底有没有作用。

```bash
export WANDB_MODE=disabled
export CUDA_VISIBLE_DEVICES=5

DOMAIN="droid"
DATA_DIR="/home/datasets/FrankaNav/Tests/droid_wds_ep_00152_back_side"
NORM_STATS_DIR="stats/droid"
CKPT="/home/models/PointWorld/PointWorld_models/large-droid+behavior/model-best.pt"
EXP_NAME="p1a_smoke_ablation_world_loss_0_$(date +%Y%m%d_%H%M%S)"

python3 train.py \
  --domains="${DOMAIN}" \
  --data_dirs="${DATA_DIR}" \
  --norm_stats_path="${NORM_STATS_DIR}" \
  --model_path="${CKPT}" \
  --device=cuda \
  --ptv3_size=large \
  --predictor_dim=256 \
  --enable_action_head=true \
  --goal_conditioned_action=true \
  --action_target=delta_q \
  --action_horizon=10 \
  --action_dim=7 \
  --train_scene_loss=true \
  --world_loss_weight=0.0 \
  --freeze_pointworld_backbone=false \
  --fusion_trunk_num_layers=3 \
  --fusion_trunk_num_heads=8 \
  --fusion_trunk_dropout=0.1 \
  --lr_action_ratio=10.0 \
  --lr_encoder_ratio=3.0 \
  --lr_world_ratio=1.0 \
  --action_warmup_steps=20 \
  --unfreeze_encoder_after_steps=40 \
  --unfreeze_world_after_steps=60 \
  --batch_size=2 \
  --num_workers=4 \
  --grad_clip_max_norm=5.0 \
  --seed=0 \
  --deterministic_train=false \
  --disable_compile=true \
  --max_train_steps=80 \
  --exp_name="${EXP_NAME}" \
  --log_dir="train_logs"
```

### 3.3 action head + fusion trunk 基本形状 smoke（纯 action head warm，不打开 world 主体）

如果 2.1/2.2 遇到数值或梯度冲突，可以先跑这个版本：只验证 action 组 warm start 是否稳定（较长时间只训练 action 组）。

```bash
export WANDB_MODE=disabled
export CUDA_VISIBLE_DEVICES=5

DOMAIN="droid"
DATA_DIR="/home/datasets/FrankaNav/Tests/droid_wds_ep_00152_back_side"
NORM_STATS_DIR="stats/droid"
CKPT="/home/models/PointWorld/PointWorld_models/large-droid+behavior/model-best.pt"
EXP_NAME="p1a_smoke_action_group_warm_only_$(date +%Y%m%d_%H%M%S)"

python3 train.py \
  --domains="${DOMAIN}" \
  --data_dirs="${DATA_DIR}" \
  --norm_stats_path="${NORM_STATS_DIR}" \
  --model_path="${CKPT}" \
  --device=cuda \
  --ptv3_size=large \
  --predictor_dim=256 \
  --enable_action_head=true \
  --goal_conditioned_action=true \
  --action_target=delta_q \
  --action_horizon=10 \
  --action_dim=7 \
  --train_scene_loss=true \
  --world_loss_weight=0.1 \
  --freeze_pointworld_backbone=false \
  --fusion_trunk_num_layers=3 \
  --fusion_trunk_num_heads=8 \
  --fusion_trunk_dropout=0.1 \
  --lr_action_ratio=10.0 \
  --lr_encoder_ratio=3.0 \
  --lr_world_ratio=1.0 \
  --action_warmup_steps=60 \
  --unfreeze_encoder_after_steps=1000000 \
  --unfreeze_world_after_steps=1000000 \
  --batch_size=2 \
  --num_workers=4 \
  --grad_clip_max_norm=5.0 \
  --seed=0 \
  --deterministic_train=false \
  --disable_compile=true \
  --max_train_steps=120 \
  --exp_name="${EXP_NAME}" \
  --log_dir="train_logs"
```

---

## 4. Track 2：正式基线 Stable Baseline（建议做正式实验时用）

这是推荐作为 P1-A 基线的完整命令，核心参数：

- `goal_conditioned_action=true`
- `action_target=delta_q`
- `train_scene_loss=true` + `world_loss_weight=0.1`
- `fusion_trunk_num_layers=3`
- `lr_action:lr_encoder:lr_world = 10:3:1`
- `action_warmup_steps=500` → `unfreeze_encoder_after_steps=1500` → `unfreeze_world_after_steps=3000`

正式实验建议开 wandb online，方便直接看分组 lr、各组 loss、goal distance 曲线。

```bash
export WANDB_MODE=online
export CUDA_VISIBLE_DEVICES=5

DOMAIN="droid"
DATA_DIR="/home/datasets/FrankaNav/Tests/droid_wds_ep_00152_back_side"
NORM_STATS_DIR="stats/droid"
CKPT="/home/models/PointWorld/PointWorld_models/large-droid+behavior/model-best.pt"
EXP_NAME="p1a_stable_baseline_large_delta_q_goal_w0p1_10-3-1_$(date +%Y%m%d_%H%M%S)"

python3 train.py \
  --domains="${DOMAIN}" \
  --data_dirs="${DATA_DIR}" \
  --norm_stats_path="${NORM_STATS_DIR}" \
  --model_path="${CKPT}" \
  --device=cuda \
  --ptv3_size=large \
  --predictor_dim=256 \
  --enable_action_head=true \
  --goal_conditioned_action=true \
  --action_target=delta_q \
  --action_horizon=10 \
  --action_dim=7 \
  --train_scene_loss=true \
  --world_loss_weight=0.1 \
  --freeze_pointworld_backbone=false \
  --fusion_trunk_num_layers=3 \
  --fusion_trunk_num_heads=8 \
  --fusion_trunk_dropout=0.1 \
  --lr_action_ratio=10.0 \
  --lr_encoder_ratio=3.0 \
  --lr_world_ratio=1.0 \
  --action_warmup_steps=500 \
  --unfreeze_encoder_after_steps=1500 \
  --unfreeze_world_after_steps=3000 \
  --batch_size=8 \
  --num_workers=8 \
  --grad_clip_max_norm=5.0 \
  --seed=42 \
  --deterministic_train=false \
  --disable_compile=false \
  --exp_name="${EXP_NAME}" \
  --log_dir="train_logs"
```

如果显存不够：
- 先降 `--batch_size` 到 4 或 2
- batch_size 如果调小，可适当调小 `--num_workers`

---

## 5. Track 3：消融实验 Ablation（用来验证 P1-A 每一项真的带来收益）

### 5.1 无 world regularization（`λ_world=0`）

```bash
export WANDB_MODE=online
export CUDA_VISIBLE_DEVICES=5

DOMAIN="droid"
DATA_DIR="/home/datasets/FrankaNav/Tests/droid_wds_ep_00152_back_side"
NORM_STATS_DIR="stats/droid"
CKPT="/home/models/PointWorld/PointWorld_models/large-droid+behavior/model-best.pt"
EXP_NAME="p1a_ablation_no_world_reg_w0_$(date +%Y%m%d_%H%M%S)"

python3 train.py \
  --domains="${DOMAIN}" \
  --data_dirs="${DATA_DIR}" \
  --norm_stats_path="${NORM_STATS_DIR}" \
  --model_path="${CKPT}" \
  --device=cuda \
  --ptv3_size=large \
  --predictor_dim=256 \
  --enable_action_head=true \
  --goal_conditioned_action=true \
  --action_target=delta_q \
  --action_horizon=10 \
  --action_dim=7 \
  --train_scene_loss=true \
  --world_loss_weight=0.0 \
  --freeze_pointworld_backbone=false \
  --fusion_trunk_num_layers=3 \
  --fusion_trunk_num_heads=8 \
  --fusion_trunk_dropout=0.1 \
  --lr_action_ratio=10.0 \
  --lr_encoder_ratio=3.0 \
  --lr_world_ratio=1.0 \
  --action_warmup_steps=500 \
  --unfreeze_encoder_after_steps=1500 \
  --unfreeze_world_after_steps=3000 \
  --batch_size=8 \
  --num_workers=8 \
  --grad_clip_max_norm=5.0 \
  --seed=42 \
  --deterministic_train=false \
  --disable_compile=false \
  --exp_name="${EXP_NAME}" \
  --log_dir="train_logs"
```

### 5.2 更强 world regularization（`λ_world=0.2`）

```bash
export WANDB_MODE=online
export CUDA_VISIBLE_DEVICES=5

DOMAIN="droid"
DATA_DIR="/home/datasets/FrankaNav/Tests/droid_wds_ep_00152_back_side"
NORM_STATS_DIR="stats/droid"
CKPT="/home/models/PointWorld/PointWorld_models/large-droid+behavior/model-best.pt"
EXP_NAME="p1a_ablation_world_reg_w0p2_$(date +%Y%m%d_%H%M%S)"

python3 train.py \
  --domains="${DOMAIN}" \
  --data_dirs="${DATA_DIR}" \
  --norm_stats_path="${NORM_STATS_DIR}" \
  --model_path="${CKPT}" \
  --device=cuda \
  --ptv3_size=large \
  --predictor_dim=256 \
  --enable_action_head=true \
  --goal_conditioned_action=true \
  --action_target=delta_q \
  --action_horizon=10 \
  --action_dim=7 \
  --train_scene_loss=true \
  --world_loss_weight=0.2 \
  --freeze_pointworld_backbone=false \
  --fusion_trunk_num_layers=3 \
  --fusion_trunk_num_heads=8 \
  --fusion_trunk_dropout=0.1 \
  --lr_action_ratio=10.0 \
  --lr_encoder_ratio=3.0 \
  --lr_world_ratio=1.0 \
  --action_warmup_steps=500 \
  --unfreeze_encoder_after_steps=1500 \
  --unfreeze_world_after_steps=3000 \
  --batch_size=8 \
  --num_workers=8 \
  --grad_clip_max_norm=5.0 \
  --seed=42 \
  --deterministic_train=false \
  --disable_compile=false \
  --exp_name="${EXP_NAME}" \
  --log_dir="train_logs"
```

---

## 6. P1-A 独立评估轨道（eval_action.sh + eval_action.py）

本节对应 Todo#16 的独立脚本：`/home/wangyuhan/PointWorld/eval_action.py` + `eval_action.sh`。它与原 `eval.py / evaluation/tester.py` 是两条独立链路，不要混用：
- **eval_action.sh**：专注 action/goal/success 指标 + 同 batch `world+action` vs `action-only` 的成对 Δ 诊断（P1-A 专用）。
- **原 eval.py / tester.py**：继续负责 world 侧 scene-flow EPE、uncertainty/confidence 过滤、viser 可视化等点云质量评估。

### 6.0 eval_action.sh 环境变量速查（对应 `wam_todo.md` 补充表 2 CLI）

| 环境变量 | 默认值 | 含义 |
| --- | --- | --- |
| `DATA_DIR` | `/home/datasets/FrankaNav/Tests/droid/wds_frankanav_allparts` | eval 默认走 `RELEASE_EVAL_SPLITS=test`；该目录下需直接存在 `test/*.tar` 与根目录 `metadata_rank*.json`。 |
| `CKPT` | `/home/results/wangyuhan/pwa_ckpts/version1/model-last.pt` | 待评 ckpt；未训完 smoke 时可回退到预训练 `model-best.pt`。 |
| `MODE` | `both` | `world_action` = full forward；`action_only` = P1-A 部署路径；`both` = 成对 Δ 诊断。 |
| `EVAL_NUM_BATCHES` | `50` | smoke 用 10~50；Baseline/消融固定 `-1`（跑满 split）。 |
| `SUCCESS_Q` | `0.02,0.05` | joint-space success 阈值（rad）≈ 1.15° / 2.87°。 |
| `SUCCESS_EE_POS` | `0.02,0.05` | EE 位置成功阈值（2cm / 5cm）。 |
| `SUCCESS_EE_ROT` | `0.05,0.1` | EE 姿态成功阈值（≈2.9° / 5.7°）。 |
| `WRITE_NPZ` | `false` | 仅 Baseline 开，dump per-sample rollout 便于画 success 曲线。 |

### 6.1 Eval Track 1：训练 Smoke 后立刻跑（建议顺序 6.1.1 → 6.1.2 → 6.1.3）

#### 6.1.1 Smoke-1：`world+action` 健康度（10 batches）
```bash
export WANDB_MODE=disabled; export CUDA_VISIBLE_DEVICES=5
# 评估正式 ckpt 用 version1/model-last.pt；还没训就回退到预训练 large-droid+behavior/model-best.pt
MODE=world_action EVAL_NUM_BATCHES=10 ACTION_TARGET=delta_q \
  EXP_NAME=eval_smoke1_world_action \
  DATA_DIR="/home/datasets/FrankaNav/Tests/droid/wds_frankanav_allparts" \
  CKPT="/home/results/wangyuhan/pwa_ckpts/version1/model-last.pt" \
  bash eval_action.sh
```
- **意义**：先确认 full forward 本身数值健康；过不了说明 world 分支/data/contract 有问题，这时看 action-only 会误判。
- **关注输出**（查 `eval_action_logs/*/metrics_action.json`）：必含 `action/delta_q_pred_l2_last/mean`、`goal/q_final_err/mean`、`world/epe_mean/mean`、`world/confidence_mean/mean`、`meta/world_ran_rate/mean ≈ 1.0`，全部 `finite`。
- **失败先查**：norm_stats、data shard 是否一致，ckpt contract 有没有把 fusion_trunk 参数恢复对。

#### 6.1.2 Smoke-2：`action-only` 核心路线（10 batches，P1-A 默认推理路径）
```bash
export WANDB_MODE=disabled; export CUDA_VISIBLE_DEVICES=5
MODE=action_only EVAL_NUM_BATCHES=10 ACTION_TARGET=delta_q \
  EXP_NAME=eval_smoke2_action_only \
  DATA_DIR="/home/datasets/FrankaNav/Tests/droid/wds_frankanav_allparts" \
  CKPT="/home/results/wangyuhan/pwa_ckpts/version1/model-last.pt" \
  bash eval_action.sh
```
- **意义**：P1-A 最核心断言——推理期不跑 world 分支也能产出目标驱动动作。这条 fail 等于部署主张不成立。
- **关注输出**：
  1. 因果硬底线：`meta/world_ran_rate/mean < 1e-6`；`meta/world_skipped_confidence_rate/mean ≈ 1.0`
  2. 策略方向性：`goal/q_improvement/mean > 0`（可以小，不能全负）
  3. 数值稳定：`action/delta_q_pred_l2_last/mean` 不发散、不恒 0
- **失败先查**：fusion_trunk 是否真应用、`_rollout_terminal_delta_q_joints` 与训练口径是否一致、run_world_branch=False 是否被 confidence 分支偷偷回流。

#### 6.1.3 Smoke-3：`both` 成对诊断（50 batches，最推荐日常跑）
```bash
export WANDB_MODE=disabled; export CUDA_VISIBLE_DEVICES=5
MODE=both EVAL_NUM_BATCHES=50 WRITE_NPZ=false ACTION_TARGET=delta_q \
  EXP_NAME=eval_smoke3_both_pair \
  DATA_DIR="/home/datasets/FrankaNav/Tests/droid/wds_frankanav_allparts" \
  CKPT="/home/results/wangyuhan/pwa_ckpts/version1/model-last.pt" \
  bash eval_action.sh
```
- **意义**：同一 batch 两次 forward，直接拿 Δ=ao−wa。这是后续 baseline/ablation 做正式表格的主原型。
- **关注输出**：除前两条全套键外，必须额外有 `delta_ao_minus_world/goal/q_final_err/diff/mean`、`delta_ao_minus_world/goal/q_success_at_0p02/diff/mean`；直觉上 |Δsuccess| / std_err < 2（即不显著）就算成立。

### 6.2 Eval Track 2：Stable Baseline 正式对照（跑满 test split，用于写实验表）
```bash
export WANDB_MODE=disabled; export CUDA_VISIBLE_DEVICES=5
MODE=both EVAL_NUM_BATCHES=-1 SEED=42 \
  SUCCESS_Q="0.02,0.05" SUCCESS_EE_POS="0.02,0.05" SUCCESS_EE_ROT="0.05,0.1" \
  WRITE_NPZ=true ACTION_TARGET=delta_q \
  EXP_NAME=eval_baseline_p1a_version1_both_fullsplit \
  DATA_DIR="/home/datasets/FrankaNav/Tests/droid/wds_frankanav_allparts" \
  CKPT="/home/results/wangyuhan/pwa_ckpts/version1/model-last.pt" \
  bash eval_action.sh
```
- **意义**：产出实验汇报用 baseline 行：`w/q_success_0p02`、`ao/q_success_0p02`、`Δsuccess_0p02`、`Δq_final_err`，EE 可选 4 列。
- **关注输出**：主看 `ao/goal/q_success_at_0p02/mean` 与 Δ；WRITE_NPZ=true 会落 `trajectories_action.npz` 可画 cumulative success。

### 6.3 Eval Track 3：消融对照（与 Baseline 同参数，逐个 ckpt 跑 both）
```bash
export WANDB_MODE=disabled; export CUDA_VISIBLE_DEVICES=5
# 示例：评估另一个 ablation ckpt；将 CKPT 切换为对应版本即可（保持 seed/split/EVAL_NUM_BATCHES=-1 与 Baseline 完全一致）
MODE=both EVAL_NUM_BATCHES=-1 SEED=42 \
  SUCCESS_Q="0.02,0.05" SUCCESS_EE_POS="0.02,0.05" SUCCESS_EE_ROT="0.05,0.1" \
  WRITE_NPZ=false ACTION_TARGET=delta_q \
  EXP_NAME=eval_ablation_<YOUR_ABLATION_TAG>_both_fullsplit \
  DATA_DIR="/home/datasets/FrankaNav/Tests/droid/wds_frankanav_allparts" \
  CKPT="/home/results/wangyuhan/pwa_ckpts/<YOUR_ABLATION_VERSION>/model-last.pt" \
  bash eval_action.sh
```
- **意义**：逐个对 λ=0 / λ=0.2 的 ckpt 跑，量化 world regularization 对 **action-only success** 的真实影响：baseline vs w=0 回答“世界正则伤不伤部署路径”；vs w=0.2 回答“更强正则会不会更稳/压死”。
- **关注输出**：三张表对比 `ao/goal/q_success_at_0p02`、`action/delta_q_pred_l2_last`、Δ 差量，优先看 action-only（因为部署走这条路）。

### 6.4 输出目录约定
- 主目录：`eval_action_logs/<YYYYMMDD_HHMMSS>-<EXP_NAME>-split=<RELEASE_EVAL_SPLITS>-seed=<SEED>-mode=<MODE>/`
- 核心指标：`metrics_action.json`（flat key + `{/mean,/std,/std_err,/min,/max,/count}` 六个统计维度）
- 可选 per-sample：`trajectories_action.npz`（仅 `WRITE_NPZ=true`）
- shell 日志另外保存：`eval_action_logs/run_<EXP_NAME>_mode=<MODE>_<YYYYMMDD_HHMMSS>.log`

---

## 7. 训练后最小结果检查（判断 P1-A 训练有没有坏）

每次 smoke test 至少检查这些项：

- 是否正常保存了 `train_logs/<exp_name>/model-last.pt`
- 最后退出是否 `EXIT_CODE=0`，没有出现 `StopIteration`、`nan`、shape mismatch
- wandb（或 log）中是否同时出现：
  - `loss_action_weighted`
  - `loss_goal_weighted`
  - `loss_progress_weighted`
  - `loss_world_weighted`
  - `lr_action` / `lr_encoder` / `lr_world`
- `max_train_steps` 跑完后，`action loss / goal distance` 至少没有持续爆炸（允许抖动，但不应 monotonic 发散成 nan）

如果以上都过，就可以认为 P1-A 训练管线的逻辑 test 与稳定性 test 已经通过，下一步再跑更长步数和 eval。

---

## 8. 轨道验收标准

### 8.1 训练 Track 1（Smoke）通过标准

- 每条命令执行结束后 `EXIT_CODE=0`
- 正确生成 `train_logs/<exp_name>/model-last.pt`
- 不出现 `StopIteration` / `nan` / shape mismatch / CUDA OOM（若 OOM 则按前文提示降 `batch_size` 与 `num_workers`）
- log 中可看到分组学习率与四类 loss：
  - `lr_action / lr_encoder / lr_world`
  - `loss_action_weighted / loss_goal_weighted / loss_progress_weighted / loss_world_weighted`

### 8.2 训练 Track 2（Stable Baseline）通过标准

- 与 Track 1 结构一致，但步数足够长，便于比较 eval / wandb 指标
- `action loss / goal / progress / world loss` 不出现单调发散（允许抖动）
- 可作为 Track 3 所有 ablation 的共同参照

### 8.3 训练 Track 3（Ablation）通过标准

- 与 Track 2.1 baseline 保持 **相同的随机种子、步数、batch schedule、data/ckpt**，仅改变被消融变量（这里就是 `world_loss_weight`）
- 直接与 Track 2.1 baseline 在 wandb 面板上成对比较即可

### 8.4 Eval 轨道通过标准（Todo#16 独立脚本专用）

- **Smoke-1（world_action）通过标准**：`meta/world_ran_rate/mean ≈ 1.0`；`world/epe_mean/mean`、`world/confidence_mean/mean`、`action/*`、`goal/*` 全部 finite（world 侧先炸时要先修训练，再谈 action-only 断言）。
- **Smoke-2（action_only）通过标准**：
  1. 因果硬底线：`meta/world_ran_rate/mean < 1e-6`；`meta/world_skipped_confidence_rate/mean ≈ 1.0`
  2. 策略方向性：`goal/q_improvement/mean > 0`
  3. 数值稳定：`action/delta_q_pred_l2_last/mean` 不发散、不恒 0（恒 0 说明 action head 被冻结或梯度断了）
- **Smoke-3（both 成对）通过标准**：必须真实产出 `delta_ao_minus_world/goal/q_success_at_0p02/diff/mean` 与 `delta_ao_minus_world/goal/q_final_err/diff/mean` 两组 Δ 键；且 `|Δsuccess|` 与 `|Δfinal_err|` **显著小于指标本身波动**（看 `/std_err`，|mean|/std_err < 2 一般视为「action-only 等价于 world+action」，这是 P1-A 宣称成立的最低门槛）。
- **Baseline / Ablation（full split）通过标准**：除以上三条 smoke 标准外，额外要求同一次对比内 **所有 ckpt 的 seed、SUCCESS 阈值、EVAL_NUM_BATCHES=-1、MODE=both 完全一致**，避免阈值不一致导致 success 不可比。