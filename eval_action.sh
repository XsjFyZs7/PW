#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# P1-A action-only / world+action paired eval wrapper.
# Offline by default (WANDB disabled, single GPU, deterministic paths).
# ------------------------------------------------------------

export WANDB_MODE=disabled
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-5}"

# --- default local paths (matches repo testing setup) ---
DOMAIN="${DOMAIN:-droid}"
DATA_DIR="${DATA_DIR:-/home/datasets/FrankaNav/Tests/droid_wds_ep_00152_back_side}"
NORM_STATS_DIR="${NORM_STATS_DIR:-stats/droid}"
CKPT="${CKPT:-/home/models/PointWorld/PointWorld_models/large-droid/model-best.pt}"
EXP_NAME="${EXP_NAME:-eval_action_default}"

# --- eval mode: world_action | action_only | both (default: both for P1-A diagnosis) ---
MODE="${MODE:-both}"
EVAL_NUM_BATCHES="${EVAL_NUM_BATCHES:-50}"
ACTION_TARGET="${ACTION_TARGET:-delta_q}"
ACTION_HORIZON="${ACTION_HORIZON:-10}"
ACTION_DIM="${ACTION_DIM:-7}"
SEED="${SEED:-42}"
WRITE_NPZ="${WRITE_NPZ:-false}"
PTV3_SIZE="${PTV3_SIZE:-large}"
PREDICTOR_DIM="${PREDICTOR_DIM:-256}"
FUSION_LAYERS="${FUSION_LAYERS:-3}"
FUSION_HEADS="${FUSION_HEADS:-8}"
FUSION_DROPOUT="${FUSION_DROPOUT:-0.1}"
SUCCESS_Q="${SUCCESS_Q:-0.02,0.05}"
SUCCESS_EE_POS="${SUCCESS_EE_POS:-0.02,0.05}"
SUCCESS_EE_ROT="${SUCCESS_EE_ROT:-0.05,0.1}"
TARGET_SPACE="${TARGET_SPACE:-auto}"
METRICS_PREFIX="${METRICS_PREFIX:-}"

LOG_DIR="${LOG_DIR:-eval_action_logs}"
mkdir -p "${LOG_DIR}"

RUN_LOG="${LOG_DIR}/run_${EXP_NAME}_mode=${MODE}_$(date +%Y%m%d_%H%M%S).log"

echo "[eval_action.sh] MODE=$MODE CKPT=$CKPT" | tee -a "$RUN_LOG"
echo "[eval_action.sh] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" | tee -a "$RUN_LOG"
echo "[eval_action.sh] Saving raw stdout/stderr to: $RUN_LOG" | tee -a "$RUN_LOG"

python3 -u eval_action.py \
  --domains="${DOMAIN}" \
  --data_dirs="${DATA_DIR}" \
  --norm_stats_path="${NORM_STATS_DIR}" \
  --model_path="${CKPT}" \
  --device=cuda \
  --ptv3_size="${PTV3_SIZE}" \
  --predictor_dim="${PREDICTOR_DIM}" \
  --enable_action_head=true \
  --goal_conditioned_action=true \
  --action_target="${ACTION_TARGET}" \
  --action_horizon="${ACTION_HORIZON}" \
  --action_dim="${ACTION_DIM}" \
  --train_scene_loss=true \
  --freeze_pointworld_backbone=false \
  --fusion_trunk_num_layers="${FUSION_LAYERS}" \
  --fusion_trunk_num_heads="${FUSION_HEADS}" \
  --fusion_trunk_dropout="${FUSION_DROPOUT}" \
  --eval_exp_name="" \
  --eval_action_only_mode="${MODE}" \
  --eval_action_num_batches="${EVAL_NUM_BATCHES}" \
  --eval_action_target_space="${TARGET_SPACE}" \
  --eval_action_success_q_thresh="${SUCCESS_Q}" \
  --eval_action_success_ee_pos_thresh="${SUCCESS_EE_POS}" \
  --eval_action_success_ee_rot_thresh="${SUCCESS_EE_ROT}" \
  --eval_action_write_npz="${WRITE_NPZ}" \
  --eval_action_metrics_prefix="${METRICS_PREFIX}" \
  --eval_skip_viz=true \
  --allow_missing_confidence_mask=true \
  --num_workers=4 \
  --seed="${SEED}" \
  --deterministic_train=false \
  --log_dir=train_logs \
  --exp_name="${EXP_NAME}" 2>&1 | tee -a "$RUN_LOG"