# cd /home/wangyuhan/PointWorld
# export WANDB_MODE=disabled
# export CUDA_VISIBLE_DEVICES=5

# # ------------------------------------------------------------
# # Eval Track 1 - Smoke-1: world+action 健康度（10 batches）
# # 严格对齐 docs/train_cmd.md 第 6.1.1 节
# # ------------------------------------------------------------
# MODE=world_action \
# EVAL_NUM_BATCHES=10 \
# ACTION_TARGET=delta_q \
# SEED=42 \
# NORM_STATS_DIR="stats/droid" \
# SUCCESS_Q="0.02,0.05" \
# SUCCESS_EE_POS="0.02,0.05" \
# SUCCESS_EE_ROT="0.05,0.1" \
# WRITE_NPZ=false \
# EXP_NAME=eval_smoke1_world_action \
# DATA_DIR="/home/datasets/FrankaNav/Tests/droid/wds_frankanav_allparts" \
# CKPT="/home/results/wangyuhan/pwa_ckpts/version1/model-last.pt" \
# bash eval_action.sh

# export WANDB_MODE=disabled; export CUDA_VISIBLE_DEVICES=5
# MODE=action_only EVAL_NUM_BATCHES=10 ACTION_TARGET=delta_q \
#   EXP_NAME=eval_smoke2_action_only \
#   DATA_DIR="/home/datasets/FrankaNav/Tests/droid/wds_frankanav_allparts" \
#   CKPT="/home/results/wangyuhan/pwa_ckpts/version1/model-last.pt" \
#   bash eval_action.sh

# export WANDB_MODE=disabled; export CUDA_VISIBLE_DEVICES=5
# MODE=both EVAL_NUM_BATCHES=50 WRITE_NPZ=false ACTION_TARGET=delta_q \
#   EXP_NAME=eval_smoke3_both_pair \
#   DATA_DIR="/home/datasets/FrankaNav/Tests/droid/wds_frankanav_allparts" \
#   CKPT="/home/results/wangyuhan/pwa_ckpts/version1/model-last.pt" \
#   bash eval_action.sh

xport WANDB_MODE=disabled; export CUDA_VISIBLE_DEVICES=5
MODE=both EVAL_NUM_BATCHES=-1 SEED=42 \
  SUCCESS_Q="0.02,0.05" SUCCESS_EE_POS="0.02,0.05" SUCCESS_EE_ROT="0.05,0.1" \
  WRITE_NPZ=true ACTION_TARGET=delta_q \
  EXP_NAME=eval_baseline_p1a_version1_both_fullsplit \
  DATA_DIR="/home/datasets/FrankaNav/Tests/droid/wds_frankanav_allparts" \
  CKPT="/home/results/wangyuhan/pwa_ckpts/version1/model-last.pt" \
  bash eval_action.sh