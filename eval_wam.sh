cd /home/wangyuhan/PointWorld
export WANDB_MODE=disabled
export CUDA_VISIBLE_DEVICES=5

MODE=world_action EVAL_NUM_BATCHES=10 ACTION_TARGET=delta_q \
  EXP_NAME=eval_smoke1_world_action \
  DATA_DIR="/home/datasets/FrankaNav/Tests/droid/wds_frankanav_allparts" \
  CKPT="/home/results/wangyuhan/pwa_ckpts/version1/model-last.pt" \
  bash eval_action.sh