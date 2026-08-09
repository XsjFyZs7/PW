export WANDB_API_KEY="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"
export WANDB_MODE=online
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:512
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export STEP_SCALE_REG_WEIGHT=5.0

DOMAIN="droid"
DATA_DIR="/home/datasets/FrankaNav/Tests/droid/wds_frankanav_allparts"
NORM_STATS_DIR="stats/droid"
CKPT="/home/models/PointWorld/large-droid/model-best.pt"
EXP_NAME="p1a_ni50_dqcap0p173_bonoff_goalw0p5_velocity_reg_stepscale_w5_mts5000_sf500_ef1000_large_delta_q_8gpu_$(date +%Y%m%d_%H%M%S)"

echo "============================================================"
echo "[train.sh] 启动参数快照（正则真生效的话 STEP_SCALE_REG_WEIGHT 必须 = 5.0）"
echo "  EXP_NAME              = $EXP_NAME"
echo "  action_loss_weight    = 1.0"
echo "  goal_loss_weight      = 0.5 （final 精确落目标点，R_g/a≈5-10% 梯度占比）"
echo "  progress_loss_weight  = 1.0 （penalty-only，无 bonus，结构冲突已废弃）"
echo "  step_scale_reg_weight = $STEP_SCALE_REG_WEIGHT（CLI 同步传了 --step_scale_reg_weight=5.0）"
echo "============================================================"

torchrun --standalone --nproc_per_node=8 train.py \
  --domains="${DOMAIN}" \
  --data_dirs="${DATA_DIR}" \
  --norm_stats_path="${NORM_STATS_DIR}" \
  --model_path="${CKPT}" \
  --device=cuda \
  --distributed=true \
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
  --max_train_steps=5000 \
  --save_freq=500 \
  --eval_freq=1000 \
  --action_num_inference_steps=50 \
  --action_loss_weight=1.0 \
  --goal_loss_weight=0.5 \
  --progress_loss_weight=1.0 \
  --step_scale_reg_weight=5.0 \
  --batch_size=8 \
  --eval_batch_size=4 \
  --num_workers=8 \
  --grad_clip_max_norm=5.0 \
  --seed=42 \
  --deterministic_train=false \
  --disable_compile=false \
  --exp_name="${EXP_NAME}" \
  --log_dir="train_logs"