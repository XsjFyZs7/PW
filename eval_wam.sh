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

cd /home/wangyuhan/PointWorld
export WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=5

# ----------------------------------------------------------------------------
# PointWorld P1-A 下游微调 · Smoke-2 两个对比测试（纯数据统计脚本，零自动判定）
#
#   · 对照组 A：GT Oracle（OVERRIDE_Q_ACTION_WITH_GT=1）
#       目的：自洽性基线 —— 用 data_dict["joint_positions"] 按训练期公式推 GT delta_q，
#             直接替换模型输出喂给评估管线，打印 rollout 指标作为人工分析的黄金基线。
#
#   · 实验组 B：真实模型策略（OVERRIDE_Q_ACTION_WITH_GT=0）
#       目的：打印当前 ckpt 下的 action fidelity / goal / success 指标。
#
# ⚠️ 本脚本只跑评估、读 JSON、打印关键指标值。
#    绝对不做 PASS/FAIL 判定，绝对不给『怎么调参』的建议。
#    任何结论都由维护者人工对照 questions.md 的 Phase Checklist 分析。
# ----------------------------------------------------------------------------

# ========== 每次跑之前改成新实验的 ckpt 路径 ==========
CKPT="${CKPT:-/home/wangyuhan/PointWorld/train_logs/p1a_ni50_dqcap_bonw0p1_progw0p3_velocity_reg_stepscale_w5_sf100_large_delta_q_goal_w0p1_8gpu_20260809_161451/model-last.pt}"
DATA_DIR="${DATA_DIR:-/home/datasets/FrankaNav/Tests/droid/wds_frankanav_allparts}"
NORM_STATS_DIR="${NORM_STATS_DIR:-stats/droid}"
SUCCESS_Q="0.02,0.05"
SUCCESS_EE_POS="0.02,0.05"
SUCCESS_EE_ROT="0.05,0.1"
SEED=42
MODE=action_only
EVAL_NUM_BATCHES=-1
ACTION_TARGET=delta_q
WRITE_NPZ=false

echo "============================================================"
echo "[eval_wam.sh] 前置环境 / CKPT 检查"
echo "  CKPT             = $CKPT"
echo "  MODE             = $MODE"
echo "  EVAL_NUM_BATCHES = $EVAL_NUM_BATCHES"
echo "============================================================"
if [ ! -f "$CKPT" ]; then
    echo "[eval_wam.sh] FATAL: CKPT 不存在: $CKPT"
    exit 1
fi

# ----------------------------------------------------------------------------
# JSON reader helper: 避免外部依赖 jq（容器默认未装，之前触发 command not found）
#   用法: VAL=$(read_json <path/to.json> "full_eval_action/<rest/of/key>")
#   未命中 -> 输出字面量 "MISSING"
# ----------------------------------------------------------------------------
read_json() {
    local _file="$1"
    local _key="$2"
    python3 - "$_file" "$_key" <<'PY'
import json, sys
_path, _k = sys.argv[1], sys.argv[2]
try:
    with open(_path, "r") as f:
        d = json.load(f)
except Exception as e:
    print(f"READ_ERROR:{type(e).__name__}:{e}")
    sys.exit(0)
v = d.get(_k, "MISSING")
if v is None:
    print("MISSING")
else:
    print(repr(v) if isinstance(v, str) and v == "" else v)
PY
}

# 找最新一份输出目录（按 mtime，避免匹配到历史 action_only 旧结果）
find_latest_log_dir() {
    ls -1dt eval_action_logs/*-mode="$1" 2>/dev/null | head -n 1
}

print_key_metrics() {
    # 打印对照组 / 实验组的 6 条核心判据
    local TAG="$1"
    local METRICS="$2"
    echo ""
    echo "── $TAG 核心指标（对照 questions.md Phase 2-B2 验收标准） ──"
    for KEY in \
        "action/delta_q_pred_l2_last/mean" \
        "goal/q_start_err/mean" \
        "goal/q_final_err/mean" \
        "goal/q_improvement/mean" \
        "goal/q_success_at_0p02/mean" \
        "goal/q_success_at_0p05/mean" \
        "_debug/step_scale_l2sq_mean/mean"
    do
        VAL=$(read_json "$METRICS" "full_eval_action/$KEY")
        printf "  %-46s = %s\n" "$KEY" "$VAL"
    done
}

# ============================================================
# 对照组 A · GT Oracle（黄金基线，先跑）
# ============================================================
echo ""
echo "============================================================"
echo "[A] 对照组：GT Oracle（OVERRIDE_Q_ACTION_WITH_GT=1，基线）"
echo "============================================================"
export OVERRIDE_Q_ACTION_WITH_GT=1
unset DEBUG_NORM_STATS DEBUG_GOAL_TOKEN
exp_name="smoke2_controlA_gt_oracle"
MODE="$MODE" EVAL_NUM_BATCHES="$EVAL_NUM_BATCHES" SEED="$SEED" ACTION_TARGET="$ACTION_TARGET" \
  EXP_NAME="$exp_name" \
  DATA_DIR="$DATA_DIR" \
  CKPT="$CKPT" \
  NORM_STATS_DIR="$NORM_STATS_DIR" \
  SUCCESS_Q="$SUCCESS_Q" SUCCESS_EE_POS="$SUCCESS_EE_POS" SUCCESS_EE_ROT="$SUCCESS_EE_ROT" \
  WRITE_NPZ="$WRITE_NPZ" \
  bash eval_action.sh 2>&1 | tee /tmp/${exp_name}.log
RC_A=$?
echo "[A] eval_action.sh exit code = $RC_A"
LOG_A=$(find_latest_log_dir action_only)
METRICS_A="$LOG_A/metrics_action.json"
echo "[A] 最新输出目录: $LOG_A"
echo "[A] metrics JSON: $METRICS_A"
if [ ! -f "$METRICS_A" ]; then
    echo "[A] FATAL: metrics JSON 未写出！检查上面 eval_action.sh 输出的 Traceback。"
    exit 2
fi
# (a-1) GT hook 自证值（只打印，不做 PASS/FAIL 判定）
echo ""
echo "── [A] GT oracle hook 自证（OVERRIDE_Q_ACTION_WITH_GT 是否真替换了 pred_q） ──"
HOOK_VAL=$(read_json "$METRICS_A" "full_eval_action/_debug/override_q_action_with_gt/mean")
echo "  _debug/override_q_action_with_gt/mean = $HOOK_VAL"
# (a-2) 对照组 A 的 6 条核心指标（只打印，不做任何 PASS/FAIL 判定）
print_key_metrics "[A] GT Oracle（基线）" "$METRICS_A"

# ============================================================
# 实验组 B · 真实模型策略（当前 ckpt）
# ============================================================
echo ""
echo "============================================================"
echo "[B] 实验组：真实模型策略（OVERRIDE_Q_ACTION_WITH_GT=0，DEBUG hooks 全开便于人工分析）"
echo "============================================================"
unset OVERRIDE_Q_ACTION_WITH_GT
export DEBUG_NORM_STATS=1
export DEBUG_GOAL_TOKEN=1
exp_name="smoke2_experimentB_real_model"
MODE="$MODE" EVAL_NUM_BATCHES="$EVAL_NUM_BATCHES" SEED="$SEED" ACTION_TARGET="$ACTION_TARGET" \
  EXP_NAME="$exp_name" \
  DATA_DIR="$DATA_DIR" \
  CKPT="$CKPT" \
  NORM_STATS_DIR="$NORM_STATS_DIR" \
  SUCCESS_Q="$SUCCESS_Q" SUCCESS_EE_POS="$SUCCESS_EE_POS" SUCCESS_EE_ROT="$SUCCESS_EE_ROT" \
  WRITE_NPZ="$WRITE_NPZ" \
  bash eval_action.sh 2>&1 | tee /tmp/${exp_name}.log
RC_B=$?
echo "[B] eval_action.sh exit code = $RC_B"
LOG_B=$(find_latest_log_dir action_only)
METRICS_B="$LOG_B/metrics_action.json"
echo "[B] 最新输出目录: $LOG_B"
echo "[B] metrics JSON: $METRICS_B"
if [ ! -f "$METRICS_B" ]; then
    echo "[B] FATAL: metrics JSON 未写出！检查上面 eval_action.sh 输出的 Traceback。"
    exit 4
fi
# 实验组 B 的 7 条核心指标（只打印，不做任何 PASS/FAIL 判定 / 调参建议）
print_key_metrics "[B] 真实模型（当前 ckpt）" "$METRICS_B"

# ============================================================
# 末尾对照表：Control A vs Experiment B
# ============================================================
echo ""
echo "============================================================"
echo " 对照 A（GT Oracle） vs  B（真实模型 正则后）"
echo "============================================================"
printf "  %-42s  %-18s  %-18s\n" "指标" "Control A (GT)" "Experiment B"
echo "  $(python3 -c 'print("-"*42 + "  " + "-"*18 + "  " + "-"*18)')"
for KEY in "action/delta_q_pred_l2_last/mean" "goal/q_start_err/mean" "goal/q_final_err/mean" "goal/q_improvement/mean" "goal/q_success_at_0p05/mean"; do
    VA=$(read_json "$METRICS_A" "full_eval_action/$KEY")
    VB=$(read_json "$METRICS_B" "full_eval_action/$KEY")
    printf "  %-42s  %-18s  %-18s\n" "$KEY" "$VA" "$VB"
done
echo ""
echo "Done. Control A exit=$RC_A   Experiment B exit=$RC_B"
exit $(( RC_A + RC_B ))

# cd /home/wangyuhan/PointWorld
# export WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=5

# # ── 实验组：OVERRIDE_Q_ACTION_WITH_GT=1（GT oracle 替换模型预测 pred_q） ──
# # 目的（questions.md §1 二分实验）：
# #   用 data_dict["joint_positions"] 按训练期公式 next-prev 推导出 GT delta_q，
# #   直接替换模型输出喂给评估管线。若 GT oracle 下 q_improvement 仍全负 → 评估
# #   管线 q_goal 定义问题；若转正 → 训练期权重学反了 / norm_stats 饱和。
# #
# # 关键：OVERRIDE_Q_ACTION_WITH_GT=1 必须显式 export，eval_action.py 里的
# # debug hook 读的是 os.environ（不是前置赋值的局部环境变量，因为 python3 是
# # 子进程，前置赋值会被继承，但显式 export 更稳健，日志也能打印到）。
# export OVERRIDE_Q_ACTION_WITH_GT=1
# export DEBUG_NORM_STATS=1
# export DEBUG_GOAL_TOKEN=1
# echo "[eval_wam.sh] OVERRIDE_Q_ACTION_WITH_GT=$OVERRIDE_Q_ACTION_WITH_GT"
# echo "[eval_wam.sh] MODE=action_only  EVAL_NUM_BATCHES=-1  SEED=42  ACTION_TARGET=delta_q"
# echo "[eval_wam.sh] CKPT=/home/results/wangyuhan/pwa_ckpts/version1/model-last.pt"

# MODE=action_only EVAL_NUM_BATCHES=-1 SEED=42 ACTION_TARGET=delta_q \
#   EXP_NAME=smoke2_debug_gt_oracle \
#   DATA_DIR="/home/datasets/FrankaNav/Tests/droid/wds_frankanav_allparts" \
#   CKPT="/home/results/wangyuhan/pwa_ckpts/version1/model-last.pt" \
#   NORM_STATS_DIR="stats/droid" \
#   SUCCESS_Q="0.02,0.05" SUCCESS_EE_POS="0.02,0.05" SUCCESS_EE_ROT="0.05,0.1" \
#   WRITE_NPZ=false \
#   bash eval_action.sh 2>&1 | tee /tmp/smoke2_gt_oracle.log

# RC=$?
# echo ""
# echo "[eval_wam.sh] eval_action.sh exit code = $RC"

# # ── 跑完验证：(a) hook 自证键 = 1.0  (b) q_improvement 符号 ──
# # eval_action_logs 目录名格式：<时间戳>-eval_action-split=<split>-seed=<seed>-mode=<mode>
# # 注意：目录名里**没有** EXP_NAME=xxx 子串（EXP_NAME 是 eval_action.sh 内部
# # RUN_LOG 前缀，不参与输出目录命名），所以用 "-mode=action_only" 匹配 + 按 mtime
# # 取最新一份，避免匹配到历史跑的 action_only 结果。
# LOG_DIR="$(ls -1dt eval_action_logs/*-mode=action_only 2>/dev/null | head -n1)"
# if [ -z "$LOG_DIR" ]; then
#     echo "[eval_wam.sh] ERROR: 未找到任何 action_only 输出目录 eval_action_logs/*-mode=action_only"
#     exit 1
# fi
# METRICS="$LOG_DIR/metrics_action.json"
# echo "[eval_wam.sh] 读取最新 action_only 输出：$METRICS"
# echo ""

# # ----------------------------------------------------------------------------
# # JSON reader helper: 避免外部依赖 jq（容器默认未安装，刚才触发 command not
# # found -> 空值 -> awk 误判）。所有 PointWorld 评估容器 100% 带 python3（能跑
# # torch 就必有 python3），一行 json.load 完成等价读取。
# #   用法: VAL=$(read_json <path/to.json> "full_eval_action/<rest/of/key>")
# #   未命中 -> 输出字面量 "MISSING"
# # ----------------------------------------------------------------------------
# read_json() {
#     local _file="$1"
#     local _key="$2"
#     python3 - "$_file" "$_key" <<'PY'
# import json, sys
# _path, _k = sys.argv[1], sys.argv[2]
# try:
#     with open(_path, "r") as f:
#         d = json.load(f)
# except Exception as e:
#     print(f"READ_ERROR:{type(e).__name__}:{e}")
#     sys.exit(0)
# # support dotted keys exactly like the old jq calls (no list subscripts needed
# # for current PointWorld metrics files; keys are flat dotted strings).
# v = d.get(_k, "MISSING")
# if v is None:
#     print("MISSING")
# else:
#     print(repr(v) if isinstance(v, str) and v == "" else v)
# PY
# }

# # (a) hook 自证：确认 GT oracle 真替换了 pred_q，而不是静默跳过
# echo "── Hook 自证键（必须 = 1.0，否则 debug hook 没触发） ──"
# HOOK_VAL=$(read_json "$METRICS" "full_eval_action/_debug/override_q_action_with_gt/mean")
# echo "  _debug/override_q_action_with_gt/mean = $HOOK_VAL"
# case "$HOOK_VAL" in
#     1|1.0|1.00|1.000000)
#         : # ok
#         ;;
#     READ_ERROR:*)
#         echo "  [ERROR] metrics JSON 读取失败：$HOOK_VAL"
#         echo "         检查文件是否完整写出、是否合法 JSON。"
#         ;;
#     *)
#         echo "  [WARNING] hook 未生效或值异常！请检查："
#         echo "    (1) eval_action.py 是否合入 OVERRIDE_Q_ACTION_WITH_GT 的 debug hook diff；"
#         echo "    (2) OVERRIDE_Q_ACTION_WITH_GT=1 是否真的 export 到了 eval_action.sh 子进程（看日志开头 echo）。"
#         ;;
# esac
# echo ""

# # (b) 二分实验核心判据
# echo "── 二分实验核心指标（对照 questions.md §1 的 GT hook 判断表） ──"
# Q_IMPROVE="MISSING"
# for KEY in \
#     "goal/q_start_err/mean" \
#     "goal/q_final_err/mean" \
#     "goal/q_improvement/mean" \
#     "goal/q_success_at_0p02/mean" \
#     "goal/q_success_at_0p05/mean"
# do
#     VAL=$(read_json "$METRICS" "full_eval_action/$KEY")
#     printf "  %-42s = %s\n" "$KEY" "$VAL"
#     if [ "$KEY" = "goal/q_improvement/mean" ]; then
#         Q_IMPROVE="$VAL"
#     fi
# done
# echo ""

# echo "── 结论判定 ──"
# case "$Q_IMPROVE" in
#     MISSING|""|READ_ERROR:*)
#     echo "  q_improvement 指标不可读（值='$Q_IMPROVE'），无法判定。"
#     echo "  请直接查看上述 metrics 原始输出。"
#     exit 2
#     ;;
# esac
# # 用 awk 做浮点比较（bash 原生不支持浮点）。先做数值合法性校验，避免空串被当 0。
# if ! echo "$Q_IMPROVE" | awk '{exit !($1+0==$1)}' 2>/dev/null; then
#     echo "  q_improvement = '$Q_IMPROVE'（非合法数值，可能读 JSON 失败）"
#     exit 3
# fi
# if awk -v v="$Q_IMPROVE" 'BEGIN{exit !(v <= -1.0)}'; then
#     echo "  q_improvement = $Q_IMPROVE rad（≤ -1.0，仍然全负）"
#     echo "  → ✅ 根因 = 评估管线 Bug（q_goal 定义落在回摆/过冲帧），按 questions.md Phase 2-A 推进"
# elif awk -v v="$Q_IMPROVE" 'BEGIN{exit !(v >= -0.1)}'; then
#     echo "  q_improvement = $Q_IMPROVE rad（接近 0 或已转正）"
#     echo "  → ✅ 根因 = 训练期 / 权重 Bug（评估管线是对的，权重学反了），按 questions.md Phase 2-B 推进"
# else
#     echo "  q_improvement = $Q_IMPROVE rad（灰色区间：-1.0 < v < -0.1）"
#     echo "  → 建议先重跑 EVAL_NUM_BATCHES=-1 的完整 split 再判定，或直接按 Phase 2-A 做 q_goal 回摆诊断"
# fi
# exit $RC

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

# export WANDB_MODE=disabled; export CUDA_VISIBLE_DEVICES=5
# MODE=both EVAL_NUM_BATCHES=-1 SEED=42 \
#   SUCCESS_Q="0.02,0.05" SUCCESS_EE_POS="0.02,0.05" SUCCESS_EE_ROT="0.05,0.1" \
#   WRITE_NPZ=true ACTION_TARGET=delta_q \
#   EXP_NAME=eval_baseline_p1a_version1_both_fullsplit \
#   DATA_DIR="/home/datasets/FrankaNav/Tests/droid/wds_frankanav_allparts" \
#   CKPT="/home/results/wangyuhan/pwa_ckpts/version1/model-last.pt" \
#   bash eval_action.sh