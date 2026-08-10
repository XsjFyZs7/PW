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

# ========== 所有 eval 结果统一永久存到 /home/wangyuhan/PointWorld/results 下（替代 /tmp，避免重启丢失） ==========
RESULTS_DIR="/home/wangyuhan/PointWorld/results"
mkdir -p "$RESULTS_DIR"
RUN_ID="eval_$(date +%Y%m%d_%H%M%S)"
RESULTS_RUN_DIR="${RESULTS_DIR}/${RUN_ID}"
mkdir -p "$RESULTS_RUN_DIR"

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
# 两种模式：
#   模式 1（单 ckpt 兼容旧行为）：手动传 CKPT=/absolute/path/to/single/model.pt  → 只跑这 1 个。
#   模式 2（批量锚点遍历，默认开启）：不传 CKPT 或传目录含多 ckpt → 自动遍历 CKPT_DIR 下所有 model-*.pt
CKPT_INPUT="${CKPT:-}"
CKPT_DEFAULT_DIR="/home/results/wangyuhan/pwa_ckpts/stage_1"
if [ -n "$CKPT_INPUT" ] && [ -f "$CKPT_INPUT" ]; then
    # 单 ckpt 模式
    MODE_BATCH=false
    SINGLE_CKPT="$CKPT_INPUT"
    CKPT_DIR="$(dirname "$SINGLE_CKPT")"
    ALL_CKPTS=("$SINGLE_CKPT")
elif [ -n "$CKPT_INPUT" ] && [ -d "$CKPT_INPUT" ]; then
    # 用户传了目录：遍历该目录下所有 model-*.pt
    MODE_BATCH=true
    CKPT_DIR="$CKPT_INPUT"
    mapfile -t ALL_CKPTS < <(ls -1 "$CKPT_DIR"/model-*.pt 2>/dev/null | sort -V)
else
    # 默认：遍历 stage_1 所有 model-*.pt（11 锚点：500/1000/.../5000/last）
    MODE_BATCH=true
    CKPT_DIR="$CKPT_DEFAULT_DIR"
    mapfile -t ALL_CKPTS < <(ls -1 "$CKPT_DIR"/model-*.pt 2>/dev/null | sort -V)
fi
# 兜底：如果 glob 没匹配到任何 pt，报错
if [ ${#ALL_CKPTS[@]} -eq 0 ]; then
    echo "[eval_wam.sh] FATAL: 在 CKPT_DIR=$CKPT_DIR 下没找到任何 model-*.pt 文件。退出。"
    exit 1
fi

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
# 批量模式下缓存对照组 A（GT oracle），所有锚点复用同一份 metrics（同一 eval set + GT，无需重复跑 11 次）
METRICS_A_CACHED=""
# 批量模式汇总 CSV 输出路径（改存 results 下永久留存，避免 /tmp 重启丢失）
SUMMARY_CSV="${RESULTS_DIR}/eval_stage1_all_anchors_$(date +%Y%m%d_%H%M%S).csv"

echo "============================================================"
echo "[eval_wam.sh] 前置环境 / CKPT 检查"
echo "  MODE_BATCH       = $MODE_BATCH（true=遍历锚点, false=单 ckpt 兼容旧行为）"
echo "  CKPT_DIR         = $CKPT_DIR"
echo "  匹配到的 ckpt 数量 = ${#ALL_CKPTS[@]}"
for i in "${!ALL_CKPTS[@]}"; do
    echo "    [$i] $(basename "${ALL_CKPTS[$i]}")"
done
echo "  MODE             = $MODE"
echo "  EVAL_NUM_BATCHES = $EVAL_NUM_BATCHES"
echo "  RESULTS_DIR      = $RESULTS_DIR"
echo "  本次运行目录      = $RESULTS_RUN_DIR（所有 tee 日志 + CSV 永久存这里，不在 /tmp）"
echo "  SUMMARY_CSV      = $SUMMARY_CSV"
echo "============================================================"
# 所有 pt 必须存在（兜底防止 glob 漏了）
for P in "${ALL_CKPTS[@]}"; do
    if [ ! -f "$P" ]; then
        echo "[eval_wam.sh] FATAL: ckpt 文件不存在: $P"
        exit 1
    fi
done
# 写 CSV 表头（8 条核心指标 + 锚点名，新增 2 列 SR_POS）
{
    printf "anchor,ckpt_path,delta_q_pred_l2_last,q_start_err,q_final_err,q_improvement,success_q_0p02,success_q_0p05,sr_pos_0p02,sr_pos_0p05\n"
} > "$SUMMARY_CSV"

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
    # 打印对照组 / 实验组的 8 条核心判据
    #   新增 2 条 SR_POS（纯 EE 末端位置，不引入 joint 角度）：
    #     sr_pos_0p02 = gripper XYZ 距目标 ≤ 2cm
    #     sr_pos_0p05 = gripper XYZ 距目标 ≤ 5cm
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
        "goal/ee_success_pos_0p02/mean" \
        "goal/ee_success_pos_0p05/mean" \
        "_debug/step_scale_l2sq_mean/mean"
    do
        VAL=$(read_json "$METRICS" "full_eval_action/$KEY")
        printf "  %-46s = %s\n" "$KEY" "$VAL"
    done
}

# 批量跑锚点 helper：对 1 个 CKPT 跑实验组 B（真实模型策略），读 metrics JSON，写 1 行到 SUMMARY_CSV
eval_single_ckpt_append_csv() {
    local CUR_CKPT="$1"
    local ANCHOR_NAME
    ANCHOR_NAME=$(basename "$CUR_CKPT" .pt)
    local EXP_SUFFIX="$(echo "$ANCHOR_NAME" | tr -c 'A-Za-z0-9_' '_')"
    echo ""
    echo "============================================================"
    echo "[B] 实验组 anchor=$ANCHOR_NAME（OVERRIDE_Q_ACTION_WITH_GT=0，DEBUG hooks 全开）"
    echo "    CKPT = $CUR_CKPT"
    echo "============================================================"
    unset OVERRIDE_Q_ACTION_WITH_GT
    export DEBUG_NORM_STATS=1
    export DEBUG_GOAL_TOKEN=1
    local exp_name="smoke2_B_${EXP_SUFFIX}"
    # ⚠️ 每个 B 组 tee 日志从 /tmp 改到 RESULTS_RUN_DIR 永久保存（避免重启 /tmp 清掉）
    local LOG_TEE="${RESULTS_RUN_DIR}/smoke2_B_${ANCHOR_NAME}.log"
    MODE="$MODE" EVAL_NUM_BATCHES="$EVAL_NUM_BATCHES" SEED="$SEED" ACTION_TARGET="$ACTION_TARGET" \
      EXP_NAME="$exp_name" \
      DATA_DIR="$DATA_DIR" \
      CKPT="$CUR_CKPT" \
      NORM_STATS_DIR="$NORM_STATS_DIR" \
      SUCCESS_Q="$SUCCESS_Q" SUCCESS_EE_POS="$SUCCESS_EE_POS" SUCCESS_EE_ROT="$SUCCESS_EE_ROT" \
      WRITE_NPZ="$WRITE_NPZ" \
      bash eval_action.sh 2>&1 | tee "$LOG_TEE"
    local RC_B=$?
    echo "[B][$ANCHOR_NAME] eval_action.sh exit code = $RC_B"
    local LOG_B METRICS_B
    LOG_B=$(find_latest_log_dir action_only)
    METRICS_B="$LOG_B/metrics_action.json"
    echo "[B][$ANCHOR_NAME] 最新输出目录: $LOG_B"
    echo "[B][$ANCHOR_NAME] metrics JSON: $METRICS_B"
    # 兜底：metrics 没写出来就记 10 列 N/A（和 CSV 表头 10 列严格对齐），继续下一个锚点不崩
    if [ ! -f "$METRICS_B" ]; then
        echo "[B][$ANCHOR_NAME] ⚠️ metrics JSON 未写出，记 10 列 N/A 写 CSV，继续下一个。"
        {
            printf "%s,\"%s\",N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A\n" "$ANCHOR_NAME" "$CUR_CKPT"
        } >> "$SUMMARY_CSV"
        return 1
    fi
    # 单 ckpt 模式时：把对照组 A 也打印、A/B 对照表也打印（旧行为兼容）
    if [ "$MODE_BATCH" = false ]; then
        print_key_metrics "[B] 真实模型（当前 ckpt）" "$METRICS_B"
        echo ""
        echo "============================================================"
        echo " 对照 A（GT Oracle） vs  B（真实模型 正则后）"
        echo "============================================================"
        printf "  %-42s  %-18s  %-18s\n" "指标" "Control A (GT)" "Experiment B"
        echo "  $(python3 -c 'print("-"*42 + "  " + "-"*18 + "  " + "-"*18)')"
        for KEY in "action/delta_q_pred_l2_last/mean" "goal/q_start_err/mean" "goal/q_final_err/mean" "goal/q_improvement/mean" "goal/q_success_at_0p05/mean"; do
            local VA VB
            VA=$(read_json "$METRICS_A" "full_eval_action/$KEY")
            VB=$(read_json "$METRICS_B" "full_eval_action/$KEY")
            printf "  %-42s  %-18s  %-18s\n" "$KEY" "$VA" "$VB"
        done
    else
        # 批量模式：只打印 8 条核心指标简表，不打印完整 A/B 对照（省滚动输出）
        print_key_metrics "[B] 真实模型 anchor=$ANCHOR_NAME" "$METRICS_B"
    fi
    # 读 8 条指标写 CSV（注意路径里可能有逗号，用 CSV 引号）
    local V_DQ V_START V_FINAL V_IMPROVE V_SUC_Q02 V_SUC_Q05 V_SR_POS02 V_SR_POS05
    V_DQ=$(read_json "$METRICS_B" "full_eval_action/action/delta_q_pred_l2_last/mean")
    V_START=$(read_json "$METRICS_B" "full_eval_action/goal/q_start_err/mean")
    V_FINAL=$(read_json "$METRICS_B" "full_eval_action/goal/q_final_err/mean")
    V_IMPROVE=$(read_json "$METRICS_B" "full_eval_action/goal/q_improvement/mean")
    V_SUC_Q02=$(read_json "$METRICS_B" "full_eval_action/goal/q_success_at_0p02/mean")
    V_SUC_Q05=$(read_json "$METRICS_B" "full_eval_action/goal/q_success_at_0p05/mean")
    # ↓ 新增 2 条纯 EE 位置 SR（不引入 joint 角度，只看 gripper XYZ 是否到达目标点）
    V_SR_POS02=$(read_json "$METRICS_B" "full_eval_action/goal/ee_success_pos_0p02/mean")
    V_SR_POS05=$(read_json "$METRICS_B" "full_eval_action/goal/ee_success_pos_0p05/mean")
    {
        printf "%s,\"%s\",%s,%s,%s,%s,%s,%s,%s,%s\n" \
            "$ANCHOR_NAME" "$CUR_CKPT" \
            "$V_DQ" "$V_START" "$V_FINAL" "$V_IMPROVE" "$V_SUC_Q02" "$V_SUC_Q05" "$V_SR_POS02" "$V_SR_POS05"
    } >> "$SUMMARY_CSV"
    return $RC_B
}

# ========== Step 1：所有锚点共用 1 份对照组 A（GT oracle），只跑 1 次缓存复用 ==========
# 批量模式下 GT 基线只跑 1 次（eval set + SEED 固定，所有锚点 GT 指标完全一致，省 10 次 ~6 分钟 = 省 1 小时）
GT_REF_CKPT="${ALL_CKPTS[0]}"
echo ""
echo "============================================================"
echo "[A] 对照组：GT Oracle（OVERRIDE_Q_ACTION_WITH_GT=1，基线，所有锚点复用）"
echo "    参考 CKPT（只是模型骨架加载载体，GT hook 替换了 pred_q 所以用哪个都一样）: $GT_REF_CKPT"
echo "============================================================"
export OVERRIDE_Q_ACTION_WITH_GT=1
unset DEBUG_NORM_STATS DEBUG_GOAL_TOKEN
exp_name="smoke2_controlA_gt_oracle"
# ⚠️ 对照组 A tee 日志从 /tmp 改到 RESULTS_RUN_DIR 永久保存
LOG_TEE_A="${RESULTS_RUN_DIR}/smoke2_controlA_gt_oracle.log"
MODE="$MODE" EVAL_NUM_BATCHES="$EVAL_NUM_BATCHES" SEED="$SEED" ACTION_TARGET="$ACTION_TARGET" \
  EXP_NAME="$exp_name" \
  DATA_DIR="$DATA_DIR" \
  CKPT="$GT_REF_CKPT" \
  NORM_STATS_DIR="$NORM_STATS_DIR" \
  SUCCESS_Q="$SUCCESS_Q" SUCCESS_EE_POS="$SUCCESS_EE_POS" SUCCESS_EE_ROT="$SUCCESS_EE_ROT" \
  WRITE_NPZ="$WRITE_NPZ" \
  bash eval_action.sh 2>&1 | tee "$LOG_TEE_A"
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
METRICS_A_CACHED="$METRICS_A"
# (a-1) GT hook 自证值（只打印，不做 PASS/FAIL 判定）
echo ""
echo "── [A] GT oracle hook 自证（OVERRIDE_Q_ACTION_WITH_GT 是否真替换了 pred_q） ──"
HOOK_VAL=$(read_json "$METRICS_A" "full_eval_action/_debug/override_q_action_with_gt/mean")
echo "  _debug/override_q_action_with_gt/mean = $HOOK_VAL"
# (a-2) 对照组 A 的 6 条核心指标（只打印，不做任何 PASS/FAIL 判定）
print_key_metrics "[A] GT Oracle（基线）" "$METRICS_A"

# ========== Step 2：遍历所有 ckpt 跑实验组 B（真实模型策略） ==========
RC_ALL=0
TOTAL=${#ALL_CKPTS[@]}
for IDX in "${!ALL_CKPTS[@]}"; do
    CUR="${ALL_CKPTS[$IDX]}"
    echo ""
    echo "══════════════════════════════════════════════════════"
    echo " 批量进度 [$(($IDX+1)) / $TOTAL]：$(basename "$CUR")"
    echo "══════════════════════════════════════════════════════"
    eval_single_ckpt_append_csv "$CUR" || RC_ALL=$(($RC_ALL + 1))
done

# ========== Step 3：打印批量汇总表 + 自动选 BEST_CKPT ==========
echo ""
echo "============================================================"
echo " 批量评估汇总：按 goal/q_improvement 降序（越大越好，>0 代表转正）"
echo "  CSV 源文件 = $SUMMARY_CSV"
echo "============================================================"
python3 - "$SUMMARY_CSV" <<'PY'
import csv, sys, math
path = sys.argv[1]
with open(path, "r") as f:
    rows = list(csv.DictReader(f))

# q_improvement 可能是 "N/A" 或字符串，转 float，排序时 N/A 放最后
def _qimp(r):
    s = r.get("q_improvement", "N/A")
    try:
        return float(s)
    except Exception:
        return -1e30

def _isfloat(s):
    try:
        float(s); return True
    except Exception:
        return False

rows_sorted = sorted(rows, key=_qimp, reverse=True)

# 打印完整表（新增 2 列 SR_POS 纯位置到达率，单独高亮）
HDR = ["排名", "anchor", "delta_q_last", "q_final_err", "q_improvement", "final/start", "sr_q@05", "sr_pos@2cm", "sr_pos@5cm", "转正?"]
FMT = "  {:>3}  {:<22s}  {:>12s}  {:>12s}  {:>14s}  {:>12s}  {:>8s}  {:>10s}  {:>10s}  {:>4s}"
print("")
print("  "+"-"*155)
print(FMT.format(*HDR))
print("  "+"-"*155)

for rank, r in enumerate(rows_sorted, start=1):
    anchor     = r.get("anchor", "")
    v_dq       = r.get("delta_q_pred_l2_last", "N/A")
    v_start    = r.get("q_start_err", "N/A")
    v_final    = r.get("q_final_err", "N/A")
    v_imp      = r.get("q_improvement", "N/A")
    v_sq05     = r.get("success_q_0p05", "N/A")
    # ↓ 新增 2 条纯 EE 位置 SR
    v_sr02     = r.get("sr_pos_0p02", "MISSING")
    v_sr05     = r.get("sr_pos_0p05", "MISSING")
    ratio      = "N/A"
    if _isfloat(v_final) and _isfloat(v_start) and float(v_start) > 1e-12:
        ratio = f"{float(v_final)/float(v_start):.4f}"
    turn_ok    = "✅YES" if _isfloat(v_imp) and float(v_imp) > 0.0 else "  NO"
    s_dq  = f"{float(v_dq):.5f}"    if _isfloat(v_dq)    else v_dq
    s_fin = f"{float(v_final):.5f}" if _isfloat(v_final) else v_final
    s_imp = f"{float(v_imp):+.6f}"  if _isfloat(v_imp)   else v_imp
    s_sq05= f"{float(v_sq05)*100:.1f}%"  if _isfloat(v_sq05) else v_sq05
    # EE 位置 SR：值>0 打 ⭐（joint SR 长期全 0，位置 SR 最可能先出现正样本）
    if _isfloat(v_sr02):
        _s = float(v_sr02)*100
        s_sr02 = f"⭐{_s:.1f}%" if _s > 0.0 else f"{_s:.1f}%"
    else:
        s_sr02 = v_sr02
    if _isfloat(v_sr05):
        _s = float(v_sr05)*100
        s_sr05 = f"⭐{_s:.1f}%" if _s > 0.0 else f"{_s:.1f}%"
    else:
        s_sr05 = v_sr05
    print(FMT.format(
        str(rank),
        anchor[:22],
        s_dq,
        s_fin,
        s_imp,
        ratio,
        s_sq05,
        s_sr02,
        s_sr05,
        turn_ok,
    ))
print("  "+"-"*155)

# Top 3 推荐（SR_POS 任何一档 > 0 单独标★，joint success 可能长期 0）
print("")
print("Top 3 BEST_CKPT 推荐（先看 SR_POS > 0 ★，再看转正✅，最后看 q_improvement 最大）：")
for i, r in enumerate(rows_sorted[:3], start=1):
    q_ok  = _isfloat(r.get("q_improvement")) and float(r["q_improvement"]) > 0.0
    p02   = r.get("sr_pos_0p02", "MISSING"); p02_ok = _isfloat(p02) and float(p02) > 0.0
    p05   = r.get("sr_pos_0p05", "MISSING"); p05_ok = _isfloat(p05) and float(p05) > 0.0
    star  = "⭐" if (p02_ok or p05_ok) else ("✨" if q_ok else "  ")
    print(f"  {star} TOP {i}: {r.get('anchor','')}  q_improve={r.get('q_improvement','N/A')}  sr_pos(2cm/5cm)={r.get('sr_pos_0p02','NA')}/{r.get('sr_pos_0p05','NA')}  q_final={r.get('q_final_err','N/A')}")
    print(f"       路径 = {r.get('ckpt_path','')}")

# 最好 1 个 自动推荐 BEST_CKPT
if rows_sorted and _isfloat(rows_sorted[0].get("q_improvement")):
    best = rows_sorted[0]
    print("")
    print("┌────────────────────────────────────────────────────────────────────┐")
    if float(best["q_improvement"]) > 0:
        print(f"│ ✅ 自动推荐 BEST_CKPT = {best.get('anchor','')}                     │")
    else:
        print(f"│ ⚠️ 全部锚点 q_improvement 仍为负，相对最好 = {best.get('anchor','')}     │")
    print(f"│    路径: {best.get('ckpt_path','')}")
    print("└────────────────────────────────────────────────────────────────────┘")
PY

RC_FINAL=$(( RC_A + RC_ALL ))
echo ""
echo "Done. GT Oracle exit=$RC_A   B 组累计非零 exit=$RC_ALL   总 exit=$RC_FINAL"
echo "  RESULTS_DIR       = $RESULTS_DIR"
echo "  本次 RUN 结果目录 = $RESULTS_RUN_DIR（包含：controlA/B 每个 anchor 的 tee 日志 + CSV 汇总）"
echo "  SUMMARY_CSV(汇总) = $SUMMARY_CSV"
exit $RC_FINAL