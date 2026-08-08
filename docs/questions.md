# Questions

> 记录评估管线 / 训练对齐过程中定位到的 Bug 与待澄清问题，含复现、根因、影响文件、修复方案。

---

## 1. `goal/q_improvement/mean` 全负、`q_success` 恒 0 —— delta_q rollout 的 gripper_channel 优先顺序错误

### 现象
- Smoke-1 评估结果（mode=world_action，ckpt=version1/model-last.pt）：

| 指标 | 值 | 物理含义 |
|---|---|---|
| `goal/q_start_err/mean` | `0.186 rad` ≈ 10.6° | rollout 开始前，当前关节 q0 就离目标 q_goal 很近 |
| `goal/q_final_err/mean` | `2.074 rad` ≈ 118.9° | rollout 完 H=10 步动作后反而离目标更远 |
| `goal/q_improvement/mean` | `-1.889 rad`（全负） | 动作策略方向性完全相反，越跑越偏 |
| `goal/q_success_at_0p02/mean` | `0.0`（0%） | 严格阈值 2cm 成功率 0 |
| `goal/q_success_at_0p05/mean` | `0.0`（0%） | 宽松阈值 5cm 成功率也是 0 |

- 不是统计抖动：q_improvement 的 min/max 分别为 -2.0 / -1.7，**全部样本全负**。

### 根因
#### (a) Franka 7-slot 约定
P1-A 的 `action_target=delta_q` 采用 **7-slot 布局**（`pointworld/losses.py:177-179` 注释明确说明）：

```
delta_q_actions shape = (B, H, 7)
其中：
  slot 0..5  = Δq1..Δq6    （Franka 真实 6 个机械臂关节增量，rad 量纲，单步 << 0.1 rad）
  slot 6     = gripper     （夹爪开合标量，0/1 连续近似，量纲完全不同，可达 0.5~1.0）
```

因此 rollout 关节轨迹时必须**先截掉 slot 6 的 gripper**，再做 cumsum：

```python
_rollout_terminal_delta_q_joints(q0, pred_dq, gripper_channel=True)
#                                ^^^^^^^^^^^^^^^^^^^^^^^ 正确：按 P1-A 约定先截 gripper
```

#### (b) 但两处代码的尝试顺序写反了
**训练期**（`pointworld/losses.py:172-192`）和**评估期**（`eval_action.py:265-272`）都写的是：

```python
# 先尝试 gripper_channel=False（不截 gripper，把 7 槽全当成 joints 累加）
try:
    _q_seq, q_pred_final = _rollout_terminal_delta_q_joints(q0, pred_delta_q, gripper_channel=False)
except ValueError:
    # ValueError 才回退到 gripper_channel=True（截 gripper，符合 P1-A 约定）
    _q_seq, q_pred_final = _rollout_terminal_delta_q_joints(q0, pred_delta_q, gripper_channel=True)
```

对于 7 槽输入 (B,H,7)：
- `gripper_channel=False` 路径：`dq = delta_q_actions` → shape `(B,H,7)` → 刚好满足 `dq.shape[-1] == 7` 的断言 → **不报错，直接走通** ✓
- 所以后面 except 的 `gripper_channel=True`（正确路径）**永远不会执行**。

结果：把 gripper 开合标量（0~1 量级）当作 q7 关节角度增量（单步 << 0.1 rad 量级）**直接 cumsum 累加**到 joint 轨迹里，H=10 步累积后 q7 会严重偏离真实关节可达范围，导致：

```
|| q_pred_final - q_goal ||₂  >>  || q0 - q_goal ||₂
                ↓
   q_improvement = start_err - final_err  ≪ 0  （全负）
```

### 注意
由于训练期 goal/progress loss 的 rollout 用了完全相同的错误顺序，**如果 version1 ckpt 是按这个错序训练得到的**，修复 rollout 顺序后：
- 评估指标会立刻对齐到新的正确口径；
- 但已训好的权重是在「错误口径」的 loss 监督下收敛的，新的正确 rollout 下 action 指标可能不会立刻提升，需要**重训 baseline** 才能获得公平的结论。

### 导致的结果
- Smoke-2 的硬断言 `goal/q_improvement/mean > 0`（train_cmd.md §6.1.2）必失败，无法验证部署路径的策略方向性。
- Success 指标恒 0，无法区分「模型差」vs「rollout 口径 bug」。
- 训练期 goal/progress loss 学的是错误目标（把 gripper 混入 q7），会污染策略学习方向。

### 涉及文件 / 代码行
| 文件 | 行 | 作用 |
|---|---|---|
| `eval_action.py` | 265–272 | `compute_batch_action_metrics()` 中 joint-space goal/success 计算 |
| `pointworld/losses.py` | 168–192 | `_compute_goal_progress_losses_joint()` 中训练期 goal/progress loss 的 rollout |
| `pointworld/losses.py` | 47–86 | `_rollout_terminal_delta_q_joints()` 本身（注意其内部对两种 gripper_channel 分支的 shape 断言） |

### 预期功能
**Franka 的 delta_q 7 槽布局下**，rollout 关节轨迹应当：
1. 先尝试 `gripper_channel=True`（按 P1-A 注释「优先布局」：7 槽末尾 = gripper，需剥离）；
2. 若发生 ValueError 再回退 `gripper_channel=False`（兼容旧版纯 7 关节无 gripper 的数据布局）。

### 修复方案
将以下**两处**（评估 + 训练）代码的 try/except 顺序互换：

#### A. 评估期 —— `eval_action.py:265-272`
```python
# 原：先 False 后 True（错误）
try:
    _, qf = _rollout_terminal_delta_q_joints(q0, pred_q, gripper_channel=False)
except ValueError:
    try:
        _, qf = _rollout_terminal_delta_q_joints(q0, pred_q, gripper_channel=True)
    except Exception:
        qf = None

# 修改后：先 True 后 False（按 P1-A 7-slot 约定优先）
try:
    _, qf = _rollout_terminal_delta_q_joints(q0, pred_q, gripper_channel=True)
except ValueError:
    try:
        _, qf = _rollout_terminal_delta_q_joints(q0, pred_q, gripper_channel=False)
    except Exception:
        qf = None
```

#### B. 训练期 —— `pointworld/losses.py:172-192`
同样顺序调换（`gripper_channel=True` 优先）。代码结构与上面完全一致。

> ⚠️ **重要**：如果 version1 模型已经按错误顺序训完，建议修复后在 Smoke-1/2 上先跑一次
> `CKPT=<预训练 large-droid+behavior/model-best.pt>`（上游未改 P1-A 目标的权重）对比
> 修复前后 q_improvement 符号，确认「正确 rollout 顺序」下预训练权重至少不更差，再决定是否重训 version1。

---

## 附：建议的 smoke 通过 Checklist（当前 Bug 修复后统一核对）

跑完严格 Smoke-1/Smoke-2 后，以下全部满足才算通过：

```bash
# Smoke-1 (world_action)
LOG1=eval_action_logs/*-mode=world_action/metrics_action.json

# 1. Smoke-1 必备键存在且 finite（§1 已修，已通过）
jq 'keys | map(select(test("(action/delta_q_pred_l2_last/mean|goal/q_final_err/mean|world/epe_mean/mean|world/confidence_mean/mean|meta/world_ran_rate/mean)$")))' "$LOG1"
# 2. world_ran_rate ≈ 1.0（full forward）
jq '"full_eval_action/meta/world_ran_rate/mean"' "$LOG1"  # 期望 1.0

# Smoke-2 (action_only) 部署路径断言
LOG2=eval_action_logs/*-mode=action_only/metrics_action.json

# 3. 因果硬底线：不跑 world + 被 confidence 跳过
jq '"full_eval_action/meta/world_ran_rate/mean"' "$LOG2"          # 期望 < 1e-6
jq '"full_eval_action/meta/world_skipped_confidence_rate/mean"' "$LOG2"  # 期望 ≈ 1.0
# 4. 策略方向性：q_improvement 不全负（修复 §1 当前 bug 的核心验收项）
jq '"full_eval_action/goal/q_improvement/mean"' "$LOG2"  # 期望 > 0 或至少 >= -0.1 量级
jq '"full_eval_action/goal/q_success_at_0p05/mean"' "$LOG2"   # 期望非 0（数值无需高，只要 > 0 就说明方向性 OK）
```