# 数据检查结果

> 检查日期：2026-08-09
> 数据集：frankanav_part1（真实机器人采集，MoveIt! 官方 Panda URDF）→ WDS：`wds_frankanav_allparts`（domain=droid）
> 检查目的：核实 PWM_Data 数据处理侧的关节 / 夹爪存储布局，判断是否会导致 `docs/questions.md §1` 描述的 `goal/q_improvement/mean` 全负、`gripper_channel` 顺序 Bug。

---

## 一、结论（摘要）

| # | 项目 | 结论 | 证据章节 |
|---|---|---|---|
| 1 | PWM_Data 数据处理侧是否导致 questions.md §1 问题 | **否** ✅ | 二、三 |
| 2 | questions.md 建议的「调换 try/except 顺序」修复方案对当前数据是否正确 | **否** ❌ 每次都会抛 ValueError 再回退，数值不变但多走异常栈，且误导 6+1 布局假设 | 四、4.2 表 |
| 3 | WDS `joint_positions` 真实布局 | **纯 7 关节（panda_joint1 ~ panda_joint7）**，第 7 slot（index 6）也是真实机械臂关节，**不是 gripper** | 三、3.2 std 表 |
| 4 | Gripper 的存储方式 | **独立字段** `gripper_positions`，从未拼入 `joint_positions`；但值恒 0.725（硬编码，无真实采集） | 三、3.3 |
| 5 | questions.md §1 「7-slot = Δq1..Δq6 + gripper」约定对当前数据是否成立 | **不成立**。MoveIt! 官方 Panda URDF 本身是 7 关节 arm，不存在「6 关节机械臂 + 1 gripper」布局 | 二、2.2；五、5.2 |

---

## 二、原始 data.pkl 实测（底层真相）

**样本**：`/home/datasets/FrankaNav/frankanav_part1/ep_00000/data.pkl`

### 2.1 基础结构
```
type       : list (每步一个 dict)
num_steps  : 154
step-0 keys:
  · /factr_teleop/right/cmd_franka_pos
  · /franka/end_effector_pose          (4×4 齐次矩阵)
  · /franka/joint_states               ← 关节来源（以下详细展开）
  · /risk_back/metrics
  · depths / images / frame_id / timestamps
  · language_instruction
```

### 2.2 `/franka/joint_states` 结构
| 字段 | shape | dtype | step-0 前 3 个值示例 | 判断 |
|---|---|---|---|---|
| `position` | `(7,)` | `float64` | `[ 0.1439, -0.5978, -0.2839]` | **7 个关节角度（rad）** ✅ |
| `velocity` | `(7,)` | `float64` | `[ 0.0073, -0.0028,  0.0015]` | 7 个关节角速度 ✅ |
| `effort`   | `(7,)` | `float64` | `[ 0.3336, -1.2793, -0.3475]` | 7 个关节力矩 ✅ |

> 关键：`position.shape=(7,)` 对应 URDF 的 `panda_joint1 ~ panda_joint7`（7 DoF arm），与 `pointworld/robot_sampler.py` 中 FK 配置 `panda_joint{i+1}: jp[t,i] for i in range(7)` 完全一致。**不存在第 7 轴是夹爪的情况**。

### 2.3 连续 3 步的 `joint_states.position` 数值（rad）
```
step 0: [ 0.1439, -0.5978, -0.2839, -3.0265, -0.2960,  2.4047, -0.2098]   range = [-3.03,  2.40]
step 1: [ 0.1439, -0.5978, -0.2839, -3.0265, -0.2960,  2.4047, -0.2098]   range = [-3.03,  2.40]
step 2: [ 0.1442, -0.5988, -0.2844, -3.0264, -0.2959,  2.4047, -0.2100]   range = [-3.03,  2.40]
```
诊断：
- 7 个 slot 全都是 `rad` 量级（关节可达范围 ±π），没有任何 slot 在 `0~1`（gripper 开合标量）或 `0~0.08 m`（finger 线位移）范围。
- step 0→1 完全相等（机器人静止），step 1→2 的增量约 `1e-3 ~ 1e-4 rad`，符合真实关节单步控制量级。

### 2.4 Gripper 相关字段
- **原始 data.pkl 中无任何 `gripper_*` / `finger_*` 字段** → 采集端未录制真实夹爪信号。
- 因此 `PWM_Data/real/frankanav_prepare_episode.py:143` 走默认填充：
  ```python
  grip = np.full((len(steps),), 0.725, dtype=np.float32)
  ```
  0.725 是 Panda 夹爪「半开合」的常用占位值，**不反映真实夹爪动作**。

---

## 三、处理后 WDS 数据实测（训练/评估实际喂给模型的数据格式）

**样本**：`/home/datasets/FrankaNav/Tests/droid/wds_frankanav_allparts/train/train-rank00-000000.tar`
**clip key**：`frankanav_part1_stage__ep_00000_flows-0:11`（T=11 帧，对应 action_horizon=10）

### 3.1 该 clip 的全部字段（确认 gripper 独立存储）
```
camera payload (×2 相机: back_ext / side_ext):
  · *_extrinsic.npy / *_intrinsic.npy / *_initial_depth.npy / *_initial_rgb.jpg
  · *_scene_flows.npy / *_scene_colors.npy / *_scene_normals.npy
  · *_scene_visibility.npy / *_scene_depth_valid_mask.npy

robot / goal payload (与本节验证相关):
  · episode_terminal_right_gripper_pose.npy    (7-DoF EE pose 目标锚点)
  · gripper_open.npy
  · gripper_pose.npy                            (T,7)
  · gripper_positions.npy                       ← ✅ 独立字段，见 §3.3
  · joint_positions.npy                         ← ✅ 独立字段，见 §3.2
```
结论：`joint_positions` 与 `gripper_positions` 是**两个完全独立的数据集**，数据侧并未做过任何拼接。

### 3.2 `joint_positions.npy` 详细实测
```
shape : (11, 7)          dtype : float32
frames: 11 (t = 0..10)   joints: 7 per frame
```
**前 3 步 joint 值与原始 data.pkl 完全一致（纯 rad 量级）**：
```
step 0: [ 0.1439, -0.5978, -0.2839, -3.0265, -0.2960,  2.4047, -0.2098]
step 1: [ 0.1439, -0.5978, -0.2839, -3.0265, -0.2960,  2.4047, -0.2098]
step 2: [ 0.1442, -0.5988, -0.2844, -3.0264, -0.2959,  2.4047, -0.2100]
```

**11 步内每个 slot 的 std（关节波动量级判定）**：
| slot index | std (rad) | 数量级 | 判断 |
|---|---|---|---|
| slot[0] (panda_joint1) | 0.000583 | ~1e-3 | 关节级波动 ✅ |
| slot[1] (panda_joint2) | 0.000566 | ~1e-3 | 关节级波动 ✅ |
| slot[2] (panda_joint3) | 0.000538 | ~1e-3 | 关节级波动 ✅ |
| slot[3] (panda_joint4) | 0.003008 | ~3e-3 | 关节级波动 ✅ |
| slot[4] (panda_joint5) | 0.000130 | ~1e-4 | 关节级波动 ✅ |
| slot[5] (panda_joint6) | 0.000467 | ~1e-3 | 关节级波动 ✅ |
| slot[6] (panda_joint7) | 0.000385 | ~1e-3 | 关节级波动 ✅ ← **第 7 槽同样是关节，不是 gripper** |

> 反证：如果 slot[6] 是 gripper（开合动作通常在 0↔0.08m 或 0↔1 之间切换），其 std 至少应在 `1e-2` 以上，且必然出现 >0.1 的跳变。实测 slot[6] std=3.85e-4，与 slot[0..5] 同数量级，**100% 是关节信号**。

**Step 0 → Step 1 单步增量 |dq|**：7 slot 全部 ≈ 0（机器人在 clip 起点静止），与 std 极小值一致，数据符合预期。

### 3.3 `gripper_positions.npy` 实测
```
shape    : (11,)
dtype    : float32
values   : [0.725, 0.725, 0.725, 0.725, 0.725, 0.725, 0.725, 0.725, 0.725, 0.725, 0.725]
unique   : 1  (只有一个值 0.725)
min / max: 0.725 / 0.725
```
诊断：
- ✅ **是独立字段**，从未拼进 `joint_positions` 的第 7 维（否则 `joint_positions.shape[1]` 应该是 8，且 slot[7] std 应该恒 0，这里都不成立）。
- ⚠️ 恒为 0.725，是 `frankanav_prepare_episode.py` 的默认硬编码值，当前采集**无真实夹爪传感器信号**。

---

## 四、PointWorld 训练侧 delta_q_actions 实际布局推演

| 组件 | 代码位置 | 对当前 Da=7 纯关节数据的行为 |
|---|---|---|
| `build_delta_q_action_targets()` | `pointworld/pi_action_head.py:323-344` | 输入 `data_dict["joint_positions"]` shape=`(B,T,7)` → 做 `next-prev` → 输出 **`(B,H,7)` 纯 7 关节角度增量**，**gripper 从未被拼入**（gripper 只在 `delta_ee` 路径 `pi_action_head.py:316` 处被 `torch.cat` 为第 7 槽，与 delta_q 路径无关） |
| `_rollout_terminal_delta_q_joints(gripper_channel=False)` | `losses.py:72-73` | `dq = delta_q_actions` → shape `(B,H,7)` → 断言 `dq.shape[-1] == 7` **直接通过** → `cumsum` 正常 rollout |
| `_rollout_terminal_delta_q_joints(gripper_channel=True)`  | `losses.py:67-71` | `dq = delta_q_actions[..., :6]` → shape `(B,H,6)` → 断言 `dq.shape[-1] == 7` **必抛 ValueError**（死分支，见 §五） |

### 4.1 两种 try/except 顺序在当前数据下的执行路径推演
| 顺序 | try 顺序 | 实际路径 | 数值正确性 | 副作用判断 |
|---|---|---|---|---|
| **当前代码**（eval_action.py:265-272 / losses.py:172-192） | 先 `False` → 异常后再 `True` | 走 `gripper_channel=False`，**一次通过，无异常** | ✅ 正确 | 无 |
| **questions.md §1 建议修复** | 先 `True` → 异常后再 `False` | 先抛 `ValueError(6 joints ≠ 7)` → except 回退 `False` 路径 | ✅ 数值相同 | ❌ **退化**：每个 batch 多走一层 Python 异常栈（开销 ≈ 常数，但不必要），且给维护者传递了错误暗示：「当前数据是 6joint + 1gripper 布局」——与实锤不符。 |

---

## 五、更深层矛盾：`_rollout_terminal_delta_q_joints` 中 `gripper_channel=True` 本身是死代码

### 5.1 代码实锤 + 逻辑推演
```python
# pointworld/losses.py:66-86
B, H, _ = delta_q_actions.shape
if gripper_channel:
    # 注释声称：「Da == 7, 7th slot = gripper → 截前 6 个关节」
    dq = delta_q_actions[..., :6]        # ← Da=7 时输出 (B,H,6)
else:
    dq = delta_q_actions                 # ← Da=7 时输出 (B,H,7)
if dq.shape[-1] != 7:                    # ← 断言必须是 7
    raise ValueError(f"... expects 7 joint deltas ..., got dq shape = {tuple(dq.shape)}")
```
对 P1-A 所有常见 delta_q 输入维度分析：

| 输入 `delta_q_actions.shape[-1]` | `gripper_channel=True` 结果 | `gripper_channel=False` 结果 |
|---|---|---|
| 6 | dq=(B,H,6) → 6≠7 → **ValueError** | dq=(B,H,6) → 6≠7 → **ValueError** |
| **7（P1-A 默认 action_dim=7，当前数据）** | dq=(B,H,6) → 6≠7 → **ValueError** 💥 | dq=(B,H,7) → **通过** ✅ |
| 8（未来 7joint + 1gripper） | dq=(B,H,6) → 6≠7 → **ValueError** 💥 | dq=(B,H,8) → 8≠7 → **ValueError** |

结论：**除了某个假设的 Da=7 纯关节+gripper_channel=False（即当前默认路径），其它任何组合都失败**。`gripper_channel=True` 对所有可预见的输入都是死分支，这是 `losses.py` 的一个潜在逻辑错误。

### 5.2 若未来真要支持「N 关节 + gripper」多槽布局应怎么改
结合 MoveIt! 官方 Panda URDF：**7 个 arm 关节（panda_joint1~7）+ 2 个 finger 关节（panda_finger_joint1/2，同动 1DoF）**。如果未来要在 delta_q 里也带 gripper 槽（和 delta_ee 对齐），正确的 8-slot 布局应为：
```
slot 0..6 : Δq1..Δq7   (7 个机械臂关节，rad)
slot 7    : gripper     (夹爪开合标量，0/1 或米量纲)
```
对应 `_rollout_terminal_delta_q_joints(gripper_channel=True)` 正确实现：
```python
if gripper_channel:
    # 8-slot 布局：[Δq1..Δq7, gripper] —— 截去最后 1 个 gripper 槽，保留 7 个关节
    # 注意：这里不能是 :6（会丢掉 q7 关节），必须是 :-1 或 :7
    dq = delta_q_actions[..., :-1]   # (B,H,8) → (B,H,7)，或对 7-slot 兼容 (B,H,7)→(B,H,6)由上层兜底
else:
    dq = delta_q_actions              # 当前数据格式：Da=7 纯关节
```
> 当前 `Da=7` 下，这条分支即使修正后仍不会被命中（因为 `action_dim=7` 只输出纯 7 关节），但能**消除「6 个机械臂关节」与 Panda URDF（7 关节）的硬矛盾**，避免 questions.md 作者被错误注释误导。

---

## 六、`goal/q_improvement/mean` 全负的根因排查建议（排除数据侧之后）

既然 PWM_Data 数据侧和 PointWorld 默认 try/except 顺序对当前数据都成立，`q_improvement 全负` 的根因一定在别处。按优先级排查：

### 6.1 交叉验证：权重本身是否学反了（P0，最快定位）
对照跑两份 Smoke-2（`mode=action_only`，同一 WDS 数据、同一 seed=42、EVAL_NUM_BATCHES=10）：
- ① `CKPT=<large-droid+behavior/model-best.pt>`（上游未修改 P1-A 目标的预训练权重）
- ② `CKPT=version1/model-last.pt`（当前有问题的权重）
对比 `metrics_action.json` 里的：
```bash
jq '."full_eval_action/goal/q_improvement/mean"'  $LOG
jq '."full_eval_action/action/delta_q_pred_l2_last/mean"' $LOG
```
- 若 ① 的 `q_improvement` 为正（或至少 ≫ -1 rad） → 说明是 version1 训练过程（loss 口径 / 梯度流 / norm_stats）被污染，**按 questions.md §65-67 重训 baseline**，优先级最高。
- 若 ① 同样全负 → 问题在评估代码或数据定义（q_goal 取值、chunk_target_step 等），与权重无关。

### 6.2 检查 `q_goal` 定义是否自洽（P1）
GT 目标 `q_goal = joints[:, min(H_a, T_j-1), :]`（`losses.py:199-200`）：
- 如果 chunk_target_step（通常 = H_a = 10）恰好落在机器人回摆 / 过冲的位置，那么 GT 目标本身就可能比 q0 离「真正的任务目标」更远 → q_improvement 天然全负。
- 验证脚本：对一批测试 clip 打印 `start_err=||q0-q_goal||₂`，再打印该 episode 最后一帧 `||q_end - q_goal||₂`。如果前者小于后者，说明 chunk_target_step 的选取不符合任务语义，应考虑：
  - 将 `q_goal` 改为 `joint_positions[:, -1, :]`（episode 终点而非 chunk 终点）
  - 或在 WDS 切 clip 时排除靠近回摆段的 clip_start（采集侧过滤，更符合数据分布假设）。

### 6.3 检查 norm_stats / clip 是否导致符号失真（P1）
`normalize_delta_q_actions` 用 `scales.q` 做除法 + 默认 `clip=1.0`：
- 若 `action_q_scale ≪ std(dq_GT)`，所有归一化目标都会被饱和夹到 ±1，网络学到的梯度方向高度失真，推理 denormalize 后可能方向性相反。
- 验证：在训练日志里打印 `outputs["normalized_action_targets"].abs().mean()` → 若稳定 ≈ 1.0（全饱和），调大 `action_q_scale` 到 `≈ 2~3 × std_per_dim` 或临时关闭 clip 重跑 100 step 对比。

### 6.4 action-only 模式下 goal_conditioned 分支是否生效（P2）
Smoke-2 是 `run_world_branch=False` 的部署路径，但 goal_conditioned 理论上是从 `data_dict["goal_gripper_pose"]` 独立注入的，理论不受影响：
- 在 `_build_action_condition_tokens`（`base.py:684-696`）打一行临时日志，确认 `goal_token` 真的被拼进 `condition_tokens`，且每个 batch 的 `goal_gripper_pose` 不为恒 0（如果上游 WDS 没正确写 episode_terminal_pose，goal_token 就是零向量，学不到方向性）。

---

## 七、后续 Action Items（可落地 TODO）

| # | 内容 | 优先级 | 影响文件 / 执行人 |
|---|---|---|---|
| 1 | **不要** 按 `docs/questions.md §1` 调换 try/except 顺序（对当前 Da=7 纯关节数据反而是退化，且会误导布局假设）。 | P0 | `eval_action.py:265-272`、`pointworld/losses.py:172-192` |
| 2 | 修复死代码：将 `_rollout_terminal_delta_q_joints` 中 `gripper_channel=True` 分支的 `[:6]` 改为 `[:-1]`（或显式写成 `[:7]` 并注释「未来 8-slot 用」），避免注释中的「6 个机械臂关节」与 Panda 7 关节 URDF 的硬矛盾。 | P1 | `pointworld/losses.py:67-71` |
| 3 | 执行 §6.1 的交叉验证对照实验（model-best vs version1 Smoke-2），若 model-best 仍全负 → 再按 §6.2-6.4 下钻；若 model-best 正常 → 重训 version1。 | P0 | 实验（不改代码） |
| 4 | 在 `docs/questions.md §1` 顶部新增「数据侧实锤验证结论」一节，引用本文档 §二、§三的实测表，标注「当前 frankanav 数据集 Da=7 纯关节布局，不适用 6joint+1gripper 的修复方案」，避免后续被同样的死代码坑第二次。 | P1 | `docs/questions.md` |
| 5 | 夹爪信号补录（远期）：在 data.pkl 采集端补上真实 `gripper_position`（或从 `/franka/joint_states.position` 扩展到 9 轴，含 finger_joint1/2），在 `frankanav_prepare_episode.py` 用真实值替换 0.725 硬编码。待真实夹爪信号上线后，再讨论是否将其拼入 `delta_q_actions` 第 8 槽（Da=8），此时 gripper_channel=True 才能真正发挥作用。 | P2 | `PWM_Data/real/frankanav_prepare_episode.py` + 上游采集端 |