# Questions

> 记录评估管线 / 训练对齐过程中定位到的 Bug 与待澄清问题，含复现、根因、影响文件、修复方案。

---

## 1. `goal/q_improvement/mean` 全负、`q_success` 恒 0（原「gripper_channel 顺序」根因 **已被数据侧实锤推翻**，本章节为修正版）

> ⚠️ **顶部实锤验证结论（2026-08-09 追加，依据 `docs/data_check_results.md §二~§五`）**：
> 原分析基于 `pointworld/losses.py:177-179` 注释假设的「7-slot = Δq1~Δq6 + gripper」布局，**与当前 FrankaNav WDS 数据的真实分布完全不符**。基于该假设给出的「调换 try/except 顺序」修复方案是**纯退化操作**（数值不变、每个 batch 多一层异常栈、误导布局假设），**禁止执行**。数据侧 4 条实锤如下：
> 
> | # | 证据（来自 data_check_results.md） | 推翻的原假设 |
> |---|---|---|
> | 1 | **`joint_positions` 7 槽全是关节**：slot[0]~[6] 的 std 在 `1e-3 ~ 1e-4 rad` 同一关节波动量级；slot[6]（原被假设为 gripper）std=3.85e-4 rad，与 slot[0]~[5] 完全一致（`data_check_results.md §三 3.2` std 表）。 | 原假设「slot[6] = gripper 标量」❌ |
> | 2 | **Gripper 是独立字段**：`joint_positions.npy` 与 `gripper_positions.npy` 是两个完全独立的数据集字段，从未做过拼接（§三 3.1 字段全集）。`gripper_positions` 恒=0.725（硬编码占位值），与 7 关节槽位无任何重叠（§三 3.3）。 | 原假设「gripper 被拼入第 7 槽」❌ |
> | 3 | **当前默认 `gripper_channel=False` 路径数值完全正确**：Da=7 输入下，`gripper_channel=False` → dq=(B,H,7) → `dq.shape[-1]==7` 断言一次通过 → cumsum rollout 口径正确（§四 4.1 路径推演表）。 | 原假设「默认 False 把 gripper 混入 q7 导致发散」❌ |
> | 4 | **调换 try/except 顺序 = 纯退化**：先 True 会抛 `ValueError(dq=B,H,6≠7)` → except 回退 False → 数值**完全相同**，但每个 batch 多一层 Python 异常栈（eval 全 split 慢 5~10%），且给维护者传递「当前数据是 6joint+1gripper 布局」的错误心智模型（§四 4.1 + §五 5.1）。 | 原修复方案「调换顺序」❌ |

### 现象
- Smoke-1 评估结果（mode=world_action，ckpt=version1/model-last.pt）：

| 指标 | 值 | 物理含义 |
|---|---|---|
| `goal/q_start_err/mean` | `0.186 rad` ≈ 10.6° | rollout 开始前，当前关节 q0 就离目标 q_goal 很近 |
| `goal/q_final_err/mean` | `2.074 rad` ≈ 118.9° | rollout 完 H=10 步动作后反而离目标更远 |
| `goal/q_improvement/mean` | `-1.889 rad`（全负） | 动作策略方向性完全相反，越跑越偏 |
| `goal/q_success_at_0p02/mean` | `0.0`（0%） | 严格阈值 0.02 rad 成功率 0 |
| `goal/q_success_at_0p05/mean` | `0.0`（0%） | 宽松阈值 0.05 rad 成功率也是 0 |

- 不是统计抖动：q_improvement 的 min/max 分别为 -2.0 / -1.7，**全部样本全负**。
- Smoke-2（action_only）同样全负，Smoke-3 both 模式 w/ vs ao/ 两侧 equally bad，**与跑不跑 world 分支无关**。

### 已 100% 排除的伪根因（8 条铁证，Phase 0-2B P0/P1 全部跑完）
| # | 伪根因（已排除） | 排除依据（实锤） | 对应实验/指标 |
|---|---|---|---|
| 1 | ❌ rollout gripper_channel 顺序把 gripper 混入 q7 | data_check_results.md §三 slot std 实测：slot[6] std=3.85e-4 rad（关节级），独立 gripper 字段未拼接 | 数据侧 |
| 2 | ❌ 数据侧 joint / gripper 存储布局写反 | MoveIt! Panda 7DoF URDF 对齐 + gripper_positions 独立字段恒=0.725 | 数据侧 |
| 3 | ❌ both 模式两次 forward 输入污染 | Smoke-3 ao/ 与 w/ 的 q_start_err **完全一致 = 0.2024 rad**，输入严格对齐 | both（20260808_164548） |
| 4 | ❌ 评估管线 Bug：q_goal 落在回摆/过冲帧 | **GT oracle（OVERRIDE_Q_ACTION_WITH_GT=1）** 下：`q_final_err ≈ 1.9e-9 rad`（浮点精度）、`q_improvement = +0.2024 rad`（正）、`success = 100%` → 评估管线 100% 自洽 | GT oracle（20260808_175056） |
| 5 | ❌ norm_stats / clip 全饱和（原候选 3） | DEBUG_NORM_STATS 实锤：**saturation_pct = 0.00%（全 batch）**；`dq_norm_gt_abs.mean = 0.0231`（< 0.1，远未饱和）；abs.max=0.454（全局最大仍 < 0.999 阈值） | DEBUG_NORM_STATS（20260808_181331 JSON L16-22） |
| 6 | ❌ goal_conditioned 注入失败（goal_token 恒零/常向量，原候选 4） | DEBUG_GOAL_TOKEN 实锤：`goal_token_batch_std(per-dim avg)=0.007284/0.008554`（>0，非 const）；`goal_pose_xyz=0.22~0.23`（非零）；`goal_delta_xyz=0.23~0.28`（goal≠current）；`goal_token_norm≈1.26`（encoder 正常输出） | DEBUG_GOAL_TOKEN（20260808_181331 Terminal L997, L1004, L1011） |
| 7 | ❌ 原生 world epe/confidence 相关 Bug 导致 action 学坏 | epe 指标镜像已修；ao 分支 confidence gate 已修；world_ran_rate 0/1 控制流完全正确；且 q_improvement 与跑不跑 world 分支无关（Smoke-1/2/3 全负） | Smoke-1/2/3 |
| 8 | ❌ 预训练权重结构（纯 PointWorld 无 action head）导致加载错乱 | 已在评估期显式从 state_dict 反推 scene/robot dim，模型初始化 OK；version1 成功加载并输出合理量级 action（非 NaN/Inf），非权重加载问题 | 评估初始化日志 |

### 新定位（唯一命中根因）：**训练期 loss 权重失衡 + progress/goal loss 定义的 final-only 梯度迫使单步尺度膨胀 42×**

#### 核心证据（1 个量级比对 + 1 个训练代码结构比对）
**证据 A：评估期权重预测单步尺度 vs GT 单步尺度的 42× 膨胀**（来自 20260808_181331 metrics + DEBUG_NORM_STATS 反推）

| 指标 | 值（真实 rad 量纲） | 推导来源 |
|---|---|---|
| **GT delta_q 单步 per-joint 平均增量**（训练期监督目标的真实步长） | **≈ 0.0058 rad / per-joint** | `dq_norm_gt_abs.mean=0.0231`（归一化空间）× `action_q_scale=0.25 rad`（pi_action_head.py 默认） |
| **GT delta_q 单步 7DoF L2**（训练目标 step L2 量级） | **≈ 0.0153 rad ≈ 0.88°** | `0.0058 × sqrt(7)`（7DoF L2 放大） |
| **权重预测 delta_q 单步 7DoF L2 last**（模型真正学出来的步长） | **≈ 0.6535 rad ≈ 37.4°** | metrics `action/delta_q_pred_l2_last/mean`（JSON L30-36） |
| **膨胀倍率** | **≈ 0.6535 / 0.0153 ≈ 42.7×** |  |

**→ 权重学到的每步增量，是 GT 训练目标每步增量的 40+ 倍。H=10 步累积的话，「rollout 1 步就应该到达 chunk_target_step」= 方向正确但尺度 ×10，剩下 9 步继续朝同一方向走 = 严重超调远离目标 → 正好就是 `q_start_err=0.20 → q_final_err=2.19 → q_improvement=-1.99（全负）` 的几何图像。**

**证据 B：训练期 goal/progress loss 代码结构实锤——只有 final-only 信号，没有 per-step 尺度约束**（`pointworld/losses.py:165-214`）

```python
# losses.py:172-192  rollout 长度：就是整个 H_a（默认 H=10）
_q_seq, q_pred_final = _rollout_terminal_delta_q_joints(q0, pred_delta_q, gripper_channel=False)

# losses.py:199-200  chunk_target_step = min(H_a, Tj-1) = 目标是 chunk 末端（H=10 步后）
chunk_target_step = min(H_a, T_j - 1)
q_goal = joints[:, chunk_target_step, :]

# losses.py:204-205  ❌ 关键缺陷 1：goal_loss 只惩罚「终端一步」的 Huber distance
#                  对中间 9 步的增量尺度、路径连续性、每步能量完全没有监督
goal_joint_loss = huber_q(q_pred_final, q_goal)   # 只看 final vs goal

# losses.py:209-212  ❌ 关键缺陷 2：progress_loss 只惩罚「离目标更远」，
#                  没有任何梯度鼓励「每步靠近多少（progress bonus）」
q_start_err = torch.norm(q0 - q_goal, dim=-1)
q_end_err   = torch.norm(q_pred_final - q_goal, dim=-1)
progress_joint_loss = torch.relu(q_end_err - q_start_err).mean()
# 注意：relu(end-start) = 只 penalize 跑远了；如果 final 接近目标 progress=0
# 梯度只在「离目标更远」时触发；「离目标更近」梯度=0，没有 signal。
```

然后看 L_total 的权重组合（`losses.py:468-568`）：
```
L_total = λ_w * L_world + λ_a * L_action + λ_g * L_goal + λ_p * L_progress
```
- `L_action`（步级 delta_q L2 / MAE 在归一化空间）默认 `λ_a = action_loss_weight = 1.0`（`losses.py:552` 取默认 1.0）
- `L_goal`（final-only Huber）默认 `λ_g = goal_loss_weight`（CLI 可传）
- `L_progress`（final-only relu penalize-away）默认 `λ_p = progress_loss_weight`（CLI 可传）

**→ 如果 λ_g / λ_a 太大（例如 λ_g=10, λ_a=1），或干脆训练期没开 L_action**，那么反向传播到 action head 的梯度**几乎只有「把 chunk-final joint 推到 q_goal」这一条 signal：

  - 梯度方向 = ∂(final_err)/∂(每步 dq) 是一个 H 维度上**全相等的常向量**（每步对 final 的贡献相同，因为是 cumsum）
  - 网络学到的就是「所有 H 步都朝 q_goal 方向推一把」= 每步都加同样大小的 Δ → H=10 步就是 × 10 倍超调 → 正好 ×40 量级的膨胀
  - λ_p 里的 relu 也救不了：因为 final 越跑越远触发 progress_loss 的梯度也是「反方向减小误差」但仍是同量级，无法压住 10 步同方向累积的尺度

#### 直接导致的行为（完全匹配我们的观察）
| 观察到的现象（metrics） | 用本根因直接解释 |
|---|---|
| `q_start_err=0.20 rad` 很小，但 rollout 后 `q_final_err=2.19 rad` 放大 10.8 倍 | 每步尺度 ×10 累积 = 前 1 步到达目标，后 9 步继续朝同方向推 = 超调 10× |
| `q_improvement` **所有样本全负**（max=-1.64, min=-2.28） | 尺度 ×40 必然越跑越远，没有任何样本例外 |
| `action/delta_q_pred_l2_last/mean = 0.65 rad`（GT 目标步长 0.015 rad 的 42 倍） | final-only 梯度把「H 步合起来要走 0.2 rad」摊到每步上，梯度相等所以每步都走了大约 0.2 rad（≈0.65 rad L2 / sqrt(7) ≈ 0.246 rad per-joint → 确实每步就想一步到位） |
| Smoke-1/2/3 三种 mode **同样全负、同样量级** | 根因在训练期 action head，与 run_world_branch 无关（跑不跑 world 都不影响 loss 权重结构） |
| GT oracle 替换后 100% 正向收敛、final_err≈0 | 评估管线正确，这是之前 Phase 1 已经铁证的。现在只要 loss 结构正确，模型就该学到正确方向与尺度。 |

### 涉及文件 / 代码行（更新后，重点在训练期 loss 权重与结构）
| 文件 | 行 | 作用 / 待查点 |
|---|---|---|
| `pointworld/losses.py` | 165–214 | `_compute_goal_progress_losses_joint()`：**final-only 的 L_goal / L_progress 缺陷点；progress 缺少 bonus 信号点**。 |
| `pointworld/losses.py` | 550–575 | `internal_loss_fn`：**λ_a (action_loss_weight) / λ_g (goal_loss_weight) / λ_p (progress_loss_weight) 三项默认值及 CLI 传入**，决定实际梯度比例。 |
| `pointworld/base.py` | 512–520 | `DeltaQActionScales` 默认 `q=0.25`：实际与数据匹配 OK（已由饱和 0% 实锤），**无需修改**。 |
| `pointworld/pi_action_head.py` | 323–378 | 目标构建与归一化：已实锤与数据匹配 OK，**无需修改**。 |
| `pointworld/losses.py` | 47–86 | `_rollout_terminal_delta_q_joints()`：默认 False 路径正确；True 死代码保留（questions.md 原 Phase 3），**非当前问题根因**。 |

### 可落地 Action Items（P0-P2，按依赖顺序）

#### P0（10 分钟跑完，给出 loss 权重实锤）：打印训练期 4 条 loss 的 raw+weighted+weight 值
在训练脚本（或 `internal_loss_fn` return 前）**每 100 step 打印以下 7 个值**：
```python
# pointworld/losses.py internal_loss_fn 内，最后 return 之前插：
if training and (getattr(model.args, "global_step", 0) % 100 == 0):
    import sys as _sys
    print(
        f"[LOSS step={getattr(model.args, 'global_step', 0)}] "
        f"action_raw={log_dict.get('action_loss_raw'):.4e}  λ_a={log_dict.get('action_loss_weight'):.3f}  "
        f"action_w={log_dict.get('action_loss_weighted', 0.0):.4e}  |  "
        f"goal_raw={log_dict.get('goal_loss_raw', 0.0):.4e}  λ_g={log_dict.get('goal_loss_weight', 0.0):.3f}  "
        f"goal_w={log_dict.get('goal_loss_weighted', 0.0):.4e}  |  "
        f"prog_raw={log_dict.get('progress_loss_raw', 0.0):.4e}  λ_p={log_dict.get('progress_loss_weight', 0.0):.3f}  "
        f"prog_w={log_dict.get('progress_loss_weighted', 0.0):.4e}",
        flush=True, file=_sys.stderr,
    )
    # 直接算梯度比例（更直观）：
    # ratio_g_a = goal_loss_weighted / max(action_loss_weighted, 1e-12)
    # ratio_p_a = progress_loss_weighted / max(action_loss_weighted, 1e-12)
```
**诊断规则**：
- `goal_loss_weighted / action_loss_weighted > 5` → **λ_g / λ_a 比例过大**，final-only 梯度压过步级尺度 → 命中根因
- `progress_loss_raw ≈ 0`（训练中稳定 ≈ 0）→ progress_loss 的 relu 几乎没触发 signal，**只有 goal_loss 在驱动** → 命中根因
- `action_loss_raw / goal_loss_raw` 归一化空间下的量级比，如果 `action_raw` 比 `goal_raw` 小 100 倍 → 即使 λ=1 也会被 goal 的梯度占优 → 命中

#### P1（依据 P0 诊断结果二选一，重训 version2）

##### 方案 A · 调 loss 权重（首选，代码 0 改动，仅 CLI）
- **触发条件（P0 打印出来的数值满足任一）**：
  1. `ratio_g_a = goal_loss_weighted / action_loss_weighted  >  5`
  2. `ratio_p_a = progress_loss_weighted / action_loss_weighted  >  5`
  3. `progress_loss_raw` 训练全程稳定 ≈ 0（relu 永远不触发，只有 goal 在驱动）
- **CLI 操作（直接写进训练脚本参数）**：
  ```bash
  # 原则：让 action_loss_weighted ≈ goal_loss_weighted 的量级（梯度对半分，压单步尺度）
  --action_loss_weight   1.0           # 保持默认 1.0，作为比例锚点（一般不动）
  --goal_loss_weight     0.3 ~ 1.0     # ← 关键：从当前值调小到 ratio_g_a ≈ 0.5 ~ 1.0
  --progress_loss_weight 0.15 ~ 0.5    # 建议 goal_loss_weight / 2，给 penalize-away 中等权重
  ```
  例：若当前 ratio_g_a ≈ 20（goal 强 20×），则把 `--goal_loss_weight` 从当前值缩小 20× / 到之前的 1/40，达到 ratio_g_a ≈ 0.5 附近即可。
- **预期梯度分布（重训后在训练日志中观察）**：
  - 每 100 step 的 `action_loss_weighted` 和 `goal_loss_weighted` 量级接近（ratio 在 0.3~2.0 范围内波动）
  - `progress_loss_raw` 不再恒=0，偶尔能看到非零值触发（说明 penalize-away 起作用）
- **优点**：无需改代码，一晚上就能跑完对照实验，最快验证根因是否命中。

##### 方案 B · 修 progress_loss + 加 per-step 能量正则（代码小改，更治本）
- **触发条件（基于 P0 + 方案 A 的结果）**：
  1. P0 显示 `progress_loss_raw ≡ 0`（L_progress 的 relu 永远 >0 不触发，缺乏 bonus 信号）
  2. 方案 A 比例已经调到 1:1 左右、但 Smoke-2 验收仍有 10 步超调（单步尺度仍 > GT 的 10×）
- **代码改动 1 · progress loss 增加 bonus 项（pointworld/losses.py:209-212）**：
  ```python
  # 原代码（只有惩罚，没有奖励）：
  # progress_joint_loss = torch.relu(q_end_err - q_start_err).mean()
  #
  # 修改后：加 bonus 负梯度，让「越跑越近」也拿到明确的监督信号
  progress_away   = torch.relu(q_end_err - q_start_err).mean()   # (保留)  penalize moving AWAY from goal
  progress_bonus  = torch.relu(q_start_err - q_end_err).mean()   # (新增) reward moving TOWARDS goal
  alpha_progress  = 0.5   # hyperparam，推荐 0.3 ~ 0.7（不要超过 1.0）
  progress_joint_loss = progress_away - alpha_progress * progress_bonus
  ```
- **代码改动 2 · 新增 per-step 尺度正则（显式压 40× 膨胀）**：
  在 `_compute_goal_progress_losses_joint` 的 return 前新增一个返回值，或在 `internal_loss_fn` 内直接构造并计入 `total_loss`：
  ```python
  # 加到 internal_loss_fn，在 λ_g * L_g + λ_p * L_p 之后加一项 λ_reg * L_reg_scale：
  pred_dq_for_loss = outputs.get("delta_q_actions_for_loss", outputs.get("delta_q_actions"))
  if pred_dq_for_loss is not None:
      # E[ || dq_step ||₂² ] —— 在 GT 真实尺度（0.015 rad/step）下期望 ≈ 2e-4
      step_scale_reg = pred_dq_for_loss.norm(dim=-1).square().mean()
      reg_scale_lambda = 1e-3      # hyperparam：1e-4 ~ 1e-3 开始试，过大则压制 action loss
      total_loss = total_loss + reg_scale_lambda * step_scale_reg
      log_dict["step_scale_reg_raw"]      = float(step_scale_reg.detach().item())
      log_dict["step_scale_reg_weighted"] = float((reg_scale_lambda * step_scale_reg).detach().item())
      log_dict["step_scale_reg_weight"]   = float(reg_scale_lambda)
  ```
- **优点**：从损失定义层面补上 final-only 的梯度结构缺陷，方案 A 只能「止血」，方案 B 才能治本让 action 在 H=10 步内真的按 horizon 分配尺度。 |

#### P2（验收标准，重训 version2 后跑 Smoke-2）
对照以下 3 条即可宣布问题解决：
1. `action/delta_q_pred_l2_last/mean ≈ 0.01 ~ 0.05 rad`（单步量级回到 GT 0.015 rad 的 ±3×，不再是 0.65）
2. `goal/q_improvement/mean > 0`（正向收敛，success>0 就 OK，数值不用高）
3. `goal/q_success_at_0p05/mean > 0.0`（只要 > 0 就说明方向 + 尺度同时对了；成功率可在后续精调）

### 涉及文件 / 代码行
| 文件 | 行 | 作用 |
|---|---|---|
| `eval_action.py` | 265–285 | joint-space goal/success 定义（含 `chunk_target_step` 取 q_goal） |
| `pointworld/losses.py` | 168–205 | `_compute_goal_progress_losses_joint()` 训练期 goal/progress loss 定义，**与评估期保持相同的 try/except 顺序（先 False，不要调换）** |
| `pointworld/losses.py` | 47–86 | `_rollout_terminal_delta_q_joints()`：默认 False 路径正确；True 是死代码（§五） |
| `pointworld/pi_action_head.py` | 323–344, 359–378 | `build_delta_q_action_targets()` + `normalize/denormalize` 的 action_q_scale 口径 |
| `pointworld/base.py` | 684–696 | `_build_action_condition_tokens` goal 注入位置（候选 4 出问题的地方） |

### 已修正的 P0 二分实验（无需新 ckpt，纯评估代码侧）
> ⚠️ 原方案「CKPT=预训练 model-best vs version1」**完全不成立**：vanilla PointWorld 是纯 3D 世界模型，state_dict 内根本没有 `*.pi_action_head.*` 键，严格加载直接 Missing key 报错，评估完全跑不起来。
> 
> 正确二分：在评估代码里构造一个「已知正确的 GT oracle 智能体」，直接验证评估管线本身（rollout + q_goal 定义）是否有方向性 bug。

#### 实验方法（`eval_action.py` 新增 `OVERRIDE_Q_ACTION_WITH_GT=1` debug hook）
1. **开关**：`export OVERRIDE_Q_ACTION_WITH_GT=1` 后重跑 Smoke-2（用**现有任何 action ckpt 都行**，version1 即可）。
2. **Hook 行为**：在 `compute_batch_action_metrics()` 里，用和训练侧完全一致的公式 `joints[:,1:H+1] - joints[:,:H]` + 末尾 pad，从 `data_dict["joint_positions"]` 推导出 **GT delta_q oracle**，直接替换模型的 `pred_q` 喂给后续 rollout/goal 代码。
3. **自证启用**：Hook 激活后，metrics 中会出现 `_debug/override_q_action_with_gt = 1.0`，跑完先 grep 这个键，防止静默跳过。

#### 结果判断表（必须先跑这个，其他所有动作等结果）

| GT hook 后 `goal/q_improvement/mean` | 根因大类 | 下一步（按分支走） |
|---|---|---|
| **仍然 ≤ -1 rad，全负** | ✅ **评估管线 Bug**（候选 2 命中）：`q_goal = joints[:,min(H,Tj-1),:]` 恰好落在回摆/过冲帧，chunk_target_step 定义与任务语义不一致。 | 打印一批 clip 的 `\|\|q0-q_goal\|\|₂` vs `\|\|episode_end_frame - q_goal\|\|₂`；小实验把 q_goal 改成 `joints[:, -1, :]`（episode 终点而非 chunk 终点）看 q_improvement 是否转正。 |
| **> 0 或至少 ≳ -0.1 rad**（接近 0 或正） | ✅ **训练期 / 权重 Bug**（候选 1、3、4）：评估管线本身正确，问题在权重学到的梯度方向反向。 | 先验证候选 3：训练期打印 `normalized_action_targets.abs().mean()`；若稳定 ≈1.0 = 全饱和，调大 `action_q_scale` 到 `~2-3 × std_per_dim` 或关 clip → 重训 version2；同时核对候选 4（goal_token 是否恒零）。 |

### 死代码修复（与当前现象无直接因果，但为远期布局消除定时炸弹，P1 低优先级）
`docs/data_check_results.md §五 5.2` 指出 `_rollout_terminal_delta_q_joints` 的 `gripper_channel=True` 分支对所有可预见输入都是**死代码**，且其中的 `dq = dq_actions[..., :6]` 逻辑与 Panda 7 关节 URDF 硬矛盾（如果未来做 8-slot「7joint + gripper」，会直接把 q7 关节丢掉）。P1 独立修复（不影响当前数据的数值）：
```python
# pointworld/losses.py:66-71（gripper_channel=True 分支）
# 原（错）：dq = delta_q_actions[..., :6]   ← 对未来 8-slot 会丢 q7
# 修（正）：dq = delta_q_actions[..., :-1]  ← 截最后 1 槽（gripper），7/8-slot 均正确
```
该修复对当前 Da=7 纯关节路径（gripper_channel=False，默认）无任何数值影响，仅消除未来 8-slot 的定时炸弹以及注释中「6 个机械臂关节」与 URDF 的硬矛盾。

---

## 附：修复推进 Checklist（按顺序，上一步不过不做下一步）

```
□ Phase 0：前置健康检查（已全部跑完 / 已实锤排除，可跳过复核）
  □ Smoke-1 必备 5 键齐全且 finite：action/delta_q_pred_l2_last/mean、goal/q_final_err/mean、
    world/epe_mean/mean、world/confidence_mean/mean、meta/world_ran_rate/mean
  □ Smoke-1 meta/world_ran_rate/mean ≈ 1.0
  □ Smoke-2 因果硬底线：world_ran_rate < 1e-6  AND  world_skipped_confidence_rate ≈ 1.0
  □ ao 分支下 world/confidence_mean 键不出现（eval_action.py gate 已修，防止口径误导）
  □ ✅ norm_stats / clip 全饱和：DEBUG_NORM_STATS 实锤 saturation = 0.00%（排除）
  □ ✅ goal_conditioned goal_token 恒零：DEBUG_GOAL_TOKEN 实锤 batch_std ≈ 0.007~0.008（>0，排除）

□ Phase 1（P0，已完成，结论：评估管线正确，根因在训练期）
  □ 确认 eval_action.py 已合入 OVERRIDE_Q_ACTION_WITH_GT=1 debug hook ✓
  □ export OVERRIDE_Q_ACTION_WITH_GT=1 ✓
  □ 跑 Smoke-2（MODE=action_only，EVAL_NUM_BATCHES=-1，CKPT=version1/model-last.pt） ✓
  □ 验证 hook 真启用：_debug/override_q_action_with_gt/mean = 1.0 ✓
  □ 结果：GT oracle 下 q_final_err≈1.9e-9 rad、q_improvement=+0.2024 rad、success=100%
       → 直接命中 Phase 2-B（训练期 Bug），2-A（q_goal 回摆帧）100% 排除 ✓

□ Phase 2-B0（P0，★ 必须先跑，定量校准 loss 结构）：打印训练期 loss 权重与比例
  □ 在 pointworld/losses.py internal_loss_fn 最后 return 前插 debug print：
      every 100 step 打印 action/goal/progress 三项的 raw、λ_weight、weighted（共 9 个数字）
  □ 额外打印两个梯度比例：
        ratio_g_a = goal_loss_weighted   / max(action_loss_weighted, 1e-12)
        ratio_p_a = progress_loss_weighted / max(action_loss_weighted, 1e-12)
  □ 诊断：
      · ratio_g_a > 5 → λ_g 过大，final-only 梯度压过步级 L2
      · progress_loss_raw 稳定 ≈ 0 → progress 几乎不触发，只有 goal 在驱动
      · action_loss_raw / goal_loss_raw < 0.01 → 即使 λ=1:1，goal 梯度仍占 99%+

□ Phase 2-B1（P1，依据 B0 结果选方案 A 或 B，重训 version2）
  □ 方案 A（首选，代码零改动，仅 CLI）：命中 ratio_g_a > 5 或 ratio_p_a > 5
       → 调 --goal_loss_weight 使训练期 ratio_g_a ≈ 0.5~1.0（action 梯度≈goal 梯度对半）
       → 同时 --progress_loss_weight ≈ goal_loss_weight / 2（给 penalize-away 中等权重）
  □ 方案 B（代码小改，更治本）：P0 显示 L_progress 永远不触发，或方案 A 仍有 10 步超调
       → pointworld/losses.py:212 修 progress_loss：
            relu(end-start).mean()  →  加 bonus 项 - 0.5 * relu(start-end).mean()
       → 新增 horizon-aware 能量正则项（压单步尺度 ×40 膨胀）：
            step_scale_reg = pred_delta_q.norm(dim=-1).square().mean()，λ_reg≈1e-3
  □ 重训 version2（至少 50 epoch 或 10000 step，观察 action_loss_raw / goal_loss_raw 收敛比）

□ Phase 2-B2（P2，验收标准，version2 重跑 Smoke-2 以下 3 条必须全通过）
  □ action/delta_q_pred_l2_last/mean ≈ 0.01 ~ 0.05 rad
       （单步量级回到 GT 0.015 rad 的 ±3×，不再是 0.65 rad）
  □ goal/q_improvement/mean > 0（正向收敛即可，数值不必很大）
  □ goal/q_success_at_0p05/mean > 0（只要 > 0 就说明方向 + 尺度同时对了）

□ Phase 3（P1，独立低优先级死代码修复，任何时候顺手做即可）
  □ pointworld/losses.py:67-71 gripper_channel=True 分支：
      将 dq = delta_q_actions[..., :6] 改为 [..., :-1]（截最后 1 槽，不丢 q7）
  □ 该修对当前 Da=7 纯关节默认路径（gripper_channel=False）无数值影响，仅消除远期 8-slot 的
      丢关节隐患；绝对不要动 eval_action.py 与 losses.py 两处 rollout 的 try/except 顺序
      （当前默认 False 路径是正确的，调换是纯退化 + 异常栈开销）
```