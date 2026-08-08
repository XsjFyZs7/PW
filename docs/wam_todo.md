# P1-A 设计文档（Training-time World Regularization）

## 1. 目标

在不复现 Fast-WAM 的视频生成 / MoT 联合架构的前提下，落地一版更贴近 Fast-WAM 核心结论的策略训练范式：

- 训练期保留 PointWorld 原生 world branch（`dynamics_predictor`）并继续优化其 `world/scene loss`，用于表征塑形（regularization）
- 推理期只走 action-only：`scene_feat0 + robot_feat0 + goal_token -> fusion trunk -> action head`，不做 test-time future imagination
- action branch 严格因果：不直接读取任何 future-conditioned 的 world hidden/token，避免 leakage
- world branch 继续使用数据侧 GT robot trajectory/robot flow（而非 `A_pred`）作为条件，保证 world loss 信号干净稳定
- 先以 `delta_q` 作为动作空间（避免 IK），并明确不引入 safety shield，先验证模型原本能力

***

## 2. 设计背景与演进逻辑

机器人策略学习的一个关键张力在于：预训练表征（尤其是 world-model 类预训练）的主体参数通常集中在动力学解码器一侧，而策略部署路径只需要从当前观测映射到动作。如果训练期不能有效驱动世界建模主体参与表征学习，相当于浪费了预训练继承下来的绝大部分知识容量。

PointWorld 原生预训练中，`dynamics_predictor` 占总参数约 76%，正是物理/几何知识的主要承载者。围绕这一事实，策略训练需要回答三个问题：

1. **推理链路能否只跑 action-only**：即从 `scene(t=0) + robot(t=0) + goal` 直接出动作，不做 test-time future imagination，避免部署期引入额外延迟与因果矛盾。
2. **训练期如何充分利用 76% 的 world 主体参数**：不能把 dynamics_predictor 冻住当摆设，需要让它继续参与梯度更新，但又不能破坏其预训练知识。
3. **因果性如何保证**：action 决策层绝对不能读取任何 future-conditioned 的激活，否则训练期靠 GT future 走捷径，推理期立刻掉点。

P1-A 即围绕以上三条原则确立的完整训练范式，其核心是把 world modeling 重新定位为训练期的表征塑形信号，而不是推理期必须显式生成未来。

***

## 3. P1-A 的核心思想

P1-A 将 PointWorld 的 world modeling 重新定位为训练期的表征塑形信号，而不是推理期必须显式生成未来。

- 训练期：同一份 batch 同时跑两条分支
  - action branch：只使用当前可得 token（`scene_feat0 + robot_feat0 + goal_token`）预测动作并优化 `action/goal/progress loss`
  - world branch：沿用 PointWorld 原生输入（含 GT robot trajectory/robot flow），优化 `world/scene loss`
- 共享方式：共享前端表征（scene/robot encoding），并在 action tokens 后固定加入一个小的 `fusion trunk`，用于承接来自 world loss 的间接表征塑形
- 推理期：只保留 action branch（action-only），完全不跑 world branch

这样做的结果是：

- action branch 的 train/test 输入分布保持一致（都是 t=0 条件）
- world loss 提供更强的表征约束，避免策略训练把共享表征带偏，同时充分“点亮” PointWorld 预训练主体参数

***

## 4. 关键设计理由（因果性与 train/test 一致性）

### 4.1 为什么不直接用 dynamics hidden 作为 action 一级输入

PointWorld 原生 `dynamics_predictor` 的输入包含完整时序的 robot 条件：

- `scene_feat0`
- `robot_feat_seq`（完整时序）
- `robot_coord_seq`（完整时序）

对应其任务定义：

$
F\_\theta(s\_t, a\_{t:t+H-1}) \rightarrow s\_{t+1:t+H}
$

因此 `dynamics_predictor` 内部产生的 hidden（包括 `padded_scene_feat`）是 **future-action/trajectory-conditioned** 的。

如果把这类 hidden 直接拼到 action branch 的条件输入里，会形成结构性矛盾：

$
\text{predict action} \Rightarrow \text{need dyn hidden}
$
$
\text{need dyn hidden} \Rightarrow \text{need future action}
$

这会导致：

- 训练期可以通过 GT future 条件“走捷径”
- 推理期拿不到 future 条件，产生严重的 train/test mismatch（甚至表现为 leakage）

P1-A 的原则是：action branch 始终只看 t=0 可得信息，不直接读取任何 future-conditioned 激活。

### 4.2 为什么 world branch 不用 `A_pred` 在线生成 robot flow

P1-A 中的 world branch 是训练期 regularizer（不进入推理链路），其目标是提供稳定、干净的 world/scene loss 信号。

因此 world branch 的 robot 条件固定来自数据侧 GT 轨迹（GT `joint_positions/gripper_pose` 等经 robot sampler 得到的 robot flow/robot features），而不是由 `A_pred` rollout 得到。

原因是：

- 早期 `A_pred` 误差大，rollout 会产生明显分布漂移，使 world loss 变成噪声很大的自举目标
- world loss 作为 regularization 更需要“对物理/几何的干净监督”，而不是把 policy 误差混进来
- 一旦引入 `A_pred -> rollout -> robot flow -> world forward`，工程复杂度和训练不稳定性会显著上升，路线更接近 proposal/refine（v2）而非 P1

### 4.3 这样是否会引入 train/test mismatch

会，但 mismatch 发生在 world branch：

- 训练期 world branch 使用 GT trajectory 条件
- 推理期 world branch 不运行（action-only），因此该 mismatch 不会直接出现在部署路径里

真正必须对齐 train/test 分布的是 action branch：其输入始终是 `scene(t0) + robot(t0) + goal`，训练和推理一致。

如果未来要让 world branch 在推理期参与决策（例如 world-conditioned refinement），则需要显式引入 `A_pred` 闭环并用 mixture/scheduled sampling 等方式对齐分布；那将不再是 P1-A 的范围。

***

## 5. World branch 的训练信号（P1-A 如何利用 dynamics\_predictor）

P1-A 不把 world hidden 当作 action 输入，而是让 `dynamics_predictor` 继续做它原生擅长的 world 任务，并将其 loss 作为表征塑形信号。

- world branch forward：沿用 PointWorld 原生输入与输出（预测 `scene flow` 与 `log_var`）
- world branch loss：继续优化 PointWorld 原生的 `world/scene loss`

### 5.1 为什么 `fusion trunk` 设为必做

`fusion trunk` 在 P1-A 中不直接接收 `L_world` 的梯度，但它仍然是必要的 action-side 适配层：

- `L_world` 会通过共享 encoder 改变 `scene_feat0/robot_feat0` 的分布，使其更偏向 world-friendly representation
- `fusion trunk` 负责把这类被 world loss 塑形后的 tokens 重新组织成更利于 action head 读取的 control-friendly representation
- 它同时承担 scene / robot(t0) / goal 的显式 token 融合，降低 action head 一边做 flow-matching 一边做条件融合的负担
- 它保持 action-only，因此 `L_world` 不会直接更新 action 决策层，训练更稳

可选诊断项（不进入 action 输入）：

- 可以额外记录 `padded_scene_feat` 的统计（例如均值/方差/范数）用于排查数值问题

***

## 6. 模块图

```mermaid
flowchart TD
  A["输入 batch<br/>scene_flows/scene_features/scene_exists<br/>robot_flows/robot_features/robot_exists<br/>goal_gripper_pose"] --> B["共享前端编码<br/>scene_feature_encoder + robot_proj + time_embed"]

  B --> C["scene_feat0<br/>(B,Ns,C)"]
  B --> D["robot_feat_seq<br/>(B,T,Nr,C)"]

  C --> E["Action 条件构造<br/>scene + robot(t0) + goal"]
  D --> E
  E --> F["fusion trunk<br/>action-only adapter"]
  F --> G["Action head<br/>flow-matching"]
  G --> H["action/goal/progress loss"]

  C --> W["World branch (train only)"]
  D --> W
  W --> X["dynamics_predictor"]
  X --> Y["world/scene loss"]
```

***

## 7. 训练 / 推理流程图

```mermaid
flowchart LR
  subgraph Train["Train"]
    direction LR
    T0["前端编码<br/>scene_feat0 / robot_feat_seq"] --> TA["action branch<br/>scene(t0) + robot(t0) + goal"] --> TL["L_action + L_goal + L_progress"] --> TT["L_total"]
    T0 --> TW["world branch<br/>(GT trajectory conditioned)"] --> TWL["L_world"] --> TT
  end

  subgraph Infer["Inference"]
    direction LR
    I0["前端编码<br/>scene(t0) / robot(t0)"] --> IA["action branch"] --> IY["A_pred"]
  end
```

***

## 8. 张量 shape 设计（P1-A）

记号约定：

- `B`：batch size
- `T`：PointWorld world horizon（原始 world branch 使用的时间长度）
- `H`：action horizon（action chunk 长度）
- `N_s`：scene tokens 数量
- `N_r`：robot tokens 数量
- `C`：`predictor_dim`
- `Da`：动作维度（`delta_q`/`delta_ee` 通常为 7）

### 8.1 共享前端编码输出

- `scene_feat0`: `(B, N_s, C)`
- `robot_feat_seq`: `(B, T, N_r, C)`
- `current_robot_feat = robot_feat_seq[:, 0]`: `(B, N_r, C)`

### 8.2 Action branch 条件 tokens

- `goal_token`: `(B, 1, C)`
- `action_condition_tokens = [scene_feat0, current_robot_feat, goal_token]`（沿 token 维拼接）
  - shape: `(B, N_s + N_r + 1, C)`

`fusion trunk` 为必做模块：

- `fused_tokens = fusion_trunk(action_condition_tokens)`
  - shape: `(B, N_s + N_r + 1, C)`

### 8.3 Action branch 输出

- `a_pred`: `(B, H, Da)`

其中：

- `Da = 7` 时，动作可解释为 `[Δq_1..Δq_7]` 或 `[Δx, Δy, Δz, Δrx, Δry, Δrz, gripper]`（取决于 `action_target` 定义）

### 8.4 World branch 输出（train only）

沿用 PointWorld 原生 world branch：

- `pred_scene_flow`: `(B, T, N_s, 3)`
- `log_var`: `(B, T, N_s, 1)`

注意：P1-A 中不会将 world branch 的任何 future-conditioned hidden/token 作为 action branch 的输入。

***

## 9. Loss 设计（P1-A）

### 9.1 总损失

P1-A 的训练期总损失由两部分组成：

- action branch：`action/goal/progress`
- world branch：`world/scene`（regularization）

推荐定义为：

$
\mathcal{L}\_{total}
====================

\lambda\_a,\mathcal{L}_{action}
\+
\lambda\_g,\mathcal{L}_{goal}
\+
\lambda\_p,\mathcal{L}_{progress}
\+
\lambda\_w,\mathcal{L}_{world}
$

推荐初值（可作为起点）：

- `λ_a = 1.0`
- `λ_g = 0.5`
- `λ_p = 0.2`
- `λ_w = 0.1`（建议先小，再做 ablation）

### 9.2 为什么 world loss 不使用 `A_pred` 闭环条件

`\mathcal{L}_{world}` 作为 regularization，优先追求监督信号的稳定与干净：

- world branch 的 robot 条件来自数据侧 GT trajectory（GT joints/pose 经 robot sampler 得到的 robot flows/features）
- 不使用 `A_pred -> rollout -> robot flow`，避免早期 policy 误差导致 world loss 变成高噪声自举目标

### 9.3 这是否造成 train/test mismatch

会产生 mismatch，但 mismatch 位于 world branch：

- 训练期：world branch 使用 GT 条件并被优化
- 推理期：world branch 不运行（action-only）

因此 P1-A 更关注 action branch 的一致性：action branch 训练/推理输入始终是 `scene(t0) + robot(t0) + goal`。

如果未来需要让 world branch 在推理期参与决策（world-conditioned policy），则需要显式引入 `A_pred` 闭环并对齐分布，这不属于 P1-A 的范围。

***

## 10. 为什么仍推荐先做 `delta_q` 版本（P1-A）

在 P1-A 中，world branch 使用的是数据侧 GT robot trajectory，因此 action 空间的选择不会影响 world branch 输入。

推荐优先做 `delta_q` 的原因主要来自 action branch 的可实现性与稳定性：

### 10.1 避免 IK，引入更少几何不一致

如果 action head 输出 `delta_ee`，在很多真实机械臂设置中需要：

- 将末端增量轨迹转换为关节轨迹（IK），否则很难做一致的 rollout/约束

而 `delta_q` 可以直接累计得到 `q_{0:H}`，更稳定、更可控。

### 10.2 与未来升级路线兼容

即使 P1-A 当前不做 world-conditioned refinement，后续若升级到：

- `A_pred` 闭环生成 robot flow
- 或 proposal/refine 类 world-conditioned policy

`delta_q` 也能最自然地支撑 “动作 -> 关节轨迹 -> robot geometry/flow” 的闭环接口。

***

## 11. 工程实施阶段划分

### 阶段一：建立 P1-A 标准训练闭环

这一阶段目标是把 P1-A 的全部结构性约束落到代码里，确立一个可稳定收敛、因果干净、推理轻量的标准训练范式。

- **因果性底座**：固定 action branch 输入严格为 `scene(t0) + robot(t0) + goal`，绝不读取任何 future 激活
- **world branch 开启**：训练期始终运行 PointWorld 原生 world 路径，优化 `world/scene loss`
- **损失权重独立**：总损失中单独配置 `λ_w L_world`，与 action/goal/progress 权重解耦
- **GT 条件不动**：world branch 始终使用数据侧 GT robot trajectory/robot flow 生成条件，绝不回灌 `A_pred`
- **FusionTrunk 落地**：在 action condition tokens 后固定接入 2-4 层的 action-only 融合适配器
- **分组学习率强制执行**：所有参数至少拆分为三组，分别配置不同学习率
- **阶段式解冻**：先只训练 action 组完成 warm start，再逐步打开 shared encoder 组与 world 组，全程保持 `λ_w` 较小

参数组配置如下：

| 参数组              | 典型模块                                                      | 主要受哪些 loss 影响                              | 推荐 lr 大小关系 |
| ---------------- | --------------------------------------------------------- | ------------------------------------------ | ---------- |
| action 组         | `fusion trunk`、`action head`、`goal_encoder`                | `L_action`、`L_goal`、`L_progress`           | 最大         |
| shared encoder 组 | `scene_feature_encoder` 中可训练投影层、`robot_proj`、`time_embed`、`robot_type_emb` | `L_action`、`L_goal`、`L_progress`、`L_world` | 中等         |
| world 组          | `dynamics_predictor`                                      | `L_world`                                  | 最小         |

约束相对大小关系：

- `lr_action > lr_encoder > lr_world`
- 推荐起点 `10 : 3 : 1`，在此附近做小范围超参搜索即可

分组学习率的设计意图：

- 让 action 分支快速适配被 `L_world` 塑形后的 encoder features
- 降低 `L_world` 与 `L_action` 在共享表征上的梯度冲突
- 避免大体量 `dynamics_predictor` 更新过猛而破坏预训练知识

### 阶段二：超参调优与稳定性收敛

- 针对 `λ_w` 扫点：建议覆盖 0.05 / 0.1 / 0.2 三个档位
- 针对 learning-rate ratio 扫点：在 `action:encoder:world = 10:3:1` 附近做 ±2 倍范围搜索
- 针对解冻节奏调优：确认 `unfreeze_encoder_after_steps` 与 `unfreeze_world_after_steps` 的合理设置，必要时验证 partial unfreeze（仅解冻 `robot_proj/time_embed` 或解冻 `dynamics_predictor` 的部分层）

***

## 12. 设计优势总结

### 12.1 预训练知识继承充分

PointWorld 预训练中，`dynamics_predictor` 承载了约 76% 的参数量，是物理/几何动力学知识的主要容器。P1-A 在训练期始终驱动 `dynamics_predictor` 继续完成原生 world 任务，让这部分参数持续参与表征学习而非冻结闲置，预训练知识不会被浪费。

### 12.2 与 world-model co-training 文献结论一致

P1-A 的核心定位——训练期用 world loss 塑形 world representation，推理期不做未来生成、只走 action-only——与 Fast-WAM 等工作的核心结论（co-training 带来表征收益，test-time imagination 非必需）方向一致，属于被广泛验证有效的策略建模范式。

### 12.3 因果性干净、部署代价极低

- action branch 输入严格限定于 t=0 可得信息，训练/推理输入分布完全一致，不存在结构性 leakage 或 train/test mismatch 风险
- world branch 完全不进入推理路径，部署端无需承担 76% 参数的额外 latency
- 策略可直接闭环部署，无需任何 test-time rollout 或 refinement 步骤

***

## 13. 方案定位

P1-A 是本项目策略训练的标准范式，覆盖了从预训练继承到部署闭环的全部关键设计决策：

- 轻量可靠：proposal/refine 两阶段方案需要在推理期额外跑 world-conditioned refinement，工程复杂度与不稳定性显著更高；P1-A 单阶段 action-only 路径天然规避此类问题
- 表征约束充分：纯 action-only 训练缺少 world loss 提供的几何/物理正则，共享表征容易被策略梯度带偏；P1-A 通过必做的 `fusion trunk` 把 world-shaped features 稳定转成 control-friendly features，泛化性与收敛稳定性均有保障
- 优化结构合理：joint train 全参数加单一学习率会让 action 适配、共享表征更新与 world 主体微调三者的梯度互相干扰；P1-A 明确拆分参数组并配置差异化学习率，是稳定收敛的必要前提

P1-A 验证达标后，后续可在此基础上探索扩展方向（如闭环 `A_pred` 条件的 world branch、proposal/refine 风格的 world-conditioned refinement 等）；但在扩展之前，P1-A 本身是必须先站稳的标准基线。

***

## 14. 一句话总结

P1-A 的本质是：训练时继续让 PointWorld 做它擅长的 world modeling（`L_world`），把 world loss 当作表征正则；推理时保持 action-only（`scene(t0)+robot(t0)+goal -> action`），从而在不引入 test-time future imagination 的前提下，更充分利用 PointWorld 的预训练知识。

***

## 15. P1-A 代码修改清单

下表基于对 `pointworld/base.py`、`pointworld/losses.py`、`training/trainer.py`、`arguments.py`、`pointworld/pi_action_head.py` 等核心文件的分析，列出对齐 P1-A 设计文档所需的全部代码改动。

记号说明：
- 交付状态：`未开始` / `进行中` / `待验证` / `已完成`
- 优先级：P0（必做，不做则无法称为 P1-A）/ P1（强烈建议）/ P2（诊断/优化项）

| # | 优先级 | 代码位置 | 修改/新增 | 预期功能 | 为什么要改（对齐 P1-A 条款） | 交付状态 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | P0 | `pointworld/base.py` | 新增 `FusionTrunk` 类（2-4 层 Transformer Encoder 或等价结构） | 输入 `(B, N_tokens, C)` 的 condition tokens，输出同 shape 的 fused tokens，不引入任何 future 条件 | P1-A §5.1 / §8.2 明确 fusion trunk 为必做项：承接 world-shaped 的 `scene_feat0/robot_feat0/goal_token`，重组为 control-friendly 表征后再喂给 action head；同时作为 action-only 适配层隔离 world loss 对决策层的直接拉扯 | 未开始 |
| 2 | P0 | `pointworld/base.py:BaseModel.__init__` | 修改：在启用 action head 时初始化 `self.fusion_trunk`；新增对应 CLI 参数读取（层数、隐藏维度等） | FusionTrunk 成为 action 路径的固定组成部分 | P1-A §11「在 action condition tokens 后固定加入一个小的 fusion trunk（2-4 层）」；需保证 checkpoint 兼容性（仅当 enable_action_head 时创建） | 未开始 |
| 3 | P0 | `pointworld/base.py:BaseModel._build_action_condition_tokens` 或 `_maybe_run_action_head` | 修改：拼接 condition tokens 后，先过 `fusion_trunk(tokens, mask)` 再传给 action head | 数据流从 `scene+robot+goal -> action_head` 变为 `scene+robot+goal -> fusion_trunk -> action_head` | P1-A §8.2 公式 `fused_tokens = fusion_trunk(action_condition_tokens)` 是标准路径；当前版本直接跳过该步，表征适配能力不足 | 未开始 |
| 4 | P0 | `arguments.py` | 新增 CLI 参数：`world_loss_weight`（λ_w，默认 0.1）、`enable_fusion_trunk`、`fusion_trunk_num_layers`、`fusion_trunk_num_heads`、`lr_action_ratio`、`lr_encoder_ratio`、`lr_world_ratio`、`action_warmup_steps`、`unfreeze_encoder_after_steps`、`unfreeze_world_after_steps` 等 | 暴露 P1-A 特有的超参 | P1-A §9.1 推荐 λ_w=0.1；§11 要求分组 lr 比例、阶段式解冻；这些超参必须可配置以便 ablation | 未开始 |
| 5 | P0 | `pointworld/losses.py:internal_loss_fn` | 修改：scene loss 乘上独立权重 `world_loss_weight`（λ_w）而非仅由 `train_scene_loss` 开关控制；在 log_dict 中分别记录 `scene_loss_raw` / `scene_loss_weighted` | `L_total = λ_a L_a + λ_g L_g + λ_p L_p + λ_w L_world` 权重可分 | P1-A §9 总损失公式明确要求 world loss 拥有独立 λ_w 系数；各损失项需解耦以便分别调参与监控 | 未开始 |
| 6 | P0 | `training/trainer.py:Trainer._create_optimizer` | 修改：将参数分为三组——(a) action 组：`fusion_trunk + action_head + goal_encoder`；(b) shared encoder 组：`scene_feature_encoder` 可训练层 + `robot_proj` + `time_embed` + `robot_type_emb`；(c) world 组：`dynamics_predictor`；按 `lr_*_ratio * base_lr` 分配不同学习率 | 实现 `lr_action > lr_encoder > lr_world` 的分组学习率（推荐 10:3:1 起点） | P1-A §11 明确分组学习率为必做项：防止大体量 dynamics_predictor 破坏预训练知识、降低 L_world 与 L_action 的梯度冲突、让 action 侧快速适配塑形后的表征；当前实现是单一 lr 一把梭 | 未开始 |
| 7 | P0 | `training/trainer.py:Trainer.train` | 修改：在循环内根据 `curr_steps` 分阶段解冻——(1) warm start 只训练 action 组；(2) `>= unfreeze_encoder_after_steps` 打开 encoder 组；(3) `>= unfreeze_world_after_steps` 再打开 world 组；每阶段同步调整 param_groups | 训练顺序：先 action warm → 再共享编码器 → 最后 world 主体 | P1-A §11 标准解冻流程：初期 action 分支尚未收敛时，共享编码器与 world 主体若同步接收梯度会严重干扰学习动力学；分阶段解冻是稳定收敛的结构性保证 | 未开始 |
| 8 | P1 | `pointworld/losses.py:_compute_goal_progress_losses` | 修改：扩展对 `delta_q` 动作空间的支持——通过 `joint_positions` 累积 q_{0:H} 并投影到 EE，或至少对 action_target=delta_q 时提供降级（例如直接在 joint space 定义 goal/progress）；对未知 action_target 给出清晰报错 | `delta_q` 模式下也能计算 `L_goal` 与 `L_progress` | P1-A §10 明确推荐先做 delta_q 版本；当前 `_compute_goal_progress_losses` 只接受 `delta_ee_actions_for_loss`，且 `_maybe_run_action_head` 中 `need_action_rollout_loss` 硬编码了 `self.action_target == "delta_ee"`，会让 delta_q 路线丢失两项关键 loss | 未开始 |
| 9 | P1 | `pointworld/base.py:BaseModel._maybe_run_action_head` 中 `need_action_rollout_loss` 判定 | 修改：解除对 `action_target == "delta_ee"` 的硬绑定，同时确保 `delta_q_actions_for_loss` 被正确存入 outputs 供 losses.py 使用 | delta_q 路线也能走 rollout loss | 与第 8 条联动，当前逻辑把 delta_q 直接挡在 goal/progress loss 之外 | 未开始 |
| 10 | P1 | `arguments.py` 参数校验 | 修改：(1) 解除 `--goal_conditioned_action && action_target != delta_ee` 的互斥报错；(2) 默认 `action_target` 可考虑改为 `delta_q`（文档推荐优先）；(3) 加入 fusion_trunk、分组 lr、world_loss_weight 的合法性校验 | 参数组合与 P1-A 默认推荐一致 | 当前 `arguments.py:352` 有硬性限制 `goal_conditioned_action` 仅支持 `delta_ee`，与 P1-A §10 推荐先做 delta_q 相矛盾 | 未开始 |
| 11 | P1 | `pointworld/base.py:BaseModel.forward` | 修改：新增推理期开关（例如 `run_world_branch=training or compute_confidence=True`），在纯 action 推理时跳过 `dynamics_predictor` 调用，避免 test-time 运行约占 76% 参数的 world 主体 | 推理期只走 action-only（P1-A §3 / §7），显著降低 latency | P1-A §12.3 强调推理轻量；当前 forward 无论训练/推理始终跑 `dynamics_predictor`，与 action-only 目标不符；但需保留向后兼容：confidence 输出依赖 world log_var，默认对 eval 仍可开启以便统一 metrics | 未开始 |
| 12 | P1 | `pointworld/base.py` 或 `pointworld/pi_action_head.py` | 新增：可选记录 `padded_scene_feat` 统计（均值/方差/范数）到 outputs，仅训练期用于诊断，不进入 action 输入 | 监控 world-shaped 表征的数值健康度 | P1-A §5.1 末尾可选诊断项建议；有助于排查 fusion trunk 输入是否因 L_world 塑形过度收缩/爆炸 | 未开始 |
| 13 | P1 | `training/trainer.py` logging 部分 | 修改：分别记录 `lr_action`、`lr_encoder`、`lr_world` 三个学习率；分别记录 `loss_action_weighted`、`loss_goal_weighted`、`loss_progress_weighted`、`loss_world_weighted` / `loss_world_raw` | 便于快速诊断分组优化是否如预期生效 | 当前只 log `optimizer.param_groups[0]['lr']`，分组后完全不可见；world loss 也需要分别记录加权前后以便调 λ_w | 未开始 |
| 14 | P1 | `tests/test_pi_action_head.py` | 新增：(1) `FusionTrunk` 形状/掩码测试；(2) delta_q 下 goal/progress loss 的单元测试；(3) 分组学习率 param_groups 构造正确性测试 | 防止核心改动引入回归 | 现有测试覆盖了 action head 本身，但对 fusion trunk、delta_q goal loss、分组 optimizer 均无覆盖 | 未开始 |
| 15 | P2 | `pointworld/checkpoint_contract.py` 与 `training/checkpointing.py` | 修改：在 checkpoint contract 中登记 fusion_trunk 等新模块名；确保从旧 PointWorld ckpt 加载时能正确 missing_keys，并在 resume 时不报错 | 加载原生预训练权重做 P1-A fine-tune 时平滑 | 当前 contract 未考虑 fusion_trunk，新加模块在 strict=False 时可能被静默跳过但没记录，导致后续复现风险 | 未开始 |
| 16 | P2 | `eval_action.py`（新增） + `eval_action.sh`（新增） | 新增：独立 P1-A 动作/目标评估脚本对，同 batch 同时跑 `world+action` 与 `action-only` 两次 forward，输出成对指标与 Δ 差量（不侵入原有 world-flow 评估管线 `eval.py / evaluation/tester.py`） | 验证 P1-A 核心宣称：「推理期不跑 world 也能拿到强策略」；同时保留 `eval.py` 作为 world-side 点云/不确定性质量评估的专用链路，避免 action 指标与 world confidence 过滤逻辑互相污染 | 旧方案“修改 tester/eval”会把 action-side rollout、joint/EE success-rate 等控制指标，与 `scene_filter_mask / confidence / domain pairs` 这类 world-side 评估细节强耦合，后续维护成本高；独立脚本更符合 P1-A “action-only 部署路径 + world-only 训练期正则”的双轨架构，也便于在部署前单独跑「action-only smoke eval」 | 未开始 |

#### Todo#16 补充表 1：`eval_action.py / eval_action.sh` 文件职责（独立双脚本方案）

| 文件 | 运行入口 | 输入 | 输出 | 负责什么 | 明确不做什么 |
| --- | --- | --- | --- | --- | --- |
| `eval_action.py` | `python3 eval_action.py ...` | ① `--model_path` P1-A ckpt；② `--data_dirs` WDS shard；③ `--domains`；④ `--eval_action_only_mode={world_action,action_only,both}`；⑤ goal/action 相关参数（`action_target`, `action_horizon` 等） | `eval_action_logs/<timestamp>-<exp>/metrics_action.json`；可选 `trajectories_action.npz`（per-sample rollout 结果） | ① 复用 `BaseModel.forward(..., run_world_branch=True/False)` 两次 forward 对齐同 batch；② 计算动作保真度 / goal-distance / success-rate / world-branch-skipped 副作用 Δ；③ 成对写 `world+action` vs `action-only` 指标；④ 调用 `parse_args()` 保证 CLI 与 train 侧命名一致 | 不做 world-side scene-flow EPE / moved-static 分解 / confidence mask 过滤 / 可视化（这些留给原 `eval.py + evaluation/tester.py`） |
| `eval_action.sh` | `bash eval_action.sh` | 环境变量（`DATA_DIR, CKPT, EXP_NAME`） + 固定 P1-A 参数（域、动作空间、lr 模式无需再关心） | 同上；额外把 stdout/stderr 捕获到 `eval_action_logs/.../run.log` | ① 把「本地路径（droid test shard、large-droid+behavior 或 P1-A 新训 ckpt）」封装；② 暴露 `MODE=both` 默认、`action_only/world_action` 快速切换；③ 固定 `WANDB_MODE=disabled` + 单卡，保证离线可重放 | 不新增超参；不承担 resume / 多 DDP 并行（eval_action 初始设计为单卡推理） |

#### Todo#16 补充表 2：`eval_action.py` 推荐 CLI 参数（默认对齐本 repo 既有命名习惯）

| 参数名 | 默认值 | 取值空间 | 作用 |
| --- | --- | --- | --- |
| `--eval_action_only_mode` | `both` | `world_action / action_only / both` | `world_action` 等价于原 full forward；`action_only` 强制 `run_world_branch=False`；`both` 在同一 batch 顺序跑两次并输出 Δ |
| `--eval_action_num_batches` | `-1` | `>=0`（-1 表示跑满 split） | 限制 eval 批数，用于 smoke eval（一般用 10-50 batches 先过） |
| `--eval_action_target_space` | `auto` | `auto / delta_q / delta_ee` | `auto` 默认取 `args.action_target`；显式指定时可覆盖输出表中 joint vs EE 指标的计算主空间 |
| `--eval_action_success_q_thresh` | `0.02,0.05` | 逗号分隔 float（单位 rad） | joint-space success 阈值；例如 `0.02` 对应约 1.15°/关节 mean |
| `--eval_action_success_ee_pos_thresh` | `0.02,0.05` | 逗号分隔 float（单位 m） | EE-space position success 阈值：2cm / 5cm |
| `--eval_action_success_ee_rot_thresh` | `0.05,0.1` | 逗号分隔 float（单位 rad） | EE-space rotation success 阈值：≈2.9° / 5.7° |
| `--eval_action_write_npz` | `false` | `true/false` | 是否 dump per-sample `q0/qf/q_goal/ee0/eef/ee_goal`（用于后续画 cumulative success 曲线或人工审查 bad cases） |
| `--eval_action_metrics_prefix` | `` | string | 给 metrics.json 所有 key 前统一加前缀；用于同一 run 内多次调用不同 mode 不冲突（内部一般自动根据 mode 拼 `w/` `ao/` `delta_ao_minus_world/`，无需手动设） |

#### Todo#16 补充表 3：action-only 阶段推荐指标（与 P1-A 文档条款对齐，全部可在 `run_world_branch=False` 下计算）

| 层级 | 指标 key（在 `metrics_action.json` 中的相对路径） | 计算口径 | 对应 P1-A 宣称 / 条款 | 若退化优先排查方向 |
| --- | --- | --- | --- | --- |
| (1) 动作保真 | `ao/action/delta_q_pred_l2` | denormalized `pred_delta_q` vs `build_delta_q_action_targets()`；对 `Da` + 时间 `H_a` 平均 | 验证 action-head / fusion trunk 学到基础映射（不依赖 world branch） | action_target 构建、norm_stats denormalize、`fusion_trunk_num_layers/heads` 是否被正确应用 |
| (1) 动作保真（chunk 终点） | `ao/action/delta_q_pred_l2_last` | 只取 `h=H_a-1` 这一步的 joint delta L2 均值 | P1-A §10 chunk-control：落地时常用最后一步做闭环重规划，比“全 chunk 平均”更贴近部署 | action_horizon 与数据 `T_joint` 对齐、`chunk_target_step` 选点是否合理 |
| (1) EE 动作保真（兼容 delta_ee 路线） | `ao/action/delta_ee_pred_xyz_l2` / `ao/action/delta_ee_pred_rot_l2` | xyz 直接 L2；rot 用 `|Δrotvec|` | P1-A §8 兼容旧路线 | EE norm stats、`current_pose/goal_pose` shape（必须 (B,7)） |
| (2) joint-space goal | `ao/goal/q_start_err`、`ao/goal/q_final_err`、`ao/goal/q_improvement` | `start=||q0-q_goal||_2`、`final=||qf_hat-q_goal||_2`、`improve=start-final` | P1-A §3 “推理期不跑 world 也能拿到强策略”的主证据：goal-conditioned 下 action-only rollout 是否确实朝目标逼近 | `_rollout_terminal_delta_q_joints` 是否与训练 loss 口径一致、`q_goal=joints[:,chunk_target_step,:]` 是否符合任务 |
| (2) joint-space success | `ao/goal/q_success_at_0p02`、`ao/goal/q_success_at_0p05` | `1(q_final_err <= thresh)` 的 batch 平均 | 最终汇报用的可二值化主指标（配合 EE 指标双保险） | 同上 + success 阈值是否过严 / 任务本身是否可达 |
| (2) EE-space goal（delta_ee 或 fallback） | `ao/goal/ee_final_pos_dist`、`ao/goal/ee_success_pos_0p02`、`ao/goal/ee_success_rot_0p05`、`ao/goal/ee_pos_improvement` | rollout `delta_ee_actions` 得到 `ee_hat_final`，再跟 `goal_gripper_pose` 比较 | P1-A §4.2/9 “不闭环 A_pred 仍可用 goal 做监督”的最终落地证明 | `right_gripper_pose[:,0]` 是否真为起始 pose、`goal_gripper_pose` 是否 (B,7) 无时间维残留 |
| (3) world-branch 副作用 Δ（`both` 模式必出，其他模式可选） | `delta_ao_minus_world/goal/q_final_err_diff`、`delta_ao_minus_world/goal/q_success_at_0p02_diff` | `metric_ao - metric_world_action`（负号表示 action-only 比 full 更好，正号更差） | 直接量化“关闭 world branch 对策略指标到底影响多少”，验证 P1-A §3/§12 的核心宣称 | 若 diff 明显正向（>2σ）：检查 action-only 是否真的 `run_world_branch=False`；检查 fused_tokens 是否被 world-hidden 非法回流 |
| (3) meta 自检 | `meta/ao_world_ran_rate`、`meta/ao_world_skipped_confidence_rate` | `ao` forward 中 `_world_branch_ran.mean()` / `_world_branch_skipped_for_confidence.mean()` | 防止实现 bug：action-only 仍偷偷跑了 world（P1-A §4.1 causality 底线）；或确认 confidence fallback 是否按预期走了“全 1 填充” | 若 `ao_world_ran_rate > 1e-6`：说明 `run_world_branch=False` 没贯穿 `confidence`/`log_var` 分支，需回查 `base.py:forward` |
| (3) world 一致性（仅 world+action 分支填充） | `w/world/epe_mean`、`w/world/confidence_mean` | 原 world 指标的“轻量镜像”，不需要 scene_filter_mask 过滤，只作为本次 eval 是否健康的 sanity check | 保证 `both` 模式下 full forward 本身仍处在合理数值区间；如果 `epe_mean` 爆炸则 action 指标也不可信 | norm_stats、`compute_confidence` 开关、点云 `scene_exists` 掩码是否对齐 |

#### Todo#16 补充表 4：最小验收命令（对应本仓库本地路径，可直接抄进 `eval_action.sh` 模板）

| 验收场景 | eval_action.sh 内部执行命令（核心片段） | 预期 `metrics_action.json` 中必须出现的键 | 通过标准（建议） |
| --- | --- | --- | --- |
| Smoke-1：`world+action` 健康度快速过 | `python3 eval_action.py --eval_action_only_mode=world_action --domains=droid --data_dirs=/home/datasets/FrankaNav/Tests/droid_wds_ep_00152_back_side --model_path=/home/models/PointWorld/PointWorld_models/large-droid/model-best.pt --enable_action_head=true --goal_conditioned_action=true --action_target=delta_q --eval_action_num_batches=10` | `w/action/delta_q_pred_l2_last`、`w/goal/q_final_err`、`w/world/epe_mean` | (1) 所有值 finite；(2) `delta_q_pred_l2_last` 不离谱（通常在 1e-3 ~ 1e-1 rad 量级均属初训正常） |
| Smoke-2：`action-only` 核心路线（P1-A 默认推理路径） | 同上，把 `--eval_action_only_mode=action_only` | `ao/action/delta_q_pred_l2_last`、`ao/goal/q_start_err`、`ao/goal/q_final_err`、`ao/goal/q_success_at_0p02`、`meta/ao_world_ran_rate` | (1) `ao_world_ran_rate < 1e-6`；(2) `q_improvement > 0`（至少在统计均值上朝目标走）；(3) 无 NaN |
| Smoke-3：`both`（最推荐做正式诊断） | `python3 eval_action.py --eval_action_only_mode=both --eval_action_num_batches=50 --eval_action_write_npz=false ...（其余同 Smoke-1）` | 除 w/ + ao/ 全套外，额外必须有 `delta_ao_minus_world/goal/q_final_err_diff`、`delta_ao_minus_world/goal/q_success_at_0p02_diff` | (1) `|q_final_err_diff|` 与 `|q_success_diff|` 显著小于指标本身波动（可通过 std_err 判断）；(2) 如果 diff 呈现“action-only ≈ world+action 甚至略胜（更稳）”，则 P1-A 核心宣称在本数据上成立 |
| 正式 Baseline（对照 P1-A 新训 vs 旧 ckpt） | `MODE=both && EVAL_NUM_BATCHES=-1 && MODEL_PATH=train_logs/<p1a_exp>/model-last.pt` | 全部三层指标 + Δ | 最终写进 P1-A 实验表格的 4 列：`w/q_success`、`ao/q_success`、`Δsuccess`、`Δfinal_err`（如有 EE 指标再补 EE 对应 4 列） |

> Todo#16 与第 11 条（推理期 `run_world_branch` 开关）是强依赖：**只有先在 `BaseModel.forward` 中落地 `run_world_branch=True/False/both` 语义与 `_world_branch_ran / _world_branch_skipped_for_confidence` 标记（即完成第 11 条），eval_action.py 的“成对两次 forward + meta 自检”才能拿到干净信号。**

### 15.1 依赖关系（建议实施顺序）

```
第 4 步（arguments 加参数）→ 第 1-3 步（fusion trunk 代码）→ 第 5 步（λ_w 权重）
                                                          ↘
第 6-7 步（分组 lr + 阶段解冻）→ 第 13 步（logging）      → 统一联调 → 第 14 步（单元测试）
                                                          ↗
第 8-10 步（delta_q goal/progress）

第 11 步（推理开关 run_world_branch） → 第 16 步（eval_action.py + eval_action.sh 独立评估）
第 12 步 / 第 15 步（诊断、ckpt 合约）与其他 P2 项可并行穿插
```

### 15.2 里程碑式实施闭环（先站稳 P1-A 再精调）

1. **里程碑 M1**：完成第 1-2-3 项（fusion trunk 从定义到接入），使 action 路径完整经过 `condition tokens → fusion → action_head`，收敛性与 `enable_action_head` 旧路径对齐或更好
2. **里程碑 M2**：叠加第 4-5 项（world_loss_weight 独立可控 + 对应 CLI 参数），完成后 P1-A 的损失结构 `λ_a L_a + λ_g L_g + λ_p L_p + λ_w L_w` 全面落地
3. **里程碑 M3**：叠加第 6-7 项（分组学习率 + warm start 阶段式解冻），完成后优化结构满足 P1-A 分组规范；同时完成第 13 项（分组维度的 logging）以便监控
4. **里程碑 M4**：补齐第 8-9-10 项（delta_q 动作空间的 goal/progress loss 全链路打通 + argument 校验），切换到推荐动作空间
5. **工程收尾**：第 11-12 项（推理期 action-only 开关、world 表征诊断）、第 14-15-16 项（单元测试、checkpoint 合约、评估模式）按质量需求推进

> M2 完成意味着 P1-A 完整训练范式已经落地；M3 + M4 完成即达到 P1-A 的生产可用形态。
