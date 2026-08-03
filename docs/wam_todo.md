# WAM TODO：Goal-Conditioned 安全到达最小可行方案

## 为什么替换旧内容
- 旧文档聚焦 `delta_q / delta_ee` target 扩展，不再是当前主目标。
- 当前任务是“静态桌面场景下，机械臂安全到达指定位置”，语言不是必要条件，目标位姿才是核心条件。
- 以现有 `PointWorld + PI-style action head` 为基准，最小可行方案应改为：冻结 PointWorld 主干，只训练 `goal-conditioned action decoder`，并移除原始 `scene loss`。

## 方案定义
- 输入：当前 scene/robot tokens + `goal_gripper_pose`（目标末端位姿）。
- 输出：未来 `delta_ee action chunk`。
- 训练：只保留 action 相关损失，不再优化 scene flow world model。
- 推理：每次执行前 `1~2` 步，随后重新感知与重规划；不做 safety shield，用于验证模型原本能力。

## P0 待办

### P0 代码修改清单（表格）

| 模块 | 需要修改的文件 | 关键位置/接口 | 预期功能 | 计划怎么改（最小实现路径） | 验收点 |
|---|---|---|---|---|---|
| CLI 参数 | `/home/wangyuhan/PointWorld/arguments.py` | `parse_args()` 参数定义与校验区 | 打开 goal-conditioned 模式；支持冻结主干；支持关闭 scene loss；控制 goal/progress loss 权重 | 增加 flags：`--goal_conditioned_action`、`--freeze_pointworld_backbone`、`--train_scene_loss`、`--goal_loss_weight`、`--progress_loss_weight`；在 args 校验阶段保证当 `goal_conditioned_action=true` 时必须能从 batch 读到 `goal_gripper_pose` | CLI 能解析；默认行为不变；开关组合不会触发现有校验错误 |
| 数据加载（goal 派生） | `/home/wangyuhan/PointWorld/dataset_components/pipeline.py` | `sample_transform_pipeline()` 末段 `.map(...).map(convert_to_tensors)` 前 | 在不改原始 WDS `.tar` 的前提下，在 sample/batch 中补齐 `goal_gripper_pose` | 新增一个 transform（例如 `add_goal_from_terminal_pose(sample)`）：从 `right_gripper_pose` 取末帧 pose 作为 `(7,)` 或 `(1,7)` 写入 `sample['goal_gripper_pose']`；放在 `convert_to_tensors` 前（np 阶段）或后（torch 阶段二选一，优先放前） | 不改 tar 也能训练；batch 里稳定存在 `goal_gripper_pose`，shape 为 `(B,7)` 或 `(B,1,7)` |
| 数据契约（collate） | `/home/wangyuhan/PointWorld/dataset_components/collate.py` | `custom_collate_fn()` 叠加逻辑 | 让 `goal_gripper_pose` 被正确 stack 到 batch；不参与点 padding | 只要 `goal_gripper_pose` 是 tensor 且形状固定（推荐 `(7,)`），现有 stack 逻辑即可工作；若出现 shape 不一致（例如有的样本是 `(7,)` 有的 `(1,7)`），在派生 transform 里强制统一形状 | `custom_collate_fn` 不报 shape mismatch；`goal_gripper_pose` 在 batch 中可直接 `.to(device)` |
| 模型条件（goal token） | `/home/wangyuhan/PointWorld/pointworld/base.py` | `BaseModel.__init__`、`_build_action_condition_tokens()`、`_maybe_run_action_head()` | action head 变为 goal-conditioned：condition_tokens = scene tokens + robot(t=0) tokens + goal token | 增加 `goal_encoder`（MLP）：输入拼接 `[current_pose(7), goal_pose(7), delta(7)]`（或 `delta_xyz(3)+delta_rotvec(3)`）输出维度 `C=args.predictor_dim`；在 `_build_action_condition_tokens()` 里读取 `goal_gripper_pose` 与 `right_gripper_pose[:,0]` 构造 goal token，并将其 concat 到 tokens 最后一项；mask 对 goal token 恒 True | `enable_action_head=true & goal_conditioned_action=true` 时，outputs 中依然产生 `action_loss`；condition_tokens 长度比原来多 1 |
| 冻结主干 | `/home/wangyuhan/PointWorld/pointworld/base.py` | `BaseModel.__init__` 末尾或单独 helper | 只训练 `action_head + goal_encoder`，PointWorld 主干仅作为固定 token encoder | 当 `freeze_pointworld_backbone=true`：对 `scene_feature_encoder`、`robot_proj`、`time_embed`、`robot_type_emb`、`dynamics_predictor` 执行 `requires_grad_(False)`；确保 `action_head` 与 `goal_encoder` 为 `True`；（可选）将冻结模块置为 `eval()` 以固定 BN/DropPath 行为 | 训练时仅这些参数有梯度；优化器参数数量显著减少 |
| 去除 scene loss | `/home/wangyuhan/PointWorld/pointworld/losses.py` | `loss_fn()`/`internal_loss_fn()` 路径 | `train_scene_loss=false` 时不计算 scene-flow loss，total_loss 只由 action 与 goal/progress 构成 | 在 `loss_fn` 内根据 `args.train_scene_loss` 分支：false 时跳过 `compute_single_output_loss` 与相关 metrics 的依赖项，仅保留 action loss；同时新增 goal/progress loss（只依赖 `goal_gripper_pose`、`right_gripper_pose`、预测 actions/或预测末端位姿）并写入 log_dict | `train_scene_loss=false` 时总 loss 不含 scene 项；日志中仍有 `action_loss`、以及新增 `goal_loss/progress_loss` |
| Trainer/优化器 | `/home/wangyuhan/PointWorld/training/trainer.py` | `_create_optimizer()` 与日志汇总 | 确保优化器只更新可训练参数，并记录新 loss 项 | `_create_optimizer` 已过滤 `requires_grad`，只需确保冻结逻辑先于创建优化器；日志侧移除任何 `safety_loss` 预期，补充 `goal_loss/progress_loss` | 优化器参数数量符合预期；wandb/print 中出现新 loss 字段 |
| 单测 | `/home/wangyuhan/PointWorld/tests/test_pi_action_head.py` + 新增测试文件（可选） | pytest | 防止 goal 维度/冻结/scene loss 分支回归 | 增加：1) goal 派生函数输出 shape 测试；2) 冻结后主干参数 `requires_grad=False` 测试；3) `train_scene_loss=false` 时 `loss_fn` 返回的 total_loss 只含 action+goal/progress（可用 dummy batch） | `pytest -q` 通过；关键行为在 CI/本地可复现 |

### P0 数据契约（最终落到 batch 的 key）
- 必须存在：`goal_gripper_pose`（终点 goal 派生），shape `(B,7)` 或 `(B,1,7)`，7 = `[x,y,z,qx,qy,qz,qw]`
- 必须存在：`right_gripper_pose`（用于 current pose 与 action label），shape `(B,T,7)`
- 不要求：原始 WDS `.tar` 内包含 `goal_gripper_pose.npy`（默认 dataloader/pipeline 派生生成）

## 冻结主干与去除 scene loss 的明确要求
- 冻结 PointWorld 主干的目的：把它当成固定的 token encoder，减少训练不稳定和数据需求，避免为当前任务继续学习 scene prediction。
- 需要冻结的模块：`scene_feature_encoder`、`robot_proj`、`time_embed`、`robot_type_emb`、`dynamics_predictor`。
- 不冻结的模块：新增 `goal encoder`、现有 `action_head`。
- 去除 scene loss 的含义：训练时不再让 `scene_flows / log_var / confidence` 参与优化目标；这些输出可以保留用于兼容或可视化，但不进入 `total_loss`。
- 明确不做 safety shield：训练与评估都不额外加几何规则过滤，用于验证模型本体能否学会“能过就过/不能过就停/需要先后退再绕”。

## P1 待办
- 增加 `stop` 样本/标签支持，用于“缝隙太小则停在前面”的情形。
- 记录 `normalized_action_targets` 的均值、方差、clip_ratio，便于排查尺度问题。

## 验收标准
- 训练时仅 `action_head + goal_encoder` 有梯度。
- `train_scene_loss=false` 时，`total_loss` 不包含 scene loss。
- `goal_gripper_pose` 数据契约满足：坐标系一致，形状正确，来源规则可复现。
- 给定目标位姿后，模型能输出稳定的闭环局部动作 chunk。
- 对不可通行情形，策略能在 stop 数据/损失作用下停住而不是硬挤（不依赖 safety shield）。



