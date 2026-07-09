# 同事的实现是怎么做的（对应 README#L86-155）

## 1) 他做了什么：在 PointWorld 上“加了一条可选的 PI-style flow-matching action head 分支”
核心思想：
- 保留原本的 PointWorld（预测 future scene point trajectories / scene flow world model）
- 额外加一个 action head，用 PointWorld 的 **tokens** 作为条件，预测 **未来 action chunk**
- 通过 CLI 开关启用：`--enable_action_head=true`

对应文件与职责（README 里列的那张表是真实存在的）：
- `pointworld/base.py`：把 action head 挂到 BaseModel 里，并在 forward 里跑它  
  - 见 `BaseModel.__init__` 的 optional action head 初始化：
    - [`base.py#L373-L400`](file:///home/wangyuhan/PointWorld/pointworld/base.py#L373-L400)
  - 见 forward 中调用 action head：
    - [`base.py#L590-L598`](file:///home/wangyuhan/PointWorld/pointworld/base.py#L590-L598)
- `pointworld/pi_action_head.py`：action head 网络 + action target builder（从 gripper pose 生成 7D delta-EEF label）  
  - [`pi_action_head.py#L78-L230`](file:///home/wangyuhan/PointWorld/pointworld/pi_action_head.py#L78-L230)
  - target builder：[`pi_action_head.py#L266-L299`](file:///home/wangyuhan/PointWorld/pointworld/pi_action_head.py#L266-L299)
- `pointworld/losses.py`：把 `action_loss` 加进 total loss（受 `--action_loss_weight` 控制）  
  - [`losses.py#L194-L201`](file:///home/wangyuhan/PointWorld/pointworld/losses.py#L194-L201)
- `arguments.py`：新增 CLI flags（enable_action_head / horizon / dim / head 配置等）  
  - [`arguments.py#L147-L180`](file:///home/wangyuhan/PointWorld/arguments.py#L147-L180)
  - 并做约束：目前 `action_dim` **只允许 7**，`action_horizon` **只允许 1..10**  
    - [`arguments.py#L308-L327`](file:///home/wangyuhan/PointWorld/arguments.py#L308-L327)
- `tests/test_pi_action_head.py`：提供 smoke test（target builder / normalization / head loss&sampling 形状）  
  - [`test_pi_action_head.py`](file:///home/wangyuhan/PointWorld/tests/test_pi_action_head.py)

---

## 2) 模型架构长什么样（真实代码意义上的）
### 2.1 PointWorld 主干（原本就有）
- SceneFeatureEncoder（2D/多相机）得到 `scene_feat0`（每个 scene point 一个 token）
- Robot tokens：把 `robot_features` 通过 `robot_proj` + `TemporalEmbedding` 得到 `robot_feat`（每个 robot point 一个 token）
- DynamicsPredictor（PTv3）吃 “scene+robot(全时序)” tokens，输出 `scene flow`（每个 scene point 的未来位移）

对应：
- SceneFeatureEncoder 初始化：[`base.py#L355-L361`](file:///home/wangyuhan/PointWorld/pointworld/base.py#L355-L361)
- robot token 构造：[`base.py#L568-L574`](file:///home/wangyuhan/PointWorld/pointworld/base.py#L568-L574)
- world model 输出：`out["scene_flows"]` 等：[`base.py#L576-L589`](file:///home/wangyuhan/PointWorld/pointworld/base.py#L576-L589)

### 2.2 Action head 分支（同事新增的）
- 条件输入不是原始 RGB/点云，而是 **PointWorld 的 token 序列**
- 条件 tokens 的构造方式非常关键：**只用当前时刻的 robot tokens（t=0），避免泄漏未来**
  - 代码明确写死只取 `robot_feat[:,0]` 和 `robot_exists[:,0]`
  - 然后把 `scene_feat0` 与 `current_robot_feat` concat 成 `condition_tokens`

对应：
- token 构造函数：[`base.py#L468-L490`](file:///home/wangyuhan/PointWorld/pointworld/base.py#L468-L490)
  - `current_robot_feat = robot_feat[:, 0]`
  - `tokens = cat([scene_feat0, current_robot_feat], dim=1)`
  - 并支持 `--action_condition_max_tokens` 进行均匀抽样下采样（避免 token 太多）

- action head 本体是一个 flow-matching velocity 网络：
  - `condition_tokens` 先投影到 hidden_dim
  - 输入 action 侧：`noisy_actions` + time embedding，经 TransformerDecoder 对 condition 做 cross-attn
  - 输出 velocity，训练目标是 `target_velocity = actions - noise`
  - loss 是 `MSE(pred_velocity, target_velocity)`（标准 flow matching 回归速度场）

对应：
- head 结构：[`pi_action_head.py#L78-L133`](file:///home/wangyuhan/PointWorld/pointworld/pi_action_head.py#L78-L133)
- 训练 forward（构造 noisy_actions + target_velocity）：[`pi_action_head.py#L178-L202`](file:///home/wangyuhan/PointWorld/pointworld/pi_action_head.py#L178-L202)
- 推理 sample（Euler 积分 num_inference_steps 步）：[`pi_action_head.py#L203-L229`](file:///home/wangyuhan/PointWorld/pointworld/pi_action_head.py#L203-L229)

---

## 3) 数据流怎么传递（训练 / 推理分别看）

### 3.1 训练时（training=True）
1) 走完整 PointWorld world model，得到 scene flow 输出（用于原来的 scene loss）
2) 同时触发 `_maybe_run_action_head(...)`：
   - 构造 condition_tokens = scene_feat0 + robot_feat(t=0)
   - 从 data_dict 里构造 action_targets（7D delta-EEF）：
     - 用 `right_gripper_pose` 的相邻帧差分得到 `delta_xyz` 和 `delta_rotvec`
     - 用 `right_gripper_open`（或 `gripper_positions` fallback）得到 gripper（阈值化成 ±1）
   - 把 targets 归一化（按 `--action_xyz_scale/--action_rot_scale`）并 clip
   - `out["action_loss"] = action_head(condition_tokens, mask, normalized_targets)`

对应：
- action head 在 BaseModel.forward 里被调用：[`base.py#L590-L598`](file:///home/wangyuhan/PointWorld/pointworld/base.py#L590-L598)
- 构造 targets + action_loss：[`base.py#L511-L525`](file:///home/wangyuhan/PointWorld/pointworld/base.py#L511-L525)
- targets builder 细节：[`pi_action_head.py#L266-L299`](file:///home/wangyuhan/PointWorld/pointworld/pi_action_head.py#L266-L299)

3) loss 汇总：
- 原本 total_loss 是 scene-flow 的损失
- 如果 enable_action_head 且 outputs 里有 action_loss，则：
  - `total_loss += action_loss_weight * action_loss`

对应：
- [`losses.py#L194-L201`](file:///home/wangyuhan/PointWorld/pointworld/losses.py#L194-L201)

### 3.2 推理/评估时（training=False）
- 仍然会跑 world model（scene flow）
- action head 会走 sample 分支：
  - `normalized_actions = action_head.sample(condition_tokens, mask)`
  - `delta_ee_actions = denormalize(...)`
  - 写进输出 dict：`out["delta_ee_actions"]`

对应：
- [`base.py#L526-L533`](file:///home/wangyuhan/PointWorld/pointworld/base.py#L526-L533)

---

## 4) 你要怎么为它做数据匹配（最具体的 keys / shapes）

### 4.1 action head 训练最低必需数据（从代码行为推导）
action targets 构造函数 `build_delta_ee_action_targets(data_dict, horizon)` 的输入要求：
- 必须提供：
  - `right_gripper_pose`: shape `(B, T_pose, 7)`，7 = `[x,y,z,qx,qy,qz,qw]`  
    - 见 [`pi_action_head.py#L268-L281`](file:///home/wangyuhan/PointWorld/pointworld/pi_action_head.py#L268-L281)
  - `right_gripper_open`: shape `(B, T_pose, 1)`，或提供 `gripper_positions` 作为 fallback  
    - 见 [`pi_action_head.py#L283-L293`](file:///home/wangyuhan/PointWorld/pointworld/pi_action_head.py#L283-L293)

否则 `build_delta_ee_action_targets` 会返回 None，导致训练时不会产生 action_loss（action head 形同未训练）。

### 4.2 与 action_horizon 的对齐规则
- `max_horizon = min(horizon, pose.shape[1]-1)`，不够会 pad 最后一步复制  
  - [`pi_action_head.py#L273-L298`](file:///home/wangyuhan/PointWorld/pointworld/pi_action_head.py#L273-L298)
所以：
- 你应保证 `right_gripper_pose` 至少有 `horizon+1` 帧，才能让 targets “真实覆盖” horizon

### 4.3 与 PointWorld tokens 的对齐（条件侧）
action head 条件 tokens 来自：
- `scene_feat0`：由 SceneFeatureEncoder 从相机数据、scene points生成
- `robot_feat[:,0]`：由 `robot_features[:,0]` 投影 + time embedding 生成
所以你还必须满足 PointWorld 原本的数据契约（否则 scene_feat0/robot_feat 也出不来）：
- `scene_flows / scene_features / scene_exists`（以及相机 tensors，SceneFeatureEncoder 会用到）
- `robot_flows / robot_features / robot_exists`
- `__domain__` 等

这些你原 pipeline 已经在提供（见 `final_fields` 包含 joint/gripper/robot/scene/camera 等：[`pipeline.py#L167-L200`](file:///home/wangyuhan/PointWorld/dataset_components/pipeline.py#L167-L200)）

---

## 5) 重要差异：你想要“关节空间 chunk”，但同事实现的是“delta-EEF chunk”
- README 里写的 current action format 是 10x7D delta-EEF
- `arguments.py` 也强制 `--action_dim == 7`（不支持 joint dim）
  - [`arguments.py#L308-L313`](file:///home/wangyuhan/PointWorld/arguments.py#L308-L313)
- targets builder 也是从 `right_gripper_pose/right_gripper_open` 构造的，不是从 `joint_positions` 构造

因此你要做数据匹配，优先要保证：
- 你的数据能产出 `right_gripper_pose/right_gripper_open`
- 如果你手头只有 `joint_positions`，你需要在数据生成阶段用 FK（正运动学）把 joint → EEF pose 写入样本（或改 action head 走 joint targets，但那属于下一步改代码）

---

## 6) 你该怎么验证数据匹配是否正确（最小自测）
- 先跑 smoke test（同事已经给了）：
  - `python -m pytest tests/test_pi_action_head.py -q`
  - 见 [`README.md` 后面也提到了](file:///home/wangyuhan/PointWorld/README.md)

- 在训练时观察 wandb/log：
  - `action_loss` / `action_loss_weighted` 是否出现（来自 losses.py 的 log_dict）
  - 如果一直没有，多半是 `build_delta_ee_action_targets` 返回了 None（缺 key 或 shape 不对）

| Priority | Task | Files | Key Changes | Acceptance Criteria |
|---|---|---|---|---|
| P0 | 新增 action target 选择开关（Δq vs delta-EEF） | `/home/wangyuhan/PointWorld/arguments.py` | 新增 `--action_target`（`delta_ee` 默认 / `delta_q` 可选）；新增 `--action_q_scale`；在参数校验中按模式检查（`delta_ee` 保持现状；`delta_q` 要求 q_scale>0，horizon 合法） | CLI 能正常解析；`--enable_action_head=true --action_target=delta_q` 不报参数校验错误；默认行为不变 |
| P0 | 新增 Δq chunk target builder | `/home/wangyuhan/PointWorld/pointworld/pi_action_head.py` | 增加 `build_delta_q_action_targets(data_dict, horizon)`：从 `joint_positions` 构造 `Δq = q[t+1]-q[t]`，输出 `(B,H,7)`；不足 horizon 时 pad；返回 None 的条件明确 | 在单元测试中验证 shape 与数值差分正确；缺 key/shape 错误时行为可预期（返回 None 或显式异常，按你们约定） |
| P0 | 新增 Δq 归一化/反归一化 | `/home/wangyuhan/PointWorld/pointworld/pi_action_head.py` | 增加 `normalize_delta_q_actions(actions, q_scale, clip)` 与 `denormalize_delta_q_actions(actions, q_scale)`（或 dataclass scales），和现有 delta-EEF 风格一致 | round-trip（normalize→denormalize）误差可忽略；clip 生效 |
| P0 | BaseModel 中按开关切换 targets builder，并产出 action_loss | `/home/wangyuhan/PointWorld/pointworld/base.py` | 在 `_maybe_run_action_head` 内根据 `args.action_target` 选择 `build_delta_ee_action_targets` 或 `build_delta_q_action_targets`；按模式调用对应 normalize；写入 `out["action_loss"]`、`out["normalized_action_targets"]`、原始 targets（例如 `out["delta_q_action_targets"]`） | 训练时 `action_loss` 出现在 log_dict（见 losses.py 逻辑）；`delta_q` 模式下 loss 非 NaN 且随训练下降；`delta_ee` 模式不受影响 |
| P0 | 推理时输出 Δq actions（并保留 delta-EEF 兼容） | `/home/wangyuhan/PointWorld/pointworld/base.py` | `training=False` 时对 sampled normalized actions 做 denormalize；按模式写 `out["delta_q_actions"]` 或 `out["delta_ee_actions"]`；建议补一个 `out["action_target_type"]` 标识 | eval/infer 输出包含正确 key；下游不会误读 action 语义 |
| P0 | 新增 Δq 的 smoke test | `/home/wangyuhan/PointWorld/tests/test_pi_action_head.py` | 增加 `test_build_delta_q_action_targets_from_joint_positions` + `test_delta_q_normalization_round_trip` | `pytest tests/test_pi_action_head.py -q` 通过 |
| P1 | 输出 schema 更稳（防止 server/脚本误用） | `/home/wangyuhan/PointWorld/pointworld/base.py`（可选再影响 eval 脚本） | 在 outputs 里增加 `action_target_type`；统一一个通用输出键如 `out["actions"]`（可选）并保留旧键作为兼容层 | 旧代码消费 `delta_ee_actions` 仍可用；新代码可通过 `action_target_type` 自动分派 |
| P1 | 增加 action 统计日志（快速发现尺度/clip 问题） | `/home/wangyuhan/PointWorld/pointworld/losses.py` 或 trainer logging | 记录 `mean/std/max_abs/clip_ratio`（对 `normalized_action_targets` 或 `normalized_actions`） | 训练日志能看到 action 分布与 clip 比例；出现数据异常时可快速定位 |
| P1 | 数据契约 fail-fast（Δq 模式必须有 joint_positions） | `/home/wangyuhan/PointWorld/pointworld/base.py` 或 targets builder | `action_target=delta_q` 时，如果 `joint_positions` 缺失或维度不对，直接抛出明确错误（或清晰地跳过并报警，但建议 fail-fast） | 数据缺失时立刻定位原因，不出现“悄悄没 action_loss”的 silent failure |
| P2 | Δq 模式加入 gripper（可选） | `/home/wangyuhan/PointWorld/arguments.py`, `/home/wangyuhan/PointWorld/pointworld/pi_action_head.py`, `/home/wangyuhan/PointWorld/pointworld/base.py` | 新增 `--action_include_gripper`；`action_dim` 支持 8（7 joint + 1 gripper）；targets 从 `gripper_positions` 或 `right_gripper_open` 拼到最后一维；归一化尺度与阈值规则对齐 | `delta_q`+gripper 模式训练稳定；推理输出维度正确；与下游控制接口对齐 |
| P2 | 增加关节限幅/平滑正则（可选） | `/home/wangyuhan/PointWorld/pointworld/losses.py`（或新增 action loss helper） | 在 action_loss 上增加 `Δa` 平滑项或 max_abs penalty（不改变主干） | 轨迹抖动下降；不明显牺牲任务成功率 |