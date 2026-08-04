# Wandb

## 作用
当前 `PointWorld` 训练默认接入了 `wandb`，可直接用于替代 TensorBoard 观察训练过程。

当前训练会记录：
- `train/total_loss`
- `train/action_loss`
- `train/goal_loss`
- `train/progress_loss`
- `train/grad_norm`
- `train/lr`
- `train/action/target_norm_mean|std|max_abs|clip_ratio`
- `train/action/pred_norm_mean|std|max_abs|clip_ratio`
- `train/action/target_xyz_*`、`train/action/target_rot_*`
- `train/action/pred_xyz_*`、`train/action/pred_rot_*`
- `train/goal/current_pos_dist_*`
- `train/goal/pred_terminal_pos_dist_*`
- `train/goal/current_rot_dist_*`
- `train/goal/pred_terminal_rot_dist_*`
- `batch_count`、`sample_count`、`epoch_count`
- `model/total_params`、`model/trainable_params`、`model/frozen_params`

## 启用与关闭
### 关闭 wandb
用于本地 smoke test，不联网：
```bash
WANDB_MODE=disabled python3 train.py ...
```

### 启用 wandb
确保环境已登录：
```bash
python3 -m wandb login
```
然后正常启动训练：
```bash
python3 train.py ...
```

## 如何进入网页
### 1. 登录
在训练机执行：
```bash
python3 -m wandb login
```
按提示粘贴 API Key。

### 2. 启动训练
训练启动后，控制台会打印：
- `Experiment Name`
- `Wandb ID`

项目名固定为：
- `point-world`

### 3. 打开网页
浏览器进入 [https://wandb.ai](https://wandb.ai)

### 4. 进入项目
进入你的 workspace 后，打开项目：
- `point-world`

### 5. 找到本次 run
可按以下信息检索：
- `Experiment Name`
- `Wandb ID`
- 启动时间

## 如何查看具体参量
### Loss 曲线
在 run 页面打开 `Charts`：
- 搜索 `train/total_loss`
- 搜索 `train/action_loss`
- 搜索 `train/goal_loss`
- 搜索 `train/progress_loss`

### 学习率曲线
搜索：
- `train/lr`

如果当前使用固定学习率，它会是一条水平线。

### Action 分布统计
搜索以下前缀：
- `train/action/target_norm_*`
- `train/action/pred_norm_*`
- `train/action/target_xyz_*`
- `train/action/target_rot_*`
- `train/action/pred_xyz_*`
- `train/action/pred_rot_*`

重点建议关注：
- `*_std`：看动作分布是否塌缩
- `*_max_abs`：看动作尺度是否爆掉
- `*_clip_ratio`：看归一化后有多少动作撞到了 clip 边界

### Goal 距离统计
搜索：
- `train/goal/current_pos_dist_mean`
- `train/goal/pred_terminal_pos_dist_mean`
- `train/goal/current_rot_dist_mean`
- `train/goal/pred_terminal_rot_dist_mean`

建议重点看：
- `current_*` 与 `pred_terminal_*` 的对比
- 如果 `pred_terminal_pos_dist_mean < current_pos_dist_mean`，说明模型预测动作整体在把末端往目标推进
- 姿态距离同理

### 训练进度
搜索：
- `epoch_count`
- `batch_count`
- `sample_count`

## 推荐的查看面板
建议在 wandb 自定义一个 dashboard，按下面顺序摆放。

### 第一行：核心训练状态
- `train/total_loss`
- `train/action_loss`
- `train/goal_loss`
- `train/progress_loss`

用途：先看训练是否在收敛，以及 total loss 到底是被哪一项主导。

### 第二行：优化器与稳定性
- `train/lr`
- `train/grad_norm`
- `train/action/target_norm_clip_ratio`
- `train/action/pred_norm_clip_ratio`

用途：看学习率是否符合预期、梯度是否爆炸、动作是否长期撞 clip 边界。

### 第三行：goal 推进效果
- `train/goal/current_pos_dist_mean`
- `train/goal/pred_terminal_pos_dist_mean`
- `train/goal/current_rot_dist_mean`
- `train/goal/pred_terminal_rot_dist_mean`

用途：直接比较当前状态与 rollout 终点哪个更接近 goal。

### 第四行：动作分布规模
- `train/action/target_norm_std`
- `train/action/pred_norm_std`
- `train/action/target_xyz_max_abs`
- `train/action/pred_xyz_max_abs`
- `train/action/target_rot_max_abs`
- `train/action/pred_rot_max_abs`

用途：看模型输出动作是否塌缩、是否爆尺度，以及与目标动作分布是否对齐。

### 第五行：训练进度
- `epoch_count`
- `batch_count`
- `sample_count`

用途：辅助判断当前曲线对应的训练阶段。

## 指标联动解读
### 1. Loss 在降，但 goal 距离不降
重点一起看：
- `train/total_loss`
- `train/goal_loss`
- `train/goal/pred_terminal_pos_dist_mean`
- `train/goal/pred_terminal_rot_dist_mean`

可能说明：
- `action_loss` 在主导训练，模型更像在做局部模仿
- `goal_loss_weight` / `progress_loss_weight` 偏小
- goal-conditioned token 已接入，但目标监督强度不够

### 2. goal 距离在降，但 action clip_ratio 很高
重点一起看：
- `train/action/target_norm_clip_ratio`
- `train/action/pred_norm_clip_ratio`
- `train/action/target_norm_max_abs`
- `train/action/pred_norm_max_abs`

可能说明：
- 当前动作尺度设置偏小
- `action_xyz_scale` / `action_rot_scale` 不合适
- 模型大量输出被 clip 截断，虽然还能优化，但动作分布不健康

### 3. pred_terminal 距离长期不优于 current 距离
重点一起看：
- `train/goal/current_pos_dist_mean`
- `train/goal/pred_terminal_pos_dist_mean`
- `train/goal/current_rot_dist_mean`
- `train/goal/pred_terminal_rot_dist_mean`

正常期望：
- `pred_terminal_*` 应逐步低于 `current_*`

如果长期没有改善，常见原因：
- goal token 没有真正起作用
- rollout 出来的动作 chunk 对目标推进无效
- 训练数据里的 goal 与动作标签不一致

### 4. pred 动作 std 很快接近 0
重点一起看：
- `train/action/pred_norm_std`
- `train/action/pred_xyz_std`
- `train/action/pred_rot_std`
- `train/grad_norm`

可能说明：
- 输出塌缩到接近常数动作
- 学习率过小或过大
- 目标监督不足，模型只学到保守动作

### 5. grad_norm 爆大，同时 loss 抖动明显
重点一起看：
- `train/grad_norm`
- `train/total_loss`
- `train/action/pred_norm_max_abs`

可能说明：
- 某些 batch 动作尺度异常
- goal/progress loss 梯度过大
- 需要检查数据分布或调小 loss 权重

## 如何判断训练是否健康
### 正常现象
- `train/total_loss` 逐步下降或震荡下降
- `train/goal_loss`、`train/progress_loss` 有下降趋势
- `train/lr` 符合预期
- `clip_ratio` 不是长期接近 1.0
- `pred_terminal_pos_dist_mean` 逐步低于 `current_pos_dist_mean`

### 异常现象
- `loss` 变成 `NaN`
- `grad_norm` 爆大
- `action/*_clip_ratio` 长期很高
- `pred_terminal_*dist_mean` 长期不低于 `current_*dist_mean`
- 所有 `*_std` 很快接近 0，说明动作分布可能塌缩

## 说明
当前仓库已经接入 wandb 标量监控；对于 loss、学习率、action 统计、goal 距离统计，通常已经足够，不必额外引入 TensorBoard。


```bash
WANDB_MODE=online WANDB_API_KEY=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 python3 - <<'PY'
import wandb
run = wandb.init(project="point-world", name="wandb-connect-test", mode="online")
wandb.log({"ping": 1})
run.finish()
print("wandb run id:", run.id)
PY
```