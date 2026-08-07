# Losses Explain

## Total Loss
当前 `train_scene_loss=false` 时，总损失为：

$
\mathcal{L}_{total}=\lambda_a\mathcal{L}_{action}+\lambda_g\mathcal{L}_{goal}+\lambda_p\mathcal{L}_{progress}
$

其中：
- $\lambda_a$ = `action_loss_weight`
- $\lambda_g$ = `goal_loss_weight`
- $\lambda_p$ = `progress_loss_weight`

## 1. Action Loss
设真实动作 chunk 为 $\mathbf{a}\in\mathbb{R}^{H\times 7}$，归一化后为 $\tilde{\mathbf a}$，噪声为 $\epsilon\sim\mathcal N(0,I)$，采样时间 $t\in(0,1)$。

构造 noisy action：

$
\mathbf x_t=(1-t)\epsilon+t\tilde{\mathbf a}
$

目标速度场：

$
\mathbf v^*=\tilde{\mathbf a}-\epsilon
$

动作头预测：

$
\hat{\mathbf v}=f_\theta(\mathbf x_t,t,\mathbf c)
$

其中 $\mathbf c$ 为 `scene tokens + robot(t=0) tokens + goal token`。

损失为 MSE：

$
\mathcal L_{action}=\frac{1}{B}\sum_{b=1}^{B}\frac{1}{H\cdot 7}\sum_{h=1}^{H}\lVert\hat{\mathbf v}_{b,h}-\mathbf v^*_{b,h}\rVert_2^2
$

## 2. Goal Loss
设当前末端位姿为 $[\mathbf x_0,\mathbf q_0]$，目标位姿为 $[\mathbf x_g,\mathbf q_g]$。模型预测动作 chunk 为 $\hat{\mathbf a}_{1:H}$，其中每步动作含平移增量 $\Delta\hat{\mathbf x}_h$ 与旋转向量增量 $\Delta\hat{\mathbf r}_h$。

终点位置 rollout：

$
\hat{\mathbf x}_H=\mathbf x_0+\sum_{h=1}^{H}\Delta\hat{\mathbf x}_h
$

终点姿态 rollout：

$
\Delta\hat{\mathbf q}_h=\mathrm{RotVecToQuat}(\Delta\hat{\mathbf r}_h),\quad
\hat{\mathbf q}_H=\Delta\hat{\mathbf q}_H\otimes\cdots\otimes\Delta\hat{\mathbf q}_1\otimes\mathbf q_0
$

位置项：

$
\mathcal L_{goal}^{pos}=\mathrm{Huber}_{0.05}(\hat{\mathbf x}_H,\mathbf x_g)
$

姿态项：

$
\mathbf q_{err}=\mathbf q_g\otimes\hat{\mathbf q}_H^{-1},\quad
\mathbf r_{err}=\mathrm{QuatToRotVec}(\mathbf q_{err})
$

$
\mathcal L_{goal}^{rot}=\mathrm{Huber}_{0.25}(\mathbf r_{err},\mathbf 0)
$

总的 goal loss：

$
\mathcal L_{goal}=\mathcal L_{goal}^{pos}+\mathcal L_{goal}^{rot}
$

## 3. Progress Loss
要求 rollout 后比当前更接近目标。

位置推进项：

$
d_{pos}^{start}=\lVert\mathbf x_0-\mathbf x_g\rVert_2,\quad d_{pos}^{end}=\lVert\hat{\mathbf x}_H-\mathbf x_g\rVert_2
$

$
\mathcal L_{progress}^{pos}=\max(0,d_{pos}^{end}-d_{pos}^{start})
$

姿态推进项：

$
d_{rot}^{start}=\left\lVert\mathrm{QuatToRotVec}(\mathbf q_g\otimes\mathbf q_0^{-1})\right\rVert_2
$

$
d_{rot}^{end}=\left\lVert\mathrm{QuatToRotVec}(\mathbf q_g\otimes\hat{\mathbf q}_H^{-1})\right\rVert_2
$

$
\mathcal L_{progress}^{rot}=\max(0,d_{rot}^{end}-d_{rot}^{start})
$

$
\mathcal L_{progress}=\frac{1}{B}\sum_{b=1}^{B}\left[\max(0,d_{pos,b}^{end}-d_{pos,b}^{start})+\max(0,d_{rot,b}^{end}-d_{rot,b}^{start})\right]
$

## 为什么 Goal Loss 不用再单独写 batch 平均
当前代码里 `goal_loss` 已经隐含包含 batch 平均，不需要你在文档里再额外乘一个 $\frac{1}{B}$：
- `goal_pos_loss = HuberLoss(reduction="mean")(... )`
- `goal_rot_loss = HuberLoss(reduction="mean")(... )`

`reduction="mean"` 会直接对输入张量所有元素求平均。对当前实现来说：
- 位置项平均的是 `B x 3`
- 姿态项平均的是 `B x 3`

因此当前代码实际计算的是：

$
\mathcal L_{goal}=\frac{1}{3B}\sum_{b=1}^{B}\sum_{i=1}^{3}\mathrm{Huber}_{0.05}(\hat x_{H,b,i}-x_{g,b,i})+\frac{1}{3B}\sum_{b=1}^{B}\sum_{i=1}^{3}\mathrm{Huber}_{0.25}(r_{err,b,i})
$

也就是说，batch 平均已经在 `HuberLoss(mean)` 里做掉了；如果再手动除一次 $B$，反而会把 loss 缩小一遍。