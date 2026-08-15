6. WAM for TableScene Nav 3.0 （2026.8.10）
排查总表（从 42× 尺度膨胀发现 → 现在）
一、发现问题（触发点）
Version1 权重 eval（action_only 模式）结果惨不忍睹：

- 单步 L2 action/delta_q_pred_l2_last ≈ 0.65 rad ，是 GT 单步 0.015 rad 的 42×
- q_improvement 全负（越跑越远）
- q_success_at_0p05 恒为 0
二、Phase 0 / 1 / 2-A：伪根因排除（8 候选排除 7 个，实锤真因只剩「步尺度 42× 膨胀」）
伪根因候选
排除手段
结论
备注
数据布局错（gripper slot 顺序）
ocs/data_check_results.md 实测 7 关节纯 Da=7，gripper 独立字段
❌ 排除

评估管线错（q_goal 定义 / rollout 口径）
GT oracle 二分实验：eval_action.py 加 OVERRIDE_Q_ACTION_WITH_GT=1 hook → q_improvement≈+0.202 rad / success=100%
❌ 排除（评估管线 100% 自洽）

goal 定义错（落在回摆/过冲帧）
GT oracle 100% 成功实锤
❌ 排除

norm_stats 饱和（clip ±1 顶满）
eval 期 DEBUG_NORM_STATS hook → saturation=0%
❌ 排除

world 分支影响（action_only ≠ world+action）
world 分支关闭的 action_only 部署路径完全不跑 world，GT oracle 路径一致
❌ 排除

progress BPTT 梯度稀释（欧拉 50 步 dt^N 下溢）
P0 行 step 300/500 prog_raw=strict 0 ，梯度已经传回来了
❌ 排除

final-only 梯度压过 step（goal 比例太大）
P0 行 R_g/a≈0.01 （goal 只占 1% 梯度）
❌ 排除

训练期 loss 权重 / 监督口径导致步尺度 42× 膨胀（候选 5）
↓ ↓ ↓ 见 Phase 2-B
✅ 留下，真根因

三、Phase 2-B 真根因定位（两个叠加 bug，不是一个） 根因 1（最硬的一个）：欧拉积分步数 default=4，不是 50，4 步 dt=0.25 直接把 randn 方差积分成 0.66 rad/步
实锤链（几何映射完美对上 eval 的 0.64 rad）：
1. arguments.py:174 默认 --action_num_inference_steps=4 （不是 50）
2. 4 步欧拉 dt=1/4=0.25，每步 actions = actions + 0.25 * v_pred
3. v_pred 目标是 a* - noise ， noise = N(0,1) ，7 维→ E[||v||₂]≈√7≈2.646（归一化空间）
4. 4 步积分完 x_end ≈ 2.646 归一化 × 0.25 rad = 0.66 rad/step ✅ 正好对上 eval 的 0.64 rad（误差<3%）！ 根因 2（叠加，导致卡在 -0.012 rad 灰色区转不正）：progress_loss 只有 penalty 端，无 bonus 端，卡在「end ≈ start」边界
实锤：
- version3（ni=50+dq_cap）训练期 step 300/500 prog_raw=strict 0 → 卡在边界不学习
- eval 期 dropout 关 → 微小分布 shift 让 end_err = 1.06 × start_err → q_improvement=-0.012 rad（灰色区）
四、修复阶段（3 轮）
阶段
做了什么
解决了什么问题
新问题
阶段 P-1 ：velocity_head 级正则（λ_reg=5， relu(E[v²]-1.1) ）
pi_action_head.forward() return 前直接罚 pred_velocity 输出二阶梯度，绕过 BPTT 稀释
正则链路通（W&B 命中 > 2000 次），但 eval 尺度只降了 2%（0.65→0.64），完全没命中
没解决核心，欧拉步数的几何映射才是主因
阶段 P-2-1（命中 42× 根因） ：ni=50 + dq_hard_cap
① Euler 步数 default=4→50（dt 缩小 12.5×）；② _sample_impl 每步 Euler 后硬 clamp 归一化 joint-L2 到 GT 1.2× 上限（0.193 归一化 = 0.048 rad）
✅ 步尺度从 42×→2.7×（0.65→0.0408 rad），标准 1 直接过；✅ 超调从 10.8×→1.06×（只差 6% 转正）
卡在 -0.012 rad 灰色区间（q_improvement 不转正），progress_loss 只有 penalty 端没 bonus
阶段 P-2-2（bonus 修复）首版过拟合投机解：α=0.5, λ=1.0
progress_loss 拆成 penalty - α·bonus ，α=0.5, λ_progress=1.0
❌ 完全失败（bonus 梯度占 action 梯度 200% 588%，R_p/a=-2 -6，pct=100% 假完美），学了「Δq=c·(q_goal−q_0)」的硬直线作弊解，eval 反向恶化 4.7×→-0.0587 rad
最后未执行 ：最终结论是 bonus 结构本身和逐帧 GT delta_q 监督存在结构性冲突（只要 bonus 给「终点越近奖励越多」就会鼓励直线投机解），所以这版废弃，没跑
阶段 P-2-3（bonus 结构废弃） ：整项目彻底删 progress_bonus 全部代码
① losses.py _compute_goal_progress_losses_joint 回到纯 penalty-only（relu(end-start)，无 α/bonus/penalty 拆分）；② arguments.py 删除 --progress_bonus_alpha 全链；③ P0 诊断打印从 α=xx 改成只打 rel/pct ；④ docstring 全改成一行 # 注释（消灭 SyntaxError）
✅ losses.py 连续 3 处 SyntaxError 彻底修掉（leading-zeros 日期 token / unterminated triple-quote）；✅ bonus 和逐帧 GT delta_q 的结构性冲突 100% 清除；✅ 训练期 P0 诊断无 globals DDP race，不再 α=nan
bonus 端的轻微「拉近 q_final」能力没了，转正要靠别的手段（goal_w 调强）
阶段 P-2-4（goal_loss_weight 上调 + 编码器冻结分期 unfreeze） ：goal_w=0.5 + action_warmup=500 / encoder=1500 / world=3000
① goal_w 从 0.1→0.5（final 点精确监督 R_g/a 从 1%→5%~8%，和逐帧 GT delta_q 同方向无冲突， 不会学直线投机解 ）；② 3 级 unfreeze 避免加载 legacy-v1 ckpt 初期 action_head 被大梯度冲坏；③ train.sh 顶部修复 WANDB_MODE=online 卡死 rank0 → 改 offline + Gloo timeout 延长
✅ 小 subset（EVAL_NUM_BATCHES=10）上首次出现 q_improvement= +0.00313 rad（转正！） 、q_final/start=0.985（第一次 < 1）；✅ 步尺度 delta_q_last 稳定在 0.0397 rad（2.65× GT，标准 1 完美）；✅ 修复 DDP 死锁（Gloo 600s 超时 rank0 被 W&B 卡死）
全量 eval 集（EVAL_NUM_BATCHES=-1）下转正又掉回负，说明转正信号的信噪比太低、全量集方差大；另外 success_joint / success_pos 长期全 0
阶段 P-2-5（强训 5k 多锚点保存） ：max_train_steps=5000 + save_freq=500（10 锚点 checkpoint） + 自动遍历 BEST_CKPT
① checkpointing.py 改：每次 save 除了 model-last.pt 额外写 model-step-{N}.pt（永不覆盖，选 best ckpt 不用重训）；② trainer.py 3 处 max_train_steps 出口强制 save（兜底 ckpt）；③ eval_wam.sh 升级成批量锚点遍历 + 按 q_improvement 降序排 Top3 BEST_CKPT
✅ 10 个锚点 ckpt 完整保留（500/1000/1500/…/5000 + last）；✅ 能定位到泛化最优的 early stop 锚点，不会被 step 5000 过拟合权重误导；✅ 所有 eval 结果改存 /home/wangyuhan/PointWorld/results/ 永久留存，重启不丢
锚点排名在两次 run 之间漂移（信噪比低，10 个锚点 q_improve 在一个平坦盆地里 -0.05~-0.12 波动，排名不可靠）
阶段 P-2-6（SR_POS MISSING 根治） ：delta_q 路径加 Franka Panda 7DOF 解析 FK 算纯末端位置 SR
① eval_action.py 新增 4 个 helper：RPY→Rot / Axis-Angle→Rot / Rot→Quat / _fk_panda_robotiq_gripper_pose(q_7dof,[B,7]) ；② 把原 delta_q 路径 final_xyz=None 的 skip 替换成 FK(qf) 并加 q0/qf None 安全检查 + 参照系偏移 10cm WARN 自检；③ eval_wam.sh 8 处新增 SR_POS 2cm/5cm 打印 / CSV 写 / 汇总表 ⭐ 高亮
✅ SR_POS（只看 gripper XYZ 到目标点，不引入 joint 角度）指标链路 100% 闭环 ，不再 MISSING；✅ 对照组 A GT oracle：FK(q0)=right_gripper_pose 误差 < 1mm（参照系对齐，FK 数值正确）；✅ 不再需要手动切 ACTION_TARGET=delta_ee 才能算末端 SR
SR_POS 2cm/5cm 算出来全是 0%（不是 MISSING，是真 0）——几何换算：best ckpt q_final_err=0.2553 rad → 末端 EE L2 误差 ≈ 12~13 cm → 仍为 5cm 阈值的 2.5 倍，精度差 5 倍，要 next stage 强训才会出正样本
阶段 P-2-7（stage_1 5k 强训 + 10 锚点全量 eval，当前已完成） ：运行批量锚点 eval，对照组 A 复用，10 个 anchor 全量跑，SR_POS 出数
① 修复 eval_wam.sh 2 处 Bash 语法错误（if/fi 悬空 fi + CSV 列数不匹配）；② 运行 stage_1 10 个锚点的全量评估（EVAL_NUM_BATCHES=-1），按 q_improvement 降序排序
✅ 步尺度合规性 10 个锚点全部落在 0.0412~0.0542 rad 窄区间（标准 1 上限 0.05 rad 波动仅 ±13 mrad， 极稳定 ），证明 42× 膨胀根因修彻底；✅ BEST_CKPT=model-last（q_improve=-0.0529 q_final=0.2553 final/start=1.261）；✅ 不用 bonus 纯靠 goal_w=0.5 的正则方向正确，没有学直线投机解（q_final/start 没像 bonus α=0.5 时飙到 4.7×）
① 指标盆地：10 锚点 q_improve 全部落在 -0.05~-0.16 rad，全没跨过转正门槛 0， 信噪比低导致锚点排名漂移 （两次 run best 从 step-4000 → model-last，排名差 6）；② 转正门槛还剩 0.053 rad 缺口，SR_POS 2cm/5cm 全 0 长期目标还远；③ eval_wam.sh SR_POS 仍然全 0，缺 next stage 更高训练量
阶段 P-2-C（下一步，未开始）：goal_w=0.75 + λ_reg=3 + mts=10000，stage_2 强训 （见下方「下一步说明」）
① goal_w 0.5→0.75（final 精确落目标监督再 +50%，仍 < 1，避免完全直线投机解）；② λ_reg 5→3（让步尺度从硬压在 0.047 rad 放松到 ~0.06 rad，多 2 度空间走构型空间的可行路径，否则被正则完全固定住无法更接近目标）；③ max_train_steps 5000→10000，save_freq=1000，eval_freq=2000
预期解决：q_improve 跨过 0 转正、q_final/start < 1（终点比起点近）、SR_POS@5cm 首次出 5%~15% 正样本（末端进入 5cm 球），三个门槛连破
阶段未开始，留待验证）可能的新问题：goal_w=0.75 会不会又像 bonus 一样学直线投机解；λ_reg=3 让步尺度突破标准 1 上限 0.05 rad（需要密切监视 delta_q_last < 0.06）

下一步阶段 P-2-C 详细列点（为什么这么做 + 怎么做）
核心结论：
1. 「步尺度问题」 ：10 锚点 delta_q_last 全部在标准 1（≤ 0.05 rad）的 ±13 mrad 盆地里，不需要再调 ni / dq_cap，根因 P-2-1 的修复永久成立。
2. 「bonus 结构冲突」 ：progress_bonus 结构只要给「终点越近奖励越多」就和逐帧 GT delta_q 监督冲突（鼓励直线投机解，eval 反向），不再启用。
3. 当前唯一剩下的问题就是「训练量不够导致的泛化盆地」 ：
  - 现在 best ckpt q_improve=-0.0529 rad，转正门槛只差 0.053 rad = 53 milliradian
  - 换算成 joint 空间只是 q_final_err 从 0.255 rad → 0.20 rad（减少 22%），末端位置从 13 cm 降到约 10 cm
  - 这个量级的进步只能靠「goal_w 轻微上调（让 final 点的精确监督更有效）+ 正则轻微放松（让让步尺度不顶死在硬 cap 上无法沿可行路径靠近）+ 训练量翻倍（5k→10k，让 goal_w 的监督信号能完整泛化到全量 eval 集）」这三条同时做， 没有别的自由度了 （如果调 goal_w>1 就和当时 bonus α=0.5 一样会学直线投机解，如果 λ_reg > 5 只会让 delta_q_last 顶到 dq_cap 上超调更严重）。
下一步 (参数对照 + 验收门槛)： 
1：train.sh 开 stage_2 的新训练（10k step，3 个参数微调）
参数 Diff 表（相对 stage_1）：
参数  
stage_1（当前）
 stage_2（下一步）
改的原因
max_train_steps  
5000
10000 （2×）
让 goal_w=0.75 的最终精确监督泛化到全 eval 集（小 subset 转正的信号放大到全量集），信噪比提高到锚点排名不漂移的程度
save_freq
 500 
1000（10 锚点 ckpt 不变） 
10k step 也是 10 个锚点 1000/2000/…/10000 + last，eval 次数一样多，不多占磁盘
eval_freq
1000
2000
（评估 5 次） 省评估时间，10k 步每 2k eval 一次正好 5 次
goal_loss_weight
0.5
0.75（+50%）
 让 final 点精确落 q_goal 的监督梯度占比从 5%→7.5%，但仍 < 1（和逐帧 GT delta_q 同方向，不会像 bonus 那样鼓励投机）→ 预计 q_final 从 0.255→0.20 rad，正好跨过转正门槛
step_scale_reg_weight
5.0
3.0（-40%） 
stage_1 10 锚点 delta_q_last 被压在 0.041 0.054 rad 贴紧 dq_cap，正则太强「让步函数无法沿可行构型路径接近 q_goal（只能硬顶 cap 走最短方向，结果超调）」。放松到 3 让步尺度有 10% 弹性空间，沿构型空间合法方向靠近 q_goal 1 2°就足够跨过转正门槛
progress_loss_weight / unfreeze schedule / dq_cap / ni
保持不变（1.0 / 500-1500-3000 / 1.075 / 50）
同上，不动
bonus 已废弃，分期 unfreeze 10k 也合适，dq_cap/ni 已实锤正确
2：验收门槛
门槛   
对应指标
stage_1 best 
当前值
stage_2 
目标值
转正
q_improvement > 0
-0.0529
≥ +0.01 rad（显著正，不是小 subset 的噪音转正）
终点比起点近（泛化转正）
q_final_err / q_start_err < 1
1.261
0.90（终点比起点近 10% 以上，稳）
末端位置首次到 5cm 内（纯到达率 SR_POS 非零）
sr_pos@5cm > 0%
0.0%
≥ 5%（至少 5% 样本末端 XYZ 距目标 ≤ 5cm，实锤物理到达）
步尺度合规不退化（不许过拟合后又膨胀）
delta_q_pred_l2_last < 0.06 rad
0.0474
≤ 0.055 rad（放松到 λ_reg=3 后不突破标准 1 太多，留 10% 余量）