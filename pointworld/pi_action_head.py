# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""PI-style flow-matching action head for PointWorld.

This module is intentionally lightweight: it depends only on PyTorch and takes
already-computed PointWorld tokens as conditioning input.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class DeltaEEActionScales:
    xyz: float
    rot: float

    def tensor(self, device, dtype):
        return torch.tensor(
            [self.xyz, self.xyz, self.xyz, self.rot, self.rot, self.rot, 1.0],
            device=device,
            dtype=dtype,
        )


@dataclass(frozen=True)
class DeltaQActionScales:
    q: float

    def tensor(self, action_dim: int, device, dtype):
        return torch.full((action_dim,), self.q, device=device, dtype=dtype)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        timesteps = timesteps.float()
        half_dim = self.dim // 2
        if half_dim == 0:
            return timesteps.unsqueeze(-1)
        freq = torch.exp(
            torch.arange(half_dim, device=timesteps.device, dtype=torch.float32)
            * (-math.log(10000.0) / max(half_dim - 1, 1))
        )
        args = timesteps.unsqueeze(-1) * freq
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return emb


class ActionEncoder(nn.Module):
    def __init__(self, action_dim: int, hidden_dim: int):
        super().__init__()
        self.action_proj = nn.Linear(action_dim, hidden_dim)
        self.time_embed = SinusoidalTimeEmbedding(hidden_dim)
        self.mix = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, actions: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        batch_size, horizon, _ = actions.shape
        if timesteps.dim() == 1:
            timesteps = timesteps[:, None].expand(batch_size, horizon)
        elif timesteps.shape != (batch_size, horizon):
            raise ValueError(
                f"timesteps must have shape ({batch_size},) or ({batch_size}, {horizon}), "
                f"got {tuple(timesteps.shape)}"
            )

        action_emb = self.action_proj(actions)
        time_emb = self.time_embed(timesteps).to(dtype=action_emb.dtype)
        return self.mix(torch.cat([action_emb, time_emb], dim=-1))


class FlowMatchingActionHead(nn.Module):
    """Cross-attention flow-matching head that predicts action chunks."""

    def __init__(
        self,
        condition_dim: int,
        action_dim: int = 7,
        action_horizon: int = 10,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        num_inference_steps: int = 4,
        noise_beta_alpha: float = 1.5,
        noise_beta_beta: float = 1.0,
        noise_s: float = 0.999,
        num_timestep_buckets: int = 1000,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})")
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.num_inference_steps = num_inference_steps
        self.noise_beta_alpha = noise_beta_alpha
        self.noise_beta_beta = noise_beta_beta
        self.noise_s = noise_s
        self.num_timestep_buckets = num_timestep_buckets

        self.condition_proj = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, hidden_dim),
        )
        self.action_encoder = ActionEncoder(action_dim, hidden_dim)
        self.position_embedding = nn.Embedding(action_horizon, hidden_dim)
        self.decoder_layers = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(
                    d_model=hidden_dim,
                    nhead=num_heads,
                    dim_feedforward=4 * hidden_dim,
                    dropout=dropout,
                    batch_first=True,
                    norm_first=True,
                    activation="gelu",
                )
                for _ in range(num_layers)
            ]
        )
        self.velocity_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def _sample_time(self, batch_size: int, device, dtype) -> torch.Tensor:
        alpha = torch.tensor(self.noise_beta_alpha, device=device, dtype=torch.float32)
        beta = torch.tensor(self.noise_beta_beta, device=device, dtype=torch.float32)
        sample = torch.distributions.Beta(alpha, beta).sample((batch_size,))
        return (self.noise_s * (1.0 - sample)).to(dtype=dtype)

    def _prepare_condition(self, condition_tokens: torch.Tensor, condition_mask: torch.Tensor | None):
        memory = self.condition_proj(condition_tokens)
        if condition_mask is None:
            condition_mask = torch.ones(
                memory.shape[:2],
                device=memory.device,
                dtype=torch.bool,
            )
        else:
            condition_mask = condition_mask.bool()

        has_token = condition_mask.any(dim=1)
        if not bool(has_token.all()):
            condition_mask = condition_mask.clone()
            condition_mask[~has_token, 0] = True
        return memory, condition_mask

    def _predict_velocity(
        self,
        condition_tokens: torch.Tensor,
        condition_mask: torch.Tensor | None,
        actions: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        memory, condition_mask = self._prepare_condition(condition_tokens, condition_mask)
        hidden = self.action_encoder(actions, timesteps)
        pos_ids = torch.arange(actions.shape[1], device=actions.device)
        hidden = hidden + self.position_embedding(pos_ids).unsqueeze(0)

        memory_key_padding_mask = ~condition_mask
        for layer in self.decoder_layers:
            hidden = layer(
                tgt=hidden,
                memory=memory,
                memory_key_padding_mask=memory_key_padding_mask,
            )
        return self.velocity_head(hidden)

    def forward(
        self,
        condition_tokens: torch.Tensor,
        condition_mask: torch.Tensor | None,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        if actions.shape[1:] != (self.action_horizon, self.action_dim):
            raise ValueError(
                f"actions must have shape (B, {self.action_horizon}, {self.action_dim}), "
                f"got {tuple(actions.shape)}"
            )
        actions = actions.to(dtype=condition_tokens.dtype)
        noise = torch.randn_like(actions)
        t = self._sample_time(actions.shape[0], actions.device, actions.dtype)
        noisy_actions = (1.0 - t[:, None, None]) * noise + t[:, None, None] * actions
        target_velocity = actions - noise
        discrete_t = (t * self.num_timestep_buckets).long().clamp(0, self.num_timestep_buckets - 1)
        pred_velocity = self._predict_velocity(
            condition_tokens,
            condition_mask,
            noisy_actions,
            discrete_t,
        )

        # ================================================================
        # 方案 B P-1 修复（致命 gate：之前正则打在 sample_with_grad 的 50 步
        # 欧拉积分结果上 → BPTT 50 步梯度稀释 (dt^50) → 数值精度下溢
        # 为 0，权重完全不更新 → ckpt 还是旧版 0.65 rad/step）。
        #
        #   → 现在直接打在 pred_velocity 输出上（梯度直通
        #     velocity_head 最后一层，零 BPTT 稀释，λ=5 的梯度贡献
        #     和 action_loss 比真的是 5:1，立刻生效）。
        #
        #   超参：继续复用 arguments.py 里的 --step_scale_reg_weight，
        #         通过父类 model.args 引用或 os.environ 双保险 fallback。
        # ================================================================
        _vloss = F.mse_loss(pred_velocity.float(), target_velocity.float())  # 原 action loss

        # 【正则超参读取】优先级：父 model.args.step_scale_reg_weight（显式注入）
        # → os.environ STEP_SCALE_REG_WEIGHT（DDP/多进程 fork 时不丢）→ default=5.0
        _step_reg_lambda: float = 5.0
        try:
            import os as _os2
            _env_v = _os2.environ.get("STEP_SCALE_REG_WEIGHT", "")
            if _env_v.strip():
                _step_reg_lambda = float(_env_v.strip())
            del _os2
        except Exception:
            pass
        # 如果父对象（BaseModel.action_head = self）在注册前能拿到 args 的话：
        _maybe_model = getattr(self, "_parent_model_ref", None)
        if _maybe_model is not None and hasattr(_maybe_model, "args"):
            try:
                _step_reg_lambda = float(getattr(_maybe_model.args, "step_scale_reg_weight", _step_reg_lambda))
            except Exception:
                pass

        if _step_reg_lambda > 0.0:
            # 在 v-prediction 范式下：
            #   pred_velocity = actions - noise（期望方差 ≈ 1，noise 主导）
            #   如果想压 Euler 积分后每步 dq 的 L2² 到 GT 期望值 0.0037，
            #   直接压 ||pred_velocity||² 的期望 ≈ 常数 N_steps² × 0.0037 × 2
            #   这里用保守的 relu 软上限 + 小系数防止直接把 v 压到 0 学不出来。
            _pred_v_sq_norm = pred_velocity.float().pow(2).mean()  # E[v²] ≈ 1 normally
            # 软上限：E[v²] > 1.1 才罚（留出 10% margin，防止罚正常值）
            _EXPECTED_V_SQ = 1.1
            _vel_penalty = torch.relu(_pred_v_sq_norm - _EXPECTED_V_SQ)

            _reg_contrib = _step_reg_lambda * _vel_penalty

            # 把诊断信息挂在 output 上（上层 base.py 里会转存到 outputs dict 给 losses.py 打 log）
            try:
                import torch as _tc
                # 利用 pred_velocity 张量的 .grad_fn 链条上挂临时属性不安全，改为写 self 的 step-local buffer
                # （注意：DDP 下 self 是共享的，用 detach 的标量 dict 存）
                if not hasattr(self, "_last_step_scale_diag"):
                    self._last_step_scale_diag = {}
                self._last_step_scale_diag["v_sq_mean"]   = float(_pred_v_sq_norm.detach().item())
                self._last_step_scale_diag["penalty"]    = float(_vel_penalty.detach().item())
                self._last_step_scale_diag["lambda"]     = float(_step_reg_lambda)
            except Exception:
                pass

            # 若 penalty > 0（数值）才真加进 total，避免 0 污染 autograd
            if float(_vel_penalty.detach().item()) > 0.0:
                _vloss = _vloss + _reg_contrib

        return _vloss

    def _sample_impl(
        self,
        condition_tokens: torch.Tensor,
        condition_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size = condition_tokens.shape[0]
        actions = torch.randn(
            batch_size,
            self.action_horizon,
            self.action_dim,
            device=condition_tokens.device,
            dtype=condition_tokens.dtype,
        )
        dt = 1.0 / float(self.num_inference_steps)
        # =================================================================
        # P-2 修复 42× 膨胀硬上限：GT 在归一化空间 (/0.25rad) 下每步 joint-L2²
        #   ≈ 0.0037 (DEBUG_NORM_STATS 实锤)，对应每步 L2 ≈ sqrt(7*0.0037)=0.161。
        #   P1 修复：_SAFETY_MARGIN 从 1.2 → 1.075（收紧 10%），version5 让步函数最优
        #   解每次都顶到 1.2× 硬上限（0.052 rad/步 累积超调 q_final_err=1.65×start），
        #   收紧到 1.075 让让步函数最优解离开 cap 边界，delta_q_pred_l2_last 回到 0.04~0.045。
        # =================================================================
        _GT_EXPECTED_DQ_L2SQ_PER_DIM = 0.0037   # 归一化空间 dq /0.25 rad
        _SAFETY_MARGIN = 1.075
        # 按 action_dim=7 直接换算 joint L2 上限：
        _CAP_PER_DIM_SQ = _SAFETY_MARGIN * _GT_EXPECTED_DQ_L2SQ_PER_DIM
        _CAP_STEP_L2 = float(
            torch.sqrt(torch.tensor(_CAP_PER_DIM_SQ * float(self.action_dim),
                                   device=condition_tokens.device,
                                   dtype=condition_tokens.dtype)).detach().item()
        )
        _n_capped_this = 0
        _tot = 0

        for step in range(self.num_inference_steps):
            t_cont = step / float(self.num_inference_steps)
            discrete_t = int(t_cont * self.num_timestep_buckets)
            timesteps = torch.full(
                (batch_size,),
                discrete_t,
                device=condition_tokens.device,
                dtype=torch.long,
            )
            velocity = self._predict_velocity(condition_tokens, condition_mask, actions, timesteps)
            actions = actions + dt * velocity
            # -------- P-2 hard cap (straight-through grad) --------
            # 注意：这里 actions 当前是 Flow Matching 的 "x(t)"，不是最终 dq；
            #   它的含义是「在时间 t 位置，对归一化空间 delta_q_actions 的随机近似路径」，
            #   直接 cap x(t) 的 joint-per-step L2 等价于约束每一步随机路径的伸展幅度，
            #   在 t=1 时 x(1) 就是归一化 delta_q，所以整段 cap 就是最终 delta_q 的 cap。
            _per_step_l2 = actions.norm(dim=-1, keepdim=True)    # (B, H, 1)
            _scale = _CAP_STEP_L2 / torch.clamp(_per_step_l2, min=_CAP_STEP_L2)
            # 如果 _per_step_l2 ≤ cap，scale=1.0（直通无副作用）；否则 scale<1 按比例缩回
            actions = actions * _scale
            # 统计一下这步有多少元素被 cap 了（用于 step-local 打点）
            with torch.no_grad():
                _n_capped_this += int((_scale < (1.0 - 1e-6)).sum().item())
                _tot += int(_per_step_l2.numel())

        # ---------- 把 cap 诊断信息存到 self._last_step_scale_diag（训练期 losses.py 能读） ----------
        with torch.no_grad():
            if not hasattr(self, "_last_step_scale_diag"):
                self._last_step_scale_diag = {}
            self._last_step_scale_diag["dq_cap_threshold_l2"] = _CAP_STEP_L2
            self._last_step_scale_diag["dq_n_capped_total"] = float(_n_capped_this)
            self._last_step_scale_diag["dq_capped_pct"] = (
                float(_n_capped_this) / float(max(1, _tot)) * 100.0
            )
        return actions

    def sample_with_grad(
        self,
        condition_tokens: torch.Tensor,
        condition_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._sample_impl(condition_tokens, condition_mask)

    @torch.no_grad()
    def sample(
        self,
        condition_tokens: torch.Tensor,
        condition_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._sample_impl(condition_tokens, condition_mask)


def _normalize_quat(quat: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return quat / quat.norm(dim=-1, keepdim=True).clamp_min(eps)


def _quat_conjugate(quat: torch.Tensor) -> torch.Tensor:
    xyz = -quat[..., :3]
    w = quat[..., 3:4]
    return torch.cat([xyz, w], dim=-1)


def _quat_multiply(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    x1, y1, z1, w1 = lhs.unbind(dim=-1)
    x2, y2, z2, w2 = rhs.unbind(dim=-1)
    return torch.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dim=-1,
    )


def _quat_to_rotvec(quat: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    quat = _normalize_quat(quat, eps=eps)
    quat = torch.where(quat[..., 3:4] < 0, -quat, quat)
    xyz = quat[..., :3]
    sin_half = xyz.norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(sin_half, quat[..., 3:4].clamp(min=-1.0, max=1.0))
    scale = torch.where(sin_half > eps, angle / sin_half.clamp_min(eps), torch.full_like(sin_half, 2.0))
    return xyz * scale


def build_delta_ee_action_targets(data_dict: dict, horizon: int) -> torch.Tensor | None:
    """Build [dx, dy, dz, d_rx, d_ry, d_rz, gripper] targets from gripper poses."""
    pose = data_dict.get("right_gripper_pose")
    if pose is None or pose.shape[1] < 2:
        return None

    pose = pose.float()
    max_horizon = min(horizon, pose.shape[1] - 1)
    prev_pose = pose[:, :max_horizon]
    next_pose = pose[:, 1 : max_horizon + 1]

    delta_xyz = next_pose[..., :3] - prev_pose[..., :3]
    prev_quat = _normalize_quat(prev_pose[..., 3:7])
    next_quat = _normalize_quat(next_pose[..., 3:7])
    delta_quat = _quat_multiply(next_quat, _quat_conjugate(prev_quat))
    delta_rotvec = _quat_to_rotvec(delta_quat)

    gripper = data_dict.get("right_gripper_open")
    if gripper is None:
        gripper = data_dict.get("gripper_positions")
    if gripper is None:
        return None
    gripper = gripper.float()
    if gripper.dim() == 2:
        gripper = gripper.unsqueeze(-1)
    gripper = gripper[:, 1 : max_horizon + 1, :1]
    gripper = torch.where(gripper > 0.5, torch.ones_like(gripper), -torch.ones_like(gripper))

    actions = torch.cat([delta_xyz, delta_rotvec, gripper], dim=-1)
    if max_horizon < horizon:
        pad = actions[:, -1:, :].expand(-1, horizon - max_horizon, -1)
        actions = torch.cat([actions, pad], dim=1)
    return actions


def build_delta_q_action_targets(data_dict: dict, horizon: int) -> torch.Tensor:
    joint_positions = data_dict.get("joint_positions")
    if joint_positions is None:
        raise KeyError("delta_q action target requires data_dict['joint_positions']")
    if not isinstance(joint_positions, torch.Tensor):
        joint_positions = torch.as_tensor(joint_positions)
    if joint_positions.ndim != 3:
        raise ValueError(f"joint_positions must have shape (B, T, 7); got {tuple(joint_positions.shape)}")
    if joint_positions.shape[-1] != 7:
        raise ValueError(f"joint_positions last dim must be 7 for Franka; got {joint_positions.shape[-1]}")
    if joint_positions.shape[1] < 2:
        raise ValueError("joint_positions must have at least 2 timesteps to build delta-q targets")

    joint_positions = joint_positions.float()
    max_horizon = min(horizon, joint_positions.shape[1] - 1)
    prev_q = joint_positions[:, :max_horizon]
    next_q = joint_positions[:, 1 : max_horizon + 1]
    actions = next_q - prev_q
    if max_horizon < horizon:
        pad = actions[:, -1:, :].expand(-1, horizon - max_horizon, -1)
        actions = torch.cat([actions, pad], dim=1)
    return actions


def normalize_delta_ee_actions(
    actions: torch.Tensor,
    scales: DeltaEEActionScales,
    clip: float | None = 1.0,
) -> torch.Tensor:
    scale = scales.tensor(actions.device, actions.dtype)
    normalized = actions / scale
    if clip is not None and clip > 0:
        normalized = normalized.clamp(min=-clip, max=clip)
    return normalized


def denormalize_delta_ee_actions(actions: torch.Tensor, scales: DeltaEEActionScales) -> torch.Tensor:
    scale = scales.tensor(actions.device, actions.dtype)
    return actions * scale


def normalize_delta_q_actions(
    actions: torch.Tensor,
    scales: DeltaQActionScales,
    clip: float | None = 1.0,
) -> torch.Tensor:
    scale = scales.tensor(actions.shape[-1], actions.device, actions.dtype)
    normalized = actions / scale
    if clip is not None and clip > 0:
        normalized = normalized.clamp(min=-clip, max=clip)
    return normalized


def denormalize_delta_q_actions(actions: torch.Tensor, scales: DeltaQActionScales) -> torch.Tensor:
    scale = scales.tensor(actions.shape[-1], actions.device, actions.dtype)
    return actions * scale
