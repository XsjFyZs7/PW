# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import json
import math
from datetime import datetime
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm

# Make repo imports work when run from the project root.
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arguments import parse_args, DOMAIN_TO_DATA_DIR  # noqa: E402
from utils import resolve_default_robot_urdf  # noqa: E402
from dataset_components.dataloader import build_dataloader  # noqa: E402
from dataset_components.constants import RELEASE_EVAL_SPLITS  # noqa: E402
from pointworld.base import BaseModel  # noqa: E402
from pointworld.losses import (  # noqa: E402
    _rollout_terminal_delta_q_joints,
    _rollout_terminal_delta_ee_pose,
    _normalize_quat,
    _quat_multiply,
    _quat_conjugate,
    _quat_to_rotvec,
    _rotvec_to_quat,
)
from training.checkpointing import load_checkpoint_from_path  # noqa: E402
from pointworld.checkpoint_contract import (  # noqa: E402
    apply_model_contract_to_args,
    read_checkpoint_contract,
    train_domains_from_data_contract,
)


# --------------------------------------------------------------------
# small metric stats helper (matches evaluation/metrics.py flavour)
# --------------------------------------------------------------------
class _Stat:
    __slots__ = ("w", "s", "s2", "min", "max")

    def __init__(self):
        self.w = 0.0
        self.s = 0.0
        self.s2 = 0.0
        self.min = None
        self.max = None

    def update(self, value, weight=1.0):
        if value is None:
            return
        v = float(value)
        if not math.isfinite(v):
            return
        self.w += float(weight)
        self.s += v * float(weight)
        self.s2 += v * v * float(weight)
        self.min = v if self.min is None else min(self.min, v)
        self.max = v if self.max is None else max(self.max, v)

    def mean(self):
        return 0.0 if self.w <= 0 else self.s / self.w

    def var(self):
        if self.w <= 0:
            return 0.0
        m = self.mean()
        return max(0.0, self.s2 / self.w - m * m)

    def std(self):
        return math.sqrt(self.var())

    def std_err(self):
        if self.w <= 0:
            return 0.0
        return self.std() / math.sqrt(self.w)

    def to_dict(self):
        if self.w <= 0:
            return dict(mean=0.0, std=0.0, std_err=0.0, min=0.0, max=0.0, count=0)
        return dict(
            mean=float(self.mean()),
            std=float(self.std()),
            std_err=float(self.std_err()),
            min=float(self.min if self.min is not None else 0.0),
            max=float(self.max if self.max is not None else 0.0),
            count=int(round(self.w)),
        )


# --------------------------------------------------------------------
# threshold parsing + util
# --------------------------------------------------------------------
def _parse_float_list(s: str):
    parts = [p.strip() for p in str(s).split(",") if p.strip()]
    return [float(p) for p in parts]


def _as_float_tensor(x, device, dtype):
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.tensor(np.asarray(x), device=device, dtype=dtype)


def _goal_pose_2d(goal_pose):
    if isinstance(goal_pose, torch.Tensor):
        g = goal_pose
    else:
        g = torch.tensor(np.asarray(goal_pose))
    if g.ndim == 3 and g.shape[1] == 1:
        g = g.squeeze(1)
    return g


# --------------------------------------------------------------------
# metric computation (per batch)
# --------------------------------------------------------------------
# Franka Panda + Robotiq 2F85 解析 FK（delta_q 路径下 SR_POS MISSING 根治）
# 参考 urdf: assets/franka_description/franka_panda_robotiq_2f85.urdf
# --------------------------------------------------------------------
def _axis_angle_to_rotmat(axis, angle, device, dtype):
    """Rodrigues 公式：单位轴(axis, shape [3]) + 标量 angle → 旋转矩阵 [3,3]。"""
    axis = axis.to(device=device, dtype=dtype)
    K = torch.tensor([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ], device=device, dtype=dtype)
    c = torch.cos(angle); s = torch.sin(angle); ci = 1.0 - c
    return torch.eye(3, device=device, dtype=dtype) + s * K + ci * (K @ K)


def _rpy_to_rotmat(rpy, device, dtype):
    """URDF 约定 rpy = roll(x)→pitch(y)→yaw(z)，按 Rz(y)*Ry(p)*Rx(r) 组合 → 3x3 矩阵。"""
    r, p, y = rpy[0], rpy[1], rpy[2]
    # 每个轴单独算 3x3，相乘顺序 R = Rz(y) @ Ry(p) @ Rx(r)（固定角对应 intrinsic y-p-r = extrinsic r-p-y，正好匹配 URDF <origin rpy>）
    cR, sR = torch.cos(r), torch.sin(r)
    Rx = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, cR, -sR],
        [0.0, sR, cR],
    ], device=device, dtype=dtype)
    cP, sP = torch.cos(p), torch.sin(p)
    Ry = torch.tensor([
        [cP, 0.0, sP],
        [0.0, 1.0, 0.0],
        [-sP, 0.0, cP],
    ], device=device, dtype=dtype)
    cY, sY = torch.cos(y), torch.sin(y)
    Rz = torch.tensor([
        [cY, -sY, 0.0],
        [sY, cY, 0.0],
        [0.0, 0.0, 1.0],
    ], device=device, dtype=dtype)
    return Rz @ Ry @ Rx


def _rotmat_to_quat(R):
    """3x3 旋转矩阵 → 四元数 [x,y,z,w]（和现有 _normalize_quat / _quat_multiply 约定 xyzw 对齐）。
    数值稳定 Shepperd 法：挑最大对角元开方，避免近奇异时数值崩。"""
    # R shape 必须 [3,3]
    m00, m01, m02 = R[0, 0], R[0, 1], R[0, 2]
    m10, m11, m12 = R[1, 0], R[1, 1], R[1, 2]
    m20, m21, m22 = R[2, 0], R[2, 1], R[2, 2]
    trace = m00 + m11 + m22
    if trace > 0:
        s = 0.5 / torch.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (m21 - m12) * s
        y = (m02 - m20) * s
        z = (m10 - m01) * s
    elif (m00 > m11) and (m00 > m22):
        s = 2.0 * torch.sqrt(1.0 + m00 - m11 - m22)
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = 2.0 * torch.sqrt(1.0 + m11 - m00 - m22)
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = 2.0 * torch.sqrt(1.0 + m22 - m00 - m11)
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    return torch.stack([x, y, z, w], dim=-1)


def _fk_panda_robotiq_gripper_pose(q, device, dtype):
    """Franka Panda 7DOF 解析 FK：输入 joint angles q（shape [B, 7] rad），
    输出 robotiq_85_base_link 的 (xyz [B,3], quat [B,4] xyzw)。
    URDF chain：panda_link0 → j1..j7 → panda_joint8 fixed(+0.107m z) → camera_mount(identity fixed) → gripper_mount fixed rpy=0,0,1.57 yaw。"""
    B = q.shape[0]
    pi = math.pi
    # ====== 关节表：(xyz_m, rpy_rad, axis_3d, is_revolute)  单位：m, rad ======
    # 顺序严格 franka_panda_robotiq_2f85.urdf 关节顺序
    joints = [
        # panda_joint1  R
        (torch.tensor([0.0, 0.0, 0.333], device=device, dtype=dtype),
         torch.tensor([0.0, 0.0, 0.0], device=device, dtype=dtype),
         torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype), True),
        # panda_joint2  R  rpy=-π/2,0,0
        (torch.tensor([0.0, 0.0, 0.0], device=device, dtype=dtype),
         torch.tensor([-pi / 2.0, 0.0, 0.0], device=device, dtype=dtype),
         torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype), True),
        # panda_joint3  R  rpy=+π/2,0,0  xyz=0,-0.316,0
        (torch.tensor([0.0, -0.316, 0.0], device=device, dtype=dtype),
         torch.tensor([pi / 2.0, 0.0, 0.0], device=device, dtype=dtype),
         torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype), True),
        # panda_joint4  R  xyz=+0.0825,0,0  rpy=+π/2,0,0
        (torch.tensor([0.0825, 0.0, 0.0], device=device, dtype=dtype),
         torch.tensor([pi / 2.0, 0.0, 0.0], device=device, dtype=dtype),
         torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype), True),
        # panda_joint5  R  xyz=-0.0825, 0.384, 0  rpy=-π/2,0,0
        (torch.tensor([-0.0825, 0.384, 0.0], device=device, dtype=dtype),
         torch.tensor([-pi / 2.0, 0.0, 0.0], device=device, dtype=dtype),
         torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype), True),
        # panda_joint6  R  identity xyz/rpy  rpy=+π/2,0,0
        (torch.tensor([0.0, 0.0, 0.0], device=device, dtype=dtype),
         torch.tensor([pi / 2.0, 0.0, 0.0], device=device, dtype=dtype),
         torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype), True),
        # panda_joint7  R  xyz=+0.088,0,0  rpy=+π/2,0,0
        (torch.tensor([0.088, 0.0, 0.0], device=device, dtype=dtype),
         torch.tensor([pi / 2.0, 0.0, 0.0], device=device, dtype=dtype),
         torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype), True),
        # panda_joint8 fixed xyz=0,0,0.107
        (torch.tensor([0.0, 0.0, 0.107], device=device, dtype=dtype),
         torch.tensor([0.0, 0.0, 0.0], device=device, dtype=dtype),
         torch.zeros(3, device=device, dtype=dtype), False),
        # camera_mount_joint fixed identity
        (torch.zeros(3, device=device, dtype=dtype),
         torch.zeros(3, device=device, dtype=dtype),
         torch.zeros(3, device=device, dtype=dtype), False),
        # gripper_mount_joint fixed rpy=0,0,1.57 yaw
        (torch.zeros(3, device=device, dtype=dtype),
         torch.tensor([0.0, 0.0, 1.57], device=device, dtype=dtype),
         torch.zeros(3, device=device, dtype=dtype), False),
    ]
    # 向量化批量 batch dim=B
    xyz_out = torch.zeros(B, 3, device=device, dtype=dtype)
    quat_out = torch.zeros(B, 4, device=device, dtype=dtype)
    for b in range(B):
        T_R = torch.eye(3, device=device, dtype=dtype)
        T_t = torch.zeros(3, device=device, dtype=dtype)
        for j_idx, (t0_rpy_xyz, t1_rpy_rpy, ax, is_R) in enumerate(joints):
            # 1) 先转 URDF 里 origin 的 rpy（固定旋转）→ R_fixed, t_fixed = xyz
            R_fix = _rpy_to_rotmat(t1_rpy_rpy, device, dtype)
            t_fix = t0_rpy_xyz
            # 2) revolute 关节：绕 joint 轴在 URDF 当前 link 局部坐标系下，URDF 约定 revolute axis 在 child link 局部系下；标准 DH 约定：先 apply origin 固定变换（把 joint frame 放到 origin 位置），再 apply revolute 旋转（绕 origin frame 的 axis 旋转 q）。
            if is_R:
                theta = q[b, j_idx]  # j_idx 0..6（7 个 revolute）
                R_joint = _axis_angle_to_rotmat(ax, theta, device, dtype)
                # 组合：当前变换 → parent T 先乘 T_joint = [R_fix, t_fix; 0 1] * [R_joint, 0; 0 1] = [R_fix @ R_joint, t_fix]
                R_this = R_fix @ R_joint
                t_this = t_fix
            else:
                R_this = R_fix
                t_this = t_fix
            # 累积：T = T_old * T_this（URDF link 串联）
            T_R_new = T_R @ R_this
            T_t_new = T_R @ t_this + T_t
            T_R, T_t = T_R_new, T_t_new
        xyz_out[b, :] = T_t
        quat_out[b, :] = _rotmat_to_quat(T_R)
    # 归一化 quat（数值误差）
    quat_out = _normalize_quat(quat_out)
    return xyz_out, quat_out


# --------------------------------------------------------------------
@torch.no_grad()
def compute_batch_action_metrics(batch, outputs, args, target_space, success_cfg):
    """Return a flat dict[str, float] of per-batch metrics aggregated over B.

    This function does NOT require any world-branch outputs. It only uses:
      * batch['joint_positions'], batch['goal_gripper_pose'], batch['right_gripper_pose']
      * outputs['delta_q_actions'] / ['delta_ee_actions'] (denormalized actions)
      * outputs['delta_q_action_targets'] / ['delta_ee_action_targets'] (if available)
      * outputs['_world_branch_ran'], outputs.get('_world_branch_skipped_for_confidence')
    """
    m = {}
    # Resolve compute device robustly: outputs/batch may contain bool/int/float
    # metadata (e.g. _world_branch_ran) alongside tensors, so do not assume the
    # first dict value is a torch.Tensor.
    device: torch.device | None = None
    if outputs:
        for v in outputs.values():
            if isinstance(v, torch.Tensor):
                device = v.device
                break
    if device is None:
        for v in batch.values():
            if isinstance(v, torch.Tensor):
                device = v.device
                break
    if device is None:
        device = torch.device(args.device) if isinstance(args.device, str) else args.device
    dtype = torch.float32

    # Shared value-normalization helpers (must be defined BEFORE any section uses
    # them). These accept Python scalars / np.ndarrays / torch.Tensors and always
    # return a tensor on `device` with the requested dtype, or a bool mask tensor
    # shaped to broadcast cleanly with other per-sample tensors (shape (B,1)).
    def _as_float_tensor(v, dev=device, dt=dtype):
        if isinstance(v, torch.Tensor):
            return v.to(device=dev, dtype=dt)
        arr = np.asarray(v)
        if arr.dtype == object:
            arr = arr.astype(np.float32)
        return torch.from_numpy(arr).to(device=dev, dtype=dt)

    def _as_bool_mask_tensor(v, dev=device):
        """Return (B,1) bool tensor usable with other per-sample masks."""
        if isinstance(v, torch.Tensor):
            t = v.to(device=dev, dtype=torch.bool)
        else:
            arr = np.asarray(v)
            if arr.dtype == object:
                arr = arr.astype(bool)
            t = torch.from_numpy(arr).to(device=dev, dtype=torch.bool)
        if t.ndim == 0:
            # scalar/batch-global flag -> broadcast to (1,1)
            t = t.reshape(1, 1)
        elif t.ndim == 1:
            # (B,) mask -> (B,1)
            t = t.reshape(t.shape[0], 1)
        return t

    def _any_truthy(v) -> bool:
        if isinstance(v, torch.Tensor):
            return bool(v.reshape(-1).any().item()) if v.numel() > 0 else False
        if isinstance(v, np.ndarray):
            return bool(v.reshape(-1).any()) if v.size > 0 else False
        return bool(v)

    def _safe_float_mean(v, dev=device, dt=dtype):
        if v is None:
            return None
        t = _as_float_tensor(v, dev, dt)
        return float(t.mean().item()) if t.numel() > 0 else None

    # ============================================================================
    # 🔬 DEBUG_NORM_STATS=1 — P0 全饱和占比排查（questions.md Phase 2-B 第 1 条）
    # ----------------------------------------------------------------------------
    # 注意：此代码块必须放在 helper 定义之后（_as_float_tensor 已可调用）。上一轮
    # 因为位置插错导致 UnboundLocalError。若未来再改插入位置，务必保持在 helper 之后。
    #
    # 双保险：优先用 _as_float_tensor（统一 device/dtype），若因极端情况 helper 函数名
    # 改变（例如将来重构改名），自动 fallback 到内联 numpy→torch 转换，避免崩。
    # ============================================================================
    if os.environ.get("DEBUG_NORM_STATS", "").strip() in ("1", "true", "True", "yes"):
        _joints_raw = batch.get("joint_positions")
        _dq_pred = outputs.get("delta_q_actions") if isinstance(outputs, dict) else None
        if _joints_raw is not None and _dq_pred is not None:
            try:
                _jt = _as_float_tensor(_joints_raw, device, dtype)
            except NameError:
                # Fallback：极端情况下 helper 名字重构了，直接内联转换，保证 debug 代码不崩
                if isinstance(_joints_raw, torch.Tensor):
                    _jt = _joints_raw.to(device=device, dtype=dtype)
                else:
                    import numpy as _np_debug
                    _arr = _np_debug.asarray(_joints_raw)
                    if _arr.dtype == object:
                        _arr = _arr.astype(_np_debug.float32)
                    _jt = torch.from_numpy(_arr).to(device=device, dtype=dtype)
            if _jt.ndim == 3 and _jt.shape[-1] == 7 and _jt.shape[1] >= 2:
                _Bp, _Tj, _ = _jt.shape
                _H_debug = int(_dq_pred.shape[1]) if hasattr(_dq_pred, "shape") and len(_dq_pred.shape) >= 2 else 10
                _max_h = min(_H_debug, _Tj - 1)
                if _max_h >= 1:
                    _dq_raw_gt = _jt[:, 1:_max_h + 1] - _jt[:, :_max_h]
                    # Normalize: / 0.25 (default DeltaQActionScales.q). If you overrode
                    # this via CLI args during training, change the constant below.
                    _dq_norm_gt = _dq_raw_gt / 0.25
                    if _dq_norm_gt.shape[1] < _H_debug:
                        _pad_h = _H_debug - _dq_norm_gt.shape[1]
                        _dq_norm_gt = torch.cat(
                            [_dq_norm_gt, _dq_norm_gt[:, -1:, :].expand(-1, _pad_h, -1)],
                            dim=1,
                        )
                    # Clip: ±1.0, same as normalize_delta_q_actions default clip=1.0.
                    # Compute sat on the ORIGINAL (unclipped) norm; clipped tensor is only
                    # kept for reference (equal if saturation == 0).
                    _abs_mean = float(_dq_norm_gt.abs().mean().item()) if _dq_norm_gt.numel() > 0 else 0.0
                    _abs_max  = float(_dq_norm_gt.abs().max().item())  if _dq_norm_gt.numel() > 0 else 0.0
                    _sat_cnt  = int((_dq_norm_gt.abs() >= 0.999).sum().item())
                    _sat_pct  = 100.0 * _sat_cnt / _dq_norm_gt.numel() if _dq_norm_gt.numel() > 0 else 0.0
                    print(
                        f"[DEBUG norm_stats] B={_Bp:>3d}  "
                        f"GT dq_norm abs.mean={_abs_mean:.5f}  |"
                        f"clip(>=0.999)|={_sat_pct:>5.2f}%  "
                        f"abs.max={_abs_max:.4f}",
                        flush=True,
                    )
                    # Emit into metrics so downstream JSON readers can diagnose without
                    # grepping the raw log stream.
                    m["_debug/dq_norm_gt_abs_mean"] = float(_abs_mean)
                    m["_debug/dq_norm_gt_saturation_pct"] = float(_sat_pct)
                    m["_debug/dq_norm_gt_abs_max"]  = float(_abs_max)

    has_q = "delta_q_actions" in outputs
    has_ee = "delta_ee_actions" in outputs

    # ========================================================================
    # GT-ACTION BINARY-SEARCH DEBUG HOOK (OVERRIDE_Q_ACTION_WITH_GT=1)
    # ------------------------------------------------------------------------
    # 【位置说明】本 hook 必须放在「action fidelity 指标计算之前」执行，
    # 否则 action/delta_q_pred_l2_last 读到的是模型原始预测的 0.65 rad，
    # 而 goal/q_improvement 读到的是 GT 替换后的 0.015 rad，二者口径错位，
    # 对照组 A 的 0.643 rad 就是这个顺序 bug 制造的假值。
    # ========================================================================
    joints_for_hook = batch.get("joint_positions")
    _hook_ran_on_q = False
    if os.environ.get("OVERRIDE_Q_ACTION_WITH_GT", "").strip() in ("1", "true", "True", "yes"):
        if joints_for_hook is not None and has_q:
            _jh_t = _as_float_tensor(joints_for_hook, device, dtype)
            if _jh_t.ndim == 3 and _jh_t.shape[-1] == 7:
                _Bj, _Tj, _ = _jh_t.shape
                _Ha = outputs["delta_q_actions"].shape[1]
                if _Tj >= _Ha + 1:
                    # 严格对齐训练期 build_delta_q_action_targets() 公式：
                    #   dq[t] = joints[t+1] - joints[t],  t = 0..H-1
                    #   dq[H-1] = 最后一帧用 H-2（pad 相同方向，和训练期一致）
                    _gt_dq = _jh_t.new_zeros((_Bj, _Ha, 7))
                    _n_forward = min(_Ha, _Tj - 1)
                    _gt_dq[:, :_n_forward, :] = (
                        _jh_t[:, 1:_n_forward + 1, :] - _jh_t[:, :_n_forward, :]
                    )
                    if _n_forward < _Ha:
                        _gt_dq[:, _n_forward:, :] = _gt_dq[:, _n_forward - 1 : _n_forward, :]
                    _cur_pred = outputs["delta_q_actions"].to(device=device, dtype=dtype)
                    if tuple(_gt_dq.shape) == tuple(_cur_pred.shape):
                        _gt_dq = _gt_dq.to(device=_cur_pred.device, dtype=_cur_pred.dtype)
                        # 直接覆写 outputs["delta_q_actions"]，让后面所有指标
                        # （action fidelity · goal/success · q_improvement）全走 GT 值。
                        # 这样口径 100% 对齐。
                        outputs["delta_q_actions"] = _gt_dq
                        m["_debug/override_q_action_with_gt"] = 1.0
                        _hook_ran_on_q = True

    # ------------------------------------------------------------
    # (1) action fidelity (joint and/or ee)
    # ------------------------------------------------------------
    if has_q:
        pred_q = outputs["delta_q_actions"].to(device=device, dtype=dtype)  # (B,H,7)
        if _hook_ran_on_q:
            # --- 【GT oracle override 口径修正】---
            # override 之后 pred_q = GT action target，此时 action fidelity 的
            # tgt_q 应当 = pred_q（否则用旧 tgt（可能是 normalization space 的？）
            # 算出来的 fidelity 非零完全是假的）。直接强制 tgt_q = pred_q，
            # 让 l2_last / mae = 0，符合 oracle 语义。
            tgt_q = pred_q.clone()
        else:
            tgt_q = outputs.get("delta_q_action_targets")
            if tgt_q is not None:
                tgt_q = tgt_q.to(device=device, dtype=dtype)
            H = min(pred_q.shape[1], tgt_q.shape[1])
            err = (pred_q[:, :H, :] - tgt_q[:, :H, :]).abs() if target_space != "l2" \
                else (pred_q[:, :H, :] - tgt_q[:, :H, :])
            # L2 over action dim, average over horizon
            l2 = torch.linalg.norm(pred_q[:, :H, :] - tgt_q[:, :H, :], dim=-1)  # (B,H)
            m["action/delta_q_pred_l2"] = float(l2.mean().item())
            if H >= 1:
                m["action/delta_q_pred_l2_last"] = float(l2[:, -1].mean().item())
            mae = torch.abs(pred_q[:, :H, :] - tgt_q[:, :H, :]).mean(dim=-1)
            m["action/delta_q_pred_mae"] = float(mae.mean().item())

    if has_ee:
        pred_ee = outputs["delta_ee_actions"].to(device=device, dtype=dtype)
        tgt_ee = outputs.get("delta_ee_action_targets")
        if tgt_ee is not None:
            tgt_ee = tgt_ee.to(device=device, dtype=dtype)
            H = min(pred_ee.shape[1], tgt_ee.shape[1])
            # Position: direct L2 over xyz (euclidean translation error per step)
            xyz_err = torch.linalg.norm(
                pred_ee[:, :H, :3] - tgt_ee[:, :H, :3], dim=-1
            )
            # Rotation: use the same rotvec-distance geometry as goal/progress losses
            # (see _compute_goal_progress_losses_ee + _rollout_terminal_delta_ee_pose).
            # This avoids comparing raw 6D delta vectors across different action norms,
            # and guarantees the fidelity metric shares the angular semantics used by
            # goal/rot supervision.
            pred_rotvec = pred_ee[:, :H, 3:6].reshape(-1, 3)
            tgt_rotvec = tgt_ee[:, :H, 3:6].reshape(-1, 3)
            pred_quat = _rotvec_to_quat(pred_rotvec)
            tgt_quat = _rotvec_to_quat(tgt_rotvec)
            delta_quat = _quat_multiply(tgt_quat, _quat_conjugate(pred_quat))
            rot_err_flat = torch.linalg.norm(
                _quat_to_rotvec(delta_quat, eps=1e-8), dim=-1
            )
            rot_err = rot_err_flat.reshape(-1, H)

            m["action/delta_ee_pred_xyz_l2"] = float(xyz_err.mean().item())
            m["action/delta_ee_pred_rot_rotvec_l2"] = float(rot_err.mean().item())
            # Legacy synonym so existing consumers still read the shorter key; values
            # are now geometry-consistent (rotvec distance, not 6D raw difference).
            m["action/delta_ee_pred_rot_l2"] = float(rot_err.mean().item())

    # ------------------------------------------------------------
    # (2) goal/progress + success rate (joint-space preferred for P1-A §10)
    # ------------------------------------------------------------
    joints = batch.get("joint_positions")
    goal_gripper = batch.get("goal_gripper_pose")
    right_gripper = batch.get("right_gripper_pose")

    # ========================================================================
    # GT-ACTION BINARY-SEARCH DEBUG HOOK (OVERRIDE_Q_ACTION_WITH_GT=1)
    # ------------------------------------------------------------------------
    # Purpose:
    #   We want to distinguish whether `goal/q_improvement < 0` comes from
    #   (a) the evaluation pipeline itself (q_goal definition falls on a
    #       back-swing frame / rollout bug) — pipeline bug,
    #   or
    #   (b) the trained weights producing the wrong gradient direction —
    #       training-time bug.
    #
    #   PointWorld's vanilla pretrained ckpts do NOT include pi_action_head
    #   parameters (the action head is a local downstream addition), so a
    #   "model-best vs version1" cross-check cannot be run directly. Instead
    #   we synthetically construct the *oracle action policy* right here from
    #   the GT joint trajectory, using the EXACT same formula as the training-
    #   time target builder `build_delta_q_action_targets()` in
    #   pointworld/pi_action_head.py:323-344. This oracle cannot possibly be
    #   "wrong" — it is literally the GT action target the network was asked
    #   to fit, re-derived from the same raw GT source.
    #
    # Outcome table (read Smoke-2 metrics after the hook run):
    #   ┌───────────────────────────┬────────────────────────────────────────┐
    #   │ GT hook q_improvement     │ Conclusion & next step                  │
    #   ├───────────────────────────┼────────────────────────────────────────┤
    #   │ still ≤ -1 rad (full neg) │ EVAL PIPELINE BUG. The rollout or      │
    #   │                           │ q_goal frame pick is inconsistent with │
    #   │                           │ the task direction. Drill into        │
    #   │                           │ q_goal = joints[:,min(H_a,Tj-1),:]     │
    #   │                           │ (see data_check_results.md §6.2).     │
    #   ├───────────────────────────┼────────────────────────────────────────┤
    #   │ positive (or ≳ -0.1 rad)  │ TRAINING-TIME BUG. The exact same      │
    #   │                           │ target distribution produces a valid   │
    #   │                           │ positive improvement when re-derived   │
    #   │                           │ from GT, so the weight learned the     │
    #   │                           │ inverse direction. Investigate        │
    #   │                           │ norm_stats / action_q_scale clipping   │
    #   │                           │ (data_check_results.md §6.3) or        │
    #   │                           │ goal-condition token injection         │
    #   │                           │ (data_check_results.md §6.4).          │
    #   └───────────────────────────┴────────────────────────────────────────┘
    #
    # Activation:
    #   export OVERRIDE_Q_ACTION_WITH_GT=1
    #   then re-run Smoke-2 (MODE=action_only, any existing action ckpt).
    #
    # Default behaviour:
    #   Unset / 0 → the hook is a zero-op. Pred_q remains what the model     │
    #   actually predicted. No metric / runtime change.                      │
    # ========================================================================

    # (2a) joint-space goal / success
    if joints is not None and has_q:
        joints_t = _as_float_tensor(joints, device, dtype)
        if joints_t.ndim == 3 and joints_t.shape[-1] == 7:
            B, Tj, _ = joints_t.shape
            q0 = joints_t[:, 0, :]
            H_a = pred_q.shape[1]
            chunk_target_step = min(H_a, max(1, Tj - 1))
            q_goal = joints_t[:, chunk_target_step, :]

            qf = None
            try:
                _, qf = _rollout_terminal_delta_q_joints(q0, pred_q, gripper_channel=False)
            except ValueError:
                try:
                    _, qf = _rollout_terminal_delta_q_joints(q0, pred_q, gripper_channel=True)
                except Exception:
                    qf = None

            if qf is not None:
                start_err = torch.linalg.norm(q0 - q_goal, dim=-1, ord=2)
                final_err = torch.linalg.norm(qf - q_goal, dim=-1, ord=2)
                improve = start_err - final_err
                m["goal/q_start_err"] = float(start_err.mean().item())
                m["goal/q_final_err"] = float(final_err.mean().item())
                m["goal/q_improvement"] = float(improve.mean().item())
                for thr in success_cfg["q"]:
                    tag = f"{thr:.2f}".replace(".", "p")
                    succ = (final_err <= thr).float()
                    m[f"goal/q_success_at_{tag}"] = float(succ.mean().item())

    # (2b) EE-space goal / success (optional, requires gripper poses)
    if (right_gripper is not None and goal_gripper is not None) and (
        has_ee or (joints is not None and has_q)
    ):
        # Only compute EE metrics when the shapes are known-sane, to keep eval robust.
        try:
            curr_pose = _as_float_tensor(right_gripper, device, dtype)
            if curr_pose.ndim >= 3:
                curr_pose = curr_pose[:, 0]  # t=0
            goal_pose = _goal_pose_2d(_as_float_tensor(goal_gripper, device, dtype))
            if curr_pose.ndim == 2 and goal_pose.ndim == 2 \
                    and curr_pose.shape[-1] >= 7 and goal_pose.shape[-1] >= 7:
                curr_xyz, curr_quat = curr_pose[:, :3], _normalize_quat(curr_pose[:, 3:7])
                goal_xyz, goal_quat = goal_pose[:, :3], _normalize_quat(goal_pose[:, 3:7])

                if has_ee:
                    pred_ee_t = pred_ee
                    final_xyz, final_quat = _rollout_terminal_delta_ee_pose(curr_pose, pred_ee_t)
                else:
                    # delta_q 路径：用 Franka Panda URDF 解析 FK 把 q0 / qf（rollout 后关节）转 robotiq gripper pose，
                    # 这样 ee_start_pos_dist / ee_final_pos_dist / ee_success_pos_* 全部能算，不再 MISSING。
                    _B_local = q0.shape[0]
                    try:
                        start_xyz_fk, start_quat_fk = _fk_panda_robotiq_gripper_pose(q0.reshape(_B_local, -1)[:, :7], device, dtype)
                        final_xyz_fk, final_quat_fk = _fk_panda_robotiq_gripper_pose(qf.reshape(_B_local, -1)[:, :7], device, dtype)
                        # 把 FK 得到的 start / final 覆盖当前 delta_ee 分支用的 start_xyz / start_quat
                        curr_xyz = start_xyz_fk
                        curr_quat = start_quat_fk
                        final_xyz = final_xyz_fk
                        final_quat = final_quat_fk
                    except Exception as _fk_e:
                        # FK 异常（joint 维度不是 7 或 shape 不对）就保守 fallback 不写 EE 指标（保持原 skip 行为）
                        final_xyz, final_quat = None, None
                        print(f"[eval_action.py WARN] delta_q FK fail: {type(_fk_e).__name__}: {_fk_e}; EE metrics skipped for this batch.", flush=True)

                if final_xyz is not None and final_quat is not None:
                    start_pos_d = torch.linalg.norm(curr_xyz - goal_xyz, dim=-1)
                    final_pos_d = torch.linalg.norm(final_xyz - goal_xyz, dim=-1)
                    curr_rotv = _quat_to_rotvec(_quat_multiply(goal_quat, _quat_conjugate(curr_quat)))
                    final_rotv = _quat_to_rotvec(_quat_multiply(goal_quat, _quat_conjugate(final_quat)))
                    start_rot_d = torch.linalg.norm(curr_rotv, dim=-1)
                    final_rot_d = torch.linalg.norm(final_rotv, dim=-1)

                    m["goal/ee_start_pos_dist"] = float(start_pos_d.mean().item())
                    m["goal/ee_final_pos_dist"] = float(final_pos_d.mean().item())
                    m["goal/ee_pos_improvement"] = float((start_pos_d - final_pos_d).mean().item())
                    m["goal/ee_start_rot_dist"] = float(start_rot_d.mean().item())
                    m["goal/ee_final_rot_dist"] = float(final_rot_d.mean().item())

                    for thr in success_cfg["ee_pos"]:
                        tag = f"{thr:.2f}".replace(".", "p")
                        m[f"goal/ee_success_pos_{tag}"] = float((final_pos_d <= thr).float().mean().item())
                    for thr in success_cfg["ee_rot"]:
                        tag = f"{thr:.2f}".replace(".", "p")
                        m[f"goal/ee_success_rot_{tag}"] = float((final_rot_d <= thr).float().mean().item())
        except Exception:
            # EE path is supplementary; don't crash the whole eval.
            pass

    # ------------------------------------------------------------
    # (3) world-side sanity mirror + meta (cheap, always ok to compute)
    # ------------------------------------------------------------
    wbr = outputs.get("_world_branch_ran")
    wbr_mean = _safe_float_mean(wbr, device, dtype)
    if wbr_mean is not None:
        m["meta/world_ran_rate"] = wbr_mean

    wbr_any = _any_truthy(wbr) if wbr is not None else False
    if (wbr is not None) and (not wbr_any):
        # Action-only path: fill the stronger meta checks.
        skipped = outputs.get("_world_branch_skipped_for_confidence")
        skipped_mean = _safe_float_mean(skipped, device, dtype)
        if skipped_mean is not None:
            m["meta/world_skipped_confidence_rate"] = skipped_mean
        base_rate = m.get("meta/world_ran_rate", 1.0)
        m["meta/world_ran_rate"] = 0.0 if base_rate < 1e-6 else base_rate

    # World-branch sanity mirrors (docs/wam_todo.md L428 expects both epe_mean AND
    # confidence_mean as a lightweight health check before trusting action metrics).
    #
    # IMPORTANT gate: BaseModel.forward deliberately fills confidence ≡ 1.0 when
    # run_world_branch=False (pointworld/base.py:946-950) for backward compatibility
    # with legacy downstream readers. That constant is NOT a real world-branch
    # confidence value, so we must skip writing world/confidence_mean in the
    # action-only path — otherwise a future analyst could misinterpret "ao has
    # confidence=1.0" as "ao still runs part of the world forward pass".
    # Use the already-computed wbr_any flag (L341 above) which is strictly derived
    # from outputs["_world_branch_ran"] set on base.py:843.
    conf = outputs.get("confidence")
    if conf is not None and wbr_any:
        try:
            cf = _as_float_tensor(conf, device, dtype)
            if cf.numel() > 0:
                valid = torch.isfinite(cf)
                # valid.any() works uniformly for any shape; already a bool by here.
                if bool(valid.reshape(-1).any().item() if isinstance(valid, torch.Tensor) else valid.any()):
                    m["world/confidence_mean"] = float(cf[valid].mean().item())
        except Exception:
            pass

    return m


# --------------------------------------------------------------------
# main evaluation loop
# --------------------------------------------------------------------
@torch.no_grad()
def evaluate(args):
    # ---- resolve eval mode ----
    mode = str(getattr(args, "eval_action_only_mode", "both")).strip().lower()
    assert mode in {"world_action", "action_only", "both"}, f"Invalid mode: {mode}"
    target_space = str(getattr(args, "eval_action_target_space", "auto")).strip().lower()
    if target_space == "auto":
        target_space = args.action_target
    success_cfg = dict(
        q=_parse_float_list(getattr(args, "eval_action_success_q_thresh", "0.02,0.05")),
        ee_pos=_parse_float_list(getattr(args, "eval_action_success_ee_pos_thresh", "0.02,0.05")),
        ee_rot=_parse_float_list(getattr(args, "eval_action_success_ee_rot_thresh", "0.05,0.1")),
    )
    num_batches = int(getattr(args, "eval_action_num_batches", -1))
    write_npz = bool(getattr(args, "eval_action_write_npz", False))
    user_prefix = str(getattr(args, "eval_action_metrics_prefix", "")).strip()

    # ---- wandb off (eval is offline by design for P1-A action-only diagnostic) ----
    os.environ["WANDB_MODE"] = "disabled"
    torch.set_float32_matmul_precision("high")
    if args.distributed:
        print("[eval_action.py] Warning: this script is non-DDP; forcing distributed=False.")
        args.distributed = False
    os.makedirs("eval_action_logs", exist_ok=True)
    splits_tag = "+".join(RELEASE_EVAL_SPLITS)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = getattr(args, "eval_exp_name", None) or "eval_action"
    eval_dir = os.path.join("eval_action_logs", f"{timestamp}-{exp_name}-split={splits_tag}-seed={args.seed}-mode={mode}")
    os.makedirs(eval_dir, exist_ok=True)
    print(f"[eval_action] Using eval dir: {eval_dir}")

    # ---- resolve model_path ----
    if getattr(args, "eval_exp_name", None):
        assert args.model_path is None, "Cannot set both --eval_exp_name and --model_path"
        local = os.path.join(args.log_dir, args.eval_exp_name, "model-last.pt")
        assert os.path.exists(local), f"model not found: {local}"
        args.model_path = local
    assert args.model_path is not None and os.path.exists(args.model_path), \
        "Must provide --model_path (or --eval_exp_name pointing to a train_logs/<exp>)."

    # ---- resolve data dirs ----
    eval_domains_requested = list(args.domains)
    assert eval_domains_requested, "Evaluation requires at least one domain in --domains."
    if not args.data_dirs:
        args.data_dirs = [DOMAIN_TO_DATA_DIR[d] for d in eval_domains_requested]
    assert len(args.data_dirs) == len(eval_domains_requested), \
        "len(--data_dirs) must match len(--domains)."
    eval_dir_overrides = dict(zip(eval_domains_requested, args.data_dirs))

    # ---- load checkpoint meta + contract ----
    try:
        ckpt_meta = torch.load(args.model_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to load checkpoint meta from {args.model_path}: {exc}") from exc

    context = f"eval_action checkpoint '{args.model_path}'"
    model_contract, data_contract = read_checkpoint_contract(ckpt_meta, context=context)
    changed = apply_model_contract_to_args(
        args,
        model_contract,
        context=context,
        explicit_cli_dests=set(getattr(args, "_explicit_cli_dests", set())),
    )
    if changed:
        print("[eval_action] Applied checkpoint model_contract for model initialization.")
    train_domains = train_domains_from_data_contract(data_contract, context=context)
    missing = [d for d in eval_domains_requested if d not in set(train_domains)]
    if missing:
        raise ValueError(f"Eval domains {missing} not in checkpoint train domains {train_domains}.")

    # Override domains/data_dirs to requested eval subset (only requested domains get built).
    args.domains = list(eval_domains_requested)
    args.data_dirs = [eval_dir_overrides[d] for d in args.domains]

    # ---- init data loader + model ----
    print("[eval_action] Building test dataloader ...")
    dl, dl_info = build_dataloader(args, mode="test", rank=0, world_size=1)

    # Infer required data_info_dict dims from checkpoint weights (same strategy as
    # Trainer.__init__ when inference_only=True). This avoids having to materialize
    # a sample through the test dataloader just to compute scene_features_dim /
    # robot_features_dim, and guarantees the dims exactly match the ckpt being
    # evaluated.
    ckpt_state = (
        ckpt_meta.get("model")
        if isinstance(ckpt_meta, dict)
        else None
    )
    if ckpt_state is None:
        raise KeyError(
            "Checkpoint missing 'model' state_dict key. Cannot infer "
            "scene_features_dim / robot_features_dim for model initialization."
        )
    scene_key = "scene_feature_encoder.scene_raw_feat_proj.weight"
    robot_key = "robot_proj.fc1.weight"
    if scene_key not in ckpt_state:
        raise KeyError(f"Checkpoint missing required key '{scene_key}'")
    if robot_key not in ckpt_state:
        raise KeyError(f"Checkpoint missing required key '{robot_key}'")
    scene_features_dim = int(ckpt_state[scene_key].shape[1])
    robot_features_dim = int(ckpt_state[robot_key].shape[1])

    data_info_dict = dict(dl_info)
    data_info_dict["scene_features_dim"] = scene_features_dim
    data_info_dict["robot_features_dim"] = robot_features_dim

    print(
        "[eval_action] Inferred input dims from checkpoint: "
        f"scene_features_dim={scene_features_dim}, "
        f"robot_features_dim={robot_features_dim}"
    )

    print("[eval_action] Initializing BaseModel ...")
    model = BaseModel(args, data_info_dict=data_info_dict, rank=0, cpu_pg=None)
    model.eval()
    model.to(args.device)

    print("[eval_action] Loading weights from checkpoint ...")
    # Provide a minimal stand-in trainer object for checkpoint loader:
    class _Mini:
        def __init__(self, model, args, rank=0):
            self.model = model
            self.args = args
            self.rank = rank
            self._preloaded = None
            self.device = args.device
            self.save_dir = eval_dir
            self.eval_dir = eval_dir
            self.world_size = 1
            self.inference_only = True
            # Optimizer is optional for eval; load_checkpoint_from_path uses this via
            # checkpointing.save_checkpoint / load_checkpoint pattern; we only care about
            # model state_dict here, but a simple optimizer is needed if state exists.
            self.optimizer = None

        def try_to_get_checkpoint(self, save_dir, model_path=None):
            if self._preloaded is not None:
                c, self._preloaded = self._preloaded, None
                return c
            return torch.load(model_path, map_location="cpu", weights_only=False) if model_path else None

    mini = _Mini(model, args)
    mini._preloaded = ckpt_meta
    load_checkpoint_from_path(mini, model_path=args.model_path)
    model.eval()

    # ---- stats holders ----
    stat = defaultdict(_Stat)
    npz_buffers = defaultdict(list)

    iterator = tqdm(dl, total=(num_batches if num_batches > 0 else None),
                    desc=f"eval_action(mode={mode})")

    for i, batch in enumerate(iterator):
        if num_batches > 0 and i >= num_batches:
            break

        batch_dev = {
            k: (v.to(args.device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }

        # run the requested forward combinations; keep both outputs dicts for delta aggregation
        out_wa = None
        out_ao = None
        if mode in {"world_action", "both"}:
            out_wa = model(batch_dev, training=False, run_world_branch=True)
        if mode in {"action_only", "both"}:
            out_ao = model(batch_dev, training=False, run_world_branch=False)

        B = len(batch_dev.get("__domain__", [0]))
        weight = float(max(B, 1))

        def _aggregate(prefix, outputs, which):
            if outputs is None:
                return {}
            # 1) action-only / goal / success / meta from the pure action diagnostics
            per = compute_batch_action_metrics(batch_dev, outputs, args, target_space, success_cfg)
            # 2) also collect any scalar loss-dict metrics for the WA branch (world sanity)
            try:
                _, loss_dict = model.loss_fn(outputs, batch_dev, training=False)
            except Exception:
                loss_dict = {}
            for k, v in loss_dict.items():
                if isinstance(v, torch.Tensor) and v.numel() == 1:
                    fv = float(v.item())
                    if math.isfinite(fv):
                        per[f"loss/{k}"] = fv
                elif isinstance(v, (int, float)) and math.isfinite(float(v)):
                    per[f"loss/{k}"] = float(v)

            # ------------------------------------------------------------
            # loss/_debug 去前缀镜像：_debug/* 是我们在 losses.py 里加的 P0/P1
            # 诊断打点（step_scale_reg / norm_stats / goal_token 等）。如果前面
            # 被写成 loss/_debug/xxx 的话，eval 端的脚本 grep 不到正确的 key。
            # 这里把它们同时复制一份到根 _debug/ 下，口径统一。
            # ------------------------------------------------------------
            _loss_debug_prefix = "loss/_debug/"
            for k in list(per.keys()):
                if k.startswith(_loss_debug_prefix):
                    _new_k = "_debug/" + k[len(_loss_debug_prefix):]
                    if _new_k not in per:
                        per[_new_k] = per[k]

            # Friendly world sanity mirror (if available) for the 'w/' prefix.
            if which == "wa":
                for _epe_key in ("loss/scene/loss", "loss/scene_loss_raw", "loss/world_loss_raw"):
                    if _epe_key in per:
                        per["world/epe_mean"] = float(per[_epe_key])
                        break

            for k, v in per.items():
                stat[prefix + k].update(v, weight)

            # optional NPZ: record per-sample vectors
            if write_npz and which in {"ao"}:
                # Best-effort collect per-sample joint rollouts.
                j = batch_dev.get("joint_positions")
                if j is not None and "delta_q_actions" in outputs:
                    jt = _as_float_tensor(j, outputs["delta_q_actions"].device, torch.float32)
                    if jt.ndim == 3 and jt.shape[-1] == 7:
                        pred_q = outputs["delta_q_actions"].to(dtype=torch.float32)
                        q0 = jt[:, 0]
                        H_a = pred_q.shape[1]
                        Tj = jt.shape[1]
                        chunk_target_step = min(H_a, max(1, Tj - 1))
                        q_goal = jt[:, chunk_target_step]
                        try:
                            _, qf = _rollout_terminal_delta_q_joints(q0, pred_q, gripper_channel=False)
                        except ValueError:
                            try:
                                _, qf = _rollout_terminal_delta_q_joints(q0, pred_q, gripper_channel=True)
                            except Exception:
                                qf = None
                        if qf is not None:
                            npz_buffers["q0"].append(q0.detach().cpu().numpy())
                            npz_buffers["qf"].append(qf.detach().cpu().numpy())
                            npz_buffers["q_goal"].append(q_goal.detach().cpu().numpy())
                ggp = batch_dev.get("goal_gripper_pose")
                rgp = batch_dev.get("right_gripper_pose")
                if ggp is not None and rgp is not None and "delta_ee_actions" in outputs:
                    try:
                        rgp_t = _as_float_tensor(rgp, args.device, torch.float32)
                        if rgp_t.ndim >= 3:
                            rgp_t = rgp_t[:, 0]
                        ggp_t = _goal_pose_2d(_as_float_tensor(ggp, args.device, torch.float32))
                        if rgp_t.ndim == 2 and ggp_t.ndim == 2 \
                                and rgp_t.shape[-1] >= 7 and ggp_t.shape[-1] >= 7:
                            fxyz, fq = _rollout_terminal_delta_ee_pose(rgp_t, outputs["delta_ee_actions"].float())
                            npz_buffers["ee0"].append(rgp_t.detach().cpu().numpy())
                            npz_buffers["eef"].append(
                                torch.cat([fxyz, fq], dim=-1).detach().cpu().numpy()
                            )
                            npz_buffers["ee_goal"].append(ggp_t.detach().cpu().numpy())
                    except Exception:
                        pass

            return per

        per_wa = _aggregate("w/" if mode == "both" else "", out_wa, "wa")
        per_ao_raw = _aggregate("ao/" if mode == "both" else "", out_ao, "ao")

        # (3) deltas between ao - wa (only meaningful in both mode)
        if mode == "both" and out_wa is not None and out_ao is not None:
            wa_prefix = ""
            ao_prefix = ""
            keys_shared = set(per_wa.keys()) & set(per_ao_raw.keys())
            for k in keys_shared:
                # Only diff keys that are actual per-batch scalars.
                if isinstance(per_wa[k], (int, float)) and isinstance(per_ao_raw[k], (int, float)):
                    diff = float(per_ao_raw[k]) - float(per_wa[k])
                    # Use the canonical "delta_ao_minus_world/<key>/diff" style from doc table 3.
                    stat[f"delta_ao_minus_world/{k}/diff"].update(diff, weight)

    # ---- aggregate final dict ----
    result = {}
    for k, s in stat.items():
        prefix = user_prefix
        full = prefix + k if prefix else k
        d = s.to_dict()
        result[f"full_eval_action/{full}/mean"] = d["mean"]
        # Append std/std_err/min/max/count on first-seen base name, like tester.py.
        result[f"full_eval_action/{full}/std"] = d["std"]
        result[f"full_eval_action/{full}/std_err"] = d["std_err"]
        result[f"full_eval_action/{full}/min"] = d["min"]
        result[f"full_eval_action/{full}/max"] = d["max"]
        result[f"full_eval_action/{full}/count"] = d["count"]

    # Backwards-compatible short keys (omit mean suffix for the main metric)
    for k, s in stat.items():
        prefix = user_prefix
        full = prefix + k if prefix else k
        result[f"full_eval_action/{full}"] = s.mean()

    # ---- flush artifacts ----
    metrics_path = os.path.join(eval_dir, "metrics_action.json")
    with open(metrics_path, "w") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(f"[eval_action] Metrics saved: {metrics_path}")

    if write_npz and npz_buffers:
        npz_path = os.path.join(eval_dir, "trajectories_action.npz")
        np.savez_compressed(npz_path, **{
            k: np.concatenate(v, axis=0) for k, v in npz_buffers.items() if v
        })
        print(f"[eval_action] Trajectories saved: {npz_path}")

    return result, eval_dir


def main():
    args = parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()