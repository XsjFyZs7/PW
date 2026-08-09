# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import torch
from torch.nn import HuberLoss
from pointworld import metrics as metrics_utils
from pointworld.pi_action_head import _quat_conjugate, _quat_multiply, _quat_to_rotvec, _normalize_quat
from utils import safe_loss_computation


def _rotvec_to_quat(rotvec: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    angle = torch.norm(rotvec, dim=-1, keepdim=True)
    half_angle = 0.5 * angle
    xyz = torch.where(
        angle > eps,
        rotvec * (torch.sin(half_angle) / angle.clamp_min(eps)),
        0.5 * rotvec,
    )
    quat = torch.cat([xyz, torch.cos(half_angle)], dim=-1)
    return _normalize_quat(quat, eps=eps)


def _rollout_terminal_delta_ee_pose(current_pose: torch.Tensor, pred_actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # current_pose: (B, 7) = [xyz, rotvec]
    # pred_actions : (B, H, 7) = [delta_xyz, delta_rotvec, gripper]
    terminal_xyz = current_pose[:, :3] + pred_actions[..., :3].sum(dim=1)
    terminal_quat = _normalize_quat(current_pose[:, 3:7])
    for step in range(pred_actions.shape[1]):
        delta_quat = _rotvec_to_quat(pred_actions[:, step, 3:6])
        terminal_quat = _normalize_quat(_quat_multiply(delta_quat, terminal_quat))
    return terminal_xyz, terminal_quat


def _rollout_terminal_delta_q_joints(
    q0: torch.Tensor,
    delta_q_actions: torch.Tensor,
    gripper_channel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accumulate delta_q actions to predicted joint trajectories.

    Args:
        q0: (B, 7) initial joint positions (7-DoF Franka, no gripper in joint vector)
        delta_q_actions: (B, H, Da) where Da is 7 if gripper_channel=True
            ([Δq1..Δq7, gripper]) or 6/7 pure joint delta depending on data convention.
            We explicitly strip the gripper scalar if present because q-space rollout
            only operates on the manipulator joints.
        gripper_channel: if True, drop last dim of delta_q_actions to get (B,H,7) joints.

    Returns:
        q_seq   : (B, H+1, 7) joint positions [q0, q0+a1, q0+a1+a2, ...]
        q_final : (B, 7)    terminal joint positions at end of chunk.
    """
    B, H, _ = delta_q_actions.shape
    if gripper_channel:
        # delta_q_actions (B, H, 8) or (B, H, 7)?  On P1-A Franka we assume
        # Da == 7 with the 7th slot being gripper; if a future caller uses 8-DoF
        # layout the caller should strip externally and pass gripper_channel=False.
        dq = delta_q_actions[..., :6]  # (B,H,6) pure-joint delta (Franka has 7 joints -- we handle below)
    else:
        dq = delta_q_actions
    # Franka has 7 joints; caller must guarantee dq shape matches.
    if dq.shape[-1] != 7:
        raise ValueError(
            f"_rollout_terminal_delta_q_joints expects 7 joint deltas after gripper "
            f"stripping, got delta_q_actions={tuple(delta_q_actions.shape)} with "
            f"gripper_channel={gripper_channel} → dq shape = {tuple(dq.shape)}"
        )
    # cumsum over horizon to get cumulative delta at each future step
    cum_dq = torch.cumsum(dq, dim=1)  # (B,H,7)
    q_steps = q0.unsqueeze(1) + cum_dq  # (B,H,7)
    q_seq = torch.cat([q0.unsqueeze(1), q_steps], dim=1)  # (B,H+1,7) – prepend t=0
    q_final = q_seq[:, -1, :]  # (B,7)
    return q_seq, q_final


def _log_scalar_stats(log_dict, prefix: str, values: torch.Tensor, clip: float | None = None):
    flat = values.detach().float().reshape(-1)
    if flat.numel() == 0:
        return
    log_dict[f"{prefix}_mean"] = flat.mean().item()
    log_dict[f"{prefix}_std"] = flat.std(unbiased=False).item()
    log_dict[f"{prefix}_max_abs"] = flat.abs().max().item()
    if clip is not None and clip > 0:
        log_dict[f"{prefix}_clip_ratio"] = (flat.abs() >= (clip - 1e-6)).float().mean().item()


def _compute_goal_progress_losses_ee(pred_actions_ee, data_dict, outputs=None):
    # Legacy EE-space goal/progress losses (delta_ee branch); `outputs` kwarg reserved for future diagnostics.
    current_pose = data_dict["right_gripper_pose"][:, 0].to(device=pred_actions_ee.device, dtype=pred_actions_ee.dtype)
    goal_pose = data_dict["goal_gripper_pose"].to(device=pred_actions_ee.device, dtype=pred_actions_ee.dtype)
    if goal_pose.ndim == 3 and goal_pose.shape[1] == 1:
        goal_pose = goal_pose.squeeze(1)
    current_xyz = current_pose[:, :3]
    goal_xyz = goal_pose[:, :3]
    current_quat = _normalize_quat(current_pose[:, 3:7])
    goal_quat = _normalize_quat(goal_pose[:, 3:7])
    pred_terminal_xyz, pred_terminal_quat = _rollout_terminal_delta_ee_pose(current_pose, pred_actions_ee)
    goal_pos_loss = HuberLoss(delta=0.05, reduction="mean")(pred_terminal_xyz, goal_xyz)
    goal_rot_err = _quat_to_rotvec(_quat_multiply(goal_quat, _quat_conjugate(pred_terminal_quat)))
    goal_rot_loss = HuberLoss(delta=0.25, reduction="mean")(goal_rot_err, torch.zeros_like(goal_rot_err))
    goal_loss = goal_pos_loss + goal_rot_loss
    start_pos_dist = torch.norm(current_xyz - goal_xyz, dim=-1)
    end_pos_dist = torch.norm(pred_terminal_xyz - goal_xyz, dim=-1)
    start_rot_dist = torch.norm(_quat_to_rotvec(_quat_multiply(goal_quat, _quat_conjugate(current_quat))), dim=-1)
    end_rot_dist = torch.norm(_quat_to_rotvec(_quat_multiply(goal_quat, _quat_conjugate(pred_terminal_quat))), dim=-1)
    progress_loss = torch.relu(end_pos_dist - start_pos_dist).mean() + torch.relu(end_rot_dist - start_rot_dist).mean()
    return goal_loss, progress_loss


def _compute_goal_progress_losses_joint(pred_delta_q, data_dict, outputs=None):
    # Joint-space goal/progress for delta_q rollout; writes per-step diagnostics to outputs dict.
    if pred_delta_q.shape[-1] != 7:
        raise ValueError(
            f"delta_q goal/progress expects pred_delta_q of shape (B,H,7) with "
            f"dim-7 = [Δq1..Δq6, gripper] or [Δq1..Δq7], got {tuple(pred_delta_q.shape)}"
        )
    joints = data_dict.get("joint_positions")
    if joints is None:
        raise KeyError(
            "delta_q goal/progress loss requires data_dict['joint_positions'] "
            "(B, T, 7) for chunk-level joint-space goal target."
        )
    if not isinstance(joints, torch.Tensor):
        joints = torch.as_tensor(joints)
    if joints.ndim != 3 or joints.shape[-1] != 7:
        raise ValueError(
            f"delta_q goal/progress loss expects joint_positions of shape (B,T,7), "
            f"got {tuple(joints.shape)}"
        )
    joints = joints.to(device=pred_delta_q.device, dtype=pred_delta_q.dtype)
    B_j, T_j, _ = joints.shape
    B_a, H_a, _ = pred_delta_q.shape
    if B_j != B_a:
        raise ValueError(
            f"delta_q goal/progress: batch size mismatch between joint_positions "
            f"({B_j}) and pred_delta_q ({B_a})"
        )
    q0 = joints[:, 0, :]  # (B,7) t=0 joint configuration (current obs)

    # NOTE: the 7th slot of pred_delta_q is the gripper scalar, which we ignore for
    # joint-space rollout (matches convention in build_delta_q_action_targets /
    # normalize_delta_q_actions where the 7 DoF layout is q1..q7 on Franka).
    # The helper below strips gripper explicitly and raises if layout is wrong.
    try:
        _q_seq, q_pred_final = _rollout_terminal_delta_q_joints(
            q0, pred_delta_q, gripper_channel=False
        )
    except ValueError as e:
        # Try again with gripper_channel=True as a fallback (common Franka 7-slot
        # convention where slot 7 = gripper).  Note this is the preferred layout under
        # P1-A because it matches Da == 7 for both delta_ee and delta_q lines.
        try:
            _q_seq, q_pred_final = _rollout_terminal_delta_q_joints(
                q0, pred_delta_q, gripper_channel=True
            )
        except Exception:
            # Re-raise the original exception with full context so the caller can
            # see which layout actually failed.
            raise ValueError(
                "Failed to roll out delta_q actions in joint space with either "
                "gripper_channel=False (pure 7-joint delta) or gripper_channel=True "
                f"(6-joint delta + 1 gripper). pred_delta_q shape = {tuple(pred_delta_q.shape)}. "
                f"First error: {e}"
            )

    # Joint-space goal target = the GT joint state that the *chunk* is supposed to
    # reach at its furthest supervised step.  When the dataset's horizon is longer
    # than the action chunk horizon we clamp; otherwise we fall back to trajectory
    # end.  Using an explicit chunk-end target (instead of always using T_end) keeps
    # goal/progress well-calibrated across short vs long chunk ablations.
    chunk_target_step = min(H_a, T_j - 1)
    q_goal = joints[:, chunk_target_step, :]  # (B,7)

    # Goal loss = Huber over per-joint error.  Joint angles are small, 5-deg Huber
    # threshold (0.087 rad) is reasonable for Franka-scale motions.
    huber_q = HuberLoss(delta=0.087, reduction="mean")
    goal_joint_loss = huber_q(q_pred_final, q_goal)

    # progress: 只罚跑远，不奖跑近（bonus 和逐帧 GT 监督冲突，已废弃）。
    q_start_err = torch.norm(q0 - q_goal, dim=-1, p=2)
    q_end_err = torch.norm(q_pred_final - q_goal, dim=-1, p=2)
    rel = q_end_err - q_start_err
    progress_joint_loss = torch.relu(rel).mean()

    # 4 个诊断（训练期 P0 打印 + WandB 曲线），直接写 outputs，无 cfg 废话。
    if isinstance(outputs, dict):
        outputs["_progress_diag"] = {
            "progress_start_err_mean": float(q_start_err.detach().mean().item()),
            "progress_end_err_mean":   float(q_end_err.detach().mean().item()),
            "progress_rel_mean":       float(rel.detach().mean().item()),
            "progress_pct_closer":     float((rel < 0.0).float().detach().mean().item() * 100.0),
        }

    return goal_joint_loss, progress_joint_loss


def _compute_goal_progress_losses(outputs, data_dict):
    # Goal/progress dispatcher: EE-space (delta_ee) else joint-space (delta_q).
    # Branch 1 – legacy EE-space (preserves exact numerical behaviour)
    pred_ee = outputs.get("delta_ee_actions_for_loss", outputs.get("delta_ee_actions", None))
    if pred_ee is not None:
        return _compute_goal_progress_losses_ee(pred_ee, data_dict, outputs=outputs)

    # Branch 2 – delta_q joint-space degradation path per P1-A §10.
    pred_dq = outputs.get("delta_q_actions_for_loss", outputs.get("delta_q_actions", None))
    if pred_dq is not None:
        return _compute_goal_progress_losses_joint(pred_dq, data_dict, outputs=outputs)

    # Branch 3 – neither tensor is available.
    # If caller actually wanted goal/progress (any weight > 0) this is a hard error.
    _model = outputs.get("__model_ref", None)
    wants_goal = False
    wants_progress = False
    if _model is not None and hasattr(_model, "args"):
        wants_goal = float(getattr(_model.args, "goal_loss_weight", 0.0)) > 0.0
        wants_progress = float(getattr(_model.args, "progress_loss_weight", 0.0)) > 0.0
    if wants_goal or wants_progress:
        have_keys = sorted(k for k in outputs.keys() if "action" in k.lower())
        raise ValueError(
            "goal/progress losses are enabled (loss weights > 0) but no rollout action "
            "tensors were found in outputs.  Expected either delta_ee_actions_for_loss "
            "(delta_ee branch) or delta_q_actions_for_loss (delta_q branch).  This usually "
            "means --action_target is set but BaseModel._maybe_run_action_head did not "
            "enable the rollout path (see todo #9).\n"
            f"  action-related outputs keys present: {have_keys}\n"
            f"  wants_goal={wants_goal}, wants_progress={wants_progress}"
        )
    return None, None


def _append_action_goal_logging_stats(model, outputs, data_dict, log_dict):
    clip = float(getattr(model.args, "action_clip_norm", 1.0))
    # Goal-space distances are only well-defined when the corresponding branch
    # actually runs. Initialise to None so delta_q-only P1-A runs never hit
    # UnboundLocalError when the legacy EE branch does not fire.
    curr_pos = None
    pred_pos = None
    curr_rot = None
    pred_rot = None
    if "normalized_action_targets" in outputs:
        _log_scalar_stats(log_dict, "action/target_norm", outputs["normalized_action_targets"], clip=clip)
    if "delta_ee_action_targets" in outputs:
        _log_scalar_stats(log_dict, "action/target_xyz", outputs["delta_ee_action_targets"][..., :3])
        _log_scalar_stats(log_dict, "action/target_rot", outputs["delta_ee_action_targets"][..., 3:6])
    if "delta_q_action_targets" in outputs:
        _log_scalar_stats(log_dict, "action/target_q", outputs["delta_q_action_targets"])
    if "normalized_actions_for_loss" in outputs:
        _log_scalar_stats(log_dict, "action/pred_norm", outputs["normalized_actions_for_loss"], clip=clip)

    # -------- EE-space logging (legacy delta_ee branch) --------
    pred_ee = outputs.get("delta_ee_actions_for_loss", outputs.get("delta_ee_actions", None))
    if pred_ee is not None and "goal_gripper_pose" in data_dict and "right_gripper_pose" in data_dict:
        _log_scalar_stats(log_dict, "action/pred_xyz", pred_ee[..., :3])
        _log_scalar_stats(log_dict, "action/pred_rot", pred_ee[..., 3:6])
        _log_scalar_stats(log_dict, "action/pred_gripper_ee", pred_ee[..., 6:7])
        current_pose = data_dict["right_gripper_pose"][:, 0].to(device=pred_ee.device, dtype=pred_ee.dtype)
        goal_pose = data_dict["goal_gripper_pose"].to(device=pred_ee.device, dtype=pred_ee.dtype)
        if goal_pose.ndim == 3 and goal_pose.shape[1] == 1:
            goal_pose = goal_pose.squeeze(1)
        # Be strict about expected pose shapes before touching slices.
        if current_pose.ndim >= 2 and goal_pose.ndim == 2 and current_pose.shape[-1] >= 7 and goal_pose.shape[-1] >= 7:
            pred_terminal_xyz, pred_terminal_quat = _rollout_terminal_delta_ee_pose(current_pose, pred_ee)
            current_xyz, goal_xyz = current_pose[:, :3], goal_pose[:, :3]
            current_quat = _normalize_quat(current_pose[:, 3:7])
            goal_quat = _normalize_quat(goal_pose[:, 3:7])
            curr_pos = torch.norm(current_xyz - goal_xyz, dim=-1)
            pred_pos = torch.norm(pred_terminal_xyz - goal_xyz, dim=-1)
            curr_rot = torch.norm(_quat_to_rotvec(_quat_multiply(goal_quat, _quat_conjugate(current_quat))), dim=-1)
            pred_rot = torch.norm(_quat_to_rotvec(_quat_multiply(goal_quat, _quat_conjugate(pred_terminal_quat))), dim=-1)

    # -------- Joint-space logging (delta_q branch, P1-A §10) --------
    pred_dq = outputs.get("delta_q_actions_for_loss", outputs.get("delta_q_actions", None))
    if pred_dq is not None:
        _log_scalar_stats(log_dict, "action/pred_delta_q", pred_dq)
        if pred_dq.shape[-1] >= 7:
            _log_scalar_stats(log_dict, "action/pred_gripper_q", pred_dq[..., 6:7])
        joints = data_dict.get("joint_positions")
        if joints is not None and "goal_gripper_pose" in data_dict:
            if not isinstance(joints, torch.Tensor):
                joints = torch.as_tensor(joints)
            joints = joints.to(device=pred_dq.device, dtype=pred_dq.dtype)
            if joints.ndim == 3 and joints.shape[-1] == 7:
                q0 = joints[:, 0, :]
                H_a = pred_dq.shape[1]
                T_j = joints.shape[1]
                chunk_target_step = min(H_a, T_j - 1)
                q_goal = joints[:, chunk_target_step, :]
                # Re-run the same rollout as the loss so logged stats are consistent.
                try:
                    _qs, qf = _rollout_terminal_delta_q_joints(q0, pred_dq, gripper_channel=False)
                except ValueError:
                    try:
                        _qs, qf = _rollout_terminal_delta_q_joints(q0, pred_dq, gripper_channel=True)
                    except Exception:
                        qf = None
                if qf is not None:
                    start_err = torch.norm(q0 - q_goal, dim=-1, p=2)
                    final_err = torch.norm(qf - q_goal, dim=-1, p=2)
                    log_dict["goal/q_start_err_mean"] = start_err.detach().float().mean().item()
                    log_dict["goal/q_final_err_mean"] = final_err.detach().float().mean().item()
                    log_dict["goal/q_improvement"] = (start_err - final_err).detach().float().mean().item()
                    log_dict["goal/q_goal_norm"] = q_goal.detach().float().norm(dim=-1).mean().item()
                    log_dict["goal/q_pred_final_norm"] = qf.detach().float().norm(dim=-1).mean().item()
                    # Joint-space fallback for the goal-distance panel when the EE branch
                    # is unavailable (P1-A delta_q-only action head). These use separate
                    # keys so both families of metrics can coexist cleanly.
                    if curr_pos is None:
                        _log_scalar_stats(log_dict, "goal/q_start_dist", start_err)
                    if pred_pos is None:
                        _log_scalar_stats(log_dict, "goal/q_final_dist", final_err)
    # Explicit early-return if neither branch ran (matches legacy behaviour of "if pred_actions is None return")
    if pred_ee is None and pred_dq is None:
        return

    # EE-space goal distances are only logged when the EE branch actually populated
    # these variables. This avoids UnboundLocalError on delta_q-only runs (P1-A default)
    # where right_gripper_pose / goal_gripper_pose are missing or weirdly-shaped.
    if curr_pos is not None:
        _log_scalar_stats(log_dict, "goal/current_pos_dist", curr_pos)
    if pred_pos is not None:
        _log_scalar_stats(log_dict, "goal/pred_terminal_pos_dist", pred_pos)
    if curr_rot is not None:
        _log_scalar_stats(log_dict, "goal/current_rot_dist", curr_rot)
    if pred_rot is not None:
        _log_scalar_stats(log_dict, "goal/pred_terminal_rot_dist", pred_rot)


def compute_single_output_loss(
    args,
    output_norm,
    gt_target_norm,
    weights,
    pred_exists_supervised,
    log_var,
    var_floor: float,
    var_ceiling: float,
    uncertainty_logvar_weight: float,
):
    # Standard continuous prediction loss
    huber = HuberLoss(delta=args.huber_delta, reduction="none")
    error_term = huber(output_norm, gt_target_norm)  # (B,T,NS,3)
    per_point_loss = error_term.mean(dim=-1)  # (B,T,NS)

    # Apply uncertainty re-weighting (always on)
    with torch.autocast("cuda", enabled=False):
        # Clamp log-variance directly to keep NLL bounded
        s_min = math.log(var_floor)
        s_max = math.log(var_ceiling)
        if log_var.shape[-1] == 1:
            log_var_expanded = log_var.expand_as(error_term)
        else:
            log_var_expanded = log_var

        log_var_clamped = log_var_expanded.clamp(min=s_min, max=s_max)
        var = torch.exp(log_var_clamped)  # (B,T,NS,1|3)

        per_dim_loss = 0.5 * (
            error_term / var +
            uncertainty_logvar_weight * log_var_clamped
        )
        per_point_loss = per_dim_loss.mean(dim=-1)  # (B,T,NS)

    # Apply weights and sum
    dynamics_loss = (per_point_loss * weights).sum()
    total_loss = dynamics_loss

    return total_loss, per_point_loss


@torch.no_grad()
def compute_single_output_metrics(
    args,
    output_flows,
    gt_flows,
    per_point_loss,
    weights,
    moved,
    static,
    pred_exists_supervised,
    log_var,
    pred_norm,
    var_floor: float,
    var_ceiling: float,
):
    l2 = torch.norm(output_flows - gt_flows, dim=-1)  # (B,T,NS)

    metrics = metrics_utils.collect_metrics(
        args,
        per_point_loss,
        weights,
        moved,
        static,
        pred_exists_supervised,
        l2,
        log_var,
        pred_norm,
        var_floor=var_floor,
        var_ceiling=var_ceiling,
    )

    return metrics


def internal_loss_fn(
    model,
    outputs,
    data_dict,
    training: bool,
    var_floor: float,
    var_ceiling: float,
    sim_domain_keywords: list[str],
    sim_var_const: float,
    uncertainty_logvar_weight: float,
):
    # ------------------------------------------------------------------ #
    #  Unpack tensors & masks                                            #
    # ------------------------------------------------------------------ #
    train_scene_loss = bool(getattr(model.args, "train_scene_loss", True))
    output_scene_flows = outputs["scene_flows"]  # (B,T,NS,3)
    gt_scene_flows = data_dict["gt_scene_flows"]  # (B,T,NS,3)
    log_dict = {}

    world_loss_weight = float(getattr(model.args, "world_loss_weight", 1.0))

    if train_scene_loss:
        weights = data_dict["point_weights"].to(model.device)
        assert torch.all(weights >= 0), "point_weights must be non-negative"
        weights = weights.clamp_min(0)
        gt_target = data_dict["gt_scene_flows_relative"]
        output_norm = outputs["scene_relative_norm"]
        gt_target_norm = model.normalize(gt_target)
        log_var = outputs["log_var"]
        moved = data_dict["scene_moved_mask"].squeeze(-1).bool()
        static = data_dict["scene_static_mask"].squeeze(-1).bool()
        context = data_dict["scene_context_mask"].squeeze(-1).bool()
        exists = data_dict["scene_exists"].squeeze(-1).bool()
        supervised = data_dict["scene_supervised_mask"].squeeze(-1).bool()
        pred = ~context
        pred_exists_supervised = pred & exists & supervised
        # ---- scene_loss_raw / scene_loss_weighted 拆分记录 ----
        # P1-A §9：L_total = λ_a L_a + λ_g L_g + λ_p L_p + λ_w L_world
        # scene/world loss 在 compute_single_output_loss 内已经按 point_weights 做了归约，
        # 这里只按 world_loss_weight (λ_w) 二次加权，raw 保持原生 scene loss 量纲便于跨实验比较。
        scene_loss_buffer = None
    else:
        total_loss = output_scene_flows.new_zeros(())
        scene_loss_buffer = None
        weights = per_point_loss = moved = static = pred_exists_supervised = log_var = None

    # ------------------------------------------------------------------ #
    #  Compute loss and metrics                                          #
    # ------------------------------------------------------------------ #
    def _prepare_log_var(_log_var):
        Bv, Tv, Nsv = _log_var.shape[:3]
        sim_b = torch.tensor(
            [any(k in dom for k in sim_domain_keywords) for dom in data_dict["__domain__"]],
            device=model.device,
            dtype=torch.bool,
        )
        if sim_b.any():
            sim_mask = sim_b.view(Bv, 1, 1, 1).expand_as(_log_var)
            real_b = ~sim_b
            if real_b.any():
                s_min_tmp = math.log(var_floor)
                s_max_tmp = math.log(var_ceiling)
                clamped = _log_var.detach().clamp(min=s_min_tmp, max=s_max_tmp)
                real_logvar = clamped[real_b]
                real_var_mean = real_logvar.exp().mean().clamp(
                    min=float(var_floor), max=float(var_ceiling)
                )
                const_val = float(real_var_mean.log().item())
            else:
                const_val = math.log(sim_var_const)
            const_tensor = torch.full_like(_log_var, fill_value=const_val)
            _log_var = torch.where(sim_mask, const_tensor, _log_var)
        s_min = math.log(var_floor)
        s_max = math.log(var_ceiling)
        return _log_var.clamp(min=s_min, max=s_max)

    metric_keys = []
    if train_scene_loss:
        log_var = _prepare_log_var(log_var)
        scene_loss_raw, per_point_loss = compute_single_output_loss(
            model.args,
            output_norm,
            gt_target_norm,
            weights,
            pred_exists_supervised,
            log_var,
            var_floor=var_floor,
            var_ceiling=var_ceiling,
            uncertainty_logvar_weight=uncertainty_logvar_weight,
        )
        scene_loss_weighted = world_loss_weight * scene_loss_raw
        total_loss = scene_loss_weighted
        scene_loss_buffer = scene_loss_raw  # 用于稍后 per-domain 拆分前的完整性检查

        metrics = compute_single_output_metrics(
            model.args,
            output_scene_flows,
            gt_scene_flows,
            per_point_loss,
            weights,
            moved,
            static,
            pred_exists_supervised,
            log_var,
            outputs["pred"],
            var_floor=var_floor,
            var_ceiling=var_ceiling,
        )
        metric_keys = list(metrics.keys())
        log_dict.update(metrics)

        # P1-A 必做：scene/world loss 要 raw / weighted 分开记录，
        # 这样调参时能直接看 λ_w 实际把 world regularizer 拉到了多大比重。
        log_dict["scene_loss_raw"] = scene_loss_raw.detach().float().item()
        log_dict["scene_loss_weighted"] = scene_loss_weighted.detach().float().item()
        log_dict["world_loss_raw"] = log_dict["scene_loss_raw"]
        log_dict["world_loss_weighted"] = log_dict["scene_loss_weighted"]
        log_dict["world_loss_weight"] = float(world_loss_weight)

    if getattr(model.args, "enable_action_head", False) and "action_loss" in outputs:
        action_loss_raw = outputs["action_loss"]
        action_loss_weight = float(getattr(model.args, "action_loss_weight", 1.0))
        action_loss_weighted = action_loss_weight * action_loss_raw
        total_loss = total_loss + action_loss_weighted
        # raw / weighted 显式分两条：raw 跨实验可比，weighted 对应当前 run 的梯度贡献
        log_dict["action_loss_raw"] = action_loss_raw.detach().float().item()
        log_dict["action_loss"] = log_dict["action_loss_raw"]
        log_dict["action_loss_weighted"] = action_loss_weighted.detach().float().item()
        log_dict["action_loss_weight"] = float(action_loss_weight)

    if bool(getattr(model.args, "goal_conditioned_action", False)):
        goal_loss_raw, progress_loss_raw = _compute_goal_progress_losses(outputs, data_dict)
        if goal_loss_raw is not None:
            goal_w = float(getattr(model.args, "goal_loss_weight", 0.0))
            progress_w = float(getattr(model.args, "progress_loss_weight", 0.0))
            goal_loss_weighted = goal_w * goal_loss_raw
            progress_loss_weighted = progress_w * progress_loss_raw

            total_loss = total_loss + goal_loss_weighted + progress_loss_weighted
            log_dict["goal_loss_raw"] = goal_loss_raw.detach().float().item()
            log_dict["goal_loss"] = log_dict["goal_loss_raw"]
            log_dict["goal_loss_weighted"] = goal_loss_weighted.detach().float().item()
            log_dict["goal_loss_weight"] = float(goal_w)
            log_dict["progress_loss_raw"] = progress_loss_raw.detach().float().item()
            log_dict["progress_loss"] = log_dict["progress_loss_raw"]
            log_dict["progress_loss_weighted"] = progress_loss_weighted.detach().float().item()
            log_dict["progress_loss_weight"] = float(progress_w)
            # mirror progress diagnostics to log_dict (P0 print + WandB)
            _pd = outputs.get("_progress_diag", {}) if isinstance(outputs, dict) else {}
            for _k in ("progress_start_err_mean", "progress_end_err_mean",
                       "progress_rel_mean", "progress_pct_closer"):
                if _k in _pd:
                    try:
                        log_dict[_k] = float(_pd[_k])
                    except Exception:
                        pass
                    continue
                log_dict.setdefault(_k, float("nan"))
            del _pd, _k

    # ------------------------------------------------------------------ #
    # 方案 B P-1 · Horizon-aware step-scale regularization（打点镜像）
    #
    # ⚠️ 重要实现说明（为什么不在这里加正则）：
    #   最初版本把正则打在 outputs["normalized_actions_for_loss"] 上（Euler 50 步积分
    #   的最终结果），但 sample_with_grad 是一个 for 循环 50 次的欧拉积分（dt = 1/50），
    #   反传时 BPTT 通过 `actions = actions + dt * velocity` 每步都乘 dt，50 层就是
    #   (1/50)^50 ≈ 数值精度下溢到 1e-85 → 正则梯度实际传不到 action_head 权重，
    #   导致 ckpt 出来的 delta_q_pred_l2_last 和不加正则一模一样（0.65 rad vs 0.65 rad）。
    #
    #   真正的正则项现在已经移到 `pi_action_head.FlowMatchingActionHead.forward()`
    #   的 return 之前直接打在 `pred_velocity` 输出上，梯度直通 velocity_head 最后一层，
    #   零 BPTT 稀释，λ_reg=5 的梯度贡献和 action_loss 梯度比真的是 5:1。
    #
    #   这里只做一件事：把 action_head._last_step_scale_diag（正则末尾写的 step-local
    #   诊断 dict）镜像到 log_dict，这样 WandB / eval JSON 仍然能看到打点。
    # ------------------------------------------------------------------ #
    if getattr(model.args, "enable_action_head", False):
        _diag = None
        try:
            if hasattr(model, "action_head") and hasattr(model.action_head, "_last_step_scale_diag"):
                _diag = model.action_head._last_step_scale_diag
        except Exception:
            _diag = None
        if _diag is not None and isinstance(_diag, dict) and len(_diag) > 0:
            log_dict["_debug/step_scale_v_sq_mean/mean"] = float(_diag.get("v_sq_mean", float("nan")))
            log_dict["_debug/step_scale_penalty/mean"]   = float(_diag.get("penalty",  float("nan")))
            log_dict["_debug/step_scale_reg_weight/mean"] = float(_diag.get("lambda",   float("nan")))
            # 保留旧 API key（兼容旧的 eval_wam.sh print_key_metrics grep）
            # 旧 key 叫 step_scale_l2sq_mean，现在量纲不同了（E[v²] 不是 ||dq||²），所以也写一份，
            # 但数值含义换成 v_sq_mean（用户看数值大小就能判断：正常应该 ≈ 1.0）
            log_dict["_debug/step_scale_l2sq_mean/mean"] = log_dict["_debug/step_scale_v_sq_mean/mean"]

    # ------------------------------------------------------------------ #
    # P0 实验 · 训练期 loss 权重比例诊断（questions.md §1 Phase 2-B0）
    #   仅 rank 0 + 训练期 + 每 100 step 打印一次，性能开销可忽略。
    #   目的：定量对比「步级 L_action（per-step delta_q 监督）」的真实梯度贡献 vs
    #         「终端只看 final 的 L_goal / L_progress」的梯度贡献，若 ratio_g_a > 5
    #         则实锤根因：final-only 梯度压过步级梯度，导致每步尺度 ×40 膨胀。
    # ------------------------------------------------------------------ #
    do_p0_log = False
    try:
        import os as _os
        # --- step counter：用 module-level dict 做闭包自增（不再依赖 model.args.global_step） --
        global P0_LOSS_COUNTER
        if "P0_LOSS_COUNTER" not in globals():
            P0_LOSS_COUNTER = {"step": 0}

        # 训练期标志（outputs['__training'] 显式 True，或 model 自己 .train()）
        _is_training = bool(outputs.get("__training", False)) or bool(
            getattr(model, "training", False)
        )

        if _is_training:
            P0_LOSS_COUNTER["step"] += 1    # 每调一次训练期 internal_loss_fn 就 +1
            _gs = int(P0_LOSS_COUNTER["step"])
            PRINT_EVERY = 100

            if _gs % PRINT_EVERY == 0 or _gs <= 3:
                # ---- rank 判断双保险：torchrun 环境变量 RANK + td.get_rank() ----
                _rank_env = int(_os.environ.get("RANK", "0"))
                try:
                    import torch.distributed as _td
                    _td_ok = _td.is_available() and _td.is_initialized()
                    _rank_td = _td.get_rank() if _td_ok else _rank_env
                except Exception:
                    _rank_td = _rank_env
                _rank = max(_rank_env, _rank_td)   # 任一接口说 rank!=0 就别打
                do_p0_log = (_rank == 0)
        del _os
    except Exception:
        # 任何异常都静默跳过，P0 是可观测性，绝不阻塞训练
        do_p0_log = False

    if do_p0_log:
        import sys as _sys
        _gs = int(P0_LOSS_COUNTER["step"])

        a_raw  = float(log_dict.get("action_loss_raw",       float("nan")))
        a_w    = float(log_dict.get("action_loss_weight",    float("nan")))
        a_wgt  = float(log_dict.get("action_loss_weighted",  float("nan")))
        g_raw  = float(log_dict.get("goal_loss_raw",         float("nan")))
        g_w    = float(log_dict.get("goal_loss_weight",      float("nan")))
        g_wgt  = float(log_dict.get("goal_loss_weighted",    float("nan")))
        p_raw  = float(log_dict.get("progress_loss_raw",     float("nan")))
        p_w    = float(log_dict.get("progress_loss_weight",  float("nan")))
        p_wgt  = float(log_dict.get("progress_loss_weighted", float("nan")))
        p_rel  = float(log_dict.get("progress_rel_mean",     float("nan")))
        p_pct  = float(log_dict.get("progress_pct_closer",   float("nan")))

        _eps = 1e-15
        ratio_g_a     = g_wgt / max(a_wgt, _eps)
        ratio_p_a     = p_wgt / max(a_wgt, _eps)
        ratio_raw_g_a = g_raw / max(a_raw, _eps)

        line = (
            f"[P0 LOSS step={_gs:>6}]  "
            f"action={a_raw:.4e} ×λ{a_w:.3f}={a_wgt:.4e}  |  "
            f"goal={g_raw:.4e} ×λ{g_w:.3f}={g_wgt:.4e}  |  "
            f"prog={p_raw:.4e}(rel={p_rel:+.3e},pct={p_pct:>5.1f}%) ×λ{p_w:.3f}={p_wgt:.4e}  ||  "
            f"R_g/a={ratio_g_a:>7.2f}  R_p/a={ratio_p_a:>7.2f}  Rraw_g/a={ratio_raw_g_a:>7.2f}"
        )
        print(line, flush=True, file=_sys.stderr)
        del _sys

    _append_action_goal_logging_stats(model, outputs, data_dict, log_dict)

    if train_scene_loss:
        log_dict = metrics_utils.collect_per_domain_metrics(
            model.args,
            model.device,
            data_dict,
            output_scene_flows,
            gt_scene_flows,
            per_point_loss,
            weights,
            moved,
            static,
            pred_exists_supervised,
            log_var,
            metric_keys,
            log_dict,
            outputs["pred"],
            lambda *args: compute_single_output_metrics(
                model.args,
                *args,
                var_floor=var_floor,
                var_ceiling=var_ceiling,
            ),
        )

    log_dict["total_loss"] = total_loss.detach().float().item()

    # ------------------------------------------------------------------ #
    #  Filtered metrics (eval only)                                      #
    # ------------------------------------------------------------------ #
    if train_scene_loss and (not training) and ("scene_filter_mask" in data_dict):
        conf_seed = data_dict.get("confidence_seed", None)
        if conf_seed is not None:
            if isinstance(conf_seed, torch.Tensor):
                if conf_seed.numel() == 1:
                    seed_val = int(conf_seed.item())
                else:
                    unique = torch.unique(conf_seed.detach().view(-1))
                    assert unique.numel() == 1, "Mixed confidence seeds detected in batch"
                    seed_val = int(unique.item())
            else:
                seed_val = int(conf_seed)
            assert seed_val == int(model.args.seed), (
                f"Confidence seed mismatch: file seed={seed_val}, args.seed={model.args.seed}"
            )

        l2_full = torch.norm(output_scene_flows - gt_scene_flows, dim=-1)  # (B,T,Ns)

        filt = data_dict["scene_filter_mask"].to(l2_full.device).bool()
        valid = filt & pred_exists_supervised

        def _masked_mean(x, m):
            if m.any():
                return x[m].mean().item()
            return float("nan")

        log_dict["filtered_l2/mean"] = _masked_mean(l2_full, valid)
        log_dict["filtered_l2_moved/mean"] = _masked_mean(l2_full, valid & moved)
        log_dict["filtered_l2_static/mean"] = _masked_mean(l2_full, valid & static)

    return total_loss, log_dict


def loss_fn(
    model,
    outputs,
    data_dict,
    training: bool,
    var_floor: float,
    var_ceiling: float,
    sim_domain_keywords: list[str],
    sim_var_const: float,
    uncertainty_logvar_weight: float,
):
    def _compute_loss():
        return internal_loss_fn(
            model,
            outputs,
            data_dict,
            training,
            var_floor=var_floor,
            var_ceiling=var_ceiling,
            sim_domain_keywords=sim_domain_keywords,
            sim_var_const=sim_var_const,
            uncertainty_logvar_weight=uncertainty_logvar_weight,
        )

    return safe_loss_computation(
        _compute_loss,
        f"loss computation (training={training})",
    )
