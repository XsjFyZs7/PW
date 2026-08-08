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

    has_q = "delta_q_actions" in outputs
    has_ee = "delta_ee_actions" in outputs

    # ------------------------------------------------------------
    # (1) action fidelity (joint and/or ee)
    # ------------------------------------------------------------
    if has_q:
        pred_q = outputs["delta_q_actions"].to(device=device, dtype=dtype)  # (B,H,7)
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
                    # delta_q path: skip for now (would need FK → keep EE metrics as EE-route only)
                    final_xyz, final_quat = None, None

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