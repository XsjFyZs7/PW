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

import copy
import os
import sys
import numpy as np
from argparse import ArgumentParser

LOCAL_DATASET_DIR = os.environ.get('LOCAL_DATASET_DIR', '/dataset')
DOMAIN_TO_DATA_DIR = {
    'behavior': f'{LOCAL_DATASET_DIR}/behavior/wds',
    'droid': f'{LOCAL_DATASET_DIR}/droid/wds',
}

def str_to_bool(value):
    """Convert string representations to boolean values."""
    if isinstance(value, bool):
        return value
    if value.lower() in ('true', 't', 'yes', 'y', '1'):
        return True
    elif value.lower() in ('false', 'f', 'no', 'n', '0'):
        return False
    else:
        raise ValueError(f"Invalid boolean value: {value}")

def str_to_none(value):
    """Convert 'none' or 'None' string to Python None, leave other values unchanged."""
    if isinstance(value, str) and value.lower() == 'none':
        return None
    return value


def parse_optional_int(value, arg_name: str):
    """Parse an optional integer CLI value where None means unset."""
    if value is None:
        return None
    if isinstance(value, (int, np.integer)):
        parsed = int(value)
    elif isinstance(value, str):
        if value.lower() == "none":
            return None
        try:
            parsed = int(value)
        except ValueError as exc:
            raise ValueError(f"{arg_name} must be an integer or 'none', got {value!r}") from exc
    else:
        raise ValueError(f"{arg_name} must be an integer or 'none', got type {type(value).__name__}")
    if parsed < 1:
        raise ValueError(f"{arg_name} must be >= 1 when specified, got {parsed}")
    return parsed


def _collect_explicit_cli_dests(parser: ArgumentParser, argv: list[str]) -> set[str]:
    option_to_dest = {}
    for action in parser._actions:
        for option in action.option_strings:
            option_to_dest[option] = action.dest
    explicit_options = set()
    for token in argv:
        if not token.startswith("-"):
            continue
        explicit_options.add(token.split("=", 1)[0])
    return {option_to_dest[opt] for opt in explicit_options if opt in option_to_dest}

def parse_args(skip_command_line=False):
    parser = ArgumentParser()
    # general
    parser.add_argument('--seed', '-s', type=int, default=-1)
    parser.add_argument('--deterministic_data', '-det', type=str, default='false', help='Use deterministic data')
    parser.add_argument('--deterministic_train', type=str, default='false', help='Use deterministic data pipeline for training (disables resampling)')
    parser.add_argument('--deterministic_algorithms', type=str, default='false',
                        help='Force torch deterministic algorithms (may error if unsupported ops are used)')
    parser.add_argument('--log_dir', '-ld', type=str, default='train_logs')
    parser.add_argument('--exp_name', '-en', type=str, default=None, help='Experiment name; if not provided, will be auto-generated')
    parser.add_argument('--distributed', '-ddp', type=str, default='false', help='Use DDP')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--batch_size', '-b', type=int, default=22)
    parser.add_argument('--eval_batch_size', type=int, default=None,
                        help='Batch size used for eval/test loops. None means reuse --batch_size.')
    parser.add_argument('--num_epochs', '-ne', type=int, default=200)
    parser.add_argument('--num_workers', '-nw', type=int, default=16)
    parser.add_argument('--eval_num_workers', '-enw', type=int, default=5)
    parser.add_argument('--eval_freq', '-ef', type=int, default=600, help='Evaluate every N batches (equivalent to seconds in previous version)')
    parser.add_argument('--save_freq', '-sf', type=int, default=1800, help='Save checkpoint every N batches (equivalent to seconds in previous version)')
    parser.add_argument('--num_eval_batches', '-ntb', type=int, default=10)
    parser.add_argument('--model_path', type=str, required=False, help='Path to the model checkpoint to load')
    parser.add_argument('--allow_optimizer_reset', type=str, default='false',
                        help='Allow optimizer reset if checkpoint optimizer state is incompatible')
    parser.add_argument('--grad_clip_max_norm', '-gcmn', type=float, default=5.0)
    parser.add_argument('--data_dirs', '-dd', type=str, default=None, help='comma separated list of data directories')
    parser.add_argument('--max_train_steps', type=int, default=-1, help='Stop training after this many train steps (<=0 disables)')
    parser.add_argument(
        '--train_splits',
        type=str,
        default=None,
        help='Optional comma-separated split override for training dataloader (for example: train or test).',
    )
    # robot sampler
    parser.add_argument('--max_robot_points', '-mrp', type=int, default=500)
    # augmentation (fixed defaults; only keep camera/point caps)
    parser.add_argument('--max_scene_points', '-msp', type=int, default=12000)
    parser.add_argument(
        '--train_min_num_cameras',
        type=str,
        default='1',
        help="Minimum number of cameras to sample during training ('none' = auto, clipped by per-sample availability).",
    )
    parser.add_argument(
        '--train_max_num_cameras',
        type=str,
        default='3',
        help="Maximum number of cameras to sample during training ('none' = auto, clipped by per-sample availability).",
    )
    parser.add_argument(
        '--eval_min_num_cameras',
        type=int,
        default=2,
        help='Minimum number of cameras to sample during evaluation.',
    )
    parser.add_argument(
        '--eval_max_num_cameras',
        type=int,
        default=2,
        help='Maximum number of cameras to sample during evaluation.',
    )
    # visualization (train-time visualization removed in release)
    # data
    parser.add_argument('--robot_features', '-rfeat', type=str, default='robot_flows,robot_colors,robot_normals,gripper_open,robot_velocity,robot_acceleration')
    parser.add_argument('--scene_features', '-sfeat', type=str, default='scene_flows,scene_colors,scene_normals,gripper_open,dist2robot')
    parser.add_argument('--domains', '-dom', type=str, default='', required=False, help='comma separated list of domains')
    # optimizer
    parser.add_argument('--base_lr', type=float, default=0.0001)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    # dynamics
    parser.add_argument('--grid_size', '-gs', type=float, default=0.015)
    # optional PI-style action trajectory head
    parser.add_argument('--enable_action_head', type=str, default='false',
                        help='Enable the PI-style flow-matching action head.')
    parser.add_argument('--action_horizon', type=int, default=10,
                        help='Number of future action steps predicted by the action head.')
    # P1-A §10 推荐先做 delta_q：避免 IK，可直接累计得到 q_{0:H}，更稳定可控
    parser.add_argument('--action_target', type=str, default='delta_q', choices=['delta_ee', 'delta_q'],
                        help='Action head output space: delta_q = joint increment (P1-A default, IK-free); '
                             'delta_ee = end-effector increment (legacy)')
    parser.add_argument('--action_dim', type=int, default=7,
                        help='Action dimension. Franka delta-EEF and delta-q both use 7 by default.')
    parser.add_argument('--action_loss_weight', type=float, default=1.0,
                        help='Weight applied to action_loss before adding it to the PointWorld loss.')
    parser.add_argument('--action_q_scale', type=float, default=0.25,
                        help='Radians mapped to one normalized unit for delta-q labels.')
    parser.add_argument('--action_condition_max_tokens', type=int, default=1024,
                        help='Maximum PointWorld scene+robot tokens used by the action head condition.')
    parser.add_argument('--action_head_hidden_dim', type=int, default=256,
                        help='Hidden dimension of the flow-matching action head.')
    parser.add_argument('--action_head_num_layers', type=int, default=4,
                        help='Number of transformer decoder layers in the action head.')
    parser.add_argument('--action_head_num_heads', type=int, default=8,
                        help='Number of attention heads in the action head.')
    parser.add_argument('--action_head_dropout', type=float, default=0.1,
                        help='Dropout used by the action head transformer layers.')
    parser.add_argument('--action_num_inference_steps', type=int, default=4,
                        help='Euler integration steps for action sampling.')
    parser.add_argument('--action_noise_beta_alpha', type=float, default=1.5,
                        help='Beta alpha for flow-matching timestep sampling.')
    parser.add_argument('--action_noise_beta_beta', type=float, default=1.0,
                        help='Beta beta for flow-matching timestep sampling.')
    parser.add_argument('--action_noise_s', type=float, default=0.999,
                        help='Flow-matching noise schedule scale.')
    parser.add_argument('--action_num_timestep_buckets', type=int, default=1000,
                        help='Number of discrete timestep buckets for action time embeddings.')
    parser.add_argument('--action_xyz_scale', type=float, default=0.05,
                        help='Meters mapped to one normalized unit for action delta xyz labels.')
    parser.add_argument('--action_rot_scale', type=float, default=0.25,
                        help='Radians mapped to one normalized unit for action delta rotation labels.')
    parser.add_argument('--action_clip_norm', type=float, default=1.0,
                        help='Clip normalized action targets to [-value, value]; <=0 disables clipping.')
    parser.add_argument('--goal_conditioned_action', type=str, default='false',
                        help='Condition the action head on a goal_gripper_pose token.')
    parser.add_argument('--freeze_pointworld_backbone', type=str, default='false',
                        help='Freeze PointWorld backbone and train only action head related modules.')
    parser.add_argument('--train_scene_loss', type=str, default='true',
                        help='Keep scene-flow loss in total loss. Set false for action-only training.')
    parser.add_argument('--goal_loss_weight', type=float, default=1.0,
                        help='Weight applied to terminal goal-reaching loss.')
    parser.add_argument('--progress_loss_weight', type=float, default=0.1,
                        help='Weight applied to progress-towards-goal loss.')
    # ----- P1-A: loss weights & world regularization -----
    parser.add_argument('--world_loss_weight', type=float, default=0.1,
                        help='Lambda_w for scene/world flow loss (fusion-trunk regularization).')
    parser.add_argument('--step_scale_reg_weight', type=float, default=5.0,
                        help='Lambda for horizon-aware step-scale regularization. Set 0 to disable, suggested start [2,10].')
    # ----- P1-A: fusion trunk (action-only adapter) -----
    parser.add_argument('--fusion_trunk_num_layers', type=int, default=3,
                        help='Number of Transformer Encoder layers in the P1-A fusion trunk (recommended 2-4).')
    parser.add_argument('--fusion_trunk_num_heads', type=int, default=8,
                        help='Number of attention heads in each P1-A fusion trunk layer.')
    parser.add_argument('--fusion_trunk_dropout', type=float, default=0.1,
                        help='Dropout used by P1-A fusion trunk Transformer layers.')
    # normalization
    parser.add_argument('--norm_stats_path', type=str, default='stats/droid', help='Path to folder containing precomputed JSON files with normalization statistics')
    # scene encoder (release: fixed to DINOv3 ViT-L16 multi-layer 2D)
    # ----- P1-A: grouped learning-rate ratios (action > encoder > world) -----
    parser.add_argument('--lr_action_ratio', type=float, default=10.0,
                        help='Relative LR multiplier for the action param group (fusion_trunk + action_head + goal_encoder).')
    parser.add_argument('--lr_encoder_ratio', type=float, default=3.0,
                        help='Relative LR multiplier for the shared-encoder param group.')
    parser.add_argument('--lr_world_ratio', type=float, default=1.0,
                        help='Relative LR multiplier for the world-body param group (dynamics_predictor).')
    # ----- P1-A: staged unfreeze schedule -----
    parser.add_argument('--action_warmup_steps', type=int, default=500,
                        help='Train only the action param group for this many steps before opening any other group.')
    parser.add_argument('--unfreeze_encoder_after_steps', type=int, default=1500,
                        help='Open the shared-encoder param group after this many global train steps.')
    parser.add_argument('--unfreeze_world_after_steps', type=int, default=3000,
                        help='Open the world-body (dynamics_predictor) param group after this many global train steps.')
    # compile / performance controls
    parser.add_argument('--disable_compile', type=str, default='false', help='Disable torch.compile for inference-only paths')
    # robot + deployment options: selection handled via deploy/robots.py (ROBOT_TYPE)
    # ----- DINOv3 aggregation options (fixed) -----
    parser.add_argument('--depth_threshold', '-dt', type=float, default=0.003, help='Depth threshold for visibility mask')
    # predictor
    parser.add_argument('--ptv3_size', '-ptv3s', type=str, default='base', help='Size of the ptv3 backbone (small|base|large)')
    parser.add_argument('--ptv3_patch_size', '-ptv3ps', type=int, default=256, help='Patch size for ptv3 backbone')
    parser.add_argument('--predictor_dim', '-pd', type=int, default=256, help='Dimension of predictor')
    # loss
    parser.add_argument('--huber_delta', '-hdl', type=float, default=5.0, help='Delta for huber loss')
    # aleatoric uncertainty
    # confidence threshold for uncertainty-aware metrics / viz
    parser.add_argument('--confidence_thres', '-cth', type=float, default=0.8,
                        help='Confidence threshold (0..1) for uncertainty-aware L2 metrics and filtering')
    # eval
    parser.add_argument('--eval_exp_name', '-ev', type=str, default=None)
    parser.add_argument('--eval_num_batches', '-enb', type=int, default=-1, help='Number of batches to evaluate (-1 for all)')
    parser.add_argument('--run_confidence_annotation', type=str, default='false',
                        help='Run a pass over eval_splits to store expert confidence arrays (B,T,Ns) per sample in H5 files; used later to compute filtered metrics.')
    parser.add_argument('--allow_missing_confidence_mask', type=str, default='false',
                        help='Allow evaluation to proceed if expert confidence masks are missing (skips filtered metrics).')
    parser.add_argument('--eval_viz_num', type=int, default=-1,
                        help='Number of eval samples to visualize (-1 disables visualization).')
    parser.add_argument('--eval_skip_viz', type=str, default='false',
                        help='Disable evaluation visualization even if eval_viz_num > 0.')
    parser.add_argument('--viewer_port', type=int, default=8080,
                        help='Viser viewer port for evaluation visualization.')

    # ----- P1-A Todo #16: standalone action-only eval (eval_action.py / eval_action.sh) -----
    # These CLI options mirror the design tables in docs/wam_todo.md and keep the same
    # bool(str) / str2bool convention as the rest of the release parser.
    parser.add_argument('--eval_action_only_mode', type=str, default='both',
                        help="eval_action mode: world_action | action_only | both")
    parser.add_argument('--eval_action_num_batches', type=int, default=-1,
                        help='Number of batches for action-only eval (-1 = full split).')
    parser.add_argument('--eval_action_target_space', type=str, default='auto',
                        help='auto = args.action_target; or force delta_q / delta_ee.')
    parser.add_argument('--eval_action_success_q_thresh', type=str, default='0.02,0.05',
                        help='Comma separated joint-space success thresholds (rad).')
    parser.add_argument('--eval_action_success_ee_pos_thresh', type=str, default='0.02,0.05',
                        help='Comma separated EE position success thresholds (meters).')
    parser.add_argument('--eval_action_success_ee_rot_thresh', type=str, default='0.05,0.1',
                        help='Comma separated EE rotation success thresholds (rad).')
    parser.add_argument('--eval_action_write_npz', type=str, default='false',
                        help='Whether to dump per-sample action trajectories as trajectories_action.npz.')
    parser.add_argument('--eval_action_metrics_prefix', type=str, default='',
                        help='Optional prefix prepended to metrics_action.json keys.')
    if skip_command_line:
        raw_argv = []
        args = parser.parse_args([])
    else:
        raw_argv = sys.argv[1:]
        args = parser.parse_args()

    # make a deep copy of the args, this will be used for wandb sweeps
    args.og_args = copy.deepcopy(args)
    args._explicit_cli_dests = _collect_explicit_cli_dests(parser, raw_argv)

    # convert string arguments (which are supposed to be booleans or None) to bool or None
    for action in parser._actions:
        dest = action.dest
        if dest == 'help':
            continue
        val  = getattr(args, dest)
        # only care about str‑typed args
        if action.type is str:
            default = action.default
            if isinstance(default, str) and default.lower() in ('true','false'):
                setattr(args, dest, str_to_bool(val))
            elif default is None or (isinstance(default, str) and default.lower() == 'none'):
                setattr(args, dest, str_to_none(val))

    # Release-fixed defaults for trimmed CLI
    args.amp = True

    if args.deterministic_train:
        args.deterministic_data = True
    args.train_min_num_cameras = parse_optional_int(args.train_min_num_cameras, "--train_min_num_cameras")
    args.train_max_num_cameras = parse_optional_int(args.train_max_num_cameras, "--train_max_num_cameras")
    if args.train_min_num_cameras is not None and args.train_max_num_cameras is not None:
        if args.train_min_num_cameras > args.train_max_num_cameras:
            raise ValueError(
                "--train_min_num_cameras must be <= --train_max_num_cameras "
                f"(got {args.train_min_num_cameras} > {args.train_max_num_cameras})"
            )
    if args.eval_min_num_cameras < 1:
        raise ValueError(f"--eval_min_num_cameras must be >= 1, got {args.eval_min_num_cameras}")
    if args.eval_max_num_cameras < 1:
        raise ValueError(f"--eval_max_num_cameras must be >= 1, got {args.eval_max_num_cameras}")
    if args.eval_min_num_cameras > args.eval_max_num_cameras:
        raise ValueError(
            "--eval_min_num_cameras must be <= --eval_max_num_cameras "
            f"(got {args.eval_min_num_cameras} > {args.eval_max_num_cameras})"
        )
    # convert comma separated strings to lists
    args.robot_features = [name.strip() for name in args.robot_features.split(',')]
    args.scene_features = [name.strip() for name in args.scene_features.split(',')]

    expected_robot_features = [
        'robot_flows', 'robot_colors', 'robot_normals',
        'gripper_open', 'robot_velocity', 'robot_acceleration',
    ]
    expected_scene_features = [
        'scene_flows', 'scene_colors', 'scene_normals',
        'gripper_open', 'dist2robot',
    ]
    if args.robot_features != expected_robot_features:
        raise ValueError(
            f"Unsupported robot_features for release: {args.robot_features}. "
            f"Expected: {expected_robot_features}"
        )
    if args.scene_features != expected_scene_features:
        raise ValueError(
            f"Unsupported scene_features for release: {args.scene_features}. "
            f"Expected: {expected_scene_features}"
        )
    # validate and default
    if args.eval_batch_size is None:
        args.eval_batch_size = args.batch_size
    if args.eval_batch_size < 1:
        raise ValueError(f"--eval_batch_size must be >= 1, got {args.eval_batch_size}")

    args.domains = [name.strip() for name in args.domains.split(',')] if args.domains else []
    if any(domain.startswith('droid') for domain in args.domains):
        args.dynamics_head_init_scale = 1.0
    else:
        args.dynamics_head_init_scale = 0.0
    # map domains to data dirs if not provided
    if args.data_dirs is None:
        args.data_dirs = []
        for domain in args.domains:
            args.data_dirs.append(DOMAIN_TO_DATA_DIR[domain])
    else:
        args.data_dirs = [name.strip() for name in args.data_dirs.split(',')]
    assert len(args.data_dirs) == len(args.domains), f'expected data_dirs and domains to have one to one mapping, got {len(args.data_dirs)} and {len(args.domains)}'
    # set a random random seed if None
    if args.seed == -1:
        import time
        args.seed = int(time.time_ns() + os.getpid()) % 1000000
    if args.eval_exp_name:
        args.amp = False  # often lead to NaN during eval

    if args.max_train_steps == 0:
        raise ValueError("--max_train_steps must be positive or -1")
    if args.max_train_steps < -1:
        raise ValueError("--max_train_steps must be -1 or a positive integer")

    if args.enable_action_head:
        if args.action_dim != 7:
            raise ValueError(f"--action_dim currently supports only Franka 7D actions, got {args.action_dim}")
        if args.action_horizon < 1 or args.action_horizon > 10:
            raise ValueError(f"--action_horizon must be in [1, 10], got {args.action_horizon}")
        if args.action_condition_max_tokens < 1:
            raise ValueError(
                f"--action_condition_max_tokens must be >= 1 when action head is enabled, "
                f"got {args.action_condition_max_tokens}"
            )
        if args.action_head_hidden_dim % args.action_head_num_heads != 0:
            raise ValueError(
                "--action_head_hidden_dim must be divisible by --action_head_num_heads "
                f"(got {args.action_head_hidden_dim} and {args.action_head_num_heads})"
            )
        if args.action_num_inference_steps < 1:
            raise ValueError(f"--action_num_inference_steps must be >= 1, got {args.action_num_inference_steps}")
        if args.action_target == 'delta_ee':
            if args.action_xyz_scale <= 0 or args.action_rot_scale <= 0:
                raise ValueError("--action_xyz_scale and --action_rot_scale must be positive")
        elif args.action_target == 'delta_q':
            if args.action_q_scale <= 0:
                raise ValueError("--action_q_scale must be positive when --action_target=delta_q")

    if args.goal_conditioned_action and not args.enable_action_head:
        raise ValueError("--goal_conditioned_action=true requires --enable_action_head=true")
    if args.freeze_pointworld_backbone and not args.enable_action_head:
        raise ValueError("--freeze_pointworld_backbone=true requires --enable_action_head=true")
    if not args.train_scene_loss and not args.enable_action_head:
        raise ValueError("--train_scene_loss=false requires --enable_action_head=true for action-only training")
    # P1-A §10: goal-conditioned training is now fully supported for BOTH delta_q and
    # delta_ee (see todo #8 / #9 for the joint-space goal/progress degradation path and
    # the EE-space rollout branch respectively).  The legacy delta_ee-only guard has been
    # removed to align with the document's "start with delta_q" recommendation.
    if args.goal_conditioned_action and args.action_target not in ('delta_ee', 'delta_q'):
        raise ValueError(
            "goal_conditioned_action is only supported for --action_target in "
            f"['delta_ee', 'delta_q'], got action_target='{args.action_target}'"
        )

    # Forward-looking safety: any new action_target value added to the parser's choices
    # above MUST also have (a) denormalization in BaseModel._maybe_run_action_head and
    # (b) a goal/progress branch in losses._compute_goal_progress_losses.  We enforce
    # this here so new callers don't silently lose goal/progress supervision.
    _SUPPORTED_ACTION_TARGETS = ('delta_ee', 'delta_q')
    if args.enable_action_head and args.action_target not in _SUPPORTED_ACTION_TARGETS:
        raise NotImplementedError(
            f"--action_target='{args.action_target}' is not yet fully wired into the "
            f"P1-A training stack.  Add denormalization logic to "
            f"BaseModel._maybe_run_action_head and a rollout branch in "
            f"losses._compute_goal_progress_losses, then add the new value to "
            f"_SUPPORTED_ACTION_TARGETS in arguments.py."
        )
    if args.freeze_pointworld_backbone and args.train_scene_loss:
        raise ValueError("--freeze_pointworld_backbone=true is incompatible with --train_scene_loss=true")
    if args.goal_loss_weight < 0:
        raise ValueError(f"--goal_loss_weight must be >= 0, got {args.goal_loss_weight}")
    if args.progress_loss_weight < 0:
        raise ValueError(f"--progress_loss_weight must be >= 0, got {args.progress_loss_weight}")
    if args.step_scale_reg_weight < 0:
        raise ValueError(f"--step_scale_reg_weight must be >= 0, got {args.step_scale_reg_weight}")

    # ----- P1-A: loss weight validations -----
    if args.world_loss_weight < 0:
        raise ValueError(f"--world_loss_weight must be >= 0, got {args.world_loss_weight}")

    # ----- P1-A: fusion trunk + action-head validations -----
    if args.enable_action_head:
        if args.fusion_trunk_num_layers < 1:
            raise ValueError(
                f"--fusion_trunk_num_layers must be >= 1 (P1-A fusion trunk is mandatory "
                f"when enable_action_head=true), got {args.fusion_trunk_num_layers}"
            )
        if args.fusion_trunk_num_heads < 1:
            raise ValueError(
                f"--fusion_trunk_num_heads must be >= 1, got {args.fusion_trunk_num_heads}"
            )
        if args.predictor_dim % args.fusion_trunk_num_heads != 0:
            raise ValueError(
                f"--predictor_dim ({args.predictor_dim}) must be divisible by "
                f"--fusion_trunk_num_heads ({args.fusion_trunk_num_heads})"
            )
        if args.fusion_trunk_dropout < 0.0 or args.fusion_trunk_dropout >= 1.0:
            raise ValueError(
                f"--fusion_trunk_dropout must be in [0, 1), got {args.fusion_trunk_dropout}"
            )

    # ----- P1-A: grouped LR ratio validations -----
    if args.enable_action_head:
        if args.lr_action_ratio <= 0 or args.lr_encoder_ratio <= 0 or args.lr_world_ratio <= 0:
            raise ValueError(
                "--lr_action_ratio / --lr_encoder_ratio / --lr_world_ratio must all be > 0, "
                f"got {args.lr_action_ratio} / {args.lr_encoder_ratio} / {args.lr_world_ratio}"
            )
        if not (args.lr_action_ratio >= args.lr_encoder_ratio >= args.lr_world_ratio):
            raise ValueError(
                "P1-A requires lr_action_ratio >= lr_encoder_ratio >= lr_world_ratio "
                f"(action group fastest, world group slowest); got "
                f"{args.lr_action_ratio} >= {args.lr_encoder_ratio} >= {args.lr_world_ratio}"
            )

    # ----- P1-A: staged unfreeze validations -----
    if args.enable_action_head:
        if args.action_warmup_steps < 0:
            raise ValueError(f"--action_warmup_steps must be >= 0, got {args.action_warmup_steps}")
        if args.unfreeze_encoder_after_steps < 0:
            raise ValueError(
                f"--unfreeze_encoder_after_steps must be >= 0, got {args.unfreeze_encoder_after_steps}"
            )
        if args.unfreeze_world_after_steps < 0:
            raise ValueError(
                f"--unfreeze_world_after_steps must be >= 0, got {args.unfreeze_world_after_steps}"
            )
        if not (args.action_warmup_steps <= args.unfreeze_encoder_after_steps <= args.unfreeze_world_after_steps):
            raise ValueError(
                "P1-A staged unfreeze order must be: "
                "action_warmup_steps <= unfreeze_encoder_after_steps <= unfreeze_world_after_steps; "
                f"got {args.action_warmup_steps} <= {args.unfreeze_encoder_after_steps} <= {args.unfreeze_world_after_steps}"
            )

    if args.train_splits is not None:
        train_splits = [split.strip() for split in args.train_splits.split(',') if split.strip()]
        if len(train_splits) == 0:
            raise ValueError("--train_splits must include at least one split name")
        valid_splits = {"train", "test"}
        invalid_splits = [split for split in train_splits if split not in valid_splits]
        if invalid_splits:
            raise ValueError(
                f"--train_splits contains unsupported split(s): {invalid_splits}. "
                f"Supported splits: {sorted(valid_splits)}"
            )
        args.train_splits = train_splits[0] if len(train_splits) == 1 else train_splits
    
    return args
