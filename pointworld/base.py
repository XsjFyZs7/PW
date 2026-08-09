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
from pathlib import Path
import torch
import torch.nn as nn
import torch.distributed as dist
import yaml
from ptv3.ptv3 import PointTransformerV3, MLP
from scene_featurizer import SceneFeatureEncoder
from pointworld.embeddings import TemporalEmbedding
from pointworld import norm_stats as norm_stats_utils
from pointworld import losses as losses_utils
from pointworld import metrics as metrics_utils
from pointworld.pi_action_head import (
    DeltaEEActionScales,
    DeltaQActionScales,
    FlowMatchingActionHead,
    build_delta_ee_action_targets,
    build_delta_q_action_targets,
    denormalize_delta_ee_actions,
    denormalize_delta_q_actions,
    normalize_delta_ee_actions,
    normalize_delta_q_actions,
)
from utils import handle_nan_outputs

UNCERTAINTY_LOGVAR_WEIGHT = 1.0
SIM_VAR_CONST = 1e-3
CONTEXT_HORIZON = 1
PRED_HORIZON = 10
VAR_FLOOR = 1e-6
VAR_CEILING = 1e2
SIM_DOMAIN_KEYWORDS = ["behavior"]
PTV3_DROP_PATH = 0.3
_PTV3_BLUEPRINT = None


def _load_ptv3_blueprint():
    global _PTV3_BLUEPRINT
    if _PTV3_BLUEPRINT is not None:
        return _PTV3_BLUEPRINT
    blueprint_path = Path(__file__).resolve().parent.parent / "ptv3" / "ptv3_arch.yaml"
    if not blueprint_path.is_file():
        raise FileNotFoundError(f"PTV3 blueprint not found: {blueprint_path}")
    with open(blueprint_path, "r") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict) or "sizes" not in data:
        raise ValueError("ptv3_arch.yaml must contain a top-level 'sizes' mapping")
    sizes = data["sizes"]
    if not isinstance(sizes, dict) or not sizes:
        raise ValueError("ptv3_arch.yaml 'sizes' must be a non-empty mapping")
    _PTV3_BLUEPRINT = sizes
    return _PTV3_BLUEPRINT


def _prepare_log_var_for_confidence(log_var, domains):
    if log_var is None:
        raise RuntimeError("log_var is required to compute confidence.")
    if not isinstance(domains, (list, tuple)):
        raise TypeError("domains must be a list or tuple of domain strings.")
    if log_var.ndim != 4:
        raise ValueError(f"log_var must be 4D (B,T,Ns,C); got shape {tuple(log_var.shape)}")
    B = log_var.shape[0]
    if len(domains) != B:
        raise ValueError(f"Domain list length ({len(domains)}) must match batch size ({B}).")

    sim_b = torch.tensor(
        [any(k in dom for k in SIM_DOMAIN_KEYWORDS) for dom in domains],
        device=log_var.device,
        dtype=torch.bool,
    )
    if sim_b.any():
        sim_mask = sim_b.view(B, 1, 1, 1).expand_as(log_var)
        real_b = ~sim_b
        if real_b.any():
            s_min_tmp = math.log(VAR_FLOOR)
            s_max_tmp = math.log(VAR_CEILING)
            clamped = log_var.detach().clamp(min=s_min_tmp, max=s_max_tmp)
            real_logvar = clamped[real_b]
            real_var_mean = real_logvar.exp().mean().clamp(
                min=float(VAR_FLOOR), max=float(VAR_CEILING)
            )
            const_val = float(real_var_mean.log().item())
        else:
            const_val = math.log(SIM_VAR_CONST)
        const_tensor = torch.full_like(log_var, fill_value=const_val)
        log_var = torch.where(sim_mask, const_tensor, log_var)

    s_min = math.log(VAR_FLOOR)
    s_max = math.log(VAR_CEILING)
    return log_var.clamp(min=s_min, max=s_max)


def _resolve_arch_config(size: str) -> dict:
    sizes = _load_ptv3_blueprint()
    if size not in sizes:
        raise ValueError(f"Invalid model args.ptv3_size: {size}. Available: {sorted(sizes.keys())}")
    cfg = sizes[size]
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid config for size '{size}': expected mapping")
    alias = cfg.get("alias_of")
    if alias is not None:
        if alias not in sizes:
            raise ValueError(f"Invalid alias_of '{alias}' for size '{size}'")
        cfg = sizes[alias]
        if not isinstance(cfg, dict):
            raise ValueError(f"Invalid alias config for size '{alias}': expected mapping")
    return cfg


def _require_list(cfg: dict, key: str) -> list:
    if key not in cfg:
        raise KeyError(f"PTV3 blueprint missing required field '{key}'")
    value = cfg[key]
    if not isinstance(value, list):
        raise TypeError(f"PTV3 blueprint '{key}' must be a list")
    return value


def _resolve_channels(items: list, channels: int) -> tuple:
    out = []
    for item in items:
        if isinstance(item, str):
            if item != "channels":
                raise ValueError(f"Unsupported placeholder '{item}' in PTV3 blueprint")
            out.append(int(channels))
        else:
            out.append(int(item))
    return tuple(out)


def _resolve_patch_size(value, depth_len: int, patch_size: int) -> tuple:
    if value is None or value == "auto":
        return (int(patch_size),) * depth_len
    if isinstance(value, list):
        if len(value) != depth_len:
            raise ValueError("PTV3 patch size list must match depth length")
        return tuple(int(v) for v in value)
    raise TypeError("PTV3 patch size must be 'auto' or a list of ints")


def _resolve_stride(value, enc_depths: tuple) -> tuple:
    if value is None or value == "auto":
        return (2,) * (len(enc_depths) - 1)
    if isinstance(value, list):
        return tuple(int(v) for v in value)
    raise TypeError("PTV3 stride must be 'auto' or a list of ints")


def build_ptv3(channels, args):
    cfg = _resolve_arch_config(args.ptv3_size)
    if "channels_max" in cfg:
        assert channels <= int(cfg["channels_max"]), (
            f"it's recommended to use a decoder dimension of {cfg['channels_max']} or less"
        )
    if "channels_eq" in cfg:
        assert channels == int(cfg["channels_eq"]), (
            f"it's recommended to use a decoder dimension of {cfg['channels_eq']}"
        )

    enc_depths = tuple(_require_list(cfg, "enc_depths"))
    dec_depths = tuple(_require_list(cfg, "dec_depths"))
    enc_channels = _resolve_channels(_require_list(cfg, "enc_channels"), channels)
    dec_channels = _resolve_channels(_require_list(cfg, "dec_channels"), channels)
    enc_num_head = tuple(int(v) for v in _require_list(cfg, "enc_num_head"))
    dec_num_head = tuple(int(v) for v in _require_list(cfg, "dec_num_head"))
    stride = _resolve_stride(cfg.get("stride", "auto"), enc_depths)
    enc_patch_size = _resolve_patch_size(cfg.get("enc_patch_size", "auto"), len(enc_depths), args.ptv3_patch_size)
    dec_patch_size = _resolve_patch_size(cfg.get("dec_patch_size", "auto"), len(dec_depths), args.ptv3_patch_size)

    # Create the PointTransformerV3 with the configured parameters
    # attention registers are disabled in release configuration
    attn_cls = None
    attn_kwargs = {}

    return PointTransformerV3(
        in_channels=channels,
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
        stride=stride,
        enc_depths=enc_depths,
        enc_channels=enc_channels,
        enc_num_head=enc_num_head,
        enc_patch_size=enc_patch_size,
        dec_depths=dec_depths,
        dec_channels=dec_channels,
        dec_num_head=dec_num_head,
        dec_patch_size=dec_patch_size,
        mlp_ratio=4,
        qkv_bias=True,
        attn_drop=0,
        proj_drop=0,
        drop_path=PTV3_DROP_PATH,
        pre_norm=True,
        shuffle_orders=True,
        enable_rpe=False,
        traceable=True,
        mask_token=False,
        freeze_encoder=False,
        enc_mode=False,
        attention_cls=attn_cls,
        attention_kwargs=attn_kwargs,
    )


class FusionTrunk(nn.Module):
    """Action-only fusion adapter for P1-A.

    P1-A §5.1 / §8.2 必做项：
    - 输入：拼接后的 condition tokens (B, N_tokens, C) + bool mask (B, N_tokens)
      tokens 来源严格因果：scene_feat0 + robot_feat[:,0] + goal_token
    - 结构：2-4 层 Pre-LN Transformer Encoder（等价结构亦可）
    - 输出：同 shape 的 fused tokens (B, N_tokens, C)
    - 关键约束：本模块只服务于 action 路径，不读取任何 world branch /
      dynamics_predictor 的激活，绝不在 action 决策侧引入 future-conditioned 信息。
    """

    def __init__(
        self,
        channels: int,
        num_layers: int = 3,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(
                f"FusionTrunk channels ({channels}) must be divisible by num_heads ({num_heads})"
            )
        self.channels = channels
        self.num_layers = num_layers

        self.input_norm = nn.LayerNorm(channels)
        dim_ff = 4 * channels
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=channels,
                    nhead=num_heads,
                    dim_feedforward=dim_ff,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.output_norm = nn.LayerNorm(channels)

    def forward(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if tokens.ndim != 3 or tokens.shape[-1] != self.channels:
            raise ValueError(
                f"FusionTrunk expects tokens of shape (B, N, {self.channels}), "
                f"got {tuple(tokens.shape)}"
            )
        h = self.input_norm(tokens)
        # TransformerEncoderLayer 使用 src_key_padding_mask=True 表示 pad。
        key_padding_mask = None if mask is None else (~mask.bool())
        for layer in self.layers:
            h = layer(h, src_key_padding_mask=key_padding_mask)
        h = self.output_norm(h)
        # 残差：把 fusion trunk 定位为适配/重排而非从零重建，避免破坏 world-shaped 分布
        h = h + tokens
        return h, mask


class DynamicsPredictor(nn.Module):
    def __init__(self, args, in_channels, T):
        super().__init__()
        self.args, self.T, self.in_c = args, T, in_channels

        # Build the dynamics decoder based on size configuration
        self.predictor_model = build_ptv3(self.in_c, args)

        # Only predict T-1 timesteps since first timestep is input
        self.dynamics_head = nn.Sequential(MLP(in_channels, 128, 128), nn.Linear(128, 3 * (T-1)))
        with torch.no_grad():
            nn.init.kaiming_normal_(self.dynamics_head[-1].weight)
            self.dynamics_head[-1].weight.mul_(args.dynamics_head_init_scale)
            self.dynamics_head[-1].bias.zero_()

        # Add heteroscedastic uncertainty head - only for T-1 steps
        self.u_dim = 1
        self.log_var_head = nn.Sequential(
            MLP(in_channels, 128, 128),
            nn.Linear(128, self.u_dim * (T-1))
        )
        with torch.no_grad():
            self.log_var_head[-1].bias.fill_(math.log(0.005 ** 2))

        # Skip connection FiLM parameters for scene features
        self.skip_film_gamma = nn.Parameter(torch.ones(1, 1, in_channels))
        self.skip_film_beta = nn.Parameter(torch.zeros(1, 1, in_channels))

        # Robot global summary FiLM parameters
        self.robot_film_gamma = nn.Parameter(torch.ones(1, 1, in_channels))
        self.robot_film_beta = nn.Parameter(torch.zeros(1, 1, in_channels))

        self.register_buffer("_grid_size", torch.tensor([args.grid_size]), persistent=False)

    def forward(
        self,
        scene_coord0,
        scene_feat0,
        scene_exists0,
        robot_coord_seq,
        robot_feat,
        robot_exists,
        normalize_fn=None,
        unnormalize_fn=None,
        training=True,
        return_padded_scene_feat=False,
        return_padded_scene_feat_stats=False,
    ):
        """Dynamics predictor forward with optional P1-A diagnostics (#12)."""
        B, Ns, _ = scene_coord0.shape
        T, Nr = robot_coord_seq.shape[1:3]
        device = scene_coord0.device

        coord = torch.cat([scene_coord0, robot_coord_seq.reshape(B, T*Nr, 3)], dim=1)  # (B, Ns+T*Nr, 3)
        feat  = torch.cat([scene_feat0,  robot_feat.reshape(B, T*Nr, robot_feat.shape[-1])], dim=1)  # (B, Ns+T*Nr, D)
        exists = torch.cat([scene_exists0, robot_exists.reshape(B, T*Nr)], dim=1)  # (B, Ns+T*Nr)
        is_robot = torch.cat([
            torch.zeros(B, Ns, 1, dtype=torch.bool, device=device),
            torch.ones (B, T*Nr,1, dtype=torch.bool, device=device)
        ], dim=1).flatten()  # (B*(Ns+T*Nr),)
        batch = torch.arange(B, device=device).repeat_interleave(Ns + T*Nr)  # (B*(Ns+T*Nr),)

        # Create data dictionary for transformer
        data_dict = {
            "coord": coord[exists],
            "feat" : feat[exists],
            "batch": batch[exists.flatten()],
            "is_robot": is_robot[exists.flatten()],
            "grid_size": self._grid_size,
        }

        point = self.predictor_model(data_dict)

        # Extract features with skip connection and robot global summary
        with torch.autocast('cuda', enabled=False):
            # Extract scene and robot features separately
            scene_mask = ~is_robot[exists.flatten()]
            robot_mask = is_robot[exists.flatten()]

            scene_feat_output = point.feat.new_zeros(B, Ns, self.in_c)  # (B,Ns,D)
            scene_feat_output[scene_exists0] = point.feat[scene_mask]  # (B,Ns,D)

            # Apply skip connection with FiLM modulation for input scene features
            skip_modulated = scene_feat0 * self.skip_film_gamma + self.skip_film_beta

            # Assert that we have robot features when not ignoring robot
            assert robot_mask.any(), "Expected robot features when not ignoring robot, but robot_mask is empty"

            # Create padded robot features tensor and fill with actual features
            padded_robot_features = torch.zeros(B, T*Nr, self.in_c, device=point.feat.device)  # (B, T*Nr, D)
            padded_robot_features[robot_exists.reshape(B, T*Nr)] = point.feat[robot_mask]  # Fill valid positions

            # Reshape to (B, T, Nr, D) for easier processing
            padded_robot_features = padded_robot_features.view(B, T, Nr, self.in_c)

            # Compute global robot summary for each batch
            robot_global_summaries = []
            for b in range(B):
                # Get valid robot features for this batch across all timesteps
                batch_robot_exists = robot_exists[b]  # (T, Nr)
                batch_robot_features = padded_robot_features[b]  # (T, Nr, D)

                # Extract only valid robot features
                valid_robot_features = batch_robot_features[batch_robot_exists]  # (N_valid_robot, D)

                if valid_robot_features.shape[0] > 0:
            # Max pooling across all valid robot points for this batch
                    batch_summary = valid_robot_features.max(dim=0, keepdim=True)[0]  # (1, D)
                else:
                    # If no robot features in this batch, use zero
                    batch_summary = torch.zeros(1, self.in_c, device=point.feat.device)

                robot_global_summaries.append(batch_summary)

            robot_global_summary = torch.stack(robot_global_summaries, dim=0)  # (B, 1, D)
            robot_global_summary = robot_global_summary.expand(-1, Ns, -1)  # (B, Ns, D)
            # Apply FiLM modulation for robot global summary
            robot_modulated = robot_global_summary * self.robot_film_gamma + self.robot_film_beta
            padded_scene_feat = scene_feat_output + skip_modulated + robot_modulated

            # ------------------------------------------------------------------
            # P1-A §5.1 / todo #12: optional padded_scene_feat diagnostics.
            # padded_scene_feat is the world-shaped representation just before
            # dynamics_head / log_var_head. Track its numerical health alongside
            # fusion_trunk norms already logged in BaseModel._maybe_run_action_head.
            #
            # CRITICAL causality guarantee (P1-A §4.1): all diagnostics use a
            # .detach() copy and NEVER flow back into any action-side compute.
            # ------------------------------------------------------------------
            _psf = padded_scene_feat.detach().float()
            if scene_exists0 is not None:
                _valid_mask = scene_exists0.bool().unsqueeze(-1)  # (B,Ns,1)
                if _valid_mask.any():
                    _psf_valid = torch.masked_select(_psf, _valid_mask)
                else:
                    _psf_valid = _psf.reshape(-1)
            else:
                _psf_valid = _psf.reshape(-1)
            _psf_stats = None
            if return_padded_scene_feat_stats:
                _psf_norms = _psf.norm(dim=-1)  # (B,Ns)
                _psf_stats = {
                    "mean": _psf_valid.mean().item() if _psf_valid.numel() > 0 else 0.0,
                    "std": _psf_valid.std(unbiased=False).item() if _psf_valid.numel() > 1 else 0.0,
                    "norm_mean": _psf_norms.mean().item(),
                    "norm_std": _psf_norms.std(unbiased=False).item() if _psf_norms.numel() > 1 else 0.0,
                    "abs_max": _psf.abs().max().item() if _psf.numel() > 0 else 0.0,
                }

            # dynamics head - now only for T-1 steps
            dynamics_head_output = self.dynamics_head(padded_scene_feat)  # (B,Ns,3*(T-1))
            dynamics_partial = dynamics_head_output.view(B, Ns, self.T-1, 3)  # (B,Ns,T-1,3)
            dynamics_partial = dynamics_partial.permute(0,2,1,3)  # (B,T-1,Ns,3)

            # Add zeros for first timestep
            zeros_first = torch.zeros(B, 1, Ns, 3, device=dynamics_partial.device, dtype=dynamics_partial.dtype)
            dynamics = torch.cat([zeros_first, dynamics_partial], dim=1)  # (B,T,Ns,3)

            # uncertainty head - now only for T-1 steps
            log_var_output = self.log_var_head(padded_scene_feat)  # (B,Ns,u_dim*(T-1))
            log_var_partial = log_var_output.view(B, Ns, self.T-1, self.u_dim)  # (B,Ns,T-1,1)
            log_var_partial = log_var_partial.permute(0,2,1,3)  # (B,T-1,Ns,1)

            zeros_first_var = torch.zeros(B, 1, Ns, self.u_dim, device=log_var_partial.device, dtype=log_var_partial.dtype)
            log_var = torch.cat([zeros_first_var, log_var_partial], dim=1)  # (B,T,Ns,1)

            outputs = {"pred": dynamics, "log_var": log_var}
            if return_padded_scene_feat:
                outputs["padded_scene_feat"] = padded_scene_feat  # (B,Ns,C)
            if return_padded_scene_feat_stats and _psf_stats is not None:
                for _k, _v in _psf_stats.items():
                    outputs[f"padded_scene_feat/{_k}"] = _v

        return outputs


class BaseModel(nn.Module):
    def __init__(self, args, data_info_dict, rank: int = 0, cpu_pg=None):
        super().__init__()
        self.args = args
        self.device = args.device
        self.data_info_dict = data_info_dict
        self.T = CONTEXT_HORIZON + PRED_HORIZON
        self.rank = rank
        self.world_size = dist.get_world_size() if args.distributed else 1
        self.channels = args.predictor_dim
        self.cpu_pg = cpu_pg
        # ---------------------------- scene encoder ---------------------------- #
        self.scene_feature_encoder = SceneFeatureEncoder(
            args,
            self.channels,
            data_info_dict,
            rank,
            self.normalize_scene_features,
        )

        self.robot_proj = MLP(data_info_dict['robot_features_dim'], self.channels, self.channels)
        self.time_embed = TemporalEmbedding(self.channels)
        self.robot_type_emb = nn.Parameter(torch.zeros(1, self.channels))
        self.register_buffer("time_steps", torch.linspace(0, 1, self.T))
        with torch.no_grad():
            nn.init.kaiming_normal_(self.robot_type_emb)
            
        # ---------------------------- dynamics predictor ---------------------------- #
        self.dynamics_predictor = DynamicsPredictor(args, self.channels, self.T)

        # ---------------------------- optional action head ---------------------------- #
        self.enable_action_head = bool(getattr(args, "enable_action_head", False))
        self.goal_conditioned_action = bool(getattr(args, "goal_conditioned_action", False))
        self.freeze_pointworld_backbone = bool(getattr(args, "freeze_pointworld_backbone", False))
        self.action_head = None
        self.goal_encoder = None
        self.action_target = str(getattr(args, "action_target", "delta_ee"))
        self.action_scales = None
        self.action_q_scales = None
        if self.enable_action_head:
            action_horizon = int(getattr(args, "action_horizon", PRED_HORIZON))
            if action_horizon > self.T - 1:
                raise ValueError(
                    f"action_horizon ({action_horizon}) cannot exceed prediction horizon ({self.T - 1})"
                )
            if self.action_target == "delta_ee":
                self.action_scales = DeltaEEActionScales(
                    xyz=float(getattr(args, "action_xyz_scale", 0.05)),
                    rot=float(getattr(args, "action_rot_scale", 0.25)),
                )
            elif self.action_target == "delta_q":
                self.action_q_scales = DeltaQActionScales(
                    q=float(getattr(args, "action_q_scale", 0.25)),
                )
            else:
                raise ValueError(f"Unsupported action_target: {self.action_target}")
            ft_num_layers = int(getattr(args, "fusion_trunk_num_layers", 3))
            ft_num_heads = int(getattr(args, "fusion_trunk_num_heads", 8))
            if ft_num_layers < 1:
                raise ValueError(
                    f"--fusion_trunk_num_layers must be >= 1, got {ft_num_layers}"
                )
            if self.channels % ft_num_heads != 0:
                raise ValueError(
                    f"predictor_dim ({self.channels}) must be divisible by "
                    f"--fusion_trunk_num_heads ({ft_num_heads})"
                )
            self.fusion_trunk = FusionTrunk(
                channels=self.channels,
                num_layers=ft_num_layers,
                num_heads=ft_num_heads,
                dropout=float(getattr(args, "fusion_trunk_dropout", 0.1)),
            )

            self.action_head = FlowMatchingActionHead(
                condition_dim=self.channels,
                action_dim=int(getattr(args, "action_dim", 7)),
                action_horizon=action_horizon,
                hidden_dim=int(getattr(args, "action_head_hidden_dim", self.channels)),
                num_layers=int(getattr(args, "action_head_num_layers", 4)),
                num_heads=int(getattr(args, "action_head_num_heads", 8)),
                dropout=float(getattr(args, "action_head_dropout", 0.1)),
                num_inference_steps=int(getattr(args, "action_num_inference_steps", 4)),
                noise_beta_alpha=float(getattr(args, "action_noise_beta_alpha", 1.5)),
                noise_beta_beta=float(getattr(args, "action_noise_beta_beta", 1.0)),
                noise_s=float(getattr(args, "action_noise_s", 0.999)),
                num_timestep_buckets=int(getattr(args, "action_num_timestep_buckets", 1000)),
            )
            if self.goal_conditioned_action:
                self.goal_encoder = MLP(21, self.channels, self.channels)

        if self.freeze_pointworld_backbone:
            self._freeze_pointworld_backbone()

        # ---------------------------- normalization stats ---------------------------- #
        self._init_norm_stats()
        
        # Initialize consecutive NaN outputs counter
        self.consecutive_nan_outputs_count = 0

    def _pointworld_backbone_modules(self):
        # 注意：fusion_trunk / action_head / goal_encoder 属于 action 侧，
        # 不在 PointWorld backbone 范围内，不会被 freeze_pointworld_backbone 冻结。
        return [
            self.scene_feature_encoder,
            self.robot_proj,
            self.time_embed,
            self.robot_type_emb,
            self.dynamics_predictor,
        ]

    def _freeze_pointworld_backbone(self) -> None:
        for module in self._pointworld_backbone_modules():
            if isinstance(module, torch.nn.Parameter):
                module.requires_grad_(False)
            else:
                module.requires_grad_(False)
                module.eval()
        if getattr(self, "fusion_trunk", None) is not None:
            self.fusion_trunk.requires_grad_(True)
        if self.action_head is not None:
            self.action_head.requires_grad_(True)
        if self.goal_encoder is not None:
            self.goal_encoder.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_pointworld_backbone:
            for module in self._pointworld_backbone_modules():
                if isinstance(module, torch.nn.Parameter):
                    continue
                module.eval()
        return self
    
    def _init_norm_stats(self) -> None:
        stats = norm_stats_utils.load_norm_stats_from_json(
            self.args,
            self.device,
            self.T,
            var_floor=VAR_FLOOR,
        )
        self._domains = list(stats.domains)
        self._domain_to_index = dict(stats.domain_to_index)
        self.register_buffer("norm_stats_per_step_mean", stats.per_step_mean)  # (D,T,3)
        self.register_buffer("norm_stats_per_step_var", stats.per_step_var)    # (D,T,3)
        self.register_buffer("robot_norm_mean", stats.robot_mean)              # (D, Fr)
        self.register_buffer("robot_norm_var", stats.robot_var)                # (D, Fr)
        self.register_buffer("scene_norm_mean", stats.scene_mean)              # (D, Ds)
        self.register_buffer("scene_norm_var", stats.scene_var)                # (D, Ds)

    def normalize(self, og):
        return norm_stats_utils.normalize_output(
            og,
            self._current_domain_indices,
            self.norm_stats_per_step_mean,
            self.norm_stats_per_step_var,
        )

    def unnormalize(self, normalized):
        return norm_stats_utils.unnormalize_output(
            normalized,
            self._current_domain_indices,
            self.norm_stats_per_step_mean,
            self.norm_stats_per_step_var,
        )

    def normalize_robot_features(self, robot_features):
        return norm_stats_utils.normalize_robot_features(
            robot_features,
            self._current_domain_indices,
            self.robot_norm_mean,
            self.robot_norm_var,
        )
        
    def normalize_scene_features(self, scene_features):
        return norm_stats_utils.normalize_scene_features(
            scene_features,
            self._current_domain_indices,
            self.scene_norm_mean,
            self.scene_norm_var,
        )
    
    def encode_scene_features(self, data_dict):
        B = data_dict["scene_flows"].shape[0]
        if not hasattr(self, '_current_domain_indices'):
            batch_domains = data_dict['__domain__']
            assert isinstance(batch_domains, (list, tuple)), "data_dict['__domain__'] must be a list of domain strings"
            assert len(batch_domains) == B, f"Number of domains ({len(batch_domains)}) must match batch size ({B})"
            self._current_domain_indices = torch.tensor(
                [self._domain_to_index[dom] for dom in batch_domains],
                device=self.device, dtype=torch.long
            )

        return self.scene_feature_encoder(data_dict)

    def _build_action_condition_tokens(
        self,
        data_dict,
        scene_feat0,
        scene_exists0,
        robot_feat,
        robot_exists,
    ):
        current_robot_feat = robot_feat[:, 0]
        current_robot_exists = robot_exists[:, 0]
        tokens = torch.cat([scene_feat0, current_robot_feat], dim=1)
        mask = torch.cat([scene_exists0, current_robot_exists], dim=1)

        max_tokens = int(getattr(self.args, "action_condition_max_tokens", 1024))
        if max_tokens > 0 and tokens.shape[1] > max_tokens:
            indices = torch.linspace(
                0,
                tokens.shape[1] - 1,
                steps=max_tokens,
                device=tokens.device,
            ).long()
            tokens = tokens[:, indices]
            mask = mask[:, indices]

        if self.goal_conditioned_action:
            if "goal_gripper_pose" not in data_dict:
                raise KeyError("goal_conditioned_action requires data_dict['goal_gripper_pose']")
            if "right_gripper_pose" not in data_dict:
                raise KeyError("goal_conditioned_action requires data_dict['right_gripper_pose']")
            current_pose = data_dict["right_gripper_pose"][:, 0].to(device=tokens.device, dtype=tokens.dtype)
            goal_pose = data_dict["goal_gripper_pose"].to(device=tokens.device, dtype=tokens.dtype)
            if goal_pose.ndim == 3 and goal_pose.shape[1] == 1:
                goal_pose = goal_pose.squeeze(1)
            if goal_pose.ndim != 2 or goal_pose.shape[-1] != 7:
                raise ValueError(f"goal_gripper_pose must have shape (B, 7) or (B, 1, 7), got {tuple(goal_pose.shape)}")
            goal_delta = goal_pose - current_pose
            goal_input = torch.cat([current_pose, goal_pose, goal_delta], dim=-1)
            goal_token = self.goal_encoder(goal_input).unsqueeze(1)

            # ========================================================================
            # 🔬 DEBUG_GOAL_TOKEN=1 — P1 goal-condition 注入有效性排查
            #           （questions.md Phase 2-B 第 2 条 / 候选 4）
            # ------------------------------------------------------------------------
            # Purpose：
            #   Phase 1 GT oracle 实验已证明评估管线 100% 正确，根因在训练期。但 GT
            #   oracle 不依赖 goal 输入（直接看 joints GT），无法区分「权重学反了」vs
            #   「goal 根本没注入成功（goal_agnostic 行为）」。这里打印 4 个指标：
            #
            #     ┌─────────────────────────────────────┬─────────────────────────────────┐
            #     │ 指标                               │ 命中 goal-agnostic 的信号         │
            #     ├─────────────────────────────────────┼─────────────────────────────────┤
            #     │ ① goal_pose[:3] 跨样本均值         │ ≡ const / 全 0 → WDS 侧写入错    │
            #     │ ② goal_delta[:3] (=|goal-current|) │ ≈ 0 → goal == current，goal 无  │
            #     │                                    │ 信息量（episode 终点==起点？）    │
            #     │ ③ goal_token 每个样本平均范数      │ ≈ 0 → goal_encoder 输出恒零       │
            #     │                                    │ （可能 encoder.weight=NaN/全零初  │
            #     │                                    │  始化 / 梯度未流 / LR 过大）      │
            #     │ ④ goal_token 跨样本（batch内）std  │ ≈ 0 → 即使 goal_pose 有变化，编  │
            #     │   的均值（per-dim std → 平均）     │ 码器输出也一样！ → encoder 饱和   │
            #     │                                    │  或 goal_input 本身已经是常向量   │
            #     └─────────────────────────────────────┴─────────────────────────────────┘
            #
            # ④ ≈0 是强命中（概率最高的子根因）——只要 batch 内每个样本的 goal_token
            # 都一样，模型就完全看不到「不同样本有不同 goal」，必然学 goal-agnostic 行为。
            #
            # Activation（eval 或 train 都生效）：
            #   export DEBUG_GOAL_TOKEN=1  bash <train_or_eval>.sh
            #
            # Logging cadence：eval 每个 batch（104 batches 可接受）；train 每 100 step
            #   打一次，避免和 tqdm 进度条刷屏冲突。
            # ============================================================================
            import os as _os
            if _os.environ.get("DEBUG_GOAL_TOKEN", "").strip() in ("1", "true", "True", "yes"):
                _B = goal_pose.shape[0]
                _do_log = True
                # Train 侧减少 spam：每 100 step 打一次（默认 args 有 global_step）
                if getattr(self.args, "distributed", False):
                    try:
                        import torch.distributed as _dist
                        if _dist.is_initialized() and _dist.get_rank() != 0:
                            _do_log = False
                    except Exception:
                        pass
                if _do_log:
                    _step = getattr(self, "global_step", None)
                    _should = True
                    if _step is not None:
                        try:
                            _si = int(_step)
                            # train-only (non-eval): throttle to 100 step cadence
                            _should = (_si % 100 == 0)
                        except Exception:
                            _should = True
                    if _should:
                        _gp_xyz = goal_pose[:, :3].detach()
                        _gd_xyz = goal_delta[:, :3].detach()
                        _gtok = goal_token.detach().squeeze(1)   # (B, D_goal)
                        _gp_xyz_norm = float(_gp_xyz.norm(dim=-1).mean().cpu().item())
                        _gd_xyz_norm = float(_gd_xyz.norm(dim=-1).mean().cpu().item())
                        _gtok_norm = float(_gtok.norm(dim=-1).mean().cpu().item())
                        # per-dim std across samples -> mean over dims
                        if _B > 1 and _gtok.numel() > 0:
                            _gtok_std_per_dim = _gtok.std(dim=0, unbiased=False)  # (D_goal,)
                            _gtok_batch_std_mean = float(_gtok_std_per_dim.mean().cpu().item())
                        else:
                            _gtok_batch_std_mean = float("nan")
                        _step_tag = f"step={_step}" if _step is not None else "eval"
                        print(
                            f"[DEBUG goal_token {_step_tag}] B={_B:>3d}  "
                            f"|goal_pose_xyz|={_gp_xyz_norm:.5f}  "
                            f"|goal_delta_xyz|={_gd_xyz_norm:.5f}  "
                            f"|goal_token|(per-sample avg)={_gtok_norm:.5f}  "
                            f"goal_token_batch_std(per-dim avg)={_gtok_batch_std_mean:.6f}",
                            flush=True,
                        )
                        # 也写进 data_dict 让 trainer/eval 侧顺手带上（训练时 WandB 会上报）
                        for _dk, _dv in (
                            ("_debug/goal_pose_xyz_norm_mean", _gp_xyz_norm),
                            ("_debug/goal_delta_xyz_norm_mean", _gd_xyz_norm),
                            ("_debug/goal_token_norm_mean", _gtok_norm),
                            ("_debug/goal_token_batch_std_mean", _gtok_batch_std_mean),
                        ):
                            _tvv = _dv if isinstance(_dv, (int, float)) else float(_dv)
                            # Stash into data_dict with a known prefix; trainer/eval readers
                            # that iterate debug keys can pick them up without changes elsewhere.
                            if isinstance(data_dict, dict):
                                data_dict[_dk] = _tvv

            goal_mask = torch.ones((tokens.shape[0], 1), dtype=torch.bool, device=tokens.device)
            tokens = torch.cat([tokens, goal_token], dim=1)
            mask = torch.cat([mask, goal_mask], dim=1)
        return tokens, mask

    def _maybe_run_action_head(
        self,
        out,
        data_dict,
        scene_feat0,
        scene_exists0,
        robot_feat,
        robot_exists,
        training,
    ):
        if not self.enable_action_head:
            return

        condition_tokens, condition_mask = self._build_action_condition_tokens(
            data_dict,
            scene_feat0,
            scene_exists0,
            robot_feat,
            robot_exists,
        )

        # --- P1-A 必做：condition tokens 必须先过 action-only fusion trunk ---
        # 设计意图（§5.1 / §8.2）：
        #   1) scene_feat0 / robot_feat0 会被共享 encoder 上的 L_world 梯度塑形，
        #      分布偏向 world-friendly；fusion_trunk 负责把它们重排为 control-friendly。
        #   2) 承担 scene / robot(t0) / goal 三类 tokens 的显式融合，
        #      降低 action_head 同时做 flow-matching 与条件融合的负担。
        #   3) fusion_trunk 仅由 action loss 更新（和 goal_encoder / action_head 同组），
        #      不直接接收 L_world 的梯度，构成 action-side 适配+隔离层，训练更稳。
        # 因果性保障：此处 tokens 完全来自 _build_action_condition_tokens，
        #   仅包含 scene(t=0)、robot(t=0)、goal 三种 t=0 可得信息，绝无 future 条件。
        fused_tokens, fused_mask = self.fusion_trunk(condition_tokens, condition_mask)
        if training:
            out["fusion_trunk_input_norm"] = condition_tokens.detach().float().norm(dim=-1).mean()
            out["fusion_trunk_output_norm"] = fused_tokens.detach().float().norm(dim=-1).mean()

        out["action_target_type"] = self.action_target

        horizon = self.action_head.action_horizon
        if self.action_target == "delta_q":
            action_targets = build_delta_q_action_targets(data_dict, horizon=horizon)
        else:
            action_targets = build_delta_ee_action_targets(data_dict, horizon=horizon)

        if action_targets is not None:
            action_targets = action_targets.to(device=fused_tokens.device, dtype=fused_tokens.dtype)
            if self.action_target == "delta_q":
                normalized_targets = normalize_delta_q_actions(
                    action_targets,
                    self.action_q_scales,
                    clip=float(getattr(self.args, "action_clip_norm", 1.0)),
                )
                out["delta_q_action_targets"] = action_targets
            else:
                normalized_targets = normalize_delta_ee_actions(
                    action_targets,
                    self.action_scales,
                    clip=float(getattr(self.args, "action_clip_norm", 1.0)),
                )
                out["delta_ee_action_targets"] = action_targets
            out["normalized_action_targets"] = normalized_targets
            out["action_loss"] = self.action_head(fused_tokens, fused_mask, normalized_targets)

        goal_w = float(getattr(self.args, "goal_loss_weight", 0.0))
        progress_w = float(getattr(self.args, "progress_loss_weight", 0.0))
        # P1-A §10 + todo #9: goal/progress rollout is supported for BOTH delta_ee and
        # delta_q action targets.  Previously the gate was hard-coded to delta_ee only,
        # which silently dropped goal_progress losses on the recommended delta_q path.
        need_action_rollout_loss = (
            training
            and self.action_target in ("delta_ee", "delta_q")
            and (goal_w > 0.0 or progress_w > 0.0)
        )
        if need_action_rollout_loss:
            normalized_actions_for_loss = self.action_head.sample_with_grad(fused_tokens, fused_mask)
            out["normalized_actions_for_loss"] = normalized_actions_for_loss
            # Provide a soft model ref hook so _compute_goal_progress_losses can
            # surface a clearer error when rollout tensors are missing despite
            # weights being enabled (diagnostics-only, never used for compute).
            out["__model_ref"] = self
            if self.action_target == "delta_ee":
                out["delta_ee_actions_for_loss"] = denormalize_delta_ee_actions(
                    normalized_actions_for_loss,
                    self.action_scales,
                )
            else:  # delta_q branch
                out["delta_q_actions_for_loss"] = denormalize_delta_q_actions(
                    normalized_actions_for_loss,
                    self.action_q_scales,
                )

        if not training:
            normalized_actions = self.action_head.sample(fused_tokens, fused_mask)
            out["normalized_actions"] = normalized_actions
            if self.action_target == "delta_q":
                actions = denormalize_delta_q_actions(
                    normalized_actions.float(),
                    self.action_q_scales,
                )
                out["delta_q_actions"] = actions
            else:
                actions = denormalize_delta_ee_actions(
                    normalized_actions.float(),
                    self.action_scales,
                )
                out["delta_ee_actions"] = actions
            out["actions"] = actions

    # ------------------------------------------------------------------ #
    def forward(self, data_dict, training=True, encoded_scene_feat0=None, run_world_branch="auto"):
        """P1-A BaseModel forward (#11: action-only inference switch).

        New optional arg `run_world_branch`:
            True  → always run dynamics_predictor (identical to legacy behaviour; confidence valid)
            False → skip world branch entirely → pure action-only inference (~76% params spared)
            'auto' (default): run world iff training==True or compute_confidence requested.

        Action branch (if enable_action_head) is ALWAYS executed and always causal:
        it only consumes scene(t=0) / robot(t=0) / goal tokens, never world hidden.
        """
        for name, tensor in data_dict.items():
            if isinstance(tensor, torch.Tensor):
                assert torch.isfinite(tensor).all(), f"{name} has NaNs"
        # ------------------------- unpack data ---------------------------- #
        scene_coord0 = data_dict["scene_flows"][:, 0]  # (B,Ns,3)
        scene_feat0  = data_dict["scene_features"][:, 0]  # (B,Ns,Ds)
        scene_exists0 = data_dict["scene_exists"][:, 0]  # (B,Ns)
        robot_coord_seq = data_dict["robot_flows"]  # (B,T,Nr,3)
        robot_feat_seq  = data_dict["robot_features"]  # (B,T,Nr,Fr)
        robot_exists = data_dict["robot_exists"]  # (B,T,Nr)
        B, Ns, _ = scene_coord0.shape
        _, T, Nr, _ = robot_coord_seq.shape

        # ----- resolve 'auto' mode ----- (P1-A §3 §7 todo #11)
        compute_confidence = bool(getattr(self.args, "compute_confidence", True))
        if isinstance(run_world_branch, str):
            if run_world_branch == "auto":
                run_world_branch = training or compute_confidence
            else:
                raise ValueError(
                    f"run_world_branch accepts True / False / 'auto'; got string '{run_world_branch}'"
                )
        else:
            run_world_branch = bool(run_world_branch)
        out = {"_world_branch_ran": run_world_branch}

        # ---------------------------- set batch domain indices ---------------------------- #
        batch_domains = data_dict['__domain__']
        assert isinstance(batch_domains, (list, tuple)), "data_dict['__domain__'] must be a list of domain strings"
        assert len(batch_domains) == B, f"Number of domains ({len(batch_domains)}) must match batch size ({B})"
        for dom in batch_domains:
            assert dom in self._domain_to_index, f"Unknown domain '{dom}' in batch."
        self._current_domain_indices = torch.tensor(
            [self._domain_to_index[dom] for dom in batch_domains],
            device=self.device, dtype=torch.long
        )

        # ---------------------------- scene encoder ---------------------------- #
        if encoded_scene_feat0 is not None:
            scene_feat0 = encoded_scene_feat0
        else:
            scene_feat0 = self.encode_scene_features(data_dict)

        # ---------------------------- robot features ---------------------------- #
        robot_feat_seq = self.normalize_robot_features(robot_feat_seq)
        with torch.autocast('cuda', enabled=False):  # TODO: see if this resolves nan issue
            robot_raw = self.robot_proj(robot_feat_seq)  # (B, T, Nr, C)
            time_emb = self.time_embed(self.time_steps.view(1, T)).unsqueeze(2)  # (1, T, 1, C)
            time_emb = time_emb.expand(B, T, Nr, -1)  # (B, T, Nr, C)
            robot_feat = robot_raw + time_emb + self.robot_type_emb.view(1, 1, 1, -1)  # (B, T, Nr, C)

        # ---------------------------- world branch (optional, #11) ---------------------------- #
        # Diagnostics (#12): log padded_scene_feat scalar stats train-only by default.
        diag_world_stats = bool(training and getattr(self.args, "log_padded_scene_feat_stats", True))
        if run_world_branch:
            _world_out = self.dynamics_predictor(
                scene_coord0, scene_feat0, scene_exists0,
                robot_coord_seq, robot_feat, robot_exists,
                normalize_fn=self.normalize,
                unnormalize_fn=self.unnormalize,
                training=training,
                return_padded_scene_feat=False,
                return_padded_scene_feat_stats=diag_world_stats,
            )
            out.update(_world_out)
            pred_norm = out["pred"]
            pred = self.unnormalize(pred_norm)  # (B,T,Ns,3)
            out["scene_relative_norm"] = pred_norm
            out["scene_relative"] = pred
            out["scene_flows"] = scene_coord0.unsqueeze(1) + pred  # (B,T,Ns,3)
        else:
            # ---- action-only placeholder: fill world outputs with NaN so any downstream
            # code that checks dict keys / shapes will still work without hard-crashing.
            # internal_loss_fn already gates world loss by `train_scene_loss and training`;
            # it will naturally skip world computation when train_scene_loss=false (eval).
            u_dim = getattr(self.dynamics_predictor, "u_dim", 1)
            nan_dtype = scene_coord0.dtype
            nan_dev = scene_coord0.device
            nan_T = torch.full((B, T, Ns, 3), float("nan"), device=nan_dev, dtype=nan_dtype)
            nan_logvar = torch.full((B, T, Ns, u_dim), float("nan"), device=nan_dev, dtype=nan_dtype)
            out["pred"] = nan_T
            out["log_var"] = nan_logvar
            out["scene_relative_norm"] = nan_T
            out["scene_relative"] = nan_T
            out["scene_flows"] = nan_T
            out["_world_branch_skipped"] = True

        # ---------------------------- action branch (always causal) ---------------------------- #
        # Action branch is always executed with t=0-only condition tokens. It never reads
        # world hidden/tokens by construction (P1-A §4.1 §8.2).
        self._maybe_run_action_head(
            out,
            data_dict,
            scene_feat0,
            scene_exists0,
            robot_feat,
            robot_exists,
            training,
        )

        # Check outputs for NaN values with consecutive counting logic
        should_skip_batch, self.consecutive_nan_outputs_count = handle_nan_outputs(
            out,
            self.consecutive_nan_outputs_count,
            context=f"forward pass (batch size: {B})"
        )

        # In distributed training, synchronize the skip decision across all ranks
        if self.args.distributed:
            import torch.distributed as dist
            skip_tensor = torch.tensor([1 if should_skip_batch else 0],
                                     device=self.device, dtype=torch.int)
            dist.all_reduce(skip_tensor, op=dist.ReduceOp.MAX, group=self.cpu_pg)
            should_skip_batch = skip_tensor.item() > 0

        out['_has_nan_outputs'] = should_skip_batch

        # ---------------------------- confidence (#11 backward-compat) ---------------------------- #
        if run_world_branch:
            log_var_vis = out.get("log_var")
            if log_var_vis is None:
                raise RuntimeError("Model outputs missing log_var; cannot derive confidence.")
            log_var_vis = _prepare_log_var_for_confidence(log_var_vis, data_dict["__domain__"])
            var = torch.exp(log_var_vis)
            var_scalar = var.squeeze(-1) if (var.shape[-1] == 1) else var.mean(dim=-1)
            conf = 1.0 - (var_scalar - VAR_FLOOR) / max(1e-12, (VAR_CEILING - VAR_FLOOR))
            out["confidence"] = conf
        else:
            # Action-only inference: no world log_var → fill confidence ≡ 1 (shape (B,T,Ns)).
            # Deployers wanting real prediction variance must explicitly set run_world_branch=True.
            out["confidence"] = torch.ones((B, T, Ns), device=scene_coord0.device, dtype=scene_coord0.dtype)
            out["_world_branch_skipped_for_confidence"] = True

        return out

    # ------------------------------------------------------------------ #
    #  Loss function                                                     #
    # ------------------------------------------------------------------ #
    def _make_nan_dict(self, template_keys):
        return metrics_utils.make_nan_dict(template_keys)

    @torch.no_grad()
    def _collect_metrics(
        self,
        per_point_loss,            # (B,T,NS)
        weights,                      # (B,T,NS)
        moved_mask, static_mask,      # (B,T,NS)
        pred_exists_supervised,       # (B,T,NS)
        l2,                           # (B,T,NS)
        log_var,                      # Tensor (B,T,NS,[1|3])
        pred_norm=None                # Optional tensor (B,T,NS,3)
    ):
        return metrics_utils.collect_metrics(
            self.args,
            per_point_loss,
            weights,
            moved_mask,
            static_mask,
            pred_exists_supervised,
            l2,
            log_var,
            pred_norm,
            var_floor=VAR_FLOOR,
            var_ceiling=VAR_CEILING,
        )

    def _compute_single_output_loss(self, output_norm, gt_target_norm, weights, pred_exists_supervised,
                              log_var):
        return losses_utils.compute_single_output_loss(
            self.args,
            output_norm,
            gt_target_norm,
            weights,
            pred_exists_supervised,
            log_var,
            var_floor=VAR_FLOOR,
            var_ceiling=VAR_CEILING,
            uncertainty_logvar_weight=UNCERTAINTY_LOGVAR_WEIGHT,
        )
    
    @torch.no_grad()
    def _compute_single_output_metrics(self, output_flows, gt_flows, per_point_loss,
                                    weights, moved, static, pred_exists_supervised,
                                    log_var, pred_norm=None):
        return losses_utils.compute_single_output_metrics(
            self.args,
            output_flows,
            gt_flows,
            per_point_loss,
            weights,
            moved,
            static,
            pred_exists_supervised,
            log_var,
            pred_norm,
            var_floor=VAR_FLOOR,
            var_ceiling=VAR_CEILING,
        )
        
    def loss_fn(self, outputs, data_dict, training=True):
        return losses_utils.loss_fn(
            self,
            outputs,
            data_dict,
            training,
            var_floor=VAR_FLOOR,
            var_ceiling=VAR_CEILING,
            sim_domain_keywords=SIM_DOMAIN_KEYWORDS,
            sim_var_const=SIM_VAR_CONST,
            uncertainty_logvar_weight=UNCERTAINTY_LOGVAR_WEIGHT,
        )
    
    def _internal_loss_fn(self, outputs, data_dict, training=True):
        return losses_utils.internal_loss_fn(
            self,
            outputs,
            data_dict,
            training,
            var_floor=VAR_FLOOR,
            var_ceiling=VAR_CEILING,
            sim_domain_keywords=SIM_DOMAIN_KEYWORDS,
            sim_var_const=SIM_VAR_CONST,
            uncertainty_logvar_weight=UNCERTAINTY_LOGVAR_WEIGHT,
        )
    
    @torch.no_grad()
    def _collect_per_domain_metrics(self, 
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
                                    pred_norm):
        return metrics_utils.collect_per_domain_metrics(
            self.args,
            self.device,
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
            pred_norm,
            self._compute_single_output_metrics,
        )
