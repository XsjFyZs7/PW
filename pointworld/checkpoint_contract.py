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

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# Schema v1 = original PointWorld (no action head / fusion trunk).
# Schema v2 = P1-A (action head + fusion trunk + grouped LR + world regularization).
CHECKPOINT_SCHEMA_VERSION = 2
CHECKPOINT_SCHEMA_VERSION_KEY = "checkpoint_schema_version"
MODEL_CONTRACT_KEY = "model_contract"
DATA_CONTRACT_KEY = "data_contract"

# Registered torch-module prefixes introduced by P1-A.  Used by
# `describe_missing_keys` to classify missing-keys on legacy-ckpt load.
P1A_NEW_MODULE_PREFIXES_V2 = (
    "fusion_trunk.",
    "action_head.",
    "goal_encoder.",
)

# Private key used to propagate the validated contract's originating schema
# version across validate -> apply without changing public function signatures.
_VALIDATED_CONTRACT_SCHEMA_VERSION_KEY = "_validated_contract_schema_version"

MODEL_CONTRACT_KEYS = (
    # --- v1 original scene/robot encoder contract ---
    "ptv3_size",
    "ptv3_patch_size",
    "predictor_dim",
    "max_scene_points",
    "max_robot_points",
    "grid_size",
    "depth_threshold",
    "norm_stats_path",
    "train_min_num_cameras",
    "train_max_num_cameras",
    "eval_min_num_cameras",
    "eval_max_num_cameras",
    # --- v2 P1-A action-head contract (todo #15 register new modules) ---
    "enable_action_head",
    "goal_conditioned_action",
    "action_target",
    "action_dim",
    "action_horizon",
    "fusion_trunk_num_layers",
    "fusion_trunk_num_heads",
    "fusion_trunk_dropout",
    "lr_action_ratio",
    "lr_encoder_ratio",
    "lr_world_ratio",
    "world_loss_weight",
)

# Published schema-v1 checkpoints were prepared before these camera-count
# fields were added to the saved model contract. They used these parser defaults.
LEGACY_MODEL_CONTRACT_DEFAULTS_V1_CAMERAS = {
    "train_min_num_cameras": 1,
    "train_max_num_cameras": 3,
    "eval_min_num_cameras": 2,
    "eval_max_num_cameras": 2,
}

# P1-A v2: the fields below were introduced in v2 schema together with the
# action/fusion-trunk modules.  When loading a v1 PointWorld checkpoint for
# P1-A fine-tuning with strict=False we fill these values from CLI args (not
# from this table); but for contract validation without explicit CLI overrides
# we use the following conservative neutral defaults so contract validation
# passes instead of failing with "missing key".
LEGACY_MODEL_CONTRACT_DEFAULTS_V2_ACTION = {
    "enable_action_head": False,
    "goal_conditioned_action": False,
    "action_target": "delta_q",
    "action_dim": 7,
    "action_horizon": 20,
    "fusion_trunk_num_layers": 3,
    "fusion_trunk_num_heads": 8,
    "fusion_trunk_dropout": 0.1,
    "lr_action_ratio": 10.0,
    "lr_encoder_ratio": 3.0,
    "lr_world_ratio": 1.0,
    "world_loss_weight": 0.1,
}

DATA_CONTRACT_KEYS = (
    "domains",
)

def _cast_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


_MODEL_CASTERS = {
    "ptv3_size": str,
    "ptv3_patch_size": int,
    "predictor_dim": int,
    "max_scene_points": int,
    "max_robot_points": int,
    "grid_size": float,
    "depth_threshold": float,
    "norm_stats_path": str,
    "train_min_num_cameras": _cast_optional_int,
    "train_max_num_cameras": _cast_optional_int,
    "eval_min_num_cameras": int,
    "eval_max_num_cameras": int,
    # --- v2 P1-A action casters ---
    "enable_action_head": lambda v: (str(v).lower() == "true") if isinstance(v, str) else bool(v),
    "goal_conditioned_action": lambda v: (str(v).lower() == "true") if isinstance(v, str) else bool(v),
    "action_target": str,
    "action_dim": int,
    "action_horizon": int,
    "fusion_trunk_num_layers": int,
    "fusion_trunk_num_heads": int,
    "fusion_trunk_dropout": float,
    "lr_action_ratio": float,
    "lr_encoder_ratio": float,
    "lr_world_ratio": float,
    "world_loss_weight": float,
}


def _is_action_side_contract_key(key: str) -> bool:
    """Return True if `key` belongs to P1-A-v2 action-only contract fields."""
    return (
        key.startswith("action_")
        or key.startswith("goal_conditioned")
        or key.startswith("fusion_trunk_")
        or key.startswith("lr_")
        or key in ("enable_action_head", "world_loss_weight")
    )

_MODEL_ARG_FALLBACKS = {
    "max_scene_points": ("max_scene_particles",),
    "max_robot_points": ("max_robot_particles",),
}

def _args_to_mapping(args: Any, context: str) -> Mapping[str, Any]:
    if args is None:
        raise RuntimeError(f"{context} is missing; cannot build checkpoint contract.")
    if isinstance(args, Mapping):
        return args
    if hasattr(args, "__dict__"):
        return vars(args)
    raise RuntimeError(
        f"{context} has unsupported type {type(args).__name__}; expected Namespace-like metadata."
    )


def _normalize_domains(value: Any, context: str) -> list[str]:
    if isinstance(value, str):
        items = [v.strip() for v in value.split(",") if v.strip()]
    elif isinstance(value, (list, tuple)):
        items = [str(v).strip() for v in value if str(v).strip()]
    else:
        raise RuntimeError(
            f"{context} must be a string/list/tuple, got {type(value).__name__}."
        )
    if not items:
        raise RuntimeError(f"{context} cannot be empty.")
    return items


def _extract_model_value(args_map: Mapping[str, Any], key: str, context: str) -> Any:
    if key in args_map:
        return args_map[key]
    for fallback_key in _MODEL_ARG_FALLBACKS.get(key, ()):
        if fallback_key in args_map:
            return args_map[fallback_key]
    raise RuntimeError(f"{context} missing required model-contract field '{key}'.")


def _validate_model_contract(
    model_contract: Mapping[str, Any],
    context: str,
    schema_version: int = CHECKPOINT_SCHEMA_VERSION,
) -> dict[str, Any]:
    # Allow a previously-validated contract to carry its own schema version, so
    # apply_model_contract_to_args can validate consistently without a signature change.
    if isinstance(model_contract, Mapping):
        propagated_version = model_contract.get(_VALIDATED_CONTRACT_SCHEMA_VERSION_KEY)
        if propagated_version is not None:
            try:
                schema_version = int(propagated_version)
            except Exception:
                pass
    normalized_contract = dict(model_contract)
    missing = [k for k in MODEL_CONTRACT_KEYS if k not in normalized_contract]
    if missing:
        # Step 1: legacy-v1 camera-count defaults (original behaviour).
        still_missing = []
        for key in missing:
            if key in LEGACY_MODEL_CONTRACT_DEFAULTS_V1_CAMERAS:
                normalized_contract[key] = LEGACY_MODEL_CONTRACT_DEFAULTS_V1_CAMERAS[key]
            else:
                still_missing.append(key)
        # Step 2: legacy v1 → v2 P1-A action fields defaults.
        # For pure encoder/world fields we still require presence; for
        # action-side fields we tolerate missing (they only appeared in v2).
        unsupported_missing = []
        for key in still_missing:
            if key in LEGACY_MODEL_CONTRACT_DEFAULTS_V2_ACTION:
                normalized_contract[key] = LEGACY_MODEL_CONTRACT_DEFAULTS_V2_ACTION[key]
            elif _is_action_side_contract_key(key):
                # Unknown action-side field → hard fail (contract integrity).
                unsupported_missing.append(key)
            else:
                # Core encoder/world field required for valid forward pass.
                unsupported_missing.append(key)
        if unsupported_missing:
            raise RuntimeError(
                f"{context} model_contract missing non-action keys: {unsupported_missing}. "
                f"(Full missing list was: {missing})"
            )
    validated: dict[str, Any] = {}
    for key in MODEL_CONTRACT_KEYS:
        # For schema==1 contracts we deliberately drop P1-A v2 action-side keys
        # from the validated contract.  Those keys did not exist when the ckpt
        # was saved, so they must not force legacy defaults onto CLI args later.
        if int(schema_version) == 1 and _is_action_side_contract_key(key):
            continue
        try:
            validated[key] = _MODEL_CASTERS[key](normalized_contract[key])
        except Exception as exc:
            raise RuntimeError(
                f"{context} model_contract field '{key}' has invalid value {normalized_contract[key]!r}."
            ) from exc
    validated[_VALIDATED_CONTRACT_SCHEMA_VERSION_KEY] = int(schema_version)
    return validated


def _validate_data_contract(data_contract: Mapping[str, Any], context: str) -> dict[str, Any]:
    missing = [k for k in DATA_CONTRACT_KEYS if k not in data_contract]
    if missing:
        raise RuntimeError(f"{context} data_contract missing keys: {missing}.")
    validated = {
        "domains": _normalize_domains(
            data_contract["domains"], f"{context} data_contract['domains']"
        )
    }
    return validated


def build_model_contract_from_args(args: Any, *, context: str = "checkpoint args") -> dict[str, Any]:
    args_map = _args_to_mapping(args, context)
    out: dict[str, Any] = {}
    for key in MODEL_CONTRACT_KEYS:
        raw_value = _extract_model_value(args_map, key, context)
        try:
            out[key] = _MODEL_CASTERS[key](raw_value)
        except Exception as exc:
            raise RuntimeError(
                f"{context} field '{key}' has invalid value {raw_value!r} for model contract."
            ) from exc
    return out


def build_data_contract_from_args(args: Any, *, context: str = "checkpoint args") -> dict[str, Any]:
    args_map = _args_to_mapping(args, context)
    if "domains" not in args_map:
        raise RuntimeError(f"{context} missing required field 'domains' for data contract.")
    return {"domains": _normalize_domains(args_map["domains"], f"{context} 'domains'")}


def attach_checkpoint_contract(
    checkpoint: dict[str, Any],
    *,
    args: Any = None,
    context: str = "checkpoint",
) -> bool:
    if args is None:
        args = checkpoint.get("args")
    model_contract = build_model_contract_from_args(args, context=f"{context} args")
    data_contract = build_data_contract_from_args(args, context=f"{context} args")
    changed = (
        checkpoint.get(CHECKPOINT_SCHEMA_VERSION_KEY) != CHECKPOINT_SCHEMA_VERSION
        or checkpoint.get(MODEL_CONTRACT_KEY) != model_contract
        or checkpoint.get(DATA_CONTRACT_KEY) != data_contract
    )
    checkpoint[CHECKPOINT_SCHEMA_VERSION_KEY] = CHECKPOINT_SCHEMA_VERSION
    checkpoint[MODEL_CONTRACT_KEY] = model_contract
    checkpoint[DATA_CONTRACT_KEY] = data_contract
    return changed


def read_checkpoint_contract(
    checkpoint: Mapping[str, Any],
    *,
    context: str,
    allow_legacy_args_fallback: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    has_contract = MODEL_CONTRACT_KEY in checkpoint and DATA_CONTRACT_KEY in checkpoint
    if has_contract:
        schema_version = checkpoint.get(CHECKPOINT_SCHEMA_VERSION_KEY)
        # Treat missing schema_version on an otherwise-contracted checkpoint as v1.
        if schema_version is None:
            schema_version = 1
        try:
            schema_version_int = int(schema_version)
        except Exception as exc:
            raise RuntimeError(
                f"{context} has non-integer schema version {schema_version!r}."
            ) from exc
        # Only published versions 1 and 2 are supported.
        if schema_version_int not in (1, CHECKPOINT_SCHEMA_VERSION):
            raise RuntimeError(
                f"{context} has unsupported schema version {schema_version!r}; "
                f"expected 1 or {CHECKPOINT_SCHEMA_VERSION}."
            )
        model_contract_raw = checkpoint[MODEL_CONTRACT_KEY]
        data_contract_raw = checkpoint[DATA_CONTRACT_KEY]
        if not isinstance(model_contract_raw, Mapping):
            raise RuntimeError(f"{context} model_contract must be a mapping.")
        if not isinstance(data_contract_raw, Mapping):
            raise RuntimeError(f"{context} data_contract must be a mapping.")
        model_contract = _validate_model_contract(
            model_contract_raw, context, schema_version=schema_version_int
        )
        data_contract = _validate_data_contract(data_contract_raw, context)
        return model_contract, data_contract

    if allow_legacy_args_fallback:
        args = checkpoint.get("args")
        model_contract = build_model_contract_from_args(args, context=f"{context} args")
        data_contract = build_data_contract_from_args(args, context=f"{context} args")
        return model_contract, data_contract

    raise RuntimeError(
        f"{context} is missing canonical checkpoint contract metadata "
        f"('{CHECKPOINT_SCHEMA_VERSION_KEY}', '{MODEL_CONTRACT_KEY}', '{DATA_CONTRACT_KEY}')."
    )


def apply_model_contract_to_args(
    args: Any,
    model_contract: Mapping[str, Any],
    *,
    context: str,
    explicit_cli_dests: set[str] | None = None,
) -> list[str]:
    # Preserve the schema version attached by read_checkpoint_contract so
    # v1 contracts stay validated under v1 rules during apply (no action-side defaults).
    contract_schema_version = model_contract.get(
        _VALIDATED_CONTRACT_SCHEMA_VERSION_KEY, CHECKPOINT_SCHEMA_VERSION
    )
    try:
        contract_schema_version_int = int(contract_schema_version)
    except Exception:
        contract_schema_version_int = CHECKPOINT_SCHEMA_VERSION
    validated_contract = _validate_model_contract(
        model_contract, context, schema_version=contract_schema_version_int
    )
    if explicit_cli_dests is None:
        explicit_cli_dests = set(getattr(args, "_explicit_cli_dests", set()))
    changed: list[str] = []
    for key, target_value in validated_contract.items():
        current_value = getattr(args, key, None)
        if key in explicit_cli_dests and current_value != target_value:
            raise RuntimeError(
                f"{context} requires {key}={target_value!r}, but explicit CLI set {key}={current_value!r}. "
                f"Remove the explicit --{key} override (or set it to {target_value!r})."
            )
        if current_value != target_value:
            setattr(args, key, target_value)
            changed.append(key)
    return changed


def describe_missing_keys(
    missing_keys: list[str],
    unexpected_keys: list[str],
    *,
    context: str,
    action_side_prefixes: tuple[str, ...] = P1A_NEW_MODULE_PREFIXES_V2,
) -> dict[str, Any]:
    """Human-readable breakdown of strict=False state_dict load anomalies (todo #15).

    Classifies missing_keys into (a) P1-A new modules expected when fine-tuning a
    v1 PointWorld ckpt; (b) everything else (surprising, deserves attention).
    Classifies unexpected_keys into (a) legacy modules removed between versions;
    (b) everything else.

    Returns a dict with lists + summary strings suitable for printing on rank 0
    and/or attaching to the loaded checkpoint metadata for reproducibility.
    """
    missing = sorted(missing_keys or [])
    unexpected = sorted(unexpected_keys or [])

    def _split(keys, predicate):
        yes, no = [], []
        for k in keys:
            (yes if predicate(k) else no).append(k)
        return yes, no

    missing_p1a_new, missing_other = _split(
        missing, lambda k: any(k.startswith(p) for p in action_side_prefixes)
    )
    unexpected_old_action, unexpected_other = _split(
        unexpected, lambda k: any(k.startswith(p) for p in action_side_prefixes)
    )

    total_expected = len(missing_p1a_new)
    total_surprising = len(missing_other) + len(unexpected_other)

    summary_lines = [f"[{context}] state_dict load summary:"]
    summary_lines.append(
        f"  missing_keys={len(missing)} (expected-P1A-new={total_expected}, "
        f"surprising={len(missing_other)})"
    )
    if missing_p1a_new:
        prefix_counts: dict[str, int] = {}
        for k in missing_p1a_new:
            for p in action_side_prefixes:
                if k.startswith(p):
                    prefix_counts[p] = prefix_counts.get(p, 0) + 1
                    break
        summary_lines.append(f"    expected-P1A-new by prefix: {prefix_counts}")
    if missing_other:
        summary_lines.append(
            f"    surprising missing: {missing_other[:10]}"
            + ("..." if len(missing_other) > 10 else "")
        )
    summary_lines.append(
        f"  unexpected_keys={len(unexpected)} (old-action={len(unexpected_old_action)}, "
        f"other={len(unexpected_other)})"
    )
    if unexpected_other:
        summary_lines.append(
            f"    surprising unexpected: {unexpected_other[:10]}"
            + ("..." if len(unexpected_other) > 10 else "")
        )
    summary_lines.append(
        f"  verdict: {'OK (expected P1-A new modules only)' if total_surprising == 0 else 'ATTENTION'}."
    )

    return {
        "missing_keys_total": len(missing),
        "unexpected_keys_total": len(unexpected),
        "missing_p1a_new_modules": missing_p1a_new,
        "missing_other": missing_other,
        "unexpected_old_action": unexpected_old_action,
        "unexpected_other": unexpected_other,
        "total_surprising_anomalies": total_surprising,
        "summary": "\n".join(summary_lines),
    }


def train_domains_from_data_contract(
    data_contract: Mapping[str, Any], *, context: str
) -> list[str]:
    validated = _validate_data_contract(data_contract, context)
    return validated["domains"]
