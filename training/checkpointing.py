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

import os
import torch
import torch.distributed as dist
from utils import _print
from pointworld.checkpoint_contract import (
    CHECKPOINT_SCHEMA_VERSION_KEY,
    attach_checkpoint_contract,
    describe_missing_keys,
    read_checkpoint_contract,
)


def _unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def save_checkpoint_now(trainer, adjusted_batch_count, log_dict=None):
    if trainer.args.distributed:
        dist.barrier()
    if trainer.rank == 0:
        _print("Saving checkpoint")
        save_checkpoint(trainer, log_dict or {}, adjusted_batch_count=adjusted_batch_count)
    if trainer.args.distributed:
        dist.barrier()


def save_checkpoint(trainer, log_dict=None, adjusted_batch_count=0):
    if trainer.rank != 0:
        return

    save_dict = {
        "model": _unwrap_model(trainer.model).state_dict(),
        "optimizer": trainer.optimizer.state_dict(),
        "args": trainer.args,
        "exp_name": trainer.exp_name,
        "wandb_id": trainer.wandb_id,
        "batch_count": trainer.batch_count,
        "epoch_count": trainer.epoch_count,
        "sample_count": trainer.sample_count,
        "adjusted_batch_count": int(adjusted_batch_count),
    }
    attach_checkpoint_contract(save_dict, args=trainer.args, context="training save checkpoint")

    # 始终写 model-last.pt（向后兼容 eval_wam.sh / train.sh 所有默认 CKPT 路径）
    final_local_path = os.path.join(trainer.save_dir, "model-last.pt")
    torch.save(save_dict, final_local_path)

    # 额外写 1 份 model-step-{N}.pt（永不覆盖，中间锚点），供事后选 best ckpt。
    # 为避免极端小 save_freq（比如 1）导致 ckpt 几千个占满磁盘，这里加一个 keep_every
    # 硬限制：save_freq >= 100 时才写锚点；save_freq < 100 时每 100 step 写一次。
    _keep_every = max(100, int(getattr(trainer.args, "save_freq", 500)))
    if int(adjusted_batch_count) % int(_keep_every) == 0:
        _step_anchor = os.path.join(
            trainer.save_dir,
            f"model-step-{int(adjusted_batch_count)}.pt",
        )
        torch.save(save_dict, _step_anchor)

    return trainer.save_dir


def load_checkpoint_from_path(trainer, model_path=None):
    if model_path is None:
        if trainer.rank == 0:
            _print("No checkpoint path provided, starting from scratch")
        return None
    assert os.path.exists(model_path), f"Checkpoint not found: {model_path}"
    if trainer.rank == 0:
        _print(f"Loading checkpoint from {model_path}")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    if "wandb_id" in checkpoint:
        checkpoint.pop("wandb_id")
    if "exp_name" in checkpoint:
        checkpoint.pop("exp_name")
    return checkpoint


def load_checkpoint(trainer, checkpoint):
    """P1-A-aware checkpoint loader (closes train-launch loop for legacy-v1 ckpt fine-tune).

    Mode selection (based on checkpoint contract schema):
        schema >= 2 AND has P1-A modules in the ckpt  →  resume mode, strict=True
        schema < 2  OR  missing contract entirely       →  legacy-v1 fine-tune mode,
                                                          strict=False with human-readable digest
    """
    model_state_dict = checkpoint["model"]
    unwrapped = _unwrap_model(trainer.model)
    expected_keys = set(unwrapped.state_dict().keys())
    ckpt_keys = set(model_state_dict.keys())

    # --- detect mode via schema + presence of P1-A module prefixes ---
    has_v2_contract = CHECKPOINT_SCHEMA_VERSION_KEY in checkpoint
    schema_version = checkpoint.get(CHECKPOINT_SCHEMA_VERSION_KEY, 1) if has_v2_contract else 1
    ckpt_has_p1a_prefix = any(
        k.startswith(("fusion_trunk.", "action_head.", "goal_encoder.")) for k in ckpt_keys
    )
    resume_mode = (schema_version >= 2) and ckpt_has_p1a_prefix

    if resume_mode:
        # P1-A resume: strict model-key match
        if ckpt_keys != expected_keys:
            missing = sorted(expected_keys - ckpt_keys)
            extra = sorted(ckpt_keys - expected_keys)
            missing_suffix = "..." if len(missing) > 10 else ""
            extra_suffix = "..." if len(extra) > 10 else ""
            raise RuntimeError(
                "Resume-mode checkpoint keys do not match the current model state_dict "
                f"(schema_version={schema_version}, p1a_modules_in_ckpt={ckpt_has_p1a_prefix}). "
                "If you are fine-tuning a legacy PointWorld v1 checkpoint, ensure the "
                "loaded file has schema_version < 2 and no P1-A module prefixes. "
                f"Missing keys: {missing[:10]}{missing_suffix}. "
                f"Extra keys: {extra[:10]}{extra_suffix}."
            )
        unwrapped.load_state_dict(model_state_dict, strict=True)
    else:
        # Legacy-v1 → P1-A fine-tune: strict=False + digest via describe_missing_keys
        # (todo #15 registers the new module names so this path is auditable)
        missing, unexpected = unwrapped.load_state_dict(model_state_dict, strict=False)
        digest = describe_missing_keys(
            missing, unexpected, context="v1-PointWorld → P1-A fine-tune"
        )
        if trainer.rank == 0:
            _print("\n" + "=" * 72)
            _print(digest["summary"])
            _print("=" * 72 + "\n")
        if digest["total_surprising_anomalies"] > 0:
            msg = (
                "Surprising state_dict anomalies loading legacy checkpoint as P1-A. "
                f"Surprising missing (n={len(digest['missing_other'])}): "
                f"{digest['missing_other'][:10]}"
                + ("..." if len(digest['missing_other']) > 10 else "")
                + f"; unexpected non-action (n={len(digest['unexpected_other'])}): "
                + f"{digest['unexpected_other'][:10]}"
                + ("..." if len(digest['unexpected_other']) > 10 else "")
            )
            if getattr(trainer.args, "allow_legacy_ckpt_surprises", False):
                if trainer.rank == 0:
                    _print(f"⚠ {msg} (allowed by --allow_legacy_ckpt_surprises=true)\n")
            else:
                raise RuntimeError(
                    msg + " Set --allow_legacy_ckpt_surprises=true to override only after "
                          "verifying the missing/unexpected keys are genuinely harmless."
                )
        # best-effort contract validation (legacy v1 may lack embedded contract; fallback via CLI args)
        try:
            read_checkpoint_contract(checkpoint, context="legacy-load", allow_legacy_args_fallback=True)
        except Exception as exc:
            if trainer.rank == 0:
                _print(f"Note: legacy ckpt contract missing/unreadable ({exc}); proceeding with CLI args.\n")

    # --- optimizer state restore (mode-aware) ---
    if not trainer.inference_only:
        if "optimizer" not in checkpoint:
            if getattr(trainer.args, "allow_optimizer_reset", False):
                _print("Checkpoint missing optimizer state; resetting as requested.")
            elif resume_mode:
                raise RuntimeError(
                    "Resume checkpoint missing optimizer state. "
                    "Rerun with --allow_optimizer_reset=true to skip optimizer restore."
                )
            else:
                # Legacy-v1 fine-tune: native world ckpts never include optimizer state;
                # starting with a freshly-built grouped AdamW is exactly the expected behaviour.
                if trainer.rank == 0:
                    _print(
                        "Legacy v1 checkpoint has no optimizer state; P1-A fine-tune will "
                        "start with a freshly-initialized grouped AdamW (expected)."
                    )
        else:
            try:
                trainer.optimizer.load_state_dict(checkpoint["optimizer"])
            except ValueError as exc:
                if getattr(trainer.args, "allow_optimizer_reset", False):
                    _print(
                        "Optimizer state incompatible with current grouped optimizer; "
                        "resetting as requested."
                    )
                elif resume_mode:
                    raise RuntimeError(
                        "Resume optimizer state incompatible with current grouped optimizer. "
                        "Rerun with --allow_optimizer_reset=true."
                    ) from exc
                else:
                    if trainer.rank == 0:
                        _print(
                            "Legacy-v1 optimizer state is shape-incompatible with P1-A grouped "
                            "AdamW; resetting optimizer automatically."
                        )
    assert "batch_count" in checkpoint, "Checkpoint missing batch_count."
    assert "epoch_count" in checkpoint, "Checkpoint missing epoch_count."
    assert "sample_count" in checkpoint, "Checkpoint missing sample_count."

    # Counter restoration is mode-aware:
    #   * resume_mode (schema>=2 AND already contains P1-A modules): continue the same run
    #   * legacy-v1 fine-tune: treat this as a brand-new training run and keep counters at
    #     Trainer.__init__ defaults (0). Trainer.__init__ then recomputes epoch_count from
    #     sample_count / train_total_samples AFTER this loader returns.
    if resume_mode:
        trainer.batch_count = checkpoint["batch_count"]
        trainer.epoch_count = checkpoint["epoch_count"]
        trainer.sample_count = checkpoint["sample_count"]
        if trainer.rank == 0:
            _print(
                "[RESUME] restored counters from checkpoint: "
                f"batch={trainer.batch_count} epoch={trainer.epoch_count:.3f} sample={trainer.sample_count}"
            )
    else:
        # Fine-tune mode: the loaded ckpt's sample/batch/epoch correspond to the
        # original upstream task, NOT the current fine-tune dataset/task. Leaving
        # them in would trivially break while(epoch_count < num_epochs) on small
        # fine-tune shards. So leave counters at Trainer.__init__ defaults and
        # print a one-line confirm for operator visibility.
        if trainer.rank == 0:
            _print(
                "[FINETUNE] legacy-v1 checkpoint loaded; training counters "
                "(batch/epoch/sample) start from 0 for this new run (expected)."
            )
