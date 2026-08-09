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

import json
import os
import subprocess
import time
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from datetime import datetime
import wandb
from dataset_components.dataloader import build_dataloader
from tqdm.auto import tqdm
from utils import *
from torch.amp import GradScaler
from arguments import parse_args
from collections import defaultdict
from utils import _print, check_model_parameters_for_nan, check_tensor_for_nan, handle_nan_grad_norm
import random
import sys
import traceback
import numpy as np
import math
from pointworld.base import BaseModel
from pointworld.checkpoint_contract import apply_model_contract_to_args, read_checkpoint_contract
from training import checkpointing as checkpointing_utils

class Trainer:
    def __init__(self, args, inference_only=False, data_info_dict=None):
        self.args = args
        self.inference_only = inference_only
        self.device = None
        self.world_size = 1
        self.rank = 0
        self.setup_distributed()

        # ----------------------------------------------------------------------------------
        # Setup save dir + wandb (simplified: train-from-scratch semantics)
        # ----------------------------------------------------------------------------------
        self.exp_name, self.wandb_id = self.setup_wandb(exp_name=self.args.exp_name)
        self.save_dir = self.setup_save_dir(exp_name=self.exp_name)
        checkpoint = self.load_checkpoint_from_path(self.args.model_path)
        if checkpoint is not None:
            context = f"training checkpoint '{self.args.model_path}'"
            model_contract, _ = read_checkpoint_contract(checkpoint, context=context)
            changed = apply_model_contract_to_args(
                self.args,
                model_contract,
                context=context,
                explicit_cli_dests=set(getattr(self.args, "_explicit_cli_dests", set())),
            )
            if changed and self.rank == 0:
                _print("Applied canonical checkpoint model_contract for model initialization.")

        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            self.amp_dtype = torch.bfloat16
        elif torch.cuda.is_available():
            self.amp_dtype = torch.float16
        else:
            self.amp_dtype = torch.float32
        
        # Norm stats are restored from checkpoint on resume; no manifest handling needed.

        # ----------------------------------------------------------------------------------
        # Build dataloaders (with rank/world_size passed in) or infer dims from checkpoint
        # ----------------------------------------------------------------------------------
        if not self.inference_only:
            data_info_dict = self.setup_dataloader()
        else:
            # In inference-only mode, allow data_info_dict to be None and infer from checkpoint
            if data_info_dict is None:
                assert checkpoint is not None, (
                    "inference_only=True with no data_info_dict requires a valid checkpoint"
                )
                # Extract model state dict and infer projection input dims
                state = checkpoint.get('model')
                if state is None:
                    raise KeyError("Checkpoint missing model weights ('model')")
                scene_key = "scene_feature_encoder.scene_raw_feat_proj.weight"
                robot_key = "robot_proj.fc1.weight"
                if scene_key not in state:
                    raise KeyError(f"Checkpoint missing required key '{scene_key}'")
                if robot_key not in state:
                    raise KeyError(f"Checkpoint missing required key '{robot_key}'")
                scene_w = state[scene_key]
                robot_w = state[robot_key]
                data_info_dict = {
                    'scene_features_dim': int(scene_w.shape[1]),
                    'robot_features_dim': int(robot_w.shape[1]),
                }
        assert data_info_dict is not None, "data_info_dict must be present"

        # ----------------------------------------------------------------------------------
        # Build model and optimizer
        # ----------------------------------------------------------------------------------
        self.cpu_pg = None
        if self.args.distributed:
            self.cpu_pg = dist.new_group(backend="gloo")      # reuse everywhere
            self.eval_global_keys = None                           # populated once
        self.model = BaseModel(args, data_info_dict, rank=self.rank, cpu_pg=self.cpu_pg)
        self.model.to(self.device)
        # Wrap in DDP if using multiple processes
        if self.args.distributed:
            # For staged unfreeze (action warmup -> encoder unfreeze -> world unfreeze) and
            # optional world/goal/action branches, some parameters can legitimately skip grad
            # for an iteration. Use find_unused_parameters=True to keep DDP reducer correct.
            # Users can still force False via env when they confirm a fully-static forward.
            fup_env = os.environ.get("FIND_UNUSED_PARAMETERS", "1")
            find_unused_parameters = str(fup_env).lower() not in ("0", "false", "no", "off")
            self.model = DDP(
                self.model,
                device_ids=[self.device],
                output_device=self.device,
                find_unused_parameters=find_unused_parameters,
            )
        if self.rank == 0:
            wandb.watch(self.model, log='all')
        # Create optimizer only if training mode
        if not self.inference_only:
            self._create_optimizer()
        else:
            self.optimizer = None
        
        # ----------------------------------------------------------------------------------
        # Load checkpoint if specified
        # ----------------------------------------------------------------------------------
        # initialize counters
        self.epoch_count = 0
        self.batch_count = 0
        self.curr_run_batch_count = 0
        self.sample_count = 0
        # load model state dict and update counters
        if checkpoint is not None:
            self.load_checkpoint(checkpoint)
        # Recompute epoch_count from samples seen if training
        if not self.inference_only:
            self.epoch_count = self.sample_count / float(self.train_total_samples)

        # ----------------------------------------------------------------------------------
        # Misc setup
        # ----------------------------------------------------------------------------------
        if self.rank == 0:
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            frozen_params = total_params - trainable_params
            log_dict = {
                "model/total_params": total_params,
                "model/trainable_params": trainable_params,
                "model/frozen_params": frozen_params,
            }
            for k, v in data_info_dict.items():
                log_dict[f'model/{k}'] = v
            for k, v in log_dict.items():
                _print(f'{k:<30}: {v}')
            _print(f'{"Experiment Name":<30}: {self.exp_name}')
            _print(f'{"Wandb ID":<30}: {self.wandb_id}')
            wandb.log(log_dict)
        
        # Initialize consecutive NaN grad norm counter
        self.consecutive_nan_grad_count = 0

    def setup_save_dir(self, exp_name=None):
        self.log_dir = self.args.log_dir
        if self.log_dir.startswith("s3://"):
            raise ValueError(f"S3 log_dir is not supported in release refactor: {self.log_dir}")
        self.save_dir = os.path.join(self.log_dir, exp_name)
        os.makedirs(self.save_dir, exist_ok=True)
        if self.rank == 0:
            _print(f'Experiment ID: {exp_name}')
            _print(f'Saving to: {self.save_dir}')
        return self.save_dir
    
    def setup_distributed(self):
        """Initialize Torch Distributed if requested and set device.

        Backwards-compatible guard: when launched via `torchrun`, the env vars
        WORLD_SIZE / LOCAL_RANK / RANK are injected automatically.  If we detect
        a multi-process launch but the user forgot --distributed=true, we still
        initialize DDP and bind each rank to the correct CUDA device instead of
        silently stacking all ranks on cuda:0.
        """
        env_world_size = int(os.environ.get("WORLD_SIZE", "1"))
        has_torchrun_env = (
            env_world_size > 1 or "LOCAL_RANK" in os.environ or "RANK" in os.environ
        )
        effectively_distributed = bool(self.args.distributed) or has_torchrun_env
        if effectively_distributed and not torch.distributed.is_initialized():
            dist.init_process_group(backend="nccl", init_method="env://")
        if dist.is_available() and dist.is_initialized():
            # Promote args.distributed so the rest of trainer.py stays consistent
            self.args.distributed = True
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
            local_rank = int(os.environ.get("LOCAL_RANK", str(self.rank)))
            self.device = torch.device(f"cuda:{local_rank}")
            torch.cuda.set_device(local_rank)
        else:
            self.device = torch.device(self.args.device)
            self.rank = 0
            self.world_size = 1
        if self.args.deterministic_train:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        if getattr(self.args, "deterministic_algorithms", False):
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        # set seed
        np.random.seed(self.args.seed + self.rank)
        torch.manual_seed(self.args.seed + self.rank)
        random.seed(self.args.seed + self.rank)
        torch.cuda.manual_seed(self.args.seed + self.rank)
        _print(f'Rank {self.rank + 1}/{self.world_size} using device {self.device}')

    def setup_wandb(self, exp_name=None):
        # Initialize wandb only on rank 0
        if self.rank == 0:
            # Only rank=0 does wandb.init
            disable_wandb = os.environ.get('WANDB_MODE') == 'disabled'
            self.wandb_run = wandb.init(
                project="point-world",
                name=exp_name,
                mode="online" if not disable_wandb else "disabled",
                config=self.args.og_args
            )
            self.exp_name, self.wandb_id = self.wandb_run.name, self.wandb_run.id
        else:
            self.exp_name = None
            self.wandb_id = None

        # Broadcast exp_name from rank 0 to all other ranks
        if self.args.distributed:
            exp_name_list = [self.exp_name]
            dist.broadcast_object_list(exp_name_list, src=0)
            self.exp_name = exp_name_list[0]
            wandb_id_list = [self.wandb_id]
            dist.broadcast_object_list(wandb_id_list, src=0)
            self.wandb_id = wandb_id_list[0]
        
        return self.exp_name, self.wandb_id
    
    def setup_dataloader(self):
        # Create train / test datasets with DDP slicing
        if self.rank == 0:
            _print('Setting up dataloaders...')
        
        start = time.time()
        train_override_splits = getattr(self.args, "train_splits", None)
        if self.rank == 0 and train_override_splits is not None:
            _print(f"Overriding training splits with: {train_override_splits}")
        self.train_dataloader, train_info = build_dataloader(
            args=self.args,
            mode='train',
            rank=self.rank,
            world_size=self.world_size,
            override_splits=train_override_splits,
        )
        if self.rank == 0: _print(f'Train dataset setup took {time.time() - start:.2f}s')
        
        start = time.time()
        self.test_dataloader, _ = build_dataloader(args=self.args, mode='test', rank=self.rank, world_size=self.world_size, force_resampled_eval=True)
        if self.test_dataloader is None:
            if self.args.eval_freq > 0:
                raise RuntimeError("Test dataloader missing but eval_freq > 0; cannot run evaluation.")
            self.test_iter = None
            if self.rank == 0:
                _print("Test dataset missing; test-time eval disabled.")
        else:
            self.test_iter = iter(self.test_dataloader)
            if self.rank == 0: _print(f'Test dataset setup took {time.time() - start:.2f}s')
        
        data_info_dict = {}
        # Sample a batch to inspect dimension info
        sample_iter = self.test_iter if self.test_iter is not None else iter(self.train_dataloader)
        batch = next(sample_iter)
        robot_features = batch['robot_features']  # (B, T, NR, DR)
        scene_features = batch['scene_features']  # (B, T, NS, DS)
        data_info_dict = {
            'robot_features_dim': robot_features.shape[-1],
            'scene_features_dim': scene_features.shape[-1],
            'data_keys': list(batch.keys())
        }

        # Store total samples for epoch estimation
        self.train_total_samples = train_info['total_samples']

        # persistent iterator for *train inference* evaluation
        self.train_iter = iter(self.train_dataloader)
        return data_info_dict

    def _save_checkpoint_now(self, adjusted_batch_count, log_dict=None):
        return checkpointing_utils.save_checkpoint_now(self, adjusted_batch_count, log_dict)

    def save_checkpoint(self, log_dict=None):
        return checkpointing_utils.save_checkpoint(self, log_dict)

    def load_checkpoint_from_path(self, model_path=None):
        return checkpointing_utils.load_checkpoint_from_path(self, model_path)

    def load_checkpoint(self, checkpoint):     
        return checkpointing_utils.load_checkpoint(self, checkpoint)

    @torch.no_grad()
    def eval_step(self, dataloader, data_iter, prefix, log_dict=None):
        """
        • dataloader : the DataLoader you want to sample from  
        • data_iter  : a *persistent* iterator you keep around  
        • prefix     : string put in front of every logged key  
        """
        self.model.eval()
        if log_dict is None:
            log_dict = {}

        device = self.device
        metrics = defaultdict(lambda: torch.tensor(0.0, device=device))
        counts  = defaultdict(lambda: torch.tensor(0,   device=device))
        last_batch = None
        last_outputs = None
        with tqdm(range(self.args.num_eval_batches),
                  desc=f'eval-{prefix}',
                  leave=False,
                  disable=self.rank != 0) as tbar:
            for _ in tbar:
                try:
                    batch = next(data_iter)
                except StopIteration:
                    # Exhausted: recreate iterator and continue without interrupting training
                    data_iter = iter(dataloader)
                    batch = next(data_iter)

                batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                         for k, v in batch.items()}

                # Use real per-batch size instead of a global args.batch_size so this
                # accumulator stays correct for train-set eval vs. test-set eval even when
                # --eval_batch_size differs from --batch_size.
                cur_batch_size = 0
                for _v in batch.values():
                    if torch.is_tensor(_v) and _v.ndim >= 1:
                        cur_batch_size = int(_v.shape[0])
                        break

                with torch.autocast('cuda', dtype=self.amp_dtype):
                    outputs = self.model(batch, training=False)
                    _, loss_dict = (
                        self.model.module.loss_fn(outputs, batch, training=False)
                        if self.args.distributed else
                        self.model.loss_fn(outputs, batch, training=False)
                    )
                last_batch = batch
                last_outputs = outputs

                for k, v in loss_dict.items():
                    if isinstance(v, torch.Tensor):
                        if v.numel() == 1 and not torch.isnan(v):
                            metrics[k] += v * cur_batch_size
                            counts[k]  += cur_batch_size
                    elif isinstance(v, (int, float)) and not math.isnan(v):
                        metrics[k] += v * cur_batch_size
                        counts[k]  += cur_batch_size

        # all‑reduce
        if self.args.distributed:
            if self.eval_global_keys is None:
                tmp = [None] * self.world_size
                dist.all_gather_object(tmp, list(metrics.keys()), group=self.cpu_pg)
                self.eval_global_keys = sorted(set().union(*tmp))

            for k in self.eval_global_keys:        # pad missing keys locally
                metrics.setdefault(k, torch.tensor(0.0, device=self.device))
                counts .setdefault(k, torch.tensor(0,   device=self.device))
                dist.all_reduce(metrics[k], group=self.cpu_pg)
                dist.all_reduce(counts[k], group=self.cpu_pg)

        # Write into log_dict with prefix
        for k in metrics.keys():
            if counts[k] > 0:
                log_dict[f'{prefix}/{k}'] = (metrics[k] / counts[k]).item()

        return log_dict, data_iter

    def should_do(self, action_freq, last_batch, curr_batch):
        """Helper function for cadence checks."""
        return action_freq > 0 and (curr_batch - last_batch >= action_freq)

    def train(self):
        if self.rank == 0:
            _print("\n" + "=" * 80)
            _print("[TRAIN] ENTER train()")
            _print(
                f"  num_epochs={self.args.num_epochs} "
                f"epoch_count_start={self.epoch_count}"
            )
            max_steps = int(getattr(self.args, "max_train_steps", -1))
            _print(f"  max_train_steps={max_steps}")
            _print("=" * 80 + "\n")
            sys.stdout.flush()

        # Only call GradScaler if AMP
        scaler = GradScaler('cuda')

        # ---- P1-A staged unfreeze: also force transition call at step 0 so stage 0
        # flags are available for the very first log line.
        self._apply_unfreeze_schedule(0)

        last_save_batch = 0 if self.args.save_freq > 0 else -1
        # Initialize cadence tracking with negative values to ensure first iteration triggers
        last_eval_batch = -self.args.eval_freq if self.args.eval_freq > 0 else -1
        loss_dict = {'total_loss': 0.0}
        max_train_steps = int(getattr(self.args, "max_train_steps", -1))
        stopped_by_max_steps = False

        # Safety: when user explicitly sets --max_train_steps, honour that cap even if
        # epoch_count >= num_epochs (this happens when a legacy-v1 checkpoint has a huge
        # upstream sample_count and the fine-tune dataset is tiny). In that case we use a
        # synthetic "epoch iteration limiter" whose sole job is to keep the train loop
        # alive until --max_train_steps is reached.
        user_explicit_max_steps = max_train_steps > 0
        synthetic_max_epochs_if_capped = None
        if user_explicit_max_steps and self.epoch_count >= self.args.num_epochs:
            # Enough epochs so we can definitely reach the step cap in a small dataset.
            # Each iteration of the outer loop will behave like one "epoch window".
            synthetic_max_epochs_if_capped = 10 ** 8
            if self.rank == 0:
                _print(
                    "\n[TRAIN] WARNING: epoch_count >= num_epochs but --max_train_steps>0 "
                    "was explicitly set. Running a capped synthetic training phase until "
                    f"--max_train_steps={max_train_steps} is reached (epoch ceiling set to "
                    f"{synthetic_max_epochs_if_capped}).\n"
                )
                sys.stdout.flush()

        effective_epoch_ceiling = (
            synthetic_max_epochs_if_capped
            if synthetic_max_epochs_if_capped is not None
            else self.args.num_epochs
        )
        while self.epoch_count < effective_epoch_ceiling:
            if max_train_steps > 0 and stopped_by_max_steps:
                break

            # Create progress bar for this epoch (rank 0 only)
            if self.rank == 0:
                tepoch = tqdm(total=len(self.train_dataloader),
                              desc=f'Initializing...',  # Will be updated in the loop
                              leave=False)

            # Iterate through one epoch using the shared train_iter
            for train_batch_idx in range(len(self.train_dataloader)):
                # Respect --max_train_steps early stopping *before* consuming a batch.
                if max_train_steps > 0:
                    adjusted_batch_count = self.curr_run_batch_count // self.world_size
                    if adjusted_batch_count >= max_train_steps:
                        stopped_by_max_steps = True
                        if self.rank == 0:
                            _print(
                                f"\n[TRAIN] max_train_steps reached before batch "
                                f"({adjusted_batch_count} >= {max_train_steps}). "
                                "Forcing final checkpoint save, then stopping train loop gracefully.\n"
                            )
                            sys.stdout.flush()
                        # 强制 save：不管 save_freq 到没到，max step 出口必须落盘 ckpt
                        self._save_checkpoint_now(adjusted_batch_count, log_dict={})
                        break

                try:
                    train_batch = next(self.train_iter)
                except StopIteration:
                    self.train_iter = iter(self.train_dataloader)
                    break
                log_dict = dict()

                # Calculate adjusted batch count for frequency checks (equivalent to elapsed time)
                # Divide by world_size since each process contributes to the global batch count
                # This makes frequency checks work the same in both distributed and non-distributed settings
                adjusted_batch_count = self.curr_run_batch_count // self.world_size
                curr_steps = adjusted_batch_count  # one train step per adjusted batch

                # ---------- P1-A: staged unfreeze (before any forward/backward) ----------
                # Updates param.requires_grad flags according to
                #   action_warmup_steps / unfreeze_encoder_after_steps / unfreeze_world_after_steps.
                # Cheap: almost always a no-op after the three transition thresholds have passed.
                self._apply_unfreeze_schedule(curr_steps)
                self._log_active_param_group_flags(log_dict)

                # eval when batch count since last eval >= eval_freq
                if self.should_do(self.args.eval_freq, last_eval_batch, adjusted_batch_count):
                    if self.args.distributed:
                        dist.barrier()
                    # eval on train set
                    log_dict, self.train_iter = self.eval_step(
                        self.train_dataloader,
                        self.train_iter,
                        prefix='train_eval',
                        log_dict=log_dict
                    )
                    # eval on test set (if available)
                    if self.test_dataloader is not None:
                        log_dict, self.test_iter = self.eval_step(
                            self.test_dataloader,   self.test_iter,
                            prefix='test',
                            log_dict=log_dict
                        )
                    if self.args.distributed:
                        dist.barrier()
                    torch.cuda.empty_cache()
                    last_eval_batch = adjusted_batch_count

                # save checkpoint when batch count since last save >= save_freq
                if self.should_do(self.args.save_freq, last_save_batch, adjusted_batch_count):
                    self._save_checkpoint_now(adjusted_batch_count, log_dict=log_dict)
                    last_save_batch = adjusted_batch_count

                # Update progress bar with current time and stats (rank 0 only)
                if self.rank == 0:
                    global_batch_count = self.batch_count
                    global_sample_count = self.sample_count
                    current_time = datetime.now().strftime("%H:%M:%S")
                    tepoch.set_description(
                        f'[{current_time} {self.exp_name}], Epoch={self.epoch_count+1:.3f}/{self.args.num_epochs}, '
                        f'B={global_batch_count}, S={global_sample_count}, '
                        f'Loss={loss_dict["total_loss"]:.3e}'
                    )
                    tepoch.update(1)  # Update progress bar by 1

                self.model.train()
                train_batch = {k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in train_batch.items()}

                self.optimizer.zero_grad(set_to_none=True)

                try:
                    with torch.autocast(device_type='cuda', dtype=self.amp_dtype):
                        outputs = self.model(train_batch, training=True)

                        # Check if outputs contain NaN and should be skipped
                        if outputs.get('_has_nan_outputs', False):
                            # Skip this batch and continue to next iteration
                            continue

                        total_loss, loss_dict = (
                            self.model.module.loss_fn(outputs, train_batch, training=True)
                            if self.args.distributed else self.model.loss_fn(outputs, train_batch, training=True)
                        )

                    # Check for NaN in total loss before scaling
                    check_tensor_for_nan(total_loss, "total_loss", f"training step (epoch {self.epoch_count:.3f}, batch {train_batch_idx})")

                    scaler.scale(total_loss).backward()
                    scaler.unscale_(self.optimizer)

                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), max_norm=self.args.grad_clip_max_norm
                    )

                    # Check gradient norm for NaN and skip batch if needed
                    should_skip_batch, self.consecutive_nan_grad_count = handle_nan_grad_norm(
                        grad_norm, self.consecutive_nan_grad_count, context=f"training step (epoch {self.epoch_count:.3f}, batch {train_batch_idx})"
                    )

                    if should_skip_batch:
                        # Even when skipping, we must call scaler.step() and scaler.update()
                        # to reset the scaler state after unscale_() was called
                        scaler.step(self.optimizer)  # This will be a no-op due to NaN gradients
                        scaler.update()
                        continue  # Skip this batch and move to next iteration

                    # Check model parameters for NaN after gradient computation
                    check_model_parameters_for_nan(self.model, f"after backward pass (epoch {self.epoch_count:.3f}, batch {train_batch_idx})")

                    log_dict['grad_norm'] = float(grad_norm)
                    # P1-A grouped LR logging: per-group lr lines + legacy aggregate key
                    self._log_group_lrs(log_dict)
                    if self.optimizer.param_groups:
                        # Backwards-compatible 'lr' aggregate = action-group lr, which is
                        # the most frequently-watched indicator of training progress.
                        log_dict['lr'] = float(self.optimizer.param_groups[self.PG_ACTION]['lr'])

                    scaler.step(self.optimizer)
                    scaler.update()

                    # Final check for NaN in model parameters after optimizer step
                    check_model_parameters_for_nan(self.model, f"after optimizer step (epoch {self.epoch_count:.3f}, batch {train_batch_idx})")

                    # Exit early if we already hit the step cap *after* completing this step.
                    if max_train_steps > 0:
                        adjusted_batch_count = self.curr_run_batch_count // self.world_size
                        if adjusted_batch_count >= max_train_steps:
                            stopped_by_max_steps = True
                            if self.rank == 0:
                                _print(
                                    f"\n[TRAIN] max_train_steps reached after optimizer "
                                    f"step ({adjusted_batch_count} >= {max_train_steps}). "
                                    "Forcing final checkpoint save, then stopping train loop gracefully.\n"
                                )
                                sys.stdout.flush()
                            # 强制 save：max step 出口 + 刚做完 backward/step，这是最应该 save 的锚点
                            self._save_checkpoint_now(adjusted_batch_count, log_dict=log_dict)
                            break
                
                except NaNDetectionError as nan_error:
                    # Handle NaN detection error
                    if self.rank == 0:
                        _print("\n" + "="*100)
                        _print("🚨 NaN DETECTED 🚨")
                        _print("="*100)
                        _print(f"Error: {nan_error}")
                        _print(f"Context: {nan_error.context}")
                        _print("="*100)

                        # Save current checkpoint as well
                        _print("Saving emergency checkpoint...")
                        save_dir = self.save_checkpoint(log_dict)
                        _print(f"Emergency checkpoint saved to {save_dir}")
                        
                        _print("="*100)
                        _print("Training stopped due to NaN detection.")
                        _print("Debug files saved to ./debug/ directory.")
                        _print("="*100)
                    
                    # Ensure all ranks are synchronized before exiting
                    if self.args.distributed:
                        dist.barrier()
                    
                    # Re-raise the error to stop training
                    raise nan_error

                # For aggregated metrics, you can all_reduce if desired, then average on rank=0.
                for k, v in loss_dict.items():
                    # convert NaN to 0 so reduce works; keep a flag if you still want NaN in logs
                    is_nan = isinstance(v, float) and math.isnan(v)
                    val_tensor = torch.tensor([0.0 if is_nan else float(v)],
                                            device=self.device, dtype=torch.float)

                    if self.args.distributed:
                        dist.all_reduce(val_tensor,
                                        op=dist.ReduceOp.SUM,
                                        group=self.cpu_pg)

                    avg_val = val_tensor.item() / self.world_size
                    log_dict[f"train/{k}"] = float('nan') if is_nan else avg_val

                # ---------- P1-A / todo #13: grouped LR + loss logging ----------
                # (1) Per-param-group LR, diagnostic for staged unfreeze & grouped schedule.
                #     Fall back to NaN when optimizer/param_groups not yet constructed (edge cases).
                _opt = getattr(self, "optimizer", None)
                _pgs = getattr(_opt, "param_groups", None)
                _pg_count = len(_pgs) if _pgs is not None else 0
                for _pg_idx, _pg_name in ((self.PG_ACTION, "lr_action"),
                                          (self.PG_ENCODER, "lr_encoder"),
                                          (self.PG_WORLD, "lr_world")):
                    if _pg_idx < _pg_count:
                        log_dict[f"train/{_pg_name}"] = float(_pgs[_pg_idx]["lr"])
                    else:
                        log_dict[f"train/{_pg_name}"] = float('nan')
                # Legacy aggregate "lr" fallback → action lr (most salient indicator of progress).
                if _pg_count > self.PG_ACTION and "train/lr" not in log_dict:
                    log_dict["train/lr"] = float(_pgs[self.PG_ACTION]["lr"])

                # (2) Explicit raw vs. weighted loss lines for every P1-A loss term.
                #     losses.py (todo #5) guarantees the *_raw / *_weighted key variants.
                _loss_aliases = [
                    # (log_suffix, raw_key_candidates, weighted_key_candidates)
                    ("action",   ("action_loss_raw",   "action_loss"),   ("action_loss_weighted",   "action_loss")),
                    ("goal",     ("goal_loss_raw",     "goal_loss"),     ("goal_loss_weighted",     "goal_loss")),
                    ("progress", ("progress_loss_raw", "progress_loss"), ("progress_loss_weighted", "progress_loss")),
                    ("world",    ("world_loss_raw",    "scene_loss_raw",    "scene_loss"),
                                 ("world_loss_weighted", "scene_loss_weighted", "scene_loss")),
                ]
                for _suffix, _raw_keys, _weighted_keys in _loss_aliases:
                    _raw_val = float('nan')
                    for _rk in _raw_keys:
                        if f"train/{_rk}" in log_dict and not math.isnan(log_dict[f"train/{_rk}"]):
                            _raw_val = log_dict[f"train/{_rk}"]
                            break
                    _w_val = float('nan')
                    for _wk in _weighted_keys:
                        if f"train/{_wk}" in log_dict and not math.isnan(log_dict[f"train/{_wk}"]):
                            _w_val = log_dict[f"train/{_wk}"]
                            break
                    log_dict[f"train/loss_{_suffix}_raw"] = _raw_val
                    log_dict[f"train/loss_{_suffix}_weighted"] = _w_val
                # Increment counters
                # batch_count is the global count across all processes and runs
                # curr_run_batch_count is reset each time training starts
                # Both are multiplied by world_size to account for distributed training
                self.batch_count += 1 * self.world_size
                self.curr_run_batch_count += 1 * self.world_size
                self.sample_count += self.args.batch_size * self.world_size
                # Update epoch estimate continuously based on samples processed
                self.epoch_count = self.sample_count / float(self.train_total_samples)

                log_dict['batch_count'] = self.batch_count
                log_dict['epoch_count'] = self.epoch_count
                log_dict['curr_run_batch_count'] = self.curr_run_batch_count
                log_dict['sample_count'] = self.sample_count
                curr_steps = self.curr_run_batch_count // self.world_size

                # If we've reached target epochs mid-epoch, save final checkpoint and exit cleanly
                if self.epoch_count >= self.args.num_epochs:
                    self._save_checkpoint_now(adjusted_batch_count, log_dict={})
                    if self.rank == 0:
                        tepoch.close()
                    return 0

                # Rank 0 logs to W&B
                if self.rank == 0:
                    wandb.log(log_dict)
                log_dict.clear()

                if self.args.max_train_steps > 0 and curr_steps >= self.args.max_train_steps:
                    if self.rank == 0:
                        tepoch.close()
                    return 0
            
            # Close progress bar for this epoch (rank 0 only)
            if self.rank == 0:
                tepoch.close()

            if max_train_steps > 0 and stopped_by_max_steps:
                # ---- P1-A 兜底：在 while 跳出前强制 save 一次（和上面 2 处 break 前的 save 冗余，
                #      避免 DDP rank 同步时某卡 save 被 dist.barrier 提前跳掉） ----
                adjusted_batch_count = self.curr_run_batch_count // self.world_size
                if self.rank == 0:
                    _print(
                        f"\n[TRAIN] max_train_steps outer-exit → redundant final save "
                        f"(adjusted_batch_count={adjusted_batch_count})."
                    )
                    sys.stdout.flush()
                self._save_checkpoint_now(adjusted_batch_count, log_dict={})
                break
        
        if self.rank == 0:
            _print("\n" + "=" * 80)
            _print("[TRAIN] EXIT train()")
            _print(
                f"  epoch_count_end={self.epoch_count} "
                f"batch_count={self.batch_count} "
                f"sample_count={self.sample_count}"
            )
            if stopped_by_max_steps:
                _print("  exit_reason=max_train_steps")
            else:
                _print(f"  exit_reason=num_epochs ({self.args.num_epochs})")
            _print("=" * 80 + "\n")
            sys.stdout.flush()

        return 0

    @torch.no_grad()
    def full_eval(self, max_num_batches=1000):
        """
        Evaluate entire train/test sets, aggregated across all data.
        Metrics are computed across all GPUs and aggregated.
        """
        # barrier to ensure all processes have finished training
        if self.args.distributed:
            dist.barrier()
        
        # Switch to eval mode
        self.model.eval()

        # Helper to accumulate metrics across multiple batches and GPUs
        def accumulate_metrics(dataloader, prefix):
            metrics = defaultdict(lambda: torch.tensor(0.0, device=self.device))
            counts = defaultdict(lambda: torch.tensor(0, device=self.device))
            
            # Only show progress bar on rank 0
            iterator = dataloader
            if self.rank == 0:
                iterator = tqdm(dataloader, desc=f'Eval {prefix}', total=max_num_batches, leave=False)
            
            for i, batch in enumerate(iterator):
                if i >= max_num_batches:
                    break
                batch = {k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

                # Use real per-batch size instead of args.batch_size. full_eval runs this
                # helper over both self.train_dataloader and self.test_dataloader which
                # may have different batch sizes once --eval_batch_size is enabled.
                cur_batch_size = 0
                for _v in batch.values():
                    if torch.is_tensor(_v) and _v.ndim >= 1:
                        cur_batch_size = int(_v.shape[0])
                        break

                # Forward pass
                with torch.autocast(device_type='cuda', dtype=self.amp_dtype):
                    outputs = self.model(batch, training=False)
                    total_loss, loss_dict = self.model.module.loss_fn(outputs, batch, training=False) if self.args.distributed else self.model.loss_fn(outputs, batch, training=False)
                
                # Accumulate batch metrics
                for k, v in loss_dict.items():
                    if isinstance(v, torch.Tensor):
                        if (v.numel() == 1 or v.dim() == 0) and not torch.isnan(v):
                            metrics[k] += v * cur_batch_size
                            counts[k] += cur_batch_size
                    elif isinstance(v, (int, float)) and not math.isnan(v):
                        metrics[k] += v * cur_batch_size
                        counts[k] += cur_batch_size

            # Aggregate metrics across GPUs if distributed
            if self.args.distributed:
                all_keys = [None] * self.world_size
                dist.all_gather_object(all_keys, list(metrics.keys()), group=self.cpu_pg)
                union_keys = set().union(*all_keys)
                for k in sorted(union_keys):
                    metrics.setdefault(k, torch.tensor(0.0, device=self.device))
                    counts.setdefault(k, torch.tensor(0,   device=self.device))
                    dist.all_reduce(metrics[k],
                                    op=dist.ReduceOp.SUM,
                                    group=self.cpu_pg)
                    dist.all_reduce(counts[k],
                                    op=dist.ReduceOp.SUM,
                                    group=self.cpu_pg)

            # Compute means
            aggregated_metrics = {}
            for k in metrics.keys():
                if counts[k] > 0:
                    aggregated_metrics[f"{prefix}/{k}"] = (metrics[k] / counts[k]).item()
                else:
                    aggregated_metrics[f"{prefix}/{k}"] = 0.0
            return aggregated_metrics

        # 1) Evaluate on train and test set
        train_metrics = accumulate_metrics(self.train_dataloader, prefix='full_eval/train')
        test_metrics = {}
        if self.test_dataloader is not None:
            test_metrics = accumulate_metrics(self.test_dataloader, prefix='full_eval/test')

        # Combine all metrics and log to W&B (only on rank 0)
        all_metrics = {**train_metrics, **test_metrics}
        if self.rank == 0:
            wandb.log(all_metrics)

        return all_metrics

    # ------------------------------------------------------------------
    # P1-A: grouped optimizer + staged unfreeze
    # ------------------------------------------------------------------

    # Param-group index constants used throughout Trainer.  We keep them
    # explicit (instead of string keys) so that param_groups indexing is
    # unambiguous and cheap in the hot train-loop path.
    PG_ACTION = 0
    PG_ENCODER = 1
    PG_WORLD = 2
    PG_NAMES = ("action", "encoder", "world")

    def _collect_params_by_predicate(self, module, predicate_fn, memo=None):
        """Walk module tree exactly once and collect params where predicate(p, name) holds.

        Returns (params, seen_ids_set).  Caller is responsible for ensuring different
        predicate groups produce disjoint sets (the caller guarantees this for the
        action/encoder/world split below).
        """
        if memo is None:
            memo = set()
        out = []
        for name, param in module.named_parameters(recurse=True):
            pid = id(param)
            if pid in memo:
                continue
            memo.add(pid)
            if predicate_fn(param, name):
                out.append(param)
        return out, memo

    def _build_param_groups(self):
        """Split the BaseModel parameters into three disjoint groups + ratios + LR.

        Group semantics (P1-A §11):
            action  : fusion_trunk + action_head + goal_encoder
                        → highest LR, always active from step 0
            encoder : scene_feature_encoder.feat_proj (ONLY trainable proj layer inside SFE,
                        DINOv3 backbone stays frozen as per SFE._freeze_encoder)
                      + robot_proj + time_embed + robot_type_emb
                        → medium LR, unfrozen after action warmup
            world   : dynamics_predictor (≈76% params in the original ckpt)
                        → lowest LR, unfrozen last

        All three groups are always present in optimizer.param_groups, even when some
        params are frozen at a given stage.  Freeze/defreeze is implemented via
        param.requires_grad toggling, so AdamW per-group momentum buffers are
        preserved across unfreeze boundaries (much more stable than re-creating the
        optimizer).
        """
        model = self.model.module if self.args.distributed else self.model

        def _in_action_group(param, name):
            return (
                name.startswith("fusion_trunk.")
                or name.startswith("action_head.")
                or name.startswith("goal_encoder.")
            )

        def _in_encoder_group(param, name):
            # P1-A encoder 组：共享表征相关的模块。
            # 注意：这里 name 前缀写得相对宽（包含整个 scene_feature_encoder），原因是：
            # - 训练期这些参数里大部分（例如 DINOv3 backbone、SceneEncoder2D）本来就是 frozen；
            # - 但未来若解冻、或新增一个可训练的子模块（例如新增 LayerNorm），
            #   宽前缀可以保证它们一定落到 encoder 组（中等 lr）里，而不会被错分或
            #   再次触发 orphan 报警。
            return (
                name.startswith("scene_feature_encoder.")
                or name.startswith("robot_proj.")
                or name.startswith("time_embed.")
                or name == "robot_type_emb"
            )

        def _in_world_group(param, name):
            return name.startswith("dynamics_predictor.")

        action_params = []
        encoder_params = []
        world_params = []
        seen_ids: set[int] = set()
        for name, param in model.named_parameters(recurse=True):
            pid = id(param)
            if pid in seen_ids:
                continue
            seen_ids.add(pid)

            # Mutual-exclusion order (most specific first):
            #   action > encoder > world.
            # This avoids any predicate-order / memo bugs that can happen when
            # walking the module tree multiple times.
            in_action = (
                name.startswith("fusion_trunk.")
                or name.startswith("action_head.")
                or name.startswith("goal_encoder.")
            )
            in_encoder = (
                not in_action
                and (
                    name.startswith("scene_feature_encoder.")
                    or name.startswith("robot_proj.")
                    or name.startswith("time_embed.")
                    or name == "robot_type_emb"
                )
            )
            in_world = (
                (not in_action) and (not in_encoder) and
                name.startswith("dynamics_predictor.")
            )

            if in_action:
                action_params.append(param)
            elif in_encoder:
                encoder_params.append(param)
            elif in_world:
                world_params.append(param)
            else:
                # Not in any group.  We do NOT raise here immediately:
                # frozen weights (DINOv3 backbone etc.) are intentionally kept
                # out of the optimizer; the orphan check below only runs on
                # *trainable* params to enforce P1-A §11 grouping contract.
                pass

        # Safety net: any TRAINABLE parameter not covered by the three groups
        # above is a real contract violation and must fail loud.
        #
        # IMPORTANT: we intentionally ignore frozen parameters here.  The P1-A
        # contract in §11 only governs how *trainable* parameters are split for
        # grouped LR / staged unfreeze.  Parameters such as DINOv3 backbone
        # weights (kept frozen via SceneEncoder2D._freeze_encoder or via
        # freeze_pointworld_backbone=true) do not need to appear inside any
        # optimizer param group -- listing them would only waste optimizer state
        # memory.  Relying on `requires_grad` here keeps this check stable both
        # before and after staged unfreezing in the hot train loop.
        accounted = set()
        for grp in (action_params, encoder_params, world_params):
            for p in grp:
                accounted.add(id(p))
        orphans = []
        for name, p in model.named_parameters():
            if id(p) in accounted:
                continue
            if not p.requires_grad:
                # Permitted: these are frozen backbone / legacy weights kept out
                # of the optimizer intentionally.
                continue
            orphans.append(name)
        if orphans:
            raise RuntimeError(
                "P1-A param-group partitioning found TRAINABLE parameters not covered by "
                "action/encoder/world predicate groups.  This usually means a new module "
                "was added to BaseModel without updating _build_param_groups.\n"
                f"  Orphan names (first 10 shown): {orphans[:10]}\n"
                f"  Total trainable orphans: {len(orphans)}"
            )

        base_lr = float(self.args.base_lr)
        if getattr(self.args, "enable_action_head", False):
            lr_action = base_lr * float(getattr(self.args, "lr_action_ratio", 10.0))
            lr_encoder = base_lr * float(getattr(self.args, "lr_encoder_ratio", 3.0))
            lr_world = base_lr * float(getattr(self.args, "lr_world_ratio", 1.0))
        else:
            # No action head → legacy single-group behaviour with base_lr everywhere
            lr_action = lr_encoder = lr_world = base_lr

        def _make_group(params, lr, name):
            if not params:
                # Still need a valid group for later bookkeeping; add a placeholder
                # zero-tensor param so that optimizer construction never fails, but
                # make sure rank-0 logs a warning so the user knows it's empty.
                placeholder = torch.zeros(1, device=next(model.parameters()).device)
                placeholder.requires_grad = False
                return {"params": [placeholder], "lr": lr, "pg_name": name, "_pg_empty": True}
            return {"params": params, "lr": lr, "pg_name": name, "_pg_empty": False}

        groups = [
            _make_group(action_params,  lr_action,  "action"),
            _make_group(encoder_params, lr_encoder, "encoder"),
            _make_group(world_params,   lr_world,   "world"),
        ]

        # ---- P1-A staged-unfreeze initial state ----
        # action 组从 step 0 起就是可训练 (warm start)；encoder/world 初始关闭。
        # 注意：_make_group 已经保证了 placeholder 是 requires_grad=False，所以不会
        # 因空组引入额外的可训练参数。
        for p in action_params:
            p.requires_grad_(True)
        for p in encoder_params:
            p.requires_grad_(False)
        for p in world_params:
            p.requires_grad_(False)

        if self.rank == 0:
            total_count = sum(p.numel() for g in groups for p in g["params"] if not g.get("_pg_empty", False))
            counts = [sum(p.numel() for p in g["params"]) if not g.get("_pg_empty", False) else 0 for g in groups]
            ratios = [f"{c/total_count*100:.2f}%" if total_count > 0 else "0%" for c in counts]
            _print("\n" + "="*64)
            _print("P1-A grouped optimizer (AdamW with 3 param groups)")
            _print("="*64)
            names_lrs = [
                ("action",  lr_action,  counts[0], ratios[0], getattr(self.args, "lr_action_ratio", None)),
                ("encoder", lr_encoder, counts[1], ratios[1], getattr(self.args, "lr_encoder_ratio", None)),
                ("world",   lr_world,   counts[2], ratios[2], getattr(self.args, "lr_world_ratio", None)),
            ]
            for n, lr, cnt, r, ratio in names_lrs:
                ratio_str = f" (×{ratio})" if ratio is not None else ""
                _print(f"  {n:<8s}: lr={lr:.3e}{ratio_str}  params={cnt:>12,}  {r}")
            _print(f"  total  : {total_count:,}")
            if any(g.get("_pg_empty", False) for g in groups):
                empty_names = [g["pg_name"] for g in groups if g.get("_pg_empty", False)]
                _print(f"  ⚠ empty param groups: {empty_names}")
            _print("="*64 + "\n")

        return groups, (action_params, encoder_params, world_params)

    def _create_optimizer(self):
        """P1-A grouped AdamW: 3 param groups with disjoint LR ratios.

        See _build_param_groups for group semantics and LR scheduling.
        """
        param_groups, _raw_lists = self._build_param_groups()
        self._pg_raw_lists = _raw_lists  # (action_params, encoder_params, world_params)
        self.optimizer = torch.optim.AdamW(
            [g for g in param_groups],
            # NOTE: the per-group 'lr' keys above override base_lr here for each group;
            # we still pass base_lr so that lr_schedulers (if added later) see a sane default.
            lr=self.args.base_lr,
            weight_decay=self.args.weight_decay,
        )
        if self.rank == 0:
            total_count = sum(
                p.numel()
                for g in self.optimizer.param_groups
                for p in g["params"]
                if not g.get("_pg_empty", False)
            )
            _print("Optimizer created.")
            _print(f"  Total params covered by param_groups: {total_count:,}\n")

    def _apply_unfreeze_schedule(self, curr_steps: int):
        """Call once per train step BEFORE forward/backward.

        Transitions:
            steps <  action_warmup_steps                   : only action group trainable
            steps >= action_warmup_steps and < unfreeze_encoder_after_steps
                                                          : action + encoder trainable
            steps >= unfreeze_encoder_after_steps
                and  < unfreeze_world_after_steps           : action + encoder (world still frozen)
            steps >= unfreeze_world_after_steps            : all three groups trainable

        Returns True iff ANY transition happened this call (useful for logging +
        optional dist.barrier sync in debug builds).
        """
        if not getattr(self.args, "enable_action_head", False):
            return False

        warmup = int(getattr(self.args, "action_warmup_steps", 0))
        enc_th = int(getattr(self.args, "unfreeze_encoder_after_steps", warmup))
        wrd_th = int(getattr(self.args, "unfreeze_world_after_steps", enc_th))

        if not hasattr(self, "_unfreeze_stage"):
            self._unfreeze_stage = -1

        # Determine current target stage
        if curr_steps < warmup:
            target_stage = 0  # action only
        elif curr_steps < enc_th:
            target_stage = 1  # action + encoder
        else:
            target_stage = 2  # action + encoder (world transition at wrd_th handled separately)
        # world transition is a separate flag (can coincide with encoder transition)
        world_open = curr_steps >= wrd_th
        # Canonical combined stage id for logging: 0/1/2/3 = action only / +enc / +enc(world frozen long time) / +world
        if target_stage == 0:
            combined_stage = 0
        elif target_stage == 1 and not world_open:
            combined_stage = 1
        elif target_stage >= 1 and not world_open:
            combined_stage = 2
        else:
            combined_stage = 3

        changed = False
        if not hasattr(self, "_combined_stage") or self._combined_stage != combined_stage:
            changed = True
            self._combined_stage = combined_stage

            action_params, encoder_params, world_params = self._pg_raw_lists

            # Always set action grad (should already be True; defensive)
            for p in action_params:
                if not p.requires_grad:
                    p.requires_grad_(True)

            encoder_should_train = (target_stage >= 1)
            for p in encoder_params:
                if bool(p.requires_grad) != encoder_should_train:
                    p.requires_grad_(encoder_should_train)

            for p in world_params:
                if bool(p.requires_grad) != world_open:
                    p.requires_grad_(world_open)

            if self.rank == 0:
                stage_desc = [
                    "ACTION ONLY (warmup)",
                    "ACTION + ENCODER",
                    "ACTION + ENCODER (world frozen — extended encoder phase)",
                    "ACTION + ENCODER + WORLD (full P1-A)",
                ]
                _print(
                    f"\n[P1-A unfreeze] step={curr_steps} → stage {combined_stage}: "
                    f"{stage_desc[combined_stage]}\n"
                )

        return changed

    def _log_group_lrs(self, log_dict: dict) -> None:
        """Append per-group LR values to a wandb-friendly log dict."""
        # Guard against very early-init calls where optimizer not yet built
        if not hasattr(self, "optimizer") or self.optimizer is None:
            return
        for idx, name in enumerate(self.PG_NAMES):
            if idx < len(self.optimizer.param_groups):
                log_dict[f"lr/{name}"] = float(self.optimizer.param_groups[idx]["lr"])

    def _log_active_param_group_flags(self, log_dict: dict) -> None:
        if not hasattr(self, "_combined_stage"):
            return
        s = self._combined_stage
        log_dict["train_stage_action_only"] = float(s == 0)
        log_dict["train_stage_action_encoder"] = float(1 <= s <= 2)
        log_dict["train_stage_full_p1a"] = float(s == 3)
