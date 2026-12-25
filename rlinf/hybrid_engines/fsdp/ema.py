# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import glob
import logging
import os
from contextlib import contextmanager
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    set_model_state_dict,
)
from torch.distributed.checkpoint.stateful import Stateful

from rlinf.hybrid_engines.fsdp.utils import to_local_if_dtensor
from rlinf.scheduler import Worker


class _EmaModelState(Stateful):
    """DCP Stateful adapter for saving and loading topology-independent EMA weights."""

    def __init__(self, model: nn.Module, opts: StateDictOptions):
        self.model = model
        self.opts = opts

    def state_dict(self) -> dict[str, Any]:
        return {"model": get_model_state_dict(model=self.model, options=self.opts)}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        set_model_state_dict(
            model=self.model,
            model_state_dict=state_dict["model"],
            options=self.opts,
        )


class FSDPEMA:
    """Exponential moving average (EMA) shadow weights for FSDP/FSDP2 models.

    Tracks local FP32 shadow shards of trainable model parameters (supporting
    plain tensors, FSDP1 flat/orig parameters, and FSDP2 DTensors) and saves or
    restores them via topology-independent PyTorch Distributed Checkpointing
    (DCP) so checkpoints can be resumed across different world sizes.
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float,
        device_mode: str = "auto",
        logger: Optional[logging.Logger] = None,
    ) -> None:
        decay = float(decay)
        if not (0.0 < decay < 1.0):
            raise ValueError(
                f"actor.optim.ema_decay must be in (0, 1) when set; got {decay}."
            )
        device_mode = str(device_mode).lower()
        if device_mode not in ("auto", "cpu"):
            raise ValueError(
                f"actor.optim.ema_device must be 'auto' or 'cpu'; got {device_mode!r}."
            )
        self.use_foreach = False
        self.decay = decay
        self.device_mode = device_mode
        self._logger = logger or logging.getLogger(__name__)
        self.params: dict[str, torch.Tensor] = {}
        self.init_from_model(model)

    @classmethod
    def from_config(
        cls,
        model: nn.Module,
        optim_cfg: Any,
        logger: Optional[logging.Logger] = None,
    ) -> Optional["FSDPEMA"]:
        """Build an ``FSDPEMA`` instance when ``optim_cfg.ema_decay`` is set."""
        if optim_cfg is None:
            return None
        ema_decay = optim_cfg.get("ema_decay", None)
        if ema_decay is None:
            return None
        ema_device = optim_cfg.get("ema_device", "auto")
        return cls(
            model=model,
            decay=float(ema_decay),
            device_mode=ema_device,
            logger=logger,
        )

    def init_from_model(self, model: nn.Module) -> None:
        """Initialize or reset FP32 shadow parameters from live model shards."""
        self.params = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            local_param = to_local_if_dtensor(param.detach())
            target_device = (
                torch.device("cpu") if self.device_mode == "cpu" else local_param.device
            )
            self.params[name] = local_param.to(
                device=target_device, dtype=torch.float32, copy=True
            )
        self._logger.info(
            "[FSDP] Enabled EMA with decay=%s (device=%s, %d parameter tensors)",
            self.decay,
            self.device_mode,
            len(self.params),
        )

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update shadow parameters in-place from current live model shards."""
        if not self.params:
            return
        decay = self.decay
        one_minus_decay = 1.0 - decay
        shadows, live = [], []
        for name, param in model.named_parameters():
            ema = self.params.get(name)
            if ema is None:
                continue
            local_param = to_local_if_dtensor(param.detach())
            if (
                self.use_foreach
                and self.device_mode == "auto"
                and ema.device == local_param.device
                and ema.dtype == local_param.dtype
            ):
                # FSDP may expose an empty shard on this rank.
                if ema.numel():
                    shadows.append(ema)
                    live.append(local_param)
            else:
                ema.mul_(decay).add_(
                    local_param.to(device=ema.device, dtype=ema.dtype),
                    alpha=one_minus_decay,
                )
        if shadows:
            torch._foreach_mul_(shadows, decay)
            torch._foreach_add_(shadows, live, alpha=one_minus_decay)

    @torch.no_grad()
    def copy_from_model(self, model: nn.Module) -> None:
        """Copy current live model shards into the shadow parameter buffers."""
        for name, param in model.named_parameters():
            ema = self.params.get(name)
            if ema is None:
                continue
            local_param = to_local_if_dtensor(param.detach())
            ema.copy_(local_param.to(device=ema.device, dtype=ema.dtype))

    @torch.no_grad()
    def offload(self) -> None:
        """Move accelerator-resident EMA shadow tensors to CPU."""
        if not self.params or self.device_mode == "cpu":
            return
        for name, ema in self.params.items():
            if ema.device.type != "cpu":
                self.params[name] = ema.to("cpu", non_blocking=True)

    @torch.no_grad()
    def onload(self, model: nn.Module) -> None:
        """Move EMA shadow tensors back onto their corresponding model parameter devices."""
        if not self.params or self.device_mode == "cpu":
            return
        for name, param in model.named_parameters():
            ema = self.params.get(name)
            if ema is None:
                continue
            target_device = to_local_if_dtensor(param.detach()).device
            if ema.device != target_device:
                self.params[name] = ema.to(target_device, non_blocking=True)

    @contextmanager
    def backup_live_params(self, model: nn.Module):
        """Back up live model shards on the EMA device and restore them on exit."""
        backups: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                ema = self.params.get(name)
                if ema is None:
                    continue
                local_param = to_local_if_dtensor(param.data)
                backups[name] = local_param.detach().to(device=ema.device, copy=True)
        try:
            yield backups
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    backup = backups.get(name)
                    if backup is not None:
                        local_param = to_local_if_dtensor(param.data)
                        local_param.copy_(
                            backup.to(
                                device=local_param.device, dtype=local_param.dtype
                            )
                        )
            del backups

    @contextmanager
    def swap_weights(self, model: nn.Module):
        """Temporarily copy EMA weights into ``model``, restoring live weights on exit."""
        with self.backup_live_params(model):
            with torch.no_grad():
                for name, param in model.named_parameters():
                    ema = self.params.get(name)
                    if ema is None:
                        continue
                    local_param = to_local_if_dtensor(param.data)
                    local_param.copy_(
                        ema.to(device=local_param.device, dtype=local_param.dtype)
                    )
            yield

    def save_checkpoint(
        self,
        model: nn.Module,
        strategy: Any,
        save_path: str,
        save_full_model_weights: bool = True,
    ) -> None:
        """Save EMA weights via DCP and optionally export EMA ``full_weights.pt``."""
        if not self.params:
            return
        from torch.distributed import checkpoint as dcp

        distributed = torch.distributed.is_initialized()
        rank = torch.distributed.get_rank() if distributed else 0
        ema_dir = os.path.join(save_path, "ema_checkpoint")

        with self.swap_weights(model):
            sharded_opts = StateDictOptions(full_state_dict=False, cpu_offload=True)
            ema_state = _EmaModelState(model, sharded_opts)
            dcp.save(
                {"ema_checkpoint": ema_state},
                checkpoint_id=ema_dir,
            )
            if distributed:
                torch.distributed.barrier()

            if save_full_model_weights:
                ema_state_dict = strategy.get_model_state_dict(
                    model, cpu_offload=True, full_state_dict=True
                )
                if rank == 0:
                    sd_save_path = os.path.join(save_path, "model_state_dict")
                    os.makedirs(sd_save_path, exist_ok=True)
                    full_weights_path = os.path.join(sd_save_path, "full_weights.pt")
                    raw_weights_path = os.path.join(sd_save_path, "raw_full_weights.pt")
                    if os.path.exists(full_weights_path):
                        os.replace(full_weights_path, raw_weights_path)
                    if Worker.torch_device_type == "npu":
                        strategy.save_npu_weight(ema_state_dict, full_weights_path)
                    else:
                        torch.save(ema_state_dict, full_weights_path)
                if distributed:
                    torch.distributed.barrier()

    def load_checkpoint(self, model: nn.Module, load_path: str) -> None:
        """Load EMA weights via DCP without mutating live model parameters."""
        if not self.params:
            return
        from torch.distributed import checkpoint as dcp

        distributed = torch.distributed.is_initialized()
        rank = torch.distributed.get_rank() if distributed else 0
        ema_dir = os.path.join(load_path, "ema_checkpoint")

        has_ema = (
            os.path.isdir(ema_dir)
            and len(glob.glob(os.path.join(ema_dir, "*.distcp"))) > 0
            if rank == 0
            else False
        )
        if distributed:
            flag = [has_ema]
            torch.distributed.broadcast_object_list(flag, src=0)
            has_ema = bool(flag[0])

        if not has_ema:
            self._logger.warning(
                "[FSDP] EMA DCP checkpoint not found at %s; re-initializing EMA from model.",
                ema_dir,
            )
            self.init_from_model(model)
            return

        with self.backup_live_params(model):
            sharded_opts = StateDictOptions(full_state_dict=False, cpu_offload=True)
            ema_state = _EmaModelState(model, sharded_opts)
            dcp.load(
                {"ema_checkpoint": ema_state},
                checkpoint_id=ema_dir,
            )
            self.copy_from_model(model)

        if distributed:
            torch.distributed.barrier()
