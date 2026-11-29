# Copyright 2025 The RLinf Authors.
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

import logging
import os
from abc import abstractmethod
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig
from tqdm import tqdm

from rlinf.data.datasets.common.epoch import forward_set_epoch
from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
from rlinf.models import get_model
from rlinf.scheduler import Cluster, Worker
from rlinf.utils.distributed import all_reduce_dict
from rlinf.utils.metric_utils import append_to_dict
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.utils.utils import clear_memory


class FSDPSftWorker(FSDPModelManager, Worker):
    """FSDP-backed base worker for supervised fine-tuning (SFT).

    Owns the sharded model, optimizer, and train/validation dataloaders.
    Subclasses implement dataset construction and per-batch loss computation
    while this base handles gradient accumulation, stepping, and checkpoints.
    """

    def __init__(self, cfg: DictConfig):
        Worker.__init__(self)
        super().__init__(cfg.actor, self._world_size, self._rank)

        self.cfg = cfg
        Worker.torch_platform.set_device(int(os.environ["LOCAL_RANK"]))
        self.device = Worker.torch_platform.current_device()

        self._component_placement = HybridComponentPlacement(cfg, Cluster())

        # set the global batch size, micro batch size, eval batch size and gradient accumulation
        self.global_batch_size = self.cfg.actor.global_batch_size
        self.micro_batch_size = self.cfg.actor.micro_batch_size
        self.eval_batch_size = self.cfg.actor.get("eval_batch_size", 1)

        assert (
            self.global_batch_size % (self.micro_batch_size * self._world_size) == 0
        ), "global_batch_size is not divisible by micro_batch_size * world_size"
        self.gradient_accumulation = (
            self.global_batch_size // self.micro_batch_size // self._world_size
        )

        # if train_data_paths is not set, the code will just eval the model
        if self.cfg.data.get("train_data_paths") is None:
            logging.warning("train_data_paths is not set, will just eval the model")
            assert self.cfg.data.get("val_data_paths") is not None, (
                "train_data_paths is not set, val_data_paths must be set"
            )
            self.data_loader = None
            self.data_iter = None
        else:
            self.data_loader, self.data_config = self.build_dataloader(
                self.cfg.data.train_data_paths, eval_dataset=False
            )
            self.data_iter = iter(self.data_loader)

        if self.cfg.data.get("val_data_paths") is not None:
            self.eval_data_loader, self.eval_data_config = self.build_dataloader(
                self.cfg.data.val_data_paths, eval_dataset=True
            )
        else:
            self.eval_data_loader = None

        self.global_step = 0
        # set the dataloader epoch and data iter offset
        self._data_epoch = 0
        self._data_iter_offset = 0
        self._ema_decay: float | None = None
        self._ema_params: dict[str, torch.Tensor] = {}

    def init_worker(self):
        self._infer_total_training_steps()
        self.setup_model_and_optimizer()
        self._init_ema()

        if self.cfg.actor.get("enable_offload", False):
            self.offload_param_and_grad()
            self.offload_optimizer()

    def _init_ema(self) -> None:
        """Initialize optional exponential moving average shadow parameters."""
        ema_decay = self.cfg.actor.optim.get("ema_decay", None)
        if ema_decay is None:
            return
        decay = float(ema_decay)
        if not (0.0 < decay < 1.0):
            raise ValueError(
                f"actor.optim.ema_decay must be in (0, 1) when set; got {decay}."
            )
        ema_device = str(self.cfg.actor.optim.get("ema_device", "auto")).lower()
        self._ema_decay = decay
        self._ema_params = {}
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            target_device = torch.device("cpu") if ema_device == "cpu" else param.device
            self._ema_params[name] = param.detach().to(
                device=target_device, dtype=torch.float32, copy=True
            )
        logging.info(
            "[SFT] Enabled EMA with decay=%s (device=%s, %d parameter tensors)",
            self._ema_decay,
            ema_device,
            len(self._ema_params),
        )

    @torch.no_grad()
    def _update_ema(self) -> None:
        if not self._ema_params or self._ema_decay is None:
            return
        decay = self._ema_decay
        one_minus_decay = 1.0 - decay
        for name, param in self.model.named_parameters():
            ema = self._ema_params.get(name)
            if ema is None:
                continue
            ema.mul_(decay).add_(
                param.detach().to(device=ema.device, dtype=ema.dtype),
                alpha=one_minus_decay,
            )

    def _save_ema_checkpoint(self, save_path: str) -> None:
        if not self._ema_params:
            return
        ema_dir = os.path.join(save_path, "ema_checkpoint")
        os.makedirs(ema_dir, exist_ok=True)
        torch.save(
            {
                "ema_decay": self._ema_decay,
                "ema_params": {
                    k: v.detach().cpu() for k, v in self._ema_params.items()
                },
            },
            os.path.join(ema_dir, f"ema_rank_{self._rank}.pt"),
        )
        torch.distributed.barrier()

        if not self._cfg.fsdp_config.get("save_full_model_weights", True):
            return

        # Swap EMA weights into the model to gather a full state dict for eval,
        # then restore the live training weights.
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_model_state_dict,
        )

        backups: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                ema = self._ema_params.get(name)
                if ema is None:
                    continue
                backups[name] = param.detach().clone()
                param.data.copy_(ema.to(device=param.device, dtype=param.dtype))
        try:
            opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
            ema_state_dict = get_model_state_dict(model=self.model, options=opts)
            if self._rank == 0:
                sd_save_path = os.path.join(save_path, "model_state_dict")
                os.makedirs(sd_save_path, exist_ok=True)
                full_weights_path = os.path.join(sd_save_path, "full_weights.pt")
                raw_weights_path = os.path.join(sd_save_path, "raw_full_weights.pt")
                if os.path.exists(full_weights_path):
                    os.replace(full_weights_path, raw_weights_path)
                torch.save(ema_state_dict, full_weights_path)
            torch.distributed.barrier()
        finally:
            with torch.no_grad():
                for name, param in self.model.named_parameters():
                    backup = backups.get(name)
                    if backup is not None:
                        param.data.copy_(backup)
            del backups

    def _load_ema_checkpoint(self, load_path: str) -> None:
        if not self._ema_params:
            return
        ema_file = os.path.join(
            load_path, "ema_checkpoint", f"ema_rank_{self._rank}.pt"
        )
        if not os.path.exists(ema_file):
            logging.warning(
                "[SFT] EMA checkpoint not found at %s; re-initializing EMA from model.",
                ema_file,
            )
            self._init_ema()
            return
        payload = torch.load(ema_file, map_location="cpu", weights_only=False)
        saved_ema = payload.get("ema_params", {})
        for name, ema in self._ema_params.items():
            if name in saved_ema:
                ema.copy_(saved_ema[name].to(device=ema.device, dtype=ema.dtype))
        torch.distributed.barrier()

    def save_checkpoint(self, save_path: str, step: int = 0) -> None:
        super().save_checkpoint(save_path, step)
        self._save_ema_checkpoint(save_path)

    def load_checkpoint(self, load_path: str) -> None:
        super().load_checkpoint(load_path)
        self._load_ema_checkpoint(load_path)

    def _infer_total_training_steps(self) -> None:
        """Derive the scheduler horizon from an explicit null config value."""
        optim_cfg = self.cfg.actor.optim
        if (
            "total_training_steps" not in optim_cfg
            or optim_cfg.total_training_steps is not None
        ):
            return

        steps_per_epoch = self.get_max_steps_per_epoch()
        max_epochs = self.cfg.runner.get("max_epochs", -1)
        max_steps = self.cfg.runner.get("max_steps", -1)

        step_limits = []
        if max_epochs > 0:
            step_limits.append(steps_per_epoch * max_epochs)
        if max_steps >= 0:
            step_limits.append(max_steps)

        total_steps = min(step_limits) if step_limits else steps_per_epoch
        optim_cfg.total_training_steps = max(1, total_steps)

    def model_provider_func(self):
        model = get_model(self.cfg.actor.model)
        if model is not None:
            return model
        return super().model_provider_func()

    def set_global_step(self, global_step):
        self.global_step = global_step
        if hasattr(self.model, "set_global_step"):
            self.model.set_global_step(global_step)

    def get_max_steps_per_epoch(self):
        if self.data_loader is not None:
            return max(1, len(self.data_loader) // self.gradient_accumulation)
        return 0

    def run_eval(self):
        assert self.eval_data_loader is not None, "eval_data_loader is not set"

        # reset the eval_data_iter
        eval_data_iter = iter(self.eval_data_loader)

        with self.worker_timer():
            eval_step = len(eval_data_iter)
            eval_pbar = tqdm(
                initial=0,
                total=eval_step,
                desc="Evaluate Step",
                dynamic_ncols=True,
            )
            self.model.eval()
            total = eval_step * self.eval_batch_size
            correct = 0

            # get the next batch
            for _ in range(eval_step):
                correct += self.get_eval_model_output(next(eval_data_iter))
                eval_pbar.update(1)

            metrics = {
                "eval_accuracy": float(correct / max(1, total)),
            }
            metrics = all_reduce_dict(metrics, op=torch.distributed.ReduceOp.AVG)
            return metrics

    def run_training(self):
        with self.worker_timer():
            self.model.train()

            metrics = {}

            for idx in range(self.gradient_accumulation):
                # set the gradient accumulation backward_ctx
                backward_ctx = self.before_micro_batch(
                    self.model,
                    is_last_micro_batch=(idx + 1) == self.gradient_accumulation,
                )

                try:
                    batch = next(self.data_iter)
                    self._data_iter_offset += 1
                except StopIteration:
                    self._data_epoch += 1
                    logging.info(
                        f"[INFO] data_iter exhausted, reset iterator self._data_epoch {self._data_epoch}"
                    )
                    forward_set_epoch(self.data_loader, self._data_epoch)
                    self.data_iter = iter(self.data_loader)
                    batch = next(self.data_iter)
                    self._data_iter_offset = 1

                loss, step_metrics = self.get_train_model_output(batch)
                append_to_dict(metrics, step_metrics)

                loss = loss / self.gradient_accumulation
                with backward_ctx:
                    self.grad_scaler.scale(loss).backward()

            # in one step do the optimizer step
            grad_norm, lr_list = self.optimizer_step()
            self.optimizer.zero_grad(set_to_none=True)
            if torch.isfinite(torch.as_tensor(grad_norm)):
                self._update_ema()

            self.lr_scheduler.step()
            lr_value = self.optimizer.param_groups[0]["lr"]
            grad_norm_value = (
                float(grad_norm) if isinstance(grad_norm, torch.Tensor) else grad_norm
            )
            append_to_dict(
                metrics,
                {
                    "learning_rate": lr_value,
                    "grad_norm": grad_norm_value,
                },
            )

            if self.global_step > 0 and self.global_step % 1000 == 0:
                clear_memory()

            train_metrics = {key: np.mean(value) for key, value in metrics.items()}
            train_metrics = all_reduce_dict(
                train_metrics, op=torch.distributed.ReduceOp.AVG
            )

            return train_metrics

    @abstractmethod
    def build_dataloader(self):
        raise NotImplementedError

    @abstractmethod
    def get_train_model_output(
        self, batch: dict[str, Any]
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def get_eval_model_output(self, batch: dict[str, Any]):
        raise NotImplementedError
