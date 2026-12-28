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

import contextlib
import logging
import os
from abc import abstractmethod
from typing import Any, Optional

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from rlinf.data.datasets.common.epoch import forward_set_epoch
from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
from rlinf.models import get_model
from rlinf.scheduler import Cluster, Worker
from rlinf.utils.distributed import all_reduce_dict
from rlinf.utils.metric_utils import append_to_dict
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.utils.utils import clear_memory


class FSDPSftCore:
    """Pure-Python FSDP supervised fine-tuning (SFT) core.

    Holds dataloader, training/eval loop, step horizon inference, and model
    provider logic without requiring Ray or distributed FSDP initialization.
    """

    def __init__(
        self,
        cfg: Optional[DictConfig] = None,
        *,
        rank: int = 0,
        world_size: int = 1,
        device: Any = "cpu",
        placement: Any = None,
        build_dataloaders: bool = False,
    ):
        self.cfg = cfg if cfg is not None else OmegaConf.create({})
        self._rank = int(rank)
        self._world_size = int(world_size)
        self.device = device
        self._component_placement = placement

        actor_cfg = self.cfg.get("actor", {}) or {}
        data_cfg = self.cfg.get("data", {}) or {}
        self.micro_batch_size = int(actor_cfg.get("micro_batch_size", 1))
        self.global_batch_size = int(
            actor_cfg.get("global_batch_size", self.micro_batch_size * self._world_size)
        )
        self.eval_batch_size = int(actor_cfg.get("eval_batch_size", 1))

        assert (
            self.global_batch_size % (self.micro_batch_size * self._world_size) == 0
        ), "global_batch_size is not divisible by micro_batch_size * world_size"
        self.gradient_accumulation = (
            self.global_batch_size // self.micro_batch_size // self._world_size
        )

        self.data_loader = None
        self.data_config = None
        self.data_iter = None
        self.eval_data_loader = None
        self.eval_data_config = None
        if build_dataloaders:
            # if train_data_paths is not set, the code will just eval the model
            if data_cfg.get("train_data_paths") is None:
                logging.warning("train_data_paths is not set, will just eval the model")
                assert data_cfg.get("val_data_paths") is not None, (
                    "train_data_paths is not set, val_data_paths must be set"
                )
            else:
                self.data_loader, self.data_config = self.build_dataloader(
                    data_cfg.train_data_paths, eval_dataset=False
                )
                self.data_iter = iter(self.data_loader)

            if data_cfg.get("val_data_paths") is not None:
                self.eval_data_loader, self.eval_data_config = self.build_dataloader(
                    data_cfg.val_data_paths, eval_dataset=True
                )

        self.global_step = 0
        # set the dataloader epoch and data iter offset
        self._data_epoch = 0
        self._data_iter_offset = 0

    def worker_timer(self, *args: Any, **kwargs: Any):
        del args, kwargs
        return contextlib.nullcontext()

    def init_worker(self):
        self._infer_total_training_steps()
        self.setup_model_and_optimizer()

        if self.cfg.actor.get("enable_offload", False):
            self.offload_param_and_grad()
            self.offload_optimizer()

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


class FSDPSftWorker(FSDPModelManager, Worker, FSDPSftCore):
    """FSDP-backed base worker for supervised fine-tuning (SFT).

    Owns the sharded model, optimizer, and train/validation dataloaders.
    Subclasses implement dataset construction and per-batch loss computation
    while this base handles gradient accumulation, stepping, and checkpoints.
    """

    def __init__(self, cfg: DictConfig):
        Worker.__init__(self)
        FSDPModelManager.__init__(self, cfg.actor, self._world_size, self._rank)
        Worker.torch_platform.set_device(int(os.environ["LOCAL_RANK"]))
        device = Worker.torch_platform.current_device()
        placement = HybridComponentPlacement(cfg, Cluster())
        FSDPSftCore.__init__(
            self,
            cfg,
            rank=self._rank,
            world_size=self._world_size,
            device=device,
            placement=placement,
            build_dataloaders=True,
        )

    def init_worker(self):
        return FSDPSftCore.init_worker(self)

    def model_provider_func(self):
        model = get_model(self.cfg.actor.model)
        if model is not None:
            return model
        return FSDPModelManager.model_provider_func(self)

    def set_global_step(self, global_step):
        return FSDPSftCore.set_global_step(self, global_step)

    def get_max_steps_per_epoch(self):
        return FSDPSftCore.get_max_steps_per_epoch(self)

    def run_eval(self):
        return FSDPSftCore.run_eval(self)

    def run_training(self):
        return FSDPSftCore.run_training(self)
