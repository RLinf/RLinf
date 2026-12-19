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
from rlinf.workers.sft.encode_overlap import AsyncEncodePrefetcher, EncodePrefetchIter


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

        # encode-overlap knobs; the prefetcher arms lazily at the first
        # run_training call so a resumed run restores its data order first
        self._encode_overlap_enabled = bool(
            OmegaConf.select(self.cfg, "actor.model.encode_overlap", default=False)
        )
        self._encode_prefetch_factor = int(
            OmegaConf.select(self.cfg, "actor.model.encode_prefetch_factor", default=4)
        )
        self._encode_stream = None
        self._encode_prefetcher: AsyncEncodePrefetcher | None = None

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

            if self._encode_overlap_enabled and self._encode_prefetcher is None:
                self._start_encode_prefetcher()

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
                    self._advance_data_epoch()
                    logging.info(
                        f"[INFO] data_iter exhausted, reset iterator self._data_epoch {self._data_epoch}"
                    )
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

    def _advance_data_epoch(self) -> int:
        """Advance the data epoch and propagate it to the dataloader."""
        self._data_epoch += 1
        forward_set_epoch(self.data_loader, self._data_epoch)
        return self._data_epoch

    def _start_encode_prefetcher(self) -> None:
        """Arm the side-stream encode prefetcher, or fall back to sync encode.

        Called from the first ``run_training`` call when
        ``actor.model.encode_overlap`` is set — after checkpoint restore, so a
        resumed run arms on top of its restored data order. The model must
        expose the encode-overlap contract documented in
        :mod:`rlinf.workers.sft.encode_overlap`; every unmet precondition
        downgrades to the synchronous encode with a warning instead of
        failing the run.
        """
        model = self.model
        if self.data_loader is None:
            # eval-only run; __init__ already warned about the missing paths
            self._encode_overlap_enabled = False
            return
        if self.cfg.actor.get("enable_offload", False):
            self._encode_overlap_enabled = False
            self.log_warning(
                "encode_overlap is incompatible with enable_offload, "
                "running the encode synchronously"
            )
            return
        if (
            not hasattr(model, "build_inputs")
            or not hasattr(model, "training_loss_from_inputs")
            or not hasattr(model, "prefetch_encode_fn")
            or not getattr(model, "async_encode_safe", False)
        ):
            self._encode_overlap_enabled = False
            self.log_warning(
                "the model does not implement the encode-overlap contract "
                "(build_inputs / training_loss_from_inputs / prefetch_encode_fn "
                "/ async_encode_safe); add the encoder's module class to "
                "actor.fsdp_config.ignored_module_classes so it stays replicated, "
                "and check the model dependency version. Running the encode "
                "synchronously"
            )
            return
        if not hasattr(self.torch_platform, "Stream"):
            self._encode_overlap_enabled = False
            self.log_warning(
                "the accelerator platform has no stream API, "
                "running the encode synchronously"
            )
            return

        self._encode_stream = self.torch_platform.Stream(device=self.device)
        self._encode_prefetcher = AsyncEncodePrefetcher(
            dataloader=self.data_loader,
            encode_fn=model.prefetch_encode_fn,
            stream=self._encode_stream,
            device=self.device,
            platform=self.torch_platform,
            prefetch_factor=self._encode_prefetch_factor,
        )
        self.data_iter = EncodePrefetchIter(
            self._encode_prefetcher,
            self._encode_stream,
            current_stream=self.torch_platform.current_stream,
            advance_epoch=self._advance_data_epoch,
        )
        self._encode_prefetcher.start()
        self.log_info(
            f"encode_overlap enabled (prefetch_factor={self._encode_prefetch_factor})"
        )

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
