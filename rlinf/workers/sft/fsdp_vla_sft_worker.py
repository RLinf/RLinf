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
import gc
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from omegaconf import DictConfig
from torchdata.stateful_dataloader import StatefulDataLoader

from rlinf.config import SupportedModel
from rlinf.data.datasets.common.epoch import forward_set_epoch
from rlinf.data.datasets.openpi import libero_sft_options
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.scheduler import WorkerGroup
from rlinf.utils.utils import get_rng_state, seed_everything, set_rng_state
from rlinf.workers.sft.fsdp_sft_worker import FSDPSftWorker


@contextmanager
def vla_sft_training_gc(cfg: DictConfig, actors: WorkerGroup) -> Iterator[None]:
    """Limit the lifetime of the training actors' frozen generation to one run."""
    if (
        cfg.data.get("train_data_paths") is None
        or not libero_sft_options(cfg).freeze_gc
    ):
        yield
        return

    try:
        actors.set_training_gc_frozen(True).wait()
        yield
    finally:
        actors.set_training_gc_frozen(False).wait()


class FSDPVlaSftWorker(FSDPSftWorker):
    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        self._owns_gc_freeze = False

    def set_training_gc_frozen(self, frozen: bool) -> None:
        """Freeze live objects after initialization and release only our own freeze."""
        if not frozen:
            if self._owns_gc_freeze:
                gc.unfreeze()
                self._owns_gc_freeze = False
            return

        if self._owns_gc_freeze:
            return
        # unfreeze() affects the entire interpreter, including other owners.
        if not gc.isenabled() or gc.get_freeze_count():
            raise RuntimeError(
                "sft_freeze_gc requires automatic GC and an empty frozen generation, "
                f"got enabled={gc.isenabled()}, frozen={gc.get_freeze_count()}."
            )
        gc.collect(2)
        gc.freeze()
        self._owns_gc_freeze = True

    def init_worker(self):
        # SFT forwards draw augmentation, noise and time from the global RNGs;
        # seed them per rank so runs follow actor.seed.
        seed_everything(self.cfg.actor.seed + self._rank)
        super().init_worker()

        if self.cfg.data.get("train_data_paths") is None:
            return
        from rlinf.models.embodiment.openpi import (
            configure_sft_adamw,
            sft_foreach_options,
        )

        configure_sft_adamw(
            self.cfg.actor.model, self.optimizer, self.torch_device_type
        )

        ema, norm = sft_foreach_options(self.cfg.actor.model, self.torch_device_type)
        if ema and self.ema is not None:
            self.ema.use_foreach = True
        if norm:
            from rlinf.hybrid_engines.fsdp.strategy.fsdp import FSDPStrategy

            if not isinstance(self._strategy, FSDPStrategy):
                raise ValueError(
                    "sft_foreach_grad_norm requires FSDP1, got "
                    f"{type(self._strategy).__name__}."
                )
            self._strategy.foreach_grad_norm = True

    def build_dataloader(self, data_paths: Any, eval_dataset: bool = False):
        model_type = SupportedModel(self.cfg.actor.model.model_type)
        if model_type == SupportedModel.OPENPI:
            from rlinf.data.datasets.openpi import (
                build_openpi_sft_dataloader,
            )

            return build_openpi_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths, eval_dataset
            )
        elif model_type == SupportedModel.LINGBOTVLA:
            from rlinf.models.embodiment.lingbotvla.sft_builder import (
                build_lingbot_sft_dataloader,
            )

            return build_lingbot_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths
            )
        elif model_type == SupportedModel.LINGBOTVLAV2:
            from rlinf.data.datasets.lingbotvlav2 import (
                build_lingbotvlav2_sft_dataloader,
            )

            return build_lingbotvlav2_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths, eval_dataset
            )
        elif model_type == SupportedModel.DREAMZERO:
            from rlinf.data.datasets.dreamzero import (
                build_dreamzero_sft_dataloader,
            )

            return build_dreamzero_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths, eval_dataset
            )
        elif model_type == SupportedModel.COSMOS3:
            from rlinf.data.datasets.cosmos3 import (
                build_cosmos3_sft_dataloader,
            )

            return build_cosmos3_sft_dataloader(self.cfg, data_paths, eval_dataset)
        elif model_type == SupportedModel.OPENWAM:
            from rlinf.data.datasets.openwam import build_openwam_sft_dataloader

            return build_openwam_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths, eval_dataset
            )
        elif model_type == SupportedModel.EVO1:
            from rlinf.models.embodiment.evo1.sft_builder import (
                build_evo1_sft_dataloader,
            )

            return build_evo1_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths
            )
        elif model_type == SupportedModel.FASTWAM:
            from rlinf.data.datasets.fastwam import build_fastwam_sft_dataloader

            return build_fastwam_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths, eval_dataset
            )
        elif model_type == SupportedModel.CNN_POLICY:
            from rlinf.data.datasets.image_action_chunks import (
                build_cnn_sft_dataloader,
            )

            return build_cnn_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths, eval_dataset
            )
        else:
            raise KeyError(
                f"not support such model type {self.cfg.actor.model.model_type} for SFT right now."
            )

    def get_eval_model_output(self, batch: dict[str, Any]):
        # now the eval is not supported for embodied sft
        raise NotImplementedError("eval is not supported for embodied sft right now.")

    def get_train_model_output(self, batch: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        with self.amp_context:
            output = self.model(forward_type=ForwardType.SFT, data=batch)

        if isinstance(output, torch.Tensor):
            loss = output
        else:
            loss = output["loss"]

        step_metrics = {"loss": loss.detach().item()}
        if isinstance(output, dict):
            for key, value in output.items():
                if key == "loss":
                    continue
                if torch.is_tensor(value):
                    if value.numel() == 1:
                        step_metrics[key] = value.detach().item()
                elif isinstance(value, (float, int)):
                    step_metrics[key] = value
        return loss, step_metrics

    def save_checkpoint(self, save_path: str, step: int = 0) -> None:
        super().save_checkpoint(save_path, step)
        self._save_data_checkpoint(save_path)

    def _save_data_checkpoint(self, save_path: str) -> None:
        """Save per-rank data order and RNG state alongside the model checkpoint."""
        if isinstance(self.data_loader, StatefulDataLoader):
            state = self.data_loader.state_dict()
            state["_rlinf_data_epoch"] = self._data_epoch

            all_states = [None] * self._world_size
            torch.distributed.all_gather_object(all_states, state)

            if self._rank == 0:
                torch.save(all_states, os.path.join(save_path, "data.pt"))

            torch.distributed.barrier()

            rng_state = get_rng_state()
            all_rng_states = [None] * self._world_size
            torch.distributed.all_gather_object(all_rng_states, rng_state)
            if self._rank == 0:
                torch.save(all_rng_states, os.path.join(save_path, "rng.pt"))

            torch.distributed.barrier()

    def load_checkpoint(self, load_path: str) -> None:
        super().load_checkpoint(load_path)
        self._load_data_checkpoint(load_path)

    def _load_data_checkpoint(self, load_path: str) -> None:
        """Restore data order before the RNG state used by the next model forward."""
        if isinstance(self.data_loader, StatefulDataLoader):
            all_states = torch.load(
                os.path.join(load_path, "data.pt"), weights_only=False
            )
            state = all_states[self._rank]
            self._data_epoch = state.pop("_rlinf_data_epoch", 0)
            forward_set_epoch(self.data_loader, self._data_epoch)
            self.data_loader.load_state_dict(state)
            self.data_iter = iter(self.data_loader)

            rng_path = os.path.join(load_path, "rng.pt")
            if os.path.exists(rng_path):
                all_rng_states = torch.load(rng_path, weights_only=False)
                set_rng_state(all_rng_states[self._rank])

            torch.distributed.barrier()

    def get_max_steps_per_epoch(self):
        if self.data_loader is None:
            return 0
        model_type = SupportedModel(self.cfg.actor.model.model_type)
        if model_type == SupportedModel.OPENPI:
            from rlinf.data.datasets.openpi import (
                get_official_openpi_sft_num_batches,
                is_official_openpi_sft_dataloader,
            )

            num_batches = (
                get_official_openpi_sft_num_batches(self.data_loader)
                if is_official_openpi_sft_dataloader(self.data_loader)
                else len(self.data_loader)
            )
        else:
            return super().get_max_steps_per_epoch()
        return max(1, num_batches // self.gradient_accumulation)
