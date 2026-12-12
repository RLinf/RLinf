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
import os
from typing import Any

import torch
from omegaconf import DictConfig
from torchdata.stateful_dataloader import StatefulDataLoader

from rlinf.data.datasets.common.epoch import forward_set_epoch
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.utils.utils import get_rng_state, seed_everything, set_rng_state
from rlinf.workers.sft.fsdp_sft_worker import FSDPSftWorker
from rlinf.workers.sft.registry import (
    get_vla_sft_dataloader_registration,
    list_vla_sft_dataloaders,
)


class FSDPVlaSftWorker(FSDPSftWorker):
    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)

    def init_worker(self):
        # SFT forwards draw augmentation, noise and time from the global RNGs;
        # seed them per rank so runs follow actor.seed.
        seed_everything(self.cfg.actor.seed + self._rank)
        super().init_worker()

    def build_dataloader(self, data_paths: Any, eval_dataset: bool = False):
        model_type = self.cfg.actor.model.model_type
        registration = get_vla_sft_dataloader_registration(model_type)
        if registration is None:
            raise KeyError(
                f"Unsupported model type {model_type!r} for VLA SFT dataloader. "
                f"Registered types: {list_vla_sft_dataloaders()}. "
                "Register a builder with rlinf.workers.sft.register_vla_sft_dataloader()."
            )
        return registration.build_dataloader(
            self.cfg, self._world_size, self._rank, data_paths, eval_dataset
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
        registration = get_vla_sft_dataloader_registration(
            self.cfg.actor.model.model_type
        )
        if registration is not None and registration.max_steps_per_epoch is not None:
            return registration.max_steps_per_epoch(
                self.data_loader, self.gradient_accumulation
            )
        return super().get_max_steps_per_epoch()
