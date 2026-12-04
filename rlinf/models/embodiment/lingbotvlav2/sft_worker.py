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

from typing import Any

from omegaconf import DictConfig
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torchdata.stateful_dataloader import StatefulDataLoader

from rlinf.models.embodiment.lingbotvlav2.sft_builder import (
    V2OfficialFSDP2Strategy,
    build_official_sft_dataloader,
    build_official_sft_optimizer,
    build_official_sft_scheduler,
)
from rlinf.models.embodiment.lingbotvlav2.utils import read_v2_training_config
from rlinf.workers.sft.fsdp_sft_worker import FSDPSftWorker
from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker


class FSDPLingbotVLAV2OfficialSftWorker(FSDPVlaSftWorker):
    """Configure the shared VLA SFT loop for the Official V2 recipe."""

    def init_worker(self) -> None:
        self._strategy = V2OfficialFSDP2Strategy(
            self._cfg, self._world_size, self._dp_group, self._logger
        )
        # The Official loader already seeds the worker.
        FSDPSftWorker.init_worker(self)

    def build_dataloader(self, data_paths: Any, eval_dataset: bool = False):
        if eval_dataset:
            raise ValueError("LingBot-VLA V2 SFT expects training data only")
        self._training_config = read_v2_training_config(
            self.cfg.actor.model.lingbotvlav2.training_config_path
        )
        return build_official_sft_dataloader(
            self.cfg,
            self._world_size,
            self._rank,
            data_paths,
            self._training_config,
            self.torch_device_type,
        )

    def build_optimizer(
        self, model: nn.Module, enable_critic_warmup: bool = False
    ) -> Optimizer:
        return build_official_sft_optimizer(model, self._training_config["train"])

    def build_lr_scheduler(
        self, optimizer: Optimizer, optim_config: DictConfig, last_epoch: int = -1
    ) -> LRScheduler:
        if last_epoch != -1:
            raise ValueError("Resume the V2 scheduler through its checkpoint state")
        return build_official_sft_scheduler(
            optimizer,
            self._training_config["train"],
            int(optim_config.total_training_steps),
        )

    def _validate_checkpoint_loader(self) -> None:
        if not isinstance(self.data_loader, StatefulDataLoader):
            raise TypeError(
                "Official V2 SFT checkpointing requires a StatefulDataLoader, "
                f"got {type(self.data_loader).__name__}"
            )

    def save_checkpoint(self, save_path: str, step: int = 0) -> None:
        self._validate_checkpoint_loader()
        super().save_checkpoint(save_path, step)

    def load_checkpoint(self, load_path: str) -> None:
        self._validate_checkpoint_loader()
        if (
            self._training_config["data"].get("image_augment")
            and self.data_loader.num_workers
        ):
            raise ValueError(
                "Official V2 SFT resume with data.image_augment enabled requires "
                "data.num_workers=0 from the start of training."
            )
        super().load_checkpoint(load_path)
