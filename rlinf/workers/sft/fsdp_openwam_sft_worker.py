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
"""OpenWAM SFT losses, validation, and checkpoint normalization statistics."""

import shutil
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig

from rlinf.data.datasets.openwam.dataloader import (
    ValidationSample,
    build_openwam_sft_dataloader,
)
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.utils.distributed import all_reduce_dict
from rlinf.utils.utils import get_rng_state, set_rng_state
from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker


class FSDPOpenWAMSftWorker(FSDPVlaSftWorker):
    """Train OpenWAM with native diffusion losses and resumable data state."""

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        train_info = self.data_config if self.data_loader is not None else {}
        eval_info = self.eval_data_config if self.eval_data_loader is not None else {}
        train_digest = train_info.get("normalization_stats_digest")
        eval_digest = eval_info.get("normalization_stats_digest")
        if train_digest and eval_digest and train_digest != eval_digest:
            raise ValueError(
                "OpenWAM train and validation data use different normalization "
                "stats; configure one shared artifact for both splits."
            )
        self._normalization_stats_path = train_info.get(
            "normalization_stats_path"
        ) or eval_info.get("normalization_stats_path")

    def build_dataloader(self, data_paths: Any, eval_dataset: bool = False):
        return build_openwam_sft_dataloader(
            self.cfg, self._world_size, self._rank, data_paths, eval_dataset
        )

    def get_train_model_output(self, batch: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        with self.amp_context:
            output = self.model(forward_type=ForwardType.SFT, data=batch)
        loss = output if isinstance(output, torch.Tensor) else output["loss"]
        metrics = {"loss": loss.detach().item()}
        if isinstance(output, dict):
            for key, value in output.items():
                if torch.is_tensor(value) and value.numel() == 1:
                    metrics[key] = value.detach().item()
                elif isinstance(value, (float, int)):
                    metrics[key] = value
        return loss, metrics

    def get_eval_model_output(self, batch: Any) -> dict[str, float]:
        """Return scalar diffusion losses for one validation sample."""
        with torch.no_grad(), self.amp_context:
            output = self.model(forward_type=ForwardType.SFT, data=batch)
        if isinstance(output, torch.Tensor):
            return {"loss": float(output.detach().item())}
        return {
            key: float(value.detach().item())
            for key, value in output.items()
            if torch.is_tensor(value) and value.numel() == 1
        }

    def run_eval(self) -> dict[str, float]:
        """Average native losses without changing the training random stream."""
        assert self.eval_data_loader is not None, "eval_data_loader is not set"
        rng_state = get_rng_state()
        was_training = self.model.training
        try:
            with self.worker_timer():
                self.model.eval()
                max_batches = self.cfg.actor.get("eval_max_batches", None)
                loss_keys = ("loss", "loss_video", "loss_action")
                sums = dict.fromkeys(loss_keys, 0.0)
                num_samples = 0
                num_batches = 0
                for index, batch in enumerate(self.eval_data_loader):
                    if max_batches is not None and index >= int(max_batches):
                        break
                    # Padded samples keep FSDP forwards aligned across ranks,
                    # but only real samples contribute to the loss average.
                    for item in batch:
                        if isinstance(item, ValidationSample):
                            sample, is_padding = item.sample, item.is_padding
                        else:
                            sample, is_padding = item, False
                        outputs = self.get_eval_model_output([sample])
                        if is_padding:
                            continue
                        for key in loss_keys:
                            sums[key] += float(outputs.get(key, 0.0))
                        num_samples += 1
                    num_batches += 1
                reduced = all_reduce_dict(
                    {
                        **sums,
                        "num_samples": float(num_samples),
                        "num_batches": float(num_batches),
                    },
                    op=torch.distributed.ReduceOp.SUM,
                )
                total_samples = max(1.0, reduced.pop("num_samples"))
                for key in loss_keys:
                    reduced[key] /= total_samples
                reduced["num_batches"] /= self._world_size
                return reduced
        finally:
            self.model.train(was_training)
            set_rng_state(rng_state)

    def save_checkpoint(self, save_path: str, step: int = 0) -> None:
        super().save_checkpoint(save_path, step)
        if self._normalization_stats_path:
            stats_path = Path(self._normalization_stats_path)
            if not stats_path.is_file():
                raise FileNotFoundError(
                    f"OpenWAM normalization stats artifact not found at checkpoint time: {stats_path}"
                )
            if self._rank == 0:
                shutil.copy2(stats_path, Path(save_path) / "normalization_stats.npy")
            torch.distributed.barrier()

    def _load_data_checkpoint(self, load_path: str) -> None:
        for name in ("data.pt", "rng.pt"):
            if not (Path(load_path) / name).is_file():
                raise FileNotFoundError(
                    f"{load_path} has no {name}; OpenWAM resume requires data and RNG state."
                )
        super()._load_data_checkpoint(load_path)
