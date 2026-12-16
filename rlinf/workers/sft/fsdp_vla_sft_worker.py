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

from rlinf.config import SupportedModel
from rlinf.data.datasets.common.epoch import forward_set_epoch
from rlinf.models import build_model_vqa_dataloader
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.utils.utils import get_rng_state, seed_everything, set_rng_state
from rlinf.workers.sft.fsdp_sft_worker import FSDPSftWorker


class FSDPVlaSftWorker(FSDPSftWorker):
    vqa_data_loader: Any = None
    vqa_data_iter: Any = None
    vqa_data_config: Any = None
    vqa_loss_weight: float = 0.0
    vqa_micro_batches_per_step: int = 1
    _vqa_data_epoch: int = 0
    _current_micro_batch_idx: int = 0

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        vqa_cfg = cfg.data.get("vqa", None)
        if vqa_cfg is not None and self.data_loader is not None:
            self.vqa_data_loader, self.vqa_data_config = self.build_vqa_dataloader(
                vqa_cfg
            )
            self.vqa_data_iter = iter(self.vqa_data_loader)
            self._vqa_data_epoch = 0
            raw_weight = vqa_cfg.get("loss_weight", None)
            self.vqa_loss_weight = 0.2 if raw_weight is None else float(raw_weight)
            raw_vqa_mbs = vqa_cfg.get("micro_batch_size", None)
            vqa_mbs = self.micro_batch_size if raw_vqa_mbs is None else int(raw_vqa_mbs)
            raw_vqa_gbs = vqa_cfg.get("global_batch_size", None)
            if raw_vqa_gbs is None:
                self.vqa_micro_batches_per_step = 1
            else:
                denom = vqa_mbs * self._world_size
                vqa_gbs = int(raw_vqa_gbs)
                assert vqa_gbs % denom == 0, (
                    f"data.vqa.global_batch_size ({vqa_gbs}) must be divisible by "
                    f"vqa micro_batch_size * world_size ({denom})."
                )
                self.vqa_micro_batches_per_step = vqa_gbs // denom
                assert (
                    1 <= self.vqa_micro_batches_per_step <= self.gradient_accumulation
                ), (
                    f"VQA micro-batches per step ({self.vqa_micro_batches_per_step}) "
                    f"must be within [1, {self.gradient_accumulation}]."
                )

    def build_vqa_dataloader(self, vqa_cfg: DictConfig):
        """Build the auxiliary VQA co-training dataloader for the active model."""
        return build_model_vqa_dataloader(
            self.cfg, self._world_size, self._rank, vqa_cfg
        )

    def init_worker(self):
        # SFT forwards draw augmentation, noise and time from the global RNGs;
        # seed them per rank so runs follow actor.seed.
        seed_everything(self.cfg.actor.seed + self._rank)
        super().init_worker()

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

    @staticmethod
    def _unpack_sft_output(
        output: torch.Tensor | dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if isinstance(output, torch.Tensor):
            return output, {}
        loss = output["loss"]
        metrics: dict[str, float] = {}
        for key, value in output.items():
            if key == "loss":
                continue
            if torch.is_tensor(value):
                if value.numel() == 1:
                    metrics[key] = value.detach().item()
            elif isinstance(value, (float, int)):
                metrics[key] = float(value)
        return loss, metrics

    def _next_vqa_batch(self) -> Any:
        try:
            return next(self.vqa_data_iter)
        except StopIteration:
            self._vqa_data_epoch += 1
            forward_set_epoch(self.vqa_data_loader, self._vqa_data_epoch)
            self.vqa_data_iter = iter(self.vqa_data_loader)
            return next(self.vqa_data_iter)

    def _run_vqa_on_current_micro_batch(self) -> bool:
        # Run VQA on the trailing K micro-batches so the final synced micro-batch
        # always exercises both action and VQA FSDP units together.
        return self._current_micro_batch_idx >= (
            self.gradient_accumulation - self.vqa_micro_batches_per_step
        )

    def get_train_model_output(self, batch: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        with self.amp_context:
            action_output = self.model(forward_type=ForwardType.SFT, data=batch)
        action_loss, action_metrics = self._unpack_sft_output(action_output)

        if self.vqa_data_loader is None:
            step_metrics = {"loss": action_loss.detach().item(), **action_metrics}
            return action_loss, step_metrics

        if not self._run_vqa_on_current_micro_batch():
            action_val = action_loss.detach().item()
            step_metrics: dict[str, Any] = {
                "loss": action_val,
                "action_loss": action_val,
                **action_metrics,
            }
            return action_loss, step_metrics

        vqa_batch = self._next_vqa_batch()
        with self.amp_context:
            vqa_output = self.model(forward_type=ForwardType.VQA_SFT, data=vqa_batch)
        vqa_loss, vqa_metrics = self._unpack_sft_output(vqa_output)

        # FSDPSftWorker divides each returned micro-batch loss by gradient_accumulation;
        # scaling by (gradient_accumulation / K) keeps both gradients and step-averaged
        # train/loss equal to mean(action_loss) + vqa_loss_weight * mean(vqa_loss).
        vqa_scale = self.vqa_loss_weight * (
            self.gradient_accumulation / self.vqa_micro_batches_per_step
        )
        total_loss = action_loss + vqa_scale * vqa_loss
        total_val, action_val, vqa_val = torch.stack(
            [
                total_loss.detach().float(),
                action_loss.detach().float(),
                vqa_loss.detach().float(),
            ]
        ).tolist()
        step_metrics = {
            "loss": total_val,
            "action_loss": action_val,
            "vqa_loss": vqa_val,
        }
        step_metrics.update(action_metrics)
        for key, value in vqa_metrics.items():
            if key not in step_metrics:
                step_metrics[key] = value
        return total_loss, step_metrics

    def save_checkpoint(self, save_path: str, step: int = 0) -> None:
        super().save_checkpoint(save_path, step)
        self._save_data_checkpoint(save_path)

    def _save_loader_state(
        self, loader: StatefulDataLoader, epoch: int, save_path: str, filename: str
    ) -> None:
        state = loader.state_dict()
        state["_rlinf_data_epoch"] = epoch
        all_states = [None] * self._world_size
        torch.distributed.all_gather_object(all_states, state)
        if self._rank == 0:
            torch.save(all_states, os.path.join(save_path, filename))
        torch.distributed.barrier()

    def _load_loader_state(
        self, loader: StatefulDataLoader, load_path: str, filename: str
    ) -> tuple[int, Any]:
        all_states = torch.load(os.path.join(load_path, filename), weights_only=False)
        state = all_states[self._rank]
        epoch = state.pop("_rlinf_data_epoch", 0)
        forward_set_epoch(loader, epoch)
        loader.load_state_dict(state)
        return epoch, iter(loader)

    def _save_data_checkpoint(self, save_path: str) -> None:
        """Save per-rank data order and RNG state alongside the model checkpoint."""
        saved_any = False
        if isinstance(self.data_loader, StatefulDataLoader):
            self._save_loader_state(
                self.data_loader, self._data_epoch, save_path, "data.pt"
            )
            saved_any = True
        if isinstance(self.vqa_data_loader, StatefulDataLoader):
            self._save_loader_state(
                self.vqa_data_loader, self._vqa_data_epoch, save_path, "vqa_data.pt"
            )
            saved_any = True

        if saved_any:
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
        restored_any = False
        if isinstance(self.data_loader, StatefulDataLoader):
            self._data_epoch, self.data_iter = self._load_loader_state(
                self.data_loader, load_path, "data.pt"
            )
            restored_any = True

        vqa_state_path = os.path.join(load_path, "vqa_data.pt")
        if isinstance(self.vqa_data_loader, StatefulDataLoader) and os.path.exists(
            vqa_state_path
        ):
            self._vqa_data_epoch, self.vqa_data_iter = self._load_loader_state(
                self.vqa_data_loader, load_path, "vqa_data.pt"
            )
            restored_any = True

        if restored_any:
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
