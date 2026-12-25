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
import hashlib
import importlib.metadata
import json
import os
from importlib.resources import files
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf
from torchdata.stateful_dataloader import StatefulDataLoader

from rlinf.config import SupportedModel
from rlinf.data.datasets.common.epoch import forward_set_epoch
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.utils.utils import get_rng_state, seed_everything, set_rng_state
from rlinf.workers.sft.fsdp_sft_worker import FSDPSftWorker


class SequenceCheckpoint:
    """Publish a complete sequence checkpoint and enforce its resume contract."""

    _FORMAT = "rlinf_native_gr00t_sequence_v1"

    @staticmethod
    def _digest(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    @classmethod
    def _code_identity(cls) -> dict:
        # Hash the installed modules rather than relying on a Git checkout.
        root = Path(str(files("rlinf")))
        dependency = Path(str(files("gr00t")))
        model = root / "models/embodiment/gr00t/gr00t_n1d7"
        modules = [
            *model.glob("ttt*.py"),
            model / "__init__.py",
            root / "workers/sft/fsdp_sft_worker.py",
            root / "workers/sft/fsdp_vla_sft_worker.py",
            root / "data/datasets/gr00t_n1d7.py",
            root / "runners/sft_runner.py",
            root / "utils/fsdp_config.py",
            *sorted((root / "hybrid_engines/fsdp").rglob("*.py")),
        ]
        external = (
            "model/gr00t_n1d7/gr00t_n1d7.py",
            "model/gr00t_n1d7/processing_gr00t_n1d7.py",
            "model/modules/dit.py",
            "model/modules/qwen3_backbone.py",
            "data/dataset/lerobot_episode_loader.py",
            "data/state_action/state_action_processor.py",
            "data/utils.py",
        )
        return {
            "source_sha256": {
                str(path.relative_to(root)): cls._digest(path) for path in modules
            },
            "gr00t_sha256": {name: cls._digest(dependency / name) for name in external},
        }

    @classmethod
    def _source(cls, cfg: DictConfig) -> dict:
        assets = {}
        for label, folder in (
            ("base", cfg.model_path),
            ("backbone", cfg.backbone_model_path),
        ):
            assets[label] = {
                path.name: cls._digest(path)
                for path in Path(folder).iterdir()
                if path.is_file() and path.suffix in {".safetensors", ".json"}
            }
        return {
            **cls._code_identity(),
            "assets": assets,
            "gr00t_commit": cfg.dependency_commit,
            "packages": {
                name: importlib.metadata.version(name)
                for name in (
                    "torch",
                    "transformers",
                    "diffusers",
                    "torchdata",
                    "ray",
                    "albumentations",
                )
            },
        }

    @classmethod
    def metadata(
        cls,
        cfg: DictConfig,
        data: dict,
        model: torch.nn.Module,
        world_size: int,
    ) -> dict:
        """Capture model and data identity before FSDP replaces unsharded parameters."""
        resolved = OmegaConf.to_container(cfg, resolve=True)
        return {
            "format": cls._FORMAT,
            "world_size": world_size,
            "resolved_config": resolved,
            "protocol": {
                "actor": resolved["actor"],
                "data": resolved["data"],
                "effective_model": {
                    "native_config": model.config.to_dict(),
                    "state_dropout_prob": model.action_head.state_dropout_prob,
                    "module_dropout_values": sorted(
                        {
                            m.p
                            for m in model.modules()
                            if isinstance(m, torch.nn.Dropout)
                        }
                    ),
                },
                "batching": "cross_epoch_full_microbatch",
                "loss": "masked_action_mean_then_full_sequence_mean",
            },
            "data": data["data"],
            "processor": data["processor"],
            "parameters": {
                "total": sum(p.numel() for p in model.parameters()),
                "trainable": sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
            },
            "source": cls._source(cfg.actor.model),
        }

    @staticmethod
    def _check_files(directory: Path, manifest: dict) -> None:
        required = {
            "model_state_dict/full_weights.pt",
            "data.pt",
            "rng.pt",
            "sequence_metadata.json",
            "processor_bundle.json",
            "sequence_progress.pt",
            "dcp_checkpoint/.metadata",
        }
        step = manifest["step"]
        if (
            type(step) is not int
            or step < 0
            or directory.parent.name != f"global_step_{step}"
        ):
            raise ValueError(
                f"Expected global_step_{step} directory, got {directory.parent}"
            )
        members = manifest["files"]
        if not required.issubset(members) or not any(
            name.startswith("dcp_checkpoint/") and name.endswith(".distcp")
            for name in members
        ):
            raise ValueError(
                "Expected model weights, DCP shards and all sequence sidecars"
            )
        for name, size in members.items():
            path = (directory / name).resolve()
            if (
                type(size) is not int
                or size <= 0
                or not path.is_relative_to(directory)
                or not path.is_file()
                or path.stat().st_size != size
            ):
                raise ValueError(f"Incomplete sequence checkpoint member: {name}")

    @classmethod
    def publish(cls, directory: Path, metadata: dict, progress: dict[str, int]) -> None:
        """Publish the completion marker only after every checkpoint member exists."""
        directory = directory.resolve()
        if (directory.parent / "_SUCCESS").exists():
            raise FileExistsError(
                f"Complete sequence checkpoint already exists: {directory.parent}"
            )
        if progress["step"] != progress["optimizer_steps"]:
            raise ValueError(
                f"Sequence optimizer step differs from checkpoint step: {progress}"
            )
        (directory / "sequence_metadata.json").write_text(
            json.dumps(metadata, indent=2)
        )
        (directory / "processor_bundle.json").write_text(
            json.dumps(metadata["processor"], indent=2)
        )
        torch.save(progress, directory / "sequence_progress.pt")
        manifest = {
            "step": progress["step"],
            "files": {
                str(path.relative_to(directory)): path.stat().st_size
                for path in directory.rglob("*")
                if path.is_file()
            },
        }
        cls._check_files(directory, manifest)
        temporary = directory.parent / "_SUCCESS.tmp"
        temporary.write_text(json.dumps(manifest, indent=2))
        temporary.replace(directory.parent / "_SUCCESS")

    @classmethod
    def validate(cls, directory: Path) -> dict:
        """Check completeness and code identity before loading weights for evaluation or resume."""
        directory = directory.resolve()
        manifest = json.loads((directory.parent / "_SUCCESS").read_text())
        cls._check_files(directory, manifest)
        metadata = json.loads((directory / "sequence_metadata.json").read_text())
        if metadata["format"] != cls._FORMAT:
            raise ValueError(
                f"Expected {cls._FORMAT} checkpoint, got {metadata['format']}"
            )
        if (
            json.loads((directory / "processor_bundle.json").read_text())
            != metadata["processor"]
        ):
            raise ValueError("Processor bundle differs from sequence metadata")
        for key, identity in cls._code_identity().items():
            if metadata["source"][key] != identity:
                raise ValueError(f"Sequence implementation changed: {key}")
        return metadata

    @classmethod
    def resume_progress(cls, directory: Path, current: dict) -> dict[str, int]:
        """Verify training protocol and cursor before restoring distributed state."""
        previous = cls.validate(directory)
        current = json.loads(json.dumps(current))
        for key in (
            "world_size",
            "protocol",
            "data",
            "processor",
            "source",
            "parameters",
        ):
            if previous[key] != current[key]:
                raise ValueError(f"Strict sequence resume mismatch: {key}")
        progress = torch.load(directory / "sequence_progress.pt", weights_only=True)
        step = progress["step"]
        if (
            directory.parent.name != f"global_step_{step}"
            or step != progress["optimizer_steps"]
        ):
            raise ValueError(
                f"Checkpoint progress disagrees with completion step: {progress}"
            )
        return progress


class FSDPVlaSftWorker(FSDPSftWorker):
    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)

    @property
    def _sequence_training(self) -> bool:
        return self.cfg.actor.model.get("sequence_training", False)

    def init_worker(self) -> None:
        if self._sequence_training:
            if self.cfg.actor.get("deterministic_training", False):
                workspace = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
                if workspace not in {":4096:8", ":16:8"}:
                    raise ValueError(
                        f"Expected deterministic cuBLAS workspace, got {workspace}"
                    )
                os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1"
                torch.use_deterministic_algorithms(True)
                torch.backends.cudnn.benchmark = False
            torch.set_num_threads(self.cfg.actor.cpu_threads)
            torch.set_float32_matmul_precision("highest")
        # The per-rank stream drives augmentation, noise and time sampling.
        seed_everything(self.cfg.actor.seed + self._rank)
        super().init_worker()
        if self._sequence_training:
            seed_everything(self.cfg.actor.seed + self._rank)

    def model_provider_func(self) -> torch.nn.Module:
        """Initialize recurrent parameters identically on all ranks before sharding."""
        if not self._sequence_training:
            return super().model_provider_func()
        seed_everything(self.cfg.actor.seed)
        model = super().model_provider_func()
        # Hash model assets only once, before recording the resume contract.
        metadata = [
            SequenceCheckpoint.metadata(
                self.cfg, self.data_config, model, self._world_size
            )
            if self._rank == 0
            else None
        ]
        torch.distributed.broadcast_object_list(metadata, src=0)
        self._sequence_metadata = metadata[0]
        return model

    def build_dataloader(self, data_paths: Any, eval_dataset: bool = False):
        model_type = SupportedModel(self.cfg.actor.model.model_type)
        if model_type == SupportedModel.GR00T_N1D7 and self._sequence_training:
            from rlinf.data.datasets.gr00t_n1d7 import (
                build_gr00t_sequence_window_dataloader,
            )

            if eval_dataset or data_paths != self.cfg.data.train_data_paths:
                raise ValueError(
                    "Sequence SFT requires the configured training dataset"
                )
            return build_gr00t_sequence_window_dataloader(
                self.cfg, self._world_size, self._rank
            )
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

    def _require_finite(self, value: torch.Tensor | float, name: str) -> None:
        finite = torch.isfinite(torch.as_tensor(value, device=self.device)).to(
            torch.int32
        )
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN)
        if not finite.item():
            raise FloatingPointError(
                f"Non-finite sequence {name}, optimizer not stepped"
            )

    def _forward_backward_microbatch(
        self, batch: dict[str, Any], is_last_micro_batch: bool
    ) -> dict[str, Any]:
        if not self._sequence_training:
            return super()._forward_backward_microbatch(batch, is_last_micro_batch)
        from rlinf.data.datasets.gr00t_n1d7 import segment_batch, sequence_policy_seeds

        size, length = batch["anchor_valid"].shape
        segment_length = self.cfg.actor.model.tbptt_segment_length
        if size != self.micro_batch_size:
            raise ValueError(
                f"Expected full microbatch {self.micro_batch_size}, got {size}"
            )
        if segment_length <= 0 or length % segment_length:
            raise ValueError(
                f"Expected complete TBPTT segments of {segment_length}, got length {length}"
            )
        use_ttt = self.cfg.actor.model.rl_head_config.use_ttt
        losses, updates = [], []
        memory = None
        scale = 1 / self.gradient_accumulation
        for start in range(0, length, segment_length):
            end = start + segment_length
            data = segment_batch(batch, start, end, self.device)
            if use_ttt:
                data["policy_noise_seed"] = sequence_policy_seeds(
                    batch, start, end, self.cfg.actor.seed, self.device
                )
            # FSDP must enclose both forward and backward in the same sync context.
            with self.before_micro_batch(
                self.model, is_last_micro_batch and end == length
            ):
                with self.amp_context:
                    kwargs = {"memory": memory} if use_ttt else {}
                    output = self.model(
                        forward_type=ForwardType.SFT, data=data, **kwargs
                    )
                loss = output["loss"]
                self._require_finite(loss.detach(), "loss")
                # Each segment already uses the denominator for the full window.
                self.grad_scaler.scale(loss * scale).backward()
            if use_ttt:
                memory = output["memory"].detach()
                updates.append(output["ttt_update_rms"].detach())
            losses.append(loss.detach())
        return {
            "loss": float(torch.stack(losses).double().sum()),
            "valid_anchors": batch["anchor_valid"].sum().item()
            * self.gradient_accumulation,
            "global_batch_size": self.global_batch_size,
            "ttt_update_rms": float(torch.stack(updates).double().mean())
            if updates
            else 0.0,
        }

    def optimizer_step(self) -> tuple[float, list[float]]:
        """Require finite gradients on all ranks before advancing a sequence step."""
        if not self._sequence_training:
            return super().optimizer_step()
        self.grad_scaler.unscale_(self.optimizer)
        norm = self._strategy.clip_grad_norm_(model=self.model)
        self._require_finite(norm, "gradient norm")
        self.grad_scaler.step(self.optimizer)
        self.grad_scaler.update()
        self.optimizer_steps += 1
        return norm, [group["lr"] for group in self.optimizer.param_groups]

    def run_training(self) -> dict[str, float]:
        """Report both the applied and the scheduled learning rate for sequence SFT."""
        if not self._sequence_training:
            return super().run_training()
        self.optimizer.zero_grad(set_to_none=True)
        lr = self.optimizer.param_groups[0]["lr"]
        metrics = super().run_training()
        metrics["next_learning_rate"] = metrics["learning_rate"]
        metrics["learning_rate"] = lr
        return metrics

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
        directory = Path(save_path)
        if self._sequence_training and (directory.parent / "_SUCCESS").exists():
            raise FileExistsError(
                f"Complete sequence checkpoint already exists: {directory.parent}"
            )
        super().save_checkpoint(save_path, step)
        self._save_data_checkpoint(save_path)
        if self._sequence_training:
            if self._rank == 0:
                SequenceCheckpoint.publish(
                    directory,
                    self._sequence_metadata,
                    {
                        "step": step,
                        "optimizer_steps": self.optimizer_steps,
                        "microbatches_consumed": self._data_iter_offset,
                    },
                )
            torch.distributed.barrier()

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
        if self._sequence_training:
            progress = SequenceCheckpoint.resume_progress(
                Path(load_path), self._sequence_metadata
            )
            if (
                progress["microbatches_consumed"]
                != progress["step"] * self.gradient_accumulation
            ):
                raise ValueError(
                    f"Sequence cursor differs from the completed step: {progress}"
                )
        super().load_checkpoint(load_path)
        self._load_data_checkpoint(load_path)
        if self._sequence_training:
            if self.lr_scheduler.last_epoch != progress["step"]:
                raise ValueError(
                    f"Expected scheduler step {progress['step']}, got {self.lr_scheduler.last_epoch}"
                )
            self.optimizer_steps = progress["optimizer_steps"]
            self.global_step = progress["step"]
            self._data_iter_offset = progress["microbatches_consumed"]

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
        if self._sequence_training:
            # Window permutations stream across epochs, including partial final batches.
            if self.cfg.runner.max_epochs > 0 or self.cfg.runner.max_steps <= 0:
                raise ValueError(
                    "Sequence SFT requires max_steps > 0 and max_epochs <= 0"
                )
            samples = self.data_config["data"]["sample_count"]
            return (samples + self.global_batch_size - 1) // self.global_batch_size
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
