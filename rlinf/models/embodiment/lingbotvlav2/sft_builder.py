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
from contextlib import contextmanager
from itertools import chain
from logging import Logger
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import torch
from omegaconf import DictConfig
from torch import nn
from torch.distributed import ProcessGroup
from torch.distributed.device_mesh import DeviceMesh
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchdata.stateful_dataloader import StatefulDataLoader

from rlinf.hybrid_engines.fsdp.strategy.fsdp2 import FSDP2Strategy
from rlinf.models.embodiment.lingbotvlav2.utils import (
    read_checkpoint_values,
    read_v2_training_config,
    resolve_image_size,
)
from rlinf.utils.utils import seed_everything


def _namespace(value: Any) -> Any:
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_namespace(item) for item in value]
    return value


@contextmanager
def _working_directory(path: str) -> Iterator[None]:
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _resolve_data_path(data_paths: Any) -> str:
    if isinstance(data_paths, str):
        return data_paths
    if len(data_paths) != 1:
        raise ValueError(
            "LingBot-VLA V2 SFT expects one LeRobot dataset path or one "
            "upstream multi-dataset manifest."
        )
    return str(data_paths[0])


def _resolve_path(path: str | Path, base_dir: str | Path) -> str:
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = Path(base_dir) / path
    return str(path.resolve())


def build_lingbot_v2_sft_dataset(
    cfg: Any, data_paths: Any, training_config: dict[str, Any]
):
    """Build the V2 dataset with the recipe's auxiliary training inputs."""

    from lingbotvla.checkpoint_metadata import build_checkpoint_config
    from lingbotvla.data import build_vla_dataset
    from lingbotvla.models import build_processor
    from lingbotvla.models.vla.lingbot_vla.qwen3vl_in_vla import (
        apply_lingbot_qwen3_vl_patch,
    )

    apply_lingbot_qwen3_vl_patch()

    model_cfg = cfg.actor.model
    lingbotvla_cfg = model_cfg.lingbotvlav2
    config_path = str(Path(lingbotvla_cfg.config_path).expanduser().resolve())
    training_config_path = (
        Path(lingbotvla_cfg.training_config_path).expanduser().resolve()
    )
    training_model_config = {**training_config["model"], **training_config["train"]}
    official = getattr(model_cfg, "trainability_source", "rlinf") == "official"
    use_depth_align = official and bool(model_cfg.enable_alignment_heads)
    if not use_depth_align:
        training_model_config["align_params"] = {}
    training_model_config["attention_implementation"] = (
        lingbotvla_cfg.attention_implementation
    )
    training_model_config["tokenizer_path"] = str(model_cfg.tokenizer_path)
    training_model_config["return_image_grid_thw"] = True

    policy_values = read_checkpoint_values(
        model_cfg.model_path, training_config_path, int(model_cfg.num_action_chunks)
    )
    if official:
        policy_values = {**policy_values, **training_model_config}
    policy_config = build_checkpoint_config(policy_values, model_cfg.tokenizer_path)
    policy_config.n_action_steps = int(model_cfg.num_action_chunks)
    policy_config.num_steps = int(
        getattr(model_cfg, "num_steps", policy_config.num_steps)
    )
    policy_config.attention_implementation = lingbotvla_cfg.attention_implementation

    processor = build_processor(training_model_config["tokenizer_path"])
    data_config = dict(training_config["data"])
    data_config["train_path"] = _resolve_path(
        _resolve_data_path(data_paths), os.getcwd()
    )
    data_config["robot_config_root"] = _resolve_path(
        getattr(
            lingbotvla_cfg,
            "robot_config_root",
            os.path.join(config_path, "configs/robot_configs"),
        ),
        config_path,
    )
    data_config["data_name"] = getattr(
        lingbotvla_cfg, "data_name", data_config.get("data_name", "robotwin")
    )
    data_config["chunk_size"] = int(model_cfg.num_action_chunks)
    data_config["prompt_type"] = data_config.get("prompt_type", "global")
    data_config["img_size"] = resolve_image_size(data_config)
    for key in ("joints", "norm_type"):
        data_config[key] = [
            str(item) if isinstance(item, dict) else item for item in data_config[key]
        ]
    if not use_depth_align:
        data_config["use_future_image"] = False
    dataset_config = _namespace(data_config)

    # Upstream robot configs resolve norm_stats relative to the project root.
    with _working_directory(config_path):
        dataset = build_vla_dataset(
            dataset_config=dataset_config,
            model_config=_namespace(training_model_config),
            config=policy_config,
            processor=processor,
            use_depth_align=use_depth_align,
        )
    return dataset


def build_lingbot_v2_sft_dataloader(
    cfg: Any, world_size: int, global_rank: int, data_paths: Any
) -> tuple[DataLoader, dict[str, int]]:
    """Build the V2 micro-batch loader for the shared VLA SFT worker."""
    from lingbotvla.data import (
        CollatePipeline,
        MakeMicroBatchCollator,
        UnpackDataCollator,
        VLADataCollatorWithPacking,
    )

    training_config = read_v2_training_config(
        cfg.actor.model.lingbotvlav2.training_config_path
    )
    dataset = build_lingbot_v2_sft_dataset(cfg, data_paths, training_config)
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=global_rank,
        shuffle=True,
    )
    num_workers = int(
        cfg.data.get("num_workers", training_config["data"].get("num_workers", 4))
    )
    data_loader = DataLoader(
        dataset,
        batch_size=cfg.actor.micro_batch_size,
        sampler=sampler,
        collate_fn=CollatePipeline(
            [
                MakeMicroBatchCollator(
                    num_micro_batch=1,
                    internal_data_collator=VLADataCollatorWithPacking(),
                ),
                UnpackDataCollator(),
            ]
        ),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )
    if len(data_loader) == 0:
        raise ValueError(
            f"V2 SFT requires at least {cfg.actor.micro_batch_size} samples per "
            f"rank for one micro-batch, got {len(sampler)} from {len(dataset)} samples"
        )
    return data_loader, {"num_samples": len(dataset)}


class _OfficialMicroBatchLoader(StatefulDataLoader):
    def __iter__(self) -> Iterator[dict[str, Any]]:
        # Create the native iterator before checkpoint restore resets the RNG.
        return chain.from_iterable(super().__iter__())

    def __len__(self) -> int:
        return super().__len__() * self.collate_fn.num_micro_batch


def build_official_sft_dataloader(
    cfg: Any,
    world_size: int,
    rank: int,
    data_paths: Any,
    recipe: dict[str, Any],
    device_type: str,
) -> tuple[StatefulDataLoader, dict[str, int]]:
    """Expose the upstream collated micro-batches to the shared SFT loop."""
    from lingbotvla.data import (
        CollatePipeline,
        MakeMicroBatchCollator,
        VLADataCollatorWithPacking,
    )
    from lingbotvla.distributed.parallel_state import init_parallel_state
    from lingbotvla.utils.helper import set_seed
    from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

    set_seed(cfg.actor.seed)
    init_parallel_state(
        dp_size=world_size,
        dp_shard_size=world_size,
        dp_mode="fsdp2",
        device_type=device_type,
    )
    dataset = build_lingbot_v2_sft_dataset(cfg, data_paths, recipe)
    if len(dataset) < cfg.actor.global_batch_size:
        raise ValueError(
            f"V2 SFT requires at least {cfg.actor.global_batch_size} samples "
            f"for one update, got {len(dataset)}"
        )
    local_batch = cfg.actor.global_batch_size // world_size
    sampler = StatefulDistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=cfg.actor.seed
    )
    workers = int(cfg.data.num_workers)
    loader = _OfficialMicroBatchLoader(
        dataset,
        batch_size=local_batch,
        sampler=sampler,
        collate_fn=MakeMicroBatchCollator(
            num_micro_batch=local_batch // cfg.actor.micro_batch_size,
            internal_data_collator=CollatePipeline([VLADataCollatorWithPacking()]),
        ),
        num_workers=workers,
        drop_last=True,
        pin_memory=True,
        prefetch_factor=recipe["data"].get("prefetch_factor", 4) if workers else None,
    )
    return loader, {"num_samples": len(dataset)}


class V2OfficialFSDP2Strategy(FSDP2Strategy):
    """Wrap the native V2 policy with its upstream FSDP2 ownership boundaries."""

    def wrap_model(self, model: nn.Module, device_mesh: DeviceMesh) -> nn.Module:
        """Wrap the policy and its RLinf adapter on the supplied device mesh."""
        from lingbotvla.distributed.torch_parallelize import build_parallelize_model

        from rlinf.hybrid_engines.fsdp import fully_shard

        recipe = read_v2_training_config(
            self.cfg.model.lingbotvlav2.training_config_path
        )
        train = recipe["train"]
        native = model.vla_model
        native = build_parallelize_model(
            native,
            enable_full_shard=train["enable_full_shard"],
            enable_mixed_precision=train.get("enable_mixed_precision", True),
            enable_fp32=train["enable_fp32"],
            enable_gradient_checkpointing=train["enable_gradient_checkpointing"],
            basic_modules=native._no_split_modules,
            enable_reentrant=train.get("enable_reentrant", False),
            enable_forward_prefetch=train.get("enable_forward_prefetch", False),
            fsdp_llm_blocks=False,
            ignore_norm=False,
            use_depth_align=bool(train["align_params"]),
            split_fused_experts_from_decoder_fsdp=train.get(
                "split_fused_experts_from_decoder_fsdp", False
            ),
            vlm_fsdp=train["vlm_fsdp"],
            use_future_image=recipe["data"]["use_future_image"],
        )
        if train["use_compile"]:
            native = torch.compile(native)
        model.vla_model = native
        return fully_shard(model, mesh=device_mesh, reshard_after_forward=False)

    @classmethod
    def save_checkpoint(
        cls,
        model: nn.Module,
        optimizers: Optimizer,
        lr_schedulers: LRScheduler,
        save_path: str,
        **kwargs: Any,
    ) -> None:
        """Save the individual optimizers held by the Muon wrapper."""
        super().save_checkpoint(
            model, optimizers.optimizers, lr_schedulers, save_path, **kwargs
        )

    @classmethod
    def load_checkpoint(
        cls,
        model: nn.Module,
        optimizers: Optimizer,
        lr_schedulers: LRScheduler,
        load_path: str,
        **kwargs: Any,
    ) -> None:
        """Restore the individual optimizers held by the Muon wrapper."""
        super().load_checkpoint(
            model, optimizers.optimizers, lr_schedulers, load_path, **kwargs
        )


class V2SftTeachers:
    """Build the frozen teachers and prepare targets for the V2 policy."""

    def __init__(self, recipe: dict[str, Any]):
        self.align = recipe["train"]["align_params"]
        if self.align:
            from lingbotvla.models.vla.vision_models.module_utils import (
                build_depth_model,
                build_video_model,
            )

            self.depth_models = build_depth_model(self.align)
            if recipe["train"]["use_compile"]:
                self.depth_models = tuple(torch.compile(m) for m in self.depth_models)
            if self.align.get("use_future_video", False):
                self.video_teacher = build_video_model(self.align["video"])

    def add_targets(
        self, batch: dict[str, Any], device: torch.device, device_type: str
    ) -> dict[str, Any]:
        """Return the batch with the targets requested by the recipe."""
        if self.align:
            from lingbotvla.models.vla.vision_models.module_utils import (
                get_depth_target,
                get_video_target,
            )

            batch = dict(batch)
            current = batch.pop("pil_images").to(device)
            future = batch.pop("future_pil_images").to(device)
            fps = batch.pop("future_video_effective_fps", None)
            if isinstance(fps, torch.Tensor):
                fps = fps.to(device)
            with (
                torch.no_grad(),
                torch.autocast(device_type, dtype=torch.bfloat16),
            ):
                batch["depth_targets"], _ = get_depth_target(
                    self.align["depth"]["model_type"], self.depth_models, current
                )
                if self.align["depth"].get("use_future_depth", False):
                    batch["future_depth_targets"], _ = get_depth_target(
                        self.align["depth"]["model_type"], self.depth_models, future
                    )
                if self.align.get("use_future_video", False):
                    video = get_video_target(
                        self.video_teacher,
                        current,
                        future,
                        self.align["video"],
                        effective_fps=fps,
                    )
                    if isinstance(video, dict):
                        batch["future_video_targets"] = video["patch"]
                        batch["future_video_cls_targets"] = video.get("cls")
                        batch["future_video_current_patch"] = video.get("current_patch")
                    elif isinstance(video, tuple):
                        (
                            batch["future_video_targets"],
                            batch["future_video_cls_targets"],
                        ) = video
                    else:
                        batch["future_video_targets"] = video
        return batch


def build_official_sft_optimizer(model: nn.Module, train: dict[str, Any]) -> Optimizer:
    """Construct upstream Muon and attach its MoE load hook."""
    from lingbotvla.models.vla.lingbot_vla.moe_load_balance import (
        build_moe_load_balance_hook,
    )
    from lingbotvla.optim import build_muon_optimizer

    if train["optimizer"] != "muon":
        raise ValueError(f"V2 SFT requires Muon, got {train['optimizer']!r}")
    optimizer = build_muon_optimizer(
        model,
        SimpleNamespace(**train),
        lr=train["lr"],
        weight_decay=train.get("weight_decay", 0),
    )
    if train["use_moe"]:
        optimizer.register_step_pre_hook(
            build_moe_load_balance_hook(
                model,
                coeff=train["bias_update_speed"],
                bias_centering=train.get("bias_centering", False),
                update_interval=train.get("bias_update_interval", 1),
            )
        )
    return optimizer


def build_official_sft_scheduler(
    optimizer: Optimizer, train: dict[str, Any], total_steps: int
) -> LRScheduler:
    """Construct the upstream update-based schedule."""
    from lingbotvla.optim import build_lr_scheduler

    return build_lr_scheduler(
        optimizer,
        train_steps=total_steps,
        lr=train["lr"],
        lr_min=train["lr_min"],
        lr_start=train.get("lr_start", 0),
        lr_decay_style=train["lr_decay_style"],
        lr_warmup_ratio=train.get("lr_warmup_ratio", 0),
        lr_decay_ratio=train.get("lr_decay_ratio", 1),
    )


class LingbotV2SftRecipe:
    """Provide the V2 training components to the shared VLA SFT worker."""

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.official = None
        model_cfg = cfg.actor.model
        if model_cfg.get("trainability_source") == "official":
            self.official = read_v2_training_config(
                model_cfg.lingbotvlav2.training_config_path
            )

    def build_dataloader(
        self,
        world_size: int,
        rank: int,
        data_paths: Any,
        eval_dataset: bool,
        device_type: str,
    ) -> tuple[DataLoader, dict[str, int]]:
        """Build the loader for the selected training recipe."""
        if eval_dataset:
            raise ValueError("LingBot-VLA V2 SFT expects training data only")
        if self.official is None:
            return build_lingbot_v2_sft_dataloader(
                self.cfg, world_size, rank, data_paths
            )
        return build_official_sft_dataloader(
            self.cfg, world_size, rank, data_paths, self.official, device_type
        )

    def build_strategy(
        self,
        cfg: DictConfig,
        world_size: int,
        dp_group: ProcessGroup,
        logger: Logger,
    ) -> V2OfficialFSDP2Strategy | None:
        """Select upstream sharding for the Official recipe."""
        if self.official is not None:
            return V2OfficialFSDP2Strategy(cfg, world_size, dp_group, logger)
        return None

    def seed_worker(self, rank: int) -> None:
        """Seed the fallback path per rank. The Official loader seeds itself."""
        if self.official is None:
            seed_everything(self.cfg.actor.seed + rank)

    def init_batch_processor(self) -> None:
        """Construct the teachers after policy construction."""
        if self.official is not None:
            self.teachers = V2SftTeachers(self.official)

    def prepare_batch(
        self,
        batch: dict[str, Any],
        device: torch.device,
        device_type: str,
    ) -> dict[str, Any]:
        """Add teacher targets before the policy forward."""
        if self.official is not None:
            return self.teachers.add_targets(batch, device, device_type)
        return batch

    def build_optimizer(self, model: nn.Module) -> Optimizer | None:
        """Build upstream Muon for the Official recipe."""
        if self.official is not None:
            return build_official_sft_optimizer(model, self.official["train"])
        return None

    def build_lr_scheduler(
        self,
        optimizer: Optimizer,
        optim_config: DictConfig,
        last_epoch: int,
    ) -> LRScheduler | None:
        """Build the upstream learning-rate schedule for the Official recipe."""
        if self.official is None:
            return None
        if last_epoch != -1:
            raise ValueError("Resume the V2 scheduler through its checkpoint state")
        return build_official_sft_scheduler(
            optimizer, self.official["train"], int(optim_config.total_training_steps)
        )

    def validate_checkpoint(
        self, data_loader: object, load_path: str | None = None
    ) -> None:
        """Require resumable sample and RNG streams for the Official recipe."""
        if self.official is None:
            return
        if not isinstance(data_loader, StatefulDataLoader):
            raise TypeError(
                "Official V2 SFT checkpointing requires a StatefulDataLoader, "
                f"got {type(data_loader).__name__}"
            )
        if load_path is not None:
            for name in ("data.pt", "rng.pt"):
                path = Path(load_path) / name
                if not path.is_file():
                    raise FileNotFoundError(f"V2 SFT resume requires {path}")
