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

"""SFT dataloader for LingBot-VLA 2.0."""

from __future__ import annotations

import os
import random
from contextlib import contextmanager
from itertools import chain, islice
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import torch
from torchdata.stateful_dataloader import StatefulDataLoader
from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

from rlinf.models import resolve_model_path
from rlinf.models.embodiment.lingbotvlav2.utils import (
    init_vla_parallel_state,
    load_training_config,
    read_checkpoint_metadata,
    resolve_image_size,
)


def _seed_worker(_worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _to_namespace(value: Any) -> Any:
    if isinstance(value, dict):
        return SimpleNamespace(
            **{key: _to_namespace(item) for key, item in value.items()}
        )
    if isinstance(value, list):
        return [_to_namespace(item) for item in value]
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


def build_lingbotvlav2_sft_dataset(
    cfg: Any,
    data_paths: Any,
    training_config: dict[str, Any],
):
    """Build the LingBot-VLA V2 SFT dataset with auxiliary alignment inputs."""
    model_cfg = cfg.actor.model
    merged_model_cfg = {**training_config["model"], **training_config["train"]}
    align_params = merged_model_cfg["align_params"]
    if not model_cfg.get("enable_alignment_heads", True):
        align_params = {}
    merged_model_cfg["align_params"] = align_params
    data_config = dict(training_config["data"])
    if align_params:
        depth_cfg = align_params.get("depth") or {}
        use_future_targets = depth_cfg.get(
            "use_future_depth", False
        ) or align_params.get("use_future_video", False)
        if use_future_targets and not data_config.get("use_future_image", False):
            raise ValueError(
                "Future depth or video alignment requires data.use_future_image=true "
                "in training_config_path."
            )
    else:
        data_config["use_future_image"] = False

    from lingbotvla.checkpoint_metadata import build_checkpoint_config
    from lingbotvla.data import build_vla_dataset
    from lingbotvla.models import build_processor
    from lingbotvla.models.vla.lingbot_vla.qwen3vl_in_vla import (
        apply_lingbot_qwen3_vl_patch,
    )

    apply_lingbot_qwen3_vl_patch()

    lingbotvlav2_cfg = model_cfg.lingbotvlav2
    if not lingbotvlav2_cfg.get("config_path"):
        raise ValueError(
            "LingBot-VLA V2 SFT requires a non-empty actor.model.lingbotvlav2.config_path."
        )
    if not lingbotvlav2_cfg.get("training_config_path"):
        raise ValueError(
            "LingBot-VLA V2 SFT requires a non-empty actor.model.lingbotvlav2.training_config_path."
        )
    config_path = str(Path(lingbotvlav2_cfg.config_path).expanduser().resolve())
    training_config_path = (
        Path(lingbotvlav2_cfg.training_config_path).expanduser().resolve()
    )
    merged_model_cfg["tokenizer_path"] = str(model_cfg.tokenizer_path)
    merged_model_cfg["return_image_grid_thw"] = True

    model_path = resolve_model_path(str(model_cfg.model_path))
    checkpoint_meta = read_checkpoint_metadata(
        model_path, training_config_path, int(model_cfg.num_action_chunks)
    )
    policy_config = build_checkpoint_config(
        {**checkpoint_meta, **merged_model_cfg}, model_cfg.tokenizer_path
    )
    policy_config.n_action_steps = int(model_cfg.num_action_chunks)

    processor = build_processor(merged_model_cfg["tokenizer_path"])
    if lingbotvlav2_cfg.get("robot_config_root"):
        data_config["robot_config_root"] = _resolve_path(
            lingbotvlav2_cfg.robot_config_root, os.getcwd()
        )
    else:
        data_config["robot_config_root"] = _resolve_path(
            data_config["robot_config_root"], config_path
        )
    if lingbotvlav2_cfg.get("data_name"):
        data_config["data_name"] = str(lingbotvlav2_cfg.data_name)
    train_path = _resolve_data_path(data_paths)
    if data_config["data_name"] == "multi":
        train_path = ",".join(
            _resolve_path(manifest, os.getcwd()) for manifest in train_path.split(",")
        )
    else:
        train_path = _resolve_path(train_path, os.getcwd())
    data_config["train_path"] = train_path
    data_config["chunk_size"] = int(model_cfg.num_action_chunks)
    data_config["prompt_type"] = data_config.get("prompt_type", "global")
    data_config["img_size"] = resolve_image_size(data_config)
    for key in ("joints", "norm_type"):
        data_config[key] = [
            str(item) if isinstance(item, dict) else item for item in data_config[key]
        ]
    dataset_config = _to_namespace(data_config)

    # Upstream robot configs resolve norm_stats relative to the project root.
    with _working_directory(config_path):
        dataset = build_vla_dataset(
            dataset_config=dataset_config,
            model_config=_to_namespace(merged_model_cfg),
            config=policy_config,
            processor=processor,
            use_depth_align=bool(align_params),
        )
    return dataset


class _StepAlignedDistributedSampler(StatefulDistributedSampler):
    """Truncate each epoch to full per-rank steps for micro-batch workers."""

    def __init__(self, *args: Any, step_batch_size: int, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._step_batch_size = int(step_batch_size)

    def __len__(self) -> int:
        return (self.num_samples // self._step_batch_size) * self._step_batch_size

    def __iter__(self) -> Iterator[int]:
        limit = len(self)
        self.yielded = 0
        if self.next_yielded is not None:
            self.yielded = self.next_yielded
            self.next_yielded = None
        if self.yielded >= limit:
            return
        base_iter = torch.utils.data.distributed.DistributedSampler.__iter__(self)
        for idx in islice(base_iter, self.yielded, limit):
            self.yielded += 1
            yield idx


class _MicroBatchDataLoader(StatefulDataLoader):
    def __init__(self, *args: Any, image_augment: bool = False, **kwargs: Any) -> None:
        self._image_augment = bool(image_augment)
        super().__init__(*args, **kwargs)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        # Create the native iterator before checkpoint restore resets the RNG.
        return chain.from_iterable(super().__iter__())

    def __len__(self) -> int:
        return super().__len__() * self.collate_fn.num_micro_batch

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if self._image_augment and self.num_workers:
            raise ValueError(
                "LingBot-VLA V2 SFT resume with data.image_augment enabled requires "
                "data.num_workers=0 from the start of training."
            )
        super().load_state_dict(state_dict)


def build_lingbotvlav2_sft_dataloader(
    cfg: Any,
    world_size: int,
    rank: int,
    data_paths: Any,
    eval_dataset: bool = False,
) -> tuple[StatefulDataLoader, dict[str, int]]:
    """Build the LingBot-VLA V2 SFT ``StatefulDataLoader`` yielding micro-batches."""
    if eval_dataset:
        raise ValueError("LingBot-VLA V2 SFT expects training data only")

    training_config_path = cfg.actor.model.lingbotvlav2.get("training_config_path")
    if not training_config_path:
        raise ValueError(
            "LingBot-VLA V2 SFT requires a non-empty actor.model.lingbotvlav2.training_config_path."
        )
    training_config = load_training_config(training_config_path)
    num_workers = int(cfg.data.num_workers)
    image_augment = bool(training_config["data"].get("image_augment", False))
    if (
        cfg.get("runner", {}).get("resume_dir") is not None
        and image_augment
        and num_workers
    ):
        raise ValueError(
            "LingBot-VLA V2 SFT resume with data.image_augment enabled requires "
            "data.num_workers=0 from the start of training."
        )

    from lingbotvla.data import (
        CollatePipeline,
        MakeMicroBatchCollator,
        VLADataCollatorWithPacking,
    )

    init_vla_parallel_state(world_size=world_size)
    dataset = build_lingbotvlav2_sft_dataset(cfg, data_paths, training_config)
    if len(dataset) < cfg.actor.global_batch_size:
        raise ValueError(
            f"LingBot-VLA V2 SFT requires at least {cfg.actor.global_batch_size} "
            f"samples for one update, got {len(dataset)}"
        )

    local_batch_size = cfg.actor.global_batch_size // world_size
    num_micro_batch = local_batch_size // cfg.actor.micro_batch_size
    if num_workers > 0 and num_micro_batch > 1:
        sampler: StatefulDistributedSampler = _StepAlignedDistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=cfg.actor.seed,
            step_batch_size=local_batch_size,
        )
        loader_batch_size = int(cfg.actor.micro_batch_size)
        collator_micro_batches = 1
    else:
        sampler = StatefulDistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=cfg.actor.seed,
        )
        loader_batch_size = local_batch_size
        collator_micro_batches = num_micro_batch

    generator = torch.Generator()
    generator.manual_seed(int(cfg.actor.seed) + int(rank))
    loader = _MicroBatchDataLoader(
        dataset,
        batch_size=loader_batch_size,
        sampler=sampler,
        collate_fn=MakeMicroBatchCollator(
            num_micro_batch=collator_micro_batches,
            internal_data_collator=CollatePipeline([VLADataCollatorWithPacking()]),
        ),
        num_workers=num_workers,
        drop_last=True,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=(
            training_config["data"].get("prefetch_factor", 4) if num_workers else None
        ),
        worker_init_fn=_seed_worker if num_workers else None,
        generator=generator,
        image_augment=image_augment,
    )
    return loader, {"num_samples": len(dataset)}
