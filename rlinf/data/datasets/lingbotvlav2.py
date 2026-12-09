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
from contextlib import contextmanager
from itertools import chain
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import yaml
from torchdata.stateful_dataloader import StatefulDataLoader

from rlinf.models.embodiment.lingbotvlav2.utils import (
    read_checkpoint_values,
    read_v2_training_config,
    resolve_image_size,
)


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


def _validate_robot_config(
    robot_names: set[str],
    robot_config_root: str,
    source_root: str,
    robot_config_path: str,
    stats_path: str,
) -> None:
    configured_robot = _resolve_path(robot_config_path, os.getcwd())
    configured_stats = _resolve_path(stats_path, os.getcwd())
    dataset_robots = {
        _resolve_path(f"{name}.yaml", robot_config_root) for name in robot_names
    }
    if configured_robot not in dataset_robots:
        raise ValueError(
            f"lingbotvlav2.robot_config_path resolves to {configured_robot}, "
            f"but the training manifest selects {sorted(dataset_robots)}. "
            "Choose the training mapping for the robot you will evaluate."
        )
    with open(configured_robot, encoding="utf-8") as source:
        dataset_stats = _resolve_path(yaml.safe_load(source)["norm_stats"], source_root)
    if dataset_stats != configured_stats:
        raise ValueError(
            f"V2 SFT uses {dataset_stats} with {configured_robot}, but "
            f"lingbotvlav2.stats_path resolves to {configured_stats}. "
            "Set stats_path to the norm_stats file in the robot mapping."
        )


def build_lingbot_v2_sft_dataset(
    cfg: Any, data_paths: Any, training_config: dict[str, Any]
):
    """Build the V2 dataset with the recipe's auxiliary training inputs."""
    model_cfg = cfg.actor.model
    training_model_config = {**training_config["model"], **training_config["train"]}
    align_params = training_model_config["align_params"]
    if not model_cfg.get("enable_alignment_heads", True):
        align_params = {}
    training_model_config["align_params"] = align_params
    data_config = dict(training_config["data"])
    if align_params:
        use_future_targets = align_params["depth"].get(
            "use_future_depth", False
        ) or align_params.get("use_future_video", False)
        if use_future_targets and not data_config.get("use_future_image", False):
            raise ValueError(
                "Future depth or video alignment requires data.use_future_image=true "
                "in the Official V2 recipe."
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

    lingbotvla_cfg = model_cfg.lingbotvlav2
    config_path = str(Path(lingbotvla_cfg.config_path).expanduser().resolve())
    training_config_path = (
        Path(lingbotvla_cfg.training_config_path).expanduser().resolve()
    )
    training_model_config["tokenizer_path"] = str(model_cfg.tokenizer_path)
    training_model_config["return_image_grid_thw"] = True

    policy_values = read_checkpoint_values(
        model_cfg.model_path, training_config_path, int(model_cfg.num_action_chunks)
    )
    policy_values = {**policy_values, **training_model_config}
    policy_config = build_checkpoint_config(policy_values, model_cfg.tokenizer_path)
    policy_config.n_action_steps = int(model_cfg.num_action_chunks)
    policy_config.num_steps = int(
        getattr(model_cfg, "num_steps", policy_config.num_steps)
    )

    processor = build_processor(training_model_config["tokenizer_path"])
    data_config["robot_config_root"] = _resolve_path(
        data_config["robot_config_root"], config_path
    )
    train_path = _resolve_data_path(data_paths)
    robot_names = {data_config["data_name"]}
    if data_config["data_name"] == "multi":
        from lingbotvla.data.vla_data.multi_vla_dataset import get_all_tasks

        train_path = ",".join(
            _resolve_path(manifest, os.getcwd()) for manifest in train_path.split(",")
        )
        robot_names = set(get_all_tasks(train_path)[0])
    else:
        train_path = _resolve_path(train_path, os.getcwd())
    data_config["train_path"] = train_path
    _validate_robot_config(
        robot_names,
        data_config["robot_config_root"],
        config_path,
        lingbotvla_cfg.robot_config_path,
        lingbotvla_cfg.stats_path,
    )
    data_config["chunk_size"] = int(model_cfg.num_action_chunks)
    data_config["prompt_type"] = data_config.get("prompt_type", "global")
    data_config["img_size"] = resolve_image_size(data_config)
    for key in ("joints", "norm_type"):
        data_config[key] = [
            str(item) if isinstance(item, dict) else item for item in data_config[key]
        ]
    dataset_config = _namespace(data_config)

    # Upstream robot configs resolve norm_stats relative to the project root.
    with _working_directory(config_path):
        dataset = build_vla_dataset(
            dataset_config=dataset_config,
            model_config=_namespace(training_model_config),
            config=policy_config,
            processor=processor,
            use_depth_align=bool(align_params),
        )
    return dataset


class _OfficialMicroBatchLoader(StatefulDataLoader):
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
                "Official V2 SFT resume with data.image_augment enabled requires "
                "data.num_workers=0 from the start of training."
            )
        super().load_state_dict(state_dict)


def build_lingbotvlav2_sft_dataloader(
    cfg: Any,
    world_size: int,
    rank: int,
    data_paths: Any,
    eval_dataset: bool = False,
    device_type: str = "cuda",
) -> tuple[StatefulDataLoader, dict[str, int]]:
    """Build the LingBot-VLA V2 SFT ``StatefulDataLoader`` yielding micro-batches."""
    if eval_dataset:
        raise ValueError("LingBot-VLA V2 SFT expects training data only")

    recipe = read_v2_training_config(cfg.actor.model.lingbotvlav2.training_config_path)
    workers = int(cfg.data.num_workers)
    image_augment = bool(recipe["data"].get("image_augment", False))
    if (
        cfg.get("runner", {}).get("resume_dir") is not None
        and image_augment
        and workers
    ):
        raise ValueError(
            "Official V2 SFT resume with data.image_augment enabled requires "
            "data.num_workers=0 from the start of training."
        )

    from lingbotvla.data import (
        CollatePipeline,
        MakeMicroBatchCollator,
        VLADataCollatorWithPacking,
    )
    from lingbotvla.distributed.parallel_state import init_parallel_state
    from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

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
        image_augment=image_augment,
    )
    return loader, {"num_samples": len(dataset)}
