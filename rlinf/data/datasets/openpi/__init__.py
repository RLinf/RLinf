# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from typing import Any, Callable, NamedTuple

SftDataLoaderBuilder = Callable[..., tuple[Any, Any]]


class LiberoSftOptions(NamedTuple):
    """Process-local optimizations for the two-camera LIBERO training recipe."""

    worker_tensor_collate: bool = False
    freeze_gc: bool = False


def libero_sft_options(cfg: Any) -> LiberoSftOptions:
    """Read the opt-in training switches without changing other model recipes."""
    model = cfg.actor.model
    if model.get("model_type") != "openpi":
        return LiberoSftOptions()
    options = model.openpi
    collate = options.get("sft_worker_tensor_collate", False)
    freeze = options.get("sft_freeze_gc", False)
    if not isinstance(collate, bool) or not isinstance(freeze, bool):
        raise ValueError(
            "openpi.sft_worker_tensor_collate and sft_freeze_gc must be booleans, "
            f"got {collate!r} and {freeze!r}."
        )
    if not (collate or freeze):
        return LiberoSftOptions()
    if (
        options.get("config_name") != "pi05_libero"
        or not model.get("pi05", True)
        or model.get("envs")
        or options.get("task") != "sft"
        or options.get("num_images_in_input") != 2
        or options.get("use_rlt", False)
        or options.get("short_memory", False)
        or cfg.data.get("short_memory") is not None
    ):
        raise ValueError(
            "sft_worker_tensor_collate and sft_freeze_gc require a single "
            "two-camera pi05_libero SFT dataset without short_memory or RLT. "
            f"Got config_name={options.get('config_name')!r}, task={options.get('task')!r}."
        )
    return LiberoSftOptions(collate, freeze)


def _load_behavior_sft_dataloader() -> SftDataLoaderBuilder:
    from rlinf.data.datasets.openpi.behavior import (
        build_behavior_sft_dataloader,
    )

    return build_behavior_sft_dataloader


def _load_dual_franka_sft_dataloader() -> SftDataLoaderBuilder:
    from rlinf.data.datasets.openpi.dual_franka import (
        build_dual_franka_sft_dataloader,
    )

    return build_dual_franka_sft_dataloader


def _load_official_openpi_sft_dataloader() -> SftDataLoaderBuilder:
    from rlinf.data.datasets.openpi.official_sft_data_loader import (
        build_official_openpi_sft_dataloader,
    )

    return build_official_openpi_sft_dataloader


# Dedicated loaders first; unmatched LeRobot configs (LIBERO, realworld,
# custom, ManiSkill, RoboTwin, …) use the official OpenPI map-style loader.
_SFT_DATALOADER_BUILDERS = {
    "behavior": _load_behavior_sft_dataloader,
    "dualfranka": _load_dual_franka_sft_dataloader,
    "official": _load_official_openpi_sft_dataloader,
}

_DEDICATED_ENVS = ("behavior", "dualfranka")


def _resolve_env(config_name: str) -> str:
    """Pick a dedicated loader from ``config_name``, else the official LeRobot path."""
    for env_type in _DEDICATED_ENVS:
        if env_type in config_name:
            return env_type
    return "official"


def build_openpi_sft_dataloader(
    cfg: Any,
    world_size: int,
    rank: int,
    data_paths: Any,
    eval_dataset: bool = False,
) -> tuple[Any, Any]:
    """Build the environment-specific openpi SFT dataloader."""
    # Keep the same resumable loader for history and current-frame training.
    if cfg.data.get("short_memory") is not None:
        from rlinf.data.datasets.openpi.short_memory import build_dataloader

        return build_dataloader(cfg, world_size, rank, data_paths, eval_dataset)

    if bool(cfg.actor.model.openpi.get("use_rlt", False)):
        return _load_official_openpi_sft_dataloader()(
            cfg, world_size, rank, data_paths, eval_dataset
        )

    env_type = _resolve_env(str(cfg.actor.model.openpi.config_name))
    builder = _SFT_DATALOADER_BUILDERS[env_type]()
    return builder(cfg, world_size, rank, data_paths, eval_dataset)


def build_official_openpi_sft_dataloader(
    cfg: Any,
    world_size: int,
    rank: int,
    data_paths: Any,
    eval_dataset: bool = False,
) -> tuple[Any, Any]:
    """Build the official OpenPI SFT loader (RoboTwin / RLT / LeRobot)."""
    return _load_official_openpi_sft_dataloader()(
        cfg, world_size, rank, data_paths, eval_dataset
    )


def get_official_openpi_sft_num_batches(data_loader: Any) -> int:
    """Return the batch count of an official OpenPI SFT loader."""
    from rlinf.data.datasets.openpi.official_sft_data_loader import (
        get_official_openpi_sft_num_batches as _get_num_batches,
    )

    return _get_num_batches(data_loader)


def is_official_openpi_sft_dataloader(data_loader: Any) -> bool:
    """Return whether the loader was created by the official OpenPI path."""
    from rlinf.data.datasets.openpi.official_sft_data_loader import (
        is_official_openpi_sft_dataloader as _is_official,
    )

    return _is_official(data_loader)


__all__ = [
    "LiberoSftOptions",
    "libero_sft_options",
    "build_official_openpi_sft_dataloader",
    "build_openpi_sft_dataloader",
    "get_official_openpi_sft_num_batches",
    "is_official_openpi_sft_dataloader",
]
