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

"""Lazy registration of RLinf's built-in VLA/WAM SFT dataloader builders."""

from __future__ import annotations

from typing import Any

from omegaconf import DictConfig

from rlinf.data.sft.registry import register_sft_dataloader


def _build_openpi(
    cfg: DictConfig,
    world_size: int,
    rank: int,
    data_paths: Any,
    eval_dataset: bool = False,
    dataloader_cfg: DictConfig | None = None,
) -> tuple[Any, Any]:
    del dataloader_cfg
    from rlinf.data.datasets.openpi import build_openpi_sft_dataloader

    return build_openpi_sft_dataloader(cfg, world_size, rank, data_paths, eval_dataset)


def _build_lingbotvla(
    cfg: DictConfig,
    world_size: int,
    rank: int,
    data_paths: Any,
    eval_dataset: bool = False,
    dataloader_cfg: DictConfig | None = None,
) -> tuple[Any, Any]:
    del eval_dataset, dataloader_cfg
    from rlinf.models.embodiment.lingbotvla.sft_builder import (
        build_lingbot_sft_dataloader,
    )

    return build_lingbot_sft_dataloader(cfg, world_size, rank, data_paths)


def _build_lingbotvlav2(
    cfg: DictConfig,
    world_size: int,
    rank: int,
    data_paths: Any,
    eval_dataset: bool = False,
    dataloader_cfg: DictConfig | None = None,
) -> tuple[Any, Any]:
    del dataloader_cfg
    from rlinf.data.datasets.lingbotvlav2 import build_lingbotvlav2_sft_dataloader

    return build_lingbotvlav2_sft_dataloader(
        cfg, world_size, rank, data_paths, eval_dataset
    )


def _build_dreamzero(
    cfg: DictConfig,
    world_size: int,
    rank: int,
    data_paths: Any,
    eval_dataset: bool = False,
    dataloader_cfg: DictConfig | None = None,
) -> tuple[Any, Any]:
    del dataloader_cfg
    from rlinf.data.datasets.dreamzero import build_dreamzero_sft_dataloader

    return build_dreamzero_sft_dataloader(
        cfg, world_size, rank, data_paths, eval_dataset
    )


def _build_cosmos3(
    cfg: DictConfig,
    world_size: int,
    rank: int,
    data_paths: Any,
    eval_dataset: bool = False,
    dataloader_cfg: DictConfig | None = None,
) -> tuple[Any, Any]:
    del world_size, rank, dataloader_cfg
    from rlinf.data.datasets.cosmos3 import build_cosmos3_sft_dataloader

    return build_cosmos3_sft_dataloader(cfg, data_paths, eval_dataset)


def _build_openwam(
    cfg: DictConfig,
    world_size: int,
    rank: int,
    data_paths: Any,
    eval_dataset: bool = False,
    dataloader_cfg: DictConfig | None = None,
) -> tuple[Any, Any]:
    del dataloader_cfg
    from rlinf.data.datasets.openwam import build_openwam_sft_dataloader

    return build_openwam_sft_dataloader(cfg, world_size, rank, data_paths, eval_dataset)


def _build_evo1(
    cfg: DictConfig,
    world_size: int,
    rank: int,
    data_paths: Any,
    eval_dataset: bool = False,
    dataloader_cfg: DictConfig | None = None,
) -> tuple[Any, Any]:
    del eval_dataset, dataloader_cfg
    from rlinf.models.embodiment.evo1.sft_builder import build_evo1_sft_dataloader

    return build_evo1_sft_dataloader(cfg, world_size, rank, data_paths)


def _build_fastwam(
    cfg: DictConfig,
    world_size: int,
    rank: int,
    data_paths: Any,
    eval_dataset: bool = False,
    dataloader_cfg: DictConfig | None = None,
) -> tuple[Any, Any]:
    del dataloader_cfg
    from rlinf.data.datasets.fastwam import build_fastwam_sft_dataloader

    return build_fastwam_sft_dataloader(cfg, world_size, rank, data_paths, eval_dataset)


def _build_cnn_policy(
    cfg: DictConfig,
    world_size: int,
    rank: int,
    data_paths: Any,
    eval_dataset: bool = False,
    dataloader_cfg: DictConfig | None = None,
) -> tuple[Any, Any]:
    del dataloader_cfg
    from rlinf.data.datasets.image_action_chunks import build_cnn_sft_dataloader

    return build_cnn_sft_dataloader(cfg, world_size, rank, data_paths, eval_dataset)


def register_builtin_sft_dataloaders() -> None:
    """Register all built-in VLA/WAM SFT dataloader builders."""
    builtins = {
        "openpi": _build_openpi,
        "lingbotvla": _build_lingbotvla,
        "lingbotvlav2": _build_lingbotvlav2,
        "dreamzero": _build_dreamzero,
        "cosmos3": _build_cosmos3,
        "openwam": _build_openwam,
        "evo1": _build_evo1,
        "fastwam": _build_fastwam,
        "cnn_policy": _build_cnn_policy,
    }
    for loader_name, builder_fn in builtins.items():
        register_sft_dataloader(loader_name, builder_fn, force=True)


register_builtin_sft_dataloaders()
