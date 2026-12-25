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

"""Adapters for the official OpenPI PyTorch SFT data loader."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from functools import partial
from typing import Any

from omegaconf import OmegaConf

from rlinf.data.datasets.openpi import libero_sft_options
from rlinf.data.storage.lerobot import resolve_lerobot_repo_id
from rlinf.models.embodiment.openpi.transforms.pipeline import (
    apply_openpi_model_overrides,
    extract_openpi_model_overrides,
    norm_stats_path_from_data_kwargs,
    select_openpi_norm_stats,
)


def _to_tensor_tree(obj: Any) -> Any:
    import torch

    if isinstance(obj, dict):
        return {k: _to_tensor_tree(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_to_tensor_tree(v) for v in obj)
    if isinstance(obj, list):
        return [_to_tensor_tree(v) for v in obj]
    return torch.as_tensor(obj)


def _share_tensors(value: Any) -> Any:
    import torch

    if isinstance(value, dict):
        return {key: _share_tensors(item) for key, item in value.items()}
    if value is None:
        return None
    # OpenPI permutes NHWC pixels to NCHW with channels-last strides.
    if value.ndim == 4 and value.is_contiguous(memory_format=torch.channels_last):
        return value.share_memory_()
    return value.contiguous().share_memory_()


def _collate_shared_batch(
    collate_fn: Callable, items: list[Any]
) -> tuple[dict[str, Any], Any]:
    """Run OpenPI's original collation and normalization in the loader worker."""
    from openpi.models.model import Observation

    batch = _to_tensor_tree(collate_fn(items))
    obs = Observation.from_dict(batch)
    # Observation.to_dict() deep-copies every tensor via dataclasses.asdict.
    fields = {field.name: getattr(obs, field.name) for field in dataclasses.fields(obs)}
    return _share_tensors(fields), _share_tensors(batch["actions"])


class _EpochAwareOpenPIDataLoader:
    """Wrap OpenPI's PyTorch DataLoader so multi-GPU epochs advance ``DistributedSampler``.

    Upstream ``openpi.training.data_loader.TorchDataLoader.__iter__`` loops over
    ``self._data_loader`` infinitely without ever calling ``sampler.set_epoch()``,
    causing multi-GPU training to repeat epoch 0's permutation on every epoch.
    Yielding one epoch per ``__iter__`` lets ``FSDPSftWorker`` advance
    ``_data_epoch`` and invoke ``forward_set_epoch`` cleanly.
    """

    def __init__(
        self, openpi_data_loader: Any, *, worker_tensor_collate: bool = False
    ) -> None:
        self._wrapped = openpi_data_loader
        self._data_loader = getattr(openpi_data_loader, "_data_loader", None)
        self._torch_loader = getattr(
            self._data_loader, "_data_loader", None
        ) or getattr(self._data_loader, "torch_loader", None)

        self._worker_tensor_collate = worker_tensor_collate
        if worker_tensor_collate:
            loader = self._torch_loader
            if loader is None or loader.num_workers < 1:
                raise ValueError(
                    "sft_worker_tensor_collate requires an OpenPI PyTorch loader "
                    "with data.num_workers > 0."
                )
            loader.collate_fn = partial(_collate_shared_batch, loader.collate_fn)

    @property
    def sampler(self) -> Any:
        return getattr(self._torch_loader, "sampler", None)

    @property
    def dataset(self) -> Any:
        return getattr(self._torch_loader, "dataset", None)

    def data_config(self) -> Any:
        return self._wrapped.data_config()

    def set_epoch(self, epoch: int) -> None:
        if self.sampler is not None and hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(epoch)

    def __len__(self) -> int:
        if self._torch_loader is None:
            raise TypeError(
                "Wrapped OpenPI dataloader does not expose an inner torch DataLoader."
            )
        return len(self._torch_loader)

    def __iter__(self):
        if self._torch_loader is None:
            yield from self._wrapped
            return
        if self._worker_tensor_collate:
            from rlinf.models.embodiment.openpi.modules.model import Observation

            for fields, actions in self._torch_loader:
                yield Observation(**fields), actions
            return

        import openpi.models.model as openpi_model

        for batch in self._torch_loader:
            batch = _to_tensor_tree(batch)
            yield openpi_model.Observation.from_dict(batch), batch["actions"]


def build_official_openpi_sft_dataloader(
    cfg: Any,
    world_size: int,
    rank: int,
    data_paths: Any,
    eval_dataset: bool = False,
) -> tuple[Any, Any]:
    """Build the SFT loader provided by OpenPI for a LeRobot dataset."""
    del rank
    import openpi.training.data_loader as openpi_data_loader

    config = build_official_openpi_sft_config(cfg, world_size, data_paths, eval_dataset)
    raw_loader = openpi_data_loader.create_data_loader(
        config, framework="pytorch", shuffle=not eval_dataset
    )
    data_loader = _EpochAwareOpenPIDataLoader(
        raw_loader,
        worker_tensor_collate=not eval_dataset
        and libero_sft_options(cfg).worker_tensor_collate,
    )
    return data_loader, data_loader.data_config()


def build_official_openpi_sft_config(
    cfg: Any,
    world_size: int,
    data_paths: Any,
    eval_dataset: bool = False,
) -> Any:
    """Resolve the shared model, normalization and dataset configuration."""
    repo_id = resolve_lerobot_repo_id(data_paths)
    if repo_id is None:
        raise ValueError(
            "OpenPI SFT requires data.train_data_paths to be set to a local "
            "dataset path or LeRobot repo id."
        )

    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

    model_cfg = cfg.actor.model
    batch_size = cfg.actor.micro_batch_size
    if eval_dataset:
        batch_size = cfg.actor.get("eval_batch_size", batch_size)

    data_kwargs = OmegaConf.select(model_cfg, "openpi_data", default=None)
    if data_kwargs is not None:
        data_kwargs = OmegaConf.to_container(data_kwargs, resolve=True)
    if not norm_stats_path_from_data_kwargs(data_kwargs):
        select_openpi_norm_stats(None, norm_stats_path=None)

    config = get_openpi_config(
        model_cfg.openpi.config_name,
        model_path=model_cfg.model_path,
        batch_size=batch_size * world_size,
        repo_id=repo_id,
        data_kwargs=data_kwargs,
    )
    config = dataclasses.replace(
        config,
        num_workers=int(
            OmegaConf.select(cfg, "data.num_workers", default=config.num_workers)
        ),
        seed=int(OmegaConf.select(cfg, "actor.seed", default=config.seed)),
    )
    model_overrides = extract_openpi_model_overrides(
        OmegaConf.select(model_cfg, "openpi", default=None)
    )
    overridden_model = apply_openpi_model_overrides(config.model, model_overrides)
    if overridden_model is not config.model:
        config = dataclasses.replace(config, model=overridden_model)
    _validate_openpi_model_shape(model_cfg, config)

    return config


def get_official_openpi_sft_num_batches(data_loader: Any) -> int:
    """Return the inner PyTorch ``DataLoader`` length used by OpenPI."""
    openpi_loader = getattr(data_loader, "_data_loader", None)
    torch_loader = getattr(openpi_loader, "_data_loader", None) or getattr(
        openpi_loader, "torch_loader", None
    )
    if torch_loader is None:
        raise TypeError(
            "OpenPI dataloader does not expose an inner torch DataLoader; "
            "cannot infer steps per epoch from len()."
        )
    return len(torch_loader)


def is_official_openpi_sft_dataloader(data_loader: Any) -> bool:
    """Return whether ``data_loader`` has OpenPI's loader wrapper layout."""
    return getattr(data_loader, "_data_loader", None) is not None


def _validate_openpi_model_shape(model_cfg: Any, openpi_config: Any) -> None:
    """Keep the local Pi0 architecture consistent with the OpenPI config.

    The official loader sizes the SFT action window from
    ``TrainConfig.model.action_horizon``, not ``num_action_chunks`` (that field
    is the env-executed chunk). ``get_model`` already builds the network from
    the same TrainConfig unless YAML overrides ``openpi.action_horizon``.
    """
    yaml_horizon = OmegaConf.select(model_cfg, "openpi.action_horizon", default=None)
    official_horizon = int(openpi_config.model.action_horizon)
    if yaml_horizon is not None and int(yaml_horizon) != official_horizon:
        raise ValueError(
            "openpi SFT data uses TrainConfig.model.action_horizon="
            f"{official_horizon} from {model_cfg.openpi.config_name}; "
            f"openpi.action_horizon={int(yaml_horizon)} would build a different "
            "network. Unset it, or change the TrainConfig."
        )

    local_action_dim = int(model_cfg.openpi.model_action_dim)
    official_action_dim = int(openpi_config.model.action_dim)
    if local_action_dim != official_action_dim:
        raise ValueError(
            "openpi SFT model action dim must match the official OpenPI "
            f"config: actor.model.openpi.model_action_dim={local_action_dim}, "
            f"{model_cfg.openpi.config_name}.model.action_dim="
            f"{official_action_dim}."
        )
