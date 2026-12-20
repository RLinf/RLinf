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

"""Dynamic dataloader and config validation registry for VLA SFT."""

from __future__ import annotations

import os
import sys
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional, Union

from omegaconf import DictConfig

if TYPE_CHECKING:
    from rlinf.config import SupportedModel

VlaSftDataloaderBuilder = Callable[[DictConfig, int, int, Any, bool], tuple[Any, Any]]
VlaSftMaxStepsFn = Callable[[Any, int], int]
VlaSftCfgValidator = Callable[[DictConfig], None]


@dataclass(frozen=True)
class VlaSftDataloaderRegistration:
    """Registered VLA SFT hooks for a model type."""

    model_type: str
    build_dataloader: VlaSftDataloaderBuilder
    max_steps_per_epoch: Optional[VlaSftMaxStepsFn] = None
    validate_cfg: Optional[VlaSftCfgValidator] = None


_VLA_SFT_DATALOADER_REGISTRY: dict[str, VlaSftDataloaderRegistration] = {}
_REGISTRY_LOCK = threading.RLock()
_LOADED_EXT_CACHE: Optional[tuple[tuple[str, ...], tuple[Any, ...]]] = None


def _load_ext_module_if_configured() -> None:
    global _LOADED_EXT_CACHE
    ext_spec = os.environ.get("RLINF_EXT_MODULE", "").strip()
    if not ext_spec:
        return
    module_names = tuple(m.strip() for m in ext_spec.split(",") if m.strip())
    if not module_names:
        return
    cached = _LOADED_EXT_CACHE
    if (
        cached is not None
        and cached[0] == module_names
        and all(
            sys.modules.get(name) is mod for name, mod in zip(module_names, cached[1])
        )
    ):
        return
    from rlinf.scheduler.cluster.utils import (
        _LOADED_EXT_MODULES,
        load_user_extension_module,
    )

    load_user_extension_module()
    loaded_mods = tuple(sys.modules.get(name) for name in module_names)
    if all(mod is not None and mod in _LOADED_EXT_MODULES for mod in loaded_mods):
        _LOADED_EXT_CACHE = (module_names, loaded_mods)


def _extract_model_type_key(
    model_type: Optional[Union[str, SupportedModel]],
) -> Optional[str]:
    if isinstance(model_type, str):
        stripped = model_type.strip()
        return stripped or None
    if model_type is None:
        return None
    config_mod = sys.modules.get("rlinf.config")
    supported_model_cls = (
        getattr(config_mod, "SupportedModel", None) if config_mod is not None else None
    )
    if supported_model_cls is not None and isinstance(model_type, supported_model_cls):
        return model_type.value
    return None


def _normalize_model_type(model_type: Union[str, SupportedModel]) -> str:
    key = _extract_model_type_key(model_type)
    if key is None:
        raise ValueError("model_type must be a non-empty string or SupportedModel.")
    return key


def register_vla_sft_dataloader(
    model_type: Union[str, SupportedModel],
    build_dataloader: VlaSftDataloaderBuilder,
    *,
    max_steps_per_epoch: Optional[VlaSftMaxStepsFn] = None,
    validate_cfg: Optional[VlaSftCfgValidator] = None,
    force: bool = False,
) -> VlaSftDataloaderRegistration:
    """Register VLA SFT dataloader, epoch-step, and config hooks for ``model_type``.

    Args:
        model_type: Model name or ``SupportedModel`` matching ``actor.model.model_type``.
        build_dataloader: Callable ``(cfg, world_size, rank, data_paths, eval_dataset)``
            returning ``(data_loader, data_config)``.
        max_steps_per_epoch: Optional callable ``(data_loader, gradient_accumulation)``
            computing optimizer steps per epoch when ``len(data_loader)`` is not
            applicable.
        validate_cfg: Optional callable ``(cfg,)`` invoked by ``validate_sft_cfg``.
        force: Replace an existing registration (including built-ins) when ``True``.

    Returns:
        The stored ``VlaSftDataloaderRegistration``.
    """
    key = _normalize_model_type(model_type)
    if not callable(build_dataloader):
        raise TypeError(
            f"build_dataloader must be callable, got {type(build_dataloader).__name__}."
        )
    if max_steps_per_epoch is not None and not callable(max_steps_per_epoch):
        raise TypeError(
            "max_steps_per_epoch must be callable or None, "
            f"got {type(max_steps_per_epoch).__name__}."
        )
    if validate_cfg is not None and not callable(validate_cfg):
        raise TypeError(
            f"validate_cfg must be callable or None, got {type(validate_cfg).__name__}."
        )
    with _REGISTRY_LOCK:
        if not force and key in _VLA_SFT_DATALOADER_REGISTRY:
            raise ValueError(
                f"VLA SFT dataloader for {key!r} is already registered. "
                "Set force=True to override it."
            )
        registration = VlaSftDataloaderRegistration(
            model_type=key,
            build_dataloader=build_dataloader,
            max_steps_per_epoch=max_steps_per_epoch,
            validate_cfg=validate_cfg,
        )
        _VLA_SFT_DATALOADER_REGISTRY[key] = registration
    return registration


def get_vla_sft_dataloader_registration(
    model_type: Optional[Union[str, SupportedModel]],
) -> Optional[VlaSftDataloaderRegistration]:
    """Return the registered VLA SFT hooks for ``model_type``, or ``None``.

    Loads ``RLINF_EXT_MODULE`` automatically on lookup when configured so
    both new models and ``force=True`` overrides of built-ins take effect.
    """
    key = _extract_model_type_key(model_type)
    if key is None:
        return None

    _load_ext_module_if_configured()
    with _REGISTRY_LOCK:
        return _VLA_SFT_DATALOADER_REGISTRY.get(key)


def list_vla_sft_dataloaders() -> list[str]:
    """Return sorted registered VLA SFT model types."""
    _load_ext_module_if_configured()
    with _REGISTRY_LOCK:
        return sorted(_VLA_SFT_DATALOADER_REGISTRY)


def _build_openpi_dataloader(
    cfg: DictConfig, world_size: int, rank: int, data_paths: Any, eval_dataset: bool
) -> tuple[Any, Any]:
    from rlinf.data.datasets.openpi import build_openpi_sft_dataloader

    return build_openpi_sft_dataloader(cfg, world_size, rank, data_paths, eval_dataset)


def _openpi_max_steps_per_epoch(data_loader: Any, gradient_accumulation: int) -> int:
    from rlinf.data.datasets.openpi import (
        get_official_openpi_sft_num_batches,
        is_official_openpi_sft_dataloader,
    )

    num_batches = (
        get_official_openpi_sft_num_batches(data_loader)
        if is_official_openpi_sft_dataloader(data_loader)
        else len(data_loader)
    )
    return max(1, num_batches // gradient_accumulation)


def _validate_openpi_sft_cfg(cfg: DictConfig) -> None:
    openpi_cfg = cfg.actor.model.openpi
    history_cfg = cfg.data.get("short_memory")
    if openpi_cfg.get("short_memory", False):
        assert history_cfg is not None, (
            "actor.model.openpi.short_memory=True requires data.short_memory; "
            "got no history sampling configuration."
        )
    if history_cfg is not None:
        assert not openpi_cfg.get("use_rlt", False), (
            "OpenPI use_rlt=True requires the RLT loader; "
            "got short_memory enabled in the model or data configuration."
        )


def _build_lingbotvla_dataloader(
    cfg: DictConfig, world_size: int, rank: int, data_paths: Any, eval_dataset: bool
) -> tuple[Any, Any]:
    del eval_dataset
    from rlinf.models.embodiment.lingbotvla.sft_builder import (
        build_lingbot_sft_dataloader,
    )

    return build_lingbot_sft_dataloader(cfg, world_size, rank, data_paths)


def _build_lingbotvlav2_dataloader(
    cfg: DictConfig, world_size: int, rank: int, data_paths: Any, eval_dataset: bool
) -> tuple[Any, Any]:
    from rlinf.data.datasets.lingbotvlav2 import build_lingbotvlav2_sft_dataloader

    return build_lingbotvlav2_sft_dataloader(
        cfg, world_size, rank, data_paths, eval_dataset
    )


def _validate_lingbotvlav2_sft_cfg(cfg: DictConfig) -> None:
    from rlinf.models.embodiment.lingbotvlav2.utils import (
        validate_lingbotvlav2_sft_cfg,
    )

    validate_lingbotvlav2_sft_cfg(cfg)


def _build_dreamzero_dataloader(
    cfg: DictConfig, world_size: int, rank: int, data_paths: Any, eval_dataset: bool
) -> tuple[Any, Any]:
    from rlinf.data.datasets.dreamzero import build_dreamzero_sft_dataloader

    return build_dreamzero_sft_dataloader(
        cfg, world_size, rank, data_paths, eval_dataset
    )


def _validate_dreamzero_sft_cfg(cfg: DictConfig) -> None:
    from rlinf.models.embodiment.dreamzero.dreamzero_config import (
        validate_dreamzero_sft_model_cfg,
    )

    cfg.actor.model = validate_dreamzero_sft_model_cfg(cfg.actor.model)


def _build_cosmos3_dataloader(
    cfg: DictConfig, world_size: int, rank: int, data_paths: Any, eval_dataset: bool
) -> tuple[Any, Any]:
    del world_size, rank
    from rlinf.data.datasets.cosmos3 import build_cosmos3_sft_dataloader

    return build_cosmos3_sft_dataloader(cfg, data_paths, eval_dataset)


def _validate_cosmos3_sft_cfg(cfg: DictConfig) -> None:
    from rlinf.models.embodiment.cosmos3.cosmos3_config import (
        validate_cosmos3_sft_model_cfg,
    )

    cfg.actor.model = validate_cosmos3_sft_model_cfg(cfg.actor.model)


def _build_openwam_dataloader(
    cfg: DictConfig, world_size: int, rank: int, data_paths: Any, eval_dataset: bool
) -> tuple[Any, Any]:
    from rlinf.data.datasets.openwam import build_openwam_sft_dataloader

    return build_openwam_sft_dataloader(cfg, world_size, rank, data_paths, eval_dataset)


def _build_evo1_dataloader(
    cfg: DictConfig, world_size: int, rank: int, data_paths: Any, eval_dataset: bool
) -> tuple[Any, Any]:
    del eval_dataset
    from rlinf.models.embodiment.evo1.sft_builder import build_evo1_sft_dataloader

    return build_evo1_sft_dataloader(cfg, world_size, rank, data_paths)


def _build_fastwam_dataloader(
    cfg: DictConfig, world_size: int, rank: int, data_paths: Any, eval_dataset: bool
) -> tuple[Any, Any]:
    from rlinf.data.datasets.fastwam import build_fastwam_sft_dataloader

    return build_fastwam_sft_dataloader(cfg, world_size, rank, data_paths, eval_dataset)


def _build_cnn_policy_dataloader(
    cfg: DictConfig, world_size: int, rank: int, data_paths: Any, eval_dataset: bool
) -> tuple[Any, Any]:
    from rlinf.data.datasets.image_action_chunks import build_cnn_sft_dataloader

    return build_cnn_sft_dataloader(cfg, world_size, rank, data_paths, eval_dataset)


def _register_builtin_vla_sft_dataloaders() -> None:
    register_vla_sft_dataloader(
        "openpi",
        _build_openpi_dataloader,
        max_steps_per_epoch=_openpi_max_steps_per_epoch,
        validate_cfg=_validate_openpi_sft_cfg,
    )
    register_vla_sft_dataloader(
        "lingbotvla",
        _build_lingbotvla_dataloader,
    )
    register_vla_sft_dataloader(
        "lingbotvlav2",
        _build_lingbotvlav2_dataloader,
        validate_cfg=_validate_lingbotvlav2_sft_cfg,
    )
    register_vla_sft_dataloader(
        "dreamzero",
        _build_dreamzero_dataloader,
        validate_cfg=_validate_dreamzero_sft_cfg,
    )
    register_vla_sft_dataloader(
        "cosmos3",
        _build_cosmos3_dataloader,
        validate_cfg=_validate_cosmos3_sft_cfg,
    )
    register_vla_sft_dataloader(
        "openwam",
        _build_openwam_dataloader,
    )
    register_vla_sft_dataloader(
        "evo1",
        _build_evo1_dataloader,
    )
    register_vla_sft_dataloader(
        "fastwam",
        _build_fastwam_dataloader,
    )
    register_vla_sft_dataloader(
        "cnn_policy",
        _build_cnn_policy_dataloader,
    )


_register_builtin_vla_sft_dataloaders()

__all__ = [
    "VlaSftCfgValidator",
    "VlaSftDataloaderBuilder",
    "VlaSftDataloaderRegistration",
    "VlaSftMaxStepsFn",
    "get_vla_sft_dataloader_registration",
    "list_vla_sft_dataloaders",
    "register_vla_sft_dataloader",
]
