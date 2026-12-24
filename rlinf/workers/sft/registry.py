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

import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from rlinf.utils.ext_module import load_user_extension_module

if TYPE_CHECKING:
    from omegaconf import DictConfig

    from rlinf.config import SupportedModel

VlaSftDataloaderBuilder = Callable[["DictConfig", int, int, Any, bool], tuple[Any, Any]]
VlaSftMaxStepsFn = Callable[[Any, int], int]
VlaSftCfgValidator = Callable[["DictConfig"], None]


@dataclass(frozen=True)
class VlaSftDataloaderRegistration:
    """Registered VLA SFT hooks for a model type."""

    model_type: str
    build_dataloader: VlaSftDataloaderBuilder
    max_steps_per_epoch: VlaSftMaxStepsFn | None = None
    validate_cfg: VlaSftCfgValidator | None = None


class VlaSftDataloaderRegistry:
    """Process-local registry for VLA SFT dataloader and config hooks."""

    _LOCK: ClassVar[threading.RLock] = threading.RLock()
    _REGISTRATIONS: ClassVar[dict[str, VlaSftDataloaderRegistration]] = {}

    @staticmethod
    def _extract_model_type_key(
        model_type: str | SupportedModel | None,
    ) -> str | None:
        if isinstance(model_type, str):
            stripped = model_type.strip()
            return stripped or None
        if model_type is None:
            return None
        config_mod = sys.modules.get("rlinf.config")
        if config_mod is not None and isinstance(model_type, config_mod.SupportedModel):
            return model_type.value
        return None

    @classmethod
    def _normalize_model_type(cls, model_type: str | SupportedModel) -> str:
        key = cls._extract_model_type_key(model_type)
        if key is None:
            raise ValueError("model_type must be a non-empty string or SupportedModel.")
        return key

    @classmethod
    def register(
        cls,
        model_type: str | SupportedModel,
        build_dataloader: VlaSftDataloaderBuilder,
        *,
        max_steps_per_epoch: VlaSftMaxStepsFn | None = None,
        validate_cfg: VlaSftCfgValidator | None = None,
        force: bool = False,
    ) -> VlaSftDataloaderRegistration:
        """Register VLA SFT dataloader, epoch-step, and config hooks for ``model_type``."""
        key = cls._normalize_model_type(model_type)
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
        with cls._LOCK:
            if not force and key in cls._REGISTRATIONS:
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
            cls._REGISTRATIONS[key] = registration
        return registration

    @classmethod
    def get(
        cls,
        model_type: str | SupportedModel | None,
    ) -> VlaSftDataloaderRegistration | None:
        """Return the registered VLA SFT hooks for ``model_type``, or ``None``.

        Loads ``RLINF_EXT_MODULE`` automatically on lookup when configured so
        both new models and ``force=True`` overrides of built-ins take effect.
        """
        key = cls._extract_model_type_key(model_type)
        if key is None:
            return None
        load_user_extension_module()
        with cls._LOCK:
            return cls._REGISTRATIONS.get(key)

    @classmethod
    def list_models(cls) -> list[str]:
        """Return sorted registered VLA SFT model types."""
        load_user_extension_module()
        with cls._LOCK:
            return sorted(cls._REGISTRATIONS)

    @staticmethod
    def _build_openpi(
        cfg: DictConfig, world_size: int, rank: int, data_paths: Any, eval_dataset: bool
    ) -> tuple[Any, Any]:
        from rlinf.data.datasets.openpi import build_openpi_sft_dataloader

        return build_openpi_sft_dataloader(
            cfg, world_size, rank, data_paths, eval_dataset
        )

    @staticmethod
    def _openpi_max_steps(data_loader: Any, gradient_accumulation: int) -> int:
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

    @staticmethod
    def _validate_openpi(cfg: DictConfig) -> None:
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

    @staticmethod
    def _build_lingbotvla(
        cfg: DictConfig, world_size: int, rank: int, data_paths: Any, eval_dataset: bool
    ) -> tuple[Any, Any]:
        del eval_dataset
        from rlinf.models.embodiment.lingbotvla.sft_builder import (
            build_lingbot_sft_dataloader,
        )

        return build_lingbot_sft_dataloader(cfg, world_size, rank, data_paths)

    @staticmethod
    def _build_lingbotvlav2(
        cfg: DictConfig, world_size: int, rank: int, data_paths: Any, eval_dataset: bool
    ) -> tuple[Any, Any]:
        from rlinf.data.datasets.lingbotvlav2 import build_lingbotvlav2_sft_dataloader

        return build_lingbotvlav2_sft_dataloader(
            cfg, world_size, rank, data_paths, eval_dataset
        )

    @staticmethod
    def _validate_lingbotvlav2(cfg: DictConfig) -> None:
        from rlinf.models.embodiment.lingbotvlav2.utils import (
            validate_lingbotvlav2_sft_cfg,
        )

        validate_lingbotvlav2_sft_cfg(cfg)

    @staticmethod
    def _build_dreamzero(
        cfg: DictConfig, world_size: int, rank: int, data_paths: Any, eval_dataset: bool
    ) -> tuple[Any, Any]:
        from rlinf.data.datasets.dreamzero import build_dreamzero_sft_dataloader

        return build_dreamzero_sft_dataloader(
            cfg, world_size, rank, data_paths, eval_dataset
        )

    @staticmethod
    def _validate_dreamzero(cfg: DictConfig) -> None:
        from rlinf.models.embodiment.dreamzero.dreamzero_config import (
            validate_dreamzero_sft_model_cfg,
        )

        cfg.actor.model = validate_dreamzero_sft_model_cfg(cfg.actor.model)

    @staticmethod
    def _build_cosmos3(
        cfg: DictConfig, world_size: int, rank: int, data_paths: Any, eval_dataset: bool
    ) -> tuple[Any, Any]:
        del world_size, rank
        from rlinf.data.datasets.cosmos3 import build_cosmos3_sft_dataloader

        return build_cosmos3_sft_dataloader(cfg, data_paths, eval_dataset)

    @staticmethod
    def _validate_cosmos3(cfg: DictConfig) -> None:
        from rlinf.models.embodiment.cosmos3.cosmos3_config import (
            validate_cosmos3_sft_model_cfg,
        )

        cfg.actor.model = validate_cosmos3_sft_model_cfg(cfg.actor.model)

    @staticmethod
    def _build_openwam(
        cfg: DictConfig, world_size: int, rank: int, data_paths: Any, eval_dataset: bool
    ) -> tuple[Any, Any]:
        from rlinf.data.datasets.openwam import build_openwam_sft_dataloader

        return build_openwam_sft_dataloader(
            cfg, world_size, rank, data_paths, eval_dataset
        )

    @staticmethod
    def _build_evo1(
        cfg: DictConfig, world_size: int, rank: int, data_paths: Any, eval_dataset: bool
    ) -> tuple[Any, Any]:
        del eval_dataset
        from rlinf.models.embodiment.evo1.sft_builder import build_evo1_sft_dataloader

        return build_evo1_sft_dataloader(cfg, world_size, rank, data_paths)

    @staticmethod
    def _build_fastwam(
        cfg: DictConfig, world_size: int, rank: int, data_paths: Any, eval_dataset: bool
    ) -> tuple[Any, Any]:
        from rlinf.data.datasets.fastwam import build_fastwam_sft_dataloader

        return build_fastwam_sft_dataloader(
            cfg, world_size, rank, data_paths, eval_dataset
        )

    @staticmethod
    def _build_cnn_policy(
        cfg: DictConfig, world_size: int, rank: int, data_paths: Any, eval_dataset: bool
    ) -> tuple[Any, Any]:
        from rlinf.data.datasets.image_action_chunks import build_cnn_sft_dataloader

        return build_cnn_sft_dataloader(cfg, world_size, rank, data_paths, eval_dataset)

    @classmethod
    def _register_builtins(cls) -> None:
        cls.register(
            "openpi",
            cls._build_openpi,
            max_steps_per_epoch=cls._openpi_max_steps,
            validate_cfg=cls._validate_openpi,
        )
        cls.register("lingbotvla", cls._build_lingbotvla)
        cls.register(
            "lingbotvlav2",
            cls._build_lingbotvlav2,
            validate_cfg=cls._validate_lingbotvlav2,
        )
        cls.register(
            "dreamzero",
            cls._build_dreamzero,
            validate_cfg=cls._validate_dreamzero,
        )
        cls.register(
            "cosmos3",
            cls._build_cosmos3,
            validate_cfg=cls._validate_cosmos3,
        )
        cls.register("openwam", cls._build_openwam)
        cls.register("evo1", cls._build_evo1)
        cls.register("fastwam", cls._build_fastwam)
        cls.register("cnn_policy", cls._build_cnn_policy)


def register_vla_sft_dataloader(
    model_type: str | SupportedModel,
    build_dataloader: VlaSftDataloaderBuilder,
    *,
    max_steps_per_epoch: VlaSftMaxStepsFn | None = None,
    validate_cfg: VlaSftCfgValidator | None = None,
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
    return VlaSftDataloaderRegistry.register(
        model_type,
        build_dataloader,
        max_steps_per_epoch=max_steps_per_epoch,
        validate_cfg=validate_cfg,
        force=force,
    )


def get_vla_sft_dataloader_registration(
    model_type: str | SupportedModel | None,
) -> VlaSftDataloaderRegistration | None:
    """Return the registered VLA SFT hooks for ``model_type``, or ``None``."""
    return VlaSftDataloaderRegistry.get(model_type)


def list_vla_sft_dataloaders() -> list[str]:
    """Return sorted registered VLA SFT model types."""
    return VlaSftDataloaderRegistry.list_models()


VlaSftDataloaderRegistry._register_builtins()

__all__ = [
    "VlaSftCfgValidator",
    "VlaSftDataloaderBuilder",
    "VlaSftDataloaderRegistration",
    "VlaSftDataloaderRegistry",
    "VlaSftMaxStepsFn",
    "get_vla_sft_dataloader_registration",
    "list_vla_sft_dataloaders",
    "register_vla_sft_dataloader",
]
