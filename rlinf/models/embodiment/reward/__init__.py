# Copyright 2025 The RLinf Authors.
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

"""Reward models for embodied RL."""

from importlib import import_module
from typing import TYPE_CHECKING, Any, Callable, Union

from rlinf.models.embodiment.reward.base_reward_model import BaseRewardModel

if TYPE_CHECKING:  # pragma: no cover - typing only
    from rlinf.models.embodiment.reward.resnet_reward_model import ResNetRewardModel
    from rlinf.models.embodiment.reward.robotwin_t5_reward_model import (
        RoboTwinT5RewardModel,
    )
    from rlinf.models.embodiment.reward.vlm_reward_model import (
        BufferedVLMRewardModel,
        ShapedVLMRewardModel,
        VLMRewardModel,
    )

RewardModelLoader = Callable[[], type]
RewardModelEntry = Union[type, RewardModelLoader, tuple[str, str]]

__all__ = [
    "BaseRewardModel",
    "BufferedVLMRewardModel",
    "ResNetRewardModel",
    "RewardModelLoader",
    "RoboTwinT5RewardModel",
    "ShapedVLMRewardModel",
    "VLMRewardModel",
    "get_reward_model_class",
    "register_reward_model",
    "reward_model_registry",
]

_REWARD_MODEL_IMPORTS: dict[str, tuple[str, str]] = {
    "resnet": (
        "rlinf.models.embodiment.reward.resnet_reward_model",
        "ResNetRewardModel",
    ),
    "robotwin_t5": (
        "rlinf.models.embodiment.reward.robotwin_t5_reward_model",
        "RoboTwinT5RewardModel",
    ),
    "vlm": ("rlinf.models.embodiment.reward.vlm_reward_model", "VLMRewardModel"),
    "buffered_vlm": (
        "rlinf.models.embodiment.reward.vlm_reward_model",
        "BufferedVLMRewardModel",
    ),
    "shaped_vlm": (
        "rlinf.models.embodiment.reward.vlm_reward_model",
        "ShapedVLMRewardModel",
    ),
}

_EXPORT_IMPORTS = {
    class_name: (module_name, class_name)
    for module_name, class_name in _REWARD_MODEL_IMPORTS.values()
}


def _load_extension_module() -> None:
    from rlinf.scheduler.cluster import load_user_extension_module

    load_user_extension_module()


def _load_class(module_name: str, class_name: str) -> type:
    module = import_module(module_name)
    return getattr(module, class_name)


def _make_lazy_loader(module_name: str, class_name: str) -> RewardModelLoader:
    def _load() -> type:
        return _load_class(module_name, class_name)

    return _load


def _resolve_reward_model_entry(
    entry: RewardModelEntry, reward_model_type: str
) -> type:
    if isinstance(entry, type):
        return entry
    if (
        isinstance(entry, tuple)
        and len(entry) == 2
        and all(isinstance(part, str) for part in entry)
    ):
        return _load_class(entry[0], entry[1])
    if callable(entry):
        resolved = entry()
        if not isinstance(resolved, type):
            raise TypeError(
                f"Reward model loader for {reward_model_type!r} must return a class, "
                f"got {type(resolved).__name__}."
            )
        return resolved
    raise TypeError(
        f"Invalid reward model registry entry for {reward_model_type!r}: "
        f"expected a class or loader callable, got {type(entry).__name__}."
    )


class _RewardModelRegistry(dict):
    def __contains__(self, reward_model_type: object) -> bool:
        if super().__contains__(reward_model_type):
            return True
        if isinstance(reward_model_type, str):
            _load_extension_module()
            return super().__contains__(reward_model_type)
        return False

    def __getitem__(self, reward_model_type: str) -> type:
        if not super().__contains__(reward_model_type):
            _load_extension_module()
        entry = super().__getitem__(reward_model_type)
        return _resolve_reward_model_entry(entry, reward_model_type)

    def get(self, reward_model_type: str, default: Any = None) -> Any:
        if reward_model_type not in self:
            return default
        return self[reward_model_type]


reward_model_registry = _RewardModelRegistry()


def register_reward_model(
    reward_model_type: str,
    model_cls_or_loader: Union[type, RewardModelLoader],
    *,
    force: bool = False,
) -> None:
    """Register an embodied reward model class or lazy zero-arg loader.

    Args:
        reward_model_type: Name selected by ``reward.model.model_type`` or
            ``actor.model.model_type``.
        model_cls_or_loader: ``BaseRewardModel`` subclass or zero-arg callable
            returning the class.
        force: Replace an existing registration when ``True``.
    """
    if not isinstance(reward_model_type, str) or not reward_model_type.strip():
        raise ValueError("reward_model_type must be a non-empty string.")
    normalized = reward_model_type.strip()
    if not isinstance(model_cls_or_loader, type) and not callable(model_cls_or_loader):
        raise TypeError(
            "model_cls_or_loader must be a class or zero-arg loader callable, "
            f"got {type(model_cls_or_loader).__name__}."
        )
    if not force and dict.__contains__(reward_model_registry, normalized):
        raise ValueError(
            f"Reward model type {normalized!r} is already registered. "
            "Set force=True to override it."
        )
    dict.__setitem__(reward_model_registry, normalized, model_cls_or_loader)


def _register_builtin_reward_models() -> None:
    for reward_model_type, (module_name, class_name) in _REWARD_MODEL_IMPORTS.items():
        register_reward_model(
            reward_model_type,
            _make_lazy_loader(module_name, class_name),
        )


_register_builtin_reward_models()


def __getattr__(name: str) -> Any:
    if name in _EXPORT_IMPORTS:
        module_name, class_name = _EXPORT_IMPORTS[name]
        model_class = _load_class(module_name, class_name)
        globals()[name] = model_class
        return model_class
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_reward_model_class(reward_model_type: str) -> type:
    """Resolve a registered embodied reward model class by name.

    Loads ``RLINF_EXT_MODULE`` automatically when ``reward_model_type`` is not
    yet registered.
    """
    if not isinstance(reward_model_type, str) or not reward_model_type.strip():
        raise ValueError(f"Unsupported reward model type: {reward_model_type!r}")
    normalized = reward_model_type.strip()
    if normalized not in reward_model_registry:
        raise ValueError(
            f"Unsupported reward model type: {normalized!r}. "
            f"Available: {sorted(reward_model_registry)}"
        )

    return reward_model_registry[normalized]
