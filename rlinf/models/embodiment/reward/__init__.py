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

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rlinf.models.embodiment.reward.base_reward_model import BaseRewardModel
from rlinf.utils.registry import (
    ClassLoader,
    LazyClassRegistry,
    load_class_by_path,
)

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

RewardModelLoader = ClassLoader[BaseRewardModel]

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

reward_model_registry: LazyClassRegistry[BaseRewardModel] = LazyClassRegistry(
    kind="reward model", base_cls=BaseRewardModel
)


def register_reward_model(
    reward_model_type: str,
    model_cls_or_loader: type[BaseRewardModel] | RewardModelLoader,
    *,
    force: bool = False,
) -> None:
    """Register an embodied reward model class or lazy zero-arg loader.

    Args:
        reward_model_type: Name selected by ``reward.model.model_type`` or
            ``actor.model.model_type``.
        model_cls_or_loader: ``BaseRewardModel`` subclass or zero-arg callable
            returning one.
        force: Replace an existing registration when ``True``.
    """
    reward_model_registry.register(
        reward_model_type,
        model_cls_or_loader,
        force=force,
    )


def _register_builtin_reward_models() -> None:
    for reward_model_type, (module_name, class_name) in _REWARD_MODEL_IMPORTS.items():
        reward_model_registry.register_lazy(reward_model_type, module_name, class_name)


_register_builtin_reward_models()


def __getattr__(name: str) -> Any:
    if name in _EXPORT_IMPORTS:
        module_name, class_name = _EXPORT_IMPORTS[name]
        model_class = load_class_by_path(module_name, class_name)
        globals()[name] = model_class
        return model_class
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_reward_model_class(reward_model_type: str) -> type[BaseRewardModel]:
    """Resolve a registered embodied reward model class by name.

    Loads ``RLINF_EXT_MODULE`` automatically on lookup when configured.
    """
    return reward_model_registry.resolve(reward_model_type)
