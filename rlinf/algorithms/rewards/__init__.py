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

"""Rule-based reward registry for reasoning and agentic tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rlinf.utils.registry import (
    ClassLoader,
    LazyClassRegistry,
    load_class_by_path,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from rlinf.algorithms.rewards.code import CodeRewardOffline
    from rlinf.algorithms.rewards.math import MathReward
    from rlinf.algorithms.rewards.rstar2 import Rstar2Reward
    from rlinf.algorithms.rewards.searchr1 import SearchR1Reward
    from rlinf.algorithms.rewards.vqa import VQAReward

RuleRewardLoader = ClassLoader[Any]

__all__ = [
    "CodeRewardOffline",
    "MathReward",
    "Rstar2Reward",
    "RuleRewardLoader",
    "SearchR1Reward",
    "VQAReward",
    "get_rule_based_reward_class",
    "register_reward",
    "reward_registry",
]

_BUILTIN_REWARD_IMPORTS: dict[str, tuple[str, str]] = {
    "math": ("rlinf.algorithms.rewards.math", "MathReward"),
    "vqa": ("rlinf.algorithms.rewards.vqa", "VQAReward"),
    "code_offline": ("rlinf.algorithms.rewards.code", "CodeRewardOffline"),
    "searchr1": ("rlinf.algorithms.rewards.searchr1", "SearchR1Reward"),
    "rstar2": ("rlinf.algorithms.rewards.rstar2", "Rstar2Reward"),
}

_EXPORT_IMPORTS = {
    class_name: (module_name, class_name)
    for module_name, class_name in _BUILTIN_REWARD_IMPORTS.values()
}

reward_registry: LazyClassRegistry[Any] = LazyClassRegistry(kind="rule-based reward")


def register_reward(
    name: str,
    reward_class: type[Any] | RuleRewardLoader,
    *,
    force: bool = False,
) -> None:
    """Register a rule-based reward class or lazy zero-arg loader.

    Args:
        name: Name selected by ``reward.reward_type``.
        reward_class: Reward class or zero-arg callable returning the class.
        force: Replace an existing registration when ``True``.
    """
    reward_registry.register(name, reward_class, force=force)


def get_rule_based_reward_class(name: str) -> type:
    """Resolve a registered rule-based reward class by name.

    Loads ``RLINF_EXT_MODULE`` automatically on lookup when configured.
    """
    return reward_registry.resolve(name)


def _register_builtin_rewards() -> None:
    for name, (module_name, class_name) in _BUILTIN_REWARD_IMPORTS.items():
        reward_registry.register_lazy(name, module_name, class_name)


_register_builtin_rewards()


def __getattr__(name: str) -> Any:
    if name in _EXPORT_IMPORTS:
        module_name, class_name = _EXPORT_IMPORTS[name]
        reward_cls = load_class_by_path(module_name, class_name)
        globals()[name] = reward_cls
        return reward_cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
