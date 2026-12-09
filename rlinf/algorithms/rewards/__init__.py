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

from importlib import import_module
from typing import TYPE_CHECKING, Any, Callable, Union

if TYPE_CHECKING:  # pragma: no cover - typing only
    from rlinf.algorithms.rewards.code import CodeRewardOffline
    from rlinf.algorithms.rewards.math import MathReward
    from rlinf.algorithms.rewards.rstar2 import Rstar2Reward
    from rlinf.algorithms.rewards.searchr1 import SearchR1Reward
    from rlinf.algorithms.rewards.vqa import VQAReward

RuleRewardLoader = Callable[[], type]
RuleRewardEntry = Union[type, RuleRewardLoader, tuple[str, str]]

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


def _load_extension_module() -> None:
    from rlinf.scheduler.cluster import load_user_extension_module

    load_user_extension_module()


def _load_class(module_name: str, class_name: str) -> type:
    module = import_module(module_name)
    return getattr(module, class_name)


def _make_lazy_loader(module_name: str, class_name: str) -> RuleRewardLoader:
    def _load() -> type:
        return _load_class(module_name, class_name)

    return _load


def _resolve_reward_entry(entry: RuleRewardEntry, name: str) -> type:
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
                f"Rule-based reward loader for {name!r} must return a class, "
                f"got {type(resolved).__name__}."
            )
        return resolved
    raise TypeError(
        f"Invalid rule-based reward entry for {name!r}: "
        f"expected a class or loader callable, got {type(entry).__name__}."
    )


class _RuleRewardRegistry(dict):
    def __contains__(self, name: object) -> bool:
        if super().__contains__(name):
            return True
        if isinstance(name, str):
            _load_extension_module()
            return super().__contains__(name)
        return False

    def __getitem__(self, name: str) -> type:
        if not super().__contains__(name):
            _load_extension_module()
        entry = super().__getitem__(name)
        return _resolve_reward_entry(entry, name)

    def get(self, name: str, default: Any = None) -> Any:
        if name not in self:
            return default
        return self[name]


reward_registry = _RuleRewardRegistry()


def register_reward(
    name: str,
    reward_class: Union[type, RuleRewardLoader],
    *,
    force: bool = False,
) -> None:
    """Register a rule-based reward class or lazy zero-arg loader.

    Args:
        name: Name selected by ``reward.reward_type``.
        reward_class: Reward class or zero-arg callable returning the class.
        force: Replace an existing registration when ``True``.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Reward name must be a non-empty string.")
    normalized = name.strip()
    if not isinstance(reward_class, type) and not callable(reward_class):
        raise TypeError(
            "reward_class must be a class or zero-arg loader callable, "
            f"got {type(reward_class).__name__}."
        )
    if not force and dict.__contains__(reward_registry, normalized):
        raise ValueError(
            f"Reward {normalized!r} is already registered. "
            "Set force=True to override it."
        )
    dict.__setitem__(reward_registry, normalized, reward_class)


def get_rule_based_reward_class(name: str) -> type:
    """Resolve a registered rule-based reward class by name.

    Loads ``RLINF_EXT_MODULE`` automatically when ``name`` is not yet
    registered.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Unsupported rule-based reward type: {name!r}")
    normalized = name.strip()
    if normalized not in reward_registry:
        raise ValueError(
            f"Unsupported rule-based reward type: {normalized!r}. "
            f"Available: {sorted(reward_registry)}"
        )
    return reward_registry[normalized]


def _register_builtin_rewards() -> None:
    for name, (module_name, class_name) in _BUILTIN_REWARD_IMPORTS.items():
        register_reward(name, _make_lazy_loader(module_name, class_name))


_register_builtin_rewards()


def __getattr__(name: str) -> Any:
    if name in _EXPORT_IMPORTS:
        module_name, class_name = _EXPORT_IMPORTS[name]
        reward_cls = _load_class(module_name, class_name)
        globals()[name] = reward_cls
        return reward_cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
