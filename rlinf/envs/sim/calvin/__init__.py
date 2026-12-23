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

"""CALVIN environment registration and deferred benchmark exports."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rlinf.envs.env import EnvConfigPolicy
from rlinf.envs.registry import register_env

if TYPE_CHECKING:
    from .benchmark import CalvinBenchmark, _get_calvin_tasks_and_reward, make_env

ENV_CFG_DIR = Path(__file__).parent / "calvin_cfg/"

_LAZY_EXPORTS = {"CalvinBenchmark", "_get_calvin_tasks_and_reward", "make_env"}


@register_env(
    "calvin",
    batched=True,
    lazy=True,
    config_policy=EnvConfigPolicy(
        supports_concurrent_reset=True,
        skip_intermediate_renders_default=True,
    ),
)
def load_calvin(_env_cfg: Any = None) -> type[Any]:
    """Lazily import :class:`CalvinEnv`."""
    from rlinf.envs.sim.calvin.calvin_gym_env import CalvinEnv

    return CalvinEnv


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod = importlib.import_module(".benchmark", __name__)
        value = getattr(mod, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CalvinBenchmark",
    "ENV_CFG_DIR",
    "_get_calvin_tasks_and_reward",
    "load_calvin",
    "make_env",
]
