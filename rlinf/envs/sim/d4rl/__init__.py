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

"""D4RL environment registration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rlinf.envs.env import EnvConfigPolicy
from rlinf.envs.registry import register_env

if TYPE_CHECKING:
    from rlinf.envs.sim.d4rl.d4rl_env import D4RLEnv


@register_env(
    "d4rl",
    batched=True,
    lazy=True,
    config_policy=EnvConfigPolicy(supports_concurrent_reset=True),
)
def load_d4rl(_env_cfg: Any = None) -> type[Any]:
    """Lazily import :class:`D4RLEnv`."""
    from rlinf.envs.sim.d4rl.d4rl_env import D4RLEnv

    return D4RLEnv


def __getattr__(name: str) -> Any:
    if name == "D4RLEnv":
        value = load_d4rl()
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["D4RLEnv", "load_d4rl"]
