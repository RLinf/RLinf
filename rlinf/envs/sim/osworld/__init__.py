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

"""OSWorld desktop environment registration.

Importing this package registers a lightweight lazy loader in
:class:`EnvRegistry` without importing optional OSWorld or HTTP dependencies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rlinf.envs.registry import register_env

if TYPE_CHECKING:
    from rlinf.envs.sim.osworld.adapter import OSWorldDesktopAdapter
    from rlinf.envs.sim.osworld.osworld_env import (
        OSWorldAgentEnv,
        OSWorldEnvConfig,
    )


@register_env("osworld", batched=False, lazy=True, sandbox="container")
def load_osworld(_env_cfg: Any = None) -> type[Any]:
    """Lazily import :class:`OSWorldAgentEnv`."""
    from rlinf.envs.sim.osworld.osworld_env import OSWorldAgentEnv

    return OSWorldAgentEnv


def __getattr__(name: str) -> Any:
    if name == "OSWorldAgentEnv":
        value: Any = load_osworld()
    elif name == "OSWorldEnvConfig":
        from rlinf.envs.sim.osworld.osworld_env import OSWorldEnvConfig

        value = OSWorldEnvConfig
    elif name == "OSWorldDesktopAdapter":
        from rlinf.envs.sim.osworld.adapter import OSWorldDesktopAdapter

        value = OSWorldDesktopAdapter
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


__all__ = [
    "OSWorldAgentEnv",
    "OSWorldDesktopAdapter",
    "OSWorldEnvConfig",
    "load_osworld",
]
