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

from rlinf.envs.manifest import ResourceSpec
from rlinf.envs.registry import register_env

if TYPE_CHECKING:
    from .adapter import OSWorldDesktopAdapter
    from .env import OSWorldAgentEnv, OSWorldEnvConfig


@register_env(
    "osworld",
    batched=False,
    lazy=True,
    sandbox="container",
    image="happysixd/osworld-docker:latest",
    resources=ResourceSpec(cpu=2.0, memory_mb=6144, pids_limit=512),
)
def _load_osworld_env(_env_cfg: Any = None) -> type[Any]:
    """Lazily import :class:`OSWorldAgentEnv`."""
    from .env import OSWorldAgentEnv

    return OSWorldAgentEnv


def __getattr__(name: str) -> Any:
    if name == "OSWorldAgentEnv":
        value: Any = _load_osworld_env()
    elif name == "OSWorldEnvConfig":
        from .env import OSWorldEnvConfig

        value = OSWorldEnvConfig
    elif name == "OSWorldDesktopAdapter":
        from .adapter import OSWorldDesktopAdapter

        value = OSWorldDesktopAdapter
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


__all__ = [
    "OSWorldAgentEnv",
    "OSWorldDesktopAdapter",
    "OSWorldEnvConfig",
]
