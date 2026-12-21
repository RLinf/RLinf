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

"""Unified environment serving, clients, process launchers, and protocol adapters."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .client import EnvClient, EnvEndpointInfo, SyncEnvClient
    from .openenv import OpenEnvAdapter, OpenEnvState, ToolResult, ToolSchema
    from .server import EnvServer

_LAZY_EXPORTS: dict[str, str] = {
    "EnvClient": ".client",
    "EnvEndpointInfo": ".client",
    "EnvServer": ".server",
    "OpenEnvAdapter": ".openenv",
    "OpenEnvState": ".openenv",
    "SyncEnvClient": ".client",
    "ToolResult": ".openenv",
    "ToolSchema": ".openenv",
}

__all__ = [
    "EnvClient",
    "EnvEndpointInfo",
    "EnvServer",
    "OpenEnvAdapter",
    "OpenEnvState",
    "SyncEnvClient",
    "ToolResult",
    "ToolSchema",
]


def __getattr__(name: str) -> Any:
    """Resolve serving exports lazily so child subprocesses avoid importing aiohttp/torch."""
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(mod_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
