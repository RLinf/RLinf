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

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from rlinf.workers.rollout.session_server.agentic_entry import AgenticEntry
    from rlinf.workers.rollout.session_server.embodied_entry import EmbodiedEntry
    from rlinf.workers.rollout.session_server.proxy import (
        ChannelSessionProxy,
        HttpSessionProxy,
        SessionDiscardedError,
        SessionEndpointSpec,
        SessionProxy,
    )
    from rlinf.workers.rollout.session_server.server_worker import (
        SessionServer,
        SessionServerGroup,
        SessionServerWorker,
    )

_LAZY_ATTRS = {
    "SessionServer": (
        "rlinf.workers.rollout.session_server.server_worker",
        "SessionServer",
    ),
    "SessionServerWorker": (
        "rlinf.workers.rollout.session_server.server_worker",
        "SessionServerWorker",
    ),
    "SessionServerGroup": (
        "rlinf.workers.rollout.session_server.server_worker",
        "SessionServerGroup",
    ),
    "AgenticEntry": (
        "rlinf.workers.rollout.session_server.agentic_entry",
        "AgenticEntry",
    ),
    "EmbodiedEntry": (
        "rlinf.workers.rollout.session_server.embodied_entry",
        "EmbodiedEntry",
    ),
    "SessionDiscardedError": (
        "rlinf.workers.rollout.session_server.proxy",
        "SessionDiscardedError",
    ),
    "SessionEndpointSpec": (
        "rlinf.workers.rollout.session_server.proxy",
        "SessionEndpointSpec",
    ),
    "SessionProxy": (
        "rlinf.workers.rollout.session_server.proxy",
        "SessionProxy",
    ),
    "ChannelSessionProxy": (
        "rlinf.workers.rollout.session_server.proxy",
        "ChannelSessionProxy",
    ),
    "HttpSessionProxy": (
        "rlinf.workers.rollout.session_server.proxy",
        "HttpSessionProxy",
    ),
}

__all__ = [
    "SessionServer",
    "SessionServerWorker",
    "SessionServerGroup",
    "AgenticEntry",
    "EmbodiedEntry",
    "SessionDiscardedError",
    "SessionEndpointSpec",
    "SessionProxy",
    "ChannelSessionProxy",
    "HttpSessionProxy",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_ATTRS:
        module_name, attr = _LAZY_ATTRS[name]
        value = getattr(import_module(module_name), attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
