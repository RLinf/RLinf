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
    from rlinf.workers.rollout.session_server.agentic_server_worker import (
        AgenticSessionServerWorker,
    )
    from rlinf.workers.rollout.session_server.embodied_server_worker import (
        EmbodiedSessionServerWorker,
    )
    from rlinf.workers.rollout.session_server.server_worker import (
        SessionServerWorker,
    )

_LAZY_ATTRS = {
    "SessionServerWorker": (
        "rlinf.workers.rollout.session_server.server_worker",
        "SessionServerWorker",
    ),
    "AgenticSessionServerWorker": (
        "rlinf.workers.rollout.session_server.agentic_server_worker",
        "AgenticSessionServerWorker",
    ),
    "EmbodiedSessionServerWorker": (
        "rlinf.workers.rollout.session_server.embodied_server_worker",
        "EmbodiedSessionServerWorker",
    ),
}

__all__ = [
    "AgenticSessionServerWorker",
    "EmbodiedSessionServerWorker",
    "SessionServerWorker",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_ATTRS:
        module_name, attr = _LAZY_ATTRS[name]
        value = getattr(import_module(module_name), attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
