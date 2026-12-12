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

"""Unified Connection layer (ClusterRendezvous, HTTPServer/HTTPClient, Connection)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from .async_work import (
    AsyncChannelCommWork,
    AsyncChannelWork,
    AsyncCollWork,
    AsyncFuncWork,
    AsyncRayWork,
    AsyncRouteWork,
    AsyncWork,
    AsyncWorkRetryInterrupted,
    PeerCommunicationError,
)
from .connection import Connection, ConnectionWorkQueue
from .spec import ConnectionOptions, ConnectionSpec, PeerSpec

if TYPE_CHECKING:
    from .http import (
        HTTPClient,
        HTTPServer,
        RPCError,
        TransportMode,
        WebSocketBinaryStream,
    )
    from .rendezvous import ClusterRendezvous

_LAZY_EXPORTS: dict[str, str] = {
    "ClusterRendezvous": ".rendezvous",
    "HTTPClient": ".http",
    "HTTPServer": ".http",
    "RPCError": ".http",
    "TransportMode": ".http",
    "WebSocketBinaryStream": ".http",
}

__all__ = [
    "AsyncChannelCommWork",
    "AsyncChannelWork",
    "AsyncCollWork",
    "AsyncFuncWork",
    "AsyncRayWork",
    "AsyncRouteWork",
    "AsyncWork",
    "AsyncWorkRetryInterrupted",
    "ClusterRendezvous",
    "Connection",
    "ConnectionOptions",
    "ConnectionSpec",
    "ConnectionWorkQueue",
    "HTTPClient",
    "HTTPServer",
    "PeerCommunicationError",
    "PeerSpec",
    "RPCError",
    "TransportMode",
    "WebSocketBinaryStream",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve Ray rendezvous and aiohttp HTTP exports on demand."""
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(mod_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
