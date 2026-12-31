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

"""Connection layer exports: cluster rendezvous, HTTP gateway, and peer connections."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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
    from .http import (
        HTTPClient,
        HTTPResponse,
        HTTPServer,
        RPCError,
        SyncHTTPClient,
        TransportMode,
        WebSocketStream,
    )
    from .local import LocalConnection
    from .rendezvous import ClusterRendezvous
    from .spec import ConnectionOptions, ConnectionSpec, PeerSpec

_LAZY_EXPORTS: dict[str, str] = {
    "AsyncChannelCommWork": ".async_work",
    "AsyncChannelWork": ".async_work",
    "AsyncCollWork": ".async_work",
    "AsyncFuncWork": ".async_work",
    "AsyncRayWork": ".async_work",
    "AsyncRouteWork": ".async_work",
    "AsyncWork": ".async_work",
    "AsyncWorkRetryInterrupted": ".async_work",
    "ClusterRendezvous": ".rendezvous",
    "Connection": ".connection",
    "ConnectionOptions": ".spec",
    "ConnectionSpec": ".spec",
    "ConnectionWorkQueue": ".connection",
    "HTTPClient": ".http",
    "HTTPResponse": ".http",
    "HTTPServer": ".http",
    "LocalConnection": ".local",
    "PeerCommunicationError": ".async_work",
    "PeerSpec": ".spec",
    "RPCError": ".http",
    "SyncHTTPClient": ".http",
    "TransportMode": ".http",
    "WebSocketStream": ".http",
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
    "HTTPResponse",
    "HTTPServer",
    "LocalConnection",
    "PeerCommunicationError",
    "PeerSpec",
    "RPCError",
    "SyncHTTPClient",
    "TransportMode",
    "WebSocketStream",
]


def __getattr__(name: str) -> Any:
    """Resolve connection layer exports on demand."""
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(mod_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
