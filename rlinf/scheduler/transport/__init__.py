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

"""Lightweight Ray-independent transport primitives for RLinf.

Provides zero-pickle binary frame encoding, pooled HTTP/WebSocket transport,
and same-node POSIX shared-memory tensor pools shared by ``EnvPool``,
server-mode rollout workers, and agentic services.
"""

from .codec import BinaryFrameCodec, CompressionCodec, EncodedFrame
from .cpu_group import CPUTensorChannel, CPUTensorGroup, SocketDistWork
from .direct import (
    CCLDirectBackend,
    DirectBackendInfo,
    DirectTensorBackend,
    DirectTensorChannel,
    IPCDirectBackend,
    IPCDirectChannel,
    NCCLDirectBackend,
    TorchDistDirectChannel,
)
from .http import (
    BinaryWebSocket,
    HTTPTransportClient,
    HTTPTransportServer,
    TransportError,
    TransportMode,
)
from .ring import RingBufferLease, StagingRingBuffer
from .shm import SHMBufferPool, SHMTensorRef
from .stream import BinaryStreamClient, BinaryStreamServer, SocketStreamIO

__all__ = [
    "BinaryFrameCodec",
    "BinaryStreamClient",
    "BinaryStreamServer",
    "BinaryWebSocket",
    "CCLDirectBackend",
    "CPUTensorChannel",
    "CPUTensorGroup",
    "CompressionCodec",
    "DirectBackendInfo",
    "DirectTensorBackend",
    "DirectTensorChannel",
    "EncodedFrame",
    "HTTPTransportClient",
    "HTTPTransportServer",
    "IPCDirectBackend",
    "IPCDirectChannel",
    "NCCLDirectBackend",
    "RingBufferLease",
    "SHMBufferPool",
    "SHMTensorRef",
    "SocketDistWork",
    "SocketStreamIO",
    "StagingRingBuffer",
    "TorchDistDirectChannel",
    "TransportError",
    "TransportMode",
]
