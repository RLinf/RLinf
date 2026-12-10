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

from .codec import (
    BINARY_FRAME_CONTENT_TYPE,
    BinaryFrameCodec,
    CompressionCodec,
    EncodedFrame,
    dtype_to_wire_name,
    register_wire_dataclass,
    tensor_from_buffer,
    tensor_to_byte_view,
    wire_name_to_dtype,
)
from .cpu_group import CPUTensorChannel, CPUTensorGroup, SocketDistWork
from .direct import (
    CCLDirectBackend,
    DirectBackendInfo,
    DirectTensorBackend,
    DirectTensorChannel,
    IPCDirectBackend,
    IPCDirectChannel,
    TorchDistDirectChannel,
    allocate_direct_store_port,
    deserialize_tensor_specs,
    get_direct_backend,
    ipc_collect,
    open_direct_channel_async,
    pack_ipc_tensor,
    probe_direct_backends,
    register_direct_backend,
    serialize_tensor_specs,
    unpack_ipc_tensor,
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
from .stream import BinaryStreamClient, BinaryStreamServer, get_host_id

__all__ = [
    "BINARY_FRAME_CONTENT_TYPE",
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
    "RingBufferLease",
    "SHMBufferPool",
    "SHMTensorRef",
    "SocketDistWork",
    "StagingRingBuffer",
    "TorchDistDirectChannel",
    "TransportError",
    "TransportMode",
    "allocate_direct_store_port",
    "deserialize_tensor_specs",
    "dtype_to_wire_name",
    "get_direct_backend",
    "get_host_id",
    "ipc_collect",
    "open_direct_channel_async",
    "pack_ipc_tensor",
    "probe_direct_backends",
    "register_direct_backend",
    "register_wire_dataclass",
    "serialize_tensor_specs",
    "tensor_from_buffer",
    "tensor_to_byte_view",
    "unpack_ipc_tensor",
    "wire_name_to_dtype",
]
