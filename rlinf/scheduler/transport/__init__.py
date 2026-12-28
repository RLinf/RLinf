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

"""Dual-plane transport primitives for CPU sockets, shared memory, accelerator IPC/CCL, and binary framing."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .accel_plane import AccelPlane
    from .buffer_pool import BufferLease, TensorBufferPool
    from .codec import BinaryFrameCodec, CompressionCodec, EncodedFrame
    from .compression import (
        LZ4CodecProvider,
        LZ4CompressionConfig,
        LZ4TensorCodec,
        TensorCodec,
        TensorCodecProvider,
        TensorCompressionWireMetadata,
        ZstdCodecProvider,
        ZstdCompressionConfig,
        ZstdTensorCodec,
    )
    from .cpu_plane import (
        CPUTensorChannel,
        CPUTensorGroup,
        SocketDistWork,
        SocketStreamIO,
    )
    from .errors import TransportError
    from .ring import RingBufferLease, StagingRingBuffer
    from .shm import SHMBufferPool, SHMTensorRef
    from .slab import DeviceIpcSlabSession, SlabCodec
    from .transport import Transport

_EXPORTS: dict[str, str] = {
    "AccelPlane": ".accel_plane",
    "BinaryFrameCodec": ".codec",
    "BufferLease": ".buffer_pool",
    "CPUTensorChannel": ".cpu_plane",
    "CPUTensorGroup": ".cpu_plane",
    "CompressionCodec": ".codec",
    "DeviceIpcSlabSession": ".slab",
    "EncodedFrame": ".codec",
    "LZ4CodecProvider": ".compression",
    "LZ4CompressionConfig": ".compression",
    "LZ4TensorCodec": ".compression",
    "RingBufferLease": ".ring",
    "SHMBufferPool": ".shm",
    "SHMTensorRef": ".shm",
    "SlabCodec": ".slab",
    "SocketDistWork": ".cpu_plane",
    "SocketStreamIO": ".cpu_plane",
    "StagingRingBuffer": ".ring",
    "TensorBufferPool": ".buffer_pool",
    "TensorCodec": ".compression",
    "TensorCodecProvider": ".compression",
    "TensorCompressionWireMetadata": ".compression",
    "Transport": ".transport",
    "TransportError": ".errors",
    "ZstdCodecProvider": ".compression",
    "ZstdCompressionConfig": ".compression",
    "ZstdTensorCodec": ".compression",
}

__all__ = [
    "AccelPlane",
    "BinaryFrameCodec",
    "BufferLease",
    "CPUTensorChannel",
    "CPUTensorGroup",
    "CompressionCodec",
    "DeviceIpcSlabSession",
    "EncodedFrame",
    "LZ4CodecProvider",
    "LZ4CompressionConfig",
    "LZ4TensorCodec",
    "RingBufferLease",
    "SHMBufferPool",
    "SHMTensorRef",
    "SlabCodec",
    "SocketDistWork",
    "SocketStreamIO",
    "StagingRingBuffer",
    "TensorBufferPool",
    "TensorCodec",
    "TensorCodecProvider",
    "TensorCompressionWireMetadata",
    "Transport",
    "TransportError",
    "ZstdCodecProvider",
    "ZstdCompressionConfig",
    "ZstdTensorCodec",
]


def __getattr__(name: str) -> Any:
    """Resolve transport layer exports on demand."""
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(mod_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
