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

"""Unified dual-plane transport layer (zero Ray, zero aiohttp)."""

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
from .ring import RingBufferLease, StagingRingBuffer
from .shm import SHMBufferPool, SHMTensorRef
from .transport import Transport, TransportError

__all__ = [
    "AccelPlane",
    "BinaryFrameCodec",
    "BufferLease",
    "CPUTensorChannel",
    "CPUTensorGroup",
    "CompressionCodec",
    "EncodedFrame",
    "LZ4CodecProvider",
    "LZ4CompressionConfig",
    "LZ4TensorCodec",
    "RingBufferLease",
    "SHMBufferPool",
    "SHMTensorRef",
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
