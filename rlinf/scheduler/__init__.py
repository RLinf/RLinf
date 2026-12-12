# Copyright 2025 The RLinf Authors.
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

"""Top-level public exports for RLinf's scheduler, connection, and transport layers.

Uses PEP 562 lazy module resolution so importing lightweight submodules (such as
``rlinf.scheduler.transport`` or ``rlinf.scheduler.connection.http``) never
transitively imports ``ray`` or ``aiohttp`` when unused.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .channel import (
        Channel,
        ChannelContext,
        ChannelWorker,
        Collector,
        Dispatcher,
        StaleGenerationError,
        WeightedItem,
        register_collector,
        register_dispatcher,
    )
    from .cluster import Cluster, ClusterConfig
    from .connection import (
        AsyncChannelCommWork,
        AsyncChannelWork,
        AsyncCollWork,
        AsyncFuncWork,
        AsyncRayWork,
        AsyncRouteWork,
        AsyncWork,
        AsyncWorkRetryInterrupted,
        ClusterRendezvous,
        Connection,
        ConnectionOptions,
        ConnectionSpec,
        HTTPClient,
        HTTPServer,
        PeerCommunicationError,
        PeerSpec,
        RPCError,
        TransportMode,
        WebSocketBinaryStream,
    )
    from .hardware import (
        AcceleratorType,
        AcceleratorUtil,
        HardwareInfo,
    )
    from .manager import ConnectionManager, Tracer, WorkerInfo
    from .placement import (
        ComponentPlacement,
        FlexiblePlacementStrategy,
        NodePlacementStrategy,
        PackedPlacementStrategy,
        PlacementStrategy,
    )
    from .transport import (
        AccelPlane,
        BinaryFrameCodec,
        BufferLease,
        CompressionCodec,
        CPUTensorChannel,
        CPUTensorGroup,
        EncodedFrame,
        SHMBufferPool,
        SHMTensorRef,
        StagingRingBuffer,
        TensorBufferPool,
        TensorCodec,
        TensorCodecProvider,
        TensorCompressionWireMetadata,
        Transport,
        TransportError,
    )
    from .worker import (
        ErrorPolicy,
        Worker,
        WorkerAddress,
        WorkerGroup,
        WorkerGroupFuncExecutionError,
        WorkerGroupFuncResult,
    )
    from .worker.routing import (
        CommMapper,
        build_recv_plan,
        build_route_channel_key,
        build_send_key,
        build_send_plan,
        decoupled_build_recv_plan,
        get_batch_size,
        get_group_world_size,
        infer_batch_size,
        merge_batches,
        split_batch,
        split_channel_message,
    )

_EXPORTS: dict[str, str] = {
    # channel
    "Channel": ".channel",
    "ChannelContext": ".channel",
    "ChannelWorker": ".channel",
    "Collector": ".channel",
    "Dispatcher": ".channel",
    "StaleGenerationError": ".channel",
    "WeightedItem": ".channel",
    "register_collector": ".channel",
    "register_dispatcher": ".channel",
    # cluster
    "Cluster": ".cluster",
    "ClusterConfig": ".cluster",
    # connection
    "AsyncChannelCommWork": ".connection",
    "AsyncChannelWork": ".connection",
    "AsyncCollWork": ".connection",
    "AsyncFuncWork": ".connection",
    "AsyncRayWork": ".connection",
    "AsyncRouteWork": ".connection",
    "AsyncWork": ".connection",
    "AsyncWorkRetryInterrupted": ".connection",
    "ClusterRendezvous": ".connection",
    "Connection": ".connection",
    "ConnectionOptions": ".connection",
    "ConnectionSpec": ".connection",
    "HTTPClient": ".connection",
    "HTTPServer": ".connection",
    "PeerCommunicationError": ".connection",
    "PeerSpec": ".connection",
    "RPCError": ".connection",
    "TransportMode": ".connection",
    "WebSocketBinaryStream": ".connection",
    # hardware
    "AcceleratorType": ".hardware",
    "AcceleratorUtil": ".hardware",
    "HardwareInfo": ".hardware",
    # manager
    "ConnectionManager": ".manager",
    "Tracer": ".manager",
    "WorkerInfo": ".manager",
    # placement
    "ComponentPlacement": ".placement",
    "FlexiblePlacementStrategy": ".placement",
    "NodePlacementStrategy": ".placement",
    "PackedPlacementStrategy": ".placement",
    "PlacementStrategy": ".placement",
    # transport
    "AccelPlane": ".transport",
    "BinaryFrameCodec": ".transport",
    "BufferLease": ".transport",
    "CPUTensorChannel": ".transport",
    "CPUTensorGroup": ".transport",
    "CompressionCodec": ".transport",
    "EncodedFrame": ".transport",
    "SHMBufferPool": ".transport",
    "SHMTensorRef": ".transport",
    "StagingRingBuffer": ".transport",
    "TensorBufferPool": ".transport",
    "TensorCodec": ".transport",
    "TensorCodecProvider": ".transport",
    "TensorCompressionWireMetadata": ".transport",
    "Transport": ".transport",
    "TransportError": ".transport",
    # worker & routing
    "ErrorPolicy": ".worker",
    "Worker": ".worker",
    "WorkerAddress": ".worker",
    "WorkerGroup": ".worker",
    "WorkerGroupFuncExecutionError": ".worker",
    "WorkerGroupFuncResult": ".worker",
    "CommMapper": ".worker.routing",
    "build_recv_plan": ".worker.routing",
    "build_route_channel_key": ".worker.routing",
    "build_send_key": ".worker.routing",
    "build_send_plan": ".worker.routing",
    "decoupled_build_recv_plan": ".worker.routing",
    "get_batch_size": ".worker.routing",
    "get_group_world_size": ".worker.routing",
    "infer_batch_size": ".worker.routing",
    "merge_batches": ".worker.routing",
    "split_batch": ".worker.routing",
    "split_channel_message": ".worker.routing",
}

__all__ = [
    "AccelPlane",
    "AcceleratorType",
    "AcceleratorUtil",
    "AsyncChannelCommWork",
    "AsyncChannelWork",
    "AsyncCollWork",
    "AsyncFuncWork",
    "AsyncRayWork",
    "AsyncRouteWork",
    "AsyncWork",
    "AsyncWorkRetryInterrupted",
    "BinaryFrameCodec",
    "BufferLease",
    "CPUTensorChannel",
    "CPUTensorGroup",
    "Channel",
    "ChannelContext",
    "ChannelWorker",
    "Cluster",
    "ClusterConfig",
    "ClusterRendezvous",
    "Collector",
    "CommMapper",
    "ComponentPlacement",
    "CompressionCodec",
    "Connection",
    "ConnectionManager",
    "ConnectionOptions",
    "ConnectionSpec",
    "Dispatcher",
    "EncodedFrame",
    "FlexiblePlacementStrategy",
    "HTTPClient",
    "HTTPServer",
    "HardwareInfo",
    "NodePlacementStrategy",
    "PackedPlacementStrategy",
    "ErrorPolicy",
    "PeerCommunicationError",
    "PeerSpec",
    "PlacementStrategy",
    "RPCError",
    "SHMBufferPool",
    "SHMTensorRef",
    "StagingRingBuffer",
    "StaleGenerationError",
    "TensorBufferPool",
    "TensorCodec",
    "TensorCodecProvider",
    "TensorCompressionWireMetadata",
    "Tracer",
    "Transport",
    "TransportError",
    "TransportMode",
    "WebSocketBinaryStream",
    "WeightedItem",
    "Worker",
    "WorkerGroup",
    "WorkerGroupFuncExecutionError",
    "WorkerAddress",
    "WorkerGroupFuncResult",
    "WorkerInfo",
    "build_recv_plan",
    "build_route_channel_key",
    "build_send_key",
    "build_send_plan",
    "decoupled_build_recv_plan",
    "get_batch_size",
    "get_group_world_size",
    "infer_batch_size",
    "merge_batches",
    "register_collector",
    "register_dispatcher",
    "split_batch",
    "split_channel_message",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve top-level scheduler exports without eager Ray/aiohttp imports."""
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(mod_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
