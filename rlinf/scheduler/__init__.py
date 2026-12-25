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

"""Public API for RLinf's scheduler, connection, and transport layers."""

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
        HTTPResponse,
        HTTPServer,
        LocalConnection,
        PeerCommunicationError,
        PeerSpec,
        RPCError,
        SyncHTTPClient,
        TransportMode,
        WebSocketStream,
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
        PendingCall,
        Worker,
        WorkerAddress,
        WorkerGroup,
        WorkerGroupFuncExecutionError,
        WorkerGroupFuncResult,
        WorkerRestartInfo,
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
    "HTTPResponse": ".connection",
    "HTTPServer": ".connection",
    "LocalConnection": ".connection",
    "PeerCommunicationError": ".connection",
    "PeerSpec": ".connection",
    "RPCError": ".connection",
    "SyncHTTPClient": ".connection",
    "TransportMode": ".connection",
    "WebSocketStream": ".connection",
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
    "PendingCall": ".worker",
    "Worker": ".worker",
    "WorkerAddress": ".worker",
    "WorkerGroup": ".worker",
    "WorkerGroupFuncExecutionError": ".worker",
    "WorkerGroupFuncResult": ".worker",
    "WorkerRestartInfo": ".worker",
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
    "HTTPResponse",
    "HTTPServer",
    "HardwareInfo",
    "LocalConnection",
    "NodePlacementStrategy",
    "PackedPlacementStrategy",
    "ErrorPolicy",
    "PeerCommunicationError",
    "PeerSpec",
    "PendingCall",
    "PlacementStrategy",
    "RPCError",
    "SHMBufferPool",
    "SHMTensorRef",
    "StagingRingBuffer",
    "StaleGenerationError",
    "SyncHTTPClient",
    "TensorBufferPool",
    "TensorCodec",
    "TensorCodecProvider",
    "TensorCompressionWireMetadata",
    "Tracer",
    "Transport",
    "TransportError",
    "TransportMode",
    "WebSocketStream",
    "WeightedItem",
    "Worker",
    "WorkerGroup",
    "WorkerGroupFuncExecutionError",
    "WorkerAddress",
    "WorkerGroupFuncResult",
    "WorkerInfo",
    "WorkerRestartInfo",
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
    """Resolve top-level scheduler exports on demand."""
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(mod_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
