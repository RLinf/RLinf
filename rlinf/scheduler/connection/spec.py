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

"""Pure-data connection specifications shared by cluster and HTTP connections.

Zero Ray dependencies. Both Ray worker groups (N-rank) and HTTP server/client
pairs (2-rank) produce a :class:`ConnectionSpec` to construct a
:class:`~rlinf.scheduler.connection.Connection`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from ..hardware import AcceleratorType


@dataclass
class ConnectionOptions:
    """Options for a scheduler connection and its underlying CCL transport.

    For accelerator communication options, see ``ProcessGroupNCCL.Options``.
    """

    accel_cluster_size: Optional[int] = None
    """The cluster size for accelerator communication."""

    accel_max_ctas: Optional[int] = None
    """Maximum collective thread blocks (SMs) for NCCL-like accelerator CCLs."""

    accel_min_ctas: Optional[int] = None
    """Minimum collective thread blocks (SMs) for NCCL-like accelerator CCLs."""

    is_high_priority_stream: bool = False
    """Whether to use a high-priority stream for accelerator CCL operations."""

    use_ring_broadcast: bool = False
    """Force the broadcast tensor-list path to use the ring algorithm."""

    retry_on_peer_death: bool = False
    """Keep retrying connection operations when a peer dies until a replacement registers."""

    def is_empty_options(self) -> bool:
        """Return whether every option matches the default."""
        return self == ConnectionOptions()


@dataclass(frozen=True)
class PeerSpec:
    """Immutable descriptor for one rank participating in a :class:`ConnectionSpec`."""

    rank: int
    name: str
    ip: str
    host_id: Optional[str] = None
    pid: Optional[int] = None
    accelerator_type: AcceleratorType = AcceleratorType.NO_ACCEL
    accelerator_model: Optional[str] = None
    device_uuid: Optional[str] = None
    node_rank: Optional[int] = None
    global_accelerator_ids: tuple[int, ...] = ()
    unique_id: Optional[str] = None
    generation: int = 0
    address: Any = None
    worker_info: Any = None

    @classmethod
    def from_worker_info(cls, rank: int, worker_info: Any) -> PeerSpec:
        """Construct a :class:`PeerSpec` from a scheduler ``WorkerInfo``."""
        return cls(
            rank=rank,
            name=worker_info.address.get_name(),
            ip=str(worker_info.node_ip),
            accelerator_type=worker_info.accelerator_type,
            accelerator_model=worker_info.accelerator_model,
            node_rank=worker_info.cluster_node_rank,
            global_accelerator_ids=tuple(
                int(i) for i in (worker_info.available_accelerators or ())
            ),
            unique_id=worker_info.unique_id,
            generation=worker_info.generation,
            address=worker_info.address,
            worker_info=worker_info,
        )

    def to_wire_dict(self) -> dict[str, Any]:
        """Serialize peer metadata for JSON/MessagePack HTTP handshakes."""
        return {
            "rank": self.rank,
            "name": self.name,
            "ip": self.ip,
            "host_id": self.host_id,
            "pid": self.pid,
            "accelerator_type": self.accelerator_type.value
            if isinstance(self.accelerator_type, AcceleratorType)
            else str(self.accelerator_type),
            "accelerator_model": self.accelerator_model,
            "device_uuid": self.device_uuid,
            "node_rank": self.node_rank,
            "global_accelerator_ids": list(self.global_accelerator_ids),
            "unique_id": self.unique_id,
        }

    @classmethod
    def from_wire_dict(cls, data: dict[str, Any]) -> PeerSpec:
        """Deserialize a :class:`PeerSpec` produced by :meth:`to_wire_dict`."""
        raw_accel = data.get("accelerator_type", AcceleratorType.NO_ACCEL.value)
        try:
            accel_type = (
                raw_accel
                if isinstance(raw_accel, AcceleratorType)
                else AcceleratorType(raw_accel)
            )
        except ValueError:
            accel_type = AcceleratorType.NO_ACCEL
        return cls(
            rank=int(data["rank"]),
            name=str(data["name"]),
            ip=str(data["ip"]),
            host_id=data.get("host_id"),
            pid=int(data["pid"]) if data.get("pid") is not None else None,
            accelerator_type=accel_type,
            accelerator_model=data.get("accelerator_model"),
            device_uuid=data.get("device_uuid"),
            node_rank=int(data["node_rank"])
            if data.get("node_rank") is not None
            else None,
            global_accelerator_ids=tuple(
                int(i) for i in (data.get("global_accelerator_ids") or ())
            ),
            unique_id=data.get("unique_id"),
        )


@dataclass
class ConnectionSpec:
    """Immutable metadata describing a multi-rank or 2-rank connection."""

    name: str
    peers: tuple[PeerSpec, ...]
    master_addr: str
    master_port: Optional[int] = None
    epoch: int = 0
    options: Optional[ConnectionOptions] = field(default=None)

    def __post_init__(self) -> None:
        """Validate peer uniqueness and normalize ``peers`` to a tuple."""
        if not isinstance(self.peers, tuple):
            self.peers = tuple(self.peers)
        names = [peer.name for peer in self.peers]
        assert len(names) == len(set(names)), (
            f"Peers in connection {self.name!r} must be unique; found duplicates in {names}."
        )

    @property
    def world_size(self) -> int:
        """Return total number of ranks in this connection."""
        return len(self.peers)

    def rank_of(self, name: str) -> int:
        """Return the rank for peer ``name``, or ``-1`` if absent."""
        for idx, peer in enumerate(self.peers):
            if peer.name == name:
                return idx
        return -1

    def same_configuration(self, other: object) -> bool:
        """Return whether ``other`` represents the same group membership, incarnations, and master."""
        if not isinstance(other, ConnectionSpec):
            return False
        return (
            self.name == other.name
            and self.master_addr == other.master_addr
            and self.world_size == other.world_size
            and [p.name for p in self.peers] == [p.name for p in other.peers]
            and [p.ip for p in self.peers] == [p.ip for p in other.peers]
            and [p.unique_id for p in self.peers] == [p.unique_id for p in other.peers]
            and [p.accelerator_type for p in self.peers]
            == [p.accelerator_type for p in other.peers]
            and [p.node_rank for p in self.peers] == [p.node_rank for p in other.peers]
        )

    def to_wire_dict(self) -> dict[str, Any]:
        """Serialize connection metadata for HTTP handshakes."""
        return {
            "name": self.name,
            "peers": [peer.to_wire_dict() for peer in self.peers],
            "master_addr": self.master_addr,
            "master_port": self.master_port,
            "epoch": self.epoch,
        }

    @classmethod
    def from_wire_dict(cls, data: dict[str, Any]) -> ConnectionSpec:
        """Deserialize a :class:`ConnectionSpec` produced by :meth:`to_wire_dict`."""
        return cls(
            name=str(data["name"]),
            peers=tuple(PeerSpec.from_wire_dict(p) for p in data["peers"]),
            master_addr=str(data["master_addr"]),
            master_port=int(data["master_port"])
            if data.get("master_port") is not None
            else None,
            epoch=int(data.get("epoch", 0)),
        )
