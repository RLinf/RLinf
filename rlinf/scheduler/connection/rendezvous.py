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

"""Ray-cluster rendezvous for negotiating :class:`ConnectionSpec` and ``TCPStore``.

Symmetric counterpart to :mod:`.http` (which negotiates 2-rank connections over
HTTP): :class:`ClusterRendezvous` resolves N-rank worker membership and master
ports through :class:`ConnectionManager` and :class:`WorkerManager`.
"""

from __future__ import annotations

import contextlib
import time
from datetime import timedelta
from typing import TYPE_CHECKING, Optional

import torch.distributed as dist

from ..cluster import Cluster
from ..manager import ConnectionManager, WorkerInfo
from .spec import ConnectionSpec, PeerSpec

if TYPE_CHECKING:
    from ..worker import Worker, WorkerAddress


class ClusterRendezvous:
    """Negotiate N-rank :class:`ConnectionSpec` and ``TCPStore`` via Ray managers."""

    def __init__(self, cur_worker: Worker) -> None:
        """Bind rendezvous to ``cur_worker`` and its Ray manager proxies."""
        self._worker = cur_worker
        self._conn_manager = ConnectionManager.get_proxy()
        self._worker_manager = cur_worker.manager_proxy
        self._cur_worker_address = cur_worker.worker_address
        self._logger = cur_worker._logger

    @property
    def connection_manager(self) -> ConnectionManager:
        """Return the Ray proxy to the global :class:`ConnectionManager`."""
        return self._conn_manager

    @staticmethod
    def default_name(workers: list[WorkerAddress]) -> str:
        """Return the deterministic connection name for an ordered worker list."""
        return "cg-" + "-".join(worker.get_name() for worker in workers)

    def get_existing_spec(self, name: str) -> Optional[ConnectionSpec]:
        """Return an already-registered :class:`ConnectionSpec`, or ``None``."""
        return self._conn_manager.get_connection(name)

    def resolve_spec(
        self,
        name: str,
        worker_addresses: list[WorkerAddress],
    ) -> ConnectionSpec:
        """Resolve or register a :class:`ConnectionSpec` for ``worker_addresses``.

        Rank 0 gathers live :class:`WorkerInfo` records and registers the spec in
        :class:`ConnectionManager`; non-master ranks wait until the spec appears.
        """
        existing = self._conn_manager.get_connection(name)
        if existing is not None:
            return existing

        master_address = worker_addresses[0]
        if self._cur_worker_address == master_address:
            peers: list[PeerSpec] = []
            for idx, addr in enumerate(worker_addresses):
                info = self._wait_worker_info(addr)
                peers.append(PeerSpec.from_worker_info(idx, info))
            spec = ConnectionSpec(
                name=name,
                peers=tuple(peers),
                master_addr=peers[0].ip,
            )
            spec = self._conn_manager.register_connection(spec)
            self._logger.debug(
                f"Connection {name} registered with peers: {[p.name for p in spec.peers]}"
            )
            return spec

        spec = self._wait_spec(name)
        self._logger.debug(
            f"Connection {name} discovered with peers: {[p.name for p in spec.peers]}"
        )
        return spec

    def open_store(
        self,
        spec: ConnectionSpec,
        rank: int,
        timeout: timedelta,
    ) -> dist.Store:
        """Bind or connect the ``TCPStore`` for ``spec`` and synchronize all ranks."""
        if rank == 0:
            store = dist.TCPStore(
                host_name=spec.master_addr,
                port=0,
                world_size=spec.world_size,
                is_master=True,
                timeout=timeout,
                wait_for_workers=False,
            )
            master_port = store.port
            self._conn_manager.set_master_port(spec.name, master_port)
        else:
            master_port = self._wait_master_port(spec.name)
            store = dist.TCPStore(
                host_name=spec.master_addr,
                port=master_port,
                world_size=spec.world_size,
                is_master=False,
                timeout=timeout,
                wait_for_workers=False,
            )

        try:
            if store.add("__rlinf_init_workers__", 1) == spec.world_size:
                store.set("__rlinf_init_ready__", "1")
            store.wait(["__rlinf_init_ready__"], timeout)
        finally:
            if rank == 0:
                with contextlib.suppress(ValueError):
                    self._conn_manager.reset_master_port(spec.name)
        return store

    def _wait_worker_info(self, worker_address: WorkerAddress) -> WorkerInfo:
        count = 0
        while True:
            worker_info = self._worker_manager.get_worker_info(worker_address)
            if worker_info is not None:
                return worker_info
            time.sleep(0.001)
            count += 1
            if count % Cluster.TIMEOUT_WARN_TIME == 0:
                self._logger.warning(
                    f"Waited {count // 1000} seconds for worker {worker_address.get_name()} to be ready..."
                )

    def _wait_spec(self, name: str) -> ConnectionSpec:
        count = 0
        while True:
            spec = self._conn_manager.get_connection(name)
            if spec is not None:
                return spec
            time.sleep(0.001)
            count += 1
            if count % Cluster.TIMEOUT_WARN_TIME == 0:
                self._logger.warning(
                    f"Waited {count // 1000} seconds for connection {name} to be ready..."
                )

    def _wait_master_port(self, name: str) -> int:
        count = 0
        while True:
            port = self._conn_manager.get_master_port(name)
            if port is not None:
                return port
            time.sleep(0.001)
            count += 1
            if count % Cluster.TIMEOUT_WARN_TIME == 0:
                self._logger.warning(
                    f"Waited {count // 1000} seconds for master port of connection {name}..."
                )
