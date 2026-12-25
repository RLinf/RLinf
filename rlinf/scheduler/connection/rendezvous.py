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

"""Ray-cluster rendezvous for negotiating :class:`ConnectionSpec`, epochs, and ``TCPStore``.

Symmetric counterpart to :mod:`.http` (which negotiates 2-rank connections over
HTTP): :class:`ClusterRendezvous` resolves N-rank worker membership, liveness,
epoch barriers, and master ports through :class:`ConnectionManager` and
:class:`WorkerManager`.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import timedelta
from typing import TYPE_CHECKING, Optional

import torch.distributed as dist
from ray.exceptions import GetTimeoutError

from ...utils.logging import get_logger
from ..cluster import Cluster
from ..manager import ConnectionManager, WorkerInfo
from ..manager.manager import ManagerProxy
from ..transport import TransportError
from .connection import Connection
from .spec import ConnectionSpec, PeerSpec

if TYPE_CHECKING:
    from torch._C._distributed_c10d import Store

    from ..manager import WorkerManager
    from ..worker import Worker, WorkerAddress


class ClusterRendezvous:
    """Negotiate N-rank :class:`ConnectionSpec`, epochs, and ``TCPStore`` via Ray managers."""

    # Base poll interval (in ms) used to derive the time-based abort check cadence (0.1 s).
    RENDEZVOUS_ABORT_CHECK_INTERVAL: int = 100
    RENDEZVOUS_POLL_MIN_SLEEP_S: float = 0.001
    RENDEZVOUS_POLL_MAX_SLEEP_S: float = 0.05

    def __init__(
        self,
        cur_worker: Optional[Worker] = None,
        *,
        cur_worker_address: Optional[WorkerAddress] = None,
        conn_manager: Optional[ConnectionManager] = None,
        worker_manager: Optional[WorkerManager] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        """Bind rendezvous to ``cur_worker`` or explicit manager instances.

        Args:
            cur_worker: Owning worker when constructed on a Ray worker.
            cur_worker_address: Explicit worker address; defaults to
                ``cur_worker.worker_address``.
            conn_manager: Explicit :class:`ConnectionManager` or proxy;
                defaults to ``ConnectionManager.get_proxy()``.
            worker_manager: Explicit :class:`WorkerManager` or proxy;
                defaults to ``cur_worker.manager_proxy``.
            logger: Optional logger; defaults to ``cur_worker._logger`` or
                the module logger.
        """
        self._worker = cur_worker
        if cur_worker is not None:
            resolved_addr = (
                cur_worker_address
                if cur_worker_address is not None
                else cur_worker.worker_address
            )
            resolved_worker_manager = (
                worker_manager
                if worker_manager is not None
                else cur_worker.manager_proxy
            )
            resolved_logger = logger if logger is not None else cur_worker._logger
        else:
            resolved_addr = cur_worker_address
            resolved_worker_manager = worker_manager
            resolved_logger = logger if logger is not None else get_logger()
        assert resolved_addr is not None, (
            "ClusterRendezvous requires cur_worker or cur_worker_address."
        )
        assert resolved_worker_manager is not None, (
            f"Worker {resolved_addr.get_name()} has no WorkerManager proxy."
        )
        self._conn_manager: ConnectionManager = (
            conn_manager if conn_manager is not None else ConnectionManager.get_proxy()
        )
        self._worker_manager: WorkerManager = resolved_worker_manager
        self._cur_worker_address: WorkerAddress = resolved_addr
        self._map_lock = threading.RLock()
        self._name_conn_map: dict[str, Connection] = {}
        self._logger = resolved_logger

    def _get_worker_info_bounded(self, address: WorkerAddress) -> Optional[WorkerInfo]:
        """Fetch ``WorkerInfo`` through the manager with a bounded call timeout on Ray proxies."""
        if isinstance(self._worker_manager, ManagerProxy):
            return self._worker_manager.get_worker_info(
                address,
                _manager_call_timeout=Cluster.MANAGER_CALL_TIMEOUT_S,  # pyright: ignore[reportCallIssue]
            )
        return self._worker_manager.get_worker_info(address)

    def _get_connection_bounded(self, name: str) -> Optional[ConnectionSpec]:
        """Fetch ``ConnectionSpec`` through the manager with a bounded call timeout on Ray proxies."""
        if isinstance(self._conn_manager, ManagerProxy):
            return self._conn_manager.get_connection(
                name,
                _manager_call_timeout=Cluster.MANAGER_CALL_TIMEOUT_S,  # pyright: ignore[reportCallIssue]
            )
        return self._conn_manager.get_connection(name)

    @property
    def connection_manager(self) -> ConnectionManager:
        """Return the Ray proxy to the global :class:`ConnectionManager`."""
        return self._conn_manager

    @property
    def connect_timeout(self) -> timedelta:
        """Return the rendezvous connect timeout from ``RLINF_TIMEOUT``."""
        return Cluster.get_collective_timeout()

    @property
    def retry_warn_interval_s(self) -> float:
        """Return the warning cadence for retried async operations."""
        return Cluster.COLLECTIVE_RETRY_WARN_INTERVAL_S

    @staticmethod
    def default_name(workers: list[WorkerAddress]) -> str:
        """Return the deterministic connection name for an ordered worker list."""
        return "cg-" + "-".join(worker.get_name() for worker in workers)

    def create_connection(
        self,
        worker_addresses: list[WorkerAddress],
        name: Optional[str] = None,
        force_recreate: bool = False,
        start_work_queues: bool = True,
    ) -> Connection:
        """Return or lazily create a cluster :class:`Connection` and watch its peers."""
        conn_name = name or self.default_name(worker_addresses)
        with self._map_lock:
            if conn_name in self._name_conn_map and not force_recreate:
                return self._name_conn_map[conn_name]

            if force_recreate:
                self._name_conn_map.pop(conn_name, None)

        spec = self.get_existing_spec(conn_name)
        with self._map_lock:
            if conn_name in self._name_conn_map and not force_recreate:
                return self._name_conn_map[conn_name]
            conn = Connection.from_rendezvous(
                spec=spec,
                rendezvous=self,
                name=conn_name,
                worker_addresses=worker_addresses,
                cur_worker_address=self._cur_worker_address,
                worker=self._worker,
                sub_connection_factory=self.create_connection,
                start_work_queues=start_work_queues,
            )
            self._name_conn_map[conn_name] = conn

        concerned_workers = [
            addr for addr in worker_addresses if addr != self._cur_worker_address
        ]
        if concerned_workers:
            self._worker_manager.register_concerned_workers(
                watcher_worker=self._cur_worker_address,
                concerned_workers=concerned_workers,
            )
        return conn

    def get_local_connection(self, name: str) -> Optional[Connection]:
        """Return a cached local :class:`Connection` by name, or ``None``."""
        with self._map_lock:
            return self._name_conn_map.get(name)

    def snapshot_local_connections(self) -> list[tuple[str, Connection]]:
        """Return a thread-safe snapshot of ``(name, connection)`` pairs."""
        with self._map_lock:
            return list(self._name_conn_map.items())

    def reset_local_connection(self, name: str, *, peer_dead: bool = False) -> None:
        """Reset one local connection in place so concurrent callers never split-brain."""
        conn = self.get_local_connection(name)
        if conn is not None:
            conn.reset_on_failure(peer_dead=peer_dead)

    def reset_all_local_connections(
        self, *, peer_dead: bool = False, recreate_queues: bool = True
    ) -> None:
        """Reset every cached local connection in place."""
        with self._map_lock:
            conns = list(self._name_conn_map.values())
        for conn in conns:
            if conn is not None:
                conn.reset_on_failure(
                    peer_dead=peer_dead, recreate_queues=recreate_queues
                )

    def close_all_local_connections(self, *, peer_dead: bool = True) -> None:
        """Permanently close and remove every cached local connection on worker shutdown."""
        with self._map_lock:
            conns = list(self._name_conn_map.values())
            self._name_conn_map.clear()
        for conn in conns:
            if conn is not None:
                conn.close(peer_dead=peer_dead)

    def spec_is_fresh(self, spec: ConnectionSpec) -> bool:
        """Return whether every peer recorded in ``spec`` is alive with matching ``unique_id``."""
        for peer in spec.peers:
            if peer.address is None:
                continue
            try:
                current = self._get_worker_info_bounded(peer.address)
            except GetTimeoutError:
                return False
            if current is None or not current.alive:
                return False
            if (
                current.unique_id is not None
                and peer.unique_id is not None
                and current.unique_id != peer.unique_id
            ):
                return False
        return True

    def get_existing_spec(self, name: str) -> Optional[ConnectionSpec]:
        """Return an already-registered fresh :class:`ConnectionSpec`, or ``None``."""
        spec = self._conn_manager.get_connection(name)
        if spec is not None and not self.spec_is_fresh(spec):
            return None
        return spec

    def resolve_spec(
        self,
        name: str,
        worker_addresses: list[WorkerAddress],
        *,
        abort_event: Optional[threading.Event] = None,
        fail_fast_on_dead: bool = True,
    ) -> ConnectionSpec:
        """Resolve or register a fresh :class:`ConnectionSpec` for ``worker_addresses``.

        Rank 0 gathers live :class:`WorkerInfo` records and registers the spec in
        :class:`ConnectionManager`; non-master ranks wait until a fresh spec appears.
        """
        existing = self.get_existing_spec(name)
        if existing is not None:
            return existing

        master_address = worker_addresses[0]
        if self._cur_worker_address == master_address:
            if abort_event is not None and abort_event.is_set():
                raise TransportError(
                    f"Connection {name} spec resolution aborted before registration."
                )
            peers: list[PeerSpec] = []
            for idx, addr in enumerate(worker_addresses):
                info = self._wait_worker_info(
                    addr,
                    abort_event=abort_event,
                    fail_fast_on_dead=fail_fast_on_dead,
                )
                peers.append(PeerSpec.from_worker_info(idx, info))
            spec = ConnectionSpec(
                name=name,
                peers=tuple(peers),
                master_addr=peers[0].ip,
            )
            registered = self._conn_manager.register_connection(spec)
            if registered is None:
                raise TransportError(
                    f"Connection {name} registration rejected because a member incarnation is dead."
                )
            self._logger.debug(
                f"Connection {name} registered with peers: {[p.name for p in registered.peers]}"
            )
            return registered

        spec = self._wait_spec(
            name,
            abort_event=abort_event,
            worker_addresses=worker_addresses,
            fail_fast_on_dead=fail_fast_on_dead,
        )
        self._logger.debug(
            f"Connection {name} discovered with peers: {[p.name for p in spec.peers]}"
        )
        return spec

    def raise_if_rendezvous_should_abort(
        self,
        spec: ConnectionSpec,
        barrier_epoch: int,
        worker_addresses: list[WorkerAddress],
        on_stale_reset: Callable[[], None],
        *,
        abort_event: Optional[threading.Event] = None,
        joined_barrier: bool = True,
    ) -> None:
        """Abort rendezvous loops on out-of-band abort, epoch advance, peer death, or incarnation change."""
        if abort_event is not None and abort_event.is_set():
            on_stale_reset()
            if joined_barrier:
                self.advance_epoch(spec.name, expected_epoch=barrier_epoch)
            raise TransportError(
                f"Connection {spec.name} was aborted during rendezvous"
            )

        current_epoch = self._conn_manager.get_connection_epoch(spec.name)
        if current_epoch != barrier_epoch:
            on_stale_reset()
            raise TransportError(
                f"Connection {spec.name} was reset during rendezvous "
                f"(epoch {barrier_epoch} -> {current_epoch})"
            )

        from ..worker import Worker

        for address in worker_addresses:
            if address == self._cur_worker_address:
                continue
            info = self._worker_manager.get_worker_info(address)
            actor_alive = True
            if info is not None and info.alive and info.actor_name:
                try:
                    actor_alive = Worker.check_worker_alive(info.actor_name)
                except Exception:
                    actor_alive = True
            if info is None or not info.alive or not actor_alive:
                on_stale_reset()
                if joined_barrier:
                    self.advance_epoch(spec.name, expected_epoch=barrier_epoch)
                raise TransportError(
                    f"Peer {address.get_name()} became unreachable during "
                    f"rendezvous of connection {spec.name}"
                )
            recorded = next(
                (
                    p
                    for p in spec.peers
                    if p.address == address or p.name == address.get_name()
                ),
                None,
            )
            if (
                recorded is not None
                and recorded.unique_id
                and info.unique_id
                and info.unique_id != recorded.unique_id
            ):
                stale_unique_id = recorded.unique_id
                on_stale_reset()
                self._conn_manager.unregister_connection_if_stale(
                    spec.name, address, stale_unique_id
                )
                raise TransportError(
                    f"Peer {address.get_name()} was replaced by a new incarnation "
                    f"during rendezvous of connection {spec.name} "
                    f"(recorded unique_id={stale_unique_id!r}, "
                    f"current unique_id={info.unique_id!r}); "
                    "local connection state reset for retry"
                )

    def prepare_rendezvous(
        self,
        spec: ConnectionSpec,
        rank: int,
        worker_addresses: list[WorkerAddress],
        on_stale_reset: Callable[[], None],
        *,
        abort_event: Optional[threading.Event] = None,
    ) -> tuple[int, Optional[Store], int, bool]:
        """Run epoch barrier and master-port publication before blocking store connect.

        Returns ``(barrier_epoch, master_store_or_None, master_port, rank0_published_port)``.
        """
        connect_timeout = self.connect_timeout
        barrier_epoch = self._conn_manager.get_connection_epoch(spec.name)
        if spec.epoch != 0 and barrier_epoch != spec.epoch:
            on_stale_reset()
            raise TransportError(
                f"Connection {spec.name} spec epoch {spec.epoch} is stale "
                f"(current epoch {barrier_epoch}); retrying rendezvous"
            )
        rank0_published_master_port = False
        master_port: Optional[int] = None
        store: Optional[Store] = None

        try:
            if abort_event is not None and abort_event.is_set():
                self.raise_if_rendezvous_should_abort(
                    spec,
                    barrier_epoch,
                    worker_addresses,
                    on_stale_reset,
                    abort_event=abort_event,
                    joined_barrier=False,
                )
            if rank == 0:
                tcp_store = dist.TCPStore(  # pyright: ignore[reportPrivateImportUsage]
                    host_name=spec.master_addr,
                    port=0,
                    world_size=spec.world_size,
                    is_master=True,
                    timeout=connect_timeout,
                    wait_for_workers=False,
                )
                store = tcp_store
                master_port = tcp_store.port
                try:
                    self._conn_manager.set_master_port(
                        spec.name, master_port, epoch=barrier_epoch
                    )
                except ValueError as error:
                    on_stale_reset()
                    raise TransportError(
                        f"Connection {spec.name} was unregistered before master port "
                        f"could be published: {error}"
                    ) from error
                rank0_published_master_port = True

            self._conn_manager.join_connection_barrier(
                spec.name,
                barrier_epoch,
                self._cur_worker_address.get_name(),
            )
            barrier_count = self._conn_manager.get_connection_barrier_count(
                spec.name, barrier_epoch
            )
            abort_check_interval_s = self.RENDEZVOUS_ABORT_CHECK_INTERVAL / 1000.0
            warn_interval_s = Cluster.TIMEOUT_WARN_TIME / 1000.0
            start_time = time.monotonic()
            next_abort_check = start_time + abort_check_interval_s
            next_warn_time = start_time + warn_interval_s
            sleep_s = self.RENDEZVOUS_POLL_MIN_SLEEP_S
            while barrier_count < spec.world_size:
                if abort_event is not None and abort_event.is_set():
                    self.raise_if_rendezvous_should_abort(
                        spec,
                        barrier_epoch,
                        worker_addresses,
                        on_stale_reset,
                        abort_event=abort_event,
                    )
                time.sleep(sleep_s)
                sleep_s = min(sleep_s * 2.0, self.RENDEZVOUS_POLL_MAX_SLEEP_S)
                barrier_count = self._conn_manager.get_connection_barrier_count(
                    spec.name, barrier_epoch
                )
                now = time.monotonic()
                if now >= next_abort_check:
                    self.raise_if_rendezvous_should_abort(
                        spec,
                        barrier_epoch,
                        worker_addresses,
                        on_stale_reset,
                        abort_event=abort_event,
                    )
                    next_abort_check = now + abort_check_interval_s
                if now >= next_warn_time:
                    self._logger.warning(
                        f"Waiting for reconnect barrier of connection {spec.name}: "
                        f"{barrier_count}/{spec.world_size} joined for "
                        f"{int(now - start_time)} seconds"
                    )
                    next_warn_time = now + warn_interval_s

            if rank != 0:
                port_start = time.monotonic()
                port_deadline = port_start + connect_timeout.total_seconds()
                next_abort_check = port_start + abort_check_interval_s
                next_warn_time = port_start + warn_interval_s
                sleep_s = self.RENDEZVOUS_POLL_MIN_SLEEP_S
                while master_port is None:
                    if abort_event is not None and abort_event.is_set():
                        self.raise_if_rendezvous_should_abort(
                            spec,
                            barrier_epoch,
                            worker_addresses,
                            on_stale_reset,
                            abort_event=abort_event,
                        )
                    master_port = self._conn_manager.get_master_port(
                        spec.name, expected_epoch=barrier_epoch
                    )
                    if master_port is not None:
                        break
                    now = time.monotonic()
                    if now > port_deadline:
                        on_stale_reset()
                        self.advance_epoch(spec.name, expected_epoch=barrier_epoch)
                        raise TransportError(
                            f"Timed out waiting for master port of connection {spec.name} "
                            f"at epoch {barrier_epoch}"
                        )
                    time.sleep(sleep_s)
                    sleep_s = min(sleep_s * 2.0, self.RENDEZVOUS_POLL_MAX_SLEEP_S)
                    now = time.monotonic()
                    if now >= next_abort_check:
                        self.raise_if_rendezvous_should_abort(
                            spec,
                            barrier_epoch,
                            worker_addresses,
                            on_stale_reset,
                            abort_event=abort_event,
                        )
                        next_abort_check = now + abort_check_interval_s
                    if now >= next_warn_time:
                        self._logger.warning(
                            f"Waiting for master port for connection {spec.name} "
                            f"to be set for {int(now - port_start)} seconds"
                        )
                        next_warn_time = now + warn_interval_s

            if abort_event is not None and abort_event.is_set():
                self.raise_if_rendezvous_should_abort(
                    spec,
                    barrier_epoch,
                    worker_addresses,
                    on_stale_reset,
                    abort_event=abort_event,
                )
            if master_port is None:
                raise TransportError(
                    f"Expected resolved master port for connection {spec.name} at epoch "
                    f"{barrier_epoch}, got None."
                )
            self._logger.debug(
                f"Initializing transport for connection {spec.name}, "
                f"master address {spec.master_addr}, master port {master_port}, "
                f"world size {spec.world_size}, rank {rank}, epoch {barrier_epoch}"
            )
            return barrier_epoch, store, master_port, rank0_published_master_port
        except BaseException:
            if rank0_published_master_port:
                self._conn_manager.reset_master_port(
                    spec.name, expected_port=master_port, epoch=barrier_epoch
                )
            raise

    RENDEZVOUS_STORE_SLICE_TIMEOUT_S: float = 0.5

    @classmethod
    def connect_store(
        cls,
        spec: ConnectionSpec,
        store: Optional[Store],
        master_port: int,
        connect_timeout: timedelta,
        *,
        abort_event: Optional[threading.Event] = None,
        on_wait_slice: Optional[Callable[[], None]] = None,
    ) -> Store:
        """Connect non-master ``TCPStore`` and synchronize all ranks outside local locks."""
        if abort_event is not None and abort_event.is_set():
            raise TransportError(
                f"Connection {spec.name} aborted before TCPStore connect."
            )
        timeout_s = max(connect_timeout.total_seconds(), 0.1)
        if store is None:
            connect_deadline = time.monotonic() + timeout_s
            while True:
                if abort_event is not None and abort_event.is_set():
                    raise TransportError(
                        f"Connection {spec.name} aborted before TCPStore connect."
                    )
                remaining = connect_deadline - time.monotonic()
                if remaining <= 0:
                    raise TransportError(
                        f"Timed out connecting TCPStore for connection "
                        f"{spec.name} ({spec.master_addr}:{master_port})."
                    )
                slice_timeout = timedelta(
                    seconds=min(cls.RENDEZVOUS_STORE_SLICE_TIMEOUT_S, remaining)
                )
                try:
                    store = dist.TCPStore(  # pyright: ignore[reportPrivateImportUsage]
                        host_name=spec.master_addr,
                        port=master_port,
                        world_size=spec.world_size,
                        is_master=False,
                        timeout=slice_timeout,
                        wait_for_workers=False,
                    )
                    break
                except Exception:
                    if on_wait_slice is not None:
                        on_wait_slice()
                    if abort_event is not None and abort_event.is_set():
                        raise TransportError(
                            f"Connection {spec.name} aborted during TCPStore connect."
                        )
                    if time.monotonic() >= connect_deadline:
                        raise
            store.set_timeout(connect_timeout)

        if store.add("__rlinf_init_workers__", 1) == spec.world_size:
            store.set("__rlinf_init_ready__", "1")
        wait_deadline = time.monotonic() + timeout_s
        final_probe_timeout = timedelta(milliseconds=100)
        while True:
            if abort_event is not None and abort_event.is_set():
                raise TransportError(
                    f"Connection {spec.name} aborted while waiting for TCPStore barrier."
                )
            remaining = wait_deadline - time.monotonic()
            if remaining <= 0:
                try:
                    store.wait(["__rlinf_init_ready__"], final_probe_timeout)
                    return store
                except dist.DistStoreError:
                    pass
                raise TransportError(
                    f"Connection {spec.name} timed out waiting for TCPStore init barrier."
                )
            slice_timeout = timedelta(
                seconds=min(cls.RENDEZVOUS_STORE_SLICE_TIMEOUT_S, remaining)
            )
            try:
                store.wait(["__rlinf_init_ready__"], slice_timeout)
                return store
            except dist.DistStoreError:
                if on_wait_slice is not None:
                    on_wait_slice()
                if abort_event is not None and abort_event.is_set():
                    raise TransportError(
                        f"Connection {spec.name} aborted while waiting for TCPStore barrier."
                    )
                if time.monotonic() >= wait_deadline:
                    # A slow on_wait_slice() can push past wait_deadline even after
                    # peers finished writing __rlinf_init_ready__; probe once before failing.
                    try:
                        store.wait(["__rlinf_init_ready__"], final_probe_timeout)
                        return store
                    except dist.DistStoreError:
                        pass
                    raise

    def reset_master_port(
        self,
        name: str,
        expected_port: Optional[int] = None,
        epoch: Optional[int] = None,
    ) -> None:
        """Conditionally clear the published master port for ``name``."""
        self._conn_manager.reset_master_port(
            name, expected_port=expected_port, epoch=epoch
        )

    def advance_epoch(self, name: str, expected_epoch: Optional[int] = None) -> None:
        """Advance the connection epoch to force peers to resynchronize."""
        try:
            if expected_epoch is None:
                self._conn_manager.advance_connection_epoch(name)
            else:
                self._conn_manager.advance_connection_epoch(
                    name, expected_epoch=expected_epoch
                )
        except Exception:
            pass

    def _wait_worker_info(
        self,
        worker_address: WorkerAddress,
        *,
        abort_event: Optional[threading.Event] = None,
        fail_fast_on_dead: bool = True,
    ) -> WorkerInfo:
        """Wait for a LIVE :class:`WorkerInfo` up to ``RLINF_TIMEOUT``."""
        timeout_s = self.connect_timeout.total_seconds()
        start_time = time.monotonic()
        deadline = start_time + timeout_s
        warn_interval_s = Cluster.TIMEOUT_WARN_TIME / 1000.0
        next_warn_time = start_time + warn_interval_s
        sleep_s = self.RENDEZVOUS_POLL_MIN_SLEEP_S
        while True:
            if abort_event is not None and abort_event.is_set():
                raise TransportError(
                    f"Aborted waiting for worker {worker_address.get_name()} to be ready."
                )
            try:
                worker_info = self._get_worker_info_bounded(worker_address)
            except GetTimeoutError:
                worker_info = None
            if worker_info is not None and worker_info.alive:
                return worker_info
            if (
                fail_fast_on_dead
                and worker_info is not None
                and not worker_info.alive
                and not worker_info.auto_recovery
            ):
                raise TransportError(
                    f"Peer worker {worker_address.get_name()} is dead and auto-recovery is disabled."
                )
            now = time.monotonic()
            if now > deadline:
                raise TransportError(
                    f"Timed out waiting for worker {worker_address.get_name()} "
                    f"to be ready after {timeout_s}s; "
                    "aborting rendezvous for retry"
                )
            time.sleep(sleep_s)
            sleep_s = min(sleep_s * 2.0, self.RENDEZVOUS_POLL_MAX_SLEEP_S)
            now = time.monotonic()
            if now >= next_warn_time:
                self._logger.warning(
                    f"Waited {now - start_time:.1f} seconds for worker "
                    f"{worker_address.get_name()} to be ready..."
                )
                next_warn_time = now + warn_interval_s

    def _wait_spec(
        self,
        name: str,
        *,
        abort_event: Optional[threading.Event] = None,
        worker_addresses: Optional[list[WorkerAddress]] = None,
        fail_fast_on_dead: bool = True,
    ) -> ConnectionSpec:
        """Wait for a FRESH :class:`ConnectionSpec` up to ``RLINF_TIMEOUT``."""
        timeout_s = self.connect_timeout.total_seconds()
        start_time = time.monotonic()
        deadline = start_time + timeout_s
        warn_interval_s = Cluster.TIMEOUT_WARN_TIME / 1000.0
        dead_check_interval_s = self.RENDEZVOUS_ABORT_CHECK_INTERVAL / 1000.0
        next_dead_check = start_time
        next_warn_time = start_time + warn_interval_s
        sleep_s = self.RENDEZVOUS_POLL_MIN_SLEEP_S
        while True:
            if abort_event is not None and abort_event.is_set():
                raise TransportError(
                    f"Aborted waiting for connection {name} to be ready."
                )
            try:
                spec = self._get_connection_bounded(name)
            except GetTimeoutError:
                spec = None
            if spec is not None and self.spec_is_fresh(spec):
                return spec
            now = time.monotonic()
            if (
                fail_fast_on_dead
                and worker_addresses is not None
                and now >= next_dead_check
            ):
                next_dead_check = now + dead_check_interval_s
                for addr in worker_addresses:
                    if addr == self._cur_worker_address:
                        continue
                    try:
                        wi = self._get_worker_info_bounded(addr)
                    except GetTimeoutError:
                        continue
                    if wi is not None and not wi.alive and not wi.auto_recovery:
                        raise TransportError(
                            f"Peer worker {addr.get_name()} in connection "
                            f"{name} is dead and auto-recovery is disabled."
                        )
                now = time.monotonic()
            if now > deadline:
                raise TransportError(
                    f"Timed out waiting for connection {name} to be ready "
                    f"after {timeout_s}s; "
                    "aborting rendezvous for retry"
                )
            time.sleep(sleep_s)
            sleep_s = min(sleep_s * 2.0, self.RENDEZVOUS_POLL_MAX_SLEEP_S)
            now = time.monotonic()
            if now >= next_warn_time:
                self._logger.warning(
                    f"Waited {int(now - start_time)} seconds for connection "
                    f"{name} to be ready..."
                )
                next_warn_time = now + warn_interval_s
