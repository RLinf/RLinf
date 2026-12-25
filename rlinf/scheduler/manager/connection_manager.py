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

"""Global cluster manager for connection specifications, epochs, barriers, and HTTP discovery."""

import dataclasses
from typing import Optional

from ..connection.spec import ConnectionSpec
from ..trace import emit_scheduler_trace
from .manager import Manager
from .worker_manager import WorkerAddress


class ConnectionManager(Manager):
    """Global Ray manager storing :class:`ConnectionSpec` metadata, epochs, barriers, and HTTP endpoints."""

    MANAGER_NAME = "ConnectionManager"

    def __init__(self) -> None:
        """Initialize the ConnectionManager."""
        super().__init__()
        self._name_spec_map: dict[str, ConnectionSpec] = {}
        self._epochs: dict[str, int] = {}
        self._master_port_epochs: dict[str, int] = {}
        self._barrier_members: dict[tuple[str, int], set[str]] = {}
        self._http_endpoints: dict[str, str] = {}
        self._dead_unique_ids: set[str] = set()

    def _record_dead_unique_id(
        self,
        dead_worker_address: WorkerAddress,
        dead_unique_id: Optional[str],
    ) -> None:
        """Record a dead incarnation UID once and emit the corresponding trace."""
        if dead_unique_id and dead_unique_id not in self._dead_unique_ids:
            self._dead_unique_ids.add(dead_unique_id)
            emit_scheduler_trace(
                "coll_dead_uid_recorded",
                dead_addr=dead_worker_address.get_name(),
                dead_unique_id=dead_unique_id,
            )

    def register_connection(self, spec: ConnectionSpec) -> Optional[ConnectionSpec]:
        """Create or overwrite a :class:`ConnectionSpec` by name with a monotonic epoch.

        Overwriting an existing entry whose membership or incarnations changed
        advances the connection epoch
        and clears all barrier members so in-flight rendezvous retry cleanly.
        Rejects specs containing an incarnation already marked dead in this manager
        without disrupting any live replacement registration.
        """
        name = spec.name
        existing = self._name_spec_map.get(name)
        for peer in spec.peers:
            if peer.unique_id and peer.unique_id in self._dead_unique_ids:
                if existing is not None and any(
                    p.unique_id == peer.unique_id for p in existing.peers
                ):
                    self.unregister_connection(name)
                emit_scheduler_trace(
                    "coll_group_register_rejected",
                    pg_name=name,
                    dead_unique_id=peer.unique_id,
                    member_name=peer.name,
                )
                return None
        if existing is not None and spec.same_configuration(existing):
            # A concurrent registration must not discard peers already waiting
            # in this epoch. Explicit resets invalidate abandoned attempts.
            return existing
        self._name_spec_map[name] = spec
        current_epoch = self.advance_connection_epoch(name)
        spec = self._name_spec_map[name]
        emit_scheduler_trace(
            "coll_group_register",
            pg_name=name,
            epoch=current_epoch,
            members=[[p.name, p.unique_id] for p in spec.peers],
        )
        return spec

    def get_connection(self, name: str) -> Optional[ConnectionSpec]:
        """Return the registered :class:`ConnectionSpec` for ``name``, or ``None``."""
        return self._name_spec_map.get(name)

    def get_connection_epoch(self, name: str) -> int:
        """Return the latest reconnect epoch assigned to connection ``name`` (0 if unseen)."""
        return self._epochs.get(name, 0)

    def advance_connection_epoch(
        self,
        name: str,
        expected_epoch: Optional[int] = None,
    ) -> int:
        """Advance reconnect epoch for ``name`` and clear all of its barrier and port state.

        When ``expected_epoch`` is supplied, only advances if the current epoch
        still matches so a lagging peer cannot bump a newer epoch.
        """
        current_epoch = self._epochs.get(name, 0)
        if expected_epoch is not None and current_epoch != expected_epoch:
            return current_epoch
        new_epoch = current_epoch + 1
        self._epochs[name] = new_epoch
        self._master_port_epochs.pop(name, None)
        spec = self._name_spec_map.get(name)
        if spec is not None:
            self._name_spec_map[name] = dataclasses.replace(
                spec, epoch=new_epoch, master_port=None
            )
        for key in list(self._barrier_members.keys()):
            if key[0] == name:
                self._barrier_members.pop(key, None)
        emit_scheduler_trace(
            "coll_epoch_advance",
            pg_name=name,
            new_epoch=new_epoch,
        )
        return new_epoch

    def join_connection_barrier(
        self, name: str, epoch: int, worker_name: str, unique_id: str | None = None
    ) -> int:
        """Count each registered worker once, only in its current epoch."""
        spec = self._name_spec_map.get(name)
        if spec is None or spec.epoch != epoch:
            raise ValueError(f"Connection {name!r} is no longer at epoch {epoch}")
        peer = next((p for p in spec.peers if p.name == worker_name), None)
        if peer is None or (peer.unique_id and peer.unique_id != unique_id):
            raise ValueError(
                f"Worker {worker_name!r} with UID {unique_id!r} is not a member of "
                f"connection {name!r} at epoch {epoch}"
            )
        members = self._barrier_members.setdefault((name, epoch), set())
        members.add(worker_name)
        return len(members)

    def get_connection_barrier_count(self, name: str, epoch: int) -> int:
        """Return the number of joined workers for reconnect barrier ``(name, epoch)``."""
        return len(self._barrier_members.get((name, epoch), set()))

    def unregister_connection(
        self, name: str, expected_epoch: Optional[int] = None
    ) -> None:
        """Remove a registered connection, optionally guarded by ``expected_epoch``."""
        cur_epoch = self._epochs.get(name, 0)
        if expected_epoch is not None and cur_epoch != expected_epoch:
            return
        self._name_spec_map.pop(name, None)
        self._master_port_epochs.pop(name, None)
        new_epoch = cur_epoch + 1
        self._epochs[name] = new_epoch
        for key in list(self._barrier_members.keys()):
            if key[0] == name:
                self._barrier_members.pop(key, None)
        emit_scheduler_trace(
            "coll_group_unregister",
            pg_name=name,
            new_epoch=new_epoch,
        )

    def unregister_connection_if_stale(
        self,
        name: str,
        dead_worker_address: WorkerAddress,
        dead_unique_id: str,
    ) -> bool:
        """Atomically unregister ``name`` only if it still references the dead incarnation.

        Avoids the TOCTOU race where a replacement worker has already registered
        a fresh :class:`ConnectionSpec` under the same name.
        """
        self._record_dead_unique_id(dead_worker_address, dead_unique_id)
        spec = self._name_spec_map.get(name)
        if spec is None:
            return False

        dead_name = dead_worker_address.get_name()
        matched = next(
            (
                peer
                for peer in spec.peers
                if peer.address == dead_worker_address or peer.name == dead_name
            ),
            None,
        )
        if matched is None:
            return False

        if matched.unique_id and matched.unique_id != dead_unique_id:
            return False

        self.unregister_connection(name)
        return True

    def unregister_connections_by_worker_group(self, worker_group_name: str) -> int:
        """Remove all connections containing any peer from ``worker_group_name``."""
        removed = 0
        for name in list(self._name_spec_map.keys()):
            spec = self._name_spec_map[name]
            if any(
                peer.address is not None
                and peer.address.root_group_name == worker_group_name
                for peer in spec.peers
            ):
                self.unregister_connection(name)
                removed += 1
        return removed

    def unregister_connections_for_dead_worker(
        self,
        dead_worker_address: WorkerAddress,
        dead_unique_id: Optional[str] = None,
    ) -> int:
        """Atomically unregister all connections referencing a dead worker incarnation."""
        self._record_dead_unique_id(dead_worker_address, dead_unique_id)
        removed = 0
        for name in list(self._name_spec_map.keys()):
            if dead_unique_id is not None:
                if self.unregister_connection_if_stale(
                    name, dead_worker_address, dead_unique_id
                ):
                    removed += 1
            else:
                spec = self._name_spec_map.get(name)
                if spec is not None and any(
                    peer.address == dead_worker_address
                    or peer.name == dead_worker_address.get_name()
                    for peer in spec.peers
                ):
                    self.unregister_connection(name)
                    removed += 1
        return removed

    def get_related_worker_groups(self, worker_group_name: str) -> list[str]:
        """Return sorted worker group names sharing a connection with ``worker_group_name``."""
        related: set[str] = set()
        for spec in self._name_spec_map.values():
            contains_target = any(
                peer.address is not None
                and peer.address.root_group_name == worker_group_name
                for peer in spec.peers
            )
            if contains_target:
                related.update(
                    peer.address.root_group_name
                    for peer in spec.peers
                    if peer.address is not None
                )
        return sorted(related)

    def set_master_port(
        self,
        name: str,
        master_port: int,
        epoch: Optional[int] = None,
    ) -> None:
        """Publish the bound ``TCPStore`` master port for connection ``name``."""
        spec = self._name_spec_map.get(name)
        if spec is None:
            raise ValueError(f"Connection {name!r} does not exist.")
        current_epoch = self._epochs.get(name, 0)
        if epoch is not None and current_epoch != epoch:
            emit_scheduler_trace(
                "coll_port_rejected",
                pg_name=name,
                op="set",
                epoch=epoch,
                active_epoch=current_epoch,
            )
            raise ValueError(
                f"Connection {name!r} epoch mismatch when setting master port "
                f"(expected {epoch}, current {current_epoch})."
            )
        spec.master_port = master_port
        self._master_port_epochs[name] = current_epoch
        emit_scheduler_trace(
            "coll_port_set",
            pg_name=name,
            epoch=current_epoch,
            port=master_port,
        )

    def get_master_port(
        self,
        name: str,
        expected_epoch: Optional[int] = None,
    ) -> Optional[int]:
        """Return the published master port for connection ``name``, or ``None``."""
        spec = self._name_spec_map.get(name)
        if spec is None or spec.master_port is None:
            return None
        if expected_epoch is not None:
            current_epoch = self._epochs.get(name, 0)
            if (
                current_epoch != expected_epoch
                or self._master_port_epochs.get(name) != expected_epoch
            ):
                return None
        return spec.master_port

    def reset_master_port(
        self,
        name: str,
        expected_port: Optional[int] = None,
        epoch: Optional[int] = None,
    ) -> None:
        """Clear the published master port for connection ``name`` if present.

        When ``expected_port`` or ``epoch`` is provided, only clears the stored
        port if it still matches so late cleanup cannot wipe a port published by
        a newer epoch.
        """
        spec = self._name_spec_map.get(name)
        if spec is None:
            return
        if epoch is not None and self._master_port_epochs.get(name) != epoch:
            return
        if expected_port is None or spec.master_port == expected_port:
            spec.master_port = None
            self._master_port_epochs.pop(name, None)

    def register_http_endpoint(self, name: str, url: str) -> None:
        """Register a named worker HTTP server URL for cluster-wide discovery."""
        self._http_endpoints[name] = url

    def get_http_endpoint(self, name: str) -> Optional[str]:
        """Look up a registered HTTP server URL by ``name``, or ``None``."""
        return self._http_endpoints.get(name)

    def unregister_http_endpoint(
        self, name: str, expected_url: Optional[str] = None
    ) -> None:
        """Remove a registered HTTP server endpoint idempotently.

        When ``expected_url`` is provided, only removes the entry if its stored
        URL still matches so late teardown cannot evict a newer owner's endpoint.
        """
        if expected_url is None or self._http_endpoints.get(name) == expected_url:
            self._http_endpoints.pop(name, None)
