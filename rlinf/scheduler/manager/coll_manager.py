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

from typing import Optional

from ..trace import emit_scheduler_trace
from .manager import Manager
from .worker_manager import WorkerAddress, WorkerInfo


class CollectiveGroupInfo:
    """Metadata that stores information about a collective group."""

    def __init__(self, group_name: str, workers: list[WorkerInfo], master_addr: str):
        """Initialize the CollectiveGroupInfo.

        Args:
            group_name (str): The name of the collective group.
            workers (list[WorkerInfo]): List of WorkerInfo objects representing the workers in the collective
            master_addr (str): The address of the master node for the collective group.

        """
        self.group_name = group_name
        self.workers = workers
        self.master_addr = master_addr
        self.master_port: Optional[int] = None

        assert len(workers) == len(set(workers)), (
            f"Workers in collective group {group_name} must be unique. Found duplicates."
        )

        self.world_size = len(workers)

    def __eq__(self, other):
        """Check if two CollectiveGroupInfo instances are equal."""
        return (
            isinstance(other, CollectiveGroupInfo)
            and self.group_name == other.group_name
            and self.workers == other.workers
            and self.master_addr == other.master_addr
            and self.world_size == other.world_size
        )

    def __ne__(self, other):
        """Check if two CollectiveGroupInfo instances are not equal."""
        return not self.__eq__(other)


class CollectiveManager(Manager):
    """Global manager of collective metadata information."""

    MANAGER_NAME = "CollectiveManager"

    def __init__(self):
        """Initialize the CollectiveManager."""
        super().__init__()
        self._name_info_map: dict[str, CollectiveGroupInfo] = {}
        self._group_epoch_map: dict[str, int] = {}
        self._group_port_epoch_map: dict[str, int] = {}
        self._group_barrier_members: dict[tuple[str, int], set[str]] = {}

    def register_collective_group(self, group_info: CollectiveGroupInfo):
        """Create or overwrite a collective group with the given name.

        If a group with the same name already exists but has different
        workers (e.g. after a worker was replaced by a new incarnation),
        the old entry is silently overwritten.  This avoids the need for
        callers to race an explicit unregister before re-registering.

        Args:
            group_info (CollectiveGroupInfo): The collective group information to register.

        """
        group_name = group_info.group_name
        existing = self._name_info_map.get(group_name)
        current_epoch = self._group_epoch_map.setdefault(group_name, 0)
        has_stale_barrier = (group_name, current_epoch) in self._group_barrier_members
        self._name_info_map[group_name] = group_info
        if (existing is not None and existing != group_info) or has_stale_barrier:
            self.advance_collective_group_epoch(group_name)
        emit_scheduler_trace(
            "coll_group_register",
            pg_name=group_name,
            epoch=self._group_epoch_map.get(group_name, 0),
            members=[
                [wi.address.get_name(), wi.unique_id] for wi in group_info.workers
            ],
        )

    def get_collective_group(self, group_name: str) -> Optional[CollectiveGroupInfo]:
        """Get the collective group information by name.

        Args:
            group_name (str): The name of the collective group to retrieve.

        Returns:
            Optional[CollectiveGroupInfo]: The collective group information if found, otherwise None.

        """
        if group_name not in self._name_info_map:
            return None

        return self._name_info_map[group_name]

    def set_master_port_info(
        self, group_name: str, master_port: int, epoch: Optional[int] = None
    ):
        """Set the master port for a collective group.

        Args:
            group_name (str): The name of the collective group.
            master_port (int): The master port to set.
            epoch (Optional[int]): When provided, reject writes for stale epochs.

        """
        if group_name not in self._name_info_map:
            raise ValueError(f"Collective group {group_name} does not exist.")
        current_epoch = self._group_epoch_map.get(group_name, 0)
        if epoch is not None and epoch != current_epoch:
            emit_scheduler_trace(
                "coll_port_rejected",
                pg_name=group_name,
                op="set",
                epoch=epoch,
                active_epoch=current_epoch,
            )
            raise ValueError(
                f"Stale epoch {epoch} for collective group {group_name} "
                f"(current epoch is {current_epoch})."
            )
        self._name_info_map[group_name].master_port = master_port
        self._group_port_epoch_map[group_name] = current_epoch
        emit_scheduler_trace(
            "coll_port_set",
            pg_name=group_name,
            epoch=current_epoch,
            port=master_port,
        )

    def get_master_port_info(
        self, group_name: str, epoch: Optional[int] = None
    ) -> Optional[int]:
        """Get the master port for a collective group.

        Args:
            group_name (str): The name of the collective group.
            epoch (Optional[int]): When provided, only return a port published
                for this exact epoch.

        Returns:
            Optional[int]: The master port if set, otherwise None.

        """
        if group_name not in self._name_info_map:
            return None
        if epoch is not None:
            current_epoch = self._group_epoch_map.get(group_name, 0)
            if (
                current_epoch != epoch
                or self._group_port_epoch_map.get(group_name) != epoch
            ):
                return None
        return self._name_info_map[group_name].master_port

    def reset_master_port_info(
        self,
        group_name: str,
        expected_port: Optional[int] = None,
        epoch: Optional[int] = None,
    ):
        """Reset the master port for a collective group.

        Args:
            group_name (str): The name of the collective group.
            expected_port (Optional[int]): When provided, only clear the stored
                port if it still matches this value so a late cleanup cannot
                wipe a port published by a newer epoch.
            epoch (Optional[int]): When provided, only clear if the stored port
                belongs to this epoch.

        """
        if group_name in self._name_info_map:
            if (
                epoch is not None
                and self._group_port_epoch_map.get(group_name) != epoch
            ):
                return
            if (
                expected_port is None
                or self._name_info_map[group_name].master_port == expected_port
            ):
                self._name_info_map[group_name].master_port = None
                self._group_port_epoch_map.pop(group_name, None)

    def unregister_collective_group(
        self, group_name: str, expected_epoch: Optional[int] = None
    ):
        """Remove a collective group by name, optionally guarded by ``expected_epoch``."""
        cur_epoch = self._group_epoch_map.get(group_name, 0)
        if expected_epoch is not None and cur_epoch != expected_epoch:
            return
        self._name_info_map.pop(group_name, None)
        self._group_port_epoch_map.pop(group_name, None)
        new_epoch = cur_epoch + 1
        self._group_epoch_map[group_name] = new_epoch
        for key in list(self._group_barrier_members.keys()):
            if key[0] == group_name:
                self._group_barrier_members.pop(key, None)
        emit_scheduler_trace(
            "coll_group_unregister",
            pg_name=group_name,
            new_epoch=new_epoch,
        )

    def unregister_collective_group_if_stale(
        self,
        group_name: str,
        dead_worker_address: "WorkerAddress",
        dead_unique_id: str,
    ) -> bool:
        """Atomically unregister a collective group only if it still contains the dead incarnation.

        This avoids the TOCTOU race where a new group has already been
        registered under the same name by a replacement worker.

        Returns:
            True if the group was removed, False if it was skipped (already
            replaced or not found).
        """
        group_info = self._name_info_map.get(group_name)
        if group_info is None:
            return False

        matched = next(
            (wi for wi in group_info.workers if wi.address == dead_worker_address),
            None,
        )
        if matched is None:
            return False

        # If the group's worker has a different (newer) unique_id, the group
        # has already been replaced — do not remove it.
        if matched.unique_id and matched.unique_id != dead_unique_id:
            return False

        self.unregister_collective_group(group_name)
        return True

    def unregister_collective_groups_by_worker_group(
        self, worker_group_name: str
    ) -> int:
        """Remove all collective groups containing workers from a worker group.

        Args:
            worker_group_name (str): Root worker group name.

        Returns:
            int: Number of removed collective groups.
        """
        removed = 0
        group_names = list(self._name_info_map.keys())
        for group_name in group_names:
            group_info = self._name_info_map[group_name]
            if any(
                worker.address.root_group_name == worker_group_name
                for worker in group_info.workers
            ):
                self.unregister_collective_group(group_name)
                removed += 1
        return removed

    def unregister_collective_groups_for_dead_worker(
        self,
        dead_worker_address: "WorkerAddress",
        dead_unique_id: Optional[str] = None,
    ) -> int:
        """Atomically unregister all collective groups referencing a dead worker incarnation."""
        removed = 0
        for group_name in list(self._name_info_map.keys()):
            if dead_unique_id is not None:
                if self.unregister_collective_group_if_stale(
                    group_name, dead_worker_address, dead_unique_id
                ):
                    removed += 1
            else:
                group_info = self._name_info_map.get(group_name)
                if group_info is not None and any(
                    wi.address == dead_worker_address for wi in group_info.workers
                ):
                    self.unregister_collective_group(group_name)
                    removed += 1
        return removed

    def get_collective_group_epoch(self, group_name: str) -> int:
        """Get reconnect epoch for a collective group."""
        return self._group_epoch_map.get(group_name, 0)

    def advance_collective_group_epoch(
        self, group_name: str, expected_epoch: Optional[int] = None
    ) -> int:
        """Advance reconnect epoch and clear ALL of the group's barrier state.

        When ``expected_epoch`` is provided, only advance if the group's current
        epoch still equals ``expected_epoch`` so a delayed cleanup never bumps an
        already-rebuilt newer epoch.
        """
        cur_epoch = self._group_epoch_map.get(group_name, 0)
        if expected_epoch is not None and cur_epoch != expected_epoch:
            return cur_epoch
        new_epoch = cur_epoch + 1
        self._group_epoch_map[group_name] = new_epoch
        self._group_port_epoch_map.pop(group_name, None)
        if group_name in self._name_info_map:
            self._name_info_map[group_name].master_port = None
        for key in list(self._group_barrier_members.keys()):
            if key[0] == group_name:
                self._group_barrier_members.pop(key, None)
        emit_scheduler_trace(
            "coll_epoch_advance",
            pg_name=group_name,
            new_epoch=new_epoch,
        )
        return new_epoch

    def join_collective_group_barrier(
        self, group_name: str, epoch: int, worker_name: str
    ) -> int:
        """Join a reconnect barrier and return current joined member count."""
        key = (group_name, epoch)
        members = self._group_barrier_members.setdefault(key, set())
        members.add(worker_name)
        return len(members)

    def get_collective_group_barrier_count(self, group_name: str, epoch: int) -> int:
        """Get number of joined workers for a reconnect barrier."""
        return len(self._group_barrier_members.get((group_name, epoch), set()))

    def get_related_worker_groups(self, worker_group_name: str) -> list[str]:
        """Get worker groups related to collective groups containing the given worker group."""
        related_worker_groups: set[str] = set()
        for group_info in self._name_info_map.values():
            contains_target = any(
                worker.address.root_group_name == worker_group_name
                for worker in group_info.workers
            )
            if contains_target:
                related_worker_groups.update(
                    worker.address.root_group_name for worker in group_info.workers
                )
        return sorted(related_worker_groups)
