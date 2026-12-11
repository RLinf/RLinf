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

import threading
import time
from typing import Optional

from ray.exceptions import GetTimeoutError

from ..cluster import Cluster
from ..manager import CollectiveGroupInfo, CollectiveManager, WorkerInfo
from ..worker import Worker, WorkerAddress
from .collective_group import CollectiveGroup


class Collective:
    """The singleton class for managing and handling calls to local collective groups."""

    def __init__(self, cur_worker: Worker):
        """Initialize the Collective.

        Args:
            cur_worker (Worker): The current worker instance that will be used to manage collective groups.

        """
        self._name_group_map: dict[str, CollectiveGroup] = {}
        self._coll_manager = CollectiveManager.get_proxy()
        self._worker_manager = cur_worker.manager_proxy
        self._cur_worker_address = cur_worker.worker_address
        self._logger = cur_worker._logger

    def create_collective_group(
        self,
        worker_addresses: list[WorkerAddress],
        group_name: Optional[str] = None,
        force_recreate: bool = False,
    ) -> CollectiveGroup:
        """Create a collective group with the given workers and name. If the group already exists, it will return the existing group.

        Args:
            worker_addresses (List[WorkerAddress]): The list of workers to include in the collective group.
            group_name (str, optional): The name of the collective group. If None, a name will be generated based on the worker names.
            force_recreate (bool, optional): If True, the group will be recreated even if it already exists.

        Returns:
            CollectiveGroup: The created collective group.

        """
        if group_name is None:
            group_name = self._get_group_name(worker_addresses)

        # Already exists locally, return the existing group
        if group_name in self._name_group_map and not force_recreate:
            return self._name_group_map[group_name]

        if force_recreate:
            self._name_group_map.pop(group_name, None)

        # Check if the group already exists in the global collective manager.
        # Ignore stale entries whose recorded incarnations are no longer alive
        # so the new CollectiveGroup waits for fresh metadata on first use.
        group_info = self._coll_manager.get_collective_group(group_name)
        if group_info is not None and not self._group_info_is_fresh(group_info):
            group_info = None
        self._name_group_map[group_name] = CollectiveGroup(
            group_info, self, group_name, worker_addresses, self._cur_worker_address
        )
        concerned_workers = [
            worker_address
            for worker_address in worker_addresses
            if worker_address != self._cur_worker_address
        ]
        if len(concerned_workers) > 0:
            self._worker_manager.register_concerned_workers(
                watcher_worker=self._cur_worker_address,
                concerned_workers=concerned_workers,
            )
        return self._name_group_map[group_name]

    def _get_group_name(self, workers: list[WorkerAddress]):
        return "cg-" + "-".join([worker.get_name() for worker in workers])

    def reset_local_group(self, group_name: str, peer_dead: bool = False):
        """Reset one local collective-group in place; the cached entry is kept to avoid split-brain with concurrent callers.

        Args:
            group_name: Name of the collective group to reset.
            peer_dead: When True, skip the collective process-group teardown
                because the peer is known to be unreachable.
        """
        group = self._name_group_map.get(group_name)
        if group is not None:
            group.reset_on_failure(peer_dead=peer_dead)

    def reset_all_local_groups(
        self, peer_dead: bool = False, recreate_queues: bool = True
    ):
        """Reset all local collective-groups in place."""
        for group in list(self._name_group_map.values()):
            if group is not None:
                group.reset_on_failure(
                    peer_dead=peer_dead, recreate_queues=recreate_queues
                )

    def _get_worker_info_safe(
        self,
        worker_address: WorkerAddress,
        abort_event: Optional["threading.Event"] = None,
        fail_fast_on_dead: bool = True,
    ) -> WorkerInfo:
        """Busy wait for a LIVE worker info to be available.

        Dead workers are kept in the manager tree with ``alive=False`` so peers
        can still look up last-known info; when (re)building a collective
        group we must wait for the replacement incarnation to register,
        otherwise the group freezes a stale ``unique_id`` and later death
        notifications for that incarnation get mis-classified as stale.
        """
        from .multi_channel_pg import MCProcessGroupError

        deadline = time.monotonic() + Cluster.GROUP_MEMBERSHIP_WAIT_TIMEOUT_S
        count = 0
        while True:
            if abort_event is not None and abort_event.is_set():
                raise MCProcessGroupError(
                    f"Aborted waiting for worker {worker_address.get_name()} to be ready."
                )
            try:
                worker_info = self._worker_manager.get_worker_info(
                    worker_address,
                    _manager_call_timeout=Cluster.MANAGER_CALL_TIMEOUT_S,
                )
            except GetTimeoutError:
                # Slow manager; fall through to the deadline check and retry.
                worker_info = None
            if worker_info is not None and worker_info.alive:
                return worker_info
            if (
                fail_fast_on_dead
                and worker_info is not None
                and not worker_info.alive
                and not getattr(worker_info, "auto_recovery", False)
            ):
                raise MCProcessGroupError(
                    f"Peer worker {worker_address.get_name()} is dead and auto-recovery is disabled."
                )
            if time.monotonic() > deadline:
                raise MCProcessGroupError(
                    f"Timed out waiting for worker {worker_address.get_name()} "
                    f"to be ready after {Cluster.GROUP_MEMBERSHIP_WAIT_TIMEOUT_S}s; "
                    "aborting rendezvous for retry"
                )
            time.sleep(0.001)
            count += 1
            if count % Cluster.TIMEOUT_WARN_TIME == 0:
                self._logger.warning(
                    f"Waited {count / 1000} seconds for worker {worker_address.get_name()} to be ready..."
                )

    def _group_info_is_fresh(self, group_info: CollectiveGroupInfo) -> bool:
        """Check that every worker recorded in ``group_info`` is still the currently-alive incarnation at its address.

        Sibling of ``_get_worker_info_safe``'s alive gate, applied on the
        *non-master* side: even when ``CollectiveManager.get_collective_group``
        returns non-None, the entry can still pin a DEAD ``unique_id`` for a
        peer that has since crashed (the entry is rewritten only by the
        master's ``register_collective_group``, and that only fires after the
        master's death handler has run).  If we wrap such an entry in a
        ``CollectiveGroup`` and proceed, later death notifications mismatch
        the recorded ``unique_id`` and the retry loop never terminates.
        """
        for worker in group_info.workers:
            try:
                current = self._worker_manager.get_worker_info(
                    worker.address,
                    _manager_call_timeout=Cluster.MANAGER_CALL_TIMEOUT_S,
                )
            except GetTimeoutError:
                return False
            if current is None or not current.alive:
                return False
            if (
                current.unique_id is not None
                and worker.unique_id is not None
                and current.unique_id != worker.unique_id
            ):
                return False
        return True

    def _get_group_info_safe(
        self,
        group_name: str,
        abort_event: Optional["threading.Event"] = None,
        worker_addresses: Optional[list[WorkerAddress]] = None,
        fail_fast_on_dead: bool = True,
    ) -> CollectiveGroupInfo:
        """Busy wait for a FRESH group info to be available.

        Non-None is not sufficient; see ``_group_info_is_fresh`` for why.
        """
        from .multi_channel_pg import MCProcessGroupError

        deadline = time.monotonic() + Cluster.GROUP_MEMBERSHIP_WAIT_TIMEOUT_S
        count = 0
        while True:
            if abort_event is not None and abort_event.is_set():
                raise MCProcessGroupError(
                    f"Aborted waiting for collective group {group_name} to be ready."
                )
            try:
                group_info = self._coll_manager.get_collective_group(
                    group_name,
                    _manager_call_timeout=Cluster.MANAGER_CALL_TIMEOUT_S,
                )
            except GetTimeoutError:
                group_info = None
            if group_info is not None and self._group_info_is_fresh(group_info):
                return group_info
            if fail_fast_on_dead and worker_addresses is not None and count % 50 == 0:
                for addr in worker_addresses:
                    try:
                        wi = self._worker_manager.get_worker_info(
                            addr,
                            _manager_call_timeout=Cluster.MANAGER_CALL_TIMEOUT_S,
                        )
                    except GetTimeoutError:
                        continue
                    if (
                        wi is not None
                        and not wi.alive
                        and not getattr(wi, "auto_recovery", False)
                    ):
                        raise MCProcessGroupError(
                            f"Peer worker {addr.get_name()} in collective group "
                            f"{group_name} is dead and auto-recovery is disabled."
                        )
            if time.monotonic() > deadline:
                raise MCProcessGroupError(
                    f"Timed out waiting for collective group {group_name} to be "
                    f"ready after {Cluster.GROUP_MEMBERSHIP_WAIT_TIMEOUT_S}s; "
                    "aborting rendezvous for retry"
                )
            time.sleep(0.001)
            count += 1
            if count % Cluster.TIMEOUT_WARN_TIME == 0:
                self._logger.warning(
                    f"Waited {count // 1000} seconds for collective group {group_name} to be ready..."
                )
