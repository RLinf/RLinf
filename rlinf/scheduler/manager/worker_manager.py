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

import bisect
import threading
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass

import ray

from rlinf.utils.logging import get_logger

from ..hardware import AcceleratorType, HardwareInfo
from ..trace import emit_scheduler_trace
from .manager import Manager


class WorkerAddress:
    """A class that describes the path to a worker in a WorkerGroup."""

    def __init__(self, root_group_name: str, ranks: int | Sequence[int] = ()):
        """Initialize the WorkerAddress.

        Args:
            root_group_name (str): The name of the root worker group.
            ranks (int | Sequence[int]): The ranks of the worker in the group. If a single integer is provided, it will be treated as a list with one element. If a sequence is provided, it means the path to the worker in the group.

        """
        assert ":" not in root_group_name, (
            "Root group name cannot contain ':' character."
        )
        if isinstance(ranks, int):
            ranks = [ranks]
        else:
            ranks = list(ranks)
        self.root_group_name = root_group_name
        self.rank_path = ranks
        self.rank = ranks[-1] if ranks else 0

    def get_name(self) -> str:
        """Convert the WorkerName to a string representation.

        Returns:
            str: The string representation of the worker name.

        """
        return self.root_group_name + "".join([f":{rank}" for rank in self.rank_path])

    def get_parent_rank(self) -> int:
        """Get the rank of the parent worker in the WorkerAddress.

        Returns:
            int: The rank of the parent worker, or 0 if this is the root worker.

        """
        return self.rank_path[-2] if len(self.rank_path) > 1 else 0

    def get_parent_address(self) -> "WorkerAddress":
        """Get the parent WorkerAddress by removing the last rank from the rank path.

        Returns:
            WorkerAddress: The parent WorkerAddress.

        """
        if len(self.rank_path) == 0:
            # I am Root!
            return None
        return WorkerAddress(self.root_group_name, self.rank_path[:-1])

    def get_child_address(self, rank: int) -> "WorkerAddress":
        """Get the child WorkerAddress by adding a new rank to the rank path.

        Args:
            rank (int): The rank of the child worker.

        Returns:
            WorkerAddress: The child WorkerAddress.

        """
        return WorkerAddress(self.root_group_name, self.rank_path + [rank])

    def __eq__(self, other: "WorkerAddress"):
        """Check if two WorkerAddress instances are equal."""
        if other is None:
            return False
        return (
            self.root_group_name == other.root_group_name
            and self.rank_path == other.rank_path
        )

    def __ne__(self, value):
        """Check if two WorkerAddress instances are not equal."""
        return not self.__eq__(value)

    def __lt__(self, other: "WorkerAddress"):
        """Check if two WorkerAddress instances are less than."""
        return (self.root_group_name, tuple(self.rank_path)) < (
            other.root_group_name,
            tuple(other.rank_path),
        )

    def __hash__(self):
        """Hash function for WorkerAddress."""
        return hash((self.root_group_name, tuple(self.rank_path)))

    @classmethod
    def from_name(cls, worker_name: str) -> "WorkerAddress":
        """Create a WorkerName instance from a string representation.

        Args:
            worker_name (str): The string representation of the worker name.

        Returns:
            WorkerAddress: An instance of WorkerAddress.

        """
        components = worker_name.split(":")
        root_group_name = components[0]
        ranks = [int(rank) for rank in components[1:]]
        return cls(root_group_name, ranks)

    @classmethod
    def from_parent_name_rank(cls, parent_name: str, rank: int) -> "WorkerAddress":
        """Create a WorkerName instance from a parent name and a rank.

        Args:
            parent_name (str): The name of the parent worker group.
            rank (int): The rank of the child worker.

        Returns:
            WorkerAddress: An instance of WorkerAddress.

        """
        parent_address = cls.from_name(parent_name)
        return parent_address.get_child_address(rank)


@dataclass
class WorkerInfo:
    """For local access to worker properties instead of calling remote functions of the Ray Actor."""

    address: "WorkerAddress"
    """WorkerAddress of the worker."""

    actor_name: str
    """Immutable Ray actor name used to retrieve the actor handle."""

    rank: int
    """Rank of the worker in the group."""

    group_world_size: int
    """World size of the worker group."""

    cluster_node_rank: int
    """Node ID where the worker is placed."""

    accelerator_type: AcceleratorType
    """Type of accelerator where the worker is placed."""

    accelerator_model: str
    """Model of accelerator where the worker is placed."""

    accelerator_rank: int
    """Accelerator ID where the worker is placed."""

    node_ip: str
    """IP address of the node where the worker is placed."""

    node_port: int
    """Port of the node where the worker is placed."""

    available_accelerators: list[int]
    """List of global accelerator IDs available to the worker."""

    hardware_infos: list[HardwareInfo]
    """List of hardware information available to the worker."""

    unique_id: str = ""
    """Unique identifier for this worker incarnation.  A new ID is generated
    every time a worker actor is created so that stale death notifications
    for a previous incarnation at the same address can be distinguished."""

    alive: bool = True
    """Whether the worker is still alive.  Set to ``False`` when the worker
    is scaled down or detected dead, instead of removing the entry from the
    manager, so that other workers can still look up the last-known info."""

    auto_recovery: bool = False
    """Whether the owner of this worker automatically restarts crashed ranks."""

    generation: int = 0
    """Monotonic per-address slot generation assigned by WorkerManager on registration."""

    restart_count: int = 0
    """Automatic restart attempt of this rank, zero on cold start."""

    def __hash__(self):
        """Hash function for WorkerInfo."""
        return self.address.__hash__()


class WorkerNode:
    """A tree structure to manage workers and their dependencies."""

    def __init__(self, worker_address: WorkerAddress, worker_info: WorkerInfo = None):
        """Initialize the WorkerNode.

        Args:
            worker_address (WorkerAddress): The address of the worker.
            worker_info (WorkerInfo): The information about the worker. Defaults to None.

        """
        self._worker_address = worker_address
        self._worker_info = worker_info
        self._nodes: list[WorkerNode] = []

    @classmethod
    def find_node(
        cls, root: "WorkerNode", worker_address: WorkerAddress
    ) -> "WorkerNode":
        """Find a worker node by its name in the tree structure.

        Args:
            root (WorkerNode): The root node of the worker tree.
            worker_address (WorkerAddress): The address of the worker to find.

        Returns:
            WorkerNode: The found worker node, or None if not found.

        """
        root_worker_name = root._worker_address.get_name()

        # Not in the this root
        if root_worker_name != worker_address.root_group_name:
            return None

        # Direct descendance of the root node
        if (
            len(worker_address.rank_path) == 0
            and root_worker_name == worker_address.root_group_name
        ):
            return root

        cur_node = root
        for rank in worker_address.rank_path:
            found = False
            for node in cur_node._nodes:
                if node._worker_address.rank == rank:
                    cur_node = node
                    found = True
                    break
            if not found:
                # If the node is not found, it means the worker is not registered
                return None

        return cur_node

    def add_child(self, rank: int, worker_info: WorkerInfo):
        """Add a child worker node to the current node.

        Args:
            rank (int): The rank of the child worker node.
            worker_info (WorkerInfo): The information about the child worker node.

        """
        child_address = self._worker_address.get_child_address(rank)
        child_node = WorkerNode(child_address, worker_info)

        # Maintain sorted order of child nodes based on their rank
        bisect.insort(self._nodes, child_node, key=lambda x: x._worker_address.rank)

    def remove_child(self, rank: int) -> bool:
        """Remove a child by rank.

        Args:
            rank (int): The rank of the child worker node.

        Returns:
            bool: True if the child was removed, False otherwise.
        """
        for i, node in enumerate(self._nodes):
            if node._worker_address.rank == rank:
                self._nodes.pop(i)
                return True
        return False

    def __str__(self):
        """Produce the string representation of the worker node tree."""
        tree = ""

        def _str_helper(node: "WorkerNode", depth: int = 0) -> str:
            indent = "  " * depth
            tree_str = f"{indent}{node._worker_address.get_name()}\n"
            for child in node._nodes:
                tree_str += _str_helper(child, depth + 1)
            return tree_str

        tree += _str_helper(self)
        return tree


class WorkerManager(Manager):
    """Global manager of worker and communication information."""

    MANAGER_NAME = "WorkerManager"
    manager = None

    def __init__(self, *, start_liveness_thread: bool = True):
        """Initialize the WorkerManager."""
        super().__init__()
        WorkerManager.manager = self
        self._logger = get_logger()
        self._root_workers: list[WorkerNode] = []
        # Map from concerned worker to watcher workers
        self._concerned_worker_map: dict[WorkerAddress, set[WorkerAddress]] = {}
        # Deaths that could not be delivered because the watcher itself was
        # unreachable at the time.  Flushed when the watcher becomes
        # reachable again (see ``_flush_pending_death_notifications``).  The
        # entry for a given watcher intentionally SURVIVES that watcher's
        # own ``unregister_concerned_worker`` so a restarted incarnation can
        # still consume the deaths it missed.
        self._pending_death_notifications: dict[
            WorkerAddress, list[tuple[WorkerAddress, str | None, int | None]]
        ] = {}
        self._slot_generations: dict[WorkerAddress, int] = {}
        self._fenced_generations: dict[WorkerAddress, int] = {}
        self._worker_lifecycle_locks: dict[WorkerAddress, threading.RLock] = {}
        self._known_dead_workers: set[WorkerAddress] = set()
        self._liveness_lock = threading.RLock()
        self._liveness_stop_event = threading.Event()
        self._liveness_thread: threading.Thread | None = None
        if start_liveness_thread:
            self._liveness_thread = threading.Thread(
                target=self._run_liveness_check_loop,
                name="worker-manager-liveness-check",
                daemon=True,
            )
            self._liveness_thread.start()

    def _iter_all_worker_infos(self) -> list[WorkerInfo]:
        infos: list[WorkerInfo] = []

        def walk(node: WorkerNode):
            if node._worker_info is not None:
                infos.append(node._worker_info)
            for child in node._nodes:
                walk(child)

        for root in self._root_workers:
            walk(root)
        return infos

    def _is_worker_actor_alive(self, actor_name: str) -> bool:
        from ..worker import Worker

        return Worker.check_worker_alive(actor_name)

    def _notify_concerned_workers(
        self,
        dead_worker_address: WorkerAddress,
        dead_unique_id: str | None = None,
        dead_generation: int | None = None,
        return_request_info: bool = False,
    ) -> tuple[str, int] | None:
        # Read without removing: the watcher is subscribed to the ADDRESS, not
        # to a specific incarnation, so its interest must survive across
        # restarts.  Popping here lost deaths of a replacement that died
        # before the watcher's retry loop re-invoked create_collective_group
        # and re-added itself.  Entries are still cleared when the watcher
        # itself is unregistered via unregister_concerned_worker.
        with self._liveness_lock:
            watcher_addresses = list(
                self._concerned_worker_map.get(dead_worker_address, set())
            )
        if len(watcher_addresses) == 0:
            return

        alive_watcher_addresses: list[WorkerAddress] = []
        alive_watcher_uids: dict[WorkerAddress, str | None] = {}
        alive_watcher_gens: dict[WorkerAddress, int | None] = {}
        deferred_watcher_addresses: list[WorkerAddress] = []
        for watcher_address in watcher_addresses:
            watcher_info = self.get_worker_info(watcher_address)
            watcher_alive = False
            if watcher_info is not None and watcher_info.alive:
                if not watcher_info.actor_name:
                    watcher_alive = True
                else:
                    try:
                        watcher_alive = self._is_worker_actor_alive(
                            watcher_info.actor_name
                        )
                    except (ray.exceptions.RayError, ValueError, RuntimeError, OSError):
                        watcher_alive = False
            if not watcher_alive:
                # Watcher is itself mid-restart (or permanently gone).  We
                # CANNOT drop the notification: if we do, the central
                # ``ConnectionSpec`` recording the dead peer's
                # ``unique_id`` will never be torn down (only the handler on a
                # live watcher calls ``unregister_connection[_if_stale]``),
                # and the watcher's replacement will later fetch that stale
                # entry via ``ConnectionManager.get_connection`` and
                # wedge on a never-matching epoch.  Buffer instead and flush
                # when the watcher is reachable again.
                deferred_watcher_addresses.append(watcher_address)
                continue
            alive_watcher_addresses.append(watcher_address)
            alive_watcher_uids[watcher_address] = watcher_info.unique_id
            alive_watcher_gens[watcher_address] = (
                watcher_info.generation if watcher_info.generation > 0 else None
            )

        if deferred_watcher_addresses:
            with self._liveness_lock:
                for watcher_address in deferred_watcher_addresses:
                    pending = self._pending_death_notifications.setdefault(
                        watcher_address, []
                    )
                    pending.append(
                        (dead_worker_address, dead_unique_id, dead_generation)
                    )
                    emit_scheduler_trace(
                        "wm_death_notify_deferred",
                        watcher_addr=watcher_address.get_name(),
                        dead_addr=dead_worker_address.get_name(),
                        dead_unique_id=dead_unique_id,
                        dead_generation=dead_generation,
                    )

        if len(alive_watcher_addresses) == 0:
            return None

        from ..worker import Worker

        if return_request_info:
            # Enqueue commands with no_return=False WITHOUT waiting inside this
            # single-threaded WorkerManager actor (waiting here would deadlock if
            # a watcher calls back into WorkerManager during death handling).
            import uuid

            from ..worker.worker import WorkerCMD, WorkerCMDType

            request_id = uuid.uuid4().hex
            cmd_manager = Worker.get_cmd_manager()
            for watcher_address in alive_watcher_addresses:
                cmd = WorkerCMD(
                    id=request_id,
                    function_name="on_concerned_worker_death",
                    args=(),
                    kwargs={
                        "dead_worker_address": dead_worker_address,
                        "dead_unique_id": dead_unique_id,
                        "dead_generation": dead_generation,
                    },
                    type=WorkerCMDType.INVOKE,
                    no_return=False,
                    target_unique_id=alive_watcher_uids.get(watcher_address),
                    target_generation=alive_watcher_gens.get(watcher_address),
                )
                cmd_manager.put_command(watcher_address, cmd, requester_address=None)
            return (request_id, len(alive_watcher_addresses))

        Worker.dispatch_worker_cmd(
            function_name="on_concerned_worker_death",
            worker_addresses=alive_watcher_addresses,
            kwargs={
                "dead_worker_address": dead_worker_address,
                "dead_unique_id": dead_unique_id,
                "dead_generation": dead_generation,
            },
            no_return=True,
            target_unique_ids=alive_watcher_uids,
            target_generations=alive_watcher_gens,
        )
        return None

    def _flush_pending_death_notifications(
        self, watcher_address: WorkerAddress
    ) -> None:
        """Deliver deaths that arrived while ``watcher_address`` was unreachable.

        Called when the watcher (re-)subscribes via ``register_concerned_workers``.
        By that point the watcher has rebuilt its local ``_name_group_map``
        (the call happens from ``Collective.create_collective_group``), so the
        dispatched ``on_concerned_worker_death`` handler has something to walk
        and can tear down the stale central ``CollectiveGroupInfo`` via
        ``unregister_collective_group_if_stale``.

        If the watcher is STILL unreachable we put the buffer back; the next
        registration (or the next death event) will retry.
        """
        with self._liveness_lock:
            pending = self._pending_death_notifications.pop(watcher_address, None)
        if not pending:
            return

        watcher_info = self.get_worker_info(watcher_address)
        watcher_alive = False
        if watcher_info is not None and watcher_info.alive:
            if not watcher_info.actor_name:
                watcher_alive = True
            else:
                try:
                    watcher_alive = self._is_worker_actor_alive(watcher_info.actor_name)
                except (ray.exceptions.RayError, ValueError, RuntimeError, OSError):
                    watcher_alive = False
        if not watcher_alive:
            with self._liveness_lock:
                existing = self._pending_death_notifications.setdefault(
                    watcher_address, []
                )
                # Preserve original ordering: prepend the unconsumed events.
                existing[:0] = pending
            return

        from ..worker import Worker

        emit_scheduler_trace(
            "wm_death_notify_flushed",
            watcher_addr=watcher_address.get_name(),
            count=len(pending),
        )
        watcher_gen = watcher_info.generation if watcher_info.generation > 0 else None
        for dead_address, dead_unique_id, dead_generation in pending:
            Worker.dispatch_worker_cmd(
                function_name="on_concerned_worker_death",
                worker_addresses=[watcher_address],
                kwargs={
                    "dead_worker_address": dead_address,
                    "dead_unique_id": dead_unique_id,
                    "dead_generation": dead_generation,
                },
                no_return=True,
                target_unique_ids={watcher_address: watcher_info.unique_id},
                target_generations={watcher_address: watcher_gen},
            )

    def _get_worker_lifecycle_lock(
        self, worker_address: WorkerAddress
    ) -> threading.RLock:
        with self._liveness_lock:
            return self._worker_lifecycle_locks.setdefault(
                worker_address, threading.RLock()
            )

    def _can_batch_liveness_check(self) -> bool:
        """Return True when liveness checks can safely use batched ``list_actors``."""
        from ..worker import Worker

        if "_is_worker_actor_alive" in self.__dict__:
            return False
        if (
            getattr(type(self), "_is_worker_actor_alive", None)
            is not _DEFAULT_IS_WORKER_ACTOR_ALIVE
        ):
            return False
        return Worker._is_default_check_worker_alive()

    def _run_liveness_check_loop(self):
        from ..worker import Worker

        while not self._liveness_stop_event.is_set():
            # Snapshot under the lock, then check aliveness without it; list_actors can take hundreds of ms.
            with self._liveness_lock:
                candidates = [
                    (info.address, info.actor_name, info.unique_id)
                    for info in self._iter_all_worker_infos()
                    if info.alive
                    and info.actor_name
                    and info.address not in self._known_dead_workers
                ]

            confirmed_dead: list[tuple[WorkerAddress, str | None]] = []

            if candidates:
                can_batch = self._can_batch_liveness_check()
                alive_names = Worker.list_alive_worker_names() if can_batch else None
                if alive_names is not None:
                    for address, actor_name, unique_id in candidates:
                        if self._liveness_stop_event.is_set():
                            break
                        if actor_name in alive_names:
                            continue
                        # Confirm before declaring dead so transiently restarting
                        # or truncated actors are never falsely unregistered.
                        try:
                            if self._is_worker_actor_alive(actor_name):
                                continue
                        except (
                            ray.exceptions.RayError,
                            ValueError,
                            RuntimeError,
                            OSError,
                        ):
                            continue
                        confirmed_dead.append((address, unique_id))
                else:
                    # If batching was enabled but returned None, the Ray State API /
                    # dashboard is unavailable; query GCS directly to avoid N failed
                    # dashboard HTTP requests per tick.
                    alive_check = (
                        Worker._check_worker_alive_via_gcs
                        if can_batch
                        else self._is_worker_actor_alive
                    )
                    for address, actor_name, unique_id in candidates:
                        if self._liveness_stop_event.is_set():
                            break
                        try:
                            if alive_check(actor_name):
                                continue
                        except (
                            ray.exceptions.RayError,
                            ValueError,
                            RuntimeError,
                            OSError,
                        ):
                            continue
                        confirmed_dead.append((address, unique_id))

            for address, unique_id in confirmed_dead:
                self.unregister_worker(address, unique_id=unique_id)

            self._liveness_stop_event.wait(0.5)

    def get_min_valid_generation(self, worker_address: WorkerAddress) -> int:
        """Return the minimum generation still valid for ``worker_address``.

        When generation ``g`` is active, returns ``g``. Once ``g`` is
        unregistered, returns ``g + 1`` so generation ``g`` is fenced before
        any replacement registers.
        """
        with self._liveness_lock:
            fenced = self._fenced_generations.get(worker_address, 0)
            active = self._slot_generations.get(worker_address, 0)
            return max(fenced + 1, active) if fenced > 0 else active

    def register_worker(
        self, worker_address: WorkerAddress, worker_info: WorkerInfo
    ) -> int:
        """Register a new worker in the worker manager and assign a monotonic generation.

        Args:
            worker_address (WorkerAddress): The address of the worker to register.
            worker_info (WorkerInfo): The information about the worker to register.

        Returns:
            int: The strictly increasing slot generation assigned to this incarnation.

        """
        worker_info.alive = True
        lifecycle_lock = self._get_worker_lifecycle_lock(worker_address)
        with lifecycle_lock:
            with self._liveness_lock:
                self._known_dead_workers.discard(worker_address)
                new_generation = self._slot_generations.get(worker_address, 0) + 1
                self._slot_generations[worker_address] = new_generation
                worker_info.generation = new_generation
                # Find the parent node or create a new root node if no parent is specified
                parent_address = worker_address.get_parent_address()
                rank = worker_address.rank
                inserted = False
                if parent_address is None:
                    self._root_workers.append(WorkerNode(parent_address, worker_info))
                    inserted = True
                else:
                    for root in self._root_workers:
                        existing_node = WorkerNode.find_node(root, worker_address)
                        if existing_node is not None:
                            existing_node._worker_info = worker_info
                            inserted = True
                            break
                        node = WorkerNode.find_node(root, parent_address)
                        if node is not None:
                            node.add_child(rank, worker_info)
                            inserted = True
                            break

                    if not inserted:
                        # Create a new root node if the parent is not found
                        root = WorkerNode(parent_address)
                        assert len(root._nodes) == 0, (
                            f"Root node {root._worker_address.get_name()} already has children."
                        )
                        root.add_child(rank, worker_info)
                        self._root_workers.append(root)

            import ray

            if ray.is_initialized():
                from .command_manager import CommandManager

                try:
                    # Sync so CommandManager already knows (unique_id, generation)
                    # before callers can dispatch fenced commands (e.g. scale_up -> update_state).
                    # CommandManager never calls back into WorkerManager, so this cannot deadlock.
                    CommandManager.get_proxy(no_wait=True).register_worker(
                        worker_address,
                        worker_info.unique_id,
                        generation=new_generation,
                    )
                except (ray.exceptions.RayError, ValueError, RuntimeError) as exc:
                    self._logger.debug(
                        f"Failed to register worker {worker_address.get_name()} "
                        f"with CommandManager: {exc}"
                    )
            emit_scheduler_trace(
                "worker_register",
                addr=worker_address.get_name(),
                group_name=worker_address.root_group_name,
                rank=worker_address.rank,
                unique_id=worker_info.unique_id,
                generation=new_generation,
            )
            return new_generation

    def get_worker_info(self, worker_address: WorkerAddress) -> WorkerInfo | None:
        """Get the worker information by its address.

        Args:
            worker_address (WorkerAddress): The address of the worker to retrieve.

        Returns:
            WorkerInfo: The information about the worker. Returns None if the worker is not found.

        """
        with self._liveness_lock:
            node = self._find_worker_node_locked(worker_address)
            return node._worker_info if node is not None else None

    def _find_worker_node_locked(self, address: WorkerAddress) -> WorkerNode | None:
        for root in self._root_workers:
            node = WorkerNode.find_node(root, address)
            if node is not None:
                return node
        return None

    def update_worker_info(
        self, worker_address: WorkerAddress, worker_info: WorkerInfo
    ):
        """Update worker information for the currently active incarnation."""
        lifecycle_lock = self._get_worker_lifecycle_lock(worker_address)
        with lifecycle_lock:
            with self._liveness_lock:
                for root in self._root_workers:
                    node = WorkerNode.find_node(root, worker_address)
                    if node is not None:
                        current = node._worker_info
                        if current is None:
                            node._worker_info = worker_info
                            emit_scheduler_trace(
                                "worker_update_accepted",
                                addr=worker_address.get_name(),
                                unique_id=worker_info.unique_id,
                            )
                            return
                        if not current.alive:
                            emit_scheduler_trace(
                                "worker_update_rejected",
                                addr=worker_address.get_name(),
                                unique_id=worker_info.unique_id,
                                current_unique_id=current.unique_id,
                                generation=worker_info.generation,
                                current_generation=current.generation,
                                reason="dead",
                            )
                            return
                        if (
                            worker_info.generation > 0
                            and current.generation > 0
                            and worker_info.generation < current.generation
                        ):
                            emit_scheduler_trace(
                                "worker_update_rejected",
                                addr=worker_address.get_name(),
                                unique_id=worker_info.unique_id,
                                current_unique_id=current.unique_id,
                                generation=worker_info.generation,
                                current_generation=current.generation,
                                reason="stale_generation",
                            )
                            return
                        if (
                            worker_info.unique_id is not None
                            and current.unique_id is not None
                            and current.unique_id != worker_info.unique_id
                        ):
                            emit_scheduler_trace(
                                "worker_update_rejected",
                                addr=worker_address.get_name(),
                                unique_id=worker_info.unique_id,
                                current_unique_id=current.unique_id,
                                generation=worker_info.generation,
                                current_generation=current.generation,
                                reason="stale_unique_id",
                            )
                            return
                        if worker_info.generation == 0 and current.generation > 0:
                            worker_info.generation = current.generation
                        node._worker_info = worker_info
                        emit_scheduler_trace(
                            "worker_update_accepted",
                            addr=worker_address.get_name(),
                            unique_id=worker_info.unique_id,
                            generation=worker_info.generation,
                        )
                        return
                raise ValueError(f"Worker {worker_address.get_name()} not found.")

    @staticmethod
    def _clear_dead_subtree_auto_recovery(node: WorkerNode) -> None:
        """Disable ``auto_recovery`` on non-alive entries in ``node``'s subtree."""
        if node._worker_info is not None and not node._worker_info.alive:
            node._worker_info.auto_recovery = False
        for child in node._nodes:
            WorkerManager._clear_dead_subtree_auto_recovery(child)

    def clear_worker_auto_recovery(self, worker_address: WorkerAddress) -> None:
        """Disable ``auto_recovery`` on a dead worker and its dead descendants."""
        with self._liveness_lock:
            for root in self._root_workers:
                node = WorkerNode.find_node(root, worker_address)
                if node is not None:
                    self._clear_dead_subtree_auto_recovery(node)
                    return

    def unregister_worker(
        self,
        worker_address: WorkerAddress,
        unique_id: str | None = None,
        generation: int | None = None,
        return_notify_request: bool = False,
        clear_auto_recovery: bool = False,
    ) -> tuple[str, int] | None:
        """Mark a worker as dead in the worker manager.

        The worker node is kept in the tree (with ``alive=False``) so that
        other workers can still look up its last-known info (e.g. for master
        address resolution).  The node can later be revived by
        ``register_worker`` if a replacement worker is spawned at the same
        address.

        Args:
            worker_address (WorkerAddress): The address of the worker to mark dead.
            unique_id (str | None): Incarnation ID of the worker being marked
                dead.  When provided, the unregister is skipped if the current
                incarnation at this address has a different ID (i.e. a newer
                replacement has already been spawned).
            generation (int | None): Optional monotonic slot generation of the
                incarnation being marked dead; stale generations are ignored.
            return_notify_request (bool): When True, enqueue death notifications
                with ``no_return=False`` and return ``(request_id, count)`` so the
                caller can wait outside this single-threaded manager actor.
            clear_auto_recovery (bool): When True (permanent removal such as
                ``scale_down``, ``PRUNE``, or ``shutdown``), clear
                ``WorkerInfo.auto_recovery`` so peers fail fast instead of
                waiting for a recovery that will not happen.
        """
        return self.unregister_workers(
            [(worker_address, unique_id, generation)],
            return_notify_request=return_notify_request,
            clear_auto_recovery=clear_auto_recovery,
        ).get(worker_address)

    def unregister_workers(
        self,
        workers: list[tuple[WorkerAddress, str | None, int | None]],
        return_notify_request: bool = False,
        clear_auto_recovery: bool = False,
    ) -> dict[WorkerAddress, tuple[str, int] | None]:
        """Retire a batch before notifying surviving watchers.

        Args:
            workers: Addresses, instance IDs and slot generations to retire.
            return_notify_request: Return request IDs for callers to await.
            clear_auto_recovery: Clear recovery eligibility on permanent removal.

        Returns:
            Retired addresses mapped to notification requests, or None when no
            reply is expected. Missing or mismatched instances are omitted so
            the caller can retry registration races after termination.
        """
        retired: list[tuple[WorkerAddress, str | None, int | None]] = []
        responses: dict[WorkerAddress, tuple[str, int] | None] = {}
        live_descendants: list[tuple[WorkerAddress, str | None, int | None]] = []

        def collect_live_descendants(parent: WorkerNode) -> None:
            for child in parent._nodes:
                info = child._worker_info
                if info is not None and info.alive:
                    live_descendants.append(
                        (child._worker_address, info.unique_id, info.generation or None)
                    )
                collect_live_descendants(child)

        # Lock in a stable order across overlapping shutdowns and fence replacements
        # until the old instances' commands have been removed.
        with ExitStack() as locks:
            for address in sorted(
                {addr for addr, _, _ in workers}, key=WorkerAddress.get_name
            ):
                locks.enter_context(self._get_worker_lifecycle_lock(address))

            with self._liveness_lock:
                for address, unique_id, generation in workers:
                    node = self._find_worker_node_locked(address)
                    if node is None or node._worker_info is None:
                        if unique_id is not None:
                            continue
                    else:
                        info = node._worker_info
                        if unique_id is not None and info.unique_id != unique_id:
                            continue
                        if (
                            generation is not None
                            and info.generation > 0
                            and info.generation != generation
                        ):
                            continue
                        if not info.alive:
                            if clear_auto_recovery:
                                self._clear_dead_subtree_auto_recovery(node)
                            responses[address] = None
                            continue
                        if clear_auto_recovery:
                            info.auto_recovery = False
                        unique_id = info.unique_id
                        if info.generation > 0:
                            generation = info.generation
                            self._fenced_generations[address] = max(
                                self._fenced_generations.get(address, 0), generation
                            )
                        info.alive = False
                        collect_live_descendants(node)
                    self._known_dead_workers.add(address)
                    self.unregister_concerned_worker(address)
                    retired.append((address, unique_id, generation))

            if not retired:
                return responses

            for address, unique_id, generation in retired:
                emit_scheduler_trace(
                    "worker_unregister",
                    addr=address.get_name(),
                    group_name=address.root_group_name,
                    rank=address.rank,
                    unique_id=unique_id,
                    generation=generation,
                )

            if ray.is_initialized():
                from .command_manager import CommandManager
                from .connection_manager import ConnectionManager

                for address, unique_id, _ in retired:
                    try:
                        ConnectionManager.get_proxy(
                            no_wait=True
                        ).unregister_connections_for_dead_worker(
                            address, dead_unique_id=unique_id
                        )
                    except (ray.exceptions.RayError, ValueError, RuntimeError) as exc:
                        self._logger.debug(
                            f"Failed to unregister connections for dead worker "
                            f"{address.get_name()}: {exc}"
                        )
                try:
                    CommandManager.get_proxy(no_wait=True).unregister_workers(retired)
                except (ray.exceptions.RayError, ValueError, RuntimeError) as exc:
                    self._logger.debug(
                        f"Failed to unregister the worker batch from CommandManager: {exc}"
                    )

            for address, unique_id, generation in retired:
                responses[address] = self._notify_concerned_workers(
                    address,
                    dead_unique_id=unique_id,
                    dead_generation=generation,
                    return_request_info=return_notify_request,
                )

        if live_descendants:
            self.unregister_workers(
                live_descendants, clear_auto_recovery=clear_auto_recovery
            )
        return responses

    def register_concerned_workers(
        self, watcher_worker: WorkerAddress, concerned_workers: list[WorkerAddress]
    ):
        """Register workers that should notify watcher_worker when they die."""
        with self._liveness_lock:
            for worker_address in concerned_workers:
                if worker_address == watcher_worker:
                    continue
                watchers = self._concerned_worker_map.setdefault(worker_address, set())
                watchers.add(watcher_worker)
        # The watcher just finished (re-)building its local collective state
        # (this is invoked from ``Collective.create_collective_group``) and is
        # therefore ready to receive death events it may have missed while it
        # was itself unreachable — e.g., a restarted watcher catching up on
        # peer deaths that landed during its own outage.  Delivering them now
        # is what tears down the stale central ``CollectiveGroupInfo`` that
        # would otherwise be re-fetched by this very watcher and used to
        # build a new group frozen against a dead incarnation.
        self._flush_pending_death_notifications(watcher_worker)

    def unregister_concerned_worker(self, watcher_worker: WorkerAddress):
        """Remove watcher from all concern registries."""
        with self._liveness_lock:
            for target_address in list(self._concerned_worker_map.keys()):
                self._concerned_worker_map[target_address].discard(watcher_worker)
                if len(self._concerned_worker_map[target_address]) == 0:
                    self._concerned_worker_map.pop(target_address, None)

    def get_group_ranks(self, root_group_name: str) -> list[int]:
        """Get all alive root ranks for a worker group.

        Args:
            root_group_name (str): The root worker group name.

        Returns:
            list[int]: Sorted alive root ranks.
        """
        with self._liveness_lock:
            for root in self._root_workers:
                if root._worker_address is None:
                    continue
                if root._worker_address.get_name() == root_group_name:
                    return sorted(
                        [
                            node._worker_address.rank
                            for node in root._nodes
                            if node._worker_info is not None and node._worker_info.alive
                        ]
                    )
            return []

    def get_group_registered_ranks(self, root_group_name: str) -> list[int]:
        """Get all registered root ranks for a worker group.

        This includes both alive workers and dead workers that still have a
        retained tree entry.

        Args:
            root_group_name (str): The root worker group name.

        Returns:
            list[int]: Sorted registered root ranks.
        """
        with self._liveness_lock:
            for root in self._root_workers:
                if root._worker_address is None:
                    continue
                if root._worker_address.get_name() == root_group_name:
                    return sorted(
                        [
                            node._worker_address.rank
                            for node in root._nodes
                            if node._worker_info is not None
                        ]
                    )
            return []

    def get_master_worker_of_group(self, root_group_name: str) -> "WorkerInfo | None":
        """Pick the rendezvous master among registered root workers in a group.

        If rank 0 has not registered yet, returns ``None`` so callers wait for
        initial launch. If rank 0 is alive, returns rank 0. If rank 0 is dead,
        returns the lowest-rank surviving root worker (skipping rank gaps left
        by scaled-down or crashed ranks), or ``None`` if no root worker is alive.

        Args:
            root_group_name: The root worker group name.

        Returns:
            The :class:`WorkerInfo` of the selected master, or ``None``.
        """
        with self._liveness_lock:
            group_root: WorkerNode | None = None
            for root in self._root_workers:
                if root._worker_address is None:
                    continue
                if root._worker_address.get_name() == root_group_name:
                    group_root = root
                    break
            if group_root is None:
                return None

            def info_for_rank(rank: int) -> "WorkerInfo | None":
                node = WorkerNode.find_node(
                    group_root, WorkerAddress(root_group_name, rank)
                )
                if node is None:
                    return None
                return node._worker_info

            info = info_for_rank(0)
            if info is None:
                return None
            if info.alive:
                return info

            # Rank 0 already registered and is now dead; pick the lowest-rank
            # surviving root worker even if there are rank gaps.
            alive_nodes = sorted(
                (
                    node._worker_info
                    for node in group_root._nodes
                    if node._worker_info is not None and node._worker_info.alive
                ),
                key=lambda item: item.address.rank,
            )
            return alive_nodes[0] if alive_nodes else None


_DEFAULT_IS_WORKER_ACTOR_ALIVE = WorkerManager._is_worker_actor_alive
