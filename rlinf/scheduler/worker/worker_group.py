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

import asyncio
import os
import signal
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, Generic, NamedTuple, Optional, TypeVar

import numpy as np
import ray
import ray.remote_function

from ..cluster import Cluster, ClusterEnvVar
from ..hardware import AcceleratorUtil
from ..placement import (
    NodePlacementStrategy,
    PackedPlacementStrategy,
    Placement,
    PlacementStrategy,
)
from ..trace import emit_scheduler_trace
from .worker import (
    PendingCall,
    Worker,
    WorkerAddress,
    WorkerClsType,
    WorkerRestartInfo,
)

if TYPE_CHECKING:
    from ..manager import WorkerManager

ClsType = TypeVar("ClsType")


class ErrorPolicy(Enum):
    """Per-call error handling policy for :class:`WorkerGroup` remote calls.

    Attributes:
        FAILOVER: Run the group's auto-recovery budgets first, then terminate
            the driver process on unrecoverable failure.
        RAISE: Bypass the group's ``max_restarts`` / ``max_func_retries``
            budgets and raise :class:`WorkerGroupFuncExecutionError` from
            ``.wait()`` on the first failure without terminating the driver or
            pruning the failing worker.
        PRUNE: Bypass the group's ``max_restarts`` / ``max_func_retries``
            budgets, prune failed ranks on the first failure, and return
            ``None`` in their result slots without raising.

    """

    FAILOVER = "failover"
    RAISE = "raise"
    PRUNE = "prune"


def _validate_error_policy(policy: ErrorPolicy) -> ErrorPolicy:
    """Validate that ``policy`` is an :class:`ErrorPolicy` member."""
    if not isinstance(policy, ErrorPolicy):
        expected = ", ".join(f"ErrorPolicy.{member.name}" for member in ErrorPolicy)
        raise TypeError(
            f"on_error must be an ErrorPolicy ({expected}), got {policy!r}."
        )
    return policy


class WorkerGroupFuncExecutionError(RuntimeError):
    """Raised when a worker-group function fails without terminating the driver."""

    def __init__(
        self,
        func_name: str,
        cls_name: str,
        failed_ranks: list[int],
        restart_counts: dict[int, int],
        func_retry_counts: dict[int, int],
        last_errors: dict[int, BaseException | str],
        reason: str = "failed after exhausting recovery budget",
    ):
        """Initialize the error with per-rank failure and recovery diagnostics."""
        self.func_name = func_name
        self.cls_name = cls_name
        self.failed_ranks = sorted(failed_ranks)
        self.restart_counts = dict(restart_counts)
        self.func_retry_counts = dict(func_retry_counts)
        self.last_errors = {
            rank: str(error)
            for rank, error in last_errors.items()
            if rank in failed_ranks
        }
        self.last_exceptions: dict[int, BaseException] = {
            rank: error
            for rank, error in last_errors.items()
            if rank in failed_ranks and isinstance(error, BaseException)
        }
        details = ", ".join(
            (
                f"rank={rank} restarts={self.restart_counts.get(rank, 0)} "
                f"func_retries={self.func_retry_counts.get(rank, 0)} "
                f"error={self.last_errors.get(rank, 'unknown')}"
            )
            for rank in self.failed_ranks
        )
        super().__init__(f"{cls_name}.{func_name} {reason}: {details}")


class HttpServerInfo(NamedTuple):
    """Metadata for a started worker-group HTTP server."""

    host: str
    port: int
    path: str
    url: str


class WorkerGroup(Generic[WorkerClsType]):
    """The class that enables a worker to become a group of workers that can be executed collectively."""

    _restart_group_on_failure = False
    _standby = False
    SHUTDOWN_RPC_TIMEOUT_S: float = 10.0

    @dataclass
    class WorkerRank:
        """A class that represents the ray actor and its rank in the worker group."""

        worker: ray.ObjectRef | Worker
        rank: int
        unique_id: str | None = None
        generation: int | None = None

    def __init__(
        self,
        worker_cls: type[Worker],
        args: tuple,
        kwargs: dict,
        *,
        standby: bool = False,
        max_restarts: int = 0,
        max_func_retries: int = 0,
    ):
        """Initialize the WorkerGroup with a worker class. Used as a decorator to create a worker group.

        Args:
            worker_cls (Type[Worker]): The worker class to be used in the group.
            args: The positional arguments of the class.
            kwargs: The keyword arguments of the class.
            standby: Default standby setting when launching the group.
            max_restarts: Default per-call rank restart limit.
            max_func_retries: Default per-call retry limit.

        """
        self._worker_cls = worker_cls
        self._worker_cls_args = args
        self._worker_cls_kwargs = kwargs
        self._worker_group_name = f"worker_group_{worker_cls.__name__}"

        self._workers: list[WorkerGroup.WorkerRank] = []
        self._cluster = None

        self._group_size = None
        # The strategy to place workers on different GPUs
        self._placement_strategy = None

        self._data_io_ranks = None
        self._http_server = None
        self._http_server_loop = None
        self._http_server_thread = None
        self._http_server_host = None
        self._http_server_port = None
        self._http_server_path = "/call"
        self._http_registered_functions: dict[str, str] = {}
        self._membership_lock = threading.RLock()
        self._lifecycle_lock = threading.RLock()
        self._placements_by_rank: dict[int, Placement] = {}
        self._restart_counts_by_rank: dict[int, int] = {}
        self._previous_unique_ids: dict[int, str | None] = {}
        self._isolate_gpu = True
        self._catch_system_failure = None
        self._max_concurrency = None
        self._disable_distributed_log = False
        self._standby = standby
        self._max_restarts = max_restarts
        self._max_func_retries = max_func_retries
        self._failover = True
        self._is_owner = True
        self._inflight_results_lock = threading.RLock()
        self._inflight_results: dict[str, "WorkerGroupFuncResult"] = {}
        self._recovery_state_lock = threading.Lock()
        self._active_recovery_ranks: set[int] = set()
        self._pending_recovery_ranks: set[int] = set()
        self._cancelled_recovery_ranks: set[int] = set()
        self._is_shut_down = False

    def __getstate__(self) -> dict:
        """Return a pickle-safe non-owner snapshot of the worker-group state."""
        state = self.__dict__.copy()
        for field in (
            "_membership_lock",
            "_lifecycle_lock",
            "_inflight_results_lock",
            "_recovery_state_lock",
            "_http_server",
            "_http_server_loop",
            "_http_server_thread",
            "_inflight_results",
            "_active_recovery_ranks",
            "_pending_recovery_ranks",
            "_cancelled_recovery_ranks",
            "_is_shut_down",
        ):
            state.pop(field, None)
        state["_is_owner"] = False
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore worker-group state after unpickling."""
        self.__dict__.update(state)
        self._is_owner = state.get("_is_owner", False)
        self._membership_lock = threading.RLock()
        self._lifecycle_lock = threading.RLock()
        self._inflight_results_lock = threading.RLock()
        self._recovery_state_lock = threading.Lock()
        self._http_server = None
        self._http_server_loop = None
        self._http_server_thread = None
        self._inflight_results = {}
        self._active_recovery_ranks = set()
        self._pending_recovery_ranks = set()
        self._cancelled_recovery_ranks = set()
        self._is_shut_down = False

    def _require_owner(self, action: str) -> None:
        """Ensure mutating lifecycle operations only run on the owning handle."""
        if not self._is_owner:
            raise RuntimeError(
                f"Cannot {action} on a non-owner WorkerGroup handle for "
                f"'{self._worker_group_name}'; use the handle returned by launch()."
            )

    @property
    def worker_cls_name(self) -> str:
        """Get the name of the worker class."""
        return self._worker_cls.__name__

    @property
    def worker_group_name(self) -> str:
        """Get the name of the worker group."""
        return self._worker_group_name

    @property
    def worker_info_list(self):
        """Get the list of workers in the group."""
        return self._workers

    def _sort_workers(self):
        self._workers.sort(key=lambda worker_rank: worker_rank.rank)

    def _register_inflight_result(self, result: "WorkerGroupFuncResult") -> None:
        """Track a submitted worker-group function while it is unresolved."""
        with self._inflight_results_lock:
            self._inflight_results[result.call_id] = result

    def _unregister_inflight_result(self, result: "WorkerGroupFuncResult") -> None:
        """Stop tracking a worker-group function once it resolves."""
        with self._inflight_results_lock:
            self._inflight_results.pop(result.call_id, None)

    def _snapshot_inflight_results(self) -> list["WorkerGroupFuncResult"]:
        """Return a stable snapshot of currently in-flight logical calls."""
        with self._inflight_results_lock:
            return list(self._inflight_results.values())

    def _snapshot_active_recovery_ranks(self) -> set[int]:
        """Return ranks currently going through shared recovery."""
        with self._recovery_state_lock:
            return set(self._active_recovery_ranks)

    def _snapshot_pending_recovery_ranks(self) -> set[int]:
        """Return ranks that should be replayed once recovery finishes."""
        with self._recovery_state_lock:
            return set(self._pending_recovery_ranks)

    def _mark_ranks_pending_recovery(self, ranks: list[int]) -> None:
        """Record ranks that new calls should include for replay."""
        with self._recovery_state_lock:
            if self._is_shut_down:
                return
            eligible = [r for r in ranks if r not in self._cancelled_recovery_ranks]
            self._pending_recovery_ranks.update(eligible)

    def _evict_failed_worker_for_recovery(
        self,
        rank: int,
        failed_worker: Any,
        on_evicted: Callable[[], bool],
    ) -> bool:
        """Evict ``failed_worker`` atomically with ``on_evicted`` under ``_lifecycle_lock``."""
        with self._lifecycle_lock:
            with self._recovery_state_lock:
                if self._is_shut_down:
                    on_evicted()
                    return False
            should_trigger = on_evicted()
            if not should_trigger:
                return False
            if self._restart_group_on_failure:
                with self._membership_lock:
                    workers = self._rank_to_worker()
                    if failed_worker is not None and workers.get(rank) != failed_worker:
                        return True  # A late failure can only request replay.
                    members = sorted(workers)
                    self._mark_ranks_pending_recovery(members)
                    for result in self._snapshot_inflight_results():
                        result._interrupt_group_calls(members, rank)
                self._scale_down_if_active(
                    members,
                    force=True,
                    expected_workers=workers,
                    clear_auto_recovery=False,
                )
                return True

            # Mark rank pending BEFORE removing it from self._workers so
            # concurrent WorkerGroupFunc._dispatch() never sees a gap where
            # the rank is in neither active_ranks nor pending_recovery_ranks.
            self._mark_ranks_pending_recovery([rank])
            scale_down_kwargs = (
                {"expected_workers": {rank: failed_worker}}
                if failed_worker is not None
                else {}
            )
            self._scale_down_if_active(
                [rank],
                force=True,
                clear_auto_recovery=False,
                **scale_down_kwargs,
            )
            return True

    def _clear_pending_recovery_ranks(self, ranks: list[int]) -> None:
        """Clear ranks once they are recovered or terminally failed."""
        with self._recovery_state_lock:
            self._pending_recovery_ranks.difference_update(ranks)

    def _clear_dead_ranks_auto_recovery(self, ranks: list[int]) -> None:
        """Disable ``auto_recovery`` on dead ranks so peer collectives fail fast."""
        if not ranks or self._cluster is None:
            return
        if self._standby:
            self._cluster.close_standbys(self._standby_names(ranks))
        from ..manager import WorkerManager

        try:
            wm = WorkerManager.get_proxy()
            for rank in ranks:
                wm.clear_worker_auto_recovery(
                    WorkerAddress(self._worker_group_name, rank)
                )
        except (ray.exceptions.RayError, ValueError, RuntimeError) as exc:
            Worker.logger.debug(
                f"Failed to clear auto_recovery for ranks {ranks} in group "
                f"{self._worker_group_name}: {exc}"
            )

    def _unregister_dead_rank_on_raise(
        self, rank: int, *, expected_worker: Any = None
    ) -> None:
        """Mark a dead actor non-recoverable on ErrorPolicy.RAISE so peers fail fast."""
        if self._cluster is None:
            return
        found = False
        unique_id: str | None = None
        generation: int | None = None
        with self._membership_lock:
            for worker_info in self._workers:
                if worker_info.rank == rank:
                    if (
                        expected_worker is not None
                        and worker_info.worker != expected_worker
                    ):
                        return
                    found = True
                    unique_id = worker_info.unique_id
                    generation = worker_info.generation
                    break
        if not found:
            return
        from ..manager import WorkerManager

        try:
            WorkerManager.get_proxy().unregister_worker(
                WorkerAddress(self._worker_group_name, rank),
                unique_id=unique_id,
                generation=generation,
                clear_auto_recovery=True,
            )
        except (ray.exceptions.RayError, ValueError, RuntimeError) as exc:
            Worker.logger.debug(
                f"Failed to clear auto_recovery for dead worker "
                f"{self._worker_group_name}:{rank}: {exc}"
            )

    def _refresh_survivors_after_unrecovered(self, ranks: list[int]) -> None:
        """Refresh surviving workers' world_size after ranks permanently exhaust recovery."""
        if not ranks or self._cluster is None or self._is_shut_down:
            return
        try:
            self._refresh_live_workers_state()
        except (ray.exceptions.RayError, RuntimeError, ValueError) as exc:
            Worker.logger.debug(
                f"Skipping survivor world_size refresh after unrecovered "
                f"ranks {ranks} in group {self._worker_group_name}: {exc}"
            )

    def _recover_inflight_ranks(self, ranks: list[int]) -> bool:
        """Recover failed ranks once and replay them across all inflight calls."""
        requested_ranks = sorted(set(ranks))
        if not requested_ranks:
            return False

        with self._lifecycle_lock:
            with self._recovery_state_lock:
                # Keep the eviction snapshot across failed attempts. Placements
                # also contain ranks the owner has permanently scaled down.
                if self._restart_group_on_failure:
                    requested_ranks = sorted(
                        set(requested_ranks) | self._pending_recovery_ranks
                    )
                if self._is_shut_down:
                    self._pending_recovery_ranks.difference_update(requested_ranks)
                    shut_down = True
                    cancelled: list[int] = []
                else:
                    shut_down = False
                    cancelled = [
                        r
                        for r in requested_ranks
                        if r in self._cancelled_recovery_ranks
                    ]
                    if cancelled:
                        self._pending_recovery_ranks.difference_update(cancelled)

            if shut_down:
                self._clear_dead_ranks_auto_recovery(requested_ranks)
                for result in self._snapshot_inflight_results():
                    result._mark_ranks_terminal_forced(requested_ranks)
                return False

            inflight_results = self._snapshot_inflight_results()
            if cancelled:
                for result in inflight_results:
                    result._mark_ranks_terminal_forced(cancelled)

            cancelled_set = set(cancelled)
            # Recover a rank while *any* inflight call still needs it.
            needed_ranks = [
                rank
                for rank in requested_ranks
                if rank not in cancelled_set
                and any(
                    result._still_needs_recovery(rank) for result in inflight_results
                )
            ]
            unneeded = set(requested_ranks) - set(needed_ranks)
            recoverable_ranks = [
                rank
                for rank in needed_ranks
                if any(
                    result._still_needs_recovery(rank)
                    and result._can_attempt_recovery(rank)
                    for result in inflight_results
                )
            ]
            if self._restart_group_on_failure and recoverable_ranks:
                # Relaunch even idle members. Budget and replay remain per call.
                recoverable_ranks = sorted(set(requested_ranks) - cancelled_set)
            elif unneeded:
                self._clear_pending_recovery_ranks(list(unneeded))
                if self._restart_group_on_failure:
                    self._clear_dead_ranks_auto_recovery(list(unneeded))
            exhausted_ranks = [
                rank for rank in needed_ranks if rank not in recoverable_ranks
            ]
            if exhausted_ranks:
                self._clear_pending_recovery_ranks(exhausted_ranks)

            if cancelled or exhausted_ranks:
                self._clear_dead_ranks_auto_recovery(
                    sorted(cancelled_set | set(exhausted_ranks))
                )
                if exhausted_ranks:
                    self._refresh_survivors_after_unrecovered(exhausted_ranks)
                    for result in self._snapshot_inflight_results():
                        result._mark_ranks_terminal_if_exhausted(exhausted_ranks)

            if not needed_ranks:
                return True
            if not recoverable_ranks:
                return False

            with self._recovery_state_lock:
                self._pending_recovery_ranks.update(recoverable_ranks)
                self._active_recovery_ranks.update(recoverable_ranks)
                emit_scheduler_trace(
                    "ar_recovery_start",
                    group_name=self._worker_group_name,
                    ranks=list(recoverable_ranks),
                )

            with self._membership_lock:
                active_now = set(self._active_ranks())
            already_active_ranks = [r for r in recoverable_ranks if r in active_now]
            ranks_to_relaunch = [r for r in recoverable_ranks if r not in active_now]

            for result in inflight_results:
                # Spend restart budget only for ranks that actually need relaunching;
                # ranks already active are marked waiting for replay without charging a restart.
                if ranks_to_relaunch:
                    result._begin_recovery_attempt(
                        ranks_to_relaunch, charge_restart=True
                    )
                if already_active_ranks:
                    result._begin_recovery_attempt(
                        already_active_ranks, charge_restart=False
                    )

            recovered_ranks: list[int] = []
            try:
                recovered_ranks = self._recover_failed_workers(recoverable_ranks)
                self._clear_pending_recovery_ranks(recovered_ranks)
                with self._recovery_state_lock:
                    cancelled_recovered = [
                        r
                        for r in recovered_ranks
                        if self._is_shut_down or r in self._cancelled_recovery_ranks
                    ]
                    replayable_recovered = [
                        r
                        for r in recovered_ranks
                        if not self._is_shut_down
                        and r not in self._cancelled_recovery_ranks
                    ]
                replay_results = self._snapshot_inflight_results()
                for result in replay_results:
                    # Fan the recovered ranks back out to every inflight logical call,
                    # skipping ranks cancelled by a concurrent scale_down during launch.
                    if cancelled_recovered:
                        result._mark_ranks_terminal_forced(cancelled_recovered)
                    if replayable_recovered:
                        result._schedule_replay_on_recovered_ranks(replayable_recovered)
                return bool(replayable_recovered)
            finally:
                unrecovered = sorted(set(recoverable_ranks) - set(recovered_ranks))
                inflight_after = self._snapshot_inflight_results()
                with self._recovery_state_lock:
                    clear_unrecovered = [
                        rank
                        for rank in unrecovered
                        if self._is_shut_down
                        or rank in self._cancelled_recovery_ranks
                        or not any(
                            result._still_needs_recovery(rank)
                            and result._can_attempt_recovery(rank)
                            for result in inflight_after
                        )
                    ]
                    if self._restart_group_on_failure and len(clear_unrecovered) < len(
                        unrecovered
                    ):
                        # Keep idle members pending while another member can retry.
                        clear_unrecovered = [
                            r
                            for r in clear_unrecovered
                            if r in self._cancelled_recovery_ranks
                        ]
                    self._pending_recovery_ranks.difference_update(clear_unrecovered)
                    self._active_recovery_ranks.difference_update(recoverable_ranks)
                    emit_scheduler_trace(
                        "ar_recovery_end",
                        group_name=self._worker_group_name,
                        ranks=list(recoverable_ranks),
                        recovered_ranks=list(recovered_ranks),
                        pending_recovery_ranks=sorted(self._pending_recovery_ranks),
                    )
                if clear_unrecovered:
                    self._clear_dead_ranks_auto_recovery(clear_unrecovered)
                    self._refresh_survivors_after_unrecovered(clear_unrecovered)
                for result in self._snapshot_inflight_results():
                    result._mark_ranks_terminal_if_exhausted(recoverable_ranks)

    def _rank_to_worker(self) -> dict[int, ray.ObjectRef]:
        with self._membership_lock:
            return {
                worker_info.rank: worker_info.worker for worker_info in self._workers
            }

    def _active_ranks(self) -> list[int]:
        with self._membership_lock:
            return sorted(worker_info.rank for worker_info in self._workers)

    def sync_worker_state(self, force: bool = False) -> list[int]:
        """Sync worker liveness from WorkerManager and prune dead local workers.

        Args:
            force: Forwarded to ``_scale_down_impl`` when pruning dead ranks.

        Returns:
            list[int]: Ranks removed locally because WorkerManager explicitly
                reported them as not alive.
        """
        self._require_owner("sync_worker_state")
        from ..manager import WorkerManager

        with self._lifecycle_lock:
            with self._membership_lock:
                if self._cluster is None or len(self._workers) == 0:
                    return []
                local_ranks = [worker_info.rank for worker_info in self._workers]

            wm = WorkerManager.get_proxy()
            dead_ranks: list[int] = []
            for rank in local_ranks:
                manager_info = wm.get_worker_info(
                    WorkerAddress(self._worker_group_name, rank)
                )
                if manager_info is not None and not manager_info.alive:
                    dead_ranks.append(rank)

            if not dead_ranks:
                return []
            self._scale_down_impl(dead_ranks, force=force)
            return dead_ranks

    def _wait_for_worker_up(
        self,
        expected_ranks: Optional[list[int]] = None,
        probe_actors: bool = True,
    ) -> None:
        """Wait until WorkerManager matches the local worker-group state.

        Raises:
            ray.exceptions.RayActorError: a worker we wait on died before it could
                register, so WorkerManager can never sync it (e.g. a relaunched
                actor whose ``init_worker`` crashed after ``_is_ready`` returned but
                before the manager marked it alive). Failing fast lets the caller
                treat the launch as failed and retry, instead of polling forever.
        """
        from ..manager import WorkerManager

        if self._cluster is None:
            return

        require_exact_ranks = expected_ranks is None
        expected_ranks = (
            sorted(expected_ranks)
            if expected_ranks is not None
            else self._active_ranks()
        )
        worker_manager = WorkerManager.get_proxy()
        expected_actor_names: dict[int, str] = {}
        expected_worker_handles: dict[int, ray.actor.ActorHandle] = {}
        expected_unique_ids: dict[int, str | None] = {}
        if expected_ranks:
            with self._membership_lock:
                expected_workers = [
                    worker_info
                    for worker_info in self._workers
                    if worker_info.rank in expected_ranks
                ]
                expected_unique_ids = {
                    worker_info.rank: worker_info.unique_id
                    for worker_info in expected_workers
                }
            if probe_actors:
                actor_name_refs = [
                    worker_info.worker.get_actor_name.remote()
                    for worker_info in expected_workers
                ]
                actor_names = ray.get(actor_name_refs)
                expected_actor_names = {
                    worker_info.rank: actor_name
                    for worker_info, actor_name in zip(
                        expected_workers, actor_names, strict=True
                    )
                }
                expected_worker_handles = {
                    worker_info.rank: worker_info.worker
                    for worker_info in expected_workers
                }
            else:
                expected_actor_names = {
                    worker_info.rank: WorkerAddress.from_parent_name_rank(
                        self._worker_group_name, worker_info.rank
                    ).get_name()
                    for worker_info in expected_workers
                }

        count = 0
        expected_rank_set = set(expected_ranks)
        while True:
            manager_ranks = worker_manager.get_group_ranks(self._worker_group_name)
            manager_rank_set = set(manager_ranks)
            ranks_ready = (
                manager_rank_set == expected_rank_set
                if require_exact_ranks
                else expected_rank_set.issubset(manager_rank_set)
            )
            if ranks_ready:
                consistent = True
                synced_infos: dict[int, Any] = {}
                for rank in expected_ranks:
                    worker_info = worker_manager.get_worker_info(
                        WorkerAddress(self._worker_group_name, rank)
                    )
                    expected_uid = expected_unique_ids.get(rank)
                    if (
                        worker_info is None
                        or not worker_info.alive
                        or worker_info.actor_name != expected_actor_names[rank]
                        or (
                            expected_uid is not None
                            and worker_info.unique_id != expected_uid
                        )
                    ):
                        consistent = False
                        break
                    synced_infos[rank] = worker_info
                if consistent:
                    with self._membership_lock:
                        for worker_rank in self._workers:
                            info = synced_infos.get(worker_rank.rank)
                            if info is not None and (
                                worker_rank.unique_id is None
                                or worker_rank.unique_id == info.unique_id
                            ):
                                worker_rank.unique_id = info.unique_id
                                worker_rank.generation = (
                                    info.generation if info.generation > 0 else None
                                )
                    return

            # Fail fast if a worker we wait on has already died: WorkerManager
            # will never sync a dead actor, so otherwise we would poll forever.
            if count % 1000 == 0:
                if expected_worker_handles:
                    probe_refs = [
                        handle._is_ready.remote()
                        for handle in expected_worker_handles.values()
                    ]
                    try:
                        ray.get(probe_refs, timeout=Cluster.MANAGER_CALL_TIMEOUT_S)
                    except ray.exceptions.GetTimeoutError:
                        pass
                    except ray.exceptions.RayActorError as error:
                        raise ray.exceptions.RayActorError(
                            error_msg=(
                                f"Worker(s) in group {self._worker_group_name} died while "
                                f"waiting to sync ranks {expected_ranks}: {error}"
                            )
                        ) from error
                elif expected_actor_names:
                    for rank, actor_name in expected_actor_names.items():
                        info = worker_manager.get_worker_info(
                            WorkerAddress(self._worker_group_name, rank)
                        )
                        if (info is not None and not info.alive) or (
                            ray.is_initialized()
                            and not Worker.check_worker_alive(actor_name)
                        ):
                            raise ray.exceptions.RayActorError(
                                error_msg=(
                                    f"Worker {actor_name} in group {self._worker_group_name} "
                                    f"died while waiting to sync ranks {expected_ranks}."
                                )
                            )

            time.sleep(0.001)
            count += 1
            if count % Cluster.TIMEOUT_WARN_TIME == 0:
                Worker.logger.warning(
                    f"Waiting for WorkerManager to sync group {self._worker_group_name} to ranks {expected_ranks} for {count // 1000} seconds."
                )

    def _resolve_scale_up_ranks(self, num_new_workers: int) -> list[int]:
        """Pick group ranks for scale-up, reusing dead ranks first."""
        from ..manager import WorkerManager

        if num_new_workers <= 0:
            return []

        worker_manager = WorkerManager.get_proxy()
        registered_ranks = worker_manager.get_group_registered_ranks(
            self._worker_group_name
        )
        unavailable_ranks = (
            set(self._active_ranks())
            | self._snapshot_active_recovery_ranks()
            | self._snapshot_pending_recovery_ranks()
        )
        reusable_ranks = [
            rank for rank in registered_ranks if rank not in unavailable_ranks
        ][:num_new_workers]

        next_rank = registered_ranks[-1] + 1 if registered_ranks else 0
        while len(reusable_ranks) < num_new_workers:
            reusable_ranks.append(next_rank)
            next_rank += 1

        return reusable_ranks

    @classmethod
    def from_group_name(
        cls,
        worker_cls: type[ClsType],
        group_name: str,
        worker_manager: Optional["WorkerManager"] = None,
    ) -> "WorkerGroup[ClsType] | ClsType":
        """Retrieve a non-owner handle to an existing worker group by class and name."""
        from ..manager import WorkerManager

        assert issubclass(worker_cls, Worker), (
            "Worker class must be a subclass of Worker."
        )
        assert group_name is not None, "Group name must be provided."
        assert ray.is_initialized(), (
            "The Cluster has not been initialized. Cannot retrieve any worker groups."
        )

        if worker_manager is None:
            worker_manager = WorkerManager.get_proxy()
        active_ranks = worker_manager.get_group_ranks(group_name)
        assert len(active_ranks) > 0, f"Worker group {group_name} not found."

        workers: list[WorkerGroup.WorkerRank] = []
        for rank in active_ranks:
            addr = WorkerAddress(root_group_name=group_name, ranks=rank)
            worker_info = worker_manager.get_worker_info(addr)
            if worker_info is None or not worker_info.alive:
                continue
            actor_name = worker_info.actor_name

            count = 0
            while True:
                try:
                    actor: ray.ObjectRef = ray.get_actor(
                        name=actor_name, namespace=Cluster.NAMESPACE
                    )
                    workers.append(
                        WorkerGroup.WorkerRank(
                            actor,
                            rank,
                            unique_id=worker_info.unique_id,
                            generation=(
                                worker_info.generation
                                if worker_info.generation > 0
                                else None
                            ),
                        )
                    )
                    break
                except ValueError:
                    latest_info = worker_manager.get_worker_info(addr)
                    if latest_info is None or not latest_info.alive:
                        break
                    if latest_info.actor_name != actor_name:
                        worker_info = latest_info
                        actor_name = latest_info.actor_name
                        continue
                    time.sleep(0.001)
                    count += 1
                    if count % Cluster.TIMEOUT_WARN_TIME == 0:
                        Worker.logger.warning(
                            f"Retrieving worker group {group_name}. Waiting for its rank {rank} to be up for {count // 1000} seconds..."
                        )

        if not workers:
            raise RuntimeError(
                f"Worker group {group_name} has no alive workers remaining."
            )

        worker_group = worker_cls.create_group()
        worker_group._is_owner = False
        worker_group._cluster = Cluster()
        worker_group._worker_group_name = group_name
        worker_group._group_size = len(workers)
        worker_group._world_size = len(workers)
        worker_group._workers = workers
        worker_group._sort_workers()
        worker_group._attach_cls_func()
        return worker_group

    def launch(
        self: "WorkerGroup[WorkerClsType]",
        cluster: Cluster,
        placement_strategy: Optional[PlacementStrategy] = None,
        name: Optional[str] = None,
        max_concurrency: Optional[int] = None,
        isolate_gpu: bool = True,
        catch_system_failure: Optional[bool] = None,
        disable_distributed_log: bool = False,
        max_restarts: int | None = None,
        max_func_retries: int | None = None,
        failover: bool = True,
        restart_group_on_failure: bool = False,
        standby: bool | None = None,
    ) -> "WorkerGroup[WorkerClsType] | WorkerClsType":
        """Create a worker group with the specified cluster and options.

        Args:
            cluster (ClusterResource): The cluster resource to use for worker placement.
            placement_strategy (Optional[PlacementStrategy]): The strategy to use for placing workers on nodes.
            name (str, optional): The name of the worker group.
            max_concurrency (Optional[int]): The maximum concurrency for the worker's underlying ray actor. See https://docs.ray.io/en/latest/ray-core/actors/async_api.html#setting-concurrency-in-async-actors for detailed explanation.
            isolate_gpu (bool): Whether a worker should only see the GPUs that it's assigned via controlling CUDA_VISIBLE_DEVICES. Defaults to True.
            catch_system_failure (Optional[bool]): Whether to catch system exit and signals in the worker process. If None, the environment variable RLINF_CATCH_FAILURE will take effect, whose default value is True. If set, then it will override the environment variable.
            disable_distributed_log (bool): Whether to disable distributed log for the worker group.
            max_restarts (int): Maximum number of worker restarts per rank for
                one logical function execution. Set to ``-1`` for unlimited.
            max_func_retries (int): Maximum number of function retries per rank
                for one logical function execution. Set to ``-1`` for unlimited.
            standby (bool): Preload one replacement interpreter per active rank.
            restart_group_on_failure (bool): Restart all current members together
                when automatic recovery is enabled. Only unfinished calls replay.
            failover (bool): If True (default), terminate the main process when
                a worker function fails irrecoverably. If False, the driver
                continues running: when auto-recovery is disabled
                (``max_restarts == 0`` or ``max_func_retries == 0``), failed
                ranks are pruned and ``.wait()`` returns partial results with
                ``None`` at failed positions; when auto-recovery is enabled and
                exhausts its retry budget, ``.wait()`` raises
                ``WorkerGroupFuncExecutionError``.

        Returns:
            WorkerGroup: An instance of WorkerGroup with the specified configuration.

        """
        self._cluster = cluster

        self._placement_strategy = placement_strategy
        self._isolate_gpu = isolate_gpu
        self._catch_system_failure = catch_system_failure
        self._max_concurrency = max_concurrency
        self._restart_group_on_failure = restart_group_on_failure
        if standby is not None:
            self._standby = standby
        self._disable_distributed_log = disable_distributed_log
        if max_restarts is not None:
            self._max_restarts = max_restarts
        if max_func_retries is not None:
            self._max_func_retries = max_func_retries
        self._failover = failover
        if self._max_restarts < -1:
            raise ValueError("max_restarts must be greater than or equal to -1.")
        if self._max_func_retries < -1:
            raise ValueError("max_func_retries must be greater than or equal to -1.")
        if self._catch_system_failure is None:
            self._catch_system_failure = (
                Cluster.get_sys_env_var(ClusterEnvVar.CATCH_FAILURE, "0") == "1"
            )

        if self._placement_strategy is None:
            if cluster.num_accelerators > 0:
                # Use all resources by default
                self._placement_strategy = PackedPlacementStrategy(
                    0, cluster.num_accelerators - 1
                )
            else:
                # If no accelerator is available, just launch one worker on CPU
                self._placement_strategy = NodePlacementStrategy([0])
        if name is not None:
            self._worker_group_name = name

        self._create_workers()
        self._attach_cls_func()
        self._is_ready().wait()
        self._wait_for_worker_up()
        self._group_size = len(self._workers)
        self._prepare_standbys()

        return self

    def execute_on(
        self: "WorkerGroup[WorkerClsType]",
        *ranks: int,
        on_error: Optional[ErrorPolicy] = None,
    ) -> "_WorkerGroupCallProxy[WorkerClsType] | WorkerClsType":
        """Return a per-call view restricted to specific ranks in the worker group.

        Each returned proxy carries its own target ranks and error policy rather
        than mutating shared state on the group, so concurrent callers never
        interfere with each other.

        Args:
            ranks (int): Ranks to execute the remote function on.
            on_error (Optional[ErrorPolicy]): Optional per-call error policy:
                :attr:`ErrorPolicy.FAILOVER` runs the group's auto-recovery
                budgets first and terminates the driver on unrecoverable
                failure; :attr:`ErrorPolicy.RAISE` bypasses ``max_restarts`` /
                ``max_func_retries`` and raises
                :class:`WorkerGroupFuncExecutionError` from ``.wait()`` on the
                first failure without killing the driver or pruning the worker;
                :attr:`ErrorPolicy.PRUNE` bypasses ``max_restarts`` /
                ``max_func_retries``, prunes failed ranks on the first failure,
                and returns ``None`` in their slots without raising. Defaults
                to the group's settings.

        Returns:
            _WorkerGroupCallProxy: Scoped call view bound to ``ranks`` and
                ``on_error``.

        """
        if len(set(ranks)) != len(ranks):
            raise ValueError(
                f"Duplicate rank(s) specified in execute_on: {list(ranks)}."
            )
        policy = _validate_error_policy(on_error) if on_error is not None else None
        return _WorkerGroupCallProxy(self, ranks=list(ranks), on_error=policy)

    def on_error(
        self: "WorkerGroup[WorkerClsType]",
        policy: ErrorPolicy,
    ) -> "_WorkerGroupCallProxy[WorkerClsType] | WorkerClsType":
        """Return a per-call view with an explicit error-handling policy.

        Unlike :meth:`set_failover_mode`, this does not mutate shared group
        state and is safe to call from concurrent threads or coroutines.

        Args:
            policy (ErrorPolicy): One of :attr:`ErrorPolicy.FAILOVER`
                (run the group's auto-recovery budgets first, then terminate
                the driver on unrecoverable failure),
                :attr:`ErrorPolicy.RAISE` (bypass ``max_restarts`` /
                ``max_func_retries`` and raise
                :class:`WorkerGroupFuncExecutionError` from ``.wait()`` on the
                first failure without killing the driver or pruning the
                worker), or :attr:`ErrorPolicy.PRUNE` (bypass
                ``max_restarts`` / ``max_func_retries``, prune failed ranks on
                the first failure, and return ``None`` without raising).

        Returns:
            _WorkerGroupCallProxy: Scoped call view bound to ``policy``.

        """
        return _WorkerGroupCallProxy(self, on_error=_validate_error_policy(policy))

    def scale_up(
        self: "WorkerGroup[WorkerClsType]", placement_strategy: PlacementStrategy
    ) -> list[int]:
        """Scale up the worker group with a new placement strategy.

        Args:
            placement_strategy (PlacementStrategy): Placement for the added
                workers.

        Returns:
            list[int]: Newly assigned and launched worker ranks, in ascending
                order.

        """
        self._require_owner("scale_up")
        assert self._cluster is not None, "Worker group has not been launched."
        with self._lifecycle_lock:
            with self._recovery_state_lock:
                if self._is_shut_down:
                    raise RuntimeError(
                        f"Cannot scale_up worker group '{self._worker_group_name}' after shutdown()."
                    )
            Worker.logger.info(
                f"Scaling up worker group {self._worker_group_name} from active ranks {self._active_ranks()}."
            )
            synced_dead_ranks = self.sync_worker_state()
            if synced_dead_ranks:
                Worker.logger.info(
                    f"Worker group {self._worker_group_name} pruned dead ranks before scale-up: {sorted(synced_dead_ranks)}."
                )
            placements = placement_strategy.get_placement(
                self._cluster,
                self._isolate_gpu,
                worker_group_name=self._worker_group_name,
            )
            if len(placements) == 0:
                Worker.logger.info(
                    f"Scale-up for worker group {self._worker_group_name} generated no new placements."
                )
                return []

            target_ranks = self._resolve_scale_up_ranks(len(placements))
            with self._recovery_state_lock:
                self._cancelled_recovery_ranks.difference_update(target_ranks)
            Worker.logger.info(
                f"Worker group {self._worker_group_name} scale-up assigning target ranks {target_ranks}."
            )
            existing_ranks = set(self._active_ranks())
            for placement, target_rank in zip(placements, target_ranks, strict=True):
                placement.rank = target_rank
                if placement.rank in existing_ranks:
                    raise ValueError(
                        f"Trying to scale up with duplicate rank {placement.rank} in group {self._worker_group_name}."
                    )

            self._placement_strategy = placement_strategy
            emit_scheduler_trace(
                "scale_up_start",
                group_name=self._worker_group_name,
                ranks=list(target_ranks),
                target_node_ranks=[p.cluster_node_rank for p in placements],
            )
            self._launch_placements(placements)
            emit_scheduler_trace(
                "scale_up_end",
                group_name=self._worker_group_name,
                ranks=list(target_ranks),
                active_ranks=self._active_ranks(),
            )
            Worker.logger.info(
                f"Scaled up worker group {self._worker_group_name} to active ranks {self._active_ranks()}."
            )
        return list(target_ranks)

    def scale_down(
        self: "WorkerGroup[WorkerClsType]",
        ranks: list[int],
        force: bool = False,
    ) -> "WorkerGroup[WorkerClsType] | WorkerClsType":
        """Scale down workers by ranks.

        Args:
            ranks: The ranks to remove from the worker group.
            force: If True, skip the graceful ``_shutdown`` call and
                immediately kill the actor with ``ray.kill``.  This is useful
                when a long-running function is in progress and the caller does
                not want to wait for it to finish.
        """
        self._require_owner("scale_down")
        if not ranks:
            return self
        requested_ranks = set(ranks)
        sorted_requested = sorted(requested_ranks)
        # Validate requested ranks before cancelling recovery so an invalid
        # scale_down([valid_rank, invalid_rank]) never poisons active ranks.
        with self._membership_lock:
            pre_active = set(self._active_ranks())
            with self._recovery_state_lock:
                known_ranks = (
                    pre_active
                    | self._active_recovery_ranks
                    | self._pending_recovery_ranks
                )
        invalid_ranks = sorted(requested_ranks - known_ranks)
        if invalid_ranks:
            raise ValueError(
                f"Trying to scale down non-existing ranks {invalid_ranks} in group {self._worker_group_name}. Active ranks: {pre_active}."
            )

        with self._recovery_state_lock:
            cancelled_pending = requested_ranks & (
                self._pending_recovery_ranks | self._active_recovery_ranks
            )
            self._cancelled_recovery_ranks.update(requested_ranks)
        for result in self._snapshot_inflight_results():
            result._mark_ranks_terminal_forced(sorted_requested)

        with self._lifecycle_lock:
            with self._recovery_state_lock:
                still_cancelled = requested_ranks & self._cancelled_recovery_ranks
                self._pending_recovery_ranks.difference_update(still_cancelled)
            Worker.logger.info(
                f"Scaling down worker group {self._worker_group_name}; requested ranks: {sorted_requested}, current active ranks: {self._active_ranks()}."
            )
            pre_sync_active_ranks = set(self._active_ranks())
            synced_dead_ranks = set(self.sync_worker_state(force=force))
            if synced_dead_ranks:
                Worker.logger.info(
                    f"Worker group {self._worker_group_name} pruned dead ranks before scale-down: {sorted(synced_dead_ranks)}."
                )
            active_ranks = set(self._active_ranks())
            seen_ranks = known_ranks | pre_sync_active_ranks | synced_dead_ranks
            invalid_ranks = sorted(
                rank
                for rank in requested_ranks - active_ranks
                if rank not in seen_ranks and rank not in cancelled_pending
            )
            if invalid_ranks:
                raise ValueError(
                    f"Trying to scale down non-existing ranks {invalid_ranks} in group {self._worker_group_name}. Active ranks: {active_ranks}, Synced dead ranks: {synced_dead_ranks}, Pre-sync active ranks: {pre_sync_active_ranks}."
                )

            cancelled_targets = sorted(requested_ranks & still_cancelled)
            ranks_to_remove = sorted(requested_ranks & active_ranks & still_cancelled)
            if not ranks_to_remove:
                if cancelled_targets:
                    self._clear_dead_ranks_auto_recovery(cancelled_targets)
                    for result in self._snapshot_inflight_results():
                        result._mark_ranks_terminal_forced(cancelled_targets)
                if not force:
                    self.update_state()
                    self._wait_for_worker_up(probe_actors=False)
                Worker.logger.info(
                    f"Scale-down for worker group {self._worker_group_name} had nothing left to remove after sync."
                )
                return self

            # Cancel inflight calls right after _membership_lock drops the
            # removed ranks so no concurrent _dispatch can slip past and replay
            # onto a later scale_up replacement.
            self._scale_down_impl(
                ranks_to_remove,
                force=force,
                clear_auto_recovery=True,
                on_removed=lambda _: self._cancel_inflight_calls(cancelled_targets),
            )
            dead_cancelled = sorted(set(cancelled_targets) - set(ranks_to_remove))
            if dead_cancelled:
                self._clear_dead_ranks_auto_recovery(dead_cancelled)
            Worker.logger.info(
                f"Scaled down worker group {self._worker_group_name}; removed ranks {ranks_to_remove}, remaining active ranks {self._active_ranks()}."
            )
            return self

    def set_failover_mode(self, failover: bool):
        """Set the failover mode for the worker group.

        Args:
            failover: If True, terminate the main process when a worker function
                fails irrecoverably. If False, the driver continues running:
                failed ranks are pruned with ``None`` results when recovery is
                disabled, or ``WorkerGroupFuncExecutionError`` is raised from
                ``.wait()`` once retry budgets are exhausted.
        """
        self._require_owner("set_failover_mode")
        with self._membership_lock:
            self._failover = failover

    def _cancel_inflight_calls(
        self,
        ranks: list[int],
        *,
        exclude: Optional["WorkerGroupFuncResult"] = None,
    ) -> None:
        """Mark ``ranks`` cancelled on all tracked inflight calls (except ``exclude``)."""
        for result in self._snapshot_inflight_results():
            if result is not exclude:
                result._mark_ranks_terminal_forced(ranks)

    def _scale_down_impl(
        self,
        ranks: list[int],
        force: bool = False,
        clear_auto_recovery: bool = True,
        on_removed: Optional[Callable[[list[int]], None]] = None,
    ) -> None:
        """Remove workers by rank without re-syncing liveness first.

        Args:
            ranks: Ranks to remove.
            force: If True, skip the graceful ``_shutdown`` remote call and
                go straight to ``ray.kill``.  Also skip ``update_state`` and
                ``_wait_for_worker_up`` on the surviving workers because they
                may be busy running in-flight functions.
            clear_auto_recovery: When True (permanent removal), clear
                ``WorkerInfo.auto_recovery`` in ``WorkerManager`` so peers fail
                fast instead of waiting for recovery.
            on_removed: Optional hook invoked immediately after ``ranks`` are
                removed from ``self._workers`` under ``_membership_lock`` and
                before tearing down actors.
        """
        with self._lifecycle_lock:
            sorted_ranks = sorted(ranks)
            emit_scheduler_trace(
                "scale_down_start",
                group_name=self._worker_group_name,
                ranks=sorted_ranks,
                force=force,
            )
            try:
                rank_set = set(sorted_ranks)
                with self._membership_lock:
                    to_shutdown = [w for w in self._workers if w.rank in rank_set]
                    if not clear_auto_recovery:
                        self._previous_unique_ids.update(
                            (w.rank, w.unique_id) for w in to_shutdown
                        )
                    self._workers = [w for w in self._workers if w.rank not in rank_set]
                if on_removed is not None:
                    on_removed(sorted_ranks)
                if self._standby and clear_auto_recovery:
                    self._cluster.close_standbys(self._standby_names(sorted_ranks))
                self._shutdown_workers(
                    to_shutdown,
                    force=force,
                    clear_auto_recovery=clear_auto_recovery,
                )
                if not force:
                    self.update_state()
                    self._wait_for_worker_up(probe_actors=False)
                if clear_auto_recovery:
                    self._prepare_standbys()
            except BaseException:
                emit_scheduler_trace(
                    "scale_down_rollback",
                    group_name=self._worker_group_name,
                    ranks=sorted_ranks,
                    remaining_ranks=self._active_ranks(),
                    force=force,
                )
                raise
            emit_scheduler_trace(
                "scale_down_end",
                group_name=self._worker_group_name,
                ranks=sorted_ranks,
                remaining_ranks=self._active_ranks(),
                force=force,
            )

    def _scale_down_if_active(
        self,
        ranks: list[int],
        force: bool = False,
        expected_workers: Optional[dict[int, Any]] = None,
        clear_auto_recovery: bool = True,
        on_removed: Optional[Callable[[list[int]], None]] = None,
    ) -> list[int]:
        """Atomically scale down ranks that are still locally active.

        Args:
            ranks: The ranks to remove if they are still active.
            force: If True, skip the graceful ``_shutdown`` call and skip the
                survivor-wide ``update_state``/``_wait_for_worker_up`` so busy
                surviving workers are not disrupted during failure eviction.
                Recovery refreshes surviving ranks once relaunch completes or
                terminates.
            expected_workers: Optional rank-to-actor map; when provided, a rank
                is only shut down if the currently active actor handle still
                matches ``expected_workers[rank]`` (prevents a stale error from
                killing a newly recovered replacement actor).
            clear_auto_recovery: When True (permanent removal), clear
                ``WorkerInfo.auto_recovery`` in ``WorkerManager`` so peers fail
                fast instead of waiting for recovery.
            on_removed: Optional hook forwarded to ``_scale_down_impl`` after
                removing ranks from ``self._workers`` and before actor teardown.
        """
        with self._lifecycle_lock:
            with self._membership_lock:
                active_ranks = set(self._active_ranks())
                rank_worker_map = self._rank_to_worker()
                ranks_to_remove = sorted(
                    rank
                    for rank in set(ranks) & active_ranks
                    if expected_workers is None
                    or rank not in expected_workers
                    or rank_worker_map.get(rank) == expected_workers[rank]
                )
            if not ranks_to_remove:
                return []
            impl_kwargs: dict[str, Any] = {
                "force": force,
                "clear_auto_recovery": clear_auto_recovery,
            }
            if on_removed is not None:
                impl_kwargs["on_removed"] = on_removed
            self._scale_down_impl(ranks_to_remove, **impl_kwargs)
            return ranks_to_remove

    def _shutdown_worker(
        self,
        worker_info: "WorkerGroup.WorkerRank",
        force: bool = False,
        clear_auto_recovery: bool = True,
    ):
        """Shutdown one worker and unregister it before returning.

        Args:
            worker_info: The worker to shut down.
            force: If True, skip the graceful ``_shutdown`` remote call and
                go straight to ``ray.kill``.  This avoids waiting for any
                in-flight function to finish on the worker.
            clear_auto_recovery: When True, clear ``WorkerInfo.auto_recovery``
                so peer collectives fail fast instead of waiting for recovery.
        """
        actor_name = WorkerAddress.from_parent_name_rank(
            self._worker_group_name, worker_info.rank
        ).get_name()

        from ..manager import WorkerManager

        worker_address = WorkerAddress.from_parent_name_rank(
            self._worker_group_name, worker_info.rank
        )
        wm = WorkerManager.get_proxy()
        unique_id: str | None = worker_info.unique_id
        generation: int | None = worker_info.generation

        if not force and hasattr(worker_info.worker, "_shutdown"):
            try:
                ray.get(
                    worker_info.worker._shutdown.remote(unregister=False),
                    timeout=self.SHUTDOWN_RPC_TIMEOUT_S,
                )
            except ray.exceptions.GetTimeoutError:
                Worker.logger.warning(
                    f"Timed out waiting for worker {actor_name} graceful shutdown "
                    f"after {self.SHUTDOWN_RPC_TIMEOUT_S}s; proceeding with ray.kill()."
                )
            except (ray.exceptions.RayError, ValueError, RuntimeError) as exc:
                Worker.logger.debug(
                    f"Graceful shutdown RPC for worker {actor_name} ended with "
                    f"{type(exc).__name__}: {exc}; proceeding with ray.kill()."
                )

        # Unregister BEFORE ray.kill() so the background liveness loop cannot
        # race ahead with a fire-and-forget notification and bypass watcher wait.
        notify_request = wm.unregister_worker(
            worker_address,
            unique_id=unique_id,
            generation=generation,
            return_notify_request=True,
            clear_auto_recovery=clear_auto_recovery,
        )

        ray.kill(worker_info.worker)

        start_time = time.monotonic()
        while Worker.check_worker_alive(actor_name):
            time.sleep(0.01)
            if time.monotonic() - start_time >= 30:
                Worker.logger.warning(
                    f"Timed out waiting for worker {actor_name} to terminate after ray.kill()."
                )
                break
        # Ray's dashboard/list_actors can report DEAD slightly before GCS frees
        # the named-actor slot; wait until GCS releases the name so immediate
        # auto-recovery relaunch does not fail with "name is already taken".
        self._wait_for_gcs_actor_release([actor_name], start_time=start_time)
        if unique_id is not None and notify_request is None:
            # If the actor finished register_worker between pre-kill unregister
            # and ray.kill (e.g. during launch rollback), run an idempotent
            # post-kill unregister so WorkerManager does not leave it alive.
            notify_request = wm.unregister_worker(
                worker_address,
                unique_id=unique_id,
                generation=generation,
                return_notify_request=True,
                clear_auto_recovery=clear_auto_recovery,
            )
        if isinstance(notify_request, tuple):
            request_id, count = notify_request
            Worker.wait_for_cmd_responses(request_id, count, timeout_s=5.0)

    def _dispatch_update_state(
        self, workers: list["WorkerGroup.WorkerRank"], world_size: int
    ) -> list[Any]:
        """Dispatch update_state commands with identity fencing and return responses."""
        worker_addresses: list[WorkerAddress] = []
        target_unique_ids: dict[WorkerAddress, str | None] = {}
        target_generations: dict[WorkerAddress, int | None] = {}
        for worker_info in workers:
            addr = WorkerAddress(self._worker_group_name, worker_info.rank)
            worker_addresses.append(addr)
            if worker_info.unique_id is not None:
                target_unique_ids[addr] = worker_info.unique_id
            if worker_info.generation is not None:
                target_generations[addr] = worker_info.generation
        return Worker.dispatch_worker_cmd(
            function_name="update_state",
            worker_addresses=worker_addresses,
            kwargs={"world_size": world_size},
            target_unique_ids=target_unique_ids or None,
            target_generations=target_generations or None,
        )

    @staticmethod
    def _wait_for_gcs_actor_release(
        actor_names: list[str], start_time: float, timeout_s: float = 30.0
    ) -> None:
        """Wait until Ray GCS releases the named-actor slots for ``actor_names``."""
        if not ray.is_initialized() or not actor_names:
            return
        pending_names = list(actor_names)
        while pending_names and time.monotonic() - start_time < timeout_s:
            still_registered: list[str] = []
            for actor_name in pending_names:
                try:
                    ray.get_actor(actor_name, namespace=Cluster.NAMESPACE)
                except ValueError:
                    continue
                except Exception:
                    continue
                still_registered.append(actor_name)
            pending_names = still_registered
            if pending_names:
                time.sleep(0.01)

    def _shutdown_workers(
        self,
        workers: list["WorkerGroup.WorkerRank"],
        force: bool = False,
        clear_auto_recovery: bool = True,
    ) -> None:
        """Shutdown multiple workers concurrently and unregister all of them.

        Falls back to ``_shutdown_worker`` for a single worker to keep behavior
        identical for single-rank calls and tests that patch per-worker helpers.
        """
        if not workers:
            return
        if len(workers) == 1:
            self._shutdown_worker(
                workers[0],
                force=force,
                clear_auto_recovery=clear_auto_recovery,
            )
            return

        from ..manager import WorkerManager

        wm = WorkerManager.get_proxy()
        entries: list[
            tuple[
                WorkerGroup.WorkerRank,
                WorkerAddress,
                str,
                str | None,
                int | None,
            ]
        ] = []
        for worker_info in workers:
            worker_address = WorkerAddress.from_parent_name_rank(
                self._worker_group_name, worker_info.rank
            )
            actor_name = worker_address.get_name()
            entries.append(
                (
                    worker_info,
                    worker_address,
                    actor_name,
                    worker_info.unique_id,
                    worker_info.generation,
                )
            )

        if not force:
            remaining_map: dict[Any, str] = {}
            for worker_info, _, actor_name, _, _ in entries:
                if hasattr(worker_info.worker, "_shutdown"):
                    try:
                        ref = worker_info.worker._shutdown.remote(unregister=False)
                        remaining_map[ref] = actor_name
                    except (ray.exceptions.RayError, ValueError, RuntimeError) as exc:
                        Worker.logger.debug(
                            f"Graceful shutdown submit for worker {actor_name} ended with "
                            f"{type(exc).__name__}: {exc}; proceeding with ray.kill()."
                        )
            if remaining_map:
                deadline = time.monotonic() + self.SHUTDOWN_RPC_TIMEOUT_S
                timed_out_names: list[str] = []
                try:
                    while remaining_map:
                        timeout = deadline - time.monotonic()
                        if timeout <= 0:
                            timed_out_names = list(remaining_map.values())
                            break
                        ready, _ = ray.wait(
                            list(remaining_map.keys()),
                            num_returns=len(remaining_map),
                            timeout=timeout,
                        )
                        if not ready:
                            timed_out_names = list(remaining_map.values())
                            break
                        for ref in ready:
                            actor_name = remaining_map.pop(ref, "")
                            try:
                                ray.get(ref, timeout=0)
                            except (
                                ray.exceptions.RayError,
                                ValueError,
                                RuntimeError,
                            ) as exc:
                                Worker.logger.debug(
                                    f"Graceful shutdown RPC for worker {actor_name} ended with "
                                    f"{type(exc).__name__}: {exc}; proceeding with ray.kill()."
                                )
                except (ray.exceptions.RayError, ValueError, RuntimeError):
                    timed_out_names = []
                for actor_name in timed_out_names:
                    Worker.logger.warning(
                        f"Timed out waiting for worker {actor_name} graceful shutdown "
                        f"after {self.SHUTDOWN_RPC_TIMEOUT_S}s; proceeding with ray.kill()."
                    )

        # Unregister BEFORE ray.kill() so the background liveness loop cannot
        # race ahead with a fire-and-forget notification and bypass watcher wait.
        retirements = [
            (address, unique_id, generation)
            for _, address, _, unique_id, generation in entries
        ]
        notify_requests = wm.unregister_workers(
            retirements,
            return_notify_request=True,
            clear_auto_recovery=clear_auto_recovery,
        )

        kill_errors: dict[str, Exception] = {}
        if force:
            with ThreadPoolExecutor(max_workers=min(32, len(entries))) as executor:
                kills = {
                    name: executor.submit(ray.kill, worker_info.worker)
                    for worker_info, _, name, _, _ in entries
                }
                for name, future in kills.items():
                    try:
                        future.result()
                    except Exception as exc:
                        kill_errors[name] = exc
        else:
            for worker_info, _, actor_name, _, _ in entries:
                try:
                    ray.kill(worker_info.worker)
                except (ray.exceptions.RayError, ValueError, RuntimeError) as exc:
                    Worker.logger.debug(
                        f"Ignoring ray.kill error for worker {actor_name}: {exc}"
                    )

        start_time = time.monotonic()
        pending_alive = [actor_name for _, _, actor_name, _, _ in entries]
        use_batch = Worker._is_default_check_worker_alive()
        state_api_available = use_batch
        while pending_alive:
            if state_api_available:
                alive_names = Worker.list_alive_worker_names()
                if alive_names is not None:
                    still_alive: list[str] = []
                    for name in pending_alive:
                        if name in alive_names or Worker.check_worker_alive(name):
                            still_alive.append(name)
                    pending_alive = still_alive
                else:
                    # State API / dashboard unavailable; switch to direct GCS check.
                    state_api_available = False
                    pending_alive = [
                        name
                        for name in pending_alive
                        if Worker._check_worker_alive_via_gcs(name)
                    ]
            else:
                checker = (
                    Worker._check_worker_alive_via_gcs
                    if use_batch
                    else Worker.check_worker_alive
                )
                pending_alive = [name for name in pending_alive if checker(name)]
            if not pending_alive:
                break
            if time.monotonic() - start_time >= 30:
                for actor_name in pending_alive:
                    Worker.logger.warning(
                        f"Timed out waiting for worker {actor_name} to terminate after ray.kill()."
                    )
                break
            time.sleep(0.01)

        self._wait_for_gcs_actor_release(
            [actor_name for _, _, actor_name, _, _ in entries], start_time=start_time
        )
        # A worker may finish registering between the first unregister and kill.
        retry = [
            (address, uid, generation)
            for address, uid, generation in retirements
            if uid is not None and address not in notify_requests
        ]
        if retry:
            notify_requests.update(
                wm.unregister_workers(
                    retry,
                    return_notify_request=True,
                    clear_auto_recovery=clear_auto_recovery,
                )
            )
        for request in notify_requests.values():
            if request is not None:
                Worker.wait_for_cmd_responses(*request, timeout_s=5.0)

        # A concurrent death can make ray.kill fail even though the actor is gone.
        for name in pending_alive:
            if name in kill_errors:
                raise kill_errors[name]

    def update_state(self, ranks: Optional[list[int]] = None):
        """Refresh worker-group state after membership changes.

        Per-worker ``update_state`` is dispatched through the worker command channel (served
        by each worker's dispatcher thread), not a direct actor call. This way it is not
        blocked by a worker busy running a long-lived method (e.g. an env ``interact`` loop)
        on its main thread, so scaling up a group with in-flight work keeps every worker's
        world size consistent.
        """
        self._require_owner("update_state")
        with self._lifecycle_lock:
            with self._membership_lock:
                self._sort_workers()
                target_ranks = set(ranks) if ranks is not None else None
                workers = [
                    worker_info
                    for worker_info in self._workers
                    if target_ranks is None or worker_info.rank in target_ranks
                ]
                world_size = len(self._workers)

            if self._cluster is None or world_size == 0 or not workers:
                self._world_size = world_size
                self._group_size = world_size
                return

            from ..manager import WorkerManager

            wm = WorkerManager.get_proxy()
            alive_ranks = set(wm.get_group_ranks(self._worker_group_name))
            for worker_info in workers:
                if worker_info.rank not in alive_ranks:
                    addr = WorkerAddress(self._worker_group_name, worker_info.rank)
                    raise RuntimeError(
                        f"update_state failed: target {addr.get_name()} is not alive "
                        f"in group {self._worker_group_name}."
                    )

            responses = self._dispatch_update_state(workers, world_size)
            failed = [response for response in responses if not response.success]
            if failed:
                raise RuntimeError(
                    f"update_state failed on ranks {[r.rank for r in failed]} in group "
                    f"{self._worker_group_name}: {failed[0].error}"
                )
            self._world_size = world_size
            self._group_size = world_size

    def _refresh_live_workers_state(
        self, *, required_ranks: Optional[set[int]] = None
    ) -> None:
        """Refresh world_size on currently live workers, tolerating dead siblings."""
        required = set(required_ranks or ())
        with self._lifecycle_lock:
            with self._membership_lock:
                self._sort_workers()
                local_workers = list(self._workers)

            if self._cluster is None or not local_workers:
                self._world_size = len(local_workers)
                self._group_size = len(local_workers)
                return

            from ..manager import WorkerManager

            wm = WorkerManager.get_proxy()
            for attempt in range(2):
                alive_ranks = set(wm.get_group_ranks(self._worker_group_name))
                missing_required = sorted(required - alive_ranks)
                if missing_required:
                    raise RuntimeError(
                        f"update_state failed: required ranks {missing_required} are not alive "
                        f"in group {self._worker_group_name}."
                    )
                live_workers = [w for w in local_workers if w.rank in alive_ranks]
                world_size = len(live_workers)
                if world_size == 0:
                    self._world_size = 0
                    self._group_size = 0
                    return
                responses = self._dispatch_update_state(live_workers, world_size)
                failed = [r for r in responses if not r.success]
                if not failed:
                    self._world_size = world_size
                    self._group_size = world_size
                    return
                failed_ranks = {r.rank for r in failed}
                if attempt == 0 and not (failed_ranks & required):
                    alive_after = set(wm.get_group_ranks(self._worker_group_name))
                    if not (failed_ranks & alive_after):
                        # Dead sibling crashed mid-RPC; retry once on remaining live workers.
                        continue
                raise RuntimeError(
                    f"update_state failed on ranks {[r.rank for r in failed]} in group "
                    f"{self._worker_group_name}: {failed[0].error}"
                )

    def shutdown(self):
        """Shutdown the worker group and release resources."""
        self._require_owner("shutdown")
        with self._recovery_state_lock:
            already_shut_down = self._is_shut_down
            self._is_shut_down = True
            self._pending_recovery_ranks.clear()
        for result in self._snapshot_inflight_results():
            result._mark_ranks_terminal_forced(list(result._target_ranks))
        with self._lifecycle_lock:
            with self._recovery_state_lock:
                pending_snapshot = sorted(self._pending_recovery_ranks)
                self._pending_recovery_ranks.clear()
            http_running = self._http_server is not None
            if http_running:
                self.stop_http_server()
            with self._membership_lock:
                workers_to_shutdown = list(self._workers)
                self._workers.clear()
                known_ranks = list(self._placements_by_rank)
            if already_shut_down and not workers_to_shutdown and not http_running:
                return
            if ray.is_initialized():
                self._shutdown_workers(workers_to_shutdown, clear_auto_recovery=True)
                self._clear_dead_ranks_auto_recovery(known_ranks)
        emit_scheduler_trace(
            "group_shutdown",
            group_name=self._worker_group_name,
            pending_recovery_ranks=pending_snapshot,
        )

    def _standby_names(self, ranks: list[int]) -> list[str]:
        return [
            WorkerAddress.from_parent_name_rank(
                self._worker_group_name, rank
            ).get_name()
            for rank in ranks
        ]

    def _prepare_standbys(self, ranks: list[int] | None = None) -> None:
        if not self._standby:
            return
        active = self._active_ranks()
        if not active:
            return
        # Resizing changes the import environment even for surviving ranks.
        # After recovery only the consumed spares need to be replenished.
        master = self._placements_by_rank[active[0]]
        self._cluster.prepare_standbys(
            self._standby_names(active if ranks is None else ranks),
            world_size=len(active),
            master_addr=self._cluster.get_node_ip(master.cluster_node_rank),
        )

    def _create_workers(self):
        """Create workers in the group, each worker is placed on a different GPU."""
        placements = self._placement_strategy.get_placement(
            self._cluster,
            self._isolate_gpu,
            worker_group_name=self._worker_group_name,
        )
        self._create_workers_from_placements(placements)
        self._sort_workers()
        self._world_size = len(self._workers)

    def _launch_placements(
        self,
        placements: list[Placement],
        sync_all_workers: bool = True,
    ) -> None:
        """Atomically launch already-resolved placements and synchronize group state."""
        launched_ranks = sorted(placement.rank for placement in placements)
        entered_update_state = False
        try:
            with self._membership_lock:
                self._create_workers_from_placements(placements)
                self._sort_workers()
                rank_worker_map = self._rank_to_worker()
                ready_refs = [
                    rank_worker_map[rank]._is_ready.remote()
                    for rank in launched_ranks
                    if rank in rank_worker_map
                ]
            if ready_refs:
                ray.get(ready_refs)
            self._wait_for_worker_up(expected_ranks=launched_ranks)
            entered_update_state = True
            self.update_state(None if sync_all_workers else launched_ranks)
            self._prepare_standbys()
        except Exception:
            emit_scheduler_trace(
                "scale_up_rollback",
                group_name=self._worker_group_name,
                ranks=list(launched_ranks),
            )
            self._scale_down_if_active(
                launched_ranks,
                force=True,
                clear_auto_recovery=True,
            )
            if entered_update_state:
                try:
                    self._refresh_live_workers_state()
                except (
                    ray.exceptions.RayError,
                    RuntimeError,
                    ValueError,
                ) as refresh_err:
                    Worker.logger.debug(
                        f"Best-effort survivor refresh after scale_up rollback failed "
                        f"for group {self._worker_group_name}: {refresh_err}"
                    )
            raise

    def _recover_failed_workers(self, failed_ranks: list[int]) -> list[int]:
        """Try to relaunch failed ranks on their last known placements."""
        with self._lifecycle_lock:
            with self._recovery_state_lock:
                if self._is_shut_down:
                    return []
                cancelled = set(self._cancelled_recovery_ranks)
            with self._membership_lock:
                active_ranks = set(self._active_ranks())
                placements_to_recover: list[Placement] = []
                already_active = [
                    rank
                    for rank in failed_ranks
                    if rank in active_ranks and rank not in cancelled
                ]
                for rank in failed_ranks:
                    if rank in active_ranks or rank in cancelled:
                        continue
                    placement = self._placements_by_rank.get(rank)
                    if placement is None:
                        Worker.logger.warning(
                            f"Auto recovery for worker group {self._worker_group_name} skipped rank {rank}: original placement is unavailable."
                        )
                        continue
                    try:
                        node_info = self._cluster.get_node_info(
                            placement.cluster_node_rank
                        )
                    except ValueError:
                        Worker.logger.warning(
                            f"Auto recovery for worker group {self._worker_group_name} skipped rank {rank}: original node rank {placement.cluster_node_rank} no longer exists."
                        )
                        continue
                    if not node_info.alive:
                        Worker.logger.warning(
                            f"Auto recovery for worker group {self._worker_group_name} skipped rank {rank}: original node rank {placement.cluster_node_rank} is dead."
                        )
                        continue
                    placements_to_recover.append(deepcopy(placement))

            if self._restart_group_on_failure and (
                len(placements_to_recover) + len(already_active) != len(failed_ranks)
            ):
                return []
            if len(placements_to_recover) == 0:
                return sorted(already_active)

            launched_ranks = [placement.rank for placement in placements_to_recover]
            Worker.logger.info(
                f"Auto recovery for worker group {self._worker_group_name} attempting ranks {launched_ranks} on original placements."
            )

            def _rollback_relaunch(ranks_to_rollback: list[int]) -> None:
                emit_scheduler_trace(
                    "scale_up_rollback",
                    group_name=self._worker_group_name,
                    ranks=list(ranks_to_rollback),
                )
                self._scale_down_if_active(
                    ranks_to_rollback,
                    force=True,
                    clear_auto_recovery=False,
                )

            try:
                with self._membership_lock:
                    self._create_workers_from_placements(
                        placements_to_recover, recovering=True
                    )
                    self._sort_workers()
                    rank_worker_map = self._rank_to_worker()
                    ready_refs = {
                        rank: rank_worker_map[rank]._is_ready.remote()
                        for rank in launched_ranks
                        if rank in rank_worker_map
                    }
                if self._restart_group_on_failure:
                    # Surface failures even when a peer is blocked in initialization.
                    ray.get([ready_refs[r] for r in launched_ranks])
            except Exception as error:
                Worker.logger.warning(
                    f"Auto recovery for worker group {self._worker_group_name} failed to allocate ranks {launched_ranks}: {error}"
                )
                _rollback_relaunch(launched_ranks)
                return sorted(already_active)

            succeeded_ranks: list[int] = []
            failed_launch_ranks: list[int] = []
            for rank in launched_ranks:
                ref = ready_refs.get(rank)
                if ref is None:
                    failed_launch_ranks.append(rank)
                    continue
                try:
                    if not self._restart_group_on_failure:
                        ray.get(ref)
                    self._wait_for_worker_up(expected_ranks=[rank])
                    succeeded_ranks.append(rank)
                except Exception as error:
                    Worker.logger.warning(
                        f"Auto recovery for worker group {self._worker_group_name} failed to relaunch rank {rank}: {error}"
                    )
                    failed_launch_ranks.append(rank)
                    if self._restart_group_on_failure:
                        _rollback_relaunch(launched_ranks)
                        return []

            if failed_launch_ranks:
                _rollback_relaunch(failed_launch_ranks)

            if succeeded_ranks:
                try:
                    self._refresh_live_workers_state(
                        required_ranks=set(succeeded_ranks)
                    )
                except Exception as error:
                    Worker.logger.warning(
                        f"Auto recovery for worker group {self._worker_group_name} failed to refresh state for recovered ranks {succeeded_ranks}: {error}"
                    )
                    _rollback_relaunch(succeeded_ranks)
                    succeeded_ranks = []

            if succeeded_ranks:
                failed_hooks = self._run_restart_hooks(succeeded_ranks)
                if failed_hooks:
                    if self._restart_group_on_failure:
                        _rollback_relaunch(launched_ranks)
                        return []
                    _rollback_relaunch(failed_hooks)
                    succeeded_ranks = [
                        r for r in succeeded_ranks if r not in failed_hooks
                    ]
                    self._refresh_survivors_after_unrecovered(failed_hooks)

            self._prepare_standbys(succeeded_ranks)
            recovered_ranks = sorted(already_active + succeeded_ranks)
            if recovered_ranks:
                Worker.logger.info(
                    f"Auto recovery for worker group {self._worker_group_name} restored ranks {recovered_ranks}."
                )
            return recovered_ranks

    def _run_restart_hooks(self, ranks: list[int]) -> list[int]:
        """Start hooks in parallel and return the ranks that failed before replay."""
        workers = self._rank_to_worker()
        results = self._snapshot_inflight_results()
        refs = {}
        failed = []
        for rank in ranks:
            info = WorkerRestartInfo(
                group_name=self._worker_group_name,
                rank=rank,
                world_size=self._world_size,
                restart_count=self._restart_counts_by_rank[rank],
                placement=deepcopy(self._placements_by_rank[rank]),
                previous_unique_id=self._previous_unique_ids.pop(rank, None),
                pending_calls=[
                    call
                    for result in results
                    if (call := result._describe_pending_call(rank)) is not None
                ],
            )
            try:
                refs[rank] = workers[rank]._invoke_restart_hook.remote(info)
            except Exception as error:
                Worker.logger.warning(
                    f"Failed to submit restart hook for {self._worker_group_name}:{rank}: {error}"
                )
                failed.append(rank)
        if self._restart_group_on_failure:
            if failed:
                return ranks
            try:
                ray.get(list(refs.values()))
            except Exception as error:
                Worker.logger.warning(
                    f"Restart hook failed for group {self._worker_group_name}: {error}"
                )
                return ranks
            return []
        for rank, ref in refs.items():
            try:
                ray.get(ref)
            except Exception as error:
                Worker.logger.warning(
                    f"Restart hook failed for {self._worker_group_name}:{rank}: {error}"
                )
                failed.append(rank)
        return failed

    def _create_workers_from_placements(
        self, placements: list[Placement], *, recovering: bool = False
    ) -> None:
        if len(placements) == 0:
            return
        # A partial launch must use the same master as the surviving group
        # even before the new actor can resolve it through WorkerManager.
        members = [self._placements_by_rank[w.rank] for w in self._workers] + placements
        master = min(members, key=lambda member: member.rank)
        master_addr = self._cluster.get_node_ip(master.cluster_node_rank)
        world_size = len(self._workers) + len(placements)
        # Resolve per-rank interpreters before spawning actors so an invalid
        # interpreter config fails without leaking earlier ranks.
        interpreters = [
            self._worker_cls.python_interpreter_for_rank(
                placement.rank,
                world_size,
                *self._worker_cls_args,
                **self._worker_cls_kwargs,
            )
            for placement in placements
        ]
        for placement, interpreter in zip(placements, interpreters):
            worker_name = WorkerAddress.from_parent_name_rank(
                self._worker_group_name, placement.rank
            ).get_name()
            accelerator_type = self._cluster.get_node_info(
                placement.cluster_node_rank
            ).accelerator_type
            accelerator_model = self._cluster.get_node_info(
                placement.cluster_node_rank
            ).accelerator_model
            worker_unique_id = uuid.uuid4().hex[:8]
            restart_count = 0
            if recovering:
                restart_count = self._restart_counts_by_rank.get(placement.rank, 0) + 1
                self._restart_counts_by_rank[placement.rank] = restart_count
            env_vars = {
                "GROUP_NAME": self._worker_group_name,
                "WORKER_NAME": worker_name,
                "WORKER_UNIQUE_ID": worker_unique_id,
                "WORKER_RESTART_COUNT": str(restart_count),
                "MASTER_ADDR": master_addr,
                "WORLD_SIZE": str(world_size),
                "RANK": str(placement.rank),
                "NODE_RANK": str(placement.placement_node_rank),
                "CLUSTER_NODE_RANK": str(placement.cluster_node_rank),
                "LOCAL_ACCELERATOR_RANK": str(placement.local_accelerator_rank),
                "NODE_LOCAL_RANK": str(placement.local_rank),
                "NODE_LOCAL_WORLD_SIZE": str(placement.local_world_size),
                "AUTO_RECOVERY": (
                    "1"
                    if (self._max_restarts != 0 and self._max_func_retries != 0)
                    else "0"
                ),
                "RAY_ACTOR": str(1),
                "CLUSTER_NAMESPACE": Cluster.NAMESPACE,
                "CATCH_SYSTEM_FAILURE": "1"
                if self._catch_system_failure
                else "0",  # Inform the Worker process to catch signals
                "VISIBLE_DEVICES": ",".join(placement.visible_accelerators),
                "ACCELERATOR_TYPE": str(accelerator_type),
                "ACCELERATOR_MODEL": accelerator_model,
                "ISOLATE_ACCELERATOR": "1" if placement.isolate_accelerator else "0",
                "LOCAL_HARDWARE_RANKS": ",".join(
                    map(str, placement.local_hardware_ranks)
                ),
                "NODE_GROUP_LABEL": placement.node_group_label,
            }
            env_vars.update(
                AcceleratorUtil.get_accelerator_env_var(
                    accelerator_type, placement.visible_accelerators
                )
            )

            if self._standby:
                extra = self._worker_cls.standby_environment(
                    *self._worker_cls_args, **self._worker_cls_kwargs
                )
                conflicts = env_vars.keys() & extra.keys()
                if conflicts:
                    raise ValueError(
                        f"standby_environment must not override scheduler variables: {sorted(conflicts)}"
                    )
                env_vars.update(extra)

            worker = self._cluster.allocate(
                cls=self._worker_cls,
                worker_name=worker_name,
                worker_rank=placement.rank,
                node_rank=placement.cluster_node_rank,
                max_concurrency=self._max_concurrency,
                env_vars=env_vars,
                node_group_label=placement.node_group_label,
                disable_distributed_log=self._disable_distributed_log,
                cls_args=self._worker_cls_args,
                cls_kwargs=self._worker_cls_kwargs,
                python_interpreter_path=interpreter,
                standby=self._standby,
            )

            self._workers.append(
                WorkerGroup.WorkerRank(
                    rank=placement.rank,
                    worker=worker,
                    unique_id=worker_unique_id,
                )
            )
            self._placements_by_rank[placement.rank] = deepcopy(placement)

            node_group = self._cluster.get_node_group(placement.node_group_label)
            node = self._cluster.get_node_info(placement.cluster_node_rank)
            cfg_env_vars = node_group.get_node_env_vars(placement.cluster_node_rank)
            node_python = (
                node_group.get_node_python_interpreter_path(placement.cluster_node_rank)
                or node.python_interpreter_path
            )
            Worker.logger.debug(
                f"Worker rank {placement.rank} in group {self.worker_group_name} launched with cfg env vars: {cfg_env_vars}, env vars: {env_vars}, python interpreter {interpreter or node_python}."
            )

    def _attach_cls_func(self):
        """Attach the class function to the worker group so they can be called directly via the worker group instance.

        This allows execution of the original class methods collectively across multiple workers in the group.
        """
        # Get all callable methods of the WorkerGroup class and the Worker class
        worker_group_cls_func_list = [
            func
            for func in dir(WorkerGroup)
            if callable(getattr(WorkerGroup, func)) and not func.startswith("_")
        ]
        hidden_worker_group_cls_func_list = [
            func
            for func in dir(WorkerGroup)
            if callable(getattr(WorkerGroup, func))
            and func.startswith("_")
            and not func.startswith("__")
        ]
        func_list = [
            func
            for func in dir(self._worker_cls)
            if callable(getattr(self._worker_cls, func)) and not func.startswith("_")
        ]
        hidden_func_list = [
            func
            for func in dir(self._worker_cls)
            if callable(getattr(self._worker_cls, func))
            and func.startswith("_")
            and not func.startswith("__")
        ]
        for func_name in func_list:
            if func_name == "on_restart":
                continue  # Only automatic recovery invokes this lifecycle hook.
            if func_name in worker_group_cls_func_list:
                if func_name == "update_state":
                    # Use WorkerGroup.update_state as the authoritative API.
                    continue
                raise ValueError(
                    f"Function {func_name} already exists in the {WorkerGroup.__name__} class, please rename it in the {self._worker_cls} class."
                )
            else:
                setattr(self, func_name, WorkerGroupFunc(self, func_name))

        for func_name in hidden_func_list:
            if func_name in hidden_worker_group_cls_func_list:
                raise ValueError(
                    f"Function {func_name} already exists in the {WorkerGroup.__name__} class, please rename it in the {self._worker_cls} class."
                )
            else:
                # If the function starts with an underscore, create a HiddenWorkerGroupFunc
                setattr(
                    self,
                    func_name,
                    HiddenWorkerGroupFunc(func_name, self._worker_cls.__name__),
                )

        # Attach ready checking func
        setattr(self, "_is_ready", WorkerGroupFunc(self, "_is_ready"))

    def _get_worker_actor_name(self, rank: int) -> str:
        """Get the immutable Ray actor name for the given current group rank."""
        from ..manager import WorkerManager

        worker_manager = WorkerManager.get_proxy()
        worker_info = worker_manager.get_worker_info(
            WorkerAddress(self._worker_group_name, rank)
        )
        if worker_info is not None:
            return worker_info.actor_name

        rank_worker_map = self._rank_to_worker()
        assert rank in rank_worker_map, (
            f"Cannot get worker actor for rank {rank} in group {self._worker_group_name}."
        )
        return ray.get(rank_worker_map[rank].get_actor_name.remote())

    def _resolve_http_target_ranks(self, ranks: Optional[list[int]]) -> list[int]:
        """Resolve HTTP target ranks, defaulting to all active ranks."""
        active_ranks = self._active_ranks()
        if ranks is None:
            return active_ranks

        invalid_ranks = [rank for rank in ranks if rank not in active_ranks]
        if invalid_ranks:
            raise ValueError(f"Invalid rank(s) specified: {invalid_ranks}")
        return list(ranks)

    def start_http_server(
        self,
        host: str = "0.0.0.0",
        port: Optional[int] = None,
        path: str = "/call",
    ) -> HttpServerInfo:
        """Start an :class:`HTTPServer` that dispatches registered worker functions."""
        if self._http_server is not None:
            raise RuntimeError(
                f"HTTP server for worker group {self._worker_group_name} is already running."
            )

        from aiohttp import web

        from ..connection import HTTPServer

        self._http_registered_functions = self._worker_cls.get_public_worker_methods()
        if not self._http_registered_functions:
            raise ValueError(
                f"Worker class {self._worker_cls.__name__} has no public callable functions."
            )

        normalized_path = path if path.startswith("/") else f"/{path}"
        server = HTTPServer(host=host, port=0 if port is None else port)

        @server.post(normalized_path)
        async def handle_call(payload):
            response_payload, status_code = await asyncio.to_thread(
                self._handle_http_call, payload
            )
            if status_code == 200:
                return response_payload
            return web.json_response(response_payload, status=status_code)

        @server.get("/healthz")
        def healthz():
            return {
                "status": "ok",
                "worker_group": self._worker_group_name,
                "registered_functions": sorted(self._http_registered_functions.keys()),
            }

        loop = asyncio.new_event_loop()
        loop_ready = threading.Event()

        def _run_loop() -> None:
            asyncio.set_event_loop(loop)
            loop_ready.set()
            loop.run_forever()
            loop.close()

        thread = threading.Thread(
            target=_run_loop,
            name=f"{self._worker_group_name}_http_server",
            daemon=True,
        )
        thread.start()
        loop_ready.wait()

        try:
            asyncio.run_coroutine_threadsafe(server.start(), loop).result(timeout=30)
        except BaseException:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=5)
            raise

        self._http_server = server
        self._http_server_loop = loop
        self._http_server_thread = thread
        self._http_server_host = host
        self._http_server_port = server.port
        self._http_server_path = normalized_path
        current_node_address = ray.util.get_node_ip_address()

        return HttpServerInfo(
            host=current_node_address,
            port=self._http_server_port,
            path=self._http_server_path,
            url=(
                f"http://{current_node_address}:{self._http_server_port}"
                f"{self._http_server_path}"
            ),
        )

    def _handle_http_call(self, payload: dict) -> tuple[dict, int]:
        """Validate and execute a single HTTP request payload."""
        if not isinstance(payload, dict):
            return {"error": "POST body must be a JSON object."}, 400

        function_name = payload.get("function")
        if not isinstance(function_name, str) or function_name == "":
            return {
                "error": "POST body must include a non-empty 'function' string."
            }, 400

        if function_name not in self._http_registered_functions:
            return {
                "error": f"Function '{function_name}' is not a public method on {self._worker_cls.__name__}.",
                "registered_functions": sorted(self._http_registered_functions.keys()),
            }, 400

        args = payload.get("args", [])
        kwargs = payload.get("kwargs", {})
        ranks = payload.get("ranks")

        if not isinstance(args, list):
            return {"error": "'args' must be a JSON array."}, 400
        if not isinstance(kwargs, dict):
            return {"error": "'kwargs' must be a JSON object."}, 400
        if isinstance(ranks, int):
            ranks = [ranks]
        if ranks is not None and (
            not isinstance(ranks, list)
            or not all(isinstance(rank, int) for rank in ranks)
        ):
            return {
                "error": "'ranks' must be omitted, an integer, or an array of integers."
            }, 400

        try:
            target_ranks = self._resolve_http_target_ranks(ranks)
        except ValueError as exc:
            return {"error": str(exc)}, 400

        request_id = payload.get("request_id", uuid.uuid4().hex)
        worker_addresses = [
            WorkerAddress(self._worker_group_name, rank) for rank in target_ranks
        ]
        target_unique_ids: dict[WorkerAddress, str | None] = {}
        target_generations: dict[WorkerAddress, int | None] = {}
        with self._membership_lock:
            rank_meta = {
                worker_info.rank: (worker_info.unique_id, worker_info.generation)
                for worker_info in self._workers
            }
        wm = None
        for rank, addr in zip(target_ranks, worker_addresses, strict=True):
            uid, gen = rank_meta.get(rank, (None, None))
            if (uid is None or gen is None) and self._cluster is not None:
                if wm is None:
                    from ..manager import WorkerManager

                    wm = WorkerManager.get_proxy()
                info = wm.get_worker_info(addr)
                if (
                    info is not None
                    and info.alive
                    and (uid is None or info.unique_id == uid)
                ):
                    if uid is None:
                        uid = info.unique_id
                    if gen is None and info.generation > 0:
                        gen = info.generation
            if uid is not None:
                target_unique_ids[addr] = uid
            if gen is not None:
                target_generations[addr] = gen
        responses = Worker.dispatch_worker_cmd(
            function_name=function_name,
            worker_addresses=worker_addresses,
            args=tuple(args),
            kwargs=kwargs,
            request_id=request_id,
            target_unique_ids=target_unique_ids or None,
            target_generations=target_generations or None,
        )

        response_payload = {
            "request_id": request_id,
            "function": function_name,
            "results": [asdict(response) for response in responses if response.success],
            "errors": [
                asdict(response) for response in responses if not response.success
            ],
        }
        status_code = 200 if not response_payload["errors"] else 500
        return response_payload, status_code

    def stop_http_server(self):
        """Stop the worker group's :class:`HTTPServer`."""
        server = self._http_server
        loop = self._http_server_loop
        thread = self._http_server_thread
        if server is None:
            return

        self._http_server = None
        self._http_server_loop = None
        self._http_server_thread = None
        self._http_server_host = None
        self._http_server_port = None
        self._http_registered_functions = {}

        if loop is not None and not loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(server.close(), loop).result(
                    timeout=10
                )
            finally:
                loop.call_soon_threadsafe(loop.stop)
        if thread is not None:
            thread.join(timeout=5)


class HiddenWorkerGroupFunc:
    """Hidden functions that start with an underscore are not exposed to the user."""

    def __init__(self, func_name: str, cls_name):
        """Initialize the hidden function (function that starts with an underscore) to attach to WorkerGroup.

        Args:
            func_name (str): The name of the function.
            cls_name (str): The name of the class that the function belongs to.

        """
        self._func_name = func_name
        self._cls_name = cls_name

    def __call__(self, *args, **kwargs):
        """Raise an error if the user tries to call a hidden function directly.

        This is to prevent users from calling functions that are not meant to be called publicly.

        Raises:
            ValueError: If the user tries to call a hidden function directly.

        """
        raise ValueError(
            f"Function {self._func_name} of class {self._cls_name} is hidden (starts with an '_') and cannot be called directly via {WorkerGroup.__name__}. You can either remove the '_' or implement its logic somewhere else."
        )


class _WorkerGroupCallProxy(Generic[WorkerClsType]):
    """Immutable per-call view over a WorkerGroup with scoped ranks and error policy."""

    def __init__(
        self,
        worker_group: WorkerGroup[WorkerClsType],
        ranks: Optional[list[int]] = None,
        on_error: Optional[ErrorPolicy] = None,
    ):
        """Initialize a scoped call view over ``worker_group``."""
        self._worker_group = worker_group
        self._ranks = list(ranks) if ranks is not None else None
        self._on_error = on_error

    def execute_on(
        self,
        *ranks: int,
        on_error: Optional[ErrorPolicy] = None,
    ) -> "_WorkerGroupCallProxy[WorkerClsType] | WorkerClsType":
        """Return a view restricted to ``ranks`` and optional ``on_error`` policy."""
        if len(set(ranks)) != len(ranks):
            raise ValueError(
                f"Duplicate rank(s) specified in execute_on: {list(ranks)}."
            )
        policy = (
            self._on_error if on_error is None else _validate_error_policy(on_error)
        )
        return _WorkerGroupCallProxy(
            self._worker_group, ranks=list(ranks), on_error=policy
        )

    def on_error(
        self,
        policy: ErrorPolicy,
    ) -> "_WorkerGroupCallProxy[WorkerClsType] | WorkerClsType":
        """Return a view that applies ``policy`` to the remote call."""
        return _WorkerGroupCallProxy(
            self._worker_group,
            ranks=self._ranks,
            on_error=_validate_error_policy(policy),
        )

    def __reduce__(self):
        """Serialize the scoped view with its group, rank selection, and error policy."""
        return (type(self), (self._worker_group, self._ranks, self._on_error))

    def __getattr__(self, name: str):
        """Bind remote WorkerGroup functions to this proxy's ranks and error policy."""
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        attr = getattr(self._worker_group, name)
        if isinstance(attr, WorkerGroupFunc):
            return attr._bind(execution_ranks=self._ranks, on_error=self._on_error)
        return attr


class WorkerGroupFunc:
    """Public functions of the WorkerGroup that can be called directly."""

    def __init__(self, worker_group: WorkerGroup, func_name: str):
        """Initialize the WorkerGroupFunc to attach to WorkerGroup.

        Args:
            worker_group (WorkerGroup): The worker group to attach the function to.
            func_name (str): The name of the function.

        """
        self._worker_group = worker_group
        self._func_name = func_name

    @property
    def worker_group(self) -> WorkerGroup:
        """Get the worker group this function belongs to."""
        return self._worker_group

    @property
    def func_name(self) -> str:
        """Get the name of the function."""
        return self._func_name

    def _bind(
        self,
        *,
        execution_ranks: Optional[list[int]] = None,
        on_error: Optional[ErrorPolicy] = None,
    ):
        """Return a callable bound to fixed per-call target ranks and error policy."""

        def _bound(*args, **kwargs):
            return self._dispatch(
                args,
                kwargs,
                execution_ranks=execution_ranks,
                on_error=on_error,
            )

        return _bound

    def __call__(self, *args, **kwargs):
        """Execute the function on all active ranks in the worker group.

        This method collects the results from all workers in the group and returns a WorkerGroupFuncResult.
        """
        return self._dispatch(args, kwargs, execution_ranks=None, on_error=None)

    def _dispatch(
        self,
        args: tuple,
        kwargs: dict,
        *,
        execution_ranks: Optional[list[int]],
        on_error: Optional[ErrorPolicy],
    ):
        """Dispatch the function with explicit per-call ranks and error policy."""
        effective_on_error = on_error
        if effective_on_error is ErrorPolicy.PRUNE:
            self._worker_group._require_owner("use ErrorPolicy.PRUNE")
        refs_by_rank: dict[int, ray.remote_function.RemoteFunction] = {}
        dispatched_workers: dict[int, Any] = {}
        with self._worker_group._membership_lock:
            if effective_on_error is None:
                effective_failover = self._worker_group._failover
                effective_max_restarts = self._worker_group._max_restarts
                effective_max_func_retries = self._worker_group._max_func_retries
            elif effective_on_error is ErrorPolicy.FAILOVER:
                effective_failover = True
                effective_max_restarts = self._worker_group._max_restarts
                effective_max_func_retries = self._worker_group._max_func_retries
            else:
                effective_failover = False
                effective_max_restarts = 0
                effective_max_func_retries = 0

            if not self._worker_group._is_owner:
                if effective_on_error is None and not effective_failover:
                    # Non-owner handles are read-only RPC views: explicit
                    # ErrorPolicy.PRUNE was rejected above, and implicit
                    # failover=False normalizes to RAISE without mutating membership.
                    effective_on_error = ErrorPolicy.RAISE
                effective_max_restarts = 0
                effective_max_func_retries = 0

            recovery_enabled = (
                effective_max_restarts != 0 and effective_max_func_retries != 0
            )
            # A replacement is present during registration and its restart hook.
            # Keep new calls on the existing replay path until recovery publishes it.
            with self._worker_group._recovery_state_lock:
                pending = (
                    self._worker_group._pending_recovery_ranks
                    - self._worker_group._cancelled_recovery_ranks
                )
            rank_worker_info_map = {
                worker_info.rank: worker_info
                for worker_info in self._worker_group._workers
                if worker_info.rank not in pending
            }
            active_ranks = sorted(rank_worker_info_map.keys())
            pending_recovery_ranks = pending if recovery_enabled else set()

            target_ranks = execution_ranks
            if target_ranks is None:
                target_ranks = sorted(set(active_ranks) | set(pending_recovery_ranks))
            invalid_ranks = [
                rank
                for rank in target_ranks
                if rank not in rank_worker_info_map
                and rank not in pending_recovery_ranks
            ]
            assert not invalid_ranks, f"Invalid rank(s) specified: {invalid_ranks}"

            for rank in target_ranks:
                worker_info = rank_worker_info_map.get(rank)
                if worker_info is None:
                    continue
                refs_by_rank[rank] = getattr(
                    worker_info.worker, self._func_name
                ).remote(*args, **kwargs)
                dispatched_workers[rank] = worker_info.worker

            return WorkerGroupFuncResult(
                self._worker_group,
                refs_by_rank,
                self._func_name,
                self._worker_group._worker_cls.__name__,
                list(target_ranks),
                args,
                kwargs,
                effective_max_restarts,
                effective_max_func_retries,
                effective_failover,
                dispatched_workers=dispatched_workers,
                on_error=effective_on_error,
            )


class WorkerGroupFuncResult:
    """A result object that contains the results of a function executed on a WorkerGroup."""

    AUTO_RECOVERY_RETRY_INTERVAL_S = 1.0

    _group_refs: dict[int, ray.ObjectRef] | None = None

    def __init__(
        self,
        worker_group: WorkerGroup,
        results: dict[int, ray.remote_function.RemoteFunction],
        func_name: str,
        cls_name: str,
        target_ranks: list[int],
        args: tuple,
        kwargs: dict,
        max_restarts: int,
        max_func_retries: int,
        failover: bool = True,
        dispatched_workers: Optional[dict[int, Any]] = None,
        on_error: Optional[ErrorPolicy] = None,
    ):
        """Initialize the WorkerGroupFuncResult with the results of the Ray function execution.

        Upon creation, it starts a thread to wait for the results to complete.

        Args:
            worker_group (WorkerGroup): The worker group that the function was executed on.
            results (dict[int, ray.remote_function.RemoteFunction]): Rank-to-ref map
                for the submitted Ray function execution.
            func_name (str): The name of the function that was executed.
            cls_name (str): The name of the class that the function belongs to.
            target_ranks (list[int]): Group ranks corresponding to ``results``.
            args (tuple): Positional arguments used for the remote call.
            kwargs (dict): Keyword arguments used for the remote call.
            max_restarts (int): Maximum number of worker restarts per rank.
                Set to ``-1`` for unlimited.
            max_func_retries (int): Maximum number of function retries per rank.
                Set to ``-1`` for unlimited.
            failover (bool): If True (default), terminate the main process on
                unrecoverable failure. If False, the driver stays alive: with
                recovery disabled, failed ranks are pruned and return ``None``;
                with recovery enabled, exhausting retry budgets raises
                ``WorkerGroupFuncExecutionError`` from ``.wait()``.
            dispatched_workers (Optional[dict[int, Any]]): Rank-to-actor handle
                map captured at dispatch time so stale failures never tear down
                a newly recovered replacement actor.
            on_error (Optional[ErrorPolicy]): Optional per-call error policy
                override (:class:`ErrorPolicy`).

        """
        self._worker_group: WorkerGroup = worker_group
        self._call_id = str(uuid.uuid4())
        self._remote_results_by_rank = dict(results)
        # The wait thread can still be blocked on refs from the previous group.
        self._group_refs = (
            dict(results) if worker_group._restart_group_on_failure else None
        )
        self._dispatched_workers_by_rank: dict[int, Any] = dict(
            dispatched_workers or {}
        )
        self._local_results = None
        self._wait_error: Optional[BaseException] = None
        self._func_name = func_name
        self._pid = os.getpid()
        self._cls_name = cls_name
        self._target_ranks = target_ranks
        self._args = args
        self._kwargs = kwargs
        self._max_restarts = max_restarts
        self._max_func_retries = max_func_retries
        self._failover = failover
        self._on_error = on_error
        self._restart_counts = dict.fromkeys(target_ranks, 0)
        self._func_retry_counts = dict.fromkeys(target_ranks, 0)
        self._last_errors: dict[int, BaseException | str] = {}
        self._failure_exception: WorkerGroupFuncExecutionError | None = None
        self._wait_done = False
        self._done_event = threading.Event()
        self._state_lock = threading.RLock()
        self._pending_replay_refs: dict[int, ray.remote_function.RemoteFunction] = {}
        self._ranks_waiting_for_replay: set[int] = set(target_ranks) - set(
            self._remote_results_by_rank
        )
        self._failed_ranks: set[int] = set()
        # Ranks whose result this call has already collected.
        self._resolved_ranks: set[int] = set()
        self._terminal_ranks: set[int] = set()
        self._cancelled_ranks: set[int] = set()
        self._replay_condition = threading.Condition(self._state_lock)

        # Every definition should be put before the thread starts
        emit_scheduler_trace(
            "ar_call_start",
            call_id=self._call_id,
            group_name=self._worker_group._worker_group_name,
            target_ranks=list(self._target_ranks),
            max_restarts=self._max_restarts,
            max_func_retries=self._max_func_retries,
            failover=self._failover,
            on_error=(
                self._on_error.value
                if self._on_error is not None
                else (
                    ErrorPolicy.FAILOVER.value
                    if self._failover
                    else ErrorPolicy.RAISE.value
                    if self._recovery_enabled()
                    else ErrorPolicy.PRUNE.value
                )
            ),
        )
        self._worker_group._register_inflight_result(self)
        self._wait_thread = threading.Thread(target=self._wait_for_results, daemon=True)
        self._wait_thread.start()

    @property
    def call_id(self) -> str:
        """Get the logical call identifier for inflight tracking."""
        return self._call_id

    def _trigger_recovery(self, ranks: list[int]) -> None:
        """Kick off a recovery attempt in a background thread.

        Running recovery off the wait thread lets the main collection loop keep
        draining remaining pending refs while relaunch and replay happen in
        parallel.
        """
        if not ranks:
            return
        thread = threading.Thread(
            target=self._worker_group._recover_inflight_ranks,
            args=(list(ranks),),
            daemon=True,
        )
        thread.start()

    def _schedule_on_ranks(
        self, ranks: list[int]
    ) -> dict[int, ray.remote_function.RemoteFunction]:
        """Dispatch the current function again on the specified ranks."""
        refs_by_rank: dict[int, ray.remote_function.RemoteFunction] = {}
        with self._worker_group._membership_lock:
            rank_worker_info_map = {
                worker_info.rank: worker_info
                for worker_info in self._worker_group._workers
            }
            for rank in ranks:
                worker_info = rank_worker_info_map.get(rank)
                if worker_info is None:
                    continue
                refs_by_rank[rank] = getattr(
                    worker_info.worker, self._func_name
                ).remote(*self._args, **self._kwargs)
                with self._state_lock:
                    self._dispatched_workers_by_rank[rank] = worker_info.worker
        return refs_by_rank

    def _has_restart_budget(self, rank: int) -> bool:
        """Return whether this call can spend another restart on the rank."""
        return (
            self._max_restarts == -1 or self._restart_counts[rank] < self._max_restarts
        )

    def _has_func_retry_budget(self, rank: int) -> bool:
        """Return whether this call can spend another replay on the rank."""
        return (
            self._max_func_retries == -1
            or self._func_retry_counts[rank] < self._max_func_retries
        )

    def _recovery_enabled(self) -> bool:
        """Return whether recovery is configured for this logical call."""
        return self._max_restarts != 0 and self._max_func_retries != 0

    def _can_attempt_recovery(self, rank: int) -> bool:
        """Return whether this logical call can still recover the given rank."""
        with self._state_lock:
            if rank not in self._target_ranks:
                return False
            if (
                rank in self._terminal_ranks
                or rank in self._resolved_ranks
                or rank in self._cancelled_ranks
            ):
                return False
            return self._has_restart_budget(rank) and self._has_func_retry_budget(rank)

    def _begin_recovery_attempt(
        self, ranks: list[int], *, charge_restart: bool = True
    ) -> None:
        """Consume one restart budget (when relaunching) for every rank this call needs recovered."""
        with self._state_lock:
            for rank in ranks:
                # Fan-out reaches every inflight call: skip ranks this call has
                # already resolved or queued a replay for, so a cycle for another
                # call can't replay completed work or re-spend this call's budget.
                if rank in self._resolved_ranks or rank in self._pending_replay_refs:
                    continue
                needs_recovery = (
                    rank in self._failed_ranks or rank in self._ranks_waiting_for_replay
                )
                if needs_recovery and self._can_attempt_recovery(rank):
                    self._ranks_waiting_for_replay.add(rank)
                    if charge_restart:
                        self._restart_counts[rank] += 1
                        emit_scheduler_trace(
                            "ar_budget_spent",
                            call_id=self._call_id,
                            group_name=self._worker_group._worker_group_name,
                            rank=rank,
                            restart_count=self._restart_counts[rank],
                            max_restarts=self._max_restarts,
                        )

    def _schedule_replay_on_recovered_ranks(self, ranks: list[int]) -> None:
        """Replay this call on recovered ranks that were part of the call."""
        with self._state_lock:
            replayable_ranks = [
                rank
                for rank in ranks
                if rank in self._target_ranks
                and rank in self._ranks_waiting_for_replay
                # Skip resolved ranks, and never overwrite an un-consumed replay
                # ref: ``_pending_replay_refs`` is a dict, so re-scheduling would
                # drop and orphan the queued ref. Leave the rank in the waiting
                # set for a later cycle once the current ref is consumed.
                and rank not in self._resolved_ranks
                and rank not in self._pending_replay_refs
            ]
            for rank in replayable_ranks:
                self._ranks_waiting_for_replay.remove(rank)
        if not replayable_ranks:
            return
        # Resubmit the same logical function only on the ranks that just came back.
        replay_refs = self._schedule_on_ranks(replayable_ranks)
        with self._replay_condition:
            for rank in replayable_ranks:
                if (
                    rank in self._cancelled_ranks
                    and rank not in self._resolved_ranks
                    and rank not in self._terminal_ranks
                ):
                    # Cancelled while popped from _ranks_waiting_for_replay for
                    # _schedule_on_ranks: transition to terminal so wait() never hangs.
                    self._failed_ranks.discard(rank)
                    self._terminal_ranks.add(rank)
                    emit_scheduler_trace(
                        "ar_rank_terminal",
                        call_id=self._call_id,
                        group_name=self._worker_group._worker_group_name,
                        rank=rank,
                    )
            accepted_refs: dict[int, ray.remote_function.RemoteFunction] = {}
            for rank, ref in replay_refs.items():
                if (
                    rank in self._terminal_ranks
                    or rank in self._cancelled_ranks
                    or rank in self._resolved_ranks
                ):
                    # Rank became terminal/cancelled/resolved while _state_lock
                    # was released; drop the replay.
                    continue
                accepted_refs[rank] = ref
                self._func_retry_counts[rank] += 1
                self._failed_ranks.discard(rank)
                emit_scheduler_trace(
                    "ar_replay_scheduled",
                    call_id=self._call_id,
                    group_name=self._worker_group._worker_group_name,
                    rank=rank,
                    func_retry_count=self._func_retry_counts[rank],
                    max_func_retries=self._max_func_retries,
                )
            unscheduled = [
                r
                for r in replayable_ranks
                if r not in replay_refs
                and r not in self._terminal_ranks
                and r not in self._cancelled_ranks
                and r not in self._resolved_ranks
            ]
            self._ranks_waiting_for_replay.update(unscheduled)
            if self._group_refs is not None:
                self._group_refs.update(accepted_refs)
            self._pending_replay_refs.update(accepted_refs)
            self._replay_condition.notify_all()

    def _still_needs_recovery(self, rank: int) -> bool:
        """Whether this call still needs the rank recovered.

        True when this call owes the rank a replay -- either it failed the rank
        or the rank was unavailable at dispatch (``_ranks_waiting_for_replay``)
        -- and has not reached a final state for it (resolved, replay queued, or
        terminal). Recovery continues while *any* inflight call still needs the
        rank, so a call that needs it later is not starved by another call's
        decision.
        """
        with self._state_lock:
            if self._wait_done:
                return False
            if (
                rank in self._resolved_ranks
                or rank in self._pending_replay_refs
                or rank in self._terminal_ranks
            ):
                return False
            return rank in self._failed_ranks or rank in self._ranks_waiting_for_replay

    def _interrupt_group_calls(self, members: list[int], failed_rank: int) -> None:
        """Retire old refs before killing peers, preserving collected results."""
        if not self._recovery_enabled() or self._group_refs is None:
            return
        with self._replay_condition:
            for rank in members:
                if rank in self._resolved_ranks or rank not in self._group_refs:
                    continue
                self._group_refs.pop(rank)
                self._pending_replay_refs.pop(rank, None)
                self._failed_ranks.add(rank)
                self._last_errors.setdefault(
                    rank, f"Group restarted after rank {failed_rank} failed"
                )
            self._mark_ranks_terminal_if_exhausted(members)

    def _describe_pending_call(self, rank: int) -> PendingCall | None:
        """Snapshot this call only if the rank still owes it a replay."""
        with self._state_lock:
            if not self._still_needs_recovery(rank):
                return None
            error = self._last_errors.get(rank)
            return PendingCall(self._func_name, None if error is None else str(error))

    def _mark_ranks_terminal_if_exhausted(self, ranks: list[int]) -> None:
        """Mark ranks as terminal once this call can no longer replay them."""
        with self._replay_condition:
            changed = False
            for rank in ranks:
                if rank not in self._target_ranks:
                    continue
                if rank in self._resolved_ranks or rank in self._pending_replay_refs:
                    continue
                if (
                    rank not in self._failed_ranks
                    and rank not in self._ranks_waiting_for_replay
                ):
                    # Replay ref was already popped and is actively executing on
                    # _wait_thread; do not mark terminal while it may succeed.
                    continue
                if self._can_attempt_recovery(rank):
                    # Still recoverable: leave it owed in ``_ranks_waiting_for_replay``
                    # so a later cycle reschedules it. Discarding here would strand
                    # the rank -- removed from recovery yet still awaited.
                    continue
                self._ranks_waiting_for_replay.discard(rank)
                if rank not in self._terminal_ranks:
                    self._terminal_ranks.add(rank)
                    emit_scheduler_trace(
                        "ar_rank_terminal",
                        call_id=self._call_id,
                        group_name=self._worker_group._worker_group_name,
                        rank=rank,
                    )
                    changed = True
            if changed:
                self._replay_condition.notify_all()

    def _mark_ranks_terminal_forced(self, ranks: list[int]) -> None:
        """Mark still-unresolved ranks terminal immediately (e.g. explicit scale_down or shutdown)."""
        with self._replay_condition:
            changed = False
            for rank in ranks:
                if rank not in self._target_ranks:
                    continue
                if rank in self._resolved_ranks:
                    continue
                # Remember cancellation even for ranks currently executing so a
                # subsequent scale_up cannot cause a late failure to replay onto
                # the replacement actor.
                self._cancelled_ranks.add(rank)
                if rank in self._pending_replay_refs:
                    continue
                if (
                    rank not in self._failed_ranks
                    and rank not in self._ranks_waiting_for_replay
                ):
                    continue
                self._ranks_waiting_for_replay.discard(rank)
                self._failed_ranks.discard(rank)
                if rank not in self._terminal_ranks:
                    self._terminal_ranks.add(rank)
                    emit_scheduler_trace(
                        "ar_rank_terminal",
                        call_id=self._call_id,
                        group_name=self._worker_group._worker_group_name,
                        rank=rank,
                    )
                    changed = True
            if changed:
                self._replay_condition.notify_all()

    def _finalize_results(self, ordered_results: dict[int, object]) -> None:
        with self._state_lock:
            self._local_results = [
                ordered_results.get(rank) for rank in self._target_ranks
            ]
            self._wait_done = True
            self._done_event.set()
            self._worker_group._unregister_inflight_result(self)
        emit_scheduler_trace(
            "ar_call_end",
            call_id=self._call_id,
            group_name=self._worker_group._worker_group_name,
            status="ok",
        )

    def _finalize_failure(self, failed_ranks: list[int]) -> None:
        reason = (
            "failed"
            if self._on_error is ErrorPolicy.RAISE
            else "failed after exhausting recovery budget"
        )
        with self._state_lock:
            self._failure_exception = WorkerGroupFuncExecutionError(
                func_name=self._func_name,
                cls_name=self._cls_name,
                failed_ranks=failed_ranks,
                restart_counts=self._restart_counts,
                func_retry_counts=self._func_retry_counts,
                last_errors=self._last_errors,
                reason=reason,
            )
            self._wait_done = True
            self._done_event.set()
            self._worker_group._unregister_inflight_result(self)
        emit_scheduler_trace(
            "ar_call_end",
            call_id=self._call_id,
            group_name=self._worker_group._worker_group_name,
            status="failed",
        )
        if self._failover:
            self._handle_unrecoverable_failure()

    def _handle_unrecoverable_failure(self) -> None:
        print(
            f"Exception occurred while running {self._cls_name}'s function {self._func_name}; terminating the driver process."
        )
        sys.stdout.flush()
        sys.stderr.flush()
        os.kill(self._pid, signal.SIGUSR1)

    def _wait_for_replay_decision(
        self, unresolved_ranks: list[int]
    ) -> tuple[dict[int, ray.remote_function.RemoteFunction], list[int]]:
        """Wait up to one retry interval for replay refs or terminal decisions."""
        with self._replay_condition:
            replay_refs = {
                rank: self._pending_replay_refs.pop(rank)
                for rank in list(unresolved_ranks)
                if rank in self._pending_replay_refs
            }
            terminal_ranks = [
                rank for rank in unresolved_ranks if rank in self._terminal_ranks
            ]
            if replay_refs or terminal_ranks:
                return replay_refs, terminal_ranks
            self._replay_condition.wait(timeout=self.AUTO_RECOVERY_RETRY_INTERVAL_S)
            replay_refs = {
                rank: self._pending_replay_refs.pop(rank)
                for rank in list(unresolved_ranks)
                if rank in self._pending_replay_refs
            }
            terminal_ranks = [
                rank for rank in unresolved_ranks if rank in self._terminal_ranks
            ]
            return replay_refs, terminal_ranks

    def _consume_replay_decision(
        self, unresolved_ranks: list[int]
    ) -> tuple[dict[int, ray.remote_function.RemoteFunction], list[int]]:
        """Return any replay refs or terminal ranks that are already available."""
        with self._replay_condition:
            replay_refs = {
                rank: self._pending_replay_refs.pop(rank)
                for rank in list(unresolved_ranks)
                if rank in self._pending_replay_refs
            }
            terminal_ranks = [
                rank for rank in unresolved_ranks if rank in self._terminal_ranks
            ]
            return replay_refs, terminal_ranks

    def _wait_for_results(self):
        """Wait for all remote results and trigger recovery the moment a rank fails.

        This runs in a separate thread to avoid blocking the main thread. Rather
        than collecting every ref first and only then kicking off recovery, the
        loop triggers recovery on each failure immediately so that relaunch and
        replay can overlap with the remaining pending refs of the same call.
        """
        try:
            pending_refs: dict[int, ray.remote_function.RemoteFunction] = dict(
                self._remote_results_by_rank
            )
            ref_to_rank: dict[object, int] = {
                ref: rank for rank, ref in pending_refs.items()
            }
            ordered_results: dict[int, object] = {}
            unresolved_ranks: set[int] = set()
            terminal_ranks: set[int] = set()
            pruned_ranks: set[int] = set()

            with self._state_lock:
                missing_initial = set(self._target_ranks) - set(pending_refs)
                need_trigger = set(self._ranks_waiting_for_replay)
            if missing_initial:
                for rank in missing_initial:
                    self._last_errors.setdefault(
                        rank, "rank unavailable during recovery"
                    )
                if self._recovery_enabled():
                    unresolved_ranks.update(missing_initial)
                    if need_trigger:
                        self._trigger_recovery(sorted(need_trigger))
                elif self._failover or self._on_error is ErrorPolicy.RAISE:
                    self._finalize_failure(sorted(missing_initial))
                    return

            while pending_refs or unresolved_ranks:
                if unresolved_ranks:
                    replay_refs, newly_terminal = self._consume_replay_decision(
                        sorted(unresolved_ranks)
                    )
                    for rank in newly_terminal:
                        unresolved_ranks.discard(rank)
                        terminal_ranks.add(rank)
                    if self._failover and terminal_ranks:
                        self._finalize_failure(sorted(terminal_ranks))
                        return
                    for rank, ref in replay_refs.items():
                        unresolved_ranks.discard(rank)
                        pending_refs[rank] = ref
                        ref_to_rank[ref] = rank

                if pending_refs:
                    # While recovery is in flight, poll with a timeout so the
                    # loop can pick up replay decisions as soon as they land.
                    timeout = (
                        self.AUTO_RECOVERY_RETRY_INTERVAL_S
                        if unresolved_ranks
                        else None
                    )
                    ready_refs, _ = ray.wait(
                        list(pending_refs.values()),
                        num_returns=1,
                        timeout=timeout,
                    )
                    if not ready_refs:
                        # A prior recovery attempt may have failed.
                        # Re-trigger recovery for ranks that aren't already being recovered or replayed.
                        if unresolved_ranks and self._recovery_enabled():
                            recovering = (
                                self._worker_group._snapshot_active_recovery_ranks()
                            )
                            with self._state_lock:
                                pending_replay = set(self._pending_replay_refs)
                            stalled = [
                                rank
                                for rank in unresolved_ranks
                                if rank not in recovering and rank not in pending_replay
                            ]
                            if stalled:
                                self._trigger_recovery(sorted(stalled))
                        continue
                    ready_ref = ready_refs[0]
                    rank = ref_to_rank.pop(ready_ref)
                    pending_refs.pop(rank, None)
                    try:
                        value = ray.get(ready_ref)
                        with self._state_lock:
                            if (
                                self._group_refs is not None
                                and self._group_refs.get(rank) is not ready_ref
                            ):
                                unresolved_ranks.add(rank)
                                continue
                            ordered_results[rank] = value
                            self._resolved_ranks.add(rank)
                            self._failed_ranks.discard(rank)
                            emit_scheduler_trace(
                                "ar_rank_resolved",
                                call_id=self._call_id,
                                group_name=self._worker_group._worker_group_name,
                                rank=rank,
                            )
                    except Exception as error:
                        print(
                            f"Exception occurred while running {self._cls_name}'s "
                            f"function {self._func_name} on rank {rank}: "
                            f"exception is {error}"
                        )
                        sys.stdout.flush()
                        sys.stderr.flush()
                        with self._state_lock:
                            if (
                                self._group_refs is not None
                                and self._group_refs.get(rank) is not ready_ref
                            ):
                                unresolved_ranks.add(rank)
                                continue
                            self._last_errors[rank] = error
                            failed_worker = self._dispatched_workers_by_rank.get(rank)
                            if not self._recovery_enabled():
                                self._failed_ranks.add(rank)
                                emit_scheduler_trace(
                                    "ar_replay_failed",
                                    call_id=self._call_id,
                                    group_name=self._worker_group._worker_group_name,
                                    rank=rank,
                                )
                        if self._recovery_enabled():

                            def _record_recovery_failure(
                                _rank: int = rank,
                            ) -> bool:
                                with self._replay_condition:
                                    if (
                                        _rank in self._pending_replay_refs
                                        or _rank in self._terminal_ranks
                                        or (
                                            self._group_refs is not None
                                            and self._group_refs.get(_rank)
                                            is not ready_ref
                                        )
                                    ):
                                        return False
                                    if (
                                        _rank in self._cancelled_ranks
                                        or self._worker_group._is_shut_down
                                    ):
                                        self._terminal_ranks.add(_rank)
                                        emit_scheduler_trace(
                                            "ar_rank_terminal",
                                            call_id=self._call_id,
                                            group_name=self._worker_group._worker_group_name,
                                            rank=_rank,
                                        )
                                        self._replay_condition.notify_all()
                                        return False
                                    self._failed_ranks.add(_rank)
                                    emit_scheduler_trace(
                                        "ar_replay_failed",
                                        call_id=self._call_id,
                                        group_name=self._worker_group._worker_group_name,
                                        rank=_rank,
                                    )
                                    return True

                            should_trigger = (
                                self._worker_group._evict_failed_worker_for_recovery(
                                    rank,
                                    failed_worker,
                                    _record_recovery_failure,
                                )
                            )
                            unresolved_ranks.add(rank)
                            if should_trigger:
                                self._trigger_recovery([rank])
                        elif self._failover or self._on_error is ErrorPolicy.RAISE:
                            if (
                                self._on_error is ErrorPolicy.RAISE
                                and self._worker_group._is_owner
                                and isinstance(error, ray.exceptions.RayActorError)
                            ):
                                self._worker_group._unregister_dead_rank_on_raise(
                                    rank, expected_worker=failed_worker
                                )
                            terminal_ranks.add(rank)
                            self._finalize_failure(sorted(terminal_ranks))
                            return
                        else:
                            with self._worker_group._lifecycle_lock:
                                with self._state_lock:
                                    already_cancelled = rank in self._cancelled_ranks
                                active_worker = (
                                    self._worker_group._rank_to_worker().get(rank)
                                )
                                if already_cancelled or (
                                    failed_worker is not None
                                    and active_worker is not None
                                    and active_worker != failed_worker
                                ):
                                    continue
                                with self._worker_group._recovery_state_lock:
                                    self._worker_group._cancelled_recovery_ranks.add(
                                        rank
                                    )
                                    self._worker_group._pending_recovery_ranks.discard(
                                        rank
                                    )
                                scale_down_kwargs: dict[str, Any] = {
                                    "on_removed": lambda _: (
                                        self._worker_group._cancel_inflight_calls(
                                            [rank], exclude=self
                                        )
                                    )
                                }
                                if failed_worker is not None:
                                    scale_down_kwargs["expected_workers"] = {
                                        rank: failed_worker
                                    }
                                removed = self._worker_group._scale_down_if_active(
                                    [rank],
                                    force=True,
                                    clear_auto_recovery=True,
                                    **scale_down_kwargs,
                                )
                                if removed:
                                    pruned_ranks.update(removed)
                                elif rank not in self._worker_group._active_ranks():
                                    self._worker_group._cancel_inflight_calls(
                                        [rank], exclude=self
                                    )
                                    self._worker_group._clear_dead_ranks_auto_recovery(
                                        [rank]
                                    )
                                    pruned_ranks.add(rank)
                elif unresolved_ranks:
                    # No pending refs to watch; wait for recovery to produce
                    # either replay refs or terminal decisions for this call.
                    replay_refs, newly_terminal = self._wait_for_replay_decision(
                        sorted(unresolved_ranks)
                    )
                    for rank in newly_terminal:
                        unresolved_ranks.discard(rank)
                        terminal_ranks.add(rank)
                    if self._failover and terminal_ranks:
                        self._finalize_failure(sorted(terminal_ranks))
                        return
                    for rank, ref in replay_refs.items():
                        unresolved_ranks.discard(rank)
                        pending_refs[rank] = ref
                        ref_to_rank[ref] = rank
                    if (
                        not replay_refs
                        and not newly_terminal
                        and self._recovery_enabled()
                    ):
                        recovering = (
                            self._worker_group._snapshot_active_recovery_ranks()
                        )
                        with self._state_lock:
                            pending_replay = set(self._pending_replay_refs)
                        stalled = [
                            rank
                            for rank in unresolved_ranks
                            if rank not in recovering and rank not in pending_replay
                        ]
                        if stalled:
                            self._trigger_recovery(sorted(stalled))

            if terminal_ranks:
                self._finalize_failure(sorted(terminal_ranks))
                return
            if pruned_ranks:
                # Refresh surviving ranks' world_size once all failed ranks from
                # this call have been pruned without touching unrelated dead
                # ranks owned by concurrent RAISE or auto-recovery calls.
                try:
                    with self._worker_group._lifecycle_lock:
                        self._worker_group._refresh_live_workers_state()
                except (ray.exceptions.RayError, RuntimeError, ValueError) as sync_err:
                    Worker.logger.warning(
                        f"Failed to refresh surviving workers after pruning ranks "
                        f"{sorted(pruned_ranks)} in group "
                        f"{self._worker_group._worker_group_name}: {sync_err}"
                    )
            self._finalize_results(ordered_results)
        except Exception as e:
            self._worker_group._unregister_inflight_result(self)
            # Record the crash so wait() raises instead of returning None.
            with self._state_lock:
                self._wait_error = e
                self._wait_done = True
                self._done_event.set()
            emit_scheduler_trace(
                "ar_call_end",
                call_id=self._call_id,
                group_name=self._worker_group._worker_group_name,
                status="error",
            )
            if self._failover:
                self._handle_unrecoverable_failure()

    def consume_duration(self, reduction_type: str = "max"):
        """Get the max execution time of a function across different ranks of a group.

        This implicitly waits for the function to finish.

        Args:
            reduction_type (str): The type of reduction to apply. Can be "max", "min", or "mean".
        """
        self.wait()
        execution_times = self._worker_group.pop_execution_time(self._func_name).wait()
        reduction_func = getattr(np, reduction_type)
        return reduction_func(execution_times)

    def consume_durations(
        self, reduction_type: str = "max", return_per_rank: bool = False
    ) -> dict[str, float] | tuple[dict[str, float], list[dict[str, float]]]:
        """Get execution time map across ranks.

        Args:
            reduction_type (str): The type of reduction to apply. Can be "max", "min", or "mean".
            return_per_rank (bool): If True, also return the raw per-rank timing dicts.

        Returns:
            dict[str, float] | tuple[dict[str, float], list[dict[str, float]]]:
                Reduced timing dict, and optionally per-rank timing dicts.
        """
        self.wait()
        metrics_list = self._worker_group.pop_execution_times().wait()
        reduction_func = getattr(np, reduction_type)
        merged: dict[str, list[float]] = {}
        for metrics in metrics_list:
            if not metrics:
                continue
            for key, value in metrics.items():
                merged.setdefault(key, []).append(value)
        reduced_metrics = {
            key: float(reduction_func(values)) for key, values in merged.items()
        }
        if return_per_rank:
            return reduced_metrics, metrics_list
        return reduced_metrics

    def wait(self):
        """Wait for all remote results to complete and return the results."""
        if not self._wait_done:
            self._wait_thread.join()
        if self._failure_exception is not None:
            raise self._failure_exception
        if self._wait_error is not None:
            raise self._wait_error
        return self._local_results

    async def async_wait(self):
        """Asynchronously wait for all remote results to complete and return the results."""
        while not self._wait_done:
            await asyncio.sleep(0.1)
        if self._failure_exception is not None:
            raise self._failure_exception
        if self._wait_error is not None:
            raise self._wait_error
        return self._local_results

    def done(self):
        """Query the completion state of the function."""
        return self._done_event.is_set()
