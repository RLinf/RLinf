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
from dataclasses import dataclass
from typing import Generic, Optional, TypeVar

import numpy as np
import ray
import ray.remote_function

from ..cluster import Cluster, ClusterEnvVar
from ..hardware import AcceleratorUtil
from ..placement import (
    NodePlacementStrategy,
    PackedPlacementStrategy,
    PlacementStrategy,
)
from .worker import Worker, WorkerAddress, WorkerClsType

ClsType = TypeVar("ClsType")


class WorkerGroup(Generic[WorkerClsType]):
    """The class that enables a worker to become a group of workers that can be executed collectively."""

    @dataclass
    class WorkerRank:
        """A class that represents the ray actor and its rank in the worker group."""

        worker: ray.ObjectRef
        rank: int

    def __init__(self, worker_cls: type[Worker], args, kwargs):
        """Initialize the WorkerGroup with a worker class. Used as a decorator to create a worker group.

        Args:
            worker_cls (Type[Worker]): The worker class to be used in the group.
            args: The positional arguments of the class.
            kwargs: The keyword arguments of the class.

        """
        self._worker_cls = worker_cls
        self._worker_cls_args = args
        self._worker_cls_kwargs = kwargs
        self._worker_group_name = f"worker_group_{worker_cls.__name__}"

        self._workers: list[WorkerGroup.WorkerRank] = []
        self._cluster = None

        self._group_size = None
        self._world_size = 0
        self._next_rank = 0
        self._master_addr = None
        # The strategy to place workers on different GPUs
        self._placement_strategy = None

        # Ranks to execute functions on in the worker group. If None, all workers will be executed.
        self._execution_ranks = None
        # When False, exceptions in the immediately subsequent RPC are captured on the
        # returned handle instead of sending SIGUSR1 to terminate the driver process.
        self._execution_fail_fast = True

        self._data_io_ranks = None

    @property
    def active_ranks(self) -> list[int]:
        """Return the sorted list of currently active ranks in this worker group."""
        return [worker_info.rank for worker_info in self._workers]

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

    @classmethod
    def from_group_name(
        cls, worker_cls: type[ClsType], group_name: str
    ) -> "WorkerGroup[ClsType] | ClsType":
        """Retrieve an existing worker group based on its worker class and group name."""
        from ..manager import WorkerManager

        assert issubclass(worker_cls, Worker), (
            "Worker class must be a subclass of Worker."
        )
        assert group_name is not None, "Group name must be provided."
        assert ray.is_initialized(), (
            "The Cluster has not been initialized. Cannot retrieve any worker groups."
        )

        worker_manager = WorkerManager.get_proxy()
        group_ranks = worker_manager.get_group_ranks(group_name)
        if not group_ranks:
            worker_address = WorkerAddress(root_group_name=group_name, ranks=0)
            worker_info = worker_manager.get_worker_info(worker_address)
            assert worker_info is not None, f"Worker group {group_name} not found."
            group_world_size = worker_info.group_world_size
            assert group_world_size > 0, (
                f"Group world size is not correctly setup for worker group {group_name}"
            )
            group_ranks = list(range(group_world_size))

        workers: list[WorkerGroup.WorkerRank] = []
        for rank in group_ranks:
            actor_name = WorkerAddress(
                root_group_name=group_name, ranks=rank
            ).get_name()

            count = 0
            while True:
                try:
                    actor: ray.ObjectRef = ray.get_actor(
                        name=actor_name, namespace=Cluster.NAMESPACE
                    )
                    workers.append(WorkerGroup.WorkerRank(actor, rank))
                    break
                except ValueError:
                    time.sleep(0.001)
                    count += 1
                    if count % Cluster.TIMEOUT_WARN_TIME == 0:
                        Worker.logger.warning(
                            f"Retrieving worker group {group_name}. Waiting for its rank {rank} to be up for {count // 1000} seconds..."
                        )

        worker_group = worker_cls.create_group()
        worker_group._worker_group_name = group_name
        worker_group._group_size = len(workers)
        worker_group._world_size = len(workers)
        worker_group._next_rank = (max(w.rank for w in workers) + 1) if workers else 0
        worker_group._workers = workers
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

        Returns:
            WorkerGroup: An instance of WorkerGroup with the specified configuration.

        """
        self._cluster = cluster

        self._placement_strategy = placement_strategy
        self._isolate_gpu = isolate_gpu
        self._catch_system_failure = catch_system_failure
        self._max_concurrency = max_concurrency
        self._disable_distributed_log = disable_distributed_log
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
        self._is_ready()

        return self

    def execute_on(
        self: "WorkerGroup[WorkerClsType]",
        *ranks: int,
        fail_fast: bool = True,
    ) -> "WorkerGroup[WorkerClsType] | WorkerClsType":
        """Set the ranks to execute functions on in the worker group. This function only affects the immediately subsequent call of any remote function of the WorkerGroup. After one call, the execute_on state is reset to execute on all workers.

        Args:
            ranks (int): ranks to execute functions on. If None, all workers will be executed.
            fail_fast (bool): When True (default), an exception in any invoked worker
                signals SIGUSR1 to terminate the driver. Set False for recoverable
                operations (such as dynamic worker scale-out warmup) so exceptions
                surface cleanly through ``handle.wait()`` without killing the job.

        """
        self._execution_ranks = list(ranks)
        self._execution_fail_fast = fail_fast
        return self

    def with_fail_fast(
        self: "WorkerGroup[WorkerClsType]", fail_fast: bool
    ) -> "WorkerGroup[WorkerClsType] | WorkerClsType":
        """Configure fail-fast behavior for the immediately subsequent call on all active ranks."""
        self._execution_fail_fast = fail_fast
        return self

    def _allocate_placements(
        self,
        placements,
        *,
        start_rank: int,
        world_size: int,
        master_addr: str,
    ) -> list["WorkerGroup.WorkerRank"]:
        """Allocate Ray actors for ``placements`` starting at ``start_rank``."""
        sorted_placements = sorted(placements, key=lambda p: p.rank)
        # Resolve per-rank interpreters before spawning actors so an invalid
        # interpreter config fails without leaking earlier ranks.
        interp_fn = getattr(self._worker_cls, "python_interpreter_for_rank", None)
        interpreters = [
            interp_fn(
                start_rank + offset,
                world_size,
                *self._worker_cls_args,
                **self._worker_cls_kwargs,
            )
            if interp_fn is not None
            else None
            for offset in range(len(sorted_placements))
        ]
        allocated: list[WorkerGroup.WorkerRank] = []
        try:
            for offset, (placement, interpreter) in enumerate(
                zip(sorted_placements, interpreters)
            ):
                assigned_rank = start_rank + offset
                worker_name = WorkerAddress.from_parent_name_rank(
                    self._worker_group_name, assigned_rank
                ).get_name()
                accelerator_type = self._cluster.get_node_info(
                    placement.cluster_node_rank
                ).accelerator_type
                accelerator_model = self._cluster.get_node_info(
                    placement.cluster_node_rank
                ).accelerator_model
                env_vars = {
                    "GROUP_NAME": self._worker_group_name,
                    "WORKER_NAME": worker_name,
                    "MASTER_ADDR": master_addr,
                    "WORLD_SIZE": str(world_size),
                    "RANK": str(assigned_rank),
                    "NODE_RANK": str(placement.placement_node_rank),
                    "CLUSTER_NODE_RANK": str(placement.cluster_node_rank),
                    "LOCAL_ACCELERATOR_RANK": str(placement.local_accelerator_rank),
                    "NODE_LOCAL_RANK": str(placement.local_rank),
                    "NODE_LOCAL_WORLD_SIZE": str(placement.local_world_size),
                    "RAY_ACTOR": str(1),
                    "CLUSTER_NAMESPACE": Cluster.NAMESPACE,
                    "CATCH_SYSTEM_FAILURE": "1"
                    if self._catch_system_failure
                    else "0",  # Inform the Worker process to catch signals
                    "VISIBLE_DEVICES": ",".join(placement.visible_accelerators),
                    "ACCELERATOR_TYPE": str(accelerator_type),
                    "ACCELERATOR_MODEL": accelerator_model,
                    "ISOLATE_ACCELERATOR": "1"
                    if placement.isolate_accelerator
                    else "0",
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

                allocate_kwargs = {
                    "cls": self._worker_cls,
                    "worker_name": worker_name,
                    "worker_rank": assigned_rank,
                    "node_rank": placement.cluster_node_rank,
                    "max_concurrency": self._max_concurrency,
                    "env_vars": env_vars,
                    "node_group_label": placement.node_group_label,
                    "disable_distributed_log": self._disable_distributed_log,
                    "cls_args": self._worker_cls_args,
                    "cls_kwargs": self._worker_cls_kwargs,
                }
                if interpreter is not None:
                    allocate_kwargs["python_interpreter_path"] = interpreter
                worker = self._cluster.allocate(**allocate_kwargs)

                allocated.append(
                    WorkerGroup.WorkerRank(rank=assigned_rank, worker=worker)
                )

                node_group = self._cluster.get_node_group(placement.node_group_label)
                node = self._cluster.get_node_info(placement.cluster_node_rank)
                cfg_env_vars = node_group.get_node_env_vars(placement.cluster_node_rank)
                node_python = (
                    node_group.get_node_python_interpreter_path(
                        placement.cluster_node_rank
                    )
                    or node.python_interpreter_path
                )
                Worker.logger.debug(
                    f"Worker rank {assigned_rank} in group {self.worker_group_name} launched with cfg env vars: {cfg_env_vars}, env vars: {env_vars}, python interpreter {interpreter or node_python}."
                )
        except BaseException:
            for item in allocated:
                try:
                    ray.kill(item.worker, no_restart=True)
                except Exception:
                    pass
            raise
        return allocated

    def _sync_worker_manager_world_size(self) -> None:
        if not ray.is_initialized():
            return
        try:
            from ..manager import WorkerManager

            worker_manager = WorkerManager.get_proxy(no_wait=True)
            worker_manager.update_group_world_size(
                self._worker_group_name, self._world_size
            )
        except Exception:
            pass

    def _unregister_ranks_from_worker_manager(self, ranks: list[int]) -> None:
        if not ray.is_initialized():
            return
        try:
            from ..manager import WorkerManager

            worker_manager = WorkerManager.get_proxy(no_wait=True)
            for rank in ranks:
                worker_manager.unregister_worker(
                    WorkerAddress(root_group_name=self._worker_group_name, ranks=rank)
                )
        except Exception:
            pass

    def add_workers(
        self,
        placement_strategy: PlacementStrategy,
        *,
        wait_ready: bool = True,
    ) -> list[int]:
        """Dynamically spawn and attach additional workers to this running group.

        Existing workers stay alive and keep their ranks unchanged. Newly added
        workers receive monotonically increasing ranks starting from
        ``self._next_rank``. If actor allocation or readiness fails, only the
        newly spawned actors are rolled back and the existing group remains
        untouched.

        Args:
            placement_strategy: Placement describing where to place the new workers.
            wait_ready: Wait for ``__ray_ready__`` on the newly added workers
                before returning.

        Returns:
            list[int]: The ranks assigned to the newly added workers.
        """
        assert self._cluster is not None, (
            f"WorkerGroup {self._worker_group_name} must be launched before calling add_workers()."
        )
        placements = placement_strategy.get_placement(self._cluster, self._isolate_gpu)
        assert placements, "placement_strategy produced no placements to add."

        start_rank = self._next_rank
        new_world_size = len(self._workers) + len(placements)
        master_addr = self._master_addr
        if master_addr is None:
            master_addr = self._cluster.get_node_ip(placements[0].cluster_node_rank)
            self._master_addr = master_addr

        allocated = self._allocate_placements(
            placements,
            start_rank=start_rank,
            world_size=new_world_size,
            master_addr=master_addr,
        )
        new_ranks = [item.rank for item in allocated]
        prev_world_size = self._world_size
        prev_group_size = self._group_size

        self._workers.extend(allocated)
        self._workers.sort(key=lambda w: w.rank)
        self._world_size = len(self._workers)
        self._group_size = self._world_size
        self._next_rank = start_rank + len(allocated)

        try:
            if wait_ready:
                self.execute_on(*new_ranks, fail_fast=False)._is_ready().wait()
        except BaseException:
            # Roll back only the newly created actors; leave running workers intact.
            new_rank_set = set(new_ranks)
            self._workers = [w for w in self._workers if w.rank not in new_rank_set]
            self._world_size = prev_world_size
            self._group_size = prev_group_size
            for item in allocated:
                try:
                    ray.kill(item.worker, no_restart=True)
                except Exception:
                    pass
            self._unregister_ranks_from_worker_manager(new_ranks)
            self._sync_worker_manager_world_size()
            raise

        self._sync_worker_manager_world_size()
        return new_ranks

    def remove_workers(
        self,
        ranks: list[int],
        *,
        call_close: bool = True,
    ) -> list[int]:
        """Dynamically detach and terminate a subset of workers from this group.

        Removed rank IDs are never reused so existing collective-group names in
        :class:`CollectiveManager` cannot collide with future scale-out calls.

        Args:
            ranks: Active worker ranks to remove.
            call_close: Invoke ``_close()`` on each removed worker before killing
                its Ray actor, if the method exists.

        Returns:
            list[int]: The ranks that were removed.
        """
        ordered_unique: list[int] = list(dict.fromkeys(int(r) for r in ranks))
        if not ordered_unique:
            return []
        worker_map = {w.rank: w for w in self._workers}
        missing = [r for r in ordered_unique if r not in worker_map]
        if missing:
            raise ValueError(
                f"Cannot remove unknown rank(s) {missing} from WorkerGroup "
                f"{self._worker_group_name} (active ranks: {sorted(worker_map)})."
            )

        removed_set = set(ordered_unique)
        removed_workers = [worker_map[r] for r in ordered_unique]
        self._workers = [w for w in self._workers if w.rank not in removed_set]
        self._world_size = len(self._workers)
        self._group_size = self._world_size

        for worker_info in removed_workers:
            if call_close and hasattr(worker_info.worker, "_close"):
                try:
                    ray.get(worker_info.worker._close.remote())
                except Exception:
                    pass
            try:
                ray.kill(worker_info.worker, no_restart=True)
            except Exception:
                pass

        self._unregister_ranks_from_worker_manager(ordered_unique)
        self._sync_worker_manager_world_size()
        return ordered_unique

    def _close(self):
        """Close the worker group and release resources. This method is called when the worker group is no longer needed."""
        removed_ranks = [worker_info.rank for worker_info in self._workers]
        for worker_info in self._workers:
            # Call cleanup methods if they exist
            if hasattr(worker_info.worker, "_close"):
                ray.get(worker_info.worker._close.remote())
            ray.kill(worker_info.worker)
        self._workers.clear()
        self._world_size = 0
        self._group_size = 0
        self._unregister_ranks_from_worker_manager(removed_ranks)
        self._cluster = None
        self._placement_strategy = None
        self._execution_ranks = None
        self._execution_fail_fast = True

    def _create_workers(self):
        """Create workers in the group, each worker is placed on a different GPU."""
        placements = self._placement_strategy.get_placement(
            self._cluster, self._isolate_gpu
        )
        master_addr = next(
            self._cluster.get_node_ip(p.cluster_node_rank)
            for p in placements
            if p.rank == 0
        )
        self._master_addr = master_addr
        self._world_size = len(placements)
        self._group_size = self._world_size
        self._next_rank = self._world_size
        self._workers.extend(
            self._allocate_placements(
                placements,
                start_rank=0,
                world_size=self._world_size,
                master_addr=master_addr,
            )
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
            if func_name in worker_group_cls_func_list:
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
        setattr(self, "_is_ready", WorkerGroupFunc(self, "__ray_ready__"))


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

    def __call__(self, *args, **kwargs):
        """Execute the function on the specified ranks in the worker group.

        This method collects the results from all workers in the group and returns a WorkerGroupFuncResult.
        """
        results = []
        worker_map = {w.rank: w for w in self._worker_group._workers}
        fail_fast = self._worker_group._execution_fail_fast

        if self._worker_group._execution_ranks is None:
            # If no specific ranks are set, execute on all active workers in the group
            execution_ranks = [w.rank for w in self._worker_group._workers]
            assert len(execution_ranks) == self._worker_group._world_size, (
                f"Execution ranks {execution_ranks} do not match the world size {self._worker_group._world_size}."
            )
        else:
            execution_ranks = list(self._worker_group._execution_ranks)

        # Reset one-shot execution modifiers before dispatching so a validation
        # error never leaks stale modifiers into the next call.
        self._worker_group._execution_ranks = None
        self._worker_group._execution_fail_fast = True

        assert all(rank in worker_map for rank in execution_ranks), (
            f"Invalid rank(s) specified: {execution_ranks} (active ranks: {sorted(worker_map)})."
        )

        # Execute the function on the specified ranks
        for rank in execution_ranks:
            worker_p = worker_map[rank]
            assert worker_p.rank == rank, (
                f"Worker rank mismatch: expected {rank}, got {worker_p.rank}."
            )
            results.append(
                getattr(worker_p.worker, self._func_name).remote(*args, **kwargs)
            )

        result = WorkerGroupFuncResult(
            self._worker_group,
            results,
            self._func_name,
            self._worker_group._worker_cls.__name__,
            fail_fast=fail_fast,
        )

        return result


class WorkerGroupFuncResult:
    """A result object that contains the results of a function executed on a WorkerGroup."""

    def __init__(
        self,
        worker_group: WorkerGroup,
        results: list[ray.remote_function.RemoteFunction],
        func_name: str,
        cls_name: str,
        *,
        fail_fast: bool = True,
    ):
        """Initialize the WorkerGroupFuncResult with the results of the Ray function execution.

        Upon creation, it starts a thread to wait for the results to complete.

        Args:
            worker_group (WorkerGroup): The worker group that the function was executed on.
            results (List[ray.remote_function.RemoteFunction]): The results of the Ray function execution.
            func_name (str): The name of the function that was executed.
            cls_name (str): The name of the class that the function belongs to.
            fail_fast (bool): When True, an unhandled remote error signals SIGUSR1
                to terminate the driver. When False, the error is surfaced cleanly
                via ``wait()`` / ``async_wait()``.

        """
        self._worker_group: Worker = worker_group
        self._remote_results = results
        self._local_results = None
        self._wait_error: Optional[BaseException] = None
        self._func_name = func_name
        self._pid = os.getpid()
        self._cls_name = cls_name
        self._fail_fast = fail_fast
        self._wait_done = False

        # Every definition should be put before the thread starts
        self._wait_thread = threading.Thread(target=self._wait_for_results, daemon=True)
        self._wait_thread.start()

    def _wait_for_results(self):
        """Wait for all remote results to complete. This is run in a separate thread to avoid blocking the main thread."""
        try:
            self._local_results = ray.get(self._remote_results)
        except Exception as e:
            print(
                f"Exception occurred while running {self._cls_name}'s function {self._func_name}: exception is {e}"
            )
            sys.stdout.flush()
            sys.stderr.flush()
            # Keep the failure for wait() to raise. A caller that asked for the
            # result should learn it did not arrive, rather than depending on
            # the signal below reaching the main thread first.
            self._wait_error = e
            self._wait_done = True
            if self._fail_fast:
                # Send suicide signal if one thread failed, the handler is registered in cluster
                os.kill(self._pid, signal.SIGUSR1)
                exit(-1)
            return
        self._wait_done = True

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
        if self._wait_error is not None:
            raise self._wait_error
        return self._local_results

    async def async_wait(self):
        """Asynchronously wait for all remote results to complete and return the results."""
        while not self._wait_done:
            await asyncio.sleep(0.1)
        if self._wait_error is not None:
            raise self._wait_error
        return self._local_results

    def done(self):
        """Query the completion state of the function."""
        return self._wait_done
