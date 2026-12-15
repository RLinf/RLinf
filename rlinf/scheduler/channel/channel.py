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
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any, Callable, Optional

import ray
import ray.actor

from ..cluster import (
    Cluster,
    resolve_colocation_node_rank,
    resolve_group_names,
    resolve_worker_names,
)
from ..collective import (
    AsyncChannelCommWork,
    AsyncChannelWork,
    AsyncWork,
    PeerCommunicationError,
)
from ..placement import NodePlacementStrategy
from ..trace import emit_scheduler_trace
from ..worker import Worker, WorkerAddress, WorkerGroup
from .hooks import ChannelContext

if TYPE_CHECKING:
    from .channel_worker import ChannelWorker, LocalChannel

DEFAULT_KEY = "default_queue"


class _QueueEmptySentinel:
    """Wire sentinel returned by ``ChannelWorker.get(nowait=True)`` when empty."""


class Channel:
    """A FIFO queue-like channel for inter-worker communication.

    **Creation**: Channel can be created both inside and outside of worker contexts.
    The recommended practice is to create channels outside of worker contexts using `Channel.create()`, and then pass them into workers as needed.
    You can also create channels inside worker contexts or connect to existing channels, using `self.create_channel()` or `self.connect_channel()`.

    **Interface**: Similar as the `asyncio.Queue`, the `Channel` provides interfaces like `put`, `get`, `put_no_wait`, and `get_no_wait`,
    as well as query interfaces like `qsize`, `empty`, and `full`.
    The semantics of these interfaces are identical to those of `asyncio.Queue`.

    **Features**:

    1. **Async operation**: Channel supports both synchronous and asynchronous `put` and `get` operations, similar to Worker's `send` and `recv` APIs. Both operations accept arbitrary data item as long as it's serializable. The default behavior is synchronous, and async operations can be enabled by setting the `async_op` flag. This async can be used not only in asyncio context with `await channel.get(async_op=True).async_wait()`, but also in non-asyncio contexts by generating a communication handle that can be waited later, like async torch.distributed.send().

    2. **Key-based routing**: Channel allows specifying a `key` for each data item, which can be used to identify and route messages. For example, if you wish a specific data to be get and processed by a specific worker, you can assign a unique key to that data item when putting it into the channel. The target worker can then use this key to retrieve the specific data item.This is useful in multi-turn scenarios in agent and embodied RL, where a data is processed by a fixed set of workers.

    3. **Weight and batch processing**: Channel also supports assigning weights to individual data items, allowing for more fine-grained control over how messages are processed. A `get_batch` method can be used to retrieve a batch of messages which respects the assigned weights.

    4. **Debugging**: Channel allows you to print a Channel's internal data by directly print the Channel object.

    Example::

        >>> import sys
        >>> import os
        >>> import asyncio
        >>> import torch
        >>> from rlinf.scheduler import (
        ...     Worker,
        ...     Cluster,
        ...     PackedPlacementStrategy,
        ... )
        >>>
        >>> class Producer(Worker):
        ...     def __init__(self):
        ...         super().__init__()
        ...
        ...     def produce(self, channel: Channel):
        ...         # Synchronous put of common object
        ...         channel.put("Hello from Producer")
        ...
        ...         # Synchronous put of tensor
        ...         tensor = torch.ones(1, device=torch.cuda.current_device())
        ...         channel.put(tensor)
        ...
        ...         # Asynchronous put of common object
        ...         async_work = channel.put(
        ...             "Hello from Producer asynchronously", async_op=True
        ...         )
        ...         async_work.wait()
        ...
        ...         # Asynchronous put using asyncio
        ...         async_work = channel.put(tensor, async_op=True)
        ...
        ...         async def wait_async():
        ...             await async_work.async_wait()
        ...
        ...         asyncio.run(wait_async())
        ...
        ...         # Put object with weight
        ...         channel.put("Hello with weight", weight=1)
        ...         channel.put(tensor, weight=2)
        >>>
        >>> class Consumer(Worker):
        ...     def __init__(self):
        ...         super().__init__()
        ...
        ...     def consume(self, channel: Channel):
        ...         tensor = channel.get()
        ...
        ...         async_work = channel.get(async_op=True)
        ...         async_result = async_work.wait()
        ...
        ...         async_work = channel.get(async_op=True)
        ...
        ...         async def wait_async():
        ...             result = await async_work.async_wait()
        ...
        ...         asyncio.run(wait_async())
        ...
        ...         # Get batch of objects based on weight
        ...         batch = channel.get_batch(target_weight=3)
        >>>
        >>> cluster = Cluster(num_nodes=1)
        >>> channel = Channel.create(name="channel")
        >>> placement = PackedPlacementStrategy(
        ...     start_hardware_rank=0, end_hardware_rank=0
        ... )
        >>> producer = Producer.create_group().launch(
        ...     cluster, name="test", placement_strategy=placement
        ... )
        >>> consumer = Consumer.create_group().launch(
        ...     cluster, name="test2", placement_strategy=placement
        ... )
        >>> r1 = producer.produce(channel)
        >>> r2 = consumer.consume(channel)
        >>> res = r1.wait()
        >>> res = r2.wait()

    """

    local_channel_map: dict[int, "LocalChannel"] = {}

    @classmethod
    def create(
        cls,
        name: str,
        maxsize: int = 0,
        distributed: bool = False,
        node_rank: Optional[int] = None,
        local: bool = False,
        disable_distributed_log: bool = True,
        collector: Any = None,
        dispatcher: Any = None,
        cfg: Any = None,
        producers: Any = None,
        consumers: Any = None,
        hook_options: Optional[dict[str, Any]] = None,
        auto_recovery: bool = False,
    ) -> "Channel":
        """Create a new channel with the specified name, node ID, and accelerator ID.

        Args:
            name (str): The name of the channel.
            maxsize (int): The maximum size of the channel queue. Defaults to 0 (unbounded).
            distributed (bool): Whether the channel should be distributed. A distributed channel creates distributed workers on each node, and routes communications to the channel worker on the same node as the current worker, benefiting from the locality of the data. The routing is based on the key of the put/get APIs. So if you expect the key to be randomly distributed, you should set this to False to avoid unnecessary routing overhead.
            node_rank (int): The node to place the channel on. Only valid when distributed is False. Defaults to None, which places the channel on the node of its first producer, falling back to its first consumer and then to the creating worker, so channel traffic stays node-local instead of crossing the network to node 0.
            local (bool): Create the channel for intra-process communication. A local channel cannot be connected by other workers, and its data cannot be shared among different processes.
            disable_distributed_log (bool): Whether to disable distributed log for the channel.
            collector (Any): Transforms items on the way into the channel. A registered name,
                a ``"module:ClassName"`` import path, a :class:`~rlinf.scheduler.channel.Collector`
                subclass, or an instance. Defaults to passing items through unchanged.
            dispatcher (Any): Chooses which consumer receives each item, in the same forms.
                Defaults to one shared queue per key, which every consumer competes for.
            cfg (Any): Run configuration handed to the hooks' ``setup``.
            producers (WorkerGroupSpec): Worker groups expected to put into this channel.
                Accepts worker groups, group names, or an iterable mixing the two.
            consumers (WorkerGroupSpec): Worker groups expected to get from it, in the same
                forms. Each group is expanded into one consumer per rank, with the group's
                size read from the worker manager, so a dealing dispatcher can split work
                evenly across them.
            hook_options (dict): Free-form options handed to the hooks' ``setup``.
            auto_recovery (bool): Whether the owner process monitors and recreates
                crashed channel workers automatically. Defaults to False so channel
                actor failures propagate immediately for fast failover.

        Returns:
            Channel: A new instance of the Channel class.

        """
        from .channel_worker import ChannelWorker, LocalChannel

        cluster = Cluster()
        channel = cls()
        if local:
            # Local channel does not need to be launched, just create a local channel object
            local_channel = LocalChannel(maxsize=maxsize)
            channel._initialize(
                name,
                None,
                None,
                Worker.current_worker,
                local_channel=local_channel,
                maxsize=maxsize,
                is_owner=False,
                auto_recovery=False,
            )
            return channel

        # Launch one replica per alive node
        node_rank_to_channel_rank: dict[int, int] = {}
        if distributed:
            placement = NodePlacementStrategy(node_ranks=cluster.alive_node_ranks)
            resolved_placements = placement.get_placement(
                cluster, isolate_accelerator=True, worker_group_name=name
            )
            node_rank_to_channel_rank = {
                p.cluster_node_rank: p.rank for p in resolved_placements
            }
        else:
            if node_rank is None:
                # Producer first: the collector runs here, so items are reduced
                # before the longer hop to the consumer.
                node_rank = resolve_colocation_node_rank(producers, consumers)
            if node_rank is None and Worker.current_worker is not None:
                node_rank = Worker.current_worker._cluster_node_rank
            if node_rank is None:
                node_rank = 0
            placement = NodePlacementStrategy(node_ranks=[node_rank])
            node_rank_to_channel_rank = {node_rank: 0}
        context = ChannelContext(
            name=name,
            cfg=cfg,
            producers=tuple(resolve_group_names(producers)),
            consumers=tuple(resolve_worker_names(consumers)),
            options=dict(hook_options or {}),
        )
        try:
            channel_worker_group = ChannelWorker.create_group(
                maxsize=maxsize,
                collector=collector,
                dispatcher=dispatcher,
                context=context,
                auto_recovery=auto_recovery,
                node_rank_to_channel_rank=node_rank_to_channel_rank,
            ).launch(
                cluster=cluster,
                name=name,
                placement_strategy=placement,
                # Set max_concurrency to a high value to avoid large number of gets blocking puts
                max_concurrency=2**31 - 1,
                disable_distributed_log=disable_distributed_log,
            )
        except ValueError:
            Worker.logger.warning(f"Channel {name} already exists, connecting to it.")
            return cls.connect(name, Worker.current_worker)

        # Distributed channel actors
        channel_actors: dict[int, ray.actor.ActorHandle] = {
            worker.rank: worker.worker
            for worker in channel_worker_group.worker_info_list
        }

        channel._initialize(
            channel_name=name,
            channel_worker_group=channel_worker_group,
            channel_worker_actor=channel_actors[0],
            current_worker=Worker.current_worker,
            maxsize=maxsize,
            channel_actors=channel_actors,
            is_owner=True,
            auto_recovery=auto_recovery,
        )
        return channel

    @classmethod
    def connect(cls, name: str, current_worker: Worker) -> "Channel":
        """Connect to an existing channel.

        Args:
            name (str): The name of the channel to connect to.
            current_worker (Worker): The current worker that is connecting to the channel.

        Returns:
            Channel: An instance of the Channel class connected to the specified channel.

        """
        from ..manager import WorkerManager
        from .channel_worker import ChannelWorker

        channel_worker_group = WorkerGroup.from_group_name(
            ChannelWorker, name, WorkerManager.manager
        )
        channel_actors: dict[int, ray.actor.ActorHandle] = {
            worker.rank: worker.worker
            for worker in channel_worker_group.worker_info_list
        }
        maxsize = channel_worker_group.execute_on(0).maxsize().wait()[0]
        auto_recovery = channel_worker_group.execute_on(0).auto_recovery().wait()[0]

        channel = cls()
        channel._initialize(
            channel_name=name,
            channel_worker_group=channel_worker_group,
            channel_worker_actor=channel_actors[0],
            current_worker=current_worker,
            channel_actors=channel_actors,
            maxsize=maxsize,
            is_owner=False,
            auto_recovery=auto_recovery,
        )
        return channel

    def _initialize(
        self,
        channel_name: str,
        channel_worker_group: Optional[WorkerGroup["ChannelWorker"] | "ChannelWorker"],
        channel_worker_actor: Optional[ray.actor.ActorHandle],
        current_worker: Worker,
        local_channel: Optional["LocalChannel"] = None,
        maxsize: int = 0,
        channel_actors: Optional[dict[int, ray.actor.ActorHandle]] = None,
        is_owner: bool = False,
        auto_recovery: bool = False,
    ):
        self._channel_name = channel_name
        self._channel_worker_group = channel_worker_group
        self._main_channel_worker_actor = channel_worker_actor
        self._current_worker = current_worker
        self._local_channel = local_channel
        self._maxsize = maxsize
        self._distributed = (
            len(channel_actors) > 1 if channel_actors is not None else False
        )
        self._channel_actors_by_rank = (
            channel_actors if channel_actors is not None else {}
        )
        if (
            self._main_channel_worker_actor is not None
            and 0 not in self._channel_actors_by_rank
        ):
            self._channel_actors_by_rank[0] = self._main_channel_worker_actor
        self._key_to_channel_rank_cache: dict[Any, int] = {}
        if self._local_channel is not None:
            self._local_channel_id = id(self._local_channel)
            Channel.local_channel_map[self._local_channel_id] = self._local_channel
        else:
            self._local_channel_id = None
        self._is_owner = is_owner
        self._auto_recovery = auto_recovery
        self._closed = False
        self._expected_channel_ranks: set[int] = set(self._channel_actors_by_rank)
        self._recovery_thread: threading.Thread | None = None
        self._recovery_stop_event: threading.Event | None = None
        self._recovery_condition = threading.Condition()
        self._actors_lock = threading.RLock()
        self._recovering_channel_ranks: set[int] = set()
        if is_owner and auto_recovery and self._local_channel is None:
            self._start_recovery_thread()

    def close(self) -> None:
        """Stop owner recovery monitoring and release channel worker resources."""
        if self._local_channel is not None:
            if self._local_channel_id is not None:
                Channel.local_channel_map.pop(self._local_channel_id, None)
            return

        with self._recovery_condition:
            self._closed = True
            if self._recovery_stop_event is not None:
                self._recovery_stop_event.set()
            self._recovery_condition.notify_all()
        recovery_thread = self._recovery_thread
        if (
            recovery_thread is not None
            and recovery_thread.is_alive()
            and threading.current_thread() is not recovery_thread
        ):
            recovery_thread.join(timeout=10.0)
        self._recovery_thread = None
        with self._recovery_condition:
            deadline = time.monotonic() + 5.0
            while self._recovering_channel_ranks and time.monotonic() < deadline:
                self._recovery_condition.wait(timeout=0.1)
            still_recovering = sorted(self._recovering_channel_ranks)

        if self._is_owner and self._channel_worker_group is not None:
            self._channel_worker_group.shutdown()
            with self._actors_lock:
                self._channel_actors_by_rank.clear()
                self._main_channel_worker_actor = None
        if self._is_owner:
            emit_scheduler_trace(
                "ch_close",
                channel_name=self._channel_name,
                recovering_ranks=still_recovering,
            )

    @property
    def is_local(self):
        """Check if the channel is a local channel."""
        return self._local_channel is not None

    @property
    def name(self) -> str:
        """Return the channel's registered name."""
        return self._channel_name

    def _get_src_node_rank(self) -> int:
        """Return the caller's cluster node rank if available."""
        if self._current_worker is not None:
            return self._current_worker._cluster_node_rank
        return 0  # Default to rank 0 if not in a worker context

    def _get_channel_rank_by_key(self, key: Any) -> int:
        """Get the rank of the channel actor that should handle the given key."""
        if self._local_channel is not None:
            return -1
        if not self._distributed:
            return 0
        if key not in self._key_to_channel_rank_cache:
            src_node_rank = self._get_src_node_rank()
            target_rank = self._call_channel_actor(
                0,
                "ensure_key_replica",
                key=key,
                src_node_rank=src_node_rank,
            )
            self._key_to_channel_rank_cache[key] = target_rank
        return self._key_to_channel_rank_cache[key]

    def _get_channel_actor(self, rank: int) -> ray.actor.ActorHandle:
        """Get the actor handle for a channel rank, falling back to the main actor."""
        with self._actors_lock:
            return self._channel_actors_by_rank.get(
                rank, self._main_channel_worker_actor
            )

    @staticmethod
    def _is_recoverable_actor_error(error: Exception) -> bool:
        """Return whether a channel actor call should refresh and retry."""
        message = str(error)
        return (
            isinstance(error, ray.exceptions.ActorDiedError)
            or "ActorDiedError" in message
            or "Can't find actor" in message
            or "Failed to look up actor" in message
            or "The actor is dead" in message
        )

    def _refresh_channel_actors(self) -> None:
        """Refresh cached Ray actor handles from the channel worker group."""
        if self._local_channel is not None or self._channel_worker_group is None:
            return
        try:
            from ..manager import WorkerAddress, WorkerManager

            worker_manager = WorkerManager.get_proxy()
            live_actors: dict[int, ray.actor.ActorHandle] = {}
            for rank in worker_manager.get_group_ranks(self._channel_name):
                worker_info = worker_manager.get_worker_info(
                    WorkerAddress(self._channel_name, rank)
                )
                if worker_info is None or not worker_info.alive:
                    continue
                try:
                    live_actors[rank] = ray.get_actor(
                        worker_info.actor_name, namespace=Cluster.NAMESPACE
                    )
                except (ValueError, ray.exceptions.RayError):
                    continue
            if live_actors:
                with self._actors_lock:
                    self._channel_actors_by_rank = live_actors
                    self._main_channel_worker_actor = self._channel_actors_by_rank.get(
                        0,
                        next(iter(self._channel_actors_by_rank.values())),
                    )
                return
        except (ray.exceptions.RayError, ValueError, RuntimeError):
            # Manager may lag during recovery; fall back to WorkerGroup snapshot.
            pass
        with self._actors_lock:
            self._channel_actors_by_rank = {
                worker.rank: worker.worker
                for worker in self._channel_worker_group.worker_info_list
            }
            self._main_channel_worker_actor = self._channel_actors_by_rank.get(
                0,
                next(iter(self._channel_actors_by_rank.values()), None),
            )

    def _is_channel_rank_alive(self, rank: int) -> bool:
        """Return whether the current channel worker incarnation is alive."""
        if not ray.is_initialized():
            return True
        try:
            from ..manager import WorkerAddress, WorkerManager

            worker_info = WorkerManager.get_proxy().get_worker_info(
                WorkerAddress(self._channel_name, rank)
            )
            return (
                worker_info is not None
                and worker_info.alive
                and Worker.check_worker_alive(worker_info.actor_name)
            )
        except (ray.exceptions.RayError, ValueError, RuntimeError, OSError):
            return False

    def _start_recovery_thread(self) -> None:
        """Start the owner-side monitor that recreates dead channel workers."""
        if self._recovery_thread is not None and self._recovery_thread.is_alive():
            return
        self._recovery_stop_event = threading.Event()
        self._recovery_thread = threading.Thread(
            target=self._channel_recovery_loop,
            name=f"{self._channel_name}-channel-recovery",
            daemon=True,
        )
        self._recovery_thread.start()

    def _channel_recovery_loop(self) -> None:
        """Monitor channel workers and recreate dead ranks from one owner."""
        assert self._recovery_stop_event is not None
        while not self._recovery_stop_event.is_set():
            if not ray.is_initialized():
                return
            with self._actors_lock:
                ranks = sorted(
                    self._expected_channel_ranks or self._channel_actors_by_rank.keys()
                )
            for rank in ranks:
                if self._recovery_stop_event.is_set():
                    break
                if self._is_channel_rank_alive(rank):
                    continue
                Worker.logger.warning(
                    f"Channel {self._channel_name} rank {rank} is dead; "
                    "owner recovery thread is recreating it."
                )
                self._recover_channel_rank(rank)
            self._recovery_stop_event.wait(timeout=1.0)

    def _recover_channel_rank(self, rank: int) -> None:
        """Recreate one channel worker rank. Called only by the owner thread."""
        if self._channel_worker_group is None:
            raise RuntimeError(f"Channel {self._channel_name} has no worker group.")
        with self._recovery_condition:
            if (
                self._closed
                or (
                    self._recovery_stop_event is not None
                    and self._recovery_stop_event.is_set()
                )
                or rank in self._recovering_channel_ranks
            ):
                return
            self._recovering_channel_ranks.add(rank)
            emit_scheduler_trace(
                "ch_recovery_start",
                channel_name=self._channel_name,
                rank=rank,
            )
            self._recovery_condition.notify_all()
        recovered = False
        try:
            self._channel_worker_group._scale_down_if_active(
                [rank], force=True, clear_auto_recovery=False
            )
            if self._closed or (
                self._recovery_stop_event is not None
                and self._recovery_stop_event.is_set()
            ):
                self._channel_worker_group._clear_dead_ranks_auto_recovery([rank])
                return
            recovered_ranks = self._channel_worker_group._recover_failed_workers([rank])
            if rank not in recovered_ranks:
                self._channel_worker_group._clear_dead_ranks_auto_recovery([rank])
                Worker.logger.warning(
                    f"Channel {self._channel_name} failed to recover rank {rank}."
                )
                return
            if self._closed:
                # Close raced with actor launch: tear down the newly created actor immediately.
                self._channel_worker_group._scale_down_if_active(
                    [rank], force=True, clear_auto_recovery=True
                )
                return
            self._refresh_channel_actors()
            AsyncChannelCommWork.clear_peer_failure((self._channel_name, rank))
            recovered = True
            Worker.logger.info(f"Channel {self._channel_name} recovered rank {rank}.")
        except Exception as error:
            Worker.logger.debug(
                f"Channel {self._channel_name} recovery for rank {rank} failed: {error}"
            )
        finally:
            with self._recovery_condition:
                self._recovering_channel_ranks.discard(rank)
                emit_scheduler_trace(
                    "ch_recovery_end",
                    channel_name=self._channel_name,
                    rank=rank,
                    recovered=recovered,
                )
                self._recovery_condition.notify_all()

    def _wait_for_channel_actor(self, rank: int) -> ray.actor.ActorHandle:
        """Wait until the owner recovery thread has restored a channel rank."""
        from ..manager import WorkerAddress, WorkerManager

        addr = WorkerAddress(self._channel_name, rank)
        while True:
            if self._closed or not ray.is_initialized():
                raise RuntimeError(
                    f"Channel {self._channel_name} rank {rank} closed before recovery completed."
                )
            self._refresh_channel_actors()
            with self._actors_lock:
                actor = self._channel_actors_by_rank.get(rank)
            if actor is not None and self._is_channel_rank_alive(rank):
                AsyncChannelCommWork.clear_peer_failure((self._channel_name, rank))
                return actor
            try:
                worker_info = WorkerManager.get_proxy().get_worker_info(addr)
            except (ray.exceptions.RayError, ValueError, RuntimeError):
                worker_info = None
            if worker_info is None or (
                not worker_info.alive and not worker_info.auto_recovery
            ):
                raise RuntimeError(
                    f"Channel {self._channel_name} rank {rank} is closed or "
                    "unrecoverable."
                )
            with self._recovery_condition:
                self._recovery_condition.wait(timeout=0.5)

    def _channel_actor_getter(
        self, rank: int
    ) -> Optional[Callable[[], ray.actor.ActorHandle]]:
        """Return a recovery lookup callback when auto-recovery is enabled."""
        if not self._auto_recovery:
            return None
        return lambda r=rank: self._wait_for_channel_actor(r)

    def _call_channel_actor(self, rank: int, method_name: str, **kwargs) -> Any:
        """Call a channel actor method, waiting for owner-side recovery if enabled."""
        actor = self._get_channel_actor(rank)
        while True:
            try:
                return ray.get(getattr(actor, method_name).remote(**kwargs))
            except Exception as error:
                if not self._auto_recovery or not self._is_recoverable_actor_error(
                    error
                ):
                    raise
                Worker.logger.warning(
                    f"Channel {self._channel_name} rank {rank} call {method_name} "
                    f"failed with {error}; waiting for recovery."
                )
                actor = self._wait_for_channel_actor(rank)

    def qsize(self, key: Any = DEFAULT_KEY, consumer: Optional[str] = None) -> int:
        """Get the size of the channel queue.

        Args:
            key (Any): check the queue associated with the key.
            consumer (str): With a dealing dispatcher, report only this consumer's
                share instead of the total outstanding across all consumers.

        Returns:
            int: The number of items in the channel queue.

        """
        if self._local_channel is not None:
            return self._local_channel.qsize(key)
        target_rank = self._get_channel_rank_by_key(key)
        return self._call_channel_actor(
            target_rank, "qsize", key=key, consumer=consumer
        )

    def empty(self, key: Any = DEFAULT_KEY) -> bool:
        """Check if the channel queue is empty.

        Args:
            key (Any): The key to check the queue emptiness for.

        Returns:
            bool: True if the channel queue is empty, False otherwise.

        """
        if self._local_channel is not None:
            return self._local_channel.empty(key)
        target_rank = self._get_channel_rank_by_key(key)
        return self._call_channel_actor(target_rank, "empty", key=key)

    def queued_summary(self) -> tuple[int, int]:
        """Sum queued elements and weights over every key of this channel.

        Read-only and blocking (one ``ray.get`` per channel worker), so
        call it from the runner's main process or a plain (non-async)
        worker method, never from inside an asyncio event loop that must
        not block.

        Returns:
            tuple[int, int]: The number of queued elements and the sum of
                their weights.

        """
        if self._local_channel is not None:
            return self._local_channel.queued_summary()
        with self._actors_lock:
            ranks = sorted(self._channel_actors_by_rank.keys())
        summaries = [self._call_channel_actor(rank, "queued_summary") for rank in ranks]
        return (
            sum(items for items, _ in summaries),
            sum(weight for _, weight in summaries),
        )

    def full(self, key: Any = DEFAULT_KEY) -> bool:
        """Check if the channel queue is full.

        Args:
            key (Any): The key to check the queue fullness for.

        Returns:
            bool: True if the channel queue is full, False otherwise.

        """
        if self._local_channel is not None:
            return self._local_channel.full(key)
        target_rank = self._get_channel_rank_by_key(key)
        return self._call_channel_actor(target_rank, "full", key=key)

    def _fail_put_on_send_error(
        self, work: AsyncChannelWork, send_work: AsyncWork
    ) -> None:
        """Fail a put whose send failed.

        The item never reached the channel, and the send that failed lost its
        place in the stream to the channel worker, so the put cannot report
        success: the caller has to see the failure. A send that was itself
        refused because its channel had already failed carries that error.
        """

        def _record(future) -> None:
            try:
                future.wait()
            except Exception as exc:
                if isinstance(exc, PeerCommunicationError):
                    work.fail(exc)
                    return
                error = PeerCommunicationError(
                    f"the send of a put to channel {self._channel_name} failed "
                    f"({exc!r})"
                )
                error.__cause__ = exc
                work.fail(error)

        send_work.add_done_callback(_record)

    def _abort_send_on_put_error(
        self,
        work: AsyncChannelWork,
        current_send_work: list[Optional[AsyncWork]],
        target_rank: int,
    ) -> None:
        """Unblock an orphaned P2P send if ChannelWorker.put rejects before recv()."""
        worker = self._current_worker
        if worker is None:
            return
        channel_addr = WorkerAddress(self._channel_name, target_rank)

        def _on_put_done(done_future: Any) -> None:
            try:
                done_future.wait()
                return
            except asyncio.QueueFull:
                # ChannelWorker.put raises QueueFull only after recv() finishes,
                # so the P2P send was already consumed on a healthy link.
                return
            except Exception as exc:
                err = exc
            send_work = current_send_work[0]
            if send_work is None or send_work.done():
                return
            from ..collective.multi_channel_pg import MCProcessGroupError
            from .channel_worker import StaleGenerationError

            send_err = (
                err
                if isinstance(err, (MCProcessGroupError, StaleGenerationError))
                else MCProcessGroupError(
                    f"channel put to {channel_addr.get_name()} failed: {err}"
                )
            )
            send_work._fail_done(send_err)
            collective = worker._collective
            workers = sorted(
                [worker.worker_address, channel_addr], key=lambda addr: addr.get_name()
            )
            group_name = collective._get_group_name(workers)
            group = collective._name_group_map.get(group_name)
            if group is not None:
                group.abort_local(
                    reason=f"channel put to {channel_addr.get_name()} failed: {err}"
                )

        work.add_done_callback(_on_put_done)

    def fence_sender(self, src_addr: Any, min_valid_generation: int) -> None:
        """Advance the minimum valid generation accepted from ``src_addr`` on all channel ranks."""
        if self._local_channel is not None:
            return
        with self._actors_lock:
            ranks = sorted(self._channel_actors_by_rank.keys())
        for rank in ranks:
            self._call_channel_actor(
                rank,
                "fence_sender",
                src_addr=src_addr,
                min_valid_generation=min_valid_generation,
            )

    def _put_from_worker(
        self,
        item: Any,
        weight: int,
        key: Any,
        target_rank: int,
        target_actor: ray.actor.ActorHandle,
        *,
        nowait: bool = False,
    ) -> AsyncChannelWork:
        """Submit a worker-side P2P put, deferring send() until ordered RPC execution."""
        assert self._current_worker is not None
        put_kwargs: dict[str, Any] = {
            "src_addr": self._current_worker.worker_address,
        }
        if nowait:
            put_kwargs["nowait"] = True
        if self._current_worker.generation > 0:
            put_kwargs["src_generation"] = self._current_worker.generation
        current_send_work: list[Optional[AsyncWork]] = [None]

        def _ensure_send(work: AsyncChannelWork) -> None:
            prev_send = current_send_work[0]
            if prev_send is not None:
                if not self._auto_recovery or not prev_send.done():
                    return
                try:
                    prev_send.wait()
                except Exception:
                    return
            send_work = self._current_worker.send(
                item,
                self._channel_name,
                target_rank,
                async_op=True,
                piggyback_payload=(key, weight),
            )
            current_send_work[0] = send_work
            self._fail_put_on_send_error(work, send_work)

        async_channel_work = AsyncChannelWork(
            channel_name=self._channel_name,
            channel_key=key,
            channel_actor=target_actor,
            method="put",
            channel_actor_getter=self._channel_actor_getter(target_rank),
            on_execute=_ensure_send,
            **put_kwargs,
        )
        self._abort_send_on_put_error(
            async_channel_work, current_send_work, target_rank
        )
        return async_channel_work

    def put(
        self,
        item: Any,
        weight: int = 0,
        key: Any = DEFAULT_KEY,
        async_op: bool = False,
    ) -> Optional[AsyncWork]:
        """Put an item into the channel queue.

        Args:
            item (Any): The item to put into the channel queue.
            weight (int): The priority weight of the item. Defaults to 0.
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            When a key is given, the channel will put the item in the queue associated with that key.
            If the queue associated with the key does not exist, it will be created.
            async_op (bool): Whether to perform the operation asynchronously.

        """
        if self._local_channel is not None:
            assert async_op is False, "Local channel does not support async put."
            self._local_channel.put(item, weight, key)
            return

        target_rank = self._get_channel_rank_by_key(key)
        target_actor = self._get_channel_actor(target_rank)

        if self._current_worker is not None:
            async_channel_work = self._put_from_worker(
                item, weight, key, target_rank, target_actor, nowait=False
            )
            if async_op:
                return async_channel_work
            async_channel_work.wait()
        else:
            # Outside a worker, use ray comm
            put_kwargs = {"item": item, "weight": weight, "key": key}
            async_channel_work = AsyncChannelWork(
                channel_name=self._channel_name,
                channel_key=key,
                channel_actor=target_actor,
                method="put_via_ray",
                channel_actor_getter=self._channel_actor_getter(target_rank),
                **put_kwargs,
            )
            if async_op:
                return async_channel_work
            async_channel_work.wait()

    def put_nowait(self, item: Any, weight: int = 0, key: Any = DEFAULT_KEY):
        """Put an item into the channel queue without waiting. Raises asyncio.QueueFull if the queue is full.

        Args:
            item (Any): The item to put into the channel queue.
            weight (int): The priority weight of the item. Defaults to 0.
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            When a key is given, the channel will put the item in the queue associated with that key.
            If the queue associated with the key does not exist, it will be created.

        Raises:
            asyncio.QueueFull: If the queue is full.

        """
        if self._local_channel is not None:
            self._local_channel.put(item, weight, key, nowait=True)
            return

        target_rank = self._get_channel_rank_by_key(key)
        target_actor = self._get_channel_actor(target_rank)

        if self._current_worker is not None:
            async_channel_work = self._put_from_worker(
                item, weight, key, target_rank, target_actor, nowait=True
            )
            try:
                async_channel_work.wait()
            except asyncio.QueueFull:
                raise asyncio.QueueFull
        else:
            put_kwargs = {"item": item, "weight": weight, "key": key, "nowait": True}
            try:
                self._call_channel_actor(
                    target_rank,
                    "put_via_ray",
                    **put_kwargs,
                )
            except asyncio.QueueFull:
                raise asyncio.QueueFull

    def get(self, key: Any = DEFAULT_KEY, async_op: bool = False) -> AsyncWork | Any:
        """Get an item from the channel queue.

        Args:
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            When a key is given, the channel will look for the item in the queue associated with that key.
            async_op (bool): Whether to perform the operation asynchronously.

        Returns:
            Any: The item retrieved from the channel queue.

        """
        if self._local_channel is not None:
            assert async_op is False, "Local channel does not support async get."
            return self._local_channel.get(key)

        target_rank = self._get_channel_rank_by_key(key)
        target_actor = self._get_channel_actor(target_rank)

        if self._current_worker is not None:
            # Inside a worker, use send/recv
            peer = (self._channel_name, target_rank)
            prior_exc = AsyncChannelCommWork.get_peer_failure(peer)
            if prior_exc is not None:
                if async_op:
                    return AsyncChannelCommWork.failed(
                        prior_exc, peer=peer, channel_actor=target_actor
                    )
                raise prior_exc
            query_id = uuid.uuid4().int
            get_kwargs = {
                "dst_addr": self._current_worker.worker_address,
                "query_id": query_id,
                "key": key,
            }
            request_work = AsyncChannelWork(
                channel_name=self._channel_name,
                channel_key=key,
                channel_actor=target_actor,
                method="get",
                channel_actor_getter=self._channel_actor_getter(target_rank),
                ordered=False,
                **get_kwargs,
            )
            async_comm_work = self._current_worker.recv(
                self._channel_name, target_rank, async_op=True
            )
            work = AsyncChannelCommWork(
                async_comm_work=async_comm_work,
                query_id=query_id,
                channel_actor=target_actor,
                peer=peer,
                request_work=request_work,
            )
            if async_op:
                return work
            return work.wait()
        else:
            # Outside a worker, use ray comm
            get_kwargs = {"key": key}
            async_channel_work = AsyncChannelWork(
                channel_name=self._channel_name,
                channel_key=key,
                channel_actor=target_actor,
                method="get_via_ray",
                channel_actor_getter=self._channel_actor_getter(target_rank),
                **get_kwargs,
            )
            if async_op:
                return async_channel_work
            else:
                return async_channel_work.wait()

    def remove_key(
        self, key: Any = DEFAULT_KEY, async_op: bool = False
    ) -> AsyncWork | int:
        """Drop every queued item for ``key`` and delete the key's queues.

        The dropped items stay inside the channel worker instead of traveling
        to the caller, unlike a get. See
        :meth:`~rlinf.scheduler.channel.channel_worker.ChannelWorker.remove_key`
        for the full contract.

        Args:
            key (Any): The key whose items and queues are dropped.
            async_op (bool): Whether to perform the removal asynchronously.

        Returns:
            AsyncWork | int: The removal work when ``async_op`` is True,
            otherwise the number of dropped items.

        """
        if self._local_channel is not None:
            assert async_op is False, "Local channel does not support async remove_key."
            return self._local_channel.remove_key(key)

        target_rank = self._get_channel_rank_by_key(key)
        target_actor = self._get_channel_actor(target_rank)
        async_channel_work = AsyncChannelWork(
            channel_name=self._channel_name,
            channel_key=key,
            channel_actor=target_actor,
            method="remove_key",
            channel_actor_getter=self._channel_actor_getter(target_rank),
            key=key,
        )
        if async_op:
            return async_channel_work
        return async_channel_work.wait()

    def peek_all(
        self, key: Any = DEFAULT_KEY, async_op: bool = False
    ) -> AsyncWork | list[Any]:
        """Return queued items for ``key`` without removing them."""
        if self._local_channel is not None:
            assert async_op is False, "Local channel does not support async peek_all."
            return self._local_channel.peek_all(key)

        target_rank = self._get_channel_rank_by_key(key)
        target_actor = self._get_channel_actor(target_rank)
        async_channel_work = AsyncChannelWork(
            channel_name=self._channel_name,
            channel_key=key,
            channel_actor=target_actor,
            method="peek_all",
            channel_actor_getter=self._channel_actor_getter(target_rank),
            key=key,
        )
        if async_op:
            return async_channel_work
        return async_channel_work.wait()

    def get_nowait(self, key: Any = DEFAULT_KEY) -> Any:
        """Get an item from the channel queue without waiting. Raises asyncio.QueueEmpty if the queue is empty.

        Args:
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            When a key is given, the channel will look for the item in the queue associated with that key.

        Returns:
            Any: The item retrieved from the channel queue.

        Raises:
            asyncio.QueueEmpty: If the queue is empty.

        """
        if self._local_channel is not None:
            return self._local_channel.get(key, nowait=True)

        target_rank = self._get_channel_rank_by_key(key)
        target_actor = self._get_channel_actor(target_rank)

        if self._current_worker is not None:
            peer = (self._channel_name, target_rank)
            prior_exc = AsyncChannelCommWork.get_peer_failure(peer)
            if prior_exc is not None:
                raise prior_exc
            query_id = uuid.uuid4().int
            get_kwargs = {
                "dst_addr": self._current_worker.worker_address,
                "query_id": query_id,
                "key": key,
                "nowait": True,
            }
            request_work = AsyncChannelWork(
                channel_name=self._channel_name,
                channel_key=key,
                channel_actor=target_actor,
                method="get",
                channel_actor_getter=self._channel_actor_getter(target_rank),
                ordered=False,
                **get_kwargs,
            )
            async_comm_work = self._current_worker.recv(
                self._channel_name, target_rank, async_op=True
            )
            work = AsyncChannelCommWork(
                async_comm_work=async_comm_work,
                query_id=query_id,
                channel_actor=target_actor,
                peer=peer,
                request_work=request_work,
            )
            data = work.wait()
            if isinstance(data, _QueueEmptySentinel):
                raise asyncio.QueueEmpty
            return data
        else:
            get_kwargs = {"key": key, "nowait": True}
            return self._call_channel_actor(
                target_rank,
                "get_via_ray",
                **get_kwargs,
            )

    def get_batch(
        self,
        target_weight: int = 0,
        key: Any = DEFAULT_KEY,
        async_op: bool = False,
    ) -> AsyncWork | list[Any]:
        """Get a batch of items from the channel queue based on the set batch weight.

        It will try to get items until the total weight of the items is about to (i.e., the next item will) exceed the set batch weight.

        Args:
            target_weight (int): The target weight for the batch.
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            When a key is given, the channel will look for the item in the queue associated with that key.
            async_op (bool): Whether to perform the operation asynchronously.

        Returns:
            List[Any]: A list of items retrieved from the channel queue.

        """
        if self._local_channel is not None:
            assert async_op is False, "Local channel does not support async get_batch."
            return self._local_channel.get_batch(target_weight, key)

        target_rank = self._get_channel_rank_by_key(key)
        target_actor = self._get_channel_actor(target_rank)

        if self._current_worker is not None:
            peer = (self._channel_name, target_rank)
            prior_exc = AsyncChannelCommWork.get_peer_failure(peer)
            if prior_exc is not None:
                if async_op:
                    return AsyncChannelCommWork.failed(
                        prior_exc, peer=peer, channel_actor=target_actor
                    )
                raise prior_exc
            query_id = uuid.uuid4().int
            get_kwargs = {
                "dst_addr": self._current_worker.worker_address,
                "query_id": query_id,
                "target_weight": target_weight,
                "key": key,
            }
            request_work = AsyncChannelWork(
                channel_name=self._channel_name,
                channel_key=key,
                channel_actor=target_actor,
                method="get_batch",
                channel_actor_getter=self._channel_actor_getter(target_rank),
                ordered=False,
                **get_kwargs,
            )
            async_comm_work = self._current_worker.recv(
                self._channel_name, target_rank, async_op=True
            )
            work = AsyncChannelCommWork(
                async_comm_work=async_comm_work,
                query_id=query_id,
                channel_actor=target_actor,
                peer=peer,
                request_work=request_work,
            )
            if async_op:
                return work
            return work.wait()
        else:
            get_kwargs = {"target_weight": target_weight, "key": key}
            async_channel_work = AsyncChannelWork(
                channel_name=self._channel_name,
                channel_key=key,
                channel_actor=target_actor,
                method="get_batch_via_ray",
                channel_actor_getter=self._channel_actor_getter(target_rank),
                **get_kwargs,
            )
            if async_op:
                return async_channel_work
            else:
                return async_channel_work.wait()

    def clear(self, key: Any = None) -> None:
        """Clear the items buffered in the channel.

        Args:
            key (Any): The key whose queue should be cleared. If None (the
                default), every queue in the channel is cleared. For a
                distributed channel, a None key clears all replicas.

        """
        if self._local_channel is not None:
            self._local_channel.clear(key)
            return

        if key is None:
            # Clear every replica of the (possibly distributed) channel.
            with self._actors_lock:
                ranks = sorted(self._channel_actors_by_rank.keys())
            for rank in ranks:
                self._call_channel_actor(rank, "clear", key=None)
        else:
            target_rank = self._get_channel_rank_by_key(key)
            self._call_channel_actor(target_rank, "clear", key=key)

    def __str__(self, key: Any = DEFAULT_KEY) -> str:
        """Get a all the items in the channel queue as a string.

        Args:
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            When a key is given, the channel will look for the item in the queue associated with that key.
        """
        if self._local_channel is not None:
            return str(self._local_channel.peek_all(key))
        target_rank = self._get_channel_rank_by_key(key)
        get_kwargs = {"key": key}
        items = self._call_channel_actor(target_rank, "peek_all", **get_kwargs)
        return str(items)

    def __getstate__(self) -> dict[str, Any]:
        """Drop process-local recovery thread state before pickling."""
        state = self.__dict__.copy()
        state["_is_owner"] = False
        state["_recovery_thread"] = None
        state["_recovery_stop_event"] = None
        state["_recovery_condition"] = None
        state["_actors_lock"] = None
        state["_recovering_channel_ranks"] = set()
        return state

    def __setstate__(self, state_dict: dict[str, Any]):
        """Set current worker when the channel is unpickled."""
        self.__dict__.update(state_dict)
        # Only the owner process runs recovery; deserialized handles wait for it.
        self._recovery_thread = None
        self._recovery_stop_event = None
        self._recovery_condition = threading.Condition()
        self._actors_lock = threading.RLock()
        self._recovering_channel_ranks = set()
        # Set local channel
        if self._local_channel_id is not None and self._local_channel is not None:
            local_channel = Channel.local_channel_map.get(
                self._local_channel_id, self._local_channel
            )
            self._local_channel = local_channel
            Channel.local_channel_map[self._local_channel_id] = self._local_channel
        if self._current_worker is None:
            self._current_worker = Worker.current_worker
