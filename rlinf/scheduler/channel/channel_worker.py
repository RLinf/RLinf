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
import gc
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ..trace import emit_scheduler_trace
from ..worker import Worker, WorkerAddress
from .channel import DEFAULT_KEY, _QueueEmptySentinel
from .hooks import (
    ChannelContext,
    iter_collected,
    resolve_collector,
    resolve_dispatcher,
)


class StaleGenerationError(RuntimeError):
    """Raised when a channel write arrives from a fenced worker generation."""


@dataclass(order=True)
class WeightedItem:
    """A class that holds an item with a weight for priority queueing."""

    weight: int
    item: Any = field(compare=False)


class PeekQueue(asyncio.Queue):
    """A queue that allows peeking at the next item without removing it."""

    def __init__(self, maxsize=0):
        """Initialize the PeekQueue.

        Args:
            maxsize (int): The maximum size of the queue. Defaults to 0 (unbounded).

        """
        super().__init__(maxsize)

    async def peek(self):
        """Peek at the next item in the queue without removing it."""
        while self.empty():
            getter = self._get_loop().create_future()
            self._getters.append(getter)
            try:
                await getter
            except:
                getter.cancel()  # Just in case getter is not done yet.
                try:
                    # Clean self._getters from canceled getters.
                    self._getters.remove(getter)
                except ValueError:
                    # The getter could be removed from self._getters by a
                    # previous put_nowait call.
                    pass
                if not self.empty() and not getter.cancelled():
                    # We were woken up by put_nowait(), but can't take
                    # the call.  Wake up the next in line.
                    self._wakeup_next(self._getters)
                raise
        item = self._queue[0]
        return item

    def peek_all(self):
        """Peek at all items in the queue without removing them."""
        return list(self._queue)

    async def put_if_valid(
        self,
        try_insert: Callable[[], bool],
        register_waiter: Callable[[asyncio.Future], None] | None = None,
        unregister_waiter: Callable[[asyncio.Future], None] | None = None,
    ) -> None:
        """Wait for capacity and invoke ``try_insert`` atomically on each attempt.

        ``try_insert`` returns True once it has inserted the item, False when
        the queue is full and the caller should wait, or raises to abort.
        """
        while True:
            try:
                if try_insert():
                    return
            except BaseException:
                if not self.full():
                    self._wakeup_next(self._putters)
                raise
            putter = self._get_loop().create_future()
            self._putters.append(putter)
            if register_waiter is not None:
                register_waiter(putter)
            try:
                await putter
            except BaseException:
                putter.cancel()
                try:
                    self._putters.remove(putter)
                except ValueError:
                    pass
                if not self.full() and not putter.cancelled():
                    self._wakeup_next(self._putters)
                raise
            finally:
                if unregister_waiter is not None:
                    unregister_waiter(putter)


def _clear_queue(queue: PeekQueue) -> None:
    """Remove all items from a queue, waking any putters blocked on a full queue."""
    while not queue.empty():
        queue.get_nowait()


class LocalChannel:
    """A local channel that holds the data in the current process, which cannot be connected by other workers."""

    def __init__(self, maxsize: int = 0):
        """Initialize the LocalChannel with a maximum size for the queue.

        Args:
            maxsize (int): The maximum size of the default channel queue. Defaults to 0 (unbounded).

        """
        self._queue_map: dict[str, PeekQueue] = {}

        self._queue_map[DEFAULT_KEY] = PeekQueue(maxsize=maxsize)

    def create_queue(self, key: Any, maxsize: int = 0):
        """Create a new queue in the channel. No effect if a queue with the same name already exists.

        Args:
            key (Any): The key of the queue to create.
            maxsize (int): The maximum size of the queue. Defaults to 0 (unbounded).

        """
        if key in self._queue_map:
            return
        self._queue_map[key] = PeekQueue(maxsize=maxsize)

    def qsize(self, key: Any = DEFAULT_KEY) -> int:
        """Get the size of the channel queue.

        Args:
            key (Any): The key of the queue to check.

        """
        if key not in self._queue_map:
            return 0
        return self._queue_map[key].qsize()

    def empty(self, key: Any = DEFAULT_KEY) -> bool:
        """Check if the channel queue is empty.

        Args:
            key (Any): The key of the queue to check.

        """
        if key not in self._queue_map:
            return True
        return self._queue_map[key].empty()

    def queued_summary(self) -> tuple[int, int]:
        """Sum queued elements and weights over every key.

        Reading weight off each :class:`WeightedItem` makes this the byte
        estimate of the queued data when producers put a size as the
        weight.
        """
        items = 0
        weight = 0
        for queue in self._queue_map.values():
            for weighted in queue.peek_all():
                items += 1
                weight += weighted.weight
        return items, weight

    def full(self, key: Any = DEFAULT_KEY) -> bool:
        """Check if the channel queue is full.

        Args:
            key (Any): The key of the queue to check.

        """
        if key not in self._queue_map:
            return False
        return self._queue_map[key].full()

    def maxsize(self, key: Any = DEFAULT_KEY) -> int:
        """Get the maximum size of the channel queue.

        Args:
            key (Any): The key of the queue to check.

        """
        if key not in self._queue_map:
            return self._queue_map[DEFAULT_KEY].maxsize
        return self._queue_map[key].maxsize

    def put(
        self,
        item: Any,
        weight: int,
        key: Any = DEFAULT_KEY,
        nowait: bool = False,
    ):
        """Put an item into the channel queue.

        Args:
            item (Any): The item to be put into the queue.
            weight (int): The weight of the item to be put into the queue.
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            nowait (bool): If True, directly raise asyncio.QueueFull if the queue is full. Defaults to False.

        """
        self.create_queue(key, maxsize=self.maxsize())
        item = WeightedItem(weight=weight, item=item)
        if nowait:
            self._queue_map[key].put_nowait(item)
        else:
            while self._queue_map[key].full():
                continue
            self._queue_map[key].put_nowait(item)

    def get(
        self,
        key: Any = DEFAULT_KEY,
        nowait: bool = False,
    ) -> Any:
        """Get an item from the channel queue.

        Args:
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            nowait (bool): If True, directly raise asyncio.QueueEmpty if the queue is empty. Defaults to False.

        """
        self.create_queue(key, maxsize=self.maxsize())
        if nowait:
            weighted_item: WeightedItem = self._queue_map[key].get_nowait()
        else:
            while self._queue_map[key].empty():
                continue
            weighted_item: WeightedItem = self._queue_map[key].get_nowait()
        return weighted_item.item

    async def get_batch(
        self,
        target_weight: int,
        key: Any = DEFAULT_KEY,
    ) -> list[Any]:
        """Get a batch of items from the channel queue based on the batch weight.

        Args:
            target_weight (int): The target weight for the batch. The batch will contain items until the total weight reaches this value.
            key (Any): The key to get the item from. A unique identifier for a specific set of items.

        """
        self.create_queue(key, maxsize=self.maxsize())
        batch = []
        current_weight = 0
        items: list[WeightedItem] = self._queue_map[key].peek_all()
        for item in items:
            if current_weight + item.weight > target_weight:
                break
            current_weight += item.weight
            item: WeightedItem = self._queue_map[key].get_nowait()
            batch.append(item.item)
            if current_weight >= target_weight:
                break

        return batch

    def peek_all(self, key: str = DEFAULT_KEY) -> list[Any]:
        """Get all items from the channel queue without removing them.

        Args:
            key (str): The key to get the items from. A unique identifier for a specific set of items.

        Returns:
            List[Any]: A list of all items in the queue.

        """
        self.create_queue(key, maxsize=self.maxsize())
        return self._queue_map[key].peek_all()

    def clear(self, key: Any = None):
        """Clear the channel queue for a specific key, or all queues if key is None.

        Args:
            key (Any): The key whose queue should be cleared. If None, every
                queue in the channel is cleared.

        """
        if key is None:
            for queue in self._queue_map.values():
                _clear_queue(queue)
        elif key in self._queue_map:
            _clear_queue(self._queue_map[key])

    def remove_key(self, key: Any = DEFAULT_KEY) -> int:
        """Drop every queued item for ``key`` and remove the queue itself.

        The default key cannot be removed: every other queue inherits its
        maxsize. The next put on ``key`` re-creates the queue.

        Args:
            key (Any): The key whose items are dropped.

        Returns:
            int: The number of items that were dropped.

        """
        if key == DEFAULT_KEY:
            raise ValueError(
                f"Expected a key other than the default queue, got {key!r}"
            )
        queue = self._queue_map.pop(key, None)
        return queue.qsize() if queue is not None else 0


class ChannelWorker(Worker):
    """The actual worker that holds the channel."""

    MEM_CLEAN_THRESHOLD = 0.4
    MEM_CLEAN_PERIOD_SECONDS = 5

    def __init__(
        self,
        maxsize: int = 0,
        collector: Any = None,
        dispatcher: Any = None,
        context: ChannelContext | None = None,
        auto_recovery: bool = False,
        node_rank_to_channel_rank: Optional[dict[int, int]] = None,
    ):
        """Initialize the ChannelWorker with a maximum size for the queue.

        Args:
            maxsize (int): The maximum size of the default channel queue. Defaults to 0 (unbounded).
            collector (Any): Collector spec transforming items on the way in. See
                :func:`~rlinf.scheduler.channel.hooks.resolve_collector`. Defaults to pass-through.
            dispatcher (Any): Dispatcher spec choosing each item's consumer. See
                :func:`~rlinf.scheduler.channel.hooks.resolve_dispatcher`. Defaults to one shared queue per key.
            context (ChannelContext): Description of the channel handed to both hooks' ``setup``.
            auto_recovery (bool): Whether the channel owner restarts crashed channel actors.
            node_rank_to_channel_rank (Optional[dict[int, int]]): Mapping from cluster node rank
                to channel replica rank for distributed locality routing.

        """
        super().__init__(auto_recovery=auto_recovery)
        self._queue_map: dict[str, PeekQueue] = {}
        self._queue_map[DEFAULT_KEY] = PeekQueue(maxsize=maxsize)
        self._key_to_channel_rank: dict[Any, int] = {}
        self._node_rank_to_channel_rank: dict[int, int] = dict(
            node_rank_to_channel_rank or {}
        )

        self._context = context or ChannelContext(name=self.worker_address.get_name())
        self._collector = resolve_collector(collector)
        self._dispatcher = resolve_dispatcher(dispatcher)
        self._collector.setup(self._context)
        self._dispatcher.setup(self._context)
        # Private per-consumer queues, only used when the dispatcher deals.
        self._deals = self._dispatcher.deals
        self._consumer_queues: dict[str, dict[str, PeekQueue]] = {}
        self._generation_fence_lock = threading.Lock()
        self._min_valid_generation_by_sender: dict[WorkerAddress, int] = {}
        self._inflight_put_recvs: dict[WorkerAddress, list[tuple[int, Any]]] = {}
        self._inflight_put_enqueues: dict[
            WorkerAddress, list[tuple[int, asyncio.Future, asyncio.AbstractEventLoop]]
        ] = {}

        self._mem_cleaner_task = asyncio.create_task(self._mem_cleaner())

    def _fail_fenced_put_recvs(
        self, src_addr: WorkerAddress, min_valid_generation: int
    ) -> int:
        """Fail tracked in-flight put recvs from fenced generations so they cannot steal newer sends."""
        to_fail: list[tuple[int, Any]] = []
        with self._generation_fence_lock:
            entries = self._inflight_put_recvs.get(src_addr)
            if entries:
                remaining: list[tuple[int, Any]] = []
                for gen, recv_work in entries:
                    if gen < min_valid_generation:
                        to_fail.append((gen, recv_work))
                    else:
                        remaining.append((gen, recv_work))
                if remaining:
                    self._inflight_put_recvs[src_addr] = remaining
                else:
                    self._inflight_put_recvs.pop(src_addr, None)
        for gen, recv_work in to_fail:
            if not recv_work.done():
                recv_work._fail_done(
                    StaleGenerationError(
                        f"Channel {self._group_name} fenced in-flight put recv from "
                        f"{src_addr.get_name()} (generation={gen} < "
                        f"min_valid={min_valid_generation})."
                    )
                )
        return len(to_fail)

    def _fail_fenced_put_enqueues(
        self, src_addr: WorkerAddress, min_valid_generation: int
    ) -> int:
        """Fail blocked queue-put waiters from fenced generations so they never insert later."""
        to_fail: list[tuple[int, asyncio.Future, asyncio.AbstractEventLoop]] = []
        with self._generation_fence_lock:
            entries = self._inflight_put_enqueues.get(src_addr)
            if entries:
                remaining: list[
                    tuple[int, asyncio.Future, asyncio.AbstractEventLoop]
                ] = []
                for entry in entries:
                    if entry[0] < min_valid_generation:
                        to_fail.append(entry)
                    else:
                        remaining.append(entry)
                if remaining:
                    self._inflight_put_enqueues[src_addr] = remaining
                else:
                    self._inflight_put_enqueues.pop(src_addr, None)

        def _set_fenced_exception(
            fut: asyncio.Future, err: StaleGenerationError
        ) -> None:
            if not fut.done():
                fut.set_exception(err)

        for gen, fut, loop in to_fail:
            emit_scheduler_trace(
                "ch_put_fenced",
                channel_name=self._group_name,
                sender_addr=src_addr.get_name(),
                sender_generation=gen,
                min_valid_generation=min_valid_generation,
            )
            err = StaleGenerationError(
                f"Channel {self._group_name} fenced blocked put from "
                f"{src_addr.get_name()} (generation={gen} < "
                f"min_valid={min_valid_generation})."
            )
            try:
                if loop.is_running():
                    loop.call_soon_threadsafe(_set_fenced_exception, fut, err)
                else:
                    _set_fenced_exception(fut, err)
            except RuntimeError:
                pass
        return len(to_fail)

    def _teardown_fenced_sender_groups(
        self,
        src_addr: WorkerAddress,
        min_valid_generation: int,
        *,
        force_local_reset: bool = False,
    ) -> None:
        """Abort and reset stale, uninitialized, or fenced-recv P2P groups for ``src_addr``."""
        if self._collective is None:
            return

        def _classify(group) -> tuple[Optional[str], Any]:
            if group is None:
                return None, None
            group_info = group._group_info
            if group_info is None:
                # Uninitialized group may have a fenced recv blocked in _init_group;
                # advance epoch when a tracked fenced recv was active (preserving
                # any fresh registration while avoiding stale barrier reuse), or
                # reset locally otherwise.
                if any(w == src_addr for w in group._worker_addresses):
                    return (
                        "advance_epoch" if force_local_reset else "local_only"
                    ), None
                return None, None
            peer_info = next(
                (w for w in group_info.workers if w.address == src_addr),
                None,
            )
            if peer_info is None:
                return None, None
            if peer_info.generation > 0 and peer_info.generation < min_valid_generation:
                return "unregister", peer_info
            if force_local_reset:
                # A fenced recv_work was actively queued/running on a group that
                # already initialized with the replacement generation: advance epoch
                # (preserving the fresh registration) and reset locally so the
                # orphaned recv exits instead of stealing replacement payloads.
                return "advance_epoch", None
            return None, None

        action_priority = {"local_only": 1, "advance_epoch": 2, "unregister": 3}
        phase_a_actions: dict[str, tuple[str, Any]] = {}

        # Phase A (out-of-band, without _comm_lock): abort matching links so any
        # blocked thread exits _init_group / transport and releases _comm_lock.
        for group in list(self._collective._name_group_map.values()):
            action, peer_info = _classify(group)
            if action is not None:
                phase_a_actions[group._group_name] = (action, peer_info)
                group.abort_local(
                    reason=(
                        f"sender {src_addr.get_name()} fenced at gen "
                        f"{min_valid_generation}"
                    )
                )

        # Phase B (under _comm_lock): unregister stale CollectiveManager state (or
        # advance epoch when preserving a fresh replacement registration) before
        # local reset so rebuilt links advance epoch cleanly (T4), and pass
        # peer_dead=True so Gloo sockets close without risking ncclCommDestroy hangs.
        from ..manager import CollectiveManager

        coll_manager = CollectiveManager.get_proxy()
        with self._comm_lock:
            for group in list(self._collective._name_group_map.values()):
                action, peer_info = _classify(group)
                prior = phase_a_actions.get(group._group_name)
                if (
                    group._group_info is None
                    and prior is not None
                    and (
                        action is None
                        or action_priority[prior[0]] > action_priority[action]
                    )
                ):
                    # An exiting init thread cleared _group_info between Phase A
                    # and Phase B; preserve Phase A's stronger manager teardown
                    # so stale CollectiveManager entries/epochs are not leaked.
                    action, peer_info = prior
                if action is None:
                    continue
                if action == "unregister":
                    if peer_info.unique_id:
                        coll_manager.unregister_collective_group_if_stale(
                            group._group_name, src_addr, peer_info.unique_id
                        )
                    else:
                        coll_manager.unregister_collective_group(group._group_name)
                elif action == "advance_epoch":
                    coll_manager.advance_collective_group_epoch(group._group_name)
                group.reset_on_failure(peer_dead=True)

    def _advance_sender_fence(
        self, src_addr: WorkerAddress, min_valid_generation: int
    ) -> tuple[int, int]:
        """Advance the minimum valid generation for ``src_addr`` monotonically."""
        with self._generation_fence_lock:
            prev = self._min_valid_generation_by_sender.get(src_addr, 0)
            new_min = max(prev, min_valid_generation)
            self._min_valid_generation_by_sender[src_addr] = new_min
            emit_scheduler_trace(
                "ch_sender_fenced",
                channel_name=self._group_name,
                sender_addr=src_addr.get_name(),
                min_valid_generation=new_min,
            )
        failed_count = self._fail_fenced_put_recvs(src_addr, new_min)
        self._fail_fenced_put_enqueues(src_addr, new_min)
        return new_min, failed_count

    def fence_sender(self, src_addr: WorkerAddress, min_valid_generation: int) -> int:
        """Advance the sender fence and tear down any pre-existing stale P2P link."""
        new_min, failed_count = self._advance_sender_fence(
            src_addr, min_valid_generation
        )
        self._teardown_fenced_sender_groups(
            src_addr, new_min, force_local_reset=failed_count > 0
        )
        return new_min

    def _validate_sender_generation(
        self,
        src_addr: Optional[WorkerAddress],
        src_generation: Optional[int],
        *,
        accept: bool,
    ) -> None:
        """Reject writes from fenced generations and advance sender high-water mark."""
        if src_addr is None or src_generation is None or src_generation <= 0:
            return
        with self._generation_fence_lock:
            is_cold = src_addr not in self._min_valid_generation_by_sender
        if is_cold and self._worker_manager is not None:
            seeded_min = self._worker_manager.get_min_valid_generation(src_addr)
            if not isinstance(seeded_min, int):
                raise RuntimeError(
                    f"Channel {self._group_name} received non-integer "
                    f"min_valid_generation {seeded_min!r} for {src_addr.get_name()}."
                )
            if seeded_min > 0:
                self.fence_sender(src_addr, seeded_min)
        advanced_to: Optional[int] = None
        prev_min = 0
        with self._generation_fence_lock:
            min_valid = self._min_valid_generation_by_sender.get(src_addr, 0)
            prev_min = min_valid
            if src_generation < min_valid:
                emit_scheduler_trace(
                    "ch_put_fenced",
                    channel_name=self._group_name,
                    sender_addr=src_addr.get_name(),
                    sender_generation=src_generation,
                    min_valid_generation=min_valid,
                )
                raise StaleGenerationError(
                    f"Channel {self._group_name} rejected stale put from "
                    f"{src_addr.get_name()} (generation={src_generation} < "
                    f"min_valid={min_valid})."
                )
            if src_generation > min_valid:
                self._min_valid_generation_by_sender[src_addr] = src_generation
                advanced_to = src_generation
            if accept and advanced_to is None:
                emit_scheduler_trace(
                    "ch_put_accepted",
                    channel_name=self._group_name,
                    sender_addr=src_addr.get_name(),
                    sender_generation=src_generation,
                )
        if advanced_to is not None:
            failed_count = self._fail_fenced_put_recvs(src_addr, advanced_to)
            self._fail_fenced_put_enqueues(src_addr, advanced_to)
            if prev_min > 0 or failed_count > 0 or advanced_to > 1:
                self._teardown_fenced_sender_groups(
                    src_addr, advanced_to, force_local_reset=failed_count > 0
                )
            if accept:
                with self._generation_fence_lock:
                    cur_min = self._min_valid_generation_by_sender.get(src_addr, 0)
                    if src_generation < cur_min:
                        emit_scheduler_trace(
                            "ch_put_fenced",
                            channel_name=self._group_name,
                            sender_addr=src_addr.get_name(),
                            sender_generation=src_generation,
                            min_valid_generation=cur_min,
                        )
                        raise StaleGenerationError(
                            f"Channel {self._group_name} rejected stale put from "
                            f"{src_addr.get_name()} (generation={src_generation} < "
                            f"min_valid={cur_min})."
                        )
                    emit_scheduler_trace(
                        "ch_put_accepted",
                        channel_name=self._group_name,
                        sender_addr=src_addr.get_name(),
                        sender_generation=src_generation,
                    )

    def on_concerned_worker_death(
        self,
        dead_worker_address: WorkerAddress,
        dead_unique_id: str | None = None,
        dead_generation: int | None = None,
    ) -> dict[str, Any]:
        """Fence the dead sender's generation before tearing down its collective links."""
        fenced_min = 0
        failed_count = 0
        if dead_generation is not None and dead_generation > 0:
            fenced_min, failed_count = self._advance_sender_fence(
                dead_worker_address, dead_generation + 1
            )
        result = super().on_concerned_worker_death(
            dead_worker_address=dead_worker_address,
            dead_unique_id=dead_unique_id,
            dead_generation=dead_generation,
        )
        if failed_count > 0 and not result.get("removed_groups"):
            self._teardown_fenced_sender_groups(
                dead_worker_address, fenced_min, force_local_reset=True
            )
        return result

    def _consumer_queue(self, key: Any, consumer: str) -> PeekQueue:
        """Return the private queue holding ``key`` items dealt to ``consumer``."""
        queues = self._consumer_queues.setdefault(key, {})
        queue = queues.get(consumer)
        if queue is None:
            queue = PeekQueue(maxsize=self.maxsize(key))
            queues[consumer] = queue
        return queue

    def _queue_for_get(self, key: Any, consumer: str) -> PeekQueue:
        """Return the queue a consumer should read ``key`` from."""
        if not self._deals:
            self.create_queue(key, self.maxsize())
            return self._queue_map[key]
        observe = getattr(self._dispatcher, "observe", None)
        if observe is not None:
            observe(consumer)
        return self._consumer_queue(key, consumer)

    async def _enqueue(
        self,
        key: Any,
        item: Any,
        weight: int,
        nowait: bool = False,
        *,
        src_addr: Optional[WorkerAddress] = None,
        src_generation: Optional[int] = None,
        emit_accept: bool = False,
    ):
        """Route one collected item to its queue, enforcing sender fencing before dispatch and across waits."""
        weighted_item = WeightedItem(weight=weight, item=item)
        if src_addr is None or src_generation is None or src_generation <= 0:
            consumer = self._dispatcher.route(item, key) if self._deals else None
            if consumer is None:
                self.create_queue(key, self.maxsize())
                queue = self._queue_map[key]
            else:
                queue = self._consumer_queue(key, consumer)
            if nowait:
                queue.put_nowait(weighted_item)
            else:
                await queue.put(weighted_item)
            return

        # Check sender fence before invoking stateful dispatchers (e.g. round-robin
        # cursor or least-loaded counters) so rejected writes never mutate routing state.
        with self._generation_fence_lock:
            min_valid = self._min_valid_generation_by_sender.get(src_addr, 0)
            if src_generation < min_valid:
                emit_scheduler_trace(
                    "ch_put_fenced",
                    channel_name=self._group_name,
                    sender_addr=src_addr.get_name(),
                    sender_generation=src_generation,
                    min_valid_generation=min_valid,
                )
                raise StaleGenerationError(
                    f"Channel {self._group_name} rejected stale put from "
                    f"{src_addr.get_name()} (generation={src_generation} < "
                    f"min_valid={min_valid})."
                )
            consumer = self._dispatcher.route(item, key) if self._deals else None

        if consumer is None:
            self.create_queue(key, self.maxsize())
            queue = self._queue_map[key]
        else:
            queue = self._consumer_queue(key, consumer)

        def _try_insert() -> bool:
            with self._generation_fence_lock:
                min_valid = self._min_valid_generation_by_sender.get(src_addr, 0)
                if src_generation < min_valid:
                    emit_scheduler_trace(
                        "ch_put_fenced",
                        channel_name=self._group_name,
                        sender_addr=src_addr.get_name(),
                        sender_generation=src_generation,
                        min_valid_generation=min_valid,
                    )
                    raise StaleGenerationError(
                        f"Channel {self._group_name} rejected stale put from "
                        f"{src_addr.get_name()} (generation={src_generation} < "
                        f"min_valid={min_valid})."
                    )
                if nowait:
                    queue.put_nowait(weighted_item)
                else:
                    if queue.full():
                        return False
                    queue.put_nowait(weighted_item)
                if emit_accept:
                    emit_scheduler_trace(
                        "ch_put_accepted",
                        channel_name=self._group_name,
                        sender_addr=src_addr.get_name(),
                        sender_generation=src_generation,
                    )
                return True

        if nowait:
            _try_insert()
            return

        loop = asyncio.get_running_loop()
        tracked: list[tuple[int, asyncio.Future, asyncio.AbstractEventLoop]] = []

        def _register_waiter(fut: asyncio.Future) -> None:
            entry = (src_generation, fut, loop)
            with self._generation_fence_lock:
                min_valid = self._min_valid_generation_by_sender.get(src_addr, 0)
                if src_generation < min_valid:
                    emit_scheduler_trace(
                        "ch_put_fenced",
                        channel_name=self._group_name,
                        sender_addr=src_addr.get_name(),
                        sender_generation=src_generation,
                        min_valid_generation=min_valid,
                    )
                    if not fut.done():
                        fut.set_exception(
                            StaleGenerationError(
                                f"Channel {self._group_name} rejected stale put from "
                                f"{src_addr.get_name()} (generation={src_generation} < "
                                f"min_valid={min_valid})."
                            )
                        )
                    return
                self._inflight_put_enqueues.setdefault(src_addr, []).append(entry)
                tracked.append(entry)

        def _unregister_waiter(fut: asyncio.Future) -> None:
            del fut
            if not tracked:
                return
            entry = tracked.pop()
            with self._generation_fence_lock:
                entries = self._inflight_put_enqueues.get(src_addr)
                if entries is not None:
                    try:
                        entries.remove(entry)
                    except ValueError:
                        pass
                    if not entries:
                        self._inflight_put_enqueues.pop(src_addr, None)

        await queue.put_if_valid(
            _try_insert,
            register_waiter=_register_waiter,
            unregister_waiter=_unregister_waiter,
        )

    def _unrouted_queue(self, key: Any) -> PeekQueue | None:
        """Return the shared queue populated before consumer discovery."""
        queue = self._queue_map.get(key)
        return queue if queue is not None and not queue.empty() else None

    async def _take(self, key: Any, consumer: str, nowait: bool) -> WeightedItem:
        """Take one item for ``consumer``, stealing from a peer if allowed."""
        queue = self._queue_for_get(key, consumer)
        if self._deals and queue.empty():
            unrouted = self._unrouted_queue(key)
            if unrouted is not None:
                return unrouted.get_nowait()
        if nowait:
            return queue.get_nowait()
        if self._deals and queue.empty():
            depths = {
                name: peer.qsize()
                for name, peer in self._consumer_queues.get(key, {}).items()
            }
            donor = self._dispatcher.rebalance(key, consumer, depths)
            if donor is not None and donor in self._consumer_queues.get(key, {}):
                return self._consumer_queues[key][donor].get_nowait()
        return await queue.get()

    async def _mem_cleaner(self):
        """A background task that cleans up memory when triggered."""
        mem_util_after_clean = 1.0
        current_mem_util = 1.0
        mem_clean_threshold = ChannelWorker.MEM_CLEAN_THRESHOLD
        while True:
            await asyncio.sleep(ChannelWorker.MEM_CLEAN_PERIOD_SECONDS)
            if self.has_accelerator and Worker.torch_platform.is_initialized():
                memory_reserved = Worker.torch_platform.memory_reserved()
                memory_allocated = Worker.torch_platform.memory_allocated()
                current_mem_util = (
                    memory_allocated / memory_reserved if memory_reserved > 0 else 1.0
                )
                if current_mem_util < mem_clean_threshold:
                    gc.collect()
                    Worker.torch_platform.synchronize()
                    Worker.torch_platform.empty_cache()
                    memory_reserved = Worker.torch_platform.memory_reserved()
                    memory_allocated = Worker.torch_platform.memory_allocated()
                    mem_util_after_clean = (
                        memory_allocated / memory_reserved
                        if memory_reserved > 0
                        else 1.0
                    )
                    if mem_util_after_clean < mem_clean_threshold:
                        mem_clean_threshold = mem_util_after_clean
                        self.log_debug(
                            f"ChannelWorker memory cleaned but still below threshold. Updated MEM_CLEAN_THRESHOLD to {mem_clean_threshold:.2f}"
                        )
                    else:
                        mem_clean_threshold = ChannelWorker.MEM_CLEAN_THRESHOLD

                    self.log_debug(
                        f"ChannelWorker memory after cleanup {Worker.torch_platform.memory_allocated()}, {Worker.torch_platform.memory_reserved()}"
                    )

    def get_memory_usage(self) -> tuple[int, int]:
        """Get the current device memory usage of the ChannelWorker.

        Returns:
            Tuple[int, int]: A tuple containing the allocated and reserved memory in bytes.

        """
        if self.has_accelerator and Worker.torch_platform.is_initialized():
            allocated = Worker.torch_platform.memory_allocated()
            reserved = Worker.torch_platform.memory_reserved()
            return allocated, reserved
        return 0, 0

    def create_queue(self, key: Any, maxsize: int = 0):
        """Create a new queue in the channel. No effect if a queue with the same name already exists.

        Args:
            key (Any): The key of the queue to create.
            maxsize (int): The maximum size of the queue. Defaults to 0 (unbounded).

        """
        if key in self._queue_map:
            return
        self._queue_map[key] = PeekQueue(maxsize=maxsize)

    def qsize(self, key: Any = DEFAULT_KEY, consumer: str | None = None) -> int:
        """Get the size of the channel queue.

        Args:
            key (Any): The key to check the queue size for.
            consumer (str): Report only this consumer's share when the dispatcher
                deals. Defaults to the total outstanding across all consumers.

        """
        if consumer is not None:
            return self._consumer_queues.get(key, {}).get(consumer, PeekQueue()).qsize()
        total = self._queue_map[key].qsize() if key in self._queue_map else 0
        for queue in self._consumer_queues.get(key, {}).values():
            total += queue.qsize()
        return total

    def empty(self, key: Any = DEFAULT_KEY) -> bool:
        """Check if the channel queue is empty.

        Args:
            key (Any): The key to check the queue emptiness for.

        """
        return self.qsize(key) == 0

    def queued_summary(self) -> tuple[int, int]:
        """Sum queued elements and weights over every key.

        Covers both the shared queues and the per-consumer queues a dealing
        dispatcher fills. Reading weight off each :class:`WeightedItem`
        makes this the byte estimate of the queued data when producers put
        a size as the weight.
        """
        items = 0
        weight = 0
        for queue in self._queue_map.values():
            for weighted in queue.peek_all():
                items += 1
                weight += weighted.weight
        for queues in self._consumer_queues.values():
            for queue in queues.values():
                for weighted in queue.peek_all():
                    items += 1
                    weight += weighted.weight
        return items, weight

    def full(self, key: Any = DEFAULT_KEY) -> bool:
        """Check if the channel queue is full.

        Args:
            key (Any): The key to check the queue fullness for.

        """
        if key not in self._queue_map:
            return False
        return self._queue_map[key].full()

    def maxsize(self, key: Any = DEFAULT_KEY) -> int:
        """Get the maximum size of the channel queue.

        Args:
            key (Any): The key to check the maximum size for.

        """
        if key not in self._queue_map:
            return self._queue_map[DEFAULT_KEY].maxsize
        return self._queue_map[key].maxsize

    def auto_recovery(self) -> bool:
        """Return whether this channel uses owner-side actor auto-recovery."""
        return self._auto_recovery

    def _collect_if_valid(
        self,
        item: Any,
        key: Any,
        src_addr: Optional[WorkerAddress],
        src_generation: Optional[int],
    ) -> list[tuple[Any, Any]]:
        """Validate sender generation before invoking the collector, serialized with fence updates."""
        self._validate_sender_generation(src_addr, src_generation, accept=False)
        if src_addr is None or src_generation is None or src_generation <= 0:
            return list(iter_collected(self._collector, item, key))
        with self._generation_fence_lock:
            min_valid = self._min_valid_generation_by_sender.get(src_addr, 0)
            if src_generation < min_valid:
                emit_scheduler_trace(
                    "ch_put_fenced",
                    channel_name=self._group_name,
                    sender_addr=src_addr.get_name(),
                    sender_generation=src_generation,
                    min_valid_generation=min_valid,
                )
                raise StaleGenerationError(
                    f"Channel {self._group_name} rejected stale put from "
                    f"{src_addr.get_name()} (generation={src_generation} < "
                    f"min_valid={min_valid})."
                )
            collected = list(iter_collected(self._collector, item, key))
            if not collected:
                emit_scheduler_trace(
                    "ch_put_accepted",
                    channel_name=self._group_name,
                    sender_addr=src_addr.get_name(),
                    sender_generation=src_generation,
                )
            return collected

    async def put(
        self,
        src_addr: WorkerAddress,
        nowait: bool = False,
        src_generation: Optional[int] = None,
    ):
        """Put an item into the channel queue.

        Args:
            src_addr (WorkerAddress): The address of the source worker.
            When a key is given, the channel will put the item in the queue associated with that key.
            nowait (bool): If True, directly raise asyncio.QueueFull if the queue is full. Defaults to False.
            src_generation (Optional[int]): Monotonic slot generation of ``src_addr`` for zombie fencing.

        """
        self._validate_sender_generation(src_addr, src_generation, accept=False)
        tracked_entry: Optional[tuple[int, Any]] = None
        # Hold _comm_lock across fence re-check, async recv enqueue, and
        # _inflight_put_recvs registration so a concurrent fence_sender /
        # on_concerned_worker_death (which advances the fence before taking
        # _comm_lock and resets the group under _comm_lock) cannot leave a
        # stale-generation recv queued onto a replacement generation's link.
        fenced_post_recv: Optional[tuple[int, StaleGenerationError]] = None
        with self._comm_lock:
            if src_generation is not None and src_generation > 0:
                with self._generation_fence_lock:
                    min_valid = self._min_valid_generation_by_sender.get(src_addr, 0)
                    if src_generation < min_valid:
                        emit_scheduler_trace(
                            "ch_put_fenced",
                            channel_name=self._group_name,
                            sender_addr=src_addr.get_name(),
                            sender_generation=src_generation,
                            min_valid_generation=min_valid,
                        )
                        raise StaleGenerationError(
                            f"Channel {self._group_name} rejected stale put from "
                            f"{src_addr.get_name()} (generation={src_generation} < "
                            f"min_valid={min_valid})."
                        )
            recv_work = self.recv(
                src_addr.root_group_name, src_addr.rank_path, async_op=True
            )
            if src_generation is not None and src_generation > 0:
                fenced_min: Optional[int] = None
                with self._generation_fence_lock:
                    min_valid = self._min_valid_generation_by_sender.get(src_addr, 0)
                    if src_generation < min_valid:
                        fenced_min = min_valid
                    else:
                        tracked_entry = (src_generation, recv_work)
                        self._inflight_put_recvs.setdefault(src_addr, []).append(
                            tracked_entry
                        )
                if fenced_min is not None:
                    emit_scheduler_trace(
                        "ch_put_fenced",
                        channel_name=self._group_name,
                        sender_addr=src_addr.get_name(),
                        sender_generation=src_generation,
                        min_valid_generation=fenced_min,
                    )
                    err = StaleGenerationError(
                        f"Channel {self._group_name} rejected stale put from "
                        f"{src_addr.get_name()} (generation={src_generation} < "
                        f"min_valid={fenced_min})."
                    )
                    if not recv_work.done():
                        recv_work._fail_done(err)
                    fenced_post_recv = (fenced_min, err)
        if fenced_post_recv is not None:
            post_min, post_err = fenced_post_recv
            self._teardown_fenced_sender_groups(
                src_addr, post_min, force_local_reset=True
            )
            raise post_err
        try:
            item, (key, weight) = await recv_work.async_wait()
        except (StaleGenerationError, asyncio.CancelledError):
            raise
        except BaseException as exc:
            self.log_warning(f"Channel put recv from {src_addr} failed: {exc}")
            return
        finally:
            if tracked_entry is not None:
                with self._generation_fence_lock:
                    entries = self._inflight_put_recvs.get(src_addr)
                    if entries is not None:
                        try:
                            entries.remove(tracked_entry)
                        except ValueError:
                            pass
                        if not entries:
                            self._inflight_put_recvs.pop(src_addr, None)
        # Re-check after recv in case a death notification fenced src_addr mid-transfer,
        # validate before mutating any stateful collector, and enforce the fence atomically
        # on queue insertion (including across capacity waits).
        collected = self._collect_if_valid(item, key, src_addr, src_generation)
        for idx, (out_key, out_item) in enumerate(collected):
            await self._enqueue(
                out_key,
                out_item,
                weight,
                nowait=nowait,
                src_addr=src_addr,
                src_generation=src_generation,
                emit_accept=(idx == 0),
            )

    async def put_via_ray(
        self,
        item: Any,
        weight: int,
        key: Any = DEFAULT_KEY,
        nowait: bool = False,
        src_addr: Optional[WorkerAddress] = None,
        src_generation: Optional[int] = None,
    ):
        """Put an item into the channel queue via Ray's communication. Useful when there is no worker.

        Args:
            item (Any): The item to be put into the queue.
            weight (int): The weight of the item to be put into the queue.
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            When a key is given, the channel will put the item in the queue associated with that key.
            nowait (bool): If True, directly raise asyncio.QueueFull if the queue is full. Defaults to False.
            src_addr (Optional[WorkerAddress]): Optional sender address for generation fencing.
            src_generation (Optional[int]): Optional monotonic slot generation of ``src_addr``.

        """
        collected = self._collect_if_valid(item, key, src_addr, src_generation)
        for idx, (out_key, out_item) in enumerate(collected):
            await self._enqueue(
                out_key,
                out_item,
                weight,
                nowait=nowait,
                src_addr=src_addr,
                src_generation=src_generation,
                emit_accept=(idx == 0),
            )

    async def get(
        self,
        dst_addr: WorkerAddress,
        query_id: int,
        key: Any = DEFAULT_KEY,
        nowait: bool = False,
    ) -> Any:
        """Get an item from the channel queue.

        Args:
            dst_addr (WorkerAddress): The address of the destination worker.
            query_id (int): The ID of this get query.
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            When a key is given, the channel will look for the item in the queue associated with that key.
            nowait (bool): If True, directly raise asyncio.QueueEmpty if the queue is empty. Defaults to False.

        """
        consumer = dst_addr.get_name()
        if nowait:
            try:
                weighted_item: WeightedItem = await self._take(key, consumer, True)
            except asyncio.QueueEmpty:
                weighted_item = WeightedItem(weight=0, item=_QueueEmptySentinel())
        else:
            weighted_item: WeightedItem = await self._take(key, consumer, False)
        send_work = self.send(
            weighted_item.item,
            dst_addr.root_group_name,
            dst_addr.rank_path,
            async_op=True,
            piggyback_payload=query_id,
        )
        await send_work.async_wait()

    async def get_via_ray(self, key: Any = DEFAULT_KEY, nowait: bool = False) -> Any:
        """Get an item from the channel queue via Ray's communication. Useful when there is no worker.

        Args:
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            When a key is given, the channel will look for the item in the queue associated with that key.
            nowait (bool): If True, directly raise asyncio.QueueEmpty if the queue is empty. Defaults to False.

        """
        self.create_queue(key, self.maxsize())
        if nowait:
            weighted_item: WeightedItem = self._queue_map[key].get_nowait()
        else:
            weighted_item: WeightedItem = await self._queue_map[key].get()
        return weighted_item.item

    async def get_batch(
        self,
        dst_addr: WorkerAddress,
        query_id: int,
        target_weight: int,
        key: str = DEFAULT_KEY,
    ) -> list[Any]:
        """Get a batch of items from the channel queue based on the batch weight.

        Args:
            dst_addr (WorkerAddress): The address of the destination worker.
            query_id (int): The ID of this get query.
            target_weight (int): The target weight for the batch. The batch will contain items until the total weight reaches this value.
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            When a key is given, the channel will look for the item in the queue associated with that key.

        """
        queue = self._queue_for_get(key, dst_addr.get_name())
        batch = []
        current_weight = 0
        while True:
            next_item: WeightedItem = await queue.peek()
            if next_item is None or current_weight + next_item.weight > target_weight:
                break
            current_weight += next_item.weight
            item = await queue.get()
            batch.append(item.item)
            if current_weight >= target_weight:
                break

        send_work = self.send(
            batch,
            dst_addr.root_group_name,
            dst_addr.rank_path,
            async_op=True,
            piggyback_payload=query_id,
        )
        await send_work.async_wait()

    async def get_batch_via_ray(
        self, target_weight: int, key: Any = DEFAULT_KEY
    ) -> list[Any]:
        """Get a batch of items from the channel queue via Ray's communication based on the batch weight.

        Args:
            target_weight (int): The target weight for the batch. The batch will contain items until the total weight reaches this value.
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            When a key is given, the channel will look for the item in the queue associated with that key.

        """
        self.create_queue(key, self.maxsize())
        batch = []
        current_weight = 0
        while True:
            next_item: WeightedItem = await self._queue_map[key].peek()
            if next_item is None or current_weight + next_item.weight > target_weight:
                break
            current_weight += next_item.weight
            item = await self._queue_map[key].get()
            batch.append(item.item)
            if current_weight >= target_weight:
                break
        return batch

    def peek_all(self, key: Any = DEFAULT_KEY) -> list[Any]:
        """Get all items from the channel queue without removing them.

        Args:
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            When a key is given, the channel will look for the item in the queue associated with that key.

        Returns:
            List[Any]: A list of all items in the queue.

        """
        self.create_queue(key, self.maxsize())
        return self._queue_map[key].peek_all()

    def clear(self, key: Any = None):
        """Clear the channel queue for a specific key, or all queues if key is None.

        Args:
            key (Any): The key whose queue should be cleared. If None, every
                queue held by this channel worker is cleared.

        """
        if key is None:
            for queue in self._queue_map.values():
                _clear_queue(queue)
            for queues in self._consumer_queues.values():
                for queue in queues.values():
                    _clear_queue(queue)
        else:
            if key in self._queue_map:
                _clear_queue(self._queue_map[key])
            if key in self._consumer_queues:
                for queue in self._consumer_queues[key].values():
                    _clear_queue(queue)

    def remove_key(self, key: Any = DEFAULT_KEY) -> int:
        """Drop every queued item for ``key`` and delete the key's queues.

        Unlike a get, the dropped items never leave the worker, so large
        payloads are not pulled to the caller's node. A consumer blocked
        getting from ``key`` is not woken, so only remove keys no consumer
        will read. The default key cannot be removed: every other queue
        inherits its maxsize. The next put on ``key`` re-creates the queue.

        Args:
            key (Any): The key whose items and queues are dropped.

        Returns:
            int: The number of items that were dropped, across the shared
            queue and all per-consumer queues.

        """
        if key == DEFAULT_KEY:
            raise ValueError(
                f"Expected a key other than the default queue, got {key!r}"
            )
        dropped = self.qsize(key)
        self._queue_map.pop(key, None)
        self._consumer_queues.pop(key, None)
        return dropped

    def _resolve_replica_rank_for_node(self, src_node_rank: int) -> int:
        """Resolve the channel replica rank hosted on ``src_node_rank``."""
        if src_node_rank in self._node_rank_to_channel_rank:
            return self._node_rank_to_channel_rank[src_node_rank]
        if src_node_rank >= 0 and self._worker_manager is not None:
            for rank in self._worker_manager.get_group_ranks(self._group_name):
                info = self._worker_manager.get_worker_info(
                    WorkerAddress(self._group_name, rank)
                )
                if info is not None and info.alive:
                    self._node_rank_to_channel_rank[info.cluster_node_rank] = rank
            if src_node_rank in self._node_rank_to_channel_rank:
                return self._node_rank_to_channel_rank[src_node_rank]
        if not self._node_rank_to_channel_rank:
            return src_node_rank if 0 <= src_node_rank < self._world_size else 0
        return 0

    async def ensure_key_replica(self, key: Any, src_node_rank: int = -1) -> int:
        """Assign (or fetch) the replica rank that should host the given key.

        If the key is new, choose the replica placed on ``src_node_rank`` using
        the resolved node-to-replica mapping, falling back to rank 0 if no
        replica lives on that node.
        """
        default_rank = self._resolve_replica_rank_for_node(src_node_rank)
        return self._key_to_channel_rank.setdefault(key, default_rank)
