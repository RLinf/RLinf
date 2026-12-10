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

"""Asynchronous work handles and peer communication errors."""

import asyncio
import threading
import time
from concurrent.futures import Future as ConcurrentFuture
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence, overload

import torch.distributed as dist
from torch.futures import Future

if TYPE_CHECKING:
    import ray
    import ray.actor


class PeerCommunicationError(RuntimeError):
    """A connection direction failed earlier, so its later operations do not run."""


class AsyncWork:
    """Base class for asynchronous work."""

    @staticmethod
    async def _await_torch_future(future: Future) -> None:
        """Wait for a torch Future without occupying an executor thread."""
        if future.done():
            return
        loop = asyncio.get_running_loop()
        waiter = loop.create_future()

        def _wake(_fut: Future) -> None:
            try:
                loop.call_soon_threadsafe(
                    lambda: waiter.done() or waiter.set_result(None)
                )
            except RuntimeError:
                pass

        future.add_done_callback(_wake)
        await waiter

    @overload
    async def async_wait(self) -> Any:
        raise NotImplementedError("AsyncWork must implement async_wait method")

    @overload
    def wait(self) -> Any:
        raise NotImplementedError("AsyncWork must implement wait method")

    @overload
    def then(self, func: Callable, *args, **kwargs) -> "AsyncFuncWork":
        raise NotImplementedError("AsyncWork must implement then method")

    @overload
    def done(self):
        raise NotImplementedError("AsyncWork must implement done method")

    @overload
    def get_next_work(self) -> "Optional[AsyncWork]":
        raise NotImplementedError("AsyncWork must implement get_next_work method")

    def get_last_work(self) -> "AsyncWork":
        """Get the last AsyncWork chained to this one."""
        cur_work = self
        while True:
            next_work = cur_work.get_next_work()
            if next_work is None:
                return cur_work
            cur_work = next_work


class AsyncFuncWork(AsyncWork):
    """Async work class for chaining callback functions."""

    def __init__(
        self,
        func: Callable,
        *args,
        pass_self: bool = False,
        **kwargs,
    ):
        """Initialize the AsyncFuncWork with a function and its arguments."""
        self._func = func
        self._args = args
        self._kwargs = kwargs
        self._pass_self = pass_self
        self._done = Future()
        self._result = None
        self._next_work = None
        self._cuda_event = None
        self._exec_time = None
        self._perf_time = None

    @property
    def time(self) -> float:
        """Get the performance time of the function."""
        if self._perf_time is not None:
            return self._perf_time
        return self._exec_time

    def add_perf_time(self, perf_time: float):
        """Accumulate ``perf_time`` into the work's payload-transfer time."""
        if self._perf_time is None:
            self._perf_time = perf_time
        else:
            self._perf_time += perf_time

    def __call__(self, future: Future):
        """Execute the function and record its outcome on the done future."""
        start = time.perf_counter()
        if future is not None:
            try:
                future.wait()
            except Exception as exc:
                self._exec_time = time.perf_counter() - start
                self._done.set_exception(exc)
                return
        try:
            if self._pass_self:
                self._result = self._func(self, *self._args, **self._kwargs)
            else:
                self._result = self._func(*self._args, **self._kwargs)
        except Exception as exc:
            self._exec_time = time.perf_counter() - start
            self._done.set_exception(exc)
            return
        self._exec_time = time.perf_counter() - start
        import sys

        worker_mod = sys.modules.get("rlinf.scheduler.worker.worker")
        if worker_mod is not None:
            worker_cls = worker_mod.Worker
            if (
                worker_cls.current_worker is not None
                and worker_cls.current_worker.has_accelerator
                and worker_cls.torch_platform.is_initialized()
            ):
                self._cuda_event = worker_cls.torch_platform.Event()
                self._cuda_event.record()
        if isinstance(self._result, AsyncWork):
            last_work_in_chain = self._result.get_last_work()
            last_work_in_chain.add_done_callback(
                lambda _: self._complete_after_chain(last_work_in_chain)
            )
        else:
            self._done.set_result(True)

    def _complete_after_chain(self, last_work: "AsyncWork") -> None:
        try:
            last_work.wait()
        except Exception as exc:
            self._done.set_exception(exc)
        else:
            self._done.set_result(True)

    def then(self, func: Callable, *args, **kwargs) -> "AsyncFuncWork":
        """Register a callback to run after this work succeeds."""
        next_work = AsyncFuncWork(func, *args, **kwargs)
        self._next_work = next_work
        self._done.then(next_work)
        return next_work

    def add_done_callback(self, func: Callable[[Future], None]) -> None:
        """Call ``func`` when this work completes, whether it succeeded or failed."""
        self._done.add_done_callback(func)

    async def async_wait(self):
        """Async wait for the work to complete."""
        if not self._done.done():
            await AsyncWork._await_torch_future(self._done)
        self._done.wait()
        if self._cuda_event is not None:
            self._cuda_event.wait()
        result = self._result
        if isinstance(result, AsyncWork):
            return result.wait()
        return result

    def wait(self):
        """Wait for the work to complete."""
        self._done.wait()
        if self._cuda_event is not None:
            self._cuda_event.wait()
        result = self._result
        if isinstance(result, AsyncWork):
            return result.wait()
        return result

    def done(self):
        """Query the completion state of the work."""
        return self._done.done()

    def get_next_work(self):
        """Get the next AsyncWork chained to this one."""
        return self._next_work


class AsyncCollWork(AsyncWork):
    """Wrapper for ``dist.Work`` / ``SocketDistWork`` handles."""

    def __init__(self, works: list[dist.Work] | dist.Work):
        """Initialize AsyncCollWork with one or more underlying work handles."""
        super().__init__()
        if not isinstance(works, list):
            works = [works]
        self._works = works
        self._next_work = None
        self._futures = [work.get_future() for work in works]

    async def async_wait(self):
        """Async wait for the work to complete."""
        await asyncio.get_event_loop().run_in_executor(None, self.wait)

    def wait(self):
        """Wait for the work to complete."""
        for work in self._works:
            work.wait()

    def then(self, func: Callable, *args, **kwargs) -> "AsyncFuncWork":
        """Register a callback to run after this work succeeds."""
        assert len(self._works) == 1, "then() does not support multiple works"
        next_work = AsyncFuncWork(func, *args, **kwargs)
        self._next_work = next_work
        self._futures[0].then(next_work)
        return next_work

    def add_done_callback(self, func: Callable[[Future], None]) -> None:
        """Call ``func`` when this work completes, whether it succeeded or failed."""
        assert len(self._works) == 1, (
            "add_done_callback() does not support multiple works"
        )
        self._futures[0].add_done_callback(func)

    def get_next_work(self):
        """Get the next AsyncWork chained to this one."""
        return self._next_work

    def done(self):
        """Query the completion state of the work."""
        return all(future.done() for future in self._futures)

    def __add__(self, other: "AsyncCollWork") -> "AsyncCollWork":
        """Combine two AsyncCollWork objects."""
        if other is None:
            return self
        return AsyncCollWork(self._works + other._works)


class AsyncChannelWork(AsyncWork):
    """Asynchronous work for channel operations."""

    lock: threading.RLock = threading.RLock()
    last_future_per_key: dict[str, Future] = {}

    def __init__(
        self,
        channel_name: str,
        channel_key: str,
        channel_actor: "ray.actor.ActorHandle",
        method: str,
        *args,
        **kwargs,
    ):
        """Initialize AsyncChannelWork for an ordered remote channel call."""
        self._channel_key = f"{channel_name}:{channel_key}"
        self._channel_actor = channel_actor
        self._method = method
        self._args = args
        self._kwargs = kwargs
        self._future = Future()

        with AsyncChannelWork.lock:
            last_fut = AsyncChannelWork.last_future_per_key.get(self._channel_key)
            AsyncChannelWork.last_future_per_key[self._channel_key] = self._future
            if last_fut is None:
                self._execute()
            else:
                last_fut.then(lambda _: self._execute())

    def _execute(self):
        method = getattr(self._channel_actor, self._method)
        future: ConcurrentFuture = method.remote(*self._args, **self._kwargs).future()
        future.add_done_callback(self._complete)

    def _complete(self, future: ConcurrentFuture) -> None:
        with AsyncChannelWork.lock:
            if not self._future.done():
                try:
                    result = future.result()
                except Exception as exc:
                    self._future.set_exception(exc)
                else:
                    self._future.set_result(result)
            if (
                AsyncChannelWork.last_future_per_key.get(self._channel_key)
                is self._future
            ):
                del AsyncChannelWork.last_future_per_key[self._channel_key]

    def fail(self, exc: Exception) -> None:
        """Fail this work with ``exc`` while its future is still pending."""
        with AsyncChannelWork.lock:
            if not self._future.done():
                self._future.set_exception(exc)
            if (
                AsyncChannelWork.last_future_per_key.get(self._channel_key)
                is self._future
            ):
                del AsyncChannelWork.last_future_per_key[self._channel_key]

    async def async_wait(self):
        """Async wait for the work to complete."""
        if not self._future.done():
            await AsyncWork._await_torch_future(self._future)
        return self._future.value()

    def wait(self):
        """Wait for the work to complete."""
        self._future.wait()
        return self._future.value()

    def done(self):
        """Query the completion state of the work."""
        return self._future.done()


class AsyncChannelCommWork(AsyncWork):
    """Asynchronous work for out-of-order channel payload receives."""

    channel_data_store: dict[tuple[str, int], dict[int, Future]] = {}
    failed_peers: dict[tuple[str, int], Exception] = {}
    store_lock = threading.Lock()

    @classmethod
    def get_peer_failure(cls, peer: tuple[str, int]) -> Optional[Exception]:
        """Return the recorded failure for ``peer``, or ``None`` if healthy."""
        with cls.store_lock:
            return cls.failed_peers.get(peer)

    @classmethod
    def failed(
        cls,
        exc: Exception,
        peer: tuple[str, int],
        query_id: int = 0,
        channel_actor: Optional["ray.actor.ActorHandle"] = None,
    ) -> "AsyncChannelCommWork":
        """Build an already-failed work without issuing a remote call or recv."""
        work = cls.__new__(cls)
        work._async_comm_work = None
        work._query_id = query_id
        work._channel_actor = channel_actor
        work._peer = peer
        work._data_future = Future()
        work._data_future.set_exception(exc)
        return work

    def __init__(
        self,
        async_comm_work: AsyncWork,
        query_id: int,
        channel_actor: "ray.actor.ActorHandle",
        peer: tuple[str, int],
        call_future: Optional[ConcurrentFuture] = None,
    ):
        """Associate a pending channel recv with its ``query_id``."""
        self._async_comm_work = async_comm_work
        self._query_id = query_id
        self._channel_actor = channel_actor
        self._peer = peer
        with AsyncChannelCommWork.store_lock:
            prior_exc = AsyncChannelCommWork.failed_peers.get(peer)
            if prior_exc is not None:
                self._data_future = Future()
                self._data_future.set_exception(prior_exc)
            else:
                self._data_future = AsyncChannelCommWork.channel_data_store.setdefault(
                    peer, {}
                ).setdefault(query_id, Future())
        self._async_comm_work.add_done_callback(lambda _: self._store_channel_data())
        if call_future is not None:
            call_future.add_done_callback(self._on_call_done)

    def _fail_peer(self, exc: Exception) -> None:
        with AsyncChannelCommWork.store_lock:
            pending = AsyncChannelCommWork.channel_data_store.pop(self._peer, {})
            for future in pending.values():
                if not future.done():
                    future.set_exception(exc)
            if not self._data_future.done():
                self._data_future.set_exception(exc)
            AsyncChannelCommWork.failed_peers.setdefault(self._peer, exc)

    def _on_call_done(self, future: ConcurrentFuture) -> None:
        try:
            future.result()
        except Exception as exc:
            self._fail_peer(exc)

    def _store_channel_data(self):
        try:
            data, query_id = self._async_comm_work.wait()
        except Exception as exc:
            self._fail_peer(exc)
            return
        with AsyncChannelCommWork.store_lock:
            if self._peer in AsyncChannelCommWork.failed_peers:
                return
            data_future = AsyncChannelCommWork.channel_data_store.setdefault(
                self._peer, {}
            ).setdefault(query_id, Future())
            if not data_future.done():
                data_future.set_result(data)

    async def async_wait(self):
        """Async wait for the work to complete."""
        if not self._data_future.done():
            await AsyncWork._await_torch_future(self._data_future)
        with AsyncChannelCommWork.store_lock:
            AsyncChannelCommWork.channel_data_store.get(self._peer, {}).pop(
                self._query_id, None
            )
        return self._data_future.value()

    def wait(self):
        """Wait for the work to complete."""
        self._data_future.wait()
        with AsyncChannelCommWork.store_lock:
            AsyncChannelCommWork.channel_data_store.get(self._peer, {}).pop(
                self._query_id, None
            )
        return self._data_future.value()

    def done(self):
        """Query the completion state of the work."""
        return self._data_future.done()


class AsyncRayWork(AsyncWork):
    """Asynchronous work wrapping a Ray ``ObjectRef``."""

    def __init__(self, ray_object: "ray.ObjectRef"):
        """Initialize AsyncRayWork."""
        self._ray_object = ray_object

    async def async_wait(self):
        """Async wait for the work to complete."""
        return await self._ray_object

    def wait(self):
        """Wait for the work to complete."""
        import ray

        return ray.get(self._ray_object)


class AsyncRouteWork(AsyncWork):
    """Aggregate multiple async channel operations into one routed result."""

    def __init__(
        self,
        works: Sequence[AsyncWork],
        finalize_fn: Callable[[list[Any]], Any],
    ):
        """Initialize an async routed work handle."""
        self._works = list(works)
        self._finalize_fn = finalize_fn
        self._result: Any = None
        self._has_result = False

    async def async_wait(self):
        """Wait asynchronously for all routed works and return the finalized result."""
        if self._has_result:
            return self._result
        results = [await work.async_wait() for work in self._works]
        self._result = self._finalize_fn(results)
        self._has_result = True
        return self._result

    def wait(self):
        """Wait synchronously for all routed works and return the finalized result."""
        if self._has_result:
            return self._result
        results = [work.wait() for work in self._works]
        self._result = self._finalize_fn(results)
        self._has_result = True
        return self._result

    def then(self, func: Callable, *args, **kwargs):
        """Register a chained callback (unsupported on routed aggregates)."""
        raise NotImplementedError("AsyncRouteWork does not support chained callbacks.")

    def done(self):
        """Return whether all routed works have completed."""
        if self._has_result:
            return True
        return all(work.done() for work in self._works)

    def get_next_work(self):
        """Return the next pending work if supported."""
        return None
