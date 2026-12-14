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
import itertools
import threading
import time
import traceback
from concurrent.futures import Future as ConcurrentFuture
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional, Sequence, overload

import ray.actor
import torch.distributed as dist
from torch.futures import Future

from ..trace import emit_scheduler_trace
from ..worker import Worker


class AsyncWorkRetryInterrupted(RuntimeError):
    """Raised when retryable async work is interrupted for external replay."""


def _clear_exception_frames(exc: BaseException) -> None:
    """Drop frame locals from an exception chain before storing it on a C++ Future.

    ``torch.futures.Future`` does not participate in Python's cyclic GC, so a
    traceback stored inside it pins every frame local on the failing call stack
    (including ``ProcessGroupGloo`` sockets and tensors) for the process lifetime.
    """
    seen: set[int] = set()
    stack: list[BaseException | None] = [exc]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        tb = cur.__traceback__
        while tb is not None:
            try:
                tb.tb_frame.clear()
                break
            except RuntimeError:
                tb = tb.tb_next
        cur.__traceback__ = tb
        if tb is not None:
            traceback.clear_frames(tb)
        stack.append(cur.__cause__)
        stack.append(cur.__context__)


async def _await_torch_future(future: Future) -> None:
    """Wait for a torch Future without occupying an executor thread.

    A run_in_executor(None, future.wait) submission parks one default-executor
    thread per pending wait, so more concurrent waits than pool threads
    serialize even when their futures are already done.
    """
    if future.done():
        return
    loop = asyncio.get_running_loop()
    waiter = loop.create_future()

    def _wake(_fut: Future) -> None:
        # Runs in the thread completing the future. The loop may already be
        # closed at shutdown; nobody is waiting then.
        try:
            loop.call_soon_threadsafe(lambda: waiter.done() or waiter.set_result(None))
        except RuntimeError:
            pass

    future.add_done_callback(_wake)
    await waiter


class PeerCommunicationError(RuntimeError):
    """A collective direction failed earlier, so its later operations do not run.

    One direction of a collective group (send or recv) has one failure state,
    shared by every pool queue of that direction: the exception of the first
    operation that failed there. Every later operation of that direction
    raises this error, chained to that first exception, instead of running.
    The data stream of a failed direction may have lost messages, so later
    receives on it cannot be trusted either.
    """


class AsyncWork:
    """Base class for asynchronous work."""

    @overload
    async def async_wait(self) -> Any:
        raise NotImplementedError("AsyncWork must implement async_wait method")

    @overload
    def wait(self) -> Any:
        raise NotImplementedError("AsyncWork must implement wait method")

    @overload
    def then(self, func: Callable, *args, **kwargs) -> "AsyncFuncWork":
        raise NotImplementedError("AsyncWork must implement wait method")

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
    """Async work class for chaining callback function."""

    def __init__(
        self,
        func: Callable,
        *args,
        should_retry: bool = False,
        retry_exception: type[Exception] | tuple[type[Exception], ...] | None = None,
        retry_msg: Optional[str] = None,
        retry_time: float = 0.01,
        retry_warn_interval: Optional[float] = None,
        should_abort_retry: Optional[Callable[[], bool]] = None,
        on_retry: Optional[Callable[[Exception, int], None]] = None,
        pass_self: bool = False,
        **kwargs,
    ):
        """Initialize the AsyncFuncWork with a function and its arguments.

        Args:
            func (Callable): The function to call when the work is completed.
            *args: Positional arguments to pass to the function.
            should_retry (bool): Whether to retry after a failure.
            retry_exception (type[Exception] | tuple[type[Exception], ...] | None):
                Exception type(s) that should trigger retries. If None, retries
                on any caught exception.
            retry_msg (Optional[str]): Warning message to emit while retrying.
            retry_time (float): Sleep time between retries in seconds.
            retry_warn_interval (Optional[float]): Warning interval in seconds
                while retrying. If None, only the first retry warning is emitted.
            should_abort_retry (Optional[Callable[[], bool]]): Callback checked
                between retry attempts. When it returns True, retrying stops and
                the work is handed back to the caller for replay.
            on_retry (Optional[Callable[[Exception, int], None]]): Called on
                each retry with ``(error, retry_count)``; exceptions swallowed.
            pass_self (bool): If True, ``self`` (this AsyncFuncWork instance) is
                prepended to ``func``'s positional arguments at call time. Use
                this when the wrapped function needs to attribute timing or
                other side effects back to this work without going through a
                global / thread-local.
            **kwargs: Keyword arguments to pass to the function.

        """
        self._func = func
        self._args = args
        self._kwargs = kwargs
        self._should_retry = should_retry
        self._retry_exception = retry_exception
        self._retry_msg = retry_msg
        self._retry_time = retry_time
        self._retry_warn_interval = retry_warn_interval
        self._should_abort_retry = should_abort_retry
        self._on_retry = on_retry
        self._pass_self = pass_self
        self._done = Future()
        self._settle_lock = threading.Lock()
        self._settled = False
        self._result = None
        self._next_work = None
        self._cuda_event = None
        self._exec_time = None  # Time spent in the function execution
        self._perf_time = None  # Time set externally

    @property
    def time(self) -> float:
        """Get the performance time of the function."""
        if self._perf_time is not None:
            return self._perf_time
        else:
            return self._exec_time

    def add_perf_time(self, perf_time: float):
        """Accumulate ``perf_time`` into the work's payload-transfer time.

        Used by collective payload-tracking helpers that may fire multiple times
        per work (e.g. dataclass sends that ship a tensor list and a skeleton).
        """
        if self._perf_time is None:
            self._perf_time = perf_time
        else:
            self._perf_time += perf_time

    def __call__(self, future: Future):
        """Execute the function and set the done flag.

        No exception except :class:`AsyncWorkRetryInterrupted` may escape this
        call: the work queue thread calls it, and an exception that leaves it
        ends the thread, so this work and every later work on the same queue
        would stay pending forever. A failure is set on the done future instead.
        """
        start = time.perf_counter()
        if future is not None:
            # A work chained with then() is called with the previous step's
            # done future; when that step failed, this one has no input to
            # work on.
            try:
                future.wait()
            except Exception as exc:
                self._exec_time = time.perf_counter() - start
                self._fail_done(exc)
                return
        if self._should_retry:
            try:
                self._run_with_retry()
            except AsyncWorkRetryInterrupted:
                raise
            except Exception as exc:
                self._exec_time = time.perf_counter() - start
                self._fail_done(exc)
            return

        try:
            self._execute_once()
        except Exception as exc:
            self._exec_time = time.perf_counter() - start
            self._fail_done(exc)
            return
        if isinstance(self._result, AsyncWork):
            # If the result is another AsyncWork, find the last work in the
            # chain and complete only after all of them are done; an error
            # anywhere in the chain reaches this work's waiter.
            last_work_in_chain = self._result.get_last_work()
            last_work_in_chain.add_done_callback(
                lambda _: self._complete_after_chain(last_work_in_chain)
            )
        else:
            self._complete_done()

    def _complete_done(self) -> bool:
        """Mark ``_done`` succeeded exactly once across concurrent settlers."""
        with self._settle_lock:
            if self._settled:
                return False
            self._settled = True
        self._done.set_result(True)
        return True

    def _fail_done(self, exc: Exception) -> bool:
        """Record a terminal exception on ``_done`` exactly once without pinning frame locals."""
        _clear_exception_frames(exc)
        with self._settle_lock:
            if self._settled:
                return False
            self._settled = True
            self._func = None
            self._args = ()
            self._kwargs = {}
        self._done.set_exception(exc)
        return True

    def _complete_after_chain(self, last_work: "AsyncWork") -> None:
        """Complete this work once the AsyncWork it returned has finished.

        Registered with add_done_callback, so it also runs when the chain
        failed and passes that failure on to this work's waiters.
        """
        try:
            last_work.wait()
        except Exception as exc:
            self._fail_done(exc)
        else:
            self._complete_done()

    def then(self, func: Callable, *args, **kwargs) -> "AsyncFuncWork":
        """Set a callback function to be called when the work is completed.

        A work chained with then() does not run its function when the work
        before it failed; it passes the exception on.

        Args:
            func (Callable): The function to call when the work is completed. Currently doesn't support return values.
            *args: Positional arguments to pass to the function.
            **kwargs: Keyword arguments to pass to the function.

        """
        # NOTE: If the _done flag is already set, the next work will be executed in the current thread
        # Do not make any assumptions about which thread the next work will be executed
        next_work = AsyncFuncWork(func, *args, **kwargs)
        self._next_work = next_work
        self._done.then(next_work)
        return next_work

    def _should_retry_on(self, error: Exception) -> bool:
        """Return whether the work should retry after the given error."""
        if not self._should_retry:
            return False
        if self._retry_exception is not None and not isinstance(
            error, self._retry_exception
        ):
            return False
        if callable(self._should_retry):
            return bool(self._should_retry(error))
        return True

    def _reset_for_retry(self) -> None:
        """Reset transient state so the work can be executed again."""
        self._result = None
        self._cuda_event = None

    def _execute_once(self) -> Any:
        """Execute the work function once."""
        with self._settle_lock:
            if self._settled or self._func is None:
                return None
            func = self._func
            args = self._args
            kwargs = self._kwargs
        start = time.perf_counter()
        if self._pass_self:
            self._result = func(self, *args, **kwargs)
        else:
            self._result = func(*args, **kwargs)
        self._exec_time = time.perf_counter() - start
        if (
            Worker.current_worker is not None
            and Worker.current_worker.has_accelerator
            and Worker.torch_platform.is_initialized()
        ):
            self._cuda_event = Worker.torch_platform.Event()
            self._cuda_event.record()
        return self._result

    def _run_with_retry(self) -> None:
        """Execute retryable work until completion or a non-retryable failure."""
        retry_count = 0
        start_time = time.monotonic()
        retry_warn_interval = self._retry_warn_interval
        next_warn_after_s = retry_warn_interval
        while True:
            if self._settled:
                return
            try:
                result = self._execute_once()
                if self._settled:
                    return
                if isinstance(result, AsyncWork):
                    result = result.wait()
                self._complete_done()
                return
            except Exception as error:
                if self._settled:
                    return
                if not self._should_retry_on(error):
                    raise

                retry_count += 1
                elapsed_s = time.monotonic() - start_time
                retry_logger = Worker.logger
                if retry_count == 1 or (
                    next_warn_after_s is not None and elapsed_s >= next_warn_after_s
                ):
                    retry_msg = self._retry_msg or (
                        f"Async work failed with error {error}; retrying."
                    )
                    retry_logger.warning(
                        f"{retry_msg}: {error} ({retry_count} retries over {elapsed_s:.2f}s)."
                    )
                    while (
                        next_warn_after_s is not None and elapsed_s >= next_warn_after_s
                    ):
                        next_warn_after_s += retry_warn_interval

                self._reset_for_retry()
                if self._on_retry is not None:
                    try:
                        self._on_retry(error, retry_count)
                    except Exception:
                        # Recovery hooks must not block the retry loop.
                        pass
                if self._should_abort_retry is not None and self._should_abort_retry():
                    raise AsyncWorkRetryInterrupted() from error
                time.sleep(self._retry_time)

    def add_done_callback(self, func: Callable[[Future], None]) -> None:
        """Call ``func`` when this work completes, whether it succeeded or failed.

        Unlike :meth:`then`, the callback also runs after a failure, so it can
        pass the error on. It is called with this work's done future; calling
        ``wait()`` on that future raises the work's exception. It runs in the
        thread that completes the work.
        """
        self._done.add_done_callback(func)

    async def async_wait(self):
        """Async wait for the work to complete.

        Returns:
            Any: The result of the work if applicable, otherwise None.

        """
        if not self._done.done():
            await _await_torch_future(self._done)
        # Waiting above does not read the future; this raises when the work
        # failed, as wait() does.
        self._done.wait()
        if self._cuda_event is not None:
            self._cuda_event.wait()
        result = self._result
        if isinstance(result, AsyncWork):
            # If the result is another AsyncWork, wait for it to complete
            return result.wait()
        return result

    def wait(self):
        """Wait for the work to complete.

        Returns:
            Any: The result of the work if applicable, otherwise None.

        """
        self._done.wait()
        if self._cuda_event is not None:
            self._cuda_event.wait()
        result = self._result
        if isinstance(result, AsyncWork):
            # If the result is another AsyncWork, wait for it to complete
            return result.wait()
        return result

    def done(self):
        """Query the completion state of the work."""
        return self._done.done()

    def get_next_work(self):
        """Get the next AsyncWork chained to this one."""
        return self._next_work


class AsyncCollWork(AsyncWork):
    """Wrapper for dist.Work to allow asyncio-like awaitables."""

    def __init__(
        self,
        works: list[dist.Work] | dist.Work,
        mc_group: Any = None,
        sync_device: Any = None,
    ):
        """Initialize the AsyncCollWork with a list of dist.Work objects.

        Args:
            works (List[dist.Work]): The list of dist.Work objects to wrap.
            mc_group (Any): Optional owning MultiChannelProcessGroup used to
                detect out-of-band aborts after ``work.wait()``.
            sync_device (Any): Optional accelerator device whose current stream
                must be synchronized in ``wait()`` before checking abort state.

        """
        super().__init__()
        if not isinstance(works, list):
            works = [works]
        self._works = works
        self._mc_group = mc_group
        self._sync_device = sync_device
        self._next_work = None
        self._futures = [work.get_future() for work in works]

    async def async_wait(self):
        """Async wait for the work to complete."""
        # Keep the executor wait: NCCL work.wait() only synchronizes the
        # current stream with the work's completion, which is not equivalent
        # to the completion of work.get_future().
        await asyncio.get_event_loop().run_in_executor(None, self.wait)

    def wait(self):
        """Wait for the work to complete."""
        from .multi_channel_pg import MCProcessGroupError

        try:
            for work in self._works:
                work.wait()
            if self._sync_device is not None:
                Worker.torch_platform.current_stream(self._sync_device).synchronize()
        except MCProcessGroupError:
            raise
        except Exception as error:
            if self._mc_group is not None:
                self._mc_group.abort(reason=f"async collective failed: {error}")
            raise MCProcessGroupError(
                f"Async collective work failed: {error}"
            ) from error
        if self._mc_group is not None and self._mc_group.is_aborted:
            raise MCProcessGroupError(
                f"Async collective work aborted: {self._mc_group.abort_reason or 'peer dead'}"
            )

    def then(self, func: Callable, *args, **kwargs) -> "AsyncFuncWork":
        """Set a callback function to be called when the work is completed.

        Enforces the same stream sync, abort check, and ``MCProcessGroupError``
        wrapping as :meth:`wait` before invoking ``func``.

        Args:
            func (Callable): The function to call when the work is completed. Currently doesn't support return values.
            *args: Positional arguments to pass to the function.
            **kwargs: Keyword arguments to pass to the function.

        """
        assert len(self._works) == 1, "then() does not support multiple works"
        coll_future = self._futures[0]

        def _run_after_coll(*f_args, **f_kwargs):
            from .multi_channel_pg import MCProcessGroupError

            try:
                coll_future.wait()
                self.wait()
            except MCProcessGroupError:
                raise
            except Exception as error:
                if self._mc_group is not None:
                    self._mc_group.abort(reason=f"async collective failed: {error}")
                raise MCProcessGroupError(
                    f"Async collective work failed: {error}"
                ) from error
            return func(*f_args, **f_kwargs)

        next_work = AsyncFuncWork(_run_after_coll, *args, **kwargs)
        self._next_work = next_work
        coll_future.add_done_callback(lambda _fut: next_work(None))
        return next_work

    def add_done_callback(self, func: Callable[[Future], None]) -> None:
        """Call ``func`` when this work completes, whether it succeeded or failed.

        Unlike :meth:`then`, the callback also runs after a failure, so it can
        pass the error on. It is called with the future of its collective;
        calling ``wait()`` on that future raises the work's exception. It runs
        in the thread that completes the work.
        """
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

    def __add__(self, other: Optional["AsyncCollWork"]) -> "AsyncCollWork":
        """Combine two AsyncCollWork objects."""
        if other is None:
            return self
        return AsyncCollWork(self._works + other._works)


class AsyncChannelWork(AsyncWork):
    """Asynchronous work for channel operations."""

    # Global thread lock, reentrant: a remote call that has already finished
    # runs _complete in the thread that registers it, which may hold this lock.
    lock: threading.RLock = threading.RLock()
    # Last future per key in execution loop
    last_future_per_key: dict[str, Future] = {}

    # Separate executors for error/recovery retries (which can block waiting for
    # actor recreation) and chained ordered _execute callbacks (which run off
    # Ray's IO thread so on_execute hooks never deadlock on ray.get()). Keeping
    # them separate prevents a dead recovering channel from starving healthy ones.
    _retry_executor: Optional[ThreadPoolExecutor] = None
    _chain_executor: Optional[ThreadPoolExecutor] = None
    _retry_executor_lock: threading.Lock = threading.Lock()
    _work_id_counter = itertools.count(1)

    @classmethod
    def _get_retry_executor(cls) -> ThreadPoolExecutor:
        with cls._retry_executor_lock:
            if cls._retry_executor is None:
                cls._retry_executor = ThreadPoolExecutor(
                    max_workers=4,
                    thread_name_prefix="channel-retry",
                )
            return cls._retry_executor

    @classmethod
    def _get_chain_executor(cls) -> ThreadPoolExecutor:
        with cls._retry_executor_lock:
            if cls._chain_executor is None:
                cls._chain_executor = ThreadPoolExecutor(
                    max_workers=4,
                    thread_name_prefix="channel-chain",
                )
            return cls._chain_executor

    def __init__(
        self,
        channel_name: str,
        channel_key: str,
        channel_actor: ray.actor.ActorHandle,
        method: str,
        *args,
        channel_actor_getter: Optional[Callable[[], ray.actor.ActorHandle]] = None,
        on_execute: Optional[Callable[["AsyncChannelWork"], None]] = None,
        retry_interval_s: float = 1.0,
        ordered: bool = True,
        **kwargs,
    ):
        """Initialize the AsyncChannelWork.

        Args:
            channel_name (str): The name of the channel.
            channel_key (str): The key for the channel.
            channel_actor (ray.actor.ActorHandle): The actor handle for the channel.
            method (str): The method to call on the channel actor.
            *args: Positional arguments to pass to the method.
            channel_actor_getter: Waits for a refreshed actor after owner-side recovery.
            on_execute: Optional hook invoked with this work right after each
                RPC submission (both initial execution and recovery retry).
            retry_interval_s: Sleep before refreshing a failed actor handle.
            ordered: Whether to serialize this operation per ``channel_key``.
            **kwargs: Keyword arguments to pass to the method.
        """
        self._channel_key = f"{channel_name}:{channel_key}"
        self._work_id = f"ch-{next(AsyncChannelWork._work_id_counter)}"
        self._channel_actor = channel_actor
        self._channel_actor_getter = channel_actor_getter
        self._on_execute = on_execute
        self._retry_interval_s = retry_interval_s
        self._ordered = ordered
        self._method = method
        self._args = args
        self._kwargs = kwargs
        self._future = Future()
        self._settled: bool = False
        self._cancel_event = threading.Event()
        self._next_work = None
        self._prev_future: Optional[Future] = None
        self._pending_failure: Optional[Exception] = None
        self._pending_cancel: bool = False

        if self._ordered:
            # Enqueue the operation under the global key lock, then kick off or
            # chain execution outside the lock so callbacks never run locked.
            with AsyncChannelWork.lock:
                emit_scheduler_trace(
                    "ch_work_enqueue",
                    channel_key=self._channel_key,
                    work_id=self._work_id,
                    ordered=True,
                )
                last_fut = AsyncChannelWork.last_future_per_key.get(self._channel_key)
                self._prev_future = last_fut
                AsyncChannelWork.last_future_per_key[self._channel_key] = self._future
            if last_fut is None:
                self._execute()
            elif self._on_execute is not None:
                # Chained callbacks may run on Ray's IO thread where an
                # on_execute hook that initializes a collective group must not
                # block on ray.get().
                last_fut.then(
                    lambda _: self._get_chain_executor().submit(self._execute)
                )
            else:
                last_fut.then(lambda _: self._execute())
        else:
            emit_scheduler_trace(
                "ch_work_enqueue",
                channel_key=self._channel_key,
                work_id=self._work_id,
                ordered=False,
            )
            self._execute()

    @staticmethod
    def _is_recoverable_error(error: Exception) -> bool:
        """Return whether a channel RPC should be retried after refreshing actors."""
        message = str(error)
        return (
            isinstance(error, ray.exceptions.ActorDiedError)
            or "ActorDiedError" in message
            or "Can't find actor" in message
            or "Failed to look up actor" in message
            or "The actor is dead" in message
        )

    def _cleanup_key_entry(self) -> None:
        """Remove this work's future from the per-key chain if it is still the tail."""
        if (
            self._ordered
            and AsyncChannelWork.last_future_per_key.get(self._channel_key)
            is self._future
        ):
            del AsyncChannelWork.last_future_per_key[self._channel_key]

    def _claim_settle_locked(self, *, status: str) -> bool:
        """Claim single-settlement under AsyncChannelWork.lock before completing future."""
        if self._settled or self._future.done():
            return False
        self._settled = True
        self._cancel_event.set()
        self._cleanup_key_entry()
        emit_scheduler_trace(
            "ch_work_settle",
            channel_key=self._channel_key,
            work_id=self._work_id,
            ordered=self._ordered,
            status=status,
        )
        return True

    def _settle_result(self, result: Any, *, status: str = "ok") -> None:
        with AsyncChannelWork.lock:
            should_settle = self._claim_settle_locked(status=status)
        if should_settle:
            self._future.set_result(result)

    def _settle_exception(self, exc: Exception) -> None:
        with AsyncChannelWork.lock:
            should_settle = self._claim_settle_locked(status="failed")
        if should_settle:
            self._future.set_exception(exc)

    def _execute(self):
        pending_exc: Optional[Exception] = None
        pending_cancel = False
        with AsyncChannelWork.lock:
            self._prev_future = None
            if self._settled or self._future.done():
                return
            if self._pending_failure is not None:
                exc = self._pending_failure
                self._pending_failure = None
                if self._claim_settle_locked(status="failed"):
                    pending_exc = exc
            elif self._pending_cancel:
                self._pending_cancel = False
                if self._claim_settle_locked(status="cancelled"):
                    pending_cancel = True
        if pending_exc is not None:
            self._future.set_exception(pending_exc)
            return
        if pending_cancel:
            self._future.set_result(None)
            return
        try:
            method = getattr(self._channel_actor, self._method)
            future: ConcurrentFuture = method.remote(
                *self._args, **self._kwargs
            ).future()
            if self._on_execute is not None:
                self._on_execute(self)
            future.add_done_callback(self._complete)
        except Exception as error:
            if self._channel_actor_getter is not None and self._is_recoverable_error(
                error
            ):
                # Chain callbacks may fire on Ray's IO thread; bounce off it before calling ray.get.
                self._get_retry_executor().submit(self._handle_remote_error, error)
            else:
                self._settle_exception(error)

    def _complete(self, future: ConcurrentFuture) -> None:
        """Complete the work's future with the remote call's outcome."""
        try:
            result = future.result()
        except Exception as exc:
            if (
                not self._settled
                and not self._future.done()
                and self._channel_actor_getter is not None
                and self._is_recoverable_error(exc)
            ):
                # ray.get from Ray's IO thread deadlocks; delegate to executor.
                self._get_retry_executor().submit(self._handle_remote_error, exc)
                return
            # An exception raised in a concurrent.futures callback is only
            # logged, leaving this future forever pending; every waiter on it
            # and every later operation chained on the same channel key hangs.
            self._settle_exception(exc)
            return
        self._settle_result(result)

    def _handle_remote_error(self, error: Exception) -> None:
        if self._settled or self._future.done():
            return
        if self._channel_actor_getter is None or not self._is_recoverable_error(error):
            self._settle_exception(error)
            return

        Worker.logger.warning(
            f"Channel work {self._method} on {self._channel_key} failed with "
            f"{error}; refreshing channel worker and retrying."
        )
        try:
            if self._cancel_event.wait(timeout=self._retry_interval_s):
                return
            if self._settled or self._future.done():
                return
            self._channel_actor = self._channel_actor_getter()
            with AsyncChannelWork.lock:
                if self._settled or self._future.done():
                    return
                emit_scheduler_trace(
                    "ch_work_retry",
                    channel_key=self._channel_key,
                    work_id=self._work_id,
                )
            self._execute()
        except Exception as retry_error:
            self._settle_exception(retry_error)

    def cancel(self) -> None:
        """Mark this channel RPC work settled so late actor errors do not retry."""
        self._cancel_event.set()
        should_settle = False
        with AsyncChannelWork.lock:
            if self._settled or self._future.done():
                return
            if (
                self._ordered
                and self._prev_future is not None
                and not self._prev_future.done()
            ):
                if self._pending_failure is None:
                    self._pending_cancel = True
                return
            should_settle = self._claim_settle_locked(status="cancelled")
        if should_settle:
            self._future.set_result(None)

    def fail(self, exc: Exception) -> None:
        """Fail this work with ``exc`` while its future is still pending.

        The remote call this work issued may still be in flight, and may
        complete later; the first outcome to arrive wins, so a settled future
        is left alone. Ordered non-head works defer settlement until their
        predecessor finishes so per-key FIFO ordering and the key's tail
        pointer stay intact.
        """
        self._cancel_event.set()
        should_settle = False
        with AsyncChannelWork.lock:
            if self._settled or self._future.done():
                return
            if (
                self._ordered
                and self._prev_future is not None
                and not self._prev_future.done()
            ):
                if self._pending_failure is None and not self._pending_cancel:
                    self._pending_failure = exc
                return
            should_settle = self._claim_settle_locked(status="failed")
        if should_settle:
            self._future.set_exception(exc)

    def then(self, func: Callable, *args, **kwargs) -> "AsyncFuncWork":
        """Set a callback function to be called when the channel work completes."""
        next_work = AsyncFuncWork(func, *args, **kwargs)
        self._next_work = next_work
        self._future.then(next_work)
        return next_work

    def add_done_callback(self, func: Callable[[Future], None]) -> None:
        """Call ``func`` when this work completes, whether it succeeded or failed."""
        self._future.add_done_callback(func)

    async def async_wait(self):
        """Async wait for the work to complete.

        Returns:
            Any: The result of the work if applicable, otherwise None.

        """
        if not self._future.done():
            await _await_torch_future(self._future)
        return self._future.value()

    def wait(self):
        """Wait for the work to complete.

        Returns:
            Any: The result of the work if applicable, otherwise None.

        """
        self._future.wait()
        return self._future.value()

    def done(self):
        """Query the completion state of the work."""
        return self._future.done()

    def get_next_work(self):
        """Get the next AsyncWork chained to this one."""
        return self._next_work


class AsyncChannelCommWork(AsyncWork):
    """Asynchronous work for channel operations."""

    # Futures of pending gets, by (channel name, channel rank) and then by
    # query ID.
    channel_data_store: dict[tuple[str, int], dict[int, Future]] = {}
    # Channel ranks whose recv or remote get failed, mapped to the first error:
    # later data from them is dropped, and new gets fail immediately with that
    # error instead of waiting forever on a failed peer.
    failed_peers: dict[tuple[str, int], Exception] = {}
    _settling_futures: set[int] = set()
    store_lock = threading.Lock()  # Protect store access

    @classmethod
    def _claim_future_locked(cls, future: Future) -> bool:
        """Claim single-settlement of ``future`` under ``store_lock``."""
        fid = id(future)
        if future.done() or fid in cls._settling_futures:
            return False
        cls._settling_futures.add(fid)
        return True

    @classmethod
    def get_peer_failure(cls, peer: tuple[str, int]) -> Optional[Exception]:
        """Return the recorded failure for ``peer``, or ``None`` if healthy."""
        with cls.store_lock:
            return cls.failed_peers.get(peer)

    @classmethod
    def clear_peer_failure(cls, peer: tuple[str, int]) -> None:
        """Clear any recorded failure for ``peer`` after channel recovery."""
        with cls.store_lock:
            cls.failed_peers.pop(peer, None)

    @classmethod
    def failed(
        cls,
        exc: Exception,
        peer: tuple[str, int],
        query_id: int = 0,
        channel_actor: Optional[ray.actor.ActorHandle] = None,
    ) -> "AsyncChannelCommWork":
        """Build an already-failed work without issuing a remote call or recv."""
        work = cls.__new__(cls)
        work._async_comm_work = None
        work._request_work = None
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
        channel_actor: ray.actor.ActorHandle,
        peer: tuple[str, int],
        call_future: Optional[ConcurrentFuture] = None,
        request_work: Optional[AsyncWork] = None,
    ):
        """Initialize the AsyncChannelWork with a async recv comm of the get operation.

        A query_id should be provided to identify the data get query.
        This is because the received data of this recv call may be from another get,
        as the async task execution order at the channel worker side is non-deterministic.
        And so we need to associate the data with an identifier and store it for later retrieval.

        Args:
            async_comm_work (AsyncWork): The async communication work to wrap.
            query_id (int): The query ID to associate with the work.
            channel_actor (ray.actor.ActorHandle): The actor handle for the channel.
            peer (tuple[str, int]): The ``(channel name, channel rank)`` this
                work's recv receives from.
            call_future (Optional[ConcurrentFuture]): Future of the remote
                ``ChannelWorker.get`` / ``get_batch`` call. When it fails, every
                pending get on ``peer`` is failed instead of waiting on a recv
                whose send never completed.
            request_work (Optional[AsyncWork]): Work that submits the channel
                request (with actor-recovery retry); terminal failures fail
                pending gets on ``peer``.

        """
        self._async_comm_work = async_comm_work
        self._request_work = request_work
        # The async_comm_work's value is not necessarily the data of the get query associated with the query_id
        # Only when the query_id's Future is set is the data available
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
        # Runs on success and on failure: a failed recv has to reach the
        # gets still waiting on this channel rank.
        self._async_comm_work.add_done_callback(lambda _: self._store_channel_data())
        if call_future is not None:
            call_future.add_done_callback(self._on_call_done)
        if self._request_work is not None:
            self._request_work.add_done_callback(self._on_request_done)
            if isinstance(self._request_work, AsyncChannelWork):
                request_work = self._request_work

                def _cancel_request_on_data(_fut: Future) -> None:
                    request_work.cancel()

                self._data_future.add_done_callback(_cancel_request_on_data)

    def _fail_peer(self, exc: Exception) -> None:
        """Fail every pending get on this channel rank and mark the peer failed."""
        # Recvs from a channel rank are matched to gets by query_id, not order.
        # Once any recv or remote call fails, remaining gets on this peer may
        # never receive data, so fail all of them and mark the peer failed to
        # drop late in-flight recvs. Settle futures outside store_lock so done
        # callbacks never invert lock order with AsyncChannelWork.lock.
        to_fail: list[Future] = []
        with AsyncChannelCommWork.store_lock:
            pending = AsyncChannelCommWork.channel_data_store.pop(self._peer, {})
            for future in pending.values():
                if AsyncChannelCommWork._claim_future_locked(future):
                    to_fail.append(future)
            if AsyncChannelCommWork._claim_future_locked(self._data_future):
                to_fail.append(self._data_future)
            AsyncChannelCommWork.failed_peers.setdefault(self._peer, exc)
        for future in to_fail:
            try:
                future.set_exception(exc)
            finally:
                with AsyncChannelCommWork.store_lock:
                    AsyncChannelCommWork._settling_futures.discard(id(future))

    def _on_call_done(self, future: ConcurrentFuture) -> None:
        """Surface a remote ChannelWorker failure to all pending gets on this peer."""
        try:
            future.result()
        except Exception as exc:
            self._fail_peer(exc)

    def _on_request_done(self, future: Future) -> None:
        """Surface a terminal request_work failure to all pending gets on this peer."""
        try:
            future.wait()
        except Exception as exc:
            self._fail_peer(exc)

    def _store_channel_data(self):
        """Store channel data in the channel data store."""
        try:
            data, query_id = self._async_comm_work.wait()
        except Exception as exc:
            self._fail_peer(exc)
            return
        data_future: Optional[Future] = None
        with AsyncChannelCommWork.store_lock:
            if self._peer in AsyncChannelCommWork.failed_peers:
                # The rank failed earlier: this data cannot be trusted, and
                # storing it would leave an entry no get ever takes.
                return
            candidate = AsyncChannelCommWork.channel_data_store.setdefault(
                self._peer, {}
            ).setdefault(query_id, Future())
            if AsyncChannelCommWork._claim_future_locked(candidate):
                data_future = candidate
        if data_future is not None:
            try:
                data_future.set_result(data)
            finally:
                with AsyncChannelCommWork.store_lock:
                    AsyncChannelCommWork._settling_futures.discard(id(data_future))

    async def async_wait(self):
        """Async wait for the work to complete.

        Returns:
            Any: The result of the work if applicable, otherwise None.

        """
        if not self._data_future.done():
            await _await_torch_future(self._data_future)
        with AsyncChannelCommWork.store_lock:
            AsyncChannelCommWork.channel_data_store.get(self._peer, {}).pop(
                self._query_id, None
            )
        return self._data_future.value()

    def wait(self):
        """Wait for the work to complete.

        Returns:
            Any: The result of the work if applicable, otherwise None.

        """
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
    """Asynchronous work for ray operations."""

    def __init__(self, ray_object: ray.ObjectRef):
        """Initialize the AsyncRayWork."""
        self._ray_object = ray_object

    async def async_wait(self):
        """Async wait for the work to complete."""
        return await self._ray_object

    def wait(self):
        """Wait for the work to complete."""
        return ray.get(self._ray_object)


class AsyncRouteWork(AsyncWork):
    """Aggregate multiple async channel operations into one routed result."""

    def __init__(
        self,
        works: Sequence[AsyncWork],
        finalize_fn: Callable[[list[Any]], Any],
    ):
        """Initialize an async routed work handle.

        Args:
            works: Async work handles for each routed shard.
            finalize_fn: Function that validates and merges completed shard results.
        """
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
        """Register a chained callback.

        Raises:
            NotImplementedError: AsyncRouteWork does not support chained callbacks.
        """
        raise NotImplementedError("AsyncRouteWork does not support chained callbacks.")

    def done(self):
        """Return whether all routed works have completed."""
        if self._has_result:
            return True
        return all(work.done() for work in self._works)

    def get_next_work(self):
        """Return the next pending work if supported."""
        return None
