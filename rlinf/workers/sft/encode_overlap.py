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

"""Side-stream encode prefetching for SFT workers.

An SFT step splits into "encode one batch" and "loss over the encoded
inputs"; when the encode is expensive (e.g. a frozen VAE over video), running
it for upcoming batches on a dedicated accelerator stream and a worker thread
hides the encode wait behind the previous step's model compute. The machinery
in this module is model-agnostic; a model opts in through the contract below,
which :class:`~rlinf.workers.sft.fsdp_sft_worker.FSDPSftWorker` checks once
when it arms the prefetcher:

- ``model.build_inputs(sample) -> dict`` encodes one batch (host-to-device
  copies plus the frozen encoder forward) and
  ``model.training_loss_from_inputs(inputs)`` computes the loss over its
  output, so the two can run at different times.
- ``model.prefetch_encode_fn(sample) -> dict`` is the encode entry point called
  on the prefetcher thread; a model whose encode touches state that only
  exists on the training thread (FastWAM's FSDP-sharded proprio encoder)
  overrides it to defer that part to the consuming forward.
- ``model.async_encode_safe`` is true: the encode path reads only replicated
  (non-FSDP-sharded) parameters — list the encoder's module class in
  ``actor.fsdp_config.ignored_module_classes`` so a side stream never reads
  ``DTensor`` shards.

The prefetcher thread talks to the consuming thread through sentinel payloads
(``ok`` / ``epoch_end`` / ``err`` / ``stopped``) in a bounded queue;
:class:`EncodePrefetchIter` translates them into the iterator protocol the SFT
training loop already speaks.
"""

from __future__ import annotations

import queue
import threading
import time
from types import ModuleType
from typing import Any, Callable

import torch

from rlinf.utils.logging import get_logger

logger = get_logger()

PREFETCH_OK = "ok"
PREFETCH_EPOCH_END = "epoch_end"
PREFETCH_ERR = "err"
PREFETCH_STOPPED = "stopped"


class AsyncEncodePrefetcher:
    """Run dataloader fetch + encode on a dedicated stream and worker thread.

    A single persistent daemon thread pulls a batch from ``dataloader``, runs
    ``encode_fn(batch)`` inside ``platform.stream(stream)``, and pushes the
    result into a queue bounded by ``prefetch_factor``. The consuming thread
    pops via :meth:`get_next` and orders its own stream after ``stream`` before
    touching the returned tensors. Dataloader exhaustion and worker exceptions
    travel as ``epoch_end`` / ``err`` sentinels instead of terminating the
    thread, so the consuming thread stays in control.

    Args:
        dataloader: iterable of raw batches; re-iterated every epoch.
        encode_fn: called with each batch on the prefetcher thread, inside
            the stream context (the model's ``prefetch_encode_fn``).
        stream: the dedicated accelerator stream (``platform.Stream``).
        device: the accelerator device the thread pins itself to.
        platform: the accelerator module behind ``Worker.torch_platform``.
        prefetch_factor: maximum number of encoded batches buffered ahead.
    """

    def __init__(
        self,
        dataloader: Any,
        encode_fn: Callable[[Any], dict],
        stream: Any,
        device: Any,
        platform: ModuleType,
        prefetch_factor: int = 1,
    ) -> None:
        self._dataloader = dataloader
        self._encode_fn = encode_fn
        self._stream = stream
        self._device = device
        self._platform = platform
        self._q: queue.Queue[tuple[str, object]] = queue.Queue(
            maxsize=max(int(prefetch_factor), 1)
        )
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the prefetcher thread; raises if already started."""
        if self._thread is not None:
            raise RuntimeError("AsyncEncodePrefetcher already started")
        self._thread = threading.Thread(
            target=self._worker_loop, daemon=True, name="encode-prefetch"
        )
        self._thread.start()

    def _worker_loop(self) -> None:
        try:
            self._platform.set_device(self._device)
            # Pin this thread to the encode stream so every op originating
            # here — host-to-device copies inside encode_fn included — lands
            # on the encode stream rather than the consuming stream.
            with self._platform.stream(self._stream):
                data_iter = iter(self._dataloader)
                while not self._stop_event.is_set():
                    try:
                        batch = next(data_iter)
                    except StopIteration:
                        if not self._put_interruptible((PREFETCH_EPOCH_END, None)):
                            break
                        if self._stop_event.is_set():
                            break
                        data_iter = iter(self._dataloader)
                        continue

                    try:
                        inputs = self._encode_fn(batch)
                    except BaseException as exc:  # noqa: BLE001 — re-raised on the consumer
                        try:
                            self._q.put((PREFETCH_ERR, exc), timeout=1.0)
                        except queue.Full:
                            logger.exception(
                                "encode prefetcher worker died but queue is full"
                            )
                        return

                    if not self._put_interruptible((PREFETCH_OK, inputs)):
                        break
        except BaseException as exc:  # noqa: BLE001 — re-raised on the consumer
            try:
                self._q.put((PREFETCH_ERR, exc), timeout=1.0)
            except queue.Full:
                logger.exception("encode prefetcher worker died but queue is full")
        finally:
            try:
                self._q.put_nowait((PREFETCH_STOPPED, None))
            except queue.Full:
                pass

    def get_next(self) -> tuple[str, object]:
        """Pop the next sentinel payload; blocks until one arrives."""
        return self._q.get()

    def _put_interruptible(self, item: tuple[str, object]) -> bool:
        while not self._stop_event.is_set():
            try:
                self._q.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def stop(self) -> None:
        """Ask the worker thread to exit, draining the queue until it does."""
        self._stop_event.set()
        if self._thread is None:
            return
        deadline = time.monotonic() + 30.0
        while self._thread.is_alive() and time.monotonic() < deadline:
            try:
                self._q.get(timeout=0.1)
            except queue.Empty:
                pass
        self._thread.join(timeout=1.0)
        if self._thread.is_alive():
            logger.warning("encode prefetcher worker did not exit within timeout")


class EncodePrefetchIter:
    """Iterator adapter feeding a training loop from :class:`AsyncEncodePrefetcher`.

    ``__next__`` pops one sentinel: ``ok`` payloads return after
    ``record_stream`` + ``wait_stream`` ordering; ``epoch_end`` calls
    ``advance_epoch`` and keeps going; ``err`` re-raises on the consuming
    thread. It never raises ``StopIteration`` — the prefetcher thread owns
    iterator re-creation, and a StopIteration would make the training loop
    swap this adapter for a plain iterator.

    Args:
        prefetcher: the running prefetcher to pop from.
        encode_stream: the stream encode work was queued on.
        current_stream: callable returning the consuming thread's stream.
        advance_epoch: callable advancing the data epoch (reshuffle),
            returning the new epoch number.
    """

    def __init__(
        self,
        prefetcher: AsyncEncodePrefetcher,
        encode_stream: Any,
        current_stream: Callable[[], Any],
        advance_epoch: Callable[[], int],
    ) -> None:
        self._prefetcher = prefetcher
        self._encode_stream = encode_stream
        self._current_stream = current_stream
        self._advance_epoch = advance_epoch

    def __iter__(self) -> EncodePrefetchIter:
        return self

    def __next__(self) -> Any:
        while True:
            status, payload = self._prefetcher.get_next()
            if status == PREFETCH_OK:
                # The loss on the consuming stream must wait for the encode
                # stream's queued copies and encoder kernels; the tensors were
                # allocated on the encode stream, so mark them used here too:
                # without record_stream the caching allocator may reuse their
                # blocks for the next encode while the consuming stream still
                # reads them.
                current = self._current_stream()
                record_payload_streams(payload, current)
                current.wait_stream(self._encode_stream)
                return payload
            if status == PREFETCH_EPOCH_END:
                epoch = self._advance_epoch()
                logger.info("encode prefetcher hit epoch end, data epoch %d", epoch)
                continue
            if status == PREFETCH_ERR:
                raise payload
            raise RuntimeError("encode prefetcher stopped before the run finished")


def record_payload_streams(obj: Any, stream: Any) -> None:
    """Mark every CUDA tensor in a prebuilt payload with ``stream``.

    Walks an inputs dict (tensors may be nested in lists / tuples) and calls
    ``Tensor.record_stream`` for each CUDA tensor, so the caching allocator
    defers reuse of encode-stream blocks until the consuming stream's reads
    complete.
    """
    if torch.is_tensor(obj):
        if obj.is_cuda:
            obj.record_stream(stream)
    elif isinstance(obj, dict):
        for value in obj.values():
            record_payload_streams(value, stream)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            record_payload_streams(value, stream)
