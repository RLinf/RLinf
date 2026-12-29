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

"""Broadcast training weights to external vLLM receivers using the NCCL C ABI."""

from __future__ import annotations

import asyncio
import base64
import ctypes
import os
import threading
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, wait
from contextlib import contextmanager
from typing import Any, Optional

import torch

from rlinf.scheduler import Worker
from rlinf.utils.logging import get_logger
from rlinf.workers.rollout.vllm.wte.cuda_ipc import validate_cuda_device

_NCCL_UNIQUE_ID_BYTES = 128

_NCCL_UINT8 = 1
_NCCL_FLOAT32 = 7
_NCCL_SUM = 0
_PACKED_BUFFER_BYTES = 1 << 30


def _pack_bucket(
    tensors: list[torch.Tensor],
) -> Iterator[tuple[slice, list[torch.Tensor]]]:
    """Yield the metadata range and packed broadcasts for each WTE request."""
    buffers = []
    parts = []
    start = offset = 0
    for end, tensor in enumerate(tensors, 1):
        parts.append(tensor.view(-1).view(torch.uint8))
        offset += tensor.nbytes
        # vLLM starts a fresh buffer only after exceeding the threshold.
        # Otherwise a misaligned dtype view needs a new request to reset it.
        split = (
            offset <= _PACKED_BUFFER_BYTES
            and end < len(tensors)
            and offset % tensors[end].element_size() != 0
        )
        if split or offset > _PACKED_BUFFER_BYTES or end == len(tensors):
            buffers.append(parts[0] if len(parts) == 1 else torch.cat(parts))
            parts = []
            offset = 0
        if split:
            yield slice(start, end), buffers
            start, buffers = end, []
    yield slice(start, None), buffers


class _NcclUniqueId(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_byte * _NCCL_UNIQUE_ID_BYTES)]


class _NcclConfig(ctypes.Structure):
    """NCCL 2.14 versioned config ABI; later libraries accept this prefix."""

    _fields_ = [
        ("size", ctypes.c_size_t),
        ("magic", ctypes.c_uint),
        ("version", ctypes.c_uint),
        ("blocking", ctypes.c_int),
    ]


_NCCL_IN_PROGRESS = 7


def _resolve_nccl_lib_path(nccl_lib_path: Optional[str] = None) -> str:
    path = nccl_lib_path or os.environ.get("RLINF_WTE_NCCL_LIB")
    if not path:
        return "libnccl.so.2"
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Configured NCCL library does not exist: {path}")
    return path


class _ReceiverPosts:
    """Keep the HTTP pool on one loop while the caller drives GPU collectives."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.session = None
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    async def _send(
        self, client: Any, path: str, payload: dict, deadline: float
    ) -> dict:
        import aiohttp

        if self.session is None:
            # All peers must enter the collective concurrently. Group membership
            # bounds fan-out, including groups larger than the default pool of 100.
            self.session = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(limit=0)
            )
        return await client.post_collective(
            path, payload, deadline, session=self.session
        )

    def submit(self, client: Any, path: str, payload: dict, deadline: float) -> Future:
        return asyncio.run_coroutine_threadsafe(
            self._send(client, path, payload, deadline), self.loop
        )

    @contextmanager
    def post(
        self, clients: Sequence[Any], path: str, payloads: list[dict], deadline: float
    ) -> Iterator[list[Future]]:
        futures = [
            self.submit(client, path, payload, deadline)
            for client, payload in zip(clients, payloads, strict=True)
        ]
        try:
            yield futures
        finally:
            for future in futures:
                future.cancel()

    def close(self) -> None:
        async def shutdown() -> None:
            tasks = asyncio.all_tasks() - {asyncio.current_task()}
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            if self.session is not None:
                await self.session.close()

        try:
            asyncio.run_coroutine_threadsafe(shutdown(), self.loop).result(timeout=5)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=5)
            self.loop.close()


class NcclWteSender:
    """Trainer-side (rank 0) NCCL WTE broadcaster compatible with vLLM & vLLM-Omni."""

    def __init__(
        self,
        device_index: int = 0,
        nccl_lib_path: Optional[str] = None,
        timeout: float = 120.0,
    ) -> None:
        if timeout <= 0:
            raise ValueError("Expected a positive NCCL timeout")
        self.timeout = timeout
        self.device_index = device_index
        self.lib_path = _resolve_nccl_lib_path(nccl_lib_path)
        self._lib = ctypes.CDLL(self.lib_path)
        self._comm = ctypes.c_void_p(None)
        self._closed = False
        self._clients = ()
        self._http: Optional[_ReceiverPosts] = None
        self._setup_ctypes()

    def _setup_ctypes(self) -> None:
        self._lib.ncclGetUniqueId.argtypes = [ctypes.POINTER(_NcclUniqueId)]
        self._lib.ncclGetUniqueId.restype = ctypes.c_int

        self._lib.ncclCommInitRankConfig.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            _NcclUniqueId,
            ctypes.c_int,
            ctypes.POINTER(_NcclConfig),
        ]
        self._lib.ncclCommGetAsyncError.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        ]
        self._lib.ncclCommGetAsyncError.restype = ctypes.c_int
        self._lib.ncclCommInitRankConfig.restype = ctypes.c_int

        self._lib.ncclAllReduce.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._lib.ncclAllReduce.restype = ctypes.c_int

        self._lib.ncclBroadcast.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._lib.ncclBroadcast.restype = ctypes.c_int

        self._lib.ncclCommAbort.argtypes = [ctypes.c_void_p]
        self._lib.ncclCommAbort.restype = ctypes.c_int

        self._lib.ncclGetErrorString.argtypes = [ctypes.c_int]
        self._lib.ncclGetErrorString.restype = ctypes.c_char_p

    def _check(self, rc: int, op: str) -> None:
        if rc != 0:
            raw = self._lib.ncclGetErrorString(rc) or b"unknown error"
            msg = raw.decode("utf-8", errors="replace")
            raise RuntimeError(f"NCCL {op} failed (rc={rc}): {msg}")

    @property
    def is_initialized(self) -> bool:
        """Return whether this sender owns a live NCCL communicator."""
        return bool(self._comm.value)

    @property
    def _receiver_posts(self) -> _ReceiverPosts:
        if self._http is None:
            self._http = _ReceiverPosts()
        return self._http

    def destroy(self, *, shutdown_receivers: bool = True) -> None:
        """Release the sender and, when still running, its receivers."""
        try:
            if not self._comm.value and not self._clients:
                return
            self._closed = True
            comm, device = self._comm, self.device_index
            closed = Future()

            # P2P/IPC can block even in ncclCommAbort while a peer holds the
            # connection. Keep the native call off the worker's shutdown thread.
            def close_local() -> None:
                try:
                    with Worker.torch_platform.device(device):
                        result = self._lib.ncclCommAbort(comm)
                    closed.set_result(result)
                except BaseException as exc:
                    closed.set_exception(exc)

            deadline = time.monotonic() + min(self.timeout, 5.0)
            # Let the pool cancel and drain pending tasks on its own loop.
            peers = [
                self._receiver_posts.submit(
                    client, "/shutdown_weight_transfer_engine", {}, deadline
                )
                for client in self._clients
                if shutdown_receivers
            ]
            if comm.value:
                threading.Thread(target=close_local, daemon=True).start()
            else:
                closed.set_result(0)
            wait([closed, *peers], timeout=max(0, deadline - time.monotonic()))
            if not closed.done():
                raise TimeoutError(
                    "ncclCommAbort timed out. Terminate the sender process."
                )
            self._check(closed.result(), "ncclCommAbort")
            if any(
                not peer.done() or peer.cancelled() or peer.exception() is not None
                for peer in peers
            ):
                get_logger().warning("Could not confirm WTE receiver shutdown")
        finally:
            self._comm = ctypes.c_void_p(None)
            self._clients = ()
            if self._http is not None:
                http, self._http = self._http, None
                try:
                    http.close()
                except Exception:
                    get_logger().exception("Could not close NCCL HTTP connections")

    def _abort_after_failure(self) -> None:
        try:
            self.destroy()
        except Exception:
            get_logger().exception("Could not abort the failed NCCL communicator")

    def _wait_collective(
        self,
        result: int,
        requests: list[Future],
        deadline: float,
        stream: Optional[torch.Stream] = None,
    ) -> None:
        """Poll both NCCL and HTTP so a failed receiver can unblock rank 0."""
        if result != _NCCL_IN_PROGRESS:
            self._check(result, "collective")
        status = ctypes.c_int()
        while True:
            for request in requests:
                if request.done():
                    request.result()
            self._check(
                self._lib.ncclCommGetAsyncError(self._comm, ctypes.byref(status)),
                "ncclCommGetAsyncError",
            )
            if status.value != _NCCL_IN_PROGRESS:
                self._check(status.value, "asynchronous operation")
                if stream is None or stream.query():
                    return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Timed out waiting for the NCCL weight-transfer group"
                )
            time.sleep(0.005)

    def init_group(self, clients: list[Any], workers_per_server: int) -> None:
        """Join rank zero to a contiguous block of workers per rollout instance."""
        if self.is_initialized or self._closed:
            raise RuntimeError("Cannot reuse an NCCL sender")
        if not clients or workers_per_server < 1:
            raise ValueError("Expected at least one server and a positive worker count")
        if os.environ.get("NCCL_COMM_BLOCKING") == "1":
            raise ValueError(
                "NCCL_COMM_BLOCKING=1 disables WTE timeout handling. "
                "Unset NCCL_COMM_BLOCKING or set it to 0 on the trainer."
            )
        validate_cuda_device(self.device_index)
        with Worker.torch_platform.device(self.device_index):
            uid = _NcclUniqueId()
            self._check(self._lib.ncclGetUniqueId(ctypes.byref(uid)), "ncclGetUniqueId")
            uid_b64 = base64.b64encode(bytes(uid.internal)).decode("ascii")

            world_size = 1 + len(clients) * workers_per_server
            payloads = [
                {
                    "init_info": {
                        "nccl_unique_id_b64": uid_b64,
                        "rank_offset": 1 + i * workers_per_server,
                        "world_size": world_size,
                        "packed": True,
                        "packed_buffer_size_bytes": _PACKED_BUFFER_BYTES,
                    }
                }
                for i in range(len(clients))
            ]
            deadline = time.monotonic() + self.timeout
            with self._receiver_posts.post(
                clients, "/init_weight_transfer_engine", payloads, deadline
            ) as futs:
                try:
                    config = _NcclConfig(
                        ctypes.sizeof(_NcclConfig), 0xCAFE_BEEF, 21400, 0
                    )
                    result = self._lib.ncclCommInitRankConfig(
                        ctypes.byref(self._comm),
                        world_size,
                        uid,
                        0,
                        ctypes.byref(config),
                    )
                    self._wait_collective(result, futs, deadline)
                    # Match the float warmup in PyNcclCommunicator.from_unique_id_bytes.
                    warmup = torch.zeros(
                        1, dtype=torch.float32, device=f"cuda:{self.device_index}"
                    )
                    stream = Worker.torch_platform.current_stream(self.device_index)
                    ptr = ctypes.c_void_p(warmup.data_ptr())
                    result = self._lib.ncclAllReduce(
                        ptr,
                        ptr,
                        1,
                        _NCCL_FLOAT32,
                        _NCCL_SUM,
                        self._comm,
                        ctypes.c_void_p(stream.cuda_stream),
                    )
                    self._wait_collective(result, futs, deadline, stream)
                    for future in futs:
                        future.result(timeout=max(0, deadline - time.monotonic()))
                except BaseException:
                    # An init request can fail because the server already belongs
                    # to another group. Only close peers that accepted this one.
                    self._clients = tuple(
                        client
                        for client, request in zip(clients, futs, strict=True)
                        if request.done()
                        and not request.cancelled()
                        and request.exception() is None
                    )
                    self._abort_after_failure()
                    raise
            self._clients = tuple(clients)

    def broadcast_tensors(self, tensors: dict[str, torch.Tensor]) -> None:
        """Broadcast a packed bucket to the receivers that joined this group."""
        if not self.is_initialized:
            raise RuntimeError("Call init_group() before updating receivers")
        with Worker.torch_platform.device(self.device_index):
            names: list[str] = []
            cuda_tensors: list[torch.Tensor] = []

            for name, tensor in tensors.items():
                if tensor.layout != torch.strided or tensor.is_quantized:
                    raise ValueError(
                        f"Expected a dense, unquantized tensor for {name}, "
                        f"got {tensor.layout} {tensor.dtype}"
                    )
                t = tensor.detach().contiguous()
                if not t.is_cuda or t.device.index != self.device_index:
                    t = t.to(device=f"cuda:{self.device_index}", non_blocking=False)
                names.append(name)
                cuda_tensors.append(t)

            for span, buffers in _pack_bucket(cuda_tensors):
                weights = cuda_tensors[span]
                update_info = {
                    "names": names[span],
                    "dtype_names": [
                        str(t.dtype).removeprefix("torch.") for t in weights
                    ],
                    "shapes": [list(t.shape) for t in weights],
                    "src": 0,
                }
                self._broadcast_update(update_info, buffers)

    def _broadcast_update(self, update_info: dict, buffers: list[torch.Tensor]) -> None:
        clients = self._clients
        deadline = time.monotonic() + self.timeout
        payloads = [{"update_info": update_info} for _ in clients]
        with self._receiver_posts.post(
            clients, "/update_weights", payloads, deadline
        ) as futs:
            stream = Worker.torch_platform.current_stream(self.device_index)
            stream_ptr = ctypes.c_void_p(stream.cuda_stream)
            try:
                for t in buffers:
                    ptr = ctypes.c_void_p(t.data_ptr())
                    result = self._lib.ncclBroadcast(
                        ptr,
                        ptr,
                        t.numel(),
                        _NCCL_UINT8,
                        0,
                        self._comm,
                        stream_ptr,
                    )
                    self._wait_collective(result, futs, deadline)
                self._wait_collective(0, futs, deadline, stream)
                for future in futs:
                    future.result(timeout=max(0, deadline - time.monotonic()))
            except BaseException:
                self._abort_after_failure()
                raise
