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
import uuid
from collections.abc import Iterator
from concurrent.futures import Future, wait
from contextlib import contextmanager
from itertools import accumulate
from typing import Any, Optional

import torch

from rlinf.utils.logging import get_logger
from rlinf.workers.rollout.vllm.wte.cuda_ipc import validate_cuda_device

_NCCL_UNIQUE_ID_BYTES = 128

_TORCH_TO_NCCL_DTYPE: dict[torch.dtype, int] = {
    torch.int8: 0,
    torch.uint8: 1,
    torch.int32: 2,
    torch.int64: 4,
    torch.float16: 6,
    torch.float32: 7,
    torch.float64: 8,
    torch.bfloat16: 9,
}

_NCCL_SUM = 0
_PACKED_BUFFER_BYTES = 1 << 30


def _pack_bucket(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    """Match the broadcast boundaries of vLLM's packed NCCL consumer."""
    buffers = []
    parts = []
    offset = 0
    for index, tensor in enumerate(tensors):
        if offset % tensor.element_size():
            raise ValueError("Unaligned packed tensor offset. Use unpacked NCCL.")
        parts.append(tensor.view(-1).view(torch.uint8))
        offset += tensor.nbytes
        # The receiver includes the whole tensor that crosses the threshold.
        # An exact fit stays open until the next tensor or the end of the bucket.
        if offset > _PACKED_BUFFER_BYTES or index == len(tensors) - 1:
            buffers.append(parts[0] if len(parts) == 1 else torch.cat(parts))
            parts = []
            offset = 0
    return buffers


def validate_nccl_dtypes(tensors: dict[str, torch.Tensor]) -> None:
    """Check the entire update before broadcasting its first chunk."""
    for name, tensor in tensors.items():
        if tensor.dtype not in _TORCH_TO_NCCL_DTYPE:
            raise ValueError(f"Unsupported NCCL dtype for {name}: {tensor.dtype}")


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
            self.session = aiohttp.ClientSession(trust_env=True)
        return await client.post_collective(
            path, payload, deadline, session=self.session
        )

    def submit(self, client: Any, path: str, payload: dict, deadline: float) -> Future:
        return asyncio.run_coroutine_threadsafe(
            self._send(client, path, payload, deadline), self.loop
        )

    @contextmanager
    def post(
        self, clients: list[Any], path: str, payloads: list[dict], deadline: float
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
        self._shutdown_incomplete = False
        self._clients = ()
        self._packed = False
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

        self._lib.ncclCommDestroy.argtypes = [ctypes.c_void_p]
        self._lib.ncclCommDestroy.restype = ctypes.c_int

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

    def destroy(self, abort: bool = True) -> None:
        """Release both ends of the WTE group without stopping inference."""
        try:
            if not self._comm.value and not self._clients:
                return
            self._shutdown_incomplete = True
            comm, device = self._comm, self.device_index
            op = "ncclCommAbort" if abort else "ncclCommDestroy"
            release = getattr(self._lib, op)
            closed = Future()

            # P2P/IPC can block even in ncclCommAbort while a peer holds the
            # connection. Keep the native call off the worker's shutdown thread.
            def close_local() -> None:
                try:
                    with torch.cuda.device(device):
                        result = release(comm)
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
            ]
            if comm.value:
                threading.Thread(target=close_local, daemon=True).start()
            else:
                closed.set_result(0)
            wait([closed, *peers], timeout=max(0, deadline - time.monotonic()))
            if not closed.done():
                raise TimeoutError(f"{op} timed out. Terminate the sender process.")
            self._check(closed.result(), op)
            # A stopped server may already be gone. Do not reconnect this
            # sender if a previous shutdown might still reach the receiver.
            self._shutdown_incomplete = any(
                not peer.done() or peer.cancelled() or peer.exception() is not None
                for peer in peers
            )
            if self._shutdown_incomplete:
                get_logger().warning("Could not confirm WTE receiver shutdown")
        finally:
            self._comm = ctypes.c_void_p(None)
            for client in self._clients:
                client._wte_initialized = False
            self._clients = ()
            if self._http is not None:
                http, self._http = self._http, None
                try:
                    http.close()
                except Exception:
                    get_logger().exception("Could not close NCCL HTTP connections")

    def _abort_after_failure(self) -> None:
        try:
            self.destroy(abort=True)
        except Exception:
            get_logger().exception("Could not abort the failed NCCL communicator")

    def _wait_collective(
        self,
        result: int,
        requests: list[Future],
        deadline: float,
        stream: Optional[torch.cuda.Stream] = None,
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

    def init_group(
        self,
        clients: list[Any],
        packed: bool = False,
        rank_offset_start: int = 1,
        receiver_world_sizes: Optional[list[int]] = None,
    ) -> dict[str, Any]:
        """Join trainer rank zero to every receiver worker.

        Each HTTP endpoint defaults to one rank. Pass its WTE participant count
        (e.g. two for a TP2 service) to allocate contiguous rank ranges.
        Opt into packed mode only on receivers supporting vLLM 0.34 packed
        NCCL. The receiver views each tensor at its natural alignment.
        """
        sizes = (
            [1] * len(clients) if receiver_world_sizes is None else receiver_world_sizes
        )
        if len(sizes) != len(clients) or any(
            type(n) is not int or n < 1 for n in sizes
        ):
            raise ValueError("Expected one positive worker count per receiver")
        if not clients or rank_offset_start != 1:
            raise ValueError("Expected at least one receiver starting at rank 1")
        validate_cuda_device(self.device_index)
        if self.is_initialized:
            self.destroy(abort=True)
        if self._shutdown_incomplete:
            raise RuntimeError("Cannot reuse an NCCL sender after incomplete shutdown")

        with torch.cuda.device(self.device_index):
            uid = _NcclUniqueId()
            self._check(self._lib.ncclGetUniqueId(ctypes.byref(uid)), "ncclGetUniqueId")
            uid_b64 = base64.b64encode(bytes(uid.internal)).decode("ascii")

            world_size = 1 + sum(sizes)
            rank_offsets = list(accumulate(sizes, initial=rank_offset_start))

            payloads = [
                {
                    "init_info": {
                        "nccl_unique_id_b64": uid_b64,
                        "rank_offset": offset,
                        "world_size": world_size,
                        "packed": packed,
                        **(
                            {"packed_buffer_size_bytes": _PACKED_BUFFER_BYTES}
                            if packed
                            else {}
                        ),
                    }
                }
                for offset in rank_offsets[:-1]
            ]
            deadline = time.monotonic() + self.timeout
            for client in clients:
                client._wte_initialized = False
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
                    stream = torch.cuda.current_stream(self.device_index)
                    ptr = ctypes.c_void_p(warmup.data_ptr())
                    result = self._lib.ncclAllReduce(
                        ptr,
                        ptr,
                        1,
                        _TORCH_TO_NCCL_DTYPE[torch.float32],
                        _NCCL_SUM,
                        self._comm,
                        ctypes.c_void_p(stream.cuda_stream),
                    )
                    self._wait_collective(result, futs, deadline, stream)
                    responses = [
                        future.result(timeout=max(0, deadline - time.monotonic()))
                        for future in futs
                    ]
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
                    unconfirmed = len(self._clients) != len(clients)
                    self._abort_after_failure()
                    # A missing acknowledgement can hide a live remote rank.
                    if unconfirmed:
                        self._shutdown_incomplete = True
                    raise
            for client in clients:
                client._wte_initialized = True
            self._clients = tuple(clients)
            self._packed = packed

            return {"world_size": world_size, "responses": responses}

    def _check_receivers(self, clients: list[Any]) -> None:
        if not self.is_initialized:
            raise RuntimeError("Call init_group() before updating receivers")
        if tuple(clients) != self._clients:
            raise ValueError("Receivers differ from the initialized group")

    def broadcast_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        clients: list[Any],
    ) -> list[Any]:
        """Broadcast a batch of CUDA tensors over NCCL concurrently with HTTP /update_weights."""
        self._check_receivers(clients)
        validate_nccl_dtypes(tensors)
        with torch.cuda.device(self.device_index):
            names: list[str] = []
            dtype_names: list[str] = []
            shapes: list[list[int]] = []
            cuda_tensors: list[torch.Tensor] = []

            for name, tensor in tensors.items():
                t = tensor.detach().contiguous()
                if not t.is_cuda or t.device.index != self.device_index:
                    t = t.to(device=f"cuda:{self.device_index}", non_blocking=False)
                names.append(name)
                dtype_names.append(str(t.dtype).replace("torch.", ""))
                shapes.append(list(t.shape))
                cuda_tensors.append(t)

            if self._packed:
                cuda_tensors = _pack_bucket(cuda_tensors)

            update_info = {
                "names": names,
                "dtype_names": dtype_names,
                "shapes": shapes,
                "src": 0,
            }

            deadline = time.monotonic() + self.timeout
            payloads = [client.weight_update_payload(update_info) for client in clients]
            with self._receiver_posts.post(
                clients, "/update_weights", payloads, deadline
            ) as futs:
                stream = torch.cuda.current_stream(self.device_index)
                stream_ptr = ctypes.c_void_p(stream.cuda_stream)
                try:
                    for t in cuda_tensors:
                        ptr = ctypes.c_void_p(t.data_ptr())
                        result = self._lib.ncclBroadcast(
                            ptr,
                            ptr,
                            t.numel(),
                            _TORCH_TO_NCCL_DTYPE[t.dtype],
                            0,
                            self._comm,
                            stream_ptr,
                        )
                        self._wait_collective(result, futs, deadline)
                    self._wait_collective(0, futs, deadline, stream)
                    return [
                        future.result(timeout=max(0, deadline - time.monotonic()))
                        for future in futs
                    ]
                except BaseException:
                    self._abort_after_failure()
                    raise

    def sync_weights(
        self,
        tensors: dict[str, torch.Tensor],
        clients: list[Any],
        weight_version: Optional[str] = None,
        lora_adapter: Optional[dict[str, Any]] = None,
        reset_prefix_cache: Optional[bool] = None,
        chunk_size: int = 128,
    ) -> dict[str, Any]:
        """Update each receiver; callers must quiesce inference during the transfer.

        A finish error may leave receivers at different versions. Check each
        receiver and restore a consistent checkpoint before resuming traffic.
        """
        self._check_receivers(clients)
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not tensors:
            raise ValueError("Expected at least one weight tensor")
        validate_nccl_dtypes(tensors)
        validate_cuda_device(self.device_index)
        update_id = uuid.uuid4().hex
        pending = []
        starts = []
        finishes = []
        try:
            # Only receivers that acknowledged start can be aborted here.
            for client in clients:
                starts.append(
                    client.start_weight_update(
                        weight_version=weight_version,
                        lora_adapter=lora_adapter,
                        update_id=update_id,
                    )
                )
                pending.append(client)
            items = list(tensors.items())
            for i in range(0, len(items), chunk_size):
                self.broadcast_tensors(dict(items[i : i + chunk_size]), clients)
            # A successful finish publishes the version on that receiver.
            for client in clients:
                finishes.append(
                    client.finish_weight_update(
                        weight_version=weight_version,
                        reset_prefix_cache=reset_prefix_cache,
                        update_id=update_id,
                    )
                )
                pending.remove(client)
        except Exception:
            for client in pending:
                try:
                    client.abort_weight_update(update_id=update_id)
                except Exception:
                    get_logger().exception("Could not abort receiver weight update")
            raise
        return {"starts": starts, "finishes": finishes}
