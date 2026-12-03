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

"""Pure-ctypes cross-venv NCCL Weight Transfer Engine (WTE) sender for RLinf.

Directly speaks vLLM's ``NCCLWeightTransferEngine`` protocol via
``nccl_unique_id_b64`` (no ``vllm`` import or matching PyTorch-bundled NCCL
required in ``.venv-rlinf``). Supports:
- Cross-node 400G NDR InfiniBand / RoCE full-weight broadcast (1 trainer -> N servers)
- PR #70513 Multi-LoRA broadcast over NCCL WTE
- PR #367 clean communicator destroy & re-init for fault tolerance
"""

from __future__ import annotations

import base64
import concurrent.futures
import ctypes
import logging
import os
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)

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


class _NcclUniqueId(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_byte * _NCCL_UNIQUE_ID_BYTES)]


def _resolve_nccl_lib_path(nccl_lib_path: Optional[str] = None) -> str:
    if nccl_lib_path and os.path.exists(nccl_lib_path):
        return nccl_lib_path
    env_path = os.environ.get("RLINF_WTE_NCCL_LIB")
    if env_path and os.path.exists(env_path):
        return env_path
    return "libnccl.so.2"


class NcclWteSender:
    """Trainer-side (rank 0) NCCL WTE broadcaster compatible with vLLM & vLLM-Omni."""

    def __init__(
        self,
        device_index: int = 0,
        nccl_lib_path: Optional[str] = None,
    ) -> None:
        self.device_index = device_index
        self.lib_path = _resolve_nccl_lib_path(nccl_lib_path)
        self._lib = ctypes.CDLL(self.lib_path)
        self._comm = ctypes.c_void_p(None)
        self._world_size = 0
        self._setup_ctypes()

    def _setup_ctypes(self) -> None:
        self._lib.ncclGetUniqueId.argtypes = [ctypes.POINTER(_NcclUniqueId)]
        self._lib.ncclGetUniqueId.restype = ctypes.c_int

        self._lib.ncclCommInitRank.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            _NcclUniqueId,
            ctypes.c_int,
        ]
        self._lib.ncclCommInitRank.restype = ctypes.c_int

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
            msg = self._lib.ncclGetErrorString(rc).decode("utf-8", errors="replace")
            raise RuntimeError(f"NCCL {op} failed (rc={rc}): {msg}")

    @property
    def is_initialized(self) -> bool:
        return bool(self._comm.value)

    def destroy(self, abort: bool = False) -> None:
        if self._comm.value:
            try:
                fn = self._lib.ncclCommAbort if abort else self._lib.ncclCommDestroy
                op = "ncclCommAbort" if abort else "ncclCommDestroy"
                self._check(fn(self._comm), op)
            finally:
                self._comm = ctypes.c_void_p(None)
                self._world_size = 0

    def init_group(
        self,
        clients: list[Any],
        packed: bool = False,
        rank_offset_start: int = 1,
    ) -> dict[str, Any]:
        """Establish a fresh NCCL communicator across trainer (rank 0) and N HTTP servers."""
        if not clients or rank_offset_start != 1:
            raise ValueError(
                "Expected at least one single-rank receiver starting at rank 1"
            )
        if self.is_initialized:
            self.destroy(abort=True)

        torch.cuda.set_device(self.device_index)
        uid = _NcclUniqueId()
        self._check(self._lib.ncclGetUniqueId(ctypes.byref(uid)), "ncclGetUniqueId")
        uid_b64 = base64.b64encode(bytes(uid.internal)).decode("ascii")

        world_size = 1 + len(clients)
        self._world_size = world_size

        def _init_client(idx_client):
            idx, cli = idx_client
            return cli.init_weight_transfer_engine(
                {
                    "nccl_unique_id_b64": uid_b64,
                    "rank_offset": rank_offset_start + idx,
                    "world_size": world_size,
                    "packed": packed,
                }
            )

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, len(clients))
        ) as pool:
            futs = [pool.submit(_init_client, (i, c)) for i, c in enumerate(clients)]
            comm = ctypes.c_void_p(None)
            self._check(
                self._lib.ncclCommInitRank(ctypes.byref(comm), world_size, uid, 0),
                "ncclCommInitRank",
            )
            self._comm = comm

            # Exact 1-element all_reduce warmup handshake required by
            # vllm PyNcclCommunicator.from_unique_id_bytes
            warmup = torch.ones(
                1, dtype=torch.int32, device=f"cuda:{self.device_index}"
            )
            stream_ptr = ctypes.c_void_p(
                torch.cuda.current_stream(self.device_index).cuda_stream
            )
            self._check(
                self._lib.ncclAllReduce(
                    ctypes.c_void_p(warmup.data_ptr()),
                    ctypes.c_void_p(warmup.data_ptr()),
                    1,
                    _TORCH_TO_NCCL_DTYPE[torch.int32],
                    _NCCL_SUM,
                    self._comm,
                    stream_ptr,
                ),
                "ncclAllReduce(warmup)",
            )
            torch.cuda.synchronize(self.device_index)
            responses = [f.result() for f in futs]

        return {"world_size": world_size, "responses": responses}

    def broadcast_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        clients: list[Any],
    ) -> list[Any]:
        """Broadcast a batch of CUDA tensors over NCCL concurrently with HTTP /update_weights."""
        if len(clients) + 1 != self._world_size:
            raise ValueError("Receiver count differs from initialized group")
        assert self.is_initialized, "Call init_group() before broadcast_tensors()"
        torch.cuda.set_device(self.device_index)

        names: list[str] = []
        dtype_names: list[str] = []
        shapes: list[list[int]] = []
        cuda_tensors: list[torch.Tensor] = []

        for name, tensor in tensors.items():
            if tensor.dtype not in _TORCH_TO_NCCL_DTYPE:
                raise ValueError(f"Unsupported NCCL dtype for {name}: {tensor.dtype}")
            t = tensor.detach().contiguous()
            if not t.is_cuda or t.device.index != self.device_index:
                t = t.to(device=f"cuda:{self.device_index}", non_blocking=False)
            names.append(name)
            dtype_names.append(str(t.dtype).replace("torch.", ""))
            shapes.append(list(t.shape))
            cuda_tensors.append(t)

        update_info = {
            "names": names,
            "dtype_names": dtype_names,
            "shapes": shapes,
            "src": 0,
        }

        def _post_update(cli):
            return cli._post("/update_weights", {"update_info": update_info})

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, len(clients))
        ) as pool:
            futs = [pool.submit(_post_update, c) for c in clients]
            stream_ptr = ctypes.c_void_p(
                torch.cuda.current_stream(self.device_index).cuda_stream
            )
            for t in cuda_tensors:
                nccl_dt = _TORCH_TO_NCCL_DTYPE[t.dtype]
                ptr = ctypes.c_void_p(t.data_ptr())
                self._check(
                    self._lib.ncclBroadcast(
                        ptr,
                        ptr,
                        t.numel(),
                        nccl_dt,
                        0,
                        self._comm,
                        stream_ptr,
                    ),
                    "ncclBroadcast",
                )
            torch.cuda.synchronize(self.device_index)
            return [f.result() for f in futs]

    def sync_weights(
        self,
        tensors: dict[str, torch.Tensor],
        clients: list[Any],
        weight_version: Optional[str] = None,
        lora_adapter: Optional[dict[str, Any]] = None,
        reset_prefix_cache: Optional[bool] = None,
        chunk_size: int = 128,
    ) -> dict[str, Any]:
        """Full WTE session over NCCL: start -> chunked broadcast -> finish (base or #70513 LoRA)."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        pending = []
        starts = []
        finishes = []
        try:
            for client in clients:
                starts.append(
                    client.start_weight_update(
                        weight_version=weight_version, lora_adapter=lora_adapter
                    )
                )
                pending.append(client)
            items = list(tensors.items())
            for i in range(0, len(items), chunk_size):
                self.broadcast_tensors(dict(items[i : i + chunk_size]), clients)
            for client in clients:
                finishes.append(
                    client.finish_weight_update(
                        weight_version=weight_version,
                        reset_prefix_cache=reset_prefix_cache,
                    )
                )
                pending.remove(client)
        except Exception:
            for client in pending:
                try:
                    client.abort_weight_update()
                except Exception:
                    logger.exception("Could not abort receiver weight update")
            raise
        return {"starts": starts, "finishes": finishes}
