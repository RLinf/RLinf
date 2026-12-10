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

"""Direct GPU-to-GPU / IPC / multi-vendor CCL tensor channel SPI and backends.

Provides a pluggable :class:`DirectTensorChannel` interface for bypassing
host D2H/H2D copies on large accelerator tensor payloads (such as multi-camera
embodied observations or weight sync blobs). Reuses RLinf's hardware
abstraction (:class:`AcceleratorUtil`) and stateless process-group factory
(:meth:`MultiChannelProcessGroup._create_process_group`) so it works across
NVIDIA NCCL, AMD RCCL, Ascend HCCL, MUSA MCCL, and Kunlun XCCL without touching
PyTorch's global default process group, plus a zero-pickle same-host
accelerator IPC backend (``"ipc"``) for same-GPU and same-host P2P transfers.
"""

from __future__ import annotations

import asyncio
import contextlib
import socket
import struct
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, ClassVar

import msgpack
import torch
import torch.distributed as dist
from torch.multiprocessing.reductions import rebuild_cuda_tensor, reduce_tensor

from ..hardware import AcceleratorType, AcceleratorUtil
from .codec import BinaryFrameCodec
from .stream import SocketStreamIO


@dataclass(frozen=True)
class DirectBackendInfo:
    """Capability report for one direct tensor transport backend."""

    name: str
    available: bool
    supports_gpu: bool
    reason: str | None = None


class DirectTensorChannel(ABC):
    """Abstract point-to-point direct tensor channel between two endpoints."""

    backend_name: str = ""

    @property
    @abstractmethod
    def device(self) -> torch.device:
        """Return the local torch device bound to this channel."""

    @abstractmethod
    def send_tensors(self, tensors: Sequence[torch.Tensor]) -> None:
        """Send a sequence of contiguous tensors directly to the peer.

        Args:
            tensors: Ordered tensors matching the peer's expected specs.
        """

    @abstractmethod
    def recv_tensors(
        self, specs: Sequence[tuple[torch.dtype, tuple[int, ...]]]
    ) -> list[torch.Tensor]:
        """Receive tensors matching ``specs`` directly onto :attr:`device`.

        Args:
            specs: Ordered ``(dtype, shape)`` descriptors negotiated in metadata.

        Returns:
            List of received tensors resident on :attr:`device`.
        """

    @abstractmethod
    def close(self) -> None:
        """Shut down the channel and release communicators idempotently."""

    def __enter__(self) -> DirectTensorChannel:
        """Return self when entering a context manager."""
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Close the channel when leaving a context manager."""
        del exc_type, exc, tb
        self.close()


class DirectTensorBackend(ABC):
    """Factory SPI and registry for direct GPU/IPC/RDMA tensor backends."""

    name: ClassVar[str] = ""
    _BACKENDS: ClassVar[dict[str, type[DirectTensorBackend]]] = {}
    _HOST_CCL_CACHE: ClassVar[tuple[AcceleratorType, str | None] | None] = None

    @classmethod
    @abstractmethod
    def probe(cls) -> DirectBackendInfo:
        """Inspect host capability for this direct backend without side effects."""

    @classmethod
    @abstractmethod
    def create_channel(
        cls,
        *,
        role: str,
        store_host: str,
        store_port: int,
        device: torch.device | str | None = None,
        timeout_s: float = 30.0,
    ) -> DirectTensorChannel:
        """Establish a 2-peer direct channel as ``"server"`` (rank 0) or ``"client"`` (rank 1)."""

    @classmethod
    def register(cls, name: str, *, force: bool = False) -> Any:
        """Register a :class:`DirectTensorBackend` implementation under ``name``."""

        def _decorator(
            backend_cls: type[DirectTensorBackend],
        ) -> type[DirectTensorBackend]:
            if name in cls._BACKENDS and not force:
                raise ValueError(
                    f"Direct transport backend {name!r} is already registered."
                )
            backend_cls.name = name
            cls._BACKENDS[name] = backend_cls
            return backend_cls

        return _decorator

    @classmethod
    def probe_all(cls) -> dict[str, DirectBackendInfo]:
        """Return capability reports for all registered direct tensor backends."""
        return {
            name: backend_cls.probe() for name, backend_cls in cls._BACKENDS.items()
        }

    @classmethod
    def get(cls, name: str) -> type[DirectTensorBackend]:
        """Look up a registered :class:`DirectTensorBackend` by ``name``."""
        if name not in cls._BACKENDS:
            available = sorted(cls._BACKENDS)
            raise KeyError(
                f"Unknown direct backend {name!r}; registered backends: {available}."
            )
        return cls._BACKENDS[name]

    @classmethod
    async def open_channel_async(
        cls,
        *,
        backend: str,
        role: str,
        store_host: str,
        store_port: int,
        device: torch.device | str | None = None,
        timeout_s: float = 30.0,
    ) -> DirectTensorChannel:
        """Open a :class:`DirectTensorChannel` off the asyncio event loop thread."""
        backend_cls = cls.get(backend)
        return await asyncio.to_thread(
            backend_cls.create_channel,
            role=role,
            store_host=store_host,
            store_port=store_port,
            device=device,
            timeout_s=timeout_s,
        )

    @staticmethod
    def allocate_store_port(host: str = "127.0.0.1") -> int:
        """Reserve a free TCP port for a direct backend handshake store."""
        infos = socket.getaddrinfo(
            host, 0, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
        )
        family, socktype, proto, _, sockaddr = infos[0]
        with socket.socket(family, socktype, proto) as sock:
            sock.bind(sockaddr)
            return int(sock.getsockname()[1])

    @staticmethod
    def serialize_tensor_specs(
        tensors: Sequence[torch.Tensor],
    ) -> list[dict[str, Any]]:
        """Serialize tensor dtypes and shapes for direct-channel metadata headers."""
        return [
            {
                "dtype": BinaryFrameCodec.dtype_to_wire_name(t.dtype),
                "shape": list(t.shape),
            }
            for t in tensors
        ]

    @staticmethod
    def deserialize_tensor_specs(
        raw_specs: Sequence[dict[str, Any]],
    ) -> list[tuple[torch.dtype, tuple[int, ...]]]:
        """Parse serialized direct-channel specs into ``(dtype, shape)`` tuples."""
        return [
            (
                BinaryFrameCodec.wire_name_to_dtype(str(s["dtype"])),
                tuple(int(d) for d in s["shape"]),
            )
            for s in raw_specs
        ]

    @staticmethod
    def current_device_type() -> str | None:
        """Return the active accelerator torch device type, or ``None`` on CPU-only hosts."""
        accel = getattr(torch, "accelerator", None)
        if accel is not None and callable(getattr(accel, "is_available", None)):
            try:
                if accel.is_available():
                    return str(accel.current_accelerator().type)
            except Exception:
                pass
        try:
            accel_type = AcceleratorUtil.get_accelerator_type()
            if accel_type != AcceleratorType.NO_ACCEL:
                platform = AcceleratorUtil.get_torch_platform(accel_type)
                if platform is not None and callable(
                    getattr(platform, "is_available", None)
                ):
                    if platform.is_available():
                        return AcceleratorUtil.get_device_type(accel_type)
        except Exception:
            pass
        return None

    @classmethod
    def accelerator_available(cls) -> bool:
        """Return ``True`` when an accelerator device is available on this host."""
        return cls.current_device_type() is not None

    @classmethod
    def device_uuid(
        cls,
        device: torch.device | str | None = None,
        *,
        init_if_needed: bool = False,
    ) -> str | None:
        """Return a stable physical UUID for a CUDA/ROCm device when available.

        When ``init_if_needed`` is ``False``, avoids initializing a CUDA context
        on processes that have not touched the GPU.
        """
        dev_type = cls.current_device_type()
        if dev_type != "cuda":
            return None
        if not init_if_needed and not torch.cuda.is_initialized():
            return None
        try:
            dev = (
                torch.device(device)
                if device is not None
                else torch.device("cuda", torch.cuda.current_device())
            )
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            uuid_val = getattr(props, "uuid", None)
            return str(uuid_val) if uuid_val is not None else None
        except Exception:
            return None

    @classmethod
    def select_auto_backend(
        cls,
        *,
        same_host: bool,
        same_pid: bool,
        same_gpu: bool,
        peer_backends: dict[str, Any] | None = None,
    ) -> str | None:
        """Choose the fastest compatible direct GPU backend for a 2-peer pair.

        Same-process pairs return ``None`` (CUDA IPC forbids same-process handle
        open and NCCL forbids duplicate GPUs). Same-host same-GPU pairs pick
        ``"ipc"``; same-host cross-GPU and cross-host pairs prefer ``"ccl"``
        (NVLink / RDMA) and fall back to ``"ipc"`` on the same host.
        """
        if same_pid:
            return None
        local = cls.probe_all()

        def _both_available(name: str) -> bool:
            loc = local.get(name)
            if loc is None or not loc.available:
                return False
            if peer_backends is None:
                return True
            peer = peer_backends.get(name)
            return isinstance(peer, dict) and bool(peer.get("available"))

        if same_host and same_gpu:
            return "ipc" if _both_available("ipc") else None
        if _both_available("ccl"):
            return "ccl"
        if same_host and _both_available("ipc"):
            return "ipc"
        return None

    @staticmethod
    def torch_platform_for(device_type: str) -> Any | None:
        """Return the ``torch.<device_type>`` module or RLinf accelerator platform."""
        mod = getattr(torch, device_type, None)
        if mod is not None:
            return mod
        try:
            accel_type = AcceleratorUtil.get_accelerator_type()
            if accel_type != AcceleratorType.NO_ACCEL:
                return AcceleratorUtil.get_torch_platform(accel_type)
        except Exception:
            pass
        return None

    @classmethod
    def set_current_device(cls, device: torch.device) -> None:
        """Set the active thread-local accelerator device when ``device`` is non-CPU."""
        if device.type == "cpu" or device.index is None:
            return
        accel = getattr(torch, "accelerator", None)
        if accel is not None and callable(getattr(accel, "set_device_index", None)):
            try:
                accel.set_device_index(device.index)
                return
            except Exception:
                pass
        mod = cls.torch_platform_for(device.type)
        if mod is not None and callable(getattr(mod, "set_device", None)):
            mod.set_device(device)

    @classmethod
    def sync_current_stream(cls, device: torch.device) -> None:
        """Synchronize the current accelerator stream for ``device``."""
        if device.type == "cpu":
            return
        accel = getattr(torch, "accelerator", None)
        if accel is not None and callable(getattr(accel, "current_stream", None)):
            try:
                accel.current_stream(device).synchronize()
                return
            except Exception:
                pass
        mod = cls.torch_platform_for(device.type)
        if mod is not None:
            if callable(getattr(mod, "current_stream", None)):
                mod.current_stream(device).synchronize()
            elif callable(getattr(mod, "synchronize", None)):
                mod.synchronize(device)

    @classmethod
    def ipc_collect(cls, device: torch.device | str | None = None) -> None:
        """Trigger accelerator IPC handle reclamation when supported by the runtime."""
        dev_type = (
            torch.device(device).type
            if device is not None
            else cls.current_device_type()
        )
        if not dev_type or dev_type == "cpu":
            return
        mod = cls.torch_platform_for(dev_type)
        collect_fn = getattr(mod, "ipc_collect", None) if mod is not None else None
        if callable(collect_fn):
            collect_fn()

    @classmethod
    def detect_host_ccl(cls) -> tuple[AcceleratorType, str | None]:
        """Return ``(accelerator_type, ccl_backend_name)`` for the current host.

        Cached per process because host accelerator hardware is static and
        repeated NVML init/shutdown probes conflict with active NCCL communicators.
        """
        if cls._HOST_CCL_CACHE is not None:
            return cls._HOST_CCL_CACHE
        try:
            accel_type = AcceleratorUtil.get_accelerator_type()
        except Exception:
            result: tuple[AcceleratorType, str | None] = (
                AcceleratorType.NO_ACCEL,
                None,
            )
            cls._HOST_CCL_CACHE = result
            return result
        if (
            accel_type == AcceleratorType.NO_ACCEL
            or accel_type not in AcceleratorUtil.CCL_SUPPORT_LIST
        ):
            result = (accel_type, None)
            cls._HOST_CCL_CACHE = result
            return result
        try:
            ccl_backend = AcceleratorUtil.get_ccl_backend(accel_type)
        except Exception:
            result = (accel_type, None)
            cls._HOST_CCL_CACHE = result
            return result
        result = (accel_type, ccl_backend)
        cls._HOST_CCL_CACHE = result
        return result


class TorchDistDirectChannel(DirectTensorChannel):
    """Stateless 2-rank multi-vendor CCL P2P channel.

    Uses :meth:`MultiChannelProcessGroup._create_process_group` over an
    ephemeral ``TCPStore`` without initializing PyTorch's global default
    process group, so it coexists cleanly with FSDP and Megatron workers across
    NVIDIA NCCL, AMD RCCL, Ascend HCCL, MUSA MCCL, and Kunlun XCCL.
    """

    def __init__(
        self,
        *,
        backend_name: str,
        pg: Any,
        store: Any,
        rank: int,
        device: torch.device,
    ) -> None:
        """Wrap an initialized stateless process group.

        Args:
            backend_name: Vendor CCL backend identifier (e.g. ``"nccl"``, ``"hccl"``).
            pg: Standalone PyTorch ``ProcessGroup`` instance.
            store: Backing ``TCPStore`` kept alive for the PG lifetime.
            rank: Local rank (``0`` for server, ``1`` for client).
            device: Local torch device for P2P tensor transfers.
        """
        self.backend_name = backend_name
        self._pg = pg
        self._store = store
        self._rank = rank
        self._peer_rank = 1 - rank
        self._device = device
        self._closed = False

    @property
    def device(self) -> torch.device:
        """Return the local torch device bound to this channel."""
        return self._device

    def send_tensors(self, tensors: Sequence[torch.Tensor]) -> None:
        """Send contiguous tensors directly to the peer rank."""
        if self._closed:
            raise RuntimeError("TorchDistDirectChannel is closed.")
        DirectTensorBackend.set_current_device(self._device)
        opts = dist.BroadcastOptions()
        opts.rootRank = self._rank
        opts.rootTensor = 0
        staged: list[torch.Tensor] = []
        works = []
        for tensor in tensors:
            t = tensor.detach()
            if t.device != self._device:
                t = t.to(self._device, non_blocking=True)
            t = t.contiguous()
            staged.append(t)
            works.append(self._pg.broadcast([t], opts))
        for work in works:
            work.wait()
        staged.clear()

    def recv_tensors(
        self, specs: Sequence[tuple[torch.dtype, tuple[int, ...]]]
    ) -> list[torch.Tensor]:
        """Receive tensors matching ``specs`` directly onto :attr:`device`."""
        if self._closed:
            raise RuntimeError("TorchDistDirectChannel is closed.")
        DirectTensorBackend.set_current_device(self._device)
        opts = dist.BroadcastOptions()
        opts.rootRank = self._peer_rank
        opts.rootTensor = 0
        outputs: list[torch.Tensor] = []
        works = []
        for dtype, shape in specs:
            buf = torch.empty(shape, dtype=dtype, device=self._device)
            outputs.append(buf)
            works.append(self._pg.broadcast([buf], opts))
        for work in works:
            work.wait()
        return outputs

    def close(self) -> None:
        """Shut down the stateless process group idempotently."""
        if self._closed:
            return
        self._closed = True
        if self._pg is not None:
            pg = self._pg
            self._pg = None
            shutdown_fn = getattr(pg, "shutdown", None)
            if callable(shutdown_fn):
                with contextlib.suppress(Exception):
                    shutdown_fn()
        self._store = None


class IPCDirectChannel(DirectTensorChannel):
    """Zero-pickle same-host accelerator IPC channel over a TCP control socket.

    Supports both same-GPU cross-process transfers (which NCCL cannot perform)
    and cross-GPU P2P transfers on the same host without allocating CCL
    communicator VRAM.
    """

    _FRAME_HDR: ClassVar[struct.Struct] = struct.Struct("<I")
    _MAX_PAYLOAD_BYTES: ClassVar[int] = 16 * 1024 * 1024

    @staticmethod
    def pack_tensor(tensor: torch.Tensor) -> dict[str, Any]:
        """Serialize an accelerator tensor's IPC handle into a zero-pickle dict."""
        if tensor.device.type == "cpu":
            raise TypeError(
                "IPCDirectChannel.pack_tensor requires an accelerator tensor, got CPU."
            )
        t = tensor.detach().contiguous()
        if t.numel() == 0:
            return {
                "empty": True,
                "dtype": BinaryFrameCodec.dtype_to_wire_name(t.dtype),
                "size": list(t.shape),
            }
        rebuild_fn, args = reduce_tensor(t)
        if rebuild_fn is not rebuild_cuda_tensor:
            raise TypeError(
                f"Zero-pickle IPC currently supports rebuild_cuda_tensor, got {rebuild_fn!r}."
            )
        (
            _tensor_cls,
            tensor_size,
            tensor_stride,
            tensor_offset,
            _storage_cls,
            dtype,
            storage_device,
            storage_handle,
            storage_size_bytes,
            storage_offset_bytes,
            _requires_grad,
            ref_counter_handle,
            ref_counter_offset,
            event_handle,
            event_sync_required,
        ) = args
        return {
            "empty": False,
            "size": list(tensor_size),
            "stride": list(tensor_stride),
            "offset": int(tensor_offset),
            "dtype": BinaryFrameCodec.dtype_to_wire_name(dtype),
            "storage_device": int(storage_device),
            "storage_handle": bytes(storage_handle),
            "storage_size_bytes": int(storage_size_bytes),
            "storage_offset_bytes": int(storage_offset_bytes),
            "ref_counter_handle": bytes(ref_counter_handle),
            "ref_counter_offset": int(ref_counter_offset),
            "event_handle": bytes(event_handle),
            "event_sync_required": bool(event_sync_required),
        }

    @staticmethod
    def unpack_tensor(
        desc: dict[str, Any],
        target_device: torch.device | str,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reconstruct and clone an accelerator tensor from :meth:`pack_tensor`."""
        dev = torch.device(target_device)
        DirectTensorBackend.set_current_device(dev)
        dtype = BinaryFrameCodec.wire_name_to_dtype(str(desc["dtype"]))
        shape = tuple(int(d) for d in desc["size"])
        if desc.get("empty"):
            return (
                out if out is not None else torch.empty(shape, dtype=dtype, device=dev)
            )
        remote_tensor = rebuild_cuda_tensor(
            torch.Tensor,
            torch.Size(shape),
            tuple(int(s) for s in desc["stride"]),
            int(desc["offset"]),
            torch.storage.TypedStorage,
            dtype,
            int(desc["storage_device"]),
            desc["storage_handle"],
            int(desc["storage_size_bytes"]),
            int(desc["storage_offset_bytes"]),
            False,
            desc["ref_counter_handle"],
            int(desc["ref_counter_offset"]),
            desc["event_handle"],
            bool(desc["event_sync_required"]),
        )
        try:
            dest = (
                out if out is not None else torch.empty(shape, dtype=dtype, device=dev)
            )
            dest.copy_(remote_tensor)
            DirectTensorBackend.sync_current_stream(dev)
            return dest
        finally:
            del remote_tensor

    def __init__(
        self,
        *,
        sock: socket.socket,
        device: torch.device,
    ) -> None:
        """Wrap a connected control socket for IPC handle exchange."""
        self.backend_name = "ipc"
        self._sock = sock
        self._device = device
        self._closed = False

    @property
    def device(self) -> torch.device:
        """Return the local accelerator device bound to this channel."""
        return self._device

    def send_tensors(self, tensors: Sequence[torch.Tensor]) -> None:
        """Export zero-pickle IPC handles, send them, and wait for copy ack."""
        if self._closed:
            raise RuntimeError("IPCDirectChannel is closed.")
        DirectTensorBackend.set_current_device(self._device)
        staged: list[torch.Tensor] = []
        handles: list[dict[str, Any]] = []
        for tensor in tensors:
            t = tensor.detach()
            if t.device != self._device:
                t = t.to(self._device, non_blocking=True)
            t = t.contiguous()
            staged.append(t)
        DirectTensorBackend.sync_current_stream(self._device)
        for t in staged:
            handles.append(self.pack_tensor(t))
        payload = msgpack.packb(handles, use_bin_type=True)
        hdr = self._FRAME_HDR.pack(len(payload))
        SocketStreamIO.send_chunks(self._sock, [hdr, payload])
        ack = bytearray(1)
        SocketStreamIO.recv_exact_into(self._sock, memoryview(ack))
        staged.clear()
        DirectTensorBackend.ipc_collect(self._device)

    def recv_tensors(
        self, specs: Sequence[tuple[torch.dtype, tuple[int, ...]]]
    ) -> list[torch.Tensor]:
        """Receive IPC handles, clone tensors onto :attr:`device`, and ack."""
        if self._closed:
            raise RuntimeError("IPCDirectChannel is closed.")
        DirectTensorBackend.set_current_device(self._device)
        hdr_buf = bytearray(self._FRAME_HDR.size)
        SocketStreamIO.recv_exact_into(self._sock, memoryview(hdr_buf))
        (payload_len,) = self._FRAME_HDR.unpack_from(hdr_buf, 0)
        if payload_len > self._MAX_PAYLOAD_BYTES:
            raise ValueError(
                f"IPC handle frame size {payload_len} exceeds limit {self._MAX_PAYLOAD_BYTES}."
            )
        body = bytearray(payload_len)
        SocketStreamIO.recv_exact_into(self._sock, memoryview(body))
        handles = msgpack.unpackb(body, raw=False)
        if len(handles) != len(specs):
            raise ValueError(
                f"IPC tensor count mismatch: expected {len(specs)}, got {len(handles)}."
            )
        for idx, (handle, (expected_dtype, expected_shape)) in enumerate(
            zip(handles, specs)
        ):
            actual_dtype = BinaryFrameCodec.wire_name_to_dtype(str(handle["dtype"]))
            actual_shape = tuple(int(d) for d in handle["size"])
            if actual_dtype != expected_dtype or actual_shape != tuple(expected_shape):
                raise ValueError(
                    f"IPC tensor {idx} spec mismatch: expected "
                    f"({expected_dtype}, {tuple(expected_shape)}), "
                    f"got ({actual_dtype}, {actual_shape})."
                )
        outputs = [self.unpack_tensor(h, self._device) for h in handles]
        SocketStreamIO.send_chunks(self._sock, [b"\x01"])
        DirectTensorBackend.ipc_collect(self._device)
        return outputs

    def close(self) -> None:
        """Close the control socket idempotently."""
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(OSError):
            self._sock.shutdown(socket.SHUT_RDWR)
        with contextlib.suppress(OSError):
            self._sock.close()


@DirectTensorBackend.register("ccl", force=True)
class CCLDirectBackend(DirectTensorBackend):
    """Multi-vendor GPU-to-GPU / RDMA backend via RLinf's stateless CCL factory."""

    @classmethod
    def probe(cls) -> DirectBackendInfo:
        """Report whether a supported accelerator and CCL backend are available."""
        accel_type, ccl_backend = cls.detect_host_ccl()
        has_accel = cls.accelerator_available()
        available = (
            dist.is_available()
            and has_accel
            and ccl_backend is not None
            and (
                (ccl_backend == "nccl" and dist.is_nccl_available())
                or (ccl_backend != "nccl" and dist.is_backend_available(ccl_backend))
            )
        )
        reason = None
        if not dist.is_available():
            reason = "torch.distributed unavailable"
        elif not has_accel:
            reason = "no accelerator available on this host"
        elif ccl_backend is None:
            reason = f"no CCL backend for accelerator type {accel_type}"
        elif not available:
            reason = f"torch.distributed CCL backend {ccl_backend!r} unavailable"
        return DirectBackendInfo(
            name="ccl",
            available=available,
            supports_gpu=True,
            reason=reason,
        )

    @classmethod
    def create_channel(
        cls,
        *,
        role: str,
        store_host: str,
        store_port: int,
        device: torch.device | str | None = None,
        timeout_s: float = 30.0,
    ) -> TorchDistDirectChannel:
        """Create a 2-rank stateless multi-vendor CCL channel."""
        from ..collective.multi_channel_pg import MultiChannelProcessGroup

        accel_type, ccl_backend = cls.detect_host_ccl()
        if ccl_backend is None:
            raise RuntimeError(
                f"No supported CCL backend detected for accelerator {accel_type}."
            )
        rank = 0 if role == "server" else 1
        if device is None:
            dev_type = AcceleratorUtil.get_device_type(accel_type) or "cuda"
            dev = torch.device(f"{dev_type}:0")
        else:
            dev = torch.device(device)
        cls.set_current_device(dev)
        timeout = timedelta(seconds=timeout_s)
        store = dist.TCPStore(
            host_name=store_host,
            port=store_port,
            world_size=2,
            is_master=(rank == 0),
            timeout=timeout,
        )
        pg_options = AcceleratorUtil.get_accel_pg_options(accel_type, None)
        if pg_options is not None:
            pg_options._timeout = timeout
        pg = MultiChannelProcessGroup._create_process_group(
            backend=ccl_backend,
            store=store,
            world_size=2,
            rank=rank,
            group_name=f"rlinf_direct_{ccl_backend}_{store_port}",
            timeout=timeout,
            pg_options=pg_options,
        )
        return TorchDistDirectChannel(
            backend_name=ccl_backend,
            pg=pg,
            store=store,
            rank=rank,
            device=dev,
        )


@DirectTensorBackend.register("nccl", force=True)
class NCCLDirectBackend(CCLDirectBackend):
    """Alias for :class:`CCLDirectBackend` targeting NCCL/ROCm hosts."""

    @classmethod
    def probe(cls) -> DirectBackendInfo:
        """Report whether NCCL/RCCL direct GPU transport is available."""
        info = super().probe()
        _accel_type, ccl_backend = cls.detect_host_ccl()
        if ccl_backend != "nccl":
            return DirectBackendInfo(
                name="nccl",
                available=False,
                supports_gpu=True,
                reason=f"host CCL backend is {ccl_backend!r}, not 'nccl'",
            )
        return DirectBackendInfo(
            name="nccl",
            available=info.available,
            supports_gpu=True,
            reason=info.reason,
        )


@DirectTensorBackend.register("ipc", force=True)
class IPCDirectBackend(DirectTensorBackend):
    """Same-host zero-pickle accelerator IPC backend (same-GPU and P2P)."""

    @classmethod
    def probe(cls) -> DirectBackendInfo:
        """Report whether CUDA/ROCm accelerator IPC is available on this host."""
        dev_type = cls.current_device_type()
        available = dev_type == "cuda"
        reason = (
            None
            if available
            else "same-host accelerator IPC requires a CUDA/ROCm device"
        )
        return DirectBackendInfo(
            name="ipc",
            available=available,
            supports_gpu=True,
            reason=reason,
        )

    @classmethod
    def create_channel(
        cls,
        *,
        role: str,
        store_host: str,
        store_port: int,
        device: torch.device | str | None = None,
        timeout_s: float = 30.0,
    ) -> IPCDirectChannel:
        """Connect a 2-peer control socket and return an :class:`IPCDirectChannel`."""
        if device is None:
            dev_type = cls.current_device_type() or "cuda"
            dev = torch.device(f"{dev_type}:0")
        else:
            dev = torch.device(device)
        cls.set_current_device(dev)

        if role == "server":
            listen_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                listen_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listen_sock.settimeout(timeout_s)
                listen_sock.bind((store_host, store_port))
                listen_sock.listen(1)
                conn, _ = listen_sock.accept()
            finally:
                listen_sock.close()
            conn.settimeout(timeout_s)
            SocketStreamIO.tune_socket(conn)
            return IPCDirectChannel(sock=conn, device=dev)

        deadline = time.monotonic() + timeout_s
        last_err: OSError | None = None
        while time.monotonic() < deadline:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                sock.settimeout(max(0.5, deadline - time.monotonic()))
                sock.connect((store_host, store_port))
                sock.settimeout(timeout_s)
                SocketStreamIO.tune_socket(sock)
                return IPCDirectChannel(sock=sock, device=dev)
            except OSError as exc:
                sock.close()
                last_err = exc
                time.sleep(0.01)
        raise TimeoutError(
            f"Timed out connecting IPC channel to {store_host}:{store_port}: {last_err}"
        )
