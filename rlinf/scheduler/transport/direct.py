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

"""Direct GPU-to-GPU / RDMA tensor transfer channel SPI and backends.

Provides a pluggable :class:`DirectTensorChannel` interface for bypassing
host D2H/H2D copies on large tensor payloads (such as multi-camera embodied
observations or weight sync blobs). Ships with a stateless
``torch.distributed`` backend (``nccl`` for GPU-to-GPU NVLink/InfiniBand RDMA
and ``gloo`` for CPU fallback) that never collides with FSDP or Megatron's
global default process group.
"""

from __future__ import annotations

import asyncio
import contextlib
import socket
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist

from .codec import dtype_to_wire_name, wire_name_to_dtype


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


_DIRECT_BACKENDS: dict[str, type[DirectTensorBackend]] = {}


class DirectTensorBackend(ABC):
    """Factory SPI for registering direct GPU/RDMA tensor backends."""

    name: str = ""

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


def register_direct_backend(name: str, *, force: bool = False) -> Any:
    """Register a :class:`DirectTensorBackend` implementation under ``name``.

    Args:
        name: Backend identifier such as ``"nccl"``, ``"gloo"``, ``"ucx"``, or ``"nixl"``.
        force: Replace an existing registration with the same name.

    Returns:
        Class decorator returning the registered backend class.
    """

    def _decorator(cls: type[DirectTensorBackend]) -> type[DirectTensorBackend]:
        if name in _DIRECT_BACKENDS and not force:
            raise ValueError(
                f"Direct transport backend {name!r} is already registered."
            )
        cls.name = name
        _DIRECT_BACKENDS[name] = cls
        return cls

    return _decorator


def probe_direct_backends() -> dict[str, DirectBackendInfo]:
    """Return capability reports for all registered direct tensor backends."""
    return {name: cls.probe() for name, cls in _DIRECT_BACKENDS.items()}


def get_direct_backend(name: str) -> type[DirectTensorBackend]:
    """Look up a registered :class:`DirectTensorBackend` by ``name``.

    Args:
        name: Registered backend identifier.

    Returns:
        Backend class implementing :class:`DirectTensorBackend`.

    Raises:
        KeyError: If ``name`` is not registered.
    """
    if name not in _DIRECT_BACKENDS:
        available = sorted(_DIRECT_BACKENDS)
        raise KeyError(
            f"Unknown direct backend {name!r}; registered backends: {available}."
        )
    return _DIRECT_BACKENDS[name]


def _pick_ephemeral_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _accelerator_available() -> bool:
    accel = getattr(torch, "accelerator", None)
    if accel is not None and callable(getattr(accel, "is_available", None)):
        try:
            return bool(accel.is_available())
        except Exception:
            return False
    return False


def _set_current_device(device: torch.device) -> None:
    if device.type == "cpu":
        return
    accel = getattr(torch, "accelerator", None)
    if accel is not None and callable(getattr(accel, "set_device_index", None)):
        accel.set_device_index(device.index or 0)
        return
    mod = getattr(torch, device.type, None)
    if mod is not None and callable(getattr(mod, "set_device", None)):
        mod.set_device(device)


class TorchDistDirectChannel(DirectTensorChannel):
    """Stateless 2-rank ``torch.distributed`` P2P channel (NCCL or Gloo).

    Constructs a standalone ``ProcessGroupNCCL`` or ``ProcessGroupGloo`` over
    an ephemeral ``TCPStore`` without initializing PyTorch's global default
    process group, so it coexists cleanly with FSDP and Megatron workers.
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
            backend_name: ``"nccl"`` or ``"gloo"``.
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
        _set_current_device(self._device)
        works = []
        for idx, tensor in enumerate(tensors):
            t = tensor.detach()
            if t.device != self._device:
                t = t.to(self._device, non_blocking=True)
            t = t.contiguous()
            works.append(self._pg.send([t], self._peer_rank, idx))
        for work in works:
            work.wait()

    def recv_tensors(
        self, specs: Sequence[tuple[torch.dtype, tuple[int, ...]]]
    ) -> list[torch.Tensor]:
        """Receive tensors matching ``specs`` directly onto :attr:`device`."""
        if self._closed:
            raise RuntimeError("TorchDistDirectChannel is closed.")
        _set_current_device(self._device)
        outputs: list[torch.Tensor] = []
        works = []
        for idx, (dtype, shape) in enumerate(specs):
            buf = torch.empty(shape, dtype=dtype, device=self._device)
            outputs.append(buf)
            works.append(self._pg.recv([buf], self._peer_rank, idx))
        for work in works:
            work.wait()
        return outputs

    def close(self) -> None:
        """Shut down the stateless process group idempotently."""
        if self._closed:
            return
        self._closed = True
        if self._pg is not None:
            shutdown_fn = getattr(self._pg, "shutdown", None)
            if callable(shutdown_fn):
                with contextlib.suppress(Exception):
                    shutdown_fn()
            self._pg = None
        self._store = None


@register_direct_backend("nccl", force=True)
class NCCLDirectBackend(DirectTensorBackend):
    """GPU-to-GPU NVLink / InfiniBand RDMA backend via stateless ``ProcessGroupNCCL``."""

    @classmethod
    def probe(cls) -> DirectBackendInfo:
        """Report whether NCCL and at least one accelerator are available."""
        has_nccl = (
            dist.is_available()
            and dist.is_nccl_available()
            and hasattr(dist, "ProcessGroupNCCL")
        )
        has_accel = _accelerator_available()
        available = has_nccl and has_accel
        reason = None
        if not has_nccl:
            reason = "torch.distributed ProcessGroupNCCL unavailable"
        elif not has_accel:
            reason = "no accelerator available on this host"
        return DirectBackendInfo(
            name="nccl",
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
        """Create a 2-rank stateless ``ProcessGroupNCCL`` channel."""
        rank = 0 if role == "server" else 1
        if device is None:
            accel = getattr(torch, "accelerator", None)
            dev = (
                accel.current_accelerator()
                if accel is not None and accel.is_available()
                else torch.device("cuda:0")
            )
        else:
            dev = torch.device(device)
        _set_current_device(dev)
        store = dist.TCPStore(
            host_name=store_host,
            port=store_port,
            world_size=2,
            is_master=(rank == 0),
            timeout=timedelta(seconds=timeout_s),
        )
        pg = dist.ProcessGroupNCCL(store, rank, 2)
        return TorchDistDirectChannel(
            backend_name="nccl",
            pg=pg,
            store=store,
            rank=rank,
            device=dev,
        )


@register_direct_backend("gloo", force=True)
class GlooDirectBackend(DirectTensorBackend):
    """CPU/host direct P2P backend via stateless ``ProcessGroupGloo``."""

    @classmethod
    def probe(cls) -> DirectBackendInfo:
        """Report whether stateless ``ProcessGroupGloo`` is available."""
        available = (
            dist.is_available()
            and dist.is_gloo_available()
            and hasattr(dist, "ProcessGroupGloo")
        )
        return DirectBackendInfo(
            name="gloo",
            available=available,
            supports_gpu=False,
            reason=None
            if available
            else "torch.distributed ProcessGroupGloo unavailable",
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
        """Create a 2-rank stateless ``ProcessGroupGloo`` channel."""
        del device
        rank = 0 if role == "server" else 1
        store = dist.TCPStore(
            host_name=store_host,
            port=store_port,
            world_size=2,
            is_master=(rank == 0),
            timeout=timedelta(seconds=timeout_s),
        )
        pg = dist.ProcessGroupGloo(store, rank, 2)
        return TorchDistDirectChannel(
            backend_name="gloo",
            pg=pg,
            store=store,
            rank=rank,
            device=torch.device("cpu"),
        )


def serialize_tensor_specs(
    tensors: Sequence[torch.Tensor],
) -> list[dict[str, Any]]:
    """Serialize tensor dtypes and shapes for direct-channel metadata headers."""
    return [
        {"dtype": dtype_to_wire_name(t.dtype), "shape": list(t.shape)} for t in tensors
    ]


def deserialize_tensor_specs(
    raw_specs: Sequence[dict[str, Any]],
) -> list[tuple[torch.dtype, tuple[int, ...]]]:
    """Parse serialized direct-channel specs into ``(dtype, shape)`` tuples."""
    return [
        (wire_name_to_dtype(str(s["dtype"])), tuple(int(d) for d in s["shape"]))
        for s in raw_specs
    ]


async def open_direct_channel_async(
    *,
    backend: str,
    role: str,
    store_host: str,
    store_port: int,
    device: torch.device | str | None = None,
    timeout_s: float = 30.0,
) -> DirectTensorChannel:
    """Open a :class:`DirectTensorChannel` off the asyncio event loop thread."""
    backend_cls = get_direct_backend(backend)
    return await asyncio.to_thread(
        backend_cls.create_channel,
        role=role,
        store_host=store_host,
        store_port=store_port,
        device=device,
        timeout_s=timeout_s,
    )


def allocate_direct_store_port(host: str = "127.0.0.1") -> int:
    """Reserve a free TCP port for a direct backend handshake store."""
    return _pick_ephemeral_port(host)
