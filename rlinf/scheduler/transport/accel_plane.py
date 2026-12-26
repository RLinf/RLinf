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

"""Accelerator data plane supporting same-GPU IPC and multi-vendor CCL.

Manages standalone process groups across NVIDIA NCCL, AMD RCCL, MUSA MCCL,
Kunlun KCCL, and Biren BCCL, same-GPU IPC handle exchange, and peer-failure
teardown.
"""

from __future__ import annotations

import contextlib
import inspect
import logging
import os
import threading
import warnings
from collections.abc import Callable, Iterator, Sequence
from datetime import timedelta
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, TypedDict

import torch
import torch.distributed as dist
from torch.multiprocessing import reductions as _mp_reductions
from torch.multiprocessing.reductions import rebuild_cuda_tensor
from torch.torch_version import TorchVersion

from ..hardware import AcceleratorType, AcceleratorUtil
from .codec import BinaryFrameCodec

if TYPE_CHECKING:
    from torch._C._distributed_c10d import Backend as C10dBackend
    from torch._C._distributed_c10d import ProcessGroup, Store, Work
    from torch.distributed.distributed_c10d import Backend

    from ..connection.spec import ConnectionOptions


class _AccelEvent(Protocol):
    """Minimal stream event protocol shared across accelerator runtimes."""

    def record(self, stream: Any = None) -> None: ...
    def synchronize(self) -> None: ...


class EmptyIpcTensorHandle(TypedDict):
    """Structured IPC descriptor for an empty (0-element) accelerator tensor."""

    empty: Literal[True]
    dtype: str
    size: list[int]


class CudaIpcTensorHandle(TypedDict):
    """Structured CUDA/ROCm IPC tensor descriptor serialized without pickle."""

    empty: Literal[False]
    dtype: str
    size: list[int]
    stride: list[int]
    offset: int
    storage_device: int
    storage_handle: bytes
    storage_size_bytes: int
    storage_offset_bytes: int
    ref_counter_handle: bytes
    ref_counter_offset: int
    event_handle: bytes
    event_sync_required: bool


IpcTensorHandle = (
    CudaIpcTensorHandle
    | EmptyIpcTensorHandle
    | tuple[Callable[..., torch.Tensor], tuple[Any, ...]]
)


class AccelPlane:
    """Lazy multi-channel accelerator CCL plane and same-device IPC utilities."""

    # Before torch 2.7, several c10d constructors are pybind factories bound with
    # call_guard<gil_scoped_release>, racing pybind registration without the GIL.
    _C10D_FACTORY_INIT_RELEASES_GIL: ClassVar[bool] = TorchVersion(
        torch.__version__
    ) < TorchVersion("2.7")
    _base_pg_options: ClassVar[dict[tuple[str, timedelta], Any]] = {}
    _base_pg_options_lock: ClassVar[threading.Lock] = threading.Lock()
    _host_ccl_cache: ClassVar[tuple[AcceleratorType, str | None] | None] = None
    _host_ccl_lock: ClassVar[threading.Lock] = threading.Lock()
    _accel_model_cache: ClassVar[dict[tuple[int, AcceleratorType], str | None]] = {}
    _accel_model_lock: ClassVar[threading.Lock] = threading.Lock()

    @classmethod
    def get_accelerator_model(cls, accel_type: AcceleratorType) -> str | None:
        """Resolve and cache static host accelerator model name once per process."""
        if accel_type == AcceleratorType.NO_ACCEL:
            return None
        key = (os.getpid(), accel_type)
        with cls._accel_model_lock:
            if key in cls._accel_model_cache:
                return cls._accel_model_cache[key]
            model: str | None = None
            with contextlib.suppress(Exception):
                model = AcceleratorUtil.get_accelerator_model(accel_type)
            cls._accel_model_cache[key] = model
            return model

    @classmethod
    def detect_host_ccl(cls) -> tuple[AcceleratorType, str | None]:
        """Return ``(accelerator_type, ccl_backend_name)`` for the current host.

        Cached per process because host accelerator hardware is static and
        repeated NVML init/shutdown probes conflict with active NCCL communicators.
        """
        if cls._host_ccl_cache is not None:
            return cls._host_ccl_cache
        with cls._host_ccl_lock:
            if cls._host_ccl_cache is not None:
                return cls._host_ccl_cache
            try:
                accel_type = AcceleratorUtil.get_accelerator_type()
            except Exception:
                result: tuple[AcceleratorType, str | None] = (
                    AcceleratorType.NO_ACCEL,
                    None,
                )
                cls._host_ccl_cache = result
                return result
            if (
                accel_type == AcceleratorType.NO_ACCEL
                or accel_type not in AcceleratorUtil.CCL_SUPPORT_LIST
            ):
                result = (accel_type, None)
                cls._host_ccl_cache = result
                return result
            try:
                ccl_backend = AcceleratorUtil.get_ccl_backend(accel_type)
            except Exception:
                result = (accel_type, None)
                cls._host_ccl_cache = result
                return result
            result = (accel_type, ccl_backend)
            cls._host_ccl_cache = result
            return result

    @classmethod
    def apply_default_ccl_env(cls) -> None:
        """Align process-level CCL defaults (e.g. ``NCCL_CUMEM_ENABLE``) with RLinf workers."""
        accel_type, _ = cls.detect_host_ccl()
        if accel_type == AcceleratorType.NO_ACCEL:
            return
        for key, value in AcceleratorUtil.get_ccl_env_vars(accel_type).items():
            os.environ.setdefault(key, value)

    @classmethod
    def current_device_type(cls) -> str | None:
        """Return the active accelerator torch device type, or ``None`` on CPU hosts."""
        accel = getattr(torch, "accelerator", None)
        if accel is not None and callable(getattr(accel, "is_available", None)):
            try:
                if accel.is_available():
                    return str(accel.current_accelerator().type)
            except Exception:
                pass
        accel_type, _ = cls.detect_host_ccl()
        if accel_type != AcceleratorType.NO_ACCEL:
            try:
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
    def device_count(cls) -> int:
        """Return the number of accelerators visible to this process without initializing CUDA."""
        dev_type = cls.current_device_type()
        if dev_type is None or dev_type == "cpu":
            return 0
        platform = cls.torch_platform_for(dev_type)
        if platform is None:
            return 0
        count_fn: Callable[[], int] | None = getattr(platform, "device_count", None)
        if callable(count_fn):
            try:
                return int(count_fn())
            except Exception:
                return 0
        return 1

    @classmethod
    def single_device_uuid(
        cls, device: torch.device | str | int | None = None
    ) -> str | None:
        """Return the physical UUID only when exactly one accelerator is visible.

        When multiple accelerators are visible to a process, scalar peer UUIDs
        cannot represent per-tensor device placement (and thread-local
        ``current_device()`` differs across threads), so callers leave
        ``PeerSpec.device_uuid`` unset and let :class:`Connection` route each
        tensor by its actual physical UUID.
        """
        if cls.device_count() != 1:
            return None
        return cls.device_uuid(device, init_if_needed=(device is not None))

    @classmethod
    def torch_platform_for(cls, device_type: str) -> Any | None:
        """Return the ``torch.<device_type>`` module or RLinf accelerator platform."""
        mod = getattr(torch, device_type, None)
        if mod is not None:
            return mod
        accel_type, _ = cls.detect_host_ccl()
        if accel_type != AcceleratorType.NO_ACCEL:
            with contextlib.suppress(Exception):
                return AcceleratorUtil.get_torch_platform(accel_type)
        return None

    @classmethod
    def current_device(cls, *, init_if_needed: bool = False) -> torch.device | None:
        """Return the calling thread's active accelerator device, or ``None``.

        When ``init_if_needed`` is ``False``, avoids initializing an accelerator
        context on processes that have not touched the device.
        """
        dev_type = cls.current_device_type()
        if dev_type is None or dev_type == "cpu":
            return None
        platform = cls.torch_platform_for(dev_type)
        if platform is None:
            return None
        is_init_fn = getattr(platform, "is_initialized", None)
        if not init_if_needed and callable(is_init_fn) and not is_init_fn():
            return None
        try:
            idx = int(platform.current_device())
        except Exception:
            return None
        return torch.device(f"{dev_type}:{idx}")

    @classmethod
    def device_uuid(
        cls,
        device: torch.device | str | int | None = None,
        *,
        init_if_needed: bool = False,
    ) -> str | None:
        """Return a stable physical UUID for an accelerator device when available.

        When ``init_if_needed`` is ``False``, avoids initializing an accelerator
        context on processes that have not touched the device.
        """
        dev_type = cls.current_device_type()
        if dev_type is None or dev_type == "cpu":
            return None
        platform = cls.torch_platform_for(dev_type)
        if platform is None:
            return None
        is_init_fn = getattr(platform, "is_initialized", None)
        if not init_if_needed and callable(is_init_fn) and not is_init_fn():
            return None
        try:
            if isinstance(device, int):
                idx = device
            elif device is not None:
                dev = torch.device(device)
                idx = dev.index if dev.index is not None else platform.current_device()
            else:
                idx = platform.current_device()
            props = platform.get_device_properties(idx)
            uuid_val = getattr(props, "uuid", None)
            return str(uuid_val) if uuid_val is not None else None
        except Exception:
            return None

    @classmethod
    def mem_get_info(cls, device: torch.device) -> tuple[int, int] | None:
        """Return ``(free_bytes, total_bytes)`` for ``device``, or ``None`` if unavailable."""
        if device.type == "cpu":
            return None
        platform = cls.torch_platform_for(device.type)
        if platform is None:
            return None
        try:
            idx = (
                device.index
                if device.index is not None
                else int(platform.current_device())
            )
            mem_info_fn: Callable[[int], tuple[int, int]] | None = getattr(
                platform, "mem_get_info", None
            )
            if callable(mem_info_fn):
                free_b, total_b = mem_info_fn(idx)
                return int(free_b), int(total_b)
            props_fn = getattr(platform, "get_device_properties", None)
            if callable(props_fn):
                total_b = int(getattr(props_fn(idx), "total_memory", 0))
                if total_b > 0:
                    return total_b, total_b
        except Exception:
            return None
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
        mod = cls.torch_platform_for(device.type)
        if mod is not None:
            if callable(getattr(mod, "current_stream", None)):
                mod.current_stream(device).synchronize()
                return
            if callable(getattr(mod, "synchronize", None)):
                mod.synchronize(device)
                return
        accel = getattr(torch, "accelerator", None)
        if accel is not None and callable(getattr(accel, "current_stream", None)):
            accel.current_stream(device).synchronize()

    @classmethod
    def create_event(cls, device: torch.device) -> _AccelEvent | None:
        """Return a new accelerator stream event for ``device``, or ``None`` if unsupported."""
        if device.type == "cpu":
            return None
        mod = cls.torch_platform_for(device.type)
        if mod is not None:
            event_cls: Callable[[], _AccelEvent] | None = getattr(mod, "Event", None)
            if callable(event_cls):
                return event_cls()
        accel = getattr(torch, "accelerator", None)
        if accel is not None:
            event_cls = getattr(accel, "Event", None)
            if callable(event_cls):
                return event_cls()
        return None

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

    @staticmethod
    def empty_pinned(
        shape: torch.Size | tuple[int, ...],
        dtype: torch.dtype,
        device_type: str,
    ) -> torch.Tensor:
        """Allocate contiguous page-locked host memory for an accelerator tensor.

        Falls back to explicit device-name pinning for out-of-tree backends
        such as ``torch_musa`` whose default ``pin_memory=True`` returns
        pageable memory until pinned by name.
        """
        buffer = torch.empty(shape, dtype=dtype, pin_memory=True)
        if buffer.is_pinned():
            return buffer
        return torch.empty(shape, dtype=dtype).pin_memory(device_type)

    @classmethod
    def stage_to_cpu(cls, tensor: torch.Tensor, *, pinned: bool = True) -> torch.Tensor:
        """Copy an accelerator tensor into contiguous host memory.

        Args:
            tensor: Source tensor on CPU or an accelerator.
            pinned: Allocate page-locked host memory when ``True``; allocate
                cacheable pageable host memory when ``False``.

        Returns:
            Contiguous CPU tensor containing a copy of ``tensor`` (or a
            detached contiguous view when ``tensor`` is already on CPU).
        """
        if tensor.device.type == "cpu":
            return tensor.detach().resolve_conj().resolve_neg().contiguous()
        host = (
            cls.empty_pinned(tensor.shape, tensor.dtype, tensor.device.type)
            if pinned
            else torch.empty(tensor.shape, dtype=tensor.dtype)
        )
        host.copy_(tensor)
        return host

    @classmethod
    def stage_to_pinned_cpu(cls, tensor: torch.Tensor) -> torch.Tensor:
        """Copy an accelerator tensor into freshly page-locked contiguous host memory."""
        return cls.stage_to_cpu(tensor, pinned=True)

    @staticmethod
    def pack_ipc_tensor(tensor: torch.Tensor) -> IpcTensorHandle:
        """Export an accelerator tensor IPC handle (structured dict on CUDA/ROCm)."""
        if tensor.device.type == "cpu":
            raise TypeError(
                "AccelPlane.pack_ipc_tensor requires an accelerator tensor, got CPU."
            )
        t = tensor.detach().resolve_conj().resolve_neg().contiguous()
        if t.numel() == 0:
            return {
                "empty": True,
                "dtype": BinaryFrameCodec.dtype_to_wire_name(t.dtype),
                "size": list(t.shape),
            }
        # Resolve reduce_tensor dynamically so backends that patch it on lazy
        # import (e.g. torch_npu) export their native IPC reducer.
        reduced: tuple[Callable[..., torch.Tensor], tuple[Any, ...]] = (
            _mp_reductions.reduce_tensor(t)
        )
        rebuild_fn, args = reduced
        if rebuild_fn is not rebuild_cuda_tensor:
            # Non-CUDA/ROCm vendor reducer (e.g. rebuild_npu_tensor): return
            # the compact (fn, args) handle tuple for metadata exchange.
            return (rebuild_fn, args)
        # Standard CUDA/ROCm IPC: unpack into plain bytes/ints so the handle
        # transfers over RLF1 without pickle.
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

    @classmethod
    def supports_native_ipc(cls) -> bool:
        """Return whether the host accelerator supports native tensor IPC handles."""
        accel_type, _ = cls.detect_host_ccl()
        return AcceleratorUtil.supports_tensor_ipc(accel_type)

    @classmethod
    def _resolve_ipc_device(
        cls, target_device: torch.device | str | int
    ) -> torch.device:
        if isinstance(target_device, int):
            dev_type = cls.current_device_type() or "cuda"
            return torch.device(f"{dev_type}:{target_device}")
        return torch.device(target_device)

    @classmethod
    def _resolve_local_device_idx(cls, dev: torch.device) -> int:
        if dev.index is not None:
            return int(dev.index)
        if dev.type != "cpu":
            cur_dev = cls.current_device(init_if_needed=True)
            if cur_dev is not None and cur_dev.index is not None:
                return int(cur_dev.index)
        return 0

    @staticmethod
    def _remap_vendor_ipc_args(
        rebuild_fn: Any,
        args: Sequence[Any],
        target_device: torch.device,
        local_device_idx: int,
    ) -> tuple[Any, ...]:
        """Remap a vendor IPC reducer's ``storage_device`` / ``device`` arg to ``local_device_idx``."""
        if target_device.type == "cpu":
            return tuple(args)
        try:
            params = list(inspect.signature(rebuild_fn).parameters.values())
        except (TypeError, ValueError):
            return tuple(args)

        positional_names = [
            p.name
            for p in params
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        device_arg_pos: int | None = None
        for candidate in ("storage_device", "device"):
            if candidate in positional_names:
                pos = positional_names.index(candidate)
                if pos < len(args):
                    device_arg_pos = pos
                    break
        if device_arg_pos is None:
            return tuple(args)

        remapped = list(args)
        orig = remapped[device_arg_pos]
        if isinstance(orig, bool):
            return tuple(args)
        if isinstance(orig, int):
            remapped[device_arg_pos] = local_device_idx
        elif isinstance(orig, torch.device):
            remapped[device_arg_pos] = torch.device(
                target_device.type, local_device_idx
            )
        elif isinstance(orig, str):
            remapped[device_arg_pos] = f"{target_device.type}:{local_device_idx}"
        return tuple(remapped)

    @classmethod
    @contextlib.contextmanager
    def open_ipc_tensor(
        cls,
        handle: IpcTensorHandle,
        target_device: torch.device | str | int,
    ) -> Iterator[torch.Tensor]:
        """Yield a temporary view over a remote IPC tensor and release it safely.

        Synchronizes ``target_device`` before dropping the remote tensor handle
        on both normal exit and exception unwind so in-flight copies never race
        with handle release.
        """
        dev = cls._resolve_ipc_device(target_device)
        cls.set_current_device(dev)

        # Path 1: Structured CUDA/ROCm dict handle.
        if isinstance(handle, dict):
            dtype = BinaryFrameCodec.wire_name_to_dtype(str(handle["dtype"]))
            shape = tuple(int(d) for d in handle["size"])
            if handle["empty"] is True:
                yield torch.empty(shape, dtype=dtype, device=dev)
                return
            local_device_idx = cls._resolve_local_device_idx(dev)
            remote_tensor = rebuild_cuda_tensor(
                torch.Tensor,
                torch.Size(shape),
                tuple(int(s) for s in handle["stride"]),
                int(handle["offset"]),
                torch.storage.TypedStorage,
                dtype,
                local_device_idx,
                handle["storage_handle"],
                int(handle["storage_size_bytes"]),
                int(handle["storage_offset_bytes"]),
                False,
                handle["ref_counter_handle"],
                int(handle["ref_counter_offset"]),
                handle["event_handle"],
                bool(handle["event_sync_required"]),
            )
        else:
            # Path 2: Vendor reducer tuple (rebuild_fn, args) such as rebuild_npu_tensor.
            # Remap the sender's storage_device / device argument to this process's
            # local device index so differing *_VISIBLE_DEVICES offsets import onto
            # the receiver's matching accelerator index.
            remote_tensor_func, remote_tensor_args = handle
            local_device_idx = cls._resolve_local_device_idx(dev)
            remapped_args = cls._remap_vendor_ipc_args(
                remote_tensor_func, remote_tensor_args, dev, local_device_idx
            )
            remote_tensor = remote_tensor_func(*remapped_args)

        try:
            yield remote_tensor
        except BaseException:
            if remote_tensor.device.type != "cpu":
                with contextlib.suppress(Exception):
                    cls.sync_current_stream(dev)
            raise
        else:
            if remote_tensor.device.type != "cpu":
                cls.sync_current_stream(dev)
        finally:
            del remote_tensor

    @classmethod
    def unpack_ipc_tensor(
        cls,
        handle: IpcTensorHandle,
        target_device: torch.device | str | int,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reconstruct and clone an accelerator tensor from :meth:`pack_ipc_tensor`."""
        dev = cls._resolve_ipc_device(target_device)
        if isinstance(handle, dict) and handle["empty"]:
            dtype = BinaryFrameCodec.wire_name_to_dtype(str(handle["dtype"]))
            shape = tuple(int(d) for d in handle["size"])
            return (
                out if out is not None else torch.empty(shape, dtype=dtype, device=dev)
            )
        with cls.open_ipc_tensor(handle, dev) as remote_tensor:
            if out is not None:
                out.copy_(remote_tensor)
                return out
            if remote_tensor.device == dev:
                dest = torch.empty(
                    remote_tensor.shape, dtype=remote_tensor.dtype, device=dev
                )
                dest.copy_(remote_tensor)
            else:
                dest = remote_tensor.clone().detach().to(dev)
            return dest

    @classmethod
    def unpack_ipc_slab(
        cls,
        handle: IpcTensorHandle,
        target_device: torch.device | str | int,
        slices: Sequence[tuple[int, int, str, Sequence[int]]],
    ) -> list[torch.Tensor]:
        """Unpack a coalesced ``uint8`` IPC slab into independent owned tensors.

        Maps the remote IPC handle once, copies each ``(offset, nbytes, dtype_name,
        shape)`` slice directly into its own allocation on ``target_device``,
        synchronizes the stream once, and releases the remote handle so returned
        tensors share no backing storage.
        """
        dev = cls._resolve_ipc_device(target_device)
        with cls.open_ipc_tensor(handle, dev) as remote_slab:
            outputs: list[torch.Tensor] = []
            for off, nbytes, dtype_name, shape in slices:
                dtype = BinaryFrameCodec.wire_name_to_dtype(dtype_name)
                shape_tuple = tuple(int(d) for d in shape)
                if nbytes == 0:
                    outputs.append(torch.empty(shape_tuple, dtype=dtype, device=dev))
                    continue
                dst = torch.empty(shape_tuple, dtype=dtype, device=dev)
                dst.copy_(
                    remote_slab[off : off + nbytes].view(dtype).reshape(shape_tuple),
                    non_blocking=True,
                )
                outputs.append(dst)
            return outputs

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        num_channels: int,
        group_name: str,
        accel_type: AcceleratorType,
        ccl_backend: str | None,
        store: Store | None,
        timeout: timedelta,
        handshake_timeout: timedelta | None = None,
        options: ConnectionOptions | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        """Prepare a lazy accelerator CCL plane backed by ``store``."""
        self._rank = rank
        self._peer_rank = 1 if rank == 0 else 0
        self._world_size = world_size
        self._num_channels = num_channels
        self._group_name = group_name
        self._accel_type = accel_type
        self._ccl_backend = ccl_backend
        self._store = store
        self._timeout = timeout
        self._handshake_timeout = handshake_timeout
        self._options = options
        self._logger = logger or logging.getLogger(__name__)
        self._init_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._initialized = False
        self._closed = False
        self._aborted = False
        self._disabled = False

        self._send_groups: list[ProcessGroup | None] = [
            None for _ in range(num_channels)
        ]
        self._recv_groups: list[ProcessGroup | None] = [
            None for _ in range(num_channels)
        ]
        self._collective_groups: list[ProcessGroup | None] = [
            None for _ in range(num_channels)
        ]
        self._created_groups: list[ProcessGroup] = []

    @property
    def enabled(self) -> bool:
        """Return whether an accelerator CCL backend is configured for this group."""
        return self._ccl_backend is not None and not self._disabled

    @property
    def is_initialized(self) -> bool:
        """Return whether CCL process groups have been created."""
        return self._initialized

    def ensure_initialized(self) -> None:
        """Lazily create multi-channel CCL process groups on first accelerator transfer."""
        if self._closed or self._aborted:
            raise RuntimeError(
                f"AccelPlane for group {self._group_name} is closed or aborted."
            )
        if self._disabled:
            raise RuntimeError(
                f"AccelPlane for group {self._group_name} fell back to host staging."
            )
        if self._initialized:
            return
        with self._init_lock:
            with self._state_lock:
                if self._closed or self._aborted:
                    raise RuntimeError(
                        f"AccelPlane for group {self._group_name} is closed or aborted."
                    )
                if self._disabled:
                    raise RuntimeError(
                        f"AccelPlane for group {self._group_name} fell back to host staging."
                    )
                if self._initialized:
                    return
                store = self._store
            if self._ccl_backend is None:
                raise RuntimeError(
                    f"AccelPlane for group {self._group_name} has no CCL backend."
                )
            if store is None:
                raise RuntimeError(
                    f"AccelPlane for group {self._group_name} requires a dist.Store."
                )

            def _make_pg_options() -> Any:
                opts = AcceleratorUtil.get_accel_pg_options(
                    self._accel_type, self._options
                )
                if opts is not None:
                    opts._timeout = self._timeout
                return opts

            if self._handshake_timeout is not None:
                with contextlib.suppress(Exception):
                    store.set_timeout(self._handshake_timeout)

            base_name = f"{self._group_name}{self._ccl_backend}_send_0"
            base_store = dist.PrefixStore(  # pyright: ignore[reportPrivateImportUsage]
                base_name, store
            )
            send_groups: list[ProcessGroup | None] = [
                None for _ in range(self._num_channels)
            ]
            recv_groups: list[ProcessGroup | None] = [
                None for _ in range(self._num_channels)
            ]
            coll_groups: list[ProcessGroup | None] = [
                None for _ in range(self._num_channels)
            ]
            created: list[ProcessGroup] = []
            device_type = (
                AcceleratorUtil.get_device_type(self._accel_type)
                if self._accel_type != AcceleratorType.NO_ACCEL
                else None
            )

            def _register_created(pg: ProcessGroup) -> None:
                created.append(pg)
                with self._state_lock:
                    self._created_groups.append(pg)
                    if self._closed or self._aborted:
                        raise RuntimeError(
                            f"AccelPlane for group {self._group_name} was closed or aborted during init."
                        )

            self.apply_default_ccl_env()
            try:
                base_group = self.create_process_group(
                    backend=self._ccl_backend,
                    world_size=self._world_size,
                    rank=self._rank,
                    store=base_store,
                    group_name=base_name,
                    timeout=self._timeout,
                    pg_options=_make_pg_options(),
                )
                _register_created(base_group)
                for i in range(self._num_channels):
                    if i > 0:
                        send_pg = self.split_process_group(
                            base_group=base_group,
                            backend=self._ccl_backend,
                            group_name=f"{self._group_name}{self._ccl_backend}_send_{i}",
                            timeout=self._timeout,
                            pg_options=_make_pg_options(),
                        )
                        _register_created(send_pg)
                    else:
                        send_pg = base_group
                    recv_pg = self.split_process_group(
                        base_group=base_group,
                        backend=self._ccl_backend,
                        group_name=f"{self._group_name}{self._ccl_backend}_recv_{i}",
                        timeout=self._timeout,
                        pg_options=_make_pg_options(),
                    )
                    _register_created(recv_pg)
                    coll_pg = self.split_process_group(
                        base_group=base_group,
                        backend=self._ccl_backend,
                        group_name=f"{self._group_name}{self._ccl_backend}_collective_{i}",
                        timeout=self._timeout,
                        pg_options=_make_pg_options(),
                    )
                    _register_created(coll_pg)
                    send_groups[i] = send_pg
                    recv_groups[i] = recv_pg
                    coll_groups[i] = coll_pg
            except BaseException:
                with self._state_lock:
                    for pg in created:
                        with contextlib.suppress(ValueError):
                            self._created_groups.remove(pg)
                for pg in reversed(created):
                    self._force_unregister_process_group(pg, device_type)
                raise

            if self._rank == 1 and self._world_size == 2:
                send_groups, recv_groups = recv_groups, send_groups

            with self._state_lock:
                if self._closed or self._aborted:
                    closed_during_init = True
                    for pg in created:
                        with contextlib.suppress(ValueError):
                            self._created_groups.remove(pg)
                else:
                    closed_during_init = False
                    self._send_groups = send_groups
                    self._recv_groups = recv_groups
                    self._collective_groups = coll_groups
                    self._initialized = True

            if closed_during_init:
                for pg in reversed(created):
                    self._force_unregister_process_group(pg, device_type)
                raise RuntimeError(
                    f"AccelPlane for group {self._group_name} was closed or aborted during init."
                )

    def initialize_with_fallback(
        self,
        *,
        agreement_timeout: timedelta | None = None,
    ) -> bool:
        """Create CCL groups eagerly and agree on host staging across every rank.

        Returns ``True`` when every rank initialized its CCL groups. When this
        rank or any peer fails, tears down the groups already created and
        returns ``False`` so the owner can use host staging consistently.

        Only HCCL uses coordinated fallback. When called for another backend the
        plane initializes immediately; ``Transport`` only calls this method for
        HCCL groups, so other backends keep their lazy initialization behavior.
        """
        if self._ccl_backend != "hccl":
            self.ensure_initialized()
            return True
        if self._closed or self._aborted:
            raise RuntimeError(
                f"AccelPlane for group {self._group_name} is closed or aborted."
            )

        error: Exception | None = None
        local_ok = True
        try:
            self.ensure_initialized()
        except Exception as exc:
            local_ok = False
            error = exc
            # ``ensure_initialized`` already unregistered the partial groups.

        timeout = agreement_timeout or self._handshake_timeout or self._timeout
        try:
            all_ok = self._exchange_init_agreement(local_ok, timeout)
        except Exception:
            self._disable_after_failed_init()
            raise

        if not all_ok:
            if local_ok:
                self._disable_after_failed_init()
            else:
                self._disabled = True
            self._log_runtime_fallback(error)
        return all_ok

    def _exchange_init_agreement(self, local_ok: bool, timeout: timedelta) -> bool:
        """Exchange per-rank CCL initialization results through the shared store."""
        store = self._store
        if store is None:
            raise RuntimeError(
                f"AccelPlane for group {self._group_name} requires a dist.Store "
                "to coordinate a CCL fallback."
            )
        key = f"__rlinf_ccl_agreement__/{self._group_name}/{self._ccl_backend}"
        store.set(f"{key}/{self._rank}", "1" if local_ok else "0")
        peer_keys = [
            f"{key}/{rank}" for rank in range(self._world_size) if rank != self._rank
        ]
        if peer_keys and store.wait(peer_keys, timeout) is False:
            raise TimeoutError(
                f"Timed out after {timeout} waiting for CCL initialization "
                f"agreement from all ranks in transport group {self._group_name}."
            )
        return all(
            store.get(f"{key}/{rank}") == b"1" for rank in range(self._world_size)
        )

    def _disable_after_failed_init(self) -> None:
        """Tear down partial CCL groups and mark the plane permanently disabled."""
        self._disabled = True
        self.shutdown(peer_dead=True)

    def _log_runtime_fallback(self, error: Exception | None) -> None:
        """Warn that this group fell back to host staging after CCL init failed."""
        if error is None:
            self._logger.warning(
                "Transport group %s fell back to CPU host staging because another "
                "rank failed HCCL initialization (accelerator_type=%s). Set "
                "cluster.collective.disable_npu_ccl: true to silence if this is "
                "expected.",
                self._group_name,
                self._accel_type,
            )
            return
        self._logger.warning(
            "Transport group %s fell back to CPU host staging: HCCL init failed "
            "(accelerator_type=%s): %s. Set "
            "cluster.collective.disable_npu_ccl: true to silence if this is expected.",
            self._group_name,
            self._accel_type,
            error,
        )

    def send(
        self,
        tensor: torch.Tensor,
        channel_id: int,
        async_op: bool = False,
    ) -> Work | None:
        """Send an accelerator tensor over CCL channel ``channel_id``."""
        self.ensure_initialized()
        with self._state_lock:
            if self._closed or self._aborted:
                raise RuntimeError(
                    f"AccelPlane for group {self._group_name} is closed or aborted."
                )
            group = self._send_groups[channel_id]
        return self._broadcast_pg(
            tensor,
            src=self._rank,
            group=group,
            async_op=async_op,
        )

    def recv(
        self,
        tensor: torch.Tensor,
        channel_id: int,
        async_op: bool = False,
    ) -> Work | None:
        """Receive an accelerator tensor over CCL channel ``channel_id``."""
        self.ensure_initialized()
        with self._state_lock:
            if self._closed or self._aborted:
                raise RuntimeError(
                    f"AccelPlane for group {self._group_name} is closed or aborted."
                )
            group = self._recv_groups[channel_id]
        return self._broadcast_pg(
            tensor,
            src=self._peer_rank,
            group=group,
            async_op=async_op,
        )

    def broadcast(
        self,
        tensor: torch.Tensor,
        channel_id: int,
        src: int,
        async_op: bool = False,
    ) -> Work | None:
        """Broadcast an accelerator tensor from ``src`` over CCL channel ``channel_id``."""
        self.ensure_initialized()
        with self._state_lock:
            if self._closed or self._aborted:
                raise RuntimeError(
                    f"AccelPlane for group {self._group_name} is closed or aborted."
                )
            group = self._collective_groups[channel_id]
        return self._broadcast_pg(
            tensor,
            src=src,
            group=group,
            async_op=async_op,
        )

    def _broadcast_pg(
        self,
        tensor: torch.Tensor,
        *,
        src: int,
        group: ProcessGroup | None,
        async_op: bool = False,
    ) -> Work | None:
        if group is None:
            raise ValueError("CCL ProcessGroup must be initialized before broadcast.")
        if self._closed or self._aborted:
            raise RuntimeError(
                f"AccelPlane for group {self._group_name} is closed or aborted."
            )
        try:
            from torch.distributed.distributed_c10d import (
                BroadcastOptions,
                _check_single_tensor,
                _rank_not_in_group,
                _warn_not_in_group,
                get_group_rank,
            )

            _check_single_tensor(tensor, "tensor")
            if _rank_not_in_group(group):
                _warn_not_in_group("broadcast")
                return None

            opts = BroadcastOptions()
            opts.rootRank = get_group_rank(group, src)
            opts.rootTensor = 0
            opts.asyncOp = async_op
            work = group.broadcast([tensor], opts)
            if async_op:
                return work
            if work is not None:
                work.wait()
            return None
        except Exception as error:
            try:
                pg_name = (
                    dist._get_process_group_name(group)  # pyright: ignore[reportPrivateImportUsage]
                    or self._group_name
                )
            except Exception:
                pg_name = self._group_name
            self._logger.error(
                f"CCL broadcast failed on ProcessGroup {pg_name} rank {self._rank}: {error}."
            )
            raise

    def abort(self) -> None:
        """Abort created CCL process groups out-of-band without blocking on peers."""
        with self._state_lock:
            self._aborted = True
            groups = list(self._created_groups)
        device_type = (
            AcceleratorUtil.get_device_type(self._accel_type)
            if self._accel_type != AcceleratorType.NO_ACCEL
            else None
        )
        for pg in groups:
            try:
                abort_fn = getattr(pg, "abort", None)
                if callable(abort_fn):
                    abort_fn()
                elif device_type is not None and hasattr(pg, "_get_backend"):
                    backend = pg._get_backend(torch.device(device_type))
                    backend_abort = getattr(backend, "abort", None)
                    if callable(backend_abort):
                        backend_abort()
            except Exception:
                pass

    def shutdown(self, *, peer_dead: bool = False) -> None:
        """Tear down all created CCL process groups idempotently.

        When ``peer_dead`` is ``True``, invokes local backend ``abort()``
        (``ncclCommAbort``) instead of collective ``destroy_process_group`` so
        teardown never hangs waiting for a dead peer.
        """
        with self._state_lock:
            self._closed = True
            # Tear down in deterministic creation order across all ranks so
            # collective NCCL shutdowns never invert send/recv order on rank 1.
            groups = list(self._created_groups)
            self._created_groups.clear()
            for group_list in (
                self._send_groups,
                self._recv_groups,
                self._collective_groups,
            ):
                for idx in range(len(group_list)):
                    group_list[idx] = None
            self._initialized = False
            self._store = None

        device_type = (
            AcceleratorUtil.get_device_type(self._accel_type)
            if self._accel_type != AcceleratorType.NO_ACCEL
            else None
        )
        for pg in groups:
            if peer_dead:
                self._force_unregister_process_group(pg, device_type)
            else:
                try:
                    shutdown_fn = getattr(pg, "shutdown", None)
                    if callable(shutdown_fn):
                        shutdown_fn()
                    self._unregister_c10d_entries(pg)
                except Exception:
                    self._force_unregister_process_group(pg, device_type)

    @classmethod
    def _force_unregister_process_group(
        cls, pg: ProcessGroup, device_type: str | None
    ) -> None:
        """Abort the accelerator backend locally and remove ``pg`` from c10d registries."""
        with contextlib.suppress(Exception):
            if hasattr(pg, "abort"):
                pg.abort()
            elif device_type and hasattr(pg, "_get_backend"):
                backend = pg._get_backend(torch.device(device_type))
                if hasattr(backend, "abort"):
                    backend.abort()
        cls._unregister_c10d_entries(pg)

    @staticmethod
    def _unregister_c10d_entries(pg: ProcessGroup) -> None:
        """Remove ``pg`` from ``torch.distributed.distributed_c10d._world`` tables."""
        with contextlib.suppress(Exception):
            from torch.distributed.distributed_c10d import _world

            tag = _world.pg_to_tag.get(pg)
            _world.pg_map.pop(pg, None)
            _world.pg_names.pop(pg, None)
            _world.pg_group_ranks.pop(pg, None)
            _world.pg_backend_config.pop(pg, None)
            _world.pg_coalesce_state.pop(pg, None)
            _world.pg_to_tag.pop(pg, None)
            if tag is not None:
                for tag_key in [tag, ""] if tag.startswith("ptd:") else [tag]:
                    tag_set = _world.tags_to_pg.get(tag_key)
                    if tag_set is not None:
                        with contextlib.suppress(ValueError, KeyError):
                            tag_set.remove(pg)
            with contextlib.suppress(Exception):
                from torch._C._distributed_c10d import _unregister_process_group

                _unregister_process_group(pg.group_name)

    @classmethod
    def create_process_group(
        cls,
        backend: str | None = None,
        init_method: str | None = None,
        timeout: timedelta | None = None,
        world_size: int = -1,
        rank: int = -1,
        store: Store | None = None,
        group_name: str | None = None,
        pg_options: Any = None,
        device_id: torch.device | None = None,
    ) -> ProcessGroup:
        """Create a standalone ``ProcessGroup`` without touching the global default PG."""
        from torch._C._distributed_c10d import PrefixStore
        from torch.distributed.distributed_c10d import (
            Backend,
            _world,
            default_pg_timeout,
        )
        from torch.distributed.rendezvous import rendezvous

        assert (store is None) or (init_method is None), (
            "Cannot specify both init_method and store."
        )
        if store is not None:
            assert world_size > 0, "world_size must be positive if using store"
            assert rank >= 0, "rank must be non-negative if using store"
        elif init_method is None:
            init_method = "env://"

        resolved_backend: Backend = (
            Backend(backend) if backend else Backend("undefined")
        )  # pyright: ignore[reportAssignmentType]
        if timeout is None:
            timeout = default_pg_timeout

        if store is None:
            assert init_method is not None
            rendezvous_iterator = rendezvous(
                init_method, rank, world_size, timeout=timeout
            )
            store, rank, world_size = next(rendezvous_iterator)
            store.set_timeout(timeout)
            store = PrefixStore(group_name or "", store)

        pg, _ = cls._new_process_group_helper(
            None,
            world_size,
            rank,
            [],
            resolved_backend,
            store,
            group_name=group_name,
            pg_options=pg_options,
            device_id=device_id,
            timeout=timeout,
        )
        _world.pg_group_ranks[pg] = {i: i for i in range(world_size)}
        return pg

    @classmethod
    def split_process_group(
        cls,
        base_group: ProcessGroup,
        timeout: timedelta | None = None,
        backend: str | None = None,
        pg_options: Any = None,
        group_name: str | None = None,
    ) -> ProcessGroup:
        """Split a standalone ``base_group`` into a new ``ProcessGroup``."""
        from torch.distributed.distributed_c10d import (
            Backend,
            _check_valid_timeout,
            _get_default_timeout,
            _process_group_name,
            _world,
        )

        device_id = base_group.bound_device_id
        default_backend, default_store = _world.pg_map[base_group]
        global_rank = base_group.rank()
        global_world_size = base_group.size()

        resolved_backend: Any = (
            Backend(backend) if backend else Backend(default_backend)
        )
        if timeout is None:
            timeout = _get_default_timeout(resolved_backend)
        _check_valid_timeout(timeout)

        ranks = list(range(global_world_size))
        if group_name is None:
            group_name = _process_group_name(ranks, use_hashed_name=False)
        result = cls._new_process_group_helper(
            base_group,
            global_world_size,
            global_rank,
            ranks,
            resolved_backend,
            default_store,
            group_name=group_name,
            pg_options=pg_options,
            timeout=timeout,
            device_id=device_id,
        )
        if result is None:
            pg = cls.create_process_group(
                backend=resolved_backend,
                world_size=global_world_size,
                rank=global_rank,
                store=default_store,
                group_name=group_name,
                timeout=timeout,
                pg_options=pg_options,
            )
        else:
            pg, _ = result

        _world.pg_group_ranks[pg] = {
            global_rank: group_rank for group_rank, global_rank in enumerate(ranks)
        }
        return pg

    @classmethod
    def _new_process_group_helper(
        cls,
        base_group: ProcessGroup | None,
        group_size: int,
        group_rank: int,
        global_ranks_in_group: list[int],
        backend: Backend,
        store: Store,
        group_name: str | None,
        pg_options: Any = None,
        timeout: timedelta | None = None,
        pg_tag: str | None = None,
        device_id: torch.device | None = None,
        group_desc: str | None = None,
    ) -> tuple[Any, Store | None]:
        from torch._C._distributed_c10d import (
            PrefixStore,
            ProcessGroup,
            _DistributedBackendOptions,
            _register_process_group,
        )
        from torch.distributed.distributed_c10d import (
            _GLOO_AVAILABLE,
            _MPI_AVAILABLE,
            _NCCL_AVAILABLE,
            _UCC_AVAILABLE,
            Backend,
            BackendConfig,
            DebugLevel,
            GroupMember,
            _check_valid_timeout,
            _create_process_group_wrapper,
            _find_pg_by_ranks_and_tag,
            _process_group_color,
            _world,
            get_debug_level,
            is_mpi_available,
            is_nccl_available,
            is_ucc_available,
            logger,
        )

        ProcessGroupGloo: Any = None
        _ProcessGroupWrapper: Any = None
        ProcessGroupNCCL: Any = None
        ProcessGroupUCC: Any = None
        ProcessGroupMPI: Any = None
        if _GLOO_AVAILABLE:
            from torch._C._distributed_c10d import _ProcessGroupWrapper
            from torch.distributed.distributed_c10d import ProcessGroupGloo
        if _NCCL_AVAILABLE:
            from torch.distributed.distributed_c10d import ProcessGroupNCCL
        if _UCC_AVAILABLE:
            from torch.distributed.distributed_c10d import ProcessGroupUCC
        if _MPI_AVAILABLE:
            from torch.distributed.distributed_c10d import ProcessGroupMPI

        if group_name in _world.pg_names.values():
            raise ValueError(
                f"Process group name {group_name!r} has already been created."
            )
        if device_id is not None and (
            device_id.index is None or device_id.type != "cuda"
        ):
            raise ValueError(
                "init_process_group device_id must be an indexed cuda device, e.g. cuda:0"
            )
        _check_valid_timeout(timeout)
        assert timeout is not None
        assert group_name is not None, (
            "Expected non-None group_name when registering stateless process group."
        )

        if pg_tag:
            existing_group = _find_pg_by_ranks_and_tag(pg_tag, global_ranks_in_group)
            if existing_group:
                _, prefix_store = _world.pg_map[existing_group]
                return existing_group, prefix_store

        group_desc = "undefined" if group_desc is None else group_desc
        is_default_group = len(global_ranks_in_group) == 0

        if base_group is not None and (
            len(global_ranks_in_group) == base_group.size()
            or base_group.bound_device_id
        ):
            split_from: Any = None
            if base_group.bound_device_id:
                split_from = base_group._get_backend(base_group.bound_device_id)
            try:
                split_from = base_group._get_backend(torch.device("cuda"))
            except RuntimeError:
                pass
            if not split_from or not split_from.supports_splitting:
                split_from = None
            while (
                _GLOO_AVAILABLE
                and split_from is not None
                and isinstance(split_from, _ProcessGroupWrapper)
            ):
                split_from = split_from.wrapped_pg
        else:
            split_from = None

        if not is_default_group:
            assert base_group is not None
            global_rank = base_group.rank()
            if global_rank not in global_ranks_in_group:
                if split_from:
                    split_from.perform_nocolor_split(base_group.bound_device_id)
                return GroupMember.NON_GROUP_MEMBER, None

        prefix_store = PrefixStore(f"{group_name}/", store)
        pg = cls._create_process_group_base(
            prefix_store, group_rank, group_size, str(backend), timeout
        )
        if device_id:
            pg.bound_device_id = device_id
        backend_config = BackendConfig(backend)
        backend_class: C10dBackend
        for device, backend_str in backend_config.get_device_backend_map().items():
            backend_prefix_store = PrefixStore(f"{device}/", prefix_store)

            if backend_str == Backend.MPI:
                if not is_mpi_available():
                    raise RuntimeError("Distributed package lacks MPI support.")
                backend_class = ProcessGroupMPI.create(global_ranks_in_group)
                backend_type = ProcessGroup.BackendType.MPI
                if not backend_class:
                    return GroupMember.NON_GROUP_MEMBER, None
                if pg.rank() == -1 and pg.size() == -1:
                    pg = cls._create_process_group_base(
                        backend_prefix_store,
                        backend_class.rank(),
                        backend_class.size(),
                        str(backend),
                        timeout,
                    )
            elif backend_str == Backend.GLOO:
                backend_class = cls._create_gloo_backend(
                    backend_prefix_store, group_rank, group_size, timeout
                )
                backend_type = ProcessGroup.BackendType.GLOO
            elif backend_str == Backend.NCCL:
                if not is_nccl_available():
                    raise RuntimeError("Distributed package lacks NCCL support.")
                if pg_options is not None:
                    assert isinstance(pg_options, ProcessGroupNCCL.Options), (
                        "Expected pg_options to be ProcessGroupNCCL.Options"
                    )
                    if pg_options._timeout != timeout:
                        warnings.warn(
                            "pg_options._timeout overridden by timeout argument."
                        )
                else:
                    pg_options = ProcessGroupNCCL.Options()
                    pg_options.is_high_priority_stream = False
                pg_options._timeout = timeout  # pyright: ignore[reportAttributeAccessIssue]
                if split_from:
                    pg_options.split_from = split_from
                    pg_options.split_color = _process_group_color(global_ranks_in_group)
                pg_options.global_ranks_in_group = global_ranks_in_group
                pg_options.group_name = group_name
                backend_class = ProcessGroupNCCL(
                    backend_prefix_store, group_rank, group_size, pg_options
                )
                backend_type = ProcessGroup.BackendType.NCCL
            elif backend_str == Backend.UCC and is_ucc_available():
                backend_class = ProcessGroupUCC(
                    backend_prefix_store, group_rank, group_size, timeout=timeout
                )
                backend_type = ProcessGroup.BackendType.UCC
            else:
                assert backend_str.upper() in Backend._plugins, (
                    f"Unknown c10d backend type {backend_str.upper()}"
                )
                backend_plugin = Backend._plugins[backend_str.upper()]
                creator_fn = backend_plugin.creator_fn
                extended_api = backend_plugin.extended_api
                backend_type = ProcessGroup.BackendType.CUSTOM
                if not extended_api:
                    backend_class = creator_fn(
                        backend_prefix_store, group_rank, group_size, timeout
                    )
                else:
                    dist_backend_opts = _DistributedBackendOptions()
                    dist_backend_opts.store = backend_prefix_store
                    dist_backend_opts.group_rank = group_rank
                    dist_backend_opts.group_size = group_size
                    dist_backend_opts.timeout = timeout  # pyright: ignore[reportAttributeAccessIssue]
                    dist_backend_opts.group_id = group_name
                    dist_backend_opts.global_ranks_in_group = global_ranks_in_group
                    backend_class = creator_fn(dist_backend_opts, pg_options)

            if backend_str == Backend.GLOO:
                assert isinstance(backend_class, ProcessGroupGloo), (
                    f"Expected ProcessGroupGloo for GLOO backend, got {type(backend_class).__name__}."
                )
                backend_class._set_sequence_number_for_group()
            elif backend_str == Backend.NCCL:
                assert isinstance(backend_class, ProcessGroupNCCL), (
                    f"Expected ProcessGroupNCCL for NCCL backend, got {type(backend_class).__name__}."
                )
                backend_class._set_sequence_number_for_group()

            if isinstance(backend_class, ProcessGroup):
                pg = backend_class
                break

            if (
                backend_str in [Backend.GLOO, Backend.NCCL, Backend.UCC]
                or backend_str.upper() in Backend._plugins
            ):
                if get_debug_level() == DebugLevel.DETAIL:
                    if not _GLOO_AVAILABLE:
                        logger.info(
                            "TORCH_DISTRIBUTED_DEBUG=DETAIL requires GLOO for wrapper PG."
                        )
                    else:
                        backend_class = _create_process_group_wrapper(
                            wrapped_pg=backend_class,
                            store_prefix=group_name,
                            store=backend_prefix_store,
                            rank=group_rank,
                            world_size=group_size,
                            timeout=timeout,
                        )

            if len(set(backend_config.get_device_backend_map().values())) == 1:
                for dev_name in backend_config.get_device_backend_map().keys():
                    pg._register_backend(
                        torch.device(dev_name), backend_type, backend_class
                    )
                break

            pg._register_backend(torch.device(device), backend_type, backend_class)

        assert group_desc is not None, (
            "Expected non-None group_desc when registering stateless process group."
        )
        pg_name: Any = group_name
        pg._set_group_name(pg_name)
        pg._set_group_desc(group_desc)

        if device_id and pg._get_backend(device_id).supports_splitting:
            eager_backend = pg._get_backend(device_id)
            eager_backend.eager_connect_single_device(device_id)

        _world.pg_map[pg] = (backend, prefix_store)
        _world.pg_names[pg] = pg_name
        _register_process_group(pg_name, pg)

        _world.pg_backend_config[pg] = str(backend_config)
        if pg_tag in [None, ""]:
            pg_tag = f"ptd:{group_name}"
            _world.tags_to_pg.setdefault("", []).append(pg)
        else:
            pg_tag = f"user:{pg_tag}"

        _world.tags_to_pg.setdefault(pg_tag, []).append(pg)
        _world.pg_to_tag[pg] = pg_tag
        return pg, prefix_store

    @classmethod
    def _create_process_group_base(
        cls,
        store: Store,
        rank: int,
        size: int,
        backend: str,
        timeout: timedelta,
    ) -> ProcessGroup:
        options_cls = getattr(dist.ProcessGroup, "Options", None)
        if options_cls is None:
            return dist.ProcessGroup(store, rank, size)
        with cls._base_pg_options_lock:
            options = cls._base_pg_options.get((backend, timeout))
            if options is None:
                options = options_cls(backend=backend)
                options._timeout = timeout
                cls._base_pg_options[(backend, timeout)] = options
        return dist.ProcessGroup(store, rank, size, options)  # pyright: ignore[reportCallIssue]

    @classmethod
    def _create_gloo_backend(
        cls,
        store: Store,
        rank: int,
        size: int,
        timeout: timedelta,
    ) -> C10dBackend:
        from torch.distributed.distributed_c10d import ProcessGroupGloo

        if not cls._C10D_FACTORY_INIT_RELEASES_GIL:
            return ProcessGroupGloo(store, rank, size, timeout=timeout)

        options = ProcessGroupGloo._Options()  # pyright: ignore[reportAttributeAccessIssue]
        options._timeout = timeout
        ifname = os.environ.get("GLOO_SOCKET_IFNAME", "")
        if len(ifname) > 1:
            options._devices = [
                ProcessGroupGloo.create_device(interface=name)
                for name in ifname.removesuffix(",").split(",")
            ]
        else:
            options._devices = [ProcessGroupGloo.create_default_device()]
        options._threads = len(options._devices) * 2
        return ProcessGroupGloo(store, rank, size, options)
