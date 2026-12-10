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

"""Zero-pickle binary frame codec for tensors, arrays, and structured payloads.

Wire format::

    [4B magic b"RLF1"][4B uint32 LE header_len][MessagePack header][raw payload bytes...]

Tensors and NumPy arrays are stripped out of nested Python containers into raw
contiguous byte segments referenced by byte offset, shape, and dtype in the
MessagePack header. Decoding reconstructs tensors directly over a writable
buffer via ``torch.frombuffer(...).view(dtype).reshape(shape)`` with no
``pickle`` and no base64 encoding.
"""

from __future__ import annotations

import dataclasses
import math
import struct
import threading
from typing import Any, ClassVar, Literal

import msgpack
import numpy as np
import torch

from .ring import RingBufferLease, StagingRingBuffer

CompressionCodec = Literal["none", "lz4", "zstd"]


class EncodedFrame:
    """Encoded binary frame holding either one coalesced slice or gather chunks.

    Use as a context manager so borrowed :class:`RingBufferLease` slices are
    returned deterministically once transmission finishes.
    """

    def __init__(
        self,
        *,
        body: memoryview | None,
        chunks: list[bytes | memoryview],
        total_bytes: int,
        leases: list[RingBufferLease],
        owners: list[Any],
        shm_refs: list[Any] | None = None,
        direct_tensors: list[torch.Tensor] | None = None,
        has_accelerator_tensor: bool = False,
    ) -> None:
        """Create an encoded frame wrapper.

        Args:
            body: Single contiguous ``memoryview`` when coalesced, else ``None``.
            chunks: Ordered gather-write chunks covering the full frame.
            total_bytes: Total serialized frame byte length.
            leases: Ring buffer leases to release after transmission.
            owners: Backing Python/tensor owners kept alive until release.
            shm_refs: Optional :class:`SHMTensorRef` list offloaded into SHM.
            direct_tensors: Optional device tensors scheduled for direct P2P.
            has_accelerator_tensor: Whether the payload contained at least one
                non-CPU tensor meeting ``direct_threshold_bytes``.
        """
        self.body = body
        self.chunks = chunks
        self.total_bytes = total_bytes
        self._leases = leases
        self._owners = owners
        self.shm_refs: list[Any] = list(shm_refs) if shm_refs else []
        self.direct_tensors: list[torch.Tensor] = (
            list(direct_tensors) if direct_tensors else []
        )
        self.has_accelerator_tensor: bool = bool(has_accelerator_tensor)
        self._released = False

    @property
    def is_contiguous(self) -> bool:
        """Return ``True`` when the entire frame sits in one contiguous view."""
        return self.body is not None

    def release(self) -> None:
        """Release all borrowed ring leases and backing references idempotently."""
        if self._released:
            return
        self._released = True
        for lease in self._leases:
            lease.release()
        self._leases.clear()
        self._owners.clear()

    def __enter__(self) -> EncodedFrame:
        """Return self when entering a context manager."""
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Release ring leases when leaving a context manager."""
        del exc_type, exc, tb
        self.release()


class BinaryFrameCodec:
    """Encode and decode nested Python payloads without ``pickle``.

    Nested ``torch.Tensor`` and ``numpy.ndarray`` leaves are replaced with
    lightweight descriptors in a MessagePack header, and their raw bytes are
    appended directly after the header.
    """

    CONTENT_TYPE: ClassVar[str] = "application/x-rlinf-frame"
    _FRAME_MAGIC: ClassVar[bytes] = b"RLF1"
    _PREFIX_STRUCT: ClassVar[struct.Struct] = struct.Struct("<4sI")
    _MARKER_KEY: ClassVar[str] = "__rlf__"
    _DTYPE_TO_NAME: ClassVar[dict[torch.dtype, str]] = {
        torch.bool: "bool",
        torch.uint8: "u8",
        torch.int8: "i8",
        torch.int16: "i16",
        torch.int32: "i32",
        torch.int64: "i64",
        torch.float16: "f16",
        torch.bfloat16: "bf16",
        torch.float32: "f32",
        torch.float64: "f64",
        torch.complex64: "c64",
        torch.complex128: "c128",
        **{
            getattr(torch, attr): wire
            for attr, wire in (
                ("float8_e4m3fn", "f8_e4m3fn"),
                ("float8_e5m2", "f8_e5m2"),
            )
            if hasattr(torch, attr)
        },
    }
    _NAME_TO_DTYPE: ClassVar[dict[str, torch.dtype]] = {
        v: k for k, v in _DTYPE_TO_NAME.items()
    }
    _GLOBAL_DATACLASSES: ClassVar[dict[str, type[Any]]] = {}
    _GLOBAL_DATACLASS_NAMES: ClassVar[dict[type[Any], str]] = {}

    @classmethod
    def register_wire_dataclass(
        cls,
        target_cls: type[Any] | None = None,
        *,
        name: str | None = None,
        force: bool = False,
    ) -> Any:
        """Register a dataclass type globally for zero-pickle wire encoding.

        Args:
            target_cls: Dataclass type to register (omit when used as a
                parameterized decorator).
            name: Optional stable wire type identifier. Defaults to
                ``f"{target_cls.__module__}.{target_cls.__qualname__}"``.
            force: Replace an existing registration with the same wire name.

        Returns:
            The registered dataclass type, or a class decorator if ``target_cls``
            is ``None``.
        """

        def _register(target: type[Any]) -> type[Any]:
            if not (dataclasses.is_dataclass(target) and isinstance(target, type)):
                raise TypeError(
                    f"Expected a dataclass type for wire registration, got {target!r}."
                )
            wire_name = name or f"{target.__module__}.{target.__qualname__}"
            existing = cls._GLOBAL_DATACLASSES.get(wire_name)
            if existing is not None and existing is not target and not force:
                raise ValueError(
                    f"Wire dataclass {wire_name!r} is already registered to {existing!r}."
                )
            cls._GLOBAL_DATACLASSES[wire_name] = target
            cls._GLOBAL_DATACLASS_NAMES[target] = wire_name
            return target

        if target_cls is not None:
            return _register(target_cls)
        return _register

    @classmethod
    def dtype_to_wire_name(cls, dtype: torch.dtype) -> str:
        """Map a PyTorch dtype to its stable wire name."""
        name = cls._DTYPE_TO_NAME.get(dtype)
        if name is None:
            supported = sorted(cls._NAME_TO_DTYPE)
            raise ValueError(
                f"Unsupported torch.dtype {dtype!r}; supported dtypes: {supported}."
            )
        return name

    @classmethod
    def wire_name_to_dtype(cls, name: str) -> torch.dtype:
        """Resolve a wire dtype name back to a PyTorch dtype."""
        dtype = cls._NAME_TO_DTYPE.get(name)
        if dtype is None:
            supported = sorted(cls._NAME_TO_DTYPE)
            raise ValueError(
                f"Unknown wire dtype {name!r}; expected one of {supported}."
            )
        return dtype

    @staticmethod
    def tensor_to_byte_view(tensor: torch.Tensor) -> tuple[torch.Tensor, memoryview]:
        """Return a CPU contiguous uint8 tensor owner and its zero-copy byte view."""
        flat = tensor.detach().cpu().contiguous().reshape(-1)
        if flat.numel() == 0:
            empty = torch.empty(0, dtype=torch.uint8)
            return empty, memoryview(b"")
        u8 = flat.view(torch.uint8)
        return u8, memoryview(u8.numpy()).cast("B")

    @staticmethod
    def _validate_shape_and_nbytes(
        shape: Any,
        itemsize: int,
        nbytes: int,
    ) -> tuple[int, ...]:
        if not isinstance(shape, (list, tuple)) or any(
            not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in shape
        ):
            raise ValueError(
                f"Expected shape to be a sequence of non-negative ints, got {shape!r}."
            )
        expected_nbytes = math.prod(shape) * itemsize
        if expected_nbytes != nbytes:
            raise ValueError(
                f"Payload size mismatch for shape {list(shape)} (itemsize={itemsize}): "
                f"expected {expected_nbytes} bytes, got {nbytes}."
            )
        return tuple(shape)

    @classmethod
    def tensor_from_buffer(
        cls,
        buf: bytearray | memoryview,
        *,
        dtype: torch.dtype,
        shape: list[int] | tuple[int, ...],
        offset: int,
        nbytes: int,
    ) -> torch.Tensor:
        """Reconstruct a PyTorch tensor directly over a writable byte buffer."""
        valid_shape = cls._validate_shape_and_nbytes(shape, dtype.itemsize, nbytes)
        if nbytes == 0:
            return torch.empty(valid_shape, dtype=dtype)
        raw = torch.frombuffer(buf, dtype=torch.uint8, count=nbytes, offset=offset)
        return raw.view(dtype).reshape(valid_shape)

    @staticmethod
    def _load_native_tensor_codec(codec_name: str) -> Any | None:
        """Lazily bind RLinf collective's ctypes LZ4/Zstd tensor codec when available."""
        try:
            from ..collective.tensor_compression import (
                LZ4TensorCodec,
                ZstdTensorCodec,
            )

            if codec_name == "lz4":
                return LZ4TensorCodec(acceleration=1)
            if codec_name == "zstd":
                return ZstdTensorCodec(level=1)
        except Exception:
            return None
        return None

    @staticmethod
    def _sync_device_stream(device: torch.device) -> None:
        accel = getattr(torch, "accelerator", None)
        if accel is not None and callable(getattr(accel, "current_stream", None)):
            accel.current_stream(device).synchronize()
            return
        mod = getattr(torch, device.type, None)
        if mod is not None:
            if callable(getattr(mod, "current_stream", None)):
                mod.current_stream(device).synchronize()
            elif callable(getattr(mod, "synchronize", None)):
                mod.synchronize(device)

    def __init__(
        self,
        compression: CompressionCodec = "none",
        min_compress_bytes: int = 4096,
        max_decompressed_bytes: int = 256 * 1024 * 1024,
        d2h_ring_bytes: int = 8 * 1024 * 1024,
        *,
        strict_types: bool = False,
    ) -> None:
        """Initialize the binary frame codec.

        Args:
            compression: Optional payload compression (``"none"``, ``"lz4"``,
                or ``"zstd"``).
            min_compress_bytes: Minimum raw byte size before applying
                compression to a tensor or array buffer.
            max_decompressed_bytes: Maximum allowed raw tensor/array payload
                size in bytes during decoding.
            d2h_ring_bytes: Capacity of the lazily allocated pinned host
                staging ring used to batch accelerator-to-host tensor copies.
            strict_types: When ``True``, only encode exact built-in container
                and scalar types plus CPU tensors without autograd state so
                callers that fall back to pickle preserve subclasses, device
                placement, and ``requires_grad``.

        Raises:
            ValueError: If ``compression`` is invalid or size bounds are
                negative.
        """
        if compression not in ("none", "lz4", "zstd"):
            raise ValueError(
                f"Expected compression in ('none', 'lz4', 'zstd'), got {compression!r}."
            )
        if min_compress_bytes < 0:
            raise ValueError(
                f"Expected min_compress_bytes >= 0, got {min_compress_bytes}."
            )
        if max_decompressed_bytes <= 0:
            raise ValueError(
                f"Expected max_decompressed_bytes > 0, got {max_decompressed_bytes}."
            )
        if d2h_ring_bytes <= 0:
            raise ValueError(f"Expected d2h_ring_bytes > 0, got {d2h_ring_bytes}.")
        self.compression: CompressionCodec = compression
        self.min_compress_bytes = min_compress_bytes
        self.max_decompressed_bytes = max_decompressed_bytes
        self.strict_types = strict_types
        self._d2h_ring_bytes = d2h_ring_bytes
        self._d2h_ring: StagingRingBuffer | None = None
        self._native_codecs: dict[str, Any | None] = {}
        self._zstd_lock = threading.Lock()
        self._dataclass_registry: dict[str, type[Any]] = {}
        self._dataclass_names: dict[type[Any], str] = {}

    def register_dataclass(
        self, cls: type[Any], *, name: str | None = None
    ) -> type[Any]:
        """Register a dataclass type on this codec instance without global state.

        Args:
            cls: Dataclass type to allow on this codec.
            name: Optional stable wire name. Defaults to ``module.qualname``.

        Returns:
            The registered dataclass type.

        Raises:
            TypeError: If ``cls`` is not a dataclass type.
        """
        if not (dataclasses.is_dataclass(cls) and isinstance(cls, type)):
            raise TypeError(f"Expected a dataclass type, got {cls!r}.")
        wire_name = name or f"{cls.__module__}.{cls.__qualname__}"
        self._dataclass_registry[wire_name] = cls
        self._dataclass_names[cls] = wire_name
        return cls

    def _get_native_codec(self, codec_name: str) -> Any | None:
        if codec_name not in self._native_codecs:
            self._native_codecs[codec_name] = self._load_native_tensor_codec(codec_name)
        return self._native_codecs[codec_name]

    def _resolve_dataclass_name(self, cls: type[Any]) -> str | None:
        return self._dataclass_names.get(cls) or self._GLOBAL_DATACLASS_NAMES.get(cls)

    def _resolve_dataclass_type(self, name: str) -> type[Any] | None:
        return self._dataclass_registry.get(name) or self._GLOBAL_DATACLASSES.get(name)

    def _stage_device_tensors(
        self,
        payload: Any,
        *,
        skip_ids: set[int] | None = None,
    ) -> tuple[dict[int, tuple[Any, memoryview]], list[Any]]:
        """Batch-copy all non-CPU tensors in ``payload`` with one stream sync."""
        device_tensors: dict[int, torch.Tensor] = {}

        def _collect(obj: Any) -> None:
            if isinstance(obj, torch.Tensor):
                if (
                    obj.device.type != "cpu"
                    and obj.numel() > 0
                    and (skip_ids is None or id(obj) not in skip_ids)
                ):
                    device_tensors.setdefault(id(obj), obj)
            elif isinstance(obj, dict):
                for v in obj.values():
                    _collect(v)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    _collect(v)
            elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
                for field in dataclasses.fields(obj):
                    _collect(getattr(obj, field.name))

        _collect(payload)
        if not device_tensors:
            return {}, []

        total_bytes = sum(t.numel() * t.element_size() for t in device_tensors.values())
        if self._d2h_ring is None:
            self._d2h_ring = StagingRingBuffer(self._d2h_ring_bytes, pinned=True)

        lease = self._d2h_ring.try_acquire(total_bytes)
        if lease is not None:
            staging_tensor = lease.tensor
            staging_mv = lease.view
            extra_owners: list[Any] = [lease]
        else:
            staging_tensor = torch.empty(total_bytes, dtype=torch.uint8)
            staging_mv = memoryview(staging_tensor.numpy()).cast("B")
            extra_owners = [staging_tensor]

        staged: dict[int, tuple[Any, memoryview]] = {}
        devices_to_sync: dict[str, torch.device] = {}
        pos = 0
        try:
            for tid, tensor in device_tensors.items():
                flat_u8 = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
                nbytes = flat_u8.numel()
                end = pos + nbytes
                staging_slice = staging_tensor[pos:end]
                staging_slice.copy_(flat_u8, non_blocking=True)
                staged[tid] = (staging_slice, staging_mv[pos:end])
                devices_to_sync[str(tensor.device)] = tensor.device
                pos = end
            for dev in devices_to_sync.values():
                self._sync_device_stream(dev)
        except BaseException:
            if lease is not None:
                lease.release()
            raise

        return staged, extra_owners

    @staticmethod
    def find_direct_tensor_device(
        payload: Any,
        *,
        threshold_bytes: int = 64 * 1024,
    ) -> torch.device | None:
        """Return the device of the first qualifying non-CPU tensor in ``payload``."""
        stack: list[Any] = [payload]
        while stack:
            obj = stack.pop()
            if isinstance(obj, torch.Tensor):
                if (
                    obj.device.type != "cpu"
                    and obj.numel() * obj.element_size() >= threshold_bytes
                ):
                    return obj.device
            elif isinstance(obj, dict):
                stack.extend(obj.values())
            elif isinstance(obj, (list, tuple)):
                stack.extend(obj)
            elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
                for field in dataclasses.fields(obj):
                    stack.append(getattr(obj, field.name))
        return None

    def encode_chunks(
        self,
        payload: Any,
        *,
        shm_pool: Any | None = None,
        shm_threshold_bytes: int = 4096,
        shm_refs_out: list[Any] | None = None,
        direct_tensors_out: list[torch.Tensor] | None = None,
        direct_threshold_bytes: int = 64 * 1024,
        direct_device_type: str | None = None,
        has_accel_out: list[bool] | None = None,
    ) -> tuple[list[bytes | memoryview], int, list[Any]]:
        """Encode ``payload`` into gather-write chunks without concatenating tensors.

        Unsupported object types fail with ``TypeError``; pickle fallback is
        intentionally disabled. Optionally offloads qualifying tensors into
        ``shm_pool`` (same-host zero-copy POSIX SHM) or ``direct_tensors_out``
        (GPU-to-GPU direct P2P channels).

        Args:
            payload: Nested Python object containing primitives, dicts, lists,
                tuples, ``torch.Tensor``, and ``numpy.ndarray``.
            shm_pool: Optional :class:`SHMBufferPool` for zero-copy same-host
                tensor offload.
            shm_threshold_bytes: Minimum tensor byte size to offload into SHM.
            shm_refs_out: Optional list populated with allocated SHM refs.
            direct_tensors_out: Optional list populated with device tensors
                bypassing D2H for direct GPU-to-GPU P2P transfer.
            direct_threshold_bytes: Minimum tensor byte size for direct P2P.
            direct_device_type: Required tensor device type (e.g. ``"cuda"`` or
                ``"cpu"``) for direct P2P offload.
            has_accel_out: Optional list populated with ``True`` if any encoded
                non-CPU tensor meets ``direct_threshold_bytes``.

        Returns:
            Tuple of ``(chunks, total_bytes, owners)`` where ``owners`` must
            remain alive until all ``memoryview`` chunks have been transmitted.
        """
        direct_ids: set[int] | None = None
        if direct_tensors_out is not None and direct_device_type is not None:
            direct_ids = set()

            def _scan_direct(obj: Any) -> None:
                if isinstance(obj, torch.Tensor):
                    if (
                        obj.device.type == direct_device_type
                        and obj.numel() * obj.element_size() >= direct_threshold_bytes
                    ):
                        direct_ids.add(id(obj))
                elif isinstance(obj, dict):
                    for v in obj.values():
                        _scan_direct(v)
                elif isinstance(obj, (list, tuple)):
                    for v in obj:
                        _scan_direct(v)
                elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
                    for field in dataclasses.fields(obj):
                        _scan_direct(getattr(obj, field.name))

            _scan_direct(payload)

        data_chunks: list[bytes | memoryview] = []
        if self.strict_types:
            staged_d2h: dict[int, tuple[Any, memoryview]] = {}
            d2h_owners: list[Any] = []
        else:
            staged_d2h, d2h_owners = self._stage_device_tensors(
                payload, skip_ids=direct_ids
            )
        if has_accel_out is not None and (
            bool(direct_ids)
            or any(len(mv) >= direct_threshold_bytes for _t, mv in staged_d2h.values())
        ):
            has_accel_out.append(True)
        owners: list[Any] = list(d2h_owners)
        allocated_shm_refs: list[Any] = []
        cursor = 0

        def _append_blob(
            mv: memoryview,
            owner: Any,
        ) -> tuple[int, int, str]:
            nonlocal cursor
            raw_len = len(mv)
            if raw_len == 0:
                return cursor, 0, "none"
            if self.compression != "none" and raw_len >= self.min_compress_bytes:
                comp_chunk, comp_owner = self._compress(mv, owner)
                if len(comp_chunk) < raw_len:
                    offset = cursor
                    data_chunks.append(comp_chunk)
                    if comp_owner is not None:
                        owners.append(comp_owner)
                    cursor += len(comp_chunk)
                    return offset, len(comp_chunk), self.compression
            offset = cursor
            data_chunks.append(mv)
            owners.append(owner)
            cursor += raw_len
            return offset, raw_len, "none"

        strict = self.strict_types

        def _validate_dict_key(key: Any) -> Any:
            if key is None:
                return key
            if strict:
                ktype = type(key)
                if ktype in (str, bytes, bool):
                    return key
                if ktype is int:
                    if -(1 << 63) <= key < (1 << 64):
                        return key
                    raise TypeError(
                        "Integer dict key exceeds MessagePack 64-bit range."
                    )
                raise TypeError(
                    f"BinaryFrameCodec(strict_types=True) rejects dict key of type {ktype.__name__}."
                )
            if isinstance(key, (str, bytes, bool)):
                return key
            if isinstance(key, int):
                if -(1 << 63) <= key < (1 << 64):
                    return key
                raise TypeError("Integer dict key exceeds MessagePack 64-bit range.")
            raise TypeError(
                f"BinaryFrameCodec only supports scalar dict keys (str, int, bytes, bool, None); "
                f"got {type(key).__name__}."
            )

        marker_key = self._MARKER_KEY

        def _transform(obj: Any) -> Any:
            if obj is None:
                return None
            obj_type = type(obj)
            if obj_type in (bool, float, str, bytes) or (
                not strict and isinstance(obj, (bool, float, str, bytes))
            ):
                return obj
            if obj_type is int or (not strict and isinstance(obj, int)):
                if -(1 << 63) <= obj < (1 << 64):
                    return obj
                return {marker_key: "bigint", "v": str(obj)}
            if not strict and isinstance(obj, np.generic):
                return obj.item()
            if obj_type is torch.Tensor or (
                not strict and isinstance(obj, torch.Tensor)
            ):
                if strict and (obj.device.type != "cpu" or obj.requires_grad):
                    raise TypeError(
                        "BinaryFrameCodec(strict_types=True) rejects non-CPU or "
                        "requires_grad tensors to preserve device and autograd metadata."
                    )
                dtype_name = self.dtype_to_wire_name(obj.dtype)
                if direct_ids is not None and id(obj) in direct_ids:
                    assert direct_tensors_out is not None
                    idx = len(direct_tensors_out)
                    direct_tensors_out.append(obj.detach().contiguous())
                    return {
                        marker_key: "direct",
                        "idx": idx,
                        "dtype": dtype_name,
                        "shape": list(obj.shape),
                    }
                staged_hit = staged_d2h.get(id(obj))
                if staged_hit is not None:
                    owner, mv = staged_hit
                else:
                    owner, mv = self.tensor_to_byte_view(obj)
                raw_nbytes = len(mv)
                if shm_pool is not None and raw_nbytes >= shm_threshold_bytes:
                    try:
                        ref = shm_pool.put_view(
                            mv, dtype_name=dtype_name, shape=tuple(obj.shape)
                        )
                        allocated_shm_refs.append(ref)
                        return {
                            marker_key: "shm",
                            "pool": ref.pool_name,
                            "dtype": dtype_name,
                            "shape": list(obj.shape),
                            "offset": ref.offset,
                            "nbytes": ref.nbytes,
                        }
                    except MemoryError:
                        # Fall back seamlessly to inline bytes when SHM is full.
                        pass
                offset, stored_nbytes, codec_name = _append_blob(mv, owner)
                return {
                    marker_key: "tensor",
                    "dtype": dtype_name,
                    "shape": list(obj.shape),
                    "offset": offset,
                    "nbytes": stored_nbytes,
                    "raw_nbytes": raw_nbytes,
                    "codec": codec_name,
                }
            if obj_type is np.ndarray or (not strict and isinstance(obj, np.ndarray)):
                if obj.dtype.hasobject:
                    raise TypeError(
                        "BinaryFrameCodec refuses object-dtype NumPy arrays; "
                        "pickle fallback is disabled."
                    )
                arr = np.ascontiguousarray(obj)
                mv = (
                    memoryview(b"")
                    if arr.nbytes == 0
                    else memoryview(arr.reshape(-1)).cast("B")
                )
                raw_nbytes = len(mv)
                offset, stored_nbytes, codec_name = _append_blob(mv, arr)
                return {
                    marker_key: "ndarray",
                    "dtype": arr.dtype.str,
                    "shape": list(arr.shape),
                    "offset": offset,
                    "nbytes": stored_nbytes,
                    "raw_nbytes": raw_nbytes,
                    "codec": codec_name,
                }
            if not strict and isinstance(obj, (bytearray, memoryview)):
                raw = bytes(obj)
                return raw
            if obj_type is dict or (not strict and isinstance(obj, dict)):
                if marker_key in obj:
                    raise ValueError(
                        f"Reserved wire marker key {marker_key!r} cannot appear in user dicts."
                    )
                return {_validate_dict_key(k): _transform(v) for k, v in obj.items()}
            if obj_type is list or (not strict and isinstance(obj, list)):
                return [_transform(v) for v in obj]
            if obj_type is torch.dtype or (not strict and isinstance(obj, torch.dtype)):
                return {marker_key: "dtype", "v": self.dtype_to_wire_name(obj)}
            if obj_type is torch.Size or (not strict and isinstance(obj, torch.Size)):
                return {marker_key: "size", "v": list(obj)}
            if obj_type is tuple or (not strict and isinstance(obj, tuple)):
                return {marker_key: "tuple", "v": [_transform(v) for v in obj]}
            if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
                dc_type = type(obj)
                wire_name = self._resolve_dataclass_name(dc_type)
                if wire_name is None:
                    raise TypeError(
                        f"BinaryFrameCodec cannot encode unregistered dataclass "
                        f"{dc_type.__name__}; register it with BinaryFrameCodec.register_wire_dataclass()."
                    )
                return {
                    marker_key: "dataclass",
                    "type": wire_name,
                    "fields": {
                        field.name: _transform(getattr(obj, field.name))
                        for field in dataclasses.fields(obj)
                    },
                }
            raise TypeError(
                f"BinaryFrameCodec cannot encode object of type {type(obj).__name__}; "
                "pickle fallback is disabled."
            )

        try:
            header_obj = _transform(payload)
            header_bytes = msgpack.packb(header_obj, use_bin_type=True)
        except BaseException:
            for item in d2h_owners:
                if isinstance(item, RingBufferLease):
                    item.release()
            if shm_pool is not None:
                for ref in allocated_shm_refs:
                    try:
                        shm_pool.release(ref)
                    except Exception:
                        pass
            raise
        if shm_refs_out is not None:
            shm_refs_out.extend(allocated_shm_refs)
        prefix = self._PREFIX_STRUCT.pack(self._FRAME_MAGIC, len(header_bytes))
        chunks: list[bytes | memoryview] = [prefix, header_bytes, *data_chunks]
        total_bytes = len(prefix) + len(header_bytes) + cursor
        return chunks, total_bytes, owners

    def encode_frame(
        self,
        payload: Any,
        *,
        ring: StagingRingBuffer | None = None,
        coalesce_threshold: int = 256 * 1024,
        shm_pool: Any | None = None,
        shm_threshold_bytes: int = 4096,
        direct_threshold_bytes: int = 64 * 1024,
        direct_device_type: str | None = None,
    ) -> EncodedFrame:
        """Encode ``payload`` into a ring-coalesced small frame or gather chunks.

        Frames up to ``coalesce_threshold`` bytes are packed into one contiguous
        slice (borrowed from ``ring`` when space is available, avoiding heap
        allocations and multi-chunk socket write overhead). Larger frames stay
        in zero-copy gather-write form so large tensors are never copied twice.

        Args:
            payload: Nested Python object to encode.
            ring: Optional reusable :class:`StagingRingBuffer` for small frames.
            coalesce_threshold: Maximum frame byte size to coalesce into one
                contiguous view.
            shm_pool: Optional :class:`SHMBufferPool` for same-host tensor offload.
            shm_threshold_bytes: Minimum tensor byte size to offload into SHM.
            direct_threshold_bytes: Minimum tensor byte size for direct P2P offload.
            direct_device_type: When set (e.g. ``"cuda"``), matching tensors above
                ``direct_threshold_bytes`` are returned in ``frame.direct_tensors``
                without D2H copy.

        Returns:
            :class:`EncodedFrame` context manager owning any borrowed ring leases.
        """
        shm_refs: list[Any] = []
        direct_tensors: list[torch.Tensor] | None = (
            [] if direct_device_type is not None else None
        )
        has_accel_out: list[bool] = []
        chunks, total_bytes, owners = self.encode_chunks(
            payload,
            shm_pool=shm_pool,
            shm_threshold_bytes=shm_threshold_bytes,
            shm_refs_out=shm_refs,
            direct_tensors_out=direct_tensors,
            direct_threshold_bytes=direct_threshold_bytes,
            direct_device_type=direct_device_type,
            has_accel_out=has_accel_out,
        )
        has_accel = bool(has_accel_out)
        owner_leases = [o for o in owners if isinstance(o, RingBufferLease)]
        if total_bytes <= coalesce_threshold:
            wire_lease = ring.try_acquire(total_bytes) if ring is not None else None
            try:
                if wire_lease is not None:
                    dest = wire_lease.view
                    pos = 0
                    for chunk in chunks:
                        end = pos + len(chunk)
                        dest[pos:end] = chunk
                        pos = end
                    return EncodedFrame(
                        body=dest,
                        chunks=[dest],
                        total_bytes=total_bytes,
                        leases=[wire_lease],
                        owners=[],
                        shm_refs=shm_refs,
                        direct_tensors=direct_tensors,
                        has_accelerator_tensor=has_accel,
                    )
                buf = bytearray(total_bytes)
                pos = 0
                for chunk in chunks:
                    end = pos + len(chunk)
                    buf[pos:end] = chunk
                    pos = end
                mv = memoryview(buf)
                return EncodedFrame(
                    body=mv,
                    chunks=[mv],
                    total_bytes=total_bytes,
                    leases=[],
                    owners=[buf],
                    shm_refs=shm_refs,
                    direct_tensors=direct_tensors,
                    has_accelerator_tensor=has_accel,
                )
            except BaseException:
                if wire_lease is not None:
                    wire_lease.release()
                if shm_pool is not None:
                    for ref in shm_refs:
                        try:
                            shm_pool.release(ref)
                        except Exception:
                            pass
                raise
            finally:
                for lease in owner_leases:
                    lease.release()

        return EncodedFrame(
            body=None,
            chunks=chunks,
            total_bytes=total_bytes,
            leases=owner_leases,
            owners=owners,
            shm_refs=shm_refs,
            direct_tensors=direct_tensors,
            has_accelerator_tensor=has_accel,
        )

    def encode(self, payload: Any) -> bytearray:
        """Encode ``payload`` into a single contiguous ``bytearray``.

        Args:
            payload: Nested Python object to encode.

        Returns:
            Encoded binary frame buffer.
        """
        chunks, total_bytes, owners = self.encode_chunks(payload)
        try:
            out = bytearray(total_bytes)
            pos = 0
            for chunk in chunks:
                end = pos + len(chunk)
                out[pos:end] = chunk
                pos = end
            return out
        finally:
            for item in owners:
                if isinstance(item, RingBufferLease):
                    item.release()
            owners.clear()

    def decode(
        self,
        buffer: bytearray | memoryview | bytes | torch.Tensor | np.ndarray,
        *,
        allow_shm: bool = False,
        shm_pools: dict[str, Any] | None = None,
        shm_copy: bool = True,
        shm_refs_out: list[Any] | None = None,
        direct_tensors: list[torch.Tensor] | None = None,
    ) -> Any:
        """Decode a binary frame back into Python objects, tensors, and arrays.

        Args:
            buffer: Complete encoded binary frame. Passing a writable
                ``bytearray``, ``memoryview``, ``np.ndarray``, or CPU ``uint8``
                ``torch.Tensor`` enables zero-copy tensor reconstruction.
            allow_shm: Whether to permit ``"shm"`` shared-memory tensor
                markers. Must only be enabled on trusted same-host local
                transports (such as UDS).
            shm_pools: Optional cache mapping pool name to attached
                :class:`SHMBufferPool` for resolving same-host SHM tensor refs.
            shm_copy: Whether to clone tensors reconstructed from SHM so slots
                can be immediately reclaimed safely.
            shm_refs_out: Optional list populated with decoded
                :class:`SHMTensorRef` entries for piggybacked slot release.
            direct_tensors: Optional list of tensors already received via a
                direct GPU-to-GPU P2P channel.

        Returns:
            Decoded Python object with reconstructed ``torch.Tensor`` and
            ``numpy.ndarray`` leaves.

        Raises:
            ValueError: If the frame magic, header length, or payload slice
                bounds are invalid.
        """
        raw_tensor: torch.Tensor | None = None
        owned_buf: Any = None
        if isinstance(buffer, torch.Tensor):
            if (
                buffer.device.type != "cpu"
                or buffer.dtype != torch.uint8
                or not buffer.is_contiguous()
            ):
                raise ValueError(
                    "Tensor decode buffer must be a contiguous CPU uint8 tensor."
                )
            raw_tensor = buffer.reshape(-1)
            raw_mv = (
                memoryview(b"")
                if raw_tensor.numel() == 0
                else memoryview(raw_tensor.numpy()).cast("B")
            )
            owned_buf = raw_mv
        elif (
            isinstance(buffer, np.ndarray)
            and buffer.flags.writeable
            and buffer.flags.c_contiguous
        ):
            owned_buf = buffer
            raw_mv = memoryview(buffer).cast("B")
        elif isinstance(buffer, bytearray):
            owned_buf = buffer
            raw_mv = memoryview(buffer).cast("B")
        elif isinstance(buffer, memoryview) and not buffer.readonly:
            owned_buf = buffer
            raw_mv = buffer.cast("B")
        else:
            owned_buf = bytearray(buffer)
            raw_mv = memoryview(owned_buf).cast("B")

        total_len = len(raw_mv)
        if total_len < self._PREFIX_STRUCT.size:
            raise ValueError(
                f"Binary frame too short: expected at least {self._PREFIX_STRUCT.size} "
                f"bytes, got {total_len}."
            )
        magic, header_len = self._PREFIX_STRUCT.unpack_from(raw_mv, 0)
        if magic != self._FRAME_MAGIC:
            raise ValueError(
                f"Invalid binary frame magic: expected {self._FRAME_MAGIC!r}, got {magic!r}."
            )
        data_base = self._PREFIX_STRUCT.size + header_len
        if data_base > total_len:
            raise ValueError(
                f"Corrupt binary frame header length {header_len} exceeds "
                f"buffer size {total_len}."
            )
        header_obj = msgpack.unpackb(
            raw_mv[self._PREFIX_STRUCT.size : data_base],
            raw=False,
            strict_map_key=False,
        )
        payload_len = total_len - data_base

        def _validate_desc(desc: dict[str, Any]) -> tuple[int, int, int, str]:
            offset = desc["offset"]
            stored_nbytes = desc["nbytes"]
            raw_nbytes = desc["raw_nbytes"]
            codec_name = desc["codec"]
            if (
                not isinstance(offset, int)
                or not isinstance(stored_nbytes, int)
                or not isinstance(raw_nbytes, int)
                or offset < 0
                or stored_nbytes < 0
                or raw_nbytes < 0
                or raw_nbytes > self.max_decompressed_bytes
                or offset + stored_nbytes > payload_len
            ):
                raise ValueError(
                    f"Binary frame slice [{offset}:{offset + stored_nbytes}] "
                    f"(raw_nbytes={raw_nbytes}) out of bounds for payload size {payload_len}."
                )
            if codec_name == "none" and raw_nbytes != stored_nbytes:
                raise ValueError(
                    f"Uncompressed frame mismatch: raw_nbytes={raw_nbytes} "
                    f"!= stored nbytes={stored_nbytes}."
                )
            return offset, stored_nbytes, raw_nbytes, codec_name

        def _reconstruct_tensor(desc: dict[str, Any]) -> torch.Tensor:
            dtype = self.wire_name_to_dtype(desc["dtype"])
            offset, stored_nbytes, raw_nbytes, codec_name = _validate_desc(desc)
            valid_shape = self._validate_shape_and_nbytes(
                desc["shape"], dtype.itemsize, raw_nbytes
            )
            if raw_nbytes == 0:
                return torch.empty(valid_shape, dtype=dtype)
            abs_offset = data_base + offset
            if codec_name == "none":
                if raw_tensor is not None and abs_offset % dtype.itemsize == 0:
                    return (
                        raw_tensor[abs_offset : abs_offset + raw_nbytes]
                        .view(dtype)
                        .reshape(valid_shape)
                    )
                return self.tensor_from_buffer(
                    owned_buf,
                    dtype=dtype,
                    shape=valid_shape,
                    offset=abs_offset,
                    nbytes=raw_nbytes,
                )
            src_u8 = (
                raw_tensor[abs_offset : abs_offset + stored_nbytes]
                if raw_tensor is not None
                else None
            )
            dst_u8 = self._decompress_to_u8_tensor(
                raw_mv[abs_offset : abs_offset + stored_nbytes],
                src_u8,
                codec_name,
                raw_nbytes,
            )
            return dst_u8.view(dtype).reshape(valid_shape)

        def _reconstruct_ndarray(desc: dict[str, Any]) -> np.ndarray:
            dtype = np.dtype(desc["dtype"])
            if dtype.hasobject or dtype.itemsize <= 0:
                raise ValueError(
                    f"Refusing unsupported ndarray dtype {desc['dtype']!r}."
                )
            offset, stored_nbytes, raw_nbytes, codec_name = _validate_desc(desc)
            valid_shape = self._validate_shape_and_nbytes(
                desc["shape"], dtype.itemsize, raw_nbytes
            )
            if raw_nbytes == 0:
                return np.empty(valid_shape, dtype=dtype)
            abs_offset = data_base + offset
            count = raw_nbytes // dtype.itemsize
            if codec_name == "none":
                return np.frombuffer(
                    owned_buf,
                    dtype=dtype,
                    count=count,
                    offset=abs_offset,
                ).reshape(valid_shape)
            src_u8 = (
                raw_tensor[abs_offset : abs_offset + stored_nbytes]
                if raw_tensor is not None
                else None
            )
            dst_u8 = self._decompress_to_u8_tensor(
                raw_mv[abs_offset : abs_offset + stored_nbytes],
                src_u8,
                codec_name,
                raw_nbytes,
            )
            return np.frombuffer(
                memoryview(dst_u8.numpy()).cast("B"),
                dtype=dtype,
                count=count,
                offset=0,
            ).reshape(valid_shape)

        marker_key = self._MARKER_KEY

        def _reconstruct(obj: Any) -> Any:
            if isinstance(obj, dict):
                kind = obj.get(marker_key)
                if kind == "tensor":
                    return _reconstruct_tensor(obj)
                if kind == "ndarray":
                    return _reconstruct_ndarray(obj)
                if kind == "shm":
                    if not allow_shm:
                        raise ValueError(
                            "Refusing SHM tensor marker on non-local transport "
                            "(allow_shm=False)."
                        )
                    from .shm import SHMBufferPool, SHMTensorRef

                    pool_name = str(obj["pool"])
                    offset = int(obj["offset"])
                    nbytes = int(obj["nbytes"])
                    dtype_name = str(obj["dtype"])
                    dtype = self.wire_name_to_dtype(dtype_name)
                    if offset < 0 or nbytes < 0 or nbytes > self.max_decompressed_bytes:
                        raise ValueError(
                            f"SHM tensor bounds invalid: offset={offset}, nbytes={nbytes}, "
                            f"max={self.max_decompressed_bytes}."
                        )
                    valid_shape = self._validate_shape_and_nbytes(
                        obj["shape"], dtype.itemsize, nbytes
                    )
                    ref = SHMTensorRef(
                        pool_name=pool_name,
                        offset=offset,
                        nbytes=nbytes,
                        dtype=dtype_name,
                        shape=valid_shape,
                    )
                    if shm_pools is not None:
                        pool = shm_pools.get(pool_name)
                        if pool is None:
                            pool = SHMBufferPool.attach(pool_name)
                            shm_pools[pool_name] = pool
                        tensor = pool.get_tensor(ref, copy=shm_copy)
                    else:
                        pool = SHMBufferPool.attach(pool_name)
                        try:
                            tensor = pool.get_tensor(ref, copy=True)
                        finally:
                            pool.close()
                    if shm_refs_out is not None:
                        shm_refs_out.append(ref)
                    return tensor
                if kind == "direct":
                    if direct_tensors is None:
                        raise ValueError(
                            "Frame references direct P2P tensors but none were provided."
                        )
                    idx = int(obj["idx"])
                    if idx < 0 or idx >= len(direct_tensors):
                        raise ValueError(
                            f"Direct tensor index {idx} out of range (len={len(direct_tensors)})."
                        )
                    return direct_tensors[idx]
                if kind == "tuple":
                    return tuple(_reconstruct(v) for v in obj["v"])
                if kind == "size":
                    return torch.Size(int(d) for d in obj["v"])
                if kind == "dtype":
                    return self.wire_name_to_dtype(str(obj["v"]))
                if kind == "bigint":
                    return int(obj["v"])
                if kind == "dataclass":
                    wire_name = str(obj["type"])
                    dc_cls = self._resolve_dataclass_type(wire_name)
                    if dc_cls is None:
                        raise ValueError(
                            f"Refusing unregistered wire dataclass {wire_name!r}; "
                            "register it with BinaryFrameCodec.register_wire_dataclass()."
                        )
                    inst = object.__new__(dc_cls)
                    fields_map = obj["fields"]
                    for field in dataclasses.fields(dc_cls):
                        if field.name not in fields_map:
                            raise ValueError(
                                f"Missing field {field.name!r} for dataclass {wire_name!r}."
                            )
                        object.__setattr__(
                            inst, field.name, _reconstruct(fields_map[field.name])
                        )
                    return inst
                if kind is not None:
                    raise ValueError(f"Unknown binary frame marker type {kind!r}.")
                return {k: _reconstruct(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_reconstruct(v) for v in obj]
            return obj

        try:
            return _reconstruct(header_obj)
        finally:
            raw_tensor = None
            owned_buf = None
            raw_mv = None
            header_obj = None

    def _compress(
        self, view: memoryview, owner: Any
    ) -> tuple[bytes | memoryview, Any | None]:
        native = self._get_native_codec(self.compression)
        if native is not None and isinstance(owner, torch.Tensor):
            src_u8 = owner
            if src_u8.dtype != torch.uint8 or src_u8.device.type != "cpu":
                src_u8 = torch.frombuffer(view, dtype=torch.uint8)
            bound = native.compress_bound(len(view))
            if bound is not None and bound > 0:
                dst = torch.empty(bound, dtype=torch.uint8)
                if self.compression == "zstd":
                    with self._zstd_lock:
                        n = native.compress_into(src_u8, dst)
                else:
                    n = native.compress_into(src_u8, dst)
                return memoryview(dst[:n].numpy()).cast("B"), dst
        if self.compression == "lz4":
            try:
                import lz4.block as py_lz4_block
            except ImportError as exc:
                raise RuntimeError(
                    "Neither system liblz4 nor python lz4 is installed."
                ) from exc
            return py_lz4_block.compress(view, store_size=False), None
        if self.compression == "zstd":
            try:
                import zstandard as py_zstd
            except ImportError as exc:
                raise RuntimeError(
                    "Neither system libzstd nor python zstandard is installed."
                ) from exc
            return py_zstd.ZstdCompressor(level=1).compress(view), None
        raise ValueError(f"Unsupported compression codec {self.compression!r}.")

    def _decompress_to_u8_tensor(
        self,
        view: memoryview,
        src_u8: torch.Tensor | None,
        codec_name: str,
        raw_nbytes: int,
    ) -> torch.Tensor:
        native = self._get_native_codec(codec_name)
        if native is not None:
            src_tensor = (
                src_u8
                if src_u8 is not None
                else torch.frombuffer(
                    view if not view.readonly else bytearray(view),
                    dtype=torch.uint8,
                )
            )
            dst = torch.empty(raw_nbytes, dtype=torch.uint8)
            if codec_name == "zstd":
                with self._zstd_lock:
                    native.decompress_into(src_tensor, len(view), dst)
            else:
                native.decompress_into(src_tensor, len(view), dst)
            return dst
        if codec_name == "lz4":
            try:
                import lz4.block as py_lz4_block
            except ImportError as exc:
                raise RuntimeError(
                    "Neither system liblz4 nor python lz4 is installed."
                ) from exc
            raw = bytearray(py_lz4_block.decompress(view, uncompressed_size=raw_nbytes))
            return torch.frombuffer(raw, dtype=torch.uint8)
        if codec_name == "zstd":
            try:
                import zstandard as py_zstd
            except ImportError as exc:
                raise RuntimeError(
                    "Neither system libzstd nor python zstandard is installed."
                ) from exc
            raw = bytearray(
                py_zstd.ZstdDecompressor().decompress(view, max_output_size=raw_nbytes)
            )
            return torch.frombuffer(raw, dtype=torch.uint8)
        raise ValueError(f"Unknown wire compression codec {codec_name!r}.")
