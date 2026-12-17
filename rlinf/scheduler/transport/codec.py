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

"""Binary frame codec for nested Python objects, PyTorch tensors, and NumPy arrays.

Wire format::

    [4B magic b"RLF1"][4B uint32 LE header_len][MessagePack header][raw payload bytes...]

Tensor and array buffers are extracted from nested containers into contiguous
byte segments referenced by offset, shape, and dtype in the header, allowing
direct buffer-backed reconstruction on decode.
"""

from __future__ import annotations

import ctypes
import dataclasses
import math
import struct
import sys
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import msgpack

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional dependency
    _np = None

if TYPE_CHECKING:
    import numpy as np
    import torch

from .ring import RingBufferLease, StagingRingBuffer


def _loaded_torch() -> Any | None:
    """Return ``torch`` only when already imported in this process."""
    return sys.modules.get("torch")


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
    ) -> None:
        """Create an encoded frame wrapper.

        Args:
            body: Single contiguous ``memoryview`` when coalesced, else ``None``.
            chunks: Ordered gather-write chunks covering the full frame.
            total_bytes: Total serialized frame byte length.
            leases: Ring buffer leases to release after transmission.
            owners: Backing Python/tensor owners kept alive until release.
        """
        self.body = body
        self.chunks = chunks
        self.total_bytes = total_bytes
        self._leases = leases
        self._owners = owners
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
    """Encode and decode nested Python payloads with zero-copy tensor slabs.

    Nested ``torch.Tensor`` and ``numpy.ndarray`` leaves are replaced with
    lightweight descriptors in a MessagePack header, and their raw bytes are
    appended directly after the header. Custom Python leaves fall back
    automatically to leaf-level pickle without serializing sibling tensors.
    """

    CONTENT_TYPE: ClassVar[str] = "application/x-rlinf-frame"
    _FRAME_MAGIC: ClassVar[bytes] = b"RLF1"
    _PREFIX_STRUCT: ClassVar[struct.Struct] = struct.Struct("<4sI")
    _MARKER_KEY: ClassVar[str] = "__rlf__"
    _MARKER_BYTES: ClassVar[bytes] = b"__rlf__"
    _FAST_SCALARS: ClassVar[frozenset[type]] = frozenset(
        (int, float, str, bytes, bool, type(None))
    )
    _FAST_SCALAR_KEYS: ClassVar[frozenset[type]] = frozenset(
        (str, int, bytes, bool, type(None))
    )
    _DTYPE_TO_NAME: ClassVar[dict[Any, str]] = {}
    _NAME_TO_DTYPE: ClassVar[dict[str, Any]] = {}
    _DTYPE_MAPS_LOCK: ClassVar[threading.Lock] = threading.Lock()
    _CACHE_MISSING: ClassVar[object] = object()
    _MAX_TYPE_CACHE_SIZE: ClassVar[int] = 1024
    _TYPE_FIELDS_CACHE: ClassVar[dict[type[Any], tuple[str, ...] | None]] = {}
    _TYPE_WIRE_CACHE: ClassVar[dict[type[Any], bytes]] = {}
    _WIRE_TYPE_CACHE: ClassVar[dict[bytes, type[Any]]] = {}

    @staticmethod
    def _pickle_leaf(val: Any) -> bytes:
        """Serialize a leaf object or class reference via pickle (with cloudpickle fallback)."""
        import pickle

        try:
            return pickle.dumps(val, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            import cloudpickle

            return cloudpickle.dumps(val)

    @classmethod
    def _encode_type_ref(cls, target_cls: type[Any]) -> bytes:
        """Serialize a dataclass/Struct class reference with a bounded lookup cache."""
        cached = cls._TYPE_WIRE_CACHE.get(target_cls)
        if cached is not None:
            return cached
        raw = cls._pickle_leaf(target_cls)
        if len(cls._TYPE_WIRE_CACHE) >= cls._MAX_TYPE_CACHE_SIZE:
            cls._TYPE_WIRE_CACHE.clear()
        cls._TYPE_WIRE_CACHE[target_cls] = raw
        return raw

    @classmethod
    def _decode_type_ref(cls, raw: bytes) -> type[Any]:
        """Resolve a serialized class reference with a bounded lookup cache."""
        cached = cls._WIRE_TYPE_CACHE.get(raw)
        if cached is not None:
            return cached
        import pickle

        target_cls = pickle.loads(raw)
        if len(cls._WIRE_TYPE_CACHE) >= cls._MAX_TYPE_CACHE_SIZE:
            cls._WIRE_TYPE_CACHE.clear()
        cls._WIRE_TYPE_CACHE[raw] = target_cls
        return target_cls

    @classmethod
    def _ensure_dtype_maps(cls, torch_mod: Any) -> None:
        if cls._DTYPE_TO_NAME:
            return
        with cls._DTYPE_MAPS_LOCK:
            if cls._DTYPE_TO_NAME:
                return
            mapping: dict[Any, str] = {
                torch_mod.bool: "bool",
                torch_mod.uint8: "u8",
                torch_mod.int8: "i8",
                torch_mod.int16: "i16",
                torch_mod.int32: "i32",
                torch_mod.int64: "i64",
                torch_mod.float16: "f16",
                torch_mod.bfloat16: "bf16",
                torch_mod.float32: "f32",
                torch_mod.float64: "f64",
                torch_mod.complex64: "c64",
                torch_mod.complex128: "c128",
            }
            for attr, wire in (
                ("float8_e4m3fn", "f8_e4m3fn"),
                ("float8_e5m2", "f8_e5m2"),
            ):
                dtype_val = getattr(torch_mod, attr, None)
                if dtype_val is not None:
                    mapping[dtype_val] = wire
            cls._NAME_TO_DTYPE = {v: k for k, v in mapping.items()}
            cls._DTYPE_TO_NAME = mapping

    @classmethod
    def _require_torch(cls, operation: str) -> Any:
        """Return ``torch`` (importing lazily on demand) or raise ``ImportError``."""
        torch_mod = _loaded_torch()
        if torch_mod is None:
            try:
                import torch as torch_mod
            except ImportError as exc:
                raise ImportError(
                    f"PyTorch is required to {operation}; install 'torch' or exchange "
                    "plain Python / NumPy payloads instead."
                ) from exc
        cls._ensure_dtype_maps(torch_mod)
        return torch_mod

    @staticmethod
    def _require_numpy(operation: str) -> Any:
        """Return the imported ``numpy`` module or raise an actionable ``ImportError``."""
        if _np is None:
            raise ImportError(
                f"NumPy is required to {operation}; install 'numpy' or exchange "
                "plain Python payloads instead."
            )
        return _np

    @classmethod
    def _wire_struct_fields(cls, target: Any) -> tuple[str, ...] | None:
        """Return cached field names for a dataclass or ``msgspec.Struct``."""
        target_cls = target if isinstance(target, type) else type(target)
        cached = cls._TYPE_FIELDS_CACHE.get(target_cls, cls._CACHE_MISSING)
        if cached is not cls._CACHE_MISSING:
            return cached  # type: ignore[return-value]
        if dataclasses.is_dataclass(target_cls):
            fields: tuple[str, ...] | None = tuple(
                f.name for f in dataclasses.fields(target_cls)
            )
        else:
            struct_fields = getattr(target_cls, "__struct_fields__", None)
            fields = tuple(struct_fields) if struct_fields is not None else None
        if len(cls._TYPE_FIELDS_CACHE) >= cls._MAX_TYPE_CACHE_SIZE:
            cls._TYPE_FIELDS_CACHE.clear()
        cls._TYPE_FIELDS_CACHE[target_cls] = fields
        return fields

    @classmethod
    def _encode_numpy_dtype(cls, dtype: np.dtype) -> Any:
        """Serialize a NumPy dtype preserving byte order and structured fields."""
        if dtype.names is not None:
            return [
                [
                    list(f[0]) if isinstance(f[0], tuple) else f[0],
                    cls._encode_numpy_dtype(dtype.fields[f[0]][0])
                    if isinstance(f[1], list)
                    and isinstance(f[0], str)
                    and dtype.fields is not None
                    and f[0] in dtype.fields
                    else f[1],
                    *(
                        [list(f[2]) if isinstance(f[2], tuple) else f[2]]
                        if len(f) == 3
                        else []
                    ),
                ]
                for f in dtype.descr
            ]
        return dtype.str

    @classmethod
    def _decode_dtype_descr(cls, descr: list[Any]) -> list[tuple[Any, ...]]:
        out: list[tuple[Any, ...]] = []
        for field in descr:
            name = tuple(field[0]) if isinstance(field[0], list) else field[0]
            sub = (
                cls._decode_dtype_descr(field[1])
                if isinstance(field[1], list)
                else field[1]
            )
            if len(field) == 3:
                shape = tuple(field[2]) if isinstance(field[2], list) else field[2]
                out.append((name, sub, shape))
            else:
                out.append((name, sub))
        return out

    @classmethod
    def _decode_numpy_dtype(cls, spec: Any) -> np.dtype:
        """Restore a NumPy dtype serialized by :meth:`_encode_numpy_dtype`."""
        np_mod = cls._require_numpy("decode numpy.dtype")
        if isinstance(spec, list):
            return np_mod.dtype(cls._decode_dtype_descr(spec))
        return np_mod.dtype(spec)

    @classmethod
    def dtype_to_wire_name(cls, dtype: torch.dtype) -> str:
        """Map a PyTorch dtype to its stable wire name."""
        cls._require_torch("encode torch.dtype")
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
        cls._require_torch("decode torch.dtype")
        dtype = cls._NAME_TO_DTYPE.get(name)
        if dtype is None:
            supported = sorted(cls._NAME_TO_DTYPE)
            raise ValueError(
                f"Unknown wire dtype {name!r}; expected one of {supported}."
            )
        return dtype

    @classmethod
    def tensor_to_byte_view(
        cls, tensor: torch.Tensor
    ) -> tuple[torch.Tensor, memoryview]:
        """Return a CPU contiguous uint8 tensor owner and its zero-copy byte view."""
        torch_mod = cls._require_torch("encode torch.Tensor")
        flat = (
            tensor.detach().resolve_conj().resolve_neg().cpu().contiguous().reshape(-1)
        )
        if flat.numel() == 0:
            empty = torch_mod.empty(0, dtype=torch_mod.uint8)
            return empty, memoryview(b"")
        u8 = flat.view(torch_mod.uint8)
        if _np is not None:
            return u8, memoryview(u8.numpy()).cast("B")
        raw_buf = (ctypes.c_ubyte * u8.numel()).from_address(u8.data_ptr())
        return u8, memoryview(raw_buf).cast("B")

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
        torch_mod = cls._require_torch("decode torch.Tensor")
        valid_shape = cls._validate_shape_and_nbytes(shape, dtype.itemsize, nbytes)
        if nbytes == 0:
            return torch_mod.empty(valid_shape, dtype=dtype)
        raw = torch_mod.frombuffer(
            buf, dtype=torch_mod.uint8, count=nbytes, offset=offset
        )
        return raw.view(dtype).reshape(valid_shape)

    @staticmethod
    def _load_native_tensor_codec(codec_name: str) -> Any | None:
        """Lazily bind the transport layer's ctypes LZ4/Zstd tensor codec."""
        if _loaded_torch() is None:
            return None
        try:
            from .compression import (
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

    @classmethod
    def _sync_device_stream(cls, device: torch.device) -> None:
        torch_mod = cls._require_torch("synchronize accelerator stream")
        accel = getattr(torch_mod, "accelerator", None)
        if accel is not None and callable(getattr(accel, "current_stream", None)):
            accel.current_stream(device).synchronize()
            return
        mod = getattr(torch_mod, device.type, None)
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
        self._init_lock = threading.Lock()
        self._zstd_lock = threading.Lock()

    def _get_native_codec(self, codec_name: str) -> Any | None:
        if codec_name not in self._native_codecs:
            with self._init_lock:
                if codec_name not in self._native_codecs:
                    self._native_codecs[codec_name] = self._load_native_tensor_codec(
                        codec_name
                    )
        return self._native_codecs[codec_name]

    def _stage_device_tensors(
        self,
        payload: Any,
    ) -> tuple[dict[int, tuple[Any, memoryview]], list[Any]]:
        """Batch-copy all non-CPU tensors in ``payload`` with one stream sync."""
        torch_mod = _loaded_torch()
        if torch_mod is None:
            return {}, []
        fast_scalars = self._FAST_SCALARS
        _type = type
        if _type(payload) in fast_scalars:
            return {}, []
        device_tensors: dict[int, torch.Tensor] = {}

        # 1. Collect all unique non-empty non-CPU tensors in the payload
        #    (skipping pure-scalar lists/dicts in C-speed fast paths).
        def _collect(obj: Any) -> None:
            t = _type(obj)
            if t in fast_scalars:
                return
            if t is list:
                n = len(obj)
                if n == 0:
                    return
                if (
                    n == 2
                    and _type(obj[0]) in fast_scalars
                    and _type(obj[1]) in fast_scalars
                ):
                    return
                if n > 4 and set(map(_type, obj)) <= fast_scalars:
                    return
                for v in obj:
                    _collect(v)
                return
            if t is dict:
                if not obj or set(map(_type, obj.values())) <= fast_scalars:
                    return
                for v in obj.values():
                    _collect(v)
                return
            if isinstance(obj, torch_mod.Tensor):
                if obj.device.type not in ("cpu", "meta") and obj.numel() > 0:
                    device_tensors.setdefault(id(obj), obj)
            elif isinstance(obj, dict):
                for v in obj.values():
                    _collect(v)
            elif isinstance(obj, (list, tuple, set)):
                for v in obj:
                    _collect(v)
            elif not isinstance(obj, type):
                field_names = self._wire_struct_fields(obj)
                if field_names is not None:
                    seen_fields: set[str] = set()
                    for field_name in field_names:
                        if hasattr(obj, field_name):
                            seen_fields.add(field_name)
                            _collect(getattr(obj, field_name))
                    if dataclasses.is_dataclass(obj) and hasattr(obj, "__dict__"):
                        for k, v in obj.__dict__.items():
                            if k not in seen_fields:
                                _collect(v)

        _collect(payload)
        if not device_tensors:
            return {}, []

        # 2. Borrow one contiguous pinned staging slice for all device tensors
        #    so D2H copies share a single allocation (or fall back to pageable
        #    host memory if the ring is full).
        total_bytes = sum(t.numel() * t.element_size() for t in device_tensors.values())
        if self._d2h_ring is None:
            with self._init_lock:
                if self._d2h_ring is None:
                    self._d2h_ring = StagingRingBuffer(
                        self._d2h_ring_bytes, pinned=True
                    )

        lease = self._d2h_ring.try_acquire(total_bytes)
        if lease is not None:
            staging_tensor = lease.tensor
            staging_mv = lease.view
            extra_owners: list[Any] = [lease]
        else:
            staging_tensor = torch_mod.empty(total_bytes, dtype=torch_mod.uint8)
            staging_mv = StagingRingBuffer._tensor_memoryview(
                staging_tensor, total_bytes
            )
            extra_owners = [staging_tensor]

        # 3. Enqueue non-blocking D2H copies into the staging slice, then sync
        #    each touched device stream once before exposing memoryviews.
        staged: dict[int, tuple[Any, memoryview]] = {}
        devices_to_sync: dict[str, torch.device] = {}
        pos = 0
        try:
            for tid, tensor in device_tensors.items():
                flat_u8 = (
                    tensor.detach()
                    .resolve_conj()
                    .resolve_neg()
                    .contiguous()
                    .reshape(-1)
                    .view(torch_mod.uint8)
                )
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

    def encode_chunks(
        self,
        payload: Any,
    ) -> tuple[list[bytes | memoryview], int, list[Any]]:
        """Encode ``payload`` into gather-write chunks without concatenating tensors.

        Tensors and NumPy arrays are placed directly into raw payload chunks,
        primitives and dataclasses/structs encode in MessagePack, and unknown
        custom Python leaves fall back to leaf-level pickle (unless
        ``strict_types=True``).

        Args:
            payload: Nested Python object containing primitives, containers,
                dataclasses, ``torch.Tensor``, ``numpy.ndarray``, or picklable
                leaves.

        Returns:
            Tuple of ``(chunks, total_bytes, owners)`` where ``owners`` must
            remain alive until all ``memoryview`` chunks have been transmitted.
        """
        # Stage 1: Batch-copy any accelerator tensors into pinned host memory
        # up front so encode pays at most one stream sync per device.
        data_chunks: list[bytes | memoryview] = []
        if self.strict_types:
            staged_d2h: dict[int, tuple[Any, memoryview]] = {}
            d2h_owners: list[Any] = []
        else:
            staged_d2h, d2h_owners = self._stage_device_tensors(payload)
        owners: list[Any] = list(d2h_owners)
        cursor = 0

        # Stage 2: Append raw (or LZ4/Zstd-compressed) tensor/array byte views
        # into gather-write chunks without copying or concatenating buffers.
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

        def _is_scalar_key(key: Any) -> bool:
            if key is None:
                return True
            ktype = type(key)
            if strict:
                if ktype in (str, bytes, bool):
                    return True
                if ktype is int:
                    return -(1 << 63) <= key < (1 << 64)
                return False
            if isinstance(key, (str, bytes, bool)):
                return True
            if isinstance(key, int):
                return -(1 << 63) <= key < (1 << 64)
            return False

        def _encode_dict(obj: dict[Any, Any]) -> Any:
            if not obj:
                return obj
            if (
                not check_bigint
                and type(obj) is dict
                and set(map(_type, obj.keys())) <= fast_scalar_keys
            ):
                if marker_key not in obj:
                    if set(map(_type, obj.values())) <= fast_scalars:
                        return obj
                    return {k: _transform(v) for k, v in obj.items()}
                return {
                    marker_key: "dict",
                    "v": {k: _transform(v) for k, v in obj.items()},
                }
            if all(_is_scalar_key(k) for k in obj.keys()):
                out: dict[Any, Any] = {}
                escaped = False
                for k, v in obj.items():
                    if k == marker_key:
                        escaped = True
                    out[k] = _transform(v)
                if escaped:
                    return {marker_key: "dict", "v": out}
                return out
            if strict:
                raise TypeError(
                    "BinaryFrameCodec(strict_types=True) rejects non-scalar dict keys."
                )
            return {
                marker_key: "kv_dict",
                "items": [[_transform(k), _transform(v)] for k, v in obj.items()],
            }

        marker_key = self._MARKER_KEY
        fast_scalars = self._FAST_SCALARS
        fast_scalar_keys = self._FAST_SCALAR_KEYS
        _type = type
        check_bigint = False

        # Stage 3: Walk the payload tree, replacing tensors/ndarrays with
        # offset descriptors into data_chunks and encoding special types with
        # reserved "__rlf__" markers. Pure-scalar containers bypass recursion.
        def _transform(obj: Any) -> Any:
            obj_type = _type(obj)
            if not check_bigint and obj_type in fast_scalars:
                return obj
            if obj is None:
                return None
            if obj_type in (bool, float, str, bytes) or (
                not strict and isinstance(obj, (bool, float, str, bytes))
            ):
                return obj
            if obj_type is int or (not strict and isinstance(obj, int)):
                if -(1 << 63) <= obj < (1 << 64):
                    return obj
                return {marker_key: "bigint", "v": str(obj)}
            if obj_type is list:
                n = len(obj)
                if n == 0:
                    return obj
                if not check_bigint:
                    if (
                        n == 2
                        and _type(obj[0]) in fast_scalars
                        and _type(obj[1]) in fast_scalars
                    ):
                        return obj
                    if n > 4 and set(map(_type, obj)) <= fast_scalars:
                        return obj
                return [_transform(v) for v in obj]
            if obj_type is dict:
                return _encode_dict(obj)
            if _np is not None and not strict and isinstance(obj, _np.generic):
                return obj.item()
            # Tensors: reuse pre-staged D2H view or zero-copy CPU byte view.
            torch_mod = _loaded_torch()
            if torch_mod is not None and (
                obj_type is torch_mod.Tensor
                or (not strict and isinstance(obj, torch_mod.Tensor))
            ):
                if strict and (obj.device.type != "cpu" or obj.requires_grad):
                    raise TypeError(
                        "BinaryFrameCodec(strict_types=True) rejects non-CPU or "
                        "requires_grad tensors to preserve device and autograd metadata."
                    )
                dtype_name = self.dtype_to_wire_name(obj.dtype)
                staged_hit = staged_d2h.get(id(obj))
                if staged_hit is not None:
                    owner, mv = staged_hit
                else:
                    owner, mv = self.tensor_to_byte_view(obj)
                raw_nbytes = len(mv)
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
            # NumPy arrays: numeric/structured dtypes go into the raw slab;
            # object-dtype arrays fall back to leaf pickle.
            if _np is not None and (
                obj_type is _np.ndarray or (not strict and isinstance(obj, _np.ndarray))
            ):
                if obj.dtype.hasobject:
                    if strict:
                        raise TypeError(
                            "BinaryFrameCodec(strict_types=True) rejects object-dtype NumPy arrays."
                        )
                    return {marker_key: "pkl", "v": self._pickle_leaf(obj)}
                orig_shape = list(obj.shape)
                arr = _np.ascontiguousarray(obj)
                mv = (
                    memoryview(b"")
                    if arr.nbytes == 0
                    else memoryview(arr.reshape(-1)).cast("B")
                )
                raw_nbytes = len(mv)
                offset, stored_nbytes, codec_name = _append_blob(mv, arr)
                return {
                    marker_key: "ndarray",
                    "dtype": self._encode_numpy_dtype(obj.dtype),
                    "shape": orig_shape,
                    "offset": offset,
                    "nbytes": stored_nbytes,
                    "raw_nbytes": raw_nbytes,
                    "codec": codec_name,
                }
            if not strict and obj_type is bytearray:
                return {marker_key: "bytearray", "v": bytes(obj)}
            if not strict and isinstance(obj, (bytearray, memoryview)):
                return bytes(obj)
            if obj_type is OrderedDict:
                node: dict[str, Any] = {
                    marker_key: "odict",
                    "items": [[_transform(k), _transform(v)] for k, v in obj.items()],
                }
                if obj.__dict__:
                    node["attrs"] = _transform(obj.__dict__)
                return node
            if not strict and isinstance(obj, dict):
                return _encode_dict(obj)
            if not strict and isinstance(obj, list):
                return [_transform(v) for v in obj]
            if torch_mod is not None and (
                obj_type is torch_mod.dtype
                or (not strict and isinstance(obj, torch_mod.dtype))
            ):
                return {marker_key: "dtype", "v": self.dtype_to_wire_name(obj)}
            if torch_mod is not None and (
                obj_type is torch_mod.Size
                or (not strict and isinstance(obj, torch_mod.Size))
            ):
                return {marker_key: "size", "v": list(obj)}
            if obj_type is tuple or (not strict and isinstance(obj, tuple)):
                return {marker_key: "tuple", "v": [_transform(v) for v in obj]}
            if not strict and obj_type is set:
                return {marker_key: "set", "v": [_transform(v) for v in obj]}
            # Dataclasses and msgspec.Struct: recurse over fields so nested
            # tensors stay in the zero-pickle slab; cache class wire refs.
            if not strict and not isinstance(obj, type):
                field_names = self._wire_struct_fields(obj)
                if field_names is not None:
                    state: dict[str, Any] = {}
                    for field_name in field_names:
                        if hasattr(obj, field_name):
                            state[field_name] = _transform(getattr(obj, field_name))
                    if dataclasses.is_dataclass(obj) and hasattr(obj, "__dict__"):
                        for k, v in obj.__dict__.items():
                            if k not in state:
                                state[k] = _transform(v)
                    return {
                        marker_key: "dataclass",
                        "cls": self._encode_type_ref(obj_type),
                        "fields": state,
                    }
            # Arbitrary custom Python objects: leaf-level pickle fallback
            # (disabled only when strict_types=True for meta-codec fallback).
            if not strict:
                return {marker_key: "pkl", "v": self._pickle_leaf(obj)}
            raise TypeError(
                f"BinaryFrameCodec(strict_types=True) cannot encode object of type {type(obj).__name__}."
            )

        # Stage 4: Pack MessagePack header (retrying once with explicit bigint
        # tagging if a >64-bit integer overflows MessagePack), then prepend
        # the 8-byte RLF1 prefix ahead of the raw payload chunks.
        try:
            header_obj = _transform(payload)
            try:
                header_bytes = msgpack.packb(header_obj, use_bin_type=True)
            except OverflowError:
                data_chunks.clear()
                owners[:] = d2h_owners
                cursor = 0
                check_bigint = True
                header_obj = _transform(payload)
                header_bytes = msgpack.packb(header_obj, use_bin_type=True)
        except BaseException:
            for item in d2h_owners:
                if isinstance(item, RingBufferLease):
                    item.release()
            raise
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

        Returns:
            :class:`EncodedFrame` context manager owning any borrowed ring leases.
        """
        # Small frames coalesce into one contiguous buffer (from ring when
        # available) to avoid gather-write overhead; large frames stay zero-copy.
        chunks, total_bytes, owners = self.encode_chunks(payload)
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
                )
            except BaseException:
                if wire_lease is not None:
                    wire_lease.release()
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
    ) -> Any:
        """Decode a binary frame back into Python objects, tensors, and arrays.

        Args:
            buffer: Complete encoded binary frame. Passing a writable
                ``bytearray``, ``memoryview``, ``np.ndarray``, or CPU ``uint8``
                ``torch.Tensor`` enables zero-copy tensor reconstruction.

        Returns:
            Decoded Python object with reconstructed ``torch.Tensor`` and
            ``numpy.ndarray`` leaves.

        Raises:
            ValueError: If the frame magic, header length, or payload slice
                bounds are invalid.
        """
        # Fast path: validate header and skip full tree walk when the packed
        # header contains no "__rlf__" marker bytes (pure MessagePack scalars).
        raw_tensor: Any = None
        owned_buf: Any = None
        prefix_size = self._PREFIX_STRUCT.size
        if isinstance(buffer, (bytes, bytearray)):
            total_len = len(buffer)
            if total_len < prefix_size:
                raise ValueError(
                    f"Binary frame too short: expected at least {prefix_size} "
                    f"bytes, got {total_len}."
                )
            magic, header_len = self._PREFIX_STRUCT.unpack_from(buffer, 0)
            if magic != self._FRAME_MAGIC:
                raise ValueError(
                    f"Invalid binary frame magic: expected {self._FRAME_MAGIC!r}, got {magic!r}."
                )
            data_base = prefix_size + header_len
            if data_base > total_len:
                raise ValueError(
                    f"Corrupt binary frame header length {header_len} exceeds "
                    f"buffer size {total_len}."
                )
            if buffer.find(self._MARKER_BYTES, prefix_size, data_base) == -1:
                return msgpack.unpackb(
                    memoryview(buffer)[prefix_size:data_base],
                    raw=False,
                    strict_map_key=False,
                )

        # Acquire a writable backing view (copying only immutable bytes inputs)
        # so uncompressed tensors and ndarrays can slice zero-copy views from it.
        torch_mod = _loaded_torch()
        if torch_mod is not None and isinstance(buffer, torch_mod.Tensor):
            if (
                buffer.device.type != "cpu"
                or buffer.dtype != torch_mod.uint8
                or not buffer.is_contiguous()
            ):
                raise ValueError(
                    "Tensor decode buffer must be a contiguous CPU uint8 tensor."
                )
            raw_tensor = buffer.reshape(-1)
            raw_mv = (
                memoryview(b"")
                if raw_tensor.numel() == 0
                else StagingRingBuffer._tensor_memoryview(
                    raw_tensor, raw_tensor.numel()
                )
            )
            owned_buf = raw_mv
        elif (
            _np is not None
            and isinstance(buffer, _np.ndarray)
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
        header_slice = raw_mv[self._PREFIX_STRUCT.size : data_base]
        header_obj = msgpack.unpackb(
            header_slice,
            raw=False,
            strict_map_key=False,
        )
        if bytes(header_slice).find(self._MARKER_BYTES) == -1:
            return header_obj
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
            torch_mod = self._require_torch("decode torch.Tensor payload")
            dtype = self.wire_name_to_dtype(desc["dtype"])
            offset, stored_nbytes, raw_nbytes, codec_name = _validate_desc(desc)
            valid_shape = self._validate_shape_and_nbytes(
                desc["shape"], dtype.itemsize, raw_nbytes
            )
            if raw_nbytes == 0:
                return torch_mod.empty(valid_shape, dtype=dtype)
            abs_offset = data_base + offset
            if codec_name == "none":
                if raw_tensor is not None:
                    raw_slice = raw_tensor[abs_offset : abs_offset + raw_nbytes]
                    if abs_offset % dtype.itemsize != 0:
                        raw_slice = raw_slice.clone()
                    return raw_slice.view(dtype).reshape(valid_shape)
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
            np_mod = self._require_numpy("decode numpy.ndarray payload")
            dtype = self._decode_numpy_dtype(desc["dtype"])
            if dtype.hasobject or dtype.itemsize <= 0:
                raise ValueError(
                    f"Refusing unsupported ndarray dtype {desc['dtype']!r}."
                )
            offset, stored_nbytes, raw_nbytes, codec_name = _validate_desc(desc)
            valid_shape = self._validate_shape_and_nbytes(
                desc["shape"], dtype.itemsize, raw_nbytes
            )
            if raw_nbytes == 0:
                return np_mod.empty(valid_shape, dtype=dtype)
            abs_offset = data_base + offset
            count = raw_nbytes // dtype.itemsize
            if codec_name == "none":
                if raw_tensor is not None:
                    return np_mod.frombuffer(
                        raw_tensor[abs_offset : abs_offset + raw_nbytes].numpy(),
                        dtype=dtype,
                        count=count,
                        offset=0,
                    ).reshape(valid_shape)
                return np_mod.frombuffer(
                    owned_buf,
                    dtype=dtype,
                    count=count,
                    offset=abs_offset,
                ).reshape(valid_shape)
            if _loaded_torch() is not None:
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
                return np_mod.frombuffer(
                    memoryview(dst_u8.numpy()).cast("B"),
                    dtype=dtype,
                    count=count,
                    offset=0,
                ).reshape(valid_shape)
            raw_bytes = self._decompress_to_bytes(
                raw_mv[abs_offset : abs_offset + stored_nbytes],
                codec_name,
                raw_nbytes,
            )
            return np_mod.frombuffer(
                raw_bytes,
                dtype=dtype,
                count=count,
                offset=0,
            ).reshape(valid_shape)

        marker_key = self._MARKER_KEY

        # Reconstruct each "__rlf__" marker (raw tensor/ndarray slices,
        # dataclasses, typed containers, and leaf-pickled custom objects).
        def _reconstruct(obj: Any) -> Any:
            if isinstance(obj, dict):
                kind = obj.get(marker_key)
                if kind == "tensor":
                    return _reconstruct_tensor(obj)
                if kind == "ndarray":
                    return _reconstruct_ndarray(obj)
                if kind == "tuple":
                    return tuple(_reconstruct(v) for v in obj["v"])
                if kind == "set":
                    return {_reconstruct(v) for v in obj["v"]}
                if kind == "bytearray":
                    return bytearray(obj["v"])
                if kind == "dict":
                    return {k: _reconstruct(v) for k, v in obj["v"].items()}
                if kind == "kv_dict":
                    return {_reconstruct(k): _reconstruct(v) for k, v in obj["items"]}
                if kind == "size":
                    torch_mod = self._require_torch("decode torch.Size")
                    return torch_mod.Size(int(d) for d in obj["v"])
                if kind == "dtype":
                    return self.wire_name_to_dtype(str(obj["v"]))
                if kind == "bigint":
                    return int(obj["v"])
                if kind == "odict":
                    od = OrderedDict(
                        (_reconstruct(k), _reconstruct(v)) for k, v in obj["items"]
                    )
                    if "attrs" in obj:
                        od.__dict__.update(_reconstruct(obj["attrs"]))
                    return od
                if kind == "dataclass":
                    if self.strict_types:
                        raise ValueError(
                            "BinaryFrameCodec(strict_types=True) refuses dataclass markers."
                        )
                    dc_cls = self._decode_type_ref(obj["cls"])
                    fields_map = obj["fields"]
                    if dataclasses.is_dataclass(dc_cls):
                        inst = object.__new__(dc_cls)
                        for k, v in fields_map.items():
                            object.__setattr__(inst, k, _reconstruct(v))
                        return inst
                    return dc_cls(**{k: _reconstruct(v) for k, v in fields_map.items()})
                if kind == "pkl":
                    if self.strict_types:
                        raise ValueError(
                            "BinaryFrameCodec(strict_types=True) refuses pickled payloads."
                        )
                    import pickle

                    return pickle.loads(obj["v"])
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
        torch_mod = _loaded_torch()
        native = (
            self._get_native_codec(self.compression) if torch_mod is not None else None
        )
        if native is not None and torch_mod is not None:
            if (
                isinstance(owner, torch_mod.Tensor)
                and owner.dtype == torch_mod.uint8
                and owner.device.type == "cpu"
            ):
                src_u8 = owner
            else:
                src_u8 = torch_mod.frombuffer(
                    view if not view.readonly else bytearray(view),
                    dtype=torch_mod.uint8,
                )
            bound = native.compress_bound(len(view))
            if bound is not None and bound > 0:
                dst = torch_mod.empty(bound, dtype=torch_mod.uint8)
                if self.compression == "zstd":
                    with self._zstd_lock:
                        n = native.compress_into(src_u8, dst)
                else:
                    n = native.compress_into(src_u8, dst)
                return StagingRingBuffer._tensor_memoryview(dst[:n], n), dst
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

    @staticmethod
    def _decompress_to_bytes(
        view: memoryview, codec_name: str, raw_nbytes: int
    ) -> bytearray:
        if codec_name == "lz4":
            try:
                import lz4.block as py_lz4_block
            except ImportError as exc:
                raise RuntimeError(
                    "Neither system liblz4 nor python lz4 is installed."
                ) from exc
            return bytearray(
                py_lz4_block.decompress(view, uncompressed_size=raw_nbytes)
            )
        if codec_name == "zstd":
            try:
                import zstandard as py_zstd
            except ImportError as exc:
                raise RuntimeError(
                    "Neither system libzstd nor python zstandard is installed."
                ) from exc
            return bytearray(
                py_zstd.ZstdDecompressor().decompress(view, max_output_size=raw_nbytes)
            )
        raise ValueError(f"Unknown wire compression codec {codec_name!r}.")

    def _decompress_to_u8_tensor(
        self,
        view: memoryview,
        src_u8: torch.Tensor | None,
        codec_name: str,
        raw_nbytes: int,
    ) -> torch.Tensor:
        torch_mod = self._require_torch("decompress into torch.Tensor")
        native = self._get_native_codec(codec_name)
        if native is not None:
            src_tensor = (
                src_u8
                if src_u8 is not None
                else torch_mod.frombuffer(
                    view if not view.readonly else bytearray(view),
                    dtype=torch_mod.uint8,
                )
            )
            dst = torch_mod.empty(raw_nbytes, dtype=torch_mod.uint8)
            if codec_name == "zstd":
                with self._zstd_lock:
                    native.decompress_into(src_tensor, len(view), dst)
            else:
                native.decompress_into(src_tensor, len(view), dst)
            return dst
        raw = self._decompress_to_bytes(view, codec_name, raw_nbytes)
        return torch_mod.frombuffer(raw, dtype=torch_mod.uint8)

    _SPLIT_MAGIC: ClassVar[bytes] = b"RLS1"

    _SCAN_FAST_SCALARS: ClassVar[frozenset[type]] = frozenset(
        (int, float, str, bytes, bytearray, memoryview, bool, type(None))
    )

    @classmethod
    def contains_accelerator_tensor(cls, obj: Any) -> bool:
        """Return whether ``obj`` contains any non-CPU, non-meta PyTorch tensor.

        Mirrors the container traversal used by :meth:`split_payload` and
        returns ``False`` without importing ``torch`` if PyTorch is not loaded.
        """
        torch_mod = _loaded_torch()
        if torch_mod is None:
            return False
        tensor_cls = torch_mod.Tensor
        fast_scalars = cls._SCAN_FAST_SCALARS
        _type = type

        def _scan(value: Any) -> bool:
            vtype = _type(value)
            if vtype in fast_scalars:
                return False
            if vtype is tensor_cls or isinstance(value, tensor_cls):
                return value.device.type not in ("cpu", "meta")
            if vtype is list:
                if not value or (
                    len(value) > 4 and set(map(_type, value)) <= fast_scalars
                ):
                    return False
                return any(_scan(item) for item in value)
            if vtype is dict:
                if not value:
                    return False
                keys_scalar = set(map(_type, value.keys())) <= fast_scalars
                vals_scalar = set(map(_type, value.values())) <= fast_scalars
                if keys_scalar and vals_scalar:
                    return False
                if not keys_scalar and any(_scan(k) for k in value.keys()):
                    return True
                return (not vals_scalar) and any(_scan(v) for v in value.values())
            if vtype is OrderedDict:
                if value.__dict__ and _scan(value.__dict__):
                    return True
                return any(_scan(k) or _scan(v) for k, v in value.items())
            if vtype is tuple or vtype is set or isinstance(value, (list, tuple, set)):
                return any(_scan(item) for item in value)
            if isinstance(value, dict):
                return any(_scan(k) or _scan(v) for k, v in value.items())
            if not isinstance(value, type):
                field_names = cls._wire_struct_fields(value)
                if field_names is not None:
                    seen_fields: set[str] = set()
                    for field_name in field_names:
                        if hasattr(value, field_name):
                            seen_fields.add(field_name)
                            if _scan(getattr(value, field_name)):
                                return True
                    if dataclasses.is_dataclass(value) and hasattr(value, "__dict__"):
                        for k, v in value.__dict__.items():
                            if k not in seen_fields and _scan(v):
                                return True
            return False

        return _scan(obj)

    def split_payload(
        self,
        payload: Any,
        *,
        small_accel_inline_bytes: int = 0,
        require_contiguous: bool = False,
    ) -> tuple[bytes, list[torch.Tensor], list[torch.Tensor]]:
        """Recursively split an arbitrary nested payload for dual-plane transport.

        Extracts CPU tensors/NumPy arrays into ``cpu_tensors`` and accelerator
        tensors into ``accel_tensors``, leaving a compact MessagePack skeleton
        (``RLS1``) with slot descriptors. Unknown custom Python objects fall
        back automatically to leaf-only pickle so sibling tensors still
        transfer zero-copy.
        """
        torch_mod = self._require_torch("split dual-plane tensor payloads")
        cpu_tensors: list[torch.Tensor] = []
        accel_tensors: list[torch.Tensor] = []
        marker_key = self._MARKER_KEY

        def _is_scalar_key(key: Any) -> bool:
            if key is None:
                return True
            if type(key) in (str, bytes, bool):
                return True
            if type(key) is int:
                return -(1 << 63) <= key < (1 << 64)
            return False

        fast_scalars = self._FAST_SCALARS
        fast_scalar_keys = self._FAST_SCALAR_KEYS
        _type = type
        check_bigint = False

        # Single-pass recursive split: extract CPU/NumPy leaves into
        # cpu_tensors and accelerator tensors into accel_tensors, replacing
        # each with an indexed slot descriptor in the MessagePack skeleton.
        def _split_dict(mapping: dict[Any, Any]) -> Any:
            if not mapping:
                return {} if _type(mapping) is not dict else mapping
            if (
                _type(mapping) is dict
                and not check_bigint
                and set(map(_type, mapping.keys())) <= fast_scalar_keys
            ):
                if marker_key not in mapping:
                    if set(map(_type, mapping.values())) <= fast_scalars:
                        return mapping
                    return {k: _split(v) for k, v in mapping.items()}
                return {
                    marker_key: "dict",
                    "v": {k: _split(v) for k, v in mapping.items()},
                }
            if all(_is_scalar_key(k) for k in mapping.keys()):
                out: dict[Any, Any] = {}
                escaped = False
                for k, v in mapping.items():
                    if k == marker_key:
                        escaped = True
                    out[k] = _split(v)
                return {marker_key: "dict", "v": out} if escaped else out
            return {
                marker_key: "kv_dict",
                "items": [[_split(k), _split(v)] for k, v in mapping.items()],
            }

        def _split(obj: Any) -> Any:
            obj_type = _type(obj)
            if not check_bigint and obj_type in fast_scalars:
                return obj
            if obj is None:
                return None
            if obj_type in (bool, float, str, bytes):
                return obj
            if obj_type is int:
                if -(1 << 63) <= obj < (1 << 64):
                    return obj
                return {marker_key: "bigint", "v": str(obj)}
            if obj_type is list:
                n = len(obj)
                if n == 0:
                    return obj
                if not check_bigint:
                    if (
                        n == 2
                        and _type(obj[0]) in fast_scalars
                        and _type(obj[1]) in fast_scalars
                    ):
                        return obj
                    if n > 4 and set(map(_type, obj)) <= fast_scalars:
                        return obj
                return [_split(item) for item in obj]
            if obj_type is dict:
                return _split_dict(obj)
            if _np is not None and isinstance(obj, _np.generic):
                return obj.item()
            if obj_type is bytearray:
                return {marker_key: "bytearray", "v": bytes(obj)}
            if isinstance(obj, torch_mod.Tensor):
                if require_contiguous and not obj.is_contiguous():
                    raise ValueError(
                        "All tensors must be contiguous when using P2P communication. "
                        "Call .contiguous() before sending."
                    )
                base = obj.detach().resolve_conj().resolve_neg()
                contig = base if require_contiguous else base.contiguous()
                dtype_name = self.dtype_to_wire_name(contig.dtype)
                shape = list(contig.shape)
                if contig.device.type == "cpu":
                    idx = len(cpu_tensors)
                    cpu_tensors.append(contig)
                    return {
                        marker_key: "slot_cpu",
                        "i": idx,
                        "d": dtype_name,
                        "s": shape,
                    }
                # Accelerator tensors below small_accel_inline_bytes copy to CPU
                # and piggyback on the CPU plane to avoid device IPC/CCL setup.
                nbytes = contig.numel() * contig.element_size()
                if small_accel_inline_bytes > 0 and nbytes < small_accel_inline_bytes:
                    idx = len(cpu_tensors)
                    cpu_tensors.append(contig.cpu().contiguous())
                    return {
                        marker_key: "slot_cpu",
                        "i": idx,
                        "d": dtype_name,
                        "s": shape,
                        "dev": str(contig.device),
                    }
                idx = len(accel_tensors)
                accel_tensors.append(contig)
                return {
                    marker_key: "slot_accel",
                    "i": idx,
                    "d": dtype_name,
                    "s": shape,
                    "dev": str(contig.device),
                }
            if _np is not None and isinstance(obj, _np.ndarray):
                if obj.dtype.hasobject:
                    return {marker_key: "pkl", "v": self._pickle_leaf(obj)}
                orig_shape = list(obj.shape)
                arr = _np.ascontiguousarray(obj)
                if arr.nbytes == 0:
                    byte_tensor = torch_mod.empty((0,), dtype=torch_mod.uint8)
                else:
                    writable = arr if arr.flags.writeable else arr.copy()
                    byte_arr = _np.frombuffer(writable.data, dtype=_np.uint8)
                    byte_tensor = torch_mod.from_numpy(byte_arr)
                idx = len(cpu_tensors)
                cpu_tensors.append(byte_tensor)
                return {
                    marker_key: "slot_np",
                    "i": idx,
                    "d": self._encode_numpy_dtype(obj.dtype),
                    "s": orig_shape,
                    "u8": True,
                }
            if obj_type is OrderedDict:
                od_node: dict[str, Any] = {
                    marker_key: "odict",
                    "items": [[_split(k), _split(v)] for k, v in obj.items()],
                }
                if obj.__dict__:
                    od_node["attrs"] = _split(obj.__dict__)
                return od_node
            if isinstance(obj, dict):
                return _split_dict(obj)
            if isinstance(obj, list):
                return [_split(item) for item in obj]
            if obj_type is torch_mod.dtype or isinstance(obj, torch_mod.dtype):
                return {marker_key: "dtype", "v": self.dtype_to_wire_name(obj)}
            if obj_type is torch_mod.Size or isinstance(obj, torch_mod.Size):
                return {marker_key: "size", "v": list(obj)}
            if obj_type is tuple or isinstance(obj, tuple):
                return {marker_key: "tuple", "v": [_split(item) for item in obj]}
            if obj_type is set or isinstance(obj, set):
                return {marker_key: "set", "v": [_split(item) for item in obj]}
            # Dataclasses and msgspec.Struct recurse through their fields so
            # nested tensors still travel on the CPU/accelerator data planes.
            if not isinstance(obj, type):
                field_names = self._wire_struct_fields(obj)
                if field_names is not None:
                    state: dict[str, Any] = {}
                    for field_name in field_names:
                        if hasattr(obj, field_name):
                            state[field_name] = _split(getattr(obj, field_name))
                    if dataclasses.is_dataclass(obj) and hasattr(obj, "__dict__"):
                        for k, v in obj.__dict__.items():
                            if k not in state:
                                state[k] = _split(v)
                    return {
                        marker_key: "dc",
                        "cls": self._encode_type_ref(obj_type),
                        "f": state,
                    }
            return {marker_key: "pkl", "v": self._pickle_leaf(obj)}

        # Pack the RLS1 skeleton (retrying once with bigint tagging if a >64-bit
        # integer overflows MessagePack).
        tree = _split(payload)
        try:
            packed = msgpack.packb(tree, use_bin_type=True)
        except OverflowError:
            cpu_tensors.clear()
            accel_tensors.clear()
            check_bigint = True
            tree = _split(payload)
            packed = msgpack.packb(tree, use_bin_type=True)
        skeleton = self._SPLIT_MAGIC + packed
        return skeleton, cpu_tensors, accel_tensors

    def reassemble_payload(
        self,
        skeleton_bytes: bytes | bytearray | memoryview,
        cpu_tensors: list[torch.Tensor],
        accel_tensors: list[torch.Tensor],
        *,
        target_accel_device: torch.device
        | str
        | Callable[[], torch.device]
        | None = None,
    ) -> Any:
        """Reconstruct a payload split by :meth:`split_payload`."""
        import pickle

        torch_mod = self._require_torch("reassemble dual-plane tensor payloads")
        # Validate RLS1 magic and fast-return when the skeleton has no markers.
        mv = memoryview(skeleton_bytes)
        if len(mv) < 4 or bytes(mv[:4]) != self._SPLIT_MAGIC:
            raise ValueError(
                f"Invalid split skeleton header: expected {self._SPLIT_MAGIC!r}."
            )
        body_mv = mv[4:]
        tree = msgpack.unpackb(body_mv, raw=False, strict_map_key=False)
        if isinstance(skeleton_bytes, (bytes, bytearray)):
            if skeleton_bytes.find(self._MARKER_BYTES, 4) == -1:
                return tree
        elif bytes(body_mv).find(self._MARKER_BYTES) == -1:
            return tree
        marker_key = self._MARKER_KEY
        resolved_accel_device: torch.device | str | None = None
        accel_device_resolved = False
        moved_accel_device: torch.device | None = None

        def _get_target_accel_device() -> torch.device | str | None:
            nonlocal resolved_accel_device, accel_device_resolved
            if not accel_device_resolved:
                resolved_accel_device = (
                    target_accel_device()
                    if callable(target_accel_device)
                    else target_accel_device
                )
                accel_device_resolved = True
            return resolved_accel_device

        # Walk the skeleton and plug received cpu_tensors / accel_tensors back
        # into their original slots; small accelerator tensors inlined over CPU
        # copy back to target_accel_device asynchronously and sync once below.
        def _restore(obj: Any) -> Any:
            nonlocal moved_accel_device
            if isinstance(obj, dict):
                tag = obj.get(marker_key)
                if tag is None:
                    return {k: _restore(v) for k, v in obj.items()}
                if tag == "slot_cpu":
                    t = cpu_tensors[int(obj["i"])]
                    dev_str = obj.get("dev")
                    if dev_str is not None and target_accel_device is not None:
                        target_dev = _get_target_accel_device()
                        if target_dev is not None:
                            t = t.to(target_dev, non_blocking=True)
                            if t.device.type != "cpu":
                                moved_accel_device = t.device
                    return t
                if tag == "slot_accel":
                    return accel_tensors[int(obj["i"])]
                if tag == "slot_np":
                    np_mod = self._require_numpy("reassemble numpy.ndarray payload")
                    t = cpu_tensors[int(obj["i"])]
                    target_dtype = self._decode_numpy_dtype(obj["d"])
                    shape = tuple(int(d) for d in obj["s"])
                    if t.numel() == 0:
                        return np_mod.empty(shape, dtype=target_dtype)
                    arr = t.numpy()
                    if obj.get("u8") or arr.dtype != target_dtype:
                        arr = arr.view(target_dtype)
                    return arr.reshape(shape)
                if tag == "dtype":
                    return self.wire_name_to_dtype(str(obj["v"]))
                if tag == "size":
                    return torch_mod.Size(int(d) for d in obj["v"])
                if tag == "tuple":
                    return tuple(_restore(x) for x in obj["v"])
                if tag == "set":
                    return {_restore(x) for x in obj["v"]}
                if tag == "bytearray":
                    return bytearray(obj["v"])
                if tag == "bigint":
                    return int(obj["v"])
                if tag == "dict":
                    return {k: _restore(v) for k, v in obj["v"].items()}
                if tag == "kv_dict":
                    return {_restore(k): _restore(v) for k, v in obj["items"]}
                if tag == "odict":
                    od = OrderedDict(
                        (_restore(k), _restore(v)) for k, v in obj["items"]
                    )
                    if "attrs" in obj:
                        od.__dict__.update(_restore(obj["attrs"]))
                    return od
                if tag == "dc":
                    dc_cls = self._decode_type_ref(obj["cls"])
                    if dataclasses.is_dataclass(dc_cls):
                        instance = object.__new__(dc_cls)
                        for k, v in obj["f"].items():
                            object.__setattr__(instance, k, _restore(v))
                        return instance
                    return dc_cls(**{k: _restore(v) for k, v in obj["f"].items()})
                if tag == "pkl":
                    return pickle.loads(obj["v"])
                raise ValueError(f"Unknown split payload tag {tag!r}.")
            if isinstance(obj, list):
                return [_restore(x) for x in obj]
            return obj

        restored = _restore(tree)
        if moved_accel_device is not None:
            self._sync_device_stream(moved_accel_device)
        return restored
