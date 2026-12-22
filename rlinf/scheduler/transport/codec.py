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

Two wire representations share a single tree encoder/decoder and ``ExtType``
registry, differing only in their blob sink/source:

* ``RLF1`` (single-stream HTTP/WS/metadata frame)::

      [4B magic b"RLF1"][4B uint32 LE header_len][MessagePack header][raw payload bytes...]

* ``RLS1`` (dual-plane ``Connection`` split skeleton)::

      [4B magic b"RLS1"][4B uint32 LE header_len][MessagePack skeleton][raw bulk buffer bytes...]
      + cpu_tensors + accel_tensors

All Buffer Protocol bulk objects (``torch.Tensor``, ``numpy.ndarray``, and large
``bytes`` / ``bytearray`` / ``memoryview`` / ``array.array``) avoid MessagePack
inlining, while ``msgpack.unpackb(..., ext_hook=...)`` reconstructs non-native
types in a single Cython pass with zero Python traversal over native lists,
dicts, and scalars.
"""

from __future__ import annotations

import array
import ctypes
import dataclasses
import math
import struct
import threading
from collections import OrderedDict
from collections.abc import Callable
from enum import IntEnum
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import msgpack

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional dependency
    _np = None

if TYPE_CHECKING:
    import numpy as np
    import torch

from .ring import (
    RingBufferLease,
    StagingRingBuffer,
    _is_torch_tensor,
    _loaded_torch,
)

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
        chunks: list[bytes | bytearray | memoryview],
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
        BinaryFrameCodec._release_chunks(self.chunks, self._owners)
        for lease in self._leases:
            lease.release()
        self._leases.clear()
        self.body = None

    def __enter__(self) -> EncodedFrame:
        """Return self when entering a context manager."""
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Release ring leases when leaving a context manager."""
        del exc_type, exc, tb
        self.release()


class _BlobSlabWriter:
    """Shared trailing raw-byte slab writer used by both ``RLF1`` and ``RLS1`` sinks."""

    def __init__(
        self,
        codec: BinaryFrameCodec,
        *,
        base_owners: list[Any],
        bulk_threshold: int,
    ) -> None:
        self._codec = codec
        self._base_owners = base_owners
        self._bulk_threshold = bulk_threshold
        self.data_chunks: list[bytes | bytearray | memoryview] = []
        self.owners: list[Any] = list(base_owners)
        self.cursor = 0

    def reset(self) -> None:
        """Release non-base views and reset raw chunks before a bigint-overflow retry."""
        extra_owners = self.owners[len(self._base_owners) :]
        for item in extra_owners:
            if (
                isinstance(item, tuple)
                and len(item) == 2
                and isinstance(item[1], memoryview)
            ):
                item[1].release()
        self.data_chunks.clear()
        self.owners[:] = self._base_owners
        self.cursor = 0

    def append(
        self,
        chunk: bytes | bytearray | memoryview,
        owner: Any,
        *,
        owns_mv: bool = False,
    ) -> tuple[int, int, int, str]:
        """Append ``chunk`` (optionally compressed) and return its slab slice descriptor."""
        raw_len = len(chunk)
        if raw_len == 0:
            if owns_mv and isinstance(chunk, memoryview):
                chunk.release()
            return self.cursor, 0, 0, "none"
        if (
            self._codec.compression != "none"
            and raw_len >= self._codec.min_compress_bytes
        ):
            comp_chunk, comp_owner = self._codec._compress(chunk, owner)
            if len(comp_chunk) < raw_len:
                if owns_mv and isinstance(chunk, memoryview):
                    chunk.release()
                offset = self.cursor
                self.data_chunks.append(comp_chunk)
                if isinstance(comp_chunk, memoryview):
                    self.owners.append((comp_owner, comp_chunk))
                elif comp_owner is not None:
                    self.owners.append(comp_owner)
                self.cursor += len(comp_chunk)
                return offset, len(comp_chunk), raw_len, self._codec.compression
            if isinstance(comp_chunk, memoryview):
                comp_chunk.release()
        offset = self.cursor
        self.data_chunks.append(chunk)
        self.owners.append(
            (owner, chunk) if owns_mv and isinstance(chunk, memoryview) else owner
        )
        self.cursor += raw_len
        return offset, raw_len, raw_len, "none"

    def encode_bytes(self, obj: bytes) -> msgpack.ExtType:
        offset, stored_nbytes, raw_nbytes, codec_name = self.append(obj, obj)
        return msgpack.ExtType(
            self._codec._ExtCode.BYTES,
            msgpack.packb(
                (offset, stored_nbytes, raw_nbytes, codec_name), use_bin_type=True
            ),
        )

    def encode_bytearray(self, obj: bytearray) -> msgpack.ExtType:
        if self._bulk_threshold > 0 and len(obj) >= self._bulk_threshold:
            offset, stored_nbytes, raw_nbytes, codec_name = self.append(obj, obj)
            return msgpack.ExtType(
                self._codec._ExtCode.BYTEARRAY,
                msgpack.packb(
                    (1, offset, stored_nbytes, raw_nbytes, codec_name),
                    use_bin_type=True,
                ),
            )
        return msgpack.ExtType(
            self._codec._ExtCode.BYTEARRAY,
            msgpack.packb((0, bytes(obj)), use_bin_type=True),
        )

    def encode_memoryview(self, obj: memoryview) -> msgpack.ExtType:
        mv, owned = self._codec._as_byte_view(obj)
        if self._bulk_threshold > 0 and len(mv) >= self._bulk_threshold:
            offset, stored_nbytes, raw_nbytes, codec_name = self.append(
                mv, obj, owns_mv=owned
            )
            return msgpack.ExtType(
                self._codec._ExtCode.MEMORYVIEW,
                msgpack.packb(
                    (1, offset, stored_nbytes, raw_nbytes, codec_name),
                    use_bin_type=True,
                ),
            )
        try:
            raw = bytes(mv)
        finally:
            if owned:
                mv.release()
        return msgpack.ExtType(
            self._codec._ExtCode.MEMORYVIEW,
            msgpack.packb((0, raw), use_bin_type=True),
        )

    def encode_array(self, obj: array.array) -> msgpack.ExtType:
        mv, owned = self._codec._as_byte_view(obj)
        if self._bulk_threshold > 0 and len(mv) >= self._bulk_threshold:
            offset, stored_nbytes, raw_nbytes, codec_name = self.append(
                mv, obj, owns_mv=owned
            )
            return msgpack.ExtType(
                self._codec._ExtCode.ARRAY,
                msgpack.packb(
                    (obj.typecode, 1, offset, stored_nbytes, raw_nbytes, codec_name),
                    use_bin_type=True,
                ),
            )
        if owned:
            mv.release()
        return msgpack.ExtType(
            self._codec._ExtCode.ARRAY,
            msgpack.packb((obj.typecode, 0, obj.tobytes()), use_bin_type=True),
        )


class _BlobSlabReader:
    """Shared trailing raw-byte slab reader used by both ``RLF1`` and ``RLS1`` sources."""

    def __init__(
        self,
        codec: BinaryFrameCodec,
        *,
        raw_mv: memoryview,
        data_base: int,
        payload_len: int,
    ) -> None:
        self._codec = codec
        self.raw_mv = raw_mv
        self.data_base = data_base
        self.payload_len = payload_len

    @staticmethod
    def unpack_spec(
        data: bytes, label: str, expected_len: int | None = None
    ) -> list[Any]:
        """Unpack a MessagePack array extension payload or raise ``ValueError``."""
        try:
            spec = msgpack.unpackb(data, raw=False)
        except Exception as exc:
            raise ValueError(f"Malformed {label} extension payload: {exc}") from exc
        if not isinstance(spec, list):
            raise ValueError(
                f"Expected list for {label} extension payload, got {type(spec).__name__}."
            )
        if expected_len is not None and len(spec) != expected_len:
            raise ValueError(
                f"Expected {expected_len} fields for {label} extension payload, got {len(spec)}."
            )
        return spec

    def validate_slice(
        self, offset: Any, stored_nbytes: Any, raw_nbytes: Any, codec_name: Any
    ) -> tuple[int, int, int, str]:
        if (
            not isinstance(offset, int)
            or isinstance(offset, bool)
            or not isinstance(stored_nbytes, int)
            or isinstance(stored_nbytes, bool)
            or not isinstance(raw_nbytes, int)
            or isinstance(raw_nbytes, bool)
            or not isinstance(codec_name, str)
            or offset < 0
            or stored_nbytes < 0
            or raw_nbytes < 0
            or (
                codec_name != "none" and raw_nbytes > self._codec.max_decompressed_bytes
            )
            or offset + stored_nbytes > self.payload_len
        ):
            raise ValueError(
                f"Binary frame slice (offset={offset!r}, stored_nbytes={stored_nbytes!r}, "
                f"raw_nbytes={raw_nbytes!r}) out of bounds for payload size {self.payload_len}."
            )
        if codec_name == "none" and raw_nbytes != stored_nbytes:
            raise ValueError(
                f"Uncompressed frame mismatch: raw_nbytes={raw_nbytes} "
                f"!= stored nbytes={stored_nbytes}."
            )
        return offset, stored_nbytes, raw_nbytes, codec_name

    def _validate_inline_bytes(self, raw: Any, label: str) -> bytes:
        if not isinstance(raw, bytes):
            raise ValueError(
                f"Expected bytes for inline {label} payload, got {type(raw).__name__}."
            )
        if len(raw) > self._codec.max_decompressed_bytes:
            raise ValueError(
                f"Inline {label} payload size {len(raw)} exceeds limit "
                f"{self._codec.max_decompressed_bytes}."
            )
        return raw

    def _decompress_view(
        self, view: memoryview, codec_name: str, raw_nbytes: int
    ) -> bytes | bytearray:
        if (
            _loaded_torch() is not None
            and self._codec._get_native_codec(codec_name) is not None
        ):
            dst_u8 = self._codec._decompress_to_u8_tensor(
                view, None, codec_name, raw_nbytes
            )
            if _np is not None:
                return dst_u8.numpy().tobytes()
            _, mv = self._codec.tensor_to_byte_view(dst_u8)
            try:
                return bytes(mv)
            finally:
                mv.release()
        return self._codec._decompress_to_bytes(view, codec_name, raw_nbytes)

    def _read_owned_bytes(
        self, offset: Any, stored_nbytes: Any, raw_nbytes: Any, codec_name: Any
    ) -> bytes:
        offset, stored_nbytes, raw_nbytes, codec_name = self.validate_slice(
            offset, stored_nbytes, raw_nbytes, codec_name
        )
        if raw_nbytes == 0:
            return b""
        abs_offset = self.data_base + offset
        view = self.raw_mv[abs_offset : abs_offset + stored_nbytes]
        try:
            if codec_name == "none":
                return bytes(view)
            raw = self._decompress_view(view, codec_name, raw_nbytes)
            return raw if isinstance(raw, bytes) else bytes(raw)
        finally:
            view.release()

    def _read_owned_bytearray(
        self, offset: Any, stored_nbytes: Any, raw_nbytes: Any, codec_name: Any
    ) -> bytearray:
        offset, stored_nbytes, raw_nbytes, codec_name = self.validate_slice(
            offset, stored_nbytes, raw_nbytes, codec_name
        )
        if raw_nbytes == 0:
            return bytearray()
        abs_offset = self.data_base + offset
        view = self.raw_mv[abs_offset : abs_offset + stored_nbytes]
        try:
            if codec_name == "none":
                return bytearray(view)
            raw = self._decompress_view(view, codec_name, raw_nbytes)
            return raw if isinstance(raw, bytearray) else bytearray(raw)
        finally:
            view.release()

    def decode_bytes(self, data: bytes) -> bytes:
        offset, stored_nbytes, raw_nbytes, codec_name = self.unpack_spec(
            data, "bytes", 4
        )
        return self._read_owned_bytes(offset, stored_nbytes, raw_nbytes, codec_name)

    def decode_bytearray(self, data: bytes) -> bytearray:
        spec = self.unpack_spec(data, "bytearray")
        if len(spec) == 2 and spec[0] == 0:
            return bytearray(self._validate_inline_bytes(spec[1], "bytearray"))
        if len(spec) == 5 and spec[0] == 1:
            return self._read_owned_bytearray(spec[1], spec[2], spec[3], spec[4])
        raise ValueError(f"Malformed bytearray extension descriptor: {spec!r}.")

    def decode_memoryview(self, data: bytes) -> bytes:
        spec = self.unpack_spec(data, "memoryview")
        if len(spec) == 2 and spec[0] == 0:
            return self._validate_inline_bytes(spec[1], "memoryview")
        if len(spec) == 5 and spec[0] == 1:
            return self._read_owned_bytes(spec[1], spec[2], spec[3], spec[4])
        raise ValueError(f"Malformed memoryview extension descriptor: {spec!r}.")

    def decode_array(self, data: bytes) -> array.array:
        spec = self.unpack_spec(data, "array")
        if len(spec) < 3 or not isinstance(spec[0], str) or len(spec[0]) != 1:
            raise ValueError(f"Malformed array extension descriptor: {spec!r}.")
        out = array.array(spec[0])
        if spec[1] == 0 and len(spec) == 3:
            out.frombytes(self._validate_inline_bytes(spec[2], "array"))
            return out
        if spec[1] != 1 or len(spec) != 6:
            raise ValueError(f"Malformed array extension descriptor: {spec!r}.")
        offset, stored_nbytes, raw_nbytes, codec_name = self.validate_slice(
            spec[2], spec[3], spec[4], spec[5]
        )
        if raw_nbytes == 0:
            return out
        abs_offset = self.data_base + offset
        view = self.raw_mv[abs_offset : abs_offset + stored_nbytes]
        try:
            if codec_name == "none":
                out.frombytes(view)
            else:
                out.frombytes(self._decompress_view(view, codec_name, raw_nbytes))
        finally:
            view.release()
        return out


class _BlobSink:
    """Shared cycle-free tree encoder base for ``RLF1`` and ``RLS1`` sinks."""

    def __init__(
        self,
        codec: BinaryFrameCodec,
        *,
        strict: bool,
        base_owners: list[Any],
        bulk_threshold: int,
    ) -> None:
        self._codec = codec
        self._strict = strict
        self._bulk_threshold = bulk_threshold
        self._fast_scalars = (
            codec._FAST_SCALARS_WITH_BYTES
            if bulk_threshold == 0
            else codec._FAST_SCALARS_NO_BYTES
        )
        self._check_bigint = False
        self.slab = _BlobSlabWriter(
            codec, base_owners=base_owners, bulk_threshold=bulk_threshold
        )

    def reset(self) -> None:
        """Reset accumulated blobs before a bigint-overflow retry."""
        self.slab.reset()

    def encode_tensor(self, obj: torch.Tensor) -> msgpack.ExtType:
        raise NotImplementedError

    def encode_ndarray(self, obj: np.ndarray) -> msgpack.ExtType:
        raise NotImplementedError

    @staticmethod
    def _is_scalar_key(key: Any) -> bool:
        if key is None:
            return True
        ktype = type(key)
        if ktype in (str, bytes, bool):
            return True
        if ktype is int:
            return -(1 << 63) <= key < (1 << 64)
        return False

    def _walk(self, obj: Any) -> Any:
        codec = self._codec
        obj_type = type(obj)
        check_bigint = self._check_bigint
        fast_scalars = self._fast_scalars
        if not check_bigint and obj_type in fast_scalars:
            return obj
        if obj is None:
            return None
        if obj_type is bytes:
            if self._bulk_threshold > 0 and len(obj) >= self._bulk_threshold:
                return self.slab.encode_bytes(obj)
            return obj
        if obj_type in (bool, float, str):
            return obj
        if obj_type is int:
            if -(1 << 63) <= obj < (1 << 64):
                return obj
            return msgpack.ExtType(codec._ExtCode.BIGINT, str(obj).encode("ascii"))
        if obj_type is list:
            n = len(obj)
            if n == 0:
                return obj
            if not check_bigint:
                if (
                    n == 2
                    and type(obj[0]) in fast_scalars
                    and type(obj[1]) in fast_scalars
                ):
                    return obj
                if n > 4 and set(map(type, obj)) <= fast_scalars:
                    return obj
            return [self._walk(v) for v in obj]
        if obj_type is dict:
            if not obj:
                return obj
            if (
                not check_bigint
                and set(map(type, obj.keys())) <= codec._FAST_SCALAR_KEYS
            ):
                if set(map(type, obj.values())) <= fast_scalars:
                    return obj
                return {k: self._walk(v) for k, v in obj.items()}
            if all(self._is_scalar_key(k) for k in obj.keys()):
                return {k: self._walk(v) for k, v in obj.items()}
            if self._strict:
                raise TypeError(
                    "BinaryFrameCodec(strict_types=True) rejects non-scalar dict keys."
                )
            return msgpack.ExtType(
                codec._ExtCode.KV_DICT,
                msgpack.packb(
                    [[self._walk(k), self._walk(v)] for k, v in obj.items()],
                    use_bin_type=True,
                ),
            )
        strict = self._strict
        if _np is not None and not strict and isinstance(obj, _np.generic):
            return obj.item()
        torch_mod = _loaded_torch()
        if torch_mod is not None and (
            obj_type is torch_mod.Tensor
            or (not strict and isinstance(obj, torch_mod.Tensor))
        ):
            return self.encode_tensor(obj)
        if _np is not None and (
            obj_type is _np.ndarray or (not strict and isinstance(obj, _np.ndarray))
        ):
            return self.encode_ndarray(obj)
        if not strict and obj_type is bytearray:
            return self.slab.encode_bytearray(obj)
        if not strict and obj_type is memoryview:
            return self.slab.encode_memoryview(obj)
        if not strict and obj_type is array.array:
            return self.slab.encode_array(obj)
        if obj_type is OrderedDict:
            if (
                not check_bigint
                and not obj.__dict__
                and set(map(type, obj.keys())) <= codec._FAST_SCALAR_KEYS
                and set(map(type, obj.values())) <= fast_scalars
            ):
                items = [[k, v] for k, v in obj.items()]
            else:
                items = [[self._walk(k), self._walk(v)] for k, v in obj.items()]
            attrs = self._walk(obj.__dict__) if obj.__dict__ else None
            return msgpack.ExtType(
                codec._ExtCode.ODICT, msgpack.packb((items, attrs), use_bin_type=True)
            )
        if torch_mod is not None and (
            obj_type is torch_mod.dtype
            or (not strict and isinstance(obj, torch_mod.dtype))
        ):
            return msgpack.ExtType(
                codec._ExtCode.DTYPE, codec.dtype_to_wire_name(obj).encode("utf-8")
            )
        if torch_mod is not None and (
            obj_type is torch_mod.Size
            or (not strict and isinstance(obj, torch_mod.Size))
        ):
            return msgpack.ExtType(
                codec._ExtCode.SIZE, msgpack.packb(list(obj), use_bin_type=True)
            )
        if obj_type is tuple:
            if (
                not check_bigint
                and len(obj) > 4
                and set(map(type, obj)) <= fast_scalars
            ):
                elems = list(obj)
            else:
                elems = [self._walk(v) for v in obj]
            return msgpack.ExtType(
                codec._ExtCode.TUPLE, msgpack.packb(elems, use_bin_type=True)
            )
        if not strict and obj_type is set:
            if (
                not check_bigint
                and len(obj) > 4
                and set(map(type, obj)) <= fast_scalars
            ):
                elems = list(obj)
            else:
                elems = [self._walk(v) for v in obj]
            return msgpack.ExtType(
                codec._ExtCode.SET, msgpack.packb(elems, use_bin_type=True)
            )
        if not strict and not isinstance(obj, type):
            field_names = codec._wire_struct_fields(obj)
            if field_names is not None:
                state: dict[str, Any] = {}
                for field_name in field_names:
                    if hasattr(obj, field_name):
                        state[field_name] = self._walk(getattr(obj, field_name))
                if dataclasses.is_dataclass(obj) and hasattr(obj, "__dict__"):
                    for k, v in obj.__dict__.items():
                        if k not in state:
                            state[k] = self._walk(v)
                return msgpack.ExtType(
                    codec._ExtCode.DATACLASS,
                    msgpack.packb(
                        (codec._encode_type_ref(obj_type), state), use_bin_type=True
                    ),
                )
        if not strict:
            return msgpack.ExtType(codec._ExtCode.PKL, codec._pickle_leaf(obj))
        raise TypeError(
            f"BinaryFrameCodec(strict_types=True) cannot encode object of type {obj_type.__name__}."
        )

    def pack_tree(self, payload: Any) -> bytes:
        """Encode ``payload`` into MessagePack bytes, retrying once on bigint overflow."""
        self._check_bigint = False
        try:
            tree = self._walk(payload)
            packed = msgpack.packb(tree, use_bin_type=True)
        except OverflowError:
            self.reset()
            self._check_bigint = True
            tree = self._walk(payload)
            packed = msgpack.packb(tree, use_bin_type=True)
        assert packed is not None
        return packed


class _BlobSource:
    """Shared cycle-free ``ExtType`` decoder base for ``RLF1`` and ``RLS1`` sources."""

    def __init__(
        self,
        codec: BinaryFrameCodec,
        *,
        raw_mv: memoryview,
        data_base: int,
        payload_len: int,
        strict: bool,
    ) -> None:
        self._codec = codec
        self._strict = strict
        self.slab = _BlobSlabReader(
            codec, raw_mv=raw_mv, data_base=data_base, payload_len=payload_len
        )

    def decode_tensor(self, data: bytes) -> torch.Tensor:
        raise NotImplementedError

    def decode_ndarray(self, data: bytes) -> np.ndarray:
        raise NotImplementedError

    def _unpack_nested(self, data: bytes, label: str) -> Any:
        try:
            return msgpack.unpackb(
                data, raw=False, strict_map_key=False, ext_hook=self.decode_ext
            )
        except msgpack.UnpackException as exc:
            raise ValueError(f"Malformed {label} extension payload: {exc}") from exc

    def decode_ext(self, code: int, data: bytes) -> Any:
        """Decode a single MessagePack ``ExtType`` payload during ``unpackb``."""
        codec = self._codec
        ext_code = codec._ExtCode
        if code == ext_code.TENSOR:
            return self.decode_tensor(data)
        if code == ext_code.NDARRAY:
            return self.decode_ndarray(data)
        if code == ext_code.BYTES:
            return self.slab.decode_bytes(data)
        if code == ext_code.BYTEARRAY:
            return self.slab.decode_bytearray(data)
        if code == ext_code.MEMORYVIEW:
            return self.slab.decode_memoryview(data)
        if code == ext_code.ARRAY:
            return self.slab.decode_array(data)
        if code == ext_code.TUPLE:
            elems = self._unpack_nested(data, "tuple")
            if not isinstance(elems, list):
                raise ValueError(
                    f"Expected list for tuple extension payload, got {type(elems).__name__}."
                )
            return tuple(elems)
        if code == ext_code.SET:
            elems = self._unpack_nested(data, "set")
            if not isinstance(elems, list):
                raise ValueError(
                    f"Expected list for set extension payload, got {type(elems).__name__}."
                )
            return set(elems)
        if code == ext_code.ODICT:
            spec = self._unpack_nested(data, "odict")
            if not isinstance(spec, list) or len(spec) != 2:
                raise ValueError("Malformed OrderedDict extension payload.")
            items, attrs = spec
            if not isinstance(items, list) or any(
                not isinstance(entry, list) or len(entry) != 2 for entry in items
            ):
                raise ValueError("Malformed OrderedDict items payload.")
            od = OrderedDict(items)
            if attrs is not None:
                if not isinstance(attrs, dict):
                    raise ValueError("Malformed OrderedDict attrs payload.")
                od.__dict__.update(attrs)
            return od
        if code == ext_code.KV_DICT:
            items = self._unpack_nested(data, "kv_dict")
            if not isinstance(items, list) or any(
                not isinstance(entry, list) or len(entry) != 2 for entry in items
            ):
                raise ValueError("Malformed kv_dict extension payload.")
            return dict(items)
        if code == ext_code.DTYPE:
            return codec.wire_name_to_dtype(data.decode("utf-8"))
        if code == ext_code.SIZE:
            torch_mod = codec._require_torch("decode torch.Size")
            dims = _BlobSlabReader.unpack_spec(data, "size")
            if any(not isinstance(d, int) or isinstance(d, bool) for d in dims):
                raise ValueError(f"Expected integer dims for torch.Size, got {dims!r}.")
            return torch_mod.Size(dims)
        if code == ext_code.BIGINT:
            return int(data.decode("ascii"))
        if code == ext_code.DATACLASS:
            if self._strict:
                raise ValueError(
                    "BinaryFrameCodec(strict_types=True) refuses dataclass markers."
                )
            spec = self._unpack_nested(data, "dataclass")
            if (
                not isinstance(spec, list)
                or len(spec) != 2
                or not isinstance(spec[0], bytes)
                or not isinstance(spec[1], dict)
            ):
                raise ValueError("Malformed dataclass extension payload.")
            cls_ref, fields_map = spec
            dc_cls = codec._decode_type_ref(cls_ref)
            if dataclasses.is_dataclass(dc_cls):
                inst = object.__new__(dc_cls)
                for k, v in fields_map.items():
                    object.__setattr__(inst, k, v)
                return inst
            return dc_cls(**fields_map)
        if code == ext_code.PKL:
            if self._strict:
                raise ValueError(
                    "BinaryFrameCodec(strict_types=True) refuses pickled payloads."
                )
            import pickle

            return pickle.loads(data)
        raise ValueError(f"Unknown binary frame extension code {code!r}.")

    def unpack_tree(self, buf: bytes | bytearray | memoryview) -> Any:
        """Decode MessagePack bytes in one Cython pass without closure cycles."""
        return msgpack.unpackb(
            buf, raw=False, strict_map_key=False, ext_hook=self.decode_ext
        )


class _FrameBlobSink(_BlobSink):
    """RLF1 blob sink appending tensors and bulk buffers into one trailing slab."""

    def __init__(
        self,
        codec: BinaryFrameCodec,
        *,
        strict: bool,
        staged_d2h: dict[int, tuple[Any, memoryview]],
        d2h_owners: list[Any],
        bulk_threshold: int,
    ) -> None:
        super().__init__(
            codec, strict=strict, base_owners=d2h_owners, bulk_threshold=bulk_threshold
        )
        self._staged_d2h = staged_d2h

    def encode_tensor(self, obj: torch.Tensor) -> msgpack.ExtType:
        if self._strict and (obj.device.type != "cpu" or obj.requires_grad):
            raise TypeError(
                "BinaryFrameCodec(strict_types=True) rejects non-CPU or "
                "requires_grad tensors to preserve device and autograd metadata."
            )
        dtype_name = self._codec.dtype_to_wire_name(obj.dtype)
        staged_hit = self._staged_d2h.get(id(obj))
        if staged_hit is not None:
            owner, mv = staged_hit
            owns_mv = False
        else:
            owner, mv = self._codec.tensor_to_byte_view(obj)
            owns_mv = True
        offset, stored_nbytes, raw_nbytes, codec_name = self.slab.append(
            mv, owner, owns_mv=owns_mv
        )
        return msgpack.ExtType(
            self._codec._ExtCode.TENSOR,
            msgpack.packb(
                (
                    dtype_name,
                    list(obj.shape),
                    offset,
                    stored_nbytes,
                    raw_nbytes,
                    codec_name,
                ),
                use_bin_type=True,
            ),
        )

    def encode_ndarray(self, obj: np.ndarray) -> msgpack.ExtType:
        if obj.dtype.hasobject:
            if self._strict:
                raise TypeError(
                    "BinaryFrameCodec(strict_types=True) rejects object-dtype NumPy arrays."
                )
            return msgpack.ExtType(
                self._codec._ExtCode.PKL, self._codec._pickle_leaf(obj)
            )
        assert _np is not None
        orig_shape = list(obj.shape)
        arr = _np.ascontiguousarray(obj)
        if arr.nbytes == 0:
            mv, owns_mv = memoryview(b""), True
        else:
            mv, owns_mv = self._codec._as_byte_view(arr)
        offset, stored_nbytes, raw_nbytes, codec_name = self.slab.append(
            mv, arr, owns_mv=owns_mv
        )
        return msgpack.ExtType(
            self._codec._ExtCode.NDARRAY,
            msgpack.packb(
                (
                    self._codec._encode_numpy_dtype(obj.dtype),
                    orig_shape,
                    offset,
                    stored_nbytes,
                    raw_nbytes,
                    codec_name,
                ),
                use_bin_type=True,
            ),
        )


class _FrameBlobSource(_BlobSource):
    """RLF1 blob source reading tensors and bulk buffers from a frame view."""

    def __init__(
        self,
        codec: BinaryFrameCodec,
        *,
        raw_mv: memoryview,
        raw_tensor: Any,
        writable_buf: Any,
        data_base: int,
        payload_len: int,
        strict: bool,
    ) -> None:
        super().__init__(
            codec,
            raw_mv=raw_mv,
            data_base=data_base,
            payload_len=payload_len,
            strict=strict,
        )
        self._raw_tensor = raw_tensor
        self._writable_buf = writable_buf
        self._writable_base_offset = data_base if writable_buf is not None else 0

    def _ensure_writable_payload(self) -> tuple[Any, int]:
        """Materialize a writable payload buffer lazily only for uncompressed tensor views."""
        if self._writable_buf is None:
            payload_mv = self.slab.raw_mv[self.slab.data_base :]
            try:
                self._writable_buf = bytearray(payload_mv)
            finally:
                payload_mv.release()
            self._writable_base_offset = 0
        return self._writable_buf, self._writable_base_offset

    def decode_tensor(self, data: bytes) -> torch.Tensor:
        torch_mod = self._codec._require_torch("decode torch.Tensor payload")
        dtype_name, shape, offset, stored_nbytes, raw_nbytes, codec_name = (
            self.slab.unpack_spec(data, "tensor", 6)
        )
        dtype = self._codec.wire_name_to_dtype(dtype_name)
        offset, stored_nbytes, raw_nbytes, codec_name = self.slab.validate_slice(
            offset, stored_nbytes, raw_nbytes, codec_name
        )
        valid_shape = self._codec._validate_shape_and_nbytes(
            shape, dtype.itemsize, raw_nbytes
        )
        if raw_nbytes == 0:
            return torch_mod.empty(valid_shape, dtype=dtype)
        abs_offset = self.slab.data_base + offset
        if codec_name == "none":
            if self._raw_tensor is not None:
                raw_slice = self._raw_tensor[abs_offset : abs_offset + raw_nbytes]
                if raw_slice.storage_offset() % dtype.itemsize != 0:
                    raw_slice = raw_slice.clone()
                return raw_slice.view(dtype).reshape(valid_shape)
            writable_buf, base = self._ensure_writable_payload()
            return self._codec.tensor_from_buffer(
                writable_buf,
                dtype=dtype,
                shape=valid_shape,
                offset=base + offset,
                nbytes=raw_nbytes,
            )
        src_u8 = (
            self._raw_tensor[abs_offset : abs_offset + stored_nbytes]
            if self._raw_tensor is not None
            else None
        )
        comp_mv = self.slab.raw_mv[abs_offset : abs_offset + stored_nbytes]
        try:
            dst_u8 = self._codec._decompress_to_u8_tensor(
                comp_mv,
                src_u8,
                codec_name,
                raw_nbytes,
            )
        finally:
            comp_mv.release()
        return dst_u8.view(dtype).reshape(valid_shape)

    def decode_ndarray(self, data: bytes) -> np.ndarray:
        np_mod = self._codec._require_numpy("decode numpy.ndarray payload")
        dtype_spec, shape, offset, stored_nbytes, raw_nbytes, codec_name = (
            self.slab.unpack_spec(data, "ndarray", 6)
        )
        dtype = self._codec._decode_numpy_dtype(dtype_spec)
        if dtype.hasobject or dtype.itemsize <= 0:
            raise ValueError(f"Refusing unsupported ndarray dtype {dtype_spec!r}.")
        offset, stored_nbytes, raw_nbytes, codec_name = self.slab.validate_slice(
            offset, stored_nbytes, raw_nbytes, codec_name
        )
        valid_shape = self._codec._validate_shape_and_nbytes(
            shape, dtype.itemsize, raw_nbytes
        )
        if raw_nbytes == 0:
            return np_mod.empty(valid_shape, dtype=dtype)
        abs_offset = self.slab.data_base + offset
        count = raw_nbytes // dtype.itemsize
        if codec_name == "none":
            if self._raw_tensor is not None:
                return np_mod.frombuffer(
                    self._raw_tensor[abs_offset : abs_offset + raw_nbytes].numpy(),
                    dtype=dtype,
                    count=count,
                    offset=0,
                ).reshape(valid_shape)
            writable_buf, base = self._ensure_writable_payload()
            return np_mod.frombuffer(
                writable_buf,
                dtype=dtype,
                count=count,
                offset=base + offset,
            ).reshape(valid_shape)
        comp_mv = self.slab.raw_mv[abs_offset : abs_offset + stored_nbytes]
        try:
            if _loaded_torch() is not None:
                src_u8 = (
                    self._raw_tensor[abs_offset : abs_offset + stored_nbytes]
                    if self._raw_tensor is not None
                    else None
                )
                dst_u8 = self._codec._decompress_to_u8_tensor(
                    comp_mv,
                    src_u8,
                    codec_name,
                    raw_nbytes,
                )
                return np_mod.frombuffer(
                    dst_u8.numpy().data.cast("B"),
                    dtype=dtype,
                    count=count,
                    offset=0,
                ).reshape(valid_shape)
            raw_bytes = self._codec._decompress_to_bytes(
                comp_mv,
                codec_name,
                raw_nbytes,
            )
            return np_mod.frombuffer(
                bytearray(raw_bytes),
                dtype=dtype,
                count=count,
                offset=0,
            ).reshape(valid_shape)
        finally:
            comp_mv.release()


class _SplitBlobSink(_BlobSink):
    """RLS1 blob sink routing tensors to dual planes and bulk bytes to the trailing slab."""

    def __init__(
        self,
        codec: BinaryFrameCodec,
        *,
        torch_mod: Any,
        small_accel_inline_bytes: int,
        require_contiguous: bool,
        bulk_threshold: int,
    ) -> None:
        super().__init__(
            codec, strict=False, base_owners=[], bulk_threshold=bulk_threshold
        )
        self._torch = torch_mod
        self._small_accel_inline_bytes = small_accel_inline_bytes
        self._require_contiguous = require_contiguous
        self.cpu_tensors: list[torch.Tensor] = []
        self.accel_tensors: list[torch.Tensor] = []

    def reset(self) -> None:
        """Reset split tensor lists and raw slab chunks before a bigint-overflow retry."""
        self.cpu_tensors.clear()
        self.accel_tensors.clear()
        super().reset()

    def encode_tensor(self, obj: torch.Tensor) -> msgpack.ExtType:
        if self._require_contiguous and not obj.is_contiguous():
            raise ValueError(
                "All tensors must be contiguous when using P2P communication. "
                "Call .contiguous() before sending."
            )
        base = obj.detach().resolve_conj().resolve_neg()
        contig = base if self._require_contiguous else base.contiguous()
        dtype_name = self._codec.dtype_to_wire_name(contig.dtype)
        shape = list(contig.shape)
        if contig.device.type == "cpu":
            idx = len(self.cpu_tensors)
            self.cpu_tensors.append(contig)
            return msgpack.ExtType(
                self._codec._ExtCode.TENSOR,
                msgpack.packb((0, idx, dtype_name, shape, None), use_bin_type=True),
            )
        nbytes = contig.numel() * contig.element_size()
        if (
            self._small_accel_inline_bytes > 0
            and nbytes < self._small_accel_inline_bytes
        ):
            idx = len(self.cpu_tensors)
            self.cpu_tensors.append(contig.cpu().contiguous())
            return msgpack.ExtType(
                self._codec._ExtCode.TENSOR,
                msgpack.packb(
                    (0, idx, dtype_name, shape, str(contig.device)), use_bin_type=True
                ),
            )
        idx = len(self.accel_tensors)
        self.accel_tensors.append(contig)
        return msgpack.ExtType(
            self._codec._ExtCode.TENSOR,
            msgpack.packb(
                (1, idx, dtype_name, shape, str(contig.device)), use_bin_type=True
            ),
        )

    def encode_ndarray(self, obj: np.ndarray) -> msgpack.ExtType:
        if obj.dtype.hasobject:
            return msgpack.ExtType(
                self._codec._ExtCode.PKL, self._codec._pickle_leaf(obj)
            )
        assert _np is not None
        orig_shape = list(obj.shape)
        arr = _np.ascontiguousarray(obj)
        if arr.nbytes == 0:
            byte_tensor = self._torch.empty((0,), dtype=self._torch.uint8)
        else:
            writable = arr if arr.flags.writeable else arr.copy()
            byte_arr = _np.frombuffer(writable.data, dtype=_np.uint8)
            byte_tensor = self._torch.from_numpy(byte_arr)
        idx = len(self.cpu_tensors)
        self.cpu_tensors.append(byte_tensor)
        return msgpack.ExtType(
            self._codec._ExtCode.NDARRAY,
            msgpack.packb(
                (idx, self._codec._encode_numpy_dtype(obj.dtype), orig_shape),
                use_bin_type=True,
            ),
        )


class _SplitBlobSource(_BlobSource):
    """RLS1 blob source restoring tensors by slot and bulk buffers from the trailing slab."""

    def __init__(
        self,
        codec: BinaryFrameCodec,
        *,
        raw_mv: memoryview,
        data_base: int,
        payload_len: int,
        cpu_tensors: list[torch.Tensor],
        accel_tensors: list[torch.Tensor],
        target_accel_device: torch.device | str | Callable[[], torch.device] | None,
    ) -> None:
        super().__init__(
            codec,
            raw_mv=raw_mv,
            data_base=data_base,
            payload_len=payload_len,
            strict=False,
        )
        self._cpu_tensors = cpu_tensors
        self._accel_tensors = accel_tensors
        self._target_accel_device = target_accel_device
        self._resolved_accel_device: torch.device | str | None = None
        self._accel_device_resolved = False
        self.moved_accel_device: torch.device | None = None

    def _get_target_accel_device(self) -> torch.device | str | None:
        if not self._accel_device_resolved:
            self._resolved_accel_device = (
                self._target_accel_device()
                if callable(self._target_accel_device)
                else self._target_accel_device
            )
            self._accel_device_resolved = True
        return self._resolved_accel_device

    def decode_tensor(self, data: bytes) -> torch.Tensor:
        is_accel, idx, _dtype_name, _shape, dev_str = self.slab.unpack_spec(
            data, "split tensor", 5
        )
        if is_accel:
            return self._accel_tensors[int(idx)]
        t = self._cpu_tensors[int(idx)]
        if dev_str is not None and self._target_accel_device is not None:
            target_dev = self._get_target_accel_device()
            if target_dev is not None:
                t = t.to(target_dev, non_blocking=True)
                if t.device.type != "cpu":
                    self.moved_accel_device = t.device
        return t

    def decode_ndarray(self, data: bytes) -> np.ndarray:
        np_mod = self._codec._require_numpy("reassemble numpy.ndarray payload")
        idx, dtype_spec, shape_list = self.slab.unpack_spec(data, "split ndarray", 3)
        t = self._cpu_tensors[int(idx)]
        target_dtype = self._codec._decode_numpy_dtype(dtype_spec)
        shape = tuple(int(d) for d in shape_list)
        if t.numel() == 0:
            return np_mod.empty(shape, dtype=target_dtype)
        arr = t.numpy()
        if arr.dtype != target_dtype:
            arr = arr.view(target_dtype)
        return arr.reshape(shape)


class BinaryFrameCodec:
    """Encode and decode nested Python payloads with zero-copy bulk buffer slabs.

    Both single-stream ``RLF1`` frames (HTTP/WS/metadata) and dual-plane
    ``RLS1`` split skeletons (``Connection``/``Channel``/``broadcast``) share
    the same single-pass ``ExtType`` encoder/decoder and unified bulk buffer
    abstraction (``torch.Tensor``, ``numpy.ndarray``, and large ``bytes`` /
    ``bytearray`` / ``memoryview`` / ``array.array``).
    """

    class _ExtCode(IntEnum):
        """MessagePack ``ExtType`` wire codes shared by ``RLF1`` and ``RLS1``."""

        TENSOR = 1
        NDARRAY = 2
        BYTES = 3
        BYTEARRAY = 4
        MEMORYVIEW = 5
        ARRAY = 6
        TUPLE = 7
        SET = 8
        ODICT = 9
        KV_DICT = 10
        DTYPE = 11
        SIZE = 12
        BIGINT = 13
        DATACLASS = 14
        PKL = 15

    CONTENT_TYPE: ClassVar[str] = "application/x-rlinf-frame"
    _FRAME_MAGIC: ClassVar[bytes] = b"RLF1"
    _SPLIT_MAGIC: ClassVar[bytes] = b"RLS1"
    _PREFIX_STRUCT: ClassVar[struct.Struct] = struct.Struct("<4sI")
    _DEFAULT_BULK_BYTES_THRESHOLD: ClassVar[int] = 64 * 1024
    # Scalar fast-path sets: exclude ``bytes`` from value fast paths so large
    # bytes blobs (>= bulk_bytes_threshold) route through the Bulk Buffer sink.
    _FAST_SCALARS_NO_BYTES: ClassVar[frozenset[type]] = frozenset(
        (int, float, str, bool, type(None))
    )
    _FAST_SCALARS_WITH_BYTES: ClassVar[frozenset[type]] = frozenset(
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
            return u8, u8.numpy().data.cast("B")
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

    @staticmethod
    def _as_byte_view(buf: Any) -> tuple[memoryview, bool]:
        """Return a contiguous 1D byte ``memoryview`` and whether this call created it."""
        if isinstance(buf, memoryview):
            if buf.nbytes == 0:
                return memoryview(b""), True
            if buf.ndim == 1 and buf.format == "B" and buf.c_contiguous:
                return buf, False
            if buf.c_contiguous:
                return buf.cast("B"), True
            return memoryview(buf.tobytes()), True
        mv = memoryview(buf)
        if mv.nbytes == 0:
            mv.release()
            return memoryview(b""), True
        if mv.ndim == 1 and mv.format == "B" and mv.c_contiguous:
            return mv, True
        try:
            casted = mv.cast("B") if mv.c_contiguous else memoryview(mv.tobytes())
        finally:
            mv.release()
        return casted, True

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
                compression to a tensor or bulk buffer.
            max_decompressed_bytes: Maximum allowed raw tensor/bulk payload
                size in bytes during decoding.
            d2h_ring_bytes: Capacity of the lazily allocated pinned host
                staging ring used to batch accelerator-to-host tensor copies.
            strict_types: When ``True``, only encode exact built-in container
                and scalar types plus CPU tensors without autograd state, and
                refuse dataclass/pickle extension frames on decode.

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
        self._bulk_bytes_threshold = self._DEFAULT_BULK_BYTES_THRESHOLD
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

    @classmethod
    def _collect_device_tensors(
        cls,
        obj: Any,
        torch_mod: Any,
        fast_scalars: frozenset[type],
        device_tensors: dict[int, torch.Tensor],
    ) -> None:
        """Recursively collect unique non-empty non-CPU tensors without closure cycles."""
        _type = type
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
                cls._collect_device_tensors(v, torch_mod, fast_scalars, device_tensors)
            return
        if t is dict:
            if not obj or set(map(_type, obj.values())) <= fast_scalars:
                return
            for v in obj.values():
                cls._collect_device_tensors(v, torch_mod, fast_scalars, device_tensors)
            return
        if isinstance(obj, torch_mod.Tensor):
            if obj.device.type not in ("cpu", "meta") and obj.numel() > 0:
                device_tensors.setdefault(id(obj), obj)
        elif isinstance(obj, dict):
            for v in obj.values():
                cls._collect_device_tensors(v, torch_mod, fast_scalars, device_tensors)
        elif isinstance(obj, (list, tuple, set)):
            for v in obj:
                cls._collect_device_tensors(v, torch_mod, fast_scalars, device_tensors)
        elif not isinstance(obj, type):
            field_names = cls._wire_struct_fields(obj)
            if field_names is not None:
                seen_fields: set[str] = set()
                for field_name in field_names:
                    if hasattr(obj, field_name):
                        seen_fields.add(field_name)
                        cls._collect_device_tensors(
                            getattr(obj, field_name),
                            torch_mod,
                            fast_scalars,
                            device_tensors,
                        )
                if dataclasses.is_dataclass(obj) and hasattr(obj, "__dict__"):
                    for k, v in obj.__dict__.items():
                        if k not in seen_fields:
                            cls._collect_device_tensors(
                                v, torch_mod, fast_scalars, device_tensors
                            )

    def _stage_device_tensors(
        self,
        payload: Any,
    ) -> tuple[dict[int, tuple[Any, memoryview]], list[Any]]:
        """Batch-copy all non-CPU tensors in ``payload`` with one stream sync."""
        torch_mod = _loaded_torch()
        if torch_mod is None:
            return {}, []
        fast_scalars = self._FAST_SCALARS_WITH_BYTES
        if type(payload) in fast_scalars:
            return {}, []
        device_tensors: dict[int, torch.Tensor] = {}

        # 1. Collect all unique non-empty non-CPU tensors recursively via a
        #    stateless classmethod (no closure cycle and native RecursionError
        #    protection on cyclic containers).
        self._collect_device_tensors(payload, torch_mod, fast_scalars, device_tensors)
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

        # 3. Copy device tensors into the staging slice; use non-blocking D2H
        #    copies with a single per-device sync only when the ring is pinned.
        use_nb = bool(lease is not None and self._d2h_ring.is_pinned)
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
                assert staging_tensor is not None
                staging_slice = staging_tensor[pos:end]
                staging_slice.copy_(flat_u8, non_blocking=use_nb)
                staged[tid] = (staging_slice, staging_mv[pos:end])
                if use_nb:
                    devices_to_sync[str(tensor.device)] = tensor.device
                pos = end
            for dev in devices_to_sync.values():
                self._sync_device_stream(dev)
        except BaseException:
            if lease is not None:
                lease.release()
            raise

        return staged, extra_owners

    # ------------------------------------------------------------------
    # Chunk ownership helpers (shared by RLF1 and RLS1 gather paths)
    # ------------------------------------------------------------------

    @staticmethod
    def _release_chunks(chunks: list[Any], owners: list[Any]) -> None:
        """Release ring leases and codec-created memoryviews held by encoded chunks."""
        for item in owners:
            if isinstance(item, RingBufferLease):
                item.release()
            elif (
                isinstance(item, tuple)
                and len(item) == 2
                and isinstance(item[1], memoryview)
            ):
                item[1].release()
        chunks.clear()
        owners.clear()

    @staticmethod
    def _freeze_mutable_chunks(
        chunks: list[bytes | bytearray | memoryview],
        owners: list[Any],
    ) -> None:
        """Snapshot non-``bytes`` bulk chunks to immutable ``bytes`` for async sends."""
        for idx, chunk in enumerate(chunks):
            if isinstance(chunk, bytearray):
                chunks[idx] = bytes(chunk)
            elif isinstance(chunk, memoryview):
                chunks[idx] = chunk.tobytes()
        for item in owners:
            if (
                isinstance(item, tuple)
                and len(item) == 2
                and isinstance(item[1], memoryview)
            ):
                item[1].release()
        owners.clear()

    # ------------------------------------------------------------------
    # RLF1 single-stream frame API (HTTP / WebSocket / control headers)
    # ------------------------------------------------------------------

    def encode_chunks(
        self,
        payload: Any,
    ) -> tuple[list[bytes | bytearray | memoryview], int, list[Any]]:
        """Encode ``payload`` into gather-write chunks without concatenating bulk buffers.

        Tensors, NumPy arrays, and large Buffer Protocol objects are placed
        directly into raw payload chunks, primitives and containers encode in
        MessagePack with ``ExtType`` descriptors, and unknown custom Python
        leaves fall back to leaf-level pickle (unless ``strict_types=True``).
        """
        if self.strict_types:
            staged_d2h: dict[int, tuple[Any, memoryview]] = {}
            d2h_owners: list[Any] = []
        else:
            staged_d2h, d2h_owners = self._stage_device_tensors(payload)

        sink = _FrameBlobSink(
            self,
            strict=self.strict_types,
            staged_d2h=staged_d2h,
            d2h_owners=d2h_owners,
            bulk_threshold=self._bulk_bytes_threshold,
        )
        try:
            header_bytes = sink.pack_tree(payload)
            prefix = self._PREFIX_STRUCT.pack(self._FRAME_MAGIC, len(header_bytes))
        except BaseException:
            self._release_chunks(sink.slab.data_chunks, sink.slab.owners)
            raise
        chunks: list[bytes | bytearray | memoryview] = [
            prefix,
            header_bytes,
            *sink.slab.data_chunks,
        ]
        total_bytes = len(prefix) + len(header_bytes) + sink.slab.cursor
        return chunks, total_bytes, sink.slab.owners

    def encode_frame(
        self,
        payload: Any,
        *,
        ring: StagingRingBuffer | None = None,
        coalesce_threshold: int = 256 * 1024,
    ) -> EncodedFrame:
        """Encode ``payload`` into a ring-coalesced small frame or gather chunks."""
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
                    owners=[(buf, mv)],
                )
            except BaseException:
                if wire_lease is not None:
                    wire_lease.release()
                raise
            finally:
                self._release_chunks(chunks, owners)

        return EncodedFrame(
            body=None,
            chunks=chunks,
            total_bytes=total_bytes,
            leases=owner_leases,
            owners=owners,
        )

    def encode(self, payload: Any) -> bytearray:
        """Encode ``payload`` into a single contiguous ``bytearray``."""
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
            self._release_chunks(chunks, owners)

    def decode(
        self,
        buffer: bytearray | memoryview | bytes | torch.Tensor | np.ndarray,
    ) -> Any:
        """Decode an ``RLF1`` binary frame back into Python objects and tensors.

        Immutable ``bytes`` inputs are decoded without copying unless an
        uncompressed ``torch.Tensor`` or ``numpy.ndarray`` requires a writable
        backing view.
        """
        raw_tensor: Any = None
        writable_buf: Any = None
        owns_raw_mv = True
        torch_mod = _loaded_torch()
        if _is_torch_tensor(buffer):
            assert torch_mod is not None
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
        elif (
            _np is not None
            and isinstance(buffer, _np.ndarray)
            and buffer.flags.writeable
            and buffer.flags.c_contiguous
        ):
            writable_buf = buffer
            raw_mv, owns_raw_mv = self._as_byte_view(buffer)
        elif isinstance(buffer, bytearray):
            writable_buf = buffer
            raw_mv, owns_raw_mv = self._as_byte_view(buffer)
        elif isinstance(buffer, memoryview):
            if buffer.c_contiguous:
                raw_mv, owns_raw_mv = self._as_byte_view(buffer)
                if not buffer.readonly and buffer.nbytes > 0:
                    writable_buf = raw_mv
            else:
                writable_buf = bytearray(buffer.tobytes())
                raw_mv, owns_raw_mv = self._as_byte_view(writable_buf)
        elif isinstance(buffer, bytes):
            raw_mv, owns_raw_mv = self._as_byte_view(buffer)
        else:
            writable_buf = bytearray(buffer)
            raw_mv, owns_raw_mv = self._as_byte_view(writable_buf)

        try:
            total_len = len(raw_mv)
            prefix_size = self._PREFIX_STRUCT.size
            if total_len < prefix_size:
                raise ValueError(
                    f"Binary frame too short: expected at least {prefix_size} "
                    f"bytes, got {total_len}."
                )
            magic, header_len = self._PREFIX_STRUCT.unpack_from(raw_mv, 0)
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
            header_slice = raw_mv[prefix_size:data_base]
            try:
                source = _FrameBlobSource(
                    self,
                    raw_mv=raw_mv,
                    raw_tensor=raw_tensor,
                    writable_buf=writable_buf,
                    data_base=data_base,
                    payload_len=total_len - data_base,
                    strict=self.strict_types,
                )
                return source.unpack_tree(header_slice)
            finally:
                header_slice.release()
        finally:
            if owns_raw_mv:
                raw_mv.release()

    # ------------------------------------------------------------------
    # Compression helpers (shared by RLF1 bulk buffers)
    # ------------------------------------------------------------------

    def _compress(
        self, view: bytes | bytearray | memoryview, owner: Any
    ) -> tuple[bytes | memoryview, Any | None]:
        torch_mod = _loaded_torch()
        native = (
            self._get_native_codec(self.compression) if torch_mod is not None else None
        )
        if native is not None and torch_mod is not None:
            src: Any = (
                owner
                if (
                    isinstance(owner, torch_mod.Tensor)
                    and owner.dtype == torch_mod.uint8
                    and owner.device.type == "cpu"
                )
                else view
            )
            bound = native.compress_bound(len(view))
            if bound is not None and bound > 0:
                dst = torch_mod.empty(bound, dtype=torch_mod.uint8)
                if self.compression == "zstd":
                    with self._zstd_lock:
                        n = native.compress_into(src, dst)
                else:
                    n = native.compress_into(src, dst)
                return StagingRingBuffer._tensor_memoryview(dst[:n], n), dst
        if self.compression == "lz4":
            try:
                import lz4.block as py_lz4_block  # pyright: ignore[reportMissingImports]
            except ImportError as exc:
                raise RuntimeError(
                    "Neither system liblz4 nor python lz4 is installed."
                ) from exc
            return py_lz4_block.compress(view, store_size=False), None
        if self.compression == "zstd":
            try:
                import zstandard as py_zstd  # pyright: ignore[reportMissingImports]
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
                import lz4.block as py_lz4_block  # pyright: ignore[reportMissingImports]
            except ImportError as exc:
                raise RuntimeError(
                    "Neither system liblz4 nor python lz4 is installed."
                ) from exc
            return bytearray(
                py_lz4_block.decompress(view, uncompressed_size=raw_nbytes)
            )
        if codec_name == "zstd":
            try:
                import zstandard as py_zstd  # pyright: ignore[reportMissingImports]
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
            src: Any = src_u8 if src_u8 is not None else view
            dst = torch_mod.empty(raw_nbytes, dtype=torch_mod.uint8)
            if codec_name == "zstd":
                with self._zstd_lock:
                    native.decompress_into(src, len(view), dst)
            else:
                native.decompress_into(src, len(view), dst)
            return dst
        raw = self._decompress_to_bytes(view, codec_name, raw_nbytes)
        return torch_mod.frombuffer(raw, dtype=torch_mod.uint8)

    # ------------------------------------------------------------------
    # RLS1 dual-plane split API (Connection / Channel / Broadcast)
    # ------------------------------------------------------------------

    @staticmethod
    def _coalesce_chunks_bytes(
        chunks: list[bytes | bytearray | memoryview],
    ) -> bytes:
        """Concatenate gather chunks into a single ``bytes`` buffer."""
        return b"".join(chunks)

    _SCAN_FAST_SCALARS: ClassVar[frozenset[type]] = frozenset(
        (
            int,
            float,
            str,
            bytes,
            bytearray,
            memoryview,
            bool,
            type(None),
            *((_np.ndarray,) if _np is not None else ()),
        )
    )

    @classmethod
    def _scan_accelerator_tensor(
        cls,
        value: Any,
        tensor_cls: type[Any],
        fast_scalars: frozenset[type],
    ) -> bool:
        """Recursively scan ``value`` for non-CPU, non-meta tensors without closure cycles."""
        _type = type
        vtype = _type(value)
        if vtype in fast_scalars:
            return False
        if vtype is tensor_cls or isinstance(value, tensor_cls):
            return value.device.type not in ("cpu", "meta")
        if vtype is list:
            if not value or (len(value) > 4 and set(map(_type, value)) <= fast_scalars):
                return False
            return any(
                cls._scan_accelerator_tensor(item, tensor_cls, fast_scalars)
                for item in value
            )
        if vtype is dict:
            if not value:
                return False
            keys_scalar = set(map(_type, value.keys())) <= fast_scalars
            vals_scalar = set(map(_type, value.values())) <= fast_scalars
            if keys_scalar and vals_scalar:
                return False
            if not keys_scalar and any(
                cls._scan_accelerator_tensor(k, tensor_cls, fast_scalars)
                for k in value.keys()
            ):
                return True
            return (not vals_scalar) and any(
                cls._scan_accelerator_tensor(v, tensor_cls, fast_scalars)
                for v in value.values()
            )
        if vtype is OrderedDict:
            if value.__dict__ and cls._scan_accelerator_tensor(
                value.__dict__, tensor_cls, fast_scalars
            ):
                return True
            return any(
                cls._scan_accelerator_tensor(k, tensor_cls, fast_scalars)
                or cls._scan_accelerator_tensor(v, tensor_cls, fast_scalars)
                for k, v in value.items()
            )
        if vtype is tuple or vtype is set or isinstance(value, (list, tuple, set)):
            return any(
                cls._scan_accelerator_tensor(item, tensor_cls, fast_scalars)
                for item in value
            )
        if isinstance(value, dict):
            return any(
                cls._scan_accelerator_tensor(k, tensor_cls, fast_scalars)
                or cls._scan_accelerator_tensor(v, tensor_cls, fast_scalars)
                for k, v in value.items()
            )
        if not isinstance(value, type):
            field_names = cls._wire_struct_fields(value)
            if field_names is not None:
                seen_fields: set[str] = set()
                for field_name in field_names:
                    if hasattr(value, field_name):
                        seen_fields.add(field_name)
                        if cls._scan_accelerator_tensor(
                            getattr(value, field_name), tensor_cls, fast_scalars
                        ):
                            return True
                if dataclasses.is_dataclass(value) and hasattr(value, "__dict__"):
                    for k, v in value.__dict__.items():
                        if k not in seen_fields and cls._scan_accelerator_tensor(
                            v, tensor_cls, fast_scalars
                        ):
                            return True
        return False

    @classmethod
    def contains_accelerator_tensor(cls, obj: Any) -> bool:
        """Return whether ``obj`` contains any non-CPU, non-meta PyTorch tensor.

        Returns ``False`` without importing ``torch`` if PyTorch is not loaded.
        """
        torch_mod = _loaded_torch()
        if torch_mod is None:
            return False
        return cls._scan_accelerator_tensor(
            obj, torch_mod.Tensor, cls._SCAN_FAST_SCALARS
        )

    def split_payload_chunks(
        self,
        payload: Any,
        *,
        small_accel_inline_bytes: int = 0,
        require_contiguous: bool = False,
    ) -> tuple[
        list[bytes | bytearray | memoryview],
        list[torch.Tensor],
        list[torch.Tensor],
        list[Any],
    ]:
        """Recursively split a nested payload into ``RLS1`` gather chunks and tensor lists.

        Extracts CPU tensors and NumPy arrays into ``cpu_tensors`` and
        accelerator tensors into ``accel_tensors``, while routing large
        non-tensor Buffer Protocol objects (``bytes``, ``bytearray``,
        ``memoryview``, ``array.array``) into zero-copy trailing chunks of the
        ``RLS1`` skeleton frame so they transfer in a single batched write.
        """
        torch_mod = self._require_torch("split dual-plane tensor payloads")
        sink = _SplitBlobSink(
            self,
            torch_mod=torch_mod,
            small_accel_inline_bytes=small_accel_inline_bytes,
            require_contiguous=require_contiguous,
            bulk_threshold=self._bulk_bytes_threshold,
        )
        try:
            header_bytes = sink.pack_tree(payload)
            prefix = self._PREFIX_STRUCT.pack(self._SPLIT_MAGIC, len(header_bytes))
        except BaseException:
            self._release_chunks(sink.slab.data_chunks, sink.slab.owners)
            raise
        chunks: list[bytes | bytearray | memoryview] = [
            prefix,
            header_bytes,
            *sink.slab.data_chunks,
        ]
        return chunks, sink.cpu_tensors, sink.accel_tensors, sink.slab.owners

    def split_payload(
        self,
        payload: Any,
        *,
        small_accel_inline_bytes: int = 0,
        require_contiguous: bool = False,
    ) -> tuple[bytes, list[torch.Tensor], list[torch.Tensor]]:
        """Recursively split an arbitrary nested payload for dual-plane transport.

        Returns a single contiguous ``RLS1`` skeleton ``bytes`` buffer alongside
        ``cpu_tensors`` and ``accel_tensors``.
        """
        chunks, cpu_tensors, accel_tensors, owners = self.split_payload_chunks(
            payload,
            small_accel_inline_bytes=small_accel_inline_bytes,
            require_contiguous=require_contiguous,
        )
        try:
            skeleton = self._coalesce_chunks_bytes(chunks)
        finally:
            self._release_chunks(chunks, owners)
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
        """Reconstruct a payload split by :meth:`split_payload` in one Cython pass."""
        self._require_torch("reassemble dual-plane tensor payloads")
        raw_mv, owns_raw_mv = self._as_byte_view(skeleton_bytes)
        try:
            prefix_size = self._PREFIX_STRUCT.size
            total_len = len(raw_mv)
            if total_len < prefix_size:
                raise ValueError(
                    f"Split skeleton too short: expected at least {prefix_size} "
                    f"bytes, got {total_len}."
                )
            magic, header_len = self._PREFIX_STRUCT.unpack_from(raw_mv, 0)
            if magic != self._SPLIT_MAGIC:
                raise ValueError(
                    f"Invalid split skeleton header: expected {self._SPLIT_MAGIC!r}, got {magic!r}."
                )
            data_base = prefix_size + header_len
            if data_base > total_len:
                raise ValueError(
                    f"Corrupt split skeleton header length {header_len} exceeds "
                    f"buffer size {total_len}."
                )
            header_slice = raw_mv[prefix_size:data_base]
            try:
                source = _SplitBlobSource(
                    self,
                    raw_mv=raw_mv,
                    data_base=data_base,
                    payload_len=total_len - data_base,
                    cpu_tensors=cpu_tensors,
                    accel_tensors=accel_tensors,
                    target_accel_device=target_accel_device,
                )
                restored = source.unpack_tree(header_slice)
            finally:
                header_slice.release()
            if source.moved_accel_device is not None:
                self._sync_device_stream(source.moved_accel_device)
            return restored
        finally:
            if owns_raw_mv:
                raw_mv.release()

    def encode_meta(self, obj: Any) -> bytes | bytearray:
        """Encode control metadata via ``RLF1`` with ``PKL1`` pickle fallback."""
        try:
            return self.encode(obj)
        except (TypeError, ValueError, OverflowError):
            import pickle

            try:
                raw = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception:
                import cloudpickle

                raw = cloudpickle.dumps(obj)
            return b"PKL1" + raw

    def decode_meta(self, raw: bytes | bytearray | memoryview) -> Any:
        """Decode control metadata produced by :meth:`encode_meta`."""
        mv, owns_mv = self._as_byte_view(raw)
        try:
            if len(mv) >= 4:
                magic_slice = mv[:4]
                try:
                    magic = bytes(magic_slice)
                finally:
                    magic_slice.release()
                if magic == b"RLF1":
                    return self.decode(mv)
                if magic == b"PKL1":
                    import pickle

                    pkl_slice = mv[4:]
                    try:
                        return pickle.loads(pkl_slice)
                    finally:
                        pkl_slice.release()
            import pickle

            return pickle.loads(bytes(mv))
        finally:
            if owns_mv:
                mv.release()
