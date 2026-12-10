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

import math
import struct
from typing import Any, Literal

import lz4.block
import msgpack
import numpy as np
import torch
import zstandard

BINARY_FRAME_CONTENT_TYPE = "application/x-rlinf-frame"
_FRAME_MAGIC = b"RLF1"
_PREFIX_STRUCT = struct.Struct("<4sI")
_MARKER_KEY = "__rlf__"

CompressionCodec = Literal["none", "lz4", "zstd"]

_DTYPE_TO_NAME: dict[torch.dtype, str] = {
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
}
for _fp8_attr, _fp8_name in (
    ("float8_e4m3fn", "f8_e4m3fn"),
    ("float8_e5m2", "f8_e5m2"),
):
    _fp8_dtype = getattr(torch, _fp8_attr, None)
    if _fp8_dtype is not None:
        _DTYPE_TO_NAME[_fp8_dtype] = _fp8_name

_NAME_TO_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_NAME.items()}


def dtype_to_wire_name(dtype: torch.dtype) -> str:
    """Map a PyTorch dtype to its stable wire name.

    Args:
        dtype: PyTorch dtype to encode.

    Returns:
        Compact wire name such as ``"bf16"`` or ``"f32"``.

    Raises:
        ValueError: If ``dtype`` is not supported by the binary frame codec.
    """
    name = _DTYPE_TO_NAME.get(dtype)
    if name is None:
        supported = sorted(_NAME_TO_DTYPE)
        raise ValueError(
            f"Unsupported torch.dtype {dtype!r}; supported dtypes: {supported}."
        )
    return name


def wire_name_to_dtype(name: str) -> torch.dtype:
    """Resolve a wire dtype name back to a PyTorch dtype.

    Args:
        name: Compact wire name produced by :func:`dtype_to_wire_name`.

    Returns:
        Corresponding PyTorch dtype.

    Raises:
        ValueError: If ``name`` is not a recognized dtype name.
    """
    dtype = _NAME_TO_DTYPE.get(name)
    if dtype is None:
        supported = sorted(_NAME_TO_DTYPE)
        raise ValueError(f"Unknown wire dtype {name!r}; expected one of {supported}.")
    return dtype


def tensor_to_byte_view(tensor: torch.Tensor) -> tuple[torch.Tensor, memoryview]:
    """Return a CPU contiguous uint8 tensor owner and its zero-copy byte view.

    Viewing as ``torch.uint8`` after flattening works across every dtype,
    including ``bfloat16`` and ``float8`` types that ``Tensor.numpy()`` rejects.
    Callers must keep the returned owner tensor alive while using the view.

    Args:
        tensor: Tensor to expose as raw bytes.

    Returns:
        Tuple of ``(owner_uint8_tensor, byte_memoryview)``.
    """
    flat = tensor.detach().cpu().contiguous().reshape(-1)
    if flat.numel() == 0:
        empty = torch.empty(0, dtype=torch.uint8)
        return empty, memoryview(b"")
    u8 = flat.view(torch.uint8)
    return u8, memoryview(u8.numpy()).cast("B")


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


def tensor_from_buffer(
    buf: bytearray | memoryview,
    *,
    dtype: torch.dtype,
    shape: list[int] | tuple[int, ...],
    offset: int,
    nbytes: int,
) -> torch.Tensor:
    """Reconstruct a PyTorch tensor directly over a writable byte buffer.

    Args:
        buf: Writable byte buffer backing the tensor data.
        dtype: Target PyTorch dtype.
        shape: Target tensor shape.
        offset: Byte offset inside ``buf``.
        nbytes: Byte length of the tensor payload.

    Returns:
        PyTorch tensor viewing ``buf[offset : offset + nbytes]``.
    """
    valid_shape = _validate_shape_and_nbytes(shape, dtype.itemsize, nbytes)
    if nbytes == 0:
        return torch.empty(valid_shape, dtype=dtype)
    raw = torch.frombuffer(buf, dtype=torch.uint8, count=nbytes, offset=offset)
    return raw.view(dtype).reshape(valid_shape)


class BinaryFrameCodec:
    """Encode and decode nested Python payloads without ``pickle``.

    Nested ``torch.Tensor`` and ``numpy.ndarray`` leaves are replaced with
    lightweight descriptors in a MessagePack header, and their raw bytes are
    appended directly after the header.
    """

    def __init__(
        self,
        compression: CompressionCodec = "none",
        min_compress_bytes: int = 4096,
        max_decompressed_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        """Initialize the binary frame codec.

        Args:
            compression: Optional payload compression (``"none"``, ``"lz4"``,
                or ``"zstd"``).
            min_compress_bytes: Minimum raw byte size before applying
                compression to a tensor or array buffer.
            max_decompressed_bytes: Maximum allowed raw tensor/array payload
                size in bytes during decoding.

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
        self.compression: CompressionCodec = compression
        self.min_compress_bytes = min_compress_bytes
        self.max_decompressed_bytes = max_decompressed_bytes

    def encode_chunks(
        self, payload: Any
    ) -> tuple[list[bytes | memoryview], int, list[Any]]:
        """Encode ``payload`` into gather-write chunks without concatenating tensors.

        Unsupported object types fail with ``TypeError``; pickle fallback is
        intentionally disabled.

        Args:
            payload: Nested Python object containing primitives, dicts, lists,
                tuples, ``torch.Tensor``, and ``numpy.ndarray``.

        Returns:
            Tuple of ``(chunks, total_bytes, owners)`` where ``owners`` must
            remain alive until all ``memoryview`` chunks have been transmitted.
        """
        data_chunks: list[bytes | memoryview] = []
        owners: list[Any] = []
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
                compressed = self._compress(mv)
                if len(compressed) < raw_len:
                    offset = cursor
                    data_chunks.append(compressed)
                    cursor += len(compressed)
                    return offset, len(compressed), self.compression
            offset = cursor
            data_chunks.append(mv)
            owners.append(owner)
            cursor += raw_len
            return offset, raw_len, "none"

        def _transform(obj: Any) -> Any:
            if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
                return obj
            if isinstance(obj, np.generic):
                return obj.item()
            if isinstance(obj, torch.Tensor):
                dtype_name = dtype_to_wire_name(obj.dtype)
                owner, mv = tensor_to_byte_view(obj)
                raw_nbytes = len(mv)
                offset, stored_nbytes, codec_name = _append_blob(mv, owner)
                return {
                    _MARKER_KEY: "tensor",
                    "dtype": dtype_name,
                    "shape": list(obj.shape),
                    "offset": offset,
                    "nbytes": stored_nbytes,
                    "raw_nbytes": raw_nbytes,
                    "codec": codec_name,
                }
            if isinstance(obj, np.ndarray):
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
                    _MARKER_KEY: "ndarray",
                    "dtype": arr.dtype.str,
                    "shape": list(arr.shape),
                    "offset": offset,
                    "nbytes": stored_nbytes,
                    "raw_nbytes": raw_nbytes,
                    "codec": codec_name,
                }
            if isinstance(obj, (bytearray, memoryview)):
                raw = bytes(obj)
                return raw
            if isinstance(obj, dict):
                if _MARKER_KEY in obj:
                    raise ValueError(
                        f"Reserved wire marker key {_MARKER_KEY!r} cannot appear in user dicts."
                    )
                return {k: _transform(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_transform(v) for v in obj]
            if isinstance(obj, tuple):
                return {_MARKER_KEY: "tuple", "v": [_transform(v) for v in obj]}
            raise TypeError(
                f"BinaryFrameCodec cannot encode object of type {type(obj).__name__}; "
                "pickle fallback is disabled."
            )

        header_obj = _transform(payload)
        header_bytes = msgpack.packb(header_obj, use_bin_type=True)
        prefix = _PREFIX_STRUCT.pack(_FRAME_MAGIC, len(header_bytes))
        chunks: list[bytes | memoryview] = [prefix, header_bytes, *data_chunks]
        total_bytes = len(prefix) + len(header_bytes) + cursor
        return chunks, total_bytes, owners

    def encode(self, payload: Any) -> bytearray:
        """Encode ``payload`` into a single contiguous ``bytearray``.

        Args:
            payload: Nested Python object to encode.

        Returns:
            Encoded binary frame buffer.
        """
        chunks, total_bytes, owners = self.encode_chunks(payload)
        out = bytearray(total_bytes)
        pos = 0
        for chunk in chunks:
            end = pos + len(chunk)
            out[pos:end] = chunk
            pos = end
        del owners
        return out

    def decode(self, buffer: bytearray | memoryview | bytes) -> Any:
        """Decode a binary frame back into Python objects, tensors, and arrays.

        Args:
            buffer: Complete encoded binary frame. Passing a writable
                ``bytearray`` enables zero-copy tensor reconstruction.

        Returns:
            Decoded Python object with reconstructed ``torch.Tensor`` and
            ``numpy.ndarray`` leaves.

        Raises:
            ValueError: If the frame magic, header length, or payload slice
                bounds are invalid.
        """
        if len(buffer) < _PREFIX_STRUCT.size:
            raise ValueError(
                f"Binary frame too short: expected at least {_PREFIX_STRUCT.size} "
                f"bytes, got {len(buffer)}."
            )
        buf = buffer if isinstance(buffer, bytearray) else bytearray(buffer)
        magic, header_len = _PREFIX_STRUCT.unpack_from(buf, 0)
        if magic != _FRAME_MAGIC:
            raise ValueError(
                f"Invalid binary frame magic: expected {_FRAME_MAGIC!r}, got {magic!r}."
            )
        data_base = _PREFIX_STRUCT.size + header_len
        if data_base > len(buf):
            raise ValueError(
                f"Corrupt binary frame header length {header_len} exceeds "
                f"buffer size {len(buf)}."
            )
        header_obj = msgpack.unpackb(
            memoryview(buf)[_PREFIX_STRUCT.size : data_base],
            raw=False,
            strict_map_key=False,
        )
        payload_len = len(buf) - data_base

        def _extract_raw_buf(desc: dict[str, Any]) -> tuple[bytearray, int, int]:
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
            if codec_name == "none":
                if raw_nbytes != stored_nbytes:
                    raise ValueError(
                        f"Uncompressed frame mismatch: raw_nbytes={raw_nbytes} "
                        f"!= stored nbytes={stored_nbytes}."
                    )
                return buf, data_base + offset, raw_nbytes
            compressed_view = memoryview(buf)[
                data_base + offset : data_base + offset + stored_nbytes
            ]
            decompressed = self._decompress(compressed_view, codec_name, raw_nbytes)
            if len(decompressed) != raw_nbytes:
                raise ValueError(
                    f"Decompressed size {len(decompressed)} does not match "
                    f"declared raw_nbytes {raw_nbytes}."
                )
            return decompressed, 0, raw_nbytes

        def _reconstruct(obj: Any) -> Any:
            if isinstance(obj, dict):
                kind = obj.get(_MARKER_KEY)
                if kind == "tensor":
                    dtype = wire_name_to_dtype(obj["dtype"])
                    shape = obj["shape"]
                    target_buf, target_offset, raw_nbytes = _extract_raw_buf(obj)
                    return tensor_from_buffer(
                        target_buf,
                        dtype=dtype,
                        shape=shape,
                        offset=target_offset,
                        nbytes=raw_nbytes,
                    )
                if kind == "ndarray":
                    dtype = np.dtype(obj["dtype"])
                    if dtype.hasobject or dtype.itemsize <= 0:
                        raise ValueError(
                            f"Refusing unsupported ndarray dtype {obj['dtype']!r}."
                        )
                    shape = obj["shape"]
                    target_buf, target_offset, raw_nbytes = _extract_raw_buf(obj)
                    valid_shape = _validate_shape_and_nbytes(
                        shape, dtype.itemsize, raw_nbytes
                    )
                    if raw_nbytes == 0:
                        return np.empty(valid_shape, dtype=dtype)
                    count = raw_nbytes // dtype.itemsize
                    return np.frombuffer(
                        target_buf,
                        dtype=dtype,
                        count=count,
                        offset=target_offset,
                    ).reshape(valid_shape)
                if kind == "tuple":
                    return tuple(_reconstruct(v) for v in obj["v"])
                if kind is not None:
                    raise ValueError(f"Unknown binary frame marker type {kind!r}.")
                return {k: _reconstruct(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_reconstruct(v) for v in obj]
            return obj

        return _reconstruct(header_obj)

    def _compress(self, view: memoryview) -> bytes:
        if self.compression == "lz4":
            return lz4.block.compress(view, store_size=False)
        if self.compression == "zstd":
            return zstandard.ZstdCompressor(level=1).compress(view)
        raise ValueError(f"Unsupported compression codec {self.compression!r}.")

    @staticmethod
    def _decompress(
        view: memoryview,
        codec_name: str,
        raw_nbytes: int,
    ) -> bytearray:
        if codec_name == "lz4":
            return bytearray(lz4.block.decompress(view, uncompressed_size=raw_nbytes))
        if codec_name == "zstd":
            return bytearray(
                zstandard.ZstdDecompressor().decompress(
                    view, max_output_size=raw_nbytes
                )
            )
        raise ValueError(f"Unknown wire compression codec {codec_name!r}.")
