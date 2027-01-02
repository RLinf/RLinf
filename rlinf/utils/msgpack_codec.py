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

"""MessagePack codec for external SGLang action and PhyAI Gateway HTTP APIs.

External embodied servers (SGLang's action protocol and PhyAI Gateway) exchange
``application/msgpack`` payloads where NumPy arrays travel as ``__ndarray__``
mappings (raw bytes, dtype string, shape) and NumPy scalars travel as
``__npgeneric__`` mappings. Internal RLinf worker traffic uses
:class:`~rlinf.scheduler.BinaryFrameCodec` instead.
"""

from __future__ import annotations

from typing import Any

# Structured, object, and complex dtypes have no portable byte representation.
_UNSUPPORTED_DTYPE_KINDS = frozenset(("V", "O", "c"))


def pack_numpy_payload(obj: Any) -> Any:
    """Encode a NumPy array or scalar into its wire-format mapping.

    Args:
        obj: Value passed to ``msgpack.packb``'s ``default`` hook.

    Returns:
        A bytes-keyed mapping for NumPy values, or ``obj`` unchanged.

    Raises:
        ValueError: If the dtype has no portable byte representation.
    """
    import numpy as np

    obj_type = type(obj)
    if obj_type is np.ndarray or isinstance(obj, np.ndarray):
        if obj.dtype.kind in _UNSUPPORTED_DTYPE_KINDS:
            raise ValueError(f"Unsupported dtype: {obj.dtype}")
        if obj.nbytes == 0:
            data: Any = b""
        elif obj.ndim > 0 and obj.flags.c_contiguous:
            try:
                data = memoryview(obj).cast("B")
            except (TypeError, ValueError):
                data = obj.tobytes()
        else:
            data = obj.tobytes()
        return {
            b"__ndarray__": True,
            b"data": data,
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        if obj.dtype.kind in _UNSUPPORTED_DTYPE_KINDS:
            raise ValueError(f"Unsupported dtype: {obj.dtype}")
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    return obj


def unpack_numpy_payload(obj: Any) -> Any:
    """Decode a wire-format mapping back into a NumPy array or scalar.

    Accepts both bytes and string keys so payloads produced by either side of
    the wire decode identically.

    Args:
        obj: Mapping supplied by ``msgpack.unpackb``'s ``object_hook``.

    Returns:
        The reconstructed NumPy value, or ``obj`` when it carries no marker.
    """
    if not isinstance(obj, dict):
        return obj
    if obj.get("__ndarray__") or obj.get(b"__ndarray__"):
        import numpy as np

        data = obj.get("data", obj.get(b"data"))
        dtype = obj.get("dtype", obj.get(b"dtype"))
        if not data:
            return np.empty(obj.get("shape", obj.get(b"shape")), dtype=np.dtype(dtype))
        return (
            np.frombuffer(data, dtype=np.dtype(dtype))
            .reshape(obj.get("shape", obj.get(b"shape")))
            .copy()
        )
    if obj.get("__npgeneric__") or obj.get(b"__npgeneric__"):
        import numpy as np

        data = obj.get("data", obj.get(b"data"))
        dtype = obj.get("dtype", obj.get(b"dtype"))
        return np.dtype(dtype).type(data)
    return obj


def pack_msgpack(payload: Any) -> bytes:
    """Serialize ``payload`` to MessagePack with NumPy support."""
    import msgpack

    return msgpack.packb(payload, default=pack_numpy_payload, use_bin_type=True)


def unpack_msgpack(payload: bytes) -> Any:
    """Deserialize MessagePack bytes with NumPy support."""
    import msgpack

    return msgpack.unpackb(
        payload,
        object_hook=unpack_numpy_payload,
        raw=False,
        strict_map_key=False,
    )
