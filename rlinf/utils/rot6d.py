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
"""Column-based 6D rotations and SE(3) helpers.

NumPy quaternion helpers use xyzw and the tensor encoder uses wxyz.
Rot6d is the first two columns of R flattened
(decoding is Gram-Schmidt on r1, r2); SE(3) body-frame delta is
``T_delta = inv(T_state) @ T_abs``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation as R

if TYPE_CHECKING:
    import torch

__all__ = [
    "canonicalize_rot6d",
    "tensor_rot6d_to_matrix",
    "quaternion_wxyz_to_rot6d",
    "quat_xyzw_to_rot6d",
    "rot6d_to_matrix",
    "matrix_to_rot6d",
    "rot6d_to_quat_xyzw",
    "rot6d_to_quat_xyzw_safe",
    "pose_to_SE3",
    "SE3_to_pose",
    "se3_body_delta",
    "se3_body_compose",
]


def matrix_to_rot6d(R_mat: np.ndarray) -> np.ndarray:
    """Encode a rotation matrix as a 6D vector (first two columns, flattened).

    Supports batched input: trailing ``(3, 3)`` axes → trailing ``(6,)`` axis.
    """
    R_mat = np.asarray(R_mat)
    if R_mat.shape[-2:] != (3, 3):
        raise ValueError(f"expected (..., 3, 3); got {R_mat.shape}")
    col0 = R_mat[..., :, 0]  # (..., 3)
    col1 = R_mat[..., :, 1]  # (..., 3)
    return np.concatenate([col0, col1], axis=-1).astype(np.float32)


def _gram_schmidt_columns(
    r6: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Run Gram-Schmidt on flat ``(N, 6)`` float64 rows into 9 contiguous ``(N,)`` columns."""
    flat = np.ascontiguousarray(r6.reshape(-1, 6), dtype=np.float64)
    r1 = np.ascontiguousarray(flat[:, :3].T)
    r2 = np.ascontiguousarray(flat[:, 3:].T)

    n1 = np.sqrt(r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2])
    if np.any(n1 < 1e-8):
        raise ValueError(
            f"rot6d_to_matrix: |r1| underflow (min={float(n1.min()):.2e}); "
            "r1 ≈ 0, cannot form orthonormal frame."
        )
    inv_n1 = 1.0 / n1
    b10 = r1[0] * inv_n1
    b11 = r1[1] * inv_n1
    b12 = r1[2] * inv_n1

    dot = b10 * r2[0] + b11 * r2[1] + b12 * r2[2]
    p0 = r2[0] - dot * b10
    p1 = r2[1] - dot * b11
    p2 = r2[2] - dot * b12
    n2 = np.sqrt(p0 * p0 + p1 * p1 + p2 * p2)
    if np.any(n2 < 1e-8):
        raise ValueError(
            f"rot6d_to_matrix: |r2_perp| underflow (min={float(n2.min()):.2e}); "
            "r1 and r2 collinear, cannot form orthonormal frame."
        )
    inv_n2 = 1.0 / n2
    b20 = p0 * inv_n2
    b21 = p1 * inv_n2
    b22 = p2 * inv_n2

    b30 = b11 * b22 - b12 * b21
    b31 = b12 * b20 - b10 * b22
    b32 = b10 * b21 - b11 * b20
    return b10, b11, b12, b20, b21, b22, b30, b31, b32


def rot6d_to_matrix(r6: np.ndarray) -> np.ndarray:
    """Decode a 6D rotation vector to a valid ``SO(3)`` matrix via Gram-Schmidt.

    - ``b1 = r1 / |r1|``
    - ``b2 = (r2 - (b1·r2) b1) / |…|``
    - ``b3 = b1 × b2``
    - ``R = [b1 | b2 | b3]`` (columns)

    Raises if ``|r1|`` or the post-projection ``|r2_perp|`` underflow
    (would produce a degenerate frame).
    """
    r6 = np.asarray(r6, dtype=np.float64)
    if r6.shape[-1] != 6:
        raise ValueError(f"expected trailing dim 6; got {r6.shape}")
    orig_shape = r6.shape
    n = int(np.prod(orig_shape[:-1])) if len(orig_shape) > 1 else 1
    if n == 0:
        return np.empty(orig_shape[:-1] + (3, 3), dtype=np.float32)

    b10, b11, b12, b20, b21, b22, b30, b31, b32 = _gram_schmidt_columns(r6)
    out = np.empty((n, 3, 3), dtype=np.float32)
    out[:, 0, 0] = b10
    out[:, 1, 0] = b11
    out[:, 2, 0] = b12
    out[:, 0, 1] = b20
    out[:, 1, 1] = b21
    out[:, 2, 1] = b22
    out[:, 0, 2] = b30
    out[:, 1, 2] = b31
    out[:, 2, 2] = b32
    return out.reshape(*orig_shape[:-1], 3, 3)


def quat_xyzw_to_rot6d(quat: np.ndarray) -> np.ndarray:
    """Convert xyzw quaternion(s) to 6D rotation via scipy rotation matrix."""
    quat = np.asarray(quat)
    if quat.shape[-1] != 4:
        raise ValueError(f"expected trailing dim 4; got {quat.shape}")
    flat = quat.reshape(-1, 4)
    mats = R.from_quat(flat).as_matrix()  # (N, 3, 3)
    r6 = matrix_to_rot6d(mats)  # (N, 6)
    return r6.reshape(*quat.shape[:-1], 6)


def rot6d_to_quat_xyzw(r6: np.ndarray) -> np.ndarray:
    """Convert 6D rotation(s) back to xyzw quaternion via Gram-Schmidt + Shepperd's method."""
    r6 = np.asarray(r6, dtype=np.float64)
    if r6.shape[-1] != 6:
        raise ValueError(f"expected trailing dim 6; got {r6.shape}")
    orig_shape = r6.shape
    n = int(np.prod(orig_shape[:-1])) if len(orig_shape) > 1 else 1
    if n == 0:
        return np.empty(orig_shape[:-1] + (4,), dtype=np.float32)

    if n == 1:
        r6_flat = r6.reshape(6)
        r1_0, r1_1, r1_2 = float(r6_flat[0]), float(r6_flat[1]), float(r6_flat[2])
        r2_0, r2_1, r2_2 = float(r6_flat[3]), float(r6_flat[4]), float(r6_flat[5])
        n1 = float(np.sqrt(r1_0 * r1_0 + r1_1 * r1_1 + r1_2 * r1_2))
        if n1 < 1e-8:
            raise ValueError(
                f"rot6d_to_matrix: |r1| underflow (min={n1:.2e}); "
                "r1 ≈ 0, cannot form orthonormal frame."
            )
        inv1 = 1.0 / n1
        b10, b11, b12 = r1_0 * inv1, r1_1 * inv1, r1_2 * inv1
        dot = b10 * r2_0 + b11 * r2_1 + b12 * r2_2
        p0, p1, p2 = r2_0 - dot * b10, r2_1 - dot * b11, r2_2 - dot * b12
        n2 = float(np.sqrt(p0 * p0 + p1 * p1 + p2 * p2))
        if n2 < 1e-8:
            raise ValueError(
                f"rot6d_to_matrix: |r2_perp| underflow (min={n2:.2e}); "
                "r1 and r2 collinear, cannot form orthonormal frame."
            )
        inv2 = 1.0 / n2
        b20, b21, b22 = p0 * inv2, p1 * inv2, p2 * inv2
        b30 = b11 * b22 - b12 * b21
        b31 = b12 * b20 - b10 * b22
        b32 = b10 * b21 - b11 * b20
        t0 = 1.0 + b10 + b21 + b32
        t1 = 1.0 + b10 - b21 - b32
        t2 = 1.0 - b10 + b21 - b32
        t3 = 1.0 - b10 - b21 + b32
        if t0 >= t1 and t0 >= t2 and t0 >= t3:
            qx, qy, qz, qw = b22 - b31, b30 - b12, b11 - b20, t0
        elif t1 >= t2 and t1 >= t3:
            qx, qy, qz, qw = t1, b20 + b11, b30 + b12, b22 - b31
        elif t2 >= t3:
            qx, qy, qz, qw = b20 + b11, t2, b31 + b22, b30 - b12
        else:
            qx, qy, qz, qw = b30 + b12, b31 + b22, t3, b11 - b20
        inv_q = 1.0 / float(np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw))
        out1 = np.array(
            [qx * inv_q, qy * inv_q, qz * inv_q, qw * inv_q], dtype=np.float32
        )
        return out1.reshape(*orig_shape[:-1], 4)

    b10, b11, b12, b20, b21, b22, b30, b31, b32 = _gram_schmidt_columns(r6)
    # R = [b1 | b2 | b3], so R[:, 0, 0]=b10, R[:, 0, 1]=b20, R[:, 0, 2]=b30, etc.
    t0 = 1.0 + b10 + b21 + b32
    t1 = 1.0 + b10 - b21 - b32
    t2 = 1.0 - b10 + b21 - b32
    t3 = 1.0 - b10 - b21 + b32

    cands = np.empty((4, 4, n), dtype=np.float64)
    cands[0, 0] = b22 - b31
    cands[0, 1] = b30 - b12
    cands[0, 2] = b11 - b20
    cands[0, 3] = t0
    cands[1, 0] = t1
    cands[1, 1] = b20 + b11
    cands[1, 2] = b30 + b12
    cands[1, 3] = b22 - b31
    cands[2, 0] = b20 + b11
    cands[2, 1] = t2
    cands[2, 2] = b31 + b22
    cands[2, 3] = b30 - b12
    cands[3, 0] = b30 + b12
    cands[3, 1] = b31 + b22
    cands[3, 2] = t3
    cands[3, 3] = b11 - b20

    diags = np.stack((t0, t1, t2, t3), axis=0)
    best = np.argmax(diags, axis=0)
    cols = np.arange(n)
    qx = cands[best, 0, cols]
    qy = cands[best, 1, cols]
    qz = cands[best, 2, cols]
    qw = cands[best, 3, cols]
    inv_norm = 1.0 / np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)

    out = np.empty((n, 4), dtype=np.float32)
    out[:, 0] = qx * inv_norm
    out[:, 1] = qy * inv_norm
    out[:, 2] = qz * inv_norm
    out[:, 3] = qw * inv_norm
    return out.reshape(*orig_shape[:-1], 4)


def rot6d_to_quat_xyzw_safe(
    r6: np.ndarray, fallback_quat_xyzw: np.ndarray
) -> np.ndarray:
    """Best-effort rot6d → xyzw quat for live-robot dispatch.

    The strict :func:`rot6d_to_quat_xyzw` raises on NaN, ``|r1| → 0``, or
    r1/r2 collinearity — correct during training / offline preprocessing
    where such failures must surface loudly. During eval, a single bad
    model output (divergent training step leaving NaN, or action-space
    clipping pushing rot6d into a degenerate basis) should NOT abort the
    rollout; this helper substitutes ``fallback_quat_xyzw`` for any such
    single-sample failure.

    Args:
        r6: Shape-(6,) rotation encoding.
        fallback_quat_xyzw: Shape-(4,) xyzw quat to return on failure
            (typically the previous commanded quat or the live TCP quat).

    Returns:
        Shape-(4,) xyzw quat, float32.
    """
    r6 = np.asarray(r6, dtype=np.float64).reshape(-1)
    fallback = np.asarray(fallback_quat_xyzw, dtype=np.float32).reshape(-1)
    if fallback.shape != (4,):
        raise ValueError(f"fallback must be (4,); got {fallback.shape}")
    if r6.shape != (6,) or not np.all(np.isfinite(r6)):
        return fallback.copy()
    try:
        return rot6d_to_quat_xyzw(r6)
    except ValueError:
        return fallback.copy()


def pose_to_SE3(xyz: np.ndarray, r6: np.ndarray) -> np.ndarray:
    """Pack (xyz, rot6d) into a 4x4 homogeneous transform.

    Supports batched input: ``xyz (..., 3)`` and ``r6 (..., 6)`` →
    ``T (..., 4, 4)``.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.shape[-1] != 3:
        raise ValueError(f"xyz expected trailing 3; got {xyz.shape}")

    R_mat = rot6d_to_matrix(r6).astype(np.float64)
    batch_shape = R_mat.shape[:-2]
    if xyz.shape[:-1] != batch_shape:
        raise ValueError(
            f"batch shape mismatch: xyz {xyz.shape[:-1]} vs r6 {batch_shape}"
        )

    T = np.zeros(batch_shape + (4, 4), dtype=np.float64)
    T[..., :3, :3] = R_mat
    T[..., :3, 3] = xyz
    T[..., 3, 3] = 1.0
    return T


def SE3_to_pose(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack a 4x4 homogeneous transform into ``(xyz, rot6d)``."""
    T = np.asarray(T)
    if T.shape[-2:] != (4, 4):
        raise ValueError(f"expected trailing (4, 4); got {T.shape}")
    xyz = T[..., :3, 3].astype(np.float32)
    r6 = matrix_to_rot6d(T[..., :3, :3])
    return xyz, r6


def se3_body_delta(T_state: np.ndarray, T_abs: np.ndarray) -> np.ndarray:
    """Body-frame delta: ``T_delta = inv(T_state) @ T_abs``.

    Broadcast-friendly: if ``T_state`` is ``(..., 4, 4)`` and ``T_abs``
    is ``(..., H, 4, 4)`` (chunk), numpy matmul takes care of the extra
    time axis.
    """
    T_state = np.asarray(T_state, dtype=np.float64)
    T_abs = np.asarray(T_abs, dtype=np.float64)
    if T_state.shape[-2:] != (4, 4) or T_abs.shape[-2:] != (4, 4):
        return np.linalg.inv(T_state) @ T_abs

    R_s = T_state[..., :3, :3]
    p_s = T_state[..., :3, 3:4]
    R_a = T_abs[..., :3, :3]
    p_a = T_abs[..., :3, 3:4]

    batch_shape = np.broadcast_shapes(T_state.shape[:-2], T_abs.shape[:-2])
    out = np.zeros(batch_shape + (4, 4), dtype=np.float64)
    R_s_T = np.swapaxes(R_s, -1, -2)
    out[..., :3, :3] = R_s_T @ R_a
    out[..., :3, 3:4] = R_s_T @ (p_a - p_s)
    out[..., 3, 3] = 1.0
    return out


def se3_body_compose(T_state: np.ndarray, T_delta: np.ndarray) -> np.ndarray:
    """Body-frame compose: ``T_abs = T_state @ T_delta``."""
    T_state = np.asarray(T_state, dtype=np.float64)
    T_delta = np.asarray(T_delta, dtype=np.float64)
    return T_state @ T_delta


def canonicalize_rot6d(value: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Return the first two orthonormal columns after Gram–Schmidt.

    Positive rescaling and adding the first column to the second leave the
    result unchanged. Degenerate inputs use a deterministic orthogonal axis;
    gradients follow Gram–Schmidt everywhere outside that fallback region.
    """
    import torch
    import torch.nn.functional as F

    if value.shape[-1] != 6:
        raise ValueError(f"Expected rot6d trailing dimension 6, got {value.shape}.")
    first, second = value[..., :3], value[..., 3:]
    norm = first.norm(dim=-1, keepdim=True)
    identity_first = torch.zeros_like(first)
    identity_first[..., 0] = 1
    first = torch.where(norm > eps, first / norm.clamp_min(eps), identity_first)
    second = second - (first * second).sum(-1, keepdim=True) * first
    norm = second.norm(dim=-1, keepdim=True)
    axis = F.one_hot(first.abs().argmin(-1), num_classes=3).to(value.dtype)
    fallback = axis - (first * axis).sum(-1, keepdim=True) * first
    fallback = F.normalize(fallback, dim=-1, eps=eps)
    second = torch.where(norm > eps, second / norm.clamp_min(eps), fallback)
    return torch.cat((first, second), dim=-1)


def tensor_rot6d_to_matrix(value: torch.Tensor) -> torch.Tensor:
    """Decode column-based rot6d to a right-handed rotation matrix."""
    import torch

    canonical = canonicalize_rot6d(value)
    first, second = canonical[..., :3], canonical[..., 3:]
    return torch.stack((first, second, torch.linalg.cross(first, second)), dim=-1)


def quaternion_wxyz_to_rot6d(value: torch.Tensor) -> torch.Tensor:
    """Encode nonzero wxyz quaternions as two rotation-matrix columns."""
    import torch
    import torch.nn.functional as F

    if value.shape[-1] != 4:
        raise ValueError(
            f"Expected quaternion trailing dimension 4, got {value.shape}."
        )
    w, x, y, z = F.normalize(value, dim=-1).unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y + w * z),
            2 * (x * z - w * y),
            2 * (x * y - w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z + w * x),
        ),
        dim=-1,
    )
