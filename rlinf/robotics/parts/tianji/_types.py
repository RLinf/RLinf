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
# SPDX-License-Identifier: Apache-2.0
# Adapted from the team's robot-bridge-main types.py. See ARM_SOURCE.md.

"""Validated value objects shared by the Marvin controller modules."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial.transform import Rotation

_IDENTITY3 = np.eye(3)
_HOMOGENEOUS_ROW = np.array([0.0, 0.0, 0.0, 1.0])
_GRAM_TOLERANCE = 1e-6 + 1e-5 * _IDENTITY3


def _joint_vector(values: ArrayLike, field_name: str, size: int) -> np.ndarray:
    vector = np.asarray(values, dtype=float).reshape(-1).copy()
    if vector.shape != (size,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{field_name} must be a finite {size}-joint vector")
    return vector


def validate_transform(value: ArrayLike, name: str) -> np.ndarray:
    """Return a defensive copy of a finite right-handed rigid transform."""
    transform = np.asarray(value, dtype=float).copy()
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise ValueError(f"{name} must be a finite 4x4 transform")
    # Same atol/rtol as the original allclose/isclose checks, without their
    # repeated broadcasting and generic NaN/inf handling (already done above).
    if np.any(np.abs(transform[3] - _HOMOGENEOUS_ROW) > 1e-9 + 1e-5 * _HOMOGENEOUS_ROW):
        raise ValueError(f"{name} must have homogeneous final row [0, 0, 0, 1]")

    rotation = transform[:3, :3]
    if np.any(np.abs(rotation.T @ rotation - _IDENTITY3) > _GRAM_TOLERANCE):
        raise ValueError(f"{name} rotation must be orthonormal")
    if abs(np.linalg.det(rotation) - 1.0) > 1.1e-5:
        raise ValueError(f"{name} rotation must be right-handed")
    return transform


def rotation_errors_rad(
    target_rotation: ArrayLike, actual_rotations: ArrayLike
) -> np.ndarray:
    """Geodesic errors for already validated rotations, scalar or batched.

    atan2 of the skew norm and trace is accurate at zero and pi. Avoid acos's
    loss of precision for tiny errors and SciPy's per-matrix SO(3) projection.
    Tolerated near-rigid numerical inputs are projected to the nearest SO(3)
    using two Newton polar iterations (no SVD). Nonconverged inputs still use
    SciPy; callers must perform rigid validation before using this helper.
    """
    relative = np.asarray(target_rotation, dtype=float).T @ np.asarray(
        actual_rotations, dtype=float
    )
    single = relative.ndim == 2
    matrices = relative.reshape(-1, 3, 3)
    gram = np.swapaxes(matrices, -1, -2) @ matrices
    noisy = np.max(np.abs(gram - _IDENTITY3), axis=(1, 2)) > 1e-12
    fallback = np.zeros(len(matrices), dtype=bool)
    if np.any(noisy):
        # For the existing rigid tolerances, Gram errors are O(1e-5); each
        # iteration squares that error. Positive determinant is already checked
        # at the boundary, so the polar factor is the nearest proper rotation.
        matrices = matrices.copy()
        projected = matrices[noisy].copy()
        for _ in range(2):
            projected = (
                0.5
                * projected
                @ (3 * _IDENTITY3 - np.swapaxes(projected, -1, -2) @ projected)
            )
        residual = np.max(
            np.abs(np.swapaxes(projected, -1, -2) @ projected - _IDENTITY3), axis=(1, 2)
        )
        fallback[noisy] = ~np.isfinite(residual) | (residual > 1e-12)
        matrices[noisy] = projected
    skew = np.stack(
        (
            matrices[:, 2, 1] - matrices[:, 1, 2],
            matrices[:, 0, 2] - matrices[:, 2, 0],
            matrices[:, 1, 0] - matrices[:, 0, 1],
        ),
        axis=-1,
    )
    sine = 0.5 * np.linalg.norm(skew, axis=-1)
    cosine = 0.5 * (np.trace(matrices, axis1=1, axis2=2) - 1.0)
    errors = np.arctan2(sine, cosine)
    if np.any(fallback):
        errors[fallback] = Rotation.from_matrix(
            relative.reshape(-1, 3, 3)[fallback]
        ).magnitude()
    return errors[0] if single else errors.reshape(relative.shape[:-2])


def pose6_to_transform(pose: ArrayLike) -> np.ndarray:
    """Convert public ``xyz/rpy`` (metres/radians, extrinsic xyz) to SE(3)."""
    pose = np.asarray(pose, dtype=float).reshape(-1)
    if pose.shape != (6,) or not np.all(np.isfinite(pose)):
        raise ValueError("pose must contain six finite xyz/rpy values")
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("xyz", pose[3:]).as_matrix()
    transform[:3, 3] = pose[:3]
    return transform


def transform_to_pose6(transform: ArrayLike) -> np.ndarray:
    """Convert an SE(3) transform to public ``xyz/rpy`` representation."""
    transform = validate_transform(transform, "transform")
    pose = np.empty(6, dtype=float)
    pose[:3] = transform[:3, 3]
    pose[3:] = Rotation.from_matrix(transform[:3, :3]).as_euler("xyz")
    return pose


@dataclass(frozen=True)
class ArmFeedback:
    """One coherent dual-arm feedback sample in SI units."""

    q_rad: np.ndarray
    dq_rad_s: np.ndarray
    frame_serial: tuple[int, int]
    arm_state: tuple[int, int]
    error_code: tuple[int, int]
    low_speed: tuple[bool, bool]

    def __post_init__(self) -> None:
        object.__setattr__(self, "q_rad", _joint_vector(self.q_rad, "q_rad", 14))
        object.__setattr__(
            self, "dq_rad_s", _joint_vector(self.dq_rad_s, "dq_rad_s", 14)
        )
        for name in ("frame_serial", "arm_state", "error_code", "low_speed"):
            value = tuple(getattr(self, name))
            if len(value) != 2:
                raise ValueError(f"{name} must contain left and right values")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class IkResult:
    """Normalized vendor IK result; failed results never expose a target."""

    success: bool
    q_rad: np.ndarray | None
    failure_reason: str | None

    def __post_init__(self) -> None:
        if self.success:
            q_rad = np.asarray(self.q_rad, dtype=float).reshape(-1).copy()
            if q_rad.shape != (7,) or not np.all(np.isfinite(q_rad)):
                raise ValueError("successful IK requires seven finite joints")
            object.__setattr__(self, "q_rad", q_rad)
            object.__setattr__(self, "failure_reason", None)
            return

        object.__setattr__(self, "q_rad", None)
        reason = str(self.failure_reason or "IK failed").strip()
        object.__setattr__(self, "failure_reason", reason)
