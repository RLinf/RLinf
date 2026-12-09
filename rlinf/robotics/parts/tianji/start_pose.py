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

"""Verify both measured TCPs against a demonstration's world-frame start pose."""

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial.transform import Rotation


class CollectionStartPose:
    """Check the left and right xyz/RPY (m/rad) before policy rollout."""

    POSITION_TOLERANCE_M = 0.010
    ROTATION_TOLERANCE_DEG = 3.0

    def __init__(self, reference: ArrayLike) -> None:
        self._reference = self._as_poses(reference, "collection reference").copy()
        self._rotation = Rotation.from_euler("xyz", self._reference[:, 3:])

    @staticmethod
    def _as_poses(value: ArrayLike, label: str) -> np.ndarray:
        poses = np.asarray(value, dtype=float)
        if poses.shape not in ((2, 6), (12,)):
            raise ValueError(
                f"Tianji {label} expected two xyz/RPY poses, got shape {poses.shape}"
            )
        poses = poses.reshape(2, 6)
        for side, pose in zip(("left", "right"), poses, strict=True):
            if not np.isfinite(pose).all():
                raise ValueError(f"Tianji {label} has nonfinite {side} TCP: {pose}")
        return poses

    def with_right_tcp(self, right: ArrayLike) -> "CollectionStartPose":
        """Keep the recorded left reference and verify a new right TCP target."""
        return CollectionStartPose([self._reference[0], right])

    def check(self, measured: ArrayLike) -> None:
        """Reject a translation or rotation mismatch on either arm."""
        actual = self._as_poses(measured, "measured start pose")
        position_error = np.linalg.norm(actual[:, :3] - self._reference[:, :3], axis=1)
        rotation = Rotation.from_euler("xyz", actual[:, 3:])
        angle_error = np.rad2deg((self._rotation.inv() * rotation).magnitude())
        failed = (position_error > self.POSITION_TOLERANCE_M) | (
            angle_error > self.ROTATION_TOLERANCE_DEG
        )
        if failed.any():
            details = [
                f"{side} {pos * 1000:.1f} mm / {angle:.2f} deg, "
                f"measured xyz/RPY={actual[i].round(6).tolist()}"
                for i, (side, pos, angle) in enumerate(
                    zip(("left", "right"), position_error, angle_error, strict=True)
                )
                if failed[i]
            ]
            raise RuntimeError(
                "Tianji TCP outside collection start tolerance "
                f"({1000 * self.POSITION_TOLERANCE_M:g} mm / {self.ROTATION_TOLERANCE_DEG:g} deg): "
                + "; ".join(details)
            )
