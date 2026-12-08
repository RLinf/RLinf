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
# Adapted from the team's robot-bridge-main sdk_batch.py. See ARM_SOURCE.md.

"""Strict ctypes binding to batch exports in the already loaded libKine.so."""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np
from numpy.typing import ArrayLike


def _array_pointer(array: np.ndarray, scalar_type: type) -> Any:
    """Borrow an array address for a synchronous call; caller keeps it alive.

    NumPy data_as() casts a c_void_p whose ownership dictionary refers back
    to itself, leaving cyclic garbage on every call. Casting the integer
    address avoids that cycle. Never retain this pointer past its array owner.
    """
    return ctypes.cast(array.ctypes.data, ctypes.POINTER(scalar_type))


class SdkKinematicsBatch:
    def __init__(
        self, library: ctypes.CDLL, parameter_type: type[ctypes.Structure]
    ) -> None:
        # Do not load a second shared library or silently fall back to old SDKs.
        required = (
            "FX_Robot_Kine_Batch_ApiVersion",
            "FX_Robot_Kine_Batch_Layout",
            "FX_Robot_Kine_IK_NSP_List",
            "FX_Robot_Kine_FK_World_List",
            "FX_Robot_Kine_FK_World_Joints_List",
        )
        missing = [name for name in required if not hasattr(library, name)]
        if missing:
            raise RuntimeError(
                "libKine.so lacks required batch exports; rebuild/install the SDK: "
                + ", ".join(missing)
            )
        self.library = library
        self.parameter_type = parameter_type
        version = self.library.FX_Robot_Kine_Batch_ApiVersion
        version.argtypes = []
        version.restype = ctypes.c_uint32
        if version() != 2:
            raise RuntimeError("unsupported Marvin NSP batch API version")
        layout = self.library.FX_Robot_Kine_Batch_Layout
        layout.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t]
        layout.restype = ctypes.c_size_t
        fields = parameter_type._fields_
        offsets = (ctypes.c_size_t * len(fields))()
        size = layout(offsets, len(fields))
        expected_offsets = [getattr(parameter_type, name).offset for name, _ in fields]
        if size != ctypes.sizeof(parameter_type) or list(offsets) != expected_offsets:
            raise RuntimeError(
                "C++/Python FX_InvKineSolvePara ABI mismatch; rebuild with matching SDK headers"
            )
        self._solve = self.library.FX_Robot_Kine_IK_NSP_List
        self._solve.argtypes = [
            ctypes.c_int32,
            ctypes.POINTER(parameter_type),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            ctypes.POINTER(parameter_type),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        self._solve.restype = ctypes.c_int
        self._fk = self.library.FX_Robot_Kine_FK_World_List
        double_p = ctypes.POINTER(ctypes.c_double)
        self._fk.argtypes = [
            ctypes.c_int32,
            double_p,
            ctypes.c_size_t,
            double_p,
            double_p,
            ctypes.POINTER(ctypes.c_uint8),
        ]
        self._fk.restype = ctypes.c_int
        self._fk_joints = self.library.FX_Robot_Kine_FK_World_Joints_List
        self._fk_joints.argtypes = [
            ctypes.c_int32,
            double_p,
            ctypes.c_size_t,
            double_p,
            double_p,
            double_p,
            ctypes.POINTER(ctypes.c_uint8),
        ]
        self._fk_joints.restype = ctypes.c_int

    @property
    def fk_enabled(self) -> bool:
        return self._fk is not None

    def fk_world_list(
        self, sdk_arm: Any, joints_rad: ArrayLike, world_from_base: np.ndarray
    ) -> np.ndarray:
        """Batch SDK FK, unit/frame conversion and full rigid checks in C++."""
        return self._fk_world(sdk_arm, joints_rad, world_from_base, with_joints=False)

    def fk_world_with_joints_list(
        self, sdk_arm: Any, joints_rad: ArrayLike, world_from_base: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return TCP Nx4x4 and Joint1..7 axis points Nx7x3 (world metres)."""
        return self._fk_world(sdk_arm, joints_rad, world_from_base, with_joints=True)

    def _fk_world(
        self,
        sdk_arm: Any,
        joints_rad: ArrayLike,
        world_from_base: np.ndarray,
        *,
        with_joints: bool,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        if self._fk is None:
            raise RuntimeError(
                "required SDK batch FK export is unavailable; rebuild/install libKine.so"
            )
        joints = np.ascontiguousarray(joints_rad, dtype=np.float64)
        base = np.ascontiguousarray(world_from_base, dtype=np.float64)
        if joints.ndim != 2 or joints.shape[1] != 7 or not np.all(np.isfinite(joints)):
            raise ValueError("joints_rad must be a finite Nx7 array")
        if base.shape != (4, 4):
            raise ValueError("world_from_base must be 4x4")
        outputs = np.empty((len(joints), 4, 4))
        statuses = np.empty(len(joints), dtype=np.uint8)
        # All array owners stay local until the synchronous native call returns.
        arguments = [
            int(sdk_arm.robot_tag),
            _array_pointer(joints, ctypes.c_double),
            len(joints),
            _array_pointer(base, ctypes.c_double),
            _array_pointer(outputs, ctypes.c_double),
        ]
        if with_joints:
            points = np.empty((len(joints), 7, 3))
            arguments.append(_array_pointer(points, ctypes.c_double))
        arguments.append(_array_pointer(statuses, ctypes.c_uint8))
        status = (self._fk_joints if with_joints else self._fk)(*arguments)
        if status != 0:
            raise ValueError(f"invalid native FK arguments (status {status})")
        if np.any(statuses == 0):
            raise RuntimeError("Marvin FK failed")
        if np.any(statuses != 1):
            raise ValueError(
                "Marvin FK result must be a finite right-handed rigid transform"
            )
        return (outputs, points) if with_joints else outputs

    def solve(
        self, sdk_arm: Any, parameters: Any, angles_deg: ArrayLike
    ) -> tuple[bool, Any, Any]:
        """Return initialized_ok, full output structures, and raw call-success flags.

        The caller must hold the shared SDK lock. All batch and ordinary operations
        share sdk_arm.kine and the same initialized per-serial SDK state.
        """
        angles = np.ascontiguousarray(angles_deg, dtype=np.float64)
        if angles.ndim != 1 or not np.all(np.isfinite(angles)):
            raise ValueError("angles_deg must be a finite 1-D list")
        outputs = (self.parameter_type * len(angles))()
        successes = (ctypes.c_uint8 * len(angles))()
        status = self._solve(
            int(sdk_arm.robot_tag),
            ctypes.byref(parameters),
            _array_pointer(angles, ctypes.c_double),
            len(angles),
            outputs,
            successes,
        )
        if status == -1:
            raise ValueError("invalid native NSP batch arguments")
        if status not in (0, 1):
            raise RuntimeError(f"unexpected native NSP batch status: {status}")
        return status == 0, outputs, successes
