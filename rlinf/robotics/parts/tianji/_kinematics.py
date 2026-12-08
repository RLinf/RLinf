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
# Adapted from the team's robot-bridge-main kinematics.py. See ARM_SOURCE.md.

"""Marvin FK/IK boundary with explicit world and tool configuration.

The vendor library speaks millimetres/degrees in each arm's local base frame.
Every public method here speaks metres/radians in one configured world frame.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from types import ModuleType
from typing import Any, ParamSpec, TypeVar

import numpy as np
from numpy.typing import ArrayLike

from ._sdk import vendor_module
from ._types import IkResult, validate_transform

P = ParamSpec("P")
T = TypeVar("T")

MARVIN_ROBOT_TYPE = 1017
JOINT_4_MAXIMUM_SAFE_RAD = np.deg2rad(-5.0)
_SDK_LOCK = threading.RLock()


def _serialized_sdk(method: Callable[P, T]) -> Callable[P, T]:
    """Protect the SDK's global per-serial NSP basis, including batch init+solve."""

    @wraps(method)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
        with _SDK_LOCK:
            return method(*args, **kwargs)

    return wrapped


def _seven_joints(values: ArrayLike, name: str) -> np.ndarray:
    joints = np.asarray(values, dtype=float).reshape(-1)
    if joints.shape != (7,) or not np.all(np.isfinite(joints)):
        raise ValueError(f"{name} must be a finite 7-joint vector")
    return joints


@dataclass(frozen=True)
class MarvinKinematicsConfig:
    """All deployment-specific values needed by the kinematics SDK."""

    sdk_root: str | Path
    configuration_path: str | Path
    world_from_arm_base: tuple[np.ndarray, np.ndarray]
    tools_mm_deg: tuple[tuple[float, ...], tuple[float, ...]]
    expected_robot_type: int = MARVIN_ROBOT_TYPE
    use_kinematics_batch: bool = (
        True  # explicit offline comparison switch; ABI checks always run
    )

    def __post_init__(self) -> None:
        bases = tuple(self.world_from_arm_base)
        if len(bases) != 2:
            raise ValueError("world_from_arm_base must contain two transforms")
        bases = tuple(
            validate_transform(base, f"world_from_arm_base[{index}]")
            for index, base in enumerate(bases)
        )
        tools = tuple(self.tools_mm_deg)
        if len(tools) != 2:
            raise ValueError("tools_mm_deg must contain two tool vectors")
        normalized_tools = []
        for index, tool in enumerate(tools):
            vector = np.asarray(tool, dtype=float).reshape(-1)
            if vector.shape != (6,) or not np.all(np.isfinite(vector)):
                raise ValueError(
                    f"tools_mm_deg[{index}] must contain six finite XYZABC values"
                )
            normalized_tools.append(tuple(float(value) for value in vector))
        object.__setattr__(self, "sdk_root", Path(self.sdk_root).expanduser())
        object.__setattr__(
            self, "configuration_path", Path(self.configuration_path).expanduser()
        )
        object.__setattr__(self, "world_from_arm_base", bases)
        object.__setattr__(self, "tools_mm_deg", tuple(normalized_tools))
        if not isinstance(self.use_kinematics_batch, bool):
            raise TypeError("use_kinematics_batch must be a boolean")


def _load_vendor_module(config: MarvinKinematicsConfig) -> ModuleType:
    sdk_root = config.sdk_root.resolve()
    python_file = sdk_root / "SDK_PYTHON" / "fx_kine.py"
    library_file = sdk_root / "SDK_PYTHON" / "libKine.so"
    configuration_file = config.configuration_path.resolve()
    for description, path in (
        ("Marvin kinematics Python module", python_file),
        ("Marvin kinematics shared library", library_file),
        ("Marvin kinematics configuration", configuration_file),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{description} not found: {path}")
    return vendor_module(sdk_root, "fx_kine")


class MarvinKinematics:
    """Run both arms' vendor FK/IK behind one explicit SI-unit contract."""

    @_serialized_sdk
    def __init__(
        self, config: MarvinKinematicsConfig, sdk_module: ModuleType | None = None
    ) -> None:
        if not isinstance(config, MarvinKinematicsConfig):
            raise TypeError("config must be MarvinKinematicsConfig")
        self.config = config
        self._sdk_module = sdk_module or _load_vendor_module(config)
        from ._batch import SdkKinematicsBatch

        self._sdk_batch = None
        self._arms = []
        for arm_index in range(2):
            arm = self._sdk_module.Marvin_Kine()
            if self._sdk_batch is None:
                # Strict even when batch execution is disabled for comparisons:
                # old/partial SDK exports must fail before model/tool setup.
                self._sdk_batch = SdkKinematicsBatch(
                    arm.kine, self._sdk_module.FX_InvKineSolvePara
                )
            if callable(getattr(arm, "log_switch", None)):
                arm.log_switch(0)
            arm_config = arm.load_config(
                arm_type=arm_index,
                config_path=str(config.configuration_path),
            )
            if arm_config is None:
                raise RuntimeError(
                    f"failed to load Marvin kinematics for arm {arm_index}"
                )
            robot_type = int(arm_config["TYPE"][arm_index])
            if robot_type != config.expected_robot_type:
                raise RuntimeError(
                    f"arm {arm_index} robot type {robot_type} does not match "
                    f"expected {config.expected_robot_type}"
                )
            if not arm.initial_kine(
                robot_type=robot_type,
                dh=arm_config["DH"][arm_index],
                pnva=arm_config["PNVA"][arm_index],
                j67=arm_config["BD"][arm_index],
            ):
                raise RuntimeError(
                    f"failed to initialize Marvin kinematics for arm {arm_index}"
                )
            self._arms.append(arm)
            self.set_tool(arm_index, config.tools_mm_deg[arm_index])

    @staticmethod
    def _arm_index(arm: int) -> int:
        if arm not in (0, 1):
            raise ValueError("arm must be 0 (left) or 1 (right)")
        return arm

    @_serialized_sdk
    def set_tool(self, arm: int, tool_mm_deg: ArrayLike) -> None:
        arm = self._arm_index(arm)
        tool = np.asarray(tool_mm_deg, dtype=float).reshape(-1)
        if tool.shape != (6,) or not np.all(np.isfinite(tool)):
            raise ValueError("tool must contain six finite XYZABC values")
        transform = self._arms[arm].xyzabc_to_mat4x4(tool.tolist())
        if transform is False or transform is None:
            raise RuntimeError(f"Marvin tool conversion failed for arm {arm}")
        if not self._arms[arm].set_tool_kine(transform):
            raise RuntimeError(f"Marvin tool setup failed for arm {arm}")

    @_serialized_sdk
    def fk_world(self, arm: int, q_rad: ArrayLike) -> np.ndarray:
        arm = self._arm_index(arm)
        q_rad = _seven_joints(q_rad, "q_rad")
        arm_from_tcp_mm = self._arms[arm].fk(np.rad2deg(q_rad).tolist())
        if arm_from_tcp_mm is False or arm_from_tcp_mm is None:
            raise RuntimeError(f"Marvin FK failed for arm {arm}")
        arm_from_tcp = validate_transform(arm_from_tcp_mm, "Marvin FK result")
        arm_from_tcp[:3, 3] *= 1e-3
        return self.config.world_from_arm_base[arm] @ arm_from_tcp

    @property
    def fk_batch_enabled(self) -> bool:
        return self.config.use_kinematics_batch

    @_serialized_sdk
    def fk_world_list(self, arm: int, q_rad: ArrayLike) -> np.ndarray:
        """Ordered Nx7 FK with identical units/rigid checks, no result caching."""
        arm = self._arm_index(arm)
        joints = np.asarray(q_rad, dtype=float)
        if joints.ndim != 2 or joints.shape[1] != 7 or not np.all(np.isfinite(joints)):
            raise ValueError("q_rad must be a finite Nx7 joint array")
        if self.fk_batch_enabled:
            return self._sdk_batch.fk_world_list(
                self._arms[arm], joints, self.config.world_from_arm_base[arm]
            )
        return np.asarray([self.fk_world(arm, row) for row in joints]).reshape(-1, 4, 4)

    @property
    def joint_fk_batch_enabled(self) -> bool:
        return self.config.use_kinematics_batch

    @_serialized_sdk
    def fk_world_with_joints_list(
        self, arm: int, q_rad: ArrayLike
    ) -> tuple[np.ndarray, np.ndarray]:
        """One native FK/row: TCP Nx4x4 and Joint1..7 Nx7x3 in world metres.

        Points lie on the physical joint axes, not link mesh centres. Joint4
        (index 3) is the elbow used by NSP. Tool offsets affect only the TCP.
        """
        arm = self._arm_index(arm)
        joints = np.asarray(q_rad, dtype=float)
        if joints.ndim != 2 or joints.shape[1] != 7 or not np.all(np.isfinite(joints)):
            raise ValueError("q_rad must be a finite Nx7 joint array")
        return self._sdk_batch.fk_world_with_joints_list(
            self._arms[arm], joints, self.config.world_from_arm_base[arm]
        )

    def joint_positions_world(self, arm: int, q_rad: ArrayLike) -> np.ndarray:
        """Return seven ordered axis points (7x3, world metres)."""
        _, points = self.fk_world_with_joints_list(
            arm, _seven_joints(q_rad, "q_rad")[None, :]
        )
        return points[0]

    def elbow_world(self, arm: int, q_rad: ArrayLike) -> np.ndarray:
        return self.joint_positions_world(arm, q_rad)[3]

    @_serialized_sdk
    def nsp_basis(self, arm: int, q_rad: ArrayLike) -> np.ndarray:
        arm = self._arm_index(arm)
        result = self._arms[arm].fk_nsp(
            np.rad2deg(_seven_joints(q_rad, "q_rad")).tolist()
        )
        if result is False or result is None:
            raise RuntimeError("Marvin FK NSP failed")
        basis = np.asarray(result[1], dtype=float)
        if basis.shape != (3, 3) or not np.all(np.isfinite(basis)):
            raise ValueError("invalid Marvin NSP basis")
        return basis

    def _nsp_parameters(
        self,
        arm: int,
        world_from_tcp: np.ndarray,
        q_ref_rad: ArrayLike,
        plane_direction: ArrayLike,
    ) -> Any:
        target = validate_transform(world_from_tcp, "world_from_tcp")
        local = np.linalg.inv(self.config.world_from_arm_base[arm]) @ target
        local[:3, 3] *= 1e3
        p = self._sdk_module.FX_InvKineSolvePara()
        p.set_input_ik_target_tcp(local.reshape(-1).tolist())
        p.set_input_ik_ref_joint(
            np.rad2deg(_seven_joints(q_ref_rad, "q_ref_rad")).tolist()
        )
        direction = np.asarray(plane_direction, dtype=float)
        if (
            direction.shape != (3,)
            or not np.all(np.isfinite(direction))
            or not np.any(direction)
        ):
            raise ValueError("invalid nullspace plane")
        p.set_input_ik_zsp_type(1)
        p.set_input_ik_zsp_para([*direction, 0.0, 0.0, 0.0])
        return p

    @_serialized_sdk
    def ik_nsp_world(
        self,
        arm: int,
        world_from_tcp: np.ndarray,
        q_ref_rad: ArrayLike,
        plane_direction: ArrayLike,
        angle_deg: float,
    ) -> IkResult:
        arm = self._arm_index(arm)
        if not np.isfinite(angle_deg):
            raise ValueError("invalid nullspace angle")
        p = self._nsp_parameters(arm, world_from_tcp, q_ref_rad, plane_direction)
        raw = self._arms[arm].ik(p)
        if raw is False or raw is None:
            return IkResult(False, None, "nullspace ordinary IK initialization failed")
        p.set_input_zsp_angle(float(angle_deg))
        raw = self._arms[arm].ik_nsp(p)
        return self._normalize_ik_result(p, raw)

    @property
    def nsp_batch_enabled(self) -> bool:
        return self.config.use_kinematics_batch

    @_serialized_sdk
    def ik_nsp_list_world(
        self,
        arm: int,
        world_from_tcp: np.ndarray,
        q_ref_rad: ArrayLike,
        plane_direction: ArrayLike,
        angles_deg: ArrayLike,
    ) -> list[IkResult]:
        """Solve an ordered NSP angle list at ONE TCP and ONE reference plane.

        Inputs use world metres/radians except angles_deg. Returns one IkResult
        per input angle, in the same order, including failures (q_rad=None).
        Angles are offsets from a common zero plane, not cumulative trajectory
        increments. No scoring, interpolation or collision check is done here.
        The SDK's integrated batch export performs one type=1 initialization.
        use_kinematics_batch=False explicitly selects per-angle offline comparison;
        missing/invalid SDK batch exports still fail at construction, never fall back.
        """
        arm = self._arm_index(arm)
        angles = np.asarray(angles_deg, dtype=float)
        if angles.ndim != 1 or not np.all(np.isfinite(angles)):
            raise ValueError("angles_deg must be a finite 1-D list")
        parameters = self._nsp_parameters(
            arm, world_from_tcp, q_ref_rad, plane_direction
        )
        if len(angles) == 0:
            return []
        if not self.config.use_kinematics_batch:
            return [
                self.ik_nsp_world(
                    arm, world_from_tcp, q_ref_rad, plane_direction, angle
                )
                for angle in angles
            ]
        initialized, outputs, successes = self._sdk_batch.solve(
            self._arms[arm], parameters, angles
        )
        if not initialized:
            return [
                IkResult(False, None, "nullspace ordinary IK initialization failed")
                for _ in angles
            ]
        return [
            self._normalize_ik_result(p, bool(ok))
            for p, ok in zip(outputs, successes, strict=True)
        ]

    @staticmethod
    def _normalize_ik_result(parameters: Any, raw_result: Any) -> IkResult:
        failures = []
        if raw_result is False or raw_result is None:
            failures.append("vendor IK call failed")
        if bool(parameters.m_Output_IsOutRange):
            failures.append("target outside reachable workspace")
        if any(bool(value) for value in parameters.m_Output_IsDeg):
            failures.append("singular joint configuration")
        if bool(parameters.m_Output_IsJntExd):
            failures.append("joint limit exceeded")
        if int(parameters.m_OutPut_Result_Num) <= 0:
            failures.append("no IK solution")
        q_rad = np.deg2rad(
            np.asarray(parameters.m_Output_RetJoint.to_list(), dtype=float)
        )
        if q_rad.shape != (7,) or not np.all(np.isfinite(q_rad)):
            failures.append("invalid IK joint result")
        elif q_rad[3] > JOINT_4_MAXIMUM_SAFE_RAD:
            failures.append("joint 4 exceeds -5 degree safety limit")
        if failures:
            return IkResult(False, None, "; ".join(failures))
        return IkResult(True, q_rad, None)

    @_serialized_sdk
    def ik_world(
        self, arm: int, world_from_tcp: np.ndarray, q_ref_rad: ArrayLike
    ) -> IkResult:
        arm = self._arm_index(arm)
        world_from_tcp = validate_transform(world_from_tcp, "world_from_tcp")
        q_ref_rad = _seven_joints(q_ref_rad, "q_ref_rad")
        if np.all(q_ref_rad == 0.0):
            return IkResult(False, None, "reference joints must not all be zero")
        if abs(q_ref_rad[3]) <= np.deg2rad(0.1):
            return IkResult(
                False, None, "reference joint 4 is at the singular boundary"
            )

        arm_from_tcp_mm = (
            np.linalg.inv(self.config.world_from_arm_base[arm]) @ world_from_tcp
        )
        arm_from_tcp_mm[:3, 3] *= 1e3
        parameters = self._sdk_module.FX_InvKineSolvePara()
        parameters.set_input_ik_target_tcp(arm_from_tcp_mm.reshape(-1).tolist())
        parameters.set_input_ik_ref_joint(np.rad2deg(q_ref_rad).tolist())
        # zsp_type=0 asks the vendor solver for the nearest ordinary IK branch.
        parameters.set_input_ik_zsp_type(0)
        raw_result = self._arms[arm].ik(parameters)
        result = parameters if raw_result is False or raw_result is None else raw_result
        return self._normalize_ik_result(result, raw_result)
