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
# Adapted from the team's robot-bridge-main arm_sdk.py. See ARM_SOURCE.md.

"""Safe SI-unit boundary around the Marvin dual-arm control SDK."""

from __future__ import annotations

import configparser
import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ._sdk import vendor_module
from ._types import ArmFeedback

DEFAULT_JOINT_K = (5.0, 5.0, 5.0, 4.0, 1.0, 1.0, 1.0)
DEFAULT_JOINT_D = (0.4, 0.4, 0.4, 0.4, 0.2, 0.2, 0.2)
logger = logging.getLogger(__name__)
FRAME_MODULUS = 1_000_000  # CCS-680 FxRtCSDef.h


def _decode_low_speed_flag(value: Any) -> bool:
    # The vendor ctypes wrapper returns a single byte for this field.
    if isinstance(value, (bytes, bytearray)) and len(value) == 1:
        value = value[0]
    if not isinstance(value, (int, np.integer, np.bool_)) or value not in (0, 1):
        raise ValueError(f"Expected low_speed_flag to be 0 or 1, got {value!r}")
    return bool(value)


def _joint_vector(values: ArrayLike, name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=float).reshape(-1).copy()
    if vector.shape != (14,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite 14-joint vector")
    return vector


def _seven_parameters(
    values: ArrayLike, name: str, maximum: float
) -> tuple[float, ...]:
    vector = np.asarray(values, dtype=float).reshape(-1)
    if (
        vector.shape != (7,)
        or not np.all(np.isfinite(vector))
        or np.any(vector < 0.0)
        or np.any(vector > maximum)
    ):
        raise ValueError(
            f"{name} must contain seven finite values within [0, {maximum:g}]"
        )
    return tuple(float(value) for value in vector)


def _paired_vectors(
    values: ArrayLike, name: str, size: int
) -> tuple[tuple[float, ...], ...]:
    pairs = tuple(values)
    if len(pairs) != 2:
        raise ValueError(f"{name} must contain left and right vectors")
    normalized = []
    for arm_index, values_for_arm in enumerate(pairs):
        vector = np.asarray(values_for_arm, dtype=float).reshape(-1)
        if vector.shape != (size,) or not np.all(np.isfinite(vector)):
            raise ValueError(f"{name}[{arm_index}] must contain {size} finite values")
        normalized.append(tuple(float(value) for value in vector))
    return tuple(normalized)


@dataclass(frozen=True)
class MarvinArmConfig:
    """Validated motion and operator-confirmation configuration."""

    enable_hardware: bool
    confirmed_estop: bool
    confirmed_joint_mapping: bool
    confirmed_robot_model: str
    robot_ip: str
    sdk_root: str | Path
    left_k: tuple[float, ...] = DEFAULT_JOINT_K
    left_d: tuple[float, ...] = DEFAULT_JOINT_D
    right_k: tuple[float, ...] = DEFAULT_JOINT_K
    right_d: tuple[float, ...] = DEFAULT_JOINT_D
    joint_velocity_ratio: int = 10
    joint_acceleration_ratio: int = 10
    tools_mm_deg: tuple[tuple[float, ...], tuple[float, ...]] = (
        (0.0,) * 6,
        (0.0,) * 6,
    )
    tool_dynamics: tuple[tuple[float, ...], tuple[float, ...]] = (
        (0.0,) * 10,
        (0.0,) * 10,
    )

    arm_control_mode: str = "joint_impedance"

    def __post_init__(self) -> None:
        if self.arm_control_mode not in ("position", "joint_impedance"):
            raise ValueError("arm_control_mode must be position or joint_impedance")
        if not str(self.robot_ip).strip():
            raise ValueError("robot_ip must not be empty")
        object.__setattr__(self, "sdk_root", Path(self.sdk_root).expanduser())
        for name, maximum in (
            ("left_k", 22.0),
            ("left_d", 1.0),
            ("right_k", 22.0),
            ("right_d", 1.0),
        ):
            object.__setattr__(
                self,
                name,
                _seven_parameters(getattr(self, name), name, maximum),
            )
        for name in ("joint_velocity_ratio", "joint_acceleration_ratio"):
            value = getattr(self, name)
            if isinstance(value, bool) or not 0 <= int(value) <= 100:
                raise ValueError(f"{name} must be an integer within [0, 100]")
            object.__setattr__(self, name, int(value))
        object.__setattr__(
            self,
            "tools_mm_deg",
            _paired_vectors(self.tools_mm_deg, "tools_mm_deg", 6),
        )
        object.__setattr__(
            self,
            "tool_dynamics",
            _paired_vectors(self.tool_dynamics, "tool_dynamics", 10),
        )


def validate_vendor_driver_dependency(sdk_root: str | Path) -> Path:
    """Validate files plus vendor safety settings before importing the SDK."""
    root = Path(sdk_root).expanduser().resolve()
    required = (
        ("Marvin control SDK", root / "SDK_PYTHON" / "fx_robot.py"),
        ("Marvin control library", root / "SDK_PYTHON" / "libMarvinSDK.so"),
        ("Marvin robot configuration", root / "robot.ini"),
    )
    for description, path in required:
        if not path.is_file():
            raise FileNotFoundError(f"{description} not found: {path}")

    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str
    with (root / "robot.ini").open(encoding="utf-8") as stream:
        parser.read_file(stream)
    if parser.getint("R.BASIC", "UseEMG") != 1:
        raise PermissionError(
            "robot.ini must enable physical emergency-stop monitoring"
        )
    pid_types = tuple(
        parser.getint(f"R.A{arm_index}.BASIC", "JointPIDCtlType")
        for arm_index in range(2)
    )
    if pid_types != (1, 1):
        raise RuntimeError("robot.ini must select joint PD control for both arms")
    return root


def _load_vendor_sdk(sdk_root: Path) -> tuple[Any, Any]:
    root = validate_vendor_driver_dependency(sdk_root)
    module = vendor_module(root, "fx_robot")
    return module.Marvin_Robot(), module.DCSS()


class MarvinModeError(RuntimeError):
    """Preserve both arm codes until optional diagnostics after torque is disabled."""

    def __init__(self, message: str, error_code: tuple[int, int]) -> None:
        # Workers transmit exceptions via pickle, which reconstructs from args.
        super().__init__(message, error_code)
        self.error_code = error_code

    def __str__(self) -> str:
        return self.args[0]


class MarvinArmSdk:
    """Own one vendor connection and commit dual-arm commands atomically."""

    def __init__(
        self, config: MarvinArmConfig, robot: Any = None, dcss: Any = None
    ) -> None:
        if not isinstance(config, MarvinArmConfig):
            raise TypeError("config must be MarvinArmConfig")
        if (robot is None) != (dcss is None):
            raise ValueError("robot and dcss must be injected together")
        if robot is None:
            robot, dcss = _load_vendor_sdk(config.sdk_root)
        self.config = config
        self._robot = robot
        self._dcss = dcss
        self._connected = False
        self._closed = False

    def connect(self) -> None:
        if self._connected:
            return
        if self._closed:
            raise RuntimeError("a closed Marvin SDK cannot reconnect")
        compatibility = getattr(self._robot, "check_sdk_type_compat", None)
        if callable(compatibility):
            result = compatibility()
            status = result[0] if isinstance(result, tuple) else result
            if status is not None and status < 0:
                raise RuntimeError("Marvin SDK ABI compatibility check failed")
        if not self._robot.connect(self.config.robot_ip):
            raise ConnectionError(
                f"failed to connect to Marvin at {self.config.robot_ip}"
            )
        self._connected = True

    @staticmethod
    def _arm_values(
        feedback: dict[str, Any], group: str, field: str
    ) -> tuple[Any, Any]:
        items = feedback.get(group)
        if not isinstance(items, list) or len(items) < 2:
            raise ValueError(f"feedback group {group!r} must contain both arms")
        return tuple(items[index][field] for index in range(2))

    @classmethod
    def _joint_values(
        cls, feedback: dict[str, Any], group: str, field: str
    ) -> np.ndarray:
        values = [
            np.asarray(item, dtype=float).reshape(-1)
            for item in cls._arm_values(feedback, group, field)
        ]
        if any(
            value.shape != (7,) or not np.all(np.isfinite(value)) for value in values
        ):
            raise ValueError(f"{group}.{field} must contain two finite 7-vectors")
        return np.concatenate(values)

    def _require_connected(self) -> None:
        if not self._connected:
            raise RuntimeError("Marvin control SDK is not connected")

    def read_state(self) -> ArmFeedback:
        self._require_connected()
        feedback = self._robot.subscribe(self._dcss)
        return self._decode_state(feedback)

    def _decode_state(self, feedback: dict[str, Any]) -> ArmFeedback:
        if not isinstance(feedback, dict):
            raise TypeError("Marvin subscribe() returned invalid feedback")
        return ArmFeedback(
            q_rad=np.deg2rad(self._joint_values(feedback, "outputs", "fb_joint_pos")),
            dq_rad_s=np.deg2rad(
                self._joint_values(feedback, "outputs", "fb_joint_vel")
            ),
            frame_serial=tuple(
                int(value)
                for value in self._arm_values(feedback, "outputs", "frame_serial")
            ),
            arm_state=tuple(
                int(value)
                for value in self._arm_values(feedback, "states", "cur_state")
            ),
            error_code=tuple(
                int(value) for value in self._arm_values(feedback, "states", "err_code")
            ),
            low_speed=tuple(
                _decode_low_speed_flag(value)
                for value in self._arm_values(feedback, "outputs", "low_speed_flag")
            ),
        )

    def wait_for_stationary_idle(self, timeout: float) -> ArmFeedback:
        """Read a sustained stationary interval on both physical idle arms."""
        return self._wait_for_idle(timeout, require_configuration=False)

    def wait_for_idle_configuration(self, timeout: float) -> ArmFeedback:
        """Require the configuration echo and fresh stationary feedback before torque."""
        return self._wait_for_idle(timeout, require_configuration=True)

    def _wait_for_idle(
        self, timeout: float, *, require_configuration: bool
    ) -> ArmFeedback:
        self._require_connected()
        config = self.config
        expected = {}
        if require_configuration:
            expected = {
                "joint_k": (config.left_k, config.right_k),
                "joint_d": (config.left_d, config.right_d),
                "joint_vel_ratio": (config.joint_velocity_ratio,) * 2,
                "joint_acc_ratio": (config.joint_acceleration_ratio,) * 2,
                "tool_kine": config.tools_mm_deg,
                "tool_dyn": config.tool_dynamics,
            }
        started = time.monotonic()
        deadline = started + timeout
        # The vendor joint-impedance example gives configuration 500 ms to propagate.
        ready_after = started + (0.5 if require_configuration else 0.0)
        previous_frames = paired_frames = None
        last_pair_at = quiet_since = None
        peak_speed = 0.0
        peak_joint = 0
        diagnostic = "no feedback"
        while time.monotonic() < deadline:
            raw = self._robot.subscribe(self._dcss)
            feedback = self._decode_state(raw)
            physical = self._physical_axes(raw, feedback)
            frames = feedback.frame_serial
            now = time.monotonic()
            if (
                feedback.arm_state != (0, 0)
                or any(feedback.error_code)
                or not all(physical)
            ):
                raise RuntimeError(
                    f"Tianji lost stationary idle before torque: states={feedback.arm_state}, "
                    f"errors={feedback.error_code}, low_speed={feedback.low_speed}, "
                    f"physical={physical}{self.servo_fault_detail(feedback.error_code)}"
                )
            if not all(0 <= frame <= FRAME_MODULUS for frame in frames):
                raise RuntimeError(f"Invalid Tianji idle feedback frames: {frames}")
            if previous_frames is not None and any(
                (current - previous) % FRAME_MODULUS >= FRAME_MODULUS // 2
                for current, previous in zip(frames, previous_frames, strict=True)
            ):
                raise RuntimeError(
                    f"Tianji idle frame regressed: {previous_frames} to {frames}"
                )
            previous_frames = frames

            mismatches = []
            for field, target in expected.items():
                actual = self._arm_values(raw, "inputs", field)
                for side, value, wanted in zip(
                    ("left", "right"), actual, target, strict=True
                ):
                    if np.shape(value) != np.shape(wanted) or not np.allclose(
                        value, wanted, rtol=0, atol=1e-4
                    ):
                        mismatches.append(f"{side}.{field}")

            speed = np.rad2deg(np.abs(feedback.dq_rad_s))
            fastest = int(np.argmax(speed))
            if speed[fastest] > peak_speed:
                peak_speed, peak_joint = float(speed[fastest]), fastest
            # Cached frames do not prove elapsed stillness. Allow short polls with
            # no update but never bridge a gap of 100 ms between bilateral updates.
            fresh = paired_frames is not None and all(
                0 < (current - previous) % FRAME_MODULUS < FRAME_MODULUS // 2
                for current, previous in zip(frames, paired_frames, strict=True)
            )
            if last_pair_at is None or now - last_pair_at >= 0.1:
                quiet_since = None
            if fresh or paired_frames is None:
                paired_frames = frames
                last_pair_at = now

            if (
                mismatches
                or not all(feedback.low_speed)
                or speed[fastest] > 1.0
                or now < ready_after
            ):
                quiet_since = None
            elif quiet_since is None:
                if fresh:
                    quiet_since = now
                    lower = upper = feedback.q_rad
            else:
                lower = np.minimum(lower, feedback.q_rad)
                upper = np.maximum(upper, feedback.q_rad)
                if np.any(upper - lower > np.deg2rad(0.25)):
                    quiet_since = None
                elif fresh and now - quiet_since >= 0.25 and now < deadline:
                    return feedback
            diagnostic = (
                f"frames={frames}, low_speed={feedback.low_speed}, "
                f"mismatches={mismatches}, fresh_both={fresh}"
            )
            time.sleep(0.01)
        side = ("left", "right")[peak_joint // 7]
        raise TimeoutError(
            f"Tianji stationary idle was not confirmed before torque: {diagnostic}; "
            f"peak speed={peak_speed:.2f} deg/s ({side} J{peak_joint % 7 + 1})"
        )

    def wait_for_startup_feedback(
        self,
        timeout: float,
        *,
        require_configuration: bool = False,
        require_impedance: bool = False,
        require_position: bool = False,
    ) -> ArmFeedback:
        """Confirm a new frame from both arms and requested startup settings.

        Command acknowledgements alone do not prove K/D or impedance type has
        propagated. Read the vendor input echo alongside the measured state.
        """
        if require_position and require_impedance:
            raise ValueError("cannot require position and impedance simultaneously")
        self._require_connected()
        deadline = time.monotonic() + float(timeout)
        baseline = None
        diagnostic = None
        while time.monotonic() < deadline:
            raw = self._robot.subscribe(self._dcss)
            feedback = self._decode_state(raw)
            if feedback.error_code != (0, 0) or 100 in feedback.arm_state:
                raise RuntimeError(
                    f"Marvin startup error: state={feedback.arm_state}, errors={feedback.error_code}"
                )
            fresh = baseline is not None and all(
                current != 0 and current != previous
                for current, previous in zip(feedback.frame_serial, baseline)
            )
            if baseline is None:
                baseline = feedback.frame_serial
            matches = True
            if (
                require_configuration
                and self.config.arm_control_mode == "joint_impedance"
            ):
                for field, expected in (
                    ("joint_k", (self.config.left_k, self.config.right_k)),
                    ("joint_d", (self.config.left_d, self.config.right_d)),
                ):
                    actual = self._joint_values(raw, "inputs", field)
                    matches &= bool(
                        np.allclose(actual, np.concatenate(expected), rtol=0, atol=1e-4)
                    )
            if require_impedance:
                matches &= feedback.arm_state == (3, 3) and tuple(
                    self._arm_values(raw, "inputs", "imp_type")
                ) == (1, 1)
            if require_position:
                matches &= feedback.arm_state == (1, 1)
            diagnostic = {
                "frames": feedback.frame_serial,
                "state": feedback.arm_state,
                "errors": feedback.error_code,
                "q_deg": np.rad2deg(feedback.q_rad).tolist(),
                "inputs": [
                    {
                        key: entry.get(key)
                        for key in ("imp_type", "joint_k", "joint_d", "joint_cmd_pos")
                    }
                    for entry in raw.get("inputs", [])[:2]
                ],
            }
            if fresh and matches:
                logger.info(
                    "Marvin startup feedback (configuration=%s, impedance=%s, position=%s): %s",
                    require_configuration,
                    require_impedance,
                    require_position,
                    diagnostic,
                )
                return feedback
            time.sleep(0.01)
        raise TimeoutError(
            f"Marvin startup feedback/settings did not become ready: {diagnostic}"
        )

    def _wait_for_command_buffer(self) -> None:
        deadline = time.monotonic() + 0.02
        while not self._robot.clear_set():
            if time.monotonic() >= deadline:
                raise TimeoutError("Marvin command buffer remained busy for 20 ms")
            time.sleep(0.001)

    def _command_diagnostic(self) -> dict[str, Any]:
        """Best-effort feedback snapshot; never replace the command failure."""
        try:
            raw = self._robot.subscribe(self._dcss)
            feedback = self._decode_state(raw)
            return {
                "frames": feedback.frame_serial,
                "state": feedback.arm_state,
                "errors": feedback.error_code,
                "low_speed": feedback.low_speed,
                "imp_type": tuple(
                    entry.get("imp_type") for entry in raw.get("inputs", [])[:2]
                ),
                "q_deg": np.rad2deg(feedback.q_rad).tolist(),
            }
        except Exception as error:  # noqa: BLE001 - diagnostics must preserve the original SDK error
            return {"feedback_error": str(error)}

    def servo_fault_detail(self, errors: tuple[int, int]) -> str:
        """Explain arm error 2 using the faulted arm's per-joint SDK readout."""
        details = []
        for side, arm, code in zip(("left", "right"), ("A", "B"), errors, strict=True):
            if code != 2:
                continue
            try:
                report = self._robot.get_servo_error_code(arm, lang="EN")
                # The SDK also returns "None" when the parameter reads fail.
                if not report or report == "None":
                    report = "no joint code returned"
            except Exception as exc:  # noqa: BLE001 - retain the original mode fault
                report = f"joint codes unavailable ({exc})"
            details.append(f"{side} servo fault: {report}")
        return "; " + "; ".join(details) if details else ""

    def _wait_for_mode(self, state: int, deadline: float, name: str) -> None:
        diagnostic = None
        while True:
            raw = self._robot.subscribe(self._dcss)
            feedback = self._decode_state(raw)
            impedance = (
                self._arm_values(raw, "inputs", "imp_type") if state == 3 else None
            )
            diagnostic = (feedback.arm_state, feedback.error_code, impedance)
            if any(feedback.error_code) or 100 in feedback.arm_state:
                raise MarvinModeError(
                    f"Marvin {name} failed: state/errors/imp_type={diagnostic}",
                    feedback.error_code,
                )
            if feedback.arm_state == (state, state) and (
                state != 3 or impedance == (1, 1)
            ):
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Marvin {name} feedback timed out; "
                    f"expected state={state}, state/errors/imp_type={diagnostic}"
                )
            time.sleep(min(0.2, remaining))

    def _wait_for_joint_echo(
        self, q_deg: np.ndarray, baseline: tuple[int, int], deadline: float
    ) -> None:
        """Confirm receipt of a target, not physical arrival at that target."""
        while True:
            raw = self._robot.subscribe(self._dcss)
            feedback = self._decode_state(raw)
            # Position startup seeds the target register before enabling servos.
            allowed = (0, 1) if self.config.arm_control_mode == "position" else (3,)
            if any(feedback.error_code) or any(
                s not in allowed for s in feedback.arm_state
            ):
                raise RuntimeError(
                    f"Marvin joint command feedback error: state={feedback.arm_state}, "
                    f"errors={feedback.error_code}"
                )
            if self.config.arm_control_mode == "joint_impedance" and self._arm_values(
                raw, "inputs", "imp_type"
            ) != (1, 1):
                raise RuntimeError(
                    "Marvin left joint impedance mode during joint command"
                )
            echo = self._joint_values(raw, "inputs", "joint_cmd_pos")
            fresh = all(
                now != 0 and now != before
                for now, before in zip(feedback.frame_serial, baseline)
            )
            if fresh and np.allclose(echo, q_deg, rtol=0, atol=1e-4):
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Marvin joint command echo timed out after 3 s; "
                    f"frames={feedback.frame_serial}, baseline={baseline}, "
                    f"target_deg={q_deg.tolist()}, echo_deg={echo.tolist()}"
                )
            time.sleep(min(0.2, remaining))

    def _transaction(
        self,
        setters: Iterable[tuple[str, Callable[[], bool]]],
        *,
        wait: bool,
        name: str,
        expected_state: int | None = None,
        joint_echo: tuple[np.ndarray, tuple[int, int]] | None = None,
    ) -> None:
        self._require_connected()
        self._wait_for_command_buffer()
        for description, setter in setters:
            if not setter():
                raise RuntimeError(f"Marvin setter failed: {description}")
        if wait:
            deadline = time.monotonic() + 3.0
            response = self._robot.send_cmd_wait_response(100)
            if response is None or (
                response == 0 and expected_state is None and joint_echo is None
            ):
                raise TimeoutError(
                    f"Marvin {name} response timed out after 100 ms; "
                    f"response={response!r}, feedback={self._command_diagnostic()}"
                )
            if response < 0:
                raise RuntimeError(f"Marvin {name} returned an error")
            if expected_state is not None:
                if response == 0:
                    logger.warning(
                        "Marvin %s acknowledgement timed out; checking mode feedback for up to 3 s",
                        name,
                    )
                self._wait_for_mode(expected_state, deadline, name)
            elif joint_echo is not None:
                if response == 0:
                    logger.warning(
                        "Tianji hold acknowledgement timed out; validating the target echo"
                    )
                self._wait_for_joint_echo(*joint_echo, deadline)
        elif not self._robot.send_cmd():
            raise RuntimeError(f"Marvin {name} send failed")

    def configure(self) -> None:
        """Apply tools and velocity limits, plus K/D for joint impedance."""
        config = self.config
        setters = []
        for arm_name, stiffness, damping in (
            ("A", config.left_k, config.left_d),
            ("B", config.right_k, config.right_d),
        ):
            if config.arm_control_mode == "joint_impedance":
                setters.append(
                    (
                        f"arm {arm_name} joint impedance",
                        lambda arm=arm_name, k=stiffness, d=damping: (
                            self._robot.set_joint_kd_params(
                                arm=arm, K=list(k), D=list(d)
                            )
                        ),
                    )
                )
            setters.append(
                (
                    f"arm {arm_name} velocity limits",
                    lambda arm=arm_name: self._robot.set_vel_acc(
                        arm=arm,
                        velRatio=config.joint_velocity_ratio,
                        AccRatio=config.joint_acceleration_ratio,
                    ),
                )
            )
        for arm_index, arm_name in enumerate(("A", "B")):
            kinematics = config.tools_mm_deg[arm_index]
            dynamics = config.tool_dynamics[arm_index]
            setters.append(
                (
                    f"arm {arm_name} tool",
                    lambda arm=arm_name, kine=kinematics, dyn=dynamics: (
                        self._robot.set_tool(arm, list(kine), list(dyn))
                    ),
                )
            )
        self._transaction(setters, wait=False, name="control configuration")

    def enter_joint_impedance(self) -> None:
        setters = []
        for arm_name in ("A", "B"):
            setters.extend(
                [
                    (
                        f"arm {arm_name} state",
                        lambda arm=arm_name: self._robot.set_state(arm=arm, state=3),
                    ),
                    (
                        f"arm {arm_name} impedance type",
                        lambda arm=arm_name: self._robot.set_impedance_type(
                            arm=arm, type=1
                        ),
                    ),
                ]
            )
        self._transaction(
            setters, wait=True, name="joint impedance switch", expected_state=3
        )

    def send_joint_command(self, q_rad: ArrayLike, wait_response: bool = False) -> None:
        q_deg = np.rad2deg(_joint_vector(q_rad, "q_rad"))
        joint_echo = (q_deg, self.read_state().frame_serial) if wait_response else None
        self._transaction(
            (
                (
                    "left joint target",
                    lambda: self._robot.set_joint_cmd_pose(
                        arm="A", joints=q_deg[:7].tolist()
                    ),
                ),
                (
                    "right joint target",
                    lambda: self._robot.set_joint_cmd_pose(
                        arm="B", joints=q_deg[7:].tolist()
                    ),
                ),
            ),
            wait=bool(wait_response),
            name="joint position command",
            joint_echo=joint_echo,
        )

    def hold(self, q_rad: ArrayLike) -> None:
        self.send_joint_command(q_rad, wait_response=True)

    def _request_idle(self, arms: tuple[str, ...], *, wait: bool) -> None:
        self._transaction(
            tuple(
                (
                    f"arm {arm_name} idle state",
                    lambda arm=arm_name: self._robot.set_state(arm=arm, state=0),
                )
                for arm_name in arms
            ),
            wait=wait,
            name="idle mode switch",
            expected_state=0 if wait else None,
        )

    def set_idle(self) -> bool:
        if not self._connected:
            return False
        self._request_idle(("A", "B"), wait=True)
        return True

    def set_idle_after_failed_enable(self) -> None:
        """Disable healthy arms even if their peer reports a latched fault."""
        arms = ("A", "B")
        self._request_idle(arms, wait=False)
        started = time.monotonic()
        deadline = started + 3.0
        feedback = self.read_state()
        initial_frames = feedback.frame_serial
        last_terminal = None
        retried = set()
        while time.monotonic() < deadline:
            states, errors = feedback.arm_state, feedback.error_code
            frames = feedback.frame_serial
            # A terminal fault is reported as such, never as a verified idle arm.
            if all(
                (state == 0 and error == 0) or (state == 100 and error != 0)
                for state, error in zip(states, errors, strict=True)
            ):
                if last_terminal is None or last_terminal[:2] != (states, errors):
                    last_terminal = (states, errors, frames)
                elif all(
                    0 < (now - before) % FRAME_MODULUS < FRAME_MODULUS // 2
                    for now, before in zip(frames, last_terminal[2], strict=True)
                ):
                    if any(errors):
                        logger.warning(
                            "Tianji partial enable cleanup retained controller fault: "
                            "left/right states=%s errors=%s",
                            states,
                            errors,
                        )
                    return
            else:
                last_terminal = None
                # A controller busy entering torque can ignore the first idle.
                # Reissue once, only to arms still active on post-request feedback.
                retry_arms = tuple(
                    arm
                    for i, arm in enumerate(arms)
                    if arm not in retried
                    and not errors[i]
                    and states[i] in (1, 2, 3, 4)
                    and 0
                    < (frames[i] - initial_frames[i]) % FRAME_MODULUS
                    < FRAME_MODULUS // 2
                    and time.monotonic() - started >= 0.1
                )
                if retry_arms:
                    self._request_idle(retry_arms, wait=False)
                    retried.update(retry_arms)
            time.sleep(0.01)
            feedback = self.read_state()
        raise TimeoutError(
            "Tianji partial enable cleanup could not verify idle or a latched fault: "
            f"states={feedback.arm_state}, errors={feedback.error_code}, frames={feedback.frame_serial}"
        )

    def disconnect(self) -> None:
        """Release the SDK session without requesting a control mode."""
        if self._closed:
            return
        self._closed = True
        if self._connected:
            try:
                self._robot.release_robot()
            finally:
                self._connected = False

    def read_snapshot(self) -> tuple[ArmFeedback, tuple[bool, bool]]:
        """Return joint feedback and the presence of physical axes in one sample."""
        self._require_connected()
        raw = self._robot.subscribe(self._dcss)
        feedback = self._decode_state(raw)
        return feedback, self._physical_axes(raw, feedback)

    def _physical_axes(
        self, raw: dict[str, Any], feedback: ArmFeedback
    ) -> tuple[bool, bool]:
        ext = self._joint_values(raw, "outputs", "fb_joint_posE").reshape(2, 7)
        temp = self._joint_values(raw, "outputs", "fb_joint_them").reshape(2, 7)
        channels = np.concatenate((feedback.q_rad.reshape(2, 7), ext, temp), axis=1)
        return bool(channels[0].any()), bool(channels[1].any())
