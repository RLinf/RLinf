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
# Adapted from the team's robot-bridge-main arm_worker.py. See ARM_SOURCE.md.

"""Dual-arm hardware owner and Cartesian setpoint execution for the CCS-680."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from rlinf.utils.logging import get_logger

from ._control import FRAME_MODULUS, MarvinArmConfig, MarvinArmSdk, MarvinModeError
from ._kinematics import MarvinKinematics, MarvinKinematicsConfig
from ._nsp import NspSearchConfig, select_nsp_candidate
from ._types import ArmFeedback, pose6_to_transform, transform_to_pose6
from .front_home import FrontHome

_LOG = logging.getLogger(__name__)
_SIDES = ("left", "right")
_SESSION = threading.Lock()
_FRONT_START_TOLERANCE_RAD = np.deg2rad(0.5)


class NativeArm:
    """Own the dual-arm SDK session, calibrated kinematics, and command history.

    The device serializes calls to this object. Opening reads feedback only.
    Enabling changes the controller mode and confirms a hold at the measured pose.
    """

    def __init__(self, sdk_root: str, profile: dict[str, Any]) -> None:
        root = Path(sdk_root).expanduser().resolve()
        self._config = MarvinArmConfig(
            sdk_root=root,
            robot_ip=profile["robot_ip"],
            arm_control_mode=profile.get("arm_control_mode", "joint_impedance"),
            enable_hardware=profile.get("enable_hardware", False),
            confirmed_estop=profile.get("confirmed_estop", False),
            confirmed_joint_mapping=profile.get("confirmed_joint_mapping", False),
            confirmed_robot_model=profile.get("confirmed_robot_model", ""),
            tools_mm_deg=tuple(profile["tools_mm_deg"][s] for s in _SIDES),
            tool_dynamics=tuple(profile["tool_dynamics"][s] for s in _SIDES),
            left_k=profile["left_k"],
            left_d=profile["left_d"],
            right_k=profile["right_k"],
            right_d=profile["right_d"],
            joint_velocity_ratio=profile["joint_velocity_ratio"],
            joint_acceleration_ratio=profile["joint_acceleration_ratio"],
        )
        if self._config.arm_control_mode != "joint_impedance":
            raise ValueError("Tianji native control requires joint_impedance mode")
        self._timeout = float(profile.get("ready_timeout", 10.0))
        self._stale = float(profile.get("arm_stale_timeout", 0.5))
        base_limit = float(profile["max_joint_step_rad"])
        self._step_limits = (
            base_limit,
            float(profile.get("right_max_joint_step_rad", base_limit)),
        )
        hz = float(profile["control_hz"])
        limits = np.asarray([self._timeout, self._stale, *self._step_limits, hz])
        if not np.isfinite(limits).all() or np.any(limits <= 0.0):
            raise ValueError(
                f"Invalid feedback timeout, command step or frequency: {limits}"
            )
        self._dt = 1.0 / hz
        self._mode = profile.get("nsp_mode", "off")
        if self._mode not in ("off", "shadow", "enabled"):
            raise ValueError(f"Unsupported Tianji NSP mode: {self._mode!r}")
        self._search = NspSearchConfig(**profile.get("nsp_search", {}))
        self.kinematics = MarvinKinematics(
            MarvinKinematicsConfig(
                sdk_root=root,
                configuration_path=root / "CommonConfig" / "config" / "ccs_680.MvKDCfg",
                world_from_arm_base=tuple(
                    profile["world_from_arm_base"][s] for s in _SIDES
                ),
                tools_mm_deg=self._config.tools_mm_deg,
                use_kinematics_batch=profile.get("use_kinematics_batch", True),
            )
        )
        self._sdk: MarvinArmSdk | None = None
        self._owns_mode = False
        self._enabled = False
        self._q_previous: np.ndarray | None = None
        self._tracking = (True, True)
        self._frames = (-1, -1)
        self._advanced = [0.0, 0.0]
        self.idle()

    def idle(self) -> None:
        """Reset the null-space velocity history after a tick with no target."""
        self._step = np.zeros(14)
        self._offset = np.zeros(2)
        self._multiplier = np.ones(2)
        self._acceleration = np.zeros(2)

    def open(self) -> None:
        """Open one SDK connection and wait for two advancing feedback streams."""
        if self._sdk is not None:
            return
        if not _SESSION.acquire(blocking=False):
            raise RuntimeError(
                "Another Tianji SDK instance owns this process's controller"
            )
        try:
            self._sdk = MarvinArmSdk(self._config)
            self._sdk.connect()
            self._frames = (-1, -1)
            self._advanced[:] = [time.monotonic()] * 2
            self._wait_advancing()
        except BaseException:
            if self._sdk is None:
                _SESSION.release()
            else:
                self.close()
            raise

    def _connected_sdk(self) -> MarvinArmSdk:
        if self._sdk is None:
            raise RuntimeError("Tianji arm session is closed")
        return self._sdk

    def _sample(
        self, *, enforce_age: bool = True
    ) -> tuple[ArmFeedback, tuple[bool, bool]]:
        feedback, physical = self._connected_sdk().read_snapshot()
        now = time.monotonic()
        for i, frame in enumerate(feedback.frame_serial):
            if not 0 <= frame <= FRAME_MODULUS:
                raise RuntimeError(f"Invalid Tianji {_SIDES[i]} feedback frame {frame}")
            previous = self._frames[i]
            delta = (frame - previous) % FRAME_MODULUS
            if previous < 0 or 0 < delta < FRAME_MODULUS // 2:
                self._advanced[i] = now
            elif delta and enforce_age:
                raise RuntimeError(
                    f"Tianji {_SIDES[i]} frame regressed: {previous} to {frame}"
                )
            elif enforce_age and now - self._advanced[i] > self._stale:
                raise TimeoutError(f"Stale Tianji {_SIDES[i]} feedback frame {frame}")
        self._frames = feedback.frame_serial
        if self._enabled and (
            feedback.arm_state != (3, 3)
            or feedback.error_code != (0, 0)
            or not all(physical)
        ):
            raise RuntimeError(
                f"Tianji active feedback invalid: states={feedback.arm_state}, "
                f"errors={feedback.error_code}, physical={physical}"
            )
        return feedback, physical

    def _wait_advancing(self) -> tuple[ArmFeedback, tuple[bool, bool]]:
        feedback, _ = self._sample(enforce_age=False)
        first = feedback.frame_serial
        baseline = self._advanced.copy()
        deadline = time.monotonic() + self._timeout
        while time.monotonic() < deadline:
            feedback, physical = self._sample(enforce_age=False)
            if all(a > b for a, b in zip(self._advanced, baseline, strict=True)):
                return feedback, physical
            time.sleep(0.005)
        raise TimeoutError(f"Tianji arms did not deliver new frames after {first}")

    def read(self) -> dict[str, Any]:
        """Read coherent joints, velocity, world TCP poses and controller health."""
        feedback, physical = self._sample()
        poses = [
            transform_to_pose6(self.kinematics.fk_world(i, joints))
            for i, joints in enumerate(feedback.q_rad.reshape(2, 7))
        ]
        return {
            "q": feedback.q_rad.copy(),
            "dq": feedback.dq_rad_s.copy(),
            "pose": np.concatenate(poses),
            "frames": feedback.frame_serial,
            "states": feedback.arm_state,
            "errors": feedback.error_code,
            "low_speed": feedback.low_speed,
            "physical_feedback": physical,
        }

    def prepare_collection_idle(self, confirm_release: Callable[[], bool]) -> bool:
        """Check a passive session and release a verified stationary hold once."""
        sdk = self._connected_sdk()
        config = self._config
        if self._owns_mode or not (
            config.enable_hardware is True
            and config.confirmed_estop is True
            and config.confirmed_joint_mapping is True
            and config.confirmed_robot_model == "CCS-680"
        ):
            raise PermissionError(
                "Idle preflight requires an exclusive, confirmed CCS-680 session"
            )

        def check(feedback: ArmFeedback, physical: tuple, expected: tuple) -> bool:
            max_speed = float(np.rad2deg(np.max(np.abs(feedback.dq_rad_s))))
            still = all(feedback.low_speed) and max_speed <= 1.0
            if (
                feedback.arm_state != expected
                or any(feedback.error_code)
                or not all(physical)
                or not np.all(np.isfinite(feedback.q_rad))
                or not np.isfinite(max_speed)
                or (expected == (3, 3) and not still)
            ):
                raise RuntimeError(
                    f"Tianji preflight stopped: states={feedback.arm_state}, "
                    f"errors={feedback.error_code}, physical={physical}, "
                    f"low_speed={feedback.low_speed}, max_speed={max_speed:.2f} deg/s"
                )
            return still

        def wait_for_idle_rest(feedback: ArmFeedback, physical: tuple) -> None:
            deadline = time.monotonic() + min(3.0, self._timeout)
            quiet_since = None
            frames = (-1, -1)
            while True:
                now = time.monotonic()
                if not check(feedback, physical, (0, 0)):
                    quiet_since = None
                elif all(
                    a != b for a, b in zip(feedback.frame_serial, frames, strict=True)
                ):
                    if quiet_since is None:
                        quiet_since = now
                        start_q = feedback.q_rad.copy()
                    elif np.max(np.abs(feedback.q_rad - start_q)) > np.deg2rad(0.25):
                        quiet_since = now
                        start_q = feedback.q_rad.copy()
                    elif now - quiet_since >= 0.25:
                        return
                    frames = feedback.frame_serial
                if now >= deadline:
                    speed = np.rad2deg(np.max(np.abs(feedback.dq_rad_s)))
                    raise TimeoutError(
                        f"Tianji idle feedback did not settle; max_speed={speed:.2f} deg/s"
                    )
                time.sleep(0.02)
                feedback, physical = self._sample()

        feedback, physical = self._wait_advancing()
        if feedback.arm_state == (0, 0):
            wait_for_idle_rest(feedback, physical)
            return False

        check(feedback, physical, (3, 3))
        sdk.wait_for_startup_feedback(min(self._timeout, 1.0), require_impedance=True)
        if not confirm_release():
            raise RuntimeError("Tianji hold release cancelled; collection stopped")

        reference = feedback.q_rad.copy()
        frames = self._frames
        started = time.monotonic()
        while True:
            feedback, physical = self._sample()
            check(feedback, physical, (3, 3))
            if np.max(np.abs(feedback.q_rad - reference)) > np.deg2rad(0.25):
                raise RuntimeError(
                    "Tianji joints moved during the hold check; release cancelled"
                )
            if time.monotonic() - started >= 0.5:
                if any(
                    a == b for a, b in zip(feedback.frame_serial, frames, strict=True)
                ):
                    raise RuntimeError(
                        "Tianji preflight requires fresh feedback on both arms"
                    )
                break
            time.sleep(0.02)
        sdk.wait_for_startup_feedback(min(self._timeout, 1.0), require_impedance=True)
        feedback, physical = self._sample()
        check(feedback, physical, (3, 3))
        if np.max(np.abs(feedback.q_rad - reference)) > np.deg2rad(0.25):
            raise RuntimeError("Tianji joints moved before release; collection stopped")
        sdk.set_idle()
        feedback, physical = self._wait_advancing()
        wait_for_idle_rest(feedback, physical)
        return True

    def stationary_idle_joints(self) -> np.ndarray:
        """Read the joint angles after both idle arms have settled."""
        feedback = self._connected_sdk().wait_for_stationary_idle(self._timeout)
        return feedback.q_rad.copy()

    def enable(
        self,
        *,
        planned_start: np.ndarray | None = None,
        stop: threading.Event | None = None,
    ) -> None:
        """Enter joint impedance and verify the hold before accepting targets."""
        sdk = self._connected_sdk()
        if self._enabled:
            self._sample()
            return
        config = self._config
        if not (
            config.enable_hardware is True
            and config.confirmed_estop is True
            and config.confirmed_joint_mapping is True
            and config.confirmed_robot_model == "CCS-680"
        ):
            raise PermissionError(
                "Tianji enabling requires the confirmed CCS-680, e-stop and joint mapping"
            )
        self.stationary_idle_joints()
        if stop is not None and stop.is_set():
            raise InterruptedError("Tianji enable cancelled before configuration")
        try:
            sdk.configure()
            ready = sdk.wait_for_idle_configuration(self._timeout)
            q = ready.q_rad.copy()
            if planned_start is not None:
                if (
                    planned_start.shape != q.shape
                    or not np.isfinite(planned_start).all()
                ):
                    raise ValueError("Invalid checked Tianji front-home start")
                drift = np.abs(q - planned_start)
                joint = int(np.argmax(drift))
                if drift[joint] > _FRONT_START_TOLERANCE_RAD:
                    raise RuntimeError(
                        f"Tianji {_SIDES[joint // 7]} J{joint % 7 + 1} moved "
                        f"{np.rad2deg(drift[joint]):.2f} deg since path check; "
                        "torque was not enabled"
                    )
            if stop is not None and stop.is_set():
                raise InterruptedError("Tianji enable cancelled before torque")
            self._owns_mode = True
            sdk.enter_joint_impedance()
            sdk.hold(q)
            sdk.wait_for_startup_feedback(
                self._timeout, require_configuration=True, require_impedance=True
            )
            self._q_previous = q
            self._tracking = (True, True)
            self.idle()
            self._enabled = True
            self._sample()
        except BaseException as exc:
            try:
                self.close(failed_enable=exc)
            except Exception as cleanup:
                exc.add_note(f"Tianji partial enable cleanup failed: {cleanup}")
            raise

    def return_to_front(self, home: FrontHome, stop: threading.Event) -> bool:
        """Settle the current hold, plan from fresh joints, then follow the front path."""
        if not self._enabled or self._q_previous is None:
            raise RuntimeError("Tianji front return requires verified joint impedance")
        deadline = time.monotonic() + self._timeout
        frames = self._frames
        settled_at = None
        while not stop.is_set():
            now = time.monotonic()
            if now >= deadline:
                get_logger().warning(
                    "Front return skipped: arms did not settle. Release Grip and retry A."
                )
                return False
            feedback, _ = self._sample()
            if all(a != b for a, b in zip(feedback.frame_serial, frames, strict=True)):
                frames = feedback.frame_serial
                error = np.max(np.abs(feedback.q_rad - self._q_previous))
                if error > np.deg2rad(5):
                    raise RuntimeError(
                        f"Tianji front return tracking error {np.rad2deg(error):.2f} deg"
                    )
                if all(feedback.low_speed) and np.max(
                    np.abs(feedback.dq_rad_s)
                ) <= np.deg2rad(2):
                    if settled_at is None:
                        settled_at = now
                    elif now - settled_at >= 0.25:
                        break
                else:
                    settled_at = None
            stop.wait(self._dt)
        if stop.is_set():
            raise InterruptedError("Tianji front return cancelled")

        # Capture a stationary pose before preflight, as on initial enable.
        start = feedback.q_rad.copy()
        self._connected_sdk().hold(start)
        self._q_previous = start
        self._tracking = (False, False)
        self.idle()
        try:
            path = home.plan(self.kinematics, start, self._dt, stop)
        except (ValueError, RuntimeError) as exc:
            get_logger().warning("Front return skipped during path check: %s", exc)
            return False
        self.move_to_front(home, path, stop)
        return True

    def move_to_front(
        self,
        home: FrontHome,
        path: np.ndarray,
        stop: threading.Event,
        *,
        policy_view: bool = False,
    ) -> None:
        """Follow the checked joint path; return only after fresh readings settle."""
        sdk = self._connected_sdk()
        if not self._enabled or self._q_previous is None:
            raise RuntimeError("Tianji front home requires verified joint impedance")
        if np.max(np.abs(self._q_previous - path[0])) > _FRONT_START_TOLERANCE_RAD:
            raise RuntimeError("Tianji moved after the front-home path was checked")
        index = 0
        previous_frames = self._frames
        settled_at = None
        expected = path[0]
        settle_deadline = None
        deadline = time.monotonic() + 2 * len(path) * self._dt + 5
        logger = get_logger()
        target_name = "policy wrist view" if policy_view else "front preset"
        motion_name = "policy wrist view" if policy_view else "front home"
        origin = self.kinematics.fk_world(1, path[0, 7:]) if policy_view else None
        logger.info(
            "Moving to Tianji %s at up to %g deg/s",
            target_name,
            2 if policy_view else 8,
        )
        while not stop.is_set():
            tick = time.monotonic()
            feedback, _ = self._sample()
            if tick > deadline or (
                settle_deadline is not None and tick > settle_deadline
            ):
                error_deg = np.rad2deg(np.abs(feedback.q_rad - expected))
                speed_deg = np.rad2deg(np.abs(feedback.dq_rad_s))
                farthest = int(np.argmax(error_deg))
                fastest = int(np.argmax(speed_deg))
                raise TimeoutError(
                    f"Tianji {target_name} not reached and stationary: "
                    f"points={index}/{len(path)}, low_speed={feedback.low_speed}, "
                    f"max_error={error_deg[farthest]:.2f} deg "
                    f"({_SIDES[farthest // 7]} J{farthest % 7 + 1}), "
                    f"max_speed={speed_deg[fastest]:.2f} deg/s "
                    f"({_SIDES[fastest // 7]} J{fastest % 7 + 1})"
                )
            if all(
                a != b
                for a, b in zip(feedback.frame_serial, previous_frames, strict=True)
            ):
                previous_frames = feedback.frame_serial
                home.check(feedback.q_rad)
                if origin is not None:
                    home.check_policy_view_tcp(
                        origin, self.kinematics.fk_world(1, feedback.q_rad[7:])
                    )
                error = np.max(np.abs(feedback.q_rad - expected))
                if error > np.deg2rad(5) or (index == 0 and error > np.deg2rad(0.5)):
                    raise RuntimeError(
                        f"Tianji {motion_name} tracking error {np.rad2deg(error):.2f} deg"
                    )
                if index < len(path):
                    if stop.is_set():
                        break
                    expected = path[index]
                    sdk.send_joint_command(expected)
                    self._q_previous = expected.copy()
                    index += 1
                    if index == len(path):
                        settle_deadline = time.monotonic() + 5
                elif (
                    error <= np.deg2rad(1)
                    and all(feedback.low_speed)
                    and np.max(np.abs(feedback.dq_rad_s)) <= np.deg2rad(2)
                ):
                    if settled_at is None:
                        settled_at = tick
                    elif tick - settled_at >= 0.25:
                        self.idle()
                        logger.info("Tianji %s reached", target_name)
                        return
                else:
                    settled_at = None
            # Pace from the completed check/send. Variable geometry-check times
            # must not shorten the interval between successive joint setpoints.
            stop.wait(self._dt)
        raise InterruptedError(f"Tianji {motion_name} cancelled")

    def command(
        self, pose12: np.ndarray, *, tracking: tuple[bool, bool] = (True, True)
    ) -> dict[str, str]:
        """Send one left/right world TCP setpoint, holding sides rejected by IK."""
        if not self._enabled or self._q_previous is None:
            raise RuntimeError("Tianji arm is not enabled")
        feedback, _ = self._sample()
        poses = np.asarray(pose12, dtype=float)
        if poses.shape != (12,) or not np.isfinite(poses).all():
            raise ValueError("Expected two finite world xyz/rpy poses with shape (12,)")
        previous = self._q_previous
        target = previous.copy()
        failures = {}
        offsets = np.zeros(2)
        accelerations = np.zeros(2)
        multipliers = np.ones(2)
        for i, pose in enumerate(poses.reshape(2, 6)):
            joints = slice(i * 7, (i + 1) * 7)
            if not tracking[i]:
                # Capture once on release. Re-solving Cartesian IK for this side
                # could move its redundant joints while the other arm is driven.
                if self._tracking[i]:
                    target[joints] = feedback.q_rad[joints]
                continue
            reference = (
                previous[joints] if self._tracking[i] else feedback.q_rad[joints]
            )
            transform = pose6_to_transform(pose)
            ordinary = self.kinematics.ik_world(i, transform, reference)
            candidate = ordinary.q_rad
            reason = ordinary.failure_reason
            if self._mode != "off":
                try:
                    choice = select_nsp_candidate(
                        self.kinematics,
                        i,
                        transform,
                        reference,
                        self._step[joints],
                        self._dt,
                        self.kinematics.elbow_world,
                        self._search,
                        previous_nsp_step_deg=float(self._offset[i]),
                        previous_limit_multiplier=float(self._multiplier[i]),
                        previous_nsp_acceleration_deg_s2=float(self._acceleration[i]),
                        ordinary_result=ordinary,
                    )
                except Exception:
                    if self._mode == "enabled":
                        raise
                    _LOG.warning(
                        "Tianji shadow NSP failed for %s", _SIDES[i], exc_info=True
                    )
                else:
                    if self._mode == "enabled":
                        if choice.selected_index is None:
                            failures[_SIDES[i]] = (
                                "NSP no feasible candidate: "
                                + "; ".join(
                                    sorted(
                                        {
                                            c.rejection
                                            for c in choice.candidates
                                            if c.rejection
                                        }
                                    )
                                )
                            )
                            continue
                        candidate = choice.q_rad
                        offsets[i] = choice.applied_offset_deg
                        accelerations[i] = choice.applied_acceleration_deg_s2
                        multipliers[i] = choice.limit_multiplier
            if candidate is None:
                failures[_SIDES[i]] = reason or "IK failed"
                continue
            step = float(np.max(np.abs(candidate - reference)))
            limit = self._step_limits[i]
            if step > limit:
                failures[_SIDES[i]] = (
                    f"joint step {step:.6f} rad exceeds limit {limit:.6f} rad"
                )
                offsets[i] = accelerations[i] = 0.0
                multipliers[i] = 1.0
                continue
            target[joints] = candidate
        self._connected_sdk().send_joint_command(target)
        self._step = np.where(np.repeat(tracking, 7), target - previous, 0.0)
        self._tracking = tracking
        self._offset = offsets
        self._acceleration = accelerations
        self._multiplier = multipliers
        self._q_previous = target
        return failures

    def commanded_world_pose(self, arm_index: int) -> np.ndarray:
        """Return the TCP target represented by the last joint command on this side."""
        if self._q_previous is None:
            raise RuntimeError("Tianji arm has no commanded joints")
        joints = self._q_previous.reshape(2, 7)[arm_index]
        return transform_to_pose6(self.kinematics.fk_world(arm_index, joints))

    def servo_fault_detail(self, errors: tuple[int, int]) -> str:
        """Read the faulted axes on a passive session before reporting startup failure."""
        return self._connected_sdk().servo_fault_detail(errors)

    def close(self, *, failed_enable: BaseException | None = None) -> None:
        """Return controlled arms to idle and release the session and process lock."""
        sdk = self._sdk
        if sdk is None:
            return
        try:
            if self._owns_mode and failed_enable is not None:
                sdk.set_idle_after_failed_enable()
                if isinstance(failed_enable, MarvinModeError):
                    detail = sdk.servo_fault_detail(failed_enable.error_code)
                    if detail:
                        failed_enable.add_note(detail.lstrip("; "))
            elif self._owns_mode:
                sdk.set_idle()
        finally:
            try:
                sdk.disconnect()
            finally:
                self._sdk = None
                self._q_previous = None
                self._enabled = self._owns_mode = False
                _SESSION.release()
