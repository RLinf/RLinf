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

"""SO-101 leader arm driving an SO-101 follower, joint for joint."""

import threading
import time
from typing import Any, Mapping, Optional

import numpy as np

from rlinf.utils.logging import get_logger

from ...actions import ActionKind
from ..base import Features, Observation
from .base import TeleopAction, TeleopDevice

#: Arm joints in bus order, matching the follower's.
MOTORS: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)

#: The sixth servo, reported on lerobot's own 0..100 gripper scale.
GRIPPER = "gripper"
GRIPPER_SCALE = 100.0


@TeleopDevice.register("so101_leader")
class SO101Leader(TeleopDevice):
    """SO-101 leader arm, reporting joint angles and grip.

    The leader is the same five joints and gripper as the follower, held
    rather than driven, so the operator's pose is the follower's target
    directly. Readings arrive in the follower's own units -- radians and a
    ``0..1`` grip -- so neither half has to convert.

    Args:
        port: Serial device the leader's servo bus is on.
        calibration_id: lerobot calibration identifier for this leader.
        movement_epsilon: Joint-norm or normalized gripper change below which
            the operator counts as not driving.
        align_fps: Command frequency used while aligning the leader.
        manual_start_hold_seconds: Seconds to hold the reset pose before
            releasing the leader to the operator.
        calibrate: Whether to run lerobot's calibration when the arm has none.
            It asks the operator to move the arm through its range, so only a
            caller holding a terminal should turn it on.
    """

    SDK = "scservo_sdk"

    PRODUCES = {
        "arm": ActionKind.JOINT_POSITION,
        "end_effector": ActionKind.GRIPPER,
    }

    # The shared context always provides joint positions.  SO-101 environments
    # also provide ``gripper_open`` through the existing optional getter, but
    # keep that field optional for older callers.
    NEEDS = ("joint_positions",)

    #: Joint limits and the gripper range both come from the action space.
    CLIPS_TO_ACTION_SPACE = True
    # Keep the follower at its current pose while the absolute-position leader
    # is idle, matching the existing passive-hold teleop capability.
    APPLIES_WHILE_IDLE = True

    MOVEMENT_EPSILON = 0.01
    SERIAL_CONNECT_RETRIES = 3
    SERIAL_RETRY_DELAY_S = 0.1
    TORQUE_WRITE_RETRIES = 3
    TORQUE_RETRY_DELAY_S = 0.05

    def __init__(
        self,
        port: str,
        calibration_id: Optional[str] = None,
        movement_epsilon: float = 0.01,
        align_fps: float = 30.0,
        manual_start_hold_seconds: float = 3.0,
        calibrate: bool = False,
    ) -> None:
        if not np.isfinite(align_fps) or align_fps <= 0:
            raise ValueError("SO-101 align_fps must be finite and positive")
        if not np.isfinite(manual_start_hold_seconds) or manual_start_hold_seconds < 0:
            raise ValueError(
                "SO-101 manual_start_hold_seconds must be finite and nonnegative"
            )
        self._port = port
        self._logger = get_logger()
        self._calibration_id = calibration_id
        self.MOVEMENT_EPSILON = movement_epsilon
        self._align_fps = float(align_fps)
        self._manual_start_hold_seconds = float(manual_start_hold_seconds)
        self._calibrate = calibrate
        self._serial_lock = threading.RLock()
        self._torque_enabled = False
        self._reset_prepared = False
        self._manual_release_pending = False
        self._manual_release_reference: np.ndarray | None = None
        self._last_valid_observation: Observation | None = None
        self._last_action_grip: float | None = None
        self._dagger_control_mode: str | None = None

    @classmethod
    def from_config(
        cls, cfg: Mapping[str, Any], options: Mapping[str, Any], facts: Any
    ) -> Any:
        """Take the port and calibration id from options or the env config.

        Calibration stays off for a configured device. It waits on stdin, and
        a scheduler worker has no terminal to answer it from; the standalone
        entry point is where an operator calibrates an arm.
        """
        from .group import TeleopEntry

        port = options.get("port") or cfg.get("so101_leader_port")
        if port is None:
            raise ValueError(
                "teleop device 'so101_leader' requires a 'port', or "
                "'so101_leader_port' in the env config."
            )
        manual_start_hold_seconds = options.get(
            "manual_start_hold_seconds", options.get("reset_hold_seconds", 3.0)
        )
        return TeleopEntry(
            cls(
                port=port,
                calibration_id=options.get("calibration_id")
                or cfg.get("so101_leader_id"),
                movement_epsilon=float(options.get("movement_epsilon", 0.01)),
                align_fps=float(options.get("align_fps", 30.0)),
                manual_start_hold_seconds=float(manual_start_hold_seconds),
            ),
            drives=options.get("drives"),
        )

    # Hardware.

    @staticmethod
    def _cleanup_failed_connection(device: Any) -> None:
        """Close a partially connected leader without another torque write."""
        try:
            device.disconnect()
        except Exception:  # noqa: BLE001 - preserve the connection failure
            pass

        bus = getattr(device, "bus", None)
        if not (
            getattr(device, "is_connected", False)
            or getattr(bus, "is_connected", False)
        ):
            return

        try:
            # A failed handshake can leave one motor absent.  The normal
            # disconnect first disables torque on every motor, so close the
            # serial handle directly once that cleanup has failed.
            bus.disconnect(disable_torque=False)
        except Exception:  # noqa: BLE001 - try the SDK's final close hook
            pass

        if not (
            getattr(device, "is_connected", False)
            or getattr(bus, "is_connected", False)
        ):
            return

        try:
            port_handler = getattr(bus, "port_handler", None)
            close_port = getattr(port_handler, "closePort", None)
            if callable(close_port):
                close_port()
        except Exception:  # noqa: BLE001 - original error is primary
            pass

    def _open(self) -> Any:
        """Open the leader's servo bus and return lerobot's handle for it.

        Calibration is not run unless the caller asked for it. lerobot's
        procedure asks the operator to move the arm through its range and
        waits on stdin, which would hang a worker that has no terminal.
        """
        self._manual_release_pending = False
        self._manual_release_reference = None
        self._last_valid_observation = None
        self._last_action_grip = None
        try:
            from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
        except ImportError:  # pragma: no cover - older lerobot
            from lerobot.teleoperators.so101_leader import (
                SO101Leader,
                SO101LeaderConfig,
            )

        leader = SO101Leader(
            SO101LeaderConfig(
                port=self._port, id=self._calibration_id, use_degrees=True
            )
        )
        accepted = False
        try:
            for attempt in range(1, self.SERIAL_CONNECT_RETRIES + 1):
                try:
                    leader.connect(calibrate=False)
                    break
                except (ConnectionError, RuntimeError) as exc:
                    if (
                        not self._is_retryable_bus_error(exc)
                        or attempt == self.SERIAL_CONNECT_RETRIES
                    ):
                        raise
                    self._logger.warning(
                        "SO-101 leader connection did not receive a status packet; "
                        "retrying (%d/%d)",
                        attempt + 1,
                        self.SERIAL_CONNECT_RETRIES,
                    )
                    self._cleanup_failed_connection(leader)
                    time.sleep(self.SERIAL_RETRY_DELAY_S)
            if not leader.is_calibrated:
                if not self._calibrate:
                    where = leader.calibration_fpath
                    raise RuntimeError(
                        f"The SO-101 leader on {self._port!r} has no calibration at "
                        f"{where}. Calibrating asks the operator to move the arm "
                        "through its range, so it does not run on its own here. "
                        "Calibrate it once from a terminal with:\n\n"
                        "    python -m rlinf.robotics.parts.teleop.so101_leader "
                        f"--port {self._port} "
                        f"--id {self._calibration_id or '<name-for-this-arm>'} "
                        "--calibrate"
                    )
                leader.calibrate()
            accepted = True
            return leader
        finally:
            if not accepted:
                self._cleanup_failed_connection(leader)

    def _release(self, device: Any) -> None:
        """lerobot spells this ``disconnect``, which the base does not try."""
        with self._serial_lock:
            release_error: BaseException | None = None
            if self._reset_prepared or self._torque_enabled:
                try:
                    self._set_torque(False)
                except BaseException as exc:  # noqa: BLE001 - disconnect still runs
                    release_error = exc
                self._reset_prepared = False
            try:
                device.disconnect()
            except BaseException as exc:  # noqa: BLE001 - preserve first failure
                if release_error is None:
                    release_error = exc
            finally:
                self._manual_release_pending = False
                self._manual_release_reference = None
                self._last_valid_observation = None
                self._last_action_grip = None
            if release_error is not None:
                raise release_error

    @property
    def observation_features(self) -> Features:
        """The operator's joint angles, and how far the trigger is squeezed."""
        return {
            "joint_position": {"shape": (5,), "dtype": "float32"},
            "grip": {"shape": (1,), "dtype": "float32"},
        }

    def get_observation(self) -> Observation:
        """Read the leader the operator is holding.

        lerobot reports degrees and a ``0..100`` gripper; the follower speaks
        radians and ``0..1``, so the conversion happens here rather than
        leaving both units loose in the action.
        """
        with self._serial_lock:
            reading = self._device.get_action()
        joints = np.deg2rad([reading[f"{motor}.pos"] for motor in MOTORS])
        grip = np.clip(reading[f"{GRIPPER}.pos"] / GRIPPER_SCALE, 0.0, 1.0)
        observation = {
            "joint_position": np.asarray(joints, dtype=np.float32),
            "grip": np.asarray([grip], dtype=np.float32),
        }
        values = np.concatenate((observation["joint_position"], observation["grip"]))
        if not np.all(np.isfinite(values)):
            if self._last_valid_observation is None:
                raise RuntimeError("SO-101 leader returned an invalid initial reading")
            self._logger.warning(
                "SO-101 leader returned an invalid reading; holding the last valid pose"
            )
            return self._last_valid_observation
        self._last_valid_observation = observation
        return observation

    def prepare_reset(self, context: Mapping[str, Any]) -> None:
        """Move to the reset state while the follower executes its reset."""
        self._manual_release_pending = False
        self._manual_release_reference = None
        self._last_action_grip = None
        joints = np.asarray(context["reset_joint_positions"], dtype=float).reshape(-1)
        configured_grip = context["reset_gripper_position"]
        if configured_grip is None:
            with self._serial_lock:
                reading = self._device.get_action()
            grip = np.asarray(
                [
                    np.clip(
                        float(reading[f"{GRIPPER}.pos"]) / GRIPPER_SCALE,
                        0.0,
                        1.0,
                    )
                ],
                dtype=float,
            )
        else:
            grip = np.asarray(configured_grip, dtype=float).reshape(-1)
        duration = float(context["reset_duration"])
        max_joint_speed = float(context["reset_joint_speed"])
        self._move_to(joints, grip, duration, max_joint_speed=max_joint_speed)
        self._reset_prepared = True

    def on_reset(self, context: Mapping[str, Any]) -> None:
        """Keep the leader at the reset pose until manual handover."""
        if not self._reset_prepared:
            return

    @property
    def manual_start_hold_seconds(self) -> float:
        """Return the operator handover buffer configured for this leader."""
        return self._manual_start_hold_seconds

    def release_for_manual(self, context: Mapping[str, Any]) -> None:
        """Disable leader torque after the operator handover countdown."""
        del context
        with self._serial_lock:
            self._set_torque(False)
            self._reset_prepared = False
            # The arm can settle by gravity when torque is disabled. Establish
            # the movement reference from the first post-release reading,
            # rather than comparing that settling pose with the follower pose.
            self._manual_release_pending = True
            self._manual_release_reference = None
            self._last_action_grip = None

    def align_to_follower(self, context: Mapping[str, Any]) -> None:
        """Align the leader to the follower before manual DAgger control."""
        self._manual_release_pending = False
        self._manual_release_reference = None
        self._last_action_grip = None
        self._move_to(
            np.asarray(context["joint_positions"], dtype=float).reshape(-1),
            np.asarray(context["gripper_open"], dtype=float).reshape(-1),
            float(context["reset_duration"]),
            max_joint_speed=float(context["reset_joint_speed"]),
        )
        self._reset_prepared = True

    def set_dagger_control_mode(self, mode: str) -> None:
        """Set explicit policy or manual ownership for HG-DAgger."""
        if mode not in {"policy", "manual"}:
            raise ValueError(f"Unsupported SO-101 DAgger control mode {mode!r}")
        self._dagger_control_mode = mode
        # A reading from before the handover cannot stand in for the new pose.
        self._last_valid_observation = None
        self._manual_release_pending = False
        self._manual_release_reference = None
        self._last_action_grip = None

    def hold_for_reset(self, context: Mapping[str, Any]) -> None:
        """Hold the current leader pose before the robot is reset or parked."""
        del context
        if self._reset_prepared:
            return
        names = (*MOTORS, GRIPPER)
        with self._serial_lock:
            reading = self._device.get_action()
            current = {name: float(reading[f"{name}.pos"]) for name in names}
            self._device.bus.sync_write("Goal_Position", current)
            self._set_torque(True)
            self._reset_prepared = True
            self._manual_release_pending = False
            self._manual_release_reference = None
            self._last_action_grip = None

    def abort_reset(self, context: Mapping[str, Any]) -> None:
        """Release the leader after an incomplete reset."""
        if not self._reset_prepared:
            return
        with self._serial_lock:
            self._set_torque(False)
            self._reset_prepared = False
            self._manual_release_pending = False
            self._manual_release_reference = None
            self._last_action_grip = None

    def _move_to(
        self,
        joints: np.ndarray,
        grip: np.ndarray,
        minimum_duration: float,
        *,
        max_joint_speed: Optional[float] = None,
    ) -> None:
        """Move every leader servo smoothly and leave torque enabled."""
        if joints.shape != (len(MOTORS),) or grip.shape != (1,):
            raise ValueError(
                "SO-101 movement requires five joints and one gripper "
                f"position, got {joints.shape} and {grip.shape}."
            )
        if not np.all(np.isfinite(joints)) or not np.all(np.isfinite(grip)):
            raise ValueError("SO-101 movement targets must be finite.")
        if not np.isfinite(minimum_duration) or minimum_duration < 0:
            raise ValueError("SO-101 movement duration must be finite and nonnegative.")
        if max_joint_speed is not None and (
            not np.isfinite(max_joint_speed) or max_joint_speed <= 0
        ):
            raise ValueError("SO-101 movement speed must be finite and positive.")
        target = np.concatenate((np.rad2deg(joints), grip * GRIPPER_SCALE))
        names = (*MOTORS, GRIPPER)
        with self._serial_lock:
            reading = self._device.get_action()
            current = np.asarray(
                [reading[f"{name}.pos"] for name in names], dtype=float
            )
            duration = minimum_duration
            if max_joint_speed is not None:
                joint_distance = float(
                    np.max(np.abs(joints - np.deg2rad(current[: len(MOTORS)])))
                )
                duration = max(duration, 1.875 * joint_distance / max_joint_speed)
            steps = max(1, int(np.ceil(duration * self._align_fps)))
            period = duration / steps
            # Set a current-pose goal before enabling torque so the arm does
            # not jump toward a stale servo target.
            self._device.bus.sync_write(
                "Goal_Position", dict(zip(names, current.tolist(), strict=True))
            )
            torque_enabled = False
            try:
                self._set_torque(True)
                torque_enabled = True
                deadline = time.monotonic()
                for index in range(1, steps + 1):
                    ratio = index / steps
                    alpha = ratio**3 * (10.0 + ratio * (-15.0 + 6.0 * ratio))
                    values = (1.0 - alpha) * current + alpha * target
                    self._device.bus.sync_write(
                        "Goal_Position",
                        dict(zip(names, values.tolist(), strict=True)),
                    )
                    deadline += period
                    if period:
                        time.sleep(max(0.0, deadline - time.monotonic()))
            except BaseException:
                if torque_enabled:
                    self._set_torque(False)
                raise

    @staticmethod
    def _is_retryable_bus_error(exc: Exception) -> bool:
        """Retry missing responses, but propagate motor faults and model mismatches."""
        if isinstance(exc, ConnectionError):
            return True
        message = str(exc)
        return (
            "Missing motor IDs:" in message
            and "Motors with incorrect model numbers:" not in message
        ) or any(
            marker in message
            for marker in (
                "[TxRxResult] Failed get status packet from device!",
                "[TxRxResult] There is no status packet!",
                "[TxRxResult] Incorrect status packet!",
            )
        )

    def _set_torque(self, enabled: bool) -> None:
        """Set leader torque with a short retry for transient bus timeouts."""
        operation = (
            self._device.bus.enable_torque
            if enabled
            else self._device.bus.disable_torque
        )
        action = "enable" if enabled else "disable"
        for attempt in range(1, self.TORQUE_WRITE_RETRIES + 1):
            try:
                operation()
                self._torque_enabled = enabled
                return
            except (ConnectionError, RuntimeError) as exc:
                if (
                    not self._is_retryable_bus_error(exc)
                    or attempt == self.TORQUE_WRITE_RETRIES
                ):
                    raise
                self._logger.warning(
                    "SO-101 leader torque %s did not receive a status packet; "
                    "retrying (%d/%d)",
                    action,
                    attempt + 1,
                    self.TORQUE_WRITE_RETRIES,
                )
                time.sleep(self.TORQUE_RETRY_DELAY_S)

    # Driving the robot.

    def action(
        self, reading: Mapping[str, Any], context: Mapping[str, Any]
    ) -> TeleopAction:
        """Take the leader's pose as the follower's target.

        The grip stays on the ``0..1`` axis the SO-101 environment opens over,
        rather than the signed axis a GELLO reports, so neither half clips.
        """
        target = np.asarray(reading["joint_position"], dtype=float)
        current = np.asarray(context["joint_positions"])[0]
        grip = np.asarray(reading["grip"], dtype=float).reshape(1)
        if self._dagger_control_mode == "policy":
            return TeleopAction(parts={}, driving=False)
        if self._dagger_control_mode == "manual":
            return TeleopAction(
                parts={"arm": target, "end_effector": grip}, driving=True
            )
        if self._manual_release_pending:
            self._manual_release_pending = False
            self._manual_release_reference = np.concatenate((target, grip))
            moved = False
        elif self._manual_release_reference is not None:
            moved = (
                float(
                    np.linalg.norm(
                        np.concatenate((target, grip)) - self._manual_release_reference
                    )
                )
                > self.MOVEMENT_EPSILON
            )
        else:
            joint_moved = (
                float(np.linalg.norm(target - current)) > self.MOVEMENT_EPSILON
            )
            grip_moved = (
                self._last_action_grip is not None
                and abs(float(grip[0]) - self._last_action_grip) > self.MOVEMENT_EPSILON
            )
            moved = joint_moved or grip_moved
        self._last_action_grip = float(grip[0])
        if not moved:
            parts = self.hold(context)
            return TeleopAction(
                parts=parts,
                driving=False,
                info={
                    "so101_idle_hold_action": np.concatenate(
                        (parts["arm"], parts["end_effector"])
                    )
                },
            )
        return TeleopAction(parts={"arm": target, "end_effector": grip}, driving=True)

    def hold(self, context: Mapping[str, Any]) -> dict[str, np.ndarray]:
        """Return the current follower pose while collection is idle."""
        joints = np.asarray(context["joint_positions"], dtype=np.float32)
        if joints.ndim == 2:
            joints = joints[0]
        if joints.shape != (5,):
            raise ValueError(f"Expected 5 joints for SO-101, got shape {joints.shape}")
        grip = np.asarray(
            context.get("gripper_open", context.get("gripper_position")),
            dtype=np.float32,
        ).reshape(-1)
        if grip.shape != (1,):
            raise ValueError(
                f"Expected one gripper position for SO-101, got shape {grip.shape}"
            )
        return {"arm": joints, "end_effector": grip}


if __name__ == "__main__":
    import argparse
    import time

    parser = argparse.ArgumentParser(description="Read an SO-101 leader arm.")
    parser.add_argument(
        "--port", type=str, required=True, help="Serial port of the leader arm."
    )
    parser.add_argument(
        "--id", type=str, default=None, help="lerobot calibration id of the leader."
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Calibrate the arm first. It asks you to move it through its range.",
    )
    args = parser.parse_args()

    # This is a terminal, so it can answer the prompts calibration asks.
    leader = SO101Leader(
        port=args.port, calibration_id=args.id, calibrate=args.calibrate
    )
    leader.connect()
    # No follower to read, so the arm is measured against where it last was.
    # That is the same comparison action() makes, and it is what decides
    # whether the operator has taken control.
    previous_observation = leader.get_observation()
    previous = previous_observation["joint_position"]
    previous_gripper = previous_observation["grip"]
    try:
        with np.printoptions(precision=3, suppress=True):
            while True:
                observation = leader.get_observation()
                action = leader.action(
                    observation,
                    {
                        "joint_positions": previous[None, :],
                        "gripper_position": previous_gripper[None, :],
                    },
                )
                arm = action.parts["arm"]
                grip = float(action.parts["end_effector"][0])
                print(
                    f"joints={np.rad2deg(arm)} deg  grip={grip:.2f}  "
                    f"driving={action.driving}   ",
                    end="\r",
                )
                previous = arm
                previous_gripper = observation["grip"]
                time.sleep(0.1)
    except KeyboardInterrupt:
        print()
    finally:
        leader.disconnect()
