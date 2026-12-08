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

"""PICO expert input for real-world Franka teleoperation.

The PICO service and publisher still live outside RLinf.  This module only
subscribes to the existing JSON/ZeroMQ stream and converts controller motion
into the same base-frame action convention used by FrankaEnv.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from typing import Any, Mapping, Optional

import numpy as np
from scipy.spatial.transform import Rotation as R

from rlinf.utils.logging import get_logger

logger = get_logger()

try:
    import zmq
except ImportError:  # pragma: no cover - optional runtime dependency
    zmq = None


R_PICO_TO_WORLD = np.array(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
R_PICO_TO_WORLD_ROT = R.from_matrix(R_PICO_TO_WORLD)


def _axis_vector(value: Any, default: list[float]) -> np.ndarray:
    if isinstance(value, str):
        key = value.strip().lower()
        axes = {
            "+x": [1.0, 0.0, 0.0],
            "x": [1.0, 0.0, 0.0],
            "-x": [-1.0, 0.0, 0.0],
            "+y": [0.0, 1.0, 0.0],
            "y": [0.0, 1.0, 0.0],
            "-y": [0.0, -1.0, 0.0],
            "+z": [0.0, 0.0, 1.0],
            "z": [0.0, 0.0, 1.0],
            "-z": [0.0, 0.0, -1.0],
        }
        value = axes.get(key, default)

    vec = np.array(value if value is not None else default, dtype=np.float64)
    if vec.shape != (3,) or not np.all(np.isfinite(vec)) or np.linalg.norm(vec) < 1e-9:
        vec = np.array(default, dtype=np.float64)
    return vec / np.linalg.norm(vec)


def _is_valid_pose(pose: Any) -> bool:
    if pose is None or len(pose) < 7:
        return False
    arr = np.array(pose[:7], dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return False
    quat = arr[3:7]
    return abs(np.linalg.norm(quat) - 1.0) < 1e-3


def _is_tracked_frame(data: Mapping[str, Any]) -> bool:
    """Both hands, the head and the face buttons must belong to one usable sample."""
    try:
        if type(data["timestamp_ns"]) is not int or data["timestamp_ns"] <= 0:
            return False
        if len(data["headset_pose"]) != 7 or not _is_valid_pose(data["headset_pose"]):
            return False
        for side in ("left", "right"):
            hand = data[f"{side}_controller"]
            position, orientation = hand["position"], hand["orientation"]
            if len(position) != 3 or len(orientation) != 4:
                return False
            if (
                not _is_valid_pose([*position, *orientation])
                or not 0 <= hand["grip"] <= 1
                or not 0 <= hand["trigger"] <= 1
                or len(hand["axis"]) != 2
                or not all(-1 <= axis <= 1 for axis in hand["axis"])
            ):
                return False
        return all(type(data["buttons"][key]) is bool for key in "XYAB")
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def _button_name(side: str, name: str) -> str:
    if name == "menu_button":
        return f"{side}_menu_button"
    return name


class PicoExpert:
    """Read PICO controller data and produce Franka base-frame actions."""

    def __init__(
        self,
        *,
        zmq_addr: Optional[str] = None,
        zmq_config: Optional[Mapping[str, Any]] = None,
        ipc_addr: Optional[str] = None,
        hand: str = "right",
        control_trigger: str = "grip",
        control_threshold: float = 0.9,
        # How far below control_threshold an engaged control must fall to
        # release, so a grip resting near the threshold does not flicker.
        control_release_margin: float = 0.0,
        # An analog control that closes the gripper while squeezed and opens it
        # on release; off unless a config names one, such as "trigger".
        gripper_trigger: Optional[str] = None,
        gripper_close_threshold: float = 0.5,
        gripper_close_button: Optional[str] = None,
        gripper_open_button: Optional[str] = None,
        gripper_invert: bool = False,
        position_scale: float = 1.0,
        rotation_scale: float = 1.0,
        rotation_delta_frame: str = "controller_local",
        operator_to_robot_yaw: float = 0.0,
        timeout_ms: int = 1000,
        reconnect_interval_ms: int = 500,
        max_stale_s: float = 0.25,
        require_timestamp: bool = False,
        calibration: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if zmq_config is None:
            zmq_cfg = {}
        else:
            zmq_cfg = dict(zmq_config)

        if zmq_addr is None:
            zmq_addr = ipc_addr or zmq_cfg.get("ipc_addr", "ipc:///tmp/vr_data.ipc")

        hand = hand.lower()
        if hand not in ("left", "right"):
            raise ValueError("PicoExpert hand must be 'left' or 'right'.")

        self.zmq_addr = zmq_addr
        self.hand = hand
        self.control_trigger = control_trigger
        self.control_threshold = float(control_threshold)
        self.control_release_margin = float(control_release_margin)
        if not 0.0 <= self.control_release_margin < self.control_threshold:
            raise ValueError(
                "pico.control_release_margin must be at least 0 and below "
                f"control_threshold={self.control_threshold}, but got "
                f"{self.control_release_margin}."
            )
        self.gripper_trigger = gripper_trigger
        self.gripper_close_threshold = float(gripper_close_threshold)
        if gripper_close_button is None and not gripper_trigger:
            gripper_close_button = "A"
        if gripper_open_button is None and not gripper_trigger:
            gripper_open_button = "B"
        self.gripper_close_button = gripper_close_button
        self.gripper_open_button = gripper_open_button
        self.gripper_invert = bool(gripper_invert)
        self.position_scale = float(position_scale)
        self.rotation_scale = float(rotation_scale)
        if rotation_delta_frame not in ("controller_local", "operator"):
            raise ValueError(
                "rotation_delta_frame must be controller_local or operator"
            )
        self.rotation_delta_frame = rotation_delta_frame
        self.operator_to_robot_yaw = float(operator_to_robot_yaw)
        self._operator_to_robot_rot = R.from_euler("z", self.operator_to_robot_yaw)
        self.timeout_ms = int(zmq_cfg.get("timeout_ms", timeout_ms))
        self.reconnect_interval_s = (
            float(zmq_cfg.get("reconnect_interval_ms", reconnect_interval_ms)) / 1000.0
        )
        self.max_stale_s = float(max_stale_s)
        self.require_timestamp = require_timestamp
        self._clock = time.monotonic if require_timestamp else time.time
        self._stream_epoch = 0
        self._was_gripping = [False, False]
        self._release_seq = [0, 0]
        self._both_released_seq = 0

        calibration_cfg = dict(calibration or {})
        self.calibration_enabled = bool(calibration_cfg.get("enabled", True))
        self.auto_calibrate_on_start = bool(
            calibration_cfg.get("auto_calibrate_on_start", True)
        )
        self.auto_calibrate_on_grip = bool(
            calibration_cfg.get("auto_calibrate_on_grip", False)
        )
        self.require_calibration = bool(
            calibration_cfg.get("required", self.calibration_enabled)
        )
        self.calibration_button = calibration_cfg.get("button", "B")
        self.calibration_threshold = float(calibration_cfg.get("threshold", 0.5))
        self.allow_calibration_while_active = bool(
            calibration_cfg.get("allow_while_active", False)
        )
        self.base_position = np.array(
            calibration_cfg.get("base_position", [0.0, 0.0, 0.0]),
            dtype=np.float64,
        )
        if self.base_position.shape != (3,) or not np.all(
            np.isfinite(self.base_position)
        ):
            self.base_position = np.zeros(3, dtype=np.float64)
        self.head_forward_axis = _axis_vector(
            calibration_cfg.get("head_forward_axis", "-z"),
            [0.0, 0.0, -1.0],
        )

        self._lock = threading.Lock()
        self._latest_data: Optional[dict[str, Any]] = None
        self._last_update_time = 0.0
        self._last_timestamp_ns: Optional[int] = None
        self._button_events: deque[str] = deque(maxlen=64)
        self._previous_buttons: dict[str, bool] = {}
        self._button_press_counts: dict[str, int] = {}

        self._context = None
        self._socket = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

        self._active = False
        self._grip_epoch = 0
        self._ref_controller_pos: Optional[np.ndarray] = None
        self._ref_controller_rot: Optional[R] = None
        self._prev_gripper_trigger_closed = False
        self._last_reading: dict[str, Any] = {}

        self._calibrated = False
        self._calibration_rot = R.identity()
        self._calibration_t = np.zeros(3, dtype=np.float64)
        self._prev_calibration_button = False

        self.start()

    @property
    def last_reading(self) -> dict[str, Any]:
        """Return a copy of what the latest :meth:`get_reading` reported."""
        return dict(self._last_reading)

    @property
    def ready(self) -> bool:
        with self._lock:
            return (
                self._latest_data is not None
                and self._clock() - self._last_update_time <= self.max_stale_s
            )

    def start(self) -> None:
        if zmq is None:
            raise ImportError(
                "pyzmq is required for PICO teleoperation. Install with: pip install pyzmq"
            )
        if self._running:
            return

        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.SUB)
        self._socket.set_hwm(10)
        self._socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self._socket.setsockopt(zmq.SUBSCRIBE, b"")
        self._socket.connect(self.zmq_addr)

        self._running = True
        self._thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._thread.start()
        logger.info("PICO expert connected to %s", self.zmq_addr)

    def stop(self) -> None:
        self._running = False
        # The receive thread is the only one inside ``recv``, so it has to leave
        # before the socket it is blocked on is destroyed. It returns within one
        # receive timeout, and only then is closing the socket safe.
        if self._thread is not None:
            self._thread.join(timeout=self.timeout_ms / 1000.0 + 0.5)
            self._thread = None

        if self._socket is not None:
            self._socket.close(linger=0)
            self._socket = None

        if self._context is not None:
            self._context.term()
            self._context = None

    def get_reading(self) -> dict[str, Any]:
        """Return controller motion relative to the latest grip point.

        The reader tracks the controller anchor. The binding separately tracks
        the robot pose at the same grip edge.

        Returns:
            Held state, relative motion, gripper buttons, and link and
            calibration status.
        """
        calibrated = (
            self._calibrated
            or not self.calibration_enabled
            or not self.require_calibration
        )
        idle = {
            "held": False,
            "ready": False,
            "hand": self.hand,
            "calibrated": calibrated,
            "control_value": 0.0,
            "position_delta": np.zeros(3, dtype=np.float64),
            "rotation_delta": np.zeros(3, dtype=np.float64),
            "grip_close": False,
            "grip_open": False,
            "axis": np.zeros(2, dtype=np.float64),
            "trigger": 0.0,
        }

        data = self._snapshot()
        if data is None:
            self._deactivate()
            self._last_reading = {**idle, "stale": True}
            return self._last_reading

        controller = data.get(f"{self.hand}_controller", {})
        raw_axis = controller.get("axis", [0.0, 0.0])
        axis = (
            np.asarray(raw_axis[:2], dtype=np.float64)
            if isinstance(raw_axis, (list, tuple, np.ndarray)) and len(raw_axis) >= 2
            else np.zeros(2, dtype=np.float64)
        )
        if not np.all(np.isfinite(axis)):
            axis = np.zeros(2, dtype=np.float64)
        trigger_val = float(controller.get("trigger", 0.0))

        self._maybe_update_calibration(data)
        control_value = self._control_value(data, self.hand, self.control_trigger)
        calibrated = (
            self._calibrated
            or not self.calibration_enabled
            or not self.require_calibration
        )
        if not calibrated:
            self._deactivate()
            close_pressed, open_pressed = self._gripper_state(data, held=False)
            self._last_reading = {
                **idle,
                "ready": True,
                "calibrated": False,
                "control_value": control_value,
                "grip_epoch": self._grip_epoch,
                "grip_close": close_pressed,
                "grip_open": open_pressed,
                "axis": axis,
                "trigger": trigger_val,
            }
            return self._last_reading

        pose = self._controller_pose(data, self.hand)
        if not _is_valid_pose(pose):
            self._deactivate()
            close_pressed, open_pressed = self._gripper_state(data, held=False)
            self._last_reading = {
                **idle,
                "ready": True,
                "calibrated": calibrated,
                "control_value": control_value,
                "grip_epoch": self._grip_epoch,
                "invalid_pose": True,
                "grip_close": close_pressed,
                "grip_open": open_pressed,
                "axis": axis,
                "trigger": trigger_val,
            }
            return self._last_reading

        threshold = self.control_threshold
        if self._active:
            threshold -= self.control_release_margin
        held = control_value >= threshold
        if (
            held
            and not self._active
            and self.calibration_enabled
            and self.auto_calibrate_on_grip
        ):
            self._calibrate_base(data, deactivate=False, log_calibration=False)
        position, rotation = self._transform_raw_pose_to_world(pose)

        if held and not self._active:
            self._activate(position, rotation)
        elif not held and self._active:
            self._deactivate()
        self._active = held

        close_pressed, open_pressed = self._gripper_state(data, held=held)
        reading = {
            **idle,
            "held": held,
            "ready": True,
            "control_value": control_value,
            "grip_epoch": self._grip_epoch,
            "calibrated": calibrated,
            "grip_close": close_pressed,
            "grip_open": open_pressed,
            "axis": axis,
            "trigger": trigger_val,
        }
        if not held:
            self._last_reading = reading
            return reading

        moved, turned = self._motion_since_hold(position, rotation)

        self._last_reading = {
            **reading,
            "position_delta": moved,
            "rotation_delta": turned,
        }
        return self._last_reading

    def get_buttons(self) -> dict[str, bool]:
        """Return every controller button, by its reported name.

        Button edges are not part of :meth:`get_reading`, which reports only
        the motion and grip the arm command needs. A caller that starts and
        stops recording from the controller, as the YAM VR wrapper does, reads
        the raw states here.
        """
        data = self._snapshot()
        if data is None:
            return {}
        return {name: bool(value) for name, value in data.get("buttons", {}).items()}

    def _recv_loop(self) -> None:
        while self._running:
            try:
                msg_bytes = self._socket.recv()
                data = json.loads(msg_bytes.decode("utf-8"))
                self._accept_packet(data)
            except zmq.error.Again:
                continue
            except Exception as exc:
                if not self._running:
                    break
                logger.warning("Error receiving PICO data: %s", exc)
                time.sleep(self.reconnect_interval_s)

    def _accept_packet(self, data: Mapping[str, Any]) -> None:
        raw_ts = data.get("timestamp_ns")
        if self.require_timestamp and not _is_tracked_frame(data):
            return
        ts_ns = int(raw_ts) if isinstance(raw_ts, (int, float)) else None
        buttons = data.get("buttons", {})
        current = (
            {str(name): bool(pressed) for name, pressed in buttons.items()}
            if isinstance(buttons, Mapping)
            else {}
        )
        with self._lock:
            now = self._clock()
            if self.require_timestamp:
                if (
                    self._last_timestamp_ns is not None
                    and ts_ns <= self._last_timestamp_ns
                ):
                    return
                if (
                    self._latest_data is None
                    or now - self._last_update_time > self.max_stale_s
                ):
                    # A button already held when the link opens is not a new press.
                    self._stream_epoch += 1
                    self._button_events.clear()
                    self._button_press_counts.clear()
                    self._previous_buttons = current
                    self._was_gripping = [False, False]
                had_grip = any(self._was_gripping)
                for i, side in enumerate(("left", "right")):
                    gripping = (
                        data[f"{side}_controller"]["grip"] > self.control_threshold
                    )
                    if self._was_gripping[i] and not gripping:
                        self._release_seq[i] += 1
                    self._was_gripping[i] = gripping
                if had_grip and not any(self._was_gripping):
                    self._both_released_seq += 1
            for name, pressed in current.items():
                if pressed and not self._previous_buttons.get(name, False):
                    self._button_events.append(name)
                    self._button_press_counts[name] = (
                        self._button_press_counts.get(name, 0) + 1
                    )
            self._previous_buttons = current
            self._latest_data = dict(data)
            if ts_ns is None or ts_ns != self._last_timestamp_ns:
                self._last_timestamp_ns = ts_ns
                self._last_update_time = now

    def get_packet(self) -> dict[str, Any] | None:
        """Read both raw OpenXR hands from the same fresh publisher frame."""
        with self._lock:
            if (
                self._latest_data is None
                or self._clock() - self._last_update_time > self.max_stale_s
            ):
                return None
            return {
                **self._latest_data,
                "stream_epoch": self._stream_epoch,
                "release_seq": tuple(self._release_seq),
                "both_released_seq": self._both_released_seq,
                "button_press_counts": self._button_press_counts.copy(),
            }

    def pop_button_presses(self) -> list[str]:
        """Return rising-edge button presses since the previous poll.

        The receiver runs faster than the environment loop, so short Pico
        button taps are retained instead of being lost between ``env.step`` calls.
        """
        with self._lock:
            if (
                self.require_timestamp
                and self._clock() - self._last_update_time > self.max_stale_s
            ):
                self._button_events.clear()
            presses = list(self._button_events)
            self._button_events.clear()
        return presses

    def _snapshot(self) -> Optional[dict[str, Any]]:
        with self._lock:
            if self._latest_data is None:
                return None
            if self._clock() - self._last_update_time > self.max_stale_s:
                return None
            return dict(self._latest_data)

    def _activate(self, controller_pos: np.ndarray, controller_rot: R) -> None:
        self._grip_epoch += 1
        self._ref_controller_pos = controller_pos.copy()
        self._ref_controller_rot = controller_rot
        logger.info("PICO %s controller activated", self.hand)

    def _deactivate(self) -> None:
        if self._active:
            logger.info("PICO %s controller deactivated", self.hand)
        self._active = False
        self._ref_controller_pos = None
        self._ref_controller_rot = None

    def _motion_since_hold(
        self,
        controller_pos: np.ndarray,
        controller_rot: R,
    ) -> tuple[np.ndarray, np.ndarray]:
        """How far the operator has moved since taking hold, in robot axes."""
        if self._ref_controller_pos is None or self._ref_controller_rot is None:
            raise RuntimeError("PICO reference pose is not initialized.")

        moved = self._operator_vector_to_robot_vector(
            (controller_pos - self._ref_controller_pos) * self.position_scale
        )
        if self.rotation_delta_frame == "operator":
            # Both orientations already carry the VR-axis and head calibration,
            # so the spatial delta shares the translation axes and does not
            # depend on how the controller was held when the grip was engaged.
            turned_space = (controller_rot * self._ref_controller_rot.inv()).as_rotvec()
        else:
            turned_space = self._controller_local_vector_to_command_vector(
                (self._ref_controller_rot.inv() * controller_rot).as_rotvec()
            )
        turned = (
            self._operator_vector_to_robot_vector(turned_space) * self.rotation_scale
        )
        return moved, turned

    def _maybe_update_calibration(self, data: Mapping[str, Any]) -> None:
        if not self.calibration_enabled:
            return

        if (
            self.auto_calibrate_on_start
            and not self._calibrated
            and (not self._active or self.allow_calibration_while_active)
        ):
            self._calibrate_base(data)

        if not self.calibration_button:
            return

        pressed = self._control_pressed(
            data,
            self.hand,
            self.calibration_button,
            self.calibration_threshold,
        )
        if pressed and not self._prev_calibration_button:
            if self._active and not self.allow_calibration_while_active:
                logger.warning("Ignoring PICO calibration while control is active")
            elif not self._calibrate_base(data):
                logger.warning(
                    "PICO calibration requested, but headset pose is invalid"
                )
        self._prev_calibration_button = pressed

    def _calibrate_base(
        self,
        data: Mapping[str, Any],
        *,
        deactivate: bool = True,
        log_calibration: bool = True,
    ) -> bool:
        headset_pose = data.get("headset_pose", [0.0] * 7)
        if not _is_valid_pose(headset_pose):
            return False

        head_pos, head_rot = self._transform_raw_pose_to_aligned(headset_pose)
        up = head_rot.apply([0.0, 1.0, 0.0])
        if not deactivate and up[2] < 0.25:
            return False
        forward = head_rot.apply(self.head_forward_axis)
        forward[2] = 0.0

        norm = np.linalg.norm(forward)
        if norm < (1e-6 if deactivate else 0.25):
            return False

        forward /= norm
        yaw = float(np.arctan2(forward[1], forward[0]))
        self._calibration_rot = R.from_euler("z", -yaw)
        self._calibration_t = self.base_position - self._calibration_rot.apply(head_pos)
        self._calibrated = True
        if deactivate:
            self._deactivate()
        if log_calibration:
            logger.info(
                "PICO base calibrated: head_pos=%s, align_yaw=%.3f",
                np.round(head_pos, 4).tolist(),
                -yaw,
            )
        return True

    def _transform_raw_pose_to_aligned(self, pose: list[float]) -> tuple[np.ndarray, R]:
        pos = R_PICO_TO_WORLD @ np.asarray(pose[:3], dtype=np.float64)
        rot = R_PICO_TO_WORLD_ROT * R.from_quat(np.asarray(pose[3:7], dtype=np.float64))
        return pos, rot

    def _transform_raw_pose_to_world(self, pose: list[float]) -> tuple[np.ndarray, R]:
        pos, rot = self._transform_raw_pose_to_aligned(pose)
        if self.calibration_enabled:
            pos = self._calibration_rot.apply(pos) + self._calibration_t
            rot = self._calibration_rot * rot
        return pos, rot

    @staticmethod
    def _controller_local_vector_to_command_vector(vector: np.ndarray) -> np.ndarray:
        return np.array([-vector[2], -vector[0], vector[1]], dtype=np.float64)

    def _operator_vector_to_robot_vector(self, vector: np.ndarray) -> np.ndarray:
        return self._operator_to_robot_rot.apply(np.asarray(vector, dtype=np.float64))

    @staticmethod
    def _controller_pose(data: Mapping[str, Any], side: str) -> list[float]:
        controller = data.get(f"{side}_controller", {})
        return list(controller.get("position", [0.0, 0.0, 0.0])) + list(
            controller.get("orientation", [0.0, 0.0, 0.0, 1.0])
        )

    @staticmethod
    def _button(data: Mapping[str, Any], side: str, name: str) -> bool:
        buttons = data.get("buttons", {})
        return bool(buttons.get(_button_name(side, name), False))

    def _control_value(self, data: Mapping[str, Any], side: str, name: str) -> float:
        name = name.strip()
        controller = data.get(f"{side}_controller", {})
        if name in ("grip", "trigger"):
            return float(controller.get(name, 0.0))
        return 1.0 if self._button(data, side, name) else 0.0

    def _control_pressed(
        self,
        data: Mapping[str, Any],
        side: str,
        name: Optional[str],
        threshold: float,
    ) -> bool:
        if not name:
            return False
        return self._control_value(data, side, str(name)) >= float(threshold)

    def _gripper_state(
        self, data: Mapping[str, Any], *, held: bool
    ) -> tuple[bool, bool]:
        """Read configured gripper buttons and optional analog trigger."""
        close_pressed = self._control_pressed(
            data, self.hand, self.gripper_close_button, self.gripper_close_threshold
        )
        open_pressed = self._control_pressed(
            data, self.hand, self.gripper_open_button, self.gripper_close_threshold
        )
        if self.gripper_trigger:
            trig_closed = self._control_pressed(
                data, self.hand, self.gripper_trigger, self.gripper_close_threshold
            )
            if trig_closed:
                close_pressed = True
            elif self._prev_gripper_trigger_closed or (
                held
                and self.gripper_close_button is None
                and self.gripper_open_button is None
            ):
                open_pressed = True
            self._prev_gripper_trigger_closed = trig_closed
        if self.gripper_invert:
            close_pressed, open_pressed = open_pressed, close_pressed
        return close_pressed, open_pressed

    def __del__(self) -> None:  # pragma: no cover - best effort cleanup
        try:
            self.stop()
        except Exception:
            pass
