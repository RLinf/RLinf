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

"""One control loop owns the dual-arm controller and both DAS fingers."""

from __future__ import annotations

import ipaddress
import os
import shutil
import socket
import stat
import subprocess
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np
import yaml

from rlinf.utils.logging import get_logger

from ..arms.base import Arm
from ..base import Action, Features, Observation
from ..claims import DeviceClaim
from ._types import transform_to_pose6
from .arm import NativeArm
from .das import GRIPPER_MAX_M, GRIPPER_MIN_M, NativeFingers
from .front_home import FrontHome
from .start_pose import CollectionStartPose


def load_profile(path: str | None) -> dict[str, Any]:
    """Read a complete installation profile, including TCP and USB calibration."""
    src = Path(path).expanduser() if path else Path(__file__).with_name("ccs680.yaml")
    with src.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def require_sdk_port() -> None:
    """Detect another SDK process before the vendor library opens its UDP socket."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.bind(("", 4730))
        except OSError as exc:
            raise RuntimeError(
                "Tianji SDK needs local UDP 4730. Check the running robot server "
                "and Marvin Platform on this host."
            ) from exc


def require_das_devices(profile: dict[str, Any]) -> None:
    """Check access and report other users of the configured character devices."""
    paths = [
        profile["fingers"][side][key]
        for side in ("left", "right")
        for key in ("serial_port", "camera_device")
    ]
    for path in paths:
        if not stat.S_ISCHR(os.stat(path).st_mode):
            raise ValueError(f"Tianji expects a device node at {path}")
        if not os.access(path, os.R_OK | os.W_OK):
            raise PermissionError(f"Tianji needs read/write access to {path}")
    fuser = shutil.which("fuser")
    if fuser:
        result = subprocess.run(
            [fuser, *paths], capture_output=True, text=True, timeout=5
        )
        if result.stdout.strip():
            raise RuntimeError(
                f"Tianji DAS USB devices are in use by PIDs {result.stdout.strip()}"
            )


_FRONT_HOME_TIMEOUT_S = 190.0


@dataclass
class _Command:
    # A null target requests the same checked joint-space return used at startup.
    target: np.ndarray | None
    tracking: tuple[bool, bool] | None = None
    rejections: dict[str, str] = field(default_factory=dict)
    done: threading.Event = field(default_factory=threading.Event)
    error: Exception | None = None


class _Session:
    def __init__(
        self,
        root: Path,
        profile: dict[str, Any],
        start_pose: CollectionStartPose | None,
    ) -> None:
        self.root, self.profile = root, profile
        self.start_pose = start_pose
        self.policy_start = start_pose
        self.condition = threading.Condition()
        self.pending: _Command | None = None
        self.snapshot: Observation | None = None
        self.sampled_at = 0.0
        self.error: Exception | None = None
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.timeout = float(profile["ready_timeout"])
        self.period = 1.0 / float(profile["control_hz"])
        self.stale = float(profile.get("arm_stale_timeout", 0.5))
        self.thread = threading.Thread(
            target=self._run, name="Tianji control", daemon=True
        )

    def close(self) -> None:
        self.stop.set()
        self.thread.join(3 * self.timeout)
        if self.thread.is_alive():
            raise TimeoutError("Tianji control thread is still releasing its SDKs")

    def _publish(self, arm: dict, fingers: dict) -> None:
        poses = arm["pose"].reshape(2, 6)
        state = np.column_stack((poses, fingers["grips"])).ravel()
        with self.condition:
            self.snapshot = {
                "state": state.astype(np.float32),
                "joint_state": arm["q"].astype(np.float32),
                "gripper_targets": fingers["targets"].astype(np.float32),
                **fingers["images"],
            }
            self.sampled_at = time.monotonic()

    def _finish_front_reset(
        self,
        arm: NativeArm,
        fingers: NativeFingers,
        home: FrontHome,
        view_path: np.ndarray | None,
    ) -> tuple[dict, dict]:
        reading, finger_data = arm.read(), fingers.read()
        if self.start_pose is not None:
            self.start_pose.check(reading["pose"])
        get_logger().info("already reset")
        if view_path is not None:
            if self.stop.is_set():
                raise InterruptedError("Tianji policy wrist view cancelled")
            arm.move_to_front(home, view_path, self.stop, policy_view=True)
            view_arrived_at = time.time()
            reading, finger_data = arm.read(), fingers.read()
            self.policy_start.check(reading["pose"])
            arrived_frames = reading["frames"]
        deadline = time.monotonic() + self.profile["post_front_reset_delay_s"]
        while (remaining := deadline - time.monotonic()) > 0:
            if self.stop.wait(min(self.period, remaining)):
                raise InterruptedError("Tianji startup hold cancelled")
            reading, finger_data = arm.read(), fingers.read()
            if self.policy_start is not None:
                self.policy_start.check(reading["pose"])
        if view_path is not None:
            images = np.asarray(finger_data["image_times"])
            if (
                images.shape != (2,)
                or not np.all(images > view_arrived_at)
                or not all(
                    a != b
                    for a, b in zip(reading["frames"], arrived_frames, strict=True)
                )
            ):
                raise RuntimeError(
                    "Tianji policy view requires fresh joint feedback and both post-arrival camera frames"
                )
        return reading, finger_data

    def _run(self) -> None:
        active = None

        def finish_commands() -> None:
            self.stop.set()
            with self.condition:
                for item in (active, self.pending):
                    if item is not None and not item.done.is_set():
                        item.error = self.error or RuntimeError("Tianji disconnected")
                        item.done.set()
                self.pending = None

        def before_release(
            _exc_type: type[BaseException] | None,
            exc: BaseException | None,
            _traceback: TracebackType | None,
        ) -> None:
            if isinstance(exc, Exception):
                self.error = exc
            finish_commands()

        try:
            with ExitStack() as stack:
                stack.enter_context(
                    DeviceClaim(f"tianji:{self.profile['robot_ip']}", "Tianji")
                )
                require_sdk_port()
                require_das_devices(self.profile)
                arm = NativeArm(str(self.root / "arm_sdk"), self.profile)
                fingers = NativeFingers(str(self.root / "das_sdk"), self.profile)
                # Leave impedance before waiting for the camera and serial threads to exit.
                stack.callback(fingers.close)
                stack.callback(arm.close)
                stack.push(before_release)
                arm.open()
                start = arm.stationary_idle_joints()
                if self.stop.is_set():
                    return
                model = self.profile["startup_front_model"]
                home = FrontHome(model) if model is not None else None
                view_path = None
                if home is not None:
                    path = home.plan(arm.kinematics, start, self.period, self.stop)
                    if self.start_pose is not None:
                        # Verify the collision-checked joint goal in the same world/TCP
                        # coordinates used by the recorded observations before enabling.
                        goal_tcp = [
                            transform_to_pose6(arm.kinematics.fk_world(side, joints))
                            for side, joints in enumerate(path[-1].reshape(2, 7))
                        ]
                        self.start_pose.check(goal_tcp)
                        view = self.profile.get("policy_view_right_joints_deg")
                        if view is not None:
                            view_path = home.plan_policy_view(
                                arm.kinematics, view, self.period, self.stop
                            )
                            right = transform_to_pose6(
                                arm.kinematics.fk_world(1, view_path[-1, 7:])
                            )
                            self.policy_start = self.start_pose.with_right_tcp(right)
                if self.stop.is_set():
                    return
                fingers.open()
                if self.stop.is_set():
                    return
                arm.enable(
                    planned_start=start if home is not None else None, stop=self.stop
                )
                if home is not None:
                    arm.move_to_front(home, path, self.stop)
                    reading, finger_data = self._finish_front_reset(
                        arm, fingers, home, view_path
                    )
                else:
                    reading, finger_data = arm.read(), fingers.read()
                self._publish(reading, finger_data)
                self.ready.set()
                while not self.stop.is_set():
                    deadline = time.monotonic() + self.period
                    reading, finger_data = arm.read(), fingers.read()
                    with self.condition:
                        active, self.pending = self.pending, None
                    if active is None:
                        arm.idle()
                    elif active.target is None:
                        if home is None:
                            raise RuntimeError(
                                "Tianji front return requires a configured station model"
                            )
                        arrived = arm.return_to_front(home, self.stop)
                        aperture = self.profile["front_gripper_aperture_m"]
                        if arrived and aperture is not None and not self.stop.is_set():
                            fingers.command((aperture, aperture))
                        if self.start_pose is not None:
                            if not arrived:
                                raise RuntimeError(
                                    "Tianji collection start return was refused"
                                )
                            reading, finger_data = self._finish_front_reset(
                                arm, fingers, home, view_path
                            )
                        else:
                            reading, finger_data = arm.read(), fingers.read()
                    elif not self.stop.is_set():
                        targets = active.target.reshape(2, 7)
                        poses = targets[:, :6].ravel()
                        if active.tracking is None:
                            rejected = arm.command(poses)
                        else:
                            rejected = arm.command(poses, tracking=active.tracking)
                            active.rejections = rejected
                            for i, side in enumerate(("left", "right")):
                                if not active.tracking[i] or side in rejected:
                                    targets[i, :6] = arm.commanded_world_pose(i)
                        if rejected and active.tracking is None:
                            active.error = ValueError(
                                f"Tianji IK held the following arms: {rejected}"
                            )
                        elif not self.stop.is_set():
                            fingers.command(targets[:, 6])
                        # Acknowledge within this tick as soon as both arms produce
                        # post-command measurements. The next setpoint can then be
                        # queued for the next tick without breaking NSP continuity.
                        sent_frames = arm.read()["frames"]
                        while not self.stop.wait(0.001):
                            reading = arm.read()
                            if all(
                                a != b
                                for a, b in zip(
                                    reading["frames"], sent_frames, strict=True
                                )
                            ):
                                finger_data = fingers.read()
                                break
                    if self.stop.is_set():
                        break
                    self._publish(reading, finger_data)
                    if active is not None:
                        active.done.set()
                        active = None
                    self.stop.wait(max(0.0, deadline - time.monotonic()))
        except Exception as exc:
            if self.error is None:
                self.error = exc
            elif self.error is not exc:
                self.error.add_note(f"Tianji cleanup also failed: {exc}")
        finally:
            finish_commands()
            self.ready.set()


@Arm.register("tianji")
class TianjiDevice(Arm):
    """Expose world-frame Cartesian setpoints and physical feedback as RLinf features."""

    @classmethod
    def declare(
        cls, address: str, *, runtime_dir: str = "", **settings: Any
    ) -> TianjiDevice:
        """Map the controller address to the SDK kit's connection arguments."""
        return super().declare(runtime_dir, robot_ip=address, **settings)

    def __init__(
        self,
        runtime_dir: str = "",
        profile_path: str | None = None,
        enable_hardware: bool = False,
        confirmed_estop: bool = False,
        confirmed_joint_mapping: bool = False,
        confirmed_robot_model: str = "",
        startup_front_model: str | None = None,
        front_gripper_aperture_m: float | None = None,
        right_max_joint_step_rad: float | None = None,
        post_front_reset_delay_s: float = 0.0,
        collection_start_tcp: list[list[float]] | None = None,
        policy_view_right_joints_deg: list[float] | None = None,
        *,
        robot_ip: str = "",
    ) -> None:
        self.runtime_dir = runtime_dir or os.environ.get("TIANJI_SDK_ROOT", "")
        self.profile = load_profile(profile_path)
        self.profile["robot_ip"] = str(
            ipaddress.IPv4Address(robot_ip or self.profile["robot_ip"])
        )
        if right_max_joint_step_rad is not None:
            self.profile["right_max_joint_step_rad"] = right_max_joint_step_rad
        if not np.isfinite(post_front_reset_delay_s) or post_front_reset_delay_s < 0:
            raise ValueError("post_front_reset_delay_s must be finite and nonnegative")
        self._collection_start = (
            CollectionStartPose(collection_start_tcp)
            if collection_start_tcp is not None
            else None
        )
        if self._collection_start is not None and not startup_front_model:
            raise ValueError("A collection start pose requires a startup front model")
        if post_front_reset_delay_s and not startup_front_model:
            raise ValueError("A post-reset delay requires a startup front model")
        if policy_view_right_joints_deg is not None and (
            self._collection_start is None
            or post_front_reset_delay_s < 3.0
            or front_gripper_aperture_m is None
        ):
            raise ValueError(
                "A policy wrist view requires a collection TCP reference, front aperture and at least 3 s of post-reset hold"
            )
        self.profile.update(
            policy_view_right_joints_deg=policy_view_right_joints_deg,
            post_front_reset_delay_s=post_front_reset_delay_s,
            enable_hardware=enable_hardware,
            confirmed_estop=confirmed_estop,
            confirmed_joint_mapping=confirmed_joint_mapping,
            confirmed_robot_model=confirmed_robot_model,
            startup_front_model=startup_front_model,
            front_gripper_aperture_m=front_gripper_aperture_m,
        )
        if front_gripper_aperture_m is not None:
            if not GRIPPER_MIN_M <= front_gripper_aperture_m <= GRIPPER_MAX_M:
                raise ValueError(
                    "Front gripper aperture must be within [0, 0.150] metres"
                )
            for side in ("left", "right"):
                self.profile["fingers"][side]["startup_distance_m"] = (
                    front_gripper_aperture_m
                )
        self._reset_timeout = _FRONT_HOME_TIMEOUT_S + post_front_reset_delay_s
        if policy_view_right_joints_deg is not None:
            # Up to 10 deg at a 2 deg/s quintic peak plus preflight and settling.
            self._reset_timeout += 30.0
        self._submit_lock = threading.Lock()

    @property
    def observation_features(self) -> Features:
        features = {
            k: {"shape": (n,), "dtype": "float32"}
            for k, n in (("state", 14), ("joint_state", 14), ("gripper_targets", 2))
        }
        for side in ("left", "right"):
            width, height = map(
                int, self.profile["fingers"][side]["camera_resolution"].split("x")
            )
            features[f"{side}_wrist_view"] = {
                "shape": (height, width, 3),
                "dtype": "uint8",
            }
        return features

    @property
    def action_features(self) -> Features:
        return {"arms": {"shape": (14,), "dtype": "float32"}}

    def _open(self) -> _Session:
        if not (
            self.profile["enable_hardware"] is True
            and self.profile["confirmed_estop"] is True
            and self.profile["confirmed_joint_mapping"] is True
            and self.profile["confirmed_robot_model"] == "CCS-680"
        ):
            raise PermissionError(
                "Confirm hardware, e-stop, joint mapping and CCS-680 before opening Tianji"
            )
        if not self.runtime_dir:
            raise ValueError(
                "Set runtime_dir or TIANJI_SDK_ROOT to the installed private SDK kit"
            )
        session = _Session(
            Path(self.runtime_dir).expanduser().resolve(),
            self.profile,
            self._collection_start,
        )
        session.thread.start()
        try:
            # A front return can span most of a joint's travel at 8 deg/s.
            startup_timeout = 5 * session.timeout
            if self.profile["startup_front_model"] is not None:
                startup_timeout += self._reset_timeout
            if not session.ready.wait(startup_timeout):
                raise TimeoutError("Timed out while opening Tianji hardware")
            if session.error is not None:
                raise session.error
        except BaseException:
            session.close()
            raise
        return session

    def _release(self, device: _Session) -> None:
        device.close()
        if device.error is not None:
            raise RuntimeError("Tianji control session failed") from device.error

    def _session(self) -> _Session:
        session = self._device
        if session is None:
            raise RuntimeError("Tianji is disconnected")
        if session.error is not None:
            raise RuntimeError("Tianji control session failed") from session.error
        if (
            session.stop.is_set()
            or time.monotonic() - session.sampled_at > session.stale
        ):
            raise TimeoutError("Tianji control feedback is unavailable or stale")
        return session

    def get_observation(self) -> Observation:
        session = self._session()
        with session.condition:
            return {k: v.copy() for k, v in session.snapshot.items()}

    def get_collection_start_observation(self) -> Observation:
        """Verify and return the same measured snapshot that the policy will receive."""
        if self._collection_start is None:
            raise RuntimeError(
                "Tianji policy reset requires a collection start reference"
            )
        snapshot = self.get_observation()
        state = snapshot["state"].reshape(2, 7)
        reference = self._collection_start
        if self.profile.get("policy_view_right_joints_deg") is not None:
            reference = self._session().policy_start
        reference.check(state[:, :6])
        target = self.profile["front_gripper_aperture_m"]
        commands = snapshot["gripper_targets"]
        if target is None or not np.allclose(commands, target, rtol=0, atol=1e-6):
            raise RuntimeError(
                f"Tianji reset gripper targets {commands} do not match configured aperture {target} m"
            )
        get_logger().info(
            "Tianji policy start verified: left/right TCP XYZ (mm) %s; "
            "gripper feedback (mm) %s, targets (mm) %s",
            (state[:, :3] * 1000).round(1).tolist(),
            (state[:, 6] * 1000).round(1).tolist(),
            (commands * 1000).round(1).tolist(),
        )
        return snapshot

    def return_to_front(self) -> None:
        """Run a checked front return and apply the configured aperture on arrival."""
        if self.profile["startup_front_model"] is None:
            raise RuntimeError("Tianji front return requires the startup front model")
        self._submit(_Command(None))

    def _submit(self, command: _Command) -> None:
        with self._submit_lock:
            session = self._session()
            timeout = session.timeout
            if command.target is None:
                timeout += self._reset_timeout
            with session.condition:
                if session.stop.is_set():
                    raise RuntimeError("Tianji is closing")
                session.pending = command
            try:
                if not command.done.wait(timeout):
                    raise TimeoutError("Tianji command timed out waiting for feedback")
            except BaseException:
                session.stop.set()
                raise
            if command.error is not None:
                raise command.error

    def send_action(self, action: Action) -> Observation:
        target = np.array(action["arms"], dtype=np.float64, copy=True)
        if (
            set(action) not in ({"arms"}, {"arms", "tracking"})
            or target.shape != (14,)
            or not np.isfinite(target).all()
        ):
            raise ValueError("Expected one finite 14-dimensional Tianji arms target")
        grips = target[6::7]
        if np.any(grips < GRIPPER_MIN_M - 1e-7) or np.any(grips > GRIPPER_MAX_M + 1e-7):
            raise ValueError("Tianji gripper target is outside the command range")
        target[6::7] = np.clip(grips, GRIPPER_MIN_M, GRIPPER_MAX_M)
        tracking = None
        if "tracking" in action:
            mask = np.asarray(action["tracking"])
            if mask.shape != (2,) or mask.dtype != np.bool_:
                raise ValueError("Tianji tracking requires a left/right boolean pair")
            tracking = (bool(mask[0]), bool(mask[1]))
        command = _Command(target, tracking)
        self._submit(command)
        accepted = {"arms": target.astype(np.float32)}
        if command.rejections:
            accepted["ik_rejections"] = command.rejections
        return accepted
