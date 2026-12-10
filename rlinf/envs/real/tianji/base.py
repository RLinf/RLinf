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

"""Tianji Marvin M6 environment: two 7-DOF arms on one stand.

Actions and observations are absolute joint positions in radians, in URDF order
``Joint1``..``Joint7``, left arm first -- the units a simulator loading the
Marvin URDF reports, so a policy moves between sim and real without rescaling.
The action vector is ``[left.arm(7), right.arm(7)]``.
"""

import concurrent.futures
import copy
import queue
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import gymnasium as gym
import numpy as np

from rlinf.envs.real.utils.config import get_hardware_config
from rlinf.envs.real.utils.seeding import seed_sampled_spaces
from rlinf.envs.real.utils.video import VideoPlayer
from rlinf.robotics import Camera, RobotInfo, TianjiConfig, TianjiRobot
from rlinf.robotics.actions import ActionKind, ActionPart
from rlinf.robotics.parts.arms.tianji import (
    TIANJI_DOF,
    TIANJI_JOINT_LIMITS_LOWER,
    TIANJI_JOINT_LIMITS_UPPER,
)
from rlinf.robotics.parts.base import PartGroup
from rlinf.robotics.parts.cameras import BaseCamera, CameraInfo
from rlinf.robotics.robots.tianji import TIANJI_ARM_SIDES
from rlinf.scheduler import WorkerInfo
from rlinf.utils.logging import get_logger

#: Joints across both arms.
_NUM_JOINTS = TIANJI_DOF * len(TIANJI_ARM_SIDES)

#: URDF joint limits for both arms, left then right.
_URDF_LOW = np.tile(TIANJI_JOINT_LIMITS_LOWER, len(TIANJI_ARM_SIDES))
_URDF_HIGH = np.tile(TIANJI_JOINT_LIMITS_UPPER, len(TIANJI_ARM_SIDES))

#: Per-attempt camera frame wait, and attempts (each followed by a reopen)
#: before a step fails.
_CAMERA_FRAME_TIMEOUT_S = 0.5
_CAMERA_REOPEN_ATTEMPTS = 3


def check_joint_pose(name: str, pose: Any, config: "TianjiEnvConfig") -> None:
    """Raise unless ``pose`` is 14 finite joints within the config's bounds."""
    values = np.asarray(pose, dtype=np.float64)
    if values.shape != (_NUM_JOINTS,):
        raise ValueError(
            f"'{name}' needs {_NUM_JOINTS} values (left arm then right), got "
            f"shape {values.shape}."
        )
    if not np.all(np.isfinite(values)):
        raise ValueError(f"'{name}' must be finite, got {values.tolist()}.")
    if np.any(values < config.joint_limit_low) or np.any(
        values > config.joint_limit_high
    ):
        raise ValueError(
            f"'{name}' {values.tolist()} falls outside "
            f"[{config.joint_limit_low.tolist()}, "
            f"{config.joint_limit_high.tolist()}]."
        )


@dataclass
class TianjiEnvConfig:
    """Task, control, and observation settings for a Tianji environment."""

    enable_camera_player: bool = True
    """Whether to show captured frames in a viewer window."""

    is_dummy: bool = False
    """Run without hardware, sampling observations from the space."""

    step_frequency: float = 10.0
    """Control rate in Hz. A step sleeps for the remainder of its period."""

    camera_max_age: float = 0.5
    """Maximum age in seconds of a camera frame reused between control steps."""

    image_size: int = 128
    """Side of the square frames the observation carries."""

    reset_joint_qpos: list[float] = field(default_factory=lambda: [0.0] * _NUM_JOINTS)
    """Rest configuration, left arm then right arm, in radians."""

    reset_duration: float = 3.0
    """Minimum reset trajectory duration in seconds."""

    reset_joint_speed: float = float(np.deg2rad(30.0))
    """Maximum joint speed during reset, in radians per second; the arm caps
    it at the URDF velocity limit."""

    reset_on_init: bool = True
    """Whether construction moves the arms to their reset pose.

    Every ``reset()`` still moves them there, including the first one a
    rollout runs.
    """

    joint_limit_low: np.ndarray = field(default_factory=lambda: _URDF_LOW.copy())
    """Lower joint bounds for both arms, in radians. Defaults to the URDF."""

    joint_limit_high: np.ndarray = field(default_factory=lambda: _URDF_HIGH.copy())
    """Upper joint bounds for both arms, in radians. Defaults to the URDF."""

    max_num_steps: int = 100
    """Steps before an episode is truncated."""

    def __post_init__(self) -> None:
        """Coerce and validate the joint bounds and the rest pose.

        Validated here rather than in :class:`TianjiEnv`, so a subclass's own
        ``__post_init__`` can compare its fields against bounds already known
        to be sound.
        """
        self.joint_limit_low = np.asarray(self.joint_limit_low, dtype=np.float64)
        self.joint_limit_high = np.asarray(self.joint_limit_high, dtype=np.float64)
        for name in ("joint_limit_low", "joint_limit_high"):
            value = getattr(self, name)
            if value.shape != (_NUM_JOINTS,):
                raise ValueError(
                    f"'{name}' needs {_NUM_JOINTS} values (left arm then right), "
                    f"got shape {value.shape}."
                )
            if not np.all(np.isfinite(value)):
                raise ValueError(f"'{name}' must be finite, got {value.tolist()}.")
        if np.any(self.joint_limit_low > self.joint_limit_high):
            raise ValueError(
                f"joint_limit_low {self.joint_limit_low.tolist()} must not exceed "
                f"joint_limit_high {self.joint_limit_high.tolist()}."
            )
        # The arm clips every command to the URDF limits regardless of these,
        # so a wider task bound would not actually constrain motion.
        if np.any(self.joint_limit_low < _URDF_LOW) or np.any(
            self.joint_limit_high > _URDF_HIGH
        ):
            raise ValueError(
                "joint_limit_low/joint_limit_high must lie within the Marvin "
                f"URDF limits [{_URDF_LOW.tolist()}, {_URDF_HIGH.tolist()}]."
            )
        check_joint_pose("reset_joint_qpos", self.reset_joint_qpos, self)


class TianjiEnv(gym.Env):
    """Tianji Marvin with absolute joint-position actions."""

    TELEOP = ()
    TELEOP_DEFAULT = "none"
    ACTION_WRAPPERS = ()
    TRANSFORMS = ()

    def __init__(
        self,
        config: TianjiEnvConfig,
        worker_info: Optional[WorkerInfo] = None,
        robot_info: "Optional[RobotInfo[TianjiConfig]]" = None,
        env_idx: int = 0,
    ) -> None:
        self._logger = get_logger()
        self.config = config
        if not np.isfinite(config.step_frequency) or config.step_frequency <= 0:
            raise ValueError("step_frequency must be finite and positive.")
        if not np.isfinite(config.camera_max_age) or config.camera_max_age < 0:
            raise ValueError("camera_max_age must be finite and nonnegative.")
        for name in ("reset_duration", "reset_joint_speed"):
            value = getattr(config, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        self.hardware = get_hardware_config(
            TianjiConfig, robot_info, is_dummy=config.is_dummy
        )
        self.robot_info = robot_info
        self.env_idx = env_idx
        self.node_rank = 0
        self.env_worker_rank = 0
        if worker_info is not None:
            self.node_rank = worker_info.cluster_node_rank
            self.env_worker_rank = worker_info.rank

        self._num_steps = 0
        self._joints = np.zeros(_NUM_JOINTS)
        self.robot: Optional[TianjiRobot] = None
        self._cameras: list[BaseCamera] = []
        #: Set once hardware setup succeeds; dummy envs never show frames.
        self.camera_player: Optional[VideoPlayer] = None

        self._init_action_obs_spaces()

        if self.config.is_dummy:
            return

        try:
            self._setup_hardware()
            self._cameras = list(self.robot.parts_of_type(Camera).values())
            if self.config.reset_on_init:
                self.go_to_rest()
            self.camera_player = VideoPlayer(self.config.enable_camera_player)
        except BaseException:
            # The robot may already be connected; don't leak it.
            self.close()
            raise

    # Hardware setup.

    def _setup_hardware(self) -> None:
        """Compose and connect the configured hardware."""
        assert self.env_idx >= 0, "env_idx must be nonnegative."
        hardware = self.hardware
        controller_node_rank = hardware.controller_node_rank
        if controller_node_rank is None:
            controller_node_rank = self.node_rank

        wrist = {
            side: {info.name: info for info in self._camera_infos(side)}
            for side in TIANJI_ARM_SIDES
        }
        self.robot = TianjiRobot.build(
            robot_ip=hardware.robot_ip,
            node_rank=controller_node_rank,
            backend=hardware.backend,
            arm_settings=hardware.arm_settings,
            arm_cameras=wrist,
            cameras={info.name: info for info in self._camera_infos("head")},
            # Cameras are plugged into the env worker's node, wherever the
            # arm controllers run.
            camera_node_rank=self.node_rank,
            env_idx=self.env_idx,
            worker_rank=self.env_worker_rank,
        )
        self.robot.connect()
        # A camera-free view over the arms, borrowed from the robot;
        # commanding through it moves both sides in parallel.
        self._arms = {
            side: self.robot.child(side).child("arm") for side in TIANJI_ARM_SIDES
        }
        self._control_parts = PartGroup(
            **{f"{side}_arm": arm for side, arm in self._arms.items()}
        )

    def _camera_infos(self, slot: str) -> list[CameraInfo]:
        """Declarations for one camera slot: ``left``, ``right``, or ``head``.

        Frames are named ``left_wrist_N``, ``right_wrist_N``, and ``head_N``.
        """
        serials = getattr(self.hardware, f"{slot}_camera_serials") or []
        prefix = "head" if slot == "head" else f"{slot}_wrist"
        camera_type = self.hardware.camera_type or "realsense"
        if slot == "head" and self.hardware.head_camera_type:
            camera_type = self.hardware.head_camera_type
        return [
            CameraInfo(
                name=f"{prefix}_{index + 1}",
                serial_number=serial,
                camera_type=camera_type,
            )
            for index, serial in enumerate(serials)
        ]

    def _init_action_obs_spaces(self) -> None:
        """Build the action and observation spaces."""
        self._joint_limit_low = np.asarray(
            self.config.joint_limit_low, dtype=np.float64
        )
        self._joint_limit_high = np.asarray(
            self.config.joint_limit_high, dtype=np.float64
        )

        self.action_space = gym.spaces.Box(
            self._joint_limit_low.astype(np.float32),
            self._joint_limit_high.astype(np.float32),
        )

        state: dict[str, gym.Space] = {
            "arm_joint_position": gym.spaces.Box(-np.inf, np.inf, shape=(_NUM_JOINTS,)),
        }
        spaces: dict[str, gym.Space] = {"state": gym.spaces.Dict(state)}

        size = self.config.image_size
        frames = {
            info.name: gym.spaces.Box(0, 255, shape=(size, size, 3), dtype=np.uint8)
            for slot in (*TIANJI_ARM_SIDES, "head")
            for info in self._camera_infos(slot)
        }
        # Gymnasium rejects an empty Dict space, so no cameras means no key.
        if frames:
            spaces["frames"] = gym.spaces.Dict(frames)
        self.observation_space = gym.spaces.Dict(spaces)
        self._base_observation_space = copy.deepcopy(self.observation_space)

    # Gymnasium API.

    def action_parts(self) -> tuple[ActionPart, ...]:
        """Per-side joint spans, in action-vector order."""
        return tuple(
            ActionPart(f"{side}.arm", TIANJI_DOF, ActionKind.JOINT_POSITION)
            for side in TIANJI_ARM_SIDES
        )

    def split_action(self, action: np.ndarray) -> dict[str, np.ndarray]:
        """Split an action vector into per-side joint targets, clipped."""
        action = np.clip(
            np.asarray(action, dtype=np.float64).reshape(-1),
            self._joint_limit_low,
            self._joint_limit_high,
        )
        return {
            side: action[index * TIANJI_DOF : (index + 1) * TIANJI_DOF]
            for index, side in enumerate(TIANJI_ARM_SIDES)
        }

    def step(self, action: np.ndarray) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Command both arms, then observe and score."""
        start_time = time.monotonic()
        action = np.asarray(action, dtype=np.float64)
        # Checked before clipping, which would turn a malformed action into a
        # plausible one: clipping maps +/-inf to a bound, and a short action
        # would broadcast.
        if action.shape != self.action_space.shape:
            raise ValueError(
                f"Expected an action of shape {self.action_space.shape}, got "
                f"{action.shape}."
            )
        if not np.all(np.isfinite(action)):
            raise ValueError(f"Expected a finite action, got {action.tolist()}.")
        action = np.clip(action, self.action_space.low, self.action_space.high)

        try:
            if not self.config.is_dummy:
                self._control_parts.send_action(
                    {
                        f"{side}_arm": {"joint_position": target}
                        for side, target in self.split_action(action).items()
                    }
                )
            self._num_steps += 1
            # Pace before reading back, so the observation reflects the
            # commanded motion rather than the pose the arms were leaving.
            elapsed = time.monotonic() - start_time
            time.sleep(max(0.0, (1.0 / self.config.step_frequency) - elapsed))
            observation = self._get_observation()
        except BaseException:
            # The caller never sees this step, so its goals must not run on.
            if not self.config.is_dummy:
                self._stop_arms()
            raise
        reward, terminated, info = self._score(observation)
        truncated = self._num_steps >= self.config.max_num_steps
        return observation, reward, terminated, truncated, info

    def _score(self, observation: dict[str, Any]) -> tuple[float, bool, dict[str, Any]]:
        """Return ``(reward, terminated, info)``; tasks override this.

        A task reports ``info["success"]``, so success is read from the task
        rather than inferred from a (possibly dense) reward.
        """
        return 0.0, False, {"success": False}

    def get_joint_positions(self) -> np.ndarray:
        """Arm joints as ``(2, 7)``, the shape teleop bindings index by arm."""
        return self._joints.reshape(len(TIANJI_ARM_SIDES), TIANJI_DOF).copy()

    @property
    def num_steps(self) -> int:
        """Steps taken in the current episode."""
        return self._num_steps

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Return both arms to their rest configuration."""
        seed_sampled_spaces(seed, self._base_observation_space)
        self._num_steps = 0
        if not self.config.is_dummy:
            self.go_to_rest()
        return self._get_observation(), {}

    def go_to_rest(self) -> None:
        """Move both arms to rest together."""
        rest = np.asarray(self.config.reset_joint_qpos, dtype=float)
        # Both arms reset at once; each blocks until its own arm settles.
        with concurrent.futures.ThreadPoolExecutor(len(TIANJI_ARM_SIDES)) as pool:
            futures = [
                pool.submit(
                    self._arms[side].reset_joint,
                    rest[index * TIANJI_DOF : (index + 1) * TIANJI_DOF],
                    duration=self.config.reset_duration,
                    max_velocity=self.config.reset_joint_speed,
                )
                for index, side in enumerate(TIANJI_ARM_SIDES)
            ]
            failed = False
            interrupted: Optional[BaseException] = None
            pending = set(futures)
            while pending:
                try:
                    done, pending = concurrent.futures.wait(
                        pending,
                        timeout=0.1 if failed else None,
                        return_when=concurrent.futures.FIRST_EXCEPTION,
                    )
                except BaseException as error:
                    # An interrupt here, such as Ctrl-C, stops both arms too.
                    interrupted = interrupted or error
                    done = set()
                    failed = True
                failed = failed or any(f.exception() is not None for f in done)
                if failed:
                    # Repeated until both return: the other arm may send its
                    # goal after an earlier stop.
                    self._stop_arms()
            if interrupted is not None:
                raise interrupted
            for future in futures:
                future.result()

    def _stop_arms(self) -> None:
        """Stop both arms after a command failed on either, so neither moves alone."""
        for side, arm in self._arms.items():
            try:
                arm.stop()
            except Exception:
                self._logger.exception("Failed to stop the Tianji %s arm.", side)

    # Observation.

    def _get_observation(self) -> dict[str, Any]:
        """Return the joint state and any camera frames."""
        if self.config.is_dummy:
            return self._base_observation_space.sample()
        reading = self._control_parts.get_observation()
        self._joints = np.concatenate(
            [
                np.asarray(reading[f"{side}_arm"]["arm_joint_position"], dtype=float)
                for side in TIANJI_ARM_SIDES
            ]
        )
        state: dict[str, np.ndarray] = {
            "arm_joint_position": self._joints.astype(np.float32),
        }
        observation: dict[str, Any] = {"state": state}
        if "frames" in self.observation_space.spaces:
            observation["frames"] = self._get_camera_frames()
        return copy.deepcopy(observation)

    def _crop_frame(self, frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """Centre-crop to a square, then resize to the declared frame size."""
        height, width, _ = frame.shape
        side = min(height, width)
        top = (height - side) // 2
        left = (width - side) // 2
        return cv2.resize(frame[top : top + side, left : left + side], size)

    def _get_camera_frames(self) -> dict[str, np.ndarray]:
        """Read one frame per camera through its bounded recovery policy.

        ``BaseCamera.get_frame`` reopens a stalled camera between attempts;
        once those are exhausted the step fails with an actionable error
        rather than retrying without bound.
        """
        declared = self.observation_space["frames"]
        frames: dict[str, np.ndarray] = {}
        display: dict[str, np.ndarray] = {}
        for camera in self._cameras:
            name = camera.name
            size = declared[name].shape[:2][::-1]
            try:
                raw_frame = camera.get_frame(
                    timeout=_CAMERA_FRAME_TIMEOUT_S,
                    attempts=_CAMERA_REOPEN_ATTEMPTS,
                    max_age=self.config.camera_max_age,
                )
            except queue.Empty as exc:
                raise RuntimeError(
                    f"Camera {name} produced no frame after "
                    f"{_CAMERA_REOPEN_ATTEMPTS} attempts, each followed by a "
                    "reopen."
                ) from exc
            # Camera backends deliver BGR, as the player shows it; policies
            # and datasets expect RGB.
            display[name] = self._crop_frame(raw_frame, size)
            frames[name] = np.ascontiguousarray(display[name][..., ::-1])
        if self.camera_player is not None:
            self.camera_player.put_frame(display)
        return frames

    def close(self) -> None:
        """Release the cameras and disconnect the robot; safe after a failed init."""
        self._cameras = []
        try:
            if self.camera_player is not None:
                player, self.camera_player = self.camera_player, None
                player.stop()
        finally:
            if self.robot is not None:
                robot, self.robot = self.robot, None
                robot.disconnect()
