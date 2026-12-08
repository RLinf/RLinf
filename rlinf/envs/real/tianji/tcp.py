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

"""Dual-arm absolute TCP control through the native Tianji station."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rlinf.envs.real.utils.config import get_hardware_config
from rlinf.robotics.actions import ActionKind, ActionPart
from rlinf.robotics.discovery import RobotInfo
from rlinf.robotics.parts.teleop import TeleopDevice
from rlinf.robotics.parts.tianji.das import GRIPPER_MAX_M
from rlinf.robotics.robots.tianji import TianjiConfig, TianjiRobot

_WRISTS = ("left_wrist_view", "right_wrist_view")
_IMAGE_SHAPE = (240, 320, 3)
_GRIPPERS = slice(6, 14, 7)
_DUMMY_FRONT = [[0.25, 0.20, 0.30, 0, 0, 0], [0.25, -0.20, 0.30, 0, 0, 0]]


def prepare_tianji_action(
    action: np.ndarray, *, allow_gripper_overshoot: bool = False
) -> np.ndarray:
    """Validate one physical target and bound small policy overshoot at the jaw stops."""
    target = np.array(action, dtype=np.float32, copy=True)
    if target.shape != (14,) or not np.isfinite(target).all():
        raise ValueError("Tianji requires 14 finite TCP and gripper targets.")
    apertures = target[_GRIPPERS]
    margin = 0.005 if allow_gripper_overshoot else 0.0
    if np.any(apertures < -margin) or np.any(apertures > GRIPPER_MAX_M + margin):
        raise ValueError(
            f"Tianji gripper targets exceed the allowed range: {apertures} m"
        )
    np.clip(apertures, 0.0, GRIPPER_MAX_M, out=apertures)
    return target


@dataclass
class TianjiTCPEnvConfig:
    """Episode semantics, independent of the station's hardware configuration."""

    is_dummy: bool = True
    manual_episode_control_only: bool = False
    require_collection_start: bool = False
    step_frequency: float = 10.0
    task_description: str = "Control the two Tianji arms in world coordinates."
    allow_gripper_overshoot: bool = False


class TianjiTCPEnv(gym.Env):
    """Actions are world XYZ (m), XYZ Euler (rad), and jaw aperture (m), left then right."""

    TELEOP = ("pico",)
    TELEOP_IN_DUMMY = True

    def action_parts(self) -> tuple[ActionPart, ...]:
        """Declare both world-frame TCP targets and jaw apertures in command order."""
        from rlinf.envs.real.wrappers.teleop.layout import mirrored

        return mirrored(
            (
                ActionPart("arm", 6, ActionKind.CARTESIAN_POSE_RPY),
                ActionPart("end_effector", 1, ActionKind.GRIPPER),
            ),
            ("left", "right"),
        )

    @property
    def teleop_device_types(self) -> dict[str, type[TeleopDevice]]:
        """Select one synchronized two-hand receiver for this station."""
        from .pico import TianjiPico

        return {"pico": TianjiPico}

    def __init__(
        self,
        override_cfg: dict[str, Any],
        worker_info: Any = None,
        robot_info: RobotInfo[TianjiConfig] | None = None,
        env_idx: int = 0,
    ):
        super().__init__()
        self.config = TianjiTCPEnvConfig(**override_cfg)
        self._tracking: tuple[bool, bool] | None = None
        if (
            not np.isfinite(self.config.step_frequency)
            or self.config.step_frequency <= 0
        ):
            raise ValueError("step_frequency must be finite and positive.")
        self.task_description = self.config.task_description
        self._period = 1.0 / self.config.step_frequency
        low = np.full(14, -np.inf, dtype=np.float32)
        high = np.full(14, np.inf, dtype=np.float32)
        low[_GRIPPERS], high[_GRIPPERS] = 0.0, GRIPPER_MAX_M
        self.action_space = spaces.Box(low, high, dtype=np.float32)
        hardware = get_hardware_config(
            TianjiConfig, robot_info, is_dummy=self.config.is_dummy
        )
        self._verify_policy_reset = (
            self.config.require_collection_start and not self.config.is_dummy
        )
        self._acted_since_reset = False
        if self._verify_policy_reset and (
            hardware.collection_start_tcp is None
            or hardware.front_gripper_aperture_m is None
            or hardware.post_front_reset_delay_s < 3.0
        ):
            raise ValueError(
                "Real Tianji policy evaluation requires startup_front_model, collection_start_tcp, "
                "front_gripper_aperture_m and post_front_reset_delay_s >= 3"
            )
        self.robot = None
        self.station = None
        if self.config.is_dummy:
            self._dummy_state = np.full(14, 0.06, dtype=np.float32)
            # The policy's physical homing settings do not move the dummy station.
            self._dummy_front_aperture = (
                None
                if self.config.require_collection_start
                else hardware.front_gripper_aperture_m
            )
            self.return_to_front()
            frame_shapes = dict.fromkeys(_WRISTS, _IMAGE_SHAPE)
        else:
            from rlinf.robotics.parts.tianji.device import TianjiDevice

            self.robot = TianjiRobot.build(hardware)
            self.station = self.robot.child("station", TianjiDevice)
            features = self.station.observation_features
            frame_shapes = {name: features[name]["shape"] for name in _WRISTS}
        self.observation_space = spaces.Dict(
            state=spaces.Dict(
                tcp_gripper_pose=spaces.Box(-np.inf, np.inf, (14,), np.float32)
            ),
            frames=spaces.Dict(
                {
                    name: spaces.Box(0, 255, shape, np.uint8)
                    for name, shape in frame_shapes.items()
                }
            ),
        )
        if self.robot is not None:
            self.robot.connect()

    def episode_wrappers(self, cfg: Mapping[str, Any]) -> tuple[Callable, ...]:
        """Optionally let the handheld buttons delimit demonstrations."""
        options = cfg.get("tianji_episode", {})
        if not options.get("enabled"):
            return ()
        from .pico_episode import TianjiPicoEpisode

        # Older site profiles spell out the standard button mapping.
        for key, button in (
            ("start_button", "X"),
            ("success_button", "X"),
            ("failure_button", None),
            ("return_button", "A"),
        ):
            if key in options and options[key] != button:
                raise ValueError(f"Tianji uses a fixed PICO mapping: {key}={button!r}")
        return (
            partial(TianjiPicoEpisode, max_record_steps=cfg.get("max_episode_steps")),
        )

    def _observation(self, *, collection_start: bool = False) -> dict:
        if self.station is None:
            state = self._dummy_state.copy()
            frames = {name: np.zeros(_IMAGE_SHAPE, dtype=np.uint8) for name in _WRISTS}
        else:
            snapshot = (
                self.station.get_collection_start_observation()
                if collection_start
                else self.station.get_observation()
            )
            state = snapshot["state"]
            frames = {name: snapshot[name] for name in _WRISTS}
        return {"state": {"tcp_gripper_pose": state}, "frames": frames}

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[dict, dict]:
        """Start verified policy episodes at the collection pose, or sample a preview."""
        super().reset(seed=seed)
        if self._verify_policy_reset and self._acted_since_reset:
            self.station.return_to_front()
        obs = self._observation(collection_start=self._verify_policy_reset)
        self._acted_since_reset = False
        return obs, {}

    def return_to_front(self) -> None:
        """Move both arms to the front preset and apply its configured jaw aperture."""
        if self.station is None:
            self._dummy_state.reshape(2, 7)[:, :6] = _DUMMY_FRONT
            if self._dummy_front_aperture is not None:
                self._dummy_state[_GRIPPERS] = self._dummy_front_aperture
        else:
            self.station.return_to_front()

    def get_hold_action(self, fallback_action: Any = None) -> np.ndarray:
        """Hold measured TCPs while preserving each gripper's current command."""
        if self.station is None:
            return self._dummy_state.copy()
        snapshot = self.station.get_observation()
        target = snapshot["state"].copy()
        target[_GRIPPERS] = snapshot["gripper_targets"]
        if not np.isfinite(target).all():
            raise ValueError(
                "Tianji hold requires finite TCP feedback and gripper targets."
            )
        return target

    def get_teleop_context(self) -> dict[str, Any]:
        """Supply one coherent measured hold to the bimanual PICO mapper."""
        return {"hold_action": self.get_hold_action(), "step_period_s": self._period}

    @contextmanager
    def teleop_step_context(self, info: Mapping[str, Any]) -> Iterator[None]:
        """Select which physical arms follow Cartesian targets during this PICO step."""
        previous = self._tracking
        self._tracking = info["arm_tracking"]
        try:
            yield
        finally:
            self._tracking = previous

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        """Apply one absolute target and return feedback sampled after that control interval."""
        target = prepare_tianji_action(
            action,
            allow_gripper_overshoot=self.config.allow_gripper_overshoot
            and self._tracking is None,
        )
        info = {}
        if self.station is None:
            self._dummy_state = target.copy()
            accepted = target
        else:
            deadline = time.monotonic() + self._period
            command = {"arms": target}
            if self._tracking is not None:
                command["tracking"] = self._tracking
            self._acted_since_reset = True
            reply = self.station.send_action(command)
            accepted = reply["arms"]
            if reply.get("ik_rejections"):
                info["ik_rejections"] = reply["ik_rejections"]
            time.sleep(max(0.0, deadline - time.monotonic()))
        info["accepted_action"] = accepted
        if self._tracking is not None:
            info["intervene_action"] = accepted.copy()
        return self._observation(), 0.0, False, False, info

    def close(self) -> None:
        """Release the native station owned by this environment."""
        if self.robot is not None:
            self.robot.disconnect()
        super().close()
