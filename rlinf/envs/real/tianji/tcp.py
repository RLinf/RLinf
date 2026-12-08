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

import logging
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Any

import gymnasium as gym
import numpy as np

from rlinf.envs.real.utils.config import get_hardware_config
from rlinf.robotics.actions import ActionKind, ActionPart
from rlinf.robotics.discovery import RobotInfo
from rlinf.robotics.parts.teleop import TeleopDevice
from rlinf.robotics.robots.tianji import TianjiConfig, TianjiRobot

_WRISTS = ("left_wrist_view", "right_wrist_view")
_IMAGE_SHAPE = (240, 320, 3)
_GRIPPERS = [6, 13]
_MAX_APERTURE_M = 0.150
_POLICY_GRIPPER_MARGIN_M = 0.005
_LOG = logging.getLogger(__name__)


def prepare_tianji_action(
    action: np.ndarray, *, allow_gripper_overshoot: bool = False
) -> np.ndarray:
    """Validate one physical target and bound small policy overshoot at the jaw stops."""
    target = np.asarray(action, dtype=np.float32)
    if target.shape != (14,):
        raise ValueError(f"Tianji action requires shape (14,), got {target.shape}.")
    invalid = np.flatnonzero(~np.isfinite(target))
    if invalid.size:
        raise ValueError(
            f"Tianji action has non-finite values at indices {invalid.tolist()}: "
            f"{target[invalid].tolist()}."
        )
    apertures = target[_GRIPPERS]
    margin = _POLICY_GRIPPER_MARGIN_M if allow_gripper_overshoot else 0.0
    if np.any(apertures < -margin) or np.any(apertures > _MAX_APERTURE_M + margin):
        raise ValueError(
            f"Tianji gripper aperture outside [0, {_MAX_APERTURE_M:.3f}] m "
            f"(allowed overshoot {margin:.3f} m): left={apertures[0]:.8g} m, "
            f"right={apertures[1]:.8g} m."
        )
    if np.any(apertures < 0.0) or np.any(apertures > _MAX_APERTURE_M):
        target = target.copy()
        target[_GRIPPERS] = np.clip(apertures, 0.0, _MAX_APERTURE_M)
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
    TELEOP_DEFAULT = "none"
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
        self._logged_gripper_clip = False
        self._tracking: tuple[bool, bool] | None = None
        if (
            not np.isfinite(self.config.step_frequency)
            or self.config.step_frequency <= 0
        ):
            raise ValueError("step_frequency must be finite and positive.")
        self.task_description = self.config.task_description
        low = np.full(14, -np.inf, dtype=np.float32)
        high = np.full(14, np.inf, dtype=np.float32)
        low[_GRIPPERS], high[_GRIPPERS] = 0.0, _MAX_APERTURE_M
        self.action_space = gym.spaces.Box(low, high, dtype=np.float32)
        hardware = get_hardware_config(
            TianjiConfig, robot_info, is_dummy=self.config.is_dummy
        )
        self._verify_policy_reset = (
            self.config.require_collection_start and not self.config.is_dummy
        )
        self._acted_since_reset = False
        if self._verify_policy_reset and (
            not hardware.startup_front_model
            or hardware.collection_start_tcp is None
            or hardware.front_gripper_aperture_m is None
            or not np.isfinite(hardware.post_front_reset_delay_s)
            or hardware.post_front_reset_delay_s < 3.0
        ):
            raise ValueError(
                "Real Tianji policy evaluation requires startup_front_model, collection_start_tcp, "
                "front_gripper_aperture_m and post_front_reset_delay_s >= 3"
            )
        self.robot = None
        self.station = None
        if self.config.is_dummy:
            self._dummy_state = np.array(
                [0.25, 0.20, 0.30, 0, 0, 0, 0.06, 0.25, -0.20, 0.30, 0, 0, 0, 0.06],
                dtype=np.float32,
            )
            # The policy's physical homing settings do not move the dummy station.
            self._dummy_front_aperture = (
                None
                if self.config.require_collection_start
                else hardware.front_gripper_aperture_m
            )
            if self._dummy_front_aperture is not None:
                self._dummy_state[_GRIPPERS] = self._dummy_front_aperture
            self._dummy_front_pose = self._dummy_state.reshape(2, 7)[:, :6].copy()
        else:
            from rlinf.robotics.parts.tianji.device import TianjiDevice

            self.robot = TianjiRobot.build(hardware)
            self.station = self.robot.child("station", TianjiDevice)
        frame_shapes = (
            dict.fromkeys(_WRISTS, _IMAGE_SHAPE)
            if self.station is None
            else {
                name: self.station.observation_features[name]["shape"]
                for name in _WRISTS
            }
        )
        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Dict(
                    {
                        "tcp_gripper_pose": gym.spaces.Box(
                            -np.inf, np.inf, (14,), np.float32
                        )
                    }
                ),
                "frames": gym.spaces.Dict(
                    {
                        name: gym.spaces.Box(0, 255, frame_shapes[name], np.uint8)
                        for name in _WRISTS
                    }
                ),
            }
        )
        if self.robot is not None:
            self.robot.connect()

    def episode_wrappers(self, cfg: Mapping[str, Any]) -> tuple[Callable, ...]:
        """Optionally let the handheld buttons delimit demonstrations."""
        options = dict(cfg.get("tianji_episode", {}))
        if not options.pop("enabled", False):
            return ()
        from rlinf.envs.real.wrappers.teleop.config import resolve_teleop_devices

        if not resolve_teleop_devices(cfg, supported=self.TELEOP):
            raise ValueError("Tianji PICO episode control requires teleop: pico.")
        from .pico_episode import TianjiPicoEpisode

        return (
            partial(
                TianjiPicoEpisode,
                max_record_steps=cfg.get("max_episode_steps"),
                **options,
            ),
        )

    def _snapshot(self) -> dict:
        if self.station is not None:
            return self.station.get_observation()
        return {
            "state": self._dummy_state.copy(),
            "joint_state": np.zeros(14, dtype=np.float32),
            "gripper_targets": self._dummy_state[_GRIPPERS],
            **{name: np.zeros(_IMAGE_SHAPE, dtype=np.uint8) for name in _WRISTS},
        }

    @staticmethod
    def _unpack(snapshot: dict) -> tuple[dict, dict]:
        obs = {
            "state": {"tcp_gripper_pose": snapshot["state"]},
            "frames": {name: snapshot[name] for name in _WRISTS},
        }
        info = {key: snapshot[key] for key in ("joint_state", "gripper_targets")}
        return obs, info

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[dict, dict]:
        """Start verified policy episodes at the collection pose, or sample a preview."""
        super().reset(seed=seed)
        self._logged_gripper_clip = False
        if self._verify_policy_reset:
            if self._acted_since_reset:
                self.station.return_to_front()
            snapshot = self.station.get_collection_start_observation()
            self._acted_since_reset = False
            return self._unpack(snapshot)
        return self._unpack(self._snapshot())

    def return_to_front(self) -> None:
        """Move both arms to the front preset and apply its configured jaw aperture."""
        if self.station is None:
            self._dummy_state.reshape(2, 7)[:, :6] = self._dummy_front_pose
            if self._dummy_front_aperture is not None:
                self._dummy_state[_GRIPPERS] = self._dummy_front_aperture
        else:
            self.station.return_to_front()

    def get_hold_action(self, fallback_action: Any = None) -> np.ndarray:
        """Hold measured TCPs while preserving each gripper's current command."""
        snapshot = self._snapshot()
        target = np.array(snapshot["state"], dtype=np.float32, copy=True)
        target[_GRIPPERS] = snapshot["gripper_targets"]
        if not np.isfinite(target).all():
            raise ValueError(
                "Tianji hold requires finite TCP feedback and gripper targets."
            )
        return target

    def get_teleop_context(self) -> dict[str, Any]:
        """Supply one coherent measured hold to the bimanual PICO mapper."""
        return {
            "hold_action": self.get_hold_action(),
            "step_period_s": 1.0 / self.config.step_frequency,
        }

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
        requested = np.asarray(action, dtype=np.float32)
        target = prepare_tianji_action(
            requested,
            allow_gripper_overshoot=(
                self.config.allow_gripper_overshoot and self._tracking is None
            ),
        )
        requested_grippers = requested[_GRIPPERS]
        clipped = np.any(target[_GRIPPERS] != requested_grippers)
        if clipped and not self._logged_gripper_clip:
            _LOG.info(
                "Tianji bounded policy gripper targets (left/right, mm): %s -> %s",
                requested_grippers * 1000,
                target[_GRIPPERS] * 1000,
            )
            self._logged_gripper_clip = True
        start = time.monotonic()
        rejects = {}
        if self.station is None:
            accepted = target.copy()
            self._dummy_state = accepted.copy()
        else:
            command: dict[str, Any] = {"arms": target}
            if self._tracking is not None:
                command["tracking"] = self._tracking
            if self._verify_policy_reset:
                self._acted_since_reset = True
            reply = self.station.send_action(command)
            accepted = reply["arms"]
            rejects = reply.get("ik_rejections", {})
            time.sleep(
                max(0.0, 1.0 / self.config.step_frequency - (time.monotonic() - start))
            )
        obs, info = self._unpack(self._snapshot())
        info["accepted_action"] = accepted
        if self._tracking is not None:
            info["intervene_action"] = accepted.copy()
        if clipped:
            info["requested_gripper_apertures"] = requested_grippers
        if rejects:
            info["ik_rejections"] = rejects
        return obs, 0.0, False, False, info

    def close(self) -> None:
        """Release the native station owned by this environment."""
        if self.robot is not None:
            self.robot.disconnect()
        super().close()
