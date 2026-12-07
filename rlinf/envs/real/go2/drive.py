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

"""Registered Go2 high-level drive task."""

from typing import Any, Mapping

import gymnasium as gym

from rlinf.envs.real.wrappers import build_stack
from rlinf.envs.real.wrappers.teleop.config import resolve_teleop_devices
from rlinf.robotics import Go2Config, RobotInfo
from rlinf.robotics.actions import ActionKind, ActionPart
from rlinf.scheduler import WorkerInfo

from .base import Go2Env, Go2EnvConfig


class Go2DriveEnv(Go2Env):
    """Exercise state reception and body velocity commands without training."""

    TELEOP = ("go2_handset",)

    @staticmethod
    def action_parts() -> tuple[ActionPart, ...]:
        """Describe the planar Go2 velocity action."""
        return (ActionPart("base", 3, ActionKind.BASE_VELOCITY),)

    @classmethod
    def _validate_episode_config(
        cls, override_cfg: Mapping[str, Any], env_cfg: Mapping[str, Any]
    ) -> None:
        """Validate teleoperation and preserve the drive stop boundary."""
        mode = env_cfg.get("keyboard_reward_wrapper")
        if not override_cfg.get("is_dummy") and mode in (
            "single_stage",
            "multi_stage",
            "start_end",
            "eval_control",
        ):
            raise ValueError(
                f"Go2 keyboard_reward_wrapper={mode!r} overrides the drive episode "
                "boundary. Use max_num_steps to end the episode and request a stop."
            )
        outer = env_cfg.get("max_episode_steps")
        inner = override_cfg.get("max_num_steps", Go2EnvConfig.max_num_steps)
        if outer is not None and isinstance(inner, int) and outer < inner:
            raise ValueError(
                f"Go2 max_episode_steps={outer} ends before the stop at "
                f"max_num_steps={inner}. Set max_episode_steps to null or at "
                "least max_num_steps."
            )
        devices = resolve_teleop_devices(
            env_cfg, supported=cls.TELEOP, default=cls.TELEOP_DEFAULT
        )
        if (
            devices
            and not override_cfg.get("is_dummy", False)
            and override_cfg.get("handset_control_confirmed") is not True
        ):
            raise ValueError(
                "Confirm exclusive SDK control, centered sticks and an independent "
                "stop on site before setting env.eval.override_cfg.handset_control_confirmed=true."
            )

    def __init__(
        self,
        override_cfg: dict[str, Any],
        worker_info: WorkerInfo | None = None,
        robot_info: RobotInfo[Go2Config] | None = None,
        env_idx: int = 0,
        env_cfg: Mapping[str, Any] | None = None,
    ) -> None:
        if env_cfg is not None:
            self._validate_episode_config(override_cfg, env_cfg)
        super().__init__(Go2EnvConfig(**override_cfg), worker_info, robot_info, env_idx)

    @property
    def task_description(self) -> str:
        """Return the task name used by language-conditioned policies."""
        return "drive the Go2 mobile base"


class Go2DriveWrappers(gym.Wrapper, gym.utils.RecordConstructorArgs):
    """Apply drive controls after Gymnasium has installed the caller's time limit."""

    def __init__(self, env: gym.Env) -> None:
        gym.utils.RecordConstructorArgs.__init__(self)
        drive = env.unwrapped
        if isinstance(env, gym.wrappers.TimeLimit):
            drive.episode_limit = min(drive.episode_limit, env.spec.max_episode_steps)
        super().__init__(build_stack(env, drive.spec.kwargs.get("env_cfg") or {}))
