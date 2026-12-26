# Copyright 2025 The RLinf Authors.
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

"""FrankaSim environment registration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rlinf.envs.registry import register_env

if TYPE_CHECKING:
    from franka_sim.mujoco_gym_env import GymRenderingSpec, MujocoGymEnv

    from .frankasim_env import FrankaSimEnv


@register_env("frankasim", batched=True, lazy=True)
def load_frankasim(_env_cfg: Any = None) -> type[Any]:
    """Lazily import :class:`FrankaSimEnv`."""
    from rlinf.envs.process import ProcessConfig

    ProcessConfig.apply_software_render_env("opengl")
    from rlinf.envs.sim.frankasim.frankasim_env import FrankaSimEnv

    return FrankaSimEnv


def __getattr__(name: str) -> Any:
    if name == "FrankaSimEnv":
        value = load_frankasim()
    elif name in ("GymRenderingSpec", "MujocoGymEnv"):
        from franka_sim import mujoco_gym_env

        value = getattr(mujoco_gym_env, name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


__all__ = ["FrankaSimEnv", "GymRenderingSpec", "MujocoGymEnv", "load_frankasim"]
