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

"""MuJoCo Warp environment registration."""

from __future__ import annotations

from typing import Any

from rlinf.envs.env import EnvMode
from rlinf.envs.registry import register_env


@register_env("mujoco_warp", mode=EnvMode.VECTOR, lazy=True)
def load_mujoco_warp(_env_cfg: Any = None) -> type[Any]:
    """Lazily import :class:`MujocoWarpEnv`."""
    from rlinf.envs.sim.mujoco_warp.mujoco_warp_env import MujocoWarpEnv

    return MujocoWarpEnv


__all__ = ["load_mujoco_warp"]
