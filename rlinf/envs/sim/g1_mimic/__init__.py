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

"""Unitree G1 motion tracking for SuperMimic on MuJoCo Warp (mjlab).

Reference motion, kinematics, reward, and the simulator adapter.
Submodules are imported explicitly so mjlab loads only with the simulator.
"""

from __future__ import annotations

from typing import Any

from rlinf.envs.env import EnvMode
from rlinf.envs.registry import register_env


@register_env("g1_mimic", mode=EnvMode.VECTOR, lazy=True)
def load_g1_mimic(env_cfg: Any = None) -> type[Any]:
    """Resolve training or evaluation G1Mimic environment class."""
    if env_cfg is not None and env_cfg.get("eval_tasks", None):
        from rlinf.envs.sim.g1_mimic.g1_mimic_eval_env import G1MimicEvalEnv

        return G1MimicEvalEnv
    from rlinf.envs.sim.g1_mimic.g1_mimic_env import G1MimicEnv

    return G1MimicEnv


__all__ = ["load_g1_mimic"]
