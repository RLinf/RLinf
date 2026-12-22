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

"""RoboLab environment registration."""

from __future__ import annotations

from typing import Any

from rlinf.envs.env import EnvConfigPolicy, EnvMode
from rlinf.envs.registry import register_env


@register_env(
    "robolab",
    mode=EnvMode.VECTOR,
    lazy=True,
    config_policy=EnvConfigPolicy(supports_offload=False),
)
def load_robolab(_env_cfg: Any = None) -> type[Any]:
    """Lazily import :class:`RoboLabEnv`."""
    from rlinf.envs.sim.robolab.robolab_env import RoboLabEnv

    return RoboLabEnv


__all__ = ["load_robolab"]
