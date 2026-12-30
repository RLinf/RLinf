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

"""RoboDojo Robot-Use environment registration (lazy, pure-stdlib import)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rlinf.envs.manifest import ResourceSpec
from rlinf.envs.registry import register_env

if TYPE_CHECKING:
    from rlinf.envs.robot_use.robodojo.env import RoboDojoRobotUseEnv


@register_env(
    "robot_use_robodojo",
    batched=False,
    lazy=True,
    sandbox=None,
    verify_import="robodojo_runtime",
    resources=ResourceSpec(cpu=4.0, memory_mb=16384),
)
def load_robot_use_robodojo(_env_cfg: Any = None) -> type[Any]:
    """Return a server-scoped :class:`RoboDojoRobotUseEnv` subclass sharing one cohort pool."""
    from rlinf.envs.robot_use.robodojo.env import make_scoped_robodojo_env_cls

    return make_scoped_robodojo_env_cls()


def __getattr__(name: str) -> Any:
    if name == "RoboDojoRobotUseEnv":
        from rlinf.envs.robot_use.robodojo.env import RoboDojoRobotUseEnv

        globals()[name] = RoboDojoRobotUseEnv
        return RoboDojoRobotUseEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["RoboDojoRobotUseEnv", "load_robot_use_robodojo"]
