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

"""RoboDojo Robot-Use environment package.

Submodule exports are loaded lazily via ``__getattr__`` so running
``python -m rlinf.envs.robot_use.robodojo.process`` does not pre-import the
worker module before ``runpy`` executes it.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ROBODOJO_ARMS": ("rlinf.envs.robot_use.robodojo.tools", "ROBODOJO_ARMS"),
    "ROBODOJO_CAMERAS": ("rlinf.envs.robot_use.robodojo.tools", "ROBODOJO_CAMERAS"),
    "ROBODOJO_SCHEMA": ("rlinf.envs.robot_use.robodojo.tools", "ROBODOJO_SCHEMA"),
    "CohortProcessError": (
        "rlinf.envs.robot_use.robodojo.process",
        "CohortProcessError",
    ),
    "RoboDojoCohortProcess": (
        "rlinf.envs.robot_use.robodojo.process",
        "RoboDojoCohortProcess",
    ),
    "RoboDojoGroupCohortPool": (
        "rlinf.envs.robot_use.robodojo.cohort_pool",
        "RoboDojoGroupCohortPool",
    ),
    "RoboDojoRobotUseEnv": (
        "rlinf.envs.robot_use.robodojo.env",
        "RoboDojoRobotUseEnv",
    ),
    "SubprocessCohortClient": (
        "rlinf.envs.robot_use.robodojo.process",
        "SubprocessCohortClient",
    ),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(import_module(mod_name), attr_name)
    globals()[name] = value
    return value
