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

"""Robot-Use session environments (LIBERO, RoboDojo, and future embodiments).

All subpackages are auto-discovered into :class:`~rlinf.envs.registry.EnvRegistry`
using pure stdlib metadata so importing this package never loads ``numpy``,
``torch``, ``ray``, or simulator runtimes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rlinf.envs.registry import EnvRegistry

from .base import ACTION_TOOLS, QUERY_TOOLS, RobotUseEnv, cfg_get, to_plain_dict

if TYPE_CHECKING:
    from rlinf.envs.robot_use.geometry import (
        crop_zoom_region,
        infer_gripper_status,
        matrix_to_rpy,
        rpy_to_matrix,
    )
    from rlinf.envs.robot_use.libero.env import LiberoRobotUseEnv
    from rlinf.envs.robot_use.overlay import draw_coord_ruler, encode_rgb_to_png_b64
    from rlinf.envs.robot_use.robodojo.env import RoboDojoRobotUseEnv

EnvRegistry.discover_subpackages(__path__, __name__)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "LiberoRobotUseEnv": ("rlinf.envs.robot_use.libero.env", "LiberoRobotUseEnv"),
    "RoboDojoRobotUseEnv": (
        "rlinf.envs.robot_use.robodojo.env",
        "RoboDojoRobotUseEnv",
    ),
    "crop_zoom_region": ("rlinf.envs.robot_use.geometry", "crop_zoom_region"),
    "draw_coord_ruler": ("rlinf.envs.robot_use.overlay", "draw_coord_ruler"),
    "encode_rgb_to_png_b64": ("rlinf.envs.robot_use.overlay", "encode_rgb_to_png_b64"),
    "infer_gripper_status": ("rlinf.envs.robot_use.geometry", "infer_gripper_status"),
    "matrix_to_rpy": ("rlinf.envs.robot_use.geometry", "matrix_to_rpy"),
    "rpy_to_matrix": ("rlinf.envs.robot_use.geometry", "rpy_to_matrix"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        import importlib

        mod_name, attr_name = target
        value = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ACTION_TOOLS",
    "QUERY_TOOLS",
    "LiberoRobotUseEnv",
    "RoboDojoRobotUseEnv",
    "RobotUseEnv",
    "cfg_get",
    "crop_zoom_region",
    "draw_coord_ruler",
    "encode_rgb_to_png_b64",
    "infer_gripper_status",
    "matrix_to_rpy",
    "rpy_to_matrix",
    "to_plain_dict",
]
