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

"""Robot-Use environments hosted by RLinf's unified ``EnvServer``."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from .base import ACTION_TOOLS, QUERY_TOOLS, RobotUseEnv, cfg_get, to_plain_dict
from .geometry import (
    crop_zoom_region,
    infer_gripper_status,
    matrix_to_rpy,
    rpy_to_matrix,
)
from .overlay import draw_coord_ruler, encode_rgb_to_png_b64
from .registry import (
    ROBOT_USE_ENV_MANIFESTS,
    get_robot_use_manifest,
    list_robot_use_envs,
)

if TYPE_CHECKING:
    from .libero.env import LiberoEpisodeBackend, LiberoRobotUseEnv
    from .robodojo.env import RoboDojoRobotUseEnv

_LAZY_EXPORTS: dict[str, str] = {
    "LiberoEpisodeBackend": ".libero.env",
    "LiberoRobotUseEnv": ".libero.env",
    "RoboDojoRobotUseEnv": ".robodojo.env",
}

__all__ = [
    "ACTION_TOOLS",
    "QUERY_TOOLS",
    "ROBOT_USE_ENV_MANIFESTS",
    "LiberoEpisodeBackend",
    "LiberoRobotUseEnv",
    "RoboDojoRobotUseEnv",
    "RobotUseEnv",
    "cfg_get",
    "crop_zoom_region",
    "draw_coord_ruler",
    "encode_rgb_to_png_b64",
    "get_robot_use_manifest",
    "infer_gripper_status",
    "list_robot_use_envs",
    "matrix_to_rpy",
    "rpy_to_matrix",
    "to_plain_dict",
]


def __getattr__(name: str) -> Any:
    """Resolve simulator-specific Robot-Use env classes lazily."""
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(mod_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
