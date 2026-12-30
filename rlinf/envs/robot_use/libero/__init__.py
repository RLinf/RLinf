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

"""LIBERO Robot-Use environment registration (lazy, pure-stdlib import)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from rlinf.envs.manifest import ResourceSpec
from rlinf.envs.registry import register_env

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from rlinf.envs.robot_use.libero.env import LiberoRobotUseEnv


@register_env(
    "robot_use_libero",
    batched=False,
    lazy=True,
    sandbox="process",
    verify_import="libero",
    resources=ResourceSpec(cpu=2.0, memory_mb=4096),
)
def load_robot_use_libero(_env_cfg: Any = None) -> type[Any]:
    """Lazily import :class:`LiberoRobotUseEnv` after applying OpenGL render defaults."""
    from rlinf.envs.process import ProcessConfig

    ProcessConfig.apply_software_render_env("opengl")
    try:
        from rlinf.envs.sim.libero.utils import ensure_libero_config_before_import

        ensure_libero_config_before_import()
    except ImportError:
        pass
    except OSError as exc:
        logger.warning("Failed to pre-initialize LIBERO config before import: %s", exc)
    from rlinf.envs.robot_use.libero.env import LiberoRobotUseEnv

    return LiberoRobotUseEnv


def __getattr__(name: str) -> Any:
    if name == "LiberoRobotUseEnv":
        value = load_robot_use_libero()
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["LiberoRobotUseEnv", "load_robot_use_libero"]
