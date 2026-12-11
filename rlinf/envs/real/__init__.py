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

"""Real-world robot environments, tasks, and wrapper integration.

Reaching :class:`RealWorldEnv` imports every robot package, which is what
registers their Gymnasium tasks. That is deferred until it is asked for,
because those packages pull in optional robotics and vision dependencies.

Environment classes live in the package for the robot they drive --
``rlinf.envs.real.so101.SO101ReachEnv`` and its siblings -- and importing one
registers that robot's tasks on its own.
"""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .env import RealWorldEnv

__all__ = ["RealWorldEnv", "load_tasks"]

#: Robot packages whose import registers their Gymnasium tasks.
_ROBOT_PACKAGES = (
    ".arx5",
    ".dosw1",
    ".franka",
    ".gim_arm",
    ".lekiwi",
    ".piper",
    ".r2",
    ".so101",
    ".ur5e",
    ".xsquare",
    ".yam",
)

_loaded = False
_setup_done = False


def load_tasks(*, setup: bool = True) -> None:
    """Register tasks, optionally running node-level hardware setup."""
    global _loaded, _setup_done
    if not _loaded:
        for module in _ROBOT_PACKAGES:
            importlib.import_module(module, __name__)
        _loaded = True
    if setup and not _setup_done:
        env_module = importlib.import_module(".env", __name__)
        env_module.RealWorldEnv.realworld_setup()
        _setup_done = True


def __getattr__(name: str) -> Any:
    """Load the real-world envs the first time ``RealWorldEnv`` is used."""
    if name != "RealWorldEnv":
        raise AttributeError(name)
    load_tasks()
    value = importlib.import_module(".env", __name__).RealWorldEnv
    globals()[name] = value
    return value
