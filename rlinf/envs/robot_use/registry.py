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

"""Built-in Robot-Use environment manifest table discovered by :class:`EnvRegistry`.

Kept strictly free of simulator, ``torch``, and ``ray`` imports so
``EnvRegistry.get()`` and ``EnvRegistry.list_envs()`` stay lightweight.
"""

from __future__ import annotations

from rlinf.envs.install.manifest import EnvManifest, ResourceSpec

ROBOT_USE_ENV_MANIFESTS: dict[str, EnvManifest] = {
    "robot_use_libero": EnvManifest(
        name="robot_use_libero",
        mode="session",
        sandbox="venv",
        loader="rlinf.envs.robot_use.libero.env:LiberoRobotUseEnv",
        verify_import="libero",
        resources=ResourceSpec(cpu=2.0, memory_mb=4096),
    ),
    "robot_use_robodojo": EnvManifest(
        name="robot_use_robodojo",
        mode="session",
        sandbox="venv",
        loader="rlinf.envs.robot_use.robodojo.env:RoboDojoRobotUseEnv",
        verify_import="robodojo_runtime",
        resources=ResourceSpec(cpu=4.0, memory_mb=16384, gpu=1),
    ),
}

__all__ = [
    "ROBOT_USE_ENV_MANIFESTS",
    "get_robot_use_manifest",
    "list_robot_use_envs",
]


def get_robot_use_manifest(name: str) -> EnvManifest | None:
    """Return the built-in :class:`EnvManifest` for a Robot-Use env name, or ``None``."""
    return ROBOT_USE_ENV_MANIFESTS.get(name)


def list_robot_use_envs() -> tuple[str, ...]:
    """Return sorted names of all built-in Robot-Use environments."""
    return tuple(sorted(ROBOT_USE_ENV_MANIFESTS))
