# Copyright 2025 The RLinf Authors.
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

"""IsaacLab environment registration and lazy task registry."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rlinf.envs.registry import register_env

if TYPE_CHECKING:
    REGISTER_ISAACLAB_ENVS: dict[str, type[Any]]


def _get_registered_tasks() -> dict[str, type[Any]]:
    from .tasks.go2 import FLAT, ROUGH, STAIRS, Go2IsaacLabEnv
    from .tasks.stack_cube import IsaaclabStackCubeEnv

    return {
        FLAT: Go2IsaacLabEnv,
        ROUGH: Go2IsaacLabEnv,
        STAIRS: Go2IsaacLabEnv,
        "Isaac-Stack-Cube-Franka-IK-Rel-Visuomotor-Rewarded-v0": IsaaclabStackCubeEnv,
    }


@register_env("isaaclab", batched=True, lazy=True, sandbox="process")
def load_isaaclab(env_cfg: Any = None) -> type[Any]:
    """Resolve an IsaacLab task class from ``env_cfg.init_params.id``."""
    tasks = __getattr__("REGISTER_ISAACLAB_ENVS")
    from rlinf.envs.serving.inspector import _EnvInspector

    if env_cfg is None:
        raise ValueError(
            "env_cfg is required for isaaclab environment type. "
            "Please provide env_cfg.init_params.id to select the task."
        )
    init_params = _EnvInspector.cfg_get(env_cfg, "init_params")
    task_id = _EnvInspector.cfg_get(init_params, "id")
    if not task_id:
        raise ValueError(
            "env_cfg.init_params.id is required for isaaclab environment type."
        )
    assert task_id in tasks, (
        f"Task type {task_id} has not been registered! "
        f"Available tasks: {list(tasks.keys())}"
    )
    return tasks[task_id]


def __getattr__(name: str) -> Any:
    if name == "REGISTER_ISAACLAB_ENVS":
        value = _get_registered_tasks()
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["REGISTER_ISAACLAB_ENVS", "load_isaaclab"]
