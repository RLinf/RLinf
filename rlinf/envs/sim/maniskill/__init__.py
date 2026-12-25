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

"""ManiSkill environment registration and deferred task discovery."""

from __future__ import annotations

import importlib
import pathlib
import pkgutil
from typing import Any

from rlinf.envs.env import EnvConfigPolicy
from rlinf.envs.registry import register_env

_TASKS_IMPORTED = False


def import_all_tasks() -> None:
    """Register all custom ManiSkill tasks (idempotent)."""
    global _TASKS_IMPORTED
    if _TASKS_IMPORTED:
        return
    package_name = __name__ + ".tasks"
    package_path = pathlib.Path(__file__).parent / "tasks"
    for _, module_name, _ in pkgutil.iter_modules([str(package_path)]):
        importlib.import_module(f"{package_name}.{module_name}")
    try:
        importlib.import_module("mani_skill_gs")
    except (ModuleNotFoundError, ImportError):
        pass
    _TASKS_IMPORTED = True


def configure_maniskill_env(
    env_cfg: Any,
    *,
    env_path: str,
    mode: str,
    policy_setup: str | None,
    strict: bool,
) -> None:
    """Derive ManiSkill eval reconfigure flag and robot control_mode."""
    del env_path
    from rlinf.config import resolve_robot_control_mode

    if isinstance(env_cfg, dict):
        if mode == "eval" and "use_fixed_reset_state_ids" in env_cfg:
            env_cfg.setdefault(
                "_reconfigure_on_full_reset", env_cfg["use_fixed_reset_state_ids"]
            )
        init_params = env_cfg.get("init_params")
        if not isinstance(init_params, dict):
            return
        if init_params.get("control_mode") not in (None, "None", ""):
            return
        if not policy_setup:
            init_params["control_mode"] = None
            return
        init_params["control_mode"] = resolve_robot_control_mode(policy_setup)
        return

    from omegaconf import open_dict

    if mode == "eval":
        with open_dict(env_cfg):
            env_cfg._reconfigure_on_full_reset = env_cfg.use_fixed_reset_state_ids
    if strict and policy_setup is not None:
        env_cfg.init_params.control_mode = resolve_robot_control_mode(policy_setup)


@register_env(
    "maniskill",
    batched=True,
    lazy=True,
    config_policy=EnvConfigPolicy(
        validate=configure_maniskill_env,
        skip_intermediate_renders_default=True,
    ),
)
def load_maniskill(_env_cfg: Any = None) -> type[Any]:
    """Lazily import :class:`ManiskillEnv` and register custom ManiSkill tasks."""
    from rlinf.envs.process import ProcessConfig

    ProcessConfig.apply_software_render_env("vulkan")
    import_all_tasks()
    from rlinf.envs.sim.maniskill.maniskill_env import ManiskillEnv

    return ManiskillEnv


@register_env(
    "maniskill_rlt",
    batched=True,
    lazy=True,
    config_policy=EnvConfigPolicy(supports_offload=False),
)
def load_maniskill_rlt(_env_cfg: Any = None) -> type[Any]:
    """Lazily import :class:`ManiskillRLTEnv` and register custom ManiSkill tasks."""
    from rlinf.envs.process import ProcessConfig

    ProcessConfig.apply_software_render_env("vulkan")
    import_all_tasks()
    from rlinf.envs.sim.maniskill.maniskill_rlt_env import ManiskillRLTEnv

    return ManiskillRLTEnv


__all__ = [
    "configure_maniskill_env",
    "import_all_tasks",
    "load_maniskill",
    "load_maniskill_rlt",
]
