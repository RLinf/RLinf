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

"""Built-in environment manifests, lazy class resolvers, and config hooks."""

from __future__ import annotations

import warnings
from enum import Enum
from typing import Any

from .install.manifest import EnvManifest, ResourceSpec


def resolve_env_alias(name: object, *, warn: bool = True) -> str:
    """Resolve retired environment spellings to canonical registry names."""
    raw = name.value if isinstance(name, Enum) else str(name)
    if raw == "realworld":
        if warn:
            warnings.warn(
                "env_type 'realworld' is retired. Use 'real'.",
                DeprecationWarning,
                stacklevel=3,
            )
        return "real"

    from rlinf.envs.sim.world_model.registry import get_backend_name

    backend = get_backend_name(raw)
    if backend is not None:
        if warn:
            warnings.warn(
                f"env_type {raw!r} is retired. Use 'world_model' with backend: {backend}.",
                DeprecationWarning,
                stacklevel=3,
            )
        return "world_model"
    return raw


def _resolve_maniskill_cls(env_cfg: Any = None) -> type[Any]:
    if env_cfg is not None and env_cfg.get("enable_offload", False):
        from rlinf.envs.sim.maniskill.maniskill_offload_env import ManiskillOffloadEnv

        return ManiskillOffloadEnv
    from rlinf.envs.sim.maniskill.maniskill_env import ManiskillEnv

    return ManiskillEnv


def _resolve_isaaclab_cls(env_cfg: Any = None) -> type[Any]:
    from rlinf.envs.sim.isaaclab import REGISTER_ISAACLAB_ENVS

    if env_cfg is None:
        raise ValueError(
            "env_cfg is required for isaaclab environment type. "
            "Please provide env_cfg.init_params.id to select the task."
        )
    task_id = env_cfg.init_params.id
    assert task_id in REGISTER_ISAACLAB_ENVS, (
        f"Task type {task_id} has not been registered! "
        f"Available tasks: {list(REGISTER_ISAACLAB_ENVS.keys())}"
    )
    return REGISTER_ISAACLAB_ENVS[task_id]


def _resolve_g1_mimic_cls(env_cfg: Any = None) -> type[Any]:
    if env_cfg is not None and env_cfg.get("eval_tasks", None):
        from rlinf.envs.sim.g1_mimic.g1_mimic_eval_env import G1MimicEvalEnv

        return G1MimicEvalEnv
    from rlinf.envs.sim.g1_mimic.g1_mimic_env import G1MimicEnv

    return G1MimicEnv


def _configure_maniskill_env(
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


def _configure_behavior_env(
    env_cfg: Any,
    *,
    env_path: str,
    mode: str,
    policy_setup: str | None,
    strict: bool,
) -> None:
    """Validate OmniGibson Behavior base_config_name."""
    del mode, policy_setup
    if isinstance(env_cfg, dict):
        base_name = env_cfg.get("base_config_name")
        if base_name is not None and base_name != "r1pro_behavior":
            raise ValueError(
                f"Only r1pro_behavior is supported for omnigibson, got base_config_name={base_name!r}."
            )
        return
    if strict:
        assert env_cfg.base_config_name == "r1pro_behavior", (
            f"Only r1pro_behavior is supported for omnigibson, got "
            f"{env_path}.base_config_name={env_cfg.base_config_name!r}"
        )


def _embodied(
    name: str,
    *,
    loader: str | None = None,
    class_resolver: str | None = None,
    action_preparer: str | None = None,
    config_hook: str | None = None,
    supports_offload: bool = True,
    skip_intermediate_renders_default: bool | None = None,
    physical: bool = False,
) -> EnvManifest:
    return EnvManifest(
        name=name,
        mode="vector",
        sandbox="venv",
        loader=loader,
        class_resolver=class_resolver,
        action_preparer=action_preparer,
        config_hook=config_hook,
        supports_offload=supports_offload,
        skip_intermediate_renders_default=skip_intermediate_renders_default,
        physical=physical,
    )


BUILTIN_ENV_MANIFESTS: dict[str, EnvManifest] = {
    # Built-in embodied simulators and real-world tasks
    "maniskill": _embodied(
        "maniskill",
        class_resolver="rlinf.envs.builtins:_resolve_maniskill_cls",
        action_preparer="rlinf.envs.action_utils:_prep_maniskill",
        config_hook="rlinf.envs.builtins:_configure_maniskill_env",
    ),
    "maniskill_rlt": _embodied(
        "maniskill_rlt",
        loader="rlinf.envs.sim.maniskill.maniskill_rlt_env:ManiskillRLTEnv",
        action_preparer="rlinf.envs.action_utils:_prep_maniskill",
    ),
    "libero": _embodied(
        "libero",
        loader="rlinf.envs.sim.libero.libero_env:LiberoEnv",
        action_preparer="rlinf.envs.action_utils:_prep_libero",
        skip_intermediate_renders_default=False,
    ),
    "robotwin": _embodied(
        "robotwin",
        loader="rlinf.envs.sim.robotwin.robotwin_env:RoboTwinEnv",
        skip_intermediate_renders_default=True,
    ),
    "robodojo": _embodied(
        "robodojo",
        loader="rlinf.envs.sim.robodojo.robodojo_env:RoboDojoEnv",
        supports_offload=False,
    ),
    "isaaclab": _embodied(
        "isaaclab",
        class_resolver="rlinf.envs.builtins:_resolve_isaaclab_cls",
        action_preparer="rlinf.envs.action_utils:_prep_isaaclab",
    ),
    "metaworld": _embodied(
        "metaworld",
        loader="rlinf.envs.sim.metaworld.metaworld_env:MetaWorldEnv",
        action_preparer="rlinf.envs.action_utils:_prep_metaworld",
    ),
    "behavior": _embodied(
        "behavior",
        loader="rlinf.envs.sim.behavior.behavior_env:BehaviorEnv",
        config_hook="rlinf.envs.builtins:_configure_behavior_env",
        skip_intermediate_renders_default=False,
    ),
    "calvin": _embodied(
        "calvin",
        loader="rlinf.envs.sim.calvin.calvin_gym_env:CalvinEnv",
        action_preparer="rlinf.envs.action_utils:_prep_calvin",
    ),
    "robocasa": _embodied(
        "robocasa",
        loader="rlinf.envs.sim.robocasa.robocasa_env:RobocasaEnv",
        action_preparer="rlinf.envs.action_utils:_prep_robocasa",
    ),
    "robocasa365": _embodied(
        "robocasa365",
        loader="rlinf.envs.sim.robocasa365.robocasa365_env:Robocasa365Env",
        action_preparer="rlinf.envs.action_utils:_prep_robocasa365",
    ),
    "real": _embodied(
        "real",
        loader="rlinf.envs.real:RealWorldEnv",
        physical=True,
    ),
    "frankasim": _embodied(
        "frankasim",
        loader="rlinf.envs.sim.frankasim.frankasim_env:FrankaSimEnv",
        action_preparer="rlinf.envs.action_utils:_prep_frankasim",
    ),
    "habitat": _embodied(
        "habitat",
        loader="rlinf.envs.sim.habitat.habitat_env:HabitatEnv",
    ),
    "world_model": _embodied(
        "world_model",
        loader="rlinf.envs.sim.world_model:WorldModelEnv",
        action_preparer="rlinf.envs.action_utils:_prep_world_model",
    ),
    "genesis": _embodied(
        "genesis",
        loader="rlinf.envs.sim.genesis.genesis_env:GenesisEnv",
        action_preparer="rlinf.envs.action_utils:_prep_genesis",
    ),
    "embodichain": _embodied(
        "embodichain",
        loader="rlinf.envs.sim.embodichain.embodichain_env:EmbodiChainEnv",
    ),
    "roboverse": _embodied(
        "roboverse",
        loader="rlinf.envs.sim.roboverse.roboverse_env:RoboVerseEnv",
        action_preparer="rlinf.envs.action_utils:_prep_roboverse",
    ),
    "geniesim": _embodied(
        "geniesim",
        loader="rlinf.envs.sim.geniesim.geniesim_env:GenieSimEnv",
    ),
    "d4rl": _embodied(
        "d4rl",
        loader="rlinf.envs.sim.d4rl.d4rl_env:D4RLEnv",
        action_preparer="rlinf.envs.action_utils:_prep_d4rl",
    ),
    "mujoco_warp": _embodied(
        "mujoco_warp",
        loader="rlinf.envs.sim.mujoco_warp.mujoco_warp_env:MujocoWarpEnv",
    ),
    "diffusion": _embodied(
        "diffusion",
        loader="rlinf.envs.sim.diffusion.generation_env:GenerationEnv",
    ),
    "polaris": _embodied(
        "polaris",
        loader="rlinf.envs.sim.polaris.polaris_env:PolarisEnv",
        action_preparer="rlinf.envs.action_utils:_prep_polaris",
    ),
    "dexjoco": _embodied(
        "dexjoco",
        loader="rlinf.envs.sim.dexjoco.dexjoco_env:DexJoCoEnv",
        action_preparer="rlinf.envs.action_utils:_prep_dexjoco",
    ),
    "robolab": _embodied(
        "robolab",
        loader="rlinf.envs.sim.robolab.robolab_env:RoboLabEnv",
        action_preparer="rlinf.envs.action_utils:_prep_robolab",
        supports_offload=False,
    ),
    "simple": _embodied(
        "simple",
        loader="rlinf.envs.sim.simple.simple_env:SimpleEnv",
        action_preparer="rlinf.envs.action_utils:_prep_simple",
    ),
    "g1_mimic": _embodied(
        "g1_mimic",
        class_resolver="rlinf.envs.builtins:_resolve_g1_mimic_cls",
    ),
    # Built-in sandbox session environments
    "python_sandbox": EnvManifest(
        name="python_sandbox",
        mode="session",
        sandbox="nono",
        command=("python3",),
        network=False,
    ),
    "swe_bench": EnvManifest(
        name="swe_bench",
        mode="session",
        sandbox="container",
        network=False,
        resources=ResourceSpec(cpu=2.0, memory_mb=4096, pids_limit=512),
    ),
}
