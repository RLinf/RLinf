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

"""Built-in environment catalog, lazy class resolvers, and config hooks."""

from __future__ import annotations

from typing import Any

from .install.manifest import EnvManifest, ResourceSpec


class BuiltinEnvCatalog:
    """Declarative catalog of RLinf's built-in environments and lazy hooks."""

    @staticmethod
    def resolve_maniskill_cls(env_cfg: Any = None) -> type[Any]:
        """Resolve standard or offload ManiSkill environment class."""
        if env_cfg is not None and env_cfg.get("enable_offload", False):
            from rlinf.envs.sim.maniskill.maniskill_offload_env import (
                ManiskillOffloadEnv,
            )

            return ManiskillOffloadEnv
        from rlinf.envs.sim.maniskill.maniskill_env import ManiskillEnv

        return ManiskillEnv

    @staticmethod
    def resolve_isaaclab_cls(env_cfg: Any = None) -> type[Any]:
        """Resolve an IsaacLab task class from ``env_cfg.init_params.id``."""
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

    @staticmethod
    def resolve_g1_mimic_cls(env_cfg: Any = None) -> type[Any]:
        """Resolve training or evaluation G1Mimic environment class."""
        if env_cfg is not None and env_cfg.get("eval_tasks", None):
            from rlinf.envs.sim.g1_mimic.g1_mimic_eval_env import G1MimicEvalEnv

            return G1MimicEvalEnv
        from rlinf.envs.sim.g1_mimic.g1_mimic_env import G1MimicEnv

        return G1MimicEnv

    @staticmethod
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

    @staticmethod
    def configure_behavior_env(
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

    @classmethod
    def build(cls) -> dict[str, EnvManifest]:
        """Construct the mapping of all built-in :class:`EnvManifest` entries."""
        embodied = EnvManifest.embodied
        return {
            # Built-in embodied simulators and real-world tasks
            "maniskill": embodied(
                "maniskill",
                class_resolver="rlinf.envs.builtins:BuiltinEnvCatalog.resolve_maniskill_cls",
                action_preparer="rlinf.envs.action_utils:prepare_actions_for_maniskill",
                config_hook="rlinf.envs.builtins:BuiltinEnvCatalog.configure_maniskill_env",
            ),
            "maniskill_rlt": embodied(
                "maniskill_rlt",
                loader="rlinf.envs.sim.maniskill.maniskill_rlt_env:ManiskillRLTEnv",
                action_preparer="rlinf.envs.action_utils:prepare_actions_for_maniskill",
            ),
            "libero": embodied(
                "libero",
                loader="rlinf.envs.sim.libero.libero_env:LiberoEnv",
                action_preparer="rlinf.envs.action_utils:prepare_actions_for_libero",
                skip_intermediate_renders_default=False,
            ),
            "robotwin": embodied(
                "robotwin",
                loader="rlinf.envs.sim.robotwin.robotwin_env:RoboTwinEnv",
                skip_intermediate_renders_default=True,
            ),
            "robodojo": embodied(
                "robodojo",
                loader="rlinf.envs.sim.robodojo.robodojo_env:RoboDojoEnv",
                supports_offload=False,
            ),
            "isaaclab": embodied(
                "isaaclab",
                class_resolver="rlinf.envs.builtins:BuiltinEnvCatalog.resolve_isaaclab_cls",
                action_preparer="rlinf.envs.action_utils:prepare_actions_for_isaaclab",
            ),
            "metaworld": embodied(
                "metaworld",
                loader="rlinf.envs.sim.metaworld.metaworld_env:MetaWorldEnv",
                action_preparer="rlinf.envs.action_utils:prepare_actions_for_metaworld",
            ),
            "behavior": embodied(
                "behavior",
                loader="rlinf.envs.sim.behavior.behavior_env:BehaviorEnv",
                config_hook="rlinf.envs.builtins:BuiltinEnvCatalog.configure_behavior_env",
                skip_intermediate_renders_default=False,
            ),
            "calvin": embodied(
                "calvin",
                loader="rlinf.envs.sim.calvin.calvin_gym_env:CalvinEnv",
                action_preparer="rlinf.envs.action_utils:prepare_actions_for_calvin",
            ),
            "robocasa": embodied(
                "robocasa",
                loader="rlinf.envs.sim.robocasa.robocasa_env:RobocasaEnv",
                action_preparer="rlinf.envs.action_utils:prepare_actions_for_robocasa",
            ),
            "robocasa365": embodied(
                "robocasa365",
                loader="rlinf.envs.sim.robocasa365.robocasa365_env:Robocasa365Env",
                action_preparer="rlinf.envs.action_utils:prepare_actions_for_robocasa",
            ),
            "real": embodied(
                "real",
                loader="rlinf.envs.real:RealWorldEnv",
                physical=True,
            ),
            "frankasim": embodied(
                "frankasim",
                loader="rlinf.envs.sim.frankasim.frankasim_env:FrankaSimEnv",
                action_preparer="rlinf.envs.action_utils:prepare_actions_for_mujoco",
            ),
            "habitat": embodied(
                "habitat",
                loader="rlinf.envs.sim.habitat.habitat_env:HabitatEnv",
            ),
            "world_model": embodied(
                "world_model",
                loader="rlinf.envs.sim.world_model:WorldModelEnv",
                action_preparer="rlinf.envs.action_utils:prepare_actions_for_world_model",
            ),
            "genesis": embodied(
                "genesis",
                loader="rlinf.envs.sim.genesis.genesis_env:GenesisEnv",
                action_preparer="rlinf.envs.action_utils:prepare_actions_for_genesis",
            ),
            "embodichain": embodied(
                "embodichain",
                loader="rlinf.envs.sim.embodichain.embodichain_env:EmbodiChainEnv",
            ),
            "roboverse": embodied(
                "roboverse",
                loader="rlinf.envs.sim.roboverse.roboverse_env:RoboVerseEnv",
                action_preparer="rlinf.envs.action_utils:prepare_actions_for_roboverse",
            ),
            "geniesim": embodied(
                "geniesim",
                loader="rlinf.envs.sim.geniesim.geniesim_env:GenieSimEnv",
            ),
            "d4rl": embodied(
                "d4rl",
                loader="rlinf.envs.sim.d4rl.d4rl_env:D4RLEnv",
                action_preparer="rlinf.envs.action_utils:prepare_actions_for_d4rl",
            ),
            "mujoco_warp": embodied(
                "mujoco_warp",
                loader="rlinf.envs.sim.mujoco_warp.mujoco_warp_env:MujocoWarpEnv",
            ),
            "diffusion": embodied(
                "diffusion",
                loader="rlinf.envs.sim.diffusion.generation_env:GenerationEnv",
            ),
            "polaris": embodied(
                "polaris",
                loader="rlinf.envs.sim.polaris.polaris_env:PolarisEnv",
                action_preparer="rlinf.envs.action_utils:prepare_actions_for_polaris",
            ),
            "dexjoco": embodied(
                "dexjoco",
                loader="rlinf.envs.sim.dexjoco.dexjoco_env:DexJoCoEnv",
                action_preparer="rlinf.envs.action_utils:prepare_actions_for_dexjoco",
            ),
            "robolab": embodied(
                "robolab",
                loader="rlinf.envs.sim.robolab.robolab_env:RoboLabEnv",
                action_preparer="rlinf.envs.action_utils:prepare_actions_for_robolab",
                supports_offload=False,
            ),
            "simple": embodied(
                "simple",
                loader="rlinf.envs.sim.simple.simple_env:SimpleEnv",
                action_preparer="rlinf.envs.action_utils:prepare_actions_for_simple",
            ),
            "g1_mimic": embodied(
                "g1_mimic",
                class_resolver="rlinf.envs.builtins:BuiltinEnvCatalog.resolve_g1_mimic_cls",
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


BUILTIN_ENV_MANIFESTS: dict[str, EnvManifest] = BuiltinEnvCatalog.build()
