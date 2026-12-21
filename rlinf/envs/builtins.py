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

"""Built-in environment catalog using typed Python lazy loaders and config policies."""

from __future__ import annotations

from typing import Any

from .env import EnvConfigPolicy, EnvMode
from .install.manifest import EnvManifest, LazyEnvLoader, ResourceSpec


class BuiltinEnvCatalog:
    """Declarative catalog of RLinf's built-in environments with real Python lazy imports."""

    # --- Lazy class loaders (no opaque string import paths) ---

    @staticmethod
    def load_maniskill(_env_cfg: Any = None) -> type[Any]:
        """Resolve the ManiSkill environment class."""
        from rlinf.envs.sim.maniskill.maniskill_env import ManiskillEnv

        return ManiskillEnv

    @staticmethod
    def load_maniskill_rlt(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.maniskill.maniskill_rlt_env import ManiskillRLTEnv

        return ManiskillRLTEnv

    @staticmethod
    def load_libero(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.libero.libero_env import LiberoEnv

        return LiberoEnv

    @staticmethod
    def load_robotwin(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.robotwin.robotwin_env import RoboTwinEnv

        return RoboTwinEnv

    @staticmethod
    def load_robodojo(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.robodojo.robodojo_env import RoboDojoEnv

        return RoboDojoEnv

    @staticmethod
    def load_isaaclab(env_cfg: Any = None) -> type[Any]:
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
    def load_metaworld(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.metaworld.metaworld_env import MetaWorldEnv

        return MetaWorldEnv

    @staticmethod
    def load_behavior(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.behavior.behavior_env import BehaviorEnv

        return BehaviorEnv

    @staticmethod
    def load_calvin(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.calvin.calvin_gym_env import CalvinEnv

        return CalvinEnv

    @staticmethod
    def load_robocasa(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.robocasa.robocasa_env import RobocasaEnv

        return RobocasaEnv

    @staticmethod
    def load_robocasa365(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.robocasa365.robocasa365_env import Robocasa365Env

        return Robocasa365Env

    @staticmethod
    def load_real(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.real import RealWorldEnv

        return RealWorldEnv

    @staticmethod
    def load_frankasim(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.frankasim.frankasim_env import FrankaSimEnv

        return FrankaSimEnv

    @staticmethod
    def load_habitat(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.habitat.habitat_env import HabitatEnv

        return HabitatEnv

    @staticmethod
    def load_world_model(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.world_model import WorldModelEnv

        return WorldModelEnv

    @staticmethod
    def load_genesis(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.genesis.genesis_env import GenesisEnv

        return GenesisEnv

    @staticmethod
    def load_embodichain(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.embodichain.embodichain_env import EmbodiChainEnv

        return EmbodiChainEnv

    @staticmethod
    def load_roboverse(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.roboverse.roboverse_env import RoboVerseEnv

        return RoboVerseEnv

    @staticmethod
    def load_geniesim(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.geniesim.geniesim_env import GenieSimEnv

        return GenieSimEnv

    @staticmethod
    def load_d4rl(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.d4rl.d4rl_env import D4RLEnv

        return D4RLEnv

    @staticmethod
    def load_mujoco_warp(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.mujoco_warp.mujoco_warp_env import MujocoWarpEnv

        return MujocoWarpEnv

    @staticmethod
    def load_diffusion(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.diffusion.generation_env import GenerationEnv

        return GenerationEnv

    @staticmethod
    def load_polaris(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.polaris.polaris_env import PolarisEnv

        return PolarisEnv

    @staticmethod
    def load_dexjoco(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.dexjoco.dexjoco_env import DexJoCoEnv

        return DexJoCoEnv

    @staticmethod
    def load_robolab(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.robolab.robolab_env import RoboLabEnv

        return RoboLabEnv

    @staticmethod
    def load_simple(_env_cfg: Any = None) -> type[Any]:
        from rlinf.envs.sim.simple.simple_env import SimpleEnv

        return SimpleEnv

    @staticmethod
    def load_g1_mimic(env_cfg: Any = None) -> type[Any]:
        """Resolve training or evaluation G1Mimic environment class."""
        if env_cfg is not None and env_cfg.get("eval_tasks", None):
            from rlinf.envs.sim.g1_mimic.g1_mimic_eval_env import G1MimicEvalEnv

            return G1MimicEvalEnv
        from rlinf.envs.sim.g1_mimic.g1_mimic_env import G1MimicEnv

        return G1MimicEnv

    # --- Embodied training-config validation hooks ---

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
    def build_manifests(cls) -> dict[str, EnvManifest]:
        """Construct the mapping of all built-in :class:`EnvManifest` entries."""
        embodied = EnvManifest.embodied
        return {
            "maniskill": embodied(
                "maniskill", loader=LazyEnvLoader(cls.load_maniskill)
            ),
            "maniskill_rlt": embodied(
                "maniskill_rlt", loader=LazyEnvLoader(cls.load_maniskill_rlt)
            ),
            "libero": embodied(
                "libero",
                loader=LazyEnvLoader(cls.load_libero),
                manages_subprocesses=True,
            ),
            "robotwin": embodied("robotwin", loader=LazyEnvLoader(cls.load_robotwin)),
            "robodojo": embodied("robodojo", loader=LazyEnvLoader(cls.load_robodojo)),
            "isaaclab": embodied(
                "isaaclab",
                loader=LazyEnvLoader(cls.load_isaaclab),
                manages_subprocesses=True,
            ),
            "metaworld": embodied(
                "metaworld",
                loader=LazyEnvLoader(cls.load_metaworld),
                manages_subprocesses=True,
            ),
            "behavior": embodied("behavior", loader=LazyEnvLoader(cls.load_behavior)),
            "calvin": embodied(
                "calvin",
                loader=LazyEnvLoader(cls.load_calvin),
                manages_subprocesses=True,
            ),
            "robocasa": embodied(
                "robocasa",
                loader=LazyEnvLoader(cls.load_robocasa),
                manages_subprocesses=True,
            ),
            "robocasa365": embodied(
                "robocasa365",
                loader=LazyEnvLoader(cls.load_robocasa365),
                manages_subprocesses=True,
            ),
            "real": embodied(
                "real", loader=LazyEnvLoader(cls.load_real), physical=True
            ),
            "frankasim": embodied(
                "frankasim", loader=LazyEnvLoader(cls.load_frankasim)
            ),
            "habitat": embodied(
                "habitat",
                loader=LazyEnvLoader(cls.load_habitat),
                manages_subprocesses=True,
            ),
            "world_model": embodied(
                "world_model", loader=LazyEnvLoader(cls.load_world_model)
            ),
            "genesis": embodied("genesis", loader=LazyEnvLoader(cls.load_genesis)),
            "embodichain": embodied(
                "embodichain", loader=LazyEnvLoader(cls.load_embodichain)
            ),
            "roboverse": embodied(
                "roboverse", loader=LazyEnvLoader(cls.load_roboverse)
            ),
            "geniesim": embodied("geniesim", loader=LazyEnvLoader(cls.load_geniesim)),
            "d4rl": embodied(
                "d4rl",
                loader=LazyEnvLoader(cls.load_d4rl),
                manages_subprocesses=True,
            ),
            "mujoco_warp": embodied(
                "mujoco_warp", loader=LazyEnvLoader(cls.load_mujoco_warp)
            ),
            "diffusion": embodied(
                "diffusion", loader=LazyEnvLoader(cls.load_diffusion)
            ),
            "polaris": embodied(
                "polaris",
                loader=LazyEnvLoader(cls.load_polaris),
                manages_subprocesses=True,
            ),
            "dexjoco": embodied(
                "dexjoco",
                loader=LazyEnvLoader(cls.load_dexjoco),
                manages_subprocesses=True,
            ),
            "robolab": embodied("robolab", loader=LazyEnvLoader(cls.load_robolab)),
            "simple": embodied("simple", loader=LazyEnvLoader(cls.load_simple)),
            "g1_mimic": embodied("g1_mimic", loader=LazyEnvLoader(cls.load_g1_mimic)),
            "python_sandbox": EnvManifest(
                name="python_sandbox",
                mode=EnvMode.SESSION,
                sandbox="nono",
                command=("python3",),
                network=False,
            ),
            "swe_bench": EnvManifest(
                name="swe_bench",
                mode=EnvMode.SESSION,
                sandbox="container",
                network=False,
                resources=ResourceSpec(cpu=2.0, memory_mb=4096, pids_limit=512),
            ),
        }

    @classmethod
    def build_config_policies(cls) -> dict[str, EnvConfigPolicy]:
        """Construct embodied training-config policies for built-in environments."""
        return {
            "maniskill": EnvConfigPolicy(validate=cls.configure_maniskill_env),
            "maniskill_rlt": EnvConfigPolicy(supports_offload=False),
            "libero": EnvConfigPolicy(skip_intermediate_renders_default=False),
            "robotwin": EnvConfigPolicy(skip_intermediate_renders_default=True),
            "robodojo": EnvConfigPolicy(supports_offload=False),
            "behavior": EnvConfigPolicy(
                skip_intermediate_renders_default=False,
                validate=cls.configure_behavior_env,
            ),
            "robolab": EnvConfigPolicy(supports_offload=False),
        }


BUILTIN_ENV_MANIFESTS: dict[str, EnvManifest] = BuiltinEnvCatalog.build_manifests()
BUILTIN_ENV_CONFIG_POLICIES: dict[str, EnvConfigPolicy] = (
    BuiltinEnvCatalog.build_config_policies()
)
