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

from __future__ import annotations

import dataclasses
import os
import sys
import warnings
from typing import Any, Callable, ClassVar, Optional

from omegaconf import open_dict

from rlinf.utils.robosuite_compat import install_robosuite_egl_device_shim

# Must run before any simulator is imported, in worker processes and in the
# simulator subprocesses they spawn alike. See ``rlinf.utils.robosuite_compat``.
install_robosuite_egl_device_shim()

_LOADED_EXT_CACHE: Optional[tuple[str, Any]] = None


def _load_extension_module() -> None:
    global _LOADED_EXT_CACHE
    ext_name = os.environ.get("RLINF_EXT_MODULE", "").strip()
    if not ext_name:
        return
    cached = _LOADED_EXT_CACHE
    if (
        cached is not None
        and cached[0] == ext_name
        and sys.modules.get(ext_name) is cached[1]
    ):
        return
    from rlinf.scheduler.cluster.utils import (
        _LOADING_EXT_MODULES,
        load_user_extension_module,
    )

    load_user_extension_module()
    mod = sys.modules.get(ext_name)
    if mod is not None and mod not in _LOADING_EXT_MODULES:
        _LOADED_EXT_CACHE = (ext_name, mod)


@dataclasses.dataclass(frozen=True, init=False)
class SupportedEnvType:
    """Canonical identifier for a built-in or dynamically registered environment.

    Built-in simulators are registered as class attributes at import time.
    Out-of-tree environments register new values through :func:`register_env`,
    and identity checks (``SupportedEnvType(name) is SupportedEnvType.REAL``)
    hold because each ``value`` resolves to a single cached instance.
    """

    value: str

    envs: ClassVar[dict[str, SupportedEnvType]] = {}

    @classmethod
    def _register(cls, value: str, force: bool = False) -> SupportedEnvType:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Expected env_type to be a non-empty string, got {value!r}."
            )
        if value in cls.envs:
            if not force:
                raise ValueError(
                    f"Env type {value!r} is already registered. "
                    "Set force=True to override it."
                )
        else:
            cls.envs[value] = cls.__private_create__(value)
        return cls.envs[value]

    @classmethod
    def get(cls, value: str | SupportedEnvType) -> SupportedEnvType:
        """Look up the singleton :class:`SupportedEnvType` for ``value``.

        Accepts an existing :class:`SupportedEnvType`, a registered name, or a
        retired alias (emitting ``DeprecationWarning``). Unknown non-empty names
        trigger ``RLINF_EXT_MODULE`` loading once before raising ``ValueError``.

        Args:
            value: Environment type name or :class:`SupportedEnvType` instance.

        Returns:
            The matching :class:`SupportedEnvType` singleton.

        Raises:
            ValueError: If ``value`` is not registered and not a retired alias.
        """
        if isinstance(value, cls):
            return value
        if isinstance(value, str) and value in cls.envs:
            return cls.envs[value]
        if isinstance(value, str) and value:
            _load_extension_module()
            if value in cls.envs:
                return cls.envs[value]
        if value == "realworld":
            warnings.warn(
                "env_type 'realworld' is retired. Use 'real'.",
                DeprecationWarning,
                stacklevel=3,
            )
            return cls.REAL
        if isinstance(value, str) and value:
            from rlinf.envs.sim.world_model.registry import get_backend_name

            backend = get_backend_name(value)
            if backend is not None:
                warnings.warn(
                    f"env_type {value!r} is retired. Use 'world_model' with backend: {backend}.",
                    DeprecationWarning,
                    stacklevel=3,
                )
                return cls.WORLD_MODEL
        supported = sorted(cls.envs)
        raise ValueError(
            f"Unsupported env_type {value!r}. Supported env types: {supported}"
        )

    def __new__(cls, value: str | SupportedEnvType) -> SupportedEnvType:
        return cls.get(value)

    def __init__(self, value: str | SupportedEnvType) -> None:
        # Singleton lookup and validation happen in __new__; keep __init__ a
        # no-op so aliases and existing instances never overwrite ``value``.
        pass

    def __reduce__(self) -> tuple[type[SupportedEnvType], tuple[str]]:
        return (self.__class__, (self.value,))

    @classmethod
    def __private_create__(cls, value: str) -> SupportedEnvType:
        obj = object.__new__(cls)
        object.__setattr__(obj, "value", value)
        return obj


EnvClassLoader = Callable[[Any], type]
EnvActionPreparer = Callable[..., Any]
EnvCfgValidator = Callable[[Any, str, Any], None]


@dataclasses.dataclass(frozen=True)
class EnvRegistration:
    """Declarative metadata and hooks for a registered environment type.

    Attributes:
        env_type: Canonical environment type name.
        loader: Callable receiving ``env_cfg`` and returning the environment class.
        prepare_actions: Optional hook converting policy actions before env step.
        validate_cfg: Optional hook validating one env config during
            ``validate_embodied_cfg``. Receives ``(cfg, env_path, env_cfg)``.
        supports_offload: Whether ``enable_offload=True`` is allowed for this env.
    """

    env_type: str
    loader: EnvClassLoader
    prepare_actions: Optional[EnvActionPreparer] = None
    validate_cfg: Optional[EnvCfgValidator] = None
    supports_offload: bool = True


_ENV_REGISTRY: dict[str, EnvRegistration] = {}


def register_env(
    env_type: str,
    env_cls_or_loader: type | EnvClassLoader,
    *,
    prepare_actions: Optional[EnvActionPreparer] = None,
    validate_cfg: Optional[EnvCfgValidator] = None,
    supports_offload: bool = True,
    force: bool = False,
) -> SupportedEnvType:
    """Register an environment class or lazy loader for ``env_type``.

    Built-in simulators and out-of-tree extensions share this registry. Call it
    at module import time or from the ``register()`` hook of
    ``RLINF_EXT_MODULE`` so every Ray worker process registers the same
    environment before validating configs or creating env workers.

    Passing ``force=True`` replaces the entire :class:`EnvRegistration` entry
    for ``env_type`` (loader, ``prepare_actions``, ``validate_cfg``, and
    ``supports_offload``).

    Args:
        env_type: Non-empty environment type name matched against
            ``env.train.env_type`` and ``env.eval.env_type``.
        env_cls_or_loader: Either a ``gym.Env`` subclass or a lazy loader
            callable ``loader(env_cfg) -> env_cls`` so optional simulator
            dependencies are imported only when selected.
        prepare_actions: Optional callable formatting policy actions in
            ``rlinf.envs.action_utils.prepare_actions``. Receives keyword
            arguments ``raw_chunk_actions`` (already converted to a CPU
            ``np.ndarray``, with ``bfloat16`` cast to ``float32``),
            ``model_type``, ``num_action_chunks``, ``action_dim``,
            ``action_scale``, ``policy``, ``wm_env_type``, and ``env_cfg``.
            Accept ``**_kwargs`` to ignore unused keyword arguments.
        validate_cfg: Optional callable invoked by ``validate_embodied_cfg``
            with ``(cfg, env_path, env_cfg)`` for each matching train or eval
            environment config.
        supports_offload: Whether ``enable_offload=True`` is valid for this
            environment. Set ``False`` for simulators that cannot suspend and
            resume.
        force: When ``True``, replace an existing built-in or previously
            registered environment entry.

    Returns:
        The singleton :class:`SupportedEnvType` instance for ``env_type``.

    Raises:
        ValueError: If ``env_type`` is empty, not a string, or already
            registered when ``force=False``.
        TypeError: If ``env_cls_or_loader``, ``prepare_actions``,
            ``validate_cfg``, or ``supports_offload`` has an invalid type.
    """
    if not isinstance(env_type, str) or not env_type.strip():
        raise ValueError(
            f"Expected env_type to be a non-empty string, got {env_type!r}."
        )
    if not callable(env_cls_or_loader):
        raise TypeError(
            "Expected env_cls_or_loader to be an environment class or callable "
            f"loader(env_cfg), got {type(env_cls_or_loader).__name__}."
        )
    if prepare_actions is not None and not callable(prepare_actions):
        raise TypeError(
            "Expected prepare_actions to be callable or None, got "
            f"{type(prepare_actions).__name__}."
        )
    if validate_cfg is not None and not callable(validate_cfg):
        raise TypeError(
            "Expected validate_cfg to be callable or None, got "
            f"{type(validate_cfg).__name__}."
        )
    if not isinstance(supports_offload, bool):
        raise TypeError(
            "Expected supports_offload to be bool, got "
            f"{type(supports_offload).__name__}."
        )
    if not force and env_type in _ENV_REGISTRY:
        raise ValueError(
            f"Env type {env_type!r} is already registered. "
            "Set force=True to override it."
        )

    if isinstance(env_cls_or_loader, type):
        env_cls = env_cls_or_loader

        def _return_cls(_env_cfg: Any = None) -> type:
            return env_cls

        loader: EnvClassLoader = _return_cls
    else:
        loader = env_cls_or_loader

    env_kind = SupportedEnvType._register(env_type, force=force)
    _ENV_REGISTRY[env_type] = EnvRegistration(
        env_type=env_type,
        loader=loader,
        prepare_actions=prepare_actions,
        validate_cfg=validate_cfg,
        supports_offload=supports_offload,
    )
    return env_kind


def get_env_registration(
    env_type: str | SupportedEnvType,
) -> Optional[EnvRegistration]:
    """Return the :class:`EnvRegistration` registered for ``env_type``, or ``None``.

    Loads ``RLINF_EXT_MODULE`` when set and resolves retired aliases through
    :meth:`SupportedEnvType.get`.

    Args:
        env_type: Environment type name or :class:`SupportedEnvType` instance.

    Returns:
        The matching :class:`EnvRegistration`, or ``None`` if unregistered.
    """
    _load_extension_module()
    if isinstance(env_type, SupportedEnvType):
        return _ENV_REGISTRY.get(env_type.value)
    if not isinstance(env_type, str):
        return None
    registration = _ENV_REGISTRY.get(env_type)
    if registration is not None:
        return registration
    try:
        resolved = SupportedEnvType.get(env_type)
    except ValueError:
        return None
    return _ENV_REGISTRY.get(resolved.value)


def get_env_cls(env_type: str | SupportedEnvType, env_cfg: Any = None) -> type:
    """Resolve the environment class for ``env_type``.

    Loads ``RLINF_EXT_MODULE`` when set and resolves the environment class from
    the unified registry populated by :func:`register_env`.

    Args:
        env_type: Environment type name (for example ``"maniskill"`` or
            ``"libero"``) or :class:`SupportedEnvType` instance.
        env_cfg: Optional environment configuration forwarded to the registered
            loader (used by config-dependent loaders such as ``"maniskill"``,
            ``"isaaclab"``, and ``"g1_mimic"``; required for ``"maniskill"``
            and ``"isaaclab"``).

    Returns:
        Environment class corresponding to ``env_type``.
    """
    _load_extension_module()
    resolved_type = SupportedEnvType(env_type)
    registration = _ENV_REGISTRY.get(resolved_type.value)
    if registration is None:
        raise NotImplementedError(f"Environment type {resolved_type} not implemented")
    return registration.loader(env_cfg)


def _get_maniskill_control_mode(robot: str) -> str:
    if robot == "panda-qpos":
        return "pd_joint_delta_pos"
    elif robot == "panda-ee-dpos":
        return "pd_ee_delta_pos"
    elif robot == "panda-ee-target-dpos":  # for GSEnv
        return "pd_ee_target_delta_pose"
    elif "google_robot_static" in robot:
        return "arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner"
    elif "widowx" in robot:
        return "arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos"
    elif "panda" in robot:
        return "pd_ee_body_target_delta_pose_real_root_frame"
    else:
        raise NotImplementedError(f"Robot {robot} not supported")


def _validate_maniskill_cfg(cfg: Any, env_path: str, env_cfg: Any) -> None:
    only_eval = (
        cfg.runner.get("only_eval", False)
        or cfg.runner.get("task_type") == "embodied_eval"
    )
    model_cfg = cfg.rollout.model if only_eval else cfg.actor.model
    if env_path.startswith("env.eval"):
        with open_dict(env_cfg):
            env_cfg._reconfigure_on_full_reset = env_cfg.use_fixed_reset_state_ids
    env_cfg.init_params.control_mode = _get_maniskill_control_mode(
        model_cfg.policy_setup
    )


def _validate_behavior_cfg(_cfg: Any, env_path: str, env_cfg: Any) -> None:
    assert env_cfg.base_config_name == "r1pro_behavior", (
        f"Only r1pro_behavior is supported for omnigibson, got "
        f"{env_path}.base_config_name={env_cfg.base_config_name!r}"
    )


def _validate_world_model_cfg(cfg: Any, env_path: str, env_cfg: Any) -> None:
    only_eval = (
        cfg.runner.get("only_eval", False)
        or cfg.runner.get("task_type") == "embodied_eval"
    )
    model_cfg = cfg.rollout.model if only_eval else cfg.actor.model
    for env_key, model_key in (
        ("chunk", "num_action_chunks"),
        ("action_dim", "action_dim"),
    ):
        env_value = env_cfg.get(env_key)
        model_value = model_cfg.get(model_key)
        if env_value is not None and env_value != model_value:
            raise ValueError(
                f"Expected {env_path}.{env_key} to equal the policy's "
                f"{model_key} ({model_value}), got {env_value}."
            )


def _register_builtin_envs() -> None:
    def _load_maniskill(env_cfg: Any) -> type:
        if env_cfg.get("enable_offload", False):
            from rlinf.envs.sim.maniskill.maniskill_offload_env import (
                ManiskillOffloadEnv,
            )

            return ManiskillOffloadEnv
        from rlinf.envs.sim.maniskill.maniskill_env import ManiskillEnv

        return ManiskillEnv

    def _load_maniskill_rlt(_env_cfg: Any) -> type:
        from rlinf.envs.sim.maniskill.maniskill_rlt_env import ManiskillRLTEnv

        return ManiskillRLTEnv

    def _load_libero(_env_cfg: Any) -> type:
        from rlinf.envs.sim.libero.libero_env import LiberoEnv

        return LiberoEnv

    def _load_robotwin(_env_cfg: Any) -> type:
        from rlinf.envs.sim.robotwin.robotwin_env import RoboTwinEnv

        return RoboTwinEnv

    def _load_robodojo(_env_cfg: Any) -> type:
        from rlinf.envs.sim.robodojo.robodojo_env import RoboDojoEnv

        return RoboDojoEnv

    def _load_isaaclab(env_cfg: Any) -> type:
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

    def _load_metaworld(_env_cfg: Any) -> type:
        from rlinf.envs.sim.metaworld.metaworld_env import MetaWorldEnv

        return MetaWorldEnv

    def _load_behavior(_env_cfg: Any) -> type:
        from rlinf.envs.sim.behavior.behavior_env import BehaviorEnv

        return BehaviorEnv

    def _load_calvin(_env_cfg: Any) -> type:
        from rlinf.envs.sim.calvin.calvin_gym_env import CalvinEnv

        return CalvinEnv

    def _load_robocasa(_env_cfg: Any) -> type:
        from rlinf.envs.sim.robocasa.robocasa_env import RobocasaEnv

        return RobocasaEnv

    def _load_robocasa365(_env_cfg: Any) -> type:
        from rlinf.envs.sim.robocasa365.robocasa365_env import Robocasa365Env

        return Robocasa365Env

    def _load_real(_env_cfg: Any) -> type:
        from rlinf.envs.real import RealWorldEnv

        return RealWorldEnv

    def _load_world_model(_env_cfg: Any) -> type:
        from rlinf.envs.sim.world_model import WorldModelEnv

        return WorldModelEnv

    def _load_habitat(_env_cfg: Any) -> type:
        from rlinf.envs.sim.habitat.habitat_env import HabitatEnv

        return HabitatEnv

    def _load_frankasim(_env_cfg: Any) -> type:
        from rlinf.envs.sim.frankasim.frankasim_env import FrankaSimEnv

        return FrankaSimEnv

    def _load_genesis(_env_cfg: Any) -> type:
        from rlinf.envs.sim.genesis.genesis_env import GenesisEnv

        return GenesisEnv

    def _load_embodichain(_env_cfg: Any) -> type:
        from rlinf.envs.sim.embodichain.embodichain_env import EmbodiChainEnv

        return EmbodiChainEnv

    def _load_roboverse(_env_cfg: Any) -> type:
        from rlinf.envs.sim.roboverse.roboverse_env import RoboVerseEnv

        return RoboVerseEnv

    def _load_geniesim(_env_cfg: Any) -> type:
        from rlinf.envs.sim.geniesim.geniesim_env import GenieSimEnv

        return GenieSimEnv

    def _load_d4rl(_env_cfg: Any) -> type:
        from rlinf.envs.sim.d4rl.d4rl_env import D4RLEnv

        return D4RLEnv

    def _load_mujoco_warp(_env_cfg: Any) -> type:
        from rlinf.envs.sim.mujoco_warp.mujoco_warp_env import MujocoWarpEnv

        return MujocoWarpEnv

    def _load_diffusion(_env_cfg: Any) -> type:
        from rlinf.envs.sim.diffusion.generation_env import GenerationEnv

        return GenerationEnv

    def _load_polaris(_env_cfg: Any) -> type:
        from rlinf.envs.sim.polaris.polaris_env import PolarisEnv

        return PolarisEnv

    def _load_dexjoco(_env_cfg: Any) -> type:
        from rlinf.envs.sim.dexjoco.dexjoco_env import DexJoCoEnv

        return DexJoCoEnv

    def _load_robolab(_env_cfg: Any) -> type:
        from rlinf.envs.sim.robolab.robolab_env import RoboLabEnv

        return RoboLabEnv

    def _load_simple(_env_cfg: Any) -> type:
        from rlinf.envs.sim.simple.simple_env import SimpleEnv

        return SimpleEnv

    def _load_g1_mimic(env_cfg: Any) -> type:
        if env_cfg is not None and env_cfg.get("eval_tasks", None):
            from rlinf.envs.sim.g1_mimic.g1_mimic_eval_env import G1MimicEvalEnv

            return G1MimicEvalEnv
        from rlinf.envs.sim.g1_mimic.g1_mimic_env import G1MimicEnv

        return G1MimicEnv

    def _prepare_maniskill(
        *,
        raw_chunk_actions: Any,
        num_action_chunks: Any,
        action_dim: Any,
        action_scale: float,
        policy: str,
        **_kwargs: Any,
    ) -> Any:
        from rlinf.envs.action_utils import prepare_actions_for_maniskill

        return prepare_actions_for_maniskill(
            raw_chunk_actions=raw_chunk_actions,
            num_action_chunks=num_action_chunks,
            action_dim=action_dim,
            action_scale=action_scale,
            policy=policy,
        )

    def _prepare_libero(
        *, raw_chunk_actions: Any, model_type: str, **_kwargs: Any
    ) -> Any:
        from rlinf.envs.action_utils import prepare_actions_for_libero

        return prepare_actions_for_libero(
            raw_chunk_actions=raw_chunk_actions, model_type=model_type
        )

    def _prepare_world_model(
        *,
        raw_chunk_actions: Any,
        model_type: str,
        wm_env_type: Any = None,
        **_kwargs: Any,
    ) -> Any:
        from rlinf.envs.action_utils import prepare_actions_for_libero

        if wm_env_type == "libero":
            return prepare_actions_for_libero(
                raw_chunk_actions=raw_chunk_actions, model_type=model_type
            )
        if wm_env_type == "robotwin":
            return raw_chunk_actions
        raise NotImplementedError(f"Env type {wm_env_type} not implemented")

    def _prepare_metaworld(
        *, raw_chunk_actions: Any, model_type: str, **_kwargs: Any
    ) -> Any:
        from rlinf.envs.action_utils import prepare_actions_for_metaworld

        return prepare_actions_for_metaworld(
            raw_chunk_actions=raw_chunk_actions, model_type=model_type
        )

    def _prepare_calvin(
        *, raw_chunk_actions: Any, model_type: str, **_kwargs: Any
    ) -> Any:
        from rlinf.envs.action_utils import prepare_actions_for_calvin

        return prepare_actions_for_calvin(
            raw_chunk_actions=raw_chunk_actions, model_type=model_type
        )

    def _prepare_isaaclab(
        *, raw_chunk_actions: Any, model_type: str, **_kwargs: Any
    ) -> Any:
        from rlinf.envs.action_utils import prepare_actions_for_isaaclab

        return prepare_actions_for_isaaclab(
            raw_chunk_actions=raw_chunk_actions, model_type=model_type
        )

    def _prepare_robocasa365(
        *,
        raw_chunk_actions: Any,
        action_dim: Any,
        model_type: str,
        env_cfg: Any = None,
        **_kwargs: Any,
    ) -> Any:
        from rlinf.envs.action_utils import prepare_actions_for_robocasa

        return prepare_actions_for_robocasa(
            raw_chunk_actions=raw_chunk_actions,
            action_dim=action_dim,
            model_type=model_type,
            env_cfg=env_cfg,
        )

    def _prepare_robocasa(
        *, raw_chunk_actions: Any, action_dim: Any, policy: str, **_kwargs: Any
    ) -> Any:
        from rlinf.envs.action_utils import prepare_actions_for_robocasa

        return prepare_actions_for_robocasa(
            raw_chunk_actions=raw_chunk_actions,
            action_dim=action_dim,
            action_space=policy,
        )

    def _prepare_genesis(
        *, raw_chunk_actions: Any, model_type: str, **_kwargs: Any
    ) -> Any:
        from rlinf.envs.action_utils import prepare_actions_for_genesis

        return prepare_actions_for_genesis(
            raw_chunk_actions=raw_chunk_actions, model_type=model_type
        )

    def _prepare_frankasim(
        *, raw_chunk_actions: Any, model_type: str, **_kwargs: Any
    ) -> Any:
        from rlinf.envs.action_utils import prepare_actions_for_mujoco

        return prepare_actions_for_mujoco(
            raw_chunk_actions=raw_chunk_actions, model_type=model_type
        )

    def _prepare_d4rl(
        *, raw_chunk_actions: Any, action_dim: Any, model_type: str, **_kwargs: Any
    ) -> Any:
        from rlinf.envs.action_utils import prepare_actions_for_d4rl

        return prepare_actions_for_d4rl(
            raw_chunk_actions=raw_chunk_actions,
            action_dim=action_dim,
            model_type=model_type,
        )

    def _prepare_roboverse(
        *, raw_chunk_actions: Any, model_type: str, **_kwargs: Any
    ) -> Any:
        from rlinf.envs.action_utils import prepare_actions_for_roboverse

        return prepare_actions_for_roboverse(
            raw_chunk_actions=raw_chunk_actions, model_type=model_type
        )

    def _prepare_polaris(
        *, raw_chunk_actions: Any, model_type: str, **_kwargs: Any
    ) -> Any:
        from rlinf.envs.action_utils import prepare_actions_for_polaris

        return prepare_actions_for_polaris(
            raw_chunk_actions=raw_chunk_actions, model_type=model_type
        )

    def _prepare_dexjoco(*, raw_chunk_actions: Any, **_kwargs: Any) -> Any:
        from rlinf.envs.action_utils import prepare_actions_for_dexjoco

        return prepare_actions_for_dexjoco(raw_chunk_actions=raw_chunk_actions)

    def _prepare_robolab(
        *, raw_chunk_actions: Any, model_type: str, **_kwargs: Any
    ) -> Any:
        from rlinf.envs.action_utils import prepare_actions_for_robolab

        return prepare_actions_for_robolab(
            raw_chunk_actions=raw_chunk_actions, model_type=model_type
        )

    def _prepare_simple(*, raw_chunk_actions: Any, **_kwargs: Any) -> Any:
        from rlinf.envs.action_utils import prepare_actions_for_simple

        return prepare_actions_for_simple(raw_chunk_actions)

    SupportedEnvType.MANISKILL = register_env(
        "maniskill",
        _load_maniskill,
        prepare_actions=_prepare_maniskill,
        validate_cfg=_validate_maniskill_cfg,
        force=True,
    )
    SupportedEnvType.MANISKILL_RLT = register_env(
        "maniskill_rlt",
        _load_maniskill_rlt,
        prepare_actions=_prepare_maniskill,
        force=True,
    )
    SupportedEnvType.LIBERO = register_env(
        "libero", _load_libero, prepare_actions=_prepare_libero, force=True
    )
    SupportedEnvType.ROBOTWIN = register_env("robotwin", _load_robotwin, force=True)
    SupportedEnvType.ROBODOJO = register_env(
        "robodojo", _load_robodojo, supports_offload=False, force=True
    )
    SupportedEnvType.ISAACLAB = register_env(
        "isaaclab", _load_isaaclab, prepare_actions=_prepare_isaaclab, force=True
    )
    SupportedEnvType.METAWORLD = register_env(
        "metaworld", _load_metaworld, prepare_actions=_prepare_metaworld, force=True
    )
    SupportedEnvType.BEHAVIOR = register_env(
        "behavior", _load_behavior, validate_cfg=_validate_behavior_cfg, force=True
    )
    SupportedEnvType.CALVIN = register_env(
        "calvin", _load_calvin, prepare_actions=_prepare_calvin, force=True
    )
    SupportedEnvType.ROBOCASA = register_env(
        "robocasa", _load_robocasa, prepare_actions=_prepare_robocasa, force=True
    )
    SupportedEnvType.ROBOCASA365 = register_env(
        "robocasa365",
        _load_robocasa365,
        prepare_actions=_prepare_robocasa365,
        force=True,
    )
    SupportedEnvType.REAL = register_env("real", _load_real, force=True)
    SupportedEnvType.FRANKASIM = register_env(
        "frankasim", _load_frankasim, prepare_actions=_prepare_frankasim, force=True
    )
    SupportedEnvType.HABITAT = register_env("habitat", _load_habitat, force=True)
    SupportedEnvType.WORLD_MODEL = register_env(
        "world_model",
        _load_world_model,
        prepare_actions=_prepare_world_model,
        validate_cfg=_validate_world_model_cfg,
        force=True,
    )
    SupportedEnvType.GENESIS = register_env(
        "genesis", _load_genesis, prepare_actions=_prepare_genesis, force=True
    )
    SupportedEnvType.EMBODICHAIN = register_env(
        "embodichain", _load_embodichain, force=True
    )
    SupportedEnvType.ROBOVERSE = register_env(
        "roboverse", _load_roboverse, prepare_actions=_prepare_roboverse, force=True
    )
    SupportedEnvType.GENIESIM = register_env("geniesim", _load_geniesim, force=True)
    SupportedEnvType.D4RL = register_env(
        "d4rl", _load_d4rl, prepare_actions=_prepare_d4rl, force=True
    )
    SupportedEnvType.MUJOCO_WARP = register_env(
        "mujoco_warp", _load_mujoco_warp, force=True
    )
    SupportedEnvType.DIFFUSION = register_env("diffusion", _load_diffusion, force=True)
    SupportedEnvType.POLARIS = register_env(
        "polaris", _load_polaris, prepare_actions=_prepare_polaris, force=True
    )
    SupportedEnvType.DEXJOCO = register_env(
        "dexjoco", _load_dexjoco, prepare_actions=_prepare_dexjoco, force=True
    )
    SupportedEnvType.ROBOLAB = register_env(
        "robolab",
        _load_robolab,
        prepare_actions=_prepare_robolab,
        supports_offload=False,
        force=True,
    )
    SupportedEnvType.SIMPLE = register_env(
        "simple", _load_simple, prepare_actions=_prepare_simple, force=True
    )
    SupportedEnvType.G1_MIMIC = register_env("g1_mimic", _load_g1_mimic, force=True)


_register_builtin_envs()
