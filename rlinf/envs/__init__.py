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
import warnings
from typing import Any, Callable, ClassVar, Optional

from rlinf.utils.robosuite_compat import install_robosuite_egl_device_shim

# Must run before any simulator is imported, in worker processes and in the
# simulator subprocesses they spawn alike. See ``rlinf.utils.robosuite_compat``.
install_robosuite_egl_device_shim()

_LOADING_EXT_MODULE = False


def _load_extension_module() -> None:
    global _LOADING_EXT_MODULE
    if _LOADING_EXT_MODULE:
        return
    _LOADING_EXT_MODULE = True
    try:
        from rlinf.scheduler.cluster import load_user_extension_module

        load_user_extension_module()
    finally:
        _LOADING_EXT_MODULE = False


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
    def register(cls, value: str, force: bool = False) -> SupportedEnvType:
        """Register ``value`` and return its singleton :class:`SupportedEnvType`.

        Args:
            value: Non-empty environment type name (for example ``"point_reach"``).
            force: When ``True``, reuse an already-registered value instead of
                raising ``ValueError``.

        Returns:
            The cached :class:`SupportedEnvType` instance for ``value``.

        Raises:
            ValueError: If ``value`` is empty, not a string, or already registered
                when ``force=False``.
        """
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


SupportedEnvType.MANISKILL = SupportedEnvType.register("maniskill", force=True)
SupportedEnvType.MANISKILL_RLT = SupportedEnvType.register("maniskill_rlt", force=True)
SupportedEnvType.LIBERO = SupportedEnvType.register("libero", force=True)
SupportedEnvType.ROBOTWIN = SupportedEnvType.register("robotwin", force=True)
SupportedEnvType.ROBODOJO = SupportedEnvType.register("robodojo", force=True)
SupportedEnvType.ISAACLAB = SupportedEnvType.register("isaaclab", force=True)
SupportedEnvType.METAWORLD = SupportedEnvType.register("metaworld", force=True)
SupportedEnvType.BEHAVIOR = SupportedEnvType.register("behavior", force=True)
SupportedEnvType.CALVIN = SupportedEnvType.register("calvin", force=True)
SupportedEnvType.ROBOCASA = SupportedEnvType.register("robocasa", force=True)
SupportedEnvType.ROBOCASA365 = SupportedEnvType.register("robocasa365", force=True)
SupportedEnvType.REAL = SupportedEnvType.register("real", force=True)
SupportedEnvType.FRANKASIM = SupportedEnvType.register("frankasim", force=True)
SupportedEnvType.HABITAT = SupportedEnvType.register("habitat", force=True)
SupportedEnvType.WORLD_MODEL = SupportedEnvType.register("world_model", force=True)
SupportedEnvType.GENESIS = SupportedEnvType.register("genesis", force=True)
SupportedEnvType.EMBODICHAIN = SupportedEnvType.register("embodichain", force=True)
SupportedEnvType.ROBOVERSE = SupportedEnvType.register("roboverse", force=True)
SupportedEnvType.GENIESIM = SupportedEnvType.register("geniesim", force=True)
SupportedEnvType.D4RL = SupportedEnvType.register("d4rl", force=True)
SupportedEnvType.MUJOCO_WARP = SupportedEnvType.register("mujoco_warp", force=True)
SupportedEnvType.DIFFUSION = SupportedEnvType.register("diffusion", force=True)
SupportedEnvType.POLARIS = SupportedEnvType.register("polaris", force=True)
SupportedEnvType.DEXJOCO = SupportedEnvType.register("dexjoco", force=True)
SupportedEnvType.ROBOLAB = SupportedEnvType.register("robolab", force=True)
SupportedEnvType.SIMPLE = SupportedEnvType.register("simple", force=True)
SupportedEnvType.G1_MIMIC = SupportedEnvType.register("g1_mimic", force=True)

EnvClassLoader = Callable[[Any], type]
EnvActionPreparer = Callable[..., Any]
EnvCfgValidator = Callable[[Any, str, Any], None]


@dataclasses.dataclass(frozen=True)
class EnvSpec:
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


_ENV_REGISTRY: dict[str, EnvSpec] = {}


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

    Call this at module import time or from the ``register()`` hook of
    ``RLINF_EXT_MODULE`` so every Ray worker process registers the same
    environment before validating configs or creating env workers.

    Args:
        env_type: Non-empty environment type name matched against
            ``env.train.env_type`` and ``env.eval.env_type``.
        env_cls_or_loader: Either a ``gym.Env`` subclass or a lazy loader
            callable ``loader(env_cfg) -> env_cls`` so optional simulator
            dependencies are imported only when selected.
        prepare_actions: Optional callable overriding action formatting in
            ``rlinf.envs.action_utils.prepare_actions``. Receives keyword
            arguments ``raw_chunk_actions``, ``model_type``,
            ``num_action_chunks``, ``action_dim``, ``action_scale``,
            ``policy``, and ``env_cfg``.
        validate_cfg: Optional callable invoked by ``validate_embodied_cfg``
            with ``(cfg, env_path, env_cfg)`` for each matching train or eval
            environment config.
        supports_offload: Whether ``enable_offload=True`` is valid for this
            environment. Set ``False`` for simulators that cannot suspend and
            resume.
        force: When ``True``, replace an existing built-in or previously
            registered environment type.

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
    if not force and (env_type in SupportedEnvType.envs or env_type in _ENV_REGISTRY):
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

    env_kind = SupportedEnvType.register(env_type, force=force)
    _ENV_REGISTRY[env_type] = EnvSpec(
        env_type=env_type,
        loader=loader,
        prepare_actions=prepare_actions,
        validate_cfg=validate_cfg,
        supports_offload=supports_offload,
    )
    return env_kind


def get_env_spec(env_type: str | SupportedEnvType) -> Optional[EnvSpec]:
    """Return the :class:`EnvSpec` registered for ``env_type``, or ``None``.

    Built-in environments that are not overridden through :func:`register_env`
    return ``None``.
    """
    key = env_type.value if isinstance(env_type, SupportedEnvType) else env_type
    if not isinstance(key, str):
        return None
    return _ENV_REGISTRY.get(key)


def get_env_cls(env_type: str | SupportedEnvType, env_cfg: Any = None) -> type:
    """Resolve the environment class for ``env_type``.

    Loads ``RLINF_EXT_MODULE`` when set, checks environments registered through
    :func:`register_env`, and falls back to RLinf's built-in simulators.

    Args:
        env_type: Environment type name (for example ``"maniskill"`` or
            ``"libero"``) or :class:`SupportedEnvType` instance.
        env_cfg: Optional environment configuration forwarded to registered
            loaders and config-dependent built-in environments (such as
            ``"maniskill"``, ``"isaaclab"``, and ``"g1_mimic"``).

    Returns:
        Environment class corresponding to ``env_type``.
    """
    _load_extension_module()
    env_type = SupportedEnvType(env_type)
    env_spec = _ENV_REGISTRY.get(env_type.value)
    if env_spec is not None:
        return env_spec.loader(env_cfg)

    if env_type == SupportedEnvType.MANISKILL:
        if env_cfg.get("enable_offload", False):
            from rlinf.envs.sim.maniskill.maniskill_offload_env import (
                ManiskillOffloadEnv,
            )

            return ManiskillOffloadEnv
        else:
            from rlinf.envs.sim.maniskill.maniskill_env import ManiskillEnv

            return ManiskillEnv
    elif env_type == SupportedEnvType.MANISKILL_RLT:
        from rlinf.envs.sim.maniskill.maniskill_rlt_env import ManiskillRLTEnv

        return ManiskillRLTEnv
    elif env_type == SupportedEnvType.LIBERO:
        from rlinf.envs.sim.libero.libero_env import LiberoEnv

        return LiberoEnv
    elif env_type == SupportedEnvType.ROBOTWIN:
        from rlinf.envs.sim.robotwin.robotwin_env import RoboTwinEnv

        return RoboTwinEnv
    elif env_type == SupportedEnvType.ROBODOJO:
        from rlinf.envs.sim.robodojo.robodojo_env import RoboDojoEnv

        return RoboDojoEnv
    elif env_type == SupportedEnvType.ISAACLAB:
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
    elif env_type == SupportedEnvType.METAWORLD:
        from rlinf.envs.sim.metaworld.metaworld_env import MetaWorldEnv

        return MetaWorldEnv
    elif env_type == SupportedEnvType.BEHAVIOR:
        from rlinf.envs.sim.behavior.behavior_env import BehaviorEnv

        return BehaviorEnv
    elif env_type == SupportedEnvType.CALVIN:
        from rlinf.envs.sim.calvin.calvin_gym_env import CalvinEnv

        return CalvinEnv
    elif env_type == SupportedEnvType.ROBOCASA:
        from rlinf.envs.sim.robocasa.robocasa_env import RobocasaEnv

        return RobocasaEnv
    elif env_type == SupportedEnvType.ROBOCASA365:
        from rlinf.envs.sim.robocasa365.robocasa365_env import Robocasa365Env

        return Robocasa365Env
    elif env_type == SupportedEnvType.REAL:
        from rlinf.envs.real import RealWorldEnv

        return RealWorldEnv
    elif env_type == SupportedEnvType.WORLD_MODEL:
        from rlinf.envs.sim.world_model import WorldModelEnv

        return WorldModelEnv
    elif env_type == SupportedEnvType.HABITAT:
        from rlinf.envs.sim.habitat.habitat_env import HabitatEnv

        return HabitatEnv
    elif env_type == SupportedEnvType.FRANKASIM:
        from rlinf.envs.sim.frankasim.frankasim_env import FrankaSimEnv

        return FrankaSimEnv
    elif env_type == SupportedEnvType.GENESIS:
        from rlinf.envs.sim.genesis.genesis_env import GenesisEnv

        return GenesisEnv
    elif env_type == SupportedEnvType.EMBODICHAIN:
        from rlinf.envs.sim.embodichain.embodichain_env import EmbodiChainEnv

        return EmbodiChainEnv
    elif env_type == SupportedEnvType.ROBOVERSE:
        from rlinf.envs.sim.roboverse.roboverse_env import RoboVerseEnv

        return RoboVerseEnv
    elif env_type == SupportedEnvType.GENIESIM:
        from rlinf.envs.sim.geniesim.geniesim_env import GenieSimEnv

        return GenieSimEnv
    elif env_type == SupportedEnvType.D4RL:
        from rlinf.envs.sim.d4rl.d4rl_env import D4RLEnv

        return D4RLEnv
    elif env_type == SupportedEnvType.MUJOCO_WARP:
        from rlinf.envs.sim.mujoco_warp.mujoco_warp_env import MujocoWarpEnv

        return MujocoWarpEnv
    elif env_type == SupportedEnvType.DIFFUSION:
        from rlinf.envs.sim.diffusion.generation_env import GenerationEnv

        return GenerationEnv
    elif env_type == SupportedEnvType.POLARIS:
        from rlinf.envs.sim.polaris.polaris_env import PolarisEnv

        return PolarisEnv
    elif env_type == SupportedEnvType.DEXJOCO:
        from rlinf.envs.sim.dexjoco.dexjoco_env import DexJoCoEnv

        return DexJoCoEnv
    elif env_type == SupportedEnvType.ROBOLAB:
        from rlinf.envs.sim.robolab.robolab_env import RoboLabEnv

        return RoboLabEnv
    elif env_type == SupportedEnvType.SIMPLE:
        from rlinf.envs.sim.simple.simple_env import SimpleEnv

        return SimpleEnv
    elif env_type == SupportedEnvType.G1_MIMIC:
        if env_cfg is not None and env_cfg.get("eval_tasks", None):
            from rlinf.envs.sim.g1_mimic.g1_mimic_eval_env import G1MimicEvalEnv

            return G1MimicEvalEnv
        from rlinf.envs.sim.g1_mimic.g1_mimic_env import G1MimicEnv

        return G1MimicEnv
    else:
        raise NotImplementedError(f"Environment type {env_type} not implemented")
