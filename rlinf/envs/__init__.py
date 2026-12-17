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

"""Public API for RLinf environments, sandboxes, registry, installer, and serving."""

from __future__ import annotations

import importlib
from enum import Enum
from typing import TYPE_CHECKING, Any

from rlinf.utils.robosuite_compat import install_robosuite_egl_device_shim

# Must run before any simulator is imported, in worker processes and in the
# simulator subprocesses they spawn alike. See ``rlinf.utils.robosuite_compat``.
install_robosuite_egl_device_shim()

if TYPE_CHECKING:
    from .env import Env, EnvPhase, EvalResult, ShardConfig
    from .install import (
        EnvInstaller,
        EnvInstallPlan,
        EnvManifest,
        EnvMode,
        EnvRegistryStore,
        HostFacts,
        InstalledEnvRecord,
        ResourceSpec,
        VerifyReport,
    )
    from .registry import EnvRegistry, register_env
    from .sandbox import (
        ArtifactRef,
        BwrapSandbox,
        ContainerSandbox,
        ExecResult,
        IsolationLevel,
        LeaseSpec,
        LocalWorkspaceSandbox,
        NonoSandbox,
        ProcessEnvGroup,
        ProcessSandbox,
        Sandbox,
        SandboxCapabilities,
        SandboxRegistry,
        VenvSandbox,
        per_env,
    )
    from .serving import (
        EnvClient,
        EnvServer,
        OpenEnvAdapter,
        OpenEnvState,
        SyncEnvClient,
        ToolResult,
        ToolSchema,
    )
    from .vector_env import BatchVectorEnv, VectorEnv


class SupportedEnvType(Enum):
    """Built-in embodied environment type names (compatibility facade over :class:`EnvRegistry`)."""

    MANISKILL = "maniskill"
    MANISKILL_RLT = "maniskill_rlt"
    LIBERO = "libero"
    ROBOTWIN = "robotwin"
    ROBODOJO = "robodojo"
    ISAACLAB = "isaaclab"
    METAWORLD = "metaworld"
    BEHAVIOR = "behavior"
    CALVIN = "calvin"
    ROBOCASA = "robocasa"
    ROBOCASA365 = "robocasa365"
    REAL = "real"
    FRANKASIM = "frankasim"
    HABITAT = "habitat"
    WORLD_MODEL = "world_model"
    GENESIS = "genesis"
    EMBODICHAIN = "embodichain"
    ROBOVERSE = "roboverse"
    GENIESIM = "geniesim"
    D4RL = "d4rl"
    MUJOCO_WARP = "mujoco_warp"
    DIFFUSION = "diffusion"
    POLARIS = "polaris"
    DEXJOCO = "dexjoco"
    ROBOLAB = "robolab"
    SIMPLE = "simple"
    G1_MIMIC = "g1_mimic"

    @classmethod
    def _missing_(cls, value: object) -> SupportedEnvType | None:
        """Accept retired environment spellings mapped by :func:`resolve_env_alias`."""
        from .builtins import resolve_env_alias

        canonical = resolve_env_alias(value)
        if canonical != value:
            for member in cls:
                if member.value == canonical:
                    return member
        return None


def get_env_cls(
    env_type: str | SupportedEnvType, env_cfg: Any = None, *, env_dir: Any = None
):
    """Resolve the environment class or factory registered under ``env_type``.

    Args:
        env_type: Registered environment name (e.g., ``"maniskill"``, ``"libero"``).
        env_cfg: Optional environment configuration passed to config-aware resolvers.
        env_dir: Optional isolated install directory holding ``registry.json``.

    Returns:
        Environment class or factory corresponding to ``env_type``.
    """
    from .registry import EnvRegistry

    try:
        manifest = EnvRegistry.get(env_type, env_dir=env_dir)
    except KeyError as exc:
        raise ValueError(
            f"{env_type!r} is not a registered environment in EnvRegistry."
        ) from exc
    return manifest.resolve_env_cls(env_cfg)


_LAZY_EXPORTS: dict[str, str] = {
    # env contracts
    "BatchVectorEnv": ".vector_env",
    "Env": ".env",
    "EnvPhase": ".env",
    "EvalResult": ".env",
    "ShardConfig": ".env",
    "VectorEnv": ".vector_env",
    # server & client
    "EnvClient": ".serving.client",
    "EnvServer": ".serving.server",
    "SyncEnvClient": ".serving.client",
    # openenv
    "OpenEnvAdapter": ".serving.openenv",
    "OpenEnvState": ".serving.openenv",
    "ToolResult": ".serving.openenv",
    "ToolSchema": ".serving.openenv",
    # registry
    "EnvRegistry": ".registry",
    "register_env": ".registry",
    # install
    "EnvInstallPlan": ".install",
    "EnvInstaller": ".install",
    "EnvManifest": ".install",
    "EnvMode": ".install",
    "EnvRegistryStore": ".install",
    "HostFacts": ".install",
    "InstalledEnvRecord": ".install",
    "ResourceSpec": ".install",
    "VerifyReport": ".install",
    # sandboxes & process groups
    "ArtifactRef": ".sandbox",
    "BwrapSandbox": ".sandbox",
    "ContainerSandbox": ".sandbox",
    "ExecResult": ".sandbox",
    "IsolationLevel": ".sandbox",
    "LeaseSpec": ".sandbox",
    "LocalWorkspaceSandbox": ".sandbox",
    "NonoSandbox": ".sandbox",
    "ProcessEnvGroup": ".sandbox",
    "ProcessSandbox": ".sandbox",
    "Sandbox": ".sandbox",
    "SandboxCapabilities": ".sandbox",
    "SandboxRegistry": ".sandbox",
    "VenvSandbox": ".sandbox",
    "per_env": ".sandbox",
}

__all__ = [
    "ArtifactRef",
    "BatchVectorEnv",
    "BwrapSandbox",
    "ContainerSandbox",
    "Env",
    "EnvClient",
    "EnvInstallPlan",
    "EnvInstaller",
    "EnvManifest",
    "EnvMode",
    "EnvPhase",
    "EnvRegistry",
    "EnvRegistryStore",
    "EnvServer",
    "EvalResult",
    "ExecResult",
    "HostFacts",
    "InstalledEnvRecord",
    "IsolationLevel",
    "LeaseSpec",
    "LocalWorkspaceSandbox",
    "NonoSandbox",
    "OpenEnvAdapter",
    "OpenEnvState",
    "ProcessEnvGroup",
    "ProcessSandbox",
    "ResourceSpec",
    "Sandbox",
    "SandboxCapabilities",
    "SandboxRegistry",
    "ShardConfig",
    "SupportedEnvType",
    "SyncEnvClient",
    "ToolResult",
    "ToolSchema",
    "VectorEnv",
    "VenvSandbox",
    "VerifyReport",
    "get_env_cls",
    "per_env",
    "register_env",
]


def __getattr__(name: str) -> Any:
    """Resolve environment runtime and sandbox exports lazily (zero torch/ray)."""
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(mod_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
