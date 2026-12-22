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
from typing import TYPE_CHECKING, Any

from rlinf.utils.robosuite_compat import install_robosuite_egl_device_shim

# Must run before any simulator is imported, in worker processes and in the
# simulator subprocesses they spawn alike. See ``rlinf.utils.robosuite_compat``.
install_robosuite_egl_device_shim()

if TYPE_CHECKING:
    from .env import (
        ActionContext,
        Env,
        EnvConfigPolicy,
        EnvPhase,
        EvalResult,
        ShardConfig,
    )
    from .install import (
        EnvInstaller,
        EnvInstallPlan,
        EnvManifest,
        EnvRegistryStore,
        HostFacts,
        InstalledEnvRecord,
        LazyEnvLoader,
        ResourceSpec,
        VerifyReport,
    )
    from .process import (
        OffloadMode,
        ProcessConfig,
        StartMethod,
        per_env,
    )
    from .registry import EnvRegistry, register_env
    from .sandbox import (
        ArtifactRef,
        BwrapSandbox,
        ContainerSandbox,
        ExecResult,
        IsolationLevel,
        LeaseSpec,
        LocalSandbox,
        LocalWorkspaceSandbox,
        NonoSandbox,
        ProcessSandbox,
        Sandbox,
        SandboxCapabilities,
        SandboxMode,
        SandboxRegistry,
    )
    from .serving import (
        EnvClient,
        EnvEndpointInfo,
        EnvServer,
        OpenEnvAdapter,
        OpenEnvState,
        SyncEnvClient,
        ToolResult,
        ToolSchema,
    )
    from .shell_env import ShellEnv
    from .vector_env import BatchVectorEnv, VectorEnv
    from .wrappers import (
        WrapperContext,
        WrapperLike,
        WrapperSpec,
        build_wrappers_from_cfg,
    )


_LAZY_EXPORTS: dict[str, str] = {
    # env contracts & built-in pure-Python env
    "ActionContext": ".env",
    "BatchVectorEnv": ".vector_env",
    "Env": ".env",
    "EnvConfigPolicy": ".env",
    "EnvPhase": ".env",
    "EvalResult": ".env",
    "ShardConfig": ".env",
    "ShellEnv": ".shell_env",
    "VectorEnv": ".vector_env",
    # server & client
    "EnvClient": ".serving.client",
    "EnvEndpointInfo": ".serving.client",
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
    "EnvRegistryStore": ".install",
    "HostFacts": ".install",
    "InstalledEnvRecord": ".install",
    "LazyEnvLoader": ".install",
    "ResourceSpec": ".install",
    "VerifyReport": ".install",
    # process config & scatter helpers (shared by BatchVectorEnv & ProcessSandbox)
    "OffloadMode": ".process",
    "ProcessConfig": ".process",
    "StartMethod": ".process",
    "per_env": ".process",
    # sandboxes
    "ArtifactRef": ".sandbox",
    "BwrapSandbox": ".sandbox",
    "ContainerSandbox": ".sandbox",
    "ExecResult": ".sandbox",
    "IsolationLevel": ".sandbox",
    "LeaseSpec": ".sandbox",
    "LocalSandbox": ".sandbox",
    "LocalWorkspaceSandbox": ".sandbox",
    "NonoSandbox": ".sandbox",
    "ProcessSandbox": ".sandbox",
    "Sandbox": ".sandbox",
    "SandboxCapabilities": ".sandbox",
    "SandboxMode": ".sandbox",
    "SandboxRegistry": ".sandbox",
    # wrappers
    "WrapperContext": ".wrappers",
    "WrapperLike": ".wrappers",
    "WrapperSpec": ".wrappers",
    "build_wrappers_from_cfg": ".wrappers",
}

__all__ = [
    "ActionContext",
    "ArtifactRef",
    "BatchVectorEnv",
    "BwrapSandbox",
    "ContainerSandbox",
    "Env",
    "EnvClient",
    "EnvConfigPolicy",
    "EnvEndpointInfo",
    "EnvInstallPlan",
    "EnvInstaller",
    "EnvManifest",
    "EnvPhase",
    "EnvRegistry",
    "EnvRegistryStore",
    "EnvServer",
    "EvalResult",
    "ExecResult",
    "HostFacts",
    "InstalledEnvRecord",
    "IsolationLevel",
    "LazyEnvLoader",
    "LeaseSpec",
    "LocalSandbox",
    "LocalWorkspaceSandbox",
    "NonoSandbox",
    "OffloadMode",
    "OpenEnvAdapter",
    "OpenEnvState",
    "ProcessConfig",
    "ProcessSandbox",
    "ResourceSpec",
    "Sandbox",
    "SandboxCapabilities",
    "SandboxMode",
    "SandboxRegistry",
    "ShardConfig",
    "ShellEnv",
    "StartMethod",
    "SyncEnvClient",
    "ToolResult",
    "ToolSchema",
    "VectorEnv",
    "VerifyReport",
    "WrapperContext",
    "WrapperLike",
    "WrapperSpec",
    "build_wrappers_from_cfg",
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
