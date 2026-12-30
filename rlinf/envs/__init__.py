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
    from .agent_env import AgentEnv, ToolArgumentError, ToolResult, ToolSpec, tool
    from .env import (
        ActionContext,
        Env,
        EnvConfigPolicy,
        EvalResult,
        SandboxedEnv,
        SandboxMode,
        ShardConfig,
        local_only,
    )
    from .host import HostCapabilities
    from .install import EnvInstaller
    from .manifest import EnvManifest, LazyEnvLoader, ResourceSpec
    from .process import (
        OffloadMode,
        ProcessConfig,
        StartMethod,
        per_env,
    )
    from .registry import EnvRegistry, register_env
    from .sandbox import (
        BwrapSandbox,
        ContainerSandbox,
        ExecResult,
        IsolationLevel,
        LocalSandbox,
        LocalWorkspaceSandbox,
        NonoSandbox,
        ProcessSandbox,
        Sandbox,
        SandboxCapabilities,
        SandboxRegistry,
        SandboxSpec,
    )
    from .serving import (
        EnvClient,
        EnvServer,
        OpenEnvAdapter,
        SyncEnvClient,
    )
    from .shell import ShellEnv
    from .vector_env import BatchVectorEnv, VectorEnv
    from .wrappers import (
        WrapperContext,
        WrapperSpec,
        build_wrappers_from_cfg,
    )


_LAZY_EXPORTS: dict[str, str] = {
    # env contracts & built-in pure-Python env
    "ActionContext": ".env",
    "AgentEnv": ".agent_env",
    "BatchVectorEnv": ".vector_env",
    "Env": ".env",
    "EnvConfigPolicy": ".env",
    "EvalResult": ".env",
    "SandboxedEnv": ".env",
    "SandboxMode": ".env",
    "ShardConfig": ".env",
    "ShellEnv": ".shell",
    "ToolArgumentError": ".agent_env",
    "ToolResult": ".agent_env",
    "ToolSpec": ".agent_env",
    "VectorEnv": ".vector_env",
    "local_only": ".env",
    "tool": ".agent_env",
    # manifest & registry
    "EnvManifest": ".manifest",
    "EnvRegistry": ".registry",
    "LazyEnvLoader": ".manifest",
    "ResourceSpec": ".manifest",
    "register_env": ".registry",
    # host capabilities & installer
    "EnvInstaller": ".install",
    "HostCapabilities": ".host",
    # server, client & openenv
    "EnvClient": ".serving.client",
    "EnvServer": ".serving.server",
    "OpenEnvAdapter": ".serving.openenv",
    "SyncEnvClient": ".serving.client",
    # process config & scatter helpers
    "OffloadMode": ".process",
    "ProcessConfig": ".process",
    "StartMethod": ".process",
    "per_env": ".process",
    # sandboxes
    "BwrapSandbox": ".sandbox",
    "ContainerSandbox": ".sandbox",
    "ExecResult": ".sandbox",
    "IsolationLevel": ".sandbox",
    "LocalSandbox": ".sandbox",
    "LocalWorkspaceSandbox": ".sandbox",
    "NonoSandbox": ".sandbox",
    "ProcessSandbox": ".sandbox",
    "Sandbox": ".sandbox",
    "SandboxCapabilities": ".sandbox",
    "SandboxRegistry": ".sandbox",
    "SandboxSpec": ".sandbox",
    # wrappers
    "WrapperContext": ".wrappers",
    "WrapperSpec": ".wrappers",
    "build_wrappers_from_cfg": ".wrappers",
}

__all__ = [
    "ActionContext",
    "AgentEnv",
    "BatchVectorEnv",
    "BwrapSandbox",
    "ContainerSandbox",
    "Env",
    "EnvClient",
    "EnvConfigPolicy",
    "EnvInstaller",
    "EnvManifest",
    "EnvRegistry",
    "EnvServer",
    "EvalResult",
    "ExecResult",
    "HostCapabilities",
    "IsolationLevel",
    "LazyEnvLoader",
    "LocalSandbox",
    "LocalWorkspaceSandbox",
    "NonoSandbox",
    "OffloadMode",
    "OpenEnvAdapter",
    "ProcessConfig",
    "ProcessSandbox",
    "ResourceSpec",
    "Sandbox",
    "SandboxCapabilities",
    "SandboxMode",
    "SandboxRegistry",
    "SandboxSpec",
    "SandboxedEnv",
    "ShardConfig",
    "ShellEnv",
    "StartMethod",
    "SyncEnvClient",
    "ToolArgumentError",
    "ToolResult",
    "ToolSpec",
    "VectorEnv",
    "WrapperContext",
    "WrapperSpec",
    "build_wrappers_from_cfg",
    "local_only",
    "per_env",
    "register_env",
    "tool",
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
