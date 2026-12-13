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

"""Unified environment runtime: pools, sessions, serving, installer, and isolation drivers."""

from .drivers import (
    ArtifactRef,
    CoWWorkspaceMixin,
    EnvdClient,
    ExecResult,
    IsolationLevel,
    LeaseSpec,
    LocalWorkspaceInstance,
    ProcessGroupMixin,
    RuntimeCapabilities,
    RuntimeDriver,
    RuntimeInstance,
    RuntimeRegistry,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "EnvInstaller": (".installer", "EnvInstaller"),
    "EnvManifest": (".manifest", "EnvManifest"),
    "EnvPool": (".pool", "EnvPool"),
    "EnvRegistry": (".registry", "EnvRegistry"),
    "EnvServeConfig": (".serve", "EnvServeConfig"),
    "EnvServer": (".serve", "EnvServer"),
    "EnvSession": (".session", "EnvSession"),
    "EnvState": (".session", "EnvState"),
    "EvalResult": (".session", "EvalResult"),
    "OpenEnvAdapter": (".protocols", "OpenEnvAdapter"),
    "ResourceSpec": (".manifest", "ResourceSpec"),
    "StepResult": (".session", "StepResult"),
    "SyncEnvPool": (".pool", "SyncEnvPool"),
    "ToolResult": (".session", "ToolResult"),
    "ToolSchema": (".session", "ToolSchema"),
}


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module_name, attr_name = target
    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value


__all__ = [
    "ArtifactRef",
    "CoWWorkspaceMixin",
    "EnvdClient",
    "ExecResult",
    "IsolationLevel",
    "LeaseSpec",
    "LocalWorkspaceInstance",
    "ProcessGroupMixin",
    "RuntimeCapabilities",
    "RuntimeDriver",
    "RuntimeInstance",
    "RuntimeRegistry",
    *_LAZY_EXPORTS.keys(),
]
