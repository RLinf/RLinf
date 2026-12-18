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

"""Pure-Python sandbox isolation backends, registry, and lazy process-group exports."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from .base import (
    ArtifactRef,
    CoWWorkspaceMixin,
    ExecResult,
    IsolationLevel,
    LeaseSpec,
    LocalWorkspaceSandbox,
    ProcessGroupMixin,
    Sandbox,
    SandboxCapabilities,
)
from .bwrap import BwrapSandbox
from .container import ContainerSandbox
from .nono import NonoSandbox
from .registry import SandboxRegistry
from .venv import VenvSandbox

if TYPE_CHECKING:
    from .process import OffloadMode, ProcessEnvGroup, StartMethod, per_env

_LAZY_EXPORTS: dict[str, str] = {
    "OffloadMode": ".process",
    "ProcessEnvGroup": ".process",
    "StartMethod": ".process",
    "per_env": ".process",
}

__all__ = [
    "ArtifactRef",
    "BwrapSandbox",
    "CoWWorkspaceMixin",
    "ContainerSandbox",
    "ExecResult",
    "IsolationLevel",
    "LeaseSpec",
    "LocalWorkspaceSandbox",
    "NonoSandbox",
    "OffloadMode",
    "ProcessEnvGroup",
    "ProcessGroupMixin",
    "Sandbox",
    "SandboxCapabilities",
    "SandboxRegistry",
    "StartMethod",
    "VenvSandbox",
    "per_env",
]


def __getattr__(name: str) -> Any:
    """Resolve process-group exports lazily so sandbox imports stay pure Python."""
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(mod_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
