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

"""Pure-Python sandbox isolation backends and registry."""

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
from .process import (
    OffloadMode,
    ProcessEnvGroup,
    ProcessSandbox,
    StartMethod,
    per_env,
)
from .registry import SandboxRegistry
from .venv import VenvSandbox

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
    "ProcessSandbox",
    "Sandbox",
    "SandboxCapabilities",
    "SandboxRegistry",
    "StartMethod",
    "VenvSandbox",
    "per_env",
]
