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

"""Pluggable sandbox drivers and isolated instance contracts."""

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
    SandboxDriver,
)
from .bwrap import BwrapSandbox, BwrapSandboxDriver
from .container import ContainerSandbox, ContainerSandboxDriver
from .envd import EnvdClient
from .nono import NonoSandbox, NonoSandboxDriver
from .registry import SandboxRegistry
from .venv import VenvSandbox, VenvSandboxDriver

__all__ = [
    "ArtifactRef",
    "BwrapSandbox",
    "BwrapSandboxDriver",
    "CoWWorkspaceMixin",
    "ContainerSandbox",
    "ContainerSandboxDriver",
    "EnvdClient",
    "ExecResult",
    "IsolationLevel",
    "LeaseSpec",
    "LocalWorkspaceSandbox",
    "NonoSandbox",
    "NonoSandboxDriver",
    "ProcessGroupMixin",
    "Sandbox",
    "SandboxCapabilities",
    "SandboxDriver",
    "SandboxRegistry",
    "VenvSandbox",
    "VenvSandboxDriver",
]
