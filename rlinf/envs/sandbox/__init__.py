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

"""Unified pluggable Sandbox classes and registry."""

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
from .desktop import LiteDesktopSandbox, RedroidSandbox
from .envd import EnvdClient
from .nono import NonoSandbox
from .registry import SandboxRegistry
from .remote import AdbSandbox, CloudSandbox, K8sSandbox, RemoteSandbox
from .venv import VenvSandbox
from .vm import (
    CrosvmSandbox,
    FirecrackerSandbox,
    QemuSandbox,
    QMPClient,
    SnapshotRef,
    SnapshotStore,
    UDSHttpClient,
    VMSandboxBase,
    VsockCIDAllocator,
)

__all__ = [
    "AdbSandbox",
    "ArtifactRef",
    "BwrapSandbox",
    "CloudSandbox",
    "CoWWorkspaceMixin",
    "ContainerSandbox",
    "CrosvmSandbox",
    "EnvdClient",
    "ExecResult",
    "FirecrackerSandbox",
    "IsolationLevel",
    "K8sSandbox",
    "LeaseSpec",
    "LiteDesktopSandbox",
    "LocalWorkspaceSandbox",
    "NonoSandbox",
    "ProcessGroupMixin",
    "QMPClient",
    "QemuSandbox",
    "RedroidSandbox",
    "RemoteSandbox",
    "Sandbox",
    "SandboxCapabilities",
    "SandboxRegistry",
    "SnapshotRef",
    "SnapshotStore",
    "UDSHttpClient",
    "VMSandboxBase",
    "VenvSandbox",
    "VsockCIDAllocator",
]
