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

"""Declarative manifests and four-stage pure-Python environment installer."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from .manifest import EnvManifest, EnvMode, LazyEnvLoader, ResourceSpec

if TYPE_CHECKING:
    from .installer import (
        EnvInstaller,
        EnvInstallPlan,
        EnvRegistryStore,
        HostFacts,
        InstalledEnvRecord,
        VerifyReport,
    )

_INSTALLER_EXPORTS = frozenset(
    {
        "EnvInstallPlan",
        "EnvInstaller",
        "EnvRegistryStore",
        "HostFacts",
        "InstalledEnvRecord",
        "VerifyReport",
    }
)

__all__ = [
    "EnvInstallPlan",
    "EnvInstaller",
    "EnvManifest",
    "EnvMode",
    "EnvRegistryStore",
    "HostFacts",
    "InstalledEnvRecord",
    "LazyEnvLoader",
    "ResourceSpec",
    "VerifyReport",
]


def __getattr__(name: str) -> Any:
    if name in _INSTALLER_EXPORTS:
        mod = importlib.import_module(".installer", __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
