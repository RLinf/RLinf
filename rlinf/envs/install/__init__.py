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

"""Declarative environment manifests and isolated installation under ``--dir``."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .manifest import EnvManifest, EnvMode, ResourceSpec
from .manifests import BuiltinManifestCatalog

_INSTALLER_EXPORTS = (
    "EnvInstallPlan",
    "EnvInstaller",
    "EnvRegistryStore",
    "HostFacts",
    "InstalledEnvRecord",
    "VerifyReport",
)


def __getattr__(name: str) -> Any:
    if name in _INSTALLER_EXPORTS:
        module = import_module(".installer", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BuiltinManifestCatalog",
    "EnvManifest",
    "EnvMode",
    "ResourceSpec",
    *_INSTALLER_EXPORTS,
]
