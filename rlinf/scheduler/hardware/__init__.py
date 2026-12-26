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

"""Hardware discovery and accelerator abstractions for the scheduler."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .accelerators import (
        Accelerator,
        AcceleratorType,
        AcceleratorUtil,
        DeviceIpcRuntime,
        ProfileConfig,
    )
    from .hardware import (
        Hardware,
        HardwareConfig,
        HardwareInfo,
        HardwareResource,
        NodeHardwareConfig,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "Accelerator": (".accelerators", "Accelerator"),
    "AcceleratorType": (".accelerators", "AcceleratorType"),
    "AcceleratorUtil": (".accelerators", "AcceleratorUtil"),
    "DeviceIpcRuntime": (".accelerators", "DeviceIpcRuntime"),
    "ProfileConfig": (".accelerators", "ProfileConfig"),
    "Hardware": (".hardware", "Hardware"),
    "HardwareConfig": (".hardware", "HardwareConfig"),
    "HardwareInfo": (".hardware", "HardwareInfo"),
    "HardwareResource": (".hardware", "HardwareResource"),
    "NodeHardwareConfig": (".hardware", "NodeHardwareConfig"),
}


def __getattr__(name: str) -> Any:
    """Lazily resolve scheduler hardware exports on first attribute access."""
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    value = getattr(importlib.import_module(mod_name, __name__), attr_name)
    globals()[name] = value
    return value


__all__ = [
    "AcceleratorUtil",
    "Accelerator",
    "AcceleratorType",
    "DeviceIpcRuntime",
    "ProfileConfig",
    "Hardware",
    "HardwareConfig",
    "HardwareInfo",
    "HardwareResource",
    "NodeHardwareConfig",
]
