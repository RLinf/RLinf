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

"""Accelerator managers and lightweight graphics capability probes."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .accelerator import (
        Accelerator,
        AcceleratorManager,
        AcceleratorType,
        AcceleratorUtil,
        DeviceIpcRuntime,
        ProfileConfig,
    )
    from .amd_gpu import AMDGPUManager, RocprofSysConfig
    from .ascend_npu import AscendNPUManager
    from .biren_supa import BirenSUPAManager
    from .graphics import has_nvidia_hardware_graphics
    from .iluvatar_gpu import IluvatarGPUManager
    from .intel_gpu import IntelGPUManager
    from .kunlun_xpu import KunlunXPUManager
    from .metax_gpu import METAXGPUManager
    from .musa_gpu import MUSAGPUManager
    from .nvidia_gpu import NsightConfig, NvidiaGPUManager

_BUILTIN_MANAGER_MODULES: tuple[str, ...] = (
    ".amd_gpu",
    ".ascend_npu",
    ".biren_supa",
    ".iluvatar_gpu",
    ".intel_gpu",
    ".kunlun_xpu",
    ".metax_gpu",
    ".musa_gpu",
    ".nvidia_gpu",
)
_MANAGERS_REGISTERED = False

_EXPORTS: dict[str, tuple[str, str]] = {
    "Accelerator": (".accelerator", "Accelerator"),
    "AcceleratorManager": (".accelerator", "AcceleratorManager"),
    "AcceleratorType": (".accelerator", "AcceleratorType"),
    "AcceleratorUtil": (".accelerator", "AcceleratorUtil"),
    "DeviceIpcRuntime": (".accelerator", "DeviceIpcRuntime"),
    "ProfileConfig": (".accelerator", "ProfileConfig"),
    "AMDGPUManager": (".amd_gpu", "AMDGPUManager"),
    "RocprofSysConfig": (".amd_gpu", "RocprofSysConfig"),
    "AscendNPUManager": (".ascend_npu", "AscendNPUManager"),
    "BirenSUPAManager": (".biren_supa", "BirenSUPAManager"),
    "IluvatarGPUManager": (".iluvatar_gpu", "IluvatarGPUManager"),
    "IntelGPUManager": (".intel_gpu", "IntelGPUManager"),
    "KunlunXPUManager": (".kunlun_xpu", "KunlunXPUManager"),
    "METAXGPUManager": (".metax_gpu", "METAXGPUManager"),
    "MUSAGPUManager": (".musa_gpu", "MUSAGPUManager"),
    "NvidiaGPUManager": (".nvidia_gpu", "NvidiaGPUManager"),
    "NsightConfig": (".nvidia_gpu", "NsightConfig"),
    "has_nvidia_hardware_graphics": (".graphics", "has_nvidia_hardware_graphics"),
}


def _ensure_builtin_managers_registered() -> None:
    """Import all built-in accelerator manager modules once so registration runs."""
    global _MANAGERS_REGISTERED
    if _MANAGERS_REGISTERED:
        return
    _MANAGERS_REGISTERED = True
    for mod_name in _BUILTIN_MANAGER_MODULES:
        importlib.import_module(mod_name, __name__)


def __getattr__(name: str) -> Any:
    """Lazily resolve accelerator exports while preserving manager registration."""
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    if mod_name != ".graphics":
        _ensure_builtin_managers_registered()
    value = getattr(importlib.import_module(mod_name, __name__), attr_name)
    globals()[name] = value
    return value


__all__ = [
    "AcceleratorManager",
    "AcceleratorUtil",
    "Accelerator",
    "AcceleratorType",
    "DeviceIpcRuntime",
    "ProfileConfig",
    "AMDGPUManager",
    "RocprofSysConfig",
    "AscendNPUManager",
    "BirenSUPAManager",
    "IluvatarGPUManager",
    "IntelGPUManager",
    "NvidiaGPUManager",
    "NsightConfig",
    "MUSAGPUManager",
    "KunlunXPUManager",
    "METAXGPUManager",
    "has_nvidia_hardware_graphics",
]
