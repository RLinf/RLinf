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

from .accelerator import (
    Accelerator,
    AcceleratorManager,
    AcceleratorType,
    AcceleratorUtil,
    DeviceIpcRuntime,
    ProfileConfig,
)
from .amd_gpu import AMDGPUManager, RocprofSysConfig  # Must be imported to register
from .ascend_npu import AscendNPUManager
from .biren_supa import BirenSUPAManager
from .iluvatar_gpu import IluvatarGPUManager
from .intel_gpu import IntelGPUManager
from .kunlun_xpu import KunlunXPUManager
from .metax_gpu import METAXGPUManager
from .musa_gpu import MUSAGPUManager
from .nvidia_gpu import NsightConfig, NvidiaGPUManager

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
]
