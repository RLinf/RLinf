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
"""Backward-compatible aliases for dual-Franka TCP rot6d policy transforms."""

from rlinf.models.embodiment.openpi.policies.dual_arm_tcp_rot6d_policy import (
    DualArmTcpRot6dInputs as DualFrankaTcpRot6dInputs,
)
from rlinf.models.embodiment.openpi.policies.dual_arm_tcp_rot6d_policy import (
    DualArmTcpRot6dOutputs as DualFrankaTcpRot6dOutputs,
)

__all__ = ["DualFrankaTcpRot6dInputs", "DualFrankaTcpRot6dOutputs"]
