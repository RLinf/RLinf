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

"""FlexRLT pluggable extensions built on top of the core RLT stack.

Layout:
- ``gates/``: pluggable critical-phase routing gates (e.g. STEAM gate,
  ``SteamPhaseHead``, and calibration trace utilities).
- Re-exports FlexRLT extension registration hooks for learners, routing gates,
  and pluggable ``FlexRLTMLPPolicy`` actor/critic heads.
"""

from rlinf.algorithms.flex_rlt.gates import (
    RLT_PHASE_FEATURE_KEY,
    RLTGateTraceWriter,
    RoutingDecision,
    RoutingGate,
    SteamPhaseHead,
    build_routing_gate,
    register_routing_gate,
)
from rlinf.algorithms.rlt.learners.base import RLTAlgorithm, RLTContext
from rlinf.algorithms.rlt.learners.capabilities import RLTAlgorithmRequirements
from rlinf.algorithms.rlt.learners.registry import (
    build_rlt_algorithm,
    register_rlt_algorithm,
)
from rlinf.models.embodiment.mlp_policy.flex_rlt_mlp_policy import FlexRLTMLPPolicy
from rlinf.models.embodiment.mlp_policy.heads import (
    register_prefix_actor,
    register_prefix_critic,
)

__all__ = [
    "RLT_PHASE_FEATURE_KEY",
    "FlexRLTMLPPolicy",
    "RLTAlgorithm",
    "RLTAlgorithmRequirements",
    "RLTContext",
    "RLTGateTraceWriter",
    "RoutingDecision",
    "RoutingGate",
    "SteamPhaseHead",
    "build_rlt_algorithm",
    "build_routing_gate",
    "register_prefix_actor",
    "register_prefix_critic",
    "register_rlt_algorithm",
    "register_routing_gate",
]
