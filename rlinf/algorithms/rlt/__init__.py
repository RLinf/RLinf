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

"""Core RLT off-policy algorithm package.

Layout:
- ``config.py``: loss-type parsing and top-level RLT feature flags.
- ``learners/``: Stage 2 update rules (``base``, ``ac``, ``td3``, ``registry``, ``capabilities``).
- ``data/``: transition extraction, replay ingestion, stride subsampling, and update scheduling.
- ``rollout/``: rollout runtime orchestration, unified sim/real routing, and expert inference.

FlexRLT pluggable extensions (routing gates, STEAM gate, calibration utilities)
live in :mod:`rlinf.algorithms.flex_rlt`.
"""

from rlinf.algorithms.expert import build_expert_model_config
from rlinf.algorithms.flex_rlt.gates.base import (
    RoutingDecision,
    RoutingGate,
    build_routing_gate,
    register_routing_gate,
)
from rlinf.algorithms.rlt.config import (
    is_rlt_loss,
    parse_rlt_loss_type,
    resolve_rlt_algorithm_name,
)
from rlinf.algorithms.rlt.learners.base import RLTAlgorithm, RLTContext
from rlinf.algorithms.rlt.learners.capabilities import RLTAlgorithmRequirements
from rlinf.algorithms.rlt.learners.registry import (
    build_rlt_algorithm,
    register_rlt_algorithm,
)

__all__ = [
    "RLTAlgorithm",
    "RLTAlgorithmRequirements",
    "RLTContext",
    "RoutingDecision",
    "RoutingGate",
    "build_expert_model_config",
    "build_rlt_algorithm",
    "build_routing_gate",
    "is_rlt_loss",
    "parse_rlt_loss_type",
    "register_rlt_algorithm",
    "register_routing_gate",
    "resolve_rlt_algorithm_name",
]
