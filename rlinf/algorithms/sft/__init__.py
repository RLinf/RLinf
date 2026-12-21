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

"""SFT loss interfaces, registry, and built-in SFT losses."""

import rlinf.algorithms.sft.losses  # noqa: F401
from rlinf.algorithms.sft.losses import model_native_sft_loss, resolve_forward_mode
from rlinf.algorithms.sft.registry import (
    SFT_LOSS_REGISTRY,
    ReduceOpName,
    SftEvalOutput,
    SftLossFn,
    SftLossOutput,
    SftLossSpec,
    SftStepContext,
    get_sft_loss_spec,
    has_sft_loss,
    list_sft_losses,
    register_sft_loss,
)

__all__ = [
    "ReduceOpName",
    "SFT_LOSS_REGISTRY",
    "SftEvalOutput",
    "SftLossFn",
    "SftLossOutput",
    "SftLossSpec",
    "SftStepContext",
    "get_sft_loss_spec",
    "has_sft_loss",
    "list_sft_losses",
    "model_native_sft_loss",
    "register_sft_loss",
    "resolve_forward_mode",
]
