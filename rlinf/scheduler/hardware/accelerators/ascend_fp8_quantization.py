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

"""torchao-ascend providers for dense and grouped FP8 actor training."""

from __future__ import annotations

from typing import Any, Callable

import torch


def load_dense_fp8_backend(
    recipe: str,
    *,
    rowwise_round_scales_to_power_of_two: bool,
    hifloat8_range: tuple[float, float, float],
    mxfp8_quant_mode: str,
) -> tuple[Callable[..., None], Any]:
    """Load the torchao-ascend dense FP8 recipe and its quantizer."""
    # Importing torchao_ascend first activates its handlers and patches torchao.
    import torchao_ascend  # noqa: F401
    from torchao.quantization import quantize_

    if recipe in ("rowwise", "blockwise"):
        from torchao_ascend.features.training.fp8 import FP8LinearConfig

        kwargs: dict[str, Any] = {"recipe": recipe}
        if recipe == "rowwise":
            kwargs["round_scales_to_power_of_2"] = rowwise_round_scales_to_power_of_two
        return quantize_, FP8LinearConfig(**kwargs)
    if recipe == "hifloat8":
        from torchao_ascend.features.training.hifloat8 import (
            HiFloat8Config,
            HiFloat8LinearConfig,
        )

        input_max, weight_max, grad_max = hifloat8_range
        linear_config = HiFloat8LinearConfig(
            input_dst_type_max=input_max,
            weight_dst_type_max=weight_max,
            grad_dst_type_max=grad_max,
        )
        return quantize_, HiFloat8Config(linear_config=linear_config)
    if recipe == "mxfp8":
        from torchao_ascend.features.training.mxfp8 import MXFP8LinearConfig

        return quantize_, MXFP8LinearConfig(quant_mode=mxfp8_quant_mode)
    raise ValueError(f"Unsupported quantization recipe {recipe!r}.")


def grouped_fp8_linear(
    inputs: torch.Tensor,
    weight_out_first: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Run one rowwise FP8 grouped GEMM through torchao-ascend's NPU patch."""
    import torchao_ascend  # noqa: F401
    from torchao.prototype.moe_training.fp8_grouped_mm import (
        _to_fp8_rowwise_then_scaled_grouped_mm,
    )

    return _to_fp8_rowwise_then_scaled_grouped_mm(
        inputs,
        weight_out_first.mT,
        offsets,
        out_dtype=inputs.dtype,
        pad_token_groups_for_grouped_mm=False,
    )
