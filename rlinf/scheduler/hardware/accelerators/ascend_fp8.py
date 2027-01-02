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

"""Build FP8 projection kernels for Ascend 950."""

import importlib
from collections.abc import Callable

import torch

SUPPORTED_DEVICE_PREFIXES = ("Ascend910_95", "Ascend950")
SUPPORTED_RECIPES = ("mxfp8", "mxfp8_hybrid", "hifp8")
LowPrecisionProjector = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor | None], torch.Tensor
]


def require_supported_device(device_type: str | None, device_name: str | None) -> None:
    """Reject devices without the verified ``torchao_ascend`` recipes."""
    if device_type != "npu":
        raise RuntimeError(
            "fsdp_config.low_precision requires an Ascend NPU device; "
            f"got device_type={device_type!r}."
        )
    if not device_name or not any(
        prefix in device_name for prefix in SUPPORTED_DEVICE_PREFIXES
    ):
        raise RuntimeError(
            "fsdp_config.low_precision requires an Ascend 950 NPU "
            f"(Ascend910_95 or Ascend950), got device_name={device_name!r}."
        )


class TorchAOAscendBackend:
    """Adapter for the ``torchao_ascend`` training recipes."""

    def __init__(self) -> None:
        """Load the Ascend integration before importing torchao."""
        try:
            # torchao_ascend must load before torchao so its NPU patches and
            # recipe namespaces are mounted before the recipe classes resolve.
            torchao_ascend = importlib.import_module("torchao_ascend")
            importlib.import_module("torchao")
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError(
                "fsdp_config.low_precision requires the torchao and torchao-ascend "
                "packages matching the target Ascend 950 image; importing them failed."
            ) from exc
        self._torchao_ascend = torchao_ascend

    def build_projector(self, recipe: str) -> LowPrecisionProjector:
        """Build the selected FP8 linear operator."""
        if recipe == "hifp8":
            config = self._torchao_ascend.hifloat8.HiFloat8LinearConfig(
                input_dst_type_max=15.0,
                weight_dst_type_max=15.0,
                grad_dst_type_max=224.0,
                compute_dtype=torch.bfloat16,
            )
            hifloat8_linear = self._torchao_ascend.hifloat8.hifloat8_linear

            def project_hifp8(
                input: torch.Tensor,
                weight: torch.Tensor,
                bias: torch.Tensor | None,
            ) -> torch.Tensor:
                return hifloat8_linear(input, weight, bias, config=config)

            return project_hifp8
        if recipe in ("mxfp8", "mxfp8_hybrid"):
            config = self._torchao_ascend.mxfp8.MXFP8LinearConfig(
                quant_format="E4M3" if recipe == "mxfp8" else "HYBRID",
                block_size=32,
                quant_mode="jit_quant",
            )
            from torchao.prototype.moe_training.mxfp8_linear import mx_mm
            from torchao.prototype.mx_formats.config import ScaleCalculationMode
            from torchao.quantization.quantize_.common import KernelPreference

            def project(
                input: torch.Tensor,
                weight: torch.Tensor,
                bias: torch.Tensor | None,
            ) -> torch.Tensor:
                output = mx_mm.apply(
                    input,
                    weight,
                    config.get_key_dtype("inputs"),
                    config.get_key_dtype("weight"),
                    config.get_key_dtype("grads"),
                    config.block_size,
                    KernelPreference.AUTO,
                    None,
                    None,
                    ScaleCalculationMode.FLOOR,
                    False,
                    None,
                    config.quant_mode,
                )
                if bias is not None:
                    output = output + bias.to(dtype=output.dtype)
                return output

            return project
        raise ValueError(
            "fsdp_config.low_precision.recipe must be one of "
            f"{list(SUPPORTED_RECIPES)}, got {recipe!r}."
        )
