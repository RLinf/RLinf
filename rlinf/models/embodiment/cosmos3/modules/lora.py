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

"""LoRA setup and CUDA half-precision projections for exact rollout/actor replay."""

from __future__ import annotations

from functools import partial
from types import MethodType
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

if TYPE_CHECKING:
    from rlinf.models.embodiment.cosmos3.cosmos3_policy import Cosmos3Policy


@triton.jit
def _linear_kernel(
    x,
    weight,
    output,
    rows,
    width: tl.constexpr,
    features: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    # Each output dot product uses the same K tiles for any packed batch size.
    for block in range(tl.cdiv(width, BK)):
        k = block * BK + inner
        lhs = tl.load(
            x + row[:, None] * width + k[None, :],
            (row[:, None] < rows) & (k[None, :] < width),
            other=0,
        )
        rhs = tl.load(
            weight + col[None, :] * width + k[:, None],
            (col[None, :] < features) & (k[:, None] < width),
            other=0,
        )
        acc = tl.dot(lhs, rhs, acc)
    tl.store(
        output + row[:, None] * features + col[None, :],
        acc,
        (row[:, None] < rows) & (col[None, :] < features),
    )


class FixedLoRAMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        features, width = weight.shape
        flat = x.reshape(-1, width).contiguous()
        rows = flat.shape[0]
        output = flat.new_empty((rows, features))
        # The tile sizes depend on the projection, never the number of tokens.
        block_n = 16 if features <= 16 else 64
        block_k = 16 if width <= 16 else 64
        grid = (triton.cdiv(rows, 32), triton.cdiv(features, block_n))
        with torch.cuda.device(x.device):
            _linear_kernel[grid](
                flat,
                weight.contiguous(),
                output,
                rows,
                width,
                features,
                32,
                block_n,
                block_k,
                num_warps=4,
            )
        ctx.save_for_backward(x, weight)
        return output.reshape(*x.shape[:-1], features)

    @staticmethod
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        grad = grad_output.reshape(-1, weight.shape[0])
        grad_x = (grad @ weight).reshape_as(x) if ctx.needs_input_grad[0] else None
        grad_w = (
            grad.T @ x.reshape(-1, weight.shape[1]) if ctx.needs_input_grad[1] else None
        )
        return grad_x, grad_w


def _lora_linear_forward(layer: torch.nn.Linear, x: torch.Tensor) -> torch.Tensor:
    if (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.dtype == layer.weight.dtype
        and x.shape[-1] == layer.in_features
        and x.numel()
    ):
        return FixedLoRAMatmul.apply(x, layer.weight)
    return F.linear(x, layer.weight)


def align_lora_projection(projection: torch.nn.Module) -> None:
    """Keep the PEFT parameters and hooks; fix only the two adapter GEMMs."""
    for layer in (projection.lora_A["default"], projection.lora_B["default"]):
        layer.forward = MethodType(_lora_linear_forward, layer)


def _adapt_sft_weights(projection_weights, model, state_dict, prefix, *_):
    """Load plain SFT projections into PEFT base layers and keep fresh PPO weights."""
    for key in tuple(state_dict):
        if key.startswith(prefix + "omni.net_ema."):
            del state_dict[key]

    if not any(key.endswith(projection_weights) for key in state_dict):
        return
    if any(".base_layer." in key or ".lora_" in key for key in state_dict):
        return

    for key, value in model.state_dict(prefix=prefix).items():
        if ".base_layer." in key:
            plain_key = key.replace(".base_layer.", ".")
            if plain_key in state_dict:
                state_dict[key] = state_dict.pop(plain_key)
        elif (
            ".lora_A." in key
            or ".lora_B." in key
            or key.startswith(prefix + "value_head.")
        ):
            state_dict.setdefault(key, value)


def prepare_moe_gen_lora(model: Cosmos3Policy, rank: int) -> None:
    """Initialize generation-only LoRA for Cosmos3 PPO."""
    from peft import LoraConfig, inject_adapter_in_model

    projections = {
        "self_attn.q_proj_moe_gen",
        "self_attn.k_proj_moe_gen",
        "self_attn.v_proj_moe_gen",
        "self_attn.o_proj_moe_gen",
        "mlp_moe_gen.up_proj",
        "mlp_moe_gen.down_proj",
    }
    layers = model.omni.net.language_model.model.layers
    targets = [
        f"{index}.{name}"
        for index, layer in enumerate(layers)
        for name, module in layer.named_modules()
        if isinstance(module, torch.nn.Linear)
        and name.replace("_checkpoint_wrapped_module.", "") in projections
    ]

    model.requires_grad_(False)
    config = LoraConfig(
        r=rank,
        lora_alpha=rank,
        lora_dropout=0.0,
        bias="none",
        target_modules=targets,
        init_lora_weights="gaussian",
    )
    # Adapter initialization must leave the rollout noise generators at the same state.
    cuda_devices = {param.device for param in layers.parameters() if param.is_cuda}
    with torch.random.fork_rng(devices=cuda_devices):
        inject_adapter_in_model(config, layers)
    for name in targets:
        align_lora_projection(layers.get_submodule(name))
    model.value_head.requires_grad_(True)
    # Match the role's parameter precision: FP32 actor masters, BF16 rollout weights.
    dtype = next(model.value_head.parameters()).dtype
    for param in layers.parameters():
        if param.requires_grad and param.dtype != dtype:
            param.data = param.data.to(dtype=dtype)
    projection_weights = tuple(f".{name}.weight" for name in projections)
    model.register_load_state_dict_pre_hook(
        partial(_adapt_sft_weights, projection_weights)
    )


__all__ = [
    "FixedLoRAMatmul",
    "align_lora_projection",
    "prepare_moe_gen_lora",
]
