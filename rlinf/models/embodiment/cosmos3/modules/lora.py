# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CUDA half-precision LoRA projections for exact rollout/actor replay."""

import torch
import triton
import triton.language as tl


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
