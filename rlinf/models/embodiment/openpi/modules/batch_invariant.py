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

import functools
import math

import torch
from torch import nn

try:
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton
except ImportError:
    triton = None


_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


@functools.lru_cache(maxsize=None)
def _is_sm80_or_newer(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index)[0] >= 8


def _resolve_cuda_device_index(device: torch.device | int | None) -> int:
    """Resolve a CUDA device selector to a concrete device index."""
    if isinstance(device, torch.device):
        if device.type != "cuda":
            raise ValueError(
                "batch_invariant_ops requires an NVIDIA Ampere (SM80+) or newer CUDA GPU."
            )
        return torch.cuda.current_device() if device.index is None else device.index
    if isinstance(device, int) and not isinstance(device, bool):
        return device
    return torch.cuda.current_device()


def validate_batch_invariant_support(
    device: torch.device | int | None = None,
) -> None:
    """Validate Triton and NVIDIA SM80+ CUDA prerequisites at model startup."""
    if triton is None:
        raise ImportError("batch_invariant_ops requires PyTorch 2.6+ and Triton.")
    if torch.version.cuda is None or not torch.cuda.is_available():
        raise ValueError(
            "batch_invariant_ops requires an NVIDIA Ampere (SM80+) or newer CUDA GPU."
        )
    device_index = _resolve_cuda_device_index(device)
    if not _is_sm80_or_newer(device_index):
        raise ValueError(
            "batch_invariant_ops requires an NVIDIA Ampere (SM80+) or newer GPU."
        )


def _select_tile_config(
    n: int, k: int, dtype: torch.dtype
) -> tuple[int, int, int, int, int]:
    """Select (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages) independent of m."""
    if n < 128:
        return (32, 64, 32, 4, 3)
    if dtype == torch.float32:
        # TF32x3 expands each dot into three tensor-core ops; keep BLOCK_K=16 to avoid spills.
        return (64, 128, 16, 4, 3)
    return (64, 128, 64 if k >= 64 else 32, 4, 3)


if triton is not None:

    @triton.jit(do_not_specialize=["m"])
    def _linear_kernel(
        inputs,
        weight,
        bias,
        output,
        m,
        n: tl.constexpr,
        k: tl.constexpr,
        stride_wn,
        stride_wk,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(m, BLOCK_M)
        num_pid_n = tl.cdiv(n, BLOCK_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        row = pid_m.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        col = pid_n.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        total = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        # Row count changes only the grid and masks, keeping the K reduction fixed.
        for tile in range(tl.cdiv(k, BLOCK_K)):
            offset = tile * BLOCK_K + offs_k
            left = tl.load(
                inputs + row[:, None] * k + offset[None, :],
                (row[:, None] < m) & (offset[None, :] < k),
                other=0.0,
            )
            right = tl.load(
                weight + col[None, :] * stride_wn + offset[:, None] * stride_wk,
                (col[None, :] < n) & (offset[:, None] < k),
                other=0.0,
            )
            total = tl.dot(left, right, total, input_precision="tf32x3")

        if bias is not None:
            total += tl.load(bias + col, col < n, other=0.0).to(tl.float32)[None, :]
        tl.store(
            output + row[:, None] * n + col[None, :],
            total.to(output.dtype.element_ty),
            (row[:, None] < m) & (col[None, :] < n),
        )

    @triton_op("rlinf::batch_invariant_linear", mutates_args={})
    def _linear(
        inputs: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        m = math.prod(inputs.shape[:-1])
        n, k = weight.shape
        output = inputs.new_empty((*inputs.shape[:-1], n))
        if m == 0 or n == 0:
            return output
        if k == 0:
            if bias is not None:
                output.copy_(bias.to(output.dtype))
            else:
                output.zero_()
            return output

        block_m, block_n, block_k, num_warps, num_stages = _select_tile_config(
            n, k, inputs.dtype
        )
        grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
        with torch.cuda.device(inputs.device):
            wrap_triton(_linear_kernel)[grid](
                inputs.contiguous(),
                weight,
                bias.contiguous() if bias is not None else None,
                output,
                m,
                n,
                k,
                weight.stride(0),
                weight.stride(1),
                block_m,
                block_n,
                block_k,
                8,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        return output

    def _setup_context(ctx, inputs, output):
        x, weight, _ = inputs
        ctx.save_for_backward(
            x if weight.requires_grad else None,
            weight if x.requires_grad else None,
        )

    def _backward(ctx, grad):
        x, weight = ctx.saved_tensors
        need_input, need_weight, need_bias = ctx.needs_input_grad
        m = math.prod(grad.shape[:-1])
        grad_2d = grad.reshape(m, grad.shape[-1])
        with torch.autocast("cuda", enabled=False):
            grad_input = (
                (grad_2d @ weight).reshape(*grad.shape[:-1], weight.shape[1])
                if need_input
                else None
            )
            grad_weight = (
                grad_2d.mT @ x.reshape(m, x.shape[-1]) if need_weight else None
            )
            grad_bias = grad_2d.sum(dim=0) if need_bias else None
        return grad_input, grad_weight, grad_bias

    _linear.register_autograd(_backward, setup_context=_setup_context)

    @triton.jit
    def _rms_var_kernel(
        inputs,
        output,
        d: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for tile in range(tl.cdiv(d, BLOCK_D)):
            col = tile * BLOCK_D + offs
            vals = tl.load(inputs + row * d + col, col < d, other=0.0).to(tl.float32)
            acc += vals * vals
        tl.store(output + row, tl.sum(acc, axis=0) / d)

    @triton_op("rlinf::batch_invariant_rms_var", mutates_args={})
    def _rms_var(inputs: torch.Tensor) -> torch.Tensor:
        d = inputs.shape[-1]
        m = math.prod(inputs.shape[:-1])
        output = inputs.new_empty((*inputs.shape[:-1], 1), dtype=torch.float32)
        if m == 0:
            return output
        if d == 0:
            return output.zero_()
        block_d = min(triton.next_power_of_2(d), 2048)
        with torch.cuda.device(inputs.device):
            wrap_triton(_rms_var_kernel)[(m,)](
                inputs.contiguous(),
                output,
                d,
                block_d,
                num_warps=4,
            )
        return output

    def _rms_var_setup_context(ctx, inputs, output):
        (x,) = inputs
        ctx.save_for_backward(x)

    def _rms_var_backward(ctx, grad):
        (x,) = ctx.saved_tensors
        if x.shape[-1] == 0:
            return (torch.zeros_like(x),)
        scale = 2.0 / x.shape[-1]
        return ((grad * scale * x.float()).to(x.dtype),)

    _rms_var.register_autograd(_rms_var_backward, setup_context=_rms_var_setup_context)


def batch_invariant_linear(
    inputs: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Apply a linear projection with a fixed forward reduction on NVIDIA GPUs."""
    if inputs.ndim < 1:
        raise ValueError(
            f"batch_invariant_linear requires inputs with at least 1 dimension, got {inputs.ndim}D."
        )
    if weight.ndim != 2:
        raise ValueError(
            f"batch_invariant_linear requires a 2D weight tensor, got {weight.ndim}D."
        )
    if (
        torch.version.cuda is None
        or inputs.device.type != "cuda"
        or inputs.device != weight.device
        or (bias is not None and bias.device != inputs.device)
    ):
        raise ValueError(
            "batch_invariant_linear requires inputs, weight, and bias on the same NVIDIA CUDA device."
        )
    device_index = _resolve_cuda_device_index(inputs.device)
    if not _is_sm80_or_newer(device_index):
        raise ValueError(
            "batch_invariant_linear requires an NVIDIA Ampere (SM80+) or newer GPU."
        )
    if inputs.shape[-1] != weight.shape[1]:
        raise ValueError(
            f"Expected {weight.shape[1]} input features, got {inputs.shape[-1]}."
        )
    if bias is not None and bias.shape != weight.shape[:1]:
        raise ValueError(f"Expected bias shape {weight.shape[:1]}, got {bias.shape}.")
    if (
        inputs.dtype not in _SUPPORTED_DTYPES
        or weight.dtype not in _SUPPORTED_DTYPES
        or (bias is not None and bias.dtype not in _SUPPORTED_DTYPES)
    ):
        raise ValueError(
            "batch_invariant_linear requires FP32, BF16, or FP16 inputs, weights, and bias."
        )
    if torch.is_autocast_enabled("cuda"):
        autocast_dtype = torch.get_autocast_dtype("cuda")
        if inputs.dtype == torch.float32:
            inputs = inputs.to(autocast_dtype)
        if weight.dtype == torch.float32:
            weight = weight.to(autocast_dtype)
        if bias is not None and bias.dtype == torch.float32:
            bias = bias.to(autocast_dtype)
    if inputs.dtype != weight.dtype or (
        bias is not None and bias.dtype != weight.dtype
    ):
        raise ValueError(
            "batch_invariant_linear requires matching input, weight, and bias dtypes."
        )
    if triton is None:
        raise ImportError("batch_invariant_linear requires PyTorch 2.6+ and Triton.")
    return _linear(inputs, weight, bias)


def batch_invariant_rms_var(inputs: torch.Tensor) -> torch.Tensor:
    """Compute last-dimension mean square with a fixed reduction order on NVIDIA GPUs."""
    if inputs.ndim < 1:
        raise ValueError(
            f"batch_invariant_rms_var requires inputs with at least 1 dimension, got {inputs.ndim}D."
        )
    if torch.version.cuda is None or inputs.device.type != "cuda":
        raise ValueError(
            "batch_invariant_rms_var requires inputs on an NVIDIA CUDA device."
        )
    device_index = _resolve_cuda_device_index(inputs.device)
    if not _is_sm80_or_newer(device_index):
        raise ValueError(
            "batch_invariant_rms_var requires an NVIDIA Ampere (SM80+) or newer GPU."
        )
    if inputs.dtype not in _SUPPORTED_DTYPES:
        raise ValueError("batch_invariant_rms_var requires FP32, BF16, or FP16 inputs.")
    if triton is None:
        raise ImportError("batch_invariant_rms_var requires PyTorch 2.6+ and Triton.")
    return _rms_var(inputs)


def batch_invariant_patch_embedding(
    image: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """Project non-overlapping NCHW image patches with no padding."""
    if image.ndim != 4:
        raise ValueError(
            f"batch_invariant_patch_embedding requires a 4D NCHW image, got {image.ndim}D."
        )
    if weight.ndim != 4:
        raise ValueError(
            f"batch_invariant_patch_embedding requires a 4D weight tensor, got {weight.ndim}D."
        )
    _, in_channels, patch_h, patch_w = weight.shape
    if image.shape[1] != in_channels:
        raise ValueError(
            f"Expected {in_channels} input channels, got {image.shape[1]}."
        )
    if image.shape[2] < patch_h or image.shape[3] < patch_w:
        raise ValueError(
            f"Image spatial size {(image.shape[2], image.shape[3])} is smaller than "
            f"patch size {(patch_h, patch_w)}."
        )
    patches = image.unfold(2, patch_h, patch_h).unfold(3, patch_w, patch_w)
    batch, _, rows, cols, _, _ = patches.shape
    patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(
        batch, rows, cols, in_channels * patch_h * patch_w
    )
    tokens = batch_invariant_linear(patches, weight.flatten(1), bias)
    return tokens.permute(0, 3, 1, 2)


class BatchInvariantLinear(nn.Linear):
    """Linear layer with a batch-invariant forward pass on NVIDIA GPUs."""

    @classmethod
    def from_linear(cls, module: nn.Linear) -> "BatchInvariantLinear":
        """Wrap an ``nn.Linear`` without copying parameters, preserving its slots."""
        replaced = cls.__new__(cls)
        nn.Module.__init__(replaced)
        replaced.in_features = module.in_features
        replaced.out_features = module.out_features
        replaced.register_parameter("weight", module.weight)
        replaced.register_parameter("bias", module.bias)
        replaced.training = module.training
        return replaced

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Project inputs while preserving the Linear parameter layout."""
        return batch_invariant_linear(inputs, self.weight, self.bias)


def replace_linear_modules(module: nn.Module) -> nn.Module:
    """Replace exact ``nn.Linear`` modules in place, reusing their parameters."""
    if type(module) is nn.Linear:
        return BatchInvariantLinear.from_linear(module)
    for name, child in list(module._modules.items()):
        if child is not None:
            module._modules[name] = replace_linear_modules(child)
    return module


__all__ = [
    "BatchInvariantLinear",
    "batch_invariant_linear",
    "batch_invariant_patch_embedding",
    "batch_invariant_rms_var",
    "replace_linear_modules",
    "validate_batch_invariant_support",
]
