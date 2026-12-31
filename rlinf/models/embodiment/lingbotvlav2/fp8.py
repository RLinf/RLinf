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

"""LingBot-VLA v2 residual connections and routed experts for FP8 training."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import nn

from rlinf.utils.quantization import GroupedLinear


class LingbotFP8Model(nn.Module):
    """Adapt the installed LingBot policy without replacing its expert parameters."""

    def fp8_moe_blocks(self) -> dict[nn.Module, nn.Module]:
        """Map each LingBot MoE block to its routed experts."""
        from lingbotvla.models.vla.lingbot_vla.qwen2_action_expert import (
            Qwen2TokenMoeBlock,
        )

        return {
            block: block.experts
            for block in self.modules()
            if isinstance(block, Qwen2TokenMoeBlock)
        }

    def configure_fp8(
        self,
        linears: Mapping[str, nn.Module],
        moe_blocks: Sequence[nn.Module],
        grouped_linear: GroupedLinear,
    ) -> None:
        """Protect in-place residuals and install grouped execution on routed experts."""
        for path, module in linears.items():
            if tuple(path.split(".")[-2:]) in {
                ("self_attn", "o_proj"),
                ("mlp", "down_proj"),
            }:
                module.register_forward_hook(_clone_residual_linear_output)
        for block in moe_blocks:
            _install_grouped_moe(block, grouped_linear)


def compute_grouped_moe(
    block: nn.Module,
    hidden_flat: torch.Tensor,
    routing_weights: torch.Tensor,
    selected_experts: torch.Tensor,
    grouped_linear: GroupedLinear,
) -> torch.Tensor:
    """Compute one LingBot-VLA v2 token-MoE block with grouped routed experts.

    The master parameters remain the original per-expert ``gate_proj``,
    ``up_proj`` and ``down_proj`` Linears. Stacking them on each forward keeps
    autograd connected to those Parameters and leaves state_dict unchanged.
    """
    experts = block.experts
    if not isinstance(experts, nn.ModuleList) or len(experts) != block.num_experts:
        raise ValueError(
            "Grouped FP8 MoE requires LingBot-VLA v2 eager experts stored as a "
            f"ModuleList of length {block.num_experts}."
        )

    flat_experts = selected_experts.reshape(-1).to(torch.int64)
    order = torch.argsort(flat_experts, stable=True)
    counts = torch.bincount(flat_experts, minlength=block.num_experts)
    offsets = torch.cumsum(counts, dim=0).to(torch.int32)
    top_k = selected_experts.shape[-1]
    token_index = (order // top_k).to(torch.int64)
    sorted_hidden = hidden_flat.index_select(0, token_index)

    gate = torch.stack([expert.gate_proj.weight for expert in experts], dim=0)
    up = torch.stack([expert.up_proj.weight for expert in experts], dim=0)
    down = torch.stack([expert.down_proj.weight for expert in experts], dim=0)
    gate_up = torch.cat((gate, up), dim=1)
    if gate_up.dtype != hidden_flat.dtype:
        gate_up = gate_up.to(hidden_flat.dtype)
        down = down.to(hidden_flat.dtype)

    fc1 = grouped_linear(sorted_hidden, gate_up, offsets)
    gate_out, up_out = fc1.chunk(2, dim=-1)
    act = experts[0].act_fn(gate_out) * up_out
    out_sorted = grouped_linear(act, down, offsets)

    sorted_weights = routing_weights.reshape(-1)[order].to(out_sorted.dtype)
    combined = out_sorted.new_zeros((hidden_flat.shape[0], out_sorted.shape[-1]))
    combined = combined.index_add(
        0, token_index, out_sorted * sorted_weights.unsqueeze(-1)
    )
    if combined.dtype != hidden_flat.dtype:
        combined = combined.to(hidden_flat.dtype)

    shared_output = block.shared_expert(hidden_flat)
    if block._use_shared_expert_gate:
        shared_output = (
            torch.sigmoid(block.shared_expert_gate(hidden_flat)) * shared_output
        )
    return combined + shared_output


def _install_grouped_moe(block: nn.Module, grouped_linear: GroupedLinear) -> None:
    """Replace one MoE block's routed-expert compute with grouped FP8."""
    experts = block.experts
    if not isinstance(experts, nn.ModuleList) or len(experts) != block.num_experts:
        raise ValueError(
            "actor.fp8.moe.enable=true requires LingBot-VLA v2 eager experts stored "
            f"as a ModuleList of length {block.num_experts}."
        )
    for expert in experts:
        if not all(
            isinstance(linear, nn.Linear)
            for linear in (expert.gate_proj, expert.up_proj, expert.down_proj)
        ):
            raise ValueError(
                "Grouped FP8 MoE expects unquantized per-expert Linear projections "
                "before conversion; exclude expert modules from dense conversion."
            )

    def grouped_compute_experts(
        hidden_flat: torch.Tensor,
        routing_weights: torch.Tensor,
        selected_experts: torch.Tensor,
    ) -> torch.Tensor:
        return compute_grouped_moe(
            block, hidden_flat, routing_weights, selected_experts, grouped_linear
        )

    block._compute_experts = grouped_compute_experts


def _clone_residual_linear_output(
    _module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor
) -> torch.Tensor:
    """Keep quantized Linear outputs safe for LingBot's in-place residuals."""
    return output.clone() if torch.is_grad_enabled() else output
