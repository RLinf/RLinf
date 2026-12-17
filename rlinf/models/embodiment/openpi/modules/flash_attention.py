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

"""FlashAttention packing for Pi0.5 prefix/suffix attention."""

from __future__ import annotations

import dataclasses
from typing import Callable

import torch


@dataclasses.dataclass(frozen=True)
class _VarlenSlice:
    query_indices: torch.Tensor | None
    key_indices: torch.Tensor | None
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int
    query_slice: slice | None = None


@dataclasses.dataclass(frozen=True)
class FlashAttentionPlan:
    """Per-forward packing shared by all Gemma layers."""

    slices: tuple[_VarlenSlice, ...]
    has_invalid_queries: bool
    # One slice covers every query in its original order.
    queries_contiguous: bool


def _cu_seqlens(valid: torch.Tensor) -> torch.Tensor:
    counts = valid.sum(dim=-1, dtype=torch.int32)
    return torch.cat([counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)])


def prepare_flash_attention(
    prefix_mask: torch.Tensor,
    suffix_len: int,
    *,
    use_prefix_cache: bool = False,
) -> FlashAttentionPlan:
    """Pack Pi0.5 attention directly from token validity and suffix length.

    Args:
        prefix_mask: Boolean prefix token validity with shape ``[batch, prefix]``.
        suffix_len: Number of suffix tokens, all of which are valid.
        use_prefix_cache: Query only the suffix against a cached prefix.

    Returns:
        Packing indices and cumulative lengths reused across layers.
    """
    if prefix_mask.dtype != torch.bool or prefix_mask.ndim != 2:
        raise ValueError("FlashAttention expects a boolean [batch, prefix] mask")
    batch, prefix_len = prefix_mask.shape
    key_len = prefix_len + suffix_len
    if suffix_len < 0 or key_len == 0 or (use_prefix_cache and suffix_len == 0):
        raise ValueError("FlashAttention requires nonempty query and key sequences")

    prefix_cu_seqlens = _cu_seqlens(prefix_mask)
    slices: list[_VarlenSlice] = []
    has_invalid_queries = False

    if not use_prefix_cache and prefix_len:
        rows, columns = prefix_mask.nonzero(as_tuple=True)
        all_prefix_valid = rows.numel() == batch * prefix_len
        has_invalid_queries = not all_prefix_valid
        prefix_indices = (
            None if suffix_len == 0 and all_prefix_valid else rows * key_len + columns
        )
        slices.append(
            _VarlenSlice(
                query_indices=prefix_indices,
                key_indices=prefix_indices,
                cu_seqlens_q=prefix_cu_seqlens,
                cu_seqlens_k=prefix_cu_seqlens,
                max_seqlen_q=prefix_len,
                max_seqlen_k=prefix_len,
            )
        )

    if suffix_len:
        suffix_cu_seqlens = (
            torch.arange(batch + 1, dtype=torch.int32, device=prefix_mask.device)
            * suffix_len
        )
        key_indices = None
        if prefix_len and (use_prefix_cache or has_invalid_queries):
            valid_keys = torch.cat(
                [prefix_mask, prefix_mask.new_ones((batch, suffix_len))], dim=1
            )
            key_indices = valid_keys.flatten().nonzero(as_tuple=True)[0]
            if key_indices.numel() == batch * key_len:
                key_indices = None
        query_slice = (
            slice(prefix_len, None) if not use_prefix_cache and prefix_len else None
        )
        slices.append(
            _VarlenSlice(
                query_indices=None,
                key_indices=key_indices,
                cu_seqlens_q=suffix_cu_seqlens,
                cu_seqlens_k=prefix_cu_seqlens + suffix_cu_seqlens,
                max_seqlen_q=suffix_len,
                max_seqlen_k=key_len,
                query_slice=query_slice,
            )
        )

    queries_contiguous = len(slices) == 1 and not has_invalid_queries
    return FlashAttentionPlan(
        slices=tuple(slices),
        has_invalid_queries=has_invalid_queries,
        queries_contiguous=queries_contiguous,
    )


def flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    plan: FlashAttentionPlan,
    *,
    kernel: Callable[..., torch.Tensor],
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Attend with FlashAttention while preserving masked-query semantics.

    Q/K/V use ``[batch, tokens, heads, head_dim]`` layout.
    """
    if query.device.type != "cuda" or query.dtype not in (
        torch.float16,
        torch.bfloat16,
    ):
        raise ValueError("FlashAttention requires CUDA FP16 or BF16 Q/K/V tensors")
    if key.dtype != query.dtype or value.dtype != query.dtype:
        raise ValueError("FlashAttention requires matching Q/K/V dtypes")

    batch, query_len, heads, head_dim = query.shape
    kv_heads = key.shape[2]
    flat_query = query.reshape(-1, heads, head_dim)
    flat_key = key.reshape(-1, kv_heads, head_dim)
    flat_value = value.reshape(-1, kv_heads, head_dim)

    if plan.queries_contiguous:
        s = plan.slices[0]
        packed = kernel(
            flat_query,
            flat_key if s.key_indices is None else flat_key[s.key_indices],
            flat_value if s.key_indices is None else flat_value[s.key_indices],
            s.cu_seqlens_q,
            s.cu_seqlens_k,
            s.max_seqlen_q,
            s.max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=False,
        )
        return packed.reshape(batch, query_len, heads, head_dim)

    has_valid_queries = any(
        s.query_indices is None or s.query_indices.numel() > 0 for s in plan.slices
    )
    if plan.has_invalid_queries:
        # Finite masked logits in eager attention produce uniform values, not zeros.
        uniform = value.mean(dim=1)
        if not has_valid_queries:
            # Eager still materializes zero Q/K gradients for a fully masked batch.
            uniform = uniform + flat_query[:0].sum() + flat_key[:0].sum()
        output = (
            uniform[:, None, :, None, :]
            .expand(batch, query_len, kv_heads, heads // kv_heads, head_dim)
            .clone(memory_format=torch.contiguous_format)
            .view(batch, query_len, heads, head_dim)
        )
    else:
        output = torch.empty_like(query)

    if not has_valid_queries:
        return output

    flat_output = output.view(-1, heads, head_dim)
    for s in plan.slices:
        if s.query_indices is not None and s.query_indices.numel() == 0:
            continue
        packed_q = (
            flat_query[s.query_indices]
            if s.query_indices is not None
            else query[:, s.query_slice].reshape(-1, heads, head_dim)
        )
        packed = kernel(
            packed_q,
            flat_key if s.key_indices is None else flat_key[s.key_indices],
            flat_value if s.key_indices is None else flat_value[s.key_indices],
            s.cu_seqlens_q,
            s.cu_seqlens_k,
            s.max_seqlen_q,
            s.max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=False,
        )
        if s.query_indices is not None:
            flat_output.index_copy_(0, s.query_indices, packed)
        else:
            output[:, s.query_slice] = packed.view(batch, -1, heads, head_dim)
    return output
