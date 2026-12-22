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

"""FlashAttention packing for Pi0.5 prefix/suffix attention."""

from __future__ import annotations

import dataclasses
from typing import Callable

import torch


@dataclasses.dataclass(frozen=True)
class _Slice:
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int
    query_index: torch.Tensor | slice | None = None
    key_index: torch.Tensor | slice | None = None


@dataclasses.dataclass(frozen=True)
class FlashAttentionPlan:
    """Per-forward packing shared by all Gemma layers."""

    slices: tuple[_Slice, ...]
    has_invalid_queries: bool


def _cu_seqlens(valid: torch.Tensor) -> torch.Tensor:
    counts = valid.sum(dim=-1, dtype=torch.int32)
    return torch.cat([counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)])


def _pack(
    tensor: torch.Tensor,
    flat: torch.Tensor,
    index: torch.Tensor | slice | None,
) -> torch.Tensor:
    if index is None:
        return flat
    if isinstance(index, slice):
        return tensor[:, index].reshape(-1, *tensor.shape[2:])
    return flat[index]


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
        raise ValueError(
            "FlashAttention expects a boolean [batch, prefix] mask, "
            f"got dtype={prefix_mask.dtype}, shape={tuple(prefix_mask.shape)}"
        )
    batch, prefix_len = prefix_mask.shape
    key_len = prefix_len + suffix_len
    if (
        batch == 0
        or suffix_len < 0
        or key_len == 0
        or (use_prefix_cache and suffix_len == 0)
    ):
        raise ValueError(
            "FlashAttention requires nonempty batch, query, and key sequences, "
            f"got batch={batch}, prefix_len={prefix_len}, suffix_len={suffix_len}, "
            f"use_prefix_cache={use_prefix_cache}"
        )

    prefix_cu_seqlens = _cu_seqlens(prefix_mask)
    slices: list[_Slice] = []
    has_invalid_queries = False
    prefix_valid_count: int | None = None

    # Prefix queries attend only to valid prefix keys.
    if not use_prefix_cache and prefix_len:
        if suffix_len == 0:
            prefix_indices = prefix_mask.flatten().nonzero(as_tuple=True)[0]
            prefix_valid_count = prefix_indices.numel()
        else:
            rows, columns = prefix_mask.nonzero(as_tuple=True)
            prefix_valid_count = rows.numel()
            prefix_indices = (
                None
                if prefix_valid_count in (0, batch * prefix_len)
                else rows * key_len + columns
            )
        all_prefix_valid = prefix_valid_count == batch * prefix_len
        has_invalid_queries = not all_prefix_valid
        if prefix_valid_count > 0:
            token_index: torch.Tensor | slice | None = (
                None
                if all_prefix_valid and suffix_len == 0
                else slice(None, prefix_len)
                if all_prefix_valid
                else prefix_indices
            )
            slices.append(
                _Slice(
                    cu_seqlens_q=prefix_cu_seqlens,
                    cu_seqlens_k=prefix_cu_seqlens,
                    max_seqlen_q=prefix_len,
                    max_seqlen_k=prefix_len,
                    query_index=token_index,
                    key_index=token_index,
                )
            )

    # Suffix queries are always valid and attend to valid prefix keys plus all suffix keys.
    if suffix_len:
        suffix_cu_seqlens = (
            torch.arange(batch + 1, dtype=torch.int32, device=prefix_mask.device)
            * suffix_len
        )
        key_index: torch.Tensor | slice | None = None
        cu_seqlens_k = prefix_cu_seqlens + suffix_cu_seqlens
        max_seqlen_k = key_len
        if prefix_len and prefix_valid_count == 0:
            key_index = slice(prefix_len, None)
            cu_seqlens_k = suffix_cu_seqlens
            max_seqlen_k = suffix_len
        elif prefix_len and (use_prefix_cache or has_invalid_queries):
            valid_keys = torch.cat(
                [prefix_mask, prefix_mask.new_ones((batch, suffix_len))], dim=1
            )
            key_indices = valid_keys.flatten().nonzero(as_tuple=True)[0]
            if key_indices.numel() == batch * suffix_len:
                key_index = slice(prefix_len, None)
                cu_seqlens_k = suffix_cu_seqlens
                max_seqlen_k = suffix_len
            elif key_indices.numel() != batch * key_len:
                key_index = key_indices
        query_index: slice | None = (
            slice(prefix_len, None) if not use_prefix_cache and prefix_len else None
        )
        slices.append(
            _Slice(
                cu_seqlens_q=suffix_cu_seqlens,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=suffix_len,
                max_seqlen_k=max_seqlen_k,
                query_index=query_index,
                key_index=key_index,
            )
        )

    return FlashAttentionPlan(
        slices=tuple(slices),
        has_invalid_queries=has_invalid_queries,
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
        raise ValueError(
            "FlashAttention requires CUDA FP16 or BF16 Q/K/V tensors, "
            f"got device={query.device.type!r}, dtype={query.dtype}"
        )
    if key.dtype != query.dtype or value.dtype != query.dtype:
        raise ValueError(
            "FlashAttention requires matching Q/K/V dtypes, "
            f"got query={query.dtype}, key={key.dtype}, value={value.dtype}"
        )

    batch, query_len, heads, head_dim = query.shape
    kv_heads = key.shape[2]
    flat_query = query.reshape(-1, heads, head_dim)
    flat_key = key.reshape(-1, kv_heads, head_dim)
    flat_value = value.reshape(-1, kv_heads, head_dim)

    def run(s: _Slice) -> torch.Tensor:
        return kernel(
            _pack(query, flat_query, s.query_index),
            _pack(key, flat_key, s.key_index),
            _pack(value, flat_value, s.key_index),
            s.cu_seqlens_q,
            s.cu_seqlens_k,
            s.max_seqlen_q,
            s.max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=False,
        )

    # All queries valid: unpack directly without scatter/uniform initialization.
    if not plan.has_invalid_queries:
        parts = [
            run(s).reshape(batch, s.max_seqlen_q, heads, head_dim) for s in plan.slices
        ]
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)

    # Finite masked logits in eager attention produce uniform values, not zeros.
    uniform = value.mean(dim=1)
    if not plan.slices:
        # Eager still materializes zero Q/K gradients for a fully masked batch.
        uniform = uniform + flat_query[:0].sum() + flat_key[:0].sum()
    output = (
        uniform[:, None, :, None, :]
        .expand(batch, query_len, kv_heads, heads // kv_heads, head_dim)
        .clone(memory_format=torch.contiguous_format)
        .view(batch, query_len, heads, head_dim)
    )
    if not plan.slices:
        return output

    flat_output = output.view(-1, heads, head_dim)
    for s in plan.slices:
        packed = run(s)
        if isinstance(s.query_index, slice):
            output[:, s.query_index] = packed.reshape(
                batch, s.max_seqlen_q, heads, head_dim
            )
        else:
            flat_output.index_copy_(0, s.query_index, packed)
    return output
