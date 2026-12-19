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

"""Ascend fused attention integration for packed Hugging Face inputs."""

import weakref
from typing import Optional

import torch

_CAUSAL_MASK_CACHE: dict[torch.device, torch.Tensor] = {}
_SEQUENCE_LENGTH_CACHE: dict[
    int, tuple[weakref.ReferenceType, int, tuple[int, ...]]
] = {}
_CAUSAL_MASK_SIZE = 2048


def _get_actual_seq_lengths(position_ids: torch.Tensor) -> tuple[int, ...]:
    """Return cumulative sequence lengths encoded by packed position ids."""
    from rlinf.scheduler import Worker

    platform = Worker.torch_platform
    capturing = (
        getattr(platform, "is_current_stream_capturing", None)
        if platform is not None and platform.is_available()
        else None
    )
    cacheable = not torch.is_inference(position_ids) and not (
        capturing is not None and capturing()
    )
    cache_key = id(position_ids)
    if cacheable:
        entry = _SEQUENCE_LENGTH_CACHE.get(cache_key)
        if (
            entry is not None
            and entry[0]() is position_ids
            and entry[1] == position_ids._version
        ):
            return entry[2]

    sequence_length = position_ids.shape[1]
    sequence_starts = torch.nonzero(position_ids[0] == 0, as_tuple=False).flatten()
    if sequence_starts.numel() == 0 or sequence_starts[0].item() != 0:
        raise ValueError("Packed position_ids must start at zero.")

    sequence_ends = torch.cat(
        (
            sequence_starts[1:],
            torch.tensor([sequence_length], device=position_ids.device),
        )
    )
    lengths = tuple(sequence_ends.cpu().tolist())
    if cacheable:
        if len(_SEQUENCE_LENGTH_CACHE) >= 8:
            _SEQUENCE_LENGTH_CACHE.clear()

        def discard(dead_ref: weakref.ReferenceType) -> None:
            if _SEQUENCE_LENGTH_CACHE.get(cache_key, (None,))[0] is dead_ref:
                _SEQUENCE_LENGTH_CACHE.pop(cache_key, None)

        _SEQUENCE_LENGTH_CACHE[cache_key] = (
            weakref.ref(position_ids, discard),
            position_ids._version,
            lengths,
        )
    return lengths


def _get_causal_mask(query: torch.Tensor) -> torch.Tensor:
    """Return Ascend's compressed causal mask for sparse mode 3.

    ``npu_fusion_attention`` requires a fixed [2048, 2048] mask in this
    mode, independently of the actual variable sequence lengths.
    """
    cache_key = query.device
    mask = _CAUSAL_MASK_CACHE.get(cache_key)
    if mask is None:
        mask = torch.triu(
            torch.ones(
                (_CAUSAL_MASK_SIZE, _CAUSAL_MASK_SIZE),
                dtype=torch.bool,
                device=query.device,
            ),
            diagonal=1,
        )
        _CAUSAL_MASK_CACHE[cache_key] = mask
    return mask


def ascend_fusion_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Run packed causal attention with torch_npu.npu_fusion_attention.

    The Transformers FlashAttention2 integration derives cumulative sequence
    lengths from packed position_ids. This implementation applies the same
    convention to Ascend's TND fused-attention interface.
    """
    del module
    if attention_mask is not None:
        raise ValueError(
            "ascend_fusion expects packed inputs with attention_mask=None."
        )
    if dropout != 0.0:
        raise ValueError("ascend_fusion does not support attention dropout.")
    if kwargs.get("sliding_window") is not None:
        raise ValueError("ascend_fusion does not support sliding-window attention.")
    if kwargs.get("is_causal") is False:
        raise ValueError("ascend_fusion only supports causal attention.")
    if kwargs.get("softcap") is not None:
        raise ValueError("ascend_fusion does not support attention logit softcapping.")
    if (
        query.dtype not in (torch.float16, torch.bfloat16)
        or key.dtype != query.dtype
        or value.dtype != query.dtype
    ):
        raise ValueError(
            "ascend_fusion requires matching FP16 or BF16 query/key/value "
            f"(got query={query.dtype}, key={key.dtype}, value={value.dtype}); "
            "set fsdp_config.mixed_precision.param_dtype to fp16 or bf16 "
            "on the component using this attention implementation."
        )

    position_ids = kwargs.get("position_ids")
    if position_ids is None:
        raise ValueError("ascend_fusion requires position_ids for packed inputs.")

    batch_size, num_heads, sequence_length, head_dim = query.shape
    if (
        batch_size != 1
        or key.shape[0] != 1
        or value.shape[0] != 1
        or key.shape[2] != sequence_length
        or value.shape[2] != sequence_length
    ):
        raise ValueError(
            "ascend_fusion requires packed batch size 1 with matching "
            f"query/key/value sequence lengths (got query={tuple(query.shape)}, "
            f"key={tuple(key.shape)}, value={tuple(value.shape)})."
        )

    if position_ids.ndim != 2 or position_ids.shape[0] != 1:
        raise ValueError(
            "ascend_fusion only supports packed inputs with shape [1, sequence_length]."
        )
    if position_ids.shape[1] != sequence_length:
        raise ValueError(
            "ascend_fusion requires position_ids length to match query sequence "
            f"length (got position_ids={position_ids.shape[1]}, "
            f"query={sequence_length})."
        )
    actual_seq_lengths = _get_actual_seq_lengths(position_ids)
    causal_mask = _get_causal_mask(query)

    query_tnd = query.transpose(1, 2).reshape(-1, num_heads, head_dim).contiguous()
    key_tnd = key.transpose(1, 2).reshape(-1, key.shape[1], head_dim).contiguous()
    value_tnd = value.transpose(1, 2).reshape(-1, value.shape[1], head_dim).contiguous()

    import torch_npu

    output = torch_npu.npu_fusion_attention(
        query_tnd,
        key_tnd,
        value_tnd,
        head_num=num_heads,
        input_layout="TND",
        atten_mask=causal_mask,
        scale=scaling if scaling is not None else head_dim**-0.5,
        keep_prob=1.0,
        actual_seq_qlen=actual_seq_lengths,
        actual_seq_kvlen=actual_seq_lengths,
        sparse_mode=3,
    )[0]
    return output.view(batch_size, sequence_length, num_heads, head_dim), None


def register_ascend_fusion_attention() -> None:
    """Register packed NPU attention and mask dispatch with Transformers."""
    try:
        from transformers import AttentionInterface, AttentionMaskInterface
        from transformers.masking_utils import flash_attention_mask
    except ImportError as exc:
        raise RuntimeError(
            "attn_implementation='ascend_fusion' requires a Transformers release "
            "that provides AttentionInterface, AttentionMaskInterface, and "
            "transformers.masking_utils.flash_attention_mask."
        ) from exc

    AttentionInterface.register("ascend_fusion", ascend_fusion_attention_forward)
    AttentionMaskInterface.register("ascend_fusion", flash_attention_mask)
