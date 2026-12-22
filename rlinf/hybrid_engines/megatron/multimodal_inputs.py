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

"""Build TP/CP-aligned ragged multimodal inputs for Megatron-Bridge VLMs."""

from __future__ import annotations

import logging
from contextlib import ExitStack, contextmanager
from typing import Iterator

import torch

logger = logging.getLogger(__name__)


def _find_literal_visual_tokens(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    mm_token_type_ids: torch.Tensor,
    model: torch.nn.Module,
) -> torch.Tensor | None:
    """Return a boolean mask of literal visual special tokens outside real spans."""
    if not (
        hasattr(model, "image_token_id") and hasattr(model, "vision_start_token_id")
    ):
        return None
    token_types = mm_token_type_ids.to(device=input_ids.device)
    active = attention_mask.bool()
    visual = input_ids == model.image_token_id
    video_token_id = getattr(model, "video_token_id", None)
    if video_token_id is not None:
        visual = visual | (input_ids == video_token_id)
    start = input_ids == model.vision_start_token_id
    actual_start = torch.zeros_like(start)
    actual_start[..., :-1] = token_types[..., 1:] != 0
    stray = active & ((visual & (token_types == 0)) | (start & ~actual_start))
    return stray if bool(stray.any().item()) else None


def _validate_no_literal_visual_tokens(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    mm_token_type_ids: torch.Tensor,
    model: torch.nn.Module,
) -> None:
    """Reject literal visual special tokens outside real image/video spans."""
    if (
        _find_literal_visual_tokens(input_ids, attention_mask, mm_token_type_ids, model)
        is not None
    ):
        raise ValueError(
            "Found literal visual special token(s) outside real image spans; "
            "mask visual special tokens during sampling or sanitize literal media "
            "tokens before Megatron-Bridge training."
        )


def _choose_non_visual_token_id(model: torch.nn.Module) -> int:
    """Choose a non-negative filler token ID guaranteed distinct from visual markers."""
    forbidden = {
        int(model.image_token_id),
        int(model.vision_start_token_id),
    }
    video_token_id = getattr(model, "video_token_id", None)
    if video_token_id is not None:
        forbidden.add(int(video_token_id))
    candidate = 0
    while candidate in forbidden:
        candidate += 1
    return candidate


def _unwrap_bridge_model(model: torch.nn.Module) -> torch.nn.Module:
    try:
        from megatron.training.training import unwrap_model

        return unwrap_model(model)
    except Exception:
        return model


@contextmanager
def sanitize_literal_visual_tokens_context(
    model: torch.nn.Module, inputs: dict
) -> Iterator[dict]:
    """Decouple Bridge visual-span geometry from original token IDs on stray visual tokens.

    Megatron-Bridge's ``Qwen3VLModel.forward`` ignores ``mm_token_type_ids`` and scans
    ``input_ids`` directly for ``image_token_id``, ``video_token_id``, and
    ``vision_start_token_id`` in both ``reorganize_inputs`` and ``get_rope_index``.
    When an LLM stochastically samples (or echoes) a literal visual special token
    outside real image spans, this context feeds sanitized geometry IDs to Bridge while
    restoring the exact original token IDs at ``language_model.embedding`` and
    ``language_model`` so embeddings, M-RoPE, and logprobs remain bit-exact with SGLang.

    When no stray visual tokens exist (the common fast path), yields ``inputs``
    directly with zero tensor copies and zero forward hooks.
    """
    if not isinstance(inputs, dict):
        yield inputs
        return
    token_types = inputs.get("mm_token_type_ids")
    original_ids = inputs.get("input_ids")
    aligned_mask = inputs.get("attention_mask")
    if token_types is None or original_ids is None or aligned_mask is None:
        yield inputs
        return

    unwrapped = _unwrap_bridge_model(model)
    stray = _find_literal_visual_tokens(
        original_ids, aligned_mask, token_types, unwrapped
    )
    if stray is None:
        yield inputs
        return

    stray_count = int(stray.sum().item())
    stray_ids = sorted(set(original_ids[stray].detach().cpu().tolist()))
    logger.warning(
        "Sanitizing %d stray literal visual special token(s) (ids=%s) outside real "
        "image spans for Megatron-Bridge geometry while preserving original language "
        "token embeddings.",
        stray_count,
        stray_ids,
    )

    safe_id = _choose_non_visual_token_id(unwrapped)
    sanitized_ids = original_ids.masked_fill(stray, safe_id).contiguous()
    geometry_inputs = dict(inputs, input_ids=sanitized_ids)

    language_model = getattr(unwrapped, "language_model", None)
    if language_model is None:
        yield geometry_inputs
        return

    pre_process = bool(getattr(unwrapped, "pre_process", True))
    embedded = False

    def embed_tokens(module, args, kwargs):
        nonlocal embedded
        inp = kwargs.get("input_ids")
        if (
            not embedded
            and torch.is_tensor(inp)
            and (
                inp is sanitized_ids
                or (
                    inp.shape == sanitized_ids.shape and torch.equal(inp, sanitized_ids)
                )
            )
        ):
            kwargs["input_ids"] = original_ids
            embedded = True

    def restore_tokens(module, args, kwargs):
        if pre_process and not embedded:
            raise RuntimeError(
                "Megatron-Bridge did not embed original token IDs during "
                "literal-visual-token sanitization."
            )
        current_lm_ids = kwargs.get("input_ids")
        if current_lm_ids is None:
            return

        pg_collection = getattr(unwrapped, "pg_collection", None)
        cp_group = (
            getattr(pg_collection, "cp", None) if pg_collection is not None else None
        )
        cp_size = cp_group.size() if cp_group is not None else 1
        cp_rank = cp_group.rank() if cp_group is not None else 0
        packed_seq_params = kwargs.get("packed_seq_params")
        legacy_packed_bshd = (
            packed_seq_params is not None
            and original_ids.dim() == 2
            and original_ids.size(0) > 1
        )

        if legacy_packed_bshd:
            from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils import (
                preprocess_packed_seqs,
            )

            token_ids = preprocess_packed_seqs(
                original_ids,
                aligned_mask,
                pre_process=True,
                pg_collection=pg_collection,
            )[0]
        elif (
            packed_seq_params is not None
            and cp_size > 1
            and current_lm_ids.shape != original_ids.shape
        ):
            from megatron.bridge.training.utils.packed_seq_utils import (
                get_packed_seq_cp_partition_indices,
            )

            packed_cp_index = get_packed_seq_cp_partition_indices(
                packed_seq_params,
                total_tokens=original_ids.size(1),
                cp_size=cp_size,
                cp_rank=cp_rank,
                device=original_ids.device,
                cp_group=cp_group,
            )
            token_ids = original_ids.index_select(1, packed_cp_index).contiguous()
        elif (
            packed_seq_params is None
            and cp_size > 1
            and current_lm_ids.shape != original_ids.shape
        ):
            from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils import (
                split_data_cp_rank,
            )

            token_ids = split_data_cp_rank(original_ids, cp_size, 1, cp_rank)
        else:
            token_ids = original_ids

        if token_ids.shape != current_lm_ids.shape:
            raise RuntimeError(
                "Restored language-model input_ids shape mismatch during "
                f"literal-visual-token sanitization: restored {tuple(token_ids.shape)}, "
                f"expected {tuple(current_lm_ids.shape)}."
            )
        kwargs["input_ids"] = token_ids

    with ExitStack() as stack:
        if pre_process:
            stack.enter_context(
                language_model.embedding.register_forward_pre_hook(
                    embed_tokens, with_kwargs=True, prepend=True
                )
            )
        stack.enter_context(
            language_model.register_forward_pre_hook(
                restore_tokens, with_kwargs=True, prepend=True
            )
        )
        yield geometry_inputs


def ragged_multimodal_inputs(
    batch: dict,
    model: torch.nn.Module,
    rows: list[torch.Tensor],
    *,
    aligned_mode: bool = True,
) -> dict:
    """Build TP/CP-aligned ragged multimodal forward inputs for a Bridge VLM."""
    from megatron.training.training import unwrap_model

    from rlinf.hybrid_engines.megatron import utils as megatron_utils
    from rlinf.utils.multimodal import (
        dense_token_inputs,
        materialize_aligned_multimodal_inputs,
    )

    model = unwrap_model(model)
    if not megatron_utils.model_packs_inputs(model):
        raise ValueError(
            "Ragged multimodal training requires a Megatron-Bridge Qwen3VLModel, "
            f"got {type(model).__name__}."
        )
    device = rows[0].device
    dense = dense_token_inputs(batch)
    media = materialize_aligned_multimodal_inputs(
        dense.get("multi_modal_inputs") or [],
        device,
        input_ids=dense["input_ids"],
        attention_mask=dense["attention_mask"],
        aligned_mode=aligned_mode,
    )
    raw_ids = dense["input_ids"].to(device)
    raw_mask = dense["attention_mask"].to(device)
    ids, aligned_mask, packed_params = megatron_utils.prepare_full_model_inputs(
        raw_ids, raw_mask
    )
    if "mm_token_type_ids" in media:
        token_types = media["mm_token_type_ids"]
        order = torch.sort(
            (~raw_mask.bool()).to(torch.int8), dim=1, stable=True
        ).indices
        token_types = token_types.gather(1, order)
        width = ids.shape[1]
        if token_types.shape[1] < width:
            token_types = torch.nn.functional.pad(
                token_types, (0, width - token_types.shape[1]), value=0
            )
        else:
            token_types = token_types[:, :width]
        media["mm_token_type_ids"] = token_types
    return dict(
        input_ids=ids,
        attention_mask=aligned_mask,
        position_ids=None,
        packed_seq_params=packed_params,
        **media,
    )
