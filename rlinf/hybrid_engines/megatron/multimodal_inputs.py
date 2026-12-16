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

"""Build TP/CP-aligned ragged model inputs for Megatron-Bridge text and VLM models."""

import torch


def _validate_no_literal_visual_tokens(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    mm_token_type_ids: torch.Tensor,
    model: torch.nn.Module,
) -> None:
    """Reject literal visual special tokens outside real image/video spans."""
    if not (
        hasattr(model, "image_token_id") and hasattr(model, "vision_start_token_id")
    ):
        return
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
    if bool(stray.any().item()):
        raise ValueError(
            "Found literal visual special token(s) outside real image spans; "
            "mask visual special tokens during sampling or sanitize literal media "
            "tokens before Megatron-Bridge training."
        )


def ragged_multimodal_inputs(
    batch: dict,
    model: torch.nn.Module,
    rows: list[torch.Tensor],
    *,
    aligned_mode: bool = True,
) -> dict:
    """Build TP/CP-aligned ragged multimodal forward inputs for a Bridge VLM.

    Args:
        batch: Ragged microbatch dict containing ``input_ids`` and
            ``multi_modal_inputs``.
        model: Megatron-Bridge VLM module (wrapped or unwrapped).
        rows: Device-resident 1D token rows corresponding to ``batch["input_ids"]``.
        aligned_mode: Whether rows carry aligned ``mm_token_type_ids``.

    Returns:
        Dict of keyword arguments ready for ``MegatronModelManager.custom_forward``.
    """
    from megatron.training.training import unwrap_model

    from rlinf.hybrid_engines.megatron import utils as megatron_utils
    from rlinf.utils.multimodal import dense_token_inputs, materialize_multimodal_inputs

    model = unwrap_model(model)
    if not megatron_utils.model_packs_inputs(model):
        raise ValueError(
            "Ragged multimodal training requires a Megatron-Bridge Qwen3VLModel, "
            f"got {type(model).__name__}."
        )
    device = rows[0].device
    dense = dense_token_inputs(batch)
    media = materialize_multimodal_inputs(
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
        _validate_no_literal_visual_tokens(ids, aligned_mask, token_types, model)
    return dict(
        input_ids=ids,
        attention_mask=aligned_mask,
        position_ids=None,
        packed_seq_params=packed_params,
        **media,
    )


def build_ragged_model_inputs(
    batch: dict,
    model: torch.nn.Module,
    rows: list[torch.Tensor],
) -> dict:
    """Dispatch ragged microbatch inputs based solely on the batch data contract.

    Routes rows carrying ``multi_modal_inputs`` through ``ragged_multimodal_inputs``
    and text-only rows through ``prepare_ragged_model_inputs`` without reading
    rollout-engine configuration.

    Args:
        batch: Ragged microbatch dict.
        model: Megatron model module (wrapped or unwrapped).
        rows: Device-resident 1D token rows for this microbatch.

    Returns:
        Dict of keyword arguments ready for ``MegatronModelManager.custom_forward``.
    """
    payloads = batch.get("multi_modal_inputs")
    if payloads is not None and any(payloads):
        aligned_mode = any(
            entry is not None and "mm_token_type_ids" in entry for entry in payloads
        )
        return ragged_multimodal_inputs(batch, model, rows, aligned_mode=aligned_mode)

    from rlinf.hybrid_engines.megatron.utils import prepare_ragged_model_inputs

    input_ids, attention_mask, position_ids, packed_params = (
        prepare_ragged_model_inputs(rows, model)
    )
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "packed_seq_params": packed_params,
    }
