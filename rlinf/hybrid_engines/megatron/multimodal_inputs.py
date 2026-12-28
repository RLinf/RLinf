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

from collections.abc import Sequence
from typing import Any

import torch


def _validate_no_literal_visual_tokens(
    rows: list[torch.Tensor],
    payloads: Sequence[dict[str, Any] | None],
    model: torch.nn.Module,
) -> None:
    """Reject literal visual special tokens outside real image/video spans."""
    if len(payloads) != len(rows):
        raise ValueError(
            "multi_modal_inputs must align with the training batch: "
            f"expected {len(rows)} rows, got {len(payloads)}."
        )
    if not any(
        entry is not None and "mm_token_type_ids" in entry for entry in payloads
    ):
        return

    for row_idx, (row_ids, entry) in enumerate(zip(rows, payloads)):
        if not entry:
            token_types = torch.zeros(
                len(row_ids), dtype=torch.uint8, device=row_ids.device
            )
        else:
            if "mm_token_type_ids" not in entry:
                raise ValueError(
                    "Aligned multimodal training rows must include mm_token_type_ids."
                )
            row_types = torch.as_tensor(entry["mm_token_type_ids"], dtype=torch.uint8)
            if row_types.ndim == 2 and row_types.shape[0] == 1:
                row_types = row_types.squeeze(0)
            if row_types.ndim != 1:
                raise ValueError(
                    f"Row {row_idx} mm_token_type_ids must be 1D, "
                    f"got shape {tuple(row_types.shape)}."
                )
            if len(row_types) != len(row_ids):
                raise ValueError(
                    f"Row {row_idx} mm_token_type_ids length ({len(row_types)}) "
                    f"must match input_ids length ({len(row_ids)})."
                )
            token_types = row_types.to(device=row_ids.device)

        visual = row_ids == model.image_token_id
        if model.video_token_id is not None:
            visual = visual | (row_ids == model.video_token_id)
        stray = visual & (token_types == 0)
        if model.vision_start_token_id is not None:
            start = row_ids == model.vision_start_token_id
            actual_start = torch.zeros_like(start)
            actual_start[:-1] = token_types[1:] != 0
            stray = stray | (start & ~actual_start)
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
) -> dict:
    """Build TP/CP-aligned ragged multimodal forward inputs for a Bridge VLM.

    Args:
        batch: Ragged microbatch dict containing ``multi_modal_inputs``.
        model: Megatron-Bridge VLM module (wrapped or unwrapped).
        rows: Device-resident 1D token rows for this microbatch.

    Returns:
        Dict of keyword arguments ready for ``MegatronModelManager.custom_forward``.
    """
    from megatron.core import parallel_state
    from megatron.training.training import unwrap_model

    from rlinf.hybrid_engines.megatron import utils as megatron_utils
    from rlinf.utils.multimodal import collate_vision_tensors

    unwrapped = unwrap_model(model)
    if not megatron_utils.model_packs_inputs(unwrapped):
        raise ValueError(
            "Ragged multimodal training requires a Megatron-Bridge Qwen3VLModel, "
            f"got {type(unwrapped).__name__}."
        )
    payloads = batch.get("multi_modal_inputs") or []
    _validate_no_literal_visual_tokens(rows, payloads, unwrapped)
    media = collate_vision_tensors(payloads, rows[0].device, require_paired_grids=True)
    if (
        "image_grid_thw" in media
        and "video_grid_thw" in media
        and parallel_state.get_context_parallel_world_size() > 1
    ):
        raise ValueError(
            "Mixed image and video inputs in the same microbatch are not "
            "supported with context_parallel_size > 1 on Megatron-Bridge "
            "Qwen3VLModel."
        )
    input_ids, attention_mask, position_ids, packed_params = (
        megatron_utils.prepare_ragged_model_inputs(rows, unwrapped)
    )
    return dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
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
        return ragged_multimodal_inputs(batch, model, rows)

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
