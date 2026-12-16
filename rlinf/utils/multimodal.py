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

"""Generic multimodal batch collation and token-type alignment helpers."""

from collections.abc import Sequence
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf


def load_multimodal_processor(cfg: DictConfig) -> Any:
    """Load the HuggingFace multimodal processor configured for the actor."""
    from transformers import AutoProcessor

    model_path = (
        OmegaConf.select(cfg, "actor.model.model_path", default=None)
        or OmegaConf.select(cfg, "actor.tokenizer.tokenizer_model", default=None)
        or OmegaConf.select(cfg, "rollout.model.model_path", default=None)
    )
    if not model_path:
        raise ValueError(
            "Cannot load multimodal AutoProcessor: none of "
            "actor.model.model_path, actor.tokenizer.tokenizer_model, or "
            "rollout.model.model_path is configured."
        )
    trust_remote_code = bool(
        OmegaConf.select(cfg, "actor.model.trust_remote_code", default=True)
    )
    return AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
    )


def _normalize_tensor_list(
    value: torch.Tensor | Sequence[torch.Tensor],
) -> list[torch.Tensor]:
    if torch.is_tensor(value):
        return [value]
    return list(value)


def materialize_multimodal_inputs(
    payloads: list[dict | None],
    device: str | torch.device,
    *,
    input_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    aligned_mode: bool = False,
) -> dict[str, torch.Tensor]:
    """Build one microbatch's vision tensors and optional ``mm_token_type_ids`` in row order.

    Args:
        payloads: Per-row multimodal payload dicts (``None`` for text-only rows).
        device: Target accelerator device.
        input_ids: Dense token tensor required when ``aligned_mode=True``.
        attention_mask: Dense boolean mask required when ``aligned_mode=True``.
        aligned_mode: Whether rows carry aligned ``mm_token_type_ids``.

    Returns:
        Dict containing concatenated vision tensors (such as ``pixel_values`` /
        ``image_grid_thw`` or ``pixel_values_videos`` / ``video_grid_thw``) and
        optionally ``mm_token_type_ids`` on ``device``.
    """
    if aligned_mode and (input_ids is None or attention_mask is None):
        raise ValueError(
            "aligned_mode=True requires both input_ids and attention_mask."
        )
    tensor_chunks: dict[str, list[torch.Tensor]] = {}
    token_types = (
        torch.zeros(input_ids.shape, dtype=torch.uint8) if aligned_mode else None
    )
    if aligned_mode and not payloads:
        payloads = [None] * input_ids.shape[0]
    if aligned_mode and len(payloads) != input_ids.shape[0]:
        raise ValueError(
            "Aligned multi_modal_inputs must align with the training batch: "
            f"expected {input_ids.shape[0]} rows, got {len(payloads)}."
        )

    for row, entry in enumerate(payloads):
        if aligned_mode:
            if not entry:
                continue
            if "mm_token_type_ids" not in entry:
                raise ValueError(
                    "Aligned multimodal training rows must include mm_token_type_ids."
                )
            row_mask = attention_mask[row].bool().cpu()
            valid_len = int(row_mask.sum().item())
            row_types = torch.as_tensor(
                entry["mm_token_type_ids"], dtype=torch.uint8
            ).cpu()
            if row_types.ndim != 1:
                raise ValueError(
                    f"Row {row} mm_token_type_ids must be 1D, "
                    f"got shape {tuple(row_types.shape)}."
                )
            if len(row_types) > valid_len:
                raise ValueError(
                    f"Row {row} mm_token_type_ids length ({len(row_types)}) exceeds "
                    f"active sequence length ({valid_len})."
                )
            if len(row_types) < valid_len:
                padded_types = torch.zeros(valid_len, dtype=torch.uint8)
                padded_types[: len(row_types)] = row_types
                row_types = padded_types
            token_types[row, row_mask] = row_types
        elif entry and "mm_token_type_ids" in entry:
            raise ValueError(
                "Aligned multimodal rows with mm_token_type_ids require aligned_mode=True."
            )
        if not entry:
            continue
        if (entry.get("pixel_values") is not None) != (
            entry.get("image_grid_thw") is not None
        ):
            raise ValueError(
                f"Row {row} must provide pixel_values and image_grid_thw together."
            )
        if (entry.get("pixel_values_videos") is not None) != (
            entry.get("video_grid_thw") is not None
        ):
            raise ValueError(
                f"Row {row} must provide pixel_values_videos and video_grid_thw together."
            )
        for key, value in entry.items():
            if key == "mm_token_type_ids" or value is None:
                continue
            chunks = _normalize_tensor_list(value)
            if chunks:
                tensor_chunks.setdefault(key, []).extend(chunks)

    result: dict[str, torch.Tensor] = (
        {"mm_token_type_ids": token_types.to(device)} if token_types is not None else {}
    )
    for key, chunks in tensor_chunks.items():
        result[key] = torch.cat(chunks, dim=0).to(device)
    return result


def dense_token_inputs(batch: dict) -> dict:
    """Pad ragged microbatch token inputs into dense 2D tensors.

    Args:
        batch: Microbatch dict whose ``input_ids`` is either a 2D tensor or a
            list of 1D token tensors.

    Returns:
        Dict with dense 2D ``input_ids`` and ``attention_mask`` tensors.
    """
    if torch.is_tensor(batch["input_ids"]):
        return batch
    from torch.nn.utils.rnn import pad_sequence

    tokens = pad_sequence(batch["input_ids"], batch_first=True)
    if "attention_mask" in batch:
        mask = pad_sequence(batch["attention_mask"], batch_first=True)
    else:
        lengths = torch.tensor(
            [len(row) for row in batch["input_ids"]], device=tokens.device
        )
        mask = (
            torch.arange(tokens.shape[1], device=tokens.device)[None, :]
            < lengths[:, None]
        )
    return {
        **batch,
        "input_ids": tokens,
        "attention_mask": mask,
    }
