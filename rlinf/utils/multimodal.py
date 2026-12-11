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

"""Generic multimodal token-type masking, token-ID lookup, and batch collation."""

from collections.abc import Sequence
from typing import Any

import torch

_VISUAL_SPECIAL_TOKEN_ATTRS = (
    "vision_start_token_id",
    "vision_end_token_id",
    "image_token_id",
    "video_token_id",
)
_DEFAULT_VISUAL_SPECIAL_TOKENS = (
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
)


def _is_valid_token_id(value: Any, unk_token_id: int | None = None) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0
        and (unk_token_id is None or value != unk_token_id)
    )


def get_visual_special_token_ids(config_or_processor: Any) -> list[int]:
    """Extract sorted unique visual special token IDs from a config, processor, or tokenizer.

    Args:
        config_or_processor: HuggingFace model config, processor, or tokenizer.

    Returns:
        Sorted list of valid integer visual special token IDs (empty if none exist).
    """
    tokenizer = getattr(config_or_processor, "tokenizer", config_or_processor)
    unk_token_id = getattr(tokenizer, "unk_token_id", None)
    token_ids: set[int] = set()

    candidates = [config_or_processor]
    nested_config = getattr(config_or_processor, "config", None)
    if nested_config is not None:
        candidates.append(nested_config)
    vision_config = getattr(config_or_processor, "vision_config", None)
    if vision_config is not None:
        candidates.append(vision_config)
    if tokenizer is not config_or_processor:
        candidates.append(tokenizer)

    for source in candidates:
        for attr in _VISUAL_SPECIAL_TOKEN_ATTRS:
            token_id = getattr(source, attr, None)
            if _is_valid_token_id(token_id, unk_token_id):
                token_ids.add(token_id)

    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        vocab = get_vocab()
        if isinstance(vocab, dict):
            for token_str in _DEFAULT_VISUAL_SPECIAL_TOKENS:
                token_id = vocab.get(token_str)
                if _is_valid_token_id(token_id, unk_token_id):
                    token_ids.add(token_id)

    return sorted(token_ids)


def build_mm_token_type_ids(
    seq_len: int, image_spans: Sequence[Sequence[int]]
) -> torch.Tensor:
    """Build 1D uint8 ``mm_token_type_ids`` (0=text, 1=image) for real spans.

    Args:
        seq_len: Total token sequence length.
        image_spans: Half-open ``[start, end)`` spans of image pad tokens.

    Returns:
        1D ``torch.uint8`` tensor of shape ``(seq_len,)``.
    """
    token_types = torch.zeros(seq_len, dtype=torch.uint8)
    for start, end in image_spans:
        if not (0 < start < end < seq_len):
            raise ValueError(
                f"Image span [{start}, {end}) must lie strictly inside sequence length {seq_len}."
            )
        token_types[start:end] = 1
    return token_types


def _normalize_tensor_list(
    value: torch.Tensor | Sequence[torch.Tensor],
) -> list[torch.Tensor]:
    if torch.is_tensor(value):
        return [value]
    return list(value)


def collate_fsdp_multimodal_inputs(
    payloads: list[dict | None],
    device: str | torch.device,
) -> dict[str, torch.Tensor]:
    """Collate non-empty per-row multimodal tensors for FSDP forward passes.

    Args:
        payloads: Per-row multimodal payload dicts (``None`` for text-only rows).
        device: Target accelerator device.

    Returns:
        Dict of concatenated multimodal tensors moved to ``device``.
    """
    non_empty = [inputs for inputs in payloads if inputs]
    if not non_empty:
        return {}
    if any("mm_token_type_ids" in inputs for inputs in non_empty):
        raise ValueError(
            "Aligned multi-turn multimodal inputs with mm_token_type_ids require "
            "Megatron-Bridge, not FSDP."
        )
    collated = {}
    for key in non_empty[0]:
        parts: list[torch.Tensor] = []
        for inputs in non_empty:
            parts.extend(_normalize_tensor_list(inputs[key]))
        collated[key] = torch.cat(parts, dim=0).to(device)
    return collated


def materialize_multimodal_inputs(
    payloads: list[dict | None],
    device: str | torch.device,
    *,
    input_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    aligned_mode: bool = False,
) -> dict[str, torch.Tensor]:
    """Build one microbatch's pixels and optional ``mm_token_type_ids`` in row order.

    Args:
        payloads: Per-row multimodal payload dicts (``None`` for text-only rows).
        device: Target accelerator device.
        input_ids: Dense token tensor required when ``aligned_mode=True``.
        attention_mask: Dense boolean mask required when ``aligned_mode=True``.
        aligned_mode: Whether rows carry aligned ``mm_token_type_ids``.

    Returns:
        Dict containing concatenated ``pixel_values``, ``image_grid_thw``, and
        optionally ``mm_token_type_ids`` on ``device``.
    """
    if aligned_mode and (input_ids is None or attention_mask is None):
        raise ValueError(
            "aligned_mode=True requires both input_ids and attention_mask."
        )
    pixels: list[torch.Tensor] = []
    grids: list[torch.Tensor] = []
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
        pixels.extend(_normalize_tensor_list(entry["pixel_values"]))
        grids.extend(_normalize_tensor_list(entry["image_grid_thw"]))

    result: dict[str, torch.Tensor] = (
        {"mm_token_type_ids": token_types.to(device)} if token_types is not None else {}
    )
    if not pixels:
        return result
    return {
        **result,
        "pixel_values": torch.cat(pixels, dim=0).to(device),
        "image_grid_thw": torch.cat(grids, dim=0).to(device),
    }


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
