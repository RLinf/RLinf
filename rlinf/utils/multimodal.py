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

"""Shared multimodal processor loading and vision tensor collation helpers."""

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


def collate_vision_tensors(
    payloads: Sequence[dict[str, Any] | None],
    device: str | torch.device,
    *,
    require_paired_grids: bool = False,
) -> dict[str, torch.Tensor]:
    """Concatenate per-row vision tensors in row order and move them to ``device``.

    Skips ``None`` entries and ``mm_token_type_ids`` (which backends align with
    their own sequence layout).

    Args:
        payloads: Per-row multimodal payload dicts (``None`` for text-only rows).
        device: Target accelerator device.
        require_paired_grids: When ``True``, require ``pixel_values``/``image_grid_thw``
            and ``pixel_values_videos``/``video_grid_thw`` to appear in pairs.

    Returns:
        Dict mapping each present vision key to its concatenated tensor on ``device``.
    """
    tensor_chunks: dict[str, list[torch.Tensor]] = {}
    for row, entry in enumerate(payloads):
        if not entry:
            continue
        if require_paired_grids:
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

    return {
        key: torch.cat(chunks, dim=0).to(device)
        for key, chunks in tensor_chunks.items()
    }
