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

"""Read-side multimodal tensor reconstruction for Session Server payloads."""

from collections import OrderedDict
from collections.abc import MutableMapping
from typing import Any, Optional

import torch
from omegaconf import DictConfig, OmegaConf

from rlinf.utils.multimodal import build_mm_token_type_ids
from rlinf.utils.multimodal_image import process_single_image
from rlinf.workers.rollout.session_server.payload import PayloadPart

__all__ = [
    "build_segment_multimodal_inputs",
    "get_multimodal_assembly_context",
]

_DEFAULT_ASSEMBLY_IMAGE_CACHE_MAX_ITEMS = 64


def get_multimodal_assembly_context(
    cfg: DictConfig,
    processor_cache: Optional[dict[str, Any]] = None,
) -> tuple[Any, Optional[torch.dtype], OrderedDict]:
    """Lazily load and cache ``(processor, pixel_dtype, image_cache)`` for assembly.

    Args:
        cfg: Run configuration providing ``rollout.model.model_path`` and precision.
        processor_cache: Worker-owned dict used to cache the loaded processor
            and image LRU across groups.

    Returns:
        Tuple of ``(processor, pixel_dtype, image_cache)``.
    """
    model_path = OmegaConf.select(cfg, "rollout.model.model_path", default=None)
    if not model_path:
        raise ValueError(
            "Multimodal payload assembly requires rollout.model.model_path to be configured."
        )
    trust_remote_code = bool(
        OmegaConf.select(cfg, "rollout.model.trust_remote_code", default=False)
    )
    precision = OmegaConf.select(cfg, "actor.model.precision", default=None)
    if precision is None:
        precision = OmegaConf.select(cfg, "rollout.model.precision", default=None)
    cache_key = f"{model_path}:{trust_remote_code}:{precision}"

    if processor_cache is not None and cache_key in processor_cache:
        return processor_cache[cache_key]

    from transformers import AutoProcessor

    from rlinf.utils.precision import torch_dtype_from_precision

    processor = AutoProcessor.from_pretrained(
        model_path, trust_remote_code=trust_remote_code
    )
    pixel_dtype = (
        torch_dtype_from_precision(precision) if precision is not None else None
    )
    image_cache: OrderedDict = OrderedDict()
    context = (processor, pixel_dtype, image_cache)
    if processor_cache is not None:
        processor_cache[cache_key] = context
    return context


def build_segment_multimodal_inputs(
    last_part: PayloadPart,
    seq_len: int,
    image_blobs: dict[str, bytes],
    processor: Any,
    *,
    pixel_dtype: Optional[torch.dtype] = None,
    image_cache: Optional[MutableMapping] = None,
) -> Optional[dict[str, Any]]:
    """Reconstruct aligned ``multi_modal_inputs`` for one assembled segment.

    Args:
        last_part: Final ``PayloadPart`` of the continuous segment, carrying
            the active ``image_hashes`` and ``image_spans`` for that segment.
        seq_len: Total token length of the assembled segment.
        image_blobs: Group-level deduplicated mapping from SHA-256 hex digest
            to raw image bytes.
        processor: HuggingFace multimodal processor.
        pixel_dtype: Optional target dtype for ``pixel_values``.
        image_cache: Optional thread-safe LRU cache passed to
            :func:`process_single_image`.

    Returns:
        Dict with ``pixel_values``, ``image_grid_thw``, and
        ``mm_token_type_ids``, or ``None`` if the segment carries no images.
    """
    if not last_part.image_hashes:
        return None
    if processor is None:
        raise ValueError(
            f"Group {last_part.group_id} carries multimodal payloads but no "
            "processor was supplied to assemble_group_payload."
        )
    spans = last_part.image_spans
    if not spans or len(spans) != len(last_part.image_hashes):
        raise ValueError(
            f"Group {last_part.group_id} traj {last_part.traj_index} turn "
            f"{last_part.turn_index}: expected {len(last_part.image_hashes)} "
            f"image_spans, got {len(spans) if spans else 0}."
        )

    pixel_list: list[torch.Tensor] = []
    grid_list: list[torch.Tensor] = []
    for index, (img_hash, span) in enumerate(zip(last_part.image_hashes, spans)):
        blob = image_blobs.get(img_hash)
        if blob is None:
            raise ValueError(
                f"Group {last_part.group_id} is missing image blob for hash "
                f"{img_hash!r} (traj {last_part.traj_index}, turn "
                f"{last_part.turn_index}, image {index})."
            )
        pixels, grid_thw, num_tokens = process_single_image(
            blob,
            processor,
            dtype=pixel_dtype,
            cache=image_cache,
            cache_max_items=_DEFAULT_ASSEMBLY_IMAGE_CACHE_MAX_ITEMS,
        )
        start, end = span
        if end - start != num_tokens:
            raise ValueError(
                f"Group {last_part.group_id} traj {last_part.traj_index} turn "
                f"{last_part.turn_index} image {index}: span [{start}, {end}) "
                f"has width {end - start}, but processor produced {num_tokens} tokens."
            )
        pixel_list.append(pixels)
        grid_list.append(grid_thw)

    return {
        "pixel_values": pixel_list,
        "image_grid_thw": torch.cat(grid_list, dim=0),
        "mm_token_type_ids": build_mm_token_type_ids(seq_len, spans),
    }
