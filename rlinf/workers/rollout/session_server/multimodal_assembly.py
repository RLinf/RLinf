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

"""Read-side multimodal placeholder expansion for Session Server payloads."""

from collections.abc import MutableMapping
from typing import Any, Optional

from rlinf.workers.rollout.session_server.payload import PayloadPart

__all__ = ["expand_segment_multimodal_inputs"]


def expand_segment_multimodal_inputs(
    seq_ids: list[int],
    prompt_len: int,
    response_mask: Optional[list[bool]],
    rollout_logprobs: Optional[list[float]],
    last_part: PayloadPart,
    image_blobs: dict[str, bytes],
    processor: Any,
    *,
    pixel_dtype: Any = None,
    image_processor_device: Optional[str] = None,
    image_cache: Optional[MutableMapping] = None,
    cache_max_items: Optional[int] = None,
    cache_max_bytes: Optional[int] = None,
    segment_image_hashes: Optional[list[str]] = None,
    last_prompt_len: Optional[int] = None,
) -> tuple[
    list[int],
    int,
    Optional[list[bool]],
    Optional[list[float]],
    Optional[dict[str, Any]],
]:
    """Expand compact single-placeholder image tokens and build multimodal inputs.

    Args:
        seq_ids: Compact segment token IDs containing one ``image_token_id``
            placeholder per image in ``last_part.image_hashes``.
        prompt_len: Compact prompt token length of the segment.
        response_mask: Optional compact per-token mask (length ``len(seq_ids)``).
        rollout_logprobs: Optional compact response logprobs (length
            ``len(seq_ids) - prompt_len``).
        last_part: Final ``PayloadPart`` of the continuous segment, carrying
            the active ``image_hashes`` and engine ``prompt_tokens``.
        image_blobs: Group-level deduplicated mapping from SHA-256 hex digest
            to raw image bytes.
        processor: HuggingFace multimodal processor.
        pixel_dtype: Optional target dtype (or precision string/int) for
            ``pixel_values``.
        image_processor_device: Device forwarded to the image processor.
        image_cache: Optional CPU LRU cache passed to :func:`process_single_image`.
        cache_max_items: Optional override for :func:`process_single_image`'s
            item limit (``None`` keeps its default).
        cache_max_bytes: Maximum total tensor bytes retained in ``image_cache``
            (``0`` disables caching; ``None`` imposes no byte cap).
        segment_image_hashes: Optional full ordered image SHA-256 digests for
            the segment when ``last_part`` stores delta ``image_hashes``.
            Defaults to ``last_part.image_hashes``.
        last_prompt_len: Optional compact prompt length of ``last_part`` when
            ``last_part`` stores delta ``input_ids``. Defaults to
            ``len(last_part.input_ids)``.

    Returns:
        Tuple ``(expanded_ids, expanded_prompt_len, expanded_mask,
        expanded_logprobs, multi_modal_inputs)``. When the segment carries
        no images, returns the inputs unchanged with ``multi_modal_inputs=None``.
    """
    active_image_hashes = (
        last_part.image_hashes if segment_image_hashes is None else segment_image_hashes
    )
    resolved_last_prompt_len = (
        len(last_part.input_ids) if last_prompt_len is None else last_prompt_len
    )
    if not active_image_hashes:
        if (
            last_part.prompt_tokens is not None
            and last_part.prompt_tokens > 0
            and resolved_last_prompt_len != last_part.prompt_tokens
        ):
            raise ValueError(
                f"Group {last_part.group_id} traj {last_part.traj_index} turn "
                f"{last_part.turn_index}: prompt length {resolved_last_prompt_len} "
                f"disagrees with engine prompt_tokens={last_part.prompt_tokens}."
            )
        return seq_ids, prompt_len, response_mask, rollout_logprobs, None
    if processor is None:
        raise ValueError(
            f"Group {last_part.group_id} carries multimodal payloads but no "
            "processor was supplied to assemble_group_payload."
        )

    import torch

    from rlinf.utils.multimodal import (
        build_mm_token_type_ids,
        process_single_image,
        resolve_image_token_id,
    )

    image_token_id = resolve_image_token_id(processor)
    placeholder_positions = [
        idx for idx, tok in enumerate(seq_ids) if tok == image_token_id
    ]
    if len(placeholder_positions) != len(active_image_hashes):
        raise ValueError(
            f"Group {last_part.group_id} traj {last_part.traj_index} turn "
            f"{last_part.turn_index}: expected {len(active_image_hashes)} "
            f"image placeholder tokens (id={image_token_id}), found "
            f"{len(placeholder_positions)}."
        )
    prompt_scope = resolved_last_prompt_len
    for idx, pos in enumerate(placeholder_positions):
        if pos >= prompt_scope or (response_mask is not None and response_mask[pos]):
            raise ValueError(
                f"Group {last_part.group_id} traj {last_part.traj_index} turn "
                f"{last_part.turn_index}: image placeholder {idx} at token "
                f"index {pos} falls inside a model response span."
            )

    resolved_dtype = pixel_dtype
    if resolved_dtype is not None and not isinstance(resolved_dtype, torch.dtype):
        from rlinf.utils.precision import torch_dtype_from_precision

        resolved_dtype = torch_dtype_from_precision(resolved_dtype)

    pixel_list: list[torch.Tensor] = []
    grid_list: list[torch.Tensor] = []
    token_counts: list[int] = []
    for index, img_hash in enumerate(active_image_hashes):
        blob = image_blobs.get(img_hash)
        if blob is None:
            raise ValueError(
                f"Group {last_part.group_id} is missing image blob for hash "
                f"{img_hash!r} (traj {last_part.traj_index}, turn "
                f"{last_part.turn_index}, image {index})."
            )
        cache_kwargs: dict[str, Any] = {}
        if cache_max_items is not None:
            cache_kwargs["cache_max_items"] = cache_max_items
        if cache_max_bytes is not None:
            cache_kwargs["cache_max_bytes"] = cache_max_bytes
        pixels, grid_thw, num_tokens = process_single_image(
            blob,
            processor,
            dtype=resolved_dtype,
            device=image_processor_device,
            cache=image_cache,
            **cache_kwargs,
        )
        if num_tokens <= 0:
            raise ValueError(
                f"Group {last_part.group_id} traj {last_part.traj_index} turn "
                f"{last_part.turn_index} image {index}: processor returned "
                f"non-positive visual token count {num_tokens}."
            )
        pixel_list.append(pixels)
        grid_list.append(grid_thw)
        token_counts.append(num_tokens)

    expanded_ids: list[int] = []
    expanded_prompt_len = prompt_len
    expanded_mask: Optional[list[bool]] = [] if response_mask is not None else None
    expanded_logprobs: Optional[list[float]] = (
        [] if rollout_logprobs is not None else None
    )
    spans: list[list[int]] = []
    cursor = 0
    for pos, num_tokens in zip(placeholder_positions, token_counts):
        expanded_ids.extend(seq_ids[cursor:pos])
        if expanded_mask is not None and response_mask is not None:
            expanded_mask.extend(response_mask[cursor:pos])
        if expanded_logprobs is not None and rollout_logprobs is not None:
            resp_lo = max(cursor, prompt_len)
            if pos > resp_lo:
                expanded_logprobs.extend(
                    rollout_logprobs[resp_lo - prompt_len : pos - prompt_len]
                )

        span_start = len(expanded_ids)
        expanded_ids.extend([image_token_id] * num_tokens)
        spans.append([span_start, len(expanded_ids)])
        if expanded_mask is not None:
            expanded_mask.extend([False] * num_tokens)
        if pos < prompt_len:
            expanded_prompt_len += num_tokens - 1
        elif expanded_logprobs is not None:
            expanded_logprobs.extend([0.0] * num_tokens)
        cursor = pos + 1

    expanded_ids.extend(seq_ids[cursor:])
    if expanded_mask is not None and response_mask is not None:
        expanded_mask.extend(response_mask[cursor:])
    if expanded_logprobs is not None and rollout_logprobs is not None:
        resp_lo = max(cursor, prompt_len)
        if len(seq_ids) > resp_lo:
            expanded_logprobs.extend(rollout_logprobs[resp_lo - prompt_len :])

    last_kept = len(seq_ids) - resolved_last_prompt_len
    expanded_last_prompt_len = len(expanded_ids) - last_kept
    if (
        last_part.prompt_tokens is not None
        and last_part.prompt_tokens > 0
        and expanded_last_prompt_len != last_part.prompt_tokens
    ):
        raise ValueError(
            f"Group {last_part.group_id} traj {last_part.traj_index} turn "
            f"{last_part.turn_index}: actor processor expanded prompt to "
            f"{expanded_last_prompt_len} tokens, expected engine "
            f"prompt_tokens={last_part.prompt_tokens}."
        )

    pixel_values = (
        torch.cat(pixel_list, dim=0) if len(pixel_list) > 1 else pixel_list[0].clone()
    )
    image_grid_thw = (
        torch.cat(grid_list, dim=0) if len(grid_list) > 1 else grid_list[0].clone()
    )
    mm_inputs = {
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
        "mm_token_type_ids": build_mm_token_type_ids(len(expanded_ids), spans),
    }
    return (
        expanded_ids,
        expanded_prompt_len,
        expanded_mask,
        expanded_logprobs,
        mm_inputs,
    )
