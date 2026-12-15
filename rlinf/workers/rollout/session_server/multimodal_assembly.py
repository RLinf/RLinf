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

"""Read-side multimodal trajectory assembly for Session Server payloads."""

import io
from collections import OrderedDict
from collections.abc import MutableMapping
from typing import Any, Optional

from rlinf.workers.rollout.session_server.media_store import decode_base64_image
from rlinf.workers.rollout.session_server.payload import PayloadPart

__all__ = [
    "assemble_multimodal_trajectory",
    "expand_segment_multimodal_inputs",
    "get_multimodal_assembly_context",
]


def _decode_image_b64(encoded: str) -> Any:
    """Decode one base64 string or data URI into an RGB PIL image."""
    from PIL import Image

    raw, _ = decode_base64_image(encoded)
    with Image.open(io.BytesIO(raw)) as img:
        return img.convert("RGB")


def _extract_1d_ints(tensor: Any) -> list[int]:
    if hasattr(tensor, "detach"):
        return tensor.detach().cpu().reshape(-1).tolist()
    return [int(x) for x in tensor]


def _resolve_image_token_id(
    processor: Any,
    proc_ids: list[int],
    mm_types: Optional[list[int]],
) -> Optional[int]:
    """Identify the single image placeholder token ID when one exists."""
    for obj in (processor, getattr(processor, "tokenizer", None)):
        token_id = getattr(obj, "image_token_id", None)
        if isinstance(token_id, int) and not isinstance(token_id, bool):
            return token_id
    if mm_types is not None and len(mm_types) == len(proc_ids):
        vision_ids = {tok for tok, mtype in zip(proc_ids, mm_types) if mtype != 0}
        if len(vision_ids) == 1:
            return next(iter(vision_ids))
    return None


def _matches_single_placeholder_expansion(
    recorded: list[int], proc_ids: list[int], image_token_id: int
) -> bool:
    """Return True iff ``proc_ids`` expands ``image_token_id`` runs of ``recorded``."""
    i = 0
    j = 0
    n_rec = len(recorded)
    n_proc = len(proc_ids)
    while i < n_rec and j < n_proc:
        if recorded[i] == image_token_id:
            rec_start = i
            while i < n_rec and recorded[i] == image_token_id:
                i += 1
            proc_start = j
            while j < n_proc and proc_ids[j] == image_token_id:
                j += 1
            if (j - proc_start) < (i - rec_start):
                return False
        else:
            if recorded[i] != proc_ids[j]:
                return False
            i += 1
            j += 1
    return i == n_rec and j == n_proc


def _matches_mm_type_segments(
    recorded: list[int], proc_ids: list[int], mm_types: list[int]
) -> bool:
    """Verify exact non-vision text segments around multi-ID expanded vision spans."""
    segments: list[list[int]] = []
    span_lens: list[int] = []
    current: list[int] = []
    in_vision = False
    for tok, mtype in zip(proc_ids, mm_types):
        if mtype != 0:
            if not in_vision:
                segments.append(current)
                current = []
                span_lens.append(1)
                in_vision = True
            else:
                span_lens[-1] += 1
        else:
            in_vision = False
            current.append(tok)
    if not span_lens:
        return recorded == proc_ids
    segments.append(current)

    first = segments[0]
    if recorded[: len(first)] != first:
        return False
    cur = len(first)
    last = segments[-1]
    end = len(recorded) - len(last)
    if end < cur or (last and recorded[end:] != last):
        return False

    for seg, span_len in zip(segments[1:-1], span_lens[:-1]):
        min_pos = cur + 1
        max_pos = min(end - len(seg), cur + span_len)
        if min_pos > max_pos:
            return False
        if not seg:
            cur = min_pos
            continue
        seg_len = len(seg)
        found = -1
        for pos in range(min_pos, max_pos + 1):
            if recorded[pos : pos + seg_len] == seg:
                found = pos
                break
        if found < 0:
            return False
        cur = found + seg_len
    tail_gap = end - cur
    return 1 <= tail_gap <= span_lens[-1]


def _expand_image_placeholders(
    recorded: list[int],
    image_token_id: int,
    image_count: int,
    image_grid_thw: Any,
    merge_size: int,
    location: str,
) -> tuple[list[int], list[int]]:
    """Expand one marker per image according to its grid, preserving the text IDs."""
    grids = image_grid_thw.reshape(-1, 3).tolist()
    markers = [i for i, token in enumerate(recorded) if token == image_token_id]
    if len(markers) != image_count or len(grids) != image_count:
        raise ValueError(
            f"{location}: expected one placeholder and grid per image, "
            f"got {len(markers)} placeholders, {len(grids)} grids and {image_count} images."
        )
    ids = []
    types = []
    cursor = 0
    for pos, (t, h, w) in zip(markers, grids, strict=True):
        width, remainder = divmod(t * h * w, merge_size**2)
        if remainder or width <= 0:
            raise ValueError(
                f"{location}: image_grid_thw {[t, h, w]} is incompatible "
                f"with merge_size={merge_size}."
            )
        ids.extend(recorded[cursor:pos])
        types.extend([0] * (pos - cursor))
        ids.extend([image_token_id] * width)
        types.extend([1] * width)
        cursor = pos + 1
    ids.extend(recorded[cursor:])
    types.extend([0] * (len(recorded) - cursor))
    return ids, types


def _verify_tito_input_ids(
    recorded: list[int],
    proc_ids: list[int],
    *,
    processor: Any,
    mm_token_type_ids: Any,
    image_grid_thw: Any,
    image_count: int,
    group_id: int,
    traj_index: int,
    turn_index: int,
) -> None:
    """Verify actor processor token IDs match caller-supplied TITO ``input_ids``.

    When the processor exposes a grid and merge size, check the position
    and width of each image rather than just the total sequence length.
    """
    mm_types = (
        _extract_1d_ints(mm_token_type_ids) if mm_token_type_ids is not None else None
    )
    image_token_id = _resolve_image_token_id(processor, proc_ids, mm_types)
    merge_size = getattr(
        getattr(processor, "image_processor", None), "merge_size", None
    )
    if image_token_id is not None and image_grid_thw is not None and merge_size:
        location = f"group {group_id} trajectory {traj_index} turn {turn_index}"
        expected_ids, expected_types = _expand_image_placeholders(
            recorded, image_token_id, image_count, image_grid_thw, merge_size, location
        )
        if len(expected_ids) != len(proc_ids):
            raise ValueError(
                f"{location}: image_grid_thw implies {len(expected_ids)} tokens, "
                f"but the processor returned {len(proc_ids)}."
            )
        if mm_types is not None and mm_types != expected_types:
            raise ValueError(
                f"{location}: mm_token_type_ids disagree with image_grid_thw."
            )
        matched = proc_ids == expected_ids
    elif proc_ids == recorded:
        return
    elif image_token_id is not None:
        matched = _matches_single_placeholder_expansion(
            recorded, proc_ids, image_token_id
        )
    elif mm_types is not None and len(mm_types) == len(proc_ids) and any(mm_types):
        matched = _matches_mm_type_segments(recorded, proc_ids, mm_types)
    else:
        matched = False
    if not matched:
        raise ValueError(
            f"Multimodal TITO input_ids mismatch for group {group_id} "
            f"trajectory {traj_index} turn {turn_index}: actor processor "
            f"produced {len(proc_ids)} tokens that do not match recorded "
            f"caller input_ids (len={len(recorded)})."
        )


def assemble_multimodal_trajectory(
    group_id: int,
    traj_index: int,
    trained_turns: list[PayloadPart],
    kept_lens: dict,
    ended: dict,
    reward: Any,
    return_logprobs: bool,
    processor: Any,
    response_budget: Optional[int] = None,
    pixel_dtype: Optional[str] = None,
    expect_topk: bool = False,
    image_processor_device: Optional[str] = None,
) -> dict[str, Any]:
    """Fold one multimodal/text-mode trajectory into a single episode sequence.

    Replay assembly runs with an unbounded token budget by default
    (``response_budget=None``) so turns already generated and kept are never
    dropped on the read side. Text-only turns (``image_data=None``) are
    supported and omit ``pixel_values`` / ``image_grid_thw`` when no images
    appear in the trajectory. In TITO multimodal mode (where turn 0 carries
    caller-supplied ``input_ids``), image-free turns consume ``part.input_ids``
    directly without re-tokenization, while image-bearing turns verify that
    actor processor token IDs match ``part.input_ids`` up to image placeholder
    expansion.
    """
    is_tito = bool(trained_turns and trained_turns[0].input_ids)
    if not is_tito and any(bool(part.input_ids) for part in trained_turns):
        raise ValueError(
            f"Multimodal trajectory {traj_index} of group {group_id} mixes "
            "TITO input_ids with text-only multimodal turns."
        )
    needs_processor = (not is_tito) or any(
        bool(part.image_data) for part in trained_turns
    )
    if needs_processor:
        assert processor is not None, (
            f"group {group_id} trajectory {traj_index} carries multimodal delta_text "
            "parts, which require a HuggingFace processor for read-side assembly"
        )
    from rlinf.data.multimodal_episode import IncrementalEpisodeTokens

    # Replay assembly defaults to an unbounded budget so turns that were
    # already generated and kept are never silently dropped on the read side.
    budget = int(response_budget) if response_budget is not None else 10**9
    episode = IncrementalEpisodeTokens(response_budget=budget)
    v_starts: list[int] = []
    v_ends: list[int] = []
    turn_is_end = False
    seq_topk_ids: Optional[list[list[int]]] = [] if expect_topk else None
    seq_topk_logprobs: Optional[list[list[float]]] = [] if expect_topk else None

    last_pos = len(trained_turns) - 1
    for turn_pos, part in enumerate(trained_turns):
        if part.turn_index != turn_pos:
            raise ValueError(
                f"Multimodal trajectory {traj_index} of group {group_id} has "
                f"non-contiguous trained turn {part.turn_index} at position "
                f"{turn_pos}: dropping non-final turns is not supported in "
                "stateless multimodal mode."
            )
        kept = kept_lens.get(part.turn_index)
        assert kept is not None, (
            f"trajectory {traj_index} turn {part.turn_index} of group "
            f"{group_id} has no declared kept length"
        )
        assert part.delta_text is not None, (
            f"trajectory {traj_index} turn {part.turn_index} of group "
            f"{group_id} is missing delta_text in multimodal trajectory"
        )
        if turn_pos < last_pos and kept < len(part.output_ids):
            raise ValueError(
                f"Multimodal trajectory {traj_index} of group {group_id} "
                f"cannot truncate non-final turn {part.turn_index} "
                f"(kept_len={kept} < output_len={len(part.output_ids)}): "
                "later turns already conditioned on the full output."
            )
        turn_images = (
            [_decode_image_b64(encoded) for encoded in part.image_data]
            if part.image_data
            else None
        )
        if is_tito and not turn_images:
            turn_inputs: dict[str, Any] = {
                "input_ids": [int(tok) for tok in part.input_ids]
            }
        else:
            # Scope the device to the HF image processor, leaving text handling unchanged.
            kwargs = {}
            if turn_images and image_processor_device is not None:
                kwargs["images_kwargs"] = {"device": image_processor_device}
            turn_inputs = processor(
                text=[part.delta_text],
                images=turn_images,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
                **kwargs,
            )
            if is_tito:
                _verify_tito_input_ids(
                    [int(tok) for tok in part.input_ids],
                    _extract_1d_ints(turn_inputs["input_ids"]),
                    processor=processor,
                    mm_token_type_ids=turn_inputs.get("mm_token_type_ids"),
                    image_grid_thw=turn_inputs.get("image_grid_thw"),
                    image_count=len(turn_images),
                    group_id=group_id,
                    traj_index=traj_index,
                    turn_index=part.turn_index,
                )
        if turn_pos == 0:
            episode.start_episode(prompt_text=part.delta_text, inputs=turn_inputs)
        else:
            committed = episode.append_user_observation(
                delta_text=part.delta_text,
                delta_inputs=turn_inputs,
            )
            if not committed:
                raise ValueError(
                    f"Replay assembly dropped observation on group {group_id} "
                    f"trajectory {traj_index} turn {part.turn_index}: "
                    f"response_budget={budget} exceeded at "
                    f"response_length={episode.response_length}."
                )

        if (
            part.prompt_tokens is not None
            and part.prompt_tokens > 0
            and len(episode.input_ids) != part.prompt_tokens
        ):
            raise ValueError(
                f"Multimodal prompt token count mismatch for group {group_id} "
                f"trajectory {traj_index} turn {part.turn_index}: actor "
                f"processor produced {len(episode.input_ids)} tokens, expected "
                f"engine prompt_tokens={part.prompt_tokens}."
            )

        if return_logprobs:
            assert part.logprobs is not None, (
                f"trajectory {traj_index} turn {part.turn_index} of group "
                f"{group_id} has no logprobs but the result must carry them"
            )
            turn_lps = part.logprobs[:kept]
        else:
            turn_lps = part.logprobs[:kept] if part.logprobs is not None else None

        prev_resp_count = len(episode.response_positions)
        episode.append_assistant_response(
            response_ids=part.output_ids[:kept],
            response_text=part.output_text or "",
            token_logprobs=turn_lps,
        )
        added_resp = len(episode.response_positions) - prev_resp_count
        has_part_topk = part.topk_ids is not None and part.topk_logprobs is not None
        assert (part.topk_ids is None) == (part.topk_logprobs is None), (
            f"trajectory {traj_index} turn {part.turn_index} of group "
            f"{group_id} has mismatched topk_ids / topk_logprobs presence"
        )
        if has_part_topk:
            assert len(part.topk_ids) >= kept and len(part.topk_logprobs) >= kept, (
                f"trajectory {traj_index} turn {part.turn_index} of group "
                f"{group_id} has top-K length "
                f"{len(part.topk_ids)}/{len(part.topk_logprobs)} < kept {kept}"
            )
            if seq_topk_ids is None:
                assert turn_pos == 0, (
                    f"trajectory {traj_index} of group {group_id} has "
                    "inconsistent topk_ids presence across turns"
                )
                seq_topk_ids = []
                seq_topk_logprobs = []
            assert seq_topk_logprobs is not None
            seq_topk_ids.extend(part.topk_ids[:added_resp])
            seq_topk_logprobs.extend(part.topk_logprobs[:added_resp])
        elif seq_topk_ids is not None:
            raise AssertionError(
                f"trajectory {traj_index} turn {part.turn_index} of group "
                f"{group_id} is missing topk_ids / topk_logprobs"
            )
        v_starts.append(part.version_start)
        v_ends.append(part.weight_version)
        turn_is_end = bool(ended.get(part.turn_index, False))

    seq_ids = list(episode.input_ids)
    prompt_len = episode.initial_prompt_length
    resp_len = len(seq_ids) - prompt_len
    resp_mask = [False] * prompt_len + [bool(m) for m in episode.response_mask]

    seq_logprobs: Optional[list[float]] = None
    if return_logprobs:
        seq_logprobs = [0.0] * resp_len
        for pos, lp in zip(episode.response_positions, episode.response_logprobs):
            offset = pos - prompt_len
            if 0 <= offset < resp_len:
                seq_logprobs[offset] = float(lp)

    mm_inputs = episode.build_multi_modal_inputs(pixel_dtype=pixel_dtype)

    return {
        "input_ids": seq_ids,
        "prompt_length": prompt_len,
        "response_length": resp_len,
        "response_mask": resp_mask,
        "rollout_logprobs": seq_logprobs,
        "rollout_topk_ids": seq_topk_ids,
        "rollout_topk_logprobs": seq_topk_logprobs,
        "multi_modal_inputs": mm_inputs,
        "is_end": turn_is_end,
        "reward": reward,
        "version_start": min(v_starts),
        "version_end": max(v_ends),
    }


def get_multimodal_assembly_context(
    cfg: Any,
    processor_cache: Optional[dict[str, Any]] = None,
) -> tuple[Any, Any, OrderedDict]:
    """Lazily load and cache ``(processor, pixel_dtype, image_cache)`` for assembly.

    Args:
        cfg: Run configuration providing ``rollout.model.model_path`` and precision.
        processor_cache: Worker-owned dict used to cache the loaded processor
            and image LRU across groups.

    Returns:
        Tuple of ``(processor, pixel_dtype, image_cache)``.
    """
    from omegaconf import OmegaConf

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


def _resolve_processor_image_token_id(processor: Any) -> int:
    """Resolve the single image placeholder token ID from a HF processor."""
    for obj in (processor, getattr(processor, "tokenizer", None)):
        token_id = getattr(obj, "image_token_id", None)
        if isinstance(token_id, int) and not isinstance(token_id, bool):
            return token_id
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None and hasattr(tokenizer, "convert_tokens_to_ids"):
        unk_id = getattr(tokenizer, "unk_token_id", None)
        candidates: list[str] = []
        image_token = getattr(processor, "image_token", None)
        if isinstance(image_token, str) and image_token:
            candidates.append(image_token)
        candidates.append("<|image_pad|>")
        for token_str in candidates:
            token_id = tokenizer.convert_tokens_to_ids(token_str)
            if (
                isinstance(token_id, int)
                and not isinstance(token_id, bool)
                and token_id >= 0
                and (unk_id is None or token_id != unk_id)
            ):
                return token_id
    raise ValueError(
        "Unable to resolve image_token_id from multimodal processor for "
        "read-side placeholder expansion."
    )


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
    image_cache: Optional[MutableMapping] = None,
    cache_max_items: int = 64,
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
            the active ``image_hashes`` for that segment.
        image_blobs: Group-level deduplicated mapping from SHA-256 hex digest
            to raw image bytes.
        processor: HuggingFace multimodal processor.
        pixel_dtype: Optional target dtype (or precision string) for ``pixel_values``.
        image_cache: Optional LRU cache passed to :func:`process_single_image`.
        cache_max_items: Maximum entries retained in ``image_cache``.

    Returns:
        Tuple ``(expanded_ids, expanded_prompt_len, expanded_mask,
        expanded_logprobs, multi_modal_inputs)``. When ``last_part`` carries
        no images, returns the inputs unchanged with ``multi_modal_inputs=None``.
    """
    if not last_part.image_hashes:
        return seq_ids, prompt_len, response_mask, rollout_logprobs, None
    if processor is None:
        raise ValueError(
            f"Group {last_part.group_id} carries multimodal payloads but no "
            "processor was supplied to assemble_group_payload."
        )

    import torch

    from rlinf.utils.multimodal import build_mm_token_type_ids, process_single_image

    image_token_id = _resolve_processor_image_token_id(processor)
    placeholder_positions = [
        idx for idx, tok in enumerate(seq_ids) if tok == image_token_id
    ]
    if len(placeholder_positions) != len(last_part.image_hashes):
        raise ValueError(
            f"Group {last_part.group_id} traj {last_part.traj_index} turn "
            f"{last_part.turn_index}: expected {len(last_part.image_hashes)} "
            f"image placeholder tokens (id={image_token_id}), found "
            f"{len(placeholder_positions)}."
        )
    prompt_scope = len(last_part.input_ids)
    for idx, pos in enumerate(placeholder_positions):
        if pos >= prompt_scope or (response_mask is not None and response_mask[pos]):
            raise ValueError(
                f"Group {last_part.group_id} traj {last_part.traj_index} turn "
                f"{last_part.turn_index}: image placeholder {idx} at token "
                f"index {pos} falls inside a model response span."
            )

    resolved_dtype = pixel_dtype
    if isinstance(resolved_dtype, str):
        from rlinf.utils.precision import torch_dtype_from_precision

        resolved_dtype = torch_dtype_from_precision(resolved_dtype)

    pixel_list: list[torch.Tensor] = []
    grid_list: list[torch.Tensor] = []
    token_counts: list[int] = []
    for index, img_hash in enumerate(last_part.image_hashes):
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
            dtype=resolved_dtype,
            cache=image_cache,
            cache_max_items=cache_max_items,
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

    mm_inputs = {
        "pixel_values": pixel_list,
        "image_grid_thw": torch.cat(grid_list, dim=0),
        "mm_token_type_ids": build_mm_token_type_ids(len(expanded_ids), spans),
    }
    return (
        expanded_ids,
        expanded_prompt_len,
        expanded_mask,
        expanded_logprobs,
        mm_inputs,
    )
