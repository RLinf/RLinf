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

import base64
import io
from typing import Any, Optional

from rlinf.workers.rollout.session_server.payload import PayloadPart

__all__ = ["assemble_multimodal_trajectory"]


def _decode_png_b64(encoded: str) -> Any:
    """Decode one base64-encoded image string into an RGB PIL image."""
    from PIL import Image

    raw = base64.b64decode(encoded)
    with Image.open(io.BytesIO(raw)) as img:
        return img.convert("RGB")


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
) -> dict[str, Any]:
    """Fold one multimodal/text-mode trajectory into a single episode sequence.

    Replay assembly runs with an unbounded token budget by default
    (``response_budget=None``) so turns already generated and kept are never
    dropped on the read side. Text-only turns (``image_data=None``) are
    supported and omit ``pixel_values`` / ``image_grid_thw`` when no images
    appear in the trajectory.
    """
    assert processor is not None, (
        f"group {group_id} trajectory {traj_index} carries multimodal delta_text "
        "parts, which require a HuggingFace processor for read-side assembly"
    )
    import torch

    from rlinf.data.multimodal_episode import IncrementalEpisodeTokens

    # Replay assembly defaults to an unbounded budget so turns that were
    # already generated and kept are never silently dropped on the read side.
    budget = int(response_budget) if response_budget is not None else 10**9
    episode = IncrementalEpisodeTokens(response_budget=budget)
    topk_flags = [
        part.topk_ids is not None and part.topk_logprobs is not None
        for part in trained_turns
    ]
    if any(topk_flags) and not all(topk_flags):
        raise ValueError(
            f"group {group_id} trajectory {traj_index} has inconsistent "
            "top-K logprobs across turns"
        )
    has_topk = bool(trained_turns) and all(topk_flags)
    v_starts: list[int] = []
    v_ends: list[int] = []
    turn_is_end = False
    had_truncation = False

    for turn_pos, part in enumerate(trained_turns):
        kept = kept_lens.get(part.turn_index)
        assert kept is not None, (
            f"trajectory {traj_index} turn {part.turn_index} of group "
            f"{group_id} has no declared kept length"
        )
        assert part.delta_text is not None, (
            f"trajectory {traj_index} turn {part.turn_index} of group "
            f"{group_id} is missing delta_text in multimodal trajectory"
        )
        turn_images = (
            [_decode_png_b64(encoded) for encoded in part.image_data]
            if part.image_data
            else None
        )
        if turn_pos == 0:
            inputs = processor(
                text=[part.delta_text],
                images=turn_images,
                return_tensors="pt",
                padding=True,
            )
            episode.start_episode(prompt_text=part.delta_text, inputs=inputs)
        else:
            delta_inputs = processor(
                text=[part.delta_text],
                images=turn_images,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            committed = episode.append_user_observation(
                delta_text=part.delta_text,
                delta_inputs=delta_inputs,
            )
            if not committed:
                raise ValueError(
                    f"Replay assembly dropped observation on group {group_id} "
                    f"trajectory {traj_index} turn {part.turn_index}: "
                    f"response_budget={budget} exceeded at "
                    f"response_length={episode.response_length}."
                )

        if (
            not had_truncation
            and part.prompt_tokens is not None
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

        episode.append_assistant_response(
            response_ids=part.output_ids[:kept],
            response_text=part.output_text or "",
            token_logprobs=turn_lps,
            topk_ids=part.topk_ids[:kept] if has_topk else None,
            topk_logprobs=part.topk_logprobs[:kept] if has_topk else None,
        )
        if kept < len(part.output_ids):
            had_truncation = True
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

    mm_inputs: dict[str, Any] = {}
    if episode.pixel_chunks:
        pixels = (
            torch.cat(episode.pixel_chunks, dim=0)
            if len(episode.pixel_chunks) > 1
            else episode.pixel_chunks[0].clone()
        )
        if pixel_dtype is not None:
            from rlinf.config import torch_dtype_from_precision

            target_dtype = torch_dtype_from_precision(pixel_dtype)
            if target_dtype is not None:
                pixels = pixels.to(dtype=target_dtype)
        mm_inputs["pixel_values"] = pixels
    if episode.grid_chunks:
        mm_inputs["image_grid_thw"] = (
            torch.cat(episode.grid_chunks, dim=0)
            if len(episode.grid_chunks) > 1
            else episode.grid_chunks[0].clone()
        )
    if episode.has_mm_token_types:
        types = list(episode.mm_token_type_ids)
        if len(types) < len(seq_ids):
            types.extend([0] * (len(seq_ids) - len(types)))
        mm_inputs["mm_token_type_ids"] = torch.tensor(
            types[: len(seq_ids)], dtype=torch.long
        )

    return {
        "input_ids": seq_ids,
        "prompt_length": prompt_len,
        "response_length": resp_len,
        "response_mask": resp_mask,
        "rollout_logprobs": seq_logprobs,
        "multi_modal_inputs": mm_inputs or None,
        "topk_ids": list(episode.response_topk_ids) if has_topk else None,
        "topk_logprobs": list(episode.response_topk_logprobs) if has_topk else None,
        "is_end": turn_is_end,
        "reward": reward,
        "version_start": min(v_starts),
        "version_end": max(v_ends),
    }
