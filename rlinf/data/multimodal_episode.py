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

"""Incremental multimodal episode token, mask, and vision-input assembly.

Tracks multi-turn episodes incrementally so earlier assistant spans are never
rewritten by a chat template and never lost to subsequence re-matching, and so
the episode response budget counts every token after the initial prompt
(generated assistant tokens plus injected observations).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch


def image_token_ranges(
    input_ids: list[int], image_token_id: int, image_count: int
) -> list[tuple[int, int]]:
    """Return half-open ranges of compact or pre-expanded image tokens."""
    remaining = input_ids.count(image_token_id)
    # Adjacent single-token placeholders can represent distinct images.
    compact = remaining == image_count
    ranges = []
    cursor = 0
    while remaining:
        start = input_ids.index(image_token_id, cursor)
        cursor = start + 1
        if not compact:
            while cursor < len(input_ids) and input_ids[cursor] == image_token_id:
                cursor += 1
        ranges.append((start, cursor))
        remaining -= cursor - start
    return ranges


def matches_image_token_expansion(
    recorded: list[int], proc_ids: list[int], image_token_id: int
) -> bool:
    """Check that image expansion preserved all text tokens in order."""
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


def render_incremental_user_delta(
    processor: Any,
    user_message: dict[str, Any],
    template_kwargs: dict[str, Any],
) -> tuple[str, str]:
    """Render the exact chat-template suffix for appending one user turn.

    Returns ``(full_delta, without_leading_eos)`` so callers append the exact
    inter-turn delimiter (including any newline after the assistant stop token)
    without duplicating the stop token when the sampler already emitted it.
    """
    marker = "__RLINF_A0__"
    dummy_prefix = [
        {"role": "system", "content": "__RLINF_SYS__"},
        {"role": "user", "content": "__RLINF_U0__"},
        {"role": "assistant", "content": marker},
    ]
    extended_text = processor.apply_chat_template(
        [*dummy_prefix, user_message],
        tokenize=False,
        add_generation_prompt=True,
        **template_kwargs,
    )
    tokenizer = getattr(processor, "tokenizer", processor)
    eos_token = getattr(tokenizer, "eos_token", None) or ""

    pos = extended_text.find(marker)
    if pos >= 0:
        full_delta = extended_text[pos + len(marker) :]
    else:
        prefix_text = processor.apply_chat_template(
            dummy_prefix,
            tokenize=False,
            add_generation_prompt=False,
            **template_kwargs,
        )
        full_delta = (
            extended_text[len(prefix_text) :]
            if extended_text.startswith(prefix_text)
            else extended_text
        )
    no_eos_delta = (
        full_delta[len(eos_token) :]
        if eos_token and full_delta.startswith(eos_token)
        else full_delta
    )
    return full_delta, no_eos_delta


def _extract_1d_tokens(tensor: Any) -> list[int]:
    if torch.is_tensor(tensor):
        return tensor.detach().cpu().reshape(-1).to(dtype=torch.long).tolist()
    return [int(x) for x in tensor]


def _squeeze_leading_batch(
    tensor: torch.Tensor, *, expected_batched_ndim: Optional[int] = None
) -> torch.Tensor:
    """Detach to CPU and drop a leading size-1 batch dim only when expected.

    Only tensors whose canonical unbatched rank is known (such as 2D
    ``image_grid_thw`` wrapped as ``(1, N, 3)``) pass ``expected_batched_ndim``
    so genuine single-tile 3D vision tensors ``(1, D1, D2)`` are preserved.
    """
    tensor = tensor.detach().cpu()
    if (
        expected_batched_ndim is not None
        and tensor.ndim == expected_batched_ndim
        and tensor.shape[0] == 1
    ):
        return tensor[0]
    return tensor


def _concat_chunks(chunks: list[torch.Tensor]) -> torch.Tensor:
    """Concatenate per-turn vision chunks along dim 0 without aliasing a sole chunk."""
    if len(chunks) > 1:
        return torch.cat(chunks, dim=0)
    return chunks[0].clone()


@dataclass
class IncrementalEpisodeTokens:
    """Exact incremental token, mask, and multimodal state for one episode.

    - ``response_length`` counts every token after the initial prompt
      (generated assistant tokens with mask 1 + injected user/image tokens with
      mask 0).
    - ``response_positions`` records the exact global indices of generated
      assistant tokens without re-tokenizing or stripping earlier reasoning
      blocks.
    - When a new observation or generation reaches ``response_budget``, the
      episode marks ``budget_exhausted = True``.
    """

    response_budget: int
    input_ids: list[int] = field(default_factory=list)
    initial_prompt_length: int = 0
    response_mask: list[int] = field(default_factory=list)
    response_positions: list[int] = field(default_factory=list)
    response_logprobs: list[float] = field(default_factory=list)
    pixel_chunks: list[torch.Tensor] = field(default_factory=list)
    grid_chunks: list[torch.Tensor] = field(default_factory=list)
    mm_token_type_ids: list[int] = field(default_factory=list)
    has_mm_token_types: bool = False
    rendered_text: str = ""
    turn_count: int = 0
    budget_exhausted: bool = False

    @property
    def initialized(self) -> bool:
        return self.initial_prompt_length > 0

    @property
    def response_length(self) -> int:
        """Total tokens after the initial prompt (generated + injected obs)."""
        return len(self.response_mask)

    def remaining_budget(self) -> int:
        """Remaining tokens in the episode budget."""
        return max(int(self.response_budget) - self.response_length, 0)

    def start_episode(
        self,
        *,
        prompt_text: str,
        inputs: dict[str, Any],
    ) -> None:
        """Initialize the episode with the tokenized system + first user prompt."""
        ids = _extract_1d_tokens(inputs["input_ids"])
        self.input_ids = list(ids)
        self.initial_prompt_length = len(ids)
        self.response_mask = []
        self.response_positions = []
        self.response_logprobs = []
        self.pixel_chunks = []
        pixel_values = inputs.get("pixel_values")
        if pixel_values is not None:
            self.pixel_chunks.append(_squeeze_leading_batch(pixel_values))
        self.grid_chunks = []
        image_grid_thw = inputs.get("image_grid_thw")
        if image_grid_thw is not None:
            self.grid_chunks.append(
                _squeeze_leading_batch(image_grid_thw, expected_batched_ndim=3)
            )
        token_types = inputs.get("mm_token_type_ids")
        if torch.is_tensor(token_types):
            self.has_mm_token_types = True
            self.mm_token_type_ids = _extract_1d_tokens(token_types)
        else:
            self.has_mm_token_types = False
            self.mm_token_type_ids = []
        self.rendered_text = prompt_text
        self.turn_count = 0
        self.budget_exhausted = self.remaining_budget() <= 0

    def append_user_observation(
        self,
        *,
        delta_text: str,
        delta_inputs: dict[str, Any],
    ) -> bool:
        """Append one tokenized user observation turn (mask=0).

        Returns ``True`` if the observation fits within ``response_budget`` and
        was committed, or ``False`` if adding it would exhaust the budget (in
        which case nothing is committed and ``budget_exhausted`` is set).
        """
        delta_ids = _extract_1d_tokens(delta_inputs["input_ids"])
        if self.response_length + len(delta_ids) >= self.response_budget:
            self.budget_exhausted = True
            return False
        image_grid_thw = delta_inputs.get("image_grid_thw")
        delta_types = delta_inputs.get("mm_token_type_ids")
        has_delta_types = torch.is_tensor(delta_types)
        # Zero filling is valid only for text, including a text-only prefix.
        if (
            self.has_mm_token_types
            and image_grid_thw is not None
            and not has_delta_types
        ) or (has_delta_types and self.grid_chunks and not self.has_mm_token_types):
            raise ValueError(
                "Inconsistent mm_token_type_ids: an image turn is missing token "
                "types supplied for other turns in this episode."
            )

        prior_len = len(self.input_ids)
        self.input_ids.extend(delta_ids)
        self.response_mask.extend([0] * len(delta_ids))
        pixel_values = delta_inputs.get("pixel_values")
        if pixel_values is not None:
            self.pixel_chunks.append(_squeeze_leading_batch(pixel_values))
        if image_grid_thw is not None:
            self.grid_chunks.append(
                _squeeze_leading_batch(image_grid_thw, expected_batched_ndim=3)
            )
        if not self.has_mm_token_types and has_delta_types:
            self.has_mm_token_types = True
            self.mm_token_type_ids = [0] * prior_len
        if self.has_mm_token_types:
            if has_delta_types:
                types_list = _extract_1d_tokens(delta_types)
                if len(types_list) < len(delta_ids):
                    types_list.extend([0] * (len(delta_ids) - len(types_list)))
                self.mm_token_type_ids.extend(types_list[: len(delta_ids)])
            else:
                self.mm_token_type_ids.extend([0] * len(delta_ids))
        self.rendered_text += delta_text
        return True

    def append_assistant_response(
        self,
        *,
        response_ids: list[int],
        response_text: str,
        token_logprobs: list[float] | None = None,
    ) -> None:
        """Append one generated assistant turn (mask=1) with exact positions."""
        count = len(response_ids)
        if token_logprobs is not None and len(token_logprobs) != count:
            raise ValueError(
                "token_logprobs length must match response_ids length, got "
                f"{len(token_logprobs)} vs {count}."
            )
        start = len(self.input_ids)
        self.input_ids.extend(int(t) for t in response_ids)
        self.response_mask.extend([1] * count)
        self.response_positions.extend(range(start, start + count))
        if token_logprobs is not None:
            self.response_logprobs.extend(float(lp) for lp in token_logprobs)
        else:
            self.response_logprobs.extend([0.0] * count)
        if self.has_mm_token_types:
            self.mm_token_type_ids.extend([0] * count)
        self.rendered_text += response_text
        self.turn_count += 1
        if self.response_length >= self.response_budget:
            self.budget_exhausted = True

    def build_multi_modal_inputs(
        self, *, pixel_dtype: Optional[str] = None
    ) -> Optional[dict[str, torch.Tensor]]:
        """Concatenate accumulated vision tensors into one actor multimodal dict.

        Returns ``None`` when the episode has no vision tensors or token types.
        """
        mm_inputs: dict[str, torch.Tensor] = {}
        if self.pixel_chunks:
            pixels = _concat_chunks(self.pixel_chunks)
            if pixel_dtype is not None:
                from rlinf.config import torch_dtype_from_precision

                target_dtype = torch_dtype_from_precision(pixel_dtype)
                if target_dtype is not None:
                    pixels = pixels.to(dtype=target_dtype)
            mm_inputs["pixel_values"] = pixels
        if self.grid_chunks:
            mm_inputs["image_grid_thw"] = _concat_chunks(self.grid_chunks)
        if self.has_mm_token_types:
            types = list(self.mm_token_type_ids)
            if len(types) < len(self.input_ids):
                types.extend([0] * (len(self.input_ids) - len(types)))
            mm_inputs["mm_token_type_ids"] = torch.tensor(
                types[: len(self.input_ids)], dtype=torch.long
            )
        return mm_inputs or None
