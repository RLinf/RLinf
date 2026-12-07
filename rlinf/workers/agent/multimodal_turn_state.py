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

"""Multi-turn prompt and image span state tracker for visual agent loops."""

import asyncio
from collections.abc import MutableMapping, Sequence
from typing import TYPE_CHECKING, Any, Optional

from rlinf.utils.multimodal import build_mm_token_type_ids, process_single_image

if TYPE_CHECKING:
    import torch

    from rlinf.workers.agent.agent_loop import AgentLoopOutput


class MultiModalTurnState:
    """Track multi-turn prompt tokens, explicit image spans, and aligned tensors.

    Pre-expands Qwen-VL image placeholders using the local HuggingFace processor
    and caches per-image ``pixel_values`` so ``len(state.prompt_ids)`` reflects
    the true token budget before calling ``generate()``, while rollout and
    Megatron training share identical aligned image metadata.
    """

    def __init__(
        self,
        processor: Any,
        prompt_ids: Sequence[int],
        *,
        pixel_dtype: Optional["torch.dtype"] = None,
        image_cache: Optional[MutableMapping] = None,
        vision_markers: tuple[str, str, str] = (
            "<|vision_start|>",
            "<|image_pad|>",
            "<|vision_end|>",
        ),
    ):
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.pixel_dtype = pixel_dtype
        self.image_cache = image_cache
        self.prompt_ids: list[int] = list(prompt_ids)
        self.image_data: list[bytes] = []
        self.image_spans: list[list[int]] = []
        self._image_pixels: list["torch.Tensor"] = []
        self._image_grids: list["torch.Tensor"] = []
        marker_ids = self.tokenizer.convert_tokens_to_ids(list(vision_markers))
        unk_id = self.tokenizer.unk_token_id
        if (
            not isinstance(marker_ids, (list, tuple))
            or len(marker_ids) != 3
            or any(
                not isinstance(token_id, int)
                or isinstance(token_id, bool)
                or (unk_id is not None and token_id == unk_id)
                for token_id in marker_ids
            )
            or len(set(marker_ids)) != 3
        ):
            raise ValueError(
                f"Tokenizer is missing distinct vision markers {vision_markers}: "
                f"got {marker_ids!r}."
            )
        self._vision_start, self._image_pad, self._vision_end = marker_ids
        forbidden_tokens = {self._vision_start, self._image_pad}
        video_pad_id = getattr(self.processor, "video_token_id", None)
        if video_pad_id is None and vision_markers == (
            "<|vision_start|>",
            "<|image_pad|>",
            "<|vision_end|>",
        ):
            get_vocab = getattr(self.tokenizer, "get_vocab", None)
            if callable(get_vocab):
                vocab = get_vocab()
                if isinstance(vocab, dict):
                    video_pad_id = vocab.get("<|video_pad|>")
        if (
            isinstance(video_pad_id, int)
            and not isinstance(video_pad_id, bool)
            and (unk_id is None or video_pad_id != unk_id)
        ):
            forbidden_tokens.add(video_pad_id)
        self._forbidden_literal_tokens: frozenset[int] = frozenset(forbidden_tokens)
        self._reject_literal_visual_tokens(self.prompt_ids, source="prompt_ids")

    def _reject_literal_visual_tokens(
        self, token_ids: Sequence[int], *, source: str
    ) -> None:
        """Fail fast on literal visual special tokens outside real image spans."""
        for token_id in token_ids:
            if token_id in self._forbidden_literal_tokens:
                raise ValueError(
                    f"Literal visual special token {token_id} in {source} is not "
                    "allowed outside real image spans; strip visual special tokens "
                    "from text and suppress them during sampling."
                )

    def append_text(self, text: str) -> None:
        """Tokenize and append text without adding special tokens."""
        if text:
            token_ids = self.tokenizer.encode(text, add_special_tokens=False)
            self._reject_literal_visual_tokens(token_ids, source="append_text")
            self.prompt_ids.extend(token_ids)

    def append_tokens(self, token_ids: Sequence[int]) -> None:
        """Append pre-tokenized token IDs directly to the prompt."""
        tokens = list(token_ids)
        self._reject_literal_visual_tokens(tokens, source="append_tokens")
        self.prompt_ids.extend(tokens)

    def _append_processed_image(
        self,
        image_bytes: bytes,
        pixels: "torch.Tensor",
        grid_thw: "torch.Tensor",
        num_tokens: int,
    ) -> int:
        self.image_data.append(image_bytes)
        self._image_pixels.append(pixels)
        self._image_grids.append(grid_thw)
        self.prompt_ids.append(self._vision_start)
        start = len(self.prompt_ids)
        self.prompt_ids.extend([self._image_pad] * num_tokens)
        end = len(self.prompt_ids)
        self.prompt_ids.append(self._vision_end)
        self.image_spans.append([start, end])
        return num_tokens

    def append_image(self, image_bytes: bytes) -> int:
        """Preprocess an image synchronously, expand placeholders, and return count."""
        pixels, grid_thw, num_tokens = process_single_image(
            image_bytes,
            self.processor,
            dtype=self.pixel_dtype,
            cache=self.image_cache,
        )
        return self._append_processed_image(image_bytes, pixels, grid_thw, num_tokens)

    async def append_image_async(self, image_bytes: bytes) -> int:
        """Offload CPU image preprocessing to a worker thread and expand placeholders."""
        pixels, grid_thw, num_tokens = await asyncio.to_thread(
            process_single_image,
            image_bytes,
            self.processor,
            dtype=self.pixel_dtype,
            cache=self.image_cache,
        )
        return self._append_processed_image(image_bytes, pixels, grid_thw, num_tokens)

    def generate_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments for ``AgentLoopWorker.generate``."""
        if not self.image_data:
            return {}
        return {
            "image_data": list(self.image_data),
            "image_spans": [list(span) for span in self.image_spans],
        }

    def record_turn(
        self,
        result: dict[str, Any],
        *,
        reward_score: Optional[float] = 0.0,
        is_end: bool = False,
    ) -> "AgentLoopOutput":
        """Update multi-turn state from a generate() result and build the turn row."""
        import torch

        from rlinf.workers.agent.agent_loop import AgentLoopOutput

        turn_prompt_ids = list(self.prompt_ids)
        response_ids = list(result["output_ids"])
        self._reject_literal_visual_tokens(response_ids, source="record_turn")
        full_len = len(turn_prompt_ids) + len(response_ids)
        mm_inputs = None
        if self.image_data:
            mm_inputs = {
                "pixel_values": list(self._image_pixels),
                "image_grid_thw": torch.cat(self._image_grids, dim=0),
                "mm_token_type_ids": build_mm_token_type_ids(
                    full_len, self.image_spans
                ),
            }
        self.prompt_ids = turn_prompt_ids + response_ids
        return AgentLoopOutput(
            prompt_ids=turn_prompt_ids,
            response_ids=response_ids,
            response_logprobs=result.get("logprobs"),
            version_start=result.get("version_start"),
            version_end=result.get("version_end"),
            multi_modal_inputs=mm_inputs,
            reward_score=reward_score,
            is_end=is_end,
        )
