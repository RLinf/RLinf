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

"""Pydantic-AI-faithful Qwen conversation (shared via RPent) and token-prefix history."""

from __future__ import annotations

import base64
import json
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any

from robots.rl.protocol.conversation import (
    DEFAULT_IMAGE_TOKENS as _DEFAULT_IMAGE_TOKENS,
)
from robots.rl.protocol.conversation import (
    IMAGE_PLACEHOLDER_PREFIX,
    MERGE_SIZE,
    PATCH_SIZE,
    TOOL_RESPONSE_CLOSE,
    TOOL_RESPONSE_OPEN,
    CompactionConfig,
    EpisodeConversation,
    LogicalMessage,
    _parse_opening_cameras,
    _strip_message_images,
    _strip_message_thinking,
    find_safe_cutoff,
)
from robots.rl.protocol.conversation import (
    MAX_IMAGE_PIXELS as _SMART_RESIZE_MAX_PIXELS,
)
from robots.rl.protocol.conversation import (
    MIN_IMAGE_PIXELS as _SMART_RESIZE_MIN_PIXELS,
)
from robots.rl.protocol.conversation import (
    count_image_tokens as _image_tokens,
)
from robots.rl.protocol.conversation import (
    smart_resize_dimensions as _smart_resize_dimensions,
)
from robots.rl.protocol.validation import argument_hint as _argument_hint

from rlinf.agents.tokenization import AgenticTokenizer
from rlinf.workers.agent.agent_loop import AgentLoopOutput

IMAGE_DATA_PREFIX = "data:"
_PATCH_BLOCK = PATCH_SIZE * MERGE_SIZE

__all__ = [
    "AppendOnlyHistory",
    "CompactionConfig",
    "EpisodeConversation",
    "IMAGE_DATA_PREFIX",
    "IMAGE_PLACEHOLDER_PREFIX",
    "LogicalMessage",
    "RenderedTurn",
    "TOOL_RESPONSE_CLOSE",
    "TOOL_RESPONSE_OPEN",
    "_DEFAULT_IMAGE_TOKENS",
    "_PATCH_BLOCK",
    "_SMART_RESIZE_MAX_PIXELS",
    "_SMART_RESIZE_MIN_PIXELS",
    "_argument_hint",
    "_image_tokens",
    "_normalize_message",
    "_parse_opening_cameras",
    "_smart_resize_dimensions",
    "_strip_message_images",
    "_strip_message_thinking",
    "find_safe_cutoff",
    "fold_prefix_turn",
    "merge_prefix_turns",
    "message_images",
    "template_messages",
]


# ---------------------------------------------------------------------------
# Token-preserving append-only history & turn merging
# ---------------------------------------------------------------------------


def _image_bytes(part: dict[str, Any]) -> bytes | None:
    if part.get("type") != "image_url":
        return None
    url = (part.get("image_url") or {}).get("url")
    if not isinstance(url, str) or not url.startswith(IMAGE_DATA_PREFIX):
        raise ValueError(f"image parts must carry a base64 data URI, got {url!r}")
    _, _, payload = url.partition(",")
    return base64.b64decode(payload, validate=True)


def message_images(messages: Sequence[dict[str, Any]]) -> list[bytes]:
    images: list[bytes] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            images.extend(
                img for part in content if (img := _image_bytes(part)) is not None
            )
    return images


def _normalize_message(raw: dict[str, Any]) -> dict[str, Any]:
    """Shallow-normalize one message dict for chat templating without deep-copying blobs."""
    msg = dict(raw)
    if msg.get("role") == "assistant" and msg.get("reasoning_content") == "":
        msg.pop("reasoning_content", None)
    if msg.get("content") is None:
        msg["content"] = ""
    if isinstance(msg["content"], list) or not msg.get("tool_calls"):
        return msg
    calls, malformed = [], []
    for call in msg["tool_calls"]:
        fn = call["function"]
        args = fn["arguments"]
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                pass
        if isinstance(args, dict):
            calls.append({**call, "function": {**fn, "arguments": args}})
        else:
            malformed.append(json.dumps(call, ensure_ascii=False))
    if malformed:
        msg["content"] = msg["content"] + "\n" + "\n".join(malformed)
    msg["tool_calls"] = calls
    return msg


def template_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_normalize_message(msg) for msg in messages]


@dataclass
class RenderedTurn:
    """Compact-marker prompt tokens and ordered image bytes for one turn."""

    input_ids: list[int]
    images: list[bytes] = field(default_factory=list)
    image_spans: list[tuple[int, int]] = field(default_factory=list)
    prefix_length: int = 0


class AppendOnlyHistory:
    """Append newly added messages to previous sampled token IDs to preserve prefixes."""

    def __init__(self, tokenizer: AgenticTokenizer) -> None:
        self.tokenizer = tokenizer
        self._image_pad_id = tokenizer.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self._messages: list[dict[str, Any]] | None = None
        self._tools: list[dict[str, Any]] | None = None
        self._assistant_message: dict[str, Any] | None = None
        self._ids: list[int] | None = None
        self._rendered: RenderedTurn | None = None
        self.image_history: dict[str, Any] | None = None
        self._chain_id = 0

    @property
    def chain_id(self) -> int:
        return self._chain_id

    @property
    def token_length(self) -> int:
        return len(self._ids) if self._ids is not None else 0

    @contextmanager
    def request(self):
        prev = (self._rendered, self.image_history, self._chain_id)
        committed = False

        def _commit() -> None:
            nonlocal committed
            committed = True

        try:
            yield _commit
        finally:
            if not committed:
                self._rendered, self.image_history, self._chain_id = prev

    def _begin_chain(self) -> None:
        self._chain_id += 1
        self._rendered = None
        self.image_history = None

    def _continues(
        self, messages: Sequence[dict[str, Any]], tools: list[dict[str, Any]] | None
    ) -> bool:
        count = 0 if self._messages is None else len(self._messages)
        return (
            self._messages is not None
            and tools == self._tools
            and len(messages) > count + 1
            and list(messages[:count]) == self._messages
            and _normalize_message(messages[count]) == self._assistant_message
            and all(m.get("role") in {"user", "tool"} for m in messages[count + 1 :])
        )

    def render_turn(
        self,
        messages: Sequence[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        images: Sequence[bytes] | None = None,
        *,
        processor: Any | None = None,
        pixel_dtype: Any | None = None,
        image_cache: dict | None = None,
    ) -> RenderedTurn:
        """Render prompt IDs with compact or processor-expanded <|image_pad|> spans.

        When ``images`` is provided, raw PNG bytes are reused directly by reference
        without Base64 encoding/decoding or deep copying. When ``processor`` is
        supplied (used by aligned SessionServer rollouts), each
        ``<|vision_start|><|image_pad|><|vision_end|>`` marker is expanded into
        exact processor token spans so SGLang and Megatron share identical IDs.
        """
        continues = self._continues(messages, tools)
        delta_msgs = template_messages(
            messages[len(self._messages) + 1 :] if continues else messages
        )
        if continues:
            raw_increment = self.tokenizer.render_incremental(delta_msgs)
            old_images = self._rendered.images if self._rendered is not None else []
            old_spans = self._rendered.image_spans if self._rendered is not None else []
            prefix_length = len(self._ids)
            delta_images = (
                list(images[len(old_images) :])
                if images is not None
                else message_images(delta_msgs)
            )
        else:
            self._begin_chain()
            text = self.tokenizer.apply_chat_template(
                delta_msgs, tools=tools, tokenize=False, add_generation_prompt=True
            )
            raw_increment = self.tokenizer.tokenizer(text, add_special_tokens=False)[
                "input_ids"
            ]
            old_images, old_spans, prefix_length = [], [], 0
            delta_images = (
                list(images) if images is not None else message_images(delta_msgs)
            )

        marker_positions = [
            i for i, tok in enumerate(raw_increment) if tok == self._image_pad_id
        ]
        if len(marker_positions) != len(delta_images):
            raise ValueError(
                f"Structured images ({len(delta_images)}) and <|image_pad|> markers ({len(marker_positions)}) disagree"
            )

        if processor is not None and delta_images:
            from rlinf.hybrid_engines.sglang.multimodal.aligned import (
                process_single_image,
            )

            vision_start_id = self.tokenizer.tokenizer.convert_tokens_to_ids(
                "<|vision_start|>"
            )
            vision_end_id = self.tokenizer.tokenizer.convert_tokens_to_ids(
                "<|vision_end|>"
            )
            expanded_inc: list[int] = []
            rel_spans: list[tuple[int, int]] = []
            img_iter = iter(delta_images)
            for pos, tok in enumerate(raw_increment):
                if tok != self._image_pad_id:
                    expanded_inc.append(tok)
                    continue
                if (
                    pos == 0
                    or pos + 1 >= len(raw_increment)
                    or raw_increment[pos - 1] != vision_start_id
                    or raw_increment[pos + 1] != vision_end_id
                ):
                    raise ValueError(
                        "Each <|image_pad|> marker must be wrapped by <|vision_start|> and <|vision_end|>"
                    )
                _, _, num_tokens = process_single_image(
                    next(img_iter),
                    processor,
                    dtype=pixel_dtype,
                    cache=image_cache,
                )
                start = len(expanded_inc)
                expanded_inc.extend([self._image_pad_id] * num_tokens)
                end = len(expanded_inc)
                rel_spans.append((start, end))
            ids = (
                self.tokenizer.join_increment(self._ids, expanded_inc)
                if continues
                else expanded_inc
            )
            offset = len(ids) - len(expanded_inc)
            spans = [(offset + s, offset + e) for s, e in rel_spans]
        else:
            ids = (
                self.tokenizer.join_increment(self._ids, raw_increment)
                if continues
                else raw_increment
            )
            offset = len(ids) - len(raw_increment)
            spans = [(offset + i, offset + i + 1) for i in marker_positions]

        self._rendered = RenderedTurn(
            input_ids=ids,
            images=old_images + delta_images,
            image_spans=[*old_spans, *spans],
            prefix_length=prefix_length,
        )
        return self._rendered

    def accept_capture(self, captured: dict[str, Any]) -> list[int]:
        """Adopt SGLang's expanded image token IDs and spans while asserting prefix invariance."""
        assert self._rendered is not None
        ids = captured["prompt_token_ids"]
        if (
            ids[: self._rendered.prefix_length]
            != self._rendered.input_ids[: self._rendered.prefix_length]
        ):
            raise ValueError("SGLang image expansion altered the sampled token prefix")
        self._rendered = replace(
            self._rendered,
            input_ids=ids,
            image_spans=[tuple(s) for s in captured["image_spans"]],
        )
        return ids

    def record(
        self,
        messages: Sequence[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        prompt_ids: list[int],
        response_ids: list[int],
        assistant_message: dict[str, Any],
    ) -> None:
        # ``messages`` holds lightweight placeholder dicts (no Base64 blobs);
        # storing shallow list references avoids quadratic deepcopy overhead.
        self._messages = list(messages)
        self._tools = list(tools) if tools is not None else None
        self._assistant_message = _normalize_message(assistant_message)
        self._ids = [*prompt_ids, *response_ids]


def fold_prefix_turn(
    merged: list[AgentLoopOutput], turn: AgentLoopOutput, max_scored_tokens: int
) -> None:
    """Fold one turn into ``merged`` in-place if it extends the active token prefix.

    When ``turn`` continues the active prefix chain within ``max_scored_tokens``,
    ``merged[-1].response_images`` is immediately replaced by ``turn.response_images``
    (which contains the full prefix image sequence plus the new turn's images),
    allowing the previous turn's intermediate ``pixel_values`` tensor to be freed
    on the fly during multi-turn rollout rather than accumulating ``O(T)`` copies.
    """
    resp_len = len(turn.response_ids)
    mask = (
        list(turn.response_mask) if turn.response_mask is not None else [1] * resp_len
    )
    inv_flag = bool(turn.extra_fields.get("invalid_tool_call", False))
    raw_inv_mask = turn.extra_fields.get("invalid_response_mask")
    inv_mask = (
        [int(bool(x)) for x in raw_inv_mask]
        if raw_inv_mask is not None
        else [1 if inv_flag else 0] * resp_len
    )
    if len(inv_mask) != len(mask):
        raise ValueError(
            f"invalid_response_mask length {len(inv_mask)} != response_mask length {len(mask)}"
        )
    inv_turns = int(turn.extra_fields.get("invalid_tool_turns", 1 if inv_flag else 0))
    last = merged[-1] if merged else None
    history = last.prompt_ids + last.response_ids if last else None
    if (
        last is not None
        and turn.extra_fields.get("chain_id") == last.extra_fields.get("chain_id")
        and turn.prompt_ids[: len(history)] == history
        and sum(last.response_mask) + sum(mask) <= max_scored_tokens
    ):
        gap = len(turn.prompt_ids) - len(history)
        last.response_ids = (turn.prompt_ids + turn.response_ids)[
            len(last.prompt_ids) :
        ]
        last.response_mask += [0] * gap + mask
        merged_inv_mask = (
            list(last.extra_fields["invalid_response_mask"]) + [0] * gap + inv_mask
        )
        merged_inv_turns = (
            int(last.extra_fields.get("invalid_tool_turns", 0)) + inv_turns
        )
        merged_inv_flag = (
            bool(last.extra_fields.get("invalid_tool_call", False)) or inv_flag
        )
        if last.response_logprobs is not None and turn.response_logprobs is not None:
            last.response_logprobs += [0.0] * gap + list(turn.response_logprobs)
        else:
            last.response_logprobs = None

        if (
            last.response_weight_versions is not None
            and turn.response_weight_versions is not None
        ):
            if last.response_weight_versions:
                carried = last.response_weight_versions[-1]
            elif turn.response_weight_versions:
                carried = turn.response_weight_versions[0]
            else:
                carried = int(
                    turn.version_start if turn.version_start is not None else 0
                )
            last.response_weight_versions += [carried] * gap + list(
                turn.response_weight_versions
            )
        else:
            last.response_weight_versions = None
        last.response_images = turn.response_images
        if last.version_start is not None and turn.version_start is not None:
            last.version_start = min(last.version_start, turn.version_start)
        elif turn.version_start is not None:
            last.version_start = turn.version_start
        if last.version_end is not None and turn.version_end is not None:
            last.version_end = max(last.version_end, turn.version_end)
        elif turn.version_end is not None:
            last.version_end = turn.version_end
        last.response_text, last.is_end = turn.response_text, turn.is_end
        last.reward_score = turn.reward_score
        merged_calls = int(last.extra_fields.get("generate_calls", 1)) + int(
            turn.extra_fields.get("generate_calls", 1)
        )
        base_extra = {
            k: v for k, v in turn.extra_fields.items() if k != "rollout_weight_versions"
        }
        last.extra_fields = {
            **base_extra,
            "turn_ids": last.extra_fields["turn_ids"]
            + [turn.extra_fields.get("turn_id")],
            "generate_calls": merged_calls,
            "invalid_tool_call": merged_inv_flag,
            "invalid_response_mask": merged_inv_mask,
            "invalid_tool_turns": merged_inv_turns,
            **(
                {"rollout_weight_versions": list(last.response_weight_versions)}
                if last.response_weight_versions is not None
                else {}
            ),
        }
        return
    base_extra = {
        k: v for k, v in turn.extra_fields.items() if k != "rollout_weight_versions"
    }
    merged.append(
        replace(
            turn,
            response_mask=mask,
            response_logprobs=None
            if turn.response_logprobs is None
            else list(turn.response_logprobs),
            response_weight_versions=None
            if turn.response_weight_versions is None
            else list(turn.response_weight_versions),
            extra_fields={
                **base_extra,
                "turn_ids": [turn.extra_fields.get("turn_id")],
                "generate_calls": int(turn.extra_fields.get("generate_calls", 1)),
                "invalid_tool_call": inv_flag,
                "invalid_response_mask": inv_mask,
                "invalid_tool_turns": inv_turns,
                **(
                    {"rollout_weight_versions": list(turn.response_weight_versions)}
                    if turn.response_weight_versions is not None
                    else {}
                ),
            },
        )
    )


def merge_prefix_turns(
    turns: list[AgentLoopOutput], max_scored_tokens: int
) -> list[AgentLoopOutput]:
    """Fold consecutive prefix-compatible turns in the same chain into one training row."""
    merged: list[AgentLoopOutput] = []
    for turn in turns:
        fold_prefix_turn(merged, turn, max_scored_tokens)
    return merged
