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

"""The OpenAI chat-completions format: messages to token ids and back.

The chat route is driven by
:class:`~rlinf.workers.rollout.session_server.agentic_entry.AgenticEntry`,
which owns the session state, the metrics and the error shapes. This module
owns only the OpenAI side of that route: rendering messages with the model
family's tokenizer, reusing the engine output of the previous turn where the
conversation continues (token-in, token-out, TITO), and parsing the engine's
text back into an assistant message and a ``chat.completion`` body.
"""

import hashlib
import json
import re
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Any, NamedTuple, Optional

from rlinf.agents.tokenization.agentic_tokenizer import AgenticTokenizer
from rlinf.utils.logging import get_logger
from rlinf.workers.rollout.session_server.media_store import (
    decode_base64_image,
    sniff_media_type,
)

logger = get_logger()


class ChatPrefixStatus(str, Enum):
    """How the chat entry built the prompt for one turn."""

    INITIAL = "initial"
    REUSED = "reused"
    HISTORY_CHANGED = "history_changed"
    TOOLS_CHANGED = "tools_changed"
    TEMPLATE_RESET = "template_reset"


class ChatCheckpoint(NamedTuple):
    """The state a turn started from, for a retried request to render from.

    Restoring a rollback means restoring all fields at once, and the rollback
    that uses it consumes it: a conversation's checkpoint is None once one
    rollback has run.
    """

    messages: list[dict]
    last_input: Optional[list[int]]
    last_output: Optional[list[int]]
    tools: Optional[list]
    last_image_hashes: Optional[list[str]] = None
    client_echoed_reasoning: bool = False


@dataclass
class ChatConversation:
    """The server-side copy of one session's chat history.

    ``messages`` is the conversation as the server knows it, the assistant
    messages it parsed itself included, with any multimodal image blocks
    normalized to lightweight SHA-256 placeholders. ``tools`` is the tool list
    the stored tokens were rendered under. ``checkpoint`` is the state the last
    turn started from, kept so a retried request renders from before that turn;
    it is None once a rollback has consumed it.
    """

    messages: list[dict]
    tools: Optional[list]
    checkpoint: Optional[ChatCheckpoint]
    image_hashes: Optional[list[str]] = None
    client_echoed_reasoning: bool = False


@dataclass
class RenderedInput:
    """One rendered request: its compact token ids, optional images, and history.

    ``messages`` is the conversation as it stands after this request's
    messages, without the answer: the stored history, plus what this request
    added to it on continuation, or the request's rewritten history on full
    re-render.
    """

    input_ids: list[int]
    messages: list[dict]
    # The request repeats the last one, so the worker drops that turn.
    rollback: bool = False
    image_bytes: Optional[list[bytes]] = None
    image_hashes: Optional[list[str]] = None
    image_media_types: Optional[list[str]] = None
    prefix_status: ChatPrefixStatus = ChatPrefixStatus.INITIAL
    client_echoed_reasoning: bool = False


@dataclass
class ParsedMessage:
    """What one engine output parses into."""

    message: dict
    has_reasoning: bool = False
    has_tool_calls: bool = False
    tool_call_parse_failed: bool = False


class ChatCompletions:
    """The OpenAI format of one model family: messages to tokens and back.

    Built once per session server. Every method is a pure conversion — the
    caller passes the conversation in and gets ids, a message, or a response
    body out — so the session's lifecycle stays with the worker.
    """

    def __init__(
        self,
        agentic_tokenizer: AgenticTokenizer,
        model_name: str,
        *,
        strict_chat_prefix: bool = False,
    ):
        """
        Args:
            agentic_tokenizer: The model family's tokenizer, already
                configured with the chat template arguments.
            model_name: Reported as the response's model when the request
                names none.
            strict_chat_prefix: Require exact message history (including
                ``reasoning_content`` presence, tool definition order, and
                user/tool-only suffixes) before reusing sampled tokens.
        """
        self._tokenizer = agentic_tokenizer
        self._model_name = model_name
        self._strict_chat_prefix = bool(strict_chat_prefix)
        (
            self._template_image_block,
            self._image_placeholder_span,
            self._image_pad_id,
            self._image_placeholder_pad_offset,
            self._forbidden_literal_visual_ids,
        ) = probe_visual_template(
            agentic_tokenizer.tokenizer,
            chat_template_kwargs=agentic_tokenizer.chat_template_kwargs,
        )

    @property
    def image_placeholder_id(self) -> Optional[int]:
        """Single image placeholder token ID discovered from the chat template."""
        return self._image_pad_id

    @property
    def visual_special_token_ids(self) -> frozenset[int]:
        """Visual special token IDs discovered from the chat template and tokenizer."""
        return self._forbidden_literal_visual_ids

    def default_stop_token_ids(self) -> list[int]:
        """Return end-of-turn stop token IDs for tokenizer-less serving."""
        return self._tokenizer.stop_token_ids()

    def check_request(self, body: dict, sampling_params: dict) -> Optional[str]:
        """The request's contract with this entry, or why it is refused.

        Fields the entry ignores (the model is fixed by config, training
        logprobs ride the payload, ``seed`` has no engine support) are
        simply never read. A field sent as ``null`` counts as unset, as in
        the OpenAI API, so clients that send every optional parameter as
        ``null`` still get the configured sampling.

        Args:
            body: The request body.
            sampling_params: The sampling parameters this server would
                forward the request with.

        Returns:
            The reason to refuse the request with, or None when it is
            acceptable.
        """
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return "messages must be a non-empty list"
        if (body.get("n") or 1) > 1:
            return (
                "n > 1 is not supported: the trajectories of a group are "
                "separate sessions"
            )
        for field in ("temperature", "top_p", "top_k"):
            value = body.get(field)
            if value is not None and value != sampling_params.get(field):
                return (
                    f"{field} must equal the configured value "
                    f"({sampling_params.get(field)!r}); training logprobs are "
                    f"computed under the configured sampling"
                )
        tool_choice = body.get("tool_choice") or "auto"
        if tool_choice not in ("auto", "none"):
            return (
                f"tool_choice {tool_choice!r} is not supported; only 'auto' and 'none'"
            )
        if body.get("response_format") is not None:
            return "response_format is not supported by this endpoint"
        if body.get("chat_template_kwargs") not in (
            None,
            self._tokenizer.chat_template_kwargs,
        ):
            return (
                f"chat_template_kwargs must match the configured "
                f"{dict(self._tokenizer.chat_template_kwargs)!r}"
            )
        preserve_finish = body.get("preserve_finish_reason")
        if preserve_finish is not None and type(preserve_finish) is not bool:
            return f"preserve_finish_reason must be a bool, got {preserve_finish!r}"
        return None

    @staticmethod
    def sampling_overrides(body: dict) -> dict:
        """Map the request's token-limit and stop fields onto sampling.

        A field sent as ``null`` is unset, as in check_request: a null
        ``max_completion_tokens`` does not hide the ``max_tokens`` next to it.
        """
        overrides: dict = {}
        for field in ("max_completion_tokens", "max_tokens"):
            value = body.get(field)
            if value is not None:
                overrides["max_new_tokens"] = value
                break
        stop = body.get("stop")
        if stop is not None:
            overrides["stop"] = stop
        return overrides

    def _reject_literal_visual_tokens_in_messages(self, messages: list[dict]) -> None:
        """Fail fast if any plain-text field contains literal visual markers."""
        if not self._forbidden_literal_visual_ids:
            return
        tokenizer = self._tokenizer.tokenizer
        for message in messages:
            content = message.get("content")
            text_segments: list[str] = []
            if isinstance(content, str) and content:
                text_segments.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and (
                        part.get("type") == "text" or "text" in part
                    ):
                        text = part.get("text")
                        if isinstance(text, str) and text:
                            text_segments.append(text)
            reasoning_content = message.get("reasoning_content")
            if isinstance(reasoning_content, str) and reasoning_content:
                text_segments.append(reasoning_content)
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, list):
                for call in tool_calls:
                    if not isinstance(call, dict):
                        continue
                    function = call.get("function")
                    if not isinstance(function, dict):
                        continue
                    fn_name = function.get("name")
                    if isinstance(fn_name, str) and fn_name:
                        text_segments.append(fn_name)
                    arguments = function.get("arguments")
                    if isinstance(arguments, str) and arguments:
                        text_segments.append(arguments)
                    elif isinstance(arguments, (dict, list)):
                        text_segments.append(json.dumps(arguments, ensure_ascii=False))
            for text in text_segments:
                token_ids = tokenizer.encode(text, add_special_tokens=False)
                for token_id in token_ids:
                    if token_id in self._forbidden_literal_visual_ids:
                        raise ValueError(
                            f"Literal visual special token {token_id} in message "
                            "text is not allowed outside real image spans."
                        )

    def _validate_image_placeholders(
        self,
        token_ids: list[int],
        expected_images: int,
    ) -> None:
        """Verify rendered tokens carry one compact image placeholder span per image."""
        if expected_images == 0:
            return
        if not self._image_placeholder_span or self._image_pad_id is None:
            raise ValueError(
                "Multimodal /v1/chat/completions requests require a vision-language "
                "tokenizer whose chat template emits image placeholder token(s)."
            )
        placeholder_positions = [
            index
            for index, token_id in enumerate(token_ids)
            if token_id == self._image_pad_id
        ]
        if len(placeholder_positions) != expected_images:
            raise ValueError(
                f"Chat template emitted {len(placeholder_positions)} image "
                f"placeholder(s), but messages carry {expected_images} image(s)."
            )
        span = list(self._image_placeholder_span)
        span_len = len(span)
        if span_len > 1:
            pad_offset = self._image_placeholder_pad_offset
            for pos in placeholder_positions:
                start = pos - pad_offset
                end = start + span_len
                if start < 0 or end > len(token_ids) or token_ids[start:end] != span:
                    raise ValueError(
                        f"Image placeholder at token index {pos} does not match "
                        f"expected template placeholder span {span}."
                    )

    def render(
        self,
        conversation: Optional[ChatConversation],
        last_tokens: list[int],
        messages: list[dict],
        tools: Optional[list],
    ) -> RenderedInput:
        """The compact token ids for this request, per the TITO rules.

        A request that continues the stored conversation renders only its new
        messages on top of the previous turn's tokens. A retry of the last
        request rolls back instead: the returned ``rollback`` tells the
        worker to drop that turn from the training data, and the retried
        request renders from the checkpoint. A request that changes the tool
        list, rewrites or folds earlier messages (including collapsing old
        screenshots), or any other request, re-renders the whole conversation
        and starts a new segment.

        Multimodal turns emit compact single-token ``<|image_pad|>``
        placeholders so native SGLang 0.5.22 (``SGLANG_MM_AVOID_RETOKENIZE`` +
        ``mm_preprocess_cache``) and read-side assembly handle vision expansion.

        Args:
            conversation: The session's stored conversation, None before its
                first turn.
            last_tokens: The previous turn's compact input and output ids.
            messages: The request's messages.
            tools: The request's tools, or None.
        """
        (
            canonical_messages,
            template_messages,
            all_image_hashes,
            blobs_by_hash,
            media_types_by_hash,
            per_message_image_hashes,
        ) = _extract_and_normalize_messages(
            messages, template_image_block=self._template_image_block
        )
        if self._forbidden_literal_visual_ids:
            self._reject_literal_visual_tokens_in_messages(canonical_messages)

        stored = conversation.messages if conversation is not None else []
        stored_tools = conversation.tools if conversation is not None else None
        stored_image_hashes = (
            list(conversation.image_hashes)
            if conversation is not None and conversation.image_hashes
            else []
        )
        prior_echoed_reasoning = bool(
            conversation.client_echoed_reasoning if conversation is not None else False
        )
        request_echoed_reasoning = _messages_carry_reasoning(canonical_messages)
        rollback = False
        prefix_status = (
            ChatPrefixStatus.INITIAL
            if conversation is None
            else ChatPrefixStatus.HISTORY_CHANGED
        )
        strict = self._strict_chat_prefix
        require_reasoning = strict or prior_echoed_reasoning or request_echoed_reasoning
        # The stored tokens were rendered under the stored tool list, and a
        # checkpoint's tokens under its own, so a request whose tools differ
        # from the tokens it would continue renders the whole conversation.
        if conversation is not None and not _tools_equal(
            tools, stored_tools, ordered=strict
        ):
            prefix_status = ChatPrefixStatus.TOOLS_CHANGED
        elif (
            conversation is not None
            and conversation.checkpoint is not None
            and stored
            and len(canonical_messages) == len(stored) - 1
            and _match_prefix(
                canonical_messages,
                stored[:-1],
                strict=strict,
                require_reasoning=require_reasoning,
            )
            is not None
        ):
            # The request repeats itself, so the client never used the last
            # turn's answer. Render from before that turn, under the tool
            # list those tokens were rendered with. The checkpoint is
            # consumed here: a further rollback has no state of its own to
            # restore, and such a request renders the whole conversation
            # instead.
            checkpoint = conversation.checkpoint
            rollback = True
            stored = list(checkpoint.messages)
            stored_tools = checkpoint.tools
            last_tokens = list(checkpoint.last_input or []) + list(
                checkpoint.last_output or []
            )
            stored_image_hashes = (
                list(checkpoint.last_image_hashes)
                if checkpoint.last_image_hashes
                else []
            )
            prior_echoed_reasoning = bool(checkpoint.client_echoed_reasoning)
            require_reasoning = (
                strict or prior_echoed_reasoning or request_echoed_reasoning
            )
            if not stored:
                prefix_status = ChatPrefixStatus.INITIAL
            elif not _tools_equal(tools, stored_tools, ordered=strict):
                prefix_status = ChatPrefixStatus.TOOLS_CHANGED
        if (
            prefix_status is not ChatPrefixStatus.TOOLS_CHANGED
            and _tools_equal(tools, stored_tools, ordered=strict)
            and stored
            and len(canonical_messages) > len(stored)
            and _match_prefix(
                canonical_messages,
                stored,
                strict=strict,
                require_reasoning=require_reasoning,
            )
            is not None
        ):
            suffix_canonical = canonical_messages[len(stored) :]
            suffix_template = template_messages[len(stored) :]
            suffix_image_hashes = [
                image_hash
                for msg_hashes in per_message_image_hashes[len(stored) :]
                for image_hash in msg_hashes
            ]
            suffix_roles_ok = not strict or all(
                msg.get("role") in {"user", "tool"} for msg in suffix_canonical
            )
            clear_thinking = self._tokenizer.chat_template_kwargs.get(
                "clear_thinking", False
            )
            if suffix_roles_ok and not (
                clear_thinking and _has_user_message(suffix_canonical)
            ):
                try:
                    input_ids = self._tokenizer.build_native_tool_response(
                        list(last_tokens), suffix_template
                    )
                    combined_hashes = stored_image_hashes + suffix_image_hashes
                    self._validate_image_placeholders(input_ids, len(combined_hashes))
                except ValueError as exc:
                    # A chat template that cannot render this suffix
                    # incrementally falls back to a full render; log loudly so
                    # unexpected TITO breaks are never silent.
                    if suffix_image_hashes and self._image_pad_id is None:
                        raise
                    logger.warning(
                        "Incremental chat template render fell back to full "
                        "render (%s); prefix continuity is broken for this turn.",
                        exc,
                    )
                    prefix_status = ChatPrefixStatus.TEMPLATE_RESET
                else:
                    combined_bytes = (
                        [blobs_by_hash[image_hash] for image_hash in combined_hashes]
                        if combined_hashes
                        else None
                    )
                    combined_media_types = (
                        [
                            media_types_by_hash[image_hash]
                            for image_hash in combined_hashes
                        ]
                        if combined_hashes
                        else None
                    )
                    return RenderedInput(
                        input_ids=input_ids,
                        messages=[*stored, *suffix_canonical],
                        rollback=rollback,
                        image_bytes=combined_bytes,
                        image_hashes=combined_hashes or None,
                        image_media_types=combined_media_types,
                        prefix_status=ChatPrefixStatus.REUSED,
                        client_echoed_reasoning=(
                            prior_echoed_reasoning or request_echoed_reasoning
                        ),
                    )
            elif suffix_roles_ok:
                prefix_status = ChatPrefixStatus.TEMPLATE_RESET

        raw_ids = list(
            self._tokenizer.apply_chat_template(
                template_messages,
                tools=tools,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=False,
            )
        )
        if all_image_hashes:
            self._validate_image_placeholders(raw_ids, len(all_image_hashes))
            image_bytes = [blobs_by_hash[image_hash] for image_hash in all_image_hashes]
            image_media_types = [
                media_types_by_hash[image_hash] for image_hash in all_image_hashes
            ]
            return RenderedInput(
                input_ids=raw_ids,
                messages=list(canonical_messages),
                rollback=rollback,
                image_bytes=image_bytes,
                image_hashes=list(all_image_hashes),
                image_media_types=image_media_types,
                prefix_status=prefix_status,
                client_echoed_reasoning=(
                    prior_echoed_reasoning or request_echoed_reasoning
                ),
            )
        return RenderedInput(
            input_ids=raw_ids,
            messages=list(canonical_messages),
            rollback=rollback,
            prefix_status=prefix_status,
            client_echoed_reasoning=(
                prior_echoed_reasoning or request_echoed_reasoning
            ),
        )

    def decode_output(self, output_ids: list[int], matched_stop: Any = None) -> str:
        """Decode the output token ids into the text the engine would return.

        With ``rollout.detokenize: false`` the engines start with
        ``skip_tokenizer_init`` and return only ``output_ids``; without this
        decoding, every chat response would carry an empty message. The
        decoding uses the engine's default detokenizer settings and removes a
        matched stop string or stop token the same way the engine does, so
        the text equals what the engine returns with detokenization on.

        Args:
            output_ids: The turn's output token ids.
            matched_stop: The ``matched`` field of the engine's
                ``finish_reason``: the stop string or stop token id that
                ended the turn, or None.

        Returns:
            The decoded text.
        """
        if isinstance(matched_stop, int) and output_ids:
            # The engine drops the matched stop token before decoding.
            output_ids = output_ids[:-1]
        text = self._tokenizer.tokenizer.decode(
            output_ids,
            skip_special_tokens=True,
            spaces_between_special_tokens=True,
        )
        if isinstance(matched_stop, str) and matched_stop:
            # The engine cuts a matched stop string from its text but keeps
            # the matching tokens in output_ids.
            cut = text.find(matched_stop)
            if cut != -1:
                text = text[:cut]
        return text

    def parse(
        self,
        text: Optional[str],
        input_ids: list[int],
        tools: Optional[list],
        tool_choice: Any,
        *,
        turn_index: Optional[int] = None,
    ) -> ParsedMessage:
        """The assistant message the engine's text parses into.

        Args:
            text: The engine's decoded output.
            input_ids: The rendered request, whose tail says whether the
                output starts inside a reasoning block.
            tools: The request's tools, or None.
            tool_choice: The request's tool_choice.
            turn_index: Optional logical turn index used to emit compact,
                deterministic tool-call IDs (``call_{turn_index}_{idx}``).
        """
        content = text or ""
        reasoning_content = None
        # Only models whose tokenizer has the reasoning markers get a
        # reasoning split. For any other model the markers are ordinary
        # text a model may write, and splitting on them would swallow the
        # rest of the output: an unclosed marker makes sglang's parser
        # treat everything after it — tool calls included — as reasoning,
        # leaving the agent an empty answer.
        if (
            self._tokenizer.reasoning_parser is not None
            and self._tokenizer.reasoning_end_token_id is not None
        ):
            from sglang.srt.parser.reasoning_parser import ReasoningParser

            # A generation prompt that ends with the reasoning opener (GLM)
            # means the engine output starts inside the block: the parser
            # then needs force_reasoning, as sglang itself passes it.
            parser = ReasoningParser(
                model_type=self._tokenizer.reasoning_parser,
                stream_reasoning=False,
                force_reasoning=self._tokenizer.prompt_ends_in_reasoning(input_ids),
            )
            reasoning, normal = parser.parse_non_stream(content)
            if reasoning:
                reasoning_content = reasoning
            if normal is not None:
                content = normal
        tool_calls = None
        tool_call_parse_failed = False
        if tools and tool_choice != "none" and self._tokenizer.tool_call_parser:
            tool_calls, content, tool_call_parse_failed = self._parse_tool_calls(
                content, tools, turn_index=turn_index
            )
        message: dict = {"role": "assistant", "content": content}
        if reasoning_content:
            message["reasoning_content"] = reasoning_content
        if tool_calls:
            message["tool_calls"] = tool_calls
        return ParsedMessage(
            message=message,
            has_reasoning=bool(reasoning_content),
            has_tool_calls=bool(tool_calls),
            tool_call_parse_failed=tool_call_parse_failed,
        )

    def _parse_tool_calls(
        self,
        content: str,
        tools: list,
        *,
        turn_index: Optional[int] = None,
    ) -> tuple[Optional[list], str, bool]:
        """Parse tool calls out of the content, degrading to plain text.

        Returns the parsed calls (None when there are none), the content
        without them, and whether the parse failed. A parse failure is not
        the turn's failure: the whole text answers as content, the same
        degradation sglang's own chat serving applies.

        A tool-call block the parser cannot read counts as a failure even
        though the parser only warns about it and reports no call: without
        this, the model's text would silently disappear, since the content
        the parser returns stops before the block. When the parser reads
        some calls of a turn and skips others, the read ones are returned
        and nothing is counted — it does not say how many it skipped.
        """
        from sglang.srt.entrypoints.openai.protocol import Function, Tool
        from sglang.srt.function_call.function_call_parser import FunctionCallParser

        sglang_tools = [
            Tool(
                function=Function(
                    name=tool["function"]["name"],
                    description=tool["function"].get("description", ""),
                    parameters=tool["function"].get("parameters", {}),
                )
            )
            for tool in tools
            if tool.get("type", "function") == "function"
        ]
        parser = FunctionCallParser(sglang_tools, self._tokenizer.tool_call_parser)
        try:
            normal, calls = parser.parse_non_stream(content)
        except Exception:
            return None, content, True
        if not calls:
            return None, content, parser.has_tool_call(content)
        parsed = [
            {
                # The client echoes this id on its tool message, so it must
                # be unique within the turn: tool_index is the position of
                # the tool in the tools list, the same for two calls of one
                # tool.
                "id": (
                    f"call_{turn_index}_{idx}"
                    if turn_index is not None
                    else f"call_{uuid.uuid4().hex[:24]}"
                ),
                "type": "function",
                "function": {"name": call.name, "arguments": call.parameters},
            }
            for idx, call in enumerate(calls)
        ]
        return parsed, normal, False

    def response_body(
        self, body: dict, parsed: ParsedMessage, result: dict, input_ids: list[int]
    ) -> dict:
        """The OpenAI chat.completion body for one finished turn.

        Args:
            body: The request body.
            parsed: The parsed engine output.
            result: The generate core's result for this turn.
            input_ids: The rendered request, for the prompt-token count.
        """
        # A parseable tool call may finish right at the token limit. Callers
        # that opt into preserve_finish_reason must see "length" so they stop
        # instead of dispatching tools from a truncated turn.
        truncated = (result.get("finish_reason") or {}).get("type") == "length"
        if parsed.has_tool_calls and not (
            truncated and body.get("preserve_finish_reason") is True
        ):
            finish_reason = "tool_calls"
        elif truncated:
            finish_reason = "length"
        else:
            finish_reason = "stop"
        output_ids = result["output_ids"]
        prompt_tokens = result.get("prompt_tokens") or len(input_ids)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model") or self._model_name,
            "choices": [
                {
                    "index": 0,
                    "message": parsed.message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": len(output_ids),
                "total_tokens": prompt_tokens + len(output_ids),
                "prompt_tokens_details": {
                    "cached_tokens": result.get("cached_tokens", 0)
                },
            },
        }

    @staticmethod
    def stream_body(response: dict) -> bytes:
        """One protocol-legal chunk carrying the whole turn, then DONE.

        Clients default to streaming; one delta is legal and all tool calls
        ride in it (some clients mis-assemble arguments split across
        chunks).
        """
        message = response["choices"][0]["message"]
        delta = {"role": message["role"], "content": message["content"]}
        if message.get("reasoning_content") is not None:
            delta["reasoning_content"] = message["reasoning_content"]
        if message.get("tool_calls"):
            delta["tool_calls"] = [
                {**tool_call, "index": index}
                for index, tool_call in enumerate(message["tool_calls"])
            ]
        chunk = {
            "id": response["id"],
            "object": "chat.completion.chunk",
            "created": response["created"],
            "model": response["model"],
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": response["choices"][0]["finish_reason"],
                }
            ],
            "usage": response["usage"],
        }
        return b"data: " + json.dumps(chunk).encode() + b"\n\ndata: [DONE]\n\n"


def _is_valid_token_id(value: Any, unk_id: Optional[int]) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0
        and (unk_id is None or value != unk_id)
    )


def _is_special_token_id(tokenizer: Any, token_id: int) -> bool:
    """Return True when ``token_id`` is a special / added tokenizer token."""
    added = getattr(tokenizer, "added_tokens_decoder", None)
    all_special = getattr(tokenizer, "all_special_ids", None)
    if isinstance(added, dict) or isinstance(
        all_special, (list, tuple, set, frozenset)
    ):
        if isinstance(added, dict) and token_id in added:
            return True
        if (
            isinstance(all_special, (list, tuple, set, frozenset))
            and token_id in all_special
        ):
            return True
        return False
    decode_fn = getattr(tokenizer, "decode", None)
    if callable(decode_fn):
        try:
            return decode_fn([token_id], skip_special_tokens=True) == ""
        except Exception:
            return False
    return False


def _diff_inserted_tokens(before: list[int], after: list[int]) -> Optional[list[int]]:
    """Return the contiguous token slice inserted into ``before`` to form ``after``."""
    prefix = 0
    limit = min(len(before), len(after))
    while prefix < limit and before[prefix] == after[prefix]:
        prefix += 1
    suffix = 0
    max_suffix = limit - prefix
    while suffix < max_suffix and before[-1 - suffix] == after[-1 - suffix]:
        suffix += 1
    if prefix + suffix != len(before):
        return None
    return after[prefix : len(after) - suffix]


def _probe_media_span(
    tokenizer: Any,
    candidates: tuple[dict[str, Any], ...],
    chat_template_kwargs: dict[str, Any],
) -> tuple[Optional[dict[str, Any]], tuple[int, ...]]:
    """Probe which media content block the chat template recognizes and its token span.

    Compares 1-item, 2-item, and 3-item prompts (rather than 0 vs 1) so BPE
    merges between the role prefix and text content in a 0-item prompt
    cannot obscure the inserted media placeholder tokens.
    """
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply_fn):
        return None, ()
    for block in candidates:
        try:
            counts: list[list[int]] = []
            for repeat in (1, 2, 3):
                counts.append(
                    list(
                        apply_fn(
                            [
                                {
                                    "role": "user",
                                    "content": [
                                        *([block] * repeat),
                                        {"type": "text", "text": "x"},
                                    ],
                                }
                            ],
                            add_generation_prompt=False,
                            tokenize=True,
                            return_dict=False,
                            **chat_template_kwargs,
                        )
                    )
                )
        except Exception:
            continue
        one_ids, two_ids, three_ids = counts
        span1 = _diff_inserted_tokens(one_ids, two_ids)
        span2 = _diff_inserted_tokens(two_ids, three_ids)
        if not span1 or not span2:
            continue
        # Longest common suffix isolates the invariant placeholder tokens
        # even when templates prepend numbered labels (e.g. "Picture 2: ").
        common_rev: list[int] = []
        for tok_a, tok_b in zip(reversed(span1), reversed(span2)):
            if tok_a != tok_b:
                break
            common_rev.append(tok_a)
        common = list(reversed(common_rev))
        special_indices = [
            idx
            for idx, tid in enumerate(common)
            if _is_special_token_id(tokenizer, tid)
        ]
        if not special_indices:
            continue
        if special_indices != list(range(special_indices[0], special_indices[-1] + 1)):
            continue
        span = tuple(common[special_indices[0] : special_indices[-1] + 1])
        return block, span
    return None, ()


def _select_image_pad_id(
    tokenizer: Any, span: tuple[int, ...]
) -> tuple[Optional[int], int]:
    """Select the single image placeholder token ID and its offset within ``span``."""
    if not span:
        return None, 0
    unk_id = getattr(tokenizer, "unk_token_id", None)
    explicit_id = getattr(tokenizer, "image_token_id", None)
    if _is_valid_token_id(explicit_id, unk_id) and explicit_id in span:
        return explicit_id, span.index(explicit_id)
    image_token_str = getattr(tokenizer, "image_token", None)
    convert_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
    if isinstance(image_token_str, str) and image_token_str and callable(convert_fn):
        converted = convert_fn(image_token_str)
        if _is_valid_token_id(converted, unk_id) and converted in span:
            return converted, span.index(converted)
    if len(span) == 1:
        return span[0], 0
    if len(span) == 3:
        return span[1], 1
    mid = len(span) // 2
    return span[mid], mid


def probe_visual_template(
    tokenizer: Any,
    chat_template_kwargs: Optional[dict[str, Any]] = None,
) -> tuple[dict[str, Any], tuple[int, ...], Optional[int], int, frozenset[int]]:
    """Dynamically discover a tokenizer's image block and visual special tokens.

    Shared by :class:`ChatCompletions` and lazy tokenizer loading in
    :class:`~rlinf.workers.rollout.session_server.agentic_entry.AgenticEntry`.
    Never scrapes vocab strings for unconfirmed models, so pure text-only
    checkpoints whose vocab reserves unused vision tokens (such as Qwen2.5 /
    Qwen3) cleanly report no visual tokens.
    """
    unk_id = getattr(tokenizer, "unk_token_id", None)
    forbidden: set[int] = set()
    for attr in (
        "vision_start_token_id",
        "vision_end_token_id",
        "image_token_id",
        "video_token_id",
    ):
        tid = getattr(tokenizer, attr, None)
        if _is_valid_token_id(tid, unk_id):
            forbidden.add(tid)

    kwargs = dict(chat_template_kwargs or {})
    image_candidates: tuple[dict[str, Any], ...] = (
        {"type": "image"},
        {"type": "image_url", "image_url": {"url": ""}},
    )
    video_candidates: tuple[dict[str, Any], ...] = (
        {"type": "video"},
        {"type": "video_url", "video_url": {"url": ""}},
    )
    image_block, image_span = _probe_media_span(tokenizer, image_candidates, kwargs)
    _, video_span = _probe_media_span(tokenizer, video_candidates, kwargs)
    forbidden.update(image_span)
    forbidden.update(video_span)
    image_pad_id, pad_offset = _select_image_pad_id(tokenizer, image_span)
    if image_pad_id is None:
        explicit_img_id = getattr(tokenizer, "image_token_id", None)
        if _is_valid_token_id(explicit_img_id, unk_id):
            image_pad_id = explicit_img_id
    chosen_block = (
        dict(image_block) if image_block is not None else dict(image_candidates[0])
    )
    return (
        chosen_block,
        image_span,
        image_pad_id,
        pad_offset,
        frozenset(forbidden),
    )


def _has_user_message(messages: list[dict]) -> bool:
    return any(message.get("role") == "user" for message in messages)


def _template_messages(messages: list[dict]) -> list[dict]:
    """A copy of the messages with template-friendly tool call arguments.

    Some chat templates (GLM) treat ``function.arguments`` as an object,
    while OpenAI clients send the JSON string form. Renders only need the
    parsed form; the stored conversation keeps the request's own shape.
    """
    converted = []
    for message in messages:
        calls = message.get("tool_calls")
        if not calls:
            converted.append(message)
            continue
        new_calls = []
        for call in calls:
            function = dict(call.get("function") or {})
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    function["arguments"] = json.loads(arguments)
                except ValueError:
                    pass
            new_calls.append({**call, "function": function})
        converted.append({**message, "tool_calls": new_calls})
    return converted


def _decode_chat_image_payload(raw_url: Any) -> tuple[bytes, str]:
    """Decode one base64 / data-URI image payload from an OpenAI content block."""
    if isinstance(raw_url, (bytes, bytearray)):
        if not raw_url:
            raise ValueError("Image payload bytes must be non-empty.")
        raw_bytes = bytes(raw_url)
        return raw_bytes, sniff_media_type(raw_bytes)
    return decode_base64_image(raw_url)


def _extract_image_raw_value(part: dict) -> tuple[bool, Any]:
    """Return ``(is_image_part, raw_value)`` for one OpenAI content part."""
    part_type = part.get("type")
    if part_type == "image_url" or (
        part_type is None and part.get("image_url") is not None
    ):
        image_url = part.get("image_url")
        if isinstance(image_url, dict):
            return True, image_url.get("url")
        return True, image_url
    if part_type == "image" or (part_type is None and part.get("image") is not None):
        return True, part.get("image")
    return False, None


def _extract_and_normalize_messages(
    messages: list[dict],
    *,
    template_image_block: Optional[dict[str, Any]] = None,
) -> tuple[
    list[dict],
    list[dict],
    list[str],
    dict[str, bytes],
    dict[str, str],
    list[list[str]],
]:
    """Normalize incoming OpenAI messages for history matching and templating.

    Returns:
        Tuple of ``(canonical_messages, template_messages, all_image_hashes,
        blobs_by_hash, media_types_by_hash, per_message_image_hashes)``.
        ``canonical_messages`` replaces base64 image payloads with compact
        SHA-256 placeholders so stored chat histories stay small and prefix
        comparison is O(1) per image. ``template_messages`` carries parsed
        tool-call arguments and lightweight image markers suitable for
        HuggingFace chat templates.
    """
    image_block_template = (
        template_image_block if template_image_block is not None else {"type": "image"}
    )
    canonical_messages: list[dict] = []
    template_messages: list[dict] = []
    all_image_hashes: list[str] = []
    blobs_by_hash: dict[str, bytes] = {}
    media_types_by_hash: dict[str, str] = {}
    per_message_image_hashes: list[list[str]] = []

    for message in messages:
        content = message.get("content")
        msg_hashes: list[str] = []
        if isinstance(content, list):
            canonical_parts: list[dict] = []
            template_parts: list[dict] = []
            for part in content:
                if not isinstance(part, dict):
                    raise ValueError(
                        f"Message content items must be objects, got {type(part).__name__}."
                    )
                is_image, raw_value = _extract_image_raw_value(part)
                if is_image:
                    raw_bytes, media_type = _decode_chat_image_payload(raw_value)
                    digest = hashlib.sha256(raw_bytes).hexdigest()
                    blobs_by_hash.setdefault(digest, raw_bytes)
                    media_types_by_hash.setdefault(digest, media_type)
                    msg_hashes.append(digest)
                    all_image_hashes.append(digest)
                    canonical_parts.append({"type": "image_hash", "sha256": digest})
                    template_parts.append(dict(image_block_template))
                elif part.get("type") == "text" or (
                    part.get("type") is None and part.get("text") is not None
                ):
                    text_part = {"type": "text", "text": str(part.get("text") or "")}
                    canonical_parts.append(text_part)
                    template_parts.append(text_part)
                else:
                    canonical_parts.append(part)
                    template_parts.append(part)
            canonical_msg = {**message, "content": canonical_parts}
            template_msg = {**message, "content": template_parts}
        else:
            canonical_msg = dict(message)
            template_msg = dict(message)

        canonical_messages.append(canonical_msg)
        template_messages.append(template_msg)
        per_message_image_hashes.append(msg_hashes)

    return (
        canonical_messages,
        _template_messages(template_messages),
        all_image_hashes,
        blobs_by_hash,
        media_types_by_hash,
        per_message_image_hashes,
    )


def _normalize_content_tokens(content: Any) -> list[tuple[str, str]]:
    """Collapse OpenAI text/list content into canonical ``(kind, value)`` tokens.

    Adjacent text chunks are merged so ``"hello"`` and
    ``[{"type": "text", "text": "hello"}]`` compare equal.
    """
    if content is None or content == "":
        return []
    if isinstance(content, str):
        return [("text", content)]
    if not isinstance(content, list):
        return [("other", repr(content))]
    tokens: list[tuple[str, str]] = []
    for part in content:
        if not isinstance(part, dict):
            tokens.append(("other", repr(part)))
            continue
        part_type = part.get("type")
        if part_type == "image_hash":
            tokens.append(("image_hash", str(part.get("sha256") or "")))
        elif part_type == "text" or (
            part_type is None and part.get("text") is not None
        ):
            text = str(part.get("text") or "")
            if not text:
                continue
            if tokens and tokens[-1][0] == "text":
                tokens[-1] = ("text", tokens[-1][1] + text)
            else:
                tokens.append(("text", text))
        else:
            tokens.append(("other", json.dumps(part, sort_keys=True)))
    return tokens


def _strip_assistant_text_tokens(
    tokens: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Trim boundary whitespace from pure-text assistant content tokens.

    Reasoning/tool-call parsers (e.g. SGLang ``ReasoningParser`` +
    ``FunctionCallParser``) leave separator newlines around ``</think>`` and
    ``<tool_call>`` (such as ``"\\n\\n"`` or trailing ``"\\n"``), whereas OpenAI
    / Pydantic AI clients commonly ``.strip()`` assistant text when echoing
    history. Trimming outer whitespace keeps TITO prefix reuse intact while
    still detecting any real assistant text edit or compaction.
    """
    if len(tokens) == 1 and tokens[0][0] == "text":
        stripped = tokens[0][1].strip()
        return [("text", stripped)] if stripped else []
    return tokens


def _extract_assistant_content_and_reasoning(
    message: dict,
) -> tuple[list[tuple[str, str]], Optional[str]]:
    """Extract normalized content tokens and reasoning from an assistant message.

    Recognizes both explicit ``reasoning_content`` fields and leading
    ``<think>...</think>`` wrappers that OpenAI clients (such as OSWorld's
    official ``QwenAgent``) prepend when echoing assistant history.
    """
    tokens = _normalize_content_tokens(message.get("content"))
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        return _strip_assistant_text_tokens(tokens), reasoning
    if len(tokens) == 1 and tokens[0][0] == "text":
        match = re.match(r"^\s*<think>(.*?)</think>\s*", tokens[0][1], re.DOTALL)
        if match is not None:
            inner_reasoning = match.group(1).strip()
            remainder = tokens[0][1][match.end() :].strip()
            rem_tokens = [("text", remainder)] if remainder else []
            return rem_tokens, (inner_reasoning or None)
    return _strip_assistant_text_tokens(tokens), (reasoning if reasoning else None)


def _messages_carry_reasoning(messages: list[dict]) -> bool:
    """Whether any assistant message in ``messages`` carries reasoning text."""
    for message in messages:
        if message.get("role") == "assistant":
            _, reasoning = _extract_assistant_content_and_reasoning(message)
            if reasoning:
                return True
    return False


def _json_values_equal(left: Any, right: Any, *, ordered: bool = False) -> bool:
    """Compare JSON values with exact scalar types (distinguishing 1, 1.0, True)."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        if left.keys() != right.keys():
            return False
        if ordered and list(left.keys()) != list(right.keys()):
            return False
        return all(
            _json_values_equal(left[key], right[key], ordered=ordered) for key in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _json_values_equal(a, b, ordered=ordered) for a, b in zip(left, right)
        )
    return left == right


def _match_prefix(
    request_messages: list[dict],
    stored: list[dict],
    *,
    strict: bool = False,
    require_reasoning: bool = False,
) -> Optional[int]:
    """Where the request stops matching the stored conversation.

    Returns the length of the matching prefix when ``request_messages``
    starts with ``stored``, else None. A message's content counts as
    matching when both sides carry none (None, missing, and "" all mean no
    content), and single/multi-part pure-text lists match equivalent strings.
    Multimodal images compare by their SHA-256 placeholder hash. Tool-call
    arguments compare by their parsed JSON with exact scalar types (so ``1``,
    ``1.0``, and ``true`` do not alias), and tool messages match on
    ``tool_call_id`` and ``name``.

    For assistant ``reasoning_content``:
    - When ``strict`` or ``require_reasoning`` is True (either explicitly
      configured or because the client carries reasoning on turns in this
      session), stripping a previously stored ``reasoning_content`` breaks the
      prefix so compacted histories re-render cleanly.
    - Otherwise, ordinary OpenAI clients that never echo ``reasoning_content``
      continue to reuse sampled TITO tokens.
    """
    if len(request_messages) < len(stored):
        return None
    check_reasoning = (
        strict
        or require_reasoning
        or _messages_carry_reasoning(request_messages[: len(stored)])
    )
    for request, saved in zip(request_messages, stored):
        if request.get("role") != saved.get("role"):
            return None
        if not _tool_calls_equal(
            request.get("tool_calls"), saved.get("tool_calls"), ordered=strict
        ):
            return None
        if request.get("role") == "assistant":
            req_tokens, req_reasoning = _extract_assistant_content_and_reasoning(
                request
            )
            saved_tokens, saved_reasoning = _extract_assistant_content_and_reasoning(
                saved
            )
            if req_tokens != saved_tokens:
                return None
            req_r = req_reasoning.strip() if req_reasoning else None
            saved_r = saved_reasoning.strip() if saved_reasoning else None
            if check_reasoning:
                if req_r != saved_r:
                    return None
            elif req_r and req_r != saved_r:
                return None
        else:
            if request.get("tool_call_id") != saved.get("tool_call_id"):
                return None
            if request.get("name") != saved.get("name"):
                return None
            if _normalize_content_tokens(
                request.get("content")
            ) != _normalize_content_tokens(saved.get("content")):
                return None
    return len(stored)


def _tools_equal(
    request_tools: Any, stored_tools: Any, *, ordered: bool = False
) -> bool:
    """Whether a request's tool list matches the one the tokens were rendered
    under. No tools (None, missing, or an empty list) equals no tools."""
    request_none = request_tools is None or request_tools == []
    stored_none = stored_tools is None or stored_tools == []
    if request_none or stored_none:
        return request_none and stored_none
    return _json_values_equal(request_tools, stored_tools, ordered=ordered)


def _tool_calls_equal(
    request_calls: Optional[list],
    stored_calls: Optional[list],
    *,
    ordered: bool = False,
) -> bool:
    """Tool calls match on id, name, order, and parsed arguments. No tool
    calls (None, missing, or an empty list) equals no tool calls."""
    request_none = request_calls is None or request_calls == []
    stored_none = stored_calls is None or stored_calls == []
    if request_none or stored_none:
        return request_none and stored_none
    if not isinstance(request_calls, list) or not isinstance(stored_calls, list):
        return False
    if len(request_calls) != len(stored_calls):
        return False
    for request, saved in zip(request_calls, stored_calls):
        if request.get("id") != saved.get("id"):
            return False
        request_fn = request.get("function") or {}
        saved_fn = saved.get("function") or {}
        if request_fn.get("name") != saved_fn.get("name"):
            return False
        raw_req = request_fn.get("arguments")
        raw_saved = saved_fn.get("arguments")
        try:
            parsed_req = (
                json.loads(raw_req or "{}") if isinstance(raw_req, str) else raw_req
            )
            parsed_saved = (
                json.loads(raw_saved or "{}")
                if isinstance(raw_saved, str)
                else raw_saved
            )
            if not _json_values_equal(parsed_req, parsed_saved, ordered=ordered):
                return False
        except (TypeError, ValueError):
            if raw_req != raw_saved:
                return False
    return True
