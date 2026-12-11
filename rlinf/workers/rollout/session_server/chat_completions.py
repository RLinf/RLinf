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

The chat route lives on
:class:`~rlinf.workers.rollout.session_server.server_worker.SessionServerWorker`,
which owns the session state, the metrics and the error shapes. This module
owns only the OpenAI side of that route: rendering messages with the model
family's tokenizer, reusing the engine output of the previous turn where the
conversation continues (token-in, token-out, TITO), and parsing the engine's
text back into an assistant message and a ``chat.completion`` body.
"""

import base64
import binascii
import hashlib
import json
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional

from rlinf.agents.tokenization.agentic_tokenizer import AgenticTokenizer

_THINK_PREFIX_RE = re.compile(r"^\s*<think>(.*?)</think>\s*", re.DOTALL)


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
    last_image_spans: Optional[list[list[int]]] = None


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
    image_spans: Optional[list[list[int]]] = None


@dataclass
class RenderedInput:
    """One rendered request: its token ids, optional images, and history.

    ``messages`` is the conversation as it stands after this request's
    messages, without the answer: the stored history, plus what this request
    added to it. The server keeps its own copy of the earlier turns, so a
    client that drops a field it sent before (reasoning_content, say) does
    not erase it from the history.
    """

    input_ids: list[int]
    messages: list[dict]
    # The request repeats the last one, so the worker drops that turn.
    rollback: bool = False
    image_bytes: Optional[list[bytes]] = None
    image_hashes: Optional[list[str]] = None
    image_spans: Optional[list[list[int]]] = None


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
        processor: Any = None,
    ):
        """
        Args:
            agentic_tokenizer: The model family's tokenizer, already
                configured with the chat template arguments.
            model_name: Reported as the response's model when the request
                names none.
            processor: Optional HuggingFace multimodal processor used to
                expand ``image_url`` placeholders into exact ``image_spans``.
        """
        self._tokenizer = agentic_tokenizer
        self._model_name = model_name
        self._processor = processor
        (
            self._vision_start_id,
            self._image_pad_id,
            self._vision_end_id,
            self._forbidden_literal_visual_ids,
        ) = self._resolve_visual_markers()

    def _resolve_visual_markers(
        self,
    ) -> tuple[Optional[int], Optional[int], Optional[int], frozenset[int]]:
        """Resolve vision placeholder token IDs when present in the vocab."""
        tokenizer = self._tokenizer.tokenizer
        unk_id = getattr(tokenizer, "unk_token_id", None)
        markers = ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>")
        resolved: list[Optional[int]] = []
        for token_str in markers:
            token_id = tokenizer.convert_tokens_to_ids(token_str)
            if (
                isinstance(token_id, int)
                and not isinstance(token_id, bool)
                and token_id >= 0
                and (unk_id is None or token_id != unk_id)
            ):
                resolved.append(token_id)
            else:
                resolved.append(None)
        if any(token_id is None for token_id in resolved) or len(set(resolved)) != 3:
            return None, None, None, frozenset()
        vision_start_id, image_pad_id, vision_end_id = resolved
        forbidden = {vision_start_id, image_pad_id}
        video_pad_id = tokenizer.convert_tokens_to_ids("<|video_pad|>")
        if (
            isinstance(video_pad_id, int)
            and not isinstance(video_pad_id, bool)
            and video_pad_id >= 0
            and (unk_id is None or video_pad_id != unk_id)
        ):
            forbidden.add(video_pad_id)
        return vision_start_id, image_pad_id, vision_end_id, frozenset(forbidden)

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
                    if isinstance(part, dict) and part.get("type") == "text":
                        text = part.get("text")
                        if isinstance(text, str) and text:
                            text_segments.append(text)
            for text in text_segments:
                token_ids = tokenizer.encode(text, add_special_tokens=False)
                for token_id in token_ids:
                    if token_id in self._forbidden_literal_visual_ids:
                        raise ValueError(
                            f"Literal visual special token {token_id} in message "
                            "text is not allowed outside real image spans."
                        )

    def _expand_image_placeholders(
        self,
        token_ids: list[int],
        image_hashes: list[str],
        blobs_by_hash: dict[str, bytes],
    ) -> tuple[list[int], list[list[int]]]:
        """Expand single ``<|image_pad|>`` placeholders into exact image spans."""
        if not image_hashes:
            return list(token_ids), []
        if self._processor is None:
            raise ValueError(
                "Multimodal /v1/chat/completions requests require a loaded "
                "multimodal processor (enable rollout.sglang.align_multimodal_inputs "
                "or use a vision-language checkpoint)."
            )
        if (
            self._vision_start_id is None
            or self._image_pad_id is None
            or self._vision_end_id is None
        ):
            raise ValueError(
                "Tokenizer is missing distinct vision marker tokens "
                "(<|vision_start|>, <|image_pad|>, <|vision_end|>)."
            )

        from rlinf.utils.multimodal_image import estimate_image_num_tokens

        placeholder_positions = [
            index
            for index, token_id in enumerate(token_ids)
            if token_id == self._image_pad_id
        ]
        if len(placeholder_positions) != len(image_hashes):
            raise ValueError(
                f"Chat template emitted {len(placeholder_positions)} image "
                f"placeholder(s), but messages carry {len(image_hashes)} image(s)."
            )

        expanded: list[int] = []
        image_spans: list[list[int]] = []
        cursor = 0
        for pos, image_hash in zip(placeholder_positions, image_hashes):
            if (
                pos == 0
                or pos + 1 >= len(token_ids)
                or token_ids[pos - 1] != self._vision_start_id
                or token_ids[pos + 1] != self._vision_end_id
            ):
                raise ValueError(
                    f"Image placeholder at token index {pos} is not bracketed by "
                    "<|vision_start|> and <|vision_end|>."
                )
            expanded.extend(token_ids[cursor:pos])
            num_tokens = estimate_image_num_tokens(
                blobs_by_hash[image_hash], self._processor
            )
            if num_tokens <= 0:
                raise ValueError(
                    f"Image must expand to at least one visual token, got {num_tokens}."
                )
            span_start = len(expanded)
            expanded.extend([self._image_pad_id] * num_tokens)
            span_end = len(expanded)
            image_spans.append([span_start, span_end])
            cursor = pos + 1
        expanded.extend(token_ids[cursor:])
        return expanded, image_spans

    def render(
        self,
        conversation: Optional[ChatConversation],
        last_tokens: list[int],
        messages: list[dict],
        tools: Optional[list],
    ) -> RenderedInput:
        """The input ids for this request, per the TITO rules.

        A request that continues the stored conversation renders only its new
        messages on top of the previous turn's tokens. A retry of the last
        request rolls back instead: the returned ``rollback`` tells the
        worker to drop that turn from the training data, and the retried
        request renders from the checkpoint. A request that changes the tool
        list, rewrites or folds earlier messages (including collapsing old
        screenshots), or any other request, re-renders the whole conversation
        and starts a new segment.

        Args:
            conversation: The session's stored conversation, None before its
                first turn.
            last_tokens: The previous turn's input and output ids.
            messages: The request's messages.
            tools: The request's tools, or None.
        """
        (
            canonical_messages,
            template_messages,
            all_image_hashes,
            blobs_by_hash,
            per_message_image_hashes,
        ) = _extract_and_normalize_messages(messages)
        if all_image_hashes:
            self._reject_literal_visual_tokens_in_messages(messages)

        stored = conversation.messages if conversation is not None else []
        stored_tools = conversation.tools if conversation is not None else None
        stored_image_hashes = (
            list(conversation.image_hashes)
            if conversation is not None and conversation.image_hashes
            else []
        )
        stored_image_spans = (
            [list(span) for span in conversation.image_spans]
            if conversation is not None and conversation.image_spans
            else []
        )
        rollback = False
        # The stored tokens were rendered under the stored tool list, and a
        # checkpoint's tokens under its own, so a request whose tools differ
        # from the tokens it would continue renders the whole conversation.
        if (
            _tools_equal(tools, stored_tools)
            and conversation is not None
            and conversation.checkpoint is not None
            and stored
            and len(canonical_messages) == len(stored) - 1
            and _match_prefix(canonical_messages, stored[:-1]) is not None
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
            stored_image_spans = (
                [list(span) for span in checkpoint.last_image_spans]
                if checkpoint.last_image_spans
                else []
            )
        if (
            _tools_equal(tools, stored_tools)
            and stored
            and len(canonical_messages) > len(stored)
            and _match_prefix(canonical_messages, stored) is not None
        ):
            suffix_canonical = canonical_messages[len(stored) :]
            suffix_template = template_messages[len(stored) :]
            suffix_image_hashes = [
                image_hash
                for msg_hashes in per_message_image_hashes[len(stored) :]
                for image_hash in msg_hashes
            ]
            clear_thinking = self._tokenizer.chat_template_kwargs.get(
                "clear_thinking", False
            )
            if not (clear_thinking and _has_user_message(suffix_canonical)):
                try:
                    if suffix_image_hashes:
                        incremental_raw = self._tokenizer.render_incremental(
                            suffix_template
                        )
                        merged_raw = self._tokenizer.build_native_tool_response(
                            list(last_tokens), suffix_template
                        )
                        prefix_len = len(merged_raw) - len(incremental_raw)
                        if prefix_len < 0 or merged_raw[prefix_len:] != incremental_raw:
                            raise ValueError(
                                "Incremental multimodal suffix did not align with "
                                "build_native_tool_response output."
                            )
                        expanded_suffix, local_spans = self._expand_image_placeholders(
                            incremental_raw, suffix_image_hashes, blobs_by_hash
                        )
                        input_ids = merged_raw[:prefix_len] + expanded_suffix
                        combined_hashes = stored_image_hashes + suffix_image_hashes
                        combined_spans = stored_image_spans + [
                            [start + prefix_len, end + prefix_len]
                            for start, end in local_spans
                        ]
                    else:
                        input_ids = self._tokenizer.build_native_tool_response(
                            list(last_tokens), suffix_template
                        )
                        combined_hashes = stored_image_hashes
                        combined_spans = stored_image_spans
                except ValueError:
                    # A chat template that rewrites earlier messages on this
                    # suffix (for example Qwen3.5 stripping thinking on a new
                    # non-tool user query) falls back cleanly to a full render.
                    if suffix_image_hashes and self._processor is None:
                        raise
                else:
                    combined_bytes = (
                        [blobs_by_hash[image_hash] for image_hash in combined_hashes]
                        if combined_hashes
                        else None
                    )
                    return RenderedInput(
                        input_ids=input_ids,
                        messages=[*stored, *suffix_canonical],
                        rollback=rollback,
                        image_bytes=combined_bytes,
                        image_hashes=combined_hashes or None,
                        image_spans=combined_spans or None,
                    )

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
            expanded_ids, image_spans = self._expand_image_placeholders(
                raw_ids, all_image_hashes, blobs_by_hash
            )
            image_bytes = [blobs_by_hash[image_hash] for image_hash in all_image_hashes]
            return RenderedInput(
                input_ids=expanded_ids,
                messages=list(canonical_messages),
                rollback=rollback,
                image_bytes=image_bytes,
                image_hashes=list(all_image_hashes),
                image_spans=image_spans,
            )
        return RenderedInput(
            input_ids=raw_ids,
            messages=list(canonical_messages),
            rollback=rollback,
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
    ) -> ParsedMessage:
        """The assistant message the engine's text parses into.

        Args:
            text: The engine's decoded output.
            input_ids: The rendered request, whose tail says whether the
                output starts inside a reasoning block.
            tools: The request's tools, or None.
            tool_choice: The request's tool_choice.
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
                content, tools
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
        self, content: str, tools: list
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
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {"name": call.name, "arguments": call.parameters},
            }
            for call in calls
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
        if parsed.has_tool_calls:
            finish_reason = "tool_calls"
        elif (result.get("finish_reason") or {}).get("type") == "length":
            finish_reason = "length"
        else:
            finish_reason = "stop"
        output_ids = result["output_ids"]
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
                "prompt_tokens": len(input_ids),
                "completion_tokens": len(output_ids),
                "total_tokens": len(input_ids) + len(output_ids),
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


def _decode_chat_image_payload(raw_url: Any) -> bytes:
    """Decode one base64 / data-URI image payload from an OpenAI content block."""
    if isinstance(raw_url, (bytes, bytearray)):
        if not raw_url:
            raise ValueError("Image payload bytes must be non-empty.")
        return bytes(raw_url)
    if not isinstance(raw_url, str) or not raw_url:
        raise ValueError("Image URL in content block must be a non-empty string.")
    if raw_url.startswith(("http://", "https://")):
        raise ValueError(
            "Remote HTTP(S) image URLs are not supported by /v1/chat/completions; "
            "pass a base64 data URL (data:image/png;base64,...)."
        )
    payload = raw_url
    if raw_url.startswith("data:"):
        if "," not in raw_url:
            raise ValueError("Malformed data URL in image_url block.")
        header, payload = raw_url.split(",", 1)
        if ";base64" not in header.lower():
            raise ValueError("Only base64-encoded data URLs are supported.")
    try:
        decoded = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 image payload in image_url: {exc}") from exc
    if not decoded:
        raise ValueError("Decoded image payload is empty.")
    return decoded


def _extract_image_raw_value(part: dict) -> tuple[bool, Any]:
    """Return ``(is_image_part, raw_value)`` for one OpenAI content part."""
    part_type = part.get("type")
    if part_type == "image_url" or "image_url" in part:
        image_url = part.get("image_url")
        if isinstance(image_url, dict):
            return True, image_url.get("url")
        return True, image_url
    if part_type == "image" or "image" in part:
        return True, part.get("image")
    return False, None


def _extract_and_normalize_messages(
    messages: list[dict],
) -> tuple[list[dict], list[dict], list[str], dict[str, bytes], list[list[str]]]:
    """Normalize incoming OpenAI messages for history matching and templating.

    Returns:
        Tuple of ``(canonical_messages, template_messages, all_image_hashes,
        blobs_by_hash, per_message_image_hashes)``. ``canonical_messages``
        replaces base64 image payloads with compact SHA-256 placeholders so
        stored chat histories stay small and prefix comparison is O(1) per
        image. ``template_messages`` carries parsed tool-call arguments and
        lightweight image markers suitable for HuggingFace chat templates.
    """
    canonical_messages: list[dict] = []
    template_messages: list[dict] = []
    all_image_hashes: list[str] = []
    blobs_by_hash: dict[str, bytes] = {}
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
                    raw_bytes = _decode_chat_image_payload(raw_value)
                    digest = hashlib.sha256(raw_bytes).hexdigest()
                    blobs_by_hash.setdefault(digest, raw_bytes)
                    msg_hashes.append(digest)
                    all_image_hashes.append(digest)
                    canonical_parts.append({"type": "image_hash", "sha256": digest})
                    template_parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": ""},
                        }
                    )
                elif part.get("type") == "text" or "text" in part:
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
        elif part_type == "text" or "text" in part:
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


def _extract_assistant_content_and_reasoning(
    message: dict,
) -> tuple[list[tuple[str, str]], Optional[str], bool]:
    """Extract normalized content tokens and reasoning from an assistant message.

    Recognizes both explicit ``reasoning_content`` fields and leading
    ``<think>...</think>`` wrappers that OpenAI clients (such as OSWorld's
    official ``QwenAgent``) prepend when echoing assistant history.

    Returns:
        ``(content_tokens, reasoning_text_or_none, had_think_wrapper)``.
    """
    tokens = _normalize_content_tokens(message.get("content"))
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        return tokens, reasoning, False
    if len(tokens) == 1 and tokens[0][0] == "text":
        match = _THINK_PREFIX_RE.match(tokens[0][1])
        if match is not None:
            inner_reasoning = match.group(1).strip()
            remainder = tokens[0][1][match.end() :]
            rem_tokens = [("text", remainder)] if remainder else []
            return rem_tokens, (inner_reasoning or None), True
    return tokens, (reasoning if reasoning else None), False


def _match_prefix(request_messages: list[dict], stored: list[dict]) -> Optional[int]:
    """Where the request stops matching the stored conversation.

    Returns the length of the matching prefix when ``request_messages``
    starts with ``stored``, else None. A message's content counts as
    matching when both sides carry none (None, missing, and "" all mean no
    content), and single/multi-part pure-text lists match equivalent strings.
    Multimodal images compare by their SHA-256 placeholder hash. Tool-call
    arguments compare by their parsed JSON; an assistant's reasoning_content
    counts as matching when the request omits it, sends an empty
    ``<think></think>`` shell, or embeds the matching reasoning inside a
    leading ``<think>...</think>`` block.
    """
    if len(request_messages) < len(stored):
        return None
    for request, saved in zip(request_messages, stored):
        if request.get("role") != saved.get("role"):
            return None
        if not _tool_calls_equal(request.get("tool_calls"), saved.get("tool_calls")):
            return None
        if request.get("role") == "assistant":
            req_tokens, req_reasoning, req_wrapped = (
                _extract_assistant_content_and_reasoning(request)
            )
            saved_tokens, saved_reasoning, _ = _extract_assistant_content_and_reasoning(
                saved
            )
            if req_tokens != saved_tokens:
                # Clients that wrap content with "<think>\n\n</think>\n\n" may
                # strip leading newlines from content before concatenating.
                if not (
                    req_wrapped
                    and len(req_tokens) == 1
                    and len(saved_tokens) == 1
                    and req_tokens[0][0] == "text"
                    and saved_tokens[0][0] == "text"
                    and req_tokens[0][1].lstrip("\n") == saved_tokens[0][1].lstrip("\n")
                ):
                    return None
            if req_reasoning and (
                not saved_reasoning or req_reasoning.strip() != saved_reasoning.strip()
            ):
                return None
        else:
            if _normalize_content_tokens(
                request.get("content")
            ) != _normalize_content_tokens(saved.get("content")):
                return None
    return len(stored)


def _tools_equal(request_tools: Any, stored_tools: Any) -> bool:
    """Whether a request's tool list matches the one the tokens were rendered
    under. No tools (None, missing, or an empty list) equals no tools."""
    request_none = request_tools is None or request_tools == []
    stored_none = stored_tools is None or stored_tools == []
    if request_none or stored_none:
        return request_none and stored_none
    return request_tools == stored_tools


def _tool_calls_equal(
    request_calls: Optional[list], stored_calls: Optional[list]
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
        try:
            if json.loads(request_fn.get("arguments") or "{}") != json.loads(
                saved_fn.get("arguments") or "{}"
            ):
                return False
        except (TypeError, ValueError):
            if request_fn.get("arguments") != saved_fn.get("arguments"):
                return False
    return True
