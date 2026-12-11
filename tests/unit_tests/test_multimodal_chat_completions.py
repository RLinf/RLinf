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

"""Unit tests for multimodal /v1/chat/completions and Qwen3.5 tokenization."""

from __future__ import annotations

import base64
import io
import json
import types
from typing import Any

import pytest
from PIL import Image

from rlinf.agents.tokenization.agentic_tokenizer import (
    AgenticTokenizer,
    Qwen35AgenticTokenizer,
    QwenAgenticTokenizer,
    agentic_tokenizer_tool_call_parser,
)
from rlinf.workers.rollout.session_server.chat_completions import (
    ChatCheckpoint,
    ChatCompletions,
    ChatConversation,
)
from rlinf.workers.rollout.session_server.turns import new_turn_record


def _make_png_bytes(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _png_data_url(raw: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


class _StubVisionTokenizer:
    """Minimal deterministic tokenizer supporting vision markers and chat templating."""

    VISION_START = "<|vision_start|>"
    IMAGE_PAD = "<|image_pad|>"
    VISION_END = "<|vision_end|>"
    VIDEO_PAD = "<|video_pad|>"
    IM_START = "<|im_start|>"
    IM_END = "<|im_end|>"
    ENDOFTEXT = "<|endoftext|>"

    def __init__(self) -> None:
        self._s2i: dict[str, int] = {
            self.IM_START: 1,
            self.IM_END: 2,
            self.ENDOFTEXT: 3,
            self.VISION_START: 10,
            self.IMAGE_PAD: 11,
            self.VISION_END: 12,
            self.VIDEO_PAD: 13,
            "\n": 14,
        }
        self._i2s: dict[int, str] = {v: k for k, v in self._s2i.items()}
        self._next_id = 100
        self.unk_token_id = 0
        self.eos_token_id = 2

    def _intern(self, piece: str) -> int:
        if piece not in self._s2i:
            self._s2i[piece] = self._next_id
            self._i2s[self._next_id] = piece
            self._next_id += 1
        return self._s2i[piece]

    def convert_tokens_to_ids(self, token: Any) -> Any:
        if isinstance(token, list):
            return [self._s2i.get(t, self.unk_token_id) for t in token]
        return self._s2i.get(token, self.unk_token_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        specials = (
            self.IM_START,
            self.IM_END,
            self.ENDOFTEXT,
            self.VISION_START,
            self.IMAGE_PAD,
            self.VISION_END,
            self.VIDEO_PAD,
            "\n",
        )
        ids: list[int] = []
        idx = 0
        while idx < len(text):
            matched = None
            for sp in specials:
                if text.startswith(sp, idx):
                    matched = sp
                    break
            if matched is not None:
                ids.append(self._s2i[matched])
                idx += len(matched)
            else:
                next_pos = len(text)
                for sp in specials:
                    pos = text.find(sp, idx)
                    if pos != -1 and pos < next_pos:
                        next_pos = pos
                chunk = text[idx:next_pos]
                for word in chunk.split(" "):
                    if word:
                        ids.append(self._intern(word))
                    ids.append(self._intern(" "))
                if ids and not chunk.endswith(" "):
                    ids.pop()
                idx = next_pos
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        special_ids = {1, 2, 3, 10, 11, 12, 13}
        parts = []
        for tid in ids:
            if skip_special_tokens and tid in special_ids:
                continue
            parts.append(self._i2s.get(tid, ""))
        return "".join(parts)

    def apply_chat_template(
        self,
        messages: list[dict],
        *,
        tools: Any = None,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        return_dict: bool = False,
        **kwargs: Any,
    ) -> list[int]:
        del tools, return_dict, kwargs
        assert tokenize is True
        rendered_parts: list[str] = []
        for msg in messages:
            role = msg["role"]
            content = msg.get("content")
            if isinstance(content, list):
                pieces: list[str] = []
                for item in content:
                    if "image_url" in item or item.get("type") == "image_url":
                        pieces.append(
                            f"{self.VISION_START}{self.IMAGE_PAD}{self.VISION_END}"
                        )
                    elif "text" in item:
                        pieces.append(str(item["text"]))
                body = "".join(pieces)
            else:
                body = str(content or "")
            rendered_parts.append(f"{self.IM_START}{role}\n{body}{self.IM_END}\n")
        if add_generation_prompt:
            rendered_parts.append(f"{self.IM_START}assistant\n")
        return self.encode("".join(rendered_parts))


class _StubVisionProcessor:
    """Minimal processor exposing ``image_processor`` pixel policy for header sizing."""

    def __init__(self, patch_size: int = 16, merge_size: int = 2) -> None:
        self.tokenizer = _StubVisionTokenizer()
        self.image_processor = types.SimpleNamespace(
            patch_size=patch_size,
            merge_size=merge_size,
            size={"shortest_edge": 56 * 56, "longest_edge": 16 * 16 * 4 * 12800},
        )


def _make_multimodal_chat() -> tuple[ChatCompletions, _StubVisionProcessor]:
    proc = _StubVisionProcessor(patch_size=16, merge_size=2)
    agentic = QwenAgenticTokenizer.__new__(QwenAgenticTokenizer)
    agentic.tokenizer = proc.tokenizer
    agentic.chat_template_kwargs = {}
    agentic.reasoning_start_token_id = None
    agentic.reasoning_end_token_id = None
    chat = ChatCompletions(agentic, "qwen3.5-stub", processor=proc)
    return chat, proc


# ---------------------------------------------------------------------------
# Group 1: AgenticTokenizer qwen35 & stop_token_ids
# ---------------------------------------------------------------------------


def test_qwen35_agentic_tokenizer_registry_and_stop_ids() -> None:
    tok = _StubVisionTokenizer()
    assert agentic_tokenizer_tool_call_parser("qwen35") == "qwen3_coder"
    agentic = Qwen35AgenticTokenizer.__new__(Qwen35AgenticTokenizer)
    agentic.tokenizer = tok
    agentic.chat_template_kwargs = {}
    agentic.reasoning_start_token_id = None
    agentic.reasoning_end_token_id = None
    assert agentic.stop_token_ids() == [2, 3]
    base = AgenticTokenizer(tok)
    assert base.stop_token_ids() == []


# ---------------------------------------------------------------------------
# Group 2: Multimodal ChatCompletions expansion, TITO, folding & rollback
# ---------------------------------------------------------------------------


def test_multimodal_chat_three_turns_tito_and_folding_segment_split() -> None:
    chat, proc = _make_multimodal_chat()
    tok = proc.tokenizer

    img1 = _make_png_bytes(64, 64, (255, 0, 0))  # 2x2 = 4 image_pad tokens
    img2 = _make_png_bytes(96, 64, (0, 255, 0))  # 3x2 = 6 image_pad tokens
    img3 = _make_png_bytes(64, 96, (0, 0, 255))  # 2x3 = 6 image_pad tokens
    img4 = _make_png_bytes(128, 64, (255, 255, 0))  # 4x2 = 8 image_pad tokens

    # Turn 1: initial multimodal user message
    msg_turn1 = [
        {"role": "system", "content": [{"type": "text", "text": "sys"}]},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": _png_data_url(img1)}},
                {"type": "text", "text": "task"},
            ],
        },
    ]
    r1 = chat.render(None, [], msg_turn1, tools=None)
    assert r1.rollback is False
    assert r1.image_bytes == [img1]
    assert r1.image_spans is not None and len(r1.image_spans) == 1
    s1, e1 = r1.image_spans[0]
    assert e1 - s1 == 4
    assert r1.input_ids[s1:e1] == [tok.IMAGE_PAD and 11] * 4
    assert r1.input_ids[s1 - 1] == 10 and r1.input_ids[e1] == 12
    # Stored canonical messages must not keep raw base64 payloads.
    assert "base64" not in json.dumps(r1.messages)

    out1 = tok.encode("Action: click1") + [tok.eos_token_id]
    turn1_rec = new_turn_record(
        r1.input_ids,
        None,
        None,
        None,
        image_hashes=r1.image_hashes,
        image_spans=r1.image_spans,
    )
    turn1_rec.output_len = len(out1)
    conv1 = ChatConversation(
        messages=[*r1.messages, {"role": "assistant", "content": "Action: click1"}],
        tools=None,
        checkpoint=ChatCheckpoint(
            messages=[],
            last_input=None,
            last_output=None,
            tools=None,
            last_image_hashes=None,
            last_image_spans=None,
        ),
        image_hashes=r1.image_hashes,
        image_spans=r1.image_spans,
    )

    # Turn 2: official QwenAgent wraps assistant content as list[{"type":"text"}]
    # with empty <think>\n\n</think>\n\n prefix and appends <tool_response> image.
    msg_turn2 = [
        *msg_turn1,
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "<think>\n\n</think>\n\nAction: click1"}
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "<tool_response>\n"},
                {"type": "image_url", "image_url": {"url": _png_data_url(img2)}},
                {"type": "text", "text": "\n</tool_response>"},
            ],
        },
    ]
    r2 = chat.render(conv1, r1.input_ids + out1, msg_turn2, tools=None)
    assert r2.rollback is False
    assert r2.input_ids[: len(r1.input_ids) + len(out1)] == r1.input_ids + out1
    assert r2.image_bytes == [img1, img2]
    assert r2.image_spans is not None and len(r2.image_spans) == 2
    assert r2.image_spans[0] == r1.image_spans[0]
    s2, e2 = r2.image_spans[1]
    assert e2 - s2 == 6
    assert r2.input_ids[s2:e2] == [11] * 6
    assert r2.input_ids[s2 - 1] == 10 and r2.input_ids[e2] == 12
    turn2_rec = new_turn_record(
        r2.input_ids,
        r1.input_ids,
        out1,
        None,
        image_hashes=r2.image_hashes,
        image_spans=r2.image_spans,
        previous_image_hashes=r1.image_hashes,
        previous_image_spans=r1.image_spans,
    )
    assert turn2_rec.continues_prev is None  # not classified as rewrite
    assert turn2_rec.lcp >= len(r1.input_ids) + len(out1)

    out2 = tok.encode("Action: click2") + [tok.eos_token_id]
    conv2 = ChatConversation(
        messages=[*r2.messages, {"role": "assistant", "content": "Action: click2"}],
        tools=None,
        checkpoint=ChatCheckpoint(
            messages=list(conv1.messages),
            last_input=list(r1.input_ids),
            last_output=list(out1),
            tools=None,
            last_image_hashes=list(r1.image_hashes or []),
            last_image_spans=[list(sp) for sp in (r1.image_spans or [])],
        ),
        image_hashes=r2.image_hashes,
        image_spans=r2.image_spans,
    )

    # Turn 3: continues Turn 2 across 3rd turn with merged reasoning text
    msg_turn3 = [
        *msg_turn2,
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "<think>\n\n</think>\n\nAction: click2"}
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "<tool_response>\n"},
                {"type": "image_url", "image_url": {"url": _png_data_url(img3)}},
                {"type": "text", "text": "\n</tool_response>"},
            ],
        },
    ]
    r3 = chat.render(conv2, r2.input_ids + out2, msg_turn3, tools=None)
    assert r3.input_ids[: len(r2.input_ids) + len(out2)] == r2.input_ids + out2
    assert r3.image_bytes == [img1, img2, img3]
    assert len(r3.image_spans or []) == 3
    assert r3.image_spans[:2] == r2.image_spans
    s3, e3 = r3.image_spans[2]
    assert e3 - s3 == 6 and r3.input_ids[s3:e3] == [11] * 6

    out3 = tok.encode("Action: click3") + [tok.eos_token_id]
    conv3 = ChatConversation(
        messages=[*r3.messages, {"role": "assistant", "content": "Action: click3"}],
        tools=None,
        checkpoint=None,
        image_hashes=r3.image_hashes,
        image_spans=r3.image_spans,
    )

    # Turn 4: 20/10 folding collapses img1 -> forces full re-render and segment split
    msg_turn4_folded = [
        {"role": "system", "content": [{"type": "text", "text": "sys"}]},
        {"role": "user", "content": [{"type": "text", "text": "task"}]},
        msg_turn2[2],
        msg_turn2[3],
        msg_turn3[4],
        msg_turn3[5],
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "<think>\n\n</think>\n\nAction: click3"}
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "<tool_response>\n"},
                {"type": "image_url", "image_url": {"url": _png_data_url(img4)}},
                {"type": "text", "text": "\n</tool_response>"},
            ],
        },
    ]
    r4 = chat.render(conv3, r3.input_ids + out3, msg_turn4_folded, tools=None)
    assert r4.image_bytes == [img2, img3, img4]
    assert [e - s for s, e in (r4.image_spans or [])] == [6, 6, 8]
    turn4_rec = new_turn_record(
        r4.input_ids,
        r3.input_ids,
        out3,
        None,
        image_hashes=r4.image_hashes,
        image_spans=r4.image_spans,
        previous_image_hashes=r3.image_hashes,
        previous_image_spans=r3.image_spans,
    )
    assert turn4_rec.continues_prev is False


def test_multimodal_chat_rollback_restores_image_spans() -> None:
    chat, proc = _make_multimodal_chat()
    tok = proc.tokenizer
    img1 = _make_png_bytes(64, 64, (10, 20, 30))
    img2 = _make_png_bytes(96, 64, (40, 50, 60))

    msg1 = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": _png_data_url(img1)}},
                {"type": "text", "text": "go"},
            ],
        }
    ]
    r1 = chat.render(None, [], msg1, tools=None)
    out1 = tok.encode("step1") + [tok.eos_token_id]
    conv1 = ChatConversation(
        messages=[*r1.messages, {"role": "assistant", "content": "step1"}],
        tools=None,
        checkpoint=ChatCheckpoint([], None, None, None, None, None),
        image_hashes=r1.image_hashes,
        image_spans=r1.image_spans,
    )

    msg2 = [
        *msg1,
        {"role": "assistant", "content": "step1"},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": _png_data_url(img2)}}
            ],
        },
    ]
    r2 = chat.render(conv1, r1.input_ids + out1, msg2, tools=None)
    out2 = tok.encode("bad_step2") + [tok.eos_token_id]
    conv2 = ChatConversation(
        messages=[*r2.messages, {"role": "assistant", "content": "bad_step2"}],
        tools=None,
        checkpoint=ChatCheckpoint(
            messages=list(conv1.messages),
            last_input=list(r1.input_ids),
            last_output=list(out1),
            tools=None,
            last_image_hashes=list(r1.image_hashes or []),
            last_image_spans=[list(sp) for sp in (r1.image_spans or [])],
        ),
        image_hashes=r2.image_hashes,
        image_spans=r2.image_spans,
    )

    # Retrying msg2 must roll back turn 2 and reproduce r2's exact tokens & spans.
    r2_retry = chat.render(conv2, r2.input_ids + out2, msg2, tools=None)
    assert r2_retry.rollback is True
    assert r2_retry.input_ids == r2.input_ids
    assert r2_retry.image_hashes == r2.image_hashes
    assert r2_retry.image_spans == r2.image_spans


def test_multimodal_chat_rejects_literal_visual_tokens_and_bad_urls() -> None:
    chat, _ = _make_multimodal_chat()
    img1 = _make_png_bytes(64, 64, (1, 2, 3))

    with pytest.raises(ValueError, match="Literal visual special token"):
        chat.render(
            None,
            [],
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": _png_data_url(img1)},
                        },
                        {"type": "text", "text": "spoof <|image_pad|> text"},
                    ],
                }
            ],
            tools=None,
        )

    with pytest.raises(ValueError, match="Remote HTTP"):
        chat.render(
            None,
            [],
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/a.png"},
                        }
                    ],
                }
            ],
            tools=None,
        )

    # Without a processor, multimodal messages fail fast with ValueError.
    no_proc_chat = ChatCompletions(chat._tokenizer, "text-only", processor=None)
    with pytest.raises(ValueError, match="multimodal processor"):
        no_proc_chat.render(
            None,
            [],
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": _png_data_url(img1)}}
                    ],
                }
            ],
            tools=None,
        )
