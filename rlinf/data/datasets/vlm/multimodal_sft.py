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

"""General-purpose multimodal SFT dataset for Qwen-VL / Qwen3.8 models.

Supports single-turn and multi-turn multimodal conversations stored in JSON,
JSONL, or Parquet files across OpenAI ``messages``, ShareGPT ``conversations``,
and simple QA schemas.
"""

from __future__ import annotations

import ast
import base64
import os
import re
from io import BytesIO
from typing import Any, Optional, Union

import numpy as np
import torch
from omegaconf import DictConfig
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer

from rlinf.data.datasets.common.item import SftDatasetItem
from rlinf.data.datasets.vlm.base import VLMBaseDataset
from rlinf.data.datasets.vlm.registry import VLMDatasetRegistry
from rlinf.utils.logging import get_logger

logger = get_logger()

_SHAREGPT_ROLE_MAP = {
    "system": "system",
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "observation": "tool",
    "tool": "tool",
}
_IMAGE_BEARING_ROLES = ("user", "tool")
_INLINE_IMAGE_KEYS = ("image", "image_url", "bytes", "path", "url")
_MASK_PROBE_SENTINELS = (
    "__RLINF_ASST_PROBE_ALPHA_918273__",
    "++QXZW_ASST_PROBE_BETA_645312++",
)


def _is_nonempty_image_value(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, (str, bytes, bytearray, memoryview)):
        return len(val) > 0
    return True


def _extract_inline_image(item: dict[str, Any]) -> Any:
    """Return the inline image payload from an image content block, or None."""
    for key in _INLINE_IMAGE_KEYS:
        val = item.get(key)
        if _is_nonempty_image_value(val):
            return val
    return None


def _extract_image_entries(value: Any) -> list[Any]:
    """Flatten nested image containers while preserving numeric RGB arrays."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        out: list[Any] = []
        for item in value:
            out.extend(_extract_image_entries(item))
        return out
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            return _extract_image_entries(value.tolist())
        return [value]
    return [value]


def _is_image_block(item: Any) -> bool:
    """Return True if a multimodal content block represents an image entry."""
    return isinstance(item, dict) and (
        item.get("type") in ("image", "image_url")
        or _is_nonempty_image_value(item.get("image"))
        or _is_nonempty_image_value(item.get("image_url"))
    )


def _resolve_image_path(
    path: str,
    data_root: Optional[str],
    record_dir: Optional[str],
) -> str:
    """Resolve an image path against ``data_root`` or the record file's dir."""
    if os.path.isabs(path):
        return path
    for base in (data_root, record_dir):
        if base:
            candidate = os.path.join(base, path)
            if os.path.isfile(candidate):
                return candidate
    return path


def _load_pil_image(
    image: Any,
    *,
    data_root: Optional[str] = None,
    record_dir: Optional[str] = None,
) -> Image.Image:
    """Convert PIL Image, bytes, data URI, Parquet dict, ndarray, or path to RGB PIL."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (bytes, bytearray, memoryview)):
        with Image.open(BytesIO(bytes(image))) as img:
            return img.convert("RGB")
    if isinstance(image, dict):
        for key in ("bytes", "path", "url"):
            val = image.get(key)
            if _is_nonempty_image_value(val):
                return _load_pil_image(val, data_root=data_root, record_dir=record_dir)
    if isinstance(image, str):
        if image.startswith("data:") and ";base64," in image:
            raw_bytes = base64.b64decode(image.split(";base64,", 1)[1])
            with Image.open(BytesIO(raw_bytes)) as img:
                return img.convert("RGB")
        resolved = _resolve_image_path(image, data_root, record_dir)
        if not os.path.isfile(resolved):
            raise FileNotFoundError(
                f"Multimodal SFT image file not found: {image!r} "
                f"(resolved: {resolved!r}, data_root={data_root!r})"
            )
        with Image.open(resolved) as img:
            return img.convert("RGB")
    if isinstance(image, np.ndarray):
        arr = image
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating):
                scale = 255.0 if arr.size > 0 and float(arr.max()) <= 1.0 else 1.0
                arr = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")
    raise ValueError(
        f"Unsupported image type {type(image).__name__} in MultimodalSFTDataset."
    )


def _split_text_with_image_placeholders(
    text: str,
    image_queue: list[Image.Image],
    *,
    prepend_remaining_if_no_placeholder: bool = False,
) -> list[dict[str, Any]]:
    """Build HF multimodal content blocks from text with optional ``<image>`` tags."""
    parts = re.split(r"<image>", text)
    content: list[dict[str, Any]] = []
    if len(parts) == 1:
        if prepend_remaining_if_no_placeholder:
            while image_queue:
                content.append({"type": "image", "image": image_queue.pop(0)})
        if text or not content:
            content.append({"type": "text", "text": text})
        return content

    for idx, part in enumerate(parts):
        if part:
            content.append({"type": "text", "text": part})
        if idx < len(parts) - 1:
            if not image_queue:
                raise ValueError(
                    "Found more <image> placeholders than provided images in record."
                )
            content.append({"type": "image", "image": image_queue.pop(0)})
    return content


def _extract_thinking_from_text(text: str) -> tuple[str, Optional[str]]:
    """Split leading ``<think>...</think>`` into ``(content, reasoning_content)``."""
    match = re.match(
        r"^\s*<think>(.*?)</think>\s*(.*)$",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if match:
        return match.group(2), match.group(1).strip()
    return text, None


def _extract_text_from_content(content: Any) -> str:
    """Extract concatenated text from string or block-list message content."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple, np.ndarray)):
        return "".join(
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("text") is not None
        )
    return str(content)


def _format_assistant_message(
    msg: dict[str, Any],
    reasoning_key: str,
    *,
    supports_reasoning_field: bool,
) -> dict[str, Any]:
    """Normalize an assistant turn into block-list content + optional reasoning."""
    norm_msg: dict[str, Any] = {
        k: v
        for k, v in msg.items()
        if k not in ("content", reasoning_key, "reasoning_content")
    }
    norm_msg["role"] = "assistant"
    raw_text = _extract_text_from_content(msg.get("content"))
    stripped_text, inline_reasoning = _extract_thinking_from_text(raw_text)
    raw_reasoning = msg.get(reasoning_key)
    reasoning = (
        str(raw_reasoning).strip()
        if raw_reasoning is not None and str(raw_reasoning).strip()
        else None
    )
    if supports_reasoning_field:
        if reasoning is None and inline_reasoning:
            reasoning = inline_reasoning
        text = stripped_text if inline_reasoning is not None else raw_text
        norm_msg["content"] = [{"type": "text", "text": text}]
        if reasoning is not None:
            norm_msg["reasoning_content"] = reasoning
        return norm_msg

    # Template does not render ``reasoning_content``: preserve <think> inline
    # without duplicating an existing leading <think> block.
    if reasoning is not None:
        base_text = stripped_text if inline_reasoning is not None else raw_text
        think_prefix = f"<think>\n{reasoning}\n</think>"
        text = f"{think_prefix}\n{base_text}" if base_text else think_prefix
    else:
        text = raw_text
    norm_msg["content"] = [{"type": "text", "text": text}]
    return norm_msg


def _extract_token_ids(val: Any) -> list[int]:
    if isinstance(val, dict) or hasattr(val, "keys"):
        val = val["input_ids"]
    return [int(x) for x in torch.as_tensor(val).reshape(-1).tolist()]


def _longest_common_prefix_len(a: list[int], b: list[int]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def _longest_common_suffix_len(
    a: list[int], b: list[int], start_a: int, start_b: int
) -> int:
    limit = min(len(a) - start_a, len(b) - start_b)
    k = 0
    while k < limit and a[len(a) - 1 - k] == b[len(b) - 1 - k]:
        k += 1
    return k


def _align_pre_expansion_mask(
    raw_ids: list[int],
    raw_mask: list[bool],
    full_ids: list[int],
    pad_token_ids: set[int],
) -> Optional[torch.Tensor]:
    """Map a pre-expansion boolean mask onto post-expansion ``full_ids``.

    VLM processors expand each image/video placeholder token in ``raw_ids`` into
    one or more identical placeholder tokens in ``full_ids``. Walking both
    sequences in lockstep preserves exact multi-turn alignment.
    """
    if len(raw_ids) != len(raw_mask):
        return None
    if raw_ids == full_ids:
        return torch.tensor(raw_mask, dtype=torch.bool)
    n_raw, n_full = len(raw_ids), len(full_ids)
    if n_full < n_raw:
        return None
    aligned = [False] * n_full
    i = j = 0
    while i < n_raw and j < n_full:
        tok = raw_ids[i]
        if full_ids[j] != tok:
            return None
        if tok in pad_token_ids:
            r_end = i + 1
            while r_end < n_raw and raw_ids[r_end] == tok:
                r_end += 1
            f_end = j + 1
            while f_end < n_full and full_ids[f_end] == tok:
                f_end += 1
            if (f_end - j) < (r_end - i):
                return None
            # Vision placeholder tokens are never supervised assistant tokens.
            i, j = r_end, f_end
        else:
            aligned[j] = bool(raw_mask[i])
            i += 1
            j += 1
    if i != n_raw or j != n_full:
        return None
    return torch.tensor(aligned, dtype=torch.bool)


def _resolve_template_str(template: Any) -> Optional[str]:
    if isinstance(template, str) and template:
        return template
    if isinstance(template, dict):
        default = template.get("default")
        if isinstance(default, str) and default:
            return default
        for val in template.values():
            if isinstance(val, str) and val:
                return val
    return None


@VLMDatasetRegistry.register("multimodal_sft")
class MultimodalSFTDataset(VLMBaseDataset):
    """Multimodal SFT dataset supporting OpenAI messages, ShareGPT, and QA."""

    def __init__(
        self,
        data_paths: Union[list[str], str],
        config: DictConfig,
        tokenizer: AutoTokenizer,
        eval_dataset: bool = False,
    ) -> None:
        self.messages_key = config.data.get("messages_key", "messages")
        self.conversations_key = config.data.get("conversations_key", "conversations")
        self.response_key = config.data.get("response_key", "response")
        self.reasoning_key = config.data.get("reasoning_key", "reasoning_content")
        self.data_root = config.data.get("data_root", None)
        self.enable_thinking = config.data.get("enable_thinking", None)
        self.reasoning_effort = config.data.get("reasoning_effort", None)
        raw_eval_mode = config.actor.get("eval_mode", None)
        self.eval_mode = (
            "generate" if raw_eval_mode is None else str(raw_eval_mode)
        ).lower()
        raw_trust = config.actor.model.get("trust_remote_code", None)
        self.trust_remote_code = True if raw_trust is None else bool(raw_trust)
        super().__init__(data_paths, config, tokenizer, eval_dataset)

    def __getitem__(self, idx: int) -> SftDatasetItem:
        path, fmt, key = self._indices[idx]
        record_dir = os.path.dirname(path) if path else None
        raw = (
            self._load_single_lazy(path, fmt, key)
            if self.lazy_loading
            else self._records[idx]
        )
        return self._process_raw_record(raw, idx, record_dir=record_dir)

    def _get_processor(self):
        if self._processor is None:
            self._processor = AutoProcessor.from_pretrained(
                self.cfg.actor.model.model_path,
                trust_remote_code=self.trust_remote_code,
            )
        return self._processor

    def _chat_template_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if self.enable_thinking is not None:
            kwargs["enable_thinking"] = bool(self.enable_thinking)
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = str(self.reasoning_effort)
        return kwargs

    def _resolve_chat_template(self) -> Optional[str]:
        processor = self._get_processor()
        for source in (
            processor,
            getattr(processor, "tokenizer", None),
            self.tokenizer,
        ):
            if source is None:
                continue
            tmpl = _resolve_template_str(getattr(source, "chat_template", None))
            if tmpl is not None:
                return tmpl
        return None

    def _template_supports_reasoning_content(self) -> bool:
        tmpl = self._resolve_chat_template()
        return tmpl is not None and "reasoning_content" in tmpl

    def _collect_special_token_ids(
        self, token_strs: list[str], extra_ids: list[Any]
    ) -> set[int]:
        processor = self._get_processor()
        tokenizer = getattr(processor, "tokenizer", None) or self.tokenizer
        ids: set[int] = {val for val in extra_ids if isinstance(val, int) and val >= 0}
        unk_id = getattr(tokenizer, "unk_token_id", None)
        for tok in token_strs:
            tid = tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                ids.add(tid)
        return ids

    def _vision_pad_token_ids(self) -> set[int]:
        processor = self._get_processor()
        token_strs = ["<|image_pad|>", "<|video_pad|>"]
        for attr in ("image_token", "video_token"):
            val = getattr(processor, attr, None)
            if isinstance(val, str) and val and val not in token_strs:
                token_strs.append(val)
        return self._collect_special_token_ids(
            token_strs,
            [
                getattr(processor, "image_token_id", None),
                getattr(processor, "video_token_id", None),
            ],
        )

    def _turn_stop_token_ids(self) -> set[int]:
        processor = self._get_processor()
        tokenizer = getattr(processor, "tokenizer", None) or self.tokenizer
        return self._collect_special_token_ids(
            ["<|im_end|>", "<|eot_id|>", "<end_of_turn>"],
            [getattr(tokenizer, "eos_token_id", None), self.eos_id],
        )

    def _collect_top_level_images(
        self, raw: dict[str, Any], record_dir: Optional[str]
    ) -> list[Image.Image]:
        keys_to_check = list(self.image_keys) or ["images", "image"]
        raw_images: list[Any] = []
        for key in keys_to_check:
            if key in raw and raw[key] is not None:
                raw_images.extend(_extract_image_entries(raw[key]))
        return [
            _load_pil_image(img, data_root=self.data_root, record_dir=record_dir)
            for img in raw_images
            if img is not None
        ]

    def _raw_to_messages(self, raw: dict[str, Any]) -> list[dict[str, Any]]:
        """Convert OpenAI messages, ShareGPT conversations, or QA into raw message dicts."""
        if self.messages_key in raw and raw[self.messages_key] is not None:
            raw_msgs = raw[self.messages_key]
            if isinstance(raw_msgs, np.ndarray):
                raw_msgs = raw_msgs.tolist()
            return [dict(m) for m in raw_msgs]

        if self.conversations_key in raw and raw[self.conversations_key] is not None:
            convs = raw[self.conversations_key]
            if isinstance(convs, np.ndarray):
                convs = convs.tolist()
            converted: list[dict[str, Any]] = []
            for turn in convs:
                raw_role = str(turn.get("from") or turn.get("role") or "").lower()
                role = _SHAREGPT_ROLE_MAP.get(raw_role, raw_role)
                val = turn.get("value")
                if val is None:
                    val = turn.get("content")
                msg: dict[str, Any] = {
                    "role": role,
                    "content": (
                        ""
                        if val is None
                        else (
                            val
                            if isinstance(val, (list, tuple, np.ndarray))
                            else str(val)
                        )
                    ),
                }
                if turn.get(self.reasoning_key) is not None:
                    msg[self.reasoning_key] = turn[self.reasoning_key]
                converted.append(msg)
            return converted

        prompt_text = raw.get(self.prompt_key)
        if prompt_text is None:
            prompt_text = raw.get("prompt")
        if prompt_text is None:
            prompt_text = raw.get("question")
        if prompt_text is None:
            raise KeyError(
                f"Record missing {self.messages_key!r}, {self.conversations_key!r}, "
                f"and {self.prompt_key!r}."
            )
        prompt_str = str(prompt_text)

        choices = raw.get(self.choice_key) if self.choice_key else None
        if choices is not None:
            if isinstance(choices, str):
                try:
                    choices = ast.literal_eval(choices)
                except (ValueError, SyntaxError):
                    choices = [choices]
            if isinstance(choices, np.ndarray):
                choices = choices.tolist()
            if isinstance(choices, (list, tuple)) and choices:
                prompt_str = f"{prompt_str}\nChoices:\n" + "\n".join(
                    f"{chr(65 + i)}. {c}" for i, c in enumerate(choices)
                )

        response = raw.get(self.response_key)
        if response is None and self.answer_key:
            response = raw.get(self.answer_key)
        if response is None:
            response = raw.get("answer")
        if response is None:
            response = raw.get("response")
        if response is None:
            raise KeyError(
                f"Record missing target response ({self.response_key!r} / {self.answer_key!r})."
            )
        if (
            isinstance(choices, (list, tuple))
            and isinstance(response, (int, np.integer))
            and not isinstance(response, bool)
            and 0 <= int(response) < len(choices)
        ):
            response_str = f"{chr(65 + int(response))}. {choices[int(response)]}"
        else:
            response_str = str(response)

        asst_msg: dict[str, Any] = {"role": "assistant", "content": response_str}
        if raw.get(self.reasoning_key) is not None:
            asst_msg[self.reasoning_key] = raw[self.reasoning_key]
        return [{"role": "user", "content": prompt_str}, asst_msg]

    def _normalize_messages(
        self,
        raw: dict[str, Any],
        record_dir: Optional[str],
        *,
        supports_reasoning_field: bool,
    ) -> tuple[list[dict[str, Any]], list[Image.Image]]:
        """Normalize any supported record schema into block-list messages + PIL images."""
        raw_msgs = self._raw_to_messages(raw)

        # Inspect once whether inline images satisfy all slots or top-level images are needed.
        has_inline_slot = False
        needs_top_level_queue = False
        for msg in raw_msgs:
            if str(msg.get("role", "")).lower() not in _IMAGE_BEARING_ROLES:
                continue
            content = msg.get("content")
            if isinstance(content, str) and "<image>" in content:
                has_inline_slot = True
                needs_top_level_queue = True
            elif isinstance(content, (list, tuple, np.ndarray)):
                for item in content:
                    if _is_image_block(item):
                        has_inline_slot = True
                        if _extract_inline_image(item) is None:
                            needs_top_level_queue = True
                    elif (
                        isinstance(item, dict)
                        and item.get("text") is not None
                        and "<image>" in str(item["text"])
                    ):
                        has_inline_slot = True
                        needs_top_level_queue = True

        image_queue = (
            self._collect_top_level_images(raw, record_dir)
            if needs_top_level_queue or not has_inline_slot
            else []
        )

        ordered_images: list[Image.Image] = []
        messages: list[dict[str, Any]] = []
        first_user_seen = False

        for msg in raw_msgs:
            role = str(msg.get("role", "")).lower()
            if role == "assistant":
                messages.append(
                    _format_assistant_message(
                        msg,
                        self.reasoning_key,
                        supports_reasoning_field=supports_reasoning_field,
                    )
                )
                continue

            norm_msg: dict[str, Any] = {k: v for k, v in msg.items() if k != "content"}
            norm_msg["role"] = role
            content = msg.get("content")

            if role not in _IMAGE_BEARING_ROLES:
                norm_msg["content"] = [
                    {"type": "text", "text": _extract_text_from_content(content)}
                ]
                messages.append(norm_msg)
                continue

            prepend = (
                role == "user"
                and not first_user_seen
                and not has_inline_slot
                and bool(image_queue)
            )
            if role == "user":
                first_user_seen = True

            blocks: list[dict[str, Any]] = []
            if isinstance(content, (list, tuple, np.ndarray)):
                if prepend:
                    while image_queue:
                        pil_img = image_queue.pop(0)
                        ordered_images.append(pil_img)
                        blocks.append({"type": "image", "image": pil_img})
                for item in content:
                    if _is_image_block(item):
                        raw_img = _extract_inline_image(item)
                        if raw_img is None:
                            if not image_queue:
                                raise ValueError(
                                    "Image content item has no inline image and no remaining top-level images."
                                )
                            pil_img = image_queue.pop(0)
                        else:
                            pil_img = _load_pil_image(
                                raw_img,
                                data_root=self.data_root,
                                record_dir=record_dir,
                            )
                        ordered_images.append(pil_img)
                        blocks.append({"type": "image", "image": pil_img})
                    elif isinstance(item, dict) and item.get("text") is not None:
                        split_blocks = _split_text_with_image_placeholders(
                            str(item["text"]), image_queue
                        )
                        for b in split_blocks:
                            if b.get("type") == "image":
                                ordered_images.append(b["image"])
                        blocks.extend(split_blocks)
                    elif item is not None:
                        blocks.append(item)
            else:
                text = "" if content is None else str(content)
                blocks = _split_text_with_image_placeholders(
                    text,
                    image_queue,
                    prepend_remaining_if_no_placeholder=prepend,
                )
                for b in blocks:
                    if b.get("type") == "image":
                        ordered_images.append(b["image"])

            norm_msg["content"] = blocks or [{"type": "text", "text": ""}]
            messages.append(norm_msg)

        if image_queue:
            raise ValueError(
                f"Found {len(image_queue)} unconsumed top-level image(s) with no "
                "matching <image> placeholder or user/tool image slot."
            )

        if self.system_prompt and (not messages or messages[0].get("role") != "system"):
            messages.insert(
                0,
                {
                    "role": "system",
                    "content": [{"type": "text", "text": self.system_prompt}],
                },
            )

        return messages, ordered_images

    def _encode_messages(
        self,
        messages: list[dict[str, Any]],
        images: list[Image.Image],
        *,
        add_generation_prompt: bool,
    ) -> dict[str, Any]:
        processor = self._get_processor()
        template_kwargs = self._chat_template_kwargs()
        try:
            out = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
                return_dict=True,
                return_tensors="pt",
                **template_kwargs,
            )
            if (isinstance(out, dict) or hasattr(out, "keys")) and (
                not images or "pixel_values" in out or "pixel_values_videos" in out
            ):
                return dict(out)
        except TypeError as exc:
            logger.debug("Falling back to two-step processor encoding: %s", exc)

        rendered = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **template_kwargs,
        )
        proc_kwargs: dict[str, Any] = {
            "text": [rendered],
            "return_tensors": "pt",
            "padding": True,
            "add_special_tokens": False,
        }
        if images:
            proc_kwargs["images"] = images
        try:
            return dict(processor(**proc_kwargs))
        except TypeError:
            proc_kwargs.pop("add_special_tokens", None)
            return dict(processor(**proc_kwargs))

    def _compute_label_mask(
        self,
        messages: list[dict[str, Any]],
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact post-expansion assistant label mask via tokenizer alignment.

        ``ProcessorMixin.apply_chat_template(..., return_assistant_tokens_mask=True)``
        in ``transformers`` misaligns offsets when ``<|image_pad|>`` expands.
        Computing the mask on the text tokenizer preserves one placeholder per
        image and maps cleanly onto post-expansion ``input_ids`` in lockstep.
        """
        asst_indices = [
            i for i, msg in enumerate(messages) if msg.get("role") == "assistant"
        ]
        if not asst_indices:
            return torch.ones_like(input_ids, dtype=torch.bool)

        processor = self._get_processor()
        tokenizer = getattr(processor, "tokenizer", None) or self.tokenizer
        template_kwargs = self._chat_template_kwargs()
        tmpl = self._resolve_chat_template()
        if tmpl is not None:
            template_kwargs["chat_template"] = tmpl

        def _tokenize(msgs: list[dict[str, Any]]) -> list[int]:
            return _extract_token_ids(
                tokenizer.apply_chat_template(
                    msgs,
                    tokenize=True,
                    add_generation_prompt=False,
                    return_dict=False,
                    **template_kwargs,
                )
            )

        raw_ids: Optional[list[int]] = None
        raw_asst: Optional[list[bool]] = None

        try:
            tok_out = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
                return_dict=True,
                return_assistant_tokens_mask=True,
                **template_kwargs,
            )
            if isinstance(tok_out, dict) or hasattr(tok_out, "keys"):
                if tok_out.get("input_ids") is not None:
                    raw_ids = _extract_token_ids(tok_out["input_ids"])
                mask_val = tok_out.get("assistant_masks")
                if mask_val is not None:
                    cand = [
                        bool(x) for x in torch.as_tensor(mask_val).reshape(-1).tolist()
                    ]
                    if raw_ids is not None and len(cand) == len(raw_ids) and any(cand):
                        raw_asst = cand
        except (TypeError, ValueError):
            raw_ids = None
            raw_asst = None

        if raw_ids is None:
            raw_ids = _tokenize(messages)

        if raw_asst is None:
            # Template omits {% generation %} tags (e.g., Qwen2.5-VL / Qwen3-VL /
            # Qwen3.5). Probe each assistant turn inside the FULL conversation so
            # last_query_index and thinking-template conditionals stay identical.
            raw_asst = [False] * len(raw_ids)
            stop_ids = self._turn_stop_token_ids()
            probe_with_reasoning = (
                self._template_supports_reasoning_content()
                and self.enable_thinking is not False
            )
            for idx in asst_indices:
                probes: list[list[int]] = []
                for probe_i, sentinel in enumerate(_MASK_PROBE_SENTINELS):
                    probe_msgs = list(messages)
                    probe_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": [{"type": "text", "text": sentinel}],
                    }
                    if probe_with_reasoning and probe_i == 0:
                        probe_msg["reasoning_content"] = sentinel
                    probe_msgs[idx] = probe_msg
                    probes.append(_tokenize(probe_msgs))
                prefix = min(_longest_common_prefix_len(raw_ids, p) for p in probes)
                suffix = min(
                    _longest_common_suffix_len(raw_ids, p, prefix, prefix)
                    for p in probes
                )
                end = len(raw_ids) - suffix
                if end < len(raw_ids) and raw_ids[end] in stop_ids:
                    end += 1
                for pos in range(prefix, end):
                    raw_asst[pos] = True

        aligned_asst = _align_pre_expansion_mask(
            raw_ids,
            raw_asst,
            [int(x) for x in input_ids.tolist()],
            self._vision_pad_token_ids(),
        )
        if aligned_asst is None:
            raise RuntimeError(
                "Failed to align pre-expansion tokenizer label mask to processor "
                f"input_ids (pre_len={len(raw_ids)}, post_len={int(input_ids.numel())})."
            )
        # RLinf convention: label_mask=True means masked out (-100), False means supervised.
        return ~aligned_asst

    def _safe_truncate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        label_mask: torch.Tensor,
        multi_modal_inputs: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Truncate trailing text tokens if sequence exceeds ``max_prompt_length``."""
        limit = self.max_prompt_length
        if limit <= 0 or input_ids.numel() <= limit:
            return input_ids, attention_mask, label_mask, multi_modal_inputs

        mm_types = multi_modal_inputs.get("mm_token_type_ids")
        if torch.is_tensor(mm_types):
            flat_mm = mm_types.reshape(-1)
            if bool((flat_mm[limit:] != 0).any()):
                logger.warning(
                    "Sample length %d exceeds max_prompt_length %d with vision "
                    "tokens past the cutoff; keeping full sequence.",
                    int(input_ids.numel()),
                    limit,
                )
                return input_ids, attention_mask, label_mask, multi_modal_inputs
            multi_modal_inputs["mm_token_type_ids"] = flat_mm[:limit]
        elif (
            multi_modal_inputs.get("pixel_values") is not None
            or multi_modal_inputs.get("pixel_values_videos") is not None
        ):
            vision_pad_ids = self._vision_pad_token_ids()
            tail_tokens = input_ids[limit:].tolist()
            if not vision_pad_ids or any(t in vision_pad_ids for t in tail_tokens):
                logger.warning(
                    "Sample length %d exceeds max_prompt_length %d with visual "
                    "inputs that cannot be safely truncated; keeping full sequence.",
                    int(input_ids.numel()),
                    limit,
                )
                return input_ids, attention_mask, label_mask, multi_modal_inputs

        return (
            input_ids[:limit],
            attention_mask[:limit],
            label_mask[:limit],
            multi_modal_inputs,
        )

    def _process_raw_record(
        self,
        raw: dict[str, Any],
        idx: int,
        *,
        record_dir: Optional[str] = None,
    ) -> SftDatasetItem:
        messages, images = self._normalize_messages(
            raw,
            record_dir=record_dir,
            supports_reasoning_field=self._template_supports_reasoning_content(),
        )

        last_assistant_idx = next(
            (
                i
                for i in range(len(messages) - 1, -1, -1)
                if messages[i].get("role") == "assistant"
            ),
            None,
        )
        raw_answer = (
            _extract_text_from_content(messages[last_assistant_idx].get("content"))
            if last_assistant_idx is not None
            else None
        )
        answer = (
            _extract_thinking_from_text(raw_answer)[0]
            if raw_answer is not None
            else None
        )

        if self.eval_dataset and self.eval_mode == "generate":
            prompt_messages = (
                messages[:last_assistant_idx]
                if last_assistant_idx is not None
                else messages
            )
            prompt_images = [
                item["image"]
                for msg in prompt_messages
                if isinstance(msg.get("content"), list)
                for item in msg["content"]
                if isinstance(item, dict) and item.get("type") == "image"
            ]
            encoded = self._encode_messages(
                prompt_messages,
                prompt_images,
                add_generation_prompt=True,
            )
            input_ids = encoded.pop("input_ids").reshape(-1).to(dtype=torch.long)
            attention_mask = (
                encoded.pop("attention_mask").reshape(-1).to(dtype=torch.long)
            )
            encoded.pop("assistant_masks", None)
            encoded.pop("token_type_ids", None)
            label_mask = attention_mask.to(dtype=torch.bool)
            multi_modal_inputs = {k: v for k, v in encoded.items() if v is not None}
            return SftDatasetItem(
                prompt=input_ids,
                length=int(input_ids.numel()),
                idx=idx,
                image_data=None,
                answer=answer,
                prompt_text=None,
                attention_mask=attention_mask,
                label_mask=label_mask,
                meta=None,
                multi_modal_inputs=multi_modal_inputs,
            )

        encoded = self._encode_messages(
            messages,
            images,
            add_generation_prompt=False,
        )
        input_ids = encoded.pop("input_ids").reshape(-1).to(dtype=torch.long)
        attention_mask = encoded.pop("attention_mask").reshape(-1).to(dtype=torch.long)
        encoded.pop("assistant_masks", None)
        encoded.pop("token_type_ids", None)

        label_mask = self._compute_label_mask(messages, input_ids)
        multi_modal_inputs = {k: v for k, v in encoded.items() if v is not None}
        input_ids, attention_mask, label_mask, multi_modal_inputs = self._safe_truncate(
            input_ids, attention_mask, label_mask, multi_modal_inputs
        )

        return SftDatasetItem(
            prompt=input_ids,
            length=int(input_ids.numel()),
            idx=idx,
            image_data=None,
            answer=answer,
            prompt_text=None,
            attention_mask=attention_mask,
            label_mask=label_mask,
            meta=None,
            multi_modal_inputs=multi_modal_inputs,
        )
