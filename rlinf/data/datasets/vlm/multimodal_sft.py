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

"""General-purpose multimodal SFT dataset for Qwen3.8 / Qwen-VL models.

Supports single-turn and multi-turn multimodal conversations stored in JSON,
JSONL, or Parquet files across three common schemas:

1. OpenAI-style ``messages`` (with ``system``/``user``/``assistant``, optional
   ``reasoning_content``, inline ``{"type": "image", ...}`` items or ``<image>``
   placeholders paired with top-level ``images``/``image``).
2. ShareGPT-style ``conversations`` (``from``/``value`` + ``images``/``image``).
3. Simple QA pairs (``prompt``/``question`` + ``response``/``answer`` +
   optional ``choices``, ``reasoning_content``, ``image``/``images``).
"""

from __future__ import annotations

import ast
import inspect
import json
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


def _extract_image_entries(value: Any) -> list[Any]:
    """Flatten a single image entry, list, tuple, or ndarray into raw entries."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        out: list[Any] = []
        for item in value:
            out.extend(_extract_image_entries(item))
        return out
    if isinstance(value, np.ndarray):
        return _extract_image_entries(value.tolist())
    return [value]


def _resolve_image_path(
    path: str,
    image_root: Optional[str],
    record_dir: Optional[str],
) -> str:
    """Resolve an image path against explicit ``image_root`` or the record file's dir."""
    if os.path.isfile(path):
        return path
    for base in (image_root, record_dir):
        if base:
            candidate = os.path.join(base, path)
            if os.path.isfile(candidate):
                return candidate
    return path


def _load_pil_image(
    image: Any,
    *,
    image_root: Optional[str] = None,
    record_dir: Optional[str] = None,
) -> Image.Image:
    """Convert PIL Image, bytes, HF parquet dict, or file path into an RGB PIL Image."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (bytes, bytearray, memoryview)):
        with Image.open(BytesIO(bytes(image))) as img:
            return img.convert("RGB")
    if isinstance(image, dict):
        if image.get("bytes") is not None:
            return _load_pil_image(
                image["bytes"], image_root=image_root, record_dir=record_dir
            )
        if image.get("path") is not None:
            return _load_pil_image(
                image["path"], image_root=image_root, record_dir=record_dir
            )
        if image.get("url") is not None:
            return _load_pil_image(
                image["url"], image_root=image_root, record_dir=record_dir
            )
    if isinstance(image, str):
        resolved = _resolve_image_path(image, image_root, record_dir)
        if not os.path.isfile(resolved):
            raise FileNotFoundError(
                f"Multimodal SFT image file not found: {image!r} "
                f"(resolved: {resolved!r}, image_root={image_root!r})"
            )
        with Image.open(resolved) as img:
            return img.convert("RGB")
    if isinstance(image, np.ndarray):
        arr = image
        if arr.dtype != np.uint8:
            if float(arr.max()) <= 1.0:
                arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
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
    """Build HF multimodal content items from text containing optional ``<image>`` tags."""
    parts = re.split(r"<image>", text)
    content: list[dict[str, Any]] = []
    if len(parts) == 1:
        if prepend_remaining_if_no_placeholder:
            while image_queue:
                content.append({"type": "image", "image": image_queue.pop(0)})
        if text:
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


def _assistant_text_from_message(msg: dict[str, Any]) -> str:
    """Extract plain assistant text from a normalized message dict."""
    content = msg.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        return "".join(parts)
    return str(content)


def _extract_turn_supervision_mask(raw: dict[str, Any]) -> Optional[list[bool]]:
    """Return optional per-assistant-turn supervision mask from top-level or ``metadata``."""
    mask = raw.get("turn_supervision_mask")
    if mask is None:
        meta = raw.get("metadata")
        if isinstance(meta, dict):
            mask = meta.get("turn_supervision_mask")
    if mask is None:
        return None
    if isinstance(mask, np.ndarray):
        mask = mask.tolist()
    if not isinstance(mask, (list, tuple)):
        raise ValueError(
            f"turn_supervision_mask must be a list of booleans, got {type(mask).__name__}."
        )
    return [bool(v) for v in mask] if mask else None


def _apply_turn_supervision_mask(
    label_mask: torch.Tensor,
    turn_mask: list[bool],
) -> torch.Tensor:
    """Mask out assistant token spans whose corresponding ``turn_mask`` entry is False.

    ``label_mask`` follows RLinf's convention where ``True`` means masked out
    (``-100``) and ``False`` means supervised.
    """
    if all(turn_mask):
        return label_mask

    sup_flags = (~label_mask).tolist()
    spans: list[tuple[int, int]] = []
    start: Optional[int] = None
    for idx, is_sup in enumerate(sup_flags):
        if is_sup and start is None:
            start = idx
        elif not is_sup and start is not None:
            spans.append((start, idx))
            start = None
    if start is not None:
        spans.append((start, len(sup_flags)))

    updated = label_mask.clone()
    if len(spans) == len(turn_mask):
        for (s, e), keep in zip(spans, turn_mask):
            if not keep:
                updated[s:e] = True
        return updated

    # Fallback templates without {% generation %} tags only supervise the final turn.
    if len(spans) == 1 and len(turn_mask) > 1:
        if not turn_mask[-1]:
            s, e = spans[0]
            updated[s:e] = True
        return updated

    raise ValueError(
        f"turn_supervision_mask length ({len(turn_mask)}) does not match "
        f"supervised assistant turn spans ({len(spans)})."
    )


_IMAGE_BEARING_ROLES = ("user", "tool")


def _messages_need_top_level_images(raw_msgs: list[dict[str, Any]]) -> bool:
    """Return True if any image-bearing message relies on the top-level ``images`` queue."""
    has_inline_image = False
    for msg in raw_msgs:
        role = str(msg.get("role", "")).lower()
        if role not in _IMAGE_BEARING_ROLES:
            continue
        content = msg.get("content")
        if isinstance(content, str) and "<image>" in content:
            return True
        if isinstance(content, (list, tuple, np.ndarray)):
            for item in content:
                if isinstance(item, dict) and (
                    item.get("type") == "image"
                    or "image" in item
                    or "image_url" in item
                ):
                    has_inline_image = True
                    if item.get("image", item.get("image_url")) is None:
                        return True
    return not has_inline_image


def _to_block_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert plain-string message contents to block lists for ``ProcessorMixin``."""
    converted: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            new_msg = dict(msg)
            new_msg["content"] = [{"type": "text", "text": content}]
            converted.append(new_msg)
        else:
            converted.append(msg)
    return converted


def _format_assistant_message(
    content: Any,
    reasoning: Optional[Any],
    *,
    supports_reasoning_field: bool,
) -> dict[str, Any]:
    """Normalize an assistant turn according to template ``reasoning_content`` support."""
    norm_msg: dict[str, Any] = {"role": "assistant"}
    if supports_reasoning_field:
        if isinstance(content, str):
            if reasoning is None:
                content, extracted = _extract_thinking_from_text(content)
                if extracted is not None:
                    reasoning = extracted
            norm_msg["content"] = content
        elif isinstance(content, (list, tuple, np.ndarray)):
            norm_msg["content"] = list(content)
        else:
            norm_msg["content"] = str(content)
        if reasoning is not None:
            norm_msg["reasoning_content"] = str(reasoning)
        return norm_msg

    # Template does not render ``reasoning_content``: keep <think> inline in content.
    if isinstance(content, str):
        if reasoning is not None and str(reasoning).strip():
            think_prefix = f"<think>\n{reasoning}\n</think>"
            norm_msg["content"] = (
                f"{think_prefix}\n{content}" if content else think_prefix
            )
        else:
            norm_msg["content"] = content
    elif isinstance(content, (list, tuple, np.ndarray)):
        items = list(content)
        if reasoning is not None and str(reasoning).strip():
            items = [
                {"type": "text", "text": f"<think>\n{reasoning}\n</think>\n"}
            ] + items
        norm_msg["content"] = items
    else:
        text = str(content)
        if reasoning is not None and str(reasoning).strip():
            think_prefix = f"<think>\n{reasoning}\n</think>"
            text = f"{think_prefix}\n{text}" if text else think_prefix
        norm_msg["content"] = text
    return norm_msg


def _align_pre_expansion_mask(
    raw_ids: list[int],
    raw_mask: list[bool],
    full_ids: list[int],
    pad_token_ids: set[int],
) -> Optional[torch.Tensor]:
    """Map a pre-expansion boolean mask onto post-expansion ``full_ids``.

    VLM processors expand each image/video placeholder token in ``raw_ids``
    into one or more identical placeholder tokens in ``full_ids``. Walking both
    sequences in lockstep preserves exact per-turn alignment without relying on
    pre-expansion character offsets.
    """
    if len(raw_ids) != len(raw_mask):
        return None
    if raw_ids == full_ids:
        return torch.tensor(raw_mask, dtype=torch.bool)
    n_raw = len(raw_ids)
    n_full = len(full_ids)
    if n_full < n_raw:
        return None
    aligned = [False] * n_full
    i = 0
    j = 0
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
            i = r_end
            j = f_end
        else:
            aligned[j] = bool(raw_mask[i])
            i += 1
            j += 1
    if i != n_raw or j != n_full:
        return None
    return torch.tensor(aligned, dtype=torch.bool)


def _supports_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    if kwarg in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


@VLMDatasetRegistry.register("multimodal_sft")
class MultimodalSFTDataset(VLMBaseDataset):
    """Flexible multimodal SFT dataset supporting Qwen3.8 / Qwen3-VL / Qwen2.5-VL."""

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
        self.image_root = config.data.get("image_root") or config.data.get("data_root")
        self.enable_thinking = config.data.get("enable_thinking", None)
        self.reasoning_effort = config.data.get("reasoning_effort", None)
        self.max_seq_length = config.data.get("max_seq_length", None)
        if self.max_seq_length is not None:
            self.max_seq_length = int(self.max_seq_length)
        self.eval_mode = str(config.actor.get("eval_mode", "generate")).lower()
        self.trust_remote_code = bool(config.actor.model.get("trust_remote_code", True))
        self._record_dirs: list[Optional[str]] = []
        super().__init__(data_paths, config, tokenizer, eval_dataset)
        if self.max_seq_length is None:
            self.max_seq_length = self.max_prompt_length

    def _eager_load_all(self) -> None:
        merged: list[dict[str, Any]] = []
        record_dirs: list[Optional[str]] = []
        for path in self.data_paths:
            fmt = os.path.splitext(path)[1].lower()
            rec_dir = os.path.dirname(path) if path else None
            loaded: list[dict[str, Any]] = []
            if fmt == ".jsonl":
                with open(path, "r", encoding="utf-8") as f:
                    loaded = [json.loads(line) for line in f if line.strip()]
            elif fmt == ".json":
                with open(path, "r", encoding="utf-8") as f:
                    content = json.load(f)
                    loaded = content if isinstance(content, list) else [content]
            elif fmt == ".parquet":
                try:
                    import pandas as pd

                    loaded = pd.read_parquet(path).to_dict(orient="records")
                except Exception as e:
                    raise RuntimeError(
                        f"Failed to load parquet eagerly: {path}: {e}"
                    ) from e
            else:
                logger.warning(
                    "Unsupported format %s for path %s, skipping.", fmt, path
                )
            merged.extend(loaded)
            record_dirs.extend([rec_dir] * len(loaded))
        self._records = merged
        self._record_dirs = record_dirs
        self._indices = [("", "eager", i) for i in range(len(self._records))]

    def __getitem__(self, idx: int) -> SftDatasetItem:
        record_dir: Optional[str] = None
        if self.lazy_loading:
            path, fmt, key = self._indices[idx]
            record_dir = os.path.dirname(path) if path else None
            raw = self._load_single_lazy(path, fmt, key)
        else:
            raw = self._records[idx]
            if idx < len(self._record_dirs):
                record_dir = self._record_dirs[idx]
            elif len(self.data_paths) == 1:
                record_dir = os.path.dirname(self.data_paths[0])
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

    def _template_supports_reasoning_content(self) -> bool:
        processor = self._get_processor()
        template = getattr(processor, "chat_template", None)
        if not template:
            tokenizer = getattr(processor, "tokenizer", None)
            template = getattr(tokenizer, "chat_template", None)
        if not template:
            template = getattr(self.tokenizer, "chat_template", None)
        return isinstance(template, str) and "reasoning_content" in template

    def _vision_pad_token_ids(self) -> set[int]:
        processor = self._get_processor()
        tokenizer = getattr(processor, "tokenizer", None) or self.tokenizer
        pad_ids: set[int] = set()
        for attr in ("image_token_id", "video_token_id"):
            val = getattr(processor, attr, None)
            if isinstance(val, int) and val >= 0:
                pad_ids.add(val)
        token_strs: list[str] = ["<|image_pad|>", "<|video_pad|>"]
        for attr in ("image_token", "video_token"):
            val = getattr(processor, attr, None)
            if isinstance(val, str) and val and val not in token_strs:
                token_strs.append(val)
        convert_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
        if callable(convert_fn):
            unk_id = getattr(tokenizer, "unk_token_id", None)
            for tok in token_strs:
                try:
                    tid = convert_fn(tok)
                except Exception:
                    continue
                if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                    pad_ids.add(tid)
        return pad_ids

    def _collect_top_level_images(
        self, raw: dict[str, Any], record_dir: Optional[str]
    ) -> list[Image.Image]:
        raw_images: list[Any] = []
        keys_to_check: list[str] = []
        for k in list(self.image_keys) + ["images", "image"]:
            if k not in keys_to_check:
                keys_to_check.append(k)
        for key in keys_to_check:
            if key in raw and raw[key] is not None:
                raw_images.extend(_extract_image_entries(raw[key]))
                if raw_images:
                    break
        return [
            _load_pil_image(img, image_root=self.image_root, record_dir=record_dir)
            for img in raw_images
            if img is not None
        ]

    def _normalize_messages(
        self,
        raw: dict[str, Any],
        record_dir: Optional[str],
        *,
        supports_reasoning_field: bool = True,
    ) -> tuple[list[dict[str, Any]], list[Image.Image]]:
        """Normalize any supported record schema into HF ``messages`` + PIL images."""
        ordered_images: list[Image.Image] = []
        messages: list[dict[str, Any]] = []

        if self.messages_key in raw and raw[self.messages_key] is not None:
            raw_msgs = raw[self.messages_key]
            if isinstance(raw_msgs, np.ndarray):
                raw_msgs = raw_msgs.tolist()
            # Skip decoding top-level images when every inline image item already
            # specifies its own path/bytes, avoiding duplicate disk I/O.
            image_queue = (
                self._collect_top_level_images(raw, record_dir)
                if _messages_need_top_level_images(raw_msgs)
                else []
            )
            has_inline_placeholder = any(
                str(m.get("role", "")).lower() in _IMAGE_BEARING_ROLES
                and (
                    (
                        isinstance(m.get("content"), str)
                        and "<image>" in m.get("content", "")
                    )
                    or (
                        isinstance(m.get("content"), (list, tuple, np.ndarray))
                        and any(
                            isinstance(item, dict)
                            and (
                                item.get("type") == "image"
                                or "image" in item
                                or "image_url" in item
                            )
                            for item in m.get("content", [])
                        )
                    )
                )
                for m in raw_msgs
            )
            first_user_seen = False
            for msg in raw_msgs:
                role = str(msg.get("role", "")).lower()
                content = msg.get("content", "")
                norm_msg: dict[str, Any] = {"role": role}
                if role == "assistant":
                    reasoning = msg.get(self.reasoning_key)
                    messages.append(
                        _format_assistant_message(
                            content,
                            reasoning,
                            supports_reasoning_field=supports_reasoning_field,
                        )
                    )
                    continue

                if isinstance(content, str):
                    if role not in _IMAGE_BEARING_ROLES:
                        norm_msg["content"] = content
                        messages.append(norm_msg)
                        continue
                    prepend = (
                        role == "user"
                        and not first_user_seen
                        and not has_inline_placeholder
                        and bool(image_queue)
                    )
                    if role == "user":
                        first_user_seen = True
                    items = _split_text_with_image_placeholders(
                        content,
                        image_queue,
                        prepend_remaining_if_no_placeholder=prepend,
                    )
                    for item in items:
                        if item.get("type") == "image":
                            ordered_images.append(item["image"])
                    norm_msg["content"] = (
                        items
                        if any(it.get("type") == "image" for it in items)
                        else content
                    )
                    messages.append(norm_msg)
                elif isinstance(content, (list, tuple, np.ndarray)):
                    if role == "user":
                        first_user_seen = True
                    items = []
                    for item in content:
                        if (
                            role in _IMAGE_BEARING_ROLES
                            and isinstance(item, dict)
                            and (
                                item.get("type") == "image"
                                or "image" in item
                                or "image_url" in item
                            )
                        ):
                            raw_img = item.get("image", item.get("image_url"))
                            if raw_img is None:
                                if not image_queue:
                                    raise ValueError(
                                        "Image content item has no inline image and no remaining top-level images."
                                    )
                                pil_img = image_queue.pop(0)
                            else:
                                pil_img = _load_pil_image(
                                    raw_img,
                                    image_root=self.image_root,
                                    record_dir=record_dir,
                                )
                            ordered_images.append(pil_img)
                            items.append({"type": "image", "image": pil_img})
                        elif isinstance(item, dict) and "text" in item:
                            items.append({"type": "text", "text": str(item["text"])})
                        else:
                            items.append(item)
                    norm_msg["content"] = items
                    messages.append(norm_msg)
                else:
                    norm_msg["content"] = str(content)
                    messages.append(norm_msg)

        elif self.conversations_key in raw and raw[self.conversations_key] is not None:
            image_queue = self._collect_top_level_images(raw, record_dir)
            convs = raw[self.conversations_key]
            if isinstance(convs, np.ndarray):
                convs = convs.tolist()
            has_placeholder = any(
                _SHAREGPT_ROLE_MAP.get(
                    str(turn.get("from", turn.get("role", ""))).lower(),
                    str(turn.get("from", turn.get("role", ""))).lower(),
                )
                in _IMAGE_BEARING_ROLES
                and "<image>" in str(turn.get("value", turn.get("content", "")))
                for turn in convs
            )
            first_user_seen = False
            for turn in convs:
                raw_role = str(turn.get("from", turn.get("role", ""))).lower()
                role = _SHAREGPT_ROLE_MAP.get(raw_role, raw_role)
                text = str(turn.get("value", turn.get("content", "")))
                if role == "assistant":
                    reasoning = turn.get(self.reasoning_key)
                    messages.append(
                        _format_assistant_message(
                            text,
                            reasoning,
                            supports_reasoning_field=supports_reasoning_field,
                        )
                    )
                elif role in _IMAGE_BEARING_ROLES:
                    prepend = (
                        role == "user"
                        and not first_user_seen
                        and not has_placeholder
                        and bool(image_queue)
                    )
                    if role == "user":
                        first_user_seen = True
                    items = _split_text_with_image_placeholders(
                        text,
                        image_queue,
                        prepend_remaining_if_no_placeholder=prepend,
                    )
                    for item in items:
                        if item.get("type") == "image":
                            ordered_images.append(item["image"])
                    messages.append(
                        {
                            "role": role,
                            "content": items
                            if any(it.get("type") == "image" for it in items)
                            else text,
                        }
                    )
                else:
                    messages.append({"role": role, "content": text})

        else:
            # Simple QA schema: prompt/question (+ optional choices) -> response/answer
            image_queue = self._collect_top_level_images(raw, record_dir)
            prompt_text = raw.get(self.prompt_key)
            if prompt_text is None:
                prompt_text = raw.get("prompt", raw.get("question"))
            if prompt_text is None:
                raise KeyError(
                    f"Record missing {self.messages_key!r}, {self.conversations_key!r}, "
                    f"and {self.prompt_key!r}."
                )
            prompt_text = str(prompt_text)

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
                    prompt_text = f"{prompt_text}\nChoices:\n" + "\n".join(
                        f"{chr(65 + i)}. {c}" for i, c in enumerate(choices)
                    )

            response = raw.get(self.response_key)
            if response is None and self.answer_key:
                response = raw.get(self.answer_key)
            if response is None:
                response = raw.get("answer", raw.get("response"))
            if response is None:
                raise KeyError(
                    f"Record missing target response ({self.response_key!r} / {self.answer_key!r})."
                )
            if (
                choices is not None
                and isinstance(choices, (list, tuple))
                and isinstance(response, (int, np.integer))
                and 0 <= int(response) < len(choices)
            ):
                response_text = f"{chr(65 + int(response))}. {choices[int(response)]}"
            else:
                response_text = str(response)

            reasoning = raw.get(self.reasoning_key)

            items = _split_text_with_image_placeholders(
                prompt_text,
                image_queue,
                prepend_remaining_if_no_placeholder=bool(image_queue),
            )
            for item in items:
                if item.get("type") == "image":
                    ordered_images.append(item["image"])
            messages.append(
                {
                    "role": "user",
                    "content": items
                    if any(it.get("type") == "image" for it in items)
                    else prompt_text,
                }
            )
            messages.append(
                _format_assistant_message(
                    response_text,
                    reasoning,
                    supports_reasoning_field=supports_reasoning_field,
                )
            )

        if self.system_prompt and (not messages or messages[0].get("role") != "system"):
            messages.insert(0, {"role": "system", "content": self.system_prompt})

        return messages, ordered_images

    def _encode_messages_single_pass(
        self,
        messages: list[dict[str, Any]],
        images: list[Image.Image],
        *,
        add_generation_prompt: bool,
        return_assistant_mask: bool,
    ) -> dict[str, Any]:
        processor = self._get_processor()
        template_kwargs = self._chat_template_kwargs()
        apply_fn = processor.apply_chat_template
        block_messages = _to_block_messages(messages)

        # Fast path: transformers >= 5 processor.apply_chat_template handles
        # images + chat template in a single consistent call. Plain-string
        # contents are normalized to text blocks because ProcessorMixin scans
        # content_block["type"].
        if _supports_kwarg(apply_fn, "return_dict"):
            call_kwargs: dict[str, Any] = {
                "tokenize": True,
                "add_generation_prompt": add_generation_prompt,
                "return_dict": True,
                "return_tensors": "pt",
                **template_kwargs,
            }
            if (
                return_assistant_mask
                and not images
                and _supports_kwarg(apply_fn, "return_assistant_tokens_mask")
            ):
                call_kwargs["return_assistant_tokens_mask"] = True
            try:
                out = apply_fn(block_messages, **call_kwargs)
                if isinstance(out, dict) or hasattr(out, "keys"):
                    return dict(out)
            except (TypeError, ValueError, KeyError) as exc:
                logger.debug("Falling back to two-step processor encoding: %s", exc)

        rendered = apply_fn(
            block_messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **template_kwargs,
        )
        proc_kwargs: dict[str, Any] = {
            "text": [rendered],
            "return_tensors": "pt",
            "padding": True,
        }
        if images:
            proc_kwargs["images"] = images
        return dict(processor(**proc_kwargs))

    def _compute_tokenizer_aligned_label_mask(
        self,
        messages: list[dict[str, Any]],
        input_ids: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Compute exact multi-turn post-expansion label mask via text-only alignment.

        ``ProcessorMixin.apply_chat_template(..., return_assistant_tokens_mask=True)``
        in ``transformers`` applies pre-expansion character indices to post-expansion
        offsets after ``<|image_pad|>`` expansion, misaligning masks when images are
        present. Running the chat template through the underlying tokenizer keeps
        every image as a single placeholder token (exact pre-expansion mask), which
        is then mapped onto post-expansion ``input_ids`` in lockstep.
        """
        processor = self._get_processor()
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is None or not callable(
            getattr(tokenizer, "apply_chat_template", None)
        ):
            return None

        block_messages = _to_block_messages(messages)
        template_kwargs = self._chat_template_kwargs()
        proc_template = getattr(processor, "chat_template", None)
        if isinstance(proc_template, str) and proc_template:
            template_kwargs["chat_template"] = proc_template

        tok_apply = tokenizer.apply_chat_template
        raw_ids: Optional[list[int]] = None
        raw_asst: Optional[list[bool]] = None

        if _supports_kwarg(tok_apply, "return_dict"):
            call_kwargs: dict[str, Any] = {
                "tokenize": True,
                "add_generation_prompt": False,
                "return_dict": True,
                **template_kwargs,
            }
            if _supports_kwarg(tok_apply, "return_assistant_tokens_mask"):
                call_kwargs["return_assistant_tokens_mask"] = True
            try:
                tok_out = tok_apply(block_messages, **call_kwargs)
                if isinstance(tok_out, dict) or hasattr(tok_out, "keys"):
                    ids_val = tok_out.get("input_ids")
                    if ids_val is not None:
                        raw_ids = [
                            int(x)
                            for x in torch.as_tensor(ids_val).reshape(-1).tolist()
                        ]
                    mask_val = tok_out.get("assistant_masks")
                    if mask_val is not None:
                        cand = [
                            bool(x)
                            for x in torch.as_tensor(mask_val).reshape(-1).tolist()
                        ]
                        if (
                            raw_ids is not None
                            and len(cand) == len(raw_ids)
                            and any(cand)
                        ):
                            raw_asst = cand
            except (TypeError, ValueError, KeyError):
                raw_ids = None
                raw_asst = None

        if raw_ids is None:
            try:
                ids_val = tok_apply(
                    block_messages,
                    tokenize=True,
                    add_generation_prompt=False,
                    **template_kwargs,
                )
                raw_ids = [
                    int(x) for x in torch.as_tensor(ids_val).reshape(-1).tolist()
                ]
            except (TypeError, ValueError, KeyError):
                return None

        if raw_asst is None:
            asst_indices = [
                i
                for i, msg in enumerate(block_messages)
                if msg.get("role") == "assistant"
            ]
            if not asst_indices:
                return torch.ones_like(input_ids, dtype=torch.bool)
            raw_asst = [False] * len(raw_ids)
            for idx in asst_indices:
                try:
                    pre_val = tok_apply(
                        block_messages[:idx],
                        tokenize=True,
                        add_generation_prompt=True,
                        **template_kwargs,
                    )
                    post_val = tok_apply(
                        block_messages[: idx + 1],
                        tokenize=True,
                        add_generation_prompt=False,
                        **template_kwargs,
                    )
                except (TypeError, ValueError, KeyError):
                    return None
                pre_ids = [
                    int(x) for x in torch.as_tensor(pre_val).reshape(-1).tolist()
                ]
                post_ids = [
                    int(x) for x in torch.as_tensor(post_val).reshape(-1).tolist()
                ]
                if (
                    len(post_ids) > len(pre_ids)
                    and raw_ids[: len(pre_ids)] == pre_ids
                    and raw_ids[: len(post_ids)] == post_ids
                ):
                    for pos in range(len(pre_ids), len(post_ids)):
                        raw_asst[pos] = True
            if not any(raw_asst):
                return None

        aligned_asst = _align_pre_expansion_mask(
            raw_ids,
            raw_asst,
            [int(x) for x in input_ids.tolist()],
            self._vision_pad_token_ids(),
        )
        if aligned_asst is None or not bool(aligned_asst.any()):
            return None
        return ~aligned_asst

    def _compute_fallback_label_mask(
        self,
        messages: list[dict[str, Any]],
        images: list[Image.Image],
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute multi-turn assistant label mask from prefix encodings."""
        asst_indices = [
            i for i, msg in enumerate(messages) if msg.get("role") == "assistant"
        ]
        if not asst_indices:
            return torch.ones_like(input_ids, dtype=torch.bool)

        def _collect_prefix_images(prefix: list[dict[str, Any]]) -> list[Image.Image]:
            imgs: list[Image.Image] = []
            for msg in prefix:
                content = msg.get("content")
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "image":
                            imgs.append(item["image"])
            return imgs

        full_ids = input_ids.tolist()
        label_mask = torch.ones(input_ids.numel(), dtype=torch.bool)
        for idx in asst_indices:
            pre_msgs = messages[:idx]
            post_msgs = messages[: idx + 1]
            pre_out = self._encode_messages_single_pass(
                pre_msgs,
                _collect_prefix_images(pre_msgs),
                add_generation_prompt=True,
                return_assistant_mask=False,
            )
            post_out = self._encode_messages_single_pass(
                post_msgs,
                _collect_prefix_images(post_msgs),
                add_generation_prompt=False,
                return_assistant_mask=False,
            )
            pre_ids = pre_out["input_ids"].reshape(-1).tolist()
            post_ids = post_out["input_ids"].reshape(-1).tolist()
            if (
                len(post_ids) > len(pre_ids)
                and full_ids[: len(pre_ids)] == pre_ids
                and full_ids[: len(post_ids)] == post_ids
            ):
                label_mask[len(pre_ids) : len(post_ids)] = False

        if bool((~label_mask).any()):
            return label_mask

        # Final fallback: supervise everything after the prefix before the last assistant turn.
        last_assistant_idx = asst_indices[-1]
        prefix_messages = messages[:last_assistant_idx]
        prefix_out = self._encode_messages_single_pass(
            prefix_messages,
            _collect_prefix_images(prefix_messages),
            add_generation_prompt=True,
            return_assistant_mask=False,
        )
        prefix_len = int(prefix_out["input_ids"].reshape(-1).numel())
        label_mask = torch.zeros(input_ids.numel(), dtype=torch.bool)
        label_mask[: min(prefix_len, input_ids.numel())] = True
        return label_mask

    def _safe_truncate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        label_mask: torch.Tensor,
        multi_modal_inputs: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Truncate trailing text tokens if sequence exceeds ``max_seq_length``."""
        if self.max_seq_length is None or input_ids.numel() <= self.max_seq_length:
            return input_ids, attention_mask, label_mask, multi_modal_inputs

        mm_types = multi_modal_inputs.get("mm_token_type_ids")
        if torch.is_tensor(mm_types):
            flat_mm = mm_types.reshape(-1)
            # Only cut if no vision tokens exist in the truncated tail; cutting
            # vision tokens would desynchronize pixel_values / image_grid_thw.
            if bool((flat_mm[self.max_seq_length :] != 0).any()):
                logger.warning(
                    "Sample length %d exceeds max_seq_length %d and contains "
                    "vision tokens past the cutoff; keeping full sequence to "
                    "preserve image token alignment.",
                    int(input_ids.numel()),
                    self.max_seq_length,
                )
                return input_ids, attention_mask, label_mask, multi_modal_inputs
            multi_modal_inputs["mm_token_type_ids"] = flat_mm[: self.max_seq_length]
        elif (
            multi_modal_inputs.get("pixel_values") is not None
            or multi_modal_inputs.get("pixel_values_videos") is not None
        ):
            logger.warning(
                "Sample length %d exceeds max_seq_length %d with visual inputs "
                "present but no mm_token_type_ids; skipping truncation to "
                "preserve vision token alignment.",
                int(input_ids.numel()),
                self.max_seq_length,
            )
            return input_ids, attention_mask, label_mask, multi_modal_inputs

        return (
            input_ids[: self.max_seq_length],
            attention_mask[: self.max_seq_length],
            label_mask[: self.max_seq_length],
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

        last_assistant_idx = None
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "assistant":
                last_assistant_idx = i
                break
        answer = (
            _assistant_text_from_message(messages[last_assistant_idx])
            if last_assistant_idx is not None
            else None
        )

        # In generate-eval mode, feed prompt up to the last assistant turn.
        if self.eval_dataset and self.eval_mode == "generate":
            prompt_messages = (
                messages[:last_assistant_idx]
                if last_assistant_idx is not None
                else messages
            )
            prompt_images: list[Image.Image] = []
            for msg in prompt_messages:
                content = msg.get("content")
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "image":
                            prompt_images.append(item["image"])
            encoded = self._encode_messages_single_pass(
                prompt_messages,
                prompt_images,
                add_generation_prompt=True,
                return_assistant_mask=False,
            )
            input_ids = encoded.pop("input_ids").reshape(-1).to(dtype=torch.long)
            attention_mask = (
                encoded.pop("attention_mask").reshape(-1).to(dtype=torch.long)
            )
            encoded.pop("assistant_masks", None)
            label_mask = attention_mask.to(dtype=torch.bool)
            multi_modal_inputs = {k: v for k, v in encoded.items() if v is not None}
            return SftDatasetItem(
                prompt=input_ids,
                length=int(input_ids.numel()),
                idx=idx,
                image_data=prompt_images or None,
                answer=answer,
                prompt_text=prompt_messages,
                attention_mask=attention_mask,
                label_mask=label_mask,
                meta=None,
                multi_modal_inputs=multi_modal_inputs,
            )

        encoded = self._encode_messages_single_pass(
            messages,
            images,
            add_generation_prompt=False,
            return_assistant_mask=True,
        )
        input_ids = encoded.pop("input_ids").reshape(-1).to(dtype=torch.long)
        attention_mask = encoded.pop("attention_mask").reshape(-1).to(dtype=torch.long)
        assistant_masks = encoded.pop("assistant_masks", None)

        label_mask = self._compute_tokenizer_aligned_label_mask(messages, input_ids)
        if label_mask is None:
            if assistant_masks is not None and not images:
                asst_tensor = (
                    (
                        assistant_masks
                        if isinstance(assistant_masks, torch.Tensor)
                        else torch.as_tensor(assistant_masks)
                    )
                    .reshape(-1)
                    .to(dtype=torch.bool)
                )
                if asst_tensor.numel() == input_ids.numel() and bool(asst_tensor.any()):
                    # label_mask=True means masked out (-100); False means supervised.
                    label_mask = ~asst_tensor
            if label_mask is None:
                label_mask = self._compute_fallback_label_mask(
                    messages, images, input_ids
                )

        turn_mask = _extract_turn_supervision_mask(raw)
        if turn_mask is not None:
            label_mask = _apply_turn_supervision_mask(label_mask, turn_mask)

        multi_modal_inputs = {k: v for k, v in encoded.items() if v is not None}
        input_ids, attention_mask, label_mask, multi_modal_inputs = self._safe_truncate(
            input_ids, attention_mask, label_mask, multi_modal_inputs
        )

        return SftDatasetItem(
            prompt=input_ids,
            length=int(input_ids.numel()),
            idx=idx,
            image_data=images or None,
            answer=answer,
            prompt_text=messages,
            attention_mask=attention_mask,
            label_mask=label_mask,
            meta=None,
            multi_modal_inputs=multi_modal_inputs,
        )
