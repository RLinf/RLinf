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

"""Model-agnostic VQA record dataset for VLA action + VQA SFT co-training."""

from __future__ import annotations

import ast
import dataclasses
import json
import os
from collections.abc import Mapping, Sequence
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

_SUPPORTED_SUFFIXES = (".json", ".jsonl", ".parquet")


@dataclasses.dataclass(slots=True)
class VqaSample:
    """Normalized multimodal question-answering sample."""

    images: list[Image.Image]
    question: str
    answer: str


def _expand_record_paths(data_paths: str | Sequence[str]) -> list[str]:
    raw_paths = [data_paths] if isinstance(data_paths, str) else list(data_paths)
    files: list[str] = []
    for raw_path in raw_paths:
        path = os.path.expanduser(str(raw_path))
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"VQA data path does not exist: expected a file or directory, got {path!r}."
            )
        if os.path.isdir(path):
            for root, _, filenames in os.walk(path):
                for name in sorted(filenames):
                    if name.lower().endswith(_SUPPORTED_SUFFIXES):
                        files.append(os.path.join(root, name))
        elif path.lower().endswith(_SUPPORTED_SUFFIXES):
            files.append(path)
        else:
            raise ValueError(
                f"Unsupported VQA file format for {path!r}; "
                f"expected one of {_SUPPORTED_SUFFIXES}."
            )
    if not files:
        raise ValueError(
            f"No VQA data files ({_SUPPORTED_SUFFIXES}) found under {raw_paths!r}."
        )
    return sorted(files)


def _load_records_from_file(path: str) -> list[dict[str, Any]]:
    lower = path.lower()
    if lower.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    if lower.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict):
            return [payload]
        raise ValueError(
            f"JSON VQA file {path!r} must contain a list or object; "
            f"got {type(payload).__name__}."
        )
    if lower.endswith(".parquet"):
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    raise ValueError(f"Unsupported VQA file format: {path!r}.")


def _open_image(item: Any, base_dir: str) -> Image.Image:
    if isinstance(item, Image.Image):
        return item.convert("RGB")
    if isinstance(item, Mapping):
        if item.get("bytes") is not None:
            with Image.open(BytesIO(item["bytes"])) as img:
                return img.convert("RGB")
        if item.get("path") is not None:
            return _open_image(item["path"], base_dir)
    if isinstance(item, (bytes, bytearray)):
        with Image.open(BytesIO(item)) as img:
            return img.convert("RGB")
    if isinstance(item, np.ndarray):
        arr = item
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")
    if isinstance(item, str):
        resolved = os.path.expanduser(item)
        if not os.path.isabs(resolved):
            resolved = os.path.join(base_dir, resolved)
        with Image.open(resolved) as img:
            return img.convert("RGB")
    raise TypeError(
        f"Unsupported VQA image entry of type {type(item).__name__}; "
        "expected PIL.Image, bytes, dict(bytes/path), ndarray, or path string."
    )


def _clean_text(text: str) -> str:
    return text.replace("<image>", "").strip()


def _format_choices(choices: Any) -> str:
    if choices is None:
        return ""
    if isinstance(choices, str):
        try:
            choices = ast.literal_eval(choices)
        except (SyntaxError, ValueError):
            choices = [choices]
    if isinstance(choices, np.ndarray):
        choices = choices.tolist()
    if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)):
        return ""
    lines = [f"{chr(65 + idx)}. {choice}" for idx, choice in enumerate(choices)]
    return "\nChoices:\n" + "\n".join(lines) if lines else ""


def _parse_messages(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[str, str, list[Any]]:
    turns: list[tuple[str, str]] = []
    inline_images: list[Any] = []
    for msg in messages:
        role = str(msg.get("role", "")).lower()
        content = msg.get("content", "")
        text_chunks: list[str] = []
        if isinstance(content, str):
            text_chunks.append(content)
        elif isinstance(content, Sequence):
            for block in content:
                if not isinstance(block, Mapping):
                    continue
                block_type = block.get("type")
                if block_type == "text" and block.get("text"):
                    text_chunks.append(str(block["text"]))
                elif block_type == "image":
                    img = block.get("image")
                    if img is None:
                        img = block.get("image_url")
                    if img is not None:
                        inline_images.append(img)
        joined = _clean_text("\n".join(text_chunks))
        if joined and role in ("user", "human", "assistant", "gpt"):
            turns.append((role, joined))

    last_assistant = next(
        (
            idx
            for idx in range(len(turns) - 1, -1, -1)
            if turns[idx][0] in ("assistant", "gpt")
        ),
        None,
    )
    if last_assistant is None:
        return "\n".join(text for _, text in turns), "", inline_images
    question = "\n".join(text for _, text in turns[:last_assistant])
    answer = turns[last_assistant][1]
    return question, answer, inline_images


class VqaRecordDataset(Dataset):
    """Read JSON, JSONL, or Parquet VQA datasets into :class:`VqaSample` items.

    Supports both chat-style ``messages`` records and flat QA records
    (``question``/``prompt`` + optional ``choices`` + ``answer``/``correct_answer``).
    """

    def __init__(
        self,
        data_paths: str | Sequence[str],
        *,
        image_key: str | None = None,
        question_key: str | None = None,
        answer_key: str | None = None,
        image_root: str | None = None,
    ) -> None:
        self.image_key = image_key
        self.question_key = question_key
        self.answer_key = answer_key
        self.image_root = (
            os.path.expanduser(image_root) if image_root is not None else None
        )

        self._records: list[tuple[dict[str, Any], str]] = []
        for file_path in _expand_record_paths(data_paths):
            base_dir = self.image_root or os.path.dirname(os.path.abspath(file_path))
            for record in _load_records_from_file(file_path):
                self._records.append((record, base_dir))

        if not self._records:
            raise ValueError(
                f"VQA dataset at {data_paths!r} loaded 0 records; expected at least 1."
            )

    def __len__(self) -> int:
        return len(self._records)

    def _extract_raw_images(self, record: Mapping[str, Any]) -> list[Any]:
        keys = (self.image_key,) if self.image_key is not None else ("images", "image")
        for key in keys:
            value = record.get(key)
            if value is None:
                continue
            if isinstance(value, np.ndarray) and value.dtype == object:
                return [v for v in value.tolist() if v is not None]
            if isinstance(value, list):
                return [v for v in value if v is not None]
            return [value]
        return []

    def _parse_record(self, record: Mapping[str, Any], base_dir: str) -> VqaSample:
        raw_images = self._extract_raw_images(record)
        messages = record.get("messages")
        if (
            messages is not None
            and self.question_key is None
            and self.answer_key is None
        ):
            question, answer, inline_images = _parse_messages(messages)
            if not raw_images:
                raw_images = inline_images
        else:
            q_keys = (
                (self.question_key,)
                if self.question_key is not None
                else ("question", "prompt")
            )
            a_keys = (
                (self.answer_key,)
                if self.answer_key is not None
                else ("answer", "correct_answer", "response")
            )
            raw_question = next(
                (record[k] for k in q_keys if record.get(k) is not None), None
            )
            raw_answer = next(
                (record[k] for k in a_keys if record.get(k) is not None), None
            )
            if raw_question is None or raw_answer is None:
                raise KeyError(
                    f"VQA record is missing question ({q_keys}) or answer ({a_keys}); "
                    f"available keys: {sorted(record)}."
                )
            question = _clean_text(str(raw_question)) + _format_choices(
                record.get("choices")
            )
            answer = _clean_text(str(raw_answer))

        if not answer:
            raise ValueError(
                f"VQA record produced an empty answer for question {question!r}."
            )

        images = [_open_image(item, base_dir) for item in raw_images]
        return VqaSample(images=images, question=question, answer=answer)

    def __getitem__(self, index: int) -> VqaSample:
        record, base_dir = self._records[index]
        return self._parse_record(record, base_dir)
