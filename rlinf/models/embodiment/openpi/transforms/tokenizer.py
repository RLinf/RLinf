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

"""Pure SentencePiece tokenizers matching ``openpi.models.tokenizer``."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from rlinf.models.embodiment.openpi.transforms import download

if TYPE_CHECKING:
    import sentencepiece

_PALIGEMMA_TOKENIZER_URI = "gs://big_vision/paligemma_tokenizer.model"


class PaligemmaTokenizer:
    """PaliGemma prompt tokenizer for Pi0 and Pi0.5 (JAX-free)."""

    def __init__(self, max_len: int = 48) -> None:
        self._max_len = max_len
        self._tokenizer: sentencepiece.SentencePieceProcessor | None = None

    def _load_tokenizer(self) -> sentencepiece.SentencePieceProcessor:
        if self._tokenizer is None:
            try:
                import sentencepiece
            except ImportError as exc:
                raise ImportError(
                    "PaligemmaTokenizer requires `sentencepiece`. Install OpenPI "
                    "dependencies from `requirements/embodied/models/openpi.txt`."
                ) from exc

            path = download.maybe_download(
                _PALIGEMMA_TOKENIZER_URI, gs={"token": "anon"}
            )
            with path.open("rb") as f:
                self._tokenizer = sentencepiece.SentencePieceProcessor(
                    model_proto=f.read()
                )
        return self._tokenizer

    def tokenize(
        self, prompt: str, state: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        tokenizer = self._load_tokenizer()
        cleaned_text = prompt.strip().replace("_", " ").replace("\n", " ")
        if state is not None:
            # Pi0.5 format: state is discretized into 256 bins in [-1, 1] and embedded in text.
            discretized_state = (
                np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
            )
            state_str = " ".join(map(str, discretized_state))
            full_prompt = f"Task: {cleaned_text}, State: {state_str};\nAction: "
            tokens = tokenizer.encode(full_prompt, add_bos=True)
        else:
            # Pi0 format: tokenize "\n" separately as the "start of answer" token.
            tokens = tokenizer.encode(cleaned_text, add_bos=True) + tokenizer.encode(
                "\n"
            )

        tokens_len = len(tokens)
        if tokens_len < self._max_len:
            padding = [False] * (self._max_len - tokens_len)
            mask = [True] * tokens_len + padding
            tokens = tokens + padding
        else:
            if len(tokens) > self._max_len:
                logging.warning(
                    "Token length (%d) exceeds max length (%d), truncating. "
                    "Consider increasing `max_token_len` in your model config if this happens frequently.",
                    len(tokens),
                    self._max_len,
                )
            tokens = tokens[: self._max_len]
            mask = [True] * self._max_len

        return np.asarray(tokens), np.asarray(mask)
