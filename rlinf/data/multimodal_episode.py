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

"""Helpers for incremental multimodal prompt rendering."""

from __future__ import annotations

from typing import Any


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
