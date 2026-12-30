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

"""Dense text encoder for Qdrant and FAISS retrieval backends."""

from __future__ import annotations

from collections.abc import Sequence
from types import ModuleType
from typing import Any

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def get_device_module(device_type: str) -> ModuleType:
    """Return the torch backend module, registering Ascend only when requested."""
    if device_type == "npu":
        import torch_npu  # noqa: F401

    return torch.get_device_module(device_type)


def get_devices(device_type: str) -> list[str]:
    """List visible encoder devices as names safe to send to spawned workers."""
    backend = get_device_module(device_type)
    count = backend.device_count()
    if count == 0:
        raise RuntimeError(f"No {device_type} devices are visible to the retriever")
    return [f"{device_type}:{index}" for index in range(count)]


def load_model(
    model_path: str,
    use_fp16: bool = False,
    device: str | torch.device = "cpu",
) -> tuple[Any, Any]:
    """Load an AutoModel and tokenizer onto ``device`` in eval mode."""
    get_device_module(str(device).split(":")[0])
    target_device = torch.device(device)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
    model.eval()
    model = model.to(device=target_device)
    if use_fp16 and target_device.type != "cpu":
        model = model.half()
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, use_fast=True, trust_remote_code=True
    )
    return model, tokenizer


def pooling(
    pooler_output: torch.Tensor | None,
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    pooling_method: str = "mean",
) -> torch.Tensor:
    """Pool transformer token embeddings using ``mean``, ``cls``, or ``pooler``."""
    if pooling_method == "mean":
        assert attention_mask is not None, (
            "Expected attention_mask for mean pooling, got None."
        )
        last_hidden = last_hidden_state.masked_fill(
            ~attention_mask[..., None].bool(), 0.0
        )
        return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
    if pooling_method == "cls":
        return last_hidden_state[:, 0]
    if pooling_method == "pooler":
        assert pooler_output is not None, (
            "Expected pooler_output for pooler pooling, got None."
        )
        return pooler_output
    raise NotImplementedError(f"Pooling method {pooling_method!r} not implemented!")


class DenseEncoder:
    """Dense query/passage encoder supporting CPU, CUDA, and NPU devices."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        pooling_method: str = "mean",
        max_length: int = 256,
        use_fp16: bool = True,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model_name = model_name
        self.model_path = model_path
        self.pooling_method = pooling_method
        self.max_length = int(max_length)
        self.torch_platform = get_device_module(str(device).split(":")[0])
        self.device = torch.device(device)
        self.use_fp16 = bool(use_fp16) and self.device.type != "cpu"
        if self.device.type != "cpu" and self.device.index is not None:
            self.torch_platform.set_device(self.device)

        self.model, self.tokenizer = load_model(
            model_path=model_path, use_fp16=self.use_fp16, device=self.device
        )
        self.model.eval()

    @torch.no_grad()
    def encode(
        self, query_list: str | Sequence[str], is_query: bool = True
    ) -> np.ndarray:
        """Encode one or more queries/passages into L2-normalized float32 vectors."""
        texts = [query_list] if isinstance(query_list, str) else list(query_list)

        lower_name = self.model_name.lower()
        if "e5" in lower_name:
            prefix = "query: " if is_query else "passage: "
            texts = [f"{prefix}{query}" for query in texts]
        elif "bge" in lower_name and is_query:
            texts = [
                f"Represent this sentence for searching relevant passages: {query}"
                for query in texts
            ]

        inputs = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(device=self.device) for k, v in inputs.items()}

        if (
            self.model.config.model_type == "t5"
            and self.model.config.is_encoder_decoder
        ):
            decoder_input_ids = torch.zeros(
                (inputs["input_ids"].shape[0], 1),
                dtype=torch.long,
                device=inputs["input_ids"].device,
            )
            output = self.model(
                **inputs, decoder_input_ids=decoder_input_ids, return_dict=True
            )
            query_emb = output.last_hidden_state[:, 0, :]
        else:
            output = self.model(**inputs, return_dict=True)
            query_emb = pooling(
                output.pooler_output,
                output.last_hidden_state,
                inputs["attention_mask"],
                self.pooling_method,
            )
            if "dpr" not in lower_name:
                query_emb = torch.nn.functional.normalize(query_emb, dim=-1)

        emb_np = query_emb.detach().cpu().numpy().astype(np.float32, order="C")
        del inputs, output
        if self.device.type != "cpu":
            self.torch_platform.empty_cache()
        return emb_np


Encoder = DenseEncoder

__all__ = [
    "DenseEncoder",
    "Encoder",
    "get_device_module",
    "get_devices",
    "load_model",
    "pooling",
]
