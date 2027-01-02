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

"""OpenPI PaliGemma VQA dataloader for action + VQA SFT co-training."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data.distributed import DistributedSampler
from torchdata.stateful_dataloader import StatefulDataLoader

from rlinf.data.datasets.common.vqa import VqaRecordDataset, VqaSample
from rlinf.models.embodiment.openpi.modules.model import (
    IMAGE_KEYS,
    IMAGE_RESOLUTION,
    Observation,
    resize_with_pad_torch,
)
from rlinf.scheduler import Worker

_PALIGEMMA_TOKENIZER_GCS_URL = "gs://big_vision/paligemma_tokenizer.model"
_DEFAULT_VQA_MAX_TOKEN_LEN = 256
_SEQ_BUCKET_ALIGNMENT = 64


def _opt(cfg: DictConfig, key: str, default: Any) -> Any:
    value = cfg.get(key, None)
    return default if value is None else value


def _bucket_seq_len(raw_len: int, max_token_len: int) -> int:
    """Round sequence length up to a Tensor Core-aligned bucket capped at max_token_len.

    Coarse 64-token bucketing bounds the number of static sequence shapes seen by
    ``torch.compile`` and keeps SDPA / GEMM lengths aligned without padding every
    short VQA sample all the way to ``max_token_len``.
    """
    target = max(2, raw_len)
    if max_token_len >= _SEQ_BUCKET_ALIGNMENT:
        bucket = (
            (target + _SEQ_BUCKET_ALIGNMENT - 1) // _SEQ_BUCKET_ALIGNMENT
        ) * _SEQ_BUCKET_ALIGNMENT
        return min(max_token_len, bucket)
    aligned = ((target + 7) // 8) * 8
    return min(max_token_len, aligned)


def _load_openpi_vqa_tokenizer(tokenizer_path: str | None) -> Any:
    """Load a SentencePiece or Hugging Face tokenizer for OpenPI VQA text."""
    if tokenizer_path is not None:
        resolved = os.path.expanduser(str(tokenizer_path))
        if resolved.endswith(".model"):
            import sentencepiece

            return sentencepiece.SentencePieceProcessor(model_file=resolved)
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(resolved)

    import sentencepiece

    from rlinf.models.embodiment.openpi.transforms import download

    path = download.maybe_download(_PALIGEMMA_TOKENIZER_GCS_URL, gs={"token": "anon"})
    with path.open("rb") as f:
        return sentencepiece.SentencePieceProcessor(model_proto=f.read())


class OpenPIVqaCollator:
    """Collate :class:`VqaSample` items into an OpenPI :class:`Observation`.

    Question tokens use bidirectional prefix attention (``token_ar_mask=False``,
    ``token_loss_mask=False``) and answer tokens use causal autoregressive
    attention with cross-entropy supervision (``token_ar_mask=True``,
    ``token_loss_mask=True``), matching PaliGemma prefix-LM training.
    """

    def __init__(
        self,
        *,
        tokenizer: Any = None,
        tokenizer_path: str | None = None,
        max_token_len: int = _DEFAULT_VQA_MAX_TOKEN_LEN,
        max_images: int = 1,
        image_resolution: tuple[int, int] = IMAGE_RESOLUTION,
    ) -> None:
        if max_token_len < 2:
            raise ValueError(
                f"max_token_len must be >= 2 for next-token prediction; got {max_token_len}."
            )
        if not 0 <= max_images <= len(IMAGE_KEYS):
            raise ValueError(
                f"max_images must be between 0 and {len(IMAGE_KEYS)}; got {max_images}."
            )
        self._tokenizer = tokenizer
        self._tokenizer_path = tokenizer_path
        self.max_token_len = int(max_token_len)
        self.image_slots = IMAGE_KEYS[: int(max_images)]
        self.image_resolution = image_resolution

    @property
    def tokenizer(self) -> Any:
        if self._tokenizer is None:
            self._tokenizer = _load_openpi_vqa_tokenizer(self._tokenizer_path)
        return self._tokenizer

    def _encode_pair(
        self, question: str, answer: str
    ) -> tuple[list[int], list[int], int]:
        tok = self.tokenizer
        sp = sys.modules.get("sentencepiece")
        if sp is not None and isinstance(tok, sp.SentencePieceProcessor):
            prefix_ids = tok.encode(question.strip(), add_bos=True) + tok.encode("\n")
            answer_ids = tok.encode(answer.strip(), add_eos=True)
            pad_id = tok.pad_id()
            pad_id = int(pad_id) if pad_id >= 0 else 0
            return list(prefix_ids), list(answer_ids), pad_id

        bos_id = tok.bos_token_id
        eos_id = tok.eos_token_id
        pad_id = tok.pad_token_id
        prefix_ids = ([int(bos_id)] if bos_id is not None else []) + list(
            tok.encode(f"{question.strip()}\n", add_special_tokens=False)
        )
        answer_ids = list(tok.encode(answer.strip(), add_special_tokens=False)) + (
            [int(eos_id)] if eos_id is not None else []
        )
        pad_id = int(pad_id) if pad_id is not None else 0
        return prefix_ids, answer_ids, pad_id

    def _encode_sample_tokens(
        self, sample: VqaSample
    ) -> tuple[list[int], list[bool], list[bool], int]:
        prefix_ids, answer_ids, pad_id = self._encode_pair(
            sample.question, sample.answer
        )
        if not prefix_ids:
            prefix_ids = [pad_id]

        # Trim excess question tokens first while preserving the trailing separator token.
        if len(prefix_ids) + len(answer_ids) > self.max_token_len:
            max_prefix = max(1, self.max_token_len - len(answer_ids))
            if len(prefix_ids) > max_prefix:
                if max_prefix >= 2:
                    prefix_ids = prefix_ids[: max_prefix - 1] + prefix_ids[-1:]
                else:
                    prefix_ids = prefix_ids[-1:]
            answer_ids = answer_ids[: self.max_token_len - len(prefix_ids)]

        tokens = prefix_ids + answer_ids
        ar_mask = [False] * len(prefix_ids) + [True] * len(answer_ids)
        loss_mask = [False] * len(prefix_ids) + [True] * len(answer_ids)
        return tokens, ar_mask, loss_mask, pad_id

    def _encode_image(self, image: Any) -> torch.Tensor:
        tensor = torch.from_numpy(np.array(image, dtype=np.uint8, copy=True))
        tensor = tensor.to(torch.float32) / 255.0 * 2.0 - 1.0
        if tuple(tensor.shape[:2]) != self.image_resolution:
            tensor = resize_with_pad_torch(tensor, *self.image_resolution)
        return tensor

    def __call__(self, samples: Sequence[VqaSample]) -> Observation:
        batch_size = len(samples)
        encoded = [self._encode_sample_tokens(sample) for sample in samples]
        raw_max_len = max(len(tokens) for tokens, _, _, _ in encoded)
        seq_len = _bucket_seq_len(raw_max_len, self.max_token_len)
        pad_id = encoded[0][3]

        tokenized_prompt = torch.full((batch_size, seq_len), pad_id, dtype=torch.long)
        tokenized_prompt_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)
        token_ar_mask = torch.ones((batch_size, seq_len), dtype=torch.bool)
        token_loss_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)

        for idx, (tokens, ar_mask, loss_mask, _) in enumerate(encoded):
            length = len(tokens)
            tokenized_prompt[idx, :length] = torch.tensor(tokens, dtype=torch.long)
            tokenized_prompt_mask[idx, :length] = True
            token_ar_mask[idx, :length] = torch.tensor(ar_mask, dtype=torch.bool)
            token_loss_mask[idx, :length] = torch.tensor(loss_mask, dtype=torch.bool)

        height, width = self.image_resolution
        images: dict[str, torch.Tensor] = {}
        image_masks: dict[str, torch.Tensor] = {}
        # Always emit every configured slot so all FSDP ranks invoke the vision
        # tower the same number of times even on mixed image/text-only batches.
        for slot_idx, key in enumerate(self.image_slots):
            slot_images = torch.zeros(
                (batch_size, height, width, 3), dtype=torch.float32
            )
            slot_mask = torch.zeros(batch_size, dtype=torch.bool)
            for idx, sample in enumerate(samples):
                if slot_idx < len(sample.images):
                    slot_images[idx] = self._encode_image(sample.images[slot_idx])
                    slot_mask[idx] = True
            images[key] = slot_images
            image_masks[key] = slot_mask

        return Observation(
            images=images,
            image_masks=image_masks,
            state=torch.zeros((batch_size, 1), dtype=torch.float32),
            tokenized_prompt=tokenized_prompt,
            tokenized_prompt_mask=tokenized_prompt_mask,
            token_ar_mask=token_ar_mask,
            token_loss_mask=token_loss_mask,
        )


def build_openpi_vqa_sft_dataloader(
    cfg: DictConfig,
    world_size: int,
    rank: int,
    vqa_cfg: DictConfig,
) -> tuple[StatefulDataLoader, dict[str, Any]]:
    """Build a resumable OpenPI VQA dataloader for action + VQA SFT co-training."""
    dataset = VqaRecordDataset(
        data_paths=vqa_cfg.train_data_paths,
        image_key=vqa_cfg.get("image_key", None),
        question_key=vqa_cfg.get("question_key", None),
        answer_key=vqa_cfg.get("answer_key", None),
        image_root=vqa_cfg.get("image_root", None),
    )

    micro_batch_size = int(
        _opt(vqa_cfg, "micro_batch_size", cfg.actor.micro_batch_size)
    )
    max_token_len = int(_opt(vqa_cfg, "max_token_len", _DEFAULT_VQA_MAX_TOKEN_LEN))
    max_images = int(_opt(vqa_cfg, "max_images", 1))
    shuffle = bool(_opt(vqa_cfg, "shuffle", True))
    seed = int(_opt(vqa_cfg, "seed", _opt(cfg.actor, "seed", 42)))
    num_workers = int(_opt(vqa_cfg, "num_workers", _opt(cfg.data, "num_workers", 0)))

    collator = OpenPIVqaCollator(
        tokenizer_path=vqa_cfg.get("tokenizer_path", None),
        max_token_len=max_token_len,
        max_images=max_images,
    )

    # Use DistributedSampler even for world_size=1 so seed and epoch reshuffling match.
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=shuffle,
        seed=seed,
        drop_last=True,
    )
    pin_memory = bool(
        Worker.torch_platform is not None and Worker.torch_platform.is_available()
    )

    loader = StatefulDataLoader(
        dataset,
        batch_size=micro_batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        drop_last=True,
        collate_fn=collator,
    )
    if len(loader) == 0:
        raise ValueError(
            f"VQA dataloader has 0 batches: dataset has {len(dataset)} samples, "
            f"which is smaller than micro_batch_size ({micro_batch_size}) * "
            f"world_size ({world_size})."
        )

    data_config = {
        "num_samples": len(dataset),
        "micro_batch_size": micro_batch_size,
        "max_token_len": max_token_len,
        "max_images": max_images,
    }
    return loader, data_config
