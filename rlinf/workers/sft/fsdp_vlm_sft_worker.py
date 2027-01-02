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

import json
import logging
import os
from typing import Any

import torch
from omegaconf import DictConfig

from rlinf.config import SupportedModel
from rlinf.hybrid_engines.fsdp.fp32_head import (
    forward_chunked_fp32_ce_loss,
    resolve_chunked_fp32_lm_head,
)
from rlinf.hybrid_engines.fsdp.utils import generate_with_kv_cache
from rlinf.utils.distributed import all_reduce_dict
from rlinf.workers.sft.fsdp_sft_worker import FSDPSftWorker
from rlinf.workers.sft.utils import vlm_extract_answer, vlm_normalize_text


class FSDPVlmSftWorker(FSDPSftWorker):
    SUPPORTED_MODELS = (
        SupportedModel.QWEN2_5_VL_SFT,
        SupportedModel.QWEN3_VL_SFT,
        SupportedModel.QWEN3_VL_MOE_SFT,
        SupportedModel.QWEN3_5,
        SupportedModel.QWEN3_8,
    )
    _fp32_head_resolved: bool = False
    _fp32_lm_head: torch.nn.Linear | None = None

    def __init__(self, cfg: DictConfig):
        raw_eval_mode = cfg.actor.get("eval_mode", None)
        self._eval_mode = (
            "generate" if raw_eval_mode is None else str(raw_eval_mode)
        ).lower()
        raw_eval_max_new_tokens = cfg.actor.get("eval_max_new_tokens", None)
        self._eval_max_new_tokens = (
            128 if raw_eval_max_new_tokens is None else int(raw_eval_max_new_tokens)
        )
        self._use_fp32_head = bool(cfg.actor.get("use_fp32_head", False))
        self._fp32_head_resolved = False
        self._fp32_lm_head = None
        super().__init__(cfg)

    def _prepare_multi_modal_inputs(
        self, raw_mm: dict[str, Any] | None
    ) -> dict[str, torch.Tensor]:
        if not raw_mm:
            return {}
        prepared: dict[str, torch.Tensor] = {}
        for k, v in raw_mm.items():
            if v is None:
                continue
            if isinstance(v, list):
                tensors = [t for t in v if t is not None]
                if not tensors:
                    continue
                prepared[k] = torch.cat(tensors, dim=0).to(device=self.device)
            else:
                prepared[k] = v.to(device=self.device)
        return prepared

    def _save_data_state(self, save_path: str):
        state = {
            "data_epoch": self._data_epoch,
            "data_iter_offset": self._data_iter_offset,
        }
        with open(os.path.join(save_path, "data_state.json"), "w") as f:
            json.dump(state, f)

    def save_checkpoint(
        self, save_path: str, step: int = 0, is_temporary: bool = False
    ) -> bool:
        pending = super().save_checkpoint(save_path, step, is_temporary=is_temporary)
        if self._rank == 0 and not is_temporary:
            self._save_data_state(save_path)
        return pending

    def _load_data_state(self, load_path: str):
        path = os.path.join(load_path, "data_state.json")
        if not os.path.exists(path):
            return
        with open(path, "r") as f:
            state = json.load(f)
        self._data_epoch = int(state.get("data_epoch", 0))
        self._data_iter_offset = int(state.get("data_iter_offset", 0))

        if hasattr(self.data_loader, "sampler") and hasattr(
            self.data_loader.sampler, "set_epoch"
        ):
            self.data_loader.sampler.set_epoch(self._data_epoch)

        self.data_iter = iter(self.data_loader)
        for _ in range(self._data_iter_offset):
            try:
                next(self.data_iter)
            except StopIteration:
                self._data_epoch += 1
                if hasattr(self.data_loader, "sampler") and hasattr(
                    self.data_loader.sampler, "set_epoch"
                ):
                    self.data_loader.sampler.set_epoch(self._data_epoch)
                self.data_iter = iter(self.data_loader)

    def load_checkpoint(self, load_path: str):
        super().load_checkpoint(load_path)
        if self.data_loader is not None:
            # run the eval model not to load data_loader ckpt
            self._load_data_state(load_path)

    def build_tokenizer(self):
        from transformers import AutoTokenizer

        raw_trust = self.cfg.actor.model.get("trust_remote_code", None)
        trust_remote_code = True if raw_trust is None else bool(raw_trust)
        tokenizer = AutoTokenizer.from_pretrained(
            self.cfg.actor.model.model_path,
            trust_remote_code=trust_remote_code,
        )
        # set the padding side to left for the tokenizer, QWEN 2.5 VL just use left padding
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    def build_dataloader(self, data_paths: list[str], eval_dataset: bool = False):
        if SupportedModel(self.cfg.actor.model.model_type) in self.SUPPORTED_MODELS:
            from torch.utils.data import DataLoader, DistributedSampler

            from rlinf.data.datasets.vlm import collate_fn, create_vlm_datasets

            # vlm sft before load dataloader should build the tokenizer
            if not hasattr(self, "tokenizer"):
                self.tokenizer = self.build_tokenizer()

            train_dataset, _ = create_vlm_datasets(
                self.cfg,
                self.tokenizer,
                data_paths=data_paths,
                eval_dataset=eval_dataset,
            )
            dataset_name = self.cfg.data.get("dataset_name", "robo2vlmsft")

            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                sampler = DistributedSampler(
                    train_dataset,
                    num_replicas=dist.get_world_size(),
                    rank=dist.get_rank(),
                    shuffle=self.cfg.data.get("shuffle", True),
                    seed=self.cfg.data.get("seed", 42),
                    drop_last=True,
                )
            else:
                sampler = None

            batch_size = (
                self.micro_batch_size
                if not eval_dataset
                else self.cfg.actor.get("eval_batch_size", 1)
            )
            data_loader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                sampler=sampler,
                shuffle=(sampler is None),
                num_workers=self.cfg.data.get("num_workers", 4),
                drop_last=True,
                collate_fn=collate_fn,
            )
            logging.info(
                f"Build data loader from {data_paths} with {len(train_dataset)} samples"
            )
            assert len(data_loader) != 0, (
                f"data_loader is not empty, please check the data_path {data_paths}"
            )

            data_config = {
                "dataset_name": dataset_name,
                "num_samples": len(train_dataset),
            }

            return data_loader, data_config

        else:
            raise KeyError(
                f"not support such model type {self.cfg.actor.model.model_type} for SFT right now."
            )

    def run_eval(self):
        self.clear_activation_offload_pool()
        if self._eval_mode != "loss":
            return super().run_eval()

        assert self.eval_data_loader is not None, "eval_data_loader is not set"
        eval_data_iter = iter(self.eval_data_loader)
        with self.worker_timer():
            self.model.eval()
            total_loss_sum = 0.0
            total_valid_tokens = 0
            with torch.no_grad():
                for batch in eval_data_iter:
                    loss, valid_tokens = self._forward_train_loss(batch)
                    if valid_tokens > 0:
                        total_loss_sum += float(loss.detach().item()) * valid_tokens
                        total_valid_tokens += valid_tokens
            reduced = all_reduce_dict(
                {
                    "loss_sum": total_loss_sum,
                    "valid_tokens": float(total_valid_tokens),
                },
                op=torch.distributed.ReduceOp.SUM,
            )
            if reduced["valid_tokens"] <= 0.0:
                self.log_warning(
                    "VLM SFT eval_mode='loss' found zero valid target tokens across "
                    "the evaluation split; reporting eval_loss=nan."
                )
                return {"eval_loss": float("nan")}
            return {
                "eval_loss": reduced["loss_sum"] / reduced["valid_tokens"],
            }

    def get_eval_model_output(self, batch: dict[str, Any]):
        # handle the input batch
        correct = 0
        input_ids = batch["prompt"].to(self.device)
        answers = batch["answer"]
        attention_mask = batch["attention_mask"].to(self.device, dtype=torch.long)
        multi_modal_inputs = self._prepare_multi_modal_inputs(
            batch.get("multi_modal_inputs")
        )

        eos_token_id = self.tokenizer.eos_token_id
        pad_token_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else (eos_token_id if eos_token_id is not None else 0)
        )

        with torch.no_grad():
            # use kv cache to generate the text
            # the generate_with_kv_cache() is more efficient than the generate() in utils.py
            generate_ids = generate_with_kv_cache(
                model=self.model,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
                amp_context=self.amp_context,
                input_ids=input_ids,
                attention_mask=attention_mask,
                multi_modal_inputs=multi_modal_inputs,
                max_new_tokens=self._eval_max_new_tokens,
            )

        # encode the generated text
        for i in range(len(answers)):
            new_token_ids = generate_ids[i, input_ids.shape[1] :]
            full_pred_text = self.tokenizer.decode(
                new_token_ids.tolist(), skip_special_tokens=False
            )

            pred_text = vlm_extract_answer(
                full_pred_text, self.cfg.actor.model.model_type
            )
            gold_text = answers[i]

            if gold_text is not None and (
                vlm_normalize_text(pred_text) == vlm_normalize_text(gold_text)
            ):
                correct += 1

        # eval model return the correct number of answers
        return correct

    def _get_fp32_lm_head(self) -> torch.nn.Linear | None:
        if not self._use_fp32_head:
            return None
        if not self._fp32_head_resolved:
            self._fp32_lm_head = resolve_chunked_fp32_lm_head(self.model)
            self._fp32_head_resolved = True
            if self._fp32_lm_head is None:
                self.log_warning(
                    "actor.use_fp32_head=True was requested, but the model's "
                    "output head is not eligible for chunked FP32 CE; falling "
                    "back to standard full-logit loss."
                )
        return self._fp32_lm_head

    def _forward_train_loss(self, batch: dict[str, Any]) -> tuple[torch.Tensor, int]:
        input_ids = batch["prompt"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device, dtype=torch.long)
        multi_modal_inputs = self._prepare_multi_modal_inputs(
            batch.get("multi_modal_inputs")
        )
        label_mask = batch["label_mask"].to(device=self.device, dtype=torch.bool)

        labels = input_ids.detach().clone().masked_fill(~attention_mask.bool(), -100)
        # label_mask masks prompt/non-assistant tokens so loss is computed only on targets
        labels = labels.masked_fill(label_mask, -100)
        valid_tokens = int((labels[:, 1:] != -100).sum().item())

        lm_head = self._get_fp32_lm_head()
        with self.amp_context, self.activation_offload_context():
            if lm_head is not None:
                loss = forward_chunked_fp32_ce_loss(
                    self.model,
                    labels=labels,
                    lm_head=lm_head,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    **multi_modal_inputs,
                )
            elif valid_tokens == 0:
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    **multi_modal_inputs,
                )
                loss = outputs.logits.reshape(-1)[:1].float().sum() * 0.0
            else:
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    use_cache=False,
                    **multi_modal_inputs,
                )
                loss = outputs.loss
        return loss, valid_tokens

    def get_train_model_output(
        self, batch: dict[str, Any]
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        loss, _ = self._forward_train_loss(batch)
        return loss, {"loss": loss.detach().item()}
