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

"""OSWorld task manifest dataset for RLinf async rollout training."""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Optional

import torch
from omegaconf import DictConfig
from torch.utils.data import Dataset

from rlinf.data.datasets.common.item import DatasetItem
from rlinf.utils.torch_functionals import batch_pad_to_fixed_len

logger = logging.getLogger(__name__)


class OSWorldTaskDataset(Dataset):
    """Load OSWorld task configs from a domain-to-task-ID manifest JSON.

    Each item returns a standard :class:`DatasetItem` whose ``answer`` carries
    the serialized JSON task specification (``domain``, ``task_id``,
    ``task_config``) so ``RolloutBufferWorker`` and ``collate_fn`` route tasks
    to :class:`OSWorldAgentLoopWorker` without any custom buffer hooks.
    """

    def __init__(
        self,
        manifest_path: str,
        examples_dir: str,
        config: DictConfig,
        tokenizer: Any,
        *,
        exclude_proxy: bool = True,
        domains: Optional[list[str]] = None,
        max_tasks: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.manifest_path = manifest_path
        self.examples_dir = examples_dir
        self.tokenizer = tokenizer
        self.max_prompt_length = int(config.data.max_prompt_length)
        self.exclude_proxy = bool(exclude_proxy)
        self.pad_token_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )

        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        if not isinstance(manifest, dict):
            raise ValueError(
                f"OSWorld manifest {manifest_path!r} must map domain -> list[task_id]."
            )

        domain_filter = set(domains) if domains else None
        tasks: list[dict[str, Any]] = []
        skipped_proxy = 0
        for domain in sorted(manifest):
            if domain_filter is not None and domain not in domain_filter:
                continue
            task_ids = manifest[domain]
            if not isinstance(task_ids, list):
                raise ValueError(
                    f"OSWorld manifest entry for domain {domain!r} must be a list."
                )
            for task_id in task_ids:
                task_file = os.path.join(examples_dir, domain, f"{task_id}.json")
                with open(task_file, encoding="utf-8") as task_handle:
                    task_config = json.load(task_handle)
                if self.exclude_proxy and task_config.get("proxy", False):
                    skipped_proxy += 1
                    continue
                tasks.append(
                    {
                        "domain": domain,
                        "task_id": task_id,
                        "task_config": task_config,
                    }
                )
                if max_tasks is not None and len(tasks) >= max_tasks:
                    break
            if max_tasks is not None and len(tasks) >= max_tasks:
                break

        if not tasks:
            raise ValueError(
                f"No OSWorld tasks loaded from {manifest_path!r} "
                f"(exclude_proxy={self.exclude_proxy}, domains={domains!r})."
            )
        self.tasks = tasks
        logger.info(
            "Loaded %d OSWorld tasks from %s (skipped_proxy=%d).",
            len(self.tasks),
            manifest_path,
            skipped_proxy,
        )

    def __len__(self) -> int:
        return len(self.tasks)

    def __getitem__(self, idx: int) -> DatasetItem:
        entry = self.tasks[idx]
        instruction = str(entry["task_config"].get("instruction", ""))
        prompt_ids = self.tokenizer.encode(instruction, add_special_tokens=False)
        if not prompt_ids:
            prompt_ids = [self.pad_token_id]
        prompt_ids = prompt_ids[: self.max_prompt_length]
        prompt_tensor = torch.tensor(prompt_ids, dtype=torch.long)
        padded_prompt = batch_pad_to_fixed_len(
            prompt_tensor.unsqueeze(0),
            max_batch_len=self.max_prompt_length,
            pad_token=self.pad_token_id,
            left_pad=True,
        ).squeeze(0)
        return DatasetItem(
            prompt=padded_prompt,
            length=len(prompt_ids),
            answer=json.dumps(entry, ensure_ascii=False),
            idx=idx,
            prompt_text=instruction,
            meta={"domain": entry["domain"], "task_id": entry["task_id"]},
        )
