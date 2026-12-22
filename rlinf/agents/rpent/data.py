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

"""Dataset wrappers exposing RPent multi-environment task pools generically."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from omegaconf import DictConfig
from torch.utils.data import Dataset

from rlinf.data.datasets.reasoning import create_reasoning_datasets
from rlinf.data.datasets.reasoning.dataset import ReasoningDataset

from .episodes import RPentSimulatorSpec, parse_rpent_simulators


def _rpent_subtask_key(row: Mapping[str, Any], fallback_idx: int) -> str:
    """Resolve canonical RPent subtask grouping key for ``DifficultySampler``."""
    answer = row.get("answer")
    if isinstance(answer, list) and answer:
        answer = answer[0]
    parsed: dict[str, Any] | None = None
    if isinstance(answer, str):
        try:
            cand = json.loads(answer)
            if isinstance(cand, dict):
                parsed = cand
        except ValueError:
            parsed = None
    elif isinstance(answer, dict):
        parsed = answer
    if parsed is not None:
        if parsed.get("task_name"):
            return str(parsed["task_name"])
        if parsed.get("suite") is not None and parsed.get("task") is not None:
            return f"{parsed['suite']}:t{parsed['task']}"
    qid = row.get("query_id")
    if isinstance(qid, str) and qid:
        return qid.rsplit("-", 1)[0] if "-" in qid else qid
    return f"sample_{fallback_idx}"


class RPentTaskDataset(ReasoningDataset):
    """Single-environment RPent task dataset with canonical subtask keys."""

    def get_subtask_keys(self) -> list[str]:
        return [_rpent_subtask_key(row, idx) for idx, row in enumerate(self.data)]


class RPentMultiTaskDataset(Dataset):
    """Multi-environment dataset exposing ``task_datasets`` to ``RolloutBuffer``.

    ``RolloutBuffer`` discovers per-task datasets purely through the generic
    ``task_datasets: dict[str, Dataset]`` attribute without importing RPent.
    """

    def __init__(self, task_datasets: Mapping[str, RPentTaskDataset]) -> None:
        super().__init__()
        if not task_datasets:
            raise ValueError("RPentMultiTaskDataset requires at least one task dataset")
        self.task_datasets: dict[str, RPentTaskDataset] = dict(task_datasets)
        self._offsets: list[tuple[str, int, int]] = []
        total = 0
        for name, ds in self.task_datasets.items():
            end = total + len(ds)
            self._offsets.append((name, total, end))
            total = end
        self._total = total

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, idx: int) -> Any:
        if idx < 0:
            idx += self._total
        for name, start, end in self._offsets:
            if start <= idx < end:
                return self.task_datasets[name][idx - start]
        raise IndexError(f"Index {idx} out of range for size {self._total}")


def create_rpent_datasets(
    cfg: DictConfig,
    tokenizer,
    simulators: Mapping[str, RPentSimulatorSpec] | None = None,
) -> tuple[Dataset, Dataset | None]:
    """Build RPent multi-environment or single-dataset training/validation splits."""
    specs = parse_rpent_simulators(cfg) if simulators is None else dict(simulators)
    if not specs:
        return create_reasoning_datasets(cfg, tokenizer)

    task_datasets: dict[str, RPentTaskDataset] = {}
    for name, spec in specs.items():
        ds = RPentTaskDataset(spec.train_data_paths, cfg, tokenizer)
        if len(ds) < 1:
            raise ValueError(f"RPent task pool {name!r} is empty")
        task_datasets[name] = ds

    val_paths = cfg.data.get("val_data_paths")
    val_ds = RPentTaskDataset(val_paths, cfg, tokenizer) if val_paths else None
    return RPentMultiTaskDataset(task_datasets), val_ds
