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

"""Online hierarchical difficulty-aware prompt sampler for async RL.

Tracks an online EMA score per generic subtask key (4-bucket weighting:
Frontier/Unvisited > Stretch > Mastered > Cold-Zero) plus per-sample
exponential-backoff cooldown on consecutive equal-reward groups.

Subtask keys are obtained strictly from generic dataset metadata:
1. ``dataset.get_subtask_keys()`` if the dataset exposes it;
2. ``row.meta["subtask_key"]`` or ``row["subtask_key"]``;
3. ``task_name`` or ``f"{suite}:t{task}"`` inside JSON-encoded ``answer``;
4. ``query_id`` prefix before the final ``"-"``;
5. fallback ``f"sample_{idx}"``.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from torch.utils.data import ConcatDataset, Subset

from rlinf.data.datasets.common.item import DatasetItem


@runtime_checkable
class _SubtaskKeyedDataset(Protocol):
    def get_subtask_keys(self) -> Sequence[str]: ...


@runtime_checkable
class _RawRowDataset(Protocol):
    data: Sequence[Any]


@dataclass(frozen=True)
class DifficultySamplerConfig:
    """Hyperparameters for :class:`DifficultySampler`."""

    enabled: bool = False
    ema_alpha: float = 0.3
    frontier_low: float = 0.10
    frontier_high: float = 0.85
    frontier_weight: float = 1.0
    stretch_weight: float = 0.45
    mastered_weight: float = 0.15
    cold_zero_weight: float = 0.10
    cold_zero_threshold: int = 3
    max_cooldown_steps: int = 16

    @classmethod
    def from_cfg(cls, raw: Any) -> "DifficultySamplerConfig":
        if not raw:
            return cls()
        return cls(
            enabled=bool(raw.get("enabled", False)),
            ema_alpha=float(raw.get("ema_alpha", 0.3)),
            frontier_low=float(raw.get("frontier_low", 0.10)),
            frontier_high=float(raw.get("frontier_high", 0.85)),
            frontier_weight=float(raw.get("frontier_weight", 1.0)),
            stretch_weight=float(raw.get("stretch_weight", 0.45)),
            mastered_weight=float(raw.get("mastered_weight", 0.15)),
            cold_zero_weight=float(raw.get("cold_zero_weight", 0.10)),
            cold_zero_threshold=max(1, int(raw.get("cold_zero_threshold", 3))),
            max_cooldown_steps=max(1, int(raw.get("max_cooldown_steps", 16))),
        )


def _iter_dataset_rows(dataset: Any, num_samples: int) -> list[Any]:
    """Read raw metadata rows without re-tokenizing prompts when ``.data`` exists."""
    if (
        isinstance(dataset, _RawRowDataset)
        and isinstance(dataset.data, Sequence)
        and len(dataset.data) == num_samples
    ):
        return list(dataset.data)
    if (
        isinstance(dataset, ConcatDataset)
        and sum(len(child) for child in dataset.datasets) == num_samples
    ):
        rows: list[Any] = []
        for child in dataset.datasets:
            rows.extend(_iter_dataset_rows(child, len(child)))
        return rows
    if (
        isinstance(dataset, Subset)
        and len(dataset.indices) == num_samples
        and isinstance(dataset.dataset, _RawRowDataset)
        and isinstance(dataset.dataset.data, Sequence)
    ):
        return [dataset.dataset.data[int(idx)] for idx in dataset.indices]
    return [dataset[i] for i in range(num_samples)]


def _extract_subtask_key(row: Any, fallback_idx: int) -> str:
    """Resolve a generic subtask grouping key from one dataset item or raw dict."""
    if isinstance(row, Mapping):
        if row.get("subtask_key"):
            return str(row["subtask_key"])
        meta = row.get("meta")
        if isinstance(meta, Mapping) and meta.get("subtask_key"):
            return str(meta["subtask_key"])
        answer = row.get("answer")
        query_id = row.get("query_id")
    elif isinstance(row, DatasetItem):
        meta = row.meta
        if isinstance(meta, Mapping) and meta.get("subtask_key"):
            return str(meta["subtask_key"])
        answer = row.answer
        query_id = meta.get("query_id") if isinstance(meta, Mapping) else None
    else:
        return f"sample_{fallback_idx}"

    if isinstance(answer, list) and answer:
        answer = answer[0]
    parsed = None
    if isinstance(answer, dict):
        parsed = answer
    elif isinstance(answer, str) and answer.startswith("{"):
        try:
            candidate = json.loads(answer)
            if isinstance(candidate, dict):
                parsed = candidate
        except ValueError:
            parsed = None
    if parsed is not None:
        if parsed.get("subtask_key"):
            return str(parsed["subtask_key"])
        if parsed.get("task_name"):
            return str(parsed["task_name"])
        if parsed.get("suite") is not None and parsed.get("task") is not None:
            return f"{parsed['suite']}:t{parsed['task']}"

    if isinstance(query_id, str) and query_id:
        return query_id.rsplit("-", 1)[0]
    return f"sample_{fallback_idx}"


class DifficultySampler:
    """Frontier-weighted hierarchical sampler with per-sample equal-reward cooldown."""

    def __init__(
        self,
        dataset: Any,
        config: DifficultySamplerConfig,
        *,
        seed: int = 1,
    ) -> None:
        self.config = config
        self.dataset = dataset
        self._rng = random.Random(int(seed))
        self.num_samples = len(dataset)
        if self.num_samples <= 0:
            raise ValueError("DifficultySampler requires a non-empty dataset.")

        if isinstance(dataset, _SubtaskKeyedDataset):
            keys = [str(k) for k in dataset.get_subtask_keys()]
            if len(keys) != self.num_samples:
                raise ValueError(
                    f"dataset.get_subtask_keys() returned {len(keys)} keys for "
                    f"{self.num_samples} samples."
                )
        else:
            rows = _iter_dataset_rows(dataset, self.num_samples)
            keys = [_extract_subtask_key(row, idx) for idx, row in enumerate(rows)]

        self._idx_to_subtask: list[str] = keys
        self._subtask_to_indices: dict[str, list[int]] = {}
        for idx, subtask in enumerate(keys):
            self._subtask_to_indices.setdefault(subtask, []).append(idx)
        self._subtasks: list[str] = sorted(self._subtask_to_indices)

        self._task_ema: dict[str, float] = {}
        self._task_visits: dict[str, int] = {}
        self._task_zero_streak: dict[str, int] = {}
        self._sample_equal_streak: dict[int, int] = {}
        self._sample_cooldown_until: dict[int, int] = {}
        self._total_sampled = 0

    def _task_weight(self, subtask: str) -> float:
        cfg = self.config
        if self._task_visits.get(subtask, 0) == 0:
            return cfg.frontier_weight
        p = self._task_ema[subtask]
        zero_streak = self._task_zero_streak.get(subtask, 0)
        if p <= 1e-6 and zero_streak >= cfg.cold_zero_threshold:
            return cfg.cold_zero_weight
        if cfg.frontier_low <= p <= cfg.frontier_high:
            return cfg.frontier_weight
        if p < cfg.frontier_low:
            return cfg.stretch_weight
        return cfg.mastered_weight

    def sample_weight(self, sample_idx: int) -> float:
        """Positive issue-time subtask weight used for IPW-debiased step metrics."""
        if 0 <= sample_idx < self.num_samples:
            w = float(self._task_weight(self._idx_to_subtask[sample_idx]))
            if w > 1e-8:
                return w
        return 1.0

    def sample_index(self, current_step: int) -> int:
        """Draw one dataset index prioritizing the learning frontier and skipping cooled seeds."""
        eligible_tasks: list[str] = []
        eligible_weights: list[float] = []
        eligible_pools: list[list[int]] = []

        for subtask in self._subtasks:
            ready = [
                idx
                for idx in self._subtask_to_indices[subtask]
                if self._sample_cooldown_until.get(idx, 0) <= current_step
            ]
            if ready:
                eligible_tasks.append(subtask)
                eligible_weights.append(self._task_weight(subtask))
                eligible_pools.append(ready)

        if not eligible_tasks:
            eligible_tasks = self._subtasks
            eligible_weights = [self._task_weight(st) for st in eligible_tasks]
            eligible_pools = [self._subtask_to_indices[st] for st in eligible_tasks]

        chosen_pos = self._rng.choices(
            range(len(eligible_tasks)), weights=eligible_weights, k=1
        )[0]
        self._total_sampled += 1
        return self._rng.choice(eligible_pools[chosen_pos])

    def record_outcome(
        self,
        sample_idx: int,
        scores: Sequence[float] | None,
        current_step: int,
    ) -> None:
        """Update subtask EMA and sample cooldown from a completed group's scores."""
        if not (0 <= sample_idx < self.num_samples) or not scores:
            return
        vals = [float(v) for v in scores]
        mean_score = sum(vals) / len(vals)
        all_equal = (max(vals) - min(vals)) <= 1e-6
        subtask = self._idx_to_subtask[sample_idx]

        alpha = self.config.ema_alpha
        if subtask not in self._task_ema:
            self._task_ema[subtask] = mean_score
        else:
            self._task_ema[subtask] = (1.0 - alpha) * self._task_ema[
                subtask
            ] + alpha * mean_score
        self._task_visits[subtask] = self._task_visits.get(subtask, 0) + 1
        if all_equal and mean_score <= 1e-6:
            self._task_zero_streak[subtask] = self._task_zero_streak.get(subtask, 0) + 1
        else:
            self._task_zero_streak[subtask] = 0

        if all_equal:
            streak = self._sample_equal_streak.get(sample_idx, 0) + 1
            self._sample_equal_streak[sample_idx] = streak
            if streak >= self.config.cold_zero_threshold:
                backoff = min(
                    2 ** (streak - self.config.cold_zero_threshold),
                    self.config.max_cooldown_steps,
                )
                self._sample_cooldown_until[sample_idx] = current_step + backoff
        else:
            self._sample_equal_streak.pop(sample_idx, None)
            self._sample_cooldown_until.pop(sample_idx, None)

    def metrics(self, current_step: int) -> dict[str, float]:
        """Return online difficulty-bucket summary metrics."""
        cfg = self.config
        valid_subtasks = set(self._subtask_to_indices)
        cooling = sum(
            1
            for idx, until in self._sample_cooldown_until.items()
            if 0 <= idx < self.num_samples and until > current_step
        )
        mastered = frontier = stretch = cold_zero = 0
        active_emas: list[float] = []
        for subtask, ema in self._task_ema.items():
            if subtask not in valid_subtasks:
                continue
            p_val = float(ema)
            active_emas.append(p_val)
            zero_streak = self._task_zero_streak.get(subtask, 0)
            if p_val <= 1e-6 and zero_streak >= cfg.cold_zero_threshold:
                cold_zero += 1
            elif cfg.frontier_low <= p_val <= cfg.frontier_high:
                frontier += 1
            elif p_val < cfg.frontier_low:
                stretch += 1
            else:
                mastered += 1

        total_subtasks = len(self._subtasks)
        visited_active = max(
            len(active_emas),
            sum(
                1
                for st, v in self._task_visits.items()
                if st in valid_subtasks and v > 0
            ),
        )
        return {
            "cooling_samples": float(cooling),
            "population_ema_mean": (
                float(sum(active_emas) / len(active_emas)) if active_emas else 0.0
            ),
            "mastered_subtasks": float(mastered),
            "frontier_subtasks": float(frontier),
            "stretch_subtasks": float(stretch),
            "cold_zero_subtasks": float(cold_zero),
            "visited_subtasks": float(visited_active),
            "total_subtasks": float(total_subtasks),
            "mastered_ratio": (
                float(mastered / total_subtasks) if total_subtasks > 0 else 0.0
            ),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "rng_state": self._rng.getstate(),
            "task_ema": dict(self._task_ema),
            "task_visits": dict(self._task_visits),
            "task_zero_streak": dict(self._task_zero_streak),
            "sample_equal_streak": dict(self._sample_equal_streak),
            "sample_cooldown_until": dict(self._sample_cooldown_until),
            "total_sampled": self._total_sampled,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "rng_state" in state:
            self._rng.setstate(state["rng_state"])
        valid_subtasks = set(self._subtask_to_indices)
        raw_ema = state.get("task_ema") or {}
        raw_visits = state.get("task_visits") or {}
        raw_zero = state.get("task_zero_streak") or {}
        saved_subtasks = (
            {str(k) for k in raw_ema}
            | {str(k) for k in raw_visits}
            | {str(k) for k in raw_zero}
        )
        # Keep only subtasks present in the current dataset so curriculum
        # transitions preserve shared EMAs without leaking retired subtasks.
        self._task_ema = {
            str(k): float(v) for k, v in raw_ema.items() if str(k) in valid_subtasks
        }
        self._task_visits = {
            str(k): int(v) for k, v in raw_visits.items() if str(k) in valid_subtasks
        }
        self._task_zero_streak = {
            str(k): int(v) for k, v in raw_zero.items() if str(k) in valid_subtasks
        }
        raw_eq = state.get("sample_equal_streak") or {}
        raw_cd = state.get("sample_cooldown_until") or {}
        retired_present = not saved_subtasks.issubset(valid_subtasks)
        index_oob = any(
            int(k) < 0 or int(k) >= self.num_samples
            for k in (*raw_eq.keys(), *raw_cd.keys())
        )
        if retired_present or index_oob:
            self._sample_equal_streak = {}
            self._sample_cooldown_until = {}
        else:
            self._sample_equal_streak = {int(k): int(v) for k, v in raw_eq.items()}
            self._sample_cooldown_until = {int(k): int(v) for k, v in raw_cd.items()}
        self._total_sampled = int(state.get("total_sampled", 0))
