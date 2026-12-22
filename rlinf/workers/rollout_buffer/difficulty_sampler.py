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

"""Online hierarchical difficulty-aware prompt sampler for heterogeneous multi-env RL.

Designed to be toggled on/off via ``rollout_buffer.difficulty_sampler.enabled``:
- When enabled: tracks EMA success rate per ``task_name`` (4-bucket frontier
  weighting: Frontier/Unvisited > Stretch > Mastered > Cold-Zero) plus per-sample
  (``sample_idx`` / ``query_id``) exponential backoff cooldown on consecutive
  all-0 or all-1 equal-reward drops.
- When disabled: ``RolloutBuffer`` falls back to standard uniform random sampling
  over each active Stage environment's dataset.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class DifficultySamplerConfig:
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


_LIBERO_STANDARD_BASE_SUITES: frozenset[str] = frozenset(
    {"libero_spatial", "libero_object", "libero_goal", "libero_10"}
)
_LIBERO_PRO_PERTURB_SUFFIXES: tuple[str, ...] = ("_task", "_swap", "_lan", "_object")
_ORDERED_SUBSUITE_TAGS: tuple[str, ...] = (
    "stage1",
    "stage2",
    "stage3",
    "franka",
    "agilex",
    "base",
    "pro",
    "libero_10",
)


def _extract_answer_and_qid(row: Any) -> tuple[Any, str | None]:
    """Extract ``(answer, query_id)`` from either a raw dict row or a ``DatasetItem`` dataclass."""
    if isinstance(row, dict):
        qid = row.get("query_id")
        return row.get("answer"), (qid if isinstance(qid, str) and qid else None)
    answer = getattr(row, "answer", None)
    qid = getattr(row, "query_id", None)
    if not (isinstance(qid, str) and qid):
        meta = getattr(row, "meta", None)
        if isinstance(meta, dict):
            cand_q = meta.get("query_id")
            if isinstance(cand_q, str) and cand_q:
                qid = cand_q
        else:
            qid = None
    return answer, qid


def _iter_dataset_rows(sub_dataset: Any, num_samples: int) -> list[Any]:
    """Extract raw metadata rows without re-tokenizing prompts when ``.data`` is available."""
    raw_items = getattr(sub_dataset, "data", None)
    if isinstance(raw_items, Sequence) and len(raw_items) == num_samples:
        return list(raw_items)
    child_datasets = getattr(sub_dataset, "datasets", None)
    if (
        isinstance(child_datasets, Sequence)
        and sum(len(d) for d in child_datasets) == num_samples
    ):
        out: list[Any] = []
        for child in child_datasets:
            out.extend(_iter_dataset_rows(child, len(child)))
        return out
    parent_ds = getattr(sub_dataset, "dataset", None)
    subset_indices = getattr(sub_dataset, "indices", None)
    if (
        parent_ds is not None
        and isinstance(subset_indices, Sequence)
        and len(subset_indices) == num_samples
    ):
        parent_raw = getattr(parent_ds, "data", None)
        if isinstance(parent_raw, Sequence):
            return [parent_raw[int(idx)] for idx in subset_indices]
    return [sub_dataset[i] for i in range(num_samples)]


def _infer_subsuite_tags(subtask: str, row: Any = None) -> set[str]:
    """Classify a subtask key (and optional dataset row) into curriculum subsuite tags."""
    tags: set[str] = set()
    low = subtask.strip().lower()

    # 1. RoboPaint curriculum stages (stage1 / stage2 / stage3)
    for stg in ("stage1", "stage2", "stage3"):
        if (
            low == stg
            or low.startswith((f"{stg}_", f"{stg}-", f"{stg}:", f"{stg}/"))
            or f":{stg}:" in low
        ):
            tags.add(stg)

    # 2. RoboUniverse robot embodiments (franka / agilex)
    for rob in ("franka", "agilex"):
        if low == rob or low.startswith(
            (f"{rob}:", f"{rob}_", f"{rob}-", f"{rob}/", f"robouniverse-{rob}")
        ):
            tags.add(rob)

    # 3. LIBERO / LIBERO-PRO suites (base 4 suites vs pro 16 perturbations vs libero_10 family)
    if low.startswith("libero_"):
        suite = low.split(":", 1)[0]
        if "-t" in suite:
            suite = suite.split("-t", 1)[0]
        if suite in _LIBERO_STANDARD_BASE_SUITES:
            tags.add("base")
        elif suite.endswith(_LIBERO_PRO_PERTURB_SUFFIXES):
            tags.add("pro")
        if suite == "libero_10" or suite.startswith("libero_10_"):
            tags.add("libero_10")

    # 4. Optional dataset row metadata fallback (supports both dict and DatasetItem)
    if row is not None:
        answer, _ = _extract_answer_and_qid(row)
        if isinstance(answer, list) and answer:
            answer = answer[0]
        parsed: dict[str, Any] | None = None
        if isinstance(answer, str):
            try:
                cand = json.loads(answer)
                if isinstance(cand, dict):
                    parsed = cand
            except Exception:
                parsed = None
        elif isinstance(answer, dict):
            parsed = answer
        if parsed is not None:
            stg_val = parsed.get("stage")
            if stg_val in (1, 2, 3, "1", "2", "3"):
                tags.add(f"stage{int(stg_val)}")
            ref_img = parsed.get("reference_image")
            if isinstance(ref_img, str):
                first_dir = ref_img.partition("/")[0].strip().lower()
                if first_dir in {"stage1", "stage2", "stage3"}:
                    tags.add(first_dir)
            rob_val = str(parsed.get("robot", "")).strip().lower()
            if rob_val in {"franka", "agilex"}:
                tags.add(rob_val)
            suite_val = parsed.get("suite")
            if isinstance(suite_val, str) and suite_val.strip().lower().startswith(
                "libero_"
            ):
                s_low = suite_val.strip().lower()
                if s_low in _LIBERO_STANDARD_BASE_SUITES:
                    tags.add("base")
                elif s_low.endswith(_LIBERO_PRO_PERTURB_SUFFIXES):
                    tags.add("pro")
                if s_low == "libero_10" or s_low.startswith("libero_10_"):
                    tags.add("libero_10")

    return tags


def _extract_subtask_name(row: Any, fallback_idx: int) -> str:
    """Extract canonical subtask key (task_name or suite:task) from a dataset item."""
    if row is not None:
        answer, qid = _extract_answer_and_qid(row)
        if isinstance(answer, list) and answer:
            answer = answer[0]
        if isinstance(answer, str):
            try:
                parsed = json.loads(answer)
                if isinstance(parsed, dict):
                    if parsed.get("task_name"):
                        return str(parsed["task_name"])
                    if (
                        parsed.get("suite") is not None
                        and parsed.get("task") is not None
                    ):
                        return f"{parsed['suite']}:t{parsed['task']}"
            except Exception:
                pass
        elif isinstance(answer, dict):
            if answer.get("task_name"):
                return str(answer["task_name"])
            if answer.get("suite") is not None and answer.get("task") is not None:
                return f"{answer['suite']}:t{answer['task']}"
        if isinstance(qid, str) and qid:
            return qid.rsplit("-", 1)[0]
    return f"sample_{fallback_idx}"


class HierarchicalDifficultySampler:
    """Per-environment hierarchical frontier sampler with checkpoint serialization."""

    def __init__(
        self,
        sub_dataset: Any,
        config: DifficultySamplerConfig,
        *,
        seed: int = 1,
    ) -> None:
        self.config = config
        self.dataset = sub_dataset
        self._rng = random.Random(int(seed))
        self.num_samples = len(sub_dataset)
        if self.num_samples <= 0:
            raise ValueError(
                "HierarchicalDifficultySampler requires a nonempty dataset"
            )

        # Map dataset index -> subtask bucket and subtask -> list of dataset indices.
        self._idx_to_subtask: list[str] = []
        self._subtask_to_indices: dict[str, list[int]] = {}
        self._subtask_tags: dict[str, set[str]] = {}
        self._dataset_subsuite_tags: set[str] = set()
        rows = _iter_dataset_rows(sub_dataset, self.num_samples)
        for i, row in enumerate(rows):
            st = _extract_subtask_name(row, i)
            self._idx_to_subtask.append(st)
            self._subtask_to_indices.setdefault(st, []).append(i)
            row_tags = _infer_subsuite_tags(st, row)
            if row_tags:
                self._subtask_tags.setdefault(st, set()).update(row_tags)
                self._dataset_subsuite_tags.update(row_tags)
        self._subtasks: list[str] = sorted(self._subtask_to_indices.keys())

        # Per-subtask online EMA statistics.
        self._task_ema: dict[str, float] = {}
        self._task_visits: dict[str, int] = {}
        self._task_zero_streak: dict[str, int] = {}

        # Per-sample (query_id / dataset index) consecutive equal-reward cooldown.
        self._sample_equal_streak: dict[int, int] = {}
        self._sample_cooldown_until: dict[int, int] = {}
        self._total_sampled = 0

    def _task_weight(self, subtask: str) -> float:
        cfg = self.config
        visits = self._task_visits.get(subtask, 0)
        if visits == 0:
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
        """Return positive issue-time subtask sampling weight w_g > 0 for IPW debiasing."""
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

        for st in self._subtasks:
            indices = self._subtask_to_indices[st]
            ready = [
                idx
                for idx in indices
                if self._sample_cooldown_until.get(idx, 0) <= current_step
            ]
            if ready:
                eligible_tasks.append(st)
                eligible_weights.append(self._task_weight(st))
                eligible_pools.append(ready)

        if not eligible_tasks:
            # All samples currently in cooldown: relax cooldown and sample by task weight.
            eligible_tasks = self._subtasks
            eligible_weights = [self._task_weight(st) for st in eligible_tasks]
            eligible_pools = [self._subtask_to_indices[st] for st in eligible_tasks]

        chosen_pos = self._rng.choices(
            range(len(eligible_tasks)), weights=eligible_weights, k=1
        )[0]
        pool = eligible_pools[chosen_pos]
        self._total_sampled += 1
        return self._rng.choice(pool)

    def record_outcome(
        self,
        sample_idx: int,
        rewards: Sequence[float] | None,
        current_step: int,
    ) -> None:
        """Update task EMA and sample cooldown from a completed group's rewards."""
        if not (0 <= sample_idx < self.num_samples) or not rewards:
            return
        vals = [float(r) for r in rewards]
        mean_r = sum(vals) / len(vals)
        all_equal = (max(vals) - min(vals)) <= 1e-6
        subtask = self._idx_to_subtask[sample_idx]

        # Update task-level EMA.
        alpha = self.config.ema_alpha
        if subtask not in self._task_ema:
            self._task_ema[subtask] = mean_r
        else:
            self._task_ema[subtask] = (1.0 - alpha) * self._task_ema[
                subtask
            ] + alpha * mean_r
        self._task_visits[subtask] = self._task_visits.get(subtask, 0) + 1
        if all_equal and mean_r <= 1e-6:
            self._task_zero_streak[subtask] = self._task_zero_streak.get(subtask, 0) + 1
        else:
            self._task_zero_streak[subtask] = 0

        # Update sample-level exponential backoff cooldown on consecutive equal-reward drops.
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
        cfg = self.config
        valid_subtasks = set(self._subtask_to_indices.keys())
        cooling = sum(
            1
            for idx, until in self._sample_cooldown_until.items()
            if 0 <= idx < self.num_samples and until > current_step
        )
        mastered = 0
        frontier = 0
        stretch = 0
        cold_zero = 0
        active_emas: list[float] = []
        subsuite_buckets: dict[str, list[float]] = {}
        subtask_tags = getattr(self, "_subtask_tags", {})
        dataset_tags = set(getattr(self, "_dataset_subsuite_tags", ()))

        for st, p in self._task_ema.items():
            if st not in valid_subtasks:
                continue
            p_val = float(p)
            active_emas.append(p_val)
            zero_streak = self._task_zero_streak.get(st, 0)
            if p_val <= 1e-6 and zero_streak >= cfg.cold_zero_threshold:
                cold_zero += 1
            elif cfg.frontier_low <= p_val <= cfg.frontier_high:
                frontier += 1
            elif p_val < cfg.frontier_low:
                stretch += 1
            else:
                mastered += 1

            tags = set(subtask_tags.get(st, ())) | _infer_subsuite_tags(st)
            for tag in tags:
                subsuite_buckets.setdefault(tag, []).append(p_val)

        total_subtasks = len(self._subtasks)
        visited_active = sum(
            1 for st, v in self._task_visits.items() if st in valid_subtasks and v > 0
        )
        if visited_active < len(active_emas):
            visited_active = len(active_emas)
        pop_ema_mean = (
            float(sum(active_emas) / len(active_emas)) if active_emas else 0.0
        )
        out: dict[str, float] = {
            "cooling_samples": float(cooling),
            "population_ema_mean": pop_ema_mean,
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
        active_tags = dataset_tags | set(subsuite_buckets.keys())
        for tag in _ORDERED_SUBSUITE_TAGS:
            if tag in active_tags:
                vals = subsuite_buckets.get(tag)
                out[f"subsuite_ema/{tag}"] = (
                    float(sum(vals) / len(vals)) if vals else 0.0
                )
        return out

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
        valid_subtasks = set(self._subtask_to_indices.keys())
        raw_ema = state.get("task_ema", {}) or {}
        raw_visits = state.get("task_visits", {}) or {}
        raw_zero = state.get("task_zero_streak", {}) or {}
        saved_subtasks = (
            {str(k) for k in raw_ema}
            | {str(k) for k in raw_visits}
            | {str(k) for k in raw_zero}
        )
        # Retain only subtasks present in the current Stage dataset so sliding
        # curricula (e.g. RoboPaint S1+S2 -> S2+S3) preserve S2 EMAs without
        # leaking retired S1 subtasks into population_ema_mean or mastered_ratio.
        self._task_ema = {
            str(k): float(v) for k, v in raw_ema.items() if str(k) in valid_subtasks
        }
        self._task_visits = {
            str(k): int(v) for k, v in raw_visits.items() if str(k) in valid_subtasks
        }
        self._task_zero_streak = {
            str(k): int(v) for k, v in raw_zero.items() if str(k) in valid_subtasks
        }
        raw_eq = state.get("sample_equal_streak", {}) or {}
        raw_cd = state.get("sample_cooldown_until", {}) or {}
        retired_subtasks_present = not saved_subtasks.issubset(valid_subtasks)
        index_out_of_range = any(
            int(k) < 0 or int(k) >= self.num_samples
            for k in (*raw_eq.keys(), *raw_cd.keys())
        )
        if retired_subtasks_present or index_out_of_range:
            # Dataset row indices shifted across curriculum stages: drop raw
            # integer index cooldowns so newly introduced tasks are never
            # falsely placed into cooldown.
            self._sample_equal_streak = {}
            self._sample_cooldown_until = {}
        else:
            self._sample_equal_streak = {int(k): int(v) for k, v in raw_eq.items()}
            self._sample_cooldown_until = {int(k): int(v) for k, v in raw_cd.items()}
        self._total_sampled = int(state.get("total_sampled", 0))
