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

"""Reusable weighted-mixture dataset with deterministic epoch-seeded sampling."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from torch.utils.data import Dataset

from rlinf.data.datasets.common.seed import safe_hash
from rlinf.utils.logging import get_logger


@runtime_checkable
class SizedDataset(Protocol):
    """Protocol for map-style datasets supporting length and indexing."""

    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> Any: ...


class WeightedMixtureDataset(Dataset):
    """Weighted sample-level mixture over multiple homogeneous datasets.

    In ``train`` mode, each ``(epoch, index, seed)`` deterministically selects
    a source dataset and sample index via ``safe_hash``. In ``eval`` mode,
    ``eval_concat=True`` concatenates all non-empty sources deterministically
    without resampling, while ``eval_concat=False`` performs fixed-index
    weighted sampling.
    """

    mixture_name = "WeightedMixtureDataset"

    def __init__(
        self,
        datasets: Sequence[tuple[SizedDataset, float]]
        | Mapping[str, tuple[SizedDataset, float]],
        mode: Literal["train", "eval"] = "train",
        balance_dataset_weights: bool = True,
        seed: int = 42,
        *,
        tag_source: bool = False,
        eval_concat: bool = True,
    ) -> None:
        """Initialize the weighted mixture.

        Args:
            datasets: Sequence of ``(dataset, weight)`` pairs or a mapping of
                ``{source_name: (dataset, weight)}``.
            mode: ``"train"`` or ``"eval"``.
            balance_dataset_weights: When ``True``, multiply each raw weight by
                its dataset length before normalizing probabilities.
            seed: Base random seed combined with ``(epoch, index)``.
            tag_source: When ``True`` and a returned item is a mapping, attach
                ``"_source": source_name`` on a shallow copy of the item.
            eval_concat: When ``True`` and ``mode == "eval"``, iterate over the
                deterministic concatenation of all datasets instead of sampling.
        """
        if mode not in ("train", "eval"):
            raise ValueError(f"Expected mode to be 'train' or 'eval', got {mode!r}.")

        named_entries: list[tuple[str, SizedDataset, float]] = []
        if isinstance(datasets, Mapping):
            for name, (ds, weight) in datasets.items():
                named_entries.append((str(name), ds, weight))
        else:
            for idx, (ds, weight) in enumerate(datasets):
                named_entries.append((f"source_{idx}", ds, weight))

        valid_entries: list[tuple[str, SizedDataset, float]] = []
        for name, ds, raw_weight in named_entries:
            if (
                isinstance(raw_weight, bool)
                or not isinstance(raw_weight, (int, float, np.number))
                or not math.isfinite(float(raw_weight))
                or float(raw_weight) <= 0
            ):
                raise ValueError(
                    f"Expected finite positive weight for dataset '{name}', "
                    f"got {raw_weight!r}."
                )
            if len(ds) == 0:
                get_logger().warning(
                    "%s: skipping empty dataset '%s'.", self.mixture_name, name
                )
                continue
            valid_entries.append((name, ds, float(raw_weight)))

        if not valid_entries:
            raise ValueError(
                f"Expected at least one non-empty dataset in {self.mixture_name}, "
                "got 0."
            )

        self._source_names = [name for name, _, _ in valid_entries]
        self.datasets = [ds for _, ds, _ in valid_entries]
        self._raw_weights = np.array(
            [weight for _, _, weight in valid_entries], dtype=np.float32
        )
        self.mode = mode
        self.balance_dataset_weights = balance_dataset_weights
        self.seed = int(seed)
        self.tag_source = tag_source
        self.eval_concat = eval_concat

        self._dataset_lengths = np.array(
            [len(ds) for ds in self.datasets], dtype=np.int64
        )
        self._cumulative_lengths = np.cumsum(self._dataset_lengths).tolist()

        weights = self._raw_weights.astype(np.float64, copy=True)
        if self.balance_dataset_weights:
            weights *= self._dataset_lengths
        self._dataset_sampling_weights = weights / weights.sum()

        self._primary_indices = self._raw_weights == 1.0
        if not np.any(self._primary_indices):
            self._primary_indices = self._raw_weights == self._raw_weights.max()

        self._epoch = 0

    @property
    def source_names(self) -> tuple[str, ...]:
        """Return source names aligned with ``self.datasets``."""
        return tuple(self._source_names)

    @property
    def dataset_lengths(self) -> np.ndarray:
        """Return per-dataset sample counts."""
        return self._dataset_lengths

    @property
    def dataset_sampling_weights(self) -> np.ndarray:
        """Return normalized per-dataset sampling probabilities."""
        return self._dataset_sampling_weights

    def set_epoch(self, epoch: int) -> None:
        """Set the sampling epoch used by ``__getitem__`` in train mode."""
        self._epoch = int(epoch)

    def state_dict(self) -> dict[str, Any]:
        """Return serializable mixture state for checkpointing."""
        return {"epoch": self._epoch, "seed": self.seed}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore mixture state from a checkpoint dictionary."""
        self._epoch = int(state["epoch"])
        if "seed" in state:
            self.seed = int(state["seed"])

    def __len__(self) -> int:
        if self.mode == "eval" and self.eval_concat:
            return int(self._dataset_lengths.sum())
        primary_lengths = self._dataset_lengths[self._primary_indices]
        primary_weights = self._dataset_sampling_weights[self._primary_indices]
        return int(np.max(primary_lengths / primary_weights))

    def _locate_eval_item(self, index: int) -> tuple[int, int]:
        total = self._cumulative_lengths[-1]
        if index < 0:
            index += total
        if index < 0 or index >= total:
            raise IndexError(
                f"Eval index {index} out of range for {self.mixture_name} "
                f"of length {total}."
            )
        ds_idx = bisect_right(self._cumulative_lengths, index)
        offset = 0 if ds_idx == 0 else self._cumulative_lengths[ds_idx - 1]
        return ds_idx, index - offset

    def _sample_step(self, index: int) -> tuple[int, int]:
        if self.mode == "eval" and self.eval_concat:
            return self._locate_eval_item(index)
        item_seed = (
            index
            if self.mode != "train"
            else safe_hash((self._epoch, index, self.seed))
        )
        rng = np.random.default_rng(item_seed)
        ds_idx = int(rng.choice(len(self.datasets), p=self._dataset_sampling_weights))
        sample_idx = int(rng.integers(0, int(self._dataset_lengths[ds_idx])))
        return ds_idx, sample_idx

    def __getitem__(self, index: int) -> Any:
        ds_idx, sample_idx = self._sample_step(index)
        sample = self.datasets[ds_idx][sample_idx]
        if self.tag_source and isinstance(sample, Mapping):
            tagged = dict(sample)
            tagged["_source"] = self._source_names[ds_idx]
            return tagged
        return sample
