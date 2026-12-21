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

"""Common dataloader and mixture dataset helpers for ReCap."""

from __future__ import annotations

import logging
from typing import Any, Sequence

from rlinf.data.datasets.common import forward_set_epoch
from rlinf.data.datasets.common.mixture import SizedDataset, WeightedMixtureDataset

logger = logging.getLogger(__name__)


class BaseDataLoaderImpl:
    """Lightweight wrapper around a torch dataloader with epoch forwarding."""

    def __init__(self, data_config: Any, data_loader: Any):
        self._data_config = data_config
        self._data_loader = data_loader

    def data_config(self) -> Any:
        return self._data_config

    def __len__(self) -> int:
        return len(self._data_loader)

    def set_epoch(self, epoch: int) -> None:
        forward_set_epoch(self._data_loader, epoch)


class ReCapMixtureDataset(WeightedMixtureDataset):
    """Shared weighted-mixture sampling dataset for ReCap pipelines."""

    mixture_name = "ReCapMixtureDataset"

    def __init__(
        self,
        datasets: Sequence[tuple[SizedDataset, float]],
        mode: str = "train",
        balance_dataset_weights: bool = True,
        seed: int = 42,
    ):
        super().__init__(
            datasets,
            mode=mode,
            balance_dataset_weights=balance_dataset_weights,
            seed=seed,
            eval_concat=False,
        )
        self._log_initialization()

    def _log_initialization(self) -> None:
        logger.info(f"{self.mixture_name} initialized:")
        logger.info(f"  Datasets: {len(self.datasets)}")
        logger.info(f"  Total samples: {sum(self._dataset_lengths)}")
        logger.info(f"  Dataset lengths: {self._dataset_lengths.tolist()}")
        logger.info(f"  Raw weights: {self._raw_weights.tolist()}")
        logger.info(f"  Sampling weights: {self._dataset_sampling_weights.tolist()}")
        logger.info(f"  Mode: {self.mode}")
