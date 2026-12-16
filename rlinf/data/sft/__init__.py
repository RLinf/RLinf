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

"""SFT dataloader registry, built-in loaders, and multi-dataset scheduler."""

import rlinf.data.sft.loaders  # noqa: F401
from rlinf.data.sft.registry import (
    SFT_DATALOADER_REGISTRY,
    SftDataLoaderBuilder,
    SftDataLoaderSpec,
    get_sft_dataloader_spec,
    has_sft_dataloader,
    list_sft_dataloaders,
    register_sft_dataloader,
)
from rlinf.data.sft.scheduler import (
    BatchScheduleMode,
    ScheduledMicroBatch,
    SftDataScheduler,
    SftDatasetConfig,
    is_stateful_dataloader,
)

__all__ = [
    "BatchScheduleMode",
    "SFT_DATALOADER_REGISTRY",
    "ScheduledMicroBatch",
    "SftDataLoaderBuilder",
    "SftDataLoaderSpec",
    "SftDataScheduler",
    "SftDatasetConfig",
    "get_sft_dataloader_spec",
    "has_sft_dataloader",
    "is_stateful_dataloader",
    "list_sft_dataloaders",
    "register_sft_dataloader",
]
