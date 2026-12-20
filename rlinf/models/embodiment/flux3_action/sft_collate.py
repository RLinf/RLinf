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

"""Native Flux Action window collation for the RLinf SFT loader."""

from __future__ import annotations

from typing import Any


def collate_windows(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Preserve native tasks and tensor layouts through the upstream collator."""
    from flux_action.training.data import collate_windows as native_collate

    return native_collate(items)
