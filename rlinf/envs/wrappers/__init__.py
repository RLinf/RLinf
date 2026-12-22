# Copyright 2025 The RLinf Authors.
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

"""Environment wrappers and generic wrapper composition helpers."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from .spec import (
    WrapperContext,
    WrapperLike,
    WrapperSpec,
    apply_wrappers,
    build_wrappers_from_cfg,
    normalize_wrappers,
)

if TYPE_CHECKING:
    from .collect_episode import CollectEpisode
    from .insert_delay import InsertDelay
    from .record_video import RecordVideo

_LAZY_EXPORTS: dict[str, str] = {
    "CollectEpisode": ".collect_episode",
    "InsertDelay": ".insert_delay",
    "RecordVideo": ".record_video",
}

__all__ = [
    "CollectEpisode",
    "InsertDelay",
    "RecordVideo",
    "WrapperContext",
    "WrapperLike",
    "WrapperSpec",
    "apply_wrappers",
    "build_wrappers_from_cfg",
    "normalize_wrappers",
]


def __getattr__(name: str) -> Any:
    """Resolve optional heavy wrapper classes lazily so pure-Python serving stays lightweight."""
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(mod_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
