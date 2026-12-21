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

"""Subprocess environment isolation and runtime tuning (:class:`ProcessEnv`, :class:`ProcessConfig`)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from .config import OffloadMode, ProcessConfig, StartMethod

if TYPE_CHECKING:
    from .host import ProcessEnv
    from .worker import per_env

_LAZY_EXPORTS: dict[str, str] = {
    "ProcessEnv": ".host",
    "per_env": ".worker",
}

__all__ = [
    "OffloadMode",
    "ProcessConfig",
    "ProcessEnv",
    "StartMethod",
    "per_env",
]


def __getattr__(name: str) -> Any:
    """Resolve subprocess host and worker exports lazily so config imports stay stdlib-only."""
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(mod_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
