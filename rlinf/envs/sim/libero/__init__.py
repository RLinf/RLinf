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

"""LIBERO environment registration."""

from __future__ import annotations

from typing import Any

from rlinf.envs.env import EnvConfigPolicy
from rlinf.envs.registry import register_env


@register_env(
    "libero",
    batched=True,
    lazy=True,
    config_policy=EnvConfigPolicy(
        supports_concurrent_reset=True,
        skip_intermediate_renders_default=True,
    ),
)
def load_libero(_env_cfg: Any = None) -> type[Any]:
    """Lazily import :class:`LiberoEnv`."""
    from rlinf.envs.sim.libero.libero_env import LiberoEnv

    return LiberoEnv


__all__ = ["load_libero"]
