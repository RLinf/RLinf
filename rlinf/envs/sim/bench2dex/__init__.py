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

"""Bench2Dex environment registration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rlinf.envs.env import EnvConfigPolicy
from rlinf.envs.registry import register_env

if TYPE_CHECKING:
    from rlinf.envs.sim.bench2dex.bench2dex_env import Bench2DexEnv


@register_env(
    "bench2dex",
    batched=True,
    lazy=True,
    config_policy=EnvConfigPolicy(skip_intermediate_renders_default=False),
)
def load_bench2dex(_env_cfg: Any = None) -> type[Any]:
    """Lazily import :class:`Bench2DexEnv`."""
    from rlinf.envs.sim.bench2dex.bench2dex_env import Bench2DexEnv

    return Bench2DexEnv


def __getattr__(name: str) -> Any:
    if name == "Bench2DexEnv":
        value = load_bench2dex()
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["Bench2DexEnv", "load_bench2dex"]
