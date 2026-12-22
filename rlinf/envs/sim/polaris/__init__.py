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

"""PolaRiS environment registration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rlinf.envs.env import EnvMode
from rlinf.envs.registry import register_env

if TYPE_CHECKING:
    from .polaris_env import PolarisEnv


@register_env("polaris", mode=EnvMode.VECTOR, lazy=True, sandbox="process")
def load_polaris(_env_cfg: Any = None) -> type[Any]:
    """Lazily import :class:`PolarisEnv`."""
    from rlinf.envs.sim.polaris.polaris_env import PolarisEnv

    return PolarisEnv


def __getattr__(name: str) -> Any:
    if name == "PolarisEnv":
        value = load_polaris()
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["PolarisEnv", "load_polaris"]
