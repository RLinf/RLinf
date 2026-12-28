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

"""RoboCasa365 environment registration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rlinf.envs.env import EnvConfigPolicy
from rlinf.envs.registry import register_env

if TYPE_CHECKING:
    from rlinf.envs.sim.robocasa365.robocasa365_env import Robocasa365Env


@register_env(
    "robocasa365",
    batched=True,
    lazy=True,
    config_policy=EnvConfigPolicy(
        supports_concurrent_reset=True,
        skip_intermediate_renders_default=True,
    ),
)
def load_robocasa365(_env_cfg: Any = None) -> type[Any]:
    """Lazily import :class:`Robocasa365Env`."""
    from rlinf.envs.process import ProcessConfig

    ProcessConfig.apply_software_render_env("opengl")
    from rlinf.envs.sim.robocasa365.robocasa365_env import Robocasa365Env

    return Robocasa365Env


def __getattr__(name: str) -> Any:
    if name == "Robocasa365Env":
        value = load_robocasa365()
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["Robocasa365Env", "load_robocasa365"]
