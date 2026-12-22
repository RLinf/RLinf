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

"""BEHAVIOR (OmniGibson) environment registration and config validation."""

from __future__ import annotations

from typing import Any

from rlinf.envs.env import EnvConfigPolicy, EnvMode
from rlinf.envs.registry import register_env


def configure_behavior_env(
    env_cfg: Any,
    *,
    env_path: str,
    mode: str,
    policy_setup: str | None,
    strict: bool,
) -> None:
    """Validate OmniGibson Behavior ``base_config_name``."""
    del mode, policy_setup
    if isinstance(env_cfg, dict):
        base_name = env_cfg.get("base_config_name")
        if base_name is not None and base_name != "r1pro_behavior":
            raise ValueError(
                f"Only r1pro_behavior is supported for omnigibson, got base_config_name={base_name!r}."
            )
        return
    if strict:
        assert env_cfg.base_config_name == "r1pro_behavior", (
            f"Only r1pro_behavior is supported for omnigibson, got "
            f"{env_path}.base_config_name={env_cfg.base_config_name!r}"
        )


@register_env(
    "behavior",
    mode=EnvMode.VECTOR,
    lazy=True,
    config_policy=EnvConfigPolicy(
        skip_intermediate_renders_default=False,
        validate=configure_behavior_env,
    ),
)
def load_behavior(_env_cfg: Any = None) -> type[Any]:
    """Lazily import :class:`BehaviorEnv`."""
    from rlinf.envs.sim.behavior.behavior_env import BehaviorEnv

    return BehaviorEnv


__all__ = ["configure_behavior_env", "load_behavior"]
