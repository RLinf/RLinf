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

"""Lazy registration for the WideSeek-R1 search and webpage-access environment."""

from __future__ import annotations

from typing import Any

from rlinf.envs.registry import register_env


@register_env("wideseek_r1", batched=False, max_clients=None, lazy=True)
def _load_wideseek_r1_env(env_cfg: Any) -> type[Any]:
    del env_cfg
    from .env import WideSeekR1Env

    return WideSeekR1Env
