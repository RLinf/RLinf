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

"""Reward workers for RLinf.

Exports load lazily, so importing one submodule (such as the light
``embodied_reward_worker`` on a robot control node) does not pull in the
training-only dependencies of the others.
"""

from importlib import import_module

_EXPORTS = {
    "RewardWorker": "rlinf.workers.reward.reward_worker",
    "EmbodiedRewardWorker": "rlinf.workers.reward.embodied_reward_worker",
    "EmbodiedAPIRewardWorker": "rlinf.workers.reward.api_reward_worker",
    "FSDPRewardWorker": "rlinf.workers.reward.reward_worker",
    "RewardBinaryDataset": "rlinf.workers.reward.reward_worker",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module), name)
