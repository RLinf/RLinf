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

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

from rlinf.scheduler.transport.codec import BinaryFrameCodec

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req


@BinaryFrameCodec.register_wire_dataclass
@dataclass
class AbortGenerationInput:
    pass


@BinaryFrameCodec.register_wire_dataclass
@dataclass
class AbortGenerationOutput:
    waiting_reqs: list[Req]
    running_reqs: list[Req]


@BinaryFrameCodec.register_wire_dataclass
@dataclass
class TaskMethodInput:
    method_name: str
    args: list[Any] = field(default_factory=list)
    kwargs: dict[str, Any] = field(default_factory=dict)


@BinaryFrameCodec.register_wire_dataclass
@dataclass
class TaskMethodOutput:
    method_name: str
    result: Optional[Any] = None


@BinaryFrameCodec.register_wire_dataclass
@dataclass
class SyncHFWeightInput:
    # The rollout's current pause mode during async training, None when not
    # paused (i.e. the existing synchronous training path). Same values as the
    # `rollout.pause_mode` config: "in_place" / "retract" / "drain".
    pause_mode: Optional[str] = None


@BinaryFrameCodec.register_wire_dataclass
@dataclass
class SyncHFWeightOutput:
    pass
