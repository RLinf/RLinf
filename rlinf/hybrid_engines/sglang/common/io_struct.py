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

"""Control messages exchanged with a patched SGLang scheduler.

SGLang >= 0.5.19 sends scheduler IPC as msgpack and only accepts
``msgspec.Struct`` payloads (``BaseReq``), wrapping opaque fields inside
``PickleWrapper``. Older SGLang releases (including 0.5.12) use pickle IPC
with plain dataclasses and do not expose those helpers, so this module falls
back to ``@dataclass`` definitions with pass-through unpacking when they are
absent.
"""

from dataclasses import dataclass, field
from typing import Any, Optional

from rlinf.scheduler.transport.codec import BinaryFrameCodec

try:
    from sglang.srt.managers import io_struct as _sglang_io_struct
except ImportError:
    _sglang_io_struct = None

_BaseReq = getattr(_sglang_io_struct, "BaseReq", None)
_PickleWrapper = getattr(_sglang_io_struct, "PickleWrapper", None)
_hook_custom_types = getattr(_sglang_io_struct, "hook_custom_types", None)
_unwrap_from_pickle = getattr(_sglang_io_struct, "unwrap_from_pickle", None)
_wrap_as_pickle = getattr(_sglang_io_struct, "wrap_as_pickle", None)

_USE_MSGSPEC = (
    _BaseReq is not None
    and not getattr(_BaseReq, "__sphinx_mock__", False)
    and getattr(_BaseReq, "__struct_config__", None) is not None
    and _PickleWrapper is not None
    and _hook_custom_types is not None
    and _unwrap_from_pickle is not None
    and _wrap_as_pickle is not None
)


def _seal(value: Any) -> Any:
    if value is None or isinstance(value, _PickleWrapper):
        return value
    return _wrap_as_pickle(value)


if _USE_MSGSPEC:
    import msgspec

    @BinaryFrameCodec.register_wire_dataclass
    class AbortGenerationInput(_BaseReq, kw_only=True):
        pass

    @BinaryFrameCodec.register_wire_dataclass
    class AbortGenerationOutput(_BaseReq, kw_only=True):
        waiting_reqs: list[str] = msgspec.field(default_factory=list)
        running_reqs: list[str] = msgspec.field(default_factory=list)

    @BinaryFrameCodec.register_wire_dataclass
    class TaskMethodInput(_BaseReq, kw_only=True):
        method_name: str
        args: Optional[_PickleWrapper] = None
        kwargs: Optional[_PickleWrapper] = None

        def __post_init__(self):
            self.args = _seal(self.args)
            self.kwargs = _seal(self.kwargs)

        def unpacked_args(self) -> tuple[list, dict]:
            args = _unwrap_from_pickle(self.args) or []
            kwargs = _unwrap_from_pickle(self.kwargs) or {}
            return list(args), dict(kwargs)

    @BinaryFrameCodec.register_wire_dataclass
    class TaskMethodOutput(_BaseReq, kw_only=True):
        method_name: str
        result: Optional[_PickleWrapper] = None

        def __post_init__(self):
            self.result = _seal(self.result)

        def unpacked_result(self) -> Any:
            return _unwrap_from_pickle(self.result)

    @BinaryFrameCodec.register_wire_dataclass
    class SyncHFWeightInput(_BaseReq, kw_only=True):
        # The rollout's current pause mode during async training, None when not
        # paused (i.e. the existing synchronous training path). Same values as the
        # `rollout.pause_mode` config: "in_place" / "retract" / "drain".
        pause_mode: Optional[str] = None

    @BinaryFrameCodec.register_wire_dataclass
    class SyncHFWeightOutput(_BaseReq, kw_only=True):
        pass

    _hook_custom_types(
        AbortGenerationInput,
        AbortGenerationOutput,
        TaskMethodInput,
        TaskMethodOutput,
        SyncHFWeightInput,
        SyncHFWeightOutput,
    )
else:

    @BinaryFrameCodec.register_wire_dataclass
    @dataclass(kw_only=True)
    class AbortGenerationInput:
        pass

    @BinaryFrameCodec.register_wire_dataclass
    @dataclass(kw_only=True)
    class AbortGenerationOutput:
        waiting_reqs: list[str] = field(default_factory=list)
        running_reqs: list[str] = field(default_factory=list)

    @BinaryFrameCodec.register_wire_dataclass
    @dataclass(kw_only=True)
    class TaskMethodInput:
        method_name: str
        args: Any = None
        kwargs: Any = None

        def unpacked_args(self) -> tuple[list, dict]:
            return list(self.args or []), dict(self.kwargs or {})

    @BinaryFrameCodec.register_wire_dataclass
    @dataclass(kw_only=True)
    class TaskMethodOutput:
        method_name: str
        result: Any = None

        def unpacked_result(self) -> Any:
            return self.result

    @BinaryFrameCodec.register_wire_dataclass
    @dataclass(kw_only=True)
    class SyncHFWeightInput:
        # The rollout's current pause mode during async training, None when not
        # paused (i.e. the existing synchronous training path). Same values as the
        # `rollout.pause_mode` config: "in_place" / "retract" / "drain".
        pause_mode: Optional[str] = None

    @BinaryFrameCodec.register_wire_dataclass
    @dataclass(kw_only=True)
    class SyncHFWeightOutput:
        pass
