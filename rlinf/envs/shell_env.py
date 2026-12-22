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

"""Concrete command-execution ``Env`` backed by an injected :class:`Sandbox`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .env import Env, EnvMode
from .registry import register_env
from .sandbox.base import ExecResult, Sandbox


@register_env("shell", mode=EnvMode.SESSION, sandbox="nono", network=False)
class ShellEnv(Env):
    """Minimal shell-command environment executing actions inside a :class:`Sandbox`.

    Demonstrates the injected-sandbox pattern: ``EnvServer`` starts a workspace
    or container sandbox per instance and passes it to ``__init__(sandbox=...)``.
    """

    def __init__(self, sandbox: Sandbox) -> None:
        if not isinstance(sandbox, Sandbox):
            raise TypeError(
                f"Expected Sandbox instance for ShellEnv, got {type(sandbox).__name__}."
            )
        self.sandbox = sandbox

    async def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        del seed
        await self.sandbox.reset()
        instruction = (
            options.get("instruction")
            if isinstance(options, Mapping) and "instruction" in options
            else None
        )
        return instruction, {"workdir": str(self.sandbox.workdir or "")}

    async def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        if isinstance(action, Mapping) and "command" in action:
            cmd = action["command"]
            raw_timeout = action.get("timeout_s")
            timeout_s = float(raw_timeout) if raw_timeout is not None else None
            exec_res = await self.sandbox.exec(cmd, timeout_s=timeout_s)
        elif isinstance(action, (str, list, tuple)):
            exec_res = await self.sandbox.exec(action)
        else:
            raise ValueError(
                f"ShellEnv.step() expects a command string, argv list, or "
                f"{{'command': ...}}, got {action!r}."
            )
        return (
            exec_res.stdout,
            0.0,
            False,
            exec_res.timed_out,
            exec_res.to_dict(),
        )

    async def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        return await self.sandbox.exec(command, timeout_s=timeout_s, cwd=cwd, env=env)

    async def put_file(self, rel_path: str, content: bytes) -> None:
        await self.sandbox.put_file(rel_path, content)

    async def get_file(self, rel_path: str) -> bytes:
        return await self.sandbox.get_file(rel_path)

    def get_state(self) -> bytes:
        return b""

    def load_state(self, state: bytes) -> None:
        del state
