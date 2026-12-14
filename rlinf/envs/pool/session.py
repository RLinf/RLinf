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

"""Unified session contract shared across sandboxes, OpenEnv, and embodied lanes."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..sandbox.base import ExecResult, Sandbox


class EnvFault(RuntimeError):
    """Isolated sandbox fault decoupled from the RL trainer process.

    Raised when a single environment instance crashes, OOMs, or loses its
    control channel so training loops can discard the rollout group and
    replace the instance without tearing down the job.
    """

    def __init__(
        self,
        message: str,
        *,
        session_id: str,
        env_name: str,
        sandbox: str,
        cause: BaseException | None = None,
        recoverable: bool = True,
    ) -> None:
        super().__init__(message)
        self.session_id = session_id
        self.env_name = env_name
        self.sandbox = sandbox
        self.cause = cause
        self.recoverable = recoverable


@dataclass
class StepResult:
    """Standard transition result aligned with OpenEnv and Gymnasium."""

    observation: Any
    reward: float = 0.0
    done: bool = False
    truncated: bool = False
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EnvState:
    """Read-only session bookkeeping metadata (mirrors OpenEnv ``state()``)."""

    session_id: str
    env_name: str
    sandbox: str
    step_count: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvalResult:
    """Verifiable end-of-episode evaluation score (RLVR / SWE / OSWorld)."""

    score: float
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolSchema:
    """MCP-compatible tool description exposed on the agent tool surface."""

    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolResult:
    """Structured result of an MCP tool invocation."""

    content: Any
    is_error: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class EnvSession:
    """Async session handle acquired from an :class:`EnvPool`.

    Provides identical ``reset / step / state / exec / put_file / get_file /
    list_tools / call_tool / evaluate / fork`` semantics across local, remote
    HTTP, distributed Ray, and OpenEnv backends.
    """

    def __init__(
        self,
        *,
        session_id: str,
        env_name: str,
        sandbox_name: str,
        instance: Sandbox | None = None,
        on_close: Callable[[EnvSession], Awaitable[None]] | None = None,
        on_fork: Callable[[EnvSession, int], Awaitable[list[EnvSession]]] | None = None,
        step_handler: Callable[[EnvSession, Any], Awaitable[StepResult]] | None = None,
        reset_handler: Callable[
            [EnvSession, dict[str, Any] | None, int | None], Awaitable[StepResult]
        ]
        | None = None,
        state_handler: Callable[[EnvSession], Awaitable[EnvState]] | None = None,
        exec_handler: Callable[
            [EnvSession, str | Sequence[str], float, str | None, dict[str, str] | None],
            Awaitable[ExecResult],
        ]
        | None = None,
        put_file_handler: Callable[[EnvSession, str, bytes], Awaitable[None]]
        | None = None,
        get_file_handler: Callable[[EnvSession, str], Awaitable[bytes]] | None = None,
        eval_handler: Callable[[EnvSession], Awaitable[EvalResult]] | None = None,
        tools_handler: Callable[[EnvSession], Awaitable[list[ToolSchema]]]
        | None = None,
        tool_call_handler: Callable[
            [EnvSession, str, dict[str, Any]], Awaitable[ToolResult]
        ]
        | None = None,
        remote_endpoint: str | None = None,
        group_id: str | None = None,
    ) -> None:
        self.session_id = session_id
        self.env_name = env_name
        self.sandbox_name = sandbox_name
        self.instance = instance
        self._on_close = on_close
        self._on_fork = on_fork
        self._step_handler = step_handler
        self._reset_handler = reset_handler
        self._state_handler = state_handler
        self._exec_handler = exec_handler
        self._put_file_handler = put_file_handler
        self._get_file_handler = get_file_handler
        self._eval_handler = eval_handler
        self._tools_handler = tools_handler
        self._tool_call_handler = tool_call_handler
        self._remote_endpoint = remote_endpoint
        self.group_id = group_id
        self.faulted = False
        self._step_count = 0
        self._closed = False
        self.task: dict[str, Any] = {}

    async def _raise_if_instance_faulted(self, exc: BaseException) -> None:
        if self.instance is None:
            return
        try:
            alive = await self.instance.health()
        except Exception:
            alive = False
        if not alive:
            self.faulted = True
            raise EnvFault(
                f"Environment instance {self.session_id!r} "
                f"({self.env_name}/{self.sandbox_name}) faulted: {exc}",
                session_id=self.session_id,
                env_name=self.env_name,
                sandbox=self.sandbox_name,
                cause=exc,
            ) from exc

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError(f"EnvSession {self.session_id!r} has been closed.")

    async def reset(
        self,
        *,
        task: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> StepResult:
        """Reset the session to an initial state and return the first observation."""
        self._require_open()
        self._step_count = 0
        if task is not None:
            self.task = dict(task)
        if self._reset_handler is not None:
            return await self._reset_handler(self, task, seed)
        if self.instance is not None:
            try:
                await self.instance.reset()
            except (OSError, EOFError, ConnectionError, RuntimeError) as exc:
                await self._raise_if_instance_faulted(exc)
                raise
            return StepResult(
                observation={"workdir": str(self.instance.workdir), "task": self.task},
                info={"session_id": self.session_id},
            )
        return StepResult(observation={"task": self.task})

    async def step(self, action: Any) -> StepResult:
        """Advance the session by one action or command."""
        self._require_open()
        self._step_count += 1
        if self._step_handler is not None:
            return await self._step_handler(self, action)
        if self.instance is not None:
            cmd = (
                action["cmd"]
                if isinstance(action, dict) and "cmd" in action
                else action
            )
            timeout_s = (
                float(action.get("timeout_s", 30.0))
                if isinstance(action, dict)
                else 30.0
            )
            try:
                res = await self.instance.exec(cmd, timeout_s=timeout_s)
            except (OSError, EOFError, ConnectionError, RuntimeError) as exc:
                await self._raise_if_instance_faulted(exc)
                raise
            return StepResult(
                observation={
                    "exit_code": res.exit_code,
                    "stdout": res.stdout,
                    "stderr": res.stderr,
                    "timed_out": res.timed_out,
                },
                reward=1.0 if res.exit_code == 0 and not res.timed_out else 0.0,
                done=False,
                info={"duration_s": res.duration_s},
            )
        raise RuntimeError(
            f"EnvSession {self.session_id!r} has neither a Sandbox nor a step_handler."
        )

    async def state(self) -> EnvState:
        """Return current session bookkeeping metadata without mutating state."""
        if self._state_handler is not None:
            return await self._state_handler(self)
        return EnvState(
            session_id=self.session_id,
            env_name=self.env_name,
            sandbox=self.sandbox_name,
            step_count=self._step_count,
            extra={"closed": self._closed},
        )

    async def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        """Execute a command directly inside the underlying sandbox."""
        self._require_open()
        if self._exec_handler is not None:
            return await self._exec_handler(self, command, timeout_s, cwd, env)
        if self.instance is not None:
            try:
                return await self.instance.exec(
                    command, timeout_s=timeout_s, cwd=cwd, env=env
                )
            except (OSError, EOFError, ConnectionError, RuntimeError) as exc:
                await self._raise_if_instance_faulted(exc)
                raise
        raise RuntimeError(
            f"EnvSession {self.session_id!r} ({self.sandbox_name}) does not expose shell exec."
        )

    async def put_file(self, rel_path: str, content: bytes) -> None:
        """Write raw bytes into the session workspace."""
        self._require_open()
        if self._put_file_handler is not None:
            await self._put_file_handler(self, rel_path, content)
            return
        if self.instance is not None:
            try:
                await self.instance.put_file(rel_path, content)
            except (OSError, EOFError, ConnectionError, RuntimeError) as exc:
                await self._raise_if_instance_faulted(exc)
                raise
            return
        raise RuntimeError(
            f"EnvSession {self.session_id!r} does not expose workspace file I/O."
        )

    async def get_file(self, rel_path: str) -> bytes:
        """Read raw bytes from the session workspace."""
        self._require_open()
        if self._get_file_handler is not None:
            return await self._get_file_handler(self, rel_path)
        if self.instance is not None:
            try:
                return await self.instance.get_file(rel_path)
            except (OSError, EOFError, ConnectionError, RuntimeError) as exc:
                await self._raise_if_instance_faulted(exc)
                raise
        raise RuntimeError(
            f"EnvSession {self.session_id!r} does not expose workspace file I/O."
        )

    async def list_tools(self) -> list[ToolSchema]:
        """List MCP-compatible tools exposed by this session."""
        self._require_open()
        if self._tools_handler is not None:
            return await self._tools_handler(self)
        if self.instance is not None or self._exec_handler is not None:
            return [
                ToolSchema(
                    name="exec",
                    description="Execute a shell command in the isolated workspace.",
                    input_schema={
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                        "required": ["cmd"],
                    },
                )
            ]
        return []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Invoke a named MCP tool on this session."""
        self._require_open()
        if self._tool_call_handler is not None:
            return await self._tool_call_handler(self, name, arguments)
        if name == "exec" and (
            self.instance is not None or self._exec_handler is not None
        ):
            res = await self.exec(
                arguments["cmd"],
                timeout_s=float(arguments.get("timeout_s", 30.0)),
            )
            return ToolResult(
                content={
                    "exit_code": res.exit_code,
                    "stdout": res.stdout,
                    "stderr": res.stderr,
                },
                is_error=res.exit_code != 0 or res.timed_out,
            )
        raise KeyError(f"Unknown tool {name!r} on EnvSession {self.session_id!r}.")

    async def evaluate(self) -> EvalResult:
        """Run the environment's verifiable end-of-episode evaluator."""
        self._require_open()
        if self._eval_handler is not None:
            return await self._eval_handler(self)
        return EvalResult(
            score=0.0, passed=False, details={"reason": "no evaluator configured"}
        )

    async def fork(self, n: int) -> list[EnvSession]:
        """Create ``n`` isolated CoW forks of the current session state."""
        self._require_open()
        if n <= 0:
            raise ValueError(f"Expected fork count n > 0, got {n}.")
        if self._on_fork is None:
            raise NotImplementedError(
                f"EnvSession {self.session_id!r} ({self.sandbox_name}) does not support fork()."
            )
        return await self._on_fork(self, n)

    def endpoint(self) -> str | None:
        """Return external endpoint URL for black-box agent harnesses if available."""
        if self._remote_endpoint is not None:
            return self._remote_endpoint
        if self.instance is not None:
            return self.instance.endpoint
        return None

    async def close(self) -> None:
        """Release the session lease back to its owning pool (idempotent)."""
        if self._closed:
            return
        self._closed = True
        on_close = self._on_close
        # Detach the underlying instance and all bound handlers BEFORE returning
        # the instance to the pool so stale references cannot touch recycled sandboxes.
        self.instance = None
        self._on_close = None
        self._on_fork = None
        self._step_handler = None
        self._reset_handler = None
        self._state_handler = None
        self._exec_handler = None
        self._put_file_handler = None
        self._get_file_handler = None
        self._eval_handler = None
        self._tools_handler = None
        self._tool_call_handler = None
        self._remote_endpoint = None
        if on_close is not None:
            await on_close(self)

    async def __aenter__(self) -> EnvSession:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        await self.close()

    def sync(self, *, loop: asyncio.AbstractEventLoop | None = None) -> SyncEnvSession:
        """Return a blocking synchronous view backed by a persistent event loop."""
        return SyncEnvSession(self, loop=loop)


class SyncEnvSession:
    """Synchronous facade over :class:`EnvSession` using one persistent loop."""

    def __init__(
        self,
        inner: EnvSession,
        *,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        self._inner = inner
        self._owns_loop = loop is None
        self._thread: threading.Thread | None = None
        if loop is not None:
            self._loop = loop
        else:
            new_loop = asyncio.new_event_loop()
            ready = threading.Event()

            def _runner() -> None:
                asyncio.set_event_loop(new_loop)
                ready.set()
                new_loop.run_forever()

            thread = threading.Thread(
                target=_runner,
                name=f"rlinf-sync-session-{inner.session_id}",
                daemon=True,
            )
            thread.start()
            ready.wait()
            self._loop = new_loop
            self._thread = thread
        self._closed = False

    def _run(self, coro: Awaitable[Any]) -> Any:
        if self._loop.is_running():
            return asyncio.run_coroutine_threadsafe(coro, self._loop).result()
        return self._loop.run_until_complete(coro)

    def reset(
        self, *, task: dict[str, Any] | None = None, seed: int | None = None
    ) -> StepResult:
        return self._run(self._inner.reset(task=task, seed=seed))

    def step(self, action: Any) -> StepResult:
        return self._run(self._inner.step(action))

    def state(self) -> EnvState:
        return self._run(self._inner.state())

    def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        return self._run(
            self._inner.exec(command, timeout_s=timeout_s, cwd=cwd, env=env)
        )

    def put_file(self, rel_path: str, content: bytes) -> None:
        self._run(self._inner.put_file(rel_path, content))

    def get_file(self, rel_path: str) -> bytes:
        return self._run(self._inner.get_file(rel_path))

    def evaluate(self) -> EvalResult:
        return self._run(self._inner.evaluate())

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if not self._loop.is_closed():
                self._run(self._inner.close())
        finally:
            if self._owns_loop and not self._loop.is_closed():
                if self._loop.is_running():
                    self._loop.call_soon_threadsafe(self._loop.stop)
                if self._thread is not None and self._thread.is_alive():
                    self._thread.join(timeout=5.0)
                if self._thread is None or not self._thread.is_alive():
                    self._loop.close()

    def __enter__(self) -> SyncEnvSession:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        self.close()
