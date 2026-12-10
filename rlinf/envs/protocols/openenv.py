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

"""OpenEnv protocol adapter (``openenv.yaml`` + ``/reset``, ``/step``, ``/state``, ``/mcp``)."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import yaml

from rlinf.scheduler.transport import HTTPTransportClient

from ..manifest import EnvManifest
from ..session import EnvSession, EnvState, StepResult, ToolResult, ToolSchema


class OpenEnvAdapter:
    """Connect an OpenEnv HTTP/MCP server directly to RLinf's :class:`EnvSession`."""

    def __init__(
        self,
        base_url: str,
        *,
        env_name: str = "openenv",
        timeout_s: float = 60.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._env_name = env_name
        self._client = HTTPTransportClient(self._base_url, timeout_s=timeout_s)

    @staticmethod
    def parse_yaml(
        path: str | Path, *, name_override: str | None = None
    ) -> EnvManifest:
        """Convert an ``openenv.yaml`` manifest into an RLinf :class:`EnvManifest`.

        Args:
            path: Path to an ``openenv.yaml`` file.
            name_override: Optional environment name overriding the manifest name.

        Returns:
            Normalized :class:`EnvManifest` targeting the ``container`` runtime.
        """
        resolved = Path(path).resolve()
        raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(
                f"Expected YAML mapping in openenv.yaml at {path}, got {type(raw).__name__}."
            )
        name = name_override or str(raw.get("name") or resolved.parent.name)
        image = raw.get("image") or raw.get("docker_image")
        env_vars = {str(k): str(v) for k, v in (raw.get("env") or {}).items()}
        return EnvManifest(
            name=name,
            mode="session",
            runtime="container",
            fallback_runtimes=("venv",),
            image=str(image) if image else None,
            env_vars=env_vars,
        )

    @staticmethod
    def _parse_step_result(data: dict[str, Any]) -> StepResult:
        return StepResult(
            observation=data.get("observation", data),
            reward=float(data.get("reward", 0.0) or 0.0),
            done=bool(data.get("done", False)),
            truncated=bool(data.get("truncated", False)),
            info=dict(data.get("info") or {}),
        )

    async def open_session(self) -> EnvSession:
        """Return an :class:`EnvSession` backed by this OpenEnv server."""
        session_id = f"openenv-{uuid.uuid4().hex[:12]}"

        async def _reset(
            sess: EnvSession,
            task: dict[str, Any] | None,
            seed: int | None,
        ) -> StepResult:
            del sess
            payload: dict[str, Any] = {}
            if task is not None:
                payload["task"] = task
            if seed is not None:
                payload["seed"] = seed
            data = await self._client.post_json("/reset", payload)
            return self._parse_step_result(data)

        async def _step(sess: EnvSession, action: Any) -> StepResult:
            del sess
            body = action if isinstance(action, dict) else {"action": action}
            data = await self._client.post_json("/step", body)
            return self._parse_step_result(data)

        async def _state(sess: EnvSession) -> EnvState:
            del sess
            return await self.remote_state()

        async def _list_tools(sess: EnvSession) -> list[ToolSchema]:
            del sess
            data = await self._client.post_json(
                "/mcp",
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            )
            if "error" in data and data["error"] is not None:
                raise RuntimeError(f"OpenEnv MCP tools/list error: {data['error']}")
            tools = (data.get("result") or {}).get("tools") or []
            return [
                ToolSchema(
                    name=str(t["name"]),
                    description=str(t.get("description", "")),
                    input_schema=dict(t.get("inputSchema") or {}),
                )
                for t in tools
            ]

        async def _call_tool(
            sess: EnvSession, name: str, arguments: dict[str, Any]
        ) -> ToolResult:
            del sess
            data = await self._client.post_json(
                "/mcp",
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": name, "arguments": arguments},
                },
            )
            if "error" in data and data["error"] is not None:
                return ToolResult(content=data["error"], is_error=True)
            result = data.get("result") or {}
            return ToolResult(
                content=result.get("content", result),
                is_error=bool(result.get("isError", False)),
            )

        async def _close(sess: EnvSession) -> None:
            del sess

        return EnvSession(
            session_id=session_id,
            env_name=self._env_name,
            runtime_name="openenv",
            reset_handler=_reset,
            step_handler=_step,
            state_handler=_state,
            tools_handler=_list_tools,
            tool_call_handler=_call_tool,
            on_close=_close,
            remote_endpoint=self._base_url,
        )

    async def remote_state(self) -> EnvState:
        """Query ``GET /state`` on the remote OpenEnv server."""
        data = await self._client.get_json("/state")
        return EnvState(
            session_id=str(data.get("episode_id", "")),
            env_name=self._env_name,
            runtime="openenv",
            step_count=int(data.get("step_count", 0)),
            extra=dict(data),
        )

    async def aclose(self) -> None:
        """Close the underlying HTTP transport client."""
        await self._client.aclose()
