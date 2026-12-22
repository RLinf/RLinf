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

"""OpenEnv protocol adapter (``openenv.yaml`` and ``/reset``, ``/step``, ``/state``, ``/mcp``)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from rlinf.scheduler.connection.http import HTTPClient

from ..env import EnvMode
from ..install.manifest import EnvManifest
from ..shell_env import ShellEnv


@dataclass(frozen=True)
class ToolSchema:
    """MCP tool descriptor exposed by an OpenEnv server."""

    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolResult:
    """Structured result of invoking an MCP tool on an OpenEnv server."""

    content: Any
    is_error: bool = False


@dataclass(frozen=True)
class OpenEnvState:
    """Snapshot returned by an OpenEnv server's ``GET /state`` endpoint."""

    episode_id: str
    env_name: str
    step_count: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


class OpenEnvAdapter:
    """Client and manifest adapter for servers speaking the OpenEnv HTTP/MCP protocol."""

    def __init__(
        self,
        base_url: str,
        *,
        env_name: str = "openenv",
        timeout_s: float | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._env_name = env_name
        self._client = HTTPClient(
            self._base_url,
            transport="http-json",
            timeout_s=timeout_s,
        )

    @property
    def url(self) -> str:
        """Base HTTP URL of the target OpenEnv server."""
        return self._base_url

    @staticmethod
    def parse_yaml(
        path: str | Path, *, name_override: str | None = None
    ) -> EnvManifest:
        """Parse an ``openenv.yaml`` file into an :class:`EnvManifest`."""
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
            mode=EnvMode.SESSION,
            sandbox="container",
            loader=raw.get("loader") or ShellEnv,
            image=str(image) if image else None,
            env_vars=env_vars,
        )

    async def reset(
        self,
        *,
        task: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Call ``POST /reset`` and return ``(observation, info)``."""
        payload: dict[str, Any] = {}
        if task is not None:
            payload["task"] = task
        if seed is not None:
            payload["seed"] = seed
        data = await self._client.post("/reset", payload)
        return data.get("observation", data), dict(data.get("info") or {})

    async def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Call ``POST /step`` and return ``(obs, reward, done, truncated, info)``."""
        body = action if isinstance(action, dict) else {"action": action}
        data = await self._client.post("/step", body)
        return (
            data.get("observation", data),
            float(data.get("reward", 0.0) or 0.0),
            bool(data.get("done", data.get("terminated", False))),
            bool(data.get("truncated", False)),
            dict(data.get("info") or {}),
        )

    async def state(self) -> OpenEnvState:
        """Query ``GET /state`` on the remote OpenEnv server."""
        data = await self._client.get("/state")
        return OpenEnvState(
            episode_id=str(data.get("episode_id", "")),
            env_name=str(data.get("env_name", self._env_name)),
            step_count=int(data.get("step_count", 0)),
            extra=dict(data),
        )

    async def list_tools(self) -> list[ToolSchema]:
        """List MCP tools exposed at ``POST /mcp`` (``tools/list``)."""
        data = await self._client.post(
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

    async def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> ToolResult:
        """Invoke an MCP tool at ``POST /mcp`` (``tools/call``)."""
        data = await self._client.post(
            "/mcp",
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": name, "arguments": dict(arguments or {})},
            },
        )
        if "error" in data and data["error"] is not None:
            return ToolResult(content=data["error"], is_error=True)
        result = data.get("result") or {}
        return ToolResult(
            content=result.get("content", result),
            is_error=bool(result.get("isError", False)),
        )

    async def close(self) -> None:
        """Close the underlying HTTP transport client."""
        await self._client.close()

    async def __aenter__(self) -> OpenEnvAdapter:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        await self.close()
