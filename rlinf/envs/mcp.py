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

"""MCP Streamable HTTP JSON-RPC 2.0 dispatcher for :class:`EnvServer`."""

from __future__ import annotations

import base64
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

from rlinf.scheduler.connection.http import RPCError

JsonRpcId = str | int | None


class MCPInvalidParamsError(ValueError):
    """Raised when MCP ``tools/call`` arguments do not match the tool signature."""


@dataclass(frozen=True)
class MCPToolResult:
    """Structured MCP ``tools/call`` result supporting multimodal content blocks."""

    content: tuple[dict[str, Any], ...] = ()
    structured_content: dict[str, Any] | None = None
    is_error: bool = False

    @classmethod
    def text(
        cls,
        text: str,
        *,
        structured_content: Mapping[str, Any] | None = None,
        is_error: bool = False,
    ) -> MCPToolResult:
        """Create a text-only MCP tool result."""
        return cls(
            content=({"type": "text", "text": text},),
            structured_content=(
                dict(structured_content) if structured_content is not None else None
            ),
            is_error=is_error,
        )

    @classmethod
    def image(
        cls,
        data: bytes | bytearray | memoryview | str,
        *,
        mime_type: str = "image/png",
        text: str | None = None,
        structured_content: Mapping[str, Any] | None = None,
        is_error: bool = False,
    ) -> MCPToolResult:
        """Create a multimodal MCP tool result carrying a base64-encoded image block."""
        encoded = (
            base64.b64encode(bytes(data)).decode("ascii")
            if isinstance(data, (bytes, bytearray, memoryview))
            else data
        )
        blocks: list[dict[str, Any]] = []
        if text is not None:
            blocks.append({"type": "text", "text": text})
        blocks.append({"type": "image", "data": encoded, "mimeType": mime_type})
        return cls(
            content=tuple(blocks),
            structured_content=(
                dict(structured_content) if structured_content is not None else None
            ),
            is_error=is_error,
        )

    def to_mcp_dict(self) -> dict[str, Any]:
        """Serialize as an MCP ``tools/call`` result object."""
        out: dict[str, Any] = {
            "content": [dict(block) for block in self.content],
            "isError": bool(self.is_error),
        }
        if self.structured_content is not None:
            out["structuredContent"] = dict(self.structured_content)
        return out


class MCPDispatcher:
    """Dispatches MCP Streamable HTTP JSON-RPC 2.0 requests for one client session."""

    PROTOCOL_VERSION: ClassVar[str] = "2025-03-26"
    ERR_INVALID_REQUEST: ClassVar[int] = -32600
    ERR_METHOD_NOT_FOUND: ClassVar[int] = -32601
    ERR_INVALID_PARAMS: ClassVar[int] = -32602
    ERR_SERVER_ERROR: ClassVar[int] = -32000

    def __init__(
        self,
        *,
        server_name: str,
        list_tools: Callable[[], Awaitable[list[dict[str, Any]]]],
        call_tool: Callable[[str, dict[str, Any]], Awaitable[Any]],
    ) -> None:
        self._server_name = server_name
        self._list_tools = list_tools
        self._call_tool = call_tool

    async def handle(
        self, payload: Any
    ) -> tuple[int, dict[str, Any] | list[dict[str, Any]] | None]:
        """Handle one MCP JSON-RPC 2.0 request or batch.

        Returns ``(http_status, json_body_or_None)``. Notifications return
        ``(202, None)`` per the MCP Streamable HTTP specification.
        """
        # Phase 1: handle JSON-RPC batches while omitting notification entries.
        if isinstance(payload, list):
            if not payload:
                return (
                    400,
                    self._jsonrpc_error(
                        None, self.ERR_INVALID_REQUEST, "Empty JSON-RPC batch."
                    ),
                )
            responses: list[dict[str, Any]] = []
            for item in payload:
                resp = await self._dispatch_message(item)
                if resp is not None:
                    responses.append(resp)
            return (200, responses) if responses else (202, None)

        # Phase 2: dispatch a single request or notification.
        resp = await self._dispatch_message(payload)
        return (200, resp) if resp is not None else (202, None)

    async def _dispatch_message(self, msg: Any) -> dict[str, Any] | None:
        """Validate and route a single JSON-RPC 2.0 object."""
        # Phase 1: validate envelope structure and detect notifications (no "id").
        if not isinstance(msg, Mapping):
            return self._jsonrpc_error(
                None, self.ERR_INVALID_REQUEST, "Invalid JSON-RPC request."
            )
        raw_id = msg.get("id")
        req_id: JsonRpcId = raw_id if isinstance(raw_id, (str, int)) else None
        if msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
            return self._jsonrpc_error(
                req_id,
                self.ERR_INVALID_REQUEST,
                "Expected JSON-RPC 2.0 request object.",
            )
        if "id" not in msg:
            return None

        method = msg["method"]
        params = msg.get("params")

        # Phase 2: route lifecycle and tool methods.
        if method == "initialize":
            return self._jsonrpc_result(
                req_id,
                {
                    "protocolVersion": self.PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": self._server_name, "version": "1.0.0"},
                },
            )

        if method == "ping":
            return self._jsonrpc_result(req_id, {})

        if method == "tools/list":
            try:
                tools = await self._list_tools()
            except RPCError as exc:
                return self._jsonrpc_error(
                    req_id,
                    self.ERR_SERVER_ERROR,
                    exc.message,
                    data={"status": exc.status},
                )
            return self._jsonrpc_result(req_id, {"tools": tools})

        if method == "tools/call":
            return await self._handle_tool_call(req_id, params)

        return self._jsonrpc_error(
            req_id, self.ERR_METHOD_NOT_FOUND, f"Unsupported MCP method {method!r}."
        )

    async def _handle_tool_call(self, req_id: JsonRpcId, params: Any) -> dict[str, Any]:
        """Validate ``tools/call`` params and translate tool exceptions per MCP spec."""
        if not isinstance(params, Mapping) or not isinstance(params.get("name"), str):
            return self._jsonrpc_error(
                req_id,
                self.ERR_INVALID_PARAMS,
                "tools/call requires params.name as a string.",
            )
        tool_name = params["name"]
        raw_args = params.get("arguments")
        if raw_args is None:
            arguments: dict[str, Any] = {}
        elif isinstance(raw_args, Mapping):
            arguments = dict(raw_args)
        else:
            return self._jsonrpc_error(
                req_id,
                self.ERR_INVALID_PARAMS,
                f"Expected object for params.arguments, got {type(raw_args).__name__}.",
            )
        try:
            result = await self._call_tool(tool_name, arguments)
        except MCPInvalidParamsError as exc:
            return self._jsonrpc_error(req_id, self.ERR_INVALID_PARAMS, str(exc))
        except RPCError as exc:
            return self._jsonrpc_error(
                req_id,
                self.ERR_SERVER_ERROR,
                exc.message,
                data={"status": exc.status},
            )
        except Exception as exc:
            # Per MCP spec, tool execution errors return a tool result with isError=True.
            return self._jsonrpc_result(
                req_id,
                {
                    "content": [
                        {"type": "text", "text": f"{type(exc).__name__}: {exc}"}
                    ],
                    "isError": True,
                },
            )
        if isinstance(result, MCPToolResult):
            return self._jsonrpc_result(req_id, result.to_mcp_dict())
        return self._jsonrpc_result(
            req_id,
            {
                "content": [{"type": "text", "text": self._format_tool_output(result)}],
                "isError": False,
            },
        )

    @staticmethod
    def _jsonrpc_result(req_id: JsonRpcId, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _jsonrpc_error(
        req_id: JsonRpcId, code: int, message: str, *, data: Any = None
    ) -> dict[str, Any]:
        err: dict[str, Any] = {"code": int(code), "message": str(message)}
        if data is not None:
            err["data"] = data
        return {"jsonrpc": "2.0", "id": req_id, "error": err}

    @staticmethod
    def _format_tool_output(value: Any) -> str:
        """Format a Python tool return value into MCP text content."""
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, (bytes, bytearray, memoryview)):
            return bytes(value).decode("utf-8", errors="replace")
        try:
            return json.dumps(value, ensure_ascii=False)
        except TypeError:
            return str(value)


__all__ = ["JsonRpcId", "MCPDispatcher", "MCPInvalidParamsError", "MCPToolResult"]
