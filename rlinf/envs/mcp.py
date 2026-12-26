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

"""Lightweight pure-Python MCP Streamable HTTP JSON-RPC 2.0 dispatcher."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from rlinf.scheduler.connection.http import RPCError

MCP_PROTOCOL_VERSION = "2025-03-26"

_ERR_INVALID_REQUEST = -32600
_ERR_METHOD_NOT_FOUND = -32601
_ERR_INVALID_PARAMS = -32602
_ERR_SERVER_ERROR = -32000


class MCPInvalidParamsError(ValueError):
    """Raised when MCP ``tools/call`` arguments do not match the tool signature."""


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(
    req_id: Any, code: int, message: str, *, data: Any = None
) -> dict[str, Any]:
    err: dict[str, Any] = {"code": int(code), "message": str(message)}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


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


async def _dispatch_single_message(
    msg: Any,
    *,
    server_name: str,
    list_tools: Callable[[], Awaitable[list[dict[str, Any]]]],
    call_tool: Callable[[str, dict[str, Any]], Awaitable[Any]],
) -> dict[str, Any] | None:
    if not isinstance(msg, Mapping):
        return _jsonrpc_error(None, _ERR_INVALID_REQUEST, "Invalid JSON-RPC request.")
    if msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
        return _jsonrpc_error(
            msg.get("id"), _ERR_INVALID_REQUEST, "Expected JSON-RPC 2.0 request object."
        )

    method = str(msg["method"])
    # Per JSON-RPC 2.0, notifications are requests without an "id" member.
    if "id" not in msg:
        return None
    req_id = msg["id"]
    params = msg.get("params")

    if method == "initialize":
        return _jsonrpc_result(
            req_id,
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": server_name, "version": "1.0.0"},
            },
        )

    if method == "ping":
        return _jsonrpc_result(req_id, {})

    if method == "tools/list":
        try:
            tools = await list_tools()
        except RPCError as exc:
            return _jsonrpc_error(
                req_id,
                _ERR_SERVER_ERROR,
                exc.message,
                data={"status": exc.status},
            )
        return _jsonrpc_result(req_id, {"tools": tools})

    if method == "tools/call":
        if not isinstance(params, Mapping) or not isinstance(params.get("name"), str):
            return _jsonrpc_error(
                req_id,
                _ERR_INVALID_PARAMS,
                "tools/call requires params.name as a string.",
            )
        tool_name = str(params["name"])
        raw_args = params.get("arguments")
        if raw_args is None:
            arguments: dict[str, Any] = {}
        elif isinstance(raw_args, Mapping):
            arguments = dict(raw_args)
        else:
            return _jsonrpc_error(
                req_id,
                _ERR_INVALID_PARAMS,
                f"Expected object for params.arguments, got {type(raw_args).__name__}.",
            )
        try:
            result = await call_tool(tool_name, arguments)
        except (KeyError, MCPInvalidParamsError) as exc:
            msg_text = (
                exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
            )
            return _jsonrpc_error(req_id, _ERR_INVALID_PARAMS, str(msg_text))
        except RPCError as exc:
            return _jsonrpc_error(
                req_id,
                _ERR_SERVER_ERROR,
                exc.message,
                data={"status": exc.status},
            )
        except Exception as exc:
            return _jsonrpc_result(
                req_id,
                {
                    "content": [
                        {"type": "text", "text": f"{type(exc).__name__}: {exc}"}
                    ],
                    "isError": True,
                },
            )
        return _jsonrpc_result(
            req_id,
            {
                "content": [{"type": "text", "text": _format_tool_output(result)}],
                "isError": False,
            },
        )

    return _jsonrpc_error(
        req_id, _ERR_METHOD_NOT_FOUND, f"Unsupported MCP method {method!r}."
    )


async def handle_mcp_request(
    payload: Any,
    *,
    server_name: str,
    list_tools: Callable[[], Awaitable[list[dict[str, Any]]]],
    call_tool: Callable[[str, dict[str, Any]], Awaitable[Any]],
) -> tuple[int, dict[str, Any] | list[dict[str, Any]] | None]:
    """Handle one MCP Streamable HTTP JSON-RPC 2.0 request or batch.

    Returns ``(http_status, json_body_or_None)``. Notifications return
    ``(202, None)`` per the MCP Streamable HTTP specification.
    """
    if isinstance(payload, list):
        if not payload:
            return (
                400,
                _jsonrpc_error(None, _ERR_INVALID_REQUEST, "Empty JSON-RPC batch."),
            )
        responses: list[dict[str, Any]] = []
        for item in payload:
            resp = await _dispatch_single_message(
                item,
                server_name=server_name,
                list_tools=list_tools,
                call_tool=call_tool,
            )
            if resp is not None:
                responses.append(resp)
        return (200, responses) if responses else (202, None)

    resp = await _dispatch_single_message(
        payload,
        server_name=server_name,
        list_tools=list_tools,
        call_tool=call_tool,
    )
    return (200, resp) if resp is not None else (202, None)


__all__ = ["MCP_PROTOCOL_VERSION", "MCPInvalidParamsError", "handle_mcp_request"]
