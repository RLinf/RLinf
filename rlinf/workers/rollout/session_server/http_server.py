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

"""HTTP server builder for :class:`SessionServerWorker` over :class:`HTTPServer`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from aiohttp import web

from rlinf.scheduler import HTTPServer
from rlinf.workers.rollout.session_server.agentic_entry import AgenticHttpResponse

if TYPE_CHECKING:
    from rlinf.workers.rollout.session_server.agentic_entry import AgenticEntry


def build_http_server(
    entry: AgenticEntry,
    *,
    server_index: int,
    host: str,
    port: int,
    keep_alive_s: int,
) -> HTTPServer:
    """Build an :class:`HTTPServer` exposing :class:`AgenticEntry` routes."""
    del keep_alive_s
    server = HTTPServer(host=host, port=port)

    def _to_http_response(response: AgenticHttpResponse) -> Any:
        if response.is_raw:
            return web.Response(
                body=response.content,
                status=response.status_code,
                content_type=response.media_type,
                headers=response.headers,
            )
        if response.status_code == 200 and not response.headers:
            return response.content
        return web.json_response(
            response.content,
            status=response.status_code,
            headers=response.headers,
        )

    @server.post("/sessions")
    async def handle_create_session(body: Any):
        return _to_http_response(await entry.create_session(body or {}))

    @server.post("/sessions/{sid}/generate")
    async def handle_generate(body: Any, params: dict[str, str]):
        return _to_http_response(await entry.generate(params["sid"], body or {}))

    @server.post("/sessions/{sid}/v1/chat/completions")
    async def handle_chat_completions(body: Any, params: dict[str, str]):
        return _to_http_response(
            await entry.chat_completions(params["sid"], body or {})
        )

    @server.post("/sessions/{sid}/media")
    async def handle_register_media(body: Any, params: dict[str, str]):
        return _to_http_response(await entry.register_media(params["sid"], body or {}))

    @server.post("/sessions/{sid}/abandon_turns")
    async def handle_abandon_turns(body: Any, params: dict[str, str]):
        return _to_http_response(await entry.abandon_turns(params["sid"], body or {}))

    @server.post("/sessions/{sid}/close")
    async def handle_close(body: Any, params: dict[str, str]):
        return _to_http_response(await entry.close_session(params["sid"], body or {}))

    @server.post("/sessions/{sid}/reward")
    async def handle_reward(body: Any, params: dict[str, str]):
        return _to_http_response(await entry.reward(params["sid"], body or {}))

    @server.post("/groups/{group_id}/abort")
    async def handle_abort(body: Any, params: dict[str, str]):
        try:
            group_id = int(params["group_id"])
        except ValueError:
            return web.json_response(
                {"error": f"Invalid group_id {params['group_id']!r}"}, status=422
            )
        return _to_http_response(await entry.abort(group_id, body or {}))

    @server.get("/media/{digest}")
    async def handle_get_media(params: dict[str, str]):
        return _to_http_response(entry.get_media(params["digest"]))

    @server.get("/health")
    async def handle_health():
        return {"status": "healthy", "server_index": server_index}

    return server
