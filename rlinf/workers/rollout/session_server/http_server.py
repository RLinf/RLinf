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

"""Lazy FastAPI + uvicorn application builder for :class:`SessionServerWorker`.

Keeping ``fastapi`` and ``uvicorn`` inside this module lets
:class:`SessionServerWorker` run channel-based workflows and CPU unit tests in
environments that do not install HTTP server extras.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from rlinf.workers.rollout.session_server.agentic_entry import AgenticHttpResponse

if TYPE_CHECKING:
    from rlinf.workers.rollout.session_server.agentic_entry import AgenticEntry


def _to_fastapi_response(response: AgenticHttpResponse) -> Response:
    """Convert a pure-Python :class:`AgenticHttpResponse` into a FastAPI Response."""
    if response.is_raw:
        return Response(
            content=response.content,
            status_code=response.status_code,
            media_type=response.media_type,
            headers=response.headers,
        )
    return JSONResponse(status_code=response.status_code, content=response.content)


def build_http_server(
    entry: AgenticEntry,
    *,
    server_index: int,
    host: str,
    port: int,
    keep_alive_s: int,
) -> uvicorn.Server:
    """Build the FastAPI app and uvicorn server bound to ``entry``."""
    app = FastAPI(title="RLinf-SessionServer", version="1.0.0")

    @app.post("/sessions")
    async def handle_create_session(raw_request: Request):
        body = await raw_request.json()
        return _to_fastapi_response(await entry.create_session(body))

    @app.post("/sessions/{sid}/generate")
    async def handle_generate(sid: str, raw_request: Request):
        body = await raw_request.json()
        return _to_fastapi_response(await entry.generate(sid, body))

    @app.post("/sessions/{sid}/v1/chat/completions")
    async def handle_chat_completions(sid: str, raw_request: Request):
        body = await raw_request.json()
        return _to_fastapi_response(await entry.chat_completions(sid, body))

    @app.post("/sessions/{sid}/close")
    async def handle_close(sid: str, raw_request: Request):
        body = await raw_request.json()
        return _to_fastapi_response(await entry.close_session(sid, body))

    @app.post("/sessions/{sid}/reward")
    async def handle_reward(sid: str, raw_request: Request):
        body = await raw_request.json()
        return _to_fastapi_response(await entry.reward(sid, body))

    @app.post("/groups/{group_id}/abort")
    async def handle_abort(group_id: int, raw_request: Request):
        body = await raw_request.json()
        return _to_fastapi_response(await entry.abort(group_id, body))

    @app.get("/media/{digest}")
    async def handle_get_media(digest: str):
        return _to_fastapi_response(entry.get_media(digest))

    @app.get("/health")
    async def handle_health():
        return {"status": "healthy", "server_index": server_index}

    return uvicorn.Server(
        uvicorn.Config(
            app,
            host=host,
            port=port,
            log_level="warning",
            access_log=False,
            timeout_keep_alive=keep_alive_s,
            timeout_graceful_shutdown=5,
        )
    )
