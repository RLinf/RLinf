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

import pickle
from typing import Any, Optional

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response


def json_response(content: Any, *, status_code: int = 200) -> JSONResponse:
    """Build a FastAPI JSON response."""
    return JSONResponse(status_code=status_code, content=content)


def raw_response(
    content: Any,
    *,
    status_code: int = 200,
    media_type: Optional[str] = None,
    headers: Optional[dict[str, str]] = None,
) -> Response:
    """Build a raw FastAPI response (for example SSE streams or msgpack)."""
    return Response(
        content=content,
        status_code=status_code,
        media_type=media_type,
        headers=headers,
    )


def build_http_server(
    worker: Any,
    *,
    host: str,
    port: int,
    keep_alive_s: int,
) -> uvicorn.Server:
    """Build the FastAPI app and uvicorn server bound to ``worker``."""
    app = FastAPI(title="RLinf-SessionServer", version="1.0.0")

    @app.post("/sessions")
    async def handle_create_session(raw_request: Request):
        body = await raw_request.json()
        return await worker._create_session(body)

    @app.post("/sessions/{sid}/generate")
    async def handle_generate(sid: str, raw_request: Request):
        body = await raw_request.json()
        return await worker._generate(sid, body)

    @app.post("/sessions/{sid}/v1/chat/completions")
    async def handle_chat_completions(sid: str, raw_request: Request):
        body = await raw_request.json()
        return await worker._chat_completions(sid, body)

    @app.post("/sessions/{sid}/close")
    async def handle_close(sid: str, raw_request: Request):
        body = await raw_request.json()
        return await worker._close_session(sid, body)

    @app.post("/sessions/{sid}/reward")
    async def handle_reward(sid: str, raw_request: Request):
        body = await raw_request.json()
        return await worker._reward(sid, body)

    @app.post("/groups/{group_id}/abort")
    async def handle_abort(group_id: int, raw_request: Request):
        body = await raw_request.json()
        return await worker._abort(group_id, body)

    @app.post("/v1/embodied/step")
    async def handle_embodied_step(raw_request: Request):
        import msgpack

        body = msgpack.unpackb(await raw_request.body(), raw=False)
        try:
            policy_input = pickle.loads(body["policy_input"])
            actions = await worker._handle_embodied_train(
                policy_input,
                stage_id=body.get("stage_id"),
                routing_key=body.get("routing_key"),
                caller_rank=body.get("caller_rank"),
            )
            payload = {
                "actions": (
                    None
                    if actions is None
                    else pickle.dumps(actions, protocol=pickle.HIGHEST_PROTOCOL)
                ),
                "error": None,
            }
        except BaseException as exc:
            payload = {"actions": None, "error": f"{type(exc).__name__}: {exc}"}
        return Response(
            content=msgpack.packb(payload, use_bin_type=True),
            status_code=200,
            media_type="application/msgpack",
        )

    @app.post("/v1/embodied/eval")
    async def handle_embodied_eval(raw_request: Request):
        import msgpack

        body = msgpack.unpackb(await raw_request.body(), raw=False)
        try:
            obs = pickle.loads(body["obs"])
            actions = await worker._handle_embodied_eval(
                obs,
                stage_id=body.get("stage_id"),
                reset=bool(body.get("reset", False)),
                routing_key=body.get("routing_key"),
                caller_rank=body.get("caller_rank"),
            )
            payload = {
                "actions": pickle.dumps(actions, protocol=pickle.HIGHEST_PROTOCOL),
                "error": None,
            }
        except BaseException as exc:
            payload = {"actions": None, "error": f"{type(exc).__name__}: {exc}"}
        return Response(
            content=msgpack.packb(payload, use_bin_type=True),
            status_code=200,
            media_type="application/msgpack",
        )

    @app.get("/health")
    async def handle_health():
        return {"status": "healthy", "server_index": worker._server_index}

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
