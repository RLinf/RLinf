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

"""RLinf control-plane routes mounted onto SRT and SGLang Diffusion FastAPI apps.

Server-mode rollout drives a managed SGLang HTTP server over loopback for
control operations (``run_task_method``, ``sync_hf_weight``, and
``abort_generation``). Payloads use binary ``application/x-rlinf-frame`` frames
encoded by :class:`BinaryFrameCodec` behind ``PeerWhitelistMiddleware``.
"""

from collections.abc import Collection
from typing import Any

from rlinf.hybrid_engines.sglang.common.peer_whitelist import WHITELISTED_PATHS
from rlinf.scheduler.transport.codec import BinaryFrameCodec
from rlinf.utils.logging import get_logger
from rlinf.workers.rollout.peer_whitelist import PeerWhitelistMiddleware

try:
    from fastapi import Request, Response
except ImportError:  # pragma: no cover - optional dependency
    Request = Any  # type: ignore[assignment,misc]
    Response = Any  # type: ignore[assignment,misc]

_CONTROL_CODEC = BinaryFrameCodec()


def encode_control_frame(obj: Any) -> bytes:
    """Encode an ``/rlinf/*`` control payload into a binary ``RLF1`` frame."""
    return bytes(_CONTROL_CODEC.encode(obj))


def decode_control_frame(raw: bytes) -> Any:
    """Decode a binary ``RLF1`` control payload."""
    if not raw:
        return None
    return _CONTROL_CODEC.decode(raw)


def _manager(request: Request):
    manager = getattr(request.app.state, "rlinf_manager", None)
    if manager is not None:
        return manager
    from sglang.srt.entrypoints.http_server import get_global_state

    return get_global_state().tokenizer_manager


async def rlinf_run_task_method(request: Request) -> Response:
    """Run a scheduler method through the runtime's control manager."""
    obj = decode_control_frame(await request.body())
    result = await _manager(request).run_task_method(obj, request)
    return Response(
        content=encode_control_frame(result),
        media_type=BinaryFrameCodec.CONTENT_TYPE,
    )


async def rlinf_sync_hf_weight(request: Request) -> dict:
    """Trigger an actor-to-scheduler weight sync over RLinf communication."""
    obj = decode_control_frame(await request.body())
    result = await _manager(request).sync_hf_weight(obj, request)
    return {"status": "ok", **(result if isinstance(result, dict) else {})}


async def rlinf_abort_generation(request: Request) -> dict:
    """Abort all in-flight generations."""
    obj = decode_control_frame(await request.body())
    await _manager(request).abort_generation(obj, request)
    return {"status": "ok"}


def add_rlinf_routes(
    app,
    *,
    manager=None,
    allowed_paths: Collection[str] | None = None,
) -> None:
    """Mount the three /rlinf/* control routes on a sglang FastAPI app.

    Also installs ``PeerWhitelistMiddleware`` guarding them. Must be called
    before uvicorn starts serving the app.
    """
    app.add_middleware(
        PeerWhitelistMiddleware,
        allowed_paths=WHITELISTED_PATHS if allowed_paths is None else allowed_paths,
    )
    if manager is not None:
        app.state.rlinf_manager = manager
    app.add_api_route("/rlinf/run_task_method", rlinf_run_task_method, methods=["POST"])
    app.add_api_route("/rlinf/sync_hf_weight", rlinf_sync_hf_weight, methods=["POST"])
    app.add_api_route(
        "/rlinf/abort_generation", rlinf_abort_generation, methods=["POST"]
    )
    get_logger().info(
        "RLinf control routes mounted: /rlinf/run_task_method, "
        "/rlinf/sync_hf_weight, /rlinf/abort_generation "
        "(peer-address whitelist enabled)"
    )
