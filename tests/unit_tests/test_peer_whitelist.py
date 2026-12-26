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

"""Tests for the peer-address whitelist of sglang servers.

Two parts:

- The middleware itself, driven directly with hand-built scopes (a plain
  inner app counts whether the handler ran), so no server, FastAPI, or
  sglang is needed — this file must run in the embodied-only CI
  environment too.
- The URL split the whitelist forces on ``SGLangServerProcess``: the
  control-plane base URL stays loopback even when the server advertises
  its node IP, and the advertise URL keeps pointing at the node IP for
  router registration. These cases need SGLang and skip without it.
"""

import asyncio
from typing import Any, MutableMapping

import pytest

from rlinf.hybrid_engines.sglang.common.peer_whitelist import (
    EMBODIED_WHITELISTED_PATHS,
    WHITELISTED_PATHS,
)
from rlinf.workers.rollout.peer_whitelist import PeerWhitelistMiddleware

# The three pickled control routes plus an arbitrary other endpoint.
LOCAL_ONLY_PATHS = [
    "/rlinf/run_task_method",
    "/rlinf/sync_hf_weight",
    "/update_weight_version",
    "/pause_generation",
]

# Variants of whitelisted or control paths that must NOT match exactly.
PATH_DEFORMATIONS = [
    "/rlinf%2Frun_task_method",  # undecoded percent-encoding
    "/rlinf/run_task_method",  # decoded form
    "//generate",  # doubled leading slash
    "/generate/",  # trailing slash
    "/GENERATE",  # case change
    "/Generate",
    "/gen%65rate",  # percent-encoded letter
    "/generate/..",
    "/health/",
    "/server_info/",
    "/model_info?",
]


def _drive(
    path: str, client: Any, allowed_paths: Any = None
) -> tuple[bool, int, bytes]:
    """Run one request through the middleware over a counting inner app.

    Args:
        path: The request path as the server would deliver it in
            ``scope["path"]``.
        client: The ``scope["client"]`` tuple, or ``None`` for a scope
            without a client address.
        allowed_paths: Optional override allowlist passed to the middleware.

    Returns:
        ``(handler_ran, status, body)`` — whether the inner app was reached,
        the HTTP status it (or the middleware) produced, and the response body.
    """
    handler_ran = False

    async def app(scope, receive, send):
        nonlocal handler_ran
        handler_ran = True
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    messages: list[MutableMapping[str, Any]] = []

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [],
        "client": client,
        "server": ("10.0.0.1", 80),
    }
    paths = WHITELISTED_PATHS if allowed_paths is None else allowed_paths
    middleware = PeerWhitelistMiddleware(app, allowed_paths=paths)
    asyncio.run(middleware(scope, receive, send))
    status = next(m["status"] for m in messages if m["type"] == "http.response.start")
    body = b"".join(
        m.get("body", b"") for m in messages if m["type"] == "http.response.body"
    )
    return handler_ran, status, body


class TestPeerWhitelistMiddleware:
    def test_local_peer_reaches_everything(self):
        for host in ("127.0.0.1", "::1"):
            for path in ["/generate", "/health", *LOCAL_ONLY_PATHS]:
                handler_ran, status, _ = _drive(path, (host, 40000))
                assert handler_ran, f"{host} {path}: handler must run"
                assert status == 200, f"{host} {path}: got {status}"

    def test_remote_peer_passes_only_the_whitelisted_paths(self):
        peer = ("10.208.10.188", 40000)
        for path in ("/generate", "/health", "/server_info", "/model_info"):
            handler_ran, status, _ = _drive(path, peer)
            assert handler_ran, f"{path}: handler must run"
            assert status == 200, f"{path}: got {status}"
        for path in LOCAL_ONLY_PATHS:
            handler_ran, status, body = _drive(path, peer)
            assert not handler_ran, f"{path}: handler must not run"
            assert status == 403, f"{path}: got {status}"
            assert b"permitted paths" in body
            assert b"router-facing" not in body

    def test_remote_peer_path_deformations_stay_denied(self):
        peer = ("10.208.10.188", 40000)
        for path in PATH_DEFORMATIONS:
            handler_ran, status, _ = _drive(path, peer)
            assert not handler_ran, f"{path}: handler must not run"
            assert status == 403, f"{path}: got {status}"

    def test_scope_without_client_address_is_treated_as_remote(self):
        # An address we cannot verify gets the untrusted treatment: the
        # whitelist applies even though the peer is unknown.
        handler_ran, status, _ = _drive("/rlinf/run_task_method", None)
        assert not handler_ran
        assert status == 403
        handler_ran, status, _ = _drive("/generate", None)
        assert handler_ran
        assert status == 200

    def test_remote_peer_embodied_whitelist_allows_actions_only(self):
        peer = ("10.208.10.188", 40000)
        for path in (
            "/v1/actions/generations",
            "/rollout/generate",
            "/health",
            "/server_info",
            "/model_info",
        ):
            handler_ran, status, _ = _drive(
                path, peer, allowed_paths=EMBODIED_WHITELISTED_PATHS
            )
            assert handler_ran, f"{path}: handler must run"
            assert status == 200, f"{path}: got {status}"
        for path in LOCAL_ONLY_PATHS:
            handler_ran, status, _ = _drive(
                path, peer, allowed_paths=EMBODIED_WHITELISTED_PATHS
            )
            assert not handler_ran, f"{path}: handler must not run"
            assert status == 403, f"{path}: got {status}"

    def test_non_http_scopes_pass_through(self):
        handler_ran = False

        async def app(scope, receive, send):
            nonlocal handler_ran
            handler_ran = True

        async def receive():
            raise AssertionError("lifespan does not read the request body")

        async def send(message):
            raise AssertionError("middleware must not answer lifespan itself")

        scope = {"type": "lifespan", "asgi": {"version": "3.0"}}
        asyncio.run(
            PeerWhitelistMiddleware(app, allowed_paths=WHITELISTED_PATHS)(
                scope, receive, send
            )
        )
        assert handler_ran

    def test_wte_peer_whitelist_tiers_owner_sender_and_remote_peers(self):
        from types import SimpleNamespace

        from rlinf.workers.rollout.vllm.process import WtePeerWhitelist

        async def run(peer_ip: str, path: str) -> tuple[bool, int]:
            reached = False
            messages: list[MutableMapping[str, Any]] = []

            async def app(scope, receive, send):
                nonlocal reached
                reached = True
                await send(
                    {"type": "http.response.start", "status": 200, "headers": []}
                )
                await send({"type": "http.response.body", "body": b"ok"})

            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            async def send(message):
                messages.append(message)

            scope = {
                "type": "http",
                "path": path,
                "client": (peer_ip, 40000),
                "app": SimpleNamespace(
                    state=SimpleNamespace(
                        args=SimpleNamespace(
                            host="10.0.0.1", rlinf_wte_sender_ip="10.0.0.2"
                        )
                    )
                ),
            }
            await WtePeerWhitelist(app)(scope, receive, send)
            status = next(
                m["status"] for m in messages if m["type"] == "http.response.start"
            )
            return reached, status

        assert asyncio.run(run("10.0.0.1", "/pause")) == (True, 200)
        assert asyncio.run(run("10.0.0.2", "/update_weights")) == (True, 200)
        assert asyncio.run(run("10.0.0.2", "/pause")) == (False, 403)
        assert asyncio.run(run("10.0.0.3", "/v1/completions")) == (True, 200)
        assert asyncio.run(run("10.0.0.3", "/update_weights")) == (False, 403)


class TestControlPlaneUrl:
    def _unstarted_process(self, bind_host, advertise_host, server_type="srt"):
        from rlinf.workers.rollout.sglang.process import SGLangServerProcess

        process = SGLangServerProcess(
            server_args_kwargs={},
            acquire_free_port=lambda *_: 0,
            server_type=server_type,
            bind_host=bind_host,
            advertise_host=advertise_host,
        )
        # The URL accessors only read the port; set it directly so the
        # test does not spawn a real sglang server in start().
        process._server_port = 31234
        return process

    def test_control_url_stays_loopback_when_advertising_node_ip(self):
        # session_server.enable path: bind 0.0.0.0, advertise the node IP.
        # A worker connecting to its own node IP presents that IP as the
        # TCP peer, which the whitelist rejects on the /rlinf/* control
        # routes, so the control-plane client must stay on loopback.
        process = self._unstarted_process("0.0.0.0", "10.208.10.188")
        assert process.get_control_url() == "http://127.0.0.1:31234"
        assert process.get_server_url() == "http://10.208.10.188:31234"

    def test_control_url_is_loopback_without_session_server(self):
        # Legacy path: both addresses are loopback, so control-plane
        # clients behave exactly as before the whitelist existed.
        process = self._unstarted_process("127.0.0.1", "127.0.0.1")
        assert process.get_control_url() == "http://127.0.0.1:31234"
        assert process.get_server_url() == "http://127.0.0.1:31234"

    @pytest.mark.parametrize("host", ["127.0.0.1", "10.208.10.188"])
    def test_diffusion_control_url_stays_loopback(self, host):
        process = self._unstarted_process("0.0.0.0", host, server_type="embodied")
        assert process.get_control_url() == "http://127.0.0.1:31234"
        assert process.get_server_url() == f"http://{host}:31234"


@pytest.mark.parametrize("allowed_paths", [None, EMBODIED_WHITELISTED_PATHS])
def test_add_rlinf_routes_enforces_peer_whitelist(allowed_paths):
    httpx = pytest.importorskip("httpx")
    fastapi = pytest.importorskip("fastapi")
    FastAPI = fastapi.FastAPI

    from rlinf.hybrid_engines.sglang.common.http_routes import (
        add_rlinf_routes,
        decode_control_frame,
        encode_control_frame,
    )
    from rlinf.scheduler.transport.codec import BinaryFrameCodec

    class Manager:
        async def run_task_method(self, obj, request):
            return {"version": obj}

        async def sync_hf_weight(self, obj, request):
            return {"version": obj}

        async def abort_generation(self, obj, request):
            return None

    app = FastAPI()
    add_rlinf_routes(app, manager=Manager(), allowed_paths=allowed_paths)

    async def run():
        for host in ("127.0.0.1", "10.208.10.188"):
            transport = httpx.ASGITransport(app=app, client=(host, 40000))
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                remote_blocked = host != "127.0.0.1"
                for method in ("run_task_method", "sync_hf_weight", "abort_generation"):
                    response = await client.post(
                        f"/rlinf/{method}",
                        content=encode_control_frame(7),
                        headers={"Content-Type": BinaryFrameCodec.CONTENT_TYPE},
                    )
                    assert response.status_code == (403 if remote_blocked else 200)
                    if not remote_blocked:
                        if method == "run_task_method":
                            assert decode_control_frame(response.content) == {
                                "version": 7
                            }
                        elif method == "sync_hf_weight":
                            assert response.json()["version"] == 7

    asyncio.run(run())


def test_control_frame_codec_roundtrip():
    from rlinf.hybrid_engines.sglang.common.http_routes import (
        decode_control_frame,
        encode_control_frame,
    )
    from rlinf.hybrid_engines.sglang.common.io_struct import (
        AbortGenerationInput,
        SyncHFWeightInput,
        TaskMethodInput,
    )
    from rlinf.scheduler.manager.worker_manager import WorkerAddress

    sync_in = SyncHFWeightInput(pause_mode="retract")
    raw_sync = encode_control_frame(sync_in)
    assert raw_sync.startswith(b"RLF1")
    assert decode_control_frame(raw_sync) == sync_in

    abort_in = AbortGenerationInput()
    assert decode_control_frame(encode_control_frame(abort_in)) == abort_in

    # Custom Python objects (e.g. WorkerAddress in init_rlinf_worker) round-trip
    # automatically inside control frames without type registration.
    addr = WorkerAddress("rollout", 0)
    task_in = TaskMethodInput(method_name="init_rlinf_worker", args=[addr, "sync"])
    raw_task = encode_control_frame(task_in)
    assert raw_task.startswith(b"RLF1")
    restored = decode_control_frame(raw_task)
    assert restored.method_name == "init_rlinf_worker"
    assert restored.args == [addr, "sync"]


def test_http_client_preserves_headers_and_raises_status_error():
    import pickle

    from aiohttp import web

    from rlinf.hybrid_engines.sglang.common.http_routes import (
        decode_control_frame,
        encode_control_frame,
    )
    from rlinf.scheduler.transport.codec import BinaryFrameCodec
    from rlinf.scheduler.transport.errors import TransportError
    from rlinf.utils.http_client import HTTPStatusError, InferenceHTTPClient

    async def run():
        async def handle(request):
            if request.path == "/fail":
                return web.Response(status=409, text="conflict")
            if request.path == "/rlinf/run_task_method":
                payload = decode_control_frame(await request.read())
                return web.Response(
                    body=encode_control_frame({"echo": payload}),
                    content_type=BinaryFrameCodec.CONTENT_TYPE,
                )
            return web.json_response(
                {
                    "routing": request.headers.get("X-Routing-Key"),
                    "version": 7,
                }
            )

        app = web.Application()
        app.router.add_post("/{path:.*}", handle)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        client = InferenceHTTPClient(f"http://127.0.0.1:{port}")
        headers = {"X-Routing-Key": "session-1"}
        try:
            for path in ("/rlinf/sync_hf_weight", "/generate"):
                response = await client.async_post(path, {}, headers=headers)
                assert response["routing"] == "session-1"
                assert headers == {"X-Routing-Key": "session-1"}
            assert (await client.async_sync_hf_weight())["version"] == 7
            assert await client.async_run_task_method({"k": 1}) == {"echo": {"k": 1}}
            with pytest.raises(HTTPStatusError) as error:
                await client.async_post("/fail", {})
            assert isinstance(error.value, TransportError)
            assert error.value.status == 409
            assert error.value.body == "conflict"
            restored = pickle.loads(pickle.dumps(error.value))
            assert isinstance(restored, HTTPStatusError)
            assert restored.status == 409
            assert restored.body == "conflict"
        finally:
            await client.aclose()
            await runner.cleanup()

    asyncio.run(run())


if __name__ == "__main__":
    pytest.main([__file__])
