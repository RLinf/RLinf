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


import base64
import json
import os
import signal
import socket
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests
import torch
from omegaconf import OmegaConf
from safetensors.torch import load

from rlinf.workers.rollout.vllm import VllmHttpRolloutWorker
from rlinf.workers.rollout.wte_http_launcher import ManagedServerConfig


def _adapter(name):
    return {
        "lora_name": name,
        "peft_config": {"r": 1, "lora_alpha": 1, "target_modules": ["q_proj"]},
    }


def test_external_worker_chat_and_lora_over_http(monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "1")
    calls = []

    class Server(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, body))
            status = 400 if body.get("model") == "unknown" else 200
            if (
                self.path == "/finish_weight_update"
                and body.get("weight_version") == "reject"
            ):
                status = 409
            self.send_response(status)
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

    with ThreadingHTTPServer(("127.0.0.1", 0), Server) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            cfg = OmegaConf.create(
                {"rollout": {"vllm_http_url": f"http://127.0.0.1:{server.server_port}"}}
            )
            worker = VllmHttpRolloutWorker(cfg, standalone=True)
            worker.init_worker()
            assert worker.client.device_index == 1
            prompt = {
                "model": "qwen",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Describe the image."},
                            {
                                "type": "image_url",
                                "image_url": {"url": "https://example.org/photo.jpg"},
                            },
                        ],
                    }
                ],
            }
            assert worker.generate_chat(prompt) == {"ok": True}
            out = worker.sync_lora_adapters(
                [_adapter("a")], {"a": {"w": torch.ones(2)}}, "http", "v1"
            )
            assert out["finish"] == {"ok": True}
            assert calls[0] == ("/v1/chat/completions", prompt)
            assert calls[1] == ("/pause?mode=wait&clear_cache=true", {})
            assert calls[-1] == ("/resume", {})
            start_path, start_body = calls[2]
            assert start_path == "/start_weight_update"
            assert start_body["update_id"]
            assert calls[-2] == (
                "/finish_weight_update",
                {"weight_version": "v1", "update_id": start_body["update_id"]},
            )
            count = len(calls)
            with pytest.raises(KeyError, match="missing"):
                worker.sync_lora_adapters(
                    [_adapter("a"), _adapter("missing")],
                    {"a": {"w": torch.ones(2)}},
                    "http",
                )
            assert len(calls) == count
            assert worker.generate_chat(prompt) == {"ok": True}
            with pytest.raises(requests.HTTPError):
                worker.generate_chat({"model": "unknown"})
            with pytest.raises(requests.HTTPError):
                worker.sync_lora_adapters(
                    [_adapter("a")], {"a": {"w": torch.zeros(2)}}, "http", "reject"
                )
            assert calls[-1][0] == "/abort_weight_update"
            count = len(calls)
            with pytest.raises(RuntimeError, match="Restore the receiver"):
                worker.generate_chat(prompt)
            assert len(calls) == count
            worker.shutdown()
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def managed_server(tmp_path):
    script = tmp_path / "server.py"
    script.write_text("""
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

class Server(BaseHTTPRequestHandler):
    adapters = {}
    active = None
    version = None
    paused = False
    healthy = True

    def reply(self, status, body):
        self.send_response(status)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def do_GET(self):
        self.reply(200 if Server.healthy else 503, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.startswith("/pause?"):
            Server.paused = True
        elif self.path == "/resume":
            Server.paused = False
        elif self.path == "/start_weight_update":
            assert Server.paused
            Server.active = body.get("lora_adapter", {}).get("lora_name")
        elif self.path == "/update_weights":
            Server.adapters[Server.active] = body["update_info"]["safetensors_b64"]
        elif self.path == "/finish_weight_update":
            if Server.active == "reject":
                return self.reply(409, {})
            if "weight_version" in body:
                Server.version = body["weight_version"]
        elif self.path == "/v1/chat/completions":
            if body.get("fail") and not os.path.exists(sys.argv[2]):
                open(sys.argv[2], "w").close()
                Server.healthy = False
                return self.reply(503, {})
            return self.reply(503 if Server.paused else 200, {
                "adapters": Server.adapters, "version": Server.version,
                "pid": os.getpid(), "devices": os.environ["CUDA_VISIBLE_DEVICES"],
            })
        self.reply(200, {})

HTTPServer(("127.0.0.1", int(sys.argv[1])), Server).serve_forever()
""")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return ManagedServerConfig(
        command=[sys.executable, str(script), str(port), str(tmp_path / "failed")],
        port=port,
        startup_timeout_s=10,
    )


def test_managed_worker_recovers_committed_adapters(managed_server):
    worker = VllmHttpRolloutWorker(OmegaConf.create({}), standalone=True)
    weights = {"a": {"w": torch.ones(2)}, "b": {"w": torch.full((2,), 2)}}
    try:
        worker.init_worker(managed_server=managed_server)
        with pytest.raises(RuntimeError, match="shutdown"):
            worker.init_worker(managed_server=managed_server)
        worker.sync_lora_adapters([_adapter("a")], weights, "http", "v1")
        worker.sync_lora_adapters([_adapter("a")], weights, "http")
        weights["a"]["w"].zero_()
        pid = worker.generate_chat({})["pid"]
        os.kill(pid, signal.SIGKILL)
        with pytest.raises(requests.RequestException):
            worker.generate_chat({}, retry_on_ft=False)
        restored = worker.generate_chat({})
        assert restored["pid"] != pid
        assert restored["version"] == "v1"
        assert torch.equal(
            load(base64.b64decode(restored["adapters"]["a"]))["w"], torch.ones(2)
        )

        # B commits before the receiver partially writes and rejects another adapter.
        with pytest.raises(requests.HTTPError):
            worker.sync_lora_adapters(
                [_adapter("b"), _adapter("reject")],
                {**weights, "reject": weights["a"]},
                "http",
                "v2",
            )
        restored = worker.generate_chat({})
        assert restored["version"] == "v2"
        assert set(restored["adapters"]) == {"a", "b"}
        assert torch.equal(
            load(base64.b64decode(restored["adapters"]["b"]))["w"], weights["b"]["w"]
        )
        assert worker.generate_chat({"fail": True})["pid"] != restored["pid"]
    finally:
        worker.shutdown()
    with pytest.raises(RuntimeError, match="init_worker"):
        worker.generate_chat({})
    worker.init_worker(managed_server=managed_server)
    try:
        assert worker.generate_chat({})["adapters"] == {}
    finally:
        worker.shutdown()


def test_managed_worker_uses_assigned_devices(managed_server, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,7")
    worker = VllmHttpRolloutWorker(OmegaConf.create({}), standalone=True)
    managed_server.gpu_ids = "1"
    try:
        worker.init_worker(managed_server=managed_server)
        assert worker.generate_chat({})["devices"] == "7"
        assert worker.client.device_index == 1
    finally:
        worker.shutdown()
    managed_server.gpu_ids = "0,1"
    try:
        worker.init_worker(managed_server=managed_server)
        assert worker.generate_chat({})["devices"] == "3,7"
        with pytest.raises(ValueError, match="single colocated"):
            worker.sync_full_weights({})
    finally:
        worker.shutdown()


@pytest.mark.parametrize(
    ("fail_first_replay", "boot_status"), [(False, 200), (True, 200), (False, 404)]
)
def test_chat_overlapping_managed_restart(
    managed_server, monkeypatch, fail_first_replay, boot_status
):
    worker = VllmHttpRolloutWorker(OmegaConf.create({}), standalone=True)
    admitted, before_replay, received = (threading.Event() for _ in range(3))
    try:
        worker.init_worker(managed_server=managed_server)
        worker.sync_lora_adapters(
            [_adapter("a")], {"a": {"w": torch.ones(2)}}, "http", "v1"
        )
        pid = worker.generate_chat({})["pid"]
        send = requests.Session.post

        def race(session, url, **kwargs):
            nonlocal fail_first_replay
            if url.endswith("/v1/chat/completions") and not admitted.is_set():
                admitted.set()
                assert before_replay.wait(10)
                response = send(session, url, **kwargs)
                assert (
                    response.json()["version"] is None
                )  # Fresh server, original checkpoint.
                response.status_code = boot_status
                received.set()
                return response
            if "/pause?" in url and not before_replay.is_set():
                before_replay.set()
                assert received.wait(10)
                if fail_first_replay:
                    fail_first_replay = False
                    raise requests.ConnectionError("replay interrupted")
            return send(session, url, **kwargs)

        monkeypatch.setattr(requests.Session, "post", race)
        with ThreadPoolExecutor(2) as pool:
            reply = pool.submit(worker.generate_chat, {})
            assert admitted.wait(10)
            os.kill(pid, signal.SIGKILL)
            if fail_first_replay:
                with pytest.raises(
                    requests.ConnectionError, match="replay interrupted"
                ):
                    worker.ensure_healthy_and_catchup()
            else:
                assert worker.ensure_healthy_and_catchup()
            assert reply.result(15)["version"] == "v1"
    finally:
        worker.shutdown()


def test_managed_uuid_defers_cuda_lookup_until_ipc(managed_server, monkeypatch):
    from types import SimpleNamespace
    from uuid import UUID

    identifier = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    managed_server.env["CUDA_VISIBLE_DEVICES"] = identifier
    worker = VllmHttpRolloutWorker(OmegaConf.create({}), standalone=True)
    try:
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
        worker.init_worker(managed_server=managed_server)
        assert worker.generate_chat({})["devices"] == identifier
        with pytest.raises(ValueError, match="Expected one visible CUDA device"):
            worker.sync_full_weights({})
        # An empty IPC checkpoint exercises start/finish without sending a CUDA handle.
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
        uuids = [UUID(int=1), UUID(identifier[4:])]
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda i: SimpleNamespace(uuid=uuids[i]),
        )
        worker.sync_full_weights({}, "v1")
        assert worker.client.device_index == 1
    finally:
        worker.shutdown()
