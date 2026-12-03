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


import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests
import torch
from omegaconf import OmegaConf

from rlinf.workers.rollout.vllm import VllmHttpRolloutWorker


def test_external_worker_chat_and_lora_over_http():
    calls = []

    class Server(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, body))
            self.send_response(400 if body.get("model") == "unknown" else 200)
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
                [{"lora_name": "a"}], {"a": {"w": torch.ones(2)}}, "http", "v1"
            )
            assert out["finish"] == {"ok": True}
            assert calls[0] == ("/v1/chat/completions", prompt)
            start_path, start_body = calls[1]
            assert start_path == "/start_weight_update"
            assert start_body["update_id"]
            assert calls[-1] == (
                "/finish_weight_update",
                {"weight_version": "v1", "update_id": start_body["update_id"]},
            )
            with pytest.raises(requests.HTTPError):
                worker.generate_chat({"model": "unknown"})
            worker.shutdown()
        finally:
            server.shutdown()
            thread.join()


def test_managed_worker_replays_committed_adapter_after_restart(tmp_path):
    import base64
    import socket
    import sys

    from safetensors.torch import load

    from rlinf.workers.rollout.wte_http_launcher import ManagedServerConfig

    script = tmp_path / "server.py"
    script.write_text("""
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

class Server(BaseHTTPRequestHandler):
    adapter = {}
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body.get("weight_version") == "reject":
            self.send_response(409)
            self.end_headers()
            return
        if self.path == "/update_weights":
            Server.adapter = body["update_info"]
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(Server.adapter).encode())

HTTPServer(("127.0.0.1", int(sys.argv[1])), Server).serve_forever()
""")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    worker = VllmHttpRolloutWorker(OmegaConf.create({}), standalone=True)
    try:
        worker.init_worker(
            managed_server=ManagedServerConfig(
                command=[sys.executable, str(script), str(port)],
                port=port,
                startup_timeout_s=10,
            )
        )
        weights = {"a": {"w": torch.ones(2)}}
        worker.sync_lora_adapters([{"lora_name": "a"}], weights, "http", "v1")
        weights["a"]["w"].zero_()
        with pytest.raises(requests.HTTPError):
            worker.sync_lora_adapters([{"lora_name": "a"}], weights, "http", "reject")
        worker.shutdown()
        reply = worker.generate_chat({"model": "qwen", "messages": []})
        recovered = load(base64.b64decode(reply["safetensors_b64"]))
        assert torch.equal(recovered["w"], torch.ones(2))
    finally:
        worker.shutdown()
