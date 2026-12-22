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


"""CPU tests for the managed vLLM server and colocated FSDP weight sender."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import timedelta
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest
import requests
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

from rlinf.hybrid_engines.weight_syncer import BucketWeightSyncer
from rlinf.scheduler import Cluster, Worker
from rlinf.workers.rollout.vllm.server_worker import VLLMServerWorker
from rlinf.workers.rollout.vllm.wte.client import WteHttpClient
from rlinf.workers.rollout.vllm.wte.fsdp import sync_fsdp_buckets

# The external command serves just the stock endpoints needed by these workers.
_SERVER = """
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

assert sys.argv[1:3] == ["serve", "test-model"]
host = sys.argv[sys.argv.index("--host") + 1]
port = int(sys.argv[sys.argv.index("--port") + 1])
assert host == "127.0.0.1"
assert json.loads(sys.argv[sys.argv.index("--weight-transfer-config") + 1]) == {"backend": "ipc"}
assert os.environ["VLLM_SERVER_DEV_MODE"] == "1"
assert os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] == "1"

class Receiver(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        if self.path == "/weight_info":
            self.wfile.write(json.dumps({"weight_version": self.server.version}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with open(os.environ["TEST_LOG"], "a") as log:
            print(json.dumps([self.path, body]), file=log)
        if self.path == "/finish_weight_update":
            self.server.version = body["weight_version"]
        self.send_response(500 if self.path == os.environ.get("TEST_FAILURE") else 200)
        self.end_headers()

server = HTTPServer((host, port), Receiver)
server.version = None
server.serve_forever()
"""


@pytest.fixture
def server(tmp_path, monkeypatch):
    executable = tmp_path / "vllm"
    executable.write_text(f"#!{sys.executable}\n" + _SERVER)
    executable.chmod(0o700)
    cfg = OmegaConf.create(
        {
            "rollout": {
                "model": {"model_path": "test-model"},
                "vllm": {
                    "server_bin": str(executable),
                    "env": {"TEST_LOG": str(tmp_path / "requests")},
                    "log_path": str(tmp_path / "vllm.log"),
                },
            }
        }
    )
    # Run the real process manager without a Ray cluster or port lock.
    monkeypatch.setattr(Worker, "__init__", lambda self: None)
    monkeypatch.setattr(
        Worker, "acquire_free_port", lambda self: Cluster.find_free_port()
    )
    worker = VLLMServerWorker(cfg)
    try:
        yield worker, cfg.rollout.vllm.env
    finally:
        worker.stop()


def test_server_and_actor_use_one_initialized_receiver(server, tmp_path):
    worker, _ = server
    assert not worker.is_healthy()
    worker.init_server()
    assert worker.is_healthy()
    with pytest.raises(ValueError, match="weight_version"):
        worker.get_weight_version()
    with pytest.raises(ValueError, match="drain"):
        worker.pause_generation("abort")
    client = WteHttpClient.for_initialized_ipc(worker.get_server_url(), device_index=0)
    try:
        for version in (0, 7):
            worker.pause_generation()
            worker.start_weight_update()
            payload = {"names": ["weight"]}
            with patch(
                "rlinf.workers.rollout.vllm.wte.client._encode_cuda_ipc_handles",
                return_value=(payload, []),
            ):
                client.update_weights({"weight": torch.ones(2)})
            worker.finish_weight_update(version)
            assert worker.get_weight_version() == version
            worker.continue_generation()
    finally:
        client.close()
    worker.stop()
    assert not worker.is_healthy()
    records = (tmp_path / "requests").read_text().splitlines()
    expected = [["/init_weight_transfer_engine", {"init_info": {}}]]
    for version in (0, 7):
        expected.extend(
            [
                ["/pause?mode=wait&clear_cache=true", {}],
                ["/start_weight_update", {}],
                ["/update_weights", {"update_info": payload}],
                ["/finish_weight_update", {"weight_version": str(version)}],
                ["/resume", {}],
            ]
        )
    assert [json.loads(line) for line in records] == expected


def test_failed_server_init_releases_receiver(server, tmp_path):
    worker, env = server
    env.CUDA_VISIBLE_DEVICES = "1"
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        worker.init_server()
    del env.CUDA_VISIBLE_DEVICES
    env.TEST_FAILURE = "/init_weight_transfer_engine"
    with pytest.raises(requests.HTTPError):
        worker.init_server()
    assert not worker.is_healthy()
    with pytest.raises(RuntimeError, match="init_server"):
        worker.get_server_url()
    del env.TEST_FAILURE
    worker.init_server()
    assert worker.is_healthy()
    worker.pause_generation()
    worker.start_weight_update()
    worker.stop()
    assert "/resume" not in (tmp_path / "requests").read_text()


def _run_sender(rank: int, rendezvous: Path) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=rendezvous.as_uri(),
        timeout=timedelta(seconds=30),
    )
    client = WteHttpClient.for_initialized_ipc("http://127.0.0.1", device_index=rank)
    try:
        mesh = init_device_mesh("cpu", (2,))
        syncer = BucketWeightSyncer(
            bucket_size=4, bucket_dtype="bf16", bucket_device="cpu"
        )
        names = ["a", "b", "c"]
        if rank:
            names.reverse()
        state = {
            name: DTensor.from_local(torch.tensor([float(rank)]), mesh, [Shard(0)])
            for name in names
        }
        sent = []
        fail_on = None

        def update(tensors):
            (name,) = tensors
            sent.append(name)
            torch.testing.assert_close(
                tensors[name], torch.tensor([0, 1], dtype=torch.bfloat16)
            )
            if rank == 1 and name == fail_on:
                raise RuntimeError("receiver rejected weights")

        def sync():
            asyncio.run(sync_fsdp_buckets(client, syncer, state, names, version=19))

        with patch.object(client, "update_weights", update):
            sync()
            assert sent == ["a", "b", "c"]

            # A failure on either the first or last send must reach both ranks.
            for fail_on, expected in (("a", ["a"]), ("c", ["a", "b", "c"])):
                sent.clear()
                error = "receiver rejected" if rank else "Another FSDP rank"
                with pytest.raises(RuntimeError, match=error):
                    sync()
                assert sent == expected

            # The first send must already be running during the next gather.
            started, gathered = Event(), Event()

            class InterruptedGather(BucketWeightSyncer):
                def iter_buckets(self, state_dict, version):
                    for i, bucket in enumerate(
                        super().iter_buckets(state_dict, version)
                    ):
                        if i == 1:
                            assert started.wait(timeout=5)
                            gathered.set()
                            if rank == 1:
                                raise ValueError("staging failed")
                        yield bucket

            def slow_update(tensors):
                started.set()
                assert gathered.wait(timeout=5)
                update(tensors)

            sent.clear()
            syncer = InterruptedGather(
                bucket_size=4, bucket_dtype="bf16", bucket_device="cpu"
            )
            with patch.object(client, "update_weights", slow_update):
                if rank:
                    with pytest.raises(ValueError, match="staging failed"):
                        sync()
                else:
                    with pytest.raises(RuntimeError, match="Another FSDP rank"):
                        sync()
            assert sent == ["a"]

            sent.clear()
            if rank:
                del state["b"]
            with pytest.raises(ValueError, match="bucket plan"):
                sync()
            assert not sent
    finally:
        client.close()
        dist.destroy_process_group()


def test_fsdp_ranks_gather_and_stop_together(tmp_path):
    torch.multiprocessing.spawn(_run_sender, args=(tmp_path / "group",), nprocs=2)
