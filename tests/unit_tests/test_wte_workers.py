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
import os
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import requests
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

from rlinf.hybrid_engines.weight_syncer import BucketWeightSyncer
from rlinf.scheduler import Cluster, Worker, WorkerAddress
from rlinf.scheduler.manager import ConnectionManager
from rlinf.workers.rollout.utils import bind_rollout_weight_sync
from rlinf.workers.rollout.vllm import process
from rlinf.workers.rollout.vllm.server_worker import VLLMServerWorker
from rlinf.workers.rollout.vllm.wte.client import WteHttpClient
from rlinf.workers.rollout.vllm.wte.fsdp import sync_fsdp_buckets


class Receiver(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        if self.path == "/weight_info":
            self.wfile.write(
                json.dumps({"weight_version": self.server.version}).encode()
            )

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        with open(os.environ["TEST_LOG"], "a") as log:
            print(json.dumps([self.path, body]), file=log)
        if self.path == "/finish_weight_update":
            self.server.version = body["weight_version"]
        self.send_response(500 if self.path == os.environ.get("TEST_FAILURE") else 200)
        self.end_headers()


def _serve_test_model(args, parent_pid):
    os.setpgrp()
    process._configure_server_env(args["weight_transfer_config"]["backend"])
    assert args["model"] == "test-model"
    assert args["host"] == "127.0.0.1"
    assert args["weight_transfer_config"] == {"backend": "ipc"}
    assert args["pipeline_parallel_size"] == 1
    assert args["dtype"] == "bfloat16"
    assert args["max_num_seqs"] == 4
    assert args["max_model_len"] == 64
    assert args["gpu_memory_utilization"] == 0.15
    assert args["enable_prefix_caching"] is False
    assert os.environ["VLLM_SERVER_DEV_MODE"] == "1"
    assert os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] == "1"
    assert sys.executable == os.environ["TEST_PYTHON"]
    assert "MASTER_PORT" not in os.environ
    assert os.getppid() == parent_pid
    with HTTPServer((args["host"], args["port"]), Receiver) as server:
        server.version = None
        server.serve_forever()


@pytest.fixture
def server(tmp_path, monkeypatch):
    from rlinf.config import validate_rollout_cfg

    monkeypatch.setenv("TEST_LOG", str(tmp_path / "requests"))
    monkeypatch.setenv("TEST_PYTHON", sys.executable)
    monkeypatch.setenv("MASTER_PORT", "12345")
    monkeypatch.setattr(process, "_run_vllm_server", _serve_test_model)
    cfg = OmegaConf.create(
        {
            "runner": {"seq_length": 64},
            "rollout": {
                "rollout_backend": "vllm",
                "return_logprobs": True,
                "model": {
                    "model_path": "test-model",
                    "model_type": "qwen2.5",
                    "precision": "bf16",
                },
                "max_running_requests": 4,
                "tensor_parallel_size": 1,
                "gpu_memory_utilization": 0.15,
                "vllm": {
                    "backend_type": "server",
                    "enable_prefix_caching": False,
                },
            },
        }
    )
    validate_rollout_cfg(cfg.rollout, OmegaConf.create({}))
    # Run the real process manager without a Ray cluster or port lock.
    monkeypatch.setattr(Worker, "__init__", lambda self: None)
    monkeypatch.setattr(
        Worker, "acquire_free_port", lambda self: Cluster.find_free_port()
    )
    manager = ConnectionManager()
    monkeypatch.setattr(ConnectionManager, "get_proxy", lambda: manager)
    worker = VLLMServerWorker(cfg)
    worker._worker_address = WorkerAddress("rollout", 0)
    try:
        yield worker
    finally:
        worker.stop()


def test_disaggregated_server_preserves_pipeline_ranks(server):
    worker = server
    cfg = worker._cfg
    cfg.rollout.pipeline_parallel_size = 2
    receiver = VLLMServerWorker(cfg, SimpleNamespace(is_disaggregated=True))
    args = receiver._build_server_args()
    assert args["weight_transfer_config"] == {"backend": "nccl"}
    assert args["tensor_parallel_size"] == 1
    assert args["pipeline_parallel_size"] == 2


def test_server_and_actor_use_one_initialized_receiver(server, tmp_path):
    worker = server
    assert not worker.is_healthy()
    worker.init_worker()
    assert worker.is_healthy()
    assert os.environ["MASTER_PORT"] == "12345"
    with pytest.raises(ValueError, match="weight_version"):
        worker.get_weight_version()
    with pytest.raises(ValueError, match="retract"):
        worker.pause_generation("abort")
    manager = ConnectionManager.get_proxy()
    name = worker.worker_address.get_name()
    assert manager.get_http_endpoint(name) == worker.get_server_url()
    actor = SimpleNamespace(
        cfg=worker._cfg,
        _cfg={},
        _rollout_group_name="rollout",
        _component_placement=SimpleNamespace(is_disaggregated=False),
        _weight_dst_rank_in_rollout=(0, 0),
        torch_device_type="cpu",
        device=0,
        bucket_capacity=32,
        param_names_need_sync=["weight"],
    )
    payload = {"names": ["weight"]}
    with (
        ExitStack() as resources,
        patch("rlinf.workers.rollout.vllm.wte.fsdp.validate_cuda_device"),
        patch.object(dist, "get_world_size", return_value=1),
        patch(
            "rlinf.workers.rollout.vllm.wte.client._encode_cuda_ipc_handles",
            return_value=(payload, []),
        ),
    ):
        sync, close = bind_rollout_weight_sync(actor)
        resources.callback(close)
        for version in (0, 7):
            worker.pause_generation()
            sync({"weight": torch.ones(2)}, version=version)
            assert worker.get_weight_version() == version
            worker.continue_generation()
    worker.stop()
    assert not worker.is_healthy()
    assert manager.get_http_endpoint(name) is None
    records = (tmp_path / "requests").read_text().splitlines()
    expected = [["/init_weight_transfer_engine", {"init_info": {}}]]
    for version in (0, 7):
        expected.extend(
            [
                ["/pause?mode=keep&clear_cache=true", {}],
                ["/start_weight_update", {}],
                ["/update_weights", {"update_info": payload}],
                ["/finish_weight_update", {"weight_version": str(version)}],
                ["/resume", {}],
            ]
        )
    assert [json.loads(line) for line in records] == expected


def test_failed_server_init_releases_receiver(server, tmp_path, monkeypatch):
    worker = server
    monkeypatch.setenv("TEST_FAILURE", "/init_weight_transfer_engine")
    worker.init_worker()
    assert worker.is_healthy()
    worker.pause_generation("in_place")
    client = WteHttpClient(worker.get_server_url(), device_index=0)
    try:
        with pytest.raises(requests.HTTPError):
            client.start_weight_update()
    finally:
        client.close()
        worker.stop()
    assert not worker.is_healthy()
    with pytest.raises(RuntimeError, match="init_worker"):
        worker.get_server_url()
    assert "clear_cache=false" in (tmp_path / "requests").read_text()
    assert "/resume" not in (tmp_path / "requests").read_text()


def test_launcher_rejects_foreign_listener_before_spawn():
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        launcher = process.VLLMServerProcess({}, other.getsockname()[1])
        with pytest.raises(OSError):
            launcher.start()
        assert launcher._proc is None
        launcher.stop()


def test_launcher_rejects_foreign_listener_after_spawn():
    from threading import Thread

    with HTTPServer(("127.0.0.1", 0), Receiver) as other:
        thread = Thread(target=other.serve_forever)
        thread.start()
        launcher = process.VLLMServerProcess({}, other.server_port)
        try:
            launcher._proc = process.mp.get_context("spawn").Process(
                target=time.sleep, args=(30,)
            )
            launcher._proc.start()
            assert requests.get(launcher.base_url + "/health", timeout=3).ok
            assert not launcher.is_alive()
        finally:
            launcher.stop()
            other.shutdown()
            thread.join()


def _leave_child_running(args, parent_pid):
    os.setpgrp()
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    Path(os.environ["TEST_PID"]).write_text(str(child.pid))


def test_launcher_stops_workers_after_leader_exit(monkeypatch, tmp_path):
    import psutil

    monkeypatch.setattr(process, "_run_vllm_server", _leave_child_running)
    marker = tmp_path / "pid"
    monkeypatch.setenv("TEST_PID", str(marker))
    launcher = process.VLLMServerProcess({}, Cluster.find_free_port())
    with pytest.raises(RuntimeError, match="exited during startup"):
        launcher.start()
    assert launcher._proc is None
    pid = int(marker.read_text())
    deadline = time.monotonic() + 5
    while psutil.pid_exists(pid):
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                break
        except psutil.NoSuchProcess:
            break
        if time.monotonic() > deadline:
            pytest.fail("Engine survived the exit of the server process")
        time.sleep(0.05)


def test_watchdog_stops_service_after_worker_death():
    import psutil

    service = (
        "import os,sys; "
        "from rlinf.workers.rollout.vllm.process import _watch_parent; "
        "_watch_parent(int(sys.argv[1]))"
    )
    parent_code = (
        "import os, subprocess, sys, time; "
        f"p=subprocess.Popen([sys.executable, '-c', {service!r}, str(os.getpid())], start_new_session=True); "
        "print(p.pid, flush=True); time.sleep(60)"
    )
    with subprocess.Popen(
        [sys.executable, "-c", parent_code], stdout=subprocess.PIPE
    ) as parent:
        child = psutil.Process(int(parent.stdout.readline()))
        parent.kill()
        parent.wait(timeout=5)
        try:
            deadline = time.monotonic() + 20
            while child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
                if time.monotonic() > deadline:
                    pytest.fail("Service survived the death of its owner")
                time.sleep(0.05)
        finally:
            if child.is_running():
                child.kill()


def _run_sender(rank: int, rendezvous: Path) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=rendezvous.as_uri(),
        timeout=timedelta(seconds=30),
    )
    client = WteHttpClient("http://127.0.0.1", device_index=rank)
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
            asyncio.run(sync_fsdp_buckets([client], syncer, state, names, version=19))

        with (
            patch.object(client, "update_weights", update),
            patch.object(client, "_post", return_value={}) as post,
        ):
            sync()
            assert sent == ["a", "b", "c"]

            # A failure on either the first or last send must reach both ranks.
            for fail_on, expected in (("a", ["a"]), ("c", ["a", "b", "c"])):
                sent.clear()
                error = "receiver rejected" if rank else "Another FSDP rank"
                with pytest.raises(RuntimeError, match=error):
                    sync()
                assert sent == expected

            assert [call.args[0] for call in post.call_args_list].count(
                "/finish_weight_update"
            ) == 1

            # Disaggregated ranks gather together, but only rank zero broadcasts.
            def broadcast(bucket):
                if fail_on:
                    raise RuntimeError("broadcast failed")
                update(bucket)

            for fail_on in (None, "a"):
                sent.clear()
                transfer = sync_fsdp_buckets(
                    [client] if rank == 0 else [],
                    syncer,
                    state,
                    names,
                    20,
                    broadcast=broadcast if rank == 0 else None,
                )
                if fail_on:
                    with pytest.raises(
                        RuntimeError,
                        match="Another FSDP rank" if rank else "broadcast failed",
                    ):
                        asyncio.run(transfer)
                else:
                    asyncio.run(transfer)
                    assert sent == ([] if rank else ["a", "b", "c"])
            fail_on = None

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
