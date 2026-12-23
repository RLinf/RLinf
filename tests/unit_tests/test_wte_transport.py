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

"""Tests for managed vLLM processes and WTE weight updates.

GPU cases skip when the required CUDA devices are unavailable.
"""

from __future__ import annotations

import asyncio
import base64
import ctypes
import json
import multiprocessing
import os
import pickle
import socket
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import requests
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard
from torch.multiprocessing.reductions import rebuild_cuda_tensor

from rlinf.hybrid_engines.weight_syncer import BucketWeightSyncer
from rlinf.scheduler import AcceleratorType, Cluster, Worker, WorkerAddress
from rlinf.scheduler.manager import ConnectionManager
from rlinf.workers.rollout.utils import bind_rollout_weight_sync
from rlinf.workers.rollout.vllm import process
from rlinf.workers.rollout.vllm.server_worker import VLLMServerWorker
from rlinf.workers.rollout.vllm.wte.client import WteHttpClient
from rlinf.workers.rollout.vllm.wte.cuda_ipc import _encode_cuda_ipc_handles
from rlinf.workers.rollout.vllm.wte.fsdp import sync_fsdp_buckets
from rlinf.workers.rollout.vllm.wte.nccl_sender import (
    NcclWteSender,
    _resolve_nccl_lib_path,
)


@pytest.fixture
def cuda_trainer(monkeypatch):
    """Expose a single CUDA device for protocol tests without a GPU."""
    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NV_GPU)
    monkeypatch.setattr(Worker, "torch_platform", torch.cuda)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)


def test_nccl_bucket_reaches_all_receivers(cuda_trainer):
    clients = [WteHttpClient(f"http://peer{i}") for i in range(2)]
    tensor = torch.ones(2)
    with (
        patch("ctypes.CDLL") as cdll,
        patch("torch.cuda.device"),
        patch("torch.cuda.current_stream", return_value=MagicMock(cuda_stream=2048)),
        patch.object(torch.Tensor, "to", return_value=tensor),
        patch.object(clients[0], "post_collective", return_value={}) as first,
        patch.object(clients[1], "post_collective", return_value={}) as second,
    ):
        sender = NcclWteSender()
        sender._comm = ctypes.c_void_p(123)
        sender._clients = tuple(clients)
        cdll.return_value.ncclCommGetAsyncError.return_value = 0
        cdll.return_value.ncclBroadcast.return_value = 0
        cdll.return_value.ncclCommAbort.return_value = 0
        try:
            sender.broadcast_tensors({"w": tensor})
            for call in (first, second):
                assert call.call_args.args[0] == "/update_weights"
                assert call.call_args.args[1]["update_info"]["names"] == ["w"]
        finally:
            sender.destroy()
    for call in (first, second):
        assert call.call_args.args[:2] == ("/shutdown_weight_transfer_engine", {})


def test_nccl_shutdown_releases_peers_and_local_rank_together(cuda_trainer):
    local = threading.Event()
    remote = threading.Event()

    def release(comm):
        assert comm.value == 123
        local.set()
        assert remote.wait(2)
        return 0

    async def shutdown(path, payload, deadline, *, session):
        assert path == "/shutdown_weight_transfer_engine"
        assert payload == {}
        assert local.wait(2)
        remote.set()
        return {}

    client = WteHttpClient("http://receiver")
    with patch("ctypes.CDLL") as cdll, patch("torch.cuda.device") as device:
        sender = NcclWteSender(device_index=1)
        sender._comm = ctypes.c_void_p(123)
        sender._clients = (client,)
        fn = cdll.return_value.ncclCommAbort
        fn.side_effect = release
        with patch.object(client, "post_collective", side_effect=shutdown) as post:
            sender.destroy()
            sender.destroy()
            post.assert_awaited_once()
        device.assert_called_once_with(1)
        fn.assert_called_once()
        assert not sender.is_initialized
        assert sender._http is None


def test_actor_shutdown_releases_only_local_nccl_after_rollout_stops(cuda_trainer):
    client = WteHttpClient("http://receiver")
    with (
        patch("ctypes.CDLL") as cdll,
        patch("torch.cuda.device"),
        patch.object(client, "post_collective") as post,
    ):
        sender = NcclWteSender()
        sender._comm = ctypes.c_void_p(123)
        sender._clients = (client,)
        cdll.return_value.ncclCommAbort.return_value = 0
        sender.destroy(shutdown_receivers=False)
        cdll.return_value.ncclCommAbort.assert_called_once()
        post.assert_not_called()


@pytest.mark.usefixtures("cuda_trainer")
def test_nccl_shutdown_timeout_invalidates_sender():
    unblock = threading.Event()
    done = threading.Event()

    def stuck(comm):
        unblock.wait(5)
        done.set()
        return 0

    client = WteHttpClient("http://receiver")
    with (
        patch("ctypes.CDLL") as cdll,
        patch("torch.cuda.device"),
        patch.object(client, "post_collective", side_effect=requests.ConnectionError()),
    ):
        cdll.return_value.ncclCommAbort.side_effect = stuck
        sender = NcclWteSender(timeout=0.2)
        sender._comm = ctypes.c_void_p(123)
        sender._clients = (client,)
        try:
            with pytest.raises(TimeoutError, match="ncclCommAbort"):
                sender.destroy()
            assert not done.is_set()
            assert not sender.is_initialized
            with pytest.raises(RuntimeError, match="Cannot reuse"):
                sender.init_group([client], 1)
            client.close()
            cdll.return_value.ncclCommAbort.assert_called_once()
        finally:
            unblock.set()
            assert done.wait(2)


@pytest.mark.usefixtures("cuda_trainer")
@pytest.mark.parametrize(
    "init_error",
    [RuntimeError("receiver refused"), requests.Timeout("lost init response")],
)
def test_nccl_wte_sender_path_resolution_and_mocked_init(
    monkeypatch: pytest.MonkeyPatch, tmp_path, init_error
) -> None:
    fake_lib = tmp_path / "libnccl.so.2"
    fake_lib.write_bytes(b"")
    assert _resolve_nccl_lib_path(str(fake_lib)) == str(fake_lib)

    monkeypatch.setenv("RLINF_WTE_NCCL_LIB", str(fake_lib))
    assert _resolve_nccl_lib_path(None) == str(fake_lib)

    mock_cdll = MagicMock()
    mock_cdll.ncclGetUniqueId.return_value = 0
    mock_cdll.ncclCommGetAsyncError.return_value = 0
    mock_cdll.ncclCommInitRankConfig.side_effect = (
        lambda comm_ptr, ws, uid, rank, config: (
            setattr(comm_ptr._obj, "value", 12345) or 0
        )
    )
    mock_cdll.ncclAllReduce.return_value = 0
    mock_cdll.ncclCommAbort.return_value = 0

    with (
        patch("ctypes.CDLL", return_value=mock_cdll),
        patch("torch.cuda.device"),
        patch("torch.cuda.synchronize"),
        patch("torch.zeros", return_value=MagicMock(data_ptr=lambda: 1024)),
        patch("torch.cuda.current_stream", return_value=MagicMock(cuda_stream=2048)),
    ):
        sender = NcclWteSender(device_index=0, nccl_lib_path=str(fake_lib))
        fake_cli = MagicMock()
        fake_cli.post_collective = AsyncMock(return_value={"ok": True})
        second = MagicMock()
        second.post_collective = AsyncMock(return_value={})
        with pytest.raises(ValueError, match="positive worker count"):
            sender.init_group([fake_cli], 0)
        sender.init_group([fake_cli, second], 2)
        assert sender.is_initialized
        init_payload = fake_cli.post_collective.call_args.args[1]["init_info"]
        assert init_payload["rank_offset"] == 1
        assert init_payload["world_size"] == 5
        assert init_payload["packed"]
        assert "nccl_unique_id_b64" in init_payload
        assert second.post_collective.call_args.args[1]["init_info"]["rank_offset"] == 3
        with pytest.raises(RuntimeError, match="Cannot reuse"):
            sender.init_group([fake_cli], 1)
        sender.destroy()
        sender = NcclWteSender(device_index=0, nccl_lib_path=str(fake_lib))
        fake_cli.post_collective.reset_mock()
        second.post_collective.reset_mock()
        second.post_collective.side_effect = init_error
        with pytest.raises(type(init_error), match=str(init_error)):
            sender.init_group([fake_cli, second], 1)
        assert [call.args[0] for call in fake_cli.post_collective.await_args_list] == [
            "/init_weight_transfer_engine",
            "/shutdown_weight_transfer_engine",
        ]
        second.post_collective.assert_awaited_once()
        assert not sender.is_initialized
        sender.destroy()
        assert sender.is_initialized is False
        with pytest.raises(RuntimeError, match="Cannot reuse"):
            sender.init_group([fake_cli, second], 1)


@pytest.mark.parametrize("operation", ["init", "broadcast"])
@pytest.mark.usefixtures("cuda_trainer")
def test_nccl_cleanup_preserves_original_failure(operation, caplog):
    client = MagicMock()
    client.post_collective = AsyncMock(return_value={})
    with (
        patch("ctypes.CDLL") as cdll,
        patch("torch.cuda.device"),
        patch("torch.cuda.current_stream", return_value=MagicMock(cuda_stream=2048)),
    ):
        lib = cdll.return_value
        sender = NcclWteSender()
        lib.ncclGetUniqueId.return_value = 0
        lib.ncclCommAbort.return_value = 2
        lib.ncclGetErrorString.return_value = None

        def fail_init(comm, *args):
            comm._obj.value = 123
            return 3

        if operation == "init":
            lib.ncclCommInitRankConfig.side_effect = fail_init
            with pytest.raises(
                RuntimeError, match=r"collective failed \(rc=3\): unknown error"
            ):
                sender.init_group([client], 1)
        else:
            sender._comm = ctypes.c_void_p(123)
            sender._clients = (client,)
            lib.ncclCommGetAsyncError.return_value = 3
            with pytest.raises(
                RuntimeError,
                match=r"ncclCommGetAsyncError failed \(rc=3\): unknown error",
            ):
                sender.broadcast_tensors({})
        assert not sender.is_initialized
        assert "ncclCommAbort failed (rc=2)" in caplog.text


def test_collective_http_deadline_cancels_slow_body():
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from rlinf.workers.rollout.vllm.wte.nccl_sender import _ReceiverPosts

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(200)
            self.send_header("Content-Length", "100")
            self.end_headers()
            try:
                for _ in range(100):
                    self.wfile.write(b" ")
                    self.wfile.flush()
                    time.sleep(0.03)
            except OSError:
                pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            client = WteHttpClient(f"http://127.0.0.1:{server.server_port}")
            pool = _ReceiverPosts()
            start = time.monotonic()
            with (
                pytest.raises(TimeoutError),
                pool.post(
                    [client], "/init_weight_transfer_engine", [{}], start + 0.25
                ) as futures,
            ):
                futures[0].result(timeout=2)
            assert time.monotonic() - start < 1
        finally:
            pool.close()
            server.shutdown()
            thread.join()


def test_collective_posts_reach_every_rank_without_a_proxy(monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from rlinf.workers.rollout.vllm.wte.nccl_sender import _ReceiverPosts

    # Each receiver waits for every peer to enter, like NCCL group initialization.
    peers = 101
    ready = threading.Barrier(peers, timeout=10)
    for key in ("HTTP_PROXY", "http_proxy"):
        monkeypatch.setenv(key, "http://127.0.0.1:1")
    for key in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(key, raising=False)

    class Server(ThreadingHTTPServer):
        request_queue_size = peers

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/init_weight_transfer_engine":
                ready.wait()
            self.send_response(200)
            self.end_headers()

    with Server(("127.0.0.1", 0), Handler) as server, ExitStack() as stack:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        stack.callback(thread.join)
        stack.callback(server.shutdown)
        clients = [
            WteHttpClient(f"http://127.0.0.1:{server.server_port}")
            for _ in range(peers)
        ]
        for client in clients:
            stack.callback(client.close)
        clients[0].start_weight_update()
        pool = _ReceiverPosts()
        stack.callback(pool.close)
        with pool.post(
            clients, "/init_weight_transfer_engine", [{}] * peers, time.monotonic() + 15
        ) as replies:
            for reply in replies:
                reply.result(timeout=16)


def test_broadcast_requires_initialized_group():
    sender = object.__new__(NcclWteSender)
    sender._comm = ctypes.c_void_p()
    with pytest.raises(RuntimeError, match="init_group"):
        sender.broadcast_tensors({"w": torch.ones(1)})


def test_rejected_ipc_bucket_propagates_to_sender():
    client = WteHttpClient("http://receiver")
    with (
        patch.object(
            client, "_post", side_effect=requests.HTTPError("rejected")
        ) as post,
        patch(
            "rlinf.workers.rollout.vllm.wte.client._encode_cuda_ipc_handles",
            return_value=({"names": ["w"]}, []),
        ),
    ):
        with pytest.raises(requests.HTTPError, match="rejected"):
            client.update_weights({"w": torch.ones(1)})
    post.assert_called_once_with("/update_weights", {"update_info": {"names": ["w"]}})


def test_nccl_invalid_dtype_fails_before_broadcast():
    client = WteHttpClient("http://receiver")
    sender = object.__new__(NcclWteSender)
    sender._comm = ctypes.c_void_p(1)
    sender._clients = (client,)
    with pytest.raises(ValueError, match="Unsupported NCCL dtype"):
        sender.broadcast_tensors({"w": torch.ones(1, dtype=torch.complex64)})


def _send(connection, gpu_uuid, pair, senders_ready):
    os.environ["CUDA_VISIBLE_DEVICES"] = f"GPU-{gpu_uuid}"
    for version in (1, 2):
        base = pair * 32 + version
        weights = {
            "weight": torch.arange(12, dtype=torch.float32).reshape(3, 4).T + base,
            "bias": torch.full((4,), base + 3, dtype=torch.bfloat16),
        }
        payload, keepalive = _encode_cuda_ipc_handles(weights, device_index=0)
        senders_ready.wait(timeout=60)
        connection.send(payload)
        assert connection.recv() == version
        del keepalive
    connection.close()


def _receive(connection, gpu_uuid, pair):
    os.environ["CUDA_VISIBLE_DEVICES"] = f"GPU-{gpu_uuid}"
    assert str(torch.cuda.get_device_properties(0).uuid) == gpu_uuid
    for version in (1, 2):
        payload = connection.recv()
        # All pickle bytes come from the paired sender over its private pipe.
        handles = pickle.loads(base64.b64decode(payload["ipc_handles_pickled"]))
        received = {}
        for name, by_gpu, shape, dtype in zip(
            payload["names"],
            handles,
            payload["shapes"],
            payload["dtype_names"],
            strict=True,
        ):
            (actual_gpu,) = by_gpu
            assert actual_gpu == gpu_uuid
            args = list(by_gpu[gpu_uuid])
            args[6] = 0
            tensor = rebuild_cuda_tensor(*args)
            assert list(tensor.shape) == shape and str(tensor.dtype) == f"torch.{dtype}"
            received[name] = tensor.clone()
            del tensor
        base = pair * 32 + version
        expected = (
            torch.arange(12, device="cuda", dtype=torch.float32).reshape(3, 4).T + base
        )
        assert torch.equal(received["weight"], expected)
        assert torch.equal(
            received["bias"],
            torch.full((4,), base + 3, dtype=torch.bfloat16, device="cuda"),
        )
        x = torch.tensor([2.0, 4.0, 1.0], device="cuda")
        torch.testing.assert_close(
            received["weight"] @ x + received["bias"], expected @ x + base + 3
        )
        connection.send(version)
    connection.close()


@pytest.mark.parametrize("pairs", [1, 2], ids=["one-pair", "two-independent-pairs"])
def test_cuda_ipc_rank_pairs(pairs):
    if (
        Worker.accelerator_type != AcceleratorType.NV_GPU
        or not Worker.torch_platform.is_available()
        or Worker.torch_platform.device_count() < pairs
    ):
        pytest.skip(f"CUDA IPC requires {pairs} visible NVIDIA GPU(s)")
    context = multiprocessing.get_context("spawn")
    senders_ready = context.Barrier(pairs)
    processes = []
    with ExitStack() as resources:
        for pair in range(pairs):
            uuid = str(torch.cuda.get_device_properties(pair).uuid)
            sender, receiver = context.Pipe()
            resources.callback(sender.close)
            resources.callback(receiver.close)
            for fn, args in (
                (_send, (sender, uuid, pair, senders_ready)),
                (_receive, (receiver, uuid, pair)),
            ):
                process = context.Process(target=fn, args=args)
                process.start()
                resources.callback(_stop_process, process)
                processes.append(process)
        deadline = time.monotonic() + 120
        for process in processes:
            process.join(max(0, deadline - time.monotonic()))
            assert process.exitcode == 0, (
                f"IPC child {process.pid}: {process.exitcode=}"
            )


def _stop_process(process):
    if process.is_alive():
        process.kill()
    process.join()
    process.close()


def test_nccl_init_failure_restores_trainer_device():
    if (
        Worker.accelerator_type != AcceleratorType.NV_GPU
        or not Worker.torch_platform.is_available()
        or Worker.torch_platform.device_count() < 2
    ):
        pytest.skip("Device restoration requires two visible NVIDIA GPUs")
    original = torch.cuda.current_device()
    target = (original + 1) % torch.cuda.device_count()

    def fail_on_sender_device(uid):
        assert torch.cuda.current_device() == target
        raise RuntimeError("injected NCCL initialization failure")

    with patch("ctypes.CDLL") as library:
        library.return_value.ncclGetUniqueId.side_effect = fail_on_sender_device
        sender = NcclWteSender(device_index=target)
        with pytest.raises(RuntimeError, match="injected NCCL"):
            sender.init_group([object()], 1)
    assert torch.cuda.current_device() == original


def test_missing_nccl_library(tmp_path, monkeypatch):
    missing = str(tmp_path / "missing.so")
    with pytest.raises(FileNotFoundError):
        _resolve_nccl_lib_path(missing)
    monkeypatch.setenv("RLINF_WTE_NCCL_LIB", missing)
    with pytest.raises(FileNotFoundError):
        _resolve_nccl_lib_path()


def test_packed_bucket_keeps_wire_order_and_checks_layout(monkeypatch):
    from rlinf.workers.rollout.vllm.wte import nccl_sender

    a = torch.arange(2, dtype=torch.bfloat16)
    b = torch.tensor(1.5)
    (buf,) = nccl_sender._pack_bucket([a, b])
    assert buf.dtype == torch.uint8
    assert torch.equal(buf[:4].view(a.dtype), a)
    assert torch.equal(buf[4:].view(b.dtype).reshape(()), b)
    with pytest.raises(ValueError, match="Unaligned"):
        nccl_sender._pack_bucket([a[:1], b])
    monkeypatch.setattr(nccl_sender, "_PACKED_BUFFER_BYTES", 4)
    # At 4 bytes the pack remains open, then b takes it past the threshold.
    large = torch.arange(8, dtype=torch.float32)
    first, second, third = nccl_sender._pack_bucket([a, b, large, a])
    assert torch.equal(first, buf)
    assert torch.equal(second.view(large.dtype), large)
    assert torch.equal(third.view(a.dtype), a)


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


def _serve_test_model(args, parent_pid, engine_keep_alive_s):
    os.setpgrp()
    process._configure_server_env(
        args["weight_transfer_config"]["backend"], engine_keep_alive_s
    )
    assert os.environ["VLLM_HTTP_TIMEOUT_KEEP_ALIVE"] == "37"
    assert args["model"] == "test-model"
    assert args["host"] == "127.0.0.1"
    assert args["weight_transfer_config"] == {"backend": "ipc"}
    assert args["pipeline_parallel_size"] == 1
    assert args["dtype"] == "bfloat16"
    assert args["max_num_seqs"] == 4
    assert args["logprobs_mode"] == "raw_logprobs"
    assert args["enable_prompt_tokens_details"]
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
            "session_server": {"engine_keep_alive_s": 37},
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


def test_in_place_keeps_private_kv_and_uses_server_capacity_default(server):
    cfg = server._cfg
    cfg.rollout.vllm.enable_prefix_caching = True
    cfg.rollout.pause_mode = "in_place"
    del cfg.rollout.max_running_requests
    cfg.algorithm = {"sampling_params": {"temperature": 0.7}}
    args = server._build_server_args()
    assert not args["enable_prefix_caching"]
    assert "max_num_seqs" not in args
    assert args["logprobs_mode"] == "processed_logprobs"
    assert args["generation_config"] == "vllm"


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
        worker.sync_model_from_actor(version=0)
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
            worker.sync_model_from_actor(version=version)
            with pytest.raises(RuntimeError, match=f"Expected version {version + 1}"):
                worker.sync_model_from_actor(version=version + 1)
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
            client.init_weight_transfer_engine()
    finally:
        client.close()
        worker.stop()
    assert not worker.is_healthy()
    with pytest.raises(RuntimeError, match="init_worker"):
        worker.get_server_url()
    assert "clear_cache=false" in (tmp_path / "requests").read_text()
    assert "/resume" not in (tmp_path / "requests").read_text()


class _IPv6Receiver(HTTPServer):
    address_family = socket.AF_INET6


def _serve_ipv6(args, parent_pid, engine_keep_alive_s):
    os.setpgrp()
    with _IPv6Receiver((args["host"], args["port"]), Receiver) as server:
        server.serve_forever()


@pytest.mark.skipif(not socket.has_ipv6, reason="IPv6 unavailable")
def test_server_owns_ipv6_listener(monkeypatch):
    with socket.socket(socket.AF_INET6) as probe:
        try:
            probe.bind(("::1", 0))
        except OSError:
            pytest.skip("IPv6 loopback unavailable")
        port = probe.getsockname()[1]
    monkeypatch.setattr(process, "_run_vllm_server", _serve_ipv6)
    launcher = process.VLLMServerProcess({}, port, host="::1", engine_keep_alive_s=37)
    try:
        assert launcher.base_url == f"http://[::1]:{port}"
        launcher.start()
        assert launcher.is_alive()
    finally:
        launcher.stop()


def test_launcher_rejects_foreign_listener_before_spawn():
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        launcher = process.VLLMServerProcess(
            {}, other.getsockname()[1], engine_keep_alive_s=37
        )
        with pytest.raises(OSError):
            launcher.start()
        assert launcher._proc is None
        launcher.stop()


def test_launcher_rejects_foreign_listener_after_spawn():
    from threading import Thread

    with HTTPServer(("127.0.0.1", 0), Receiver) as other:
        thread = Thread(target=other.serve_forever)
        thread.start()
        launcher = process.VLLMServerProcess(
            {}, other.server_port, engine_keep_alive_s=37
        )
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


def _leave_child_running(args, parent_pid, engine_keep_alive_s):
    os.setpgrp()
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    Path(os.environ["TEST_PID"]).write_text(str(child.pid))


def test_launcher_stops_workers_after_leader_exit(monkeypatch, tmp_path):
    import psutil

    monkeypatch.setattr(process, "_run_vllm_server", _leave_child_running)
    marker = tmp_path / "pid"
    monkeypatch.setenv("TEST_PID", str(marker))
    launcher = process.VLLMServerProcess(
        {}, Cluster.find_free_port(), engine_keep_alive_s=37
    )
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

            class OverlappedGather(BucketWeightSyncer):
                def iter_buckets(self, state_dict, version):
                    for i, bucket in enumerate(
                        super().iter_buckets(state_dict, version)
                    ):
                        if i == 1:
                            assert started.wait(timeout=5)
                            gathered.set()
                        yield bucket

            def slow_update(tensors):
                started.set()
                assert gathered.wait(timeout=5)
                update(tensors)

            sent.clear()
            syncer = OverlappedGather(
                bucket_size=4, bucket_dtype="bf16", bucket_device="cpu"
            )
            with patch.object(client, "update_weights", slow_update):
                sync()
            assert sent == ["a", "b", "c"]

            sent.clear()
            if rank:
                del state["b"]
            with pytest.raises(ValueError, match="bucket plan"):
                sync()
            assert not sent

            # A rank that fails between gathers cannot join a bucket-level
            # all_reduce. Its worker must unwind and disconnect the other rank.
            state["b"] = state["a"]
            syncer = BucketWeightSyncer(
                bucket_size=32, bucket_dtype="bf16", bucket_device="cpu"
            )
            full_tensor = DTensor.full_tensor

            def fail_after_first_gather(tensor):
                value = full_tensor(tensor)
                if rank == 1:
                    raise ValueError("staging failed")
                return value

            with (
                patch.object(DTensor, "full_tensor", fail_after_first_gather),
                patch.object(
                    dist,
                    "all_reduce",
                    side_effect=AssertionError("unexpected collective"),
                ),
                pytest.raises(
                    ValueError if rank else RuntimeError,
                    match="staging failed" if rank else "closed|reset",
                ),
            ):
                sync()
            assert not sent
    finally:
        client.close()
        dist.destroy_process_group()


def test_fsdp_ranks_gather_and_stop_together(tmp_path):
    torch.multiprocessing.spawn(_run_sender, args=(tmp_path / "group",), nprocs=2)
