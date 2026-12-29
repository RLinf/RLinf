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
from unittest.mock import AsyncMock, MagicMock, call, patch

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
from rlinf.utils import utils
from rlinf.workers.rollout.utils import create_rollout_weight_syncer
from rlinf.workers.rollout.vllm import process, server_worker
from rlinf.workers.rollout.vllm.server_worker import VLLMServerWorker
from rlinf.workers.rollout.vllm.wte.client import WteHttpClient
from rlinf.workers.rollout.vllm.wte.cuda_ipc import _encode_cuda_ipc_handles
from rlinf.workers.rollout.vllm.wte.fsdp import WteWeightSyncer, sync_fsdp_buckets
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


@pytest.mark.parametrize(
    ("dtype", "split"),
    [
        (torch.float32, True),
        (torch.int64, True),
        (torch.bfloat16, False),
        (torch.bool, False),
        (torch.int16, False),
    ],
)
def test_nccl_bucket_reaches_all_receivers(cuda_trainer, dtype, split):
    clients = [WteHttpClient(f"http://peer{i}") for i in range(2)]
    weights = {
        "a": torch.ones(1, dtype=torch.bfloat16),
        "b": torch.ones(2, dtype=dtype),
        "c": torch.ones(1, dtype=torch.bfloat16),
    }
    groups = [["a"], ["b", "c"]] if split else [["a", "b", "c"]]
    with (
        patch("ctypes.CDLL") as cdll,
        patch("torch.cuda.device"),
        patch("torch.cuda.current_stream", return_value=MagicMock(cuda_stream=2048)),
        patch.object(torch.Tensor, "to", lambda self, **kwargs: self),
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
            sender.broadcast_tensors(weights)
            for peer in (first, second):
                for call, names in zip(peer.call_args_list, groups, strict=True):
                    assert call.args[0] == "/update_weights"
                    info = call.args[1]["update_info"]
                    assert info["names"] == names
                    assert info["dtype_names"] == [
                        str(weights[name].dtype).removeprefix("torch.")
                        for name in names
                    ]
                    assert info["shapes"] == [
                        list(weights[name].shape) for name in names
                    ]
            broadcasts = cdll.return_value.ncclBroadcast.call_args_list
            for call, names in zip(broadcasts, groups, strict=True):
                assert call.args[-1].value == 2048
                assert call.args[2:4] == (
                    sum(weights[name].nbytes for name in names),
                    1,
                )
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

        monkeypatch.setenv("NCCL_COMM_BLOCKING", "1")
        with pytest.raises(ValueError, match="NCCL_COMM_BLOCKING=1"):
            sender.init_group([fake_cli, second], 2)
        fake_cli.post_collective.assert_not_called()
        second.post_collective.assert_not_called()
        mock_cdll.ncclCommInitRankConfig.assert_not_called()

        monkeypatch.setenv("NCCL_COMM_BLOCKING", "0")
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
def test_nccl_cleanup_preserves_original_failure(operation, caplog, monkeypatch):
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
            monkeypatch.delenv("NCCL_COMM_BLOCKING", raising=False)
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


@pytest.mark.parametrize("phase", ["export", "sync", "pickle", "base64", "post"])
def test_cuda_ipc_counter_ownership_on_failure(phase, monkeypatch):
    client = WteHttpClient("http://receiver", device_index=1)
    weights = torch.ones(2)
    tensors = {"a": weights[:1], "b": weights[1:], "empty": torch.empty(0)}
    error = RuntimeError(f"{phase} failed")
    # Exercise PyTorch's real reduce_tensor. Views share the allocation but
    # export separate counters. Empty storage exports no counter.
    exports = [
        (1, b"shared", 8, 0, b"counter", 5, b"event", False),
        (1, b"shared", 8, 0, b"counter", 6, b"event", False),
        error if phase == "export" else (1, None, 0, 0, None, 0, None, False),
    ]
    with (
        patch.object(torch.Tensor, "to", lambda self, **kwargs: self),
        patch.object(torch.UntypedStorage, "device", torch.device("cuda:1")),
        patch.object(torch.storage.TypedStorage, "_share_cuda_", side_effect=exports),
        patch.object(
            torch.storage.TypedStorage,
            "_release_ipc_counter",
            side_effect=[RuntimeError("cleanup failed"), None],
        ) as release,
        patch.object(Worker, "torch_platform") as platform,
        patch.object(client, "_post", side_effect=error) as post,
    ):
        if phase == "sync":
            platform.current_stream.return_value.synchronize.side_effect = error
        elif phase == "pickle":
            monkeypatch.setattr(pickle, "dumps", MagicMock(side_effect=error))
        elif phase == "base64":
            monkeypatch.setattr(base64, "b64encode", MagicMock(side_effect=error))
        with pytest.raises(RuntimeError) as caught:
            client.update_weights(tensors)
        assert caught.value is error
    client.close()
    if phase == "post":
        post.assert_called_once()
        release.assert_not_called()
    else:
        post.assert_not_called()
        assert release.call_count == 2
        release.assert_has_calls(
            [call(b"counter", 5, device=1), call(b"counter", 6, device=1)],
            any_order=True,
        )


def test_nccl_invalid_layout_fails_before_broadcast(cuda_trainer):
    client = WteHttpClient("http://receiver")
    sender = object.__new__(NcclWteSender)
    sender._comm = ctypes.c_void_p(1)
    sender._clients = (client,)
    sender.device_index = 0
    with patch("torch.cuda.device"), pytest.raises(ValueError, match="dense"):
        sender.broadcast_tensors({"w": torch.ones(1).to_sparse()})


def _send(connection, pair, senders_ready):
    for version in (1, 2):
        base = pair * 32 + version
        weights = {
            "weight": torch.arange(12, dtype=torch.float32).reshape(3, 4).T + base,
            "bias": torch.full((4,), base + 3, dtype=torch.bfloat16),
        }
        with patch.object(
            torch.cuda, "synchronize", side_effect=AssertionError("device-wide wait")
        ):
            payload, keepalive = _encode_cuda_ipc_handles(weights, device_index=0)
        senders_ready.wait(timeout=60)
        connection.send(payload)
        assert connection.recv() == version
        del keepalive
    connection.close()


def _receive(connection, gpu_uuid, pair):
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
            # Spawned children can initialize CUDA while importing this module.
            with pytest.MonkeyPatch.context() as env:
                env.setenv("CUDA_VISIBLE_DEVICES", f"GPU-{uuid}")
                for fn, args in (
                    (_send, (sender, pair, senders_ready)),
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


def test_nccl_init_failure_restores_trainer_device(monkeypatch):
    if (
        Worker.accelerator_type != AcceleratorType.NV_GPU
        or not Worker.torch_platform.is_available()
        or Worker.torch_platform.device_count() < 2
    ):
        pytest.skip("Device restoration requires two visible NVIDIA GPUs")
    monkeypatch.delenv("NCCL_COMM_BLOCKING", raising=False)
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

    def requests_for(tensors):
        return [buffers for _, buffers in nccl_sender._pack_bucket(tensors)]

    a = torch.arange(2, dtype=torch.bfloat16)
    b = torch.tensor(1.5)
    [[buf]] = requests_for([a, b])
    assert buf.dtype == torch.uint8
    assert torch.equal(buf[:4].view(a.dtype), a)
    assert torch.equal(buf[4:].view(b.dtype).reshape(()), b)
    mask = torch.tensor([True, False])
    ids = torch.tensor([-2, 257], dtype=torch.int16)
    [[packed]] = requests_for([mask, ids])
    assert torch.equal(packed[:2].view(torch.bool), mask)
    assert torch.equal(packed[2:].view(torch.int16), ids)
    [[left], [right]] = requests_for([mask[:1], ids])
    assert torch.equal(left.view(torch.bool), mask[:1])
    assert torch.equal(right.view(torch.int16), ids)
    monkeypatch.setattr(nccl_sender, "_PACKED_BUFFER_BYTES", 4)
    # At 4 bytes the pack remains open, then b takes it past the threshold.
    large = torch.arange(8, dtype=torch.float32)
    [[first, second, third]] = requests_for([a, b, large, a])
    assert torch.equal(first, buf)
    assert torch.equal(second.view(large.dtype), large)
    assert torch.equal(third.view(a.dtype), a)
    # Crossing the threshold already resets the offset, even at six bytes.
    [[first, second]] = requests_for([a, a[:1], b])
    assert first.nbytes == 6
    assert torch.equal(second.view(b.dtype).reshape(()), b)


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
    worker = VLLMServerWorker(cfg, SimpleNamespace(is_disaggregated=False))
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


@pytest.mark.parametrize("num_nodes,rank,actor_rank", [(1, 0, 0), (2, 1, 0), (2, 2, 1)])
def test_nccl_listener_uses_discovered_nodes(server, num_nodes, rank, actor_rank):
    cfg = server._cfg
    cfg.cluster = {"num_nodes": 0}
    cfg.actor = {"group_name": "actor"}
    placement = SimpleNamespace(
        is_disaggregated=True,
        actor_world_size=2,
        rollout_num_model_instances=3,
        rollout_model_instance_id=lambda rank: rank,
    )
    receiver = VLLMServerWorker(cfg, placement)
    receiver._rank = rank
    receiver._worker_address = WorkerAddress("rollout", rank)
    receiver._worker_info = SimpleNamespace(node_ip="10.0.0.1")
    with (
        patch.object(
            server_worker, "Cluster", return_value=SimpleNamespace(num_nodes=num_nodes)
        ),
        patch.object(server_worker.WorkerManager, "get_proxy") as manager,
        patch.object(server_worker, "VLLMServerProcess") as launch,
    ):
        sender = manager.return_value.get_worker_info
        sender.return_value = SimpleNamespace(node_ip="10.0.0.2")
        receiver.init_worker()
        try:
            args = launch.call_args.args[0]
            if num_nodes == 1:
                assert launch.call_args.kwargs["host"] == "127.0.0.1"
                assert "middleware" not in args
                sender.assert_not_called()
            else:
                assert launch.call_args.kwargs["host"] == "10.0.0.1"
                assert args["rlinf_wte_sender_ip"] == "10.0.0.2"
                assert args["middleware"] == [
                    "rlinf.workers.rollout.vllm.process.WtePeerWhitelist"
                ]
                sender.assert_called_once_with(WorkerAddress("actor", actor_rank))
        finally:
            receiver.stop()


def test_multinode_control_paths_require_the_registered_peer():
    owner, actor, other = "10.0.0.1", "10.0.0.2", "10.0.0.3"
    args = SimpleNamespace(host=owner, rlinf_wte_sender_ip=actor)
    app = SimpleNamespace(state=SimpleNamespace(args=args))

    async def handler(scope, receive, send):
        await send({"type": "http.response.start", "status": 200})

    middleware = process.WtePeerWhitelist(handler)

    def status(peer, path):
        messages = []

        async def send(message):
            messages.append(message)

        scope = {
            "app": app,
            "type": "http",
            "client": (peer, 1234) if peer else None,
            "path": path,
            "headers": [(b"x-forwarded-for", b"127.0.0.1")],
        }
        asyncio.run(middleware(scope, None, send))
        return messages[0]["status"]

    for path in ("/pause", "/resume", "/weight_info", "/health", "/collective_rpc"):
        assert status(owner, path) == 200
        assert status("127.0.0.1", path) == 200
        assert status(actor, path) == status(other, path) == 403
    for path in (
        "/init_weight_transfer_engine",
        "/start_weight_update",
        "/update_weights",
        "/finish_weight_update",
        "/shutdown_weight_transfer_engine",
    ):
        assert status(actor, path) == 200
        assert status(other, path) == status(None, path) == 403
    assert status(actor, "/update_weights/") == 403
    assert status(other, "/v1/completions") == 200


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
    worker._cfg.rollout.group_name = "rollout"
    placement = SimpleNamespace(
        is_disaggregated=False,
        rollout_model_instance_entry_process_rank=lambda instance: instance,
    )
    weights = {
        "model.language_model.embed_tokens.weight": torch.ones(2),
        "model.visual.patch_embed.proj.weight": torch.ones(2),
    }
    with (
        ExitStack() as resources,
        patch("rlinf.workers.rollout.vllm.wte.fsdp.validate_cuda_device"),
        patch.object(Worker, "torch_device_type", "cpu"),
        patch.object(dist, "get_world_size", return_value=1),
        patch(
            "rlinf.workers.rollout.vllm.wte.client._encode_cuda_ipc_handles",
            side_effect=lambda tensors, device_index: ({"names": list(tensors)}, []),
        ),
    ):
        syncer = create_rollout_weight_syncer(
            worker._cfg.rollout,
            placement,
            rank=0,
            device=0,
            bucket_size=32,
            sync_precision=None,
            param_names=list(weights),
            send_hf_weights=lambda *a, **kw: None,
        )
        resources.callback(syncer.close)
        for version in (0, 7):
            worker.pause_generation()
            syncer.sync(weights, version=version)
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
                ["/update_weights", {"update_info": {"names": list(weights)}}],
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


@pytest.mark.parametrize("engine_timeout", [None, 1200])
def test_launcher_allows_vllm_ready_window_but_bounds_startup(
    monkeypatch, engine_timeout
):
    if engine_timeout is None:
        monkeypatch.delenv("VLLM_ENGINE_READY_TIMEOUT_S", raising=False)
    else:
        monkeypatch.setenv("VLLM_ENGINE_READY_TIMEOUT_S", str(engine_timeout))
    launcher = process.VLLMServerProcess({}, 0, engine_keep_alive_s=37)
    with (
        patch.object(process, "time") as clock,
        patch.object(process.mp, "get_context"),
        patch.object(launcher, "is_alive", return_value=False) as health,
        patch.object(launcher, "stop") as stop,
    ):
        # The HTTP server must still get a health check at the engine deadline.
        clock.monotonic.side_effect = [0, engine_timeout or 600, 10000]
        with pytest.raises(TimeoutError, match="was not ready"):
            launcher.start()
        health.assert_called_once()
        stop.assert_called_once()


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


async def _check_sender_setup_failure(rank: int, client: WteHttpClient, phase: str):
    loop = asyncio.get_running_loop()
    submit = loop.run_in_executor
    operations = iter(("start", "transfer", "finish"))

    def fail_submission(*args):
        if next(operations) == phase:
            raise RuntimeError(f"{phase} failed")
        return submit(*args)

    with ExitStack() as stack:
        stream = None
        if rank == 0:
            if phase == "record_event":
                stream = torch.Stream(device="cpu")
                platform = stack.enter_context(patch.object(Worker, "torch_platform"))
                platform.current_stream.return_value.record_event.side_effect = (
                    RuntimeError("record_event failed")
                )
            else:
                stack.enter_context(
                    patch.object(loop, "run_in_executor", fail_submission)
                )
        with pytest.raises(
            RuntimeError, match="Another FSDP rank" if rank else f"{phase} failed"
        ):
            await sync_fsdp_buckets(
                [client] if rank == 0 else [],
                BucketWeightSyncer(8, None, "cpu"),
                {"w": torch.ones(1)},
                ["w"],
                1,
                transfer_stream=stream,
                broadcast=(lambda bucket: None) if rank == 0 else None,
            )


def _check_nccl_senders(rank: int, state: dict[str, DTensor]) -> None:
    manager = ConnectionManager()
    for i in range(3):
        manager.register_http_endpoint(
            WorkerAddress("rollout", i).get_name(), f"http://peer{i}"
        )
    for count, groups in [(1, [[0], []]), (3, [[0, 1], [2]])]:
        placement = SimpleNamespace(
            is_disaggregated=True,
            actor_world_size=2,
            rollout_num_model_instances=count,
            rollout_gpus_per_process=2,
            rollout_model_instance_entry_process_rank=lambda i: i,
        )
        with (
            ExitStack() as stack,
            patch.object(ConnectionManager, "get_proxy", return_value=manager),
            patch.object(Worker, "torch_device_type", "cpu"),
            patch("rlinf.workers.rollout.vllm.wte.fsdp.validate_cuda_device"),
            patch("rlinf.workers.rollout.vllm.wte.fsdp.NcclWteSender") as sender,
            patch.object(WteHttpClient, "_post", autospec=True) as request,
        ):
            wte = WteWeightSyncer(
                "rollout",
                placement,
                rank=rank,
                device=0,
                bucket_size=4,
                sync_precision="bf16",
                param_names=list(state),
            )
            stack.callback(wte.close)
            wte.sync(state, version=22)
            if not groups[rank]:
                sender.assert_not_called()
                request.assert_not_called()
                continue

            sender.return_value.init_group.assert_called_once()
            clients, width = sender.return_value.init_group.call_args.args
            assert width == 2
            assert [c.base_url for c in clients] == [
                f"http://peer{i}" for i in groups[rank]
            ]
            starts = [call(c, "/start_weight_update", {}) for c in clients]
            finishes = [
                call(c, "/finish_weight_update", {"weight_version": "22"})
                for c in clients
            ]
            assert request.call_args_list == starts + finishes
            broadcast = sender.return_value.broadcast_tensors
            for name, sent in zip(sorted(state), broadcast.call_args_list, strict=True):
                torch.testing.assert_close(
                    sent.args[0], {name: torch.tensor([0, 1], dtype=torch.bfloat16)}
                )
            if count == 1:
                continue

            # Rank 1 fails its first bucket. Neither group may commit.
            broadcast.reset_mock()
            request.reset_mock()
            if rank == 1:
                broadcast.side_effect = RuntimeError("broadcast failed")
            error = "broadcast failed" if rank else "Another FSDP rank"
            with pytest.raises(RuntimeError, match=error):
                wte.sync(state, version=23)
            broadcast.assert_called_once()
            assert request.call_args_list == starts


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
        _check_nccl_senders(rank, state)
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
            asyncio.run(
                sync_fsdp_buckets(
                    [client], syncer, state, names, version=19, transfer_stream=None
                )
            )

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

            # With one instance the second actor still joins all FSDP gathers.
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
                    transfer_stream=None,
                    broadcast=broadcast if rank == 0 else None,
                )
                if fail_on:
                    with (
                        patch.object(
                            utils,
                            "_gather_coalesced_batch",
                            wraps=utils._gather_coalesced_batch,
                        ) as gather,
                        pytest.raises(
                            RuntimeError,
                            match="Another FSDP rank" if rank else "broadcast failed",
                        ),
                    ):
                        asyncio.run(transfer)
                    # Both ranks must observe the broadcast result before the
                    # iterator launches the next FSDP collective.
                    assert gather.call_count == 1, gather.call_count
                elif rank:
                    with (
                        patch.object(
                            utils,
                            "_gather_coalesced_batch",
                            wraps=utils._gather_coalesced_batch,
                        ) as gather,
                        patch.object(
                            asyncio.BaseEventLoop,
                            "run_in_executor",
                            side_effect=AssertionError("unexpected send work"),
                        ),
                    ):
                        asyncio.run(transfer)
                    assert not sent
                    assert gather.call_count == len(names)
                    assert all(
                        c.kwargs["discard_output"] for c in gather.call_args_list
                    )
                else:
                    asyncio.run(transfer)
                    assert sent == ["a", "b", "c"]
            fail_on = None

            # The same syncer can send again after participating without a receiver.
            sent.clear()
            sync()
            assert sent == ["a", "b", "c"]

            # A commit failure must also reach the actor with no receiver.
            with (
                patch.object(
                    client,
                    "finish_weight_update",
                    side_effect=RuntimeError("commit failed"),
                ),
                pytest.raises(
                    RuntimeError, match="Another FSDP rank" if rank else "commit failed"
                ),
            ):
                asyncio.run(
                    sync_fsdp_buckets(
                        [client] if rank == 0 else [],
                        syncer,
                        state,
                        names,
                        21,
                        transfer_stream=None,
                        broadcast=broadcast if rank == 0 else None,
                    )
                )

            for phase in ("start", "record_event", "transfer", "finish"):
                asyncio.run(_check_sender_setup_failure(rank, client, phase))

            # The first send must already be running during the next gather.
            started, gathered = Event(), Event()

            class OverlappedGather(BucketWeightSyncer):
                def iter_buckets(self, state_dict, policy_step, version, **kwargs):
                    assert policy_step == version == 19
                    for i, bucket in enumerate(
                        super().iter_buckets(state_dict, policy_step, version, **kwargs)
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
            with pytest.raises(ValueError, match="bucket plan"):
                asyncio.run(
                    sync_fsdp_buckets(
                        [client], syncer, state, names, 22 + rank, transfer_stream=None
                    )
                )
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
            # Fit two aligned shards per rank in the first gather and the
            # third in a second gather, all within the same weight bucket.
            recv_cap = 2 * dist.get_world_size() * utils._COALESCE_ALIGN
            gather_batch = utils._gather_coalesced_batch

            def fail_after_first_gather(*args, **kwargs):
                gather_batch(*args, **kwargs)
                if rank == 1:
                    raise ValueError("staging failed")

            with (
                patch.object(utils, "_COALESCE_MAX_RECV_BYTES", recv_cap),
                patch.object(
                    utils,
                    "_gather_coalesced_batch",
                    side_effect=fail_after_first_gather,
                ) as gather,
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
            assert gather.call_count == (1 if rank else 2)
            assert not sent
    finally:
        client.close()
        dist.destroy_process_group()


def test_fsdp_ranks_gather_and_stop_together(tmp_path):
    torch.multiprocessing.spawn(_run_sender, args=(tmp_path / "group",), nprocs=2)


@pytest.mark.parametrize(
    "phase", ["start_weight_update", "update_weights", "finish_weight_update"]
)
def test_fsdp_cancellation_drains_pending_request(phase, monkeypatch):
    client = WteHttpClient("http://receiver")
    syncer = BucketWeightSyncer(8, None, "cpu")
    monkeypatch.setattr(dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(client, "_post", lambda path, payload: None)
    monkeypatch.setattr(client, "update_weights", lambda bucket: None)

    async def run():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release, finished = Event(), Event()

        def request(*args, **kwargs):
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
            finished.set()

        monkeypatch.setattr(client, phase, request)
        task = asyncio.create_task(
            sync_fsdp_buckets(
                [client], syncer, {"w": torch.ones(2)}, ["w"], 1, transfer_stream=None
            )
        )
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert finished.is_set()

    try:
        asyncio.run(run())
    finally:
        client.close()


@pytest.mark.parametrize("transport", ["ipc", "nccl"])
def test_fsdp_cuda_transfer_stream(transport, monkeypatch):
    if (
        Worker.accelerator_type != AcceleratorType.NV_GPU
        or not torch.cuda.is_available()
    ):
        pytest.skip("WTE stream ordering requires an NVIDIA GPU")

    device = torch.cuda.device_count() - 1
    producer = torch.cuda.Stream(device=device)
    recorded, waited, lifetime, received = [], [], [], []
    record_event = torch.cuda.Stream.record_event
    wait_event = torch.cuda.Stream.wait_event
    record_stream = torch.Tensor.record_stream

    def record(stream, event=None):
        ready = record_event(stream, event)
        if stream == producer:
            recorded.append(ready)
        return ready

    def wait(stream, event):
        wait_event(stream, event)
        waited.append((stream, event))

    def retain(tensor, stream):
        record_stream(tensor, stream)
        lifetime.append((tensor.data_ptr(), stream))

    def receive(self, bucket):
        stream = torch.cuda.current_stream()
        assert stream.device == producer.device
        assert stream not in (producer, torch.cuda.default_stream())
        assert waited[len(received)] == (stream, recorded[len(received)])
        assert all((t.data_ptr(), stream) in lifetime for t in bucket.values())
        received.append({name: t.cpu() for name, t in bucket.items()})

    monkeypatch.setattr(torch.cuda.Stream, "record_event", record)
    monkeypatch.setattr(torch.cuda.Stream, "wait_event", wait)
    monkeypatch.setattr(torch.Tensor, "record_stream", retain)
    manager = ConnectionManager()
    manager.register_http_endpoint(
        WorkerAddress("rollout", 0).get_name(), "http://receiver"
    )
    monkeypatch.setattr(ConnectionManager, "get_proxy", lambda: manager)
    monkeypatch.setattr(dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(WteHttpClient, "_post", lambda self, path, payload: None)
    if transport == "ipc":
        monkeypatch.setattr(WteHttpClient, "update_weights", receive)
    else:
        monkeypatch.setattr(ctypes, "CDLL", MagicMock())
        monkeypatch.setattr(
            NcclWteSender, "init_group", lambda self, clients, workers: None
        )
        monkeypatch.setattr(NcclWteSender, "broadcast_tensors", receive)

    placement = SimpleNamespace(
        is_disaggregated=transport == "nccl",
        actor_world_size=1,
        rollout_num_model_instances=1,
        rollout_gpus_per_process=1,
        rollout_model_instance_entry_process_rank=lambda instance: instance,
    )
    syncer = WteWeightSyncer(
        "rollout",
        placement,
        rank=0,
        device=device,
        bucket_size=8,
        sync_precision="bf16",
        param_names=list("abcd"),
    )
    try:
        with torch.cuda.stream(producer):
            for version in (1, 2):
                state = {
                    key: torch.full((2,), float(i + version), device=producer.device)
                    for i, key in enumerate("abcd")
                }
                syncer.sync(state, version=version)
                assert torch.cuda.current_stream() == producer
                for bucket in received[-2:]:
                    for name, tensor in bucket.items():
                        torch.testing.assert_close(tensor, state[name].cpu().bfloat16())
    finally:
        syncer.close()
    assert [list(bucket) for bucket in received] == [["a", "b"], ["c", "d"]] * 2
    assert len(recorded) == len(waited) == 4
    assert all(stream == waited[0][0] for stream, _ in waited)


def _has_live_vllm_wte_env(min_gpus: int) -> bool:
    if not torch.cuda.is_available() or torch.cuda.device_count() < min_gpus:
        return False
    cuda_ver = torch.version.cuda or ""
    if not cuda_ver or int(cuda_ver.split(".")[0]) < 13:
        return False
    try:
        from importlib.metadata import version as pkg_version

        from packaging.version import parse

        return parse(pkg_version("vllm")) >= parse("0.34.0")
    except Exception:
        return False


_TINY_VOCAB = 256
_TINY_HIDDEN = 128
_TINY_INTER = 256
_TINY_LAYER = "model.layers.0."
_TINY_TOKENS = (9, 177, 21)


def _tiny_checkpoint(version: int) -> dict[str, torch.Tensor]:
    embedding = torch.zeros(_TINY_VOCAB, _TINY_HIDDEN, dtype=torch.bfloat16)
    embedding[:, 0] = 1
    head = torch.zeros_like(embedding)
    head[_TINY_TOKENS[version], 0] = 0.5 if version == 0 else 2 + version
    norm = torch.full((_TINY_HIDDEN,), float(version + 1), dtype=torch.float32)
    q = torch.arange(_TINY_HIDDEN, dtype=torch.bfloat16).expand(_TINY_HIDDEN, -1).T
    return {
        "model.embed_tokens.weight": embedding,
        _TINY_LAYER + "self_attn.q_proj.weight": q * (version + 1),
        _TINY_LAYER + "self_attn.k_proj.weight": torch.full(
            (_TINY_HIDDEN, _TINY_HIDDEN), version + 2, dtype=torch.bfloat16
        ),
        _TINY_LAYER + "self_attn.v_proj.weight": torch.zeros(
            _TINY_HIDDEN, _TINY_HIDDEN, dtype=torch.bfloat16
        ),
        _TINY_LAYER + "self_attn.o_proj.weight": torch.zeros(
            _TINY_HIDDEN, _TINY_HIDDEN, dtype=torch.bfloat16
        ),
        _TINY_LAYER + "mlp.gate_proj.weight": torch.full(
            (_TINY_INTER, _TINY_HIDDEN), version + 3, dtype=torch.bfloat16
        ),
        _TINY_LAYER + "mlp.up_proj.weight": torch.full(
            (_TINY_INTER, _TINY_HIDDEN), version + 4, dtype=torch.bfloat16
        ),
        _TINY_LAYER + "mlp.down_proj.weight": torch.zeros(
            _TINY_HIDDEN, _TINY_INTER, dtype=torch.bfloat16
        ),
        _TINY_LAYER + "input_layernorm.weight": norm.clone(),
        _TINY_LAYER + "post_attention_layernorm.weight": norm.clone(),
        "model.norm.weight": norm.clone(),
        "lm_head.weight": head,
    }


def _make_tiny_llama_checkpoint(path: Path) -> None:
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, PreTrainedTokenizerFast

    path.mkdir(parents=True, exist_ok=True)
    cfg = LlamaConfig(
        vocab_size=_TINY_VOCAB,
        hidden_size=_TINY_HIDDEN,
        intermediate_size=_TINY_INTER,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=False,
    )
    cfg.architectures = ["LlamaForCausalLM"]
    cfg.save_pretrained(path)
    (path / "generation_config.json").write_text('{"do_sample": true, "top_k": 1}')
    tokens = ["<unk>", "<s>", "</s>"] + [f"t{i}" for i in range(3, _TINY_VOCAB)]
    tk = Tokenizer(
        models.WordLevel(dict(zip(tokens, range(_TINY_VOCAB))), unk_token="<unk>")
    )
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tk, unk_token="<unk>", bos_token="<s>", eos_token="</s>"
    ).save_pretrained(path)
    save_file(
        {k: v.contiguous() for k, v in _tiny_checkpoint(0).items()},
        str(path / "model.safetensors"),
        metadata={"format": "pt"},
    )


class TinyWeightProbe:
    """vLLM worker extension verifying resident WTE shards against the oracle."""

    def verify_wte_shards(self, version: str) -> dict:
        import vllm
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        rank = get_tensor_model_parallel_rank()
        world = get_tensor_model_parallel_world_size()
        weights = _tiny_checkpoint(int(version))
        model = self.model_runner.get_model()
        expected = {}
        for target, source in (
            ("model.embed_tokens", "model.embed_tokens"),
            ("lm_head", "lm_head"),
        ):
            module = model.get_submodule(target)
            bounds = module.shard_indices
            expected[target + ".weight"] = weights[source + ".weight"][
                bounds.org_vocab_start_index : bounds.org_vocab_end_index
            ]

        def shard(suffix: str, dim: int) -> torch.Tensor:
            return weights[_TINY_LAYER + suffix + ".weight"].chunk(world, dim=dim)[rank]

        expected[_TINY_LAYER + "self_attn.qkv_proj.weight"] = torch.cat(
            [shard("self_attn." + n + "_proj", 0) for n in ("q", "k", "v")]
        )
        expected[_TINY_LAYER + "mlp.gate_up_proj.weight"] = torch.cat(
            [shard("mlp." + n + "_proj", 0) for n in ("gate", "up")]
        )
        for n in ("self_attn.o_proj", "mlp.down_proj"):
            expected[_TINY_LAYER + n + ".weight"] = shard(n, 1)
        for n in (
            "model.norm.weight",
            _TINY_LAYER + "input_layernorm.weight",
            _TINY_LAYER + "post_attention_layernorm.weight",
        ):
            expected[n] = weights[n]
        parameters = dict(model.named_parameters())
        assert set(parameters) == set(expected), set(parameters) ^ set(expected)
        for name, oracle in expected.items():
            torch.testing.assert_close(
                parameters[name].detach().cpu(),
                oracle.to(torch.bfloat16),
                rtol=0,
                atol=0,
                msg=lambda s: f"{name}: {s}",
            )
        return {
            "gpu_uuid": str(
                torch.cuda.get_device_properties(torch.cuda.current_device()).uuid
            ),
            "parameters_matched": len(expected),
            "version": version,
            "vllm": vllm.__version__,
        }


@pytest.mark.placement
@pytest.mark.parametrize("transport", ["ipc", "nccl"])
def test_live_vllm_server_wte_version_handoff(tmp_path: Path, transport: str):
    """Verify live FSDP -> WTE -> vLLM 0.34.0 server updates and session versions."""
    min_gpus = 2 if transport == "nccl" else 1
    if not _has_live_vllm_wte_env(min_gpus):
        pytest.skip(f"Requires >= {min_gpus} CUDA 13 GPU(s) and vllm >= 0.34.0")

    from rlinf.config import validate_cfg
    from rlinf.data.schema.reasoning_results import DiscardedGroup
    from rlinf.runners.async_agent_runner import AsyncAgentRunner
    from rlinf.scheduler import NodePlacementStrategy
    from rlinf.utils.placement import ModelParallelComponentPlacement
    from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor
    from rlinf.workers.agent.agent_loop import MultiAgentLoopWorker
    from rlinf.workers.rollout.utils import (
        get_rollout_backend_worker,
        launch_session_server,
    )
    from rlinf.workers.rollout_buffer.rollout_buffer_worker import RolloutBufferWorker

    model_path = tmp_path / "model"
    _make_tiny_llama_checkpoint(model_path)
    placement_cfg = (
        {"actor,reward": "0", "rollout": "1"}
        if transport == "nccl"
        else {"actor,rollout,reward": "0"}
    )
    cfg = OmegaConf.create(
        {
            "cluster": {"num_nodes": 1, "component_placement": placement_cfg},
            "runner": {
                "type": "reasoning",
                "task_type": "reasoning",
                "async_mode": True,
                "max_epochs": 1,
                "seq_length": 512,
                "resume_dir": None,
                "logger": {
                    "log_path": str(tmp_path),
                    "project_name": "rlinf",
                    "experiment_name": f"wte_{transport}",
                    "logger_backends": None,
                },
            },
            "algorithm": {
                "group_size": 2,
                "n_minibatches": 1,
                "training_batch_size_per_gpu": 1,
                "logprob_forward_micro_batch_size": 1,
                "recompute_logprobs": False,
                "adv_type": "grpo_dynamic",
                "entropy_op_type": "torch",
                "normalize_advantages": False,
                "loss_type": "actor",
                "loss_agg_func": "token-mean",
                "kl_beta": 0.0,
                "kl_penalty_type": "low_var_kl",
                "ratio_clip_eps": 0.2,
                "entropy_bonus": 0.0,
                "calculate_entropy": False,
                "sampling_params": {
                    "do_sample": False,
                    "temperature": 1.0,
                    "max_new_tokens": 1,
                    "top_k": -1,
                    "top_p": 1.0,
                    "stop": ["</search>", "</answer>", "<|im_end|>"],
                    "no_stop_trim": True,
                },
            },
            "data": {
                "max_prompt_length": 32,
                "rollout_batch_size": 1,
                "val_rollout_batch_size": None,
                "shuffle": False,
                "num_workers": 0,
                "seed": 1234,
            },
            "agentloop": {
                "group_name": "AgentLoopGroup",
                "task_name": "tiny",
                "is_dynamic_rollout_batch": True,
                "print_outputs": False,
            },
            "rollout_buffer": {"group_name": "RolloutBufferGroup"},
            "session_server": {
                "host": "127.0.0.1",
                "port": 0,
                "enable": True,
                "verify_assembly": True,
            },
            "reward": {"use_reward_model": False},
            "critic": {"use_critic_model": False},
            "actor": {
                "group_name": "ActorGroup",
                "training_backend": "fsdp",
                "enable_offload": False,
                "seed": 1234,
                "sync_bucket_capacity": 65536,
                "sync_precision": "bf16",
                "model": {
                    "model_type": "qwen2.5",
                    "model_path": str(model_path),
                    "precision": "fp32",
                    "seq_length": 512,
                    "encoder_seq_length": 512,
                },
                "optim": {
                    "optimizer": "adam",
                    "lr": 1.0e-6,
                    "lr_scheduler": "constant",
                    "total_training_steps": 3,
                    "lr_warmup_steps_ratio": 0.0,
                    "min_lr": 0.0,
                    "clip_grad": 1.0,
                    "adam_beta1": 0.9,
                    "adam_beta2": 0.95,
                    "adam_eps": 1.0e-5,
                    "weight_decay": 0.0,
                },
                "tokenizer": {
                    "tokenizer_model": str(model_path),
                    "use_fast": True,
                    "trust_remote_code": False,
                    "padding_side": "right",
                },
                "fsdp_config": {
                    "strategy": "fsdp2",
                    "sharding_strategy": "full_shard",
                    "gradient_checkpointing": False,
                    "use_liger_kernel": False,
                    "mixed_precision": {
                        "param_dtype": "bf16",
                        "reduce_dtype": "fp32",
                        "buffer_dtype": "fp32",
                    },
                },
            },
            "rollout": {
                "group_name": "RolloutGroup",
                "rollout_backend": "vllm",
                "pause_mode": "in_place" if transport == "nccl" else "retract",
                "tensor_parallel_size": 1,
                "pipeline_parallel_size": 1,
                "max_running_requests": 4,
                "enforce_eager": True,
                "gpu_memory_utilization": 0.15,
                "return_logprobs": True,
                "detokenize": True,
                "model": {
                    "model_path": str(model_path),
                    "model_type": "qwen2.5",
                    "precision": "bf16",
                    "trust_remote_code": False,
                },
                "vllm": {
                    "backend_type": "server",
                    "attention_backend": "FLASH_ATTN",
                    "kv_cache_memory_bytes": 268435456,
                    "worker_extension_cls": "test_wte_transport.TinyWeightProbe",
                },
            },
        }
    )
    cfg = validate_cfg(cfg)
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = ModelParallelComponentPlacement(cfg, cluster)
    with ExitStack() as stack:

        def launch(cls, name, strategy, *args):
            group = cls.create_group(cfg, *args).launch(
                cluster=cluster, placement_strategy=strategy, name=name
            )
            stack.callback(group.shutdown)
            return group

        strategy = placement.get_strategy("rollout")
        rollout = launch(
            get_rollout_backend_worker(cfg),
            cfg.rollout.group_name,
            strategy,
            placement,
        )
        actor = launch(
            MAFSDPActor,
            cfg.actor.group_name,
            placement.get_strategy("actor"),
            placement,
        )
        session, router = launch_session_server(cfg, cluster, strategy)
        stack.callback(session.shutdown)
        assert router is None
        agent_loop = launch(
            MultiAgentLoopWorker,
            cfg.agentloop.group_name,
            NodePlacementStrategy([0]),
            placement,
        )
        dataset = range(cfg.data.rollout_batch_size)
        buffer = launch(
            RolloutBufferWorker,
            cfg.rollout_buffer.group_name,
            NodePlacementStrategy([0]),
            dataset,
        )
        runner = AsyncAgentRunner(
            cfg,
            placement,
            train_dataset=dataset,
            val_dataset=None,
            rollout=rollout,
            inference=None,
            actor=actor,
            reward=None,
            agent_loop=agent_loop,
            rollout_buffer=buffer,
            session_server=session,
        )
        runner.init_workers()
        stack.callback(runner._stop_rollouts)
        urls = rollout.get_server_url().wait()
        assert len(urls) == 1

        async def probe_generate(proxy, group_id: int) -> dict:
            try:
                sid = await proxy.create_session(group_id, 0, 2, "tiny")
                output = await proxy.generate(
                    group_id, sid, [4, 5, 6], {"max_new_tokens": 1}
                )
                await proxy.abort(group_id, reason="probe done")
                return output
            finally:
                await proxy.aclose()

        for version, target in enumerate(_TINY_TOKENS):
            if version:
                actor.load_model_with_state_dict(
                    _tiny_checkpoint(version), cpu_offload=False, full_state_dict=True
                ).wait()
            runner._sync_weights_for_instances(version=version)
            runner.rollout_buffer.set_loaded_versions(
                runner._rollout_loaded_versions
            ).wait()
            runner._push_loaded_versions_to_session_servers()
            runner.timer.consume_durations()
            assert rollout.get_weight_version().wait() == [version]
            assert session.min_loaded_version().wait() == [version]

            proof = requests.post(
                urls[0] + "/collective_rpc",
                json={"method": "verify_wte_shards", "args": [str(version)]},
                timeout=30,
            )
            proof.raise_for_status()
            (verification,) = proof.json()["results"]
            assert verification["parameters_matched"] == 9

            output = asyncio.run(probe_generate(session.get_proxy(), version))
            discarded = runner.agent_output_channel.get()
            assert (
                isinstance(discarded, DiscardedGroup) and discarded.group_id == version
            )
            assert int(output["weight_version"]) == version
            assert output["output_ids"] == [target]
