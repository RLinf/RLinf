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

import base64
import ctypes
import multiprocessing
import os
import pickle
import time
from contextlib import ExitStack
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import requests
import torch
from torch.multiprocessing.reductions import rebuild_cuda_tensor

from rlinf.workers.rollout.vllm.process import (
    ManagedServerConfig,
    VLLMServerProcess,
)
from rlinf.workers.rollout.vllm.wte.client import (
    WteHttpClient,
    _encode_safetensors_b64,
)
from rlinf.workers.rollout.vllm.wte.cuda_ipc import _encode_cuda_ipc_handles
from rlinf.workers.rollout.vllm.wte.nccl_sender import (
    NcclWteSender,
    _resolve_nccl_lib_path,
)


def _mock_json_response(payload: dict, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.content = b"{}" if payload is not None else b""
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


@pytest.fixture
def cuda_trainer(monkeypatch):
    """Expose a single CUDA device for protocol tests without a GPU."""
    monkeypatch.setattr(torch.version, "cuda", "12.6")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)


def test_encode_safetensors_b64_roundtrip() -> None:
    from safetensors.torch import load as safetensors_load

    tensors = {
        "lora_A": torch.randn(4, 8, dtype=torch.float32),
        "lora_B": torch.randn(8, 4, dtype=torch.bfloat16),
    }
    b64 = _encode_safetensors_b64(tensors)
    recovered = safetensors_load(base64.b64decode(b64))
    assert set(recovered.keys()) == {"lora_A", "lora_B"}
    assert torch.allclose(recovered["lora_A"], tensors["lora_A"])
    assert torch.equal(recovered["lora_B"], tensors["lora_B"])


@pytest.mark.parametrize("receiver", ["omni", "legacy_omni", "vllm"])
@pytest.mark.usefixtures("cuda_trainer")
def test_wte_http_client_full_lifecycle_and_abort_on_error(receiver) -> None:
    cli = WteHttpClient("http://127.0.0.1:8200", timeout=2.0)
    calls: list[tuple[str, dict]] = []
    status = {"weight_version": "6"}

    def fake_post(url: str, json: dict | None = None, timeout: float | None = None):
        path = url.replace("http://127.0.0.1:8200", "")
        calls.append((path, json or {}))
        if path == "/start_weight_update" and receiver != "vllm":
            if receiver == "omni":
                status["active_update_id"] = json["update_id"]
            return _mock_json_response({"update_id": json["update_id"]})
        return _mock_json_response({"ok": True, "path": path})

    cli._session.post = fake_post  # type: ignore[method-assign]
    cli._session.get = MagicMock(return_value=_mock_json_response(status))

    with patch(
        "rlinf.workers.rollout.vllm.wte.client._encode_cuda_ipc_handles",
        return_value=(
            {
                "names": ["w"],
                "dtype_names": ["float32"],
                "shapes": [[2]],
                "ipc_handles_pickled": "AA==",
            },
            [],
        ),
    ):
        res = cli.sync_full_weights(
            {"w": torch.zeros(2), "b": torch.ones(2)}, weight_version="7", chunk_size=1
        )
    assert res["ok"] is True
    assert [c[0] for c in calls] == [
        "/init_weight_transfer_engine",
        "/start_weight_update",
        "/update_weights",
        "/update_weights",
        "/finish_weight_update",
    ]
    assert calls[1][1]["weight_version"] == "7"
    update_id = calls[1][1]["update_id"]
    if receiver == "vllm":
        cli._session.get.assert_not_called()
    else:
        cli._session.get.assert_called_once_with(
            f"{cli.base_url}/get_weight_version", timeout=2.0
        )
    for _, body in calls[2:4]:
        if receiver == "omni":
            assert body["update_info"]["update_id"] == update_id
        else:
            assert "update_id" not in body["update_info"]
    assert calls[4][1] == {"weight_version": "7", "update_id": update_id}

    # Abort path when /update_weights fails
    calls.clear()
    with patch.object(cli, "update_weights", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            cli.sync_full_weights({"w": torch.zeros(2)}, weight_version="8")
    assert [path for path, _ in calls] == [
        "/start_weight_update",
        "/abort_weight_update",
    ]


@pytest.mark.parametrize("legacy", [False, True])
def test_version_query_uses_backend_route(legacy):
    client = WteHttpClient("http://receiver")
    response = requests.Response()
    response.status_code = 404
    error = requests.HTTPError(response=response)
    version = _mock_json_response({"weight_version": "v2"})
    replies = [error, version] if legacy else [version]
    with patch.object(client._session, "get", side_effect=replies) as get:
        assert client.get_weight_version() == {"weight_version": "v2"}
    paths = [call.args[0] for call in get.call_args_list]
    expected = ["http://receiver/weight_info"]
    if legacy:
        expected.append("http://receiver/get_weight_version")
    assert paths == expected


@pytest.mark.usefixtures("cuda_trainer")
def test_unsupported_abort_never_commits_partial_weights():
    client = WteHttpClient("http://receiver")
    paths = []

    def post(url, **kwargs):
        path = url.removeprefix(client.base_url)
        paths.append(path)
        if path in {"/update_weights", "/abort_weight_update"}:
            raise requests.HTTPError(path)
        return _mock_json_response({})

    with (
        patch.object(client._session, "post", side_effect=post),
        patch(
            "rlinf.workers.rollout.vllm.wte.client._encode_cuda_ipc_handles",
            return_value=({}, []),
        ),
    ):
        with pytest.raises(requests.HTTPError, match="/update_weights"):
            client.sync_full_weights({"w": torch.zeros(2)})
    assert paths == [
        "/init_weight_transfer_engine",
        "/start_weight_update",
        "/update_weights",
        "/abort_weight_update",
    ]


def test_wte_http_client_lora_http() -> None:
    cli = WteHttpClient("http://127.0.0.1:8200")
    calls: list[tuple[str, dict]] = []
    status = {"weight_version": "v1"}

    def fake_post(url: str, json: dict | None = None, timeout: float | None = None):
        path = url.replace("http://127.0.0.1:8200", "")
        calls.append((path, json or {}))
        if path == "/start_weight_update":
            status["active_update_id"] = json["update_id"]
            return _mock_json_response({"update_id": json["update_id"]})
        return _mock_json_response({"status": "ok"})

    cli._session.post = fake_post  # type: ignore[method-assign]
    cli._session.get = MagicMock(return_value=_mock_json_response(status))

    specs = [{"lora_name": "task_a", "lora_int_id": 1, "lora_rank": 8}]
    tensors = {"task_a": {"q_proj.lora_A.weight": torch.ones(2, 2)}}
    out = cli.sync_lora_adapters(
        specs, tensors, mode="http", weight_version="v2", reset_prefix_cache=True
    )
    assert "task_a" in out["adapters"]
    assert calls[0][0] == "/start_weight_update"
    assert calls[0][1]["lora_adapter"]["lora_name"] == "task_a"
    assert "safetensors_b64" in calls[1][1]["update_info"]
    assert calls[1][1]["update_info"]["update_id"] == calls[0][1]["update_id"]
    assert calls[2][1]["reset_prefix_cache"] is True


@pytest.mark.usefixtures("cuda_trainer")
def test_ipc_lora_initializes_before_start_and_aborts_failed_transfer():
    client = WteHttpClient("http://receiver")
    paths = []
    status = {"weight_version": "0"}

    def post(url, **kwargs):
        path = url.removeprefix(client.base_url)
        paths.append(path)
        if path == "/start_weight_update":
            status["active_update_id"] = kwargs["json"]["update_id"]
            return _mock_json_response({"update_id": kwargs["json"]["update_id"]})
        if path == "/update_weights":
            raise requests.HTTPError("injected transfer failure")
        return _mock_json_response({})

    with (
        patch.object(client._session, "post", side_effect=post) as send,
        patch.object(client._session, "get", return_value=_mock_json_response(status)),
        patch(
            "rlinf.workers.rollout.vllm.wte.client._encode_cuda_ipc_handles",
            return_value=({}, []),
        ),
    ):
        with pytest.raises(requests.HTTPError, match="transfer failure"):
            client.sync_lora_adapters(
                [{"lora_name": "a", "peft_config": {"r": 1}}],
                {"a": {"w": torch.ones(1)}},
                mode="ipc",
            )
    assert paths == [
        "/init_weight_transfer_engine",
        "/start_weight_update",
        "/update_weights",
        "/abort_weight_update",
    ]
    _, start, chunk, abort = [call.kwargs["json"] for call in send.call_args_list]
    assert chunk["update_info"]["update_id"] == start["update_id"] == abort["update_id"]


@pytest.mark.parametrize("abort", [False, True])
def test_named_update_followed_by_anonymous_update(abort):
    client = WteHttpClient("http://receiver")
    status = {"weight_version": "0", "active_update_id": "first"}
    with (
        patch.object(client._session, "post") as send,
        patch.object(
            client._session, "get", return_value=_mock_json_response(status)
        ) as get,
    ):
        send.return_value = _mock_json_response({"update_id": "first"})
        client.start_weight_update(update_id="first")
        client.update_lora_weights_http({"w": torch.ones(1)})
        first = send.call_args.kwargs["json"]["update_info"]
        client.finish_weight_update(update_id="first", abort=abort)
        send.return_value = _mock_json_response({"update_id": "__unnamed__"})
        client.start_weight_update()
        client.update_lora_weights_http({"w": torch.ones(1)})
        get.assert_called_once()
        assert "update_id" not in send.call_args.kwargs["json"]["update_info"]
        assert first["update_id"] == "first"


def test_retry_after_lost_finish_returns_committed_version():
    client = WteHttpClient("http://receiver")
    committed = {"outcome": "COMMITTED", "weight_version": "7", "update_id": "u"}
    with (
        patch.object(client._session, "post") as post,
        patch.object(client._session, "get") as get,
    ):
        post.return_value = _mock_json_response(committed)
        get.return_value = _mock_json_response(
            {"weight_version": "7", "active_update_id": None}
        )
        assert client.start_weight_update(update_id="u") == committed
    get.assert_not_called()
    assert [call.args[0] for call in post.call_args_list] == [
        f"{client.base_url}/init_weight_transfer_engine",
        f"{client.base_url}/start_weight_update",
    ]


@pytest.mark.parametrize("reply", [{"update_id": "other"}, {"update_id": None}, []])
def test_invalid_start_reply_aborts_only_the_requested_session(reply):
    client = WteHttpClient("http://receiver")
    with patch.object(client._session, "post") as send:
        send.return_value = _mock_json_response(reply)
        with pytest.raises(requests.RequestException, match="Expected"):
            client.start_weight_update(update_id="ours")
    assert send.call_args.args[0].endswith("/abort_weight_update")
    assert send.call_args.kwargs["json"] == {"update_id": "ours"}


@pytest.mark.parametrize("failure", ["mismatch", "invalid", "http_error", "timeout"])
def test_failed_session_check_aborts_before_sending_chunks(failure):
    client = WteHttpClient("http://receiver")
    with (
        patch.object(client._session, "post") as send,
        patch.object(client._session, "get") as get,
    ):
        send.return_value = _mock_json_response({"update_id": "ours"})
        if failure == "timeout":
            get.side_effect = requests.Timeout("status timed out")
        elif failure == "http_error":
            response = requests.Response()
            response.status_code = 404
            get.return_value = response
        elif failure == "invalid":
            get.return_value = _mock_json_response({})
        else:
            get.return_value = _mock_json_response(
                {"weight_version": "0", "active_update_id": "other"}
            )
        with pytest.raises(requests.RequestException):
            client.start_weight_update(update_id="ours")
    assert send.call_args.args[0].endswith("/abort_weight_update")
    assert send.call_args.kwargs["json"] == {"update_id": "ours"}


@pytest.mark.parametrize("echo_id", [True, False], ids=["legacy_omni", "vllm"])
def test_nccl_chunk_id_is_receiver_specific(echo_id):
    omni = WteHttpClient("http://omni", wte_backend="nccl")
    peer = WteHttpClient("http://peer", wte_backend="nccl")
    clients = [omni, peer]
    status = {"weight_version": "0", "active_update_id": "u"}
    tensor = torch.ones(2)
    with (
        patch("ctypes.CDLL") as cdll,
        patch("torch.cuda.device"),
        patch("torch.cuda.current_stream", return_value=MagicMock(cuda_stream=2048)),
        patch.object(torch.Tensor, "to", return_value=tensor),
        patch.object(
            omni._session, "post", return_value=_mock_json_response({"update_id": "u"})
        ),
        patch.object(omni._session, "get", return_value=_mock_json_response(status)),
        patch.object(
            peer._session,
            "post",
            return_value=_mock_json_response({"update_id": "u"} if echo_id else {}),
        ),
        patch.object(
            peer._session,
            "get",
            return_value=_mock_json_response({"weight_version": "0"}),
        ),
        patch.object(omni, "post_collective", return_value={}) as send_omni,
        patch.object(peer, "post_collective", return_value={}) as send_peer,
    ):
        sender = NcclWteSender()
        sender._comm = ctypes.c_void_p(123)
        sender._clients = tuple(clients)
        cdll.return_value.ncclCommGetAsyncError.return_value = 0
        cdll.return_value.ncclBroadcast.return_value = 0
        for client in clients:
            client._wte_initialized = True
            client.start_weight_update(update_id="u")
        sender.broadcast_tensors({"w": tensor}, clients)
        cdll.return_value.ncclCommAbort.return_value = 0
        sender.destroy()
    info = send_peer.call_args.args[1]["update_info"]
    assert info["names"] == ["w"] and "update_id" not in info
    assert send_omni.call_args.args[1]["update_info"] == {**info, "update_id": "u"}


def test_nccl_http_client_discovers_tp_size():
    client = WteHttpClient("http://receiver", wte_backend="nccl")
    with (
        patch.object(
            client._session, "get", return_value=_mock_json_response({"world_size": 2})
        ) as get,
        patch("rlinf.workers.rollout.vllm.wte.nccl_sender.NcclWteSender") as sender,
    ):
        client.ensure_wte_initialized()
    assert get.call_args.args[0] == "http://receiver/get_world_size"
    sender.return_value.init_group.assert_called_once_with(
        [client], packed=False, receiver_world_sizes=[2]
    )


def test_nccl_update_options():
    client = WteHttpClient("http://receiver", wte_backend="nccl", device_index=2)
    tensors = {"w": torch.ones(1)}
    with patch.object(client, "update_weights_nccl") as broadcast:
        with pytest.raises(ValueError, match="lora_adapter"):
            client.update_weights(tensors, lora_name="adapter")
        with pytest.raises(ValueError, match="device_index=2"):
            client.update_weights(tensors, device_index=0)
        broadcast.assert_not_called()
        client.update_weights(tensors, device_index=2)
        broadcast.assert_called_once_with(tensors)


def test_launcher_closes_log_on_spawn_failure(tmp_path):
    launcher = VLLMServerProcess(
        ManagedServerConfig(
            command=[str(tmp_path / "missing")],
            port=0,
            log_path=str(tmp_path / "server.log"),
        )
    )
    with (
        open(tmp_path / "server.log", "ab") as log,
        patch("builtins.open", return_value=log),
    ):
        with pytest.raises(FileNotFoundError):
            launcher.start()
        assert log.closed
        assert launcher._log_file is None


def test_managed_launcher_env_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    monkeypatch.setenv("MASTER_PORT", "12345")
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("WORLD_SIZE", "8")

    cfg = ManagedServerConfig(
        command=["echo", "ok"],
        port=8205,
        env={"VLLM_SERVER_DEV_MODE": "0"},
    )
    launcher = VLLMServerProcess(cfg)
    env = launcher._build_env()
    assert "MASTER_PORT" not in env
    assert env["CUDA_VISIBLE_DEVICES"] == "5"
    assert env["VLLM_SERVER_DEV_MODE"] == "0"
    assert "RANK" not in env
    assert "WORLD_SIZE" not in env


@pytest.mark.usefixtures("cuda_trainer")
def test_nccl_wte_sender_path_resolution_and_mocked_init(
    monkeypatch: pytest.MonkeyPatch, tmp_path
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
    mock_cdll.ncclCommDestroy.return_value = 0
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
        out = sender.init_group([fake_cli], packed=False)
        assert out["world_size"] == 2
        assert sender.is_initialized is True
        init_payload = fake_cli.post_collective.call_args.args[1]["init_info"]
        assert init_payload["rank_offset"] == 1
        assert init_payload["world_size"] == 2
        assert "nccl_unique_id_b64" in init_payload
        # Re-init uses non-blocking ncclCommAbort (#367)
        sender.init_group([fake_cli], packed=False)
        mock_cdll.ncclCommAbort.assert_called_once()
        second = MagicMock()
        second.post_collective = AsyncMock(return_value={})
        result = sender.init_group([fake_cli, second], receiver_world_sizes=[2, 1])
        assert result["world_size"] == 4
        assert second.post_collective.call_args.args[1]["init_info"]["rank_offset"] == 3
        with pytest.raises(ValueError, match="Receivers differ"):
            sender.broadcast_tensors({}, [second])
        with pytest.raises(ValueError, match="positive worker count"):
            sender.init_group([fake_cli], receiver_world_sizes=[0])
        fake_cli.post_collective.side_effect = RuntimeError("receiver refused")
        with pytest.raises(RuntimeError, match="receiver refused"):
            sender.init_group([fake_cli])
        assert not sender.is_initialized
        sender.destroy()
        assert sender.is_initialized is False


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
                sender.init_group([client])
        else:
            sender._comm = ctypes.c_void_p(123)
            sender._clients = (client,)
            lib.ncclCommGetAsyncError.return_value = 3
            with pytest.raises(
                RuntimeError,
                match=r"ncclCommGetAsyncError failed \(rc=3\): unknown error",
            ):
                sender.broadcast_tensors({}, [client])
        assert not sender.is_initialized
        assert not client._wte_initialized
        assert "ncclCommAbort failed (rc=2)" in caplog.text


@pytest.mark.parametrize("backend", ["full", "lora", "nccl"])
@pytest.mark.parametrize("supports_abort", [True, False])
@pytest.mark.parametrize("response_status", [None, 408])
@pytest.mark.usefixtures("cuda_trainer")
def test_lost_start_ack(backend, supports_abort, response_status):
    client = WteHttpClient("http://receiver")
    client._wte_initialized = True
    calls = []

    def post(path, body):
        calls.append((path, body))
        if path == "/start_weight_update":
            if response_status is not None:
                response = requests.Response()
                response.status_code = response_status
                raise requests.HTTPError("gateway timeout", response=response)
            raise requests.ConnectionError("lost start response")
        assert path == "/abort_weight_update"
        if not supports_abort:
            raise requests.HTTPError("endpoint unavailable")
        return {}

    def sync():
        if backend == "full":
            client.sync_full_weights({"w": torch.ones(1)})
        elif backend == "lora":
            client.sync_lora_adapters(
                [{"lora_name": "a"}], {"a": {"w": torch.ones(1)}}, mode="http"
            )
        else:
            sender = object.__new__(NcclWteSender)
            sender._comm = ctypes.c_void_p(1)
            sender._clients = (client,)
            sender.device_index = 0
            sender.sync_weights({"w": torch.ones(1)}, [client])

    with patch.object(client, "_post", side_effect=post):
        with pytest.raises(
            requests.RequestException if supports_abort else RuntimeError
        ):
            sync()
        assert calls[0][0] == "/start_weight_update"
        assert calls[1] == (
            "/abort_weight_update",
            {"update_id": calls[0][1]["update_id"]},
        )
        if not supports_abort:
            with pytest.raises(RuntimeError, match="restore the receiver"):
                sync()
            assert len(calls) == 2


def test_launcher_stops_workers_after_leader_exit(tmp_path):
    import socket
    import sys

    address = str(tmp_path / "worker.sock")
    worker = (
        "import signal,socket,sys; s=socket.socket(socket.AF_UNIX); "
        "s.bind(sys.argv[1]); s.listen(); signal.pause()"
    )
    command = [sys.executable, "-c", worker, address]
    leader = [sys.executable, "-c", f"import subprocess; subprocess.Popen({command!r})"]
    launcher = VLLMServerProcess(ManagedServerConfig(command=leader))
    launcher.start(wait_ready=False)
    try:
        launcher._proc.wait(timeout=5)
        import time
        from pathlib import Path

        deadline = time.monotonic() + 5
        while not Path(address).exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        with socket.socket(socket.AF_UNIX) as check:
            check.connect(address)
        launcher.stop()
        with (
            socket.socket(socket.AF_UNIX) as check,
            pytest.raises(ConnectionRefusedError),
        ):
            check.connect(address)
    finally:
        launcher.stop()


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
            assert not client._wte_initialized
        finally:
            pool.close()
            server.shutdown()
            thread.join()


def test_collective_and_control_requests_trust_same_private_ca(tmp_path, monkeypatch):
    import asyncio
    import ssl
    import subprocess
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    key = tmp_path / "key.pem"
    cert = tmp_path / "ca.pem"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(key),
            "-out",
            str(cert),
            "-days",
            "1",
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
        ],
        check=True,
        capture_output=True,
    )
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(cert))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, key)
        server.socket = context.wrap_socket(server.socket, server_side=True)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            client = WteHttpClient(f"https://127.0.0.1:{server.server_port}")
            assert client._post("/control", {}) == {"ok": True}
            import aiohttp

            async def verify():
                async with aiohttp.ClientSession() as session:
                    return await client.post_collective(
                        "/collective", {}, time.monotonic() + 5, session=session
                    )

            assert asyncio.run(verify()) == {"ok": True}
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("tensors", [{}, {"w": torch.ones(1)}])
def test_sync_rejects_wrong_group_before_any_request(tensors):
    receiver = MagicMock()
    sender = object.__new__(NcclWteSender)
    sender._comm = ctypes.c_void_p()
    with pytest.raises(RuntimeError, match="init_group"):
        sender.sync_weights(tensors, [receiver])
    sender._comm = ctypes.c_void_p(1)
    sender._clients = (MagicMock(),)
    with pytest.raises(ValueError, match="Receivers differ"):
        sender.sync_weights(tensors, [receiver])
    assert receiver.method_calls == []


def test_pause_clears_prefix_cache_by_default():
    client = WteHttpClient("http://receiver")
    with patch.object(
        client._session, "post", return_value=_mock_json_response({})
    ) as post:
        client.pause()
        client.pause(clear_cache=False)
    assert [call.args[0] for call in post.call_args_list] == [
        "http://receiver/pause?mode=wait&clear_cache=true",
        "http://receiver/pause?mode=wait&clear_cache=false",
    ]


def test_launcher_rejects_foreign_listener_before_spawn():
    import socket
    import sys

    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        launcher = VLLMServerProcess(
            ManagedServerConfig(
                command=[sys.executable, "-c", "pass"], port=other.getsockname()[1]
            )
        )
        with pytest.raises(OSError), patch("subprocess.Popen") as spawn:
            launcher.start()
        spawn.assert_not_called()


def test_launcher_checks_listener_identity_after_spawn():
    import socket
    import sys
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    launcher = VLLMServerProcess(
        ManagedServerConfig(
            command=[sys.executable, "-c", "import time; time.sleep(30)"],
            port=port,
            startup_timeout_s=0.1,
        )
    )
    launcher.start(wait_ready=False)
    try:
        with ThreadingHTTPServer(("127.0.0.1", port), Handler) as other:
            thread = threading.Thread(target=other.serve_forever)
            thread.start()
            try:
                assert launcher.client.is_healthy()
                assert not launcher.is_alive()
                with pytest.raises(TimeoutError):
                    launcher.wait_ready()
            finally:
                other.shutdown()
                thread.join()
    finally:
        launcher.stop()


@pytest.mark.parametrize("ipv6_peer", [False, True])
def test_launcher_accepts_child_owned_listener(ipv6_peer):
    import socket
    import sys

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    worker = """
from http.server import BaseHTTPRequestHandler, HTTPServer
import sys
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""
    child = [sys.executable, "-c", worker, str(port)]
    launcher = VLLMServerProcess(
        ManagedServerConfig(
            command=[
                sys.executable,
                "-c",
                f"import subprocess; subprocess.run({child!r}, check=True)",
            ],
            port=port,
            startup_timeout_s=8,
        )
    )
    from contextlib import ExitStack

    with ExitStack() as stack:
        if ipv6_peer:
            try:
                foreign = stack.enter_context(socket.socket(socket.AF_INET6))
                foreign.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                foreign.bind(("::", port))
                foreign.listen()
            except OSError as exc:
                pytest.skip(f"IPv6-only listener unavailable: {exc}")
        stack.callback(launcher.stop)
        launcher.start()
        assert launcher.is_alive()


@pytest.mark.parametrize("backend", ["ipc", "nccl"])
def test_full_update_preflight_has_no_remote_side_effects(
    backend, cuda_trainer, monkeypatch
):
    client = WteHttpClient("http://receiver", wte_backend=backend, device_index=1)
    with patch.object(client._session, "request") as request:
        with pytest.raises(ValueError, match="at least one"):
            client.sync_full_weights({})
        with pytest.raises(ValueError, match="device index"):
            client.sync_full_weights({"w": torch.ones(1)})
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
            client.sync_full_weights({"w": torch.ones(1)})
        request.assert_not_called()


@pytest.mark.parametrize(
    "weights", [{}, {"w": torch.ones(1), "bad": torch.tensor(True)}]
)
def test_nccl_rejects_invalid_update_before_first_chunk(weights, cuda_trainer):
    client = WteHttpClient("http://receiver", wte_backend="nccl")
    with patch("ctypes.CDLL"), patch.object(client._session, "request") as request:
        sender = NcclWteSender()
        sender._comm = ctypes.c_void_p(1)
        sender._clients = (client,)
        for sync in (
            client.sync_full_weights,
            lambda weights, **kw: sender.sync_weights(weights, [client], **kw),
        ):
            with pytest.raises(
                ValueError,
                match="Unsupported NCCL dtype for bad" if weights else "at least one",
            ):
                sync(weights, chunk_size=1)
        request.assert_not_called()


def test_lora_preflight_checks_all_adapters_before_start():
    client = WteHttpClient("http://receiver", wte_backend="nccl")
    adapters = [{"lora_name": "a"}, {"lora_name": "b"}]
    weights = {"a": {"w": torch.ones(1)}, "b": {}}
    with patch.object(client._session, "request") as request:
        with pytest.raises(ValueError, match="IPC LoRA"):
            client.sync_lora_adapters(adapters, weights)
        with pytest.raises(ValueError, match="adapter 'b'"):
            client.sync_lora_adapters(adapters, weights, mode="http")
        request.assert_not_called()


def test_direct_updates_reject_incompatible_transports():
    tensors = {"w": torch.ones(1)}
    for backend, method in (
        ("ipc", "update_weights_nccl"),
        ("nccl", "update_weights_ipc"),
    ):
        client = WteHttpClient("http://receiver", wte_backend=backend)
        with patch.object(client._session, "request") as request:
            with pytest.raises(ValueError, match="wte_backend"):
                getattr(client, method)(tensors)
            request.assert_not_called()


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
    if not torch.version.cuda or torch.cuda.device_count() < pairs:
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
    if not torch.version.cuda or torch.cuda.device_count() < 2:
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
            sender.init_group([object()])
    assert torch.cuda.current_device() == original


@pytest.mark.parametrize("method", ["finish_weight_update", "abort_weight_update"])
def test_default_end_binds_and_clears_named_session(method):
    client = WteHttpClient("http://receiver")
    client._active_update_id = client._chunk_update_id = "named"
    with patch.object(
        client._session, "post", return_value=_mock_json_response({})
    ) as send:
        getattr(client, method)()
    assert send.call_args.kwargs["json"] == {"update_id": "named"}
    assert client.weight_update_payload({}) == {"update_info": {}}


def test_failed_abort_blocks_reuse():
    client = WteHttpClient("http://receiver")
    client._active_update_id = client._chunk_update_id = "named"
    with patch.object(client._session, "post", side_effect=requests.Timeout):
        with pytest.raises(ValueError, match="active update"):
            client.abort_weight_update("other")
        with pytest.raises(requests.Timeout):
            client.abort_weight_update()
    assert client._chunk_update_id is None
    with pytest.raises(RuntimeError, match="restore"):
        client.weight_update_payload({})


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
    buf = nccl_sender._pack_bucket([a, b])
    assert buf.dtype == torch.uint8
    assert torch.equal(buf[:4].view(a.dtype), a)
    assert torch.equal(buf[4:].view(b.dtype).reshape(()), b)
    with pytest.raises(ValueError, match="Unaligned"):
        nccl_sender._pack_bucket([a[:1], b])
    monkeypatch.setattr(nccl_sender, "_PACKED_BUFFER_BYTES", 4)
    with pytest.raises(ValueError, match="exceeds"):
        nccl_sender._pack_bucket([a, b])


def test_legacy_named_session_uses_default_finish_id():
    client = WteHttpClient("http://legacy")
    with (
        patch.object(client, "_get", return_value={"weight_version": "1"}),
        patch.object(client, "_post", return_value={"update_id": "ours"}) as post,
    ):
        client.start_weight_update(update_id="ours")
        assert client.weight_update_payload({}) == {"update_info": {}}
        with pytest.raises(ValueError, match="Already updating"):
            client.start_weight_update(update_id="other")
        client.finish_weight_update()
        post.assert_called_with("/finish_weight_update", {"update_id": "ours"})
        client.start_weight_update()
        client.abort_weight_update()
        post.assert_called_with("/abort_weight_update", {})


@pytest.mark.parametrize("interrupt", [False, True])
def test_runner_keeps_inference_closed_after_failed_transfer(interrupt):
    from rlinf.runners.vllm_wte_runner import VLLMWTERunner

    actor, rollout, session = MagicMock(), MagicMock(), MagicMock()
    rollout.init_worker.return_value.wait.return_value = ["http://receiver"]
    runner = VLLMWTERunner(actor, rollout, session)
    runner.init_workers()
    session.set_loaded_versions.reset_mock()
    if interrupt:
        actor.push_weights.return_value.wait.side_effect = RuntimeError("partial")
    else:
        actor.push_weights.return_value.wait.return_value = [2]
        rollout.loaded_version.return_value.wait.return_value = [0]
    with pytest.raises(RuntimeError, match="partial|Expected version"):
        runner.update_weights(1)
    assert runner.version == 0
    rollout.resume.assert_not_called()
    session.set_loaded_versions.assert_not_called()
    with pytest.raises(RuntimeError, match="incomplete update"):
        runner.complete({})
    session.complete.assert_not_called()


def test_watchdog_stops_service_after_worker_death(tmp_path):
    import signal
    import subprocess
    import sys
    from pathlib import Path

    import psutil

    from rlinf.workers.rollout.vllm import _watchdog

    marker = tmp_path / "pid"
    server = (
        "import os, time, pathlib; "
        f"pathlib.Path({str(marker)!r}).write_text(str(os.getpid())); "
        "time.sleep(60)"
    )
    command = [
        sys.executable,
        "-S",
        str(Path(_watchdog.__file__)),
        "PARENT",
        sys.executable,
        "-S",
        "-c",
        server,
    ]
    # Use a short-lived parent independent of the test runner.
    parent_code = (
        f"import os, subprocess, time; args={command!r}; "
        "args[3]=str(os.getpid()); "
        "p=subprocess.Popen(args, start_new_session=True, stdout=subprocess.DEVNULL); "
        "print(p.pid, flush=True); time.sleep(60)"
    )
    with subprocess.Popen(
        [sys.executable, "-S", "-c", parent_code], stdout=subprocess.PIPE
    ) as parent:
        pgid = int(parent.stdout.readline())
        try:
            deadline = time.monotonic() + 8
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            service = psutil.Process(int(marker.read_text()))
            parent.kill()
            parent.wait(timeout=5)
            while service.is_running() and service.status() != psutil.STATUS_ZOMBIE:
                if time.monotonic() > deadline:
                    pytest.fail("Service survived the death of its owner")
                time.sleep(0.05)
        finally:
            parent.kill()
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
