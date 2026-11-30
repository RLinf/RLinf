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

"""Offline unit tests for RLinf's unified HTTP + Native WTE rollout stack.

Runs completely without GPUs, live vLLM/vLLM-Omni servers, or ``vllm`` imports.
"""

from __future__ import annotations

import base64
from unittest.mock import MagicMock, patch

import msgpack
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rlinf.workers.rollout.nccl_wte_sender import (
    NcclWteSender,
    _resolve_nccl_lib_path,
)
from rlinf.workers.rollout.vllm.vllm_http_worker import VllmHttpRolloutWorker
from rlinf.workers.rollout.vllm_omni.vllm_omni_rollout_worker import (
    VllmOmniHTTPClient,
    _pack_tensor,
    _unpack_tensors,
    _VllmOmniWTEWeightTarget,
)
from rlinf.workers.rollout.wte_http_client import (
    ManagedHttpServerLauncher,
    ManagedServerConfig,
    WteHttpClient,
    _encode_safetensors_b64,
)


def _mock_json_response(payload: dict, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.content = b"{}" if payload is not None else b""
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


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


def test_wte_http_client_full_lifecycle_and_abort_on_error() -> None:
    cli = WteHttpClient("http://127.0.0.1:8200")
    calls: list[tuple[str, dict]] = []

    def fake_post(url: str, json: dict | None = None, timeout: float | None = None):
        path = url.replace("http://127.0.0.1:8200", "")
        calls.append((path, json or {}))
        return _mock_json_response({"ok": True, "path": path})

    cli._session.post = fake_post  # type: ignore[method-assign]

    with patch(
        "rlinf.workers.rollout.wte_http_client._encode_cuda_ipc_handles",
        return_value=({"names": ["w"], "dtype_names": ["float32"], "shapes": [[2]], "ipc_handles_pickled": "AA=="}, []),
    ):
        res = cli.sync_full_weights_ipc({"w": torch.zeros(2)}, weight_version="7")
    assert res["ok"] is True
    assert [c[0] for c in calls] == [
        "/init_weight_transfer_engine",
        "/start_weight_update",
        "/update_weights",
        "/finish_weight_update",
    ]
    assert calls[1][1]["weight_version"] == "7"
    assert calls[3][1]["weight_version"] == "7"

    # Abort path when /update_weights fails
    calls.clear()
    with patch.object(cli, "update_weights", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            cli.sync_full_weights_ipc({"w": torch.zeros(2)}, weight_version="8")
    assert ("/finish_weight_update", {"abort": True}) in calls


def test_wte_http_client_lora_http_and_ipc() -> None:
    cli = WteHttpClient("http://127.0.0.1:8200")
    calls: list[tuple[str, dict]] = []

    def fake_post(url: str, json: dict | None = None, timeout: float | None = None):
        path = url.replace("http://127.0.0.1:8200", "")
        calls.append((path, json or {}))
        return _mock_json_response({"status": "ok"})

    cli._session.post = fake_post  # type: ignore[method-assign]

    specs = [{"lora_name": "task_a", "lora_int_id": 1, "lora_rank": 8}]
    tensors = {"task_a": {"q_proj.lora_A.weight": torch.ones(2, 2)}}
    out = cli.sync_lora_adapters(
        specs, tensors, mode="http", weight_version="v2", reset_prefix_cache=True
    )
    assert "task_a" in out["adapters"]
    assert calls[0][0] == "/start_weight_update"
    assert calls[0][1]["lora_adapter"]["lora_name"] == "task_a"
    assert "safetensors_b64" in calls[1][1]["update_info"]
    assert calls[2][1]["reset_prefix_cache"] is True


def test_vllm_omni_http_client_inherits_wte_and_msgpack_roundtrip() -> None:
    cli = VllmOmniHTTPClient("http://127.0.0.1:8200")
    assert isinstance(cli, WteHttpClient)

    arr = np.arange(12, dtype=np.float16).reshape(3, 4)
    packed = _pack_tensor(torch.from_numpy(arr))
    unpacked = _unpack_tensors({"a": packed, "nested": [packed]})
    assert np.array_equal(unpacked["a"], arr)
    assert np.array_equal(unpacked["nested"][0], arr)

    # Test batch_step msgpack serialization/deserialization
    expected_actions = np.ones((2, 10, 32), dtype=np.float32)
    resp = MagicMock()
    resp.status_code = 200
    resp.content = msgpack.packb({"model_actions": _pack_tensor(expected_actions)}, use_bin_type=True)
    cli._session.post = MagicMock(return_value=resp)  # type: ignore[method-assign]

    out = cli.batch_step({"mode": "policy_inference", "x": torch.zeros(2, 3)})
    assert np.array_equal(out["model_actions"], expected_actions)


def test_vllm_omni_weight_target_filters_value_head() -> None:
    cli = MagicMock(spec=VllmOmniHTTPClient)
    target = _VllmOmniWTEWeightTarget(cli, device_index=0)
    with patch(
        "rlinf.workers.rollout.vllm_omni.vllm_omni_rollout_worker.new_to_old_state_dict",
        side_effect=lambda d: d,
    ):
        target.load_state_dict(
            {
                "model.action_in_proj.weight": torch.ones(2, 2),
                "model.value_head.weight": torch.zeros(1, 2),
                "value_head.bias": torch.zeros(1),
            }
        )
    assert target.loaded_count == 1
    cli.update_weights.assert_called_once()
    sent_dict = cli.update_weights.call_args.args[0]
    assert list(sent_dict.keys()) == ["action_in_proj.weight"]


def test_managed_launcher_env_isolation_and_restart_catchup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MASTER_PORT", "12345")
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("WORLD_SIZE", "8")

    cfg = ManagedServerConfig(
        command=["echo", "ok"],
        port=8205,
        gpu_ids="5",
        env={"VLLM_SERVER_DEV_MODE": "0"},
    )
    launcher = ManagedHttpServerLauncher(cfg)
    env = launcher._build_env()
    assert env["MASTER_PORT"] == "29705"
    assert env["CUDA_VISIBLE_DEVICES"] == "5"
    assert env["VLLM_SERVER_DEV_MODE"] == "0"
    assert "RANK" not in env
    assert "WORLD_SIZE" not in env

    # Fault-tolerance restart & catchup callback
    catchup = MagicMock()
    with patch.object(launcher, "is_alive", return_value=False), patch.object(
        launcher, "stop"
    ), patch.object(launcher, "start"):
        restarted = launcher.ensure_healthy_or_restart(on_restart_catchup=catchup)
    assert restarted is True
    assert launcher.restart_count == 1
    catchup.assert_called_once_with(launcher.client)


def test_vllm_http_rollout_worker_standalone_ft_retry() -> None:
    cfg = OmegaConf.create({"rollout": {"vllm_http_url": "http://127.0.0.1:8200"}})
    worker = VllmHttpRolloutWorker(cfg, standalone=True)
    worker._client = MagicMock(spec=WteHttpClient)
    worker._launcher = MagicMock(spec=ManagedHttpServerLauncher)
    worker._launcher.client = worker._client
    worker._launcher.ensure_healthy_or_restart.return_value = True

    worker._client.chat_completions.side_effect = [
        ConnectionError("server killed"),
        {"choices": [{"message": {"content": "recovered"}}]},
    ]
    res = worker.generate_chat({"model": "qwen", "messages": []})
    assert res["choices"][0]["message"]["content"] == "recovered"
    worker._launcher.ensure_healthy_or_restart.assert_called_once()


def test_nccl_wte_sender_path_resolution_and_mocked_init(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    fake_lib = tmp_path / "libnccl.so.2"
    fake_lib.write_bytes(b"")
    assert _resolve_nccl_lib_path(str(fake_lib)) == str(fake_lib)

    monkeypatch.setenv("RLINF_WTE_NCCL_LIB", str(fake_lib))
    assert _resolve_nccl_lib_path(None) == str(fake_lib)

    mock_cdll = MagicMock()
    mock_cdll.ncclGetUniqueId.return_value = 0
    mock_cdll.ncclCommInitRank.side_effect = lambda comm_ptr, ws, uid, rank: (
        setattr(comm_ptr._obj, "value", 12345) or 0
    )
    mock_cdll.ncclAllReduce.return_value = 0
    mock_cdll.ncclCommDestroy.return_value = 0
    mock_cdll.ncclCommAbort.return_value = 0

    with patch("ctypes.CDLL", return_value=mock_cdll), patch(
        "torch.cuda.set_device"
    ), patch("torch.cuda.synchronize"), patch(
        "torch.ones", return_value=MagicMock(data_ptr=lambda: 1024)
    ), patch(
        "torch.cuda.current_stream", return_value=MagicMock(cuda_stream=2048)
    ):
        sender = NcclWteSender(device_index=0, nccl_lib_path=str(fake_lib))
        fake_cli = MagicMock()
        fake_cli.init_weight_transfer_engine.return_value = {"ok": True}
        out = sender.init_group([fake_cli], packed=False)
        assert out["world_size"] == 2
        assert sender.is_initialized is True
        init_payload = fake_cli.init_weight_transfer_engine.call_args.args[0]
        assert init_payload["rank_offset"] == 1
        assert init_payload["world_size"] == 2
        assert "nccl_unique_id_b64" in init_payload
        # Re-init uses non-blocking ncclCommAbort (#367)
        sender.init_group([fake_cli], packed=False)
        mock_cdll.ncclCommAbort.assert_called_once()
        sender.destroy()
        assert sender.is_initialized is False
