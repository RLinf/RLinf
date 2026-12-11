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

"""Offline unit tests for RLinf's VllmOmniRolloutWorker, Actor WTE sync, and config.

Runs completely without GPUs, live vLLM-Omni servers, or ``vllm`` imports.
Transport-layer tests (WteHttpClient, NcclWteSender, ManagedHttpServerLauncher)
live in ``test_wte_transport.py``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import msgpack
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rlinf.config import validate_embodied_cfg
from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor
from rlinf.workers.rollout.vllm_omni.vllm_omni_rollout_worker import (
    VllmOmniHTTPClient,
    VllmOmniRolloutWorker,
    _pack_tensor,
    _unpack_tensors,
    _VllmOmniWTEWeightTarget,
)
from rlinf.workers.rollout.wte_http_client import WteHttpClient
from rlinf.workers.rollout.wte_http_launcher import ManagedHttpServerLauncher


def _init_worker_stub(worker: object, group_name: str = "RolloutGroup") -> None:
    worker._rank = 0  # type: ignore[attr-defined]
    worker._world_size = 1  # type: ignore[attr-defined]
    worker._group_name = group_name  # type: ignore[attr-defined]
    worker._logger = logging.getLogger("vllm-omni-test")  # type: ignore[attr-defined]
    worker._stacklevel = 1  # type: ignore[attr-defined]
    worker._timer_metrics = {}  # type: ignore[attr-defined]
    worker._accelerator_type = None  # type: ignore[attr-defined]


class _OneGpuPlacement:
    def __init__(self, cfg, cluster):
        del cfg, cluster

    def get_world_size(self, component):
        del component
        return 1


def _make_embodied_cfg(
    *,
    only_eval: bool = False,
    model_type: str = "openpi",
    weight_syncer_type: str = "bucket",
) -> object:
    model = {
        "model_type": model_type,
        "model_path": "/checkpoint",
        "precision": "bf16",
        "num_action_chunks": 5,
        "action_dim": 7,
        "num_steps": 3,
        "add_value_head": True,
        "openpi": {
            "config_name": "pi05_libero",
            "task": "eval",
            "action_horizon": 10,
            "model_action_dim": 32,
            "max_token_len": 200,
            "num_images_in_input": 2,
            "value_after_vlm": True,
        },
    }
    env = {
        "env_type": "libero",
        "rollout_epoch": 1,
        "total_num_envs": 2,
        "max_steps_per_rollout_epoch": 10,
        "max_episode_steps": 10,
        "group_size": 1,
        "auto_reset": False,
        "ignore_terminations": False,
    }
    cfg = {
        "runner": {
            "task_type": "embodied",
            "only_eval": only_eval,
            "val_check_interval": -1,
            "ckpt_path": None,
        },
        "env": {"group_name": "EnvGroup", "train": env, "eval": dict(env)},
        "actor": {"group_name": "ActorGroup", "model": model},
        "rollout": {
            "group_name": "RolloutGroup",
            "rollout_backend": "vllm_omni",
            "pipeline_stage_num": 1,
            "model": dict(model),
            "vllm_omni": {"server_url": "http://127.0.0.1:8100"},
        },
        "algorithm": {
            "loss_type": "actor_critic",
            "adv_type": "gae",
            "reward_type": "chunk_level",
        },
        "weight_syncer": {
            "type": weight_syncer_type,
            "bucket": {
                "bucket_size": 1 << 20,
                "bucket_dtype": None,
                "bucket_device": "cpu",
            },
        },
    }
    omega_cfg = OmegaConf.create(cfg)
    OmegaConf.set_struct(omega_cfg, True)
    return omega_cfg


def test_vllm_omni_http_client_inherits_wte_and_msgpack_roundtrip() -> None:
    cli = VllmOmniHTTPClient("http://127.0.0.1:8200")
    assert isinstance(cli, WteHttpClient)

    arr = np.arange(12, dtype=np.float16).reshape(3, 4)
    packed = _pack_tensor(torch.from_numpy(arr))
    unpacked = _unpack_tensors({"a": packed, "nested": [packed]})
    assert np.array_equal(unpacked["a"], arr)
    assert np.array_equal(unpacked["nested"][0], arr)

    expected_actions = np.ones((2, 10, 32), dtype=np.float32)
    resp = MagicMock()
    resp.status_code = 200
    resp.content = msgpack.packb(
        {"model_actions": _pack_tensor(expected_actions)}, use_bin_type=True
    )
    cli._session.post = MagicMock(return_value=resp)  # type: ignore[method-assign]

    out = cli.batch_step({"mode": "policy_inference", "x": torch.zeros(2, 3)})
    assert np.array_equal(out["model_actions"], expected_actions)

    # Error status raises RuntimeError with status code
    err_resp = MagicMock()
    err_resp.status_code = 500
    err_resp.content = b"internal error"
    cli._session.post = MagicMock(return_value=err_resp)  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="HTTP 500"):
        cli.batch_step({"mode": "policy_inference"})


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

    # Empty after filtering does not trigger update_weights
    cli.reset_mock()
    target.load_state_dict({"value_head.weight": torch.zeros(1, 2)})
    cli.update_weights.assert_not_called()


@pytest.mark.parametrize(
    ("options", "expected_backend", "expect_insecure_ser"),
    [
        ({"weight_transfer_backend": "nccl"}, "nccl", False),
        ({}, "ipc", True),
    ],
    ids=["explicit-nccl", "default-ipc"],
)
def test_vllm_omni_auto_launch_weight_transfer_backend(
    options: dict[str, str],
    expected_backend: str,
    expect_insecure_ser: bool,
) -> None:
    worker = object.__new__(VllmOmniRolloutWorker)
    worker._omni_cfg = OmegaConf.create({"auto_launch": True, **options})
    worker.model_cfg = OmegaConf.create({"model_path": "pi05"})
    worker._server_url = "http://127.0.0.1:8100"
    worker._rank = 0
    worker._ipc_device_index = 0
    worker._timeout = 1.0

    # Stop at the first HTTP request, after the launcher and client are configured.
    with (
        patch.object(ManagedHttpServerLauncher, "start", autospec=True),
        patch("requests.Session.get", side_effect=ConnectionError("offline")),
        pytest.raises(ConnectionError, match="offline"),
    ):
        worker.init_worker()

    command = worker._launcher.cfg.command
    config = json.loads(command[command.index("--weight-transfer-config") + 1])
    assert config["backend"] == expected_backend
    assert worker._client.wte_backend == expected_backend
    if expect_insecure_ser:
        assert worker._launcher.cfg.env.get("VLLM_ALLOW_INSECURE_SERIALIZATION") == "1"
    else:
        assert "VLLM_ALLOW_INSECURE_SERIALIZATION" not in worker._launcher.cfg.env


def test_vllm_omni_sync_model_from_actor_state_dict_lifecycle_and_abort() -> None:
    worker = object.__new__(VllmOmniRolloutWorker)
    _init_worker_stub(worker)
    worker.version = 2
    cli = MagicMock(spec=VllmOmniHTTPClient)
    cli.finish_weight_update.return_value = {"weight_version": "3"}
    worker._client = cli
    worker._weight_target = _VllmOmniWTEWeightTarget(cli, device_index=0)

    with patch(
        "rlinf.workers.rollout.vllm_omni.vllm_omni_rollout_worker.new_to_old_state_dict",
        side_effect=lambda d: d,
    ):
        ver = worker.sync_model_from_actor_state_dict(
            {"model.proj.weight": torch.ones(2, 2)}
        )

    assert ver == "3"
    assert worker.version == 3
    cli.start_weight_update.assert_called_once()
    update_id = cli.start_weight_update.call_args.kwargs["update_id"]
    cli.update_weights.assert_called_once()
    cli.finish_weight_update.assert_called_once_with(
        update_id=update_id, weight_version="3"
    )
    cli.abort_weight_update.assert_not_called()

    # Error during transfer aborts without masking root error even if abort fails
    cli.reset_mock()
    cli.update_weights.side_effect = RuntimeError("nccl failure")
    cli.abort_weight_update.side_effect = ConnectionError("abort unreachable")
    with (
        patch(
            "rlinf.workers.rollout.vllm_omni.vllm_omni_rollout_worker.new_to_old_state_dict",
            side_effect=lambda d: d,
        ),
        pytest.raises(RuntimeError, match="nccl failure"),
    ):
        worker.sync_model_from_actor_state_dict({"model.proj.weight": torch.ones(2, 2)})
    cli.abort_weight_update.assert_called_once()
    assert worker.version == 3


def test_vllm_omni_sync_model_from_actor_async_lifecycle() -> None:
    from rlinf.hybrid_engines.weight_syncer.bucket_syncer import BucketWeightSyncer

    worker = object.__new__(VllmOmniRolloutWorker)
    _init_worker_stub(worker)
    worker.actor_group_name = "ActorGroup"
    worker.actor_weight_src_rank = 0
    worker._weight_sync_rollout_ranks = [0]
    worker._weight_sync_is_sender = True
    worker._sync_weight_comm_options = None
    worker.torch_platform = None
    worker.version = 0

    cli = MagicMock(spec=VllmOmniHTTPClient)
    cli.finish_weight_update.return_value = {"weight_version": "1"}
    worker._client = cli
    worker._weight_target = _VllmOmniWTEWeightTarget(cli, device_index=0)

    syncer = MagicMock(spec=BucketWeightSyncer)
    syncer.receiver_initialized.return_value = True
    syncer.apply = AsyncMock(return_value=1)
    worker.weight_syncer = syncer

    asyncio.run(worker.sync_model_from_actor())
    cli.start_weight_update.assert_called_once()
    update_id = cli.start_weight_update.call_args.kwargs["update_id"]
    syncer.apply.assert_awaited_once()
    cli.finish_weight_update.assert_called_once_with(
        update_id=update_id, weight_version="1"
    )
    assert worker.version == 1

    # Failure in apply triggers abort_weight_update and preserves version
    cli.reset_mock()
    syncer.apply = AsyncMock(side_effect=RuntimeError("bucket broken"))
    with pytest.raises(RuntimeError, match="bucket broken"):
        asyncio.run(worker.sync_model_from_actor())
    cli.abort_weight_update.assert_called_once()
    assert worker.version == 1


def test_vllm_omni_predict_train_and_eval() -> None:
    from rlinf.models.embodiment.openpi.modules.model import IMAGE_KEYS, Observation

    worker = object.__new__(VllmOmniRolloutWorker)
    _init_worker_stub(worker)
    worker._step_counter = 0
    worker.version = 4
    worker._num_steps = 3
    worker._model_action_dim = 32
    worker.model_cfg = OmegaConf.create(
        {
            "num_action_chunks": 5,
            "action_dim": 7,
            "openpi": {"noise_method": "flow_sde", "noise_level": 0.5},
        }
    )
    worker._output_transform_fn = lambda d: d
    cli = MagicMock(spec=VllmOmniHTTPClient)
    worker._client = cli

    batch_size = 2
    processed = Observation(
        images={k: torch.zeros(batch_size, 3, 8, 8) for k in IMAGE_KEYS},
        image_masks={k: torch.ones(batch_size, dtype=torch.bool) for k in IMAGE_KEYS},
        state=torch.zeros(batch_size, 8, dtype=torch.float32),
        tokenized_prompt=torch.ones(batch_size, 16, dtype=torch.long),
        tokenized_prompt_mask=torch.ones(batch_size, 16, dtype=torch.bool),
    )
    preprocessed = {
        "images": [np.zeros((batch_size, 3, 8, 8), dtype=np.float16) for _ in range(3)],
        "image_masks": [np.ones((batch_size,), dtype=bool) for _ in range(3)],
        "lang_tokens": np.ones((batch_size, 16), dtype=np.int64),
        "lang_masks": np.ones((batch_size, 16), dtype=bool),
    }
    worker._build_preprocessed = MagicMock(return_value=(preprocessed, processed))  # type: ignore[method-assign]

    cli.batch_step.return_value = {
        "model_actions": np.ones((batch_size, 10, 32), dtype=np.float32),
        "chains": np.zeros((batch_size, 4, 10, 32), dtype=np.float32),
        "transition_logprobs": np.full((batch_size, 3, 10, 32), -0.5, dtype=np.float32),
    }

    actions_eval, info_eval = worker.predict({}, mode="eval")
    assert actions_eval.shape == (batch_size, 5, 32)
    assert info_eval["prev_logprobs"] is None
    assert info_eval["prev_values"] is None
    assert cli.batch_step.call_args.args[0]["return_trajectory_latents"] is False

    actions_train, info_train = worker.predict({}, mode="train")
    assert actions_train.shape == (batch_size, 5, 32)
    assert info_train["prev_logprobs"].shape == (batch_size, 5, 7)
    assert info_train["prev_values"] is None
    assert info_train["forward_inputs"]["obs_state"].shape == (batch_size, 32)
    assert info_train["forward_inputs"]["chains"].shape == (batch_size, 4, 10, 32)
    assert cli.batch_step.call_args.args[0]["return_trajectory_latents"] is True


def test_validate_embodied_cfg_vllm_omni(monkeypatch: pytest.MonkeyPatch) -> None:
    import rlinf.config as rlinf_config

    monkeypatch.setattr(rlinf_config, "Cluster", lambda: None)
    monkeypatch.setattr(rlinf_config, "HybridComponentPlacement", _OneGpuPlacement)

    validate_embodied_cfg(_make_embodied_cfg())
    validate_embodied_cfg(
        _make_embodied_cfg(only_eval=True, weight_syncer_type="patch")
    )

    with pytest.raises(AssertionError, match="model_type='openpi'"):
        validate_embodied_cfg(_make_embodied_cfg(model_type="openvla"))

    with pytest.raises(AssertionError, match="weight_syncer.type='bucket'"):
        validate_embodied_cfg(_make_embodied_cfg(weight_syncer_type="patch"))


def test_actor_recompute_prev_values_if_missing() -> None:
    actor = object.__new__(EmbodiedFSDPActor)
    _init_worker_stub(actor, group_name="ActorGroup")
    actor.device = torch.device("cpu")
    actor.amp_context = contextlib.nullcontext()
    actor.cfg = OmegaConf.create({"actor": {"micro_batch_size": 2}})

    class _DummyValueModel(torch.nn.Module):
        def forward(
            self,
            *,
            forward_inputs,
            compute_logprobs,
            compute_entropy,
            compute_values,
            use_cache,
        ):
            assert not compute_logprobs
            assert not compute_entropy
            assert compute_values
            assert not use_cache
            x = forward_inputs["obs_state"]
            return {"values": x[:, :1] * 2.0}

    actor.model = _DummyValueModel()

    T, B = 3, 2
    obs_state = torch.arange(T * B * 4, dtype=torch.float32).reshape(T, B, 4)
    batch = {
        "rewards": torch.zeros(T, B),
        "forward_inputs": {"obs_state": obs_state, "meta": "ignored"},
    }
    actor._recompute_prev_values_if_missing(batch)

    prev_values = batch["prev_values"]
    assert prev_values.shape == (T + 1, B, 1)
    expected = obs_state[..., :1] * 2.0
    assert torch.allclose(prev_values[:T], expected)
    assert torch.allclose(prev_values[T:], expected[-1:])

    # Missing forward_inputs is a safe no-op
    empty_batch: dict[str, object] = {"rewards": torch.zeros(T, B)}
    actor._recompute_prev_values_if_missing(empty_batch)
    assert "prev_values" not in empty_batch
