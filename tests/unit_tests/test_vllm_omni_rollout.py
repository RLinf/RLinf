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

"""Offline unit tests for VllmOmniWorker, OpenPIVllmOmniAdapter, and SessionServer wiring."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import requests
import torch
from omegaconf import OmegaConf

from rlinf.algorithms.advantages import compute_gae_advantages_and_returns
from rlinf.config import validate_embodied_cfg
from rlinf.data.schema.embodied_types import (
    EnvPart,
    EnvTransition,
    PolicyInput,
    Trajectory,
    TrajectoryKey,
    TrajectorySource,
    TrajectoryStep,
)
from rlinf.models.embodiment.openpi.modules.model import IMAGE_KEYS, Observation
from rlinf.models.embodiment.openpi.sampling import rl_sampler
from rlinf.models.embodiment.openpi.vllm_omni_adapter import (
    OpenPIVllmOmniAdapter,
    _pack_tensor,
    _unpack_tensors,
)
from rlinf.models.embodiment.sglang_adapter import (
    RequestContext,
    get_embodied_adapter_cls,
    get_sglang_adapter_cls,
)
from rlinf.scheduler import Worker
from rlinf.utils.http_client import InferenceHTTPClient
from rlinf.utils.msgpack_codec import pack_msgpack, unpack_msgpack
from rlinf.utils.nested_dict_process import process_nested_dict_for_adv
from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor
from rlinf.workers.rollout.session_server.embodied_entry import EmbodiedEntry
from rlinf.workers.rollout.utils import (
    get_rollout_backend_worker,
    launch_session_server,
)
from rlinf.workers.rollout.vllm_omni.vllm_omni_worker import (
    VllmOmniWorker,
    _ManagedOmniServer,
    _VllmOmniWteClient,
    _VllmOmniWTEWeightTarget,
)


def _init_stub(
    worker: object, rank: int = 0, world_size: int = 1, group: str = "RolloutGroup"
) -> None:
    worker._rank, worker._world_size, worker._group_name = rank, world_size, group  # type: ignore[attr-defined]
    worker._logger = logging.getLogger("vllm-omni-test")  # type: ignore[attr-defined]
    worker._stacklevel, worker._timer_metrics, worker._accelerator_type = 1, {}, None  # type: ignore[attr-defined]


class _FixedPlacement:
    def __init__(self, world_size: int = 1) -> None:
        self._world_size = world_size

    def get_world_size(self, component: str) -> int:
        del component
        return self._world_size


def _make_cfg(*, only_eval: bool = False):
    model = {
        "model_type": "openpi",
        "model_path": "/checkpoint",
        "precision": "bf16",
        "num_action_chunks": 5,
        "action_dim": 7,
        "num_steps": 3,
        "add_value_head": True,
        "openpi": {
            "config_name": "pi05_libero",
            "task": "eval" if only_eval else "rl",
            "action_horizon": 10,
            "model_action_dim": 32,
            "noise_method": "flow_sde",
            "noise_level": 0.5,
            "joint_logprob": False,
            "value_after_vlm": True,
            "num_images_in_input": 2,
        },
    }
    cfg = OmegaConf.create(
        {
            "cluster": {
                "num_nodes": 1,
                "component_placement": {"actor,env,rollout": "0"},
            },
            "runner": {
                "task_type": "embodied_eval" if only_eval else "embodied",
                "only_eval": only_eval,
                "enable_decoupled_mode": False,
                "use_training_pipeline": False,
                "val_check_interval": -1,
            },
            "env": {
                "group_name": "EnvGroup",
                "train": {
                    "env_type": "libero",
                    "total_num_envs": 2,
                    "rollout_epoch": 1,
                    "group_size": 1,
                    "auto_reset": False,
                    "ignore_terminations": False,
                    "max_episode_steps": 10,
                    "max_steps_per_rollout_epoch": 10,
                },
                "eval": {
                    "env_type": "libero",
                    "total_num_envs": 2,
                    "rollout_epoch": 1,
                    "group_size": 1,
                    "auto_reset": False,
                    "ignore_terminations": False,
                    "max_episode_steps": 10,
                    "max_steps_per_rollout_epoch": 10,
                },
            },
            "algorithm": {
                "adv_type": "gae",
                "loss_type": "actor_critic",
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "reward_type": "chunk_level",
                "recompute_logprobs": True,
                "importance_sampling_fix": True,
                "importance_sampling_clip": 2.0,
            },
            "rollout": {
                "rollout_backend": "vllm_omni",
                "enable_offload": False,
                "recompute_logprobs": False,
                "return_logprobs": False,
                "pipeline_stage_num": 1,
                "model": dict(model),
                "vllm_omni": {
                    "server_url": "http://127.0.0.1:8100",
                    "weight_transfer_backend": "ipc",
                    "auto_launch": False,
                },
            },
            "session_server": {
                "enable": True,
                "transport": "channel",
                "http_max_retries": 0,
            },
            "actor": None
            if only_eval
            else {"group_name": "ActorGroup", "model": dict(model)},
            "weight_syncer": None
            if only_eval
            else {
                "type": "bucket",
                "bucket": {
                    "bucket_size": 1 << 20,
                    "bucket_dtype": None,
                    "bucket_device": "cpu",
                },
            },
        }
    )
    return cfg


def _make_adapter(cfg=None, *, rank: int = 0) -> OpenPIVllmOmniAdapter:
    cfg = cfg or _make_cfg()
    with (
        patch(
            "rlinf.models.embodiment.openpi.vllm_omni_adapter.build_openpi_transforms",
            return_value=([], []),
        ),
        patch.object(OpenPIVllmOmniAdapter, "setup_transforms"),
    ):
        adapter = OpenPIVllmOmniAdapter(cfg, rank)
    adapter._input_transform_fn = lambda data: data
    adapter._output_transform_fn = lambda data: {"actions": data["actions"][..., :7]}

    def _fake_preprocessed(env_obs):
        bsz = int(env_obs["state"].shape[0])
        processed = Observation(
            images={k: torch.zeros(bsz, 4, 4, 3) for k in IMAGE_KEYS},
            image_masks={k: torch.ones(bsz, dtype=torch.bool) for k in IMAGE_KEYS},
            state=env_obs["state"].to(torch.float32),
            tokenized_prompt=torch.ones(bsz, 8, dtype=torch.long),
            tokenized_prompt_mask=torch.ones(bsz, 8, dtype=torch.bool),
        )
        preprocessed = {
            "images": [np.zeros((bsz, 3, 4, 4), dtype=np.float16) for _ in range(3)],
            "image_masks": [np.ones((bsz,), dtype=bool) for _ in range(3)],
            "lang_tokens": np.ones((bsz, 8), dtype=np.int64),
            "lang_masks": np.ones((bsz, 8), dtype=bool),
        }
        return preprocessed, processed

    adapter._build_preprocessed = _fake_preprocessed  # type: ignore[method-assign]
    return adapter


def _valid_reply(state, *, version: str = "1", val: float = 0.25) -> dict:
    B = state.batch_size
    reply = {
        "status": "ok",
        "request_id": state.request_id,
        "committed_step_id": state.step_id,
        "actual_policy_version": version,
        "item_ids": state.item_ids,
        "model_actions": _pack_tensor(torch.full((B, 10, 32), val)),
    }
    if state.denoise_inds is not None:
        reply["chains"] = _pack_tensor(torch.full((B, 4, 10, 32), val))
        reply["transition_logprobs"] = _pack_tensor(torch.full((B, 3, 10, 32), -0.25))
    return reply


def _setup_worker(
    *,
    cfg=None,
    only_eval: bool = False,
    rank: int = 0,
    world_size: int = 1,
    caps: dict | None = None,
    client: MagicMock | None = None,
    passthrough_state_dict: bool = False,
) -> tuple[VllmOmniWorker, MagicMock]:
    cfg = cfg or _make_cfg(only_eval=only_eval)
    if client is None:
        client = MagicMock(spec=_VllmOmniWteClient)
        client.finish_weight_update.return_value = {
            "status": "ok",
            "weight_version": "1",
        }
    client.get_json.return_value = caps or {
        "train_trace": True,
        "weight_reload": True,
        "weight_version": "0",
    }
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(
                Worker,
                "__init__",
                lambda self: _init_stub(self, rank=rank, world_size=world_size),
            )
        )
        stack.enter_context(
            patch(
                "rlinf.workers.rollout.vllm_omni.vllm_omni_worker._VllmOmniWteClient",
                return_value=client,
            )
        )
        if passthrough_state_dict:
            stack.enter_context(
                patch(
                    "rlinf.workers.rollout.vllm_omni.vllm_omni_worker.new_to_old_state_dict",
                    side_effect=lambda sd: sd,
                )
            )
        worker = VllmOmniWorker(cfg, placement=_FixedPlacement(world_size))
        worker.init_worker()
    return worker, client


def test_adapter_registry_lookup() -> None:
    assert get_sglang_adapter_cls("openpi") is None
    assert get_embodied_adapter_cls("vllm_omni", "openpi") is OpenPIVllmOmniAdapter


def test_openpi_adapter_msgpack_roundtrip_eval_and_flow_sde_parity() -> None:
    cfg = _make_cfg()
    adapter = _make_adapter(cfg)
    obs = {"state": torch.zeros(2, 8)}

    # Eval omits expected_policy_version when unset, accepts server version, enforces when configured
    eval_ctx = adapter.prepare_request_context(obs, RequestContext(mode="eval"))
    eval_payload, eval_state = adapter.encode_request(
        obs, mode="eval", context=eval_ctx
    )
    assert "expected_policy_version" not in eval_payload
    eval_actions, eval_info = adapter.decode_response(
        unpack_msgpack(pack_msgpack(_valid_reply(eval_state, version="7"))),
        eval_state,
        mode="eval",
    )
    assert eval_actions.shape == (2, 5, 7) and eval_info["prev_logprobs"] is None

    cfg.rollout.vllm_omni.expected_policy_version = "5"
    strict_adapter = _make_adapter(cfg)
    s_ctx = strict_adapter.prepare_request_context(obs, RequestContext(mode="eval"))
    s_payload, s_state = strict_adapter.encode_request(obs, mode="eval", context=s_ctx)
    assert s_payload["expected_policy_version"] == "5"
    with pytest.raises(ValueError, match="policy version mismatch"):
        strict_adapter.decode_response(
            _valid_reply(s_state, version="6"), s_state, mode="eval"
        )

    # Train request emits Flow-SDE sigmas matching rl_sampler and matches logprob parity
    train_ctx = adapter.prepare_request_context(
        obs, RequestContext(mode="train", weight_version=2)
    )
    payload, state = adapter.encode_request(obs, mode="train", context=train_ctx)
    assert payload["expected_policy_version"] == "2"
    assert state.denoise_inds is not None
    sigmas_sent = _unpack_tensors(payload["preprocessed_inputs"]["sigmas"])

    torch.manual_seed(7)
    chains = torch.randn(2, 4, 10, 32, dtype=torch.float32)
    v_t = torch.randn(2, 10, 32, dtype=torch.float32)
    selected = state.denoise_inds[:, 0].to(torch.long)
    arange_b = torch.arange(2)
    x_t_mean, x_t_std = rl_sampler.sample_mean_var(
        chains[arange_b, selected],
        v_t,
        selected,
        noise_method="flow_sde",
        noise_level=0.5,
        num_steps=3,
    )
    x_next = chains[arange_b, selected + 1]
    expected_step_lp = rl_sampler.gaussian_logprob(x_next, x_t_mean, x_t_std)
    trans_lp = torch.zeros(2, 3, 10, 32, dtype=torch.float32)
    trans_lp[arange_b, selected] = expected_step_lp

    # Verify sigmas_sent[b, selected] aligns with x_t_std delta scale
    dt = (
        rl_sampler.get_timesteps(3, "cpu")[selected]
        - rl_sampler.get_timesteps(3, "cpu")[selected + 1]
    )
    assert np.allclose(
        sigmas_sent[np.arange(2), selected.numpy()],
        (x_t_std[:, 0, 0] / torch.sqrt(dt)).numpy(),
        atol=1e-6,
    )

    reply = _valid_reply(state, version="2")
    reply["chains"] = _pack_tensor(chains)
    reply["transition_logprobs"] = _pack_tensor(trans_lp)
    decoded_raw = unpack_msgpack(pack_msgpack(reply))
    actions, info = adapter.decode_response(decoded_raw, state, mode="train")
    assert actions.shape == (2, 5, 7)
    assert torch.allclose(info["prev_logprobs"], expected_step_lp[:, :5, :7])
    assert info["forward_inputs"]["chains"].shape == (2, 4, 10, 32)
    assert info["forward_inputs"]["obs_state"].shape == (2, 32)


@pytest.mark.parametrize(
    "bad_tensor",
    [
        {"__tensor__": True, "dtype": "float32", "shape": [2, 2], "data": "not-bytes"},
        {
            "__tensor__": True,
            "dtype": "float32",
            "shape": [2, -1],
            "data": b"\x00" * 16,
        },
        {"__tensor__": True, "dtype": "float32", "shape": [2, 2], "data": b"\x00" * 4},
    ],
)
def test_unpack_tensors_rejects_corrupt_payloads(bad_tensor: dict) -> None:
    with pytest.raises(ValueError, match="Malformed '__tensor__' payload"):
        _unpack_tensors({"x": bad_tensor})


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda r: r.update({"status": "error"}), "non-ok status"),
        (lambda r: r.update({"request_id": "wrong"}), "request_id"),
        (lambda r: r.update({"committed_step_id": 999}), "committed_step_id"),
        (lambda r: r.update({"actual_policy_version": " "}), "actual_policy_version"),
        (
            lambda r: r.update({"actual_policy_version": "99"}),
            "policy version mismatch",
        ),
        (lambda r: r.update({"item_ids": ["only-one"]}), "item_ids"),
        (
            lambda r: r.update({"chains": _pack_tensor(torch.zeros(2, 4, 5, 7))}),
            "Invalid 'chains'",
        ),
        (
            lambda r: r.update({"chains": _pack_tensor(torch.zeros(2, 4, 10, 33))}),
            "Invalid 'chains'",
        ),
        (
            lambda r: r.update({"chains": _pack_tensor(torch.zeros(2, 4, 11, 32))}),
            "Invalid 'chains'",
        ),
        (
            lambda r: r.update(
                {
                    "transition_logprobs": _pack_tensor(
                        torch.full((2, 3, 10, 32), float("nan"))
                    )
                }
            ),
            "Invalid 'transition_logprobs'",
        ),
        (
            lambda r: r.update({"model_actions": _pack_tensor(torch.zeros(2, 10, 7))}),
            "Invalid 'model_actions'",
        ),
    ],
)
def test_openpi_adapter_rejects_malformed_replies_and_output_shapes(
    mutator, match
) -> None:
    adapter = _make_adapter()
    obs = {"state": torch.zeros(2, 8)}
    ctx = adapter.prepare_request_context(
        obs, RequestContext(mode="train", weight_version=1)
    )
    _, state = adapter.encode_request(obs, mode="train", context=ctx)

    bad = _valid_reply(state, version="1")
    mutator(bad)
    with pytest.raises(ValueError, match=match):
        adapter.decode_response(bad, state, mode="train")

    valid = _valid_reply(state, version="1")
    # Bad output transform dimension / chunk count / oversized state
    adapter._output_transform_fn = lambda data: {"actions": data["actions"][..., :8]}
    with pytest.raises(ValueError, match="Invalid 'actions' tensor"):
        adapter.decode_response(valid, state, mode="train")

    adapter._output_transform_fn = lambda data: {"actions": data["actions"][:3, :7]}
    with pytest.raises(ValueError, match="Invalid 'actions' tensor"):
        adapter.decode_response(valid, state, mode="train")

    adapter._output_transform_fn = lambda data: {"actions": data["actions"][..., :7]}
    state.processed.state = torch.zeros(2, 33, dtype=torch.float32)
    with pytest.raises(ValueError, match="exceeds model_action_dim"):
        adapter.decode_response(valid, state, mode="train")


@pytest.mark.parametrize("value_after_vlm", [True, False])
def test_embodied_entry_vllm_omni_sharding_and_terminal_bootstrap(
    value_after_vlm: bool,
) -> None:
    cfg = _make_cfg()
    cfg.actor.model.openpi.value_after_vlm = value_after_vlm
    cfg.rollout.model.openpi.value_after_vlm = value_after_vlm
    adapter = _make_adapter(cfg)

    def _mock_client(tag: str) -> MagicMock:
        client = MagicMock(spec=InferenceHTTPClient)
        client.base_url = f"http://{tag}:8100"

        async def _async_post(path: str, req: dict, **kwargs):
            del path, kwargs
            B = len(req["item_ids"])
            return {
                "status": "ok",
                "request_id": req["request_id"],
                "committed_step_id": req["step_id"],
                "actual_policy_version": "0",
                "item_ids": req["item_ids"],
                "model_actions": _pack_tensor(torch.full((B, 10, 32), 0.75)),
                "chains": _pack_tensor(torch.full((B, 4, 10, 32), 0.75)),
                "transition_logprobs": _pack_tensor(torch.full((B, 3, 10, 32), -0.1)),
            }

        client.async_post = AsyncMock(side_effect=_async_post)
        return client

    clients = [_mock_client("srv0"), _mock_client("srv1")]
    entry = EmbodiedEntry(
        cfg=cfg,
        rank=0,
        select_backend_client=lambda idx: clients[(idx or 0) % 2],
        backend_client_count=lambda: 2,
        has_router=lambda: False,
        get_min_loaded_version=lambda: 0,
        record_forward=lambda dt, count: None,
        adapter=adapter,
    )

    class _Writer:
        def __init__(self) -> None:
            self.items: list = []

        async def emit(self, rank: int, payload, *, key: str = "") -> None:
            del rank, key
            self.items.append(payload)

        async def flush(self) -> None:
            pass

    writer = _Writer()
    B = 2
    tr = EnvTransition(
        dones=torch.zeros((B, 5), dtype=torch.bool),
        terminations=torch.zeros((B, 5), dtype=torch.bool),
        truncations=torch.zeros((B, 5), dtype=torch.bool),
        rewards=torch.ones((B, 5)),
    )
    src = [TrajectorySource(key=TrajectoryKey(0, 0, 0, 0, 0), size=B)]
    writer.items.clear()
    asyncio.run(
        entry.handle_train_request(
            PolicyInput(
                sources=src,
                obs={"state": torch.zeros(B, 8)},
                env_parts=[],
                is_last=False,
            ),
            writer,
        )
    )
    pp0 = writer.items[0]
    writer.items.clear()
    asyncio.run(
        entry.handle_train_request(
            PolicyInput(
                sources=src,
                obs={"state": torch.ones(B, 8)},
                env_parts=[
                    EnvPart(sources=src, transition=tr, requires_inference=True)
                ],
                is_last=True,
            ),
            writer,
        )
    )
    ep_done = writer.items[0]
    expected_calls = 2 if value_after_vlm else 4
    assert sum(c.async_post.call_count for c in clients) == expected_calls
    steps = [
        TrajectoryStep.from_parts(
            pp0,
            ep_done,
            rewards=tr.rewards,
            collect_prev_infos=True,
            collect_transitions=False,
            enable_prefix=False,
            include_final_value=True,
        )
    ]
    batch = process_nested_dict_for_adv(
        Trajectory.to_batch(
            Trajectory.from_steps(steps, max_episode_length=5).split(1)
        ),
        rollout_epoch=1,
    )
    assert batch["final_forward_inputs"]["chains"].shape == (1, B, 4, 10, 32)


def test_vllm_omni_worker_lifecycle_multi_rank_and_wte(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    # 1. Weight target filters value_head, converts keys, and forwards update_id
    client = MagicMock(spec=_VllmOmniWteClient)
    target = _VllmOmniWTEWeightTarget(client)
    target.active_update_id = "tok-123"
    with patch(
        "rlinf.workers.rollout.vllm_omni.vllm_omni_worker.new_to_old_state_dict",
        side_effect=lambda sd: {f"conv:{k}": v for k, v in sd.items()},
    ):
        target.load_state_dict(
            {
                "model.proj.weight": torch.ones(2, 2),
                "value_head.weight": torch.zeros(1, 2),
            },
            strict=False,
        )
    assert target.loaded_count == 1
    assert list(client.update_weights.call_args.args[0].keys()) == ["conv:proj.weight"]
    assert client.update_weights.call_args.kwargs["update_id"] == "tok-123"

    # 2. auto_launch IPC injects VLLM_ALLOW_INSECURE_SERIALIZATION=1, offsets ports, cleans up on error
    captured: list = []

    class _FakeServer:
        def __init__(self, **kw) -> None:
            self.kw, self.stopped = kw, False
            captured.append(self)

        def start(self, wait_ready: bool = True) -> None:
            del wait_ready

        def stop(self) -> None:
            self.stopped = True

    monkeypatch.setattr(
        _ManagedOmniServer, "__new__", lambda cls, **kw: _FakeServer(**kw)
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    monkeypatch.setattr(
        "rlinf.workers.rollout.vllm_omni.vllm_omni_worker._VllmOmniWteClient",
        lambda *a, **kw: client,
    )
    client.get_json.return_value = {
        "train_trace": True,
        "weight_reload": True,
        "weight_version": "0",
    }
    client.finish_weight_update.return_value = {"status": "ok", "weight_version": "1"}

    for rank in (0, 1):
        cfg = _make_cfg()
        cfg.rollout.vllm_omni.auto_launch = True
        cfg.rollout.vllm_omni.server_log_dir = str(tmp_path)
        monkeypatch.setattr(
            Worker,
            "__init__",
            lambda self, r=rank: _init_stub(self, rank=r, world_size=2),
        )
        w = VllmOmniWorker(cfg, placement=_FixedPlacement(2))
        w.init_worker()
        assert w.get_server_url() == f"http://127.0.0.1:{8100 + rank}"
        assert captured[-1].kw["env"].get("VLLM_ALLOW_INSECURE_SERIALIZATION") == "1"
        assert captured[-1].kw["command"][0] == "vllm"
        assert captured[-1].kw["log_path"].endswith(f"omni_rank{rank}_gpu2_3.log")
        w.stop()
        assert captured[-1].stopped is True

    # Multi-rank validation rejects duplicate/mismatched server_urls or single URL with auto_launch=False
    monkeypatch.setattr(Worker, "__init__", lambda self: _init_stub(self))
    bad_urls = _make_cfg()
    bad_urls.rollout.vllm_omni.server_urls = [
        "http://127.0.0.1:8100",
        "http://127.0.0.1:8100/",
    ]
    with pytest.raises(ValueError, match="2 distinct non-empty URLs"):
        VllmOmniWorker(bad_urls, placement=_FixedPlacement(2))
    with pytest.raises(ValueError, match="server_urls"):
        VllmOmniWorker(_make_cfg(), placement=_FixedPlacement(2))

    # Startup failure stops spawned server and closes client
    captured.clear()
    fail_client = MagicMock(spec=_VllmOmniWteClient)
    fail_client.get_json.side_effect = RuntimeError("probe failed")
    monkeypatch.setattr(
        "rlinf.workers.rollout.vllm_omni.vllm_omni_worker._VllmOmniWteClient",
        lambda *a, **kw: fail_client,
    )
    fail_cfg = _make_cfg()
    fail_cfg.rollout.vllm_omni.auto_launch = True
    fail_w = VllmOmniWorker(fail_cfg, placement=_FixedPlacement(1))
    with pytest.raises(RuntimeError, match="probe failed"):
        fail_w.init_worker()
    assert captured[0].stopped is True and fail_w._client is None
    fail_client.close.assert_called_once()

    # 3. BucketWeightSyncer lifecycle & abort on error + only_eval ckpt_path loading
    worker, w_client = _setup_worker()
    with (
        patch.object(worker.weight_syncer, "receiver_initialized", return_value=False),
        patch.object(worker.weight_syncer, "init_receiver", new=AsyncMock()),
        patch.object(worker.weight_syncer, "apply", new=AsyncMock(return_value=1)),
        patch.object(
            worker, "broadcast", return_value=SimpleNamespace(async_wait=AsyncMock())
        ),
        patch.object(
            worker, "send", return_value=SimpleNamespace(async_wait=AsyncMock())
        ),
    ):
        assert asyncio.run(worker.sync_model_from_actor()) == 1
    w_client.start_weight_update.assert_called_once()
    w_client.finish_weight_update.assert_called_once()

    with (
        patch.object(worker.weight_syncer, "receiver_initialized", return_value=True),
        patch.object(
            worker.weight_syncer,
            "apply",
            new=AsyncMock(side_effect=RuntimeError("boom")),
        ),
        pytest.raises(RuntimeError, match="boom"),
    ):
        asyncio.run(worker.sync_model_from_actor())
    w_client.abort_weight_update.assert_called_once()

    # Rejects stale/duplicate version before calling finish
    w_client.reset_mock()
    with (
        patch.object(worker.weight_syncer, "receiver_initialized", return_value=True),
        patch.object(worker.weight_syncer, "apply", new=AsyncMock(return_value=1)),
        pytest.raises(ValueError, match="strictly advance"),
    ):
        asyncio.run(worker.sync_model_from_actor())
    w_client.finish_weight_update.assert_not_called()
    w_client.abort_weight_update.assert_called_once()

    ckpt_file = tmp_path / "actor_step10.pt"
    torch.save({"model": {"model.proj.weight": torch.ones(2, 2)}}, ckpt_file)
    eval_cfg = _make_cfg(only_eval=True)
    eval_cfg.runner.ckpt_path = str(ckpt_file)
    ew, ec = _setup_worker(
        cfg=eval_cfg,
        caps={"train_trace": False, "weight_reload": True, "weight_version": "0"},
        passthrough_state_dict=True,
    )
    assert ew.version == 1
    ec.update_weights.assert_called_once()

    no_wte = MagicMock(spec=_VllmOmniWteClient)
    with pytest.raises(RuntimeError, match="--weight-transfer-config"):
        _setup_worker(
            cfg=eval_cfg,
            caps={"train_trace": False, "weight_reload": False, "weight_version": "0"},
            client=no_wte,
        )
    no_wte.close.assert_called_once()


def test_publication_version_decoupling_val_check_interval_and_update_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F4 + val_check_interval=1: repeated policy_step emits monotonic versions & matching update_ids."""
    from rlinf.hybrid_engines.weight_syncer.bucket_syncer import BucketWeightSyncer
    from rlinf.runners.embodied_runner import EmbodiedRunner

    cfg = _make_cfg()
    cfg.runner.val_check_interval = 1
    worker, client = _setup_worker(cfg=cfg, passthrough_state_dict=True)
    worker.weight_syncer = BucketWeightSyncer(
        bucket_size=64, bucket_dtype=torch.float32, bucket_device=torch.device("cpu")
    )
    sender = BucketWeightSyncer(
        bucket_size=64, bucket_dtype=torch.float32, bucket_device=torch.device("cpu")
    )
    state_dict = {
        "model.w1": torch.ones(4, 4, dtype=torch.float32),
        "model.w2": torch.full((4, 4), 2.0, dtype=torch.float32),
    }

    started_ids: list[str] = []
    chunk_ids: list[tuple[str, list[str]]] = []
    finished: list[tuple[str, str]] = []
    session_loaded: list[dict[int, int]] = []
    active_state = {"id": None}

    def _start(*, update_id: str):
        started_ids.append(update_id)
        active_state["id"] = update_id
        return {"status": "ok"}

    def _update(tensors, *, update_id=None):
        assert update_id == active_state["id"]
        chunk_ids.append((update_id, sorted(tensors.keys())))

    def _finish(*, update_id: str, weight_version: str):
        assert update_id == active_state["id"]
        finished.append((update_id, weight_version))
        active_state["id"] = None
        return {"status": "ok", "weight_version": weight_version}

    client.start_weight_update.side_effect = _start
    client.update_weights.side_effect = _update
    client.finish_weight_update.side_effect = _finish

    runner = EmbodiedRunner.__new__(EmbodiedRunner)
    runner.publication_version = 0
    runner.session_server = SimpleNamespace(
        set_loaded_versions=lambda v: SimpleNamespace(
            wait=lambda: session_loaded.append(v)
        )
    )

    def _run_sync(policy_step: int) -> None:
        buckets: list[dict] = []

        async def _send(data):
            buckets.append(data)

        async def _recv():
            return buckets.pop(0)

        def _actor_sync(publication_version: int):
            async def _push():
                if not sender.sender_initialized():
                    await sender.init_sender(
                        state_dict=state_dict,
                        send=_send,
                        recv=AsyncMock(),
                        param_names_need_sync=list(state_dict.keys()),
                        is_sender=True,
                    )
                await sender.sync(
                    state_dict,
                    _send,
                    policy_step=policy_step,
                    version=publication_version,
                )

            return SimpleNamespace(wait=lambda: asyncio.run(_push()))

        def _rollout_sync():
            async def _pull():
                if not worker.weight_syncer.receiver_initialized():
                    await worker.weight_syncer.init_receiver(
                        state_dict=None, recv=_recv, send=AsyncMock()
                    )
                with (
                    patch.object(
                        worker,
                        "broadcast",
                        side_effect=lambda *a, **kw: SimpleNamespace(
                            async_wait=AsyncMock(side_effect=_recv)
                        ),
                    ),
                    patch.object(
                        worker,
                        "send",
                        return_value=SimpleNamespace(async_wait=AsyncMock()),
                    ),
                ):
                    return await worker.sync_model_from_actor()

            return SimpleNamespace(wait=lambda: [asyncio.run(_pull())])

        runner.actor = SimpleNamespace(sync_model_to_rollout=_actor_sync)
        runner.rollout = SimpleNamespace(
            worker_info_list=[0], sync_model_from_actor=_rollout_sync
        )
        runner.update_rollout_weights()
        assert worker.policy_step == policy_step

    # Step 0 initial sync, step 0 eval sync (val_check_interval=1), step 1 train sync, step 1 eval sync
    with patch(
        "rlinf.workers.rollout.vllm_omni.vllm_omni_worker.new_to_old_state_dict",
        side_effect=lambda sd: sd,
    ):
        for step in (0, 0, 1, 1):
            _run_sync(step)

    assert len(set(started_ids)) == 4
    assert [v for _, v in finished] == ["1", "2", "3", "4"]
    assert [uid for uid, _ in finished] == started_ids
    assert session_loaded == [{0: 1}, {0: 2}, {0: 3}, {0: 4}]
    assert len(chunk_ids) == 8  # 2 buckets x 4 syncs
    assert all(keys for _, keys in chunk_ids)
    assert {uid for uid, _ in chunk_ids} == set(started_ids)


def test_finish_weight_update_retries_idempotently_on_connection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker, client = _setup_worker()
    monkeypatch.setattr(
        "rlinf.workers.rollout.vllm_omni.vllm_omni_worker.time.sleep", lambda _: None
    )
    client.finish_weight_update.side_effect = [
        requests.ConnectionError("reply dropped"),
        {"status": "ok", "weight_version": "1"},
    ]
    client.get_json.return_value = {
        "weight_version": "0",
        "active_update_id": "pending",
        "inference_ready": False,
        "requires_recovery": False,
    }
    with (
        patch.object(worker.weight_syncer, "receiver_initialized", return_value=True),
        patch.object(worker.weight_syncer, "apply", new=AsyncMock(return_value=1)),
    ):
        assert asyncio.run(worker.sync_model_from_actor()) == 1
    assert client.finish_weight_update.call_count == 2
    first_call, second_call = client.finish_weight_update.call_args_list
    assert first_call.kwargs == second_call.kwargs
    client.abort_weight_update.assert_not_called()


def test_finish_weight_update_accepts_already_committed_server_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker, client = _setup_worker()
    monkeypatch.setattr(
        "rlinf.workers.rollout.vllm_omni.vllm_omni_worker.time.sleep", lambda _: None
    )
    client.finish_weight_update.side_effect = requests.ConnectionError("reply lost")
    client.get_json.return_value = {
        "weight_version": "1",
        "active_update_id": None,
        "inference_ready": True,
        "requires_recovery": False,
    }
    with (
        patch.object(worker.weight_syncer, "receiver_initialized", return_value=True),
        patch.object(worker.weight_syncer, "apply", new=AsyncMock(return_value=1)),
    ):
        assert asyncio.run(worker.sync_model_from_actor()) == 1
    assert client.finish_weight_update.call_count == 1
    client.abort_weight_update.assert_not_called()


@pytest.mark.parametrize(
    ("client_backend", "yaml_backend", "should_fail"),
    [
        ("ipc", "nccl", True),
        ("nccl", "ipc", True),
        ("ipc", "ipc", False),
        ("nccl", "nccl", False),
    ],
)
def test_auto_launch_validates_deploy_config_backend_before_start(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    client_backend: str,
    yaml_backend: str,
    should_fail: bool,
) -> None:
    deploy_yaml = tmp_path / "deploy.yaml"
    deploy_yaml.write_text(
        f"pipeline: pi05\nweight_transfer_config:\n  backend: {yaml_backend}\n",
        encoding="utf-8",
    )
    started = []

    class _FakeServer:
        def __init__(self, **kw) -> None:
            self.kw = kw

        def start(self, wait_ready: bool = True) -> None:
            started.append(wait_ready)

        def stop(self) -> None:
            pass

    monkeypatch.setattr(
        _ManagedOmniServer, "__new__", lambda cls, **kw: _FakeServer(**kw)
    )
    monkeypatch.setattr(Worker, "__init__", lambda self: _init_stub(self))
    cfg = _make_cfg()
    cfg.rollout.vllm_omni.auto_launch = True
    cfg.rollout.vllm_omni.weight_transfer_backend = client_backend
    cfg.rollout.vllm_omni.deploy_config = str(deploy_yaml)
    w = VllmOmniWorker(cfg, placement=_FixedPlacement(1))
    if should_fail:
        with pytest.raises(ValueError) as exc_info:
            w._launch_managed_server(client_backend)
        msg = str(exc_info.value)
        assert client_backend in msg and yaml_backend in msg and str(deploy_yaml) in msg
        assert started == []
    else:
        w._launch_managed_server(client_backend)
        assert started == [True]


def test_vllm_omni_wte_client_propagates_update_id_ipc_and_nccl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import ModuleType

    # Provide lightweight #2000 vllm.wte stubs so this runs before #2000 merges
    wte_posts: list[tuple[str, dict]] = []
    collective_posts: list[tuple[str, dict]] = []

    class _FakeWteHttpClient:
        def __init__(self, base_url, timeout=120.0, device_index=0):
            self.base_url = base_url
            self._session = MagicMock()

        def _post(self, path, payload):
            wte_posts.append((path, payload))

        async def post_collective(self, path, payload, deadline, *, session):
            del deadline, session
            collective_posts.append((path, payload))
            return {"status": "ok"}

        def init_weight_transfer_engine(self):
            pass

        def close(self):
            pass

    fake_client_mod = ModuleType("rlinf.workers.rollout.vllm.wte.client")
    fake_client_mod.WteHttpClient = _FakeWteHttpClient
    fake_ipc_mod = ModuleType("rlinf.workers.rollout.vllm.wte.cuda_ipc")
    fake_ipc_mod.validate_cuda_device = lambda dev: None
    fake_ipc_mod._encode_cuda_ipc_handles = lambda tensors, device_index: (
        {"names": list(tensors.keys()), "ipc_handles_pickled": "abc"},
        list(tensors.values()),
    )
    monkeypatch.setitem(
        sys.modules, "rlinf.workers.rollout.vllm.wte.client", fake_client_mod
    )
    monkeypatch.setitem(
        sys.modules, "rlinf.workers.rollout.vllm.wte.cuda_ipc", fake_ipc_mod
    )

    client = _VllmOmniWteClient("http://127.0.0.1:8100", wte_backend="ipc")
    client._wte_client._session.post.return_value = SimpleNamespace(
        raise_for_status=lambda: None,
        content=b'{"ok": true}',
        json=lambda: {"ok": True},
    )
    client.start_weight_update(update_id="sess-42")
    client.update_weights({"w": torch.ones(2, 2)}, update_id="sess-42")
    assert wte_posts[-1][0] == "/update_weights"
    assert wte_posts[-1][1]["update_info"]["update_id"] == "sess-42"

    # NCCL post_collective injects active update_id without mutating caller payload
    orig_payload = {"update_info": {"names": ["w"], "src": 0}}
    asyncio.run(
        client.post_collective(
            "/update_weights", orig_payload, deadline=10.0, session=object()
        )
    )
    assert "update_id" not in orig_payload["update_info"]
    assert collective_posts[-1][1]["update_info"]["update_id"] == "sess-42"


def test_wte_update_initializes_before_start_and_shutdown_stops_worker() -> None:
    worker, client = _setup_worker()
    events: list[str] = []
    client.ensure_wte_initialized.side_effect = lambda: events.append("init")
    client.start_weight_update.side_effect = lambda *, update_id: (
        events.append("start") or {"status": "ok"}
    )
    client.finish_weight_update.side_effect = lambda *, update_id, weight_version: (
        events.append("finish") or {"status": "ok", "weight_version": weight_version}
    )
    with worker._wte_update(1):
        events.append("stream")
    assert events == ["init", "start", "stream", "finish"]

    with (
        patch.object(worker, "stop") as stop_mock,
        patch.object(Worker, "_shutdown") as super_shutdown_mock,
    ):
        worker._shutdown(unregister=False)
    stop_mock.assert_called_once_with()
    super_shutdown_mock.assert_called_once_with(unregister=False)


def test_validate_embodied_cfg_and_launcher_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rlinf.config as rlinf_config

    monkeypatch.setattr(rlinf_config, "Cluster", lambda: None)
    monkeypatch.setattr(
        rlinf_config, "EmbodiedComponentPlacement", lambda cfg, cl: _FixedPlacement(1)
    )
    cfg = _make_cfg()
    assert get_rollout_backend_worker(cfg) is VllmOmniWorker
    validate_embodied_cfg(cfg)

    launched: list[str] = []
    monkeypatch.setattr(
        "rlinf.workers.rollout.sglang.launcher.launch_sglang_session_server",
        lambda c, cl, rp: launched.append(c.rollout.rollout_backend) or ("SS", None),
    )
    assert launch_session_server(cfg, object(), object()) == ("SS", None)
    assert launched == ["vllm_omni"]

    for path, val, match in (
        ("runner.enable_decoupled_mode", True, "enable_decoupled_mode"),
        ("runner.use_training_pipeline", True, "use_training_pipeline"),
        ("rollout.enable_offload", True, "enable_offload"),
        ("rollout.router.enable", True, "router.enable"),
        ("session_server.enable", False, "session_server.enable"),
        ("weight_syncer.type", "full", "bucket"),
        ("algorithm.loss_type", "embodied_sac", "EmbodiedFSDPActor policy loss"),
        ("algorithm.loss_type", "opd", "EmbodiedFSDPActor policy loss"),
        ("algorithm.adv_type", "opd", "adv_type"),
        ("actor.model.openpi.joint_logprob", True, "joint_logprob"),
        ("actor.model.num_action_chunks", 16, "num_action_chunks"),
        ("actor.model.action_dim", 64, "action_dim"),
        (
            "rollout.vllm_omni.image_transport_dtype",
            "bfloat16",
            "image_transport_dtype",
        ),
        (
            "rollout.vllm_omni.weight_transfer_backend",
            "gloo",
            "weight_transfer_backend",
        ),
        ("rollout.vllm_omni.timeout", -1.0, "timeout"),
    ):
        bad = _make_cfg()
        OmegaConf.update(bad, path, val, force_add=True)
        with pytest.raises((AssertionError, ValueError), match=match):
            validate_embodied_cfg(bad)


def test_actor_recompute_prev_values_and_gae() -> None:
    actor = EmbodiedFSDPActor.__new__(EmbodiedFSDPActor)
    _init_stub(actor, group="ActorGroup")
    actor.device = torch.device("cpu")
    actor.amp_context = contextlib.nullcontext()
    actor.cfg = OmegaConf.create({"actor": {"micro_batch_size": 2}})
    actor.is_weight_offloaded = True
    log: list[str] = []
    actor.load_param_and_grad = lambda dev: (
        log.append("reload"),
        setattr(actor, "is_weight_offloaded", False),
    )  # type: ignore[method-assign]

    class _DummyModel(torch.nn.Module):
        def forward(self, *, forward_inputs, compute_values, **kwargs):
            del kwargs
            assert compute_values
            log.append("forward")
            return {"values": forward_inputs["obs_state"][:, :1] * 2.0}

    actor.model = _DummyModel()
    actor.model.train()

    # Nonterminal bootstrap for B == 1 with [1, 1, 4] final_forward_inputs + GAE + offload reload
    obs_b1 = torch.tensor(
        [[[1.5, 0.0, 0.0, 0.0]], [[2.5, 0.0, 0.0, 0.0]]], dtype=torch.float32
    )
    final_b1 = torch.tensor([[[7.5, 0.0, 0.0, 0.0]]], dtype=torch.float32)
    batch = {
        "rewards": torch.ones((2, 1, 1)),
        "dones": torch.zeros((3, 1, 1), dtype=torch.bool),
        "forward_inputs": {"obs_state": obs_b1},
        "final_forward_inputs": {"obs_state": final_b1},
    }
    actor._recompute_prev_values_if_missing(batch)
    assert log[0] == "reload" and actor.model.training is True
    assert batch["prev_values"].shape == (3, 1, 1)
    assert torch.allclose(batch["prev_values"][:, 0, 0], torch.tensor([3.0, 5.0, 15.0]))
    advantages, returns = compute_gae_advantages_and_returns(
        rewards=batch["rewards"],
        dones=batch["dones"],
        values=batch["prev_values"],
        gamma=0.99,
        gae_lambda=0.95,
        normalize_advantages=False,
    )
    assert advantages.shape == (2, 1, 1) and torch.isfinite(returns).all()

    # Terminal step fills zero bootstrap without final_forward_inputs; nonterminal without it raises
    term_batch = {
        "rewards": torch.ones((2, 2, 1)),
        "dones": torch.tensor(
            [[[False], [False]], [[False], [False]], [[True], [True]]]
        ),
        "forward_inputs": {"obs_state": torch.ones(2, 2, 4)},
    }
    actor._recompute_prev_values_if_missing(term_batch)
    assert torch.equal(term_batch["prev_values"][-1], torch.zeros(2, 1))

    nonterm_missing = {
        "rewards": torch.ones((2, 1, 1)),
        "dones": torch.zeros((3, 1, 1), dtype=torch.bool),
        "forward_inputs": {"obs_state": obs_b1},
    }
    with pytest.raises(ValueError, match="final_forward_inputs"):
        actor._recompute_prev_values_if_missing(nonterm_missing)
    assert actor.model.training is True
