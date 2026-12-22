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
from contextlib import nullcontext

import pytest
import torch
from omegaconf import OmegaConf
from torch.multiprocessing.reductions import reduce_tensor

from rlinf.utils.distributed import (
    _expandable_segments_requested,
    pack_collocated_ipc_state_dict,
    unpack_collocated_ipc_state_dict,
)
from rlinf.utils.multimodal import MultimodalBatchPreparer
from rlinf.workers.rollout.session_server.multimodal import (
    MultimodalSessionContext,
    _choose_literal_sentinel,
    attach_multimodal_forward_params,
)


def test_deferred_minibatch_recompute_guards_and_flow(monkeypatch):
    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

    actor = object.__new__(MAMegatronActor)
    base_cfg = {
        "algorithm": {
            "recompute_logprobs": True,
            "adv_type": "grpo_dynamic",
            "reinpp_kl_beta": 0.0,
            "group_size": 2,
            "n_minibatches": 2,
            "normalize_advantages": False,
            "shuffle_rollout": False,
            "use_valid_token_scale": False,
        },
        "critic": {"use_critic_model": False},
        "data": {"rollout_batch_size": 2},
        "actor": {
            "seed": 42,
            "micro_batch_size": 1,
            "model": {"attention_dropout": 0.0, "hidden_dropout": 0.0},
            "multimodal": {"cleanup_after_step": False},
        },
    }
    sample = {
        "input_ids": [torch.tensor([1, 2, 3, 4]) for _ in range(4)],
        "attention_mask": [torch.ones(4, dtype=torch.bool) for _ in range(4)],
        "position_ids": [torch.arange(4) for _ in range(4)],
        "response_mask": [torch.tensor([False, False, True, True]) for _ in range(4)],
        "prompt_lengths": torch.tensor([2, 2, 2, 2]),
        "response_lengths": torch.tensor([2, 2, 2, 2]),
        "rollout_logprobs": [torch.tensor([0.0, 0.0, -0.5, -0.4]) for _ in range(4)],
        "rewards": torch.tensor([[1.0], [0.0], [1.0], [0.0]]),
        "idx_to_traj": [0, 1, 2, 3],
    }

    actor.cfg = OmegaConf.create(base_cfg)
    assert actor._can_defer_minibatch_recompute(sample) is True

    # Negative guards: dropout > 0, critic enabled, or nonzero kl beta must disable deferral.
    actor.cfg.actor.model.hidden_dropout = 0.1
    assert actor._can_defer_minibatch_recompute(sample) is False
    actor.cfg.actor.model.hidden_dropout = 0.0
    actor.cfg.algorithm.reinpp_kl_beta = 0.01
    assert actor._can_defer_minibatch_recompute(sample) is False
    actor.cfg.algorithm.reinpp_kl_beta = 0.0
    actor.cfg.critic.use_critic_model = True
    assert actor._can_defer_minibatch_recompute(sample) is False
    actor.cfg.critic.use_critic_model = False

    # Trace full run_training: inference_step runs only on mb >= 1, mb 0 reuses curr_logprobs.
    events: list[tuple] = []
    actor.is_running = True
    actor.pack_traj = False
    actor.num_train_steps = 2
    actor.role_cfg = actor.cfg.actor
    actor.loss_scale_fns = []
    actor.use_profiler = False
    actor.enable_dp_load_balance = False
    actor.is_data_io_rank = True
    actor.torch_platform = type(
        "P", (), {"current_device": staticmethod(lambda: "cpu")}
    )()
    monkeypatch.setattr(
        MAMegatronActor, "device_lock", property(lambda _self: nullcontext())
    )
    actor.worker_timer = lambda *_a, **_kw: nullcontext()
    actor.get_step_batch = lambda _ch: (sample, [])
    actor.onload_model_weights_and_grad = lambda load_grad=True: events.append(
        ("onload", load_grad)
    )
    actor.compute_advantages_and_returns = lambda b: {
        **b,
        "advantages": [torch.zeros(4) for _ in b["input_ids"]],
    }
    actor.get_rollout_metrics_group = lambda _b: None
    actor._compute_rollout_metrics = lambda _b, _g: {}
    actor._compute_staleness_metrics = lambda _r, _v, _g: None
    actor._restore_source_normalization = lambda _b, _c: None
    actor._dummy_row_len = lambda: 1
    actor._load_weight_and_optimizer = lambda: events.append(("load_full",))
    actor._training_setup = lambda: events.append(("train_setup",))
    actor._gather_weights_among_dp = lambda: None

    def _fake_infer(infer_batch):
        events.append(("infer", len(infer_batch["input_ids"])))
        return [torch.full((4,), -0.25) for _ in infer_batch["input_ids"]]

    def _fake_train(mb):
        events.append(
            ("train", actor._reuse_curr_logprobs_as_old, "recomputed_logprobs" in mb)
        )
        return {"actor/final_loss": 0.1}

    actor.inference_step = _fake_infer
    actor.training_step = _fake_train

    monkeypatch.setattr(
        "rlinf.workers.actor.ma_megatron_actor_worker.clear_memory", lambda: None
    )
    monkeypatch.setattr(
        "rlinf.workers.actor.ma_megatron_actor_worker.parallel_state.get_data_parallel_world_size",
        lambda: 1,
    )
    monkeypatch.setattr(
        "rlinf.workers.actor.ma_megatron_actor_worker.parallel_state.get_data_parallel_rank",
        lambda: 0,
    )
    monkeypatch.setattr(
        "rlinf.workers.actor.ma_megatron_actor_worker.parallel_state.get_data_parallel_group",
        lambda: None,
    )
    monkeypatch.setattr(
        "rlinf.workers.actor.ma_megatron_actor_worker.configure_batch_sizes",
        lambda **_kw: None,
    )
    monkeypatch.setattr(
        "rlinf.workers.actor.ma_megatron_actor_worker.get_num_microbatches",
        lambda: 2,
    )
    monkeypatch.setattr(
        "rlinf.workers.actor.ma_megatron_actor_worker.torch.distributed.get_rank",
        lambda: 0,
    )

    _rm, tm = MAMegatronActor.run_training(actor, input_channel=None)
    assert len(tm) == 2
    assert events == [
        ("onload", False),
        ("infer", 2),
        ("load_full",),
        ("train_setup",),
        ("train", True, False),
        ("train", False, True),
    ]
    assert actor._reuse_curr_logprobs_as_old is False


def test_pack_and_unpack_collocated_ipc_state_dict(monkeypatch):
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    assert _expandable_segments_requested() is True
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:False")
    assert _expandable_segments_requested() is False

    src = {
        "w_bf16": torch.randn(4, 8, dtype=torch.bfloat16),
        "b_fp32": torch.randn(8, dtype=torch.float32),
        "empty": torch.empty((0, 4), dtype=torch.bfloat16),
    }
    wire, staging = pack_collocated_ipc_state_dict(src)
    assert len(staging) == 2
    unpacked, owners = unpack_collocated_ipc_state_dict(wire, torch.device("cpu"))
    rebuilt = dict(unpacked)
    assert set(rebuilt.keys()) == set(src.keys())
    for k, expected in src.items():
        assert rebuilt[k].shape == expected.shape
        assert rebuilt[k].dtype == expected.dtype
        assert torch.equal(rebuilt[k], expected)
    owners.clear()

    # Legacy per-tensor reduce_tensor dict remains supported.
    legacy = {k: reduce_tensor(v) for k, v in src.items()}
    legacy_unpacked, legacy_owners = unpack_collocated_ipc_state_dict(
        legacy, torch.device("cpu")
    )
    for k, v in legacy_unpacked:
        assert torch.equal(v, src[k])
    legacy_owners.clear()


def test_session_server_sentinel_cache_and_b64_fast_path():
    raw = b"\x89PNG\r\n\x1a\nfake_image_bytes"
    b64 = base64.b64encode(raw).decode("ascii")
    url = f"data:image/png;base64,{b64}"
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Contains __rlinf_lit_imgpad_0__ literal"},
                {"type": "image_url", "image_url": {"url": url}},
            ],
        }
    ]
    assert _choose_literal_sentinel(messages) == "__rlinf_lit_imgpad_1__"

    ctx = object.__new__(MultimodalSessionContext)
    ctx._url_cache = type(
        MultimodalSessionContext.__dataclass_fields__["_url_cache"].default_factory()
    )()
    ctx._url_cache_lock = MultimodalSessionContext.__dataclass_fields__[
        "_url_cache_lock"
    ].default_factory()
    imgs1, dig1, b64s1 = ctx._extract_chat_images_cached(messages)
    imgs2, dig2, b64s2 = ctx._extract_chat_images_cached(messages)
    assert imgs1 == [raw] and imgs2[0] is imgs1[0]
    assert dig1 == dig2 and b64s1 == [b64] and b64s2 == [b64]

    fwd_fast = {"sampling_params": {}}
    fwd_slow = {"sampling_params": {}}
    attach_multimodal_forward_params(fwd_fast, [[2, 6]], imgs1, raw_b64s=b64s1)
    attach_multimodal_forward_params(fwd_slow, [[2, 6]], imgs1)
    assert fwd_fast["image_data"] == fwd_slow["image_data"]


def test_multimodal_preparer_prefetch_aligned_fallback(monkeypatch):
    preparer = MultimodalBatchPreparer(
        "dummy-model", prefetch_batches=2, prefetch_bytes=1024 * 1024
    )
    sentinel = {"pixel_values": torch.zeros(1)}
    monkeypatch.setattr(
        "rlinf.utils.multimodal.materialize_multimodal_inputs",
        lambda *_a, **_kw: sentinel,
    )
    aligned_batch = {
        "input_ids": [torch.tensor([1, 2, 3])],
        "attention_mask": [torch.ones(3, dtype=torch.bool)],
        "multi_modal_inputs": [{"mm_token_type_ids": torch.tensor([0, 1, 0])}],
    }
    with preparer.iterator_context(iter([aligned_batch])) as it:
        yielded = next(it)
        assert "_prepared_multimodal_inputs" not in yielded
        out = preparer.for_forward(yielded, "cpu")
        assert out is sentinel

    with pytest.raises(ValueError, match="Invalid"):
        attach_multimodal_forward_params(
            {"sampling_params": {}}, [[5, 3]], [b"x"], raw_b64s=["eA=="]
        )
