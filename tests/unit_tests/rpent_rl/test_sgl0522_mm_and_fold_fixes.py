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

"""Regression tests for SGLang 0.5.22 MM transport, AlignedQwenVLProcessor cache,
and SessionServer fold_continuous_turns fixes."""

from __future__ import annotations

import asyncio
import pickle
import sys
import types
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf

from rlinf.data.schema.reasoning_results import (
    DynamicRolloutResult,
    GroupDelivery,
    PayloadRef,
)
from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor
from rlinf.workers.rollout.session_server.assembly import (
    assemble_delivery,
    fold_continuous_turns,
)
from rlinf.workers.rollout.session_server.payload import GroupPayload, PayloadPart


class _FakePayloadChannel:
    def __init__(self, name: str, payloads: dict[int, GroupPayload]):
        self.name = name
        self._payloads = dict(payloads)

    def get(self, key: int):
        return self._payloads[key]

    def remove_key(self, key: int, async_op: bool = False):
        del async_op
        self._payloads.pop(key, None)


def test_fold_continuous_turns_allows_long_prompt_within_seq_length_and_cross_version():
    """Turns whose total seqlen > max_scored_tokens (e.g. 40k > 32k) and that span
    multiple policy weight versions must fold into one row as long as cumulative
    scored assistant tokens <= max_scored_tokens and total len <= runner.seq_length.
    """
    # Turn 0: prompt 20 tokens, resp 3 tokens (v=1 -> v=1), total=23
    # Turn 1: prompt 23+10=33 tokens, resp 3 tokens (v=2 -> v=2), total=36 (> max_scored=10, <= seq_len=64)
    # Turn 2: prompt 36+10=46 tokens, resp 4 tokens (v=2 -> v=3, cross-version!), total=50 (scored 3+3+4=10 <= 10)
    # Turn 3: prompt 50+2=52 tokens, resp 2 tokens (v=3 -> v=3), total=54 (scored 10+2=12 > max_scored=10 -> split!)
    p0_in = list(range(1, 21))
    p0_out = [101, 102, 103]
    p1_in = p0_in + p0_out + list(range(200, 210))
    p1_out = [104, 105, 106]
    p2_in = p1_in + p1_out + list(range(300, 310))
    p2_out = [107, 108, 109, 110]
    p3_in = p2_in + p2_out + [400, 401]
    p3_out = [111, 112]

    payload = GroupPayload(
        group_id=9,
        parts=[
            PayloadPart(
                group_id=9,
                traj_index=0,
                turn_index=0,
                input_ids=p0_in,
                output_ids=p0_out,
                logprobs=[-0.1, -0.2, -0.3],
                version_start=1,
                weight_version=1,
                token_weight_versions=[1, 1, 1],
                finish_reason={"type": "stop"},
            ),
            PayloadPart(
                group_id=9,
                traj_index=0,
                turn_index=1,
                input_ids=p1_in,
                output_ids=p1_out,
                logprobs=[-0.4, -0.5, -0.6],
                version_start=2,
                weight_version=2,
                token_weight_versions=[2, 2, 2],
                finish_reason={"type": "stop"},
            ),
            PayloadPart(
                group_id=9,
                traj_index=0,
                turn_index=2,
                input_ids=p2_in,
                output_ids=p2_out,
                logprobs=[-0.7, -0.8, -0.9, -1.0],
                version_start=2,
                weight_version=3,
                token_weight_versions=[2, 2, 3, 3],
                finish_reason={"type": "stop"},
            ),
            PayloadPart(
                group_id=9,
                traj_index=0,
                turn_index=3,
                input_ids=p3_in,
                output_ids=p3_out,
                logprobs=[-1.1, -1.2],
                version_start=3,
                weight_version=3,
                token_weight_versions=[3, 3],
                finish_reason={"type": "stop"},
            ),
            PayloadPart(
                group_id=9,
                traj_index=-1,
                turn_index=-1,
                input_ids=[],
                output_ids=[],
                logprobs=None,
                version_start=1,
                weight_version=3,
                finish_reason={},
                last=True,
                rewards=[1.0],
                verdicts={
                    0: {
                        "kept_lens": {0: 3, 1: 3, 2: 4, 3: 2},
                        "continues_prev": [False, True, True, True],
                        "is_end": {0: False, 1: False, 2: False, 3: True},
                        "not_training": {},
                        "masked_turns": {},
                        "extra_fields_train": {"idx_to_sub_traj": [0, 0, 0, 0]},
                    }
                },
            ),
        ],
    )
    ch = _FakePayloadChannel("payload_0", {9: payload})
    delivery = GroupDelivery(
        group_id=9,
        task_name="robolab",
        payload_ref=PayloadRef(locator="channel://payload_0", key=9),
    )
    cfg = OmegaConf.create(
        {
            "runner": {"seq_length": 64},
            "agentloop": {"max_scored_tokens": 10},
            "algorithm": {"recompute_logprobs": True},
            "rollout": {"return_logprobs": True},
            "session_server": {"fold_continuous_turns": True},
        }
    )

    folded = assemble_delivery(delivery, [ch], cfg)
    assert folded.num_sequence == 2
    assert (
        len(folded.input_ids[0]) == 50
    )  # Exceeded max_scored_tokens=10, still folded!
    assert sum(folded.response_mask[0]) == 10
    assert len(folded.input_ids[1]) == 54
    assert sum(folded.response_mask[1]) == 2
    assert folded.version_start == [1, 3]
    assert folded.version_end == [3, 3]
    assert folded.extra_fields_turn["generate_calls"] == [3, 1]
    assert folded.extra_fields_turn["cross_version_calls"] == [1, 0]
    assert folded.extra_fields_turn["rollout_weight_versions"] == [
        [1, 1, 1, 2, 2, 2, 2, 2, 3, 3],
        [3, 3],
    ]

    # Verify MAMegatronActor staleness extraction consumes folded multi-version rows cleanly
    actor = MAMegatronActor.__new__(MAMegatronActor)
    records = actor._extract_versioned_trajectory_records([folded])
    assert records is not None and len(records) == 1
    rec = records[0]
    assert rec.earliest_version == 1
    assert rec.completion_version == 3
    assert rec.generated_tokens == 12
    assert rec.call_count == 4
    assert rec.cross_version_calls == 1
    assert rec.sampled_token_version_sum == sum([1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3])


def test_fold_continuous_turns_respects_max_seq_length():
    """Folding still splits if total sequence length exceeds runner.seq_length."""
    res = DynamicRolloutResult(
        num_sequence=2,
        group_size=1,
        idx_to_traj=[0, 0],
        prompt_lengths=[10, 20],
        response_lengths=[2, 2],
        input_ids=[list(range(12)), list(range(12)) + list(range(100, 110))],
        is_end=[False, True],
        rewards=[1.0, 1.0],
        version_start=[1, 1],
        version_end=[1, 1],
        extra_fields_train={"idx_to_sub_traj": [0, 0]},
    )
    # Total len of turn 1 is 22 > max_seq_length=20 -> must NOT fold
    split_res = fold_continuous_turns(res, max_seq_length=20, max_scored_tokens=100)
    assert split_res.num_sequence == 2
    # With max_seq_length=24 -> folds into 1
    merged_res = fold_continuous_turns(res, max_seq_length=24, max_scored_tokens=100)
    assert merged_res.num_sequence == 1


def test_detach_shared_storage_feature_breaks_quadratic_pickle_explosion():
    """Shared-storage tensor slices must be cloned so N items pickle in O(N), not O(N^2)."""
    from rlinf.hybrid_engines.sglang.multimodal.processors.qwen_vl import (
        _detach_shared_storage_feature,
    )

    # 20 slices of a single contiguous tensor (mimics SGLang _slice_value)
    big = torch.randn(20 * 128, 64, dtype=torch.float32)
    slices = [big[i * 128 : (i + 1) * 128].contiguous() for i in range(20)]
    raw_pickle_bytes = len(pickle.dumps(slices))
    true_bytes = big.numel() * big.element_size()
    # Demonstrate the quadratic bug: raw slices pickle ~20x larger than true data
    assert raw_pickle_bytes > true_bytes * 10

    detached = [_detach_shared_storage_feature(s) for s in slices]
    detached_pickle_bytes = len(pickle.dumps(detached))
    assert detached_pickle_bytes < true_bytes * 1.15
    for orig, det in zip(slices, detached, strict=True):
        assert torch.equal(orig, det)
        assert det.untyped_storage().nbytes() == det.numel() * det.element_size()

    # Already-independent contiguous tensor is returned without redundant copy
    indep = torch.randn(128, 64, dtype=torch.float32)
    assert _detach_shared_storage_feature(indep) is indep


def test_cache_blocking_kwargs_allows_sglang_0522_metadata_kwargs():
    """SGLang 0.5.22 passes audio_data=None and max_req_input_len=N; neither may disable cache."""
    from rlinf.hybrid_engines.sglang.multimodal.processors.qwen_vl import (
        _DEFAULT_ALIGNED_ITEM_CACHE_MAX_ITEMS,
        _cache_blocking_kwargs,
        _resolve_aligned_cache_max_items,
    )

    assert _DEFAULT_ALIGNED_ITEM_CACHE_MAX_ITEMS >= 3072
    assert _cache_blocking_kwargs({}) == {}
    assert (
        _cache_blocking_kwargs({"audio_data": None, "max_req_input_len": 65536}) == {}
    )
    assert _cache_blocking_kwargs({"audio_data": [], "max_req_input_len": 65536}) == {}
    assert _cache_blocking_kwargs(
        {"audio_data": [b"wav"], "max_req_input_len": 65536}
    ) == {"audio_data": [b"wav"]}
    assert _cache_blocking_kwargs({"custom_resize": 224}) == {"custom_resize": 224}
    assert _resolve_aligned_cache_max_items() == _DEFAULT_ALIGNED_ITEM_CACHE_MAX_ITEMS


def test_aligned_qwen_vl_processor_caches_with_sglang_0522_kwargs(monkeypatch):
    """End-to-end check that AlignedQwenVLProcessor hits _aligned_item_cache across turns
    even when SGLang 0.5.22 passes audio_data=None and max_req_input_len=65536."""
    from rlinf.hybrid_engines.sglang.multimodal.aligned import (
        encode_span_tagged_image_data,
    )
    from rlinf.hybrid_engines.sglang.multimodal.processors import qwen_vl as qvl_mod

    if not qvl_mod._HAS_QWEN_VL_PROCESSOR:
        pytest.skip("sglang QwenVLImageProcessor not installed in this environment")

    @dataclass
    class _FakeMMItem:
        feature: torch.Tensor
        offsets: list[tuple[int, int]]
        image_grid_thw: torch.Tensor
        model_specific_data: dict[str, Any] = field(default_factory=dict)
        hash: int | None = None
        pad_value: int | None = None

        def set_pad_value(self):
            self.hash = 12345
            self.pad_value = 999

    @dataclass
    class _FakeNativeOut:
        input_ids: list[int]
        mm_items: list[_FakeMMItem]
        mrope_positions: torch.Tensor | None = None
        mrope_position_delta: torch.Tensor | None = None

    super_calls: list[list[bytes]] = []

    async def _fake_super_process(self, image_data, input_text, request_obj, **kwargs):
        del input_text, request_obj, kwargs
        super_calls.append(list(image_data))
        # Deliberately return shared-storage views (like SGLang _slice_value)
        n = len(image_data)
        big = torch.arange(n * 8 * 4, dtype=torch.float32).reshape(n * 8, 4)
        items = [
            _FakeMMItem(
                feature=big[i * 8 : (i + 1) * 8],
                offsets=[(i * 2, i * 2 + 1)],
                image_grid_thw=torch.tensor([[1, 2, 4]], dtype=torch.long),
                model_specific_data={"image_grid_thw": torch.tensor([[1, 2, 4]])},
            )
            for i in range(n)
        ]
        return _FakeNativeOut(input_ids=[], mm_items=items)

    monkeypatch.setattr(
        qvl_mod.QwenVLImageProcessor, "process_mm_data_async", _fake_super_process
    )

    from sglang.srt.layers.rotary_embedding import MRotaryEmbedding

    monkeypatch.setattr(
        MRotaryEmbedding,
        "get_rope_index",
        staticmethod(
            lambda **kw: (
                torch.zeros((3, 1, kw["input_ids"].shape[1]), dtype=torch.long),
                torch.zeros((1, 1), dtype=torch.long),
            )
        ),
    )

    proc = qvl_mod.AlignedQwenVLProcessor.__new__(qvl_mod.AlignedQwenVLProcessor)
    proc._init_aligned_state()
    proc.vision_start_token_id = 10
    proc.IM_TOKEN_ID = 11
    proc.vision_end_token_id = 12
    proc._spatial_merge_size = 2
    proc.hf_config = types.SimpleNamespace(
        vision_config=types.SimpleNamespace(spatial_merge_size=2)
    )
    proc.model_type = "qwen3_5"
    proc.mm_tokens = types.SimpleNamespace(video_token_id=13)
    proc._tokenizer = types.SimpleNamespace(decode=lambda ids: "x" * len(ids))

    req_obj = types.SimpleNamespace(
        sampling_params={}, video_data=None, audio_data=None
    )

    # Turn 0: 1 image -> cache miss (1 image processed)
    ids0 = [1, 10, 11, 11, 12, 2]
    img_data0 = encode_span_tagged_image_data([b"img_a"], [[2, 4]])
    out0 = asyncio.run(
        proc.process_mm_data_async(
            image_data=img_data0,
            input_text=ids0,
            request_obj=req_obj,
            audio_data=None,
            max_req_input_len=65536,
        )
    )
    assert len(super_calls) == 1 and super_calls[0] == [b"img_a"]
    assert len(out0.mm_items) == 1

    # Turn 1: historical img_a + new img_b -> ONLY img_b processed (img_a cache HIT!)
    ids1 = [1, 10, 11, 11, 12, 2, 10, 11, 11, 12, 3]
    img_data1 = encode_span_tagged_image_data([b"img_a", b"img_b"], [[2, 4], [7, 9]])
    out1 = asyncio.run(
        proc.process_mm_data_async(
            image_data=img_data1,
            input_text=ids1,
            request_obj=req_obj,
            audio_data=None,
            max_req_input_len=65536,
        )
    )
    assert len(super_calls) == 2 and super_calls[1] == [b"img_b"]
    assert len(out1.mm_items) == 2
    for it in out1.mm_items:
        assert (
            it.feature.untyped_storage().nbytes()
            == it.feature.numel() * it.feature.element_size()
        )


def test_mm_shm_wrap_and_unwrap_enabled_under_skip_tokenizer_init(monkeypatch):
    """Our mm_shm wrappers must enable SHM transport when skip_tokenizer_init=True on
    single-node deployments, and still respect default (multi-node) transport and opt-out."""
    from rlinf.hybrid_engines.sglang.common import mm_shm

    # Build lightweight fake sglang modules so test works both with and without sglang installed
    class _FakeShmPtr:
        def __init__(self, tensor: torch.Tensor):
            self.tensor = tensor.clone()

    class _FakeItem:
        def __init__(self, feature: torch.Tensor):
            self.feature = feature
            self.precomputed_embeddings = None
            self.hash = 77

    class _FakeMMOut:
        def __init__(self, items):
            self.mm_items = items

    class _FakeReq:
        def __init__(self, mm_inputs):
            self.mm_inputs = mm_inputs

    class _FakeBatchReq:
        def __init__(self, batch):
            self.batch = batch

    is_default = {"val": False}
    fake_mm_utils = types.ModuleType("sglang.srt.managers.mm_utils")
    fake_mm_utils._get_is_default_transport = lambda: is_default["val"]
    fake_mm_utils._wrap_tensor_or_list = lambda t, precomputed_hash=None: _FakeShmPtr(t)
    fake_mm_utils._unwrap_tensor_or_list = (
        lambda p: p.tensor if isinstance(p, _FakeShmPtr) else p
    )
    fake_mm_utils.wrap_shm_features = lambda obj: obj
    fake_mm_utils.unwrap_shm_features = lambda obj: obj

    fake_io = types.ModuleType("sglang.srt.managers.io_struct")
    fake_io.BaseBatchReq = _FakeBatchReq
    fake_io.TokenizedGenerateReqInput = _FakeReq
    fake_io.TokenizedEmbeddingReqInput = _FakeReq

    fake_sb = types.ModuleType("sglang.srt.managers.schedule_batch")
    fake_sb.MultimodalProcessorOutput = _FakeMMOut
    fake_sb.MultimodalInputs = _FakeMMOut

    fake_managers = types.ModuleType("sglang.srt.managers")
    fake_managers.mm_utils = fake_mm_utils
    fake_managers.io_struct = fake_io
    fake_managers.schedule_batch = fake_sb

    monkeypatch.setitem(sys.modules, "sglang.srt.managers", fake_managers)
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.mm_utils", fake_mm_utils)
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.io_struct", fake_io)
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.schedule_batch", fake_sb)
    monkeypatch.delenv("RLINF_DISABLE_SGLANG_MM_SHM", raising=False)

    assert mm_shm.supports_mm_shm_patch() is True

    t0 = torch.randn(4, 4)
    req = _FakeReq(_FakeMMOut([_FakeItem(t0)]))
    mm_shm.wrap_shm_features(req)
    assert isinstance(req.mm_inputs.mm_items[0].feature, _FakeShmPtr)

    mm_shm.unwrap_shm_features(_FakeBatchReq([req]))
    assert isinstance(req.mm_inputs.mm_items[0].feature, torch.Tensor)
    assert torch.equal(req.mm_inputs.mm_items[0].feature, t0)

    # Multi-node (default transport) must stay inline
    is_default["val"] = True
    req2 = _FakeReq(_FakeMMOut([_FakeItem(t0)]))
    mm_shm.wrap_shm_features(req2)
    assert isinstance(req2.mm_inputs.mm_items[0].feature, torch.Tensor)

    # Explicit opt-out env var must stay inline
    is_default["val"] = False
    monkeypatch.setenv("RLINF_DISABLE_SGLANG_MM_SHM", "1")
    assert mm_shm.supports_mm_shm_patch() is False
    req3 = _FakeReq(_FakeMMOut([_FakeItem(t0)]))
    mm_shm.wrap_shm_features(req3)
    assert isinstance(req3.mm_inputs.mm_items[0].feature, torch.Tensor)


# ---------------------------------------------------------------------------
# Fix 5: SessionPayload channels stay colocated on each SessionServer's node
# ---------------------------------------------------------------------------


def test_async_agent_runner_pins_session_payload_channels_to_server_node_ranks(
    monkeypatch,
):
    import rlinf.runners.async_agent_runner as runner_mod
    import rlinf.workers.rollout.session_server.payload as payload_mod
    from rlinf.scheduler.cluster.utils import resolve_colocation_node_rank
    from rlinf.scheduler.worker.worker_group import WorkerGroup

    # Build 16 WorkerGroup stubs launched onto non-trivial node ranks (matching
    # a 16-node cluster) BEFORE WorkerManager has registered any remote actor.
    node_ranks = [0, 7, 2, 15, 4, 1, 9, 12, 3, 14, 6, 8, 10, 5, 13, 11]
    servers = []
    for idx, node_rank in enumerate(node_ranks):
        grp = WorkerGroup.__new__(WorkerGroup)
        grp._worker_group_name = f"SessionServer_{idx}"
        grp._placements = [SimpleNamespace(rank=0, cluster_node_rank=node_rank)]
        grp._placement_strategy = None
        grp._cluster = None
        servers.append(grp)

    # Simulate the async-launch race: WorkerManager returns None because the
    # remote SessionServer actors have not finished __init__ yet.
    import rlinf.scheduler.manager as manager_mod

    monkeypatch.setattr(
        manager_mod.WorkerManager,
        "get_proxy",
        staticmethod(lambda: SimpleNamespace(get_worker_info=lambda _addr: None)),
    )

    # Belt #1: resolve_colocation_node_rank resolves synchronously from _placements.
    for grp, expected_node in zip(servers, node_ranks):
        assert grp.get_node_rank(0) == expected_node
        assert resolve_colocation_node_rank([grp]) == expected_node

    # Belt #2: AsyncAgentRunner passes explicit node_rank to create_payload_channels
    # so all 16 * 4 = 64 SessionPayload channels distribute 4-per-node across h1..h16.
    created: list[tuple[str, int | None]] = []

    def _fake_channel_create(name, *args, node_rank=None, **kwargs):
        created.append((name, node_rank))
        return SimpleNamespace(name=name, node_rank=node_rank)

    monkeypatch.setattr(
        payload_mod.Channel, "create", staticmethod(_fake_channel_create)
    )
    monkeypatch.setattr(
        runner_mod.Channel, "create", staticmethod(_fake_channel_create)
    )

    def _fake_super_init(
        self,
        cfg,
        placement,
        train_dataset,
        val_dataset,
        rollout,
        inference,
        actor,
        reward,
        agent_loop,
        tool_workers,
        solid_rollouts,
    ):
        self.cfg = cfg
        self.component_placement = placement
        self.global_steps = 0

    monkeypatch.setattr(runner_mod.AgentRunner, "__init__", _fake_super_init)

    cfg = OmegaConf.create(
        {
            "algorithm": {"recompute_logprobs": True},
            "rollout": {"pause_mode": "pause"},
            "session_server": {"payload_shards": 4},
        }
    )
    placement = SimpleNamespace(
        is_disaggregated=False,
        is_collocated=True,
        rollout_num_model_instances=32,
    )

    runner = runner_mod.AsyncAgentRunner(
        cfg=cfg,
        placement=placement,
        train_dataset=None,
        val_dataset=None,
        rollout=None,
        inference=None,
        actor=None,
        reward=None,
        agent_loop=None,
        rollout_buffer=None,
        session_servers=servers,
        session_router=None,
    )

    payload_creations = [
        (name, nr) for name, nr in created if name.startswith("SessionPayload-")
    ]
    assert len(payload_creations) == 64
    assert len(runner._session_payload_channels) == 16

    per_node_counts: dict[int, int] = {}
    for server_idx, expected_node in enumerate(node_ranks):
        shard_channels = runner._session_payload_channels[server_idx]
        assert len(shard_channels) == 4
        for shard_idx, ch in enumerate(shard_channels):
            assert ch.name == f"SessionPayload-{server_idx}_{shard_idx}"
            assert ch.node_rank == expected_node
            per_node_counts[ch.node_rank] = per_node_counts.get(ch.node_rank, 0) + 1

    assert per_node_counts == dict.fromkeys(range(16), 4)


def test_sgl_scheduler_stream_output_generation_survives_patcher_rebinding(monkeypatch):
    """After Patcher rewrites module-level _Scheduler to Scheduler, delegating via super() must not recurse."""
    from rlinf.hybrid_engines.sglang.common import sgl_scheduler as sched_mod

    base_cls = sched_mod.Scheduler.__mro__[1]
    seen: list[tuple[Any, Any, Any, dict[str, Any]]] = []

    def _fake_parent(self, reqs, return_logprob, skip_req=None, **kwargs):
        seen.append((reqs, return_logprob, skip_req, kwargs))
        return "delegated"

    monkeypatch.setattr(
        base_cls, "stream_output_generation", _fake_parent, raising=False
    )
    # Simulate Patcher.apply() rewriting module-global _Scheduler -> Scheduler
    monkeypatch.setattr(sched_mod, "_Scheduler", sched_mod.Scheduler)

    inst = sched_mod.Scheduler.__new__(sched_mod.Scheduler)
    inst.patch_return_output_ids = False
    assert (
        inst.stream_output_generation(["r1"], True, skip_req=None, is_idle_batch=False)
        == "delegated"
    )
    assert seen == [(["r1"], True, None, {"is_idle_batch": False})]
