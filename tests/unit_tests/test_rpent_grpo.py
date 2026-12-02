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

"""Unit tests for RLinf RPent GRPO agent loop, runner, and Qwen3.5 convertor."""

from __future__ import annotations

import hashlib
import inspect
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from rlinf.agents.rpent import (
    SimulatorBatchSampler,
    episode_task,
    merge_prefix_turns,
    mixed_simulators,
)
from rlinf.runners.rpent_runner import _aggregate_metrics
from rlinf.utils.convertor.utils import Qwen35Convertor
from rlinf.workers.agent.agent_loop import AgentLoopOutput


def test_episode_task_parsing():
    raw = '{"environment": "libero", "suite": "libero_goal", "task": 0, "seed": 1}'
    assert episode_task(raw)["environment"] == "libero"
    assert episode_task([raw])["seed"] == 1
    with pytest.raises(ValueError):
        episode_task([raw, raw])


def test_merge_prefix_turns_respects_chain_and_budget():
    t0 = AgentLoopOutput(
        prompt_ids=[1, 2, 3],
        response_ids=[4, 5],
        response_text="a",
        response_logprobs=[-0.1, -0.2],
        response_weight_versions=[0, 0],
        response_images={"k": 0},
        version_start=0,
        version_end=0,
        is_end=False,
        reward_score=1.0,
        extra_fields={"turn_id": 0, "chain_id": 0, "tool_names": ["view_env"]},
    )
    t1 = AgentLoopOutput(
        prompt_ids=[1, 2, 3, 4, 5, 99, 98],
        response_ids=[6, 7],
        response_text="b",
        response_logprobs=[-0.3, -0.4],
        response_weight_versions=[0, 0],
        response_images={"k": 1},
        version_start=0,
        version_end=0,
        is_end=False,
        reward_score=1.0,
        extra_fields={"turn_id": 1, "chain_id": 0, "tool_names": ["act"]},
    )
    t2 = AgentLoopOutput(
        prompt_ids=[1, 2, 77],
        response_ids=[8],
        response_text="c",
        response_logprobs=[-0.5],
        response_weight_versions=[0],
        response_images={"k": 2},
        version_start=0,
        version_end=0,
        is_end=True,
        reward_score=1.0,
        extra_fields={"turn_id": 2, "chain_id": 1, "tool_names": []},
    )
    merged = merge_prefix_turns([t0, t1, t2], max_scored_tokens=16)
    assert len(merged) == 2
    assert merged[0].prompt_ids == [1, 2, 3]
    assert merged[0].response_ids == [4, 5, 99, 98, 6, 7]
    assert merged[0].response_mask == [1, 1, 0, 0, 1, 1]
    assert merged[0].response_logprobs == [-0.1, -0.2, 0.0, 0.0, -0.3, -0.4]
    assert merged[0].response_images == {"k": 1}
    assert merged[0].extra_fields["turn_ids"] == [0, 1]
    assert merged[1].extra_fields["turn_ids"] == [2]

    # Budget split: max_scored_tokens=3 forces t0 and t1 into separate rows.
    split = merge_prefix_turns([t0, t1], max_scored_tokens=3)
    assert len(split) == 2


@pytest.mark.parametrize("second", ["robotwin", "metaworld"])
def test_mixed_simulators_and_sampler_quotas(second):
    cfg = OmegaConf.create(
        {
            "algorithm": {"group_size": 8},
            "data": {"rollout_batch_size": 2, "sampling_batch_size": 4},
            "env": {
                "rpent": {
                    "libero": {
                        "endpoint": "http://127.0.0.1:28561",
                        "train_data_paths": "/tmp/a.jsonl",
                    },
                    second: {
                        "endpoint": "http://127.0.0.1:28562",
                        "train_data_paths": "/tmp/b.jsonl",
                    },
                }
            },
        }
    )
    sims = mixed_simulators(cfg)
    assert set(sims) == {"libero", second}
    assert sims["libero"].rollout_groups == 1
    assert sims["libero"].sampling_groups == 2

    sampler = SimulatorBatchSampler([10, 10], [2, 2], shuffle=True, seed=42)
    batches = list(sampler)
    assert len(batches) == 5
    for batch in batches:
        assert len(batch) == 4
        assert sum(idx < 10 for idx in batch) == 2
        assert sum(idx >= 10 for idx in batch) == 2


def test_aggregate_metrics_and_qwen35_bf16_norm():
    agg = _aggregate_metrics(
        [
            {"__mean__/rpent/success_rate": (1, 1), "__sum__/rpent/episodes": 1},
            {"__mean__/rpent/success_rate": (0, 1), "__sum__/rpent/episodes": 1},
        ]
    )
    assert agg["rpent/success_rate"] == pytest.approx(0.5)
    assert agg["rpent/episodes"] == pytest.approx(2.0)

    import torch

    # Verify Qwen3.5 GDN out_norm weight adds +1.0 in fp32 before casting back to bf16
    compact_src = " ".join(inspect.getsource(Qwen35Convertor).split())
    assert "tensor.float() + 1.0" in compact_src
    assert ").to(tensor.dtype)" in compact_src
    conv = object.__new__(Qwen35Convertor)
    conv.convert_rules = []
    t = torch.tensor([0.001953125, -0.5, 0.25], dtype=torch.bfloat16)
    out = Qwen35Convertor.convert(
        conv, {"decoder.layers.0.self_attention.out_norm.weight": t}
    )
    got = out["model.language_model.layers.0.linear_attn.norm.weight"]
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, (t.float() + 1.0).to(torch.bfloat16))


@pytest.mark.parametrize("second", ["robotwin", "metaworld"])
def test_validate_sim_pool_capacity(second):
    from rlinf.agents.rpent.simulators import SimulatorSpec
    from rlinf.runners.rpent_runner import validate_sim_pool_capacity

    sims = {
        "libero": SimulatorSpec(
            "libero", "http://127.0.0.1:28561", "/tmp/a.jsonl", 1, 2
        ),
        second: SimulatorSpec(second, "http://127.0.0.1:28562", "/tmp/b.jsonl", 1, 2),
    }

    # Exact capacity succeeds with uncapped client
    statuses = validate_sim_pool_capacity(
        simulators=sims,
        default_endpoint=None,
        sampling_groups=4,
        group_size=8,
        num_agent_workers=4,
        episodes_per_worker=None,
        fetch_health=lambda ep: {"ok": True, "workers_total": 16, "workers_idle": 16},
    )
    assert statuses["libero"]["workers_total"] == 16
    assert statuses[second]["required"] == 16

    # Undersized simulator pool fails fast
    with pytest.raises(RuntimeError, match="workers_total=10"):
        validate_sim_pool_capacity(
            simulators=sims,
            default_endpoint=None,
            sampling_groups=4,
            group_size=8,
            num_agent_workers=4,
            episodes_per_worker=None,
            fetch_health=lambda ep: {
                "ok": True,
                "workers_total": 10,
                "workers_idle": 10,
            },
        )

    # Throttling client episodes_per_worker fails fast
    with pytest.raises(RuntimeError, match="episodes_per_worker=4"):
        validate_sim_pool_capacity(
            simulators=sims,
            default_endpoint=None,
            sampling_groups=4,
            group_size=8,
            num_agent_workers=4,
            episodes_per_worker=4,
            fetch_health=lambda ep: {
                "ok": True,
                "workers_total": 16,
                "workers_idle": 16,
            },
        )


def test_zero_base64_conversation_history_and_local_staging():

    from rlinf.agents.rpent.agent_loop import (
        _BINARY_EXECUTE_MEDIA_TYPE,
        _unpack_execute_response,
    )
    from rlinf.agents.rpent.history import AppendOnlyHistory, EpisodeConversation
    from rlinf.hybrid_engines.sglang.multimodal.replay import stage_local_images

    class _FakeInnerTok:
        def convert_tokens_to_ids(self, tok: str) -> int:
            return 999 if tok == "<|image_pad|>" else 1

        def __call__(self, text: str, add_special_tokens: bool = False):
            # Map each <|image_pad|> marker to token 999, words to dummy tokens
            ids = []
            for part in text.split():
                ids.append(
                    999 if "<|image_pad|>" in part else (abs(hash(part)) % 100 + 10)
                )
            return {"input_ids": ids}

    class _FakeAgenticTok:
        def __init__(self):
            self.tokenizer = _FakeInnerTok()

        def apply_chat_template(
            self, messages, tools=None, tokenize=False, add_generation_prompt=True
        ):
            chunks = []
            for m in messages:
                c = m.get("content", "")
                if isinstance(c, list):
                    for part in c:
                        if part.get("type") == "image_url":
                            chunks.append("<|image_pad|>")
                        else:
                            chunks.append(part.get("text", ""))
                else:
                    chunks.append(str(c))
            return " ".join(chunks)

        def render_incremental(self, delta_msgs):
            text = self.apply_chat_template(delta_msgs)
            return self.tokenizer(text)["input_ids"]

        def join_increment(self, prefix_ids, increment):
            return [*prefix_ids, *increment]

    png1 = b"\x89PNG\r\n\x1a\nfake1"
    png2 = b"\x89PNG\r\n\x1a\nfake2"
    conv = EpisodeConversation(
        system_prompt="SYS",
        user_message="USR",
        initial_observation_text="OBS0",
        tools=[],
        environment="libero",
    )
    hist = AppendOnlyHistory(_FakeAgenticTok())

    # Turn 0 (no images)
    m0 = conv.wire_messages()
    r0 = hist.render_turn(m0, conv.tools, conv.images())
    assert r0.images == []
    a0 = {
        "role": "assistant",
        "content": "call",
        "tool_calls": [
            {
                "id": "c0",
                "type": "function",
                "function": {"name": "view_env", "arguments": "{}"},
            }
        ],
    }
    hist.record(m0, conv.tools, r0.input_ids, [42, 43], a0)
    conv.append_assistant(a0)
    conv.append_tool_result(
        tool_name="view_env", tool_call_id="c0", text="ok", images=[png1]
    )

    # Turn 1 (continues prefix, zero base64, raw bytes preserved by identity)
    m1 = conv.wire_messages()
    assert all("base64" not in str(m) for m in m1)
    r1 = hist.render_turn(m1, conv.tools, conv.images())
    assert r1.images == [png1]
    assert r1.images[0] is png1
    assert len(r1.image_spans) == 1
    assert hist.chain_id == 1

    # Turn 2 (adds second image, reuses first raw bytes without copy or decode)
    a1 = {
        "role": "assistant",
        "content": "call2",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "view_env", "arguments": "{}"},
            }
        ],
    }
    hist.record(m1, conv.tools, r1.input_ids, [44], a1)
    conv.append_assistant(a1)
    conv.append_tool_result(
        tool_name="view_env", tool_call_id="c1", text="ok2", images=[png2]
    )
    r2 = hist.render_turn(conv.wire_messages(), conv.tools, conv.images())
    assert r2.images == [png1, png2]
    assert r2.images[0] is png1 and r2.images[1] is png2
    assert hist.chain_id == 1

    # Local staging writes once and returns stable .png file paths
    staged_a = stage_local_images([png1, png2])
    staged_b = stage_local_images([png1, png2])
    assert staged_a == staged_b
    assert all(
        isinstance(p, str) and p.endswith(".png") and Path(p).read_bytes() == raw
        for p, raw in zip(staged_a, [png1, png2])
    )

    # Binary execute unpacker sanity
    import json
    import struct

    meta = {"text": "hi", "done": False, "success": False, "truncated": False}
    meta_b = json.dumps(meta).encode()
    buf = (
        struct.pack("!I", len(meta_b))
        + meta_b
        + struct.pack("!I", 1)
        + struct.pack("!I", len(png1))
        + png1
    )
    got_meta, got_imgs = _unpack_execute_response(buf)
    assert got_meta == meta and got_imgs == [png1]
    assert _BINARY_EXECUTE_MEDIA_TYPE.startswith("application/")


def test_validate_sim_pool_capacity_48gpu_scale() -> None:
    """Verify 48-GPU 384-episode (192 LIBERO + 192 RoboTwin) capacity validation."""
    from rlinf.agents.rpent.simulators import SimulatorSpec
    from rlinf.runners.rpent_runner import validate_sim_pool_capacity

    sims = {
        "libero": SimulatorSpec("libero", "http://127.0.0.1:28561", "a.jsonl", 16, 24),
        "robotwin": SimulatorSpec(
            "robotwin", "http://127.0.0.1:28562", "b.jsonl", 16, 24
        ),
    }
    res = validate_sim_pool_capacity(
        simulators=sims,
        default_endpoint=None,
        sampling_groups=48,
        group_size=8,
        num_agent_workers=32,
        episodes_per_worker=None,
        fetch_health=lambda _ep: {"workers_total": 192, "workers_idle": 192},
    )
    assert res["libero"]["required"] == 192
    assert res["robotwin"]["required"] == 192


def test_rpent_runner_pool_sleep_wake_lifecycle(monkeypatch) -> None:
    """Verify RPentGRPORunner._pool_lifecycle posts /pool/{sleep,wake} to all endpoints."""
    import httpx
    from omegaconf import OmegaConf

    from rlinf.agents.rpent.simulators import SimulatorSpec
    from rlinf.runners.rpent_runner import RPentGRPORunner

    calls: list[str] = []

    class _FakeResp:
        def __init__(self, url: str):
            self.url = url

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            sleeping = self.url.endswith("/sleep")
            return {
                "ok": True,
                "environment": "libero" if "28561" in self.url else "robotwin",
                "workers_target": 192,
                "workers_total": 32 if sleeping else 192,
                "sleeping": sleeping,
            }

    def _fake_post(url, **kwargs):
        calls.append(url)
        return _FakeResp(url)

    monkeypatch.setattr(httpx, "post", _fake_post)

    runner = object.__new__(RPentGRPORunner)
    runner.simulators = {
        "libero": SimulatorSpec("libero", "http://127.0.0.1:28561", "a.jsonl", 16, 24),
        "robotwin": SimulatorSpec(
            "robotwin", "http://127.0.0.1:28562", "b.jsonl", 16, 24
        ),
    }
    runner.cfg = OmegaConf.create(
        {"tools": {"rpent": {"sleep_sim_pools_during_training": True}}}
    )

    assert runner._sleep_pools_enabled() is True
    runner._pool_lifecycle("sleep")
    runner._pool_lifecycle("wake")
    assert set(calls) == {
        "http://127.0.0.1:28561/pool/sleep",
        "http://127.0.0.1:28562/pool/sleep",
        "http://127.0.0.1:28561/pool/wake",
        "http://127.0.0.1:28562/pool/wake",
    }


def test_sglang_multimodal_double_retraction_and_idle_pause(monkeypatch) -> None:
    """Verify multi-retract M-RoPE slicing, late-request parking, and idle pause."""
    pytest.importorskip("sglang")
    from types import SimpleNamespace

    import torch
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.sampling.sampling_params import SamplingParams

    from rlinf.hybrid_engines.sglang.common.sgl_scheduler import Scheduler, _Scheduler

    class _Batch:
        def __init__(self, reqs):
            self.reqs = reqs

        def filter_batch(self, keep_indices):
            self.reqs = [self.reqs[i] for i in keep_indices]

    req = Req(
        "mm-active", "", [1, 2, 3, 4], SamplingParams(max_new_tokens=20), return_logprob=True
    )
    req.output_ids = [10, 11]
    req.output_token_logprobs_val = [-0.2, -0.3]
    req.logprob_start_len = 4
    # Simulate an already-extended M-RoPE tensor from a prior retraction (4 + 2 = 6 cols).
    mm_item = SimpleNamespace(feature=torch.zeros(2, 4), precomputed_embeddings=None, image_grid_thw=None)
    req.multimodal_inputs = SimpleNamespace(
        mrope_positions=torch.arange(6).unsqueeze(0).expand(3, -1).clone(),
        mm_items=[mm_item],
        vision_position_ids=None,
        visible_frame_counts=None,
    )
    late = Req(
        "mm-late", "", [5, 6], SamplingParams(max_new_tokens=20), return_logprob=True
    )

    scheduler = Scheduler.__new__(Scheduler)
    scheduler._parked_requests = None
    scheduler.waiting_queue = []
    scheduler.running_batch = _Batch([req])
    scheduler.last_batch = scheduler.cur_batch = scheduler.chunked_req = None
    scheduler.enable_overlap = False
    scheduler._engine_paused = True
    scheduler.model_config = SimpleNamespace(is_multimodal=False)
    scheduler.offloaded_tags = dict.fromkeys(
        ["weights", "kv_cache", "cuda_graph"], False
    )
    scheduler.is_weight_offloaded = False
    scheduler.weight_reload = "sync"
    scheduler._rlinf_worker = SimpleNamespace(
        torch_platform=SimpleNamespace(synchronize=lambda: None)
    )

    def _retract(self, _request):
        for r in list(self.running_batch.reqs):
            r.reset_for_retract()
            self._add_request_to_queue(r)
        self.running_batch.filter_batch(keep_indices=[])

    monkeypatch.setattr(_Scheduler, "pause_generation", _retract)
    monkeypatch.setattr(
        _Scheduler,
        "flush_cache",
        lambda self: not self.waiting_queue
        and not self.running_batch.reqs
        and self.chunked_req is None,
    )
    monkeypatch.setattr(
        _Scheduler,
        "_add_request_to_queue",
        lambda self, r, is_retracted=False: self.waiting_queue.append(r),
    )
    monkeypatch.setattr(
        _Scheduler,
        "is_fully_idle",
        lambda self: not self.waiting_queue and not self.running_batch.reqs,
    )
    monkeypatch.setattr(
        _Scheduler,
        "release_memory_occupation",
        lambda self, _r: None if self.is_fully_idle() else (_ for _ in ()).throw(AssertionError("not idle")),
    )
    monkeypatch.setattr(_Scheduler, "resume_memory_occupation", lambda self, _r: None)

    # Cycle 1: active request parked; M-RoPE sliced back to prompt_len=4; late request parked.
    scheduler.release_memory_occupation(
        SimpleNamespace(tags=["weights", "kv_cache", "cuda_graph"])
    )
    assert req.multimodal_inputs.mrope_positions.shape == (3, 4)
    assert req.logprob_start_len == -1
    scheduler._add_request_to_queue(late)
    assert set(scheduler._parked_requests) == {"mm-active", "mm-late"}

    scheduler.resume_memory_occupation(SimpleNamespace(tags=["weights"]))
    assert scheduler.waiting_queue == []
    scheduler.resume_memory_occupation(
        SimpleNamespace(tags=["kv_cache", "cuda_graph"])
    )
    assert scheduler.waiting_queue == [req, late]

    # Cycle 2: engine is idle at pause time -> late request arriving while offloaded is still parked!
    scheduler.waiting_queue.clear()
    scheduler.release_memory_occupation(
        SimpleNamespace(tags=["weights", "kv_cache", "cuda_graph"])
    )
    assert scheduler._parked_requests == {}
    scheduler._add_request_to_queue(late)
    assert scheduler.waiting_queue == []
    assert list(scheduler._parked_requests) == ["mm-late"]
    scheduler.resume_memory_occupation(
        SimpleNamespace(tags=["weights", "kv_cache", "cuda_graph"])
    )
    assert scheduler.waiting_queue == [late]


def test_trajectory_level_replica_affinity_balances_evenly() -> None:
    """Verify deterministic trajectory affinity distributes 12x8=96 episodes evenly across 8 GPUs."""
    import asyncio
    from collections import Counter
    from types import SimpleNamespace

    from rlinf.workers.agent.agent_loop import (
        AgentLoopOutput,
        MultiAgentLoopOutput,
        MultiAgentLoopWorker,
    )

    seen_keys: list[int] = []
    per_traj_keys: list[set[int]] = []

    class _FakeWorker(MultiAgentLoopWorker):
        def __init__(self):
            self.cfg = OmegaConf.create({"rollout": {"replica_affinity": True}})
            self._rollout_num_instances = 8
            self.rollout_request_key = 0
            self.session_server_client = None
            import contextvars

            self._traj_rollout_key = contextvars.ContextVar(
                "test_traj_key", default=None
            )
            self.print_outputs = False
            self.return_logprobs = False
            self.extra_keys_turn = None
            self.extra_keys_traj = None

        async def run_one_query(self, prompt_ids, answer=None):
            keys = set()
            for _ in range(3):
                k = self._traj_rollout_key.get()
                seen_keys.append(k)
                keys.add(k)
                await asyncio.sleep(0)
            per_traj_keys.append(keys)
            return MultiAgentLoopOutput(
                single_turn_outputs=[
                    AgentLoopOutput(prompt_ids=[1], response_ids=[2], reward_score=1.0)
                ]
            )

    class _DummyChan:
        def put(self, item, async_op=True):
            return SimpleNamespace(async_wait=lambda: asyncio.sleep(0))

    async def _run():
        w = _FakeWorker()
        out = _DummyChan()
        await asyncio.gather(
            *(
                w.run_agentloop_rollout_group(
                    [1], "ans", group_size=8, output_channel=out, group_id=gid
                )
                for gid in range(12)
            )
        )

    asyncio.run(_run())
    # Each of 96 trajectories stayed pinned to a single GPU across all 3 turns.
    assert len(per_traj_keys) == 96
    assert all(len(s) == 1 for s in per_traj_keys)
    # Across 8 GPUs, every GPU received exactly 12 trajectories x 3 turns = 36 requests.
    counts = Counter(seen_keys)
    assert dict(counts) == dict.fromkeys(range(8), 36)


def test_rpent_a100_sync_and_async_configs_resolve_and_validate(monkeypatch) -> None:
    """Verify both A100 LIBERO benchmark configs resolve and pass collocated async validation."""
    from pathlib import Path
    from types import SimpleNamespace

    from hydra import compose, initialize_config_dir

    import rlinf.config as cfg_mod

    cfg_dir = Path(__file__).parents[2] / "examples/agent/rpent/config"
    with initialize_config_dir(config_dir=str(cfg_dir), version_base="1.1"):
        sync_cfg = compose(config_name="train_qwen3.5_4b_rpent_grpo_a100_libero_sync")
        async_cfg = compose(config_name="train_qwen3.5_4b_rpent_grpo_a100_libero_async")

    assert sync_cfg.runner.synchronous is True
    assert sync_cfg.runner.async_mode is False
    assert sync_cfg.data.rollout_batch_size == 4
    assert sync_cfg.data.sampling_batch_size == 6
    assert sync_cfg.algorithm.recompute_logprobs is False
    assert sync_cfg.algorithm.importance_sampling_fix is False

    assert async_cfg.runner.synchronous is False
    assert async_cfg.runner.async_mode is True
    assert async_cfg.rollout.pause_mode == "retract"
    assert async_cfg.rollout_buffer.max_inflight_groups == 6
    assert async_cfg.rollout_buffer.max_buffered_groups == 12
    assert async_cfg.agentloop.max_actor_accept_staleness == 3

    fake_placement = SimpleNamespace(
        is_collocated=True,
        is_disaggregated=False,
        placement_mode=SimpleNamespace(name="COLLOCATED"),
        rollout_num_model_instances=4,
        actor_dp_size=2,
    )
    monkeypatch.setattr(cfg_mod, "Cluster", lambda *a, **k: None)
    monkeypatch.setattr(
        cfg_mod, "ModelParallelComponentPlacement", lambda *a, **k: fake_placement
    )
    monkeypatch.setattr(cfg_mod, "version", lambda _name: "0.5.12.post1")
    cfg_mod.validate_rpent_async_cfg(async_cfg)

    # Reject non-retract pause_mode in collocated async mode
    bad_cfg = OmegaConf.create(OmegaConf.to_container(async_cfg, resolve=False))
    bad_cfg.rollout.pause_mode = "in_place"
    with pytest.raises(ValueError, match="pause_mode=retract"):
        cfg_mod.validate_rpent_async_cfg(bad_cfg)


def test_versioned_trajectory_records_and_staleness_metrics():
    """Verify MAMegatronActor._extract_versioned_trajectory_records matches VersionedTrajectoryRecord."""
    from types import SimpleNamespace

    from rlinf.utils.metric_utils import (
        VersionedTrajectoryRecord,
        compute_staleness_metrics,
    )
    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

    actor = MAMegatronActor.__new__(MAMegatronActor)
    result = SimpleNamespace(
        version_start=[0, 1],
        version_end=[1, 1],
        idx_to_traj=[0, 1],
        response_lengths=[4, 3],
        response_mask=[[1, 0, 1, 1], [1, 1, 1]],
        rewards=[1.0, 0.0],
        extra_fields_turn={
            "rollout_weight_versions": [[0, 0, 1, 1], [1, 1, 1]],
        },
    )
    records = actor._extract_versioned_trajectory_records([result])
    assert records is not None
    assert len(records) == 2
    assert isinstance(records[0], VersionedTrajectoryRecord)
    # Valid tokens for traj 0 are indices 0, 2, 3 -> versions [0, 1, 1] -> sum=2
    assert records[0].sampled_token_version_sum == 2
    assert records[1].sampled_token_version_sum == 3

    metrics = compute_staleness_metrics(records, version=2)
    assert metrics["data_staleness/mean"] == 2.0
    assert metrics["data_staleness/max"] == 2
    assert abs(metrics["data_staleness/token_mean"] - (2.0 - 5.0 / 6.0)) < 1e-6
    assert metrics["cross_version_call_ratio"] == 0.5


def test_metaworld_task_pools(tmp_path, monkeypatch):
    prepare_tasks = (
        Path(__file__).resolve().parents[2] / "examples/agent/rpent/prepare_tasks.py"
    )
    write_metaworld_tasks = runpy.run_path(str(prepare_tasks))["write_metaworld_tasks"]

    def initial_scene(name, index, benchmark):
        return SimpleNamespace(close=lambda: None), {
            "task_index": index,
            "rand_vec_sha256": name,
        }

    monkeypatch.setitem(
        sys.modules, "metaworld", SimpleNamespace(MT1=lambda name, seed: name)
    )
    monkeypatch.setitem(
        sys.modules,
        "robots.rl.envs.metaworld",
        SimpleNamespace(initial_scene=initial_scene),
    )
    args = SimpleNamespace(seeds="49", output_dir=tmp_path)
    write_metaworld_tasks(args)
    pools = {}
    for split, count in [("mt50", 50), ("ml45-train", 45), ("ml45-ood", 5)]:
        payload = (tmp_path / f"{split}.jsonl").read_bytes()
        rows = [json.loads(line) for line in payload.splitlines()]
        manifest = json.loads((tmp_path / f"{split}-manifest.json").read_bytes())
        assert len(rows) == count
        assert manifest["files"][split] == {
            "rows": count,
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        pools[split] = {r["query_id"] for r in rows}
        for row in rows:
            task = episode_task(row["answer"])
            assert task["environment"] == "metaworld"
            assert (
                task["task_index"]
                == task["init_state_id"]
                == task["seed"]
                == row["initial_state"]["task_index"]
                == 49
            )
    assert pools["ml45-train"].isdisjoint(pools["ml45-ood"])
    assert pools["ml45-train"] | pools["ml45-ood"] == pools["mt50"]
    args.seeds = "50"
    with pytest.raises(ValueError, match="0, 49"):
        write_metaworld_tasks(args)


def test_metaworld_validation_retry():
    from rlinf.agents.rpent.history import EpisodeConversation

    move = {
        "type": "object",
        "properties": {"action": {"const": "move_to"}, "xyz": {"type": "array"}},
        "required": ["action", "xyz"],
        "additionalProperties": False,
    }
    schema = {
        "type": "object",
        "properties": {"actions": {"type": "array", "items": move}},
    }
    conv = EpisodeConversation(
        system_prompt="SYS",
        user_message="TASK",
        initial_observation_text="{}",
        environment="metaworld",
        tools=[
            {
                "type": "function",
                "function": {"name": "execute_actions", "parameters": schema},
            }
        ],
    )
    action = {"action": "move_to", "xyz": [1, 2, 3], "orientation_rpy": [0, 0, 0]}
    kind, message, parsed, retry = conv.validate_or_retry(
        [{"name": "execute_actions", "arguments": {"actions": [action]}}]
    )
    assert kind == "tool_arguments" and parsed is None and retry
    assert "xyz only" in message


def test_prepare_robolab_tasks(tmp_path) -> None:
    import subprocess

    catalog = tmp_path / "catalog.json"
    catalog.write_text(
        json.dumps(
            {
                "source_revision": "bb" * 20,
                "source_metadata_sha256": "aa" * 32,
                "task_count": 2,
                "tasks": {
                    "StackBlocksTask": {"instruction": "Stack the blocks."},
                    "BananaInBowlTask": {"instruction": "Put the banana in the bowl."},
                },
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "episodes"
    command = [
        sys.executable,
        str(
            Path(__file__).resolve().parents[2]
            / "examples/agent/rpent/prepare_tasks.py"
        ),
        "--robolab-catalog",
        str(catalog),
        "--output-dir",
        str(out),
        "--split",
        "eval",
    ]
    missing_seeds = subprocess.run(command, capture_output=True, text=True, check=False)
    assert missing_seeds.returncode == 2
    assert "RoboLab requires explicit --seeds" in missing_seeds.stderr
    subprocess.run([*command, "--seeds", "2,0-2"], check=True)
    payload = (out / "eval.jsonl").read_bytes()
    rows = [json.loads(line) for line in payload.splitlines()]
    assert [row["query_id"] for row in rows] == [
        "robolab-BananaInBowlTask-seed0",
        "robolab-BananaInBowlTask-seed1",
        "robolab-BananaInBowlTask-seed2",
        "robolab-StackBlocksTask-seed0",
        "robolab-StackBlocksTask-seed1",
        "robolab-StackBlocksTask-seed2",
    ]
    assert rows[0]["prompt"] == "Put the banana in the bowl."
    assert episode_task(rows[-1]["answer"]) == {
        "environment": "robolab",
        "task_name": "StackBlocksTask",
        "seed": 2,
    }
    manifest = json.loads((out / "eval-manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_revision"] == "bb" * 20
    assert (
        manifest["catalog_sha256"] == hashlib.sha256(catalog.read_bytes()).hexdigest()
    )
    assert manifest["files"]["eval"] == {
        "rows": 6,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


@pytest.fixture
def mixed_robolab_cfg(monkeypatch):

    from hydra import compose, initialize_config_dir

    monkeypatch.setenv("ROBOLAB_POOL_URL", "http://robolab.invalid")
    monkeypatch.setenv("ROBOTWIN_POOL_URL", "http://robotwin.invalid")
    config_dir = Path(__file__).resolve().parents[2] / "examples/agent/rpent/config"
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.1"):
        return compose(config_name="train_qwen3.5_4b_rpent_robolab_smoke")


def test_mixed_robolab_smoke_capacity(mixed_robolab_cfg) -> None:
    from rlinf.runners.rpent_runner import validate_sim_pool_capacity

    simulators = mixed_simulators(mixed_robolab_cfg)
    assert {name: spec.endpoint for name, spec in simulators.items()} == {
        "robolab": "http://robolab.invalid",
        "robotwin": "http://robotwin.invalid",
    }
    assert all(
        spec.rollout_groups == spec.sampling_groups == 1 for spec in simulators.values()
    )
    kwargs = {
        "simulators": simulators,
        "default_endpoint": None,
        "sampling_groups": mixed_robolab_cfg.data.sampling_batch_size,
        "group_size": mixed_robolab_cfg.algorithm.group_size,
        "num_agent_workers": 4,
        "episodes_per_worker": None,
    }
    statuses = validate_sim_pool_capacity(
        **kwargs,
        fetch_health=lambda _: {"workers_total": 2, "workers_idle": 2},
    )
    assert {name: status["required"] for name, status in statuses.items()} == {
        "robolab": 2,
        "robotwin": 2,
    }
    with pytest.raises(RuntimeError, match=r"'robolab'.*workers_total=1"):
        validate_sim_pool_capacity(
            **kwargs,
            fetch_health=lambda endpoint: {
                "workers_total": 1 if endpoint == "http://robolab.invalid" else 2,
                "workers_idle": 1,
            },
        )


@pytest.mark.parametrize("outcome", ["success", "timeout", "infrastructure"])
def test_robolab_episode_uses_native_outcome(mixed_robolab_cfg, outcome) -> None:
    import asyncio

    import httpx

    from rlinf.agents.rpent.agent_loop import RPentAgentLoopWorker, RPentEpisodeError

    task = {"environment": "robolab", "task_name": "BananaInBowlTask", "seed": 7}
    arguments = {"actions": [{"action": "set_gripper", "opening": 0}]}
    call = {"name": "execute_actions", "arguments": arguments, "id": "call_0_0"}
    tool = {
        "type": "function",
        "function": {
            "name": "execute_actions",
            "parameters": {
                "type": "object",
                "properties": {"actions": {"type": "array"}},
                "required": ["actions"],
            },
        },
    }
    requests = []

    def serve(request):
        assert request.url.host == "robolab.invalid"
        requests.append(request.url.path)
        if request.url.path == "/sessions/open":
            assert json.loads(request.content)["task"] == task
            return httpx.Response(
                200,
                json={
                    "session_id": "robolab-episode",
                    "system_prompt": "Control the robot.",
                    "user_message": "Put the banana in the bowl.",
                    "initial_observation": "The gripper is open.",
                    "tools": [tool],
                    "environment": "robolab",
                    "done": False,
                    "success": False,
                    "truncated": False,
                },
            )
        if request.url.path == "/sessions/robolab-episode/execute":
            assert json.loads(request.content) == {
                "name": "execute_actions",
                "arguments": arguments,
            }
            return httpx.Response(
                200,
                json={
                    "text": "The episode ended.",
                    "done": True,
                    "success": outcome == "success",
                    "truncated": outcome == "timeout",
                    "infrastructure_error": "simulator disconnected"
                    if outcome == "infrastructure"
                    else None,
                },
            )
        assert request.url.path == "/sessions/robolab-episode/close"
        return httpx.Response(200, json={"closed": True})

    async def sample_planner_turn(**_):
        return AgentLoopOutput(prompt_ids=[1], response_ids=[2]), [call], {}, "stop", 0

    async def run():
        worker = object.__new__(RPentAgentLoopWorker)
        worker.cfg = mixed_robolab_cfg
        worker.cfg.agentloop.max_infra_retries = 0
        worker.cfg.agentloop.merge_prefix_turns = False
        worker._simulators = mixed_simulators(worker.cfg)
        worker._episode_sem = None
        worker._compaction = None
        worker._thinking_enabled = True
        worker._sample_turn = sample_planner_turn
        worker.agentic_tokenizer = SimpleNamespace(
            tokenizer=SimpleNamespace(convert_tokens_to_ids=lambda _: 0)
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            worker._http = client
            if outcome == "infrastructure":
                with pytest.raises(
                    RPentEpisodeError, match="simulator disconnected"
                ) as error:
                    await worker.run_one_query([1], [json.dumps(task)])
                assert error.value.kind == "tool_transport"
            else:
                output = await worker.run_one_query([1], [json.dumps(task)])
                assert output.single_turn_outputs[0].reward_score == float(
                    outcome == "success"
                )
                assert output.extra_fields["truncated"] == (outcome == "timeout")
        assert requests == [
            "/sessions/open",
            "/sessions/robolab-episode/execute",
            "/sessions/robolab-episode/close",
        ]

    asyncio.run(run())


def test_store_pixels_saves_bfloat16_and_prefetches_identically(tmp_path) -> None:
    import torch
    from safetensors.torch import load_file

    from rlinf.utils.image_replay import REPLAY_FORMAT, replay_pixels, store_pixels
    from rlinf.utils.multimodal import MultimodalBatchPreparer

    fp32_pixels = torch.randn(320 + 64, 1536, dtype=torch.float32)
    grid = torch.tensor([[1, 16, 20], [1, 8, 8]], dtype=torch.long)
    prompt_ids = [10, 11, 12, 13, 14, 15]
    mrope = torch.arange(len(prompt_ids), dtype=torch.long).expand(3, -1).clone()
    entry = {
        "format": REPLAY_FORMAT,
        "pixel_values": fp32_pixels.clone(),
        "image_grid_thw": grid,
        "image_spans": [(1, 3), (4, 5)],
        "prompt_token_ids": prompt_ids,
        "mrope_positions": mrope,
        "mrope_position_delta": 0,
    }

    store_pixels(entry, tmp_path)

    assert "pixel_values" not in entry
    assert entry["pixel_values_bytes"] == fp32_pixels.numel() * 2
    assert len(entry["pixel_refs"]) == 2
    for ref in entry["pixel_refs"]:
        saved = load_file(ref["path"])["pixels"]
        assert saved.dtype == torch.bfloat16

    expected_bf16 = fp32_pixels.to(torch.bfloat16)
    replayed = replay_pixels(entry)
    assert replayed.dtype == torch.bfloat16
    assert torch.equal(replayed, expected_bf16)

    # Verify MultimodalBatchPreparer prefetch produces bit-identical tensors
    batches = [
        {
            "input_ids": [torch.tensor(prompt_ids + [99], dtype=torch.long)],
            "attention_mask": [torch.ones(len(prompt_ids) + 1, dtype=torch.bool)],
            "multi_modal_inputs": [entry],
        },
        {
            "input_ids": [torch.zeros(1, dtype=torch.long)],
            "attention_mask": [torch.ones(1, dtype=torch.bool)],
            "multi_modal_inputs": [None],
        },
    ]
    sync_prep = MultimodalBatchPreparer("unused", prefetch_batches=0, prefetch_bytes=0)
    async_prep = MultimodalBatchPreparer(
        "unused", prefetch_batches=2, prefetch_bytes=64 * 1024 * 1024
    )
    sync_out = [
        sync_prep.for_forward(sync_prep.dense_token_inputs(b), "cpu") for b in batches
    ]
    with async_prep.iterator_context(iter(batches)) as prefetched:
        async_out = [
            async_prep.for_forward(async_prep.dense_token_inputs(b), "cpu")
            for b in prefetched
        ]

    assert len(sync_out) == len(async_out) == 2
    for s, a in zip(sync_out, async_out, strict=True):
        assert s.keys() == a.keys()
        for k in s:
            assert torch.equal(s[k], a[k])


def test_cleanup_replay_dirs_whitelists_training_images_and_preserves_artifacts(
    tmp_path,
) -> None:
    from types import SimpleNamespace

    import torch

    from rlinf.utils.image_replay import (
        REPLAY_FORMAT,
        cleanup_replay_dirs,
        collect_replay_dirs,
        collect_result_replay_dirs,
        store_pixels,
    )

    ep_clean = tmp_path / "ep_clean" / "training_images"
    ep_artifact = tmp_path / "ep_artifact" / "training_images"
    other_dir = tmp_path / "keep_me"
    other_dir.mkdir(parents=True)
    (other_dir / "file.txt").write_text("keep")
    (ep_artifact.parent).mkdir(parents=True)
    (ep_artifact.parent / "video.mp4").write_bytes(b"artifact")

    def _entry(target: Path) -> dict:
        e = {
            "format": REPLAY_FORMAT,
            "pixel_values": torch.randn(16, 1536, dtype=torch.float32),
            "image_grid_thw": torch.tensor([[1, 4, 4]], dtype=torch.long),
        }
        store_pixels(e, target)
        return e

    e1 = _entry(ep_clean)
    e2 = _entry(ep_artifact)
    dirs = collect_replay_dirs([e1, None, e2])
    assert dirs == {ep_clean.resolve(), ep_artifact.resolve()}

    res = SimpleNamespace(multi_modal_inputs=[e1, e2])
    assert collect_result_replay_dirs([res, None]) == dirs

    removed = cleanup_replay_dirs([*dirs, other_dir])
    assert removed == 2
    assert not ep_clean.exists()
    assert not ep_clean.parent.exists()  # empty episode parent pruned
    assert not ep_artifact.exists()
    assert (ep_artifact.parent / "video.mp4").exists()  # artifact preserved
    assert (other_dir / "file.txt").exists()  # non-training_images ignored


def test_rpent_configs_use_trajectory_mean_and_cleanup_after_step() -> None:
    from omegaconf import OmegaConf

    cfg_dir = (
        Path(__file__).resolve().parents[2] / "examples/agent/rpent/config"
    )
    expected_scales = ["group_level", "agent_level", "turn_level"]
    for name in (
        "train_qwen3.5_4b_rpent_grpo.yaml",
        "train_qwen3.5_4b_rpent_grpo_40gpu_libero_async.yaml",
        "train_qwen3.5_4b_rpent_grpo_48gpu.yaml",
        "train_qwen3.5_4b_rpent_grpo_48gpu_async.yaml",
        "train_qwen3.5_4b_rpent_grpo_a100_libero_sync.yaml",
    ):
        cfg_path = cfg_dir / name
        if not cfg_path.exists():
            continue
        cfg = OmegaConf.load(cfg_path)
        assert list(cfg.algorithm.loss_scales) == expected_scales
        assert cfg.algorithm.use_valid_token_scale is False
        assert cfg.actor.multimodal.prefetch_batches == 2
        assert cfg.actor.multimodal.cleanup_after_step is True

    libero_async_path = cfg_dir / "train_qwen3.5_4b_rpent_grpo_40gpu_libero_async.yaml"
    if libero_async_path.exists():
        lcfg = OmegaConf.load(libero_async_path)
        assert lcfg.algorithm.down_sampling.do_down_sampling is True
        assert lcfg.algorithm.down_sampling.down_sampling_config.reject_equal_reward is True
        assert lcfg.rollout_buffer.max_buffered_groups == (
            lcfg.rollout_buffer.max_inflight_groups + lcfg.data.rollout_batch_size
        )
        assert (
            lcfg.env.rpent.libero.sampling_episodes
            == lcfg.data.sampling_batch_size * lcfg.algorithm.group_size
        )

    async_path = cfg_dir / "train_qwen3.5_4b_rpent_grpo_48gpu_async.yaml"
    if async_path.exists():
        acfg = OmegaConf.load(async_path)
        assert acfg.algorithm.down_sampling.do_down_sampling is True
        assert acfg.algorithm.down_sampling.down_sampling_config.reject_equal_reward is True
        assert acfg.rollout_buffer.max_buffered_groups == (
            acfg.rollout_buffer.max_inflight_groups + acfg.data.rollout_batch_size
        )
        assert (
            acfg.env.rpent.libero.sampling_episodes
            + acfg.env.rpent.robotwin.sampling_episodes
            == acfg.data.sampling_batch_size * acfg.algorithm.group_size
        )


def test_trajectory_mean_loss_scales_invariant_to_compaction_and_dp_balance(monkeypatch) -> None:
    import torch
    from rlinf.algorithms.loss_scales import (
        agent_scale,
        group_scale,
        restore_source_dp_normalization,
        turn_scale,
    )

    # Simulate 2 DP ranks after balance_rollout_groups:
    # Rank 0 holds 1 short 1-chain trajectory (10 tokens, adv=+1.0, source_dp=0)
    # and 1 compacted 3-chain trajectory (30 tokens split 5+15+10, adv=-1.0, source_dp=1).
    # Total rows across 2 DP ranks = 10 (4 on rank 0, 6 on rank 1).
    masks = [
        torch.ones(10, dtype=torch.bool),
        torch.ones(5, dtype=torch.bool),
        torch.ones(15, dtype=torch.bool),
        torch.ones(10, dtype=torch.bool),
    ]
    batch = {
        "idx_to_traj": [0, 1, 1, 1],
        "extra:idx_to_sub_traj": torch.tensor([0, 0, 0, 0]),
        "extra:source_dp": torch.tensor([0, 1, 1, 1]),
        "response_mask": masks,
        "advantages": [
            torch.full((10,), 1.0),
            torch.full((5,), -1.0),
            torch.full((15,), -1.0),
            torch.full((10,), -1.0),
        ],
        "loss_scales": [m.float() for m in masks],
    }
    ctx = {
        "folding_scale": [],
        "actor_global_batch_size": 4.0,
        "data_parallel_world_size": 2,
    }
    batch = group_scale(ctx, batch)
    batch = agent_scale(ctx, batch)
    batch = turn_scale(ctx, batch)

    def _fake_all_reduce(tensor, group=None):
        # Pretend global counts across 2 DP ranks are [3, 7] (sum=10, uneven source DP!)
        tensor.copy_(torch.tensor([3, 7], dtype=tensor.dtype, device=tensor.device))

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)
    restore_source_dp_normalization(batch, ctx, dp_group=None, device="cpu")

    # With use_valid_token_scale=False and mbs=1, masked_mean divides row r by N_{i,r}.
    # Verify short 1-chain traj and long 3-chain traj have IDENTICAL magnitude and
    # cancel to exact 0.0 regardless of length, compaction count, or uneven source_dp!
    row_losses = []
    for adv, ls, m in zip(batch["advantages"], batch["loss_scales"], masks):
        row_losses.append((-(adv * ls)[m]).mean().item())
    traj0_total = row_losses[0]
    traj1_total = sum(row_losses[1:])
    assert abs(traj0_total + traj1_total) < 1e-6, f"Imbalanced: {traj0_total} vs {traj1_total}"
    # Every token in the 3-chain traj has equal per-token contribution (row contribution proportional to N_{i,r})
    assert abs(row_losses[2] / row_losses[1] - 3.0) < 1e-6
    assert abs(row_losses[3] / row_losses[1] - 2.0) < 1e-6


def test_rpent_episode_error_backoff_retry_and_async_group_discarded(monkeypatch) -> None:
    """Layer 3: run_one_query retries with exponential backoff and discards group cleanly in async mode."""
    import asyncio
    from types import SimpleNamespace
    from omegaconf import OmegaConf

    from rlinf.agents.rpent import agent_loop as rpent_al
    from rlinf.agents.rpent.agent_loop import RPentAgentLoopWorker, RPentEpisodeError
    from rlinf.data.schema.reasoning_results import DiscardedGroup
    from rlinf.workers.agent.agent_loop import GroupDiscarded

    assert issubclass(RPentEpisodeError, GroupDiscarded)

    sleeps: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(rpent_al.asyncio, "sleep", _fake_sleep)
    monkeypatch.setattr(rpent_al.random, "uniform", lambda a, b: 1.0)

    async def _run() -> None:
        worker = object.__new__(RPentAgentLoopWorker)
        worker.cfg = OmegaConf.create(
            {
                "agentloop": {
                    "max_infra_retries": 2,
                    "infra_retry_backoff_s": 5.0,
                },
                "rollout": {"replica_affinity": False},
            }
        )
        worker._rollout_num_instances = 1
        worker.session_server_client = None
        worker.log_warning = lambda msg: None

        # Case 1: fails twice with OOM (HTTP 503), succeeds on 3rd attempt with 5s -> 10s backoff
        calls = 0

        async def _flaky_episode(task):
            nonlocal calls
            calls += 1
            if calls <= 2:
                raise RPentEpisodeError("HTTP 503 GPU OOM", kind="env_setup")
            return SimpleNamespace(extra_fields={})

        worker._run_episode = _flaky_episode
        res = await worker.run_one_query([1], [json.dumps({"environment": "robotwin"})])
        assert calls == 3
        assert sleeps == [5.0, 10.0]
        assert res.extra_fields["infra_retries"] == 2
        assert len(res.extra_fields["infra_retry_errors"]) == 2

        # Case 2: exhausts retries in async run_agentloop_rollout_group (group_id != None)
        # -> cancels sibling trajectory and emits DiscardedGroup instead of crashing training!
        sleeps.clear()
        sibling_cancelled = asyncio.Event()

        async def _always_oom(prompt_ids, answer):
            if getattr(_always_oom, "first", True):
                _always_oom.first = False
                raise RPentEpisodeError("exhausted GPU OOM", kind="env_setup")
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                sibling_cancelled.set()
                raise

        worker.run_one_query = _always_oom
        emitted: list[object] = []

        class _FakeChan:
            def put(self, item, async_op=True):
                async def _wait():
                    emitted.append(item)

                return SimpleNamespace(async_wait=_wait)

        await worker.run_agentloop_rollout_group(
            input_ids=[1, 2],
            answer=json.dumps({"environment": "robotwin"}),
            group_size=2,
            output_channel=_FakeChan(),
            group_id=42,
            task_name="robotwin",
        )
        assert sibling_cancelled.is_set()
        assert len(emitted) == 1
        assert isinstance(emitted[0], DiscardedGroup)
        assert emitted[0].group_id == 42
        assert "rpent_env_setup" in emitted[0].reason

    asyncio.run(_run())
