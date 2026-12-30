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
from rlinf.runners.rpent_runner import _aggregate_metrics, validate_rpent_runner_mode
from rlinf.utils.convertor.utils import Qwen35Convertor
from rlinf.workers.agent.agent_loop import AgentLoopOutput


def test_robopaint_mixed_simulator_options_and_runner_mode():
    cfg = OmegaConf.create(
        {
            "runner": {"async_mode": False, "synchronous": True},
            "algorithm": {"group_size": 2},
            "data": {"rollout_batch_size": 2, "sampling_batch_size": 2},
            "tools": {"rpent": {"max_actions_per_call": 3, "image_size": None}},
            "env": {
                "rpent": {
                    "libero": {
                        "endpoint": "http://localhost:28561",
                        "train_data_paths": "libero.jsonl",
                    },
                    "robopaint": {
                        "endpoint": "http://localhost:28567",
                        "train_data_paths": "paint.jsonl",
                        "max_actions_per_call": 17,
                        "max_episode_steps": 32,
                        "image_size": 512,
                    },
                }
            },
        }
    )
    assert validate_rpent_runner_mode(cfg.runner) is False
    specs = mixed_simulators(cfg)
    assert (specs["libero"].max_actions_per_call, specs["libero"].image_size) == (
        None,
        None,
    )
    paint = specs["robopaint"]
    assert (paint.max_actions_per_call, paint.max_episode_steps, paint.image_size) == (
        17,
        32,
        512,
    )
    cfg.env.rpent.robopaint.max_actions_per_call = None
    cfg.tools.rpent.max_actions_per_call = 33
    with pytest.raises(ValueError, match=r"\[1, 32\]"):
        mixed_simulators(cfg)
    cfg.env.rpent.robopaint.image_size = True
    cfg.tools.rpent.max_actions_per_call = 3
    with pytest.raises(ValueError, match="positive integer"):
        mixed_simulators(cfg)
    cfg.runner.async_mode = True
    with pytest.raises(ValueError, match="runner.synchronous"):
        validate_rpent_runner_mode(cfg.runner)
    cfg.runner.synchronous = False
    assert validate_rpent_runner_mode(cfg.runner) is True


def test_robopaint_catalog_uses_relative_verified_metadata_without_dataset_root(
    tmp_path, monkeypatch
):
    script = (
        Path(__file__).resolve().parents[3] / "examples/agent/rpent/prepare_tasks.py"
    )
    write_tasks = runpy.run_path(str(script))["write_robopaint_tasks"]
    monkeypatch.setenv("ROBOPAINT_DATASET_ROOT", str(tmp_path / "missing"))
    catalog = tmp_path / "catalog.jsonl"
    output = tmp_path / "out"
    task = {
        "task_name": "house",
        "dataset_version": "v1",
        "goal": "Paint the house.",
        "reference_image": "stage2/house/reference.png",
        "reference_sha256": "a" * 64,
        "subject_mask": "stage2/house/subject_mask.png",
        "subject_mask_sha256": "b" * 64,
    }
    catalog.write_text(json.dumps(task) + "\n", encoding="utf-8")
    args = SimpleNamespace(
        robopaint_catalog=catalog,
        robopaint_stage=None,
        output_dir=output,
        split="train",
    )
    write_tasks(args)
    data = (output / "train.jsonl").read_bytes()
    row = json.loads(data)
    assert row["query_id"] == "robopaint:v1:house:seed107"
    assert row["prompt"] == task["goal"]
    assert episode_task(row["answer"])["subject_mask_sha256"] == "b" * 64
    manifest = json.loads((output / "train-manifest.json").read_bytes())
    assert manifest["files"]["train"]["sha256"] == hashlib.sha256(data).hexdigest()
    task["reference_image"] = "../outside.png"
    catalog.write_text(json.dumps(task) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="relative POSIX path"):
        write_tasks(args)


def test_robopaint_combined_catalog_keeps_only_requested_stage(tmp_path):
    script = (
        Path(__file__).resolve().parents[3] / "examples/agent/rpent/prepare_tasks.py"
    )
    catalog = tmp_path / "catalog.jsonl"
    rows = [
        {
            "task_name": f"scene_{stage}",
            "dataset_version": "v2",
            "goal": "Paint the scene.",
            "reference_image": f"stage{stage}/reference.png",
            "reference_sha256": "a" * 64,
        }
        for stage in (1, 2, 3)
    ]
    rows[1].update(subject_mask="stage2/mask.png", subject_mask_sha256="b" * 64)
    catalog.write_text("".join(json.dumps(row) + "\n" for row in rows))
    write_tasks = runpy.run_path(str(script))["write_robopaint_tasks"]
    for stage in (1, 2):
        output = tmp_path / f"stage{stage}"
        write_tasks(
            SimpleNamespace(
                robopaint_catalog=catalog,
                robopaint_stage=stage,
                output_dir=output,
                split="train",
            )
        )
        row = json.loads((output / "train.jsonl").read_text())
        assert row["query_id"] == f"robopaint:v2:scene_{stage}:seed107"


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


@pytest.mark.parametrize("second", ["robotwin", "metaworld", "maniskill"])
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

    # Verify official #1862 Qwen3.5 GDN out_norm weight adds +1 offset
    compact_src = " ".join(inspect.getsource(Qwen35Convertor).split())
    assert "linear_attn.norm.weight" in compact_src
    assert "tensor + 1" in compact_src or "tensor.float() + 1.0" in compact_src
    conv = object.__new__(Qwen35Convertor)
    conv.convert_rules = []
    t = torch.tensor([0.001953125, -0.5, 0.25], dtype=torch.bfloat16)
    out = Qwen35Convertor.convert(
        conv, {"decoder.layers.0.self_attention.out_norm.weight": t}
    )
    got = out["model.language_model.layers.0.linear_attn.norm.weight"]
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, (t.float() + 1.0).to(torch.bfloat16))


@pytest.mark.parametrize("second", ["robotwin", "metaworld", "maniskill"])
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
    from robots.rl.protocol.wire import (
        BINARY_EXECUTE_MEDIA_TYPE as _BINARY_EXECUTE_MEDIA_TYPE,
    )
    from robots.rl.protocol.wire import (
        unpack_execute_response as _unpack_execute_response,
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
        "mm-active",
        "",
        [1, 2, 3, 4],
        SamplingParams(max_new_tokens=20),
        return_logprob=True,
    )
    req.output_ids = [10, 11]
    req.output_token_logprobs_val = [-0.2, -0.3]
    req.logprob_start_len = 4
    # Simulate an already-extended M-RoPE tensor from a prior retraction (4 + 2 = 6 cols).
    mm_item = SimpleNamespace(
        feature=torch.zeros(2, 4), precomputed_embeddings=None, image_grid_thw=None
    )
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
        lambda self: (
            not self.waiting_queue
            and not self.running_batch.reqs
            and self.chunked_req is None
        ),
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

    def _release_mem(self, _r):
        if not self.is_fully_idle():
            raise AssertionError("not idle")
        return None

    def _resume_mem(self, _r):
        return None

    if hasattr(_Scheduler, "release_memory_occupation"):
        monkeypatch.setattr(_Scheduler, "release_memory_occupation", _release_mem)
        monkeypatch.setattr(_Scheduler, "resume_memory_occupation", _resume_mem)
    else:
        # SGLang 0.5.19+ moved release/resume_memory_occupation onto SchedulerWeightUpdaterManager.
        scheduler.weight_updater = SimpleNamespace(
            release_memory_occupation=lambda r: _release_mem(scheduler, r),
            resume_memory_occupation=lambda r: _resume_mem(scheduler, r),
        )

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
    scheduler.resume_memory_occupation(SimpleNamespace(tags=["kv_cache", "cuda_graph"]))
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


def test_rpent_defaults_to_stage1_on_128_gpus(monkeypatch, capsys) -> None:
    entry = Path(__file__).resolve().parents[3] / "examples/agent/rpent/train.py"
    monkeypatch.setattr(sys, "argv", [str(entry), "--cfg", "job"])
    runpy.run_path(str(entry), run_name="__main__")
    cfg = OmegaConf.create(capsys.readouterr().out)

    assert cfg.cluster.num_nodes == 16
    placement = cfg.cluster.component_placement
    assert placement.actor == placement.rollout == "0-127"
    assert len(mixed_simulators(cfg)) == 5
    assert (cfg.runner.max_steps, cfg.runner.save_interval) == (65, 13)


def test_rpent_sync_and_async_configs_resolve_and_validate(monkeypatch) -> None:
    """Verify 4B async smoke, 27B Stage 1/2, and scaling ablation configs resolve and validate."""
    from pathlib import Path
    from types import SimpleNamespace

    from hydra import compose, initialize_config_dir

    import rlinf.config as cfg_mod

    cfg_dir = Path(__file__).parents[3] / "examples/agent/rpent/config"
    with initialize_config_dir(config_dir=str(cfg_dir), version_base="1.1"):
        async_4b_cfg = compose(config_name="train_qwen3.5_4b_rpent_async_grpo")
        stage1_cfg = compose(
            config_name="train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu"
        )
        stage2_cfg = compose(
            config_name="train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu"
        )
        ablation_1env_cfg = compose(
            config_name="ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_1env_libero_rua_r1_128gpu"
        )
        ablation_2env_cfg = compose(
            config_name="ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_2env_libero_robodojo2_rua_r1_128gpu"
        )

    expected_scales = ["group_level", "agent_level", "turn_level"]
    for cfg_obj in (
        async_4b_cfg,
        stage1_cfg,
        stage2_cfg,
        ablation_1env_cfg,
        ablation_2env_cfg,
    ):
        assert list(cfg_obj.algorithm.loss_scales) == expected_scales
        assert cfg_obj.algorithm.use_valid_token_scale is False
        assert cfg_obj.agentloop.history_compaction.context_window == 65536
        assert cfg_obj.agentloop.history_compaction.strategy == "dynamic"
        assert cfg_obj.agentloop.infra_retry_backoff_s == 5.0
        assert cfg_obj.actor.multimodal.cleanup_after_step is True
        assert cfg_obj.tools.rpent.include_jaw_mm is True
        assert cfg_obj.tools.rpent.image_size is None
        assert cfg_obj.runner.synchronous is False
        assert cfg_obj.runner.async_mode is True
        assert cfg_obj.rollout.pause_mode == "retract"
        assert cfg_obj.algorithm.down_sampling.do_down_sampling is True
        assert (
            cfg_obj.algorithm.down_sampling.down_sampling_config.reject_equal_reward
            is True
        )

    assert async_4b_cfg.rollout_buffer.max_inflight_groups == 6
    assert async_4b_cfg.rollout_buffer.max_buffered_groups == 10
    assert async_4b_cfg.agentloop.max_actor_accept_staleness == 3

    for prod_cfg in (stage1_cfg, stage2_cfg, ablation_1env_cfg, ablation_2env_cfg):
        assert prod_cfg.rollout.tensor_parallel_size == 4
        assert prod_cfg.actor.model.tensor_model_parallel_size == 4
        assert prod_cfg.actor.model.context_parallel_size == 2
        assert prod_cfg.data.rollout_batch_size == 128
        assert prod_cfg.algorithm.group_size == 8
        assert prod_cfg.session_server.enable is True

    assert stage1_cfg.rollout_buffer.max_buffered_groups == 704
    assert stage2_cfg.rollout_buffer.max_buffered_groups == 640
    assert ablation_1env_cfg.rollout_buffer.max_buffered_groups == 576
    assert ablation_2env_cfg.rollout_buffer.max_buffered_groups == 640
    assert len(mixed_simulators(stage1_cfg)) == 5
    assert len(mixed_simulators(stage2_cfg)) == 7
    assert len(mixed_simulators(ablation_1env_cfg)) == 1
    assert len(mixed_simulators(ablation_2env_cfg)) == 2

    # Verify optional RDMA env vars are cleanly omitted when unset and forwarded when set
    import importlib.util

    train_path = Path(__file__).parents[3] / "examples/agent/rpent/train.py"
    spec = importlib.util.spec_from_file_location("rpent_train_entry", train_path)
    assert spec is not None and spec.loader is not None
    train_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_mod)
    _env_vars = train_mod._env_vars

    monkeypatch.delenv("NCCL_IB_HCA", raising=False)
    resolved_unset = _env_vars(stage2_cfg.rollout)
    assert resolved_unset is not None
    assert "NCCL_IB_HCA" not in resolved_unset
    monkeypatch.setenv("NCCL_IB_HCA", "mlx5_0,mlx5_1")
    with initialize_config_dir(config_dir=str(cfg_dir), version_base="1.1"):
        stage2_with_hca = compose(
            config_name="train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu"
        )
    assert _env_vars(stage2_with_hca.rollout)["NCCL_IB_HCA"] == "mlx5_0,mlx5_1"

    monkeypatch.setattr(cfg_mod, "Cluster", lambda *a, **k: None)
    monkeypatch.setattr(cfg_mod, "version", lambda _name: "0.5.22")

    for cfg_obj, replicas, dp_size in (
        (async_4b_cfg, 4, 2),
        (stage1_cfg, 32, 16),
        (stage2_cfg, 32, 16),
        (ablation_1env_cfg, 32, 16),
        (ablation_2env_cfg, 32, 16),
    ):
        fake_placement = SimpleNamespace(
            is_collocated=True,
            is_disaggregated=False,
            placement_mode=SimpleNamespace(name="COLLOCATED"),
            rollout_num_model_instances=replicas,
            actor_dp_size=dp_size,
        )
        monkeypatch.setattr(
            cfg_mod,
            "ModelParallelComponentPlacement",
            lambda *a, _p=fake_placement, **k: _p,
        )
        cfg_mod.validate_rpent_async_cfg(cfg_obj)

    # Reject non-retract pause_mode in collocated async mode
    bad_cfg = OmegaConf.create(OmegaConf.to_container(async_4b_cfg, resolve=False))
    bad_cfg.rollout.pause_mode = "in_place"
    with pytest.raises(ValueError, match="pause_mode=retract"):
        cfg_mod.validate_rpent_async_cfg(bad_cfg)


@pytest.mark.parametrize(
    "config_name,overrides,workers,async_mode",
    [
        (
            "train_qwen3.5_4b_rpent_async_grpo",
            [
                "runner.synchronous=true",
                "runner.async_mode=false",
                "data.sampling_batch_size=4",
                "env.rpent.libero.sampling_episodes=16",
                "env.rpent.robotwin.sampling_episodes=16",
            ],
            {"libero": 16, "robotwin": 16},
            False,
        ),
        (
            "train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu",
            [],
            {
                "robolab": 320,
                "robopaint": 240,
                "maniskill": 384,
                "libero": 512,
                "metaworld": 208,
            },
            True,
        ),
    ],
)
def test_robopaint_configs_validate_pool_replacement(
    monkeypatch, config_name, overrides, workers, async_mode
):
    from hydra import compose, initialize_config_dir

    import rlinf.config as cfg_mod
    from rlinf.runners.rpent_runner import validate_sim_pool_capacity

    cfg_dir = Path(__file__).parents[3] / "examples/agent/rpent/config"
    with initialize_config_dir(config_dir=str(cfg_dir), version_base="1.1"):
        cfg = compose(config_name=config_name, overrides=overrides)
    OmegaConf.resolve(cfg)
    simulators = mixed_simulators(cfg)
    assert set(simulators) == workers.keys()
    assert validate_rpent_runner_mode(cfg.runner) is async_mode

    if "robopaint" in simulators:
        paint = simulators["robopaint"]
        assert (
            paint.max_actions_per_call,
            paint.max_episode_steps,
            paint.image_size,
        ) == (16, 32, 512)
    by_endpoint = {spec.endpoint: workers[name] for name, spec in simulators.items()}

    def fetch_health(endpoint):
        return {
            "workers_total": by_endpoint[endpoint],
            "workers_idle": by_endpoint[endpoint],
        }

    status = validate_sim_pool_capacity(
        simulators=simulators,
        default_endpoint=None,
        sampling_groups=cfg.data.sampling_batch_size,
        group_size=cfg.algorithm.group_size,
        num_agent_workers=16,
        episodes_per_worker=cfg.tools.rpent.episodes_per_worker,
        fetch_health=fetch_health,
    )
    assert {name: info["required"] for name, info in status.items()} == workers
    if async_mode:
        monkeypatch.setattr(cfg_mod, "Cluster", lambda: None)
        monkeypatch.setattr(cfg_mod, "version", lambda _name: "0.5.22")
        monkeypatch.setattr(
            cfg_mod,
            "ModelParallelComponentPlacement",
            lambda *_: SimpleNamespace(
                is_collocated=True,
                is_disaggregated=False,
                placement_mode=SimpleNamespace(name="COLLOCATED"),
                rollout_num_model_instances=32,
                actor_dp_size=16,
            ),
        )
    cfg_mod.validate_rpent_async_cfg(cfg)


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


def test_robodojo_paper_split_orders_by_seed_task_layout(tmp_path):
    script = (
        Path(__file__).resolve().parents[3] / "examples/agent/rpent/prepare_tasks.py"
    )
    for task in ("general_pickup", "align_blocks", "_task"):
        (tmp_path / f"{task}.yml").touch()
    runpy.run_path(str(script))["write_robodojo_tasks"](
        SimpleNamespace(
            robodojo_tasks=tmp_path,
            output_dir=tmp_path,
            split="train",
            robodojo_env_cfg_type="arx_x5",
            seeds="all",
            layouts="0-19",
        )
    )
    rows = (tmp_path / "train.jsonl").read_text().splitlines()
    assert [json.loads(line)["query_id"] for line in rows] == [
        f"robodojo-{task}-s{seed}-l{layout}"
        for seed in range(3)
        for task in ("align_blocks", "general_pickup")
        for layout in range(20)
    ]


def test_robotwin_training_pool_preserves_fallback_seeds(tmp_path):
    script = (
        Path(__file__).resolve().parents[3] / "examples/agent/rpent/prepare_tasks.py"
    )
    catalog = tmp_path / "train_seeds.json"
    entries = [
        {"seed": 2, "task_language": "adjust bottle", "fallback_seeds": [3, 5]},
        {"seed": 3, "task_language": "adjust bottle"},
    ]
    catalog.write_text(
        json.dumps(
            {"task_config": "demo_randomized", "tasks": {"adjust_bottle": entries}}
        )
    )
    runpy.run_path(str(script))["write_robotwin_tasks"](
        SimpleNamespace(robotwin_seeds=catalog, output_dir=tmp_path, split="train")
    )
    first, second = [
        episode_task(json.loads(line)["answer"])
        for line in (tmp_path / "train.jsonl").read_text().splitlines()
    ]
    assert first["seed"] == 2 and first["fallback_seeds"] == [3, 5]
    assert second["seed"] == 3 and "fallback_seeds" not in second


def test_rua_stage2_starts_with_actor_only_and_resumes_complete_runs(
    tmp_path, monkeypatch
):
    import subprocess

    monkeypatch.setenv("RPENT_ROOT", str(tmp_path))
    folder = Path("examples/agent/rpent")
    script = Path(__file__).resolve().parents[3] / folder / "run_stage2.sh"
    cli = tmp_path / "repos/RLinf" / folder
    cli.mkdir(parents=True)
    (cli / "run_train.sh").write_text("""printf '%s\\n' "$@"\n""")

    def launch(action):
        return subprocess.run(
            ["bash", str(script), action], text=True, capture_output=True, check=False
        )

    s1 = tmp_path / "runs/rua-stage1/checkpoints/global_step_65"
    (s1 / "actor").mkdir(parents=True)
    assert launch("start").returncode != 0
    (s1 / "data").mkdir()
    (s1 / "data/data.pt").write_bytes(b"complete")
    first = launch("start")
    assert first.returncode == 0, first.stderr
    handoff = Path(first.stdout.split("runner.resume_dir=")[1].strip())
    assert handoff.name == "global_step_65"
    assert (handoff / "actor").samefile(s1 / "actor")
    assert not (handoff / "data").exists()
    assert (s1 / "data/data.pt").is_file()

    s2 = tmp_path / "runs/rua-stage2/checkpoints/global_step_70"
    (s2 / "actor").mkdir(parents=True)
    assert launch("resume").returncode != 0
    (s2 / "data").mkdir()
    (s2 / "data/data.pt").write_bytes(b"complete")
    assert "runner.resume_dir=auto" in launch("resume").stdout


def test_libero_long_preserves_stage1_pool(tmp_path, monkeypatch):
    script = (
        Path(__file__).resolve().parents[3] / "examples/agent/rpent/prepare_tasks.py"
    )
    bddl = tmp_path / "mug.bddl"
    bddl.write_text("(:language Pick up the   red mug.)", encoding="utf-8")
    bench = SimpleNamespace(
        n_tasks=1,
        get_task_init_states=lambda task: [[0.0]],
        get_task=lambda task: SimpleNamespace(language="Pick up the mug."),
        get_task_bddl_file_path=lambda task: str(bddl),
    )
    sdk = SimpleNamespace(
        benchmark=SimpleNamespace(get_benchmark=lambda suite: lambda: bench)
    )
    monkeypatch.setitem(sys.modules, "liberopro.liberopro", sdk)
    monkeypatch.setitem(sys.modules, "libero.libero", sdk)
    monkeypatch.setenv("LIBERO_TYPE", "pro")
    prepare = runpy.run_path(str(script))["main"]
    command = [str(script), "--output-dir", str(tmp_path)]
    for flags in (
        [],
        ["--libero-10"],
        ["--libero-10", "--libero-type", "standard", "--split", "eval"],
    ):
        monkeypatch.setattr(sys, "argv", [*command, *flags])
        prepare()

    for split, suites, prompt in (
        (
            "train",
            ["libero_goal", "libero_spatial", "libero_object"],
            "Pick up the red mug.",
        ),
        ("libero_10", ["libero_10"], "Pick up the red mug."),
        ("eval", ["libero_10"], "Pick up the mug."),
    ):
        data = (tmp_path / f"{split}.jsonl").read_bytes()
        manifest = json.loads((tmp_path / f"{split}-manifest.json").read_bytes())
        rows = [json.loads(line) for line in data.splitlines()]
        assert [episode_task(row["answer"])["suite"] for row in rows] == suites
        assert {row["prompt"] for row in rows} == {prompt}
        assert manifest["suites"] == suites
        assert manifest["files"][split]["sha256"] == hashlib.sha256(data).hexdigest()


def test_metaworld_task_pools(tmp_path, monkeypatch):
    prepare_tasks = (
        Path(__file__).resolve().parents[3] / "examples/agent/rpent/prepare_tasks.py"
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


def test_maniskill_argument_hint():
    from rlinf.agents.rpent.history import _argument_hint

    assert "observe" in _argument_hint("execute_actions", "maniskill")


@pytest.mark.parametrize("custom_catalog", [False, True])
def test_prepare_maniskill_tasks(tmp_path, custom_catalog):
    import subprocess

    root = Path(__file__).resolve().parents[3]
    catalog = root / "rlinf/envs/sim/maniskill/maniskill_tasks.json"
    arguments = ["--maniskill"]
    if custom_catalog:
        catalog = tmp_path / "custom.json"
        catalog.write_text(json.dumps({"tasks": {"PickCube-v1": "Pick up the cube."}}))
        arguments = ["--maniskill-catalog", str(catalog)]
    goals = json.loads(catalog.read_bytes())["tasks"]
    assert len(goals) == (1 if custom_catalog else 22)
    subprocess.run(
        [
            sys.executable,
            str(root / "examples/agent/rpent/prepare_tasks.py"),
            *arguments,
            "--seeds",
            "0-1",
            "--output-dir",
            str(tmp_path),
        ],
        check=True,
    )
    payload = (tmp_path / "train.jsonl").read_bytes()
    rows = [json.loads(line) for line in payload.splitlines()]
    assert len(rows) == 2 * len(goals)
    expected = [(name, seed) for name in sorted(goals) for seed in (0, 1)]
    for row, (name, seed) in zip(rows, expected, strict=True):
        assert episode_task(row["answer"]) == {
            "environment": "maniskill",
            "task_name": name,
            "seed": seed,
        }
        assert row["prompt"] == goals[name] and row["prompt"].strip()
    manifest = json.loads((tmp_path / "train-manifest.json").read_bytes())
    assert (
        manifest["catalog_sha256"] == hashlib.sha256(catalog.read_bytes()).hexdigest()
    )
    assert manifest["files"]["train"] == {
        "rows": len(rows),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


@pytest.mark.parametrize("catalog", [[], {}, {"tasks": {}}, {"tasks": ["PickCube-v1"]}])
def test_maniskill_catalog_requires_task_map(tmp_path, catalog):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog))
    script = (
        Path(__file__).resolve().parents[3] / "examples/agent/rpent/prepare_tasks.py"
    )
    with pytest.raises(ValueError, match="nonempty tasks map"):
        runpy.run_path(str(script))["write_maniskill_tasks"](
            SimpleNamespace(maniskill_catalog=path)
        )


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
            Path(__file__).resolve().parents[3]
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
    config_dir = Path(__file__).resolve().parents[3] / "examples/agent/rpent/config"
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.1"):
        return compose(
            config_name="train_qwen3.5_4b_rpent_async_grpo",
            overrides=[
                "runner.synchronous=true",
                "runner.async_mode=false",
                "runner.max_steps=1",
                "runner.seq_length=16384",
                "data.rollout_batch_size=2",
                "data.sampling_batch_size=2",
                "algorithm.group_size=2",
                "~env.rpent",
                "+env.rpent.robolab.endpoint=${oc.env:ROBOLAB_POOL_URL}",
                "+env.rpent.robolab.train_data_paths=robolab.jsonl",
                "+env.rpent.robolab.rollout_episodes=2",
                "+env.rpent.robolab.sampling_episodes=2",
                "+env.rpent.robotwin.endpoint=${oc.env:ROBOTWIN_POOL_URL}",
                "+env.rpent.robotwin.train_data_paths=robotwin.jsonl",
                "+env.rpent.robotwin.rollout_episodes=2",
                "+env.rpent.robotwin.sampling_episodes=2",
            ],
        )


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


_PAINT_TASK = {
    "environment": "robopaint",
    "task_name": "coarse-line",
    "dataset_version": "fixture-v1",
    "reference_image": "stage1/line.png",
}
_PAINT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    }
    for name in ("view_env", "submit_painting")
]


def _painting_worker(*, synchronous=False):
    from rlinf.agents.rpent.agent_loop import RPentAgentLoopWorker

    worker = object.__new__(RPentAgentLoopWorker)
    worker.cfg = OmegaConf.create(
        {
            "runner": {"synchronous": synchronous, "async_mode": not synchronous},
            "algorithm": {"group_size": 2},
            "data": {"rollout_batch_size": 1},
            "env": {
                "rpent": {
                    "robopaint": {
                        "endpoint": "http://unity.invalid",
                        "train_data_paths": "/tmp/train.jsonl",
                        "max_actions_per_call": 17,
                        "max_episode_steps": 32,
                        "image_size": 512,
                    }
                }
            },
            "tools": {
                "rpent": {
                    "tool_timeout_s": 2,
                    "queue_timeout_s": 2,
                    "open_timeout_s": 2,
                }
            },
            "agentloop": {
                "max_turns": 2,
                "max_infra_retries": 2,
                "infra_retry_backoff_s": 0.0,
                "merge_prefix_turns": False,
            },
        }
    )
    worker._simulators = mixed_simulators(worker.cfg)
    worker._episode_sem = None
    worker._compaction = None
    worker._thinking_enabled = True
    worker.agentic_tokenizer = SimpleNamespace(
        tokenizer=SimpleNamespace(convert_tokens_to_ids=lambda _: 0)
    )
    worker.log_warning = lambda _: None
    return worker


def _paint_open(session_id="paint-episode"):
    return {
        "session_id": session_id,
        "system_prompt": "Paint the reference.",
        "user_message": "Paint a coarse line.",
        "initial_observation": "A blank canvas.",
        "tools": _PAINT_TOOLS,
        "environment": "robopaint",
        "done": False,
        "success": False,
        "truncated": False,
    }


def _paint_terminal(**overrides):
    return {
        "text": "The painting was finalized.",
        "done": True,
        "success": True,
        "truncated": False,
        "termination_reason": "submit_painting",
        "canvas_sha256": "0" * 64,
        **overrides,
    }


def _paint_turn(name, arguments=None):
    return (
        AgentLoopOutput(prompt_ids=[1], response_ids=[2]),
        [{"name": name, "arguments": arguments or {}, "id": "call_0_0"}],
        {},
        "stop",
        0,
    )


@pytest.mark.parametrize(
    "reward_patch",
    [
        {},
        {"reward": False},
        {"reward": "0.3"},
        {"reward": float("nan")},
        {"reward": float("inf")},
        {"reward": 1.01},
        {"reward": -0.01},
        {"done": False, "reward": None},
    ],
)
def test_rpent_painting_bad_reward_is_fatal_and_closes(reward_patch):
    import asyncio

    import httpx

    from rlinf.agents.rpent.agent_loop import RPentEpisodeError
    from rlinf.workers.agent.agent_loop import GroupDiscarded

    paths = []

    def transport(request):
        path = request.url.path
        paths.append(path)
        if path == "/sessions/open":
            sent = json.loads(request.content)
            assert sent["max_actions_per_call"] == 17
            assert sent["max_episode_steps"] == 32
            assert sent["image_size"] == 512
            return httpx.Response(200, json=_paint_open())
        if path.endswith("/execute"):
            return httpx.Response(
                200, content=json.dumps(_paint_terminal(**reward_patch))
            )
        return httpx.Response(200, json={"closed": True})

    async def scenario():
        async def policy(**_):
            return _paint_turn("submit_painting")

        worker = _painting_worker()
        worker._sample_turn = policy
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
            worker._http = http
            with pytest.raises(RPentEpisodeError, match="reward") as caught:
                await worker.run_one_query([], [json.dumps(_PAINT_TASK)])
        assert caught.value.retryable is False
        assert not isinstance(caught.value, GroupDiscarded)
        assert paths == [
            "/sessions/open",
            "/sessions/paint-episode/execute",
            "/sessions/paint-episode/close",
        ]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "open_patch",
    [{"done": True}, {"environment": "libero"}, {"reward": 0.0}, {"tools": None}],
)
def test_rpent_painting_rejects_opening_and_closes_allocated_session(open_patch):
    import asyncio

    import httpx

    from rlinf.agents.rpent.agent_loop import RPentEpisodeError

    paths = []

    def transport(request):
        path = request.url.path
        paths.append(path)
        if path == "/sessions/open":
            return httpx.Response(200, json={**_paint_open(), **open_patch})
        return httpx.Response(200, json={"closed": True})

    async def scenario():
        worker = _painting_worker()
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
            worker._http = http
            with pytest.raises(RPentEpisodeError, match="opening") as caught:
                await worker.run_one_query([], [json.dumps(_PAINT_TASK)])
        assert caught.value.retryable is False
        assert paths == ["/sessions/open", "/sessions/paint-episode/close"]

    asyncio.run(scenario())


def test_rpent_painting_conversation_constructor_failure_releases_session(monkeypatch):
    import asyncio

    import httpx

    from rlinf.agents.rpent import agent_loop

    paths = []

    def transport(request):
        paths.append(request.url.path)
        if request.url.path == "/sessions/open":
            return httpx.Response(200, json=_paint_open())
        return httpx.Response(200, json={"closed": True})

    def broken_conversation(**kwargs):
        assert kwargs["environment"] == "robopaint"
        raise ValueError("cannot build conversation")

    monkeypatch.setattr(agent_loop, "EpisodeConversation", broken_conversation)

    async def scenario():
        worker = _painting_worker()
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
            worker._http = http
            with pytest.raises(
                agent_loop.RPentEpisodeError, match="cannot build conversation"
            ) as caught:
                await worker.run_one_query([], [json.dumps(_PAINT_TASK)])
        assert caught.value.retryable is False
        assert paths == ["/sessions/open", "/sessions/paint-episode/close"]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "reward,reason,raw_success",
    [(0.0, "submit_painting", True), (0.745321, "environment_step_limit", False)],
)
def test_rpent_painting_preserves_raw_score_and_native_reason(
    reward, reason, raw_success
):
    import asyncio

    import httpx

    def transport(request):
        if request.url.path == "/sessions/open":
            return httpx.Response(200, json=_paint_open())
        if request.url.path.endswith("/execute"):
            return httpx.Response(
                200,
                json=_paint_terminal(
                    reward=reward, success=raw_success, termination_reason=reason
                ),
            )
        return httpx.Response(200, json={"closed": True})

    async def scenario():
        worker = _painting_worker(synchronous=True)

        async def policy(**_):
            return _paint_turn("submit_painting")

        worker._sample_turn = policy
        worker.extra_keys_turn = None
        worker.print_outputs = False
        worker.return_logprobs = False
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
            worker._http = http
            answer = [json.dumps(_PAINT_TASK)]
            output = await worker.run_one_query([], answer)
        assert output.extra_fields["reward"] == reward
        assert output.extra_fields["success"] is (reward >= 0.5)
        assert output.extra_fields["truncated"] is (reason == "environment_step_limit")
        assert output.extra_fields["termination_reason"] == reason
        assert output.single_turn_outputs[0].reward_score == reward
        worker.extra_keys_traj = list(output.extra_fields)
        trajectory = worker.get_rollout_result(
            [output], *worker.gen_extra_fields([output], answer)
        )
        metrics = worker.get_rollout_metrics(trajectory)
        assert metrics["__mean__/rpent/mean_reward"] == (reward, 1)
        assert metrics["__mean__/rpent/robopaint/mean_reward"] == (reward, 1)
        assert trajectory.rewards == [reward] and trajectory.idx_to_traj == [0]

    asyncio.run(scenario())


def test_rpent_painting_uneven_rows_keep_trajectory_advantage_and_reward(
    monkeypatch, tmp_path
):
    import torch

    from rlinf.agents.rpent.agent_loop import RPentAgentLoopWorker
    from rlinf.algorithms.advantages import (
        compute_grpo_dynamic_advantages,
        compute_grpo_turn_advantages,
    )
    from rlinf.algorithms.loss_scales import agent_scale, group_scale, turn_scale
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult
    from rlinf.scheduler import Worker
    from rlinf.utils.distributed import compute_rollout_metrics_dynamic

    rewards = [0.15, 0.25, 0.35, 0.45]
    counts = [1, 2, 3, 4]
    idx_to_traj = [idx for idx, count in enumerate(counts) for _ in range(count)]
    masks = [[True, False, index % 2 == 0] for index in range(10)]
    group = DynamicRolloutResult(
        group_id=0,
        task_name="robopaint",
        group_size=4,
        num_sequence=10,
        idx_to_traj=idx_to_traj,
        input_ids=[[1, 2, 3, 4, 5]] * 10,
        prompt_lengths=[2] * 10,
        response_lengths=[3] * 10,
        response_mask=masks,
        is_end=[True] * 10,
        rewards=[rewards[idx] for idx in idx_to_traj],
        extra_fields_train={"idx_to_sub_traj": [0] * 10},
        extra_fields_traj={
            "environment": ["robopaint"] * 4,
            "reward": rewards,
            "success": [False] * 4,
            "turns": counts,
            "infra_retry_errors": [[] for _ in rewards],
            **{key: [0.0] * 4 for key in ("queue_s", "open_s", "tool_s", "gen_s")},
        },
    )
    assert group.group_metadata().rewards == rewards
    batch = group.to_actor_batch()
    assert [row.tolist() for row in batch["response_mask"]] == [
        [False, False, *row] for row in masks
    ]
    unsplit = compute_grpo_turn_advantages(
        torch.tensor(rewards), 4, list(range(4)), "trajectory"
    )
    split, _ = compute_grpo_dynamic_advantages(
        batch["rewards"], batch["response_mask"], 4, idx_to_traj, "trajectory"
    )
    for row, mask, traj in zip(split, batch["response_mask"], idx_to_traj, strict=True):
        torch.testing.assert_close(row, mask * unsplit[traj])
    batch["advantages"] = split

    monkeypatch.setattr(
        Worker, "torch_platform", SimpleNamespace(current_device=lambda: "cpu")
    )
    torch.distributed.init_process_group(
        backend="gloo", rank=0, world_size=1, init_method=(tmp_path / "gloo").as_uri()
    )
    try:
        actor_metrics, _, _ = compute_rollout_metrics_dynamic(batch, 2, 3)
    finally:
        torch.distributed.destroy_process_group()
    admitted = RPentAgentLoopWorker.get_rollout_metrics(None, group)
    for key in ("rpent/mean_reward", "rpent/robopaint/mean_reward"):
        num, den = admitted[f"__mean__/{key}"]
        assert den == 4 and num / den == pytest.approx(0.30)
        assert actor_metrics["reward_scores_traj"] == pytest.approx(num / den)
    assert actor_metrics["reward_scores_turn"] == pytest.approx(0.35)

    batch["loss_scales"] = torch.ones(10)
    context = {"folding_scale": [], "actor_global_batch_size": 4}
    group_scale(context, batch)
    agent_scale(context, batch)
    torch.testing.assert_close(
        batch["loss_scales"], torch.tensor([1 / counts[i] for i in idx_to_traj])
    )
    turn_scale(context, batch)
    for traj in range(4):
        indices = [index for index, owner in enumerate(idx_to_traj) if owner == traj]
        expected = torch.tensor(
            [sum(masks[index]) for index in indices], dtype=torch.float32
        )
        torch.testing.assert_close(
            batch["loss_scales"][indices], expected / expected.sum()
        )
    padded = group.materialize_actor_batch(batch, seq_length=8, pad_token=0)
    assert padded["response_mask"].shape == (10, 8)
    assert not padded["response_mask"][:, 5:].any()
    assert (padded["advantages"][~padded["response_mask"]] == 0).all()


@pytest.mark.parametrize("policy_outcome", ["bad_final_call", "policy_timeout"])
@pytest.mark.parametrize("max_retries", [0, 1])
def test_rpent_painting_strategy_failure_keeps_zero_reward(policy_outcome, max_retries):
    import asyncio

    import httpx
    from PIL import Image, ImageDraw

    executed = []
    paths = []
    paper = (251, 250, 243)
    canvas = Image.new("RGB", (1024, 725), paper)
    move = {"action": "move_to", "xyz_cm": [35.0, 2.0, 6.0], "duration_s": 0.5}
    paint_tool = {
        "type": "function",
        "function": {
            "name": "execute_actions",
            "parameters": {
                "type": "object",
                "properties": {"actions": {"type": "array", "minItems": 1}},
                "required": ["actions"],
                "additionalProperties": False,
            },
        },
    }

    def transport(request):
        path = request.url.path
        paths.append(path)
        if path == "/sessions/open":
            assert canvas.getpixel((200, 215)) == paper
            return httpx.Response(
                200, json={**_paint_open(), "tools": [*_PAINT_TOOLS, paint_tool]}
            )
        if path.endswith("/execute"):
            call = json.loads(request.content)
            executed.append(call["name"])
            assert call["name"] == "execute_actions"
            assert call["arguments"] == {"actions": [move]}
            ImageDraw.Draw(canvas).rectangle((160, 200, 480, 230), fill=(172, 41, 62))
            return httpx.Response(200, json={"text": "Canvas", "done": False})
        return httpx.Response(200, json={"closed": True})

    async def scenario():
        worker = _painting_worker()
        worker.cfg.agentloop.episode_timeout_s = 0.2
        worker.cfg.agentloop.max_output_retries = max_retries

        async def policy(*, turn_idx, **_):
            if turn_idx == 0:
                return _paint_turn("execute_actions", {"actions": [move]})
            assert canvas.getpixel((200, 215)) != paper
            if policy_outcome == "policy_timeout":
                await asyncio.Future()
            return _paint_turn("submit_painting", {"unexpected": True})

        worker._sample_turn = policy
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
            worker._http = http
            output = await worker.run_one_query([], [json.dumps(_PAINT_TASK)])
        expected_reason = (
            "episode_timeout"
            if policy_outcome == "policy_timeout"
            else ("tool_arguments" if max_retries == 0 else "request_limit")
        )
        assert output.extra_fields["termination_reason"] == expected_reason
        assert output.extra_fields["reward"] == 0.0
        assert all(turn.reward_score == 0.0 for turn in output.single_turn_outputs)
        assert executed == ["execute_actions"]
        assert paths == [
            "/sessions/open",
            "/sessions/paint-episode/execute",
            "/sessions/paint-episode/close",
        ]

    asyncio.run(scenario())


def test_rpent_cancel_candidate_before_late_paint_score():
    import asyncio
    from unittest.mock import Mock

    import httpx

    from rlinf.data.schema.reasoning_requests import RolloutRequest

    async def scenario():
        score_started = asyncio.Event()
        release_score = asyncio.Event()
        closed_sessions = []
        opened_sessions = []

        async def late_score():
            await release_score.wait()
            return httpx.Response(200, json=_paint_terminal(reward=0.8))

        scorer = asyncio.create_task(late_score())

        async def transport(request):
            path = request.url.path
            if path == "/sessions/open":
                session = "delayed" if not opened_sessions else "fresh"
                opened_sessions.append(session)
                return httpx.Response(200, json=_paint_open(session))
            if path.endswith("/close"):
                closed_sessions.append(path.split("/")[2])
                return httpx.Response(200, json={"closed": True})
            assert path.endswith("/execute")
            if path == "/sessions/delayed/execute":
                score_started.set()
                return await asyncio.shield(scorer)
            return httpx.Response(
                200, json=_paint_terminal(reward=0.0, canvas_sha256="1" * 64)
            )

        async def policy(**_):
            return _paint_turn("submit_painting")

        worker = _painting_worker(synchronous=True)
        worker._sample_turn = policy
        answer = [json.dumps(_PAINT_TASK)]
        request = RolloutRequest(
            n=1,
            input_ids=[[1]],
            image_data=[[]],
            answers=[answer],
            multi_modal_inputs=[None],
            group_ids=[17],
            cohort_id="late-score",
        )
        channel = SimpleNamespace(put=Mock())
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
            worker._http = http
            cohort = asyncio.create_task(
                worker._run_synchronous_candidates(request, channel)
            )
            await asyncio.wait_for(score_started.wait(), timeout=2.0)
            cancelled = await worker.cancel_candidate_ids("late-score", [17])
            assert cancelled["cancelled"] == 1
            assert closed_sessions == ["delayed"]
            assert not scorer.done()
            release_score.set()
            assert (await scorer).json()["reward"] == 0.8
            await cohort
            closed = await worker.cancel_rollout_candidates("late-score", [17])
            assert closed["candidates"][0]["status"] == "cancelled"
            assert await worker.admit_rollout_candidates("late-score", channel) == {
                "admitted_ids": [],
                "metrics": [],
            }
            channel.put.assert_not_called()

            fresh = await worker.run_one_query([1], answer)
            assert fresh.extra_fields["reward"] == 0.0
            assert fresh.extra_fields["canvas_sha256"] == "1" * 64
            assert closed_sessions == ["delayed", "fresh"]

    asyncio.run(scenario())


@pytest.mark.parametrize("needs_observation", [False, True])
def test_rpent_painting_queue_open_and_tool_do_not_consume_policy_budget(
    needs_observation,
):
    import asyncio

    import httpx

    policy_budget = 0.10

    async def transport(request):
        if request.url.path == "/sessions/open":
            await asyncio.sleep(1.2 * policy_budget)
            return httpx.Response(200, json=_paint_open())
        if request.url.path.endswith("/execute"):
            await asyncio.sleep(1.2 * policy_budget)
            if json.loads(request.content)["name"] == "view_env":
                return httpx.Response(200, json={"text": "Canvas", "done": False})
            return httpx.Response(200, json=_paint_terminal(reward=0.7))
        return httpx.Response(200, json={"closed": True})

    async def scenario():
        worker = _painting_worker()
        worker.cfg.agentloop.episode_timeout_s = policy_budget
        worker._episode_sem = asyncio.Semaphore(0)

        async def policy(*, turn_idx, **_):
            return _paint_turn(
                "view_env" if needs_observation and turn_idx == 0 else "submit_painting"
            )

        worker._sample_turn = policy
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
            worker._http = http
            episode = asyncio.create_task(
                worker.run_one_query([], [json.dumps(_PAINT_TASK)])
            )
            await asyncio.sleep(1.2 * policy_budget)
            worker._episode_sem.release()
            output = await episode
        assert output.extra_fields["reward"] == 0.7
        assert output.extra_fields["termination_reason"] == "submit_painting"
        assert output.extra_fields["turns"] == 1 + needs_observation
        assert output.extra_fields["queue_s"] > policy_budget
        assert output.extra_fields["open_s"] > policy_budget
        assert output.extra_fields["tool_s"] > policy_budget
        assert 0.0 <= output.extra_fields["gen_s"] < policy_budget

    asyncio.run(scenario())


def test_rpent_painting_retries_new_session_without_replaying_physical_action():
    import asyncio

    import httpx

    active = []
    executed = []
    closed = []

    def transport(request):
        path = request.url.path
        if path == "/sessions/open":
            session = f"paint-{len(active)}"
            active.append(session)
            return httpx.Response(200, json=_paint_open(session))
        session = path.split("/")[2]
        if path.endswith("/execute"):
            assert json.loads(request.content)["name"] == "submit_painting"
            executed.append(session)
            if session == "paint-0":
                return httpx.Response(
                    503,
                    json={
                        "detail": {
                            "kind": "scorer_timeout",
                            "retryable": True,
                            "message": "temporary deadline",
                        }
                    },
                )
            return httpx.Response(200, json=_paint_terminal(reward=0.71))
        closed.append(session)
        return httpx.Response(200, json={"closed": True})

    async def scenario():
        worker = _painting_worker()

        async def policy(**_):
            return _paint_turn("submit_painting")

        worker._sample_turn = policy
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
            worker._http = http
            output = await worker.run_one_query([], [json.dumps(_PAINT_TASK)])
        assert output.extra_fields["reward"] == 0.71
        assert output.extra_fields["infra_retries"] == 1
        assert output.extra_fields["infra_retry_errors"][0]["kind"] == "scorer_timeout"
        assert active == executed == closed == ["paint-0", "paint-1"]

    asyncio.run(scenario())


def test_harness_v2_rlinf_rpent_parity_and_chain_switch() -> None:
    """Verify RLinf history.py matches RPent conversation.py on opening images and dynamic compaction."""
    import io

    from PIL import Image

    from rlinf.agents.rpent.history import (
        AppendOnlyHistory,
        CompactionConfig,
        EpisodeConversation,
    )

    def _png(rgb: tuple[int, int, int]) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), rgb).save(buf, format="PNG")
        return buf.getvalue()

    class _FakeInnerTok:
        def convert_tokens_to_ids(self, tok: str) -> int:
            return 999 if tok == "<|image_pad|>" else 1

        def __call__(self, text: str, add_special_tokens: bool = False):
            return {
                "input_ids": [
                    999 if "<|image_pad|>" in part else (abs(hash(part)) % 100 + 10)
                    for part in text.split()
                ]
            }

    class _FakeAgenticTok:
        def __init__(self):
            self.tokenizer = _FakeInnerTok()

        def apply_chat_template(
            self, messages, tools=None, tokenize=False, add_generation_prompt=True
        ):
            chunks = []
            for m in messages:
                if m.get("reasoning_content"):
                    chunks.append(f"<think>{m['reasoning_content']}</think>")
                c = m.get("content", "")
                if isinstance(c, list):
                    for part in c:
                        chunks.append(
                            "<|image_pad|>"
                            if part.get("type") == "image_url"
                            else part.get("text", "")
                        )
                else:
                    chunks.append(str(c))
            return " ".join(chunks)

        def render_incremental(self, delta_msgs):
            return self.tokenizer(self.apply_chat_template(delta_msgs))["input_ids"]

        def join_increment(self, prefix_ids, increment):
            return [*prefix_ids, *increment]

    png_open_0 = _png((10, 20, 30))
    png_open_1 = _png((40, 50, 60))
    step_imgs = [_png((100 + i * 20, 10, 10)) for i in range(5)]

    cfg = CompactionConfig.from_cfg(
        {
            "strategy": "dynamic",
            "max_messages": None,
            "max_tokens": 200,
            "keep_messages": 4,
            "keep_recent_images": 2,
            "keep_recent_thinking": 2,
            "preserve_opening_images": True,
        }
    )
    conv = EpisodeConversation(
        system_prompt="SYS",
        user_message="TASK",
        initial_observation_text='{"step": 0}',
        tools=[],
        environment="libero",
        compaction=cfg,
        initial_images=[png_open_0, png_open_1],
        initial_image_cameras=["agentview", "wrist"],
    )
    hist = AppendOnlyHistory(_FakeAgenticTok())

    # Turn 0: opening message carries 2 step=0 images with prefix_length=0
    r0 = hist.render_turn(conv.wire_messages(), conv.tools, conv.images())
    assert r0.prefix_length == 0
    assert r0.images == [png_open_0, png_open_1]
    assert len(r0.image_spans) == 2
    assert hist.chain_id == 1

    # Simulate accept_capture expanding <|image_pad|> tokens on Turn 0
    expanded_ids = list(r0.input_ids)
    captured = {
        "prompt_token_ids": expanded_ids,
        "image_spans": r0.image_spans,
    }
    assert hist.accept_capture(captured) == expanded_ids
    hist.image_history = {"length": len(expanded_ids), "images": ["img0", "img1"]}

    # Run 5 turns adding images & thinking without compacting yet
    last_wire = conv.wire_messages()
    last_ids = expanded_ids
    for i, img in enumerate(step_imgs):
        asst = {
            "role": "assistant",
            "content": None,
            "reasoning_content": f"think {i} " + ("z" * 120),
            "tool_calls": [
                {
                    "id": f"c{i}",
                    "type": "function",
                    "function": {"name": "execute_actions", "arguments": "{}"},
                }
            ],
        }
        hist.record(last_wire, conv.tools, last_ids, [50 + i], asst)
        conv.append_assistant(asst)
        conv.append_tool_result(
            tool_name="execute_actions",
            tool_call_id=f"c{i}",
            text=f'{{"step": {i + 1}}}',
            images=[img],
        )
        last_wire = conv.wire_messages()
        rendered = hist.render_turn(last_wire, conv.tools, conv.images())
        assert hist.chain_id == 1
        assert len(rendered.image_spans) == len(rendered.images) == 2 + i + 1
        last_ids = rendered.input_ids

    # Snapshot pre-compaction wire messages stored in AppendOnlyHistory
    saved_history_msgs = list(hist._messages)  # type: ignore[arg-type]
    saved_len = len(saved_history_msgs)

    # Trigger dynamic compaction
    assert conv.maybe_compact(current_tokens=1000) is True
    # Opening images (2) + last 2 intermediate images = 4 images total
    assert conv.images() == [png_open_0, png_open_1, step_imgs[-2], step_imgs[-1]]
    # AppendOnlyHistory's saved prefix must not have been mutated
    assert len(hist._messages) == saved_len  # type: ignore[arg-type]
    # Next render_turn must detect prefix break, increment chain_id, and reset image_history
    assert hist._continues(conv.wire_messages(), conv.tools) is False
    r_after = hist.render_turn(conv.wire_messages(), conv.tools, conv.images())
    assert hist.chain_id == 2
    assert hist.image_history is None
    assert r_after.prefix_length == 0
    assert len(r_after.image_spans) == len(r_after.images) == 4

    # Cross-repo parity check against RPent EpisodeConversation if RPent is importable
    try:
        from robots.rl.protocol.conversation import (
            CompactionConfig as RPentCompactionConfig,
        )
        from robots.rl.protocol.conversation import (
            EpisodeConversation as RPentEpisodeConversation,
        )
    except ImportError:
        return
    rpent_conv = RPentEpisodeConversation(
        system_prompt="SYS",
        user_message="TASK",
        initial_observation_text='{"step": 0}',
        tools=[],
        environment="libero",
        compaction=RPentCompactionConfig(
            strategy="dynamic",
            max_messages=None,
            max_tokens=200,
            keep_messages=4,
            keep_recent_images=2,
            keep_recent_thinking=2,
            preserve_opening_images=True,
        ),
        initial_images=[png_open_0, png_open_1],
        initial_image_cameras=["agentview", "wrist"],
    )
    for i, img in enumerate(step_imgs):
        rpent_conv.append_assistant(
            content=None,
            reasoning_content=f"think {i} " + ("z" * 120),
            tool_calls=[
                {
                    "id": f"c{i}",
                    "type": "function",
                    "function": {"name": "execute_actions", "arguments": "{}"},
                }
            ],
        )
        rpent_conv.append_tool_result(
            tool_name="execute_actions",
            tool_call_id=f"c{i}",
            text=f'{{"step": {i + 1}}}',
            images=[img],
        )
    assert rpent_conv.maybe_compact(current_tokens=1000) is True
    assert rpent_conv.wire_messages() == conv.wire_messages()
    assert rpent_conv.images() == conv.images()


def test_harness_v2_5env_mixed_simulators_and_binary_open() -> None:
    """Verify 5-env joint RL quota validation and binary /sessions/open unpacking."""
    import asyncio
    import struct

    import httpx

    from rlinf.agents.rpent.agent_loop import (
        _BINARY_EXECUTE_MEDIA_TYPE,
        RPentAgentLoopWorker,
    )

    cfg = OmegaConf.create(
        {
            "algorithm": {"group_size": 8},
            "data": {"rollout_batch_size": 5, "sampling_batch_size": 10},
            "env": {
                "rpent": {
                    env_name: {
                        "endpoint": f"http://{env_name}.invalid:28560",
                        "train_data_paths": f"/tmp/{env_name}.jsonl",
                        "rollout_episodes": 8,
                        "sampling_episodes": 16,
                    }
                    for env_name in (
                        "libero",
                        "robotwin",
                        "robodojo",
                        "robolab",
                        "metaworld",
                    )
                }
            },
            "tools": {
                "rpent": {
                    "max_episode_steps": 10000,
                    "max_actions_per_call": 3,
                    "image_size": None,
                    "include_jaw_mm": True,
                    "record_artifacts": False,
                }
            },
        }
    )
    sims = mixed_simulators(cfg)
    assert set(sims) == {"libero", "robotwin", "robodojo", "robolab", "metaworld"}
    assert all(s.rollout_groups == 1 and s.sampling_groups == 2 for s in sims.values())

    png_bytes = b"\x89PNG\r\n\x1a\nstep0"
    seen_payload: dict = {}

    def serve(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("accept") == _BINARY_EXECUTE_MEDIA_TYPE
        seen_payload.update(json.loads(request.content))
        meta = {
            "session_id": "sid-bin-0",
            "environment": "metaworld",
            "system_prompt": "SYS",
            "user_message": "USR",
            "initial_observation": "{}",
            "image_cameras": ["corner2"],
            "tools": [],
            "done": False,
            "success": False,
            "truncated": False,
        }
        meta_b = json.dumps(meta).encode("utf-8")
        body = (
            struct.pack("!I", len(meta_b))
            + meta_b
            + struct.pack("!I", 1)
            + struct.pack("!I", len(png_bytes))
            + png_bytes
        )
        return httpx.Response(
            200,
            content=body,
            headers={"content-type": _BINARY_EXECUTE_MEDIA_TYPE},
        )

    async def _run() -> None:
        worker = object.__new__(RPentAgentLoopWorker)
        worker.cfg = cfg
        worker._simulators = sims
        worker._thinking_enabled = True
        worker._generation_cohort_id = "coh-1"
        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            opened, imgs = await worker._open_session(
                client,
                "http://metaworld.invalid:28560",
                {"environment": "metaworld", "task_name": "reach-v3", "seed": 0},
            )
            assert opened["session_id"] == "sid-bin-0"
            assert imgs == [png_bytes]
            assert seen_payload["image_size"] is None
            assert seen_payload["include_jaw_mm"] is True

    asyncio.run(_run())


def test_uneven_dp_pad_rows_balance_and_loss_normalization(monkeypatch) -> None:
    """Verify uneven-DP group balancing, CP>1 dummy row padding, and unbiased scaling."""
    import torch

    from rlinf.algorithms.loss_scales import restore_source_dp_normalization
    from rlinf.data.schema.actor_batch import pad_actor_batch_rows
    from rlinf.utils.distributed import balance_rollout_groups

    # 1. pad_actor_batch_rows with CP>1 min_row_len = tp * cp * 2 = 16
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda tensor, op=None, group=None: tensor.fill_(4),
    )
    batch = {
        "input_ids": [torch.tensor([1, 2, 3]), torch.tensor([4, 5])],
        "attention_mask": [
            torch.tensor([True, True, True]),
            torch.tensor([True, True]),
        ],
        "response_mask": [
            torch.tensor([False, True, True]),
            torch.tensor([False, True]),
        ],
        "advantages": [
            torch.tensor([0.0, 1.0, 1.0]),
            torch.tensor([0.0, -1.0]),
        ],
        "loss_scales": [
            torch.tensor([0.0, 0.5, 0.5]),
            torch.tensor([0.0, 1.0]),
        ],
        "idx_to_traj": [0, 1],
        "multi_modal_inputs": [{"pixel_values": torch.zeros(1)}, None],
        "rewards": torch.tensor([1.0, 0.0]),
    }
    padded = pad_actor_batch_rows(
        batch, divisor=2, dp_group=None, device="cpu", min_row_len=16
    )
    assert len(padded["input_ids"]) == 4
    assert len(padded["multi_modal_inputs"]) == 4
    assert padded["multi_modal_inputs"][2:] == [None, None]
    assert padded["idx_to_traj"][2:] == [0, 0]
    assert padded["rewards"].tolist() == [1.0, 0.0, 0.0, 0.0]
    for dummy_idx in (2, 3):
        assert padded["input_ids"][dummy_idx].shape == (16,)
        assert padded["attention_mask"][dummy_idx].shape == (16,)
        assert padded["attention_mask"][dummy_idx].all()
        assert not padded["response_mask"][dummy_idx].any()
        assert padded["advantages"][dummy_idx].abs().sum().item() == 0.0
        assert padded["loss_scales"][dummy_idx].abs().sum().item() == 0.0

    # 2. balance_rollout_groups with 16 groups across 6 DP ranks (uneven: 3,3,3,3,2,2)
    world_size = 6
    per_rank_costs = [
        [1000, 900, 100],
        [800, 700, 200],
        [600, 500, 300],
        [450, 400, 350],
        [250, 150],
        [120, 80],
    ]
    # Simulate all 6 ranks in-process with a shared in-memory all_to_all buffer
    rank_results = [
        [
            SimpleNamespace(input_ids=[list(range(c))], tag=(r, i))
            for i, c in enumerate(costs)
        ]
        for r, costs in enumerate(per_rank_costs)
    ]

    def _run_balance_all_ranks():
        # Run a two-phase simulation: capture sends from all ranks, then deliver receives
        monkeypatch.setattr(
            torch.distributed, "get_world_size", lambda g=None: world_size
        )
        monkeypatch.setattr(torch.distributed, "get_backend", lambda g=None: "gloo")

        def _fake_all_gather_obj(out, obj, group=None):
            for idx, rank_costs in enumerate(per_rank_costs):
                out[idx] = rank_costs

        monkeypatch.setattr(
            torch.distributed, "all_gather_object", _fake_all_gather_obj
        )

        # Phase A: capture outgoing sizes & byte payloads from each rank
        send_chunks: list[list[bytes]] = [[b""] * world_size for _ in range(world_size)]
        for r in range(world_size):
            monkeypatch.setattr(torch.distributed, "get_rank", lambda g=None, _r=r: _r)
            sizes_seen: list[list[int]] = []

            def _capture_a2a(
                output,
                input,
                output_split_sizes=None,
                input_split_sizes=None,
                group=None,
                _r=r,
            ):
                if input_split_sizes is None:
                    sizes_seen.append(input.tolist())
                    output.zero_()
                else:
                    raw = input.numpy().tobytes()
                    off = 0
                    for dst, sz in enumerate(input_split_sizes):
                        send_chunks[_r][dst] = raw[off : off + sz]
                        off += sz

            monkeypatch.setattr(torch.distributed, "all_to_all_single", _capture_a2a)
            try:
                balance_rollout_groups(rank_results[r], dp_group=None)
            except KeyError:
                pass  # Expected in capture phase when recv is empty

        # Phase B: deliver real all-to-all payloads and collect final balanced buckets
        balanced_buckets = []
        for r in range(world_size):
            monkeypatch.setattr(torch.distributed, "get_rank", lambda g=None, _r=r: _r)

            def _deliver_a2a(
                output,
                input,
                output_split_sizes=None,
                input_split_sizes=None,
                group=None,
                _r=r,
            ):
                if input_split_sizes is None:
                    for src in range(world_size):
                        output[src] = len(send_chunks[src][_r])
                else:
                    joined = b"".join(send_chunks[src][_r] for src in range(world_size))
                    if joined:
                        output.copy_(
                            torch.frombuffer(bytearray(joined), dtype=torch.uint8)
                        )

            monkeypatch.setattr(torch.distributed, "all_to_all_single", _deliver_a2a)
            balanced_buckets.append(
                balance_rollout_groups(rank_results[r], dp_group=None)
            )
        return balanced_buckets

    balanced = _run_balance_all_ranks()
    assert len(balanced) == world_size
    assert all(len(bucket) >= 1 for bucket in balanced)
    all_tags = [item.tag for bucket in balanced for item in bucket]
    assert len(all_tags) == 16
    assert len(set(all_tags)) == 16

    # 3. restore_source_dp_normalization with uneven_dp_groups=True normalizes uniformly
    # Suppose global total sequences = 64 across world_size = 6, local rank holds 8 sequences.
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda g=None: 6)
    global_counts = torch.tensor([12, 12, 12, 12, 8, 8], dtype=torch.long)
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda tensor, op=None, group=None: tensor.copy_(global_counts),
    )
    norm_batch = {
        "extra:source_dp": torch.tensor([0, 0, 1, 2, 3, 4, 5, 5], dtype=torch.long),
        "advantages": [torch.tensor([1.0]) for _ in range(8)],
    }
    ctx = {"folding_scale": ["group_level"], "uneven_dp_groups": True}
    restore_source_dp_normalization(norm_batch, ctx, dp_group=None, device="cpu")
    expected_ratio = 64.0 / (6 * 8)
    for adv in norm_batch["advantages"]:
        assert adv.item() == pytest.approx(expected_ratio)


def test_aggregate_agent_metrics_handles_sparse_per_env_keys() -> None:
    """Verify multi-env async agent metrics tolerate keys absent on some workers."""
    from rlinf.utils.metric_utils import aggregate_agent_metrics

    agg = aggregate_agent_metrics(
        [
            {
                "__mean__/rpent/success_rate": (1, 2),
                "__mean__/rpent/libero/success_rate": (1, 2),
                "__sum__/rpent/episodes": 2,
            },
            {
                "__mean__/rpent/success_rate": (2, 2),
                "__mean__/rpent/robolab/success_rate": (2, 2),
                "__sum__/rpent/episodes": 2,
                "__max__/rpent/max_turns": 6,
            },
        ]
    )
    assert agg["rpent/success_rate"] == pytest.approx(0.75)
    assert agg["rpent/libero/success_rate"] == pytest.approx(0.5)
    assert agg["rpent/robolab/success_rate"] == pytest.approx(1.0)
    assert agg["rpent/episodes"] == pytest.approx(4.0)
    assert agg["rpent/max_turns"] == pytest.approx(6.0)


def test_rpent_async_infra_failure_discards_group_instead_of_crashing() -> None:
    """In async mode, exhausting infra retries raises GroupDiscarded; sync mode still raises."""
    import asyncio

    from rlinf.agents.rpent.agent_loop import RPentAgentLoopWorker, RPentEpisodeError
    from rlinf.workers.agent.agent_loop import GroupDiscarded

    task_json = json.dumps(
        {"environment": "robolab", "task_name": "BrokenTask", "seed": 0}
    )

    def _make_worker(synchronous: bool):
        worker = RPentAgentLoopWorker.__new__(RPentAgentLoopWorker)
        worker.cfg = OmegaConf.create(
            {
                "runner": {"synchronous": synchronous, "async_mode": not synchronous},
                "agentloop": {"max_infra_retries": 1, "infra_retry_backoff_s": 0.0},
            }
        )
        warnings: list[str] = []
        worker.log_warning = warnings.append

        async def _always_fail(_task):
            raise RPentEpisodeError(
                "HTTP 500 AttributeError: no bowl", kind="env_setup"
            )

        worker._run_episode = _always_fail
        return worker, warnings

    async_worker, async_warnings = _make_worker(synchronous=False)
    with pytest.raises(GroupDiscarded) as exc_info:
        asyncio.run(async_worker.run_one_query([], [task_json]))
    assert exc_info.value.reason == "rpent_env_setup"
    assert any("Discarding async RPent group" in w for w in async_warnings)

    sync_worker, _ = _make_worker(synchronous=True)
    with pytest.raises(RPentEpisodeError, match="no bowl"):
        asyncio.run(sync_worker.run_one_query([], [task_json]))


def test_image_replay_bf16_storage_and_safe_cleanup(tmp_path) -> None:
    """store_pixels persists BF16 tensors and cleanup_replay_dirs removes only training_images."""
    import torch
    from safetensors.torch import load_file

    from rlinf.utils.image_replay import (
        cleanup_replay_dirs,
        collect_replay_dirs,
        collect_result_replay_dirs,
        replay_pixels,
        store_pixels,
    )

    ep_dir = tmp_path / "ep_abc123"
    img_dir = ep_dir / "training_images"
    fp32_pixels = torch.randn(8, 12, dtype=torch.float32)
    entry = {
        "pixel_values": fp32_pixels,
        "image_grid_thw": torch.tensor([[1, 2, 4]], dtype=torch.long),
    }
    store_pixels(entry, img_dir)

    assert "pixel_values" not in entry
    assert len(entry["pixel_refs"]) == 1
    saved_path = Path(entry["pixel_refs"][0]["path"])
    assert load_file(str(saved_path))["pixels"].dtype == torch.bfloat16
    replayed = replay_pixels(entry)
    assert replayed.dtype == torch.bfloat16
    assert torch.equal(replayed, fp32_pixels.to(torch.bfloat16))

    # Artifact file in ep_dir must be preserved when training_images is deleted.
    artifact_file = ep_dir / "trajectory.json"
    artifact_file.write_text("{}")
    other_dir = tmp_path / "do_not_delete"
    other_dir.mkdir()
    (other_dir / "keep.txt").write_text("keep")

    dirs = collect_replay_dirs([entry])
    assert dirs == {img_dir.resolve()}
    assert collect_result_replay_dirs({"multi_modal_inputs": [entry]}) == {
        img_dir.resolve()
    }

    removed = cleanup_replay_dirs([*dirs, other_dir])
    assert removed == 1
    assert not img_dir.exists()
    assert artifact_file.exists()
    assert (other_dir / "keep.txt").exists()

    # Without extra artifacts, empty episode dir is also removed cleanly.
    ep2_dir = tmp_path / "ep_empty"
    img2_dir = ep2_dir / "training_images"
    entry2 = {
        "pixel_values": fp32_pixels,
        "image_grid_thw": torch.tensor([[1, 2, 4]], dtype=torch.long),
    }
    store_pixels(entry2, img2_dir)
    assert cleanup_replay_dirs(collect_replay_dirs([entry2])) == 1
    assert not ep2_dir.exists()


def test_qwen35_parser_null_before_string_and_oneof() -> None:
    """Optional string|null schema parses literal null/None as Python None."""
    from rlinf.agents.tool_call.parsers import Qwen35ToolCallParser

    anyof_schema = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    oneof_schema = {"oneOf": [{"type": "string"}, {"type": "null"}]}
    assert Qwen35ToolCallParser._argument("null", anyof_schema) is None
    assert Qwen35ToolCallParser._argument("None", anyof_schema) is None
    assert Qwen35ToolCallParser._argument("hello", anyof_schema) == "hello"
    assert Qwen35ToolCallParser._argument("null", oneof_schema) is None
    assert Qwen35ToolCallParser._argument("null", {"type": "string"}) == "null"


def test_restore_source_dp_normalization_always_uniform(monkeypatch) -> None:
    """restore_source_dp_normalization applies uniform global scaling even for even DP groups."""
    import torch

    from rlinf.algorithms.loss_scales import restore_source_dp_normalization

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda g=None: 4)
    global_counts = torch.tensor([16, 8, 8, 8], dtype=torch.long)
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda tensor, op=None, group=None: tensor.copy_(global_counts),
    )
    batch = {
        "extra:source_dp": torch.tensor([0, 0, 1, 2, 3], dtype=torch.long),
        "advantages": [torch.tensor([1.0]) for _ in range(5)],
    }
    restore_source_dp_normalization(
        batch,
        {"folding_scale": ["group_level"], "uneven_dp_groups": False},
        dp_group=None,
        device="cpu",
    )
    expected = 40.0 / (4 * 5)
    for adv in batch["advantages"]:
        assert adv.item() == pytest.approx(expected)


def test_rpent_history_alignment_and_rollback() -> None:
    """Verify Qwen3.5 smart_resize tokens, retry cutoff, NaN guard, and request() rollback."""
    import io

    from PIL import Image

    from rlinf.agents.rpent.history import (
        AppendOnlyHistory,
        CompactionConfig,
        EpisodeConversation,
        LogicalMessage,
        _image_tokens,
        find_safe_cutoff,
        merge_prefix_turns,
    )
    from rlinf.workers.agent.agent_loop import AgentLoopOutput

    def _png(w: int, h: int) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (w, h), (10, 20, 30)).save(buf, format="PNG")
        return buf.getvalue()

    assert _image_tokens(_png(512, 512)) == 256
    assert _image_tokens(_png(320, 240)) == 80
    assert _image_tokens(_png(768, 432)) == 336
    assert _image_tokens(_png(640, 480)) == 300

    # find_safe_cutoff must not split between an assistant turn and its retry feedback.
    msgs = [
        LogicalMessage(kind="opening", wire=({"role": "user", "content": "start"},)),
        LogicalMessage(
            kind="assistant", wire=({"role": "assistant", "content": "bad"},)
        ),
        LogicalMessage(kind="retry", wire=({"role": "user", "content": "fix"},)),
    ]
    assert find_safe_cutoff(msgs, keep_messages=1) == 1

    # NaN and malformed short box/z_range must trigger retry rather than IndexError.
    tools = [
        {
            "type": "function",
            "function": {
                "name": "back_project",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "box": {"type": "array"},
                        "z_range_cm": {"type": "array"},
                    },
                },
            },
        }
    ]
    conv = EpisodeConversation(
        system_prompt="sys",
        user_message="task",
        initial_observation_text="{}",
        tools=tools,
        environment="libero",
        compaction=CompactionConfig(strategy="dynamic", keep_recent_thinking=1),
    )
    err_kind, _, _, should_retry = conv.validate_or_retry(
        [{"id": "call_0_0", "name": "back_project", "arguments": {"box": [1, 2]}}]
    )
    assert err_kind == "tool_arguments" and should_retry is True

    conv2 = EpisodeConversation(
        system_prompt="sys",
        user_message="task",
        initial_observation_text="{}",
        tools=tools,
        environment="libero",
    )
    err_kind, _, _, should_retry = conv2.validate_or_retry(
        [
            {
                "id": "call_0_0",
                "name": "back_project",
                "arguments": {"z_range_cm": [float("nan"), 1.0]},
            }
        ]
    )
    assert err_kind == "tool_arguments" and should_retry is True

    # AppendOnlyHistory.request() rolls back on uncommitted continue/exit.
    fake_tok = SimpleNamespace(
        tokenizer=SimpleNamespace(convert_tokens_to_ids=lambda _: 999)
    )
    hist = AppendOnlyHistory(fake_tok)
    assert hist.chain_id == 0
    for _ in range(1):
        with hist.request() as _commit:
            hist._begin_chain()
            assert hist.chain_id == 1
            continue
    assert hist.chain_id == 0
    with hist.request() as commit:
        hist._begin_chain()
        commit()
    assert hist.chain_id == 1

    # merge_prefix_turns handles version_start=None on first turn symmetrically.
    t0 = AgentLoopOutput(
        prompt_ids=[1, 2],
        response_ids=[3, 4],
        response_text="a",
        version_start=None,
        version_end=None,
        extra_fields={"turn_id": 0, "chain_id": 1},
    )
    t1 = AgentLoopOutput(
        prompt_ids=[1, 2, 3, 4, 5],
        response_ids=[6, 7],
        response_text="b",
        version_start=2,
        version_end=3,
        extra_fields={"turn_id": 1, "chain_id": 1},
    )
    merged = merge_prefix_turns([t0, t1], max_scored_tokens=100)
    assert len(merged) == 1
    assert merged[0].version_start == 2
    assert merged[0].version_end == 3


def test_unpack_execute_response_strict_bounds() -> None:
    """Truncated or trailing binary execute frames raise ValueError cleanly."""
    import struct

    from rlinf.agents.rpent.agent_loop import _unpack_execute_response

    meta = b'{"ok":true}'
    valid = (
        struct.pack("!I", len(meta))
        + meta
        + struct.pack("!I", 1)
        + struct.pack("!I", 3)
        + b"abc"
    )
    parsed_meta, imgs = _unpack_execute_response(valid)
    assert parsed_meta == {"ok": True}
    assert imgs == [b"abc"]

    with pytest.raises(ValueError):
        _unpack_execute_response(valid[:-1])
    with pytest.raises(ValueError):
        _unpack_execute_response(valid + b"extra")


def test_rpent_config_guards_and_runner_resume() -> None:
    """Verify config guards and AsyncAgentRunner dataloader checkpoint override."""
    from rlinf.config import validate_rpent_async_cfg
    from rlinf.runners.async_agent_runner import AsyncAgentRunner

    bad_loss_cfg = OmegaConf.create(
        {
            "runner": {"async_mode": False, "synchronous": True},
            "tools": {"rpent": {"max_episode_steps": 100}},
            "algorithm": {
                "loss_scales": ["group_level", "agent_level", "turn_level"],
                "use_valid_token_scale": True,
            },
        }
    )
    with pytest.raises(ValueError, match="turn_level"):
        validate_rpent_async_cfg(bad_loss_cfg)

    bad_async_cfg = OmegaConf.create(
        {
            "runner": {"async_mode": True, "synchronous": True},
            "tools": {"rpent": {"max_episode_steps": 100}},
            "algorithm": {"loss_scales": [], "use_valid_token_scale": True},
        }
    )
    with pytest.raises(ValueError, match="synchronous=False"):
        validate_rpent_async_cfg(bad_async_cfg)

    # AsyncAgentRunner._load_dataloader_checkpoint delegates to _load_buffer_checkpoint.
    runner = AsyncAgentRunner.__new__(AsyncAgentRunner)
    called = []
    runner._load_buffer_checkpoint = lambda: called.append("buffer")
    runner.train_dataloader = SimpleNamespace(
        load_state_dict=lambda _: (_ for _ in ()).throw(
            AssertionError("must not touch base train_dataloader")
        )
    )
    runner._load_dataloader_checkpoint()
    assert called == ["buffer"]


def test_megatron_ensure_onloaded_respects_disaggregated_offload_flags() -> None:
    """Disaggregated mode (offload_grad=False) must not offload grads after save_checkpoint."""
    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        MegatronModelManager,
    )

    mgr = MegatronModelManager.__new__(MegatronModelManager)
    mgr.is_weight_offloaded = False
    mgr.is_optimizer_offloaded = False
    mgr._cfg = OmegaConf.create(
        {"offload_weight": False, "offload_grad": False, "offload_optimizer": False}
    )
    calls: list[str] = []
    mgr.offload_model_weights_and_grad = lambda **kw: calls.append(f"wg:{kw}")
    mgr.offload_megatron_optimizer = lambda: calls.append("opt")

    with mgr.ensure_onloaded_and_then_offload():
        pass
    assert calls == []

    # Collocated mode still offloads as configured.
    mgr._cfg = OmegaConf.create(
        {"offload_weight": True, "offload_grad": True, "offload_optimizer": True}
    )
    with mgr.ensure_onloaded_and_then_offload():
        pass
    assert calls == ["wg:{'offload_grad': True, 'offload_weight': True}", "opt"]


def test_trajectory_mean_loss_scales_invariant_to_compaction_and_dp_balance(
    monkeypatch,
) -> None:
    """Trajectory-Mean GRPO gives identical weight to short 1-chain and compacted 3-chain trajectories."""
    import torch

    from rlinf.algorithms.loss_scales import (
        agent_scale,
        group_scale,
        restore_source_dp_normalization,
        turn_scale,
    )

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
        tensor.copy_(torch.tensor([3, 7], dtype=tensor.dtype, device=tensor.device))

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)
    restore_source_dp_normalization(batch, ctx, dp_group=None, device="cpu")

    row_losses = []
    for adv, ls, m in zip(batch["advantages"], batch["loss_scales"], masks):
        row_losses.append((-(adv * ls)[m]).mean().item())
    traj0_total = row_losses[0]
    traj1_total = sum(row_losses[1:])
    assert abs(traj0_total + traj1_total) < 1e-6, (
        f"Imbalanced: {traj0_total} vs {traj1_total}"
    )
    assert abs(row_losses[2] / row_losses[1] - 3.0) < 1e-6
    assert abs(row_losses[3] / row_losses[1] - 2.0) < 1e-6


def test_rpent_episode_error_backoff_retry_and_async_group_discarded(
    monkeypatch,
) -> None:
    """Layer 3: run_one_query retries with exponential backoff and discards group cleanly in async mode."""
    import asyncio

    from rlinf.agents.rpent import agent_loop as rpent_al
    from rlinf.agents.rpent.agent_loop import RPentAgentLoopWorker, RPentEpisodeError
    from rlinf.data.schema.reasoning_results import DiscardedGroup
    from rlinf.workers.agent.agent_loop import GroupDiscarded

    assert not issubclass(RPentEpisodeError, GroupDiscarded)

    sleeps: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(rpent_al.asyncio, "sleep", _fake_sleep)
    monkeypatch.setattr(rpent_al.random, "uniform", lambda a, b: 1.0)

    async def _run() -> None:
        worker = object.__new__(RPentAgentLoopWorker)
        worker.cfg = OmegaConf.create(
            {
                "runner": {"synchronous": False, "async_mode": True},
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

        sleeps.clear()
        sibling_cancelled = asyncio.Event()
        worker.cfg.agentloop.max_infra_retries = 0

        async def _always_oom(task):
            if getattr(_always_oom, "first", True):
                _always_oom.first = False
                raise RPentEpisodeError("exhausted GPU OOM", kind="env_setup")
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                sibling_cancelled.set()
                raise

        worker._run_episode = _always_oom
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

        started = asyncio.Event()
        sibling_started = asyncio.Event()
        sibling_cancelled.clear()
        emitted.clear()

        async def _deterministic(task):
            if not started.is_set():
                started.set()
                await sibling_started.wait()
                raise RPentEpisodeError(
                    "wrong environment", kind="env_setup", retryable=False
                )
            try:
                sibling_started.set()
                await asyncio.Future()
            except asyncio.CancelledError:
                sibling_cancelled.set()
                raise

        worker._run_episode = _deterministic
        with pytest.raises(RPentEpisodeError, match="wrong environment"):
            await worker.run_agentloop_rollout_group(
                input_ids=[1, 2],
                answer=json.dumps({"environment": "robotwin"}),
                group_size=2,
                output_channel=_FakeChan(),
                group_id=43,
                task_name="robotwin",
            )
        assert sibling_cancelled.is_set()
        assert not emitted

    asyncio.run(_run())


def test_all_rpent_configs_enable_cuda_graph_and_10k_episode_steps() -> None:
    """Every RUA-R1 RLinf config must enable SGLang CUDA graphs and 10K step budgets."""
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    cfg_dir = (
        Path(__file__).resolve().parents[3] / "examples" / "agent" / "rpent" / "config"
    )
    yaml_files = sorted(cfg_dir.rglob("*.yaml"))
    assert len(yaml_files) == 6
    with initialize_config_dir(version_base="1.1", config_dir=str(cfg_dir)):
        for path in yaml_files:
            cfg_name = str(path.relative_to(cfg_dir).with_suffix(""))
            cfg = compose(config_name=cfg_name)
            assert cfg.rollout.enforce_eager is False, (
                f"{cfg_name}: enforce_eager must be False"
            )
            assert int(cfg.rollout.cuda_graph_max_bs) >= 4, (
                f"{cfg_name}: cuda_graph_max_bs too small"
            )
            assert int(cfg.tools.rpent.max_episode_steps) == 10000, (
                f"{cfg_name}: max_episode_steps != 10000"
            )
            assert int(cfg.algorithm.sampling_params.max_new_tokens) <= 12288, (
                f"{cfg_name}: max_new_tokens exceeds 12K ({cfg.algorithm.sampling_params.max_new_tokens})"
            )


def test_async_mixed_simulators_allows_zero_floor_and_validates_stage1_128gpu_config() -> (
    None
):
    """Async mode permits zero per-task floor and 128-GPU Stage 1 config resolves cleanly."""
    from pathlib import Path

    from hydra import compose, initialize_config_dir
    from torch.utils.data import ConcatDataset, Dataset

    from rlinf.agents.rpent.simulators import mixed_simulators
    from rlinf.workers.rollout_buffer.rollout_buffer_worker import RolloutBuffer

    cfg_dir = (
        Path(__file__).resolve().parents[3] / "examples" / "agent" / "rpent" / "config"
    )
    with initialize_config_dir(version_base="1.1", config_dir=str(cfg_dir)):
        cfg = compose(
            config_name="train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu"
        )

    assert int(cfg.cluster.num_nodes) == 16
    assert int(cfg.runner.max_steps) == 65
    assert int(cfg.runner.save_interval) == 13
    assert int(cfg.data.rollout_batch_size) == 128
    assert int(cfg.algorithm.group_size) == 8
    assert int(cfg.algorithm.n_minibatches) == 2
    assert cfg.algorithm.shuffle_rollout is True
    assert cfg.algorithm.recompute_logprobs is True
    assert cfg.algorithm.importance_sampling_fix is True
    assert float(cfg.algorithm.importance_sampling_clip) == pytest.approx(2.0)
    assert float(cfg.algorithm.importance_sampling_mask_low) == pytest.approx(0.2)
    assert float(cfg.algorithm.importance_sampling_mask_high) == pytest.approx(5.0)
    assert cfg.algorithm.grpo_normalize_std is False
    assert list(cfg.algorithm.loss_scales) == [
        "group_level",
        "agent_level",
        "turn_level",
    ]
    assert cfg.algorithm.use_valid_token_scale is False
    assert cfg.algorithm.down_sampling.do_down_sampling is True
    assert cfg.algorithm.down_sampling.down_sampling_config.reject_equal_reward is True
    assert int(cfg.algorithm.sampling_params.max_new_tokens) == 8192
    assert int(cfg.agentloop.max_actor_accept_staleness) == 4
    assert int(cfg.agentloop.max_turns) == 40
    assert int(cfg.agentloop.max_turns_per_env.robodojo) == 60
    assert int(cfg.tools.rpent.max_actions_per_call) == 4
    assert int(cfg.agentloop.max_scored_tokens) == 32768
    assert int(cfg.agentloop.history_compaction.keep_messages) == 6
    assert int(cfg.agentloop.history_compaction.keep_recent_images) == 2
    assert int(cfg.agentloop.history_compaction.keep_recent_thinking) == 2
    assert int(cfg.rollout_buffer.max_buffered_groups) == 704
    assert float(cfg.rollout_buffer.max_ready_buffer_factor) == pytest.approx(1.3)
    assert int(cfg.rollout_buffer.max_dropped_groups_per_step) == 256
    assert float(cfg.rollout.gpu_memory_utilization) == pytest.approx(0.82)
    assert int(cfg.rollout.max_running_requests) == 64
    assert int(cfg.rollout.cuda_graph_max_bs) == 64
    assert cfg.session_server.enable is True
    assert cfg.rollout.env_vars.PYTORCH_ALLOC_CONF == "expandable_segments:False"
    assert cfg.rollout.env_vars.PYTORCH_CUDA_ALLOC_CONF == "expandable_segments:False"
    assert cfg.actor.env_vars.PYTORCH_ALLOC_CONF == "expandable_segments:True"
    assert cfg.actor.env_vars.PYTORCH_CUDA_ALLOC_CONF == "expandable_segments:True"
    assert cfg.actor.optim.optimizer_cpu_offload is True
    assert float(cfg.actor.optim.optimizer_offload_fraction) == pytest.approx(1.0)
    assert cfg.actor.optim.use_precision_aware_optimizer is True

    sims = mixed_simulators(cfg)
    assert list(sims.keys()) == [
        "robolab",
        "libero",
        "maniskill",
        "robopaint",
        "metaworld",
    ]
    assert {k: v.rollout_groups for k, v in sims.items()} == {
        "robolab": 2,
        "robopaint": 12,
        "maniskill": 16,
        "libero": 20,
        "metaworld": 14,
    }
    assert {k: v.sampling_groups for k, v in sims.items()} == {
        "robolab": 40,
        "robopaint": 30,
        "maniskill": 48,
        "libero": 64,
        "metaworld": 26,
    }

    # Sync mode must still reject rollout_episodes == 0
    sync_cfg = OmegaConf.create(
        {
            "runner": {"async_mode": False},
            "algorithm": {"group_size": 8},
            "data": {"rollout_batch_size": 4, "sampling_batch_size": 4},
            "env": {
                "rpent": {
                    "libero": {
                        "endpoint": "http://127.0.0.1:28561",
                        "train_data_paths": "a.jsonl",
                        "rollout_episodes": 32,
                        "sampling_episodes": 32,
                    },
                    "maniskill": {
                        "endpoint": "http://127.0.0.1:28567",
                        "train_data_paths": "b.jsonl",
                        "rollout_episodes": 0,
                        "sampling_episodes": 8,
                    },
                }
            },
        }
    )
    with pytest.raises(ValueError, match="positive multiple"):
        mixed_simulators(sync_cfg)

    # Verify RolloutBuffer saturates all 208 active-episode refill slots across the 5 Stage-1 envs
    class _DummyDS(Dataset):
        def __len__(self) -> int:
            return 256

        def __getitem__(self, idx: int) -> dict:
            return {"idx": idx, "prompt": [1, 2], "answer": "{}"}

    buf = RolloutBuffer(cfg, ConcatDataset([_DummyDS() for _ in range(5)]))
    admitted: dict[str, int] = {}
    for step in range(208):
        task, reason = buf.select_next_task()
        assert task is not None and reason is None
        buf.issue_group(step, task)
        admitted[task] = admitted.get(task, 0) + 1
    assert admitted == {
        "robolab": 40,
        "robopaint": 30,
        "maniskill": 48,
        "libero": 64,
        "metaworld": 26,
    }
    next_task, block_reason = buf.select_next_task()
    assert next_task is None and block_reason == "episode_limit"


def test_merge_prefix_turns_maintains_invalid_response_mask_and_token_budget() -> None:
    """merge_prefix_turns aligns invalid_response_mask across gaps while counting invalid tokens in budget."""
    t_valid0 = AgentLoopOutput(
        prompt_ids=[1, 2, 3],
        response_ids=[10, 11],
        response_logprobs=[-0.1, -0.2],
        extra_fields={"turn_id": 0, "chain_id": 0, "invalid_tool_call": False},
    )
    t_invalid1 = AgentLoopOutput(
        prompt_ids=[1, 2, 3, 10, 11, 90, 91],
        response_ids=[20, 21, 22],
        response_logprobs=[-0.3, -0.4, -0.5],
        extra_fields={"turn_id": 1, "chain_id": 0, "invalid_tool_call": True},
    )
    t_valid2 = AgentLoopOutput(
        prompt_ids=[1, 2, 3, 10, 11, 90, 91, 20, 21, 22, 92],
        response_ids=[30, 31],
        response_logprobs=[-0.6, -0.7],
        is_end=True,
        extra_fields={"turn_id": 2, "chain_id": 0, "invalid_tool_call": False},
    )

    merged = merge_prefix_turns([t_valid0, t_invalid1, t_valid2], max_scored_tokens=16)
    assert len(merged) == 1
    row = merged[0]
    assert row.response_ids == [10, 11, 90, 91, 20, 21, 22, 92, 30, 31]
    assert row.response_mask == [1, 1, 0, 0, 1, 1, 1, 0, 1, 1]
    assert row.extra_fields["invalid_response_mask"] == [0, 0, 0, 0, 1, 1, 1, 0, 0, 0]
    assert len(row.extra_fields["invalid_response_mask"]) == len(row.response_mask)
    assert row.extra_fields["invalid_tool_call"] is True
    assert row.extra_fields["invalid_tool_turns"] == 1

    # Invalid turn's 3 tokens still count toward max_scored_tokens budget (2 + 3 > 4 -> split).
    split = merge_prefix_turns([t_valid0, t_invalid1, t_valid2], max_scored_tokens=4)
    assert len(split) == 3
    assert split[0].extra_fields["invalid_response_mask"] == [0, 0]
    assert split[1].extra_fields["invalid_response_mask"] == [1, 1, 1]
    assert split[2].extra_fields["invalid_response_mask"] == [0, 0]


@pytest.mark.parametrize("merge_turns", [True, False])
def test_invalid_tool_call_asymmetric_group_advantage_gating_continuous_rewards(
    merge_turns: bool,
) -> None:
    """Continuous-reward groups gate invalid tool calls strictly by R_i >= mean_r vs R_i < mean_r."""
    import asyncio

    import httpx

    from rlinf.agents.rpent.agent_loop import RPentAgentLoopWorker

    cfg = OmegaConf.create(
        {
            "runner": {"async_mode": True, "synchronous": False},
            "algorithm": {"group_size": 4, "sampling_params": {"max_new_tokens": 64}},
            "data": {"rollout_batch_size": 1, "sampling_batch_size": 1},
            "agentloop": {
                "merge_prefix_turns": merge_turns,
                "max_scored_tokens": 64,
                "max_turns": 3,
                "max_output_retries": 1,
                "mask_truncated_turn": True,
                "process_reward_envs": ["robolab"],
                "process_reward_cap": 0.5,
                "truncation_penalty": -0.1,
                "protocol_penalty": -0.1,
            },
            "tools": {
                "rpent": {
                    "tool_timeout_s": 5.0,
                    "open_timeout_s": 5.0,
                    "queue_timeout_s": 5.0,
                }
            },
            "env": {
                "rpent": {
                    "robolab": {
                        "endpoint": "http://127.0.0.1:28561",
                        "train_data_paths": "robolab.jsonl",
                    }
                }
            },
        }
    )

    worker = object.__new__(RPentAgentLoopWorker)
    worker.cfg = cfg
    worker._rank = 0
    worker._world_size = 1
    worker.print_outputs = False
    worker.return_logprobs = True
    worker._compaction = None
    worker._thinking_enabled = True
    worker._sample_image_limit = 0
    worker._sample_image_counts = {}
    worker._mask_truncated_turn = True
    worker._process_reward_envs = frozenset({"robolab"})
    worker._process_reward_cap = 0.5
    worker._length_penalty_soft_tokens = 3072
    worker._length_penalty_max_tokens = 8192
    worker._length_penalty_coef = 0.0
    worker._truncation_penalty = -0.1
    worker._max_turns_per_env = {}
    worker._episode_timeout_s_per_env = {}
    worker._tool_timeout_s_per_env = {}
    worker._interrupt_turn_on_timeout = False
    worker._simulators = mixed_simulators(cfg)
    worker._episode_sem = asyncio.Semaphore(16)
    worker.agentic_tokenizer = SimpleNamespace(
        tokenizer=SimpleNamespace(convert_tokens_to_ids=lambda _: 0)
    )
    worker.log_warning = lambda _: None
    worker.extra_keys_turn = [
        "turn_id",
        "turn_ids",
        "tool_names",
        "generate_calls",
        "rollout_weight_versions",
        "invalid_tool_call",
        "invalid_response_mask",
        "invalid_tool_turns",
    ]
    worker.extra_keys_traj = [
        "success",
        "reward",
        "truncated",
        "task",
        "environment",
        "termination_reason",
        "turns",
        "task_reward",
        "progress_score",
        "response_truncated",
        "invalid_tool_turns",
        "invalid_tool_turns_masked_pos",
        "invalid_tool_turns_kept_neg",
        "infra_retries",
        "infra_retry_errors",
    ]

    tools = [
        {
            "type": "function",
            "function": {
                "name": "execute_actions",
                "parameters": {
                    "type": "object",
                    "properties": {"step": {"type": "number"}},
                    "required": ["step"],
                    "additionalProperties": False,
                },
            },
        }
    ]

    def transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/sessions/open":
            body = json.loads(request.content)
            seed_val = body.get("task", body)["seed"]
            return httpx.Response(
                200,
                json={
                    "session_id": f"sid-{seed_val}",
                    "environment": "robolab",
                    "system_prompt": "SYS",
                    "user_message": "TASK",
                    "initial_observation": "{}",
                    "tools": tools,
                    "done": False,
                    "success": False,
                    "truncated": False,
                    "image_cameras": [],
                    "images": [],
                },
            )
        if request.url.path.endswith("/execute"):
            sid = request.url.path.split("/")[2]
            prog = 0.7 if sid == "sid-0" else 0.1
            return httpx.Response(
                200,
                json={
                    "text": '{"ok": true}',
                    "done": False,
                    "success": False,
                    "truncated": False,
                    "progress_score": prog,
                    "images": [],
                },
            )
        return httpx.Response(200, json={"closed": True})

    # Scripts for 4 trajectories in the same group (max_turns=3, max_output_retries=1):
    # - seed 0: valid execute_actions (progress=0.7) -> invalid NaN arg (retry 1/1) ->
    #           valid execute_actions -> request_limit (R_0=0.35, success=False, 1 invalid turn).
    # - seed 1: invalid unknown tool (retry 1/1) -> finish=="length" truncated (R_1=-0.10, 1 invalid turn).
    # - seed 2: valid execute_actions (progress=0.1) -> invalid bad schema (retry 1/1) ->
    #           parallel execute_actions (retry exhausted -> protocol_failed=True, progress zeroed, R_2=-0.10, 2 invalid turns).
    # - seed 3: valid execute_actions (progress=0.1) -> invalid unknown tool (retry 1/1) ->
    #           valid execute_actions -> request_limit (R_3=0.05 == mean_r!, 1 invalid turn).
    # Group rewards: [0.35, -0.10, -0.10, 0.05] -> mean_r = 0.05.
    # - Traj 0 (R=0.35 > 0.05) & Traj 3 (R=0.05 == 0.05): invalid turns MUST be 0-masked!
    # - Traj 1 (R=-0.10 < 0.05) & Traj 2 (R=-0.10 < 0.05): invalid turns MUST stay 1-masked for negative gradient!
    scripts: dict[int, list[tuple[list[int], list[dict], str]]] = {
        0: [
            (
                [11, 12],
                [{"id": "c0", "name": "execute_actions", "arguments": {"step": 1.0}}],
                "stop",
            ),
            (
                [21, 22, 23],
                [
                    {
                        "id": "c1",
                        "name": "execute_actions",
                        "arguments": {"step": float("nan")},
                    }
                ],
                "stop",
            ),
            (
                [31, 32],
                [{"id": "c2", "name": "execute_actions", "arguments": {"step": 2.0}}],
                "stop",
            ),
        ],
        1: [
            (
                [41, 42, 43],
                [{"id": "c3", "name": "nonexistent_tool", "arguments": {}}],
                "stop",
            ),
            ([51, 52], [], "length"),
        ],
        2: [
            (
                [60, 61],
                [{"id": "c4a", "name": "execute_actions", "arguments": {"step": 1.0}}],
                "stop",
            ),
            (
                [62, 63],
                [{"id": "c4", "name": "execute_actions", "arguments": {"bad": 1}}],
                "stop",
            ),
            (
                [71, 72, 73],
                [
                    {"id": "c5", "name": "execute_actions", "arguments": {"step": 1.0}},
                    {"id": "c6", "name": "execute_actions", "arguments": {"step": 2.0}},
                ],
                "stop",
            ),
        ],
        3: [
            (
                [81, 82],
                [{"id": "c7", "name": "execute_actions", "arguments": {"step": 1.0}}],
                "stop",
            ),
            (
                [91, 92],
                [{"id": "c8", "name": "nonexistent_tool", "arguments": {}}],
                "stop",
            ),
            (
                [93, 94],
                [{"id": "c9", "name": "execute_actions", "arguments": {"step": 2.0}}],
                "stop",
            ),
        ],
    }

    current_seed = 0

    async def fake_sample_turn(*, turn_idx: int, **_kwargs):
        resp_ids, calls, finish = scripts[current_seed][turn_idx]
        # Build prefix-compatible prompt_ids across turns for merge_prefix_turns=True
        prompt_ids = [1, 2]
        for prev_idx in range(turn_idx):
            prev_resp, _, _ = scripts[current_seed][prev_idx]
            prompt_ids.extend(prev_resp)
            prompt_ids.append(99)  # 1-token tool-response gap
        out = AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=list(resp_ids),
            response_logprobs=[-0.1] * len(resp_ids),
            is_end=(finish == "stop"),
            extra_fields={
                "turn_id": turn_idx,
                "chain_id": 0,
                "tool_names": [c["name"] for c in calls],
                "generate_calls": 1,
            },
        )
        msg = {"content": "act", "tool_calls": calls}
        return out, calls, msg, finish, 0

    worker._sample_turn = fake_sample_turn

    async def run_group():
        nonlocal current_seed
        outputs = []
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
            worker._http = http
            for seed in range(4):
                current_seed = seed
                ans = [
                    json.dumps(
                        {"environment": "robolab", "task_name": "Stack", "seed": seed}
                    )
                ]
                outputs.append(await worker.run_one_query([1, 2], ans))
        return outputs

    task_results = asyncio.run(run_group())
    assert [r.extra_fields["reward"] for r in task_results] == pytest.approx(
        [0.35, -0.10, -0.10, 0.05]
    )
    assert task_results[2].extra_fields["progress_score"] == 0.0
    assert [r.extra_fields["success"] for r in task_results] == [
        False,
        False,
        False,
        False,
    ]
    assert [r.extra_fields["invalid_tool_turns"] for r in task_results] == [1, 1, 2, 1]

    # Before group packing, invalid turns still carry response_mask == 1 on single episodes.
    if not merge_turns:
        assert task_results[0].single_turn_outputs[1].response_mask == [1, 1, 1]
        assert task_results[0].single_turn_outputs[2].response_mask == [1, 1]
        assert task_results[2].single_turn_outputs[1].response_mask == [1, 1]
        assert task_results[2].single_turn_outputs[2].response_mask == [1, 1, 1]

    group_ans = json.dumps({"environment": "robolab", "task_name": "Stack", "seed": 0})
    extra = worker.gen_extra_fields(task_results, group_ans)
    rollout_res = worker.get_rollout_result(task_results, *extra)

    if merge_turns:
        assert rollout_res.idx_to_traj == [0, 1, 2, 3]
        # Traj 0 (R=0.35 > mean_r): valid [1,1], gap [0], inv [0,0,0], gap [0], valid [1,1]
        assert rollout_res.response_mask[0] == [1, 1, 0, 0, 0, 0, 0, 1, 1]
        # Traj 1 (R=-0.10 < mean_r): inv [1,1,1] KEPT!, gap [0], length-truncated [0,0]
        assert rollout_res.response_mask[1] == [1, 1, 1, 0, 0, 0]
        # Traj 2 (R=-0.10 < mean_r): valid [1,1], gap [0], inv [1,1] KEPT!, gap [0], inv [1,1,1] KEPT!
        assert rollout_res.response_mask[2] == [1, 1, 0, 1, 1, 0, 1, 1, 1]
        # Traj 3 (R=0.05 == mean_r): valid [1,1], gap [0], inv [0,0], gap [0], valid [1,1]
        assert rollout_res.response_mask[3] == [1, 1, 0, 0, 0, 0, 1, 1]
    else:
        traj_masks: dict[int, list[list[int]]] = {0: [], 1: [], 2: [], 3: []}
        for seq_idx, tid in enumerate(rollout_res.idx_to_traj):
            traj_masks[tid].append(rollout_res.response_mask[seq_idx])
        assert traj_masks[0] == [[1, 1], [0, 0, 0], [1, 1]]
        assert traj_masks[1] == [[1, 1, 1], [0, 0]]
        assert traj_masks[2] == [[1, 1], [1, 1], [1, 1, 1]]
        assert traj_masks[3] == [[1, 1], [0, 0], [1, 1]]

    raw_metrics = worker.get_rollout_metrics(rollout_res)
    agg = _aggregate_metrics([raw_metrics])
    assert agg["rpent/invalid_tool_turns"] == pytest.approx(5.0)
    assert agg["rpent/invalid_tool_turns_per_episode"] == pytest.approx(5.0 / 4.0)
    assert agg["rpent/invalid_tool_episode_rate"] == pytest.approx(1.0)
    assert agg["rpent/robolab/invalid_tool_episode_rate"] == pytest.approx(1.0)
    assert agg["rpent/invalid_tool_turns_masked_pos"] == pytest.approx(2.0)
    assert agg["rpent/invalid_tool_turns_kept_neg"] == pytest.approx(3.0)


def test_all_invalid_above_mean_trajectory_produces_safe_all_zero_actor_loss_mask() -> (
    None
):
    """An all-invalid trajectory with R_i >= mean_r yields all-0 response_mask with finite 0 actor loss."""
    import torch

    from rlinf.agents.rpent.agent_loop import apply_group_invalid_tool_mask
    from rlinf.algorithms.advantages import compute_grpo_turn_advantages
    from rlinf.algorithms.loss_scales import agent_scale, group_scale, turn_scale
    from rlinf.algorithms.losses import compute_ppo_actor_loss
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult

    # Group of 4 continuous-reward trajectories (e.g. robopaint / truncation mix):
    # - Traj 0: R=0.0 (all invalid turns, retries exhausted), yet peers got -0.1 -> mean_r = -0.04,
    #           so R_0 >= mean_r (A_0 > 0) and ALL tokens in Traj 0 become response_mask == 0!
    # - Traj 1: R=0.14 (1 invalid turn + 1 valid turn, R_1 >= mean_r -> only invalid turn zeroed).
    # - Traj 2: R=-0.10 (< mean_r -> invalid turn kept as 1 for negative gradient).
    # - Traj 3: R=-0.20 (< mean_r -> invalid turn kept as 1 for negative gradient).
    res = DynamicRolloutResult(
        num_sequence=4,
        group_size=4,
        idx_to_traj=[0, 1, 2, 3],
        prompt_lengths=[2, 2, 2, 2],
        response_lengths=[4, 5, 3, 3],
        input_ids=[
            [1, 2, 10, 11, 12, 13],
            [1, 2, 20, 21, 99, 22, 23],
            [1, 2, 30, 31, 32],
            [1, 2, 40, 41, 42],
        ],
        rollout_logprobs=[
            [-0.2, -0.2, -0.2, -0.2],
            [-0.3, -0.3, 0.0, -0.4, -0.4],
            [-0.5, -0.5, -0.5],
            [-0.6, -0.6, -0.6],
        ],
        is_end=[True, True, True, True],
        rewards=[0.0, 0.14, -0.10, -0.20],
        response_mask=[
            [1, 1, 1, 1],
            [1, 1, 0, 1, 1],
            [1, 1, 1],
            [1, 1, 1],
        ],
        extra_fields_turn={
            "invalid_tool_call": [True, True, True, True],
            "invalid_response_mask": [
                [1, 1, 1, 1],
                [1, 1, 0, 0, 0],
                [1, 1, 1],
                [1, 1, 1],
            ],
            "invalid_tool_turns": [2, 1, 1, 1],
        },
        extra_fields_traj={
            "reward": [0.0, 0.14, -0.10, -0.20],
            "invalid_tool_turns": [2, 1, 1, 1],
        },
        extra_fields_train={"idx_to_sub_traj": [0, 0, 0, 0]},
    )

    apply_group_invalid_tool_mask(res)
    assert res.response_mask == [
        [0, 0, 0, 0],  # Traj 0: 100% masked out (all invalid, A_0 > 0)
        [0, 0, 0, 1, 1],  # Traj 1: invalid turn masked, valid turn gets 100% credit
        [1, 1, 1],  # Traj 2: A_2 < 0 -> kept for negative gradient
        [1, 1, 1],  # Traj 3: A_3 < 0 -> kept for negative gradient
    ]
    assert res.extra_fields_traj["invalid_tool_turns_masked_pos"] == [2, 1, 0, 0]
    assert res.extra_fields_traj["invalid_tool_turns_kept_neg"] == [0, 0, 1, 1]

    batch = res.to_actor_batch()
    adv = compute_grpo_turn_advantages(
        batch["rewards"],
        group_size=4,
        idx_to_traj=batch["idx_to_traj"],
        advantage_mode="trajectory",
        normalize_std=False,
    )
    batch["advantages"] = [
        torch.full_like(mask, float(adv[i]), dtype=torch.float32) * mask.float()
        for i, mask in enumerate(batch["response_mask"])
    ]
    batch["loss_scales"] = [m.float() for m in batch["response_mask"]]
    ctx = {
        "folding_scale": [],
        "actor_global_batch_size": 4.0,
        "data_parallel_world_size": 1,
    }
    batch = group_scale(ctx, batch)
    batch = agent_scale(ctx, batch)
    batch = turn_scale(ctx, batch)

    # Traj 0 must have strictly 0 loss scale and finite values; Traj 1 puts full turn credit on last 2 tokens.
    assert torch.all(batch["loss_scales"][0] == 0.0)
    assert torch.isfinite(batch["loss_scales"][0]).all()
    assert batch["loss_scales"][1][:5].sum().item() == pytest.approx(0.0)
    assert batch["loss_scales"][1][5:].sum().item() > 0.0
    assert batch["loss_scales"][2][2:].sum().item() > 0.0

    # Verify response_only_logits per-row nonzero indexing & actor loss reduction.
    padded = DynamicRolloutResult.materialize_actor_batch(
        batch, seq_length=8, pad_token=0
    )
    shift_mask = padded["response_mask"][:, 1:]
    for row_idx in range(shift_mask.shape[0]):
        positions = shift_mask[row_idx].nonzero(as_tuple=True)[0]
        if positions.numel() == 0:
            positions = positions.new_zeros(1)
        assert positions.numel() >= 1

    logprobs = (padded["rollout_logprobs"][:, 1:].float() - 0.05).requires_grad_(True)
    old_lp = padded["rollout_logprobs"][:, 1:].float()
    loss, loss_metrics = compute_ppo_actor_loss(
        logprobs=logprobs,
        old_logprobs=old_lp,
        clip_ratio_low=0.2,
        clip_ratio_high=0.28,
        advantages=padded["advantages"][:, 1:].float()
        * padded["loss_scales"][:, 1:].float(),
        loss_mask=shift_mask.bool(),
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert logprobs.grad is not None and torch.isfinite(logprobs.grad).all()
    assert torch.all(logprobs.grad[0] == 0.0)


def test_sync_cohort_collect_admitted_groups_applies_invalid_tool_gating() -> None:
    """Synchronous cohort mode gates invalid tool calls when trajectories converge into groups."""
    import queue

    from rlinf.data.schema.reasoning_results import DynamicRolloutResult
    from rlinf.runners.rpent_runner import RPentGRPORunner

    def _single_candidate(cid: int, reward: float, inv_mask: list[int], inv_turns: int):
        return DynamicRolloutResult(
            num_sequence=1,
            group_size=1,
            group_id=cid,
            idx_to_traj=[0],
            prompt_lengths=[2],
            response_lengths=[len(inv_mask)],
            input_ids=[[1, 2] + [10] * len(inv_mask)],
            is_end=[True],
            rewards=[reward],
            response_mask=[1] * len(inv_mask) if False else [[1] * len(inv_mask)],
            extra_fields_turn={
                "invalid_tool_call": [inv_turns > 0],
                "invalid_response_mask": [inv_mask],
                "invalid_tool_turns": [inv_turns],
            },
            extra_fields_traj={
                "reward": [reward],
                "invalid_tool_turns": [inv_turns],
                "invalid_tool_turns_masked_pos": [0],
                "invalid_tool_turns_kept_neg": [0],
            },
            extra_fields_train={"idx_to_sub_traj": [0]},
        )

    cands = [
        _single_candidate(
            0, 0.62, [1, 1, 0, 0], 1
        ),  # robopaint R=0.62 >= mean(0.39) -> mask inv
        _single_candidate(
            1, 0.16, [1, 1, 1], 1
        ),  # robopaint R=0.16 < mean(0.39) -> keep inv
    ]

    selected_q: queue.Queue = queue.Queue()
    for c in cands:
        selected_q.put(c)
    out_q: queue.Queue = queue.Queue()

    class _FakeHandle:
        def __init__(self, val):
            self._val = val

        def wait(self):
            return self._val

    class _FakeAgentLoop:
        def admit_rollout_candidates(self, cohort_id, ch):
            return _FakeHandle(
                [
                    {
                        "admitted_ids": [0, 1],
                        "metrics": [
                            {
                                "__sum__/rpent/invalid_tool_turns": 2,
                                "__sum__/rpent/invalid_tool_turns_masked_pos": 0,
                                "__sum__/rpent/invalid_tool_turns_kept_neg": 0,
                            }
                        ],
                    }
                ]
            )

    runner = object.__new__(RPentGRPORunner)
    runner.agent_loop = _FakeAgentLoop()
    runner.selected_channel = selected_q
    runner.rollout_channel = out_q
    runner._group_envs = {0: "robopaint"}

    summaries, raw_metrics = runner._collect_admitted_groups(
        "cohort-1", selected_groups=[0], selected_ids=[0, 1], group_size=2
    )
    assert len(summaries) == 1
    packed = out_q.get_nowait()
    assert packed.response_mask == [[0, 0, 1, 1], [1, 1, 1]]
    agg = _aggregate_metrics(raw_metrics)
    assert agg["rpent/invalid_tool_turns"] == pytest.approx(2.0)
    assert agg["rpent/invalid_tool_turns_masked_pos"] == pytest.approx(1.0)
    assert agg["rpent/invalid_tool_turns_kept_neg"] == pytest.approx(1.0)

    # Bidirectional continuous-reward proof on robopaint (success != (R_i >= mean_r)):
    # 1) success=False (R=0.44 < 0.5) with R >= mean_r (0.36) -> MUST mask invalid turn to 0.
    # 2) success=True  (R=0.52 >= 0.5) with R < mean_r (0.7675) -> MUST keep invalid turn as 1.
    from rlinf.agents.rpent.agent_loop import apply_group_invalid_tool_mask

    g_low_mean = DynamicRolloutResult.from_trajectory_group(
        [
            _single_candidate(10, 0.68, [0, 0], 0),
            _single_candidate(11, 0.44, [1, 1, 0], 1),
            _single_candidate(12, 0.22, [1, 1, 0], 1),
            _single_candidate(13, 0.10, [0, 0], 0),
        ],
        group_id=10,
    )
    g_low_mean.extra_fields_traj["success"] = [True, False, False, False]
    apply_group_invalid_tool_mask(g_low_mean)
    assert g_low_mean.response_mask[1] == [
        0,
        0,
        1,
    ]  # success=False, yet R=0.44 >= 0.36 -> masked!
    assert g_low_mean.response_mask[2] == [1, 1, 1]  # R=0.22 < 0.36 -> kept!

    g_high_mean = DynamicRolloutResult.from_trajectory_group(
        [
            _single_candidate(20, 0.90, [0, 0], 0),
            _single_candidate(21, 0.85, [0, 0], 0),
            _single_candidate(22, 0.80, [0, 0], 0),
            _single_candidate(23, 0.52, [1, 1, 0], 1),
        ],
        group_id=20,
    )
    g_high_mean.extra_fields_traj["success"] = [True, True, True, True]
    apply_group_invalid_tool_mask(g_high_mean)
    assert g_high_mean.response_mask[3] == [
        1,
        1,
        1,
    ]  # success=True, yet R=0.52 < 0.7675 -> kept!


def test_megatron_load_checkpoint_preserves_orig_param_and_syncs_hdo_fp32_master(
    monkeypatch,
) -> None:
    """load_checkpoint prevents HDO dummy_step weight corruption and syncs sub-bf16 FP32 master_param."""
    from contextlib import nullcontext

    import torch
    from megatron.core.optimizer import ChainedOptimizer
    from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import (
        HybridDeviceOptimizer,
    )

    import rlinf.hybrid_engines.megatron.megatron_model_manager as mmm

    if not torch.cuda.is_available():
        fake_stream = SimpleNamespace(
            wait_stream=lambda *_: None,
            record_event=lambda: SimpleNamespace(
                synchronize=lambda: None, wait=lambda *_: None
            ),
        )
        monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: fake_stream)
        monkeypatch.setattr(torch.cuda, "stream", lambda *_: nullcontext())

    true_master_fp32 = torch.tensor(
        [1.0 + 3e-5, -2.0 + 5e-5, 0.5 - 1.5e-5, 0.25 + 7e-6], dtype=torch.float32
    )
    clean_ckpt_bf16 = true_master_fp32.to(torch.bfloat16)
    assert not torch.equal(clean_ckpt_bf16.float(), true_master_fp32)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    orig_param = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16, device=dev))
    hdo = HybridDeviceOptimizer(
        [{"params": [orig_param], "lr": 1e-2, "weight_decay": 0.0}],
        offload_fraction=1.0 if torch.cuda.is_available() else 0.0,
        cpu_optimizer_cls=torch.optim.AdamW,
        gpu_optimizer_cls=torch.optim.AdamW,
        param_update_in_fp32=True,
        overlap_cpu_optimizer_d2h_h2d=torch.cuda.is_available(),
    )
    if not torch.cuda.is_available():
        # Match CPU-offload target placement in CPU-only CI environments.
        monkeypatch.setattr(hdo, "_move_new_state_to_right_device", lambda: None)

    dist_opt_stub = SimpleNamespace(optimizer=hdo, model_chunks=[])
    chained = ChainedOptimizer([dist_opt_stub])

    mgr = mmm.MegatronModelManager.__new__(mmm.MegatronModelManager)
    mgr.is_weight_offloaded = False
    mgr.is_optimizer_offloaded = False
    mgr.mbridge = False
    mgr.model = [SimpleNamespace()]
    mgr.optimizer = chained
    mgr.lr_scheduler = None
    mgr.checkpoint_context = {}
    mgr._cfg = OmegaConf.create(
        {"offload_weight": True, "offload_grad": False, "offload_optimizer": False}
    )

    offloaded_snapshot: list[torch.Tensor] = []
    mgr.offload_model_weights_and_grad = lambda **_kw: offloaded_snapshot.append(
        orig_param.detach().cpu().clone()
    )
    monkeypatch.setattr(mmm, "get_args", lambda: SimpleNamespace(load=None))

    def _fake_megatron_load_checkpoint(model, optimizer, lr_scheduler, **_kw):
        orig_param.data.copy_(clean_ckpt_bf16.to(dev))
        # DistributedOptimizer.load_state_dict calls dummy_step() then rebuilds sub-optimizers.
        hdo.dummy_step()
        hdo._init_sub_optimizers()
        hdo._sync_hdo_param_groups_to_sub_optimizers()
        hdo.state[orig_param] = {
            "step": torch.tensor(80.0, dtype=torch.float32),
            "exp_avg": torch.full((4,), 0.125, dtype=torch.float32),
            "exp_avg_sq": torch.full((4,), 0.0625, dtype=torch.float32),
            "master_param": true_master_fp32.clone(),
        }

    monkeypatch.setattr(mmm, "load_checkpoint", _fake_megatron_load_checkpoint)
    mgr.load_checkpoint("/tmp/clean_global_step_40")

    assert torch.equal(orig_param.detach().cpu(), clean_ckpt_bf16)
    assert len(offloaded_snapshot) == 1 and torch.equal(
        offloaded_snapshot[0], clean_ckpt_bf16
    )

    fp32_param = hdo.param_to_fp32_param[orig_param]
    assert torch.equal(fp32_param.detach().cpu(), true_master_fp32)
    sub_state = hdo.sub_optimizers[0].state[fp32_param]
    assert sub_state["step"].item() == pytest.approx(80.0)
    assert torch.equal(sub_state["exp_avg"].cpu(), torch.full((4,), 0.125))
    assert torch.equal(sub_state["exp_avg_sq"].cpu(), torch.full((4,), 0.0625))
