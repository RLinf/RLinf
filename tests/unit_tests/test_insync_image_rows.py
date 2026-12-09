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

"""Each InSync turn row keeps its own frame from the agent loop to the FSDP actor's
model call: through the group result, the batch merge, the shuffled mini-batch split
and the micro-batch collate. The per-turn advantage fields ride the same batch."""

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from test_insync_agent_loop import CLOSE, SKILLS, Channel, FakePool, frame_file, make_worker, plan, step

import rlinf.agents.insync.advantage  # noqa: F401  registers insync_turn
from rlinf.algorithms.registry import calculate_adv_and_returns
from rlinf.algorithms.utils import build_dynamic_advantage_kwargs
from rlinf.data.schema.reasoning_results import DynamicRolloutResult
from rlinf.scheduler import Worker
from rlinf.utils.data_iter_utils import get_iterator_k_split
from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor

GROUP_SIZE = 3
# trajectory s of a group: s + 1 turns, reward / success / per-turn violations of its close
CLOSES = [
    dict(CLOSE, reward=1.0, success=True, violations=0, per_turn_violations=[]),
    dict(CLOSE, reward=-0.5, success=False, violations=1, per_turn_violations=[[0, 1]]),
    dict(CLOSE, reward=0.0, success=False, violations=0, per_turn_violations=[]),
]


def code(g, s, t):
    return 1 + 100 * g + 10 * s + t


def rollout_batch(tmp_path, monkeypatch):
    results = []
    for g in range(2):
        scripts = []
        for s in range(GROUP_SIZE):
            frames = [frame_file(tmp_path, code(g, s, t)) for t in range(s + 1)]
            steps = [step(f"g{g}s{s}t{t}", frames[t], success=0.0) for t in range(1, s + 1)]
            steps.append(step("end", frames[-1], done=True))
            scripts.append(
                {"reset": {"prompt": f"g{g}s{s}t0", "frame": frames[0]}, "steps": steps, "close": CLOSES[s]}
            )
        pool = FakePool(scripts)
        worker = make_worker(pool, lambda p: plan(SKILLS[0]), tmp_path / f"g{g}", monkeypatch)
        channel = Channel()
        asyncio.run(worker.run_agentloop_rollout_group([1], str(g), GROUP_SIZE, channel))
        assert not pool.open
        results += channel.items
    return DynamicRolloutResult.merge_batches([r.to_actor_batch() for r in results], GROUP_SIZE)


def capture_actor(monkeypatch, seen):
    class CaptureModel(torch.nn.Module):
        def forward(self, input_ids, attention_mask=None, position_ids=None, **kwargs):
            seen.append(kwargs)
            return SimpleNamespace(logits=torch.zeros((*input_ids.shape, 256)))

    monkeypatch.setattr(Worker, "torch_device_type", "cpu")
    actor = MAFSDPActor.__new__(MAFSDPActor)
    actor.enable_dynamic_batch_size = False
    actor.torch_platform = SimpleNamespace(current_device=lambda: "cpu")
    actor.tokenizer = SimpleNamespace(eos_token_id=0)
    actor.cfg = OmegaConf.create({"algorithm": {"sampling_params": {"temperature": 1.0}}})
    actor.model, actor.amp_context, actor.entropy_op_type = CaptureModel(), nullcontext(), "torch"
    return actor


def assert_rows_keep_their_frames(micro, kwargs):
    """Split the collated patches back per row by ``image_grid_thw``; each row's
    patches must carry the code its prompt starts with."""
    sizes = kwargs["image_grid_thw"].prod(dim=1).tolist()
    assert len(sizes) == len(micro["input_ids"])
    for ids, patches in zip(micro["input_ids"], kwargs["pixel_values"].split(sizes)):
        assert patches.unique().tolist() == [float(ids[0])]


def test_turn_rows_keep_their_frames_to_the_model(tmp_path, monkeypatch):
    batch = rollout_batch(tmp_path, monkeypatch)
    expected = sorted(code(g, s, t) for g in range(2) for s in range(GROUP_SIZE) for t in range(s + 1))
    assert sorted(int(ids[0]) for ids in batch["input_ids"]) == expected

    seen, rows = [], []
    actor = capture_actor(monkeypatch, seen)
    (mini,) = get_iterator_k_split(batch, 1, shuffle=True, shuffle_seed=3)
    micros, _, _ = MAFSDPActor._split_to_micro_batch(mini, False, split_num=5)
    for micro in micros:
        actor.forward_batch(micro)
        assert_rows_keep_their_frames(micro, seen[-1])
        rows += [int(ids[0]) for ids in micro["input_ids"]]
    assert sorted(rows) == expected

    swapped = dict(micro, multi_modal_inputs=list(micro["multi_modal_inputs"]))
    mm = swapped["multi_modal_inputs"]
    mm[0], mm[-1] = mm[-1], mm[0]
    actor.forward_batch(swapped)
    with pytest.raises(AssertionError):
        assert_rows_keep_their_frames(swapped, seen[-1])


def test_turn_credit_fields_reach_the_estimator(tmp_path, monkeypatch):
    batch = rollout_batch(tmp_path, monkeypatch)
    algorithm = OmegaConf.create({"adv_type": "insync_turn", "group_size": GROUP_SIZE})
    advantages, _ = calculate_adv_and_returns(
        **build_dynamic_advantage_kwargs(batch, algorithm, task_type="reasoning")
    )
    per_traj = {}
    for row, mask, traj in zip(advantages, batch["response_mask"], batch["idx_to_traj"]):
        values = row[mask].unique()
        assert len(values) == 1 and not row[~mask].any()
        per_traj.setdefault(traj, []).append(float(values))

    kbar = len(batch["idx_to_traj"]) / (2 * GROUP_SIZE)
    rbar = sum(c["reward"] for c in CLOSES) / GROUP_SIZE
    for traj, turns in per_traj.items():
        reward = CLOSES[traj % GROUP_SIZE]["reward"]
        assert sum(turns) == pytest.approx(kbar * (reward - rbar), abs=1e-6)
    # trajectory 1 failed with its one violation in turn 0 of 2: that turn carries the blame
    first, second = per_traj[1]
    assert first < second
