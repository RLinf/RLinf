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

"""InSync multi-turn loop against a scripted pool: InSync's agent-loop cases, the
pool's rendered prompts verbatim, one frame per turn, and no session left open."""

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from rlinf.agents.insync import agent_loop as al
from rlinf.workers.agent.agent_loop import GroupDiscarded

FIXTURE = Path(__file__).parent / "fixtures" / "insync_mt_prompts.json"
SKILLS = ["find a Bread", "pick up the Bread", "put down the object in hand"]
CLOSE = {
    "reward": 0.5,
    "success": True,
    "violations": 1,
    "per_turn_violations": [[1, 1]],
    "per_turn_ok": True,
}
NO_FREE = {"error": "no_free_session_worker"}


def plan(*names):
    return json.dumps({"executable_plan": [{"action_name": n} for n in names]})


def step(prompt, frame, success=1.0, done=False, task_success=0.0):
    return {
        "prompt": prompt,
        "frame": frame,
        "success": success,
        "done": done,
        "task_success": task_success,
    }


def frame_file(tmp_path, code):
    """A flat PNG whose pixel value is ``code``, so every stage can tell frames apart."""
    path = tmp_path / f"frame_{code}.png"
    Image.new("RGB", (8, 8), (code, code, code)).save(path)
    return str(path)


class FakePool:
    """Scripted InSync pool. Each /reset takes the next script:
    ``{"reset": reply, "steps": [reply, ...], "close": reply}`` (reset errors come
    first as plain error replies). ``open`` holds the sessions not yet released;
    the pool releases a session on every /close, as InSync's does."""

    def __init__(self, scripts):
        self.scripts = list(scripts)
        self.calls, self.open, self.steps, self.close_reply = [], set(), {}, {}

    async def post(self, endpoint, payload):
        self.calls.append(endpoint)
        if endpoint == "reset":
            script = self.scripts.pop(0)
            if "error" in script:
                return script
            sid = f"s{len(self.steps)}"
            self.open.add(sid)
            self.steps[sid] = list(script["steps"])
            self.close_reply[sid] = script.get("close", CLOSE)
            return {"session_id": sid, "skills": SKILLS, **script["reset"]}
        sid = payload["session_id"]
        if endpoint == "step":
            assert sid in self.open and payload["action"] in SKILLS
            return self.steps[sid].pop(0)
        self.open.discard(sid)
        return self.close_reply[sid]

    def close_detached(self, url, sid):
        self.calls.append("close_detached")
        self.open.discard(sid)


class FakeProcessor:
    """Qwen-VL processor stand-in: one image -> 4 patch rows filled with the frame's code;
    ``input_ids`` start with the code so the pairing of rows and images stays checkable."""

    def __init__(self):
        self.texts, self.codes, self.template_kwargs = [], [], []

    def apply_chat_template(self, messages, **kwargs):
        (msg,) = messages
        assert msg["role"] == "user" and [c["type"] for c in msg["content"]] == ["image", "text"]
        self.template_kwargs.append(kwargs)
        return msg["content"][1]["text"]

    def __call__(self, text, images, return_tensors):
        (rendered,), (image,) = text, images
        code = image.getpixel((0, 0))[0]
        self.texts.append(rendered)
        self.codes.append(code)
        return {
            "input_ids": torch.tensor([[code, 7, 7]]),
            "pixel_values": torch.full((4, 3), float(code)),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
        }


def make_worker(pool, respond, tmp_path, monkeypatch, max_prompt_len=8192):
    """A worker without Ray: ``respond(prompt_text) -> planner text`` plays the policy."""
    monkeypatch.setattr(al, "close_detached", pool.close_detached)
    monkeypatch.setattr(al, "BACKOFF_S", 0)
    worker = object.__new__(al.InsyncMultiTurnAgentLoopWorker)
    worker.pool_url = "http://pool"
    worker.max_prompt_len = max_prompt_len
    worker.max_resp_len = 64
    worker.return_logprobs = True
    worker.print_outputs = False
    worker.session_server_client = None
    worker.record_dir = str(tmp_path / "records")
    worker._record_fd = None
    worker.processor = FakeProcessor()
    replies, worker.generated = [], []

    async def generate(prompt_ids, sampling_params=None, image_data=None, **kwargs):
        assert not kwargs and sampling_params == {"max_new_tokens": 64}
        worker.generated.append((list(prompt_ids), image_data))
        replies.append(respond(worker.processor.texts[-1]))
        return {"output_ids": [len(replies) - 1, 9], "logprobs": [-0.1, -0.2]}

    worker.generate = generate
    worker.tokenizer = SimpleNamespace(
        decode=lambda ids, skip_special_tokens: replies[ids[0]]
    )
    worker._post = pool.post
    return worker


def run(worker, answer="7"):
    return asyncio.run(worker.run_one_query([1, 2], answer))


def test_two_turn_trajectory(tmp_path, monkeypatch):
    f0, f1 = frame_file(tmp_path, 10), frame_file(tmp_path, 11)
    pool = FakePool(
        [
            {
                "reset": {"prompt": "p0", "frame": f0},
                "steps": [step("p1", f1), step("p2", f1, success=0.0), step("p3", f1, done=True, task_success=1.0)],
            }
        ]
    )
    worker = make_worker(pool, lambda p: plan(*SKILLS) if p == "p0" else plan(SKILLS[2]), tmp_path, monkeypatch)
    out = run(worker)

    assert pool.calls == ["reset", "step", "step", "step", "close"] and not pool.open
    rows = out.single_turn_outputs
    assert [r.extra_fields["mt_turn"] for r in rows] == [0, 1]
    assert [r.reward_score for r in rows] == [0.5, 0.5]
    assert [r.extra_fields["turn_violations"] for r in rows] == [0, 1]
    assert all(r.extra_fields["traj_success"] == 1.0 and r.extra_fields["traj_p_eff"] == 0.5 for r in rows)
    assert [r.is_end for r in rows] == [False, True]
    assert out.extra_fields == {
        "state_idx": 7,
        "turns": 2,
        "images": 2,
        "R": 0.5,
        "S": 1.0,
        "V": 1,
        "per_turn_ok": True,
        "n_actions": 3,
        "parse_fail": 0,
        "stop": "done",
    }


@pytest.mark.parametrize(
    "respond,steps,stop,turns",
    [
        (lambda p: "no plan here", [], "parse_fail", 1),
        (lambda p: plan("fly away"), [], "unknown_skill", 1),
        (lambda p: plan(SKILLS[0]), [step("p", None)], "plan_end", 1),
        (lambda p: plan(SKILLS[0]), [step("p", None, success=0.0)] * al.MAX_TURNS, "max_turns", al.MAX_TURNS),
    ],
    ids=["unparseable", "unknown_skill", "plan_end", "max_turns"],
)
def test_every_end_closes_the_session(tmp_path, monkeypatch, respond, steps, stop, turns):
    f0 = frame_file(tmp_path, 10)
    steps = [dict(s, frame=f0) for s in steps]
    close = dict(CLOSE, per_turn_violations=[], violations=0)
    pool = FakePool([{"reset": {"prompt": "p0", "frame": f0}, "steps": steps, "close": close}])
    out = run(make_worker(pool, respond, tmp_path, monkeypatch))

    assert pool.calls[-1] == "close" and not pool.open
    assert out.extra_fields["stop"] == stop and out.extra_fields["turns"] == turns
    assert out.extra_fields["parse_fail"] == (stop == "parse_fail")
    assert out.single_turn_outputs[-1].is_end


def test_unattributable_close_marks_every_turn(tmp_path, monkeypatch):
    f0 = frame_file(tmp_path, 10)
    close = dict(CLOSE, per_turn_ok=False)
    pool = FakePool([{"reset": {"prompt": "p0", "frame": f0}, "steps": [step("p", f0)], "close": close}])
    out = run(make_worker(pool, lambda p: plan(SKILLS[0]), tmp_path, monkeypatch))
    assert [r.extra_fields["turn_violations"] for r in out.single_turn_outputs] == [-1]


@pytest.mark.parametrize(
    "steps,close",
    [([{"error": "env_dead"}], CLOSE), ([step("p", None, done=True)], {"error": "unknown_session"})],
    ids=["step_error", "close_error"],
)
def test_pool_faults_discard_the_group_and_release(tmp_path, monkeypatch, steps, close):
    f0 = frame_file(tmp_path, 10)
    steps = [dict(s, frame=f0) if "error" not in s else s for s in steps]
    pool = FakePool([{"reset": {"prompt": "p0", "frame": f0}, "steps": steps, "close": close}])
    with pytest.raises(GroupDiscarded):
        run(make_worker(pool, lambda p: plan(SKILLS[0]), tmp_path, monkeypatch))
    assert not pool.open


def test_hard_reset_failures_discard_after_retries(tmp_path, monkeypatch):
    pool = FakePool([{"error": "replay_failed"}] * al.RESET_TRIES)
    with pytest.raises(GroupDiscarded, match="replay_failed"):
        run(make_worker(pool, lambda p: plan(SKILLS[0]), tmp_path, monkeypatch))
    assert pool.calls == ["reset"] * al.RESET_TRIES


def test_busy_pool_is_waited_for_then_discarded(tmp_path, monkeypatch):
    f0 = frame_file(tmp_path, 10)
    script = {"reset": {"prompt": "p0", "frame": f0}, "steps": [step("p", f0)]}
    pool = FakePool([NO_FREE, NO_FREE, script])
    worker = make_worker(pool, lambda p: plan(SKILLS[0]), tmp_path, monkeypatch)
    assert run(worker).extra_fields["turns"] == 1 and not pool.open

    monkeypatch.setattr(al, "RESET_WAIT_S", 0)
    pool = FakePool([NO_FREE])
    with pytest.raises(GroupDiscarded, match="no free session worker"):
        run(make_worker(pool, lambda p: plan(SKILLS[0]), tmp_path, monkeypatch))


def test_unexpected_error_releases_the_session(tmp_path, monkeypatch):
    f0 = frame_file(tmp_path, 10)
    pool = FakePool([{"reset": {"prompt": "p0", "frame": f0}, "steps": []}])
    with pytest.raises(IndexError):
        run(make_worker(pool, lambda p: plan(SKILLS[0]), tmp_path, monkeypatch))
    assert pool.calls[-1] == "close_detached" and not pool.open


def test_cancellation_releases_the_session(tmp_path, monkeypatch):
    f0 = frame_file(tmp_path, 10)
    pool = FakePool([{"reset": {"prompt": "p0", "frame": f0}, "steps": []}])
    worker = make_worker(pool, lambda p: plan(SKILLS[0]), tmp_path, monkeypatch)

    async def hang(*args, **kwargs):
        await asyncio.Event().wait()

    worker.generate = hang

    async def main():
        task = asyncio.create_task(worker.run_one_query([1], "7"))
        while not pool.open:
            await asyncio.sleep(0)
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
    assert pool.calls == ["reset", "close_detached"] and not pool.open


def test_overlong_prompt_fails_loudly(tmp_path, monkeypatch):
    f0 = frame_file(tmp_path, 10)
    pool = FakePool([{"reset": {"prompt": "p0", "frame": f0}, "steps": []}])
    with pytest.raises(ValueError, match="max_prompt_length"):
        run(make_worker(pool, lambda p: plan(SKILLS[0]), tmp_path, monkeypatch, max_prompt_len=2))
    assert not pool.open


def test_pool_rendered_prompts_reach_the_policy_verbatim(tmp_path, monkeypatch):
    fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
    t0, t1 = fx["turns"]
    f0, f1 = frame_file(tmp_path, 20), frame_file(tmp_path, 21)
    pool = FakePool(
        [
            {
                "reset": {"prompt": t0["prompt"], "frame": f0},
                "steps": [step(t1["prompt"], f1, success=0.0), step("end", f1, done=True)],
                "close": fx["close"],
            }
        ]
    )
    responses = {t0["prompt"]: plan(SKILLS[0]), t1["prompt"]: plan(SKILLS[1])}
    worker = make_worker(pool, responses.__getitem__, tmp_path, monkeypatch)
    out = run(worker, answer=str(fx["state_idx"]))

    assert worker.processor.texts == [t0["prompt"], t1["prompt"]]
    assert worker.processor.template_kwargs == [
        {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
    ] * 2
    assert worker.processor.codes == [20, 21]
    assert [img for _, img in worker.generated] == [[Path(f0).read_bytes()], [Path(f1).read_bytes()]]
    for row, code in zip(out.single_turn_outputs, (20, 21)):
        assert row.prompt_ids[0] == code
        assert row.multi_modal_inputs["image_grid_thw"].tolist() == [[1, 2, 2]]
        assert row.multi_modal_inputs["pixel_values"].unique().tolist() == [code]
    assert [r.extra_fields["turn_violations"] for r in out.single_turn_outputs] == [
        dict(fx["close"]["per_turn_violations"]).get(i, 0) for i in range(2)
    ]
    assert not pool.open


class Channel:
    def __init__(self):
        self.items = []

    def put(self, item, async_op):
        self.items.append(item)

        async def wait():
            return None

        return SimpleNamespace(async_wait=wait)


def records(worker):
    path = Path(worker.record_dir) / f"traj.{os.getpid()}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_group_records_and_discards(tmp_path, monkeypatch):
    f0 = frame_file(tmp_path, 10)
    ok = {"reset": {"prompt": "p0", "frame": f0}, "steps": [step("p", f0)]}
    pool = FakePool([ok, ok])
    worker = make_worker(pool, lambda p: plan(SKILLS[0]), tmp_path, monkeypatch)
    channel = Channel()
    asyncio.run(worker.run_agentloop_rollout_group([1], "7", 2, channel))
    (result,) = channel.items
    assert result.extra_fields_train["turn_violations"] == [0, 0]
    recs = records(worker)
    assert [(r["kind"], r["traj_index"], r["turns"], r["images"]) for r in recs] == [
        ("traj", 0, 1, 1),
        ("traj", 1, 1, 1),
    ]
    assert recs[0]["group_uuid"] == recs[1]["group_uuid"]

    bad = {"reset": {"prompt": "p0", "frame": f0}, "steps": [{"error": "env_dead"}]}
    pool = FakePool([ok, bad])
    worker = make_worker(pool, lambda p: plan(SKILLS[0]), tmp_path / "second", monkeypatch)
    with pytest.raises(GroupDiscarded):
        asyncio.run(worker.run_agentloop_rollout_group([1], "8", 2, Channel()))
    (rec,) = records(worker)
    assert rec["kind"] == "discarded" and rec["state_idx"] == 8 and "env_dead" in rec["reason"]
