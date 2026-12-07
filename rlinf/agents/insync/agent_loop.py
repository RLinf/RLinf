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

"""InSync EB-ALFRED multi-turn agent loop against an InSync environment pool.

One trajectory is one episode from a buffer state (the group's answer is the
state index). Each turn the planner sees one user message ``[image, text]``
rendered by the pool (no chat history) and writes a plan; the pool executes it
action by action (at most 25) until an action is rejected, and the planner
replans from the re-rendered prompt and the new frame. The episode ends at task
success or the environment's limits, when a plan runs out without a rejection,
on an unknown action name, or on an unparseable turn (at most 12 turns). Each
turn is one training row; the pool's ``/close`` gives the trajectory reward
R = S - lambda * V and the per-turn violations read by ``insync_turn``.

A pool fault spoils the group (``GroupDiscarded``): RLinf's advantages need
exactly ``group_size`` trajectories per group.
"""

import asyncio
import contextvars
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from typing import Any, Optional
from uuid import uuid4

from omegaconf import DictConfig

from rlinf.scheduler import Channel
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.workers.agent.agent_loop import (
    AgentLoopOutput,
    GroupDiscarded,
    MultiAgentLoopOutput,
    MultiAgentLoopWorker,
)

MAX_TURNS = 12  # a bound only: every replan follows a rejected action, and EBAlfEnv stops at 10 of them
MAX_PLAN = 25  # plan items executed per turn, as the pool's /score
RESET_WAIT_S = 600  # total wait for a free session worker before the group is discarded
RESET_TRIES = 3  # hard /reset failures (e.g. replay_failed) tolerated per trajectory
BACKOFF_S = 5
_EXEC = ThreadPoolExecutor(max_workers=64, thread_name_prefix="insync-pool")
_GROUP = contextvars.ContextVar("insync_group", default=None)


def parse_response(text: str) -> list[str]:
    """Plan JSON -> action names, as InSync's pool parses it; raises if the text is not JSON."""
    txt = text.strip()
    if txt.startswith("```"):
        txt = txt.split("\n", 1)[-1].rsplit("```", 1)[0]
    if not txt.lstrip().startswith("{") and "{" in txt:
        txt = txt[txt.index("{") : txt.rindex("}") + 1]
    plan = json.loads(txt).get("executable_plan", [])
    if isinstance(plan, str):
        plan = json.loads(plan)
    return [s.get("action_name", "") for s in plan if isinstance(s, dict)]


def pool_request(url: str, endpoint: str, payload: dict, timeout: float = 900) -> dict:
    """POST to the pool; transport and HTTP failures come back as ``{"error": ...}``."""
    req = urllib.request.Request(
        f"{url}/{endpoint}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as f:
            return json.load(f)
    except urllib.error.HTTPError as e:
        try:
            return json.load(e)
        except Exception:
            return {"error": f"http_{e.code}"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def close_detached(url: str, session_id: str) -> None:
    """Release a session from a plain thread: a cancelled trajectory cannot await in its ``finally``."""
    threading.Thread(
        target=pool_request,
        args=(url, "close", {"session_id": session_id}, 300),
        daemon=True,
    ).start()


def state_index(answer: Any) -> int:
    if isinstance(answer, (list, tuple)):
        answer = answer[0]
    return int(answer)


class InsyncMultiTurnAgentLoopWorker(MultiAgentLoopWorker):
    """Drives the pool's sessions; one training row per planner turn."""

    def __init__(self, cfg: DictConfig, placement: ModelParallelComponentPlacement):
        super().__init__(cfg, placement)
        self.pool_url = str(cfg.agentloop.pool_url).rstrip("/")
        self.max_prompt_len = int(cfg.data.max_prompt_length)
        self.max_resp_len = int(cfg.runner.seq_length) - self.max_prompt_len
        self.record_dir = cfg.runner.output_dir
        self._record_fd: Optional[int] = None

    async def _post(self, endpoint: str, payload: dict) -> dict:
        return await asyncio.get_running_loop().run_in_executor(
            _EXEC, pool_request, self.pool_url, endpoint, payload
        )

    async def _open_session(self, state_idx: int) -> dict:
        deadline, tries = time.monotonic() + RESET_WAIT_S, 0
        while True:
            r = await self._post("reset", {"state_idx": state_idx})
            if "error" not in r:
                return r
            if r["error"] == "no_free_session_worker":
                if time.monotonic() >= deadline:
                    raise GroupDiscarded(
                        f"no free session worker for state {state_idx} after {RESET_WAIT_S} s"
                    )
                await asyncio.sleep(BACKOFF_S)
                continue
            tries += 1
            if tries >= RESET_TRIES:
                raise GroupDiscarded(f"reset failed for state {state_idx}: {r['error']}")
            await asyncio.sleep(BACKOFF_S * tries)

    def encode_turn(self, prompt_text: str, frame: bytes) -> tuple[list[int], dict]:
        """One user message [image, text] as the planner was fine-tuned on (thinking off)."""
        from PIL import Image

        image = Image.open(BytesIO(frame)).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": prompt_text}],
            }
        ]
        rendered = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = self.processor(text=[rendered], images=[image], return_tensors="pt")
        mm = {
            "pixel_values": inputs["pixel_values"],
            "image_grid_thw": inputs["image_grid_thw"],
        }
        return inputs["input_ids"][0].tolist(), mm

    async def run_one_query(self, prompt_ids: list[int], answer: Any) -> MultiAgentLoopOutput:
        state_idx = state_index(answer)
        r = await self._open_session(state_idx)
        sid, skills = r["session_id"], r["skills"]
        prompt_text, frame_path = r["prompt"], r["frame"]
        outs: list[AgentLoopOutput] = []
        n_actions = n_parse_fail = 0
        stop = None
        try:
            for turn in range(MAX_TURNS):
                with open(frame_path, "rb") as f:
                    frame = f.read()
                turn_ids, mm = self.encode_turn(prompt_text, frame)
                if len(turn_ids) > self.max_prompt_len:
                    raise ValueError(
                        f"turn {turn} of state {state_idx} has {len(turn_ids)} prompt tokens "
                        f"> data.max_prompt_length {self.max_prompt_len}"
                    )
                gen = await self.generate(
                    turn_ids,
                    sampling_params={"max_new_tokens": self.max_resp_len},
                    image_data=[frame],
                )
                resp = list(gen["output_ids"][: self.max_resp_len])
                logprobs = None
                if self.return_logprobs:
                    logprobs = list(gen["logprobs"][: len(resp)])
                outs.append(
                    AgentLoopOutput(
                        prompt_ids=turn_ids,
                        response_ids=resp,
                        response_logprobs=logprobs,
                        version_start=gen.get("version_start"),
                        version_end=gen.get("version_end"),
                        multi_modal_inputs=mm,
                        extra_fields={"mt_turn": turn},
                    )
                )
                try:
                    names = parse_response(
                        self.tokenizer.decode(resp, skip_special_tokens=True)
                    )
                except Exception:
                    names = []
                if not names:
                    n_parse_fail += 1
                    stop = "parse_fail"
                    break
                stop = None
                for name in names[:MAX_PLAN]:
                    if name not in skills:
                        stop = "unknown_skill"
                        break
                    s = await self._post(
                        "step", {"session_id": sid, "action": name, "mt_turn": turn}
                    )
                    if "error" in s:
                        raise GroupDiscarded(f"step failed for state {state_idx}: {s['error']}")
                    n_actions += 1
                    prompt_text, frame_path = s["prompt"], s["frame"]
                    if s["task_success"] == 1.0 or s["done"]:
                        stop = "done"
                        break
                    if s["success"] != 1.0:
                        stop = "replan"
                        break
                if stop != "replan":
                    stop = stop or "plan_end"
                    break
            else:
                stop = "max_turns"
            scored = await self._post("close", {"session_id": sid})
            sid = None
        finally:
            if sid is not None:
                close_detached(self.pool_url, sid)
        if "error" in scored:
            raise GroupDiscarded(f"close failed for state {state_idx}: {scored['error']}")

        reward = float(scored["reward"])
        succ = float(bool(scored["success"]))
        per_turn_ok = bool(scored.get("per_turn_ok", False))
        v_turn = {int(t): int(v) for t, v in scored.get("per_turn_violations") or []}
        for i, out in enumerate(outs):
            out.reward_score = reward
            out.extra_fields.update(
                turn_violations=v_turn.get(i, 0) if per_turn_ok else -1,
                traj_success=succ,
                traj_p_eff=succ - reward,
            )
        outs[-1].is_end = True
        return MultiAgentLoopOutput(
            single_turn_outputs=outs,
            extra_fields={
                "state_idx": state_idx,
                "turns": len(outs),
                "images": sum(o.multi_modal_inputs is not None for o in outs),
                "R": reward,
                "S": succ,
                "V": int(scored.get("violations", 0)),
                "per_turn_ok": per_turn_ok,
                "n_actions": n_actions,
                "parse_fail": n_parse_fail,
                "stop": stop,
            },
        )

    def gen_extra_fields(self, task_results: list[MultiAgentLoopOutput], answer: Any):
        train = {name: [] for name in ("turn_violations", "traj_success", "traj_p_eff")}
        for result in task_results:
            for out in result.single_turn_outputs:
                for name in train:
                    train[name].append(out.extra_fields[name])
        return None, None, None, train

    def get_rollout_result(self, task_results, *extra_fields):
        group = _GROUP.get()
        if group is not None:
            group["results"] = task_results
        return super().get_rollout_result(task_results, *extra_fields)

    async def run_agentloop_rollout_group(
        self,
        input_ids: list[int],
        answer: str,
        group_size: int,
        output_channel: Channel,
        group_id: Optional[int] = None,
        task_name: Optional[str] = None,
    ):
        group = {"uuid": uuid4().hex, "state_idx": state_index(answer), "results": None}
        token = _GROUP.set(group)
        try:
            metrics = await super().run_agentloop_rollout_group(
                input_ids, answer, group_size, output_channel, group_id, task_name
            )
        except GroupDiscarded as e:
            self._write_records([self._discard_record(group, e.reason)])
            raise
        finally:
            _GROUP.reset(token)
        if group["results"] is None:
            self._write_records([self._discard_record(group, "discarded")])
        else:
            now = time.time()
            self._write_records(
                [
                    {
                        "kind": "traj",
                        "t": now,
                        "group_uuid": group["uuid"],
                        "traj_index": i,
                        **result.extra_fields,
                    }
                    for i, result in enumerate(group["results"])
                ]
            )
        return metrics

    @staticmethod
    def _discard_record(group: dict, reason: str) -> dict:
        return {
            "kind": "discarded",
            "t": time.time(),
            "group_uuid": group["uuid"],
            "state_idx": group["state_idx"],
            "reason": reason,
        }

    def _write_records(self, records: list[dict]) -> None:
        if self._record_fd is None:
            os.makedirs(self.record_dir, exist_ok=True)
            self._record_fd = os.open(
                os.path.join(self.record_dir, f"traj.{os.getpid()}.jsonl"),
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND,
            )
        data = "".join(json.dumps(r) + "\n" for r in records).encode()
        if os.write(self._record_fd, data) != len(data):
            raise OSError("short write to the trajectory record")
