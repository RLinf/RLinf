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

"""Synchronous oversampling cohort coordinator for ``RPentAgentLoopWorker``."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from rlinf.agents.rpent.simulators import episode_task
from rlinf.data.schema.reasoning_requests import RolloutRequest
from rlinf.scheduler import Channel
from rlinf.utils.image_replay import cleanup_replay_dirs, collect_result_replay_dirs

if TYPE_CHECKING:
    from rlinf.agents.rpent.agent_loop import RPentAgentLoopWorker


class SyncCohortCoordinator:
    """Manages candidate task execution, early straggler cancellation, and admission."""

    def __init__(self, worker: RPentAgentLoopWorker) -> None:
        self._worker = worker
        self.state: dict[str, Any] | None = None

    async def run_candidates(
        self, request: RolloutRequest, candidate_channel: Channel
    ) -> dict[str, Any]:
        cohort_id = request.cohort_id
        group_ids = request.group_ids
        if group_ids is None or len(group_ids) != len(request.input_ids):
            raise ValueError("Oversampled rollout request must specify group_ids")

        state: dict[str, Any] = {
            "id": cohort_id,
            "closed": asyncio.Event(),
            "tasks": {},
            "results": {},
            "records": {},
        }
        self.state = state
        self._worker._generation_cohort_id = cohort_id

        async def _run_candidate(
            candidate_id: int, prompt_ids: list[int], answer: list[str]
        ) -> None:
            task_info = episode_task(answer)
            env_name = task_info.get("environment")
            try:
                traj = await self._worker.run_one_query(prompt_ids, answer)
                extra_turn, extra_traj, extra_group, extra_train = (
                    self._worker.gen_extra_fields([traj], answer)
                )
                rollout_result = self._worker.get_rollout_result(
                    [traj], extra_turn, extra_traj, extra_group, extra_train
                )
                rollout_result.group_id = candidate_id
                state["results"][candidate_id] = rollout_result
                record = {
                    "cohort_id": cohort_id,
                    "candidate_id": candidate_id,
                    "environment": env_name,
                    "status": "completed",
                    "success": bool(traj.extra_fields["success"]),
                    "turns": int(traj.extra_fields["turns"]),
                }
                state["records"][candidate_id] = record
                if not state["closed"].is_set():
                    await candidate_channel.put(record, async_op=True).async_wait()
            except asyncio.CancelledError:
                state["records"][candidate_id] = {
                    "cohort_id": cohort_id,
                    "candidate_id": candidate_id,
                    "environment": env_name,
                    "status": "cancelled",
                }
                raise
            except BaseException as exc:
                record = {
                    "cohort_id": cohort_id,
                    "candidate_id": candidate_id,
                    "environment": env_name,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                state["records"][candidate_id] = record
                if not state["closed"].is_set():
                    await candidate_channel.put(record, async_op=True).async_wait()

        for prompt_ids, answer, base_id in zip(
            request.input_ids, request.answers, group_ids, strict=True
        ):
            for offset in range(request.n):
                cid = base_id + offset
                state["tasks"][cid] = asyncio.create_task(
                    _run_candidate(cid, prompt_ids, answer)
                )

        await asyncio.gather(*state["tasks"].values(), return_exceptions=True)
        return {"cohort_id": cohort_id, "candidates": len(state["tasks"])}

    async def cancel_candidate_ids(
        self, cohort_id: str, candidate_ids: list[int]
    ) -> dict[str, Any]:
        state = self.state
        if state is None or state["id"] != cohort_id:
            return {"cohort_id": cohort_id, "cancelled": 0}
        targets = []
        for cid in candidate_ids:
            task = state["tasks"].get(cid)
            if task is not None and not task.done():
                task.cancel()
                targets.append(task)
        if targets:
            await asyncio.gather(*targets, return_exceptions=True)
        return {"cohort_id": cohort_id, "cancelled": len(targets)}

    async def cancel_candidates(
        self, cohort_id: str, selected_ids: list[int]
    ) -> dict[str, Any]:
        state = self.state
        if state is None or state["id"] != cohort_id:
            return {"cohort_id": cohort_id, "candidates": []}
        selected = set(selected_ids)
        state["selected"] = selected
        state["closed"].set()
        for cid, task in state["tasks"].items():
            if cid not in selected and not task.done():
                task.cancel()
        await asyncio.gather(*state["tasks"].values(), return_exceptions=True)
        self._worker._generation_cohort_id = None
        return {
            "cohort_id": cohort_id,
            "candidates": list(state["records"].values()),
        }

    async def admit_candidates(
        self, cohort_id: str, output_channel: Channel | None
    ) -> dict[str, Any]:
        state = self.state
        self.state = None
        if state is None or state["id"] != cohort_id:
            return {"admitted_ids": [], "metrics": []}
        if output_channel is None:
            for res in state["results"].values():
                cleanup_replay_dirs(collect_result_replay_dirs(res))
            return {"admitted_ids": [], "metrics": []}

        selected = state.get("selected", set())
        for cid, res in state["results"].items():
            if cid not in selected:
                cleanup_replay_dirs(collect_result_replay_dirs(res))
        admitted_ids: list[int] = []
        raw_metrics: list[dict[str, Any]] = []
        for cid in sorted(selected):
            result = state["results"].get(cid)
            if result is None:
                continue
            await output_channel.put(result, async_op=True).async_wait()
            admitted_ids.append(cid)
            raw_metrics.append(self._worker.get_rollout_metrics(result))
        return {"admitted_ids": admitted_ids, "metrics": raw_metrics}
