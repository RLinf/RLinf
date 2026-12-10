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

"""Distributed Ray/Cluster backend for :class:`EnvPool` via ``rlinf.scheduler``."""

from __future__ import annotations

import contextlib
import hashlib
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from rlinf.scheduler import Cluster, NodePlacementStrategy, PlacementStrategy, Worker
from rlinf.utils.logging import get_logger

from .runtime import ExecResult, RuntimeRegistry
from .session import EnvSession, EvalResult, StepResult

logger = get_logger()


class EnvPoolWorker(Worker):
    """Scheduler Worker hosting one local shard of a distributed :class:`EnvPool`."""

    def __init__(
        self,
        *,
        env_name: str,
        shard_num_envs: int | Sequence[int],
        runtime: str | None = None,
        env_dir: str = ".rlinf",
        scratch_dir: str | None = None,
        env_cfg: dict[str, Any] | None = None,
        warm_size: int | Sequence[int] = 0,
        envd_binary: str | None = None,
        tuning: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        from .pool import EnvPool

        local_num_envs = (
            int(shard_num_envs[self._rank])
            if isinstance(shard_num_envs, Sequence)
            else int(shard_num_envs)
        )
        local_warm = (
            int(warm_size[self._rank])
            if isinstance(warm_size, Sequence)
            else int(warm_size)
        )
        self._pool: Any | None = (
            EnvPool(
                env_name,
                num_envs=local_num_envs,
                runtime=runtime,
                dir=env_dir,
                scratch_dir=scratch_dir,
                env_cfg=env_cfg,
                warm_size=local_warm,
                envd_binary=envd_binary,
                tuning=tuning,
            )
            if local_num_envs > 0
            else None
        )
        self._leases: dict[str, EnvSession] = {}

    async def start_shard(self) -> dict[str, Any]:
        """Initialize the local pool shard and report node capabilities."""
        if self._pool is not None:
            await self._pool.start()
        caps = {
            name: {
                "available": c.available,
                "isolation": c.isolation,
                "reason": c.reason,
            }
            for name, c in RuntimeRegistry.probe_all().items()
        }
        return {
            "rank": self._rank,
            "warm": self._pool.warm_count if self._pool is not None else 0,
            "capacity": self._pool.num_envs if self._pool is not None else 0,
            "runtimes": caps,
        }

    async def warm_shard(self, count: int) -> int:
        """Pre-warm ``count`` standby instances on this shard."""
        if self._pool is None or count <= 0:
            return 0
        return await self._pool.warm(count)

    async def prefetch_shard(self, tasks: list[dict[str, Any]]) -> int:
        """Pre-warm for upcoming tasks routed to this shard."""
        if self._pool is None:
            return 0
        await self._pool.prefetch(tasks)
        return self._pool.warm_count

    async def acquire_lease(self, task: dict[str, Any] | None = None) -> dict[str, Any]:
        """Acquire one session lease on this shard."""
        sess = await self._pool.acquire(task=task)
        self._leases[sess.session_id] = sess
        return {
            "lease_id": sess.session_id,
            "runtime": sess.runtime_name,
            "rank": self._rank,
        }

    async def reset_lease(
        self,
        lease_id: str,
        task: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> StepResult:
        """Reset an active lease on this shard."""
        return await self._leases[lease_id].reset(task=task, seed=seed)

    async def step_lease(self, lease_id: str, action: Any) -> StepResult:
        """Step an active lease on this shard."""
        return await self._leases[lease_id].step(action)

    async def exec_lease(
        self,
        lease_id: str,
        command: str | Sequence[str],
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        """Execute a shell command inside an active lease on this shard."""
        return await self._leases[lease_id].exec(
            command, timeout_s=timeout_s, cwd=cwd, env=env
        )

    async def put_file_lease(
        self, lease_id: str, rel_path: str, content: bytes
    ) -> None:
        """Write a file inside an active lease workspace."""
        await self._leases[lease_id].put_file(rel_path, content)

    async def get_file_lease(self, lease_id: str, rel_path: str) -> bytes:
        """Read a file from an active lease workspace."""
        return await self._leases[lease_id].get_file(rel_path)

    async def evaluate_lease(self, lease_id: str) -> EvalResult:
        """Evaluate an active lease on this shard."""
        return await self._leases[lease_id].evaluate()

    async def fork_lease(self, lease_id: str, n: int) -> list[dict[str, Any]]:
        """CoW-fork an active lease into ``n`` sibling leases on this shard."""
        parent = self._leases[lease_id]
        children = await parent.fork(n)
        out: list[dict[str, Any]] = []
        for child in children:
            self._leases[child.session_id] = child
            out.append(
                {
                    "lease_id": child.session_id,
                    "runtime": child.runtime_name,
                    "rank": self._rank,
                }
            )
        return out

    async def release_lease(self, lease_id: str) -> None:
        """Release an active lease back to this shard's warm pool."""
        sess = self._leases.pop(lease_id, None)
        if sess is not None:
            await sess.close()

    async def batch_reset(
        self,
        seed: int | None = None,
        tasks: list[dict[str, Any]] | None = None,
    ) -> Any:
        """Reset all lanes on this shard."""
        return await self._pool.reset(seed=seed, tasks=tasks)

    async def batch_step(self, actions: Any) -> Any:
        """Step all lanes on this shard."""
        return await self._pool.step(actions)

    async def batch_chunk_step(self, chunk_actions: Any) -> Any:
        """Execute a multi-step action chunk on this shard."""
        return await self._pool.chunk_step(chunk_actions)

    async def update_reset_state_ids_shard(self) -> None:
        """Advance reset-state sampling on this shard."""
        if self._pool is not None:
            await self._pool.update_reset_state_ids()

    async def set_is_start_shard(self, value: bool) -> None:
        """Set embodied ``is_start`` flag on this shard."""
        if self._pool is not None:
            await self._pool.set_is_start(value)

    async def pause_shard(self) -> None:
        """Pause/offload this shard during actor updates."""
        if self._pool is not None:
            await self._pool.pause()

    async def resume_shard(self) -> None:
        """Resume this shard for rollout."""
        if self._pool is not None:
            await self._pool.resume()

    async def close_shard(self) -> None:
        """Cleanly close all leases and destroy the local shard pool."""
        for sess in list(self._leases.values()):
            await sess.close()
        self._leases.clear()
        if self._pool is not None:
            await self._pool.close()


class DistributedEnvPoolBackend:
    """Manage a multi-worker :class:`EnvPoolWorker` group on ``Cluster``."""

    @staticmethod
    def _merge_shard_outputs(outputs: list[Any]) -> Any:
        if len(outputs) == 1:
            return outputs[0]
        first = outputs[0]
        if isinstance(first, torch.Tensor):
            return torch.cat(outputs, dim=0)
        if isinstance(first, dict):
            return {
                k: DistributedEnvPoolBackend._merge_shard_outputs(
                    [o[k] for o in outputs]
                )
                for k in first
            }
        if isinstance(first, list):
            merged: list[Any] = []
            for part in outputs:
                merged.extend(part)
            return merged
        return outputs

    @staticmethod
    def _slice_shard_actions(
        actions: Any, world_size: int, shard_sizes: list[int]
    ) -> list[Any]:
        if world_size == 1:
            return [actions]
        if isinstance(actions, torch.Tensor):
            return list(torch.split(actions, shard_sizes, dim=0))
        if isinstance(actions, dict):
            per_key = {
                k: DistributedEnvPoolBackend._slice_shard_actions(
                    v, world_size, shard_sizes
                )
                for k, v in actions.items()
            }
            return [{k: per_key[k][r] for k in actions} for r in range(world_size)]
        slices: list[Any] = []
        pos = 0
        for size in shard_sizes:
            slices.append(actions[pos : pos + size])
            pos += size
        return slices

    def __init__(
        self,
        *,
        env_name: str,
        num_envs: int,
        cluster: Cluster,
        placement: PlacementStrategy | str | None = None,
        runtime: str | None = None,
        env_dir: Path = Path(".rlinf"),
        scratch_dir: Path | None = None,
        env_cfg: dict[str, Any] | None = None,
        warm_size: int = 0,
        envd_binary: Path | None = None,
        tuning: dict[str, Any] | None = None,
        group_name: str | None = None,
    ) -> None:
        self.env_name = env_name
        self.num_envs = num_envs
        self._cluster = cluster
        self._placement = placement
        self._runtime = runtime
        self._env_dir = str(env_dir)
        self._scratch_dir = str(scratch_dir) if scratch_dir else None
        self._env_cfg = dict(env_cfg) if env_cfg else {}
        self._warm_size = warm_size
        self._envd_binary = str(envd_binary) if envd_binary else None
        self._tuning = dict(tuning) if tuning is not None else None
        self._group_name = group_name or f"EnvPool-{env_name}-{uuid.uuid4().hex[:8]}"
        self._group: Any | None = None
        self._world_size = 0
        self._shard_active: list[int] = []
        self._shard_sizes: list[int] = []
        self._active_ranks: list[int] = []
        self._started = False

    def _resolve_strategy(self) -> PlacementStrategy:
        if isinstance(self._placement, PlacementStrategy):
            return self._placement
        if isinstance(self._placement, str):
            node_group = self._cluster.get_node_group(self._placement)
            if node_group is None:
                raise ValueError(f"Unknown node group {self._placement!r} in cluster.")
            return NodePlacementStrategy(list(node_group.node_ranks))
        return NodePlacementStrategy(list(range(self._cluster.num_nodes)))

    async def start(self) -> None:
        """Launch the :class:`EnvPoolWorker` group across placed nodes."""
        if self._started:
            return
        strategy = self._resolve_strategy()
        placements = strategy.get_placement(self._cluster)
        world_size = len(placements)
        if world_size <= 0:
            raise ValueError("PlacementStrategy produced zero EnvPoolWorker ranks.")
        base, rem = divmod(self.num_envs, world_size)
        shard_sizes = [base + (1 if r < rem else 0) for r in range(world_size)]
        warm_base, warm_rem = divmod(self._warm_size, world_size)
        shard_warm_sizes = [
            min(shard_sizes[r], warm_base + (1 if r < warm_rem else 0))
            for r in range(world_size)
        ]

        self._world_size = world_size
        self._shard_sizes = shard_sizes
        self._active_ranks = [r for r, sz in enumerate(shard_sizes) if sz > 0]
        self._shard_active = [0] * world_size

        group = EnvPoolWorker.create_group(
            env_name=self.env_name,
            shard_num_envs=shard_sizes,
            runtime=self._runtime,
            env_dir=self._env_dir,
            scratch_dir=self._scratch_dir,
            env_cfg=self._env_cfg,
            warm_size=shard_warm_sizes,
            envd_binary=self._envd_binary,
            tuning=self._tuning,
        ).launch(
            self._cluster,
            name=self._group_name,
            placement_strategy=strategy,
        )
        try:
            await group.start_shard().async_wait()
        except BaseException:
            with contextlib.suppress(Exception):
                await group.close_shard().async_wait()
            group._close()
            raise
        self._group = group
        self._started = True

    def _pick_rank(self, task: dict[str, Any] | None) -> int:
        """Locality-aware consistent-hash rank selection with least-loaded fallback."""
        if task:
            affinity = task.get("image") or task.get("repo") or task.get("affinity_key")
            if affinity:
                digest = hashlib.blake2b(
                    str(affinity).encode("utf-8"), digest_size=4
                ).digest()
                preferred = self._active_ranks[
                    int.from_bytes(digest, "little") % len(self._active_ranks)
                ]
                if self._shard_active[preferred] < self._shard_sizes[preferred]:
                    return preferred
        return min(
            self._active_ranks,
            key=lambda r: (
                self._shard_active[r] >= self._shard_sizes[r],
                self._shard_active[r],
            ),
        )

    def _wrap_remote_lease(
        self,
        lease_info: dict[str, Any],
        *,
        task: dict[str, Any] | None = None,
    ) -> EnvSession:
        assert self._group is not None
        rank = int(lease_info["rank"])
        lease_id = str(lease_info["lease_id"])
        runtime_name = str(lease_info["runtime"])

        async def _reset(
            sess: EnvSession, t: dict[str, Any] | None, seed: int | None
        ) -> StepResult:
            del sess
            res = (
                await self._group.execute_on(rank)
                .reset_lease(lease_id, t, seed)
                .async_wait()
            )
            return res[0]

        async def _step(sess: EnvSession, action: Any) -> StepResult:
            del sess
            res = (
                await self._group.execute_on(rank)
                .step_lease(lease_id, action)
                .async_wait()
            )
            return res[0]

        async def _exec(
            sess: EnvSession,
            command: str | Sequence[str],
            timeout_s: float,
            cwd: str | None,
            env: dict[str, str] | None,
        ) -> ExecResult:
            del sess
            res = (
                await self._group.execute_on(rank)
                .exec_lease(lease_id, command, timeout_s, cwd, env)
                .async_wait()
            )
            return res[0]

        async def _put_file(sess: EnvSession, rel_path: str, content: bytes) -> None:
            del sess
            await (
                self._group.execute_on(rank)
                .put_file_lease(lease_id, rel_path, content)
                .async_wait()
            )

        async def _get_file(sess: EnvSession, rel_path: str) -> bytes:
            del sess
            res = (
                await self._group.execute_on(rank)
                .get_file_lease(lease_id, rel_path)
                .async_wait()
            )
            return res[0]

        async def _evaluate(sess: EnvSession) -> EvalResult:
            del sess
            res = (
                await self._group.execute_on(rank).evaluate_lease(lease_id).async_wait()
            )
            return res[0]

        async def _fork(sess: EnvSession, n: int) -> list[EnvSession]:
            forked = (
                await self._group.execute_on(rank).fork_lease(lease_id, n).async_wait()
            )
            children: list[EnvSession] = []
            for item in forked[0]:
                self._shard_active[rank] += 1
                children.append(self._wrap_remote_lease(item, task=sess.task))
            return children

        async def _close(sess: EnvSession) -> None:
            del sess
            self._shard_active[rank] = max(0, self._shard_active[rank] - 1)
            if self._group is not None:
                await self._group.execute_on(rank).release_lease(lease_id).async_wait()

        sess = EnvSession(
            session_id=lease_id,
            env_name=self.env_name,
            runtime_name=runtime_name,
            reset_handler=_reset,
            step_handler=_step,
            exec_handler=_exec,
            put_file_handler=_put_file,
            get_file_handler=_get_file,
            eval_handler=_evaluate,
            on_fork=_fork,
            on_close=_close,
        )
        if task:
            sess.task = dict(task)
        return sess

    async def acquire(self, task: dict[str, Any] | None = None) -> EnvSession:
        """Acquire a session on the best-affinity / least-loaded worker shard."""
        await self.start()
        assert self._group is not None
        rank = self._pick_rank(task)
        self._shard_active[rank] += 1
        try:
            res = await self._group.execute_on(rank).acquire_lease(task).async_wait()
        except BaseException:
            self._shard_active[rank] = max(0, self._shard_active[rank] - 1)
            raise
        return self._wrap_remote_lease(res[0], task=task)

    async def reset(
        self,
        *,
        seed: int | None = None,
        tasks: Sequence[dict[str, Any]] | None = None,
    ) -> Any:
        """Reset all worker shards in parallel and merge their outputs."""
        await self.start()
        assert self._group is not None
        active_sizes = [self._shard_sizes[r] for r in self._active_ranks]
        task_slices = (
            self._slice_shard_actions(
                list(tasks), len(self._active_ranks), active_sizes
            )
            if tasks is not None
            else [None] * len(self._active_ranks)
        )
        works = []
        offset = 0
        for rank, size, rank_tasks in zip(
            self._active_ranks, active_sizes, task_slices
        ):
            r_seed = None if seed is None else seed + offset
            works.append(self._group.execute_on(rank).batch_reset(r_seed, rank_tasks))
            offset += size
        outputs = [(await w.async_wait())[0] for w in works]
        return self._merge_shard_outputs(outputs)

    async def step(self, actions: Any) -> Any:
        """Slice ``actions`` across worker shards, step in parallel, and merge."""
        await self.start()
        assert self._group is not None
        active_sizes = [self._shard_sizes[r] for r in self._active_ranks]
        action_slices = self._slice_shard_actions(
            actions, len(self._active_ranks), active_sizes
        )
        works = [
            self._group.execute_on(rank).batch_step(rank_actions)
            for rank, rank_actions in zip(self._active_ranks, action_slices)
        ]
        outputs = [(await w.async_wait())[0] for w in works]
        return self._merge_shard_outputs(outputs)

    async def chunk_step(self, chunk_actions: Any) -> Any:
        """Slice ``chunk_actions`` across worker shards, step in parallel, and merge."""
        await self.start()
        assert self._group is not None
        active_sizes = [self._shard_sizes[r] for r in self._active_ranks]
        action_slices = self._slice_shard_actions(
            chunk_actions, len(self._active_ranks), active_sizes
        )
        works = [
            self._group.execute_on(rank).batch_chunk_step(rank_actions)
            for rank, rank_actions in zip(self._active_ranks, action_slices)
        ]
        outputs = [(await w.async_wait())[0] for w in works]
        if len(outputs) == 1:
            return outputs[0]
        return tuple(
            self._merge_shard_outputs([o[idx] for o in outputs])
            for idx in range(len(outputs[0]))
        )

    async def update_reset_state_ids(self) -> None:
        """Advance reset-state sampling on all worker shards."""
        if self._group is not None:
            await self._group.update_reset_state_ids_shard().async_wait()

    async def set_is_start(self, value: bool) -> None:
        """Set embodied ``is_start`` flag on all worker shards."""
        if self._group is not None:
            await self._group.set_is_start_shard(bool(value)).async_wait()

    async def prefetch(self, tasks: Sequence[dict[str, Any]]) -> None:
        """Route lookahead prefetch hints to their affinity shards."""
        await self.start()
        assert self._group is not None
        buckets: dict[int, list[dict[str, Any]]] = {
            r: [] for r in range(self._world_size)
        }
        for task in tasks:
            buckets[self._pick_rank(task)].append(task)
        for rank, shard_tasks in buckets.items():
            if shard_tasks:
                await (
                    self._group.execute_on(rank)
                    .prefetch_shard(shard_tasks)
                    .async_wait()
                )

    async def pause(self) -> None:
        """Pause/offload all worker shards."""
        if self._group is not None:
            await self._group.pause_shard().async_wait()

    async def resume(self) -> None:
        """Resume all worker shards."""
        if self._group is not None:
            await self._group.resume_shard().async_wait()

    async def warm(self, count: int) -> int:
        """Pre-warm ``count`` instances across worker shards."""
        if count <= 0:
            return 0
        await self.start()
        assert self._group is not None
        n_active = len(self._active_ranks)
        base, rem = divmod(min(count, self.num_envs), n_active)
        works = [
            self._group.execute_on(rank).warm_shard(
                min(self._shard_sizes[rank], base + (1 if idx < rem else 0))
            )
            for idx, rank in enumerate(self._active_ranks)
        ]
        counts = [(await w.async_wait())[0] for w in works]
        return sum(int(c) for c in counts)

    async def close(self) -> None:
        """Shut down all worker shards and kill their Ray actors."""
        if self._group is not None:
            group = self._group
            self._group = None
            try:
                await group.close_shard().async_wait()
            except Exception as exc:
                logger.warning("Closing EnvPoolWorker shards failed: %s", exc)
            finally:
                group._close()
        self._started = False
