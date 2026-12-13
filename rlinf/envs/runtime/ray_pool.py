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

import asyncio
import contextlib
import hashlib
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rlinf.scheduler import Cluster, NodePlacementStrategy, PlacementStrategy, Worker
from rlinf.utils.logging import get_logger

from .drivers import ExecResult, RuntimeRegistry
from .session import EnvSession, StepResult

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
                seed_offset=self._rank,
                total_num_processes=self._world_size,
                warm_size=local_warm,
                envd_binary=envd_binary,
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
        batch_size: int | None = None,
    ) -> Any:
        """Reset up to ``batch_size`` lanes on this shard."""
        return await self._pool.reset(seed=seed, tasks=tasks, batch_size=batch_size)

    async def batch_step(self, actions: Any, batch_size: int | None = None) -> Any:
        """Step ``batch_size`` active lanes on this shard."""
        return await self._pool.step(actions, batch_size=batch_size)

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

    async def release_batch_sessions_shard(self) -> int:
        """Close and release all batch sessions owned by this shard."""
        if self._pool is None:
            return 0
        return await self._pool.release_batch_sessions()

    async def close_shard(self) -> None:
        """Cleanly close all leases and destroy the local shard pool."""
        for sess in list(self._leases.values()):
            await sess.close()
        self._leases.clear()
        pool = self._pool
        self._pool = None
        if pool is not None:
            await pool.close()


class DistributedEnvPoolBackend:
    """Manage a multi-worker :class:`EnvPoolWorker` group on ``Cluster``."""

    @classmethod
    def _merge_shard_outputs(
        cls,
        outputs: list[Any],
        shard_sizes: Sequence[int] | None = None,
    ) -> Any:
        if len(outputs) == 1:
            return outputs[0]
        if all(o is None for o in outputs):
            return None
        first = outputs[0]
        if isinstance(first, torch.Tensor):
            if first.ndim == 0:
                return torch.stack(outputs, dim=0)
            return torch.cat(outputs, dim=0)
        if isinstance(first, np.ndarray):
            if first.ndim == 0:
                return np.stack(outputs, axis=0)
            return np.concatenate(outputs, axis=0)
        if isinstance(first, tuple):
            return tuple(
                cls._merge_shard_outputs(
                    [o[i] for o in outputs], shard_sizes=shard_sizes
                )
                for i in range(len(first))
            )
        if isinstance(first, dict):
            all_keys = list(
                dict.fromkeys(
                    k for part in outputs if isinstance(part, dict) for k in part
                )
            )
            merged_dict: dict[Any, Any] = {}
            for k in all_keys:
                present = [
                    (idx, part[k])
                    for idx, part in enumerate(outputs)
                    if isinstance(part, dict) and part.get(k) is not None
                ]
                if not present:
                    merged_dict[k] = None
                    continue
                if len(present) == len(outputs):
                    merged_dict[k] = cls._merge_shard_outputs(
                        [val for _, val in present], shard_sizes=shard_sizes
                    )
                    continue
                sample_idx, sample = present[0]
                inferred_sizes = (
                    list(shard_sizes)
                    if shard_sizes is not None and len(shard_sizes) == len(outputs)
                    else None
                )
                if isinstance(sample, torch.Tensor) and sample.ndim > 0:
                    if inferred_sizes is None:
                        inferred_sizes = [sample.shape[0]] * len(outputs)
                    padded_t = [
                        part[k]
                        if isinstance(part, dict) and part.get(k) is not None
                        else torch.zeros(
                            (inferred_sizes[i], *sample.shape[1:]),
                            dtype=sample.dtype,
                            device=sample.device,
                        )
                        for i, part in enumerate(outputs)
                    ]
                    merged_dict[k] = torch.cat(padded_t, dim=0)
                elif isinstance(sample, np.ndarray) and sample.ndim > 0:
                    if inferred_sizes is None:
                        inferred_sizes = [sample.shape[0]] * len(outputs)
                    padded_a = [
                        part[k]
                        if isinstance(part, dict) and part.get(k) is not None
                        else np.zeros(
                            (inferred_sizes[i], *sample.shape[1:]),
                            dtype=sample.dtype,
                        )
                        for i, part in enumerate(outputs)
                    ]
                    merged_dict[k] = np.concatenate(padded_a, axis=0)
                elif isinstance(sample, dict):
                    padded_d = [
                        part[k]
                        if isinstance(part, dict) and isinstance(part.get(k), dict)
                        else {}
                        for part in outputs
                    ]
                    merged_dict[k] = cls._merge_shard_outputs(
                        padded_d, shard_sizes=shard_sizes
                    )
                elif isinstance(sample, list):
                    if inferred_sizes is None:
                        inferred_sizes = [len(sample)] * len(outputs)
                    padded_l: list[Any] = []
                    for i, part in enumerate(outputs):
                        if isinstance(part, dict) and part.get(k) is not None:
                            padded_l.extend(part[k])
                        else:
                            padded_l.extend([None] * inferred_sizes[i])
                    merged_dict[k] = padded_l
                else:
                    merged_dict[k] = [
                        part.get(k) if isinstance(part, dict) else None
                        for part in outputs
                    ]
            return merged_dict
        if isinstance(first, list):
            merged: list[Any] = []
            for part in outputs:
                merged.extend(part)
            return merged
        return outputs

    @classmethod
    def _merge_chunk_step_outputs(
        cls,
        outputs: list[Any],
        shard_sizes: Sequence[int] | None = None,
    ) -> Any:
        if len(outputs) == 1:
            return outputs[0]
        merged_fields: list[Any] = []
        for idx in range(len(outputs[0])):
            parts = [o[idx] for o in outputs]
            if (
                isinstance(parts[0], list)
                and parts[0]
                and all(isinstance(p, list) and len(p) == len(parts[0]) for p in parts)
            ):
                # Per-timestep lists (e.g. obs_list, infos_list): merge each
                # timestep across shards along batch dim=0 rather than time.
                merged_fields.append(
                    [
                        cls._merge_shard_outputs(
                            [p[t] for p in parts], shard_sizes=shard_sizes
                        )
                        for t in range(len(parts[0]))
                    ]
                )
            else:
                merged_fields.append(
                    cls._merge_shard_outputs(parts, shard_sizes=shard_sizes)
                )
        return tuple(merged_fields)

    @staticmethod
    def _slice_shard_actions(
        actions: Any, world_size: int, shard_sizes: list[int]
    ) -> list[Any]:
        expected_total = sum(shard_sizes)
        if isinstance(actions, dict):
            per_key = {
                k: DistributedEnvPoolBackend._slice_shard_actions(
                    v, world_size, shard_sizes
                )
                for k, v in actions.items()
            }
            return [{k: per_key[k][r] for k in actions} for r in range(world_size)]
        if isinstance(actions, torch.Tensor):
            if actions.ndim == 0 or int(actions.shape[0]) != expected_total:
                raise ValueError(
                    f"Expected leading batch dimension {expected_total} for actions "
                    f"tensor, got shape {tuple(actions.shape)}."
                )
            if world_size == 1:
                return [actions]
            return list(torch.split(actions, shard_sizes, dim=0))
        if isinstance(actions, np.ndarray):
            if actions.ndim == 0 or int(actions.shape[0]) != expected_total:
                raise ValueError(
                    f"Expected leading batch dimension {expected_total} for actions "
                    f"ndarray, got shape {actions.shape}."
                )
        elif isinstance(actions, Sequence) and not isinstance(
            actions, (str, bytes, bytearray)
        ):
            if len(actions) != expected_total:
                raise ValueError(
                    f"Expected {expected_total} actions for batch step, got {len(actions)}."
                )
        if world_size == 1:
            return [actions]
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
        group_name: str | None = None,
        is_vector: bool = False,
    ) -> None:
        self.env_name = env_name
        self.num_envs = num_envs
        self._is_vector = is_vector
        self._cluster = cluster
        self._placement = placement
        self._runtime = runtime
        self._env_dir = str(env_dir)
        self._scratch_dir = str(scratch_dir) if scratch_dir else None
        self._env_cfg = dict(env_cfg) if env_cfg else {}
        self._warm_size = warm_size
        self._envd_binary = str(envd_binary) if envd_binary else None
        self._group_name = group_name or f"EnvPool-{env_name}-{uuid.uuid4().hex[:8]}"
        self._group: Any | None = None
        self._world_size = 0
        self._closed = False
        self._shard_active: list[int] = []
        self._shard_sizes: list[int] = []
        self._active_ranks: list[int] = []
        self._batch_shard_sizes: list[int] | None = None
        self._permit_cond: asyncio.Condition | None = None
        self._started = False

    def _ensure_permit_cond(self) -> asyncio.Condition:
        if self._permit_cond is None:
            self._permit_cond = asyncio.Condition()
        return self._permit_cond

    def _resolve_strategy(self) -> PlacementStrategy:
        if self._placement is None:
            return NodePlacementStrategy(list(range(self._cluster.num_nodes)))
        if isinstance(self._placement, PlacementStrategy):
            return self._placement
        if isinstance(self._placement, (str, int)) and not isinstance(
            self._placement, bool
        ):
            spec_str = str(self._placement).strip()
            node_group = self._cluster.get_node_group(spec_str)
            if node_group is not None:
                return NodePlacementStrategy(list(node_group.node_ranks))
            from omegaconf import OmegaConf

            from rlinf.scheduler import ComponentPlacement

            try:
                cp = ComponentPlacement(
                    OmegaConf.create(
                        {"cluster": {"component_placement": {"env": spec_str}}}
                    ),
                    self._cluster,
                )
            except Exception as exc:
                raise ValueError(
                    f"Unknown node group or invalid component_placement {self._placement!r}: {exc}"
                ) from exc
            return cp.get_strategy("env")
        if isinstance(self._placement, dict):
            from omegaconf import OmegaConf

            from rlinf.scheduler import ComponentPlacement

            spec_dict = dict(self._placement)
            if "node_group" in spec_dict and "placement" not in spec_dict:
                node_group = self._cluster.get_node_group(str(spec_dict["node_group"]))
                if node_group is None:
                    raise ValueError(
                        f"Unknown node group {spec_dict['node_group']!r} in cluster."
                    )
                return NodePlacementStrategy(list(node_group.node_ranks))
            try:
                cp = ComponentPlacement(
                    OmegaConf.create(
                        {"cluster": {"component_placement": {"env": spec_dict}}}
                    ),
                    self._cluster,
                )
            except Exception as exc:
                raise ValueError(
                    f"Invalid component_placement mapping {self._placement!r}: {exc}"
                ) from exc
            return cp.get_strategy("env")
        raise ValueError(
            f"Unsupported placement specification {self._placement!r} "
            f"(type {type(self._placement).__name__})."
        )

    async def start(self) -> None:
        """Launch the :class:`EnvPoolWorker` group across placed nodes."""
        if self._closed:
            raise RuntimeError(
                f"DistributedEnvPoolBackend {self.env_name!r} has been closed."
            )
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
            group.shutdown()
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

        async def _fork(sess: EnvSession, n: int) -> list[EnvSession]:
            cond = self._ensure_permit_cond()
            async with cond:
                if self._closed or self._group is None:
                    raise RuntimeError(
                        f"DistributedEnvPoolBackend {self.env_name!r} is closed."
                    )
                if self._shard_active[rank] + n > self._shard_sizes[rank]:
                    raise RuntimeError(
                        f"Shard {rank} has insufficient capacity to fork {n} children "
                        f"({self._shard_active[rank]}/{self._shard_sizes[rank]} active)."
                    )
                self._shard_active[rank] += n
                group = self._group
            try:
                forked = (
                    await group.execute_on(rank).fork_lease(lease_id, n).async_wait()
                )
                if self._closed or self._group is None:
                    raise RuntimeError(
                        f"DistributedEnvPoolBackend {self.env_name!r} closed during fork."
                    )
                return [
                    self._wrap_remote_lease(item, task=sess.task) for item in forked[0]
                ]
            except BaseException:
                async with cond:
                    self._shard_active[rank] = max(0, self._shard_active[rank] - n)
                    cond.notify_all()
                raise

        async def _close(sess: EnvSession) -> None:
            del sess
            try:
                if self._group is not None:
                    await (
                        self._group.execute_on(rank)
                        .release_lease(lease_id)
                        .async_wait()
                    )
            finally:
                cond = self._ensure_permit_cond()
                async with cond:
                    self._shard_active[rank] = max(0, self._shard_active[rank] - 1)
                    cond.notify_all()

        sess = EnvSession(
            session_id=lease_id,
            env_name=self.env_name,
            runtime_name=runtime_name,
            reset_handler=_reset,
            step_handler=_step,
            exec_handler=_exec,
            put_file_handler=_put_file,
            get_file_handler=_get_file,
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
        cond = self._ensure_permit_cond()
        async with cond:
            await cond.wait_for(
                lambda: (
                    self._closed
                    or self._group is None
                    or any(
                        self._shard_active[r] < self._shard_sizes[r]
                        for r in self._active_ranks
                    )
                )
            )
            if self._closed or self._group is None:
                raise RuntimeError(
                    f"DistributedEnvPoolBackend {self.env_name!r} is closed."
                )
            rank = self._pick_rank(task)
            self._shard_active[rank] += 1
            group = self._group
        try:
            res = await group.execute_on(rank).acquire_lease(task).async_wait()
            if self._closed or self._group is None:
                raise RuntimeError(
                    f"DistributedEnvPoolBackend {self.env_name!r} closed during acquire."
                )
            return self._wrap_remote_lease(res[0], task=task)
        except BaseException:
            async with cond:
                self._shard_active[rank] = max(0, self._shard_active[rank] - 1)
                cond.notify_all()
            raise

    def _compute_batch_shard_sizes(self, batch_size: int | None) -> list[int]:
        """Distribute ``batch_size`` across active shards within each shard's capacity."""
        capacities = [self._shard_sizes[r] for r in self._active_ranks]
        if batch_size is None:
            return capacities
        target = int(batch_size)
        if self._is_vector:
            if target != self.num_envs:
                raise ValueError(
                    f"Expected batch_size={self.num_envs} for vector distributed EnvPool "
                    f"{self.env_name!r}, got {target}."
                )
            return capacities
        if target <= 0 or target > self.num_envs:
            raise ValueError(
                f"Expected 1 <= batch_size <= {self.num_envs} for distributed EnvPool "
                f"{self.env_name!r}, got {target}."
            )
        remaining = target
        assigned: list[int] = []
        for cap in capacities:
            take = min(cap, remaining)
            assigned.append(take)
            remaining -= take
        return assigned

    async def reset(
        self,
        *,
        seed: int | None = None,
        tasks: Sequence[dict[str, Any]] | None = None,
        batch_size: int | None = None,
    ) -> Any:
        """Reset ``batch_size`` (default all) lanes across worker shards and merge outputs."""
        await self.start()
        assert self._group is not None
        target_sizes = self._compute_batch_shard_sizes(batch_size)
        nonzero_pairs = [
            (rank, size)
            for rank, size in zip(self._active_ranks, target_sizes)
            if size > 0
        ]
        zero_ranks = [
            rank for rank, size in zip(self._active_ranks, target_sizes) if size == 0
        ]
        nonzero_ranks = [rank for rank, _ in nonzero_pairs]
        nonzero_sizes = [size for _, size in nonzero_pairs]
        tasks_list = list(tasks) if tasks is not None else None
        release_works = [
            self._group.execute_on(rank).release_batch_sessions_shard()
            for rank in zero_ranks
        ]
        reset_works = []
        offset = 0
        for rank, size in zip(nonzero_ranks, nonzero_sizes):
            r_seed = None if seed is None else seed + offset
            rank_tasks = (
                tasks_list[offset : offset + size] if tasks_list is not None else None
            )
            reset_works.append(
                self._group.execute_on(rank).batch_reset(
                    r_seed, rank_tasks, batch_size=size
                )
            )
            offset += size
        for w in release_works:
            await w.async_wait()
        outputs = [(await w.async_wait())[0] for w in reset_works]
        self._batch_shard_sizes = target_sizes
        return self._merge_shard_outputs(outputs, shard_sizes=nonzero_sizes)

    async def step(self, actions: Any, *, batch_size: int | None = None) -> Any:
        """Slice ``actions`` across active batch shards, step in parallel, and merge."""
        await self.start()
        assert self._group is not None
        if self._is_vector:
            if batch_size is not None and int(batch_size) != self.num_envs:
                raise ValueError(
                    f"Expected batch_size={self.num_envs} for vector distributed EnvPool "
                    f"{self.env_name!r}, got {batch_size}."
                )
            active_sizes = [self._shard_sizes[r] for r in self._active_ranks]
            action_slices = self._slice_shard_actions(
                actions, len(self._active_ranks), active_sizes
            )
            works = [
                self._group.execute_on(rank).batch_step(rank_actions, batch_size=size)
                for rank, size, rank_actions in zip(
                    self._active_ranks, active_sizes, action_slices
                )
            ]
            outputs = [(await w.async_wait())[0] for w in works]
            return self._merge_shard_outputs(outputs, shard_sizes=active_sizes)

        if self._batch_shard_sizes is None:
            await self.reset(batch_size=batch_size)
        assert self._batch_shard_sizes is not None
        expected_batch = sum(self._batch_shard_sizes)
        if batch_size is not None and int(batch_size) != expected_batch:
            raise ValueError(
                f"Expected batch_size={expected_batch} for active batch in "
                f"distributed EnvPool {self.env_name!r}, got {batch_size}."
            )
        nonzero_pairs = [
            (rank, size)
            for rank, size in zip(self._active_ranks, self._batch_shard_sizes)
            if size > 0
        ]
        nonzero_ranks = [rank for rank, _ in nonzero_pairs]
        nonzero_sizes = [size for _, size in nonzero_pairs]
        action_slices = self._slice_shard_actions(
            actions, len(nonzero_ranks), nonzero_sizes
        )
        works = [
            self._group.execute_on(rank).batch_step(rank_actions, batch_size=size)
            for rank, size, rank_actions in zip(
                nonzero_ranks, nonzero_sizes, action_slices
            )
        ]
        outputs = [(await w.async_wait())[0] for w in works]
        return self._merge_shard_outputs(outputs, shard_sizes=nonzero_sizes)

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
        return self._merge_chunk_step_outputs(outputs, shard_sizes=active_sizes)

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

    async def release_batch_sessions(self) -> int:
        """Release all batch sessions allocated across worker shards."""
        self._batch_shard_sizes = None
        if self._group is None:
            return 0
        counts = await self._group.release_batch_sessions_shard().async_wait()
        return sum(int(c) for c in counts)

    async def mark_closing(self) -> None:
        """Mark the backend closed and wake all blocked ``acquire()`` waiters."""
        self._closed = True
        cond = self._permit_cond
        if cond is not None:
            async with cond:
                cond.notify_all()

    async def close(self) -> None:
        """Shut down all worker shards and kill their Ray actors."""
        await self.mark_closing()
        if self._group is not None:
            group = self._group
            self._group = None
            try:
                await group.close_shard().async_wait()
            except Exception as exc:
                logger.warning("Closing EnvPoolWorker shards failed: %s", exc)
            finally:
                group.shutdown()
        self._started = False
