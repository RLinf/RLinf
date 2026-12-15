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

from rlinf.scheduler import (
    Cluster,
    ErrorPolicy,
    NodePlacementStrategy,
    PlacementStrategy,
    Worker,
    WorkerGroupFuncExecutionError,
)
from rlinf.utils.logging import get_logger

from ..sandbox import ExecResult, Sandbox, SandboxRegistry
from .session import (
    EnvSession,
    EnvState,
    EvalResult,
    StepResult,
    ToolResult,
    ToolSchema,
)

logger = get_logger()


class EnvPoolWorker(Worker):
    """Scheduler Worker hosting one local shard of a distributed :class:`EnvPool`."""

    def __init__(
        self,
        *,
        env_name: str,
        shard_num_envs: int | Sequence[int],
        sandbox: Sandbox | None = None,
        env_dir: str = ".rlinf",
        scratch_dir: str | None = None,
        env_cfg: dict[str, Any] | None = None,
        seed_offset: int | None = None,
        total_num_processes: int | None = None,
        warm_size: int | Sequence[int] = 0,
        envd_binary: str | None = None,
    ) -> None:
        super().__init__()
        from .pool import EnvPool

        if isinstance(shard_num_envs, Sequence):
            local_num_envs = int(shard_num_envs[self._rank])
            active_shards = sum(1 for n in shard_num_envs if int(n) > 0)
            active_rank = sum(1 for n in shard_num_envs[: self._rank] if int(n) > 0)
        else:
            local_num_envs = int(shard_num_envs)
            active_shards = self._world_size if local_num_envs > 0 else 0
            active_rank = self._rank
        local_warm = (
            int(warm_size[self._rank])
            if isinstance(warm_size, Sequence)
            else int(warm_size)
        )
        effective_shards = max(1, active_shards)
        base_seed_offset = 0 if seed_offset is None else int(seed_offset)
        base_total_procs = (
            1 if total_num_processes is None else max(1, int(total_num_processes))
        )
        worker_seed_offset = base_seed_offset * effective_shards + active_rank
        worker_total_procs = base_total_procs * effective_shards
        self._pool: Any | None = (
            EnvPool(
                env_name,
                num_envs=local_num_envs,
                sandbox=sandbox,
                dir=env_dir,
                scratch_dir=scratch_dir,
                env_cfg=env_cfg,
                seed_offset=worker_seed_offset,
                total_num_processes=worker_total_procs,
                worker_info=self.worker_info,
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
            for name, c in SandboxRegistry.probe_all().items()
        }
        return {
            "rank": self._rank,
            "warm": self._pool.warm_count if self._pool is not None else 0,
            "capacity": self._pool.num_envs if self._pool is not None else 0,
            "seed_offset": self._pool._seed_offset if self._pool is not None else None,
            "total_num_processes": (
                self._pool._total_num_processes if self._pool is not None else None
            ),
            "sandboxes": caps,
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
        if self._pool is None:
            raise RuntimeError(f"EnvPoolWorker rank {self._rank} shard is closed.")
        sess = await self._pool.acquire(task=task)
        self._leases[sess.session_id] = sess
        return {
            "lease_id": sess.session_id,
            "sandbox": sess.sandbox_name,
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

    async def state_lease(self, lease_id: str) -> EnvState:
        """Return bookkeeping state for an active lease on this shard."""
        return await self._leases[lease_id].state()

    async def evaluate_lease(self, lease_id: str) -> EvalResult:
        """Run the episode evaluator for an active lease on this shard."""
        return await self._leases[lease_id].evaluate()

    async def list_tools_lease(self, lease_id: str) -> list[ToolSchema]:
        """List MCP tools exposed by an active lease on this shard."""
        return await self._leases[lease_id].list_tools()

    async def call_tool_lease(
        self, lease_id: str, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        """Invoke a named MCP tool on an active lease on this shard."""
        return await self._leases[lease_id].call_tool(name, arguments)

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
                    "sandbox": child.sandbox_name,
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
        if self._pool is None:
            raise RuntimeError(f"EnvPoolWorker rank {self._rank} shard is closed.")
        return await self._pool.reset(seed=seed, tasks=tasks, batch_size=batch_size)

    async def batch_step(self, actions: Any, batch_size: int | None = None) -> Any:
        """Step ``batch_size`` active lanes on this shard."""
        if self._pool is None:
            raise RuntimeError(f"EnvPoolWorker rank {self._rank} shard is closed.")
        return await self._pool.step(actions, batch_size=batch_size)

    async def batch_chunk_step(self, chunk_actions: Any) -> Any:
        """Execute a multi-step action chunk on this shard."""
        if self._pool is None:
            raise RuntimeError(f"EnvPoolWorker rank {self._rank} shard is closed.")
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
        first = next(o for o in outputs if o is not None)
        has_none = any(o is None for o in outputs)
        inferred_sizes = (
            list(shard_sizes)
            if shard_sizes is not None and len(shard_sizes) == len(outputs)
            else None
        )
        if isinstance(first, torch.Tensor):
            if has_none:
                if first.ndim == 0:
                    return torch.stack(
                        [
                            o
                            if o is not None
                            else torch.zeros((), dtype=first.dtype, device=first.device)
                            for o in outputs
                        ],
                        dim=0,
                    )
                sizes = (
                    inferred_sizes
                    if inferred_sizes is not None
                    else [first.shape[0]] * len(outputs)
                )
                return torch.cat(
                    [
                        o
                        if o is not None
                        else torch.zeros(
                            (sizes[i], *first.shape[1:]),
                            dtype=first.dtype,
                            device=first.device,
                        )
                        for i, o in enumerate(outputs)
                    ],
                    dim=0,
                )
            if first.ndim == 0:
                return torch.stack(outputs, dim=0)
            return torch.cat(outputs, dim=0)
        if isinstance(first, np.ndarray):
            if has_none:
                if first.ndim == 0:
                    return np.stack(
                        [
                            o if o is not None else np.zeros((), dtype=first.dtype)
                            for o in outputs
                        ],
                        axis=0,
                    )
                sizes = (
                    inferred_sizes
                    if inferred_sizes is not None
                    else [first.shape[0]] * len(outputs)
                )
                return np.concatenate(
                    [
                        o
                        if o is not None
                        else np.zeros((sizes[i], *first.shape[1:]), dtype=first.dtype)
                        for i, o in enumerate(outputs)
                    ],
                    axis=0,
                )
            if first.ndim == 0:
                return np.stack(outputs, axis=0)
            return np.concatenate(outputs, axis=0)
        if isinstance(first, tuple):
            return tuple(
                cls._merge_shard_outputs(
                    [o[i] if o is not None else None for o in outputs],
                    shard_sizes=shard_sizes,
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
            for i, part in enumerate(outputs):
                if part is not None:
                    merged.extend(part)
                elif inferred_sizes is not None:
                    merged.extend([None] * inferred_sizes[i])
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
        else:
            raise TypeError(
                "Expected batch actions to be a dict, torch.Tensor, np.ndarray, "
                f"or non-string sequence, got {type(actions).__name__}."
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
        sandbox: Sandbox | None = None,
        env_dir: Path = Path(".rlinf"),
        scratch_dir: Path | None = None,
        env_cfg: dict[str, Any] | None = None,
        seed_offset: int | None = None,
        total_num_processes: int | None = None,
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
        self._sandbox = sandbox
        self._env_dir = str(env_dir)
        self._scratch_dir = str(scratch_dir) if scratch_dir else None
        self._env_cfg = dict(env_cfg) if env_cfg else {}
        self._seed_offset = seed_offset
        self._total_num_processes = total_num_processes
        self._warm_size = warm_size
        self._envd_binary = str(envd_binary) if envd_binary else None
        self._group_name = group_name or f"EnvPool-{env_name}-{uuid.uuid4().hex[:8]}"
        self._group: Any | None = None
        self._world_size = 0
        self._closed = False
        self._shard_leases: list[int] = []
        self._shard_batch: list[int] = []
        self._shard_sizes: list[int] = []
        self._active_ranks: list[int] = []
        self._batch_active: bool = False
        self._batch_lock: asyncio.Lock | None = None
        self._permit_cond: asyncio.Condition | None = None
        self._reclaim_tasks: set[asyncio.Task[None]] = set()
        self._started = False

    def _ensure_permit_cond(self) -> asyncio.Condition:
        if self._permit_cond is None:
            self._permit_cond = asyncio.Condition()
        return self._permit_cond

    def _ensure_batch_lock(self) -> asyncio.Lock:
        if self._batch_lock is None:
            self._batch_lock = asyncio.Lock()
        return self._batch_lock

    def _shard_occupied(self, rank: int) -> int:
        return self._shard_leases[rank] + self._shard_batch[rank]

    def _shard_free(self, rank: int) -> int:
        return (
            self._shard_sizes[rank] - self._shard_leases[rank] - self._shard_batch[rank]
        )

    def _batch_capacity_available(self, target: int) -> bool:
        if self._is_vector:
            return all(self._shard_leases[r] == 0 for r in self._active_ranks)
        avail = sum(
            self._shard_sizes[r] - self._shard_leases[r] for r in self._active_ranks
        )
        return avail >= target

    def _resolve_strategy(self) -> PlacementStrategy:
        def _alive_group_strategy(
            node_group: Any, *, preserve_label: bool = True
        ) -> NodePlacementStrategy:
            alive_ranks = set(self._cluster.alive_node_ranks)
            alive_local = [
                i for i, nr in enumerate(node_group.node_ranks) if nr in alive_ranks
            ]
            if not alive_local:
                raise RuntimeError(
                    f"Node group {node_group.label!r} has no alive nodes."
                )
            return NodePlacementStrategy(
                alive_local,
                node_group_label=node_group.label if preserve_label else None,
            )

        if self._placement is None:
            default_group = self._cluster.get_node_group()
            if default_group is not None:
                return _alive_group_strategy(default_group, preserve_label=False)
            alive_ranks = self._cluster.alive_node_ranks
            if not alive_ranks:
                raise RuntimeError("Cluster has no alive nodes.")
            return NodePlacementStrategy(alive_ranks)
        if isinstance(self._placement, PlacementStrategy):
            return self._placement
        if isinstance(self._placement, (str, int)) and not isinstance(
            self._placement, bool
        ):
            spec_str = str(self._placement).strip()
            node_group = self._cluster.get_node_group(spec_str)
            if node_group is not None:
                return _alive_group_strategy(node_group)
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
                return _alive_group_strategy(node_group)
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

    @staticmethod
    def _call_all(group: Any) -> Any:
        """Return a WorkerGroup proxy that raises errors without terminating the driver."""
        return group.on_error(ErrorPolicy.RAISE)

    @staticmethod
    def _call_rank(group: Any, rank: int) -> Any:
        """Return a single-rank WorkerGroup proxy that raises errors without killing the driver."""
        return group.execute_on(rank, on_error=ErrorPolicy.RAISE)

    @staticmethod
    async def _await_rpc(work: Any) -> Any:
        """Await a WorkerGroup call and unwrap single-rank worker exceptions."""
        try:
            return await work.async_wait()
        except WorkerGroupFuncExecutionError as exc:
            if len(exc.last_exceptions) == 1:
                err = next(iter(exc.last_exceptions.values()))
                cause = getattr(err, "cause", None)
                if isinstance(cause, BaseException):
                    raise cause from exc
                raise err from exc
            raise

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
        self._shard_leases = [0] * world_size
        self._shard_batch = [0] * world_size
        self._batch_active = False

        group = EnvPoolWorker.create_group(
            env_name=self.env_name,
            shard_num_envs=shard_sizes,
            sandbox=self._sandbox,
            env_dir=self._env_dir,
            scratch_dir=self._scratch_dir,
            env_cfg=self._env_cfg,
            seed_offset=self._seed_offset,
            total_num_processes=self._total_num_processes,
            warm_size=shard_warm_sizes,
            envd_binary=self._envd_binary,
        ).launch(
            self._cluster,
            name=self._group_name,
            placement_strategy=strategy,
        )
        try:
            await self._await_rpc(self._call_all(group).start_shard())
        except BaseException:
            import ray

            if ray.is_initialized():
                with contextlib.suppress(Exception):
                    await self._await_rpc(self._call_all(group).close_shard())
                with contextlib.suppress(Exception):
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
                if self._shard_free(preferred) > 0:
                    return preferred
        return min(
            self._active_ranks,
            key=lambda r: (
                self._shard_free(r) <= 0,
                self._shard_occupied(r),
            ),
        )

    def _schedule_reclaim_leases(
        self, group: Any, rank: int, work: Any, reserved: int
    ) -> None:
        """Reclaim worker-side lease(s) when a caller cancels mid-RPC."""

        async def _reclaim() -> None:
            cond = self._ensure_permit_cond()
            try:
                res = await self._await_rpc(work)
                items = res[0]
                lease_list = items if isinstance(items, list) else [items]
                for item in lease_list:
                    with contextlib.suppress(Exception):
                        await self._await_rpc(
                            self._call_rank(group, rank).release_lease(
                                str(item["lease_id"])
                            )
                        )
            except Exception:
                pass
            finally:
                async with cond:
                    self._shard_leases[rank] = max(
                        0, self._shard_leases[rank] - reserved
                    )
                    cond.notify_all()

        task = asyncio.create_task(_reclaim())
        self._reclaim_tasks.add(task)
        task.add_done_callback(self._reclaim_tasks.discard)

    def _wrap_remote_lease(
        self,
        lease_info: dict[str, Any],
        *,
        task: dict[str, Any] | None = None,
    ) -> EnvSession:
        assert self._group is not None
        rank = int(lease_info["rank"])
        lease_id = str(lease_info["lease_id"])
        sandbox_name = str(lease_info["sandbox"])

        async def _reset(
            sess: EnvSession, t: dict[str, Any] | None, seed: int | None
        ) -> StepResult:
            del sess
            res = await self._await_rpc(
                self._call_rank(self._group, rank).reset_lease(lease_id, t, seed)
            )
            return res[0]

        async def _step(sess: EnvSession, action: Any) -> StepResult:
            del sess
            res = await self._await_rpc(
                self._call_rank(self._group, rank).step_lease(lease_id, action)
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
            res = await self._await_rpc(
                self._call_rank(self._group, rank).exec_lease(
                    lease_id, command, timeout_s, cwd, env
                )
            )
            return res[0]

        async def _put_file(sess: EnvSession, rel_path: str, content: bytes) -> None:
            del sess
            await self._await_rpc(
                self._call_rank(self._group, rank).put_file_lease(
                    lease_id, rel_path, content
                )
            )

        async def _get_file(sess: EnvSession, rel_path: str) -> bytes:
            del sess
            res = await self._await_rpc(
                self._call_rank(self._group, rank).get_file_lease(lease_id, rel_path)
            )
            return res[0]

        async def _state(sess: EnvSession) -> EnvState:
            del sess
            res = await self._await_rpc(
                self._call_rank(self._group, rank).state_lease(lease_id)
            )
            return res[0]

        async def _evaluate(sess: EnvSession) -> EvalResult:
            del sess
            res = await self._await_rpc(
                self._call_rank(self._group, rank).evaluate_lease(lease_id)
            )
            return res[0]

        async def _list_tools(sess: EnvSession) -> list[ToolSchema]:
            del sess
            res = await self._await_rpc(
                self._call_rank(self._group, rank).list_tools_lease(lease_id)
            )
            return res[0]

        async def _call_tool(
            sess: EnvSession, name: str, arguments: dict[str, Any]
        ) -> ToolResult:
            del sess
            res = await self._await_rpc(
                self._call_rank(self._group, rank).call_tool_lease(
                    lease_id, name, arguments
                )
            )
            return res[0]

        async def _fork(sess: EnvSession, n: int) -> list[EnvSession]:
            cond = self._ensure_permit_cond()
            async with cond:
                if self._closed or self._group is None:
                    raise RuntimeError(
                        f"DistributedEnvPoolBackend {self.env_name!r} is closed."
                    )
                if self._shard_free(rank) < n:
                    raise RuntimeError(
                        f"Shard {rank} has insufficient capacity to fork {n} children "
                        f"({self._shard_occupied(rank)}/{self._shard_sizes[rank]} active)."
                    )
                self._shard_leases[rank] += n
                group = self._group
            work = self._call_rank(group, rank).fork_lease(lease_id, n)
            try:
                forked = await self._await_rpc(work)
            except asyncio.CancelledError:
                self._schedule_reclaim_leases(group, rank, work, n)
                raise
            except Exception:
                async with cond:
                    self._shard_leases[rank] = max(0, self._shard_leases[rank] - n)
                    cond.notify_all()
                raise
            if self._closed or self._group is None:
                for item in forked[0]:
                    with contextlib.suppress(Exception):
                        await self._await_rpc(
                            self._call_rank(group, rank).release_lease(
                                str(item["lease_id"])
                            )
                        )
                async with cond:
                    self._shard_leases[rank] = max(0, self._shard_leases[rank] - n)
                    cond.notify_all()
                raise RuntimeError(
                    f"DistributedEnvPoolBackend {self.env_name!r} closed during fork."
                )
            return [self._wrap_remote_lease(item, task=sess.task) for item in forked[0]]

        async def _close(sess: EnvSession) -> None:
            del sess
            try:
                if self._group is not None:
                    await self._await_rpc(
                        self._call_rank(self._group, rank).release_lease(lease_id)
                    )
            finally:
                cond = self._ensure_permit_cond()
                async with cond:
                    self._shard_leases[rank] = max(0, self._shard_leases[rank] - 1)
                    cond.notify_all()

        sess = EnvSession(
            session_id=lease_id,
            env_name=self.env_name,
            sandbox_name=sandbox_name,
            reset_handler=_reset,
            step_handler=_step,
            state_handler=_state,
            exec_handler=_exec,
            put_file_handler=_put_file,
            get_file_handler=_get_file,
            eval_handler=_evaluate,
            tools_handler=_list_tools,
            tool_call_handler=_call_tool,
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
                    or any(self._shard_free(r) > 0 for r in self._active_ranks)
                )
            )
            if self._closed or self._group is None:
                raise RuntimeError(
                    f"DistributedEnvPoolBackend {self.env_name!r} is closed."
                )
            rank = self._pick_rank(task)
            self._shard_leases[rank] += 1
            group = self._group
        work = self._call_rank(group, rank).acquire_lease(task)
        try:
            res = await self._await_rpc(work)
        except asyncio.CancelledError:
            self._schedule_reclaim_leases(group, rank, work, 1)
            raise
        except Exception:
            async with cond:
                self._shard_leases[rank] = max(0, self._shard_leases[rank] - 1)
                cond.notify_all()
            raise
        if self._closed or self._group is None:
            with contextlib.suppress(Exception):
                await self._await_rpc(
                    self._call_rank(group, rank).release_lease(str(res[0]["lease_id"]))
                )
            async with cond:
                self._shard_leases[rank] = max(0, self._shard_leases[rank] - 1)
                cond.notify_all()
            raise RuntimeError(
                f"DistributedEnvPoolBackend {self.env_name!r} closed during acquire."
            )
        return self._wrap_remote_lease(res[0], task=task)

    def _validate_batch_size(self, batch_size: int | None) -> int:
        if batch_size is None:
            return self.num_envs
        target = int(batch_size)
        if self._is_vector:
            if target != self.num_envs:
                raise ValueError(
                    f"Expected batch_size={self.num_envs} for vector distributed EnvPool "
                    f"{self.env_name!r}, got {target}."
                )
            return target
        if target <= 0 or target > self.num_envs:
            raise ValueError(
                f"Expected 1 <= batch_size <= {self.num_envs} for distributed EnvPool "
                f"{self.env_name!r}, got {target}."
            )
        return target

    def _plan_batch_shard_sizes_locked(self, target: int) -> list[int]:
        """Distribute ``target`` across active shards within non-leased capacity.

        Caller holds ``_permit_cond`` after verifying ``_batch_capacity_available(target)``.
        """
        if self._is_vector:
            return [self._shard_sizes[r] for r in self._active_ranks]

        avail = [
            self._shard_sizes[r] - self._shard_leases[r] for r in self._active_ranks
        ]
        assigned = [0] * len(self._active_ranks)
        remaining = target

        # Retain existing batch allocations first so resizes do not churn shards.
        for idx, rank in enumerate(self._active_ranks):
            keep = min(self._shard_batch[rank], avail[idx], remaining)
            assigned[idx] = keep
            remaining -= keep

        # Fill remaining slots from shards with free capacity.
        for idx in range(len(self._active_ranks)):
            if remaining <= 0:
                break
            extra_cap = avail[idx] - assigned[idx]
            if extra_cap > 0:
                take = min(extra_cap, remaining)
                assigned[idx] += take
                remaining -= take

        return assigned

    async def _reset_locked(
        self,
        *,
        seed: int | None = None,
        tasks: Sequence[dict[str, Any]] | None = None,
        batch_size: int | None = None,
    ) -> Any:
        target = self._validate_batch_size(batch_size)
        cond = self._ensure_permit_cond()

        async with cond:
            await cond.wait_for(
                lambda: (
                    self._closed
                    or self._group is None
                    or self._batch_capacity_available(target)
                )
            )
            if self._closed or self._group is None:
                raise RuntimeError(
                    f"DistributedEnvPoolBackend {self.env_name!r} is closed."
                )
            prev_batch = list(self._shard_batch)
            target_sizes = self._plan_batch_shard_sizes_locked(target)
            target_by_rank = [0] * self._world_size
            for rank, size in zip(self._active_ranks, target_sizes):
                target_by_rank[rank] = size
            # Reserve peak capacity during the transition so concurrent acquire()/fork()
            # cannot race onto shards being expanded or still releasing old sessions.
            for rank in self._active_ranks:
                self._shard_batch[rank] = max(prev_batch[rank], target_by_rank[rank])
            group = self._group

        nonzero_pairs = [
            (rank, size)
            for rank, size in zip(self._active_ranks, target_sizes)
            if size > 0
        ]
        zero_ranks = [
            rank
            for rank, size in zip(self._active_ranks, target_sizes)
            if size == 0 and prev_batch[rank] > 0
        ]
        nonzero_ranks = [rank for rank, _ in nonzero_pairs]
        nonzero_sizes = [size for _, size in nonzero_pairs]
        tasks_list = list(tasks) if tasks is not None else None
        try:
            release_works = [
                self._call_rank(group, rank).release_batch_sessions_shard()
                for rank in zero_ranks
            ]
            for w in release_works:
                await self._await_rpc(w)

            if zero_ranks:
                async with cond:
                    for rank in zero_ranks:
                        self._shard_batch[rank] = 0
                    cond.notify_all()

            reset_works = []
            offset = 0
            for rank, size in zip(nonzero_ranks, nonzero_sizes):
                r_seed = None if seed is None else seed + offset
                rank_tasks = (
                    tasks_list[offset : offset + size]
                    if tasks_list is not None
                    else None
                )
                reset_works.append(
                    self._call_rank(group, rank).batch_reset(
                        r_seed, rank_tasks, batch_size=size
                    )
                )
                offset += size

            outputs = [(await self._await_rpc(w))[0] for w in reset_works]
            async with cond:
                for rank in self._active_ranks:
                    self._shard_batch[rank] = target_by_rank[rank]
                self._batch_active = True
                cond.notify_all()
            return self._merge_shard_outputs(outputs, shard_sizes=nonzero_sizes)
        except BaseException:
            if not self._is_vector:
                with contextlib.suppress(Exception):
                    await self._await_rpc(
                        self._call_all(group).release_batch_sessions_shard()
                    )
            async with cond:
                self._shard_batch = [0] * self._world_size
                self._batch_active = False
                cond.notify_all()
            raise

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
        async with self._ensure_batch_lock():
            return await self._reset_locked(
                seed=seed, tasks=tasks, batch_size=batch_size
            )

    async def _reserve_vector_batch_locked(self) -> Any:
        cond = self._ensure_permit_cond()
        async with cond:
            await cond.wait_for(
                lambda: (
                    self._closed
                    or self._group is None
                    or self._batch_capacity_available(self.num_envs)
                )
            )
            if self._closed or self._group is None:
                raise RuntimeError(
                    f"DistributedEnvPoolBackend {self.env_name!r} is closed."
                )
            for rank in self._active_ranks:
                self._shard_batch[rank] = self._shard_sizes[rank]
            self._batch_active = True
            return self._group

    async def step(self, actions: Any, *, batch_size: int | None = None) -> Any:
        """Slice ``actions`` across active batch shards, step in parallel, and merge."""
        await self.start()
        assert self._group is not None
        async with self._ensure_batch_lock():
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
                group = await self._reserve_vector_batch_locked()
                works = [
                    self._call_rank(group, rank).batch_step(
                        rank_actions, batch_size=size
                    )
                    for rank, size, rank_actions in zip(
                        self._active_ranks, active_sizes, action_slices
                    )
                ]
                outputs = [(await self._await_rpc(w))[0] for w in works]
                return self._merge_shard_outputs(outputs, shard_sizes=active_sizes)

            if not self._batch_active:
                target = self._validate_batch_size(batch_size)
                self._slice_shard_actions(actions, 1, [target])
                await self._reset_locked(batch_size=target)
            active_batch = [self._shard_batch[r] for r in self._active_ranks]
            expected_batch = sum(active_batch)
            if batch_size is not None and int(batch_size) != expected_batch:
                raise ValueError(
                    f"Expected batch_size={expected_batch} for active batch in "
                    f"distributed EnvPool {self.env_name!r}, got {batch_size}."
                )
            nonzero_pairs = [
                (rank, size)
                for rank, size in zip(self._active_ranks, active_batch)
                if size > 0
            ]
            nonzero_ranks = [rank for rank, _ in nonzero_pairs]
            nonzero_sizes = [size for _, size in nonzero_pairs]
            action_slices = self._slice_shard_actions(
                actions, len(nonzero_ranks), nonzero_sizes
            )
            works = [
                self._call_rank(self._group, rank).batch_step(
                    rank_actions, batch_size=size
                )
                for rank, size, rank_actions in zip(
                    nonzero_ranks, nonzero_sizes, action_slices
                )
            ]
            outputs = [(await self._await_rpc(w))[0] for w in works]
            return self._merge_shard_outputs(outputs, shard_sizes=nonzero_sizes)

    async def chunk_step(self, chunk_actions: Any) -> Any:
        """Slice ``chunk_actions`` across worker shards, step in parallel, and merge."""
        await self.start()
        assert self._group is not None
        if not self._is_vector:
            raise NotImplementedError(
                f"EnvPool {self.env_name!r} does not implement chunk_step()."
            )
        async with self._ensure_batch_lock():
            active_sizes = [self._shard_sizes[r] for r in self._active_ranks]
            action_slices = self._slice_shard_actions(
                chunk_actions, len(self._active_ranks), active_sizes
            )
            group = await self._reserve_vector_batch_locked()
            works = [
                self._call_rank(group, rank).batch_chunk_step(rank_actions)
                for rank, rank_actions in zip(self._active_ranks, action_slices)
            ]
            outputs = [(await self._await_rpc(w))[0] for w in works]
            return self._merge_chunk_step_outputs(outputs, shard_sizes=active_sizes)

    async def update_reset_state_ids(self) -> None:
        """Advance reset-state sampling on all worker shards."""
        if self._group is not None:
            await self._await_rpc(
                self._call_all(self._group).update_reset_state_ids_shard()
            )

    async def set_is_start(self, value: bool) -> None:
        """Set embodied ``is_start`` flag on all worker shards."""
        if self._group is not None:
            await self._await_rpc(
                self._call_all(self._group).set_is_start_shard(bool(value))
            )

    async def prefetch(self, tasks: Sequence[dict[str, Any]]) -> None:
        """Route lookahead prefetch hints across shards and warm them in parallel."""
        await self.start()
        assert self._group is not None
        if not self._active_ranks or not tasks:
            return
        buckets: dict[int, list[dict[str, Any]]] = {r: [] for r in self._active_ranks}
        planned: dict[int, int] = dict.fromkeys(self._active_ranks, 0)
        for task in tasks:
            chosen: int | None = None
            if task:
                affinity = (
                    task.get("image") or task.get("repo") or task.get("affinity_key")
                )
                if affinity:
                    digest = hashlib.blake2b(
                        str(affinity).encode("utf-8"), digest_size=4
                    ).digest()
                    preferred = self._active_ranks[
                        int.from_bytes(digest, "little") % len(self._active_ranks)
                    ]
                    if self._shard_free(preferred) - planned[preferred] > 0:
                        chosen = preferred
            if chosen is None:
                chosen = min(
                    self._active_ranks,
                    key=lambda r: (
                        self._shard_free(r) - planned[r] <= 0,
                        self._shard_occupied(r) + planned[r],
                    ),
                )
            buckets[chosen].append(task)
            planned[chosen] += 1
        works = [
            self._call_rank(self._group, rank).prefetch_shard(shard_tasks)
            for rank, shard_tasks in buckets.items()
            if shard_tasks
        ]
        if works:
            await asyncio.gather(*(self._await_rpc(w) for w in works))

    async def pause(self) -> None:
        """Pause/offload all worker shards."""
        if self._group is not None:
            await self._await_rpc(self._call_all(self._group).pause_shard())

    async def resume(self) -> None:
        """Resume all worker shards."""
        if self._group is not None:
            await self._await_rpc(self._call_all(self._group).resume_shard())

    async def warm(self, count: int) -> int:
        """Pre-warm ``count`` instances across worker shards."""
        if count <= 0:
            return 0
        await self.start()
        assert self._group is not None
        n_active = len(self._active_ranks)
        base, rem = divmod(min(count, self.num_envs), n_active)
        works = [
            self._call_rank(self._group, rank).warm_shard(
                min(self._shard_sizes[rank], base + (1 if idx < rem else 0))
            )
            for idx, rank in enumerate(self._active_ranks)
        ]
        counts = [(await self._await_rpc(w))[0] for w in works]
        return sum(int(c) for c in counts)

    async def release_batch_sessions(self) -> int:
        """Release all batch sessions allocated across worker shards."""
        cond = self._ensure_permit_cond()
        batch_lock = self._ensure_batch_lock()
        async with batch_lock:
            group = self._group
            counts: list[int] = []
            try:
                if group is not None:
                    counts = await self._await_rpc(
                        self._call_all(group).release_batch_sessions_shard()
                    )
            finally:
                async with cond:
                    self._shard_batch = [0] * self._world_size
                    self._batch_active = False
                    cond.notify_all()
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
        reclaim_tasks = list(self._reclaim_tasks)
        for task in reclaim_tasks:
            task.cancel()
        for task in reclaim_tasks:
            with contextlib.suppress(BaseException):
                await task
        self._reclaim_tasks.clear()
        if self._group is not None:
            group = self._group
            self._group = None
            import ray

            if ray.is_initialized():
                try:
                    await self._await_rpc(self._call_all(group).close_shard())
                except Exception as exc:
                    logger.warning("Closing EnvPoolWorker shards failed: %s", exc)
                finally:
                    with contextlib.suppress(Exception):
                        group.shutdown()
        self._started = False
