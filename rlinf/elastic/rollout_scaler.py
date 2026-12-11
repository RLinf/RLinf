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

"""Zero-downtime dynamic rollout scaling controller for :class:`AsyncAgentRunner`.

Coordinates RLinf's scheduler elasticity (:meth:`WorkerGroup.scale_up`,
:meth:`WorkerGroup.scale_down`, and automatic node discovery in
:class:`NodeManager`), SGLang's HTTP server/router dynamic registration
(:meth:`SGLangRouterWorker.register_server`,
:meth:`SGLangRouterWorker.unregister_server`), lazy P2P NCCL weight sync
targets on the actor (with automatic collective teardown on worker removal),
and :class:`RolloutBufferWorker` admission limits.

Lifecycle of a ``scale_out`` request:
1. Triggered either programmatically on :class:`AsyncAgentRunner` or out-of-band
   by atomically writing a JSON request to the configured control file (or via
   ``python -m rlinf.elastic.rollout_scaler scale-out ...``).
2. Background warmup (overlapped with training / data wait): allocates new
   workers in the existing rollout :class:`WorkerGroup` on the requested GPUs
   and starts ``init_worker(actor_weight_rank_by_instance=...)`` with failover
   disabled so failures do not terminate the driver. Existing rollout instances
   keep serving uninterrupted, and any warmup failure rolls back cleanly without
   affecting the training job.
3. Atomic promotion at the next weight-sync window: active rollout instances
   pause, the actor appends the new P2P weight targets, a single weight sync
   delivers the latest version to both existing and new instances, active
   instances resume, the new instances' URLs are registered on
   :class:`SGLangRouterWorker`, and optional buffer capacity updates take
   effect immediately.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
import typing
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence

from rlinf.scheduler import Cluster, FlexiblePlacementStrategy
from rlinf.scheduler.cluster.node import NodeGroupInfo
from rlinf.scheduler.placement.placement import MultiNodeGroupResolver
from rlinf.workers.rollout.utils import (
    DisaggRankMapper,
    assign_rollout_targets_to_actors,
    instance_ids_to_entry_process_ranks,
)

if typing.TYPE_CHECKING:
    from rlinf.runners.async_agent_runner import AsyncAgentRunner
    from rlinf.scheduler import WorkerGroupFuncResult as Handle

logger = logging.getLogger(__name__)

_HISTORY_LIMIT = 32


@dataclass
class RolloutScaleRequest:
    """Declarative request to scale rollout instances out or in at runtime."""

    action: Literal["scale_out", "scale_in"]
    request_id: str = field(default_factory=lambda: f"scale-{uuid.uuid4().hex[:8]}")
    # Scale-out fields: per-worker-process global hardware rank lists, e.g.
    # [[2, 3]] for one TP2 instance on GPUs 2-3, or [[8, 9], [10, 11]] for two
    # TP2 instances on a newly joined node.
    hardware_ranks: list[list[int]] = field(default_factory=list)
    node_group: Optional[str | list[str]] = None
    # Scale-in fields: rollout model_instance_id values to drain and remove.
    instance_ids: list[int] = field(default_factory=list)
    drain_timeout_s: float = 30.0
    # Optional RolloutBuffer admission adjustments applied alongside scaling.
    max_inflight_groups: Optional[int] = None
    max_buffered_groups: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "request_id": self.request_id,
            "hardware_ranks": [list(g) for g in self.hardware_ranks],
            "node_group": self.node_group,
            "instance_ids": list(self.instance_ids),
            "drain_timeout_s": self.drain_timeout_s,
            "max_inflight_groups": self.max_inflight_groups,
            "max_buffered_groups": self.max_buffered_groups,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RolloutScaleRequest":
        action = str(data.get("action", "")).strip().lower()
        if action not in ("scale_out", "scale_in"):
            raise ValueError(
                f"RolloutScaleRequest action must be 'scale_out' or 'scale_in', got {action!r}."
            )
        request_id = str(data.get("request_id") or f"scale-{uuid.uuid4().hex[:8]}")
        raw_hw = data.get("hardware_ranks") or []
        hardware_ranks = [[int(g) for g in proc_gpus] for proc_gpus in raw_hw]
        raw_insts = data.get("instance_ids") or []
        instance_ids = [int(i) for i in raw_insts]
        node_group = data.get("node_group", None)
        if isinstance(node_group, list):
            node_group = [str(x) for x in node_group]
        elif node_group is not None:
            node_group = str(node_group)
        max_inflight = data.get("max_inflight_groups", None)
        max_buffered = data.get("max_buffered_groups", None)
        return cls(
            action=action,  # type: ignore[arg-type]
            request_id=request_id,
            hardware_ranks=hardware_ranks,
            node_group=node_group,
            instance_ids=instance_ids,
            drain_timeout_s=float(data.get("drain_timeout_s", 30.0)),
            max_inflight_groups=(
                int(max_inflight) if max_inflight is not None else None
            ),
            max_buffered_groups=(
                int(max_buffered) if max_buffered is not None else None
            ),
        )


@dataclass
class _PendingScaleOut:
    """In-flight scale-out operation warming up before weight-sync promotion."""

    request: RolloutScaleRequest
    new_ranks: list[int]
    entry_ranks: list[int]
    instance_ids: list[int]
    instance_ranks: dict[int, list[int]]
    instance_entry_ranks: dict[int, int]
    instance_hardware_ranks: dict[int, list[int]]
    node_group: tuple[str, ...]
    actor_additions: dict[int, list[tuple[int, int]]]
    init_handle: "Handle"
    state: Literal["warming_up", "ready_for_sync"] = "warming_up"
    url_by_instance: dict[int, str] = field(default_factory=dict)


def _normalize_node_group(
    node_group: Optional[str | Sequence[str]],
) -> tuple[str, ...]:
    """Normalize a node-group label specification into a canonical tuple."""
    if node_group is None:
        return (NodeGroupInfo.DEFAULT_GROUP_LABEL,)
    if isinstance(node_group, str):
        return (node_group,)
    return tuple(str(label) for label in node_group)


def _get_active_ranks(worker_group: Any) -> list[int]:
    """Return the sorted active worker ranks from a ``WorkerGroup``."""
    return sorted(int(w.rank) for w in worker_group.worker_info_list)


@contextmanager
def without_failover(worker_group: Any):
    """Temporarily disable driver failover and rank pruning for recoverable RPCs.

    On real :class:`WorkerGroup` instances, disables ``fail_fast`` so remote
    exceptions surface directly from ``.wait()`` without sending ``SIGUSR1``
    or silently pruning live actors/routers/buffers. Also toggles
    ``set_failover_mode`` for compatibility with lightweight group stubs.
    """
    prev_failover = getattr(worker_group, "_failover", True)
    prev_fail_fast = getattr(worker_group, "_default_fail_fast", True)
    if hasattr(worker_group, "set_fail_fast_mode"):
        worker_group.set_fail_fast_mode(False)
    if hasattr(worker_group, "set_failover_mode"):
        worker_group.set_failover_mode(False)
    try:
        yield worker_group
    finally:
        if hasattr(worker_group, "set_fail_fast_mode"):
            worker_group.set_fail_fast_mode(prev_fail_fast)
        if hasattr(worker_group, "set_failover_mode"):
            worker_group.set_failover_mode(prev_failover)


def write_scale_request(control_file: str, request: RolloutScaleRequest) -> None:
    """Atomically write a scale request JSON file for a running runner to pick up."""
    parent = os.path.dirname(os.path.abspath(control_file))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{control_file}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(request.to_dict(), f, indent=2)
    os.replace(tmp_path, control_file)


def status_file_for(control_file: str) -> str:
    """Return the companion status JSON path for ``control_file``."""
    base, ext = os.path.splitext(control_file)
    if ext == ".json":
        return f"{base}.status.json"
    return f"{control_file}.status.json"


class RolloutScaler:
    """Orchestrates zero-downtime rollout scale-out and scale-in for :class:`AsyncAgentRunner`."""

    def __init__(
        self,
        runner: "AsyncAgentRunner",
        *,
        cluster: Optional[Cluster] = None,
        control_file: Optional[str] = None,
        poll_interval_s: float = 1.0,
    ) -> None:
        self._runner = runner
        self._cluster = cluster
        self._control_file = control_file
        self._status_file = status_file_for(control_file) if control_file else None
        self._poll_interval_s = float(poll_interval_s)
        self._last_poll_time: float = 0.0

        self._active_instance_ranks: dict[int, list[int]] = {}
        self._active_instance_entry_rank: dict[int, int] = {}
        self._active_instance_urls: dict[int, str] = {}
        self._active_instance_hardware_ranks: dict[int, list[int]] = {}
        self._active_instance_node_group: dict[int, tuple[str, ...]] = {}
        self._reserved_non_rollout_hw: list[tuple[tuple[str, ...], int]] = []
        self._actor_targets: dict[int, set[tuple[int, int]]] = {}

        self._pending_scale_outs: list[_PendingScaleOut] = []
        self._pending_scale_ins: list[RolloutScaleRequest] = []
        self._processed_request_ids: set[str] = set()
        self._history: list[dict[str, Any]] = []

        self._init_hardware_bookkeeping()
        self._init_actor_target_bookkeeping()

    @staticmethod
    def _component_node_group(placement: Any, comp: str) -> tuple[str, ...]:
        """Resolve the node-group label(s) of a statically placed component."""
        if hasattr(placement, "get_strategy"):
            try:
                strategy = placement.get_strategy(comp)
            except Exception:
                strategy = None
            if strategy is not None:
                labels = getattr(strategy, "_node_group_labels", None)
                if labels:
                    return _normalize_node_group(labels)
                label = getattr(strategy, "_node_group_label", None)
                if label:
                    return _normalize_node_group(label)
        return (NodeGroupInfo.DEFAULT_GROUP_LABEL,)

    def _init_hardware_bookkeeping(self) -> None:
        """Record initially allocated GPU ranks across all components."""
        placement = self._runner.component_placement
        if placement is None:
            return
        for comp in getattr(placement, "components", ()):
            if comp in ("rollout", "reward"):
                continue
            try:
                ranks = placement.get_hardware_ranks(comp)
            except Exception:
                ranks = None
            if ranks:
                ng_key = self._component_node_group(placement, comp)
                for r in ranks:
                    self._reserved_non_rollout_hw.append((ng_key, int(r)))

        nnodes = int(placement.rollout_nnodes_per_model_instance)
        gpus_per_proc = int(placement.rollout_gpus_per_process)
        num_instances = int(placement.rollout_num_model_instances)
        rollout_ng = self._component_node_group(placement, "rollout")
        try:
            rollout_hw = list(placement.get_hardware_ranks("rollout") or ())
        except Exception:
            rollout_hw = []
        gpus_per_instance = gpus_per_proc * nnodes
        for inst_id in range(num_instances):
            entry = placement.rollout_model_instance_entry_process_rank(inst_id)
            self._active_instance_entry_rank[inst_id] = entry
            self._active_instance_ranks[inst_id] = [entry + i for i in range(nnodes)]
            self._active_instance_node_group[inst_id] = rollout_ng
            start = inst_id * gpus_per_instance
            end = start + gpus_per_instance
            if end <= len(rollout_hw):
                self._active_instance_hardware_ranks[inst_id] = [
                    int(r) for r in rollout_hw[start:end]
                ]
            else:
                self._active_instance_hardware_ranks[inst_id] = []

    def _init_actor_target_bookkeeping(self) -> None:
        """Initialize per-actor rollout weight-sync targets locally without actor RPCs.

        Mirrors :meth:`DisaggRankMapper.get_actor_rank_to_rollout_rank_map` so
        scale-out warmup can assign targets immediately while the actor is busy
        inside ``run_training()``.
        """
        placement = self._runner.component_placement
        if placement is None:
            return
        actor_world_size = int(placement.actor_world_size)
        rollout_tp_size = int(placement.rollout_tp_size)
        rollout_world_size = (
            int(placement.rollout_num_model_instances) * rollout_tp_size
        )
        rank_map = DisaggRankMapper.get_actor_rank_to_rollout_rank_map(
            actor_tp_size=1,
            actor_pp_size=1,
            actor_world_size=actor_world_size,
            rollout_tp_size=rollout_tp_size,
            rollout_world_size=rollout_world_size,
        )
        self._actor_targets = {
            int(actor_rank): {
                (int(t[0]), int(t[1]))
                for t in instance_ids_to_entry_process_ranks(targets, placement)
            }
            for actor_rank, targets in rank_map.items()
        }

    def register_initial_urls(self, entry_urls: list[str]) -> None:
        """Record the initial active rollout instances' advertised server URLs."""
        for inst_id, url in zip(sorted(self._active_instance_entry_rank), entry_urls):
            self._active_instance_urls[inst_id] = url
        self._write_status()

    @property
    def active_instance_ids(self) -> set[int]:
        return set(self._active_instance_entry_rank.keys())

    @property
    def active_entry_ranks(self) -> list[int]:
        return [
            self._active_instance_entry_rank[i]
            for i in sorted(self._active_instance_entry_rank)
        ]

    @property
    def has_pending_scale_outs(self) -> bool:
        return bool(self._pending_scale_outs)

    @property
    def has_pending_scale_ins(self) -> bool:
        return bool(self._pending_scale_ins)

    def _resolve_hardware_keys(
        self,
        node_group: tuple[str, ...],
        hw_ranks: Sequence[int],
    ) -> list[tuple[str, Any, int]]:
        """Map ``(node_group, hw_rank)`` pairs to canonical overlap keys.

        When a real :class:`Cluster` with matching :class:`NodeGroupInfo`s is
        available, resolves each rank to its physical ``(node_rank, local_hw)``
        so cross-node-group overlaps are caught accurately. Falls back to
        node-group-scoped keys when running against lightweight cluster stubs.
        """
        cluster = self._cluster or getattr(self._runner.rollout, "_cluster", None)
        resolver: Optional[MultiNodeGroupResolver] = None
        if cluster is not None and hasattr(cluster, "get_node_group"):
            node_groups = [cluster.get_node_group(lbl) for lbl in node_group]
            if node_groups and all(ng is not None for ng in node_groups):
                resolver = MultiNodeGroupResolver(node_groups)

        keys: list[tuple[str, Any, int]] = []
        for hw_rank in hw_ranks:
            rank_int = int(hw_rank)
            if resolver is not None:
                try:
                    node = resolver.get_node_by_hardware_rank(rank_int)
                    local_hw = resolver.get_local_hardware_rank(rank_int)
                    keys.append(("physical", int(node.node_rank), int(local_hw)))
                    continue
                except ValueError:
                    pass
            keys.append(("scoped", node_group, rank_int))
        return keys

    def _in_use_hardware_keys(self) -> set[tuple[str, Any, int]]:
        used: set[tuple[str, Any, int]] = set()
        reserved_by_group: dict[tuple[str, ...], list[int]] = {}
        for ng_key, hw_rank in self._reserved_non_rollout_hw:
            reserved_by_group.setdefault(ng_key, []).append(hw_rank)
        for ng_key, ranks in reserved_by_group.items():
            used.update(self._resolve_hardware_keys(ng_key, ranks))

        for inst_id, hw in self._active_instance_hardware_ranks.items():
            ng_key = self._active_instance_node_group.get(
                inst_id, (NodeGroupInfo.DEFAULT_GROUP_LABEL,)
            )
            used.update(self._resolve_hardware_keys(ng_key, hw))

        for pending in self._pending_scale_outs:
            for hw in pending.instance_hardware_ranks.values():
                used.update(self._resolve_hardware_keys(pending.node_group, hw))
        return used

    def _resolve_cluster(self) -> Cluster:
        if self._cluster is not None:
            return self._cluster
        rollout_cluster = getattr(self._runner.rollout, "_cluster", None)
        if rollout_cluster is not None:
            self._cluster = rollout_cluster
            return rollout_cluster
        self._cluster = Cluster()
        return self._cluster

    def _assert_scaling_supported(self) -> None:
        if self._runner._session_router is None:
            raise RuntimeError(
                "Dynamic rollout scaling requires SGLang server/router mode "
                "(session_server.enable=True with SGLangRouterWorker)."
            )
        if not self._runner.component_placement.is_disaggregated:
            raise RuntimeError(
                "Dynamic rollout scaling is only supported in disaggregated placement mode."
            )
        backend_type = self._runner.cfg.rollout.sglang.get("backend_type", "engine")
        if backend_type != "server":
            raise RuntimeError(
                f"Dynamic rollout scaling requires rollout.sglang.backend_type='server', "
                f"got {backend_type!r}."
            )

    def _record_event(
        self,
        request: RolloutScaleRequest,
        status: str,
        *,
        detail: str = "",
        extra: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "request_id": request.request_id,
            "action": request.action,
            "status": status,
            "timestamp": time.time(),
            "detail": detail,
        }
        if extra:
            entry.update(extra)
        self._history.append(entry)
        if len(self._history) > _HISTORY_LIMIT:
            self._history = self._history[-_HISTORY_LIMIT:]
        self._write_status()
        return entry

    def get_status(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of dynamic rollout scaling state."""
        return {
            "active_instances": [
                {
                    "instance_id": inst_id,
                    "entry_rank": self._active_instance_entry_rank[inst_id],
                    "worker_ranks": list(self._active_instance_ranks.get(inst_id, [])),
                    "hardware_ranks": list(
                        self._active_instance_hardware_ranks.get(inst_id, [])
                    ),
                    "url": self._active_instance_urls.get(inst_id),
                }
                for inst_id in sorted(self._active_instance_entry_rank)
            ],
            "pending_scale_outs": [
                {
                    "request_id": p.request.request_id,
                    "state": p.state,
                    "instance_ids": list(p.instance_ids),
                    "worker_ranks": list(p.new_ranks),
                    "urls": dict(p.url_by_instance),
                }
                for p in self._pending_scale_outs
            ],
            "pending_scale_ins": [
                {
                    "request_id": req.request_id,
                    "instance_ids": list(req.instance_ids),
                }
                for req in self._pending_scale_ins
            ],
            "history": list(self._history),
        }

    def _write_status(self) -> None:
        if not self._status_file:
            return
        try:
            parent = os.path.dirname(os.path.abspath(self._status_file))
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp_path = f"{self._status_file}.tmp.{os.getpid()}"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self.get_status(), f, indent=2)
            os.replace(tmp_path, self._status_file)
        except OSError as exc:
            logger.warning(
                f"Failed to write rollout scaling status to {self._status_file}: {exc}"
            )

    def _current_actor_target_counts(self) -> tuple[int, dict[int, int]]:
        """Return current rollout target counts per actor rank locally (incl. pending).

        Computed purely from local bookkeeping so scale-out warmup never blocks
        behind a synchronous ``actor.run_training()`` RPC.
        """
        actor_world_size = int(self._runner.component_placement.actor_world_size)
        counts: dict[int, int] = {
            rank: len(self._actor_targets.get(rank, ()))
            for rank in range(actor_world_size)
        }
        for pending in self._pending_scale_outs:
            for actor_rank, additions in pending.actor_additions.items():
                counts[actor_rank] = counts.get(actor_rank, 0) + len(additions)
        return actor_world_size, counts

    def submit_request(self, request: RolloutScaleRequest) -> dict[str, Any]:
        """Validate and accept a dynamic rollout scale request."""
        if request.request_id in self._processed_request_ids:
            return self._record_event(
                request, "ignored", detail="Duplicate request_id already processed."
            )
        self._processed_request_ids.add(request.request_id)

        try:
            self._assert_scaling_supported()
            self._validate_buffer_capacity(request)
            if request.action == "scale_out":
                return self._start_scale_out(request)
            return self._queue_scale_in(request)
        except Exception as exc:
            logger.error(
                f"Rollout scaling request {request.request_id} ({request.action}) rejected: {exc}"
            )
            return self._record_event(request, "failed", detail=str(exc))

    def _validate_buffer_capacity(self, request: RolloutScaleRequest) -> None:
        if request.max_inflight_groups is not None and request.max_inflight_groups < 1:
            raise ValueError(
                f"max_inflight_groups must be >= 1, got {request.max_inflight_groups}."
            )
        if request.max_buffered_groups is not None:
            min_buffered = 1
            data_cfg = getattr(self._runner.cfg, "data", None)
            if data_cfg is not None:
                batch_size = data_cfg.get("rollout_batch_size", None)
                if batch_size is not None:
                    min_buffered = max(1, int(batch_size))
            if request.max_buffered_groups < min_buffered:
                raise ValueError(
                    f"max_buffered_groups ({request.max_buffered_groups}) must be >= "
                    f"rollout_batch_size ({min_buffered})."
                )

    def _validate_scale_out_shape(
        self, request: RolloutScaleRequest
    ) -> list[list[int]]:
        """Validate scale-out hardware rank layout and return a sorted non-mutating copy."""
        if not request.hardware_ranks:
            raise ValueError("scale_out requires non-empty hardware_ranks.")
        placement = self._runner.component_placement
        gpus_per_proc = int(placement.rollout_gpus_per_process)
        nnodes = int(placement.rollout_nnodes_per_model_instance)
        if len(request.hardware_ranks) % nnodes != 0:
            raise ValueError(
                f"scale_out process count ({len(request.hardware_ranks)}) must be a "
                f"multiple of rollout_nnodes_per_model_instance ({nnodes})."
            )
        flat_requested: list[int] = []
        normalized_procs: list[list[int]] = []
        for proc_gpus in request.hardware_ranks:
            if len(proc_gpus) != gpus_per_proc:
                raise ValueError(
                    f"Each scale_out process must specify exactly {gpus_per_proc} "
                    f"hardware rank(s) (matching rollout_gpus_per_process), got {proc_gpus}."
                )
            sorted_proc = sorted(int(g) for g in proc_gpus)
            if sorted_proc[0] < 0:
                raise ValueError(
                    f"Hardware ranks must be non-negative, got {proc_gpus}."
                )
            normalized_procs.append(sorted_proc)
            flat_requested.extend(sorted_proc)
        if len(flat_requested) != len(set(flat_requested)):
            raise ValueError(
                f"Duplicate hardware ranks in scale_out request: {request.hardware_ranks}."
            )
        # Match FlexiblePlacementStrategy.get_placement() process ordering up front
        # without mutating request.hardware_ranks in place.
        normalized_procs.sort(key=lambda g: g[0])
        return normalized_procs

    def _validate_scale_out_overlap(
        self,
        sorted_hw_ranks: list[list[int]],
        node_group: tuple[str, ...],
    ) -> None:
        flat_requested = [g for proc in sorted_hw_ranks for g in proc]
        in_use = self._in_use_hardware_keys()
        requested_keys = self._resolve_hardware_keys(node_group, flat_requested)
        overlapping_ranks = sorted(
            {
                hw_rank
                for hw_rank, key in zip(flat_requested, requested_keys)
                if key in in_use
            }
        )
        if overlapping_ranks:
            raise ValueError(
                f"Requested hardware ranks {overlapping_ranks} are already allocated "
                f"to active or pending workers."
            )

    def _start_scale_out(self, request: RolloutScaleRequest) -> dict[str, Any]:
        """Spawn new rollout workers and kick off non-blocking SGLang warmup."""
        sorted_hw_ranks = self._validate_scale_out_shape(request)
        node_group_key = _normalize_node_group(request.node_group)
        self._validate_scale_out_overlap(sorted_hw_ranks, node_group_key)

        placement = self._runner.component_placement
        nnodes = int(placement.rollout_nnodes_per_model_instance)
        rollout_tp_size = int(placement.rollout_tp_size)

        strategy = FlexiblePlacementStrategy(
            hardware_ranks_list=[list(g) for g in sorted_hw_ranks],
            node_group_label=request.node_group,
        )
        before_ranks = set(_get_active_ranks(self._runner.rollout))
        self._runner.rollout.scale_up(strategy)
        new_ranks = sorted(set(_get_active_ranks(self._runner.rollout)) - before_ranks)

        unaligned = [
            new_ranks[i]
            for i in range(0, len(new_ranks), nnodes)
            if new_ranks[i] % nnodes != 0
            or new_ranks[i : i + nnodes]
            != list(range(new_ranks[i], new_ranks[i] + nnodes))
        ]
        if len(new_ranks) != len(sorted_hw_ranks) or unaligned:
            if new_ranks:
                self._runner.rollout.scale_down(new_ranks)
            raise RuntimeError(
                f"Newly assigned rollout ranks {new_ranks} are not aligned to "
                f"rollout_nnodes_per_model_instance={nnodes}."
            )

        instance_ranks: dict[int, list[int]] = {}
        instance_entry_ranks: dict[int, int] = {}
        instance_hardware_ranks: dict[int, list[int]] = {}
        for idx, rank in enumerate(new_ranks):
            inst_id = placement.rollout_model_instance_id(rank)
            instance_ranks.setdefault(inst_id, []).append(rank)
            if placement.rollout_node_rank_in_model_instance(rank) == 0:
                instance_entry_ranks[inst_id] = rank
            instance_hardware_ranks.setdefault(inst_id, []).extend(sorted_hw_ranks[idx])

        instance_ids = sorted(instance_entry_ranks.keys())
        entry_ranks = [instance_entry_ranks[i] for i in instance_ids]

        try:
            actor_world_size, current_counts = self._current_actor_target_counts()
            actor_additions, actor_weight_rank_by_instance = (
                assign_rollout_targets_to_actors(
                    actor_world_size=actor_world_size,
                    current_target_counts=current_counts,
                    new_instance_entry_ranks=instance_entry_ranks,
                    rollout_tp_size=rollout_tp_size,
                )
            )
            with without_failover(self._runner.rollout):
                init_handle = self._runner.rollout.execute_on(*new_ranks).init_worker(
                    actor_weight_rank_by_instance=actor_weight_rank_by_instance
                )
        except BaseException:
            self._runner.rollout.scale_down(new_ranks)
            raise

        pending = _PendingScaleOut(
            request=request,
            new_ranks=new_ranks,
            entry_ranks=entry_ranks,
            instance_ids=instance_ids,
            instance_ranks=instance_ranks,
            instance_entry_ranks=instance_entry_ranks,
            instance_hardware_ranks=instance_hardware_ranks,
            node_group=node_group_key,
            actor_additions=actor_additions,
            init_handle=init_handle,
        )
        self._pending_scale_outs.append(pending)
        logger.info(
            f"Rollout scale-out {request.request_id}: warming up instance(s) "
            f"{instance_ids} on ranks {new_ranks} (hardware={request.hardware_ranks})."
        )
        return self._record_event(
            request,
            "warming_up",
            detail=f"Warming up rollout instances {instance_ids} on ranks {new_ranks}.",
            extra={"instance_ids": instance_ids, "worker_ranks": new_ranks},
        )

    def _queue_scale_in(self, request: RolloutScaleRequest) -> dict[str, Any]:
        if not request.instance_ids:
            raise ValueError("scale_in requires non-empty instance_ids.")
        unique_ids = list(dict.fromkeys(int(i) for i in request.instance_ids))
        unknown = [i for i in unique_ids if i not in self._active_instance_entry_rank]
        if unknown:
            raise ValueError(
                f"Cannot scale_in unknown rollout instance_ids {unknown} "
                f"(active: {sorted(self._active_instance_entry_rank)})."
            )
        already_queued = {
            inst_id for req in self._pending_scale_ins for inst_id in req.instance_ids
        }
        remaining = (
            set(self._active_instance_entry_rank) - already_queued - set(unique_ids)
        )
        if not remaining:
            raise ValueError(
                "Cannot scale_in all active rollout instances; at least 1 active "
                "instance must remain."
            )
        request.instance_ids = unique_ids
        self._pending_scale_ins.append(request)
        logger.info(
            f"Rollout scale-in {request.request_id}: queued removal of instance(s) "
            f"{unique_ids} for the next step boundary."
        )
        return self._record_event(
            request,
            "queued",
            detail=f"Queued removal of instances {unique_ids}.",
            extra={"instance_ids": unique_ids},
        )

    def _poll_control_file(self) -> None:
        if not self._control_file or not os.path.exists(self._control_file):
            return
        claim_path = (
            f"{self._control_file}.processing.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        )
        try:
            os.replace(self._control_file, claim_path)
        except FileNotFoundError:
            return
        except OSError as exc:
            logger.warning(
                f"Failed to claim rollout scale control file {self._control_file}: {exc}"
            )
            return
        try:
            with open(claim_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(
                f"Ignoring unreadable rollout scale control file {self._control_file}: {exc}"
            )
            return
        finally:
            try:
                os.remove(claim_path)
            except OSError:
                pass

        requests_list = payload if isinstance(payload, list) else [payload]
        for raw_item in requests_list:
            try:
                req = RolloutScaleRequest.from_dict(raw_item)
            except Exception as exc:
                logger.error(f"Invalid rollout scale request {raw_item!r}: {exc}")
                continue
            self.submit_request(req)

    def poll(self, *, force: bool = False) -> None:
        """Poll external control file and advance any completed background warmups."""
        now = time.monotonic()
        if not force and (now - self._last_poll_time) < self._poll_interval_s:
            return
        self._last_poll_time = now

        self._poll_control_file()

        still_pending: list[_PendingScaleOut] = []
        for pending in self._pending_scale_outs:
            if pending.state != "warming_up" or not pending.init_handle.done():
                still_pending.append(pending)
                continue
            try:
                pending.init_handle.wait()
                active_ranks = set(_get_active_ranks(self._runner.rollout))
                missing_ranks = [r for r in pending.new_ranks if r not in active_ranks]
                if missing_ranks:
                    raise RuntimeError(
                        f"New rollout rank(s) {missing_ranks} failed during warmup."
                    )
                with without_failover(self._runner.rollout):
                    urls = (
                        self._runner.rollout.execute_on(*pending.entry_ranks)
                        .get_server_url()
                        .wait()
                    )
                if len(urls) != len(pending.instance_ids) or any(
                    u is None for u in urls
                ):
                    raise RuntimeError(
                        f"New rollout instance(s) {pending.instance_ids} failed to "
                        f"advertise server URLs: {urls!r}"
                    )
                pending.url_by_instance = {
                    inst_id: str(url)
                    for inst_id, url in zip(pending.instance_ids, urls)
                }
                pending.state = "ready_for_sync"
                still_pending.append(pending)
                logger.info(
                    f"Rollout scale-out {pending.request.request_id}: instance(s) "
                    f"{pending.instance_ids} warmed up and ready for promotion at next "
                    f"weight sync ({pending.url_by_instance})."
                )
                self._record_event(
                    pending.request,
                    "ready_for_sync",
                    detail="Warmup complete; awaiting next weight-sync window.",
                    extra={
                        "instance_ids": pending.instance_ids,
                        "urls": pending.url_by_instance,
                    },
                )
            except Exception as exc:
                logger.error(
                    f"Rollout scale-out {pending.request.request_id} failed during "
                    f"warmup ({exc!r}); rolling back new ranks {pending.new_ranks} "
                    f"without disrupting training."
                )
                self._cleanup_failed_workers(pending.new_ranks)
                self._record_event(
                    pending.request,
                    "failed",
                    detail=f"Warmup failed and rolled back: {exc}",
                    extra={"instance_ids": pending.instance_ids},
                )
        self._pending_scale_outs = still_pending

    def _cleanup_failed_workers(self, ranks: list[int]) -> None:
        active_ranks = set(_get_active_ranks(self._runner.rollout))
        live_ranks = [rank for rank in ranks if rank in active_ranks]
        if not live_ranks:
            return
        stop_handles = []
        with without_failover(self._runner.rollout):
            for rank in live_ranks:
                try:
                    stop_handles.append(self._runner.rollout.execute_on(rank).stop())
                except Exception:
                    pass
        for handle in stop_handles:
            try:
                handle.wait()
            except Exception:
                pass
        remaining = [
            rank
            for rank in live_ranks
            if rank in set(_get_active_ranks(self._runner.rollout))
        ]
        if not remaining:
            return
        try:
            self._runner.rollout.scale_down(remaining)
        except Exception as exc:
            logger.warning(
                f"Failed removing rolled-back rollout ranks {remaining}: {exc}"
            )

    def pop_ready_scale_outs(self) -> list[_PendingScaleOut]:
        """Return and remove all warmed-up scale-outs ready for atomic promotion."""
        self.poll(force=True)
        ready = [p for p in self._pending_scale_outs if p.state == "ready_for_sync"]
        self._pending_scale_outs = [
            p for p in self._pending_scale_outs if p.state != "ready_for_sync"
        ]
        return ready

    def merge_actor_additions(
        self, promoted: list[_PendingScaleOut]
    ) -> dict[int, list[tuple[int, int]]]:
        merged: dict[int, list[tuple[int, int]]] = {}
        for item in promoted:
            for actor_rank, targets in item.actor_additions.items():
                merged.setdefault(actor_rank, []).extend(targets)
        return merged

    def finalize_promoted_scale_outs(
        self, promoted: list[_PendingScaleOut], version: int
    ) -> list[int]:
        """Register promoted rollout servers with the router and activate them.

        Runs after existing active instances have already synced weights and
        resumed serving, so a registration or capacity-update failure rolls back
        only the newly promoted instances without terminating the training run.
        """
        registered_urls: list[str] = []
        promoted_instance_ids: list[int] = []
        new_max_inflight: Optional[int] = None
        new_max_buffered: Optional[int] = None

        try:
            for item in promoted:
                for inst_id in item.instance_ids:
                    url = item.url_by_instance[inst_id]
                    with without_failover(self._runner._session_router):
                        self._runner._session_router.register_server(url).wait()
                    registered_urls.append(url)
                if item.request.max_inflight_groups is not None:
                    new_max_inflight = item.request.max_inflight_groups
                if item.request.max_buffered_groups is not None:
                    new_max_buffered = item.request.max_buffered_groups

            if new_max_inflight is not None or new_max_buffered is not None:
                with without_failover(self._runner.rollout_buffer):
                    self._runner.rollout_buffer.update_capacity(
                        max_inflight_groups=new_max_inflight,
                        max_buffered_groups=new_max_buffered,
                    ).wait()

            for item in promoted:
                for actor_rank, targets in item.actor_additions.items():
                    self._actor_targets.setdefault(actor_rank, set()).update(
                        (int(t[0]), int(t[1])) for t in targets
                    )
                for inst_id in item.instance_ids:
                    self._active_instance_ranks[inst_id] = list(
                        item.instance_ranks[inst_id]
                    )
                    self._active_instance_entry_rank[inst_id] = (
                        item.instance_entry_ranks[inst_id]
                    )
                    self._active_instance_hardware_ranks[inst_id] = list(
                        item.instance_hardware_ranks[inst_id]
                    )
                    self._active_instance_node_group[inst_id] = item.node_group
                    self._active_instance_urls[inst_id] = item.url_by_instance[inst_id]
                    self._runner._rollout_loaded_versions[inst_id] = version
                    promoted_instance_ids.append(inst_id)
                self._record_event(
                    item.request,
                    "completed",
                    detail=f"Promoted rollout instances {item.instance_ids} at weight version {version}.",
                    extra={
                        "instance_ids": item.instance_ids,
                        "version": version,
                        "urls": item.url_by_instance,
                    },
                )
        except BaseException as exc:
            for url in registered_urls:
                try:
                    with without_failover(self._runner._session_router):
                        self._runner._session_router.unregister_server(url).wait()
                except Exception:
                    pass
            self.rollback_promoted_scale_outs(promoted, exc)
            if not isinstance(exc, Exception):
                raise
            logger.error(
                f"Rolled back promoted rollout scale-out after error ({exc!r}); "
                f"training continues with {len(self._active_instance_entry_rank)} active instance(s)."
            )
            return []

        logger.info(
            f"Dynamic rollout scale-out active: +{len(promoted_instance_ids)} instance(s) "
            f"(total active={len(self._active_instance_entry_rank)}, version={version})."
        )
        return promoted_instance_ids

    def rollback_promoted_scale_outs(
        self,
        promoted: list[_PendingScaleOut],
        error: BaseException,
        *,
        detach_actor: bool = True,
    ) -> None:
        """Cleanly detach and tear down promoted instances if sync/registration fails."""
        all_targets: list[tuple[int, int]] = []
        for item in promoted:
            for actor_rank, targets in item.actor_additions.items():
                all_targets.extend(targets)
                tracked = self._actor_targets.get(actor_rank)
                if tracked is not None:
                    for target in targets:
                        tracked.discard((int(target[0]), int(target[1])))
        if (
            detach_actor
            and all_targets
            and hasattr(self._runner.actor, "remove_rollout_weight_dst_ranks")
        ):
            try:
                with without_failover(self._runner.actor):
                    self._runner.actor.remove_rollout_weight_dst_ranks(
                        all_targets
                    ).wait()
            except Exception as exc:
                logger.warning(f"Failed detaching actor targets during rollback: {exc}")
        for item in promoted:
            for inst_id in item.instance_ids:
                self._active_instance_ranks.pop(inst_id, None)
                self._active_instance_entry_rank.pop(inst_id, None)
                self._active_instance_hardware_ranks.pop(inst_id, None)
                self._active_instance_node_group.pop(inst_id, None)
                self._active_instance_urls.pop(inst_id, None)
                self._runner._rollout_loaded_versions.pop(inst_id, None)
            self._cleanup_failed_workers(item.new_ranks)
            self._record_event(
                item.request,
                "failed",
                detail=f"Promotion rolled back after error: {error}",
                extra={"instance_ids": item.instance_ids},
            )

    def apply_pending_scale_ins(self) -> list[int]:
        """Drain, unregister, detach, and remove any queued scale-in instances."""
        if not self._pending_scale_ins:
            return []

        queued = list(self._pending_scale_ins)
        self._pending_scale_ins.clear()
        removed_all: list[int] = []
        rollout_tp_size = int(self._runner.component_placement.rollout_tp_size)

        for req in queued:
            valid_ids = [
                i for i in req.instance_ids if i in self._active_instance_entry_rank
            ]
            if not valid_ids:
                continue
            if len(self._active_instance_entry_rank) - len(valid_ids) < 1:
                self._record_event(
                    req,
                    "failed",
                    detail="Cannot scale_in: at least 1 active rollout instance must remain.",
                )
                continue

            entry_ranks = [self._active_instance_entry_rank[i] for i in valid_ids]
            all_worker_ranks = [
                r for i in valid_ids for r in self._active_instance_ranks[i]
            ]
            urls = [
                self._active_instance_urls[i]
                for i in valid_ids
                if i in self._active_instance_urls
            ]

            try:
                # 1. Stop routing new traffic to the instances being removed.
                for url in urls:
                    with without_failover(self._runner._session_router):
                        self._runner._session_router.unregister_server(url).wait()

                # 2. Best-effort drain in-flight requests, then abort any stragglers.
                self._drain_or_abort_instances(entry_ranks, req.drain_timeout_s)

                # 3. Detach weight-sync targets on Actor before stopping engines.
                targets_to_remove = [
                    (entry_rank, tp_rank)
                    for entry_rank in entry_ranks
                    for tp_rank in range(rollout_tp_size)
                ]
                if hasattr(self._runner.actor, "remove_rollout_weight_dst_ranks"):
                    with without_failover(self._runner.actor):
                        self._runner.actor.remove_rollout_weight_dst_ranks(
                            targets_to_remove
                        ).wait()
                remove_set = set(targets_to_remove)
                for tracked in self._actor_targets.values():
                    tracked.difference_update(remove_set)

                # 4. Stop SGLang subprocesses and remove Ray actors from WorkerGroup.
                self._cleanup_failed_workers(all_worker_ranks)

                for inst_id in valid_ids:
                    self._active_instance_ranks.pop(inst_id, None)
                    self._active_instance_entry_rank.pop(inst_id, None)
                    self._active_instance_hardware_ranks.pop(inst_id, None)
                    self._active_instance_node_group.pop(inst_id, None)
                    self._active_instance_urls.pop(inst_id, None)
                    self._runner._rollout_loaded_versions.pop(inst_id, None)
                    removed_all.append(inst_id)

                # 5. Apply optional buffer capacity adjustment once instances are removed.
                if (
                    req.max_inflight_groups is not None
                    or req.max_buffered_groups is not None
                ):
                    with without_failover(self._runner.rollout_buffer):
                        self._runner.rollout_buffer.update_capacity(
                            max_inflight_groups=req.max_inflight_groups,
                            max_buffered_groups=req.max_buffered_groups,
                        ).wait()

                logger.info(
                    f"Rollout scale-in {req.request_id}: removed instance(s) {valid_ids} "
                    f"(remaining active={len(self._active_instance_entry_rank)})."
                )
                self._record_event(
                    req,
                    "completed",
                    detail=f"Removed rollout instances {valid_ids}.",
                    extra={"instance_ids": valid_ids},
                )
            except Exception as exc:
                logger.error(
                    f"Rollout scale-in {req.request_id} failed for instance(s) "
                    f"{valid_ids}: {exc!r}"
                )
                self._record_event(
                    req,
                    "failed",
                    detail=f"Scale-in failed: {exc}",
                    extra={"instance_ids": valid_ids},
                )

        return removed_all

    def _drain_or_abort_instances(
        self, entry_ranks: list[int], drain_timeout_s: float
    ) -> None:
        if not entry_ranks:
            return
        deadline = time.monotonic() + max(0.0, float(drain_timeout_s))
        while time.monotonic() < deadline:
            try:
                with without_failover(self._runner.rollout):
                    states = (
                        self._runner.rollout.execute_on(*entry_ranks)
                        .check_running_state()
                        .wait()
                    )
            except Exception:
                break
            busy = any(
                st is not None
                and (
                    getattr(st, "num_running_reqs", 0) > 0
                    or getattr(st, "num_queue_reqs", 0) > 0
                )
                for st in states
            )
            if not busy:
                return
            time.sleep(0.5)
        try:
            with without_failover(self._runner.rollout):
                self._runner.rollout.execute_on(*entry_ranks).abort_generation().wait()
        except Exception as exc:
            logger.warning(
                f"Best-effort abort_generation on scaled-in ranks {entry_ranks} failed: {exc}"
            )

    def abort_pending_scale_outs(self) -> None:
        """Stop and remove any warming-up scale-out workers during runner shutdown."""
        if not self._pending_scale_outs:
            return
        pending_list = list(self._pending_scale_outs)
        self._pending_scale_outs.clear()
        for pending in pending_list:
            if pending.state == "ready_for_sync" or pending.init_handle.done():
                self._cleanup_failed_workers(pending.new_ranks)
            else:
                # Warming-up SGLangServerProcess.start() blocks the actor event
                # loop in synchronous health polling (up to 900s). Kill directly
                # and let the subprocess parent-death watchdog reap SGLang.
                try:
                    self._runner.rollout.scale_down(pending.new_ranks, force=True)
                except Exception as exc:
                    logger.warning(
                        f"Failed removing warming-up rollout ranks {pending.new_ranks}: {exc}"
                    )
            self._record_event(
                pending.request,
                "cancelled",
                detail="Cancelled pending scale-out during runner shutdown.",
                extra={"instance_ids": pending.instance_ids},
            )


def _parse_gpu_groups(raw_groups: Sequence[str]) -> list[list[int]]:
    """Parse ``--gpus 2,3 --gpus 4,5`` CLI flags into ``[[2, 3], [4, 5]]``."""
    parsed: list[list[int]] = []
    for item in raw_groups:
        ranks = [int(tok.strip()) for tok in item.split(",") if tok.strip()]
        if not ranks:
            raise ValueError(f"Empty --gpus specification: {item!r}")
        parsed.append(ranks)
    return parsed


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI helper to submit dynamic rollout scale requests to a running job."""
    parser = argparse.ArgumentParser(
        prog="python -m rlinf.elastic.rollout_scaler",
        description="Send dynamic rollout scale-out / scale-in commands to a running AsyncAgentRunner.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_out = sub.add_parser(
        "scale-out", help="Add rollout instances without restarting."
    )
    p_out.add_argument(
        "--control-file", required=True, help="Runner control JSON path."
    )
    p_out.add_argument(
        "--gpus",
        action="append",
        required=True,
        help="Comma-separated global GPU ranks for one rollout worker process (repeatable).",
    )
    p_out.add_argument("--node-group", default=None, help="Optional node group label.")
    p_out.add_argument("--max-inflight", type=int, default=None)
    p_out.add_argument("--max-buffered", type=int, default=None)
    p_out.add_argument("--request-id", default=None)

    p_in = sub.add_parser("scale-in", help="Drain and remove rollout instances.")
    p_in.add_argument("--control-file", required=True, help="Runner control JSON path.")
    p_in.add_argument(
        "--instances",
        required=True,
        help="Comma-separated rollout model_instance_id values to remove (e.g. '2' or '2,3').",
    )
    p_in.add_argument("--drain-timeout", type=float, default=30.0)
    p_in.add_argument("--max-inflight", type=int, default=None)
    p_in.add_argument("--max-buffered", type=int, default=None)
    p_in.add_argument("--request-id", default=None)

    p_st = sub.add_parser("status", help="Print latest dynamic rollout scaling status.")
    p_st.add_argument("--control-file", required=True, help="Runner control JSON path.")

    args = parser.parse_args(argv)
    if args.command == "status":
        st_path = status_file_for(args.control_file)
        if not os.path.exists(st_path):
            print(f"No status file found at {st_path}")
            return 1
        with open(st_path, "r", encoding="utf-8") as f:
            print(f.read())
        return 0

    if args.command == "scale-out":
        req = RolloutScaleRequest(
            action="scale_out",
            request_id=args.request_id or f"scale-{uuid.uuid4().hex[:8]}",
            hardware_ranks=_parse_gpu_groups(args.gpus),
            node_group=args.node_group,
            max_inflight_groups=args.max_inflight,
            max_buffered_groups=args.max_buffered,
        )
    else:
        inst_ids = [int(x.strip()) for x in args.instances.split(",") if x.strip()]
        req = RolloutScaleRequest(
            action="scale_in",
            request_id=args.request_id or f"scale-{uuid.uuid4().hex[:8]}",
            instance_ids=inst_ids,
            drain_timeout_s=float(args.drain_timeout),
            max_inflight_groups=args.max_inflight,
            max_buffered_groups=args.max_buffered,
        )

    write_scale_request(args.control_file, req)
    print(f"Wrote {req.action} request {req.request_id} to {args.control_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
