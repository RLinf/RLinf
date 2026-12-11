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

"""Executable specification for scheduler elastic scaling and fault tolerance.

This module is the single source of truth shared by runtime verification
(JSONL trace validation) and Hypothesis stateful model-based tests. It is
structured in two refinement layers so that future TLA+/TLC or theorem-proving
models map 1-to-1 onto its atomic actions and state predicates:

1. **API contract layer** (caller-visible ``scale_down``, ``scale_up``, fault
   handling, and cluster topology): ``SD-*``, ``SU-*``, ``FT-*``, ``NT-*``.
2. **Protocol refinement layer** (internal manager and process-group invariants
   that uphold the API contracts): ``T1``-``T6``.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from .trace import load_scheduler_trace


class SpecViolationError(AssertionError):
    """Raised when an execution trace violates a scheduler specification invariant."""


@dataclass(frozen=True)
class SpecViolation:
    """One invariant violation detected by ``SchedulerSpec``."""

    invariant: str
    index: int
    message: str
    record: dict[str, Any]


@dataclass
class NodeSlotState:
    """Caller-visible topology state of one cluster node slot."""

    node_rank: int
    ray_id: str
    alive: bool
    hw_ranks: list[int] = field(default_factory=list)


@dataclass
class LinkState:
    """Per-(worker, collective_group) link lifecycle state."""

    last_init_epoch: int | None = None
    aborted_pending_reset: bool = False


class SchedulerSpec:
    """Single-step executable specification for elastic scaling and fault tolerance.

    Each call to :meth:`step` dispatches one atomic action to its handler,
    checking single-state and single-transition safety predicates before
    advancing the abstract state:

    - **API contracts**:
      - ``SD-1`` / ``SD-3`` (``scale_down``): removed ranks never remain active
        at ``scale_down_end``, and ``scale_up`` / ``scale_down`` never overlap
        in flight on the same ``(group_name, rank)`` slot (``T5``).
      - ``SU-1`` / ``NT-2`` (``scale_up``): ``scale_up`` never targets a node
        slot marked ``alive=False``, and every rank added by ``scale_up`` is
        present in ``active_ranks`` on ``scale_up_end``.
      - ``FT-1`` / ``FT-3`` (collective abort & rebuild): per ``(worker, pg)``,
        an out-of-band abort completes ``pg_reset_complete`` before any
        subsequent ``pg_init_complete``, and every rebuild uses a strictly
        higher epoch (``T4``).
      - ``NT-1`` / ``NT-3`` (topology slot immutability): surviving nodes never
        shift ``node_rank`` or ``local_hardware_ranks``, dead node slots stay
        reserved, and hardware ranks never alias across nodes (``T6``).
    - **Protocol refinement invariants**:
      - ``T1`` (incarnation terminality): dead ``unique_id``s never revive and
        stale incarnations never overwrite active ``WorkerInfo``.
      - ``T2`` (command fencing & bounded wakeup): commands carrying
        ``target_unique_id`` never enqueue for dead/stale incarnations, and
        unregistering a target resolves all pending synchronous requests.
      - ``T3`` (collective epoch & port isolation): collective epochs are
        monotonic (strictly advancing on unregister/advance) and master ports
        are published only for the group's active epoch.
    """

    def __init__(self) -> None:
        """Initialize empty abstract API and protocol refinement state."""
        # API layer state
        self.nodes: dict[int, NodeSlotState] = {}
        self.scaling_down_slots: set[tuple[str, int]] = set()
        self.scaling_up_slots: set[tuple[str, int]] = set()
        self.links: dict[tuple[str, str], LinkState] = {}

        # Protocol refinement layer state
        self.wm_active_uid: dict[str, str] = {}
        self.wm_seen_uids: dict[str, set[str]] = {}
        self.wm_dead_uids: set[str] = set()

        self.cmd_active_uid: dict[str, str] = {}
        self.cmd_dead_uids: set[str] = set()
        self.cmd_pending_reqs: dict[str, set[str]] = {}

        self.coll_epoch: dict[str, int] = {}
        self.coll_port_by_epoch: dict[str, tuple[int, int]] = {}

        self.seen_ray_rank: dict[str, int] = {}
        self.seen_ray_hw: dict[str, list[int]] = {}
        self.seen_rank_hw: dict[int, list[int]] = {}
        self.seen_node_ranks: set[int] = set()

        self.violations: list[SpecViolation] = []
        self._event_count: int = 0
        self._consumed_lines: int = 0

    def _fail(
        self, invariant: str, idx: int, message: str, rec: dict[str, Any]
    ) -> None:
        self.violations.append(SpecViolation(invariant, idx, message, rec))

    # --- Protocol refinement actions: T1 (WorkerManager) ---

    def _on_worker_register(self, idx: int, rec: dict[str, Any]) -> None:
        addr = rec.get("addr")
        uid = rec.get("unique_id")
        if addr is None or uid is None:
            return
        if uid in self.wm_dead_uids:
            self._fail(
                "T1",
                idx,
                f"Dead incarnation {uid} re-registered at {addr}.",
                rec,
            )
        elif (
            uid in self.wm_seen_uids.get(addr, set())
            and self.wm_active_uid.get(addr) != uid
        ):
            self._fail(
                "T1",
                idx,
                f"Stale incarnation {uid} re-registered at {addr} "
                f"(active={self.wm_active_uid.get(addr)}).",
                rec,
            )
        self.wm_active_uid[addr] = uid
        self.wm_seen_uids.setdefault(addr, set()).add(uid)

    def _on_worker_update_accepted(self, idx: int, rec: dict[str, Any]) -> None:
        addr = rec.get("addr")
        uid = rec.get("unique_id")
        if addr is None or uid is None:
            return
        if uid in self.wm_dead_uids:
            self._fail(
                "T1",
                idx,
                f"Dead incarnation {uid} accepted update_worker_info at {addr}.",
                rec,
            )
        active = self.wm_active_uid.get(addr)
        if active is not None and active != uid:
            self._fail(
                "T1",
                idx,
                f"Stale incarnation {uid} overwrote active {active} at {addr}.",
                rec,
            )

    def _on_worker_unregister(self, idx: int, rec: dict[str, Any]) -> None:
        del idx
        addr = rec.get("addr")
        uid = rec.get("unique_id")
        if uid is None:
            return
        self.wm_dead_uids.add(uid)
        if addr is not None and self.wm_active_uid.get(addr) == uid:
            self.wm_active_uid.pop(addr, None)

    # --- Protocol refinement actions: T2 (CommandManager) ---

    def _on_cmd_register_worker(self, idx: int, rec: dict[str, Any]) -> None:
        addr = rec.get("addr")
        uid = rec.get("unique_id")
        if addr is None or uid is None:
            return
        if uid in self.cmd_dead_uids:
            self._fail(
                "T2",
                idx,
                f"CommandManager re-registered dead incarnation {uid} at {addr}.",
                rec,
            )
        self.cmd_active_uid[addr] = uid

    def _on_cmd_enqueued(self, idx: int, rec: dict[str, Any]) -> None:
        addr = rec.get("addr")
        req_id = rec.get("req_id")
        target_uid = rec.get("target_unique_id")
        no_return = rec.get("no_return", False)
        if addr is not None and target_uid is not None:
            if target_uid in self.cmd_dead_uids:
                self._fail(
                    "T2",
                    idx,
                    f"Command {req_id} enqueued for dead incarnation {target_uid} at {addr}.",
                    rec,
                )
            active = self.cmd_active_uid.get(addr)
            if active is not None and active != target_uid:
                self._fail(
                    "T2",
                    idx,
                    f"Command {req_id} enqueued for stale incarnation {target_uid} "
                    f"at {addr} (active={active}).",
                    rec,
                )
        if addr is not None and not no_return and req_id is not None:
            self.cmd_pending_reqs.setdefault(addr, set()).add(req_id)

    def _on_cmd_response(self, idx: int, rec: dict[str, Any]) -> None:
        del idx
        addr = rec.get("addr")
        req_id = rec.get("req_id")
        if addr is not None and req_id is not None:
            self.cmd_pending_reqs.get(addr, set()).discard(req_id)

    def _on_cmd_cleanup(self, idx: int, rec: dict[str, Any]) -> None:
        del idx
        req_id = rec.get("req_id")
        if req_id is None:
            return
        for addr in rec.get("addrs") or []:
            self.cmd_pending_reqs.get(addr, set()).discard(req_id)

    def _on_cmd_failed_on_unregister(self, idx: int, rec: dict[str, Any]) -> None:
        del idx
        addr = rec.get("addr")
        if addr is None:
            return
        pending = self.cmd_pending_reqs.get(addr, set())
        for req_id in rec.get("failed_req_ids") or []:
            pending.discard(req_id)

    def _on_cmd_unregister_worker(self, idx: int, rec: dict[str, Any]) -> None:
        addr = rec.get("addr")
        uid = rec.get("unique_id")
        if addr is None:
            return
        pending = self.cmd_pending_reqs.get(addr, set())
        for req_id in rec.get("failed_req_ids") or []:
            pending.discard(req_id)
        if pending:
            self._fail(
                "T2",
                idx,
                f"Unregistering {addr} left unresolved pending command requests: "
                f"{sorted(pending)}.",
                rec,
            )
        self.cmd_pending_reqs.pop(addr, None)
        if uid is not None:
            self.cmd_dead_uids.add(uid)
            if self.cmd_active_uid.get(addr) == uid:
                self.cmd_active_uid.pop(addr, None)

    # --- Protocol refinement actions: T3 (CollectiveManager) ---

    def _on_coll_group_register(self, idx: int, rec: dict[str, Any]) -> None:
        pg_name = rec.get("pg_name")
        epoch = rec.get("epoch")
        if pg_name is None or epoch is None:
            return
        prev = self.coll_epoch.get(pg_name)
        if prev is not None and epoch < prev:
            self._fail(
                "T3",
                idx,
                f"Collective group {pg_name} epoch regressed from {prev} to {epoch}.",
                rec,
            )
        if prev is not None and epoch != prev:
            self.coll_port_by_epoch.pop(pg_name, None)
        self.coll_epoch[pg_name] = epoch

    def _on_coll_epoch_strict_advance(self, idx: int, rec: dict[str, Any]) -> None:
        pg_name = rec.get("pg_name")
        new_epoch = rec.get("new_epoch")
        if pg_name is None or new_epoch is None:
            return
        prev = self.coll_epoch.get(pg_name)
        if prev is not None and new_epoch <= prev:
            self._fail(
                "T3",
                idx,
                f"Collective group {pg_name} failed to strictly advance epoch "
                f"(prev={prev}, new={new_epoch}).",
                rec,
            )
        self.coll_epoch[pg_name] = new_epoch
        self.coll_port_by_epoch.pop(pg_name, None)

    def _on_coll_port_set(self, idx: int, rec: dict[str, Any]) -> None:
        pg_name = rec.get("pg_name")
        epoch = rec.get("epoch")
        port = rec.get("port")
        if pg_name is None or epoch is None:
            return
        active_epoch = self.coll_epoch.get(pg_name, 0)
        if epoch != active_epoch:
            self._fail(
                "T3",
                idx,
                f"Master port set for {pg_name} at stale epoch {epoch} "
                f"(active={active_epoch}).",
                rec,
            )
        elif port is not None:
            self.coll_port_by_epoch[pg_name] = (epoch, port)

    # --- Protocol refinement actions: T4 / FT-1..FT-3 (CollectiveGroup) ---

    def _on_pg_oob_abort(self, idx: int, rec: dict[str, Any]) -> None:
        del idx
        key = (rec.get("worker_addr", ""), rec.get("pg_name", ""))
        link = self.links.setdefault(key, LinkState())
        link.aborted_pending_reset = True

    def _on_pg_reset_complete(self, idx: int, rec: dict[str, Any]) -> None:
        del idx
        key = (rec.get("worker_addr", ""), rec.get("pg_name", ""))
        link = self.links.setdefault(key, LinkState())
        link.aborted_pending_reset = False

    def _on_pg_init_complete(self, idx: int, rec: dict[str, Any]) -> None:
        key = (rec.get("worker_addr", ""), rec.get("pg_name", ""))
        epoch = rec.get("epoch")
        link = self.links.setdefault(key, LinkState())
        if link.aborted_pending_reset:
            self._fail(
                "T4",
                idx,
                f"Worker {key[0]} initialized PG {key[1]} before completing reset "
                f"after OOB abort.",
                rec,
            )
        if epoch is not None:
            if link.last_init_epoch is not None and epoch <= link.last_init_epoch:
                self._fail(
                    "T4",
                    idx,
                    f"Worker {key[0]} re-initialized PG {key[1]} without strictly "
                    f"advancing epoch (prev={link.last_init_epoch}, new={epoch}).",
                    rec,
                )
            link.last_init_epoch = epoch

    # --- API contract actions: SD-* / SU-* / T5 (WorkerGroup) ---

    def _on_scale_down_start(self, idx: int, rec: dict[str, Any]) -> None:
        group_name = rec.get("group_name")
        for rank in rec.get("ranks") or []:
            if (group_name, rank) in self.scaling_up_slots:
                self._fail(
                    "T5",
                    idx,
                    f"scale_down_start overlapped active scale_up for "
                    f"{group_name}:{rank}.",
                    rec,
                )
            self.scaling_down_slots.add((group_name, rank))

    def _on_scale_down_end(self, idx: int, rec: dict[str, Any]) -> None:
        group_name = rec.get("group_name")
        removed = list(rec.get("ranks") or [])
        remaining = rec.get("remaining_ranks")
        if remaining is not None:
            overlap = sorted(set(removed) & set(remaining))
            if overlap:
                self._fail(
                    "SD-1",
                    idx,
                    f"scale_down_end for {group_name} left removed ranks "
                    f"{overlap} in remaining_ranks={remaining}.",
                    rec,
                )
        for rank in removed:
            self.scaling_down_slots.discard((group_name, rank))

    def _on_scale_down_rollback(self, idx: int, rec: dict[str, Any]) -> None:
        del idx
        group_name = rec.get("group_name")
        for rank in rec.get("ranks") or []:
            self.scaling_down_slots.discard((group_name, rank))

    def _on_scale_up_start(self, idx: int, rec: dict[str, Any]) -> None:
        group_name = rec.get("group_name")
        for node_rank in rec.get("target_node_ranks") or []:
            node_state = self.nodes.get(node_rank)
            if node_state is not None and not node_state.alive:
                self._fail(
                    "SU-1",
                    idx,
                    f"scale_up_start for {group_name} targeted dead node {node_rank}.",
                    rec,
                )
        for rank in rec.get("ranks") or []:
            if (group_name, rank) in self.scaling_down_slots:
                self._fail(
                    "T5",
                    idx,
                    f"scale_up_start overlapped active scale_down for "
                    f"{group_name}:{rank}.",
                    rec,
                )
            self.scaling_up_slots.add((group_name, rank))

    def _on_scale_up_end(self, idx: int, rec: dict[str, Any]) -> None:
        group_name = rec.get("group_name")
        added = list(rec.get("ranks") or [])
        active_ranks = rec.get("active_ranks")
        if active_ranks is not None:
            missing = sorted(set(added) - set(active_ranks))
            if missing:
                self._fail(
                    "SU-1",
                    idx,
                    f"scale_up_end for {group_name} missing launched ranks "
                    f"{missing} from active_ranks={active_ranks}.",
                    rec,
                )
        for rank in added:
            self.scaling_up_slots.discard((group_name, rank))

    def _on_scale_up_rollback(self, idx: int, rec: dict[str, Any]) -> None:
        del idx
        group_name = rec.get("group_name")
        for rank in rec.get("ranks") or []:
            self.scaling_up_slots.discard((group_name, rank))

    # --- API contract actions: NT-* / T6 (NodeProbe) ---

    def _on_topology_snapshot(self, idx: int, rec: dict[str, Any]) -> None:
        nodes = rec.get("nodes") or []
        seen_hw_in_snapshot: dict[int, int] = {}
        snapshot_ranks: set[int] = set()
        for node in nodes:
            ray_id = node.get("ray_id")
            node_rank = node.get("node_rank")
            alive = bool(node.get("alive", True))
            hw_ranks = list(node.get("local_hardware_ranks") or [])
            if node_rank is None:
                continue
            snapshot_ranks.add(node_rank)
            for hw in hw_ranks:
                if hw in seen_hw_in_snapshot:
                    self._fail(
                        "T6",
                        idx,
                        f"Hardware rank {hw} aliased across node {seen_hw_in_snapshot[hw]} "
                        f"and node {node_rank}.",
                        rec,
                    )
                seen_hw_in_snapshot[hw] = node_rank
            if ray_id and alive:
                if (
                    ray_id in self.seen_ray_rank
                    and self.seen_ray_rank[ray_id] != node_rank
                ):
                    self._fail(
                        "T6",
                        idx,
                        f"Surviving node {ray_id} shifted node_rank from "
                        f"{self.seen_ray_rank[ray_id]} to {node_rank}.",
                        rec,
                    )
                if (
                    ray_id in self.seen_ray_hw
                    and hw_ranks
                    and self.seen_ray_hw[ray_id]
                    and self.seen_ray_hw[ray_id] != hw_ranks
                ):
                    self._fail(
                        "T6",
                        idx,
                        f"Surviving node {ray_id} shifted hardware ranks from "
                        f"{self.seen_ray_hw[ray_id]} to {hw_ranks}.",
                        rec,
                    )
                self.seen_ray_rank[ray_id] = node_rank
                if hw_ranks:
                    self.seen_ray_hw[ray_id] = hw_ranks
            if hw_ranks:
                if (
                    node_rank in self.seen_rank_hw
                    and self.seen_rank_hw[node_rank] != hw_ranks
                ):
                    self._fail(
                        "T6",
                        idx,
                        f"Node rank {node_rank} shifted hardware ranks from "
                        f"{self.seen_rank_hw[node_rank]} to {hw_ranks}.",
                        rec,
                    )
                self.seen_rank_hw[node_rank] = hw_ranks
            self.nodes[node_rank] = NodeSlotState(
                node_rank=node_rank,
                ray_id=str(ray_id or ""),
                alive=alive,
                hw_ranks=hw_ranks,
            )

        missing_ranks = self.seen_node_ranks - snapshot_ranks
        if missing_ranks and snapshot_ranks:
            self._fail(
                "T6",
                idx,
                f"Previously allocated node slots disappeared from topology snapshot: "
                f"{sorted(missing_ranks)}.",
                rec,
            )
        self.seen_node_ranks.update(snapshot_ranks)

    _EVENT_HANDLERS: dict[
        str, Callable[["SchedulerSpec", int, dict[str, Any]], None]
    ] = {
        "worker_register": _on_worker_register,
        "worker_update_accepted": _on_worker_update_accepted,
        "worker_unregister": _on_worker_unregister,
        "cmd_register_worker": _on_cmd_register_worker,
        "cmd_enqueued": _on_cmd_enqueued,
        "cmd_response": _on_cmd_response,
        "cmd_cleanup": _on_cmd_cleanup,
        "cmd_failed_on_unregister": _on_cmd_failed_on_unregister,
        "cmd_unregister_worker": _on_cmd_unregister_worker,
        "coll_group_register": _on_coll_group_register,
        "coll_group_unregister": _on_coll_epoch_strict_advance,
        "coll_epoch_advance": _on_coll_epoch_strict_advance,
        "coll_port_set": _on_coll_port_set,
        "pg_oob_abort": _on_pg_oob_abort,
        "pg_reset_complete": _on_pg_reset_complete,
        "pg_init_complete": _on_pg_init_complete,
        "scale_down_start": _on_scale_down_start,
        "scale_down_end": _on_scale_down_end,
        "scale_down_rollback": _on_scale_down_rollback,
        "scale_up_start": _on_scale_up_start,
        "scale_up_end": _on_scale_up_end,
        "scale_up_rollback": _on_scale_up_rollback,
        "topology_snapshot": _on_topology_snapshot,
    }

    def step(
        self, rec: dict[str, Any], index: int | None = None
    ) -> list[SpecViolation]:
        """Validate and apply one trace event to the specification state.

        Args:
            rec (dict[str, Any]): One structured action record.
            index (int | None): Optional 0-based trace index; defaults to the
                spec's internal monotonic event counter.

        Returns:
            list[SpecViolation]: Any violations triggered by this single step.
        """
        idx = self._event_count if index is None else index
        self._event_count += 1
        before = len(self.violations)
        handler = self._EVENT_HANDLERS.get(rec.get("event"))
        if handler is not None:
            handler(self, idx, rec)
        return self.violations[before:]

    def consume_trace_file(
        self, trace_path: str, *, raise_on_error: bool = True
    ) -> int:
        """Incrementally consume newly appended JSONL events from ``trace_path``.

        Args:
            trace_path (str): Path to the active JSONL trace file.
            raise_on_error (bool): Raise ``SpecViolationError`` on any new violation.

        Returns:
            int: Number of newly consumed events.
        """
        records = load_scheduler_trace(trace_path)
        new_records = records[self._consumed_lines :]
        self._consumed_lines = len(records)
        before = len(self.violations)
        for rec in new_records:
            self.step(rec)
        if raise_on_error and len(self.violations) > before:
            self.raise_if_violated()
        return len(new_records)

    def raise_if_violated(self) -> None:
        """Raise ``SpecViolationError`` if any invariant violation was recorded."""
        if not self.violations:
            return
        summary = "\n".join(
            f"  [{v.invariant}] event#{v.index}: {v.message}"
            for v in self.violations[:10]
        )
        raise SpecViolationError(
            f"Scheduler spec violated {len(self.violations)} invariant(s):\n{summary}"
        )


def validate_scheduler_trace(
    trace: str | Iterable[dict[str, Any]],
    *,
    raise_on_error: bool = True,
) -> list[SpecViolation]:
    """Validate a scheduler trace against ``SchedulerSpec``.

    Args:
        trace (str | Iterable[dict[str, Any]]): Path to a JSONL trace file or
            an iterable of already-loaded trace records.
        raise_on_error (bool): When True, raise ``SpecViolationError`` if any
            violation is found.

    Returns:
        list[SpecViolation]: Detected invariant violations (empty when valid).
    """
    records = load_scheduler_trace(trace) if isinstance(trace, str) else list(trace)
    spec = SchedulerSpec()
    for idx, rec in enumerate(records):
        spec.step(rec, index=idx)
    if raise_on_error:
        spec.raise_if_violated()
    return spec.violations
