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

from rlinf.scheduler.trace import load_scheduler_trace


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
    """Per-(worker, connection) link lifecycle state."""

    last_init_epoch: int | None = None
    aborted_pending_reset: bool = False


@dataclass
class AutoRecoveryCallState:
    """Per-call auto-recovery and replay lifecycle state (``AR-1``..``AR-5``)."""

    group_name: str
    target_ranks: set[int]
    max_restarts: int
    max_func_retries: int
    failover: bool = False
    on_error: str = ""
    restart_counts: dict[int, int] = field(default_factory=dict)
    func_retry_counts: dict[int, int] = field(default_factory=dict)
    active_replay_ranks: set[int] = field(default_factory=set)
    resolved_ranks: set[int] = field(default_factory=set)
    terminal_ranks: set[int] = field(default_factory=set)
    completed: bool = False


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
      - ``AR-1``..``AR-6`` (auto-recovery, concurrent replay & ownership):
        single-owner recovery per ``(group_name, rank)``, no recovery after
        shutdown, strict ``max_restarts`` / ``max_func_retries`` budget
        conservation, no duplicate replay or replay of resolved/terminal ranks,
        no leaked ``pending_recovery_ranks``, complete resolution of every
        target rank on ``ar_call_end(status="ok")`` for non-pruning calls, and
        mutual exclusion between in-flight auto-recovery and ``scale_down`` /
        ``scale_up`` on the same slot.
      - ``CO-1``..``CO-3`` (async queue replay & bilateral death handling):
        replayed async comm IDs stay strictly ordered and unsettled, async work
        is never silently dropped on reset/shutdown, and deferred death
        notifications flush cleanly when watchers return.
      - ``CH-1``..``CH-3`` (channel auto-recovery & ordered work chain):
        single-owner channel rank recovery with close exclusivity, strict FIFO
        settlement for ordered ``AsyncChannelWork`` per key without post-settle
        retries, and no recovered channel actor after ``ch_close``.
    - **Protocol refinement invariants**:
      - ``T1`` (incarnation terminality): dead ``unique_id``s never revive and
        stale incarnations never overwrite active ``WorkerInfo``.
      - ``T2`` (command fencing & bounded wakeup): commands carrying
        ``target_unique_id`` never enqueue for dead/stale incarnations, and
        unregistering a target resolves all pending synchronous requests.
      - ``T3`` (collective epoch & port isolation): collective epochs are
        monotonic (strictly advancing on unregister/advance) and master ports
        are published only for the group's active epoch.
      - ``GEN-1`` (monotonic slot generation): ``WorkerManager`` assigns
        strictly increasing integer generations per logical address, advances
        the fenced generation floor on unregister, and rejects stale-generation
        updates.
      - ``GEN-2`` (control-plane generation fencing): ``CommandManager``
        rejects out-of-order registrations below ``min_valid_generation`` and
        never enqueues commands targeting a fenced or superseded generation.
      - ``GEN-3`` (data-plane channel generation fencing): once a sender slot
        is fenced at ``min_valid_generation`` or observed at a higher
        generation, ``ChannelWorker`` never accepts a put from a lower
        generation.
    """

    def __init__(self) -> None:
        """Initialize empty abstract API and protocol refinement state."""
        # API layer state
        self.nodes: dict[int, NodeSlotState] = {}
        self.scaling_down_slots: set[tuple[str, int]] = set()
        self.scaling_up_slots: set[tuple[str, int]] = set()
        self.recovering_slots: set[tuple[str, int]] = set()
        self.recovery_rollback_slots: set[tuple[str, int]] = set()
        self.shutdown_groups: set[str] = set()
        self.ar_calls: dict[str, AutoRecoveryCallState] = {}
        self.links: dict[tuple[str, str], LinkState] = {}
        self.wq_inflight: dict[tuple[Any, str, str, str], set[int]] = {}
        self.wq_settled: dict[tuple[Any, str, str, str], set[int]] = {}
        self.wm_deferred_death_counts: dict[str, int] = {}
        self.ch_recovering_ranks: set[tuple[str, int]] = set()
        self.ch_closed_names: set[str] = set()
        self.ch_ordered_queues: dict[tuple[Any, str], list[str]] = {}
        self.ch_settled_works: set[tuple[Any, str]] = set()

        # Protocol refinement layer state
        self.wm_active_uid: dict[str, str] = {}
        self.wm_seen_uids: dict[str, set[str]] = {}
        self.wm_dead_uids: set[str] = set()
        self.wm_slot_gen: dict[str, int] = {}
        self.wm_min_valid_gen: dict[str, int] = {}

        self.cmd_active_uid: dict[str, str] = {}
        self.cmd_dead_uids: set[str] = set()
        self.cmd_active_gen: dict[str, int] = {}
        self.cmd_min_valid_gen: dict[str, int] = {}
        self.cmd_pending_reqs: dict[str, set[str]] = {}

        self.ch_min_valid_gen: dict[tuple[str, int, str], int] = {}

        self.coll_epoch: dict[str, int] = {}
        self.coll_registered: set[str] = set()
        self.coll_port_by_epoch: dict[str, tuple[int, int]] = {}
        self.cm_dead_uids: set[str] = set()
        self.pg_shut_down: set[tuple[Any, str, str]] = set()

        self.tr_initialized: set[tuple[Any, str]] = set()
        self.tr_aborted: set[tuple[Any, str]] = set()
        self.tr_shutdown: set[tuple[Any, str]] = set()

        self.http_open_conns: dict[tuple[Any, str], set[str]] = {}
        self.http_closed_conns: dict[tuple[Any, str], set[str]] = {}
        self.http_open_ws: dict[tuple[Any, str], set[str]] = {}
        self.http_closed_ws: dict[tuple[Any, str], set[str]] = {}
        self.http_closed_servers: set[tuple[Any, str]] = set()
        self.http_open_clients: set[tuple[Any, str]] = set()
        self.http_closed_clients: set[tuple[Any, str]] = set()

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
        gen = rec.get("generation")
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
        if isinstance(gen, int) and gen > 0:
            prev_gen = self.wm_slot_gen.get(addr, 0)
            min_gen = self.wm_min_valid_gen.get(addr, 0)
            if gen <= prev_gen or gen < min_gen:
                self._fail(
                    "GEN-1",
                    idx,
                    f"Worker {addr} registered non-monotonic generation {gen} "
                    f"(prev={prev_gen}, min_valid={min_gen}).",
                    rec,
                )
            self.wm_slot_gen[addr] = max(prev_gen, gen)
            self.wm_min_valid_gen[addr] = max(min_gen, gen)
        prev_active_uid = self.wm_active_uid.get(addr)
        if prev_active_uid is not None and prev_active_uid != uid:
            self.wm_dead_uids.add(prev_active_uid)
        self.wm_active_uid[addr] = uid
        self.wm_seen_uids.setdefault(addr, set()).add(uid)

    def _on_worker_update_accepted(self, idx: int, rec: dict[str, Any]) -> None:
        addr = rec.get("addr")
        uid = rec.get("unique_id")
        gen = rec.get("generation")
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
        if isinstance(gen, int) and gen > 0:
            min_gen = self.wm_min_valid_gen.get(addr, 0)
            active_gen = self.wm_slot_gen.get(addr)
            if gen < min_gen or (active_gen is not None and gen != active_gen):
                self._fail(
                    "GEN-1",
                    idx,
                    f"Stale generation {gen} accepted update_worker_info at {addr} "
                    f"(active={active_gen}, min_valid={min_gen}).",
                    rec,
                )

    def _on_worker_update_rejected(self, idx: int, rec: dict[str, Any]) -> None:
        addr = rec.get("addr")
        uid = rec.get("unique_id")
        gen = rec.get("generation")
        if addr is None:
            return
        active_uid = self.wm_active_uid.get(addr)
        active_gen = self.wm_slot_gen.get(addr)
        uid_matches = active_uid is not None and uid == active_uid
        gen_matches = (
            not isinstance(gen, int)
            or gen <= 0
            or active_gen is None
            or gen == active_gen
        )
        if uid_matches and gen_matches:
            self._fail(
                "T1",
                idx,
                f"WorkerManager falsely rejected update_worker_info for live "
                f"incarnation {uid} (gen={gen}) at {addr}.",
                rec,
            )

    def _on_worker_unregister(self, idx: int, rec: dict[str, Any]) -> None:
        del idx
        addr = rec.get("addr")
        uid = rec.get("unique_id")
        gen = rec.get("generation")
        if addr is not None:
            # A process that dies between pg_oob_abort and pg_reset_complete cannot
            # emit pg_reset_complete; clear its pending-reset flag so a replacement
            # incarnation initializing at a strictly higher epoch is not misflagged.
            for (w_addr, _pg_name), link in self.links.items():
                if w_addr == addr:
                    link.aborted_pending_reset = False
        if addr is not None and isinstance(gen, int) and gen > 0:
            self.wm_min_valid_gen[addr] = max(
                self.wm_min_valid_gen.get(addr, 0), gen + 1
            )
        if uid is None:
            return
        self.wm_dead_uids.add(uid)
        if addr is not None and self.wm_active_uid.get(addr) == uid:
            self.wm_active_uid.pop(addr, None)

    # --- Protocol refinement actions: T2 / GEN-2 (CommandManager) ---

    def _on_cmd_register_worker(self, idx: int, rec: dict[str, Any]) -> None:
        addr = rec.get("addr")
        uid = rec.get("unique_id")
        gen = rec.get("generation")
        if addr is None:
            return
        prev_uid = self.cmd_active_uid.get(addr)
        prev_gen = self.cmd_active_gen.get(addr)
        if isinstance(gen, int) and gen > 0:
            min_gen = self.cmd_min_valid_gen.get(addr, 0)
            if gen < min_gen or (
                prev_uid is not None
                and uid is not None
                and uid != prev_uid
                and prev_gen is not None
                and gen <= prev_gen
            ):
                self._fail(
                    "GEN-2",
                    idx,
                    f"CommandManager accepted out-of-order generation {gen} at {addr} "
                    f"(prev_gen={prev_gen}, min_valid={min_gen}).",
                    rec,
                )
            self.cmd_active_gen[addr] = max(self.cmd_active_gen.get(addr, 0), gen)
            self.cmd_min_valid_gen[addr] = max(min_gen, gen)
        superseded = (prev_uid is not None and uid is not None and uid != prev_uid) or (
            prev_gen is not None and isinstance(gen, int) and gen > 0 and gen > prev_gen
        )
        if superseded:
            pending = self.cmd_pending_reqs.get(addr, set())
            if pending:
                self._fail(
                    "T2",
                    idx,
                    f"CommandManager supersede of {addr} left unresolved pending "
                    f"command requests: {sorted(pending)}.",
                    rec,
                )
            self.cmd_pending_reqs.pop(addr, None)
            if prev_uid is not None and prev_uid != uid:
                self.cmd_dead_uids.add(prev_uid)
        if uid is None:
            return
        if uid in self.cmd_dead_uids:
            self._fail(
                "T2",
                idx,
                f"CommandManager re-registered dead incarnation {uid} at {addr}.",
                rec,
            )
        self.cmd_active_uid[addr] = uid

    def _on_cmd_register_rejected(self, idx: int, rec: dict[str, Any]) -> None:
        addr = rec.get("addr")
        gen = rec.get("generation")
        if addr is None or not isinstance(gen, int) or gen <= 0:
            return
        min_gen = self.cmd_min_valid_gen.get(addr, 0)
        if gen >= min_gen:
            self._fail(
                "GEN-2",
                idx,
                f"CommandManager falsely rejected valid registration gen={gen} "
                f"at {addr} (min_valid={min_gen}).",
                rec,
            )

    def _on_cmd_rejected(self, idx: int, rec: dict[str, Any]) -> None:
        addr = rec.get("addr")
        target_uid = rec.get("target_unique_id")
        target_gen = rec.get("target_generation")
        if addr is None:
            return
        active_uid = self.cmd_active_uid.get(addr)
        active_gen = self.cmd_active_gen.get(addr)
        min_gen = self.cmd_min_valid_gen.get(addr, 0)
        if active_uid is None:
            return
        uid_ok = target_uid is None or target_uid == active_uid
        gen_ok = target_gen is None or (
            isinstance(target_gen, int)
            and active_gen is not None
            and target_gen >= min_gen
            and target_gen == active_gen
        )
        if uid_ok and gen_ok:
            self._fail(
                "T2",
                idx,
                f"CommandManager falsely rejected command for live incarnation "
                f"{active_uid} (gen={active_gen}) at {addr}.",
                rec,
            )

    def _on_cmd_enqueued(self, idx: int, rec: dict[str, Any]) -> None:
        addr = rec.get("addr")
        req_id = rec.get("req_id")
        target_uid = rec.get("target_unique_id")
        target_gen = rec.get("target_generation")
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
            if active is None or active != target_uid:
                self._fail(
                    "T2",
                    idx,
                    f"Command {req_id} enqueued for stale or unregistered incarnation "
                    f"{target_uid} at {addr} (active={active}).",
                    rec,
                )
        if addr is not None and isinstance(target_gen, int):
            min_gen = self.cmd_min_valid_gen.get(addr, 0)
            active_gen = self.cmd_active_gen.get(addr)
            if target_gen < min_gen or active_gen is None or active_gen != target_gen:
                self._fail(
                    "GEN-2",
                    idx,
                    f"Command {req_id} enqueued for stale or unregistered generation "
                    f"{target_gen} at {addr} (active={active_gen}, min_valid={min_gen}).",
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
        gen = rec.get("generation")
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
        if isinstance(gen, int) and gen > 0:
            self.cmd_min_valid_gen[addr] = max(
                self.cmd_min_valid_gen.get(addr, 0), gen + 1
            )
            if self.cmd_active_gen.get(addr) == gen:
                self.cmd_active_gen.pop(addr, None)
        else:
            active_gen = self.cmd_active_gen.pop(addr, None)
            if active_gen is not None:
                self.cmd_min_valid_gen[addr] = max(
                    self.cmd_min_valid_gen.get(addr, 0), active_gen + 1
                )
        if uid is not None:
            self.cmd_dead_uids.add(uid)
            if self.cmd_active_uid.get(addr) == uid:
                self.cmd_active_uid.pop(addr, None)
        else:
            prev_uid = self.cmd_active_uid.pop(addr, None)
            if prev_uid is not None:
                self.cmd_dead_uids.add(prev_uid)

    # --- Protocol refinement actions: T3 (ConnectionManager) ---

    def _on_coll_dead_uid_recorded(self, idx: int, rec: dict[str, Any]) -> None:
        del idx
        dead_uid = rec.get("dead_unique_id")
        if dead_uid:
            self.cm_dead_uids.add(dead_uid)

    def _on_coll_group_register_rejected(self, idx: int, rec: dict[str, Any]) -> None:
        pg_name = rec.get("pg_name")
        dead_uid = rec.get("dead_unique_id")
        if not dead_uid:
            return
        if dead_uid not in self.cm_dead_uids and dead_uid not in self.wm_dead_uids:
            self._fail(
                "T3",
                idx,
                f"ConnectionManager falsely rejected group {pg_name} for live "
                f"incarnation {dead_uid}.",
                rec,
            )
        self.cm_dead_uids.add(dead_uid)

    def _on_coll_group_register(self, idx: int, rec: dict[str, Any]) -> None:
        pg_name = rec.get("pg_name")
        epoch = rec.get("epoch")
        if pg_name is None or epoch is None:
            return
        for member in rec.get("members") or []:
            if isinstance(member, (list, tuple)) and len(member) >= 2:
                m_uid = member[1]
            elif isinstance(member, dict):
                m_uid = member.get("unique_id")
            else:
                m_uid = None
            if m_uid is not None and m_uid in self.cm_dead_uids:
                self._fail(
                    "T3",
                    idx,
                    f"Collective group {pg_name} registered member {m_uid} already "
                    f"marked dead in ConnectionManager.",
                    rec,
                )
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
        self.coll_registered.add(pg_name)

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
        if rec.get("event") == "coll_group_unregister":
            self.coll_registered.discard(pg_name)

    def _on_coll_port_set(self, idx: int, rec: dict[str, Any]) -> None:
        pg_name = rec.get("pg_name")
        epoch = rec.get("epoch")
        port = rec.get("port")
        if pg_name is None or epoch is None:
            return
        active_epoch = self.coll_epoch.get(pg_name, 0)
        if pg_name not in self.coll_registered:
            self._fail(
                "T3",
                idx,
                f"Master port set for unregistered group {pg_name} at epoch {epoch}.",
                rec,
            )
        elif epoch != active_epoch:
            self._fail(
                "T3",
                idx,
                f"Master port set for {pg_name} at stale epoch {epoch} "
                f"(active={active_epoch}).",
                rec,
            )
        elif port is not None:
            self.coll_port_by_epoch[pg_name] = (epoch, port)

    def _on_coll_port_rejected(self, idx: int, rec: dict[str, Any]) -> None:
        pg_name = rec.get("pg_name")
        epoch = rec.get("epoch")
        if pg_name is None or epoch is None:
            return
        if pg_name in self.coll_registered and epoch == self.coll_epoch.get(pg_name):
            self._fail(
                "T3",
                idx,
                f"ConnectionManager falsely rejected master port for registered "
                f"group {pg_name} at active epoch {epoch}.",
                rec,
            )

    # --- Protocol refinement actions: T4 / FT-1..FT-3 (Connection) ---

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
        pid = rec.get("pid")
        worker_addr = rec.get("worker_addr", "")
        pg_name = rec.get("pg_name", "")
        if (pid, worker_addr, pg_name) in self.pg_shut_down:
            self._fail(
                "CO-2",
                idx,
                f"Worker {worker_addr} initialized PG {pg_name} after pg_shutdown_complete.",
                rec,
            )
        key = (worker_addr, pg_name)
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
            slot = (group_name, rank)
            if slot in self.scaling_up_slots:
                self._fail(
                    "T5",
                    idx,
                    f"scale_down_start overlapped active scale_up for "
                    f"{group_name}:{rank}.",
                    rec,
                )
            if slot in self.recovering_slots:
                if slot in self.recovery_rollback_slots:
                    self.recovery_rollback_slots.discard(slot)
                else:
                    self._fail(
                        "AR-6",
                        idx,
                        f"scale_down_start pruned recovering slot "
                        f"{group_name}:{rank} without a preceding scale_up_rollback.",
                        rec,
                    )
            self.scaling_down_slots.add(slot)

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
            slot = (group_name, rank)
            if slot in self.scaling_down_slots:
                self._fail(
                    "T5",
                    idx,
                    f"scale_up_start overlapped active scale_down for "
                    f"{group_name}:{rank}.",
                    rec,
                )
            if slot in self.recovering_slots:
                self._fail(
                    "AR-6",
                    idx,
                    f"scale_up_start claimed recovering slot {group_name}:{rank} "
                    f"while auto-recovery still owns it.",
                    rec,
                )
            self.scaling_up_slots.add(slot)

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
            slot = (group_name, rank)
            self.scaling_up_slots.discard(slot)
            if slot in self.recovering_slots:
                self.recovery_rollback_slots.add(slot)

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

    # --- Auto-recovery & concurrent replay actions: AR-1..AR-4 ---

    def _on_group_shutdown(self, idx: int, rec: dict[str, Any]) -> None:
        group_name = rec.get("group_name")
        if group_name is None:
            return
        self.shutdown_groups.add(group_name)
        pending = list(rec.get("pending_recovery_ranks") or [])
        if pending:
            self._fail(
                "AR-4",
                idx,
                f"Group {group_name} shut down with leaked pending_recovery_ranks={pending}.",
                rec,
            )
        active_rec = sorted(
            rank for g, rank in self.recovering_slots if g == group_name
        )
        if active_rec:
            self._fail(
                "AR-2",
                idx,
                f"Group {group_name} shut down with active recovering ranks={active_rec}.",
                rec,
            )
        active_scaling = sorted(
            rank
            for g, rank in (self.scaling_down_slots | self.scaling_up_slots)
            if g == group_name
        )
        if active_scaling:
            self._fail(
                "T5",
                idx,
                f"Group {group_name} shut down with active scaling ranks={active_scaling}.",
                rec,
            )

    def _on_ar_call_start(self, idx: int, rec: dict[str, Any]) -> None:
        del idx
        call_id = rec.get("call_id")
        group_name = rec.get("group_name")
        if call_id is None or group_name is None:
            return
        self.ar_calls[call_id] = AutoRecoveryCallState(
            group_name=group_name,
            target_ranks=set(rec.get("target_ranks") or []),
            max_restarts=int(rec.get("max_restarts", 0)),
            max_func_retries=int(rec.get("max_func_retries", 0)),
            failover=bool(rec.get("failover", False)),
            on_error=str(rec.get("on_error", "")),
        )

    def _on_ar_recovery_start(self, idx: int, rec: dict[str, Any]) -> None:
        group_name = rec.get("group_name")
        ranks = list(rec.get("ranks") or [])
        if group_name is None:
            return
        if group_name in self.shutdown_groups:
            self._fail(
                "AR-1",
                idx,
                f"Auto-recovery started for shut-down group {group_name} ranks={ranks}.",
                rec,
            )
        for rank in ranks:
            slot = (group_name, rank)
            if slot in self.recovering_slots:
                self._fail(
                    "AR-1",
                    idx,
                    f"Concurrent duplicate recovery started for {group_name}:{rank}.",
                    rec,
                )
            if slot in self.scaling_down_slots or slot in self.scaling_up_slots:
                self._fail(
                    "AR-6",
                    idx,
                    f"ar_recovery_start overlapped active scaling operation for "
                    f"{group_name}:{rank}.",
                    rec,
                )
            self.recovering_slots.add(slot)

    def _on_ar_recovery_end(self, idx: int, rec: dict[str, Any]) -> None:
        group_name = rec.get("group_name")
        ranks = list(rec.get("ranks") or [])
        recovered = set(rec.get("recovered_ranks") or [])
        pending = set(rec.get("pending_recovery_ranks") or [])
        if group_name is None:
            return
        leaked = sorted(recovered & pending)
        if leaked:
            self._fail(
                "AR-4",
                idx,
                f"Recovered ranks {leaked} remained in pending_recovery_ranks for {group_name}.",
                rec,
            )
        for rank in ranks:
            slot = (group_name, rank)
            self.recovering_slots.discard(slot)
            self.recovery_rollback_slots.discard(slot)

    def _on_ar_budget_spent(self, idx: int, rec: dict[str, Any]) -> None:
        call_id = rec.get("call_id")
        rank = rec.get("rank")
        restart_count = rec.get("restart_count")
        max_restarts = rec.get("max_restarts")
        if call_id is None or rank is None or restart_count is None:
            return
        call = self.ar_calls.get(call_id)
        if call is None:
            return
        if rank in call.resolved_ranks:
            self._fail(
                "AR-3",
                idx,
                f"Call {call_id} spent restart budget on already-resolved rank {rank}.",
                rec,
            )
        if rank in call.terminal_ranks:
            self._fail(
                "AR-3",
                idx,
                f"Call {call_id} spent restart budget on terminal rank {rank}.",
                rec,
            )
        prev = call.restart_counts.get(rank, 0)
        if restart_count <= prev:
            self._fail(
                "AR-2",
                idx,
                f"Call {call_id} rank {rank} restart_count failed to strictly increase "
                f"({prev} -> {restart_count}).",
                rec,
            )
        limit = call.max_restarts if max_restarts is None else int(max_restarts)
        if limit >= 0 and restart_count > limit:
            self._fail(
                "AR-2",
                idx,
                f"Call {call_id} rank {rank} exceeded max_restarts "
                f"({restart_count} > {limit}).",
                rec,
            )
        call.restart_counts[rank] = int(restart_count)

    def _on_ar_replay_scheduled(self, idx: int, rec: dict[str, Any]) -> None:
        call_id = rec.get("call_id")
        rank = rec.get("rank")
        retry_count = rec.get("func_retry_count")
        max_retries = rec.get("max_func_retries")
        if call_id is None or rank is None or retry_count is None:
            return
        call = self.ar_calls.get(call_id)
        if call is None:
            return
        if rank in call.resolved_ranks:
            self._fail(
                "AR-3",
                idx,
                f"Call {call_id} scheduled replay on already-resolved rank {rank}.",
                rec,
            )
        if rank in call.terminal_ranks:
            self._fail(
                "AR-3",
                idx,
                f"Call {call_id} scheduled replay on terminal rank {rank}.",
                rec,
            )
        if rank in call.active_replay_ranks:
            self._fail(
                "AR-3",
                idx,
                f"Call {call_id} scheduled duplicate concurrent replay on rank {rank}.",
                rec,
            )
        prev = call.func_retry_counts.get(rank, 0)
        if retry_count <= prev:
            self._fail(
                "AR-2",
                idx,
                f"Call {call_id} rank {rank} func_retry_count failed to strictly increase "
                f"({prev} -> {retry_count}).",
                rec,
            )
        limit = call.max_func_retries if max_retries is None else int(max_retries)
        if limit >= 0 and retry_count > limit:
            self._fail(
                "AR-2",
                idx,
                f"Call {call_id} rank {rank} exceeded max_func_retries "
                f"({retry_count} > {limit}).",
                rec,
            )
        call.func_retry_counts[rank] = int(retry_count)
        call.active_replay_ranks.add(rank)

    def _on_ar_replay_failed(self, idx: int, rec: dict[str, Any]) -> None:
        del idx
        call_id = rec.get("call_id")
        rank = rec.get("rank")
        if call_id is None or rank is None:
            return
        call = self.ar_calls.get(call_id)
        if call is not None:
            call.active_replay_ranks.discard(rank)

    def _on_ar_rank_resolved(self, idx: int, rec: dict[str, Any]) -> None:
        call_id = rec.get("call_id")
        rank = rec.get("rank")
        if call_id is None or rank is None:
            return
        call = self.ar_calls.get(call_id)
        if call is None:
            return
        if rank in call.terminal_ranks:
            self._fail(
                "AR-3",
                idx,
                f"Call {call_id} resolved rank {rank} after it was marked terminal.",
                rec,
            )
        call.active_replay_ranks.discard(rank)
        call.resolved_ranks.add(rank)

    def _on_ar_rank_terminal(self, idx: int, rec: dict[str, Any]) -> None:
        call_id = rec.get("call_id")
        rank = rec.get("rank")
        if call_id is None or rank is None:
            return
        call = self.ar_calls.get(call_id)
        if call is None:
            return
        if rank in call.resolved_ranks:
            self._fail(
                "AR-3",
                idx,
                f"Call {call_id} marked already-resolved rank {rank} terminal.",
                rec,
            )
        call.active_replay_ranks.discard(rank)
        call.terminal_ranks.add(rank)

    def _on_ar_call_end(self, idx: int, rec: dict[str, Any]) -> None:
        call_id = rec.get("call_id")
        if call_id is None:
            return
        call = self.ar_calls.get(call_id)
        if call is None:
            return
        status = rec.get("status")
        recovery_enabled = call.max_restarts != 0 and call.max_func_retries != 0
        if status == "ok":
            must_resolve_all = (
                recovery_enabled or call.failover or call.on_error == "raise"
            )
            if must_resolve_all:
                missing = sorted(call.target_ranks - call.resolved_ranks)
                if missing:
                    self._fail(
                        "AR-5",
                        idx,
                        f"Call {call_id} ended status='ok' with unresolved target "
                        f"ranks {missing} (target={sorted(call.target_ranks)}, "
                        f"resolved={sorted(call.resolved_ranks)}).",
                        rec,
                    )
        elif status == "failed":
            if call.on_error == "prune" and not recovery_enabled and not call.failover:
                self._fail(
                    "AR-5",
                    idx,
                    f"Pruning call {call_id} (on_error='prune', recovery disabled) "
                    f"unexpectedly ended with status='failed'.",
                    rec,
                )
        call.completed = True

    # --- Async queue replay & bilateral death actions: CO-1..CO-3 ---

    @staticmethod
    def _trace_proc_id(rec: dict[str, Any]) -> Any:
        """Identify the emitting process incarnation, distinguishing hosts with identical PIDs."""
        return rec.get("proc_id", rec.get("pid"))

    def _on_wq_enqueue(self, idx: int, rec: dict[str, Any]) -> None:
        pid = self._trace_proc_id(rec)
        worker_addr = rec.get("worker_addr", "")
        pg_name = rec.get("pg_name", "")
        direction = rec.get("direction", "")
        comm_id = rec.get("comm_id")
        if comm_id is None:
            return
        if (pid, worker_addr, pg_name) in self.pg_shut_down:
            self._fail(
                "CO-2",
                idx,
                f"Enqueued async work {direction}:{comm_id} on {worker_addr}/{pg_name} after pg_shutdown_complete.",
                rec,
            )
        cid = int(comm_id)
        key = (pid, worker_addr, pg_name, direction)
        inflight = self.wq_inflight.setdefault(key, set())
        settled = self.wq_settled.setdefault(key, set())
        if cid in settled:
            self._fail(
                "CO-1",
                idx,
                f"Re-enqueued already-settled async work {direction}:{cid} on {worker_addr}/{pg_name}.",
                rec,
            )
        if cid in inflight:
            self._fail(
                "CO-1",
                idx,
                f"Duplicate active enqueue for async work {direction}:{cid} on {worker_addr}/{pg_name}.",
                rec,
            )
        inflight.add(cid)

    def _on_wq_requeue(self, idx: int, rec: dict[str, Any]) -> None:
        pid = self._trace_proc_id(rec)
        worker_addr = rec.get("worker_addr", "")
        pg_name = rec.get("pg_name", "")
        direction = rec.get("direction", "")
        comm_ids = [int(c) for c in (rec.get("comm_ids") or [])]
        if not comm_ids:
            return
        if (pid, worker_addr, pg_name) in self.pg_shut_down:
            self._fail(
                "CO-2",
                idx,
                f"Requeued async work {direction}:{comm_ids} on {worker_addr}/{pg_name} after pg_shutdown_complete.",
                rec,
            )
        if comm_ids != sorted(set(comm_ids)):
            self._fail(
                "CO-1",
                idx,
                f"Requeued async work IDs out of order or duplicated on "
                f"{worker_addr}/{pg_name}/{direction}: {comm_ids}.",
                rec,
            )
        key = (pid, worker_addr, pg_name, direction)
        inflight = self.wq_inflight.setdefault(key, set())
        settled = self.wq_settled.setdefault(key, set())
        for cid in comm_ids:
            if cid in settled:
                self._fail(
                    "CO-1",
                    idx,
                    f"Requeued already-settled async work {direction}:{cid} on {worker_addr}/{pg_name}.",
                    rec,
                )
            elif cid not in inflight:
                self._fail(
                    "CO-1",
                    idx,
                    f"Requeued unknown async work {direction}:{cid} on {worker_addr}/{pg_name}.",
                    rec,
                )

    def _on_wq_settle(self, idx: int, rec: dict[str, Any]) -> None:
        pid = self._trace_proc_id(rec)
        worker_addr = rec.get("worker_addr", "")
        pg_name = rec.get("pg_name", "")
        direction = rec.get("direction", "")
        comm_id = rec.get("comm_id")
        if comm_id is None:
            return
        cid = int(comm_id)
        key = (pid, worker_addr, pg_name, direction)
        inflight = self.wq_inflight.setdefault(key, set())
        settled = self.wq_settled.setdefault(key, set())
        if cid in settled:
            self._fail(
                "CO-2",
                idx,
                f"Async work {direction}:{cid} settled twice on {worker_addr}/{pg_name}.",
                rec,
            )
        elif cid not in inflight:
            self._fail(
                "CO-2",
                idx,
                f"Settled un-enqueued async work {direction}:{cid} on {worker_addr}/{pg_name}.",
                rec,
            )
        if rec.get("status") == "ok":
            earlier = sorted(other for other in inflight if other < cid)
            if earlier:
                self._fail(
                    "CO-1",
                    idx,
                    f"Async work {direction}:{cid} completed before earlier in-flight "
                    f"work(s) {earlier} on {worker_addr}/{pg_name}.",
                    rec,
                )
        inflight.discard(cid)
        settled.add(cid)

    def _on_pg_shutdown_complete(self, idx: int, rec: dict[str, Any]) -> None:
        pid = self._trace_proc_id(rec)
        worker_addr = rec.get("worker_addr", "")
        pg_name = rec.get("pg_name", "")
        self.pg_shut_down.add((pid, worker_addr, pg_name))
        for (rec_pid, w_addr, pg, direction), inflight in list(
            self.wq_inflight.items()
        ):
            if rec_pid == pid and w_addr == worker_addr and pg == pg_name and inflight:
                self._fail(
                    "CO-2",
                    idx,
                    f"PG shutdown on {worker_addr}/{pg_name} left unsettled async "
                    f"{direction} work(s): {sorted(inflight)}.",
                    rec,
                )

    def _on_wm_death_notify_deferred(self, idx: int, rec: dict[str, Any]) -> None:
        del idx
        watcher = rec.get("watcher_addr")
        if watcher is None:
            return
        self.wm_deferred_death_counts[watcher] = (
            self.wm_deferred_death_counts.get(watcher, 0) + 1
        )

    def _on_wm_death_notify_flushed(self, idx: int, rec: dict[str, Any]) -> None:
        watcher = rec.get("watcher_addr")
        count = int(rec.get("count", 0))
        if watcher is None:
            return
        pending = self.wm_deferred_death_counts.get(watcher, 0)
        if count > pending:
            self._fail(
                "CO-3",
                idx,
                f"Flushed {count} death notifications for {watcher}, exceeding deferred count {pending}.",
                rec,
            )
        self.wm_deferred_death_counts[watcher] = max(0, pending - count)

    # --- Channel auto-recovery & ordered work actions: CH-1..CH-3 ---

    def _on_ch_recovery_start(self, idx: int, rec: dict[str, Any]) -> None:
        ch_name = rec.get("channel_name")
        rank = rec.get("rank")
        if ch_name is None or rank is None:
            return
        if ch_name in self.ch_closed_names:
            self._fail(
                "CH-1",
                idx,
                f"Channel {ch_name} started recovery for rank {rank} after close.",
                rec,
            )
        slot = (ch_name, int(rank))
        if slot in self.ch_recovering_ranks:
            self._fail(
                "CH-1",
                idx,
                f"Concurrent duplicate channel recovery started for {ch_name}:{rank}.",
                rec,
            )
        self.ch_recovering_ranks.add(slot)

    def _on_ch_recovery_end(self, idx: int, rec: dict[str, Any]) -> None:
        ch_name = rec.get("channel_name")
        rank = rec.get("rank")
        recovered = bool(rec.get("recovered", False))
        if ch_name is None or rank is None:
            return
        if recovered and ch_name in self.ch_closed_names:
            self._fail(
                "CH-3",
                idx,
                f"Channel {ch_name} recovered rank {rank} after close (zombie actor).",
                rec,
            )
        self.ch_recovering_ranks.discard((ch_name, int(rank)))

    def _on_ch_close(self, idx: int, rec: dict[str, Any]) -> None:
        ch_name = rec.get("channel_name")
        if ch_name is None:
            return
        reported = list(rec.get("recovering_ranks") or [])
        tracked = sorted(
            rank for name, rank in self.ch_recovering_ranks if name == ch_name
        )
        active = sorted(set(reported) | set(tracked))
        if active:
            self._fail(
                "CH-1",
                idx,
                f"Channel {ch_name} closed while ranks {active} were still recovering.",
                rec,
            )
        self.ch_closed_names.add(ch_name)

    def _on_ch_work_enqueue(self, idx: int, rec: dict[str, Any]) -> None:
        del idx
        pid = self._trace_proc_id(rec)
        key = rec.get("channel_key")
        work_id = rec.get("work_id")
        ordered = bool(rec.get("ordered", False))
        if key is None or work_id is None:
            return
        if ordered:
            self.ch_ordered_queues.setdefault((pid, key), []).append(work_id)

    def _on_ch_work_retry(self, idx: int, rec: dict[str, Any]) -> None:
        pid = self._trace_proc_id(rec)
        work_id = rec.get("work_id")
        if work_id is None:
            return
        if (pid, work_id) in self.ch_settled_works:
            self._fail(
                "CH-2",
                idx,
                f"Channel work {work_id} retried after already settling.",
                rec,
            )

    def _on_ch_work_settle(self, idx: int, rec: dict[str, Any]) -> None:
        pid = self._trace_proc_id(rec)
        key = rec.get("channel_key")
        work_id = rec.get("work_id")
        ordered = bool(rec.get("ordered", False))
        if work_id is None:
            return
        if (pid, work_id) in self.ch_settled_works:
            self._fail(
                "CH-2",
                idx,
                f"Channel work {work_id} settled twice.",
                rec,
            )
        if ordered and key is not None:
            queue = self.ch_ordered_queues.get((pid, key), [])
            if queue and queue[0] != work_id:
                self._fail(
                    "CH-2",
                    idx,
                    f"Ordered channel work {work_id} on {key} settled out of FIFO order "
                    f"(expected head {queue[0]}).",
                    rec,
                )
            if work_id in queue:
                queue.remove(work_id)
        self.ch_settled_works.add((pid, work_id))

    # --- Data-plane generation fencing actions: GEN-3 (ChannelWorker) ---

    def _on_ch_sender_fenced(self, idx: int, rec: dict[str, Any]) -> None:
        channel_name = rec.get("channel_name")
        sender_addr = rec.get("sender_addr")
        new_min = rec.get("min_valid_generation")
        if channel_name is None or sender_addr is None or not isinstance(new_min, int):
            return
        key = (channel_name, rec.get("channel_rank", 0), sender_addr)
        prev = self.ch_min_valid_gen.get(key, 0)
        if new_min < prev:
            self._fail(
                "GEN-3",
                idx,
                f"Channel {channel_name} sender fence regressed for {sender_addr} "
                f"(prev={prev}, new={new_min}).",
                rec,
            )
        self.ch_min_valid_gen[key] = max(prev, new_min)

    def _on_ch_put_accepted(self, idx: int, rec: dict[str, Any]) -> None:
        channel_name = rec.get("channel_name")
        sender_addr = rec.get("sender_addr")
        gen = rec.get("sender_generation")
        if channel_name is None or sender_addr is None or not isinstance(gen, int):
            return
        key = (channel_name, rec.get("channel_rank", 0), sender_addr)
        min_valid = self.ch_min_valid_gen.get(key, 0)
        if gen < min_valid:
            self._fail(
                "GEN-3",
                idx,
                f"Channel {channel_name} accepted fenced put from {sender_addr} "
                f"(gen={gen} < min_valid={min_valid}).",
                rec,
            )
        else:
            self.ch_min_valid_gen[key] = max(min_valid, gen)

    def _on_ch_put_fenced(self, idx: int, rec: dict[str, Any]) -> None:
        channel_name = rec.get("channel_name")
        sender_addr = rec.get("sender_addr")
        gen = rec.get("sender_generation")
        min_valid = rec.get("min_valid_generation")
        if (
            channel_name is None
            or sender_addr is None
            or not isinstance(gen, int)
            or not isinstance(min_valid, int)
        ):
            return
        key = (channel_name, rec.get("channel_rank"), sender_addr)
        tracked_min = self.ch_min_valid_gen.get(key, 0)
        if gen >= min_valid or gen >= tracked_min or min_valid > tracked_min:
            self._fail(
                "GEN-3",
                idx,
                f"Channel {channel_name} rejected non-stale or unfenced put from "
                f"{sender_addr} (gen={gen}, reported_min={min_valid}, tracked_min={tracked_min}).",
                rec,
            )

    # --- Transport & HTTP gateway invariants: TR-1, HTTP-1 ---

    def _on_tr_init(self, idx: int, rec: dict[str, Any]) -> None:
        tid = rec.get("transport_id")
        if tid is None:
            return
        key = (rec.get("pid"), tid)
        if key in self.tr_aborted or key in self.tr_shutdown:
            self._fail(
                "TR-1",
                idx,
                f"Transport {tid} completed init after abort or shutdown.",
                rec,
            )
        elif key in self.tr_initialized:
            self._fail(
                "TR-1",
                idx,
                f"Transport {tid} initialized more than once.",
                rec,
            )
        self.tr_initialized.add(key)

    def _on_tr_abort(self, idx: int, rec: dict[str, Any]) -> None:
        del idx
        tid = rec.get("transport_id")
        if tid is not None:
            self.tr_aborted.add((rec.get("pid"), tid))

    def _on_tr_shutdown(self, idx: int, rec: dict[str, Any]) -> None:
        del idx
        tid = rec.get("transport_id")
        if tid is not None:
            key = (rec.get("pid"), tid)
            self.tr_aborted.add(key)
            self.tr_shutdown.add(key)

    def _on_http_conn_open(self, idx: int, rec: dict[str, Any]) -> None:
        sid = rec.get("server_id")
        cid = rec.get("conn_id")
        if sid is None or cid is None:
            return
        key = (rec.get("pid"), sid)
        if key in self.http_closed_servers:
            self._fail(
                "HTTP-1",
                idx,
                f"HTTPServer {sid} opened connection {cid} after http_server_close.",
                rec,
            )
        open_set = self.http_open_conns.setdefault(key, set())
        closed_set = self.http_closed_conns.setdefault(key, set())
        if cid in open_set or cid in closed_set:
            self._fail(
                "HTTP-1",
                idx,
                f"HTTPServer {sid} reused or duplicated connection id {cid}.",
                rec,
            )
        open_set.add(cid)

    def _on_http_conn_close(self, idx: int, rec: dict[str, Any]) -> None:
        sid = rec.get("server_id")
        cid = rec.get("conn_id")
        if sid is None or cid is None:
            return
        key = (rec.get("pid"), sid)
        open_set = self.http_open_conns.setdefault(key, set())
        closed_set = self.http_closed_conns.setdefault(key, set())
        if cid not in open_set:
            self._fail(
                "HTTP-1",
                idx,
                f"HTTPServer {sid} closed unknown or already-closed connection {cid}.",
                rec,
            )
        open_set.discard(cid)
        closed_set.add(cid)

    def _on_http_ws_open(self, idx: int, rec: dict[str, Any]) -> None:
        sid = rec.get("server_id")
        ws_id = rec.get("ws_id")
        if sid is None or ws_id is None:
            return
        key = (rec.get("pid"), sid)
        if key in self.http_closed_servers:
            self._fail(
                "HTTP-1",
                idx,
                f"HTTPServer {sid} opened WebSocket {ws_id} after http_server_close.",
                rec,
            )
        open_set = self.http_open_ws.setdefault(key, set())
        closed_set = self.http_closed_ws.setdefault(key, set())
        if ws_id in open_set or ws_id in closed_set:
            self._fail(
                "HTTP-1",
                idx,
                f"HTTPServer {sid} reused or duplicated WebSocket id {ws_id}.",
                rec,
            )
        open_set.add(ws_id)

    def _on_http_ws_close(self, idx: int, rec: dict[str, Any]) -> None:
        sid = rec.get("server_id")
        ws_id = rec.get("ws_id")
        if sid is None or ws_id is None:
            return
        key = (rec.get("pid"), sid)
        open_set = self.http_open_ws.setdefault(key, set())
        closed_set = self.http_closed_ws.setdefault(key, set())
        if ws_id not in open_set:
            self._fail(
                "HTTP-1",
                idx,
                f"HTTPServer {sid} closed unknown or already-closed WebSocket {ws_id}.",
                rec,
            )
        open_set.discard(ws_id)
        closed_set.add(ws_id)

    def _on_http_client_open(self, idx: int, rec: dict[str, Any]) -> None:
        cid = rec.get("client_id")
        if cid is None:
            return
        key = (rec.get("pid"), cid)
        if key in self.http_open_clients or key in self.http_closed_clients:
            self._fail(
                "HTTP-1",
                idx,
                f"HTTPClient {cid} opened more than once.",
                rec,
            )
        self.http_open_clients.add(key)

    def _on_http_client_close(self, idx: int, rec: dict[str, Any]) -> None:
        cid = rec.get("client_id")
        if cid is None:
            return
        key = (rec.get("pid"), cid)
        if key not in self.http_open_clients:
            self._fail(
                "HTTP-1",
                idx,
                f"HTTPClient {cid} closed without matching open or closed twice.",
                rec,
            )
        self.http_open_clients.discard(key)
        self.http_closed_clients.add(key)

    def _on_http_server_close(self, idx: int, rec: dict[str, Any]) -> None:
        sid = rec.get("server_id")
        if sid is None:
            return
        key = (rec.get("pid"), sid)
        leaked = sorted(self.http_open_conns.get(key, set()))
        if leaked:
            self._fail(
                "HTTP-1",
                idx,
                f"HTTPServer {sid} closed with leaked active connection(s): {leaked}.",
                rec,
            )
        leaked_ws = sorted(self.http_open_ws.get(key, set()))
        if leaked_ws:
            self._fail(
                "HTTP-1",
                idx,
                f"HTTPServer {sid} closed with leaked active WebSocket(s): {leaked_ws}.",
                rec,
            )
        self.http_closed_servers.add(key)

    _EVENT_HANDLERS: dict[
        str, Callable[["SchedulerSpec", int, dict[str, Any]], None]
    ] = {
        "worker_register": _on_worker_register,
        "worker_update_accepted": _on_worker_update_accepted,
        "worker_update_rejected": _on_worker_update_rejected,
        "worker_unregister": _on_worker_unregister,
        "cmd_register_worker": _on_cmd_register_worker,
        "cmd_register_rejected": _on_cmd_register_rejected,
        "cmd_enqueued": _on_cmd_enqueued,
        "cmd_rejected": _on_cmd_rejected,
        "cmd_response": _on_cmd_response,
        "cmd_cleanup": _on_cmd_cleanup,
        "cmd_failed_on_unregister": _on_cmd_failed_on_unregister,
        "cmd_unregister_worker": _on_cmd_unregister_worker,
        "coll_group_register": _on_coll_group_register,
        "coll_group_register_rejected": _on_coll_group_register_rejected,
        "coll_dead_uid_recorded": _on_coll_dead_uid_recorded,
        "coll_group_unregister": _on_coll_epoch_strict_advance,
        "coll_epoch_advance": _on_coll_epoch_strict_advance,
        "coll_port_set": _on_coll_port_set,
        "coll_port_rejected": _on_coll_port_rejected,
        "pg_oob_abort": _on_pg_oob_abort,
        "pg_reset_complete": _on_pg_reset_complete,
        "pg_init_complete": _on_pg_init_complete,
        "pg_shutdown_complete": _on_pg_shutdown_complete,
        "tr_init": _on_tr_init,
        "tr_abort": _on_tr_abort,
        "tr_shutdown": _on_tr_shutdown,
        "http_conn_open": _on_http_conn_open,
        "http_conn_close": _on_http_conn_close,
        "http_ws_open": _on_http_ws_open,
        "http_ws_close": _on_http_ws_close,
        "http_client_open": _on_http_client_open,
        "http_client_close": _on_http_client_close,
        "http_server_close": _on_http_server_close,
        "scale_down_start": _on_scale_down_start,
        "scale_down_end": _on_scale_down_end,
        "scale_down_rollback": _on_scale_down_rollback,
        "scale_up_start": _on_scale_up_start,
        "scale_up_end": _on_scale_up_end,
        "scale_up_rollback": _on_scale_up_rollback,
        "group_shutdown": _on_group_shutdown,
        "ar_call_start": _on_ar_call_start,
        "ar_recovery_start": _on_ar_recovery_start,
        "ar_recovery_end": _on_ar_recovery_end,
        "ar_budget_spent": _on_ar_budget_spent,
        "ar_replay_scheduled": _on_ar_replay_scheduled,
        "ar_replay_failed": _on_ar_replay_failed,
        "ar_rank_resolved": _on_ar_rank_resolved,
        "ar_rank_terminal": _on_ar_rank_terminal,
        "ar_call_end": _on_ar_call_end,
        "wq_enqueue": _on_wq_enqueue,
        "wq_requeue": _on_wq_requeue,
        "wq_settle": _on_wq_settle,
        "wm_death_notify_deferred": _on_wm_death_notify_deferred,
        "wm_death_notify_flushed": _on_wm_death_notify_flushed,
        "ch_recovery_start": _on_ch_recovery_start,
        "ch_recovery_end": _on_ch_recovery_end,
        "ch_close": _on_ch_close,
        "ch_work_enqueue": _on_ch_work_enqueue,
        "ch_work_retry": _on_ch_work_retry,
        "ch_work_settle": _on_ch_work_settle,
        "ch_sender_fenced": _on_ch_sender_fenced,
        "ch_put_accepted": _on_ch_put_accepted,
        "ch_put_fenced": _on_ch_put_fenced,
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

    def assert_shutdown_quiescent(self, *, check_all_closed: bool = False) -> None:
        """Assert that shut-down groups, channels, PGs, and HTTP servers have no leaks."""
        dangling = [
            (call_id, call.group_name)
            for call_id, call in self.ar_calls.items()
            if call.group_name in self.shutdown_groups and not call.completed
        ]
        if dangling:
            raise SpecViolationError(
                f"Scheduler spec quiescence violated: {len(dangling)} call(s) "
                f"never terminated after group_shutdown: {dangling[:5]}"
            )
        dangling_recovery = [
            slot for slot in self.recovering_slots if slot[0] in self.shutdown_groups
        ]
        if dangling_recovery:
            raise SpecViolationError(
                f"Scheduler spec quiescence violated: recovering slot(s) left active "
                f"after group_shutdown: {dangling_recovery[:5]}"
            )
        dangling_scaling = [
            slot
            for slot in (self.scaling_down_slots | self.scaling_up_slots)
            if slot[0] in self.shutdown_groups
        ]
        if dangling_scaling:
            raise SpecViolationError(
                f"Scheduler spec quiescence violated: scaling slot(s) left active "
                f"after group_shutdown: {dangling_scaling[:5]}"
            )
        dangling_wq = [
            (k, sorted(v))
            for k, v in self.wq_inflight.items()
            if v and (k[0], k[1], k[2]) in self.pg_shut_down
        ]
        if dangling_wq:
            raise SpecViolationError(
                f"Scheduler spec quiescence violated: inflight async work(s) left "
                f"after pg_shutdown_complete: {dangling_wq[:5]}"
            )
        dangling_ch_rec = [
            slot for slot in self.ch_recovering_ranks if slot[0] in self.ch_closed_names
        ]
        if dangling_ch_rec:
            raise SpecViolationError(
                f"Scheduler spec quiescence violated: channel recovery slot(s) left "
                f"active after ch_close: {dangling_ch_rec[:5]}"
            )
        leaked_http = {
            sid: sorted(conns)
            for sid, conns in self.http_open_conns.items()
            if sid in self.http_closed_servers and conns
        }
        if leaked_http:
            raise SpecViolationError(
                f"Scheduler spec quiescence violated: open HTTP connection(s) left "
                f"after http_server_close: {leaked_http}"
            )
        leaked_ws = {
            sid: sorted(wss)
            for sid, wss in self.http_open_ws.items()
            if sid in self.http_closed_servers and wss
        }
        if leaked_ws:
            raise SpecViolationError(
                f"Scheduler spec quiescence violated: open WebSocket(s) left "
                f"after http_server_close: {leaked_ws}"
            )
        if check_all_closed:
            leaked_tr = sorted(self.tr_initialized - self.tr_shutdown)
            if leaked_tr:
                raise SpecViolationError(
                    f"Scheduler spec quiescence violated: transport(s) never shut down: "
                    f"{leaked_tr[:5]}"
                )
            if self.http_open_clients:
                raise SpecViolationError(
                    f"Scheduler spec quiescence violated: HTTPClient(s) never closed: "
                    f"{sorted(self.http_open_clients)[:5]}"
                )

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
    check_quiescence: bool = True,
) -> list[SpecViolation]:
    """Validate a scheduler trace against ``SchedulerSpec``.

    Args:
        trace (str | Iterable[dict[str, Any]]): Path to a JSONL trace file or
            an iterable of already-loaded trace records.
        raise_on_error (bool): When True, raise ``SpecViolationError`` if any
            violation is found.
        check_quiescence (bool): When True and ``raise_on_error`` is True,
            also assert shutdown quiescence after replaying the trace.

    Returns:
        list[SpecViolation]: Detected invariant violations (empty when valid).
    """
    records = load_scheduler_trace(trace) if isinstance(trace, str) else list(trace)
    spec = SchedulerSpec()
    for idx, rec in enumerate(records):
        spec.step(rec, index=idx)
    if raise_on_error:
        spec.raise_if_violated()
        if check_quiescence:
            spec.assert_shutdown_quiescent()
    return spec.violations
