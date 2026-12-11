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

"""Lightweight JSONL event tracing and trace validation for scheduler runtime verification."""

import json
import os
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

TRACE_PATH_ENV = "RLINF_SCHEDULER_TRACE_PATH"


class TraceViolationError(AssertionError):
    """Raised when an execution trace violates a scheduler protocol invariant."""


@dataclass(frozen=True)
class TraceViolation:
    """One invariant violation detected in a scheduler execution trace."""

    invariant: str
    index: int
    message: str
    record: dict[str, Any]


def is_scheduler_trace_enabled() -> bool:
    """Return True when scheduler event tracing is enabled via environment."""
    return bool(os.environ.get(TRACE_PATH_ENV))


def emit_scheduler_trace(event: str, **fields: Any) -> None:
    """Append one structured scheduler trace event when tracing is enabled.

    When ``RLINF_SCHEDULER_TRACE_PATH`` is unset, this returns immediately with
    no I/O or serialization. When set, it appends one JSONL line via
    ``O_APPEND`` so concurrent Ray processes do not interleave partial records.

    Args:
        event (str): Event name describing the state transition.
        **fields (Any): JSON-serializable metadata for the transition.
    """
    trace_path = os.environ.get(TRACE_PATH_ENV)
    if not trace_path:
        return
    record = {
        "ts": time.time(),
        "mono": time.monotonic(),
        "pid": os.getpid(),
        "event": event,
        **fields,
    }
    payload = (json.dumps(record, separators=(",", ":"), default=str) + "\n").encode(
        "utf-8"
    )
    try:
        fd = os.open(trace_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)
    except OSError:
        return


def load_scheduler_trace(trace_path: str) -> list[dict[str, Any]]:
    """Load JSONL trace records written by ``emit_scheduler_trace``.

    Args:
        trace_path (str): Path to the JSONL trace file.

    Returns:
        list[dict[str, Any]]: Parsed trace records in file order.
    """
    records: list[dict[str, Any]] = []
    if not os.path.exists(trace_path):
        return records
    with open(trace_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def validate_scheduler_trace(
    trace: str | Iterable[dict[str, Any]],
    *,
    raise_on_error: bool = True,
) -> list[TraceViolation]:
    """Validate a scheduler trace against Phase-1 protocol safety invariants.

    Checks six specification invariants across recorded transitions:

    - **T1 (Incarnation terminality & stale update rejection)**: A dead
      ``unique_id`` is never re-registered and never accepted by
      ``update_worker_info``; stale incarnations cannot overwrite active ones.
    - **T2 (Command fencing & bounded wakeup)**: Commands carrying a
      ``target_unique_id`` are never enqueued for a dead or superseded
      incarnation, and unregistering a target resolves all pending commands
      waiting on that target.
    - **T3 (Collective epoch & port isolation)**: Collective group epochs are
      monotonic (strictly increasing on unregister/advance), and master ports
      are only published for the group's current epoch.
    - **T4 (Out-of-band abort before rebuild)**: Per worker and collective
      group, an out-of-band abort completes ``pg_reset_complete`` before a new
      ``pg_init_complete``, and each rebuild uses a strictly higher epoch.
    - **T5 (Scale-down fence before scale-up)**: ``scale_up`` never overlaps
      an in-flight ``scale_down`` on the same ``(group_name, rank)`` slot.
    - **T6 (Node topology slot immutability)**: Surviving nodes never change
      ``node_rank`` or ``local_hardware_ranks``, dead nodes stay in their
      reserved slot, and hardware ranks never alias across nodes.

    Args:
        trace (str | Iterable[dict[str, Any]]): Path to a JSONL trace file or
            an iterable of already-loaded trace records.
        raise_on_error (bool): When True, raise ``TraceViolationError`` if any
            violation is found.

    Returns:
        list[TraceViolation]: Detected invariant violations (empty when valid).
    """
    records = load_scheduler_trace(trace) if isinstance(trace, str) else list(trace)
    violations: list[TraceViolation] = []

    def _fail(invariant: str, idx: int, message: str, rec: dict[str, Any]) -> None:
        violations.append(TraceViolation(invariant, idx, message, rec))

    # T1: WorkerManager incarnation lifecycle
    wm_active_uid: dict[str, str] = {}
    wm_seen_uids: dict[str, set[str]] = {}
    wm_dead_uids: set[str] = set()

    # T2: CommandManager incarnation fencing & pending command resolution
    cmd_active_uid: dict[str, str] = {}
    cmd_dead_uids: set[str] = set()
    cmd_pending_reqs: dict[str, set[str]] = {}

    # T3: CollectiveManager epoch & port isolation
    coll_epoch: dict[str, int] = {}

    # T4: Per-(worker, pg) OOB abort -> reset -> strictly newer epoch init
    pg_last_init_epoch: dict[tuple[str, str], int] = {}
    pg_aborted_pending_reset: dict[tuple[str, str], bool] = {}

    # T5: Scale-down / scale-up slot exclusivity
    scaling_down_slots: set[tuple[str, int]] = set()

    # T6: Node topology slot immutability
    seen_ray_rank: dict[str, int] = {}
    seen_ray_hw: dict[str, list[int]] = {}
    seen_rank_hw: dict[int, list[int]] = {}
    seen_node_ranks: set[int] = set()

    for idx, rec in enumerate(records):
        event = rec.get("event")

        if event == "worker_register":
            addr = rec.get("addr")
            uid = rec.get("unique_id")
            if addr is not None and uid is not None:
                if uid in wm_dead_uids:
                    _fail(
                        "T1",
                        idx,
                        f"Dead incarnation {uid} re-registered at {addr}.",
                        rec,
                    )
                elif (
                    uid in wm_seen_uids.get(addr, set())
                    and wm_active_uid.get(addr) != uid
                ):
                    _fail(
                        "T1",
                        idx,
                        f"Stale incarnation {uid} re-registered at {addr} "
                        f"(active={wm_active_uid.get(addr)}).",
                        rec,
                    )
                wm_active_uid[addr] = uid
                wm_seen_uids.setdefault(addr, set()).add(uid)

        elif event == "worker_update_accepted":
            addr = rec.get("addr")
            uid = rec.get("unique_id")
            if addr is not None and uid is not None:
                if uid in wm_dead_uids:
                    _fail(
                        "T1",
                        idx,
                        f"Dead incarnation {uid} accepted update_worker_info at {addr}.",
                        rec,
                    )
                active = wm_active_uid.get(addr)
                if active is not None and active != uid:
                    _fail(
                        "T1",
                        idx,
                        f"Stale incarnation {uid} overwrote active {active} at {addr}.",
                        rec,
                    )

        elif event == "worker_unregister":
            addr = rec.get("addr")
            uid = rec.get("unique_id")
            if uid is not None:
                wm_dead_uids.add(uid)
                if addr is not None and wm_active_uid.get(addr) == uid:
                    wm_active_uid.pop(addr, None)

        elif event == "cmd_register_worker":
            addr = rec.get("addr")
            uid = rec.get("unique_id")
            if addr is not None and uid is not None:
                if uid in cmd_dead_uids:
                    _fail(
                        "T2",
                        idx,
                        f"CommandManager re-registered dead incarnation {uid} at {addr}.",
                        rec,
                    )
                cmd_active_uid[addr] = uid

        elif event == "cmd_enqueued":
            addr = rec.get("addr")
            req_id = rec.get("req_id")
            target_uid = rec.get("target_unique_id")
            no_return = rec.get("no_return", False)
            if addr is not None and target_uid is not None:
                if target_uid in cmd_dead_uids:
                    _fail(
                        "T2",
                        idx,
                        f"Command {req_id} enqueued for dead incarnation {target_uid} at {addr}.",
                        rec,
                    )
                active = cmd_active_uid.get(addr)
                if active is not None and active != target_uid:
                    _fail(
                        "T2",
                        idx,
                        f"Command {req_id} enqueued for stale incarnation {target_uid} "
                        f"at {addr} (active={active}).",
                        rec,
                    )
            if addr is not None and not no_return and req_id is not None:
                cmd_pending_reqs.setdefault(addr, set()).add(req_id)

        elif event == "cmd_response":
            addr = rec.get("addr")
            req_id = rec.get("req_id")
            if addr is not None and req_id is not None:
                cmd_pending_reqs.get(addr, set()).discard(req_id)

        elif event == "cmd_failed_on_unregister":
            addr = rec.get("addr")
            failed_ids = rec.get("failed_req_ids") or []
            if addr is not None:
                pending = cmd_pending_reqs.get(addr, set())
                for req_id in failed_ids:
                    pending.discard(req_id)

        elif event == "cmd_unregister_worker":
            addr = rec.get("addr")
            uid = rec.get("unique_id")
            failed_ids = rec.get("failed_req_ids") or []
            if addr is not None:
                pending = cmd_pending_reqs.get(addr, set())
                for req_id in failed_ids:
                    pending.discard(req_id)
                if pending:
                    _fail(
                        "T2",
                        idx,
                        f"Unregistering {addr} left unresolved pending command requests: "
                        f"{sorted(pending)}.",
                        rec,
                    )
                cmd_pending_reqs.pop(addr, None)
                if uid is not None:
                    cmd_dead_uids.add(uid)
                    if cmd_active_uid.get(addr) == uid:
                        cmd_active_uid.pop(addr, None)

        elif event == "coll_group_register":
            pg_name = rec.get("pg_name")
            epoch = rec.get("epoch")
            if pg_name is not None and epoch is not None:
                prev = coll_epoch.get(pg_name)
                if prev is not None and epoch < prev:
                    _fail(
                        "T3",
                        idx,
                        f"Collective group {pg_name} epoch regressed from {prev} to {epoch}.",
                        rec,
                    )
                coll_epoch[pg_name] = epoch

        elif event in ("coll_group_unregister", "coll_epoch_advance"):
            pg_name = rec.get("pg_name")
            new_epoch = rec.get("new_epoch")
            if pg_name is not None and new_epoch is not None:
                prev = coll_epoch.get(pg_name)
                if prev is not None and new_epoch <= prev:
                    _fail(
                        "T3",
                        idx,
                        f"Collective group {pg_name} failed to strictly advance epoch "
                        f"(prev={prev}, new={new_epoch}).",
                        rec,
                    )
                coll_epoch[pg_name] = new_epoch

        elif event == "coll_port_set":
            pg_name = rec.get("pg_name")
            epoch = rec.get("epoch")
            if pg_name is not None and epoch is not None:
                active_epoch = coll_epoch.get(pg_name, 0)
                if epoch != active_epoch:
                    _fail(
                        "T3",
                        idx,
                        f"Master port set for {pg_name} at stale epoch {epoch} "
                        f"(active={active_epoch}).",
                        rec,
                    )

        elif event == "pg_oob_abort":
            key = (rec.get("worker_addr", ""), rec.get("pg_name", ""))
            pg_aborted_pending_reset[key] = True

        elif event == "pg_reset_complete":
            key = (rec.get("worker_addr", ""), rec.get("pg_name", ""))
            pg_aborted_pending_reset[key] = False

        elif event == "pg_init_complete":
            key = (rec.get("worker_addr", ""), rec.get("pg_name", ""))
            epoch = rec.get("epoch")
            if pg_aborted_pending_reset.get(key, False):
                _fail(
                    "T4",
                    idx,
                    f"Worker {key[0]} initialized PG {key[1]} before completing reset "
                    f"after OOB abort.",
                    rec,
                )
            if epoch is not None:
                prev_epoch = pg_last_init_epoch.get(key)
                if prev_epoch is not None and epoch <= prev_epoch:
                    _fail(
                        "T4",
                        idx,
                        f"Worker {key[0]} re-initialized PG {key[1]} without strictly "
                        f"advancing epoch (prev={prev_epoch}, new={epoch}).",
                        rec,
                    )
                pg_last_init_epoch[key] = epoch

        elif event == "scale_down_start":
            group_name = rec.get("group_name")
            for rank in rec.get("ranks") or []:
                scaling_down_slots.add((group_name, rank))

        elif event == "scale_down_end":
            group_name = rec.get("group_name")
            for rank in rec.get("ranks") or []:
                scaling_down_slots.discard((group_name, rank))

        elif event == "scale_up_start":
            group_name = rec.get("group_name")
            for rank in rec.get("ranks") or []:
                if (group_name, rank) in scaling_down_slots:
                    _fail(
                        "T5",
                        idx,
                        f"scale_up_start overlapped active scale_down for "
                        f"{group_name}:{rank}.",
                        rec,
                    )

        elif event == "topology_snapshot":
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
                        _fail(
                            "T6",
                            idx,
                            f"Hardware rank {hw} aliased across node {seen_hw_in_snapshot[hw]} "
                            f"and node {node_rank}.",
                            rec,
                        )
                    seen_hw_in_snapshot[hw] = node_rank
                if ray_id and alive:
                    if ray_id in seen_ray_rank and seen_ray_rank[ray_id] != node_rank:
                        _fail(
                            "T6",
                            idx,
                            f"Surviving node {ray_id} shifted node_rank from "
                            f"{seen_ray_rank[ray_id]} to {node_rank}.",
                            rec,
                        )
                    if (
                        ray_id in seen_ray_hw
                        and hw_ranks
                        and seen_ray_hw[ray_id]
                        and seen_ray_hw[ray_id] != hw_ranks
                    ):
                        _fail(
                            "T6",
                            idx,
                            f"Surviving node {ray_id} shifted hardware ranks from "
                            f"{seen_ray_hw[ray_id]} to {hw_ranks}.",
                            rec,
                        )
                    seen_ray_rank[ray_id] = node_rank
                    if hw_ranks:
                        seen_ray_hw[ray_id] = hw_ranks
                if hw_ranks:
                    if (
                        node_rank in seen_rank_hw
                        and seen_rank_hw[node_rank] != hw_ranks
                    ):
                        _fail(
                            "T6",
                            idx,
                            f"Node rank {node_rank} shifted hardware ranks from "
                            f"{seen_rank_hw[node_rank]} to {hw_ranks}.",
                            rec,
                        )
                    seen_rank_hw[node_rank] = hw_ranks

            missing_ranks = seen_node_ranks - snapshot_ranks
            if missing_ranks and snapshot_ranks:
                _fail(
                    "T6",
                    idx,
                    f"Previously allocated node slots disappeared from topology snapshot: "
                    f"{sorted(missing_ranks)}.",
                    rec,
                )
            seen_node_ranks.update(snapshot_ranks)

    if violations and raise_on_error:
        summary = "\n".join(
            f"  [{v.invariant}] event#{v.index}: {v.message}" for v in violations[:10]
        )
        raise TraceViolationError(
            f"Scheduler trace violated {len(violations)} invariant(s):\n{summary}"
        )
    return violations
