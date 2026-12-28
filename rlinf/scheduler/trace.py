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

"""Lightweight optional JSONL event tracing for scheduler runtime verification."""

import json
import os
import time
import uuid
from typing import Any

TRACE_PATH_ENV = "RLINF_SCHEDULER_TRACE_PATH"
_PROC_ID_CACHE: tuple[int, str] | None = None


def _get_process_id() -> str:
    """Return a globally unique identifier for the current process incarnation."""
    global _PROC_ID_CACHE
    pid = os.getpid()
    if _PROC_ID_CACHE is None or _PROC_ID_CACHE[0] != pid:
        _PROC_ID_CACHE = (pid, f"{pid}-{uuid.uuid4().hex[:12]}")
    return _PROC_ID_CACHE[1]


def emit_scheduler_trace(event: str, **fields: Any) -> None:
    """Append one atomic action record to the JSONL trace when tracing is enabled.

    When ``RLINF_SCHEDULER_TRACE_PATH`` is unset, this returns immediately with
    no I/O or serialization. When set, it appends one JSONL line via
    ``O_APPEND`` so concurrent Ray processes do not interleave partial records.

    Args:
        event (str): Atomic action name describing the state transition.
        **fields (Any): Pure JSON-serializable action parameters.
    """
    trace_path = os.environ.get(TRACE_PATH_ENV)
    if not trace_path:
        return
    record = {
        "ts": time.time(),
        "mono": time.monotonic(),
        "pid": os.getpid(),
        "proc_id": _get_process_id(),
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
