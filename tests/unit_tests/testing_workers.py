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

"""Test-support worker classes used by scaling and channel integration tests."""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any

from rlinf.scheduler import Channel, Worker, WorkerRestartInfo


class RestartProbeWorker(Worker):
    """Expose constructor, hook and replay state for an externally killed rank."""

    def __init__(self, directory: str, fail_hook: bool = False):
        self.cold_start = not self.is_restarted
        super().__init__()
        self.directory = Path(directory)
        self.fail_hook = fail_hook
        self.restored = False

    def on_restart(self, info: WorkerRestartInfo) -> None:
        assert self.restart_info is info
        assert self.worker_info.restart_count == info.restart_count
        if self.fail_hook:
            raise RuntimeError("failed to restore worker state")
        self.restored = True

    def report(self, block_first_call: bool = False):
        if block_first_call and self._rank == 0 and self.cold_start:
            (self.directory / "running").touch()
            time.sleep(90)
        return self.cold_start, self.restored, self.get_unique_id(), self.restart_info


class AsyncRestartProbeWorker(RestartProbeWorker):
    """Keep the hook suspended until the driver has issued a concurrent call."""

    async def on_restart(self, info: WorkerRestartInfo) -> None:
        self.hook_loop = asyncio.get_running_loop()
        (self.directory / "hook_started").touch()
        deadline = time.monotonic() + 60
        while not (self.directory / "release").exists():
            assert time.monotonic() < deadline, "Timed out waiting for hook release"
            await asyncio.sleep(0.01)
        super().on_restart(info)

    async def observe(self) -> bool:
        return self.restored and self.hook_loop is asyncio.get_running_loop()


class AutoRecoveryExitOnceWorker(Worker):
    """Worker that exits once on rank 0, then succeeds after recovery."""

    def run_once_then_recover(self, failure_marker_path: str):
        """Crash rank 0 once, then return normally on the recovered retry."""
        marker = Path(failure_marker_path)
        if self._rank == 0 and not marker.exists():
            marker.write_text("rank-0-failed-once\n", encoding="utf-8")
            os._exit(1)

        return {
            "rank": self._rank,
            "world_size": self._world_size,
            "pid": os.getpid(),
            "status": "recovered" if self._rank == 0 else "healthy",
        }

    def report_alive(self):
        """Return a lightweight liveness payload for follow-up calls."""
        return {
            "rank": self._rank,
            "world_size": self._world_size,
            "pid": os.getpid(),
            "status": "alive",
        }


class AutoRecoveryExitNTimesWorker(Worker):
    """Worker that exits on rank 0 until a configured failure count is reached."""

    def fail_n_times_then_recover(self, failure_state_dir: str, fail_count: int):
        """Crash rank 0 until it has failed ``fail_count`` times."""
        state_dir = Path(failure_state_dir)
        state_dir.mkdir(parents=True, exist_ok=True)
        counter_file = state_dir / "rank0_failures.txt"
        current_failures = 0
        if counter_file.exists():
            current_failures = int(
                counter_file.read_text(encoding="utf-8").strip() or "0"
            )

        if self._rank == 0 and current_failures < fail_count:
            counter_file.write_text(str(current_failures + 1), encoding="utf-8")
            os._exit(1)

        return {
            "rank": self._rank,
            "world_size": self._world_size,
            "pid": os.getpid(),
            "failures_seen": current_failures,
            "status": "recovered" if self._rank == 0 else "healthy",
        }


class AutoRecoveryOrderedWorker(Worker):
    """Worker that records call order and can fail once before recovery."""

    def fail_once_then_record(self, state_dir: str, label: str, delay_s: float = 0.0):
        """Fail rank 0 once, otherwise append the label to a shared order log."""
        state_path = Path(state_dir)
        state_path.mkdir(parents=True, exist_ok=True)
        fail_file = state_path / "rank0_failed_once.txt"
        order_file = state_path / "order.log"
        if self._rank == 0 and not fail_file.exists():
            fail_file.write_text("1\n", encoding="utf-8")
            os._exit(1)

        if delay_s > 0:
            time.sleep(delay_s)
        with order_file.open("a", encoding="utf-8") as handle:
            handle.write(f"{label}:rank{self._rank}\n")
        return {
            "rank": self._rank,
            "label": label,
            "pid": os.getpid(),
        }


class MultiFuncPartialFailureWorker(Worker):
    """Group worker whose several functions crash a fixed number of times on a
    subset of ranks before succeeding.

    Mirrors ``bench_recovery.py``'s ``multi-func`` mode for tests: dispatch the
    distinct functions fire-and-forget so many calls are inflight on one group at
    once, with only ``fail_ranks`` crashing. Per-(function, rank) crash counts
    persist in ``state_dir`` so they survive the actor relaunch each crash
    triggers. Every call's every rank must recover and succeed.
    """

    FLAKY_FUNCS = ("flaky_a", "flaky_b", "flaky_c")

    def _flaky(
        self,
        func_name: str,
        state_dir: str,
        fail_ranks: list[int],
        fail_count: int,
    ) -> dict[str, Any]:
        if self._rank not in fail_ranks:
            return {
                "func": func_name,
                "rank": self._rank,
                "failures_seen": 0,
                "status": "healthy",
            }

        state_path = Path(state_dir)
        state_path.mkdir(parents=True, exist_ok=True)
        counter_file = state_path / f"{func_name}_rank{self._rank}.txt"
        current = (
            int(counter_file.read_text(encoding="utf-8").strip() or "0")
            if counter_file.exists()
            else 0
        )
        if current < fail_count:
            counter_file.write_text(str(current + 1), encoding="utf-8")
            os._exit(1)

        return {
            "func": func_name,
            "rank": self._rank,
            "failures_seen": current,
            "status": "recovered",
        }

    def flaky_a(self, state_dir: str, fail_ranks: list[int], fail_count: int):
        return self._flaky("flaky_a", state_dir, fail_ranks, fail_count)

    def flaky_b(self, state_dir: str, fail_ranks: list[int], fail_count: int):
        return self._flaky("flaky_b", state_dir, fail_ranks, fail_count)

    def flaky_c(self, state_dir: str, fail_ranks: list[int], fail_count: int):
        return self._flaky("flaky_c", state_dir, fail_ranks, fail_count)


class SlowWorker(Worker):
    """Worker that sleeps for a configurable duration."""

    def slow_task(self, duration: float):
        time.sleep(duration)
        return {"rank": self._rank, "status": "done"}


class FlakeyCollectiveSender(Worker):
    """Sender that crashes ``fails_needed`` times per message before sending.

    Per-message crash count is tracked via a filesystem counter so the state
    survives the actor exiting.  Used by tests that exercise collective
    recovery across multiple rapid sender incarnations.
    """

    def send_message(
        self,
        dst_group_name: str,
        dst_rank: int,
        msg_idx: int,
        state_dir: str,
        fails_needed: int,
    ):
        counter_file = Path(state_dir) / f"msg_{msg_idx}_failures.txt"
        current = (
            int(counter_file.read_text(encoding="utf-8").strip() or "0")
            if counter_file.exists()
            else 0
        )
        if current < fails_needed:
            counter_file.write_text(str(current + 1), encoding="utf-8")
            os._exit(1)

        self.send(
            {
                "msg_idx": msg_idx,
                "crashes_survived": current,
                "from_rank": self._rank,
                "pid": os.getpid(),
            },
            dst_group_name,
            dst_rank,
        )
        return {
            "rank": self._rank,
            "msg_idx": msg_idx,
            "crashes_survived": current,
            "pid": os.getpid(),
        }


class CollectiveReceiver(Worker):
    """Receiver paired with ``FlakeyCollectiveSender``.  Blocks on ``recv``."""

    def recv_message(self, src_group_name: str, src_rank: int):
        payload = self.recv(src_group_name, src_rank)
        return {"rank": self._rank, "received": payload}


# ---------------------------------------------------------------------------
# Channel recovery test workers
# ---------------------------------------------------------------------------


class LoopPutWorker(Worker):
    """Puts items in a tight loop for a fixed duration."""

    def put_loop(
        self,
        channel: Channel,
        duration_s: float = 8.0,
        interval_s: float = 0.2,
    ) -> dict:
        start = time.monotonic()
        count = 0
        failures = []
        while time.monotonic() - start < duration_s:
            try:
                channel.put({"seq": count, "rank": self._rank})
                count += 1
            except Exception as exc:
                failures.append(repr(exc))
                self.log_error(f"channel put failed: {exc}")
                break
            time.sleep(interval_s)
        return {
            "rank": self._rank,
            "count": count,
            "failures": failures,
            "elapsed_s": round(time.monotonic() - start, 2),
        }

    def put_batch(self, channel: Channel, n: int, tag: str = "") -> int:
        for i in range(n):
            channel.put(f"{tag}{i}")
        return n


class LoopGetWorker(Worker):
    """Gets exactly n items from a channel, retrying until timeout."""

    def get_batch(self, channel: Channel, n: int, timeout_s: float = 15.0) -> list[Any]:
        items: list[Any] = []
        deadline = time.monotonic() + timeout_s
        while len(items) < n and time.monotonic() < deadline:
            try:
                items.append(channel.get_nowait())
            except asyncio.QueueEmpty:
                time.sleep(0.05)
            except Exception:
                time.sleep(0.1)
        return items


class CrashOncePutWorker(Worker):
    """Puts n items, crashes on first invocation, then puts n more on restart."""

    def put_crash_recover(self, channel: Channel, n: int, marker_path: str) -> dict:
        marker = Path(marker_path)
        if not marker.exists():
            for i in range(n):
                channel.put(f"pre_{i}")
            marker.write_text("crashed", encoding="utf-8")
            os._exit(1)
        for i in range(n):
            channel.put(f"post_{i}")
        return {"rank": self._rank, "status": "recovered"}


class GroupRestartProbe(Worker):
    """Report membership and replay state after coordinated recovery."""

    def __init__(self, fail_first_hook: bool = False):
        super().__init__()
        self.fail_first_hook = fail_first_hook

    def _setup_master_address_and_port(self):
        super()._setup_master_address_and_port(
            master_rank=0, min_restart_count=self.restart_count
        )

    def on_restart(self, info: WorkerRestartInfo) -> None:
        if self.fail_first_hook and self._rank == 1 and info.restart_count == 1:
            raise RuntimeError("reject first group")

    def state(self):
        return (
            self._rank,
            self.restart_count,
            self.get_unique_id(),
            (os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"]),
            [c.func_name for c in self.restart_info.pending_calls]
            if self.restart_info
            else [],
            os.getpid(),
        )

    async def block(self, marker: str):
        if not self.is_restarted:
            Path(marker).touch()
            await asyncio.sleep(90)
        return self.state()

    async def run(self, fail_rank: int, marker: str):
        if self._rank == fail_rank and not self.is_restarted:
            while not Path(marker).exists():
                await asyncio.sleep(0.01)
            os._exit(1)
        return self.state()
