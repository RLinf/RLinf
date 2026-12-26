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

# ruff: noqa: D103
"""Integration tests for channel auto-recovery after actor death.

Each test uses real Ray workers and channels (no mocks). Test cases cover:
- Single worker + single channel: channel dies mid-loop-put
- Single worker + single channel: pre/post-kill put-get verification
- Multiple workers + single channel: pre/post-kill put-get with consumer
- Multiple workers + multiple channels: selective channel kill
- Worker death with channel alive
- Concurrent worker death and channel death
"""

import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import pytest
import ray
from testing_workers import CrashOncePutWorker, LoopGetWorker, LoopPutWorker

from rlinf.scheduler import (
    Channel,
    Cluster,
    NodePlacementStrategy,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _unique(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _wait_for_channel_recovery(
    channel: Channel, rank: int = 0, timeout_s: float = 15.0
) -> None:
    """Poll until the channel actor at rank is alive again."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if channel._is_channel_rank_alive(rank):
                return
        except Exception:
            pass
        time.sleep(0.2)
    raise TimeoutError(f"Channel rank {rank} did not recover within {timeout_s}s")


def _drain(channel: Channel) -> list[Any]:
    """Drain all currently queued items from a channel without blocking."""
    items = []
    try:
        while True:
            items.append(channel.get_nowait())
    except Exception:
        pass
    return items


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cluster() -> Cluster:
    return Cluster(num_nodes=1)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestChannelRecovery:
    """Real-actor integration tests for the channel auto-recovery mechanism."""

    # --- 1. Single worker · single channel: loop-put across channel death ----

    def test_channel_death_loop_put_no_failures(self, cluster: Cluster) -> None:
        """Channel actor killed mid-loop; recovery is transparent; no put errors.

        The worker's put() blocks during the ~1-2s recovery window and resumes
        automatically once the recovery thread recreates the channel actor.
        """
        channel = Channel.create(_unique("ch"), auto_recovery=True)
        worker = LoopPutWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=_unique("loop_put"),
        )
        try:
            result_ref = worker.execute_on(0).put_loop(
                channel, duration_s=9.0, interval_s=0.2
            )

            time.sleep(1.5)  # Let ~7 items land before kill
            ray.kill(channel._get_channel_actor(0), no_restart=True)

            result = result_ref.wait()[0]

            assert result["failures"] == [], (
                f"Unexpected put failures: {result['failures']}"
            )
            # Items before kill + items after recovery; recovery takes ~1-2s so
            # a generous lower bound avoids flakiness without being too tight.
            assert result["count"] >= 5, (
                f"Too few puts ({result['count']}); result={result}"
            )
        finally:
            worker.shutdown()
            channel.close()

    # --- 2. Single worker · single channel: pre/post-kill put-get -------------

    def test_single_worker_single_channel_pre_post_kill(self, cluster: Cluster) -> None:
        """Items put before and after channel kill are both retrievable."""
        channel = Channel.create(_unique("ch"), auto_recovery=True)
        worker = LoopPutWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=_unique("batch_put"),
        )
        try:
            # Pre-kill: put 4 items and retrieve them from main process
            worker.execute_on(0).put_batch(channel, 4, tag="pre_").wait()
            pre_items = [channel.get() for _ in range(4)]
            assert len(pre_items) == 4
            assert all(str(it).startswith("pre_") for it in pre_items)

            # Kill the channel actor and wait for recovery
            ray.kill(channel._get_channel_actor(0), no_restart=True)
            _wait_for_channel_recovery(channel, 0)

            # Post-kill: new puts should succeed on the recovered actor
            worker.execute_on(0).put_batch(channel, 4, tag="post_").wait()
            post_items = [channel.get() for _ in range(4)]
            assert len(post_items) == 4
            assert all(str(it).startswith("post_") for it in post_items)
        finally:
            worker.shutdown()
            channel.close()

    # --- 3. Multiple workers · single channel: producer+consumer across kill --

    def test_multiple_workers_single_channel_pre_post_kill(
        self, cluster: Cluster
    ) -> None:
        """Producer and consumer workers both use the same channel; channel dies
        mid-way; pre- and post-recovery batches are fully delivered."""
        channel = Channel.create(_unique("ch"), auto_recovery=True)
        producer = LoopPutWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=_unique("producer"),
        )
        consumer = LoopGetWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=_unique("consumer"),
        )
        try:
            # Pre-kill round
            producer.execute_on(0).put_batch(channel, 3, tag="pre_").wait()
            pre_items = consumer.execute_on(0).get_batch(channel, 3).wait()[0]
            assert len(pre_items) == 3
            assert all(str(it).startswith("pre_") for it in pre_items)

            # Kill and recover
            ray.kill(channel._get_channel_actor(0), no_restart=True)
            _wait_for_channel_recovery(channel, 0)

            # Post-kill round: both worker processes interact with the recovered actor
            producer.execute_on(0).put_batch(channel, 3, tag="post_").wait()
            post_items = consumer.execute_on(0).get_batch(channel, 3).wait()[0]
            assert len(post_items) == 3
            assert all(str(it).startswith("post_") for it in post_items)
        finally:
            producer.shutdown()
            consumer.shutdown()
            channel.close()

    # --- 4. Multiple workers · multiple channels: selective kill -------------

    def test_multiple_workers_multiple_channels_selective_kill(
        self, cluster: Cluster
    ) -> None:
        """Two channels share two workers; killing one channel's actor does not
        affect the other; the killed channel recovers fully."""
        channel_a = Channel.create(_unique("ch_a"), auto_recovery=True)
        channel_b = Channel.create(_unique("ch_b"), auto_recovery=True)
        worker = LoopPutWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=_unique("worker"),
        )
        try:
            # Baseline: both channels operational
            worker.execute_on(0).put_batch(channel_a, 2, tag="a_").wait()
            worker.execute_on(0).put_batch(channel_b, 2, tag="b_").wait()
            assert channel_a.qsize() == 2
            assert channel_b.qsize() == 2
            _drain(channel_a)
            _drain(channel_b)

            # Kill only channel_a; channel_b must remain operational
            ray.kill(channel_a._get_channel_actor(0), no_restart=True)

            # channel_b: put + get works immediately (no recovery needed)
            worker.execute_on(0).put_batch(channel_b, 2, tag="b_live_").wait()
            b_items = [channel_b.get(), channel_b.get()]
            assert all(str(it).startswith("b_live_") for it in b_items)

            # channel_a: wait for recovery, then verify
            _wait_for_channel_recovery(channel_a, 0)
            worker.execute_on(0).put_batch(channel_a, 2, tag="a_recovered_").wait()
            a_items = [channel_a.get(), channel_a.get()]
            assert all(str(it).startswith("a_recovered_") for it in a_items)
        finally:
            worker.shutdown()
            channel_a.close()
            channel_b.close()

    # --- 5. Worker death · channel alive ------------------------------------

    def test_worker_death_channel_survives(self, cluster: Cluster) -> None:
        """Worker crashes once and is restarted; the channel actor stays alive
        throughout; items put before and after the crash are both present."""
        channel = Channel.create(_unique("ch"), auto_recovery=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            marker = str(Path(tmpdir) / "crashed.txt")
            worker = CrashOncePutWorker.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0]),
                name=_unique("crash_worker"),
                max_restarts=1,
                max_func_retries=1,
            )
            try:
                result = (
                    worker.execute_on(0).put_crash_recover(channel, 3, marker).wait()[0]
                )
                assert result["status"] == "recovered"

                # Channel stayed alive through the crash, so both batches are present.
                all_items = _drain(channel)
                pre = [it for it in all_items if str(it).startswith("pre_")]
                post = [it for it in all_items if str(it).startswith("post_")]
                assert len(pre) == 3, f"Expected 3 pre-crash items, got {pre}"
                assert len(post) == 3, f"Expected 3 post-crash items, got {post}"
            finally:
                worker.shutdown()
                channel.close()

    # --- 6. Both worker and channel die simultaneously ----------------------

    def test_both_worker_and_channel_death(self, cluster: Cluster) -> None:
        """Worker crashes while channel actor is concurrently killed; both recover
        independently; post-recovery puts reach the rebuilt channel actor."""
        channel = Channel.create(_unique("ch"), auto_recovery=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            marker = str(Path(tmpdir) / "crashed.txt")
            worker = CrashOncePutWorker.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0]),
                name=_unique("crash_worker"),
                max_restarts=1,
                max_func_retries=1,
            )
            try:
                result_ref = worker.execute_on(0).put_crash_recover(channel, 2, marker)

                # Kill the channel while the worker is running (or about to crash).
                # The worker's pre-crash puts may or may not have reached the actor
                # before we kill it; both outcomes are acceptable.
                time.sleep(0.3)
                ray.kill(channel._get_channel_actor(0), no_restart=True)

                # Worker restarts; its post-recovery puts block until the channel actor
                # is restored by the recovery thread, then complete normally.
                result = result_ref.wait()[0]
                assert result["status"] == "recovered"

                # Post-recovery items must be present (pre-crash items may be lost if
                # the kill raced with the worker's first puts).
                _wait_for_channel_recovery(channel, 0)
                all_items = _drain(channel)
                post = [it for it in all_items if str(it).startswith("post_")]
                assert len(post) == 2, (
                    f"Expected 2 post-recovery items, got {all_items}"
                )
            finally:
                worker.shutdown()
                channel.close()

    # --- 7. Default auto_recovery=False fails fast on channel death ---------

    def test_default_auto_recovery_disabled_fails_fast(self, cluster: Cluster) -> None:
        """Default Channel.create() disables auto-recovery and fails fast on actor death."""
        channel = Channel.create(_unique("ch_default"))
        try:
            assert channel._recovery_thread is None
            channel.put("before_kill")
            assert channel.get() == "before_kill"

            ray.kill(channel._get_channel_actor(0), no_restart=True)

            start = time.monotonic()
            with pytest.raises(ray.exceptions.RayActorError):
                channel.put("after_kill")
            elapsed = time.monotonic() - start
            assert elapsed < 5.0, (
                f"Expected fast failure with auto_recovery=False, took {elapsed:.2f}s"
            )
            with pytest.raises(ray.exceptions.RayActorError):
                channel.qsize()
        finally:
            channel.close()
