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

"""Unit tests for the rollout buffer worker of the async agent runner.

Covers the buffer's admission budget and release order, the discard
paths (equal-reward, staleness, task-declared, drop limit), the
checkpoint round-trip of its dataloader, and the worker's resident
coroutines over fake channels. No Ray or sglang is launched.
"""

import asyncio
import os
import tempfile
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset

from rlinf.data.datasets.common.item import DatasetItem
from rlinf.data.schema import DiscardedGroup, GroupMetadata, PayloadRef
from rlinf.scheduler import Worker
from rlinf.workers.rollout_buffer.rollout_buffer_worker import (
    RolloutBuffer,
    RolloutBufferWorker,
)


def _cfg(
    rollout_batch_size: int = 4,
    max_inflight_groups: int = 8,
    max_buffered_groups: int = 8,
    num_samples: int = 64,
    shuffle: bool = False,
    reject_equal_reward: bool = False,
    max_actor_accept_staleness: int | None = None,
    max_dropped_groups_per_step: int = 1000,
    task_name: str | None = None,
):
    algorithm = {
        "group_size": 2,
        "max_num_gen_batches": 1,
    }
    if reject_equal_reward:
        algorithm["down_sampling"] = {
            "do_down_sampling": True,
            "down_sampling_config": {"reject_equal_reward": True},
        }
    agentloop = {}
    if max_actor_accept_staleness is not None:
        agentloop["max_actor_accept_staleness"] = max_actor_accept_staleness
    if task_name is not None:
        agentloop["task_name"] = task_name
    return OmegaConf.create(
        {
            "data": {
                "rollout_batch_size": rollout_batch_size,
                "shuffle": shuffle,
                "num_workers": 0,
                "seed": 1,
                "max_prompt_length": 8,
            },
            "runner": {"seq_length": 16},
            "algorithm": algorithm,
            "agentloop": agentloop,
            "rollout_buffer": {
                "max_inflight_groups": max_inflight_groups,
                "max_buffered_groups": max_buffered_groups,
                "max_dropped_groups_per_step": max_dropped_groups_per_step,
            },
        }
    )


class _ToyDataset(Dataset):
    """Minimal dataset yielding collate-compatible DatasetItems."""

    def __init__(self, num_samples: int = 64):
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return DatasetItem(
            prompt=torch.tensor([idx, idx + 1, idx + 2], dtype=torch.long),
            length=3,
            answer=f"a{idx}",
            idx=idx,
        )


class _QueueChannel:
    """Channel double whose get() waits when empty, like a real Channel."""

    def __init__(self):
        self._queue: asyncio.Queue = asyncio.Queue()

    def put(self, item, key=None, async_op=False):
        self._queue.put_nowait(item)

        async def _wait():
            return None

        return mock.MagicMock(async_wait=_wait)

    def get(self, key=None, async_op=False):
        async def _wait():
            return await self._queue.get()

        return mock.MagicMock(async_wait=_wait)

    def get_nowait(self, key=None):
        return self._queue.get_nowait()


class _RecordingPayloadChannel:
    """A payload channel that records the keys it is asked to drop."""

    def __init__(self, name="Payload"):
        self.name = name
        self.removed: list = []

    def remove_key(self, key, async_op=False):
        self.removed.append(key)

        async def _wait():
            return None

        return mock.MagicMock(async_wait=_wait)


def _ref_result(group_id, earliest_version, key=None):
    """A finished group delivered by reference, as the session server sends it:
    the metadata itself, with the group's payload left in its channel."""
    return GroupMetadata(
        group_id=group_id,
        task_name=None,
        rewards=[1.0, 0.5],
        earliest_version=earliest_version,
        completion_version=earliest_version,
        num_gen_tokens=0,
        num_generate_calls=0,
        payload_ref=PayloadRef(
            locator="channel://Payload", key=group_id if key is None else key
        ),
    )


def _result(group_id=None, earliest_version=None, rewards=None, task_name=None):
    """A single-group DynamicRolloutResult double.

    `group_metadata()` mirrors the real method's contract; other fields
    are absent because no buffer path reads them.
    """

    def group_metadata():
        return GroupMetadata(
            group_id=group_id,
            task_name=task_name,
            rewards=rewards,
            earliest_version=earliest_version,
            completion_version=earliest_version,
            num_gen_tokens=1,
            num_generate_calls=1,
        )

    return SimpleNamespace(group_id=group_id, group_metadata=group_metadata)


class _BufferFixture:
    """A RolloutBuffer without the dataloader (tests patch it out)."""

    @staticmethod
    def make(
        rollout_batch_size=4,
        max_inflight_groups=8,
        max_buffered_groups=8,
        loaded_versions=None,
    ):
        with mock.patch.object(RolloutBuffer, "_build_dataloader"):
            buffer = RolloutBuffer(
                _cfg(
                    rollout_batch_size,
                    max_inflight_groups=max_inflight_groups,
                    max_buffered_groups=max_buffered_groups,
                ),
                None,
            )
        buffer.dataloader = None
        if loaded_versions is not None:
            buffer.loaded_versions = dict(loaded_versions)
        return buffer


def _make_worker(
    rollout_batch_size=2,
    max_inflight_groups=8,
    max_buffered_groups=8,
    num_samples=8,
    reject_equal_reward=False,
    max_actor_accept_staleness=None,
    max_dropped_groups_per_step=1000,
    task_name=None,
):
    """A RolloutBufferWorker with the loop state but no Worker init."""
    cfg = _cfg(
        rollout_batch_size,
        max_inflight_groups=max_inflight_groups,
        max_buffered_groups=max_buffered_groups,
        reject_equal_reward=reject_equal_reward,
        max_actor_accept_staleness=max_actor_accept_staleness,
        max_dropped_groups_per_step=max_dropped_groups_per_step,
        task_name=task_name,
    )
    worker = RolloutBufferWorker.__new__(RolloutBufferWorker)
    worker.cfg = cfg
    worker.buffer = RolloutBuffer(cfg, _ToyDataset(num_samples))
    # This double holds the parsed flag directly; parsing from cfg is
    # covered by test_reject_equal_flag_is_parsed_from_repo_shape.
    worker.reject_equal_reward = reject_equal_reward
    worker.max_actor_accept_staleness = max_actor_accept_staleness
    worker.max_dropped_groups_per_step = max_dropped_groups_per_step
    worker.task_name = task_name
    worker.log_warning = mock.MagicMock()
    worker.log_info = mock.MagicMock()
    from rlinf.workers.rollout.session_server.disk_store import (
        AsyncPayloadBlobCleaner,
    )

    worker._resident_task = None
    worker._data_iter = None
    worker._rollout_channel = None
    worker._payload_channels = []
    worker._blob_cleaner = AsyncPayloadBlobCleaner()
    worker._pending_fetch = None
    worker._persist_completed_groups = False
    worker._offload_dir = None
    worker._disk_coordinator = None
    worker._fetched_at_ckpt = None
    worker._pending_restore_entries = []
    worker._group_blob_locators = {}
    worker._persisted_groups_restored = 0
    worker._step_persisted_groups_cleaned = 0
    return worker


def _task_state(buffer: RolloutBuffer, task_name=None) -> dict:
    """The buffer's per-task state for `task_name` (None = no task)."""
    return buffer._task(task_name)


class TestAdmissionByCapacity:
    """The two admission conditions of the rollout buffer."""

    def test_both_conditions_free_admits(self):
        """With capacity in flight and in the buffer, admission passes."""
        buffer = _BufferFixture.make(max_inflight_groups=2, max_buffered_groups=2)
        assert buffer._admission_block_reason() is None

    def test_inflight_limit_alone_blocks(self):
        """In-flight groups at the limit block admission by themselves."""
        buffer = _BufferFixture.make(max_inflight_groups=2, max_buffered_groups=8)
        buffer.issue_group(0, None)
        buffer.issue_group(0, None)
        assert buffer._admission_block_reason() == "inflight_limit"

    def test_buffer_full_alone_blocks(self):
        """Buffered groups at the limit block admission by themselves."""
        buffer = _BufferFixture.make(max_inflight_groups=8, max_buffered_groups=2)
        for group_id in range(2):
            buffer.issue_group(group_id, None)
            buffer.record_result(_result(group_id), _result(group_id).group_metadata())
        assert buffer._admission_block_reason() == "buffer_full"

    def test_inflight_groups_count_toward_the_buffer_cap(self):
        """Groups still in flight block admission once the total reaches
        the buffer cap, even with the buffer itself below it."""
        buffer = _BufferFixture.make(max_inflight_groups=8, max_buffered_groups=4)
        for group_id in range(2):
            buffer.issue_group(group_id, None)
        buffer.record_result(_result(0), _result(0).group_metadata())
        # 1 in flight + 1 buffered: two more fit, the third is blocked.
        assert buffer._admission_block_reason() is None
        for group_id in (2, 3):
            buffer.issue_group(group_id, None)
        assert buffer._buffered_groups() == 1
        assert buffer._admission_block_reason() == "buffer_full"

    def test_one_result_at_the_limit_frees_one_slot(self):
        """A single result at the in-flight limit admits exactly one group."""

        async def run():
            buffer = _BufferFixture.make(max_inflight_groups=2, max_buffered_groups=8)
            for _ in range(2):
                buffer.issue_group(0, None)
            slot_taken = False

            async def issue_if_admitted():
                nonlocal slot_taken
                await buffer.wait_for_admission_slot()
                slot_taken = True

            waiter = asyncio.create_task(issue_if_admitted())
            await asyncio.sleep(0.05)
            assert not slot_taken
            # One group returns: one replacement may be issued, not two.
            buffer.record_result(_result(0), _result(0).group_metadata())
            await asyncio.wait_for(waiter, timeout=5)
            buffer.issue_group(0, None)
            assert buffer._admission_block_reason() == "inflight_limit"

        asyncio.run(run())

    def test_one_discard_at_the_limit_frees_one_slot(self):
        """A discard record at the in-flight limit admits exactly one group."""

        async def run():
            buffer = _BufferFixture.make(max_inflight_groups=2, max_buffered_groups=8)
            for _ in range(2):
                buffer.issue_group(0, None)
            slot_taken = False

            async def issue_if_admitted():
                nonlocal slot_taken
                await buffer.wait_for_admission_slot()
                slot_taken = True

            waiter = asyncio.create_task(issue_if_admitted())
            await asyncio.sleep(0.05)
            assert not slot_taken
            buffer.drop_group(0, "task_rule", 1000, already_buffered=False)
            await asyncio.wait_for(waiter, timeout=5)
            buffer.issue_group(0, None)
            assert buffer._admission_block_reason() == "inflight_limit"

        asyncio.run(run())

    def test_buffer_full_recovers_after_actor_handoff(self):
        """A full buffer admits again once a batch is handed to the actor."""

        async def run():
            buffer = _BufferFixture.make(
                rollout_batch_size=2, max_inflight_groups=8, max_buffered_groups=2
            )
            for group_id in range(2):
                buffer.issue_group(group_id, None)
                buffer.record_result(
                    _result(group_id), _result(group_id).group_metadata()
                )
            slot_taken = False

            async def issue_if_admitted():
                nonlocal slot_taken
                await buffer.wait_for_admission_slot()
                slot_taken = True

            waiter = asyncio.create_task(issue_if_admitted())
            await asyncio.sleep(0.05)
            assert not slot_taken
            # The release empties the buffer: admission recovers.
            buffer.release_groups()
            await asyncio.wait_for(waiter, timeout=5)
            assert slot_taken

        asyncio.run(run())

    def test_wake_without_capacity_keeps_waiting(self):
        """A wake-up that frees no capacity does not hand a slot out."""

        async def run():
            buffer = _BufferFixture.make(max_inflight_groups=2, max_buffered_groups=8)
            for _ in range(2):
                buffer.issue_group(0, None)
            slot_taken = False

            async def issue_if_admitted():
                nonlocal slot_taken
                await buffer.wait_for_admission_slot()
                slot_taken = True

            waiter = asyncio.create_task(issue_if_admitted())
            await asyncio.sleep(0.05)
            # Loaded versions do not affect admission; the wake frees
            # no in-flight capacity.
            buffer.set_loaded_versions({0: 5, 1: 5})
            await asyncio.sleep(0.05)
            assert not slot_taken
            assert not waiter.done()
            buffer.record_result(_result(0), _result(0).group_metadata())
            await asyncio.wait_for(waiter, timeout=5)
            assert slot_taken

        asyncio.run(run())

    def test_set_loaded_versions_no_longer_wakes_admission(self):
        """A version update does not set the admission event at all."""
        buffer = _BufferFixture.make(max_inflight_groups=2, max_buffered_groups=8)
        for _ in range(2):
            buffer.issue_group(0, None)
        buffer._admission_event.clear()
        buffer.set_loaded_versions({0: 5, 1: 5})
        assert not buffer._admission_event.is_set()


class TestPerTaskState:
    """The buffer's per-task keyed state."""

    def test_state_is_keyed_by_task_name(self):
        """Issue, buffer and drop file their state under the task key."""
        buffer = _BufferFixture.make()
        buffer.issue_group(0, "searchr1")
        buffer.record_result(
            _result(group_id=0, task_name="searchr1"),
            _result(group_id=0, task_name="searchr1").group_metadata(),
        )
        task = _task_state(buffer, "searchr1")
        assert task["num_issued_groups"] == 1
        assert task["num_finished_groups"] == 1
        assert set(task["buffer"]) == {0}
        assert buffer.tasks.keys() == {"searchr1"}

    def test_inflight_and_buffer_count_across_tasks(self):
        """Gauges sum over the per-task state."""
        buffer = _BufferFixture.make()
        for group_id, task_name in [(0, "searchr1"), (1, "code")]:
            buffer.issue_group(group_id, task_name)
        buffer.record_result(
            _result(group_id=0, task_name="searchr1"),
            _result(group_id=0, task_name="searchr1").group_metadata(),
        )
        assert buffer.inflight_groups() == 1
        assert buffer._buffered_groups() == 1

    def test_release_takes_the_oldest_groups_across_tasks(self):
        """A release still returns the oldest buffered groups to the actor."""
        buffer = _BufferFixture.make(rollout_batch_size=2)
        group_ids = {}
        for sample, task_name in [(0, "searchr1"), (1, "code"), (2, "searchr1")]:
            group_ids[sample] = buffer.issue_group(sample, task_name)[0]
            buffer.record_result(
                _result(group_id=group_ids[sample], task_name=task_name),
                _result(
                    group_id=group_ids[sample], task_name=task_name
                ).group_metadata(),
            )
        released = buffer.release_groups()
        assert [result.group_id for _, result in released] == [
            group_ids[0],
            group_ids[1],
        ]
        assert set(_task_state(buffer, "searchr1")["buffer"]) == {group_ids[2]}
        assert _task_state(buffer, "code")["buffer"] == {}

    def test_result_routes_by_the_issue_record_not_the_producer(self):
        """A result whose task stamp differs from issue time files under
        the issuing task, and the issue record is consumed."""
        buffer = _BufferFixture.make()
        buffer.issue_group(0, "searchr1")
        buffer.record_result(
            _result(group_id=0, task_name=None),
            _result(group_id=0, task_name=None).group_metadata(),
        )
        assert _task_state(buffer, "searchr1")["num_finished_groups"] == 1
        assert buffer.tasks.keys() == {"searchr1"}
        assert buffer.group_tasks == {}

    def test_discard_routes_by_the_issue_record_not_the_producer(self):
        """A receive-time drop files under the task the group was issued
        under, regardless of any name the record carries."""
        buffer = _BufferFixture.make()
        buffer.issue_group(0, "searchr1")
        buffer.drop_group(0, "task_rule", 1000, already_buffered=False)
        task = _task_state(buffer, "searchr1")
        assert task["num_dropped_groups"] == {"task_rule": 1}
        assert task["num_finished_groups"] == 1
        assert buffer.group_tasks == {}

    def test_result_for_an_unknown_group_raises(self):
        """A result for a group never issued here is a producer bug."""
        buffer = _BufferFixture.make()
        with pytest.raises(ValueError, match="unknown group id 7"):
            buffer.record_result(_result(7), _result(7).group_metadata())

    def test_discard_for_an_unknown_group_raises(self):
        """A receive-time drop for a group never issued here fails."""
        buffer = _BufferFixture.make()
        with pytest.raises(ValueError, match="unknown group id 7"):
            buffer.drop_group(7, "task_rule", 1000, already_buffered=False)


class TestRelease:
    """Release of buffered groups."""

    def test_release_takes_the_oldest_groups_in_order(self):
        """Released results come out in group-id order."""
        buffer = _BufferFixture.make(rollout_batch_size=3)
        # Issue in shuffled order: group ids are assigned in issue order.
        group_ids = [buffer.issue_group(sample, None)[0] for sample in [5, 1, 9]]
        for group_id in group_ids:
            buffer.record_result(_result(group_id), _result(group_id).group_metadata())
        released = buffer.release_groups()
        assert [result.group_id for _, result in released] == sorted(group_ids)

    def test_release_removes_the_groups_from_the_buffer(self):
        """Released groups leave the buffer and the issue-version dict."""
        buffer = _BufferFixture.make(rollout_batch_size=2, loaded_versions={0: 1})
        group_ids = [buffer.issue_group(sample, None)[0] for sample in range(3)]
        for group_id in group_ids:
            buffer.record_result(_result(group_id), _result(group_id).group_metadata())
        buffer.release_groups()
        task = _task_state(buffer, None)
        assert set(task["buffer"]) == {group_ids[2]}
        assert set(task["issue_versions"]) == {group_ids[2]}

    def test_can_release_requires_a_full_batch(self):
        """can_release flips only at rollout_batch_size groups."""
        buffer = _BufferFixture.make(rollout_batch_size=3)
        group_ids = [buffer.issue_group(sample, None)[0] for sample in range(3)]
        assert not buffer.can_release()
        buffer.record_result(
            _result(group_ids[0]), _result(group_ids[0]).group_metadata()
        )
        buffer.record_result(
            _result(group_ids[1]), _result(group_ids[1]).group_metadata()
        )
        assert not buffer.can_release()
        buffer.record_result(
            _result(group_ids[2]), _result(group_ids[2]).group_metadata()
        )
        assert buffer.can_release()


class TestRecordResult:
    """Buffering of finished groups."""

    def test_results_without_group_id_raise(self):
        """Merged or split results (group_id None) fail the buffer."""
        buffer = _BufferFixture.make()
        with pytest.raises(ValueError, match="without a group id"):
            buffer.record_result(_result(None), _result(None).group_metadata())
        assert _task_state(buffer, None)["buffer"] == {}
        group_id = buffer.issue_group(0, None)[0]
        assert (
            buffer.record_result(_result(group_id), _result(group_id).group_metadata())
            == group_id
        )
        assert _task_state(buffer, None)["buffer"][group_id][1].group_id == group_id

    def test_inflight_counts_issued_minus_finished(self):
        """In-flight groups drop back to zero as results arrive."""
        buffer = _BufferFixture.make(rollout_batch_size=4)
        issued = [buffer.issue_group(0, None)[0] for _ in range(4)]
        assert buffer.inflight_groups() == 4
        for group_id in issued[:2]:
            buffer.record_result(_result(group_id), _result(group_id).group_metadata())
        assert buffer.inflight_groups() == 2
        for group_id in issued[2:]:
            buffer.record_result(_result(group_id), _result(group_id).group_metadata())
        assert buffer.inflight_groups() == 0


class TestStepMetrics:
    """Step-scoped metrics of the buffer."""

    def test_metrics_drain_and_reset(self):
        """Per-step counters reset; gauges read live values."""
        buffer = _BufferFixture.make(rollout_batch_size=4)
        for _ in range(2):
            buffer.issue_group(0, None)
        buffer.record_result(_result(0), _result(0).group_metadata())
        metrics = buffer.get_step_metrics()
        assert metrics["issued_groups"] == 2
        assert metrics["inflight_groups"] == 1
        assert metrics["size"] == 1
        metrics = buffer.get_step_metrics()
        assert metrics["issued_groups"] == 0
        assert metrics["inflight_groups"] == 1

    def test_inflight_group_limit_equals_the_configured_value(self):
        """The limit metric mirrors the configured max_inflight_groups."""
        buffer = _BufferFixture.make(max_inflight_groups=5)
        metrics = buffer.get_step_metrics()
        assert metrics["inflight_group_limit"] == 5

    def test_admission_wait_split_by_reason(self):
        """Blocked time is reported per reason, as a window fraction."""

        async def run():
            # In-flight limit of 1 with a roomier buffer, so each phase is
            # blocked by exactly one condition.
            buffer = _BufferFixture.make(
                rollout_batch_size=1, max_inflight_groups=1, max_buffered_groups=8
            )
            buffer.issue_group(0, None)
            first = buffer.get_step_metrics()
            assert first["admission_wait_buffer_full"] == 0.0
            assert first["admission_wait_inflight_limit"] == 0.0

            async def wait_once():
                await buffer.wait_for_admission_slot()

            # Blocked by the in-flight limit, then unblocked by a result.
            waiter = asyncio.create_task(wait_once())
            await asyncio.sleep(0.05)
            assert not waiter.done()
            buffer.record_result(_result(0), _result(0).group_metadata())
            await asyncio.wait_for(waiter, timeout=5)
            assert buffer._step_admission_wait["buffer_full"] == 0.0

            # Fill the buffer to its limit, then blocked by the buffer and
            # unblocked by a release.
            for sample in range(1, 8):
                buffer.issue_group(sample, None)
                buffer.record_result(_result(sample), _result(sample).group_metadata())
            assert buffer._admission_block_reason() == "buffer_full"
            waiter = asyncio.create_task(wait_once())
            await asyncio.sleep(0.05)
            assert not waiter.done()
            buffer.release_groups()
            await asyncio.wait_for(waiter, timeout=5)
            metrics = buffer.get_step_metrics()
            assert 0.0 < metrics["admission_wait_inflight_limit"] <= 1.0
            assert 0.0 < metrics["admission_wait_buffer_full"] <= 1.0

        asyncio.run(run())

    def test_admission_wait_spans_metrics_windows(self):
        """A wait crossing two metrics reads lands in each window."""

        async def run():
            buffer = _BufferFixture.make(max_inflight_groups=1)
            buffer.issue_group(0, None)
            buffer.get_step_metrics()  # open the first window

            async def wait_once():
                await buffer.wait_for_admission_slot()

            waiter = asyncio.create_task(wait_once())
            await asyncio.sleep(0.05)
            assert not waiter.done()
            # First read mid-wait: the elapsed part of the wait is already
            # charged, and the next window starts from this read.
            first = buffer.get_step_metrics()
            assert 0.0 < first["admission_wait_inflight_limit"] <= 1.0
            assert not waiter.done()
            await asyncio.sleep(0.05)
            # Second read mid-wait: only the part since the first read.
            second = buffer.get_step_metrics()
            assert 0.0 < second["admission_wait_inflight_limit"] <= 1.0
            # The wait then ends; whatever accrued after the second read
            # belongs to the next window and stays within it.
            buffer.record_result(_result(0), _result(0).group_metadata())
            await asyncio.wait_for(waiter, timeout=5)
            third = buffer.get_step_metrics()
            assert 0.0 <= third["admission_wait_inflight_limit"] <= 1.0

        asyncio.run(run())

    def test_batch_issue_version_metrics(self):
        """A released batch reports its distinct and oldest-issue share."""
        buffer = _BufferFixture.make(rollout_batch_size=3)
        for sample, version in enumerate([0, 0, 1]):
            group_id = buffer.issue_group(sample, None)[0]
            buffer.record_result(_result(group_id), _result(group_id).group_metadata())
            buffer._task(None)["issue_versions"][group_id] = version
        buffer.release_groups()
        metrics = buffer.get_step_metrics()
        assert metrics["batch_issue_versions"] == 2
        assert metrics["batch_oldest_issue_version_ratio"] == 2 / 3


class TestCheckpoint:
    """Dataloader checkpoint round-trip of the buffer."""

    @staticmethod
    def _make_worker(cfg):
        worker = RolloutBufferWorker.__new__(RolloutBufferWorker)
        worker.buffer = RolloutBuffer(cfg, _ToyDataset(8))
        worker.log_warning = mock.MagicMock()
        worker.log_info = mock.MagicMock()
        worker._pending_fetch = None
        return worker

    def test_save_then_load_resumes_the_iteration_position(self):
        """After a reload, the dataloader continues after the saved batch."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            worker = self._make_worker(_cfg(rollout_batch_size=4))

            data_iter = iter(worker.buffer.dataloader)
            first = next(data_iter)["idx"].tolist()
            asyncio.run(worker.save_checkpoint(tmp_dir))

            reloaded = self._make_worker(_cfg(rollout_batch_size=4))
            asyncio.run(reloaded.load_checkpoint(tmp_dir, start_step=1))
            second = next(iter(reloaded.buffer.dataloader))["idx"].tolist()
            assert second[0] == first[0] + 4

    def test_data_pt_is_written_atomically(self):
        """save_checkpoint leaves no .tmp file behind."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            worker = self._make_worker(_cfg(rollout_batch_size=4))
            asyncio.run(worker.save_checkpoint(tmp_dir))
            assert os.path.isfile(os.path.join(tmp_dir, "data.pt"))
            assert not os.path.exists(os.path.join(tmp_dir, "data.pt.tmp"))

    def test_missing_state_warns(self):
        """Without data.pt the dataset restarts, with a warning."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            worker = self._make_worker(_cfg(rollout_batch_size=4))
            asyncio.run(worker.load_checkpoint(tmp_dir, start_step=5))
            worker.log_warning.assert_called_once()

    def test_save_checkpoint_logs_the_resume_skip_count(self):
        """The info log counts prompts a resume will skip."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            worker = self._make_worker(_cfg(rollout_batch_size=4))
            buffer = worker.buffer
            # Two fetched batches of 4: 8 samples taken from the
            # dataloader. 4 groups were released to training, 2 dropped,
            # 2 still buffered: a resume skips the remaining 2.
            buffer.num_samples_fetched = 8
            for group_id in range(8):
                buffer.issue_group(group_id, None)
            for group_id in range(4):
                buffer.record_result(
                    _result(group_id), _result(group_id).group_metadata()
                )
            buffer.release_groups()
            for group_id in (4, 5):
                buffer.drop_group(
                    group_id, "equal_reward", 1000, already_buffered=False
                )
            for group_id in (6, 7):
                buffer.record_result(
                    _result(group_id), _result(group_id).group_metadata()
                )

            asyncio.run(worker.save_checkpoint(tmp_dir))

            worker.log_info.assert_called_once()
            message = worker.log_info.call_args[0][0]
            assert "fetched 8 samples" in message
            assert "4 groups released" in message
            assert "2 dropped" in message
            assert "skip 2 prompts" in message

    def test_skip_count_after_a_resume_counts_only_this_process(self):
        """After a resume the skip count restarts from the reload.

        A fresh process loads data.pt, fetches on, and saves again: the
        log must count only what the new process fetched, dropped, and
        buffered — not the samples the previous process consumed.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            first = self._make_worker(_cfg(rollout_batch_size=4))
            buffer = first.buffer
            buffer.num_samples_fetched = 8
            for group_id in range(8):
                buffer.issue_group(group_id, None)
            for group_id in range(4):
                buffer.record_result(
                    _result(group_id), _result(group_id).group_metadata()
                )
            buffer.release_groups()
            for group_id in (4, 5):
                buffer.drop_group(
                    group_id, "equal_reward", 1000, already_buffered=False
                )
            for group_id in (6, 7):
                buffer.record_result(
                    _result(group_id), _result(group_id).group_metadata()
                )
            asyncio.run(first.save_checkpoint(tmp_dir))
            first.log_info.reset_mock()

            # The reloaded worker: the dataloader fast-forwards past the
            # first 8 samples, then this process fetches one more batch
            # of 4. 2 groups are dropped, 2 are buffered.
            second = self._make_worker(_cfg(rollout_batch_size=4))
            asyncio.run(second.load_checkpoint(tmp_dir, start_step=1))
            data_iter = iter(second.buffer.dataloader)
            next(data_iter)
            second.buffer.num_samples_fetched = 4
            for group_id in range(4):
                second.buffer.issue_group(group_id, None)
            for group_id in (0, 1):
                second.buffer.drop_group(
                    group_id, "stale", 1000, already_buffered=False
                )
            for group_id in (2, 3):
                second.buffer.record_result(
                    _result(group_id), _result(group_id).group_metadata()
                )

            asyncio.run(second.save_checkpoint(tmp_dir))

            message = second.log_info.call_args[0][0]
            assert "fetched 4 samples" in message
            assert "0 groups released" in message
            assert "2 dropped" in message
            assert "skip 2 prompts" in message


class TestWorkerResident:
    """The worker's resident coroutines over fake channels."""

    @staticmethod
    def _make_worker(**kwargs):
        return _make_worker(**kwargs)

    def test_issue_buffer_release_round_trip(self):
        """Prompts are issued, results buffered, a release reaches the actor."""

        async def run():
            worker = _make_worker(rollout_batch_size=2)
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                # The initial capacity issues both prompts.
                request = await asyncio.wait_for(
                    dataloader_channel._queue.get(), timeout=5
                )
                second = await asyncio.wait_for(
                    dataloader_channel._queue.get(), timeout=5
                )
                assert request.group_ids == [0]
                assert second.group_ids == [1]
                assert request.n == 2 and len(request.input_ids) == 1

                # Results come back; the batch is not released until asked.
                agent_output_channel.put(_result(group_id=0))
                agent_output_channel.put(_result(group_id=1))
                await asyncio.sleep(0.05)
                assert rollout_channel._queue.empty()

                await worker.release_batch(version=0)
                released = [
                    await asyncio.wait_for(rollout_channel._queue.get(), timeout=5)
                    for _ in range(2)
                ]
                assert [r.group_id for r in released] == [0, 1]
                assert worker.buffer.pending_release_version is None
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_a_stale_group_releases_its_payload_at_arrival(self):
        """A group too stale when it arrives is dropped, and the payload its
        reference names is removed from the channel: nothing would fetch it."""

        async def run():
            worker = _make_worker(rollout_batch_size=2, max_actor_accept_staleness=1)
            worker.buffer.loaded_versions = {0: 5}
            payload_channel = _RecordingPayloadChannel()
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel,
                    dataloader_channel,
                    rollout_channel,
                    [payload_channel],
                )
            )
            try:
                await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                agent_output_channel.put(_ref_result(0, earliest_version=0))
                for _ in range(100):
                    if payload_channel.removed:
                        break
                    await asyncio.sleep(0.01)
                assert payload_channel.removed == [0]
                assert worker.buffer._task(None)["num_dropped_groups"]["stale"] == 1
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_a_group_stale_only_at_release_releases_its_payload(self):
        """A group that arrives in time but is too stale for the training
        version is dropped at release, and its payload removed."""

        async def run():
            worker = _make_worker(rollout_batch_size=1, max_actor_accept_staleness=1)
            worker.buffer.loaded_versions = {0: 5}
            payload_channel = _RecordingPayloadChannel()
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel,
                    dataloader_channel,
                    rollout_channel,
                    [payload_channel],
                )
            )
            try:
                await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                # In time for the loaded version (5 - 4 = 1 is not above the
                # limit), and the batch runs under a newer one.
                agent_output_channel.put(_ref_result(0, earliest_version=4))
                await asyncio.sleep(0.05)
                assert payload_channel.removed == []
                await worker.release_batch(version=9)
                for _ in range(100):
                    if payload_channel.removed:
                        break
                    await asyncio.sleep(0.01)
                assert payload_channel.removed == [0]
                assert rollout_channel._queue.empty()
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_release_waits_until_the_batch_is_complete(self):
        """An early release request is held until enough results arrive."""

        async def run():
            worker = _make_worker(rollout_batch_size=2)
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                for _ in range(2):
                    await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                await worker.release_batch(version=0)
                agent_output_channel.put(_result(group_id=0))
                await asyncio.sleep(0.05)
                # Only one group back: the release is still held.
                assert rollout_channel._queue.empty()
                agent_output_channel.put(_result(group_id=1))
                released = [
                    await asyncio.wait_for(rollout_channel._queue.get(), timeout=5)
                    for _ in range(2)
                ]
                assert [r.group_id for r in released] == [0, 1]
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_second_release_while_pending_is_rejected(self):
        """A release request while one is pending fails the assert."""

        async def run():
            worker = _make_worker(rollout_batch_size=2)
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                # Wait for the first prompt: the resident coroutines are up
                # and the release channel is wired by then.
                await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                await worker.release_batch(version=0)
                try:
                    await worker.release_batch(version=1)
                    raise AssertionError("expected the second release to fail")
                except AssertionError as e:
                    assert "already pending" in str(e)
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_results_without_group_id_fail_the_resident_method(self):
        """An unroutable result ends the resident method with an error."""

        async def run():
            worker = _make_worker(rollout_batch_size=2)
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                for _ in range(2):
                    await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                agent_output_channel.put(_result(group_id=None))
                with pytest.raises(ValueError, match="without a group id"):
                    await asyncio.wait_for(resident, timeout=5)
                assert worker.buffer._buffered_groups() == 0
            finally:
                await worker.stop()

        asyncio.run(run())

    def test_inflight_limit_pauses_and_results_resume_issuing(self):
        """Issuing stops at the in-flight limit and resumes on results."""

        async def run():
            worker = self._make_worker(
                rollout_batch_size=2, max_inflight_groups=2, num_samples=8
            )
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                for _ in range(2):
                    await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                # In-flight at the limit; admission waits. The second
                # batch is already fetched (4 samples) but none of it is
                # issued yet.
                await asyncio.sleep(0.05)
                assert dataloader_channel._queue.empty()
                assert worker.buffer.num_samples_fetched == 4
                # A version update does not unblock admission.
                await worker.set_loaded_versions({0: 1, 1: 1})
                await asyncio.sleep(0.05)
                assert dataloader_channel._queue.empty()
                # A result frees in-flight capacity; issuing resumes.
                agent_output_channel.put(_result(group_id=0))
                await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                await asyncio.sleep(0.05)
                assert dataloader_channel._queue.empty()
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_training_bottleneck_keeps_total_within_the_buffer_cap(self):
        """Results arriving faster than releases keep inflight + buffered
        under the buffer cap, and a release re-issues exactly the missing
        amount.

        In-flight groups enter the buffer on completion, so admission
        counts them toward max_buffered_groups; the buffer size alone can
        never exceed it.
        """

        async def run():
            worker = _make_worker(
                rollout_batch_size=2,
                max_inflight_groups=8,
                max_buffered_groups=4,
                num_samples=64,
            )
            buffer = worker.buffer
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )

            def check_invariant():
                # Strict: admission runs before each issue, so the running
                # total only reaches the cap once an issue is in flight.
                assert buffer.inflight_groups() + buffer._buffered_groups() <= 4
                assert buffer._buffered_groups() <= 4

            try:
                # Training is the bottleneck: nothing is released while
                # the engine finishes every group it is given. Each
                # result frees in-flight capacity, so issuing runs ahead
                # of this loop until the in-flight + buffered total
                # reaches the cap: exactly four groups are issued.
                for _ in range(4):
                    request = await asyncio.wait_for(
                        dataloader_channel._queue.get(), timeout=5
                    )
                    check_invariant()
                    agent_output_channel.put(_result(group_id=request.group_ids[0]))
                    await asyncio.sleep(0.05)
                    check_invariant()
                # Total at the cap: admission is blocked by the buffer
                # condition and the buffer alone holds every group.
                assert buffer._admission_block_reason() == "buffer_full"
                assert buffer._buffered_groups() == 4
                assert buffer.inflight_groups() == 0
                await asyncio.sleep(0.05)
                assert dataloader_channel._queue.empty()

                # A release returns one training batch to the actor: two groups
                # leave, and exactly two are issued to top the total back
                # up to the cap.
                await worker.release_batch(version=0)
                released = [
                    await asyncio.wait_for(rollout_channel._queue.get(), timeout=5)
                    for _ in range(2)
                ]
                assert [r.group_id for r in released] == [0, 1]
                refilled = [
                    await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                    for _ in range(2)
                ]
                await asyncio.sleep(0.05)
                assert [r.group_ids for r in refilled] == [[4], [5]]
                assert dataloader_channel._queue.empty()
                check_invariant()
                assert buffer.inflight_groups() == 2
                assert buffer._buffered_groups() == 2
                assert buffer._admission_block_reason() == "buffer_full"
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_stop_ends_the_resident_method(self):
        """stop() cancels the resident coroutines and returns normally."""

        async def run():
            worker = self._make_worker()
            resident = asyncio.create_task(
                worker.run_continuously(
                    _QueueChannel(), _QueueChannel(), _QueueChannel()
                )
            )
            await asyncio.sleep(0.05)
            assert not resident.done()
            await worker.stop()
            await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())


class TestDiscard:
    """Dropping a finished group returns its admission slot."""

    def test_drop_returns_the_admission_capacity(self):
        """After a drop the same number of prompts may be issued again."""
        buffer = _BufferFixture.make(max_inflight_groups=2)
        for _ in range(2):
            buffer.issue_group(0, None)
        assert buffer._admission_block_reason() == "inflight_limit"
        buffer.drop_group(0, "equal_reward", 1000, already_buffered=False)
        assert buffer._admission_block_reason() is None
        assert buffer.inflight_groups() == 1

    def test_drop_never_reissues_the_group(self):
        """A dropped group is not buffered and not released."""
        buffer = _BufferFixture.make(rollout_batch_size=2)
        first, second = (buffer.issue_group(sample, None)[0] for sample in range(2))
        buffer.drop_group(first, "stale", 1000, already_buffered=False)
        assert first not in _task_state(buffer, None)["buffer"]
        buffer.record_result(_result(second), _result(second).group_metadata())
        released = buffer.release_groups()
        assert [result.group_id for _, result in released] == [second]

    def test_discarded_group_record_takes_the_receive_path(self):
        """A DiscardedGroup from the agent loop wakes admission."""

        async def run():
            worker = _make_worker(rollout_batch_size=2)
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                for _ in range(2):
                    await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                agent_output_channel.put(DiscardedGroup(group_id=0, reason="task_rule"))
                # The freed slot admits the next prompt (dataset sample 2).
                request = await asyncio.wait_for(
                    dataloader_channel._queue.get(), timeout=5
                )
                assert request.group_ids == [2]
                assert worker.buffer._buffered_groups() == 0
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_repeatedly_dropped_samples_are_counted(self):
        """The same dataset sample dropped twice enters the metric."""
        buffer = _BufferFixture.make(rollout_batch_size=4)
        for sample_idx in (3, 7, 3):
            group_id = buffer.issue_group(sample_idx, None)[0]
            buffer.drop_group(group_id, "stale", 1000, already_buffered=False)
        metrics = buffer.get_step_metrics()
        assert metrics["dropped_groups"] == 3
        assert metrics["dropped_stale"] == 3
        assert metrics["repeatedly_dropped_prompts"] == 1

    def test_drop_limit_raises_with_reason_counts(self):
        """Dropping over the limit between releases fails the resident."""
        buffer = _BufferFixture.make(rollout_batch_size=2)
        for group_id in (0, 1):
            buffer.issue_group(0, None)
            buffer.drop_group(group_id, "stale", 2, already_buffered=False)
        # Two drops sit at the limit; the third crosses it.
        buffer.issue_group(0, None)
        with pytest.raises(RuntimeError, match="stale: 3"):
            buffer.drop_group(2, "stale", 2, already_buffered=False)

    def test_drop_limit_resets_after_a_release(self):
        """A release clears the between-release drop window."""
        buffer = _BufferFixture.make(rollout_batch_size=2)
        first = buffer.issue_group(0, None)[0]
        buffer.drop_group(first, "stale", 1, already_buffered=False)
        for sample in (1, 2):
            group_id = buffer.issue_group(sample, None)[0]
            buffer.record_result(_result(group_id), _result(group_id).group_metadata())
        buffer.release_groups()
        # The window restarts at zero: one more drop stays under it.
        fourth = buffer.issue_group(3, None)[0]
        buffer.drop_group(fourth, "stale", 1, already_buffered=False)


class TestRejectEqualReward:
    """The equal-reward group filter in the receive path."""

    def test_reject_equal_flag_is_parsed_from_repo_shape(self):
        """The flag is read from down_sampling_config, RLinf's own shape."""
        cfg = _cfg(rollout_batch_size=2, reject_equal_reward=True)
        with mock.patch.object(Worker, "__init__", return_value=None):
            worker = RolloutBufferWorker(cfg, _ToyDataset(num_samples=8))
        assert worker.reject_equal_reward is True

    def test_reject_equal_flag_defaults_to_off(self):
        """Without down_sampling the worker keeps every group."""
        cfg = _cfg(rollout_batch_size=2)
        with mock.patch.object(Worker, "__init__", return_value=None):
            worker = RolloutBufferWorker(cfg, _ToyDataset(num_samples=8))
        assert worker.reject_equal_reward is False

    def test_reject_equal_flag_respects_master_switch(self):
        """A set sub-option with do_down_sampling off stays inert."""
        cfg = _cfg(rollout_batch_size=2)
        with open_dict(cfg.algorithm):
            cfg.algorithm.down_sampling = {
                "do_down_sampling": False,
                "down_sampling_config": {"reject_equal_reward": True},
            }
        with mock.patch.object(Worker, "__init__", return_value=None):
            worker = RolloutBufferWorker(cfg, _ToyDataset(num_samples=8))
        assert worker.reject_equal_reward is False

    def test_all_equal_rewards_are_dropped(self):
        """A group whose trajectories share one reward never buffers."""

        async def run():
            worker = _make_worker(rollout_batch_size=2, reject_equal_reward=True)
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                for _ in range(2):
                    await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                agent_output_channel.put(_result(group_id=0, rewards=[1.0, 1.0]))
                await asyncio.sleep(0.05)
                assert worker.buffer._buffered_groups() == 0
                assert _task_state(worker.buffer, None)["num_dropped_groups"] == {
                    "equal_reward": 1
                }
                # The freed slot admits the next prompt.
                await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_mixed_rewards_are_buffered(self):
        """A reward spread keeps the group."""

        async def run():
            worker = _make_worker(rollout_batch_size=2, reject_equal_reward=True)
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                # The admission issues one group; its result carries a
                # reward spread and buffers.
                await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                agent_output_channel.put(_result(group_id=0, rewards=[0.0, 1.0]))
                await asyncio.sleep(0.05)
                assert _task_state(worker.buffer, None)["buffer"]
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())


class TestStalenessDrops:
    """Receive-time first pass and release-time authoritative staleness."""

    def test_receive_time_pass_drops_over_stale_groups(self):
        """A group staler than what the actor has loaded is dropped."""

        async def run():
            worker = _make_worker(rollout_batch_size=2, max_actor_accept_staleness=1)
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                for _ in range(2):
                    await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                await worker.set_loaded_versions({0: 4, 1: 4})
                # version 4 loaded, earliest generate version 0: gap 4 > 1.
                agent_output_channel.put(_result(group_id=0, earliest_version=0))
                await asyncio.sleep(0.05)
                assert worker.buffer._buffered_groups() == 0
                assert _task_state(worker.buffer, None)["num_dropped_groups"] == {
                    "stale": 1
                }
                await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_release_time_check_is_authoritative(self):
        """A group fresh at receive time can still be dropped at release."""

        async def run():
            worker = _make_worker(
                rollout_batch_size=2,
                max_inflight_groups=3,
                max_buffered_groups=8,
                max_actor_accept_staleness=1,
                num_samples=16,
            )
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                for _ in range(3):
                    await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                # No versions loaded yet: the receive-time pass cannot
                # judge, so all three groups buffer.
                agent_output_channel.put(_result(group_id=0, earliest_version=0))
                agent_output_channel.put(_result(group_id=1, earliest_version=1))
                agent_output_channel.put(_result(group_id=2, earliest_version=1))
                await asyncio.sleep(0.05)
                assert set(_task_state(worker.buffer, None)["buffer"]) == {0, 1, 2}
                # The release batch runs under version 2: group 0
                # (earliest 0) is 2 versions stale, the others only 1.
                await worker.release_batch(version=2)
                released = [
                    await asyncio.wait_for(rollout_channel._queue.get(), timeout=5)
                    for _ in range(2)
                ]
                assert [r.group_id for r in released] == [1, 2]
                assert _task_state(worker.buffer, None)["num_dropped_groups"] == {
                    "stale": 1
                }
                # The dropped group was already counted finished by
                # record_result; a release-time drop must not count it
                # twice: the three results account for all three groups
                # (two released, one dropped, none still buffered).
                task = _task_state(worker.buffer, None)
                assert task["num_finished_groups"] == 3
                assert len(task["buffer"]) == 0
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_release_waits_when_stale_drops_empty_the_batch(self):
        """A release emptied by stale drops stays pending for replacements."""

        async def run():
            worker = _make_worker(rollout_batch_size=2, max_actor_accept_staleness=0)
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                for _ in range(2):
                    await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                agent_output_channel.put(_result(group_id=0, earliest_version=0))
                agent_output_channel.put(_result(group_id=1, earliest_version=0))
                await asyncio.sleep(0.05)
                await worker.release_batch(version=3)
                # Both groups are 3 versions stale under a threshold of
                # 0: dropped, nothing released yet.
                await asyncio.sleep(0.05)
                assert rollout_channel._queue.empty()
                assert worker.buffer.pending_release_version == 3
                # Fresh replacements arrive and the pending release goes
                # out under the original version.
                agent_output_channel.put(_result(group_id=2, earliest_version=3))
                agent_output_channel.put(_result(group_id=3, earliest_version=3))
                released = [
                    await asyncio.wait_for(rollout_channel._queue.get(), timeout=5)
                    for _ in range(2)
                ]
                assert [r.group_id for r in released] == [2, 3]
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())


class TestIssuedRequestTaskName:
    """The task name the admission stamps on issued requests."""

    def test_issued_request_carries_task_name(self):
        """The admission stamps the configured task name on the request."""

        async def run():
            worker = _make_worker(rollout_batch_size=2, task_name="searchr1")
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                request = await asyncio.wait_for(
                    dataloader_channel._queue.get(), timeout=5
                )
                assert request.task_names == ["searchr1"]
                assert request.group_ids == [0]
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_task_name_and_limits_are_read_from_cfg(self):
        """The real __init__ reads agentloop.task_name and the buffer caps."""

        async def run():
            cfg = _cfg(
                rollout_batch_size=2,
                max_inflight_groups=3,
                max_buffered_groups=4,
                task_name="searchr1",
            )
            with mock.patch.object(Worker, "__init__", return_value=None):
                worker = RolloutBufferWorker(cfg, _ToyDataset(num_samples=8))
            assert worker.task_name == "searchr1"
            assert worker.max_actor_accept_staleness is None
            assert worker.buffer.max_inflight_groups == 3
            assert worker.buffer.max_buffered_groups == 4
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                request = await asyncio.wait_for(
                    dataloader_channel._queue.get(), timeout=5
                )
                assert request.task_names == ["searchr1"]
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_max_actor_accept_staleness_is_read_from_agentloop(self):
        """The staleness cap moved from algorithm to agentloop."""
        cfg = _cfg(rollout_batch_size=2, max_actor_accept_staleness=3)
        with mock.patch.object(Worker, "__init__", return_value=None):
            worker = RolloutBufferWorker(cfg, _ToyDataset(num_samples=8))
        assert worker.max_actor_accept_staleness == 3


def test_real_length_groups_keep_versions_through_buffer_release():
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult

    buffer = RolloutBuffer(_cfg(rollout_batch_size=2), _ToyDataset(8))
    buffer.set_loaded_versions({0: 7})
    results = []
    for index, start in enumerate((5, 7, 8)):
        group_id, _ = buffer.issue_group(index, "searchr1")
        result = DynamicRolloutResult(
            num_sequence=2,
            group_size=1,
            idx_to_traj=[0, 0],
            input_ids=[[1, 2, 3], [1, 2, 3, 4, 5, 6]],
            prompt_lengths=[1, 4],
            response_lengths=[2, 2],
            is_end=[False, True],
            rewards=[1.0, 1.0],
            group_id=group_id,
            task_name="searchr1",
            version_start=[start, start + 1],
            version_end=[start, start + 2],
            advantages=[torch.ones(3), torch.ones(6)],
        )
        results.append(result)
        buffer.record_result(result, result.group_metadata())
    # The first group completed recently but started too far behind version 10.
    stale = buffer.stale_group_ids(
        buffer.tasks["searchr1"], version=10, max_staleness=3
    )
    assert stale == [results[0].group_id]
    buffer.drop_group(stale[0], "staleness", 100, True, task_name="searchr1")
    released = buffer.release_groups()
    assert len(released) == 2
    for (_, actual), expected in zip(released, results[1:], strict=True):
        assert actual is expected
        assert actual.task_name == "searchr1"
        assert actual.group_metadata().earliest_version == actual.version_start[0]
        assert list(map(len, actual.to_actor_batch()["advantages"])) == [3, 6]


def test_prefilter_rollout_metrics_capture_all_groups_before_equal_reward_drop():
    """Pre-filter metrics include all0, all1, and mixed groups before filtering."""

    async def run():
        worker = _make_worker(rollout_batch_size=2, reject_equal_reward=True)
        dataloader_channel = _QueueChannel()
        agent_output_channel = _QueueChannel()
        rollout_channel = _QueueChannel()
        resident = asyncio.create_task(
            worker.run_continuously(
                agent_output_channel, dataloader_channel, rollout_channel
            )
        )
        try:
            for _ in range(4):
                await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
            # 1 all-zero group, 1 all-one group (both dropped), 2 mixed groups (buffered).
            agent_output_channel.put(_result(group_id=0, rewards=[0.0, 0.0]))
            agent_output_channel.put(_result(group_id=1, rewards=[1.0, 1.0]))
            agent_output_channel.put(_result(group_id=2, rewards=[1.0, 0.0]))
            agent_output_channel.put(_result(group_id=3, rewards=[0.0, 1.0]))
            await asyncio.sleep(0.05)

            assert worker.buffer._buffered_groups() == 2
            metrics = worker.buffer.get_step_metrics()
            assert metrics["finished_groups"] == 4
            assert metrics["finished_trajectories"] == 8
            assert metrics["finished_trajectories_per_hour"] > 0.0
            assert metrics["raw_rollout_reward_mean"] == pytest.approx(0.5)
            assert metrics["group_equal_reward_rate"] == pytest.approx(0.5)
            assert metrics["group_mixed_rate"] == pytest.approx(0.5)
            assert metrics["dropped_equal_reward"] == 2

            # Draining resets counters and omits conditional rates on empty windows.
            next_metrics = worker.buffer.get_step_metrics()
            assert next_metrics["finished_groups"] == 0
            assert "raw_rollout_reward_mean" not in next_metrics
            assert "group_equal_reward_rate" not in next_metrics
            assert "group_mixed_rate" not in next_metrics
        finally:
            await worker.stop()
            await asyncio.wait_for(resident, timeout=5)

    asyncio.run(run())


def test_prefilter_rollout_metrics_handle_none_rewards():
    """Groups whose rewards contain None do not crash pre-filter metrics."""
    buffer = RolloutBuffer(_cfg(rollout_batch_size=2), _ToyDataset(8))
    buffer.record_completed_group(
        GroupMetadata(
            group_id=0,
            task_name=None,
            earliest_version=0,
            completion_version=0,
            rewards=[None, None],
            num_gen_tokens=4,
            num_generate_calls=2,
        )
    )
    # Partial-None groups (like [1.0, None]) still contribute valid rewards to
    # raw_rollout_reward_mean, but are excluded from scored-group rate metrics
    # so they match rewards_all_equal's full-group semantics.
    buffer.record_completed_group(
        GroupMetadata(
            group_id=1,
            task_name=None,
            earliest_version=0,
            completion_version=0,
            rewards=[1.0, None],
            num_gen_tokens=6,
            num_generate_calls=3,
        )
    )
    # Fully scored continuous-reward groups (equal vs mixed) split 50/50.
    buffer.record_completed_group(
        GroupMetadata(
            group_id=2,
            task_name=None,
            earliest_version=0,
            completion_version=0,
            rewards=[2.5, 2.5],
            num_gen_tokens=4,
            num_generate_calls=2,
        )
    )
    buffer.record_completed_group(
        GroupMetadata(
            group_id=3,
            task_name=None,
            earliest_version=0,
            completion_version=0,
            rewards=[0.0, 1.0],
            num_gen_tokens=4,
            num_generate_calls=2,
        )
    )
    metrics = buffer.get_step_metrics()
    assert metrics["finished_groups"] == 4
    assert metrics["finished_trajectories"] == 8
    assert metrics["raw_rollout_reward_mean"] == pytest.approx(1.4)
    assert metrics["group_equal_reward_rate"] == pytest.approx(0.5)
    assert metrics["group_mixed_rate"] == pytest.approx(0.5)


def _persist_cfg(
    offload_dir: str,
    *,
    rollout_batch_size: int = 2,
    max_inflight_groups: int = 4,
    max_buffered_groups: int = 4,
    reject_equal_reward: bool = False,
    max_actor_accept_staleness: int | None = None,
    task_name: str = "osworld",
):
    cfg = _cfg(
        rollout_batch_size=rollout_batch_size,
        max_inflight_groups=max_inflight_groups,
        max_buffered_groups=max_buffered_groups,
        reject_equal_reward=reject_equal_reward,
        max_actor_accept_staleness=max_actor_accept_staleness,
        task_name=task_name,
    )
    with open_dict(cfg):
        cfg.session_server = {
            "enable": True,
            "disk_offload": {
                "dir": offload_dir,
                "shared_storage": True,
                "persist_completed_groups": True,
            },
        }
    return cfg


def _write_committed_group(
    store,
    *,
    gid: int,
    sample_idx: int,
    fetch_seq: int,
    task_name: str = "osworld",
    group_size: int = 2,
    earliest_version: int = 1,
    completion_version: int = 1,
    rewards: list[float] | None = None,
    blob_bytes: bytes | None = None,
    consumed_step: int | None = None,
):
    from rlinf.workers.rollout.session_server.disk_store import (
        PersistedGroupHeader,
        SkeletonCodec,
    )
    from rlinf.workers.rollout.session_server.payload import PayloadPart

    server_dir = os.path.join(store.committed_dir, "server_0")
    os.makedirs(server_dir, exist_ok=True)
    blob_name = f"g_{gid}.rblob" if blob_bytes is not None else None
    blob_rel = f"server_0/{blob_name}" if blob_name is not None else None
    if blob_bytes is not None:
        with open(os.path.join(server_dir, blob_name), "wb") as handle:
            handle.write(blob_bytes)
    rewards_val = [1.0, 0.0] if rewards is None else rewards
    part = PayloadPart(
        group_id=gid,
        traj_index=0,
        turn_index=0,
        input_ids=[1, 2],
        output_ids=[3, 4],
        logprobs=[-0.1, -0.2],
        version_start=earliest_version,
        weight_version=completion_version,
        finish_reason={"type": "stop"},
    )
    fin = PayloadPart(
        group_id=gid,
        traj_index=-1,
        turn_index=-1,
        input_ids=[],
        output_ids=[],
        logprobs=None,
        version_start=earliest_version,
        weight_version=completion_version,
        finish_reason={},
        last=True,
        rewards=rewards_val,
        verdicts={},
    )
    header = PersistedGroupHeader(
        format_version=SkeletonCodec.FORMAT_VERSION,
        group_id=gid,
        task_name=task_name,
        group_size=group_size,
        earliest_version=earliest_version,
        completion_version=completion_version,
        rewards=rewards_val,
        num_gen_tokens=2,
        num_generate_calls=1,
        blob_filename=blob_name,
        blob_nbytes=len(blob_bytes) if blob_bytes is not None else 0,
        num_parts=2,
    )
    skeleton_rel = f"server_0/g_{gid}.rskel"
    SkeletonCodec.write_skeleton_file(
        os.path.join(store.committed_dir, skeleton_rel), [part, fin], header
    )
    store.record_buffered(
        gid,
        sample_idx=sample_idx,
        fetch_seq=fetch_seq,
        issue_version=earliest_version,
        skeleton_relative_path=skeleton_rel,
        blob_relative_path=blob_rel,
    )
    if consumed_step is not None:
        store.mark_released([gid], consumed_step=consumed_step)
    return skeleton_rel, blob_rel


def test_persisted_resume_dedup_multi_epoch_overflow_and_commit_gated_cleanup(tmp_path):
    """End-to-end persisted resume: priority release, overflow pause, multi-epoch dedup, commit cleanup."""
    from rlinf.utils.runner_utils import CheckpointManager
    from rlinf.workers.rollout.session_server.disk_store import DiskOffloadCoordinator

    offload_dir = str(tmp_path / "offload")
    ckpt_root = tmp_path / "checkpoints"
    ckpt_step1_data = str(ckpt_root / "global_step_1" / "data")

    # Dataset of 6 samples (rollout_batch_size=2 -> 3 batches per epoch: [0,1], [2,3], [4,5]).
    dataset = _ToyDataset(num_samples=6)

    async def _run():
        # Step 1: Save checkpoint after fetching 1 batch ([0, 1] -> fetched_at_ckpt=2).
        worker1 = RolloutBufferWorker.__new__(RolloutBufferWorker)
        with mock.patch.object(Worker, "__init__", return_value=None):
            RolloutBufferWorker.__init__(
                worker1,
                _persist_cfg(offload_dir, rollout_batch_size=2, max_buffered_groups=4),
                dataset,
            )
        worker1.log_info = mock.MagicMock()
        worker1.log_warning = mock.MagicMock()
        batch0, seq0 = await worker1._fetch_next_batch_with_seq()
        assert batch0["idx"].tolist() == [0, 1]
        assert seq0 == 0
        await worker1.save_checkpoint(ckpt_step1_data)
        assert DiskOffloadCoordinator.read_buffer_cursor(ckpt_step1_data) == 2

        # Seed 6 persisted groups (> max_buffered_groups=4!):
        # - gid 20 (consumed_step=2, fetch_seq=0 < 2 -> step K+1 interrupted batch, released FIRST!)
        # - gid 21 (consumed_step=2, fetch_seq=1 < 2 -> step K+1 interrupted batch, released FIRST!)
        # - gid 10 (buffered, fetch_seq=2 >= 2, sample_idx=2 -> skip ONCE)
        # - gid 11 (buffered, fetch_seq=4 >= 2, sample_idx=4 -> skip TWICE with gid 12!)
        # - gid 12 (buffered, fetch_seq=10 >= 2, sample_idx=4 -> second epoch repeat!)
        # - gid 13 (buffered, fetch_seq=0 < 2, sample_idx=0 -> < fetched_at_ckpt, MUST NOT skip!)
        # Note sample_idx=3 (fetch_seq=3) and sample_idx=5 (fetch_seq=5) were in-flight
        # at crash time -> NOT recovered -> MUST be re-dispatched!
        seed_store = DiskOffloadCoordinator(offload_dir, run_id="seed")
        seed_store.acquire("exp_resume", "osworld", is_resume=False)
        try:
            _write_committed_group(
                seed_store, gid=10, sample_idx=2, fetch_seq=2, blob_bytes=b"A" * 16
            )
            _write_committed_group(
                seed_store, gid=11, sample_idx=4, fetch_seq=4, blob_bytes=b"B" * 16
            )
            _write_committed_group(seed_store, gid=12, sample_idx=4, fetch_seq=10)
            _write_committed_group(seed_store, gid=13, sample_idx=0, fetch_seq=0)
            _write_committed_group(
                seed_store, gid=20, sample_idx=0, fetch_seq=0, blob_bytes=b"C" * 16
            )
            _write_committed_group(
                seed_store, gid=21, sample_idx=1, fetch_seq=1, blob_bytes=b"D" * 16
            )
            seed_store.mark_released([21, 20], consumed_step=2)
        finally:
            seed_store.close()

        # Step 2: Resume fresh worker at global_step=1.
        worker2 = RolloutBufferWorker.__new__(RolloutBufferWorker)
        with mock.patch.object(Worker, "__init__", return_value=None):
            RolloutBufferWorker.__init__(
                worker2,
                _persist_cfg(offload_dir, rollout_batch_size=2, max_buffered_groups=4),
                _ToyDataset(num_samples=6),
            )
        worker2.log_info = mock.MagicMock()
        worker2.log_warning = mock.MagicMock()
        await worker2.load_checkpoint(ckpt_step1_data, start_step=1)
        assert worker2.buffer.total_samples_fetched == 2
        assert worker2.buffer.num_samples_fetched == 0

        partitions = await worker2.initialize_persisted_store(
            experiment_name="exp_resume",
            is_resume=True,
            resume_step=1,
            num_servers=2,
            run_id="resume_run",
        )
        all_entries = [e for part in partitions for e in part]
        assert len(all_entries) == 6
        refs = {
            e.group_id: PayloadRef(
                locator="channel://SessionPayload-0",
                key=e.group_id,
                blob_locator=(
                    f"file://{e.blob_path}" if e.blob_path is not None else None
                ),
                skeleton_relative_path=e.skeleton_relative_path,
                blob_relative_path=e.blob_relative_path,
            )
            for e in all_entries
        }
        restored = await worker2.apply_restored_groups(refs)
        assert restored == 6
        # All 6 restored (> max_buffered_groups=4); next_group_id > max(21); admission paused!
        assert worker2.buffer._buffered_groups() == 6
        assert worker2.buffer.next_group_id == 22
        assert worker2.buffer._admission_block_reason() == "buffer_full"
        # Only fetch_seq >= 2 entered skip counts: {2: 1, 4: 2}.
        assert worker2.buffer.recovered_skip_count == 3

        dataloader_ch = _QueueChannel()
        agent_output_ch = _QueueChannel()
        rollout_ch = _QueueChannel()
        resident = asyncio.create_task(
            worker2.run_continuously(agent_output_ch, dataloader_ch, rollout_ch)
        )
        try:
            # Admission is paused while buffered=6 >= max_buffered_groups=4.
            await asyncio.sleep(0.05)
            assert dataloader_ch._queue.empty()

            # First release (version=1 -> step 2) dispatches interrupted [21, 20] FIRST!
            await worker2.release_batch(version=1)
            d0 = await asyncio.wait_for(rollout_ch._queue.get(), timeout=5)
            d1 = await asyncio.wait_for(rollout_ch._queue.get(), timeout=5)
            assert [d0.group_id, d1.group_id] == [21, 20]
            # Files for step 2 still exist before CheckpointManager commits step 2!
            assert os.path.isfile(
                os.path.join(offload_dir, "committed", "server_0", "g_20.rskel")
            )
            assert os.path.isfile(
                os.path.join(offload_dir, "committed", "server_0", "g_20.rblob")
            )

            # Hook CheckpointManager(on_commit=...) with async actor save + poll().
            committed_steps: list[int] = []
            ckpt_mgr = CheckpointManager(on_commit=committed_steps.append)
            fake_actor = SimpleNamespace(
                save_checkpoint=lambda *a, **kw: SimpleNamespace(wait=lambda: [True]),
                poll_checkpoint=lambda: SimpleNamespace(wait=lambda: [False]),
                wait_checkpoint=lambda: SimpleNamespace(wait=lambda: None),
                close_checkpoint=lambda: SimpleNamespace(wait=lambda: None),
            )
            step2_dir = str(ckpt_root / "global_step_2")
            with ckpt_mgr.begin_save(step2_dir, 2, is_temporary=True) as txn:
                txn.save_worker(fake_actor, "actor")
                await worker2.save_checkpoint(os.path.join(step2_dir, "data"))
            # Async save still in flight -> not committed yet!
            assert ckpt_mgr.poll() is False
            assert committed_steps == []
            assert os.path.isfile(
                os.path.join(offload_dir, "committed", "server_0", "g_21.rblob")
            )

            # Now async save finishes -> _commit(2) fires callback -> GC removes [20, 21]!
            fake_actor.poll_checkpoint = lambda: SimpleNamespace(wait=lambda: [True])
            assert ckpt_mgr.poll() is True
            assert committed_steps == [2]
            gc_count = await worker2.on_checkpoint_committed(2)
            assert gc_count == 2
            for gid in (20, 21):
                assert not os.path.exists(
                    os.path.join(offload_dir, "committed", "server_0", f"g_{gid}.rskel")
                )
                assert not os.path.exists(
                    os.path.join(offload_dir, "committed", "server_0", f"g_{gid}.rblob")
                )
            # Unreleased groups (10..13) remain untouched on disk!
            assert os.path.isfile(
                os.path.join(offload_dir, "committed", "server_0", "g_10.rskel")
            )
            assert os.path.isfile(
                os.path.join(offload_dir, "committed", "server_0", "g_10.rblob")
            )

            # Drain one more batch so buffered drops from 4 -> 2 < max_buffered_groups=4,
            # allowing admission to resume and exercise multi-epoch dedup!
            await worker2.release_batch(version=2)
            d2 = await asyncio.wait_for(rollout_ch._queue.get(), timeout=5)
            d3 = await asyncio.wait_for(rollout_ch._queue.get(), timeout=5)
            assert [d2.group_id, d3.group_id] == [10, 11]

            # Admission can now issue 2 prompts (buffered=2, max_buffered=4).
            # Next dataloader batches after [0, 1] are:
            #   Epoch 1: [2 (skip 1->0), 3 (ISSUE!)], [4 (skip 2->1), 5 (ISSUE!)]
            req_a = await asyncio.wait_for(dataloader_ch._queue.get(), timeout=5)
            req_b = await asyncio.wait_for(dataloader_ch._queue.get(), timeout=5)
            assert req_a.group_ids == [22]
            assert req_b.group_ids == [23]
            assert req_a.answers == ["a3"]
            assert req_b.answers == ["a5"]

            # Free remaining 2 buffered groups so admission runs into Epoch 2!
            await worker2.release_batch(version=3)
            await asyncio.wait_for(rollout_ch._queue.get(), timeout=5)
            await asyncio.wait_for(rollout_ch._queue.get(), timeout=5)

            # Also discard 22 and 23 to open 2 more slots for Epoch 2 ([0, 1, 2, 3, 4(skip 1->0), 5]).
            agent_output_ch.put(DiscardedGroup(group_id=22, reason="abort"))
            agent_output_ch.put(DiscardedGroup(group_id=23, reason="abort"))
            epoch2_answers = []
            for _ in range(4):
                req = await asyncio.wait_for(dataloader_ch._queue.get(), timeout=5)
                epoch2_answers.append(req.answers[0])
            # Epoch 2 yields 0 (NOT skipped despite gid 13 having fetch_seq=0 < 2!), 1, 2 (credit exhausted!), 3!
            assert epoch2_answers == ["a0", "a1", "a2", "a3"]

            # Free 2 slots so Epoch 2 pulls [4 (skip 1->0), 5 (ISSUE!)] then Epoch 3 pulls [0, 1, 2, 3, 4 (ISSUE!)].
            for gid in range(24, 28):
                agent_output_ch.put(DiscardedGroup(group_id=gid, reason="abort"))
            next_answers = []
            for _ in range(4):
                req = await asyncio.wait_for(dataloader_ch._queue.get(), timeout=5)
                next_answers.append(req.answers[0])
            # 4 was skipped a second time; 5 was issued; Epoch 3 starts with 0, 1, 2!
            assert next_answers == ["a5", "a0", "a1", "a2"]
            assert worker2.buffer.recovered_skip_count == 0
        finally:
            await worker2.stop()
            await asyncio.wait_for(resident, timeout=5)

    asyncio.run(_run())


def test_persisted_resume_missing_cursor_degrades_cleanly(tmp_path):
    """Legacy checkpoint with data.pt but no buffer_cursor.json clears stale files safely."""
    from rlinf.workers.rollout.session_server.disk_store import DiskOffloadCoordinator

    offload_dir = str(tmp_path / "offload_legacy")
    ckpt_dir = str(tmp_path / "legacy_ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)

    async def _run():
        # Write a legacy data.pt without buffer_cursor.json.
        tmp_buf = RolloutBuffer(_cfg(rollout_batch_size=2), _ToyDataset(8))
        torch.save(tmp_buf.dataloader.state_dict(), os.path.join(ckpt_dir, "data.pt"))

        seed = DiskOffloadCoordinator(offload_dir, run_id="seed")
        seed.acquire("exp_legacy", "osworld", is_resume=False)
        _write_committed_group(
            seed, gid=5, sample_idx=0, fetch_seq=0, blob_bytes=b"X" * 16
        )
        seed.close()

        worker = RolloutBufferWorker.__new__(RolloutBufferWorker)
        with mock.patch.object(Worker, "__init__", return_value=None):
            RolloutBufferWorker.__init__(
                worker,
                _persist_cfg(offload_dir, rollout_batch_size=2),
                _ToyDataset(8),
            )
        worker.log_info = mock.MagicMock()
        worker.log_warning = mock.MagicMock()
        await worker.load_checkpoint(ckpt_dir, start_step=1)
        partitions = await worker.initialize_persisted_store(
            experiment_name="exp_legacy",
            is_resume=True,
            resume_step=1,
            num_servers=1,
            run_id="resume_legacy",
        )
        try:
            assert partitions == [[]]
            worker.log_warning.assert_called_once()
            assert os.listdir(os.path.join(offload_dir, "committed", "server_0")) == []
        finally:
            await worker.stop()

    asyncio.run(_run())


def test_persisted_drops_unlink_committed_files_immediately(tmp_path):
    """Equal-reward receive drops and stale release drops immediately delete committed files."""

    offload_dir = str(tmp_path / "offload_drops")

    class _FakePayloadChannel:
        name = "SessionPayload-0"

        def __init__(self):
            self.removed_keys: list[int] = []

        def remove_key(self, key, async_op=False):
            self.removed_keys.append(key)

            async def _wait():
                return None

            return mock.MagicMock(async_wait=_wait)

    async def _run():
        worker = RolloutBufferWorker.__new__(RolloutBufferWorker)
        with mock.patch.object(Worker, "__init__", return_value=None):
            RolloutBufferWorker.__init__(
                worker,
                _persist_cfg(
                    offload_dir,
                    rollout_batch_size=2,
                    reject_equal_reward=True,
                    max_actor_accept_staleness=1,
                ),
                _ToyDataset(16),
            )
        worker.log_info = mock.MagicMock()
        worker.log_warning = mock.MagicMock()
        worker.buffer.set_loaded_versions({0: 1})
        await worker.initialize_persisted_store(
            experiment_name="exp_drops",
            is_resume=False,
            resume_step=0,
            num_servers=1,
            run_id="drop_run",
        )

        payload_ch = _FakePayloadChannel()
        dataloader_ch = _QueueChannel()
        agent_output_ch = _QueueChannel()
        rollout_ch = _QueueChannel()
        resident = asyncio.create_task(
            worker.run_continuously(
                agent_output_ch,
                dataloader_ch,
                rollout_ch,
                payload_channels=[payload_ch],
            )
        )
        try:
            for _ in range(3):
                await asyncio.wait_for(dataloader_ch._queue.get(), timeout=5)
            server_dir = os.path.join(offload_dir, "committed", "server_0")
            os.makedirs(server_dir, exist_ok=True)

            # Group 0: equal reward -> dropped at receive time, files unlinked immediately!
            skel0 = os.path.join(server_dir, "g_0.rskel")
            blob0 = os.path.join(server_dir, "g_0.rblob")
            open(skel0, "wb").write(b"skel0")
            open(blob0, "wb").write(b"blob0")
            agent_output_ch.put(
                GroupMetadata(
                    group_id=0,
                    task_name="osworld",
                    rewards=[1.0, 1.0],
                    earliest_version=1,
                    completion_version=1,
                    num_gen_tokens=4,
                    num_generate_calls=1,
                    payload_ref=PayloadRef(
                        locator="channel://SessionPayload-0",
                        key=0,
                        blob_locator=None,
                        skeleton_relative_path="server_0/g_0.rskel",
                        blob_relative_path="server_0/g_0.rblob",
                    ),
                )
            )
            # Group 1 (version 1) and Group 2 (version 5): both buffered so
            # rollout_batch_size=2 triggers _dispatch_release at version=5,
            # dropping stale Group 1 immediately while keeping fresh Group 2.
            skel1 = os.path.join(server_dir, "g_1.rskel")
            blob1 = os.path.join(server_dir, "g_1.rblob")
            open(skel1, "wb").write(b"skel1")
            open(blob1, "wb").write(b"blob1")
            agent_output_ch.put(
                GroupMetadata(
                    group_id=1,
                    task_name="osworld",
                    rewards=[1.0, 0.0],
                    earliest_version=1,
                    completion_version=1,
                    num_gen_tokens=4,
                    num_generate_calls=1,
                    payload_ref=PayloadRef(
                        locator="channel://SessionPayload-0",
                        key=1,
                        blob_locator=f"file://{blob1}",
                        skeleton_relative_path="server_0/g_1.rskel",
                        blob_relative_path="server_0/g_1.rblob",
                    ),
                )
            )
            skel2 = os.path.join(server_dir, "g_2.rskel")
            open(skel2, "wb").write(b"skel2")
            agent_output_ch.put(
                GroupMetadata(
                    group_id=2,
                    task_name="osworld",
                    rewards=[1.0, 0.0],
                    earliest_version=5,
                    completion_version=5,
                    num_gen_tokens=4,
                    num_generate_calls=1,
                    payload_ref=PayloadRef(
                        locator="channel://SessionPayload-0",
                        key=2,
                        blob_locator=None,
                        skeleton_relative_path="server_0/g_2.rskel",
                        blob_relative_path=None,
                    ),
                )
            )
            await asyncio.sleep(0.1)
            assert not os.path.exists(skel0)
            assert not os.path.exists(blob0)
            assert os.path.isfile(skel1) and os.path.isfile(blob1)
            assert os.path.isfile(skel2)

            # Release at version=5 makes group 1 stale (5 - 1 > 1) -> unlinked immediately!
            await worker.release_batch(version=5)
            await asyncio.sleep(0.05)
            assert not os.path.exists(skel1)
            assert not os.path.exists(blob1)
            assert os.path.isfile(skel2)
            assert sorted(payload_ch.removed_keys) == [0, 1]
        finally:
            await worker.stop()
            await asyncio.wait_for(resident, timeout=5)

    asyncio.run(_run())


def test_persisted_concurrent_receive_release_shrunk_batch_and_epoch_ckpt(tmp_path):
    """Covers review regressions: receive/release race, shrunk batch cleanup safety, epoch-wrap save_checkpoint, step-0 auto-resume, and non-negative skip log."""
    from rlinf.workers.rollout.session_server.disk_store import DiskOffloadCoordinator

    async def _run():
        # 1. Causal ordering: record_buffered completes BEFORE record_result so a
        #    concurrent release_batch() cannot skip mark_released() and leak group 1.
        offload_race = str(tmp_path / "race_offload")
        worker = RolloutBufferWorker.__new__(RolloutBufferWorker)
        with mock.patch.object(Worker, "__init__", return_value=None):
            RolloutBufferWorker.__init__(
                worker,
                _persist_cfg(offload_race, rollout_batch_size=2),
                _ToyDataset(8),
            )
        worker.log_info = mock.MagicMock()
        worker.log_warning = mock.MagicMock()
        await worker.initialize_persisted_store(
            experiment_name="exp_race",
            is_resume=False,
            resume_step=0,
            num_servers=1,
            run_id="race_run",
        )
        orig_record_buffered = worker._disk_coordinator.record_buffered
        entered_record = asyncio.Event()
        release_gate = asyncio.Event()
        loop = asyncio.get_running_loop()

        def _slow_record_buffered(gid, **kwargs):
            if gid == 1:
                loop.call_soon_threadsafe(entered_record.set)
                # Hold thread briefly so release_batch() runs while _run_receive awaits.
                import time

                time.sleep(0.05)
            return orig_record_buffered(gid, **kwargs)

        worker._disk_coordinator.record_buffered = _slow_record_buffered
        dl_ch = _QueueChannel()
        out_ch = _QueueChannel()
        rollout_ch = _QueueChannel()
        resident = asyncio.create_task(
            worker.run_continuously(out_ch, dl_ch, rollout_ch)
        )
        try:
            for _ in range(2):
                await asyncio.wait_for(dl_ch._queue.get(), timeout=5)
            srv_dir = os.path.join(offload_race, "committed", "server_0")
            os.makedirs(srv_dir, exist_ok=True)
            for gid in (0, 1):
                open(os.path.join(srv_dir, f"g_{gid}.rskel"), "wb").write(b"s")
                open(os.path.join(srv_dir, f"g_{gid}.rblob"), "wb").write(b"b")
                out_ch.put(
                    GroupMetadata(
                        group_id=gid,
                        task_name="wrong_producer_task_ignored",
                        rewards=[1.0, 0.0],
                        earliest_version=0,
                        completion_version=0,
                        num_gen_tokens=2,
                        num_generate_calls=1,
                        payload_ref=PayloadRef(
                            locator="channel://SessionPayload-0",
                            key=gid,
                            skeleton_relative_path=f"server_0/g_{gid}.rskel",
                            blob_relative_path=f"server_0/g_{gid}.rblob",
                        ),
                    )
                )
            await asyncio.wait_for(entered_record.wait(), timeout=5)
            # Request release while gid=1 is still inside _record_persisted_buffered.
            await worker.release_batch(version=0)
            d0 = await asyncio.wait_for(rollout_ch._queue.get(), timeout=5)
            d1 = await asyncio.wait_for(rollout_ch._queue.get(), timeout=5)
            assert sorted([d0.group_id, d1.group_id]) == [0, 1]
            # Both groups must be cleaned up on step 1 commit (0 leaks!).
            assert await worker.on_checkpoint_committed(1) == 2
            assert os.listdir(srv_dir) == []
        finally:
            release_gate.set()
            await worker.stop()
            await asyncio.wait_for(resident, timeout=5)

        # 2. Restoring 4 groups that had consumed_step=2 into a shrunk batch size (2):
        #    committing step 2 must ONLY delete [10, 11] and preserve buffered [12, 13]!
        #    Also verify save_checkpoint logs non-negative skip count after resume.
        offload_shrink = str(tmp_path / "shrink_offload")
        ckpt_dir = str(tmp_path / "shrink_ckpt")
        os.makedirs(ckpt_dir, exist_ok=True)
        seed_buf = RolloutBuffer(_cfg(rollout_batch_size=2), _ToyDataset(8))
        torch.save(seed_buf.dataloader.state_dict(), os.path.join(ckpt_dir, "data.pt"))
        DiskOffloadCoordinator.write_buffer_cursor(ckpt_dir, 4)

        seed = DiskOffloadCoordinator(offload_shrink, run_id="seed_shrink")
        seed.acquire("exp_shrink", "osworld", is_resume=False)
        for gid in (10, 11, 12, 13):
            _write_committed_group(
                seed,
                gid=gid,
                sample_idx=gid - 10,
                fetch_seq=gid - 10,
                blob_bytes=b"Z" * 16,
            )
        seed.mark_released([10, 11, 12, 13], consumed_step=2)
        seed.close()

        worker_s = RolloutBufferWorker.__new__(RolloutBufferWorker)
        with mock.patch.object(Worker, "__init__", return_value=None):
            RolloutBufferWorker.__init__(
                worker_s,
                _persist_cfg(
                    offload_shrink, rollout_batch_size=2, max_buffered_groups=4
                ),
                _ToyDataset(8),
            )
        worker_s.log_info = mock.MagicMock()
        worker_s.log_warning = mock.MagicMock()
        await worker_s.load_checkpoint(ckpt_dir, start_step=1)
        parts = await worker_s.initialize_persisted_store(
            experiment_name="exp_shrink",
            is_resume=True,
            resume_step=1,
            num_servers=1,
            run_id="resume_shrink",
        )
        entries = parts[0]
        assert [e.group_id for e in entries] == [10, 11, 12, 13]
        refs = {
            e.group_id: PayloadRef(
                locator="channel://SessionPayload-0",
                key=e.group_id,
                blob_locator=f"file://{e.blob_path}",
                skeleton_relative_path=e.skeleton_relative_path,
                blob_relative_path=e.blob_relative_path,
            )
            for e in entries
        }
        assert await worker_s.apply_restored_groups(refs) == 4
        # Also verify pruning behavior if a corrupt entry is omitted from payload_refs
        # and verify save_checkpoint skip count is 0 (never negative) after releasing [10, 11].
        worker_s._rollout_channel = _QueueChannel()
        await worker_s.release_batch(version=1)
        assert await worker_s.on_checkpoint_committed(2) == 2
        srv_shrink = os.path.join(offload_shrink, "committed", "server_0")
        assert sorted(os.listdir(srv_shrink)) == [
            "g_12.rblob",
            "g_12.rskel",
            "g_13.rblob",
            "g_13.rskel",
        ]
        step2_data = str(tmp_path / "shrink_ckpt_step2")
        worker_s.log_info.reset_mock()
        await worker_s.save_checkpoint(step2_data)
        log_msg = worker_s.log_info.call_args[0][0]
        assert "skip 0 prompts" in log_msg
        await worker_s.stop()

        # 3. Step-1 preemption under resume_dir="auto" (0 checkpoints committed):
        #    same-experiment step-0 groups recover cleanly while explicit fresh fails fast!
        offload_step0 = str(tmp_path / "step0_auto")
        seed0 = DiskOffloadCoordinator(offload_step0, run_id="seed0")
        seed0.acquire("exp_step0", "osworld", is_resume=False)
        _write_committed_group(
            seed0,
            gid=0,
            sample_idx=0,
            fetch_seq=0,
            earliest_version=0,
            completion_version=0,
            blob_bytes=b"0" * 16,
        )
        seed0.close()

        worker_fresh = RolloutBufferWorker.__new__(RolloutBufferWorker)
        with mock.patch.object(Worker, "__init__", return_value=None):
            RolloutBufferWorker.__init__(
                worker_fresh,
                _persist_cfg(offload_step0, rollout_batch_size=2),
                _ToyDataset(8),
            )
        worker_fresh.log_info = mock.MagicMock()
        worker_fresh.log_warning = mock.MagicMock()
        with pytest.raises(ValueError, match="Fresh run cannot start"):
            await worker_fresh.initialize_persisted_store(
                experiment_name="exp_step0",
                is_resume=False,
                resume_step=0,
                num_servers=1,
                run_id="fresh_fail",
                allow_step0_auto_resume=False,
            )

        parts0 = await worker_fresh.initialize_persisted_store(
            experiment_name="exp_step0",
            is_resume=False,
            resume_step=0,
            num_servers=1,
            run_id="auto_step0",
            allow_step0_auto_resume=True,
        )
        assert [e.group_id for e in parts0[0]] == [0]
        await worker_fresh.stop()

        # 4. save_checkpoint across an epoch boundary waits for the full
        #    _fetch_next_batch_with_seq task so data.pt and buffer_cursor.json agree!
        epoch_ckpt = str(tmp_path / "epoch_ckpt")
        worker_e = RolloutBufferWorker.__new__(RolloutBufferWorker)
        with mock.patch.object(Worker, "__init__", return_value=None):
            RolloutBufferWorker.__init__(
                worker_e, _cfg(rollout_batch_size=2), _ToyDataset(2)
            )
        worker_e.log_info = mock.MagicMock()
        worker_e.log_warning = mock.MagicMock()
        # Consume the single batch in epoch 1 so the next fetch crosses the epoch boundary.
        b0, _ = await worker_e._fetch_next_batch_with_seq()
        assert b0["idx"].tolist() == [0, 1]

        orig_run_fetch = worker_e._run_fetch
        fetch_calls = 0

        async def _slow_second_fetch(fn):
            nonlocal fetch_calls
            fetch_calls += 1
            if fetch_calls == 2:
                await asyncio.sleep(0.05)
            return await orig_run_fetch(fn)

        worker_e._run_fetch = _slow_second_fetch
        fetch_task = asyncio.create_task(worker_e._fetch_next_batch_with_seq())
        worker_e._pending_fetch = fetch_task
        try:
            await asyncio.sleep(0.01)
            await worker_e.save_checkpoint(epoch_ckpt)
            assert fetch_task.done()
            assert DiskOffloadCoordinator.read_buffer_cursor(epoch_ckpt) == 4
        finally:
            if worker_e._pending_fetch is fetch_task:
                worker_e._pending_fetch = None

    asyncio.run(_run())
