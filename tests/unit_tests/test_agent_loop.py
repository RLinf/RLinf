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

"""Unit tests for the agent loop worker and the async agent runner.

Covers `run_agentloop_rollout_continuously` (stop exit, error propagation,
in-flight cancellation, metric records on the metric channel), the
multi-turn rollout's per-turn version collection, the loop's idle-time
accounting, and the runner's metric drain/aggregation. No Ray, sglang, or
Megatron is launched; the tests importing the runner or the Megatron actor
skip when those are absent.
"""

import asyncio
from types import SimpleNamespace
from unittest import mock

import pytest
from omegaconf import OmegaConf

from rlinf.data.schema import DiscardedGroup
from rlinf.workers.agent.agent_loop import (
    AgentLoopWorker,
    GroupDiscarded,
    MultiAgentLoopWorker,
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


def _make_worker() -> AgentLoopWorker:
    """An AgentLoopWorker with the loop state but no Worker init."""
    worker = AgentLoopWorker.__new__(AgentLoopWorker)
    worker.session_proxy = None
    worker._agentloop_task = None
    worker._agent_metric_channel = None
    worker._producer_error = None
    worker._inflight_groups = set()
    worker.log_error = mock.MagicMock()
    return worker


def _request(n_groups=1, group_size=2, group_ids=None, task_names=None):
    """A RolloutRequest double: n_groups (input_ids, answer) pairs."""
    return SimpleNamespace(
        input_ids=[[1, 2] for _ in range(n_groups)],
        answers=[f"a{i}" for i in range(n_groups)],
        n=group_size,
        group_ids=group_ids,
        task_names=task_names,
    )


def _make_group_worker(worker_cls=AgentLoopWorker):
    """A group-method worker: enough state to build one group result."""
    worker = worker_cls.__new__(worker_cls)
    worker.session_proxy = None
    worker.print_outputs = False
    worker.return_logprobs = False
    worker.cfg = OmegaConf.create(
        {
            "data": {
                "rollout_batch_size": 4,
                "shuffle": False,
                "num_workers": 0,
                "seed": 1,
                "max_prompt_length": 8,
            },
            "runner": {"seq_length": 16},
            "algorithm": {
                "group_size": 2,
                "max_num_gen_batches": 1,
            },
        }
    )
    return worker


async def _single_query_output(input_ids):
    """One finished single-turn trajectory for the base group method."""
    return SimpleNamespace(
        prompt_ids=[1, 2],
        prompt_text="p",
        response_ids=[3],
        response_text="r",
        response_mask=None,
        response_logprobs=None,
        trace_prints=[],
    )


class _NullContext:
    """A context manager standing in for the worker timer."""

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class TestGetAgentMetrics:
    """Draining the metric channel: only the None bucket is aggregated."""

    @staticmethod
    def _make_runner():
        pytest.importorskip("megatron.core")
        from rlinf.runners.async_agent_runner import AsyncAgentRunner

        runner = AsyncAgentRunner.__new__(AsyncAgentRunner)
        runner.agent_metric_channel = _QueueChannel()
        return runner

    def test_drains_and_aggregates(self):
        runner = self._make_runner()
        channel = runner.agent_metric_channel
        channel.put({"bucket": None, "metrics": {"__sum__/turns": 1}})
        channel.put({"bucket": None, "metrics": {"__sum__/turns": 2}})
        assert runner.get_agent_metrics() == {"turns": 3}

    def test_drain_empty_channel_returns_empty(self):
        runner = self._make_runner()
        assert runner.get_agent_metrics() == {}
        # Draining must clear the channel: the second call sees no records.
        runner.agent_metric_channel.put(
            {"bucket": None, "metrics": {"__sum__/turns": 1}}
        )
        assert runner.get_agent_metrics() == {"turns": 1}
        assert runner.get_agent_metrics() == {}

    def test_records_with_other_buckets_are_ignored(self):
        runner = self._make_runner()
        runner.agent_metric_channel.put({"bucket": 4, "metrics": {"__sum__/a": 1}})
        runner.agent_metric_channel.put({"bucket": None, "metrics": {"__sum__/a": 2}})
        assert runner.get_agent_metrics() == {"a": 2}


class TestRunAgentloopRolloutContinuously:
    """The continuous agent loop: stop, errors, in-flight cancellation."""

    def test_groups_run_and_metrics_reach_the_channel(self):
        """Groups run; each puts one {"bucket": None, "metrics": ...} record."""

        async def run():
            worker = _make_worker()
            in_channel = _QueueChannel()
            out_channel = _QueueChannel()
            metric_channel = _QueueChannel()
            calls = []

            async def _group(
                input_ids,
                answer,
                group_size,
                output_channel,
                group_id,
                task_name=None,
            ):
                calls.append((answer, group_size, task_name))
                return {"__sum__/turns": 1}

            worker.run_agentloop_rollout_group = _group
            continuously = asyncio.create_task(
                worker.run_agentloop_rollout_continuously(
                    in_channel, out_channel, metric_channel
                )
            )
            in_channel.put(
                _request(n_groups=2, group_size=3, task_names=["searchr1", "searchr1"])
            )
            while metric_channel._queue.qsize() < 2:
                await asyncio.sleep(0.01)
            # Drain the records; empty-metric groups put nothing.
            records = [metric_channel.get_nowait() for _ in range(2)]
            assert all(record["bucket"] is None for record in records)
            assert [record["metrics"] for record in records] == [
                {"__sum__/turns": 1},
                {"__sum__/turns": 1},
            ]
            worker.stop()
            await asyncio.wait_for(continuously, timeout=5)

            # Each group got its task name by index from the request.
            assert calls == [("a0", 3, "searchr1"), ("a1", 3, "searchr1")]

        asyncio.run(run())

    def test_stop_returns_the_loop_even_when_blocked_on_get(self):
        """stop() cancels the loop also while it waits on the channel get."""

        async def run():
            worker = _make_worker()
            in_channel = _QueueChannel()
            continuously = asyncio.create_task(
                worker.run_agentloop_rollout_continuously(
                    in_channel, _QueueChannel(), _QueueChannel()
                )
            )
            await asyncio.sleep(0.05)
            assert not continuously.done()
            worker.stop()
            await asyncio.wait_for(continuously, timeout=5)

        asyncio.run(run())

    def test_group_failure_is_reraised_by_the_loop(self):
        """A group failure logs and makes the loop raise the group's error."""

        async def run():
            worker = _make_worker()
            in_channel = _QueueChannel()
            boom = RuntimeError("group exploded")

            async def _group(
                input_ids,
                answer,
                group_size,
                output_channel,
                group_id,
                task_name=None,
            ):
                raise boom

            worker.run_agentloop_rollout_group = _group
            continuously = asyncio.create_task(
                worker.run_agentloop_rollout_continuously(
                    in_channel, _QueueChannel(), _QueueChannel()
                )
            )
            in_channel.put(_request())
            try:
                await asyncio.wait_for(continuously, timeout=5)
                raise AssertionError("expected the continuous loop to raise")
            except RuntimeError as e:
                assert e is boom
            worker.log_error.assert_called_once()

        asyncio.run(run())

    def test_inflight_groups_cancelled_on_stop(self):
        """stop cancels in-flight groups instead of leaving them running."""

        async def run():
            worker = _make_worker()
            in_channel = _QueueChannel()
            cancelled = asyncio.Event()

            async def _group(
                input_ids,
                answer,
                group_size,
                output_channel,
                group_id,
                task_name=None,
            ):
                try:
                    await asyncio.sleep(60)
                except asyncio.CancelledError:
                    cancelled.set()
                    raise
                return {}

            worker.run_agentloop_rollout_group = _group
            continuously = asyncio.create_task(
                worker.run_agentloop_rollout_continuously(
                    in_channel, _QueueChannel(), _QueueChannel()
                )
            )
            in_channel.put(_request())
            await asyncio.sleep(0.05)
            assert worker.num_inflight_groups() == 1
            worker.stop()
            await asyncio.wait_for(continuously, timeout=5)
            await asyncio.wait_for(cancelled.wait(), timeout=5)

        asyncio.run(run())

    def test_empty_metrics_not_put(self):
        """A group returning None or {} puts no record on the channel."""

        async def run():
            worker = _make_worker()
            in_channel = _QueueChannel()
            metric_channel = _QueueChannel()

            async def _group(
                input_ids,
                answer,
                group_size,
                output_channel,
                group_id,
                task_name=None,
            ):
                return None if answer == "a0" else {}

            worker.run_agentloop_rollout_group = _group
            continuously = asyncio.create_task(
                worker.run_agentloop_rollout_continuously(
                    in_channel, _QueueChannel(), metric_channel
                )
            )
            in_channel.put(_request(n_groups=2))
            await asyncio.sleep(0.05)
            assert metric_channel._queue.empty()
            worker.stop()
            await asyncio.wait_for(continuously, timeout=5)

        asyncio.run(run())

    def test_group_ids_reach_the_group_tasks(self):
        """Each (input_ids, answer) pair gets its request's group id."""

        async def run():
            worker = _make_worker()
            in_channel = _QueueChannel()
            out_channel = _QueueChannel()
            seen = []

            async def _group(
                input_ids,
                answer,
                group_size,
                output_channel,
                group_id,
                task_name=None,
            ):
                seen.append((answer, group_id))
                return {}

            worker.run_agentloop_rollout_group = _group
            continuously = asyncio.create_task(
                worker.run_agentloop_rollout_continuously(
                    in_channel, out_channel, _QueueChannel()
                )
            )
            in_channel.put(_request(n_groups=2, group_ids=[7, 3]))
            while len(seen) < 2:
                await asyncio.sleep(0.01)
            worker.stop()
            await asyncio.wait_for(continuously, timeout=5)

            assert seen == [("a0", 7), ("a1", 3)]

        asyncio.run(run())

    def test_requests_without_group_ids_pass_none(self):
        """Synchronous-style requests carry no group ids; groups get None."""

        async def run():
            worker = _make_worker()
            in_channel = _QueueChannel()
            seen = []

            async def _group(
                input_ids,
                answer,
                group_size,
                output_channel,
                group_id,
                task_name=None,
            ):
                seen.append(group_id)
                return {}

            worker.run_agentloop_rollout_group = _group
            continuously = asyncio.create_task(
                worker.run_agentloop_rollout_continuously(
                    in_channel, _QueueChannel(), _QueueChannel()
                )
            )
            in_channel.put(_request(n_groups=2))
            while len(seen) < 2:
                await asyncio.sleep(0.01)
            worker.stop()
            await asyncio.wait_for(continuously, timeout=5)

            assert seen == [None, None]

        asyncio.run(run())


class TestGroupDiscarded:
    """GroupDiscarded turns into a discard record; other errors stay fatal."""

    @staticmethod
    def _make_group_worker():
        from rlinf.workers.agent.agent_loop import AgentLoopWorker

        worker = AgentLoopWorker.__new__(AgentLoopWorker)
        worker.session_proxy = None
        worker.print_outputs = False
        worker.return_logprobs = False
        worker.cfg = OmegaConf.create(
            {
                "data": {
                    "rollout_batch_size": 4,
                    "shuffle": False,
                    "num_workers": 0,
                    "seed": 1,
                    "max_prompt_length": 8,
                },
                "runner": {"seq_length": 16},
                "algorithm": {
                    "group_size": 2,
                    "max_num_gen_batches": 1,
                },
            }
        )
        return worker

    def test_discard_puts_a_record_and_the_group_ends_normally(self):
        """A GroupDiscarded with a group id yields a DiscardedGroup."""

        async def run():
            worker = self._make_group_worker()
            out_channel = _QueueChannel()

            async def _query(input_ids):
                raise GroupDiscarded("reward_rule_failed")

            worker.run_one_query = _query
            await worker.run_agentloop_rollout_group(
                input_ids=[1, 2],
                answer="a",
                group_size=2,
                output_channel=out_channel,
                group_id=9,
                task_name="searchr1",
            )
            record = out_channel.get_nowait()
            assert isinstance(record, DiscardedGroup)
            assert record.group_id == 9
            assert record.reason == "reward_rule_failed"

        asyncio.run(run())

    def test_discard_cancels_the_siblings(self):
        """A discarded trajectory cancels the group's remaining ones."""

        async def run():
            worker = self._make_group_worker()
            out_channel = _QueueChannel()
            cancelled = asyncio.Event()
            calls = 0

            async def _query(input_ids):
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise GroupDiscarded("reward_rule_failed")
                try:
                    await asyncio.sleep(60)
                except asyncio.CancelledError:
                    cancelled.set()
                    raise

            worker.run_one_query = _query
            await worker.run_agentloop_rollout_group(
                input_ids=[1, 2],
                answer="a",
                group_size=3,
                output_channel=out_channel,
                group_id=4,
            )
            record = out_channel.get_nowait()
            assert record.group_id == 4
            assert cancelled.is_set()

        asyncio.run(run())

    def test_discard_without_group_id_is_fatal(self):
        """Synchronous callers get the exception, not a record."""

        async def run():
            worker = self._make_group_worker()
            out_channel = _QueueChannel()

            async def _query(input_ids):
                raise GroupDiscarded("reward_rule_failed")

            worker.run_one_query = _query
            try:
                await worker.run_agentloop_rollout_group(
                    input_ids=[1, 2],
                    answer="a",
                    group_size=2,
                    output_channel=out_channel,
                )
                raise AssertionError("expected the exception to propagate")
            except GroupDiscarded as e:
                assert e.reason == "reward_rule_failed"
            assert out_channel._queue.empty()

        asyncio.run(run())

    def test_other_errors_are_fatal(self):
        """A plain failure of one query ends the group with that error."""

        async def run():
            worker = self._make_group_worker()
            out_channel = _QueueChannel()
            boom = RuntimeError("tool call failed")

            async def _query(input_ids):
                raise boom

            worker.run_one_query = _query
            try:
                await worker.run_agentloop_rollout_group(
                    input_ids=[1, 2],
                    answer="a",
                    group_size=2,
                    output_channel=out_channel,
                    group_id=4,
                )
                raise AssertionError("expected the exception to propagate")
            except RuntimeError as e:
                assert e is boom
            assert out_channel._queue.empty()

        asyncio.run(run())


class TestRunnerConstruction:
    """The runner's placement requirement at construction."""

    def test_hybrid_placement_rejected(self):
        """A placement that is neither disaggregated nor collocated fails construction."""
        pytest.importorskip("megatron.core")
        from omegaconf import DictConfig

        from rlinf.runners.async_agent_runner import AsyncAgentRunner

        placement = SimpleNamespace(
            is_disaggregated=False,
            is_collocated=False,
            placement_mode=SimpleNamespace(name="HYBRID"),
        )
        cfg = DictConfig({"algorithm": {"recompute_logprobs": False}})
        try:
            AsyncAgentRunner(
                cfg,
                placement,
                train_dataset=None,
                val_dataset=None,
                rollout=None,
                inference=None,
                actor=None,
                reward=None,
                agent_loop=None,
                rollout_buffer=object(),
            )
            raise AssertionError("expected construction to fail")
        except AssertionError as e:
            assert "disaggregated or collocated" in str(e)

    def test_collocated_placement_passes_placement_guard(self):
        """Collocated placement passes the placement check and reaches later guards."""
        pytest.importorskip("megatron.core")
        from omegaconf import DictConfig

        from rlinf.runners.async_agent_runner import AsyncAgentRunner

        placement = SimpleNamespace(
            is_disaggregated=False,
            is_collocated=True,
            placement_mode=SimpleNamespace(name="COLLOCATED"),
        )
        cfg = DictConfig({"algorithm": {"recompute_logprobs": False}})
        try:
            AsyncAgentRunner(
                cfg,
                placement,
                train_dataset=None,
                val_dataset=None,
                rollout=None,
                inference=None,
                actor=None,
                reward=object(),
                agent_loop=None,
                rollout_buffer=object(),
            )
            raise AssertionError("expected reward guard to fail")
        except AssertionError as e:
            assert "reward workers" in str(e)


class TestSyncWeightsInstanceSubset:
    """Weight syncs currently cover every rollout instance."""

    def test_instance_subset_rejected(self):
        """Passing instance ids fails: the actor pushes to all instances."""
        pytest.importorskip("megatron.core")
        from rlinf.runners.async_agent_runner import AsyncAgentRunner

        runner = AsyncAgentRunner.__new__(AsyncAgentRunner)
        try:
            runner._sync_weights_for_instances(version=0, instance_ids={0})
            raise AssertionError("expected the sync to fail")
        except AssertionError as e:
            assert "subset" in str(e)


def _single_turn_output(
    version_start: int | None,
    version_end: int | None,
    not_training: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_ids=[1, 2],
        response_ids=[3],
        response_logprobs=[0.5],
        is_end=True,
        reward_score=0.0,
        extra_fields={"not_training": not_training},
        version_start=version_start,
        version_end=version_end,
    )


def _make_multi_worker():
    worker = MultiAgentLoopWorker.__new__(MultiAgentLoopWorker)
    worker.session_proxy = None
    worker.print_outputs = False
    worker.return_logprobs = True
    return worker


class TestGetRolloutResultVersions:
    """MultiAgentLoopWorker.get_rollout_result collects per-turn versions."""

    @staticmethod
    def _get_rollout_result(turns_per_task):
        worker = _make_multi_worker()
        task_results = [
            SimpleNamespace(single_turn_outputs=turns, trace_prints=[])
            for turns in turns_per_task
        ]
        return worker.get_rollout_result(
            task_results, None, None, None, extra_fields_train={}
        )

    def test_versions_written_and_aligned(self):
        result = self._get_rollout_result(
            [
                [
                    _single_turn_output(5, 5),
                    _single_turn_output(5, 6),
                ],
                [_single_turn_output(6, 6)],
            ]
        )
        assert result.version_start == [5, 5, 6]
        assert result.version_end == [5, 6, 6]
        assert len(result.version_start) == result.num_sequence

    def test_not_training_turns_skipped_stay_aligned(self):
        result = self._get_rollout_result(
            [
                [
                    _single_turn_output(5, 5),
                    _single_turn_output(None, None, not_training=True),
                    _single_turn_output(5, 6),
                ],
            ]
        )
        assert result.version_start == [5, 5]
        assert result.version_end == [5, 6]

    def test_no_versions_yields_none(self):
        result = self._get_rollout_result(
            [[_single_turn_output(None, None), _single_turn_output(None, None)]]
        )
        assert result.version_start is None
        assert result.version_end is None

    def test_mixed_versions_assert(self):
        with pytest.raises(AssertionError, match="mix"):
            self._get_rollout_result(
                [[_single_turn_output(5, 5), _single_turn_output(None, None)]]
            )


class TestIdleStats:
    """The continuous agent loop's idle-time accounting."""

    @staticmethod
    def _make_worker():
        worker = AgentLoopWorker.__new__(AgentLoopWorker)
        worker.session_proxy = None
        worker._agentloop_task = None
        worker._agent_metric_channel = None
        worker._producer_error = None
        worker._inflight_groups = set()
        worker.log_error = mock.MagicMock()
        return worker

    def test_idle_window_and_reset(self):
        worker = self._make_worker()
        worker._idle_seconds = 0.0
        worker._idle_window_start = 100.0
        worker._idle_since = 100.0

        with mock.patch(
            "rlinf.workers.agent.agent_loop.time.monotonic",
            side_effect=[104.0, 106.0],
        ):
            # pop_idle_stats reads the clock twice: once for the window end,
            # once as the new window start.
            idle, window = worker.pop_idle_stats()
            assert idle == 4.0
            assert window == 4.0
            # A second pop on an ongoing idle segment counts up to the call.
            idle, window = worker.pop_idle_stats()
            assert idle == 2.0
            assert window == 2.0

    def test_busy_time_not_counted_as_idle(self):
        worker = self._make_worker()
        worker._idle_seconds = 0.0
        worker._idle_window_start = 100.0
        worker._idle_since = None

        with mock.patch(
            "rlinf.workers.agent.agent_loop.time.monotonic", return_value=105.0
        ):
            idle, window = worker.pop_idle_stats()
            assert idle == 0.0
            assert window == 5.0

    def test_transitions_accumulate_idle_between_groups(self):
        async def run():
            worker = self._make_worker()
            in_channel = _QueueChannel()
            started = asyncio.Event()
            release = asyncio.Event()

            async def _group(
                input_ids,
                answer,
                group_size,
                output_channel,
                group_id,
                task_name=None,
            ):
                started.set()
                await release.wait()
                return {}

            worker.run_agentloop_rollout_group = _group
            continuously = asyncio.create_task(
                worker.run_agentloop_rollout_continuously(
                    in_channel, _QueueChannel(), _QueueChannel()
                )
            )
            # The loop is idle from the method start until the request
            # arrives and the group task is registered.
            in_channel.put(_request())
            await started.wait()
            with mock.patch(
                "rlinf.workers.agent.agent_loop.time.monotonic", return_value=100.0
            ):
                idle, _ = worker.pop_idle_stats()
            assert idle > 0.0
            release.set()
            await asyncio.wait_for(continuously, timeout=5)

        asyncio.run(run())


class TestGroupIdPassthrough:
    """The group id stamped by the agent loop group methods."""

    def test_group_id_written_onto_the_result(self):
        """run_agentloop_rollout_group stamps group_id on the result."""

        async def run():
            worker = _make_group_worker()
            out_channel = _QueueChannel()
            worker.run_one_query = _single_query_output
            await worker.run_agentloop_rollout_group(
                input_ids=[1, 2],
                answer="a",
                group_size=2,
                output_channel=out_channel,
                group_id=9,
            )
            result = out_channel.get_nowait()
            assert result.group_id == 9

        asyncio.run(run())

    def test_results_without_group_id_stay_none(self):
        """The synchronous path leaves group_id at its None default."""

        async def run():
            worker = _make_group_worker()
            out_channel = _QueueChannel()
            worker.run_one_query = _single_query_output
            await worker.run_agentloop_rollout_group(
                input_ids=[1, 2],
                answer="a",
                group_size=2,
                output_channel=out_channel,
            )
            result = out_channel.get_nowait()
            assert result.group_id is None

        asyncio.run(run())


class TestTaskNamePassthrough:
    """The task name stamped by the agent loop group methods."""

    def test_task_name_written_onto_the_result(self):
        """run_agentloop_rollout_group stamps task_name on the result."""

        async def run():
            worker = _make_group_worker()
            out_channel = _QueueChannel()
            worker.run_one_query = _single_query_output
            await worker.run_agentloop_rollout_group(
                input_ids=[1, 2],
                answer="a",
                group_size=2,
                output_channel=out_channel,
                group_id=9,
                task_name="searchr1",
            )
            result = out_channel.get_nowait()
            assert result.task_name == "searchr1"

        asyncio.run(run())

    def test_synchronous_path_leaves_task_name_none(self):
        """Without a group id the task name stays at its None default."""

        async def run():
            worker = _make_group_worker()
            out_channel = _QueueChannel()
            worker.run_one_query = _single_query_output
            await worker.run_agentloop_rollout_group(
                input_ids=[1, 2],
                answer="a",
                group_size=2,
                output_channel=out_channel,
            )
            result = out_channel.get_nowait()
            assert result.task_name is None

        asyncio.run(run())

    def test_multi_group_method_writes_task_name(self):
        """MultiAgentLoopWorker.run_agentloop_rollout_group stamps it too."""

        async def run():
            worker = _make_group_worker(MultiAgentLoopWorker)
            worker.return_logprobs = True
            worker.extra_keys_turn = None
            worker.extra_keys_traj = None
            worker.is_eval = False
            out_channel = _QueueChannel()

            async def _query(input_ids, answer=None):
                return SimpleNamespace(
                    single_turn_outputs=[_single_turn_output(None, None)],
                    trace_prints=[],
                    extra_fields={},
                )

            worker.run_one_query = _query
            await worker.run_agentloop_rollout_group(
                input_ids=[1, 2],
                answer="a",
                group_size=2,
                output_channel=out_channel,
                group_id=5,
                task_name="searchr1",
            )
            result = out_channel.get_nowait()
            assert result.task_name == "searchr1"

        asyncio.run(run())

    def test_synchronous_rollout_passes_no_task_name(self):
        """run_agentloop_rollout calls groups without a task name."""

        async def run():
            worker = _make_group_worker()
            out_channel = _QueueChannel()
            request = _request(n_groups=2)
            # The synchronous path reads the request from a plain get().
            in_channel = SimpleNamespace(get=lambda key=None, async_op=False: request)
            seen = []

            async def _group(
                input_ids,
                answer,
                group_size,
                output_channel,
                group_id=None,
                task_name=None,
            ):
                seen.append((group_id, task_name))
                return {}

            worker.run_agentloop_rollout_group = _group
            worker.worker_timer = lambda: _NullContext()
            await worker.run_agentloop_rollout(in_channel, out_channel)
            assert seen == [(None, None), (None, None)]

        asyncio.run(run())


class TestCollocatedAsyncLifecycleAndEarlyClose:
    """Tests for RL-2 forwarding gate, early trajectory close, and collocated runner."""

    def test_early_close_and_trajectory_finished_ordering(self):
        import contextvars

        from rlinf.data.schema import TrajectoryFinished

        async def run():
            events: list[tuple] = []
            slow_release = asyncio.Event()

            class _FakeProxy:
                async def create_session(
                    self, group_id, traj_index, group_size, task_name
                ):
                    return f"s-{group_id}-{traj_index}"

                async def close(
                    self, group_id, sid, kept_lens, extra, verify, is_end=None
                ):
                    events.append(("close", sid, extra, is_end))

                async def reward(self, group_id, sid, r):
                    events.append(("reward", sid, r))

                async def abort(self, group_id, reason):
                    events.append(("abort", group_id, reason))

            class _BlackBoxWorker(MultiAgentLoopWorker):
                async def run_session_trajectory(self, binding, input_ids, answer):
                    if binding.traj_index == 1:
                        await slow_release.wait()
                    return (
                        None,
                        {
                            "is_end": {0: True},
                            "extra_fields_train": {"idx_to_sub_traj": [0]},
                            "sampling_score": 1.0 if binding.traj_index == 0 else 0.0,
                        },
                        0.85 if binding.traj_index == 0 else -0.1,
                    )

            worker = _BlackBoxWorker.__new__(_BlackBoxWorker)
            worker.cfg = OmegaConf.create(
                {
                    "session_server": {
                        "verify_assembly": False,
                        "early_close_trajectories": True,
                    }
                }
            )
            worker.return_logprobs = False
            worker._rank = 0
            worker._cluster_node_rank = 0
            worker._session_binding = contextvars.ContextVar(
                "rlinf_agent_session_binding", default=None
            )
            worker.session_proxy = _FakeProxy()
            worker._verify_assembly = False
            worker._early_close_trajectories = True
            out_ch = _QueueChannel()
            worker._agent_output_channel = out_ch

            group_task = asyncio.create_task(
                worker._run_session_server_group(
                    [1, 2], "ans", group_size=2, group_id=7, task_name="t"
                )
            )
            # Fast trajectory 0 finishes, notifies buffer, and closes BEFORE traj 1 finishes.
            msg0 = await asyncio.wait_for(out_ch._queue.get(), timeout=5)
            assert isinstance(msg0, TrajectoryFinished)
            assert msg0 == TrajectoryFinished(
                group_id=7, traj_index=0, sampling_score=1.0
            )
            await asyncio.sleep(0.02)
            assert ("close", "s-7-0", {"idx_to_sub_traj": [0]}, {0: True}) in events
            assert ("reward", "s-7-0", 0.85) in events
            assert not group_task.done()

            slow_release.set()
            await asyncio.wait_for(group_task, timeout=5)
            msg1 = await asyncio.wait_for(out_ch._queue.get(), timeout=5)
            assert msg1 == TrajectoryFinished(
                group_id=7, traj_index=1, sampling_score=0.0
            )
            # Each trajectory closed & rewarded exactly once.
            assert sum(1 for e in events if e[0] == "close") == 2
            assert sum(1 for e in events if e[0] == "reward") == 2

        asyncio.run(run())

    def test_defer_close_and_prepare_session_group_close_hook(self):
        import contextvars

        from rlinf.data.schema import TrajectoryFinished

        async def run():
            events: list[tuple] = []
            slow_release = asyncio.Event()
            hook_seen: list[tuple[int, float, bool]] = []

            class _FakeProxy:
                async def create_session(
                    self, group_id, traj_index, group_size, task_name
                ):
                    return f"s-{group_id}-{traj_index}"

                async def close(
                    self, group_id, sid, kept_lens, extra, verify, is_end=None
                ):
                    events.append(("close", sid, dict(kept_lens), extra, is_end))

                async def reward(self, group_id, sid, r):
                    events.append(("reward", sid, r))

                async def abort(self, group_id, reason):
                    events.append(("abort", group_id, reason))

            class _DeferredBlackBoxWorker(MultiAgentLoopWorker):
                async def run_session_trajectory(self, binding, input_ids, answer):
                    if binding.traj_index == 1:
                        await slow_release.wait()
                        return (
                            None,
                            {
                                "kept_lens": {},
                                "is_end": {0: True},
                                "extra_fields_train": {"idx_to_sub_traj": [0]},
                                "sampling_score": 0.0,
                            },
                            0.0,
                        )
                    return (
                        None,
                        {
                            "kept_lens": {},
                            "defer_close": True,
                            "is_end": {1: True},
                            "extra_fields_train": {"idx_to_sub_traj": [0, 0]},
                            "sampling_score": 1.0,
                        },
                        1.0,
                    )

                def prepare_session_group_close(self, trajectories, answer):
                    del answer
                    mean_r = sum(r for _, _, _, r, _ in trajectories) / len(
                        trajectories
                    )
                    for (
                        binding,
                        _,
                        close_fields,
                        reward,
                        already_closed,
                    ) in trajectories:
                        hook_seen.append((binding.traj_index, reward, already_closed))
                        if not already_closed and reward > mean_r:
                            close_fields.setdefault("kept_lens", {})[0] = 0

            worker = _DeferredBlackBoxWorker.__new__(_DeferredBlackBoxWorker)
            worker.cfg = OmegaConf.create(
                {
                    "session_server": {
                        "verify_assembly": False,
                        "early_close_trajectories": True,
                    }
                }
            )
            worker.return_logprobs = False
            worker._rank = 0
            worker._cluster_node_rank = 0
            worker._session_binding = contextvars.ContextVar(
                "rlinf_agent_session_binding", default=None
            )
            worker.session_proxy = _FakeProxy()
            worker._verify_assembly = False
            worker._early_close_trajectories = True
            out_ch = _QueueChannel()
            worker._agent_output_channel = out_ch

            group_task = asyncio.create_task(
                worker._run_session_server_group(
                    [1, 2], "ans", group_size=2, group_id=9, task_name="t"
                )
            )
            # Traj 0 notifies buffer promptly, but skips early close due to defer_close=True.
            msg0 = await asyncio.wait_for(out_ch._queue.get(), timeout=5)
            assert msg0 == TrajectoryFinished(
                group_id=9, traj_index=0, sampling_score=1.0
            )
            await asyncio.sleep(0.02)
            assert events == []

            # Releasing traj 1 early-closes traj 1, runs prepare_session_group_close,
            # and then closes deferred traj 0 with group-level kept_lens={0: 0}.
            slow_release.set()
            await asyncio.wait_for(group_task, timeout=5)
            assert hook_seen == [(0, 1.0, False), (1, 0.0, True)]
            assert events == [
                ("close", "s-9-1", {}, {"idx_to_sub_traj": [0]}, {0: True}),
                ("reward", "s-9-1", 0.0),
                ("close", "s-9-0", {0: 0}, {"idx_to_sub_traj": [0, 0]}, {1: True}),
                ("reward", "s-9-0", 1.0),
            ]

        asyncio.run(run())

    def test_session_server_forwarding_gate_pauses_and_unblocks_on_stop(self):
        from rlinf.workers.rollout.session_server.agentic_entry import AgenticEntry

        async def run():
            cfg = OmegaConf.create(
                {
                    "runner": {"seq_length": 16},
                    "algorithm": {"group_size": 1},
                    "rollout": {
                        "return_logprobs": True,
                        "model": {"model_path": "stub"},
                        "router": {"max_idle_secs": 60},
                    },
                    "session_server": {
                        "enable": True,
                        "verify_assembly": False,
                        "per_task": {},
                        "chat_template_kwargs": {},
                    },
                }
            )
            posted = []

            class _FakeClient:
                async def async_post(self, path, body, headers=None, timeout_s=None):
                    posted.append((path, timeout_s))
                    return {"ok": True}

            entry = AgenticEntry(
                cfg,
                rank=0,
                select_backend_client=lambda _: _FakeClient(),
                get_min_loaded_version=lambda: 0,
                record_forward=lambda *_: None,
                fail_serving=lambda *_: None,
                metrics={},
                sampling_params={"max_new_tokens": 4},
            )
            entry.set_forwarding(False)
            task = asyncio.create_task(
                entry._post_generate({"input_ids": [1]}, {}, 0, timeout_s=0.2)
            )
            await asyncio.sleep(0.05)
            assert not task.done()
            assert posted == []

            entry.set_forwarding(True)
            res = await asyncio.wait_for(task, timeout=2)
            assert res == {"ok": True}
            assert len(posted) == 1

            # Stopping while paused wakes waiters with RuntimeError instead of hanging.
            entry.set_forwarding(False)
            blocked = asyncio.create_task(
                entry._post_generate({"input_ids": [1]}, {}, 0, timeout_s=0.2)
            )
            await asyncio.sleep(0.02)
            entry.stop_forwarding()
            with pytest.raises(
                RuntimeError, match="stopped while forwarding was paused"
            ):
                await asyncio.wait_for(blocked, timeout=2)

        asyncio.run(run())

    def test_collocated_async_runner_lifecycle_order(self):
        from rlinf.runners.async_agent_runner import AsyncAgentRunner

        calls: list[tuple] = []

        class _DoneHandle:
            def __init__(self, result=None, duration=0.1):
                self._result = result
                self._duration = duration

            def done(self):
                return True

            def wait(self):
                return self._result

            def consume_duration(self):
                return self._duration

        class _LiveHandle:
            def done(self):
                return False

            def wait(self):
                return None

        class _FakeTimer:
            def __init__(self):
                self._durations = {}

            def __call__(self, name):
                class _Ctx:
                    def __enter__(self_inner):
                        return None

                    def __exit__(self_inner, *a):
                        self._durations[name] = 0.01

                return _Ctx()

            def consume_durations(self):
                out = dict(self._durations)
                self._durations.clear()
                return out

        class _FakeRollout:
            def pause_generation(self, mode):
                calls.append(("rollout.pause", mode))
                return _DoneHandle()

            def offload_engine(self):
                calls.append(("rollout.offload",))
                return _DoneHandle()

            def sync_model_from_actor(self, version):
                calls.append(("rollout.sync_from_actor", version))
                return _DoneHandle()

            def onload_kv_cudagraph(self):
                calls.append(("rollout.onload_kv_cudagraph",))
                return _DoneHandle()

            def continue_generation(self):
                calls.append(("rollout.continue",))
                return _DoneHandle()

            def stop(self):
                calls.append(("rollout.stop",))
                return _DoneHandle()

        class _FakeActor:
            def run_training(self, **kwargs):
                calls.append(("actor.train", kwargs["version"]))
                return _DoneHandle([({"r": 1.0}, [{"loss": 0.5}])])

            def sync_model_to_rollout(self):
                calls.append(("actor.sync_to_rollout",))
                return _DoneHandle()

            def del_reshard_state_dict(self):
                calls.append(("actor.del_reshard",))
                return _DoneHandle()

            def save_checkpoint(self, path, step):
                calls.append(("actor.save_ckpt", step))
                return _DoneHandle()

        class _FakeSessionServer:
            def set_forwarding(self, enabled):
                calls.append(("session.forwarding", enabled))
                return _DoneHandle()

            def set_loaded_versions(self, versions):
                calls.append(("session.versions", dict(versions)))
                return _DoneHandle()

            def get_metrics(self):
                return _DoneHandle(
                    [
                        {
                            "session_server/forward_count": 1,
                            "session_server/forward_time_total_s": 0.1,
                        }
                    ]
                )

            def stop(self):
                calls.append(("session.stop",))
                return _DoneHandle()

        class _FakeBuffer:
            def run_continuously(self, **kwargs):
                return _LiveHandle()

            def set_loaded_versions(self, versions):
                calls.append(("buffer.versions", dict(versions)))
                return _DoneHandle()

            def release_batch(self, version, wait_for_dispatch=False):
                calls.append(("buffer.release_batch", version, wait_for_dispatch))
                return _DoneHandle()

            def get_metrics(self):
                return _DoneHandle(
                    [
                        {
                            "size": 0,
                            "inflight_groups": 0,
                            "inflight_group_limit": 2,
                            "issued_groups": 2,
                            "batch_issue_versions": 1,
                            "batch_oldest_issue_version_ratio": 1.0,
                            "admission_wait_buffer_full": 0.0,
                            "admission_wait_inflight_limit": 0.0,
                            "dropped_groups": 0,
                            "repeatedly_dropped_prompts": 0,
                        }
                    ]
                )

            def save_checkpoint(self, path):
                calls.append(("buffer.save_ckpt",))
                return _DoneHandle()

            def stop(self):
                return _DoneHandle()

        class _FakeAgentLoop:
            def run_agentloop_rollout_continuously(self, **kwargs):
                return _LiveHandle()

            def pop_idle_stats(self):
                return _DoneHandle([(0.0, 1.0)])

            def num_inflight_groups(self):
                return _DoneHandle([0])

            def stop(self):
                return _DoneHandle()

        runner = AsyncAgentRunner.__new__(AsyncAgentRunner)
        runner.cfg = OmegaConf.create(
            {
                "runner": {
                    "output_dir": "/tmp/test_collocated_async",
                    "experiment_name": "exp",
                    "val_check_interval": -1,
                    "save_interval": 1,
                },
                "algorithm": {"n_minibatches": 1},
            }
        )
        runner.global_steps = 0
        runner.max_steps = 2
        runner.is_collocated = True
        runner.pause_mode = "retract"
        runner._rollout_paused = False
        runner._session_servers_paused = False
        runner._rollout_loaded_versions = {0: 0}
        runner.rollout = _FakeRollout()
        runner.actor = _FakeActor()
        runner._session_server = _FakeSessionServer()
        runner._session_router = None
        runner._session_payload_channels = []
        runner._payload_offload_run_dir = None
        runner._session_serve_handles = [_LiveHandle()]
        runner.rollout_buffer = _FakeBuffer()
        runner.agent_loop = _FakeAgentLoop()
        runner.solid_rollouts = {}
        runner.tool_workers = {}
        runner.dataloader_channel = object()
        runner.agent_output_channel = object()
        runner.agent_metric_channel = SimpleNamespace(
            get_nowait=mock.MagicMock(side_effect=asyncio.QueueEmpty)
        )
        runner.rollout_channel = object()
        runner.timer = _FakeTimer()
        runner.run_timer = SimpleNamespace(
            start_time=lambda: None, is_finished=lambda: False
        )
        runner.metric_logger = SimpleNamespace(
            log=lambda *a, **kw: None, finish=lambda: None
        )

        with mock.patch("rlinf.runners.async_agent_runner.cleanup_old_checkpoints"):
            runner.run()

        # Verify step 0 exact collocated order:
        # release_batch(wait=True) -> gate off -> pause -> offload -> train -> save_ckpt
        # -> sync_weights + onload_kv_cudagraph + continue -> versions -> gate on
        idx_rel0 = calls.index(("buffer.release_batch", 0, True))
        idx_gate_off0 = calls.index(("session.forwarding", False), idx_rel0)
        idx_pause0 = calls.index(("rollout.pause", "retract"), idx_gate_off0)
        idx_offload0 = calls.index(("rollout.offload",), idx_pause0)
        idx_train0 = calls.index(("actor.train", 0), idx_offload0)
        idx_ckpt1 = calls.index(("actor.save_ckpt", 1), idx_train0)
        idx_sync1 = calls.index(("rollout.sync_from_actor", 1), idx_ckpt1)
        idx_kv1 = calls.index(("rollout.onload_kv_cudagraph",), idx_sync1)
        idx_cont1 = calls.index(("rollout.continue",), idx_kv1)
        idx_gate_on1 = calls.index(("session.forwarding", True), idx_cont1)
        assert (
            idx_rel0
            < idx_gate_off0
            < idx_pause0
            < idx_offload0
            < idx_train0
            < idx_ckpt1
            < idx_sync1
            < idx_kv1
            < idx_cont1
            < idx_gate_on1
        )

        # Final step (step 1 -> global_steps=2 == max_steps): saves checkpoint
        # and SKIPS redundant weight sync / resume.
        assert ("actor.save_ckpt", 2) in calls
        assert ("rollout.sync_from_actor", 2) not in calls
