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
accounting, and the runner's metric drain/aggregation on real reused
CPU Ray AgentLoopWorker and MultiAgentLoopWorker actors.
"""

import asyncio
import uuid
from types import SimpleNamespace
from unittest import mock

import pytest
from omegaconf import OmegaConf

from rlinf.data.schema import DiscardedGroup
from rlinf.scheduler import Cluster, NodePlacementStrategy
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


def _build_tiny_tokenizer_dir(base_dir) -> str:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(WordLevel({"<pad>": 0, "<unk>": 1, "hello": 2}, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<pad>",
    ).save_pretrained(str(base_dir))
    return str(base_dir)


def _agent_loop_cfg(model_path: str, *, return_logprobs: bool = False):
    return OmegaConf.create(
        {
            "data": {
                "rollout_batch_size": 4,
                "shuffle": False,
                "num_workers": 0,
                "seed": 1,
                "max_prompt_length": 8,
            },
            "runner": {"seq_length": 16, "task_type": "reasoning"},
            "algorithm": {
                "group_size": 2,
                "max_num_gen_batches": 1,
                "recompute_logprobs": not return_logprobs,
            },
            "rollout": {
                "return_logprobs": return_logprobs,
                "model": {"model_path": model_path, "trust_remote_code": False},
            },
            "agentloop": {"print_outputs": False},
        }
    )


class _ProbeAgentLoopWorker(AgentLoopWorker):
    """Single reused real Ray AgentLoopWorker for unit tests."""

    async def run_one_query(self, input_ids):
        return await _single_query_output(input_ids)

    async def run_scenario(self, fn, *, return_logprobs: bool = False):
        import inspect

        self.return_logprobs = return_logprobs
        self._agentloop_task = None
        self._agent_metric_channel = None
        self._producer_error = None
        self._inflight_groups = set()
        self._idle_seconds = 0.0
        self._idle_window_start = None
        self._idle_since = None

        orig_group = self.run_agentloop_rollout_group
        orig_query = self.run_one_query
        orig_log_error = self.log_error
        orig_timer = self.worker_timer
        try:
            res = fn(self)
            if inspect.isawaitable(res):
                return await res
            return res
        finally:
            self.run_agentloop_rollout_group = orig_group
            self.run_one_query = orig_query
            self.log_error = orig_log_error
            self.worker_timer = orig_timer


class _ProbeMultiAgentLoopWorker(MultiAgentLoopWorker):
    """Single reused real Ray MultiAgentLoopWorker for unit tests."""

    async def run_one_query(self, input_ids, answer=None):
        return SimpleNamespace(
            single_turn_outputs=[_single_turn_output(None, None)],
            trace_prints=[],
            extra_fields={},
        )

    async def run_scenario(self, fn, *, return_logprobs: bool = True):
        import inspect

        self.return_logprobs = return_logprobs
        self.extra_keys_turn = None
        self.extra_keys_traj = None
        self.is_eval = False
        self._agentloop_task = None
        self._agent_metric_channel = None
        self._producer_error = None
        self._inflight_groups = set()
        self._idle_seconds = 0.0
        self._idle_window_start = None
        self._idle_since = None

        orig_group = self.run_agentloop_rollout_group
        orig_query = self.run_one_query
        orig_log_error = self.log_error
        orig_timer = self.worker_timer
        try:
            res = fn(self)
            if inspect.isawaitable(res):
                return await res
            return res
        finally:
            self.run_agentloop_rollout_group = orig_group
            self.run_one_query = orig_query
            self.log_error = orig_log_error
            self.worker_timer = orig_timer


@pytest.fixture(scope="module")
def cluster():
    yield Cluster(num_nodes=1)


@pytest.fixture(scope="module")
def tiny_tokenizer_dir(tmp_path_factory):
    return _build_tiny_tokenizer_dir(tmp_path_factory.mktemp("agent_loop_tok"))


@pytest.fixture(scope="module")
def probe_agent_worker(cluster, tiny_tokenizer_dir):
    wg = _ProbeAgentLoopWorker.create_group(
        _agent_loop_cfg(tiny_tokenizer_dir), None
    ).launch(
        cluster=cluster,
        name=f"probe_agent_loop_{uuid.uuid4().hex[:8]}",
        placement_strategy=NodePlacementStrategy([0]),
        disable_distributed_log=True,
        failover=False,
    )
    try:
        yield wg
    finally:
        wg.shutdown()


@pytest.fixture(scope="module")
def probe_multi_agent_worker(cluster, tiny_tokenizer_dir):
    wg = _ProbeMultiAgentLoopWorker.create_group(
        _agent_loop_cfg(tiny_tokenizer_dir, return_logprobs=True), None
    ).launch(
        cluster=cluster,
        name=f"probe_multi_agent_loop_{uuid.uuid4().hex[:8]}",
        placement_strategy=NodePlacementStrategy([0]),
        disable_distributed_log=True,
        failover=False,
    )
    try:
        yield wg
    finally:
        wg.shutdown()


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
    """Construct a real local AgentLoopWorker or MultiAgentLoopWorker without Ray."""
    from testing_workers import local_worker_env

    import rlinf.workers.agent.agent_loop as agent_loop_mod

    cfg = _agent_loop_cfg("/unused", return_logprobs=False)
    with (
        mock.patch.object(agent_loop_mod, "hf_tokenizer", lambda *a, **kw: None),
        local_worker_env(group_name="AgentLoopGroup", rank=0),
    ):
        worker = worker_cls(cfg, SimpleNamespace())
    worker._port_lock.close()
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
        pytest.importorskip("pandas")
        from testing_workers import build_local_async_agent_runner

        runner = build_local_async_agent_runner()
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

    def test_groups_run_and_metrics_reach_the_channel(self, probe_agent_worker):
        """Groups run; each puts one {"bucket": None, "metrics": ...} record."""

        async def run(worker):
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
            records = [metric_channel.get_nowait() for _ in range(2)]
            assert all(record["bucket"] is None for record in records)
            assert [record["metrics"] for record in records] == [
                {"__sum__/turns": 1},
                {"__sum__/turns": 1},
            ]
            worker.stop()
            await asyncio.wait_for(continuously, timeout=5)
            assert calls == [("a0", 3, "searchr1"), ("a1", 3, "searchr1")]

        probe_agent_worker.execute_on(0).run_scenario(run).wait()

    def test_stop_returns_the_loop_even_when_blocked_on_get(self, probe_agent_worker):
        """stop() cancels the loop also while it waits on the channel get."""

        async def run(worker):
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

        probe_agent_worker.execute_on(0).run_scenario(run).wait()

    def test_group_failure_is_reraised_by_the_loop(self, probe_agent_worker):
        """A group failure logs and makes the loop raise the group's error."""

        async def run(worker):
            in_channel = _QueueChannel()
            boom = RuntimeError("group exploded")
            errors: list[str] = []
            worker.log_error = lambda msg, *a, **kw: errors.append(str(msg))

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
            assert len(errors) == 1

        probe_agent_worker.execute_on(0).run_scenario(run).wait()

    def test_inflight_groups_cancelled_on_stop(self, probe_agent_worker):
        """stop cancels in-flight groups instead of leaving them running."""

        async def run(worker):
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

        probe_agent_worker.execute_on(0).run_scenario(run).wait()

    def test_empty_metrics_not_put(self, probe_agent_worker):
        """A group returning None or {} puts no record on the channel."""

        async def run(worker):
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

        probe_agent_worker.execute_on(0).run_scenario(run).wait()

    def test_group_ids_reach_the_group_tasks(self, probe_agent_worker):
        """Each (input_ids, answer) pair gets its request's group id."""

        async def run(worker):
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

        probe_agent_worker.execute_on(0).run_scenario(run).wait()

    def test_requests_without_group_ids_pass_none(self, probe_agent_worker):
        """Synchronous-style requests carry no group ids; groups get None."""

        async def run(worker):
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

        probe_agent_worker.execute_on(0).run_scenario(run).wait()


class TestGroupDiscarded:
    """GroupDiscarded turns into a discard record; other errors stay fatal."""

    def test_discard_puts_a_record_and_the_group_ends_normally(
        self, probe_agent_worker
    ):
        """A GroupDiscarded with a group id yields a DiscardedGroup."""

        async def run(worker):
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

        probe_agent_worker.execute_on(0).run_scenario(run).wait()

    def test_discard_cancels_the_siblings(self, probe_agent_worker):
        """A discarded trajectory cancels the group's remaining ones."""

        async def run(worker):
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

        probe_agent_worker.execute_on(0).run_scenario(run).wait()

    def test_discard_without_group_id_is_fatal(self, probe_agent_worker):
        """Synchronous callers get the exception, not a record."""

        async def run(worker):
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

        probe_agent_worker.execute_on(0).run_scenario(run).wait()

    def test_other_errors_are_fatal(self, probe_agent_worker):
        """A plain failure of one query ends the group with that error."""

        async def run(worker):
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

        probe_agent_worker.execute_on(0).run_scenario(run).wait()


class TestRunnerConstruction:
    """The runner's placement requirement at construction."""

    def test_collocated_placement_rejected(self):
        """A non-disaggregated placement fails construction."""
        pytest.importorskip("megatron.core")
        from omegaconf import DictConfig

        from rlinf.runners.async_agent_runner import AsyncAgentRunner

        placement = SimpleNamespace(is_disaggregated=False)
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
            assert "disaggregated" in str(e)


class TestSyncWeightsInstanceSubset:
    """Weight syncs currently cover every rollout instance."""

    def test_instance_subset_rejected(self):
        """Passing instance ids fails: the actor pushes to all instances."""
        pytest.importorskip("pandas")
        from testing_workers import build_local_async_agent_runner

        runner = build_local_async_agent_runner()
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


class TestGetRolloutResultVersions:
    """MultiAgentLoopWorker.get_rollout_result collects per-turn versions."""

    @staticmethod
    def _get_rollout_result(probe_multi_agent_worker, turns_per_task):
        def run(worker):
            task_results = [
                SimpleNamespace(single_turn_outputs=turns, trace_prints=[])
                for turns in turns_per_task
            ]
            return worker.get_rollout_result(
                task_results, None, None, None, extra_fields_train={}
            )

        return probe_multi_agent_worker.execute_on(0).run_scenario(run).wait()[0]

    def test_versions_written_and_aligned(self, probe_multi_agent_worker):
        result = self._get_rollout_result(
            probe_multi_agent_worker,
            [
                [
                    _single_turn_output(5, 5),
                    _single_turn_output(5, 6),
                ],
                [_single_turn_output(6, 6)],
            ],
        )
        assert result.version_start == [5, 5, 6]
        assert result.version_end == [5, 6, 6]
        assert len(result.version_start) == result.num_sequence

    def test_not_training_turns_skipped_stay_aligned(self, probe_multi_agent_worker):
        result = self._get_rollout_result(
            probe_multi_agent_worker,
            [
                [
                    _single_turn_output(5, 5),
                    _single_turn_output(None, None, not_training=True),
                    _single_turn_output(5, 6),
                ],
            ],
        )
        assert result.version_start == [5, 5]
        assert result.version_end == [5, 6]

    def test_no_versions_yields_none(self, probe_multi_agent_worker):
        result = self._get_rollout_result(
            probe_multi_agent_worker,
            [[_single_turn_output(None, None), _single_turn_output(None, None)]],
        )
        assert result.version_start is None
        assert result.version_end is None

    def test_mixed_versions_assert(self, probe_multi_agent_worker):
        def run(worker):
            task_results = [
                SimpleNamespace(
                    single_turn_outputs=[
                        _single_turn_output(5, 5),
                        _single_turn_output(None, None),
                    ],
                    trace_prints=[],
                )
            ]
            with pytest.raises(AssertionError, match="mix"):
                worker.get_rollout_result(
                    task_results, None, None, None, extra_fields_train={}
                )

        probe_multi_agent_worker.execute_on(0).run_scenario(run).wait()


class TestIdleStats:
    """The continuous agent loop's idle-time accounting."""

    def test_idle_window_and_reset(self, probe_agent_worker):
        def run(worker):
            worker._idle_seconds = 0.0
            worker._idle_window_start = 100.0
            worker._idle_since = 100.0
            with mock.patch(
                "rlinf.workers.agent.agent_loop.time.monotonic",
                side_effect=[104.0, 106.0],
            ):
                idle, window = worker.pop_idle_stats()
                assert idle == 4.0
                assert window == 4.0
                idle, window = worker.pop_idle_stats()
                assert idle == 2.0
                assert window == 2.0

        probe_agent_worker.execute_on(0).run_scenario(run).wait()

    def test_busy_time_not_counted_as_idle(self, probe_agent_worker):
        def run(worker):
            worker._idle_seconds = 0.0
            worker._idle_window_start = 100.0
            worker._idle_since = None
            with mock.patch(
                "rlinf.workers.agent.agent_loop.time.monotonic", return_value=105.0
            ):
                idle, window = worker.pop_idle_stats()
                assert idle == 0.0
                assert window == 5.0

        probe_agent_worker.execute_on(0).run_scenario(run).wait()

    def test_transitions_accumulate_idle_between_groups(self, probe_agent_worker):
        async def run(worker):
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
            in_channel.put(_request())
            await started.wait()
            with mock.patch(
                "rlinf.workers.agent.agent_loop.time.monotonic", return_value=100.0
            ):
                idle, _ = worker.pop_idle_stats()
            assert idle > 0.0
            release.set()
            worker.stop()
            await asyncio.wait_for(continuously, timeout=5)

        probe_agent_worker.execute_on(0).run_scenario(run).wait()


class TestGroupIdPassthrough:
    """The group id stamped by the agent loop group methods."""

    def test_group_id_written_onto_the_result(self, probe_agent_worker):
        """run_agentloop_rollout_group stamps group_id on the result."""

        async def run(worker):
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

        probe_agent_worker.execute_on(0).run_scenario(run).wait()

    def test_results_without_group_id_stay_none(self, probe_agent_worker):
        """The synchronous path leaves group_id at its None default."""

        async def run(worker):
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

        probe_agent_worker.execute_on(0).run_scenario(run).wait()


class TestTaskNamePassthrough:
    """The task name stamped by the agent loop group methods."""

    def test_task_name_written_onto_the_result(self, probe_agent_worker):
        """run_agentloop_rollout_group stamps task_name on the result."""

        async def run(worker):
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

        probe_agent_worker.execute_on(0).run_scenario(run).wait()

    def test_synchronous_path_leaves_task_name_none(self, probe_agent_worker):
        """Without a group id the task name stays at its None default."""

        async def run(worker):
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

        probe_agent_worker.execute_on(0).run_scenario(run).wait()

    def test_multi_group_method_writes_task_name(self, probe_multi_agent_worker):
        """MultiAgentLoopWorker.run_agentloop_rollout_group stamps it too."""

        async def run(worker):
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

        probe_multi_agent_worker.execute_on(0).run_scenario(run).wait()

    def test_synchronous_rollout_passes_no_task_name(self, probe_agent_worker):
        """run_agentloop_rollout calls groups without a task name."""

        async def run(worker):
            out_channel = _QueueChannel()
            request = _request(n_groups=2)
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

        probe_agent_worker.execute_on(0).run_scenario(run).wait()


def test_agent_http_clients_use_pooled_http_client(monkeypatch):
    """Search-R1, WideSeek-R1, and rStar2 HTTP tool clients reuse HTTPClient and bypass proxies."""
    from aiohttp import web
    from omegaconf import OmegaConf

    from rlinf.agents.rstar2.http_tool_worker import HttpToolWorker
    from rlinf.agents.searchr1.search_tool_worker import (
        AsyncSearchClient as SearchR1Client,
    )
    from rlinf.agents.wideseek_r1.tools import (
        AsyncSearchClient as WideSeekSearchClient,
    )
    from rlinf.agents.wideseek_r1.wideseek_r1 import WideSeekR1AgentLoopWorker

    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")

    async def run():
        async def handle_retrieve(request):
            body = await request.json()
            return web.json_response(
                {
                    "result": [
                        [
                            {
                                "contents": f"doc for {q}",
                                "url": f"https://example.com/{i}",
                            }
                            for i, q in enumerate(body["queries"])
                        ]
                    ]
                }
            )

        async def handle_access(request):
            body = await request.json()
            return web.json_response(
                {"result": [{"contents": f"page:{u}"} for u in body["urls"]]}
            )

        async def handle_judge(request):
            body = await request.json()
            return web.json_response({"results": [{"echo": body["type"]}]})

        async def handle_chat(request):
            body = await request.json()
            return web.json_response(
                {
                    "choices": [
                        {
                            "message": {
                                "content": f"{body['model']}:{body['messages'][0]['content']}"
                            }
                        }
                    ]
                }
            )

        app = web.Application()
        app.router.add_post("/retrieve", handle_retrieve)
        app.router.add_post("/access", handle_access)
        app.router.add_post("/run/long-batch", handle_judge)
        app.router.add_post("/v1/chat/completions", handle_chat)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        port = runner.addresses[0][1]

        from testing_workers import local_worker_env

        import rlinf.workers.agent.agent_loop as agent_loop_mod

        cfg = OmegaConf.create(
            {
                "runner": {"task_type": "agent", "seq_length": 128},
                "data": {"max_prompt_length": 64},
                "rollout": {
                    "model": {"model_path": "unused", "trust_remote_code": False},
                    "use_fixed_worker": False,
                },
                "algorithm": {"recompute_logprobs": False},
                "agentloop": {
                    "print_outputs": False,
                    "toolcall_parser": "wideseek_r1-qwen",
                    "use_llm_judge": True,
                    "use_local_judge": False,
                    "llm_ip": "127.0.0.1",
                    "llm_port": port,
                    "llm_type": "qwen3-judge",
                },
                "tools": {
                    "search": {"server_addr": f"127.0.0.1:{port}", "topk": 2},
                    "codejudge": {
                        "host_addr": "127.0.0.1",
                        "host_port": port,
                        "concurrency_limit": 4,
                    },
                },
            }
        )
        search_r1 = SearchR1Client(cfg)
        wideseek = WideSeekSearchClient(cfg)
        monkeypatch.setattr(agent_loop_mod, "hf_tokenizer", lambda *a, **kw: None)
        with local_worker_env(group_name="HttpTool", rank=0):
            http_worker = HttpToolWorker(cfg)
        http_worker._port_lock.close()
        with local_worker_env(group_name="WideSeek", rank=0):
            ws_agent = WideSeekR1AgentLoopWorker(cfg, SimpleNamespace())
        ws_agent._port_lock.close()
        try:
            r1 = await search_r1.query_async({"queries": ["q1"]})
            assert r1[0]["documents"] == ["doc for q1"]

            ws_q = await wideseek.query_async({"queries": ["q2"]})
            assert ws_q[0]["documents"] == ["doc for q2"]
            ws_a = await wideseek.access_async(["https://example.com/0"])
            assert ws_a[0]["page"] == "page:https://example.com/0"

            judge_resp = await http_worker._send_request(
                f"http://127.0.0.1:{port}/run/long-batch", {"type": "batch"}
            )
            assert judge_resp == {"results": [{"echo": "batch"}]}

            chat_reply = await ws_agent._call_judge_api(
                [{"role": "user", "content": "score"}]
            )
            assert chat_reply == "qwen3-judge:score"
            judge_client = ws_agent.sgl_client._async_http
            assert judge_client is not None
            ws_agent.stop()
            await asyncio.sleep(0)
            assert judge_client.closed
        finally:
            await search_r1.aclose()
            await wideseek.aclose()
            http_worker.stop_server()
            await asyncio.sleep(0)
            await runner.cleanup()

    asyncio.run(run())


class TestAgentLoopEnvServerIntegration:
    """Direct EnvClient usage and GroupDiscarded -> cancel_group() on MultiAgentLoopWorker."""

    def test_open_env_and_group_discard_cancels_inflight_sandbox(self):
        import sys
        import time

        from rlinf.envs import AgentEnv, EnvServer, EvalResult, LocalSandbox, tool
        from rlinf.scheduler.connection.http import RPCError

        class _CodeTaskEnv(AgentEnv):
            required_sandboxes = ("code",)

            async def setup(self, sample: dict) -> str:
                return str(sample.get("prompt", "solve"))

            @tool
            async def write_solution(self, content: str) -> str:
                await self.sandboxes["code"].put_file(
                    "ans.txt", content.encode("utf-8")
                )
                return "ok"

            async def evaluate(self, sample: dict | None = None) -> EvalResult:
                expected = str((sample or {}).get("answer", "42"))
                actual = (
                    (await self.sandboxes["code"].get_file("ans.txt"))
                    .decode("utf-8")
                    .strip()
                )
                return EvalResult(
                    reward=1.0 if actual == expected else 0.0,
                    success=actual == expected,
                )

        async def run():
            async with EnvServer(
                _CodeTaskEnv, num_envs=4, sandbox=LocalSandbox()
            ) as srv:
                # 1. open_env() requires env_endpoint; once set, drives real AgentEnv end-to-end.
                worker = _make_group_worker(MultiAgentLoopWorker)
                with pytest.raises(RuntimeError, match="No EnvServer endpoint"):
                    worker.open_env()

                worker.env_endpoint = srv.url
                async with worker.open_env() as env:
                    obs, _ = await env.reset(
                        options={"prompt": "compute", "answer": "42"}, group_id="g-ok"
                    )
                    assert obs == "compute"
                    assert env.mcp_url is not None
                    await env.step(
                        {"tool": "write_solution", "arguments": {"content": "42"}}
                    )
                    ev = await env.evaluate({"answer": "42"})
                    assert ev.success is True and ev.reward == 1.0

                # 2. GroupDiscarded triggers cancel_group(group_id) concurrently via ContextVar binding,
                # actively interrupting a shielded server-side exec without waiting for local unwind.
                sibling_started = asyncio.Event()
                sibling_rpc_errors: list[BaseException] = []
                call_idx = 0

                async def _query(input_ids, answer=None):
                    nonlocal call_idx
                    del input_ids, answer
                    idx = call_idx
                    call_idx += 1
                    assert worker.current_group_id == 77
                    if idx == 0:
                        env = worker.open_env()
                        await env.connect()
                        # Omit group_id explicitly: open_env() inherits active group_id=77.
                        await env.reset(options={"prompt": "slow"})
                        sibling_started.set()
                        exec_task = asyncio.create_task(
                            env.exec(
                                [
                                    sys.executable,
                                    "-c",
                                    "import time; time.sleep(30)",
                                ]
                            )
                        )
                        try:
                            await asyncio.shield(exec_task)
                        except asyncio.CancelledError:
                            # Wait for server-side cancel_group() to interrupt the shielded RPC.
                            try:
                                await asyncio.wait_for(exec_task, timeout=4.0)
                            except BaseException as exc:
                                sibling_rpc_errors.append(exc)
                            raise
                        finally:
                            await env.close()
                    await asyncio.wait_for(sibling_started.wait(), timeout=3.0)
                    await asyncio.sleep(0.15)
                    raise GroupDiscarded("bad_group")

                worker.run_one_query = _query
                out_channel = _QueueChannel()
                t0 = time.monotonic()
                await worker.run_agentloop_rollout_group(
                    [1, 2],
                    "42",
                    group_size=2,
                    output_channel=out_channel,
                    group_id=77,
                )
                elapsed = time.monotonic() - t0
                assert elapsed < 5.0
                assert len(sibling_rpc_errors) == 1
                assert isinstance(sibling_rpc_errors[0], RPCError)
                record = out_channel.get_nowait()
                assert isinstance(record, DiscardedGroup)
                assert record.group_id == 77
                # All EnvServer allocations for group 77 were released.
                import aiohttp

                async with aiohttp.ClientSession() as http:
                    async with http.get(f"{srv.url}/health") as resp:
                        health = await resp.json()
                assert health["active_envs"] == 0
                await worker.aclose_env_clients()

        asyncio.run(run())

    def test_runner_env_server_endpoint_and_managed_lifecycle(self):
        from uuid import uuid4

        from rlinf.envs import (
            AgentEnv,
            EnvClient,
            EnvRegistry,
            SandboxMode,
            register_env,
        )
        from rlinf.runners.agent_runner import RunnerEnvServer

        class _DemoLifecycleAgentEnv(AgentEnv):
            sandbox_mode = SandboxMode.INJECT

            async def setup(self, sample: dict) -> str:
                del sample
                return "ready"

            async def evaluate(self, sample: dict | None = None) -> float:
                del sample
                return 1.0

        # 1. Explicit env.train.endpoint returns immediately without starting a server.
        cfg_ext = OmegaConf.create(
            {"env": {"train": {"endpoint": "http://127.0.0.1:9999"}}}
        )
        ctrl_ext = RunnerEnvServer(cfg_ext, split="train")
        assert ctrl_ext.start() == "http://127.0.0.1:9999"
        assert not ctrl_ext._servers

        # 2. Config with env.train.env_type + sandboxes starts and stops a managed EnvServer cleanly.
        reg_name = f"demo_lc_agent_{uuid4().hex[:8]}"
        register_env(reg_name, override=True)(_DemoLifecycleAgentEnv)
        try:
            cfg_managed = OmegaConf.create(
                {
                    "sandboxes": {"ws": {"type": "local"}},
                    "env": {
                        "train": {
                            "env_type": reg_name,
                            "total_num_envs": 2,
                            "sandbox": "ws",
                        }
                    },
                }
            )
            ctrl = RunnerEnvServer(cfg_managed, split="train")
            endpoint = ctrl.start()
            assert None in ctrl._servers
            try:
                assert isinstance(endpoint, str) and endpoint.startswith("http://")
                with EnvClient(endpoint).sync() as client:
                    obs, _ = client.reset()
                    assert obs == "ready"
                    assert client.evaluate().reward == 1.0
            finally:
                ctrl.stop()
            assert not ctrl._servers and ctrl.endpoint is None

            # 3. Multi-node cluster.num_nodes > 1 without placement.env or external endpoint fails fast.
            cfg_multi = OmegaConf.create(
                {
                    "cluster": {"num_nodes": 2},
                    "sandboxes": {"ws": {"type": "local"}},
                    "env": {
                        "train": {
                            "env_type": reg_name,
                            "total_num_envs": 2,
                            "sandbox": "ws",
                        }
                    },
                }
            )
            with pytest.raises(
                ValueError, match="requires cluster.component_placement.env"
            ):
                RunnerEnvServer(cfg_multi, split="train").start()
        finally:
            EnvRegistry.unregister(reg_name)

    def test_call_env_tools_whitebox_workflow_and_error_isolation(self):
        from typing import Annotated

        from rlinf.agents.tool_call.schema import ToolRequest, ToolResponse
        from rlinf.envs import AgentEnv, EnvServer, ToolResult, tool
        from rlinf.scheduler.connection.http import RPCError

        class _WhiteBoxSearchEnv(AgentEnv):
            def setup(self, sample: dict) -> str:
                self._trace: list[str] = []
                return str(sample.get("question", ""))

            @tool
            def search(
                self,
                query: Annotated[str, "Query string"],
                topk: int = 2,
            ) -> dict:
                """Search documents by query."""
                if query == "boom":
                    raise RuntimeError("backend failed")
                return {"query": query, "hits": [f"doc-{i}" for i in range(topk)]}

            @tool
            def snapshot(self) -> ToolResult:
                """Return an image observation."""
                return ToolResult.image(b"pngdata", text="frame0 " + "A" * 40)

            @tool
            async def slow_step(self, label: str) -> str:
                """Stateful async tool used to verify parallel=False ordering."""
                self._trace.append(f"start:{label}")
                await asyncio.sleep(0.03)
                self._trace.append(f"end:{label}")
                return label

            @tool
            def get_trace(self) -> list[str]:
                """Return recorded slow_step start/end trace."""
                return list(self._trace)

            def evaluate(self, sample: dict | None = None) -> float:
                del sample
                return 1.0

        async def run():
            async with EnvServer(_WhiteBoxSearchEnv, num_envs=4) as srv:
                worker = _make_group_worker(MultiAgentLoopWorker)
                worker.env_endpoint = srv.url
                try:
                    # Concurrent open_env() sessions share a single worker-scoped root client.
                    async with (
                        worker.open_env(allocate_wait_s=1.0) as env,
                        worker.open_env() as env2,
                    ):
                        assert env._root_client is env2._root_client
                        assert env._shared_clients is env2._shared_clients
                        assert env.client_id != env2.client_id
                        assert env._allocate_wait_s == 1.0
                        obs, _ = await env.reset(options={"question": "what is rlinf?"})
                        assert obs == "what is rlinf?"
                        openai_tools = env.openai_tools
                        by_name = {t["function"]["name"]: t for t in openai_tools}
                        assert (
                            by_name["search"]["function"]["parameters"]["properties"][
                                "query"
                            ]["description"]
                            == "Query string"
                        )

                        with pytest.raises(ValueError, match="positive int"):
                            await worker.call_env_tools(
                                env, [], max_response_chars=True
                            )

                        msgs = await worker.call_env_tools(
                            env,
                            [
                                ToolRequest(
                                    name="search", arguments='{"query": "rlinf"}'
                                ),
                                {
                                    "id": "call_abc",
                                    "type": "function",
                                    "function": {
                                        "name": "search",
                                        "arguments": {"query": "boom"},
                                    },
                                },
                                ToolRequest(name="unknown_tool", arguments={}),
                                ToolResponse(text="parse failed"),
                                ToolRequest(name="snapshot", arguments={}),
                            ],
                            max_response_chars=24,
                        )
                        assert len(msgs) == 5
                        assert msgs[0]["role"] == "tool" and msgs[0]["name"] == "search"
                        assert msgs[0]["content"].endswith("...(truncated)")
                        assert msgs[1]["tool_call_id"] == "call_abc"
                        assert msgs[1]["name"] == "search"
                        assert "RuntimeError: backend" in msgs[1]["content"]
                        assert msgs[2]["name"] == "unknown_tool"
                        assert "Unknown tool" in msgs[2]["content"]
                        assert msgs[3] == {"role": "tool", "content": "parse failed"}
                        assert msgs[4]["name"] == "snapshot"
                        assert isinstance(msgs[4]["content"], list)
                        assert msgs[4]["content"][0]["type"] == "text"
                        assert msgs[4]["content"][0]["text"].endswith("...(truncated)")
                        assert msgs[4]["content"][1]["type"] == "image_url"

                        # parallel=False executes stateful tools strictly sequentially.
                        seq_msgs = await worker.call_env_tools(
                            env,
                            [
                                ToolRequest(name="slow_step", arguments={"label": "a"}),
                                ToolRequest(name="slow_step", arguments={"label": "b"}),
                            ],
                            parallel=False,
                        )
                        assert [m["content"] for m in seq_msgs] == ["a", "b"]
                        assert await env.call_tool("get_trace") == [
                            "start:a",
                            "end:a",
                            "start:b",
                            "end:b",
                        ]

                        # Released/cancelled sessions propagate RPCError even on empty name or bad JSON.
                        await env.release()
                        with pytest.raises(RPCError):
                            await worker.call_env_tools(
                                env,
                                [ToolRequest(name="", arguments="{bad")],
                            )
                finally:
                    await worker.aclose_env_clients()
                assert not worker._env_root_clients

        asyncio.run(run())

        # WeakKeyDictionary loop isolation: sequential asyncio.run() calls on the same
        # worker never reuse a closed-loop root client and evict closed loops automatically.
        srv = EnvServer(_WhiteBoxSearchEnv, num_envs=2)
        srv_url = srv.start_background()
        try:
            worker = _make_group_worker(MultiAgentLoopWorker)
            worker.env_endpoint = srv_url

            async def _step_once() -> str:
                async with worker.open_env() as env:
                    obs, _ = await env.reset(options={"question": "q"})
                    return obs

            assert asyncio.run(_step_once()) == "q"
            assert asyncio.run(_step_once()) == "q"

            async def _step_and_close() -> None:
                async with worker.open_env() as env:
                    await env.reset(options={"question": "q3"})
                await worker.aclose_env_clients()

            asyncio.run(_step_and_close())
            assert not worker._env_root_clients
        finally:
            srv.stop_background()

    def test_heterogeneous_multi_env_runner_and_targeted_group_cancel(self):
        import time
        from uuid import uuid4

        from rlinf.envs import AgentEnv, EnvRegistry, EnvServer, register_env
        from rlinf.runners.agent_runner import RunnerEnvServer
        from rlinf.scheduler.connection.http import RPCError

        class _AlphaEnv(AgentEnv):
            def setup(self, sample: dict) -> str:
                return f"alpha:{sample.get('id', '')}"

            async def step(self, action):
                if action == "hang":
                    await asyncio.sleep(30.0)
                return f"alpha:{action}", 0.0, False, False, {}

            def evaluate(self, sample: dict | None = None) -> float:
                del sample
                return 1.0

        class _BetaEnv(AgentEnv):
            def setup(self, sample: dict) -> str:
                return f"beta:{sample.get('id', '')}"

            async def step(self, action):
                if action == "hang":
                    await asyncio.sleep(30.0)
                return f"beta:{action}", 0.0, False, False, {}

            def evaluate(self, sample: dict | None = None) -> float:
                del sample
                return 2.0

        alpha_name = f"hetero_alpha_{uuid4().hex[:8]}"
        beta_name = f"hetero_beta_{uuid4().hex[:8]}"
        register_env(alpha_name, override=True)(_AlphaEnv)
        register_env(beta_name, override=True)(_BetaEnv)
        try:
            # 1. Heterogeneous RunnerEnvServer mixing managed + external endpoints.
            ext_beta = EnvServer(_BetaEnv, num_envs=2)
            ext_beta_url = ext_beta.start_background()
            try:
                cfg_hetero = OmegaConf.create(
                    {
                        "env": {
                            "train": {
                                "envs": {
                                    "alpha": {
                                        "env_type": alpha_name,
                                        "total_num_envs": 2,
                                    },
                                    "beta": {
                                        "endpoint": ext_beta_url,
                                    },
                                }
                            }
                        }
                    }
                )
                ctrl = RunnerEnvServer(cfg_hetero, split="train")
                endpoints = ctrl.start()
                assert isinstance(endpoints, dict)
                assert set(endpoints) == {"alpha", "beta"}
                assert endpoints["beta"] == ext_beta_url
                assert set(ctrl._servers) == {"alpha"}
                assert ctrl.endpoint == endpoints

                async def _run_multi_env() -> None:
                    from rlinf.envs import EnvClient

                    worker = _make_group_worker(AgentLoopWorker)
                    worker.init_worker(
                        None,
                        None,
                        {},
                        {},
                        None,
                        env_endpoint=endpoints,
                    )
                    try:
                        assert worker.env_endpoint == endpoints

                        # F7: Ad-hoc open_env(group_id=...) outside a group runner must
                        # not leak keys into _group_env_targets, and _cancel_env_group
                        # reuses an existing non-auto root client instead of spawning "auto".
                        async with worker.open_env(
                            env_name="alpha", group_id="adhoc", transport="http-json"
                        ) as adhoc_env:
                            await adhoc_env.reset(options={"id": "adhoc"})
                        assert not worker._group_env_targets
                        loop = asyncio.get_running_loop()
                        before_keys = set(worker._env_root_clients[loop].keys())
                        await worker._cancel_env_group("adhoc")
                        assert (
                            worker._normalize_env_urls(endpoints["alpha"]),
                            "auto",
                        ) not in worker._env_root_clients[loop]
                        # Cleanly remove beta fallback root if _cancel_env_group touched beta.
                        assert (
                            worker._normalize_env_urls(endpoints["alpha"]),
                            "http-json",
                        ) in before_keys

                        # Validation errors on ambiguous / unknown env_name.
                        with pytest.raises(ValueError, match="Multiple EnvServer"):
                            worker.open_env()
                        with pytest.raises(KeyError, match="Unknown env_name"):
                            worker.open_env(env_name="gamma")
                        with pytest.raises(ValueError, match="not both"):
                            worker.open_env(env_name="alpha", endpoint=ext_beta_url)

                        # Concurrent open_env(env_name=...) routes to distinct servers.
                        async with (
                            worker.open_env(env_name="alpha") as a_env,
                            worker.open_env(env_name="beta") as b_env,
                        ):
                            obs_a, _ = await a_env.reset(options={"id": "1"})
                            obs_b, _ = await b_env.reset(options={"id": "2"})
                            assert obs_a == "alpha:1"
                            assert obs_b == "beta:2"

                        # Discard on group 88 (which touched alpha via open_env) cancels
                        # alpha server-side without sending /cancel_group to beta.
                        async with EnvClient(
                            ext_beta_url, default_group_id=88
                        ) as b_untouched:
                            await b_untouched.reset(options={"id": "untouched"})

                            sibling_started = asyncio.Event()
                            sibling_errors: list[BaseException] = []
                            call_idx = 0

                            async def _query(prompt_ids):
                                del prompt_ids
                                nonlocal call_idx
                                idx = call_idx
                                call_idx += 1
                                if idx == 0:
                                    async with worker.open_env(
                                        env_name="alpha"
                                    ) as a_hang:
                                        await a_hang.reset(options={"id": "hang"})
                                        sibling_started.set()
                                        step_task = asyncio.create_task(
                                            a_hang.step("hang")
                                        )
                                        try:
                                            await asyncio.shield(step_task)
                                        except asyncio.CancelledError:
                                            try:
                                                await asyncio.wait_for(
                                                    step_task, timeout=4.0
                                                )
                                            except BaseException as exc:
                                                sibling_errors.append(exc)
                                            raise
                                await asyncio.wait_for(
                                    sibling_started.wait(), timeout=3.0
                                )
                                await asyncio.sleep(0.1)
                                raise GroupDiscarded("alpha_discard")

                            worker.run_one_query = _query
                            out_ch = _QueueChannel()
                            t0 = time.monotonic()
                            await worker.run_agentloop_rollout_group(
                                [1, 2],
                                "ok",
                                group_size=2,
                                output_channel=out_ch,
                                group_id=88,
                            )
                            assert time.monotonic() - t0 < 5.0
                            assert len(sibling_errors) == 1
                            assert isinstance(sibling_errors[0], RPCError)
                            assert isinstance(out_ch.get_nowait(), DiscardedGroup)
                            assert 88 not in worker._group_env_targets
                            # Beta was not touched by group 88 through worker.open_env,
                            # so its allocation remains intact.
                            b_out, *_ = await b_untouched.step("ping")
                            assert b_out == "beta:ping"
                    finally:
                        await worker.aclose_env_clients()

                try:
                    asyncio.run(_run_multi_env())
                finally:
                    ctrl.stop()
                assert not ctrl._servers and ctrl.endpoint is None

                # 2. Partial-failure rollback stops already-started server cleanly.
                cfg_bad_second = OmegaConf.create(
                    {
                        "env": {
                            "train": {
                                "envs": {
                                    "alpha": {
                                        "env_type": alpha_name,
                                        "total_num_envs": 1,
                                    },
                                    "broken": {},
                                }
                            }
                        }
                    }
                )
                ctrl_bad = RunnerEnvServer(cfg_bad_second, split="train")
                with pytest.raises(ValueError, match="endpoint.*env_type"):
                    ctrl_bad.start()
                assert not ctrl_bad._servers and ctrl_bad.endpoint is None

                # 3. Mode-level endpoint rejected alongside envs, and multi-node hints env_<name>.
                cfg_mode_ep = OmegaConf.create(
                    {
                        "env": {
                            "train": {
                                "endpoint": ext_beta_url,
                                "envs": {"beta": {"endpoint": ext_beta_url}},
                            }
                        }
                    }
                )
                with pytest.raises(ValueError, match="env.train.endpoint"):
                    RunnerEnvServer(cfg_mode_ep, split="train").start()

                cfg_multi = OmegaConf.create(
                    {
                        "cluster": {"num_nodes": 2},
                        "env": {
                            "train": {
                                "envs": {
                                    "alpha": {
                                        "env_type": alpha_name,
                                        "total_num_envs": 2,
                                    }
                                }
                            }
                        },
                    }
                )
                with pytest.raises(
                    ValueError, match="cluster.component_placement.env_alpha"
                ):
                    RunnerEnvServer(cfg_multi, split="train").start()
            finally:
                ext_beta.stop_background()
        finally:
            EnvRegistry.unregister(alpha_name)
            EnvRegistry.unregister(beta_name)
