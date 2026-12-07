from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import logging

# Copyright 2025 The RLinf Authors.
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
import os
import pickle
import subprocess
import sys
import tempfile
import threading
import time
import types
import uuid
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock
from unittest.mock import patch

import pytest
import ray
from omegaconf import OmegaConf

import rlinf.scheduler.hardware.accelerators.intel_gpu as intel_module
import rlinf.scheduler.hardware.accelerators.nvidia_gpu as nv_module
from rlinf.scheduler import (
    AcceleratorType,
    Cluster,
    NodePlacementStrategy,
    PackedPlacementStrategy,
    Tracer,
    Worker,
    WorkerAddress,
)
from rlinf.scheduler.cluster.utils import DistributedRayLogCollector
from rlinf.scheduler.hardware import AcceleratorUtil
from rlinf.scheduler.hardware.accelerators.intel_gpu import IntelGPUManager
from rlinf.scheduler.hardware.accelerators.nvidia_gpu import NvidiaGPUManager
from rlinf.scheduler.manager.coll_manager import CollectiveManager
from rlinf.scheduler.manager.manager import Manager

MAX_NON_NV_ACCELERATORS = 2


def accelerator_is_available():
    """Return whether the Worker accelerator backend is available."""
    return (
        Worker.torch_platform is not None
        and hasattr(Worker.torch_platform, "is_available")
        and Worker.torch_platform.is_available()
    )


def available_accelerators(total: int) -> int:
    """Return accelerator count capped to MAX_NON_NV_ACCELERATORS off NVIDIA."""
    if Worker.accelerator_type == AcceleratorType.NV_GPU:
        return total
    return min(total, MAX_NON_NV_ACCELERATORS)


# Fixture to provide a ClusterResource instance for the test session
@pytest.fixture(scope="module")
def cluster():
    """Provides a ClusterResource instance for the tests."""
    # Use a small, fixed number of GPUs for consistent testing
    return Cluster(num_nodes=1)


# A basic Worker class for testing purposes
class BasicTestWorker(Worker):
    """A simple Worker implementation for testing basic functionality."""

    def __init__(self, arg1=None):
        super().__init__()
        self.arg1 = arg1
        self.initialized = True

    def get_rank(self):
        return self._rank

    def get_world_size(self):
        return self._world_size

    def get_init_arg(self):
        return self.arg1


# A WorkerGroup-decorated class for testing distributed functionality
class DistributedTestWorker(Worker):
    """A WorkerGroup for testing distributed operations."""

    def __init__(self):
        super().__init__()

    def get_env_info(self):
        """Returns a dictionary of environment information for the worker."""
        return {
            "rank": self._rank,
            "world_size": self._world_size,
            "node_id": self._cluster_node_rank,
            "gpu_id": self._local_accelerator_rank,
            "node_local_rank": self._node_local_rank,
        }

    def sum_with_rank(self, value):
        """Adds the worker's rank to the given value."""
        return value + self._rank


class TestClusterResource:
    """Tests for the ClusterResource class."""

    def test_cluster_initialization(self, cluster: Cluster):
        """Verify that the cluster is initialized with correct properties."""
        assert cluster._num_nodes == 1
        if accelerator_is_available():
            assert cluster.num_accelerators >= 1


class TestWorkerAddress:
    """Tests for the WorkerAddress class."""

    def test_worker_address_naming(self):
        """Verify that WorkerAddress generates correct names."""
        addr = WorkerAddress("MyWorkerGroup", 5)
        assert addr.root_group_name == "MyWorkerGroup"
        assert addr.rank == 5
        assert addr.get_name() == "MyWorkerGroup:5"


class StaticMethodWorker(Worker):
    """A Worker exposing a public staticmethod, wrapped by WorkerMeta."""

    @staticmethod
    def add(first: int, second: int) -> int:
        return first + second


class TestWorkerMeta:
    """Tests for the WorkerMeta method wrapping."""

    def test_staticmethod_stays_a_staticmethod(self):
        """Verify WorkerMeta does not turn a staticmethod into an instance method."""
        assert isinstance(StaticMethodWorker.__dict__["add"], staticmethod)

    def test_staticmethod_call_does_not_rebind_self(self):
        """Verify calling a staticmethod through an instance passes no self."""
        worker = object.__new__(StaticMethodWorker)
        assert worker.add(1, 2) == 3
        assert StaticMethodWorker.add(1, 2) == 3


class TestManagerNamespace:
    """Tests for manager namespace propagation."""

    def test_manager_runtime_env_vars_include_cluster_namespace(self):
        """Verify manager runtime env always includes the cluster namespace."""
        with mock.patch.object(Cluster, "NAMESPACE", "test-namespace"):
            runtime_env = Manager.get_runtime_env_vars()

        assert runtime_env["CLUSTER_NAMESPACE"] == "test-namespace"

    def test_sync_cluster_namespace_from_env(self):
        """Verify manager syncs the cluster namespace from its runtime env."""
        with mock.patch.object(Cluster, "NAMESPACE", "original-namespace"):
            with mock.patch.dict(
                os.environ, {"CLUSTER_NAMESPACE": "env-namespace"}, clear=False
            ):
                CollectiveManager()
                assert Cluster.NAMESPACE == "env-namespace"


class TestWorkerGroup:
    """Tests for the WorkerGroup class and its interactions."""

    def test_worker_group_creation(self, cluster: Cluster):
        """Verify that a WorkerGroup can be created successfully."""
        placement = None
        if accelerator_is_available():
            num_workers = available_accelerators(cluster.num_accelerators)
            if Worker.accelerator_type != AcceleratorType.NV_GPU:
                placement = PackedPlacementStrategy(0, num_workers - 1)
        else:
            num_workers = 1
        worker_group = DistributedTestWorker.create_group().launch(
            cluster=cluster, placement_strategy=placement, name="dist_test_1"
        )

        # Check that the correct number of actors were created
        assert len(worker_group.worker_info_list) == num_workers

        # Verify that we can get results from the workers
        results = worker_group.get_env_info().wait()
        assert len(results) == num_workers
        ranks = sorted([info["rank"] for info in results])
        assert ranks == list(range(num_workers))

    def test_execute_on_all_workers(self, cluster: Cluster):
        """Test calling a method on all workers in a group."""
        if accelerator_is_available():
            num_workers = available_accelerators(cluster.num_accelerators)
            placement = PackedPlacementStrategy(0, num_workers - 1)
        else:
            num_workers = 1
            placement = NodePlacementStrategy([0])
        worker_group = DistributedTestWorker.create_group().launch(
            cluster=cluster, placement_strategy=placement, name="dist_test_2"
        )

        base_value = 10
        results = worker_group.sum_with_rank(base_value).wait()

        assert len(results) == num_workers
        expected_results = sorted([base_value + i for i in range(num_workers)])
        assert sorted(results) == expected_results

    def test_execute_on_specific_ranks(self, cluster: Cluster):
        """Test calling a method on a subset of workers in a group."""
        if accelerator_is_available():
            num_workers = available_accelerators(cluster.num_accelerators)
            if num_workers < 2:
                pytest.skip("Specific-rank test requires at least 2 accelerators.")
            placement = PackedPlacementStrategy(0, num_workers - 1)
        else:
            placement = NodePlacementStrategy([0] * 8)
        worker_group = DistributedTestWorker.create_group().launch(
            cluster=cluster, placement_strategy=placement, name="dist_test_3"
        )

        target_ranks = (0, 1)
        base_value = 20
        results = (
            worker_group.execute_on(*target_ranks).sum_with_rank(base_value).wait()
        )

        assert len(results) == len(target_ranks)
        expected_results = sorted([base_value + rank for rank in target_ranks])
        assert sorted(results) == expected_results

    def test_multiple_worker_groups(self, cluster: Cluster):
        """Test the creation and operation of multiple independent worker groups."""
        if accelerator_is_available():
            num_workers = available_accelerators(cluster.num_accelerators)
            placement = PackedPlacementStrategy(0, num_workers - 1)
        else:
            num_workers = 1
            placement = NodePlacementStrategy([0])
        group1 = DistributedTestWorker.create_group().launch(
            cluster=cluster, placement_strategy=placement, name="multi_group_1"
        )
        group2 = DistributedTestWorker.create_group().launch(
            cluster=cluster, placement_strategy=placement, name="multi_group_2"
        )

        # Call a method on group 1
        results1 = group1.sum_with_rank(100).wait()
        assert len(results1) == num_workers
        assert sorted(results1) == [100 + i for i in range(num_workers)]

        # Call a method on group 2
        results2 = group2.sum_with_rank(200).wait()
        assert len(results2) == num_workers
        assert sorted(results2) == [200 + i for i in range(num_workers)]


class TestLoadUserExtensions:
    """Tests for the Worker._load_user_extensions method."""

    def _create_mock_worker(self):
        """Create a minimal mock worker instance for testing _load_user_extensions."""
        worker = object.__new__(Worker)
        return worker

    def test_no_action_when_env_var_not_set(self):
        """Verify no action is taken when RLINF_EXT_MODULE is not set."""
        worker = self._create_mock_worker()
        os.environ.pop("RLINF_EXT_MODULE", None)

        with mock.patch("importlib.import_module") as mock_import:
            worker._load_user_extensions()
            mock_import.assert_not_called()

    def test_extension_module_loaded_and_register_called(self):
        """Verify extension module is loaded and register() is called."""
        worker = self._create_mock_worker()
        mock_module = types.ModuleType("mock_ext_module")
        mock_module.register = mock.Mock()

        with mock.patch.dict(os.environ, {"RLINF_EXT_MODULE": "mock_ext_module"}):
            with mock.patch("importlib.import_module", return_value=mock_module):
                worker._load_user_extensions()
                mock_module.register.assert_called_once()

    def test_extension_module_register_is_idempotent_for_same_module(self):
        """Verify repeated loading registers once and WeakSet does not pin modules."""
        import gc
        import weakref

        worker = self._create_mock_worker()
        mock_module = types.ModuleType("mock_ext_module_idempotent")
        mock_module.register = mock.Mock()
        reloaded_module = types.ModuleType("mock_ext_module_idempotent")
        reloaded_module.register = mock.Mock()
        module_ref = weakref.ref(mock_module)

        with mock.patch.dict(
            os.environ, {"RLINF_EXT_MODULE": "mock_ext_module_idempotent"}
        ):
            with mock.patch("importlib.import_module", return_value=mock_module):
                worker._load_user_extensions()
                worker._load_user_extensions()
                mock_module.register.assert_called_once()
            with mock.patch("importlib.import_module", return_value=reloaded_module):
                worker._load_user_extensions()
                reloaded_module.register.assert_called_once()

        del mock_module
        gc.collect()
        assert module_ref() is None


if __name__ == "__main__":
    pytest.main(["-v", __file__])


class LocalRayLogCollector(DistributedRayLogCollector):
    """Collector variant using local temp directories for testing."""

    def __init__(self, *args, logs_dir: Path, **kwargs):
        super().__init__(*args, **kwargs)
        self._logs_dir = logs_dir

    def _get_ray_logs_dir(self) -> Path:
        return self._logs_dir

    def _resolve_registered_workers(self, logs_dir: Path) -> None:
        # Keep worker-to-log mapping fully controlled by each test.
        return


def _new_collector(logs_dir: Path, output_dir: Path) -> LocalRayLogCollector:
    logger = logging.getLogger("test.distributed_log_collector")
    return LocalRayLogCollector(
        logger=logger,
        output_dir=output_dir,
        logs_dir=logs_dir,
        poll_interval_s=0.1,
    )


def test_collector_is_pickleable_even_after_start(tmp_path: Path):
    logs_dir = tmp_path / "ray_logs"
    output_dir = tmp_path / "split_logs"
    logs_dir.mkdir(parents=True)

    collector = _new_collector(logs_dir=logs_dir, output_dir=output_dir)
    assert collector.start() is True
    try:
        payload = pickle.dumps(collector)
        restored = pickle.loads(payload)
    finally:
        collector.stop()

    assert isinstance(restored, LocalRayLogCollector)
    assert restored._thread is None
    assert restored._started is False


def test_process_once_reads_from_start_and_appends_incrementally(tmp_path: Path):
    logs_dir = tmp_path / "ray_logs"
    output_dir = tmp_path / "split_logs"
    logs_dir.mkdir(parents=True)

    worker_log = logs_dir / "worker-w1-j1-123.out"
    worker_log.write_text("line-1\nline-2\n", encoding="utf-8")

    collector = _new_collector(logs_dir=logs_dir, output_dir=output_dir)
    collector._log_file_map[worker_log] = ("actor_group:0", "0")

    collector._process_once(logs_dir, new_file_offset_from_start=True)
    out_path = output_dir / "actor_group" / "rank_0.log"
    assert out_path.read_text(encoding="utf-8") == "line-1\nline-2\n"

    with worker_log.open("a", encoding="utf-8") as fp:
        fp.write("line-3\n")
    collector._process_once(logs_dir, new_file_offset_from_start=False)
    assert out_path.read_text(encoding="utf-8") == "line-1\nline-2\nline-3\n"

    collector.stop()


def test_process_once_skips_historical_content_for_new_file_in_loop(tmp_path: Path):
    logs_dir = tmp_path / "ray_logs"
    output_dir = tmp_path / "split_logs"
    logs_dir.mkdir(parents=True)

    worker_log = logs_dir / "worker-w2-j2-456.err"
    worker_log.write_text("old-line\n", encoding="utf-8")

    collector = _new_collector(logs_dir=logs_dir, output_dir=output_dir)
    collector._log_file_map[worker_log] = ("collector_group:1", "1")

    # Background loop behavior: new files start at EOF (historical lines are skipped).
    collector._process_once(logs_dir, new_file_offset_from_start=False)
    out_path = output_dir / "collector_group" / "rank_1.log"
    assert not out_path.exists()

    with worker_log.open("a", encoding="utf-8") as fp:
        fp.write("new-line\n")
    collector._process_once(logs_dir, new_file_offset_from_start=False)
    assert out_path.read_text(encoding="utf-8") == "new-line\n"

    collector.stop()


def test_start_stop_drains_remaining_logs_from_beginning(tmp_path: Path):
    logs_dir = tmp_path / "ray_logs"
    output_dir = tmp_path / "split_logs"
    logs_dir.mkdir(parents=True)

    collector = LocalRayLogCollector(
        logger=logging.getLogger("test.distributed_log_collector.stop"),
        output_dir=output_dir,
        logs_dir=logs_dir,
        poll_interval_s=2.0,
    )
    assert collector.start() is True

    # Let the thread run one iteration with an empty mapping, then wait.
    time.sleep(0.2)

    worker_log = logs_dir / "worker-w3-j3-789.out"
    worker_log.write_text("late-line-1\nlate-line-2\n", encoding="utf-8")
    collector._log_file_map[worker_log] = ("late_group:0", "0")

    # stop() performs drain with new_file_offset_from_start=True, so it should
    # capture complete content even if the background thread did not process it yet.
    collector.stop()

    out_path = output_dir / "late_group" / "rank_0.log"
    assert out_path.read_text(encoding="utf-8") == "late-line-1\nlate-line-2\n"


class CollectorIntegrationWorker(Worker):
    """Worker used for integration testing with Cluster and Ray."""

    def __init__(self):
        super().__init__()

    def emit_test_log(self, token: str) -> int:
        self.log_info(f"collector-integration-token {token}")
        print(f"collector-integration-stdout {token}", flush=True)
        print(f"collector-integration-stderr {token}", file=sys.stderr, flush=True)
        return os.getpid()


_cluster_reset_count = 0


def _reset_cluster_singleton() -> None:
    global _cluster_reset_count
    if ray.is_initialized():
        ray.shutdown()
        _cluster_reset_count += 1
    if hasattr(Cluster, "_instance"):
        instance = getattr(Cluster, "_instance")
        if instance is not None:
            instance._has_initialized = False
        delattr(Cluster, "_instance")
    # Use a fresh namespace per reset so dying named actors on a pre-started Ray head cannot collide.
    Cluster.NAMESPACE = (
        f"{Cluster.SYS_NAME}_reset_{_cluster_reset_count}"
        if _cluster_reset_count > 0
        else Cluster.SYS_NAME
    )


def test_cluster_launch_collects_real_worker_logs(tmp_path: Path):
    out_dir = tmp_path / "cluster_logs"
    token = f"collector-token-{uuid.uuid4().hex}"
    _reset_cluster_singleton()
    tests_root = Path(__file__).resolve().parent
    python_path_entries = [str(tests_root)]
    existing_pythonpath = os.environ.get("PYTHONPATH")
    if existing_pythonpath:
        python_path_entries.append(existing_pythonpath)
    python_path_value = os.pathsep.join(python_path_entries)
    cluster_cfg = OmegaConf.create(
        {
            "num_nodes": 1,
            "component_placement": {},
            "node_groups": [
                {
                    "label": "train",
                    "node_ranks": "0",
                    "env_configs": [
                        {
                            "node_ranks": "0",
                            "python_interpreter_path": sys.executable,
                            "env_vars": [{"PYTHONPATH": python_path_value}],
                        }
                    ],
                }
            ],
        }
    )

    cluster = None
    worker_group = None
    try:
        cluster = Cluster(cluster_cfg=cluster_cfg, distributed_log_dir=str(out_dir))
        worker_group = CollectorIntegrationWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0], node_group_label="train"),
            name="collector_integration_group",
        )
        pids = worker_group.emit_test_log(token).wait()
        assert len(pids) == 1
        worker_pid = pids[0]

        collector = cluster._distributed_log_collector
        assert collector is not None
        logs_dir = collector._get_ray_logs_dir()
        assert logs_dir is not None

        collector._stop_event.set()
        if collector._thread is not None:
            collector._thread.join(timeout=10)

        candidates = []
        bind_deadline = time.time() + 30
        while time.time() < bind_deadline and len(candidates) == 0:
            candidates = (
                list(logs_dir.glob(f"worker-*-*-{worker_pid}.out"))
                + list(logs_dir.glob(f"worker-*-{worker_pid}.out"))
                + list(logs_dir.glob(f"worker-*-*-{worker_pid}.err"))
                + list(logs_dir.glob(f"worker-*-{worker_pid}.err"))
            )
            if len(candidates) == 0:
                time.sleep(0.5)
        assert len(candidates) > 0, (
            "Did not find Ray worker log files for launched worker pid "
            f"{worker_pid} under {logs_dir}."
        )
        for candidate in candidates:
            collector._log_file_map[candidate] = ("collector_integration_group:0", "0")
            # Drop any offset the background loop may have recorded so the
            # from-start read below begins at byte 0 and captures the token.
            collector._file_offsets.pop(candidate, None)

        target_log = out_dir / "collector_integration_group" / "rank_0.log"
        deadline = time.time() + 30
        content = ""
        while time.time() < deadline:
            collector._process_once(logs_dir, new_file_offset_from_start=True)
            if target_log.exists():
                content = target_log.read_text(encoding="utf-8")
                if token in content:
                    break
            time.sleep(0.5)
        assert token in content, (
            "Did not find emitted integration token in collected worker log "
            f"within timeout. Current content:\n{content}"
        )
        collector.stop()
    finally:
        if worker_group is not None:
            worker_group._close()
        _reset_cluster_singleton()


class FakeProxy:
    """Stand-in for the tracer ManagerProxy that records events in memory."""

    def __init__(self):
        self.events = []

    def record(self, event):
        self.events.append(event)


class TestTracerManager:
    """Server-side test: the Tracer manager writes events to a JSONL file."""

    def test_record_and_finalize(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sub", "trace.jsonl")
            # Construct the manager as a plain object (no Ray actor needed).
            tracer = Tracer(path)
            tracer.record({"name": "a", "ph": "B", "ts": 1, "pid": "p", "tid": "main"})
            tracer.record({"name": "a", "ph": "E", "ts": 2, "pid": "p", "tid": "main"})
            assert tracer.finalize() == os.path.abspath(path)

            with open(path) as f:
                events = [json.loads(line) for line in f]
            assert [e["ph"] for e in events] == ["B", "E"]
            assert all(e["name"] == "a" for e in events)


class TestTracerEmit:
    """Client-side test: the emit API forwards well-formed events, or no-ops."""

    def teardown_method(self):
        Tracer._unavailable = False
        Tracer._labeled = False

    def test_emit_forwards_events(self, monkeypatch):
        proxy = FakeProxy()
        monkeypatch.setattr(Tracer, "_get", classmethod(lambda cls: proxy))
        monkeypatch.setattr(Tracer, "_pid", staticmethod(lambda: "driver"))
        Tracer._labeled = False

        with Tracer.trace_span("step", cat="runner", args={"i": 0}):
            Tracer.trace_begin("inner", cat="actor")
            Tracer.trace_end("inner", cat="actor")

        @Tracer.trace_func(cat="dec")
        def fn():
            return 7

        assert fn() == 7

        # A one-time process_name metadata event labels the process.
        meta = [e for e in proxy.events if e["ph"] == "M"]
        assert len(meta) == 1
        assert meta[0]["args"]["name"] == "driver"

        # Duration events are well-formed and balanced per name.
        spans = [e for e in proxy.events if e["ph"] in ("B", "E")]
        assert all({"name", "cat", "ph", "ts", "pid", "tid"} <= e.keys() for e in spans)
        step_begin = next(e for e in spans if e["name"] == "step" and e["ph"] == "B")
        assert step_begin["cat"] == "runner" and step_begin["args"] == {"i": 0}
        for name in ("step", "inner", "fn"):
            phs = sorted(e["ph"] for e in spans if e["name"] == name)
            assert phs == ["B", "E"]

    def test_disabled_is_noop(self):
        # When the tracer manager is unavailable, every emit API is a no-op.
        Tracer._unavailable = True

        Tracer.trace_begin("noop")
        Tracer.trace_end("noop")
        with Tracer.trace_span("noop"):
            pass

        @Tracer.trace_func
        def fn():
            return 42

        assert fn() == 42
        assert Tracer._get() is None


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])


@pytest.fixture(autouse=True)
def _reset_profiling_flag():
    """Reset module-level flag between tests for isolation."""
    nv_module._nv_profiling_active = False
    yield
    nv_module._nv_profiling_active = False


class TestStartStop:
    """NvidiaGPUManager.start_profiling / stop_profiling drive torch.cuda.profiler."""

    def test_start_sets_active_and_calls_cuda_profiler_start(self):
        with patch("torch.cuda.profiler.start") as mock_start:
            NvidiaGPUManager.start_profiling(step_idx=5)
        assert NvidiaGPUManager.is_profiling_active() is True
        mock_start.assert_called_once_with()

    def test_stop_clears_active_and_calls_cuda_profiler_stop(self):
        with patch("torch.cuda.profiler.start"):
            NvidiaGPUManager.start_profiling()
        with patch("torch.cuda.profiler.stop") as mock_stop:
            NvidiaGPUManager.stop_profiling()
        assert NvidiaGPUManager.is_profiling_active() is False
        mock_stop.assert_called_once_with()

    def test_double_start_is_idempotent(self):
        with patch("torch.cuda.profiler.start") as mock_start:
            NvidiaGPUManager.start_profiling()
            NvidiaGPUManager.start_profiling()
        assert mock_start.call_count == 1

    def test_stop_without_start_is_noop(self):
        with patch("torch.cuda.profiler.stop") as mock_stop:
            NvidiaGPUManager.stop_profiling()
        mock_stop.assert_not_called()


class TestProfilingRangeSync:
    """NvidiaGPUManager.profiling_range on sync code is transparent off / wraps on."""

    def test_passes_through_when_inactive(self):
        results = []
        with NvidiaGPUManager.profiling_range("test/op"):
            results.append(42)
        assert results == [42]
        assert NvidiaGPUManager.is_profiling_active() is False

    def test_emits_range_when_active(self):
        with patch("torch.cuda.profiler.start"):
            NvidiaGPUManager.start_profiling()

        with (
            patch("torch.cuda.nvtx.range_push") as mock_range_push,
            patch("torch.cuda.nvtx.range_pop") as mock_range_pop,
        ):
            with NvidiaGPUManager.profiling_range("test/op", color="green"):
                pass

        mock_range_push.assert_called_once_with("test/op")
        mock_range_pop.assert_called_once_with()

    def test_ends_range_on_exception(self):
        with patch("torch.cuda.profiler.start"):
            NvidiaGPUManager.start_profiling()

        with (
            patch("torch.cuda.nvtx.range_push") as mock_range_push,
            patch("torch.cuda.nvtx.range_pop") as mock_range_pop,
        ):
            with pytest.raises(ValueError, match="oops"):
                with NvidiaGPUManager.profiling_range("test/op"):
                    raise ValueError("oops")

        mock_range_push.assert_called_once_with("test/op")
        mock_range_pop.assert_called_once_with()


class TestProfilingRangeAsync:
    """profiling_range works correctly inside async coroutines."""

    def test_passes_through_when_inactive(self):
        async def coro():
            with NvidiaGPUManager.profiling_range("test/async_op"):
                return 99

        assert asyncio.run(coro()) == 99

    def test_emits_range_when_active(self):
        with patch("torch.cuda.profiler.start"):
            NvidiaGPUManager.start_profiling()

        async def coro():
            with NvidiaGPUManager.profiling_range("test/async_op"):
                return 7

        with (
            patch("torch.cuda.nvtx.range_push") as mock_range_push,
            patch("torch.cuda.nvtx.range_pop") as mock_range_pop,
        ):
            result = asyncio.run(coro())

        assert result == 7
        mock_range_push.assert_called_once_with("test/async_op")
        mock_range_pop.assert_called_once_with()


def test_get_torch_platform_adds_ipc_collect_when_missing(monkeypatch):
    torch_module = ModuleType("torch")
    xpu_platform = SimpleNamespace()
    torch_module.xpu = xpu_platform
    monkeypatch.setitem(sys.modules, "torch", torch_module)

    result = IntelGPUManager.get_torch_platform()

    assert result is xpu_platform
    assert hasattr(xpu_platform, "ipc_collect")
    assert callable(xpu_platform.ipc_collect)
    assert xpu_platform.ipc_collect() is None


def test_get_torch_platform_keeps_existing_ipc_collect(monkeypatch):
    torch_module = ModuleType("torch")
    sentinel = object()

    def _existing_ipc_collect():
        return sentinel

    xpu_platform = SimpleNamespace(ipc_collect=_existing_ipc_collect)
    torch_module.xpu = xpu_platform
    monkeypatch.setitem(sys.modules, "torch", torch_module)

    result = IntelGPUManager.get_torch_platform()

    assert result is xpu_platform
    assert xpu_platform.ipc_collect is _existing_ipc_collect
    assert xpu_platform.ipc_collect() is sentinel


_INTEL_EGL_UUIDS = [bytes([idx]) * 16 for idx in range(4)]
_INTEL_EGL_INDEX_BY_UUID = {
    _INTEL_EGL_UUIDS[0]: 2,
    _INTEL_EGL_UUIDS[1]: 3,
    _INTEL_EGL_UUIDS[2]: 0,
    _INTEL_EGL_UUIDS[3]: 1,
    b"\xff" * 16: 4,
}


class TestIntelGPUManager:
    """CPU unit tests for IntelGPUManager selector, discovery, oneCCL, and EGL logic."""

    @pytest.fixture(autouse=True)
    def _clean_intel_state(self, monkeypatch):
        for name in (
            "ONEAPI_DEVICE_SELECTOR",
            "NODE_LOCAL_RANK",
            "NODE_LOCAL_WORLD_SIZE",
            "MUJOCO_GL",
            *intel_module.EGL_DEVICE_ID_ENV_VARS,
        ):
            monkeypatch.delenv(name, raising=False)
        intel_module._egl_index_by_level_zero_device.cache_clear()
        yield
        intel_module._egl_index_by_level_zero_device.cache_clear()

    def _mock_egl_topology(self, monkeypatch):
        monkeypatch.setattr(
            intel_module,
            "_query_level_zero_device_uuids",
            lambda: list(_INTEL_EGL_UUIDS),
        )
        monkeypatch.setattr(
            intel_module,
            "_query_egl_index_by_device_uuid",
            lambda: dict(_INTEL_EGL_INDEX_BY_UUID),
        )

    def test_accelerator_env_var_and_visible_devices_round_trip(self, monkeypatch):
        env_vars = IntelGPUManager.get_accelerator_env_var(["2", "3"])

        assert env_vars == {
            "RAY_EXPERIMENTAL_NOSET_ONEAPI_DEVICE_SELECTOR": "1",
            "ONEAPI_DEVICE_SELECTOR": "level_zero:2,3",
        }
        monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", env_vars["ONEAPI_DEVICE_SELECTOR"])
        assert IntelGPUManager.get_visible_devices() == [2, 3]

    def test_accelerator_env_var_omits_selector_when_empty(self):
        assert IntelGPUManager.get_accelerator_env_var([]) == {
            "RAY_EXPERIMENTAL_NOSET_ONEAPI_DEVICE_SELECTOR": "1",
        }

    def test_visible_devices_accepts_bare_and_prefixed_ids(self, monkeypatch):
        monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", " 2 , 3 ")
        assert IntelGPUManager.get_visible_devices() == [2, 3]

        monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:0,1")
        assert IntelGPUManager.get_visible_devices() == [0, 1]

    @pytest.mark.parametrize(
        "selector",
        [None, "", "NoDevFiles", "*", "gpu", "level_zero:*", "level_zero:gpu"],
    )
    def test_visible_devices_returns_empty_for_unset_or_wildcard_selectors(
        self, monkeypatch, selector
    ):
        if selector is not None:
            monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", selector)

        assert IntelGPUManager.get_visible_devices() == []

    @pytest.mark.parametrize("selector", ["opencl:0", "level_zero:0,gpu", "abc"])
    def test_visible_devices_rejects_non_level_zero_or_invalid_selector(
        self, monkeypatch, selector
    ):
        monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", selector)

        with pytest.raises(ValueError, match="ONEAPI_DEVICE_SELECTOR"):
            IntelGPUManager.get_visible_devices()

    def test_get_num_devices_prefers_ray_and_falls_back_to_torch_xpu(self, monkeypatch):
        torch_module = ModuleType("torch")
        torch_module.xpu = SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 4,
        )
        monkeypatch.setitem(sys.modules, "torch", torch_module)

        monkeypatch.setattr(
            intel_module.IntelGPUAcceleratorManager,
            "get_current_node_num_accelerators",
            lambda: 2,
        )
        assert IntelGPUManager.get_num_devices() == 2

        monkeypatch.setattr(
            intel_module.IntelGPUAcceleratorManager,
            "get_current_node_num_accelerators",
            lambda: 0,
        )
        assert IntelGPUManager.get_num_devices() == 4

        torch_module.xpu.is_available = lambda: False
        assert IntelGPUManager.get_num_devices() == 0

    def test_get_accelerator_model_prefers_ray_and_falls_back_to_torch_xpu(
        self, monkeypatch
    ):
        torch_module = ModuleType("torch")
        torch_module.xpu = SimpleNamespace(
            is_available=lambda: True,
            get_device_name=lambda idx: f"Intel Arc Pro B70 ({idx})",
        )
        monkeypatch.setitem(sys.modules, "torch", torch_module)

        monkeypatch.setattr(
            intel_module.IntelGPUAcceleratorManager,
            "get_current_node_accelerator_type",
            lambda: "Intel-GPU-B70-Graphics",
        )
        assert IntelGPUManager.get_accelerator_model() == "Intel-GPU-B70-Graphics"

        monkeypatch.setattr(
            intel_module.IntelGPUAcceleratorManager,
            "get_current_node_accelerator_type",
            lambda: None,
        )
        assert IntelGPUManager.get_accelerator_model() == "Intel Arc Pro B70 (0)"

        torch_module.xpu.is_available = lambda: False
        assert IntelGPUManager.get_accelerator_model() == "Intel-GPU"

    def test_device_discovery_propagates_unexpected_errors(self, monkeypatch):
        def _boom():
            raise RuntimeError("driver broken")

        monkeypatch.setattr(
            intel_module.IntelGPUAcceleratorManager,
            "get_current_node_num_accelerators",
            _boom,
        )
        with pytest.raises(RuntimeError, match="driver broken"):
            IntelGPUManager.get_num_devices()

        monkeypatch.setattr(
            intel_module.IntelGPUAcceleratorManager,
            "get_current_node_accelerator_type",
            _boom,
        )
        with pytest.raises(RuntimeError, match="driver broken"):
            IntelGPUManager.get_accelerator_model()

    def test_get_egl_device_id_maps_uuids_and_caches_queries(self, monkeypatch):
        calls = []

        def query_ze():
            calls.append("ze")
            return list(_INTEL_EGL_UUIDS)

        def query_egl():
            calls.append("egl")
            return dict(_INTEL_EGL_INDEX_BY_UUID)

        monkeypatch.setattr(intel_module, "_query_level_zero_device_uuids", query_ze)
        monkeypatch.setattr(intel_module, "_query_egl_index_by_device_uuid", query_egl)

        assert [IntelGPUManager.get_egl_device_id(i) for i in range(4)] == [
            2,
            3,
            0,
            1,
        ]
        assert IntelGPUManager.get_egl_device_id("2") == 0
        assert IntelGPUManager.get_egl_device_id(4) is None
        assert IntelGPUManager.get_egl_device_id("GPU-uuid") is None
        assert calls == ["ze", "egl"]

    @pytest.mark.parametrize("exc_cls", [OSError, RuntimeError])
    def test_get_egl_device_id_returns_none_when_native_query_fails(
        self, monkeypatch, exc_cls
    ):
        def unavailable():
            raise exc_cls("native library unavailable")

        monkeypatch.setattr(intel_module, "_query_level_zero_device_uuids", unavailable)
        assert IntelGPUManager.get_egl_device_id(0) is None

    def test_worker_local_env_var_sets_oneccl_and_mapped_egl_device(self, monkeypatch):
        self._mock_egl_topology(monkeypatch)
        monkeypatch.setenv("NODE_LOCAL_RANK", "1")
        monkeypatch.setenv("NODE_LOCAL_WORLD_SIZE", "4")
        monkeypatch.setenv("MUJOCO_GL", "egl")

        env_vars = AcceleratorUtil.get_worker_local_env_var(
            AcceleratorType.INTEL_GPU, [3, 2]
        )

        assert env_vars == {
            "CCL_PROCESS_LAUNCHER": "none",
            "CCL_LOCAL_RANK": "1",
            "CCL_LOCAL_SIZE": "4",
            "MUJOCO_EGL_DEVICE_ID": "1",
            "EGL_DEVICE_ID": "1",
        }

    def test_worker_local_env_var_falls_back_to_level_zero_id_without_egl_map(
        self, monkeypatch
    ):
        def unavailable():
            raise OSError("libze_loader.so.1 is not loadable")

        monkeypatch.setattr(intel_module, "_query_level_zero_device_uuids", unavailable)
        monkeypatch.setenv("MUJOCO_GL", "egl")

        env_vars = IntelGPUManager.get_worker_local_env_var([3])

        assert env_vars == {
            "MUJOCO_EGL_DEVICE_ID": "3",
            "EGL_DEVICE_ID": "3",
        }

    @pytest.mark.parametrize("backend", ["osmesa", "glx"])
    def test_worker_local_env_var_skips_egl_for_cpu_rendering_or_no_gpus(
        self, monkeypatch, backend
    ):
        self._mock_egl_topology(monkeypatch)
        monkeypatch.setenv("NODE_LOCAL_RANK", "0")
        monkeypatch.setenv("NODE_LOCAL_WORLD_SIZE", "2")
        monkeypatch.setenv("MUJOCO_GL", backend)

        expected = {
            "CCL_PROCESS_LAUNCHER": "none",
            "CCL_LOCAL_RANK": "0",
            "CCL_LOCAL_SIZE": "2",
        }
        assert IntelGPUManager.get_worker_local_env_var([3]) == expected

        monkeypatch.setenv("MUJOCO_GL", "egl")
        assert IntelGPUManager.get_worker_local_env_var([]) == expected


_PATCHER_UNDER_TEST = "_rlinf_utils_patcher_under_test"
_TEST_MODULE_NAMES = (
    "flash_attn",
    "rlinf_test_missing_cuda_dep",
    "rlinf_test_missing_cuda_pkg",
    "rlinf_test_loaded_dep",
)


def _load_patcher_module():
    patcher_path = (
        Path(__file__).resolve().parents[2] / "rlinf" / "utils" / "patcher.py"
    )
    spec = importlib.util.spec_from_file_location(
        _PATCHER_UNDER_TEST,
        patcher_path,
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


Patcher = _load_patcher_module().Patcher


def _remove_test_modules() -> None:
    for root_name in _TEST_MODULE_NAMES:
        for module_name in list(sys.modules):
            if module_name == root_name or module_name.startswith(f"{root_name}."):
                del sys.modules[module_name]


@pytest.fixture(autouse=True)
def clean_patcher_state():
    originals = {
        name: sys.modules[name] for name in _TEST_MODULE_NAMES if name in sys.modules
    }
    _remove_test_modules()
    Patcher.clear()
    yield
    Patcher.clear()
    _remove_test_modules()
    sys.modules.update(originals)


def test_skip_import_registers_stub_immediately():
    result = Patcher.skip_import("rlinf_test_missing_cuda_dep")

    assert result is Patcher
    stub_module = sys.modules["rlinf_test_missing_cuda_dep"]
    assert stub_module.__name__ == "rlinf_test_missing_cuda_dep"
    assert stub_module.some_kernel() is None


def test_skip_import_supports_submodule_imports():
    Patcher.skip_import("rlinf_test_missing_cuda_pkg")

    submodule = importlib.import_module("rlinf_test_missing_cuda_pkg.bert_padding")
    namespace = {}
    exec(
        "from rlinf_test_missing_cuda_pkg.bert_padding import unpad_input",
        namespace,
    )

    assert submodule is sys.modules["rlinf_test_missing_cuda_pkg.bert_padding"]
    assert namespace["unpad_input"]() is None


def test_skip_import_preserves_loaded_modules():
    loaded_module = types.ModuleType("rlinf_test_loaded_dep")
    loaded_module.existing_value = object()
    sys.modules["rlinf_test_loaded_dep"] = loaded_module

    Patcher.skip_import("rlinf_test_loaded_dep")

    assert sys.modules["rlinf_test_loaded_dep"] is loaded_module


def test_clear_stub_import_removes_stub_tree_only():
    Patcher.skip_import("rlinf_test_missing_cuda_dep")
    importlib.import_module("rlinf_test_missing_cuda_dep.bert_padding")

    result = Patcher.clear_stub_import("rlinf_test_missing_cuda_dep")

    assert result is Patcher
    assert "rlinf_test_missing_cuda_dep" not in sys.modules
    assert "rlinf_test_missing_cuda_dep.bert_padding" not in sys.modules


def test_clear_stub_import_preserves_real_modules():
    real_module = types.ModuleType("rlinf_test_loaded_dep")
    real_module.__file__ = "/site-packages/rlinf_test_loaded_dep/__init__.py"
    sys.modules["rlinf_test_loaded_dep"] = real_module

    Patcher.clear_stub_import("rlinf_test_loaded_dep")

    assert sys.modules["rlinf_test_loaded_dep"] is real_module


def test_clear_stub_import_removes_flash_attn_stub_tree_only():
    Patcher.skip_import("flash_attn")
    importlib.import_module("flash_attn.bert_padding")

    Patcher.clear_stub_import("flash_attn")

    assert "flash_attn" not in sys.modules
    assert "flash_attn.bert_padding" not in sys.modules


def test_clear_stub_import_preserves_real_flash_attn_module():
    real_flash_attn = types.ModuleType("flash_attn")
    real_flash_attn.__file__ = "/site-packages/flash_attn/__init__.py"
    sys.modules["flash_attn"] = real_flash_attn

    Patcher.clear_stub_import("flash_attn")

    assert sys.modules["flash_attn"] is real_flash_attn


@pytest.mark.placement
@pytest.mark.skipif(
    not accelerator_is_available() or Worker.accelerator_type != AcceleratorType.NV_GPU,
    reason="EmbodiedRewardWorker places its model on a CUDA device.",
)
def test_standalone_reward_worker_scores_multi_view_images(cluster: Cluster):
    import numpy as np

    from rlinf.workers.reward.reward_worker import EmbodiedRewardWorker

    reward_cfg = {
        "use_reward_model": True,
        "model": {
            "model_type": "resnet",
            "precision": "fp32",
            "pretrained": False,
            "image_size": [3, 32, 32],
            "camera_keys": ["wrist_1", "global"],
        },
    }
    group = EmbodiedRewardWorker.launch_for_realworld(
        reward_cfg=reward_cfg, node_rank=0, hardware_rank=0
    )
    try:
        group.init_worker().wait()
        rewards = group.compute_reward(
            {"reward_images": np.zeros((1, 2, 32, 32, 3), dtype=np.uint8)}
        ).wait()[0]
    finally:
        group._close()

    assert rewards.shape == (1, 1) and rewards.device.type == "cpu"
    assert 0.0 < rewards.item() < 1.0


def test_embodied_reward_worker_imports_without_training_dependencies():
    # Robot control nodes import this module to launch the reward worker.
    code = (
        "import sys\n"
        "import rlinf.workers.reward.embodied_reward_worker\n"
        "heavy = ('transformers', 'accelerate', 'peft', 'PIL',\n"
        "         'rlinf.hybrid_engines.fsdp.fsdp_model_manager')\n"
        "print([name for name in heavy if name in sys.modules])\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "[]"


def _async_sac_actor():
    """An async SAC actor with only the state its receive/stop path reads."""
    from rlinf.workers.actor.async_fsdp_sac_policy_worker import (
        AsyncEmbodiedSACFSDPPolicy,
    )

    actor = object.__new__(AsyncEmbodiedSACFSDPPolicy)
    actor._accelerator_type = AcceleratorType.NO_ACCEL
    actor._timer_metrics = {}
    actor._rollout_geometry = SimpleNamespace(shards_per_actor=lambda: 1)
    return actor


class _PendingChannel:
    """A channel whose next trajectory never arrives."""

    def __init__(self):
        self.requested = threading.Event()

    def get(self, async_op: bool = False):
        self.requested.set()
        if not async_op:
            threading.Event().wait(10)  # A blocking get would wait here.
        return SimpleNamespace(done=lambda: False)


class _ClosableDataset:
    def __init__(self):
        self.close_count = 0

    def close(self):
        self.close_count += 1


def test_async_sac_stop_ends_receive_thread_without_another_trajectory():
    async def run():
        actor = _async_sac_actor()
        actor.buffer_dataset = _ClosableDataset()
        channel = _PendingChannel()
        await actor.recv_rollout_trajectories(channel)
        assert await asyncio.to_thread(channel.requested.wait, 1)

        await asyncio.wait_for(actor.stop(), timeout=2)

        assert not actor._recv_rollout_thread.is_alive()
        assert actor._recv_queue.empty()

    asyncio.run(run())


def test_async_sac_stop_ends_training_that_waits_for_the_replay_buffer():
    async def run():
        actor = _async_sac_actor()
        actor.cfg = OmegaConf.create(
            {"actor": {}, "algorithm": {"replay_buffer": {"min_buffer_size": 10}}}
        )
        waits = []

        async def is_ready_async(min_buffer_size):
            waits.append(min_buffer_size)
            return False

        actor.replay_buffer = SimpleNamespace(is_ready_async=is_ready_async)
        actor._recv_queue = None
        training = asyncio.create_task(actor.run_training())
        while not waits:
            await asyncio.sleep(0)

        await actor.stop()

        # Reaching barrier() or an update would fail: no process group exists.
        assert await asyncio.wait_for(training, timeout=3) == {}

    asyncio.run(run())
