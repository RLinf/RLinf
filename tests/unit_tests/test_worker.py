from __future__ import annotations

import asyncio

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
import collections
import importlib
import importlib.util
import json
import logging
import os
import pickle
import sys
import tempfile
import threading
import time
import types
import urllib.request
import uuid
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock
from unittest.mock import patch

import pytest
import ray
import torch
from omegaconf import OmegaConf

import rlinf.scheduler.hardware.accelerators.iluvatar_gpu as iluvatar_module
import rlinf.scheduler.hardware.accelerators.intel_gpu as intel_module
import rlinf.scheduler.hardware.accelerators.kunlun_xpu as kunlun_module
import rlinf.scheduler.hardware.accelerators.nvidia_gpu as nv_module
from rlinf.scheduler import (
    AcceleratorType,
    Cluster,
    ConnectionManager,
    NodePlacementStrategy,
    PackedPlacementStrategy,
    Tracer,
    Worker,
    WorkerAddress,
)
from rlinf.scheduler.cluster.utils import DistributedRayLogCollector
from rlinf.scheduler.hardware import AcceleratorUtil
from rlinf.scheduler.hardware.accelerators.iluvatar_gpu import IluvatarGPUManager
from rlinf.scheduler.hardware.accelerators.intel_gpu import IntelGPUManager
from rlinf.scheduler.hardware.accelerators.kunlun_xpu import KunlunXPUManager
from rlinf.scheduler.hardware.accelerators.nvidia_gpu import NvidiaGPUManager
from rlinf.scheduler.manager.command_manager import CommandManager
from rlinf.scheduler.manager.manager import Manager
from rlinf.scheduler.manager.worker_manager import WorkerInfo, WorkerManager
from rlinf.scheduler.transport import TransportError
from rlinf.scheduler.worker.worker import (
    WorkerCMD,
    WorkerCMDResponse,
    WorkerCMDType,
    _TrackedRLock,
)
from rlinf.scheduler.worker.worker_group import WorkerGroup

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
    cluster_instance = Cluster(num_nodes=1)
    yield cluster_instance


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


class HttpTestWorker(Worker):
    """Worker exposing a small HTTP-callable surface for testing."""

    def __init__(self):
        super().__init__()

    def http_echo(self, value):
        return {"rank": self._rank, "value": value}

    async def async_http_echo(self, value):
        return {"rank": self._rank, "value": value}

    def call_peer_echo(self, value, dst_rank):
        return self.call_worker_func("http_echo", value, ranks=dst_rank)

    def call_peer_async_echo(self, value, dst_rank):
        return self.call_worker_func("async_http_echo", value, ranks=dst_rank)

    def hidden_echo(self, value):
        return {"rank": self._rank, "value": value}


class CrossGroupCallerWorker(Worker):
    """Worker used to call registered methods on another worker group."""

    def __init__(self):
        super().__init__()

    def call_group_echo(self, value, dst_group_name, dst_rank):
        return self.call_worker_func(
            "http_echo",
            value,
            group_name=dst_group_name,
            ranks=dst_rank,
        )


class MessageSenderWorker(Worker):
    """Worker that sends messages to a specific worker in another group."""

    def send_message(self, dst_group_name, dst_rank, message):
        self.send(
            {"from_rank": self._rank, "message": message}, dst_group_name, dst_rank
        )
        return {
            "sender_rank": self._rank,
            "sender_world_size": self._world_size,
            "sent_to": f"{dst_group_name}:{dst_rank}",
            "message": message,
        }


class MessageReceiverWorker(Worker):
    """Worker that receives messages from a specific worker in another group."""

    def recv_message(self, src_group_name, src_rank):
        payload = self.recv(src_group_name, src_rank)
        return {
            "receiver_rank": self._rank,
            "receiver_world_size": self._world_size,
            "received": payload,
        }


class TestClusterResource:
    """Tests for the ClusterResource class."""

    def test_cluster_initialization(self, cluster: Cluster):
        """Verify that the cluster is initialized with correct properties."""
        assert cluster.num_alive_nodes == 1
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
                ConnectionManager()
                assert Cluster.NAMESPACE == "env-namespace"


class TestWorkerGroup:
    """Tests for the WorkerGroup class and its interactions."""

    @staticmethod
    def _active_ranks(worker_group):
        return sorted(worker_info.rank for worker_info in worker_group.worker_info_list)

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

    def test_worker_group_scale_up_and_down(self, cluster: Cluster):
        """Verify worker group can scale up and down dynamically."""
        worker_group = DistributedTestWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="scale_group_1",
        )
        infos = worker_group.get_env_info().wait()
        assert sorted(info["rank"] for info in infos) == [0]
        assert all(info["world_size"] == 1 for info in infos)

        worker_group.scale_up(NodePlacementStrategy([0, 0]))
        infos = worker_group.get_env_info().wait()
        assert sorted(info["rank"] for info in infos) == [0, 1, 2]
        assert all(info["world_size"] == 3 for info in infos)

        worker_group.scale_down([1])
        infos = worker_group.get_env_info().wait()
        assert sorted(info["rank"] for info in infos) == [0, 2]
        assert all(info["world_size"] == 2 for info in infos)

        subset_infos = worker_group.execute_on(0, 2).get_env_info().wait()
        assert sorted(info["rank"] for info in subset_infos) == [0, 2]

    def test_worker_group_pickle_excludes_runtime_locks(self):
        worker_group = DistributedTestWorker.create_group()
        worker_group._inflight_results["call"] = mock.Mock()
        worker_group._active_recovery_ranks.add(1)
        worker_group._pending_recovery_ranks.add(2)

        restored = pickle.loads(pickle.dumps(worker_group))

        assert restored.worker_cls_name == worker_group.worker_cls_name
        assert restored.worker_group_name == worker_group.worker_group_name
        assert restored._is_owner is False
        assert restored._inflight_results == {}
        assert restored._active_recovery_ranks == set()
        assert restored._pending_recovery_ranks == set()

    def test_shutdown_worker_waits_for_actor_death(self):
        worker_group = object.__new__(WorkerGroup)
        worker_group._worker_group_name = "shutdown_wait_group"
        worker = mock.Mock()
        worker._shutdown.remote.return_value = "shutdown-ok"
        worker_info = WorkerGroup.WorkerRank(
            rank=1, worker=worker, unique_id="test_uid", generation=1
        )

        mock_wm = mock.Mock()
        mock_wm.get_worker_info.return_value = types.SimpleNamespace(
            unique_id="test_uid", alive=False
        )
        mock_wm.unregister_worker.return_value = ("req-shutdown-1", 2)

        with (
            mock.patch("ray.get", return_value=None),
            mock.patch("ray.kill") as kill_mock,
            mock.patch.object(
                Worker, "check_worker_alive", side_effect=[True, True, False]
            ) as alive_mock,
            mock.patch.object(Worker, "wait_for_cmd_responses") as wait_cmd_mock,
            mock.patch("time.sleep", return_value=None),
            mock.patch(
                "rlinf.scheduler.manager.WorkerManager.get_proxy",
                return_value=mock_wm,
            ),
        ):
            worker_group._shutdown_worker(worker_info)

        kill_mock.assert_called_once_with(worker)
        alive_mock.assert_called_with("shutdown_wait_group:1")
        mock_wm.unregister_worker.assert_called_once_with(
            WorkerAddress("shutdown_wait_group", 1),
            unique_id="test_uid",
            generation=1,
            return_notify_request=True,
            clear_auto_recovery=True,
        )
        wait_cmd_mock.assert_called_once_with("req-shutdown-1", 2, timeout_s=5.0)

    def test_shutdown_worker_kills_actor_when_shutdown_rpc_times_out(self):
        worker_group = object.__new__(WorkerGroup)
        worker_group._worker_group_name = "shutdown_timeout_group"
        worker = mock.Mock()
        worker._shutdown.remote.return_value = "shutdown-hanging"
        worker_info = WorkerGroup.WorkerRank(
            rank=0, worker=worker, unique_id="timeout_uid", generation=2
        )

        mock_wm = mock.Mock()
        mock_wm.get_worker_info.return_value = types.SimpleNamespace(
            unique_id="timeout_uid", alive=False
        )
        mock_wm.unregister_worker.return_value = None

        with (
            mock.patch(
                "ray.get", side_effect=ray.exceptions.GetTimeoutError("timed out")
            ) as get_mock,
            mock.patch("ray.kill") as kill_mock,
            mock.patch.object(Worker, "check_worker_alive", return_value=False),
            mock.patch(
                "rlinf.scheduler.manager.WorkerManager.get_proxy",
                return_value=mock_wm,
            ),
        ):
            worker_group._shutdown_worker(worker_info)

        get_mock.assert_called_once_with(
            "shutdown-hanging", timeout=WorkerGroup.SHUTDOWN_RPC_TIMEOUT_S
        )
        kill_mock.assert_called_once_with(worker)
        # Pre-kill unregister returned None, so post-kill safety unregister also runs.
        assert mock_wm.unregister_worker.call_count == 2
        mock_wm.unregister_worker.assert_called_with(
            WorkerAddress("shutdown_timeout_group", 0),
            unique_id="timeout_uid",
            generation=2,
            return_notify_request=True,
            clear_auto_recovery=True,
        )

    def test_worker_group_communication_after_scale_transitions(self, cluster: Cluster):
        """Verify point-to-point communication survives scale transitions."""
        sender_group = MessageSenderWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="scale_comm_sender_group",
        )
        receiver_group = MessageReceiverWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name="scale_comm_receiver_group",
        )

        def exchange(dst_rank, message):
            recv_work = receiver_group.execute_on(dst_rank).recv_message(
                "scale_comm_sender_group", 0
            )
            send_result = (
                sender_group.execute_on(0)
                .send_message("scale_comm_receiver_group", dst_rank, message)
                .wait()[0]
            )
            recv_result = recv_work.wait()[0]
            return send_result, recv_result

        send_result, recv_result = exchange(
            dst_rank=1,
            message="hello before scale_down",
        )
        assert self._active_ranks(receiver_group) == [0, 1]
        assert send_result["sent_to"] == "scale_comm_receiver_group:1"
        assert recv_result["receiver_rank"] == 1
        assert recv_result["receiver_world_size"] == 2
        assert recv_result["received"]["message"] == "hello before scale_down"

        receiver_group.scale_down([1])
        assert self._active_ranks(receiver_group) == [0]

        send_result, recv_result = exchange(
            dst_rank=0,
            message="hello after scale_down",
        )
        assert send_result["sent_to"] == "scale_comm_receiver_group:0"
        assert recv_result["receiver_rank"] == 0
        assert recv_result["receiver_world_size"] == 1
        assert recv_result["received"]["message"] == "hello after scale_down"

        receiver_group.scale_up(NodePlacementStrategy([0]))
        assert self._active_ranks(receiver_group) == [0, 1]

        send_result, recv_result = exchange(
            dst_rank=1,
            message="hello after scale_up",
        )
        assert send_result["sent_to"] == "scale_comm_receiver_group:1"
        assert recv_result["receiver_rank"] == 1
        assert recv_result["receiver_world_size"] == 2
        assert recv_result["received"]["message"] == "hello after scale_up"

    def test_worker_group_http_server(self, cluster: Cluster):
        """Verify WorkerGroup can expose registered worker methods over HTTP and upgraded transport."""
        from rlinf.scheduler import SyncHTTPClient

        if torch.cuda.is_available() and cluster.num_accelerators >= 2:
            placement = PackedPlacementStrategy(0, 1)
        else:
            placement = NodePlacementStrategy([0, 0])

        worker_group = HttpTestWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=placement,
            name="http_test_group",
        )

        server_info = worker_group.start_http_server()
        url = server_info.url
        base_url = f"http://{server_info.host}:{server_info.port}"
        assert server_info.host == cluster.get_node_ip(0)
        assert server_info.url == (
            f"http://{cluster.get_node_ip(0)}:{server_info.port}{server_info.path}"
        )

        try:
            os.environ.pop("HTTP_PROXY", None)
            os.environ.pop("http_proxy", None)
            os.environ.pop("HTTPS_PROXY", None)
            os.environ.pop("https_proxy", None)
            request = urllib.request.Request(
                url,
                data=b'{"function":"http_echo","ranks":[0],"args":["hello"]}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=10) as response:
                payload = json.loads(response.read().decode("utf-8"))

            assert payload["results"][0]["rank"] == 0
            assert payload["results"][0]["result"]["value"] == "hello"

            public_request = urllib.request.Request(
                url,
                data=b'{"function":"hidden_echo","args":["blocked"]}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(public_request, timeout=10) as response:
                public_payload = json.loads(response.read().decode("utf-8"))
            assert public_payload["results"][0]["rank"] == 0
            assert public_payload["results"][0]["result"]["value"] == "blocked"

            # RLinf HTTPClient auto-upgrades and passes torch.Tensor payloads zero-pickle.
            with SyncHTTPClient(base_url) as client:
                health = client.get("/healthz")
                assert health["status"] == "ok"
                assert "http_echo" in health["registered_functions"]
                tensor_arg = torch.arange(16, dtype=torch.float32)
                upgraded = client.post(
                    server_info.path,
                    {"function": "http_echo", "ranks": [0], "args": [tensor_arg]},
                )
                assert client.transport == "connection"
                assert torch.equal(
                    upgraded["results"][0]["result"]["value"], tensor_arg
                )
        finally:
            worker_group.stop_http_server()

    def test_worker_call_worker_func(self, cluster: Cluster):
        """Verify a worker can call another worker's registered method."""
        if torch.cuda.is_available() and cluster.num_accelerators >= 2:
            placement = PackedPlacementStrategy(0, 1)
        else:
            placement = NodePlacementStrategy([0, 0])

        worker_group = HttpTestWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=placement,
            name="http_channel_test_group",
        )

        responses = (
            worker_group.execute_on(0).call_peer_echo("hello", dst_rank=1).wait()[0]
        )
        assert len(responses) == 1
        assert responses[0].function_name == "http_echo"
        assert responses[0].success is True
        assert responses[0].rank == 1
        assert responses[0].result["value"] == "hello"

        async_responses = (
            worker_group.execute_on(0)
            .call_peer_async_echo("hello-async", dst_rank=1)
            .wait()[0]
        )
        assert len(async_responses) == 1
        assert async_responses[0].function_name == "async_http_echo"
        assert async_responses[0].success is True
        assert async_responses[0].rank == 1
        assert async_responses[0].result["value"] == "hello-async"

    def test_worker_call_worker_func_cross_group(self, cluster: Cluster):
        """Verify a worker can call a registered method in another worker group."""
        if torch.cuda.is_available() and cluster.num_accelerators >= 2:
            placement = PackedPlacementStrategy(0, 1)
        else:
            placement = NodePlacementStrategy([0, 0])

        target_group_name = "http_target_group"
        caller_group = CrossGroupCallerWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="http_caller_group",
        )
        _target_group = HttpTestWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=placement,
            name=target_group_name,
        )

        responses = (
            caller_group.execute_on(0)
            .call_group_echo("hello-cross-group", target_group_name, 1)
            .wait()[0]
        )
        assert len(responses) == 1
        assert responses[0].function_name == "http_echo"
        assert responses[0].success is True
        assert responses[0].rank == 1
        assert responses[0].result["value"] == "hello-cross-group"

    def test_isolated_multigpu_worker_http_resolves_local_rank(self, cluster: Cluster):
        """Isolated multi-GPU Ray workers resolve cuda:0 (local_rank), not physical local_accelerator_rank."""
        if not (torch.cuda.is_available() and cluster.num_accelerators >= 2):
            pytest.skip("Requires at least 2 GPUs")

        placement = PackedPlacementStrategy(0, 1)
        group = _IsolatedHttpDeviceWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=placement,
            name="w12_iso_http_group",
        )
        srv_name = f"w12_iso_srv_{os.getpid()}"
        try:
            srv_info = group.execute_on(1).start_http_probe_server(srv_name).wait()[0]
            assert srv_info["local_accelerator_rank"] == 1
            assert srv_info["local_rank"] == 0
            assert srv_info["resolved"] == "cuda:0"

            cli_info = group.execute_on(0).run_http_probe_client(srv_name).wait()[0]
            assert cli_info["local_rank"] == 0
            assert cli_info["resolved"] == "cuda:0"
            assert cli_info["reply"]["dev"] == "cuda:0"
            assert cli_info["reply"]["sum"] == pytest.approx(3072.0)
        finally:
            group.execute_on(1).stop_http_probe_server().wait()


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


class TestWorkerShutdown:
    """Tests for the Worker._shutdown method."""

    def test_shutdown_unregisters_worker_via_manager(self):
        """Verify shutdown delegates full cleanup to WorkerManager.unregister_worker."""
        worker = object.__new__(Worker)
        worker._worker_address = WorkerAddress("shutdown_group", 3)
        worker._worker_name = worker._worker_address.get_name()
        worker._unique_id = "test_uid_shutdown"
        worker._worker_manager = mock.Mock()
        worker._rendezvous = None
        worker._http_servers = {}
        worker._registered_http_servers = {}
        worker._http_clients = {}
        worker._stop_cmd_dispatcher = mock.Mock()
        worker.log_warning = mock.Mock()

        worker._shutdown()

        worker._worker_manager.unregister_worker.assert_called_once_with(
            worker._worker_address, unique_id="test_uid_shutdown"
        )
        worker._worker_manager.unregister_concerned_worker.assert_not_called()
        worker._stop_cmd_dispatcher.assert_called_once()
        worker.log_warning.assert_not_called()


class TestCommandManager:
    """Tests for command manager command transport."""

    def test_manager_runtime_env_sets_cluster_namespace(self):
        previous_namespace = Cluster.NAMESPACE
        try:
            with mock.patch.dict(os.environ, {}, clear=False):
                Cluster.NAMESPACE = "rlinf-test-namespace"
                runtime_env = CommandManager.get_runtime_env_vars()

                assert runtime_env["CLUSTER_NAMESPACE"] == "rlinf-test-namespace"

                os.environ["CLUSTER_NAMESPACE"] = "rlinf-env-namespace"
                CommandManager.sync_cluster_namespace()
                assert Cluster.NAMESPACE == "rlinf-env-namespace"
        finally:
            Cluster.NAMESPACE = previous_namespace

    def test_self_call_via_command_dispatch_is_rejected(self):
        """Verify command dispatch does not allow targeting the current worker."""
        previous_current_worker = Worker.current_worker

        try:
            worker = object.__new__(Worker)
            worker._worker_address = WorkerAddress("self_group", 0)
            Worker.current_worker = worker

            with mock.patch.object(
                Worker, "get_cmd_manager", side_effect=AssertionError("unexpected")
            ):
                with pytest.raises(ValueError, match="does not support targeting"):
                    Worker.dispatch_worker_cmd(
                        function_name="http_echo",
                        worker_addresses=[worker._worker_address],
                        args=("hello",),
                        request_id="self-request",
                    )
        finally:
            Worker.current_worker = previous_current_worker

    def test_worker_unregister_clears_command_queue_state(self):
        """Verify worker unregister clears queued commands and pending responses."""
        previous_worker_proxy = WorkerManager.proxy
        previous_worker_pid = WorkerManager.PID
        previous_command_proxy = CommandManager.proxy
        previous_command_pid = CommandManager.PID
        previous_command_manager_name = CommandManager.MANAGER_NAME
        command_manager_actor = None

        try:
            command_manager_name = (
                f"{previous_command_manager_name}-test-{uuid.uuid4().hex}"
            )
            CommandManager.MANAGER_NAME = command_manager_name
            CommandManager.proxy = None
            CommandManager.PID = None

            if not ray.is_initialized():
                try:
                    ray.init(
                        address="auto",
                        logging_level=Cluster.LOGGING_LEVEL,
                        namespace=Cluster.NAMESPACE,
                    )
                except ConnectionError:
                    ray.init(
                        logging_level=Cluster.LOGGING_LEVEL,
                        namespace=Cluster.NAMESPACE,
                    )

            command_manager_actor = (
                ray.remote(CommandManager)
                .options(
                    name=command_manager_name,
                    runtime_env={
                        "env_vars": CommandManager.get_runtime_env_vars(),
                    },
                )
                .remote()
            )
            command_manager = CommandManager.get_proxy()
            with mock.patch.object(
                WorkerManager, "_run_liveness_check_loop", autospec=True
            ):
                worker_manager = WorkerManager()
            worker_manager._liveness_thread.join(timeout=1)

            worker_address = WorkerAddress("cmd_group", 1)
            requester_address = WorkerAddress("cmd_caller", 0)
            worker_info = WorkerInfo(
                address=worker_address,
                actor_name="actor-1",
                rank=1,
                group_world_size=2,
                cluster_node_rank=0,
                accelerator_type=AcceleratorType.NO_ACCEL,
                accelerator_model="cpu",
                accelerator_rank=-1,
                node_ip="127.0.0.1",
                node_port=10001,
                available_accelerators=[],
                hardware_infos=[],
            )
            requester_info = WorkerInfo(
                address=requester_address,
                actor_name="actor-0",
                rank=0,
                group_world_size=1,
                cluster_node_rank=0,
                accelerator_type=AcceleratorType.NO_ACCEL,
                accelerator_model="cpu",
                accelerator_rank=-1,
                node_ip="127.0.0.1",
                node_port=10000,
                available_accelerators=[],
                hardware_infos=[],
            )
            worker_manager.register_worker(worker_address, worker_info)
            worker_manager.register_worker(requester_address, requester_info)

            command = WorkerCMD(id="cleanup-request", function_name="ping")
            command_manager.put_command(
                worker_address,
                command,
                requester_address=requester_address,
            )
            command_manager.put_response(
                command.id,
                WorkerCMDResponse(
                    id=command.id,
                    worker_address=worker_address.get_name(),
                    rank=1,
                    function_name="ping",
                    success=True,
                    result="pong",
                ),
            )

            worker_manager.unregister_worker(worker_address)
            worker_manager.unregister_worker(requester_address)

            with pytest.raises(asyncio.QueueEmpty):
                command_manager.get_command(worker_address, nowait=True)
            with pytest.raises(asyncio.QueueEmpty):
                command_manager.get_response(command.id, nowait=True)
        finally:
            WorkerManager.proxy = previous_worker_proxy
            WorkerManager.PID = previous_worker_pid
            CommandManager.proxy = previous_command_proxy
            CommandManager.PID = previous_command_pid
            CommandManager.MANAGER_NAME = previous_command_manager_name
            if command_manager_actor is not None:
                ray.kill(command_manager_actor, no_restart=True)


class TestCallWorkerFunc:
    """Tests for cross-worker function dispatch helpers."""

    def test_call_worker_func_waits_for_target_group_workers(self):
        worker = object.__new__(Worker)
        worker._group_name = "caller_group"
        worker._worker_manager = mock.Mock()
        worker._worker_manager.get_group_ranks.side_effect = [[], [], [1]]
        worker._worker_manager.get_worker_info.return_value = types.SimpleNamespace(
            unique_id="target_uid", generation=1, alive=True
        )

        with mock.patch.object(
            Worker,
            "dispatch_worker_cmd",
            return_value=["ok"],
        ) as dispatch_worker_cmd:
            result = worker.call_worker_func(
                "http_echo",
                "payload",
                group_name="target_group",
            )

        assert result == ["ok"]
        assert worker._worker_manager.get_group_ranks.call_count >= 3
        dispatch_worker_cmd.assert_called_once()


class TestWorkerCommandDispatcher:
    """Tests for the worker command dispatcher loop."""

    def test_no_return_command_does_not_store_response(self):
        worker = object.__new__(Worker)
        worker._cmd_dispatcher_stop_event = threading.Event()
        worker._worker_address = WorkerAddress("cmd_worker", 0)
        worker._rank = 0
        worker._self_cmd_queue = collections.deque(
            [
                WorkerCMD(
                    id="fire-and-forget",
                    function_name="ping",
                    no_return=True,
                ),
                WorkerCMD(
                    id="shutdown",
                    type=WorkerCMDType.SHUTDOWN,
                ),
            ]
        )
        worker._cmd_manager = mock.Mock()
        worker.log_error = mock.Mock()
        worker.get_public_worker_methods = lambda: {"ping": "ping"}
        worker.ping = mock.Mock(return_value="pong")

        worker._run_cmd_dispatcher()

        worker.ping.assert_called_once()
        worker._cmd_manager.put_response.assert_not_called()


class TestCollectiveRaceGuards:
    """Tests for serialization around collective reset and rebuild paths."""

    def test_on_concerned_worker_death_waits_for_comm_lock(self):
        worker = object.__new__(Worker)
        worker._comm_lock = _TrackedRLock()
        worker._death_handler_lock = threading.Lock()
        worker._pending_death_peers = {}
        worker._handled_dead_unique_ids = {}
        worker.log_debug = mock.Mock()
        worker.log_info = mock.Mock()
        worker._worker_manager = mock.Mock()
        worker._worker_manager.get_worker_info.return_value = types.SimpleNamespace(
            alive=False
        )
        dead_worker_address = WorkerAddress("peer_group", 1)
        conn = mock.Mock()
        conn._worker_addresses = [dead_worker_address]
        conn._spec = None  # No spec so guard is bypassed
        conn.get_child_sub_groups.return_value = []
        worker._rendezvous = mock.Mock()
        worker._rendezvous._name_conn_map = {"cg-peer": conn}
        worker._rendezvous.snapshot_local_connections.return_value = [("cg-peer", conn)]

        mock_conn_manager = mock.Mock()

        finished = threading.Event()

        def notify_worker_death():
            try:
                worker.on_concerned_worker_death(dead_worker_address)
            finally:
                finished.set()

        with mock.patch(
            "rlinf.scheduler.manager.ConnectionManager.get_proxy",
            return_value=mock_conn_manager,
        ):
            worker._comm_lock.acquire()
            try:
                thread = threading.Thread(target=notify_worker_death, daemon=True)
                thread.start()
                time.sleep(0.05)
                # Death handler must wait for _comm_lock
                assert not finished.is_set()
            finally:
                worker._comm_lock.release()

            thread.join(timeout=1)
        assert finished.is_set()
        worker._rendezvous.reset_local_connection.assert_called_once_with(
            "cg-peer", peer_dead=True
        )
        # No unique_id provided, so unconditional unregister is called.
        mock_conn_manager.unregister_connection.assert_called_once_with("cg-peer")

    def test_worker_manager_repeated_unregister_same_actor_is_noop(self):
        with mock.patch.object(
            WorkerManager, "_run_liveness_check_loop", autospec=True
        ):
            worker_manager = WorkerManager()
        worker_manager._liveness_thread.join(timeout=1)

        worker_address = WorkerAddress("peer_group", 1)
        watcher_address = WorkerAddress("watcher_group", 0)
        worker_info = WorkerInfo(
            address=worker_address,
            actor_name="peer_group:1",
            rank=1,
            group_world_size=2,
            cluster_node_rank=0,
            accelerator_type=AcceleratorType.NO_ACCEL,
            accelerator_model="cpu",
            accelerator_rank=-1,
            node_ip="127.0.0.1",
            node_port=10001,
            available_accelerators=[],
            hardware_infos=[],
            unique_id="peer_uid_1",
        )
        watcher_info = WorkerInfo(
            address=watcher_address,
            actor_name="watcher_group:0",
            rank=0,
            group_world_size=1,
            cluster_node_rank=0,
            accelerator_type=AcceleratorType.NO_ACCEL,
            accelerator_model="cpu",
            accelerator_rank=-1,
            node_ip="127.0.0.1",
            node_port=10003,
            available_accelerators=[],
            hardware_infos=[],
            unique_id="watcher_uid_1",
        )
        worker_manager.register_worker(worker_address, worker_info)
        worker_manager.register_worker(watcher_address, watcher_info)
        worker_manager.register_concerned_workers(watcher_address, [worker_address])

        with (
            mock.patch.object(
                Worker, "dispatch_worker_cmd", return_value=[]
            ) as dispatch_mock,
            mock.patch.object(
                WorkerManager, "_is_worker_actor_alive", return_value=True
            ),
            mock.patch(
                "rlinf.scheduler.manager.command_manager.CommandManager.get_proxy",
                return_value=mock.Mock(),
            ),
        ):
            worker_manager.unregister_worker(
                worker_address, unique_id=worker_info.unique_id
            )
            worker_manager.unregister_worker(
                worker_address, unique_id=worker_info.unique_id
            )

        dispatch_mock.assert_called_once()
        stored_info = worker_manager.get_worker_info(worker_address)
        assert stored_info is not None
        assert stored_info.alive is False

    def test_on_concerned_worker_death_ignores_stale_group_incarnation(self):
        worker = object.__new__(Worker)
        worker._comm_lock = _TrackedRLock()
        worker._death_handler_lock = threading.Lock()
        worker._pending_death_peers = {}
        worker._handled_dead_unique_ids = {}
        worker.log_debug = mock.Mock()
        worker.log_info = mock.Mock()
        dead_worker_address = WorkerAddress("peer_group", 1)
        replacement_peer = types.SimpleNamespace(
            address=dead_worker_address,
            unique_id="new_unique_id",
        )
        conn = mock.Mock()
        conn._worker_addresses = [dead_worker_address]
        conn._spec = types.SimpleNamespace(peers=[replacement_peer])
        worker._rendezvous = mock.Mock()
        worker._rendezvous._name_conn_map = {"cg-peer": conn}
        worker._rendezvous.snapshot_local_connections.return_value = [("cg-peer", conn)]

        result = worker.on_concerned_worker_death(
            dead_worker_address, dead_unique_id="old_unique_id"
        )

        assert result == {
            "dead_worker_address": dead_worker_address.get_name(),
            "removed_groups": [],
        }
        worker._rendezvous.reset_local_connection.assert_not_called()

    def test_unregister_worker_cascades_to_non_actor_children(self):
        """Unregistering a parent worker cascades death to non-Ray-actor child workers."""
        from rlinf.scheduler.hardware import AcceleratorType
        from rlinf.scheduler.manager.worker_manager import WorkerInfo, WorkerManager

        wm = WorkerManager(start_liveness_thread=False)

        def _make_info(addr: WorkerAddress, actor_name: str, uid: str) -> WorkerInfo:
            return WorkerInfo(
                address=addr,
                actor_name=actor_name,
                rank=addr.rank,
                group_world_size=1,
                cluster_node_rank=0,
                accelerator_type=AcceleratorType.NO_ACCEL,
                accelerator_model="",
                accelerator_rank=-1,
                node_ip="127.0.0.1",
                node_port=10000,
                available_accelerators=[],
                hardware_infos=[],
                unique_id=uid,
                alive=True,
            )

        parent_addr = WorkerAddress("RolloutGroup", 2)
        child_addr = WorkerAddress("RolloutGroup", [2, 0])
        watcher_addr = WorkerAddress("ActorGroup", 0)

        wm.register_worker(
            parent_addr, _make_info(parent_addr, "RolloutGroup:2", "p-uid")
        )
        wm.register_worker(child_addr, _make_info(child_addr, "", "c-uid"))
        wm.register_worker(
            watcher_addr, _make_info(watcher_addr, "ActorGroup:0", "a-uid")
        )
        wm.register_concerned_workers(watcher_addr, [child_addr])

        dispatched: list[dict] = []

        def fake_dispatch(
            function_name,
            worker_addresses,
            kwargs,
            no_return=False,
            target_unique_ids=None,
            target_generations=None,
        ):
            dispatched.append(
                {
                    "function_name": function_name,
                    "worker_addresses": worker_addresses,
                    "kwargs": kwargs,
                    "target_unique_ids": target_unique_ids,
                    "target_generations": target_generations,
                }
            )

        with (
            mock.patch.object(wm, "_is_worker_actor_alive", return_value=True),
            mock.patch.object(Worker, "dispatch_worker_cmd", side_effect=fake_dispatch),
            mock.patch(
                "rlinf.scheduler.manager.command_manager.CommandManager.get_proxy",
                return_value=mock.MagicMock(),
            ),
        ):
            wm.unregister_worker(parent_addr, unique_id="p-uid")

        assert not wm.get_worker_info(parent_addr).alive
        assert not wm.get_worker_info(child_addr).alive
        assert len(dispatched) == 1
        assert dispatched[0]["function_name"] == "on_concerned_worker_death"
        assert dispatched[0]["worker_addresses"] == [watcher_addr]
        assert dispatched[0]["kwargs"] == {
            "dead_worker_address": child_addr,
            "dead_unique_id": "c-uid",
            "dead_generation": 1,
        }
        assert dispatched[0]["target_unique_ids"] == {watcher_addr: "a-uid"}
        assert dispatched[0]["target_generations"] == {watcher_addr: 1}

    def test_unregister_worker_twice_without_identity_notifies_once(self):
        """Calling unregister_worker twice without unique_id/generation notifies watchers once."""
        from rlinf.scheduler.hardware import AcceleratorType
        from rlinf.scheduler.manager.worker_manager import WorkerInfo, WorkerManager

        wm = WorkerManager(start_liveness_thread=False)

        def _make_info(addr: WorkerAddress, actor_name: str, uid: str) -> WorkerInfo:
            return WorkerInfo(
                address=addr,
                actor_name=actor_name,
                rank=addr.rank,
                group_world_size=1,
                cluster_node_rank=0,
                accelerator_type=AcceleratorType.NO_ACCEL,
                accelerator_model="",
                accelerator_rank=-1,
                node_ip="127.0.0.1",
                node_port=10000,
                available_accelerators=[],
                hardware_infos=[],
                unique_id=uid,
                alive=True,
            )

        target_addr = WorkerAddress("RolloutGroup", 0)
        watcher_addr = WorkerAddress("ActorGroup", 0)
        wm.register_worker(
            target_addr, _make_info(target_addr, "RolloutGroup:0", "r-uid")
        )
        wm.register_worker(
            watcher_addr, _make_info(watcher_addr, "ActorGroup:0", "a-uid")
        )
        wm.register_concerned_workers(watcher_addr, [target_addr])

        dispatched: list[dict] = []

        def fake_dispatch(
            function_name,
            worker_addresses,
            kwargs,
            no_return=False,
            target_unique_ids=None,
            target_generations=None,
        ):
            dispatched.append(
                {
                    "function_name": function_name,
                    "worker_addresses": worker_addresses,
                    "kwargs": kwargs,
                }
            )

        with (
            mock.patch.object(wm, "_is_worker_actor_alive", return_value=True),
            mock.patch.object(Worker, "dispatch_worker_cmd", side_effect=fake_dispatch),
            mock.patch(
                "rlinf.scheduler.manager.command_manager.CommandManager.get_proxy",
                return_value=mock.MagicMock(),
            ),
        ):
            wm.unregister_worker(target_addr)
            wm.unregister_worker(target_addr)

        assert not wm.get_worker_info(target_addr).alive
        assert len(dispatched) == 1
        assert dispatched[0]["function_name"] == "on_concerned_worker_death"
        assert dispatched[0]["worker_addresses"] == [watcher_addr]

    def test_worker_address_normalizes_sequence_ranks(self):
        """Tuple and list rank paths compare equal and share map lookups."""
        tuple_addr = WorkerAddress("RolloutGroup", (1, 0))
        list_addr = WorkerAddress("RolloutGroup", [1, 0])

        assert tuple_addr == list_addr
        assert hash(tuple_addr) == hash(list_addr)
        assert tuple_addr.rank_path == [1, 0]
        assert tuple_addr.get_child_address(2) == WorkerAddress(
            "RolloutGroup", [1, 0, 2]
        )
        assert {tuple_addr: "hit"}[list_addr] == "hit"

        empty_a = WorkerAddress("GroupA")
        empty_b = WorkerAddress("GroupB")
        assert empty_a.rank_path is not empty_b.rank_path

    def test_run_connection_op_with_retry_waits_for_comm_lock(self):
        worker = object.__new__(Worker)
        worker._comm_lock = _TrackedRLock()
        worker._death_handler_lock = threading.Lock()
        worker._pending_death_peers = {}
        worker._worker_manager = None
        worker._worker_address = WorkerAddress("self_group", 0)
        worker.log_warning = mock.Mock()

        worker_addresses = [
            WorkerAddress("self_group", 0),
            WorkerAddress("peer_group", 1),
        ]
        finished = threading.Event()

        call_count = 0

        def flaky_operation():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise TransportError("boom")
            return "ok"

        result_holder = {}

        def run_retry():
            try:
                result_holder["result"] = worker._run_connection_op_with_retry(
                    worker_addresses, flaky_operation
                )
            finally:
                finished.set()

        worker._comm_lock.acquire()
        try:
            thread = threading.Thread(target=run_retry, daemon=True)
            thread.start()
            time.sleep(0.05)
            assert not finished.is_set()
        finally:
            worker._comm_lock.release()

        thread.join(timeout=1)
        try:
            assert finished.is_set()
            assert result_holder["result"] == "ok"
            worker.log_warning.assert_called()
        finally:
            pass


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
            worker_group.shutdown()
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


class TestIluvatarGPUManager:
    """CPU unit tests for CoreX detection and the float64 policy."""

    @pytest.fixture(autouse=True)
    def _hide_corex(self, monkeypatch):
        real_isdir = os.path.isdir
        monkeypatch.setattr(
            os.path,
            "isdir",
            lambda path: False if path == "/usr/local/corex" else real_isdir(path),
        )
        monkeypatch.delenv("COREX_PATH", raising=False)
        monkeypatch.delenv("IXSMI_PATH", raising=False)
        monkeypatch.delenv("ACCELERATOR_MODEL", raising=False)
        self._real_ixsmi_path = IluvatarGPUManager._ixsmi_path.__func__
        monkeypatch.setattr(
            IluvatarGPUManager,
            "_ixsmi_path",
            classmethod(lambda cls: None),
        )
        IluvatarGPUManager._gpu_list_output = IluvatarGPUManager._GPU_LIST_UNSET
        import torch

        for owner, name in (
            (torch.Tensor, "to"),
            (torch.Tensor, "double"),
            (torch.Tensor, "cuda"),
            (torch.Tensor, "sum"),
            (torch.Tensor, "mean"),
            (torch.Tensor, "var"),
            (torch, "sum"),
            (torch, "mean"),
            (torch, "var"),
            (torch, "tensor"),
            (torch, "as_tensor"),
            (torch, "linspace"),
            (torch, "zeros"),
            (torch, "ones"),
            (torch, "empty"),
            (torch, "full"),
        ):
            monkeypatch.setattr(owner, name, getattr(owner, name))
        yield
        IluvatarGPUManager._float64_patch_installed = False
        IluvatarGPUManager._gpu_list_output = IluvatarGPUManager._GPU_LIST_UNSET

    def test_detection_ignores_nvidia_host(self, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")

        assert IluvatarGPUManager._is_iluvatar_node() is False
        assert IluvatarGPUManager.get_num_devices() == 0

    def test_detection_accepts_corex_install_or_ixsmi(self, monkeypatch):
        monkeypatch.setenv("COREX_PATH", "/opt/corex")
        assert IluvatarGPUManager._is_iluvatar_node() is True

        monkeypatch.delenv("COREX_PATH")
        monkeypatch.setattr(
            IluvatarGPUManager, "_ixsmi_path", classmethod(lambda cls: "/usr/bin/ixsmi")
        )
        assert IluvatarGPUManager._is_iluvatar_node() is True

    def test_ixsmi_path_honors_corex_path(self, monkeypatch, tmp_path):
        binary = tmp_path / "corex" / "bin" / "ixsmi"
        binary.parent.mkdir(parents=True)
        binary.write_text("#!/bin/sh\nexit 0\n")
        binary.chmod(0o755)
        monkeypatch.setenv("COREX_PATH", str(tmp_path / "corex"))
        monkeypatch.setattr(iluvatar_module.shutil, "which", lambda _name: None)
        monkeypatch.setattr(
            IluvatarGPUManager, "_ixsmi_path", classmethod(self._real_ixsmi_path)
        )

        assert IluvatarGPUManager._ixsmi_path() == str(binary)

    def test_ixsmi_listing(self, monkeypatch):
        calls = {"n": 0}

        def listing(cls, args):
            del args
            calls["n"] += 1
            return "GPU 0: BI-V150 (UUID: a)\nGPU 1: BI-V150 (UUID: b)\n"

        monkeypatch.setenv("COREX_PATH", "/opt/corex")
        monkeypatch.setattr(IluvatarGPUManager, "_run_ixsmi", classmethod(listing))
        assert IluvatarGPUManager.get_num_devices() == 2
        assert IluvatarGPUManager.get_accelerator_model() == "BI-V150"
        assert calls["n"] == 1

    def test_accelerator_env_var(self, monkeypatch):
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        assert IluvatarGPUManager.get_accelerator_env_var(["0", "1"]) == {
            "CUDA_VISIBLE_DEVICES": "0,1",
            "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
        }
        assert IluvatarGPUManager.get_visible_devices() == []

    def test_accelerator_util_dispatches_iluvatar_env(self):
        env_vars = AcceleratorUtil.get_accelerator_env_var(
            AcceleratorType.ILUVATAR_GPU, ["0"]
        )

        assert env_vars["CUDA_VISIBLE_DEVICES"] == "0"

    def test_float64_downcast_follows_model_name(self):
        for model in ("BI-V150", "BI-V150S", "MR-V100", "MR-V50"):
            IluvatarGPUManager._gpu_list_output = f"GPU 0: {model} (UUID: a)\n"
            assert IluvatarGPUManager.casts_float64_to_float32() is True
        for model in ("BI-V200", "TG-V300"):
            IluvatarGPUManager._gpu_list_output = f"GPU 0: {model} (UUID: a)\n"
            assert IluvatarGPUManager.casts_float64_to_float32() is False
        IluvatarGPUManager._gpu_list_output = None
        assert IluvatarGPUManager.casts_float64_to_float32() is False

    def test_model_name_without_uuid_suffix(self):
        IluvatarGPUManager._gpu_list_output = "GPU 0: BI-V150\n"
        assert IluvatarGPUManager.get_accelerator_model() == "BI-V150"
        assert IluvatarGPUManager.casts_float64_to_float32() is True

    def test_failed_ixsmi_listing_is_cached(self, monkeypatch):
        calls = {"n": 0}

        def fail(cls, args):
            del cls, args
            calls["n"] += 1
            return None

        monkeypatch.setenv("COREX_PATH", "/opt/corex")
        monkeypatch.setattr(IluvatarGPUManager, "_run_ixsmi", classmethod(fail))
        assert IluvatarGPUManager.get_accelerator_model() == "UNKNOWN"
        assert IluvatarGPUManager.get_num_devices() == 0
        assert IluvatarGPUManager.get_accelerator_model() == "UNKNOWN"
        assert calls["n"] == 1

    def test_worker_env_model_skips_ixsmi(self, monkeypatch):
        def fail(cls, args):
            del cls, args
            raise AssertionError("ixsmi should not run when ACCELERATOR_MODEL is set")

        monkeypatch.setattr(IluvatarGPUManager, "_run_ixsmi", classmethod(fail))
        monkeypatch.setenv("ACCELERATOR_MODEL", "ILUVATAR_GPU:BI-V150")
        assert IluvatarGPUManager.get_accelerator_model() == "BI-V150"
        assert IluvatarGPUManager.casts_float64_to_float32() is True

        monkeypatch.setenv("ACCELERATOR_MODEL", "ILUVATAR_GPU:MR-V100:extra")
        assert IluvatarGPUManager.get_accelerator_model() == "MR-V100extra"
        monkeypatch.setenv("ACCELERATOR_MODEL", "NV_GPU:A100")
        IluvatarGPUManager._gpu_list_output = "GPU 0: BI-V150 (UUID: a)\n"
        assert IluvatarGPUManager.get_accelerator_model() == "BI-V150"

    def test_setup_worker_torch_downcasts_float64_onto_accelerator(self):
        import torch

        IluvatarGPUManager._gpu_list_output = "GPU 0: BI-V150 (UUID: a)\n"
        IluvatarGPUManager.setup_worker_torch()
        tensor = torch.zeros(2, dtype=torch.float64)
        assert tensor.double().dtype == torch.float64
        assert tensor.to(dtype=torch.float64).dtype == torch.float64
        assert tensor.to("cpu").dtype == torch.float64
        assert tensor.sum().dtype == torch.float64
        assert tensor.mean().dtype == torch.float64
        assert tensor.var().dtype == torch.float64
        assert torch.sum(tensor).dtype == torch.float64
        assert torch.tensor([1.0, 3.0], dtype=torch.float64).dtype == torch.float64
        assert torch.linspace(0, 1, 4, dtype=torch.float64).dtype == torch.float64

        meta = torch.zeros(2, dtype=torch.float64, device="meta")
        assert meta.to(dtype=torch.float64).dtype == torch.float64
        assert meta.sum().dtype == torch.float64

        cuda_copy = iluvatar_module._rewrite_float64_to(tensor, ("cuda:0",), {})
        assert cuda_copy[1]["device"] == "cuda:0"
        assert cuda_copy[1]["dtype"] == torch.float32
        cuda_fp32_copy = iluvatar_module._rewrite_float64_to(
            tensor, ("cuda:0",), {"dtype": torch.float32}
        )
        assert cuda_fp32_copy[1]["device"] == "cuda:0"
        assert cuda_fp32_copy[1]["dtype"] == torch.float32
        assert (
            iluvatar_module._rewrite_float64_to(
                tensor, ("cuda:0",), {"dtype": torch.int64}
            )
            is None
        )
        assert iluvatar_module._rewrite_float64_to(tensor, ("cpu",), {}) is None
        assert iluvatar_module._rewrite_float64_to(meta, (torch.float64,), {}) is None
        indexed = iluvatar_module._rewrite_float64_to(
            tensor, (0, torch.float64), {"non_blocking": True}
        )
        assert indexed[1]["device"] == 0
        assert indexed[1]["dtype"] == torch.float32
        assert indexed[1]["non_blocking"] is True
        module_move = iluvatar_module._rewrite_float64_to(
            tensor, (torch.device("cuda"), None, False), {}
        )
        assert module_move[1]["device"] == torch.device("cuda")
        assert module_move[1]["dtype"] == torch.float32
        assert module_move[1]["non_blocking"] is False
        assert "copy" not in module_move[1]
        factory = iluvatar_module._rewrite_factory_kwargs(
            {"dtype": torch.float64, "device": "cuda:0"}
        )
        assert factory["dtype"] == torch.float32
        assert (
            iluvatar_module._rewrite_factory_kwargs(
                {"dtype": torch.float64, "device": "cpu"}
            )
            is None
        )
        assert (
            iluvatar_module._rewrite_factory_kwargs(
                {"dtype": torch.float64, "device": "meta"}
            )
            is None
        )
        assert (
            iluvatar_module._rewrite_factory_kwargs(
                {"dtype": torch.float64, "device": False}
            )
            is None
        )
        indexed_alloc = iluvatar_module._rewrite_factory_kwargs(
            {"dtype": torch.float64, "device": 0}
        )
        assert indexed_alloc["dtype"] == torch.float32
        assert iluvatar_module._rewrite_float64_to(tensor, (False,), {}) is None
        assert (
            iluvatar_module._rewrite_float64_to(
                tensor, (torch.device("cuda"), False), {}
            )
            is None
        )
        # torch_musa patches Tensor.to with isinstance(args[0], int), which
        # treats bool as a device index and rejects tensor.to(False).
        if not hasattr(torch, "musa"):
            assert tensor.to(False).dtype == torch.bool

        import numpy as np

        numpy_cuda = iluvatar_module._rewrite_tensor_factory(
            (np.array([1.0]),), {"device": "cuda"}
        )
        assert numpy_cuda["dtype"] == torch.float32
        assert (
            iluvatar_module._rewrite_tensor_factory(
                (np.array([1.0]),), {"device": "cpu"}
            )
            is None
        )
        assert (
            iluvatar_module._rewrite_tensor_factory(([1.0],), {"device": "cuda"})
            is None
        )
        keyword_data = iluvatar_module._rewrite_tensor_factory(
            (), {"data": np.array([1.0]), "device": "cuda"}
        )
        assert keyword_data["dtype"] == torch.float32
        with mock.patch.object(torch, "get_default_dtype", return_value=torch.float64):
            assert (
                iluvatar_module._rewrite_tensor_factory(([1, 2],), {"device": "cuda"})
                is None
            )
            assert (
                iluvatar_module._rewrite_tensor_factory(
                    ([True, False],), {"device": "cuda"}
                )
                is None
            )
            assert (
                iluvatar_module._rewrite_full_factory(((2,), 1), {"device": "cuda"})
                is None
            )
            float_fill = iluvatar_module._rewrite_full_factory(
                ((2,), 1.0), {"device": "cuda"}
            )
            assert float_fill["dtype"] == torch.float32
            python_float = iluvatar_module._rewrite_tensor_factory(
                ([1.0],), {"device": "cuda"}
            )
            assert python_float["dtype"] == torch.float32
        cpu_fp64 = torch.zeros(2, dtype=torch.float64)
        copied = iluvatar_module._rewrite_tensor_factory(
            (cpu_fp64,), {"device": "cuda:1"}
        )
        assert copied["dtype"] == torch.float32
        buffer = torch.empty(4, dtype=torch.float64)
        assert (
            iluvatar_module._rewrite_factory_kwargs(
                {
                    "dtype": torch.float64,
                    "device": "cuda",
                    "out": buffer,
                }
            )
            is None
        )
        float32_out = mock.Mock(dtype=torch.float32, device=torch.device("cuda:0"))
        matched_out = iluvatar_module._rewrite_factory_kwargs(
            {"dtype": torch.float64, "device": "cuda", "out": float32_out}
        )
        assert matched_out["dtype"] == torch.float32
        assert matched_out["out"] is float32_out
        cpu_cast = iluvatar_module._cast_float64_before_copy(cpu_fp64, torch.Tensor.to)
        assert cpu_cast.dtype == torch.float32
        assert cpu_cast.device.type == "cpu"
        assert (
            iluvatar_module._cast_float64_before_copy(cpu_cast, torch.Tensor.to)
            is cpu_cast
        )

        with mock.patch.object(
            torch, "get_default_device", return_value=torch.device("cuda")
        ):
            implicit = iluvatar_module._rewrite_factory_kwargs({"dtype": torch.float64})
        assert implicit["dtype"] == torch.float32
        with mock.patch.object(
            torch, "get_default_device", return_value=torch.device("cpu")
        ):
            assert (
                iluvatar_module._rewrite_factory_kwargs({"dtype": torch.float64})
                is None
            )

        if torch.cuda.is_available():
            moved = tensor.to("cuda:0")
            assert moved.dtype == torch.float32
            assert moved.device.type == "cuda"
            assert moved.double().dtype == torch.float32
            assert moved.sum().dtype == torch.float32
            assert tensor.cuda().dtype == torch.float32
            allocated = torch.tensor([1.0], dtype=torch.float64, device="cuda")
            assert allocated.dtype == torch.float32
            grid = torch.linspace(0, 1, 4, dtype=torch.float64, device="cuda")
            assert grid.dtype == torch.float32

        wrapped = torch.Tensor.to
        IluvatarGPUManager.setup_worker_torch()
        assert torch.Tensor.to is wrapped

    def test_reduction_dtype_follows_the_patch(self, monkeypatch):
        import numpy as np
        import torch

        IluvatarGPUManager._gpu_list_output = "GPU 0: BI-V150 (UUID: a)\n"
        IluvatarGPUManager.setup_worker_torch()
        assert torch.tensor(np.array([1.0])).dtype == torch.float64
        assert torch.zeros(2, dtype=torch.float64).dtype == torch.float64
        buffer = torch.empty(4, dtype=torch.float64)
        grid = torch.linspace(0, 1, 4, dtype=torch.float64, out=buffer)
        assert grid.dtype == torch.float64
        fp32 = torch.zeros(4, dtype=torch.float32)
        fp64 = torch.zeros(4, dtype=torch.float64)
        # Force the device check so the dtype rewrite runs without a GPU.
        monkeypatch.setattr(
            iluvatar_module, "_is_accelerator_device", lambda _device: True
        )
        assert fp32.sum(dtype=torch.float64).dtype == torch.float32
        assert torch.sum(fp32, dtype=torch.float64).dtype == torch.float32
        assert fp32.mean(dtype=torch.float64).dtype == torch.float32
        assert fp64.sum().dtype == torch.float32
        assert torch.var(fp64).dtype == torch.float32
        assert torch.sum(input=fp32, dtype=torch.float64).dtype == torch.float32
        assert torch.mean(input=fp32, dtype=torch.float64).dtype == torch.float32
        assert torch.var(input=fp64).dtype == torch.float32

    def test_factory_device_context_survives_the_patch(self):
        import torch
        from torch.utils._device import _device_constructors

        _device_constructors.cache_clear()
        IluvatarGPUManager._gpu_list_output = "GPU 0: BI-V150 (UUID: a)\n"
        IluvatarGPUManager.setup_worker_torch()
        cpu_fp64 = torch.zeros(2, dtype=torch.float64)
        other = torch.ones(2, dtype=torch.float32)
        assert cpu_fp64.to(tensor=other).dtype == torch.float32
        assert torch.sum(input=cpu_fp64).dtype == torch.float64

        with torch.device("meta"):
            assert torch.linspace(0, 1, 4).device.type == "meta"
            assert torch.tensor([1.0, 2.0]).device.type == "meta"
            assert torch.zeros(2).device.type == "meta"
            assert torch.ones(2).device.type == "meta"
            assert torch.empty(2).device.type == "meta"
            assert torch.full((2,), 1).device.type == "meta"
            assert torch.as_tensor([1.0, 2.0]).device.type == "meta"
            grid = torch.linspace(0, 1, 4, dtype=torch.float64)
            assert grid.dtype == torch.float64
            assert grid.device.type == "meta"

        torch.set_default_device("meta")
        try:
            assert torch.linspace(0, 1, 4).device.type == "meta"
            assert torch.tensor([1, 2]).device.type == "meta"
        finally:
            torch.set_default_device("cpu")

    def test_setup_worker_torch_skips_other_models(self):
        import torch

        for model in ("BI-V200", "TG-V300"):
            IluvatarGPUManager._gpu_list_output = f"GPU 0: {model} (UUID: a)\n"
            real_to = torch.Tensor.to
            IluvatarGPUManager.setup_worker_torch()
            assert torch.Tensor.to is real_to
            assert IluvatarGPUManager._float64_patch_installed is False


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


def test_patcher_apply_skips_non_module_sys_modules_entries(monkeypatch):
    from typing import Optional

    target_mod = types.ModuleType("_rlinf_test_patch_target")
    replacement_mod = types.ModuleType("_rlinf_test_patch_replacement")
    consumer_mod = types.ModuleType("_rlinf_test_patch_consumer")

    def original_fn():
        return "original"

    def patched_fn():
        return "patched"

    target_mod.fn = original_fn
    replacement_mod.fn = patched_fn
    consumer_mod.fn = original_fn

    monkeypatch.setitem(sys.modules, target_mod.__name__, target_mod)
    monkeypatch.setitem(sys.modules, replacement_mod.__name__, replacement_mod)
    monkeypatch.setitem(sys.modules, consumer_mod.__name__, consumer_mod)
    monkeypatch.setitem(sys.modules, "_rlinf_test_bool_entry", False)
    monkeypatch.setitem(sys.modules, "_rlinf_test_none_entry", None)
    monkeypatch.setitem(sys.modules, "_rlinf_test_special_form_entry", Optional)

    Patcher.add_patch(
        f"{target_mod.__name__}.fn",
        f"{replacement_mod.__name__}.fn",
    )
    Patcher.apply()

    assert target_mod.fn is patched_fn
    assert consumer_mod.fn is patched_fn
    assert sys.modules["_rlinf_test_bool_entry"] is False
    assert sys.modules["_rlinf_test_none_entry"] is None
    assert sys.modules["_rlinf_test_special_form_entry"] is Optional


def test_shutdown_workers_parallel_uses_batched_liveness_check():
    """_shutdown_workers shuts down multiple ranks concurrently with batched checks."""
    worker_group = object.__new__(WorkerGroup)
    worker_group._worker_group_name = "parallel_shutdown_group"

    w0 = mock.Mock()
    w0._shutdown.remote.return_value = "ref-0"
    w1 = mock.Mock()
    w1._shutdown.remote.return_value = "ref-1"
    workers = [
        WorkerGroup.WorkerRank(worker=w0, rank=0, unique_id="uid-0", generation=1),
        WorkerGroup.WorkerRank(worker=w1, rank=1, unique_id="uid-1", generation=1),
    ]

    mock_wm = mock.Mock()
    mock_wm.unregister_worker.return_value = ("req-id", 0)

    with (
        mock.patch("ray.wait", return_value=(["ref-0", "ref-1"], [])) as wait_mock,
        mock.patch("ray.get", return_value=None),
        mock.patch(
            "ray.kill", side_effect=[RuntimeError("already dead"), None]
        ) as kill_mock,
        mock.patch("ray.is_initialized", return_value=True),
        mock.patch(
            "ray.get_actor", side_effect=ValueError("released")
        ) as get_actor_mock,
        mock.patch.object(
            Worker,
            "list_alive_worker_names",
            side_effect=[
                {"parallel_shutdown_group:0", "parallel_shutdown_group:1"},
                {"parallel_shutdown_group:1"},
                set(),
            ],
        ) as list_alive_mock,
        mock.patch.object(Worker, "wait_for_cmd_responses") as wait_cmd_mock,
        mock.patch("time.sleep", return_value=None),
        mock.patch(
            "rlinf.scheduler.manager.WorkerManager.get_proxy",
            return_value=mock_wm,
        ),
    ):
        worker_group._shutdown_workers(workers)

    wait_mock.assert_called_once()
    assert kill_mock.call_args_list == [mock.call(w0), mock.call(w1)]
    assert list_alive_mock.call_count == 3
    assert get_actor_mock.call_args_list == [
        mock.call(name="parallel_shutdown_group:0", namespace=Cluster.NAMESPACE),
        mock.call(name="parallel_shutdown_group:1", namespace=Cluster.NAMESPACE),
        mock.call("parallel_shutdown_group:0", namespace=Cluster.NAMESPACE),
        mock.call("parallel_shutdown_group:1", namespace=Cluster.NAMESPACE),
    ]
    assert mock_wm.unregister_worker.call_args_list == [
        mock.call(
            WorkerAddress("parallel_shutdown_group", 0),
            unique_id="uid-0",
            generation=1,
            return_notify_request=True,
            clear_auto_recovery=True,
        ),
        mock.call(
            WorkerAddress("parallel_shutdown_group", 1),
            unique_id="uid-1",
            generation=1,
            return_notify_request=True,
            clear_auto_recovery=True,
        ),
    ]
    assert wait_cmd_mock.call_count == 2


def test_worker_list_alive_worker_names_filters_namespace_and_state():
    """list_alive_worker_names filters by ALIVE state and Cluster.NAMESPACE."""
    records = [
        types.SimpleNamespace(name="group:0"),
        {"name": "group:1"},
        {"name": ""},
    ]
    with mock.patch("ray.util.state.list_actors", return_value=records) as list_mock:
        assert Worker.list_alive_worker_names(limit=10) == {"group:0", "group:1"}
    expected_filters = [("STATE", "=", "ALIVE")]
    if Cluster.NAMESPACE:
        expected_filters.append(("RAY_NAMESPACE", "=", Cluster.NAMESPACE))
    list_mock.assert_called_once_with(filters=expected_filters, limit=10)

    with mock.patch(
        "ray.util.state.list_actors", side_effect=RuntimeError("state api down")
    ):
        assert Worker.list_alive_worker_names() is None


def test_worker_manager_liveness_loop_batches_and_confirms_deaths():
    """WorkerManager batches ALIVE checks, confirms missing actors, and handles dashboard-down."""
    from rlinf.scheduler.manager.worker_manager import WorkerInfo, WorkerManager

    wm = object.__new__(WorkerManager)
    wm._root_workers = []
    wm._concerned_worker_map = {}
    wm._pending_death_notifications = {}
    wm._slot_generations = {}
    wm._fenced_generations = {}
    wm._worker_lifecycle_locks = {}
    wm._known_dead_workers = set()
    wm._slot_generations = {}
    wm._fenced_generations = {}
    wm._liveness_lock = threading.RLock()
    wm._liveness_stop_event = threading.Event()

    def _make_info(addr: WorkerAddress, actor_name: str, uid: str) -> WorkerInfo:
        return WorkerInfo(
            address=addr,
            actor_name=actor_name,
            rank=addr.rank,
            group_world_size=3,
            cluster_node_rank=0,
            accelerator_type=AcceleratorType.NO_ACCEL,
            accelerator_model="",
            accelerator_rank=-1,
            node_ip="127.0.0.1",
            node_port=10000,
            available_accelerators=[],
            hardware_infos=[],
            unique_id=uid,
            alive=True,
        )

    alive_addr = WorkerAddress("BatchGroup", 0)
    dead_addr = WorkerAddress("BatchGroup", 1)
    restarting_addr = WorkerAddress("BatchGroup", 2)

    wm.register_worker(alive_addr, _make_info(alive_addr, "BatchGroup:0", "u0"))
    wm.register_worker(dead_addr, _make_info(dead_addr, "BatchGroup:1", "u1"))
    wm.register_worker(
        restarting_addr, _make_info(restarting_addr, "BatchGroup:2", "u2")
    )

    unregistered: list[tuple[WorkerAddress, str | None]] = []

    def _stop_after_one_tick(_timeout: float) -> bool:
        wm._liveness_stop_event.set()
        return True

    def _confirm_via_gcs(name: str) -> bool:
        # BatchGroup:2 is transiently RESTARTING (still non-DEAD); BatchGroup:1 is DEAD.
        return name == "BatchGroup:2"

    with (
        mock.patch.object(
            Worker,
            "list_alive_worker_names",
            return_value={"BatchGroup:0"},
        ) as batch_mock,
        mock.patch.object(
            Worker, "_check_worker_alive_via_gcs", side_effect=_confirm_via_gcs
        ) as confirm_mock,
        mock.patch.object(
            wm,
            "unregister_worker",
            side_effect=lambda addr, unique_id=None: unregistered.append(
                (addr, unique_id)
            ),
        ),
        mock.patch.object(
            wm._liveness_stop_event, "wait", side_effect=_stop_after_one_tick
        ),
    ):
        wm._run_liveness_check_loop()

    batch_mock.assert_called_once()
    # Alive BatchGroup:0 was NOT individually queried; only missing candidates were confirmed.
    assert confirm_mock.call_args_list == [
        mock.call("BatchGroup:1"),
        mock.call("BatchGroup:2"),
    ]
    assert unregistered == [(dead_addr, "u1")]

    # When dashboard/State API is unavailable (list_alive_worker_names -> None),
    # WorkerManager must fall back directly to GCS lookup without retrying list_actors.
    wm._liveness_stop_event.clear()
    unregistered.clear()
    with (
        mock.patch.object(Worker, "list_alive_worker_names", return_value=None),
        mock.patch.object(
            Worker,
            "_check_worker_alive_via_gcs",
            side_effect=lambda name: name != "BatchGroup:1",
        ) as gcs_mock,
        mock.patch.object(
            wm,
            "unregister_worker",
            side_effect=lambda addr, unique_id=None: unregistered.append(
                (addr, unique_id)
            ),
        ),
        mock.patch.object(
            wm._liveness_stop_event, "wait", side_effect=_stop_after_one_tick
        ),
    ):
        wm._run_liveness_check_loop()

    assert gcs_mock.call_count == 3
    assert unregistered == [(dead_addr, "u1")]


def test_ascend_lazy_rotary_patch_defers_transformers_import(monkeypatch, tmp_path):
    """install_npu_fused_rotary_lazy patches modeling_llama on import and reload."""
    from rlinf.scheduler.hardware.accelerators import ascend_npu

    pkg_root = tmp_path / "transformers" / "models" / "llama"
    pkg_root.mkdir(parents=True)
    for rel in (
        tmp_path / "transformers" / "__init__.py",
        tmp_path / "transformers" / "models" / "__init__.py",
        pkg_root / "__init__.py",
    ):
        rel.write_text("")
    (pkg_root / "modeling_llama.py").write_text(
        "def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):\n"
        "    return ('orig', q, k)\n"
    )

    fake_torch_npu = types.ModuleType("torch_npu")
    fake_torch_npu.npu_rotary_mul = lambda x, cos, sin: ("fused", x, cos, sin)
    fake_npu = types.SimpleNamespace(is_available=lambda: True)

    saved_modules = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name == "transformers" or name.startswith("transformers.")
    }
    saved_meta_path = list(sys.meta_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)

    try:
        assert ascend_npu.install_npu_fused_rotary_lazy() is True
        assert "transformers" not in sys.modules
        assert ascend_npu._LLAMA_ROTARY_MODULE_NAME not in sys.modules
        assert any(
            isinstance(finder, ascend_npu._LlamaRotaryPatchFinder)
            for finder in sys.meta_path
        )

        # Calling find_spec before importing must not disarm the hook.
        assert (
            importlib.util.find_spec(ascend_npu._LLAMA_ROTARY_MODULE_NAME) is not None
        )
        assert any(
            isinstance(finder, ascend_npu._LlamaRotaryPatchFinder)
            for finder in sys.meta_path
        )

        mod = importlib.import_module(ascend_npu._LLAMA_ROTARY_MODULE_NAME)
        assert getattr(mod.apply_rotary_pos_emb, "_rlinf_npu_fused", False) is True
        # Original loader must be restored on the module and spec.
        assert not isinstance(mod.__loader__, ascend_npu._LlamaRotaryPatchLoader)
        assert not isinstance(mod.__spec__.loader, ascend_npu._LlamaRotaryPatchLoader)

        # importlib.reload must re-apply the fused rotary patch as well.
        reloaded = importlib.reload(mod)
        assert getattr(reloaded.apply_rotary_pos_emb, "_rlinf_npu_fused", False) is True
    finally:
        sys.meta_path[:] = saved_meta_path
        for name in list(sys.modules):
            if name == "transformers" or name.startswith("transformers."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


def test_dynamic_scheduler_worker_module_and_state_isolation():
    """Dynamic scheduler lives under rlinf.workers and keeps per-instance state."""
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    from rlinf.workers.dynamic_scheduler import (
        ComponentManager,
        RolloutScalingScheduler,
        SchedulerWorker,
    )
    from rlinf.workers.dynamic_scheduler.utils import (
        DynamicSchedulerState,
        get_valid_dp_sizes,
    )

    assert issubclass(SchedulerWorker, Worker)
    assert RolloutScalingScheduler is not None
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("rlinf.scheduler.dynamic_scheduler")

    cfg = OmegaConf.create(
        {
            "algorithm": {"group_size": 2, "n_minibatches": 2},
            "data": {"rollout_batch_size": 8},
            "rollout": {"max_running_requests": 4},
        }
    )
    assert get_valid_dp_sizes(cfg, total_gpus=8, model_parallel_size_with_cp=2) == [
        1,
        2,
        4,
    ]

    placement = SimpleNamespace(
        _components=["rollout", "actor", "inference"],
        rollout_num_model_instances=2,
        rollout_world_size=4,
        actor_dp_size=1,
        actor_world_size=2,
        inference_dp_size=1,
        inference_world_size=2,
    )
    kwargs = {
        "config": cfg,
        "component_placement": placement,
        "use_pre_process_policy": True,
        "use_wait_before_last_iter_policy": True,
        "channel_factory": lambda name: name,
        "_logger": logging.getLogger("test_dynamic_scheduler"),
    }

    with pytest.raises(ValueError, match="Expected component_role"):
        ComponentManager.create("unknown", **kwargs)

    managers_a = {
        role: ComponentManager.create(role, **kwargs)
        for role in ("rollout", "actor", "inference")
    }
    managers_b = {
        role: ComponentManager.create(role, **kwargs)
        for role in ("rollout", "actor", "inference")
    }

    with pytest.raises(RuntimeError, match="DynamicSchedulerState"):
        managers_a["actor"]._get_scheduler_state()

    state_a = DynamicSchedulerState(cfg, total_gpus=8, component_managers=managers_a)
    state_b = DynamicSchedulerState(cfg, total_gpus=8, component_managers=managers_b)
    for m in managers_a.values():
        m.bind_scheduler_state(state_a)
    for m in managers_b.values():
        m.bind_scheduler_state(state_b)

    state_a.update("rollout", released_gpu_num=2, incremental_gpu_num=0)
    assert managers_a["actor"]._get_scheduler_state().available_gpu_num == 2
    assert managers_b["actor"]._get_scheduler_state().available_gpu_num == 0


def test_online_rollout_and_router_workers_http_server_routes():
    """ServerRolloutWorker and OnlineRouterWorker serve JSON, SSE, and upgraded HTTPClient."""
    import asyncio
    from types import SimpleNamespace

    import aiohttp

    from rlinf.scheduler import HTTPClient, HTTPServer
    from rlinf.workers.rollout.server.online_router_worker import OnlineRouterWorker
    from rlinf.workers.rollout.server.server_rollout_worker import (
        ServerRolloutWorker,
        TrainingDataStorage,
    )

    async def _run():
        # 1. ServerRolloutWorker /api/training/submit over HTTPServer
        rollout_w = ServerRolloutWorker.__new__(ServerRolloutWorker)
        rollout_w._server_host = "127.0.0.1"
        rollout_w._server_port = 0
        rollout_w._http_server_name = "tracking_rollout"
        rollout_w._http_server = None
        rollout_w._server_started = False
        rollout_w._data_source = asyncio.Queue()
        rollout_w._storage = TrainingDataStorage({"enabled": False})
        rollout_w._track_data_enable = True
        rollout_w._http_servers = {}
        rollout_w.log_info = lambda _msg: None
        rollout_w.log_debug = lambda _msg: None

        def _make_local_server(
            name, *, host="127.0.0.1", port=0, register=False, **_kw
        ):
            del register
            srv = HTTPServer(host=host, port=port)
            rollout_w._http_servers[name] = srv
            return srv

        async def _close_local_server(name):
            srv = rollout_w._http_servers.pop(name, None)
            if srv is not None:
                await srv.close()

        rollout_w.create_http_server = _make_local_server
        rollout_w.close_http_server = _close_local_server
        rollout_w._setup_routes()
        await rollout_w.server_start()
        try:
            url = f"http://127.0.0.1:{rollout_w._server_port}"
            async with HTTPClient(url, transport="auto") as client:
                reply = await client.post(
                    "/api/training/submit",
                    {"prompt": "hi", "completion": "world", "accepted": 1.0},
                )
                assert client.transport == "connection"
                assert reply["status"] == "submitted"
                assert reply["queue_position"] == 1
            queued = await rollout_w._data_source.get()
            assert queued["prompt"] == "hi"
        finally:
            await rollout_w.server_stop()

        # 2. OnlineRouterWorker /v1/completions (JSON + SSE + 422 validation)
        router_w = OnlineRouterWorker.__new__(OnlineRouterWorker)
        router_w._server_host = "127.0.0.1"
        router_w._server_port = 0
        router_w._http_server_name = "online_router"
        router_w._http_server = None
        router_w._server_started = False
        router_w._rollout_instance_num = 1
        router_w._rollout_entry_ranks = [0]
        router_w._sampling_params = {"temperature": 0.7}
        router_w._sync_in_progress = False
        router_w._old_requests_complete = asyncio.Event()
        router_w._new_requests_blocked = asyncio.Event()
        router_w._new_requests_blocked.set()
        router_w._active_requests = {}
        router_w._http_servers = {}
        router_w.log_info = lambda _msg: None

        class _FakeGenHandle:
            async def async_wait(self):
                return [
                    [
                        {
                            "text": "def f(): pass",
                            "meta_info": {"finish_reason": {"type": "stop"}},
                        }
                    ]
                ]

        router_w.rollout_worker = SimpleNamespace(
            execute_on=lambda _rank: SimpleNamespace(
                async_generate=lambda **_kw: _FakeGenHandle()
            )
        )

        def _make_router_server(
            name, *, host="127.0.0.1", port=0, register=False, **_kw
        ):
            del register
            srv = HTTPServer(host=host, port=port)
            router_w._http_servers[name] = srv
            return srv

        async def _close_router_server(name):
            srv = router_w._http_servers.pop(name, None)
            if srv is not None:
                await srv.close()

        router_w.create_http_server = _make_router_server
        router_w.close_http_server = _close_router_server
        router_w._setup_routes()
        await router_w.server_start()
        try:
            url = f"http://127.0.0.1:{router_w._server_port}"
            async with aiohttp.ClientSession() as raw:
                async with raw.post(
                    f"{url}/v1/completions", json={"prompt": "code", "stream": False}
                ) as resp:
                    assert resp.status == 200
                    body = await resp.json()
                    assert body["choices"][0]["text"] == "def f(): pass"

                async with raw.post(
                    f"{url}/v1/completions", json={"prompt": "code", "stream": True}
                ) as resp:
                    assert resp.status == 200
                    assert "text/event-stream" in resp.content_type
                    sse_text = await resp.text()
                    assert "def f(): pass" in sse_text
                    assert "data: [DONE]" in sse_text

                async with raw.post(f"{url}/v1/completions", json={}) as resp:
                    assert resp.status == 422
        finally:
            await router_w.server_stop()

    asyncio.run(_run())


class _IsolatedHttpDeviceWorker(Worker):
    """Worker verifying HTTP device resolution under isolated multi-GPU placement."""

    def __init__(self):
        super().__init__()
        self._srv = None

    def start_http_probe_server(self, name: str) -> dict:
        import asyncio

        assert self.torch_platform is not None
        assert self.torch_platform.is_initialized() is False
        resolved = self._resolve_http_local_device()
        self._srv = self.create_http_server(name, register=True)

        async def _echo_gpu(payload: dict) -> dict:
            t = payload["t"]
            return {"dev": str(t.device), "sum": float(t.sum().item())}

        self._srv.post("/echo_gpu", _echo_gpu)
        self._srv_loop = asyncio.new_event_loop()
        self._srv_thread = threading.Thread(
            target=self._srv_loop.run_forever, daemon=True
        )
        self._srv_thread.start()
        asyncio.run_coroutine_threadsafe(self._srv.start(), self._srv_loop).result(
            timeout=15
        )
        return {
            "rank": self._rank,
            "local_rank": self._local_rank,
            "local_accelerator_rank": self._local_accelerator_rank,
            "resolved": str(resolved),
            "url": self._srv.url,
        }

    def run_http_probe_client(self, name: str) -> dict:
        import asyncio

        assert self.torch_platform is not None
        assert self.torch_platform.is_initialized() is False
        resolved = self._resolve_http_local_device()

        async def _call() -> dict:
            cli = self.connect_http_server(name, transport="connection", timeout_s=20.0)
            try:
                t = torch.full((1024,), 3.0, device=resolved)
                return await cli.post("/echo_gpu", {"t": t})
            finally:
                await cli.close()

        reply = asyncio.run(_call())
        return {
            "rank": self._rank,
            "local_rank": self._local_rank,
            "local_accelerator_rank": self._local_accelerator_rank,
            "resolved": str(resolved),
            "reply": reply,
        }

    def stop_http_probe_server(self) -> None:
        import asyncio

        if self._srv is not None:
            asyncio.run_coroutine_threadsafe(self._srv.close(), self._srv_loop).result(
                timeout=15
            )
            self._srv_loop.call_soon_threadsafe(self._srv_loop.stop)
            self._srv_thread.join(timeout=5)
            self._srv_loop.close()
            self._srv = None


def test_find_free_port_avoids_ephemeral_range_and_respects_max_port():
    """Cluster.find_free_port samples outside ip_local_port_range and ignores global random.seed."""
    import random

    eph_lo, eph_hi = Cluster._get_ephemeral_port_range()
    ports: list[int] = []
    for _ in range(30):
        random.seed(0)
        port = Cluster.find_free_port()
        assert Cluster.PORT_MIN <= port <= Cluster.PORT_MAX
        assert not (eph_lo <= port <= eph_hi), (
            f"Expected port outside ephemeral range [{eph_lo}, {eph_hi}], got {port}"
        )
        assert port not in Cluster.RESERVED_PORTS
        ports.append(port)
    # SystemRandom must not collapse to one deterministic port under random.seed(0).
    assert len(set(ports)) > 1

    bounded = Cluster.find_free_port(max_port_num=25000)
    assert Cluster.PORT_MIN <= bounded <= 25000

    with pytest.raises(ValueError, match="max_port_num"):
        Cluster.find_free_port(max_port_num=512)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux abstract AF_UNIX port lock")
def test_port_lock_abstract_unix_socket_cross_process_and_exit_release():
    """PortLock enforces netns-wide mutual exclusion without blocking TCP bind and frees on SIGKILL."""
    import socket
    import subprocess
    from datetime import timedelta

    import torch.distributed as dist

    from rlinf.scheduler.worker.lock import PortLock

    worker = object.__new__(Worker)
    lock = PortLock(worker)
    try:
        port = Cluster.find_free_port()
        assert lock.acquire(port) is True
        # Re-acquiring the same port in the same process fails atomically.
        assert lock.acquire(port) is False

        # Holding the AF_UNIX abstract lock must NOT prevent TCP / TCPStore from binding port.
        store = dist.TCPStore(
            "127.0.0.1",
            port,
            1,
            is_master=True,
            timeout=timedelta(seconds=5),
            wait_for_workers=False,
        )
        assert store.port == port
        del store

        # A second independent process in the same netns is rejected while lock is held.
        probe_code = (
            "from rlinf.scheduler.worker.lock import PortLock; "
            "from rlinf.scheduler.worker.worker import Worker; "
            f"lk = PortLock(object.__new__(Worker)); "
            f"ok = lk.acquire({port}); "
            "lk.close(); "
            "print('ACQUIRED' if ok else 'BUSY')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        assert proc.stdout.strip() == "BUSY"

        # Explicit release frees the abstract lock immediately.
        lock.release(port)
        proc2 = subprocess.run(
            [sys.executable, "-c", probe_code],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        assert proc2.stdout.strip() == "ACQUIRED"

        # If an unrelated AF_INET socket already owns a port, acquire() returns False
        # without leaking its abstract AF_UNIX socket.
        busy_port = Cluster.find_free_port()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
            holder.bind(("", busy_port))
            holder.listen(1)
            assert lock.acquire(busy_port) is False
        assert lock.acquire(busy_port) is True
        lock.release(busy_port)

        # Killing a child holder with SIGKILL immediately releases the kernel lock.
        kill_port = Cluster.find_free_port()
        holder_code = (
            "import time; "
            "from rlinf.scheduler.worker.lock import PortLock; "
            "from rlinf.scheduler.worker.worker import Worker; "
            f"lk = PortLock(object.__new__(Worker)); "
            f"assert lk.acquire({kill_port}); "
            "print('READY', flush=True); "
            "time.sleep(60)"
        )
        child = subprocess.Popen(
            [sys.executable, "-c", holder_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert child.stdout is not None
            assert child.stdout.readline().strip() == "READY"
            assert lock.acquire(kill_port) is False
            child.kill()
            child.wait(timeout=10)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=10)
        assert lock.acquire(kill_port) is True
        lock.release(kill_port)

        # Forked children must drop inherited abstract lock fds so closing the
        # parent's PortLock frees the port even while the child is still alive.
        fork_port = Cluster.find_free_port()
        assert lock.acquire(fork_port) is True
        r_fd, w_fd = os.pipe()
        ready_r, ready_w = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(w_fd)
            os.close(ready_r)
            os.write(ready_w, b"1")
            os.close(ready_w)
            os.read(r_fd, 1)
            os.close(r_fd)
            os._exit(0)
        os.close(r_fd)
        os.close(ready_w)
        try:
            assert os.read(ready_r, 1) == b"1"
            os.close(ready_r)
            lock.release(fork_port)
            lock2 = PortLock(worker)
            try:
                assert lock2.acquire(fork_port) is True
            finally:
                lock2.close()
        finally:
            os.write(w_fd, b"x")
            os.close(w_fd)
            os.waitpid(pid, 0)
    finally:
        lock.close()


class TestXprofilerProfiling:
    @pytest.fixture(autouse=True)
    def reset_state(self, monkeypatch):
        monkeypatch.setattr(kunlun_module, "_kunlun_profiling_active", False)
        monkeypatch.setenv("XPU_ENABLE_PROFILER_TRACING", "1")
        monkeypatch.setenv("XPROFILER_PYBIND_DISABLE_DEVICES", "0")
        self.nvtx = mock.Mock()
        with (
            patch("torch.cuda.nvtx.range_push", self.nvtx.range_push),
            patch("torch.cuda.nvtx.range_pop", self.nvtx.range_pop),
        ):
            yield

    def test_start_stop_are_idempotent(self):
        assert not KunlunXPUManager.is_profiling_active()

        KunlunXPUManager.stop_profiling()
        KunlunXPUManager.start_profiling(step_idx=3)
        KunlunXPUManager.start_profiling(step_idx=3)
        assert KunlunXPUManager.is_profiling_active()

        KunlunXPUManager.stop_profiling()
        KunlunXPUManager.stop_profiling()
        assert not KunlunXPUManager.is_profiling_active()

        KunlunXPUManager.start_profiling(step_idx=5)
        KunlunXPUManager.stop_profiling()

        assert self.nvtx.mock_calls == [
            mock.call.range_push("rlinf/profile/step_3"),
            mock.call.range_pop(),
            mock.call.range_push("rlinf/profile/step_5"),
            mock.call.range_pop(),
        ]

    @pytest.mark.parametrize("operation", ["start", "stop"])
    def test_api_failure_preserves_annotation_state(self, operation):
        if operation == "stop":
            KunlunXPUManager.start_profiling()
            self.nvtx.range_pop.side_effect = RuntimeError("expected")
            action = KunlunXPUManager.stop_profiling
        else:
            self.nvtx.range_push.side_effect = RuntimeError("expected")
            action = KunlunXPUManager.start_profiling
        with pytest.raises(RuntimeError, match="expected"):
            action()
        assert KunlunXPUManager.is_profiling_active() == (operation == "stop")

    def test_start_ignores_workers_without_tracing(self, monkeypatch):
        monkeypatch.delenv("XPU_ENABLE_PROFILER_TRACING")

        KunlunXPUManager.start_profiling(step_idx=3)

        assert not KunlunXPUManager.is_profiling_active()
        assert self.nvtx.mock_calls == []

    def test_range_is_transparent_when_inactive(self):
        with KunlunXPUManager.profiling_range("inactive"):
            result = 42

        assert result == 42
        assert self.nvtx.mock_calls == []

    def test_range_emits_nvtx_only_while_active(self):
        KunlunXPUManager.start_profiling()
        with KunlunXPUManager.profiling_range("actor/train"):
            pass
        KunlunXPUManager.stop_profiling()
        with KunlunXPUManager.profiling_range("actor/after"):
            pass

        assert self.nvtx.mock_calls == [
            mock.call.range_push("rlinf/profile/step"),
            mock.call.range_push("actor/train"),
            mock.call.range_pop(),
            mock.call.range_pop(),
        ]

    def test_nested_ranges_close_on_exception(self):
        KunlunXPUManager.start_profiling()
        self.nvtx.reset_mock()

        with pytest.raises(ValueError, match="expected"):
            with KunlunXPUManager.profiling_range("outer"):
                with KunlunXPUManager.profiling_range("inner"):
                    raise ValueError("expected")

        assert self.nvtx.mock_calls == [
            mock.call.range_push("outer"),
            mock.call.range_push("inner"),
            mock.call.range_pop(),
            mock.call.range_pop(),
        ]


class TestKunlunXPUDeviceDetection:
    @staticmethod
    def _install_fake_xpuml(
        monkeypatch,
        *,
        init_side_effect=None,
        count_return_value=8,
        count_side_effect=None,
        shutdown_side_effect=None,
    ):
        fake_xpuml = ModuleType("xpuml")
        fake_xpuml.xpumlInit = mock.Mock(side_effect=init_side_effect)
        fake_xpuml.xpumlDeviceGetCount = mock.Mock(
            return_value=count_return_value,
            side_effect=count_side_effect,
        )
        fake_xpuml.xpumlShutdown = mock.Mock(side_effect=shutdown_side_effect)
        monkeypatch.setitem(sys.modules, "xpuml", fake_xpuml)
        return fake_xpuml

    def test_get_num_devices_returns_count_and_shuts_down_once(self, monkeypatch):
        fake_xpuml = self._install_fake_xpuml(monkeypatch, count_return_value=8)

        assert KunlunXPUManager.get_num_devices() == 8
        fake_xpuml.xpumlInit.assert_called_once_with()
        fake_xpuml.xpumlDeviceGetCount.assert_called_once_with()
        fake_xpuml.xpumlShutdown.assert_called_once_with()

    def test_get_num_devices_returns_zero_on_count_error_and_shuts_down_once(
        self, monkeypatch
    ):
        fake_xpuml = self._install_fake_xpuml(
            monkeypatch, count_side_effect=RuntimeError("count failed")
        )

        assert KunlunXPUManager.get_num_devices() == 0
        fake_xpuml.xpumlInit.assert_called_once_with()
        fake_xpuml.xpumlShutdown.assert_called_once_with()

    def test_get_num_devices_ignores_shutdown_error_after_count_succeeds(
        self, monkeypatch
    ):
        fake_xpuml = self._install_fake_xpuml(
            monkeypatch,
            count_return_value=8,
            shutdown_side_effect=RuntimeError("shutdown failed"),
        )

        assert KunlunXPUManager.get_num_devices() == 8
        fake_xpuml.xpumlInit.assert_called_once_with()
        fake_xpuml.xpumlDeviceGetCount.assert_called_once_with()
        fake_xpuml.xpumlShutdown.assert_called_once_with()

    def test_get_num_devices_skips_shutdown_when_init_fails(self, monkeypatch):
        fake_xpuml = self._install_fake_xpuml(
            monkeypatch, init_side_effect=RuntimeError("init failed")
        )

        assert KunlunXPUManager.get_num_devices() == 0
        fake_xpuml.xpumlInit.assert_called_once_with()
        fake_xpuml.xpumlDeviceGetCount.assert_not_called()
        fake_xpuml.xpumlShutdown.assert_not_called()


def test_check_worker_alive_uses_gcs_without_dashboard_list_actors(cluster):
    """Worker.check_worker_alive queries GCS directly without hitting dashboard HTTP."""
    actor_name = f"gcs-liveness-probe-{uuid.uuid4().hex[:8]}"

    @ray.remote
    class _ProbeActor:
        def ping(self) -> bool:
            return True

    handle = _ProbeActor.options(name=actor_name, namespace=Cluster.NAMESPACE).remote()
    assert ray.get(handle.ping.remote()) is True

    with patch(
        "ray.util.state.list_actors",
        side_effect=AssertionError("check_worker_alive must not call list_actors"),
    ):
        assert Worker.check_worker_alive(actor_name) is True
        assert Worker.check_worker_alive(f"{actor_name}-missing") is False

        ray.kill(handle)
        deadline = time.monotonic() + 10.0
        while Worker.check_worker_alive(actor_name) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert Worker.check_worker_alive(actor_name) is False


def test_sequence_sft_carries_detached_memory_and_syncs_only_last_segment():
    from contextlib import contextmanager, nullcontext

    from rlinf.hybrid_engines.fsdp.strategy.fsdp import FSDPStrategy
    from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

    class RecurrentLoss(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))
            self.sync = True
            self.events = []

        @contextmanager
        def no_sync(self):
            self.sync = False
            try:
                yield
            finally:
                self.sync = True

        def forward(self, data, forward_type, memory):
            self.events.append(self.sync)
            assert data["policy_noise_seed"].shape == (1, 4)
            state = self.weight * data["action"].sum()
            if memory is not None:
                assert not memory.requires_grad
                state = state + memory
            return {
                "memory": state,
                "ttt_update_rms": state.abs(),
                "loss": state.square() / data["denominator"][0],
            }

    # Run the actual FSDP accumulation policy without creating a Ray actor.
    worker = object.__new__(FSDPVlaSftWorker)
    worker.cfg = OmegaConf.create(
        {
            "actor": {
                "model": {
                    "sequence_training": True,
                    "tbptt_segment_length": 4,
                    "rl_head_config": {"use_ttt": True},
                },
                "seed": 42,
                "fsdp_config": {"enable_gradient_accumulation": True},
            },
            "runner": {"max_steps": 4, "max_epochs": -1},
        }
    )
    worker.device = torch.device("cpu")
    worker.model = RecurrentLoss()
    worker._strategy = FSDPStrategy(worker.cfg.actor, world_size=1)
    worker.amp_context = nullcontext()
    worker.grad_scaler = torch.amp.GradScaler("cpu", enabled=False)
    worker.gradient_accumulation = 2
    worker.global_batch_size = 2
    worker.micro_batch_size = 1
    batch = {
        "action": torch.ones(8),
        "anchor_valid": torch.ones((1, 8), dtype=torch.bool),
        "denominator": torch.tensor([8.0]),
        "descriptions": [
            {"anchors": list(range(0, 128, 16)), "episode": 2, "epoch": 3}
        ],
    }
    worker.data_config = {"data": {"sample_count": 5}}
    worker.data_loader = iter([batch, batch])
    assert worker.get_max_steps_per_epoch() == 3

    for last in (False, True):
        metrics = worker._forward_backward_microbatch(batch, last)
        # The two states are 4w and 4w + stop_gradient(4w).
        assert metrics["loss"] == 10.0
        assert metrics["ttt_update_rms"] == 6.0
    assert worker.model.weight.grad.item() == 12.0
    assert worker.model.events == [False, False, False, True]
    batch["action"][0] = torch.nan
    with pytest.raises(FloatingPointError, match="Non-finite sequence loss"):
        worker._forward_backward_microbatch(batch, True)
    assert worker.model.weight.grad.item() == 12.0


def test_sequence_checkpoint_validates_shards_and_processor(tmp_path):
    from rlinf.workers.sft.fsdp_vla_sft_worker import SequenceCheckpoint

    actor = tmp_path / "global_step_2" / "actor"
    for name in (
        "data.pt",
        "rng.pt",
        "model_state_dict/full_weights.pt",
        "dcp_checkpoint/.metadata",
    ):
        path = actor / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"state")
    progress = {"step": 2, "optimizer_steps": 2, "microbatches_consumed": 4}
    metadata = {
        "format": "rlinf_native_gr00t_sequence_v1",
        "processor": {"action_clip_outliers": False},
    }
    with pytest.raises(ValueError, match="DCP shards"):
        SequenceCheckpoint.publish(actor, metadata, progress)
    assert not (actor.parent / "_SUCCESS").exists()

    shard = actor / "dcp_checkpoint/__0_0.distcp"
    shard.write_bytes(b"shard")
    SequenceCheckpoint.publish(actor, metadata, progress)
    shard.write_bytes(b"")
    with pytest.raises(ValueError, match="Incomplete sequence checkpoint member"):
        SequenceCheckpoint.validate(actor)
    shard.write_bytes(b"shard")
    bundle = actor / "processor_bundle.json"
    bundle.write_text(bundle.read_text().replace("false", "true "))
    with pytest.raises(ValueError, match="Processor bundle differs"):
        SequenceCheckpoint.validate(actor)


def test_command_manager_get_command_timeout_wakeup_and_supersede():
    """CommandManager.get_command(timeout=...) returns None on idle, wakes on put, and isolates incarnations."""
    from rlinf.scheduler.manager.command_manager import CommandManager

    async def _run() -> None:
        cm = CommandManager()
        addr = WorkerAddress("cmd_timeout_worker", 0)
        await cm.register_worker(addr, unique_id="uid-1", generation=1)

        # Idle timeout returns None and removes the empty queue entry.
        assert await cm.get_command(addr, timeout=0.03) is None
        assert addr not in cm._request_queue_map

        # Concurrent waiter wakes promptly when a command arrives.
        waiter = asyncio.create_task(cm.get_command(addr, timeout=5.0))
        await asyncio.sleep(0.01)
        cmd1 = WorkerCMD(id="c1", function_name="ping", no_return=True)
        await cm.put_command(addr, cmd1)
        assert await waiter is cmd1

        # Superseding an incarnation while an old waiter is pending on queue1 must
        # not drop queue2 when the old waiter exits on timeout.
        old_waiter = asyncio.create_task(cm.get_command(addr, timeout=0.05))
        await asyncio.sleep(0.01)
        await cm.register_worker(addr, unique_id="uid-2", generation=2)
        cmd2 = WorkerCMD(
            id="c2",
            function_name="ping",
            no_return=True,
            target_unique_id="uid-2",
            target_generation=2,
        )
        await cm.put_command(addr, cmd2)
        assert await old_waiter is None
        assert await cm.get_command(addr, timeout=0.5) is cmd2

    asyncio.run(_run())
