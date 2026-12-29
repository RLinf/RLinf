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

"""Comprehensive tests for worker scaling and communication resilience.

Covers:
- Communication correctness during and after scale-up/scale-down
- Recovery after scale-down + scale-up cycles
- Collective group reset and work-queue behaviour under scaling
- Concurrency scenarios: communication during scaling, concurrent scaling
  and communication, rapid scale oscillation
- CollectiveWorkQueue shutdown semantics
"""

import logging
import os
import signal
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

import pytest
import torch
from testing_workers import (
    AutoRecoveryExitNTimesWorker,
    AutoRecoveryExitOnceWorker,
    AutoRecoveryOrderedWorker,
    CollectiveReceiver,
    FlakeyCollectiveSender,
    MultiFuncPartialFailureWorker,
    SlowWorker,
    make_idle_func_result,
    make_local_rendezvous,
)

from rlinf.scheduler import (
    AccelPlane,
    AsyncFuncWork,
    AsyncWork,
    Cluster,
    ClusterRendezvous,
    Connection,
    ConnectionManager,
    ConnectionOptions,
    ConnectionSpec,
    NodePlacementStrategy,
    PeerSpec,
    Transport,
    TransportError,
    Worker,
    WorkerAddress,
)
from rlinf.scheduler.connection import ConnectionWorkQueue
from rlinf.scheduler.manager.worker_manager import WorkerManager
from rlinf.scheduler.worker.worker import _TrackedRLock
from rlinf.scheduler.worker.worker_group import (
    WorkerGroupFunc,
    WorkerGroupFuncExecutionError,
    WorkerGroupFuncResult,
)


def _wait_until(predicate, timeout: float = 2.0, poll_interval: float = 0.005) -> bool:
    """Wait until ``predicate()`` returns truthy without using ``time.sleep``."""
    waiter = threading.Event()
    deadline = time.monotonic() + timeout
    while not predicate():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        waiter.wait(min(poll_interval, remaining))
    return True


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cluster():
    """Provides a single-node Cluster for the test module."""
    cluster_instance = Cluster(num_nodes=1)
    yield cluster_instance


@pytest.fixture
def track_group():
    """Register launched WorkerGroups and shut them down at test teardown."""
    groups = []

    def _track(group):
        groups.append(group)
        return group

    yield _track
    for group in reversed(groups):
        group.shutdown()


# ---------------------------------------------------------------------------
# Worker subclasses used by integration tests
# ---------------------------------------------------------------------------


class PingSender(Worker):
    """Worker that sends a dict message to a peer."""

    def send_ping(self, dst_group: str, dst_rank: int, payload: str):
        self.send(
            {"from_rank": self._rank, "payload": payload},
            dst_group,
            dst_rank,
        )
        return {"sent": True, "rank": self._rank, "world_size": self._world_size}


class PingReceiver(Worker):
    """Worker that receives a dict message from a peer."""

    def recv_ping(self, src_group: str, src_rank: int):
        data = self.recv(src_group, src_rank)
        return {
            "received": data,
            "rank": self._rank,
            "world_size": self._world_size,
        }


class TensorSender(Worker):
    """Worker that sends a CPU tensor to a peer."""

    def send_tensor_payload(self, dst_group: str, dst_rank: int, value: float):
        tensor = torch.tensor([value, value + 1, value + 2])
        self.send(tensor, dst_group, dst_rank)
        return {"sent": True, "rank": self._rank}


class TensorReceiver(Worker):
    """Worker that receives a CPU tensor from a peer."""

    def recv_tensor_payload(self, src_group: str, src_rank: int):
        tensor = self.recv(src_group, src_rank)
        return {
            "values": tensor.tolist(),
            "rank": self._rank,
        }


_RETRY_ON_DEATH_OPTS = ConnectionOptions(retry_on_peer_death=True)


class DeferredTensorSender(Worker):
    """Worker that starts an async tensor send and waits later."""

    def __init__(self):
        super().__init__()
        self._pending_send = None

    def start_async_tensor_send(
        self, dst_group: str, dst_rank: int, value: float, on_cpu: bool
    ):
        if not on_cpu:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        device = "cpu" if on_cpu else "cuda"
        tensor = torch.tensor([value, value + 1, value + 2], device=device)
        self._pending_send = self.send(
            tensor, dst_group, dst_rank, async_op=True, options=_RETRY_ON_DEATH_OPTS
        )
        return {
            "started": True,
            "rank": self._rank,
            "device": device,
        }

    def send_tensor_payload(
        self, dst_group: str, dst_rank: int, value: float, on_cpu: bool
    ):
        if not on_cpu:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        device = "cpu" if on_cpu else "cuda"
        tensor = torch.tensor([value, value + 1, value + 2], device=device)
        self.send(tensor, dst_group, dst_rank, options=_RETRY_ON_DEATH_OPTS)
        return {
            "sent": True,
            "rank": self._rank,
            "device": device,
        }

    def wait_pending_send(self):
        assert self._pending_send is not None, "No pending send to wait for."
        self._pending_send.wait()
        self._pending_send = None
        return {"completed": True, "rank": self._rank}


class DeferredTensorReceiver(Worker):
    """Worker that receives tensor payloads after a delayed scale event."""

    def recv_delayed_tensor_payload(self, src_group: str, src_rank: int):
        tensor = self.recv(src_group, src_rank, options=_RETRY_ON_DEATH_OPTS)
        return {
            "values": tensor.detach().cpu().tolist(),
            "rank": self._rank,
            "is_cuda": tensor.is_cuda,
        }


class _DeferredCommWorker(Worker):
    """Worker mixin that can start a comm op and wait on it later."""

    def __init__(self):
        super().__init__()
        self._pending_work = None
        self._pending_thread = None
        self._pending_threads = None
        self._pending_result = None
        self._pending_results = None
        self._pending_error = None

    def _start_pending_sync(self, func):
        self._pending_result = None
        self._pending_error = None

        def run():
            try:
                self._pending_result = func()
            except Exception as error:  # pragma: no cover - exercised via wait
                self._pending_error = error

        self._pending_thread = threading.Thread(target=run, daemon=True)
        self._pending_thread.start()

    def _start_pending_sync_many(self, funcs):
        self._pending_results = [None] * len(funcs)
        self._pending_error = None

        def make_run(index, func):
            def run():
                try:
                    self._pending_results[index] = func()
                except Exception as error:  # pragma: no cover - exercised via wait
                    self._pending_error = error

            return run

        self._pending_threads = [
            threading.Thread(target=make_run(index, func), daemon=True)
            for index, func in enumerate(funcs)
        ]
        for thread in self._pending_threads:
            thread.start()

    def _wait_pending(self):
        if isinstance(self._pending_work, list):
            results = [work.wait() for work in self._pending_work]
            self._pending_work = None
            return results

        if self._pending_work is not None:
            result = self._pending_work.wait()
            self._pending_work = None
            return result

        if self._pending_threads is not None:
            for thread in self._pending_threads:
                thread.join()
            self._pending_threads = None
            if self._pending_error is not None:
                error = self._pending_error
                self._pending_error = None
                raise error
            results = self._pending_results
            self._pending_results = None
            return results

        assert self._pending_thread is not None, "No pending operation to wait for."
        self._pending_thread.join()
        self._pending_thread = None
        if self._pending_error is not None:
            error = self._pending_error
            self._pending_error = None
            raise error
        result = self._pending_result
        self._pending_result = None
        return result


class DeferredObjectSender(_DeferredCommWorker):
    """Worker that starts an object send and waits later."""

    def start_send_payload(
        self, dst_group: str, dst_rank: int, payload: str, async_op: bool
    ):
        message = {"from_rank": self._rank, "payload": payload}
        if async_op:
            self._pending_work = self.send(
                message,
                dst_group,
                dst_rank,
                async_op=True,
                options=_RETRY_ON_DEATH_OPTS,
            )
        else:
            self._start_pending_sync(
                lambda: self.send(
                    message,
                    dst_group,
                    dst_rank,
                    async_op=False,
                    options=_RETRY_ON_DEATH_OPTS,
                )
            )
        return {"started": True, "rank": self._rank, "async_op": async_op}

    def wait_pending_send(self):
        self._wait_pending()
        return {"completed": True, "rank": self._rank}

    def start_async_send_payloads(
        self, dst_group: str, dst_rank: int, payload_prefix: str, count: int
    ):
        self._pending_work = [
            self.send(
                {"from_rank": self._rank, "payload": f"{payload_prefix}-{idx}"},
                dst_group,
                dst_rank,
                async_op=True,
                options=_RETRY_ON_DEATH_OPTS,
            )
            for idx in range(count)
        ]
        return {"started": True, "rank": self._rank, "count": count}


class DeferredObjectReceiver(Worker):
    """Worker that receives object payloads after a delayed scale event."""

    def recv_delayed_payload(
        self, src_group: str, src_rank: int, async_op: bool = False
    ):
        data = self.recv(
            src_group, src_rank, async_op=async_op, options=_RETRY_ON_DEATH_OPTS
        )
        if async_op:
            data = data.wait()
        return {
            "received": data,
            "rank": self._rank,
        }

    def recv_delayed_payloads(
        self, src_group: str, src_rank: int, count: int, async_op: bool = False
    ):
        if async_op:
            works = [
                self.recv(
                    src_group, src_rank, async_op=True, options=_RETRY_ON_DEATH_OPTS
                )
                for _ in range(count)
            ]
            results = [work.wait() for work in works]
        else:
            results = [
                self.recv(src_group, src_rank, options=_RETRY_ON_DEATH_OPTS)
                for _ in range(count)
            ]
        return {
            "received": results,
            "rank": self._rank,
        }


class DeferredSendTensorSender(_DeferredCommWorker):
    """Worker that starts a send_tensor op and waits later."""

    def _make_tensor(self, value: float, on_cpu: bool) -> torch.Tensor:
        if not on_cpu:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        device = "cpu" if on_cpu else "cuda"
        return torch.tensor([value, value + 1, value + 2], device=device)

    def start_send_tensor_payload(
        self, dst_group: str, dst_rank: int, value: float, on_cpu: bool, async_op: bool
    ):
        tensor = self._make_tensor(value, on_cpu)
        if async_op:
            self._pending_work = self.send_tensor(
                tensor, dst_group, dst_rank, async_op=True, options=_RETRY_ON_DEATH_OPTS
            )
        else:
            self._start_pending_sync(
                lambda: self.send_tensor(
                    tensor,
                    dst_group,
                    dst_rank,
                    async_op=False,
                    options=_RETRY_ON_DEATH_OPTS,
                )
            )
        return {
            "started": True,
            "rank": self._rank,
            "device": "cpu" if on_cpu else "cuda",
            "async_op": async_op,
        }

    def wait_pending_send(self):
        self._wait_pending()
        return {"completed": True, "rank": self._rank}

    def start_async_send_tensor_payloads(
        self,
        dst_group: str,
        dst_rank: int,
        start_value: float,
        count: int,
        on_cpu: bool,
    ):
        self._pending_work = [
            self.send_tensor(
                self._make_tensor(start_value + idx * 10.0, on_cpu),
                dst_group,
                dst_rank,
                async_op=True,
                options=_RETRY_ON_DEATH_OPTS,
            )
            for idx in range(count)
        ]
        return {"started": True, "rank": self._rank, "count": count}


class DeferredSendTensorReceiver(Worker):
    """Worker that recv_tensors after a delayed scale event."""

    def recv_delayed_send_tensor_payload(
        self, src_group: str, src_rank: int, on_cpu: bool, async_op: bool = False
    ):
        if not on_cpu:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        device = "cpu" if on_cpu else "cuda"
        tensor = torch.empty(3, device=device)
        work = self.recv_tensor(
            tensor, src_group, src_rank, async_op=async_op, options=_RETRY_ON_DEATH_OPTS
        )
        if async_op:
            work.wait()
        return {
            "values": tensor.detach().cpu().tolist(),
            "rank": self._rank,
            "is_cuda": tensor.is_cuda,
        }

    def recv_delayed_send_tensor_payloads(
        self,
        src_group: str,
        src_rank: int,
        on_cpu: bool,
        count: int,
        async_op: bool = False,
    ):
        if not on_cpu:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        device = "cpu" if on_cpu else "cuda"
        tensors = [torch.empty(3, device=device) for _ in range(count)]
        if async_op:
            works = [
                self.recv_tensor(
                    tensor,
                    src_group,
                    src_rank,
                    async_op=True,
                    options=_RETRY_ON_DEATH_OPTS,
                )
                for tensor in tensors
            ]
            for work in works:
                work.wait()
        else:
            for tensor in tensors:
                self.recv_tensor(
                    tensor,
                    src_group,
                    src_rank,
                    async_op=False,
                    options=_RETRY_ON_DEATH_OPTS,
                )
        return {
            "values": [tensor.detach().cpu().tolist() for tensor in tensors],
            "rank": self._rank,
            "all_cuda": all(tensor.is_cuda for tensor in tensors),
        }


class DeferredBroadcastWorker(_DeferredCommWorker):
    """Worker that starts a broadcast op and waits later."""

    def run_broadcast_payload(
        self, payload: str, participant_ranks: list[int], src_rank: int = 0
    ):
        result = self.broadcast(
            {"from_rank": src_rank, "payload": payload}
            if self._rank == src_rank
            else None,
            groups=[(self._group_name, participant_ranks)],
            src=(self._group_name, src_rank),
            async_op=False,
            options=_RETRY_ON_DEATH_OPTS,
        )
        return {"received": result, "rank": self._rank}

    def start_broadcast_payload(
        self,
        payload: str,
        participant_ranks: list[int],
        src_rank: int = 0,
        async_op: bool = False,
    ):
        def do_broadcast():
            return self.broadcast(
                {"from_rank": src_rank, "payload": payload}
                if self._rank == src_rank
                else None,
                groups=[(self._group_name, participant_ranks)],
                src=(self._group_name, src_rank),
                async_op=False,
                options=_RETRY_ON_DEATH_OPTS,
            )

        if async_op:
            self._pending_work = self.broadcast(
                {"from_rank": src_rank, "payload": payload}
                if self._rank == src_rank
                else None,
                groups=[(self._group_name, participant_ranks)],
                src=(self._group_name, src_rank),
                async_op=True,
                options=_RETRY_ON_DEATH_OPTS,
            )
        else:
            self._start_pending_sync(do_broadcast)
        return {"started": True, "rank": self._rank, "async_op": async_op}

    def wait_pending_broadcast(self):
        result = self._wait_pending()
        return {"received": result, "rank": self._rank}


class TensorListSender(Worker):
    """Worker that sends a list of tensors."""

    def send_tensor_list(self, dst_group: str, dst_rank: int, n: int):
        tensors = [torch.ones(3) * i for i in range(n)]
        self.send(tensors, dst_group, dst_rank)
        return {"sent": True, "rank": self._rank}


class TensorListReceiver(Worker):
    """Worker that receives a list of tensors."""

    def recv_tensor_list(self, src_group: str, src_rank: int, expected_n: int):
        tensors = self.recv(src_group, src_rank)
        return {
            "count": len(tensors),
            "sums": [t.sum().item() for t in tensors],
            "rank": self._rank,
        }


class EchoWorker(Worker):
    """Worker that can both send and receive, useful for bidirectional tests."""

    def send_msg(self, dst_group: str, dst_rank: int, msg: str):
        self.send({"msg": msg, "from": self._rank}, dst_group, dst_rank)
        return {"sent": True, "rank": self._rank, "world_size": self._world_size}

    def recv_msg(self, src_group: str, src_rank: int):
        data = self.recv(src_group, src_rank)
        return {"data": data, "rank": self._rank, "world_size": self._world_size}

    def get_state(self):
        return {"rank": self._rank, "world_size": self._world_size}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _active_ranks(worker_group):
    return sorted(w.rank for w in worker_group.worker_info_list)


def _newly_activated_ranks(before_ranks, worker_group):
    """Return ranks that became active after a scale-up."""
    return sorted(set(_active_ranks(worker_group)) - set(before_ranks))


def _do_exchange(
    sender_group,
    receiver_group,
    sender_rank,
    receiver_rank,
    msg,
    sender_name,
    receiver_name,
):
    """Fire a send/recv exchange and return (send_result, recv_result)."""
    recv_work = receiver_group.execute_on(receiver_rank).recv_ping(
        sender_name, sender_rank
    )
    send_result = (
        sender_group.execute_on(sender_rank)
        .send_ping(receiver_name, receiver_rank, msg)
        .wait()[0]
    )
    recv_result = recv_work.wait()[0]
    return send_result, recv_result


def _do_tensor_exchange(
    sender_group,
    receiver_group,
    sender_rank,
    receiver_rank,
    value,
    sender_name,
    receiver_name,
):
    """Fire a tensor send/recv exchange."""
    recv_work = receiver_group.execute_on(receiver_rank).recv_tensor_payload(
        sender_name, sender_rank
    )
    send_result = (
        sender_group.execute_on(sender_rank)
        .send_tensor_payload(receiver_name, receiver_rank, value)
        .wait()[0]
    )
    recv_result = recv_work.wait()[0]
    return send_result, recv_result


# ===========================================================================
# INTEGRATION TESTS (require Ray cluster)
# ===========================================================================


class TestCommunicationAfterScaleTransitions:
    """Verify inter-worker P2P communication stays correct across scale events."""

    def test_object_send_recv_survives_scale_down_and_up(
        self, cluster: Cluster, track_group
    ):
        """Send/recv works before, after scale-down, and after scale-up."""
        sender_name = "scl_obj_sender"
        receiver_name = "scl_obj_receiver"
        sender = track_group(
            PingSender.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0]),
                name=sender_name,
            )
        )
        receiver = track_group(
            PingReceiver.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name=receiver_name,
            )
        )

        # 1) Before scaling
        s, r = _do_exchange(
            sender, receiver, 0, 1, "pre-scale", sender_name, receiver_name
        )
        assert s["sent"]
        assert r["received"]["payload"] == "pre-scale"
        assert r["world_size"] == 2

        # 2) Scale receiver down (remove rank 1)
        receiver.scale_down([1])
        assert _active_ranks(receiver) == [0]

        s, r = _do_exchange(
            sender, receiver, 0, 0, "post-down", sender_name, receiver_name
        )
        assert r["received"]["payload"] == "post-down"
        assert r["world_size"] == 1

        # 3) Scale receiver back up
        receiver.scale_up(NodePlacementStrategy([0]))
        assert _active_ranks(receiver) == [0, 1]

        s, r = _do_exchange(
            sender, receiver, 0, 1, "post-up", sender_name, receiver_name
        )
        assert r["received"]["payload"] == "post-up"
        assert r["world_size"] == 2

    def test_tensor_send_recv_survives_scale_transitions(
        self, cluster: Cluster, track_group
    ):
        """Tensor data is correctly transmitted after scale transitions.

        Deliberately communicates with a rank, kills it, then talks to a
        different surviving rank.  This exercises the ``peer_dead`` path in
        ``on_concerned_worker_death`` → ``reset_on_failure``.
        """
        sender_name = "scl_tensor_sender"
        receiver_name = "scl_tensor_receiver"
        sender = track_group(
            TensorSender.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0]),
                name=sender_name,
            )
        )
        receiver = track_group(
            TensorReceiver.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name=receiver_name,
            )
        )

        # Before scaling — communicate with rank 0
        s, r = _do_tensor_exchange(
            sender, receiver, 0, 0, 10.0, sender_name, receiver_name
        )
        assert r["values"] == [10.0, 11.0, 12.0]

        # Kill the rank we just communicated with, then talk to the survivor
        receiver.scale_down([0])
        assert _active_ranks(receiver) == [1]

        s, r = _do_tensor_exchange(
            sender, receiver, 0, 1, 20.0, sender_name, receiver_name
        )
        assert r["values"] == [20.0, 21.0, 22.0]

        # Scale up receiver, communicate with newly added rank
        before_scale_up = _active_ranks(receiver)
        receiver.scale_up(NodePlacementStrategy([0]))
        assert _active_ranks(receiver) == [0, 1]
        new_rank = _newly_activated_ranks(before_scale_up, receiver)[0]

        s, r = _do_tensor_exchange(
            sender, receiver, 0, new_rank, 30.0, sender_name, receiver_name
        )
        assert r["values"] == [30.0, 31.0, 32.0]

    def test_tensor_list_send_recv_after_scaling(self, cluster: Cluster, track_group):
        """Tensor-list communication works after scale transitions."""
        sender_name = "scl_tl_sender"
        receiver_name = "scl_tl_receiver"
        sender = track_group(
            TensorListSender.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0]),
                name=sender_name,
            )
        )
        receiver = track_group(
            TensorListReceiver.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name=receiver_name,
            )
        )

        # Before scaling
        recv_work = receiver.execute_on(0).recv_tensor_list(sender_name, 0, 4)
        sender.execute_on(0).send_tensor_list(receiver_name, 0, 4).wait()
        recv_result = recv_work.wait()[0]
        assert recv_result["count"] == 4
        assert recv_result["sums"] == [0.0, 3.0, 6.0, 9.0]

        # Scale down + up
        receiver.scale_down([0])
        before_scale_up = _active_ranks(receiver)
        receiver.scale_up(NodePlacementStrategy([0]))
        assert _active_ranks(receiver) == [0, 1]
        new_rank = _newly_activated_ranks(before_scale_up, receiver)[0]

        recv_work = receiver.execute_on(new_rank).recv_tensor_list(sender_name, 0, 3)
        sender.execute_on(0).send_tensor_list(receiver_name, new_rank, 3).wait()
        recv_result = recv_work.wait()[0]
        assert recv_result["count"] == 3

    def test_communication_with_sender_scaling(self, cluster: Cluster, track_group):
        """Communication works when the sender group is scaled."""
        sender_name = "scl_sender_scale"
        receiver_name = "scl_sender_scale_recv"
        sender = track_group(
            PingSender.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name=sender_name,
            )
        )
        receiver = track_group(
            PingReceiver.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0]),
                name=receiver_name,
            )
        )

        # Send from rank 1 of sender
        s, r = _do_exchange(
            sender, receiver, 1, 0, "from-rank-1", sender_name, receiver_name
        )
        assert r["received"]["payload"] == "from-rank-1"

        # Scale down sender (remove rank 1), then send from rank 0
        sender.scale_down([1])
        assert _active_ranks(sender) == [0]

        s, r = _do_exchange(
            sender, receiver, 0, 0, "after-sender-down", sender_name, receiver_name
        )
        assert r["received"]["payload"] == "after-sender-down"

        # Scale sender back up
        before_scale_up = _active_ranks(sender)
        sender.scale_up(NodePlacementStrategy([0]))
        assert _active_ranks(sender) == [0, 1]
        new_rank = _newly_activated_ranks(before_scale_up, sender)[0]

        s, r = _do_exchange(
            sender, receiver, new_rank, 0, "from-new-rank", sender_name, receiver_name
        )
        assert r["received"]["payload"] == "from-new-rank"


class TestRepeatedScaleCycles:
    """Verify communication correctness after multiple rapid scale-down/up cycles."""

    def test_multiple_scale_cycles(self, cluster: Cluster, track_group):
        """Repeated scale-down + scale-up cycles don't break communication."""
        sender_name = "cycle_sender"
        receiver_name = "cycle_receiver"
        sender = track_group(
            PingSender.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0]),
                name=sender_name,
            )
        )
        receiver = track_group(
            PingReceiver.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name=receiver_name,
            )
        )

        for cycle in range(3):
            # Communicate before scale-down
            s, r = _do_exchange(
                sender, receiver, 0, 1, f"cycle-{cycle}-pre", sender_name, receiver_name
            )
            assert r["received"]["payload"] == f"cycle-{cycle}-pre"

            # Scale down
            receiver.scale_down([1])
            assert _active_ranks(receiver) == [0]

            s, r = _do_exchange(
                sender, receiver, 0, 0, f"cycle-{cycle}-mid", sender_name, receiver_name
            )
            assert r["received"]["payload"] == f"cycle-{cycle}-mid"

            # Scale back up
            receiver.scale_up(NodePlacementStrategy([0]))
            assert 1 in _active_ranks(receiver)

        # Final communication
        s, r = _do_exchange(sender, receiver, 0, 1, "final", sender_name, receiver_name)
        assert r["received"]["payload"] == "final"

    def test_alternating_rank_scale(self, cluster: Cluster, track_group):
        """Scale different ranks in alternation to exercise group cache invalidation."""
        group_name = "alt_rank_group"
        echo_name = "alt_rank_echo"
        group = track_group(
            EchoWorker.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0, 0]),
                name=group_name,
            )
        )
        echo = track_group(
            EchoWorker.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0]),
                name=echo_name,
            )
        )

        # Communicate with rank 2
        recv_work = echo.execute_on(0).recv_msg(group_name, 2)
        group.execute_on(2).send_msg(echo_name, 0, "from-2").wait()
        result = recv_work.wait()[0]
        assert result["data"]["msg"] == "from-2"

        # Remove rank 2, communicate with rank 0
        group.scale_down([2])
        recv_work = echo.execute_on(0).recv_msg(group_name, 0)
        group.execute_on(0).send_msg(echo_name, 0, "from-0").wait()
        result = recv_work.wait()[0]
        assert result["data"]["msg"] == "from-0"

        # Remove rank 0, communicate with rank 1
        group.scale_down([0])
        assert _active_ranks(group) == [1]
        recv_work = echo.execute_on(0).recv_msg(group_name, 1)
        group.execute_on(1).send_msg(echo_name, 0, "from-1").wait()
        result = recv_work.wait()[0]
        assert result["data"]["msg"] == "from-1"

        # Scale back up and communicate with a new rank
        before_scale_up = _active_ranks(group)
        group.scale_up(NodePlacementStrategy([0]))
        assert _active_ranks(group) == [0, 1]
        new_rank = _newly_activated_ranks(before_scale_up, group)[0]
        recv_work = echo.execute_on(0).recv_msg(group_name, new_rank)
        group.execute_on(new_rank).send_msg(echo_name, 0, "from-new").wait()
        result = recv_work.wait()[0]
        assert result["data"]["msg"] == "from-new"


class TestWorldSizeConsistency:
    """Verify workers report consistent world_size after scaling."""

    def test_world_size_updated_on_all_workers(self, cluster: Cluster, track_group):
        group = track_group(
            EchoWorker.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name="ws_consistency",
            )
        )

        states = group.get_state().wait()
        assert all(s["world_size"] == 2 for s in states)

        group.scale_up(NodePlacementStrategy([0]))
        states = group.get_state().wait()
        assert all(s["world_size"] == 3 for s in states)

        group.scale_down([1])
        states = group.get_state().wait()
        assert all(s["world_size"] == 2 for s in states)
        assert sorted(s["rank"] for s in states) == [0, 2]

    def test_communication_uses_updated_world_size(self, cluster: Cluster, track_group):
        """send_ping / recv_ping report correct world_size in results."""
        sender_name = "ws_comm_sender"
        receiver_name = "ws_comm_receiver"
        sender = track_group(
            PingSender.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0]),
                name=sender_name,
            )
        )
        receiver = track_group(
            PingReceiver.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0]),
                name=receiver_name,
            )
        )

        s, r = _do_exchange(sender, receiver, 0, 0, "ws-1", sender_name, receiver_name)
        assert s["world_size"] == 1
        assert r["world_size"] == 1

        receiver.scale_up(NodePlacementStrategy([0]))
        s, r = _do_exchange(sender, receiver, 0, 1, "ws-2", sender_name, receiver_name)
        assert r["world_size"] == 2

        receiver.scale_down([1])
        s, r = _do_exchange(sender, receiver, 0, 0, "ws-3", sender_name, receiver_name)
        assert r["world_size"] == 1


class TestBidirectionalCommunicationAfterScaling:
    """Verify bidirectional send/recv between two groups after scaling either side."""

    def test_bidirectional_after_receiver_scale(self, cluster: Cluster, track_group):
        group_a_name = "bidir_a"
        group_b_name = "bidir_b"
        group_a = track_group(
            EchoWorker.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0]),
                name=group_a_name,
            )
        )
        group_b = track_group(
            EchoWorker.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name=group_b_name,
            )
        )

        # A -> B
        recv_work = group_b.execute_on(1).recv_msg(group_a_name, 0)
        group_a.execute_on(0).send_msg(group_b_name, 1, "a-to-b").wait()
        r = recv_work.wait()[0]
        assert r["data"]["msg"] == "a-to-b"

        # B -> A
        recv_work = group_a.execute_on(0).recv_msg(group_b_name, 0)
        group_b.execute_on(0).send_msg(group_a_name, 0, "b-to-a").wait()
        r = recv_work.wait()[0]
        assert r["data"]["msg"] == "b-to-a"

        # Scale down B
        group_b.scale_down([1])

        # A -> B (rank 0 now)
        recv_work = group_b.execute_on(0).recv_msg(group_a_name, 0)
        group_a.execute_on(0).send_msg(group_b_name, 0, "a-to-b-post").wait()
        r = recv_work.wait()[0]
        assert r["data"]["msg"] == "a-to-b-post"

        # B -> A
        recv_work = group_a.execute_on(0).recv_msg(group_b_name, 0)
        group_b.execute_on(0).send_msg(group_a_name, 0, "b-to-a-post").wait()
        r = recv_work.wait()[0]
        assert r["data"]["msg"] == "b-to-a-post"


class TestMultipleExchangesAfterScaling:
    """Verify multiple sequential exchanges work after a single scale event."""

    def test_burst_after_scale_up(self, cluster: Cluster, track_group):
        sender_name = "burst_sender"
        receiver_name = "burst_receiver"
        sender = track_group(
            PingSender.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0]),
                name=sender_name,
            )
        )
        receiver = track_group(
            PingReceiver.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0]),
                name=receiver_name,
            )
        )

        receiver.scale_up(NodePlacementStrategy([0]))
        new_rank = _newly_activated_ranks([0], receiver)[0]

        for i in range(5):
            s, r = _do_exchange(
                sender, receiver, 0, new_rank, f"burst-{i}", sender_name, receiver_name
            )
            assert r["received"]["payload"] == f"burst-{i}"

    def test_burst_after_scale_down_and_up(self, cluster: Cluster, track_group):
        sender_name = "burst2_sender"
        receiver_name = "burst2_receiver"
        sender = track_group(
            PingSender.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0]),
                name=sender_name,
            )
        )
        receiver = track_group(
            PingReceiver.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name=receiver_name,
            )
        )

        receiver.scale_down([1])
        before_scale_up = _active_ranks(receiver)
        receiver.scale_up(NodePlacementStrategy([0]))
        assert _active_ranks(receiver) == [0, 1]
        new_rank = _newly_activated_ranks(before_scale_up, receiver)[0]

        for i in range(5):
            s, r = _do_exchange(
                sender, receiver, 0, new_rank, f"burst2-{i}", sender_name, receiver_name
            )
            assert r["received"]["payload"] == f"burst2-{i}"

    @pytest.mark.parametrize("async_op", [False, True], ids=["sync_send", "async_send"])
    def test_send_after_target_rank_scale_down_and_up(
        self, cluster: Cluster, async_op: bool, track_group
    ):
        """Object send survives scaling when the destination rank is recreated."""
        sender_name = f"delayed_object_sender_{'async' if async_op else 'sync'}"
        receiver_name = f"delayed_object_receiver_{'async' if async_op else 'sync'}"
        sender = track_group(
            DeferredObjectSender.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0]),
                name=sender_name,
            )
        )
        receiver = track_group(
            DeferredObjectReceiver.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name=receiver_name,
            )
        )

        target_rank = 1
        warmup_recv = receiver.execute_on(target_rank).recv_delayed_payload(
            sender_name, 0
        )
        warmup_send = (
            sender.execute_on(0)
            .start_send_payload(receiver_name, target_rank, "warmup-object", False)
            .wait()[0]
        )
        warmup_result = warmup_recv.wait()[0]
        warmup_wait = sender.execute_on(0).wait_pending_send().wait()[0]
        assert warmup_send["started"] is True
        assert warmup_wait["completed"] is True
        assert warmup_result["received"]["payload"] == "warmup-object"

        send_result = (
            sender.execute_on(0)
            .start_send_payload(
                receiver_name, target_rank, "post-scale-object", async_op
            )
            .wait()[0]
        )
        assert send_result["started"] is True

        before_scale_up = [0]
        receiver.scale_down([target_rank])
        assert _active_ranks(receiver) == [0]

        receiver.scale_up(NodePlacementStrategy([0]))
        assert _active_ranks(receiver) == [0, 1]
        new_rank = _newly_activated_ranks(before_scale_up, receiver)[0]

        recv_result = (
            receiver.execute_on(new_rank).recv_delayed_payload(sender_name, 0).wait()[0]
        )
        send_result = sender.execute_on(0).wait_pending_send().wait()[0]

        assert send_result["completed"] is True
        assert recv_result["received"]["payload"] == "post-scale-object"
        assert recv_result["received"]["from_rank"] == 0

    @pytest.mark.parametrize(
        "async_op", [False, True], ids=["sync_send_tensor", "async_send_tensor"]
    )
    @pytest.mark.parametrize(
        ("on_cpu", "expected_is_cuda"),
        [(True, False), (False, True)],
        ids=["cpu", "gpu"],
    )
    def test_send_tensor_after_target_rank_scale_down_and_up(
        self,
        cluster: Cluster,
        async_op: bool,
        on_cpu: bool,
        expected_is_cuda: bool,
        track_group,
    ):
        """send_tensor survives scaling when the destination rank is recreated."""
        if not on_cpu and not torch.cuda.is_available():
            pytest.skip("CUDA is required for the GPU delayed send_tensor test.")

        sender_name = (
            f"delayed_send_tensor_sender_{'cpu' if on_cpu else 'gpu'}_"
            f"{'async' if async_op else 'sync'}"
        )
        receiver_name = (
            f"delayed_send_tensor_receiver_{'cpu' if on_cpu else 'gpu'}_"
            f"{'async' if async_op else 'sync'}"
        )
        sender = track_group(
            DeferredSendTensorSender.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0]),
                name=sender_name,
            )
        )
        receiver = track_group(
            DeferredSendTensorReceiver.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name=receiver_name,
            )
        )

        target_rank = 1
        warmup_recv = receiver.execute_on(target_rank).recv_delayed_send_tensor_payload(
            sender_name, 0, on_cpu
        )
        warmup_send = (
            sender.execute_on(0)
            .start_send_tensor_payload(receiver_name, target_rank, 21.0, on_cpu, False)
            .wait()[0]
        )
        warmup_result = warmup_recv.wait()[0]
        warmup_wait = sender.execute_on(0).wait_pending_send().wait()[0]
        assert warmup_send["started"] is True
        assert warmup_wait["completed"] is True
        assert warmup_result["values"] == [21.0, 22.0, 23.0]
        assert warmup_result["is_cuda"] is expected_is_cuda

        send_result = (
            sender.execute_on(0)
            .start_send_tensor_payload(
                receiver_name, target_rank, 51.0, on_cpu, async_op
            )
            .wait()[0]
        )
        assert send_result["started"] is True

        before_scale_up = [0]
        receiver.scale_down([target_rank])
        assert _active_ranks(receiver) == [0]

        receiver.scale_up(NodePlacementStrategy([0]))
        assert _active_ranks(receiver) == [0, 1]
        new_rank = _newly_activated_ranks(before_scale_up, receiver)[0]

        recv_result = (
            receiver.execute_on(new_rank)
            .recv_delayed_send_tensor_payload(sender_name, 0, on_cpu)
            .wait()[0]
        )
        send_result = sender.execute_on(0).wait_pending_send().wait()[0]

        assert send_result["completed"] is True
        assert recv_result["values"] == [51.0, 52.0, 53.0]
        assert recv_result["is_cuda"] is expected_is_cuda

    @pytest.mark.parametrize("async_op", [False, True], ids=["sync_recv", "async_recv"])
    def test_recv_object_after_target_rank_scale_down_and_up(
        self, cluster: Cluster, async_op: bool, track_group
    ):
        """Object recv survives scaling when the destination rank is recreated."""
        sender_name = f"delayed_recv_object_sender_{'async' if async_op else 'sync'}"
        receiver_name = (
            f"delayed_recv_object_receiver_{'async' if async_op else 'sync'}"
        )
        sender = track_group(
            DeferredObjectSender.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0]),
                name=sender_name,
            )
        )
        receiver = track_group(
            DeferredObjectReceiver.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name=receiver_name,
            )
        )

        target_rank = 1
        warmup_recv = receiver.execute_on(target_rank).recv_delayed_payload(
            sender_name, 0
        )
        sender.execute_on(0).start_send_payload(
            receiver_name, target_rank, "warmup-recv-object", False
        ).wait()
        warmup_result = warmup_recv.wait()[0]
        sender.execute_on(0).wait_pending_send().wait()
        assert warmup_result["received"]["payload"] == "warmup-recv-object"

        sender.execute_on(0).start_send_payload(
            receiver_name, target_rank, "post-scale-recv-object", True
        ).wait()

        before_scale_up = [0]
        receiver.scale_down([target_rank])
        assert _active_ranks(receiver) == [0]

        receiver.scale_up(NodePlacementStrategy([0]))
        assert _active_ranks(receiver) == [0, 1]
        new_rank = _newly_activated_ranks(before_scale_up, receiver)[0]

        recv_result = (
            receiver.execute_on(new_rank)
            .recv_delayed_payload(sender_name, 0, async_op=async_op)
            .wait()[0]
        )
        send_result = sender.execute_on(0).wait_pending_send().wait()[0]

        assert send_result["completed"] is True
        assert recv_result["received"]["payload"] == "post-scale-recv-object"
        assert recv_result["received"]["from_rank"] == 0

    @pytest.mark.parametrize(
        "async_op", [False, True], ids=["sync_recv_tensor", "async_recv_tensor"]
    )
    @pytest.mark.parametrize(
        ("on_cpu", "expected_is_cuda"),
        [(True, False), (False, True)],
        ids=["cpu", "gpu"],
    )
    def test_recv_tensor_after_target_rank_scale_down_and_up(
        self,
        cluster: Cluster,
        async_op: bool,
        on_cpu: bool,
        expected_is_cuda: bool,
        track_group,
    ):
        """recv_tensor survives scaling when the destination rank is recreated."""
        if not on_cpu and not torch.cuda.is_available():
            pytest.skip("CUDA is required for the GPU delayed recv_tensor test.")

        sender_name = (
            f"delayed_recv_tensor_sender_{'cpu' if on_cpu else 'gpu'}_"
            f"{'async' if async_op else 'sync'}"
        )
        receiver_name = (
            f"delayed_recv_tensor_receiver_{'cpu' if on_cpu else 'gpu'}_"
            f"{'async' if async_op else 'sync'}"
        )
        sender = track_group(
            DeferredSendTensorSender.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0]),
                name=sender_name,
            )
        )
        receiver = track_group(
            DeferredSendTensorReceiver.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name=receiver_name,
            )
        )

        target_rank = 1
        warmup_recv = receiver.execute_on(target_rank).recv_delayed_send_tensor_payload(
            sender_name, 0, on_cpu
        )
        sender.execute_on(0).start_send_tensor_payload(
            receiver_name, target_rank, 31.0, on_cpu, False
        ).wait()
        warmup_result = warmup_recv.wait()[0]
        sender.execute_on(0).wait_pending_send().wait()
        assert warmup_result["values"] == [31.0, 32.0, 33.0]
        assert warmup_result["is_cuda"] is expected_is_cuda

        sender.execute_on(0).start_send_tensor_payload(
            receiver_name, target_rank, 61.0, on_cpu, True
        ).wait()

        before_scale_up = [0]
        receiver.scale_down([target_rank])
        assert _active_ranks(receiver) == [0]

        receiver.scale_up(NodePlacementStrategy([0]))
        assert _active_ranks(receiver) == [0, 1]
        new_rank = _newly_activated_ranks(before_scale_up, receiver)[0]

        recv_result = (
            receiver.execute_on(new_rank)
            .recv_delayed_send_tensor_payload(sender_name, 0, on_cpu, async_op=async_op)
            .wait()[0]
        )
        send_result = sender.execute_on(0).wait_pending_send().wait()[0]

        assert send_result["completed"] is True
        assert recv_result["values"] == [61.0, 62.0, 63.0]
        assert recv_result["is_cuda"] is expected_is_cuda

    @pytest.mark.parametrize(
        ("on_cpu", "expected_is_cuda"),
        [(True, False), (False, True)],
        ids=["cpu", "gpu"],
    )
    def test_recv_after_target_rank_scale_down_and_up(
        self, cluster: Cluster, on_cpu: bool, expected_is_cuda: bool, track_group
    ):
        """Receive data after the destination rank is removed and recreated."""
        if not on_cpu and not torch.cuda.is_available():
            pytest.skip("CUDA is required for the GPU delayed-recv test.")

        sender_name = f"delayed_sender_{'cpu' if on_cpu else 'gpu'}"
        receiver_name = f"delayed_receiver_{'cpu' if on_cpu else 'gpu'}"
        sender = track_group(
            DeferredTensorSender.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0]),
                name=sender_name,
            )
        )
        receiver = track_group(
            DeferredTensorReceiver.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name=receiver_name,
            )
        )

        target_rank = 1
        warmup_recv = receiver.execute_on(target_rank).recv_delayed_tensor_payload(
            sender_name, 0
        )
        warmup_send = (
            sender.execute_on(0)
            .send_tensor_payload(receiver_name, target_rank, 11.0, on_cpu)
            .wait()[0]
        )
        warmup_result = warmup_recv.wait()[0]
        assert warmup_send["sent"] is True
        assert warmup_result["values"] == [11.0, 12.0, 13.0]
        assert warmup_result["is_cuda"] is expected_is_cuda

        send_result = (
            sender.execute_on(0)
            .start_async_tensor_send(receiver_name, target_rank, 41.0, on_cpu)
            .wait()[0]
        )
        assert send_result["started"] is True

        before_scale_up = [0]
        receiver.scale_down([target_rank])
        assert _active_ranks(receiver) == [0]

        receiver.scale_up(NodePlacementStrategy([0]))
        assert _active_ranks(receiver) == [0, 1]
        new_rank = _newly_activated_ranks(before_scale_up, receiver)[0]

        recv_result = (
            receiver.execute_on(new_rank)
            .recv_delayed_tensor_payload(sender_name, 0)
            .wait()[0]
        )
        send_result = sender.execute_on(0).wait_pending_send().wait()[0]

        assert send_result["completed"] is True
        assert recv_result["values"] == [41.0, 42.0, 43.0]
        assert recv_result["is_cuda"] is expected_is_cuda

    @pytest.mark.parametrize(
        "async_op", [False, True], ids=["sync_broadcast", "async_broadcast"]
    )
    def test_broadcast_after_target_rank_scale_down_and_up(
        self, cluster: Cluster, async_op: bool, track_group
    ):
        """Broadcast survives scaling when one target rank is recreated."""
        group_name = f"delayed_broadcast_{'async' if async_op else 'sync'}"
        group = track_group(
            DeferredBroadcastWorker.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0, 0]),
                name=group_name,
            )
        )

        target_rank = 2
        participant_ranks = [0, 1, target_rank]
        warmup_works = [
            group.execute_on(rank).run_broadcast_payload(
                "warmup-broadcast", participant_ranks
            )
            for rank in participant_ranks
        ]
        warmup_results = [work.wait()[0] for work in warmup_works]
        assert all(
            result["received"]["payload"] == "warmup-broadcast"
            for result in warmup_results
        )

        start_results = [
            group.execute_on(rank)
            .start_broadcast_payload(
                "post-scale-broadcast",
                participant_ranks,
                src_rank=0,
                async_op=async_op,
            )
            .wait()[0]
            for rank in [0, 1]
        ]
        assert all(result["started"] is True for result in start_results)

        before_scale_up = [0, 1]
        group.scale_down([target_rank])
        assert _active_ranks(group) == [0, 1]

        group.scale_up(NodePlacementStrategy([0]))
        assert _active_ranks(group) == [0, 1, 2]
        new_rank = _newly_activated_ranks(before_scale_up, group)[0]
        assert new_rank == target_rank

        join_result = (
            group.execute_on(new_rank)
            .start_broadcast_payload(
                "post-scale-broadcast",
                participant_ranks,
                src_rank=0,
                async_op=async_op,
            )
            .wait()[0]
        )
        assert join_result["started"] is True

        results = [
            group.execute_on(rank).wait_pending_broadcast().wait()[0]
            for rank in participant_ranks
        ]
        assert all(
            result["received"]["payload"] == "post-scale-broadcast"
            for result in results
        )
        assert all(result["received"]["from_rank"] == 0 for result in results)

    def test_stress_multiple_send_recv_after_target_rank_scale_down_and_up(
        self, cluster: Cluster, track_group
    ):
        """Multiple async send/recv calls survive delayed target recreation."""
        sender_name = "stress_delayed_object_sender"
        receiver_name = "stress_delayed_object_receiver"
        sender = track_group(
            DeferredObjectSender.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0]),
                name=sender_name,
            )
        )
        receiver = track_group(
            DeferredObjectReceiver.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name=receiver_name,
            )
        )

        target_rank = 1
        count = 8
        warmup_recv = receiver.execute_on(target_rank).recv_delayed_payload(
            sender_name, 0
        )
        sender.execute_on(0).start_send_payload(
            receiver_name, target_rank, "warmup-stress-object", False
        ).wait()
        assert warmup_recv.wait()[0]["received"]["payload"] == "warmup-stress-object"
        sender.execute_on(0).wait_pending_send().wait()
        warmup_recv.wait()

        start_result = (
            sender.execute_on(0)
            .start_async_send_payloads(
                receiver_name, target_rank, "stress-object", count
            )
            .wait()[0]
        )
        assert start_result["count"] == count

        before_scale_up = [0]
        receiver.scale_down([target_rank])
        assert _active_ranks(receiver) == [0]

        receiver.scale_up(NodePlacementStrategy([0]))
        assert _active_ranks(receiver) == [0, 1]
        new_rank = _newly_activated_ranks(before_scale_up, receiver)[0]

        recv_result = (
            receiver.execute_on(new_rank)
            .recv_delayed_payloads(sender_name, 0, count, async_op=True)
            .wait()[0]
        )
        sender_wait = sender.execute_on(0).wait_pending_send().wait()[0]

        assert sender_wait["completed"] is True
        assert [item["payload"] for item in recv_result["received"]] == [
            f"stress-object-{idx}" for idx in range(count)
        ]
        assert all(item["from_rank"] == 0 for item in recv_result["received"])

    def test_stress_multiple_send_tensor_recv_tensor_after_target_rank_scale_down_and_up(
        self, cluster: Cluster, track_group
    ):
        """Multiple async send_tensor/recv_tensor calls survive delayed recreation."""
        sender_name = "stress_delayed_send_tensor_sender"
        receiver_name = "stress_delayed_send_tensor_receiver"
        sender = track_group(
            DeferredSendTensorSender.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0]),
                name=sender_name,
            )
        )
        receiver = track_group(
            DeferredSendTensorReceiver.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name=receiver_name,
            )
        )

        target_rank = 1
        count = 6
        warmup_recv = receiver.execute_on(target_rank).recv_delayed_send_tensor_payload(
            sender_name, 0, True
        )
        sender.execute_on(0).start_send_tensor_payload(
            receiver_name, target_rank, 71.0, True, False
        ).wait()
        assert warmup_recv.wait()[0]["values"] == [71.0, 72.0, 73.0]
        sender.execute_on(0).wait_pending_send().wait()

        start_result = (
            sender.execute_on(0)
            .start_async_send_tensor_payloads(
                receiver_name, target_rank, 101.0, count, True
            )
            .wait()[0]
        )
        assert start_result["count"] == count

        before_scale_up = [0]
        receiver.scale_down([target_rank])
        assert _active_ranks(receiver) == [0]

        receiver.scale_up(NodePlacementStrategy([0]))
        assert _active_ranks(receiver) == [0, 1]
        new_rank = _newly_activated_ranks(before_scale_up, receiver)[0]

        recv_result = (
            receiver.execute_on(new_rank)
            .recv_delayed_send_tensor_payloads(
                sender_name, 0, True, count, async_op=True
            )
            .wait()[0]
        )
        sender_wait = sender.execute_on(0).wait_pending_send().wait()[0]

        assert sender_wait["completed"] is True
        assert recv_result["values"] == [
            [101.0 + idx * 10.0, 102.0 + idx * 10.0, 103.0 + idx * 10.0]
            for idx in range(count)
        ]
        assert recv_result["all_cuda"] is False


class TestWorkerGroupAutoRecoveryIntegration:
    """Integration tests for real-worker auto recovery behavior."""

    @staticmethod
    def _results_by_rank(results):
        return {result["rank"]: result for result in results}

    def test_auto_recovery_replays_failed_worker_with_real_workers(
        self, cluster: Cluster
    ):
        """A worker exiting on first run is relaunched and replayed."""
        with tempfile.TemporaryDirectory(prefix="rlinf-auto-recovery-it-") as temp_dir:
            marker_path = str(Path(temp_dir) / "rank0_failed_once.txt")
            worker_group = AutoRecoveryExitOnceWorker.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name="auto_recovery_real_workers_once",
                max_restarts=1,
                max_func_retries=1,
            )

            try:
                results = worker_group.run_once_then_recover(marker_path).wait()
                by_rank = self._results_by_rank(results)

                assert sorted(by_rank.keys()) == [0, 1]
                assert by_rank[0]["status"] == "recovered"
                assert by_rank[1]["status"] == "healthy"
                assert by_rank[0]["world_size"] == 2
                assert by_rank[1]["world_size"] == 2
                assert _active_ranks(worker_group) == [0, 1]
                assert os.path.exists(marker_path)
            finally:
                worker_group.shutdown()

    def test_auto_recovery_recovered_worker_handles_subsequent_calls(
        self, cluster: Cluster
    ):
        """Recovered workers remain usable for later function invocations."""
        with tempfile.TemporaryDirectory(prefix="rlinf-auto-recovery-it-") as temp_dir:
            marker_path = str(Path(temp_dir) / "rank0_failed_once.txt")
            worker_group = AutoRecoveryExitOnceWorker.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name="auto_recovery_real_workers_twice",
                max_restarts=1,
                max_func_retries=1,
            )

            try:
                first_results = self._results_by_rank(
                    worker_group.run_once_then_recover(marker_path).wait()
                )
                second_results = self._results_by_rank(
                    worker_group.run_once_then_recover(marker_path).wait()
                )

                assert first_results[0]["status"] == "recovered"
                assert second_results[0]["status"] == "recovered"
                assert first_results[1]["status"] == "healthy"
                assert second_results[1]["status"] == "healthy"
                assert first_results[0]["pid"] == second_results[0]["pid"]
                assert first_results[1]["pid"] == second_results[1]["pid"]
                assert _active_ranks(worker_group) == [0, 1]
            finally:
                worker_group.shutdown()

    def test_auto_recovery_raises_after_restart_budget_exhausted(
        self, cluster: Cluster
    ):
        """Repeated crashes raise once the per-rank restart budget is spent."""
        with tempfile.TemporaryDirectory(
            prefix="rlinf-auto-recovery-exhaust-"
        ) as temp_dir:
            worker_group = AutoRecoveryExitNTimesWorker.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name="auto_recovery_real_workers_exhaust",
                max_restarts=1,
                max_func_retries=1,
                failover=False,
            )

            try:
                with pytest.raises(WorkerGroupFuncExecutionError) as exc_info:
                    worker_group.fail_n_times_then_recover(
                        temp_dir, fail_count=2
                    ).wait()

                error = exc_info.value
                assert error.failed_ranks == [0]
                assert error.restart_counts[0] == 1
                assert error.func_retry_counts[0] == 1
                assert "failed after exhausting recovery budget" in str(error)
            finally:
                worker_group.shutdown()

    def test_auto_recovery_replays_later_inflight_call_on_recovered_rank(
        self, cluster: Cluster
    ):
        """Later inflight submissions replay on recovered failed ranks."""
        with tempfile.TemporaryDirectory(
            prefix="rlinf-auto-recovery-order-"
        ) as temp_dir:
            worker_group = AutoRecoveryOrderedWorker.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name="auto_recovery_real_workers_order",
                max_restarts=1,
                max_func_retries=1,
            )
            order_file = Path(temp_dir) / "order.log"

            try:
                first_result_holder: dict[str, list[dict[str, object]]] = {}

                def run_first_call():
                    first_result_holder["results"] = worker_group.fail_once_then_record(
                        temp_dir, "first", delay_s=0.2
                    ).wait()

                first_thread = threading.Thread(target=run_first_call, daemon=True)
                first_thread.start()
                time.sleep(0.05)

                second_results = worker_group.fail_once_then_record(
                    temp_dir, "second", delay_s=0.0
                ).wait()
                first_thread.join(timeout=5)

                assert "results" in first_result_holder
                assert {item["label"] for item in first_result_holder["results"]} == {
                    "first"
                }
                assert {item["label"] for item in second_results} == {"second"}

                order_lines = (
                    order_file.read_text(encoding="utf-8").strip().splitlines()
                )
                assert len(order_lines) == 4
                assert "first:rank0" in order_lines
                assert "first:rank1" in order_lines
                assert "second:rank0" in order_lines
                assert "second:rank1" in order_lines
            finally:
                worker_group.shutdown()

    @pytest.mark.parametrize(
        "group_world_size, fail_ranks, fail_count",
        [
            (4, [3], 2),
            (4, [2, 3], 1),
        ],
        ids=["single_fail_rank", "portion_fail_ranks"],
    )
    def test_auto_recovery_multi_function_partial_rank_failure(
        self, cluster: Cluster, group_world_size, fail_ranks, fail_count
    ):
        """Many different functions inflight at once, only a portion of ranks
        failing, all must recover (``bench_recovery.py`` multi-func scenario).

        Dispatches the distinct functions fire-and-forget so they share the
        recovery fan-out on the failing ranks; each call's every rank must
        succeed without starving any call.
        """
        func_names = list(MultiFuncPartialFailureWorker.FLAKY_FUNCS)
        with tempfile.TemporaryDirectory(prefix="rlinf-multifunc-it-") as temp_dir:
            worker_group = MultiFuncPartialFailureWorker.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0] * group_world_size),
                name="auto_recovery_multifunc",
                max_restarts=-1,
                max_func_retries=-1,
            )
            try:
                # Fire-and-forget: dispatch every function before awaiting any, so
                # multiple logical calls are concurrently inflight on the group.
                handles = [
                    getattr(worker_group, name)(temp_dir, fail_ranks, fail_count)
                    for name in func_names
                ]
                results_by_func = {
                    name: handle.wait()
                    for name, handle in zip(func_names, handles, strict=True)
                }

                for name in func_names:
                    by_rank = self._results_by_rank(results_by_func[name])
                    assert sorted(by_rank.keys()) == list(range(group_world_size))
                    for rank in range(group_world_size):
                        assert by_rank[rank]["func"] == name
                        if rank in fail_ranks:
                            assert by_rank[rank]["status"] == "recovered"
                            assert by_rank[rank]["failures_seen"] == fail_count
                        else:
                            assert by_rank[rank]["status"] == "healthy"
                            assert by_rank[rank]["failures_seen"] == 0

                assert _active_ranks(worker_group) == list(range(group_world_size))
            finally:
                worker_group.shutdown()


# ===========================================================================
# UNIT / MOCK TESTS (no Ray cluster needed)
# ===========================================================================


class TestWorkerGroupScaleUpRankAssignment:
    """Unit tests for scale-up rank selection."""

    def test_scale_up_reuses_dead_ranks_before_appending(self):
        group = EchoWorker.create_group()
        group._worker_group_name = "reuse_dead_ranks"
        group._workers = [group.WorkerRank(worker=mock.Mock(), rank=1)]

        worker_manager = mock.Mock()
        worker_manager.get_group_registered_ranks.return_value = [0, 1]

        with mock.patch(
            "rlinf.scheduler.manager.WorkerManager.get_proxy",
            return_value=worker_manager,
        ):
            assert group._resolve_scale_up_ranks(1) == [0]

    def test_scale_up_appends_when_no_dead_ranks_exist(self):
        group = EchoWorker.create_group()
        group._worker_group_name = "append_new_ranks"
        group._workers = [
            group.WorkerRank(worker=mock.Mock(), rank=0),
            group.WorkerRank(worker=mock.Mock(), rank=1),
        ]

        worker_manager = mock.Mock()
        worker_manager.get_group_registered_ranks.return_value = [0, 1]

        with mock.patch(
            "rlinf.scheduler.manager.WorkerManager.get_proxy",
            return_value=worker_manager,
        ):
            assert group._resolve_scale_up_ranks(2) == [2, 3]

    def test_wait_for_worker_manager_consistency_checks_actor_registration(self):
        group = EchoWorker.create_group()
        group._cluster = mock.Mock()
        group._worker_group_name = "wait_for_consistency"

        worker = mock.Mock()
        worker.get_actor_name.remote.return_value = "actor-0"
        group._workers = [group.WorkerRank(worker=worker, rank=0)]

        manager_info = mock.Mock(
            alive=True, actor_name="actor-0", unique_id="uid-0", generation=1
        )
        worker_manager = mock.Mock()
        worker_manager.get_group_ranks.return_value = [0]
        worker_manager.get_worker_info.return_value = manager_info

        with (
            mock.patch(
                "rlinf.scheduler.manager.WorkerManager.get_proxy",
                return_value=worker_manager,
            ),
            mock.patch(
                "rlinf.scheduler.worker.worker_group.ray.get", return_value=["actor-0"]
            ),
        ):
            group._wait_for_worker_up()

        worker_manager.get_group_ranks.assert_called_with("wait_for_consistency")
        worker_manager.get_worker_info.assert_called_with(
            WorkerAddress("wait_for_consistency", 0)
        )

    def test_sync_worker_state_prunes_dead_workers(self):
        group = EchoWorker.create_group()
        group._cluster = mock.Mock()
        group._worker_group_name = "sync_dead_workers"
        group._workers = [
            group.WorkerRank(worker=mock.Mock(), rank=0),
            group.WorkerRank(worker=mock.Mock(), rank=1),
        ]
        group._scale_down_impl = mock.Mock()

        alive_info = mock.Mock(alive=True)
        dead_info = mock.Mock(alive=False)
        worker_manager = mock.Mock()
        worker_manager.get_group_ranks.return_value = [0]
        worker_manager.get_worker_info.side_effect = [alive_info, dead_info]

        with mock.patch(
            "rlinf.scheduler.manager.WorkerManager.get_proxy",
            return_value=worker_manager,
        ):
            assert group.sync_worker_state() == [1]

        group._scale_down_impl.assert_called_once_with([1], force=False)

    def test_sync_worker_state_ignores_missing_worker_info(self):
        group = EchoWorker.create_group()
        group._cluster = mock.Mock()
        group._worker_group_name = "sync_missing_worker_info"
        group._workers = [group.WorkerRank(worker=mock.Mock(), rank=0)]
        group._scale_down_impl = mock.Mock()

        worker_manager = mock.Mock()
        worker_manager.get_group_ranks.return_value = []
        worker_manager.get_worker_info.return_value = None

        with mock.patch(
            "rlinf.scheduler.manager.WorkerManager.get_proxy",
            return_value=worker_manager,
        ):
            assert group.sync_worker_state() == []

        group._scale_down_impl.assert_not_called()

    def test_scale_down_ignores_rank_removed_during_sync(self):
        group = EchoWorker.create_group()
        group._cluster = mock.Mock()
        group._worker_group_name = "scale_down_after_sync"
        group._workers = [group.WorkerRank(worker=mock.Mock(), rank=1)]
        group._scale_down_impl = mock.Mock()

        def fake_sync(force: bool = False):
            group._workers = []
            return [1]

        group.sync_worker_state = fake_sync

        assert group.scale_down([1]) is group
        group._scale_down_impl.assert_not_called()


class TestWorkerGroupAutoRecovery:
    """Unit tests for function-level worker auto recovery."""

    @staticmethod
    def _make_group() -> EchoWorker:
        group = EchoWorker.create_group()
        group._worker_group_name = "auto_recovery_group"
        group._membership_lock = threading.RLock()
        group._lifecycle_lock = threading.RLock()
        group._inflight_results_lock = threading.RLock()
        group._inflight_results = {}
        group._recovery_state_lock = threading.Lock()
        group._active_recovery_ranks = set()
        group._is_owner = True
        healthy_worker = mock.Mock()
        failed_worker = mock.Mock()
        group._workers = [
            group.WorkerRank(worker=failed_worker, rank=0),
            group.WorkerRank(worker=healthy_worker, rank=1),
        ]
        return group

    def test_auto_recovery_replays_failed_rank_before_wait(self):
        group = self._make_group()
        failed_ref = object()
        healthy_ref = object()
        replay_ref = object()
        recovered_worker = mock.Mock()
        recovered_worker.do_work.remote.return_value = replay_ref
        recovery_calls: list[list[int]] = []

        def scale_down_if_active(
            ranks, force=False, expected_workers=None, clear_auto_recovery=True
        ):
            group._workers = [
                worker for worker in group._workers if worker.rank not in ranks
            ]
            return list(ranks)

        def recover_failed_workers(ranks):
            recovery_calls.append(list(ranks))
            group._workers = [
                group.WorkerRank(worker=recovered_worker, rank=0),
                group.WorkerRank(worker=group._workers[0].worker, rank=1),
            ]
            return [0]

        with (
            mock.patch.object(Worker, "logger", mock.Mock()),
            mock.patch.object(
                group,
                "_scale_down_if_active",
                side_effect=scale_down_if_active,
            ) as scale_down_mock,
            mock.patch.object(
                group,
                "_recover_failed_workers",
                side_effect=recover_failed_workers,
            ) as recover_mock,
            mock.patch(
                "rlinf.scheduler.worker.worker_group.ray.wait",
                side_effect=[
                    ([failed_ref], []),
                    ([healthy_ref], []),
                    ([replay_ref], []),
                ],
            ),
            mock.patch(
                "rlinf.scheduler.worker.worker_group.ray.get",
                side_effect=lambda ref: (
                    {
                        healthy_ref: "ok-rank-1",
                        replay_ref: "recovered-rank-0",
                    }[ref]
                    if ref is not failed_ref
                    else (_ for _ in ()).throw(RuntimeError("worker 0 died"))
                ),
            ),
        ):
            result = WorkerGroupFuncResult(
                group,
                {0: failed_ref, 1: healthy_ref},
                "do_work",
                "EchoWorker",
                [0, 1],
                ("payload",),
                {},
                1,
                1,
            )
            assert result.wait() == ["recovered-rank-0", "ok-rank-1"]

        scale_down_mock.assert_called_once_with(
            [0], force=True, clear_auto_recovery=False
        )
        recover_mock.assert_called_once_with([0])
        assert recovery_calls == [[0]]

    def test_auto_recovery_raises_when_recovery_budget_is_zero(self):
        group = self._make_group()
        failed_ref = object()
        healthy_ref = object()

        with (
            mock.patch.object(Worker, "logger", mock.Mock()),
            mock.patch(
                "rlinf.scheduler.worker.worker_group.ray.wait",
                side_effect=[
                    ([failed_ref], []),
                    ([healthy_ref], []),
                ],
            ),
            mock.patch(
                "rlinf.scheduler.worker.worker_group.ray.get",
                side_effect=lambda ref: (
                    {"healthy": "ok-rank-1"}["healthy"]
                    if ref is healthy_ref
                    else (_ for _ in ()).throw(RuntimeError("worker 0 died"))
                ),
            ),
            mock.patch.object(
                WorkerGroupFuncResult, "_handle_unrecoverable_failure"
            ) as failover_mock,
        ):
            result = WorkerGroupFuncResult(
                group,
                {0: failed_ref, 1: healthy_ref},
                "do_work",
                "EchoWorker",
                [0, 1],
                ("payload",),
                {},
                0,
                0,
            )
            with pytest.raises(WorkerGroupFuncExecutionError) as exc_info:
                result.wait()
            assert exc_info.value.failed_ranks == [0]
            assert exc_info.value.restart_counts[0] == 0
            assert exc_info.value.func_retry_counts[0] == 0
            assert result.done() is True
            failover_mock.assert_called_once()

    def test_launch_allows_unlimited_recovery_budgets(self):
        group = EchoWorker.create_group()
        cluster = mock.Mock(num_accelerators=0)
        ready_result = mock.Mock()

        def attach_ready():
            group._is_ready = mock.Mock(return_value=ready_result)

        with (
            mock.patch.object(group, "_create_workers"),
            mock.patch.object(group, "_attach_cls_func", side_effect=attach_ready),
            mock.patch.object(group, "_wait_for_worker_up"),
        ):
            group.launch(cluster=cluster, max_restarts=-1, max_func_retries=-1)

        assert group._max_restarts == -1
        assert group._max_func_retries == -1
        ready_result.wait.assert_called_once_with()

    def test_launch_rejects_recovery_budgets_below_negative_one(self):
        group = EchoWorker.create_group()
        cluster = mock.Mock(num_accelerators=0)

        with pytest.raises(ValueError, match="max_restarts"):
            group.launch(cluster=cluster, max_restarts=-2)

        with pytest.raises(ValueError, match="max_func_retries"):
            group.launch(cluster=cluster, max_func_retries=-2)

    def test_scale_down_if_active_holds_membership_lock(self):
        group = self._make_group()
        entered_scale_down_impl = threading.Event()
        release_scale_down_impl = threading.Event()
        concurrent_mutation_done = threading.Event()
        result_holder: dict[str, list[int]] = {}

        def slow_scale_down_impl(ranks, force=False, clear_auto_recovery=True):
            entered_scale_down_impl.set()
            release_scale_down_impl.wait(timeout=2)
            group._workers = [
                worker for worker in group._workers if worker.rank not in set(ranks)
            ]

        def run_scale_down_if_active():
            result_holder["removed"] = group._scale_down_if_active([0])

        def concurrent_remove():
            entered_scale_down_impl.wait(timeout=1)
            with group._lifecycle_lock:
                with group._membership_lock:
                    group._workers = [
                        worker for worker in group._workers if worker.rank != 0
                    ]
                concurrent_mutation_done.set()

        with mock.patch.object(
            group, "_scale_down_impl", side_effect=slow_scale_down_impl
        ):
            scale_down_thread = threading.Thread(
                target=run_scale_down_if_active, daemon=True
            )
            remover_thread = threading.Thread(target=concurrent_remove, daemon=True)
            scale_down_thread.start()
            remover_thread.start()

            entered_scale_down_impl.wait(timeout=1)
            assert entered_scale_down_impl.is_set()
            time.sleep(0.05)
            assert not concurrent_mutation_done.is_set()

            release_scale_down_impl.set()
            scale_down_thread.join(timeout=1)
            remover_thread.join(timeout=1)

        assert result_holder["removed"] == [0]
        assert concurrent_mutation_done.is_set()

    def test_auto_recovery_does_not_scale_down_rank_removed_by_other_thread(self):
        group = self._make_group()
        failed_ref = object()
        healthy_ref = object()
        replay_ref = object()
        recovered_worker = mock.Mock()
        recovered_worker.do_work.remote.return_value = replay_ref

        def recover_failed_workers(ranks):
            group._workers = [
                group.WorkerRank(worker=recovered_worker, rank=0),
                group.WorkerRank(worker=group._workers[0].worker, rank=1),
            ]
            return [0]

        def fake_active_ranks():
            return [1]

        with (
            mock.patch.object(Worker, "logger", mock.Mock()),
            mock.patch.object(group, "_active_ranks", side_effect=fake_active_ranks),
            mock.patch.object(group, "_scale_down_impl") as scale_down_impl_mock,
            mock.patch.object(
                group,
                "_recover_failed_workers",
                side_effect=recover_failed_workers,
            ),
            mock.patch(
                "rlinf.scheduler.worker.worker_group.ray.wait",
                side_effect=[
                    ([failed_ref], []),
                    ([healthy_ref], []),
                    ([replay_ref], []),
                ],
            ),
            mock.patch(
                "rlinf.scheduler.worker.worker_group.ray.get",
                side_effect=lambda ref: (
                    {
                        healthy_ref: "ok-rank-1",
                        replay_ref: "recovered-rank-0",
                    }[ref]
                    if ref is not failed_ref
                    else (_ for _ in ()).throw(RuntimeError("worker 0 died"))
                ),
            ),
        ):
            result = WorkerGroupFuncResult(
                group,
                {0: failed_ref, 1: healthy_ref},
                "do_work",
                "EchoWorker",
                [0, 1],
                ("payload",),
                {},
                1,
                1,
            )
            assert result.wait() == ["recovered-rank-0", "ok-rank-1"]

        scale_down_impl_mock.assert_not_called()

    def test_auto_recovery_skips_dead_original_node(self):
        group = self._make_group()
        group._cluster = mock.Mock()
        group._placements_by_rank = {
            0: mock.Mock(rank=0, cluster_node_rank=3),
        }
        group._workers = [group.WorkerRank(worker=mock.Mock(), rank=1)]
        group._cluster.get_node_info.return_value = mock.Mock(alive=False)

        with mock.patch.object(Worker, "logger", mock.Mock()):
            recovered_ranks = group._recover_failed_workers([0])

        assert recovered_ranks == []
        group._cluster.get_node_info.assert_called_once_with(3)

    def test_auto_recovery_handles_launch_failure_gracefully(self):
        group = self._make_group()
        group._cluster = mock.Mock()
        group._placements_by_rank = {
            0: mock.Mock(rank=0, cluster_node_rank=3),
        }
        group._workers = [group.WorkerRank(worker=mock.Mock(), rank=1)]
        group._cluster.get_node_info.return_value = mock.Mock(alive=True)

        with (
            mock.patch.object(Worker, "logger", mock.Mock()),
            mock.patch.object(
                group,
                "_create_workers_from_placements",
                side_effect=RuntimeError("node vanished"),
            ) as launch_mock,
        ):
            recovered_ranks = group._recover_failed_workers([0])

        assert recovered_ranks == []
        launch_mock.assert_called_once()

    def test_auto_recovery_raises_after_restart_budget_exhausted(self):
        group = self._make_group()
        failed_ref = object()
        healthy_ref = object()

        def scale_down_if_active(
            ranks, force=False, expected_workers=None, clear_auto_recovery=True
        ):
            group._workers = [
                worker for worker in group._workers if worker.rank not in ranks
            ]
            return list(ranks)

        with (
            mock.patch.object(Worker, "logger", mock.Mock()),
            mock.patch.object(
                group,
                "_scale_down_if_active",
                side_effect=scale_down_if_active,
            ),
            mock.patch.object(
                group,
                "_recover_failed_workers",
                return_value=[],
            ) as recover_mock,
            mock.patch(
                "rlinf.scheduler.worker.worker_group.ray.wait",
                side_effect=[
                    ([failed_ref], []),
                    ([healthy_ref], []),
                ],
            ),
            mock.patch(
                "rlinf.scheduler.worker.worker_group.ray.get",
                side_effect=lambda ref: (
                    {"healthy": "ok-rank-1"}["healthy"]
                    if ref is healthy_ref
                    else (_ for _ in ()).throw(RuntimeError("worker 0 died"))
                ),
            ),
            mock.patch.object(
                WorkerGroupFuncResult, "_handle_unrecoverable_failure"
            ) as failover_mock,
        ):
            result = WorkerGroupFuncResult(
                group,
                {0: failed_ref, 1: healthy_ref},
                "do_work",
                "EchoWorker",
                [0, 1],
                ("payload",),
                {},
                1,
                1,
            )
            with pytest.raises(WorkerGroupFuncExecutionError) as exc_info:
                result.wait()

        assert exc_info.value.failed_ranks == [0]
        assert exc_info.value.restart_counts[0] == 1
        assert exc_info.value.func_retry_counts[0] == 0
        recover_mock.assert_called_once_with([0])
        failover_mock.assert_called_once()

    def test_auto_recovery_raises_after_func_retry_budget_exhausted(self):
        group = self._make_group()
        failed_ref = object()
        healthy_ref = object()
        replay_ref = object()
        recovered_worker = mock.Mock()
        recovered_worker.do_work.remote.return_value = replay_ref

        def scale_down_if_active(
            ranks, force=False, expected_workers=None, clear_auto_recovery=True
        ):
            group._workers = [
                worker for worker in group._workers if worker.rank not in ranks
            ]
            return list(ranks)

        def recover_failed_workers(ranks):
            group._workers = [
                group.WorkerRank(worker=recovered_worker, rank=0),
                group.WorkerRank(worker=group._workers[0].worker, rank=1),
            ]
            return [0]

        with (
            mock.patch.object(Worker, "logger", mock.Mock()),
            mock.patch.object(
                group,
                "_scale_down_if_active",
                side_effect=scale_down_if_active,
            ),
            mock.patch.object(
                group,
                "_recover_failed_workers",
                side_effect=recover_failed_workers,
            ) as recover_mock,
            mock.patch(
                "rlinf.scheduler.worker.worker_group.ray.wait",
                side_effect=[
                    ([failed_ref], []),
                    ([healthy_ref], []),
                    ([replay_ref], []),
                ],
            ),
            mock.patch(
                "rlinf.scheduler.worker.worker_group.ray.get",
                side_effect=lambda ref: (
                    {"healthy": "ok-rank-1"}["healthy"]
                    if ref is healthy_ref
                    else (_ for _ in ()).throw(RuntimeError("worker 0 died again"))
                ),
            ),
            mock.patch.object(
                WorkerGroupFuncResult, "_handle_unrecoverable_failure"
            ) as failover_mock,
        ):
            result = WorkerGroupFuncResult(
                group,
                {0: failed_ref, 1: healthy_ref},
                "do_work",
                "EchoWorker",
                [0, 1],
                ("payload",),
                {},
                1,
                1,
            )
            with pytest.raises(WorkerGroupFuncExecutionError) as exc_info:
                result.wait()

        assert exc_info.value.failed_ranks == [0]
        assert exc_info.value.restart_counts[0] == 1
        assert exc_info.value.func_retry_counts[0] == 1
        recover_mock.assert_called_once_with([0])
        failover_mock.assert_called_once()

    def test_auto_recovery_unlimited_budget_recovers_after_multiple_failures(self):
        group = self._make_group()
        failed_ref = object()
        healthy_ref = object()
        replay_ref_one = object()
        replay_ref_two = object()
        recovered_worker = mock.Mock()
        recovered_worker.do_work.remote.side_effect = [replay_ref_one, replay_ref_two]
        recovery_calls: list[list[int]] = []

        def scale_down_if_active(
            ranks, force=False, expected_workers=None, clear_auto_recovery=True
        ):
            group._workers = [
                worker for worker in group._workers if worker.rank not in ranks
            ]
            return list(ranks)

        def recover_failed_workers(ranks):
            recovery_calls.append(list(ranks))
            group._workers = [
                group.WorkerRank(worker=recovered_worker, rank=0),
                group.WorkerRank(worker=group._workers[0].worker, rank=1),
            ]
            return [0]

        with (
            mock.patch.object(Worker, "logger", mock.Mock()),
            mock.patch.object(
                group,
                "_scale_down_if_active",
                side_effect=scale_down_if_active,
            ),
            mock.patch.object(
                group,
                "_recover_failed_workers",
                side_effect=recover_failed_workers,
            ) as recover_mock,
            mock.patch(
                "rlinf.scheduler.worker.worker_group.ray.wait",
                side_effect=[
                    ([failed_ref], []),
                    ([healthy_ref], []),
                    ([replay_ref_one], []),
                    ([replay_ref_two], []),
                ],
            ),
            mock.patch(
                "rlinf.scheduler.worker.worker_group.ray.get",
                side_effect=lambda ref: (
                    {
                        healthy_ref: "ok-rank-1",
                        replay_ref_two: "recovered-rank-0",
                    }[ref]
                    if ref not in {failed_ref, replay_ref_one}
                    else (_ for _ in ()).throw(RuntimeError("worker 0 died again"))
                ),
            ),
        ):
            result = WorkerGroupFuncResult(
                group,
                {0: failed_ref, 1: healthy_ref},
                "do_work",
                "EchoWorker",
                [0, 1],
                ("payload",),
                {},
                -1,
                -1,
            )
            assert result.wait() == ["recovered-rank-0", "ok-rank-1"]

        assert recover_mock.call_count == 2
        assert recovery_calls == [[0], [0]]

    def test_worker_group_tracks_inflight_results_until_completion(self):
        group = self._make_group()
        worker = mock.Mock()
        first_ref = object()
        second_ref = object()
        worker.do_work.remote.side_effect = [first_ref, second_ref]
        group._workers = [group.WorkerRank(worker=worker, rank=0)]
        gates = {
            first_ref: threading.Event(),
            second_ref: threading.Event(),
        }

        def fake_get(ref):
            assert gates[ref].wait(timeout=5.0), "Expected test gate to be released"
            return "ok"

        with (
            mock.patch.object(Worker, "logger", mock.Mock()),
            mock.patch(
                "rlinf.scheduler.worker.worker_group.ray.wait",
                side_effect=lambda refs, **_kwargs: (refs[:1], refs[1:]),
            ),
            mock.patch(
                "rlinf.scheduler.worker.worker_group.ray.get",
                side_effect=fake_get,
            ),
        ):
            first_call = WorkerGroupFunc(group, "do_work")("payload-1")
            second_call = WorkerGroupFunc(group, "do_work")("payload-2")

            try:
                assert first_call.call_id in group._inflight_results
                assert second_call.call_id in group._inflight_results

                gates[first_ref].set()
                first_call.wait()
                assert first_call.call_id not in group._inflight_results
                assert second_call.call_id in group._inflight_results

                gates[second_ref].set()
                second_call.wait()
                assert second_call.call_id not in group._inflight_results
            finally:
                for gate in gates.values():
                    gate.set()

    def test_inflight_results_share_recovery_for_failed_rank(self):
        group = self._make_group()
        replay_ref_one = object()
        replay_ref_two = object()
        recovered_worker = mock.Mock()
        recovered_worker.do_work.remote.side_effect = [replay_ref_one, replay_ref_two]
        result_one = mock.Mock()
        result_one._still_needs_recovery.return_value = True
        result_one._can_attempt_recovery.return_value = True
        result_one._begin_recovery_attempt = mock.Mock()
        result_one._schedule_replay_on_recovered_ranks = mock.Mock()
        result_one._mark_ranks_terminal_if_exhausted = mock.Mock()
        result_two = mock.Mock()
        result_two._still_needs_recovery.return_value = True
        result_two._can_attempt_recovery.return_value = True
        result_two._begin_recovery_attempt = mock.Mock()
        result_two._schedule_replay_on_recovered_ranks = mock.Mock()
        result_two._mark_ranks_terminal_if_exhausted = mock.Mock()
        group._inflight_results = {
            "call-1": result_one,
            "call-2": result_two,
        }
        group._workers = []

        with mock.patch.object(
            group, "_recover_failed_workers", return_value=[0]
        ) as recover_mock:
            recovered = group._recover_inflight_ranks([0])

        assert recovered is True
        assert recover_mock.call_count <= 1
        result_one._begin_recovery_attempt.assert_called_once_with(
            [0], charge_restart=True
        )
        result_two._begin_recovery_attempt.assert_called_once_with(
            [0], charge_restart=True
        )
        result_one._schedule_replay_on_recovered_ranks.assert_called_once_with([0])
        result_two._schedule_replay_on_recovered_ranks.assert_called_once_with([0])
        result_one._mark_ranks_terminal_if_exhausted.assert_called_once_with([0])
        result_two._mark_ranks_terminal_if_exhausted.assert_called_once_with([0])

    def test_recovery_not_skipped_when_another_call_already_has_decision(self):
        """A call that failed a rank *after* another call already holds a replay
        decision for it must still be recovered.

        Regression for the fan-out starvation bug: ``_recover_inflight_ranks``
        used to skip a rank entirely if *any* inflight call already had a replay
        or terminal decision for it, which permanently starved a call that failed
        the same rank later (e.g. ``interact`` failing a rank that ``init_worker``
        had already queued a replay for).
        """
        group = self._make_group()
        replay_ref = object()
        recovered_worker = mock.Mock()
        recovered_worker.do_work.remote.return_value = replay_ref

        # call-1 already holds an un-consumed decision for rank 0: it no longer
        # "needs" recovery, but it must not suppress recovery for other calls.
        served = mock.Mock()
        served._still_needs_recovery.return_value = False
        served._can_attempt_recovery.return_value = True
        served._begin_recovery_attempt = mock.Mock()
        served._schedule_replay_on_recovered_ranks = mock.Mock()
        served._mark_ranks_terminal_if_exhausted = mock.Mock()

        # call-2 failed rank 0 later and still needs it recovered.
        needs = mock.Mock()
        needs._still_needs_recovery.return_value = True
        needs._can_attempt_recovery.return_value = True
        needs._begin_recovery_attempt = mock.Mock()
        needs._schedule_replay_on_recovered_ranks = mock.Mock()
        needs._mark_ranks_terminal_if_exhausted = mock.Mock()

        group._inflight_results = {"call-1": served, "call-2": needs}
        group._workers = [group.WorkerRank(worker=recovered_worker, rank=0)]

        with mock.patch.object(
            group, "_recover_failed_workers", return_value=[0]
        ) as recover_mock:
            recovered = group._recover_inflight_ranks([0])

        # Recovery proceeds to relaunch (it did not early-return), and the
        # later-failing call gets its own replay scheduled.
        assert recovered is True
        recover_mock.assert_called_once_with([0])
        needs._schedule_replay_on_recovered_ranks.assert_called_once_with([0])

    def test_begin_and_schedule_idempotent_for_already_queued_rank(self):
        """Fan-out reaches every inflight call, so a call that already has an
        un-consumed replay queued for a rank must not re-spend budget, overwrite
        the queued ref, or dispatch a duplicate when reached again."""
        from rlinf.scheduler.worker.worker_group import WorkerGroup

        wg = WorkerGroup(Worker, (), {})
        wg._worker_group_name = "idempotent_queue_grp"
        res = make_idle_func_result(
            wg,
            {0: "init-0"},
            "step",
            "Worker",
            [0],
            max_restarts=-1,
            max_func_retries=-1,
        )
        existing_ref = object()
        res._failed_ranks.add(0)
        res._pending_replay_refs[0] = existing_ref
        res._restart_counts[0] = 1
        res._func_retry_counts[0] = 1
        dispatched: list[list[int]] = []
        res._schedule_on_ranks = lambda ranks: (dispatched.append(list(ranks)) or {})

        res._begin_recovery_attempt([0])
        res._schedule_replay_on_recovered_ranks([0])
        assert dispatched == []
        assert res._pending_replay_refs[0] is existing_ref
        assert res._restart_counts[0] == 1
        assert res._func_retry_counts[0] == 1
        assert res._still_needs_recovery(0) is False

    def test_mark_terminal_keeps_recoverable_rank_owed(self):
        """A rank a cycle could not recover but still has budget must stay owed."""
        from rlinf.scheduler.worker.worker_group import WorkerGroup

        wg = WorkerGroup(Worker, (), {})
        wg._worker_group_name = "keep_owed_grp"
        recoverable = make_idle_func_result(
            wg, {}, "step", "Worker", [0], max_restarts=-1, max_func_retries=-1
        )
        recoverable._mark_ranks_terminal_if_exhausted([0])
        assert 0 in recoverable._ranks_waiting_for_replay
        assert 0 not in recoverable._terminal_ranks

        exhausted = make_idle_func_result(
            wg, {}, "step", "Worker", [0], max_restarts=1, max_func_retries=1
        )
        exhausted._restart_counts[0] = 1
        exhausted._mark_ranks_terminal_if_exhausted([0])
        assert 0 not in exhausted._ranks_waiting_for_replay
        assert 0 in exhausted._terminal_ranks


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("max_restarts", "max_func_retries"),
    [(0, 0), (0, 1), (1, 0), (1, 1), (2, 1), (1, 3), (-1, -1)],
)
def test_call_recovery_state_machine(max_restarts: int, max_func_retries: int) -> None:
    """Hypothesis stateful model verifying WorkerGroupFuncResult recovery invariants."""
    from hypothesis import HealthCheck, settings
    from hypothesis import strategies as st
    from hypothesis.stateful import (
        RuleBasedStateMachine,
        invariant,
        rule,
        run_state_machine_as_test,
    )

    from rlinf.scheduler.worker.worker_group import WorkerGroup

    ranks_all = (0, 1, 2)

    class _CallRecoveryMachine(RuleBasedStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.wg = WorkerGroup(Worker, (), {})
            self.wg._worker_group_name = "recovery_state_machine"
            self.res = make_idle_func_result(
                self.wg,
                {0: "init-0", 1: "init-1"},  # rank 2 starts missing/waiting
                "step",
                "Worker",
                list(ranks_all),
                max_restarts=max_restarts,
                max_func_retries=max_func_retries,
            )
            self.unresolved: set[int] = {2} if self.res._recovery_enabled() else set()
            self.executing: set[int] = {0, 1}
            self.ref_seq: int = 0
            self.ever_resolved: set[int] = set()
            self.ever_terminal: set[int] = set()
            self.ever_cancelled: set[int] = set()

        @rule(rank=st.sampled_from(ranks_all), group_shut_down=st.booleans())
        def fail_executing_rank(self, rank: int, group_shut_down: bool) -> None:
            if rank not in self.executing:
                return
            self.executing.remove(rank)
            with self.res._state_lock:
                if self.res._recovery_enabled():
                    if (
                        rank in self.res._pending_replay_refs
                        or rank in self.res._terminal_ranks
                    ):
                        return
                    if rank in self.res._cancelled_ranks or group_shut_down:
                        self.res._terminal_ranks.add(rank)
                        self.ever_terminal.add(rank)
                    else:
                        self.res._failed_ranks.add(rank)
                        self.unresolved.add(rank)
                else:
                    self.res._failed_ranks.add(rank)
                    self.res._terminal_ranks.add(rank)
                    self.ever_terminal.add(rank)

        @rule(rank=st.sampled_from(ranks_all))
        def resolve_executing_rank(self, rank: int) -> None:
            if rank not in self.executing:
                return
            self.executing.remove(rank)
            with self.res._state_lock:
                self.res._resolved_ranks.add(rank)
                self.res._failed_ranks.discard(rank)
            self.ever_resolved.add(rank)

        @rule(
            ranks=st.lists(
                st.sampled_from(ranks_all), min_size=1, max_size=3, unique=True
            ),
            charge_restart=st.booleans(),
        )
        def begin_recovery(self, ranks: list[int], charge_restart: bool) -> None:
            prev_restarts = dict(self.res._restart_counts)
            prev_refs = dict(self.res._pending_replay_refs)
            self.res._begin_recovery_attempt(ranks, charge_restart=charge_restart)
            if not charge_restart:
                assert self.res._restart_counts == prev_restarts
            for r in ranks:
                if self.res._restart_counts[r] > prev_restarts[r]:
                    assert self.res._restart_counts[r] == prev_restarts[r] + 1
                    assert r not in prev_refs
                    assert r not in self.ever_resolved
                    assert r not in self.ever_terminal
                    assert r not in self.ever_cancelled

        @rule(
            ranks=st.lists(
                st.sampled_from(ranks_all), min_size=1, max_size=3, unique=True
            ),
            cancel_mid_schedule=st.booleans(),
            drop_second=st.booleans(),
        )
        def claim_and_commit_replays(
            self,
            ranks: list[int],
            cancel_mid_schedule: bool,
            drop_second: bool,
        ) -> None:
            prev_retries = dict(self.res._func_retry_counts)
            prev_terminal = set(self.res._terminal_ranks)

            def _sched(claimed: list[int]) -> dict[int, str]:
                assert len(claimed) == len(set(claimed))
                for r in claimed:
                    assert r not in self.res._ranks_waiting_for_replay
                    assert r not in self.res._pending_replay_refs
                if cancel_mid_schedule and claimed:
                    self.res._mark_ranks_terminal_forced([claimed[0]])
                    self.ever_cancelled.add(claimed[0])
                replay_refs: dict[int, str] = {}
                for idx, r in enumerate(claimed):
                    if drop_second and idx == 1:
                        continue
                    self.ref_seq += 1
                    replay_refs[r] = f"ref-{self.ref_seq}"
                return replay_refs

            self.res._schedule_on_ranks = _sched
            self.res._schedule_replay_on_recovered_ranks(ranks)
            self.ever_terminal.update(self.res._terminal_ranks - prev_terminal)
            for r in ranks:
                if self.res._func_retry_counts[r] > prev_retries[r]:
                    assert self.res._func_retry_counts[r] == prev_retries[r] + 1
                    assert r not in self.ever_cancelled
                    assert r not in self.ever_resolved
                    assert r not in self.ever_terminal
                    assert r in self.res._pending_replay_refs

        @rule()
        def consume_decisions(self) -> None:
            if not self.unresolved:
                return
            with self.res._state_lock:
                refs = {
                    r: self.res._pending_replay_refs.pop(r)
                    for r in sorted(self.unresolved)
                    if r in self.res._pending_replay_refs
                }
                term = [
                    r for r in sorted(self.unresolved) if r in self.res._terminal_ranks
                ]
            for r in term:
                self.unresolved.discard(r)
                self.ever_terminal.add(r)
            for r in refs:
                self.unresolved.discard(r)
                self.executing.add(r)

        @rule(
            ranks=st.lists(
                st.sampled_from(ranks_all), min_size=1, max_size=3, unique=True
            )
        )
        def mark_exhausted(self, ranks: list[int]) -> None:
            prev_terminal = set(self.res._terminal_ranks)
            self.res._mark_ranks_terminal_if_exhausted(ranks)
            newly = self.res._terminal_ranks - prev_terminal
            for r in newly:
                assert r not in self.executing
                assert r not in self.ever_resolved
                assert not self.res._can_attempt_recovery(r)
            self.ever_terminal.update(newly)

        @rule(
            ranks=st.lists(
                st.sampled_from(ranks_all), min_size=1, max_size=3, unique=True
            )
        )
        def force_cancel(self, ranks: list[int]) -> None:
            prev_terminal = set(self.res._terminal_ranks)
            self.res._mark_ranks_terminal_forced(ranks)
            for r in ranks:
                if r not in self.ever_resolved:
                    self.ever_cancelled.add(r)
            self.ever_terminal.update(self.res._terminal_ranks - prev_terminal)

        @invariant()
        def check_recovery_invariants(self) -> None:
            s = self.res
            # 1. Resolved and terminal are strictly disjoint and monotonic.
            assert not (s._resolved_ranks & s._terminal_ranks)
            assert self.ever_resolved == s._resolved_ranks
            assert self.ever_terminal.issubset(s._terminal_ranks)

            # 2. Budget conservation.
            for r in ranks_all:
                if max_restarts >= 0:
                    assert s._restart_counts[r] <= max_restarts
                if max_func_retries >= 0:
                    assert s._func_retry_counts[r] <= max_func_retries

            # 3. Resolved ranks never sit in failed/waiting/pending sets.
            assert not (s._resolved_ranks & s._failed_ranks)
            assert not (s._resolved_ranks & s._ranks_waiting_for_replay)
            assert not (s._resolved_ranks & set(s._pending_replay_refs))

            # 4. Terminal ranks never sit in waiting/pending sets.
            assert not (s._terminal_ranks & s._ranks_waiting_for_replay)
            assert not (s._terminal_ranks & set(s._pending_replay_refs))

            # 5. Cancelled ranks cannot attempt recovery.
            for r in s._cancelled_ranks:
                assert s._can_attempt_recovery(r) is False

    run_state_machine_as_test(
        _CallRecoveryMachine,
        settings=settings(
            max_examples=80,
            stateful_step_count=30,
            deadline=None,
            suppress_health_check=[HealthCheck.too_slow],
        ),
    )


class TestConnectionWorkQueueShutdown:
    """Unit tests for ConnectionWorkQueue.discard_and_shutdown behaviour."""

    @staticmethod
    def _make_queue(comm_type=ConnectionWorkQueue.SEND):
        """Create a ConnectionWorkQueue without accelerator streams."""
        return ConnectionWorkQueue(
            comm_type,
            logging.getLogger("test"),
            has_accelerator=False,
        )

    def test_shutdown_empty_queue(self):
        """discard_and_shutdown on an empty queue completes immediately."""
        wq = self._make_queue()
        assert wq.done
        shutdown_complete, replay_items = wq.discard_and_shutdown(timeout=2.0)
        assert shutdown_complete is True
        assert replay_items == []
        assert wq.done
        assert not wq._thread.is_alive()

    def test_shutdown_waits_for_current_work(self):
        """discard_and_shutdown waits for the currently executing item to finish."""
        wq = self._make_queue()
        started = threading.Event()
        can_finish = threading.Event()
        executed = threading.Event()

        def slow_work(*_args, **_kwargs):
            started.set()
            can_finish.wait(timeout=5)
            executed.set()

        work = AsyncFuncWork(slow_work)
        wq.enqueue(work, comm_id=0)

        started.wait(timeout=2)
        assert started.is_set()

        shutdown_result = [None]

        def do_shutdown():
            shutdown_result[0] = wq.discard_and_shutdown(timeout=10.0)

        shutdown_thread = threading.Thread(target=do_shutdown, daemon=True)
        shutdown_thread.start()

        assert _wait_until(lambda: wq.shutting_down, timeout=2.0)
        can_finish.set()
        shutdown_thread.join(timeout=5)

        assert executed.is_set()
        assert shutdown_result[0][0] is True
        assert shutdown_result[0][1] == []
        assert not wq._thread.is_alive()

    def test_shutdown_resets_stream_state(self):
        """After shutdown, internal stream state is cleared."""
        wq = self._make_queue()
        wq._accel_streams[0] = mock.MagicMock()

        shutdown_complete, replay_items = wq.discard_and_shutdown(timeout=2.0)

        assert shutdown_complete is True
        assert replay_items == []
        assert wq._accel_streams == {}

    def test_enqueue_during_shutdown_raises_transport_error(self):
        """Work enqueued while shutting_down raises TransportError so callers retry."""
        wq = self._make_queue()

        # Manually set shutting_down to simulate mid-drain
        with wq._lock:
            wq._shutting_down = True

        work = AsyncFuncWork(lambda: None)
        with pytest.raises(TransportError, match="shutting down"):
            wq.enqueue(work, comm_id=99)

        # The work queue should still be empty
        assert wq._work_queue.empty()

        with wq._lock:
            wq._shutting_down = False
        shutdown_complete, replay_items = wq.discard_and_shutdown(timeout=2.0)
        assert shutdown_complete is True
        assert replay_items == []

    def test_double_shutdown_is_idempotent(self):
        """Calling discard_and_shutdown twice is safe."""
        wq = self._make_queue()
        assert wq.discard_and_shutdown(timeout=1.0) == (True, [])
        assert wq.discard_and_shutdown(timeout=1.0) == (True, [])
        assert wq.done
        assert not wq._thread.is_alive()

    def test_enqueue_after_shutdown_raises_transport_error(self):
        """After shutdown, the queue rejects new work with TransportError."""
        wq = self._make_queue()
        shutdown_complete, replay_items = wq.discard_and_shutdown(timeout=2.0)
        assert shutdown_complete is True
        assert replay_items == []

        result_holder = {}

        def record_work(*_args, **_kwargs):
            result_holder["ran"] = True

        work = AsyncFuncWork(record_work)
        with pytest.raises(TransportError, match="shutting down"):
            wq.enqueue(work, comm_id=0)

        assert result_holder.get("ran") is not True
        assert wq._work_queue.empty()

    def test_shutdown_timeout_returns_false(self):
        """discard_and_shutdown returns False if work doesn't complete in time."""
        wq = self._make_queue()
        started = threading.Event()
        release = threading.Event()

        def hang_work(*_args, **_kwargs):
            started.set()
            release.wait(timeout=5.0)

        work = AsyncFuncWork(hang_work)
        wq.enqueue(work, comm_id=0)
        started.wait(timeout=2)

        try:
            shutdown_complete, replay_items = wq.discard_and_shutdown(timeout=0.2)
            assert shutdown_complete is False
            assert replay_items == []
        finally:
            release.set()

    def test_shutdown_returns_pending_work_for_replay(self):
        """Queued work items are returned in comm_id order for replay."""
        wq = self._make_queue()
        started = threading.Event()
        can_finish = threading.Event()

        def slow_work(*_args, **_kwargs):
            started.set()
            can_finish.wait(timeout=5)

        first_work = AsyncFuncWork(slow_work)
        second_work = AsyncFuncWork(lambda: None)
        third_work = AsyncFuncWork(lambda: None)
        wq.enqueue(first_work, comm_id=1)
        wq.enqueue(second_work, comm_id=2)
        wq.enqueue(third_work, comm_id=3)
        started.wait(timeout=2)

        result_holder = {}

        def do_shutdown():
            result_holder["value"] = wq.discard_and_shutdown(timeout=10.0)

        shutdown_thread = threading.Thread(target=do_shutdown, daemon=True)
        shutdown_thread.start()
        assert _wait_until(lambda: wq.shutting_down, timeout=2.0)
        can_finish.set()
        shutdown_thread.join(timeout=5)

        shutdown_complete, replay_items = result_holder["value"]
        assert shutdown_complete is True
        assert [item[1] for item in replay_items] == [2, 3]

    def test_shutdown_interrupts_retrying_work_for_replay(self):
        """Retrying in-flight work is returned for replay when shutdown starts."""
        wq = self._make_queue()
        attempted = threading.Event()

        def retrying_work():
            attempted.set()
            raise RuntimeError("retry me")

        work = AsyncFuncWork(
            retrying_work,
            should_retry=True,
            retry_exception=RuntimeError,
            retry_time=0.001,
        )
        wq.enqueue(work, comm_id=4)

        assert attempted.wait(timeout=2.0)

        shutdown_complete, replay_items = wq.discard_and_shutdown(timeout=5.0)
        assert shutdown_complete is True
        assert [item[1] for item in replay_items] == [4]

    def test_shutdown_hands_back_work_that_outlives_the_timeout(self):
        """Work still inside a collective is replayed once the thread exits."""
        wq = self._make_queue()
        started = threading.Event()
        release = threading.Event()

        def blocked_work():
            started.set()
            release.wait(10)
            raise RuntimeError("peer gone")

        work = AsyncFuncWork(
            blocked_work,
            should_retry=True,
            retry_exception=RuntimeError,
            retry_time=0.001,
        )
        wq.enqueue(work, comm_id=7)
        assert started.wait(5)

        shutdown_complete, pending_items = wq.discard_and_shutdown(
            timeout=0.2, return_pending_on_timeout=True
        )
        assert shutdown_complete is False
        assert [item[1] for item in pending_items] == [7]

        release.set()
        wq._thread.join(timeout=5.0)
        assert not wq._thread.is_alive()


class TestConnectionResetOnFailure:
    """Unit tests for Connection.reset_on_failure."""

    @staticmethod
    def _make_connection():
        """Create a Connection with mocked rendezvous dependencies."""
        mock_rendezvous = mock.MagicMock(spec=ClusterRendezvous)
        mock_rendezvous.retry_warn_interval_s = 5.0
        addr_a = WorkerAddress("group_a", 0)
        addr_b = WorkerAddress("group_b", 0)
        return Connection.from_rendezvous(
            spec=None,
            rendezvous=mock_rendezvous,
            name="test-cg",
            worker_addresses=[addr_a, addr_b],
            cur_worker_address=addr_a,
            worker=None,
            sub_connection_factory=mock.MagicMock(),
        )

    def test_reset_clears_spec_and_transport(self):
        conn = self._make_connection()
        transport = mock.MagicMock()
        transport.is_initialized = True
        conn._transport = transport
        conn._spec = mock.MagicMock()

        conn.reset_on_failure()

        transport.shutdown.assert_called_once()
        assert conn._transport is None
        assert conn._spec is None

    def test_reset_preserves_comm_id_iterators(self):
        conn = self._make_connection()
        # Advance iterators
        for _ in range(10):
            next(conn._send_comm_id_iter)
            next(conn._recv_comm_id_iter)
            next(conn._broadcast_comm_id_iter)

        conn.reset_on_failure()

        assert next(conn._send_comm_id_iter) == 10
        assert next(conn._recv_comm_id_iter) == 10
        assert next(conn._broadcast_comm_id_iter) == 10

    def test_wedged_queue_timeout_fails_unsettled_items_and_replaces_cleanly(self):
        """A wedged queue whose drain times out fails its unsettled work instead of late-replaying out of order."""
        conn = self._make_connection()
        stale_queue = conn._send_work_queues[0]
        unsettled = AsyncFuncWork(lambda: None)
        stale_queue.finish_shutdown = mock.MagicMock(
            return_value=(False, [(unsettled, 11, None)])
        )
        try:
            conn.reset_on_failure()

            current_queue = conn._send_work_queues[0]
            assert current_queue is not stale_queue
            with pytest.raises(TransportError, match="timed out"):
                unsettled.wait()
        finally:
            conn.close(peer_dead=True)

    def test_reset_shuts_down_all_work_queues(self):
        conn = self._make_connection()
        old_send_work_queues = list(conn._send_work_queues)
        old_recv_work_queues = list(conn._recv_work_queues)
        old_collective_work_queues = list(conn._collective_work_queues)

        conn.reset_on_failure()

        for wq in (
            *old_send_work_queues,
            *old_recv_work_queues,
            *old_collective_work_queues,
        ):
            assert wq.shutting_down is True
            assert not wq._thread.is_alive()

    def test_reset_handles_uninitialized_transport(self):
        conn = self._make_connection()
        assert conn._transport is None
        conn.reset_on_failure()
        assert conn._transport is None

    def test_reset_with_failed_transport_shutdown(self):
        """reset_on_failure continues even if transport.shutdown raises."""
        conn = self._make_connection()
        transport = mock.MagicMock()
        transport.is_initialized = True
        transport.shutdown.side_effect = RuntimeError("shutdown failed")
        conn._transport = transport

        conn.reset_on_failure()
        transport.shutdown.assert_called_once()
        assert conn._transport is None
        assert conn._spec is None


class TestConnectionRaceGuardsDuringScaling:
    """Test serialization of connection operations during scaling events.

    These tests verify the locking and recovery paths without a full Ray cluster.
    """

    def test_concurrent_death_notification_and_send(self):
        """on_concerned_worker_death and send are serialized via _comm_lock."""
        worker = object.__new__(Worker)
        worker._comm_lock = _TrackedRLock()
        worker._death_handler_lock = threading.Lock()
        worker._pending_death_peers = {}
        worker._handled_dead_unique_ids = {}
        dead_addr = WorkerAddress("peer", 1)
        conn = mock.Mock()
        conn._worker_addresses = [dead_addr]
        conn._spec = None
        conn.get_child_sub_groups.return_value = []
        worker._rendezvous = mock.Mock()
        worker._rendezvous._name_conn_map = {"cg-peer": conn}
        worker._rendezvous.snapshot_local_connections.return_value = [("cg-peer", conn)]
        worker.log_debug = mock.Mock()
        worker.log_info = mock.Mock()

        conn_manager = mock.Mock()
        death_finished = threading.Event()
        patcher = mock.patch(
            "rlinf.scheduler.manager.ConnectionManager.get_proxy",
            return_value=conn_manager,
        )

        notify_started = threading.Event()

        def notify_death():
            notify_started.set()
            try:
                worker.on_concerned_worker_death(dead_addr)
            finally:
                death_finished.set()

        patcher.start()
        worker._comm_lock.acquire()
        try:
            t = threading.Thread(target=notify_death, daemon=True)
            t.start()
            assert notify_started.wait(timeout=2.0)
            # Death notification should remain blocked while _comm_lock is held.
            assert not death_finished.wait(timeout=0.05)
            conn_manager.unregister_connection.assert_not_called()
        finally:
            worker._comm_lock.release()

        t.join(timeout=2)
        try:
            assert death_finished.is_set()
            conn_manager.unregister_connection.assert_called_once_with("cg-peer")
            worker._rendezvous.reset_local_connection.assert_called_once_with(
                "cg-peer", peer_dead=True
            )
        finally:
            patcher.stop()

    def test_rebuild_retries_after_failure(self):
        """_run_connection_op_with_retry retries until the op succeeds."""
        worker = object.__new__(Worker)
        worker._comm_lock = _TrackedRLock()
        worker._death_handler_lock = threading.Lock()
        worker._pending_death_peers = {}
        worker._worker_manager = None
        worker._worker_address = WorkerAddress("self", 0)
        worker.log_warning = mock.Mock()

        addrs = [WorkerAddress("self", 0), WorkerAddress("peer", 1)]

        call_count = 0

        def flaky():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise TransportError("temporary failure")
            return "success"

        result = worker._run_connection_op_with_retry(addrs, flaky)
        assert result == "success"
        assert call_count == 3
        worker.log_warning.assert_called()

    def test_rebuild_waits_for_comm_lock_between_retries(self):
        """Retries wait for the comm lock instead of racing a reset path."""
        worker = object.__new__(Worker)
        worker._comm_lock = _TrackedRLock()
        worker._death_handler_lock = threading.Lock()
        worker._pending_death_peers = {}
        worker._worker_manager = None
        worker._worker_address = WorkerAddress("self", 0)
        worker.log_warning = mock.Mock()

        addrs = [WorkerAddress("self", 0), WorkerAddress("peer", 1)]
        first_failure = threading.Event()
        reset_holds_lock = threading.Event()
        release_reset = threading.Event()
        done = threading.Event()
        call_count = 0

        def flaky():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                first_failure.set()
                raise TransportError("temporary failure")
            done.set()
            return "success"

        def simulated_reset():
            first_failure.wait(timeout=2)
            with worker._comm_lock:
                reset_holds_lock.set()
                release_reset.wait(timeout=2.0)

        reset_thread = threading.Thread(target=simulated_reset, daemon=True)
        reset_thread.start()

        result_holder = {}

        def run_op():
            result_holder["result"] = worker._run_connection_op_with_retry(addrs, flaky)

        op_thread = threading.Thread(target=run_op, daemon=True)
        op_thread.start()

        try:
            assert first_failure.wait(timeout=2)
            assert reset_holds_lock.wait(timeout=2)
            assert not done.wait(timeout=0.05)
        finally:
            release_reset.set()

        op_thread.join(timeout=2)
        reset_thread.join(timeout=2)
        assert result_holder["result"] == "success"
        assert call_count == 2

    def test_async_connection_retry_restarts_in_work_queue(self):
        """Retryable async work is rerun by the connection work queue."""
        call_count = 0
        queue_logger = mock.Mock(spec=logging.Logger)
        retry_logger = mock.Mock(spec=logging.Logger)
        mock_worker = mock.Mock()
        mock_worker.has_accelerator = False

        class FlakyAsyncWork(AsyncWork):
            def __init__(self, should_fail: bool):
                self._should_fail = should_fail

            async def async_wait(self):
                return self.wait()

            def wait(self):
                if self._should_fail:
                    raise RuntimeError("async wait failure")
                return "async success"

            def then(self, func, *args, **kwargs):
                next_work = AsyncFuncWork(func, *args, **kwargs)
                next_work(None)
                return next_work

            def done(self):
                return not self._should_fail

            def get_next_work(self):
                return None

        def flaky_async_op():
            nonlocal call_count
            call_count += 1
            return FlakyAsyncWork(should_fail=call_count == 1)

        with mock.patch.object(Worker, "current_worker", mock_worker):
            with mock.patch.object(Worker, "logger", retry_logger):
                queue = ConnectionWorkQueue(
                    ConnectionWorkQueue.SEND, queue_logger, has_accelerator=False
                )
                work = AsyncFuncWork(
                    flaky_async_op,
                    should_retry=True,
                    retry_msg="retry async connection",
                    retry_time=0.001,
                )
                queue.enqueue(work, comm_id=1)

                try:
                    result = work.wait()
                    assert result == "async success"
                    assert call_count == 2
                    retry_logger.warning.assert_called()
                finally:
                    queue.close()

    def test_async_work_retry_uses_worker_logger_by_default(self):
        """Retryable async work falls back to Worker.logger when unbound."""
        call_count = 0
        retry_logger = mock.Mock(spec=logging.Logger)
        mock_worker = mock.Mock()
        mock_worker.has_accelerator = False

        def flaky_work():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("retry me")
            return "ok"

        work = AsyncFuncWork(
            flaky_work,
            should_retry=True,
            retry_msg="fallback retry logger",
            retry_time=0.001,
        )

        with mock.patch.object(Worker, "current_worker", mock_worker):
            with mock.patch.object(Worker, "logger", retry_logger):
                work(None)

        assert work.wait() == "ok"
        assert call_count == 2
        retry_logger.warning.assert_called()

    def test_async_work_retry_filters_exception_type(self):
        """Retry only occurs for configured exception types."""
        call_count = 0
        retry_logger = mock.Mock(spec=logging.Logger)
        mock_worker = mock.Mock()
        mock_worker.has_accelerator = False

        def flaky_work():
            nonlocal call_count
            call_count += 1
            raise ValueError("do not retry")

        work = AsyncFuncWork(
            flaky_work,
            should_retry=True,
            retry_exception=RuntimeError,
            retry_msg="filtered retry logger",
            retry_time=0.001,
        )

        with mock.patch.object(Worker, "current_worker", mock_worker):
            with mock.patch.object(Worker, "logger", retry_logger):
                work(None)
                with pytest.raises(ValueError, match="do not retry"):
                    work.wait()

        assert call_count == 1
        retry_logger.warning.assert_not_called()


class TestConnectionResetAndReuse:
    """Test that Connection can be reused after reset_on_failure."""

    @staticmethod
    def _make_connection():
        mock_rendezvous = mock.MagicMock(spec=ClusterRendezvous)
        mock_rendezvous.retry_warn_interval_s = 5.0
        addr_a = WorkerAddress("grp_a", 0)
        addr_b = WorkerAddress("grp_b", 0)
        return Connection.from_rendezvous(
            spec=None,
            rendezvous=mock_rendezvous,
            name="reuse-cg",
            worker_addresses=[addr_a, addr_b],
            cur_worker_address=addr_a,
            worker=None,
            sub_connection_factory=mock.MagicMock(),
        )

    def test_work_queues_accept_work_after_reset(self):
        """After reset_on_failure, replacement work queues accept and process items."""
        conn = self._make_connection()
        old_send_work_queues = list(conn._send_work_queues)
        conn.reset_on_failure()
        assert conn._send_work_queues != old_send_work_queues
        assert all(not wq._thread.is_alive() for wq in old_send_work_queues)

        results = []

        def track_work(*_a, **_kw):
            results.append(True)

        works = []
        for wq in conn._send_work_queues:
            work = AsyncFuncWork(track_work)
            works.append(work)
            wq.enqueue(work, comm_id=0)

        for work in works:
            work.wait()

        assert len(results) == len(conn._send_work_queues)

    def test_comm_id_iterators_continue_after_reset(self):
        """After reset, comm IDs remain monotonic for replay safety."""
        conn = self._make_connection()
        for _ in range(5):
            next(conn._send_comm_id_iter)
        assert next(conn._send_comm_id_iter) == 5

        conn.reset_on_failure()
        assert next(conn._send_comm_id_iter) == 6
        assert next(conn._recv_comm_id_iter) == 0

    def test_repeated_resets(self):
        """Multiple consecutive resets are safe."""
        conn = self._make_connection()
        for _ in range(5):
            conn.reset_on_failure()

        assert conn._transport is None
        assert conn._spec is None
        assert next(conn._send_comm_id_iter) == 0

    def test_reset_replays_pending_send_work(self):
        """Queued send work is replayed onto the replacement queue."""
        conn = self._make_connection()
        first_queue = conn._send_work_queues[0]
        started = threading.Event()
        release = threading.Event()
        replayed: list[bool] = []

        def blocker():
            started.set()
            release.wait(timeout=5.0)

        first_queue.enqueue(AsyncFuncWork(blocker), comm_id=6)
        assert started.wait(timeout=2.0)
        replayed_event = threading.Event()
        pending_work = AsyncFuncWork(
            lambda: (replayed.append(True), replayed_event.set())
        )
        first_queue.enqueue(pending_work, comm_id=7)

        t = threading.Thread(target=conn.reset_on_failure, daemon=True)
        t.start()
        assert _wait_until(lambda: first_queue.shutting_down, timeout=2.0)
        release.set()
        t.join(timeout=5.0)

        assert replayed_event.wait(timeout=2.0)
        assert replayed == [True]


class TestRendezvousCacheInvalidation:
    """Test that ClusterRendezvous properly invalidates cached connections during scaling."""

    def test_reset_local_connection_keeps_cache_entry(self):
        """reset_local_connection resets the connection in place and keeps it cached."""
        mock_conn = mock.Mock(spec=Connection)
        rendezvous = make_local_rendezvous(
            cur_worker_address=WorkerAddress("self", 0),
            conn_manager=ConnectionManager(),
            worker_manager=WorkerManager(start_liveness_thread=False),
        )
        rendezvous._name_conn_map = {"cg-test": mock_conn}

        rendezvous.reset_local_connection("cg-test")

        mock_conn.reset_on_failure.assert_called_once()
        assert rendezvous._name_conn_map["cg-test"] is mock_conn

    def test_reset_all_local_connections_keeps_cache_entries(self):
        """reset_all_local_connections resets every cached connection in place."""
        conn_a = mock.Mock(spec=Connection)
        conn_b = mock.Mock(spec=Connection)

        rendezvous = make_local_rendezvous(
            cur_worker_address=WorkerAddress("self", 0),
            conn_manager=ConnectionManager(),
            worker_manager=WorkerManager(start_liveness_thread=False),
        )
        rendezvous._name_conn_map = {"cg-a": conn_a, "cg-b": conn_b}

        rendezvous.reset_all_local_connections()

        conn_a.reset_on_failure.assert_called_once()
        conn_b.reset_on_failure.assert_called_once()
        assert rendezvous._name_conn_map == {"cg-a": conn_a, "cg-b": conn_b}


class TestWorkQueueConcurrency:
    """Stress tests for ConnectionWorkQueue under concurrent access."""

    @staticmethod
    def _make_queue(comm_type=ConnectionWorkQueue.SEND):
        return ConnectionWorkQueue(
            comm_type, logging.getLogger("test-concurrent"), has_accelerator=False
        )

    def test_concurrent_enqueue(self):
        """Multiple threads enqueuing concurrently don't corrupt the queue."""
        wq = self._make_queue()
        results = []
        lock = threading.Lock()
        all_done = threading.Event()
        n_threads = 4
        n_items = 10

        def enqueue_batch(thread_id):
            for i in range(n_items):
                comm_id = thread_id * n_items + i

                def work_fn(_tid=thread_id, _i=i):
                    with lock:
                        results.append((_tid, _i))
                        if len(results) == n_threads * n_items:
                            all_done.set()

                work = AsyncFuncWork(work_fn)
                wq.enqueue(work, comm_id=comm_id)

        threads = [
            threading.Thread(target=enqueue_batch, args=(tid,))
            for tid in range(n_threads)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        assert all_done.wait(timeout=5.0)
        assert len(results) == n_threads * n_items

    def test_shutdown_during_enqueue(self):
        """discard_and_shutdown called while items are being enqueued."""
        wq = self._make_queue()
        first_enqueued = threading.Event()
        enqueue_done = threading.Event()
        pace = threading.Event()

        def enqueue_loop():
            for i in range(20):
                try:
                    work = AsyncFuncWork(lambda: pace.wait(0.001))
                    wq.enqueue(work, comm_id=i)
                    first_enqueued.set()
                except Exception:
                    break
                pace.wait(0.005)
            enqueue_done.set()

        t = threading.Thread(target=enqueue_loop, daemon=True)
        t.start()

        assert first_enqueued.wait(timeout=2.0)
        shutdown_complete, replay_items = wq.discard_and_shutdown(timeout=5.0)
        pace.set()
        enqueue_done.wait(timeout=5)
        # Should complete without deadlock
        assert shutdown_complete is True
        assert isinstance(replay_items, list)
        assert not wq._thread.is_alive()


# ---------------------------------------------------------------------------
# Force scale-down and failover=False tests
# ---------------------------------------------------------------------------


class TestForceScaleDown:
    """Tests for ``scale_down(force=True)`` which kills actors immediately."""

    def test_force_scale_down_interrupts_running_function(self, cluster: Cluster):
        """force=True kills the actor mid-flight so the task fails fast."""
        group = SlowWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0, 0]),
            name="force_sd_interrupt",
            failover=False,
        )
        assert group._active_ranks() == [0, 1, 2]

        # Dispatch a long task on all ranks
        result = group.slow_task(2.0)

        # Force-kill rank 2 while slow_task is in progress
        group.scale_down([2], force=True)
        assert group._active_ranks() == [0, 1]

        # wait() should return without raising (failover=False)
        results = result.wait()
        # Rank 2's result should be None (failed); ranks 0 and 1 should succeed
        assert results[0]["status"] == "done"
        assert results[1]["status"] == "done"
        assert results[2] is None

        group.shutdown()

    def test_graceful_scale_down_waits_for_task(self, cluster: Cluster):
        """Default (force=False) waits for the running task before removing."""
        group = SlowWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name="graceful_sd_wait",
            failover=False,
        )

        # Dispatch a short task on all ranks
        result = group.slow_task(2.0)

        # Graceful scale-down: should block until the task finishes
        t0 = time.monotonic()
        group.scale_down([1])
        elapsed = time.monotonic() - t0
        assert group._active_ranks() == [0]

        # The graceful shutdown should have taken at least ~2s (waited for task)
        assert elapsed >= 1.5

        # All results should be present (task finished before actor was killed)
        results = result.wait()
        assert results[0]["status"] == "done"
        assert results[1]["status"] == "done"

        group.shutdown()

    def test_force_scale_down_group_remains_healthy(self, cluster: Cluster):
        """After a force scale-down, subsequent calls on surviving ranks work."""
        group = SlowWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0, 0]),
            name="force_sd_healthy",
            failover=False,
        )

        # Dispatch a long task then immediately force-kill rank 2
        first_result = group.slow_task(2.0)
        group.scale_down([2], force=True)

        # Consume the first (partial) result
        first_result.wait()

        # Run another call on the survivors — should succeed normally
        second_results = group.slow_task(0.5).wait()
        assert len(second_results) == 2
        assert all(r["status"] == "done" for r in second_results)

        group.shutdown()


class TestFailoverOption:
    """Tests for the ``failover`` parameter on ``launch``."""

    def test_failover_false_does_not_raise_on_failure(self, cluster: Cluster):
        """With failover=False, wait() returns partial results instead of raising."""
        group = SlowWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name="failover_false_no_raise",
            failover=False,
        )

        result = group.slow_task(2.0)
        # Force-kill rank 1 to induce failure
        group.scale_down([1], force=True)

        # Should NOT raise — failover=False
        results = result.wait()
        assert results[0]["status"] == "done"
        assert results[1] is None

        group.shutdown()

    def test_failover_true_triggers_failure_handler(self, cluster: Cluster):
        """With failover=True (default), rank failure triggers driver failover."""
        with mock.patch.object(
            WorkerGroupFuncResult, "_handle_unrecoverable_failure"
        ) as failover_mock:
            group = SlowWorker.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name="failover_true_handler",
                failover=True,
            )

            result = group.slow_task(2.0)
            group.scale_down([1], force=True)

            with pytest.raises(WorkerGroupFuncExecutionError):
                result.wait()
            failover_mock.assert_called_once()

        group.shutdown()

    def test_failover_true_fails_fast_while_sibling_rank_blocks(self, cluster: Cluster):
        """Default failover=True must signal SIGUSR1 immediately when one rank fails,
        without waiting for healthy sibling ranks still running a long call."""
        import signal

        sigusr1_received = threading.Event()
        prev_handler = signal.getsignal(signal.SIGUSR1)

        def _capture_sigusr1(_signum, _frame):
            sigusr1_received.set()

        signal.signal(signal.SIGUSR1, _capture_sigusr1)
        group = SlowWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name="failover_fast_exit",
        )
        try:
            result = group.slow_task(30.0)
            start = time.monotonic()
            group.scale_down([1], force=True)

            with pytest.raises(WorkerGroupFuncExecutionError):
                result.wait()
            elapsed = time.monotonic() - start
            assert sigusr1_received.wait(timeout=2.0), (
                "Expected SIGUSR1 to be sent on default failover=True"
            )
            assert elapsed < 10.0, (
                f"Expected fast failover without waiting for rank 0's 30s task, "
                f"took {elapsed:.2f}s"
            )
        finally:
            group.shutdown()
            signal.signal(signal.SIGUSR1, prev_handler)

    def test_failover_false_subsequent_calls_work(self, cluster: Cluster):
        """After a failure with failover=False, new calls on surviving ranks succeed."""
        group = SlowWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0, 0]),
            name="failover_false_continue",
            failover=False,
        )

        result = group.slow_task(2.0)
        group.scale_down([2], force=True)
        result.wait()

        # Surviving ranks should handle new work
        results = group.slow_task(0.5).wait()
        assert len(results) == 2
        assert all(r["status"] == "done" for r in results)

        group.shutdown()

    def test_failover_false_prunes_organic_failed_rank_without_recovery(
        self, cluster: Cluster
    ):
        """A crashed rank is scaled down even when recovery budgets are disabled."""
        with tempfile.TemporaryDirectory(
            prefix="rlinf-failover-false-scale-down-"
        ) as temp_dir:
            marker_path = str(Path(temp_dir) / "rank0_failed_once.txt")
            group = AutoRecoveryExitOnceWorker.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name="failover_false_scale_down_dead_rank",
                max_restarts=0,
                max_func_retries=0,
                failover=False,
            )

            try:
                results = group.run_once_then_recover(marker_path).wait()
                assert results[0] is None
                assert results[1]["status"] == "healthy"
                assert _active_ranks(group) == [1]

                follow_up = group.run_once_then_recover(marker_path).wait()
                assert len(follow_up) == 1
                assert follow_up[0]["rank"] == 1
                assert follow_up[0]["status"] == "healthy"
            finally:
                group.shutdown()

    def test_failover_false_survivors_run_other_functions_after_organic_failure(
        self, cluster: Cluster
    ):
        """After rank 0 crashes, surviving ranks can still run a different function."""
        with tempfile.TemporaryDirectory(
            prefix="rlinf-failover-false-follow-up-func-"
        ) as temp_dir:
            marker_path = str(Path(temp_dir) / "rank0_failed_once.txt")
            group = AutoRecoveryExitOnceWorker.create_group().launch(
                cluster=cluster,
                placement_strategy=NodePlacementStrategy([0, 0]),
                name="failover_false_follow_up_function",
                max_restarts=0,
                max_func_retries=0,
                failover=False,
            )

            try:
                initial_results = group.run_once_then_recover(marker_path).wait()
                assert initial_results[0] is None
                assert initial_results[1]["status"] == "healthy"
                assert _active_ranks(group) == [1]

                follow_up = group.report_alive().wait()
                assert len(follow_up) == 1
                assert follow_up[0]["rank"] == 1
                assert follow_up[0]["status"] == "alive"
                assert follow_up[0]["world_size"] == 1
            finally:
                group.shutdown()


class TestFailureRecoveryConcurrency:
    """Regression tests for concurrency bugs in the connection failure-recovery path."""

    def test_wait_worker_info_waits_for_alive_replacement(self):
        """``_wait_worker_info`` must not return dead (``alive=False``) info."""
        from rlinf.scheduler.manager.worker_manager import WorkerInfo

        dead_info = mock.Mock(spec=WorkerInfo)
        dead_info.alive = False
        dead_info.unique_id = "dead-incarnation"

        live_info = mock.Mock(spec=WorkerInfo)
        live_info.alive = True
        live_info.unique_id = "live-incarnation"

        returns = [dead_info, dead_info, dead_info, live_info]
        worker_manager = mock.Mock()
        worker_manager.get_worker_info.side_effect = lambda _addr, **_kw: returns.pop(0)

        rendezvous = make_local_rendezvous(
            cur_worker_address=WorkerAddress("self", 0),
            conn_manager=ConnectionManager(),
            worker_manager=worker_manager,
            logger=mock.Mock(),
        )

        info = rendezvous._wait_worker_info(WorkerAddress("peer", 0))
        assert info is live_info
        assert info.unique_id == "live-incarnation"
        assert worker_manager.get_worker_info.call_count == 4

    def test_wait_worker_info_returns_when_already_alive(self):
        """No wait when the first reading is already alive."""
        from rlinf.scheduler.manager.worker_manager import WorkerInfo

        live_info = mock.Mock(spec=WorkerInfo)
        live_info.alive = True

        worker_manager = mock.Mock()
        worker_manager.get_worker_info.return_value = live_info

        rendezvous = make_local_rendezvous(
            cur_worker_address=WorkerAddress("self", 0),
            conn_manager=ConnectionManager(),
            worker_manager=worker_manager,
            logger=mock.Mock(),
        )

        info = rendezvous._wait_worker_info(WorkerAddress("peer", 0))
        assert info is live_info
        worker_manager.get_worker_info.assert_called_once()

    def test_wait_spec_waits_for_fresh_entry(self):
        """``_wait_spec`` must not return a ``ConnectionSpec`` with dead incarnations."""
        from rlinf.scheduler.manager.worker_manager import WorkerInfo

        peer_addr = WorkerAddress("peer", 0)
        self_addr = WorkerAddress("self", 0)

        stale_spec = ConnectionSpec(
            name="cg-test",
            peers=(
                PeerSpec(
                    rank=0,
                    name="self:0",
                    ip="127.0.0.1",
                    unique_id="self-uid",
                    address=self_addr,
                ),
                PeerSpec(
                    rank=1,
                    name="peer:0",
                    ip="127.0.0.1",
                    unique_id="peer-uid-old",
                    address=peer_addr,
                ),
            ),
            master_addr="127.0.0.1",
        )
        fresh_spec = ConnectionSpec(
            name="cg-test",
            peers=(
                PeerSpec(
                    rank=0,
                    name="self:0",
                    ip="127.0.0.1",
                    unique_id="self-uid",
                    address=self_addr,
                ),
                PeerSpec(
                    rank=1,
                    name="peer:0",
                    ip="127.0.0.1",
                    unique_id="peer-uid-new",
                    address=peer_addr,
                ),
            ),
            master_addr="127.0.0.1",
        )

        def get_worker_info(addr, **_kw):
            info = mock.Mock(spec=WorkerInfo)
            info.alive = True
            info.unique_id = "peer-uid-new" if addr == peer_addr else "self-uid"
            return info

        worker_manager = mock.Mock()
        worker_manager.get_worker_info.side_effect = get_worker_info

        conn_manager = mock.Mock()
        _spec_reads = iter([stale_spec, stale_spec, fresh_spec])
        conn_manager.get_connection.side_effect = lambda _name, **_kw: next(_spec_reads)

        rendezvous = make_local_rendezvous(
            cur_worker_address=self_addr,
            conn_manager=conn_manager,
            worker_manager=worker_manager,
            logger=mock.Mock(),
        )

        spec = rendezvous._wait_spec("cg-test")
        assert spec is fresh_spec
        assert conn_manager.get_connection.call_count == 3

    def test_wait_spec_waits_when_peer_not_alive(self):
        """A peer that is currently ``alive=False`` makes the spec stale — keep waiting."""
        from rlinf.scheduler.manager.worker_manager import WorkerInfo

        peer_addr = WorkerAddress("peer", 0)
        spec = ConnectionSpec(
            name="cg-test",
            peers=(
                PeerSpec(
                    rank=0,
                    name="peer:0",
                    ip="127.0.0.1",
                    unique_id="peer-uid",
                    address=peer_addr,
                ),
            ),
            master_addr="127.0.0.1",
        )

        readings = iter(
            [
                mock.Mock(spec=WorkerInfo, alive=False, unique_id="peer-uid"),
                mock.Mock(spec=WorkerInfo, alive=False, unique_id="peer-uid"),
                mock.Mock(spec=WorkerInfo, alive=True, unique_id="peer-uid"),
            ]
        )

        worker_manager = mock.Mock()
        worker_manager.get_worker_info.side_effect = lambda _addr, **_kw: next(readings)

        conn_manager = mock.Mock()
        conn_manager.get_connection.return_value = spec

        rendezvous = make_local_rendezvous(
            cur_worker_address=peer_addr,
            conn_manager=conn_manager,
            worker_manager=worker_manager,
            logger=mock.Mock(),
        )

        got = rendezvous._wait_spec("cg-test")
        assert got is spec
        assert worker_manager.get_worker_info.call_count == 3

    def test_wait_spec_returns_when_already_fresh(self):
        """No extra waiting when the first read is already fresh."""
        from rlinf.scheduler.manager.worker_manager import WorkerInfo

        peer_addr = WorkerAddress("peer", 0)
        spec = ConnectionSpec(
            name="cg-test",
            peers=(
                PeerSpec(
                    rank=0,
                    name="peer:0",
                    ip="127.0.0.1",
                    unique_id="peer-uid",
                    address=peer_addr,
                ),
            ),
            master_addr="127.0.0.1",
        )

        current = mock.Mock(spec=WorkerInfo)
        current.alive = True
        current.unique_id = "peer-uid"

        worker_manager = mock.Mock()
        worker_manager.get_worker_info.return_value = current

        conn_manager = mock.Mock()
        conn_manager.get_connection.return_value = spec

        rendezvous = make_local_rendezvous(
            cur_worker_address=peer_addr,
            conn_manager=conn_manager,
            worker_manager=worker_manager,
            logger=mock.Mock(),
        )

        got = rendezvous._wait_spec("cg-test")
        assert got is spec
        conn_manager.get_connection.assert_called_once()

    def test_spec_is_fresh_tolerates_missing_unique_ids(self):
        """Missing ``unique_id`` must not cause a spurious staleness verdict."""
        from rlinf.scheduler.manager.worker_manager import WorkerInfo

        peer_addr = WorkerAddress("peer", 0)
        spec = ConnectionSpec(
            name="cg-test",
            peers=(
                PeerSpec(
                    rank=0,
                    name="peer:0",
                    ip="127.0.0.1",
                    unique_id=None,
                    address=peer_addr,
                ),
            ),
            master_addr="127.0.0.1",
        )

        current = mock.Mock(spec=WorkerInfo)
        current.alive = True
        current.unique_id = "peer-uid"

        worker_manager = mock.Mock()
        worker_manager.get_worker_info.return_value = current

        rendezvous = make_local_rendezvous(
            cur_worker_address=peer_addr,
            conn_manager=ConnectionManager(),
            worker_manager=worker_manager,
        )

        assert rendezvous.spec_is_fresh(spec) is True

    def test_create_connection_ignores_stale_spec(self):
        """A stale central ``ConnectionSpec`` is dropped at creation time."""
        from rlinf.scheduler.manager.worker_manager import WorkerInfo

        cur_addr = WorkerAddress("RolloutGroup", [1, 0])
        peer_addr = WorkerAddress("ActorGroup", 0)

        stale_spec = ConnectionSpec(
            name="cg-ActorGroup:0-RolloutGroup:1:0",
            peers=(
                PeerSpec(
                    rank=0,
                    name="ActorGroup:0",
                    ip="127.0.0.1",
                    unique_id="actor-uid",
                    address=peer_addr,
                ),
                PeerSpec(
                    rank=1,
                    name="RolloutGroup:1:0",
                    ip="127.0.0.1",
                    unique_id="old-uid",
                    address=cur_addr,
                ),
            ),
            master_addr="127.0.0.1",
        )

        current_self = mock.Mock(spec=WorkerInfo)
        current_self.alive = True
        current_self.unique_id = "new-uid"
        current_peer = mock.Mock(spec=WorkerInfo)
        current_peer.alive = True
        current_peer.unique_id = "actor-uid"

        worker_manager = mock.Mock()
        worker_manager.get_worker_info.side_effect = lambda addr, **_kw: (
            current_peer if addr == peer_addr else current_self
        )
        conn_manager = mock.Mock()
        conn_manager.get_connection.return_value = stale_spec

        rendezvous = make_local_rendezvous(
            cur_worker_address=cur_addr,
            conn_manager=conn_manager,
            worker_manager=worker_manager,
            logger=mock.Mock(),
        )

        with mock.patch.object(Connection, "from_rendezvous") as mock_from_rdv:
            rendezvous.create_connection([peer_addr, cur_addr])

        assert mock_from_rdv.call_count == 1
        assert mock_from_rdv.call_args.kwargs["spec"] is None
        assert (
            mock_from_rdv.call_args.kwargs["name"] == "cg-ActorGroup:0-RolloutGroup:1:0"
        )

    def test_notify_concerned_workers_retains_watchers_across_deaths(self):
        """Repeated deaths at the same address must continue to notify watchers.

        Regression for the bug where ``_notify_concerned_workers`` popped
        the watcher set, so a replacement incarnation that died before the
        watcher's retry loop re-created the local collective group lost
        its death notification.
        """
        from rlinf.scheduler.manager.worker_manager import WorkerManager

        watcher_addr = WorkerAddress("watcher", 0)
        dead_addr = WorkerAddress("peer", 0)

        manager = WorkerManager(start_liveness_thread=False)
        manager._concerned_worker_map = {dead_addr: {watcher_addr}}

        watcher_info = mock.Mock(
            alive=True, actor_name="watcher-actor", unique_id="w-1", generation=1
        )
        with (
            mock.patch.object(
                WorkerManager, "get_worker_info", return_value=watcher_info
            ),
            mock.patch.object(
                WorkerManager, "_is_worker_actor_alive", return_value=True
            ),
            mock.patch(
                "rlinf.scheduler.worker.Worker.dispatch_worker_cmd"
            ) as dispatch_mock,
        ):
            # First death of the original incarnation.
            manager._notify_concerned_workers(dead_addr, dead_unique_id="uid-1")
            # Replacement spawns and dies before the watcher re-subscribes.
            manager._notify_concerned_workers(dead_addr, dead_unique_id="uid-2")
            # Third incarnation also dies rapidly.
            manager._notify_concerned_workers(dead_addr, dead_unique_id="uid-3")

        assert dispatch_mock.call_count == 3
        dispatched_uids = [
            call.kwargs["kwargs"]["dead_unique_id"]
            for call in dispatch_mock.call_args_list
        ]
        assert dispatched_uids == ["uid-1", "uid-2", "uid-3"]
        # Entry must remain so future deaths at this address keep notifying.
        assert dead_addr in manager._concerned_worker_map
        assert manager._concerned_worker_map[dead_addr] == {watcher_addr}

    def test_notify_concerned_workers_no_watchers_is_noop(self):
        """Absence of watchers does not dispatch and does not error."""
        from rlinf.scheduler.manager.worker_manager import WorkerManager

        manager = WorkerManager(start_liveness_thread=False)
        manager._concerned_worker_map = {}

        with mock.patch(
            "rlinf.scheduler.worker.Worker.dispatch_worker_cmd"
        ) as dispatch_mock:
            manager._notify_concerned_workers(
                WorkerAddress("peer", 0), dead_unique_id="uid-x"
            )

        dispatch_mock.assert_not_called()

    def test_unregister_concerned_worker_clears_persistent_entry(self):
        """When a watcher goes away, its persistent subscription is cleaned up."""
        from rlinf.scheduler.manager.worker_manager import WorkerManager

        watcher_addr = WorkerAddress("watcher", 0)
        other_watcher = WorkerAddress("watcher_other", 0)
        peer_addr = WorkerAddress("peer", 0)

        manager = WorkerManager(start_liveness_thread=False)
        manager._concerned_worker_map = {
            peer_addr: {watcher_addr, other_watcher},
        }

        manager.unregister_concerned_worker(watcher_addr)

        assert manager._concerned_worker_map[peer_addr] == {other_watcher}

        manager.unregister_concerned_worker(other_watcher)

        # Empty watcher sets should be removed entirely.
        assert peer_addr not in manager._concerned_worker_map

    def test_notify_buffers_death_when_watcher_is_unreachable(self):
        """Notifications targeting an unreachable watcher must be buffered.

        Regression for the bug where a watcher that is itself mid-restart when
        its peer dies silently loses the notification — leaving the central
        ``ConnectionSpec`` (which pins the dead peer's ``unique_id``)
        never torn down, so the watcher's replacement re-fetches a stale
        group and wedges forever.
        """
        from rlinf.scheduler.manager.worker_manager import WorkerManager

        watcher_addr = WorkerAddress("watcher", 0)
        dead_addr = WorkerAddress("peer", 0)

        manager = WorkerManager(start_liveness_thread=False)
        manager._concerned_worker_map = {dead_addr: {watcher_addr}}

        # Watcher is currently down (alive=False).
        watcher_info = mock.Mock(
            alive=False, actor_name="watcher-actor", unique_id="w-1", generation=1
        )
        with (
            mock.patch.object(
                WorkerManager, "get_worker_info", return_value=watcher_info
            ),
            mock.patch.object(
                WorkerManager, "_is_worker_actor_alive", return_value=True
            ),
            mock.patch(
                "rlinf.scheduler.worker.Worker.dispatch_worker_cmd"
            ) as dispatch_mock,
        ):
            manager._notify_concerned_workers(dead_addr, dead_unique_id="uid-1")
            manager._notify_concerned_workers(dead_addr, dead_unique_id="uid-2")

        dispatch_mock.assert_not_called()
        assert manager._pending_death_notifications[watcher_addr] == [
            (dead_addr, "uid-1", None),
            (dead_addr, "uid-2", None),
        ]

    def test_notify_buffers_death_when_watcher_actor_is_dead(self):
        """A stale alive flag is not enough to dispatch a death notification."""
        from rlinf.scheduler.manager.worker_manager import WorkerManager

        watcher_addr = WorkerAddress("watcher", 0)
        dead_addr = WorkerAddress("peer", 0)

        manager = WorkerManager(start_liveness_thread=False)
        manager._concerned_worker_map = {dead_addr: {watcher_addr}}

        watcher_info = mock.Mock(
            alive=True, actor_name="watcher-actor", unique_id="w-1", generation=1
        )
        with (
            mock.patch.object(
                WorkerManager, "get_worker_info", return_value=watcher_info
            ),
            mock.patch.object(
                WorkerManager, "_is_worker_actor_alive", return_value=False
            ),
            mock.patch(
                "rlinf.scheduler.worker.Worker.dispatch_worker_cmd"
            ) as dispatch_mock,
        ):
            manager._notify_concerned_workers(dead_addr, dead_unique_id="uid-1")

        dispatch_mock.assert_not_called()
        assert manager._pending_death_notifications[watcher_addr] == [
            (dead_addr, "uid-1", None)
        ]

    def test_notify_does_not_buffer_when_watcher_is_alive(self):
        """Live watchers see immediate dispatch AND no buffer entry is created."""
        from rlinf.scheduler.manager.worker_manager import WorkerManager

        watcher_addr = WorkerAddress("watcher", 0)
        dead_addr = WorkerAddress("peer", 0)

        manager = WorkerManager(start_liveness_thread=False)
        manager._concerned_worker_map = {dead_addr: {watcher_addr}}

        watcher_info = mock.Mock(
            alive=True, actor_name="watcher-actor", unique_id="w-1", generation=1
        )
        with (
            mock.patch.object(
                WorkerManager, "get_worker_info", return_value=watcher_info
            ),
            mock.patch.object(
                WorkerManager, "_is_worker_actor_alive", return_value=True
            ),
            mock.patch(
                "rlinf.scheduler.worker.Worker.dispatch_worker_cmd"
            ) as dispatch_mock,
        ):
            manager._notify_concerned_workers(dead_addr, dead_unique_id="uid-1")

        dispatch_mock.assert_called_once()
        assert watcher_addr not in manager._pending_death_notifications

    def test_pending_buffer_survives_watcher_unregister(self):
        """The pending buffer must outlive the watcher's own death so that
        its restarted incarnation can still consume the missed events."""
        from rlinf.scheduler.manager.worker_manager import WorkerManager

        watcher_addr = WorkerAddress("watcher", 0)
        dead_addr = WorkerAddress("peer", 0)

        manager = WorkerManager(start_liveness_thread=False)
        manager._concerned_worker_map = {dead_addr: {watcher_addr}}
        manager._pending_death_notifications = {
            watcher_addr: [(dead_addr, "uid-before-restart", 1)]
        }

        manager.unregister_concerned_worker(watcher_addr)

        assert manager._pending_death_notifications[watcher_addr] == [
            (dead_addr, "uid-before-restart", 1)
        ]

    def test_register_concerned_workers_flushes_missed_deaths(self):
        """When a restarted watcher re-subscribes to its peers, buffered deaths
        are delivered so the central ``ConnectionSpec`` can be torn down
        before the new incarnation acts on a stale group.
        """
        from rlinf.scheduler.manager.worker_manager import WorkerManager

        watcher_addr = WorkerAddress("watcher", 0)
        dead_addr = WorkerAddress("peer", 0)

        manager = WorkerManager(start_liveness_thread=False)
        manager._pending_death_notifications = {
            watcher_addr: [
                (dead_addr, "uid-1", 1),
                (dead_addr, "uid-2", 2),
            ]
        }

        watcher_info = mock.Mock(
            alive=True, actor_name="watcher-actor", unique_id="w-1", generation=1
        )
        with (
            mock.patch.object(
                WorkerManager, "get_worker_info", return_value=watcher_info
            ),
            mock.patch.object(
                WorkerManager, "_is_worker_actor_alive", return_value=True
            ),
            mock.patch(
                "rlinf.scheduler.worker.Worker.dispatch_worker_cmd"
            ) as dispatch_mock,
        ):
            manager.register_concerned_workers(
                watcher_worker=watcher_addr,
                concerned_workers=[dead_addr],
            )

        assert watcher_addr not in manager._pending_death_notifications
        assert dispatch_mock.call_count == 2
        dispatched_uids = [
            call.kwargs["kwargs"]["dead_unique_id"]
            for call in dispatch_mock.call_args_list
        ]
        assert dispatched_uids == ["uid-1", "uid-2"]
        for call in dispatch_mock.call_args_list:
            assert call.kwargs["worker_addresses"] == [watcher_addr]

    def test_flush_restores_buffer_if_watcher_still_unreachable(self):
        """If the flush fires while the watcher is still not reachable, the
        events are put back so the next attempt retries them."""
        from rlinf.scheduler.manager.worker_manager import WorkerManager

        watcher_addr = WorkerAddress("watcher", 0)
        dead_addr = WorkerAddress("peer", 0)

        manager = WorkerManager(start_liveness_thread=False)
        manager._pending_death_notifications = {watcher_addr: [(dead_addr, "uid-1", 1)]}

        watcher_info = mock.Mock(
            alive=False, actor_name="watcher-actor", unique_id="w-1", generation=1
        )
        with (
            mock.patch.object(
                WorkerManager, "get_worker_info", return_value=watcher_info
            ),
            mock.patch.object(
                WorkerManager, "_is_worker_actor_alive", return_value=True
            ),
            mock.patch(
                "rlinf.scheduler.worker.Worker.dispatch_worker_cmd"
            ) as dispatch_mock,
        ):
            manager._flush_pending_death_notifications(watcher_addr)

        dispatch_mock.assert_not_called()
        assert manager._pending_death_notifications[watcher_addr] == [
            (dead_addr, "uid-1", 1)
        ]

    def test_flush_restores_buffer_if_watcher_actor_is_dead(self):
        """A flush must not drop pending deaths when the watcher actor is gone."""
        from rlinf.scheduler.manager.worker_manager import WorkerManager

        watcher_addr = WorkerAddress("watcher", 0)
        dead_addr = WorkerAddress("peer", 0)

        manager = WorkerManager(start_liveness_thread=False)
        manager._pending_death_notifications = {watcher_addr: [(dead_addr, "uid-1", 1)]}

        watcher_info = mock.Mock(
            alive=True, actor_name="watcher-actor", unique_id="w-1", generation=1
        )
        with (
            mock.patch.object(
                WorkerManager, "get_worker_info", return_value=watcher_info
            ),
            mock.patch.object(
                WorkerManager, "_is_worker_actor_alive", return_value=False
            ),
            mock.patch(
                "rlinf.scheduler.worker.Worker.dispatch_worker_cmd"
            ) as dispatch_mock,
        ):
            manager._flush_pending_death_notifications(watcher_addr)

        dispatch_mock.assert_not_called()
        assert manager._pending_death_notifications[watcher_addr] == [
            (dead_addr, "uid-1", 1)
        ]


class TestRendezvousAbortEscape:
    """Regression tests for the rendezvous-loop escape hatch in ``ClusterRendezvous``."""

    @staticmethod
    def _make_rendezvous(
        *,
        conn_name: str = "cg-test",
        peer_addr: WorkerAddress | None = None,
        cur_addr: WorkerAddress | None = None,
    ) -> tuple[ClusterRendezvous, ConnectionSpec, list[WorkerAddress], list[bool]]:
        if peer_addr is None:
            peer_addr = WorkerAddress("peer", 0)
        if cur_addr is None:
            cur_addr = WorkerAddress("self", 0)

        spec = ConnectionSpec(
            name=conn_name,
            peers=(
                PeerSpec(
                    rank=0,
                    name=cur_addr.get_name(),
                    ip="127.0.0.1",
                    unique_id=None,
                    address=cur_addr,
                ),
                PeerSpec(
                    rank=1,
                    name=peer_addr.get_name(),
                    ip="127.0.0.1",
                    unique_id=None,
                    address=peer_addr,
                ),
            ),
            master_addr="127.0.0.1",
        )
        rdv = make_local_rendezvous(
            cur_worker_address=cur_addr,
            conn_manager=mock.Mock(),
            worker_manager=mock.Mock(),
            logger=mock.Mock(),
        )
        reset_called: list[bool] = []
        return rdv, spec, [cur_addr, peer_addr], reset_called

    def test_no_abort_when_peer_alive_and_epoch_unchanged(self):
        """The common case: rendezvous continues without raising."""
        rdv, spec, addrs, reset_called = self._make_rendezvous()
        rdv._conn_manager.get_connection_epoch.return_value = 3
        rdv._worker_manager.get_worker_info.return_value = mock.Mock(
            alive=True, actor_name=""
        )

        rdv.raise_if_rendezvous_should_abort(
            spec, 3, addrs, lambda: reset_called.append(True)
        )
        assert not reset_called

    def test_aborts_on_epoch_advance(self):
        """Another live watcher already reset the connection — bail and clear stale state."""
        rdv, spec, addrs, reset_called = self._make_rendezvous()
        rdv._conn_manager.get_connection_epoch.return_value = 4
        rdv._worker_manager.get_worker_info.return_value = mock.Mock(alive=True)

        with pytest.raises(TransportError, match="was reset during rendezvous"):
            rdv.raise_if_rendezvous_should_abort(
                spec, 3, addrs, lambda: reset_called.append(True)
            )
        assert reset_called == [True]

    def test_aborts_when_peer_marked_dead(self):
        """Primary escape path: peer's ``WorkerInfo.alive`` went false."""
        rdv, spec, addrs, reset_called = self._make_rendezvous()
        rdv._conn_manager.get_connection_epoch.return_value = 3
        rdv._worker_manager.get_worker_info.return_value = mock.Mock(alive=False)

        with pytest.raises(TransportError, match="became unreachable"):
            rdv.raise_if_rendezvous_should_abort(
                spec, 3, addrs, lambda: reset_called.append(True)
            )

    def test_aborts_when_peer_worker_info_missing(self):
        """Completely evicted peer: ``get_worker_info`` returns ``None``."""
        rdv, spec, addrs, reset_called = self._make_rendezvous()
        rdv._conn_manager.get_connection_epoch.return_value = 3
        rdv._worker_manager.get_worker_info.return_value = None

        with pytest.raises(TransportError, match="became unreachable"):
            rdv.raise_if_rendezvous_should_abort(
                spec, 3, addrs, lambda: reset_called.append(True)
            )

    def test_does_not_query_self_liveness(self):
        """The current worker is the one running the check — no need to look it up."""
        cur_addr = WorkerAddress("self", 0)
        peer_addr = WorkerAddress("peer", 0)
        rdv, spec, addrs, reset_called = self._make_rendezvous(
            cur_addr=cur_addr, peer_addr=peer_addr
        )
        rdv._conn_manager.get_connection_epoch.return_value = 3
        rdv._worker_manager.get_worker_info.return_value = mock.Mock(
            alive=True, actor_name=""
        )

        rdv.raise_if_rendezvous_should_abort(
            spec, 3, addrs, lambda: reset_called.append(True)
        )

        queried = [
            call.args[0] for call in rdv._worker_manager.get_worker_info.call_args_list
        ]
        assert cur_addr not in queried
        assert peer_addr in queried

    def test_epoch_check_runs_before_peer_check(self):
        """If the epoch has already advanced we shouldn't bother with liveness."""
        rdv, spec, addrs, reset_called = self._make_rendezvous()
        rdv._conn_manager.get_connection_epoch.return_value = 99

        with pytest.raises(TransportError, match="was reset"):
            rdv.raise_if_rendezvous_should_abort(
                spec, 0, addrs, lambda: reset_called.append(True)
            )

        rdv._worker_manager.get_worker_info.assert_not_called()

    def test_prepare_rendezvous_barrier_polls_with_backoff(self):
        """Barrier waiting backs off exponentially instead of spinning at 1 ms."""
        import threading
        import time

        cm = ConnectionManager()
        w0 = WorkerAddress("w", 0)
        w1 = WorkerAddress("w", 1)
        spec = cm.register_connection(
            ConnectionSpec(
                name="cg-backoff-test",
                peers=(
                    PeerSpec(rank=0, name=w0.get_name(), ip="127.0.0.1", address=w0),
                    PeerSpec(rank=1, name=w1.get_name(), ip="127.0.0.1", address=w1),
                ),
                master_addr="127.0.0.1",
            )
        )
        assert spec is not None

        poll_calls = 0
        first_poll = threading.Event()
        orig_barrier_count = cm.get_connection_barrier_count

        def _counting_barrier_count(name: str, epoch: int) -> int:
            nonlocal poll_calls
            poll_calls += 1
            first_poll.set()
            return orig_barrier_count(name, epoch)

        cm.get_connection_barrier_count = _counting_barrier_count  # type: ignore[method-assign]

        rdv = object.__new__(ClusterRendezvous)
        rdv._cur_worker_address = w0
        rdv._conn_manager = cm
        rdv._worker_manager = mock.Mock()
        rdv._worker_manager.get_worker_info.return_value = mock.Mock(
            alive=True, actor_name=""
        )
        rdv._logger = mock.Mock()

        def _join_peer_late() -> None:
            first_poll.wait(timeout=5.0)
            time.sleep(0.25)
            cm.join_connection_barrier(spec.name, spec.epoch, w1.get_name())

        joiner = threading.Thread(target=_join_peer_late, daemon=True)
        joiner.start()
        try:
            epoch, store, port, published = rdv.prepare_rendezvous(
                spec=spec,
                rank=0,
                worker_addresses=[w0, w1],
                on_stale_reset=lambda: None,
            )
        finally:
            joiner.join(timeout=5)

        assert epoch == spec.epoch
        assert store is not None and port > 0 and published is True
        # 1ms tight loop over 250ms would issue ~250 polls; capped backoff (1->50ms) stays tiny.
        assert 2 <= poll_calls < 30

    def test_connect_timeout_follows_rlinf_timeout(self, monkeypatch):
        """Rendezvous connect timeout tracks ``RLINF_TIMEOUT`` instead of a 30s cap."""
        from datetime import timedelta

        rdv = object.__new__(ClusterRendezvous)
        monkeypatch.delenv("RLINF_TIMEOUT", raising=False)
        assert rdv.connect_timeout == timedelta(minutes=180)
        assert rdv.connect_timeout == Cluster.get_collective_timeout()

        monkeypatch.setenv("RLINF_TIMEOUT", "7")
        assert rdv.connect_timeout == timedelta(minutes=7)
        assert rdv.connect_timeout == Cluster.get_collective_timeout()


class TestMasterPortLifecycleOnFailedInit:
    """Regression tests for ``master_port`` orphaning on failed connection init."""

    @staticmethod
    def _make_connection(
        rank: int,
        *,
        conn_name: str = "cg-test",
        world_size: int = 2,
    ) -> Connection:
        cur_addr = WorkerAddress("self", 0)
        peer_addr = WorkerAddress("peer", 0)
        worker_addresses = [cur_addr, peer_addr] if rank == 0 else [peer_addr, cur_addr]

        spec = ConnectionSpec(
            name=conn_name,
            peers=tuple(
                PeerSpec(
                    rank=idx,
                    name=addr.get_name(),
                    ip="127.0.0.1",
                    address=addr,
                )
                for idx, addr in enumerate(worker_addresses)
            ),
            master_addr="127.0.0.1",
        )
        conn_mgr = mock.Mock()
        conn_mgr.get_connection_epoch.return_value = 0
        conn_mgr.get_connection_barrier_count.return_value = world_size
        worker_mgr = mock.Mock()
        worker_mgr.get_worker_info.return_value = mock.Mock(alive=True)
        rdv = make_local_rendezvous(
            cur_worker_address=cur_addr,
            conn_manager=conn_mgr,
            worker_manager=worker_mgr,
            logger=mock.Mock(),
        )

        conn = Connection(
            spec=spec,
            rank=rank,
            name=conn_name,
            rendezvous=rdv,
            worker_addresses=worker_addresses,
            cur_worker_address=cur_addr,
            start_work_queues=False,
        )
        conn._transport = mock.Mock()
        conn._transport.is_initialized = False
        conn._transport.is_aborted = False
        conn._transport.is_broken = False
        return conn

    @staticmethod
    def _fake_tcp_store(port: int = 55555, world_size: int = 2):
        store = mock.Mock()
        store.port = port
        store.add.return_value = world_size
        return store

    def test_rank0_resets_master_port_on_success(self):
        """Preserves original behaviour — the port doesn't leak across connections."""
        conn = self._make_connection(rank=0)

        with mock.patch(
            "torch.distributed.TCPStore",
            return_value=self._fake_tcp_store(),
        ):
            conn._ensure_initialized()

        conn._rendezvous._conn_manager.set_master_port.assert_called_once_with(
            "cg-test", 55555, epoch=0
        )
        conn._rendezvous._conn_manager.reset_master_port.assert_called_once_with(
            "cg-test", expected_port=55555, epoch=0
        )
        conn._transport.init.assert_called_once()

    def test_rank0_resets_master_port_when_rendezvous_aborts(self):
        """Regression: the port must be released even if rendezvous raises."""
        conn = self._make_connection(rank=0)
        conn._rendezvous._conn_manager.get_connection_barrier_count.return_value = 0
        conn._rendezvous.raise_if_rendezvous_should_abort = mock.Mock(
            side_effect=TransportError("peer died during rendezvous")
        )

        with mock.patch(
            "torch.distributed.TCPStore",
            return_value=self._fake_tcp_store(),
        ):
            with pytest.raises(TransportError):
                conn._ensure_initialized()

        conn._rendezvous._conn_manager.set_master_port.assert_called_once_with(
            "cg-test", 55555, epoch=0
        )
        conn._rendezvous._conn_manager.reset_master_port.assert_called_once_with(
            "cg-test", expected_port=55555, epoch=0
        )
        conn._transport.init.assert_not_called()

    def test_rank0_resets_master_port_when_transport_init_raises(self):
        """Port must also be released if ``transport.init`` itself fails."""
        conn = self._make_connection(rank=0)
        conn._transport.init.side_effect = RuntimeError("nccl init failed")

        with mock.patch(
            "torch.distributed.TCPStore",
            return_value=self._fake_tcp_store(),
        ):
            with pytest.raises(TransportError, match="nccl init failed"):
                conn._ensure_initialized()

        conn._rendezvous._conn_manager.set_master_port.assert_called_once()
        conn._rendezvous._conn_manager.reset_master_port.assert_called_once_with(
            "cg-test", expected_port=55555, epoch=0
        )

    def test_rank0_does_not_reset_if_port_was_never_published(self):
        """A failure BEFORE ``set_master_port`` must not trigger a reset."""
        conn = self._make_connection(rank=0)

        with mock.patch(
            "torch.distributed.TCPStore",
            side_effect=RuntimeError("no free ports"),
        ):
            with pytest.raises(RuntimeError, match="no free ports"):
                conn._ensure_initialized()

        conn._rendezvous._conn_manager.set_master_port.assert_not_called()
        conn._rendezvous._conn_manager.reset_master_port.assert_not_called()

    def test_non_master_does_not_touch_master_port(self):
        """Only rank 0 owns the master-port lifecycle."""
        conn = self._make_connection(rank=1)
        conn._rendezvous._conn_manager.get_master_port.return_value = 55555

        with mock.patch(
            "torch.distributed.TCPStore",
            return_value=self._fake_tcp_store(),
        ):
            conn._ensure_initialized()

        conn._rendezvous._conn_manager.set_master_port.assert_not_called()
        conn._rendezvous._conn_manager.reset_master_port.assert_not_called()
        conn._transport.init.assert_called_once()


class TestCollectiveRecoveryAcrossRepeatedPeerCrashes:
    """End-to-end tests that a peer may crash several times and still deliver.

    Exercises both the ``_get_worker_info_safe`` alive-gate and the
    persistent ``_concerned_worker_map`` fixes together: the only way every
    message gets through is if (a) the receiver's new groups capture the
    live sender's ``unique_id`` so the stale-notification guard does not
    skip resets, AND (b) notifications keep firing on every incarnation's
    death, not just the first one.
    """

    @staticmethod
    def _launch_pair(cluster: Cluster, name_suffix: str):
        sender = FlakeyCollectiveSender.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=f"flakey_sender_{name_suffix}",
            max_restarts=-1,
            max_func_retries=-1,
        )
        receiver = CollectiveReceiver.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=f"collective_receiver_{name_suffix}",
        )
        return sender, receiver

    def test_single_crash_per_message_delivers_all(self, cluster: Cluster):
        """Baseline: one crash per message across several messages all succeed."""
        num_messages = 3
        fails_per_message = 1
        sender, receiver = self._launch_pair(cluster, "single_crash")
        with tempfile.TemporaryDirectory(
            prefix="rlinf-collective-recover-single-"
        ) as state_dir:
            try:
                for i in range(num_messages):
                    recv_work = receiver.execute_on(0).recv_message(
                        sender._worker_group_name, 0
                    )
                    send_work = sender.execute_on(0).send_message(
                        receiver._worker_group_name,
                        0,
                        i,
                        state_dir,
                        fails_per_message,
                    )
                    send_result = send_work.wait()[0]
                    recv_result = recv_work.wait()[0]

                    assert send_result["msg_idx"] == i
                    assert send_result["crashes_survived"] == fails_per_message
                    assert recv_result["received"]["msg_idx"] == i
                    assert (
                        recv_result["received"]["crashes_survived"] == fails_per_message
                    )
            finally:
                sender.shutdown()
                receiver.shutdown()

    def test_multiple_crashes_per_message_delivers_all(self, cluster: Cluster):
        """Regression: 2 crashes per message for several messages — the pattern
        that used to wedge the receiver on msg 2 with the stale-unique_id bug
        and/or on msg N with the popped-watcher bug."""
        num_messages = 4
        fails_per_message = 2
        sender, receiver = self._launch_pair(cluster, "multi_crash")
        with tempfile.TemporaryDirectory(
            prefix="rlinf-collective-recover-multi-"
        ) as state_dir:
            try:
                for i in range(num_messages):
                    recv_work = receiver.execute_on(0).recv_message(
                        sender._worker_group_name, 0
                    )
                    send_work = sender.execute_on(0).send_message(
                        receiver._worker_group_name,
                        0,
                        i,
                        state_dir,
                        fails_per_message,
                    )
                    send_result = send_work.wait()[0]
                    recv_result = recv_work.wait()[0]

                    assert send_result["msg_idx"] == i
                    assert send_result["crashes_survived"] == fails_per_message
                    assert recv_result["received"]["msg_idx"] == i
                    assert (
                        recv_result["received"]["crashes_survived"] == fails_per_message
                    )
                    assert recv_result["received"]["pid"] == send_result["pid"]
            finally:
                sender.shutdown()
                receiver.shutdown()


# ---------------------------------------------------------------------------
# GLOO shutdown leak tests
# ---------------------------------------------------------------------------


def _find_free_port() -> int:
    """Find a free TCP port on localhost."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _gloo_leak_worker(port: int, rank: int, cycle_ports: list[int]):
    """Subprocess worker for ``TestGlooShutdownCleansUp``.

    Performs N cycles of ``Transport.init`` + ``shutdown(peer_dead=True)``
    and asserts that no sockets/FDs leak across recovery cycles.
    Must be a module-level function so ``multiprocessing.spawn`` can pickle it.
    """
    from datetime import timedelta

    import torch.distributed as dist

    from rlinf.scheduler import Connection, ConnectionSpec, PeerSpec, Transport
    from rlinf.scheduler.hardware import AcceleratorType

    logger = logging.getLogger(f"transport_leak_worker_rank{rank}")
    spec = ConnectionSpec(
        name="test_transport_leak",
        peers=(
            PeerSpec(
                rank=0,
                name="test_transport_leak:0",
                ip="127.0.0.1",
                accelerator_type=AcceleratorType.NO_ACCEL,
                unique_id="u0",
            ),
            PeerSpec(
                rank=1,
                name="test_transport_leak:1",
                ip="127.0.0.1",
                accelerator_type=AcceleratorType.NO_ACCEL,
                unique_id="u1",
            ),
        ),
        master_addr="127.0.0.1",
    )
    del port
    for i, cycle_port in enumerate(cycle_ports):
        store = dist.TCPStore(
            host_name="127.0.0.1",
            port=cycle_port,
            world_size=2,
            is_master=(rank == 0),
            timeout=timedelta(seconds=15),
            wait_for_workers=True,
        )
        transport = Transport(
            rank=rank,
            num_channels=Connection.POOL_SIZE,
            spec=spec,
            logger=logger,
        )
        transport.init(
            store=store,
            timeout=timedelta(seconds=15),
            pg_group_name=f"test_transport_leak_cycle{i}",
        )
        cpu_plane = transport.cpu_plane
        assert len(cpu_plane._listen_socks) >= 1
        transport.shutdown(peer_dead=True)
        assert not transport.is_initialized
        assert len(cpu_plane._listen_socks) == 0
        assert len(cpu_plane._outgoing_conns) == 0
        assert len(cpu_plane._incoming_conns) == 0


class TestTransportShutdownCleansUp:
    """Verify that ``Transport.shutdown`` cleans up CPU sockets and aborts CCL PGs."""

    @staticmethod
    def _make_transport() -> Transport:
        from rlinf.scheduler.hardware import AcceleratorType

        spec = ConnectionSpec(
            name="test_transport_shutdown",
            peers=(
                PeerSpec(
                    rank=0,
                    name="test_transport_shutdown:0",
                    ip="127.0.0.1",
                    accelerator_type=AcceleratorType.NO_ACCEL,
                    unique_id="u0",
                ),
                PeerSpec(
                    rank=1,
                    name="test_transport_shutdown:1",
                    ip="127.0.0.1",
                    accelerator_type=AcceleratorType.NO_ACCEL,
                    unique_id="u1",
                ),
            ),
            master_addr="127.0.0.1",
        )
        return Transport(
            rank=0,
            num_channels=Connection.POOL_SIZE,
            spec=spec,
        )

    def test_shutdown_peer_dead_closes_cpu_and_aborts_accel_pgs(self):
        """``shutdown(peer_dead=True)`` closes CPU sockets and force-aborts CCL PGs."""
        from datetime import timedelta

        from rlinf.scheduler.hardware import AcceleratorType

        transport = self._make_transport()
        transport._is_initialized = True
        mock_cpu_plane = mock.MagicMock()
        transport._cpu_plane = mock_cpu_plane

        accel_plane = AccelPlane(
            rank=0,
            world_size=2,
            num_channels=1,
            group_name="test_accel",
            accel_type=AcceleratorType.NV_GPU,
            ccl_backend="nccl",
            store=None,
            timeout=timedelta(seconds=10),
        )
        mock_accel_pg = mock.MagicMock()
        accel_plane._created_groups = [mock_accel_pg]
        accel_plane._send_groups[0] = mock_accel_pg
        accel_plane._initialized = True
        transport._accel_plane = accel_plane

        with mock.patch.object(
            AccelPlane, "_force_unregister_process_group"
        ) as mock_force_unregister:
            transport.shutdown(peer_dead=True)

        mock_cpu_plane.close.assert_called_once()
        mock_force_unregister.assert_called_once_with(mock_accel_pg, "cuda")

    def test_shutdown_peer_alive_shuts_down_accel_pgs_cleanly(self):
        """``shutdown(peer_dead=False)`` cleanly shuts down CCL PGs without abort."""
        from datetime import timedelta

        from rlinf.scheduler.hardware import AcceleratorType

        transport = self._make_transport()
        transport._is_initialized = True
        mock_cpu_plane = mock.MagicMock()
        transport._cpu_plane = mock_cpu_plane

        accel_plane = AccelPlane(
            rank=0,
            world_size=2,
            num_channels=1,
            group_name="test_accel_clean",
            accel_type=AcceleratorType.NV_GPU,
            ccl_backend="nccl",
            store=None,
            timeout=timedelta(seconds=10),
        )
        mock_accel_pg = mock.MagicMock()
        accel_plane._created_groups = [mock_accel_pg]
        accel_plane._send_groups[0] = mock_accel_pg
        accel_plane._initialized = True
        transport._accel_plane = accel_plane

        with (
            mock.patch.object(
                AccelPlane, "_force_unregister_process_group"
            ) as mock_force_unregister,
            mock.patch.object(AccelPlane, "_unregister_c10d_entries") as mock_unreg,
        ):
            transport.shutdown(peer_dead=False)

        mock_cpu_plane.close.assert_called_once()
        mock_accel_pg.shutdown.assert_called_once()
        mock_unreg.assert_called_once_with(mock_accel_pg)
        mock_force_unregister.assert_not_called()

    def test_repeated_shutdown_does_not_leak_transport_resources(self):
        """After N cycles of init + shutdown(peer_dead=True), no CPU sockets leak."""
        import multiprocessing

        port = _find_free_port()
        num_cycles = 5
        cycle_ports = [_find_free_port() for _ in range(num_cycles)]
        ctx = multiprocessing.get_context("spawn")
        p0 = ctx.Process(target=_gloo_leak_worker, args=(port, 0, cycle_ports))
        p1 = ctx.Process(target=_gloo_leak_worker, args=(port, 1, cycle_ports))
        p0.start()
        p1.start()
        p0.join(timeout=60)
        p1.join(timeout=60)
        assert p0.exitcode == 0, f"Rank 0 exited with {p0.exitcode}"
        assert p1.exitcode == 0, f"Rank 1 exited with {p1.exitcode}"


class TestDynamicNodeJoinDiscovery:
    """Regression tests for multi-node dynamic node join in NodeManager/NodeProbe/Cluster."""

    @staticmethod
    def _make_node(
        node_rank: int,
        ray_id: str,
        node_ip: str,
        default_env_vars: dict[str, str] | None = None,
        env_vars: dict[str, str] | None = None,
    ):
        from rlinf.scheduler.cluster.node import NodeInfo
        from rlinf.scheduler.hardware import HardwareInfo, HardwareResource

        return NodeInfo(
            node_rank=node_rank,
            ray_id=ray_id,
            node_ip=node_ip,
            node_labels=[],
            num_cpus=8,
            hardware_resources=[
                HardwareResource(
                    type="Accelerator",
                    infos=[
                        HardwareInfo(type="Accelerator", model="NVIDIA_A100")
                        for _ in range(4)
                    ],
                )
            ],
            default_env_vars=dict(default_env_vars or {}),
            env_vars=dict(env_vars or {}),
            python_interpreter_path="/usr/bin/python3",
        )

    def test_node_manager_discovers_joined_node_beyond_initial_num_nodes(self):
        """NodeManager must discover nodes joining after startup even when requested_num_nodes > 0."""
        from types import SimpleNamespace

        from rlinf.scheduler.cluster import Cluster
        from rlinf.scheduler.manager.node_manager import NodeManager

        head = self._make_node(
            0,
            "node-head",
            "10.0.0.1",
            default_env_vars={"PATH": "/usr/bin"},
            env_vars={"PATH": "/usr/bin", "PYTHONPATH": "/driver/repo"},
        )
        joined = self._make_node(1, "node-new", "10.0.0.2")

        alive_nodes = [
            {"NodeID": "node-head", "Alive": True},
            {"NodeID": "node-startup-extra", "Alive": True},
        ]
        probe_calls: list[dict] = []

        class _FakeProbe:
            def __init__(
                self,
                cluster_num_nodes,
                cluster_cfg,
                existing_nodes=None,
                ignored_node_ids=None,
                head_env_vars=None,
            ):
                probe_calls.append(
                    {
                        "cluster_num_nodes": cluster_num_nodes,
                        "existing_nodes": existing_nodes,
                        "ignored_node_ids": set(ignored_node_ids or ()),
                        "head_env_vars": dict(head_env_vars or {}),
                    }
                )
                self.nodes = [head, joined]
                self.node_groups = []

        fake_lock_mgr = mock.MagicMock()

        with (
            mock.patch.object(NodeManager, "_start_monitor_thread"),
            mock.patch.object(
                Cluster, "get_alive_nodes", side_effect=lambda: list(alive_nodes)
            ),
            mock.patch("rlinf.scheduler.manager.node_manager.NodeProbe", _FakeProbe),
            mock.patch(
                "rlinf.scheduler.manager.node_manager.ray.get_runtime_context",
                return_value=SimpleNamespace(get_node_id=lambda: "node-head"),
            ),
        ):
            nm = NodeManager([head], [], None, requested_num_nodes=1)
            nm._device_lock_manager = fake_lock_mgr

            # Startup extra node stays ignored when membership has not changed.
            nm._refresh_nodes_if_needed()
            assert probe_calls == []

            # A newly joined physical node triggers discovery with cluster_num_nodes=0.
            alive_nodes.append({"NodeID": "node-new", "Alive": True})
            nm._refresh_nodes_if_needed()

        assert len(probe_calls) == 1
        assert probe_calls[0]["cluster_num_nodes"] == 0
        assert probe_calls[0]["ignored_node_ids"] == {"node-startup-extra"}
        assert probe_calls[0]["head_env_vars"]["PYTHONPATH"] == "/driver/repo"
        nodes, _, _ = nm.get_nodes()
        assert [n.ray_id for n in nodes] == ["node-head", "node-new"]
        fake_lock_mgr.ensure_capacity.assert_called_once_with(8)

    def test_node_probe_strips_manager_env_and_preserves_head_env_vars(self):
        """NodeProbe invoked from NodeManager must strip Manager.ENV_LIST from default_env_vars."""
        from types import SimpleNamespace

        from rlinf.scheduler.cluster import Cluster
        from rlinf.scheduler.cluster.node import NodeProbe, _RemoteNodeProbe
        from rlinf.scheduler.manager.manager import Manager

        head_id = "a" * 56
        ignored_id = "b" * 56
        new_id = "c" * 56

        head_node = self._make_node(
            0,
            head_id,
            "10.0.0.1",
            default_env_vars={
                "PATH": "/usr/bin",
                "CLUSTER_NAMESPACE": "rlinf",
                "RAY_ADDRESS": "10.0.0.1:6379",
            },
        )
        new_node = self._make_node(
            1,
            new_id,
            "10.0.0.2",
            default_env_vars={
                "PATH": "/usr/bin",
                "CLUSTER_NAMESPACE": "rlinf",
                "RAY_ADDRESS": "10.0.0.1:6379",
                "RLINF_NODE_RANK": "1",
            },
        )

        fake_probes = [mock.MagicMock(name="probe0"), mock.MagicMock(name="probe1")]
        probe_iter = iter(fake_probes)
        remote_cls = mock.MagicMock()
        remote_cls.options.return_value.remote.side_effect = lambda *a, **kw: next(
            probe_iter
        )

        with (
            mock.patch(
                "rlinf.scheduler.cluster.node.ray.is_initialized",
                return_value=True,
            ),
            mock.patch.object(
                Cluster,
                "get_alive_nodes",
                return_value=[
                    {"NodeID": head_id, "Alive": True},
                    {"NodeID": ignored_id, "Alive": True},
                    {"NodeID": new_id, "Alive": True},
                ],
            ),
            mock.patch(
                "rlinf.scheduler.cluster.node._RemoteNodeProbe",
                remote_cls,
            ),
            mock.patch(
                "rlinf.scheduler.cluster.node.ray.get",
                return_value=[head_node, new_node],
            ),
            mock.patch("rlinf.scheduler.cluster.node.ray.kill"),
            mock.patch(
                "rlinf.scheduler.cluster.node.ray.get_runtime_context",
                return_value=SimpleNamespace(get_node_id=lambda: head_id),
            ),
        ):
            probe = NodeProbe(
                0,
                None,
                ignored_node_ids={ignored_id},
                head_env_vars={"PATH": "/usr/bin", "PYTHONPATH": "/shared/repo"},
            )

        assert _RemoteNodeProbe is not None
        assert len(probe.nodes) == 2
        for node in probe.nodes:
            for key in Manager.ENV_LIST:
                assert key not in node.default_env_vars
            assert node.env_vars.get("PYTHONPATH") == "/shared/repo"

    def test_cluster_allocate_retains_explicit_env_vars_matching_default(self):
        """Cluster.allocate must keep explicitly passed env_vars even if default_env_vars matches."""
        from rlinf.scheduler.cluster import Cluster, NodeGroupInfo

        node = self._make_node(
            1,
            "c" * 56,
            "10.0.0.2",
            default_env_vars={
                "CLUSTER_NAMESPACE": "rlinf",
                "RAY_ADDRESS": "10.0.0.1:6379",
                "UNCHANGED_VAR": "same",
            },
            env_vars={
                "CLUSTER_NAMESPACE": "rlinf",
                "RAY_ADDRESS": "10.0.0.1:6379",
                "UNCHANGED_VAR": "same",
            },
        )
        node_group = NodeGroupInfo(
            label=NodeGroupInfo.DEFAULT_GROUP_LABEL,
            nodes=[node],
            hardware_type="Accelerator",
        )
        cluster = object.__new__(Cluster)
        cluster._node_manager = mock.MagicMock()
        cluster._node_manager.get_nodes.return_value = ([node], [node_group], None)
        cluster._runtime_code_sync_strip_roots = ()
        cluster._ray_code_sync_fragment = None
        cluster._distributed_log_collector = None

        captured_options: dict = {}

        class _FakeRemoteCls:
            def options(self, **kwargs):
                captured_options.update(kwargs)
                return self

            def remote(self, *args, **kwargs):
                return "fake-actor"

        with mock.patch(
            "rlinf.scheduler.cluster.cluster.ray.remote",
            return_value=_FakeRemoteCls(),
        ):
            cluster.allocate(
                cls=object,
                worker_name="RolloutGroup:1",
                worker_rank=1,
                node_rank=1,
                max_concurrency=None,
                env_vars={
                    "CLUSTER_NAMESPACE": "rlinf",
                    "RAY_ADDRESS": "10.0.0.1:6379",
                },
                node_group_label=NodeGroupInfo.DEFAULT_GROUP_LABEL,
                disable_distributed_log=True,
                cls_args=(),
                cls_kwargs={},
            )

        sent_env = captured_options["runtime_env"]["env_vars"]
        assert sent_env["CLUSTER_NAMESPACE"] == "rlinf"
        assert sent_env["RAY_ADDRESS"] == "10.0.0.1:6379"
        assert "UNCHANGED_VAR" not in sent_env

    def test_worker_repr_safe_before_init_completes(self):
        """Worker.__repr__ must not raise AttributeError when init fails early."""
        bare_worker = Worker.__new__(Worker)
        assert repr(bare_worker) == "Worker(rank=?)"

    def test_allocate_with_python_interpreter_override_uses_live_node_count(self):
        """Cluster.allocate with python_interpreter_path must not fail on removed _num_nodes."""
        import sys

        from rlinf.scheduler.cluster.node import NodeGroupInfo

        node = self._make_node(0, "a" * 56, "10.0.0.1")
        node_group = NodeGroupInfo(
            label=NodeGroupInfo.DEFAULT_GROUP_LABEL,
            nodes=[node],
            hardware_type="Accelerator",
        )
        cluster = object.__new__(Cluster)
        cluster._node_manager = mock.MagicMock()
        cluster._node_manager.get_nodes.return_value = ([node], [node_group], None)
        cluster._runtime_code_sync_strip_roots = ()
        cluster._ray_code_sync_fragment = None
        cluster._distributed_log_collector = None

        captured_options: dict = {}

        class _FakeRemoteCls:
            def options(self, **kwargs):
                captured_options.update(kwargs)
                return self

            def remote(self, *args, **kwargs):
                return "fake-actor"

        with mock.patch(
            "rlinf.scheduler.cluster.cluster.ray.remote",
            return_value=_FakeRemoteCls(),
        ):
            cluster.allocate(
                cls=object,
                worker_name="EnvGroup:0",
                worker_rank=0,
                node_rank=0,
                max_concurrency=None,
                env_vars={},
                node_group_label=NodeGroupInfo.DEFAULT_GROUP_LABEL,
                disable_distributed_log=True,
                cls_args=(),
                cls_kwargs={},
                python_interpreter_path=sys.executable,
            )

        assert captured_options["runtime_env"]["py_executable"] == os.path.abspath(
            sys.executable
        )

    def test_merge_node_snapshots_auto_rank_does_not_steal_dead_rank(self):
        """Auto-ranked new nodes append at next_rank so surviving accelerator ranks stay stable."""
        import copy

        from rlinf.scheduler.cluster.node import NodeGroupInfo, NodeProbe
        from rlinf.scheduler.hardware import Accelerator, HardwareInfo, HardwareResource

        def make_gpu_node(rank: int, ray_id: str, ip: str, num_gpus: int):
            node = self._make_node(rank, ray_id, ip)
            node.hardware_resources = [
                HardwareResource(
                    type=Accelerator.HW_TYPE,
                    infos=[
                        HardwareInfo(type=Accelerator.HW_TYPE, model="A100")
                        for _ in range(num_gpus)
                    ],
                )
            ]
            return node

        prev = [
            make_gpu_node(0, "r0", "10.0.0.1", 8),
            make_gpu_node(1, "r1", "10.0.0.2", 8),
            make_gpu_node(2, "r2", "10.0.0.3", 8),
        ]
        ref1 = [
            make_gpu_node(0, "r0", "10.0.0.1", 8),
            make_gpu_node(1, "r2", "10.0.0.3", 8),
        ]
        m1, _ = NodeProbe.merge_node_snapshots(
            copy.deepcopy(prev),
            ref1,
            [NodeGroupInfo(label=NodeGroupInfo.DEFAULT_GROUP_LABEL, nodes=ref1)],
            match_by_rank=False,
        )

        # New 4-GPU node sorts before 10.0.0.3 by IP and gets provisional rank 1.
        ref2 = [
            make_gpu_node(0, "r0", "10.0.0.1", 8),
            make_gpu_node(1, "r3", "10.0.0.25", 4),
            make_gpu_node(2, "r2", "10.0.0.3", 8),
        ]
        m2, _ = NodeProbe.merge_node_snapshots(
            copy.deepcopy(m1),
            ref2,
            [NodeGroupInfo(label=NodeGroupInfo.DEFAULT_GROUP_LABEL, nodes=ref2)],
            match_by_rank=False,
        )

        by_ip = {n.node_ip: n for n in m2}
        assert by_ip["10.0.0.2"].node_rank == 1 and not by_ip["10.0.0.2"].alive
        assert by_ip["10.0.0.3"].node_rank == 2 and by_ip["10.0.0.3"].alive
        assert by_ip["10.0.0.25"].node_rank == 3 and by_ip["10.0.0.25"].alive

        # Explicit RLINF_NODE_RANK replacement still reclaims its configured rank.
        m3, _ = NodeProbe.merge_node_snapshots(
            copy.deepcopy(m1),
            [
                make_gpu_node(0, "r0", "10.0.0.1", 8),
                make_gpu_node(1, "r3", "10.0.0.25", 8),
                make_gpu_node(2, "r2", "10.0.0.3", 8),
            ],
            [NodeGroupInfo(label=NodeGroupInfo.DEFAULT_GROUP_LABEL, nodes=ref2)],
            match_by_rank=True,
        )
        by_ip_explicit = {n.node_ip: n for n in m3}
        assert by_ip_explicit["10.0.0.25"].node_rank == 1

    def test_merge_node_snapshots_same_ip_preserves_ray_id_ranks(self):
        """Multi-node clusters sharing an IP must preserve alive nodes by ray_id."""
        import copy

        from rlinf.scheduler.cluster.node import NodeGroupInfo, NodeProbe

        prev = [
            self._make_node(0, "ray-0", "10.0.0.1"),
            self._make_node(1, "ray-1", "10.0.0.1"),
        ]
        # Node 2 joins on the same IP with explicit RLINF_NODE_RANK=2.
        ref_join = [
            self._make_node(0, "ray-0", "10.0.0.1"),
            self._make_node(1, "ray-1", "10.0.0.1"),
            self._make_node(2, "ray-2", "10.0.0.1"),
        ]
        merged, _ = NodeProbe.merge_node_snapshots(
            copy.deepcopy(prev),
            ref_join,
            [NodeGroupInfo(label=NodeGroupInfo.DEFAULT_GROUP_LABEL, nodes=ref_join)],
            match_by_rank=True,
        )
        assert [(n.node_rank, n.ray_id, n.alive) for n in merged] == [
            (0, "ray-0", True),
            (1, "ray-1", True),
            (2, "ray-2", True),
        ]

        # Node 1 dies, then rejoins with a new ray_id and explicit RLINF_NODE_RANK=1.
        ref_dead = [
            self._make_node(0, "ray-0", "10.0.0.1"),
            self._make_node(2, "ray-2", "10.0.0.1"),
        ]
        after_death, _ = NodeProbe.merge_node_snapshots(
            copy.deepcopy(merged),
            ref_dead,
            [NodeGroupInfo(label=NodeGroupInfo.DEFAULT_GROUP_LABEL, nodes=ref_dead)],
            match_by_rank=True,
        )
        assert [(n.node_rank, n.ray_id, n.alive) for n in after_death] == [
            (0, "ray-0", True),
            (1, "ray-1", False),
            (2, "ray-2", True),
        ]

        ref_rejoin = [
            self._make_node(0, "ray-0", "10.0.0.1"),
            self._make_node(1, "ray-1-new", "10.0.0.1"),
            self._make_node(2, "ray-2", "10.0.0.1"),
        ]
        after_rejoin, _ = NodeProbe.merge_node_snapshots(
            copy.deepcopy(after_death),
            ref_rejoin,
            [NodeGroupInfo(label=NodeGroupInfo.DEFAULT_GROUP_LABEL, nodes=ref_rejoin)],
            match_by_rank=True,
        )
        assert [(n.node_rank, n.ray_id, n.alive) for n in after_rejoin] == [
            (0, "ray-0", True),
            (1, "ray-1-new", True),
            (2, "ray-2", True),
        ]

    def test_check_worker_alive_falls_back_to_get_actor_without_dashboard(self):
        """check_worker_alive must detect dead actors via GCS even when dashboard is off."""
        with (
            mock.patch(
                "ray.util.state.list_actors",
                side_effect=RuntimeError("dashboard unavailable"),
            ),
            mock.patch("ray.get_actor", return_value=mock.Mock()),
        ):
            assert Worker.check_worker_alive("group:0") is True

        with (
            mock.patch(
                "ray.util.state.list_actors",
                side_effect=RuntimeError("dashboard unavailable"),
            ),
            mock.patch("ray.get_actor", side_effect=ValueError("not found")),
        ):
            assert Worker.check_worker_alive("group:0") is False

    def test_gpu_force_unregister_allows_recreating_real_nccl_process_group(self):
        """AccelPlane._force_unregister_process_group must cleanly allow same-name recreate."""
        from datetime import timedelta

        import torch
        import torch.distributed as dist

        if not torch.cuda.is_available():
            pytest.skip("CUDA required for real NCCL process group test")

        nccl_pg = AccelPlane.create_process_group(
            backend="nccl",
            store=dist.HashStore(),
            rank=0,
            world_size=1,
            group_name="test_accel_force_unreg_nccl",
            timeout=timedelta(seconds=5),
        )
        AccelPlane._force_unregister_process_group(nccl_pg, "cuda")
        # Recreating the same name must succeed once unregistered.
        nccl_pg_recreated = AccelPlane.create_process_group(
            backend="nccl",
            store=dist.HashStore(),
            rank=0,
            world_size=1,
            group_name="test_accel_force_unreg_nccl",
            timeout=timedelta(seconds=5),
        )
        AccelPlane._force_unregister_process_group(nccl_pg_recreated, "cuda")

    def test_worker_update_state_preserves_node_port(self):
        """Worker._setup_worker_info must keep node_port stable across update_state."""
        worker = Worker.__new__(Worker)
        worker._actor = object()
        worker._is_ray_actor = True
        worker._worker_name = "grp:0"
        worker._worker_address = WorkerAddress("grp", 0)
        worker._rank = 0
        worker._world_size = 1
        worker._cluster_node_rank = 0
        worker._accelerator_type = "NO_ACCEL"
        worker._accelerator_model = ""
        worker._local_accelerator_rank = -1
        worker.global_accelerator_ids = []
        worker._local_hardware_ranks = []
        worker._unique_id = "uid0"
        worker._auto_recovery = False
        worker._generation = 1
        worker._node_port = None
        worker._node_group = mock.MagicMock()
        worker._node_group.get_hardware_infos.return_value = []
        worker.acquire_free_port = mock.MagicMock(side_effect=[40001, 40002])

        with mock.patch("ray.util.get_node_ip_address", return_value="127.0.0.1"):
            worker._setup_worker_info()
            first_port = worker._worker_info.node_port
            worker._world_size = 2
            worker._setup_worker_info()
            second_port = worker._worker_info.node_port

        assert first_port == 40001
        assert second_port == 40001
        assert worker.acquire_free_port.call_count == 1

    def test_connection_work_queue_discard_no_drop_when_thread_exits_after_join(self):
        """discard_and_shutdown must return queued items if thread exits before lock acquisition."""
        import logging

        wq = ConnectionWorkQueue(
            ConnectionWorkQueue.SEND,
            logging.getLogger("test_wq"),
            has_accelerator=False,
        )
        started = threading.Event()
        release = threading.Event()

        def blocking_op():
            started.set()
            release.wait(timeout=5.0)

        wq.enqueue(AsyncFuncWork(blocking_op), 0)
        assert started.wait(timeout=5.0)
        pending_work = AsyncFuncWork(lambda: None)
        wq.enqueue(pending_work, 1)

        orig_join = wq._thread.join

        def release_during_join(timeout=None):
            release.set()
            orig_join(timeout=5.0)

        wq._thread.join = release_during_join
        done, returned = wq.discard_and_shutdown(
            timeout=0.01, return_pending_on_timeout=True
        )
        assert done is True
        assert [comm_id for _, comm_id, _ in returned] == [1]

    def test_reset_master_port_respects_expected_port(self):
        """Conditional reset_master_port must not clear a port published by a newer epoch."""
        cm = ConnectionManager()
        p0 = PeerSpec(
            rank=0,
            name="g:0",
            ip="127.0.0.1",
            unique_id="u0",
            address=WorkerAddress("g", 0),
        )
        cm.register_connection(ConnectionSpec("cg", (p0,), "127.0.0.1"))
        cm.set_master_port("cg", 22222)

        cm.reset_master_port("cg", expected_port=11111)
        assert cm.get_master_port("cg") == 22222

        cm.reset_master_port("cg", expected_port=22222)
        assert cm.get_master_port("cg") is None

    def test_wait_for_results_unexpected_error_respects_failover_false(self):
        """Unexpected errors in _wait_for_results must not send SIGUSR1 when failover=False."""
        from rlinf.scheduler.worker.worker_group import WorkerGroup

        group = WorkerGroup(Worker, (), {})
        with (
            mock.patch.object(
                WorkerGroupFuncResult, "_handle_unrecoverable_failure"
            ) as failover_mock,
            mock.patch(
                "rlinf.scheduler.worker.worker_group.ray.wait",
                side_effect=RuntimeError("unexpected wait crash"),
            ),
        ):
            res = WorkerGroupFuncResult(
                group,
                {0: object()},
                "fn",
                "Worker",
                [0],
                (),
                {},
                0,
                0,
                failover=False,
            )
            with pytest.raises(RuntimeError, match="unexpected wait crash"):
                res.wait()
            failover_mock.assert_not_called()

    def test_on_concerned_worker_death_returns_removed_groups_dict(self):
        """on_concerned_worker_death must return a summary dict on the reset path."""
        worker = Worker.__new__(Worker)
        worker._comm_lock = _TrackedRLock()
        worker._death_handler_lock = threading.Lock()
        worker._pending_death_peers = {}
        worker._handled_dead_unique_ids = {}
        worker.log_debug = mock.MagicMock()

        dead_addr = WorkerAddress("peer", 1)
        fake_conn = mock.MagicMock()
        fake_conn._worker_addresses = [WorkerAddress("self", 0), dead_addr]
        fake_conn.get_child_sub_groups.return_value = []
        fake_conn._spec = mock.MagicMock(
            peers=[mock.MagicMock(address=dead_addr, unique_id="dead-uid")]
        )
        worker._rendezvous = mock.MagicMock()
        worker._rendezvous._name_conn_map = {"cg-self-peer": fake_conn}
        worker._rendezvous.snapshot_local_connections.return_value = [
            ("cg-self-peer", fake_conn)
        ]

        fake_cm = mock.MagicMock()
        with mock.patch(
            "rlinf.scheduler.manager.ConnectionManager.get_proxy",
            return_value=fake_cm,
        ):
            ret = worker.on_concerned_worker_death(dead_addr, dead_unique_id="dead-uid")

        assert ret == {
            "dead_worker_address": "peer:1",
            "removed_groups": ["cg-self-peer"],
        }

    def test_concurrent_ensure_initialized_runs_single_rendezvous(self):
        """Concurrent queue threads must serialize _ensure_initialized so only one TCPStore is bound."""
        conn = TestMasterPortLifecycleOnFailedInit._make_connection(rank=0)
        entered_init = threading.Event()
        release_init = threading.Event()

        def slow_transport_init(**_kwargs):
            entered_init.set()
            assert release_init.wait(timeout=5.0)
            conn._transport.is_initialized = True

        conn._transport.init.side_effect = slow_transport_init
        errors: list[BaseException] = []

        def run_init():
            try:
                conn._ensure_initialized()
            except BaseException as exc:
                errors.append(exc)

        with mock.patch(
            "torch.distributed.TCPStore",
            side_effect=lambda **_kw: (
                TestMasterPortLifecycleOnFailedInit._fake_tcp_store()
            ),
        ) as store_cls:
            t1 = threading.Thread(target=run_init)
            t1.start()
            assert entered_init.wait(timeout=5.0)

            t2_started = threading.Event()
            t2 = threading.Thread(target=lambda: (t2_started.set(), run_init()))
            t2.start()
            assert t2_started.wait(timeout=2.0)
            # Let t2 contend on _init_lock while t1 is blocked inside init.
            threading.Event().wait(0.05)
            release_init.set()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)

        assert not errors
        assert store_cls.call_count == 1
        assert conn._rendezvous._conn_manager.set_master_port.call_count == 1
        assert conn._transport.init.call_count == 1
        assert conn._initialized_epoch == 0

    def test_check_connection_liveness_resets_on_epoch_advance(self):
        """Alive peer with an advanced connection epoch must still trigger local reset."""
        worker = Worker.__new__(Worker)
        worker._comm_lock = _TrackedRLock()
        worker._self_dispatch_lock = threading.Lock()
        worker._self_dispatched_groups = set()
        worker._worker_address = WorkerAddress("self", 0)
        peer_addr = WorkerAddress("peer", 0)

        fake_conn = mock.MagicMock()
        fake_conn._initialized_epoch = 0
        fake_conn._transport = mock.MagicMock(is_broken=False, is_aborted=False)
        fake_conn.is_transport_broken.side_effect = lambda: bool(
            fake_conn._transport.is_broken or fake_conn._transport.is_aborted
        )
        fake_conn._spec = mock.MagicMock(
            peers=[
                mock.MagicMock(address=worker._worker_address, unique_id="u-self"),
                mock.MagicMock(address=peer_addr, unique_id="u-peer"),
            ]
        )
        worker._rendezvous = mock.MagicMock()
        worker._rendezvous.get_local_connection.return_value = fake_conn
        worker._worker_manager = mock.MagicMock()
        worker._worker_manager.get_worker_info.return_value = mock.MagicMock(
            alive=True, actor_name="peer:0", unique_id="u-peer"
        )

        with mock.patch.object(Worker, "check_worker_alive", return_value=True):
            # Matching epoch and healthy transport: no reset.
            worker._rendezvous.connection_manager.get_connection_epoch.return_value = 0
            worker.check_connection_liveness("cg-self-peer")
            fake_conn.reset_on_failure.assert_not_called()

            # Peer advanced epoch after transient init/transport failure: reset locally.
            worker._rendezvous.connection_manager.get_connection_epoch.return_value = 1
            worker.check_connection_liveness("cg-self-peer")
            fake_conn.reset_on_failure.assert_called_once_with(peer_dead=True)
            worker._rendezvous.advance_epoch.assert_not_called()

            # Matching epoch but permanently broken local CPU socket: advance epoch and reset.
            fake_conn.reset_on_failure.reset_mock()
            fake_conn._transport.is_broken = True
            worker._rendezvous.connection_manager.get_connection_epoch.return_value = 0
            worker.check_connection_liveness("cg-self-peer")
            worker._rendezvous.advance_epoch.assert_called_once_with(
                "cg-self-peer", expected_epoch=0
            )
            fake_conn.reset_on_failure.assert_called_once_with(peer_dead=True)

    def test_master_port_epoch_isolation_and_clearing(self):
        """Advancing epoch clears master_port and fences cross-epoch reads/writes."""
        cm = ConnectionManager()
        p0 = PeerSpec(
            rank=0,
            name="g:0",
            ip="127.0.0.1",
            unique_id="u0",
            address=WorkerAddress("g", 0),
        )
        spec = cm.register_connection(ConnectionSpec("cg", (p0,), "127.0.0.1"))
        assert spec.epoch == 1
        cm.set_master_port("cg", 31001, epoch=1)
        assert cm.get_master_port("cg", expected_epoch=1) == 31001
        assert cm.get_master_port("cg", expected_epoch=2) is None

        new_epoch = cm.advance_connection_epoch("cg")
        assert new_epoch == 2
        assert cm.get_master_port("cg") is None

        with pytest.raises(ValueError, match="epoch mismatch"):
            cm.set_master_port("cg", 31002, epoch=1)

        cm.set_master_port("cg", 31003, epoch=2)
        assert cm.get_master_port("cg", expected_epoch=1) is None
        assert cm.get_master_port("cg", expected_epoch=2) == 31003

    def test_wait_idle_unblocks_on_abort_for_dead_peer_and_close(self):
        """wait_idle must raise TransportError on abort_for_dead_peer and RuntimeError on close."""
        conn = Connection(
            spec=None,
            name="cg-wait-idle",
            start_work_queues=True,
        )
        wq = conn._send_work_queues[0]
        started = threading.Event()
        release = threading.Event()

        def blocking_op():
            started.set()
            release.wait(timeout=5.0)

        wq.enqueue(AsyncFuncWork(blocking_op), comm_id=0)
        assert started.wait(timeout=2.0)

        wait_exc: list[BaseException] = []
        waiter_started = threading.Event()

        def run_wait():
            waiter_started.set()
            try:
                wq.wait_idle()
            except BaseException as exc:
                wait_exc.append(exc)

        waiter = threading.Thread(target=run_wait, daemon=True)
        waiter.start()
        assert waiter_started.wait(timeout=2.0)
        threading.Event().wait(0.02)
        conn.abort_for_dead_peer()
        waiter.join(timeout=2.0)
        release.set()

        assert not waiter.is_alive()
        assert len(wait_exc) == 1 and isinstance(wait_exc[0], TransportError)

        conn.close(peer_dead=True)
        with pytest.raises(RuntimeError, match="closed"):
            wq.wait_idle()

    def test_close_all_local_connections_closes_without_respawning_queues(self):
        """Worker shutdown must permanently close connections rather than respawning queues."""
        conn = Connection(spec=None, name="cg-close-all", start_work_queues=True)
        old_threads = [
            q._thread
            for q in (
                *conn._send_work_queues,
                *conn._recv_work_queues,
                *conn._collective_work_queues,
            )
        ]
        rdv = make_local_rendezvous(
            cur_worker_address=WorkerAddress("self", 0),
            conn_manager=ConnectionManager(),
            worker_manager=WorkerManager(start_liveness_thread=False),
        )
        rdv._name_conn_map = {"cg-close-all": conn}

        rdv.close_all_local_connections(peer_dead=True)

        assert rdv._name_conn_map == {}
        assert conn._closed is True
        assert all(not t.is_alive() for t in old_threads)
        # No replacement queues or threads were created; old queues were released.
        assert conn._send_work_queues == []
        assert conn._recv_work_queues == []
        assert conn._collective_work_queues == []

    def test_stale_cached_spec_reresolves_and_reset_gen_fences_init(self):
        """Stale cached specs must re-resolve instead of skipping freshness/epoch checks."""
        cm = ConnectionManager()
        cur_addr = WorkerAddress("self", 0)
        peer_addr = WorkerAddress("peer", 0)
        addrs = [cur_addr, peer_addr]

        stale_spec = cm.register_connection(
            ConnectionSpec(
                name="cg-stale",
                peers=(
                    PeerSpec(
                        0,
                        cur_addr.get_name(),
                        "127.0.0.1",
                        unique_id="u-self",
                        address=cur_addr,
                    ),
                    PeerSpec(
                        1,
                        peer_addr.get_name(),
                        "127.0.0.1",
                        unique_id="u-old",
                        address=peer_addr,
                    ),
                ),
                master_addr="127.0.0.1",
            )
        )
        fresh_spec = cm.register_connection(
            ConnectionSpec(
                name="cg-stale",
                peers=(
                    PeerSpec(
                        0,
                        cur_addr.get_name(),
                        "127.0.0.1",
                        unique_id="u-self",
                        address=cur_addr,
                    ),
                    PeerSpec(
                        1,
                        peer_addr.get_name(),
                        "127.0.0.1",
                        unique_id="u-new",
                        address=peer_addr,
                    ),
                ),
                master_addr="127.0.0.1",
            )
        )
        assert fresh_spec.epoch == 2 and stale_spec.epoch == 1

        worker_mgr = mock.Mock()
        worker_mgr.get_worker_info.side_effect = lambda addr, **_kw: mock.Mock(
            alive=True,
            unique_id="u-self" if addr == cur_addr else "u-new",
        )
        rdv = make_local_rendezvous(
            cur_worker_address=cur_addr,
            conn_manager=cm,
            worker_manager=worker_mgr,
            logger=mock.Mock(),
        )

        conn = Connection(
            spec=stale_spec,
            rank=0,
            name="cg-stale",
            rendezvous=rdv,
            worker_addresses=addrs,
            cur_worker_address=cur_addr,
            start_work_queues=False,
        )
        cm.join_connection_barrier("cg-stale", 2, peer_addr.get_name())

        with (
            mock.patch(
                "torch.distributed.TCPStore",
                return_value=TestMasterPortLifecycleOnFailedInit._fake_tcp_store(),
            ),
            mock.patch.object(Transport, "init", return_value=None),
        ):
            conn._ensure_initialized()

        assert conn.spec is not None
        assert conn.spec.epoch == 2
        assert conn.spec.peers[1].unique_id == "u-new"

        # Reset generation fence: concurrent abort_for_dead_peer during resolve_spec
        # must prevent _ensure_initialized from binding the resolved spec.
        conn2 = Connection(
            spec=None,
            rank=0,
            name="cg-stale",
            rendezvous=rdv,
            worker_addresses=addrs,
            cur_worker_address=cur_addr,
            start_work_queues=False,
        )
        orig_resolve = rdv.resolve_spec

        def resolve_with_concurrent_abort(name, worker_addresses, **_kwargs):
            res = orig_resolve(name, worker_addresses)
            conn2.abort_for_dead_peer()
            return res

        rdv.resolve_spec = resolve_with_concurrent_abort
        with pytest.raises(TransportError, match="reset during spec resolution"):
            conn2._ensure_initialized()
        assert conn2.spec is None

    def test_worker_address_numeric_sort_for_multi_digit_ranks(self):
        """Peer lookup and retry naming must use numeric WorkerAddress ordering."""
        a2 = WorkerAddress("rollout", 2)
        a10 = WorkerAddress("rollout", 10)
        assert sorted([a10, a2]) == [a2, a10]

        worker = Worker.__new__(Worker)
        worker._worker_address = a10
        captured: list[list[WorkerAddress]] = []
        worker._get_or_create_connection = lambda addrs, force_recreate=False: (
            captured.append(list(addrs))
        )
        worker._get_peer_connection(a2)
        assert captured == [[a2, a10]]

        worker._comm_lock = _TrackedRLock()
        worker._death_handler_lock = threading.Lock()
        worker._pending_death_peers = {}
        worker._worker_manager = None
        dispatched: list[str] = []
        worker._self_dispatch_dead_peer_check = dispatched.append
        worker.log_warning = mock.Mock()
        attempts = {"n": 0}

        def op():
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise TransportError("transient")
            return "ok"

        assert worker._run_connection_op_with_retry([a10, a2], op) == "ok"
        assert dispatched == [ClusterRendezvous.default_name([a2, a10])]

    def test_async_func_work_retry_preserves_chained_then_work(self):
        """Retrying AsyncFuncWork must preserve callbacks registered via .then()."""
        attempts = {"n": 0}
        chained: list[str] = []

        def flaky():
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise TransportError("retry once")
            return "done"

        work = AsyncFuncWork(
            flaky,
            should_retry=True,
            retry_exception=TransportError,
            retry_time=0.001,
        )
        next_work = work.then(lambda: chained.append("ran") or "chained")
        work(None)
        assert work.wait() == "done"
        assert next_work.wait() == "chained"
        assert chained == ["ran"]
        assert work.get_next_work() is next_work

    def test_advance_connection_epoch_updates_stored_spec_and_fences_expected_epoch(
        self,
    ):
        """In-place advance_connection_epoch must keep stored spec.epoch in sync and honor expected_epoch."""
        cm = ConnectionManager()
        p0 = PeerSpec(
            0, "a:0", "127.0.0.1", unique_id="u0", address=WorkerAddress("a", 0)
        )
        p1 = PeerSpec(
            1, "b:0", "127.0.0.1", unique_id="u1", address=WorkerAddress("b", 0)
        )
        old_spec = cm.register_connection(
            ConnectionSpec("cg-ab", (p0, p1), "127.0.0.1")
        )
        assert old_spec.epoch == 1
        cm.set_master_port("cg-ab", 41001, epoch=1)

        # Stale expected_epoch is a no-op.
        assert cm.advance_connection_epoch("cg-ab", expected_epoch=99) == 1
        assert cm.get_master_port("cg-ab", expected_epoch=1) == 41001

        # Matching expected_epoch advances both epoch and stored spec.epoch while leaving old_spec immutable.
        new_epoch = cm.advance_connection_epoch("cg-ab", expected_epoch=1)
        assert new_epoch == 2
        assert old_spec.epoch == 1
        stored = cm.get_connection("cg-ab")
        assert stored is not None and stored.epoch == 2
        assert stored.master_port is None
        assert cm.get_master_port("cg-ab") is None

    def test_abort_for_dead_peer_handles_self_subconn_and_preserves_surviving_subconn(
        self,
    ):
        """2-rank self sub-connections must not recurse, and healthy surviving N>=3 sub-connections must stay intact."""
        a = WorkerAddress("w", 0)
        b = WorkerAddress("w", 1)
        c = WorkerAddress("w", 2)

        # 1. 2-rank self-returning factory must not create recursion on abort_for_dead_peer.
        spec_ab = ConnectionSpec(
            "cg-w:0-w:1",
            (
                PeerSpec(0, a.get_name(), "127.0.0.1", unique_id="ua", address=a),
                PeerSpec(1, b.get_name(), "127.0.0.1", unique_id="ub", address=b),
            ),
            "127.0.0.1",
        )
        conn_ab = Connection(
            spec=spec_ab,
            rank=0,
            name="cg-w:0-w:1",
            worker_addresses=[a, b],
            cur_worker_address=a,
            start_work_queues=True,
        )
        conn_ab._sub_connection_factory = lambda _addrs, **_kwargs: conn_ab
        try:
            assert conn_ab._get_or_create_sub_connection(0, 1) is conn_ab
            # Even if manually populated cyclically, abort_for_dead_peer must terminate.
            conn_ab._ipc_sub_connections[(0, 1)] = conn_ab
            aborted = conn_ab.abort_for_dead_peer()
            assert aborted == [conn_ab]
        finally:
            conn_ab.close(peer_dead=True)

        # 2. N=3 broadcast [A, B, C]: when B dies, the parent's cached broadcast
        #    child sub-connection (bcast-sub-*) cascades abort + CAS-unregister +
        #    local reset so surviving peers cannot hang or desync on rebuild, while
        #    an independent healthy connection conn(A, C) stays untouched and usable.
        spec_abc = ConnectionSpec(
            "cg-w:0-w:1-w:2",
            (
                PeerSpec(0, a.get_name(), "127.0.0.1", unique_id="ua", address=a),
                PeerSpec(1, b.get_name(), "127.0.0.1", unique_id="ub", address=b),
                PeerSpec(2, c.get_name(), "127.0.0.1", unique_id="uc", address=c),
            ),
            "127.0.0.1",
        )
        spec_bcast_ac = ConnectionSpec(
            "bcast-sub-cg-w:0-w:1-w:2-0-2",
            (
                PeerSpec(0, a.get_name(), "127.0.0.1", unique_id="ua", address=a),
                PeerSpec(1, c.get_name(), "127.0.0.1", unique_id="uc", address=c),
            ),
            "127.0.0.1",
        )
        spec_ac = ConnectionSpec(
            "cg-w:0-w:2",
            (
                PeerSpec(0, a.get_name(), "127.0.0.1", unique_id="ua", address=a),
                PeerSpec(1, c.get_name(), "127.0.0.1", unique_id="uc", address=c),
            ),
            "127.0.0.1",
        )
        conn_abc = Connection(
            spec=spec_abc,
            rank=0,
            name="cg-w:0-w:1-w:2",
            worker_addresses=[a, b, c],
            cur_worker_address=a,
            start_work_queues=True,
        )
        bcast_sub_ac = Connection(
            spec=spec_bcast_ac,
            rank=0,
            name="bcast-sub-cg-w:0-w:1-w:2-0-2",
            worker_addresses=[a, c],
            cur_worker_address=a,
            start_work_queues=False,
        )
        conn_ac = Connection(
            spec=spec_ac,
            rank=0,
            name="cg-w:0-w:2",
            worker_addresses=[a, c],
            cur_worker_address=a,
            start_work_queues=True,
        )
        conn_abc._ipc_sub_connections[(0, 2)] = bcast_sub_ac

        cm = ConnectionManager()
        cm.register_connection(spec_abc)
        registered_bcast = cm.register_connection(spec_bcast_ac)
        assert registered_bcast is not None
        bcast_sub_ac._initialized_epoch = registered_bcast.epoch
        cm.register_connection(spec_ac)

        rdv = make_local_rendezvous(
            cur_worker_address=a,
            conn_manager=cm,
            worker_manager=WorkerManager(start_liveness_thread=False),
        )
        rdv._name_conn_map = {
            conn_abc.name: conn_abc,
            bcast_sub_ac.name: bcast_sub_ac,
            conn_ac.name: conn_ac,
        }

        worker = Worker.__new__(Worker)
        worker._comm_lock = _TrackedRLock()
        worker._death_handler_lock = threading.Lock()
        worker._pending_death_peers = {}
        worker._handled_dead_unique_ids = {}
        worker._rendezvous = rdv
        worker.log_debug = mock.Mock()

        try:
            with mock.patch(
                "rlinf.scheduler.manager.ConnectionManager.get_proxy",
                return_value=cm,
            ):
                worker.on_concerned_worker_death(b, dead_unique_id="ub")

            # Dead-peer parent and its cached broadcast sub-connection are
            # unregistered and reset; independent healthy connection stays intact.
            assert cm.get_connection(conn_abc.name) is None
            assert cm.get_connection(bcast_sub_ac.name) is None
            assert bcast_sub_ac._initialized_epoch is None
            stored_ac = cm.get_connection(conn_ac.name)
            assert stored_ac is not None and stored_ac.epoch == 1
            assert not conn_ac._aborted_event.is_set()
            probe = AsyncFuncWork(lambda: "still-alive")
            conn_ac._send_work_queues[0].enqueue(probe, comm_id=1)
            assert probe.wait() == "still-alive"
        finally:
            conn_abc.close(peer_dead=True)
            bcast_sub_ac.close(peer_dead=True)
            conn_ac.close(peer_dead=True)

    def test_enqueue_on_shutting_down_queue_raises_transport_error(self):
        """enqueue() on a shutting-down queue must raise TransportError instead of dropping work."""
        conn = Connection(spec=None, name="cg-enq-shutdown", start_work_queues=True)
        try:
            wq = conn._send_work_queues[0]
            wq.begin_shutdown()
            with pytest.raises(TransportError, match="shutting down"):
                wq.enqueue(AsyncFuncWork(lambda: "dropped"), comm_id=3)
        finally:
            conn.close(peer_dead=True)


class FailFastCollectiveWorker(Worker):
    """Real worker used to verify bounded fail-fast collective abort on peer death."""

    def get_pid(self) -> int:
        return os.getpid()

    def send_obj(self, dst_group: str, dst_rank: int, payload):
        self.send(payload, dst_group_name=dst_group, dst_rank=dst_rank, async_op=False)
        return "ok"

    def recv_obj_catch(self, src_group: str, src_rank: int):
        t0 = time.monotonic()
        try:
            val = self.recv(src_group_name=src_group, src_rank=src_rank, async_op=False)
            return ("returned", time.monotonic() - t0, val)
        except Exception as exc:
            return ("raised", time.monotonic() - t0, type(exc).__name__, str(exc))

    def send_gpu_catch(self, dst_group: str, dst_rank: int, val: float):
        dev = torch.device(
            f"{self.torch_device_type}:{self.torch_platform.current_device()}"
        )
        t = torch.full((1024,), val, dtype=torch.float32, device=dev)
        t0 = time.monotonic()
        try:
            self.send_tensor(
                t, dst_group_name=dst_group, dst_rank=dst_rank, async_op=False
            )
            return ("returned", time.monotonic() - t0, val)
        except Exception as exc:
            return ("raised", time.monotonic() - t0, type(exc).__name__, str(exc))

    def recv_gpu_val(self, src_group: str, src_rank: int) -> float:
        dev = torch.device(
            f"{self.torch_device_type}:{self.torch_platform.current_device()}"
        )
        t = torch.empty((1024,), dtype=torch.float32, device=dev)
        self.recv_tensor(t, src_group_name=src_group, src_rank=src_rank, async_op=False)
        return float(t[0].item())

    def recv_gpu_catch(self, src_group: str, src_rank: int):
        dev = torch.device(
            f"{self.torch_device_type}:{self.torch_platform.current_device()}"
        )
        t = torch.empty((1024,), dtype=torch.float32, device=dev)
        t0 = time.monotonic()
        try:
            self.recv_tensor(
                t, src_group_name=src_group, src_rank=src_rank, async_op=False
            )
            return ("returned", time.monotonic() - t0, float(t[0].item()))
        except Exception as exc:
            return ("raised", time.monotonic() - t0, type(exc).__name__, str(exc))

    def has_handled_dead_peer(
        self, peer_group: str, peer_rank: int, dead_unique_id: str
    ) -> bool:
        addr = WorkerAddress(peer_group, peer_rank)
        with self._comm_lock:
            return dead_unique_id in self._handled_dead_unique_ids.get(addr, set())


class TestFaultIsolationAndRebuildContracts:
    """Real-process and contract tests for scaling, liveness, and collective rebuild."""

    def test_default_sync_recv_fails_fast_on_peer_sigkill(self, cluster: Cluster):
        """Sync CPU recv fails fast with TransportError when non-recoverable peer dies."""
        recv_g = FailFastCollectiveWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="ff_recv",
        )
        send_g = FailFastCollectiveWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="ff_send",
            failover=False,
        )
        try:
            r_warm = recv_g.recv_obj_catch("ff_send", 0)
            s_warm = send_g.send_obj("ff_recv", 0, "warm")
            assert r_warm.wait()[0][0] == "returned"
            assert r_warm.wait()[0][2] == "warm"
            s_warm.wait()

            sender_pid = send_g.get_pid().wait()[0]
            blk = recv_g.recv_obj_catch("ff_send", 0)
            time.sleep(0.5)
            t_kill = time.monotonic()
            os.kill(sender_pid, signal.SIGKILL)
            res = blk.wait()[0]
            dt = time.monotonic() - t_kill
            assert res[0] == "raised", f"Expected TransportError, got {res}"
            assert res[2] == "TransportError"
            assert dt < 10.0, f"Expected fast fail <10s, took {dt:.2f}s"
        finally:
            send_g.shutdown()
            recv_g.shutdown()

    def test_mid_rendezvous_peer_sigkill_fails_fast(self, cluster: Cluster):
        """Peer death during PG rendezvous aborts cleanly instead of hanging."""
        send_g = FailFastCollectiveWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="rdv_send",
        )
        recv_g = FailFastCollectiveWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="rdv_recv",
            failover=False,
        )
        try:
            recv_pid = recv_g.get_pid().wait()[0]
            blk = send_g.recv_obj_catch("rdv_recv", 0)
            time.sleep(0.5)
            t_kill = time.monotonic()
            os.kill(recv_pid, signal.SIGKILL)
            res = blk.wait()[0]
            dt = time.monotonic() - t_kill
            assert res[0] == "raised", f"Expected TransportError, got {res}"
            assert res[2] == "TransportError"
            assert dt < 10.0, f"Expected fast rendezvous abort <10s, took {dt:.2f}s"
        finally:
            recv_g.shutdown()
            send_g.shutdown()

    def test_gpu_nccl_oob_abort_and_rebuild_after_peer_sigkill(self, cluster: Cluster):
        """Out-of-band pg.abort raises TransportError on GPU NCCL recv and allows rebuild."""
        if cluster.num_accelerators < 2:
            pytest.skip("Requires at least 2 accelerators")
        if Worker.torch_device_type != "cuda" or not hasattr(
            torch.distributed.ProcessGroupNCCL, "abort"
        ):
            pytest.skip("Requires CUDA/ROCm ProcessGroupNCCL.abort() support")
        from rlinf.scheduler import FlexiblePlacementStrategy

        recv_g = FailFastCollectiveWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=FlexiblePlacementStrategy([[0]]),
            name="gpu_oob_recv",
        )
        send_g = FailFastCollectiveWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=FlexiblePlacementStrategy([[1]]),
            name="gpu_oob_send",
            failover=False,
        )
        try:
            r_w = recv_g.recv_gpu_val("gpu_oob_send", 0)
            s_w = send_g.send_gpu_catch("gpu_oob_recv", 0, 7.0)
            assert r_w.wait()[0] == 7.0
            assert s_w.wait()[0][0] == "returned"

            sender_pid = send_g.get_pid().wait()[0]
            blk = recv_g.recv_gpu_catch("gpu_oob_send", 0)
            time.sleep(0.5)
            t_kill = time.monotonic()
            os.kill(sender_pid, signal.SIGKILL)
            res = blk.wait()[0]
            dt = time.monotonic() - t_kill
            assert res[0] == "raised", (
                f"Expected TransportError instead of silent tensor return, got {res}"
            )
            assert res[2] == "TransportError"
            assert dt < 10.0, f"Expected fast GPU NCCL abort <10s, took {dt:.2f}s"

            # Explicit scale_down + scale_up rebuilds NCCL PG cleanly on the same GPUs.
            send_g.scale_down([0], force=True)
            send_g.scale_up(FlexiblePlacementStrategy([[1]]))
            r_new = recv_g.recv_gpu_val("gpu_oob_send", 0)
            s_new = send_g.send_gpu_catch("gpu_oob_recv", 0, 99.0)
            assert r_new.wait()[0] == 99.0
            assert s_new.wait()[0][0] == "returned"
        finally:
            send_g.shutdown()
            recv_g.shutdown()

    def test_update_state_and_wait_for_worker_up_fail_fast_on_dead_rank(
        self, cluster: Cluster
    ):
        """update_state() and _wait_for_worker_up(probe_actors=False) fail fast on dead ranks."""
        import ray

        from rlinf.scheduler.manager import WorkerManager

        grp = FailFastCollectiveWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name="dead_sync_grp",
            failover=False,
        )
        try:
            pid1 = grp.execute_on(1).get_pid().wait()[0]
            os.kill(pid1, signal.SIGKILL)

            wm = WorkerManager.get_proxy()
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                info = wm.get_worker_info(WorkerAddress("dead_sync_grp", 1))
                if info is not None and not info.alive:
                    break
                time.sleep(0.05)
            info = wm.get_worker_info(WorkerAddress("dead_sync_grp", 1))
            assert info is not None and not info.alive

            t0 = time.monotonic()
            with pytest.raises(RuntimeError, match="not alive"):
                grp.update_state()
            assert time.monotonic() - t0 < 5.0

            t1 = time.monotonic()
            with pytest.raises(ray.exceptions.RayActorError):
                grp._wait_for_worker_up(probe_actors=False)
            assert time.monotonic() - t1 < 5.0
        finally:
            grp.shutdown()

    def test_auto_recovery_flag_requires_both_restarts_and_func_retries(
        self, cluster: Cluster
    ):
        """max_restarts > 0 with max_func_retries == 0 disables auto_recovery and fails fast."""
        from rlinf.scheduler.manager import WorkerManager

        recv_g = FailFastCollectiveWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="half_ar_recv",
        )
        send_g = FailFastCollectiveWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="half_ar_send",
            max_restarts=2,
            max_func_retries=0,
            failover=False,
        )
        try:
            wm = WorkerManager.get_proxy()
            info = wm.get_worker_info(WorkerAddress("half_ar_send", 0))
            assert info is not None and info.auto_recovery is False

            r_w = recv_g.recv_obj_catch("half_ar_send", 0)
            s_w = send_g.send_obj("half_ar_recv", 0, "ok")
            assert r_w.wait()[0][0] == "returned"
            s_w.wait()

            sender_pid = send_g.get_pid().wait()[0]
            blk = recv_g.recv_obj_catch("half_ar_send", 0)
            time.sleep(0.3)
            t_kill = time.monotonic()
            os.kill(sender_pid, signal.SIGKILL)
            res = blk.wait()[0]
            assert res[0] == "raised" and res[2] == "TransportError"
            assert time.monotonic() - t_kill < 10.0
        finally:
            send_g.shutdown()
            recv_g.shutdown()

    def test_graceful_scale_down_waits_for_watchers(self, cluster: Cluster):
        """Graceful scale_down(force=False) waits for concerned watchers to finish cleanup."""
        from rlinf.scheduler.manager import WorkerManager

        watcher_g = FailFastCollectiveWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="graceful_watcher",
        )
        peer_g = FailFastCollectiveWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="graceful_peer",
            failover=False,
        )
        try:
            r_w = watcher_g.recv_obj_catch("graceful_peer", 0)
            s_w = peer_g.send_obj("graceful_watcher", 0, "hello")
            assert r_w.wait()[0][0] == "returned"
            s_w.wait()

            wm = WorkerManager.get_proxy()
            peer_info = wm.get_worker_info(WorkerAddress("graceful_peer", 0))
            assert peer_info is not None and peer_info.unique_id

            peer_g.scale_down([0], force=False)
            assert watcher_g.has_handled_dead_peer(
                "graceful_peer", 0, peer_info.unique_id
            ).wait()[0]
        finally:
            peer_g.shutdown()
            watcher_g.shutdown()

    def test_command_manager_wakes_waiter_and_fences_incarnation(self):
        """CommandManager immediately wakes waiters when target unregisters and rejects stale incarnations."""
        import asyncio

        from rlinf.scheduler.manager.command_manager import CommandManager
        from rlinf.scheduler.worker.worker import WorkerCMD, WorkerCMDType

        cm = CommandManager()

        addr = WorkerAddress("cm_grp", 0)

        async def scenario():
            await cm.register_worker(addr, "uid-1")
            cmd1 = WorkerCMD(
                id="req-1",
                function_name="update_state",
                type=WorkerCMDType.INVOKE,
                no_return=False,
                target_unique_id="uid-1",
            )
            await cm.put_command(addr, cmd1)
            # Target dies before responding -> waiter must receive failure response immediately.
            await cm.unregister_worker(addr, unique_id="uid-1")
            resp1 = await cm.get_response("req-1", nowait=True)
            assert resp1.success is False
            assert "unregistered" in resp1.error

            # New incarnation registers; a late command targeting uid-1 is rejected immediately.
            await cm.register_worker(addr, "uid-2")
            stale_cmd = WorkerCMD(
                id="req-stale",
                function_name="update_state",
                type=WorkerCMDType.INVOKE,
                no_return=False,
                target_unique_id="uid-1",
            )
            await cm.put_command(addr, stale_cmd)
            resp_stale = await cm.get_response("req-stale", nowait=True)
            assert resp_stale.success is False
            assert "uid-1" in resp_stale.error

        asyncio.run(scenario())

    def test_worker_manager_rejects_stale_update_worker_info(self):
        """WorkerManager.update_worker_info ignores updates from dead or superseded incarnations."""
        from rlinf.scheduler.hardware import AcceleratorType
        from rlinf.scheduler.manager.worker_manager import WorkerInfo, WorkerManager

        wm = WorkerManager(start_liveness_thread=False)

        addr = WorkerAddress("wm_fence_grp", 0)
        info_u1 = WorkerInfo(
            address=addr,
            actor_name="wm_fence_grp:0",
            rank=0,
            group_world_size=2,
            cluster_node_rank=0,
            accelerator_type=AcceleratorType.NO_ACCEL,
            accelerator_model="",
            accelerator_rank=-1,
            node_ip="127.0.0.1",
            node_port=10000,
            available_accelerators=[],
            hardware_infos=[],
            unique_id="u1",
            alive=True,
        )
        info_u2 = WorkerInfo(
            **{**info_u1.__dict__, "unique_id": "u2", "group_world_size": 3}
        )
        wm.register_worker(addr, info_u1)
        wm.unregister_worker(addr, unique_id="u1")
        # Stale update from dead u1 must not resurrect u1.
        wm.update_worker_info(addr, WorkerInfo(**{**info_u1.__dict__, "alive": True}))
        assert wm.get_worker_info(addr).alive is False

        # Replacement u2 registers; stale update from u1 must not overwrite u2.
        wm.register_worker(addr, info_u2)
        wm.update_worker_info(addr, info_u1)
        current = wm.get_worker_info(addr)
        assert current.unique_id == "u2"
        assert current.group_world_size == 3

    def test_conn_manager_master_port_is_epoch_scoped(self):
        """ConnectionManager rejects stale-epoch master_port writes and cross-epoch reads."""
        cm = ConnectionManager()
        spec = ConnectionSpec(name="cg-epoch-port", peers=(), master_addr="127.0.0.1")
        cm.register_connection(spec)
        assert cm.get_connection_epoch("cg-epoch-port") == 1
        cm.set_master_port("cg-epoch-port", 23456, epoch=1)
        assert cm.get_master_port("cg-epoch-port", expected_epoch=1) == 23456
        assert cm.get_master_port("cg-epoch-port", expected_epoch=2) is None

        cm.advance_connection_epoch("cg-epoch-port")
        assert cm.get_master_port("cg-epoch-port", expected_epoch=1) is None
        assert cm.get_master_port("cg-epoch-port", expected_epoch=2) is None
        with pytest.raises(ValueError, match="epoch mismatch"):
            cm.set_master_port("cg-epoch-port", 23457, epoch=1)

    def test_node_group_info_preserves_dead_node_slots(self):
        """Dead non-head node keeps its hardware slot so surviving nodes never shift or alias."""
        from rlinf.scheduler.cluster.node import NodeGroupInfo, NodeInfo, NodeProbe
        from rlinf.scheduler.hardware import (
            Accelerator,
            AcceleratorType,
            HardwareInfo,
            HardwareResource,
        )

        def _make_node(rank: int, ray_id: str, alive: bool = True) -> NodeInfo:
            hw = HardwareResource(
                type=Accelerator.HW_TYPE,
                infos=[
                    HardwareInfo(
                        type=Accelerator.HW_TYPE,
                        model=f"{AcceleratorType.NV_GPU.value}:A100",
                    )
                    for _ in range(4)
                ],
            )
            return NodeInfo(
                node_labels=[],
                node_rank=rank,
                ray_id=ray_id,
                node_ip=f"10.0.0.{rank + 1}",
                num_cpus=8,
                python_interpreter_path="/usr/bin/python3",
                hardware_resources=[hw],
                default_env_vars={},
                env_vars={},
                alive=alive,
            )

        n0, n1, n2 = _make_node(0, "r0"), _make_node(1, "r1"), _make_node(2, "r2")
        prev_nodes = [n0, n1, n2]
        refreshed = [_make_node(0, "r0"), _make_node(1, "r2")]
        refreshed_groups = [
            NodeGroupInfo(label=NodeGroupInfo.DEFAULT_GROUP_LABEL, nodes=refreshed),
            NodeGroupInfo(
                label=NodeGroupInfo.NODE_PLACEMENT_GROUP_LABEL,
                nodes=refreshed,
                ignore_hardware=True,
            ),
        ]

        merged_nodes, merged_groups = NodeProbe.merge_node_snapshots(
            prev_nodes, refreshed, refreshed_groups, match_by_rank=False
        )
        assert [(n.node_rank, n.alive) for n in merged_nodes] == [
            (0, True),
            (1, False),
            (2, True),
        ]
        cluster_ng = next(
            g for g in merged_groups if g.label == NodeGroupInfo.DEFAULT_GROUP_LABEL
        )
        assert cluster_ng.node_ranks == [0, 1, 2]
        assert cluster_ng.local_hardware_ranks == [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
            [8, 9, 10, 11],
        ]
        assert cluster_ng.get_node_by_hardware_rank(4).node_rank == 1
        assert cluster_ng.get_node_by_hardware_rank(4).alive is False
        assert cluster_ng.get_node_by_hardware_rank(8).node_rank == 2
        assert cluster_ng.get_node_by_hardware_rank(8).alive is True


class OnErrorProbeWorker(Worker):
    """Minimal real Ray worker for testing per-call on_error policies and scale_up returns."""

    def __init__(self):
        super().__init__()

    def ping(self) -> tuple[int, int]:
        return (self._rank, os.getpid())

    def echo_rank(self) -> int:
        return self._rank

    def maybe_fail(self, should_fail: bool) -> tuple[int, str]:
        if should_fail:
            raise RuntimeError(f"boom on rank {self._rank}")
        return (self._rank, "ok")

    def fail_on_rank(self, target_rank: int) -> tuple[int, str]:
        if self._rank == target_rank:
            raise RuntimeError(f"boom on rank {self._rank}")
        return (self._rank, "ok")


class TestWorkerGroupScaleUpReturnAndOnError:
    """Verify WorkerGroup.scale_up() rank return and per-call on_error proxy semantics."""

    def test_scale_up_returns_assigned_ranks_including_silent_dead_rank_reuse(
        self, cluster: Cluster
    ):
        """scale_up() returns newly launched ranks even when reusing a silently dead rank."""
        import ray

        grp = OnErrorProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name="scale_up_ret_grp",
        )
        try:
            fresh = grp.scale_up(NodePlacementStrategy([0]))
            assert fresh == [2]
            assert grp.execute_on(*fresh).echo_rank().wait() == [2]

            grp.scale_down([1])
            reused = grp.scale_up(NodePlacementStrategy([0]))
            assert reused == [1]

            from rlinf.scheduler.manager import WorkerManager

            wm = WorkerManager.get_proxy()
            _, old_pid1 = grp.execute_on(1).ping().wait()[0]
            rank1_actor = next(w.worker for w in grp.worker_info_list if w.rank == 1)
            # Kill rank 1 out-of-band without calling sync_worker_state(), so rank 1
            # is marked dead in WorkerManager while still present in grp.worker_info_list
            # when scale_up() begins.
            ray.kill(rank1_actor)
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                info = wm.get_worker_info(WorkerAddress("scale_up_ret_grp", 1))
                if info is not None and not info.alive:
                    break
                time.sleep(0.05)
            info = wm.get_worker_info(WorkerAddress("scale_up_ret_grp", 1))
            assert info is not None and not info.alive

            before_ranks = {w.rank for w in grp.worker_info_list}
            assert 1 in before_ranks

            reused_silent = grp.scale_up(NodePlacementStrategy([0]))
            assert reused_silent == [1]
            # Confirm the old after-before diff would have missed the reused rank.
            after_ranks = {w.rank for w in grp.worker_info_list}
            assert after_ranks - before_ranks == set()

            rank, new_pid1 = grp.execute_on(*reused_silent).ping().wait()[0]
            assert rank == 1
            assert new_pid1 != old_pid1
        finally:
            grp.shutdown()

    def test_on_error_raise_surfaces_error_without_pruning_or_killing_worker(
        self, cluster: Cluster
    ):
        """ErrorPolicy.RAISE raises WorkerGroupFuncExecutionError and leaves workers alive."""
        from rlinf.scheduler import ErrorPolicy

        singleton = OnErrorProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="on_error_raise_singleton",
        )
        multi = OnErrorProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name="on_error_raise_multi",
        )
        ar_grp = OnErrorProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="on_error_raise_ar",
            max_restarts=2,
            max_func_retries=2,
            failover=True,
        )
        try:
            _, pid0 = singleton.ping().wait()[0]
            with pytest.raises(WorkerGroupFuncExecutionError) as exc_info:
                singleton.on_error(ErrorPolicy.RAISE).maybe_fail(True).wait()
            assert exc_info.value.failed_ranks == [0]
            assert "boom on rank 0" in exc_info.value.last_errors[0]
            assert "exhausting recovery budget" not in str(exc_info.value)
            assert [w.rank for w in singleton.worker_info_list] == [0]
            assert singleton._failover is True
            assert singleton.maybe_fail(False).wait() == [(0, "ok")]
            assert singleton.ping().wait()[0][1] == pid0

            # Multi-rank calls in all chaining styles raise without pruning either rank.
            for call in (
                lambda: (
                    multi.execute_on(0, 1, on_error=ErrorPolicy.RAISE)
                    .fail_on_rank(1)
                    .wait()
                ),
                lambda: (
                    multi.execute_on(0, 1)
                    .on_error(ErrorPolicy.RAISE)
                    .fail_on_rank(1)
                    .wait()
                ),
                lambda: (
                    multi.on_error(ErrorPolicy.RAISE)
                    .execute_on(0, 1)
                    .fail_on_rank(1)
                    .wait()
                ),
            ):
                with pytest.raises(WorkerGroupFuncExecutionError) as m_exc:
                    call()
                assert m_exc.value.failed_ranks == [1]
                assert sorted(w.rank for w in multi.worker_info_list) == [0, 1]
            assert multi.echo_rank().wait() == [0, 1]

            # Even on an auto-recovery group, ErrorPolicy.RAISE surfaces immediately
            # without restarting the worker.
            _, ar_pid = ar_grp.ping().wait()[0]
            with pytest.raises(WorkerGroupFuncExecutionError) as ar_exc:
                ar_grp.on_error(ErrorPolicy.RAISE).maybe_fail(True).wait()
            assert ar_exc.value.failed_ranks == [0]
            assert ar_grp.ping().wait()[0][1] == ar_pid
        finally:
            ar_grp.shutdown()
            multi.shutdown()
            singleton.shutdown()

    def test_on_error_prune_and_invalid_policy_leave_group_failover_unchanged(
        self, cluster: Cluster
    ):
        """ErrorPolicy.PRUNE prunes only the failed rank for that call and preserves failover=True."""
        from rlinf.scheduler import ErrorPolicy

        grp = OnErrorProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name="on_error_prune_grp",
        )
        try:
            with pytest.raises(TypeError, match="ErrorPolicy"):
                grp.on_error("raise")  # type: ignore[arg-type]
            with pytest.raises(TypeError, match="ErrorPolicy"):
                grp.execute_on(0, on_error="bogus")  # type: ignore[arg-type]

            result = (
                grp.execute_on(0, 1, on_error=ErrorPolicy.PRUNE).fail_on_rank(1).wait()
            )
            assert result == [(0, "ok"), None]
            assert [w.rank for w in grp.worker_info_list] == [0]
            assert grp._failover is True
            assert grp.echo_rank().wait() == [0]
        finally:
            grp.shutdown()

    def test_scoped_call_proxy_concurrent_dispatch_isolation(self, cluster: Cluster):
        """Concurrent threads using execute_on / on_error never clobber each other's options."""
        from rlinf.scheduler import ErrorPolicy

        grp = OnErrorProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name="proxy_isolation_grp",
        )
        try:
            pids_before = dict(grp.ping().wait())
            errors: list[BaseException] = []
            barrier = threading.Barrier(2)

            def _worker_a():
                try:
                    barrier.wait()
                    for _ in range(20):
                        assert grp.execute_on(0).echo_rank().wait() == [0]
                except BaseException as exc:
                    errors.append(exc)

            def _worker_b():
                try:
                    barrier.wait()
                    for _ in range(20):
                        with pytest.raises(WorkerGroupFuncExecutionError) as exc_info:
                            grp.execute_on(1, on_error=ErrorPolicy.RAISE).fail_on_rank(
                                1
                            ).wait()
                        assert exc_info.value.failed_ranks == [1]
                except BaseException as exc:
                    errors.append(exc)

            ta = threading.Thread(target=_worker_a)
            tb = threading.Thread(target=_worker_b)
            ta.start()
            tb.start()
            ta.join(timeout=30.0)
            tb.join(timeout=30.0)
            assert not ta.is_alive() and not tb.is_alive()
            assert not errors, f"Concurrent proxy isolation failed: {errors!r}"
            assert dict(grp.ping().wait()) == pids_before
            assert grp._failover is True
        finally:
            grp.shutdown()


@pytest.mark.cpu_only
def test_connection_manager_and_rendezvous_state_machine() -> None:
    """Zero-mock Hypothesis stateful model for ConnectionManager + WorkerManager + ClusterRendezvous.

    Verifies epoch monotonicity, dead-incarnation fencing, master-port CAS
    isolation, barrier cleanup, and rendezvous freshness/abort invariants
    against real in-process managers.
    """
    from hypothesis import HealthCheck, settings
    from hypothesis import strategies as st
    from hypothesis.stateful import (
        RuleBasedStateMachine,
        invariant,
        rule,
        run_state_machine_as_test,
    )

    from rlinf.scheduler.manager.worker_manager import WorkerInfo

    addrs = (WorkerAddress("w", 0), WorkerAddress("w", 1))
    pg_name = ClusterRendezvous.default_name(list(addrs))

    def _make_worker_info(addr: WorkerAddress, uid: str, *, alive: bool) -> WorkerInfo:
        info = WorkerInfo(
            address=addr,
            actor_name="",
            rank=addr.rank,
            group_world_size=2,
            cluster_node_rank=0,
            accelerator_type="NO_ACCEL",
            accelerator_model="",
            accelerator_rank=0,
            node_ip="127.0.0.1",
            node_port=0,
            available_accelerators=[],
            hardware_infos=[],
            unique_id=uid,
        )
        info.alive = alive
        return info

    class _RendezvousMachine(RuleBasedStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.cm = ConnectionManager()
            self.wm = WorkerManager(start_liveness_thread=False)
            self.rdv = make_local_rendezvous(
                cur_worker_address=addrs[0],
                conn_manager=self.cm,
                worker_manager=self.wm,
            )
            self.uid_seq = 0
            self.live_uids: dict[WorkerAddress, str | None] = dict.fromkeys(addrs)
            self.alive_state: dict[WorkerAddress, bool] = dict.fromkeys(addrs, False)
            self.dead_uids: set[str] = set()
            self.known_uids: dict[WorkerAddress, list[str]] = {a: [] for a in addrs}
            self.last_epoch = 0
            self.seen_epochs: list[int] = [0]

        @rule(slot=st.sampled_from([0, 1]))
        def spawn_worker_incarnation(self, slot: int) -> None:
            addr = addrs[slot]
            self.uid_seq += 1
            uid = f"u-{slot}-{self.uid_seq}"
            self.wm.register_worker(addr, _make_worker_info(addr, uid, alive=True))
            self.live_uids[addr] = uid
            self.alive_state[addr] = True
            self.known_uids[addr].append(uid)

        @rule(slot=st.sampled_from([0, 1]), notify_cm=st.booleans())
        def kill_worker_incarnation(self, slot: int, notify_cm: bool) -> None:
            addr = addrs[slot]
            uid = self.live_uids[addr]
            if uid is None:
                return
            info = self.wm.get_worker_info(addr)
            if info is not None:
                info.alive = False
            self.alive_state[addr] = False
            if notify_cm:
                self.dead_uids.add(uid)
                self.cm.unregister_connections_for_dead_worker(addr, uid)

        @rule(
            use_stale_uid0=st.booleans(),
            use_stale_uid1=st.booleans(),
        )
        def register_connection(
            self, use_stale_uid0: bool, use_stale_uid1: bool
        ) -> None:
            uids: list[str] = []
            for addr, stale in zip(
                addrs, (use_stale_uid0, use_stale_uid1), strict=True
            ):
                if not self.known_uids[addr]:
                    return
                uid = (
                    self.known_uids[addr][0]
                    if stale
                    else (self.live_uids[addr] or self.known_uids[addr][-1])
                )
                uids.append(uid)
            spec = ConnectionSpec(
                name=pg_name,
                peers=(
                    PeerSpec(
                        0,
                        addrs[0].get_name(),
                        "127.0.0.1",
                        unique_id=uids[0],
                        address=addrs[0],
                    ),
                    PeerSpec(
                        1,
                        addrs[1].get_name(),
                        "127.0.0.1",
                        unique_id=uids[1],
                        address=addrs[1],
                    ),
                ),
                master_addr="127.0.0.1",
            )
            has_dead = any(u in self.dead_uids for u in uids)
            registered = self.cm.register_connection(spec)
            if has_dead:
                assert registered is None
            else:
                assert registered is not None
                assert registered.epoch == self.cm.get_connection_epoch(pg_name)
                self.seen_epochs.append(registered.epoch)

        @rule(
            port=st.integers(min_value=30000, max_value=30010),
            use_stale_epoch=st.booleans(),
        )
        def set_master_port(self, port: int, use_stale_epoch: bool) -> None:
            cur_epoch = self.cm.get_connection_epoch(pg_name)
            spec = self.cm.get_connection(pg_name)
            target_epoch = max(0, cur_epoch - 1) if use_stale_epoch else cur_epoch
            if spec is None or target_epoch != cur_epoch:
                with pytest.raises(ValueError):
                    self.cm.set_master_port(pg_name, port, epoch=target_epoch)
                return
            self.cm.set_master_port(pg_name, port, epoch=target_epoch)
            assert self.cm.get_master_port(pg_name, expected_epoch=cur_epoch) == port
            if cur_epoch > 0:
                assert (
                    self.cm.get_master_port(pg_name, expected_epoch=cur_epoch - 1)
                    is None
                )

        @rule(use_stale_epoch=st.booleans())
        def reset_master_port(self, use_stale_epoch: bool) -> None:
            cur_epoch = self.cm.get_connection_epoch(pg_name)
            port_before = self.cm.get_master_port(pg_name, expected_epoch=cur_epoch)
            target_epoch = max(0, cur_epoch - 1) if use_stale_epoch else cur_epoch
            self.cm.reset_master_port(pg_name, epoch=target_epoch)
            port_after = self.cm.get_master_port(pg_name, expected_epoch=cur_epoch)
            if target_epoch != cur_epoch:
                assert port_after == port_before
            else:
                assert port_after is None

        @rule(use_stale_epoch=st.booleans())
        def advance_epoch(self, use_stale_epoch: bool) -> None:
            cur_epoch = self.cm.get_connection_epoch(pg_name)
            expected = max(0, cur_epoch - 1) if use_stale_epoch else cur_epoch
            res_epoch = self.cm.advance_connection_epoch(
                pg_name, expected_epoch=expected
            )
            if expected != cur_epoch:
                assert res_epoch == cur_epoch
            else:
                assert res_epoch == cur_epoch + 1
                assert self.cm.get_master_port(pg_name) is None
                assert self.cm.get_connection_barrier_count(pg_name, cur_epoch) == 0
                self.seen_epochs.append(res_epoch)

        @rule()
        def join_barrier(self) -> None:
            cur_epoch = self.cm.get_connection_epoch(pg_name)
            count = self.cm.join_connection_barrier(
                pg_name, cur_epoch, addrs[0].get_name()
            )
            assert count == self.cm.get_connection_barrier_count(pg_name, cur_epoch)

        @rule(use_stale_epoch=st.booleans())
        def check_rendezvous_abort(self, use_stale_epoch: bool) -> None:
            spec = self.cm.get_connection(pg_name)
            if spec is None:
                return
            cur_epoch = self.cm.get_connection_epoch(pg_name)
            check_epoch = max(0, cur_epoch - 1) if use_stale_epoch else cur_epoch
            peer_alive = self.alive_state[addrs[1]]
            peer_spec_uid = spec.peers[1].unique_id
            peer_replaced = (
                peer_spec_uid is not None and peer_spec_uid != self.live_uids[addrs[1]]
            )
            reset_calls: list[bool] = []
            should_abort = (
                (check_epoch != cur_epoch) or (not peer_alive) or peer_replaced
            )
            if should_abort:
                with pytest.raises(TransportError):
                    self.rdv.raise_if_rendezvous_should_abort(
                        spec, check_epoch, list(addrs), lambda: reset_calls.append(True)
                    )
                assert reset_calls == [True]
                if (
                    check_epoch == cur_epoch
                    and peer_alive
                    and peer_replaced
                    and peer_spec_uid is not None
                ):
                    self.dead_uids.add(peer_spec_uid)
            else:
                self.rdv.raise_if_rendezvous_should_abort(
                    spec, check_epoch, list(addrs), lambda: reset_calls.append(True)
                )
                assert reset_calls == []

        @invariant()
        def check_rendezvous_invariants(self) -> None:
            cur_epoch = self.cm.get_connection_epoch(pg_name)
            # 1. Epoch is strictly non-decreasing.
            assert cur_epoch >= self.last_epoch
            self.last_epoch = cur_epoch

            spec = self.cm.get_connection(pg_name)
            if spec is not None:
                # 2. Stored spec never references a dead UID and matches current epoch.
                assert spec.epoch == cur_epoch
                assert all(p.unique_id not in self.dead_uids for p in spec.peers)
                # 3. Freshness matches live WorkerManager state exactly.
                expected_fresh = all(
                    self.alive_state[p.address]
                    and self.live_uids[p.address] == p.unique_id
                    for p in spec.peers
                    if p.address is not None
                )
                assert self.rdv.spec_is_fresh(spec) is expected_fresh
                # 4. Published master port is never visible to a mismatched epoch.
                if spec.master_port is not None:
                    assert (
                        self.cm.get_master_port(pg_name, expected_epoch=cur_epoch)
                        == spec.master_port
                    )
                    assert (
                        self.cm.get_master_port(pg_name, expected_epoch=cur_epoch + 1)
                        is None
                    )

    run_state_machine_as_test(
        _RendezvousMachine,
        settings=settings(
            max_examples=80,
            stateful_step_count=30,
            deadline=None,
            suppress_health_check=[HealthCheck.too_slow],
        ),
    )


if __name__ == "__main__":
    pytest.main(["-v", __file__])
