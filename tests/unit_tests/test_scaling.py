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
import types
from contextlib import nullcontext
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
)

from rlinf.scheduler import (
    Cluster,
    NodePlacementStrategy,
    Worker,
    WorkerAddress,
)
from rlinf.scheduler.collective.async_work import AsyncFuncWork, AsyncWork
from rlinf.scheduler.collective.collective import Collective
from rlinf.scheduler.collective.collective_group import (
    CollectiveGroup,
    CollectiveGroupOptions,
    CollectiveWorkQueue,
)
from rlinf.scheduler.collective.multi_channel_pg import MCProcessGroupError
from rlinf.scheduler.worker.worker_group import (
    WorkerGroupFunc,
    WorkerGroupFuncExecutionError,
    WorkerGroupFuncResult,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cluster():
    """Provides a single-node Cluster for the test module."""
    cluster_instance = Cluster(num_nodes=1)
    yield cluster_instance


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


_RETRY_ON_DEATH_OPTS = CollectiveGroupOptions(retry_on_peer_death=True)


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

    def test_object_send_recv_survives_scale_down_and_up(self, cluster: Cluster):
        """Send/recv works before, after scale-down, and after scale-up."""
        sender_name = "scl_obj_sender"
        receiver_name = "scl_obj_receiver"
        sender = PingSender.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=sender_name,
        )
        receiver = PingReceiver.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=receiver_name,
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

    def test_tensor_send_recv_survives_scale_transitions(self, cluster: Cluster):
        """Tensor data is correctly transmitted after scale transitions.

        Deliberately communicates with a rank, kills it, then talks to a
        different surviving rank.  This exercises the ``peer_dead`` path in
        ``on_concerned_worker_death`` → ``reset_on_failure``.
        """
        sender_name = "scl_tensor_sender"
        receiver_name = "scl_tensor_receiver"
        sender = TensorSender.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=sender_name,
        )
        receiver = TensorReceiver.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=receiver_name,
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

    def test_tensor_list_send_recv_after_scaling(self, cluster: Cluster):
        """Tensor-list communication works after scale transitions."""
        sender_name = "scl_tl_sender"
        receiver_name = "scl_tl_receiver"
        sender = TensorListSender.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=sender_name,
        )
        receiver = TensorListReceiver.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=receiver_name,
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

    def test_communication_with_sender_scaling(self, cluster: Cluster):
        """Communication works when the sender group is scaled."""
        sender_name = "scl_sender_scale"
        receiver_name = "scl_sender_scale_recv"
        sender = PingSender.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=sender_name,
        )
        receiver = PingReceiver.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=receiver_name,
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

    def test_multiple_scale_cycles(self, cluster: Cluster):
        """Repeated scale-down + scale-up cycles don't break communication."""
        sender_name = "cycle_sender"
        receiver_name = "cycle_receiver"
        sender = PingSender.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=sender_name,
        )
        receiver = PingReceiver.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=receiver_name,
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

    def test_alternating_rank_scale(self, cluster: Cluster):
        """Scale different ranks in alternation to exercise group cache invalidation."""
        group_name = "alt_rank_group"
        echo_name = "alt_rank_echo"
        group = EchoWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0, 0]),
            name=group_name,
        )
        echo = EchoWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=echo_name,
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

    def test_world_size_updated_on_all_workers(self, cluster: Cluster):
        group = EchoWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name="ws_consistency",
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

    def test_communication_uses_updated_world_size(self, cluster: Cluster):
        """send_ping / recv_ping report correct world_size in results."""
        sender_name = "ws_comm_sender"
        receiver_name = "ws_comm_receiver"
        sender = PingSender.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=sender_name,
        )
        receiver = PingReceiver.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=receiver_name,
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

    def test_bidirectional_after_receiver_scale(self, cluster: Cluster):
        group_a_name = "bidir_a"
        group_b_name = "bidir_b"
        group_a = EchoWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=group_a_name,
        )
        group_b = EchoWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=group_b_name,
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

    def test_burst_after_scale_up(self, cluster: Cluster):
        sender_name = "burst_sender"
        receiver_name = "burst_receiver"
        sender = PingSender.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=sender_name,
        )
        receiver = PingReceiver.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=receiver_name,
        )

        receiver.scale_up(NodePlacementStrategy([0]))
        new_rank = _newly_activated_ranks([0], receiver)[0]

        for i in range(5):
            s, r = _do_exchange(
                sender, receiver, 0, new_rank, f"burst-{i}", sender_name, receiver_name
            )
            assert r["received"]["payload"] == f"burst-{i}"

    def test_burst_after_scale_down_and_up(self, cluster: Cluster):
        sender_name = "burst2_sender"
        receiver_name = "burst2_receiver"
        sender = PingSender.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=sender_name,
        )
        receiver = PingReceiver.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=receiver_name,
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
        self, cluster: Cluster, async_op: bool
    ):
        """Object send survives scaling when the destination rank is recreated."""
        sender_name = f"delayed_object_sender_{'async' if async_op else 'sync'}"
        receiver_name = f"delayed_object_receiver_{'async' if async_op else 'sync'}"
        sender = DeferredObjectSender.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=sender_name,
        )
        receiver = DeferredObjectReceiver.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=receiver_name,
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
        sender = DeferredSendTensorSender.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=sender_name,
        )
        receiver = DeferredSendTensorReceiver.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=receiver_name,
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
        self, cluster: Cluster, async_op: bool
    ):
        """Object recv survives scaling when the destination rank is recreated."""
        sender_name = f"delayed_recv_object_sender_{'async' if async_op else 'sync'}"
        receiver_name = (
            f"delayed_recv_object_receiver_{'async' if async_op else 'sync'}"
        )
        sender = DeferredObjectSender.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=sender_name,
        )
        receiver = DeferredObjectReceiver.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=receiver_name,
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
        sender = DeferredSendTensorSender.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=sender_name,
        )
        receiver = DeferredSendTensorReceiver.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=receiver_name,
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
        self, cluster: Cluster, on_cpu: bool, expected_is_cuda: bool
    ):
        """Receive data after the destination rank is removed and recreated."""
        if not on_cpu and not torch.cuda.is_available():
            pytest.skip("CUDA is required for the GPU delayed-recv test.")

        sender_name = f"delayed_sender_{'cpu' if on_cpu else 'gpu'}"
        receiver_name = f"delayed_receiver_{'cpu' if on_cpu else 'gpu'}"
        sender = DeferredTensorSender.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=sender_name,
        )
        receiver = DeferredTensorReceiver.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=receiver_name,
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
        self, cluster: Cluster, async_op: bool
    ):
        """Broadcast survives scaling when one target rank is recreated."""
        group_name = f"delayed_broadcast_{'async' if async_op else 'sync'}"
        group = DeferredBroadcastWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0, 0]),
            name=group_name,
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
        self, cluster: Cluster
    ):
        """Multiple async send/recv calls survive delayed target recreation."""
        sender_name = "stress_delayed_object_sender"
        receiver_name = "stress_delayed_object_receiver"
        sender = DeferredObjectSender.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=sender_name,
        )
        receiver = DeferredObjectReceiver.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=receiver_name,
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
        self, cluster: Cluster
    ):
        """Multiple async send_tensor/recv_tensor calls survive delayed recreation."""
        sender_name = "stress_delayed_send_tensor_sender"
        receiver_name = "stress_delayed_send_tensor_receiver"
        sender = DeferredSendTensorSender.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=sender_name,
        )
        receiver = DeferredSendTensorReceiver.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=receiver_name,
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

        manager_info = mock.Mock(alive=True, actor_name="actor-0")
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
        group._inflight_results_lock = threading.RLock()
        group._inflight_results = {}
        group._recovery_condition = threading.Condition()
        group._recovering_ranks = set()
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

        def scale_down_if_active(ranks, force=False, expected_workers=None):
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

        scale_down_mock.assert_called_once_with([0], force=True)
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

        def slow_scale_down_impl(ranks, force=False):
            entered_scale_down_impl.set()
            release_scale_down_impl.wait(timeout=2)
            group._workers = [
                worker for worker in group._workers if worker.rank not in set(ranks)
            ]

        def run_scale_down_if_active():
            result_holder["removed"] = group._scale_down_if_active([0])

        def concurrent_remove():
            entered_scale_down_impl.wait(timeout=1)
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
                group, "_launch_placements", side_effect=RuntimeError("node vanished")
            ) as launch_mock,
        ):
            recovered_ranks = group._recover_failed_workers([0])

        assert recovered_ranks == []
        launch_mock.assert_called_once()

    def test_auto_recovery_raises_after_restart_budget_exhausted(self):
        group = self._make_group()
        failed_ref = object()
        healthy_ref = object()

        def scale_down_if_active(ranks, force=False, expected_workers=None):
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

        def scale_down_if_active(ranks, force=False, expected_workers=None):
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

        def scale_down_if_active(ranks, force=False, expected_workers=None):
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

        with (
            mock.patch.object(Worker, "logger", mock.Mock()),
            mock.patch(
                "rlinf.scheduler.worker.worker_group.ray.wait",
                side_effect=[([first_ref], []), ([second_ref], [])],
            ),
            mock.patch(
                "rlinf.scheduler.worker.worker_group.ray.get",
                side_effect=lambda _ref: time.sleep(0.2) or "ok",
            ),
        ):
            first_call = WorkerGroupFunc(group, "do_work")("payload-1")
            second_call = WorkerGroupFunc(group, "do_work")("payload-2")

            assert first_call.call_id in group._inflight_results
            assert second_call.call_id in group._inflight_results

            first_call.wait()
            assert first_call.call_id not in group._inflight_results
            assert second_call.call_id in group._inflight_results

            second_call.wait()
            assert second_call.call_id not in group._inflight_results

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
        group._workers = [group.WorkerRank(worker=recovered_worker, rank=0)]

        with mock.patch.object(
            group, "_recover_failed_workers", return_value=[0]
        ) as recover_mock:
            recovered = group._recover_inflight_ranks([0])

        assert recovered is True
        assert recover_mock.call_count <= 1
        result_one._begin_recovery_attempt.assert_called_once_with([0])
        result_two._begin_recovery_attempt.assert_called_once_with([0])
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
        group = self._make_group()
        worker = mock.Mock()
        group._workers = [group.WorkerRank(worker=worker, rank=0)]

        with mock.patch.object(
            WorkerGroupFuncResult, "_wait_for_results", lambda self: None
        ):
            result = WorkerGroupFuncResult(
                group, {}, "do_work", "EchoWorker", [0], (), {}, -1, -1
            )
            # Rank 0 failed and already has an un-consumed replay ref queued.
            existing_ref = object()
            result._failed_ranks.add(0)
            result._pending_replay_refs[0] = existing_ref
            result._restart_counts[0] = 1
            result._func_retry_counts[0] = 1

            # A fan-out cycle triggered by another call reaches this result.
            result._begin_recovery_attempt([0])
            result._schedule_replay_on_recovered_ranks([0])

            assert result._pending_replay_refs[0] is existing_ref
            assert result._restart_counts[0] == 1
            assert result._func_retry_counts[0] == 1
            worker.do_work.remote.assert_not_called()
            assert result._still_needs_recovery(0) is False

    def test_mark_terminal_keeps_recoverable_rank_owed(self):
        """A rank a cycle could not recover but still has budget must stay owed.

        Regression: ``_mark_ranks_terminal_if_exhausted`` used to discard the
        rank from ``_ranks_waiting_for_replay`` before the budget check, dropping
        it from recovery while the consumer still awaited it (permanent stall).
        """
        group = self._make_group()
        with mock.patch.object(
            WorkerGroupFuncResult, "_wait_for_results", lambda self: None
        ):
            # Unlimited budget: the rank stays owed for a later cycle.
            recoverable = WorkerGroupFuncResult(
                group, {}, "do_work", "EchoWorker", [0], (), {}, -1, -1
            )
            recoverable._ranks_waiting_for_replay = {0}
            recoverable._mark_ranks_terminal_if_exhausted([0])
            assert 0 in recoverable._ranks_waiting_for_replay
            assert 0 not in recoverable._terminal_ranks

            # Exhausted budget: the rank goes terminal and leaves the waiting set.
            exhausted = WorkerGroupFuncResult(
                group, {}, "do_work", "EchoWorker", [0], (), {}, 1, 1
            )
            exhausted._ranks_waiting_for_replay = {0}
            exhausted._restart_counts[0] = 1  # the only restart is spent
            exhausted._mark_ranks_terminal_if_exhausted([0])
            assert 0 not in exhausted._ranks_waiting_for_replay
            assert 0 in exhausted._terminal_ranks


class TestCollectiveWorkQueueShutdown:
    """Unit tests for CollectiveWorkQueue.discard_and_shutdown behaviour."""

    @staticmethod
    def _make_queue(comm_type=CollectiveWorkQueue.SEND):
        """Create a CollectiveWorkQueue with a mocked Worker."""
        mock_worker = mock.MagicMock()
        mock_worker.has_accelerator = False

        with mock.patch.object(Worker, "current_worker", mock_worker):
            wq = CollectiveWorkQueue(comm_type, logging.getLogger("test"))
        return wq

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

        time.sleep(0.1)
        can_finish.set()
        shutdown_thread.join(timeout=5)

        assert executed.is_set()
        assert shutdown_result[0][0] is True
        assert shutdown_result[0][1] == []
        assert not wq._thread.is_alive()

    def test_shutdown_resets_stream_state(self):
        """After shutdown, internal stream state is cleared."""
        wq = self._make_queue()
        wq._accel_stream = mock.MagicMock()
        wq._stream_ctx = mock.MagicMock()

        shutdown_complete, replay_items = wq.discard_and_shutdown(timeout=2.0)

        assert shutdown_complete is True
        assert replay_items == []
        assert wq._accel_stream is None
        assert isinstance(wq._stream_ctx, nullcontext)

    def test_enqueue_during_shutdown_drops_work(self):
        """Work enqueued while shutting_down is dropped with a warning."""
        wq = self._make_queue()

        # Manually set shutting_down to simulate mid-drain
        with wq._lock:
            wq._shutting_down = True

        work = AsyncFuncWork(lambda: None)
        wq.enqueue(work, comm_id=99)

        # The work queue should still be empty (work was dropped)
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

    def test_enqueue_after_shutdown_drops_work(self):
        """After shutdown, the queue rejects new work."""
        wq = self._make_queue()
        shutdown_complete, replay_items = wq.discard_and_shutdown(timeout=2.0)
        assert shutdown_complete is True
        assert replay_items == []

        result_holder = {}

        def record_work(*_args, **_kwargs):
            result_holder["ran"] = True

        work = AsyncFuncWork(record_work)
        wq.enqueue(work, comm_id=0)

        time.sleep(0.1)
        assert result_holder.get("ran") is not True
        assert wq._work_queue.empty()

    def test_shutdown_timeout_returns_false(self):
        """discard_and_shutdown returns False if work doesn't complete in time."""
        wq = self._make_queue()
        started = threading.Event()

        def hang_work(*_args, **_kwargs):
            started.set()
            time.sleep(10)

        work = AsyncFuncWork(hang_work)
        wq.enqueue(work, comm_id=0)
        started.wait(timeout=2)

        shutdown_complete, replay_items = wq.discard_and_shutdown(timeout=0.2)
        assert shutdown_complete is False
        assert replay_items == []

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
        time.sleep(0.05)
        can_finish.set()
        shutdown_thread.join(timeout=5)

        shutdown_complete, replay_items = result_holder["value"]
        assert shutdown_complete is True
        assert [item[1] for item in replay_items] == [2, 3]

    def test_shutdown_interrupts_retrying_work_for_replay(self):
        """Retrying in-flight work is returned for replay when shutdown starts."""
        wq = self._make_queue()
        attempt_count = 0

        def retrying_work():
            nonlocal attempt_count
            attempt_count += 1
            raise RuntimeError("retry me")

        work = AsyncFuncWork(
            retrying_work,
            should_retry=True,
            retry_exception=RuntimeError,
            retry_time=0.001,
        )
        wq.enqueue(work, comm_id=4)

        timeout = time.time() + 2
        while attempt_count == 0 and time.time() < timeout:
            time.sleep(0.01)

        shutdown_complete, replay_items = wq.discard_and_shutdown(timeout=5.0)
        assert shutdown_complete is True
        assert [item[1] for item in replay_items] == [4]

    def test_shutdown_hands_back_work_that_outlives_the_timeout(self):
        """Work still inside a collective is replayed once the thread exits."""
        wq = self._make_queue()
        started = threading.Event()
        release = threading.Event()
        replayed: list = []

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

        shutdown_complete, replay_items = wq.discard_and_shutdown(
            timeout=0.2, on_late_replay=replayed.extend
        )
        assert shutdown_complete is False
        assert replay_items == []

        release.set()
        deadline = time.time() + 10
        while not replayed and time.time() < deadline:
            time.sleep(0.01)
        assert [item[1] for item in replayed] == [7]


class TestCollectiveGroupResetOnFailure:
    """Unit tests for CollectiveGroup.reset_on_failure."""

    @staticmethod
    def _make_group():
        """Create a CollectiveGroup with mocked dependencies."""
        mock_worker = mock.MagicMock()
        mock_worker.has_accelerator = False
        mock_collective = mock.MagicMock(spec=Collective)

        with mock.patch.object(Worker, "current_worker", mock_worker):
            with mock.patch(
                "rlinf.scheduler.collective.collective_group.CollectiveManager"
            ):
                addr_a = WorkerAddress("group_a", 0)
                addr_b = WorkerAddress("group_b", 0)
                group = CollectiveGroup(
                    group_info=None,
                    collective=mock_collective,
                    group_name="test-cg",
                    worker_addresses=[addr_a, addr_b],
                    cur_worker_address=addr_a,
                )
        return group

    def test_reset_clears_group_info_and_mc_group(self):
        group = self._make_group()
        mc_group = mock.MagicMock()
        mc_group.is_initialized = True
        group._mc_group = mc_group
        group._group_info = mock.MagicMock()

        group.reset_on_failure()

        mc_group.shutdown.assert_called_once()
        assert group._mc_group is None
        assert group._group_info is None

    def test_reset_preserves_comm_id_iterators(self):
        group = self._make_group()
        # Advance iterators
        for _ in range(10):
            next(group._send_comm_id_iter)
            next(group._recv_comm_id_iter)
            next(group._broadcast_comm_id_iter)

        group.reset_on_failure()

        assert next(group._send_comm_id_iter) == 10
        assert next(group._recv_comm_id_iter) == 10
        assert next(group._broadcast_comm_id_iter) == 10

    def test_late_replay_reaches_the_queue_that_replaced_the_stuck_one(self):
        """Work handed back after a reset belongs to the current queue."""
        group = self._make_group()
        replay = group._late_replay_handler("_send_work_queues", 0)
        stale_queue = group._send_work_queues[0]
        group._reset_work_queues()
        current_queue = group._send_work_queues[0]
        assert current_queue is not stale_queue

        work = AsyncFuncWork(lambda: None)
        with mock.patch.object(current_queue, "enqueue") as enqueue:
            replay([(work, 11, None)])

        enqueue.assert_called_once_with(work, 11, None)

    def test_reset_shuts_down_all_work_queues(self):
        group = self._make_group()
        old_send_work_queues = list(group._send_work_queues)
        old_recv_work_queues = list(group._recv_work_queues)
        old_collective_work_queues = list(group.collective_work_queues)

        for wq in old_send_work_queues:
            wq.discard_and_shutdown = mock.MagicMock(return_value=(True, []))
        for wq in old_recv_work_queues:
            wq.discard_and_shutdown = mock.MagicMock(return_value=(True, []))
        for wq in old_collective_work_queues:
            wq.discard_and_shutdown = mock.MagicMock(return_value=(True, []))

        group.reset_on_failure()

        for wq in old_send_work_queues:
            wq.discard_and_shutdown.assert_called_once()
        for wq in old_recv_work_queues:
            wq.discard_and_shutdown.assert_called_once()
        for wq in old_collective_work_queues:
            wq.discard_and_shutdown.assert_called_once()

    def test_reset_handles_uninitialized_mc_group(self):
        group = self._make_group()
        assert group._mc_group is None
        group.reset_on_failure()
        assert group._mc_group is None

    def test_reset_with_failed_mc_shutdown(self):
        """reset_on_failure continues even if mc_group.shutdown raises."""
        group = self._make_group()
        mc_group = mock.MagicMock()
        mc_group.is_initialized = True
        mc_group.shutdown.side_effect = RuntimeError("shutdown failed")
        group._mc_group = mc_group

        with pytest.raises(RuntimeError, match="shutdown failed"):
            group.reset_on_failure()


class TestCollectiveRaceGuardsDuringScaling:
    """Test serialization of collective operations during scaling events.

    These tests use mocks to verify the locking and recovery paths
    without a full Ray cluster.
    """

    def test_concurrent_death_notification_and_send(self):
        """on_concerned_worker_death and send are serialized via _comm_lock."""
        worker = object.__new__(Worker)
        worker._comm_lock = threading.RLock()
        worker._handled_dead_unique_ids = {}
        dead_addr = WorkerAddress("peer", 1)
        group = mock.Mock()
        group._worker_addresses = [dead_addr]
        worker._collective = mock.Mock()
        worker._collective._name_group_map = {"cg-peer": group}
        worker.log_debug = mock.Mock()
        worker.log_info = mock.Mock()

        coll_manager = mock.Mock()
        death_finished = threading.Event()
        patcher = mock.patch(
            "rlinf.scheduler.manager.CollectiveManager.get_proxy",
            return_value=coll_manager,
        )

        def notify_death():
            try:
                worker.on_concerned_worker_death(dead_addr)
            finally:
                death_finished.set()

        patcher.start()
        worker._comm_lock.acquire()
        try:
            t = threading.Thread(target=notify_death, daemon=True)
            t.start()
            time.sleep(0.05)
            # Death notification should be blocked
            coll_manager.unregister_collective_group.assert_not_called()
            assert not death_finished.is_set()
        finally:
            worker._comm_lock.release()

        t.join(timeout=2)
        try:
            assert death_finished.is_set()
            coll_manager.unregister_collective_group.assert_called_once_with("cg-peer")
            worker._collective.reset_local_group.assert_called_once_with(
                "cg-peer", peer_dead=True
            )
        finally:
            patcher.stop()

    def test_rebuild_retries_after_failure(self):
        """_run_collective_op_with_retry retries until the op succeeds."""
        worker = object.__new__(Worker)
        worker._comm_lock = threading.RLock()
        worker._collective = mock.Mock()
        worker._collective._get_group_name.return_value = "cg-rebuild"
        worker.log_warning = mock.Mock()

        addrs = [WorkerAddress("self", 0), WorkerAddress("peer", 1)]

        call_count = 0

        def flaky():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise MCProcessGroupError("temporary failure")
            return "success"

        result = worker._run_collective_op_with_retry(addrs, flaky)
        assert result == "success"
        assert call_count == 3
        worker.log_warning.assert_called()

    def test_rebuild_waits_for_comm_lock_between_retries(self):
        """Retries wait for the comm lock instead of racing a reset path."""
        worker = object.__new__(Worker)
        worker._comm_lock = threading.RLock()
        worker._collective = mock.Mock()
        worker._collective._get_group_name.return_value = "cg-locked"
        worker.log_warning = mock.Mock()

        addrs = [WorkerAddress("self", 0), WorkerAddress("peer", 1)]
        first_failure = threading.Event()
        reset_holds_lock = threading.Event()
        done = threading.Event()
        call_count = 0

        def flaky():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                first_failure.set()
                raise MCProcessGroupError("temporary failure")
            done.set()
            return "success"

        def simulated_reset():
            first_failure.wait(timeout=2)
            with worker._comm_lock:
                reset_holds_lock.set()
                time.sleep(0.1)

        reset_thread = threading.Thread(target=simulated_reset, daemon=True)
        reset_thread.start()

        result_holder = {}

        def run_op():
            result_holder["result"] = worker._run_collective_op_with_retry(addrs, flaky)

        op_thread = threading.Thread(target=run_op, daemon=True)
        op_thread.start()

        assert first_failure.wait(timeout=2)
        assert reset_holds_lock.wait(timeout=2)
        time.sleep(0.05)
        assert not done.is_set()

        op_thread.join(timeout=2)
        reset_thread.join(timeout=2)
        assert result_holder["result"] == "success"
        assert call_count == 2

    def test_async_collective_retry_restarts_in_work_queue(self):
        """Retryable async work is rerun by the collective work queue."""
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
                queue = CollectiveWorkQueue(CollectiveWorkQueue.SEND, queue_logger)
                work = AsyncFuncWork(
                    flaky_async_op,
                    should_retry=True,
                    retry_msg="retry async collective",
                    retry_time=0.001,
                )
                queue.enqueue(work, comm_id=1)

                try:
                    result = work.wait()
                    assert result == "async success"
                    assert call_count == 2
                    retry_logger.warning.assert_called()
                finally:
                    queue._work_queue.put(
                        (CollectiveWorkQueue._SHUTDOWN_SENTINEL, -1, None)
                    )
                    queue._thread.join(timeout=1)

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


class TestCollectiveResetAndReuse:
    """Test that CollectiveGroup can be reused after reset_on_failure."""

    @staticmethod
    def _make_group():
        mock_worker = mock.MagicMock()
        mock_worker.has_accelerator = False
        mock_collective = mock.MagicMock(spec=Collective)

        with mock.patch.object(Worker, "current_worker", mock_worker):
            with mock.patch(
                "rlinf.scheduler.collective.collective_group.CollectiveManager"
            ):
                addr_a = WorkerAddress("grp_a", 0)
                addr_b = WorkerAddress("grp_b", 0)
                group = CollectiveGroup(
                    group_info=None,
                    collective=mock_collective,
                    group_name="reuse-cg",
                    worker_addresses=[addr_a, addr_b],
                    cur_worker_address=addr_a,
                )
        return group

    def test_work_queues_accept_work_after_reset(self):
        """After reset_on_failure, replacement work queues accept and process items."""
        group = self._make_group()
        old_send_work_queues = list(group._send_work_queues)
        group.reset_on_failure()
        assert group._send_work_queues != old_send_work_queues
        assert all(not wq._thread.is_alive() for wq in old_send_work_queues)

        results = []

        def track_work(*_a, **_kw):
            results.append(True)

        for wq in group._send_work_queues:
            work = AsyncFuncWork(track_work)
            wq.enqueue(work, comm_id=0)

        timeout = time.time() + 2
        while len(results) < len(group._send_work_queues) and time.time() < timeout:
            time.sleep(0.01)

        assert len(results) == len(group._send_work_queues)

    def test_comm_id_iterators_continue_after_reset(self):
        """After reset, comm IDs remain monotonic for replay safety."""
        group = self._make_group()
        for _ in range(5):
            next(group._send_comm_id_iter)
        assert next(group._send_comm_id_iter) == 5

        group.reset_on_failure()
        assert next(group._send_comm_id_iter) == 6
        assert next(group._recv_comm_id_iter) == 0

    def test_repeated_resets(self):
        """Multiple consecutive resets are safe."""
        group = self._make_group()
        for _ in range(5):
            group.reset_on_failure()

        assert group._mc_group is None
        assert group._group_info is None
        assert next(group._send_comm_id_iter) == 0

    def test_reset_replays_pending_send_work(self):
        """Queued send work is replayed onto the replacement queue."""
        group = self._make_group()
        first_queue = group._send_work_queues[0]
        replayed = []
        pending_work = AsyncFuncWork(lambda: replayed.append(True))
        first_queue.discard_and_shutdown = mock.MagicMock(
            return_value=(True, [(pending_work, 7, None)])
        )
        for wq in group._recv_work_queues:
            wq.discard_and_shutdown = mock.MagicMock(return_value=(True, []))
        for wq in group.collective_work_queues:
            wq.discard_and_shutdown = mock.MagicMock(return_value=(True, []))

        group.reset_on_failure()

        timeout = time.time() + 2
        while not replayed and time.time() < timeout:
            time.sleep(0.01)

        assert replayed == [True]


class TestCollectiveCacheInvalidation:
    """Test that Collective properly invalidates cached groups during scaling."""

    def test_reset_local_group_keeps_cache_entry(self):
        """reset_local_group resets the group in place and keeps it cached."""
        worker = object.__new__(Worker)
        worker._worker_address = WorkerAddress("cache_test", 0)
        worker._worker_manager = mock.Mock()

        mock_group = mock.Mock(spec=CollectiveGroup)
        collective = object.__new__(Collective)
        collective._name_group_map = {"cg-test": mock_group}
        collective._coll_manager = mock.Mock()

        collective.reset_local_group("cg-test")

        mock_group.reset_on_failure.assert_called_once()
        assert collective._name_group_map["cg-test"] is mock_group

    def test_reset_all_local_groups_keeps_cache_entries(self):
        """reset_all_local_groups resets every cached group in place."""
        group_a = mock.Mock(spec=CollectiveGroup)
        group_b = mock.Mock(spec=CollectiveGroup)

        collective = object.__new__(Collective)
        collective._name_group_map = {"cg-a": group_a, "cg-b": group_b}
        collective._coll_manager = mock.Mock()

        collective.reset_all_local_groups()

        group_a.reset_on_failure.assert_called_once()
        group_b.reset_on_failure.assert_called_once()
        assert collective._name_group_map == {"cg-a": group_a, "cg-b": group_b}


class TestWorkQueueConcurrency:
    """Stress tests for CollectiveWorkQueue under concurrent access."""

    @staticmethod
    def _make_queue(comm_type=CollectiveWorkQueue.SEND):
        mock_worker = mock.MagicMock()
        mock_worker.has_accelerator = False
        with mock.patch.object(Worker, "current_worker", mock_worker):
            return CollectiveWorkQueue(comm_type, logging.getLogger("test-concurrent"))

    def test_concurrent_enqueue(self):
        """Multiple threads enqueuing concurrently don't corrupt the queue."""
        wq = self._make_queue()
        results = []
        lock = threading.Lock()
        n_threads = 4
        n_items = 10

        def enqueue_batch(thread_id):
            for i in range(n_items):
                comm_id = thread_id * n_items + i

                def work_fn(_tid=thread_id, _i=i):
                    with lock:
                        results.append((_tid, _i))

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

        timeout = time.time() + 5
        while len(results) < n_threads * n_items and time.time() < timeout:
            time.sleep(0.01)

        assert len(results) == n_threads * n_items

    def test_shutdown_during_enqueue(self):
        """discard_and_shutdown called while items are being enqueued."""
        wq = self._make_queue()
        enqueue_done = threading.Event()

        def enqueue_loop():
            for i in range(20):
                try:
                    work = AsyncFuncWork(lambda: time.sleep(0.001))
                    wq.enqueue(work, comm_id=i)
                except Exception:
                    break
                time.sleep(0.005)
            enqueue_done.set()

        t = threading.Thread(target=enqueue_loop, daemon=True)
        t.start()

        time.sleep(0.05)
        shutdown_complete, replay_items = wq.discard_and_shutdown(timeout=5.0)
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
    """Regression tests for concurrency bugs in the collective failure-recovery path."""

    def test_get_worker_info_safe_waits_for_alive_replacement(self):
        """``_get_worker_info_safe`` must not return dead (``alive=False``) info.

        Regression for the bug where a receiver rebuilding its collective
        group right after a peer death would freeze the dead peer's
        ``unique_id`` into the new ``CollectiveGroupInfo``; subsequent death
        notifications then hit a false "stale notification" guard and the
        group was never reset.
        """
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

        collective = object.__new__(Collective)
        collective._worker_manager = worker_manager
        collective._logger = mock.Mock()

        info = collective._get_worker_info_safe(WorkerAddress("peer", 0))
        assert info is live_info
        assert info.unique_id == "live-incarnation"
        # Busy-waited past every dead reading before returning.
        assert worker_manager.get_worker_info.call_count == 4

    def test_get_worker_info_safe_returns_when_already_alive(self):
        """No wait when the first reading is already alive."""
        from rlinf.scheduler.manager.worker_manager import WorkerInfo

        live_info = mock.Mock(spec=WorkerInfo)
        live_info.alive = True

        worker_manager = mock.Mock()
        worker_manager.get_worker_info.return_value = live_info

        collective = object.__new__(Collective)
        collective._worker_manager = worker_manager
        collective._logger = mock.Mock()

        info = collective._get_worker_info_safe(WorkerAddress("peer", 0))
        assert info is live_info
        worker_manager.get_worker_info.assert_called_once()

    def test_get_group_info_safe_waits_for_fresh_entry(self):
        """``_get_group_info_safe`` must not return a ``CollectiveGroupInfo``
        whose workers reference a dead incarnation.

        Regression for the bug where a non-master that retries before its
        master's death handler has rewritten the central entry would wrap
        the stale entry in a ``CollectiveGroup``.  Later death notifications
        would then mis-match on ``unique_id`` and the retry loop would spin
        forever.
        """
        from rlinf.scheduler.manager import CollectiveGroupInfo
        from rlinf.scheduler.manager.worker_manager import WorkerInfo

        peer_addr = WorkerAddress("peer", 0)
        self_addr = WorkerAddress("self", 0)

        # Group info recorded at registration time: peer has uid "old".
        stale_peer_worker = mock.Mock(spec=WorkerInfo)
        stale_peer_worker.address = peer_addr
        stale_peer_worker.unique_id = "peer-uid-old"
        stale_self_worker = mock.Mock(spec=WorkerInfo)
        stale_self_worker.address = self_addr
        stale_self_worker.unique_id = "self-uid"

        stale_group_info = mock.Mock(spec=CollectiveGroupInfo)
        stale_group_info.workers = [stale_self_worker, stale_peer_worker]

        # Fresh group info: peer has been replaced, uid now "new".
        fresh_peer_worker = mock.Mock(spec=WorkerInfo)
        fresh_peer_worker.address = peer_addr
        fresh_peer_worker.unique_id = "peer-uid-new"
        fresh_self_worker = mock.Mock(spec=WorkerInfo)
        fresh_self_worker.address = self_addr
        fresh_self_worker.unique_id = "self-uid"

        fresh_group_info = mock.Mock(spec=CollectiveGroupInfo)
        fresh_group_info.workers = [fresh_self_worker, fresh_peer_worker]

        # WorkerManager sees the replacement — peer's current uid is "new".
        def get_worker_info(addr, **_kw):
            if addr == peer_addr:
                info = mock.Mock(spec=WorkerInfo)
                info.alive = True
                info.unique_id = "peer-uid-new"
                return info
            info = mock.Mock(spec=WorkerInfo)
            info.alive = True
            info.unique_id = "self-uid"
            return info

        worker_manager = mock.Mock()
        worker_manager.get_worker_info.side_effect = get_worker_info

        # First two reads return the stale entry (master hasn't re-registered
        # yet); the third read returns the freshly re-registered entry.
        coll_manager = mock.Mock()
        _group_reads = iter([stale_group_info, stale_group_info, fresh_group_info])
        coll_manager.get_collective_group.side_effect = lambda _name, **_kw: next(
            _group_reads
        )

        collective = object.__new__(Collective)
        collective._coll_manager = coll_manager
        collective._worker_manager = worker_manager
        collective._logger = mock.Mock()

        info = collective._get_group_info_safe("cg-test")
        assert info is fresh_group_info
        assert coll_manager.get_collective_group.call_count == 3

    def test_get_group_info_safe_waits_when_peer_not_alive(self):
        """A peer that is currently ``alive=False`` (mid-restart) also makes
        the entry stale from our perspective — keep waiting."""
        from rlinf.scheduler.manager import CollectiveGroupInfo
        from rlinf.scheduler.manager.worker_manager import WorkerInfo

        peer_addr = WorkerAddress("peer", 0)

        worker = mock.Mock(spec=WorkerInfo)
        worker.address = peer_addr
        worker.unique_id = "peer-uid"

        group_info = mock.Mock(spec=CollectiveGroupInfo)
        group_info.workers = [worker]

        readings = iter(
            [
                mock.Mock(spec=WorkerInfo, alive=False, unique_id="peer-uid"),
                mock.Mock(spec=WorkerInfo, alive=False, unique_id="peer-uid"),
                mock.Mock(spec=WorkerInfo, alive=True, unique_id="peer-uid"),
            ]
        )

        worker_manager = mock.Mock()
        worker_manager.get_worker_info.side_effect = lambda _addr, **_kw: next(readings)

        coll_manager = mock.Mock()
        coll_manager.get_collective_group.return_value = group_info

        collective = object.__new__(Collective)
        collective._coll_manager = coll_manager
        collective._worker_manager = worker_manager
        collective._logger = mock.Mock()

        info = collective._get_group_info_safe("cg-test")
        assert info is group_info
        assert worker_manager.get_worker_info.call_count == 3

    def test_get_group_info_safe_returns_when_already_fresh(self):
        """No extra waiting when the first read is already fresh."""
        from rlinf.scheduler.manager import CollectiveGroupInfo
        from rlinf.scheduler.manager.worker_manager import WorkerInfo

        peer_addr = WorkerAddress("peer", 0)

        worker = mock.Mock(spec=WorkerInfo)
        worker.address = peer_addr
        worker.unique_id = "peer-uid"

        group_info = mock.Mock(spec=CollectiveGroupInfo)
        group_info.workers = [worker]

        current = mock.Mock(spec=WorkerInfo)
        current.alive = True
        current.unique_id = "peer-uid"

        worker_manager = mock.Mock()
        worker_manager.get_worker_info.return_value = current

        coll_manager = mock.Mock()
        coll_manager.get_collective_group.return_value = group_info

        collective = object.__new__(Collective)
        collective._coll_manager = coll_manager
        collective._worker_manager = worker_manager
        collective._logger = mock.Mock()

        info = collective._get_group_info_safe("cg-test")
        assert info is group_info
        coll_manager.get_collective_group.assert_called_once()

    def test_group_info_is_fresh_tolerates_missing_unique_ids(self):
        """Recorded or current ``unique_id`` being ``None`` must not cause a
        spurious staleness verdict (older serialized group infos may lack
        explicit uids; the alive gate still protects correctness)."""
        from rlinf.scheduler.manager import CollectiveGroupInfo
        from rlinf.scheduler.manager.worker_manager import WorkerInfo

        peer_addr = WorkerAddress("peer", 0)

        worker = mock.Mock(spec=WorkerInfo)
        worker.address = peer_addr
        worker.unique_id = None

        group_info = mock.Mock(spec=CollectiveGroupInfo)
        group_info.workers = [worker]

        current = mock.Mock(spec=WorkerInfo)
        current.alive = True
        current.unique_id = "peer-uid"

        worker_manager = mock.Mock()
        worker_manager.get_worker_info.return_value = current

        collective = object.__new__(Collective)
        collective._worker_manager = worker_manager

        assert collective._group_info_is_fresh(group_info) is True

    def test_create_collective_group_ignores_stale_group_info(self):
        """A stale central ``CollectiveGroupInfo`` is dropped at creation time."""
        from rlinf.scheduler.manager import CollectiveGroupInfo
        from rlinf.scheduler.manager.worker_manager import WorkerInfo

        cur_addr = WorkerAddress("RolloutGroup", [1, 0])
        peer_addr = WorkerAddress("ActorGroup", 0)

        stale_self = mock.Mock(spec=WorkerInfo)
        stale_self.address = cur_addr
        stale_self.unique_id = "old-uid"
        live_peer = mock.Mock(spec=WorkerInfo)
        live_peer.address = peer_addr
        live_peer.unique_id = "actor-uid"

        stale_group_info = mock.Mock(spec=CollectiveGroupInfo)
        stale_group_info.workers = [live_peer, stale_self]

        current_self = mock.Mock(spec=WorkerInfo)
        current_self.alive = True
        current_self.unique_id = "new-uid"
        current_peer = mock.Mock(spec=WorkerInfo)
        current_peer.alive = True
        current_peer.unique_id = "actor-uid"

        worker_manager = mock.Mock()
        worker_manager.get_worker_info.side_effect = (
            lambda addr, **_kw: current_peer if addr == peer_addr else current_self
        )
        coll_manager = mock.Mock()
        coll_manager.get_collective_group.return_value = stale_group_info

        collective = object.__new__(Collective)
        collective._name_group_map = {}
        collective._coll_manager = coll_manager
        collective._worker_manager = worker_manager
        collective._cur_worker_address = cur_addr
        collective._logger = mock.Mock()

        with mock.patch(
            "rlinf.scheduler.collective.collective.CollectiveGroup"
        ) as mock_cg_cls:
            collective.create_collective_group([peer_addr, cur_addr])

        mock_cg_cls.assert_called_once_with(
            None,
            collective,
            "cg-ActorGroup:0-RolloutGroup:1:0",
            [peer_addr, cur_addr],
            cur_addr,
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

        manager = object.__new__(WorkerManager)
        manager._concerned_worker_map = {dead_addr: {watcher_addr}}
        manager._liveness_lock = threading.RLock()

        watcher_info = mock.Mock(alive=True, actor_name="watcher-actor")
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

        manager = object.__new__(WorkerManager)
        manager._concerned_worker_map = {}
        manager._liveness_lock = threading.RLock()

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

        manager = object.__new__(WorkerManager)
        manager._liveness_lock = threading.RLock()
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
        ``CollectiveGroupInfo`` (which pins the dead peer's ``unique_id``)
        never torn down, so the watcher's replacement re-fetches a stale
        group and wedges forever.
        """
        from rlinf.scheduler.manager.worker_manager import WorkerManager

        watcher_addr = WorkerAddress("watcher", 0)
        dead_addr = WorkerAddress("peer", 0)

        manager = object.__new__(WorkerManager)
        manager._liveness_lock = threading.RLock()
        manager._concerned_worker_map = {dead_addr: {watcher_addr}}
        manager._pending_death_notifications = {}

        # Watcher is currently down (alive=False).
        watcher_info = mock.Mock(alive=False, actor_name="watcher-actor")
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
            (dead_addr, "uid-1"),
            (dead_addr, "uid-2"),
        ]

    def test_notify_buffers_death_when_watcher_actor_is_dead(self):
        """A stale alive flag is not enough to dispatch a death notification."""
        from rlinf.scheduler.manager.worker_manager import WorkerManager

        watcher_addr = WorkerAddress("watcher", 0)
        dead_addr = WorkerAddress("peer", 0)

        manager = object.__new__(WorkerManager)
        manager._liveness_lock = threading.RLock()
        manager._concerned_worker_map = {dead_addr: {watcher_addr}}
        manager._pending_death_notifications = {}

        watcher_info = mock.Mock(alive=True, actor_name="watcher-actor")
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
            (dead_addr, "uid-1")
        ]

    def test_notify_does_not_buffer_when_watcher_is_alive(self):
        """Live watchers see immediate dispatch AND no buffer entry is created."""
        from rlinf.scheduler.manager.worker_manager import WorkerManager

        watcher_addr = WorkerAddress("watcher", 0)
        dead_addr = WorkerAddress("peer", 0)

        manager = object.__new__(WorkerManager)
        manager._liveness_lock = threading.RLock()
        manager._concerned_worker_map = {dead_addr: {watcher_addr}}
        manager._pending_death_notifications = {}

        watcher_info = mock.Mock(alive=True, actor_name="watcher-actor")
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

        manager = object.__new__(WorkerManager)
        manager._liveness_lock = threading.RLock()
        manager._concerned_worker_map = {dead_addr: {watcher_addr}}
        manager._pending_death_notifications = {
            watcher_addr: [(dead_addr, "uid-before-restart")]
        }

        manager.unregister_concerned_worker(watcher_addr)

        assert manager._pending_death_notifications[watcher_addr] == [
            (dead_addr, "uid-before-restart")
        ]

    def test_register_concerned_workers_flushes_missed_deaths(self):
        """When a restarted watcher re-subscribes to its peers, buffered deaths
        are delivered so the central ``CollectiveGroupInfo`` can be torn down
        before the new incarnation acts on a stale group.
        """
        from rlinf.scheduler.manager.worker_manager import WorkerManager

        watcher_addr = WorkerAddress("watcher", 0)
        dead_addr = WorkerAddress("peer", 0)

        manager = object.__new__(WorkerManager)
        manager._liveness_lock = threading.RLock()
        manager._concerned_worker_map = {}
        manager._pending_death_notifications = {
            watcher_addr: [
                (dead_addr, "uid-1"),
                (dead_addr, "uid-2"),
            ]
        }

        watcher_info = mock.Mock(alive=True, actor_name="watcher-actor")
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

        manager = object.__new__(WorkerManager)
        manager._liveness_lock = threading.RLock()
        manager._concerned_worker_map = {}
        manager._pending_death_notifications = {watcher_addr: [(dead_addr, "uid-1")]}

        watcher_info = mock.Mock(alive=False, actor_name="watcher-actor")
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
            (dead_addr, "uid-1")
        ]

    def test_flush_restores_buffer_if_watcher_actor_is_dead(self):
        """A flush must not drop pending deaths when the watcher actor is gone."""
        from rlinf.scheduler.manager.worker_manager import WorkerManager

        watcher_addr = WorkerAddress("watcher", 0)
        dead_addr = WorkerAddress("peer", 0)

        manager = object.__new__(WorkerManager)
        manager._liveness_lock = threading.RLock()
        manager._concerned_worker_map = {}
        manager._pending_death_notifications = {watcher_addr: [(dead_addr, "uid-1")]}

        watcher_info = mock.Mock(alive=True, actor_name="watcher-actor")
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
            (dead_addr, "uid-1")
        ]


class TestRendezvousAbortEscape:
    """Regression tests for the rendezvous-loop escape hatch in ``CollectiveGroup``.

    The bug: ``_init_process_group``'s master-port wait and reconnect-barrier
    wait both spin under ``Worker._comm_lock`` with no escape condition.
    When a peer dies mid-rendezvous, the in-process death handler cannot
    make progress (it needs the same lock) and the loop never notices,
    yielding a deadlock.  These tests exercise
    ``_raise_if_rendezvous_should_abort`` directly.
    """

    @staticmethod
    def _make_group(
        *,
        group_name: str = "cg-test",
        peer_addr: WorkerAddress | None = None,
        cur_addr: WorkerAddress | None = None,
    ) -> CollectiveGroup:
        if peer_addr is None:
            peer_addr = WorkerAddress("peer", 0)
        if cur_addr is None:
            cur_addr = WorkerAddress("self", 0)

        group_info = mock.Mock()
        group_info.group_name = group_name
        # _raise_if_rendezvous_should_abort iterates group_info.workers; must be a real list, not a Mock attr.
        group_info.workers = [
            types.SimpleNamespace(address=cur_addr, unique_id=None),
            types.SimpleNamespace(address=peer_addr, unique_id=None),
        ]

        group = object.__new__(CollectiveGroup)
        group._group_info = group_info
        group._group_name = group_name
        group._cur_worker_address = cur_addr
        group._worker_addresses = [cur_addr, peer_addr]
        group._coll_manager = mock.Mock()
        group._collective = mock.Mock()
        group._collective._worker_manager = mock.Mock()
        group._aborted_event = threading.Event()
        return group

    def test_no_abort_when_peer_alive_and_epoch_unchanged(self):
        """The common case: rendezvous continues without raising."""
        group = self._make_group()
        group._coll_manager.get_collective_group_epoch.return_value = 3
        group._collective._worker_manager.get_worker_info.return_value = mock.Mock(
            alive=True
        )

        # Should not raise.
        group._raise_if_rendezvous_should_abort(barrier_epoch=3)

    def test_aborts_on_epoch_advance(self):
        """Another live watcher already reset the group — bail and clear stale state."""
        group = self._make_group()
        group._mc_group = mock.Mock()
        group._coll_manager.get_collective_group_epoch.return_value = 4
        group._collective._worker_manager.get_worker_info.return_value = mock.Mock(
            alive=True
        )

        with pytest.raises(MCProcessGroupError, match="was reset during rendezvous"):
            group._raise_if_rendezvous_should_abort(barrier_epoch=3)

        assert group._group_info is None
        assert group._mc_group is None

    def test_aborts_when_peer_marked_dead(self):
        """Primary escape path: peer's ``WorkerInfo.alive`` went false.

        This is the 2-peer case the epoch check alone cannot cover — no
        other watcher is around to advance the epoch, so we fall back to
        directly querying peer liveness.
        """
        group = self._make_group()
        group._coll_manager.get_collective_group_epoch.return_value = 3
        group._collective._worker_manager.get_worker_info.return_value = mock.Mock(
            alive=False
        )

        with pytest.raises(MCProcessGroupError, match="became unreachable"):
            group._raise_if_rendezvous_should_abort(barrier_epoch=3)

    def test_aborts_when_peer_worker_info_missing(self):
        """Completely evicted peer: ``get_worker_info`` returns ``None``."""
        group = self._make_group()
        group._coll_manager.get_collective_group_epoch.return_value = 3
        group._collective._worker_manager.get_worker_info.return_value = None

        with pytest.raises(MCProcessGroupError, match="became unreachable"):
            group._raise_if_rendezvous_should_abort(barrier_epoch=3)

    def test_does_not_query_self_liveness(self):
        """The current worker is the one running the check — no need to look it up."""
        cur_addr = WorkerAddress("self", 0)
        peer_addr = WorkerAddress("peer", 0)
        group = self._make_group(cur_addr=cur_addr, peer_addr=peer_addr)
        group._coll_manager.get_collective_group_epoch.return_value = 3
        group._collective._worker_manager.get_worker_info.return_value = mock.Mock(
            alive=True
        )

        group._raise_if_rendezvous_should_abort(barrier_epoch=3)

        queried = [
            call.args[0]
            for call in group._collective._worker_manager.get_worker_info.call_args_list
        ]
        assert cur_addr not in queried
        assert peer_addr in queried

    def test_epoch_check_runs_before_peer_check(self):
        """If the epoch has already advanced we shouldn't bother with liveness."""
        group = self._make_group()
        group._coll_manager.get_collective_group_epoch.return_value = 99

        with pytest.raises(MCProcessGroupError, match="was reset"):
            group._raise_if_rendezvous_should_abort(barrier_epoch=0)

        group._collective._worker_manager.get_worker_info.assert_not_called()


class TestMasterPortLifecycleOnFailedInit:
    """Regression tests for issue #5: ``master_port`` orphaning on failed init.

    Before the fix, rank 0 only reset the master port on the SUCCESS path of
    ``_init_process_group``.  A failure between ``set_master_port_info`` and
    ``mc_group.init`` (the usual being the new ``_raise_if_rendezvous_should_abort``
    escape hatch firing) left the central ``CollectiveGroupInfo.master_port``
    pointing at a now-unused port number, so the next retry entering
    ``_init_process_group`` without an intervening ``unregister_collective_group``
    had a window where a non-master would read the stale port and try a TCP
    rendezvous against a socket nobody is listening on.
    """

    @staticmethod
    def _make_group(
        rank: int,
        *,
        group_name: str = "cg-test",
        world_size: int = 2,
    ) -> CollectiveGroup:
        cur_addr = WorkerAddress("self", 0)
        peer_addr = WorkerAddress("peer", 0)
        worker_addresses = [cur_addr, peer_addr] if rank == 0 else [peer_addr, cur_addr]

        group_info = mock.Mock()
        group_info.group_name = group_name
        group_info.world_size = world_size
        group_info.master_addr = "127.0.0.1"

        group = object.__new__(CollectiveGroup)
        group._group_info = group_info
        group._group_name = group_name
        group._cur_worker_address = cur_addr
        group._worker_addresses = worker_addresses
        group._rank = rank
        group._lock = threading.RLock()
        group._init_lock = threading.Lock()
        group._aborted_event = threading.Event()
        group._initialized_epoch = None
        group._coll_manager = mock.Mock()
        group._coll_manager.get_collective_group_epoch.return_value = 0
        group._coll_manager.get_collective_group_barrier_count.return_value = world_size
        group._collective = mock.Mock()
        group._collective._worker_manager = mock.Mock()
        group._collective._worker_manager.get_worker_info.return_value = mock.Mock(
            alive=True
        )
        group._worker = mock.Mock()
        group._worker.acquire_free_port.return_value = 55555
        group._mc_group = mock.Mock()
        group._mc_group.is_initialized = False
        group._logger = mock.Mock()
        # Short-circuit ``_init_group``: group_info and mc_group are already set.
        group._init_group = mock.Mock()
        return group

    @staticmethod
    def _fake_tcp_store(port: int = 55555, world_size: int = 2):
        store = mock.Mock()
        store.port = port
        store.add.return_value = world_size
        return store

    def test_rank0_resets_master_port_on_success(self):
        """Preserves original behaviour — the port doesn't leak across groups."""
        group = self._make_group(rank=0)

        with mock.patch(
            "torch.distributed.TCPStore",
            return_value=self._fake_tcp_store(),
        ):
            group._init_process_group()

        group._coll_manager.set_master_port_info.assert_called_once_with(
            "cg-test", 55555, epoch=0
        )
        group._coll_manager.reset_master_port_info.assert_called_once_with(
            "cg-test", expected_port=55555, epoch=0
        )
        group._mc_group.init.assert_called_once()

    def test_rank0_resets_master_port_when_rendezvous_aborts(self):
        """Regression: the port must be released even if rendezvous raises.

        Simulates an abort from ``_raise_if_rendezvous_should_abort`` landing
        in the barrier loop AFTER the port was published.
        """
        from rlinf.scheduler.collective.multi_channel_pg import MCProcessGroupError

        group = self._make_group(rank=0)
        # Barrier never completes, so the loop ticks until the abort-check
        # interval elapses.  Arrange for the abort-check to raise on its
        # first invocation.
        group._coll_manager.get_collective_group_barrier_count.return_value = 0
        group._raise_if_rendezvous_should_abort = mock.Mock(
            side_effect=MCProcessGroupError("peer died during rendezvous")
        )

        with mock.patch(
            "torch.distributed.TCPStore",
            return_value=self._fake_tcp_store(),
        ):
            with pytest.raises(MCProcessGroupError):
                group._init_process_group()

        group._coll_manager.set_master_port_info.assert_called_once_with(
            "cg-test", 55555, epoch=0
        )
        # The critical assertion: reset fired despite the raise.
        group._coll_manager.reset_master_port_info.assert_called_once_with(
            "cg-test", expected_port=55555, epoch=0
        )
        # And the underlying process-group init was never reached.
        group._mc_group.init.assert_not_called()

    def test_rank0_resets_master_port_when_mc_group_init_raises(self):
        """Port must also be released if ``mc_group.init`` itself fails."""
        from rlinf.scheduler.collective.multi_channel_pg import MCProcessGroupError

        group = self._make_group(rank=0)
        group._mc_group.init.side_effect = RuntimeError("nccl init failed")

        with mock.patch(
            "torch.distributed.TCPStore",
            return_value=self._fake_tcp_store(),
        ):
            with pytest.raises(MCProcessGroupError, match="nccl init failed"):
                group._init_process_group()

        group._coll_manager.set_master_port_info.assert_called_once()
        group._coll_manager.reset_master_port_info.assert_called_once_with(
            "cg-test", expected_port=55555, epoch=0
        )

    def test_rank0_does_not_reset_if_port_was_never_published(self):
        """A failure BEFORE ``set_master_port_info`` must not trigger a reset.

        Prevents clobbering a master_port that some OTHER flow legitimately
        published (pathological, but cheap to guard against).
        """
        group = self._make_group(rank=0)

        with mock.patch(
            "torch.distributed.TCPStore",
            side_effect=RuntimeError("no free ports"),
        ):
            with pytest.raises(RuntimeError, match="no free ports"):
                group._init_process_group()

        group._coll_manager.set_master_port_info.assert_not_called()
        group._coll_manager.reset_master_port_info.assert_not_called()

    def test_non_master_does_not_touch_master_port(self):
        """Only rank 0 owns the master-port lifecycle."""
        group = self._make_group(rank=1)
        group._coll_manager.get_master_port_info.return_value = 55555

        with mock.patch(
            "torch.distributed.TCPStore",
            return_value=self._fake_tcp_store(),
        ):
            group._init_process_group()

        group._coll_manager.set_master_port_info.assert_not_called()
        group._coll_manager.reset_master_port_info.assert_not_called()
        group._mc_group.init.assert_called_once()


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

    Performs N cycles of ``mc_group.init`` + ``shutdown(peer_dead=True)``
    and asserts that no PGs leak in PyTorch's ``_world.pg_map``.
    Must be a module-level function so ``multiprocessing.spawn`` can pickle it.
    """
    import torch.distributed as dist
    from torch.distributed.distributed_c10d import _world

    from rlinf.scheduler.collective.collective_group import CollectiveGroup
    from rlinf.scheduler.collective.multi_channel_pg import (
        MultiChannelProcessGroup,
    )
    from rlinf.scheduler.hardware import AcceleratorType
    from rlinf.scheduler.manager import CollectiveGroupInfo
    from rlinf.scheduler.manager.worker_manager import WorkerInfo
    from rlinf.scheduler.worker import WorkerAddress

    logger = logging.getLogger(f"gloo_leak_worker_rank{rank}")
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = "2"
    os.environ["RANK"] = str(rank)

    dist.init_process_group(backend="gloo")
    group_info = CollectiveGroupInfo(
        group_name="test_gloo_leak",
        workers=[
            WorkerInfo(
                address=WorkerAddress("test_gloo_leak", ranks=0),
                alive=True,
                unique_id="u0",
                node_ip="127.0.0.1",
                actor_name="actor0",
                rank=0,
                group_world_size=2,
                cluster_node_rank=0,
                accelerator_type=AcceleratorType.NO_ACCEL,
                accelerator_model="cpu",
                accelerator_rank=-1,
                node_port=10001,
                available_accelerators=[],
                hardware_infos=[],
            ),
            WorkerInfo(
                address=WorkerAddress("test_gloo_leak", ranks=1),
                alive=True,
                unique_id="u1",
                node_ip="127.0.0.1",
                actor_name="actor1",
                rank=1,
                group_world_size=2,
                cluster_node_rank=0,
                accelerator_type=AcceleratorType.NO_ACCEL,
                accelerator_model="cpu",
                accelerator_rank=-1,
                node_port=10002,
                available_accelerators=[],
                hardware_infos=[],
            ),
        ],
        master_addr="127.0.0.1",
    )
    mc_group = MultiChannelProcessGroup(
        cur_rank=rank,
        num_channels=CollectiveGroup.POOL_SIZE,
        group_info=group_info,
        logger=logger,
    )
    num_cycles = len(cycle_ports)
    for i in range(num_cycles):
        mc_group.init(
            init_method=f"tcp://127.0.0.1:{cycle_ports[i]}",
            world_size=2,
            rank=rank,
            group_name=f"test_gloo_leak_cycle{i}",
        )
        pg_count_before = len(_world.pg_map)
        mc_group.shutdown(peer_dead=True)
        pg_count_after = len(_world.pg_map)
        assert pg_count_after <= pg_count_before - 1, (
            f"Cycle {i}: shutdown(peer_dead=True) leaked GLOO PGs. "
            f"Before={pg_count_before}, After={pg_count_after}"
        )
        mc_group._is_initialized = False

    dist.destroy_process_group()


class TestGlooShutdownCleansUp:
    """Verify that ``shutdown(peer_dead=True)`` fully destroys GLOO PGs.

    Regression: ``_force_unregister_process_group`` only removed PGs from
    PyTorch's registry but never closed the underlying TCP sockets / threads.
    After many recovery cycles the surviving peer would leak GLOO PGs until
    it ran out of file descriptors or ephemeral ports, and the collective
    could never re-establish.
    """

    @staticmethod
    def _make_gloo_mc_group():
        """Create a GLOO-only MultiChannelProcessGroup for two local ranks."""
        from rlinf.scheduler.collective.multi_channel_pg import (
            MultiChannelProcessGroup,
        )
        from rlinf.scheduler.hardware import AcceleratorType
        from rlinf.scheduler.manager import CollectiveGroupInfo
        from rlinf.scheduler.manager.worker_manager import WorkerInfo

        group_info = CollectiveGroupInfo(
            group_name="test_gloo_leak",
            workers=[
                WorkerInfo(
                    address=WorkerAddress("test_gloo_leak", ranks=0),
                    alive=True,
                    unique_id="u0",
                    node_ip="127.0.0.1",
                    actor_name="actor0",
                    rank=0,
                    group_world_size=2,
                    cluster_node_rank=0,
                    accelerator_type=AcceleratorType.NO_ACCEL,
                    accelerator_model="cpu",
                    accelerator_rank=-1,
                    node_port=10001,
                    available_accelerators=[],
                    hardware_infos=[],
                ),
                WorkerInfo(
                    address=WorkerAddress("test_gloo_leak", ranks=1),
                    alive=True,
                    unique_id="u1",
                    node_ip="127.0.0.1",
                    actor_name="actor1",
                    rank=1,
                    group_world_size=2,
                    cluster_node_rank=0,
                    accelerator_type=AcceleratorType.NO_ACCEL,
                    accelerator_model="cpu",
                    accelerator_rank=-1,
                    node_port=10002,
                    available_accelerators=[],
                    hardware_infos=[],
                ),
            ],
            master_addr="127.0.0.1",
        )
        mc_group = MultiChannelProcessGroup(
            cur_rank=0,
            num_channels=CollectiveGroup.POOL_SIZE,
            group_info=group_info,
        )
        return mc_group

    def test_shutdown_peer_dead_destroys_gloo_pgs(self):
        """``shutdown(peer_dead=True)`` must call ``destroy_process_group``
        on GLOO PGs, not just remove them from the registry.

        This is a regression test for the bug where ``_force_unregister_process_group``
        was used for ALL backends on the ``peer_dead=True`` path, leaking the
        GLOO PGs' TCP sockets and background threads.
        """
        from rlinf.scheduler.collective.multi_channel_pg import (
            MultiChannelProcessGroup,
        )

        mc_group = self._make_gloo_mc_group()
        mc_group._is_initialized = True

        # Fabricate a mock gloo PG and put it into the send/recv slots.
        mock_gloo_pg = mock.MagicMock()
        mock_gloo_pg.name.return_value = "gloo"
        # _is_nccl_pg should return False for gloo PGs.
        mc_group._send_gloo_process_groups[0] = mock_gloo_pg
        mc_group._recv_gloo_process_groups[0] = mock_gloo_pg

        # Also place an accelerator CCL PG in the accel slots to verify it takes
        # the force-unregister path on all accelerator platforms (including those
        # without ProcessGroupNCCL such as Ascend and MUSA).
        mock_accel_pg = mock.MagicMock()
        mc_group._send_accel_ccl_process_groups[0] = mock_accel_pg
        mc_group._recv_accel_ccl_process_groups[0] = mock_accel_pg

        with (
            mock.patch(
                "rlinf.scheduler.collective.multi_channel_pg.dist.destroy_process_group"
            ) as mock_destroy,
            mock.patch.object(
                MultiChannelProcessGroup,
                "_force_unregister_process_group",
            ) as mock_force_unregister,
        ):
            mc_group.shutdown(peer_dead=True)

        # GLOO PGs must go through destroy_process_group.
        gloo_destroyed = any(
            call.args == (mock_gloo_pg,) for call in mock_destroy.call_args_list
        )
        assert gloo_destroyed, (
            "GLOO PGs must be destroyed via destroy_process_group even "
            "when peer_dead=True"
        )

        # Accelerator CCL PGs must go through _force_unregister_process_group.
        accel_force_unregistered = any(
            call.args == (mock_accel_pg,)
            for call in mock_force_unregister.call_args_list
        )
        assert accel_force_unregistered, (
            "Accelerator CCL PGs must be force-unregistered when peer_dead=True"
        )

    def test_shutdown_peer_alive_destroys_all_pgs(self):
        """``shutdown(peer_dead=False)`` must call ``destroy_process_group``
        for all PGs regardless of backend."""
        from rlinf.scheduler.collective.multi_channel_pg import (
            MultiChannelProcessGroup,
        )

        mc_group = self._make_gloo_mc_group()
        mc_group._is_initialized = True

        mock_gloo_pg = mock.MagicMock()
        mock_nccl_pg = mock.MagicMock()
        mc_group._send_gloo_process_groups[0] = mock_gloo_pg
        mc_group._send_accel_ccl_process_groups[0] = mock_nccl_pg

        with (
            mock.patch(
                "rlinf.scheduler.collective.multi_channel_pg.dist.destroy_process_group"
            ) as mock_destroy,
            mock.patch.object(
                MultiChannelProcessGroup,
                "_force_unregister_process_group",
            ) as mock_force_unregister,
        ):
            mc_group.shutdown(peer_dead=False)

        assert mock_destroy.call_count >= 2, (
            "All PGs must be destroyed via destroy_process_group when peer_dead=False"
        )
        mock_force_unregister.assert_not_called()

    def test_repeated_shutdown_does_not_leak_gloo_resources(self):
        """After N cycles of init + shutdown(peer_dead=True), verify that
        no GLOO PGs remain in PyTorch's global registry.

        This requires a real gloo init (subprocess) because we need actual
        PG objects in ``_world.pg_map``, not mocks.
        """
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

    def test_is_nccl_pg_and_force_unregister_on_real_process_groups(self):
        """_is_nccl_pg must detect PyTorch 2.x ProcessGroup wrappers by backend."""
        from datetime import timedelta

        import torch
        import torch.distributed as dist

        from rlinf.scheduler.collective.multi_channel_pg import (
            MultiChannelProcessGroup,
        )

        gloo_pg = MultiChannelProcessGroup._create_process_group(
            backend="gloo",
            store=dist.HashStore(),
            rank=0,
            world_size=1,
            group_name="test_is_nccl_pg_gloo",
            timeout=timedelta(seconds=5),
        )
        try:
            assert MultiChannelProcessGroup._is_nccl_pg(gloo_pg) is False
        finally:
            dist.destroy_process_group(gloo_pg)

        if torch.cuda.is_available():
            nccl_pg = MultiChannelProcessGroup._create_process_group(
                backend="nccl",
                store=dist.HashStore(),
                rank=0,
                world_size=1,
                group_name="test_is_nccl_pg_nccl",
                timeout=timedelta(seconds=5),
            )
            assert MultiChannelProcessGroup._is_nccl_pg(nccl_pg) is True
            MultiChannelProcessGroup._force_unregister_process_group(nccl_pg)
            # Recreating the same name must succeed once unregistered.
            nccl_pg_recreated = MultiChannelProcessGroup._create_process_group(
                backend="nccl",
                store=dist.HashStore(),
                rank=0,
                world_size=1,
                group_name="test_is_nccl_pg_nccl",
                timeout=timedelta(seconds=5),
            )
            dist.destroy_process_group(nccl_pg_recreated)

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

    def test_collective_work_queue_discard_no_drop_when_thread_exits_after_join(self):
        """discard_and_shutdown must return queued items if thread exits before lock acquisition."""
        import logging

        from rlinf.scheduler.collective.async_work import AsyncFuncWork
        from rlinf.scheduler.collective.collective_group import CollectiveWorkQueue

        wq = CollectiveWorkQueue(CollectiveWorkQueue.SEND, logging.getLogger("test_wq"))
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
        late_items_seen: list = []

        def release_during_join(timeout=None):
            release.set()
            orig_join(timeout=5.0)

        wq._thread.join = release_during_join
        done, returned = wq.discard_and_shutdown(
            timeout=0.01, on_late_replay=late_items_seen.extend
        )
        assert done is True
        assert [comm_id for _, comm_id, _ in returned] == [1]
        assert late_items_seen == []

    def test_reset_master_port_info_respects_expected_port(self):
        """Conditional reset_master_port_info must not clear a port published by a newer epoch."""
        from rlinf.scheduler.manager.coll_manager import (
            CollectiveGroupInfo,
            CollectiveManager,
        )
        from rlinf.scheduler.manager.worker_manager import WorkerInfo

        cm = CollectiveManager.__new__(CollectiveManager)
        cm._name_info_map = {}
        cm._group_epoch_map = {}
        cm._group_port_epoch_map = {}
        cm._group_barrier_members = {}

        wi = WorkerInfo(
            address=WorkerAddress("g", 0),
            actor_name="g:0",
            rank=0,
            group_world_size=1,
            cluster_node_rank=0,
            accelerator_type="NO_ACCEL",
            accelerator_model="",
            accelerator_rank=-1,
            node_ip="127.0.0.1",
            node_port=12345,
            available_accelerators=[],
            hardware_infos=[],
            unique_id="u0",
        )
        cm.register_collective_group(CollectiveGroupInfo("cg", [wi], "127.0.0.1"))
        cm.set_master_port_info("cg", 22222)

        cm.reset_master_port_info("cg", expected_port=11111)
        assert cm.get_master_port_info("cg") == 22222

        cm.reset_master_port_info("cg", expected_port=22222)
        assert cm.get_master_port_info("cg") is None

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
        worker._comm_lock = threading.RLock()
        worker._handled_dead_unique_ids = {}
        worker.log_debug = mock.MagicMock()

        dead_addr = WorkerAddress("peer", 1)
        fake_group = mock.MagicMock()
        fake_group._worker_addresses = [WorkerAddress("self", 0), dead_addr]
        fake_group._group_info = mock.MagicMock(
            workers=[mock.MagicMock(address=dead_addr, unique_id="dead-uid")]
        )
        worker._collective = mock.MagicMock()
        worker._collective._name_group_map = {"cg-self-peer": fake_group}

        fake_cm = mock.MagicMock()
        with mock.patch(
            "rlinf.scheduler.manager.CollectiveManager.get_proxy",
            return_value=fake_cm,
        ):
            ret = worker.on_concerned_worker_death(dead_addr, dead_unique_id="dead-uid")

        assert ret == {
            "dead_worker_address": "peer:1",
            "removed_groups": ["cg-self-peer"],
        }

    def test_concurrent_init_process_group_runs_single_rendezvous(self):
        """Concurrent queue threads must serialize _init_process_group so only one TCPStore is bound."""
        group = TestMasterPortLifecycleOnFailedInit._make_group(rank=0)
        entered_init = threading.Event()
        release_init = threading.Event()

        def slow_mc_init(**_kwargs):
            entered_init.set()
            assert release_init.wait(timeout=5.0)
            group._mc_group.is_initialized = True

        group._mc_group.init.side_effect = slow_mc_init
        errors: list[BaseException] = []

        def run_init():
            try:
                group._init_process_group()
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

            t2 = threading.Thread(target=run_init)
            t2.start()
            # Give t2 a moment to contend on the init path while t1 is outside _lock.
            time.sleep(0.05)
            release_init.set()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)

        assert not errors
        assert store_cls.call_count == 1
        assert group._coll_manager.set_master_port_info.call_count == 1
        assert group._mc_group.init.call_count == 1
        assert group._initialized_epoch == 0

    def test_check_collective_group_liveness_resets_on_epoch_advance(self):
        """Alive peer with an advanced group epoch must still trigger local group reset."""
        worker = Worker.__new__(Worker)
        worker._comm_lock = threading.RLock()
        worker._self_dispatch_lock = threading.Lock()
        worker._self_dispatched_groups = set()
        worker._worker_address = WorkerAddress("self", 0)
        peer_addr = WorkerAddress("peer", 0)

        fake_group = mock.MagicMock()
        fake_group._initialized_epoch = 0
        fake_group._group_info = mock.MagicMock(
            workers=[
                mock.MagicMock(address=worker._worker_address, unique_id="u-self"),
                mock.MagicMock(address=peer_addr, unique_id="u-peer"),
            ]
        )
        worker._collective = mock.MagicMock()
        worker._collective._name_group_map = {"cg-self-peer": fake_group}
        worker._worker_manager = mock.MagicMock()
        worker._worker_manager.get_worker_info.return_value = mock.MagicMock(
            alive=True, actor_name="peer:0", unique_id="u-peer"
        )

        with mock.patch.object(Worker, "check_worker_alive", return_value=True):
            # Matching epoch: no reset.
            worker._collective._coll_manager.get_collective_group_epoch.return_value = 0
            worker.check_collective_group_liveness("cg-self-peer")
            fake_group.reset_on_failure.assert_not_called()

            # Peer advanced epoch after transient init/transport failure: reset locally.
            worker._collective._coll_manager.get_collective_group_epoch.return_value = 1
            worker.check_collective_group_liveness("cg-self-peer")
            fake_group.reset_on_failure.assert_called_once_with(peer_dead=True)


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


class TestPhase1Hardening:
    """Real-process and contract tests for Phase-1 scaling, liveness, and rebuild invariants."""

    def test_default_sync_recv_fails_fast_on_peer_sigkill(self, cluster: Cluster):
        """Sync Gloo recv fails fast with MCProcessGroupError when non-recoverable peer dies."""
        recv_g = FailFastCollectiveWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="p1_ff_recv",
        )
        send_g = FailFastCollectiveWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="p1_ff_send",
            failover=False,
        )
        try:
            r_warm = recv_g.recv_obj_catch("p1_ff_send", 0)
            s_warm = send_g.send_obj("p1_ff_recv", 0, "warm")
            assert r_warm.wait()[0][0] == "returned"
            assert r_warm.wait()[0][2] == "warm"
            s_warm.wait()

            sender_pid = send_g.get_pid().wait()[0]
            blk = recv_g.recv_obj_catch("p1_ff_send", 0)
            time.sleep(0.5)
            t_kill = time.monotonic()
            os.kill(sender_pid, signal.SIGKILL)
            res = blk.wait()[0]
            dt = time.monotonic() - t_kill
            assert res[0] == "raised", f"Expected MCProcessGroupError, got {res}"
            assert res[2] == "MCProcessGroupError"
            assert dt < 10.0, f"Expected fast fail <10s, took {dt:.2f}s"
        finally:
            send_g.shutdown()
            recv_g.shutdown()

    def test_mid_rendezvous_peer_sigkill_fails_fast(self, cluster: Cluster):
        """Peer death during PG rendezvous aborts cleanly instead of hanging."""
        send_g = FailFastCollectiveWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="p1_rdv_send",
        )
        recv_g = FailFastCollectiveWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="p1_rdv_recv",
            failover=False,
        )
        try:
            recv_pid = recv_g.get_pid().wait()[0]
            blk = send_g.recv_obj_catch("p1_rdv_recv", 0)
            time.sleep(0.5)
            t_kill = time.monotonic()
            os.kill(recv_pid, signal.SIGKILL)
            res = blk.wait()[0]
            dt = time.monotonic() - t_kill
            assert res[0] == "raised", f"Expected MCProcessGroupError, got {res}"
            assert res[2] == "MCProcessGroupError"
            assert dt < 10.0, f"Expected fast rendezvous abort <10s, took {dt:.2f}s"
        finally:
            recv_g.shutdown()
            send_g.shutdown()

    def test_gpu_nccl_oob_abort_and_rebuild_after_peer_sigkill(
        self, cluster: Cluster, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Out-of-band pg.abort unblocks GPU NCCL recv and allows clean rebuild on scale_up."""
        if cluster.num_accelerators < 2:
            pytest.skip("Requires at least 2 accelerators")
        from rlinf.scheduler import FlexiblePlacementStrategy
        from rlinf.scheduler.trace import (
            TRACE_PATH_ENV,
            load_scheduler_trace,
            validate_scheduler_trace,
        )

        trace_path = str(tmp_path / "gpu_oob_trace.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        recv_g = FailFastCollectiveWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=FlexiblePlacementStrategy([[0]]),
            name="p1_gpu_recv",
        )
        send_g = FailFastCollectiveWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=FlexiblePlacementStrategy([[1]]),
            name="p1_gpu_send",
            failover=False,
        )
        try:
            r_w = recv_g.recv_gpu_val("p1_gpu_send", 0)
            s_w = send_g.send_gpu_catch("p1_gpu_recv", 0, 7.0)
            assert r_w.wait()[0] == 7.0
            assert s_w.wait()[0][0] == "returned"

            sender_pid = send_g.get_pid().wait()[0]
            blk = recv_g.recv_gpu_val("p1_gpu_send", 0)
            time.sleep(0.5)
            t_kill = time.monotonic()
            os.kill(sender_pid, signal.SIGKILL)
            blk.wait()
            assert time.monotonic() - t_kill < 10.0

            # Explicit scale_down + scale_up rebuilds NCCL PG cleanly on the same GPUs.
            send_g.scale_down([0], force=True)
            send_g.scale_up(FlexiblePlacementStrategy([[1]]))
            r_new = recv_g.recv_gpu_val("p1_gpu_send", 0)
            s_new = send_g.send_gpu_catch("p1_gpu_recv", 0, 99.0)
            assert r_new.wait()[0] == 99.0
            assert s_new.wait()[0][0] == "returned"
        finally:
            send_g.shutdown()
            recv_g.shutdown()

        records = load_scheduler_trace(trace_path)
        events = {r["event"] for r in records}
        for required_event in (
            "pg_init_complete",
            "pg_oob_abort",
            "pg_reset_complete",
            "scale_down_start",
            "scale_down_end",
            "scale_up_start",
            "scale_up_end",
        ):
            assert required_event in events, (
                f"Expected '{required_event}' in trace; saw {sorted(events)}"
            )
        validate_scheduler_trace(records)

    def test_command_manager_wakes_waiter_and_fences_incarnation(self):
        """CommandManager immediately wakes waiters when target unregisters and rejects stale incarnations."""
        import asyncio

        from rlinf.scheduler.manager.command_manager import CommandManager
        from rlinf.scheduler.worker.worker import WorkerCMD, WorkerCMDType

        cm = object.__new__(CommandManager)
        cm._request_queue_map = {}
        cm._response_queue_map = {}
        cm._request_owner_map = {}
        cm._active_unique_ids = {}
        cm._pending_targets_map = {}
        cm._lock = asyncio.Lock()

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

        wm = object.__new__(WorkerManager)
        wm._root_workers = []
        wm._concerned_worker_map = {}
        wm._pending_death_notifications = {}
        wm._worker_lifecycle_locks = {}
        wm._known_dead_workers = set()
        wm._liveness_lock = threading.RLock()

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

    def test_coll_manager_master_port_is_epoch_scoped(self):
        """CollectiveManager rejects stale-epoch master_port writes and cross-epoch reads."""
        from rlinf.scheduler.manager.coll_manager import (
            CollectiveGroupInfo,
            CollectiveManager,
        )

        cm = object.__new__(CollectiveManager)
        cm._name_info_map = {}
        cm._group_epoch_map = {}
        cm._group_port_epoch_map = {}
        cm._group_barrier_members = {}

        ginfo = CollectiveGroupInfo(
            group_name="cg-epoch-port", workers=[], master_addr="127.0.0.1"
        )
        cm.register_collective_group(ginfo)
        assert cm.get_collective_group_epoch("cg-epoch-port") == 0
        cm.set_master_port_info("cg-epoch-port", 23456, epoch=0)
        assert cm.get_master_port_info("cg-epoch-port", epoch=0) == 23456
        assert cm.get_master_port_info("cg-epoch-port", epoch=1) is None

        cm.advance_collective_group_epoch("cg-epoch-port")
        assert cm.get_master_port_info("cg-epoch-port", epoch=0) is None
        assert cm.get_master_port_info("cg-epoch-port", epoch=1) is None
        with pytest.raises(ValueError, match="Stale epoch 0"):
            cm.set_master_port_info("cg-epoch-port", 23457, epoch=0)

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


class TestStatefulPropertyModels:
    """Hypothesis RuleBasedStateMachine stateful property tests against real scheduler code."""

    def test_control_plane_stateful_property_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Fuzz real WorkerManager + CommandManager + CollectiveManager via Hypothesis."""
        import asyncio

        from hypothesis import settings
        from hypothesis import strategies as st
        from hypothesis.stateful import (
            RuleBasedStateMachine,
            invariant,
            rule,
            run_state_machine_as_test,
        )

        from rlinf.scheduler.hardware import AcceleratorType
        from rlinf.scheduler.manager.coll_manager import (
            CollectiveGroupInfo,
            CollectiveManager,
        )
        from rlinf.scheduler.manager.command_manager import CommandManager
        from rlinf.scheduler.manager.worker_manager import WorkerInfo, WorkerManager
        from rlinf.scheduler.trace import (
            TRACE_PATH_ENV,
            load_scheduler_trace,
            validate_scheduler_trace,
        )
        from rlinf.scheduler.worker.worker import (
            WorkerCMD,
            WorkerCMDResponse,
            WorkerCMDType,
        )

        slots = [WorkerAddress("pbt_grp", r) for r in range(3)]
        pg_names = ["pg_01", "pg_12"]
        total_trace_events = 0
        trial_counter = [0]

        class ControlPlaneStateMachine(RuleBasedStateMachine):
            def __init__(self):
                super().__init__()
                trial_counter[0] += 1
                self.trace_path = str(
                    tmp_path / f"pbt_control_plane_{trial_counter[0]}.jsonl"
                )
                monkeypatch.setenv(TRACE_PATH_ENV, self.trace_path)
                self.loop = asyncio.new_event_loop()
                self.wm = object.__new__(WorkerManager)
                self.wm._root_workers = []
                self.wm._concerned_worker_map = {}
                self.wm._pending_death_notifications = {}
                self.wm._worker_lifecycle_locks = {}
                self.wm._known_dead_workers = set()
                self.wm._liveness_lock = threading.RLock()

                self.cm = object.__new__(CommandManager)
                self.cm._request_queue_map = {}
                self.cm._response_queue_map = {}
                self.cm._request_owner_map = {}
                self.cm._active_unique_ids = {}
                self.cm._pending_targets_map = {}
                self.cm._lock = asyncio.Lock()

                self.coll = object.__new__(CollectiveManager)
                self.coll._name_info_map = {}
                self.coll._group_epoch_map = {}
                self.coll._group_port_epoch_map = {}
                self.coll._group_barrier_members = {}

                # Reference model state
                self.uid_seq = 0
                self.req_seq = 0
                self.port_seq = 25000
                self.slot_active_uid: dict[WorkerAddress, str | None] = {}
                self.slot_history: dict[WorkerAddress, list[str]] = {
                    s: [] for s in slots
                }
                self.dead_uids: set[str] = set()
                self.slot_version: dict[WorkerAddress, int] = {}
                self.pending_reqs: dict[WorkerAddress, list[str]] = {
                    s: [] for s in slots
                }
                self.pg_epochs: dict[str, int] = {}
                self.pg_ports: dict[str, tuple[int, int] | None] = {}
                self.rank0_ever_registered = False

            def teardown(self):
                nonlocal total_trace_events
                self.loop.close()
                records = load_scheduler_trace(self.trace_path)
                total_trace_events += len(records)
                validate_scheduler_trace(records)

            def _make_info(
                self, addr: WorkerAddress, uid: str, version: int
            ) -> WorkerInfo:
                return WorkerInfo(
                    address=addr,
                    actor_name=addr.get_name(),
                    rank=addr.rank,
                    group_world_size=version,
                    cluster_node_rank=0,
                    accelerator_type=AcceleratorType.NO_ACCEL,
                    accelerator_model="",
                    accelerator_rank=-1,
                    node_ip="127.0.0.1",
                    node_port=10000 + addr.rank,
                    available_accelerators=[],
                    hardware_infos=[],
                    unique_id=uid,
                    alive=True,
                )

            def _pick_uid(self, addr: WorkerAddress, pick_stale: bool) -> str | None:
                hist = self.slot_history[addr]
                if not hist:
                    return None
                if pick_stale:
                    stale = [u for u in hist if u != self.slot_active_uid.get(addr)]
                    return stale[0] if stale else hist[0]
                return self.slot_active_uid.get(addr) or hist[-1]

            @rule(rank=st.integers(0, 2))
            def register_worker(self, rank: int):
                addr = slots[rank]
                if self.slot_active_uid.get(addr) is not None:
                    return
                self.uid_seq += 1
                uid = f"u{self.uid_seq}"
                ver = self.uid_seq
                info = self._make_info(addr, uid, ver)
                self.wm.register_worker(addr, info)
                self.loop.run_until_complete(self.cm.register_worker(addr, uid))
                self.slot_active_uid[addr] = uid
                self.slot_history[addr].append(uid)
                self.slot_version[addr] = ver
                if addr.rank == 0:
                    self.rank0_ever_registered = True

            @rule(rank=st.integers(0, 2), pick_stale=st.booleans())
            def update_worker_info(self, rank: int, pick_stale: bool):
                addr = slots[rank]
                uid = self._pick_uid(addr, pick_stale)
                if uid is None or self.wm.get_worker_info(addr) is None:
                    return
                new_ver = self.uid_seq + 1000
                info = self._make_info(addr, uid, new_ver)
                self.wm.update_worker_info(addr, info)
                if self.slot_active_uid.get(addr) == uid:
                    self.slot_version[addr] = new_ver

            @rule(rank=st.integers(0, 2), pick_stale=st.booleans())
            def unregister_worker(self, rank: int, pick_stale: bool):
                addr = slots[rank]
                uid = self._pick_uid(addr, pick_stale)
                if uid is None:
                    return
                was_active = self.slot_active_uid.get(addr) == uid
                self.wm.unregister_worker(addr, unique_id=uid)
                self.coll.unregister_collective_groups_for_dead_worker(
                    addr, dead_unique_id=uid
                )
                self.loop.run_until_complete(
                    self.cm.unregister_worker(addr, unique_id=uid)
                )
                if was_active:
                    self.dead_uids.add(uid)
                    self.slot_active_uid[addr] = None
                    for req_id in self.pending_reqs[addr]:
                        resp = self.loop.run_until_complete(
                            self.cm.get_response(req_id, nowait=True)
                        )
                        assert resp.success is False, (
                            f"Expected failed response for {req_id} after unregister"
                        )
                    self.pending_reqs[addr].clear()
                    for pg_name in list(self.pg_epochs.keys()):
                        self.pg_epochs[pg_name] = self.coll.get_collective_group_epoch(
                            pg_name
                        )
                        if self.coll.get_collective_group(pg_name) is None:
                            self.pg_ports[pg_name] = None

            @rule(
                rank=st.integers(0, 2),
                pick_stale=st.booleans(),
                no_return=st.booleans(),
            )
            def put_command(self, rank: int, pick_stale: bool, no_return: bool):
                addr = slots[rank]
                target_uid = self._pick_uid(addr, pick_stale) or "nonexistent-uid"
                self.req_seq += 1
                req_id = f"req-{self.req_seq}"
                cmd = WorkerCMD(
                    id=req_id,
                    function_name="update_state",
                    type=WorkerCMDType.INVOKE,
                    no_return=no_return,
                    target_unique_id=target_uid,
                )
                self.loop.run_until_complete(self.cm.put_command(addr, cmd))
                active_uid = self.slot_active_uid.get(addr)
                if active_uid == target_uid and active_uid is not None:
                    if not no_return:
                        self.pending_reqs[addr].append(req_id)
                elif not no_return:
                    resp = self.loop.run_until_complete(
                        self.cm.get_response(req_id, nowait=True)
                    )
                    assert resp.success is False, (
                        f"Stale cmd {req_id} targeting {target_uid} was not rejected "
                        f"(active={active_uid})"
                    )

            @rule(rank=st.integers(0, 2))
            def respond_command(self, rank: int):
                addr = slots[rank]
                if self.slot_active_uid.get(addr) is None:
                    return
                try:
                    cmd = self.loop.run_until_complete(
                        self.cm.get_command(addr, nowait=True)
                    )
                except asyncio.QueueEmpty:
                    return
                assert cmd.target_unique_id == self.slot_active_uid[addr], (
                    f"Live incarnation {self.slot_active_uid[addr]} received stale cmd "
                    f"targeting {cmd.target_unique_id}"
                )
                if not cmd.no_return:
                    resp = WorkerCMDResponse(
                        id=cmd.id,
                        worker_address=addr.get_name(),
                        rank=addr.rank,
                        function_name=cmd.function_name,
                        success=True,
                    )
                    self.loop.run_until_complete(self.cm.put_response(cmd.id, resp))
                    got = self.loop.run_until_complete(
                        self.cm.get_response(cmd.id, nowait=True)
                    )
                    assert got.success is True
                    if cmd.id in self.pending_reqs[addr]:
                        self.pending_reqs[addr].remove(cmd.id)

            @rule(pg_name=st.sampled_from(pg_names))
            def register_collective_group(self, pg_name: str):
                member_slots = (
                    [slots[0], slots[1]] if pg_name == "pg_01" else [slots[1], slots[2]]
                )
                if any(self.slot_active_uid.get(s) is None for s in member_slots):
                    return
                members = [self.wm.get_worker_info(s) for s in member_slots]
                ginfo = CollectiveGroupInfo(
                    group_name=pg_name, workers=members, master_addr="127.0.0.1"
                )
                prev_ep = self.pg_epochs.get(pg_name, 0)
                self.coll.register_collective_group(ginfo)
                new_ep = self.coll.get_collective_group_epoch(pg_name)
                assert new_ep >= prev_ep
                if new_ep != prev_ep:
                    self.pg_ports[pg_name] = None
                self.pg_epochs[pg_name] = new_ep

            @rule(
                pg_name=st.sampled_from(pg_names),
                epoch_delta=st.sampled_from([-1, 0, 1]),
            )
            def set_master_port(self, pg_name: str, epoch_delta: int):
                if self.coll.get_collective_group(pg_name) is None:
                    return
                self.port_seq += 1
                cur_ep = self.pg_epochs.get(pg_name, 0)
                ep = max(0, cur_ep + epoch_delta)
                if ep != cur_ep:
                    with pytest.raises(ValueError, match="Stale epoch"):
                        self.coll.set_master_port_info(pg_name, self.port_seq, epoch=ep)
                else:
                    self.coll.set_master_port_info(pg_name, self.port_seq, epoch=ep)
                    self.pg_ports[pg_name] = (cur_ep, self.port_seq)

            @rule(
                pg_name=st.sampled_from(pg_names),
                epoch_delta=st.sampled_from([-1, 0, 1]),
            )
            def get_master_port(self, pg_name: str, epoch_delta: int):
                cur_ep = self.pg_epochs.get(pg_name, 0)
                ep = max(0, cur_ep + epoch_delta)
                got = self.coll.get_master_port_info(pg_name, epoch=ep)
                expected = self.pg_ports.get(pg_name)
                if (
                    self.coll.get_collective_group(pg_name) is not None
                    and expected is not None
                    and expected[0] == ep
                    and cur_ep == ep
                ):
                    assert got == expected[1]
                else:
                    assert got is None

            @rule(pg_name=st.sampled_from(pg_names))
            def advance_epoch(self, pg_name: str):
                prev_ep = self.pg_epochs.get(pg_name, 0)
                new_ep = self.coll.advance_collective_group_epoch(pg_name)
                assert new_ep == prev_ep + 1
                self.pg_epochs[pg_name] = new_ep
                self.pg_ports[pg_name] = None

            @invariant()
            def check_control_plane_invariants(self):
                for addr in slots:
                    info = self.wm.get_worker_info(addr)
                    active_uid = self.slot_active_uid.get(addr)
                    if active_uid is None:
                        if info is not None:
                            assert info.alive is False, (
                                f"Dead slot {addr.get_name()} became alive ({info.unique_id})"
                            )
                            assert info.unique_id in self.dead_uids
                    else:
                        assert info is not None and info.alive is True
                        assert info.unique_id == active_uid
                        assert info.group_world_size == self.slot_version[addr]

                for pg_name in pg_names:
                    ginfo = self.coll.get_collective_group(pg_name)
                    if ginfo is not None:
                        for wi in ginfo.workers:
                            assert wi.unique_id not in self.dead_uids, (
                                f"PG {pg_name} still references dead incarnation {wi.unique_id}"
                            )

                master = self.wm.get_master_worker_of_group("pbt_grp")
                alive_ranks = sorted(
                    s.rank for s in slots if self.slot_active_uid.get(s) is not None
                )
                if not self.rank0_ever_registered or not alive_ranks:
                    assert master is None
                else:
                    assert master is not None and master.rank == alive_ranks[0]

        run_state_machine_as_test(
            ControlPlaneStateMachine,
            settings=settings(
                max_examples=40,
                stateful_step_count=50,
                deadline=None,
                derandomize=True,
                database=None,
            ),
        )
        assert total_trace_events > 100

    def test_topology_and_placement_stateful_property_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Fuzz real NodeProbe.merge_node_snapshots + placement strategies via Hypothesis."""
        from hypothesis import settings
        from hypothesis import strategies as st
        from hypothesis.stateful import (
            RuleBasedStateMachine,
            invariant,
            rule,
            run_state_machine_as_test,
        )

        from rlinf.scheduler import FlexiblePlacementStrategy, PackedPlacementStrategy
        from rlinf.scheduler.cluster.node import NodeGroupInfo, NodeInfo, NodeProbe
        from rlinf.scheduler.hardware import (
            Accelerator,
            AcceleratorType,
            HardwareInfo,
            HardwareResource,
        )
        from rlinf.scheduler.manager.node_manager import NodeManager
        from rlinf.scheduler.trace import (
            TRACE_PATH_ENV,
            load_scheduler_trace,
            validate_scheduler_trace,
        )

        total_trace_events = 0
        trial_counter = [0]

        def _make_node(
            rank: int, ray_id: str, ip: str, num_gpus: int, alive: bool = True
        ) -> NodeInfo:
            hw = HardwareResource(
                type=Accelerator.HW_TYPE,
                infos=[
                    HardwareInfo(
                        type=Accelerator.HW_TYPE,
                        model=f"{AcceleratorType.NV_GPU.value}:A100",
                    )
                    for _ in range(num_gpus)
                ],
            )
            return NodeInfo(
                node_labels=[],
                node_rank=rank,
                ray_id=ray_id,
                node_ip=ip,
                num_cpus=8,
                python_interpreter_path="/usr/bin/python3",
                hardware_resources=[hw],
                default_env_vars={},
                env_vars={},
                alive=alive,
            )

        def _make_cluster_view(nodes: list[NodeInfo], groups: list[NodeGroupInfo]):
            nm = object.__new__(NodeManager)
            nm._state_lock = threading.RLock()
            nm._nodes = nodes
            nm._node_groups = groups
            nm._cluster_cfg = None
            c = object.__new__(Cluster)
            c._node_manager = nm
            return c

        class TopologyStateMachine(RuleBasedStateMachine):
            def __init__(self):
                super().__init__()
                trial_counter[0] += 1
                self.trace_path = str(
                    tmp_path / f"pbt_topology_{trial_counter[0]}.jsonl"
                )
                monkeypatch.setenv(TRACE_PATH_ENV, self.trace_path)
                self.ray_seq = 0
                self.ip_seq = 0
                init_specs = [(0, 2), (1, 4), (2, 2)]
                self.nodes: list[NodeInfo] = []
                for rank, ngpu in init_specs:
                    self.ray_seq += 1
                    self.ip_seq += 1
                    self.nodes.append(
                        _make_node(
                            rank,
                            f"ray-{self.ray_seq}",
                            f"10.1.0.{self.ip_seq}",
                            ngpu,
                            alive=True,
                        )
                    )
                self.groups = [
                    NodeGroupInfo(
                        label=NodeGroupInfo.DEFAULT_GROUP_LABEL, nodes=list(self.nodes)
                    ),
                    NodeGroupInfo(
                        label=NodeGroupInfo.NODE_PLACEMENT_GROUP_LABEL,
                        nodes=list(self.nodes),
                        ignore_hardware=True,
                    ),
                ]
                cluster_ng = self.groups[0]
                self.expected_rank_by_ray: dict[str, int] = {
                    n.ray_id: n.node_rank for n in self.nodes
                }
                self.expected_hw_by_rank: dict[int, list[int]] = {
                    n.node_rank: list(cluster_ng.local_hardware_ranks[idx])
                    for idx, n in enumerate(cluster_ng.nodes)
                }

            def teardown(self):
                nonlocal total_trace_events
                records = load_scheduler_trace(self.trace_path)
                total_trace_events += len(records)
                validate_scheduler_trace(records)

            def _refresh(self, live_nodes: list[NodeInfo], match_by_rank: bool = False):
                refreshed_groups = [
                    NodeGroupInfo(
                        label=NodeGroupInfo.DEFAULT_GROUP_LABEL, nodes=list(live_nodes)
                    ),
                    NodeGroupInfo(
                        label=NodeGroupInfo.NODE_PLACEMENT_GROUP_LABEL,
                        nodes=list(live_nodes),
                        ignore_hardware=True,
                    ),
                ]
                self.nodes, self.groups = NodeProbe.merge_node_snapshots(
                    self.nodes,
                    live_nodes,
                    refreshed_groups,
                    match_by_rank=match_by_rank,
                )

            @rule(data=st.data())
            def kill_non_head_node(self, data):
                alive_non_head = [
                    n.node_rank for n in self.nodes if n.alive and n.node_rank != 0
                ]
                if not alive_non_head:
                    return
                victim = data.draw(st.sampled_from(alive_non_head))
                live = [
                    _make_node(
                        idx,
                        n.ray_id,
                        n.node_ip,
                        n.num_accelerators,
                        alive=True,
                    )
                    for idx, n in enumerate(
                        n for n in self.nodes if n.alive and n.node_rank != victim
                    )
                ]
                self._refresh(live, match_by_rank=False)

            @rule(data=st.data())
            def rejoin_dead_node(self, data):
                dead_ranks = [n.node_rank for n in self.nodes if not n.alive]
                if not dead_ranks:
                    return
                target_rank = data.draw(st.sampled_from(dead_ranks))
                old = next(n for n in self.nodes if n.node_rank == target_rank)
                self.ray_seq += 1
                new_ray = f"ray-{self.ray_seq}"
                live = [
                    _make_node(
                        n.node_rank,
                        n.ray_id,
                        n.node_ip,
                        n.num_accelerators,
                        alive=True,
                    )
                    for n in self.nodes
                    if n.alive
                ]
                live.append(
                    _make_node(
                        target_rank,
                        new_ray,
                        old.node_ip,
                        old.num_accelerators,
                        alive=True,
                    )
                )
                self._refresh(live, match_by_rank=True)
                self.expected_rank_by_ray[new_ray] = target_rank

            @rule(ngpu=st.sampled_from([2, 4]))
            def join_new_node(self, ngpu: int):
                if len(self.nodes) >= 6:
                    return
                self.ray_seq += 1
                self.ip_seq += 1
                new_ray = f"ray-{self.ray_seq}"
                new_rank = max(n.node_rank for n in self.nodes) + 1
                live = [
                    _make_node(
                        idx,
                        n.ray_id,
                        n.node_ip,
                        n.num_accelerators,
                        alive=True,
                    )
                    for idx, n in enumerate(n for n in self.nodes if n.alive)
                ]
                live.append(
                    _make_node(
                        len(live),
                        new_ray,
                        f"10.1.0.{self.ip_seq}",
                        ngpu,
                        alive=True,
                    )
                )
                self._refresh(live, match_by_rank=False)
                self.expected_rank_by_ray[new_ray] = new_rank
                cluster_ng = next(
                    g
                    for g in self.groups
                    if g.label == NodeGroupInfo.DEFAULT_GROUP_LABEL
                )
                idx = next(
                    i for i, n in enumerate(cluster_ng.nodes) if n.node_rank == new_rank
                )
                self.expected_hw_by_rank[new_rank] = list(
                    cluster_ng.local_hardware_ranks[idx]
                )

            @rule()
            def place_on_alive_nodes(self):
                c = _make_cluster_view(self.nodes, self.groups)
                alive_ranks = c.alive_node_ranks
                placements = NodePlacementStrategy(alive_ranks).get_placement(
                    c, isolate_accelerator=True
                )
                assert [p.cluster_node_rank for p in placements] == alive_ranks
                for p in placements:
                    assert c.get_node_info(p.cluster_node_rank).alive is True

                cluster_ng = next(
                    g
                    for g in self.groups
                    if g.label == NodeGroupInfo.DEFAULT_GROUP_LABEL
                )
                for idx, node in enumerate(cluster_ng.nodes):
                    if not node.alive:
                        continue
                    hw = cluster_ng.local_hardware_ranks[idx]
                    p_list = PackedPlacementStrategy(hw[0], hw[-1]).get_placement(
                        c, isolate_accelerator=True
                    )
                    assert all(p.cluster_node_rank == node.node_rank for p in p_list)

            @rule(data=st.data())
            def reject_placement_on_dead_node(self, data):
                dead_ranks = [n.node_rank for n in self.nodes if not n.alive]
                if not dead_ranks:
                    return
                dead_rank = data.draw(st.sampled_from(dead_ranks))
                c = _make_cluster_view(self.nodes, self.groups)
                dead_hw = self.expected_hw_by_rank[dead_rank]
                with pytest.raises(RuntimeError, match="dead node"):
                    NodePlacementStrategy([dead_rank]).get_placement(
                        c, isolate_accelerator=True
                    )
                with pytest.raises(RuntimeError, match="dead node"):
                    PackedPlacementStrategy(dead_hw[0], dead_hw[0]).get_placement(
                        c, isolate_accelerator=True
                    )
                with pytest.raises(RuntimeError, match="dead node"):
                    FlexiblePlacementStrategy([[dead_hw[0]]]).get_placement(
                        c, isolate_accelerator=True
                    )

            @invariant()
            def check_topology_invariants(self):
                cluster_ng = next(
                    g
                    for g in self.groups
                    if g.label == NodeGroupInfo.DEFAULT_GROUP_LABEL
                )
                seen_hw: set[int] = set()
                for idx, node in enumerate(cluster_ng.nodes):
                    if node.alive:
                        assert self.expected_rank_by_ray[node.ray_id] == node.node_rank
                    hw = list(cluster_ng.local_hardware_ranks[idx])
                    assert hw == self.expected_hw_by_rank[node.node_rank], (
                        f"Node {node.node_rank} hw shifted: expected "
                        f"{self.expected_hw_by_rank[node.node_rank]}, got {hw}"
                    )
                    assert seen_hw.isdisjoint(hw), f"Aliased hardware ranks {hw}"
                    seen_hw.update(hw)
                    for h in hw:
                        mapped = cluster_ng.get_node_by_hardware_rank(h)
                        assert mapped is not None and mapped.node_rank == node.node_rank

        run_state_machine_as_test(
            TopologyStateMachine,
            settings=settings(
                max_examples=40,
                stateful_step_count=40,
                deadline=None,
                derandomize=True,
                database=None,
            ),
        )
        assert total_trace_events > 100


class TestSchedulerTraceValidation:
    """Negative mutation tests ensuring the RV trace validator catches every T1-T6 violation."""

    def test_detects_t1_dead_incarnation_resurrection_and_stale_update(self):
        from rlinf.scheduler.trace import TraceViolationError, validate_scheduler_trace

        revive_trace = [
            {"event": "worker_register", "addr": "g:0", "unique_id": "u1"},
            {"event": "worker_unregister", "addr": "g:0", "unique_id": "u1"},
            {"event": "worker_register", "addr": "g:0", "unique_id": "u1"},
        ]
        with pytest.raises(TraceViolationError, match=r"\[T1\]"):
            validate_scheduler_trace(revive_trace)

        stale_update_trace = [
            {"event": "worker_register", "addr": "g:0", "unique_id": "u1"},
            {"event": "worker_unregister", "addr": "g:0", "unique_id": "u1"},
            {"event": "worker_register", "addr": "g:0", "unique_id": "u2"},
            {"event": "worker_update_accepted", "addr": "g:0", "unique_id": "u1"},
        ]
        with pytest.raises(TraceViolationError, match=r"\[T1\]"):
            validate_scheduler_trace(stale_update_trace)

    def test_detects_t2_command_fencing_and_unbounded_waiter(self):
        from rlinf.scheduler.trace import TraceViolationError, validate_scheduler_trace

        stale_cmd_trace = [
            {"event": "cmd_register_worker", "addr": "g:0", "unique_id": "u2"},
            {
                "event": "cmd_enqueued",
                "addr": "g:0",
                "req_id": "r1",
                "target_unique_id": "u1",
                "no_return": False,
            },
        ]
        with pytest.raises(TraceViolationError, match=r"\[T2\]"):
            validate_scheduler_trace(stale_cmd_trace)

        dangling_waiter_trace = [
            {"event": "cmd_register_worker", "addr": "g:0", "unique_id": "u1"},
            {
                "event": "cmd_enqueued",
                "addr": "g:0",
                "req_id": "r-hang",
                "target_unique_id": "u1",
                "no_return": False,
            },
            {
                "event": "cmd_unregister_worker",
                "addr": "g:0",
                "unique_id": "u1",
                "failed_req_ids": [],
            },
        ]
        with pytest.raises(TraceViolationError, match=r"\[T2\]"):
            validate_scheduler_trace(dangling_waiter_trace)

    def test_detects_t3_collective_epoch_regression_and_stale_port(self):
        from rlinf.scheduler.trace import TraceViolationError, validate_scheduler_trace

        stale_port_trace = [
            {"event": "coll_group_register", "pg_name": "pg0", "epoch": 1},
            {"event": "coll_port_set", "pg_name": "pg0", "epoch": 0, "port": 23456},
        ]
        with pytest.raises(TraceViolationError, match=r"\[T3\]"):
            validate_scheduler_trace(stale_port_trace)

        non_monotonic_trace = [
            {"event": "coll_group_register", "pg_name": "pg0", "epoch": 2},
            {"event": "coll_group_unregister", "pg_name": "pg0", "new_epoch": 2},
        ]
        with pytest.raises(TraceViolationError, match=r"\[T3\]"):
            validate_scheduler_trace(non_monotonic_trace)

    def test_detects_t4_init_before_reset_or_same_epoch_rebuild(self):
        from rlinf.scheduler.trace import TraceViolationError, validate_scheduler_trace

        no_reset_trace = [
            {
                "event": "pg_init_complete",
                "worker_addr": "w:0",
                "pg_name": "pg0",
                "epoch": 0,
            },
            {"event": "pg_oob_abort", "worker_addr": "w:0", "pg_name": "pg0"},
            {
                "event": "pg_init_complete",
                "worker_addr": "w:0",
                "pg_name": "pg0",
                "epoch": 1,
            },
        ]
        with pytest.raises(TraceViolationError, match=r"\[T4\]"):
            validate_scheduler_trace(no_reset_trace)

        same_epoch_trace = [
            {
                "event": "pg_init_complete",
                "worker_addr": "w:0",
                "pg_name": "pg0",
                "epoch": 1,
            },
            {"event": "pg_oob_abort", "worker_addr": "w:0", "pg_name": "pg0"},
            {"event": "pg_reset_complete", "worker_addr": "w:0", "pg_name": "pg0"},
            {
                "event": "pg_init_complete",
                "worker_addr": "w:0",
                "pg_name": "pg0",
                "epoch": 1,
            },
        ]
        with pytest.raises(TraceViolationError, match=r"\[T4\]"):
            validate_scheduler_trace(same_epoch_trace)

    def test_detects_t5_overlapping_scale_down_and_scale_up(self):
        from rlinf.scheduler.trace import TraceViolationError, validate_scheduler_trace

        overlap_trace = [
            {"event": "scale_down_start", "group_name": "rollout", "ranks": [1]},
            {"event": "scale_up_start", "group_name": "rollout", "ranks": [1]},
        ]
        with pytest.raises(TraceViolationError, match=r"\[T5\]"):
            validate_scheduler_trace(overlap_trace)

    def test_detects_t6_node_rank_shift_and_hardware_aliasing(self):
        from rlinf.scheduler.trace import TraceViolationError, validate_scheduler_trace

        shift_trace = [
            {
                "event": "topology_snapshot",
                "nodes": [
                    {
                        "ray_id": "r0",
                        "node_rank": 0,
                        "alive": True,
                        "local_hardware_ranks": [0, 1],
                    },
                    {
                        "ray_id": "r1",
                        "node_rank": 1,
                        "alive": True,
                        "local_hardware_ranks": [2, 3],
                    },
                    {
                        "ray_id": "r2",
                        "node_rank": 2,
                        "alive": True,
                        "local_hardware_ranks": [4, 5],
                    },
                ],
            },
            {
                "event": "topology_snapshot",
                "nodes": [
                    {
                        "ray_id": "r0",
                        "node_rank": 0,
                        "alive": True,
                        "local_hardware_ranks": [0, 1],
                    },
                    {
                        "ray_id": "r2",
                        "node_rank": 2,
                        "alive": True,
                        "local_hardware_ranks": [2, 3],
                    },
                ],
            },
        ]
        with pytest.raises(TraceViolationError, match=r"\[T6\]"):
            validate_scheduler_trace(shift_trace)


if __name__ == "__main__":
    pytest.main(["-v", __file__])
