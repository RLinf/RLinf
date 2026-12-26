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

"""Model-based stateful property tests and runtime verification for SchedulerSpec."""

import asyncio
import contextlib
import logging
import os
import signal
import socket
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import torch
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    invariant,
    precondition,
    rule,
    run_state_machine_as_test,
)
from scheduler_spec import (
    SchedulerSpec,
    SpecViolationError,
    validate_scheduler_trace,
)

from rlinf.scheduler import (
    AsyncChannelWork,
    AsyncFuncWork,
    Channel,
    Cluster,
    Connection,
    ConnectionManager,
    ConnectionSpec,
    FlexiblePlacementStrategy,
    NodePlacementStrategy,
    PackedPlacementStrategy,
    PeerSpec,
    TransportError,
    Worker,
    WorkerAddress,
)
from rlinf.scheduler.cluster import ClusterEnvVar
from rlinf.scheduler.cluster.node import NodeGroupInfo, NodeInfo, NodeProbe
from rlinf.scheduler.hardware import (
    Accelerator,
    AcceleratorType,
    HardwareInfo,
    HardwareResource,
)
from rlinf.scheduler.manager.command_manager import CommandManager
from rlinf.scheduler.manager.node_manager import NodeManager
from rlinf.scheduler.manager.worker_manager import WorkerInfo, WorkerManager
from rlinf.scheduler.trace import TRACE_PATH_ENV, load_scheduler_trace
from rlinf.scheduler.worker.worker import (
    WorkerCMD,
    WorkerCMDResponse,
    WorkerCMDType,
    _TrackedRLock,
)
from rlinf.scheduler.worker.worker_group import CallRecoveryState


@pytest.fixture(scope="module")
def cluster_trace_path(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Configure RLINF_SCHEDULER_TRACE_PATH before Cluster launches scheduler managers."""
    trace_path = str(tmp_path_factory.mktemp("scheduler_rv") / "cluster_trace.jsonl")
    prev = os.environ.get(TRACE_PATH_ENV)
    os.environ[TRACE_PATH_ENV] = trace_path
    try:
        yield trace_path
    finally:
        if prev is None:
            os.environ.pop(TRACE_PATH_ENV, None)
        else:
            os.environ[TRACE_PATH_ENV] = prev


@pytest.fixture(scope="module")
def cluster(cluster_trace_path: str):
    """Provide a single-node Cluster with manager-wide RV tracing enabled."""
    assert TRACE_PATH_ENV == Cluster.get_full_env_var_name(
        ClusterEnvVar.SCHEDULER_TRACE_PATH
    )
    yield Cluster(num_nodes=1)


class ElasticProbeWorker(Worker):
    """Real worker for API-level elastic scaling model and GPU RV checks."""

    def get_pid(self) -> int:
        return os.getpid()

    def get_rank_and_world_size(self) -> tuple[int, int]:
        return (self._rank, self._world_size)

    def sleep_for(self, seconds: float) -> str:
        time.sleep(seconds)
        return "done"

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
        tensor = torch.full((1024,), val, dtype=torch.float32, device=dev)
        t0 = time.monotonic()
        try:
            self.send_tensor(
                tensor, dst_group_name=dst_group, dst_rank=dst_rank, async_op=False
            )
            return ("returned", time.monotonic() - t0, val)
        except Exception as exc:
            return ("raised", time.monotonic() - t0, type(exc).__name__, str(exc))

    def recv_gpu_val(self, src_group: str, src_rank: int) -> float:
        dev = torch.device(
            f"{self.torch_device_type}:{self.torch_platform.current_device()}"
        )
        tensor = torch.empty((1024,), dtype=torch.float32, device=dev)
        self.recv_tensor(
            tensor, src_group_name=src_group, src_rank=src_rank, async_op=False
        )
        return float(tensor[0].item())

    def recv_gpu_catch(self, src_group: str, src_rank: int):
        dev = torch.device(
            f"{self.torch_device_type}:{self.torch_platform.current_device()}"
        )
        tensor = torch.empty((1024,), dtype=torch.float32, device=dev)
        t0 = time.monotonic()
        try:
            self.recv_tensor(
                tensor, src_group_name=src_group, src_rank=src_rank, async_op=False
            )
            return ("returned", time.monotonic() - t0, float(tensor[0].item()))
        except Exception as exc:
            return ("raised", time.monotonic() - t0, type(exc).__name__, str(exc))

    def recv_gpu_async_val(self, src_group: str, src_rank: int) -> float:
        dev = torch.device(
            f"{self.torch_device_type}:{self.torch_platform.current_device()}"
        )
        tensor = torch.empty((1024,), dtype=torch.float32, device=dev)
        work = self.recv_tensor(
            tensor, src_group_name=src_group, src_rank=src_rank, async_op=True
        )
        work.wait()
        return float(tensor[0].item())

    def channel_put(self, channel, item, key: str = "k") -> int:
        channel.put(item, key=key)
        return self.generation

    def channel_put_catch(self, channel, item, key: str = "k") -> tuple[str, str]:
        try:
            channel.put(item, key=key)
            return ("ok", str(self.generation))
        except Exception as exc:
            return ("raised", type(exc).__name__)

    def channel_put_nowait_catch(
        self, channel, item, key: str = "k"
    ) -> tuple[str, str]:
        try:
            channel.put_nowait(item, key=key)
            return ("ok", str(self.generation))
        except Exception as exc:
            return ("raised", type(exc).__name__)

    def send_two_async_before_peer(
        self, dst_group: str, dst_rank: int, ready_marker: str
    ) -> tuple[float, str]:
        w1 = self.send("m1", dst_group_name=dst_group, dst_rank=dst_rank, async_op=True)
        # Let the send queue thread enter _init_process_group and hold _lock.
        time.sleep(0.1)
        t0 = time.monotonic()
        w2 = self.send("m2", dst_group_name=dst_group, dst_rank=dst_rank, async_op=True)
        enqueue_elapsed = time.monotonic() - t0
        Path(ready_marker).write_text("enqueued", encoding="utf-8")
        w1.wait()
        w2.wait()
        return (enqueue_elapsed, "ok")

    def recv_two_objs(self, src_group: str, src_rank: int) -> tuple[str, str]:
        m1 = self.recv(src_group_name=src_group, src_rank=src_rank, async_op=False)
        m2 = self.recv(src_group_name=src_group, src_rank=src_rank, async_op=False)
        return (m1, m2)

    def send_gpu_list_count_syncs(
        self, dst_group: str, dst_rank: int, n_tensors: int
    ) -> int:
        dev = torch.device(
            f"{self.torch_device_type}:{self.torch_platform.current_device()}"
        )
        tensors = [
            torch.full((512,), float(i + 1), dtype=torch.float32, device=dev)
            for i in range(n_tensors)
        ]
        # Warm up collective group and communicator before measuring sync count.
        self.send_tensor(
            tensors[0], dst_group_name=dst_group, dst_rank=dst_rank, async_op=False
        )
        stream_cls = type(self.torch_platform.current_stream(dev))
        orig_sync = stream_cls.synchronize
        sync_calls = [0]

        def _counting_sync(stream_self, *args, **kwargs):
            sync_calls[0] += 1
            return orig_sync(stream_self, *args, **kwargs)

        stream_cls.synchronize = _counting_sync
        try:
            self.send(
                tensors, dst_group_name=dst_group, dst_rank=dst_rank, async_op=False
            )
        finally:
            stream_cls.synchronize = orig_sync
        return sync_calls[0]

    def recv_gpu_list(self, src_group: str, src_rank: int) -> list[float]:
        dev = torch.device(
            f"{self.torch_device_type}:{self.torch_platform.current_device()}"
        )
        warm = torch.empty((512,), dtype=torch.float32, device=dev)
        self.recv_tensor(
            warm, src_group_name=src_group, src_rank=src_rank, async_op=False
        )
        tensors = self.recv(src_group_name=src_group, src_rank=src_rank, async_op=False)
        return [float(t[0].item()) for t in tensors]

    def send_gpu_crash_once_or_send(
        self, dst_group: str, dst_rank: int, marker_path: str, val: float
    ):
        # First incarnation crashes via SIGKILL after letting peer block in NCCL recv;
        # auto-recovered replacement sends the expected value cleanly.
        try:
            fd = os.open(marker_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            fd = None
        if fd is not None:
            os.close(fd)
            time.sleep(0.4)
            os.kill(os.getpid(), signal.SIGKILL)
        dev = torch.device(
            f"{self.torch_device_type}:{self.torch_platform.current_device()}"
        )
        tensor = torch.full((1024,), val, dtype=torch.float32, device=dev)
        self.send_tensor(
            tensor, dst_group_name=dst_group, dst_rank=dst_rank, async_op=False
        )
        return ("sent", os.getpid(), val)

    def crash_once_or_tag(self, marker_path: str, tag: str):
        if self._rank == 1:
            try:
                fd = os.open(marker_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                fd = None
            if fd is not None:
                os.close(fd)
                time.sleep(0.15)
                os.kill(os.getpid(), signal.SIGKILL)
        time.sleep(0.1)
        return (self._rank, os.getpid(), tag)

    def fail_on_rank_one(self, tag: str):
        if self._rank == 1:
            os.kill(os.getpid(), signal.SIGKILL)
        return (self._rank, os.getpid(), tag)

    def block_until_killed(self, duration_s: float = 30.0):
        time.sleep(duration_s)
        return (self._rank, os.getpid())

    def broadcast_catch(
        self,
        group_name: str,
        ranks: list[int],
        payload,
        use_accel: bool = False,
        src_delay_s: float = 0.0,
    ):
        t0 = time.monotonic()
        try:
            if self._rank == 0 and src_delay_s > 0:
                time.sleep(src_delay_s)
            send_obj = None
            if self._rank == 0:
                if use_accel:
                    send_obj = [
                        t.to(
                            f"{self.torch_device_type}:{self.torch_platform.current_device()}"
                        )
                        for t in payload
                    ]
                else:
                    send_obj = payload
            out = self.broadcast(
                object=send_obj,
                groups=[(group_name, ranks)],
                src=(group_name, 0),
                async_op=False,
            )
            if use_accel and isinstance(out, list):
                out = [t.cpu() for t in out]
            return ("returned", time.monotonic() - t0, out)
        except Exception as exc:
            return ("raised", time.monotonic() - t0, type(exc).__name__, str(exc))


class _DelayedRecoveryProbeWorker(ElasticProbeWorker):
    """Probe worker supporting registration gating, crash injection, and decoupled routing."""

    def __init__(
        self, delay_file: str | None = None, fail_rank_file: str | None = None
    ):
        if delay_file and os.path.exists(delay_file):
            deadline = time.monotonic() + 15.0
            while os.path.exists(delay_file) and time.monotonic() < deadline:
                time.sleep(0.05)
        if fail_rank_file and os.path.exists(fail_rank_file):
            if (
                os.environ.get("RANK")
                == Path(fail_rank_file).read_text(encoding="utf-8").strip()
            ):
                raise RuntimeError("injected worker __init__ failure")
        super().__init__()
        self.batch_router: dict[str, list[str]] = {}
        self._stored_channel: Channel | None = None

    def store_channel(self, channel: Channel) -> bool:
        self._stored_channel = channel
        return True

    def stored_channel_qsize_catch(self, key: str = "k") -> tuple[str, float, str]:
        assert self._stored_channel is not None
        t0 = time.monotonic()
        try:
            size = self._stored_channel.qsize(key=key)
            return ("ok", time.monotonic() - t0, str(size))
        except Exception as exc:
            return ("raised", time.monotonic() - t0, type(exc).__name__)

    def stored_channel_parallel_gets_and_pool_check(
        self, count: int, started_file: str, key: str = "k"
    ) -> dict[str, Any]:
        from rlinf.scheduler.connection.async_work import AsyncChannelWork

        assert self._stored_channel is not None
        works = [self._stored_channel.get(key=key, async_op=True) for _ in range(count)]
        Path(started_file).write_text("started", encoding="utf-8")
        outcomes: list[str] = []
        for w in works:
            try:
                w.wait()
                outcomes.append("ok")
            except Exception as exc:
                outcomes.append(type(exc).__name__)
        # Verify the global retry executor still has free threads.
        pool_ok = True
        if AsyncChannelWork._retry_executor is not None:
            fut = AsyncChannelWork._retry_executor.submit(lambda: "alive")
            try:
                pool_ok = fut.result(timeout=3.0) == "alive"
            except Exception:
                pool_ok = False
        return {"outcomes": outcomes, "pool_ok": pool_ok}

    def channel_two_async_puts_across_crash(
        self,
        channel: Channel,
        channel_name: str,
        key: str = "k",
    ) -> list[str]:
        import ray

        from rlinf.scheduler.manager import WorkerManager

        # Fill capacity-1 channel so w1 transfers payload and blocks in put() waiting for space.
        channel.put("seed", key=key)
        w1 = channel.put("item1", key=key, async_op=True)
        time.sleep(0.25)
        w2 = channel.put("item2", key=key, async_op=True)
        time.sleep(0.1)

        # Crash ChannelWorker rank 0 while w1 is blocked on capacity and w2 is queued behind w1.
        wm = WorkerManager.get_proxy()
        info = wm.get_worker_info(WorkerAddress(channel_name, 0))
        assert info is not None
        actor = ray.get_actor(info.actor_name, namespace=Cluster.NAMESPACE)
        ray.kill(actor)

        w1.wait()
        first = channel.get(key=key)
        w2.wait()
        second = channel.get(key=key)
        return [first, second]

    def abort_peer_group_and_check_epoch(
        self, peer_group: str, peer_rank: int
    ) -> tuple[int, int]:
        from unittest import mock

        from rlinf.scheduler.manager import ConnectionManager

        peer_addr = WorkerAddress(peer_group, peer_rank)
        conn = self._get_peer_connection(peer_addr)
        assert conn is not None
        cm = ConnectionManager.get_proxy()
        epoch_before = cm.get_connection_epoch(conn._name)
        conn.abort_local(reason="test non-master abort")

        class _StopBeforeRendezvous(Exception):
            pass

        with mock.patch.object(
            conn._rendezvous,
            "prepare_rendezvous",
            side_effect=_StopBeforeRendezvous(),
        ):
            try:
                conn._ensure_initialized()
            except _StopBeforeRendezvous:
                pass
        epoch_after = cm.get_connection_epoch(conn._name)
        return (epoch_before, epoch_after)

    def crash_if_first(self, marker_file: str) -> tuple[int, int]:
        if self._rank == 0 and not os.path.exists(marker_file):
            Path(marker_file).write_text("crashed", encoding="utf-8")
            os._exit(1)
        return (self._rank, self._world_size)

    def crash_now(self) -> None:
        os._exit(1)

    def raise_value_error(self) -> None:
        raise ValueError("intentional method error")

    def send_decoupled_batch(
        self, dst_group: str, channel: Channel, tag: str, batch_size: int = 4
    ) -> bool:
        self.send_to(
            group_name=dst_group,
            data=torch.arange(batch_size),
            channel=channel,
            tag=tag,
            batch_size=batch_size,
            decoupled_mode=True,
        )
        return True

    def recv_decoupled_batch(
        self, src_group: str, channel: Channel, tag: str, batch_size: int = 4
    ) -> list[int]:
        self.batch_router.setdefault(tag, [])
        tensor = self.recv_from(
            group_name=src_group,
            channel=channel,
            tag=tag,
            batch_size=batch_size,
            decoupled_mode=True,
        )
        return tensor.tolist()

    def recv_decoupled_plan_keys(
        self, src_group: str, tag: str, batch_size: int = 4
    ) -> list[Any]:
        return self.get_recv_plan_key(
            group_name=src_group,
            tag=tag,
            batch_size=batch_size,
            decoupled_mode=True,
        )


class TestSchedulerSpecModels:
    """Hypothesis RuleBasedStateMachine tests backed by the single SchedulerSpec."""

    def test_control_plane_stateful_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Fuzz real WorkerManager + CommandManager + ConnectionManager against SchedulerSpec."""
        slots = [WorkerAddress("spec_grp", r) for r in range(3)]
        pg_names = ["pg_01", "pg_12"]
        total_trace_events = 0
        trial_counter = [0]

        class ControlPlaneStateMachine(RuleBasedStateMachine):
            def __init__(self):
                super().__init__()
                trial_counter[0] += 1
                self.trace_path = str(
                    tmp_path / f"spec_control_plane_{trial_counter[0]}.jsonl"
                )
                monkeypatch.setenv(TRACE_PATH_ENV, self.trace_path)
                self._orig_wm_manager = WorkerManager.manager
                self.spec = SchedulerSpec()
                self.loop = asyncio.new_event_loop()
                self.wm = WorkerManager(start_liveness_thread=False)
                self.cm = CommandManager()
                self.coll = ConnectionManager()

                self.uid_seq = 0
                self.req_seq = 0
                self.port_seq = 25000
                self.slot_version: dict[WorkerAddress, int] = {}
                self.rank0_ever_registered = False

            def _sync_spec(self) -> None:
                nonlocal total_trace_events
                total_trace_events += self.spec.consume_trace_file(self.trace_path)

            def teardown(self):
                WorkerManager.manager = self._orig_wm_manager
                self.loop.close()
                self._sync_spec()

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
                name = addr.get_name()
                seen = sorted(self.spec.wm_seen_uids.get(name, set()))
                if not seen:
                    return None
                active = self.spec.wm_active_uid.get(name)
                if pick_stale:
                    stale = [u for u in seen if u != active]
                    return stale[0] if stale else seen[0]
                return active or seen[-1]

            @rule(rank=st.integers(0, 2))
            def register_worker(self, rank: int):
                addr = slots[rank]
                if self.spec.wm_active_uid.get(addr.get_name()) is not None:
                    return
                self.uid_seq += 1
                uid = f"u{self.uid_seq}"
                ver = self.uid_seq
                info = self._make_info(addr, uid, ver)
                gen = self.wm.register_worker(addr, info)
                assert gen == info.generation and gen >= 1
                self.loop.run_until_complete(
                    self.cm.register_worker(addr, uid, generation=gen)
                )
                self.slot_version[addr] = ver
                if addr.rank == 0:
                    self.rank0_ever_registered = True
                self._sync_spec()

            @rule(rank=st.integers(0, 2))
            def out_of_order_stale_cmd_register(self, rank: int):
                """Simulate an out-of-order async CommandManager.register_worker from an older generation."""
                addr = slots[rank]
                name = addr.get_name()
                min_gen = self.spec.cmd_min_valid_gen.get(name, 0)
                if min_gen <= 1:
                    return
                stale_gen = min_gen - 1
                self.loop.run_until_complete(
                    self.cm.register_worker(
                        addr, f"stale-ooo-{stale_gen}", generation=stale_gen
                    )
                )
                self._sync_spec()

            @rule(rank=st.integers(0, 2), pick_stale=st.booleans())
            def update_worker_info(self, rank: int, pick_stale: bool):
                addr = slots[rank]
                uid = self._pick_uid(addr, pick_stale)
                if uid is None or self.wm.get_worker_info(addr) is None:
                    return
                new_ver = self.uid_seq + 1000
                info = self._make_info(addr, uid, new_ver)
                active_gen = self.spec.wm_slot_gen.get(addr.get_name(), 0)
                if pick_stale and active_gen > 1:
                    info.generation = active_gen - 1
                elif (
                    active_gen > 0
                    and self.spec.wm_active_uid.get(addr.get_name()) == uid
                ):
                    info.generation = active_gen
                self.wm.update_worker_info(addr, info)
                if self.spec.wm_active_uid.get(addr.get_name()) == uid and not (
                    pick_stale and active_gen > 1
                ):
                    self.slot_version[addr] = new_ver
                self._sync_spec()

            @rule(rank=st.integers(0, 2), pick_stale=st.booleans())
            def unregister_worker(self, rank: int, pick_stale: bool):
                addr = slots[rank]
                uid = self._pick_uid(addr, pick_stale)
                if uid is None:
                    return
                name = addr.get_name()
                was_active = self.spec.wm_active_uid.get(name) == uid
                active_gen = self.spec.wm_slot_gen.get(name) if was_active else None
                pending_before = list(self.spec.cmd_pending_reqs.get(name, set()))
                self.wm.unregister_worker(addr, unique_id=uid)
                self.coll.unregister_connections_for_dead_worker(
                    addr, dead_unique_id=uid
                )
                self.loop.run_until_complete(
                    self.cm.unregister_worker(
                        addr, unique_id=uid, generation=active_gen
                    )
                )
                if was_active:
                    for req_id in pending_before:
                        resp = self.loop.run_until_complete(
                            self.cm.get_response(req_id, nowait=True)
                        )
                        assert resp.success is False, (
                            f"Expected failed response for {req_id} after unregister"
                        )
                self._sync_spec()

            @rule(
                rank=st.integers(0, 2),
                pick_stale=st.booleans(),
                no_return=st.booleans(),
            )
            def put_command(self, rank: int, pick_stale: bool, no_return: bool):
                addr = slots[rank]
                name = addr.get_name()
                target_uid = self._pick_uid(addr, pick_stale) or "nonexistent-uid"
                active_uid = self.spec.wm_active_uid.get(name)
                active_gen = self.spec.cmd_active_gen.get(name)
                if active_uid == target_uid and active_gen is not None:
                    target_gen = (
                        active_gen - 1
                        if (pick_stale and active_gen > 1)
                        else active_gen
                    )
                else:
                    target_gen = 1 if pick_stale else active_gen
                self.req_seq += 1
                req_id = f"req-{self.req_seq}"
                cmd = WorkerCMD(
                    id=req_id,
                    function_name="update_state",
                    type=WorkerCMDType.INVOKE,
                    no_return=no_return,
                    target_unique_id=target_uid,
                    target_generation=target_gen,
                )
                self.loop.run_until_complete(self.cm.put_command(addr, cmd))
                gen_ok = target_gen is None or (
                    active_gen is not None and target_gen == active_gen
                )
                if not (active_uid == target_uid and active_uid is not None and gen_ok):
                    if not no_return:
                        resp = self.loop.run_until_complete(
                            self.cm.get_response(req_id, nowait=True)
                        )
                        assert resp.success is False, (
                            f"Stale cmd {req_id} targeting ({target_uid}, gen={target_gen}) "
                            f"was not rejected (active={active_uid}, gen={active_gen})"
                        )
                self._sync_spec()

            @rule(rank=st.integers(0, 2))
            def respond_command(self, rank: int):
                addr = slots[rank]
                active_uid = self.spec.wm_active_uid.get(addr.get_name())
                if active_uid is None:
                    return
                try:
                    cmd = self.loop.run_until_complete(
                        self.cm.get_command(addr, nowait=True)
                    )
                except asyncio.QueueEmpty:
                    return
                assert cmd.target_unique_id == active_uid, (
                    f"Live incarnation {active_uid} received stale cmd "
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
                self._sync_spec()

            @rule(pg_name=st.sampled_from(pg_names))
            def register_connection(self, pg_name: str):
                member_slots = (
                    [slots[0], slots[1]] if pg_name == "pg_01" else [slots[1], slots[2]]
                )
                if any(
                    self.spec.wm_active_uid.get(s.get_name()) is None
                    for s in member_slots
                ):
                    return
                members = [self.wm.get_worker_info(s) for s in member_slots]
                spec = ConnectionSpec(
                    name=pg_name,
                    peers=tuple(
                        PeerSpec.from_worker_info(idx, wi)
                        for idx, wi in enumerate(members)
                    ),
                    master_addr="127.0.0.1",
                )
                self.coll.register_connection(spec)
                self._sync_spec()

            @rule(
                pg_name=st.sampled_from(pg_names),
                epoch_delta=st.sampled_from([-1, 0, 1]),
            )
            def set_master_port(self, pg_name: str, epoch_delta: int):
                if self.coll.get_connection(pg_name) is None:
                    return
                self.port_seq += 1
                cur_ep = self.spec.coll_epoch.get(pg_name, 0)
                ep = max(0, cur_ep + epoch_delta)
                if ep != cur_ep:
                    with pytest.raises(ValueError, match="epoch mismatch"):
                        self.coll.set_master_port(pg_name, self.port_seq, epoch=ep)
                else:
                    self.coll.set_master_port(pg_name, self.port_seq, epoch=ep)
                self._sync_spec()

            @rule(
                pg_name=st.sampled_from(pg_names),
                epoch_delta=st.sampled_from([-1, 0, 1]),
            )
            def get_master_port(self, pg_name: str, epoch_delta: int):
                cur_ep = self.spec.coll_epoch.get(pg_name, 0)
                ep = max(0, cur_ep + epoch_delta)
                got = self.coll.get_master_port(pg_name, expected_epoch=ep)
                expected = self.spec.coll_port_by_epoch.get(pg_name)
                if (
                    self.coll.get_connection(pg_name) is not None
                    and expected is not None
                    and expected[0] == ep
                    and cur_ep == ep
                ):
                    assert got == expected[1]
                else:
                    assert got is None

            @rule(pg_name=st.sampled_from(pg_names))
            def advance_epoch(self, pg_name: str):
                self.coll.advance_connection_epoch(pg_name)
                self._sync_spec()

            @invariant()
            def check_control_plane_invariants(self):
                self._sync_spec()
                for addr in slots:
                    info = self.wm.get_worker_info(addr)
                    active_uid = self.spec.wm_active_uid.get(addr.get_name())
                    if active_uid is None:
                        if info is not None:
                            assert info.alive is False, (
                                f"Dead slot {addr.get_name()} became alive ({info.unique_id})"
                            )
                            assert info.unique_id in self.spec.wm_dead_uids
                    else:
                        assert info is not None and info.alive is True
                        assert info.unique_id == active_uid
                        assert info.group_world_size == self.slot_version[addr]

                for pg_name in pg_names:
                    spec = self.coll.get_connection(pg_name)
                    if spec is not None:
                        assert self.coll.get_connection_epoch(
                            pg_name
                        ) == self.spec.coll_epoch.get(pg_name, 0)
                        for peer in spec.peers:
                            assert peer.unique_id not in self.spec.wm_dead_uids, (
                                f"PG {pg_name} still references dead incarnation {peer.unique_id}"
                            )

                master = self.wm.get_master_worker_of_group("spec_grp")
                alive_ranks = sorted(
                    s.rank
                    for s in slots
                    if self.spec.wm_active_uid.get(s.get_name()) is not None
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

    def test_topology_and_placement_stateful_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Fuzz real NodeProbe.merge_node_snapshots + placement strategies against SchedulerSpec."""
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
                    tmp_path / f"spec_topology_{trial_counter[0]}.jsonl"
                )
                monkeypatch.setenv(TRACE_PATH_ENV, self.trace_path)
                self.spec = SchedulerSpec()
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
                NodeProbe._emit_topology_snapshot(self.groups)
                self._sync_spec()

            def _sync_spec(self) -> None:
                nonlocal total_trace_events
                total_trace_events += self.spec.consume_trace_file(self.trace_path)

            def teardown(self):
                self._sync_spec()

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
                self._sync_spec()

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

            @rule(ngpu=st.sampled_from([2, 4]))
            def join_new_node(self, ngpu: int):
                if len(self.nodes) >= 6:
                    return
                self.ray_seq += 1
                self.ip_seq += 1
                new_ray = f"ray-{self.ray_seq}"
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

            @rule()
            def place_on_alive_nodes(self):
                c = _make_cluster_view(self.nodes, self.groups)
                alive_ranks = c.alive_node_ranks
                expected_alive = sorted(
                    r for r, ns in self.spec.nodes.items() if ns.alive
                )
                assert alive_ranks == expected_alive
                placements = NodePlacementStrategy(alive_ranks).get_placement(
                    c, isolate_accelerator=True
                )
                assert [p.cluster_node_rank for p in placements] == alive_ranks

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
                dead_hw = self.spec.seen_rank_hw[dead_rank]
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
                self._sync_spec()
                cluster_ng = next(
                    g
                    for g in self.groups
                    if g.label == NodeGroupInfo.DEFAULT_GROUP_LABEL
                )
                for idx, node in enumerate(cluster_ng.nodes):
                    spec_node = self.spec.nodes[node.node_rank]
                    assert spec_node.alive == node.alive
                    hw = list(cluster_ng.local_hardware_ranks[idx])
                    assert hw == self.spec.seen_rank_hw[node.node_rank]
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

    def test_elastic_scaling_api_stateful_model(
        self, cluster: Cluster, cluster_trace_path: str
    ):
        """API-level Hypothesis RuleBasedStateMachine driving real WorkerGroup scale_up/down/SIGKILL."""
        trial_counter = [0]
        start_idx = len(load_scheduler_trace(cluster_trace_path))
        shared_spec = SchedulerSpec()
        shared_spec.consume_trace_file(cluster_trace_path)

        class ElasticScalingAPIStateMachine(RuleBasedStateMachine):
            def __init__(self):
                super().__init__()
                trial_counter[0] += 1
                self.tag = f"api_spec_{trial_counter[0]}"
                self.actor_name = f"{self.tag}_actor"
                self.rollout_name = f"{self.tag}_rollout"
                self.actor_g = ElasticProbeWorker.create_group().launch(
                    cluster=cluster,
                    placement_strategy=NodePlacementStrategy([0]),
                    name=self.actor_name,
                )
                self.rollout_g = ElasticProbeWorker.create_group().launch(
                    cluster=cluster,
                    placement_strategy=NodePlacementStrategy([0]),
                    name=self.rollout_name,
                    failover=False,
                )
                self.live_ranks: set[int] = {0}
                self.msg_seq = 0
                self._sync_spec()

            def _sync_spec(self) -> None:
                shared_spec.consume_trace_file(cluster_trace_path)

            def teardown(self):
                try:
                    self.rollout_g.shutdown()
                finally:
                    self.actor_g.shutdown()
                self._sync_spec()

            @rule()
            def api_scale_up(self):
                if len(self.live_ranks) >= 3:
                    return
                before = set(self.rollout_g._active_ranks())
                self.rollout_g.scale_up(NodePlacementStrategy([0]))
                after = set(self.rollout_g._active_ranks())
                added = after - before
                assert len(added) == 1, (
                    f"Expected 1 added rank, got {before} -> {after}"
                )
                self.live_ranks = after
                self._sync_spec()

            @rule(force=st.booleans(), data=st.data())
            def api_scale_down(self, force: bool, data):
                if not self.live_ranks:
                    return
                victim = data.draw(st.sampled_from(sorted(self.live_ranks)))
                self.rollout_g.scale_down([victim], force=force)
                self.live_ranks.discard(victim)
                assert victim not in self.rollout_g._active_ranks()
                self._sync_spec()

            @rule(data=st.data())
            def api_kill_worker_and_verify_fail_fast(self, data):
                if not self.live_ranks:
                    return
                victim = data.draw(st.sampled_from(sorted(self.live_ranks)))
                self.msg_seq += 1
                warm_payload = f"warm-{self.msg_seq}"
                r_w = self.actor_g.recv_obj_catch(self.rollout_name, victim)
                s_w = self.rollout_g.execute_on(victim).send_obj(
                    self.actor_name, 0, warm_payload
                )
                warm_res = r_w.wait()[0]
                s_w.wait()
                assert warm_res[0] == "returned" and warm_res[2] == warm_payload

                victim_pid = self.rollout_g.execute_on(victim).get_pid().wait()[0]
                blk = self.actor_g.recv_obj_catch(self.rollout_name, victim)
                time.sleep(0.2)
                t_kill = time.monotonic()
                os.kill(victim_pid, signal.SIGKILL)
                res = blk.wait()[0]
                assert res[0] == "raised" and res[2] == "TransportError", (
                    f"FT-1 violated: expected TransportError, got {res}"
                )
                assert time.monotonic() - t_kill < 10.0

                deadline = time.monotonic() + 5.0
                pruned: list[int] = []
                while time.monotonic() < deadline:
                    pruned = self.rollout_g.sync_worker_state(force=True)
                    if victim in pruned:
                        break
                    time.sleep(0.05)
                assert victim in pruned, (
                    f"FT-2 violated: sync_worker_state did not prune SIGKILLed rank "
                    f"{victim} within 5s (active={self.rollout_g._active_ranks()})"
                )
                self.live_ranks.discard(victim)
                self._sync_spec()

            @rule(data=st.data())
            def api_comm_exchange(self, data):
                if not self.live_ranks:
                    return
                target = data.draw(st.sampled_from(sorted(self.live_ranks)))
                self.msg_seq += 1
                payload = f"msg-{self.msg_seq}"
                r_w = self.actor_g.recv_obj_catch(self.rollout_name, target)
                s_w = self.rollout_g.execute_on(target).send_obj(
                    self.actor_name, 0, payload
                )
                got = r_w.wait()[0]
                s_w.wait()
                assert got[0] == "returned" and got[2] == payload, (
                    f"SU-4 violated: expected {payload}, got {got}"
                )
                self._sync_spec()

            @invariant()
            def check_api_contracts(self):
                self._sync_spec()
                assert set(self.rollout_g._active_ranks()) == self.live_ranks

        run_state_machine_as_test(
            ElasticScalingAPIStateMachine,
            settings=settings(
                max_examples=3,
                stateful_step_count=8,
                deadline=None,
                derandomize=True,
                database=None,
            ),
        )
        shared_spec.consume_trace_file(cluster_trace_path)
        new_records = load_scheduler_trace(cluster_trace_path)[start_idx:]
        new_events = {r["event"] for r in new_records}
        for required_mgr_event in (
            "worker_register",
            "worker_unregister",
            "cmd_register_worker",
        ):
            assert required_mgr_event in new_events, (
                f"Expected real manager event '{required_mgr_event}' in trace; "
                f"saw {sorted(new_events)}"
            )


class TestSchedulerRuntimeVerification:
    """Runtime verification tests for SchedulerSpec (negative mutations and live GPU RV)."""

    def test_detects_t1_dead_incarnation_resurrection_and_stale_update(self):
        revive_trace = [
            {"event": "worker_register", "addr": "g:0", "unique_id": "u1"},
            {"event": "worker_unregister", "addr": "g:0", "unique_id": "u1"},
            {"event": "worker_register", "addr": "g:0", "unique_id": "u1"},
        ]
        with pytest.raises(SpecViolationError, match=r"\[T1\]"):
            validate_scheduler_trace(revive_trace)

        stale_update_trace = [
            {"event": "worker_register", "addr": "g:0", "unique_id": "u1"},
            {"event": "worker_unregister", "addr": "g:0", "unique_id": "u1"},
            {"event": "worker_register", "addr": "g:0", "unique_id": "u2"},
            {"event": "worker_update_accepted", "addr": "g:0", "unique_id": "u1"},
        ]
        with pytest.raises(SpecViolationError, match=r"\[T1\]"):
            validate_scheduler_trace(stale_update_trace)

    def test_detects_t2_command_fencing_and_unbounded_waiter(self):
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
        with pytest.raises(SpecViolationError, match=r"\[T2\]"):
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
        with pytest.raises(SpecViolationError, match=r"\[T2\]"):
            validate_scheduler_trace(dangling_waiter_trace)

    def test_detects_t3_collective_epoch_regression_and_stale_port(self):
        stale_port_trace = [
            {"event": "coll_group_register", "pg_name": "pg0", "epoch": 1},
            {"event": "coll_port_set", "pg_name": "pg0", "epoch": 0, "port": 23456},
        ]
        with pytest.raises(SpecViolationError, match=r"\[T3\]"):
            validate_scheduler_trace(stale_port_trace)

        non_monotonic_trace = [
            {"event": "coll_group_register", "pg_name": "pg0", "epoch": 2},
            {"event": "coll_group_unregister", "pg_name": "pg0", "new_epoch": 2},
        ]
        with pytest.raises(SpecViolationError, match=r"\[T3\]"):
            validate_scheduler_trace(non_monotonic_trace)

    def test_detects_t4_init_before_reset_or_same_epoch_rebuild(self):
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
        with pytest.raises(SpecViolationError, match=r"\[T4\]"):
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
        with pytest.raises(SpecViolationError, match=r"\[T4\]"):
            validate_scheduler_trace(same_epoch_trace)

    def test_detects_t5_overlapping_scale_down_and_scale_up(self):
        overlap_trace = [
            {"event": "scale_down_start", "group_name": "rollout", "ranks": [1]},
            {"event": "scale_up_start", "group_name": "rollout", "ranks": [1]},
        ]
        with pytest.raises(SpecViolationError, match=r"\[T5\]"):
            validate_scheduler_trace(overlap_trace)

        reverse_overlap_trace = [
            {"event": "scale_up_start", "group_name": "rollout", "ranks": [1]},
            {"event": "scale_down_start", "group_name": "rollout", "ranks": [1]},
        ]
        with pytest.raises(SpecViolationError, match=r"\[T5\]"):
            validate_scheduler_trace(reverse_overlap_trace)

        rollback_trace = [
            {"event": "scale_down_start", "group_name": "rollout", "ranks": [1]},
            {"event": "scale_down_rollback", "group_name": "rollout", "ranks": [1]},
            {"event": "scale_up_start", "group_name": "rollout", "ranks": [1]},
            {
                "event": "scale_up_end",
                "group_name": "rollout",
                "ranks": [1],
                "active_ranks": [0, 1],
            },
        ]
        assert validate_scheduler_trace(rollback_trace) == []

    def test_cmd_cleanup_prevents_false_t2_violation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Timed-out requests cleared by CommandManager.cleanup_request satisfy T2."""
        trace_path = str(tmp_path / "cmd_cleanup.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)
        cm = CommandManager()

        addr = WorkerAddress("cleanup_grp", 0)

        async def scenario():
            await cm.register_worker(addr, "u1")
            await cm.put_command(
                addr,
                WorkerCMD(
                    id="req-timeout",
                    function_name="update_state",
                    type=WorkerCMDType.INVOKE,
                    no_return=False,
                    target_unique_id="u1",
                ),
            )
            await cm.cleanup_request("req-timeout")
            await cm.unregister_worker(addr, unique_id="u1")

        asyncio.run(scenario())
        records = load_scheduler_trace(trace_path)
        assert any(r["event"] == "cmd_cleanup" for r in records)
        assert validate_scheduler_trace(records) == []

    def test_detects_api_scale_down_and_scale_up_contract_violations(self):
        sd1_trace = [
            {"event": "scale_down_start", "group_name": "rollout", "ranks": [1]},
            {
                "event": "scale_down_end",
                "group_name": "rollout",
                "ranks": [1],
                "remaining_ranks": [0, 1],
            },
        ]
        with pytest.raises(SpecViolationError, match=r"\[SD-1\]"):
            validate_scheduler_trace(sd1_trace)

        su1_dead_node_trace = [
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
                        "alive": False,
                        "local_hardware_ranks": [2, 3],
                    },
                ],
            },
            {
                "event": "scale_up_start",
                "group_name": "rollout",
                "ranks": [2],
                "target_node_ranks": [1],
            },
        ]
        with pytest.raises(SpecViolationError, match=r"\[SU-1\]"):
            validate_scheduler_trace(su1_dead_node_trace)

        su1_missing_trace = [
            {
                "event": "scale_up_start",
                "group_name": "rollout",
                "ranks": [2],
                "target_node_ranks": [0],
            },
            {
                "event": "scale_up_end",
                "group_name": "rollout",
                "ranks": [2],
                "active_ranks": [0, 1],
            },
        ]
        with pytest.raises(SpecViolationError, match=r"\[SU-1\]"):
            validate_scheduler_trace(su1_missing_trace)

    def test_detects_t6_node_rank_shift_and_hardware_aliasing(self):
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
        with pytest.raises(SpecViolationError, match=r"\[T6\]"):
            validate_scheduler_trace(shift_trace)

    def test_gpu_nccl_oob_abort_and_rebuild_trace_validation(
        self, cluster: Cluster, cluster_trace_path: str
    ):
        """Live GPU NCCL peer SIGKILL + scale_down/scale_up rebuild passes SchedulerSpec RV."""
        if cluster.num_accelerators < 2:
            pytest.skip("Requires at least 2 accelerators")
        if Worker.torch_device_type != "cuda" or not hasattr(
            torch.distributed.ProcessGroupNCCL, "abort"
        ):
            pytest.skip("Requires CUDA/ROCm ProcessGroupNCCL.abort() support")

        start_idx = len(load_scheduler_trace(cluster_trace_path))

        recv_g = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=FlexiblePlacementStrategy([[0]]),
            name="rv_gpu_recv",
        )
        send_g = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=FlexiblePlacementStrategy([[1]]),
            name="rv_gpu_send",
            failover=False,
        )
        try:
            r_w = recv_g.recv_gpu_val("rv_gpu_send", 0)
            s_w = send_g.send_gpu_catch("rv_gpu_recv", 0, 7.0)
            assert r_w.wait()[0] == 7.0
            assert s_w.wait()[0][0] == "returned"

            sender_pid = send_g.get_pid().wait()[0]
            blk = recv_g.recv_gpu_catch("rv_gpu_send", 0)
            time.sleep(0.5)
            t_kill = time.monotonic()
            os.kill(sender_pid, signal.SIGKILL)
            res = blk.wait()[0]
            assert res[0] == "raised", (
                f"Expected TransportError instead of silent return, got {res}"
            )
            assert res[2] == "TransportError"
            assert time.monotonic() - t_kill < 10.0

            send_g.scale_down([0], force=True)
            send_g.scale_up(FlexiblePlacementStrategy([[1]]))
            r_new = recv_g.recv_gpu_val("rv_gpu_send", 0)
            s_new = send_g.send_gpu_catch("rv_gpu_recv", 0, 99.0)
            assert r_new.wait()[0] == 99.0
            assert s_new.wait()[0][0] == "returned"
        finally:
            send_g.shutdown()
            recv_g.shutdown()

        all_records = load_scheduler_trace(cluster_trace_path)
        events = {r["event"] for r in all_records[start_idx:]}
        for required_event in (
            "worker_register",
            "worker_unregister",
            "coll_group_register",
            "cmd_register_worker",
            "cmd_enqueued",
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
        validate_scheduler_trace(all_records)

    def test_auto_recovery_budget_and_concurrent_replay_stateful_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Hypothesis RuleBasedStateMachine fuzzing real WorkerGroup auto-recovery and concurrent replay."""
        from rlinf.scheduler.worker.worker_group import (
            WorkerGroup,
            WorkerGroupFuncResult,
        )

        trial = [0]
        total_events = 0

        class AutoRecoveryStateMachine(RuleBasedStateMachine):
            def __init__(self):
                super().__init__()
                trial[0] += 1
                self.trace_path = str(tmp_path / f"ar_model_{trial[0]}.jsonl")
                monkeypatch.setenv(TRACE_PATH_ENV, self.trace_path)
                self.spec = SchedulerSpec()

                self.wg = object.__new__(WorkerGroup)
                self.wg._worker_group_name = f"ar_grp_{trial[0]}"
                self.wg._cluster = None
                self.wg._membership_lock = threading.RLock()
                self.wg._lifecycle_lock = threading.RLock()
                self.wg._inflight_results_lock = threading.RLock()
                self.wg._recovery_state_lock = threading.Lock()
                self.wg._inflight_results = {}
                self.wg._active_recovery_ranks = set()
                self.wg._pending_recovery_ranks = set()
                self.wg._cancelled_recovery_ranks = set()
                self.wg._is_shut_down = False
                self.wg._is_owner = True
                self.wg._workers = [
                    WorkerGroup.WorkerRank(rank=r, worker=f"actor-r{r}-v0")
                    for r in range(3)
                ]
                self.version = {0: 0, 1: 0, 2: 0}
                self.recoverable_on_next: set[int] = {0, 1, 2}

                def _fake_recover(ranks: list[int]) -> list[int]:
                    recovered: list[int] = []
                    with self.wg._membership_lock:
                        active = {w.rank for w in self.wg._workers}
                        for r in ranks:
                            if r in active:
                                recovered.append(r)
                            elif r in self.recoverable_on_next:
                                self.version[r] += 1
                                self.wg._workers.append(
                                    WorkerGroup.WorkerRank(
                                        rank=r, worker=f"actor-r{r}-v{self.version[r]}"
                                    )
                                )
                                recovered.append(r)
                    return sorted(recovered)

                self.wg._recover_failed_workers = _fake_recover
                self.calls: list[WorkerGroupFuncResult] = []
                self.next_ref = 0

            def _make_call(
                self,
                target_ranks: list[int],
                max_restarts: int,
                max_func_retries: int,
            ) -> WorkerGroupFuncResult:
                res = object.__new__(WorkerGroupFuncResult)
                res._worker_group = self.wg
                res._call_id = f"call-{len(self.calls)}"
                res._func_name = "step"
                res._cls_name = "ModelWorker"
                res._target_ranks = list(target_ranks)
                res._args = ()
                res._kwargs = {}
                res._max_restarts = max_restarts
                res._max_func_retries = max_func_retries
                res._failover = False
                active = set(self.wg._active_ranks())
                res._recovery = CallRecoveryState(
                    target_ranks,
                    max_restarts=max_restarts,
                    max_func_retries=max_func_retries,
                    initial_dispatched_ranks=active,
                )
                res._last_errors = {}
                res._failure_exception = None
                res._wait_done = False
                res._done_event = threading.Event()
                res._state_lock = threading.RLock()
                res._replay_condition = threading.Condition(res._state_lock)
                res._remote_results_by_rank = {
                    r: f"init-{r}" for r in target_ranks if r in active
                }
                res._dispatched_workers_by_rank = {}

                def _sched(ranks: list[int]) -> dict[int, str]:
                    out: dict[int, str] = {}
                    active_map = self.wg._rank_to_worker()
                    for r in ranks:
                        if r in active_map:
                            self.next_ref += 1
                            out[r] = f"replay-{self.next_ref}"
                    return out

                res._schedule_on_ranks = _sched
                from rlinf.scheduler.trace import emit_scheduler_trace

                emit_scheduler_trace(
                    "ar_call_start",
                    call_id=res._call_id,
                    group_name=self.wg._worker_group_name,
                    target_ranks=list(target_ranks),
                    max_restarts=max_restarts,
                    max_func_retries=max_func_retries,
                    failover=False,
                )
                self.wg._register_inflight_result(res)
                self.calls.append(res)
                return res

            def _sync(self) -> None:
                nonlocal total_events
                total_events += self.spec.consume_trace_file(self.trace_path)

            @precondition(
                lambda self: not self.wg._is_shut_down and len(self.calls) < 4
            )
            @rule(
                max_restarts=st.sampled_from([1, 2, 3]),
                max_func_retries=st.sampled_from([1, 2, 3]),
            )
            def submit_call(self, max_restarts: int, max_func_retries: int):
                if len(self.calls) >= 4 or self.wg._is_shut_down:
                    return
                with self.wg._membership_lock:
                    ranks = sorted(
                        set(self.wg._active_ranks())
                        | self.wg._snapshot_pending_recovery_ranks()
                    )
                if not ranks:
                    return
                self._make_call(ranks, max_restarts, max_func_retries)
                self._sync()

            @precondition(lambda self: len(self.calls) > 0)
            @rule(rank=st.sampled_from([0, 1, 2]), data=st.data())
            def fail_rank_on_call(self, rank: int, data):
                live_calls = [
                    c
                    for c in self.calls
                    if not c._wait_done
                    and rank in c._target_ranks
                    and rank not in c._recovery.resolved_ranks
                    and rank not in c._recovery.terminal_ranks
                ]
                if not live_calls:
                    return
                call = data.draw(st.sampled_from(live_calls))
                with call._state_lock:
                    call._recovery.pending_replay_refs.pop(rank, None)
                    call._recovery.failed_ranks.add(rank)
                    from rlinf.scheduler.trace import emit_scheduler_trace

                    emit_scheduler_trace(
                        "ar_replay_failed",
                        call_id=call._call_id,
                        group_name=self.wg._worker_group_name,
                        rank=rank,
                    )
                with self.wg._membership_lock:
                    self.wg._workers = [w for w in self.wg._workers if w.rank != rank]
                self.wg._mark_ranks_pending_recovery([rank])
                self._sync()

            @precondition(lambda self: len(self.calls) > 0)
            @rule(rank=st.sampled_from([0, 1, 2]), data=st.data())
            def resolve_rank_on_call(self, rank: int, data):
                live_calls = [
                    c
                    for c in self.calls
                    if not c._wait_done
                    and rank in c._target_ranks
                    and rank not in c._recovery.resolved_ranks
                    and rank not in c._recovery.terminal_ranks
                    and (
                        rank in c._recovery.pending_replay_refs
                        or (
                            rank not in c._recovery.failed_ranks
                            and rank not in c._recovery.ranks_waiting_for_replay
                        )
                    )
                ]
                if not live_calls:
                    return
                call = data.draw(st.sampled_from(live_calls))
                with call._state_lock:
                    call._recovery.pending_replay_refs.pop(rank, None)
                    call._recovery.record_resolved(rank)
                    from rlinf.scheduler.trace import emit_scheduler_trace

                    emit_scheduler_trace(
                        "ar_rank_resolved",
                        call_id=call._call_id,
                        group_name=self.wg._worker_group_name,
                        rank=rank,
                    )
                self._sync()

            @precondition(lambda self: len(self.calls) > 0)
            @rule(
                ranks=st.lists(
                    st.sampled_from([0, 1, 2]), min_size=1, max_size=3, unique=True
                ),
                allow_relaunch=st.booleans(),
            )
            def trigger_recovery(self, ranks: list[int], allow_relaunch: bool):
                self.recoverable_on_next = {0, 1, 2} if allow_relaunch else set()
                self.wg._recover_inflight_ranks(ranks)
                if self.wg._is_shut_down:
                    for call in self.calls:
                        for r in ranks:
                            assert not call._still_needs_recovery(r), (
                                f"Rank {r} remained in _still_needs_recovery after "
                                f"shutdown recovery rejection."
                            )
                # Consume any queued replay refs as if _wait_for_results picked them up.
                for call in self.calls:
                    with call._state_lock:
                        call._recovery.pending_replay_refs.clear()
                self._sync()

            @precondition(lambda self: len(self.calls) > 0)
            @rule(rank=st.sampled_from([0, 1, 2]))
            def explicit_cancel_scale_down(self, rank: int):
                with self.wg._recovery_state_lock:
                    self.wg._cancelled_recovery_ranks.add(rank)
                    self.wg._pending_recovery_ranks.discard(rank)
                for call in self.wg._snapshot_inflight_results():
                    call._mark_ranks_terminal_forced([rank])
                with self.wg._lifecycle_lock:
                    with self.wg._membership_lock:
                        self.wg._workers = [
                            w for w in self.wg._workers if w.rank != rank
                        ]
                assert rank not in self.wg._snapshot_pending_recovery_ranks()
                self._sync()

            @precondition(
                lambda self: not self.wg._is_shut_down and len(self.calls) >= 2
            )
            @rule()
            def shutdown_group(self):
                if self.wg._is_shut_down or len(self.calls) < 2:
                    return
                with self.wg._recovery_state_lock:
                    self.wg._is_shut_down = True
                    self.wg._pending_recovery_ranks.clear()
                    pending = sorted(self.wg._pending_recovery_ranks)
                for call in self.wg._snapshot_inflight_results():
                    call._mark_ranks_terminal_forced(list(call._target_ranks))
                from rlinf.scheduler.trace import emit_scheduler_trace

                emit_scheduler_trace(
                    "group_shutdown",
                    group_name=self.wg._worker_group_name,
                    pending_recovery_ranks=pending,
                )
                self._sync()

            @invariant()
            def check_ar_invariants(self):
                self._sync()
                for call in self.calls:
                    with call._state_lock:
                        rec = call._recovery
                        assert not (rec.resolved_ranks & rec.terminal_ranks)
                        for r in call._target_ranks:
                            assert rec.restart_counts[r] <= call._max_restarts
                            assert rec.func_retry_counts[r] <= call._max_func_retries
                if self.wg._is_shut_down:
                    assert not self.wg._snapshot_pending_recovery_ranks()

        run_state_machine_as_test(
            AutoRecoveryStateMachine,
            settings=settings(
                max_examples=40,
                stateful_step_count=25,
                deadline=None,
                derandomize=True,
                database=None,
            ),
        )
        assert total_events > 100

    def test_async_work_queue_reset_replay_stateful_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Hypothesis RuleBasedStateMachine fuzzing real Connection async queue reset/replay."""
        import logging

        trial = [0]
        total_events = 0

        class AsyncQueueStateMachine(RuleBasedStateMachine):
            def __init__(self):
                super().__init__()
                trial[0] += 1
                self.trace_path = str(tmp_path / f"wq_model_{trial[0]}.jsonl")
                monkeypatch.setenv(TRACE_PATH_ENV, self.trace_path)
                self.spec = SchedulerSpec()

                self.cg = Connection(
                    spec=None,
                    name=f"cg_wq_{trial[0]}",
                    cur_worker_address=WorkerAddress("wq_w", 0),
                    logger=logging.getLogger(f"cg_wq_{trial[0]}"),
                    start_work_queues=True,
                )

                self.next_comm_id = 0
                self.allow_succeed = threading.Event()
                self.release_blocking = threading.Event()
                self.works: list[tuple[int, AsyncFuncWork]] = []
                self.is_shutdown = False

            def _sync(self) -> None:
                nonlocal total_events
                total_events += self.spec.consume_trace_file(self.trace_path)

            @rule()
            def enqueue_fast_work(self):
                """Fast-completing work stresses wq_enqueue before wq_settle ordering."""
                if len(self.works) >= 10 or self.is_shutdown:
                    return
                cid = self.next_comm_id
                self.next_comm_id += 1
                work = AsyncFuncWork(lambda c=cid: c)
                self.cg._watch_work(work, "send", cid, is_async=True)
                self.cg._enqueue_async_work(
                    "_send_work_queues", "send", work, cid, None
                )
                self.works.append((cid, work))
                self._sync()

            @rule()
            def enqueue_blocking_work(self):
                if len(self.works) >= 6 or self.is_shutdown:
                    return
                cid = self.next_comm_id
                self.next_comm_id += 1
                gate = self.release_blocking

                def _blocking_op():
                    gate.wait(timeout=1.0)
                    return cid

                work = AsyncFuncWork(_blocking_op)
                self.cg._watch_work(work, "send", cid, is_async=True)
                self.cg._enqueue_async_work(
                    "_send_work_queues", "send", work, cid, None
                )
                self.works.append((cid, work))
                self._sync()

            @rule()
            def enqueue_retryable_work(self):
                if len(self.works) >= 6:
                    return
                cid = self.next_comm_id
                self.next_comm_id += 1
                allow = self.allow_succeed

                def _op():
                    if not allow.is_set():
                        raise TransportError("transient transport failure")
                    return cid

                work = AsyncFuncWork(
                    _op,
                    should_retry=True,
                    retry_exception=TransportError,
                    retry_time=0.005,
                )
                self.cg._watch_work(work, "send", cid, is_async=True)
                self.cg._enqueue_async_work(
                    "_send_work_queues", "send", work, cid, None
                )
                self.works.append((cid, work))
                self._sync()

            @rule()
            def toggle_transport_health(self):
                if self.allow_succeed.is_set():
                    self.allow_succeed.clear()
                else:
                    self.allow_succeed.set()

            @rule()
            def externally_fail_one_work(self):
                """Simulate external cancellation (e.g. Channel fence) before reset_on_failure."""
                for _, work in self.works:
                    if not work.done():
                        work._fail_done(TransportError("external fence"))
                        break
                self._sync()

            @rule()
            def abort_local_and_reset(self):
                if self.is_shutdown:
                    return
                self.cg.abort_local("model-injected local abort")
                self.cg.reset_on_failure(
                    drain_timeout=0.03, peer_dead=True, recreate_queues=True
                )
                self._sync()

            @rule()
            def reset_with_recreate(self):
                if self.is_shutdown:
                    return
                self.cg.reset_on_failure(
                    drain_timeout=0.03, peer_dead=True, recreate_queues=True
                )
                self._sync()

            @rule()
            def close_connection(self):
                if self.is_shutdown:
                    return
                self.is_shutdown = True
                self.cg.close(peer_dead=True, drain_timeout=0.03)
                # Idempotent second close must not re-emit shutdown or break invariants.
                self.cg.close(peer_dead=True, drain_timeout=0.03)
                self._sync()

            def teardown(self):
                if not self.is_shutdown:
                    self.is_shutdown = True
                    # Exercise drain_timeout expiration while a blocking op may be running,
                    # then release the gate so any late-exiting op also settles cleanly.
                    self.cg.reset_on_failure(
                        drain_timeout=0.03, peer_dead=True, recreate_queues=False
                    )
                self.release_blocking.set()
                # Every enqueued work MUST settle (either ok or TransportError), never hang.
                deadline = time.monotonic() + 3.0
                for _, work in self.works:
                    while not work.done() and time.monotonic() < deadline:
                        time.sleep(0.01)
                    assert work.done(), "AsyncFuncWork was stranded after PG shutdown!"
                    try:
                        work.wait()
                    except TransportError:
                        pass
                self._sync()
                self.spec.assert_shutdown_quiescent()

        run_state_machine_as_test(
            AsyncQueueStateMachine,
            settings=settings(
                max_examples=12,
                stateful_step_count=8,
                deadline=None,
                derandomize=True,
                database=None,
            ),
        )
        assert total_events > 20

    def test_detects_ar_and_co_invariant_violations(self):
        """Negative mutation tests for AR-1..AR-4 and CO-1..CO-3."""
        # AR-1: recovery after group_shutdown
        with pytest.raises(SpecViolationError, match=r"\[AR-1\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "group_shutdown",
                        "group_name": "g",
                        "pending_recovery_ranks": [],
                    },
                    {"event": "ar_recovery_start", "group_name": "g", "ranks": [1]},
                ]
            )

        # AR-2: budget overflow
        with pytest.raises(SpecViolationError, match=r"\[AR-2\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "ar_call_start",
                        "call_id": "c1",
                        "group_name": "g",
                        "target_ranks": [1],
                        "max_restarts": 1,
                        "max_func_retries": 1,
                    },
                    {
                        "event": "ar_budget_spent",
                        "call_id": "c1",
                        "group_name": "g",
                        "rank": 1,
                        "restart_count": 1,
                        "max_restarts": 1,
                    },
                    {
                        "event": "ar_budget_spent",
                        "call_id": "c1",
                        "group_name": "g",
                        "rank": 1,
                        "restart_count": 2,
                        "max_restarts": 1,
                    },
                ]
            )

        # AR-3: duplicate concurrent replay on same rank
        with pytest.raises(SpecViolationError, match=r"\[AR-3\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "ar_call_start",
                        "call_id": "c1",
                        "group_name": "g",
                        "target_ranks": [1],
                        "max_restarts": 2,
                        "max_func_retries": 2,
                    },
                    {
                        "event": "ar_replay_scheduled",
                        "call_id": "c1",
                        "group_name": "g",
                        "rank": 1,
                        "func_retry_count": 1,
                        "max_func_retries": 2,
                    },
                    {
                        "event": "ar_replay_scheduled",
                        "call_id": "c1",
                        "group_name": "g",
                        "rank": 1,
                        "func_retry_count": 2,
                        "max_func_retries": 2,
                    },
                ]
            )

        # AR-4: leaked pending_recovery_ranks on ar_recovery_end
        with pytest.raises(SpecViolationError, match=r"\[AR-4\]"):
            validate_scheduler_trace(
                [
                    {"event": "ar_recovery_start", "group_name": "g", "ranks": [1]},
                    {
                        "event": "ar_recovery_end",
                        "group_name": "g",
                        "ranks": [1],
                        "recovered_ranks": [1],
                        "pending_recovery_ranks": [1],
                    },
                ]
            )

        # AR-5: recovery-enabled or on_error="raise" call ending "ok" with unresolved target
        with pytest.raises(SpecViolationError, match=r"\[AR-5\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "ar_call_start",
                        "call_id": "c_ok_missing",
                        "group_name": "g",
                        "target_ranks": [0, 1],
                        "max_restarts": 1,
                        "max_func_retries": 1,
                    },
                    {
                        "event": "ar_rank_resolved",
                        "call_id": "c_ok_missing",
                        "group_name": "g",
                        "rank": 0,
                    },
                    {
                        "event": "ar_call_end",
                        "call_id": "c_ok_missing",
                        "group_name": "g",
                        "status": "ok",
                    },
                ]
            )
        with pytest.raises(SpecViolationError, match=r"\[AR-5\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "ar_call_start",
                        "call_id": "c_raise_missing",
                        "group_name": "g",
                        "target_ranks": [0],
                        "max_restarts": 0,
                        "max_func_retries": 0,
                        "on_error": "raise",
                    },
                    {
                        "event": "ar_call_end",
                        "call_id": "c_raise_missing",
                        "group_name": "g",
                        "status": "ok",
                    },
                ]
            )
        # Pruning calls (on_error="prune", recovery disabled) may end "ok" after pruning.
        validate_scheduler_trace(
            [
                {
                    "event": "ar_call_start",
                    "call_id": "c_prune_ok",
                    "group_name": "g",
                    "target_ranks": [0, 1],
                    "max_restarts": 0,
                    "max_func_retries": 0,
                    "on_error": "prune",
                },
                {
                    "event": "ar_rank_resolved",
                    "call_id": "c_prune_ok",
                    "group_name": "g",
                    "rank": 0,
                },
                {
                    "event": "ar_call_end",
                    "call_id": "c_prune_ok",
                    "group_name": "g",
                    "status": "ok",
                },
            ]
        )

        # AR-6: scale_down or scale_up colliding with in-flight auto-recovery
        with pytest.raises(SpecViolationError, match=r"\[AR-6\]"):
            validate_scheduler_trace(
                [
                    {"event": "ar_recovery_start", "group_name": "g", "ranks": [1]},
                    {"event": "scale_down_start", "group_name": "g", "ranks": [1]},
                ]
            )
        with pytest.raises(SpecViolationError, match=r"\[AR-6\]"):
            validate_scheduler_trace(
                [
                    {"event": "ar_recovery_start", "group_name": "g", "ranks": [1]},
                    {"event": "scale_up_start", "group_name": "g", "ranks": [1]},
                ]
            )
        # Rollback cleanup inside a failed recovery launch is explicitly allowed.
        validate_scheduler_trace(
            [
                {"event": "ar_recovery_start", "group_name": "g", "ranks": [1]},
                {"event": "scale_up_rollback", "group_name": "g", "ranks": [1]},
                {"event": "scale_down_start", "group_name": "g", "ranks": [1]},
                {
                    "event": "scale_down_end",
                    "group_name": "g",
                    "ranks": [1],
                    "remaining_ranks": [0],
                },
                {
                    "event": "ar_recovery_end",
                    "group_name": "g",
                    "ranks": [1],
                    "recovered_ranks": [],
                    "pending_recovery_ranks": [],
                },
            ]
        )

        # CO-1: out-of-order async requeue
        with pytest.raises(SpecViolationError, match=r"\[CO-1\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "wq_enqueue",
                        "worker_addr": "w:0",
                        "pg_name": "pg",
                        "direction": "send",
                        "comm_id": 0,
                    },
                    {
                        "event": "wq_enqueue",
                        "worker_addr": "w:0",
                        "pg_name": "pg",
                        "direction": "send",
                        "comm_id": 1,
                    },
                    {
                        "event": "wq_requeue",
                        "worker_addr": "w:0",
                        "pg_name": "pg",
                        "direction": "send",
                        "comm_ids": [1, 0],
                    },
                ]
            )

        # CO-2: unsettled async work on PG shutdown
        with pytest.raises(SpecViolationError, match=r"\[CO-2\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "wq_enqueue",
                        "worker_addr": "w:0",
                        "pg_name": "pg",
                        "direction": "send",
                        "comm_id": 0,
                    },
                    {
                        "event": "pg_shutdown_complete",
                        "worker_addr": "w:0",
                        "pg_name": "pg",
                    },
                ]
            )

        # CO-3: over-flushing deferred death notifications
        with pytest.raises(SpecViolationError, match=r"\[CO-3\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "wm_death_notify_deferred",
                        "watcher_addr": "w:0",
                        "dead_addr": "p:0",
                        "dead_unique_id": "u1",
                    },
                    {
                        "event": "wm_death_notify_flushed",
                        "watcher_addr": "w:0",
                        "count": 2,
                    },
                ]
            )

    def test_live_concurrent_auto_recovery_and_budget_exhaustion_rv(
        self, cluster: Cluster, cluster_trace_path: str, tmp_path: Path
    ):
        """Real Ray concurrent multi-call recovery, dead-placement budget exhaustion, and cancel."""
        from rlinf.scheduler import WorkerGroupFuncExecutionError

        start_idx = len(load_scheduler_trace(cluster_trace_path))
        grp = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name="rv_ar_concurrent",
            max_restarts=2,
            max_func_retries=2,
            failover=False,
        )
        try:
            # 1. Two concurrent calls share recovery when rank 1 crashes once.
            marker = str(tmp_path / "crash_once_r1.flag")
            orig_pid1 = grp.execute_on(1).get_pid().wait()[0]
            call_a = grp.crash_once_or_tag(marker, "call-a")
            call_b = grp.crash_once_or_tag(marker, "call-b")
            res_a = call_a.wait()
            res_b = call_b.wait()
            assert [r[0] for r in res_a] == [0, 1]
            assert [r[0] for r in res_b] == [0, 1]
            assert res_a[1][1] != orig_pid1
            assert res_b[1][1] == res_a[1][1]
            assert not grp._snapshot_pending_recovery_ranks()

            # 2. Unrecoverable placement (simulating dead node): concurrent calls must
            # exhaust max_restarts=2 in bounded time instead of spinning forever.
            grp._placements_by_rank.pop(1, None)
            t0 = time.monotonic()
            c1 = grp.fail_on_rank_one("dead-1")
            time.sleep(0.2)
            c2 = grp.fail_on_rank_one("dead-2")
            with pytest.raises(WorkerGroupFuncExecutionError) as exc1:
                c1.wait()
            with pytest.raises(WorkerGroupFuncExecutionError) as exc2:
                c2.wait()
            assert time.monotonic() - t0 < 15.0
            assert 1 in exc1.value.failed_ranks
            assert 1 in exc2.value.failed_ranks
            assert not grp._snapshot_pending_recovery_ranks()
        finally:
            grp.shutdown()

        all_records = load_scheduler_trace(cluster_trace_path)
        new_events = {r["event"] for r in all_records[start_idx:]}
        for required in (
            "ar_call_start",
            "ar_recovery_start",
            "ar_recovery_end",
            "ar_budget_spent",
            "ar_replay_scheduled",
            "ar_rank_resolved",
            "ar_rank_terminal",
            "group_shutdown",
        ):
            assert required in new_events, (
                f"Expected '{required}' in live auto-recovery trace; saw {sorted(new_events)}"
            )
        validate_scheduler_trace(all_records)

    def test_live_bilateral_simultaneous_crash_and_rebuild_rv(
        self, cluster: Cluster, cluster_trace_path: str
    ):
        """Simultaneous SIGKILL of both peers buffers/flushes deferred death notices and rebuilds."""
        start_idx = len(load_scheduler_trace(cluster_trace_path))
        grp_a = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="rv_bilat_a",
            failover=False,
        )
        grp_b = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="rv_bilat_b",
            failover=False,
        )
        try:
            r_w = grp_a.recv_obj_catch("rv_bilat_b", 0)
            s_w = grp_b.send_obj("rv_bilat_a", 0, "warm")
            assert r_w.wait()[0][2] == "warm"
            s_w.wait()

            pid_a = grp_a.get_pid().wait()[0]
            pid_b = grp_b.get_pid().wait()[0]
            os.kill(pid_a, signal.SIGKILL)
            os.kill(pid_b, signal.SIGKILL)

            wm = WorkerManager.get_proxy()
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                ia = wm.get_worker_info(WorkerAddress("rv_bilat_a", 0))
                ib = wm.get_worker_info(WorkerAddress("rv_bilat_b", 0))
                if ia is not None and not ia.alive and ib is not None and not ib.alive:
                    break
                time.sleep(0.05)

            grp_a.scale_down([0], force=True)
            grp_b.scale_down([0], force=True)
            grp_a.scale_up(NodePlacementStrategy([0]))
            grp_b.scale_up(NodePlacementStrategy([0]))

            r_new = grp_a.recv_obj_catch("rv_bilat_b", 0)
            s_new = grp_b.send_obj("rv_bilat_a", 0, "recovered-both")
            got = r_new.wait()[0]
            s_new.wait()
            assert got[0] == "returned" and got[2] == "recovered-both", (
                f"Bilateral rebuild failed: {got}"
            )
        finally:
            grp_b.shutdown()
            grp_a.shutdown()

        all_records = load_scheduler_trace(cluster_trace_path)
        new_events = {r["event"] for r in all_records[start_idx:]}
        assert "wm_death_notify_deferred" in new_events, (
            f"Expected deferred death notification on bilateral crash; saw {sorted(new_events)}"
        )
        validate_scheduler_trace(all_records)

    def test_live_async_gpu_nccl_auto_recovery_reconnect_rv(
        self, cluster: Cluster, cluster_trace_path: str, tmp_path: Path
    ):
        """Async GPU NCCL recv automatically aborts, replays, and reconnects when auto_recovery peer crashes."""
        if cluster.num_accelerators < 2:
            pytest.skip("Requires at least 2 accelerators")
        if Worker.torch_device_type != "cuda" or not hasattr(
            torch.distributed.ProcessGroupNCCL, "abort"
        ):
            pytest.skip("Requires CUDA/ROCm ProcessGroupNCCL.abort() support")

        start_idx = len(load_scheduler_trace(cluster_trace_path))
        recv_g = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=FlexiblePlacementStrategy([[0]]),
            name="rv_ar_gpu_recv",
        )
        send_g = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=FlexiblePlacementStrategy([[1]]),
            name="rv_ar_gpu_send",
            max_restarts=2,
            max_func_retries=2,
            failover=False,
        )
        try:
            r_w = recv_g.recv_gpu_async_val("rv_ar_gpu_send", 0)
            s_w = send_g.send_gpu_catch("rv_ar_gpu_recv", 0, 7.0)
            assert r_w.wait()[0] == 7.0
            assert s_w.wait()[0][0] == "returned"

            marker = str(tmp_path / "gpu_ar_crash_once.flag")
            orig_pid = send_g.get_pid().wait()[0]
            r_rec = recv_g.recv_gpu_async_val("rv_ar_gpu_send", 0)
            s_rec = send_g.send_gpu_crash_once_or_send(
                "rv_ar_gpu_recv", 0, marker, 88.0
            )
            val = r_rec.wait()[0]
            send_res = s_rec.wait()[0]
            assert val == 88.0, f"Expected auto-recovered GPU value 88.0, got {val}"
            assert send_res[0] == "sent" and send_res[1] != orig_pid
        finally:
            send_g.shutdown()
            recv_g.shutdown()

        all_records = load_scheduler_trace(cluster_trace_path)
        events = {r["event"] for r in all_records[start_idx:]}
        for required in (
            "ar_recovery_start",
            "ar_recovery_end",
            "ar_replay_scheduled",
            "wq_enqueue",
            "wq_requeue",
            "wq_settle",
            "pg_oob_abort",
            "pg_reset_complete",
            "pg_init_complete",
            "pg_shutdown_complete",
        ):
            assert required in events, (
                f"Expected '{required}' in async GPU auto-recovery trace; saw {sorted(events)}"
            )
        validate_scheduler_trace(all_records)

    def test_channel_ordered_work_and_close_stateful_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Hypothesis RuleBasedStateMachine fuzzing AsyncChannelWork FIFO retries and Channel close."""
        from concurrent.futures import Future as ConcurrentFuture

        from rlinf.scheduler.channel.channel import Channel

        trial = [0]
        total_events = 0

        class _FakeRemoteMethod:
            def __init__(self, actor, name):
                self._actor = actor
                self._name = name

            def remote(self, *args, **kwargs):
                fut = ConcurrentFuture()
                val = kwargs.get("val", args[0] if args else None)
                if self._actor.hold_pending:
                    self._actor.pending_futures.append((fut, val))
                elif self._actor.fail_once and not self._actor.failed_once:
                    self._actor.failed_once = True
                    fut.set_exception(RuntimeError("The actor is dead"))
                else:
                    fut.set_result((self._actor.version, val))

                class _Ref:
                    def future(self_ref):
                        return fut

                return _Ref()

        class _FakeActor:
            def __init__(
                self,
                version: int,
                fail_once: bool = False,
                hold_pending: bool = False,
            ):
                self.version = version
                self.fail_once = fail_once
                self.failed_once = False
                self.hold_pending = hold_pending
                self.pending_futures: list[tuple[ConcurrentFuture, object]] = []

            def put_via_ray(self):
                return None

            def __getattr__(self, name):
                return _FakeRemoteMethod(self, name)

        class ChannelWorkStateMachine(RuleBasedStateMachine):
            def __init__(self):
                super().__init__()
                trial[0] += 1
                self.trace_path = str(tmp_path / f"ch_model_{trial[0]}.jsonl")
                monkeypatch.setenv(TRACE_PATH_ENV, self.trace_path)
                self.spec = SchedulerSpec()
                self.ch_name = f"ch_model_{trial[0]}"
                self.actor_version = 1
                self.actor = _FakeActor(self.actor_version, fail_once=False)
                self.works: list[tuple[int, AsyncChannelWork, str, bool]] = []
                self.held_actors: list[_FakeActor] = []
                self.seq = 0
                self.closed = False

                self.ch = object.__new__(Channel)
                self.ch._channel_name = self.ch_name
                self.ch._local_channel = None
                self.ch._local_channel_id = None
                self.ch._is_owner = False
                self.ch._channel_worker_group = None
                self.ch._closed = False
                self.ch._recovery_thread = None
                self.ch._recovery_stop_event = threading.Event()
                self.ch._recovery_condition = threading.Condition()
                self.ch._actors_lock = threading.RLock()
                self.ch._recovering_channel_ranks = set()
                self.ch._channel_actors_by_rank = {0: self.actor}
                self.ch._main_channel_worker_actor = self.actor

            def _sync(self) -> None:
                nonlocal total_events
                total_events += self.spec.consume_trace_file(self.trace_path)

            def _refresh_actor(self):
                self.actor_version += 1
                self.actor = _FakeActor(self.actor_version, fail_once=False)
                return self.actor

            def _release_all_held(self) -> None:
                for actor in self.held_actors:
                    actor.hold_pending = False
                    while actor.pending_futures:
                        fut, val = actor.pending_futures.pop(0)
                        if not fut.done():
                            fut.set_result((actor.version, val))
                self.held_actors.clear()

            @rule(transient_crash=st.booleans(), hold_pending=st.booleans())
            def enqueue_ordered_put(self, transient_crash: bool, hold_pending: bool):
                if len(self.works) >= 6:
                    return
                idx = self.seq
                self.seq += 1
                actor = _FakeActor(
                    self.actor_version,
                    fail_once=transient_crash,
                    hold_pending=hold_pending,
                )
                if hold_pending:
                    self.held_actors.append(actor)
                work = AsyncChannelWork(
                    channel_name=self.ch_name,
                    channel_key="k0",
                    channel_actor=actor,
                    method="op",
                    channel_actor_getter=self._refresh_actor,
                    retry_interval_s=0.005,
                    ordered=True,
                    val=idx,
                )
                self.works.append((idx, work, "ok", hold_pending))
                self._sync()

            @rule(action=st.sampled_from(["fail", "cancel"]), pick=st.integers(0, 5))
            def interrupt_pending_work(self, action: str, pick: int):
                # Only interrupt works that are held or queued behind an active
                # held work so background retry threads cannot race with our
                # expected outcome bookkeeping.
                held_start = next(
                    (
                        i
                        for i, (_, w, _, is_held) in enumerate(self.works)
                        if is_held and not w.done()
                    ),
                    None,
                )
                if held_start is None:
                    return
                pending_indices = [
                    i
                    for i in range(held_start, len(self.works))
                    if not self.works[i][1].done()
                ]
                if not pending_indices:
                    return
                pos = pending_indices[pick % len(pending_indices)]
                idx, work, outcome, is_held = self.works[pos]
                if outcome != "ok":
                    # Second fail/cancel on an already-interrupted work must be a
                    # no-op (first-outcome-wins on both head and non-head works).
                    if action == "fail":
                        work.fail(RuntimeError(f"second-{idx}"))
                    else:
                        work.cancel()
                    self._sync()
                    return
                if action == "fail":
                    work.fail(RuntimeError(f"injected-{idx}"))
                    self.works[pos] = (idx, work, "fail", is_held)
                else:
                    work.cancel()
                    self.works[pos] = (idx, work, "cancel", is_held)
                self._sync()

            @rule()
            def release_held_works(self):
                if not self.held_actors:
                    return
                self._release_all_held()
                self._sync()

            @rule()
            def wait_all_works(self):
                self._release_all_held()
                for idx, w, outcome, _ in self.works:
                    if outcome == "fail":
                        with pytest.raises(RuntimeError):
                            w.wait()
                    elif outcome == "cancel":
                        assert w.wait() is None
                    else:
                        res = w.wait()
                        assert res[1] == idx
                with AsyncChannelWork.lock:
                    assert (
                        AsyncChannelWork.last_future_per_key.get(f"{self.ch_name}:k0")
                        is None
                    )
                self._sync()

            @rule()
            def close_channel(self):
                if self.closed or len(self.works) < 1:
                    return
                self.closed = True
                self.ch.close()
                self._sync()

            def teardown(self):
                self._release_all_held()
                for idx, w, outcome, _ in self.works:
                    if outcome == "fail":
                        with pytest.raises(RuntimeError):
                            w.wait()
                    elif outcome == "cancel":
                        assert w.wait() is None
                    else:
                        res = w.wait()
                        assert res[1] == idx
                with AsyncChannelWork.lock:
                    assert (
                        AsyncChannelWork.last_future_per_key.get(f"{self.ch_name}:k0")
                        is None
                    )
                if not self.closed:
                    self.ch.close()
                self._sync()

        run_state_machine_as_test(
            ChannelWorkStateMachine,
            settings=settings(
                max_examples=20,
                stateful_step_count=10,
                deadline=None,
                derandomize=True,
                database=None,
            ),
        )
        assert total_events > 40

    def test_detects_ch_invariant_violations(self):
        """Negative mutation tests for CH-1, CH-2, and CH-3."""
        # CH-1: recovery started after channel close
        with pytest.raises(SpecViolationError, match=r"\[CH-1\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "ch_close",
                        "channel_name": "ch0",
                        "recovering_ranks": [],
                    },
                    {"event": "ch_recovery_start", "channel_name": "ch0", "rank": 0},
                ]
            )

        # CH-1: channel closed while recovery still active
        with pytest.raises(SpecViolationError, match=r"\[CH-1\]"):
            validate_scheduler_trace(
                [
                    {"event": "ch_recovery_start", "channel_name": "ch0", "rank": 0},
                    {
                        "event": "ch_close",
                        "channel_name": "ch0",
                        "recovering_ranks": [0],
                    },
                ]
            )

        # CH-2: ordered AsyncChannelWork settled out of FIFO order
        with pytest.raises(SpecViolationError, match=r"\[CH-2\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "ch_work_enqueue",
                        "channel_key": "ch0:k",
                        "work_id": "w1",
                        "ordered": True,
                    },
                    {
                        "event": "ch_work_enqueue",
                        "channel_key": "ch0:k",
                        "work_id": "w2",
                        "ordered": True,
                    },
                    {
                        "event": "ch_work_settle",
                        "channel_key": "ch0:k",
                        "work_id": "w2",
                        "ordered": True,
                        "status": "ok",
                    },
                ]
            )

        # CH-2: retry after work already settled
        with pytest.raises(SpecViolationError, match=r"\[CH-2\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "ch_work_enqueue",
                        "channel_key": "ch0:k",
                        "work_id": "w1",
                        "ordered": True,
                    },
                    {
                        "event": "ch_work_settle",
                        "channel_key": "ch0:k",
                        "work_id": "w1",
                        "ordered": True,
                        "status": "ok",
                    },
                    {
                        "event": "ch_work_retry",
                        "channel_key": "ch0:k",
                        "work_id": "w1",
                    },
                ]
            )

        # CH-3: recovered channel actor after close
        with pytest.raises(SpecViolationError, match=r"\[CH-3\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "ch_close",
                        "channel_name": "ch0",
                        "recovering_ranks": [],
                    },
                    {
                        "event": "ch_recovery_end",
                        "channel_name": "ch0",
                        "rank": 0,
                        "recovered": True,
                    },
                ]
            )

    def test_live_channel_auto_recovery_and_fail_fast_rv(
        self, cluster: Cluster, cluster_trace_path: str
    ):
        """Real Ray Channel auto-recovery preserves FIFO ordering and default fail-fast raises."""
        import ray

        from rlinf.scheduler import Channel

        start_idx = len(load_scheduler_trace(cluster_trace_path))

        # 1. auto_recovery=True: SIGKILL channel worker, verify ordered puts recover cleanly.
        ch_rec = Channel.create(
            name="rv_ch_recover", maxsize=0, distributed=False, auto_recovery=True
        )
        try:
            ch_rec.put("warm", key="k")
            assert ch_rec.get(key="k") == "warm"

            actor_handle = ch_rec._get_channel_actor(0)
            ray.kill(actor_handle)

            # Enqueue ordered async puts across crash + owner recovery.
            works = [ch_rec.put(f"item-{i}", key="k", async_op=True) for i in range(4)]
            for w in works:
                w.wait()
            got = [ch_rec.get(key="k") for _ in range(4)]
            assert got == [f"item-{i}" for i in range(4)]
        finally:
            ch_rec.close()

        # 2. auto_recovery=False (default): SIGKILL channel worker fails fast on put.
        ch_ff = Channel.create(
            name="rv_ch_failfast", maxsize=0, distributed=False, auto_recovery=False
        )
        try:
            ch_ff.put("init", key="k")
            assert ch_ff.get(key="k") == "init"
            ray.kill(ch_ff._get_channel_actor(0))
            time.sleep(0.3)
            with pytest.raises(Exception):
                ch_ff.put("should-fail", key="k")
        finally:
            ch_ff.close()

        all_records = load_scheduler_trace(cluster_trace_path)
        events = {r["event"] for r in all_records[start_idx:]}
        for required in (
            "ch_recovery_start",
            "ch_recovery_end",
            "ch_close",
            "ch_work_enqueue",
            "ch_work_settle",
        ):
            assert required in events, (
                f"Expected '{required}' in channel RV trace; saw {sorted(events)}"
            )
        validate_scheduler_trace(all_records)

    def test_live_n_rank_broadcast_partial_failure_and_rebuild_rv(
        self, cluster: Cluster, cluster_trace_path: str
    ):
        """3-rank broadcast fails fast when rank 2 dies and rebuilds cleanly after scale_down/up."""
        start_idx = len(load_scheduler_trace(cluster_trace_path))
        bcast_g = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0, 0]),
            name="rv_bcast3",
            failover=False,
        )
        try:
            warm = bcast_g.broadcast_catch("rv_bcast3", [0, 1, 2], {"step": 1}).wait()
            assert all(r[0] == "returned" and r[2] == {"step": 1} for r in warm)

            pid2 = bcast_g.execute_on(2).get_pid().wait()[0]
            blk = bcast_g.execute_on(0, 1).broadcast_catch(
                "rv_bcast3", [0, 1, 2], {"step": 2}
            )
            time.sleep(0.3)
            t_kill = time.monotonic()
            os.kill(pid2, signal.SIGKILL)
            res = blk.wait()
            dt = time.monotonic() - t_kill
            assert dt < 10.0, f"3-rank broadcast did not fail fast: took {dt:.2f}s"
            assert all(r[0] == "raised" and r[2] == "TransportError" for r in res), (
                f"Expected TransportError on surviving ranks 0 and 1, got {res}"
            )

            bcast_g.scale_down([2], force=True)
            bcast_g.scale_up(NodePlacementStrategy([0]))
            rebuilt = bcast_g.broadcast_catch(
                "rv_bcast3", [0, 1, 2], {"step": 3}
            ).wait()
            assert all(r[0] == "returned" and r[2] == {"step": 3} for r in rebuilt), (
                f"3-rank broadcast rebuild failed: {rebuilt}"
            )
        finally:
            bcast_g.shutdown()

        all_records = load_scheduler_trace(cluster_trace_path)
        events = {r["event"] for r in all_records[start_idx:]}
        for required in (
            "pg_oob_abort",
            "pg_reset_complete",
            "pg_init_complete",
            "scale_down_start",
            "scale_down_end",
            "scale_up_start",
            "scale_up_end",
        ):
            assert required in events, (
                f"Expected '{required}' in 3-rank broadcast RV trace; saw {sorted(events)}"
            )
        validate_scheduler_trace(all_records)

    def test_detects_gen_invariant_violations(self):
        """Negative mutation tests: GEN-1..GEN-3 catch non-monotonic and fenced violations."""
        # GEN-1: non-monotonic generation on register
        with pytest.raises(SpecViolationError, match=r"\[GEN-1\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "worker_register",
                        "addr": "g:0",
                        "unique_id": "u1",
                        "generation": 2,
                    },
                    {
                        "event": "worker_register",
                        "addr": "g:0",
                        "unique_id": "u2",
                        "generation": 2,
                    },
                ]
            )
        # GEN-2: out-of-order CommandManager registration below fenced floor
        with pytest.raises(SpecViolationError, match=r"\[GEN-2\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "cmd_register_worker",
                        "addr": "g:0",
                        "unique_id": "u1",
                        "generation": 1,
                    },
                    {
                        "event": "cmd_unregister_worker",
                        "addr": "g:0",
                        "unique_id": "u1",
                        "generation": 1,
                        "failed_req_ids": [],
                    },
                    {
                        "event": "cmd_register_worker",
                        "addr": "g:0",
                        "unique_id": "u2",
                        "generation": 1,
                    },
                ]
            )
        # GEN-2: enqueueing command for fenced generation
        with pytest.raises(SpecViolationError, match=r"\[GEN-2\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "cmd_register_worker",
                        "addr": "g:0",
                        "unique_id": "u2",
                        "generation": 2,
                    },
                    {
                        "event": "cmd_enqueued",
                        "addr": "g:0",
                        "req_id": "r1",
                        "target_generation": 1,
                        "no_return": True,
                    },
                ]
            )
        # GEN-3: accepting channel put from fenced sender generation
        with pytest.raises(SpecViolationError, match=r"\[GEN-3\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "ch_sender_fenced",
                        "channel_name": "ch0",
                        "sender_addr": "g:0",
                        "min_valid_generation": 2,
                    },
                    {
                        "event": "ch_put_accepted",
                        "channel_name": "ch0",
                        "sender_addr": "g:0",
                        "sender_generation": 1,
                    },
                ]
            )

    def test_live_generation_fencing_control_and_channel_rv(
        self, cluster: Cluster, cluster_trace_path: str
    ):
        """Real Ray workers verify monotonic generation and zombie fencing on control + Channel."""
        import ray

        from rlinf.scheduler import Channel
        from rlinf.scheduler.channel import StaleGenerationError
        from rlinf.scheduler.manager import CommandManager, WorkerManager

        start_idx = len(load_scheduler_trace(cluster_trace_path))
        ch = Channel.create(
            name="rv_gen_ch", maxsize=0, distributed=False, auto_recovery=True
        )
        group = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="rv_gen_prod",
            failover=False,
        )
        addr = WorkerAddress("rv_gen_prod", 0)
        wm = WorkerManager.get_proxy()
        cm = CommandManager.get_proxy()
        try:
            gen1 = group.execute_on(0).channel_put(ch, "from-gen-1", "k").wait()[0]
            assert gen1 == 1, f"Expected first slot generation 1, got {gen1}"
            assert ch.get(key="k") == "from-gen-1"

            # Scale down gen 1: WorkerManager fences gen 1 (min_valid=2) and pushes
            # on_concerned_worker_death(dead_generation=1) to ChannelWorker.
            group.scale_down([0], force=False)
            assert wm.get_min_valid_generation(addr) == 2

            # Late/zombie Channel put from gen 1 must be rejected immediately.
            ch_actor = ch._get_channel_actor(0)
            with pytest.raises(Exception) as exc_info:
                ray.get(
                    ch_actor.put_via_ray.remote(
                        item="zombie-gen-1",
                        weight=0,
                        key="k",
                        src_addr=addr,
                        src_generation=1,
                    )
                )
            assert "StaleGenerationError" in repr(exc_info.value) or isinstance(
                exc_info.value, StaleGenerationError
            )
            assert ch.empty(key="k")

            # Scale up replacement at rank 0 -> strictly higher generation 2.
            group.scale_up(NodePlacementStrategy([0]))
            gen2 = group.execute_on(0).channel_put(ch, "from-gen-2", "k").wait()[0]
            assert gen2 == 2, f"Expected replacement slot generation 2, got {gen2}"
            assert ch.get(key="k") == "from-gen-2"

            # Out-of-order stale CommandManager.register_worker(gen=1) must be ignored,
            # and commands targeting gen 1 must be rejected while gen 2 stays active.
            cm.register_worker(addr, "stale-ooo-uid", generation=1)
            stale_resps = Worker.dispatch_worker_cmd(
                function_name="update_state",
                worker_addresses=[addr],
                kwargs={"world_size": 1},
                target_generations={addr: 1},
                wait_timeout_s=5.0,
            )
            assert len(stale_resps) == 1 and stale_resps[0].success is False

            valid_resps = Worker.dispatch_worker_cmd(
                function_name="update_state",
                worker_addresses=[addr],
                kwargs={"world_size": 1},
                target_generations={addr: 2},
                wait_timeout_s=5.0,
            )
            assert len(valid_resps) == 1 and valid_resps[0].success is True

            # Zombie put from gen 1 is STILL fenced after gen 2 is active.
            with pytest.raises(Exception) as exc_info2:
                ray.get(
                    ch_actor.put_via_ray.remote(
                        item="zombie-after-gen-2",
                        weight=0,
                        key="k",
                        src_addr=addr,
                        src_generation=1,
                    )
                )
            assert "StaleGenerationError" in repr(exc_info2.value) or isinstance(
                exc_info2.value, StaleGenerationError
            )
            assert ch.empty(key="k")

            # Kill and auto-recover ChannelWorker itself: the fresh replacement
            # actor starts with a cold cache and must seed min_valid_generation
            # from WorkerManager so a zombie gen-1 put is STILL rejected.
            old_ch_actor = ch._get_channel_actor(0)
            ray.kill(old_ch_actor, no_restart=True)
            deadline = time.monotonic() + 15.0
            new_ch_actor = old_ch_actor
            while time.monotonic() < deadline:
                ch._refresh_channel_actors()
                candidate = ch._get_channel_actor(0)
                if (
                    candidate is not None
                    and candidate != old_ch_actor
                    and ch._is_channel_rank_alive(0)
                ):
                    new_ch_actor = candidate
                    break
                time.sleep(0.1)
            assert new_ch_actor != old_ch_actor, "ChannelWorker did not recover"
            with pytest.raises(Exception) as exc_info3:
                ray.get(
                    new_ch_actor.put_via_ray.remote(
                        item="zombie-after-channel-restart",
                        weight=0,
                        key="k",
                        src_addr=addr,
                        src_generation=1,
                    )
                )
            assert "StaleGenerationError" in repr(exc_info3.value) or isinstance(
                exc_info3.value, StaleGenerationError
            )
            assert ch.empty(key="k")
            # Active gen 2 still puts cleanly onto the recovered ChannelWorker.
            gen2_after = (
                group.execute_on(0)
                .channel_put(ch, "from-gen-2-after-ch-restart", "k")
                .wait()[0]
            )
            assert gen2_after == 2
            assert ch.get(key="k") == "from-gen-2-after-ch-restart"
        finally:
            group.shutdown()
            ch.close()

        all_records = load_scheduler_trace(cluster_trace_path)
        events = {r["event"] for r in all_records[start_idx:]}
        for required in (
            "worker_register",
            "worker_unregister",
            "ch_sender_fenced",
            "ch_put_accepted",
            "ch_put_fenced",
            "cmd_register_rejected",
            "cmd_rejected",
        ):
            assert required in events, (
                f"Expected '{required}' in generation-fencing RV trace; saw {sorted(events)}"
            )
        validate_scheduler_trace(all_records)

    def test_live_async_enqueue_does_not_deadlock_during_pg_init_rv(
        self, cluster: Cluster, cluster_trace_path: str, tmp_path: Path
    ):
        """Back-to-back async sends must not deadlock on Connection._lock during init."""
        start_idx = len(load_scheduler_trace(cluster_trace_path))
        marker = tmp_path / "two_async_enqueued"
        sender = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="rv_async_lock_s",
            failover=False,
        )
        receiver = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="rv_async_lock_r",
            failover=False,
        )
        try:
            send_call = sender.send_two_async_before_peer(
                "rv_async_lock_r", 0, str(marker)
            )
            deadline = time.monotonic() + 8.0
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert marker.exists(), (
                "Second async_op=True send blocked behind _init_process_group lock"
            )
            recv_res = receiver.recv_two_objs("rv_async_lock_s", 0).wait()[0]
            enqueue_elapsed, status = send_call.wait()[0]
            assert status == "ok"
            assert enqueue_elapsed < 2.0
            assert recv_res == ("m1", "m2")
        finally:
            sender.shutdown()
            receiver.shutdown()

        all_records = load_scheduler_trace(cluster_trace_path)
        assert len(all_records) > start_idx
        validate_scheduler_trace(all_records)

    def test_live_wait_thread_startup_race_terminal_and_replay_rv(
        self,
        cluster: Cluster,
        cluster_trace_path: str,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Terminal or replay decisions arriving before _wait_thread starts must not return None."""
        from rlinf.scheduler import WorkerGroupFuncExecutionError
        from rlinf.scheduler.worker.worker_group import WorkerGroupFuncResult

        start_idx = len(load_scheduler_trace(cluster_trace_path))
        grp = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="rv_startup_race",
            failover=False,
            max_restarts=1,
            max_func_retries=1,
        )
        try:
            orig_start = threading.Thread.start

            # Case A: _mark_ranks_terminal_forced runs before _wait_thread executes.
            injected_a = [False]

            def _start_with_forced_terminal(thread_self: threading.Thread):
                if (
                    not injected_a[0]
                    and getattr(thread_self._target, "__name__", None)
                    == "_wait_for_results"
                ):
                    injected_a[0] = True
                    res_obj = thread_self._target.__self__
                    res_obj._mark_ranks_terminal_forced([0])
                return orig_start(thread_self)

            monkeypatch.setattr(threading.Thread, "start", _start_with_forced_terminal)
            res_a = WorkerGroupFuncResult(
                worker_group=grp,
                results={},
                func_name="get_pid",
                cls_name="ElasticProbeWorker",
                target_ranks=[0],
                args=(),
                kwargs={},
                failover=False,
                max_restarts=1,
                max_func_retries=1,
                dispatched_workers={},
            )
            monkeypatch.setattr(threading.Thread, "start", orig_start)
            assert injected_a[0]
            with pytest.raises(WorkerGroupFuncExecutionError) as exc_info:
                res_a.wait()
            assert exc_info.value.failed_ranks == [0]

            # Case B: _schedule_replay_on_recovered_ranks runs before _wait_thread executes.
            injected_b = [False]

            def _start_with_early_replay(thread_self: threading.Thread):
                if (
                    not injected_b[0]
                    and getattr(thread_self._target, "__name__", None)
                    == "_wait_for_results"
                ):
                    injected_b[0] = True
                    res_obj = thread_self._target.__self__
                    res_obj._schedule_replay_on_recovered_ranks([0])
                return orig_start(thread_self)

            monkeypatch.setattr(threading.Thread, "start", _start_with_early_replay)
            res_b = WorkerGroupFuncResult(
                worker_group=grp,
                results={},
                func_name="get_pid",
                cls_name="ElasticProbeWorker",
                target_ranks=[0],
                args=(),
                kwargs={},
                failover=False,
                max_restarts=1,
                max_func_retries=1,
                dispatched_workers={},
            )
            monkeypatch.setattr(threading.Thread, "start", orig_start)
            assert injected_b[0]
            out_b = res_b.wait()
            assert len(out_b) == 1 and isinstance(out_b[0], int) and out_b[0] > 0
        finally:
            grp.shutdown()

        all_records = load_scheduler_trace(cluster_trace_path)
        assert len(all_records) > start_idx
        validate_scheduler_trace(all_records)

    def test_live_sync_worker_state_preserves_recovering_rank_rv(
        self, cluster: Cluster, cluster_trace_path: str, tmp_path: Path
    ):
        """Concurrent sync_worker_state during auto-recovery must not prune the recovering rank."""
        start_idx = len(load_scheduler_trace(cluster_trace_path))
        marker = str(tmp_path / "sync_recover_marker")
        grp = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name="rv_sync_recover",
            failover=False,
            max_restarts=2,
            max_func_retries=2,
        )
        try:
            call = grp.crash_once_or_tag(marker, "sync_probe")
            stop_polling = threading.Event()
            pruned_during_recovery: list[int] = []
            scale_up_collisions: list[int] = []

            def _hammer_sync():
                while not stop_polling.is_set():
                    recovering = grp._snapshot_active_recovery_ranks()
                    if 1 in recovering:
                        pruned = grp.sync_worker_state(force=True)
                        pruned_during_recovery.extend(pruned)
                        with grp._membership_lock:
                            candidate = grp._resolve_scale_up_ranks(1)
                            if 1 in candidate:
                                scale_up_collisions.append(1)
                    time.sleep(0.01)

            poller = threading.Thread(target=_hammer_sync, daemon=True)
            poller.start()
            try:
                res = call.wait()
            finally:
                stop_polling.set()
                poller.join(timeout=5.0)
            assert [r[0] for r in res] == [0, 1]
            assert 1 not in pruned_during_recovery
            assert not scale_up_collisions
        finally:
            grp.shutdown()

        all_records = load_scheduler_trace(cluster_trace_path)
        events = {r["event"] for r in all_records[start_idx:]}
        assert "ar_recovery_start" in events
        assert "ar_recovery_end" in events
        validate_scheduler_trace(all_records)

    def test_live_channel_fenced_put_unblocks_sender_and_shutdown_rv(
        self, cluster: Cluster, cluster_trace_path: str
    ):
        """Fenced worker Channel.put must fail promptly, settle async send, and shut down cleanly."""
        from rlinf.scheduler import Channel

        start_idx = len(load_scheduler_trace(cluster_trace_path))
        ch = Channel.create(
            name="rv_fence_wedge_ch", maxsize=1, distributed=False, auto_recovery=True
        )
        cold_grp = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="rv_fence_cold",
            failover=False,
        )
        warm_grp = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="rv_fence_warm",
            failover=False,
        )
        try:
            # 1. Cold link: fence before any put, verify put fails and shutdown is fast.
            ch.fence_sender(WorkerAddress("rv_fence_cold", 0), 2)
            cold_status, cold_err = (
                cold_grp.execute_on(0).channel_put_catch(ch, "cold", "k").wait()[0]
            )
            assert cold_status == "raised" and "StaleGenerationError" in cold_err
            t0 = time.monotonic()
            cold_grp.shutdown()
            cold_shutdown_s = time.monotonic() - t0
            assert cold_shutdown_s < 4.0, (
                f"Cold fenced sender shutdown hung ({cold_shutdown_s:.2f}s)"
            )

            # 2. Healthy QueueFull must NOT poison the warm sender's collective group.
            assert warm_grp.execute_on(0).channel_put_nowait_catch(
                ch, "first", "q"
            ).wait()[0] == ("ok", "1")
            full_status, full_err = (
                warm_grp.execute_on(0)
                .channel_put_nowait_catch(ch, "second", "q")
                .wait()[0]
            )
            assert full_status == "raised" and "QueueFull" in full_err
            assert ch.get(key="q") == "first"
            assert warm_grp.execute_on(0).channel_put_nowait_catch(
                ch, "after_full", "q"
            ).wait()[0] == ("ok", "1")
            assert ch.get(key="q") == "after_full"

            # 3. Warm link: fence gen 1 while P2P Gloo group is live, verify next put fails
            #    and shutdown finishes cleanly without wedging the send queue.
            ch.fence_sender(WorkerAddress("rv_fence_warm", 0), 2)
            warm_status, warm_err = (
                warm_grp.execute_on(0).channel_put_catch(ch, "warm", "q").wait()[0]
            )
            assert warm_status == "raised" and "StaleGenerationError" in warm_err
            assert ch.empty(key="q")
            t1 = time.monotonic()
            warm_grp.shutdown()
            warm_shutdown_s = time.monotonic() - t1
            assert warm_shutdown_s < 4.0, (
                f"Warm fenced sender shutdown hung ({warm_shutdown_s:.2f}s)"
            )
        finally:
            cold_grp.shutdown()
            warm_grp.shutdown()
            ch.close()

        all_records = load_scheduler_trace(cluster_trace_path)
        events = {r["event"] for r in all_records[start_idx:]}
        assert "ch_put_fenced" in events
        assert "pg_shutdown_complete" in events
        validate_scheduler_trace(all_records)

    def test_reset_on_failure_orders_pg_reset_complete_before_reinit_t4(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """pg_reset_complete must precede any concurrent pg_init_complete even with slow sub-groups."""
        from rlinf.scheduler.trace import emit_scheduler_trace

        trace_path = str(tmp_path / "reset_order_t4.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        cg = Connection(
            spec=None,
            name="pg_order_t4",
            worker_addresses=[WorkerAddress("w", 0), WorkerAddress("w", 1)],
            cur_worker_address=WorkerAddress("w", 0),
            logger=logging.getLogger("test_reset_order_t4"),
            start_work_queues=True,
        )
        cg._initialized_epoch = 1

        mc_shutdown_started = threading.Event()

        class _SlowTransport:
            def abort(self, reason: str = "") -> None:
                del reason

            def shutdown(self, peer_dead: bool = True) -> None:
                del peer_dead
                mc_shutdown_started.set()
                time.sleep(0.15)

        cg._transport = _SlowTransport()

        # Simulate prior OOB abort on this group.
        emit_scheduler_trace(
            "pg_oob_abort",
            pg_name=cg._name,
            worker_addr=cg._cur_worker_address.get_name(),
            reason="test",
        )

        def _concurrent_reinit() -> None:
            assert mc_shutdown_started.wait(timeout=2.0), (
                "_SlowTransport.shutdown was never invoked!"
            )
            with cg._lock:
                with cg._state_trace_lock:
                    emit_scheduler_trace(
                        "pg_init_complete",
                        pg_name=cg._name,
                        worker_addr=cg._cur_worker_address.get_name(),
                        epoch=2,
                    )

        reinit_thread = threading.Thread(target=_concurrent_reinit, daemon=True)
        reinit_thread.start()
        try:
            cg.reset_on_failure(peer_dead=True)
            reinit_thread.join(timeout=5.0)
        finally:
            cg.reset_on_failure(peer_dead=True, recreate_queues=False)

        assert mc_shutdown_started.is_set()
        records = load_scheduler_trace(trace_path)
        events = [r["event"] for r in records[:3]]
        assert events == ["pg_oob_abort", "pg_reset_complete", "pg_init_complete"]
        validate_scheduler_trace(records)

    @pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.device_count() < 2,
        reason="Requires at least 2 GPUs for multi-tensor NCCL pipelining check.",
    )
    def test_live_gpu_tensor_list_avoids_per_tensor_stream_sync(
        self, cluster: Cluster, cluster_trace_path: str
    ):
        """Multi-tensor GPU list transfer should sync once per list, not once per tensor."""
        start_idx = len(load_scheduler_trace(cluster_trace_path))
        n_tensors = 8
        sender = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=FlexiblePlacementStrategy([[0]]),
            name="rv_gpu_pipe_s",
            failover=False,
        )
        receiver = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=FlexiblePlacementStrategy([[1]]),
            name="rv_gpu_pipe_r",
            failover=False,
        )
        try:
            recv_call = receiver.recv_gpu_list("rv_gpu_pipe_s", 0)
            sync_count = sender.send_gpu_list_count_syncs(
                "rv_gpu_pipe_r", 0, n_tensors
            ).wait()[0]
            received = recv_call.wait()[0]
            assert received == [float(i + 1) for i in range(n_tensors)]
            assert 1 <= sync_count <= 2, (
                f"Expected single post-list stream sync for {n_tensors} tensors, "
                f"got {sync_count}"
            )
        finally:
            sender.shutdown()
            receiver.shutdown()

        all_records = load_scheduler_trace(cluster_trace_path)
        assert len(all_records) > start_idx
        validate_scheduler_trace(all_records)

    def test_live_shutdown_terminates_inflight_auto_recovery_call_rv(
        self, cluster: Cluster, cluster_trace_path: str
    ):
        """WorkerGroup.shutdown() must terminate in-flight auto-recovery calls without hanging."""
        from rlinf.scheduler import WorkerGroupFuncExecutionError

        start_idx = len(load_scheduler_trace(cluster_trace_path))
        grp = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name="rv_shutdown_inflight",
            failover=False,
            max_restarts=3,
            max_func_retries=3,
        )
        call = grp.block_until_killed(30.0)
        time.sleep(0.2)
        t0 = time.monotonic()
        grp.shutdown()
        with pytest.raises(WorkerGroupFuncExecutionError) as exc_info:
            call.wait()
        elapsed = time.monotonic() - t0
        assert elapsed < 15.0, f"In-flight call hung after shutdown ({elapsed:.2f}s)"
        assert exc_info.value.failed_ranks == [0]

        all_records = load_scheduler_trace(cluster_trace_path)
        new_records = all_records[start_idx:]
        spec = SchedulerSpec()
        for rec in new_records:
            spec.step(rec)
        spec.raise_if_violated()
        spec.assert_shutdown_quiescent()

    def test_collective_group_abort_and_shutdown_latch_lifecycle(self):
        """Transient abort_local must not livelock future init; final shutdown must stay latched."""
        from unittest import mock

        from rlinf.scheduler.connection.rendezvous import ClusterRendezvous
        from rlinf.scheduler.connection.spec import ConnectionSpec, PeerSpec

        addr0 = WorkerAddress("w", 0)
        addr1 = WorkerAddress("w", 1)
        spec = ConnectionSpec(
            name="cg_latch_lifecycle",
            master_addr="127.0.0.1",
            peers=(
                PeerSpec(
                    rank=0,
                    name=addr0.get_name(),
                    ip="127.0.0.1",
                    address=addr0,
                    unique_id="u0",
                    generation=1,
                ),
                PeerSpec(
                    rank=1,
                    name=addr1.get_name(),
                    ip="127.0.0.1",
                    address=addr1,
                    unique_id="u1",
                    generation=1,
                ),
            ),
            epoch=1,
        )
        conn_mgr = mock.Mock()
        conn_mgr.get_connection_epoch.return_value = 1
        worker_mgr = mock.Mock()
        rendezvous = ClusterRendezvous(
            cur_worker_address=addr0,
            conn_manager=conn_mgr,
            worker_manager=worker_mgr,
            logger=logging.getLogger("test_latch_lifecycle"),
        )
        cg = Connection(
            spec=None,
            name="cg_latch_lifecycle",
            worker_addresses=[addr0, addr1],
            cur_worker_address=addr0,
            rendezvous=rendezvous,
            logger=logging.getLogger("test_latch_lifecycle"),
            start_work_queues=True,
        )

        try:
            # 1. Standalone abort_local() with _spec=None fails once, consumes latch,
            #    and lets the next _ensure_initialized() resolve spec instead of livelocking.
            cg.abort_local("stale put rejected")
            with pytest.raises(TransportError):
                cg._ensure_initialized()
            assert not cg._aborted_event.is_set()

            class _StopAfterResolve(Exception):
                pass

            with (
                mock.patch.object(rendezvous, "resolve_spec", return_value=spec),
                mock.patch.object(
                    rendezvous, "prepare_rendezvous", side_effect=_StopAfterResolve()
                ),
            ):
                with pytest.raises(_StopAfterResolve):
                    cg._ensure_initialized()
            assert cg._spec is spec

            # 2. Final shutdown (recreate_queues=False) sets _shut_down=True and keeps
            #    _aborted_event latched even if raise_if_rendezvous_should_abort runs.
            cg.reset_on_failure(peer_dead=True, recreate_queues=False)
            assert cg._shut_down is True
            assert cg._aborted_event.is_set()
            with pytest.raises(TransportError):
                rendezvous.raise_if_rendezvous_should_abort(
                    spec,
                    barrier_epoch=1,
                    worker_addresses=[addr0, addr1],
                    on_stale_reset=cg._clear_local_state,
                    abort_event=cg._aborted_event,
                )
            assert cg._aborted_event.is_set()
            with pytest.raises(TransportError, match="shut down"):
                cg._ensure_initialized()
        finally:
            if not cg._shut_down:
                cg.reset_on_failure(peer_dead=True, recreate_queues=False)

    def test_shutdown_drain_timeout_fails_queued_and_late_works(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """reset_on_failure(recreate_queues=False) must fail queued works even on drain_timeout."""
        trace_path = str(tmp_path / "drain_timeout_shutdown.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        cg = Connection(
            spec=None,
            name="cg_drain_timeout",
            worker_addresses=[WorkerAddress("w", 0), WorkerAddress("w", 1)],
            cur_worker_address=WorkerAddress("w", 0),
            logger=logging.getLogger("test_drain_timeout"),
            start_work_queues=True,
        )

        started = threading.Event()
        release = threading.Event()

        def _blocked():
            started.set()
            release.wait(timeout=2.0)
            raise TransportError("aborted")

        w1 = AsyncFuncWork(_blocked, should_retry=True, retry_exception=TransportError)
        w2 = AsyncFuncWork(lambda: "queued")
        cg._watch_work(w1, "send", 0, is_async=True)
        cg._watch_work(w2, "send", 1, is_async=True)
        cg._enqueue_async_work("_send_work_queues", "send", w1, 0, None)
        assert started.wait(timeout=2.0)
        cg._enqueue_async_work("_send_work_queues", "send", w2, 1, None)

        cg.reset_on_failure(drain_timeout=0.05, peer_dead=True, recreate_queues=False)
        # Queued w2 must already be failed even before w1 exits.
        assert w2.done(), "Queued work w2 was silently dropped on drain_timeout"
        with pytest.raises(TransportError):
            w2.wait()

        # Releasing w1 must also settle w1 cleanly via the late-replay sink.
        release.set()
        deadline = time.monotonic() + 2.0
        while not w1.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert w1.done(), "Late-exiting work w1 was silently dropped on shutdown"
        with pytest.raises(TransportError):
            w1.wait()
        validate_scheduler_trace(load_scheduler_trace(trace_path))

    def test_channel_worker_fence_sender_unregisters_before_peer_dead_reset(self):
        """fence_sender must unregister ConnectionManager before reset_on_failure(peer_dead=True)."""
        from unittest import mock

        from rlinf.scheduler.channel.channel_worker import ChannelWorker

        cw = ChannelWorker.__new__(ChannelWorker)
        cw._group_name = "ch_fence_order"
        cw._rank = 0
        cw._generation_fence_lock = threading.Lock()
        cw._min_valid_generation_by_sender = {}
        cw._inflight_put_recvs = {}
        cw._comm_lock = _TrackedRLock()

        src_addr = WorkerAddress("prod", 0)
        peer_info = mock.Mock(address=src_addr, generation=1, unique_id="uid-1")
        call_order: list[str] = []

        group = mock.Mock()
        group._name = "cg-ch_fence_order:0-prod:0"
        group._worker_addresses = [WorkerAddress("ch_fence_order", 0), src_addr]
        group._spec = mock.Mock(peers=[peer_info])
        group.abort_local.side_effect = lambda **_: call_order.append("abort_local")
        group.reset_on_failure.side_effect = lambda **kw: call_order.append(
            f"reset(peer_dead={kw.get('peer_dead')})"
        )
        cw._rendezvous = mock.Mock(_name_conn_map={group._name: group})
        cw._rendezvous.snapshot_local_connections.return_value = [(group._name, group)]

        conn_mgr = mock.Mock()
        conn_mgr.unregister_connection_if_stale.side_effect = lambda *_: (
            call_order.append("unregister_if_stale")
        )
        with mock.patch(
            "rlinf.scheduler.manager.ConnectionManager.get_proxy",
            return_value=conn_mgr,
        ):
            assert cw.fence_sender(src_addr, 2) == 2

        assert call_order == [
            "abort_local",
            "unregister_if_stale",
            "reset(peer_dead=True)",
        ]

    def test_async_coll_work_then_enforces_abort_check_and_error_wrapping(self):
        """AsyncCollWork.then() must propagate transport abort checks and TransportError."""
        from unittest import mock

        from rlinf.scheduler.connection.async_work import AsyncCollWork

        fut = torch.futures.Future()
        raw_work = mock.Mock()
        raw_work.get_future.return_value = fut
        transport = mock.Mock(is_aborted=True, abort_reason="peer dead")
        coll_work = AsyncCollWork([raw_work], transport=transport, sync_device=None)

        called = [False]
        chained = coll_work.then(lambda: called.__setitem__(0, True))
        fut.set_result(None)
        with pytest.raises(TransportError, match="peer dead"):
            chained.wait()
        assert not called[0]

    def test_spec_t4_allows_replacement_incarnation_init_after_death_and_ar5_prune(
        self,
    ):
        """T4 must not false-positive across worker death; AR-5 rejects failed prune calls."""
        validate_scheduler_trace(
            [
                {
                    "event": "worker_register",
                    "addr": "w:0",
                    "unique_id": "u1",
                    "generation": 1,
                },
                {
                    "event": "pg_init_complete",
                    "worker_addr": "w:0",
                    "pg_name": "pg0",
                    "epoch": 1,
                },
                {
                    "event": "pg_oob_abort",
                    "worker_addr": "w:0",
                    "pg_name": "pg0",
                    "epoch": 1,
                },
                {
                    "event": "worker_unregister",
                    "addr": "w:0",
                    "unique_id": "u1",
                    "generation": 1,
                },
                {
                    "event": "worker_register",
                    "addr": "w:0",
                    "unique_id": "u2",
                    "generation": 2,
                },
                {
                    "event": "pg_init_complete",
                    "worker_addr": "w:0",
                    "pg_name": "pg0",
                    "epoch": 2,
                },
            ]
        )
        with pytest.raises(SpecViolationError, match=r"\[AR-5\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "ar_call_start",
                        "call_id": "c_prune_fail",
                        "group_name": "g",
                        "target_ranks": [0],
                        "max_restarts": 0,
                        "max_func_retries": 0,
                        "failover": False,
                        "on_error": "prune",
                    },
                    {
                        "event": "ar_call_end",
                        "call_id": "c_prune_fail",
                        "group_name": "g",
                        "status": "failed",
                    },
                ]
            )

    def test_channel_worker_fence_fails_stale_inflight_put_recv_without_stealing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Fencing gen 1 must fail its in-flight put recv so it cannot steal gen 2's item."""
        from unittest import mock

        from rlinf.scheduler.channel import StaleGenerationError
        from rlinf.scheduler.channel.channel_worker import ChannelWorker
        from rlinf.scheduler.channel.hooks import resolve_collector

        trace_path = str(tmp_path / "channel_fence_inflight_recv.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        cg = Connection(
            spec=None,
            name="cg-ch-prod",
            worker_addresses=[WorkerAddress("ch", 0), WorkerAddress("prod", 0)],
            cur_worker_address=WorkerAddress("ch", 0),
            logger=logging.getLogger("test_ch_fence_recv"),
            start_work_queues=True,
        )

        cw = ChannelWorker.__new__(ChannelWorker)
        cw._group_name = "ch_no_steal"
        cw._rank = 0
        cw._generation_fence_lock = threading.Lock()
        cw._min_valid_generation_by_sender = {}
        cw._inflight_put_recvs = {}
        cw._comm_lock = _TrackedRLock()
        cw._death_handler_lock = threading.Lock()
        cw._pending_death_peers = {}
        cw._worker_manager = None
        cw._rendezvous = None
        cw._collector = resolve_collector(None)
        cw._deals = False
        cw._queue_map = {}
        cw._consumer_queues = {}
        cw._logger = logging.getLogger("test_ch_no_steal")

        delivered: list[tuple[int, str]] = []
        allow_deliver = threading.Event()
        comm_counter = [0]

        def _fake_recv(_grp, _rank, async_op=True):
            assert async_op is True
            cid = comm_counter[0]
            comm_counter[0] += 1

            def _recv_op():
                if not allow_deliver.is_set():
                    raise TransportError("peer gen 1 died")
                delivered.append((cid, "fresh-item"))
                return ("fresh-item", ("k", 0))

            w = AsyncFuncWork(
                _recv_op,
                should_retry=True,
                retry_exception=TransportError,
                retry_time=0.005,
            )
            cg._watch_work(w, "recv", cid, is_async=True)
            cg._enqueue_async_work("_recv_work_queues", "recv", w, cid, None)
            return w

        cw.recv = _fake_recv

        async def _scenario() -> None:
            src = WorkerAddress("prod", 0)
            t1 = asyncio.create_task(cw.put(src, nowait=False, src_generation=1))
            await asyncio.sleep(0.03)
            # Fence gen 1 and reset recv queue; stale gen-1 recv must be failed and NOT requeued.
            cw._advance_sender_fence(src, 2)
            cg.reset_on_failure(drain_timeout=1.0, peer_dead=True, recreate_queues=True)

            with pytest.raises(StaleGenerationError):
                await t1

            # Gen 2 put arrives and receives fresh-item cleanly (comm_id=1, never stolen by comm_id=0).
            t2 = asyncio.create_task(cw.put(src, nowait=False, src_generation=2))
            await asyncio.sleep(0.02)
            allow_deliver.set()
            await t2
            assert delivered == [(1, "fresh-item")]
            assert cw.qsize("k") == 1

        try:
            with mock.patch.object(cw, "maxsize", return_value=0):
                asyncio.run(_scenario())
        finally:
            cg.reset_on_failure(
                drain_timeout=1.0, peer_dead=True, recreate_queues=False
            )

        validate_scheduler_trace(load_scheduler_trace(trace_path))

    def test_concurrent_reset_and_shutdown_settles_all_works_co2(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Overlapping reset_on_failure(recreate=True) and final shutdown must satisfy CO-2."""
        trace_path = str(tmp_path / "concurrent_reset_shutdown_co2.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        cg = Connection(
            spec=None,
            name="cg_conc_reset",
            worker_addresses=[WorkerAddress("w", 0), WorkerAddress("w", 1)],
            cur_worker_address=WorkerAddress("w", 0),
            logger=logging.getLogger("test_conc_reset"),
            start_work_queues=True,
        )

        works: list[AsyncFuncWork] = []
        for cid in range(4):
            w = AsyncFuncWork(
                lambda: (_ for _ in ()).throw(TransportError("transient")),
                should_retry=True,
                retry_exception=TransportError,
                retry_time=0.005,
            )
            cg._watch_work(w, "send", cid, is_async=True)
            cg._enqueue_async_work("_send_work_queues", "send", w, cid, None)
            works.append(w)

        t_reset = threading.Thread(
            target=cg.reset_on_failure,
            kwargs={"drain_timeout": 0.5, "peer_dead": True, "recreate_queues": True},
        )
        t_shutdown = threading.Thread(
            target=cg.reset_on_failure,
            kwargs={"drain_timeout": 0.5, "peer_dead": True, "recreate_queues": False},
        )
        t_reset.start()
        t_shutdown.start()
        t_reset.join(timeout=5.0)
        t_shutdown.join(timeout=5.0)

        for w in works:
            assert w.done(), (
                "AsyncFuncWork left unsettled after concurrent reset+shutdown"
            )
        validate_scheduler_trace(load_scheduler_trace(trace_path))

    def test_sync_and_check_abort_wraps_stream_error_and_liveness_forwards_gen(self):
        """sync_and_check_abort wraps stream errors in TransportError; liveness passes dead_generation."""
        from unittest import mock

        from rlinf.scheduler.connection.spec import ConnectionSpec, PeerSpec
        from rlinf.scheduler.hardware import AcceleratorType
        from rlinf.scheduler.transport.accel_plane import AccelPlane
        from rlinf.scheduler.transport.transport import Transport

        stream_spec = ConnectionSpec(
            name="pg_stream_err",
            master_addr="127.0.0.1",
            peers=(
                PeerSpec(
                    rank=0,
                    name="w:0",
                    ip="127.0.0.1",
                    accelerator_type=AcceleratorType.NV_GPU,
                ),
                PeerSpec(
                    rank=1,
                    name="w:1",
                    ip="127.0.0.1",
                    accelerator_type=AcceleratorType.NV_GPU,
                ),
            ),
        )
        transport = Transport(
            rank=0,
            num_channels=1,
            spec=stream_spec,
            logger=logging.getLogger("test_stream_err"),
        )

        with mock.patch.object(
            AccelPlane,
            "sync_current_stream",
            side_effect=RuntimeError("CUDA error: device-side assert"),
        ):
            with pytest.raises(TransportError, match="stream synchronize failed"):
                transport.sync_and_check_abort(torch.device("cuda:0"))
        assert transport.is_aborted

        # Verify check_connection_liveness forwards peer generation to on_concerned_worker_death.
        worker = Worker.__new__(Worker)
        worker._comm_lock = _TrackedRLock()
        worker._self_dispatch_lock = threading.Lock()
        worker._self_dispatched_groups = set()
        worker._worker_address = WorkerAddress("self", 0)
        peer_addr = WorkerAddress("peer", 0)
        fake_group = mock.Mock()
        fake_group._initialized_epoch = 0
        fake_group._transport.is_aborted = False
        fake_group._spec = mock.Mock(
            peers=[
                mock.Mock(
                    address=worker._worker_address, unique_id="u-s", generation=1
                ),
                mock.Mock(address=peer_addr, unique_id="u-p", generation=3),
            ]
        )
        worker._rendezvous = mock.Mock(_name_conn_map={"cg": fake_group})
        worker._rendezvous.snapshot_local_connections.return_value = [
            ("cg", fake_group)
        ]
        worker._rendezvous.get_local_connection.return_value = fake_group
        worker._worker_manager = mock.Mock()
        worker._worker_manager.get_worker_info.return_value = mock.Mock(
            alive=False, actor_name="peer:0", unique_id="u-p"
        )
        recorded_calls: list[dict] = []
        worker.on_concerned_worker_death = lambda **kw: recorded_calls.append(kw)
        worker.check_connection_liveness("cg")
        assert recorded_calls == [
            {
                "dead_worker_address": peer_addr,
                "dead_unique_id": "u-p",
                "dead_generation": 3,
            }
        ]

    def test_sync_collective_ops_after_shutdown_raise_mc_error(self):
        """Sync send/recv/send_tensor/recv_tensor/broadcast raise TransportError after shutdown."""
        src = WorkerAddress("sender", 0)
        dst = WorkerAddress("receiver", 0)
        cg = Connection(
            spec=None,
            name="pg_sync_shutdown",
            worker_addresses=[src, dst],
            cur_worker_address=src,
            logger=logging.getLogger("test_sync_shutdown"),
            start_work_queues=True,
        )

        cg.reset_on_failure(peer_dead=True, recreate_queues=False)

        t = torch.zeros(2)
        with pytest.raises(TransportError, match="shut down"):
            cg.send(t, async_op=False)
        with pytest.raises(TransportError, match="shut down"):
            cg.recv(async_op=False)
        with pytest.raises(TransportError, match="shut down"):
            cg.send_tensor(t, async_op=False)
        with pytest.raises(TransportError, match="shut down"):
            cg.recv_tensor(t, async_op=False)
        with pytest.raises(TransportError, match="shut down"):
            cg.broadcast(t, src_addr=src, async_op=False)
        with pytest.raises(TransportError, match="shut down"):
            cg.send(t, async_op=True).wait()

    def test_sync_devices_and_check_abort_deduplicates_and_syncs_all_devices(self):
        """_sync_accel_devices syncs each unique accelerator device once."""
        from types import SimpleNamespace

        src = WorkerAddress("sender", 0)
        dst = WorkerAddress("receiver", 0)
        cg = Connection(
            spec=None,
            name="pg_multi_dev",
            worker_addresses=[src, dst],
            cur_worker_address=src,
            logger=logging.getLogger("test_multi_dev"),
            start_work_queues=False,
        )

        synced: list[torch.device] = []
        cg._sync_and_check_abort = lambda dev: synced.append(dev)

        cg._sync_accel_devices(
            [
                SimpleNamespace(device=torch.device("cuda:0")),
                SimpleNamespace(device=torch.device("cuda:0")),
            ]
        )
        assert synced == [torch.device("cuda:0")]

        synced.clear()
        cg._sync_accel_devices(
            [
                SimpleNamespace(device=torch.device("cuda:0")),
                SimpleNamespace(device=torch.device("cuda:1")),
                SimpleNamespace(device=torch.device("cuda:0")),
                SimpleNamespace(device=torch.device("cuda:2")),
            ]
        )
        assert set(synced) == {
            torch.device("cuda:0"),
            torch.device("cuda:1"),
            torch.device("cuda:2"),
        }
        assert len(synced) == 3
        cg.reset_on_failure(peer_dead=True, recreate_queues=False)

    def test_channel_worker_put_comm_lock_closes_fence_toctou_window(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """A delayed gen-1 put() must re-check fence under _comm_lock before calling recv()."""
        from rlinf.scheduler.channel import StaleGenerationError
        from rlinf.scheduler.channel.channel_worker import ChannelWorker
        from rlinf.scheduler.channel.hooks import resolve_collector

        trace_path = str(tmp_path / "ch_put_toctou.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        cw = ChannelWorker.__new__(ChannelWorker)
        cw._group_name = "ch_toctou"
        cw._rank = 0
        cw._generation_fence_lock = threading.Lock()
        cw._min_valid_generation_by_sender = {}
        cw._inflight_put_recvs = {}
        cw._comm_lock = _TrackedRLock()
        cw._death_handler_lock = threading.Lock()
        cw._pending_death_peers = {}
        cw._worker_manager = None
        cw._rendezvous = None
        cw._collector = resolve_collector(None)
        cw._deals = False
        cw._queue_map = {}
        cw._consumer_queues = {}
        cw._logger = logging.getLogger("test_ch_toctou")

        src = WorkerAddress("prod", 0)
        recv_called = [False]
        cw.recv = lambda *_a, **_kw: recv_called.__setitem__(0, True)

        orig_validate = cw._validate_sender_generation

        def _validate_then_advance_fence(s_addr, s_gen):
            orig_validate(s_addr, s_gen)
            # Simulate fence_sender advancing min_valid between initial validate and _comm_lock.
            cw._advance_sender_fence(s_addr, 2)

        cw._validate_sender_generation = _validate_then_advance_fence

        with pytest.raises(StaleGenerationError):
            asyncio.run(cw.put(src, nowait=False, src_generation=1))
        assert not recv_called[0], "Fenced gen-1 put called self.recv() after fence!"
        records = load_scheduler_trace(trace_path)
        assert any(r["event"] == "ch_put_fenced" for r in records)
        validate_scheduler_trace(records)

    def test_worker_group_lifecycle_lock_serializes_scale_down_and_recovery(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """_lifecycle_lock serializes _scale_down_if_active and _recover_inflight_ranks (AR-6)."""
        from rlinf.scheduler.worker.worker_group import (
            WorkerGroup,
            WorkerGroupFuncResult,
        )

        trace_path = str(tmp_path / "ar6_lifecycle_lock.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        wg = object.__new__(WorkerGroup)
        wg._worker_group_name = "ar6_toctou_grp"
        wg._cluster = None
        wg._is_owner = True
        wg._membership_lock = threading.RLock()
        wg._lifecycle_lock = threading.RLock()
        wg._inflight_results_lock = threading.RLock()
        wg._recovery_state_lock = threading.Lock()
        wg._inflight_results = {}
        wg._active_recovery_ranks = set()
        wg._pending_recovery_ranks = {0}
        wg._cancelled_recovery_ranks = set()
        wg._is_shut_down = False
        wg._workers = [WorkerGroup.WorkerRank(rank=0, worker="actor-v0")]

        res = object.__new__(WorkerGroupFuncResult)
        res._call_id = "c_ar6"
        res._worker_group = wg
        res._target_ranks = [0]
        res._max_restarts = 2
        res._max_func_retries = 2
        res._failover = False
        res._on_error = None
        res._recovery = CallRecoveryState([0], max_restarts=2, max_func_retries=2)
        res._recovery.failed_ranks.add(0)
        res._state_lock = threading.RLock()
        res._replay_condition = threading.Condition(res._state_lock)
        res._wait_done = False
        res._schedule_on_ranks = lambda ranks: {r: f"ref-{r}" for r in ranks}
        wg._register_inflight_result(res)

        entered_shutdown_worker = threading.Event()
        release_shutdown_worker = threading.Event()
        wg._shutdown_worker = lambda _wi, force=False, clear_auto_recovery=True: (
            entered_shutdown_worker.set(),
            release_shutdown_worker.wait(timeout=2.0),
        )
        wg._recover_failed_workers = lambda ranks: (
            wg._workers.append(WorkerGroup.WorkerRank(rank=0, worker="actor-v1")),
            list(ranks),
        )[1]

        t_sd = threading.Thread(
            target=wg._scale_down_if_active,
            args=([0],),
            kwargs={"force": True, "expected_workers": {0: "actor-v0"}},
        )
        t_rec = threading.Thread(target=wg._recover_inflight_ranks, args=([0],))

        t_sd.start()
        assert entered_shutdown_worker.wait(timeout=2.0)
        t_rec.start()
        time.sleep(0.05)
        # While _scale_down_if_active holds _lifecycle_lock, recovery must NOT have entered ar_recovery_start.
        assert 0 not in wg._snapshot_active_recovery_ranks()
        release_shutdown_worker.set()
        t_sd.join(timeout=5.0)
        t_rec.join(timeout=5.0)

        records = load_scheduler_trace(trace_path)
        events = [r["event"] for r in records]
        assert events.index("scale_down_end") < events.index("ar_recovery_start")
        validate_scheduler_trace(records)

    def test_concurrent_reset_on_failure_clears_aborted_event_when_last_finishes(self):
        """Two concurrent reset_on_failure(recreate_queues=True) calls must not leave _aborted_event set."""
        cg = Connection(
            spec=None,
            name="cg_conc_clear",
            worker_addresses=[WorkerAddress("w", 0), WorkerAddress("w", 1)],
            cur_worker_address=WorkerAddress("w", 0),
            logger=logging.getLogger("test_conc_clear"),
            start_work_queues=True,
        )

        try:
            t1 = threading.Thread(
                target=cg.reset_on_failure,
                kwargs={
                    "drain_timeout": 0.5,
                    "peer_dead": True,
                    "recreate_queues": True,
                },
            )
            t2 = threading.Thread(
                target=cg.reset_on_failure,
                kwargs={
                    "drain_timeout": 0.5,
                    "peer_dead": True,
                    "recreate_queues": True,
                },
            )
            t1.start()
            t2.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)
            assert cg._resetting_count == 0
            assert not cg._aborted_event.is_set()
        finally:
            cg.reset_on_failure(
                drain_timeout=0.5, peer_dead=True, recreate_queues=False
            )

    def test_stale_generation_fence_does_not_poison_recv_and_tears_down_uninit_group(
        self,
    ):
        """StaleGenerationError must not poison _direction_failures['recv'], and fence_sender resets uninit groups."""
        from unittest import mock

        from rlinf.scheduler.channel import StaleGenerationError
        from rlinf.scheduler.channel.channel_worker import ChannelWorker

        src = WorkerAddress("prod", 0)
        cg = Connection(
            spec=None,
            name="cg-ch-uninit",
            worker_addresses=[WorkerAddress("ch", 0), src],
            cur_worker_address=WorkerAddress("ch", 0),
            logger=logging.getLogger("test_stale_no_poison"),
            start_work_queues=True,
        )

        try:
            # 1. Failing a watched recv work with StaleGenerationError must NOT poison _direction_failures["recv"].
            w = AsyncFuncWork(lambda: None)
            cg._watch_work(w, "recv", 0, is_async=True)
            w._fail_done(StaleGenerationError("fenced gen 1"))
            assert cg._direction_failures["recv"] is None
            # Next guarded recv executes normally rather than raising PeerCommunicationError.
            assert (
                cg._run_guarded("recv", lambda _w: "ok", AsyncFuncWork(lambda: None))
                == "ok"
            )

            # 2. fence_sender() and _validate_sender_generation() must abort & reset an
            #    uninitialized (_spec=None) connection referencing src_addr without touching ConnectionManager.
            cw = ChannelWorker.__new__(ChannelWorker)
            cw._group_name = "ch_uninit_fence"
            cw._rank = 0
            cw._generation_fence_lock = threading.Lock()
            cw._min_valid_generation_by_sender = {src: 1}
            cw._inflight_put_recvs = {}
            cw._comm_lock = _TrackedRLock()
            cw._worker_manager = None
            calls: list[str] = []
            uninit_group = mock.Mock()
            uninit_group._name = "cg-ch-prod"
            uninit_group._spec = None
            uninit_group._worker_addresses = [WorkerAddress("ch", 0), src]
            uninit_group.abort_local.side_effect = lambda **_: calls.append(
                "abort_local"
            )
            uninit_group.reset_on_failure.side_effect = lambda **kw: calls.append(
                f"reset(peer_dead={kw.get('peer_dead')})"
            )
            cw._rendezvous = mock.Mock(_name_conn_map={"cg-ch-prod": uninit_group})
            cw._rendezvous.snapshot_local_connections.return_value = [
                ("cg-ch-prod", uninit_group)
            ]
            conn_mgr = mock.Mock()
            with mock.patch(
                "rlinf.scheduler.manager.ConnectionManager.get_proxy",
                return_value=conn_mgr,
            ):
                cw._validate_sender_generation(src, 2)
            assert calls == ["abort_local", "reset(peer_dead=True)"]
            conn_mgr.unregister_connection.assert_not_called()
            conn_mgr.unregister_connection_if_stale.assert_not_called()

            # 2b. When conn._spec ALREADY holds replacement gen 2 while a fenced
            #     gen-1 recv_work was still tracked, _validate_sender_generation must
            #     abort, advance epoch (preserving gen-2 registration), and reset locally.
            gen2_calls: list[str] = []
            gen2_peer = mock.Mock(address=src, generation=2, unique_id="uid-2")
            gen2_group = mock.Mock()
            gen2_group._name = "cg-ch-prod"
            gen2_group._spec = mock.Mock(peers=[gen2_peer])
            gen2_group._worker_addresses = [WorkerAddress("ch", 0), src]
            gen2_group.abort_local.side_effect = lambda **_: gen2_calls.append(
                "abort_local"
            )
            gen2_group.reset_on_failure.side_effect = lambda **kw: gen2_calls.append(
                f"reset(peer_dead={kw.get('peer_dead')})"
            )
            cw._min_valid_generation_by_sender = {src: 1}
            stale_recv = AsyncFuncWork(lambda: None)
            cw._inflight_put_recvs = {src: [(1, stale_recv)]}
            cw._rendezvous = mock.Mock(_name_conn_map={"cg-ch-prod": gen2_group})
            cw._rendezvous.snapshot_local_connections.return_value = [
                ("cg-ch-prod", gen2_group)
            ]
            conn_mgr_2 = mock.Mock()
            conn_mgr_2.advance_connection_epoch.side_effect = lambda _name: (
                gen2_calls.append("advance_epoch")
            )
            with mock.patch(
                "rlinf.scheduler.manager.ConnectionManager.get_proxy",
                return_value=conn_mgr_2,
            ):
                cw._validate_sender_generation(src, 2)
            assert stale_recv.done()
            assert gen2_calls == [
                "abort_local",
                "advance_epoch",
                "reset(peer_dead=True)",
            ]
            conn_mgr_2.unregister_connection.assert_not_called()
            conn_mgr_2.unregister_connection_if_stale.assert_not_called()

            # 2c. Phase A -> Phase B TOCTOU: if an exiting init thread clears
            #     conn._spec = None after Phase A's abort_local, Phase B
            #     must still execute Phase A's stronger unregister / advance_epoch.
            toctou_calls: list[str] = []
            stale_peer = mock.Mock(address=src, generation=1, unique_id="uid-1")
            toctou_group = mock.Mock()
            toctou_group._name = "cg-ch-toctou"
            toctou_group._spec = mock.Mock(peers=[stale_peer])
            toctou_group._worker_addresses = [WorkerAddress("ch", 0), src]

            def _clear_on_abort(**_kw):
                toctou_calls.append("abort_local")
                toctou_group._spec = None

            toctou_group.abort_local.side_effect = _clear_on_abort
            toctou_group.reset_on_failure.side_effect = lambda **kw: (
                toctou_calls.append(f"reset(peer_dead={kw.get('peer_dead')})")
            )
            cw._min_valid_generation_by_sender = {src: 1}
            cw._inflight_put_recvs = {}
            cw._rendezvous = mock.Mock(_name_conn_map={"cg-ch-toctou": toctou_group})
            cw._rendezvous.snapshot_local_connections.return_value = [
                ("cg-ch-toctou", toctou_group)
            ]
            conn_mgr_3 = mock.Mock()
            conn_mgr_3.unregister_connection_if_stale.side_effect = (
                lambda name, addr, uid: toctou_calls.append(f"unregister({uid})")
            )
            with mock.patch(
                "rlinf.scheduler.manager.ConnectionManager.get_proxy",
                return_value=conn_mgr_3,
            ):
                cw.fence_sender(src, 2)
            assert toctou_calls == [
                "abort_local",
                "unregister(uid-1)",
                "reset(peer_dead=True)",
            ]
        finally:
            cg.reset_on_failure(
                drain_timeout=0.5, peer_dead=True, recreate_queues=False
            )

        # 3. AR-6 symmetry: ar_recovery_start overlapping scale_down_start or scale_up_start is rejected.
        with pytest.raises(SpecViolationError, match=r"\[AR-6\]"):
            validate_scheduler_trace(
                [
                    {"event": "scale_down_start", "group_name": "g", "ranks": [0]},
                    {"event": "ar_recovery_start", "group_name": "g", "ranks": [0]},
                ]
            )
        with pytest.raises(SpecViolationError, match=r"\[AR-6\]"):
            validate_scheduler_trace(
                [
                    {"event": "scale_up_start", "group_name": "g", "ranks": [0]},
                    {"event": "ar_recovery_start", "group_name": "g", "ranks": [0]},
                ]
            )

    def test_recovery_replay_second_failure_and_scale_down_validation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Regression tests for fast second failure during replay fan-out and invalid scale_down."""
        trace_path = str(tmp_path / "wg_replay_second_fail.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        from unittest import mock

        from rlinf.scheduler.worker.worker_group import (
            WorkerGroup,
            WorkerGroupFuncResult,
        )

        # Part A (F3): scale_down([0, 99]) must validate before mutating _cancelled_recovery_ranks.
        wg = WorkerGroup(Worker, (), {})
        wg._worker_group_name = "wg_val"
        wg._workers = [WorkerGroup.WorkerRank(mock.Mock(name="actor0"), 0)]
        with pytest.raises(ValueError, match=r"non-existing ranks \[99\]"):
            wg.scale_down([0, 99])
        assert 0 not in wg._cancelled_recovery_ranks

        # Part B (F1): fast second failure while rank 0 is still in _recovering_ranks
        # must wait for recovery wave 1 to finish before scaling down gen2_worker
        # and queuing wave 2, preserving AR-4 and actually removing gen2_worker.
        wg2 = WorkerGroup(Worker, (), {})
        wg2._worker_group_name = "wg_f1"
        wg2._max_restarts = 2
        wg2._max_func_retries = 2
        wg2._failover = False

        gen1_actor = mock.Mock(name="gen1")
        gen2_actor = mock.Mock(name="gen2")
        gen3_actor = mock.Mock(name="gen3")
        wg2._workers = [WorkerGroup.WorkerRank(gen1_actor, 0)]

        # Fake ray.wait / ray.get sequence: gen1 fails -> gen2 fails immediately -> gen3 succeeds.
        ref1 = object()
        ref2 = object()
        ref3 = object()
        ref_outcomes = {
            ref1: RuntimeError("gen1 crashed"),
            ref2: RuntimeError("gen2 crashed during wave-1 fan-out"),
            ref3: "ok-gen3",
        }
        wave1_fanout_entered = threading.Event()
        release_wave1_fanout = threading.Event()
        scale_down_actors: list[object] = []
        relaunch_count = [0]

        def _fake_scale_down_impl(ranks, force=False, clear_auto_recovery=True):
            del force, clear_auto_recovery
            for w in list(wg2._workers):
                if w.rank in ranks:
                    scale_down_actors.append(w.worker)
            wg2._workers = [w for w in wg2._workers if w.rank not in ranks]

        def _fake_recover_failed_workers(ranks):
            with wg2._membership_lock:
                active = set(wg2._active_ranks())
                missing = [r for r in ranks if r not in active]
                if not missing:
                    return list(ranks)
                relaunch_count[0] += 1
                new_actor = gen2_actor if relaunch_count[0] == 1 else gen3_actor
                wg2._workers = [WorkerGroup.WorkerRank(new_actor, 0)]
                return list(ranks)

        wg2._scale_down_impl = _fake_scale_down_impl
        wg2._recover_failed_workers = _fake_recover_failed_workers

        # Add a second inflight dummy result AFTER Call1 is registered so wave 1's
        # replay fan-out delivers ref2 to Call1 FIRST and then pauses inside
        # blocker (keeping rank 0 in _recovering_ranks while Call1's _wait_thread
        # observes ref2's immediate failure).
        blocker_registered = threading.Event()
        ref2_failed_seen = threading.Event()

        class _BlockingSecondCall:
            call_id = "blocker"

            def _begin_recovery_attempt(self, ranks, *, charge_restart=True):
                pass

            def _schedule_replay_on_recovered_ranks(self, ranks):
                if relaunch_count[0] == 1:
                    wave1_fanout_entered.set()
                    release_wave1_fanout.wait(timeout=5.0)

            def _mark_ranks_terminal_if_exhausted(self, ranks):
                pass

            def _still_needs_recovery(self, rank):
                return False

            def _can_attempt_recovery(self, rank):
                return False

            def _mark_ranks_terminal_forced(self, ranks):
                pass

        blocker = _BlockingSecondCall()

        def _fake_ray_wait(refs, num_returns=1, timeout=None):
            if refs[0] is ref1:
                blocker_registered.wait(timeout=5.0)
            return [refs[0]], refs[1:]

        def _fake_ray_get(ref):
            outcome = ref_outcomes[ref]
            if ref is ref2:
                ref2_failed_seen.set()
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        def _fake_schedule_on_ranks(self_res, ranks):
            with wg2._membership_lock:
                cur_actor = wg2._workers[0].worker
            ref = ref2 if cur_actor is gen2_actor else ref3
            self_res._dispatched_workers_by_rank[0] = cur_actor
            return {0: ref}

        with (
            mock.patch("ray.wait", side_effect=_fake_ray_wait),
            mock.patch("ray.get", side_effect=_fake_ray_get),
            mock.patch.object(
                WorkerGroupFuncResult, "_schedule_on_ranks", _fake_schedule_on_ranks
            ),
        ):
            res = WorkerGroupFuncResult(
                worker_group=wg2,
                results={0: ref1},
                func_name="step",
                cls_name="Worker",
                target_ranks=[0],
                args=(),
                kwargs={},
                max_restarts=2,
                max_func_retries=2,
                failover=False,
                dispatched_workers={0: gen1_actor},
            )
            wg2._register_inflight_result(blocker)
            blocker_registered.set()
            assert wave1_fanout_entered.wait(timeout=5.0)
            assert ref2_failed_seen.wait(timeout=5.0)
            # Allow Call1's _wait_thread to reach the _recovering_ranks wait before
            # letting wave 1 exit _recovering_ranks.
            time.sleep(0.1)
            release_wave1_fanout.set()
            assert res.wait() == ["ok-gen3"]

        assert gen1_actor in scale_down_actors
        assert gen2_actor in scale_down_actors
        assert relaunch_count[0] == 2
        spec = SchedulerSpec()
        assert spec.consume_trace_file(trace_path) > 0

    def test_command_manager_supersede_fails_orphaned_requests(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """CommandManager.register_worker superseding an active incarnation fails orphaned pending requests."""
        import asyncio

        trace_path = str(tmp_path / "cmd_supersede.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        from rlinf.scheduler.manager.command_manager import CommandManager
        from rlinf.scheduler.worker.worker import WorkerCMD

        # CommandManager.register_worker superseding an active incarnation must
        # fail orphaned pending requests and clear owned response queues (T2).
        async def _check_cmd_supersede():
            cm = CommandManager()
            addr = WorkerAddress("w_sup", 0)
            peer = WorkerAddress("w_peer", 0)
            await cm.register_worker(addr, "uid-1", generation=1)
            cmd = WorkerCMD(
                id="req-sup-1",
                function_name="update_state",
                args=(),
                kwargs={},
                target_unique_id="uid-1",
                target_generation=1,
            )
            await cm.put_command(addr, cmd)
            # Also register a request owned by addr so supersede cleans its response queue.
            owned_cmd = WorkerCMD(
                id="req-owned-by-sup",
                function_name="noop",
                args=(),
                kwargs={},
            )
            await cm.put_command(peer, owned_cmd, requester_address=addr)
            assert "req-owned-by-sup" in cm._request_owner_map
            popped = await cm.get_command(addr)
            assert popped.id == "req-sup-1"
            # New incarnation registers before unregister_worker(uid-1) ran.
            await cm.register_worker(addr, "uid-2", generation=2)
            assert "req-owned-by-sup" not in cm._request_owner_map
            assert peer not in cm._pending_targets_map
            # Unregistering peer after requester cleanup must satisfy T2 (cmd_cleanup emitted),
            # and a late response for the cleaned-up request must not leak a response queue.
            await cm.unregister_worker(peer)
            from rlinf.scheduler.worker.worker import WorkerCMDResponse

            await cm.put_response(
                "req-owned-by-sup",
                WorkerCMDResponse(
                    id="req-owned-by-sup",
                    worker_address=peer.get_name(),
                    rank=0,
                    function_name="noop",
                    success=True,
                    result=None,
                ),
            )
            assert "req-owned-by-sup" not in cm._response_queue_map
            resp = await asyncio.wait_for(cm.get_response("req-sup-1"), timeout=1.0)
            assert resp.success is False
            assert "superseded" in resp.error
            # Late stale unregister_worker(uid-1, gen=1) is a safe no-op.
            await cm.unregister_worker(addr, unique_id="uid-1", generation=1)
            assert cm._active_unique_ids[addr] == "uid-2"

            # Multi-target command: late put_response from an already-unregistered target
            # must be dropped so multi-target waiters never exit early on duplicate responses.
            w0 = WorkerAddress("mt", 0)
            w1 = WorkerAddress("mt", 1)
            await cm.register_worker(w0, "mt-u0", generation=1)
            await cm.register_worker(w1, "mt-u1", generation=1)
            mt_cmd = WorkerCMD(id="req-mt-1", function_name="update_state")
            await cm.put_command(w0, mt_cmd)
            await cm.put_command(w1, mt_cmd)
            await cm.unregister_worker(w1, unique_id="mt-u1", generation=1)
            # Duplicate late ok response from w1 after unregister_worker already queued failure.
            await cm.put_response(
                "req-mt-1",
                WorkerCMDResponse(
                    id="req-mt-1",
                    worker_address=w1.get_name(),
                    rank=1,
                    function_name="update_state",
                    success=True,
                ),
            )
            await cm.put_response(
                "req-mt-1",
                WorkerCMDResponse(
                    id="req-mt-1",
                    worker_address=w0.get_name(),
                    rank=0,
                    function_name="update_state",
                    success=True,
                ),
            )
            r1 = await asyncio.wait_for(cm.get_response("req-mt-1"), timeout=1.0)
            r2 = await asyncio.wait_for(cm.get_response("req-mt-1"), timeout=1.0)
            assert {r1.worker_address, r2.worker_address} == {
                w0.get_name(),
                w1.get_name(),
            }
            with pytest.raises(asyncio.QueueEmpty):
                await cm.get_response("req-mt-1", nowait=True)

        asyncio.run(_check_cmd_supersede())
        spec = SchedulerSpec()
        assert spec.consume_trace_file(trace_path) > 0

    def test_connection_manager_expected_epoch_and_rendezvous_abort_guard(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """expected_epoch guards advance_connection_epoch and rendezvous abort clears ghost barriers."""
        from unittest import mock

        trace_path = str(tmp_path / "epoch_guard.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        from rlinf.scheduler.connection.rendezvous import ClusterRendezvous
        from rlinf.scheduler.connection.spec import ConnectionOptions, ConnectionSpec
        from rlinf.scheduler.manager.connection_manager import ConnectionManager

        conn_mgr = ConnectionManager()
        pg_name = "cg-epoch-guard"
        conn_mgr.join_connection_barrier(pg_name, 0, "w0:0")
        assert conn_mgr.get_connection_barrier_count(pg_name, 0) == 1
        assert conn_mgr.advance_connection_epoch(pg_name, expected_epoch=0) == 1
        assert conn_mgr.get_connection_barrier_count(pg_name, 0) == 0
        # Stale expected_epoch=0 must NOT bump epoch 1 -> 2.
        assert conn_mgr.advance_connection_epoch(pg_name, expected_epoch=0) == 1
        assert conn_mgr.get_connection_epoch(pg_name) == 1

        # 3. raise_if_rendezvous_should_abort advances barrier_epoch on _aborted_event
        #    and unreachable-peer exit, _reset_transport_for_rendezvous_retry guards epoch
        #    and clears abort latch, and _ensure_initialized emits pg_reset_complete under _state_trace_lock.
        w0_addr = WorkerAddress("w0", 0)
        w1_addr = WorkerAddress("w1", 0)
        worker_mgr = mock.Mock(get_worker_info=mock.Mock(return_value=None))
        rendezvous = ClusterRendezvous(
            cur_worker_address=w0_addr,
            conn_manager=conn_mgr,
            worker_manager=worker_mgr,
            logger=logging.getLogger("test_r8_regressions"),
        )
        cg = Connection(
            spec=None,
            name=pg_name,
            worker_addresses=[w0_addr, w1_addr],
            cur_worker_address=w0_addr,
            rendezvous=rendezvous,
            logger=logging.getLogger("test_r8_regressions"),
            start_work_queues=False,
        )
        cg_spec = ConnectionSpec(
            name=pg_name, master_addr="127.0.0.1", peers=(), epoch=1
        )
        cg._spec = cg_spec

        conn_mgr.join_connection_barrier(pg_name, 1, "w0:0")
        cg._aborted_event.set()
        with pytest.raises(TransportError, match="aborted during rendezvous"):
            rendezvous.raise_if_rendezvous_should_abort(
                cg_spec,
                1,
                [w0_addr, w1_addr],
                cg._clear_local_state,
                abort_event=cg._aborted_event,
            )
        assert conn_mgr.get_connection_epoch(pg_name) == 2
        assert conn_mgr.get_connection_barrier_count(pg_name, 1) == 0

        # Unreachable peer during rendezvous also advances barrier_epoch (clears ghost barrier).
        cg._spec = cg_spec
        conn_mgr.join_connection_barrier(pg_name, 2, "w0:0")
        with pytest.raises(TransportError, match="became unreachable"):
            rendezvous.raise_if_rendezvous_should_abort(
                cg_spec,
                2,
                [w0_addr, w1_addr],
                cg._clear_local_state,
                abort_event=cg._aborted_event,
            )
        assert conn_mgr.get_connection_epoch(pg_name) == 3
        assert conn_mgr.get_connection_barrier_count(pg_name, 2) == 0

        # _reset_transport_for_rendezvous_retry with stale barrier_epoch must NOT bump epoch 3 -> 4
        # and must clear standalone _aborted_event.
        fake_transport = mock.Mock()
        cg._transport = fake_transport
        cg._spec = cg_spec
        cg._aborted_event.set()
        cg._reset_transport_for_rendezvous_retry(
            fake_transport, pg_name, barrier_epoch=2
        )
        assert conn_mgr.get_connection_epoch(pg_name) == 3
        assert not cg._aborted_event.is_set()

        # Standalone abort before _ensure_initialized clears latch and emits balanced pg_reset_complete (T4).
        cg._spec = None
        cg._aborted_event.set()
        with pytest.raises(TransportError, match="aborted before init"):
            cg._ensure_initialized(ConnectionOptions(retry_on_peer_death=False))
        assert not cg._aborted_event.is_set()
        spec = SchedulerSpec()
        assert spec.consume_trace_file(trace_path) > 0

    def test_cancelled_inflight_call_does_not_replay_after_scale_up(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """An in-flight call cancelled by force scale_down fails terminally even after scale_up."""
        from unittest import mock

        trace_path = str(tmp_path / "cancel_no_replay.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        from rlinf.scheduler.worker.worker_group import (
            WorkerGroup,
            WorkerGroupFuncExecutionError,
            WorkerGroupFuncResult,
        )

        wg_c = WorkerGroup(Worker, (), {})
        wg_c._worker_group_name = "wg_cancel_no_replay"
        actor_a = mock.Mock(name="actor_a")
        actor_b = mock.Mock(name="actor_b")
        wg_c._workers = [WorkerGroup.WorkerRank(actor_a, 0)]
        wg_c.sync_worker_state = mock.Mock(return_value=[])
        wg_c._shutdown_worker = mock.Mock()
        release_failure = threading.Event()
        ref_a = object()

        def _wait_a(refs, num_returns=1, timeout=None):
            release_failure.wait(timeout=5.0)
            return [refs[0]], refs[1:]

        with (
            mock.patch("ray.wait", side_effect=_wait_a),
            mock.patch("ray.get", side_effect=RuntimeError("killed by scale_down")),
        ):
            res_c = WorkerGroupFuncResult(
                worker_group=wg_c,
                results={0: ref_a},
                func_name="step",
                cls_name="Worker",
                target_ranks=[0],
                args=(),
                kwargs={},
                max_restarts=2,
                max_func_retries=2,
                failover=False,
                dispatched_workers={0: actor_a},
            )
            wg_c.scale_down([0], force=True)
            # Simulate immediate scale_up reusing rank 0 and clearing _cancelled_recovery_ranks.
            with wg_c._membership_lock:
                with wg_c._recovery_state_lock:
                    wg_c._cancelled_recovery_ranks.discard(0)
                wg_c._workers = [WorkerGroup.WorkerRank(actor_b, 0)]
            release_failure.set()
            with pytest.raises(WorkerGroupFuncExecutionError):
                res_c.wait()
            actor_b.step.remote.assert_not_called()
            assert wg_c._workers == [WorkerGroup.WorkerRank(actor_b, 0)]
        spec = SchedulerSpec()
        assert spec.consume_trace_file(trace_path) > 0

    def test_worker_broadcast_numeric_conn_name_and_recovery_budget_guards(self):
        """Broadcast uses numeric-sorted conn_name and recovery guards prevent unbudgeted or cancelled replay."""
        from unittest import mock

        from rlinf.scheduler.connection.rendezvous import ClusterRendezvous
        from rlinf.scheduler.manager.connection_manager import ConnectionManager
        from rlinf.scheduler.worker.worker_group import WorkerGroup

        # Worker.broadcast with >=11 ranks passes numeric-sorted conn_name to
        # _run_connection_op_with_retry so liveness checks match connect.
        w_bcast = Worker.__new__(Worker)
        w_bcast._worker_address = WorkerAddress("rollout", 2)
        w_bcast._lock = threading.Lock()
        w_bcast._rendezvous = ClusterRendezvous(
            cur_worker_address=w_bcast._worker_address,
            conn_manager=ConnectionManager(),
            worker_manager=WorkerManager(start_liveness_thread=False),
        )
        captured_conn_names: list[str] = []
        w_bcast._run_connection_op_with_retry = (
            lambda worker_addresses,
            operation,
            retry_on_peer_death=False,
            conn_name=None: (captured_conn_names.append(conn_name))
        )
        w_bcast.broadcast(object="x", groups=[("rollout", [10, 2])])
        assert captured_conn_names == ["cg-rollout:2-rollout:10"]

        # 6. CallRecoveryState.mark_ranks_terminal_if_exhausted must NOT mark a
        #    rank terminal while its popped replay ref is actively executing
        #    (neither failed nor waiting), preventing AR-3 violations on success.
        rec_ex = CallRecoveryState([0], max_restarts=1, max_func_retries=1)
        rec_ex.restart_counts[0] = 1
        rec_ex.func_retry_counts[0] = 1
        assert rec_ex.mark_ranks_terminal_if_exhausted([0]) == []
        assert 0 not in rec_ex.terminal_ranks

        # 7. _recover_inflight_ranks must conjoin _still_needs_recovery and
        #    _can_attempt_recovery on the SAME call (an already-resolved sibling
        #    call with unused budget must not trigger an unbudgeted relaunch).
        wg_bud = WorkerGroup(Worker, (), {})
        wg_bud._worker_group_name = "wg_budget_conjoin"
        wg_bud._workers = []
        c_exhausted = mock.Mock()
        c_exhausted.call_id = "c-ex"
        c_exhausted._still_needs_recovery.return_value = True
        c_exhausted._can_attempt_recovery.return_value = False
        c_resolved = mock.Mock()
        c_resolved.call_id = "c-res"
        c_resolved._still_needs_recovery.return_value = False
        c_resolved._can_attempt_recovery.return_value = True
        wg_bud._register_inflight_result(c_exhausted)
        wg_bud._register_inflight_result(c_resolved)
        wg_bud._recover_failed_workers = mock.Mock(return_value=[0])
        assert wg_bud._recover_inflight_ranks([0]) is False
        wg_bud._recover_failed_workers.assert_not_called()
        c_exhausted._mark_ranks_terminal_if_exhausted.assert_called_once_with([0])

        # commit_scheduled_replays drops replay if rank became cancelled/terminal
        # while popped for scheduling (AR-3), both when failed and wait-only.
        rec_term = CallRecoveryState(
            [0], max_restarts=2, max_func_retries=2, initial_dispatched_ranks=[]
        )
        rec_term.restart_counts[0] = 1
        rec_term.failed_ranks.add(0)
        claimed = rec_term.claim_replayable_ranks([0])
        assert claimed == [0]
        rec_term.mark_ranks_terminal_forced([0])
        replayed, newly_terminal = rec_term.commit_scheduled_replays(
            claimed, {0: object()}
        )
        assert replayed == []
        assert newly_terminal == [] or 0 in rec_term.terminal_ranks
        assert rec_term.pending_replay_refs == {}
        assert rec_term.func_retry_counts[0] == 0
        assert 0 in rec_term.terminal_ranks

        rec_wait_only = CallRecoveryState(
            [0], max_restarts=2, max_func_retries=2, initial_dispatched_ranks=[]
        )
        claimed_wait = rec_wait_only.claim_replayable_ranks([0])
        assert claimed_wait == [0]
        rec_wait_only.mark_ranks_terminal_forced([0])
        replayed_w, newly_term_w = rec_wait_only.commit_scheduled_replays(
            claimed_wait, {0: object()}
        )
        assert replayed_w == []
        assert newly_term_w == [0]
        assert rec_wait_only.pending_replay_refs == {}
        assert 0 in rec_wait_only.terminal_ranks

    def test_transport_ready_check_and_broadcast_retryable_error(self):
        """Uncommitted/aborted transports and unregistered accel PGs raise retryable TransportError."""
        from datetime import timedelta
        from unittest import mock

        from rlinf.scheduler.connection.rendezvous import ClusterRendezvous
        from rlinf.scheduler.connection.spec import ConnectionSpec, PeerSpec
        from rlinf.scheduler.hardware import AcceleratorType
        from rlinf.scheduler.manager.connection_manager import ConnectionManager
        from rlinf.scheduler.transport.accel_plane import AccelPlane
        from rlinf.scheduler.transport.transport import Transport

        w0_addr = WorkerAddress("w0", 0)
        w1_addr = WorkerAddress("w1", 0)
        rendezvous = ClusterRendezvous(
            cur_worker_address=w0_addr,
            conn_manager=ConnectionManager(),
            worker_manager=WorkerManager(start_liveness_thread=False),
            logger=logging.getLogger("test_transport_ready"),
        )
        cg = Connection(
            spec=ConnectionSpec(
                name="cg-ready-check", master_addr="127.0.0.1", peers=(), epoch=1
            ),
            name="cg-ready-check",
            worker_addresses=[w0_addr, w1_addr],
            cur_worker_address=w0_addr,
            rendezvous=rendezvous,
            logger=logging.getLogger("test_transport_ready"),
            start_work_queues=False,
        )
        cg._transport = mock.Mock(is_initialized=True, is_aborted=False)
        cg._initialized_epoch = None
        cg._aborted_event.clear()
        assert cg._is_transport_ready_locked() is False
        cg._initialized_epoch = 3
        assert cg._is_transport_ready_locked() is True
        cg._transport.is_aborted = True
        assert cg._is_transport_ready_locked() is False
        cg._transport = None
        with pytest.raises(TransportError, match="not initialized or was reset"):
            cg._get_ready_transport()
        cg._spec = None
        with pytest.raises(TransportError, match="metadata was reset"):
            cg._get_ready_spec()

        destroyed_spec = ConnectionSpec(
            name="cg-destroyed",
            master_addr="127.0.0.1",
            peers=(
                PeerSpec(
                    rank=0,
                    name="w:0",
                    ip="127.0.0.1",
                    accelerator_type=AcceleratorType.NV_GPU,
                ),
                PeerSpec(
                    rank=1,
                    name="w:1",
                    ip="127.0.0.1",
                    accelerator_type=AcceleratorType.NV_GPU,
                ),
            ),
        )
        t_destroyed = Transport(
            rank=0,
            num_channels=1,
            spec=destroyed_spec,
            logger=mock.Mock(),
        )
        t_destroyed._is_initialized = True
        accel_plane = AccelPlane(
            rank=0,
            world_size=2,
            num_channels=1,
            group_name="cg-destroyed",
            accel_type=AcceleratorType.NV_GPU,
            ccl_backend="nccl",
            store=None,
            timeout=timedelta(seconds=5),
            logger=mock.Mock(),
        )
        accel_plane._initialized = True
        accel_plane._collective_groups = [object()]
        t_destroyed._accel_plane = accel_plane
        with (
            mock.patch(
                "torch.distributed._get_process_group_name",
                side_effect=KeyError("unregistered"),
            ),
            pytest.raises(TransportError, match="cg-destroyed"),
        ):
            t_destroyed.broadcast(
                torch.zeros(1), device="cuda", channel_id=0, src=0, async_op=False
            )

    def test_detects_hardened_spec_rejections_tr1_and_http1_violations(self):
        """Negative mutation tests for biconditional rejections, post-shutdown CO-2, TR-1, and HTTP-1."""
        # False worker_update_rejected for live incarnation
        with pytest.raises(SpecViolationError, match=r"\[T1\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "worker_register",
                        "addr": "w:0",
                        "unique_id": "u1",
                        "generation": 1,
                    },
                    {
                        "event": "worker_update_rejected",
                        "addr": "w:0",
                        "unique_id": "u1",
                        "generation": 1,
                    },
                ]
            )
        # False cmd_register_rejected for valid generation
        with pytest.raises(SpecViolationError, match=r"\[GEN-2\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "cmd_register_worker",
                        "addr": "w:0",
                        "unique_id": "u1",
                        "generation": 1,
                    },
                    {
                        "event": "cmd_register_rejected",
                        "addr": "w:0",
                        "unique_id": "u2",
                        "generation": 2,
                    },
                ]
            )
        # False cmd_rejected for live incarnation
        with pytest.raises(SpecViolationError, match=r"\[T2\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "cmd_register_worker",
                        "addr": "w:0",
                        "unique_id": "u1",
                        "generation": 1,
                    },
                    {
                        "event": "cmd_rejected",
                        "addr": "w:0",
                        "req_id": "r1",
                        "target_unique_id": "u1",
                        "target_generation": 1,
                    },
                ]
            )
        # T2 supersede without draining pending command
        with pytest.raises(SpecViolationError, match=r"\[T2\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "cmd_register_worker",
                        "addr": "w:0",
                        "unique_id": "u1",
                        "generation": 1,
                    },
                    {
                        "event": "cmd_enqueued",
                        "addr": "w:0",
                        "req_id": "r-orphan",
                        "target_unique_id": "u1",
                        "target_generation": 1,
                        "no_return": False,
                    },
                    {
                        "event": "cmd_register_worker",
                        "addr": "w:0",
                        "unique_id": "u2",
                        "generation": 2,
                    },
                ]
            )
        # T2/GEN-2 unregistered-slot command enqueue must be rejected by spec
        with pytest.raises(SpecViolationError, match=r"\[T2\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "cmd_enqueued",
                        "addr": "unreg:0",
                        "req_id": "r-unreg",
                        "target_unique_id": "u1",
                        "no_return": True,
                    }
                ]
            )
        with pytest.raises(SpecViolationError, match=r"\[GEN-2\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "cmd_enqueued",
                        "addr": "unreg:0",
                        "req_id": "r-unreg-gen",
                        "target_generation": 1,
                        "no_return": True,
                    }
                ]
            )
        # T3 dead member UID recorded in ConnectionManager & false rejection
        with pytest.raises(SpecViolationError, match=r"\[T3\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "coll_dead_uid_recorded",
                        "dead_addr": "w:0",
                        "dead_unique_id": "u-dead",
                    },
                    {
                        "event": "coll_group_register",
                        "pg_name": "pg-dead",
                        "epoch": 1,
                        "members": [["w:0", "u-dead"]],
                    },
                ]
            )
        with pytest.raises(SpecViolationError, match=r"\[T3\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "coll_group_register_rejected",
                        "pg_name": "pg-live",
                        "dead_unique_id": "u-never-died",
                    }
                ]
            )
        # CH-1 close-exclusivity: ch_close while tracked ch_recovering_ranks is non-empty
        # must fail even if the event's self-reported recovering_ranks is [].
        with pytest.raises(SpecViolationError, match=r"\[CH-1\]"):
            validate_scheduler_trace(
                [
                    {"event": "ch_recovery_start", "channel_name": "ch1", "rank": 0},
                    {
                        "event": "ch_close",
                        "channel_name": "ch1",
                        "recovering_ranks": [],
                    },
                    {
                        "event": "ch_recovery_end",
                        "channel_name": "ch1",
                        "rank": 0,
                        "recovered": False,
                    },
                ]
            )
        # GEN-3 fabricated ch_put_fenced (no preceding ch_sender_fenced) must fail GEN-3
        with pytest.raises(SpecViolationError, match=r"\[GEN-3\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "ch_put_fenced",
                        "channel_name": "dist-ch",
                        "channel_rank": 0,
                        "sender_addr": "s:0",
                        "sender_generation": 1,
                        "min_valid_generation": 2,
                    }
                ]
            )
        # GEN-3 multi-rank channel isolation: rank 0 fence must not falsely flag rank 1
        assert (
            validate_scheduler_trace(
                [
                    {
                        "event": "ch_sender_fenced",
                        "channel_name": "dist-ch",
                        "channel_rank": 0,
                        "sender_addr": "s:0",
                        "min_valid_generation": 2,
                    },
                    {
                        "event": "ch_put_accepted",
                        "channel_name": "dist-ch",
                        "channel_rank": 1,
                        "sender_addr": "s:0",
                        "sender_generation": 1,
                    },
                ]
            )
            == []
        )
        # group_shutdown with dangling recovery / scaling must violate AR-2 / T5
        with pytest.raises(SpecViolationError, match=r"\[AR-2\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "ar_recovery_start",
                        "group_name": "g-leak",
                        "ranks": [0],
                    },
                    {
                        "event": "group_shutdown",
                        "group_name": "g-leak",
                        "pending_recovery_ranks": [],
                    },
                ]
            )
        with pytest.raises(SpecViolationError, match=r"\[T5\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "scale_down_start",
                        "group_name": "g-scale",
                        "ranks": [1],
                    },
                    {
                        "event": "group_shutdown",
                        "group_name": "g-scale",
                        "pending_recovery_ranks": [],
                    },
                ]
            )
        with pytest.raises(SpecViolationError, match=r"\[T3\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "coll_port_set",
                        "pg_name": "pg-unregistered",
                        "epoch": 0,
                        "port": 25001,
                    }
                ]
            )
        with pytest.raises(SpecViolationError, match=r"\[T3\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "coll_group_register",
                        "pg_name": "pg-ok",
                        "epoch": 1,
                        "members": [],
                    },
                    {"event": "coll_port_rejected", "pg_name": "pg-ok", "epoch": 1},
                ]
            )
        # CO-2 post-shutdown init/enqueue and settling un-enqueued work
        with pytest.raises(SpecViolationError, match=r"\[CO-2\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "pg_shutdown_complete",
                        "pid": 1,
                        "worker_addr": "w:0",
                        "pg_name": "pg-sd",
                    },
                    {
                        "event": "pg_init_complete",
                        "pid": 1,
                        "worker_addr": "w:0",
                        "pg_name": "pg-sd",
                        "epoch": 2,
                    },
                ]
            )
        with pytest.raises(SpecViolationError, match=r"\[CO-2\]"):
            validate_scheduler_trace(
                [
                    {
                        "event": "wq_settle",
                        "pid": 1,
                        "worker_addr": "w:0",
                        "pg_name": "pg-u",
                        "direction": "send",
                        "comm_id": 99,
                        "status": "ok",
                    }
                ]
            )
        # TR-1: Transport init after abort
        with pytest.raises(SpecViolationError, match=r"\[TR-1\]"):
            validate_scheduler_trace(
                [
                    {"event": "tr_abort", "transport_id": "t1", "group_name": "g"},
                    {"event": "tr_init", "transport_id": "t1", "group_name": "g"},
                ]
            )
        # HTTP-1: HTTPServer closed with leaked open connection or WebSocket,
        # and assert_shutdown_quiescent(check_all_closed=True) catches leaked clients/transports.
        with pytest.raises(SpecViolationError, match=r"\[HTTP-1\]"):
            validate_scheduler_trace(
                [
                    {"event": "http_conn_open", "server_id": "s1", "conn_id": "c1"},
                    {"event": "http_server_close", "server_id": "s1"},
                ]
            )
        with pytest.raises(SpecViolationError, match=r"\[HTTP-1\]"):
            validate_scheduler_trace(
                [
                    {"event": "http_ws_open", "server_id": "s2", "ws_id": "ws-1"},
                    {"event": "http_server_close", "server_id": "s2"},
                ]
            )
        q_spec = SchedulerSpec()
        q_spec.step({"event": "tr_init", "transport_id": "tr-leak", "group_name": "g"})
        with pytest.raises(SpecViolationError, match="transport"):
            q_spec.assert_shutdown_quiescent(check_all_closed=True)
        q_cli = SchedulerSpec()
        q_cli.step({"event": "http_client_open", "client_id": "cli-leak"})
        with pytest.raises(SpecViolationError, match="HTTPClient"):
            q_cli.assert_shutdown_quiescent(check_all_closed=True)

    def test_shm_buffer_pool_stateful_model(self):
        """Hypothesis RuleBasedStateMachine verifying SHMBufferPool allocator conservation & copy_into."""
        from typing import Any

        from rlinf.scheduler.transport.shm import SHMBufferPool

        class SHMPoolModel(RuleBasedStateMachine):
            def __init__(self):
                super().__init__()
                self.pool = SHMBufferPool.create(size_bytes=8192)
                self.attached = SHMBufferPool.attach(self.pool.name)
                self.live: list[tuple[Any, bytes]] = []

            def _check_conservation(self):
                alloc_bytes = sum(self.pool._allocated.values())
                free_bytes = sum(length for _, length in self.pool._free_blocks)
                assert alloc_bytes + free_bytes == self.pool.size
                # Free blocks must be strictly sorted and coalesced (non-adjacent).
                for i in range(len(self.pool._free_blocks) - 1):
                    s0, l0 = self.pool._free_blocks[i]
                    s1, _ = self.pool._free_blocks[i + 1]
                    assert s0 + l0 < s1

            @rule(nbytes=st.sampled_from([0, 1, 7, 64, 128, 513, 1024, 2048]))
            def alloc_and_verify(self, nbytes: int):
                raw = bytes((i * 31 + len(self.live)) % 251 for i in range(nbytes))
                t = (
                    torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                    if nbytes > 0
                    else torch.empty(0, dtype=torch.uint8)
                )
                try:
                    ref = self.pool.put_tensor(t)
                except MemoryError:
                    self._check_conservation()
                    return
                dst = bytearray(nbytes)
                self.attached.copy_into(ref, memoryview(dst))
                assert bytes(dst) == raw
                self.live.append((ref, raw))
                self._check_conservation()

            @rule(idx=st.integers(0, 15))
            def verify_and_release(self, idx: int):
                if not self.live:
                    return
                pos = idx % len(self.live)
                ref, expected = self.live.pop(pos)
                dst = bytearray(len(expected))
                self.attached.copy_into(ref, memoryview(dst))
                assert bytes(dst) == expected
                self.pool.release(ref)
                # Double-release of a non-empty block must be rejected without corrupting state.
                if ref.nbytes > 0:
                    with pytest.raises(KeyError):
                        self.pool.release(ref)
                self._check_conservation()

            def teardown(self):
                for ref, _ in self.live:
                    self.pool.release(ref)
                self.live.clear()
                self._check_conservation()
                self.attached.close()
                self.pool.close()

        run_state_machine_as_test(
            SHMPoolModel,
            settings=settings(
                max_examples=20,
                stateful_step_count=15,
                deadline=None,
                derandomize=True,
                database=None,
            ),
        )

        # Concurrent copy_into() vs close() must never leak mmap/FD with BufferError.
        for _ in range(10):
            p_conc = SHMBufferPool.create(size_bytes=4096)
            a_conc = SHMBufferPool.attach(p_conc.name)
            payload = torch.arange(1024, dtype=torch.uint8)
            ref = p_conc.put_tensor(payload)
            stop = threading.Event()
            unexpected: list[BaseException] = []

            def _reader(att=a_conc, r=ref, ev=stop, errs=unexpected):
                buf = bytearray(1024)
                mv = memoryview(buf)
                while not ev.is_set():
                    try:
                        att.copy_into(r, mv)
                    except (RuntimeError, ValueError, OSError):
                        break
                    except BaseException as exc:
                        errs.append(exc)
                        break

            t_r = threading.Thread(target=_reader, daemon=True)
            t_r.start()
            time.sleep(0.005)
            a_conc.close()
            stop.set()
            t_r.join(timeout=2.0)
            p_conc.close()
            assert not unexpected, f"Concurrent copy_into/close failed: {unexpected}"

    def test_channel_worker_put_comm_lock_and_settle_exception_lock_order(self):
        """ChannelWorker.put under _comm_lock and concurrent AsyncChannelWork failure cannot deadlock."""
        from concurrent.futures import Future as ConcurrentFuture

        from rlinf.scheduler.connection.async_work import (
            AsyncChannelCommWork,
            AsyncChannelWork,
        )
        from rlinf.scheduler.worker.worker import _TrackedRLock

        # ChannelWorker.put() holding _comm_lock must not deadlock with
        # concurrent on_concerned_worker_death incrementing _pending_death_peers.
        w_deadlock = Worker.__new__(Worker)
        w_deadlock._comm_lock = _TrackedRLock()
        w_deadlock._death_handler_lock = threading.Lock()
        src_addr = WorkerAddress("prod", 0)
        w_deadlock._pending_death_peers = {src_addr: 1}
        w_deadlock._worker_address = WorkerAddress("ch", 0)
        with w_deadlock._comm_lock:
            res_locked = w_deadlock._run_connection_op_with_retry(
                worker_addresses=[w_deadlock._worker_address, src_addr],
                operation=lambda: "no-deadlock",
            )
        assert res_locked == "no-deadlock"

        # 2. CRITICAL-2: AsyncChannelWork._settle_exception racing
        #    AsyncChannelCommWork._store_channel_data must never AB-BA deadlock.
        peer = ("abba_ch", 0)
        AsyncChannelCommWork.clear_peer_failure(peer)
        for trial_idx in range(30):
            rpc_fut: ConcurrentFuture = ConcurrentFuture()

            class _Ref:
                def future(self):
                    return rpc_fut

            class _FakeActor:
                class _M:
                    def remote(self, *a, **kw):
                        return _Ref()

                get_op = _M()

            req_work = AsyncChannelWork(
                channel_name="abba_ch",
                channel_key=f"k{trial_idx}",
                channel_actor=_FakeActor(),
                method="get_op",
                ordered=True,
            )
            comm_work = AsyncFuncWork(lambda: ("payload", trial_idx))
            ch_comm = AsyncChannelCommWork(
                comm_work,
                trial_idx,
                None,
                peer=peer,
                request_work=req_work,
            )
            barrier = threading.Barrier(2)

            def _t_fail():
                barrier.wait()
                rpc_fut.set_exception(RuntimeError("actor died"))

            def _t_data():
                barrier.wait()
                comm_work(None)

            t1 = threading.Thread(target=_t_fail)
            t2 = threading.Thread(target=_t_data)
            t1.start()
            t2.start()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)
            assert not t1.is_alive() and not t2.is_alive(), "AB-BA deadlock detected!"
            try:
                ch_comm.wait()
            except RuntimeError:
                pass
            AsyncChannelCommWork.clear_peer_failure(peer)

    def test_channel_abort_send_delegates_and_close_races_reset(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Channel put-error abort delegates canonically and Connection.close serializes with reset."""
        from unittest import mock

        from rlinf.scheduler.channel import Channel
        from rlinf.scheduler.connection.rendezvous import ClusterRendezvous
        from rlinf.scheduler.manager.connection_manager import ConnectionManager

        trace_path = str(tmp_path / "close_race.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        w_abort = Worker.__new__(Worker)
        w_abort._worker_address = WorkerAddress("prod", 10)
        ch_addr = WorkerAddress("prod", 2)
        canonical_name = ClusterRendezvous.default_name(
            sorted([w_abort._worker_address, ch_addr])
        )
        assert canonical_name == "cg-prod:2-prod:10"
        fake_conn = mock.Mock()
        rv_abort = ClusterRendezvous(
            cur_worker_address=w_abort._worker_address,
            conn_manager=ConnectionManager(),
            worker_manager=WorkerManager(start_liveness_thread=False),
        )
        rv_abort._name_conn_map = {canonical_name: fake_conn}
        w_abort._rendezvous = rv_abort

        ch_obj = object.__new__(Channel)
        ch_obj._channel_name = "prod"
        ch_obj._current_worker = w_abort
        send_w = AsyncFuncWork(lambda: None)
        put_w = AsyncFuncWork(lambda: (_ for _ in ()).throw(RuntimeError("fenced")))
        ch_obj._abort_send_on_put_error(put_w, [send_w], target_rank=2)
        put_w(None)
        assert send_w.done()
        fake_conn.abort_local.assert_called_once()

        # 4. CRITICAL-4: Connection.close() racing reset_on_failure(recreate=True)
        #    serializes under _reset_lock and satisfies CO-2.
        cg_race = Connection(
            spec=None,
            name="cg_close_race",
            worker_addresses=[WorkerAddress("w", 0), WorkerAddress("w", 1)],
            cur_worker_address=WorkerAddress("w", 0),
            logger=logging.getLogger("test_close_race"),
            start_work_queues=True,
        )
        race_works = []
        for cid in range(4):
            w = AsyncFuncWork(
                lambda: (_ for _ in ()).throw(TransportError("transient")),
                should_retry=True,
                retry_exception=TransportError,
                retry_time=0.005,
            )
            cg_race._watch_work(w, "send", cid, is_async=True)
            cg_race._enqueue_async_work("_send_work_queues", "send", w, cid, None)
            race_works.append(w)
        tr = threading.Thread(
            target=cg_race.reset_on_failure,
            kwargs={"drain_timeout": 0.2, "peer_dead": True, "recreate_queues": True},
        )
        tc = threading.Thread(
            target=cg_race.close, kwargs={"peer_dead": True, "drain_timeout": 0.2}
        )
        tr.start()
        tc.start()
        tr.join(timeout=5.0)
        tc.join(timeout=5.0)
        assert cg_race._closed is True and cg_race._shut_down is True
        assert all(w.done() for w in race_works)
        spec_race = SchedulerSpec()
        assert spec_race.consume_trace_file(trace_path) > 0

    def test_broadcast_subconn_naming_and_retire_epoch_advance(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Broadcast sub-connections use dedicated names and retiring an aborted transport advances epoch."""
        from unittest import mock

        from rlinf.scheduler.connection.rendezvous import ClusterRendezvous
        from rlinf.scheduler.connection.spec import ConnectionSpec, PeerSpec
        from rlinf.scheduler.manager.connection_manager import ConnectionManager

        trace_path = str(tmp_path / "subconn_retire.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        a0, a1, a2 = (
            WorkerAddress("bc", 0),
            WorkerAddress("bc", 1),
            WorkerAddress("bc", 2),
        )
        created_sub_calls: list[tuple[list[WorkerAddress], str | None, bool]] = []

        def _fake_factory(addrs, *, name=None, start_work_queues=True):
            created_sub_calls.append((list(addrs), name, start_work_queues))
            return Connection(
                spec=None,
                name=name or "sub",
                worker_addresses=addrs,
                cur_worker_address=a0,
                start_work_queues=start_work_queues,
            )

        bc_conn = Connection(
            spec=ConnectionSpec(
                name="cg-bc:0-bc:1-bc:2",
                master_addr="127.0.0.1",
                peers=(
                    PeerSpec(rank=0, name="bc:0", ip="127.0.0.1", address=a0),
                    PeerSpec(rank=1, name="bc:1", ip="127.0.0.1", address=a1),
                    PeerSpec(rank=2, name="bc:2", ip="127.0.0.1", address=a2),
                ),
            ),
            name="cg-bc:0-bc:1-bc:2",
            worker_addresses=[a0, a1, a2],
            cur_worker_address=a0,
            sub_connection_factory=_fake_factory,
            start_work_queues=False,
        )
        sub = bc_conn._get_or_create_sub_connection(0, 1)
        assert created_sub_calls == [
            ([a0, a1], "bcast-sub-cg-bc:0-bc:1-bc:2-0-1", False)
        ]
        assert sub.name != ClusterRendezvous.default_name([a0, a1])
        bc_conn.close()

        # 6. MAJOR-1: _ensure_initialized advances ConnectionManager epoch when
        #    retiring a committed aborted transport (prevents T4 same-epoch rebuild).
        cm_ep = ConnectionManager()
        rv_ep = ClusterRendezvous(
            cur_worker_address=a0,
            conn_manager=cm_ep,
            worker_manager=WorkerManager(start_liveness_thread=False),
            logger=logging.getLogger("test_ep_adv"),
        )
        spec_ep = ConnectionSpec(
            name="cg-ep-adv",
            master_addr="127.0.0.1",
            peers=(
                PeerSpec(rank=0, name="bc:0", ip="127.0.0.1", address=a0),
                PeerSpec(rank=1, name="bc:1", ip="127.0.0.1", address=a1),
            ),
            epoch=0,
        )
        cg_ep = Connection(
            spec=spec_ep,
            name="cg-ep-adv",
            worker_addresses=[a0, a1],
            cur_worker_address=a0,
            rendezvous=rv_ep,
            start_work_queues=False,
        )
        cg_ep._initialized_epoch = 0
        cg_ep.abort_local("local transient fault")
        with mock.patch.object(
            rv_ep, "resolve_spec", side_effect=RuntimeError("stop-after-retire")
        ):
            with pytest.raises(RuntimeError, match="stop-after-retire"):
                cg_ep._ensure_initialized()
        assert cm_ep.get_connection_epoch("cg-ep-adv") == 1
        cg_ep.close()
        spec_retire = SchedulerSpec()
        assert spec_retire.consume_trace_file(trace_path) > 0

    def test_check_connection_liveness_epoch_fenced_abort(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """check_connection_liveness executes epoch-fenced abort_local without touching rebuilt epochs."""
        from unittest import mock

        from rlinf.scheduler.connection.rendezvous import ClusterRendezvous
        from rlinf.scheduler.connection.spec import ConnectionSpec, PeerSpec
        from rlinf.scheduler.manager.connection_manager import ConnectionManager
        from rlinf.scheduler.worker.worker import _TrackedRLock

        trace_path = str(tmp_path / "liveness_abort.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        a0 = WorkerAddress("bc", 0)
        b0 = WorkerAddress("b", 0)
        cm_live = ConnectionManager()
        spec_live = cm_live.register_connection(
            ConnectionSpec(
                name="cg-live-real",
                peers=(
                    PeerSpec(
                        rank=0, name="a:0", ip="127.0.0.1", address=a0, unique_id="u-a0"
                    ),
                    PeerSpec(
                        rank=1, name="b:0", ip="127.0.0.1", address=b0, unique_id="u-b0"
                    ),
                ),
                master_addr="127.0.0.1",
            )
        )
        assert spec_live is not None
        rv_live = ClusterRendezvous(
            cur_worker_address=a0,
            conn_manager=cm_live,
            worker_manager=WorkerManager(start_liveness_thread=False),
            logger=logging.getLogger("test_live_rv"),
        )
        conn_live = Connection(
            spec=spec_live,
            rank=0,
            name="cg-live-real",
            rendezvous=rv_live,
            worker_addresses=[a0, b0],
            cur_worker_address=a0,
            start_work_queues=True,
        )
        conn_live._initialized_epoch = spec_live.epoch
        rv_live._name_conn_map = {"cg-live-real": conn_live}

        # Stale expected_epoch must be a no-op (no pg_oob_abort emitted, not aborted).
        assert (
            conn_live.abort_local("stale-epoch", expected_epoch=spec_live.epoch + 99)
            is False
        )
        assert not conn_live._aborted_event.is_set()

        # Advance epoch in ConnectionManager so liveness check must abort_local before _comm_lock.
        cm_live.advance_connection_epoch("cg-live-real")
        w_live = Worker.__new__(Worker)
        w_live._comm_lock = _TrackedRLock()
        w_live._self_dispatch_lock = threading.Lock()
        w_live._self_dispatched_groups = set()
        w_live._worker_address = a0
        w_live._rendezvous = rv_live
        w_live._worker_manager = mock.Mock()
        w_live._worker_manager.get_worker_info.return_value = mock.Mock(
            alive=True, actor_name="", unique_id="u-b0"
        )
        with w_live._comm_lock:
            t_live = threading.Thread(
                target=w_live.check_connection_liveness, args=("cg-live-real",)
            )
            t_live.start()
            assert conn_live._aborted_event.wait(timeout=2.0), (
                "check_connection_liveness blocked on _comm_lock before Phase A abort!"
            )
        t_live.join(timeout=3.0)
        assert not t_live.is_alive()
        assert conn_live._initialized_epoch is None
        conn_live.close(peer_dead=True)
        spec_live_rv = SchedulerSpec()
        assert spec_live_rv.consume_trace_file(trace_path) > 0

    def test_transport_init_rejects_pre_mid_abort_and_double_init(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Transport.init rejects pre-init abort, concurrent mid-init abort, and double init."""
        from datetime import timedelta

        import torch.distributed as dist

        from rlinf.scheduler.connection.spec import ConnectionSpec, PeerSpec
        from rlinf.scheduler.transport.transport import Transport

        trace_path = str(tmp_path / "transport_init.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        a0, a1 = WorkerAddress("bc", 0), WorkerAddress("bc", 1)
        spec_ep = ConnectionSpec(
            name="cg-ep-adv",
            master_addr="127.0.0.1",
            peers=(
                PeerSpec(rank=0, name="bc:0", ip="127.0.0.1", address=a0),
                PeerSpec(rank=1, name="bc:1", ip="127.0.0.1", address=a1),
            ),
            epoch=0,
        )
        tr_ab = Transport(rank=0, num_channels=1, spec=spec_ep)
        tr_ab.abort("pre-init abort")
        with pytest.raises(TransportError, match="aborted"):
            tr_ab.init(
                store=dist.HashStore(),
                timeout=timedelta(seconds=5),
                handshake_timeout=timedelta(seconds=2),
            )
        assert tr_ab.is_initialized is False
        tr_ab.shutdown(peer_dead=True)

        tr_mid = Transport(rank=0, num_channels=1, spec=spec_ep)
        mid_errs: list[BaseException] = []

        def _init_mid():
            try:
                tr_mid.init(
                    store=dist.HashStore(),
                    timeout=timedelta(seconds=10),
                    handshake_timeout=timedelta(seconds=10),
                )
            except BaseException as exc:
                mid_errs.append(exc)

        t_mid = threading.Thread(target=_init_mid, daemon=True)
        t_mid.start()
        time.sleep(0.08)
        tr_mid.abort("mid-init abort")
        t_mid.join(timeout=3.0)
        assert not t_mid.is_alive(), "Transport.init hung past mid-init abort!"
        assert len(mid_errs) == 1
        assert tr_mid.is_initialized is False
        tr_mid.shutdown(peer_dead=True)

        # Double-init rejection on a live 1-rank Transport
        spec_1r = ConnectionSpec(
            name="cg-1r-tr",
            peers=(PeerSpec(rank=0, name="a:0", ip="127.0.0.1", address=a0),),
            master_addr="127.0.0.1",
        )
        tr_once = Transport(rank=0, num_channels=1, spec=spec_1r)
        tr_once.init(
            store=dist.HashStore(),
            timeout=timedelta(seconds=5),
            handshake_timeout=timedelta(seconds=2),
        )
        with pytest.raises(TransportError, match="already been initialized"):
            tr_once.init(
                store=dist.HashStore(),
                timeout=timedelta(seconds=5),
                handshake_timeout=timedelta(seconds=2),
            )
        tr_once.shutdown()
        spec_tr = SchedulerSpec()
        assert spec_tr.consume_trace_file(trace_path) > 0

    def test_detached_queue_fifo_gate_and_sync_waiter_ordering(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Detached-queue timeout fails wedged work and preserves FIFO ordering for sync callers."""
        trace_path = str(tmp_path / "detached_fifo.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        a0 = WorkerAddress("bc", 0)
        cg_fifo = Connection(
            spec=None,
            name="cg-detached-fifo",
            cur_worker_address=a0,
            start_work_queues=True,
        )
        exec_order: list[int] = []
        w0_started = threading.Event()
        w0_release = threading.Event()
        w0_replayed = threading.Event()
        w0_attempts = {"n": 0}

        def _op0():
            w0_attempts["n"] += 1
            if w0_attempts["n"] == 1:
                w0_started.set()
                w0_release.wait(timeout=3.0)
                raise TransportError("transient-0")
            exec_order.append(0)
            w0_replayed.set()
            return 0

        work0 = AsyncFuncWork(
            _op0, should_retry=True, retry_exception=TransportError, retry_time=0.005
        )
        cg_fifo._watch_work(work0, "send", 0, is_async=True)
        cg_fifo._enqueue_async_work("_send_work_queues", "send", work0, 0, None)
        assert w0_started.wait(timeout=2.0)

        # Reset times out while work0 is still running on old queue -> fails work0
        # immediately so replacement queues and sync callers proceed without wedging.
        cg_fifo.reset_on_failure(
            drain_timeout=0.02, peer_dead=True, recreate_queues=True
        )
        with pytest.raises(TransportError, match="timed out"):
            work0.wait()

        # Enqueue work1 AFTER reset while old wedged thread is still blocked.
        work1_gate = threading.Event()
        work1_started = threading.Event()
        work1 = AsyncFuncWork(
            lambda: (
                work1_started.set(),
                work1_gate.wait(timeout=3.0),
                exec_order.append(1),
                1,
            )[3]
        )
        cg_fifo._watch_work(work1, "send", 1, is_async=True)
        cg_fifo._enqueue_async_work("_send_work_queues", "send", work1, 1, None)
        assert work1_started.wait(timeout=2.0)

        # Sync caller must wait behind work1 on the replacement queue.
        sync_ready = threading.Event()

        def _sync_waiter():
            cg_fifo._wait_for_sync_queue_idle("_send_work_queues", "send", 2)
            exec_order.append(2)
            sync_ready.set()

        t_sync = threading.Thread(target=_sync_waiter, daemon=True)
        t_sync.start()
        time.sleep(0.05)
        assert not sync_ready.is_set(), "Sync caller overtook active work1"

        work1_gate.set()
        assert work1.wait() == 1
        assert sync_ready.wait(timeout=3.0)
        assert exec_order == [1, 2], f"FIFO violated on replacement queue: {exec_order}"
        w0_release.set()
        cg_fifo.close(peer_dead=True)
        spec_fifo = SchedulerSpec()
        assert spec_fifo.consume_trace_file(trace_path) > 0

    def test_connection_manager_dead_uid_fencing_and_port_preservation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """ConnectionManager fences dead-UID registration and preserves live master_port on re-register."""
        from rlinf.scheduler.connection.spec import ConnectionSpec, PeerSpec
        from rlinf.scheduler.manager.connection_manager import ConnectionManager

        trace_path = str(tmp_path / "dead_uid_fence.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        a0 = WorkerAddress("bc", 0)
        b0 = WorkerAddress("b", 0)
        cm_dead = ConnectionManager()
        cm_dead.unregister_connections_for_dead_worker(b0, dead_unique_id="u-gone")
        rejected = cm_dead.register_connection(
            ConnectionSpec(
                name="cg-dead-toctou",
                peers=(
                    PeerSpec(
                        rank=0, name="a:0", ip="127.0.0.1", address=a0, unique_id="u-a"
                    ),
                    PeerSpec(
                        rank=1,
                        name="b:0",
                        ip="127.0.0.1",
                        address=b0,
                        unique_id="u-gone",
                    ),
                ),
                master_addr="127.0.0.1",
            )
        )
        assert rejected is None
        assert cm_dead.get_connection("cg-dead-toctou") is None

        # Direct unregister_connection_if_stale records dead UID and emits coll_dead_uid_recorded;
        # a subsequent fresh replacement spec+port is NOT disrupted by a delayed stale register!
        live_spec = cm_dead.register_connection(
            ConnectionSpec(
                name="cg-live-keep",
                peers=(
                    PeerSpec(
                        rank=0, name="a:0", ip="127.0.0.1", address=a0, unique_id="u-a"
                    ),
                    PeerSpec(
                        rank=1,
                        name="b:0",
                        ip="127.0.0.1",
                        address=b0,
                        unique_id="u-b-old",
                    ),
                ),
                master_addr="127.0.0.1",
            )
        )
        assert live_spec is not None
        assert (
            cm_dead.unregister_connection_if_stale("cg-live-keep", b0, "u-b-old")
            is True
        )
        fresh_spec = cm_dead.register_connection(
            ConnectionSpec(
                name="cg-live-keep",
                peers=(
                    PeerSpec(
                        rank=0, name="a:0", ip="127.0.0.1", address=a0, unique_id="u-a"
                    ),
                    PeerSpec(
                        rank=1,
                        name="b:0",
                        ip="127.0.0.1",
                        address=b0,
                        unique_id="u-b-new",
                    ),
                ),
                master_addr="127.0.0.1",
            )
        )
        assert fresh_spec is not None
        fresh_epoch = fresh_spec.epoch
        cm_dead.set_master_port("cg-live-keep", 32123, epoch=fresh_epoch)
        stale_again = cm_dead.register_connection(
            ConnectionSpec(
                name="cg-live-keep",
                peers=(
                    PeerSpec(
                        rank=0, name="a:0", ip="127.0.0.1", address=a0, unique_id="u-a"
                    ),
                    PeerSpec(
                        rank=1,
                        name="b:0",
                        ip="127.0.0.1",
                        address=b0,
                        unique_id="u-b-old",
                    ),
                ),
                master_addr="127.0.0.1",
            )
        )
        assert stale_again is None
        assert cm_dead.get_connection_epoch("cg-live-keep") == fresh_epoch
        assert (
            cm_dead.get_master_port("cg-live-keep", expected_epoch=fresh_epoch) == 32123
        )
        # Same-configuration re-registration with master_port=None must preserve the live port (R4-FV-M4).
        same_again = cm_dead.register_connection(
            ConnectionSpec(
                name="cg-live-keep",
                peers=fresh_spec.peers,
                master_addr="127.0.0.1",
            )
        )
        assert same_again is not None and same_again.epoch == fresh_epoch
        assert (
            cm_dead.get_master_port("cg-live-keep", expected_epoch=fresh_epoch) == 32123
        )
        spec_dead = SchedulerSpec()
        assert spec_dead.consume_trace_file(trace_path) > 0

    def test_channel_worker_put_propagates_transport_error(self):
        """ChannelWorker.put propagates TransportError instead of silently dropping the item."""
        from rlinf.scheduler.channel.channel_worker import ChannelWorker
        from rlinf.scheduler.channel.hooks import resolve_collector
        from rlinf.scheduler.worker.worker import _TrackedRLock

        src_addr = WorkerAddress("prod", 0)
        cw_err = ChannelWorker.__new__(ChannelWorker)
        cw_err._group_name = "ch_err"
        cw_err._rank = 0
        cw_err._generation_fence_lock = threading.Lock()
        cw_err._min_valid_generation_by_sender = {}
        cw_err._inflight_put_recvs = {}
        cw_err._comm_lock = _TrackedRLock()
        cw_err._death_handler_lock = threading.Lock()
        cw_err._pending_death_peers = {}
        cw_err._worker_manager = None
        cw_err._rendezvous = None
        cw_err._collector = resolve_collector(None)
        cw_err._deals = False
        cw_err._queue_map = {}
        cw_err._consumer_queues = {}
        cw_err._logger = logging.getLogger("test_ch_err")
        cw_err._stacklevel = 2
        fail_work = AsyncFuncWork(
            lambda: (_ for _ in ()).throw(TransportError("link dropped"))
        )
        fail_work(None)
        cw_err.recv = lambda *_a, **_kw: fail_work
        with pytest.raises(TransportError, match="link dropped"):
            asyncio.run(cw_err.put(src_addr, nowait=False, src_generation=1))

    def test_http_transport_negotiation_rpc_error_and_active_ws_close(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """HTTPClient auto negotiation, 4-transport RPCError, stalled close, and active WS close."""
        from rlinf.scheduler.connection.http import HTTPClient, HTTPServer, RPCError

        trace_path = str(tmp_path / "http_negotiation.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        async def _check_http_lifecycle() -> None:
            # Unreachable port in auto mode must raise TransportError without latching http-json.
            bad_client = HTTPClient(
                "http://127.0.0.1:1", transport="auto", timeout_s=1.0
            )
            try:
                with pytest.raises(TransportError):
                    await bad_client.post("/echo", {"x": 1})
                assert bad_client.transport is None
            finally:
                await bad_client.close()

            srv = HTTPServer(host="127.0.0.1", port=0)
            srv.post("/echo", lambda p: asyncio.sleep(0, result=p))

            async def _custom_ws_echo(stream) -> None:
                while True:
                    try:
                        msg = await stream.recv()
                    except EOFError:
                        break
                    await stream.send(msg)

            srv.websocket("/custom_ws", _custom_ws_echo)

            async def _not_found(_p):
                raise RPCError(404, "missing-item")

            srv.post("/missing", _not_found)

            slow_entered = asyncio.Event()
            slow_release = asyncio.Event()

            async def _slow(_p):
                slow_entered.set()
                await slow_release.wait()
                return {"done": True}

            srv.post("/slow", _slow)
            url = await srv.start()
            try:
                # Transport-agnostic RPCError across all 4 transports (R2-M6).
                for mode in ("connection", "ws-stream", "http-frame", "http-json"):
                    cli = HTTPClient(url, transport=mode)
                    try:
                        assert await cli.post("/echo", {"v": 42}) == {"v": 42}
                        with pytest.raises(RPCError) as exc_info:
                            await cli.post("/missing", {})
                        assert exc_info.value.status == 404
                        assert "missing-item" in exc_info.value.message
                    finally:
                        await cli.close()

                # HTTPClient.close() wakes in-flight conn.recv() promptly (R2-M4).
                cli_stall = HTTPClient(url, transport="connection", timeout_s=30.0)
                assert await cli_stall.post("/echo", {"ok": 1}) == {"ok": 1}
                slow_task = asyncio.create_task(cli_stall.post("/slow", {}))
                await asyncio.wait_for(slow_entered.wait(), timeout=2.0)
                t0 = time.monotonic()
                await asyncio.wait_for(cli_stall.close(), timeout=3.0)
                assert time.monotonic() - t0 < 3.0
                slow_release.set()
                with pytest.raises(Exception):
                    await slow_task
                # Round 3/5 FV-M3 & R5-M2: Closing HTTPServer while BOTH a ws-stream client
                # AND a custom websocket() stream are active closes promptly (HTTP-1).
                cli_ws_active = HTTPClient(url, transport="ws-stream")
                assert await cli_ws_active.post("/echo", {"ws": 1}) == {"ws": 1}
                custom_ws = await cli_ws_active.websocket("/custom_ws")
                await custom_ws.send({"ping": 1})
                assert await custom_ws.recv() == {"ping": 1}
                await asyncio.wait_for(srv.close(), timeout=3.0)
                await custom_ws.close()
                await cli_ws_active.close()
            finally:
                await srv.close()
            assert len(srv._connections) == 0
            assert len(srv._connection_tasks) == 0
            assert len(srv._ws_connections) == 0

            # Round 5 R5-M1: close_sync() on the owning running loop with active ws-stream
            # must preserve _ws_connections and finish promptly via deduplicated _close_task.
            srv_same_loop = HTTPServer(host="127.0.0.1", port=0)
            srv_same_loop.post("/echo", lambda p: asyncio.sleep(0, result=p))
            url_sl = await srv_same_loop.start()
            cli_sl = HTTPClient(url_sl, transport="ws-stream")
            assert await cli_sl.post("/echo", {"ok": 2}) == {"ok": 2}
            srv_same_loop.close_sync()
            await asyncio.wait_for(srv_same_loop.close(), timeout=3.0)
            await cli_sl.close()
            assert srv_same_loop._closed is True
            assert len(srv_same_loop._ws_connections) == 0

        asyncio.run(_check_http_lifecycle())
        spec_http = SchedulerSpec()
        assert spec_http.consume_trace_file(trace_path) > 0
        spec_http.assert_shutdown_quiescent(check_all_closed=True)

    def test_http_close_cancellation_shield_and_start_close_race(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Cancelling a close waiter does not cancel teardown and start/close races leave no open socket."""
        from rlinf.scheduler.connection.http import HTTPClient, HTTPServer

        trace_path = str(tmp_path / "http_shield_race.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        async def _check_shield_and_race() -> None:
            close_entered = asyncio.Event()
            close_release = asyncio.Event()
            on_close_count = [0]

            async def _gated_on_close() -> None:
                on_close_count[0] += 1
                close_entered.set()
                await close_release.wait()

            srv_shield = HTTPServer(host="127.0.0.1", port=0)
            srv_shield._set_lifecycle_hooks(on_close=_gated_on_close)
            srv_shield.post("/echo", lambda p: asyncio.sleep(0, result=p))
            url_shield = await srv_shield.start()
            shield_port = srv_shield.port
            assert shield_port is not None
            cli_shield = HTTPClient(url_shield, transport="http-frame")
            assert await cli_shield.post("/echo", {"ok": 3}) == {"ok": 3}

            close_caller = asyncio.create_task(srv_shield.close())
            await asyncio.wait_for(close_entered.wait(), timeout=2.0)
            close_caller.cancel()
            with pytest.raises(asyncio.CancelledError):
                await close_caller
            assert srv_shield._close_task is not None
            assert not srv_shield._close_task.cancelled()
            close_release.set()
            await asyncio.wait_for(srv_shield.close(), timeout=3.0)
            assert on_close_count[0] == 1
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                assert probe.connect_ex(("127.0.0.1", shield_port)) != 0

            # Cancel one caller awaiting HTTPClient.close() while teardown is in flight.
            cli_close_caller = asyncio.create_task(cli_shield.close())
            cli_close_caller.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await cli_close_caller
            await asyncio.wait_for(cli_shield.close(), timeout=3.0)
            assert cli_shield._handles.session is None

            # Round 6 R6-M2: HTTPServer.start() racing with close() must raise
            # RuntimeError and leave no listening socket behind.
            start_entered = asyncio.Event()
            start_release = asyncio.Event()
            race_port_box: list[int] = []
            race_on_close_count = [0]

            async def _gated_on_start(bound_url: str) -> None:
                race_port_box.append(int(bound_url.rsplit(":", 1)[1]))
                start_entered.set()
                await start_release.wait()

            srv_race = HTTPServer(host="127.0.0.1", port=0)
            srv_race._set_lifecycle_hooks(
                on_start=_gated_on_start,
                on_close=lambda: race_on_close_count.__setitem__(
                    0, race_on_close_count[0] + 1
                ),
            )
            start_task = asyncio.create_task(srv_race.start())
            await asyncio.wait_for(start_entered.wait(), timeout=2.0)
            await asyncio.wait_for(srv_race.close(), timeout=3.0)
            start_release.set()
            with pytest.raises(RuntimeError, match="closed during start"):
                await start_task
            assert len(race_port_box) == 1
            assert race_on_close_count[0] == 1
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                assert probe.connect_ex(("127.0.0.1", race_port_box[0])) != 0

        asyncio.run(_check_shield_and_race())
        spec_shield = SchedulerSpec()
        assert spec_shield.consume_trace_file(trace_path) > 0
        spec_shield.assert_shutdown_quiescent(check_all_closed=True)

    def test_http_cross_loop_and_stopped_loop_teardown_quiescence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Cross-loop and stopped-loop HTTPServer/HTTPClient teardown closes sockets and satisfies HTTP-1."""
        from rlinf.scheduler.connection.http import HTTPClient, HTTPServer

        trace_path = str(tmp_path / "http_cross_loop.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        # Cross-loop close_sync() on HTTPServer and HTTPClient running on background loop.
        bg_loop = asyncio.new_event_loop()
        bg_ready = threading.Event()

        def _run_bg():
            asyncio.set_event_loop(bg_loop)
            bg_ready.set()
            bg_loop.run_forever()

        bg_thread = threading.Thread(target=_run_bg, daemon=True)
        bg_thread.start()
        bg_ready.wait()
        try:
            srv_bg = HTTPServer(host="127.0.0.1", port=0)
            srv_bg.post("/ping", lambda p: asyncio.sleep(0, result=p))
            bg_url = asyncio.run_coroutine_threadsafe(srv_bg.start(), bg_loop).result(
                timeout=5.0
            )
            cli_bg = HTTPClient(bg_url, transport="connection")
            assert asyncio.run_coroutine_threadsafe(
                cli_bg.post("/ping", {"ok": True}), bg_loop
            ).result(timeout=5.0) == {"ok": True}
            cli_bg.sync().close()
            srv_bg.close_sync()
            assert srv_bg._closed is True
            assert len(srv_bg._connections) == 0
        finally:
            bg_loop.call_soon_threadsafe(bg_loop.stop)
            bg_thread.join(timeout=3.0)
            bg_loop.close()

        # Round 6 R6-M3 & R6-M4: close_sync() on a stopped-but-open loop must run full
        # async teardown on that loop so sockets, ClientSession, and on_close finish cleanly.
        loop_open = asyncio.new_event_loop()
        open_on_close_count = [0]
        try:
            srv_open = HTTPServer(host="127.0.0.1", port=0)
            srv_open._set_lifecycle_hooks(
                on_close=lambda: open_on_close_count.__setitem__(
                    0, open_on_close_count[0] + 1
                )
            )
            srv_open.post("/ping", lambda p: asyncio.sleep(0, result=p))
            url_open = loop_open.run_until_complete(srv_open.start())
            open_port = srv_open.port
            assert open_port is not None
            cli_open = HTTPClient(url_open, transport="http-frame")
            assert loop_open.run_until_complete(
                cli_open.post("/ping", {"open": 1})
            ) == {"open": 1}
            assert (
                cli_open._handles.session is not None
                and not cli_open._handles.session.closed
            )
            cli_open.sync().close()
            srv_open.close_sync()
            assert cli_open._handles.session is None
            assert srv_open._site is None and srv_open._runner is None
            assert open_on_close_count[0] == 1
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                assert probe.connect_ex(("127.0.0.1", open_port)) != 0
        finally:
            loop_open.close()

        # Stopped owner_loop closed from another active loop must not raise cross-loop RuntimeError,
        # must close listening sockets and invoke sync on_close (R6-M3),
        # AND must flush http_conn_close / http_ws_close before http_server_close (R4-FV-M1).
        for stopped_mode in ("connection", "ws-stream", "http-json"):
            loop_a = asyncio.new_event_loop()
            closed_on_close_count = [0]
            srv_stopped = HTTPServer(host="127.0.0.1", port=0)
            srv_stopped._set_lifecycle_hooks(
                on_close=lambda: closed_on_close_count.__setitem__(
                    0, closed_on_close_count[0] + 1
                )
            )
            srv_stopped.post("/ping", lambda p: asyncio.sleep(0, result=p))
            url_stopped = loop_a.run_until_complete(srv_stopped.start())
            stopped_port = srv_stopped.port
            assert stopped_port is not None
            cli_stopped = HTTPClient(url_stopped, transport=stopped_mode)
            assert loop_a.run_until_complete(cli_stopped.post("/ping", {"a": 1})) == {
                "a": 1
            }
            loop_a.close()

            async def _close_from_loop_b(c=cli_stopped, s=srv_stopped) -> None:
                c.sync().close()
                s.close_sync()

            asyncio.run(_close_from_loop_b())
            assert srv_stopped._closed is True
            assert srv_stopped._site is None and srv_stopped._runner is None
            assert cli_stopped._handles.session is None
            assert closed_on_close_count[0] == 1
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                assert probe.connect_ex(("127.0.0.1", stopped_port)) != 0
        spec_cross = SchedulerSpec()
        assert spec_cross.consume_trace_file(trace_path) > 0
        spec_cross.assert_shutdown_quiescent(check_all_closed=True)

    def test_http_cancelled_close_task_and_foreign_loop_teardown(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Mid-flight cancelled _close_task and foreign-loop async close still close sockets and traces."""
        from rlinf.scheduler.connection.http import HTTPClient, HTTPServer

        trace_path = str(tmp_path / "http_cancel_foreign.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        for cancel_mode in ("connection", "ws-stream"):
            port_box: list[int] = []
            session_box: list = []
            conn_box: list = []
            cli_box: list[HTTPClient] = []
            srv_box: list[HTTPServer] = []

            async def _close_sync_and_exit_immediately(mode: str = cancel_mode) -> None:
                s = HTTPServer(host="127.0.0.1", port=0)
                s.post("/ping", lambda p: asyncio.sleep(0, result=p))
                u = await s.start()
                port_box.append(s.port)
                c = HTTPClient(u, transport=mode)
                assert await c.post("/ping", {"m": mode}) == {"m": mode}
                session_box.append(c._handles.session)
                conn_box.append(c._handles.conn)
                cli_box.append(c)
                srv_box.append(s)
                c.sync().close()
                s.close_sync()
                # Yield once so _close_task starts and suspends on its first await,
                # then exit asyncio.run() so _close_task is cancelled mid-teardown.
                await asyncio.sleep(0)

            asyncio.run(_close_sync_and_exit_immediately())
            assert srv_box[0]._site is None and srv_box[0]._runner is None
            assert session_box[0] is not None and session_box[0].closed
            if conn_box[0] is not None:
                assert conn_box[0]._shut_down is True
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                assert probe.connect_ex(("127.0.0.1", port_box[0])) != 0
            # Sync facade must reject calls after close without spawning a thread (R7-Minor-3).
            with pytest.raises(RuntimeError, match="closed"):
                cli_box[0].sync().post("/ping", {"after": True})
            assert cli_box[0]._sync_thread is None

        # Foreign-loop async close() after owner_loop closes must not fail on cross-loop
        # gather and must close sockets + traces cleanly (R7-Minor-4).
        loop_foreign = asyncio.new_event_loop()
        srv_foreign = HTTPServer(host="127.0.0.1", port=0)
        srv_foreign.post("/ping", lambda p: asyncio.sleep(0, result=p))
        url_foreign = loop_foreign.run_until_complete(srv_foreign.start())
        foreign_port = srv_foreign.port
        cli_foreign = HTTPClient(url_foreign, transport="connection")
        assert loop_foreign.run_until_complete(cli_foreign.post("/ping", {"f": 1})) == {
            "f": 1
        }
        loop_foreign.close()

        async def _async_close_from_foreign_loop() -> None:
            await cli_foreign.close()
            await srv_foreign.close()

        asyncio.run(_async_close_from_foreign_loop())
        assert srv_foreign._site is None and cli_foreign._handles.session is None
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            assert probe.connect_ex(("127.0.0.1", foreign_port)) != 0
        spec_cross = SchedulerSpec()
        assert spec_cross.consume_trace_file(trace_path) > 0
        spec_cross.assert_shutdown_quiescent(check_all_closed=True)

    def test_http_concurrent_start_and_stalled_ws_sync_close(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Concurrent start serializes behind on_start and stalled ws-stream closes promptly in async/sync."""
        from rlinf.scheduler.connection.http import HTTPClient, HTTPServer

        trace_path = str(tmp_path / "http_concurrent_start.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        async def _check_concurrent_start_and_sync_close() -> None:
            on_start_entered = asyncio.Event()
            on_start_release = asyncio.Event()
            on_start_done = [False]

            async def _slow_on_start(_url: str) -> None:
                on_start_entered.set()
                await on_start_release.wait()
                on_start_done[0] = True

            ws_slow_entered = asyncio.Event()
            ws_slow_release = asyncio.Event()

            async def _ws_slow(_p):
                ws_slow_entered.set()
                await ws_slow_release.wait()
                return {"done": True}

            async def _ws_quick_exit(_stream) -> None:
                return

            srv_conc = HTTPServer(host="127.0.0.1", port=0)
            srv_conc._set_lifecycle_hooks(on_start=_slow_on_start)
            srv_conc.post("/ping", lambda p: asyncio.sleep(0, result=p))
            srv_conc.post("/ws_slow", _ws_slow)
            srv_conc.websocket("/quick_exit_ws", _ws_quick_exit)
            t_a = asyncio.create_task(srv_conc.start())
            await asyncio.wait_for(on_start_entered.wait(), timeout=2.0)
            t_b = asyncio.create_task(srv_conc.start())
            await asyncio.sleep(0.02)
            assert not t_b.done(), (
                "Concurrent start() returned before on_start finished"
            )
            on_start_release.set()
            url_a, url_b = await asyncio.gather(t_a, t_b)
            assert on_start_done[0] is True
            assert url_a == url_b

            # Round 8 R8-M2: Using sync facade (sync().post) and closing via
            # async await cli.close() must stop/join _sync_thread and close _sync_loop.
            cli_sync_async_close = HTTPClient(url_a, transport="http-frame")
            res = await asyncio.to_thread(
                cli_sync_async_close.sync().post, "/ping", {"sync": 1}
            )
            assert res == {"sync": 1}
            sync_thread = cli_sync_async_close._sync_thread
            sync_loop = cli_sync_async_close._sync_loop
            assert sync_thread is not None and sync_thread.is_alive()
            assert sync_loop is not None and not sync_loop.is_closed()
            await cli_sync_async_close.close()
            assert cli_sync_async_close._sync_loop is None
            assert cli_sync_async_close._sync_thread is None
            assert not sync_thread.is_alive()
            assert sync_loop.is_closed()
            await asyncio.wait_for(srv_conc.close(), timeout=3.0)

        asyncio.run(_check_concurrent_start_and_sync_close())
        spec_conc = SchedulerSpec()
        assert spec_conc.consume_trace_file(trace_path) > 0
        spec_conc.assert_shutdown_quiescent(check_all_closed=True)

    def test_http_stalled_ws_stream_async_sync_close_and_quick_exit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Stalled ws-stream closes promptly in async/sync modes and quick-exit WS does not stall close."""
        from rlinf.scheduler.connection.http import HTTPClient, HTTPServer

        trace_path = str(tmp_path / "http_stalled_ws.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        async def _check_stalled_ws() -> None:
            ws_slow_entered = asyncio.Event()
            ws_slow_release = asyncio.Event()

            async def _ws_slow(_p):
                ws_slow_entered.set()
                await ws_slow_release.wait()
                return {"done": True}

            async def _ws_quick_exit(_stream) -> None:
                return

            srv_conc = HTTPServer(host="127.0.0.1", port=0)
            srv_conc.post("/ping", lambda p: asyncio.sleep(0, result=p))
            srv_conc.post("/ws_slow", _ws_slow)
            srv_conc.websocket("/quick_exit_ws", _ws_quick_exit)
            url_a = await srv_conc.start()

            cli_ws_async = HTTPClient(url_a, transport="ws-stream", timeout_s=30.0)
            assert await cli_ws_async.post("/ping", {"ws": 1}) == {"ws": 1}
            t_ws_slow = asyncio.create_task(cli_ws_async.post("/ws_slow", {}))
            await asyncio.wait_for(ws_slow_entered.wait(), timeout=2.0)
            t0 = time.monotonic()
            await asyncio.wait_for(cli_ws_async.close(), timeout=3.0)
            assert time.monotonic() - t0 < 2.5
            with pytest.raises(Exception):
                await asyncio.wait_for(t_ws_slow, timeout=2.0)

            ws_slow_entered.clear()
            cli_ws_sync = HTTPClient(url_a, transport="ws-stream", timeout_s=30.0)
            assert await asyncio.to_thread(
                cli_ws_sync.sync().post, "/ping", {"ws": 2}
            ) == {"ws": 2}
            sync_exc: list[BaseException] = []
            sync_done = threading.Event()

            def _blocked_sync_rpc() -> None:
                try:
                    cli_ws_sync.sync().post("/ws_slow", {})
                except BaseException as exc:
                    sync_exc.append(exc)
                finally:
                    sync_done.set()

            t_sync_rpc = threading.Thread(target=_blocked_sync_rpc, daemon=True)
            t_sync_rpc.start()
            await asyncio.wait_for(ws_slow_entered.wait(), timeout=2.0)
            t0 = time.monotonic()
            await asyncio.to_thread(cli_ws_sync.sync().close)
            assert time.monotonic() - t0 < 2.5
            assert await asyncio.to_thread(sync_done.wait, 2.0), (
                "sync().post caller deadlocked after sync().close()"
            )
            assert len(sync_exc) == 1
            ws_slow_release.set()

            # Round 10 R10-M1: Server custom WS handler exiting while client is NOT
            # reading must not stall ws.close() / srv.close() for aiohttp's 10s default.
            cli_quick_ws = HTTPClient(url_a, transport="http-frame")
            idle_ws = await cli_quick_ws.websocket("/quick_exit_ws")
            await asyncio.sleep(0.05)
            t0 = time.monotonic()
            await asyncio.wait_for(srv_conc.close(), timeout=3.0)
            assert time.monotonic() - t0 < 2.5
            await idle_ws.close()
            await cli_quick_ws.close()

        asyncio.run(_check_stalled_ws())

        spec_final = SchedulerSpec()
        assert spec_final.consume_trace_file(trace_path) > 0
        spec_final.assert_shutdown_quiescent(check_all_closed=True)

    def test_queue_reset_drain_timeout_fails_wedged_items_without_blocking_new_work(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Timed-out wedged queue items fail cleanly with TransportError without blocking new work."""
        trace_path = str(tmp_path / "queue_reset_timeout.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        src = WorkerAddress("sender", 0)
        dst = WorkerAddress("receiver", 0)
        cg = Connection(
            spec=None,
            name="pg_timeout_reset",
            worker_addresses=[src, dst],
            cur_worker_address=src,
            logger=logging.getLogger("test_queue_reset_timeout"),
            start_work_queues=True,
        )

        started_0 = threading.Event()
        release_0 = threading.Event()

        def _work_0():
            started_0.set()
            release_0.wait(timeout=5.0)
            raise TransportError("aborted during reset")

        w0 = AsyncFuncWork(_work_0, should_retry=True, retry_exception=TransportError)
        w1 = AsyncFuncWork(lambda: 1, should_retry=True, retry_exception=TransportError)
        w2 = AsyncFuncWork(lambda: 2, should_retry=True, retry_exception=TransportError)

        cg._watch_work(w0, "send", 0, is_async=True)
        cg._watch_work(w1, "send", 1, is_async=True)
        cg._enqueue_async_work("_send_work_queues", "send", w0, 0, None)
        assert started_0.wait(timeout=2.0)
        cg._enqueue_async_work("_send_work_queues", "send", w1, 1, None)

        # Drain times out while w0 is wedged: w0/w1 fail cleanly instead of
        # replaying out-of-order later or hanging the replacement queue.
        cg.reset_on_failure(drain_timeout=0.05, peer_dead=True, recreate_queues=True)
        with pytest.raises(TransportError, match="timed out"):
            w0.wait()
        with pytest.raises(TransportError, match="timed out"):
            w1.wait()

        # New work w2 on the replacement queue completes immediately even while
        # the wedged thread has NOT been released yet.
        cg._watch_work(w2, "send", 2, is_async=True)
        cg._enqueue_async_work("_send_work_queues", "send", w2, 2, None)
        assert w2.wait() == 2

        release_0.set()
        cg.reset_on_failure(peer_dead=True, recreate_queues=False)
        validate_scheduler_trace(load_scheduler_trace(trace_path))

    def test_survivor_routing_after_pruning_rank_zero(self):
        """Non-contiguous surviving ranks route via contiguous logical indices."""
        from types import SimpleNamespace

        from rlinf.scheduler.worker.routing import build_recv_plan, build_send_plan

        send_plan = build_send_plan(
            src_group_name="src",
            dst_group_name="dst",
            src_rank=1,
            src_world_size=1,
            dst_world_size=2,
            src_active_ranks=[1],
            dst_active_ranks=[1, 3],
            tag="t",
            batch_size=4,
        )
        assert [e.peer_rank for e in send_plan.entries] == [1, 3]
        assert [e.batch_size for e in send_plan.entries] == [2, 2]

        recv_plan = build_recv_plan(
            src_group_name="src",
            dst_group_name="dst",
            dst_rank=3,
            src_world_size=1,
            dst_world_size=2,
            src_active_ranks=[1],
            dst_active_ranks=[1, 3],
            tag="t",
            batch_size=4,
        )
        assert [e.peer_rank for e in recv_plan.entries] == [1]
        assert recv_plan.entries[0].key == send_plan.entries[1].key

        # Exercise Worker.get_send_plan_key / get_recv_plan_key with rank 0 pruned.
        wm = SimpleNamespace(
            get_group_ranks=lambda g: [1] if g == "src" else [1, 3],
            get_worker_info=lambda addr: SimpleNamespace(
                alive=True, group_world_size=1 if addr.root_group_name == "src" else 2
            ),
        )
        src_worker = Worker.__new__(Worker)
        src_worker._worker_address = WorkerAddress("src", 1)
        src_worker._rank = 1
        src_worker._world_size = 1
        src_worker._worker_manager = wm

        dst_worker = Worker.__new__(Worker)
        dst_worker._worker_address = WorkerAddress("dst", 3)
        dst_worker._rank = 3
        dst_worker._world_size = 2
        dst_worker._worker_manager = wm

        send_keys = src_worker.get_send_plan_key("dst", tag="t", batch_size=4)
        recv_keys = dst_worker.get_recv_plan_key("src", tag="t", batch_size=4)
        assert len(send_keys) == 2
        assert recv_keys == [send_keys[1]]

    def test_command_manager_rejects_unfenced_cmd_on_unregistered_slot_and_callers_fence(
        self,
    ):
        """Unfenced put_command fails on unregistered slots; call_worker_func/HTTP pass identity."""
        from types import SimpleNamespace
        from unittest import mock

        from rlinf.scheduler.manager.command_manager import CommandManager
        from rlinf.scheduler.worker.worker import WorkerCMD, WorkerCMDType
        from rlinf.scheduler.worker.worker_group import WorkerGroup

        cm = CommandManager()
        addr = WorkerAddress("grp", 0)

        async def _run():
            await cm.register_worker(addr, unique_id="u1", generation=1)
            await cm.unregister_worker(addr, unique_id="u1", generation=1)

            unfenced = WorkerCMD(
                id="req-unfenced",
                function_name="ping",
                type=WorkerCMDType.INVOKE,
                no_return=False,
            )
            await cm.put_command(addr, unfenced)
            resp = await cm.get_response("req-unfenced", nowait=True)
            assert not resp.success
            assert "no longer active" in (resp.error or "")

            await cm.register_worker(addr, unique_id="u2", generation=2)
            with pytest.raises(asyncio.QueueEmpty):
                await cm.get_command(addr, nowait=True)

        asyncio.run(_run())

        # Verify Worker.call_worker_func captures and forwards target identity.
        captured: list[dict] = []
        caller = Worker.__new__(Worker)
        caller._group_name = "grp"
        caller._worker_manager = SimpleNamespace(
            get_group_ranks=lambda g: [0],
            get_worker_info=lambda a: SimpleNamespace(
                unique_id="u2", generation=2, alive=True
            ),
        )
        caller.dispatch_worker_cmd = lambda **kw: captured.append(kw) or []
        caller.call_worker_func("ping", ranks=[0], group_name="grp")
        assert len(captured) == 1
        assert captured[0]["target_unique_ids"] == {addr: "u2"}
        assert captured[0]["target_generations"] == {addr: 2}

        # Verify WorkerGroup._handle_http_call captures and forwards target identity.
        wg = object.__new__(WorkerGroup)
        wg._worker_group_name = "grp"
        wg._worker_cls = Worker
        wg._cluster = None
        wg._membership_lock = threading.RLock()
        wg._http_registered_functions = {"ping": "ping"}
        wg._workers = [
            WorkerGroup.WorkerRank(
                worker=object(), rank=0, unique_id="u2", generation=2
            )
        ]
        http_captured: list[dict] = []
        with mock.patch.object(
            Worker,
            "dispatch_worker_cmd",
            side_effect=lambda **kw: http_captured.append(kw) or [],
        ):
            _, status = wg._handle_http_call({"function": "ping", "ranks": [0]})
        assert status == 200
        assert len(http_captured) == 1
        assert http_captured[0]["target_unique_ids"] == {addr: "u2"}
        assert http_captured[0]["target_generations"] == {addr: 2}

    def test_channel_blocked_put_fenced_and_cold_cache_fails_closed_and_node_locality(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Blocked puts cannot survive fencing; cold lookup fails closed; replica map preserves locality."""
        from types import SimpleNamespace

        from rlinf.scheduler.channel import StaleGenerationError
        from rlinf.scheduler.channel.channel_worker import (
            DEFAULT_KEY,
            ChannelWorker,
            PeekQueue,
        )
        from rlinf.scheduler.channel.hooks import resolve_collector, resolve_dispatcher

        trace_path = str(tmp_path / "ch_f5_f6_f7.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        def _make_cw(
            *, maxsize: int = 1, wm=None, node_map: dict[int, int] | None = None
        ) -> ChannelWorker:
            cw = ChannelWorker.__new__(ChannelWorker)
            cw._group_name = "ch_f567"
            cw._rank = 0
            cw._world_size = 2
            cw._queue_map = {DEFAULT_KEY: PeekQueue(maxsize=maxsize)}
            cw._consumer_queues = {}
            cw._key_to_channel_rank = {}
            cw._node_rank_to_channel_rank = dict(node_map or {})
            cw._collector = resolve_collector(None)
            cw._dispatcher = resolve_dispatcher(None)
            cw._deals = False
            cw._generation_fence_lock = threading.Lock()
            cw._min_valid_generation_by_sender = {}
            cw._inflight_put_recvs = {}
            cw._worker_manager = wm
            cw._rendezvous = None
            return cw

        # Blocked gen-1 put_via_ray on a full bounded queue must not insert after fence + drain.
        async def _run_f5():
            src = WorkerAddress("prod", 0)
            cw = _make_cw(maxsize=1, wm=None)
            await cw.put_via_ray(
                "item0", weight=0, key=DEFAULT_KEY, src_addr=src, src_generation=1
            )
            blocked_task = asyncio.create_task(
                cw.put_via_ray(
                    "stale_gen1",
                    weight=0,
                    key=DEFAULT_KEY,
                    src_addr=src,
                    src_generation=1,
                )
            )
            await asyncio.sleep(0.02)
            assert not blocked_task.done()

            cw.fence_sender(src, 2)
            # Drain existing item; blocked gen-1 must fail with StaleGenerationError and never enqueue.
            popped = cw._queue_map[DEFAULT_KEY].get_nowait()
            assert popped.item == "item0"
            with pytest.raises(StaleGenerationError):
                await blocked_task
            assert cw.empty(DEFAULT_KEY), (
                "Stale gen-1 payload entered queue after fencing"
            )

        asyncio.run(_run_f5())

        # Cold-cache lookup failure must propagate and keep cache cold.
        calls = [0]

        def _flaky_lookup(_addr):
            calls[0] += 1
            if calls[0] == 1:
                raise RuntimeError("transient manager error")
            return 2

        cw_cold = _make_cw(
            maxsize=0, wm=SimpleNamespace(get_min_valid_generation=_flaky_lookup)
        )
        src_cold = WorkerAddress("prod_cold", 0)
        with pytest.raises(RuntimeError, match="transient manager error"):
            cw_cold._validate_sender_generation(src_cold, 1)
        assert src_cold not in cw_cold._min_valid_generation_by_sender
        with pytest.raises(StaleGenerationError):
            cw_cold._validate_sender_generation(src_cold, 1)
        assert calls[0] == 2

        # Distributed channel with non-contiguous alive nodes [0, 2] routes node 2 -> replica 1.
        cw_loc = _make_cw(maxsize=0, wm=None, node_map={0: 0, 2: 1})
        assert asyncio.run(cw_loc.ensure_key_replica("k_node2", src_node_rank=2)) == 1
        assert asyncio.run(cw_loc.ensure_key_replica("k_node0", src_node_rank=0)) == 0
        validate_scheduler_trace(load_scheduler_trace(trace_path))

    def test_live_stale_from_group_name_handle_cannot_unregister_replacement(
        self, cluster
    ):
        """Stale WorkerGroup.from_group_name() snapshot cannot unregister a healthy replacement."""
        import uuid

        from rlinf.scheduler import ErrorPolicy
        from rlinf.scheduler.manager import WorkerManager
        from rlinf.scheduler.worker.worker_group import WorkerGroup

        group_name = f"stale_handle_f1_{uuid.uuid4().hex[:8]}"
        wg = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=group_name,
            failover=False,
        )
        try:
            stale_wg = WorkerGroup.from_group_name(ElasticProbeWorker, group_name)
            # Replace rank 0 via scale_down + scale_up so stale_wg holds the old rank-0 handle.
            wg.scale_down([0], force=True)
            wg.scale_up(NodePlacementStrategy([0]))
            wm = WorkerManager.get_proxy()
            assert wm.get_group_ranks(group_name) == [0, 1]

            # Non-owner snapshot must reject ErrorPolicy.PRUNE immediately via _require_owner.
            with pytest.raises(RuntimeError, match="non-owner WorkerGroup handle"):
                stale_wg.execute_on(0, on_error=ErrorPolicy.PRUNE).get_pid()

            # Healthy replacement rank 0 must remain registered and responsive!
            assert wm.get_group_ranks(group_name) == [0, 1]
            assert len(wg.get_pid().wait()) == 2
            assert sorted(wg.get_rank_and_world_size().wait()) == [(0, 2), (1, 2)]
        finally:
            wg.shutdown()

    def test_channel_rejected_write_does_not_mutate_collector_and_wakes_next_producer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Fenced writes must not mutate stateful collectors; failed revalidation must wake next producer."""
        from typing import Any

        from rlinf.scheduler.channel import Collector, StaleGenerationError
        from rlinf.scheduler.channel.channel_worker import (
            DEFAULT_KEY,
            ChannelWorker,
            PeekQueue,
        )
        from rlinf.scheduler.channel.hooks import resolve_collector, resolve_dispatcher

        trace_path = str(tmp_path / "ch_collector_wakeup.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        class _BatchTwoCollector(Collector):
            def __init__(self):
                self._buf: list[Any] = []

            def collect(self, item: Any, key: Any):
                self._buf.append(item)
                if len(self._buf) == 2:
                    batch = list(self._buf)
                    self._buf.clear()
                    return [(key, batch)]
                return []

        def _make_cw(maxsize: int, collector=None) -> ChannelWorker:
            cw = ChannelWorker.__new__(ChannelWorker)
            cw._group_name = "ch_f1_f2"
            cw._rank = 0
            cw._world_size = 1
            cw._queue_map = {DEFAULT_KEY: PeekQueue(maxsize=maxsize)}
            cw._consumer_queues = {}
            cw._key_to_channel_rank = {}
            cw._node_rank_to_channel_rank = {}
            cw._collector = resolve_collector(collector)
            cw._dispatcher = resolve_dispatcher(None)
            cw._deals = False
            cw._generation_fence_lock = threading.Lock()
            cw._min_valid_generation_by_sender = {}
            cw._inflight_put_recvs = {}
            cw._worker_manager = None
            cw._rendezvous = None
            return cw

        # Rejected gen-1 write must not enter stateful collector buffer.
        async def _run_f1():
            src = WorkerAddress("prod", 0)
            cw = _make_cw(maxsize=0, collector=_BatchTwoCollector())
            cw.fence_sender(src, 2)
            with pytest.raises(StaleGenerationError):
                await cw.put_via_ray(
                    [1], weight=0, key=DEFAULT_KEY, src_addr=src, src_generation=1
                )
            await cw.put_via_ray(
                [2], weight=0, key=DEFAULT_KEY, src_addr=src, src_generation=2
            )
            assert cw.empty(DEFAULT_KEY)
            await cw.put_via_ray(
                [3], weight=0, key=DEFAULT_KEY, src_addr=src, src_generation=2
            )
            item = cw._queue_map[DEFAULT_KEY].get_nowait().item
            assert item == [[2], [3]], (
                f"Rejected gen-1 leaked into collector output: {item}"
            )

        asyncio.run(_run_f1())

        # Fenced _enqueue must not advance stateful RoundRobinDispatcher.
        async def _run_f2_dispatcher():
            from rlinf.scheduler.channel.hooks import (
                ChannelContext,
                RoundRobinDispatcher,
            )

            src = WorkerAddress("prod_disp", 0)
            cw = _make_cw(maxsize=0)
            disp = RoundRobinDispatcher()
            disp.setup(ChannelContext(name="ch_f1_f2", consumers=("c0", "c1")))
            cw._dispatcher = disp
            cw._deals = True
            cw.fence_sender(src, 2)
            assert disp._cursor == {}
            with pytest.raises(StaleGenerationError):
                await cw._enqueue(
                    DEFAULT_KEY,
                    "stale",
                    weight=0,
                    src_addr=src,
                    src_generation=1,
                )
            assert disp._cursor == {}, (
                f"Fenced _enqueue mutated RoundRobinDispatcher cursor to {disp._cursor}"
            )

        asyncio.run(_run_f2_dispatcher())

        # When woken producer fails revalidation, wakeup must pass to next waiting producer.
        async def _run_f2():
            q = PeekQueue(maxsize=1)
            q.put_nowait("existing")
            fenced = [False]

            def _try_p1() -> bool:
                if fenced[0]:
                    raise StaleGenerationError("fenced")
                if q.full():
                    return False
                q.put_nowait("p1")
                return True

            def _try_p2() -> bool:
                if q.full():
                    return False
                q.put_nowait("p2")
                return True

            t1 = asyncio.create_task(q.put_if_valid(_try_p1))
            await asyncio.sleep(0.01)
            t2 = asyncio.create_task(q.put_if_valid(_try_p2))
            await asyncio.sleep(0.01)
            assert not t1.done() and not t2.done()

            # Fence p1 without explicitly failing its future, then free capacity:
            # p1 wakes, re-runs _try_p1, raises StaleGenerationError, and must hand
            # the wakeup to p2 so p2 inserts into the empty slot.
            fenced[0] = True
            assert q.get_nowait() == "existing"
            with pytest.raises(StaleGenerationError):
                await asyncio.wait_for(t1, timeout=1.0)
            await asyncio.wait_for(t2, timeout=1.0)
            assert q.get_nowait() == "p2"

        asyncio.run(_run_f2())
        validate_scheduler_trace(load_scheduler_trace(trace_path))

    def test_send_to_infers_batch_size_from_active_ranks_and_trace_proc_id(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """send_to derives implicit batch_size from active ranks; trace proc_id separates hosts."""
        from types import SimpleNamespace
        from typing import Any

        from rlinf.scheduler.trace import emit_scheduler_trace

        # After forced scale-down (stale self._world_size=2, active_ranks=[1]),
        # sending a 4-element tensor infers total batch_size=4 (split_sizes=[4]), not [8].
        wm = SimpleNamespace(
            get_group_ranks=lambda g: [1] if g == "src" else [0],
            get_worker_info=lambda addr: SimpleNamespace(
                alive=True, group_world_size=1
            ),
        )
        sender = Worker.__new__(Worker)
        sender._worker_address = WorkerAddress("src", 1)
        sender._rank = 1
        sender._world_size = 2  # stale world_size after force=True scale_down
        sender._worker_manager = wm

        put_calls: list[tuple[Any, Any]] = []
        fake_channel = SimpleNamespace(
            put=lambda item, key, async_op=False: put_calls.append((key, item))
        )
        sender.send_to("dst", fake_channel, torch.arange(4), tag="t")
        assert len(put_calls) == 1
        assert put_calls[0][1].tolist() == [0, 1, 2, 3]

        # Same PID across different proc_ids must not collide in CH-2 checks.
        trace_path = str(tmp_path / "proc_id.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)
        emit_scheduler_trace("ch_work_settle", work_id="ch-emit-1", channel_key="k")
        emitted = load_scheduler_trace(trace_path)
        assert emitted and emitted[0].get("proc_id")

        validate_scheduler_trace(
            [
                {
                    "event": "ch_work_settle",
                    "pid": 44,
                    "proc_id": "44-hostA",
                    "work_id": "ch-1",
                    "channel_key": "k",
                },
                {
                    "event": "ch_work_settle",
                    "pid": 44,
                    "proc_id": "44-hostB",
                    "work_id": "ch-1",
                    "channel_key": "k",
                },
            ]
        )
        with pytest.raises(SpecViolationError, match="CH-2"):
            validate_scheduler_trace(
                [
                    {
                        "event": "ch_work_settle",
                        "pid": 44,
                        "proc_id": "44-hostA",
                        "work_id": "ch-1",
                        "channel_key": "k",
                    },
                    {
                        "event": "ch_work_settle",
                        "pid": 44,
                        "proc_id": "44-hostA",
                        "work_id": "ch-1",
                        "channel_key": "k",
                    },
                ]
            )

    def test_live_busy_from_group_name_and_scoped_proxy_ray_serialization(
        self, cluster
    ):
        """from_group_name does not block on busy actors; scoped proxies cross Ray boundaries."""
        import sys
        import uuid

        import ray

        from rlinf.scheduler import ErrorPolicy
        from rlinf.scheduler.worker.worker_group import WorkerGroup

        group_name = f"busy_proxy_f56_{uuid.uuid4().hex[:8]}"
        wg = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=group_name,
            max_concurrency=1,
            failover=False,
        )
        try:
            # Busy 2.0s actor method must not delay WorkerGroup.from_group_name().
            busy_future = wg.sleep_for(2.0)
            time.sleep(0.1)
            t0 = time.monotonic()
            looked_up = WorkerGroup.from_group_name(ElasticProbeWorker, group_name)
            elapsed = time.monotonic() - t0
            assert elapsed < 1.0, (
                f"from_group_name blocked behind busy actor ({elapsed:.2f}s)"
            )
            assert [w.rank for w in looked_up._workers] == [0, 1]
            assert all(w.unique_id is not None for w in looked_up._workers)
            assert busy_future.wait() == ["done", "done"]

            # execute_on() and on_error() proxies must serialize cleanly across Ray tasks.
            @ray.remote(
                runtime_env={"env_vars": {"PYTHONPATH": os.pathsep.join(sys.path)}}
            )
            def _invoke_scoped(proxy):
                return proxy.get_rank_and_world_size().wait()

            assert ray.get(_invoke_scoped.remote(wg.execute_on(0))) == [(0, 2)]
            assert sorted(
                ray.get(_invoke_scoped.remote(wg.on_error(ErrorPolicy.RAISE)))
            ) == [(0, 2), (1, 2)]
        finally:
            wg.shutdown()

    def test_live_auto_recovery_scale_down_peer_fails_fast_instead_of_hanging(
        self, cluster
    ):
        """Scaling down a peer in an auto-recovery group clears auto_recovery so peers fail fast."""
        import uuid

        from rlinf.scheduler.manager import WorkerManager

        tag = uuid.uuid4().hex[:8]
        sender_name = f"ar_ff_sender_{tag}"
        receiver_name = f"ar_ff_recv_{tag}"
        sender_g = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=sender_name,
            max_restarts=1,
            max_func_retries=1,
            failover=False,
        )
        recv_g = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=receiver_name,
            failover=False,
        )
        try:
            wm = WorkerManager.get_proxy()
            sender_info = wm.get_worker_info(WorkerAddress(sender_name, 0))
            assert sender_info is not None and sender_info.auto_recovery is True

            # Permanently remove sender rank 0 via scale_down.
            sender_g.scale_down([0], force=True)
            dead_info = wm.get_worker_info(WorkerAddress(sender_name, 0))
            assert dead_info is not None
            assert not dead_info.alive
            assert dead_info.auto_recovery is False

            # Receiver must fail fast with TransportError instead of retrying forever.
            status, elapsed, exc_type, _ = recv_g.recv_obj_catch(sender_name, 0).wait()[
                0
            ]
            assert status == "raised"
            assert exc_type == "TransportError"
            assert elapsed < 5.0, (
                f"recv on permanently scaled-down auto-recovery peer took {elapsed:.2f}s"
            )
        finally:
            sender_g.shutdown()
            recv_g.shutdown()

    def test_live_concurrent_scale_down_and_scale_up_during_auto_recovery(
        self, cluster, tmp_path
    ):
        """Concurrent scale_down/scale_up during recovery converges all survivors to consistent world_size."""
        import uuid

        tag = uuid.uuid4().hex[:8]
        delay_file = str(tmp_path / f"delay_reg_{tag}")
        marker_file = str(tmp_path / f"crashed_{tag}")
        wg = _DelayedRecoveryProbeWorker.create_group(delay_file).launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0, 0]),
            name=f"conc_scale_rec_{tag}",
            max_restarts=2,
            max_func_retries=2,
            failover=False,
        )
        try:
            Path(delay_file).write_text("hold", encoding="utf-8")
            orig_uid0 = wg._workers[0].unique_id
            res = wg.crash_if_first(marker_file)

            # Wait until rank 0's replacement is in _workers & _recovering_ranks
            # but still paused before registering in WorkerManager.
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                with wg._membership_lock:
                    uid_by_rank = {w.rank: w.unique_id for w in wg._workers}
                if (
                    0 in wg._snapshot_active_recovery_ranks()
                    and 0 in uid_by_rank
                    and uid_by_rank[0] != orig_uid0
                ):
                    break
                time.sleep(0.05)
            else:
                pytest.fail(
                    "Timed out waiting for rank 0 replacement to enter recovery"
                )

            scale_errors: list[BaseException] = []

            def _do_concurrent_scaling():
                try:
                    wg.scale_down([1], force=False)
                    wg.scale_up(NodePlacementStrategy([0]))
                except BaseException as exc:
                    scale_errors.append(exc)

            scale_thread = threading.Thread(target=_do_concurrent_scaling)
            scale_thread.start()
            time.sleep(0.5)
            Path(delay_file).unlink(missing_ok=True)
            scale_thread.join(timeout=20.0)
            assert not scale_thread.is_alive(), "Concurrent scaling thread hung"
            res.wait()

            assert not scale_errors, (
                f"Concurrent scaling during auto-recovery failed: {scale_errors!r}"
            )
            rank_ws = sorted(wg.get_rank_and_world_size().wait())
            assert len(rank_ws) == 3
            assert all(ws == 3 for _, ws in rank_ws), (
                f"Expected consistent world_size=3 after concurrent recovery + scaling, got {rank_ws}"
            )
        finally:
            Path(delay_file).unlink(missing_ok=True)
            wg.shutdown()

    def test_live_stale_handle_rejects_scale_down_scale_up_and_update_state(
        self, cluster
    ):
        """A superseded WorkerGroup.from_group_name() handle cannot corrupt live membership or hang."""
        import uuid

        from rlinf.scheduler.worker.worker_group import WorkerGroup

        group_name = f"stale_handle_{uuid.uuid4().hex[:8]}"
        wg = _DelayedRecoveryProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=group_name,
            failover=False,
        )
        try:
            stale = WorkerGroup.from_group_name(_DelayedRecoveryProbeWorker, group_name)
            wg.scale_down([0], force=False)
            wg.scale_up(NodePlacementStrategy([0]))

            # Every mutating/publishing call on a non-owner handle must fail fast.
            from rlinf.scheduler import ErrorPolicy

            for action in (
                lambda: stale.scale_down([0], force=False),
                lambda: stale.scale_down([0], force=True),
                lambda: stale.scale_down([1], force=False),
                lambda: stale.update_state(),
                lambda: stale.update_state(ranks=[0]),
                lambda: stale.update_state(ranks=[1]),
                lambda: stale.scale_up(NodePlacementStrategy([0])),
                lambda: stale.sync_worker_state(force=False),
                lambda: stale.set_failover_mode(False),
                lambda: stale.shutdown(),
                lambda: (
                    stale.execute_on(1).on_error(ErrorPolicy.PRUNE).raise_value_error()
                ),
            ):
                with pytest.raises(RuntimeError, match="non-owner WorkerGroup handle"):
                    action()

            # Read-only calls on a non-owner handle still work on live ranks.
            assert stale.execute_on(1).get_rank_and_world_size().wait() == [(1, 2)]

            # Live workers and manager membership must remain completely untouched.
            assert sorted(wg.get_rank_and_world_size().wait()) == [(0, 2), (1, 2)]
        finally:
            wg.shutdown()

    def test_live_decoupled_send_recv_and_plan_keys_after_forced_scale_down(
        self, cluster
    ):
        """Decoupled recv_from and get_recv_plan_key match send_to active rank counts after forced scale-down."""
        import uuid

        tag = uuid.uuid4().hex[:8]
        src_name = f"decoupled_src_{tag}"
        dst_name = f"decoupled_dst_{tag}"
        src = _DelayedRecoveryProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=src_name,
            failover=False,
        )
        dst = _DelayedRecoveryProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=dst_name,
            failover=False,
        )
        ch = Channel.create(f"decoupled_ch_{tag}")
        try:
            src.scale_down([1], force=True)

            # Plan keys on the receiver reflect the single active producer rank.
            keys = dst.recv_decoupled_plan_keys(src_name, "t", 4).wait()[0]
            assert len(keys) == 1

            # Two consecutive batches transfer cleanly without blocking or batch-size mismatch.
            for _ in range(2):
                assert src.send_decoupled_batch(dst_name, ch, "t", 4).wait() == [True]
                received = dst.recv_decoupled_batch(src_name, ch, "t", 4).wait()[0]
                assert received == [0, 1, 2, 3]
        finally:
            ch.close()
            src.shutdown()
            dst.shutdown()

    def test_live_raise_policy_actor_death_clears_auto_recovery_and_preserves_normal_exception(
        self, cluster
    ):
        """ErrorPolicy.RAISE clears auto_recovery on actor death so peers fail fast, but preserves live actors on normal exceptions."""
        import uuid

        from rlinf.scheduler import ErrorPolicy, WorkerGroupFuncExecutionError
        from rlinf.scheduler.manager import WorkerManager

        group_name = f"raise_death_{uuid.uuid4().hex[:8]}"
        wg = _DelayedRecoveryProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=group_name,
            max_restarts=2,
            max_func_retries=2,
            failover=False,
        )
        try:
            wm = WorkerManager.get_proxy()
            addr0 = WorkerAddress(group_name, 0)

            # 1. Normal method exception under RAISE keeps actor alive with auto_recovery=True.
            with pytest.raises(WorkerGroupFuncExecutionError):
                wg.execute_on(0).on_error(ErrorPolicy.RAISE).raise_value_error().wait()
            info_after_err = wm.get_worker_info(addr0)
            assert info_after_err is not None
            assert info_after_err.alive is True
            assert info_after_err.auto_recovery is True

            # 2. Actor death under RAISE clears auto_recovery without pruning wg._workers,
            #    so an in-flight peer collective fails fast instead of hanging.
            recv_handle = (
                wg.execute_on(1)
                .on_error(ErrorPolicy.RAISE)
                .recv_obj_catch(group_name, 0)
            )
            time.sleep(0.3)
            with pytest.raises(WorkerGroupFuncExecutionError):
                wg.execute_on(0).on_error(ErrorPolicy.RAISE).crash_now().wait()

            info_after_death = wm.get_worker_info(addr0)
            assert info_after_death is not None
            assert info_after_death.alive is False
            assert info_after_death.auto_recovery is False
            assert 0 in wg._active_ranks()

            status, elapsed, exc_type, _ = recv_handle.wait()[0]
            assert status == "raised"
            assert exc_type == "TransportError"
            assert elapsed < 5.0, (
                f"Peer recv waited {elapsed:.2f}s after RAISE actor death"
            )
        finally:
            wg.shutdown()

    def test_abort_for_dead_peer_handles_self_subgroup_and_wm_unregister_logs_safely(
        self, monkeypatch
    ):
        """abort_for_dead_peer avoids self-recursion and WorkerManager.unregister_worker logs without hanging."""
        from unittest import mock

        from rlinf.scheduler.manager.command_manager import CommandManager
        from rlinf.scheduler.manager.worker_manager import WorkerNode

        # 1. Self-referential sub-connections in a 2-worker Connection must not recurse infinitely.
        addr0 = WorkerAddress("cg_self", 0)
        addr1 = WorkerAddress("cg_self", 1)
        cg = Connection(
            spec=None,
            name="cg-self-cycle",
            worker_addresses=[addr0, addr1],
            cur_worker_address=addr1,
            logger=logging.getLogger("test_self_cycle"),
            start_work_queues=False,
        )
        cg._initialized_epoch = 1
        cg._transport = mock.Mock()
        cg._spec = mock.Mock(
            peers=[
                mock.Mock(address=addr0, unique_id="u0"),
                mock.Mock(address=addr1, unique_id="u1"),
            ]
        )
        cg._ipc_sub_connections = {0: cg}
        cg._diff_dev_broadcast_sub_connections = {0: (cg, 0)}

        assert cg.abort_for_dead_peer(addr0, "u0") == [cg]
        cg._transport.abort.assert_called_once()

        # 2. WorkerManager.unregister_worker logs cleanly and fails fast when sibling managers are unavailable.
        monkeypatch.setattr(WorkerManager, "manager", WorkerManager.manager)
        wm = WorkerManager(start_liveness_thread=False)
        waddr = WorkerAddress("wm_log_test", 0)
        winfo = WorkerInfo(
            address=waddr,
            actor_name="wm_log_test:0",
            rank=0,
            group_world_size=1,
            cluster_node_rank=0,
            accelerator_type=AcceleratorType.NO_ACCEL,
            accelerator_model="",
            accelerator_rank=-1,
            node_ip="127.0.0.1",
            node_port=12345,
            available_accelerators=[],
            hardware_infos=[],
            unique_id="uid-wm-1",
            generation=1,
        )
        root = WorkerNode(WorkerAddress("wm_log_test", ()))
        root.add_child(0, winfo)
        wm._root_workers.append(root)
        wm._slot_generations[waddr] = 1

        monkeypatch.setattr(
            ConnectionManager,
            "get_proxy",
            classmethod(
                lambda cls, no_wait=False: (_ for _ in ()).throw(ValueError("missing"))
            ),
        )
        monkeypatch.setattr(
            CommandManager,
            "get_proxy",
            classmethod(
                lambda cls, no_wait=False: (_ for _ in ()).throw(ValueError("missing"))
            ),
        )
        wm.unregister_worker(waddr, unique_id="uid-wm-1", generation=1)
        assert winfo.alive is False

    def test_live_evicted_rank_graceful_scale_down_updates_survivor_world_size(
        self, cluster, tmp_path
    ):
        """Graceful scale_down on a rank already evicted by auto-recovery still refreshes survivor world_size."""
        import uuid

        tag = uuid.uuid4().hex[:8]
        delay_file = str(tmp_path / f"delay_evict_{tag}")
        marker_file = str(tmp_path / f"crash_evict_{tag}")
        wg = _DelayedRecoveryProbeWorker.create_group(delay_file).launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=f"evict_sd_{tag}",
            max_restarts=2,
            max_func_retries=2,
            failover=False,
        )
        try:
            Path(delay_file).write_text("hold", encoding="utf-8")
            res = wg.crash_if_first(marker_file)

            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                if 0 in wg._snapshot_active_recovery_ranks():
                    break
                time.sleep(0.05)
            else:
                pytest.fail("Timed out waiting for rank 0 to enter recovery")

            scale_thread = threading.Thread(
                target=lambda: wg.scale_down([0], force=False)
            )
            scale_thread.start()
            time.sleep(0.3)
            Path(delay_file).unlink(missing_ok=True)
            scale_thread.join(timeout=20.0)
            assert not scale_thread.is_alive(), "scale_down([0], force=False) hung"
            with pytest.raises(Exception):
                res.wait()

            assert wg.get_rank_and_world_size().wait() == [(1, 1)]
        finally:
            Path(delay_file).unlink(missing_ok=True)
            wg.shutdown()

    def test_live_recovery_with_unrelated_dead_sibling_and_resolved_call_prune_cleanup(
        self, cluster, tmp_path
    ):
        """Auto-recovery succeeds despite an unrelated dead idle rank, and resolved calls don't block PRUNE cleanup."""
        import uuid

        from rlinf.scheduler import ErrorPolicy
        from rlinf.scheduler.manager import WorkerManager

        tag = uuid.uuid4().hex[:8]
        marker_file = str(tmp_path / f"dead_sib_{tag}")
        wg = _DelayedRecoveryProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0, 0]),
            name=f"dead_sib_rec_{tag}",
            max_restarts=1,
            max_func_retries=1,
            failover=False,
        )
        try:
            # 1. Kill idle rank 1 via RAISE; explicit update_state(ranks=[2]) and
            #    auto-recovery of rank 0 must both succeed without rolling back rank 0.
            with pytest.raises(Exception):
                wg.execute_on(1).on_error(ErrorPolicy.RAISE).crash_now().wait()
            wg.update_state(ranks=[2])
            assert wg.execute_on(0).crash_if_first(marker_file).wait() == [(0, 2)]

            # 2. PRUNE permanently prunes rank 0, clears auto_recovery=False, and
            #    refreshes survivor world_size even while another call is in flight on rank 2.
            wg.sync_worker_state(force=True)
            slow_rank2 = wg.execute_on(2).sleep_for(1.0)
            assert wg.execute_on(0).on_error(ErrorPolicy.PRUNE).crash_now().wait() == [
                None
            ]
            slow_rank2.wait()
            wm = WorkerManager.get_proxy()
            info0 = wm.get_worker_info(WorkerAddress(f"dead_sib_rec_{tag}", 0))
            assert info0 is not None and not info0.alive and not info0.auto_recovery
            assert wg.get_rank_and_world_size().wait() == [(2, 1)]
        finally:
            wg.shutdown()

    def test_live_recovery_scaling_multi_raise_prune_and_channel_settle(
        self, cluster, tmp_path
    ):
        """Regression tests for serialized scaling during recovery, RAISE+sync cleanup, PRUNE with dead sibling, and channel settle cleanup."""
        import concurrent.futures
        import uuid

        from rlinf.scheduler import ErrorPolicy, WorkerGroupFuncExecutionError
        from rlinf.scheduler.connection.async_work import AsyncChannelWork
        from rlinf.scheduler.manager import WorkerManager

        tag = uuid.uuid4().hex[:8]

        # 1. Concurrent scale_down during auto-recovery is serialized by _lifecycle_lock
        #    and publishes consistent world_size across surviving + recovered ranks.
        delay_file = str(tmp_path / f"f1_delay_{tag}")
        marker = str(tmp_path / f"f1_marker_{tag}")
        wg1 = _DelayedRecoveryProbeWorker.create_group(delay_file).launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0, 0]),
            name=f"f1_reg_sd_{tag}",
            max_restarts=2,
            max_func_retries=2,
            failover=False,
        )
        try:
            Path(delay_file).write_text("hold", encoding="utf-8")
            call = wg1.crash_if_first(marker)
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                if 0 in wg1._snapshot_active_recovery_ranks():
                    break
                time.sleep(0.05)
            else:
                pytest.fail("Timed out waiting for rank 0 to enter recovery")
            sd_thread = threading.Thread(
                target=lambda: wg1.scale_down([1], force=False)
            )
            sd_thread.start()
            time.sleep(0.2)
            Path(delay_file).unlink(missing_ok=True)
            sd_thread.join(timeout=20.0)
            assert not sd_thread.is_alive()
            call.wait()
            assert sorted(wg1.get_rank_and_world_size().wait()) == [(0, 2), (2, 2)]
        finally:
            Path(delay_file).unlink(missing_ok=True)
            wg1.shutdown()

        # 2. Multi-rank actor deaths under RAISE followed by canonical sync_worker_state()
        #    clear auto_recovery on every dead rank so peer collectives fail fast.
        wg2_name = f"f2_multi_raise_{tag}"
        wg2 = _DelayedRecoveryProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0, 0]),
            name=wg2_name,
            max_restarts=2,
            max_func_retries=2,
            failover=False,
        )
        try:
            with pytest.raises(WorkerGroupFuncExecutionError):
                wg2.execute_on(0, 1).on_error(ErrorPolicy.RAISE).crash_now().wait()
            # Wait for WorkerManager liveness loop to mark both crashed ranks dead, then sync.
            wm = WorkerManager.get_proxy()
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if all(
                    (info := wm.get_worker_info(WorkerAddress(wg2_name, r))) is not None
                    and not info.alive
                    for r in (0, 1)
                ):
                    break
                time.sleep(0.05)
            wg2.sync_worker_state(force=True)
            states = [
                (
                    (info := wm.get_worker_info(WorkerAddress(wg2_name, r))).alive,
                    info.auto_recovery,
                )
                for r in (0, 1)
            ]
            assert states == [(False, False), (False, False)]

            status, elapsed, exc_type, _ = (
                wg2.execute_on(2)
                .on_error(ErrorPolicy.RAISE)
                .recv_obj_catch(wg2_name, 1)
                .wait()[0]
            )
            assert status == "raised"
            assert exc_type == "TransportError"
            assert elapsed < 5.0
        finally:
            wg2.shutdown()

        # 3. PRUNE must still sync dead sibling left by earlier RAISE and refresh survivor world_size.
        wg3 = _DelayedRecoveryProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0, 0]),
            name=f"f3_prune_dead_sib_{tag}",
            max_restarts=1,
            max_func_retries=1,
            failover=False,
        )
        try:
            with pytest.raises(WorkerGroupFuncExecutionError):
                wg3.execute_on(1).on_error(ErrorPolicy.RAISE).crash_now().wait()
            assert wg3.execute_on(0).on_error(ErrorPolicy.PRUNE).crash_now().wait() == [
                None
            ]
            assert wg3.execute_on(2).get_rank_and_world_size().wait() == [(2, 1)]
        finally:
            wg3.shutdown()

        # 4. AsyncChannelWork removes per-key chain entry before completing its future.
        w = AsyncChannelWork.__new__(AsyncChannelWork)
        w._ordered = True
        w._channel_key = f"f4_settle_{tag}:k0"
        w._work_id = f"w-f4-{tag}"
        w._future = concurrent.futures.Future()
        w._settled = False
        w._cancel_event = threading.Event()
        with AsyncChannelWork.lock:
            AsyncChannelWork.last_future_per_key[w._channel_key] = w._future
        seen_on_done: list[Any] = []
        w._future.add_done_callback(
            lambda _f: seen_on_done.append(
                AsyncChannelWork.last_future_per_key.get(w._channel_key)
            )
        )
        try:
            w._settle_result("ok")
            assert seen_on_done == [None]
        finally:
            with AsyncChannelWork.lock:
                AsyncChannelWork.last_future_per_key.pop(w._channel_key, None)

    def test_async_channel_locks_no_abba_deadlock_and_sync_idle_waits_for_reset(self):
        """AsyncChannelWork/AsyncChannelCommWork never AB-BA deadlock; sync waits for reset requeue."""
        from unittest import mock

        from torch.futures import Future

        from rlinf.scheduler.connection.async_work import (
            AsyncChannelCommWork,
            AsyncChannelWork,
            AsyncFuncWork,
        )

        # Stress concurrent _settle_exception (AsyncChannelWork.lock) vs
        # _store_channel_data (AsyncChannelCommWork.store_lock) across 100 iterations.
        for i in range(100):
            peer = (f"abba_ch_{i}", 0)
            req = AsyncChannelWork.__new__(AsyncChannelWork)
            req._channel_key = f"abba_ch_{i}:k"
            req._work_id = f"abba-{i}"
            req._ordered = False
            req._future = Future()
            req._settled = False
            req._cancel_event = threading.Event()
            req._prev_future = None
            req._pending_failure = None
            req._pending_cancel = False

            comm_work = AsyncFuncWork(lambda _i=i: (f"payload-{_i}", _i))
            comm = AsyncChannelCommWork(
                async_comm_work=comm_work,
                query_id=i,
                channel_actor=mock.Mock(),
                peer=peer,
                request_work=req,
            )
            barrier = threading.Barrier(2)
            t_req = threading.Thread(
                target=lambda: (
                    barrier.wait(),
                    req._settle_exception(RuntimeError("rpc failed")),
                ),
                daemon=True,
            )
            t_data = threading.Thread(
                target=lambda: (barrier.wait(), comm_work(None)),
                daemon=True,
            )
            t_req.start()
            t_data.start()
            t_req.join(timeout=5.0)
            t_data.join(timeout=5.0)
            assert not t_req.is_alive() and not t_data.is_alive(), (
                f"AB-BA deadlock detected on iteration {i}"
            )
            AsyncChannelCommWork.clear_peer_failure(peer)
            with AsyncChannelCommWork.store_lock:
                AsyncChannelCommWork.channel_data_store.pop(peer, None)
            del comm

        # _wait_for_sync_queue_idle must wait until reset_on_failure finishes requeuing.
        src = WorkerAddress("sync_wait_s", 0)
        dst = WorkerAddress("sync_wait_r", 0)
        cg = Connection(
            spec=None,
            name="pg_sync_wait_reset",
            worker_addresses=[src, dst],
            cur_worker_address=src,
            logger=logging.getLogger("test_sync_wait_reset"),
            start_work_queues=True,
        )

        try:
            async_ran = threading.Event()
            requeue_gate = threading.Event()
            requeue_reached = threading.Event()
            orig_requeue = cg._requeue_saved_work

            def _gated_requeue(*args, **kwargs):
                requeue_reached.set()
                requeue_gate.wait(timeout=5.0)
                return orig_requeue(*args, **kwargs)

            cg._requeue_saved_work = _gated_requeue

            w0 = AsyncFuncWork(
                lambda: (async_ran.set(), "ok")[1],
                should_retry=True,
                retry_exception=TransportError,
            )
            cg._watch_work(w0, "send", 0, is_async=True)
            with cg._queue_lock:
                cg._resetting_count = 1
                cg._pending_reset_enqueues[("_send_work_queues", 0)] = [(w0, 0, None)]

            sync_returned = threading.Event()
            t_sync = threading.Thread(
                target=lambda: (
                    cg._wait_for_sync_queue_idle("_send_work_queues", "send", 1),
                    sync_returned.set(),
                ),
                daemon=True,
            )
            t_sync.start()
            time.sleep(0.05)
            assert not sync_returned.is_set(), (
                "Sync path returned while reset_on_failure had pending requeued work"
            )
            with cg._queue_lock:
                cg._resetting_count = 0
                orig_requeue("_send_work_queues", "send", cg._send_work_queues, [[]])
            assert async_ran.wait(timeout=5.0)
            assert sync_returned.wait(timeout=5.0)
            assert w0.done()
        finally:
            requeue_gate.set()
            cg.reset_on_failure(peer_dead=True, recreate_queues=False)

    def test_worker_manager_child_auto_recovery_cascade_and_http_execute_on_guards(
        self, monkeypatch
    ):
        """WorkerManager cascades clear_auto_recovery to descendants; HTTP/execute_on/wait_up edge guards work."""
        from types import SimpleNamespace
        from unittest import mock

        from rlinf.scheduler.worker.worker_group import WorkerGroup

        # unregister_worker(clear_auto_recovery=True) and clear_worker_auto_recovery()
        # must both clear auto_recovery on child/descendant workers.
        monkeypatch.setattr(WorkerManager, "manager", WorkerManager.manager)
        wm = WorkerManager(start_liveness_thread=False)
        parent_addr = WorkerAddress("parent_grp", 0)
        child_addr = WorkerAddress("parent_grp", [0, 0])

        def _make_wi(addr: WorkerAddress, actor_name: str, uid: str) -> WorkerInfo:
            return WorkerInfo(
                address=addr,
                actor_name=actor_name,
                rank=0,
                group_world_size=1,
                cluster_node_rank=0,
                accelerator_type="NO_ACCEL",
                accelerator_model="",
                accelerator_rank=0,
                node_ip="127.0.0.1",
                node_port=0,
                available_accelerators=[],
                hardware_infos=[],
                unique_id=uid,
                auto_recovery=True,
            )

        parent_info = _make_wi(parent_addr, "parent_grp:0", "u-parent")
        child_info = _make_wi(child_addr, "parent_grp:0:0", "u-child")
        wm.register_worker(parent_addr, parent_info)
        wm.register_worker(child_addr, child_info)

        wm.unregister_worker(
            parent_addr, unique_id="u-parent", clear_auto_recovery=True
        )
        assert parent_info.alive is False and parent_info.auto_recovery is False
        assert child_info.alive is False and child_info.auto_recovery is False

        # Re-register and test clear_worker_auto_recovery() after dead unregister(clear_auto_recovery=False).
        parent_info2 = _make_wi(parent_addr, "parent_grp:0", "u-parent-2")
        child_info2 = _make_wi(child_addr, "parent_grp:0:0", "u-child-2")
        wm.register_worker(parent_addr, parent_info2)
        wm.register_worker(child_addr, child_info2)
        wm.unregister_worker(
            parent_addr, unique_id="u-parent-2", clear_auto_recovery=False
        )
        assert child_info2.alive is False and child_info2.auto_recovery is True
        wm.clear_worker_auto_recovery(parent_addr)
        assert parent_info2.auto_recovery is False
        assert child_info2.auto_recovery is False

        # HTTP target fencing & execute_on duplicate rank guard:
        wg = WorkerGroup(Worker, (), {})
        wg._worker_group_name = "http_guard_grp"
        wg._cluster = object()
        wg._http_registered_functions = {"ping": "ping"}
        wg._workers = [
            WorkerGroup.WorkerRank(
                worker=object(), rank=0, unique_id="new_uid", generation=None
            )
        ]
        with pytest.raises(ValueError, match="Duplicate rank"):
            wg.execute_on(0, 0)
        with pytest.raises(ValueError, match="Duplicate rank"):
            wg.execute_on(0).execute_on(0, 0)

        captured_http: list[dict] = []
        dead_prev_info = SimpleNamespace(unique_id="old_uid", generation=2, alive=False)
        with (
            mock.patch(
                "rlinf.scheduler.manager.WorkerManager.get_proxy",
                return_value=SimpleNamespace(get_worker_info=lambda _a: dead_prev_info),
            ),
            mock.patch.object(
                Worker,
                "dispatch_worker_cmd",
                side_effect=lambda **kw: captured_http.append(kw) or [],
            ),
        ):
            _, status = wg._handle_http_call({"function": "ping", "ranks": [0]})
        assert status == 200
        assert captured_http[0]["target_unique_ids"] == {
            WorkerAddress("http_guard_grp", 0): "new_uid"
        }
        assert captured_http[0]["target_generations"] is None

    def test_live_channel_close_fast_fail_async_put_fifo_and_non_owner_trace(
        self, cluster, tmp_path, monkeypatch
    ):
        """Live Ray tests for non-owner close fast-fail, async put FIFO, and non-owner close trace."""
        import uuid

        tag = uuid.uuid4().hex[:8]

        # Non-owner qsize() and concurrent in-flight gets fail fast after owner close()
        # without exhausting the global AsyncChannelWork._retry_executor pool.
        ch_name = f"ch_close_ff_{tag}"
        ch = Channel.create(ch_name, auto_recovery=True)
        wg = _DelayedRecoveryProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=f"ch_close_w_{tag}",
            failover=False,
        )
        started_file = str(tmp_path / f"gets_started_{tag}")
        try:
            assert wg.store_channel(ch).wait() == [True, True]
            gets_call = wg.execute_on(1).stored_channel_parallel_gets_and_pool_check(
                5, started_file, "k"
            )
            deadline = time.monotonic() + 10.0
            while not os.path.exists(started_file) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert os.path.exists(started_file)
            time.sleep(0.15)

            ch.close()
            status, elapsed, _ = (
                wg.execute_on(0).stored_channel_qsize_catch("k").wait()[0]
            )
            assert status == "raised"
            assert elapsed < 5.0, f"Non-owner qsize hung {elapsed:.2f}s after close"

            result = gets_call.wait()[0]
            assert len(result["outcomes"]) == 5
            assert all(o != "ok" for o in result["outcomes"])
            assert result["pool_ok"] is True, (
                "AsyncChannelWork._retry_executor was exhausted after owner close"
            )
        finally:
            Path(started_file).unlink(missing_ok=True)
            ch.close()
            wg.shutdown()

        # Two consecutive async puts across ChannelWorker crash recovery preserve FIFO order.
        fifo_name = f"ch_fifo_rec_{tag}"
        ch_fifo = Channel.create(fifo_name, maxsize=1, auto_recovery=True)
        wg_fifo = _DelayedRecoveryProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=f"ch_fifo_w_{tag}",
            failover=False,
        )
        try:
            got = wg_fifo.channel_two_async_puts_across_crash(
                ch_fifo, fifo_name, "k"
            ).wait()[0]
            assert got == ["item1", "item2"], f"FIFO corrupted across recovery: {got}"
        finally:
            ch_fifo.close()
            wg_fifo.shutdown()

        # Non-owner Channel.close() must not emit ch_close or trigger CH-1/CH-3.
        trace_path = str(tmp_path / f"non_owner_close_{tag}.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)
        ch_owner = Channel.create(f"ch_trace_{tag}", auto_recovery=True)
        ch_conn = Channel.connect(f"ch_trace_{tag}", current_worker=None)
        try:
            ch_conn.close()
            records = load_scheduler_trace(trace_path)
            assert not any(r["event"] == "ch_close" for r in records)
        finally:
            ch_owner.close()
        validate_scheduler_trace(load_scheduler_trace(trace_path))

    def test_live_control_plane_canonical_regressions(self, cluster, tmp_path):
        """Live Ray tests for post-shutdown scale_up, lookup liveness, isolated recovery, rollback refresh, error_msg, and abort epoch advance."""
        import uuid
        from unittest import mock

        import ray

        from rlinf.scheduler.worker.worker_group import WorkerGroup

        tag = uuid.uuid4().hex[:8]

        # scale_up() after shutdown() raises RuntimeError instead of leaking actors.
        wg_sd = _DelayedRecoveryProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=f"su_after_sd_{tag}",
            failover=False,
        )
        wg_sd.shutdown()
        with pytest.raises(RuntimeError, match="after shutdown"):
            wg_sd.scale_up(NodePlacementStrategy([0]))

        # from_group_name() does not hang if a rank disappears mid-lookup.
        fg_name = f"from_grp_gone_{tag}"
        wg_fg = _DelayedRecoveryProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=fg_name,
            failover=False,
        )
        try:
            orig_get_actor = ray.get_actor
            scaled_once = [False]

            def _scale_rank1_mid_lookup(name, *args, **kwargs):
                if name.endswith(":1") and not scaled_once[0]:
                    scaled_once[0] = True
                    wg_fg.scale_down([1], force=True)
                return orig_get_actor(name, *args, **kwargs)

            with mock.patch("ray.get_actor", side_effect=_scale_rank1_mid_lookup):
                looked = WorkerGroup.from_group_name(
                    _DelayedRecoveryProbeWorker, fg_name
                )
            assert [w.rank for w in looked._workers] == [0]
            assert looked._is_owner is False
        finally:
            wg_fg.shutdown()

        # Multi-rank recovery with partial __init__ failure keeps healthy rank alive.
        fail_file = str(tmp_path / f"fail_rank_{tag}")
        wg_rec = _DelayedRecoveryProbeWorker.create_group(None, fail_file).launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=f"partial_rec_{tag}",
            max_restarts=1,
            max_func_retries=1,
            failover=False,
        )
        try:
            Path(fail_file).write_text("1", encoding="utf-8")
            wg_rec._scale_down_if_active([0, 1], force=True, clear_auto_recovery=False)
            recovered = wg_rec._recover_failed_workers([0, 1])
            assert recovered == [0]
            assert wg_rec._active_ranks() == [0]
            assert wg_rec.get_rank_and_world_size().wait() == [(0, 1)]
        finally:
            Path(fail_file).unlink(missing_ok=True)
            wg_rec.shutdown()

        # scale_up rollback after partial update_state restores _world_size/_group_size
        #       and surviving workers' world_size.
        wg_rb = _DelayedRecoveryProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=f"rb_ws_{tag}",
            failover=False,
        )
        try:
            orig_dispatch = wg_rb._dispatch_update_state
            failed_once = [False]

            def _partial_fail_dispatch(workers, world_size):
                resps = orig_dispatch(workers, world_size)
                if world_size == 3 and not failed_once[0]:
                    failed_once[0] = True
                    # Simulate rank 1 failing after rank 0 already applied world_size=3.
                    for r in resps:
                        if r.rank == 1:
                            r.success = False
                            r.error = "simulated rank 1 update_state error"
                return resps

            wg_rb._dispatch_update_state = _partial_fail_dispatch
            with pytest.raises(RuntimeError, match="update_state failed"):
                wg_rb.scale_up(NodePlacementStrategy([0]))
            assert wg_rb._active_ranks() == [0, 1]
            assert wg_rb._world_size == 2
            assert wg_rb._group_size == 2
            assert sorted(wg_rb.get_rank_and_world_size().wait()) == [(0, 2), (1, 2)]
        finally:
            wg_rb.shutdown()

        # _wait_for_worker_up preserves error_msg in str(RayActorError).
        wg_msg = _DelayedRecoveryProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0]),
            name=f"err_msg_{tag}",
            failover=False,
        )
        try:
            from rlinf.scheduler.manager import WorkerManager

            pid = wg_msg.get_pid().wait()[0]
            os.kill(pid, signal.SIGKILL)
            wm = WorkerManager.get_proxy()
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                info = wm.get_worker_info(WorkerAddress(f"err_msg_{tag}", 0))
                if info is not None and not info.alive:
                    break
                time.sleep(0.05)
            with pytest.raises(ray.exceptions.RayActorError) as exc_info:
                wg_msg._wait_for_worker_up(probe_actors=False)
            assert f"err_msg_{tag}" in str(exc_info.value)
        finally:
            wg_msg.shutdown()

        # Non-master abort_local() on an initialized connection advances ConnectionManager
        # epoch during _ensure_initialized() so reconnect cannot hang on the completed epoch.
        wg_p2p = _DelayedRecoveryProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=f"abort_epoch_{tag}",
            failover=False,
        )
        try:
            recv_h = wg_p2p.execute_on(1).recv_obj_catch(f"abort_epoch_{tag}", 0)
            assert wg_p2p.execute_on(0).send_obj(
                f"abort_epoch_{tag}", 1, "warm"
            ).wait() == ["ok"]
            assert recv_h.wait()[0][0] == "returned"

            epoch_before, epoch_after = (
                wg_p2p.execute_on(1)
                .abort_peer_group_and_check_epoch(f"abort_epoch_{tag}", 0)
                .wait()[0]
            )
            assert epoch_after == epoch_before + 1
        finally:
            wg_p2p.shutdown()

    def test_concurrent_shutdown_waits_and_stale_prune_isolation(self, monkeypatch):
        """Concurrent shutdown waits for teardown and stale PRUNE/RAISE failures cannot poison replacement ranks."""
        from unittest import mock

        from rlinf.scheduler.worker.worker_group import (
            WorkerGroup,
        )

        # Concurrent shutdown() waits for teardown and cannot AB-BA deadlock with _dispatch().
        wg = WorkerGroup(Worker, (), {})
        wg._worker_group_name = "shutdown_lock_grp"
        wg._cluster = object()
        wg._placements_by_rank = {0: object()}
        wg._workers = [WorkerGroup.WorkerRank(worker=object(), rank=0, unique_id="u0")]
        teardown_entered = threading.Event()
        teardown_release = threading.Event()
        teardown_finished = threading.Event()

        def _slow_shutdown(_worker_info, **_kwargs):
            teardown_entered.set()
            teardown_release.wait(timeout=5.0)
            teardown_finished.set()

        wg._shutdown_worker = _slow_shutdown
        wg._clear_dead_ranks_auto_recovery = lambda _ranks: None

        with mock.patch(
            "rlinf.scheduler.worker.worker_group.ray.is_initialized",
            return_value=True,
        ):
            t1 = threading.Thread(target=wg.shutdown, daemon=True)
            t1.start()
            assert teardown_entered.wait(timeout=5.0)

            second_returned = threading.Event()

            def _second_shutdown():
                wg.shutdown()
                second_returned.set()

            t2 = threading.Thread(target=_second_shutdown, daemon=True)
            t2.start()
            # Concurrent shutdown must wait for the first teardown rather than returning early.
            assert not second_returned.wait(timeout=0.05)
            # Concurrent _active_ranks / _snapshot_pending_recovery_ranks must never AB-BA deadlock.
            assert wg._active_ranks() == []
            teardown_release.set()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)
        assert not t1.is_alive() and not t2.is_alive()
        assert teardown_finished.is_set() and second_returned.is_set()

    def test_stale_prune_and_raise_fencing_preserve_replacement_rank(self, monkeypatch):
        """Stale PRUNE/RAISE failures after replacement cannot poison sibling calls or WorkerManager."""
        from unittest import mock

        from rlinf.scheduler.worker.worker_group import (
            CallRecoveryState,
            ErrorPolicy,
            WorkerGroup,
            WorkerGroupFuncResult,
        )

        wg2 = WorkerGroup(Worker, (), {})
        wg2._worker_group_name = "stale_prune_grp"
        wg2._cluster = None
        w1 = object()
        w2 = object()
        wg2._workers = [WorkerGroup.WorkerRank(worker=w2, rank=1, unique_id="u2")]
        sibling = WorkerGroupFuncResult.__new__(WorkerGroupFuncResult)
        sibling._call_id = "sib-1"
        sibling._target_ranks = [1]
        sibling._recovery = CallRecoveryState([1], max_restarts=0, max_func_retries=0)
        sibling._state_lock = threading.RLock()
        sibling._replay_condition = threading.Condition(sibling._state_lock)
        sibling._worker_group = wg2
        wg2._register_inflight_result(sibling)

        stale_ref = object()
        with (
            mock.patch(
                "rlinf.scheduler.worker.worker_group.ray.wait",
                return_value=([stale_ref], []),
            ),
            mock.patch(
                "rlinf.scheduler.worker.worker_group.ray.get",
                side_effect=RuntimeError("old actor W1 died"),
            ),
        ):
            r_stale = WorkerGroupFuncResult(
                wg2,
                {1: stale_ref},
                "work",
                "Worker",
                [1],
                (),
                {},
                0,
                0,
                failover=False,
                dispatched_workers={1: w1},
                on_error=ErrorPolicy.PRUNE,
            )
            assert r_stale.wait() == [None]
        assert 1 not in wg2._cancelled_recovery_ranks
        assert 1 not in sibling._recovery.cancelled_ranks
        assert wg2._active_ranks() == [1]

        # 3. _unregister_dead_rank_on_raise skips WorkerManager when rank already removed.
        monkeypatch.setattr(WorkerManager, "manager", WorkerManager.manager)
        wm = WorkerManager(start_liveness_thread=False)
        addr = WorkerAddress("raise_fence_grp", 0)
        w2_info = WorkerInfo(
            address=addr,
            actor_name="raise_fence_grp:0",
            rank=0,
            group_world_size=1,
            cluster_node_rank=0,
            accelerator_type="NO_ACCEL",
            accelerator_model="",
            accelerator_rank=0,
            node_ip="127.0.0.1",
            node_port=0,
            available_accelerators=[],
            hardware_infos=[],
            unique_id="uid-w2",
            auto_recovery=True,
        )
        wm.register_worker(addr, w2_info)
        wg3 = WorkerGroup(Worker, (), {})
        wg3._worker_group_name = "raise_fence_grp"
        wg3._cluster = object()
        wg3._workers = []
        with mock.patch.object(WorkerManager, "get_proxy", return_value=wm):
            wg3._unregister_dead_rank_on_raise(0, expected_worker=w1)
        assert w2_info.alive is True and w2_info.auto_recovery is True

    def test_wedged_queue_timeout_settles_before_replacement_comm_id(
        self, monkeypatch, tmp_path
    ):
        """Wedged queue timeout settles comm_id=0 before replacement runs comm_id=1 and sync wait aborts promptly."""
        from unittest import mock

        from rlinf.scheduler.connection.async_work import AsyncFuncWork

        trace_path = str(tmp_path / "bf1_trace.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)
        cg = Connection(
            spec=None,
            name="cg-bf1",
            worker_addresses=[WorkerAddress("w", 0), WorkerAddress("w", 1)],
            cur_worker_address=WorkerAddress("w", 0),
            logger=mock.Mock(),
            start_work_queues=True,
        )

        # CO-1 ordering across wedged queue timeout + concurrently pending comm_id=1.
        w0_started = threading.Event()
        w0_release = threading.Event()
        settled_order: list[tuple[str, str]] = []

        def _stuck_w0(_work):
            w0_started.set()
            w0_release.wait(timeout=5.0)
            return "w0_late"

        w0 = AsyncFuncWork(
            lambda work: cg._run_guarded("send", _stuck_w0, work), pass_self=True
        )
        w1 = AsyncFuncWork(
            lambda work: cg._run_guarded("send", lambda _w: "w1_ok", work),
            pass_self=True,
        )
        w1_cb_done = threading.Event()

        def _record_done(label: str):
            def _cb(fut):
                try:
                    fut.wait()
                except Exception:
                    settled_order.append((label, "err"))
                else:
                    settled_order.append((label, "ok"))
                if label == "w1":
                    w1_cb_done.set()

            return _cb

        w0.add_done_callback(_record_done("w0"))
        w1.add_done_callback(_record_done("w1"))
        cg._watch_work(w0, "send", 0, is_async=True)
        cg._watch_work(w1, "send", 1, is_async=True)
        cg._enqueue_async_work("_send_work_queues", "send", w0, 0, None)
        assert w0_started.wait(timeout=5.0)
        cg._send_work_queues[0].begin_shutdown()
        cg._enqueue_async_work("_send_work_queues", "send", w1, 1, None)
        cg.reset_on_failure(drain_timeout=0.05, peer_dead=True, recreate_queues=True)
        assert w1.wait() == "w1_ok"
        assert w1_cb_done.wait(timeout=5.0)
        w0_release.set()
        assert settled_order == [("w0", "err"), ("w1", "ok")]
        validate_scheduler_trace(load_scheduler_trace(trace_path))

        # Detached settled work blocked on _init_lock must not touch replacement transport.
        new_pg = mock.Mock(is_initialized=True, is_aborted=False)
        detached_exc: list[BaseException] = []
        r0_waiting = threading.Event()
        r0_work = AsyncFuncWork(lambda: None)

        def _detached_recv():
            try:
                with cg._bind_active_work(r0_work):
                    r0_waiting.set()
                    cg._ensure_initialized()
                    cg._get_ready_transport().recv()
            except BaseException as exc:
                detached_exc.append(exc)

        with cg._init_lock:
            t_det = threading.Thread(target=_detached_recv, daemon=True)
            t_det.start()
            assert r0_waiting.wait(timeout=5.0)
            time.sleep(0.05)
            r0_work._fail_done(TransportError("timed out"))
            with cg._lock:
                with cg._state_trace_lock:
                    cg._transport = new_pg
                    cg._initialized_epoch = 1
        t_det.join(timeout=5.0)
        assert not t_det.is_alive()
        assert len(detached_exc) == 1 and isinstance(detached_exc[0], TransportError)
        new_pg.recv.assert_not_called()
        cg.reset_on_failure(drain_timeout=1.0, peer_dead=True, recreate_queues=False)

    def test_sync_queue_idle_wait_aborts_promptly_on_abort_event(self):
        """_wait_for_sync_queue_idle aborts promptly with TransportError when _aborted_event is set."""
        from unittest import mock

        from rlinf.scheduler.connection.async_work import AsyncFuncWork

        cg = Connection(
            spec=None,
            name="cg-sync-abort",
            worker_addresses=[WorkerAddress("w", 0), WorkerAddress("w", 1)],
            cur_worker_address=WorkerAddress("w", 0),
            logger=mock.Mock(),
            start_work_queues=True,
        )
        busy_started = threading.Event()
        busy_release = threading.Event()
        busy_work = AsyncFuncWork(
            lambda: (busy_started.set(), busy_release.wait(timeout=5.0))
        )
        cg._enqueue_async_work("_send_work_queues", "send", busy_work, 2, None)
        assert busy_started.wait(timeout=5.0)
        sync_exc: list[BaseException] = []

        def _sync_waiter():
            try:
                cg._wait_for_sync_queue_idle("_send_work_queues", "send", 2)
            except BaseException as exc:
                sync_exc.append(exc)

        t_sync = threading.Thread(target=_sync_waiter, daemon=True)
        t_sync.start()
        time.sleep(0.03)
        cg._aborted_event.set()
        t_sync.join(timeout=2.0)
        busy_release.set()
        assert not t_sync.is_alive()
        assert len(sync_exc) == 1 and isinstance(sync_exc[0], TransportError)
        cg.reset_on_failure(drain_timeout=1.0, peer_dead=True, recreate_queues=False)

    def test_saturated_retry_executor_does_not_starve_healthy_channel(self):
        """Saturated _retry_executor on a dead channel must not starve chained puts on a healthy channel."""
        from concurrent.futures import Future as ConcurrentFuture
        from unittest import mock

        from rlinf.scheduler.connection.async_work import AsyncChannelWork

        block_recovery = threading.Event()
        recovery_entered = threading.Barrier(5)

        class _DeadRef:
            def future(self):
                fut = ConcurrentFuture()
                fut.set_exception(RuntimeError("The actor is dead"))
                return fut

        dead_actor = mock.Mock()
        dead_actor.get.remote.side_effect = lambda *_a, **_kw: _DeadRef()

        def _blocking_getter():
            recovery_entered.wait(timeout=5.0)
            block_recovery.wait(timeout=5.0)
            raise RuntimeError("stop retry")

        dead_works = [
            AsyncChannelWork(
                "ch_dead_iso",
                f"k{i}",
                dead_actor,
                "get",
                channel_actor_getter=_blocking_getter,
                retry_interval_s=0.0,
                ordered=False,
            )
            for i in range(4)
        ]
        recovery_entered.wait(timeout=5.0)

        hw1_fut = ConcurrentFuture()
        hw2_fut = ConcurrentFuture()
        hw2_fut.set_result("v2")

        class _FutureRef:
            def __init__(self, fut):
                self._fut = fut

            def future(self):
                return self._fut

        healthy_actor = mock.Mock()
        healthy_actor.put.remote.side_effect = lambda val: (
            _FutureRef(hw1_fut) if val == "v1" else _FutureRef(hw2_fut)
        )
        on_exec_calls: list[int] = []
        hw1 = AsyncChannelWork(
            "ch_healthy_iso",
            "k",
            healthy_actor,
            "put",
            "v1",
            on_execute=lambda _w: on_exec_calls.append(1),
            ordered=True,
        )
        hw2 = AsyncChannelWork(
            "ch_healthy_iso",
            "k",
            healthy_actor,
            "put",
            "v2",
            on_execute=lambda _w: on_exec_calls.append(2),
            ordered=True,
        )
        try:
            hw1_fut.set_result("v1")
            assert hw1.wait() == "v1"
            done_hw2 = threading.Event()
            hw2.add_done_callback(lambda _f: done_hw2.set())
            assert done_hw2.wait(timeout=2.0), (
                "Chained healthy put starved by retry pool"
            )
            assert hw2.wait() == "v2"
            assert on_exec_calls == [1, 2]
        finally:
            block_recovery.set()
            for dw in dead_works:
                with pytest.raises(RuntimeError):
                    dw.wait()

    def test_cold_gen1_and_abort_for_dead_peer_membership_fencing(self):
        """Cold gen-1 skips fence_sender, retry preserves _next_work, and abort_for_dead_peer checks membership."""
        from types import SimpleNamespace
        from unittest import mock

        from rlinf.scheduler.channel.channel_worker import ChannelWorker
        from rlinf.scheduler.connection.async_work import AsyncFuncWork

        cw_gen1 = ChannelWorker.__new__(ChannelWorker)
        cw_gen1._group_name = "ch_gen1"
        cw_gen1._rank = 0
        cw_gen1._generation_fence_lock = threading.Lock()
        cw_gen1._min_valid_generation_by_sender = {}
        cw_gen1._inflight_put_recvs = {}
        cw_gen1._worker_manager = SimpleNamespace(get_min_valid_generation=lambda _a: 1)
        cw_gen1.fence_sender = mock.Mock()
        cw_gen1._teardown_fenced_sender_groups = mock.Mock()
        src_gen1 = WorkerAddress("healthy_sender", 0)
        cw_gen1._validate_sender_generation(src_gen1, 1)
        cw_gen1.fence_sender.assert_not_called()
        cw_gen1._teardown_fenced_sender_groups.assert_not_called()
        assert cw_gen1._min_valid_generation_by_sender[src_gen1] == 1

        fw1 = AsyncFuncWork(lambda: "ok")
        fw2 = fw1.then(lambda _r: "next")
        fw1._reset_for_retry()
        assert fw1.get_next_work() is fw2
        assert fw1.get_last_work() is fw2

        # 7. abort_for_dead_peer(dead_addr, None) checks membership before aborting healthy sub-connections.
        w0_addr = WorkerAddress("oob_g", 0)
        w1_addr = WorkerAddress("oob_g", 1)
        w2_addr = WorkerAddress("oob_g", 2)
        healthy_sub = Connection(
            spec=None,
            name="cg-oob_g:0-oob_g:2",
            worker_addresses=[w0_addr, w2_addr],
            cur_worker_address=w0_addr,
            logger=mock.Mock(),
            start_work_queues=False,
        )
        healthy_sub._initialized_epoch = 0
        healthy_sub._transport = mock.Mock()
        healthy_sub._spec = SimpleNamespace(
            peers=[
                SimpleNamespace(address=w0_addr, unique_id="u0"),
                SimpleNamespace(address=w2_addr, unique_id="u2"),
            ]
        )

        parent_cg = Connection(
            spec=None,
            name="cg-oob_g:0-oob_g:1-oob_g:2",
            worker_addresses=[w0_addr, w1_addr, w2_addr],
            cur_worker_address=w0_addr,
            logger=mock.Mock(),
            start_work_queues=False,
        )
        parent_cg._initialized_epoch = 0
        parent_cg._transport = mock.Mock()
        parent_cg._spec = SimpleNamespace(
            peers=[
                SimpleNamespace(address=w0_addr, unique_id="u0"),
                SimpleNamespace(address=w1_addr, unique_id="u1"),
                SimpleNamespace(address=w2_addr, unique_id="u2"),
            ]
        )
        parent_cg._diff_dev_broadcast_sub_connections = {2: (healthy_sub, 0)}

        # 7. abort_for_dead_peer(dead_addr, None) rejects unrelated top-level connections,
        #    while cascading abort_local to cached child sub-connections when the parent matches.
        assert healthy_sub.abort_for_dead_peer(w1_addr, None) == []
        assert not healthy_sub._aborted_event.is_set()
        healthy_sub._transport.abort.assert_not_called()

        assert parent_cg.abort_for_dead_peer(w1_addr, None) == [parent_cg, healthy_sub]
        parent_cg._transport.abort.assert_called_once()
        assert healthy_sub._aborted_event.is_set()
        healthy_sub._transport.abort.assert_called_once()

    def test_concurrent_scale_down_vs_scale_up_pending_recovery_fencing(self):
        """Concurrent scale_down vs scale_up preserves _pending_recovery_ranks linearizability."""
        from types import SimpleNamespace
        from unittest import mock

        from rlinf.scheduler.worker.worker_group import WorkerGroup

        wg_race = WorkerGroup(Worker, (), {})
        wg_race._worker_group_name = "sd_su_linear"
        wg_race._cluster = object()
        wg_race._isolate_gpu = False
        wg_race._workers = [
            WorkerGroup.WorkerRank(worker=object(), rank=0, unique_id="u0")
        ]
        wg_race._pending_recovery_ranks.add(1)
        wg_race._placements_by_rank = {0: object(), 1: object()}
        wg_race.sync_worker_state = mock.Mock(return_value=[])
        wg_race.update_state = mock.Mock()
        wg_race._wait_for_worker_up = mock.Mock()
        wg_race._clear_dead_ranks_auto_recovery = mock.Mock()
        killed_ranks: list[int] = []
        wg_race._shutdown_workers = lambda ws, **_kw: killed_ranks.extend(
            w.rank for w in ws
        )

        def _fake_launch_placements(placements, sync_all_workers=True):
            del sync_all_workers
            with wg_race._membership_lock:
                for p in placements:
                    wg_race._workers.append(
                        WorkerGroup.WorkerRank(
                            worker=object(), rank=p.rank, unique_id=f"u{p.rank}"
                        )
                    )

        wg_race._launch_placements = _fake_launch_placements
        fake_wm = SimpleNamespace(get_group_registered_ranks=lambda _name: [0, 1])
        fake_strategy = SimpleNamespace(
            get_placement=lambda *_a, **_kw: [
                SimpleNamespace(rank=0, cluster_node_rank=0)
            ]
        )
        # Hold _lifecycle_lock while scale_down([1]) validates and blocks before _lifecycle_lock;
        # scale_up(1) then acquires _lifecycle_lock first while rank 1 is still reserved in
        # _pending_recovery_ranks, so scale_up allocates rank 2 and scale_down never kills it.
        su_returned: list[int] = []
        with mock.patch.object(WorkerManager, "get_proxy", return_value=fake_wm):
            with wg_race._lifecycle_lock:
                t_sd = threading.Thread(
                    target=lambda: wg_race.scale_down([1], force=True), daemon=True
                )
                t_sd.start()
                deadline = time.monotonic() + 5.0
                while (
                    1 not in wg_race._cancelled_recovery_ranks
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.005)
                assert 1 in wg_race._pending_recovery_ranks
                su_returned.extend(wg_race.scale_up(fake_strategy))
            t_sd.join(timeout=5.0)
        assert not t_sd.is_alive()
        assert su_returned == [2]
        assert killed_ranks == []
        assert wg_race._active_ranks() == [0, 2]

    def test_channel_abort_send_wraps_remote_error_as_transport_error(self):
        """Channel._abort_send_on_put_error wraps raw remote errors as TransportError without poisoning direction."""
        from types import SimpleNamespace
        from unittest import mock

        from rlinf.scheduler.channel.channel import Channel
        from rlinf.scheduler.connection.async_work import AsyncFuncWork

        ch_group = Connection(
            spec=None,
            name="cg-ch_poison:0-w_sender:0",
            worker_addresses=[
                WorkerAddress("ch_poison", 0),
                WorkerAddress("w_sender", 0),
            ],
            cur_worker_address=WorkerAddress("w_sender", 0),
            logger=mock.Mock(),
            start_work_queues=False,
        )
        ch_group.abort_local = mock.Mock()
        send_work = AsyncFuncWork(lambda: None)
        ch_group._watch_work(send_work, "send", 0, is_async=True)

        fake_put_work = AsyncFuncWork(lambda: None)
        ch_obj = Channel.__new__(Channel)
        ch_obj._channel_name = "ch_poison"
        ch_obj._current_worker = SimpleNamespace(
            worker_address=WorkerAddress("w_sender", 0),
            abort_peer_connection=lambda _addr, reason="": ch_group.abort_local(
                reason=reason
            ),
        )
        ch_obj._abort_send_on_put_error(fake_put_work, [send_work], target_rank=0)
        fake_put_work._fail_done(ValueError("collector rejected payload"))
        with pytest.raises(TransportError, match="collector rejected payload"):
            send_work.wait()
        assert ch_group._direction_failures["send"] is None
        ch_group.abort_local.assert_called_once()

    def test_parent_death_cascades_abort_to_cached_broadcast_subconns(self):
        """Parent death cascades abort and CAS-unregister to cached child broadcast sub-connections."""
        from types import SimpleNamespace
        from unittest import mock

        from rlinf.scheduler.worker.worker_group import WorkerGroup

        w0 = WorkerAddress("hb_grp", 0)
        w1 = WorkerAddress("hb_grp", 1)
        w2 = WorkerAddress("hb_grp", 2)

        def _make_stub_conn(name: str, members: list[WorkerAddress], epoch: int):
            g = Connection(
                spec=None,
                name=name,
                worker_addresses=list(members),
                cur_worker_address=w1,
                logger=mock.Mock(),
                start_work_queues=False,
            )
            g._spec = SimpleNamespace(
                name=name,
                peers=[
                    SimpleNamespace(address=a, unique_id=f"u-{a.rank}") for a in members
                ],
            )
            g._transport = mock.Mock()
            g._initialized_epoch = epoch
            return g

        parent_hb = _make_stub_conn("cg-hb_parent", [w0, w1, w2], epoch=0)
        child_hb = _make_stub_conn("cg-hb_child_12", [w1, w2], epoch=2)
        parent_hb._ipc_sub_connections[(1, 2)] = child_hb
        assert parent_hb.abort_for_dead_peer(w0, "u-0") == [parent_hb, child_hb]
        parent_hb._transport.abort.assert_called_once()
        child_hb._transport.abort.assert_called_once()
        assert child_hb._aborted_event.is_set()

        fake_worker = Worker.__new__(Worker)
        fake_worker._comm_lock = threading.Lock()
        fake_worker._death_handler_lock = threading.Lock()
        fake_worker._pending_death_peers = {}
        fake_worker._handled_dead_unique_ids = {}
        fake_worker._logger = mock.Mock()
        fake_worker._stacklevel = 2
        reset_calls: list[tuple[str, bool]] = []
        fake_worker._rendezvous = SimpleNamespace(
            snapshot_local_connections=lambda: [
                (parent_hb.name, parent_hb),
                (child_hb.name, child_hb),
            ],
            reset_local_connection=lambda name, peer_dead=False: reset_calls.append(
                (name, peer_dead)
            ),
        )
        fake_conn_mgr = mock.Mock()
        with mock.patch(
            "rlinf.scheduler.manager.ConnectionManager.get_proxy",
            return_value=fake_conn_mgr,
        ):
            fake_worker.on_concerned_worker_death(w0, dead_unique_id="u-0")
        fake_conn_mgr.unregister_connection_if_stale.assert_called_once_with(
            "cg-hb_parent", w0, "u-0"
        )
        fake_conn_mgr.unregister_connection.assert_called_once_with(
            "cg-hb_child_12", expected_epoch=2
        )
        assert reset_calls == [("cg-hb_parent", True), ("cg-hb_child_12", True)]

        # 11. Stale scale_down must not clear _pending_recovery_ranks for a rank
        #     already reclaimed by a concurrent scale_up.
        wg_stale = WorkerGroup(Worker, (), {})
        wg_stale._worker_group_name = "wg_stale_pending"
        wg_stale._is_owner = True
        wg_stale._workers = [
            WorkerGroup.WorkerRank(worker=mock.Mock(), rank=0, unique_id="u0")
        ]
        wg_stale._placements_by_rank = {0: SimpleNamespace(rank=0, cluster_node_rank=0)}
        wg_stale._pending_recovery_ranks = {1}
        wg_stale._cancelled_recovery_ranks = set()
        wg_stale.sync_worker_state = lambda force=False: []
        wg_stale._clear_dead_ranks_auto_recovery = lambda ranks: None
        with wg_stale._lifecycle_lock:
            t_stale_sd = threading.Thread(
                target=lambda: wg_stale.scale_down([1], force=True), daemon=True
            )
            t_stale_sd.start()
            deadline = time.monotonic() + 5.0
            while (
                1 not in wg_stale._cancelled_recovery_ranks
                and time.monotonic() < deadline
            ):
                time.sleep(0.005)
            with wg_stale._recovery_state_lock:
                wg_stale._cancelled_recovery_ranks.discard(1)
                wg_stale._pending_recovery_ranks.add(1)
        t_stale_sd.join(timeout=5.0)
        assert not t_stale_sd.is_alive()
        assert 1 in wg_stale._pending_recovery_ranks

    def test_rendezvous_connect_store_aborts_promptly_on_wait_slice(self):
        """ClusterRendezvous.connect_store aborts promptly on abort_event and fails fast on DistNetworkError."""
        from datetime import timedelta as _timedelta

        import torch.distributed as _dist

        from rlinf.scheduler import ClusterRendezvous, ConnectionSpec, PeerSpec

        w0 = WorkerAddress("hb_grp", 0)
        w1 = WorkerAddress("hb_grp", 1)
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]
        sock.close()

        slice_spec = ConnectionSpec(
            name="cg_tcp_slice",
            peers=(
                PeerSpec(rank=0, name="hb_grp:0", ip="127.0.0.1", address=w0),
                PeerSpec(rank=1, name="hb_grp:1", ip="127.0.0.1", address=w1),
            ),
            master_addr="127.0.0.1",
            master_port=closed_port,
        )
        abort_ev1 = threading.Event()
        t_abort1 = threading.Timer(0.15, abort_ev1.set)
        t_abort1.start()
        t0_tcp = time.monotonic()
        try:
            with pytest.raises(TransportError):
                ClusterRendezvous.connect_store(
                    spec=slice_spec,
                    store=None,
                    master_port=closed_port,
                    connect_timeout=_timedelta(seconds=30.0),
                    abort_event=abort_ev1,
                )
        finally:
            t_abort1.cancel()
        assert time.monotonic() - t0_tcp < 4.0

        # Same check for store.wait(["__rlinf_init_ready__"]) when rank 0 waits on dead rank 1.
        master_store = _dist.TCPStore(
            host_name="127.0.0.1",
            port=0,
            world_size=2,
            is_master=True,
            timeout=_timedelta(seconds=30.0),
            wait_for_workers=False,
        )
        abort_ev2 = threading.Event()
        t_abort2 = threading.Timer(0.15, abort_ev2.set)
        t_abort2.start()
        t0_wait = time.monotonic()
        try:
            with pytest.raises(TransportError):
                ClusterRendezvous.connect_store(
                    spec=slice_spec,
                    store=master_store,
                    master_port=int(master_store.port),
                    connect_timeout=_timedelta(seconds=30.0),
                    abort_event=abort_ev2,
                )
        finally:
            t_abort2.cancel()
            del master_store
        assert time.monotonic() - t0_wait < 4.0

        # Broken TCPStore socket during store.wait (DistNetworkError) must fail immediately
        # without spinning in the slice loop.
        wait_calls = 0

        class _BrokenWaitStore:
            def add(self, _k, _v):
                return 1

            def set(self, _k, _v):
                return None

            def set_timeout(self, _t):
                return None

            def wait(self, _keys, _timeout):
                nonlocal wait_calls
                wait_calls += 1
                raise _dist.DistNetworkError("Connection was likely closed")

        with pytest.raises(
            _dist.DistNetworkError, match="Connection was likely closed"
        ):
            ClusterRendezvous.connect_store(
                spec=slice_spec,
                store=_BrokenWaitStore(),  # type: ignore[arg-type]
                master_port=closed_port,
                connect_timeout=_timedelta(seconds=30.0),
                abort_event=threading.Event(),
            )
        assert wait_calls == 1

    def test_live_recovery_rollback_prekill_unregister_and_non_owner_policy(
        self, cluster, monkeypatch, tmp_path
    ):
        """Live Ray & RV tests for AR-6 recovery rollback, T1/T2 pre-reg unregister, AR-5 non-owner policy, and AR-4 shutdown snapshot."""
        import uuid

        import ray

        from rlinf.scheduler import ErrorPolicy, WorkerGroupFuncExecutionError
        from rlinf.scheduler.worker.worker_group import WorkerGroup

        tag = uuid.uuid4().hex[:8]
        trace_path = str(tmp_path / f"recovery_policy_trace_{tag}.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        # Failed replacement __init__ during auto-recovery emits scale_up_rollback before pruning (AR-6).
        fail_file = tmp_path / f"fail_rank_{tag}.txt"
        wg_ar6 = _DelayedRecoveryProbeWorker.create_group(
            fail_rank_file=str(fail_file)
        ).launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=f"live_ar6_{tag}",
            max_restarts=1,
            max_func_retries=1,
            failover=False,
        )
        try:
            fail_file.write_text("1", encoding="utf-8")
            with pytest.raises(WorkerGroupFuncExecutionError):
                wg_ar6.fail_on_rank_one("ar6").wait()
        finally:
            wg_ar6.shutdown()

        # unregister_worker(addr, unique_id=uid) on an unregistered slot is a no-op so later register_worker keeps T1/T2 intact.
        monkeypatch.setattr(WorkerManager, "manager", WorkerManager.manager)
        wm = WorkerManager(start_liveness_thread=False)
        addr_f2 = WorkerAddress(f"prekill_{tag}", 0)
        assert (
            wm.unregister_worker(
                addr_f2, unique_id="u-prekill", clear_auto_recovery=True
            )
            is None
        )
        info_f2 = WorkerInfo(
            address=addr_f2,
            actor_name=f"prekill_{tag}:0",
            rank=0,
            group_world_size=1,
            cluster_node_rank=0,
            accelerator_type="NO_ACCEL",
            accelerator_model="",
            accelerator_rank=0,
            node_ip="127.0.0.1",
            node_port=0,
            available_accelerators=[],
            hardware_infos=[],
            unique_id="u-prekill",
            auto_recovery=True,
        )
        wm.register_worker(addr_f2, info_f2)
        assert info_f2.alive is True and info_f2.generation == 1
        wm.unregister_worker(addr_f2, unique_id="u-prekill", clear_auto_recovery=True)
        assert info_f2.alive is False

        # Unpickled non-owner failover=False handles reject explicit PRUNE and normalize implicit calls to RAISE (AR-5).
        wg_prune = _DelayedRecoveryProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=f"non_owner_prune_{tag}",
            failover=False,
        )
        try:
            non_owner_prune = ray.cloudpickle.loads(ray.cloudpickle.dumps(wg_prune))
            with pytest.raises(RuntimeError, match="owner"):
                non_owner_prune.on_error(ErrorPolicy.PRUNE).fail_on_rank_one("p")
            with pytest.raises(WorkerGroupFuncExecutionError):
                non_owner_prune.fail_on_rank_one("p").wait()
            assert wg_prune._active_ranks() == [0, 1]
        finally:
            wg_prune.shutdown()

        wg_ar = _DelayedRecoveryProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=f"non_owner_ar_{tag}",
            max_restarts=1,
            max_func_retries=1,
            failover=False,
        )
        try:
            non_owner_ar = ray.cloudpickle.loads(ray.cloudpickle.dumps(wg_ar))
            with pytest.raises(WorkerGroupFuncExecutionError):
                non_owner_ar.fail_on_rank_one("r").wait()
        finally:
            wg_ar.shutdown()

        # 3-rank tensor-list broadcast rebuilds cleanly after replacing a non-last rank (no cascading sub-group reset deadlock).
        wg_bcast3 = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0, 0]),
            name=f"bcast3_tl_{tag}",
            failover=False,
        )
        try:
            b1 = wg_bcast3.broadcast_catch(
                f"bcast3_tl_{tag}", [0, 1, 2], [torch.tensor([1.0])]
            ).wait()
            assert [s for s, _, _ in b1] == ["returned", "returned", "returned"]
            assert [float(out[0].item()) for _, _, out in b1] == [1.0, 1.0, 1.0]

            rank1_pid = wg_bcast3.execute_on(1).get_pid().wait()[0]
            os.kill(rank1_pid, signal.SIGKILL)
            deadline = time.monotonic() + 10.0
            pruned = []
            while time.monotonic() < deadline:
                pruned = wg_bcast3.sync_worker_state(force=True)
                if pruned:
                    break
                time.sleep(0.1)
            assert pruned == [1]
            added = wg_bcast3.scale_up(NodePlacementStrategy([0]))
            assert added == [1]

            b2_res = wg_bcast3.broadcast_catch(
                f"bcast3_tl_{tag}", [0, 1, 2], [torch.tensor([2.0])]
            )
            b2 = b2_res.wait()
            assert [s for s, _, _ in b2] == ["returned", "returned", "returned"]
            assert [float(out[0].item()) for _, _, out in b2] == [2.0, 2.0, 2.0]
        finally:
            wg_bcast3.shutdown()

        # Post-prune refresh must NOT prune unrelated dead ranks from concurrent RAISE
        # calls or clear auto_recovery on unrelated dead ranks owned by auto-recovery.
        wg_iso = _DelayedRecoveryProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0, 0]),
            name=f"prune_iso_{tag}",
            max_restarts=2,
            max_func_retries=2,
            failover=False,
        )
        try:
            iso_pids = wg_iso.get_pid().wait()
            os.kill(iso_pids[1], signal.SIGKILL)
            with pytest.raises(WorkerGroupFuncExecutionError):
                wg_iso.execute_on(1, on_error=ErrorPolicy.RAISE).get_pid().wait()
            assert wg_iso._active_ranks() == [0, 1, 2]

            # Pruning rank 0 must not prune rank 1.
            os.kill(iso_pids[0], signal.SIGKILL)
            wg_iso.execute_on(0, on_error=ErrorPolicy.PRUNE).get_pid().wait()
            assert wg_iso._active_ranks() == [1, 2]
        finally:
            wg_iso.shutdown()

        # When rank 1 is dead with auto_recovery=True (not yet recovered),
        # pruning rank 0 via ErrorPolicy.PRUNE must neither prune rank 1 nor clear its auto_recovery.
        wg_iso_ar = _DelayedRecoveryProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0, 0]),
            name=f"prune_iso_ar_{tag}",
            max_restarts=2,
            max_func_retries=2,
            failover=False,
        )
        try:
            ar_pids = wg_iso_ar.get_pid().wait()
            wm_proxy = WorkerManager.get_proxy()
            r1_addr = WorkerAddress(f"prune_iso_ar_{tag}", 1)
            os.kill(ar_pids[1], signal.SIGKILL)
            deadline = time.monotonic() + 10.0
            r1_info = None
            while time.monotonic() < deadline:
                r1_info = wm_proxy.get_worker_info(r1_addr)
                if r1_info is not None and not r1_info.alive:
                    break
                time.sleep(0.05)
            assert r1_info is not None and not r1_info.alive and r1_info.auto_recovery

            os.kill(ar_pids[0], signal.SIGKILL)
            wg_iso_ar.execute_on(0, on_error=ErrorPolicy.PRUNE).get_pid().wait()
            assert wg_iso_ar._active_ranks() == [1, 2]
            r1_after = wm_proxy.get_worker_info(r1_addr)
            assert r1_after is not None and r1_after.auto_recovery is True
        finally:
            wg_iso_ar.shutdown()

        # Concurrent _dispatch between scale_down entry and _workers removal must still be cancelled before actor kill.
        wg_sd_race = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=NodePlacementStrategy([0, 0]),
            name=f"sd_race_{tag}",
            max_restarts=1,
            max_func_retries=1,
            failover=False,
        )
        try:
            old_pids = wg_sd_race.get_pid().wait()
            in_sync = threading.Event()
            release_sync = threading.Event()
            orig_sync = wg_sd_race.sync_worker_state

            def _paused_sync(force: bool = False):
                in_sync.set()
                release_sync.wait(timeout=5.0)
                return orig_sync(force=force)

            wg_sd_race.sync_worker_state = _paused_sync
            t_sd = threading.Thread(
                target=lambda: wg_sd_race.scale_down([1], force=True), daemon=True
            )
            t_sd.start()
            assert in_sync.wait(timeout=5.0)
            # Dispatch while scale_down holds _lifecycle_lock before removing rank 1 from _workers.
            stale_call = wg_sd_race.block_until_killed(duration_s=1.0)
            release_sync.set()
            t_sd.join(timeout=15.0)
            assert not t_sd.is_alive()
            wg_sd_race.sync_worker_state = orig_sync
            assert wg_sd_race.scale_up(NodePlacementStrategy([0])) == [1]
            new_pids = wg_sd_race.get_pid().wait()
            assert new_pids[1] != old_pids[1]
            # The pre-scale_down call must fail on rank 1 instead of replaying onto new rank 1.
            with pytest.raises(WorkerGroupFuncExecutionError) as exc_info:
                stale_call.wait()
            assert 1 in exc_info.value.failed_ranks
        finally:
            wg_sd_race.shutdown()

        # Verify all live trace invariants (AR-6, T1/T2, AR-5, AR-4, T4) hold cleanly.
        validate_scheduler_trace(load_scheduler_trace(trace_path))

        # shutdown() snapshots _pending_recovery_ranks BEFORE clearing under _lifecycle_lock so AR-4 catches concurrent leaks.
        leak_trace = str(tmp_path / f"shutdown_leak_{tag}.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, leak_trace)
        wg_leak = WorkerGroup(Worker, (), {})
        wg_leak._worker_group_name = f"leak_grp_{tag}"
        wg_leak._cluster = None
        wg_leak._workers = []
        wg_leak._placements_by_rank = {}

        lock_held = threading.Event()

        def _simulate_concurrent_recovery_leak():
            with wg_leak._lifecycle_lock:
                lock_held.set()
                deadline = time.monotonic() + 5.0
                while not wg_leak._is_shut_down and time.monotonic() < deadline:
                    time.sleep(0.005)
                with wg_leak._recovery_state_lock:
                    wg_leak._pending_recovery_ranks.add(7)

        t_leak = threading.Thread(
            target=_simulate_concurrent_recovery_leak, daemon=True
        )
        t_leak.start()
        assert lock_held.wait(timeout=5.0)
        wg_leak.shutdown()
        t_leak.join(timeout=5.0)
        leak_records = load_scheduler_trace(leak_trace)
        shutdown_recs = [r for r in leak_records if r["event"] == "group_shutdown"]
        assert len(shutdown_recs) == 1
        assert shutdown_recs[0]["pending_recovery_ranks"] == [7]
        violations = validate_scheduler_trace(leak_records, raise_on_error=False)
        assert any(v.invariant == "AR-4" for v in violations)

    def test_live_gpu_hybrid_broadcast_dead_peer_abort_and_rebuild(
        self, cluster, monkeypatch, tmp_path
    ):
        """Hybrid GPU (or 3-rank CPU fan-out) broadcast fails fast on surviving child sub-groups and rebuilds cleanly."""
        import uuid

        from rlinf.scheduler import ErrorPolicy, WorkerGroupFuncExecutionError

        tag = uuid.uuid4().hex[:8]
        trace_path = str(tmp_path / f"hb_bcast_trace_{tag}.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        has_2_accel = (
            Worker.torch_platform is not None
            and Worker.torch_platform.is_available()
            and cluster.num_accelerators >= 2
        )
        hb_strategy = (
            FlexiblePlacementStrategy([[0], [1], [1]])
            if has_2_accel
            else NodePlacementStrategy([0, 0, 0])
        )
        hb_replace_strategy = (
            FlexiblePlacementStrategy([[0]])
            if has_2_accel
            else NodePlacementStrategy([0])
        )
        wg_hb = ElasticProbeWorker.create_group().launch(
            cluster=cluster,
            placement_strategy=hb_strategy,
            name=f"hb_bcast_{tag}",
            failover=False,
        )
        try:
            warm = wg_hb.broadcast_catch(
                f"hb_bcast_{tag}",
                [0, 1, 2],
                [torch.tensor([3.0])],
                use_accel=has_2_accel,
            ).wait()
            assert [r[0] for r in warm] == ["returned", "returned", "returned"]
            assert [float(r[2][0].item()) for r in warm] == [3.0, 3.0, 3.0]

            rank0_pid = wg_hb.execute_on(0).get_pid().wait()[0]
            bcast_handle = wg_hb.on_error(ErrorPolicy.RAISE).broadcast_catch(
                f"hb_bcast_{tag}",
                [0, 1, 2],
                [torch.tensor([4.0])],
                use_accel=has_2_accel,
                src_delay_s=2.0,
            )
            time.sleep(0.35)
            os.kill(rank0_pid, signal.SIGKILL)
            t_kill = time.monotonic()
            with pytest.raises(WorkerGroupFuncExecutionError):
                bcast_handle.wait()
            assert time.monotonic() - t_kill < 6.0

            deadline = time.monotonic() + 10.0
            pruned_hb: list[int] = []
            while time.monotonic() < deadline:
                pruned_hb = wg_hb.sync_worker_state(force=True)
                if pruned_hb:
                    break
                time.sleep(0.1)
            assert pruned_hb == [0]
            assert wg_hb.scale_up(hb_replace_strategy) == [0]

            rebuilt = wg_hb.broadcast_catch(
                f"hb_bcast_{tag}",
                [0, 1, 2],
                [torch.tensor([5.0])],
                use_accel=has_2_accel,
            ).wait()
            assert [r[0] for r in rebuilt] == ["returned", "returned", "returned"]
            assert [float(r[2][0].item()) for r in rebuilt] == [5.0, 5.0, 5.0]
        finally:
            wg_hb.shutdown()
        validate_scheduler_trace(load_scheduler_trace(trace_path))


if __name__ == "__main__":
    pytest.main(["-v", __file__])
