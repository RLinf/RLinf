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

    def broadcast_catch(self, group_name: str, ranks: list[int], payload):
        t0 = time.monotonic()
        try:
            out = self.broadcast(
                object=payload if self._rank == 0 else None,
                groups=[(group_name, ranks)],
                src=(group_name, 0),
                async_op=False,
            )
            return ("returned", time.monotonic() - t0, out)
        except Exception as exc:
            return ("raised", time.monotonic() - t0, type(exc).__name__, str(exc))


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
                self.wg._membership_lock = threading.RLock()
                self.wg._inflight_results_lock = threading.RLock()
                self.wg._recovery_condition = threading.Condition()
                self.wg._inflight_results = {}
                self.wg._recovering_ranks = set()
                self.wg._scaling_ranks = set()
                self.wg._pending_recovery_ranks = set()
                self.wg._cancelled_recovery_ranks = set()
                self.wg._is_shut_down = False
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
                res._restart_counts = dict.fromkeys(target_ranks, 0)
                res._func_retry_counts = dict.fromkeys(target_ranks, 0)
                res._last_errors = {}
                res._failure_exception = None
                res._wait_done = False
                res._done_event = threading.Event()
                res._state_lock = threading.RLock()
                res._pending_replay_refs = {}
                res._failed_ranks = set()
                res._resolved_ranks = set()
                res._terminal_ranks = set()
                res._cancelled_ranks = set()
                res._replay_condition = threading.Condition(res._state_lock)
                active = set(self.wg._active_ranks())
                res._ranks_waiting_for_replay = {
                    r for r in target_ranks if r not in active
                }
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

            @rule(rank=st.sampled_from([0, 1, 2]), data=st.data())
            def fail_rank_on_call(self, rank: int, data):
                live_calls = [
                    c
                    for c in self.calls
                    if not c._wait_done
                    and rank in c._target_ranks
                    and rank not in c._resolved_ranks
                    and rank not in c._terminal_ranks
                ]
                if not live_calls:
                    return
                call = data.draw(st.sampled_from(live_calls))
                with call._state_lock:
                    call._pending_replay_refs.pop(rank, None)
                    call._failed_ranks.add(rank)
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

            @rule(rank=st.sampled_from([0, 1, 2]), data=st.data())
            def resolve_rank_on_call(self, rank: int, data):
                live_calls = [
                    c
                    for c in self.calls
                    if not c._wait_done
                    and rank in c._target_ranks
                    and rank not in c._resolved_ranks
                    and rank not in c._terminal_ranks
                    and (
                        rank in c._pending_replay_refs
                        or (
                            rank not in c._failed_ranks
                            and rank not in c._ranks_waiting_for_replay
                        )
                    )
                ]
                if not live_calls:
                    return
                call = data.draw(st.sampled_from(live_calls))
                with call._state_lock:
                    call._pending_replay_refs.pop(rank, None)
                    call._resolved_ranks.add(rank)
                    call._failed_ranks.discard(rank)
                    from rlinf.scheduler.trace import emit_scheduler_trace

                    emit_scheduler_trace(
                        "ar_rank_resolved",
                        call_id=call._call_id,
                        group_name=self.wg._worker_group_name,
                        rank=rank,
                    )
                self._sync()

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
                        call._pending_replay_refs.clear()
                self._sync()

            @rule(rank=st.sampled_from([0, 1, 2]))
            def explicit_cancel_scale_down(self, rank: int):
                self.wg._cancel_and_wait_recovery([rank])
                with self.wg._membership_lock:
                    self.wg._workers = [w for w in self.wg._workers if w.rank != rank]
                assert rank not in self.wg._snapshot_pending_recovery_ranks()
                self._sync()

            @precondition(
                lambda self: not self.wg._is_shut_down and len(self.calls) >= 2
            )
            @rule()
            def shutdown_group(self):
                if self.wg._is_shut_down or len(self.calls) < 2:
                    return
                with self.wg._recovery_condition:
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
                        assert not (call._resolved_ranks & call._terminal_ranks)
                        for r in call._target_ranks:
                            assert call._restart_counts[r] <= call._max_restarts
                            assert call._func_retry_counts[r] <= call._max_func_retries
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
                    recovering = grp._snapshot_recovering_ranks()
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

        sub_reset_started = threading.Event()

        class _SlowSubGroup:
            def reset_on_failure(
                self,
                drain_timeout: float = 5.0,
                peer_dead: bool = True,
                recreate_queues: bool = True,
                _visited: set[int] | None = None,
            ) -> None:
                del drain_timeout, peer_dead, recreate_queues, _visited
                sub_reset_started.set()
                time.sleep(0.15)

        cg._diff_dev_broadcast_sub_connections = {0: (_SlowSubGroup(), 0)}

        # Simulate prior OOB abort on this group.
        emit_scheduler_trace(
            "pg_oob_abort",
            pg_name=cg._name,
            worker_addr=cg._cur_worker_address.get_name(),
            reason="test",
        )

        def _concurrent_reinit() -> None:
            assert sub_reset_started.wait(timeout=2.0), (
                "_SlowSubGroup.reset_on_failure was never invoked!"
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

        assert sub_reset_started.is_set()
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
        rendezvous = ClusterRendezvous.__new__(ClusterRendezvous)
        rendezvous._map_lock = threading.RLock()
        rendezvous._worker = None
        rendezvous._conn_manager = conn_mgr
        rendezvous._worker_manager = worker_mgr
        rendezvous._cur_worker_address = addr0
        rendezvous._name_conn_map = {}
        rendezvous._logger = logging.getLogger("test_latch_lifecycle")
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

    def test_scale_down_if_active_skips_recovering_rank_and_preserves_ar6(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """_scale_down_if_active must not prune a rank owned by in-flight auto-recovery (AR-6)."""
        from rlinf.scheduler.trace import emit_scheduler_trace
        from rlinf.scheduler.worker.worker_group import WorkerGroup

        trace_path = str(tmp_path / "ar6_scale_down_if_active.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        wg = object.__new__(WorkerGroup)
        wg._worker_group_name = "ar6_guard_grp"
        wg._membership_lock = threading.RLock()
        wg._recovery_condition = threading.Condition()
        wg._recovering_ranks = {0}
        wg._scaling_ranks = set()
        wg._workers = [WorkerGroup.WorkerRank(rank=0, worker="actor-v1")]

        emit_scheduler_trace("ar_recovery_start", group_name="ar6_guard_grp", ranks=[0])
        removed = wg._scale_down_if_active(
            [0], force=True, expected_workers={0: "actor-v1"}
        )
        assert removed == []
        assert wg._active_ranks() == [0]
        emit_scheduler_trace(
            "ar_recovery_end",
            group_name="ar6_guard_grp",
            ranks=[0],
            recovered_ranks=[0],
            pending_recovery_ranks=[],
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

        def _validate_then_advance_fence(s_addr, s_gen, *, accept):
            orig_validate(s_addr, s_gen, accept=accept)
            if not accept:
                # Simulate fence_sender advancing min_valid between initial validate and _comm_lock.
                cw._advance_sender_fence(s_addr, 2)

        cw._validate_sender_generation = _validate_then_advance_fence

        with pytest.raises(StaleGenerationError):
            asyncio.run(cw.put(src, nowait=False, src_generation=1))
        assert not recv_called[0], "Fenced gen-1 put called self.recv() after fence!"
        records = load_scheduler_trace(trace_path)
        assert any(r["event"] == "ch_put_fenced" for r in records)
        validate_scheduler_trace(records)

    def test_worker_group_scaling_ranks_prevents_ar6_toctou_with_recovery(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """_recover_inflight_ranks must wait for _scaling_ranks so AR-6 cannot race."""
        from rlinf.scheduler.worker.worker_group import (
            WorkerGroup,
            WorkerGroupFuncResult,
        )

        trace_path = str(tmp_path / "ar6_scaling_ranks.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        wg = object.__new__(WorkerGroup)
        wg._worker_group_name = "ar6_toctou_grp"
        wg._membership_lock = threading.RLock()
        wg._inflight_results_lock = threading.RLock()
        wg._recovery_condition = threading.Condition()
        wg._inflight_results = {}
        wg._recovering_ranks = set()
        wg._scaling_ranks = set()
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
        res._restart_counts = {0: 0}
        res._func_retry_counts = {0: 0}
        res._state_lock = threading.RLock()
        res._replay_condition = threading.Condition(res._state_lock)
        res._pending_replay_refs = {}
        res._ranks_waiting_for_replay = set()
        res._failed_ranks = {0}
        res._resolved_ranks = set()
        res._terminal_ranks = set()
        res._cancelled_ranks = set()
        res._wait_done = False
        res._schedule_on_ranks = lambda ranks: {r: f"ref-{r}" for r in ranks}
        wg._register_inflight_result(res)

        entered_shutdown_worker = threading.Event()
        release_shutdown_worker = threading.Event()
        wg._shutdown_worker = lambda _wi, force=False: (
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
        # While _scale_down_if_active is mid-flight, recovery must NOT have entered ar_recovery_start.
        assert 0 not in wg._snapshot_recovering_ranks()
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
                cw._validate_sender_generation(src, 2, accept=False)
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
                cw._validate_sender_generation(src, 2, accept=False)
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
        """Regression tests for F1 (fast second failure during replay fan-out) and F3 (invalid scale_down)."""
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

        def _fake_scale_down_impl(ranks, force=False):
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

    def test_command_supersede_epoch_guard_and_scale_down_recheck(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Regression tests for CommandManager supersede T2, expected_epoch guard, rendezvous abort epoch advance, _init_group T4 balance, and scale_down re-cancel."""
        import asyncio
        from unittest import mock

        trace_path = str(tmp_path / "r8_regressions.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        from rlinf.scheduler.connection.rendezvous import ClusterRendezvous
        from rlinf.scheduler.connection.spec import ConnectionOptions, ConnectionSpec
        from rlinf.scheduler.manager.command_manager import CommandManager
        from rlinf.scheduler.manager.connection_manager import ConnectionManager
        from rlinf.scheduler.worker.worker import WorkerCMD
        from rlinf.scheduler.worker.worker_group import WorkerGroup

        # 1. CommandManager.register_worker superseding an active incarnation must
        #    fail orphaned pending requests and clear owned response queues (T2).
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

        # 2. ConnectionManager.advance_connection_epoch(expected_epoch=...)
        #    advances only when current epoch matches, and raise_if_rendezvous_should_abort
        #    clears ghost barrier membership at barrier_epoch without disturbing newer epochs.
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
        rendezvous = ClusterRendezvous.__new__(ClusterRendezvous)
        rendezvous._map_lock = threading.RLock()
        rendezvous._worker = None
        rendezvous._conn_manager = conn_mgr
        rendezvous._worker_manager = worker_mgr
        rendezvous._cur_worker_address = w0_addr
        rendezvous._name_conn_map = {}
        rendezvous._logger = logging.getLogger("test_r8_regressions")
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

        # 4. scale_down re-cancels if _cancelled_recovery_ranks was cleared between
        #    _cancel_and_wait_recovery and acquiring _membership_lock, and an active
        #    in-flight call marked cancelled by scale_down must NOT replay onto a
        #    subsequent scale_up replacement actor.
        from rlinf.scheduler.worker.worker_group import (
            WorkerGroupFuncExecutionError,
            WorkerGroupFuncResult,
        )

        wg = WorkerGroup(Worker, (), {})
        wg._worker_group_name = "wg_recancel"
        wg._workers = [WorkerGroup.WorkerRank(mock.Mock(name="actor0"), 0)]
        wg.sync_worker_state = mock.Mock(return_value=[])
        removed_log: list[list[int]] = []

        def _fake_sd_impl(ranks, force=False):
            removed_log.append(list(ranks))
            wg._workers = [w for w in wg._workers if w.rank not in ranks]

        wg._scale_down_impl = _fake_sd_impl
        cancel_calls = [0]
        orig_cancel = wg._cancel_and_wait_recovery

        def _cancel_and_simulate_scale_up(ranks):
            cancel_calls[0] += 1
            res = orig_cancel(ranks)
            if cancel_calls[0] == 1:
                # Simulate concurrent scale_up clearing _cancelled_recovery_ranks.
                with wg._recovery_condition:
                    wg._cancelled_recovery_ranks.discard(0)
            return res

        wg._cancel_and_wait_recovery = _cancel_and_simulate_scale_up
        wg.scale_down([0])
        assert cancel_calls[0] == 2
        assert removed_log == [[0]]
        assert 0 in wg._cancelled_recovery_ranks

        # Concurrent eviction of rank 0 between scale_down pre-validation and
        # _membership_lock must NOT raise ValueError; sibling rank 1 still scales down.
        wg_ev = WorkerGroup(Worker, (), {})
        wg_ev._worker_group_name = "wg_evict_mid_sd"
        wg_ev._workers = [
            WorkerGroup.WorkerRank(mock.Mock(name="a0"), 0),
            WorkerGroup.WorkerRank(mock.Mock(name="a1"), 1),
        ]
        wg_ev.sync_worker_state = mock.Mock(return_value=[])
        ev_removed: list[list[int]] = []
        wg_ev._scale_down_impl = lambda ranks, force=False: (
            ev_removed.append(list(ranks)),
            setattr(
                wg_ev,
                "_workers",
                [w for w in wg_ev._workers if w.rank not in ranks],
            ),
        )
        orig_ev_cancel = wg_ev._cancel_and_wait_recovery

        def _cancel_and_evict_rank0(ranks):
            res = orig_ev_cancel(ranks)
            # Simulate concurrent crash eviction of rank 0 before _membership_lock.
            wg_ev._workers = [w for w in wg_ev._workers if w.rank != 0]
            return res

        wg_ev._cancel_and_wait_recovery = _cancel_and_evict_rank0
        wg_ev.scale_down([0, 1], force=True)
        assert ev_removed == [[1]]
        assert wg_ev._workers == []

        # Active call cancelled by scale_down(force=True) followed by scale_up
        # must fail terminally rather than replaying onto the new scale_up actor.
        wg_c = WorkerGroup(Worker, (), {})
        wg_c._worker_group_name = "wg_cancel_no_replay"
        actor_a = mock.Mock(name="actor_a")
        actor_b = mock.Mock(name="actor_b")
        wg_c._workers = [WorkerGroup.WorkerRank(actor_a, 0)]
        wg_c.sync_worker_state = mock.Mock(return_value=[])
        wg_c._scale_down_impl = lambda ranks, force=False: setattr(
            wg_c, "_workers", [w for w in wg_c._workers if w.rank not in ranks]
        )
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
                with wg_c._recovery_condition:
                    wg_c._cancelled_recovery_ranks.discard(0)
                wg_c._workers = [WorkerGroup.WorkerRank(actor_b, 0)]
            release_failure.set()
            with pytest.raises(WorkerGroupFuncExecutionError):
                res_c.wait()
            actor_b.step.remote.assert_not_called()
            assert wg_c._workers == [WorkerGroup.WorkerRank(actor_b, 0)]

        # 5. Worker.broadcast with >=11 ranks passes numeric-sorted conn_name to
        #    _run_connection_op_with_retry so liveness checks match connect.
        w_bcast = Worker.__new__(Worker)
        w_bcast._worker_address = WorkerAddress("rollout", 2)
        w_bcast._lock = threading.Lock()
        w_bcast._rendezvous = ClusterRendezvous.__new__(ClusterRendezvous)
        w_bcast._rendezvous._map_lock = threading.RLock()
        captured_conn_names: list[str] = []
        w_bcast._run_connection_op_with_retry = (
            lambda worker_addresses,
            operation,
            retry_on_peer_death=False,
            conn_name=None: (captured_conn_names.append(conn_name))
        )
        w_bcast.broadcast(object="x", groups=[("rollout", [10, 2])])
        assert captured_conn_names == ["cg-rollout:2-rollout:10"]

        # 6. _mark_ranks_terminal_if_exhausted must NOT mark a rank terminal while
        #    its popped replay ref is actively executing (neither failed nor waiting),
        #    preventing AR-3 violations when that replay succeeds.
        wg_ex = WorkerGroup(Worker, (), {})
        wg_ex._worker_group_name = "wg_ar3_guard"
        res_ex = object.__new__(WorkerGroupFuncResult)
        res_ex._worker_group = wg_ex
        res_ex._call_id = "call-ar3-guard"
        res_ex._target_ranks = [0]
        res_ex._max_restarts = 1
        res_ex._max_func_retries = 1
        res_ex._restart_counts = {0: 1}
        res_ex._func_retry_counts = {0: 1}
        res_ex._state_lock = threading.RLock()
        res_ex._replay_condition = threading.Condition(res_ex._state_lock)
        res_ex._pending_replay_refs = {}
        res_ex._ranks_waiting_for_replay = set()
        res_ex._failed_ranks = set()
        res_ex._resolved_ranks = set()
        res_ex._terminal_ranks = set()
        res_ex._cancelled_ranks = set()
        res_ex._mark_ranks_terminal_if_exhausted([0])
        assert 0 not in res_ex._terminal_ranks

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

        # 8. _is_transport_ready_locked rejects uncommitted (_initialized_epoch=None) or
        #    aborted transports, and _get_ready_transport raises retryable TransportError.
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

        # 9. Transport.broadcast raises retryable TransportError even when the
        #    underlying accel PG was already unregistered (KeyError in _get_process_group_name).
        from datetime import timedelta

        from rlinf.scheduler.connection.spec import PeerSpec
        from rlinf.scheduler.hardware import AcceleratorType
        from rlinf.scheduler.transport.accel_plane import AccelPlane
        from rlinf.scheduler.transport.transport import Transport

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

        # 10. _schedule_replay_on_recovered_ranks drops replay if rank became terminal
        #     while _state_lock was released during _schedule_on_ranks (AR-3).
        res_term = object.__new__(WorkerGroupFuncResult)
        res_term._worker_group = wg_ex
        res_term._call_id = "call-ar3-mid-replay"
        res_term._target_ranks = [0]
        res_term._max_restarts = 2
        res_term._max_func_retries = 2
        res_term._restart_counts = {0: 1}
        res_term._func_retry_counts = {0: 0}
        res_term._state_lock = threading.RLock()
        res_term._replay_condition = threading.Condition(res_term._state_lock)
        res_term._pending_replay_refs = {}
        res_term._ranks_waiting_for_replay = {0}
        res_term._failed_ranks = {0}
        res_term._resolved_ranks = set()
        res_term._terminal_ranks = set()
        res_term._cancelled_ranks = set()

        def _sched_then_mark_terminal(ranks):
            res_term._mark_ranks_terminal_forced(ranks)
            return {0: object()}

        res_term._schedule_on_ranks = _sched_then_mark_terminal
        res_term._schedule_replay_on_recovered_ranks([0])
        assert res_term._pending_replay_refs == {}
        assert res_term._func_retry_counts[0] == 0
        assert 0 in res_term._terminal_ranks

        # Same cancellation race when rank was ONLY in _ranks_waiting_for_replay
        # (dispatched during pending recovery, _failed_ranks empty): must transition
        # to _terminal_ranks instead of stranding wait().
        res_wait_only = object.__new__(WorkerGroupFuncResult)
        res_wait_only._worker_group = wg_ex
        res_wait_only._call_id = "call-ar3-wait-only-cancel"
        res_wait_only._target_ranks = [0]
        res_wait_only._max_restarts = 2
        res_wait_only._max_func_retries = 2
        res_wait_only._restart_counts = {0: 0}
        res_wait_only._func_retry_counts = {0: 0}
        res_wait_only._state_lock = threading.RLock()
        res_wait_only._replay_condition = threading.Condition(res_wait_only._state_lock)
        res_wait_only._pending_replay_refs = {}
        res_wait_only._ranks_waiting_for_replay = {0}
        res_wait_only._failed_ranks = set()
        res_wait_only._resolved_ranks = set()
        res_wait_only._terminal_ranks = set()
        res_wait_only._cancelled_ranks = set()
        res_wait_only._schedule_on_ranks = lambda ranks: (
            res_wait_only._mark_ranks_terminal_forced(ranks),
            {0: object()},
        )[1]
        res_wait_only._schedule_replay_on_recovered_ranks([0])
        assert res_wait_only._pending_replay_refs == {}
        assert 0 in res_wait_only._terminal_ranks

        spec = SchedulerSpec()
        assert spec.consume_trace_file(trace_path) > 0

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

    def test_round1_concurrency_and_lifecycle_regressions(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Real-object concurrency regressions for all Round 1 Critical/Major findings."""
        from concurrent.futures import Future as ConcurrentFuture
        from datetime import timedelta
        from unittest import mock

        import torch.distributed as dist

        from rlinf.scheduler.channel import Channel
        from rlinf.scheduler.channel.channel_worker import ChannelWorker
        from rlinf.scheduler.channel.hooks import resolve_collector
        from rlinf.scheduler.connection.async_work import (
            AsyncChannelCommWork,
            AsyncChannelWork,
        )
        from rlinf.scheduler.connection.http import HTTPClient, HTTPServer, RPCError
        from rlinf.scheduler.connection.rendezvous import ClusterRendezvous
        from rlinf.scheduler.connection.spec import ConnectionSpec, PeerSpec
        from rlinf.scheduler.manager.connection_manager import ConnectionManager
        from rlinf.scheduler.transport.transport import Transport
        from rlinf.scheduler.worker.worker import _TrackedRLock

        trace_path = str(tmp_path / "round1_regressions.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace_path)

        # 1. CRITICAL-1: ChannelWorker.put() holding _comm_lock must not deadlock
        #    with concurrent on_concerned_worker_death incrementing _pending_death_peers.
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

        # 3. CRITICAL-3: Channel._abort_send_on_put_error delegates to
        #    worker.abort_peer_connection with canonical WorkerAddress ordering.
        w_abort = Worker.__new__(Worker)
        w_abort._worker_address = WorkerAddress("prod", 10)
        ch_addr = WorkerAddress("prod", 2)
        canonical_name = ClusterRendezvous.default_name(
            sorted([w_abort._worker_address, ch_addr])
        )
        assert canonical_name == "cg-prod:2-prod:10"
        fake_conn = mock.Mock()
        rv_abort = ClusterRendezvous.__new__(ClusterRendezvous)
        rv_abort._map_lock = threading.RLock()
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

        # 5. CRITICAL-5: Broadcast sub-connections use dedicated non-aliasing names
        #    with start_work_queues=False instead of aliasing user P2P connections.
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
        rv_ep = ClusterRendezvous.__new__(ClusterRendezvous)
        rv_ep._worker = None
        rv_ep._conn_manager = cm_ep
        rv_ep._worker_manager = mock.Mock()
        rv_ep._cur_worker_address = a0
        rv_ep._map_lock = threading.RLock()
        rv_ep._name_conn_map = {}
        rv_ep._logger = logging.getLogger("test_ep_adv")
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

        # 7. MAJOR-2 & Round 2 FV-M3: check_connection_liveness uses real Connection +
        #    ConnectionManager, executes epoch-fenced Phase A abort_local() before
        #    _comm_lock, and skips aborting a concurrently rebuilt higher-epoch connection.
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
        rv_live = ClusterRendezvous.__new__(ClusterRendezvous)
        rv_live._map_lock = threading.RLock()
        rv_live._worker = None
        rv_live._conn_manager = cm_live
        rv_live._cur_worker_address = a0
        rv_live._logger = logging.getLogger("test_live_rv")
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

        # 8. MAJOR-3 & Round 2 TR-1: Transport.init() rejects pre-init abort, concurrent
        #    mid-init abort (via abort-aware store polling), and double-init.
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

        # 8b. Round 2 R2-C2: Detached-queue per-slot FIFO gate (CO-1) + lock-free
        #     Future settlement in _late_replay_handler.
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

        # Reset times out while work0 is still running on old queue -> detaches slot.
        cg_fifo.reset_on_failure(
            drain_timeout=0.02, peer_dead=True, recreate_queues=True
        )

        # Enqueue work1 AFTER reset while detached slot is still active.
        work1 = AsyncFuncWork(lambda: (exec_order.append(1), 1)[1])
        cg_fifo._watch_work(work1, "send", 1, is_async=True)
        cg_fifo._enqueue_async_work("_send_work_queues", "send", work1, 1, None)

        # Sync caller must wait behind detached slot rather than overtaking work0.
        sync_ready = threading.Event()

        def _sync_waiter():
            wq_s = cg_fifo._get_sync_work_queue("_send_work_queues", 2)
            wq_s.wait_idle()
            exec_order.append(2)
            sync_ready.set()

        t_sync = threading.Thread(target=_sync_waiter, daemon=True)
        t_sync.start()
        time.sleep(0.05)
        assert exec_order == [], f"Newer work overtook detached work0: {exec_order}"

        # Release work0 -> detached queue exits, flushes [work0, work1] in strict FIFO,
        # then wakes sync caller.
        w0_release.set()
        assert work0.wait() == 0
        assert work1.wait() == 1
        assert sync_ready.wait(timeout=3.0)
        assert exec_order == [0, 1, 2], (
            f"FIFO violated across detached reset: {exec_order}"
        )
        cg_fifo.close(peer_dead=True)

        # 8c. Round 2/3 FV-M1 & R3-ST-M2: ConnectionManager rejects dead-UID registration
        #     after BOTH unregister_connections_for_dead_worker AND direct
        #     unregister_connection_if_stale, without disrupting a live replacement spec/epoch/port!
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

        # 9. MAJOR-4: ChannelWorker.put() propagates TransportError instead of
        #    returning None (silent item drop).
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

        # 10. MAJOR-5 & HTTP-1: HTTPServer/HTTPClient lifecycle, transient-error
        #     auto negotiation (does NOT latch http-json), and clean connection
        #     conservation across close().
        async def _check_http_lifecycle() -> None:
            # Unreachable port in auto mode must raise TransportError without latching http-json.
            bad_client = HTTPClient(
                "http://127.0.0.1:1", transport="auto", timeout_s=1.0
            )
            try:
                with pytest.raises(TransportError):
                    await bad_client.post_frame("/echo", {"x": 1})
                assert bad_client.negotiated_transport is None
            finally:
                await bad_client.close()

            srv = HTTPServer(host="127.0.0.1", port=0)
            srv.add_frame_route("/echo", lambda p: asyncio.sleep(0, result=p))

            async def _custom_ws_echo(stream) -> None:
                while True:
                    try:
                        msg = await stream.recv()
                    except EOFError:
                        break
                    await stream.send(msg)

            srv.add_ws_frame_route("/custom_ws", _custom_ws_echo)

            async def _not_found(_p):
                raise RPCError(404, "missing-item")

            srv.add_frame_route("/missing", _not_found)

            slow_entered = asyncio.Event()
            slow_release = asyncio.Event()

            async def _slow(_p):
                slow_entered.set()
                await slow_release.wait()
                return {"done": True}

            srv.add_frame_route("/slow", _slow)
            url = await srv.start()
            try:
                # Transport-agnostic RPCError across all 4 transports (R2-M6).
                for mode in ("connection", "ws-stream", "http-frame", "http-json"):
                    cli = HTTPClient(url, transport=mode)
                    try:
                        assert await cli.post_frame("/echo", {"v": 42}) == {"v": 42}
                        with pytest.raises(RPCError) as exc_info:
                            await cli.post_frame("/missing", {})
                        assert exc_info.value.status == 404
                        assert "missing-item" in exc_info.value.message
                    finally:
                        await cli.close()

                # HTTPClient.close() wakes in-flight conn.recv() promptly (R2-M4).
                cli_stall = HTTPClient(url, transport="connection", timeout_s=30.0)
                assert await cli_stall.post_frame("/echo", {"ok": 1}) == {"ok": 1}
                slow_task = asyncio.create_task(cli_stall.post_frame("/slow", {}))
                await asyncio.wait_for(slow_entered.wait(), timeout=2.0)
                t0 = time.monotonic()
                await asyncio.wait_for(cli_stall.close(), timeout=3.0)
                assert time.monotonic() - t0 < 3.0
                slow_release.set()
                with pytest.raises(Exception):
                    await slow_task
                # Round 3/5 FV-M3 & R5-M2: Closing HTTPServer while BOTH a ws-stream client
                # AND a custom add_ws_frame_route WebSocket are active closes promptly (HTTP-1).
                cli_ws_active = HTTPClient(url, transport="ws-stream")
                assert await cli_ws_active.post_frame("/echo", {"ws": 1}) == {"ws": 1}
                custom_ws = await cli_ws_active.open_ws_stream("/custom_ws")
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
            srv_same_loop.add_frame_route("/echo", lambda p: asyncio.sleep(0, result=p))
            url_sl = await srv_same_loop.start()
            cli_sl = HTTPClient(url_sl, transport="ws-stream")
            assert await cli_sl.post_frame("/echo", {"ok": 2}) == {"ok": 2}
            srv_same_loop.close_sync()
            await asyncio.wait_for(srv_same_loop.close(), timeout=3.0)
            await cli_sl.close()
            assert srv_same_loop._closed is True
            assert len(srv_same_loop._ws_connections) == 0

            # Round 6 R6-M1: Cancelling one caller awaiting HTTPServer.close() or
            # HTTPClient.close() must NOT cancel or poison the underlying teardown task.
            close_entered = asyncio.Event()
            close_release = asyncio.Event()
            on_close_count = [0]

            async def _gated_on_close() -> None:
                on_close_count[0] += 1
                close_entered.set()
                await close_release.wait()

            srv_shield = HTTPServer(host="127.0.0.1", port=0, on_close=_gated_on_close)
            srv_shield.add_frame_route("/echo", lambda p: asyncio.sleep(0, result=p))
            url_shield = await srv_shield.start()
            shield_port = srv_shield.port
            assert shield_port is not None
            cli_shield = HTTPClient(url_shield, transport="http-frame")
            assert await cli_shield.post_frame("/echo", {"ok": 3}) == {"ok": 3}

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
            assert cli_shield._session is None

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

            srv_race = HTTPServer(
                host="127.0.0.1",
                port=0,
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

        asyncio.run(_check_http_lifecycle())

        # Cross-loop close_sync() on HTTPServer and HTTPClient running on background loop (R2-M5),
        # AND close_sync() from a DIFFERENT active event loop after owner_loop stopped (R3-ST-M3).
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
            srv_bg.add_frame_route("/ping", lambda p: asyncio.sleep(0, result=p))
            bg_url = asyncio.run_coroutine_threadsafe(srv_bg.start(), bg_loop).result(
                timeout=5.0
            )
            cli_bg = HTTPClient(bg_url, transport="connection")
            assert asyncio.run_coroutine_threadsafe(
                cli_bg.post_frame("/ping", {"ok": True}), bg_loop
            ).result(timeout=5.0) == {"ok": True}
            cli_bg.close_sync()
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
            srv_open = HTTPServer(
                host="127.0.0.1",
                port=0,
                on_close=lambda: open_on_close_count.__setitem__(
                    0, open_on_close_count[0] + 1
                ),
            )
            srv_open.add_frame_route("/ping", lambda p: asyncio.sleep(0, result=p))
            url_open = loop_open.run_until_complete(srv_open.start())
            open_port = srv_open.port
            assert open_port is not None
            cli_open = HTTPClient(url_open, transport="http-frame")
            assert loop_open.run_until_complete(
                cli_open.post_frame("/ping", {"open": 1})
            ) == {"open": 1}
            assert cli_open._session is not None and not cli_open._session.closed
            cli_open.close_sync()
            srv_open.close_sync()
            assert cli_open._session is None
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
            srv_stopped = HTTPServer(
                host="127.0.0.1",
                port=0,
                on_close=lambda: closed_on_close_count.__setitem__(
                    0, closed_on_close_count[0] + 1
                ),
            )
            srv_stopped.add_frame_route("/ping", lambda p: asyncio.sleep(0, result=p))
            url_stopped = loop_a.run_until_complete(srv_stopped.start())
            stopped_port = srv_stopped.port
            assert stopped_port is not None
            cli_stopped = HTTPClient(url_stopped, transport=stopped_mode)
            assert loop_a.run_until_complete(
                cli_stopped.post_frame("/ping", {"a": 1})
            ) == {"a": 1}
            loop_a.close()

            async def _close_from_loop_b(c=cli_stopped, s=srv_stopped) -> None:
                c.close_sync()
                s.close_sync()

            asyncio.run(_close_from_loop_b())
            assert srv_stopped._closed is True
            assert srv_stopped._site is None and srv_stopped._runner is None
            assert cli_stopped._session is None
            assert closed_on_close_count[0] == 1
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                assert probe.connect_ex(("127.0.0.1", stopped_port)) != 0

        # Round 7 R7-M1: Same-loop close_sync() followed by immediate asyncio.run() exit
        # cancels _close_task mid-flight; finally safety net must still close listening
        # sockets, 2-rank Connection transports (TR-1), ClientSession, and flush HTTP-1
        # conn/ws close traces strictly before http_server_close.
        for cancel_mode in ("connection", "ws-stream"):
            port_box: list[int] = []
            session_box: list = []
            conn_box: list = []
            cli_box: list[HTTPClient] = []
            srv_box: list[HTTPServer] = []

            async def _close_sync_and_exit_immediately(mode: str = cancel_mode) -> None:
                s = HTTPServer(host="127.0.0.1", port=0)
                s.add_frame_route("/ping", lambda p: asyncio.sleep(0, result=p))
                u = await s.start()
                port_box.append(s.port)
                c = HTTPClient(u, transport=mode)
                assert await c.post_frame("/ping", {"m": mode}) == {"m": mode}
                session_box.append(c._session)
                conn_box.append(c._conn)
                cli_box.append(c)
                srv_box.append(s)
                c.close_sync()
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
                cli_box[0].post_frame_sync("/ping", {"after": True})
            assert cli_box[0]._sync_thread is None

        # Foreign-loop async close() after owner_loop closes must not fail on cross-loop
        # gather and must close sockets + traces cleanly (R7-Minor-4).
        loop_foreign = asyncio.new_event_loop()
        srv_foreign = HTTPServer(host="127.0.0.1", port=0)
        srv_foreign.add_frame_route("/ping", lambda p: asyncio.sleep(0, result=p))
        url_foreign = loop_foreign.run_until_complete(srv_foreign.start())
        foreign_port = srv_foreign.port
        cli_foreign = HTTPClient(url_foreign, transport="connection")
        assert loop_foreign.run_until_complete(
            cli_foreign.post_frame("/ping", {"f": 1})
        ) == {"f": 1}
        loop_foreign.close()

        async def _async_close_from_foreign_loop() -> None:
            await cli_foreign.close()
            await srv_foreign.close()

        asyncio.run(_async_close_from_foreign_loop())
        assert srv_foreign._site is None and cli_foreign._session is None
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            assert probe.connect_ex(("127.0.0.1", foreign_port)) != 0

        # Round 8 R8-M1: Concurrent HTTPServer.start() must NOT bypass _start_lock
        # while on_start is still awaiting.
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

            srv_conc = HTTPServer(host="127.0.0.1", port=0, on_start=_slow_on_start)
            srv_conc.add_frame_route("/ping", lambda p: asyncio.sleep(0, result=p))
            srv_conc.add_frame_route("/ws_slow", _ws_slow)
            srv_conc.add_ws_frame_route("/quick_exit_ws", _ws_quick_exit)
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

            # Round 8 R8-M2: Using sync facade (post_frame_sync) and closing via
            # async await cli.close() must stop/join _sync_thread and close _sync_loop.
            cli_sync_async_close = HTTPClient(url_a, transport="http-frame")
            res = await asyncio.to_thread(
                cli_sync_async_close.post_frame_sync, "/ping", {"sync": 1}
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

            # Round 9 R9-M1 & R9-M2: Stalled ws-stream RPC closed via BOTH async
            # await cli.close() and sync cli.close_sync() must finish promptly (< 3s,
            # not 10s ws_close stall) and wake any blocked post_frame_sync() caller
            # instead of deadlocking on _sync_loop teardown.
            cli_ws_async = HTTPClient(url_a, transport="ws-stream", timeout_s=30.0)
            assert await cli_ws_async.post_frame("/ping", {"ws": 1}) == {"ws": 1}
            t_ws_slow = asyncio.create_task(cli_ws_async.post_frame("/ws_slow", {}))
            await asyncio.wait_for(ws_slow_entered.wait(), timeout=2.0)
            t0 = time.monotonic()
            await asyncio.wait_for(cli_ws_async.close(), timeout=3.0)
            assert time.monotonic() - t0 < 2.5
            with pytest.raises(Exception):
                await asyncio.wait_for(t_ws_slow, timeout=2.0)

            ws_slow_entered.clear()
            cli_ws_sync = HTTPClient(url_a, transport="ws-stream", timeout_s=30.0)
            assert await asyncio.to_thread(
                cli_ws_sync.post_frame_sync, "/ping", {"ws": 2}
            ) == {"ws": 2}
            sync_exc: list[BaseException] = []
            sync_done = threading.Event()

            def _blocked_sync_rpc() -> None:
                try:
                    cli_ws_sync.post_frame_sync("/ws_slow", {})
                except BaseException as exc:
                    sync_exc.append(exc)
                finally:
                    sync_done.set()

            t_sync_rpc = threading.Thread(target=_blocked_sync_rpc, daemon=True)
            t_sync_rpc.start()
            await asyncio.wait_for(ws_slow_entered.wait(), timeout=2.0)
            t0 = time.monotonic()
            await asyncio.to_thread(cli_ws_sync.close_sync)
            assert time.monotonic() - t0 < 2.5
            assert await asyncio.to_thread(sync_done.wait, 2.0), (
                "post_frame_sync caller deadlocked after close_sync()"
            )
            assert len(sync_exc) == 1
            ws_slow_release.set()

            # Round 10 R10-M1: Server custom WS handler exiting while client is NOT
            # reading must not stall ws.close() / srv.close() for aiohttp's 10s default.
            cli_quick_ws = HTTPClient(url_a, transport="http-frame")
            idle_ws = await cli_quick_ws.open_ws_stream("/quick_exit_ws")
            await asyncio.sleep(0.05)
            t0 = time.monotonic()
            await asyncio.wait_for(srv_conc.close(), timeout=3.0)
            assert time.monotonic() - t0 < 2.5
            await idle_ws.close()
            await cli_quick_ws.close()

        asyncio.run(_check_concurrent_start_and_sync_close())

        spec_final = SchedulerSpec()
        assert spec_final.consume_trace_file(trace_path) > 0
        spec_final.assert_shutdown_quiescent(check_all_closed=True)


if __name__ == "__main__":
    pytest.main(["-v", __file__])
