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
import os
import signal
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
    rule,
    run_state_machine_as_test,
)

from rlinf.scheduler import (
    Cluster,
    FlexiblePlacementStrategy,
    NodePlacementStrategy,
    PackedPlacementStrategy,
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
from rlinf.scheduler.manager.coll_manager import CollectiveGroupInfo, CollectiveManager
from rlinf.scheduler.manager.command_manager import CommandManager
from rlinf.scheduler.manager.node_manager import NodeManager
from rlinf.scheduler.manager.worker_manager import WorkerInfo, WorkerManager
from rlinf.scheduler.spec import (
    SchedulerSpec,
    SpecViolationError,
    validate_scheduler_trace,
)
from rlinf.scheduler.trace import TRACE_PATH_ENV, load_scheduler_trace
from rlinf.scheduler.worker.worker import WorkerCMD, WorkerCMDResponse, WorkerCMDType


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


class TestSchedulerSpecModels:
    """Hypothesis RuleBasedStateMachine tests backed by the single SchedulerSpec."""

    def test_control_plane_stateful_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Fuzz real WorkerManager + CommandManager + CollectiveManager against SchedulerSpec."""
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
                self.wm.register_worker(addr, info)
                self.loop.run_until_complete(self.cm.register_worker(addr, uid))
                self.slot_version[addr] = ver
                if addr.rank == 0:
                    self.rank0_ever_registered = True
                self._sync_spec()

            @rule(rank=st.integers(0, 2), pick_stale=st.booleans())
            def update_worker_info(self, rank: int, pick_stale: bool):
                addr = slots[rank]
                uid = self._pick_uid(addr, pick_stale)
                if uid is None or self.wm.get_worker_info(addr) is None:
                    return
                new_ver = self.uid_seq + 1000
                info = self._make_info(addr, uid, new_ver)
                self.wm.update_worker_info(addr, info)
                if self.spec.wm_active_uid.get(addr.get_name()) == uid:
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
                pending_before = list(self.spec.cmd_pending_reqs.get(name, set()))
                self.wm.unregister_worker(addr, unique_id=uid)
                self.coll.unregister_collective_groups_for_dead_worker(
                    addr, dead_unique_id=uid
                )
                self.loop.run_until_complete(
                    self.cm.unregister_worker(addr, unique_id=uid)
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
                active_uid = self.spec.wm_active_uid.get(addr.get_name())
                if not (active_uid == target_uid and active_uid is not None):
                    if not no_return:
                        resp = self.loop.run_until_complete(
                            self.cm.get_response(req_id, nowait=True)
                        )
                        assert resp.success is False, (
                            f"Stale cmd {req_id} targeting {target_uid} was not rejected "
                            f"(active={active_uid})"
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
            def register_collective_group(self, pg_name: str):
                member_slots = (
                    [slots[0], slots[1]] if pg_name == "pg_01" else [slots[1], slots[2]]
                )
                if any(
                    self.spec.wm_active_uid.get(s.get_name()) is None
                    for s in member_slots
                ):
                    return
                members = [self.wm.get_worker_info(s) for s in member_slots]
                ginfo = CollectiveGroupInfo(
                    group_name=pg_name, workers=members, master_addr="127.0.0.1"
                )
                self.coll.register_collective_group(ginfo)
                self._sync_spec()

            @rule(
                pg_name=st.sampled_from(pg_names),
                epoch_delta=st.sampled_from([-1, 0, 1]),
            )
            def set_master_port(self, pg_name: str, epoch_delta: int):
                if self.coll.get_collective_group(pg_name) is None:
                    return
                self.port_seq += 1
                cur_ep = self.spec.coll_epoch.get(pg_name, 0)
                ep = max(0, cur_ep + epoch_delta)
                if ep != cur_ep:
                    with pytest.raises(ValueError, match="Stale epoch"):
                        self.coll.set_master_port_info(pg_name, self.port_seq, epoch=ep)
                else:
                    self.coll.set_master_port_info(pg_name, self.port_seq, epoch=ep)
                self._sync_spec()

            @rule(
                pg_name=st.sampled_from(pg_names),
                epoch_delta=st.sampled_from([-1, 0, 1]),
            )
            def get_master_port(self, pg_name: str, epoch_delta: int):
                cur_ep = self.spec.coll_epoch.get(pg_name, 0)
                ep = max(0, cur_ep + epoch_delta)
                got = self.coll.get_master_port_info(pg_name, epoch=ep)
                expected = self.spec.coll_port_by_epoch.get(pg_name)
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
                self.coll.advance_collective_group_epoch(pg_name)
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
                    ginfo = self.coll.get_collective_group(pg_name)
                    if ginfo is not None:
                        assert self.coll.get_collective_group_epoch(
                            pg_name
                        ) == self.spec.coll_epoch.get(pg_name, 0)
                        for wi in ginfo.workers:
                            assert wi.unique_id not in self.spec.wm_dead_uids, (
                                f"PG {pg_name} still references dead incarnation {wi.unique_id}"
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
                assert res[0] == "raised" and res[2] == "MCProcessGroupError", (
                    f"FT-1 violated: expected MCProcessGroupError, got {res}"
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
        cm = object.__new__(CommandManager)
        cm._request_queue_map = {}
        cm._response_queue_map = {}
        cm._request_owner_map = {}
        cm._active_unique_ids = {}
        cm._pending_targets_map = {}
        cm._lock = asyncio.Lock()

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
                f"Expected MCProcessGroupError instead of silent return, got {res}"
            )
            assert res[2] == "MCProcessGroupError"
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


if __name__ == "__main__":
    pytest.main(["-v", __file__])
