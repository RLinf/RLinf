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

"""End-to-end tests for runtime elastic scaling and fault tolerance.

Covers both single-node and real multi-node Ray clusters:
- Elastic ``scale_up`` / ``scale_down`` / forced eviction / rank reuse with active
  GPU/CPU point-to-point collectives and distributed ``Channel`` traffic.
- Automatic worker recovery across concurrent multi-rank crashes, async burst
  contention, and ``ChannelWorker`` crashes.
- Graceful degradation via ``failover=False`` and replacement ``scale_up``.
- Dynamic mid-run Ray node join, hard worker-node death (``SIGKILL``), surviving
  node continuity, and node rejoin reclaiming its configured ``RLINF_NODE_RANK``.
"""

import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

import ray
import torch

from rlinf.scheduler import (
    Channel,
    Cluster,
    FlexiblePlacementStrategy,
    NodePlacementStrategy,
    Worker,
    WorkerGroupFuncExecutionError,
)
from rlinf.scheduler.trace import (
    TRACE_PATH_ENV,
    load_scheduler_trace,
)

_UNIT_TESTS_DIR = str(Path(__file__).resolve().parents[2] / "unit_tests")
if _UNIT_TESTS_DIR not in sys.path:
    sys.path.insert(0, _UNIT_TESTS_DIR)

from scheduler_spec import validate_scheduler_trace  # noqa: E402


def _alloc_free_ports(count: int) -> list[int]:
    sockets = []
    try:
        for _ in range(count):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(("0.0.0.0", 0))
            sockets.append(sock)
        return [sock.getsockname()[1] for sock in sockets]
    finally:
        for sock in sockets:
            sock.close()


def _free_port() -> int:
    return _alloc_free_ports(1)[0]


def _wait_until(predicate, timeout_s: float, description: str) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.5)
    raise TimeoutError(f"Timed out after {timeout_s}s waiting for {description}")


def _global_gpu(cluster: Cluster, node_rank: int, local_gpu: int) -> int:
    offset = 0
    for rank in range(node_rank):
        offset += cluster.get_node_info(rank).num_accelerators
    return offset + local_gpu


def _alloc_worker_port_range(slot: int, width: int = 200) -> tuple[int, int]:
    # Stay outside Ray's default 10002-19999 pool and Linux ephemeral 32768-60999.
    base = 20000 + ((os.getpid() % 10) * 1000) + slot * (width + 20)
    return base, base + width


def _start_ray_node(
    tmp_root: str,
    node_rank: int,
    head_addr: Optional[str] = None,
    num_cpus: int = 4,
    num_gpus: int = 1,
    tag: str = "",
    port_slot: Optional[int] = None,
):
    # Keep temp dir path short so Ray's AF_UNIX plasma socket stays under 107 bytes.
    node_dir = os.path.join(tmp_root, f"n{node_rank}{tag}")
    os.makedirs(node_dir, exist_ok=True)
    slot = node_rank if port_slot is None else port_slot
    min_wport, max_wport = _alloc_worker_port_range(slot)
    if head_addr is None:
        (
            nm_port,
            om_port,
            da_grpc,
            da_listen,
            metrics_port,
            re_port,
            gcs_port,
            dash_port,
            client_port,
        ) = _alloc_free_ports(9)
    else:
        nm_port, om_port, da_grpc, da_listen, metrics_port, re_port = _alloc_free_ports(
            6
        )
        gcs_port = dash_port = client_port = 0

    env = os.environ.copy()
    env["RLINF_NODE_RANK"] = str(node_rank)
    env.pop("RAY_ADDRESS", None)
    env.setdefault("NCCL_IB_DISABLE", "1")

    ray_bin = os.path.join(os.path.dirname(sys.executable), "ray")
    if head_addr is None:
        cmd = [
            ray_bin,
            "start",
            "--head",
            "--block",
            "--disable-usage-stats",
            "--node-ip-address=127.0.0.1",
            f"--port={gcs_port}",
            f"--ray-client-server-port={client_port}",
            f"--node-manager-port={nm_port}",
            f"--object-manager-port={om_port}",
            f"--dashboard-agent-grpc-port={da_grpc}",
            f"--dashboard-agent-listen-port={da_listen}",
            f"--metrics-export-port={metrics_port}",
            f"--runtime-env-agent-port={re_port}",
            f"--min-worker-port={min_wport}",
            f"--max-worker-port={max_wport}",
            "--object-store-memory=268435456",
            "--include-dashboard=true",
            f"--dashboard-port={dash_port}",
            f"--temp-dir={node_dir}",
            f"--num-cpus={num_cpus}",
            f"--num-gpus={num_gpus}",
        ]
        addr = f"127.0.0.1:{gcs_port}"
    else:
        cmd = [
            ray_bin,
            "start",
            "--block",
            f"--address={head_addr}",
            "--node-ip-address=127.0.0.1",
            f"--node-manager-port={nm_port}",
            f"--object-manager-port={om_port}",
            f"--dashboard-agent-grpc-port={da_grpc}",
            f"--dashboard-agent-listen-port={da_listen}",
            f"--metrics-export-port={metrics_port}",
            f"--runtime-env-agent-port={re_port}",
            f"--min-worker-port={min_wport}",
            f"--max-worker-port={max_wport}",
            "--object-store-memory=268435456",
            f"--temp-dir={node_dir}",
            f"--num-cpus={num_cpus}",
            f"--num-gpus={num_gpus}",
        ]
        addr = head_addr

    log_file = open(os.path.join(node_dir, "ray.log"), "w")
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return proc, addr, log_file


def _stop_ray_node(proc: subprocess.Popen, log_file, hard: bool = False) -> None:
    if proc.poll() is None:
        sig = signal.SIGKILL if hard else signal.SIGTERM
        try:
            os.killpg(proc.pid, sig)
            proc.wait(timeout=5)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
            except Exception:
                pass
    if not log_file.closed:
        log_file.close()


class ElasticActorWorker(Worker):
    """Driver-side actor that syncs tensors via P2P collectives and reads results from a Channel."""

    def sync_and_collect(
        self,
        rollout_group_name: str,
        active_ranks: list[int],
        channel: Channel,
        step: int,
        use_cuda: bool = True,
    ) -> dict[int, tuple[int, float]]:
        device = (
            torch.device(
                f"{self.torch_device_type}:{self.torch_platform.current_device()}"
            )
            if (
                use_cuda and self.has_accelerator and self.torch_platform.is_available()
            )
            else torch.device("cpu")
        )
        weight = torch.full((128,), float(step + 1), dtype=torch.float32, device=device)
        send_works = [
            self.send(weight, rollout_group_name, rank, async_op=True)
            for rank in active_ranks
        ]
        for work in send_works:
            work.wait()

        results: dict[int, tuple[int, float]] = {}
        for _ in active_ranks:
            item = channel.get(key=f"step_{step}")
            results[item["rank"]] = (item["node_rank"], item["sum"])
        return results

    def send_burst(
        self,
        rollout_group_name: str,
        target_rank: int,
        count: int,
        step: int,
        use_cuda: bool = True,
    ) -> int:
        device = (
            torch.device(
                f"{self.torch_device_type}:{self.torch_platform.current_device()}"
            )
            if (
                use_cuda and self.has_accelerator and self.torch_platform.is_available()
            )
            else torch.device("cpu")
        )
        works = [
            self.send(
                torch.full(
                    (64,), float(step * 100 + i), dtype=torch.float32, device=device
                ),
                rollout_group_name,
                target_rank,
                async_op=True,
            )
            for i in range(count)
        ]
        for work in works:
            work.wait()
        return count

    def get_key(self, channel: Channel, key: str):
        return channel.get(key=key)


class ElasticRolloutWorker(Worker):
    """Rollout worker supporting deterministic crash injection for fault-recovery tests."""

    def __init__(self, crash_dir: Optional[str] = None):
        super().__init__()
        self._crash_dir = crash_dir

    def _maybe_crash(self, tag: str, crash_budget: int) -> None:
        if not self._crash_dir or crash_budget <= 0:
            return
        marker = os.path.join(self._crash_dir, f"{tag}_r{self._rank}.cnt")
        done = 0
        if os.path.exists(marker):
            with open(marker) as f:
                done = int(f.read().strip() or "0")
        if done < crash_budget:
            with open(marker, "w") as f:
                f.write(str(done + 1))
            os._exit(137)

    def whoami(self) -> tuple[int, int, int, int]:
        return (self._rank, self._cluster_node_rank, self._world_size, os.getpid())

    def rollout_step(
        self,
        actor_group_name: str,
        channel: Channel,
        step: int,
        crash_ranks: tuple[int, ...] = (),
        crash_budget: int = 0,
    ) -> tuple[int, int, float]:
        if self._rank in crash_ranks:
            self._maybe_crash(f"step_{step}", crash_budget)
        weight = self.recv(actor_group_name, 0)
        total = float(weight.float().sum().item())
        channel.put(
            {"rank": self._rank, "node_rank": self._cluster_node_rank, "sum": total},
            key=f"step_{step}",
        )
        return (self._rank, self._cluster_node_rank, total)

    def recv_burst(
        self,
        actor_group_name: str,
        count: int,
        crash_budget: int = 0,
        tag: str = "burst",
    ) -> list[float]:
        self._maybe_crash(tag, crash_budget)
        works = [self.recv(actor_group_name, 0, async_op=True) for _ in range(count)]
        return [float(work.wait().float()[0].item()) for work in works]

    def crash_always(self) -> None:
        os._exit(137)

    def hang_forever(self) -> int:
        time.sleep(120)
        return self._rank

    def put_key(self, channel: Channel, key: str, value) -> bool:
        channel.put(value, key=key)
        return True


def test_single_node_elastic_scaling_and_fault_recovery_e2e() -> None:
    """Single-node E2E: repeated scaling, multi-rank crashes, channel recovery, and failover=False."""
    orig_ray_init = ray.init
    orig_ray_address = os.environ.get("RAY_ADDRESS")
    orig_trace_path = os.environ.get(TRACE_PATH_ENV)
    with tempfile.TemporaryDirectory(prefix="rsn-") as tmpdir:
        crash_dir = os.path.join(tmpdir, "crashes")
        os.makedirs(crash_dir, exist_ok=True)
        trace_path = os.path.join(tmpdir, "scheduler_trace.jsonl")
        os.environ[TRACE_PATH_ENV] = trace_path

        def isolated_ray_init(*args, **kwargs):
            kwargs["address"] = "local"
            kwargs["_temp_dir"] = tmpdir
            kwargs["include_dashboard"] = True
            kwargs["dashboard_port"] = _free_port()
            kwargs["num_cpus"] = 12
            ctx = orig_ray_init(*args, **kwargs)
            os.environ["RAY_ADDRESS"] = ctx.address_info["gcs_address"]
            return ctx

        ray.init = isolated_ray_init
        try:
            cluster = Cluster(num_nodes=1)
            use_cuda = cluster.num_accelerators >= 4

            actor = ElasticActorWorker.create_group().launch(
                cluster=cluster,
                name="E2ESingleActor",
                placement_strategy=(
                    FlexiblePlacementStrategy([[0]])
                    if use_cuda
                    else NodePlacementStrategy([0])
                ),
            )
            rollout = ElasticRolloutWorker.create_group(crash_dir=crash_dir).launch(
                cluster=cluster,
                name="E2ESingleRollout",
                placement_strategy=(
                    FlexiblePlacementStrategy([[1]])
                    if use_cuda
                    else NodePlacementStrategy([0])
                ),
                max_restarts=-1,
                max_func_retries=-1,
            )
            channel = Channel.create(
                name="e2e_single_ch", distributed=True, auto_recovery=True
            )

            # 1. Multi-cycle elastic scale_up / scale_down / force scale_down / rank reuse.
            scale_plan = [
                ("up", [[2]], [0, 1]),
                ("up", [[3]], [0, 1, 2]),
                ("down", [1], [0, 2]),
                ("up", [[2]], [0, 1, 2]),
                ("force_down", [0], [1, 2]),
                ("up", [[1]], [0, 1, 2]),
            ]
            for step, (action, arg, expected_ranks) in enumerate(scale_plan):
                if action == "up":
                    strat = (
                        FlexiblePlacementStrategy(arg)
                        if use_cuda
                        else NodePlacementStrategy([0] * len(arg))
                    )
                    rollout.scale_up(strat)
                elif action == "down":
                    rollout.scale_down(arg)
                else:
                    rollout.scale_down(arg, force=True)

                actual_ranks = sorted(r for r, _, _, _ in rollout.whoami().wait())
                assert actual_ranks == expected_ranks

                actor_work = actor.sync_and_collect(
                    "E2ESingleRollout", expected_ranks, channel, step, use_cuda=use_cuda
                )
                rollout_work = rollout.rollout_step("E2ESingleActor", channel, step)
                received = actor_work.wait()[0]
                rollout_work.wait()
                expected_sum = 128.0 * (step + 1)
                assert sorted(received.keys()) == expected_ranks
                assert all(
                    abs(val - expected_sum) < 1e-3 for _, val in received.values()
                )

            # 2. Simultaneous 2-rank crashes + in-flight ChannelWorker crash & recovery.
            for step in range(100, 102):
                crash_pair = (step % 3, (step + 1) % 3)
                actor_work = actor.sync_and_collect(
                    "E2ESingleRollout", [0, 1, 2], channel, step, use_cuda=use_cuda
                )
                rollout_work = rollout.rollout_step(
                    "E2ESingleActor",
                    channel,
                    step,
                    crash_ranks=crash_pair,
                    crash_budget=1,
                )
                received = actor_work.wait()[0]
                rollout_work.wait()
                expected_sum = 128.0 * (step + 1)
                assert sorted(received.keys()) == [0, 1, 2]
                assert all(
                    abs(val - expected_sum) < 1e-3 for _, val in received.values()
                )

            # Kill ChannelWorker while Actor is waiting on get() across processes.
            pending_get = actor.get_key(channel, "e2e_ch_recover")
            time.sleep(0.3)
            ray.kill(channel._channel_actors_by_rank[0], no_restart=True)
            time.sleep(0.5)
            assert rollout.execute_on(0).put_key(
                channel, "e2e_ch_recover", {"recovered": True}
            ).wait() == [True]
            assert pending_get.wait() == [{"recovered": True}]

            # 3. Concurrent async burst across POOL_SIZE queues with 2x crash recovery
            #    while a sibling group concurrently scales up and down.
            sibling = ElasticRolloutWorker.create_group().launch(
                cluster=cluster,
                name="E2ESiblingScale",
                placement_strategy=NodePlacementStrategy([0]),
            )
            scale_errors: list[BaseException] = []

            def scale_sibling() -> None:
                try:
                    for _ in range(3):
                        sibling.scale_up(NodePlacementStrategy([0]))
                        assert sorted(r for r, _, _, _ in sibling.whoami().wait()) == [
                            0,
                            1,
                        ]
                        sibling.scale_down([1])
                        assert sorted(r for r, _, _, _ in sibling.whoami().wait()) == [
                            0
                        ]
                except BaseException as exc:
                    scale_errors.append(exc)

            scale_thread = threading.Thread(target=scale_sibling)
            scale_thread.start()
            actor_burst = actor.send_burst(
                "E2ESingleRollout", 2, 16, 200, use_cuda=use_cuda
            )
            rollout_burst = rollout.execute_on(2).recv_burst(
                "E2ESingleActor", 16, crash_budget=2, tag="e2e_burst"
            )
            assert actor_burst.wait() == [16]
            assert sorted(rollout_burst.wait()[0]) == [
                float(20000 + i) for i in range(16)
            ]
            scale_thread.join(timeout=60)
            assert not scale_errors, scale_errors

            # 4. failover=False budget exhaustion + replacement scale_up.
            fragile = ElasticRolloutWorker.create_group(crash_dir=crash_dir).launch(
                cluster=cluster,
                name="E2EFragileRollout",
                placement_strategy=(
                    FlexiblePlacementStrategy([[1], [2]])
                    if use_cuda
                    else NodePlacementStrategy([0, 0])
                ),
                max_restarts=1,
                max_func_retries=1,
                failover=False,
            )
            try:
                fragile.execute_on(1).crash_always().wait()
                raise AssertionError("Expected WorkerGroupFuncExecutionError")
            except WorkerGroupFuncExecutionError as err:
                assert err.failed_ranks == [1]
            fragile.sync_worker_state()
            assert sorted(r for r, _, _, _ in fragile.whoami().wait()) == [0]
            fragile.scale_up(
                FlexiblePlacementStrategy([[2]])
                if use_cuda
                else NodePlacementStrategy([0])
            )
            assert sorted(r for r, _, _, _ in fragile.whoami().wait()) == [0, 1]

            # 5. Evict a worker stuck in a long-running call using force=True.
            stuck = ElasticRolloutWorker.create_group().launch(
                cluster=cluster,
                name="E2EStuckRollout",
                placement_strategy=NodePlacementStrategy([0, 0]),
                failover=False,
            )
            t_start = time.monotonic()
            hang_work = stuck.execute_on(1).hang_forever()
            time.sleep(0.5)
            stuck.scale_down([1], force=True)
            assert time.monotonic() - t_start < 15.0
            assert hang_work.wait() == [None]
            assert sorted(r for r, _, _, _ in stuck.whoami().wait()) == [0]

            channel.close()
            records = load_scheduler_trace(trace_path)
            events = {r["event"] for r in records}
            for required in (
                "worker_register",
                "worker_unregister",
                "coll_group_register",
                "scale_down_start",
                "scale_down_end",
                "scale_up_start",
                "scale_up_end",
                "topology_snapshot",
            ):
                assert required in events, (
                    f"Single-node E2E trace missing '{required}'; saw {sorted(events)}"
                )
            validate_scheduler_trace(records)
        finally:
            ray.init = orig_ray_init
            if ray.is_initialized():
                ray.shutdown()
            if orig_ray_address is None:
                os.environ.pop("RAY_ADDRESS", None)
            else:
                os.environ["RAY_ADDRESS"] = orig_ray_address
            if orig_trace_path is None:
                os.environ.pop(TRACE_PATH_ENV, None)
            else:
                os.environ[TRACE_PATH_ENV] = orig_trace_path


def test_multi_node_dynamic_join_node_death_and_rejoin_e2e() -> None:
    """Multi-node E2E: 2-node start, dynamic node 2 join, worker crash, node 1 SIGKILL, and rejoin."""
    orig_ray_address = os.environ.get("RAY_ADDRESS")
    orig_trace_path = os.environ.get(TRACE_PATH_ENV)
    procs: dict[str, tuple[subprocess.Popen, object]] = {}
    with tempfile.TemporaryDirectory(prefix="rmn-") as tmp_root:
        crash_dir = os.path.join(tmp_root, "crashes")
        os.makedirs(crash_dir, exist_ok=True)
        trace_path = os.path.join(tmp_root, "scheduler_trace.jsonl")
        os.environ[TRACE_PATH_ENV] = trace_path
        try:
            # 1. Start 2-node Ray cluster (head=node 0, worker=node 1).
            p0, head_addr, l0 = _start_ray_node(tmp_root, 0, num_cpus=4, num_gpus=1)
            procs["n0"] = (p0, l0)
            head_host, head_port_str = head_addr.rsplit(":", 1)
            head_port = int(head_port_str)

            def _head_ready() -> bool:
                assert p0.poll() is None, (
                    f"Ray head node exited early with code {p0.returncode}"
                )
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.settimeout(0.5)
                    return sock.connect_ex((head_host, head_port)) == 0

            _wait_until(_head_ready, timeout_s=30.0, description="Ray head GCS ready")

            p1, _, l1 = _start_ray_node(
                tmp_root, 1, head_addr=head_addr, num_cpus=4, num_gpus=1
            )
            procs["n1"] = (p1, l1)
            time.sleep(2.0)
            assert p1.poll() is None, (
                f"Ray worker node 1 exited early with code {p1.returncode}"
            )

            os.environ["RAY_ADDRESS"] = head_addr
            cluster = Cluster(num_nodes=2)
            assert cluster.num_nodes == 2
            assert cluster.num_alive_nodes == 2
            use_cuda = cluster.get_node_info(0).num_accelerators >= 4

            actor = ElasticActorWorker.create_group().launch(
                cluster=cluster,
                name="E2EMNActor",
                placement_strategy=(
                    FlexiblePlacementStrategy([[_global_gpu(cluster, 0, 0)]])
                    if use_cuda
                    else NodePlacementStrategy([0])
                ),
            )
            rollout = ElasticRolloutWorker.create_group(crash_dir=crash_dir).launch(
                cluster=cluster,
                name="E2EMNRollout",
                placement_strategy=(
                    FlexiblePlacementStrategy(
                        [[_global_gpu(cluster, 0, 1)], [_global_gpu(cluster, 1, 2)]]
                    )
                    if use_cuda
                    else NodePlacementStrategy([0, 1])
                ),
                max_restarts=-1,
                max_func_retries=-1,
            )
            channel = Channel.create(name="e2e_mn_ch", distributed=True)
            assert [(r, nr) for r, nr, _, _ in rollout.whoami().wait()] == [
                (0, 0),
                (1, 1),
            ]

            a_w = actor.sync_and_collect(
                "E2EMNRollout", [0, 1], channel, 1, use_cuda=use_cuda
            )
            r_w = rollout.rollout_step("E2EMNActor", channel, 1)
            assert a_w.wait()[0] == {0: (0, 256.0), 1: (1, 256.0)}
            r_w.wait()

            # 2. Dynamically join Node 2 mid-run and scale up onto Node 2.
            p2, _, l2 = _start_ray_node(
                tmp_root, 2, head_addr=head_addr, num_cpus=4, num_gpus=1
            )
            procs["n2"] = (p2, l2)
            _wait_until(
                lambda: cluster.num_alive_nodes == 3,
                timeout_s=30,
                description="node 2 dynamic join discovery",
            )
            assert cluster.num_nodes == 3
            assert [cluster.get_node_info(i).alive for i in range(3)] == [
                True,
                True,
                True,
            ]

            rollout.scale_up(
                FlexiblePlacementStrategy([[_global_gpu(cluster, 2, 3)]])
                if use_cuda
                else NodePlacementStrategy([2])
            )
            assert [(r, nr) for r, nr, _, _ in rollout.whoami().wait()] == [
                (0, 0),
                (1, 1),
                (2, 2),
            ]

            # 3. Cross-node 2x crash recovery on Node 2 with active P2P + distributed Channel.
            a_w = actor.sync_and_collect(
                "E2EMNRollout", [0, 1, 2], channel, 2, use_cuda=use_cuda
            )
            r_w = rollout.rollout_step(
                "E2EMNActor", channel, 2, crash_ranks=(2,), crash_budget=2
            )
            assert a_w.wait()[0] == {0: (0, 384.0), 1: (1, 384.0), 2: (2, 384.0)}
            r_w.wait()

            # 4. Hard-kill Node 1 raylet and verify degradation onto surviving nodes [0, 2].
            resilient = ElasticRolloutWorker.create_group().launch(
                cluster=cluster,
                name="E2EMNResilient",
                placement_strategy=(
                    FlexiblePlacementStrategy(
                        [
                            [_global_gpu(cluster, 0, 1)],
                            [_global_gpu(cluster, 1, 2)],
                            [_global_gpu(cluster, 2, 3)],
                        ]
                    )
                    if use_cuda
                    else NodePlacementStrategy([0, 1, 2])
                ),
                max_restarts=0,
                max_func_retries=0,
                failover=False,
            )
            rollout.set_failover_mode(False)

            _stop_ray_node(*procs.pop("n1"), hard=True)
            _wait_until(
                lambda: (
                    cluster.num_alive_nodes == 2 and not cluster.get_node_info(1).alive
                ),
                timeout_s=45,
                description="node 1 death detected by NodeManager",
            )
            assert cluster.num_nodes == 3
            assert [cluster.get_node_info(i).alive for i in range(3)] == [
                True,
                False,
                True,
            ]

            partial = resilient.whoami().wait()
            assert partial[0][:2] == (0, 0)
            assert partial[1] is None
            assert partial[2][:2] == (2, 2)
            assert [(r, nr) for r, nr, _, _ in resilient.whoami().wait()] == [
                (0, 0),
                (2, 2),
            ]

            surviving_ch = Channel.create(name="e2e_mn_surviving_ch", distributed=True)
            a_w = actor.sync_and_collect(
                "E2EMNResilient", [0, 2], surviving_ch, 3, use_cuda=use_cuda
            )
            r_w = resilient.rollout_step("E2EMNActor", surviving_ch, 3)
            assert a_w.wait()[0] == {0: (0, 512.0), 2: (2, 512.0)}
            r_w.wait()

            # 5. Rejoin Node 1 (RLINF_NODE_RANK=1) -> reclaim node_rank=1 -> scale back to 3 nodes.
            p1_rejoin, _, l1_rejoin = _start_ray_node(
                tmp_root,
                1,
                head_addr=head_addr,
                num_cpus=4,
                num_gpus=1,
                tag="r",
                port_slot=3,
            )
            procs["n1r"] = (p1_rejoin, l1_rejoin)
            _wait_until(
                lambda: cluster.num_alive_nodes == 3 and cluster.get_node_info(1).alive,
                timeout_s=30,
                description="node 1 rejoin reclaiming node_rank=1",
            )
            assert cluster.num_nodes == 3

            resilient.scale_up(
                FlexiblePlacementStrategy([[_global_gpu(cluster, 1, 2)]])
                if use_cuda
                else NodePlacementStrategy([1])
            )
            assert [(r, nr) for r, nr, _, _ in resilient.whoami().wait()] == [
                (0, 0),
                (1, 1),
                (2, 2),
            ]

            a_w = actor.sync_and_collect(
                "E2EMNResilient", [0, 1, 2], surviving_ch, 4, use_cuda=use_cuda
            )
            r_w = resilient.rollout_step("E2EMNActor", surviving_ch, 4)
            assert a_w.wait()[0] == {0: (0, 640.0), 1: (1, 640.0), 2: (2, 640.0)}
            r_w.wait()

            channel.close()
            surviving_ch.close()
            records = load_scheduler_trace(trace_path)
            events = {r["event"] for r in records}
            for required in (
                "worker_register",
                "worker_unregister",
                "coll_group_register",
                "scale_up_start",
                "scale_up_end",
                "topology_snapshot",
            ):
                assert required in events, (
                    f"Multi-node E2E trace missing '{required}'; saw {sorted(events)}"
                )
            validate_scheduler_trace(records)
        except Exception:
            for name in sorted(os.listdir(tmp_root)):
                node_log = os.path.join(tmp_root, name, "ray.log")
                if os.path.isfile(node_log):
                    print(f"=== {node_log} ===", flush=True)
                    with open(node_log, errors="replace") as f:
                        print(f.read()[-2000:], flush=True)
            raise
        finally:
            if ray.is_initialized():
                ray.shutdown()
            for key in list(procs.keys())[::-1]:
                _stop_ray_node(*procs.pop(key), hard=False)
            if orig_ray_address is None:
                os.environ.pop("RAY_ADDRESS", None)
            else:
                os.environ["RAY_ADDRESS"] = orig_ray_address
            if orig_trace_path is None:
                os.environ.pop(TRACE_PATH_ENV, None)
            else:
                os.environ[TRACE_PATH_ENV] = orig_trace_path
