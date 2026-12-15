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

"""Unit tests for zero-downtime dynamic rollout scaling."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from omegaconf import OmegaConf

from rlinf.elastic.rollout_scaler import (
    RolloutScaler,
    RolloutScaleRequest,
    status_file_for,
)
from rlinf.elastic.rollout_scaler import main as scaler_cli_main
from rlinf.runners.async_agent_runner import AsyncAgentRunner
from rlinf.workers.rollout.utils import (
    RolloutEngineStats,
    assign_rollout_targets_to_actors,
)


def _load_sglang_launcher_module():
    """Load launcher.py directly so CPU-only CI can test it without sglang installed."""
    launcher_path = (
        Path(__file__).resolve().parents[2]
        / "rlinf"
        / "workers"
        / "rollout"
        / "sglang"
        / "launcher.py"
    )
    pkg_name = "_rlinf_test_sglang_pkg"
    pkg_mod = types.ModuleType(pkg_name)
    pkg_mod.__path__ = [str(launcher_path.parent)]
    router_mod = types.ModuleType(f"{pkg_name}.router_worker")
    router_mod.SGLangRouterWorker = object
    server_mod = types.ModuleType(f"{pkg_name}.server_worker")
    server_mod.SGLangServerWorker = object

    injected = {
        pkg_name: pkg_mod,
        f"{pkg_name}.router_worker": router_mod,
        f"{pkg_name}.server_worker": server_mod,
    }
    saved = {k: sys.modules.get(k) for k in injected}
    sys.modules.update(injected)
    try:
        spec = importlib.util.spec_from_file_location(
            f"{pkg_name}.launcher", launcher_path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


# ---------------------------------------------------------------------------
# Lightweight fakes for WorkerGroup / Router / Actor / Buffer
# ---------------------------------------------------------------------------


class _FakeHandle:
    """In-memory handle mimicking WorkerGroupFuncResult."""

    def __init__(
        self, value=None, *, ready: bool = True, error: Exception | None = None
    ):
        self._value = value
        self._ready = ready
        self._error = error

    def done(self) -> bool:
        return self._ready

    def finish(self, value=None, *, error: Exception | None = None) -> None:
        self._value = value
        self._error = error
        self._ready = True

    def wait(self):
        if self._error is not None:
            raise self._error
        return self._value


class _FakeRolloutGroup:
    """Fake rollout WorkerGroup mimicking RLinf's scale_up/scale_down/failover API."""

    def __init__(self, initial_ranks: list[int], *, event_log: list[tuple]):
        self._active_ranks = sorted(initial_ranks)
        self._registered_ranks = set(initial_ranks)
        self._exec_ranks: list[int] | None = None
        self._failover = True
        self._event_log = event_log
        self._urls: dict[int, str] = {
            r: f"http://10.0.0.1:{30000 + r}" for r in initial_ranks
        }
        self._running_states: dict[int, RolloutEngineStats] = {}
        self.pending_init_handles: dict[tuple[int, ...], _FakeHandle] = {}
        self.init_calls: list[dict] = []
        self.sync_error: Exception | None = None
        self.defer_init = True
        self._cluster = SimpleNamespace()

    @property
    def worker_info_list(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(rank=r) for r in sorted(self._active_ranks)]

    @property
    def active_ranks(self) -> list[int]:
        return sorted(self._active_ranks)

    def _consume_target(self) -> tuple[list[int], bool]:
        ranks = (
            list(self._exec_ranks)
            if self._exec_ranks is not None
            else sorted(self._active_ranks)
        )
        failover = self._failover
        self._exec_ranks = None
        return ranks, failover

    def set_failover_mode(self, failover: bool) -> None:
        self._failover = failover

    def execute_on(self, *ranks: int):
        self._exec_ranks = list(ranks)
        return self

    def scale_up(self, placement_strategy):
        count = len(placement_strategy._hardware_ranks_list)
        active = set(self._active_ranks)
        reusable = [r for r in sorted(self._registered_ranks) if r not in active][
            :count
        ]
        next_rank = max(self._registered_ranks) + 1 if self._registered_ranks else 0
        while len(reusable) < count:
            reusable.append(next_rank)
            next_rank += 1
        new_ranks = reusable
        self._registered_ranks.update(new_ranks)
        self._active_ranks = sorted(active | set(new_ranks))
        for r in new_ranks:
            self._urls[r] = f"http://10.0.0.1:{30000 + r}"
        self._event_log.append(("scale_up", list(new_ranks)))
        return self

    def scale_down(self, ranks: list[int], force: bool = False):
        removed = []
        for r in ranks:
            if r in self._active_ranks:
                self._active_ranks.remove(r)
                removed.append(r)
        self._event_log.append(("scale_down", list(removed)))
        self._event_log.append(("scale_down_detail", list(removed), force))
        return self

    def init_worker(self, actor_weight_rank_by_instance=None):
        ranks, failover = self._consume_target()
        self.init_calls.append(
            {
                "ranks": ranks,
                "failover": failover,
                "actor_weight_rank_by_instance": actor_weight_rank_by_instance,
            }
        )
        self._event_log.append(("init_worker", ranks, failover))
        handle = _FakeHandle(ready=not self.defer_init)
        self.pending_init_handles[tuple(ranks)] = handle
        return handle

    def get_server_url(self):
        ranks, _ = self._consume_target()
        dead = getattr(self, "dead_ranks", set())
        for r in ranks:
            if r in dead:
                return _FakeHandle(error=RuntimeError(f"Worker rank {r} died"))
        return _FakeHandle([self._urls.get(r) for r in ranks])

    def pause_generation(self, mode: str):
        ranks, _ = self._consume_target()
        self._event_log.append(("pause_generation", ranks, mode))
        return _FakeHandle(None)

    def continue_generation(self):
        ranks, _ = self._consume_target()
        self._event_log.append(("continue_generation", ranks))
        return _FakeHandle(None)

    def sync_model_from_actor(self, version: int | None = None):
        ranks, failover = self._consume_target()
        self._event_log.append(("sync_model_from_actor", ranks, version))
        self._event_log.append(("sync_model_from_actor_fo", ranks, failover))
        if self.sync_error is not None:
            return _FakeHandle(error=self.sync_error)
        return _FakeHandle(None)

    def check_running_state(self):
        ranks, _ = self._consume_target()
        self._event_log.append(("check_running_state", ranks))
        return _FakeHandle(
            [self._running_states.get(r, RolloutEngineStats()) for r in ranks]
        )

    def abort_generation(self):
        ranks, _ = self._consume_target()
        self._event_log.append(("abort_generation", ranks))
        return _FakeHandle(None)

    def stop(self):
        ranks, _ = self._consume_target()
        self._event_log.append(("rollout_stop", ranks))
        dead = getattr(self, "dead_ranks", set())
        for r in ranks:
            if r in dead:
                return _FakeHandle(error=RuntimeError(f"Worker rank {r} died on stop"))
        return _FakeHandle(None)


class _FakeActorGroup:
    """Fake actor WorkerGroup tracking per-actor rollout weight targets."""

    def __init__(
        self,
        initial_targets: dict[int, list[tuple[int, int]]],
        *,
        event_log: list[tuple],
    ):
        self.targets: dict[int, list[tuple[int, int]]] = {
            rank: list(t) for rank, t in initial_targets.items()
        }
        self._event_log = event_log
        self._failover = True
        self.forbid_query_rpc = True
        self.sync_handle_ready = True
        self.last_failover_by_op: dict[str, bool] = {}

    def set_failover_mode(self, failover: bool) -> None:
        self._failover = failover

    def _record_failover(self, op: str) -> bool:
        fo = self._failover
        self.last_failover_by_op[op] = fo
        return fo

    def get_rollout_weight_dst_ranks(self):
        self._record_failover("get_targets")
        if self.forbid_query_rpc:
            raise AssertionError(
                "RolloutScaler must not block on actor.get_rollout_weight_dst_ranks() "
                "while actor may be busy in run_training()."
            )
        ordered = [list(self.targets[r]) for r in sorted(self.targets)]
        return _FakeHandle(ordered)

    def add_rollout_weight_dst_ranks(self, additions: dict[int, list[tuple[int, int]]]):
        self._record_failover("add_targets")
        self._event_log.append(("actor_add_targets", additions))
        for actor_rank, pairs in additions.items():
            cur = self.targets.setdefault(actor_rank, [])
            for pair in pairs:
                if pair not in cur:
                    cur.append(pair)
        return _FakeHandle([list(self.targets[r]) for r in sorted(self.targets)])

    def remove_rollout_weight_dst_ranks(self, targets: list[tuple[int, int]]):
        self._record_failover("remove_targets")
        self._event_log.append(("actor_remove_targets", list(targets)))
        remove_set = set(targets)
        for actor_rank in self.targets:
            self.targets[actor_rank] = [
                p for p in self.targets[actor_rank] if p not in remove_set
            ]
        return _FakeHandle([list(self.targets[r]) for r in sorted(self.targets)])

    def sync_model_to_rollout(self):
        self._record_failover("sync_model_to_rollout")
        self._event_log.append(("actor_sync_model_to_rollout",))
        return _FakeHandle(None, ready=self.sync_handle_ready)

    def del_reshard_state_dict(self):
        self._record_failover("del_reshard")
        self._event_log.append(("actor_del_reshard",))
        return _FakeHandle(None)


class _FakeRouter:
    def __init__(self, *, event_log: list[tuple]):
        self.registered: list[str] = []
        self._event_log = event_log
        self.fail_on_url: str | None = None
        self._failover = True
        self.failover_calls: list[tuple[str, bool]] = []

    def set_failover_mode(self, failover: bool) -> None:
        self._failover = failover

    def _record_failover(self, op: str) -> bool:
        fo = self._failover
        self.failover_calls.append((op, fo))
        return fo

    def register_server(self, url: str):
        self._record_failover("register_server")
        self._event_log.append(("router_register", url))
        if self.fail_on_url == url:
            return _FakeHandle(error=RuntimeError(f"Failed to register {url}"))
        self.registered.append(url)
        return _FakeHandle({"url": url})

    def unregister_server(self, url: str):
        self._record_failover("unregister_server")
        self._event_log.append(("router_unregister", url))
        if url in self.registered:
            self.registered.remove(url)
        return _FakeHandle(None)

    def stop(self):
        self._record_failover("stop")
        self._event_log.append(("router_stop",))
        return _FakeHandle(None)


class _FakeRolloutBuffer:
    def __init__(self, *, event_log: list[tuple]):
        self.max_inflight = 16
        self.max_buffered = 8
        self._event_log = event_log
        self._failover = True
        self.last_failover: bool | None = None

    def set_failover_mode(self, failover: bool) -> None:
        self._failover = failover

    def update_capacity(self, max_inflight_groups=None, max_buffered_groups=None):
        self.last_failover = self._failover
        self._event_log.append(
            ("buffer_update_capacity", max_inflight_groups, max_buffered_groups)
        )
        if max_inflight_groups is not None:
            self.max_inflight = max_inflight_groups
        if max_buffered_groups is not None:
            self.max_buffered = max_buffered_groups
        return _FakeHandle([(self.max_inflight, self.max_buffered)])


class _FakePlacement:
    """Minimal ModelParallelComponentPlacement stub for disaggregated TP2 rollout."""

    def __init__(
        self,
        *,
        actor_hw: list[int] = (0, 1),
        rollout_hw: list[int] = (4, 5, 6, 7),
        rollout_tp_size: int = 2,
        rollout_nnodes: int = 1,
    ):
        self.is_disaggregated = True
        self.components = ["actor", "rollout"]
        self._hw = {"actor": list(actor_hw), "rollout": list(rollout_hw)}
        self.actor_world_size = len(actor_hw)
        self.rollout_tp_size = rollout_tp_size
        self.rollout_nnodes_per_model_instance = rollout_nnodes
        self.rollout_gpus_per_process = rollout_tp_size // rollout_nnodes
        self.rollout_num_model_instances = len(rollout_hw) // rollout_tp_size

    def get_hardware_ranks(self, comp: str) -> list[int]:
        return list(self._hw[comp])

    def rollout_model_instance_id(self, rank: int) -> int:
        return rank // self.rollout_nnodes_per_model_instance

    def rollout_node_rank_in_model_instance(self, rank: int) -> int:
        return rank % self.rollout_nnodes_per_model_instance

    def rollout_model_instance_entry_process_rank(self, instance_id: int) -> int:
        return instance_id * self.rollout_nnodes_per_model_instance


def _build_runner_with_scaler(control_file: str | None = None):
    """Assemble an AsyncAgentRunner wired with in-memory fakes and a real RolloutScaler."""
    event_log: list[tuple] = []
    placement = _FakePlacement(
        actor_hw=[0, 1], rollout_hw=[4, 5, 6, 7], rollout_tp_size=2
    )
    rollout = _FakeRolloutGroup([0, 1], event_log=event_log)
    actor = _FakeActorGroup(
        {0: [(0, 0), (1, 0)], 1: [(0, 1), (1, 1)]}, event_log=event_log
    )
    router = _FakeRouter(event_log=event_log)
    router.registered = [rollout._urls[0], rollout._urls[1]]
    buffer = _FakeRolloutBuffer(event_log=event_log)

    runner = AsyncAgentRunner.__new__(AsyncAgentRunner)
    runner.cfg = OmegaConf.create(
        {
            "rollout": {
                "pause_mode": "retract",
                "sglang": {"backend_type": "server"},
            },
            "data": {"rollout_batch_size": 4},
        }
    )
    runner.component_placement = placement
    runner.rollout = rollout
    runner.actor = actor
    runner.rollout_buffer = buffer
    runner.pause_mode = "retract"
    runner.solid_rollouts = {}
    runner._session_router = router
    runner._session_server = None
    runner._session_serve_handles = []
    runner._rollout_loaded_versions = {0: 0, 1: 0}
    runner.timer = lambda _name: nullcontext()
    runner._rollout_scaler = RolloutScaler(
        runner,
        cluster=rollout._cluster,
        control_file=control_file,
        poll_interval_s=0.0,
    )
    runner._rollout_scaler.register_initial_urls([rollout._urls[0], rollout._urls[1]])
    return runner, event_log


# ---------------------------------------------------------------------------
# Tests: target assignment & actor-side dynamic target management
# ---------------------------------------------------------------------------


class TestAssignRolloutTargetsToActors:
    def test_least_loaded_incremental_assignment(self):
        # Actor 0 has 3 targets, actor 1 has 1 target -> actor 1 gets filled first.
        actor_additions, per_inst = assign_rollout_targets_to_actors(
            actor_world_size=2,
            current_target_counts={0: 3, 1: 1},
            new_instance_entry_ranks={2: 2, 3: 3},
            rollout_tp_size=2,
        )
        # 4 new (entry, tp) pairs distributed onto (3, 1) -> final loads (4, 4):
        # actor 1 gets 3 new targets, actor 0 gets 1.
        assert len(actor_additions.get(1, [])) == 3
        assert len(actor_additions.get(0, [])) == 1
        assert set(per_inst.keys()) == {2, 3}
        for inst_id, entry_rank in {2: 2, 3: 3}.items():
            for tp_rank in range(2):
                owner = per_inst[inst_id][tp_rank]
                assert (entry_rank, tp_rank) in actor_additions[owner]

    def test_multi_node_entry_ranks(self):
        actor_additions, per_inst = assign_rollout_targets_to_actors(
            actor_world_size=4,
            current_target_counts={0: 1, 1: 1, 2: 1, 3: 1},
            new_instance_entry_ranks={2: 4},
            rollout_tp_size=4,
        )
        assert per_inst == {2: {0: 0, 1: 1, 2: 2, 3: 3}}
        assert actor_additions == {
            0: [(4, 0)],
            1: [(4, 1)],
            2: [(4, 2)],
            3: [(4, 3)],
        }

    def test_validation_errors(self):
        with pytest.raises(ValueError, match="actor_world_size"):
            assign_rollout_targets_to_actors(
                actor_world_size=0,
                current_target_counts={},
                new_instance_entry_ranks={0: 0},
                rollout_tp_size=2,
            )
        with pytest.raises(ValueError, match="rollout_tp_size"):
            assign_rollout_targets_to_actors(
                actor_world_size=2,
                current_target_counts={},
                new_instance_entry_ranks={0: 0},
                rollout_tp_size=0,
            )
        assert assign_rollout_targets_to_actors(
            actor_world_size=2,
            current_target_counts={0: 1, 1: 1},
            new_instance_entry_ranks={},
            rollout_tp_size=2,
        ) == ({}, {})


class TestActorDynamicRolloutTargets:
    def test_fsdp_actor_add_and_remove_targets(self):
        from rlinf.workers.actor.fsdp_actor_worker import FSDPActor

        actor = object.__new__(FSDPActor)
        actor._rank = 0
        actor.is_disaggregated = True
        actor._rollout_group_name = "RolloutGroup"
        actor._weight_dst_rank_in_rollout = [(0, 0), (1, 0)]
        actor.log_info = lambda *_args, **_kwargs: None

        assert actor.get_rollout_weight_dst_ranks() == [(0, 0), (1, 0)]

        # Adding targets for rank 0 and rank 1 only mutates rank 0 and deduplicates
        updated = actor.add_rollout_weight_dst_ranks({0: [(1, 0), (2, 0)], 1: [(2, 1)]})
        assert updated == [(0, 0), (1, 0), (2, 0)]
        assert actor._weight_dst_rank_in_rollout == [(0, 0), (1, 0), (2, 0)]

        # Removing removes only matching pairs (P2P collective teardown is automatic on scale_down)
        remaining = actor.remove_rollout_weight_dst_ranks([(1, 0), (2, 1)])
        assert remaining == [(0, 0), (2, 0)]
        assert actor._weight_dst_rank_in_rollout == [(0, 0), (2, 0)]

    def test_megatron_actor_add_remove_and_rebuild_coords(self):
        torch = pytest.importorskip("torch")
        try:
            import rlinf.workers.actor.megatron_actor_worker as mg_mod
            from rlinf.utils.placement import RolloutSyncMode
            from rlinf.workers.actor.megatron_actor_worker import MegatronActor
        except ModuleNotFoundError:
            pytest.skip("Megatron-LM not installed in this environment")

        actor = object.__new__(MegatronActor)
        actor._rank = 0
        actor.rollout_sync_mode = RolloutSyncMode.DISAGGREGATED
        actor.rollout_group_name = "RolloutGroup"
        actor._weight_dst_rank_in_rollout = [(0, 0)]
        actor.cfg = OmegaConf.create(
            {"rollout": {"sglang": {"enable_dp_lm_head": False}}}
        )
        actor.component_placement = SimpleNamespace(
            rollout_attn_tp_size=2, rollout_ep_size=1
        )
        actor.log_info = lambda *_args, **_kwargs: None

        identity_flag = {"value": None}
        actor.rollout_weights_reshard = SimpleNamespace(
            config=SimpleNamespace(enable_dp_attention=False, reshard_tp_size=2),
            set_tp_gather_is_identity=lambda v: identity_flag.__setitem__("value", v),
        )
        fake_ps = SimpleNamespace(
            get_tensor_model_parallel_world_size=lambda: 2,
            get_tensor_model_parallel_rank=lambda: 0,
            get_tensor_model_parallel_group=lambda: None,
        )

        with (
            mock.patch.object(mg_mod, "parallel_state", fake_ps),
            mock.patch.object(torch.distributed, "all_reduce", return_value=None),
        ):
            actor._rebuild_rollout_weight_target_coords()
            assert actor.num_weight_targets == 1
            assert actor.dst_tp_rank == [0]
            assert identity_flag["value"] is True

            # Add a second target -> num_weight_targets == 2, identity no longer holds
            updated = actor.add_rollout_weight_dst_ranks({0: [(2, 1)]})
            assert updated == [(0, 0), (2, 1)]
            assert actor.num_weight_targets == 2
            assert actor.dst_tp_rank == [0, 1]
            assert identity_flag["value"] is False

            # Remove (2, 1) -> back to single matching target
            remaining = actor.remove_rollout_weight_dst_ranks([(2, 1)])
            assert remaining == [(0, 0)]
            assert actor.num_weight_targets == 1
            assert actor.dst_tp_rank == [0]
            assert identity_flag["value"] is True


# ---------------------------------------------------------------------------
# Tests: standalone SGLangServerWorker + SGLangRouterWorker launcher helpers
# ---------------------------------------------------------------------------


class TestStandaloneSGLangServerScaling:
    def test_scale_out_and_scale_in_servers(self):
        launcher = _load_sglang_launcher_module()
        event_log: list[tuple] = []

        class _FakeServerGroup(_FakeRolloutGroup):
            def init_server(self):
                ranks, fail_fast = self._consume_target()
                self._event_log.append(("init_server", ranks, fail_fast))
                return _FakeHandle(None)

        servers = _FakeServerGroup([0], event_log=event_log)
        router = _FakeRouter(event_log=event_log)
        router.registered = [servers._urls[0]]

        new_ranks, new_urls = launcher.scale_out_sglang_servers(
            servers,
            router,
            hardware_ranks_list=[[2, 3], [4, 5]],
        )
        assert new_ranks == [1, 2]
        assert new_urls == [servers._urls[1], servers._urls[2]]
        assert router.registered == [
            servers._urls[0],
            servers._urls[1],
            servers._urls[2],
        ]
        assert ("init_server", [1, 2], False) in event_log
        assert servers._failover is True

        removed_ranks, removed_urls = launcher.scale_in_sglang_servers(
            servers, router, ranks=[1]
        )
        assert removed_ranks == [1]
        assert removed_urls == [servers._urls[1]]
        assert servers.active_ranks == [0, 2]
        assert servers._urls[1] not in router.registered

    def test_scale_out_servers_rollback_on_router_register_failure(self):
        launcher = _load_sglang_launcher_module()
        event_log: list[tuple] = []

        class _FakeServerGroup(_FakeRolloutGroup):
            def init_server(self):
                ranks, failover = self._consume_target()
                self._event_log.append(("init_server", ranks, failover))
                return _FakeHandle(None)

        servers = _FakeServerGroup([0], event_log=event_log)
        router = _FakeRouter(event_log=event_log)
        router.registered = [servers._urls[0]]
        # Fail registration on the second newly added server (rank 2)
        router.fail_on_url = "http://10.0.0.1:30002"

        with pytest.raises(RuntimeError, match="Failed to register"):
            launcher.scale_out_sglang_servers(
                servers,
                router,
                hardware_ranks_list=[[2, 3], [4, 5]],
            )

        # Rank 1's URL was rolled back from router, both new ranks stopped & removed
        assert router.registered == [servers._urls[0]]
        assert servers.active_ranks == [0]
        assert ("router_unregister", "http://10.0.0.1:30001") in event_log
        assert ("scale_down", [1, 2]) in event_log
        assert all(fo is False for _, fo in router.failover_calls)
        assert router._failover is True

    def test_scale_in_servers_unregisters_healthy_when_one_rank_is_dead(self):
        launcher = _load_sglang_launcher_module()
        event_log: list[tuple] = []

        servers = _FakeRolloutGroup([0, 1, 2], event_log=event_log)
        servers.dead_ranks = {1}
        router = _FakeRouter(event_log=event_log)
        router.registered = [servers._urls[0], servers._urls[1], servers._urls[2]]

        removed_ranks, removed_urls = launcher.scale_in_sglang_servers(
            servers, router, ranks=[1, 2]
        )
        assert removed_ranks == [1, 2]
        # Healthy rank 2 was still queried and unregistered despite rank 1 failing
        assert removed_urls == [servers._urls[2]]
        assert servers._urls[2] not in router.registered
        assert servers.active_ranks == [0]
        assert all(fo is False for _, fo in router.failover_calls)


# ---------------------------------------------------------------------------
# Tests: RolloutScaler + AsyncAgentRunner full zero-downtime orchestration
# ---------------------------------------------------------------------------


class TestRolloutScalerAndAsyncAgentRunner:
    def test_scale_out_overlap_warmup_and_atomic_promotion(self):
        runner, event_log = _build_runner_with_scaler()

        # 1. Trigger scale-out onto idle GPUs [2, 3]
        resp = runner.request_rollout_scale_out(
            hardware_ranks=[[2, 3]],
            max_inflight_groups=24,
            max_buffered_groups=12,
            request_id="req-out-1",
        )
        assert resp["status"] == "warming_up"
        assert resp["instance_ids"] == [2]
        assert runner.rollout.active_ranks == [0, 1, 2]
        assert runner.rollout.init_calls[-1]["ranks"] == [2]
        assert runner.rollout.init_calls[-1]["failover"] is False
        assert runner.rollout._failover is True
        assert set(runner.rollout.init_calls[-1]["actor_weight_rank_by_instance"]) == {
            2
        }

        # 2. A weight sync occurring WHILE instance 2 is warming up must NOT touch rank 2
        event_log.clear()
        runner._sync_weights_for_instances(version=1)
        assert ("pause_generation", [0, 1], "retract") in event_log
        assert ("sync_model_from_actor", [0, 1], 1) in event_log
        assert ("continue_generation", [0, 1]) in event_log
        assert not any(ev[0] == "actor_add_targets" for ev in event_log)
        assert runner._rollout_loaded_versions == {0: 1, 1: 1}

        # 3. Finish warmup -> poll transitions to ready_for_sync
        runner.rollout.pending_init_handles[(2,)].finish()
        runner._poll_rollout_scaling(force=True)
        status = runner.get_rollout_scaling_status()
        assert status["pending_scale_outs"][0]["state"] == "ready_for_sync"

        # 4. Next weight-sync window atomically promotes instance 2
        event_log.clear()
        runner._sync_weights_for_instances(version=2)

        # Verify exact critical ordering:
        # pause [0,1] -> actor_add_targets -> sync [0,1,2] -> continue [0,1] -> register URL -> update buffer
        op_names = [ev[0] for ev in event_log]
        assert op_names.index("pause_generation") < op_names.index("actor_add_targets")
        assert op_names.index("actor_add_targets") < op_names.index(
            "sync_model_from_actor"
        )
        assert op_names.index("sync_model_from_actor") < op_names.index(
            "continue_generation"
        )
        assert op_names.index("continue_generation") < op_names.index("router_register")
        assert op_names.index("router_register") < op_names.index(
            "buffer_update_capacity"
        )

        assert ("pause_generation", [0, 1], "retract") in event_log
        assert ("sync_model_from_actor", [0, 1, 2], 2) in event_log
        assert ("sync_model_from_actor_fo", [0, 1, 2], False) in event_log
        assert ("continue_generation", [0, 1]) in event_log
        assert ("router_register", runner.rollout._urls[2]) in event_log
        assert runner.actor.last_failover_by_op["add_targets"] is False
        assert runner.actor.last_failover_by_op["sync_model_to_rollout"] is False
        assert runner.rollout_buffer.last_failover is False
        assert all(fo is False for _, fo in runner._session_router.failover_calls)
        assert runner.actor._failover is True
        assert runner.rollout._failover is True
        assert runner._session_router._failover is True
        assert runner.rollout_buffer._failover is True
        assert runner._rollout_loaded_versions == {0: 2, 1: 2, 2: 2}
        assert runner.rollout_buffer.max_inflight == 24
        assert runner.rollout_buffer.max_buffered == 12
        assert len(runner.get_rollout_scaling_status()["active_instances"]) == 3
        assert runner.get_rollout_scaling_status()["pending_scale_outs"] == []

    def test_warmup_failure_rolls_back_and_releases_gpus(self):
        runner, event_log = _build_runner_with_scaler()

        resp = runner.request_rollout_scale_out(
            hardware_ranks=[[2, 3]], request_id="req-oom"
        )
        assert resp["status"] == "warming_up"

        # Simulate OOM during SGLang engine warmup on rank 2
        runner.rollout.pending_init_handles[(2,)].finish(
            error=RuntimeError("CUDA out of memory")
        )
        runner._poll_rollout_scaling(force=True)

        assert runner.rollout.active_ranks == [0, 1]
        assert runner.get_rollout_scaling_status()["pending_scale_outs"] == []
        assert runner.get_rollout_scaling_status()["history"][-1]["status"] == "failed"

        # Healthy instances sync uninterrupted
        event_log.clear()
        runner._sync_weights_for_instances(version=1)
        assert ("sync_model_from_actor", [0, 1], 1) in event_log

        # Freed GPUs [2, 3] can be requested again on retry (reusing freed rank 2)
        retry = runner.request_rollout_scale_out(
            hardware_ranks=[[2, 3]], request_id="req-retry"
        )
        assert retry["status"] == "warming_up"
        assert retry["instance_ids"] == [2]

    def test_validation_rejects_overlaps_and_bad_requests(self):
        runner, _ = _build_runner_with_scaler()

        # Actor GPUs [0, 1]
        r1 = runner.request_rollout_scale_out(
            hardware_ranks=[[0, 1]], request_id="bad-1"
        )
        assert r1["status"] == "failed"
        assert "already allocated" in r1["detail"]

        # Active rollout GPUs [4, 5]
        r2 = runner.request_rollout_scale_out(
            hardware_ranks=[[4, 5]], request_id="bad-2"
        )
        assert r2["status"] == "failed"

        # Wrong TP GPU count per process
        r3 = runner.request_rollout_scale_out(hardware_ranks=[[2]], request_id="bad-3")
        assert r3["status"] == "failed"
        assert "exactly 2" in r3["detail"]

        # Duplicate GPUs in single request
        r4 = runner.request_rollout_scale_out(
            hardware_ranks=[[2, 2]], request_id="bad-4"
        )
        assert r4["status"] == "failed"

        # Invalid buffer limits rejected up front before spawning
        r5 = runner.request_rollout_scale_out(
            hardware_ranks=[[2, 3]], max_inflight_groups=0, request_id="bad-5"
        )
        assert r5["status"] == "failed"
        assert runner.rollout.active_ranks == [0, 1]

        r6 = runner.request_rollout_scale_out(
            hardware_ranks=[[2, 3]], max_buffered_groups=2, request_id="bad-6"
        )
        assert r6["status"] == "failed"
        assert runner.rollout.active_ranks == [0, 1]

        # Pending GPUs cannot be double-booked by a second concurrent scale-out
        ok = runner.request_rollout_scale_out(
            hardware_ranks=[[2, 3]], request_id="ok-1"
        )
        assert ok["status"] == "warming_up"
        dup = runner.request_rollout_scale_out(
            hardware_ranks=[[2, 3]], request_id="bad-7"
        )
        assert dup["status"] == "failed"
        assert "already allocated" in dup["detail"]

    def test_scale_in_lifecycle_and_gpu_reuse(self):
        runner, event_log = _build_runner_with_scaler()
        runner.rollout.defer_init = False

        # Scale out instance 2 on [2, 3] and promote at version 1
        runner.request_rollout_scale_out(hardware_ranks=[[2, 3]], request_id="out-1")
        runner._sync_weights_for_instances(version=1)
        assert set(runner._rollout_loaded_versions) == {0, 1, 2}

        # Queue scale-in for instance 2 with drain_timeout_s=0 so it aborts immediately if busy
        runner.rollout._running_states[2] = RolloutEngineStats(num_running_reqs=1)
        resp = runner.request_rollout_scale_in(
            instance_ids=[2],
            max_inflight_groups=16,
            drain_timeout_s=0.0,
            request_id="in-1",
        )
        assert resp["status"] == "queued"

        # Refuses scaling down to 0 active instances
        bad = runner.request_rollout_scale_in(instance_ids=[0, 1], request_id="in-all")
        assert bad["status"] == "failed"
        assert "at least 1 active" in bad["detail"]

        # Next sync window drains/aborts, detaches actor, stops & removes rank 2
        event_log.clear()
        runner._sync_weights_for_instances(version=2)

        assert ("router_unregister", runner.rollout._urls[2]) in event_log
        assert ("abort_generation", [2]) in event_log
        assert ("actor_remove_targets", [(2, 0), (2, 1)]) in event_log
        assert ("scale_down", [2]) in event_log
        assert ("buffer_update_capacity", 16, None) in event_log
        assert ("sync_model_from_actor", [0, 1], 2) in event_log
        op_names = [ev[0] for ev in event_log]
        assert op_names.index("scale_down") < op_names.index("buffer_update_capacity")
        assert runner.actor.last_failover_by_op["remove_targets"] is False
        assert runner.rollout_buffer.last_failover is False
        assert all(fo is False for _, fo in runner._session_router.failover_calls)
        assert runner._rollout_loaded_versions == {0: 2, 1: 2}
        assert runner.rollout.active_ranks == [0, 1]

        # Freed GPUs [2, 3] can be scaled out again reusing freed rank 2
        resp2 = runner.request_rollout_scale_out(
            hardware_ranks=[[2, 3]], request_id="out-2"
        )
        assert resp2["status"] == "warming_up"
        assert resp2["instance_ids"] == [2]

    def test_promotion_sync_failure_rolls_back_actor_and_workers(self):
        runner, event_log = _build_runner_with_scaler()
        runner.rollout.defer_init = False

        runner.request_rollout_scale_out(
            hardware_ranks=[[2, 3]], request_id="out-sync-fail"
        )
        runner.rollout.sync_error = RuntimeError("NCCL P2P error")

        with pytest.raises(RuntimeError, match="NCCL P2P error"):
            runner._sync_weights_for_instances(version=1)

        # Actor targets detached, worker 2 removed, status marked failed
        assert ("actor_remove_targets", [(2, 0), (2, 1)]) in event_log
        assert runner.rollout.active_ranks == [0, 1]
        assert runner._rollout_loaded_versions == {0: 0, 1: 0}
        assert runner.get_rollout_scaling_status()["history"][-1]["status"] == "failed"

    def test_promotion_sync_failure_skips_blocking_actor_detach_when_actor_stuck(self):
        runner, event_log = _build_runner_with_scaler()
        runner.rollout.defer_init = False
        runner.actor.sync_handle_ready = False

        runner.request_rollout_scale_out(
            hardware_ranks=[[2, 3]], request_id="out-actor-stuck"
        )
        runner.rollout.sync_error = RuntimeError("NCCL peer died")

        with pytest.raises(RuntimeError, match="NCCL peer died"):
            runner._sync_weights_for_instances(version=1)

        assert not any(ev[0] == "actor_remove_targets" for ev in event_log)
        assert runner.rollout.active_ranks == [0, 1]

    def test_finalize_router_failure_rolls_back_without_crashing_training(self):
        runner, event_log = _build_runner_with_scaler()
        runner.rollout.defer_init = False
        runner._session_router.fail_on_url = "http://10.0.0.1:30002"

        runner.request_rollout_scale_out(
            hardware_ranks=[[2, 3]],
            max_inflight_groups=24,
            request_id="out-router-fail",
        )
        # Existing pool syncs and resumes; router failure rolls back only instance 2
        runner._sync_weights_for_instances(version=1)

        assert runner._rollout_loaded_versions == {0: 1, 1: 1}
        assert runner.rollout.active_ranks == [0, 1]
        assert ("actor_remove_targets", [(2, 0), (2, 1)]) in event_log
        assert runner.rollout_buffer.max_inflight == 16
        assert runner.get_rollout_scaling_status()["history"][-1]["status"] == "failed"
        assert all(fo is False for _, fo in runner._session_router.failover_calls)

    def test_node_group_scoping_and_non_mutating_hardware_ranks(self):
        runner, _ = _build_runner_with_scaler()
        # Unsorted input on a separate node group whose local ranks overlap actor's global [0, 1]
        raw_hw = [[3, 2], [1, 0]]
        resp = runner.request_rollout_scale_out(
            hardware_ranks=raw_hw,
            node_group="extra-pool",
            request_id="ng-out-1",
        )
        assert resp["status"] == "warming_up"
        # Caller's hardware_ranks list was not mutated in place
        assert raw_hw == [[3, 2], [1, 0]]
        # Duplicate request in the same node group is rejected
        dup = runner.request_rollout_scale_out(
            hardware_ranks=[[0, 1]],
            node_group="extra-pool",
            request_id="ng-out-dup",
        )
        assert dup["status"] == "failed"
        assert "already allocated" in dup["detail"]

    def test_control_file_and_cli_round_trip(self, tmp_path, capsys):
        control_file = str(tmp_path / "rollout_scale_control.json")
        runner, _ = _build_runner_with_scaler(control_file=control_file)
        runner.rollout.defer_init = False

        # Submit scale-out via CLI
        rc = scaler_cli_main(
            [
                "scale-out",
                "--control-file",
                control_file,
                "--gpus",
                "2,3",
                "--max-inflight",
                "20",
                "--request-id",
                "cli-req-1",
            ]
        )
        assert rc == 0

        # Runner ingests control file, promotes at sync, and writes status file
        runner._sync_weights_for_instances(version=1)
        assert not (tmp_path / "rollout_scale_control.json").exists()
        assert set(runner._rollout_loaded_versions) == {0, 1, 2}

        # Duplicate request_id written again is ignored idempotently
        scaler_cli_main(
            [
                "scale-out",
                "--control-file",
                control_file,
                "--gpus",
                "8,9",
                "--request-id",
                "cli-req-1",
            ]
        )
        runner._poll_rollout_scaling(force=True)
        assert runner.get_rollout_scaling_status()["history"][-1]["status"] == "ignored"

        # Status CLI reads companion .status.json cleanly
        capsys.readouterr()
        assert scaler_cli_main(["status", "--control-file", control_file]) == 0
        out = capsys.readouterr().out
        parsed = json.loads(out)
        assert len(parsed["active_instances"]) == 3
        assert status_file_for(control_file).endswith(".status.json")

    def test_abort_pending_scale_outs_on_stop(self):
        runner, event_log = _build_runner_with_scaler()
        runner.request_rollout_scale_out(
            hardware_ranks=[[2, 3]], request_id="pending-stop"
        )
        assert runner.rollout.active_ranks == [0, 1, 2]

        # Still warming up -> must kill directly without blocking on stop()
        runner._rollout_scaler.abort_pending_scale_outs()
        assert runner.rollout.active_ranks == [0, 1]
        assert runner.get_rollout_scaling_status()["pending_scale_outs"] == []
        assert (
            runner.get_rollout_scaling_status()["history"][-1]["status"] == "cancelled"
        )
        assert not any(ev[0] == "rollout_stop" for ev in event_log)
        assert ("scale_down_detail", [2], True) in event_log

        # Ready-for-sync item calls stop() cleanly before graceful scale_down
        event_log.clear()
        runner.rollout.defer_init = False
        runner.request_rollout_scale_out(
            hardware_ranks=[[2, 3]], request_id="ready-stop"
        )
        runner._poll_rollout_scaling(force=True)
        runner._rollout_scaler.abort_pending_scale_outs()
        assert ("rollout_stop", [2]) in event_log
        assert ("scale_down_detail", [2], False) in event_log

    def test_scale_request_serialization_round_trip(self):
        req = RolloutScaleRequest(
            action="scale_out",
            request_id="req-ser-1",
            hardware_ranks=[[2, 3], [8, 9]],
            node_group="gpu-pool",
            max_inflight_groups=32,
            max_buffered_groups=16,
        )
        restored = RolloutScaleRequest.from_dict(req.to_dict())
        assert restored == req

        with pytest.raises(ValueError, match="scale_out"):
            RolloutScaleRequest.from_dict({"action": "restart"})

    def test_without_failover_toggles_fail_fast_and_wait_actor_detects_unexpected_exit(
        self,
    ):
        from rlinf.elastic.rollout_scaler import without_failover
        from rlinf.scheduler.worker.worker_group import ErrorPolicy

        class _ProxyLikeGroup:
            def __init__(self):
                self.policies: list[ErrorPolicy] = []

            def on_error(self, policy: ErrorPolicy):
                self.policies.append(policy)
                return ("scoped", policy)

        proxy_grp = _ProxyLikeGroup()
        with without_failover(proxy_grp) as target:
            assert target == ("scoped", ErrorPolicy.RAISE)
        assert proxy_grp.policies == [ErrorPolicy.RAISE]

        class _StubGroup:
            def __init__(self):
                self._failover = True

            def set_failover_mode(self, failover: bool):
                self._failover = failover

        grp = _StubGroup()
        with without_failover(grp) as target:
            assert target is grp
            assert grp._failover is False
        assert grp._failover is True

        # _wait_actor must fail loudly if a watched resident worker exits cleanly.
        runner, _ = _build_runner_with_scaler()

        class _NeverDone:
            def done(self):
                return False

            def wait(self):
                return None

        class _ExitedCleanly:
            _func_name = "run_continuously"

            def done(self):
                return True

            def wait(self):
                return [None]

        with pytest.raises(RuntimeError, match="exited unexpectedly"):
            runner._wait_actor(_NeverDone(), [_ExitedCleanly()])

        # _wait_actor must also surface failures from transient handles (release_batch).
        class _FailedTransient:
            def done(self):
                return True

            def wait(self):
                raise RuntimeError("drop limit exceeded")

        with pytest.raises(RuntimeError, match="drop limit exceeded"):
            runner._wait_actor(_NeverDone(), [], transient_handles=[_FailedTransient()])
