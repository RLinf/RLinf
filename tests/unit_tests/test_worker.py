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
import sys
import tempfile
import time
import types
import uuid
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock
from unittest.mock import patch

import pytest
import ray
import torch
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


@pytest.fixture
def behavior_processes(monkeypatch):
    from rlinf.envs.sim.behavior import behavior_env

    processes = []

    def launch(cfg, num_envs):
        process = mock.Mock()
        process.get_activity_name.remote.return_value = "turning_on_radio"
        # A reset identifies each row by its actor and local index.
        index = len(processes)
        process.reset.remote.side_effect = lambda rows, *, instance_ids=None: (
            [(index, row) for row in rows],
            [{} for row in rows],
        )

        def step(actions, rows):
            assert actions.shape == (num_envs, 1, 1)
            rewards = actions[rows, 0, 0]
            dones = [False] * len(rows)
            return [rows], [rewards], [dones], [dones], [[{} for row in rows]]

        process.chunk_step.remote.side_effect = step
        processes.append(process)
        return process

    monkeypatch.setattr(behavior_env, "BehaviorProcess", mock.Mock(remote=launch))
    monkeypatch.setattr(behavior_env.ray, "get", lambda results: results)
    monkeypatch.setattr(behavior_env.ray, "kill", mock.Mock())
    return processes


@pytest.mark.parametrize(
    "num_envs,num_processes,num_stages",
    [(4, 2, 2), (4, 2, 1), (4, 4, 2), (4, 1, 2), (6, 2, 3)],
    ids=[
        "two-stages-two-processes",
        "single-stage-round-robin",
        "two-stages-with-idle-processes",
        "two-stages-one-process",
        "three-stages-two-processes",
    ],
)
def test_behavior_stage_dispatch_and_result_order(
    behavior_processes, num_envs, num_processes, num_stages, request
):
    from rlinf.envs.sim.behavior.behavior_env import BehaviorProcessPool

    cfg = OmegaConf.create(
        {"total_num_envs": num_envs, "num_env_subprocess": num_processes}
    )
    worker = SimpleNamespace(group_world_size=1)
    count = num_envs // num_stages
    for stage in range(num_stages):
        pool, start = BehaviorProcessPool.acquire_shared(cfg, worker, count)
        request.addfinalizer(BehaviorProcessPool.release_shared)
        assert len(behavior_processes) == num_processes
        assert pool.env_processes == behavior_processes
        assert start == stage * count
        observations, _ = pool.env_reset_slice(start, count)
        assert observations == [
            (i % num_processes, i // num_processes) for i in range(start, start + count)
        ]
        active = {actor for actor, row in observations}

        actions = torch.arange(start + 1, start + count + 1).reshape(count, 1, 1)
        _, rewards, _, _, _ = pool.env_chunk_step_slice(start, count, actions)
        assert rewards[0].tolist() == actions[:, 0, 0].tolist()
        for index, process in enumerate(behavior_processes):
            assert process.reset.remote.call_count == int(index in active)
            assert process.chunk_step.remote.call_count == int(index in active)
            process.reset_mock()


def test_behavior_online_sampling_requires_one_scene_per_process(behavior_processes):
    from rlinf.envs.sim.behavior.behavior_env import BehaviorProcessPool

    cfg = OmegaConf.create({"omni_config": {"task": {"online_object_sampling": True}}})
    with pytest.raises(ValueError, match="one scene per simulator process"):
        BehaviorProcessPool(cfg, total_num_envs=2, num_env_subprocess=1)
    assert not behavior_processes

    pool = BehaviorProcessPool(cfg, total_num_envs=2, num_env_subprocess=2)
    assert pool.env_reset_slice(1, 1)[0] == [(1, 0)]


def test_behavior_scene_state_reports_task_bindings_and_world_geometry(monkeypatch):
    from rlinf.envs.sim.behavior.behavior_env import BehaviorProcess

    state_types = ModuleType("omnigibson.object_states")
    state_types.AABB, state_types.Open, state_types.ToggledOn = (
        object(),
        object(),
        object(),
    )
    transforms = ModuleType("omnigibson.utils.transform_utils")
    transforms.relative_pose_transform = lambda pos, orn, base, _: (pos - base, orn)
    monkeypatch.setitem(sys.modules, "omnigibson.object_states", state_types)
    monkeypatch.setitem(sys.modules, "omnigibson.utils.transform_utils", transforms)

    quat = torch.tensor([0.0, 0.0, 0.0, 1.0])

    class Entity(SimpleNamespace):
        __eq__ = object.__eq__
        __hash__ = object.__hash__

    def entity(name, category, point, fixed):
        return Entity(
            name=name,
            category=category,
            fixed_base=fixed,
            n_joints=0,
            scale=torch.ones(3),
            links={},
            states={},
            get_position_orientation=lambda: (torch.tensor(point), quat),
        )

    robot = entity("agent", "robot", [1.0, 2.0, 0.0], False)
    can = entity("soda_1", "soda", [2.0, 2.0, 0.5], False)
    center = torch.tensor([2.0, 2.0, 0.55])
    extents = torch.tensor([0.06, 0.06, 0.1])
    can.get_base_aligned_bbox = mock.Mock(return_value=(center, quat, extents, None))
    can.states[state_types.AABB] = mock.Mock()
    can.states[state_types.AABB].get_value.return_value = (
        center - extents / 2,
        center + extents / 2,
    )
    table = entity("table_1", "table", [1.0, 2.0, 0.3], True)
    table.states[state_types.AABB] = can.states[state_types.AABB]

    def collision_box(lo, hi):
        return SimpleNamespace(aabb=(torch.tensor(lo), torch.tensor(hi)))

    table.links["body"] = SimpleNamespace(
        is_meta_link=False,
        collision_meshes={
            "left": collision_box([0, 0, 0], [1, 1, 1]),
            "right": collision_box([4, 0, 0], [5, 1, 1]),
        },
    )
    scope = {
        "agent": robot,
        "can": can,
        "support": table,
        "missing": None,
        "system": SimpleNamespace(name="material"),
    }
    task = SimpleNamespace(
        get_agent=lambda env, idx: robot,
        object_scopes=[scope],
        object_instance_to_category={k: k for k in [*scope, "future"]},
    )
    worker = BehaviorProcess.__ray_metadata__.modified_class.__new__(
        BehaviorProcess.__ray_metadata__.modified_class
    )
    worker._static_collision_boxes = {}
    worker.use_legacy_proprio = False
    worker.env = SimpleNamespace(
        task=task,
        scenes=[SimpleNamespace(objects=[robot, table, can])],
        episode_steps=[42],
        get_obs=mock.Mock(return_value=(["obs"], {})),
    )
    obs, scene = worker.get_scene_state(0)

    assert obs == ["obs"] and scene["scene_step"] == 42
    assert scene["base_pose_world"] == [1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert {r["task_key"]: r["status"] for r in scene["task_objects"]} == {
        "agent": "bound",
        "can": "bound",
        "support": "bound",
        "missing": "unbound",
        "system": "unreadable",
        "future": "unbound",
    }
    record = scene["objects"]["soda_1"]
    assert record["pose"] == [1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0]
    assert record["obb_world"] == {
        "center": center.tolist(),
        "orientation": quat.tolist(),
        "extents": extents.tolist(),
    }
    assert record["aabb_world"]["min"] == (center - extents / 2).tolist()
    assert scene["objects"]["table_1"]["collision_aabbs_world"] == [
        {"min": [0, 0, 0], "max": [1, 1, 1]},
        {"min": [4, 0, 0], "max": [5, 1, 1]},
    ]
    worker.env.get_obs.assert_called_once_with(env_indices=[0])


@pytest.mark.parametrize("skip_intermediate_renders", [False, True])
def test_behavior_process_forwards_indexed_actions(skip_intermediate_renders):
    from rlinf.envs.sim.behavior.behavior_env import BehaviorProcess

    cls = BehaviorProcess.__ray_metadata__.modified_class
    worker = cls.__new__(cls)
    worker.env = mock.Mock()
    worker.skip_intermediate_renders = skip_intermediate_renders
    worker.use_legacy_proprio = False
    actions = torch.arange(1.0, 9.0).reshape(4, 2, 1)
    rewards = torch.tensor([1.0, 0.0])
    terminated = torch.tensor([True, False])
    truncated = torch.tensor([False, True])
    infos = [{"done": {"success": True}}, {"done": {"success": False}}]

    for rows in ([2, 3], [0, 1]):
        worker.env.step.return_value = (rows, rewards, terminated, truncated, infos)
        obs, result_rewards, terms, truncs, result_infos = worker.chunk_step(
            actions, rows
        )
        need_first_obs = not skip_intermediate_renders
        assert obs == (rows if need_first_obs else None, rows)
        torch.testing.assert_close(torch.stack(result_rewards), rewards.repeat(2, 1))
        assert torch.stack(terms).tolist() == [[True, False], [True, False]]
        assert torch.stack(truncs).tolist() == [[False, True], [False, True]]
        assert result_infos == (infos, infos)

        calls = worker.env.step.call_args_list
        assert len(calls) == 2
        for timestep, call in enumerate(calls):
            torch.testing.assert_close(call.args[0], actions[rows, timestep])
            need_obs = need_first_obs or timestep == 1
            assert call.kwargs == {
                "env_indices": rows,
                "get_obs": need_obs,
                "render": need_obs,
            }
        worker.env.reset_mock()


@pytest.mark.parametrize(
    "episode,budget,auto_reset,expected",
    [
        (None, None, False, (151, 160)),
        (49, None, False, (49, 64)),
        (65, 32, False, (65, 32)),
        (49, 96, True, (49, 96)),
        (49, 96, False, None),
    ],
)
def test_behavior_eval_config_resolves_step_limits(
    monkeypatch, tmp_path, episode, budget, auto_reset, expected
):
    import hydra

    from rlinf import config

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/embodiment"))
    monkeypatch.setenv("OMNIGIBSON_DATA_PATH", str(tmp_path))
    if episode is None:
        stats = tmp_path / "2026-challenge-task-instances/metadata/task.jsonl"
        stats.parent.mkdir(parents=True)
        stats.write_text('{"task_name": "turning_on_radio", "length": 100}\n')

    with hydra.initialize_config_dir(
        version_base="1.1", config_dir=str(root / "evaluations/behavior")
    ):
        cfg = hydra.compose(
            config_name="behavior_openpi_pi05_eval",
            overrides=[
                "env.eval.omni_config.task.activity_name=turning_on_radio",
                "rollout.model.num_action_chunks=32",
                "++env.eval.early_stop_on_done=false",
            ],
        )
    cfg.env.eval.max_episode_steps = episode
    cfg.env.eval.max_steps_per_rollout_epoch = budget
    cfg.env.eval.auto_reset = auto_reset
    monkeypatch.setattr(config, "Cluster", mock.Mock())
    monkeypatch.setattr(
        config,
        "HybridComponentPlacement",
        lambda *_: mock.Mock(get_world_size=lambda _: 1),
    )
    if expected is None:
        with pytest.raises(ValueError, match="max_steps_per_rollout_epoch"):
            config.validate_embodied_cfg(cfg)
    else:
        config.validate_embodied_cfg(cfg)
        assert (
            cfg.env.eval.max_episode_steps,
            cfg.env.eval.max_steps_per_rollout_epoch,
        ) == expected
        assert cfg.env.eval.is_eval


@pytest.mark.parametrize(
    "width,expected",
    [
        (62, None),
        (61, [*range(3), *range(53, 57), *range(3, 10), *range(28, 35), 49, 99]),
        (
            256,
            [
                *range(253, 256),
                *range(236, 240),
                *range(158, 165),
                *range(197, 204),
                387,
                465,
            ],
        ),
    ],
)
def test_behavior_openpi_state_features(width, expected):
    import numpy as np

    pytest.importorskip("openpi")
    from rlinf.models.embodiment.openpi.policies.behavior_policy import (
        extract_state_from_proprio,
    )

    if expected is None:
        with pytest.raises(ValueError, match="Expected 61 or 256"):
            extract_state_from_proprio(np.arange(width))
    else:
        np.testing.assert_array_equal(
            extract_state_from_proprio(np.arange(width)), expected
        )


@pytest.mark.parametrize("depth", [False, True])
def test_behavior_camera_batch(depth):
    from rlinf.envs.sim.behavior.behavior_env import BehaviorEnv

    env = BehaviorEnv.__new__(BehaviorEnv)
    env.num_envs, env.task_description = 2, "turn on the radio"
    views = ["zed_link", "left_realsense_link", "right_realsense_link"]
    scenes = []
    for row in range(2):
        sensors = {"proprio": torch.tensor([row])}
        for view, link in enumerate(views):
            height = 4 if view == 0 else 2
            value = 10 * row + view
            camera = {"rgb": torch.full((height, 3, 4), value, dtype=torch.uint8)}
            if depth:
                size = (height, 3, 1) if view == 1 else (height, 3)
                camera["depth_linear"] = torch.full(size, value + 0.5)
            sensors[f"{link}:Camera:0"] = camera
        scenes.append({"robot": sensors})

    obs = env._wrap_obs(scenes)
    assert obs["main_images"].shape == (2, 4, 3, 3)
    assert obs["wrist_images"][:, :, 0, 0, 0].tolist() == [[1, 2], [11, 12]]
    if depth:
        assert obs["main_depths"].shape == (2, 4, 3)
        assert obs["main_depths"][:, 0, 0].tolist() == [0.5, 10.5]
        assert obs["extra_view_depths"].shape == (2, 2, 2, 3)
        assert obs["extra_view_depths"][:, :, 0, 0].tolist() == [
            [1.5, 2.5],
            [11.5, 12.5],
        ]
    else:
        assert "main_depths" not in obs and "extra_view_depths" not in obs


@pytest.fixture
def behavior_config():
    root = Path(__file__).resolve().parents[2]
    return OmegaConf.load(root / "examples/embodiment/config/env/behavior_r1pro.yaml")


def _make_behavior_chunk_env(
    cfg, num_envs, monkeypatch, *, auto_reset=False, ignore_terminations=False
):
    from rlinf.envs.sim.behavior.behavior_env import BehaviorEnv

    monkeypatch.setattr(BehaviorEnv, "device", "cpu")
    cfg.is_eval = True
    cfg.max_episode_steps = 5
    cfg.auto_reset = auto_reset
    cfg.ignore_terminations = ignore_terminations
    cfg.enable_offload = True
    cfg.enable_init_offload = False
    env = BehaviorEnv(cfg, num_envs, 0, 1, SimpleNamespace(group_world_size=1))
    env.pool, env.pool_offset = mock.Mock(), 0
    env.pool.env_reset_slice.return_value = ([0] * num_envs, [{}] * num_envs)
    monkeypatch.setattr(env, "_wrap_obs", lambda rows: rows)
    return env


def test_behavior_fixed_eval_last_chunk(behavior_config, monkeypatch):
    env = _make_behavior_chunk_env(behavior_config, 1, monkeypatch)

    def step(offset, count, actions):
        observations = [[value] for value in actions[0, :, 0].tolist()]
        rewards = list(actions[:, :, 0].T.float())
        terminations = [torch.tensor([False]) for _ in observations]
        timeouts = [torch.tensor([value == 4]) for [value] in observations]
        return (
            observations,
            rewards,
            terminations,
            timeouts,
            [[{}] for _ in observations],
        )

    env.pool.env_chunk_step_slice.side_effect = step
    actions = torch.arange(6).reshape(1, 6, 1)
    env.reset()
    env.chunk_step(actions[:, :3])
    obs, rewards, terminated, truncated, _ = env.chunk_step(actions[:, 3:])
    assert obs == [[3], [4]]
    assert rewards.tolist() == [[3, 4]]
    assert not terminated.any() and truncated.tolist() == [[False, True]]
    with pytest.raises(RuntimeError, match="Reset"):
        env.chunk_step(actions)
    assert env.pool.env_chunk_step_slice.call_count == 2
    env.reset()
    assert len(env.chunk_step(actions)[0]) == 5


@pytest.mark.parametrize("auto_reset", [False, True])
@pytest.mark.parametrize("ignore_terminations", [False, True])
def test_behavior_chunk_end_flags(
    behavior_config, monkeypatch, auto_reset, ignore_terminations
):
    env = _make_behavior_chunk_env(
        behavior_config,
        4,
        monkeypatch,
        auto_reset=auto_reset,
        ignore_terminations=ignore_terminations,
    )
    # The four scenes succeed, time out, do both, or keep running on the first step.
    success = torch.tensor([True, False, True, False])
    timeout = torch.tensor([False, True, True, False])
    clear = torch.zeros_like(success)
    env.pool.env_chunk_step_slice.return_value = (
        [[1] * 4, [2] * 4],
        [torch.zeros(4), torch.zeros(4)],
        [success, clear],
        [timeout, clear],
        [
            [{"done": {"success": done}} for done in step.tolist()]
            for step in (success, clear)
        ],
    )
    env.reset()
    obs, _, terminated, truncated, infos = env.chunk_step(torch.zeros(4, 2, 1))
    assert not terminated[:, 0].any() and not truncated[:, 0].any()
    assert terminated[:, -1].tolist() == (
        [False] * 4 if ignore_terminations else success.tolist()
    )
    assert truncated[:, -1].tolist() == [ignore_terminations, True, True, False]

    assert env.pool.env_reset_slice.call_count == 1 + auto_reset
    if auto_reset:
        assert obs[-1][:3] == [0, 0, 0]
        assert infos[-1]["final_observation"] == [2] * 4
        assert infos[-1]["_final_observation"].tolist() == [True, True, True, False]
        assert infos[-1]["_final_info"].tolist() == [True, True, True, False]
        episode = infos[-1]["final_info"]["episode"]
    else:
        assert obs[-1] == [2] * 4
        assert "final_observation" not in infos[-1]
        episode = infos[-1]["episode"]
    assert episode["success_once"].tolist() == success.tolist()


@pytest.mark.parametrize("has_pose", [True, False])
def test_behavior_cached_instance_prepares_only_requested_scene(
    behavior_config, monkeypatch, tmp_path, has_pose
):
    og = pytest.importorskip("omnigibson")
    from rlinf.envs.sim.behavior.instance_loader import ActivityInstanceLoader

    monkeypatch.setattr(og, "sim", mock.Mock())
    task_cfg = behavior_config.omni_config.task
    task_cfg.activity_instance_dir = str(tmp_path)
    task_cfg.activity_instance_id = 301
    task_cfg.instance_file_format = "tro_state"
    task_cfg.instance_resample_mode = "disabled"
    path = tmp_path / (
        f"house_task_{task_cfg.activity_name}_{task_cfg.activity_definition_id}_301_template-tro_state.json"
    )
    pose = {"position": [1.0, 2.0, 3.0], "orientation": [0.0, 0.0, 0.0, 1.0]}
    state = {"radio": {"value": 42}}
    if has_pose:
        state["robot_poses"] = {"robot": [pose]}
    path.write_text(json.dumps(state))
    loader = ActivityInstanceLoader.from_omni_cfg(behavior_config.omni_config)
    scenes = [mock.Mock(idx=i) for i in range(2)]
    objects = [mock.Mock(), mock.Mock()]
    robot = mock.Mock(model="R1Pro", n_joints=0)
    task = mock.Mock(
        object_scopes=[{"radio": obj} for obj in objects], presampled_pose_key=None
    )
    initial_pose = ([4.0, 5.0, 0.0], [0.0, 0.0, 1.0, 0.0])
    robot.get_position_orientation.return_value = initial_pose
    other_robot = mock.Mock()
    task.get_agent.side_effect = lambda env, idx: (other_robot, robot)[idx]
    env = SimpleNamespace(num_envs=2, scenes=scenes, task=task)
    loader.prepare_reset(env, [1])
    other_robot.set_position_orientation.assert_not_called()
    assert not scenes[0].method_calls and not objects[0].method_calls
    objects[1].load_state.assert_called_once_with({"value": 42}, serialized=False)
    scenes[1].update_initial_file.assert_called_once_with()
    if has_pose:
        position, orientation = robot.set_position_orientation.call_args.args
        assert (
            torch.as_tensor(position).tolist() == pose["position"]
            and torch.as_tensor(orientation).tolist() == pose["orientation"]
        )
        assert robot.set_position_orientation.call_args.kwargs == {"frame": "scene"}
        write_metadata = scenes[1].write_task_metadata
        write_metadata.assert_called_once_with(key="robot_poses", data=mock.ANY)
        (saved_pose,) = write_metadata.call_args.kwargs["data"]["robot"]
        assert {
            field: torch.as_tensor(value).tolist()
            for field, value in saved_pose.items()
        } == pose
    else:
        robot.set_position_orientation.assert_called_once_with(
            *initial_pose, frame="scene"
        )
        scenes[1].write_task_metadata.assert_called_once_with(
            key="robot_poses", data=None
        )

    # The next instance has no pose after a rollout moved the robot.
    robot.get_position_orientation.return_value = ([9.0, 9.0, 0.0], initial_pose[1])
    state.pop("robot_poses", None)
    for pose_fields in ({}, {"robot_poses": {}}, {"robot_poses": {"robot": []}}):
        path.write_text(json.dumps({**state, **pose_fields}))
        robot.set_position_orientation.reset_mock()
        loader.prepare_reset(env, [1])
        robot.set_position_orientation.assert_called_once_with(
            *initial_pose, frame="scene"
        )
        scenes[1].write_task_metadata.assert_called_with(key="robot_poses", data=None)
    assert not scenes[0].method_calls and not objects[0].method_calls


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
        module_ref = weakref.ref(mock_module)

        with mock.patch.dict(
            os.environ, {"RLINF_EXT_MODULE": "mock_ext_module_idempotent"}
        ):
            with mock.patch("importlib.import_module", return_value=mock_module):
                worker._load_user_extensions()
                worker._load_user_extensions()
                mock_module.register.assert_called_once()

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
