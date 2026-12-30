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

"""Datasets, batching, and the on-the-wire shapes they produce."""

import asyncio
import copy
import functools
import importlib.util
import inspect
import json
import os
import pickle
import random
import shutil
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from testing_workers import (
    CpuTorchPlatform,
    SingleActorProbePool,
    WorkerReinitGuard,
    make_cpu_placement_cfg,
    make_cpu_vla_sft_cfg,
    make_probe_async_env_worker_cls,
    make_probe_async_rollout_worker_cls,
    make_probe_data_collector_cls,
    make_probe_env_worker_cls,
    make_probe_rollout_worker_cls,
    make_probe_vla_sft_worker_cls,
)

import rlinf.data.datasets.d4rl as d4rl_dataset_module
from rlinf.algorithms.prefix_off_policy.replay import PrefixReplayService
from rlinf.data.datasets.d4rl import D4RLDataset
from rlinf.data.datasets.reasoning.dataset import ReasoningDataset
from rlinf.data.datasets.reward_model import RewardDatasetPayload
from rlinf.data.schema.embodied_trajectory import (
    LeRobotEpisodeAccumulator,
    RolloutGeometry,
    TrajectoryCollector,
    TrajectoryMode,
    TrajectoryPlan,
    select_trajectory_collector,
    select_trajectory_dispatcher,
)
from rlinf.data.schema.embodied_types import (
    ActionPayload,
    EnvOutput,
    EnvPart,
    EnvTransition,
    LeRobotFrame,
    PolicyInput,
    PolicyOutput,
    PolicyPart,
    Trajectory,
    TrajectoryKey,
    TrajectorySource,
    TrajectoryStep,
    merge_batch_values,
    merge_episode_data,
    split_batch_value,
    split_episode_data,
)
from rlinf.data.schema.reasoning_results import DynamicRolloutResult
from rlinf.data.storage.lerobot import add_frame_to_dataset, episode_boundaries
from rlinf.data.storage.lerobot.compat import index_episode_subset_by_id
from rlinf.data.storage.lerobot.writer import LeRobotDatasetWriter
from rlinf.data.storage.replay import EnvReplayBuffer, TrajectoryReplayBuffer
from rlinf.envs.layout import EnvLayout
from rlinf.envs.sim.diffusion import build_reward_dataset
from rlinf.envs.wrappers.collect_episode import CollectEpisode
from rlinf.runners.async_embodied_runner import AsyncEmbodiedRunner
from rlinf.scheduler import Cluster, Worker
from rlinf.scheduler.channel.channel import DEFAULT_KEY
from rlinf.scheduler.channel.hooks import ChannelContext
from rlinf.scheduler.cluster.utils import (
    TensorPlaceholder,
    pack_dataclass_tensors,
    unpack_dataclass_tensors,
)
from rlinf.utils.env_helpers import SmoothInterveneController
from rlinf.utils.nested_dict_process import split_dict_to_chunk
from rlinf.utils.obs_compression import (
    _CODEC_KEY,
    compress_obs,
    decompress_obs,
    infer_obs_batch_size,
    is_compressed_image,
    is_compression_enabled,
)
from rlinf.workers.env.async_env_worker import AsyncEnvWorker
from rlinf.workers.env.env_worker import EnvWorker
from rlinf.workers.reward.reward_worker import FSDPRewardWorker
from rlinf.workers.rollout.hf.async_huggingface_worker import (
    AsyncMultiStepRolloutWorker,
)
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker


def _scalar_trajectory(value: float) -> Trajectory:
    """One-sample trajectory so checkpoint tests write only tiny files."""
    return Trajectory(max_episode_length=1, rewards=torch.full((1, 1, 1), float(value)))


@pytest.fixture(scope="module")
def cluster():
    yield Cluster(num_nodes=1)


@pytest.fixture(scope="module")
def probe_pool(cluster):
    pool = SingleActorProbePool(cluster)
    try:
        yield pool
    finally:
        pool.close()


_DATA_COLLECTOR_DEFAULT_CFG = OmegaConf.create(
    {"runner": {"num_data_episodes": 1}, "env": {"eval": {}}}
)


def _run_env_scenario(probe_pool, cfg, fn, **kwargs):
    return probe_pool.run(
        make_probe_env_worker_cls(),
        (make_cpu_placement_cfg(),),
        cfg,
        fn,
        **kwargs,
    )


def _run_async_env_scenario(probe_pool, cfg, fn, **kwargs):
    return probe_pool.run(
        make_probe_async_env_worker_cls(),
        (make_cpu_placement_cfg(),),
        cfg,
        fn,
        **kwargs,
    )


def _run_rollout_scenario(probe_pool, cfg, fn, **kwargs):
    return probe_pool.run(
        make_probe_rollout_worker_cls(),
        (make_cpu_placement_cfg(),),
        cfg,
        fn,
        **kwargs,
    )


def _run_async_rollout_scenario(probe_pool, cfg, fn, **kwargs):
    return probe_pool.run(
        make_probe_async_rollout_worker_cls(),
        (make_cpu_placement_cfg(),),
        cfg,
        fn,
        **kwargs,
    )


def _run_vla_sft_scenario(probe_pool, cfg, fn, **kwargs):
    return probe_pool.run(
        make_probe_vla_sft_worker_cls(),
        (make_cpu_vla_sft_cfg(),),
        cfg,
        fn,
        **kwargs,
    )


def _env_trajectory(env_name: str, value: float, length: int = 4) -> Trajectory:
    trajectory = Trajectory(
        max_episode_length=length,
        rewards=torch.full((length, 1, 1), float(value)),
    )
    trajectory.env_name = env_name
    return trajectory


def test_env_replay_buffer_draws_each_env_by_weight_not_by_fill(tmp_path):
    buffers = {
        "libero": TrajectoryReplayBuffer(seed=0, sample_window_size=100),
        "maniskill": TrajectoryReplayBuffer(seed=0, sample_window_size=100),
    }
    env_buffer = EnvReplayBuffer(buffers, {"libero": 1.0, "maniskill": 3.0})
    try:
        # LIBERO's buffer holds four times as many trajectories, yet the draw
        # follows the 1:3 weights.
        env_buffer.add_trajectories(
            [_env_trajectory("libero", 1.0) for _ in range(8)]
            + [_env_trajectory("maniskill", 2.0) for _ in range(2)]
        )
        batch = env_buffer.sample(8)

        assert batch["rewards"].squeeze(-1).tolist().count(1.0) == 2
        assert batch["rewards"].squeeze(-1).tolist().count(2.0) == 6
        # Each transition names its env by position, for per-env SAC temperatures.
        assert torch.equal(
            batch["env_index"], (batch["rewards"].reshape(-1) == 2.0).long()
        )
        assert env_buffer.get_stats()["libero/num_trajectories"] == 8
        assert env_buffer.get_stats()["num_trajectories"] == 10
        # Every env's buffer must hold min_size trajectories; ManiSkill holds 2.
        assert env_buffer.is_ready(2) and not env_buffer.is_ready(4)
        env_buffer.add_trajectories(
            [_env_trajectory("maniskill", 2.0) for _ in range(2)]
        )
        assert env_buffer.is_ready(4) and not env_buffer.is_ready(5)

        env_buffer.save_checkpoint(str(tmp_path))
        assert (tmp_path / "maniskill" / "metadata.json").exists()
    finally:
        env_buffer.close()


def test_env_replay_buffer_rejects_envs_whose_transitions_cannot_share_a_batch():
    buffers = {
        "libero": TrajectoryReplayBuffer(seed=0, sample_window_size=100),
        "maniskill": TrajectoryReplayBuffer(seed=0, sample_window_size=100),
    }
    env_buffer = EnvReplayBuffer(buffers, {"libero": 1.0, "maniskill": 1.0})
    try:
        wide = Trajectory(max_episode_length=4, rewards=torch.full((4, 1, 2), 2.0))
        wide.env_name = "maniskill"
        env_buffer.add_trajectories([_env_trajectory("libero", 1.0), wide])

        with pytest.raises(ValueError, match="same keys and shapes"):
            env_buffer.sample(4)
    finally:
        env_buffer.close()


def test_demo_samples_join_a_replay_batch_under_no_env():
    from rlinf.data.storage.replay.dataset import mix_demo_batch

    replay = {"rewards": torch.ones(2, 1), "env_index": torch.tensor([0, 1])}
    demo = {"rewards": torch.zeros(3, 1)}

    batch = mix_demo_batch(replay, demo)

    assert batch["env_index"].tolist() == [0, 1, -1, -1, -1]
    assert batch["rewards"].shape == (5, 1)
    # A replay batch without env indices keeps none.
    assert "env_index" not in mix_demo_batch({"rewards": torch.ones(2, 1)}, demo)


def test_env_replay_buffer_draws_one_env_per_batch_when_envs_do_not_mix():
    buffers = {
        "libero": TrajectoryReplayBuffer(seed=0, sample_window_size=100),
        "maniskill": TrajectoryReplayBuffer(seed=0, sample_window_size=100),
    }
    env_buffer = EnvReplayBuffer(
        buffers, {"libero": 1.0, "maniskill": 1.0}, mix_envs=False, seed=3
    )
    try:
        env_buffer.add_trajectories(
            [_env_trajectory("libero", 1.0), _env_trajectory("maniskill", 2.0)]
        )
        batches = [env_buffer.sample(4)["rewards"].unique() for _ in range(8)]

        assert all(len(values) == 1 for values in batches)
        assert {values.item() for values in batches} == {1.0, 2.0}
    finally:
        env_buffer.close()


def test_env_replay_buffer_carries_fractional_quotas_without_starvation():
    buffers = {
        "major": TrajectoryReplayBuffer(seed=0, sample_window_size=100),
        "minor": TrajectoryReplayBuffer(seed=0, sample_window_size=100),
    }
    env_buffer = EnvReplayBuffer(buffers, {"major": 0.9, "minor": 0.1})
    try:
        env_buffer.add_trajectories(
            [_env_trajectory("major", 1.0), _env_trajectory("minor", 2.0)]
        )
        major_total = 0
        minor_total = 0
        for _ in range(10):
            batch = env_buffer.sample(4)
            assert batch["rewards"].shape[0] == 4
            major_total += int((batch["rewards"] == 1.0).sum().item())
            minor_total += int((batch["rewards"] == 2.0).sum().item())
        assert (major_total, minor_total) == (36, 4)
    finally:
        env_buffer.close()


def test_env_replay_buffer_samples_full_batch_when_one_window_is_small(monkeypatch):
    buffers = {
        "a": TrajectoryReplayBuffer(seed=0, sample_window_size=100),
        "b": TrajectoryReplayBuffer(seed=0, sample_window_size=1),
    }
    env_buffer = EnvReplayBuffer(buffers, {"a": 1.0, "b": 1.0})
    small_calls = []
    orig_sample_chunks = buffers["b"].sample_chunks

    def _spy(num_chunks, *, exact=False):
        small_calls.append((num_chunks, exact))
        return orig_sample_chunks(num_chunks, exact=exact)

    monkeypatch.setattr(buffers["b"], "sample_chunks", _spy)
    try:
        # Each trajectory holds 2 transitions; env "b"'s window holds only 2 rows.
        env_buffer.add_trajectories(
            [
                _env_trajectory("a", 1.0),
                _env_trajectory("a", 1.0),
                _env_trajectory("b", 2.0),
            ]
        )
        batch = env_buffer.sample(16)
        assert batch["rewards"].shape[0] == 16
        assert int((batch["rewards"] == 1.0).sum().item()) == 8
        assert int((batch["rewards"] == 2.0).sum().item()) == 8
        assert small_calls == [(8, True)]
    finally:
        env_buffer.close()


def test_rlt_transition_replay_files_each_step_under_its_env():
    def env(auto_reset: bool) -> dict:
        return {"env_type": "maniskill", "total_num_envs": 1, "auto_reset": auto_reset}

    worker = PrefixReplayService(OmegaConf.create({}))
    worker.cfg = OmegaConf.create(
        {"env": {"train": {"envs": {"once": env(False), "reset": env(True)}}}}
    )
    worker._rollout_geometry = RolloutGeometry(
        layout=EnvLayout(worker.cfg.env.train, 2, "env.train"),
        stage_num=1,
        num_action_chunks=1,
        actor_world_size=1,
    )
    worker.replay_buffer = EnvReplayBuffer(
        {
            name: TrajectoryReplayBuffer(seed=0, sample_window_size=100)
            for name in ("once", "reset")
        },
        {"once": 1.0, "reset": 1.0},
    )
    try:
        # Both steps end an episode; only the env that auto-resets keeps the second.
        for name, steps in (("once", 1), ("reset", 2)):
            trajectory = Trajectory(
                max_episode_length=2,
                env_name=name,
                actions=torch.zeros(2, 1, 1),
                rewards=torch.ones(2, 1, 1),
                dones=torch.ones(3, 1, 1, dtype=torch.bool),
                forward_inputs={
                    "record_transition": torch.ones(2, 1, 1, dtype=torch.bool)
                },
                curr_obs={"z_rl": torch.zeros(2, 1, 3)},
                next_obs={"z_rl": torch.zeros(2, 1, 3)},
            )
            transitions, _ = worker._transition_replay_trajectories(trajectory)
            assert [transition.env_name for transition in transitions] == [name] * steps
            worker.replay_buffer.add_trajectories(transitions)

        stats = worker.replay_buffer.get_stats()
        assert (stats["once/num_trajectories"], stats["reset/num_trajectories"]) == (
            1,
            2,
        )
    finally:
        worker.replay_buffer.close()


@pytest.mark.parametrize("auto_reset", [False, True])
@pytest.mark.parametrize("epochs", [1, 2])
@pytest.mark.parametrize("initial_boundary", [False, True])
@pytest.mark.parametrize("chunk_dones", [False, True])
def test_prefix_chunk_replay_keeps_only_live_transitions(
    auto_reset, epochs, initial_boundary, chunk_dones
):
    cfg = OmegaConf.create(
        {
            "algorithm": {"rlt_transition_replay": False},
            "env": {
                "train": {
                    "envs": {
                        "task": {
                            "auto_reset": auto_reset,
                            "rollout_epoch": 1 if initial_boundary else epochs,
                        }
                    }
                }
            },
        }
    )
    ids = torch.arange(epochs * 12).reshape(epochs * 4, 3, 1).float()
    terminations = torch.zeros(epochs, 4, 3, 2, dtype=torch.bool)
    truncations = torch.zeros_like(terminations)
    terminations[:, 1, 0, 0] = True
    truncations[:, 2, 1, 1] = True

    def boundaries(value):
        if initial_boundary:
            value = torch.cat((torch.zeros_like(value[:, :1]), value), dim=1)
        return value.flatten(0, 1)

    dones = terminations | truncations
    trajectory = Trajectory(
        max_episode_length=8,
        model_weights_id="policy-version",
        env_name="task",
        actions=ids.expand(-1, -1, 4).clone(),
        rewards=ids.expand(-1, -1, 2).clone(),
        terminations=boundaries(terminations),
        truncations=boundaries(truncations),
        dones=boundaries(dones if chunk_dones else dones.any(-1)),
        curr_obs={"z_rl": ids.clone()},
        next_obs={"z_rl": ids + 100},
        forward_inputs={"candidates": ids.unsqueeze(-1).expand(-1, -1, 2, 4)},
        versions=ids.clone(),
        intervene_flags=torch.ones_like(ids, dtype=torch.bool),
    )
    expected = [
        epoch * 12 + step * 3 + env
        for epoch in range(epochs)
        for step in range(4)
        for env in range(3)
        if auto_reset or step <= (1, 2, 3)[env]
    ]
    buffer = EnvReplayBuffer(
        {"task": TrajectoryReplayBuffer(sample_window_size=2)}, {"task": 1.0}
    )
    demos = EnvReplayBuffer(
        {"task": TrajectoryReplayBuffer(sample_window_size=2)}, {"task": 1.0}
    )
    replay = PrefixReplayService(cfg)
    replay.bind_buffers(buffer, demos)
    try:
        result = replay.ingest([trajectory])
        assert result.transitions == len(expected) == buffer.total_samples
        assert result.completed_episodes == epochs * 2
        assert demos.total_samples == len(expected)
        assert buffer.get_stats()["task/num_trajectories"] == 1
        batch = buffer.sample(512)
        sampled = batch["actions"][:, 0]
        assert set(sampled.tolist()) == set(expected)
        torch.testing.assert_close(batch["next_obs"]["z_rl"][:, 0], sampled + 100)
        torch.testing.assert_close(batch["rewards"][:, 0], sampled)
        torch.testing.assert_close(batch["versions"][:, 0], sampled)
        torch.testing.assert_close(
            batch["forward_inputs"]["candidates"][:, 0, 0], sampled
        )
        local_ids = sampled.long() % 12
        assert torch.equal(batch["terminations"].any(-1), local_ids == 3)
        assert torch.equal(batch["truncations"].any(-1), local_ids == 7)
        # Timeout next observations remain intact and are not marked terminal.
        assert not batch["terminations"][local_ids == 7].any()
        assert trajectory.actions.shape == (epochs * 4, 3, 4)
    finally:
        buffer.close()
        demos.close()


@pytest.mark.parametrize("early_done", [False, True])
def test_prefix_chunk_replay_aligns_bootstrap_values(early_done):
    cfg = OmegaConf.create(
        {"algorithm": {"rlt_transition_replay": False}, "env": {"train": {}}}
    )
    actions = torch.arange(8).reshape(4, 2, 1).float()
    # Each epoch has two policy steps and a final bootstrap value.
    prev_values = torch.full((2, 3, 2, 1), -1.0)
    prev_values[:, :2] = actions.reshape(2, 2, 2, 1)
    dones = torch.zeros(2, 3, 2, 1, dtype=torch.bool)
    dones[:, 1, 0] = early_done
    trajectory = Trajectory(
        actions=actions,
        rewards=torch.ones_like(actions),
        dones=dones.flatten(0, 1),
        prev_values=prev_values.flatten(0, 1),
    )
    buffer = TrajectoryReplayBuffer(sample_window_size=2)
    replay = PrefixReplayService(cfg)
    replay.bind_buffers(buffer, None)
    try:
        result = replay.ingest([trajectory])
        assert result.transitions == (6 if early_done else 8)
        batch = buffer.sample(64)
        torch.testing.assert_close(batch["prev_values"], batch["actions"])
    finally:
        buffer.close()


@pytest.mark.parametrize("epochs", [0, 2])
def test_prefix_chunk_replay_rejects_invalid_epoch_boundaries(epochs):
    cfg = OmegaConf.create(
        {
            "algorithm": {"rlt_transition_replay": False},
            "env": {"train": {"rollout_epoch": epochs}},
        }
    )
    reward = torch.ones(3, 2, 2)
    trajectory = Trajectory(actions=reward, rewards=reward, dones=reward.bool())
    buffer = TrajectoryReplayBuffer(sample_window_size=2)
    replay = PrefixReplayService(cfg)
    replay.bind_buffers(buffer, None)
    try:
        with pytest.raises(ValueError, match="Inconsistent replay boundaries"):
            replay.ingest([trajectory])
        assert buffer.total_samples == 0
    finally:
        buffer.close()


def test_prefix_chunk_replay_handles_missing_rewards_or_dones():
    cfg = OmegaConf.create(
        {"algorithm": {"rlt_transition_replay": False}, "env": {"train": {}}}
    )
    actions = torch.ones(2, 1, 1)
    no_rewards = Trajectory(
        max_episode_length=2,
        actions=actions,
        prev_logprobs=torch.zeros_like(actions),
        dones=torch.ones_like(actions, dtype=torch.bool),
    )
    no_dones = Trajectory(max_episode_length=2, actions=actions, rewards=actions)
    buffer = TrajectoryReplayBuffer(sample_window_size=2)
    replay = PrefixReplayService(cfg)
    replay.bind_buffers(buffer, None)
    try:
        result = replay.ingest([no_rewards, no_dones])
        assert result.transitions == buffer.total_samples == 2
        assert result.completed_episodes == 0
    finally:
        buffer.close()


def test_prefix_schedule_waits_for_every_env_buffer_before_training(
    monkeypatch, tmp_path
):
    from testing_workers import build_local_embodied_fsdp_actor

    from rlinf.scheduler import Worker
    from rlinf.workers.actor.fsdp_prefix_off_policy_worker import (
        AsyncPrefixOffPolicyFSDPPolicy,
    )

    monkeypatch.setattr(
        Worker,
        "torch_platform",
        SimpleNamespace(
            current_device=lambda: "cpu",
            synchronize=lambda: None,
            empty_cache=lambda: None,
        ),
    )
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{tmp_path / 'prefix-schedule'}",
        rank=0,
        world_size=1,
    )
    worker = build_local_embodied_fsdp_actor(
        AsyncPrefixOffPolicyFSDPPolicy,
        {
            "actor": {},
            "algorithm": {
                "loss_type": "prefix_ac",
                "update_epoch": 2,
                "replay_buffer": {"min_buffer_size": 1},
                "rlt_schedule": {
                    "enable": True,
                    "warmup_min_size": 2,
                    "warmup_post_collect_updates": 2,
                    "train_every_transitions": 1,
                },
            },
        },
    )
    worker.update_schedule.record_ingest(transitions=4, completed_episodes=1)
    worker.replay_buffer = EnvReplayBuffer(
        {
            name: TrajectoryReplayBuffer(seed=0, sample_window_size=100)
            for name in ("fast", "slow")
        },
        {"fast": 1.0, "slow": 1.0},
    )
    try:
        worker.replay_buffer.add_trajectories([_env_trajectory("fast", 1.0)])
        assert worker.replay_buffer.total_samples >= 2
        assert worker.replay_buffer.min_env_samples == 0
        plan = worker._plan_updates()
        assert plan.updates == 0
        assert plan.metrics["prefix/skip_reason"] == 1.0
        assert asyncio.run(worker.run_training()) == {}

        worker.update_schedule.schedule_cfg["warmup_min_size"] = 0
        assert worker._plan_updates().updates == 0

        worker.update_schedule.schedule_cfg["warmup_min_size"] = 2
        worker.replay_buffer.add_trajectories([_env_trajectory("slow", 2.0)])
        plan = worker._plan_updates()
        assert plan.updates == 2
        assert plan.metrics["prefix/skip_reason"] == 0.0
    finally:
        torch.distributed.destroy_process_group()
        worker.replay_buffer.close()


def test_memory_checkpoint_indexes_only_cached_trajectories(tmp_path):
    """A memory checkpoint records only the trajectories still held in cache."""
    checkpoint = tmp_path / "checkpoint"
    buffer = TrajectoryReplayBuffer(sample_window_size=2)
    restored = None
    try:
        for value in range(3):
            buffer.add_trajectories([_scalar_trajectory(value)])
        original_stats = buffer.get_stats()
        buffer.save_checkpoint(str(checkpoint))
        assert buffer.get_stats() == original_stats

        index = json.loads((checkpoint / "trajectory_index.json").read_text())
        metadata = json.loads((checkpoint / "metadata.json").read_text())
        assert index["trajectory_id_list"] == [1, 2]
        assert metadata["size"] == 2
        assert metadata["total_samples"] == 2
        assert metadata["trajectory_counter"] == 3
        assert len(list(checkpoint.glob("trajectory_*.pt"))) == 2

        restored = TrajectoryReplayBuffer(sample_window_size=2)
        restored.load_checkpoint(str(checkpoint))
        assert restored.get_stats()["num_trajectories"] == 2
        assert restored.get_stats()["total_samples"] == 2
    finally:
        buffer.close()
        if restored is not None:
            restored.close()
        shutil.rmtree(checkpoint, ignore_errors=True)


def test_auto_save_checkpoint_copies_current_window(tmp_path):
    """An auto-save checkpoint copies the current window, not a stale sample window."""
    source = tmp_path / "buffer"
    checkpoint = tmp_path / "checkpoint"
    buffer = TrajectoryReplayBuffer(
        auto_save=True,
        auto_save_path=str(source),
        cache_size=3,
        sample_window_size=2,
    )
    restored = None
    try:
        buffer.add_trajectories([_scalar_trajectory(0)])
        buffer.add_trajectories([_scalar_trajectory(1)])
        buffer.sample(1)
        buffer.add_trajectories([_scalar_trajectory(2)])
        original_stats = buffer.get_stats()
        buffer.save_checkpoint(str(checkpoint))
        assert buffer.get_stats() == original_stats

        index = json.loads((checkpoint / "trajectory_index.json").read_text())
        metadata = json.loads((checkpoint / "metadata.json").read_text())
        assert index["trajectory_id_list"] == [1, 2]
        assert metadata["size"] == 2
        assert metadata["total_samples"] == 2
        assert metadata["trajectory_counter"] == 3
        assert len(list(checkpoint.glob("trajectory_*.pt"))) == 2

        restored = TrajectoryReplayBuffer(sample_window_size=2)
        restored.load_checkpoint(str(checkpoint))
        assert restored.get_stats()["num_trajectories"] == 2
        assert restored.get_stats()["total_samples"] == 2
    finally:
        buffer.close()
        if restored is not None:
            restored.close()
        shutil.rmtree(source, ignore_errors=True)
        shutil.rmtree(checkpoint, ignore_errors=True)


def test_auto_save_checkpoint_resaves_restored_window(tmp_path):
    """A resumed auto-save buffer copies old and newly written trajectories."""
    source = tmp_path / "source"
    first_checkpoint = tmp_path / "first_checkpoint"
    resumed_source = tmp_path / "resumed_source"
    second_checkpoint = tmp_path / "second_checkpoint"
    buffer = TrajectoryReplayBuffer(
        auto_save=True,
        auto_save_path=str(source),
        sample_window_size=2,
    )
    resumed = TrajectoryReplayBuffer(
        auto_save=True,
        auto_save_path=str(resumed_source),
        sample_window_size=2,
    )
    restored = None
    try:
        for value in range(3):
            buffer.add_trajectories([_scalar_trajectory(value)])
        buffer.save_checkpoint(str(first_checkpoint))

        resumed.load_checkpoint(str(first_checkpoint))
        resumed.add_trajectories([_scalar_trajectory(3)])
        resumed.save_checkpoint(str(second_checkpoint))

        index = json.loads((second_checkpoint / "trajectory_index.json").read_text())
        metadata = json.loads((second_checkpoint / "metadata.json").read_text())
        assert index["trajectory_id_list"] == [2, 3]
        assert metadata["size"] == 2
        assert metadata["total_samples"] == 2
        assert metadata["trajectory_counter"] == 4
        assert len(list(second_checkpoint.glob("trajectory_*.pt"))) == 2

        restored = TrajectoryReplayBuffer(sample_window_size=2)
        restored.load_checkpoint(str(second_checkpoint))
        assert restored.get_stats()["num_trajectories"] == 2
        assert restored.get_stats()["total_samples"] == 2
    finally:
        buffer.close()
        resumed.close()
        if restored is not None:
            restored.close()
        shutil.rmtree(source, ignore_errors=True)
        shutil.rmtree(first_checkpoint, ignore_errors=True)
        shutil.rmtree(resumed_source, ignore_errors=True)
        shutil.rmtree(second_checkpoint, ignore_errors=True)


class TestD4RLDataset:
    """Tests for loading D4RL transition datasets."""

    @pytest.mark.parametrize("has_next_observations", [False, True])
    def test_from_path_converts_standard_hdf5_dataset(
        self, tmp_path, monkeypatch, has_next_observations
    ):
        """Standard D4RL files go through ``qlearning_dataset``.

        AntMaze files have no ``next_observations``; MuJoCo v2 files have both
        ``next_observations`` and ``timeouts``.
        """
        dataset_path = tmp_path / "standard-d4rl.hdf5"
        dataset_path.touch()
        raw = {
            "observations": np.array([[0.0], [1.0], [10.0], [11.0], [12.0]]),
            "actions": np.array([[-1.5], [0.25], [0.5], [0.75], [1.5]]),
            "rewards": np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
            "terminals": np.array([False, False, False, False, True]),
            "timeouts": np.array([False, True, False, False, False]),
        }
        if has_next_observations:
            raw["next_observations"] = np.array([[1.0], [2.0], [11.0], [12.0], [13.0]])
        converted = {
            "observations": raw["observations"][[0, 2, 3]],
            "actions": raw["actions"][[0, 2, 3]],
            "rewards": raw["rewards"][[0, 2, 3]],
            "terminals": raw["terminals"][[0, 2, 3]],
            "next_observations": raw["observations"][[1, 3, 4]],
        }

        env = mock.Mock()
        env.get_dataset.return_value = raw
        gym_api = mock.Mock()
        gym_api.make.return_value = env

        def qlearning_dataset(actual_env, *, dataset):
            assert actual_env is env
            assert dataset is raw
            assert "timeouts" in dataset
            return converted

        d4rl_api = mock.Mock(qlearning_dataset=qlearning_dataset)
        monkeypatch.setattr(d4rl_dataset_module, "gym", gym_api)
        monkeypatch.setattr(d4rl_dataset_module, "d4rl", d4rl_api)

        dataset = D4RLDataset.from_path(dataset_path, task_name="antmaze-test-v0")

        np.testing.assert_allclose(dataset.observations[:, 0], [0.0, 10.0, 11.0])
        np.testing.assert_allclose(dataset.next_observations[:, 0], [1.0, 11.0, 12.0])
        np.testing.assert_allclose(dataset.actions[:, 0], [-0.99999, 0.5, 0.75])
        np.testing.assert_allclose(dataset.rewards, [0.0, 2.0, 3.0])
        np.testing.assert_allclose(dataset.dones_float, [1.0, 0.0, 1.0])
        env.get_dataset.assert_called_once_with(h5path=str(dataset_path))
        env.close.assert_called_once_with()

    def test_from_path_preserves_materialized_transition_dataset(
        self, tmp_path, monkeypatch
    ):
        """Existing files with next observations remain supported."""
        dataset_path = tmp_path / "materialized-d4rl.hdf5"
        dataset_path.touch()
        raw = {
            "observations": np.array([[1.0], [2.0]]),
            "actions": np.array([[-0.25], [0.25]]),
            "rewards": np.array([3.0, 4.0]),
            "terminals": np.array([False, True]),
            "next_observations": np.array([[2.0], [3.0]]),
        }

        env = mock.Mock()
        env.get_dataset.return_value = raw
        gym_api = mock.Mock()
        gym_api.make.return_value = env
        d4rl_api = mock.Mock()
        monkeypatch.setattr(d4rl_dataset_module, "gym", gym_api)
        monkeypatch.setattr(d4rl_dataset_module, "d4rl", d4rl_api)

        dataset = D4RLDataset.from_path(dataset_path, task_name="custom-test-v0")

        np.testing.assert_array_equal(dataset.observations, raw["observations"])
        np.testing.assert_array_equal(
            dataset.next_observations, raw["next_observations"]
        )
        d4rl_api.qlearning_dataset.assert_not_called()
        env.close.assert_called_once_with()


class TestMathDatasetMultithread:
    """Tests for ReasoningDataset multithread processing consistency."""

    @pytest.fixture
    def mock_tokenizer(self):
        """Create a mock tokenizer for testing."""
        tokenizer = mock.Mock()
        tokenizer.is_fast = True
        tokenizer.eos_token_id = 2

        def apply_chat_template_side_effect(
            prompts, tokenize=False, add_generation_prompt=True
        ):
            """Mock apply_chat_template that handles generator input."""
            # Convert generator to list if needed
            prompts_list = list(prompts) if not isinstance(prompts, list) else prompts
            return [
                f"<|user|>\n{prompt}\n<|assistant|>\n"
                if isinstance(prompt, str)
                else prompt
                for prompt in prompts_list
            ]

        tokenizer.apply_chat_template = mock.Mock(
            side_effect=apply_chat_template_side_effect
        )
        tokenizer.batch_encode_plus = mock.Mock(
            side_effect=lambda texts: {
                "input_ids": [[1] * len(text.split()) for text in texts]
            }
        )
        tokenizer.encode = mock.Mock(side_effect=lambda text: [1] * len(text.split()))
        return tokenizer

    @pytest.fixture
    def mock_config(self):
        """Create a mock config for testing."""
        config = DictConfig(
            {
                "data": {
                    "max_prompt_length": 1000,
                    "prompt_key": "question",
                    "answer_key": "answer",
                    "apply_chat_template": True,
                    "filter_prompt_by_length": False,
                    "process_workers": 4,
                    "process_batch_size": 32,
                }
            }
        )
        return config

    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing (at least 10000 items)."""
        # Generate at least 10000 math problems
        data = []
        operations = [
            ("+", lambda a, b: a + b),
            ("-", lambda a, b: a - b),
            ("*", lambda a, b: a * b),
            ("/", lambda a, b: a // b if b != 0 else 0),
        ]

        for i in range(10000):
            op_symbol, op_func = random.choice(operations)
            a = random.randint(1, 1000)
            b = random.randint(1, 1000) if op_symbol != "/" else random.randint(1, 100)
            if op_symbol == "/" and b == 0:
                b = 1
            result = op_func(a, b)
            question = f"What is {a} {op_symbol} {b}?"
            data.append({"question": question, "answer": str(result)})

        return data

    def test_multithread_vs_singlethread_consistency(
        self, mock_tokenizer, mock_config, sample_data, tmp_path
    ):
        """
        Test that multithread processing produces identical results to single-thread processing.

        This test verifies that:
        1. Results from multi-worker processing match single-worker processing
        2. All keys are the same
        3. All values are the same
        """
        # Create a temporary JSON file with sample data
        data_file = tmp_path / "test_data.json"
        with open(data_file, "w", encoding="utf-8") as f:
            json.dump(sample_data, f)

        # Create ReasoningDataset instance to get the configuration
        dataset = ReasoningDataset(
            data_paths=str(data_file),
            config=mock_config,
            tokenizer=mock_tokenizer,
        )

        # Use original raw data (before processing) for testing
        # We need to reload the raw data to avoid double processing
        raw_data = dataset._load_data()

        # Deep copy to avoid modifying the original
        raw_data_multithread = copy.deepcopy(raw_data)
        raw_data_singlethread = copy.deepcopy(raw_data)

        # Test with multithread parameters
        time_start = time.time()
        data_multithread = dataset.load_post_process(
            raw_data_multithread, dataset.process_workers, dataset.process_batch_size
        )
        time_elapse_multithread = time.time() - time_start

        # Test with single thread
        time_start = time.time()
        data_singlethread = dataset.load_post_process(raw_data_singlethread, 1, 1)
        time_elapse_singlethread = time.time() - time_start

        # Verify lengths are equal
        assert len(data_multithread) == len(data_singlethread), (
            f"Length mismatch: multithread={len(data_multithread)}, singlethread={len(data_singlethread)}"
        )

        # Verify all items have the same keys and values
        for idx, (item_mt, item_st) in enumerate(
            zip(data_multithread, data_singlethread)
        ):
            keys_mt, keys_st = item_mt.keys(), item_st.keys()
            assert keys_mt == keys_st, (
                f"Keys mismatch at index {idx}: "
                f"multithread={list(keys_mt)}, singlethread={list(keys_st)}"
            )

            # Check all values are equal
            unequal_keys = [key for key in keys_mt if item_mt[key] != item_st[key]]
            assert len(unequal_keys) == 0, (
                f"Values mismatch at index {idx} for keys: {unequal_keys}"
            )

        # Log timing information (for debugging)
        print(
            f"Data count: {len(data_multithread)}, "
            f"Multithread processing time: {time_elapse_multithread:.2f}s, "
            f"Singlethread processing time: {time_elapse_singlethread:.2f}s"
        )

    def test_multithread_consistency_with_filter(
        self, mock_tokenizer, mock_config, sample_data, tmp_path
    ):
        """
        Test multithread processing consistency when filter_prompt_by_length is enabled.
        """
        # Update config to enable filtering
        mock_config.data.filter_prompt_by_length = True
        mock_config.data.max_prompt_length = 50  # Reasonable limit to test filtering

        # Create a temporary JSON file with sample data
        data_file = tmp_path / "test_data.json"
        with open(data_file, "w", encoding="utf-8") as f:
            json.dump(sample_data, f)

        # Create ReasoningDataset instance to get the configuration
        dataset = ReasoningDataset(
            data_paths=str(data_file),
            config=mock_config,
            tokenizer=mock_tokenizer,
        )

        # Use original raw data (before processing) for testing
        raw_data = dataset._load_data()

        # Deep copy to avoid modifying the original
        raw_data_multithread = copy.deepcopy(raw_data)
        raw_data_singlethread = copy.deepcopy(raw_data)

        # Test with multithread parameters
        data_multithread = dataset.load_post_process(
            raw_data_multithread, dataset.process_workers, dataset.process_batch_size
        )

        # Test with single thread
        data_singlethread = dataset.load_post_process(raw_data_singlethread, 1, 1)

        # Verify consistency
        assert len(data_multithread) == len(data_singlethread), (
            f"Length mismatch: multithread={len(data_multithread)}, singlethread={len(data_singlethread)}"
        )

        # Verify that some data was filtered (not all data passed)
        assert len(data_multithread) <= len(raw_data), (
            f"Filtering should reduce data size, but got {len(data_multithread)} >= {len(raw_data)}"
        )

        for idx, (item_mt, item_st) in enumerate(
            zip(data_multithread, data_singlethread)
        ):
            assert item_mt.keys() == item_st.keys(), f"Keys mismatch at index {idx}"
            for key in item_mt.keys():
                assert item_mt[key] == item_st[key], (
                    f"Mismatch at index {idx}, key {key}"
                )

        print(
            f"Filtered data count: {len(data_multithread)}/{len(raw_data)} "
            f"(max_prompt_length={mock_config.data.max_prompt_length})"
        )


if __name__ == "__main__":
    pytest.main(["-v", __file__])


def test_split_dict_to_chunk_keeps_mixed_fields_aligned():
    batch = {
        "values": torch.arange(10),
        "sample_ids": list(range(10)),
        "nested": {"values": torch.arange(10) + 100},
    }

    chunks = split_dict_to_chunk(batch, 3)

    assert [chunk["values"].tolist() for chunk in chunks] == [
        [0, 1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
    ]
    assert [chunk["sample_ids"] for chunk in chunks] == [
        [0, 1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
    ]
    assert [chunk["nested"]["values"].tolist() for chunk in chunks] == [
        [100, 101, 102, 103],
        [104, 105, 106],
        [107, 108, 109],
    ]


def test_split_dict_to_chunk_returns_requested_number_of_chunks():
    batch = {"values": torch.arange(2), "sample_ids": ["a", "b"]}

    chunks = split_dict_to_chunk(batch, 4)

    assert len(chunks) == 4
    assert [chunk["values"].tolist() for chunk in chunks] == [[0], [1], [], []]
    assert [chunk["sample_ids"] for chunk in chunks] == [["a"], ["b"], [], []]


class _LegacyDataset:
    """Mimics lerobot < 0.2: the task lives inside the frame dict."""

    def __init__(self):
        self.frames = []
        self.saved_episodes = 0

    def add_frame(self, frame):
        if "task" not in frame:
            raise ValueError("Missing features: {'task'}")
        self.frames.append(frame)

    def save_episode(self):
        self.saved_episodes += 1


class _PostRevertDataset(_LegacyDataset):
    """Mimics lerobot >= 0.4: back to ``add_frame(frame)``, but it pops the task.

    0.4 reverted the 0.3.x signature, so a version-number check would dispatch
    this one wrongly. It also mutates the caller's dict.
    """

    def add_frame(self, frame):
        if "task" not in frame:
            raise ValueError("Missing features: {'task'}")
        self.frames.append({**frame, "task": frame.pop("task")})


class _CurrentDataset:
    """Mimics lerobot >= 0.3: the task is a separate argument.

    Like the real implementation, a ``task`` key inside *frame* is rejected
    because it is not part of the feature schema.
    """

    def __init__(self):
        self.frames = []
        self.tasks = []
        self.saved_episodes = 0

    def add_frame(self, frame, task, timestamp=None):
        if "task" in frame:
            raise ValueError("Extra features: {'task'}")
        self.frames.append(frame)
        self.tasks.append(task)

    def save_episode(self):
        self.saved_episodes += 1


class _StreamingScalarFeatureDataset(_LegacyDataset):
    """Mimic a streaming LeRobot dataset with scalar HF features."""

    def __init__(self):
        from datasets import Features, Value

        super().__init__()
        self.hf_features = Features(
            {
                "done": Value("bool"),
                "is_success": Value("bool"),
                "segment_id": Value("uint8"),
            }
        )
        self.episode_buffer = {
            "done": [],
            "is_success": [],
            "segment_id": [],
            "size": 0,
        }
        self.image_writer = None

    def add_frame(self, frame):
        self.episode_buffer["done"].append(frame["done"])
        self.episode_buffer["is_success"].append(frame["is_success"])
        self.episode_buffer["segment_id"].append(frame["segment_id"])
        self.episode_buffer["size"] += 1

    def save_episode(self):
        assert all(isinstance(value, bool) for value in self.episode_buffer["done"])
        assert all(
            isinstance(value, bool) for value in self.episode_buffer["is_success"]
        )
        assert all(
            isinstance(value, int) for value in self.episode_buffer["segment_id"]
        )
        self.saved_episodes += 1


def _make_writer(dataset):
    # ``create()`` needs a real lerobot install, so attach the dataset the way
    # ``create()`` would.
    writer = LeRobotDatasetWriter()
    writer.dataset = dataset
    return writer


def _episode(n=2):
    return [{"state": i, "actions": i, "task": "pick up the cube"} for i in range(n)]


def test_legacy_dataset_keeps_task_in_frame():
    dataset = _LegacyDataset()
    _make_writer(dataset).add_episode(_episode())

    assert [f["task"] for f in dataset.frames] == ["pick up the cube"] * 2
    assert dataset.saved_episodes == 1


def test_writer_propagates_dataset_finalize_failure():
    class Dataset:
        episode_buffer = {"frame": [1]}
        hf_dataset = object()

        def finalize(self):
            raise OSError("cannot flush metadata")

    dataset = Dataset()
    writer = _make_writer(dataset)
    with pytest.raises(OSError, match="cannot flush metadata"):
        writer.finalize()
    assert writer.dataset is None
    assert dataset.episode_buffer is None
    assert dataset.hf_dataset is None


def test_current_dataset_gets_task_as_argument():
    dataset = _CurrentDataset()
    _make_writer(dataset).add_episode(_episode())

    assert dataset.tasks == ["pick up the cube"] * 2
    assert all("task" not in f for f in dataset.frames)
    assert dataset.frames[0]["state"] == 0
    assert dataset.saved_episodes == 1


def test_streaming_writer_converts_scalar_schema_arrays_before_save():
    dataset = _StreamingScalarFeatureDataset()
    writer = _make_writer(dataset)
    writer.add_frame(
        {
            "done": np.array([False], dtype=bool),
            "is_success": np.array([False], dtype=bool),
            "segment_id": np.array([3], dtype=np.uint8),
            "task": "pick up the cube",
        }
    )

    assert writer.save_episode(is_success=True) == 1
    assert dataset.episode_buffer == {
        "done": [True],
        "is_success": [True],
        "segment_id": [3],
        "size": 1,
    }
    assert dataset.saved_episodes == 1


ALL_SHAPES = [_LegacyDataset, _CurrentDataset, _PostRevertDataset]


def test_post_revert_dataset_keeps_task_in_frame():
    # lerobot >= 0.4 took the 0.3.x signature back out again.
    dataset = _PostRevertDataset()
    _make_writer(dataset).add_episode(_episode())

    assert [f["task"] for f in dataset.frames] == ["pick up the cube"] * 2
    assert dataset.saved_episodes == 1


@pytest.mark.parametrize("dataset_cls", ALL_SHAPES)
def test_caller_frames_are_not_mutated(dataset_cls):
    # The DAgger worker shares these dicts with the in-memory training store,
    # and lerobot >= 0.4 pops "task" out of whatever frame it is handed.
    episode = _episode()
    before = [dict(f) for f in episode]
    _make_writer(dataset_cls()).add_episode(episode)

    assert episode == before


@pytest.mark.parametrize("dataset_cls", ALL_SHAPES)
def test_frame_without_task_is_rejected(dataset_cls):
    with pytest.raises(ValueError, match="missing the required 'task' field"):
        add_frame_to_dataset(dataset_cls(), {"state": 0, "actions": 0})


@pytest.mark.parametrize("dataset_cls", ALL_SHAPES)
def test_add_frame_to_dataset_is_usable_standalone(dataset_cls):
    # The toolkit collectors drive LeRobotDataset directly, without the writer.
    dataset = dataset_cls()
    add_frame_to_dataset(dataset, {"state": 0, "task": "wipe the table"})

    assert len(dataset.frames) == 1


def test_empty_episode_is_skipped():
    dataset = _CurrentDataset()
    _make_writer(dataset).add_episode([])

    assert dataset.frames == []
    assert dataset.saved_episodes == 0


# --------------------------------------------------------------------------
# episode_boundaries: dataset format v2.1 vs v3.0
# --------------------------------------------------------------------------


class _V21Dataset:
    """Dataset format v2.1: a dict of two tensors on the dataset itself."""

    def __init__(self, starts, ends):
        self.episode_data_index = {
            "from": torch.tensor(starts),
            "to": torch.tensor(ends),
        }


class _V30Meta:
    def __init__(self, starts, ends):
        self.episodes = {"dataset_from_index": starts, "dataset_to_index": ends}


class _V30Dataset:
    """Dataset format v3.0 (lerobot >= 0.4): columns on ``meta.episodes``."""

    def __init__(self, starts, ends):
        self.episode_data_index = None
        self.meta = _V30Meta(starts, ends)


@pytest.mark.parametrize("dataset_cls", [_V21Dataset, _V30Dataset])
def test_episode_boundaries_agree_across_formats(dataset_cls):
    starts, ends = episode_boundaries(dataset_cls([0, 3, 7], [3, 7, 9]))

    assert starts == [0, 3, 7]
    assert ends == [3, 7, 9]
    assert all(isinstance(x, int) for x in starts + ends)


@pytest.mark.parametrize("episodes", [[3], [4, 1]])
def test_lerobot_subset_preserves_episode_boundaries(episodes):
    starts = [position * 3 for position in range(len(episodes))]
    ends = [start + 3 for start in starts]
    dataset = _V21Dataset(starts, ends)
    dataset.episodes = episodes

    index_episode_subset_by_id(dataset)
    index_episode_subset_by_id(dataset)

    assert episode_boundaries(dataset) == (starts, ends)
    assert dataset.episode_data_index["from"][episodes].tolist() == starts
    assert dataset.episode_data_index["to"][episodes].tolist() == ends


def test_episode_boundaries_reports_an_unknown_layout():
    class _Alien:
        episode_data_index = None
        meta = None

    with pytest.raises(RuntimeError, match="Cannot determine episode boundaries"):
        episode_boundaries(_Alien())


def test_episode_boundaries_rejects_v30_meta_without_the_columns():
    class _Partial:
        episode_data_index = None
        meta = _V30Meta([0], [1])

    _Partial.meta.episodes = {"length": [1]}

    with pytest.raises(RuntimeError, match="Cannot determine episode boundaries"):
        episode_boundaries(_Partial())


def _stub_openpi_tokenizer(monkeypatch):
    class _DummyTokenizer:
        def __init__(self, max_len: int = 200):
            self._max_len = max_len

        def tokenize(self, prompt: str, state=None):
            del prompt, state
            tokens = np.zeros((self._max_len,), dtype=np.int64)
            mask = np.zeros((self._max_len,), dtype=bool)
            tokens[0], mask[0] = 1, True
            return tokens, mask

    monkeypatch.setattr(
        "rlinf.models.embodiment.openpi.transforms.tokenizer.PaligemmaTokenizer",
        _DummyTokenizer,
    )


@pytest.mark.parametrize(
    "config_name,image_key,wrist_key,state_key,action_key",
    [
        ("pi05_libero", "image", "wrist_image", "state", "actions"),
        (
            "pi05_libero_mem",
            "observation.images.image",
            "observation.images.wrist_image",
            "observation.state",
            "action",
        ),
    ],
)
def test_openpi_libero_config_maps_dataset_fields(
    config_name, image_key, wrist_key, state_key, action_key, monkeypatch
):
    _stub_openpi_tokenizer(monkeypatch)
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

    config = get_openpi_config(config_name)
    data_config = config.data.create(config.assets_dirs, config.model)
    sample = {
        image_key: np.full((8, 8, 3), 10, dtype=np.uint8),
        wrist_key: np.full((8, 8, 3), 20, dtype=np.uint8),
        state_key: np.arange(8, dtype=np.float32),
        action_key: np.arange(70, dtype=np.float32).reshape(10, 7),
        "prompt": "pick up the cup",
    }
    transformed = sample
    for transform in (
        *data_config.repack_transforms.inputs,
        *data_config.data_transforms.inputs,
    ):
        transformed = transform(transformed)

    assert data_config.action_sequence_keys == (action_key,)
    assert data_config.prompt_from_task
    np.testing.assert_array_equal(transformed["image"]["base_0_rgb"], sample[image_key])
    np.testing.assert_array_equal(
        transformed["image"]["left_wrist_0_rgb"], sample[wrist_key]
    )
    np.testing.assert_array_equal(transformed["state"], sample[state_key])
    np.testing.assert_array_equal(transformed["actions"], sample[action_key])
    assert transformed["prompt"] == sample["prompt"]


@pytest.mark.parametrize("num_frames", [1, 3])
@pytest.mark.parametrize("image_dtype", [np.uint8, np.float32])
def test_short_memory_dataset_preserves_targets_and_padding(
    num_frames, image_dtype, monkeypatch
):
    from datasets import Dataset

    torchvision = pytest.importorskip("torchvision")
    monkeypatch.delattr(torchvision.io, "VideoReader", raising=False)

    from rlinf.data.datasets.openpi.short_memory import (
        ShortMemoryDataset,
        collate_fn,
    )

    # A LeRobot episode subset retains global indices, with clamped pad frames.
    indices = torch.tensor([104] if num_frames == 1 else [101, 102, 104])
    padding = torch.tensor([False] if num_frames == 1 else [True, False, False])
    cameras = indices[:, None, None, None].expand(-1, 2, 2, 3).float()
    raw = {
        "index": indices,
        "index_is_pad": padding,
        "camera": cameras[0] if num_frames == 1 else cameras,
        "state": np.array([4.0, 5.0], dtype=np.float32),
        "prompt": "current task",
        "actions": np.array([[1.0], [2.0]], dtype=np.float32),
    }
    lerobot = mock.MagicMock()
    lerobot.meta.camera_keys = ["camera"]
    lerobot.hf_dataset = Dataset.from_dict(
        {"timestamp": [10.0, 10.051, 10.102, 10.155, 10.207]}
    ).with_format("torch")
    lerobot.__getitem__.return_value = raw
    transformed_indices, tokenized_prompts = [], []

    def frame_transform(frame):
        transformed_indices.append(int(frame["index"]))
        return {
            "image": {"base_0_rgb": np.asarray(frame["camera"], dtype=image_dtype)},
            "image_mask": {"base_0_rgb": True},
            "state": frame["state"],
            "prompt": frame["prompt"],
            "actions": frame["actions"],
        }

    def sample_transform(frame):
        tokenized_prompts.append(frame.pop("prompt"))
        frame["tokenized_prompt"] = np.array([7, 8])
        frame["tokenized_prompt_mask"] = np.array([True, True])
        return frame

    dataset = ShortMemoryDataset(
        lerobot,
        frame_transform,
        sample_transform,
        num_frames=num_frames,
        action_keys=("actions",),
    )
    sample = dataset[3]

    assert transformed_indices == ([104] if num_frames == 1 else [102, 104])
    assert tokenized_prompts == ["current task"]
    np.testing.assert_array_equal(sample["state"], raw["state"])
    np.testing.assert_array_equal(sample["actions"], raw["actions"])
    np.testing.assert_array_equal(sample["image_mask"]["base_0_rgb"], ~padding)
    assert sample["image"]["base_0_rgb"].dtype == image_dtype
    assert sample["history_time_offsets"].dtype == np.float32
    np.testing.assert_array_equal(
        sample["image"]["base_0_rgb"][:, 0, 0, 0],
        [104] if num_frames == 1 else [0, 102, 104],
    )
    np.testing.assert_allclose(
        sample["history_time_offsets"],
        [0.0] if num_frames == 1 else [0.0, -0.104, 0.0],
        atol=1e-6,
    )
    observation, actions = collate_fn([sample])
    torch.testing.assert_close(observation.state, torch.from_numpy(raw["state"])[None])
    torch.testing.assert_close(actions, torch.from_numpy(raw["actions"])[None])
    torch.testing.assert_close(
        observation.history_time_offsets,
        torch.from_numpy(sample["history_time_offsets"])[None],
    )
    baseline, baseline_actions = collate_fn([sample], include_history=False)
    assert baseline.images["base_0_rgb"].shape == (1, 2, 2, 3)
    assert baseline.image_masks["base_0_rgb"].shape == (1,)
    assert baseline.history_time_offsets is None
    torch.testing.assert_close(
        baseline.images["base_0_rgb"], observation.images["base_0_rgb"][:, -1]
    )
    torch.testing.assert_close(
        baseline.image_masks["base_0_rgb"],
        observation.image_masks["base_0_rgb"][:, -1],
    )
    for field in ("state", "tokenized_prompt", "tokenized_prompt_mask"):
        torch.testing.assert_close(
            getattr(baseline, field), getattr(observation, field)
        )
    torch.testing.assert_close(baseline_actions, actions)


@pytest.mark.parametrize("action_key", ["actions", "action"])
@pytest.mark.parametrize("tensor_actions", [False, True])
def test_short_memory_dataset_isolates_action_updates(action_key, tensor_actions):
    from datasets import Dataset

    from rlinf.data.datasets.openpi.short_memory import ShortMemoryDataset

    original_actions = np.array([[5.0], [7.0]], dtype=np.float32)
    raw = {
        "index": torch.tensor([0, 1, 2]),
        "index_is_pad": torch.tensor([False, False, False]),
        "camera": np.zeros((3, 2, 2, 3), dtype=np.uint8),
        "state": np.array([2.0], dtype=np.float32),
        action_key: (
            torch.from_numpy(original_actions.copy())
            if tensor_actions
            else original_actions.copy()
        ),
    }
    lerobot = mock.MagicMock()
    lerobot.meta.camera_keys = ["camera"]
    lerobot.hf_dataset = Dataset.from_dict({"timestamp": [0.0, 0.1, 0.2]})
    lerobot.__getitem__.return_value = raw
    transformed_actions = []

    def frame_transform(frame):
        actions = np.asarray(frame[action_key])
        actions -= frame["state"]
        transformed_actions.append(actions.copy())
        return {
            "image": {"base_0_rgb": frame["camera"]},
            "image_mask": {"base_0_rgb": True},
            "actions": actions,
        }

    dataset = ShortMemoryDataset(
        lerobot,
        frame_transform,
        lambda frame: frame,
        num_frames=3,
        action_keys=(action_key,),
    )
    for _ in range(2):
        sample = dataset[2]
        np.testing.assert_array_equal(
            sample["actions"], original_actions - raw["state"]
        )
        np.testing.assert_array_equal(raw[action_key], original_actions)
    for actions in transformed_actions:
        np.testing.assert_array_equal(actions, original_actions - raw["state"])


# Skip codec round-trip tests when the optional backends are not installed.
_CODECS = []
try:
    import lz4.frame  # noqa: F401

    _CODECS.append("lz4")
except ImportError:
    pass
try:
    import zstandard  # noqa: F401

    _CODECS.append("zstd")
except ImportError:
    pass

requires_codec = pytest.mark.skipif(
    not _CODECS, reason="no observation compression codec (lz4/zstd) installed"
)


def _make_payload(num_envs: int = 4) -> dict:
    """A payload shaped like EnvWorker._build_rollout_input_data output."""
    obs = {
        "main_images": torch.randint(0, 256, (num_envs, 8, 8, 3), dtype=torch.uint8),
        "extra_view_images": torch.randint(
            0, 256, (num_envs, 6, 6, 3), dtype=torch.uint8
        ),
        "states": torch.randn(num_envs, 7, dtype=torch.float32),
        "task_descriptions": ["put carrot on plate"] * num_envs,
    }
    return {
        "obs": obs,
        "final_obs": {
            "main_images": torch.randint(
                0, 256, (num_envs, 8, 8, 3), dtype=torch.uint8
            ),
            "states": torch.randn(num_envs, 7, dtype=torch.float32),
        },
        "rlt_switch_flags": None,
    }


def _assert_payload_equal(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for key in a:
        va, vb = a[key], b[key]
        if isinstance(va, dict):
            _assert_payload_equal(va, vb)
        elif isinstance(va, torch.Tensor):
            assert torch.equal(va, vb), f"tensor mismatch for {key!r}"
        else:
            assert va == vb, f"value mismatch for {key!r}"


def _cfg(**overrides):
    # A plain dict is sufficient: the codec only calls ``config.get(...)``,
    # which both ``dict`` and OmegaConf's ``DictConfig`` support identically.
    base = {"enable": True, "codec": "lz4", "level": 1, "xor_delta": True}
    base.update(overrides)
    return base


@requires_codec
@pytest.mark.parametrize("codec", _CODECS)
@pytest.mark.parametrize("xor_delta", [True, False])
def test_compress_decompress_is_lossless(codec, xor_delta):
    payload = _make_payload()
    config = _cfg(codec=codec, xor_delta=xor_delta)

    compressed = compress_obs(payload, config)
    # Image tensors are replaced by self-describing marker dicts...
    assert _CODEC_KEY in compressed["obs"]["main_images"]
    assert _CODEC_KEY in compressed["obs"]["extra_view_images"]
    # ...while non-image fields are passed through untouched.
    assert isinstance(compressed["obs"]["states"], torch.Tensor)
    assert compressed["obs"]["task_descriptions"] == payload["obs"]["task_descriptions"]

    restored = decompress_obs(compressed)
    _assert_payload_equal(payload, restored)


@requires_codec
def test_single_env_batch_roundtrip():
    # XOR-delta is skipped when there is only one frame; must still be lossless.
    payload = _make_payload(num_envs=1)
    restored = decompress_obs(compress_obs(payload, _cfg(xor_delta=True)))
    _assert_payload_equal(payload, restored)


def test_disabled_config_is_passthrough():
    payload = _make_payload()
    assert compress_obs(payload, _cfg(enable=False)) is payload
    assert compress_obs(payload, None) is payload
    assert not is_compression_enabled(None)
    assert not is_compression_enabled(_cfg(enable=False))
    assert is_compression_enabled(_cfg(enable=True))


def test_decompress_on_uncompressed_payload_is_noop():
    # The rollout worker always routes received data through decompress_obs, so
    # it must be a no-op on payloads sent without compression.
    payload = _make_payload()
    restored = decompress_obs(payload)
    _assert_payload_equal(payload, restored)


@requires_codec
def test_only_uint8_images_are_compressed():
    # A float image-shaped tensor is not a uint8 observation and must be left
    # untouched, as must low-rank uint8 tensors (e.g. flags).
    payload = {
        "obs": {
            "float_map": torch.randn(4, 8, 8, 3),
            "uint8_flags": torch.ones(4, dtype=torch.uint8),
        }
    }
    compressed = compress_obs(payload, _cfg())
    assert isinstance(compressed["obs"]["float_map"], torch.Tensor)
    assert isinstance(compressed["obs"]["uint8_flags"], torch.Tensor)


def test_unknown_codec_raises():
    payload = _make_payload()
    with pytest.raises(ValueError, match="Unknown observation compression codec"):
        compress_obs(payload, _cfg(codec="bogus"))


@requires_codec
@pytest.mark.parametrize("codec", _CODECS)
def test_routing_split_then_compress_roundtrip(codec):
    """Compression must be compatible with the Env->Rollout channel routing.

    The env worker installs compression as a ``split_fn`` so it runs *after*
    the scheduler splits the batch: ``infer_batch_size`` and ``split_batch``
    see plain tensors, and each shard is compressed independently. This test
    reproduces that flow with the real routing helpers and asserts the payload
    survives split -> compress -> decompress -> merge unchanged.
    """
    routing = pytest.importorskip("rlinf.scheduler.worker.routing")

    payload = _make_payload(num_envs=6)
    # The scheduler infers the batch size from the *uncompressed* payload.
    assert routing.infer_batch_size(payload) == 6

    # split_fn = split_batch first, then compress each shard (env send path).
    split_sizes = [2, 1, 3]
    shards = routing.split_batch(payload, split_sizes)
    compressed_shards = [compress_obs(shard, _cfg(codec=codec)) for shard in shards]

    # Rollout side: decompress each shard, then merge (merge_obs path).
    restored_shards = [decompress_obs(shard) for shard in compressed_shards]
    merged = routing.merge_batches(restored_shards)
    _assert_payload_equal(payload, merged)


def test_infer_obs_batch_size_uncompressed():
    payload = _make_payload(num_envs=5)
    assert infer_obs_batch_size(payload) == 5
    # Also accepts a bare obs dict (no "obs" wrapper).
    assert infer_obs_batch_size(payload["obs"]) == 5


@requires_codec
def test_infer_obs_batch_size_with_compressed_images():
    # The rollout worker infers batch size on the receive path, before
    # decompression, so a compressed image must still report its batch size.
    payload = _make_payload(num_envs=5)
    compressed = compress_obs(payload, _cfg())
    assert is_compressed_image(compressed["obs"]["main_images"])
    assert infer_obs_batch_size(compressed) == 5


@requires_codec
def test_infer_obs_batch_size_images_only():
    # Regression: a batch whose only batched field is a (compressed) image,
    # with no states/task_descriptions, must not break batch-size inference.
    payload = {
        "obs": {
            "main_images": torch.randint(0, 256, (3, 8, 8, 3), dtype=torch.uint8),
        }
    }
    compressed = compress_obs(payload, _cfg())
    assert infer_obs_batch_size(compressed) == 3


def test_infer_obs_batch_size_raises_when_unbatched():
    with pytest.raises(ValueError, match="Cannot infer batch size"):
        infer_obs_batch_size({"obs": {}})


def test_env_output_composes_one_transition_object():
    transition = EnvTransition(
        rewards=torch.ones(2, 1),
        dones=torch.zeros(2, 1, dtype=torch.bool),
    )
    output = EnvOutput(obs={"states": torch.zeros(2, 3)}, transition=transition)

    assert output.transition is transition
    assert output.rewards is transition.rewards
    assert output.dones is transition.dones
    assert set(output.__dataclass_fields__) == {
        "obs",
        "transition",
        "final_obs",
        "env_infos",
    }


def test_env_output_preserves_nested_observations():
    def observation(value):
        return {
            "states": torch.full((2, 3), value),
            "depth_images": torch.full((2, 2, 2), value),
            "reset_mask": torch.tensor([False, True]),
            "history": {
                "main_images": torch.full((2, 3, 2, 2, 3), value),
                "wrist_images": torch.full((2, 3, 2, 2, 3), value + 1),
                "frame_mask": torch.tensor([[False, True, True]] * 2),
                "time_offsets": torch.tensor([[0.0, -3.5, 0.0]] * 2),
            },
        }

    output = EnvOutput(obs=observation(1), final_obs=observation(7))
    payload = output.to_dict()

    for name, original in (("obs", output.obs), ("final_obs", output.final_obs)):
        assert "depth_images" not in payload[name]
        for key in ("states", "reset_mask", "history"):
            torch.testing.assert_close(payload[name][key], original[key])
    assert (
        "history" not in EnvOutput(obs={"states": torch.zeros(2, 3)}).to_dict()["obs"]
    )
    shards = PolicyInput(obs=payload["obs"]).split([1, 1])
    for index, shard in enumerate(shards):
        torch.testing.assert_close(
            shard.obs["history"]["main_images"],
            output.obs["history"]["main_images"][index : index + 1],
        )


@pytest.mark.parametrize(
    "reset_config, expected_updates",
    [({}, 1), ({"use_fixed_reset_state_ids": True}, 0)],
    ids=["optional-setting-absent", "fixed-reset-ids"],
)
def test_env_worker_finishes_eval_with_optional_fixed_reset_ids(
    probe_pool, reset_config, expected_updates
):
    cfg = OmegaConf.create(
        {
            "runner": {"only_eval": True},
            "env": {"eval": {"auto_reset": False, "video_cfg": {"save_video": False}}},
            "rollout": {"pipeline_stage_num": 1},
        }
    )
    cfg.env.eval.update(reset_config)

    def _scenario(worker, expected=expected_updates):
        class EvalEnv:
            reset_updates = 0

            def update_reset_state_ids(self):
                self.reset_updates += 1

        OmegaConf.set_struct(worker.cfg, True)
        worker.eval_env_list = [EvalEnv()]
        worker.finish_rollout(mode="eval")
        assert worker.eval_env_list[0].reset_updates == expected

    _run_env_scenario(probe_pool, cfg, _scenario)


@pytest.mark.parametrize("array_type", [torch.tensor, np.array])
@pytest.mark.parametrize("later_reset", [False, True])
def test_env_worker_restores_terminal_observations(probe_pool, array_type, later_reset):
    def _scenario(worker):
        def observation(value):
            return {
                "states": array_type([[value], [value + 1]]),
                "task_descriptions": [f"task {value}", f"task {value + 1}"],
                "history": {
                    "main_images": array_type([[[value]], [[value + 1]]]),
                    "frame_mask": array_type([[False, True], [True, True]]),
                    "time_offsets": array_type(
                        [[0.0, -value / 10], [-value / 10, 0.0]]
                    ),
                },
            }

        current, terminal = observation(1), observation(7)
        original = copy.deepcopy(current)
        infos = [
            {
                "final_observation": terminal,
                "_final_observation": array_type([[True], [False]]),
            }
        ]
        if later_reset:
            infos.append(
                {
                    "final_observation": observation(11),
                    "_final_observation": array_type([[False], [True]]),
                }
            )
        merged = worker._build_chunk_final_obs([current], infos)

        expected = observation(7)
        second = observation(11 if later_reset else 1)
        expected["states"][1] = second["states"][1]
        expected["task_descriptions"][1] = second["task_descriptions"][1]
        for key in expected["history"]:
            expected["history"][key][1] = second["history"][key][1]
        for key in ("states", "history"):
            torch.testing.assert_close(merged[key], expected[key])
            torch.testing.assert_close(current[key], original[key])
        assert merged["task_descriptions"] == expected["task_descriptions"]
        assert current["task_descriptions"] == original["task_descriptions"]
        merged["history"]["main_images"][0] = 100
        merged["task_descriptions"][0] = "changed"
        np.testing.assert_array_equal(
            terminal["history"]["main_images"], [[[7]], [[8]]]
        )
        assert terminal["task_descriptions"] == ["task 7", "task 8"]

    _run_env_scenario(probe_pool, None, _scenario)


def test_vla_sft_checkpoint_restores_data_order_and_rng(probe_pool, tmp_path):
    tmp_dir = str(tmp_path)

    def _scenario(worker):
        from torch.utils.data.distributed import DistributedSampler
        from torchdata.stateful_dataloader import StatefulDataLoader

        from rlinf.data.datasets.common.epoch import forward_set_epoch
        from rlinf.utils.utils import get_rng_state, set_rng_state

        def _reset_loader():
            dataset = torch.arange(40)
            sampler = DistributedSampler(
                dataset, num_replicas=1, rank=0, shuffle=True, seed=19
            )
            worker.data_loader = StatefulDataLoader(
                dataset,
                batch_size=4,
                sampler=sampler,
            )
            worker.data_iter = iter(worker.data_loader)

        original_rng = get_rng_state()
        try:
            _reset_loader()
            worker._data_epoch = 2
            forward_set_epoch(worker.data_loader, worker._data_epoch)
            worker.data_iter = iter(worker.data_loader)
            for _ in range(3):
                next(worker.data_iter)
            worker._save_data_checkpoint(tmp_dir)

            expected_torch = torch.rand(3)
            expected_numpy = np.random.random(3)
            expected_python = random.random()
            expected_remaining = torch.cat(list(worker.data_iter))
            worker._data_epoch += 1
            forward_set_epoch(worker.data_loader, worker._data_epoch)
            expected_next_epoch = torch.cat(list(worker.data_loader))

            _reset_loader()
            worker._data_epoch = 0
            torch.manual_seed(101)
            np.random.seed(101)
            random.seed(101)
            worker._load_data_checkpoint(tmp_dir)

            assert worker._data_epoch == 2
            torch.testing.assert_close(torch.rand(3), expected_torch, rtol=0, atol=0)
            np.testing.assert_array_equal(np.random.random(3), expected_numpy)
            assert random.random() == expected_python
            first_batch = next(worker.data_iter)
            torch.testing.assert_close(
                first_batch, expected_remaining[:4], rtol=0, atol=0
            )
            actual_remaining = torch.cat([first_batch, *list(worker.data_iter)])
            torch.testing.assert_close(
                actual_remaining, expected_remaining, rtol=0, atol=0
            )

            worker._data_epoch += 1
            forward_set_epoch(worker.data_loader, worker._data_epoch)
            actual_next_epoch = torch.cat(list(worker.data_loader))
            torch.testing.assert_close(
                actual_next_epoch, expected_next_epoch, rtol=0, atol=0
            )
        finally:
            set_rng_state(original_rng)

    _run_vla_sft_scenario(probe_pool, None, _scenario)


@pytest.mark.parametrize("with_policy_inputs", [False, True])
@pytest.mark.parametrize("with_reset_mask", [False, True])
def test_env_output_preserves_optional_fields_through_policy_transport(
    probe_pool,
    with_policy_inputs,
    with_reset_mask,
):
    obs = {"states": torch.zeros(4, 3)}
    if with_policy_inputs:
        obs["policy_inputs"] = {"features": torch.arange(8).reshape(4, 2)}
    if with_reset_mask:
        obs["reset_mask"] = torch.tensor([True, False, False, True])
    output = EnvOutput(obs=obs, final_obs=obs)
    policy_input = _run_env_scenario(
        probe_pool, OmegaConf.create({}), lambda w: w._build_policy_input(output)
    )
    restored = []
    for shard in policy_input.split([2, 2]):
        skeleton, tensors = pack_dataclass_tensors(shard)
        restored.append(unpack_dataclass_tensors(skeleton, tensors))
    merged = PolicyInput.merge(
        MultiStepRolloutWorker._decompress_policy_inputs(restored)
    )

    for prepared in (
        output.to_dict()["obs"],
        output.to_dict()["final_obs"],
        merged.obs,
    ):
        for key in ("policy_inputs", "reset_mask"):
            assert (key in prepared) == (key in obs)
            if key in obs:
                torch.testing.assert_close(prepared[key], obs[key])


def test_removed_duplicate_types_are_not_schema_api():
    import rlinf.data.schema as schema

    for name in (
        "ChunkStepResult",
        "DummyPolicyInput",
        "EmbodiedRolloutResult",
        "EnvResult",
        "PolicyCompletion",
    ):
        assert not hasattr(schema, name)


def test_env_part_completion_reuses_the_environment_payload():
    key = TrajectoryKey(0, 0, 0, 0, 0)
    transition = EnvTransition(rewards=torch.ones(2, 1))
    part = EnvPart(
        sources=[TrajectorySource(key, 2)],
        transition=transition,
        next_obs={"states": torch.zeros(2, 3)},
        requires_inference=True,
    )

    completed = part.complete(
        next_obs=part.next_obs,
        next_rlt_obs={"states": torch.ones(2, 3)},
        final_prev_values=torch.tensor([[2.0], [3.0]]),
    )

    assert completed.transition is transition
    assert not completed.requires_inference
    assert torch.equal(completed.bootstrap_values, torch.tensor([[2.0], [3.0]]))
    assert torch.equal(completed.final_prev_values, completed.bootstrap_values)


def test_transport_results_store_contiguous_cpu_tensors():
    non_contiguous = torch.arange(12).reshape(3, 4).T

    env_transition = EnvTransition(rewards=non_contiguous)
    policy_output = PolicyOutput(
        forward_inputs={"states": non_contiguous},
    )

    assert env_transition.rewards.device.type == "cpu"
    assert env_transition.rewards.is_contiguous()
    assert not hasattr(policy_output, "actions")
    assert policy_output.forward_inputs["states"].device.type == "cpu"
    assert policy_output.forward_inputs["states"].is_contiguous()


def test_policy_output_detaches_nested_model_tensors_for_transport():
    source = torch.arange(12.0, requires_grad=True)
    model_output = (source * 2).reshape(3, 4).T
    policy_output = PolicyOutput(
        forward_inputs={
            "nested": {
                "states": model_output,
                "features": [model_output[:, :2]],
            }
        },
        prev_logprobs=model_output,
        prev_values=model_output[:, :1],
        versions=model_output,
    )
    part = PolicyPart(
        sources=[TrajectorySource(TrajectoryKey(0, 0, 0, 0, 0), 4)],
        obs={},
        output=policy_output,
    )

    _, tensors = pack_dataclass_tensors(part)
    assert tensors
    assert all(tensor.device.type == "cpu" for tensor in tensors)
    assert all(tensor.is_contiguous() for tensor in tensors)
    assert all(not tensor.requires_grad for tensor in tensors)
    assert all(tensor.grad_fn is None for tensor in tensors)


def test_nested_dataclass_transport_separates_tensors_from_skeleton():
    key = TrajectoryKey(0, 0, 0, 0, 0)
    shared = torch.arange(4).reshape(2, 2)
    event = PolicyPart(
        sources=[TrajectorySource(key, 2)],
        obs={"states": shared, "task_descriptions": ["a", "b"]},
        output=PolicyOutput(
            forward_inputs={"nested": {"states": shared}},
            prev_values=torch.ones(2, 1),
        ),
    )

    skeleton, tensors = pack_dataclass_tensors(event)
    restored = unpack_dataclass_tensors(skeleton, tensors)

    assert isinstance(skeleton.obs["states"], TensorPlaceholder)
    assert isinstance(
        skeleton.output.forward_inputs["nested"]["states"],
        TensorPlaceholder,
    )
    assert len(tensors) == 2
    assert restored.obs["states"] is restored.output.forward_inputs["nested"]["states"]
    assert torch.equal(restored.output.prev_values, torch.ones(2, 1))


def test_policy_input_split_merge_preserves_sources_and_nested_payloads():
    keys = [TrajectoryKey(0, 0, rank, 0, 2) for rank in range(2)]
    policy_input = PolicyInput(
        obs={
            "states": torch.arange(12).reshape(4, 3),
            "labels": np.arange(4),
        },
        rlt_switch_flags=torch.tensor([False, True, False, True]),
        sources=[TrajectorySource(key, 2) for key in keys],
    )

    shards = policy_input.split([1, 3])
    merged = PolicyInput.merge(shards)

    assert shards[0].sources == [TrajectorySource(keys[0], 1)]
    assert shards[1].sources == [
        TrajectorySource(keys[0], 1, offset=1),
        TrajectorySource(keys[1], 2),
    ]
    assert merged.sources == policy_input.sources
    assert torch.equal(merged.obs["states"], policy_input.obs["states"])
    assert np.array_equal(merged.obs["labels"], policy_input.obs["labels"])
    assert torch.equal(merged.rlt_switch_flags, policy_input.rlt_switch_flags)


def test_external_policy_input_split_merge_preserves_actions():
    key = TrajectoryKey(0, 0, 0, 0, 1)
    policy_input = PolicyInput(
        obs={"states": torch.arange(12).reshape(4, 3)},
        external_actions=torch.arange(24).reshape(4, 2, 3),
        sources=[TrajectorySource(key, 4)],
    )

    shards = policy_input.split([1, 3])
    merged = PolicyInput.merge(shards)

    assert all(not shard.requires_inference for shard in shards)
    assert not merged.requires_inference
    assert torch.equal(merged.external_actions, policy_input.external_actions)
    assert merged.sources == policy_input.sources


def test_online_lerobot_payload_survives_source_routing():
    episode_data = {
        "chunk_actions": torch.arange(12).reshape(3, 2, 2),
        "initial_observation": {"images": torch.arange(6).reshape(3, 2)},
        "obs_list": [
            {"images": torch.arange(6).reshape(3, 2)},
            {"images": torch.arange(6, 12).reshape(3, 2)},
        ],
        "terminations": torch.tensor([False, True, False]),
        "truncations": torch.tensor([False, False, True]),
        "infos_list": [
            {"score": np.arange(3)},
            {"score": np.arange(3, 6)},
        ],
    }
    split_data = split_episode_data(episode_data, [1, 2])
    merged_data = merge_episode_data(split_data)

    assert merged_data is not None
    assert torch.equal(merged_data["chunk_actions"], episode_data["chunk_actions"])
    assert torch.equal(
        merged_data["initial_observation"]["images"],
        episode_data["initial_observation"]["images"],
    )
    assert torch.equal(
        merged_data["obs_list"][1]["images"],
        episode_data["obs_list"][1]["images"],
    )
    assert np.array_equal(
        merged_data["infos_list"][0]["score"],
        episode_data["infos_list"][0]["score"],
    )


def test_env_part_split_merge_preserves_offsets():
    current_key = TrajectoryKey(1, 2, 3, 0, 4)
    previous_key = TrajectoryKey(1, 2, 3, 0, 3)
    policy_input = PolicyInput(
        obs={"states": torch.arange(12).reshape(4, 3)},
        sources=[TrajectorySource(current_key, 4)],
        env_parts=[
            EnvPart(
                sources=[TrajectorySource(previous_key, 4)],
                transition=EnvTransition(rewards=torch.arange(4).reshape(4, 1)),
                next_obs={"states": torch.arange(12).reshape(4, 3)},
                requires_inference=False,
                initial_transition=EnvTransition(
                    dones=torch.zeros(4, 1, dtype=torch.bool)
                ),
            )
        ],
    )

    shards = policy_input.split([1, 3])
    merged = PolicyInput.merge(shards)

    assert shards[1].sources == [TrajectorySource(current_key, 3, offset=1)]
    assert shards[1].env_parts[0].sources == [
        TrajectorySource(previous_key, 3, offset=1)
    ]
    assert merged.request_sizes == [1, 3]
    assert torch.equal(
        shards[1].env_parts[0].initial_transition.dones,
        torch.zeros(3, 1, dtype=torch.bool),
    )
    assert torch.equal(
        merged.env_parts[1].next_obs["states"],
        torch.arange(12).reshape(4, 3)[1:],
    )


def test_scalar_batch_leaves_survive_a_split_merge_round_trip():
    """Scalars broadcast by a split must collapse back to the original value.

    Source fragments carry scalar info flags (e.g. ``record_reset``) unchanged,
    so reassembling them must not turn one flag into a list of per-shard copies.
    """
    for value in (True, 3, 1.5, "reset"):
        shards = split_batch_value(value, [2, 2])
        assert shards == [value, value]
        assert merge_batch_values(shards) == value

    nested = {"flag": True, "name": "abc", "states": torch.arange(4).reshape(4, 1)}
    shards = split_batch_value(nested, [3, 1])
    merged = merge_batch_values(shards)
    assert merged["flag"] is True
    assert merged["name"] == "abc"
    assert torch.equal(merged["states"], nested["states"])


def test_merging_conflicting_scalar_batch_values_is_rejected():
    with pytest.raises(ValueError, match="conflicting scalar"):
        merge_batch_values([True, False])


def test_episode_data_round_trip_keeps_scalar_info_flags_intact():
    episode_data = {
        "chunk_actions": torch.arange(8, dtype=torch.float32).reshape(4, 2),
        "initial_observation": {"states": torch.arange(4).reshape(4, 1)},
        "obs_list": [{"states": torch.arange(4).reshape(4, 1)}],
        "terminations": torch.zeros(4, 1, dtype=torch.bool),
        "truncations": torch.zeros(4, 1, dtype=torch.bool),
        "infos_list": [{"record_reset": True, "segment_advance": False}],
    }

    merged = merge_episode_data(split_episode_data(episode_data, [3, 1]))

    assert merged["infos_list"][0]["record_reset"] is True
    assert merged["infos_list"][0]["segment_advance"] is False
    assert torch.equal(merged["chunk_actions"], episode_data["chunk_actions"])


def test_policy_part_owns_routed_fragment_split_and_merge():
    key = TrajectoryKey(1, 0, 0, 0, 2)
    actions = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    part = PolicyPart(
        sources=[TrajectorySource(key, 1), TrajectorySource(key, 3, offset=1)],
        obs={"states": torch.arange(12).reshape(4, 3)},
        output=PolicyOutput(
            forward_inputs={"action": actions},
            prev_values=torch.arange(4).reshape(4, 1),
        ),
    )

    fragments = part.split()
    merged = PolicyPart.merge(fragments)

    assert len(fragments) == 2
    assert fragments[1].sources == [TrajectorySource(key, 3, offset=1)]
    assert torch.equal(fragments[0].output.forward_inputs["action"], actions[:1])
    assert torch.equal(merged.obs["states"], part.obs["states"])


def test_trajectory_step_owns_intervention_and_transition_conversion():
    key = TrajectoryKey(1, 0, 0, 0, 2)
    model_actions = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    policy = PolicyPart(
        sources=[TrajectorySource(key, 1)],
        obs={"states": torch.zeros(1, 2), "task_descriptions": ["pick"]},
        output=PolicyOutput(
            forward_inputs={"action": model_actions, "model_action": model_actions},
            prev_values=torch.ones(1, 1),
        ),
    )
    env = EnvPart(
        sources=[TrajectorySource(key, 1)],
        transition=EnvTransition(
            rewards=torch.ones(1, 1),
            intervene_actions=torch.tensor([[9.0, 8.0, 7.0, 6.0]]),
            intervene_flags=torch.tensor([[False, True]]),
        ),
        next_obs={"states": torch.ones(1, 2), "task_descriptions": ["pick"]},
        next_rlt_obs=None,
        bootstrap_values=None,
        final_prev_values=torch.full((1, 1), 5.0),
        initial_transition=EnvTransition(dones=torch.zeros(1, 1, dtype=torch.bool)),
    )

    step = TrajectoryStep.from_parts(
        policy,
        env,
        rewards=env.transition.rewards,
        collect_prev_infos=True,
        collect_transitions=True,
        enable_prefix=False,
        include_final_value=True,
    )

    assert torch.equal(step.actions, torch.tensor([[1.0, 2.0, 7.0, 6.0]]))
    assert torch.equal(step.forward_inputs["action"], step.actions)
    assert "model_action" not in step.forward_inputs
    assert "task_descriptions" not in step.curr_obs
    assert "task_descriptions" not in step.next_obs
    assert torch.equal(step.final_prev_values, torch.full((1, 1), 5.0))


@pytest.mark.parametrize("collect_prev_infos", [False, True])
def test_trajectory_step_preserves_gate_features_with_valid_action_mask(
    collect_prev_infos,
):
    sources = [TrajectorySource(TrajectoryKey(0, 0, 0, 0, 0), 2)]
    actions = torch.ones(2, 3, 4)
    logprobs = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    valid_action_mask = torch.tensor([[True, False, False], [True, True, False]])
    phase_features = torch.ones(2, 1, 6)
    policy = PolicyPart(
        sources=sources,
        obs={"states": torch.zeros(2, 4)},
        output=PolicyOutput(forward_inputs={"action": actions}, prev_logprobs=logprobs),
    )
    env = EnvPart(
        sources=sources,
        transition=EnvTransition(
            rewards=torch.ones(2, 3),
            valid_action_mask=valid_action_mask,
            trajectory_infos={"rlt_gate_phase_features": phase_features},
        ),
    )

    step = TrajectoryStep.from_parts(
        policy,
        env,
        rewards=env.transition.rewards,
        collect_prev_infos=collect_prev_infos,
        collect_transitions=False,
        enable_prefix=False,
        include_final_value=False,
    )

    torch.testing.assert_close(step.forward_inputs["action"], actions)
    torch.testing.assert_close(
        step.trajectory_infos["rlt_gate_phase_features"], phase_features
    )
    assert "rlt_gate_phase_features" not in step.forward_inputs
    assert "valid_action_mask" not in step.forward_inputs
    torch.testing.assert_close(step.valid_action_mask, valid_action_mask)
    trajectory = Trajectory.from_steps([step])
    torch.testing.assert_close(
        trajectory.split([1, 1])[1].trajectory_infos["rlt_gate_phase_features"],
        phase_features[None, 1:2],
    )
    torch.testing.assert_close(
        trajectory.split([1, 1])[1].valid_action_mask,
        valid_action_mask[None, 1:2],
    )
    if collect_prev_infos:
        torch.testing.assert_close(step.prev_logprobs, logprobs)
    else:
        assert step.prev_logprobs is None
    torch.testing.assert_close(policy.output.prev_logprobs, logprobs)


def test_trajectory_owns_step_materialization_splitting_and_batching():
    steps = [
        TrajectoryStep(
            actions=torch.tensor([[1.0], [2.0]]),
            rewards=torch.ones(2, 1),
            dones=torch.zeros(2, 1, dtype=torch.bool),
            initial_dones=torch.zeros(2, 1, dtype=torch.bool),
            forward_inputs={"action": torch.tensor([[1.0], [2.0]])},
            versions=torch.ones(2, 1),
        ),
        TrajectoryStep(
            actions=torch.tensor([[3.0], [4.0]]),
            rewards=torch.ones(2, 1),
            dones=torch.ones(2, 1, dtype=torch.bool),
            final_prev_values=torch.zeros(2, 1),
            forward_inputs={"action": torch.tensor([[3.0], [4.0]])},
            versions=torch.ones(2, 1),
        ),
    ]

    trajectory = Trajectory.from_steps(steps, max_episode_length=8)
    shards = trajectory.split(2)
    batch = Trajectory.to_batch(shards)

    assert trajectory.actions.shape == (2, 2, 1)
    assert trajectory.dones.shape == (3, 2, 1)
    assert [shard.actions.shape for shard in shards] == [(2, 1, 1)] * 2
    assert torch.equal(batch["actions"], trajectory.actions)
    assert torch.equal(batch["forward_inputs"]["action"], trajectory.actions)


def test_policy_input_methods_replace_legacy_routing_helpers():
    policy_input = PolicyInput(
        obs={"states": torch.arange(8).reshape(4, 2)},
        sources=[TrajectorySource(TrajectoryKey(1, 0, 0, 0, 0), 4)],
    )

    shards = policy_input.split([1, 3])
    merged = PolicyInput.merge(shards)

    assert torch.equal(merged.obs["states"], policy_input.obs["states"])


def test_accumulators_are_not_public_schema_api():
    import rlinf.data.schema as schema

    assert not hasattr(schema, "TrajectoryAccumulator")
    assert not hasattr(schema, "EmbodiedTrajectoryBuilder")
    assert not hasattr(schema, "EmbodiedLerobotTrajectoryBuilder")


def _config(**overrides):
    cfg = OmegaConf.create(
        {
            "env": {
                "train": {
                    "auto_reset": True,
                    "ignore_terminations": False,
                    "max_episode_steps": 4,
                    "max_steps_per_rollout_epoch": 1,
                    "rollout_epoch": 1,
                    "total_num_envs": 1,
                }
            },
            "rollout": {
                "collect_prev_infos": True,
                "collect_transitions": False,
                "pipeline_stage_num": 1,
            },
            "actor": {
                "micro_batch_size": 1,
                "seed": 1,
                "model": {"action_dim": 1, "num_action_chunks": 1},
            },
            "algorithm": {
                "adv_type": "gae",
                "dagger": {"online_lerobot": {"enabled": False}},
                "gae_lambda": 1.0,
                "gamma": 0.5,
                "group_size": 1,
                "loss_type": "actor_critic",
                "normalize_advantages": False,
                "reward_type": "chunk_level",
                "shuffle_rollout": False,
            },
            "reward": {"env_reward_weight": 1.0, "reward_weight": 1.0},
            "runner": {
                "enable_decoupled_mode": False,
                "task_type": "embodied",
                "use_training_pipeline": False,
            },
        }
    )
    return OmegaConf.merge(cfg, overrides)


def _source(key: TrajectoryKey, size: int = 1, offset: int = 0):
    return TrajectorySource(key, size, offset)


def _policy(
    key: TrajectoryKey,
    value: float = 1.0,
    *,
    external: bool = False,
    **source_kwargs,
):
    value_tensor = torch.tensor([[value]])
    kwargs = (
        {"external_actions": value_tensor.unsqueeze(1)}
        if external
        else {
            "output": PolicyOutput(
                forward_inputs={"action": value_tensor},
                prev_logprobs=torch.zeros(1, 1),
                prev_values=torch.zeros(1, 1),
                versions=torch.full((1, 1), 7.0),
            )
        }
    )
    return PolicyPart(
        sources=[_source(key, **source_kwargs)],
        obs={"states": value_tensor},
        **kwargs,
    )


def _env_part(
    key: TrajectoryKey,
    *,
    episode_data=None,
    initial_transition=None,
    value: float = 2.0,
    **source_kwargs,
):
    value_tensor = torch.tensor([[value]])
    return EnvPart(
        sources=[_source(key, **source_kwargs)],
        transition=EnvTransition(
            rewards=torch.ones(1, 1),
            dones=torch.ones(1, 1, dtype=torch.bool),
            truncations=torch.ones(1, 1, dtype=torch.bool),
            terminations=torch.zeros(1, 1, dtype=torch.bool),
            episode_data=episode_data,
        ),
        next_obs={"states": value_tensor},
        next_rlt_obs={"states": value_tensor},
        bootstrap_values=torch.tensor([[4.0]]),
        final_prev_values=torch.tensor([[5.0]]),
        initial_transition=initial_transition,
    )


def _episode_data():
    return {
        "chunk_actions": torch.zeros(1, 1, 1),
        "initial_observation": {"states": torch.zeros(1, 1)},
        "obs_list": [{"states": torch.zeros(1, 1)}],
        "terminations": torch.zeros(1, 1, dtype=torch.bool),
        "truncations": torch.zeros(1, 1, dtype=torch.bool),
        "infos_list": [{}],
    }


def _make(cfg=None, *, env_world_size=1, actor_world_size=1):
    """Build the public collector with a deterministic cluster geometry."""
    cfg = cfg if cfg is not None else _config()
    geometry = RolloutGeometry(
        layout=EnvLayout(cfg.env.train, env_world_size, "env.train"),
        stage_num=cfg.rollout.pipeline_stage_num,
        num_action_chunks=cfg.actor.model.num_action_chunks,
        actor_world_size=actor_world_size,
    )
    collector = TrajectoryCollector()
    with patch.object(RolloutGeometry, "from_cfg", return_value=geometry):
        collector.setup(ChannelContext(name="Actor", cfg=cfg))
    return collector


def _collect(collector, *parts):
    outputs = []
    for part in parts:
        outputs.extend(collector.collect(part, DEFAULT_KEY))
    return outputs


def test_policy_part_requires_exactly_one_policy_payload():
    key = TrajectoryKey(0, 0, 0, 0, 0)
    common = {"sources": [_source(key)], "obs": {"states": torch.zeros(1, 1)}}

    with pytest.raises(ValueError, match="exactly one"):
        PolicyPart(**common)
    with pytest.raises(ValueError, match="exactly one"):
        PolicyPart(
            **common,
            output=PolicyOutput(forward_inputs={}),
            external_actions=torch.zeros(1, 1),
        )


def test_setup_requires_the_run_config():
    with pytest.raises(ValueError, match="needs the run config"):
        TrajectoryCollector().setup(ChannelContext(name="Actor", cfg=None))


@pytest.mark.parametrize(
    ("overrides", "mode", "dispatcher"),
    [
        ({}, TrajectoryMode.ROLLOUT, "least_loaded"),
        (
            {"runner": {"enable_decoupled_mode": False}},
            TrajectoryMode.ROLLOUT,
            "least_loaded",
        ),
        (
            {"runner": {"enable_decoupled_mode": True}},
            TrajectoryMode.ROLLOUT,
            "least_loaded",
        ),
        (
            {"runner": {"use_training_pipeline": True}},
            TrajectoryMode.PIPELINE,
            None,
        ),
        (
            {"algorithm": {"dagger": {"online_lerobot": {"enabled": True}}}},
            TrajectoryMode.LEROBOT,
            "least_loaded",
        ),
    ],
    ids=["sync", "async", "decoupled", "pipeline", "lerobot"],
)
def test_plan_is_the_single_mode_and_dispatcher_source(overrides, mode, dispatcher):
    cfg = _config(**overrides)

    assert TrajectoryPlan.mode_from_cfg(cfg) is mode
    assert select_trajectory_collector(cfg) is TrajectoryCollector
    assert select_trajectory_dispatcher(cfg) == dispatcher


@pytest.mark.parametrize(
    "overrides",
    [
        {
            "runner": {
                "enable_decoupled_mode": True,
                "use_training_pipeline": True,
            }
        },
        {
            "runner": {"use_training_pipeline": True},
            "algorithm": {"dagger": {"online_lerobot": {"enabled": True}}},
        },
        {
            "runner": {"use_training_pipeline": True},
            "algorithm": {"adv_type": "opd"},
        },
    ],
    ids=["pipeline-decoupled", "pipeline-lerobot", "pipeline-opd"],
)
def test_plan_rejects_unsupported_mode_combinations(overrides):
    with pytest.raises(ValueError, match="does not support"):
        TrajectoryPlan.mode_from_cfg(_config(**overrides))


@pytest.mark.parametrize(
    ("decoupled", "part_order"),
    [
        (False, ("policy", "env")),
        (False, ("env", "policy")),
        (True, ("policy", "env")),
        (True, ("env", "policy")),
    ],
    ids=[
        "sync-policy-first",
        "sync-env-first",
        "decoupled-policy-first",
        "decoupled-env-first",
    ],
)
def test_rollout_output_matches_main_fields_for_sync_and_decoupled(
    decoupled, part_order
):
    """Assert the fields built by main's EnvWorker remain byte-for-byte equal."""
    cfg = _config(runner={"enable_decoupled_mode": decoupled})
    collector = _make(cfg)
    key = TrajectoryKey(3, 0, 0, 0, 0)
    initial = EnvTransition(
        dones=torch.zeros(1, 1, dtype=torch.bool),
        truncations=torch.zeros(1, 1, dtype=torch.bool),
        terminations=torch.zeros(1, 1, dtype=torch.bool),
    )
    parts = {
        "policy": _policy(key),
        "env": _env_part(key, initial_transition=initial),
    }

    [(_, trajectory)] = _collect(collector, *(parts[name] for name in part_order))

    # These are the exact values main appends in EnvWorker._run_interact_once:
    # one initial boundary, one policy step, and gamma * terminal bootstrap.
    assert torch.equal(trajectory.actions, torch.tensor([[[1.0]]]))
    assert torch.equal(trajectory.prev_logprobs, torch.tensor([[[0.0]]]))
    assert torch.equal(trajectory.prev_values, torch.tensor([[[0.0]], [[5.0]]]))
    assert torch.equal(trajectory.rewards, torch.tensor([[[3.0]]]))
    assert torch.equal(trajectory.dones, torch.tensor([[[False]], [[True]]]))
    assert torch.equal(trajectory.truncations, torch.tensor([[[False]], [[True]]]))
    assert torch.equal(trajectory.terminations, torch.tensor([[[False]], [[False]]]))
    assert torch.equal(trajectory.versions, torch.tensor([[[7.0]]]))
    assert torch.equal(trajectory.forward_inputs["action"], torch.tensor([[[1.0]]]))


@pytest.mark.parametrize("decoupled", [False, True], ids=["async", "decoupled"])
def test_rollout_sources_flush_independently_like_main_env_workers(decoupled):
    """A slow env source must not add a global barrier outside pipeline mode."""
    cfg = _config(
        env={"train": {"total_num_envs": 2}},
        runner={"enable_decoupled_mode": decoupled},
    )
    collector = _make(cfg, env_world_size=2)
    initial = EnvTransition(
        dones=torch.zeros(1, 1, dtype=torch.bool),
        truncations=torch.zeros(1, 1, dtype=torch.bool),
        terminations=torch.zeros(1, 1, dtype=torch.bool),
    )

    first_key = TrajectoryKey(4, 0, 0, 0, 0)
    first_outputs = _collect(
        collector,
        _policy(first_key),
        _env_part(first_key, initial_transition=initial),
    )
    assert len(first_outputs) == 1

    second_key = TrajectoryKey(4, 0, 1, 0, 0)
    second_outputs = _collect(
        collector,
        _env_part(second_key, initial_transition=initial),
        _policy(second_key),
    )
    assert len(second_outputs) == 1


def test_collector_joins_out_of_order_routed_fragments_and_initial_state():
    collector = _make()
    collector._joiner._source_batch_size = 2
    key = TrajectoryKey(0, 0, 0, 0, 0)
    initial = EnvTransition(dones=torch.zeros(2, 1, dtype=torch.bool))
    policy_tail = _policy(key, 11.0, size=1, offset=1)
    policy_head = _policy(key, 10.0, size=1, offset=0)
    env = EnvPart(
        sources=[_source(key, size=2)],
        transition=EnvTransition(
            rewards=torch.ones(2, 1),
            dones=torch.ones(2, 1, dtype=torch.bool),
            truncations=torch.zeros(2, 1, dtype=torch.bool),
        ),
        next_obs={"states": torch.tensor([[20], [21]])},
        next_rlt_obs=None,
        bootstrap_values=None,
        final_prev_values=None,
        initial_transition=initial,
    )

    assert _collect(collector, policy_tail, policy_head) == []
    [(_, trajectory)] = _collect(collector, env)

    assert torch.equal(trajectory.actions, torch.tensor([[[10.0], [11.0]]]))
    assert torch.equal(trajectory.dones[0], initial.dones)


def test_collector_rejects_initial_state_after_chunk_zero():
    collector = _make()
    key = TrajectoryKey(0, 0, 0, 0, 1)

    _collect(collector, _policy(key))
    with pytest.raises(ValueError, match="Only chunk zero"):
        _collect(collector, _env_part(key, initial_transition=EnvTransition()))


def test_collector_requires_initial_state_for_chunk_zero():
    collector = _make()
    key = TrajectoryKey(0, 0, 0, 0, 0)

    _collect(collector, _policy(key))
    with pytest.raises(ValueError, match="missing its initial state"):
        _collect(collector, _env_part(key))


def test_collector_keeps_joined_parts_when_output_materialization_fails():
    collector = _make()
    key = TrajectoryKey(0, 0, 0, 0, 0)
    policy = _policy(key)
    env = _env_part(key, initial_transition=EnvTransition())
    original_emit = collector._output.emit
    collector._output.emit = Mock(side_effect=RuntimeError("invalid output"))

    _collect(collector, policy)
    with pytest.raises(RuntimeError, match="invalid output"):
        _collect(collector, env)

    collector._output.emit = original_emit
    assert len(_collect(collector, policy)) == 1


def test_rollout_collector_rejects_duplicate_completed_key():
    cfg = _config(env={"train": {"rollout_epoch": 2}})
    collector = _make(cfg)
    key = TrajectoryKey(3, 0, 0, 0, 0)

    assert (
        _collect(
            collector,
            _policy(key),
            _env_part(key, initial_transition=EnvTransition()),
        )
        == []
    )
    with pytest.raises(ValueError, match="duplicate trajectory event"):
        _collect(
            collector,
            _policy(key),
            _env_part(key, initial_transition=EnvTransition()),
        )


def test_rollout_materializes_each_epoch_boundary_and_final_value_in_order():
    collector = _make(_config(env={"train": {"rollout_epoch": 2}}))
    initial = EnvTransition(
        dones=torch.zeros(1, 1, dtype=torch.bool),
        truncations=torch.zeros(1, 1, dtype=torch.bool),
        terminations=torch.zeros(1, 1, dtype=torch.bool),
    )
    first_key = TrajectoryKey(3, 0, 0, 0, 0)
    second_key = TrajectoryKey(3, 1, 0, 0, 0)

    assert (
        _collect(
            collector,
            _policy(first_key),
            _env_part(first_key, initial_transition=initial),
        )
        == []
    )
    [(_, trajectory)] = _collect(
        collector,
        _env_part(second_key, initial_transition=initial),
        _policy(second_key),
    )

    assert torch.equal(
        trajectory.dones,
        torch.tensor([[[False]], [[True]], [[False]], [[True]]]),
    )
    assert torch.equal(
        trajectory.prev_values,
        torch.tensor([[[0.0]], [[5.0]], [[0.0]], [[5.0]]]),
    )


def test_rollout_omits_policy_statistics_when_collection_is_disabled():
    collector = _make(_config(rollout={"collect_prev_infos": False}))
    key = TrajectoryKey(3, 0, 0, 0, 0)

    [(_, trajectory)] = _collect(
        collector,
        _policy(key),
        _env_part(key, initial_transition=EnvTransition()),
    )

    assert trajectory.prev_logprobs is None
    assert trajectory.prev_values is None


def test_history_reward_assignment_matches_main_across_chunks():
    cfg = _config(
        env={
            "train": {
                "auto_reset": False,
                "max_steps_per_rollout_epoch": 2,
            }
        },
        reward={
            "env_reward_weight": 1.0,
            "history_reward_assign": True,
            "reward_mode": "history_buffer",
            "reward_weight": 2.0,
        },
    )
    collector = _make(cfg)
    initial = EnvTransition(
        dones=torch.zeros(1, 1, dtype=torch.bool),
        truncations=torch.zeros(1, 1, dtype=torch.bool),
        terminations=torch.zeros(1, 1, dtype=torch.bool),
    )
    first_key = TrajectoryKey(3, 0, 0, 0, 0)
    second_key = TrajectoryKey(3, 0, 0, 0, 1)
    first_env = _env_part(first_key, initial_transition=initial)
    first_env.transition.dones = torch.zeros(1, 1, dtype=torch.bool)
    first_env.transition.truncations = torch.zeros(1, 1, dtype=torch.bool)
    second_env = _env_part(second_key)
    second_env.transition.reward_model_output = torch.tensor([[3.0]])
    second_env.transition.reward_assign_lengths = [2]

    assert _collect(collector, _policy(first_key), first_env) == []
    [(_, trajectory)] = _collect(
        collector,
        second_env,
        _policy(second_key),
    )

    # Current reward: 1 + 2 * 3. History assignment adds 2 * 3 to step 0.
    assert torch.equal(trajectory.rewards, torch.tensor([[[7.0]], [[7.0]]]))


@pytest.mark.parametrize(
    ("loss_type", "algorithm_name"),
    [
        ("rlt_ac", "ac"),
        ("rlt_td3", "td3"),
        ("prefix_off_policy", "ac"),
        ("prefix_off_policy", "td3"),
        ("prefix_off_policy", "expo_ft"),
    ],
)
def test_rlt_and_prefix_outputs_preserve_transitions_and_interventions(
    loss_type, algorithm_name
):
    collector = _make(
        _config(algorithm={"loss_type": loss_type, "name": algorithm_name})
    )
    key = TrajectoryKey(3, 0, 0, 0, 0)
    current_ref_chunk = torch.tensor([[1.0, 2.0]])
    intervened_chunk = torch.tensor([[9.0, 8.0]])
    policy = PolicyPart(
        sources=[_source(key)],
        obs={"states": torch.zeros(1, 1)},
        output=PolicyOutput(
            forward_inputs={
                "action": current_ref_chunk,
                "z_rl": torch.tensor([[3.0, 4.0]]),
                "proprio": torch.tensor([[5.0, 6.0, 7.0]]),
                "ref_chunk": current_ref_chunk,
            },
            prev_logprobs=torch.zeros(1, 1),
            prev_values=torch.zeros(1, 1),
        ),
    )
    env = EnvPart(
        sources=[_source(key)],
        transition=EnvTransition(
            rewards=torch.ones(1, 1),
            dones=torch.zeros(1, 1, dtype=torch.bool),
            truncations=torch.zeros(1, 1, dtype=torch.bool),
            intervene_actions=intervened_chunk,
            intervene_flags=torch.ones(1, 1, dtype=torch.bool),
        ),
        next_obs={"states": torch.ones(1, 1)},
        next_rlt_obs={
            "z_rl": torch.tensor([[13.0, 14.0]]),
            "proprio": torch.tensor([[15.0, 16.0, 17.0]]),
            "ref_chunk": torch.tensor([[11.0, 12.0]]),
        },
        bootstrap_values=None,
        final_prev_values=None,
        initial_transition=EnvTransition(),
    )

    if algorithm_name == "expo_ft":
        current_candidates = torch.arange(6, dtype=torch.float32).reshape(1, 3, 1, 2)
        next_candidates = current_candidates + 20
        policy.output.forward_inputs["candidates"] = current_candidates
        env.next_rlt_obs["candidates"] = next_candidates

    [(_, trajectory)] = _collect(collector, env, policy)

    keys = {"z_rl", "proprio", "ref_chunk"}
    if algorithm_name == "expo_ft":
        keys.add("candidates")
        torch.testing.assert_close(
            trajectory.curr_obs["candidates"][0], current_candidates
        )
        torch.testing.assert_close(
            trajectory.next_obs["candidates"][0], next_candidates
        )
    assert set(trajectory.curr_obs) == keys
    assert set(trajectory.next_obs) == keys
    assert torch.equal(trajectory.curr_obs["ref_chunk"][0], intervened_chunk)
    assert torch.equal(
        trajectory.next_obs["ref_chunk"][0], torch.tensor([[11.0, 12.0]])
    )


def test_each_source_follows_the_spec_of_the_env_it_hosts():
    def env(**fields):
        return {
            "env_type": "maniskill",
            "total_num_envs": 1,
            "rollout_epoch": 1,
            "auto_reset": False,
            "ignore_terminations": True,
            "max_episode_steps": 4,
            "max_steps_per_rollout_epoch": 1,
            **fields,
        }

    cfg = _config()
    cfg.env.train = OmegaConf.create(
        {
            "total_num_envs": 2,
            "envs": {
                "short": env(),
                "long": env(max_steps_per_rollout_epoch=2),
            },
        }
    )
    cfg.algorithm.envs = {"long": {"reward_scale": 2.0}}
    collector = _make(cfg, env_world_size=2)
    initial = EnvTransition(
        dones=torch.zeros(1, 1, dtype=torch.bool),
        truncations=torch.zeros(1, 1, dtype=torch.bool),
        terminations=torch.zeros(1, 1, dtype=torch.bool),
    )

    short_key = TrajectoryKey(0, 0, 0, 0, 0)
    [(_, short)] = _collect(
        collector, _env_part(short_key, initial_transition=initial), _policy(short_key)
    )
    long_first, long_last = TrajectoryKey(0, 0, 1, 0, 0), TrajectoryKey(0, 0, 1, 0, 1)
    assert (
        _collect(
            collector,
            _env_part(long_first, initial_transition=initial),
            _policy(long_first),
        )
        == []
    )
    [(_, long)] = _collect(collector, _env_part(long_last), _policy(long_last))

    assert (short.env_name, long.env_name) == ("short", "long")
    assert (short.rewards.shape[0], long.rewards.shape[0]) == (1, 2)
    assert short.rewards.unique().tolist() == [1.0]
    assert long.rewards.unique().tolist() == [2.0]


def test_every_actor_gets_an_even_share_of_each_env():
    cfg = _config()
    env = {
        "env_type": "maniskill",
        "rollout_epoch": 1,
        "auto_reset": False,
        "ignore_terminations": True,
        "max_episode_steps": 1,
        "max_steps_per_rollout_epoch": 1,
    }
    cfg.env.train = OmegaConf.create(
        {
            "envs": {
                "libero": {**env, "total_num_envs": 6},
                "maniskill": {**env, "total_num_envs": 2},
            }
        }
    )
    geometry = RolloutGeometry(
        layout=EnvLayout(cfg.env.train, 4, "env.train"),
        stage_num=1,
        num_action_chunks=1,
        actor_world_size=2,
    )

    # Three LIBERO sources deal 6 shards and one ManiSkill source deals 2.
    assert (geometry.shards_per_source(0), geometry.shards_per_source(3)) == (2, 2)
    assert geometry.shards_per_actor() == 4


def test_pipeline_output_contains_main_actor_training_fields():
    collector = _make(
        _config(runner={"use_training_pipeline": True}),
        actor_world_size=1,
    )
    key = TrajectoryKey(2, 0, 0, 0, 0)
    initial = EnvTransition(
        dones=torch.zeros(1, 1, dtype=torch.bool),
        truncations=torch.zeros(1, 1, dtype=torch.bool),
        terminations=torch.zeros(1, 1, dtype=torch.bool),
    )

    [(queue_key, batch)] = _collect(
        collector,
        _policy(key),
        _env_part(key, initial_transition=initial),
    )

    assert queue_key == "0_0_pipeline_actor"
    assert {
        "actions",
        "advantages",
        "dones",
        "prev_logprobs",
        "prev_values",
        "returns",
        "rewards",
    } <= batch.keys()
    assert batch["actions"].shape[0] == 1
    assert batch["advantages"].shape == batch["returns"].shape


def test_pipeline_waits_for_all_sources_and_routes_each_actor_like_main():
    cfg = _config(
        env={"train": {"total_num_envs": 2}},
        runner={"use_training_pipeline": True},
    )
    collector = _make(cfg, env_world_size=2, actor_world_size=2)
    initial = EnvTransition(
        dones=torch.zeros(1, 1, dtype=torch.bool),
        truncations=torch.zeros(1, 1, dtype=torch.bool),
        terminations=torch.zeros(1, 1, dtype=torch.bool),
    )
    first_key = TrajectoryKey(2, 0, 0, 0, 0)
    second_key = TrajectoryKey(2, 0, 1, 0, 0)

    assert (
        _collect(
            collector,
            _policy(first_key),
            _env_part(first_key, initial_transition=initial),
        )
        == []
    )
    outputs = _collect(
        collector,
        _env_part(second_key, initial_transition=initial),
        _policy(second_key),
    )

    assert {queue_key for queue_key, _ in outputs} == {
        "0_0_pipeline_actor",
        "1_1_pipeline_actor",
    }
    assert all("advantages" in batch for _, batch in outputs)


def test_pipeline_flushes_each_epoch_to_the_actor_specific_key():
    collector = _make(
        _config(runner={"use_training_pipeline": True}),
        actor_world_size=1,
    )
    collector._output._prepare_pipeline_batch = lambda trajectory, spec: {
        "value": trajectory
    }
    collector._output._pipeline_micro_batches = lambda batch, actor_rank: [batch]

    for epoch_id in (0, 1):
        key = TrajectoryKey(2, epoch_id, 0, 0, 0)
        outputs = _collect(
            collector,
            _env_part(key, initial_transition=EnvTransition()),
            _policy(key),
        )
        assert outputs[0][0] == "0_0_pipeline_actor"
        assert (2, epoch_id) not in collector._output._accumulators


def test_online_lerobot_complete_video_windows(tmp_path):
    pytest.importorskip("lerobot")
    from rlinf.data.datasets.dagger.dataset import RollingLeRobotDataset

    dataset = RollingLeRobotDataset(
        root_dir=tmp_path,
        in_memory_mode=True,
        chunk_size=2,
        action_sequence_keys=["actions", "expert_executed"],
        video_window_size=3,
        window_size=2,
    )
    frames = [
        {
            "image": np.full((4, 4, 3), i, dtype=np.uint8),
            "wrist_image": np.full((4, 4, 3), i + 10, dtype=np.uint8),
            "actions": np.full(7, i, dtype=np.float32),
        }
        for i in range(6)
    ]
    dataset.append_episode_to_memory(tmp_path / "id_0", frames[:2])
    assert len(dataset) == 0 and dataset.get_stats()["shard_cache_shards"] == 1
    dataset.append_episode_to_memory(tmp_path / "id_0", frames[2:])
    assert len(dataset) == 2
    sample = dataset[0]
    assert sample["actions"][:, 0].tolist() == [2, 3]
    assert sample["expert_executed"].tolist() == [False, False]
    assert not sample["actions_is_pad"].any()
    for key, offset in (("image", 0), ("wrist_image", 10)):
        clip = sample[f"vision_{key}s"]
        assert clip.shape == (3, 3, 4, 4) and torch.equal(sample[key], clip[0])
        torch.testing.assert_close(
            clip[:, 0, 0, 0], (torch.arange(2, 5, dtype=torch.float32) + offset) / 255
        )

    for i, frame in enumerate(frames):
        frame["expert_executed"] = np.array([i < 4], dtype=bool)
    dataset.append_episode_to_memory(tmp_path / "id_2", frames)
    assert len(dataset) == 2 and dataset.get_stats()["shard_cache_shards"] == 1
    assert dataset[0]["expert_executed"].tolist() == [True, True]
    assert dataset[1]["expert_executed"].tolist() == [True, False]

    # Single-action video windows (T=2, chunk_size=1) still keep chunked actions & flags.
    short_ds = RollingLeRobotDataset(
        root_dir=tmp_path,
        in_memory_mode=True,
        chunk_size=1,
        action_sequence_keys=["actions", "expert_executed"],
        video_window_size=2,
    )
    short_ds.append_episode_to_memory(tmp_path / "id_3", frames[:2])
    assert short_ds[0]["actions"].shape == (1, 7)
    assert short_ds[0]["expert_executed"].tolist() == [True]

    # Datasets without video windows do not expose execution flags.
    plain = RollingLeRobotDataset(root_dir=tmp_path, in_memory_mode=True, chunk_size=2)
    plain.append_episode_to_memory(tmp_path / "id_2", frames)
    assert "expert_executed" not in plain[0]


@pytest.mark.parametrize("video_window_size,starts", [(None, [0, 3]), (3, [0])])
def test_online_lerobot_intervene_filter_after_resume(
    tmp_path, video_window_size, starts
):
    pytest.importorskip("lerobot")
    from rlinf.data.datasets.dagger.dataset import RollingLeRobotDataset
    from rlinf.data.datasets.dagger.in_memory_store import InMemoryArrowStore

    dataset = RollingLeRobotDataset(
        root_dir=tmp_path,
        in_memory_mode=True,
        chunk_size=2,
        video_window_size=video_window_size,
        require_all_intervene=True,
    )
    frames = [
        {
            "image": np.zeros((4, 4, 3), dtype=np.uint8),
            "actions": np.full(7, i, dtype=np.float32),
            "intervene_flag": np.array([flag], dtype=np.bool_),
        }
        for i, flag in enumerate([True, True, False, True])
    ]
    dataset.append_episode_to_memory(tmp_path / "live", frames)
    staged = InMemoryArrowStore(
        chunk_size=2,
        action_sequence_keys=["actions"],
        video_window_size=video_window_size,
    )
    staged.add_episode(frames)
    dataset.publish_staged_resume_shards([(tmp_path / "archive", staged)])
    assert [dataset[i]["frame_index"].item() for i in range(len(dataset))] == starts * 2
    if video_window_size is None:
        assert "vision_images" not in dataset[1]
        assert dataset[1]["actions_is_pad"].tolist() == [False, True]
    else:
        assert len(dataset[0]["vision_images"]) == video_window_size


def test_online_lerobot_accepts_external_policy_actions_and_emits_shards():
    cfg = _config(
        algorithm={"dagger": {"online_lerobot": {"enabled": True}}},
    )
    collector = _make(cfg, actor_world_size=2)
    key = TrajectoryKey(3, 0, 0, 0, 0)

    outputs = _collect(
        collector,
        _policy(key, external=True),
        _env_part(
            key,
            episode_data=_episode_data(),
            initial_transition=EnvTransition(),
        ),
    )

    assert len(outputs) == 2
    assert all(key == DEFAULT_KEY for key, _ in outputs)


def test_online_lerobot_accumulator_records_external_intervened_action():
    accumulator = LeRobotEpisodeAccumulator(
        num_envs=1,
        num_action_chunks=1,
        action_dim=2,
    )

    accumulator.append_chunk_episode_data(
        policy_output=None,
        chunk_actions=torch.tensor([[[1.0, 2.0]]]),
        initial_observation={
            "states": torch.tensor([[-1.0, -1.0]]),
            "task_descriptions": ["pick"],
        },
        obs_list=[
            {
                "states": torch.tensor([[0.0, 0.0]]),
                "task_descriptions": ["pick"],
            }
        ],
        terminations=torch.tensor([[True]]),
        truncations=torch.tensor([[False]]),
        infos_list=[
            {
                "intervene_action": torch.tensor([[9.0, 8.0]]),
                "intervene_flag": torch.tensor([True]),
            }
        ],
    )

    [episode] = accumulator.drain_episodes()
    assert torch.equal(
        torch.from_numpy(episode[0]["actions"]), torch.tensor([9.0, 8.0])
    )
    assert torch.equal(
        torch.from_numpy(episode[0]["state"]), torch.tensor([-1.0, -1.0])
    )


def test_online_lerobot_accumulator_preserves_auto_reset_observation():
    accumulator = LeRobotEpisodeAccumulator(
        num_envs=1,
        num_action_chunks=1,
        action_dim=1,
    )

    accumulator.append_chunk_episode_data(
        policy_output=None,
        chunk_actions=torch.tensor([[[1.0]]]),
        initial_observation={"states": torch.tensor([[5.0]])},
        obs_list=[{"states": torch.tensor([[100.0]])}],
        terminations=torch.tensor([[True]]),
        truncations=torch.tensor([[False]]),
        infos_list=[
            {
                "final_observation": {"states": torch.tensor([[10.0]])},
                "final_info": {"success_once": torch.tensor([True])},
            }
        ],
    )
    accumulator.append_chunk_episode_data(
        policy_output=None,
        chunk_actions=torch.tensor([[[2.0]]]),
        initial_observation={"states": torch.tensor([[100.0]])},
        obs_list=[{"states": torch.tensor([[20.0]])}],
        terminations=torch.tensor([[True]]),
        truncations=torch.tensor([[False]]),
        infos_list=[{}],
    )

    first, second = accumulator.drain_episodes()
    assert first[0]["state"].item() == 5.0
    assert first[0]["is_success"].item()
    assert second[0]["state"].item() == 100.0


def test_online_lerobot_accumulator_uses_terminal_info_at_chunk_end():
    """A terminal action at the end of an auto-reset chunk closes the take."""
    accumulator = LeRobotEpisodeAccumulator(
        num_envs=1,
        only_success=True,
        num_action_chunks=2,
        action_dim=1,
    )
    accumulator.append_chunk_episode_data(
        policy_output=None,
        chunk_actions=torch.tensor([[[1.0], [2.0]]]),
        initial_observation={"states": torch.tensor([[0.0]])},
        obs_list=[
            {"states": torch.tensor([[1.0]])},
            {"states": torch.tensor([[99.0]])},
        ],
        terminations=torch.tensor([[False, True]]),
        truncations=torch.tensor([[False, False]]),
        infos_list=[
            {"pre_record": False},
            {
                "final_observation": {"states": torch.tensor([[2.0]])},
                "final_info": {
                    "pre_record": True,
                    "success": torch.tensor([True]),
                },
            },
        ],
        valid_action_mask=torch.tensor([[True, True]]),
    )

    [episode] = accumulator.drain_episodes()
    assert len(episode) == 1
    assert episode[0]["state"].item() == 0.0
    assert bool(episode[0]["is_success"])
    assert bool(episode[0]["done"])


def test_online_lerobot_accumulator_filters_unsuccessful_episodes():
    accumulator = LeRobotEpisodeAccumulator(
        num_envs=1,
        only_success=True,
        num_action_chunks=1,
        action_dim=1,
    )

    for terminated, truncated, success in (
        (True, False, False),
        (False, True, True),
        (True, False, True),
    ):
        accumulator.append_chunk_episode_data(
            policy_output=None,
            chunk_actions=torch.tensor([[[1.0]]]),
            initial_observation={"states": torch.tensor([[0.0]])},
            obs_list=[{"states": torch.tensor([[1.0]])}],
            terminations=torch.tensor([[terminated]]),
            truncations=torch.tensor([[truncated]]),
            infos_list=[{"success_once": torch.tensor([success])}],
        )

    [episode] = accumulator.drain_episodes()
    assert episode[-1]["is_success"].item()
    assert episode[-1]["done"].item()


def test_online_lerobot_accumulator_expands_vectorized_action_chunks():
    accumulator = LeRobotEpisodeAccumulator(
        num_envs=2,
        num_action_chunks=2,
        action_dim=1,
    )

    accumulator.append_chunk_episode_data(
        policy_output=None,
        chunk_actions=torch.tensor([[[1.0], [2.0]], [[3.0], [4.0]]]),
        initial_observation={"states": torch.tensor([[0.0], [20.0]])},
        obs_list=[
            {"states": torch.tensor([[10.0], [30.0]])},
            {"states": torch.tensor([[20.0], [40.0]])},
        ],
        terminations=torch.tensor([[False, True], [False, True]]),
        truncations=torch.zeros(2, 2, dtype=torch.bool),
        infos_list=[{}, {}],
    )

    episodes = accumulator.drain_episodes()
    assert len(episodes) == 2
    assert [frame["actions"].item() for frame in episodes[0]] == [1.0, 2.0]
    assert [frame["actions"].item() for frame in episodes[1]] == [3.0, 4.0]
    assert [frame["state"].item() for frame in episodes[0]] == [0.0, 10.0]
    assert [frame["state"].item() for frame in episodes[1]] == [20.0, 30.0]


def test_online_lerobot_accumulator_uses_policy_intervention_metadata():
    accumulator = LeRobotEpisodeAccumulator(
        num_envs=1,
        num_action_chunks=2,
        action_dim=1,
    )
    policy_output = PolicyOutput(
        forward_inputs={"action": torch.tensor([[[9.0], [8.0]]])},
        intervene_flags=torch.tensor([[False, True]]),
    )
    chunk_actions = torch.tensor([[[1.0], [2.0]]])

    accumulator.append_chunk_episode_data(
        policy_output=policy_output,
        chunk_actions=chunk_actions,
        initial_observation={"states": torch.tensor([[0.0]])},
        obs_list=[
            {"states": torch.tensor([[10.0]])},
            {"states": torch.tensor([[20.0]])},
        ],
        terminations=torch.tensor([[False, True]]),
        truncations=torch.zeros(1, 2, dtype=torch.bool),
        infos_list=[{}, {}],
    )

    [episode] = accumulator.drain_episodes()
    assert [frame["actions"].item() for frame in episode] == [1.0, 8.0]
    assert [frame["intervene_flag"].item() for frame in episode] == [False, True]
    assert [frame["state"].item() for frame in episode] == [0.0, 10.0]
    assert all("expert_executed" not in frame for frame in episode)


def test_online_lerobot_dagger_distinguishes_execution_from_relabeling(probe_pool):
    cfg = OmegaConf.create(
        {
            "actor": {"model": {"model_type": "cosmos3", "num_action_chunks": 2}},
            "algorithm": {
                "loss_type": "embodied_dagger",
                "dagger": {
                    "only_save_expert": False,
                    "online_lerobot": {"enabled": True, "video_window_size": 3},
                },
            },
            "rollout": {"collect_prev_infos": False},
        }
    )

    def _scenario(rollout):
        def _const_policy(value):
            return SimpleNamespace(
                predict_action_batch=lambda env_obs, mode: (
                    (a := torch.full((1, 2, 1), value)),
                    {"forward_inputs": {"action": a, "model_action": a}},
                )
            )

        rollout.hf_model = _const_policy(1.0)
        rollout.expert_model = _const_policy(2.0)
        rollout.setup_sample_params()
        accumulator = LeRobotEpisodeAccumulator(num_action_chunks=2, action_dim=1)
        obs = {"states": torch.zeros(1, 1)}
        for beta in (0.0, 1.0):
            actions, result = rollout.predict(obs, dagger_beta=beta)
            observations = [
                {"states": s}
                for s in (obs["states"] + actions.cumsum(dim=1)).unbind(dim=1)
            ]
            accumulator.append_chunk_episode_data(
                policy_output=rollout._build_policy_output(actions, result),
                chunk_actions=actions,
                initial_observation=obs,
                obs_list=observations,
                terminations=torch.tensor([[False, beta == 1.0]]),
                truncations=torch.zeros(1, 2, dtype=torch.bool),
                infos_list=[{}, {}],
            )
            obs = observations[-1]

        [episode] = accumulator.drain_episodes()
        assert [f["state"].item() for f in episode] == [0, 1, 2, 4]
        assert [f["actions"].item() for f in episode] == [2, 2, 2, 2]
        assert all(f["intervene_flag"].item() for f in episode)
        assert [f["expert_executed"].item() for f in episode] == [
            False,
            False,
            True,
            True,
        ]

    _run_rollout_scenario(probe_pool, cfg, _scenario)


def test_online_lerobot_accumulator_filters_by_intervention_step_count():
    accumulator = LeRobotEpisodeAccumulator(
        num_envs=1,
        intervene_step_filter=2,
        num_action_chunks=2,
        action_dim=1,
    )

    for flags in ([True, False], [True, True]):
        policy_output = PolicyOutput(
            forward_inputs={"action": torch.tensor([[[1.0], [2.0]]])},
            intervene_flags=torch.tensor([flags]),
        )
        accumulator.append_chunk_episode_data(
            policy_output=policy_output,
            chunk_actions=torch.tensor([[[1.0], [2.0]]]),
            initial_observation={"states": torch.tensor([[0.0]])},
            obs_list=[
                {"states": torch.tensor([[10.0]])},
                {"states": torch.tensor([[20.0]])},
            ],
            terminations=torch.tensor([[False, True]]),
            truncations=torch.zeros(1, 2, dtype=torch.bool),
            infos_list=[{}, {}],
        )

    [episode] = accumulator.drain_episodes()
    assert [frame["intervene_flag"].item() for frame in episode] == [True, True]


def test_online_lerobot_accumulator_applies_recording_controls():
    accumulator = LeRobotEpisodeAccumulator(
        num_envs=1,
        num_action_chunks=1,
        action_dim=1,
    )

    for state, action, info, terminated in (
        (10.0, 1.0, {"record_reset": True}, False),
        (20.0, 2.0, {"pre_record": True}, False),
        (30.0, 3.0, {"segment_advance": True}, True),
    ):
        accumulator.append_chunk_episode_data(
            policy_output=None,
            chunk_actions=torch.tensor([[[action]]]),
            initial_observation={"states": torch.tensor([[state - 10.0]])},
            obs_list=[{"states": torch.tensor([[state]])}],
            terminations=torch.tensor([[terminated]]),
            truncations=torch.tensor([[False]]),
            infos_list=[info],
        )

    [episode] = accumulator.drain_episodes()
    assert len(episode) == 1
    assert episode[0]["state"].item() == 20.0
    assert episode[0]["actions"].item() == 3.0
    assert episode[0]["segment_id"].item() == 1


@pytest.mark.parametrize("only_success", [False, True])
def test_online_lerobot_finishes_recorded_frames_on_an_idle_terminal(only_success):
    """An idle terminal closes retained frames without creating an idle episode."""
    accumulator = LeRobotEpisodeAccumulator(
        num_envs=1, num_action_chunks=1, action_dim=1, only_success=only_success
    )
    for pre_record, done in ((False, False), (True, True), (True, True)):
        accumulator.append_chunk_episode_data(
            policy_output=None,
            chunk_actions=torch.tensor([[[1.0]]]),
            initial_observation={"states": torch.tensor([[0.0]])},
            obs_list=[{"states": torch.tensor([[1.0]])}],
            terminations=torch.tensor([[done]]),
            truncations=torch.tensor([[False]]),
            infos_list=[{"pre_record": pre_record, "success": done}],
        )
    [episode] = accumulator.drain_episodes()
    assert len(episode) == 1
    assert bool(episode[-1]["done"])
    assert bool(episode[-1]["is_success"])

    # valid_action_mask requires at least as many observations as executed steps.
    with pytest.raises(ValueError, match="one observation per executed chunk step"):
        accumulator_multi = LeRobotEpisodeAccumulator(
            num_envs=1, num_action_chunks=4, action_dim=1
        )
        accumulator_multi.append_chunk_episode_data(
            policy_output=None,
            chunk_actions=torch.zeros(1, 4, 1),
            initial_observation={"states": torch.zeros(1, 1)},
            obs_list=[{"states": torch.ones(1, 1)}],
            terminations=torch.tensor([[False, True, False, False]]),
            truncations=torch.zeros(1, 4, dtype=torch.bool),
            infos_list=[{}],
            valid_action_mask=torch.tensor([[True, True, False, False]]),
        )


def test_dagger_sync_receive_waits_for_delayed_and_empty_shards(monkeypatch):
    from testing_workers import build_local_embodied_fsdp_actor

    from rlinf.workers.actor.fsdp_dagger_policy_worker import EmbodiedDAGGERFSDPPolicy

    actor = build_local_embodied_fsdp_actor(
        EmbodiedDAGGERFSDPPolicy,
        {
            "algorithm": {"dagger": {"online_lerobot": {"enabled": True}}},
            "rollout": {"pipeline_stage_num": 2},
        },
    )
    monkeypatch.setattr(
        "rlinf.workers.actor.fsdp_dagger_policy_worker.clear_memory", lambda sync: None
    )
    actor._rollout_geometry = RolloutGeometry(
        layout=EnvLayout(_config().env.train, 1, "env.train"),
        stage_num=2,
        num_action_chunks=1,
        actor_world_size=1,
    )
    actor.dataset = SimpleNamespace(is_ready=lambda: False)
    received = []
    actor._append_lerobot_episode = received.append
    episode = [{"state": [1.0]}]

    async def run():
        queue = asyncio.Queue()

        def get(*, async_op):
            assert async_op
            return SimpleNamespace(async_wait=queue.get)

        channel = SimpleNamespace(get=get, get_nowait=queue.get_nowait)
        task = asyncio.create_task(actor.recv_rollout_trajectories(channel))
        await asyncio.sleep(0)
        assert not task.done()
        queue.put_nowait([])
        await asyncio.sleep(0)
        assert not task.done()
        queue.put_nowait([episode])
        queue.put_nowait([])  # First shard of the next round.
        await asyncio.wait_for(task, timeout=2)
        assert queue.qsize() == 1
        assert received == [episode]

    asyncio.run(run())


def test_lerobot_frame_owns_observation_and_image_conversion():
    frame = LeRobotFrame.from_step(
        observation={
            "main_images": torch.full((2, 2, 3), 0.5),
            "wrist_images": torch.zeros(2, 2, 2, 3),
            "states": torch.tensor([1.0, 2.0]),
            "task_descriptions": ["pick"],
        },
        action=torch.tensor([1.0, 2.0]).numpy(),
        info={
            "intervene_action": torch.tensor([9.0, 8.0]),
            "intervene_flag": torch.tensor(True),
            "success_once": torch.tensor(True),
        },
        segment_id=3,
        action_dim=2,
    )

    assert frame is not None
    output = frame.to_dict(episode_success=True, done=True)
    assert output["actions"].tolist() == [9.0, 8.0]
    assert output["image"].dtype.name == "uint8"
    assert {"wrist_image-0", "wrist_image-1"} <= output.keys()
    assert output["task"] == "pick"
    assert output["segment_id"].item() == 3


@pytest.mark.parametrize(
    ("executed", "expected"),
    [(None, [1.0, 2.0]), (np.array([[3.0, 4.0, 5.0]]), [3.0, 4.0])],
)
def test_lerobot_frame_records_executed_action(executed, expected):
    frame = LeRobotFrame.from_step(
        observation={"state": np.zeros(2)},
        action=np.array([1.0, 2.0]),
        info={"executed_action": executed},
        segment_id=0,
        action_dim=2,
    )
    np.testing.assert_array_equal(frame.action, expected)
    assert not frame.intervene_flag


@pytest.mark.parametrize(
    "pre_record, per_step_obs", [(False, True), (False, False), (True, True)]
)
def test_collect_episode_exports_only_executed_steps(
    tmp_path, pre_record, per_step_obs
):
    actions = np.arange(10, 51, 10).reshape(1, 5, 1).repeat(2, axis=0)
    mask = np.array([[True, True, False, False, False], [True] * 5])
    dones = np.array(
        [
            [False, True, False, False, False],
            [False, False, False, False, True],
        ]
    )
    rewards = np.array([[0, 1, 0, 0, 0], [0, 1, 2, 3, 4]], dtype=np.float32)
    full_obs = [actions[:, i] for i in range(4)] + [np.array([[101], [102]])]
    obs = full_obs if per_step_obs else [full_obs[-1]]
    infos = [{} for _ in obs]
    infos[-1] = {
        "valid_action_mask": mask,
        "final_observation": np.array([[20], [50]]),
        "final_info": {
            "pre_record": [pre_record, False],
            "success": [True, True],
            "intervene_action": actions.copy(),
            "intervene_flag": mask.copy(),
        },
    }
    env = SimpleNamespace(
        reset=lambda **kwargs: (np.zeros((2, 1)), {}),
        chunk_step=lambda _: (
            obs,
            rewards,
            dones,
            np.zeros_like(mask),
            infos,
        ),
    )
    collector = CollectEpisode(env, str(tmp_path), num_envs=2, only_success=True)
    collector.reset()
    for success in (True, False, True):
        infos[-1]["final_info"]["success"] = [success, success]
        collector.chunk_step(actions)
    collector.close()

    expected_per_env = (
        ([10] if pre_record else [10, 20], [10, 20, 30, 40, 50])
        if per_step_obs
        else ([20], [50])
    )
    expected_last_rewards = (1.0, 4.0) if per_step_obs else (1.0, 10.0)
    for env_idx, (expected_actions, expected_reward) in enumerate(
        zip(expected_per_env, expected_last_rewards)
    ):
        files = sorted(tmp_path.rglob(f"*_env_{env_idx}_*.pkl"))
        assert len(files) == 2
        for episode_id, file in enumerate(files):
            with file.open("rb") as f:
                episode = pickle.load(f)
            assert np.asarray(episode["actions"]).ravel().tolist() == expected_actions
            assert episode["observations"][0].item() == (
                101 + env_idx if episode_id else 0
            )
            if not (env_idx == 0 and pre_record):
                assert episode["terminated"][-1]
                assert episode["rewards"][-1] == pytest.approx(expected_reward)
                assert (
                    episode["infos"][-1]["intervene_action"].item()
                    == expected_actions[-1]
                )


@pytest.mark.parametrize(
    "per_step_obs", [True, False], ids=["all-observations", "last-observation"]
)
def test_collector_ignores_done_for_an_env_with_no_executed_actions(
    tmp_path, per_step_obs
):
    def chunk_step(actions):
        first = actions[0, 0, 0] == 1
        mask = np.ones((2, 2), dtype=bool)
        mask[0] = not first
        dones = np.zeros_like(mask)
        dones[:, -1] = [True, not first]
        obs = [actions[:, 0], actions[:, 1]] if per_step_obs else [actions[:, 1]]
        infos = [{} for _ in obs]
        infos[-1] = {"valid_action_mask": mask}
        return obs, actions[:, :, 0], dones, np.zeros_like(mask), infos

    collector = CollectEpisode(
        SimpleNamespace(chunk_step=chunk_step), str(tmp_path), num_envs=2
    )
    try:
        for start in (1, 3):
            collector.chunk_step(
                np.array([start, start + 1]).reshape(1, 2, 1).repeat(2, axis=0)
            )
    finally:
        collector.close()

    for idx, expected in enumerate(([3, 4], [1, 2, 3, 4])):
        [file] = tmp_path.rglob(f"*_env_{idx}_*.pkl")
        episode = pickle.loads(file.read_bytes())
        assert episode["episode_id"] == 0
        assert np.asarray(episode["actions"]).ravel().tolist() == (
            expected if per_step_obs else expected[1::2]
        )


def test_robotwin_converter_cli_writes_hwc_lerobot_dataset(tmp_path):
    cv2 = pytest.importorskip("cv2")
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("lerobot")

    root = Path(__file__).resolve().parents[2]
    script = root / "toolkits/lerobot/convert_robotwin_to_lerobot.py"
    raw_root = tmp_path / "raw"
    (raw_root / "data").mkdir(parents=True)
    (raw_root / "instructions").mkdir()
    (raw_root / "instructions/episode2.json").write_text(
        json.dumps({"seen": ["pick up the object"]}), encoding="utf-8"
    )

    red_bgr = np.zeros((8, 8, 3), dtype=np.uint8)
    red_bgr[..., 2] = 255
    encoded_ok, encoded = cv2.imencode(".png", red_bgr)
    assert encoded_ok, "OpenCV failed to encode the HDF5 fixture frame"
    encoded_frame = np.frombuffer(encoded.tobytes(), dtype=np.uint8)

    with h5py.File(raw_root / "data/episode2.hdf5", "w") as handle:
        joints = handle.create_group("joint_action")
        joints.create_dataset("left_arm", data=np.zeros((2, 6), dtype=np.float32))
        joints.create_dataset("left_gripper", data=np.zeros(2, dtype=np.float32))
        joints.create_dataset("right_arm", data=np.zeros((2, 6), dtype=np.float32))
        joints.create_dataset("right_gripper", data=np.zeros(2, dtype=np.float32))
        observations = handle.create_group("observation")
        for camera in ("head_camera", "left_camera", "right_camera"):
            rgb = observations.create_group(camera).create_dataset(
                "rgb", shape=(2,), dtype=h5py.vlen_dtype(np.dtype("uint8"))
            )
            rgb[0] = encoded_frame
            rgb[1] = encoded_frame

    output_root = tmp_path / "lerobot"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(root), env.get("PYTHONPATH")])
    )
    missing_output = tmp_path / "should_not_exist"
    bad_run = subprocess.run(
        [
            sys.executable,
            str(script),
            "--raw-root",
            str(tmp_path / "missing_raw"),
            "--output-root",
            str(missing_output),
        ],
        cwd=root,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad_run.returncode != 0
    assert not missing_output.exists()

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--raw-root",
            str(raw_root),
            "--output-root",
            str(output_root),
        ],
        cwd=root,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    info = json.loads((output_root / "meta/info.json").read_text(encoding="utf-8"))
    feature = info["features"]["observation.images.cam_high"]
    assert feature["shape"] == [480, 640, 3]
    assert feature["names"] == ["height", "width", "channels"]
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ModuleNotFoundError:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(repo_id=output_root.name, root=output_root)
    assert len(dataset) == 1
    image = dataset[0]["observation.images.cam_high"]
    assert tuple(image.shape) == (3, 480, 640)
    assert image[0, 240, 320] > 0.8
    assert image[1:, 240, 320].max() < 0.2


def test_lingbotvlav2_sft_restores_loader_and_rng(probe_pool, tmp_path):
    tmp_dir = str(tmp_path)

    def _scenario(worker):
        from rlinf.data.datasets.lingbotvlav2 import _MicroBatchDataLoader

        class _SplitCollator:
            num_micro_batch = 2

            def __call__(self, samples):
                return torch.stack(samples).split(2)

        def _reset_loader():
            worker.data_loader = _MicroBatchDataLoader(
                torch.arange(12),
                batch_size=4,
                collate_fn=_SplitCollator(),
            )
            worker.data_iter = iter(worker.data_loader)

        _reset_loader()
        assert len(worker.data_loader) == 6
        assert torch.equal(next(worker.data_iter), torch.arange(2))
        assert torch.equal(next(worker.data_iter), torch.arange(2, 4))
        worker._save_data_checkpoint(tmp_dir)
        expected_batch = next(worker.data_iter)
        expected_noise = torch.rand(4)

        _reset_loader()
        worker._load_data_checkpoint(tmp_dir)
        assert torch.equal(next(worker.data_iter), expected_batch)
        assert torch.equal(torch.rand(4), expected_noise)

    _run_vla_sft_scenario(probe_pool, None, _scenario)


def test_lingbotvlav2_sft_dataloader_validation(tmp_path):
    from rlinf.data.datasets.lingbotvlav2 import (
        _MicroBatchDataLoader,
        build_lingbotvlav2_sft_dataloader,
    )

    loader = _MicroBatchDataLoader(torch.arange(4), num_workers=2, image_augment=True)
    with pytest.raises(ValueError, match="data.num_workers=0"):
        loader.load_state_dict({})

    training_config_path = tmp_path / "training.yaml"
    training_config_path.write_text(
        "model: {}\ntrain: {}\ndata:\n  image_augment: true\n"
    )
    cfg = OmegaConf.create(
        {
            "runner": {"resume_dir": str(tmp_path)},
            "data": {"num_workers": 2},
            "actor": {
                "model": {
                    "lingbotvlav2": {"training_config_path": str(training_config_path)},
                }
            },
        }
    )
    with pytest.raises(ValueError, match="training data only"):
        build_lingbotvlav2_sft_dataloader(cfg, 1, 0, "manifest.txt", eval_dataset=True)
    with pytest.raises(ValueError, match="data.num_workers=0"):
        build_lingbotvlav2_sft_dataloader(cfg, 1, 0, "manifest.txt")


@pytest.mark.parametrize(
    "align_params",
    [
        {"depth": {"use_future_depth": True}},
        {"depth": {}, "use_future_video": True},
        {"depth": None, "use_future_video": True},
    ],
)
def test_lingbotvlav2_sft_future_targets_require_future_images(align_params):
    from rlinf.data.datasets.lingbotvlav2 import build_lingbotvlav2_sft_dataset

    cfg = OmegaConf.create({"actor": {"model": {}}})
    training_config = {
        "model": {},
        "train": {"align_params": align_params},
        "data": {"use_future_image": False},
    }

    with pytest.raises(ValueError, match="data.use_future_image=true"):
        build_lingbotvlav2_sft_dataset(cfg, "robotwin.txt", training_config)


def test_offline_lerobot_export_reuses_canonical_frame_conversion(tmp_path):
    collector = CollectEpisode(
        SimpleNamespace(num_envs=1), save_dir=str(tmp_path), num_envs=1
    )
    buffer = {
        "observations": [
            {
                "main_images": torch.full((2, 2, 3), 0.5),
                "states": torch.tensor([1.0, 2.0]),
                "task_descriptions": ["pick"],
            }
        ],
        "actions": [torch.tensor([1.0, 2.0])],
        "terminated": [True],
        "infos": [
            {},
            {
                "intervene_action": torch.tensor([9.0, 8.0]),
                "intervene_flag": torch.tensor([True]),
            },
        ],
        "segment_ids": [4],
    }

    [frame] = collector._buffer_to_lerobot_ep(buffer, env_idx=0, is_success=True)
    assert frame["actions"].tolist() == [9.0, 8.0]
    assert frame["image"].dtype.name == "uint8"
    assert frame["task"] == "pick"
    assert frame["segment_id"].item() == 4
    assert frame["done"].item()


def _load_real_data_collector(monkeypatch):
    """Load ``collect_real_data.DataCollector`` by its repository path.

    The installed i2rt SDK also ships an ``examples`` package. Loading this
    entrypoint by path avoids that namespace shadowing.
    """
    import importlib.util
    import sys
    from pathlib import Path

    import psutil

    monkeypatch.setattr(psutil, "process_iter", lambda: ())
    path = (
        Path(__file__).resolve().parents[2] / "examples/embodiment/collect_real_data.py"
    )
    spec = importlib.util.spec_from_file_location("_real_data_collection_test", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_replay_collector_skips_start_preview_and_aborted_transitions(
    tmp_path, probe_pool
):
    cfg = OmegaConf.create(
        {
            "runner": {
                "num_data_episodes": 1,
                "record_task_description": True,
                "logger": {"log_path": str(tmp_path)},
            },
            "env": {"eval": {"max_episode_steps": 100}},
        }
    )
    wg = probe_pool.get(make_probe_data_collector_cls(), _DATA_COLLECTOR_DEFAULT_CFG)

    async def _scenario(collector):
        import examples.embodiment.collect_real_data as collect_mod

        class Accumulator:
            def __init__(self, **kwargs):
                self.samples = []

            def append(self, step):
                self.samples.append(
                    (step.curr_obs["states"].item(), step.next_obs["states"].item())
                )

            def to_trajectory(self):
                return SimpleNamespace(
                    intervene_flags=torch.zeros(1), samples=self.samples.copy()
                )

        class Env:
            index = 0
            action_space = SimpleNamespace(shape=(14,))

            def reset(self, **kwargs):
                return {"states": torch.tensor([[float(self.index)]])}, {}

            def step(self, action):
                self.index += 1
                start = self.index in (2, 6)
                abort = self.index == 4
                invalid_done = self.index == 8
                success = self.index == 10
                done = invalid_done or success
                pre = self.index in (1, 4, 5)
                info = {
                    "keyboard_event": [
                        "start" if start else "abort" if abort else None
                    ],
                    "keyboard_phase": ["pre" if pre else "rec"],
                    "record_reset": [start or abort],
                    "pre_record": [pre],
                    "manual_done": [done],
                    "recording_invalid": [invalid_done],
                }
                return (
                    {"states": torch.tensor([[float(self.index)]])},
                    torch.tensor([float(done)]),
                    torch.tensor([done]),
                    torch.tensor([False]),
                    info,
                )

            def close(self):
                pass

        saved = []
        env = Env()
        logs = []
        collector.env = env
        collector.action_dim = 14
        collector.manual_episode_control_only = True
        collector.replay_buffer = SimpleNamespace(
            add_trajectories=saved.extend,
            close=lambda: None,
            auto_save_path=str(tmp_path / "demo_buffer"),
        )
        collector.log_info = logs.append
        with mock.patch.object(collect_mod, "TrajectoryAccumulator", Accumulator):
            await collector.run()
        assert env.index == 10
        assert collector.total_cnt == 2
        assert len(saved) == 1
        assert saved[0].samples == [(8.0, 9.0), (9.0, 10.0)]
        assert any("Recording overflow" in message for message in logs)
        assert sum("Total: 1/1" in message for message in logs) == 1

    wg.run_scenario(cfg, _scenario).wait()


def test_lerobot_only_collector_does_not_build_replay_trajectories(probe_pool):
    cfg = OmegaConf.create(
        {
            "runner": {"num_data_episodes": 1},
            "env": {"eval": {"override_cfg": {"manual_episode_control_only": True}}},
        }
    )
    wg = probe_pool.get(make_probe_data_collector_cls(), _DATA_COLLECTOR_DEFAULT_CFG)

    async def _scenario(collector):
        import examples.embodiment.collect_real_data as collect_mod

        class Accumulator:
            def __init__(self, **kwargs):
                raise AssertionError("replay accumulator should stay unused")

        class Env:
            resets = 0
            action_space = SimpleNamespace(shape=(14,))

            def reset(self, **kwargs):
                self.resets += 1
                return {"states": torch.tensor([[0.0]])}, {}

            def step(self, action):
                return (
                    {"states": torch.tensor([[1.0]])},
                    torch.tensor([1.0]),
                    torch.tensor([True]),
                    torch.tensor([False]),
                    {"manual_done": [True]},
                )

            def close(self):
                pass

        logs = []
        collector.env = Env()
        collector.action_dim = 14
        collector.replay_buffer = None
        collector.log_info = logs.append
        with mock.patch.object(collect_mod, "TrajectoryAccumulator", Accumulator):
            await collector.run()
        assert collector.total_cnt == 1
        assert all("Replay buffer saved" not in message for message in logs)

    wg.run_scenario(cfg, _scenario).wait()


def test_lerobot_frame_keeps_last_substep_of_flattened_intervene_chunk(tmp_path):
    action_dim = 20
    chunk = 20
    policy = np.arange(action_dim, dtype=np.float32)
    expert = np.arange(chunk * action_dim, dtype=np.float32) + 100
    collector = CollectEpisode(
        SimpleNamespace(num_envs=1), save_dir=str(tmp_path), num_envs=1
    )
    buffer = {
        "observations": [{"state": np.zeros(32, dtype=np.float32)}],
        "actions": [policy],
        "terminated": [True],
        "infos": [
            {},
            {
                "intervene_flag": np.ones(chunk, dtype=bool),
                "intervene_action": expert,
            },
        ],
        "segment_ids": [0],
    }
    frames = collector._buffer_to_lerobot_ep(buffer, env_idx=0, is_success=True)
    assert frames is not None and len(frames) == 1
    assert frames[0]["actions"].shape == (action_dim,)
    assert np.array_equal(frames[0]["actions"], expert[-action_dim:])
    assert bool(frames[0]["intervene_flag"][0]) is True


def _policy_input() -> PolicyInput:
    return PolicyInput(
        obs={"states": torch.zeros(16, 4)},
    )


def test_export_format_keeps_older_names_and_refuses_two_episode_stores():
    from rlinf.envs.wrappers.collect_episode import resolve_export_formats

    assert resolve_export_formats("pickle") == ("pickle_episode",)
    assert resolve_export_formats(["replay_buffer", "lerobot"]) == (
        "replay_buffer",
        "lerobot_dataset",
    )
    with pytest.raises(ValueError, match="one of"):
        resolve_export_formats(["pickle_episode", "lerobot_dataset"])
    with pytest.raises(ValueError, match="Unsupported"):
        resolve_export_formats("parquet")


class _OperatorTakes:
    """An env publishing the episode edges an operator's buttons produce.

    Each step pops one edge: ``pre`` waits to record, ``start`` begins a take,
    ``rec`` records a frame, ``discard`` drops the take, ``abort`` ends it
    without success, and ``end`` ends it successfully.
    """

    def __init__(self, edges):
        import gymnasium as gym

        self.edges = list(edges)
        self.tick = 0
        self.observation_space = gym.spaces.Box(0, 1, (1,))
        self.action_space = gym.spaces.Box(-1, 1, (1, 2))

    def _observation(self):
        return {
            "states": np.full((1, 3), float(self.tick), dtype=np.float32),
            "main_images": np.full((1, 8, 8, 3), self.tick % 255, dtype=np.uint8),
            "task_descriptions": ["take"],
        }

    def reset(self, *, seed=None, options=None):
        return self._observation(), {}

    def step(self, action):
        self.tick += 1
        edge = self.edges.pop(0)
        recording = edge in ("rec", "end")
        info = {
            "pre_record": np.array([not recording and edge != "start"]),
            "record_reset": np.array([edge in ("start", "discard", "abort")]),
            "episode_discarded": np.array([edge == "discard"]),
            "success": np.array([edge == "end"]),
        }
        return (
            self._observation(),
            np.zeros(1),
            np.array([edge == "end"]),
            np.array([False]),
            info,
        )

    def close(self):
        return None


def test_streaming_keeps_aborted_and_unfinished_takes_but_not_discards(tmp_path):
    """Only an operator's discard drops recorded frames.

    A take ended by a fault, or left open when collection stops, is still
    saved, flagged unsuccessful, so the merge step can leave it out.
    """
    pytest.importorskip("lerobot")
    pytest.importorskip("cv2")
    parquet = pytest.importorskip("pyarrow.parquet")

    edges = ["pre", "start", "rec", "rec", "discard", "pre"]
    edges += ["start", "rec", "rec", "abort"]
    edges += ["start", "rec", "end"]
    edges += ["start", "rec", "rec"]
    collector = CollectEpisode(
        _OperatorTakes(edges),
        str(tmp_path),
        export_format="lerobot_dataset",
        streaming=True,
        fps=30,
    )
    try:
        collector.reset()
        for edge in edges:
            collector.step(np.zeros((1, 2)))
            if edge == "end":
                collector.reset()
    finally:
        collector.close()

    takes = []
    for shard in sorted((tmp_path / "lerobot_dataset" / "rank_0").iterdir()):
        for data in sorted(shard.glob("data/**/*.parquet")):
            table = parquet.read_table(data)
            success = np.asarray(table["is_success"][0].as_py()).reshape(-1)[0]
            takes.append((table.num_rows, bool(success)))
    assert takes == [(2, False), (2, True), (2, False)]


def test_lerobot_v2_resumes_with_null_episode_length(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from rlinf.data.datasets.dagger.dataset import RollingLeRobotDataset

    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "info.json").write_text("{}")
    (meta / "episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "length": None})
    )
    data = tmp_path / "data" / "chunk-000"
    data.mkdir(parents=True)
    pq.write_table(pa.table({"state": [[1.0]]}), data / "episode_000000.parquet")

    assert RollingLeRobotDataset.archived_shard_info(tmp_path) == {
        "num_episodes": 1,
        "num_frames": 1,
    }
    _, [episode] = RollingLeRobotDataset._load_archived_shard_episodes(tmp_path)
    assert [frame["state"].item() for frame in episode] == [1.0]

    # A missing reader must not make a valid archive look corrupt.
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    with pytest.raises(ImportError, match="pyarrow"):
        RollingLeRobotDataset.archived_shard_info(tmp_path)


def test_lerobot_v3_archive_metadata_can_resume(tmp_path):
    """Resume packed episodes by their data file and keep task instructions."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    from rlinf.data.datasets.dagger.dataset import RollingLeRobotDataset

    shard = tmp_path / "rank_0" / "id_4"
    meta_dir = shard / "meta" / "episodes" / "chunk-000"
    meta_dir.mkdir(parents=True)
    data_dir = shard / "data" / "chunk-001"
    data_dir.mkdir(parents=True)
    (shard / "meta" / "info.json").write_text(
        json.dumps(
            {
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                "features": {},
            }
        )
    )
    pd.DataFrame({"task_index": [0, 1]}, index=["pick", "place"]).to_parquet(
        shard / "meta" / "tasks.parquet"
    )
    metadata = {
        "episode_index": [0, 1],
        "length": [2, 1],
        "data/chunk_index": [1, 1],
        "data/file_index": [3, 3],
    }
    meta_file = meta_dir / "file-000.parquet"
    pq.write_table(pa.table(metadata), meta_file)
    file = data_dir / "file-003.parquet"
    rows = pa.table(
        {
            "episode_index": [0, 0, 1],
            "task_index": [0, 0, 1],
            "state": [[1.0], [2.0], [3.0]],
        }
    )
    pq.write_table(rows, file)
    assert RollingLeRobotDataset.archived_shard_info(shard) == {
        "num_episodes": 2,
        "num_frames": 3,
    }
    assert (
        RollingLeRobotDataset.archived_shard_info(shard, video_window_size=2)[
            "num_frames"
        ]
        == 1
        and RollingLeRobotDataset.archived_shard_info(
            shard, video_window_size=2, chunk_size=3
        )["num_frames"]
        == 0
    )
    _, episodes = RollingLeRobotDataset._load_archived_shard_episodes(shard)
    assert [[frame["task"] for frame in episode] for episode in episodes] == [
        ["pick", "pick"],
        ["place"],
    ]
    assert [[frame["state"].item() for frame in episode] for episode in episodes] == [
        [1.0, 2.0],
        [3.0],
    ]
    pq.write_table(rows.slice(0, 2), file)
    assert RollingLeRobotDataset.archived_shard_info(shard) is None
    pq.write_table(pa.table({**metadata, "length": [0, 2]}), meta_file)
    assert RollingLeRobotDataset.archived_shard_info(shard) is None
    pq.write_table(
        pa.table({**metadata, "length": [1, 1], "episode_index": [0, 0]}), meta_file
    )
    assert RollingLeRobotDataset.archived_shard_info(shard) is None


def test_lerobot_resume_reserves_incomplete_shard_ids(tmp_path, caplog):
    import logging

    from testing_workers import build_local_embodied_fsdp_actor

    from rlinf.data.datasets.dagger.dataset import RollingLeRobotDataset
    from rlinf.workers.actor.fsdp_dagger_policy_worker import EmbodiedDAGGERFSDPPolicy

    actor = build_local_embodied_fsdp_actor(
        EmbodiedDAGGERFSDPPolicy,
        {"algorithm": {"dagger": {"online_lerobot": {"data_path": str(tmp_path)}}}},
        logger=logging.getLogger(__name__),
    )
    actor.dataset = RollingLeRobotDataset(root_dir=tmp_path, in_memory_mode=True)
    partial = tmp_path / "rank_0" / "id_5"
    partial.mkdir(parents=True)
    assert actor._discover_lerobot_resume_shards() == []
    assert actor._next_lerobot_archive_id == 6
    assert partial.is_dir() and str(partial) in caplog.text


def test_lerobot_archive_error_preserves_pending_episodes(tmp_path):
    """Keep the pending episode and original error when the archive cannot be written."""
    import logging

    from testing_workers import build_local_embodied_fsdp_actor

    from rlinf.data.datasets.dagger.dataset import RollingLeRobotDataset
    from rlinf.workers.actor.fsdp_dagger_policy_worker import EmbodiedDAGGERFSDPPolicy

    pytest.importorskip("lerobot")
    actor = build_local_embodied_fsdp_actor(
        EmbodiedDAGGERFSDPPolicy,
        {
            "algorithm": {
                "dagger": {
                    "online_lerobot": {
                        "data_path": str(tmp_path),
                        "finalize_interval": 1,
                    }
                }
            }
        },
        logger=logging.getLogger(__name__),
    )
    actor.dataset = RollingLeRobotDataset(
        root_dir=tmp_path, chunk_size=1, in_memory_mode=True
    )
    assert actor._lerobot_io_stats() == {
        "recv/last_episode_age_s": -1,
        "archive/errors": 0,
    }

    # Occupy the destination with a regular file so the writer cannot create the shard.
    (tmp_path / "rank_0").write_text("not a directory")
    episode = [
        {
            "state": np.zeros(1, dtype=np.float32),
            "actions": np.zeros(1, dtype=np.float32),
            "task": "pick",
        }
    ]
    with pytest.raises(OSError) as caught:
        actor._append_lerobot_episode(episode)
    assert actor._pending_archive_episodes == [episode]
    assert actor._lerobot_io_stats()["recv/last_episode_age_s"] >= 0
    assert actor._lerobot_io_stats()["archive/errors"] == 1
    assert actor._lerobot_archive_error is caught.value


def _ur_collection_data_env(monkeypatch):
    """Open the public UR collection stack against caller-installed SDK fakes."""
    from rlinf.envs.real.env import RealWorldEnv
    from rlinf.envs.real.wrappers.episode import session
    from rlinf.robotics import RobotInfo, UR5eConfig

    keys = []

    class Keyboard:
        def __init__(self, device=None):
            pass

        def pop_pressed_keys(self):
            pressed = keys.copy()
            keys.clear()
            return pressed

    monkeypatch.setattr(session, "KeyboardListener", Keyboard)
    path = (
        Path(__file__).resolve().parents[2]
        / "examples/embodiment/config/env/realworld_ur5e_collect.yaml"
    )
    cfg = OmegaConf.load(path)
    cfg.override_cfg.update(
        {
            "ee_pose_limit_min": [-0.5, -0.5, 0.0, -np.pi, -np.pi, -np.pi],
            "ee_pose_limit_max": [0.5, 0.5, 0.8, np.pi, np.pi, np.pi],
            "reset_ee_pose": [0.4, 0.05, 0.3, 0, 0, np.pi / 2],
            "reset_duration": 0.001,
            "step_frequency": 100.0,
            "camera_names": {"MOCK0001": "main"},
            "camera_crop_regions": {"MOCK0001": [0.0, 0.0, 1.0, 1.0]},
            "image_size": [48, 64],
            "task_description": "move the UR5e TCP",
        }
    )
    hardware = UR5eConfig(
        node_rank=0,
        robot_ip="192.0.2.90",
        gripper_type="robotiq",
        gripper_connection="/dev/mock-ur-collection-data",
        end_effector_config={"max_width": 0.085},
        camera_serials=["MOCK0001"],
        camera_type="orbbec",
        camera_resolution=(64, 48),
    )
    worker = SimpleNamespace(
        rank=0,
        cluster_node_rank=None,
        hardware_infos=[RobotInfo(type="UR5e", model="UR5e", config=hardware)],
    )
    env = RealWorldEnv(
        cfg, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=worker
    )
    return env, keys


def test_ur_collection_writes_rgb_state_and_executed_actions_to_lerobot(
    monkeypatch, tmp_path
):
    """The UR collection stack records its policy-facing RGB, state and actions."""
    from robot_mocks import mocked_sdks

    from rlinf.envs.real.utils.pose import construct_adjoint_matrix

    pytest.importorskip("lerobot")
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ModuleNotFoundError:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    with mocked_sdks() as made:
        made["pyspacemouse"].twist = (0.25, 0, 0, 0, 0, 0)
        env, keys = _ur_collection_data_env(monkeypatch)
        collector = CollectEpisode(
            env,
            str(tmp_path),
            export_format="lerobot_dataset",
            robot_type="ur5e",
            fps=10,
            only_success=True,
        )
        expected_actions = []
        try:
            collector.reset()
            keys.append("a")
            start, *_ = collector.step(np.zeros((1, 7), dtype=np.float32))
            for key in (None, None, "c"):
                if key is not None:
                    keys.append(key)
                *_, info = collector.step(np.zeros((1, 7), dtype=np.float32))
                expected_actions.append(info["intervene_action"][0].numpy())
        finally:
            collector.close()

    [metadata] = list((tmp_path / "lerobot_dataset").rglob("meta/info.json"))
    dataset = LeRobotDataset(
        "ur5e_collection_test", root=metadata.parent.parent, download_videos=False
    )
    first = dataset[0]
    assert len(dataset) == 3
    assert first["state"].shape == (7,)
    assert first["actions"].shape == (7,)
    assert first["image"].shape == (3, 48, 64)
    assert first["task"] == "move the UR5e TCP"
    np.testing.assert_allclose(first["state"].numpy(), start["states"][0].numpy())
    np.testing.assert_allclose(first["state"][1:].numpy(), np.zeros(6), atol=1e-6)
    actions = np.stack(
        [dataset[index]["actions"].numpy() for index in range(len(dataset))]
    )
    np.testing.assert_allclose(actions, expected_actions)
    pose = np.array([0.4, 0.05, 0.3, 0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)])
    relative_action = np.linalg.solve(
        construct_adjoint_matrix(pose), [0, 0.25, 0, 0, 0, 0]
    )
    np.testing.assert_allclose(actions[:, :6], [relative_action] * 3, atol=1e-6)
    np.testing.assert_allclose(
        first["image"][:, 0, 0].numpy(), np.array([192, 96, 32]) / 255
    )


def test_ur_openpi_transforms_preserve_tcp_state_and_cartesian_delta_actions(
    monkeypatch,
):
    _stub_openpi_tokenizer(monkeypatch)
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
    from rlinf.models.embodiment.openpi.transforms import core as transforms

    config = get_openpi_config("pi05_ur5e")
    data = config.data.create(config.assets_dirs, config.model)
    state = np.array([0.04, 0.01, -0.02, 0.03, 0.1, 0, -0.1], dtype=np.float32)
    actions = np.tile(
        np.array([0.25, -0.5, 0.1, 0.2, -0.1, 0.3, -1], dtype=np.float32),
        (config.model.action_horizon, 1),
    )
    inputs = transforms.compose(
        (*data.repack_transforms.inputs, *data.data_transforms.inputs)
    )(
        {
            "image": np.zeros((48, 64, 3), dtype=np.uint8),
            "state": state.copy(),
            "actions": actions.copy(),
            "prompt": "pick up the object",
        }
    )

    np.testing.assert_array_equal(inputs["state"], state)
    np.testing.assert_array_equal(inputs["actions"][:, :7], actions)
    assert inputs["actions"].shape == (20, 32)
    assert inputs["image_mask"] == {
        "base_0_rgb": True,
        "left_wrist_0_rgb": False,
        "right_wrist_0_rgb": False,
    }
    output = transforms.compose(data.data_transforms.outputs)(
        {"actions": inputs["actions"], "state": inputs["state"]}
    )
    np.testing.assert_array_equal(output["actions"], actions)


def test_policy_input_compression_preserves_attached_env_parts(probe_pool):
    """Trajectory requests remain lossless across split/compress/merge routing."""
    cfg = OmegaConf.create(
        {
            "env": {
                "obs_compression": {
                    "enable": True,
                    "codec": "lz4",
                    "level": 1,
                    "xor_delta": True,
                }
            }
        }
    )

    def _scenario(env_worker):
        import zlib

        key = TrajectoryKey(0, 0, 0, 0, 0)
        source = TrajectorySource(key=key, size=4)
        current_images = torch.randint(0, 256, (4, 8, 8, 3), dtype=torch.uint8)
        next_images = torch.randint(0, 256, (4, 8, 8, 3), dtype=torch.uint8)
        policy_input = PolicyInput(
            obs={"main_images": current_images},
            sources=[source],
            env_parts=[
                EnvPart(
                    sources=[source],
                    transition=EnvTransition(rewards=torch.ones(4, 2)),
                    next_obs={"main_images": next_images},
                )
            ],
        )
        fake_lz4 = ModuleType("lz4")
        fake_lz4_frame = ModuleType("lz4.frame")
        fake_lz4_frame.compress = lambda raw, compression_level=1: zlib.compress(raw)
        fake_lz4_frame.decompress = zlib.decompress
        fake_lz4.frame = fake_lz4_frame
        extra_mods = (
            {}
            if importlib.util.find_spec("lz4") is not None
            else {"lz4": fake_lz4, "lz4.frame": fake_lz4_frame}
        )
        with mock.patch.dict(sys.modules, extra_mods):
            shards = env_worker._split_and_compress_policy_input(policy_input, [1, 3])
            assert is_compressed_image(shards[0].obs["main_images"])
            assert is_compressed_image(shards[0].env_parts[0].next_obs["main_images"])
            merged = PolicyInput.merge(
                MultiStepRolloutWorker._decompress_policy_inputs(shards)
            )
            assert torch.equal(merged.obs["main_images"], current_images)
            assert torch.equal(
                torch.cat(
                    [part.next_obs["main_images"] for part in merged.env_parts], dim=0
                ),
                next_images,
            )

    _run_env_scenario(probe_pool, cfg, _scenario)


def test_sync_and_async_workers_share_the_part_channel_contract():
    """Only Rollout publishes parts; Env communicates exclusively with Rollout."""
    assert "actor_channel" not in inspect.signature(EnvWorker.interact).parameters
    assert "actor_channel" not in inspect.signature(AsyncEnvWorker.interact).parameters
    assert (
        "actor_channel" in inspect.signature(MultiStepRolloutWorker.generate).parameters
    )
    assert (
        "actor_channel"
        in inspect.signature(AsyncMultiStepRolloutWorker.generate).parameters
    )


def test_decoupled_evaluation_service_is_reused_and_cancelled_on_stop(probe_pool):
    async def _scenario(worker):
        blocker = asyncio.Event()
        calls = 0

        async def serve(_input_channel, _output_channel):
            nonlocal calls
            calls += 1
            await blocker.wait()

        worker._run_evaluate_service = serve
        await worker.ensure_evaluate_service(Mock(), Mock())
        first_task = worker._evaluate_task
        await worker.ensure_evaluate_service(Mock(), Mock())

        assert worker._evaluate_task is first_task
        assert calls == 1

        worker.stop()
        await asyncio.sleep(0)
        assert first_task.cancelled()

    _run_async_rollout_scenario(
        probe_pool,
        OmegaConf.create({"runner": {"enable_decoupled_mode": True}}),
        _scenario,
    )


def test_async_runner_reuses_decoupled_evaluation_service_across_validations():
    rollout = Mock()
    rollout.ensure_evaluate_service.return_value = Mock(wait=Mock(return_value=None))
    env = Mock()
    env.evaluate.return_value = Mock(wait=Mock(return_value=[{}]))
    from testing_workers import build_local_embodied_runner

    runner = build_local_embodied_runner(
        AsyncEmbodiedRunner,
        OmegaConf.create(
            {
                "cluster": {},
                "rollout": {},
                "env": {},
                "actor": {"sync_weight_no_wait": False},
                "runner": {
                    "enable_decoupled_mode": True,
                    "max_epochs": 1,
                    "weight_sync_interval": 1,
                },
            }
        ),
        actor=None,
        rollout=rollout,
        env=env,
        reward=None,
    )
    runner.env_channel = Mock()
    runner.rollout_channel = Mock()

    with patch(
        "rlinf.runners.async_embodied_runner.compute_evaluate_metrics",
        return_value={},
    ):
        runner.evaluate()
        runner.evaluate()

    assert runner.rollout.ensure_evaluate_service.call_count == 2
    runner.rollout.evaluate.assert_not_called()


def test_multistep_rollout_decoupled_eval_service_stops_and_cancels_inflight_get(
    probe_pool,
):
    cfg = OmegaConf.create(
        {
            "runner": {"enable_decoupled_mode": True},
            "env": {"group_name": "EnvGroup"},
            "rollout": {"enable_offload": True, "rollout_queue_size": 1},
        }
    )

    async def _scenario(worker):
        route_key = ("eval_route",)
        plan = SimpleNamespace(entries=[SimpleNamespace(key=route_key)])

        class _PendingChannel:
            def __init__(self):
                self.futures = []

            def get(self, *, key, async_op=True):
                del key, async_op
                future = asyncio.get_running_loop().create_future()
                self.futures.append(future)
                return _HangingGet(future)

        orig_addr = worker._worker_address
        orig_mgr = worker._worker_manager
        worker._worker_address = SimpleNamespace(root_group_name="RolloutGroup")
        worker._worker_manager = None
        worker.eval_batch_size = 8
        worker.reload_model = Mock()
        worker.offload_model = Mock()
        channel = _PendingChannel()
        try:
            with (
                patch("rlinf.scheduler.decoupled_build_recv_plan", return_value=plan),
                patch("rlinf.scheduler.get_group_world_size", return_value=4),
            ):
                await worker.ensure_evaluate_service(channel, Mock())
                eval_task = worker._evaluate_task
                assert eval_task is not None and not eval_task.done()
                await asyncio.sleep(0)
                inflight_task = worker.decoupled_inflight_get_tasks[route_key]
                assert not inflight_task.done()

                await worker.stop_evaluate_service()
                await asyncio.sleep(0)

                assert worker._evaluate_task is None
                assert eval_task.cancelled()
                assert inflight_task.cancelled()
                assert worker.decoupled_inflight_get_tasks == {}
                worker.reload_model.assert_called_once()
                worker.offload_model.assert_called_once()
                await worker.stop_evaluate_service()
        finally:
            worker._worker_address = orig_addr
            worker._worker_manager = orig_mgr

    _run_rollout_scenario(probe_pool, cfg, _scenario, world_size=2)


def test_embodied_eval_runner_stops_decoupled_evaluation_service():
    from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner

    def _make_runner(env_error: Exception | None = None):
        rollout = Mock()
        rollout.ensure_evaluate_service.return_value = Mock(
            wait=Mock(return_value=None)
        )
        rollout.stop_evaluate_service.return_value = Mock(wait=Mock(return_value=None))
        env = Mock()
        env.evaluate.return_value = Mock(
            wait=Mock(side_effect=env_error)
            if env_error is not None
            else Mock(return_value=[{}])
        )
        env.execute_on.return_value.finalize_eval_results.return_value = Mock(
            wait=Mock(return_value=[None])
        )
        from testing_workers import build_local_embodied_runner

        runner = build_local_embodied_runner(
            EmbodiedEvalRunner,
            OmegaConf.create({"runner": {"enable_decoupled_mode": True}}),
            rollout=rollout,
            env=env,
            logger=Mock(),
        )
        runner.env_channel = Mock()
        runner.rollout_channel = Mock()
        return runner

    runner = _make_runner()
    with patch(
        "rlinf.runners.embodied_eval_runner.compute_evaluate_metrics",
        return_value={"success_once": 1.0},
    ):
        metrics = runner.evaluate()

    assert metrics == {"success_once": 1.0}
    runner.rollout.ensure_evaluate_service.assert_called_once_with(
        input_channel=runner.rollout_channel,
        output_channel=runner.env_channel,
    )
    runner.rollout.evaluate.assert_not_called()
    runner.rollout.stop_evaluate_service.assert_called_once_with()

    failing_runner = _make_runner(env_error=RuntimeError("env failed"))
    with pytest.raises(RuntimeError, match="env failed"):
        failing_runner.evaluate()
    failing_runner.rollout.stop_evaluate_service.assert_called_once_with()


def test_decoupled_rollout_workers_split_any_step_among_themselves():
    # 8 env workers with 50 chunk steps each feed 3 rollout workers.
    shares = [
        MultiStepRolloutWorker._decoupled_share(400, 3, rank) for rank in range(3)
    ]

    assert shares == [134, 133, 133]
    assert sum(shares) == 400


def test_decoupled_step_caps_receive_so_odd_shares_never_overshoot(probe_pool):
    cfg = OmegaConf.create(
        {
            "runner": {"enable_decoupled_mode": True},
            "env": {"group_name": "EnvGroup"},
            "rollout": {"rollout_queue_size": 2},
        }
    )

    async def _scenario(rollout):
        import rlinf.scheduler as scheduler_module
        from rlinf.envs.layout import EnvLayout

        items = [
            {
                "batch_index": f"{i}_0_train_policy",
                "batch": PolicyInput(
                    sources=[TrajectorySource(TrajectoryKey(0, 0, i % 8, 0, 0), 1)],
                    obs={"states": torch.zeros(1, 2)},
                    env_parts=[None],
                    request_sizes=[1],
                ),
            }
            for i in range(6)
        ]

        class _QueueChannel:
            def __init__(self):
                self.index = 0

            def get(self, key, async_op=True):
                del key, async_op
                loop = asyncio.get_running_loop()
                future = loop.create_future()
                future.set_result(items[self.index])
                self.index += 1
                return _HangingGet(future)

        plan = SimpleNamespace(entries=[SimpleNamespace(key=("route",))] * 2)
        orig_addr = rollout._worker_address
        orig_mgr = rollout._worker_manager
        rollout.train_layout = EnvLayout(
            OmegaConf.create(
                {
                    "env_type": "maniskill",
                    "total_num_envs": 8,
                    "rollout_epoch": 1,
                    "max_steps_per_rollout_epoch": 50,
                    "max_episode_steps": 50,
                    "auto_reset": True,
                    "ignore_terminations": False,
                }
            ),
            world_size=8,
            path="env.train",
        )
        rollout._worker_address = SimpleNamespace(root_group_name="RolloutGroup")
        rollout._worker_manager = None
        rollout.train_batch_size = 32
        rollout.decoupled_requests_per_step = 5
        rollout._serve_policy_inputs = Mock()
        channel = _QueueChannel()
        try:
            with (
                patch.object(scheduler_module, "get_group_world_size", lambda *_: 8),
                patch.object(
                    scheduler_module, "decoupled_build_recv_plan", lambda **_: plan
                ),
            ):
                await rollout._serve_decoupled_step(channel, None, None)
            batch_sizes = [
                len(call.args[0])
                for call in rollout._serve_policy_inputs.call_args_list
            ]
            assert batch_sizes == [2, 2, 1]
            assert channel.index == 5
            assert rollout._decoupled_step == 1
        finally:
            rollout._worker_address = orig_addr
            rollout._worker_manager = orig_mgr

    _run_rollout_scenario(probe_pool, cfg, _scenario, world_size=3, env_world_size=8)


def _make_decoupled_step_channel():
    from collections import deque

    def _req(step_id: int, env_rank: int, chunk_id: int):
        key = TrajectoryKey(step_id, 0, env_rank, 0, chunk_id)
        return PolicyInput(
            sources=[TrajectorySource(key=key, size=1)],
            obs={"states": torch.zeros(1, 2)},
            env_parts=[None],
            request_sizes=[1],
        )

    def _final(step_id: int, env_rank: int, chunk_id: int):
        part = EnvPart(
            sources=[
                TrajectorySource(
                    key=TrajectoryKey(step_id, 0, env_rank, 0, chunk_id), size=1
                )
            ],
            transition=EnvTransition(
                rewards=torch.ones(1, 1),
                dones=torch.zeros(1, 1, dtype=torch.bool),
                terminations=torch.zeros(1, 1, dtype=torch.bool),
                truncations=torch.zeros(1, 1, dtype=torch.bool),
            ),
            next_obs={"states": torch.zeros(1, 2)},
            requires_inference=False,
        )
        return PolicyInput(
            obs={"states": torch.zeros(1, 2)},
            env_parts=[part],
            request_sizes=[1],
            is_last=True,
        )

    class _KeyedQueueChannel:
        def __init__(self, initial):
            self.queues = {k: deque(v) for k, v in initial.items()}

        def get(self, key, async_op=True):
            del async_op
            loop = asyncio.get_running_loop()
            future = loop.create_future()
            future.set_result(self.queues[key].popleft())
            return _HangingGet(future)

    return _KeyedQueueChannel(
        {
            ("policy", step): [
                {"batch_index": "0_0_train_policy", "batch": _req(step, 0, 0)},
                {"batch_index": "0_0_train_policy", "batch": _final(step, 0, 0)},
                {"batch_index": "1_0_train_policy", "batch": _req(step, 1, 0)},
                {"batch_index": "1_0_train_policy", "batch": _req(step, 1, 1)},
                {"batch_index": "1_0_train_policy", "batch": _final(step, 1, 1)},
            ]
            for step in (0, 1)
        }
    )


def test_decoupled_two_rollout_ranks_isolate_steps_and_deliver_finals(probe_pool):
    cfg = OmegaConf.create(
        {
            "runner": {"enable_decoupled_mode": True},
            "env": {"group_name": "EnvGroup"},
            "rollout": {"rollout_queue_size": 1},
        }
    )

    async def _scenario(rollout):
        import rlinf.scheduler as scheduler_module
        from rlinf.envs.layout import EnvLayout

        channel = _make_decoupled_step_channel()
        layout = EnvLayout(
            OmegaConf.create(
                {
                    "envs": {
                        "fast": {"env_type": "maniskill", "total_num_envs": 1},
                        "slow": {"env_type": "maniskill", "total_num_envs": 1},
                    }
                }
            ),
            world_size=2,
            path="env.train",
        )
        served_by_step = {0: [], 1: []}
        finals_by_step = {0: [], 1: []}
        orig_addr = rollout._worker_address
        orig_mgr = rollout._worker_manager
        rollout._worker_address = SimpleNamespace(root_group_name="RolloutGroup")
        rollout._worker_manager = None
        rollout.train_layout = layout
        rollout.train_batch_size = 2
        rollout.staleness_threshold = 0
        rollout._serve_policy_inputs = lambda reqs, *a, **kw: served_by_step[
            rollout._decoupled_step
        ].extend(req.sources[0].key for req in reqs)
        rollout._publish_env_parts = lambda item, *a, **kw: finals_by_step[
            rollout._decoupled_step
        ].extend(part.sources[0].key for part in item.env_parts if part is not None)
        try:
            with (
                patch.object(scheduler_module, "get_group_world_size", lambda *_: 2),
                patch.object(
                    scheduler_module,
                    "decoupled_build_recv_plan",
                    lambda **kw: SimpleNamespace(
                        entries=[SimpleNamespace(key=("policy", kw["route_key"]))]
                    ),
                ),
            ):
                for step in (0, 1):
                    for rank, req_count in ((0, 3), (1, 2)):
                        rollout._rank = rank
                        rollout._decoupled_step = step
                        rollout.decoupled_requests_per_step = req_count
                        await rollout._serve_decoupled_step(channel, None, None)
                    assert len(channel.queues[("policy", step)]) == 0
                    if step == 0:
                        assert len(channel.queues[("policy", 1)]) == 5
            for step in (0, 1):
                assert set(served_by_step[step]) == {
                    TrajectoryKey(step, 0, 0, 0, 0),
                    TrajectoryKey(step, 0, 1, 0, 0),
                    TrajectoryKey(step, 0, 1, 0, 1),
                }
                assert set(finals_by_step[step]) == {
                    TrajectoryKey(step, 0, 0, 0, 0),
                    TrajectoryKey(step, 0, 1, 0, 1),
                }
        finally:
            rollout._worker_address = orig_addr
            rollout._worker_manager = orig_mgr

    _run_rollout_scenario(probe_pool, cfg, _scenario, world_size=2, env_world_size=2)


def test_decoupled_nonzero_resume_syncs_step_through_async_runners(probe_pool):
    from omegaconf import OmegaConf

    from rlinf.runners.async_embodied_runner import AsyncEmbodiedRunner
    from rlinf.runners.async_ppo_embodied_runner import AsyncPPOEmbodiedRunner

    class _StopRun(Exception):
        pass

    runner_cfg = OmegaConf.create(
        {
            "cluster": {},
            "rollout": {},
            "env": {},
            "actor": {"sync_weight_no_wait": False},
            "runner": {
                "max_epochs": 10,
                "weight_sync_interval": 1,
                "val_check_interval": -1,
            },
        }
    )
    from testing_workers import build_local_embodied_runner

    for runner_cls in (AsyncEmbodiedRunner, AsyncPPOEmbodiedRunner):
        runner = build_local_embodied_runner(
            runner_cls,
            runner_cfg,
            actor=SimpleNamespace(
                set_global_step=Mock(return_value=SimpleNamespace(wait=Mock()))
            ),
            rollout=SimpleNamespace(
                set_global_step=Mock(return_value=SimpleNamespace(wait=Mock()))
            ),
            env=SimpleNamespace(
                set_global_step=Mock(return_value=SimpleNamespace(wait=Mock())),
                shutdown=Mock(),
            ),
            metric_logger=SimpleNamespace(finish=Mock()),
            logger=SimpleNamespace(warning=Mock()),
        )
        runner.global_step = 7
        runner.update_rollout_weights = Mock(side_effect=_StopRun)
        with pytest.raises(_StopRun):
            runner.run()
        runner.rollout.set_global_step.assert_called_once_with(7)
        runner.env.set_global_step.assert_called_once_with(7)

    async def _scenario(rollout):
        import rlinf.scheduler as scheduler_module
        from rlinf.envs.layout import EnvLayout

        seen_route_keys = []

        def _plan(**kw):
            seen_route_keys.append(kw["route_key"])
            return SimpleNamespace(
                entries=[SimpleNamespace(key=("policy", kw["route_key"]))]
            )

        req7 = PolicyInput(
            sources=[TrajectorySource(TrajectoryKey(7, 0, 0, 0, 0), 1)],
            obs={"states": torch.zeros(1, 2)},
            env_parts=[None],
            request_sizes=[1],
        )

        class _Step7Channel:
            def get(self, key, async_op=True):
                del async_op
                assert key == ("policy", 7)
                loop = asyncio.get_running_loop()
                fut = loop.create_future()
                fut.set_result({"batch_index": "0_0_train_policy", "batch": req7})
                return _HangingGet(fut)

        orig_addr = rollout._worker_address
        orig_mgr = rollout._worker_manager
        rollout.train_layout = EnvLayout(OmegaConf.create({}), 1, "env.train")
        rollout.hf_model = SimpleNamespace()
        rollout._worker_address = SimpleNamespace(root_group_name="RolloutGroup")
        rollout._worker_manager = None
        rollout.train_batch_size = 1
        rollout.decoupled_requests_per_step = 1
        rollout._serve_policy_inputs = Mock()
        rollout.set_global_step(7)
        try:
            with (
                patch.object(scheduler_module, "get_group_world_size", lambda *_: 1),
                patch.object(scheduler_module, "decoupled_build_recv_plan", _plan),
            ):
                await rollout._serve_decoupled_step(_Step7Channel(), None, None)
            assert seen_route_keys == [7]
            assert rollout._decoupled_step == 8
        finally:
            rollout._worker_address = orig_addr
            rollout._worker_manager = orig_mgr

    _run_rollout_scenario(
        probe_pool,
        OmegaConf.create(
            {
                "runner": {"enable_decoupled_mode": True},
                "env": {"group_name": "EnvGroup"},
                "rollout": {"rollout_queue_size": 1},
            }
        ),
        _scenario,
    )


def test_dagger_beta_depends_on_each_requests_own_epoch(probe_pool):
    def _scenario(rollout):
        from rlinf.envs.layout import EnvLayout

        rollout.expert_model = object()
        rollout._dagger_sampling_params = {
            "init_beta": 0.5,
            "beta": 0.5,
            "beta_schedule": "exponential",
            "beta_min": 0.05,
            "beta_decay": 0.8,
        }
        rollout.train_layout = EnvLayout(
            OmegaConf.create(
                {
                    "envs": {
                        "fast": {
                            "env_type": "maniskill",
                            "total_num_envs": 1,
                            "rollout_epoch": 2,
                        },
                        "slow": {
                            "env_type": "maniskill",
                            "total_num_envs": 1,
                            "rollout_epoch": 1,
                        },
                    }
                }
            ),
            world_size=2,
            path="env.train",
        )
        fast_e1 = TrajectorySource(key=TrajectoryKey(0, 1, 0, 0, 0), size=1)
        slow_e0 = TrajectorySource(key=TrajectoryKey(0, 0, 1, 0, 0), size=1)
        assert rollout._dagger_beta_for_source(fast_e1) == pytest.approx(0.5 * 0.8**2)
        assert rollout._dagger_beta_for_source(slow_e0) == pytest.approx(0.5 * 0.8**1)

    _run_rollout_scenario(
        probe_pool,
        OmegaConf.create({"algorithm": {"loss_type": "embodied_dagger"}}),
        _scenario,
    )


def test_decoupled_policy_route_round_trip(probe_pool):
    async def _scenario(rollout):
        rollout.train_batch_size = 32
        rollout.batch_router = {"policy": ["stale"]}
        rollout.recv_from_and_record_batch_routes_with_timeout = AsyncMock(
            return_value=([_policy_input()], [8, 8])
        )
        rollout.send_to_recorded_batch_routes = Mock()

        [policy_input], split_sizes = await rollout._receive_decoupled_policy_inputs(
            None
        )
        source = torch.zeros(16, 4, requires_grad=True)
        output = source * 2
        rollout._send_actions(None, output, 0, split_sizes)

        assert policy_input.obs["states"].shape == (16, 4)
        rollout.recv_from_and_record_batch_routes_with_timeout.assert_awaited_once_with(
            group_name="EnvGroup",
            channel=None,
            route_key=None,
            tag="policy",
            batch_size=32,
            merge_fn=rollout._decompress_policy_inputs,
            infer_batch_size_fn=rollout._infer_policy_input_batch_size,
            timeout_time=0.02,
            recv_queue_size=0,
            max_items=None,
        )
        sent_output = rollout.send_to_recorded_batch_routes.call_args.kwargs["data"]
        assert torch.equal(sent_output, output)
        assert not sent_output.requires_grad
        assert sent_output.grad_fn is None
        rollout.send_to_recorded_batch_routes.assert_called_once_with(
            group_name="EnvGroup",
            channel=None,
            data=sent_output,
            tag="policy",
            split_fn=rollout._split_actions,
            split_sizes=[8, 8],
        )

    _run_rollout_scenario(
        probe_pool,
        OmegaConf.create(
            {
                "runner": {"enable_decoupled_mode": True},
                "env": {"group_name": "EnvGroup"},
                "rollout": {"rollout_queue_size": 0},
            }
        ),
        _scenario,
    )


class _HangingGet:
    def __init__(self, future: asyncio.Future):
        self._future = future

    async def async_wait(self):
        return await self._future


class _PartialGatherChannel:
    """First get is ready. Later gets stay pending until the test releases them."""

    def __init__(self):
        self.gets = 0
        self.futures: list[asyncio.Future] = []

    def get(self, key, async_op=True):
        del key, async_op
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        self.futures.append(future)
        self.gets += 1
        if self.gets == 1:
            future.set_result({"batch_index": "0_0_train_policy", "batch": {"n": 1}})
        return _HangingGet(future)


def test_decoupled_gather_returns_a_partial_batch_at_the_deadline(probe_pool):
    """A shard still in flight at the deadline is the next gather's first shard."""

    async def _scenario(rollout):
        route_key = ("route",)
        plan = SimpleNamespace(entries=[SimpleNamespace(key=route_key)] * 3)
        orig_addr = rollout._worker_address
        orig_mgr = rollout._worker_manager
        rollout._worker_address = SimpleNamespace(root_group_name="RolloutGroup")
        rollout._worker_manager = None
        channel = _PartialGatherChannel()

        async def _gather():
            return await asyncio.wait_for(
                rollout.recv_from_and_record_batch_routes_with_timeout(
                    "EnvGroup",
                    channel,
                    tag="policy",
                    batch_size=8,
                    merge_fn=lambda items: items,
                    infer_batch_size_fn=lambda item: 1,
                    timeout_time=0.05,
                    recv_queue_size=3,
                ),
                timeout=1.0,
            )

        try:
            with (
                patch("rlinf.scheduler.decoupled_build_recv_plan", return_value=plan),
                patch("rlinf.scheduler.get_group_world_size", return_value=2),
            ):
                started = time.monotonic()
                merged, sizes = await _gather()
                elapsed = time.monotonic() - started

                assert 0.03 <= elapsed < 1.0
                assert merged == [{"n": 1}]
                assert sizes == [1]
                assert channel.gets == 2
                assert rollout.batch_router["policy"] == ["0_0_train_policy"]

                async def _release_late_shard():
                    await asyncio.sleep(0.01)
                    channel.futures[1].set_result(
                        {"batch_index": "1_0_train_policy", "batch": {"n": 2}}
                    )

                release = asyncio.create_task(_release_late_shard())
                merged, sizes = await _gather()
                await release

                assert merged == [{"n": 2}]
                assert sizes == [1]
                assert channel.gets == 3
                assert rollout.batch_router["policy"] == [
                    "0_0_train_policy",
                    "1_0_train_policy",
                ]
                for future in channel.futures:
                    if not future.done():
                        future.set_result(
                            {"batch_index": "2_0_train_policy", "batch": {"n": 3}}
                        )
                await asyncio.sleep(0)
        finally:
            rollout._worker_address = orig_addr
            rollout._worker_manager = orig_mgr

    _run_rollout_scenario(
        probe_pool,
        OmegaConf.create({"runner": {"enable_decoupled_mode": True}}),
        _scenario,
        world_size=2,
    )


def test_env_uses_mode_qualified_decoupled_response_tag(probe_pool):
    async def _scenario(env):
        env.train_batch_size = 32
        expected_actions = torch.zeros(8, 4)
        received_calls: list[dict] = []

        class _PendingRecv:
            async def async_wait(self):
                return expected_actions

        def _record_recv_from(**kwargs):
            received_calls.append(kwargs)
            return _PendingRecv()

        env.recv_from = _record_recv_from
        actions = await env._recv_actions(None, stage_id=0)
        assert torch.equal(actions, expected_actions)
        assert received_calls == [
            {
                "group_name": "RolloutGroup",
                "channel": None,
                "tag": "train_policy",
                "route_key": None,
                "batch_size": 32,
                "merge_fn": env._merge_action_batches,
                "infer_batch_size_fn": env._infer_action_batch_size,
                "async_op": True,
                "decoupled_mode": True,
            }
        ]

    _run_env_scenario(
        probe_pool,
        OmegaConf.create(
            {
                "runner": {"enable_decoupled_mode": True},
                "rollout": {"group_name": "RolloutGroup"},
            }
        ),
        _scenario,
    )


def test_async_env_worker_stop_cancels_pending_action_receive(probe_pool):
    cfg = OmegaConf.create(
        {
            "runner": {"enable_decoupled_mode": True},
            "rollout": {"group_name": "RolloutGroup", "pipeline_stage_num": 1},
            "actor": {"model": {"num_action_chunks": 1}},
            "env": {
                "train": {
                    "total_num_envs": 4,
                    "max_steps_per_rollout_epoch": 1,
                    "rollout_epoch": 1,
                }
            },
        }
    )

    async def _scenario(worker):
        worker._bootstrap_and_send_train = Mock(
            return_value=[EnvOutput(obs={"states": torch.zeros(1, 4)})]
        )
        worker._build_env_transition = Mock(return_value=EnvTransition())
        worker._maybe_wait_env_delay = AsyncMock()

        entered = asyncio.Event()
        blocker = asyncio.Event()

        async def pending_wait():
            entered.set()
            await blocker.wait()

        worker.recv_from = Mock(return_value=SimpleNamespace(async_wait=pending_wait))

        interact_task = asyncio.create_task(
            worker.interact(Mock(), Mock(), None, Mock())
        )
        await asyncio.wait_for(entered.wait(), timeout=1.0)
        await worker.stop()
        await asyncio.wait_for(interact_task, timeout=1.0)

        assert worker._interact_task.cancelled()
        assert worker.recv_from.call_args.kwargs["async_op"] is True

    _run_async_env_scenario(probe_pool, cfg, _scenario)


def test_env_evaluate_uses_async_channel_receive(probe_pool):
    cfg = OmegaConf.create(
        {
            "runner": {"enable_decoupled_mode": True, "only_eval": True},
            "rollout": {"group_name": "RolloutGroup", "pipeline_stage_num": 1},
            "actor": {"model": {"num_action_chunks": 1}},
            "env": {
                "eval": {
                    "total_num_envs": 1,
                    "max_steps_per_rollout_epoch": 1,
                    "auto_reset": True,
                }
            },
        }
    )

    async def _scenario(env):
        env.eval_prev_done = [torch.zeros(1, dtype=torch.bool)]
        env.eval_env_list = [
            SimpleNamespace(
                is_start=False,
                reset=Mock(return_value=({"states": torch.zeros(1, 4)}, {})),
            )
        ]
        env.send_to = Mock()
        recv_work = Mock(wait=Mock(return_value=torch.zeros(1, 1, 4)))
        env.recv_from = Mock(return_value=recv_work)
        env.env_evaluate_step = Mock(
            return_value=(
                EnvOutput(obs={"states": torch.zeros(1, 4)}),
                {"return": torch.tensor([1.0])},
            )
        )
        env.finish_rollout = Mock()

        metrics = await env.evaluate(Mock(), Mock())

        assert env.recv_from.call_args.kwargs["async_op"] is True
        recv_work.wait.assert_called_once_with()
        assert torch.equal(metrics["return"], torch.tensor([1.0]))

    _run_env_scenario(probe_pool, cfg, _scenario)


def test_smooth_intervention_builds_external_input_without_policy_history():
    controller = SmoothInterveneController(
        stage_num=1,
        num_envs_per_stage=1,
        num_action_chunks=2,
        action_dim=3,
        enabled=True,
    )
    env = SimpleNamespace(get_hold_actions=lambda fallback=None: [[1.0, 2.0, 3.0]])

    policy_input = controller.build_external_policy_input(
        0, env=env, obs={"states": torch.zeros(1, 4)}
    )

    assert isinstance(policy_input, PolicyInput)
    assert not policy_input.requires_inference
    assert torch.equal(
        policy_input.external_actions,
        torch.tensor([[[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]]),
    )


def test_smooth_intervention_uses_env_control_state_when_available():
    """Let an environment define when its own controller still owns control."""
    controller = SmoothInterveneController(1, 1, 2, 3, enabled=True)
    env = SimpleNamespace(smooth_intervention_active=lambda: True)

    active = controller.on_chunk_done(
        0,
        torch.zeros((1, 2), dtype=torch.bool),
        torch.zeros(1, dtype=torch.bool),
        env=env,
    )
    terminal = controller.on_chunk_done(
        0,
        torch.zeros((1, 2), dtype=torch.bool),
        torch.ones(1, dtype=torch.bool),
        env=env,
    )

    assert active
    assert not terminal


def test_smooth_intervention_requires_online_lerobot_dagger():
    cfg = OmegaConf.create(
        {
            "actor": {"model": {"num_action_chunks": 2, "action_dim": 3}},
            "algorithm": {
                "loss_type": "ppo",
                "dagger": {"online_lerobot": {"enabled": True}},
            },
            "env": {
                "train": {
                    "smooth_intervene": True,
                    "env_type": "real",
                    "use_pico": True,
                    "use_spacemouse": False,
                }
            },
        }
    )

    with pytest.raises(ValueError, match="loss_type=embodied_dagger"):
        SmoothInterveneController.from_cfg(
            cfg,
            stage_num=1,
            enable_train=True,
            train_num_envs_per_stage=1,
        )


@pytest.mark.parametrize("wrapper", ["hg_dagger", "start_end"])
def test_smooth_intervention_requires_hg_dagger_for_so101_leader(wrapper):
    cfg = _config()
    cfg.algorithm.loss_type = "embodied_dagger"
    cfg.algorithm.dagger.online_lerobot.enabled = True
    cfg.env.train.smooth_intervene = True
    cfg.env.train.env_type = "real"
    cfg.env.train.teleop = [{"so101_leader": {"port": "/dev/unused"}}]
    cfg.env.train.so101_episode_wrapper = wrapper

    def controller():
        return SmoothInterveneController.from_cfg(
            cfg, stage_num=1, enable_train=True, train_num_envs_per_stage=1
        )

    if wrapper == "hg_dagger":
        assert controller().enabled
    else:
        with pytest.raises(ValueError, match="SO-101 leader requires"):
            controller()


def test_env_runs_its_own_actions_after_intervention_continues(probe_pool):
    cfg = OmegaConf.create(
        {
            "rollout": {"group_name": "rollout"},
            "algorithm": {"dagger": {"online_lerobot": {"enabled": True}}},
        }
    )

    async def _scenario(env):
        env.rollout_group_name = env.cfg.rollout.group_name
        env.train_num_envs_per_stage = 1
        env.train_batch_size = 1
        env.n_train_chunk_steps = 2
        env.enable_online_lerobot = True
        env._policy_input_split_fn = None
        env.env_list = [
            SimpleNamespace(get_hold_actions=lambda fallback=None: [[1.0, 2.0]])
        ]
        env.smooth_intervene = SmoothInterveneController(1, 1, 2, 2, enabled=True)
        env._build_env_transition = Mock(return_value=EnvTransition())
        env.send_to = Mock()
        env.recv_from = Mock(
            return_value=SimpleNamespace(
                async_wait=AsyncMock(return_value=torch.zeros(1, 2, 2))
            )
        )
        env_output = EnvOutput(
            obs={"states": torch.zeros(1, 4)},
            transition=EnvTransition(
                dones=torch.tensor([[False, False]]),
                intervene_flags=torch.tensor([[False, True]]),
            ),
        )
        hold_chunk = torch.tensor([[[1.0, 2.0], [1.0, 2.0]]])

        env._publish_step(Mock(), env_output, EnvTransition(), None, {}, 0, 0, 0)

        send = env.send_to.call_args.kwargs
        policy_input = send["data"]
        assert send["async_op"]
        assert not policy_input.requires_inference
        assert policy_input.env_parts[0] is not None
        assert policy_input.env_parts[0].next_obs is None
        assert torch.equal(policy_input.obs["states"], env_output.obs["states"])
        assert torch.equal(policy_input.external_actions, hold_chunk)
        assert torch.equal(await env._recv_actions(Mock(), 0), hold_chunk)
        env.recv_from.assert_not_called()
        await env._recv_actions(Mock(), 0)
        env.recv_from.assert_called_once()

    _run_env_scenario(probe_pool, cfg, _scenario)


def _terminal_env_output(reset_obs, terminal_obs, **transition):
    flags = {"dones": torch.ones(1, 1, dtype=torch.bool), **transition}
    return EnvOutput(
        obs={"states": reset_obs},
        final_obs={"states": terminal_obs},
        transition=EnvTransition(**flags),
    )


def test_env_sends_terminal_observation_only_as_a_boundary_override(probe_pool):
    def _scenario(env):
        env.train_num_envs_per_stage = 1
        env.n_train_chunk_steps = 2
        env.smooth_intervene = SmoothInterveneController(1, 1, 1, 4)
        env._build_env_transition = Mock(return_value=EnvTransition())
        env._send_policy_input = Mock()
        reset_obs = torch.zeros(1, 4)
        terminal_obs = torch.ones(1, 4)
        env_output = _terminal_env_output(reset_obs, terminal_obs)

        env._publish_step(Mock(), env_output, EnvTransition(), None, None, 0, 0, 0)

        policy_input = env._send_policy_input.call_args.args[1]
        assert torch.equal(policy_input.obs["states"], reset_obs)
        assert torch.equal(policy_input.env_parts[0].next_obs["states"], terminal_obs)
        assert policy_input.env_parts[0].requires_inference

    _run_env_scenario(probe_pool, OmegaConf.create({}), _scenario)


def _serve_one_source(rollout, *policy_inputs):
    """Wire ``rollout`` to serve one fixed-route source that sends ``policy_inputs``."""
    rollout.cfg = SimpleNamespace(env=SimpleNamespace(group_name="env"))
    rollout.train_layout = EnvLayout(OmegaConf.create({}), 1, "env.train")
    rollout.train_batch_size = 1
    rollout._source_budgets = Mock(return_value={0: {0: 1}})
    rollout.recv_from = Mock(
        side_effect=[
            SimpleNamespace(async_wait=AsyncMock(return_value=[policy_input]))
            for policy_input in policy_inputs
        ]
    )
    return rollout._serve_step


def test_rollout_completes_each_epoch_through_policy_inputs(probe_pool):
    cfg = OmegaConf.create(
        {
            "env": {"train": {"auto_reset": True}},
            "actor": {"model": {"model_type": "openpi"}},
        }
    )

    async def _scenario(rollout):
        rollout.n_train_chunk_steps = 2
        rollout.hf_model = SimpleNamespace(value_head=object())
        rollout.update_dagger_beta = Mock()
        rollout._send_actions = Mock()
        rollout._build_policy_output = Mock(
            side_effect=[
                PolicyOutput(forward_inputs={"states": torch.tensor([[1]])}),
                PolicyOutput(forward_inputs={"states": torch.tensor([[2]])}),
            ]
        )
        key0 = TrajectoryKey(0, 0, 0, 0, 0)
        key1 = TrajectoryKey(0, 0, 0, 0, 1)
        completion0 = EnvPart(
            sources=[TrajectorySource(key0, 1)],
            transition=EnvTransition(),
            next_obs={"states": torch.tensor([[2]])},
            requires_inference=False,
            initial_transition=EnvTransition(dones=torch.zeros(1, 1, dtype=torch.bool)),
        )
        completion1 = EnvPart(
            sources=[TrajectorySource(key1, 1)],
            transition=EnvTransition(),
            next_obs={"states": torch.tensor([[3]])},
            requires_inference=True,
        )
        policy_inputs = [
            PolicyInput(
                obs={"states": torch.tensor([[1]])},
                sources=[TrajectorySource(key0, 1)],
                env_parts=[None],
                request_sizes=[1],
            ),
            PolicyInput(
                obs={"states": torch.tensor([[2]])},
                sources=[TrajectorySource(key1, 1)],
                env_parts=[completion0],
                request_sizes=[1],
            ),
            PolicyInput(
                obs={"states": torch.tensor([[3]])},
                env_parts=[completion1],
                request_sizes=[1],
                is_last=True,
            ),
        ]
        rollout._predict_rollout_actions = Mock(
            side_effect=[
                (
                    torch.zeros(1, 1),
                    {"forward_inputs": {"states": torch.tensor([[1]])}},
                ),
                (
                    torch.zeros(1, 1),
                    {"forward_inputs": {"states": torch.tensor([[2]])}},
                ),
                (
                    torch.zeros(1, 1),
                    {
                        "forward_inputs": {"states": torch.tensor([[3]])},
                        "prev_values": torch.tensor([[4.0, 5.0]]),
                    },
                ),
            ]
        )
        rollout.predict = rollout._predict_rollout_actions
        actor_channel = Mock()
        serve_step = _serve_one_source(rollout, *policy_inputs)
        await serve_step(
            input_channel=Mock(),
            output_channel=Mock(),
            actor_channel=actor_channel,
        )
        parts = [call.args[0] for call in actor_channel.put.call_args_list]
        assert sum(isinstance(part, PolicyPart) for part in parts) == 2
        env_parts = [part for part in parts if isinstance(part, EnvPart)]
        assert len(env_parts) == 2
        assert env_parts[0].initial_transition is completion0.initial_transition
        assert env_parts[0].next_rlt_obs is None
        assert env_parts[0].next_obs is None
        assert torch.equal(env_parts[1].bootstrap_values, torch.tensor([[4.0]]))
        assert torch.equal(env_parts[1].final_prev_values, torch.tensor([[4.0, 5.0]]))
        assert rollout._predict_rollout_actions.call_count == 3

    _run_rollout_scenario(probe_pool, cfg, _scenario)


def test_rollout_runs_one_forward_pass_per_observation_format(probe_pool):
    def _scenario(rollout):
        rollout.train_layout = EnvLayout(OmegaConf.create({}), 3, "env.train")
        rollout._send_actions = Mock()
        rollout._publish_env_parts = Mock()
        rollout._build_policy_output = Mock(
            return_value=PolicyOutput(forward_inputs={})
        )
        batch_sizes = []

        def predict(obs, **kwargs):
            batch = next(iter(obs.values())).shape[0]
            batch_sizes.append(batch)
            return torch.full((batch, 1), float(obs["states"].shape[-1])), {}

        rollout.predict = Mock(side_effect=predict)
        requests = [
            PolicyInput(
                obs={"states": torch.zeros(batch, width)},
                sources=[TrajectorySource(TrajectoryKey(0, 0, rank, 0, 0), batch)],
                env_parts=[None],
                request_sizes=[batch],
            )
            for rank, (batch, width) in enumerate([(1, 2), (2, 3), (3, 2)])
        ]
        rollout._serve_policy_inputs(
            requests, Mock(), Mock(), stage_id=0, peer_ranks=[0, 1, 2]
        )
        assert sorted(batch_sizes) == [2, 4]
        actions = rollout._send_actions.call_args.args[1]
        assert actions.squeeze(-1).tolist() == [2.0, 3.0, 3.0, 2.0, 2.0, 2.0]

    _run_rollout_scenario(probe_pool, OmegaConf.create({}), _scenario)


def test_rollout_sends_different_action_widths_separately(probe_pool):
    def _scenario(rollout):
        rollout.train_layout = EnvLayout(OmegaConf.create({}), 2, "env.train")
        rollout._send_actions = Mock()
        rollout._publish_env_parts = Mock()
        rollout._build_policy_output = Mock(
            return_value=PolicyOutput(forward_inputs={})
        )

        def predict(obs, **kwargs):
            del kwargs
            states = obs["states"]
            return torch.zeros(states.shape[0], states.shape[-1]), {}

        rollout.predict = Mock(side_effect=predict)
        requests = [
            PolicyInput(
                obs={"states": torch.zeros(1, width)},
                sources=[TrajectorySource(TrajectoryKey(0, 0, rank, 0, 0), 1)],
                env_parts=[None],
                request_sizes=[1],
            )
            for rank, width in [(0, 7), (1, 14)]
        ]
        rollout._serve_policy_inputs(
            requests, Mock(), Mock(), stage_id=0, peer_ranks=[0, 1]
        )
        sent = [call.args[1].shape[-1] for call in rollout._send_actions.call_args_list]
        peers = [
            call.kwargs["peer_ranks"] for call in rollout._send_actions.call_args_list
        ]
        assert sent == [7, 14]
        assert peers == [[0], [1]]

    _run_rollout_scenario(probe_pool, OmegaConf.create({}), _scenario)


def test_rollout_passes_env_name_for_model_envs_and_isolates_passes(probe_pool):
    cfg = OmegaConf.create(
        {"actor": {"model": {"envs": {"libero": {}, "robolab": {}}}}}
    )

    def _scenario(rollout):
        rollout.train_layout = EnvLayout(
            OmegaConf.create(
                {
                    "envs": {
                        "libero": {"env_type": "libero", "total_num_envs": 1},
                        "robolab": {"env_type": "robolab", "total_num_envs": 1},
                    }
                }
            ),
            2,
            "env.train",
        )
        rollout._send_actions = Mock()
        rollout._publish_env_parts = Mock()
        rollout._build_policy_output = Mock(
            return_value=PolicyOutput(forward_inputs={})
        )
        calls = []
        rollout.predict = _record_predictions(calls)
        requests = [
            PolicyInput(
                obs={"states": torch.full((1, 8), float(rank))},
                sources=[TrajectorySource(TrajectoryKey(0, 0, rank, 0, 0), 1)],
                env_parts=[None],
                request_sizes=[1],
            )
            for rank in (0, 1)
        ]
        rollout._serve_policy_inputs(
            requests, Mock(), Mock(), stage_id=0, peer_ranks=[0, 1]
        )
        assert calls == [(1, {"env_name": "libero"}), (1, {"env_name": "robolab"})]

    _run_rollout_scenario(probe_pool, cfg, _scenario)


def _policy_field_layout(path: str) -> EnvLayout:
    """Env rank 0 hosts LIBERO with the model's action statistics, rank 1 ManiSkill with its own."""
    return EnvLayout(
        OmegaConf.create(
            {
                "envs": {
                    "libero": {"env_type": "libero", "total_num_envs": 1},
                    "maniskill": {
                        "env_type": "maniskill",
                        "total_num_envs": 1,
                        "unnorm_key": "bridge_orig",
                    },
                }
            }
        ),
        2,
        path,
    )


def _record_predictions(calls: list):
    """Act with each sample's first state and record each call's batch and policy fields."""

    def predict(obs, policy_kwargs=None, **kwargs):
        calls.append((obs["states"].shape[0], policy_kwargs))
        return obs["states"][:, :1].clone(), {}

    return Mock(side_effect=predict)


def test_rollout_keeps_envs_with_different_policy_fields_in_separate_forward_passes(
    probe_pool,
):
    def _scenario(rollout):
        rollout.train_layout = _policy_field_layout("env.train")
        rollout._send_actions = Mock()
        rollout._publish_env_parts = Mock()
        rollout._build_policy_output = Mock(
            return_value=PolicyOutput(forward_inputs={})
        )
        calls = []
        rollout.predict = _record_predictions(calls)
        requests = [
            PolicyInput(
                obs={"states": torch.full((batch, 2), float(rank))},
                sources=[TrajectorySource(TrajectoryKey(0, 0, rank, 0, 0), batch)],
                env_parts=[None],
                request_sizes=[batch],
            )
            for rank, batch in [(0, 1), (1, 2), (0, 3)]
        ]
        rollout._serve_policy_inputs(
            requests, Mock(), Mock(), stage_id=0, peer_ranks=[0, 1]
        )
        assert sorted(calls, key=lambda call: call[0]) == [
            (2, {"unnorm_key": "bridge_orig"}),
            (4, {}),
        ]
        actions = rollout._send_actions.call_args.args[1]
        assert actions.squeeze(-1).tolist() == [0.0, 1.0, 1.0, 0.0, 0.0, 0.0]

    _run_rollout_scenario(probe_pool, OmegaConf.create({}), _scenario)


def test_rollout_bootstraps_each_env_final_with_its_policy_fields(probe_pool):
    cfg = OmegaConf.create(
        {
            "env": {"group_name": "env"},
            "actor": {"model": {"model_type": "openvla_oft"}},
            "rollout": {"batch_bootstrap_inference": True},
        }
    )

    async def _scenario(rollout):
        rollout.train_layout = _policy_field_layout("env.train")
        rollout.train_batch_size = 2
        rollout._source_budgets = Mock(return_value={0: {0: 1, 1: 1}})
        calls = []
        rollout.predict = _record_predictions(calls)
        finals = [
            PolicyInput(
                obs={},
                env_parts=[
                    EnvPart(
                        sources=[TrajectorySource(TrajectoryKey(0, 0, rank, 0, 0), 1)],
                        transition=EnvTransition(),
                        next_obs={"states": torch.zeros(1, 2)},
                        requires_inference=True,
                    )
                ],
                request_sizes=[1],
                is_last=True,
            )
            for rank in (0, 1)
        ]
        rollout.recv_from = Mock(
            return_value=SimpleNamespace(async_wait=AsyncMock(return_value=finals))
        )
        await rollout._serve_step(Mock(), Mock(), Mock())
        assert sorted(calls, key=str) == [(1, {"unnorm_key": "bridge_orig"}), (1, {})]

    _run_rollout_scenario(probe_pool, cfg, _scenario)


class _StopServing(Exception):
    pass


def _eval_rollout_cfg(decoupled: bool):
    return OmegaConf.create(
        {
            "runner": {"enable_decoupled_mode": decoupled},
            "env": {"group_name": "env"},
            "rollout": {"enable_offload": False, "rollout_queue_size": 0},
        }
    )


def _setup_eval_rollout(rollout):
    rollout.eval_layout = _policy_field_layout("env.eval")
    rollout.eval_batch_size = 3


def _received(recv_kwargs: dict, shards: list[dict]) -> SimpleNamespace:
    """Stand in for ``recv_from``, which merges the peers' shards with ``merge_fn``."""
    return SimpleNamespace(
        async_wait=AsyncMock(return_value=recv_kwargs["merge_fn"](shards))
    )


def test_decoupled_eval_runs_one_forward_pass_per_env_policy_fields(probe_pool):
    async def _scenario(rollout):
        _setup_eval_rollout(rollout)
        calls = []
        rollout.predict = _record_predictions(calls)
        shards = [
            {"obs": {"states": torch.full((size, 2), float(rank))}}
            for rank, size in [(1, 1), (0, 2)]
        ]
        rollout.batch_router = {
            "rollout_results": [
                "1_0_eval_rollout_results",
                "0_0_eval_rollout_results",
            ]
        }
        rollout.recv_from_and_record_batch_routes_with_timeout = AsyncMock(
            side_effect=[(shards, [1, 2]), _StopServing()]
        )
        rollout.send_to_recorded_batch_routes = Mock()
        with pytest.raises(_StopServing):
            await rollout.evaluate(Mock(), Mock())
        assert calls == [(1, {"unnorm_key": "bridge_orig"}), (2, {})]
        sent = rollout.send_to_recorded_batch_routes.call_args.kwargs
        assert sent["data"].squeeze(-1).tolist() == [1.0, 0.0, 0.0]
        assert sent["split_sizes"] == [1, 2]

    _run_rollout_scenario(probe_pool, _eval_rollout_cfg(decoupled=True), _scenario)


def test_decoupled_rollout_and_eval_bucket_different_action_widths(probe_pool):
    async def _scenario(rollout):
        _setup_eval_rollout(rollout)
        rollout.train_layout = rollout.eval_layout
        rollout.model_cfg = SimpleNamespace(model_type="openpi")
        rollout._model_env_names = {"libero", "maniskill"}
        rollout.expert_model = None
        rollout.enable_dagger = False
        rollout.collect_transitions = False
        rollout.batch_bootstrap_inference = False
        rollout.value_only_bootstrap = False
        rollout._publish_env_parts = Mock()
        rollout._build_policy_output = lambda actions, result: PolicyOutput(
            forward_inputs={"action": actions}
        )

        def predict(obs, **kwargs):
            batch = obs["states"].shape[0]
            width = 7 if kwargs["policy_kwargs"].get("env_name") == "libero" else 14
            return torch.full((batch, 2, width), float(width)), {}

        rollout.predict = predict
        sent_calls: list[tuple[list[str], tuple[int, ...], list[int]]] = []

        def record_send(**kwargs):
            tag = kwargs["tag"]
            sent_calls.append(
                (
                    list(rollout.batch_router[tag]),
                    tuple(kwargs["data"].shape),
                    list(kwargs["split_sizes"]),
                )
            )
            rollout.batch_router[tag] = []

        rollout.send_to_recorded_batch_routes = Mock(side_effect=record_send)
        rollout.batch_router = {
            "policy": ["0_0_train_policy", "1_0_train_policy"],
            "rollout_results": [
                "1_0_eval_rollout_results",
                "0_0_eval_rollout_results",
            ],
        }
        requests = [
            PolicyInput(
                obs={"states": torch.zeros(2, 2)},
                sources=[TrajectorySource(TrajectoryKey(0, 0, rank, 0, 0), 2)],
                request_sizes=[2],
            )
            for rank in (0, 1)
        ]
        rollout._serve_policy_inputs(
            requests, Mock(), Mock(), stage_id=0, split_sizes=[2, 2], peer_ranks=None
        )
        assert rollout.batch_router["policy"] == []
        assert sent_calls == [
            (["0_0_train_policy"], (2, 2, 7), [2]),
            (["1_0_train_policy"], (2, 2, 14), [2]),
        ]

        sent_calls.clear()
        shards = [
            {"obs": {"states": torch.zeros(1, 2)}},
            {"obs": {"states": torch.zeros(2, 2)}},
        ]
        rollout.recv_from_and_record_batch_routes_with_timeout = AsyncMock(
            side_effect=[(shards, [1, 2]), _StopServing()]
        )
        with pytest.raises(_StopServing):
            await rollout.evaluate(Mock(), Mock())
        assert rollout.batch_router["rollout_results"] == []
        assert sent_calls == [
            (["1_0_eval_rollout_results"], (1, 2, 14), [1]),
            (["0_0_eval_rollout_results"], (2, 2, 7), [2]),
        ]

    _run_rollout_scenario(probe_pool, _eval_rollout_cfg(decoupled=True), _scenario)


def test_env_interact_step_forwards_valid_action_mask_uniformly(probe_pool):
    mask = torch.tensor(
        [[True, True, False, False], [True, True, True, True]], dtype=torch.bool
    )

    def _run(
        model_type: str,
        info_payload: dict,
        prev_logprobs: torch.Tensor,
        *,
        enable_online_lerobot: bool = False,
        env_name: str | None = None,
        model_action_dim: int = 7,
        model_envs: dict | None = None,
    ):
        train_cfg = OmegaConf.create(
            {
                "env_type": "libero",
                "auto_reset": False,
                "ignore_terminations": False,
            }
        )
        model_cfg = {
            "model_type": model_type,
            "num_action_chunks": 4,
            "action_dim": model_action_dim,
        }
        if model_envs is not None:
            model_cfg["envs"] = model_envs

        def _scenario(worker):
            worker.train_assignment = SimpleNamespace(name=env_name, cfg=train_cfg)
            worker.enable_online_lerobot = enable_online_lerobot
            worker.use_external_reward_model = False
            worker.env_list = [
                SimpleNamespace(
                    chunk_step=lambda actions: (
                        [{"states": torch.zeros(2, 8)}],
                        torch.zeros(2, 4),
                        torch.zeros(2, 4, dtype=torch.bool),
                        torch.zeros(2, 4, dtype=torch.bool),
                        [dict(info_payload)],
                    )
                )
            ]
            env_output, _, payload = worker.env_interact_step(
                torch.zeros(2, 4, 7), stage_id=0
            )
            step = TrajectoryStep.from_parts(
                PolicyPart(
                    sources=[TrajectorySource(TrajectoryKey(0, 0, 0, 0, 0), 2)],
                    obs={},
                    output=PolicyOutput(
                        prev_logprobs=prev_logprobs.clone(),
                        forward_inputs={"action": torch.zeros(2, 28)},
                    ),
                ),
                EnvPart(
                    sources=[TrajectorySource(TrajectoryKey(0, 0, 0, 0, 0), 2)],
                    transition=env_output.transition,
                ),
                rewards=torch.zeros(2, 4),
                collect_prev_infos=True,
                collect_transitions=False,
                enable_prefix=False,
                include_final_value=False,
            )
            return env_output, payload, step

        return _run_env_scenario(
            probe_pool,
            OmegaConf.create(
                {"env": {"train": train_cfg}, "actor": {"model": model_cfg}}
            ),
            _scenario,
        )

    out_oft, payload_oft, step_oft = _run(
        "openvla_oft",
        {"valid_action_mask": mask},
        torch.full((2, 28), -1.0),
        enable_online_lerobot=True,
    )
    assert torch.equal(out_oft.transition.valid_action_mask, mask)
    assert torch.equal(step_oft.valid_action_mask, mask)
    assert torch.equal(payload_oft["valid_action_mask"], mask)
    assert step_oft.prev_logprobs.sum().item() == -56.0

    for model_type in ("gr00t", "psi0"):
        out_3d, _, step_3d = _run(
            model_type, {"valid_action_mask": mask}, torch.full((2, 4, 7), -1.0)
        )
        assert torch.equal(out_3d.transition.valid_action_mask, mask)
        assert torch.equal(step_3d.valid_action_mask, mask)
        assert "valid_action_mask" not in step_3d.forward_inputs
        assert step_3d.prev_logprobs[0].sum().item() == -28.0
        assert step_3d.prev_logprobs[1].sum().item() == -28.0

    out_het, _, step_het = _run(
        "openpi",
        {"valid_action_mask": mask},
        torch.full((2, 4, 7), -1.0),
        env_name="libero",
        model_action_dim=14,
        model_envs={"libero": {"action_dim": 7}},
    )
    assert torch.equal(out_het.transition.valid_action_mask, mask)
    assert torch.equal(step_het.valid_action_mask, mask)


def test_env_action_dim_override_and_eval_strips_valid_action_mask(probe_pool):
    mask = torch.tensor(
        [[True, True, False, False], [True, True, True, True]], dtype=torch.bool
    )
    het_cfg = OmegaConf.create(
        {
            "actor": {
                "model": {
                    "model_type": "openpi",
                    "action_dim": 14,
                    "envs": {
                        "libero": {"action_dim": 7},
                        "robodojo": {"action_dim": 14},
                    },
                }
            }
        }
    )

    def _check_dims(worker):
        assert worker._env_action_dim("libero") == 7
        assert worker._env_action_dim("robodojo") == 14
        assert worker._env_action_dim("other") == 14
        assert worker._env_action_dim(None) == 14

    _run_env_scenario(probe_pool, het_cfg, _check_dims)

    eval_cfg = OmegaConf.create(
        {
            "env_type": "libero",
            "auto_reset": True,
            "ignore_terminations": False,
            "total_num_envs": 2,
        }
    )

    def _check_eval(worker):
        worker.eval_env_list = [
            SimpleNamespace(
                chunk_step=lambda actions: (
                    [{"states": torch.zeros(2, 8)}],
                    torch.zeros(2, 4),
                    torch.tensor(
                        [[False, True, False, False], [False, False, False, False]]
                    ),
                    torch.zeros(2, 4, dtype=torch.bool),
                    [
                        {
                            "valid_action_mask": mask,
                            "final_observation": {"states": torch.ones(2, 8)},
                            "final_info": {
                                "episode": {"return": torch.tensor([1.0, 0.0])}
                            },
                        }
                    ],
                )
            )
        ]
        eval_out, eval_info = worker.env_evaluate_step(torch.zeros(2, 4, 7), stage_id=0)
        assert "valid_action_mask" not in eval_out.env_infos
        assert eval_info["return"].tolist() == [1.0]

    _run_env_scenario(
        probe_pool,
        OmegaConf.create(
            {
                "runner": {"only_eval": True},
                "env": {"eval": eval_cfg},
                "rollout": {
                    "model": {
                        "model_type": "openpi",
                        "num_action_chunks": 4,
                        "action_dim": 7,
                    }
                },
            }
        ),
        _check_eval,
    )


def test_env_transition_and_trajectory_align_mid_chunk_bootstrap_and_valid_mask():
    # Mid-chunk termination (slot 1 of 4) and mid-chunk truncation (slot 2 of 4).
    transition = EnvTransition(
        rewards=torch.tensor(
            [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.5, 0.0]], dtype=torch.float32
        ),
        dones=torch.tensor([[False, True, False, False], [False, False, True, False]]),
        terminations=torch.tensor(
            [[False, True, False, False], [False, False, False, False]]
        ),
        truncations=torch.tensor(
            [[False, False, False, False], [False, False, True, False]]
        ),
        valid_action_mask=torch.tensor(
            [[True, True, False, False], [True, True, True, False]]
        ),
    )
    bootstrap = torch.tensor([[2.0], [4.0]])

    # bootstrap_type="always" bootstraps both envs on their respective finishing slots.
    always_rewards = transition.compute_rewards(
        bootstrap_values=bootstrap,
        env_reward_weight=1.0,
        reward_weight=1.0,
        reward_scale=1.0,
        auto_reset=True,
        bootstrap_type="always",
        gamma=0.5,
    )
    torch.testing.assert_close(
        always_rewards,
        torch.tensor([[0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 2.5, 0.0]]),
    )

    # bootstrap_type="standard" bootstraps only the truncated env on slot 2.
    standard_rewards = transition.compute_rewards(
        bootstrap_values=bootstrap,
        env_reward_weight=1.0,
        reward_weight=1.0,
        reward_scale=1.0,
        auto_reset=True,
        bootstrap_type="standard",
        gamma=0.5,
    )
    torch.testing.assert_close(
        standard_rewards,
        torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 2.5, 0.0]]),
    )

    # Partial valid_action_mask fills missing fragments/steps/trajectories with all-True,
    # including online LeRobot episode_data and multi-epoch reward-less Trajectory.to_batch.
    full_transition = EnvTransition(
        rewards=torch.zeros(1, 4),
        dones=torch.zeros(1, 4, dtype=torch.bool),
        terminations=torch.zeros(1, 4, dtype=torch.bool),
        truncations=torch.zeros(1, 4, dtype=torch.bool),
        valid_action_mask=None,
        episode_data={
            "chunk_actions": np.zeros((1, 4, 2), dtype=np.float32),
            "initial_observation": {"states": torch.zeros(1, 1)},
            "obs_list": [{"states": torch.zeros(1, 1)}],
            "terminations": torch.zeros(1, 4, dtype=torch.bool),
            "truncations": torch.zeros(1, 4, dtype=torch.bool),
            "infos_list": [{}],
            "valid_action_mask": None,
        },
    )
    masked_fragment = transition.split([1, 1])[0]
    masked_fragment.episode_data = {
        "chunk_actions": np.zeros((1, 4, 2), dtype=np.float32),
        "initial_observation": {"states": torch.zeros(1, 1)},
        "obs_list": [{"states": torch.zeros(1, 1)}],
        "terminations": masked_fragment.terminations,
        "truncations": masked_fragment.truncations,
        "infos_list": [{}],
        "valid_action_mask": masked_fragment.valid_action_mask,
    }
    merged = EnvTransition.merge([full_transition, masked_fragment])
    assert merged.valid_action_mask.tolist() == [
        [True, True, True, True],
        [True, True, False, False],
    ]
    assert merged.episode_data["valid_action_mask"].tolist() == [
        [True, True, True, True],
        [True, True, False, False],
    ]

    step0 = TrajectoryStep(
        actions=torch.zeros(2, 4),
        rewards=always_rewards,
        dones=transition.dones,
        initial_dones=torch.zeros(2, 4, dtype=torch.bool),
        valid_action_mask=transition.valid_action_mask,
    )
    step1 = TrajectoryStep(
        actions=torch.zeros(2, 4),
        rewards=torch.zeros(2, 4),
        dones=torch.zeros(2, 4, dtype=torch.bool),
        valid_action_mask=None,
    )
    traj_masked = Trajectory.from_steps([step0, step1])
    assert traj_masked.valid_action_mask.shape == (2, 2, 4)
    assert traj_masked.valid_action_mask[1].all()

    traj_unmasked = Trajectory.from_steps(
        [
            TrajectoryStep(
                actions=torch.zeros(1, 4),
                rewards=torch.zeros(1, 4),
                dones=torch.zeros(1, 4, dtype=torch.bool),
                initial_dones=torch.zeros(1, 4, dtype=torch.bool),
            ),
            TrajectoryStep(
                actions=torch.zeros(1, 4),
                rewards=torch.zeros(1, 4),
                dones=torch.zeros(1, 4, dtype=torch.bool),
            ),
        ]
    )
    assert traj_unmasked.valid_action_mask is None

    # Multi-epoch (rollout_epoch=2) reward-less trajectories: dones has 2 extra initial_dones
    # rows (T=6 vs dones len 8), so to_batch must derive time dim from template mask.
    tr_multi_masked = Trajectory(
        dones=torch.zeros(8, 2, 4, dtype=torch.bool),
        valid_action_mask=torch.tensor(
            [[[True, True, False, False], [True, True, True, True]]] * 6,
            dtype=torch.bool,
        ),
    )
    tr_multi_unmasked = Trajectory(
        dones=torch.zeros(8, 1, 4, dtype=torch.bool),
        valid_action_mask=None,
    )
    multi_batch = Trajectory.to_batch([tr_multi_masked, tr_multi_unmasked])
    assert multi_batch["valid_action_mask"].shape == (6, 3, 4)
    assert multi_batch["valid_action_mask"][:, 2, :].all()
    batch = Trajectory.to_batch([traj_unmasked, traj_masked])
    assert batch["valid_action_mask"].shape == (2, 3, 4)
    assert batch["valid_action_mask"][:, 0].all()
    assert torch.equal(batch["valid_action_mask"][:, 1:], traj_masked.valid_action_mask)


def test_eval_receives_envs_with_different_policy_fields_separately(probe_pool):
    async def _scenario(rollout):
        _setup_eval_rollout(rollout)
        calls = []
        rollout.predict = _record_predictions(calls)
        rollout._source_budgets = Mock(return_value={0: {0: 1, 1: 1}})
        rollout.recv_from = Mock(
            side_effect=lambda **kwargs: _received(
                kwargs,
                [
                    {"obs": {"states": torch.zeros(1, 2)}, "eval_epoch_done": False}
                    for _ in kwargs["peer_ranks"]
                ],
            )
        )
        rollout.send_to = Mock()
        await rollout.evaluate(Mock(), Mock())
        received = [
            call.kwargs["peer_ranks"] for call in rollout.recv_from.call_args_list
        ]
        sent = [call.kwargs["peer_ranks"] for call in rollout.send_to.call_args_list]
        assert received == sent == [[0], [1]]
        assert [policy_kwargs for _, policy_kwargs in calls] == [
            {},
            {"unnorm_key": "bridge_orig"},
        ]

    _run_rollout_scenario(probe_pool, _eval_rollout_cfg(decoupled=False), _scenario)


def test_eval_runs_one_forward_pass_per_observation_format(probe_pool):
    async def _scenario(rollout):
        _setup_eval_rollout(rollout)
        rollout.eval_layout = EnvLayout(
            OmegaConf.create(
                {
                    "envs": {
                        "libero": {"env_type": "libero", "total_num_envs": 1},
                        "maniskill": {"env_type": "maniskill", "total_num_envs": 1},
                    }
                }
            ),
            2,
            "env.eval",
        )
        rollout._source_budgets = Mock(return_value={0: {0: 1, 1: 1}})
        calls = []
        rollout.predict = _record_predictions(calls)
        shards = [
            {
                "obs": {"states": torch.full((1, dim), float(rank))},
                "eval_epoch_done": False,
            }
            for rank, dim in [(0, 2), (1, 3)]
        ]
        rollout.recv_from = Mock(side_effect=lambda **kwargs: _received(kwargs, shards))
        rollout.send_to = Mock()
        await rollout.evaluate(Mock(), Mock())
        assert rollout.recv_from.call_args.kwargs["peer_ranks"] == [0, 1]
        assert calls == [(1, {}), (1, {})]
        sent = rollout.send_to.call_args.kwargs
        assert sent["data"].squeeze(-1).tolist() == [0.0, 1.0]
        assert sent["peer_ranks"] == [0, 1]

    _run_rollout_scenario(probe_pool, _eval_rollout_cfg(decoupled=False), _scenario)


def test_eval_skips_the_rest_of_an_epoch_an_env_worker_ended_early(probe_pool):
    async def _scenario(rollout):
        _setup_eval_rollout(rollout)
        rollout.eval_layout = EnvLayout(
            OmegaConf.create({"max_steps_per_rollout_epoch": 4}), 1, "env.eval"
        )
        rollout.model_cfg = SimpleNamespace(num_action_chunks=1)
        rollout._source_budgets = Mock(return_value={0: {0: 8}})
        calls = []
        rollout.predict = _record_predictions(calls)
        done_flags = [False, False, True, False, False, False, False]
        flags = iter(done_flags)
        rollout.recv_from = Mock(
            side_effect=lambda **kwargs: _received(
                kwargs,
                [
                    {
                        "obs": {"states": torch.zeros(1, 2)},
                        "eval_epoch_done": next(flags),
                    }
                ],
            )
        )
        rollout.send_to = Mock()
        await rollout.evaluate(Mock(), Mock())
        assert rollout.recv_from.call_count == len(done_flags)
        assert rollout.send_to.call_count == len(calls) == 6

    _run_rollout_scenario(probe_pool, _eval_rollout_cfg(decoupled=False), _scenario)


def test_rollout_routes_external_input_without_model_inference(probe_pool):
    async def _scenario(rollout):
        rollout.n_train_chunk_steps = 2
        rollout.hf_model = SimpleNamespace(value_head=object())
        rollout.update_dagger_beta = Mock()
        rollout._send_actions = Mock()
        rollout._build_policy_output = Mock(
            return_value=PolicyOutput(forward_inputs={"action": torch.ones(1, 6)})
        )
        key0 = TrajectoryKey(0, 0, 0, 0, 0)
        key1 = TrajectoryKey(0, 0, 0, 0, 1)
        completion0 = EnvPart(
            sources=[TrajectorySource(key0, 1)],
            transition=EnvTransition(),
            next_obs={"states": torch.ones(1, 4)},
            requires_inference=False,
        )
        completion1 = EnvPart(
            sources=[TrajectorySource(key1, 1)],
            transition=EnvTransition(),
            next_obs={"states": torch.ones(1, 4)},
            requires_inference=False,
        )
        dummy_actions = torch.full((1, 2, 3), 2.0)
        policy_inputs = [
            PolicyInput(
                obs={"states": torch.zeros(1, 4)},
                sources=[TrajectorySource(key0, 1)],
                env_parts=[None],
                request_sizes=[1],
            ),
            PolicyInput(
                obs={"states": torch.ones(1, 4)},
                external_actions=dummy_actions,
                sources=[TrajectorySource(key1, 1)],
                env_parts=[completion0],
                request_sizes=[1],
            ),
            PolicyInput(
                obs={"states": torch.ones(1, 4)},
                env_parts=[completion1],
                request_sizes=[1],
                is_last=True,
            ),
        ]
        rollout._predict_rollout_actions = Mock(
            return_value=(
                torch.ones(1, 2, 3),
                {"forward_inputs": {"action": torch.ones(1, 6)}},
            )
        )
        actor_channel = Mock()
        serve_step = _serve_one_source(rollout, *policy_inputs)
        await serve_step(Mock(), Mock(), actor_channel)
        parts = [call.args[0] for call in actor_channel.put.call_args_list]
        inferred_parts = [
            part for part in parts if isinstance(part, PolicyPart) and part.inferred
        ]
        assert len(inferred_parts) == 1
        external_part = next(
            part for part in parts if isinstance(part, PolicyPart) and not part.inferred
        )
        assert torch.equal(external_part.external_actions, dummy_actions)
        assert rollout._predict_rollout_actions.call_count == 1
        rollout._send_actions.assert_called_once()

    _run_rollout_scenario(
        probe_pool,
        OmegaConf.create({"env": {"train": {"auto_reset": True}}}),
        _scenario,
    )


def test_decoupled_final_completion_sends_final_on_step_route(probe_pool):
    cfg = OmegaConf.create(
        {
            "runner": {"enable_decoupled_mode": True},
            "rollout": {
                "group_name": "RolloutGroup",
                "collect_final_values": False,
            },
        }
    )

    def _scenario(env):
        env._trajectory_step = 3
        env.train_num_envs_per_stage = 1
        env.n_train_chunk_steps = 1
        env.rollout_group_name = env.cfg.rollout.group_name
        env.train_batch_size = 1
        env._policy_input_split_fn = None
        env.smooth_intervene = SmoothInterveneController(1, 1, 1, 4)
        env._build_env_transition = Mock(return_value=EnvTransition())
        env.send_to = Mock()
        env_output = EnvOutput(obs={"states": torch.zeros(1, 4)})
        completion = env._publish_step(
            rollout_channel=Mock(),
            env_output=env_output,
            initial_transition=EnvTransition(),
            reward_model_output=None,
            chunk_step_data=None,
            epoch_id=0,
            chunk_id=0,
            stage_id=0,
        )
        assert completion is None
        env.send_to.assert_called_once()
        kwargs = env.send_to.call_args.kwargs
        assert kwargs["route_key"] == 3
        assert kwargs["decoupled_mode"] is True
        policy_input = kwargs["data"]
        assert policy_input.is_last is True
        assert len(policy_input.env_parts) == 1
        assert policy_input.env_parts[0].initial_transition is not None

    _run_env_scenario(probe_pool, cfg, _scenario)


@pytest.mark.parametrize("chunked", [False, True])
def test_reward_request_forwards_done_masks_and_final_info(probe_pool, chunked):
    def _scenario(worker, is_chunked=chunked):
        worker.train_batch_size = 2
        worker.send_to = Mock()
        worker.recv_from = Mock()
        done = torch.tensor([True, False])
        valid = torch.tensor([False, True])
        dones = (
            torch.stack([done, torch.zeros_like(done)], dim=-1) if is_chunked else done
        )
        env_output = EnvOutput(
            obs={"states": torch.zeros(2, 1)},
            transition=EnvTransition(dones=dones),
            env_infos={"final_info": {"success": done}, "_final_info": valid},
        )
        worker.get_reward_model_output(env_output, Mock(), Mock())
        payload = worker.send_to.call_args.kwargs["data"]
        assert torch.equal(payload["dones"], done)
        assert torch.equal(payload["env_infos"]["_final_info"], valid)
        assert torch.equal(payload["env_infos"]["final_info"]["success"], done)

    _run_env_scenario(
        probe_pool,
        OmegaConf.create(
            {"reward": {"group_name": "reward", "reward_mode": "per_step"}}
        ),
        _scenario,
    )


def test_env_closes_reward_stream_with_final_chunk(probe_pool):
    cfg = OmegaConf.create(
        {
            "env": {
                "train": {
                    "total_num_envs": 1,
                    "rollout_epoch": 2,
                    "max_steps_per_rollout_epoch": 2,
                    "auto_reset": True,
                    "ignore_terminations": False,
                }
            },
            "actor": {"model": {"num_action_chunks": 1}},
        }
    )

    async def _scenario(env):
        env.env_list = [SimpleNamespace()]
        env._bootstrap_and_send_train = Mock(
            return_value=[EnvOutput(obs={"states": torch.zeros(1, 4)})]
        )
        env._maybe_wait_env_delay = AsyncMock()
        env._recv_actions = AsyncMock(return_value=torch.zeros(1, 4))
        env.smooth_intervene = SmoothInterveneController(1, 1, 2, 4)
        env.env_interact_step = Mock(
            return_value=(
                EnvOutput(
                    obs={"states": torch.zeros(1, 4)},
                    transition=EnvTransition(rewards=torch.zeros(1, 1)),
                ),
                {},
                {},
            )
        )
        env.get_reward_model_output = Mock(return_value=torch.zeros(1, 1))
        env._publish_step = Mock()
        env.record_env_metrics = Mock()
        env.store_last_obs_and_intervened_info = Mock()
        env.finish_rollout = Mock()
        await env._run_interact_once(
            input_channel=Mock(),
            rollout_channel=Mock(),
            reward_channel=Mock(),
            cooperative_yield=False,
        )
        assert env.get_reward_model_output.call_count == 4
        assert [
            call.kwargs["last_run"]
            for call in env.get_reward_model_output.call_args_list
        ] == [False, False, False, True]

    _run_env_scenario(probe_pool, cfg, _scenario)


def test_smooth_intervention_holds_at_the_last_commanded_step():
    controller = SmoothInterveneController(
        stage_num=1,
        num_envs_per_stage=1,
        num_action_chunks=2,
        action_dim=3,
        enabled=True,
    )
    seen = []

    def get_hold_actions(fallback=None):
        seen.append(fallback)
        return [[1.0, 2.0, 3.0]]

    env = SimpleNamespace(get_hold_actions=get_hold_actions)
    controller.remember_actions(0, torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]))

    controller.build_external_policy_input(
        0, env=env, obs={"states": torch.zeros(1, 4)}
    )

    # The wrapper receives the final step of the chunk that was just executed,
    # so it can hold that pose instead of snapping back to its own default.
    assert len(seen) == 1
    assert seen[0].tolist() == [[4.0, 5.0, 6.0]]


@pytest.mark.parametrize("early_stop", [False, True])
def test_rollout_merges_episode_boundaries_and_eval_early_stop(probe_pool, early_stop):
    def _scenario(rollout):
        dones = torch.tensor([[False, True]])
        batches = [
            {"obs": {"states": torch.zeros(1, 4)}, "dones": dones},
            {
                "obs": {"states": torch.ones(1, 4)},
                "eval_epoch_done": early_stop,
            },
        ]

        merged = rollout._merge_obs_batches(batches)

        torch.testing.assert_close(
            merged["obs"]["states"],
            torch.cat([batch["obs"]["states"] for batch in batches]),
        )
        torch.testing.assert_close(merged["dones"], torch.tensor([True, False]))
        assert merged["eval_epoch_done"] is early_stop

    _run_rollout_scenario(probe_pool, None, _scenario)


@pytest.mark.parametrize("value_only", [False, True])
def test_rollout_runs_requested_terminal_inference_without_a_value_head(
    probe_pool, value_only
):
    cfg = OmegaConf.create(
        {
            "actor": {"model": {"model_type": "openpi"}},
            "rollout": {"value_only_bootstrap": value_only},
        }
    )

    def _scenario(rollout):
        rollout.hf_model = SimpleNamespace()
        rollout.predict = Mock(
            return_value=(
                torch.zeros(1, 1),
                {
                    "prev_values": torch.zeros(1, 1),
                    "forward_inputs": {"states": torch.ones(1, 1)},
                },
            )
        )
        actor_channel = Mock()
        completion = EnvPart(
            sources=[TrajectorySource(TrajectoryKey(0, 0, 0, 0, 0), 1)],
            transition=EnvTransition(),
            next_obs={"states": torch.zeros(1, 4)},
            requires_inference=True,
        )
        rollout._publish_env_part(completion, None, None, actor_channel)
        rollout.predict.assert_called_once_with(
            completion.next_obs, mode="train", policy_kwargs=None, dagger_beta=None
        )
        part = actor_channel.put.call_args.args[0]
        assert torch.equal(part.bootstrap_values, torch.zeros(1, 1))
        assert torch.equal(part.final_prev_values, torch.zeros(1, 1))
        assert part.next_rlt_obs is None
        assert part.next_obs is None

    _run_rollout_scenario(probe_pool, cfg, _scenario)


def test_rollout_reuses_policy_obs_for_transition_next_obs(probe_pool):
    def _scenario(rollout):
        actor_channel = Mock()
        policy_obs = {"states": torch.ones(1, 4)}
        completion = EnvPart(
            sources=[TrajectorySource(TrajectoryKey(0, 0, 0, 0, 0), 1)],
            transition=EnvTransition(),
        )
        rollout._publish_env_part(
            completion,
            policy_obs,
            {"unused": torch.ones(1, 1)},
            actor_channel,
        )
        part = actor_channel.put.call_args.args[0]
        assert part.next_obs is policy_obs
        assert part.next_rlt_obs is None

    _run_rollout_scenario(
        probe_pool,
        OmegaConf.create({"rollout": {"collect_transitions": True}}),
        _scenario,
    )


@pytest.mark.parametrize("prefix", [False, True])
def test_rollout_keeps_feature_observations_for_rlt_and_prefix(probe_pool, prefix):
    cfg = OmegaConf.create(
        {
            "algorithm": {"loss_type": "prefix_off_policy" if prefix else "rlt_ac"},
            "rollout": {"collect_transitions": True},
        }
    )

    def _scenario(rollout):
        actor_channel = Mock()
        key = TrajectoryKey(0, 0, 0, 0, 0)
        policy_input = PolicyInput(
            obs={"states": torch.zeros(1, 4)},
            env_parts=[
                EnvPart(
                    sources=[TrajectorySource(key, 1)],
                    transition=EnvTransition(),
                )
            ],
            request_sizes=[1],
        )
        forward_inputs = {
            "rlt_transition_z_rl": torch.ones(1, 2),
            "rlt_transition_proprio": torch.ones(1, 3),
            "rlt_transition_ref_chunk": torch.ones(1, 4),
            "unrelated": torch.ones(1, 8),
        }
        rollout._publish_env_parts(policy_input, forward_inputs, actor_channel)
        part = actor_channel.put.call_args.args[0]
        assert part.next_obs is None
        assert torch.equal(
            part.next_rlt_obs["z_rl"],
            forward_inputs["rlt_transition_z_rl"],
        )
        assert set(part.next_rlt_obs) == {"z_rl", "proprio", "ref_chunk"}

    _run_rollout_scenario(probe_pool, cfg, _scenario)


@pytest.mark.parametrize("batch_bootstrap", [False, True])
def test_rollout_terminal_values_preserve_observations_and_routes(
    probe_pool, batch_bootstrap
):
    cfg = OmegaConf.create(
        {
            "actor": {"model": {"model_type": "openvla"}},
            "env": {"train": {"auto_reset": True}},
            "rollout": {
                "batch_bootstrap_inference": batch_bootstrap,
                "value_only_bootstrap": True,
                "collect_transitions": True,
            },
        }
    )

    async def _scenario(rollout):
        rollout.n_train_chunk_steps = 0
        rollout.update_dagger_beta = lambda: None

        class ValuePolicy:
            value_head = object()

            def predict_value_batch(self, env_obs):
                return env_obs["states"][:, :1].float() * 2

        rollout.hf_model = ValuePolicy()
        sizes = [1, 1, 2]
        keys = [TrajectoryKey(0, rank, 0, 0, 1) for rank in range(3)]
        sources = [TrajectorySource(key, size) for key, size in zip(keys, sizes)]
        parts = [
            EnvPart(
                sources=[sources[0]],
                transition=EnvTransition(
                    truncations=torch.ones(1, 1, dtype=torch.bool)
                ),
                next_obs={"states": torch.tensor([[9]])},
                requires_inference=True,
            ),
            EnvPart(sources=[sources[1]], transition=EnvTransition()),
            EnvPart(
                sources=[sources[2]],
                transition=EnvTransition(),
                requires_inference=True,
            ),
        ]
        request = PolicyInput(
            obs={"states": torch.tensor([[0], [1], [2], [3]])},
            env_parts=parts,
            request_sizes=sizes,
            is_last=True,
        )

        class ActorChannel:
            def __init__(self):
                self.parts = []

            def put(self, item, *, async_op):
                self.parts.append(item)

        actor_channel = ActorChannel()
        serve_step = _serve_one_source(rollout, request)
        await serve_step(Mock(), Mock(), actor_channel)

        completed = actor_channel.parts
        assert [part.sources for part in completed] == [[source] for source in sources]
        assert all(not part.requires_inference for part in completed)
        assert completed[0].transition is parts[0].transition
        assert completed[0].next_obs["states"].tolist() == [[9]]
        assert completed[0].bootstrap_values.tolist() == [[18.0]]
        assert completed[1].bootstrap_values is None
        assert completed[1].next_obs["states"].tolist() == [[1]]
        assert completed[2].next_obs["states"].tolist() == [[2], [3]]
        assert completed[2].final_prev_values.tolist() == [[4.0], [6.0]]

    _run_rollout_scenario(probe_pool, cfg, _scenario)


@pytest.mark.parametrize("use_chat_template", [False, True])
def test_vlm_trend_sft_uses_inference_prefix_without_trailing_assistant(
    tmp_path, monkeypatch, use_chat_template
):
    """VLMTrendRewardSFTDataset aligns SFT prompt-mask boundary with inference prefix."""
    import json

    from rlinf.data.datasets.vlm import vlm_trend_reward as vlm_trend_mod
    from rlinf.data.datasets.vlm.vlm_trend_reward import VLMTrendRewardSFTDataset

    class _Processor:
        video_token = "<|video_pad|>"
        assistant_prefix = "<|im_start|>assistant\n"

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert not tokenize
            text = "".join(
                f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
                for msg in messages
            )
            return text + self.assistant_prefix if add_generation_prompt else text

        def __call__(self, *, text, **kwargs):
            del kwargs
            input_ids = torch.tensor([[ord(char) for char in text[0]]])
            return {
                "input_ids": input_ids,
                "attention_mask": torch.ones_like(input_ids),
            }

    processor = _Processor()
    monkeypatch.setattr(
        vlm_trend_mod.AutoProcessor,
        "from_pretrained",
        classmethod(lambda cls, *_a, **_kw: processor),
    )

    data_file = tmp_path / "vlm_trend.jsonl"
    data_file.write_text(
        json.dumps(
            {
                "question": "Did the robot finish?",
                "answer": "Yes",
                "full_video": "full.mp4",
                "video_clip": "clip.mp4",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = OmegaConf.create(
        {
            "actor": {"model": {"model_path": str(tmp_path)}},
            "data": {
                "system_prompt": "Score the attempt.",
                "use_chat_template": use_chat_template,
                "image_keys": [],
                "prompt_key": "question",
                "answer_key": "answer",
                "max_prompt_length": 512,
                "video_fps": 24.0,
            },
        }
    )
    dataset = VLMTrendRewardSFTDataset(
        str(data_file),
        cfg,
        tokenizer=SimpleNamespace(eos_token_id=2),
    )
    videos = [torch.zeros(2, 3, 2, 2), torch.zeros(1, 3, 2, 2)]
    question, answer = "Did the robot finish?", "Yes"
    prompt, prefix, _ = dataset.process_inputs(
        processor, dataset.system_prompt, use_chat_template, [question], videos
    )
    ids, length, attention_mask, label_mask, _ = dataset.encode_prompt(
        question, videos, answer
    )

    assert prompt.count(processor.video_token) == 2
    assert prompt.endswith(processor.assistant_prefix)
    assert label_mask.shape == prefix["input_ids"].shape
    prefix_length = int(label_mask.sum())
    torch.testing.assert_close(ids[:prefix_length], prefix["input_ids"][0])
    assert (
        "".join(chr(token) for token in ids[prefix_length:].tolist())
        == "Yes<|im_end|>\n"
    )
    assert length == int(attention_mask.sum())


def test_vlm_trend_batch_video_metadata_stays_nested_per_sample():
    pytest.importorskip("transformers.video_utils")
    from transformers.video_utils import VideoMetadata

    from rlinf.data.datasets.vlm.vlm_trend_reward import VLMTrendRewardSFTDataset

    captured = {}

    class _Processor:
        video_token = "<|video_pad|>"

        def apply_chat_template(self, *args, **kwargs):
            return "prompt"

        def __call__(self, **kwargs):
            captured["videos_kwargs"] = kwargs["videos_kwargs"]
            batch = len(kwargs["text"])
            return {
                "input_ids": torch.zeros(batch, 4, dtype=torch.long),
                "attention_mask": torch.ones(batch, 4, dtype=torch.long),
            }

    VLMTrendRewardSFTDataset.process_inputs(
        processor=_Processor(),
        system_prompt=None,
        use_chat_template=True,
        prompt_texts=[["task a"], ["task b"]],
        videos=[
            [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]],
            [[10, 11, 12, 13, 14], [15, 16, 17, 18, 19]],
        ],
        answer_text=None,
        video_fps=24.0,
    )

    metadata = captured["videos_kwargs"]["video_metadata"]
    assert len(metadata) == 2
    assert all(len(sample) == 2 for sample in metadata)
    assert all(
        isinstance(item, VideoMetadata) for sample in metadata for item in sample
    )
    assert metadata[0][0].total_num_frames == 5
    assert metadata[0][0].frames_indices == [0, 1, 2, 3, 4]
    assert metadata[1][1].total_num_frames == 5


# --------------------------------------------------------------------------
# VLM SFT collate: transformers >= 5 emits mm_token_type_ids
# --------------------------------------------------------------------------


def _vlm_sft_sample(idx, seq_len, mm_token_type_ids):
    """A sample shaped like ``Robo2VLMSFTDataset.encode_prompt`` output."""
    return SimpleNamespace(
        idx=idx,
        length=seq_len,
        prompt=torch.arange(1, seq_len + 1, dtype=torch.long),
        answer="a",
        solution="s",
        image_data=None,
        prompt_text="p",
        meta={},
        attention_mask=torch.ones(seq_len, dtype=torch.long),
        label_mask=torch.zeros(seq_len, dtype=torch.bool),
        multi_modal_inputs={
            "pixel_values": torch.randn(4, 3, 2, 2),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
            "mm_token_type_ids": mm_token_type_ids,
        },
    )


def test_vlm_collate_left_pads_mm_token_type_ids_like_prompts():
    from rlinf.data.datasets.vlm.collate_fn import collate_fn

    # The three processor output shapes seen in the wild: (1, L) tensor,
    # plain list, and (L,) tensor.
    samples = [
        _vlm_sft_sample(0, 9, torch.tensor([[0, 0, 1, 1, 0, 0, 1, 1, 0]])),
        _vlm_sft_sample(1, 5, [0, 1, 1, 0, 0]),
        _vlm_sft_sample(2, 7, torch.tensor([0, 1, 1, 1, 1, 0, 0])),
    ]

    batch = collate_fn(samples)

    mm_ids = batch["multi_modal_inputs"]["mm_token_type_ids"]
    assert mm_ids.shape == (3, 9)
    assert mm_ids.dtype == torch.long

    for i, sample in enumerate(samples):
        pad_len = 9 - sample.length
        # Left padding is 0 (text token) and masked by attention_mask.
        assert (mm_ids[i, :pad_len] == 0).all()
        assert (batch["attention_mask"][i, :pad_len] == 0).all()
        # Valid part matches the processor output bit-for-bit.
        expected = torch.as_tensor(
            sample.multi_modal_inputs["mm_token_type_ids"], dtype=torch.long
        ).flatten()
        assert torch.equal(mm_ids[i, pad_len:], expected)
        # Padding positions line up with the prompt's padding positions.
        assert (batch["prompt"][i, :pad_len] == 0).all()

    assert isinstance(batch["multi_modal_inputs"]["pixel_values"], list)
    assert batch["multi_modal_inputs"]["image_grid_thw"].shape == (3, 3)


def test_vlm_collate_stacks_mm_token_type_ids_without_padding():
    from rlinf.data.datasets.vlm.collate_fn import collate_fn

    samples = [
        _vlm_sft_sample(0, 5, torch.tensor([0, 1, 1, 0, 0])),
        _vlm_sft_sample(1, 5, torch.tensor([[0, 0, 1, 1, 0]])),
    ]

    batch = collate_fn(samples)

    mm_ids = batch["multi_modal_inputs"]["mm_token_type_ids"]
    assert mm_ids.shape == (2, 5)
    assert torch.equal(mm_ids[0], torch.tensor([0, 1, 1, 0, 0]))
    assert torch.equal(mm_ids[1], torch.tensor([0, 0, 1, 1, 0]))


def test_vlm_collate_still_rejects_unknown_mm_keys():
    from rlinf.data.datasets.vlm.collate_fn import collate_fn

    sample = _vlm_sft_sample(0, 5, torch.tensor([0, 1, 1, 0, 0]))
    sample.multi_modal_inputs["some_future_field"] = torch.zeros(5)

    with pytest.raises(ValueError, match="Unsupported multi_modal_input key"):
        collate_fn([sample])


# --------------------------------------------------------------------------
# Reward model splits: preprocessing and FSDPRewardWorker loaders
# --------------------------------------------------------------------------

_PREPROCESS_REWARD_SCRIPT = (
    Path(__file__).resolve().parents[2] / "examples/reward/preprocess_reward_dataset.py"
)


@pytest.fixture(scope="module")
def preprocess_reward():
    spec = importlib.util.spec_from_file_location(
        "preprocess_reward_dataset_under_test", _PREPROCESS_REWARD_SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_reward_episodes(raw_dir: Path, successes: list[bool], num_frames: int = 4):
    """Write episode pickles in the layout produced by ``CollectEpisode``.

    The first entry is the reset frame with an empty info dict. A successful
    episode reports ``success`` on its last frame only.
    """
    raw_dir.mkdir()
    for ep_idx, success in enumerate(successes):
        observations = [
            {"main_images": torch.full((3, 8, 8), ep_idx, dtype=torch.uint8)}
            for _ in range(num_frames)
        ]
        infos = [{}] + [
            {"success": success and step == num_frames - 1}
            for step in range(1, num_frames)
        ]
        label = "success" if success else "fail"
        with open(raw_dir / f"episode_{ep_idx}_{label}.pkl", "wb") as f:
            pickle.dump({"observations": observations, "infos": infos}, f)


def _save_reward_split(path: Path, num_samples: int) -> None:
    RewardDatasetPayload(
        images=[torch.zeros(3, 8, 8, dtype=torch.uint8)] * num_samples,
        labels=[i % 2 for i in range(num_samples)],
    ).save(str(path))


def _build_reward_loaders(
    train_path: Path,
    val_path: Path,
    micro_batch_size: int,
    world_size: int,
    val_check_interval: int,
):
    """Run ``FSDPRewardWorker`` initialization locally to build its dataloaders."""
    from testing_workers import (
        local_cpu_fsdp_env,
        local_worker_env,
        make_fsdp_model_manager_cfg,
    )

    actor_cfg = make_fsdp_model_manager_cfg(
        {
            "micro_batch_size": micro_batch_size,
            "global_batch_size": micro_batch_size,
        }
    )
    cfg = OmegaConf.create(
        {
            "data": {
                "train_data_paths": str(train_path),
                "val_data_paths": str(val_path),
                "num_workers": 0,
            },
            "actor": actor_cfg,
            "runner": {"val_check_interval": val_check_interval},
        }
    )
    with (
        local_cpu_fsdp_env(rank=0, world_size=1),
        local_worker_env(
            group_name="RewardGroup", rank=0, world_size=1, cpu_torch=True
        ),
    ):
        worker = FSDPRewardWorker(cfg)
    worker._port_lock.close()
    if world_size != 1:
        worker._world_size = world_size
        return worker.build_dataloader()
    return worker.data_loader, worker.val_loader


@pytest.mark.parametrize(
    ("successes", "empty_split"),
    [
        # No successful episode: both splits are empty, train is reported first.
        ([False] * 5, "train"),
        # A single episode always goes to val, leaving train with no episode.
        ([True], "train"),
        # The only successful episode lands in train under seed 0.
        ([True] + [False] * 9, "val"),
    ],
)
def test_reward_preprocess_rejects_split_without_success_frames(
    preprocess_reward, tmp_path, successes, empty_split
):
    raw_dir = tmp_path / "raw"
    _write_reward_episodes(raw_dir, successes)
    train_path = tmp_path / "out" / "train.pt"
    val_path = tmp_path / "out" / "val.pt"

    with pytest.raises(ValueError, match=f"The {empty_split} split is empty"):
        preprocess_reward.preprocess_and_save_reward_datasets(
            raw_data_path=str(raw_dir),
            train_output_path=str(train_path),
            val_output_path=str(val_path),
            random_seed=0,
        )

    assert not train_path.exists()
    assert not val_path.exists()


def test_reward_preprocess_output_feeds_the_worker_loaders(preprocess_reward, tmp_path):
    raw_dir = tmp_path / "raw"
    _write_reward_episodes(raw_dir, [True] * 5)
    train_path = tmp_path / "out" / "train.pt"
    val_path = tmp_path / "out" / "val.pt"

    metadata = preprocess_reward.preprocess_and_save_reward_datasets(
        raw_data_path=str(raw_dir),
        train_output_path=str(train_path),
        val_output_path=str(val_path),
        random_seed=0,
    )
    train_loader, val_loader = _build_reward_loaders(
        train_path, val_path, micro_batch_size=1, world_size=1, val_check_interval=1
    )

    assert len(train_loader.dataset) == metadata["num_train_samples"] > 0
    assert len(val_loader.dataset) == metadata["num_val_samples"] > 0


@pytest.mark.parametrize("num_train", [0, 6])
def test_reward_loaders_reject_train_split_without_full_batch(tmp_path, num_train):
    # 6 samples over 2 ranks leave 3 per rank, fewer than a micro batch of 4.
    _save_reward_split(tmp_path / "train.pt", num_train)
    _save_reward_split(tmp_path / "val.pt", 8)

    with pytest.raises(ValueError, match=f"has {num_train} samples"):
        _build_reward_loaders(
            tmp_path / "train.pt",
            tmp_path / "val.pt",
            micro_batch_size=4,
            world_size=2,
            val_check_interval=1,
        )


def test_reward_loaders_reject_empty_val_split_when_validating(tmp_path):
    _save_reward_split(tmp_path / "train.pt", 8)
    _save_reward_split(tmp_path / "val.pt", 0)

    with pytest.raises(ValueError, match="validation split is empty"):
        _build_reward_loaders(
            tmp_path / "train.pt",
            tmp_path / "val.pt",
            micro_batch_size=4,
            world_size=2,
            val_check_interval=1,
        )


def test_reward_loaders_allow_empty_val_split_without_validation(tmp_path):
    # runner.val_check_interval <= 0 disables validation, so val data is unused.
    _save_reward_split(tmp_path / "train.pt", 8)
    _save_reward_split(tmp_path / "val.pt", 0)

    train_loader, _ = _build_reward_loaders(
        tmp_path / "train.pt",
        tmp_path / "val.pt",
        micro_batch_size=4,
        world_size=2,
        val_check_interval=-1,
    )

    assert len(train_loader) == 1


def test_reward_loaders_accept_one_batch_per_rank(tmp_path):
    _save_reward_split(tmp_path / "train.pt", 8)
    _save_reward_split(tmp_path / "val.pt", 1)

    train_loader, val_loader = _build_reward_loaders(
        tmp_path / "train.pt",
        tmp_path / "val.pt",
        micro_batch_size=4,
        world_size=2,
        val_check_interval=1,
    )

    assert len(train_loader) == 1
    assert len(val_loader) == 1


# --- OpenWAM SFT data loader -----------------------------------------------


def _openwam_fake_dataset_cfg(tmp_path, monkeypatch, lengths):
    """Register a fake ``openwam.dataloader.registry.build_dataset``."""

    class _FakeDataset(torch.utils.data.Dataset):
        def __init__(self, root, length):
            self.root = root
            self.length = length

        def __len__(self):
            return self.length

        def __getitem__(self, index):
            return {"root": self.root, "index": index}

    calls = []

    def fake_build_dataset(dl_cfg, split):
        calls.append((dl_cfg.dataset_dir, split))
        return _FakeDataset(dl_cfg.dataset_dir, lengths[dl_cfg.dataset_dir])

    registry = ModuleType("openwam.dataloader.registry")
    registry.build_dataset = fake_build_dataset
    monkeypatch.setitem(sys.modules, "openwam", ModuleType("openwam"))
    monkeypatch.setitem(
        sys.modules, "openwam.dataloader", ModuleType("openwam.dataloader")
    )
    monkeypatch.setitem(sys.modules, "openwam.dataloader.registry", registry)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.yaml").write_text(
        "dataloader:\n  type: libero\n  dataset_dir: /unused\n  num_frames: 33\n"
    )
    cfg = OmegaConf.create(
        {
            "actor": {
                "model": {"model_path": str(ckpt)},
                "micro_batch_size": 2,
                "seed": 3,
            },
            "data": {},
        }
    )
    return cfg, calls


def test_openwam_sft_dataloader_concatenates_multiple_datasets(tmp_path, monkeypatch):
    """data.train_data_paths may list several native dataset roots."""
    from rlinf.data.datasets.openwam.dataloader import build_openwam_sft_dataloader

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.yaml").write_text(
        "dataloader:\n  type: libero\n  dataset_dir: /unused\n  num_frames: 33\n"
    )

    class _FakeDataset(torch.utils.data.Dataset):
        def __init__(self, root, length):
            self.root = root
            self.length = length

        def __len__(self):
            return self.length

        def __getitem__(self, index):
            return {"root": self.root, "index": index}

    calls = []

    def fake_build_dataset(dl_cfg, split):
        calls.append((dl_cfg.dataset_dir, split, dl_cfg.num_frames))
        return _FakeDataset(dl_cfg.dataset_dir, {"/a": 3, "/b": 5}[dl_cfg.dataset_dir])

    registry = ModuleType("openwam.dataloader.registry")
    registry.build_dataset = fake_build_dataset
    monkeypatch.setitem(sys.modules, "openwam", ModuleType("openwam"))
    monkeypatch.setitem(
        sys.modules, "openwam.dataloader", ModuleType("openwam.dataloader")
    )
    monkeypatch.setitem(sys.modules, "openwam.dataloader.registry", registry)

    cfg = OmegaConf.create(
        {
            "actor": {
                "model": {"model_path": str(ckpt)},
                "micro_batch_size": 2,
                "seed": 3,
            },
            "data": {"openwam": {"num_frames": 9}},
        }
    )
    loader, info = build_openwam_sft_dataloader(cfg, 1, 0, ["/a", "/b"])

    assert calls == [("/a", "train", 9), ("/b", "train", 9)]
    assert info["num_samples"] == 8
    assert info["num_samples_per_dataset"] == {"/a": 3, "/b": 5}
    assert info["dataset_dir"] == ["/a", "/b"]
    roots = [sample["root"] for batch in loader for sample in batch]
    assert sorted(roots) == ["/a"] * 3 + ["/b"] * 5

    _, single = build_openwam_sft_dataloader(cfg, 1, 0, "/a")
    assert single["dataset_dir"] == "/a" and single["num_samples"] == 3
    with pytest.raises(ValueError, match="requires data.train_data_paths"):
        build_openwam_sft_dataloader(cfg, 1, 0, [])


def test_openwam_sft_dataloader_checkpoints_and_resumes_mid_epoch(
    tmp_path, monkeypatch
):
    """A resumed loader continues the same shuffle epoch at the next unseen batch."""
    pytest.importorskip("torchdata")
    from torchdata.stateful_dataloader import StatefulDataLoader

    from rlinf.data.datasets.common.epoch import forward_set_epoch
    from rlinf.data.datasets.openwam.dataloader import build_openwam_sft_dataloader

    cfg, _ = _openwam_fake_dataset_cfg(tmp_path, monkeypatch, {"/a": 10})
    loader, _ = build_openwam_sft_dataloader(cfg, 1, 0, "/a")
    assert isinstance(loader, StatefulDataLoader)

    def indices(batch):
        return [sample["index"] for sample in batch]

    reference = []
    for epoch in range(2):
        forward_set_epoch(loader, epoch)
        reference.append([indices(batch) for batch in loader])
    assert len(reference[1]) == 5 and reference[0] != reference[1]

    # Interrupt epoch 1 after two batches and resume in a fresh process' loader.
    forward_set_epoch(loader, 1)
    iterator = iter(loader)
    consumed = [indices(next(iterator)) for _ in range(2)]
    state = loader.state_dict()

    resumed, _ = build_openwam_sft_dataloader(cfg, 1, 0, "/a")
    forward_set_epoch(resumed, 1)
    resumed.load_state_dict(state)
    remaining = [indices(batch) for batch in resumed]
    assert consumed + remaining == reference[1]
    assert resumed.sampler.epoch == 1


def test_openwam_sft_dataloader_places_mixture_sources_under_one_root(
    tmp_path, monkeypatch
):
    """A mixture root maps to ``<root>/<name>`` per enabled source."""
    pytest.importorskip("torchdata")
    from rlinf.data.datasets.openwam.dataloader import build_openwam_sft_dataloader

    class _FakeMixture(torch.utils.data.Dataset):
        def __len__(self):
            return 6

        def __getitem__(self, index):
            return {"index": index}

    seen = []

    def fake_build_dataset(dl_cfg, split):
        seen.append((OmegaConf.to_container(dl_cfg.datasets), split))
        return _FakeMixture()

    registry = ModuleType("openwam.dataloader.registry")
    registry.build_dataset = fake_build_dataset
    monkeypatch.setitem(sys.modules, "openwam", ModuleType("openwam"))
    monkeypatch.setitem(
        sys.modules, "openwam.dataloader", ModuleType("openwam.dataloader")
    )
    monkeypatch.setitem(sys.modules, "openwam.dataloader.registry", registry)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.yaml").write_text(
        "dataloader:\n"
        "  type: mixture\n"
        "  datasets:\n"
        "    robocoin: {enabled: true, dataset_dir: /train-host/robocoin}\n"
        "    oxe_droid: {enabled: false, dataset_dir: /train-host/oxe_droid}\n"
        "    libero: {enabled: true, dataset_dir: /train-host/libero}\n"
    )
    cfg = OmegaConf.create(
        {
            "actor": {
                "model": {"model_path": str(ckpt)},
                "micro_batch_size": 2,
                "seed": 3,
            },
            "data": {
                "num_workers": 0,
                "openwam": {
                    "datasets": {"libero": {"dataset_dir": "/elsewhere/libero"}}
                },
            },
        }
    )

    loader, info = build_openwam_sft_dataloader(cfg, 1, 0, "/root")
    assert seen == [
        (
            {
                "robocoin": {"enabled": True, "dataset_dir": "/root/robocoin"},
                "oxe_droid": {"enabled": False, "dataset_dir": "/train-host/oxe_droid"},
                "libero": {"enabled": True, "dataset_dir": "/elsewhere/libero"},
            },
            "train",
        )
    ]
    assert info["dataset_type"] == "mixture"
    assert len(loader) == 3
    with pytest.raises(ValueError, match="exactly one data root"):
        build_openwam_sft_dataloader(cfg, 1, 0, ["/a", "/b"])


def test_action_payload_routes_feedback_and_preserves_plain_action_responses(
    probe_pool,
):
    from rlinf.envs.utils import RolloutInfoReceiver, get_rollout_info_receiver

    class Env(RolloutInfoReceiver):
        num_envs = 3

        def trajectory_info_spec(self):
            return {"custom_sensor": torch.float32}

        def set_rollout_infos(self, infos):
            self.infos = infos

    env = Env()
    assert get_rollout_info_receiver(env) == env.set_rollout_infos
    with pytest.raises(ValueError, match="set_rollout_infos"):
        get_rollout_info_receiver(object())
    actions = torch.arange(12).reshape(3, 4).float()
    infos = {"actor_active": torch.tensor([True, False, True])}
    payload = ActionPayload(actions=actions, rollout_infos=infos)
    first, second = split_batch_value(payload, [1, 2])
    merged = merge_batch_values([first, second])
    torch.testing.assert_close(merged.actions, actions)
    torch.testing.assert_close(
        merged.rollout_infos["actor_active"], infos["actor_active"]
    )
    assert EnvWorker._infer_action_batch_size(second) == 2
    assert EnvWorker._consume_action_payload(merged, env) is merged.actions
    torch.testing.assert_close(env.infos["actor_active"], infos["actor_active"])
    assert EnvWorker._consume_action_payload(actions, env) is actions
    response = SimpleNamespace(actions=actions)
    assert EnvWorker._consume_action_payload(response, env) is actions
    assert EnvWorker._merge_action_batches([response]) is response

    def _select(worker):
        worker.export_trajectory_infos = True
        return worker._select_trajectory_infos(
            {"custom_sensor": actions, "unexported": actions}, env
        )

    selected = _run_env_scenario(probe_pool, OmegaConf.create({}), _select)
    assert set(selected) == {"custom_sensor"}
    torch.testing.assert_close(selected["custom_sensor"], actions[:, -1:])


@pytest.mark.parametrize("mode", ["train", "eval"])
@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("decoupled,rollout_ranks", [(False, 1), (False, 2), (True, 2)])
def test_env_receives_actions_and_feedback_in_both_modes(
    probe_pool, mode, typed, decoupled, rollout_ranks
):
    cfg = OmegaConf.create(
        {
            "runner": {"enable_decoupled_mode": decoupled, "val_check_interval": 1},
            "rollout": {"group_name": "RolloutGroup", "pipeline_stage_num": 1},
            "env": {
                "train": {"total_num_envs": 4},
                "eval": {"total_num_envs": 8},
            },
        }
    )

    async def _scenario(env):
        from rlinf.scheduler.worker.routing import build_route_channel_key

        orig_addr = env._worker_address
        orig_mgr = env._worker_manager
        supplied_actions = torch.full((env.train_batch_size, 2, 3), -1.0)
        env._supplied_actions = {3: supplied_actions} if mode == "eval" else {}
        env._worker_address = SimpleNamespace(root_group_name="EnvGroup")
        env._worker_manager = SimpleNamespace(
            get_worker_info=lambda _address: SimpleNamespace(
                group_world_size=rollout_ranks, alive=True
            ),
            get_group_ranks=lambda group_name: (
                list(range(rollout_ranks)) if group_name == "RolloutGroup" else [0]
            ),
        )
        env.batch_router = {}
        try:
            batch_size = env.eval_batch_size if mode == "eval" else env.train_batch_size
            actions = torch.arange(batch_size * 6).reshape(batch_size, 2, 3).float()
            feedback = {"actor_active": torch.arange(batch_size) % 2 == 0}
            payload = (
                ActionPayload(actions=actions, rollout_infos=feedback)
                if typed
                else actions
            )
            shards = split_batch_value(
                payload, [batch_size // rollout_ranks] * rollout_ranks
            )
            base_tag = "rollout_results" if mode == "eval" else "policy"
            tag = f"{mode}_{base_tag}" if decoupled or mode == "eval" else base_tag
            ranks = list(range(rollout_ranks))
            if decoupled:
                ranks.reverse()
            items = iter(
                (
                    build_route_channel_key(
                        "RolloutGroup",
                        "EnvGroup",
                        None if decoupled else rank,
                        0,
                        tag,
                        route_key=None if decoupled else 3,
                    ),
                    {
                        "batch_index": f"0_{rank}_{mode}_{base_tag}",
                        "batch": shards[rank],
                    }
                    if decoupled
                    else shards[rank],
                )
                for rank in ranks
            )

            def receive(*, key, async_op):
                assert async_op is True
                expected_key, item = next(items)
                assert key == expected_key
                return SimpleNamespace(async_wait=AsyncMock(return_value=item))

            result = await env._recv_actions(
                SimpleNamespace(get=receive), stage_id=3, mode=mode
            )
            if mode == "eval":
                assert env._supplied_actions[3] is supplied_actions
            if rollout_ranks == 1:
                assert result is shards[0]
            if typed:
                assert isinstance(result, ActionPayload)
                torch.testing.assert_close(result.actions, actions)
                torch.testing.assert_close(
                    result.rollout_infos["actor_active"], feedback["actor_active"]
                )
            else:
                torch.testing.assert_close(result, actions)
        finally:
            env._worker_address = orig_addr
            env._worker_manager = orig_mgr

    _run_env_scenario(probe_pool, cfg, _scenario, rank=0, world_size=1)


def test_prefix_replay_rejects_recorded_row_without_current_observation():
    from rlinf.algorithms.prefix_off_policy.replay import PrefixReplayService

    cfg = OmegaConf.create(
        {"algorithm": {"rlt_transition_replay": True}, "env": {"train": {}}}
    )
    replay = PrefixReplayService(cfg)
    replay.bind_buffers(TrajectoryReplayBuffer(), None)
    trajectory = Trajectory(
        actions=torch.zeros(1, 1, 2),
        rewards=torch.zeros(1, 1, 1),
        forward_inputs={"record_transition": torch.ones(1, 1, 1, dtype=torch.bool)},
    )
    with pytest.raises(ValueError, match="curr_obs.*row index 0"):
        replay.ingest([trajectory])


class TestVersionFieldPreservation:
    """merge_result_list and split_results keep version fields aligned."""

    @staticmethod
    def _dynamic_result(
        num_sequence: int = 2,
        group_size: int = 1,
        version_start: list[int] | None = None,
        version_end: list[int] | None = None,
        rewards: list[float] | None = None,
    ):
        return DynamicRolloutResult(
            num_sequence=num_sequence,
            group_size=group_size,
            idx_to_traj=list(range(num_sequence)),
            input_ids=[[1, 2, 3] for _ in range(num_sequence)],
            prompt_lengths=[2] * num_sequence,
            response_lengths=[1] * num_sequence,
            is_end=[True] * num_sequence,
            rewards=[0.0] * num_sequence if rewards is None else rewards,
            version_start=version_start,
            version_end=version_end,
        )

    def test_merge_concatenates_versions(self):
        merged = DynamicRolloutResult.merge_result_list(
            [
                self._dynamic_result(version_start=[1, 2], version_end=[1, 3]),
                self._dynamic_result(version_start=[4], version_end=[5]),
            ]
        )
        assert merged.version_start == [1, 2, 4]
        assert merged.version_end == [1, 3, 5]

    def test_merge_without_versions_stays_none(self):
        merged = DynamicRolloutResult.merge_result_list(
            [self._dynamic_result(), self._dynamic_result()]
        )
        assert merged.version_start is None
        assert merged.version_end is None

    def test_merge_mixed_versions_asserts(self):
        with pytest.raises(AssertionError, match="mix"):
            DynamicRolloutResult.merge_result_list(
                [
                    self._dynamic_result(version_start=[1], version_end=[1]),
                    self._dynamic_result(),
                ]
            )

    def test_split_slices_versions(self):
        result = self._dynamic_result(
            num_sequence=3, version_start=[1, 2, 3], version_end=[1, 2, 3]
        )
        splits = DynamicRolloutResult.split_results(result, [1, 2])
        assert [s.version_start for s in splits] == [[1], [2, 3]]
        assert [s.version_end for s in splits] == [[1], [2, 3]]

    def test_split_without_versions_stays_none(self):
        result = self._dynamic_result(num_sequence=2)
        splits = DynamicRolloutResult.split_results(result, [1, 1])
        assert all(s.version_start is None for s in splits)
        assert all(s.version_end is None for s in splits)


class TestGroupMetadataView:
    """DynamicRolloutResult.group_metadata over real results."""

    @staticmethod
    def _dynamic_result(
        rewards=None,
        version_start=None,
        version_end=None,
        idx_to_traj=None,
        response_lengths=None,
        is_end=None,
    ):
        from rlinf.data.schema.reasoning_results import DynamicRolloutResult

        num_sequence = len(idx_to_traj) if idx_to_traj else 2
        return DynamicRolloutResult(
            num_sequence=num_sequence,
            group_size=2,
            idx_to_traj=idx_to_traj or [0, 1],
            input_ids=[[1, 2, 3] for _ in range(num_sequence)],
            prompt_lengths=[2] * num_sequence,
            response_lengths=response_lengths or [1] * num_sequence,
            is_end=is_end or [True] * num_sequence,
            rewards=rewards,
            version_start=version_start,
            version_end=version_end,
        )

    def test_metadata_summarizes_rewards_versions_tokens_calls(self):
        result = self._dynamic_result(
            rewards=[1.0, 0.0, 1.0, 0.0],
            version_start=[1, 1, 2, 3],
            version_end=[1, 2, 3, 3],
            idx_to_traj=[0, 0, 1, 1],
            response_lengths=[2, 3, 4, 5],
        )
        metadata = result.group_metadata()
        assert metadata.group_id is None
        assert metadata.rewards == [1.0, 1.0]
        assert metadata.earliest_version == 1
        assert metadata.completion_version == 3
        assert metadata.num_gen_tokens == 14
        # One generate call per sequence, is_end is irrelevant.
        assert metadata.num_generate_calls == 4

    def test_metadata_without_versions_or_rewards(self):
        result = self._dynamic_result(rewards=None, is_end=[False, False])
        metadata = result.group_metadata()
        assert metadata.rewards == [None, None]
        assert metadata.earliest_version is None
        assert metadata.completion_version is None
        assert metadata.num_generate_calls == 2


class TestTaskNameField:
    """task_name rides on results like group_id: single-group only."""

    @staticmethod
    def _dynamic_result(num_sequence: int = 2, task_name: str | None = None):
        return DynamicRolloutResult(
            num_sequence=num_sequence,
            group_size=num_sequence,
            idx_to_traj=list(range(num_sequence)),
            input_ids=[[1, 2, 3] for _ in range(num_sequence)],
            prompt_lengths=[2] * num_sequence,
            response_lengths=[1] * num_sequence,
            is_end=[True] * num_sequence,
            rewards=[0.0] * num_sequence,
            task_name=task_name,
        )

    def test_merge_drops_task_name(self):
        """A merged result spans several groups, so it carries None."""
        merged = DynamicRolloutResult.merge_result_list(
            [
                self._dynamic_result(task_name="searchr1"),
                self._dynamic_result(task_name="searchr1"),
            ]
        )
        assert merged.task_name is None

    def test_split_drops_task_name(self):
        """Split results are rebuilt without the field, so it is None."""
        split = DynamicRolloutResult.split_results(
            self._dynamic_result(task_name="searchr1"), [1, 1]
        )
        assert all(result.task_name is None for result in split)

    def test_group_metadata_carries_task_name(self):
        result = self._dynamic_result(task_name="searchr1")
        assert result.group_metadata().task_name == "searchr1"


def test_trajectory_packing_keeps_a_one_token_overlap_separate(monkeypatch):
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult
    from rlinf.scheduler import Worker

    monkeypatch.setattr(Worker, "torch_device_type", "cpu")
    result = DynamicRolloutResult(
        num_sequence=2,
        group_size=1,
        idx_to_traj=[0, 0],
        input_ids=[[1, 2, 3], [1, 2, 3, 4]],
        prompt_lengths=[1, 2],
        response_lengths=[2, 2],
        is_end=[False, True],
        rewards=[1.0, 1.0],
        rollout_logprobs=[[-0.1, -0.2], [-0.3, -0.4]],
        values=torch.arange(8, dtype=torch.float32).reshape(2, 4),
        advantages=torch.arange(8, dtype=torch.float32).reshape(2, 4) + 1,
        returns=torch.ones(2, 4),
    )
    for key in ("values", "returns", "advantages"):
        setattr(
            result,
            key,
            [
                row[: len(ids)]
                for row, ids in zip(getattr(result, key), result.input_ids)
            ],
        )
    batch = result.to_actor_batch()
    batch["loss_scales"] = [mask.float() for mask in batch["response_mask"]]
    assert (batch["response_mask"][0] & batch["response_mask"][1][:3]).sum() == 1
    packed = DynamicRolloutResult.pack_traj_batch({}, batch)
    assert packed["idx_to_traj"] == [0, 0]
    for key in (
        "input_ids",
        "response_mask",
        "values",
        "advantages",
        "returns",
        "rollout_logprobs",
        "loss_scales",
    ):
        torch.testing.assert_close(packed[key], batch[key])


@pytest.mark.parametrize("advantage_mode", ["turn", "trajectory"])
def test_ragged_reasoning_batch_matches_dense_merge(advantage_mode):
    """Preserve response spans and loss weights when prefix turns are folded."""
    from rlinf.algorithms.advantages import compute_grpo_turn_advantages
    from rlinf.algorithms.loss_scales import agent_scale, group_scale, turn_scale
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult

    lengths = [5, 9, 14, 7]
    result = DynamicRolloutResult(
        num_sequence=4,
        group_size=2,
        idx_to_traj=[0, 0, 0, 1],
        input_ids=[list(range(n)) for n in lengths],
        prompt_lengths=[3, 7, 12, 4],
        response_lengths=[2, 2, 2, 3],
        is_end=[False, False, True, True],
        rewards=[1.0, 1.0, 1.0, 0.0],
        recomputed_logprobs=[torch.arange(n) * 0.1 for n in lengths],
        extra_fields_train={"idx_to_sub_traj": [0] * 4},
    )
    ragged = result.to_actor_batch()
    values = compute_grpo_turn_advantages(
        ragged["rewards"], 2, ragged["idx_to_traj"], advantage_mode
    )
    ragged["advantages"] = [
        mask.float() * value for mask, value in zip(ragged["response_mask"], values)
    ]
    ragged["loss_scales"] = [mask.float() for mask in ragged["response_mask"]]
    context = {
        "folding_scale": [],
        "actor_global_batch_size": 2,
        "data_parallel_world_size": 1,
    }
    for scale in (group_scale, agent_scale, turn_scale):
        ragged = scale(context, ragged)
    folded = DynamicRolloutResult.pack_traj_batch(context, ragged)
    assert [len(row) for row in folded["input_ids"]] == [14, 7]
    expected_positions = ([3, 4, 7, 8, 12, 13], [4, 5, 6])
    for i, (row, positions) in enumerate(zip(folded["input_ids"], expected_positions)):
        torch.testing.assert_close(row, torch.arange(len(row)))
        mask = torch.zeros(len(row), dtype=torch.bool)
        mask[list(positions)] = True
        torch.testing.assert_close(folded["response_mask"][i], mask)
        torch.testing.assert_close(
            folded["recomputed_logprobs"][i],
            torch.arange(len(row)) * 0.1 * (mask if i == 0 else torch.ones_like(mask)),
        )
        torch.testing.assert_close(folded["loss_scales"][i], mask.float() * 0.5)
        torch.testing.assert_close(
            folded["advantages"][i], mask * values[0 if i == 0 else 3] * 2
        )
    assert folded["prompt_lengths"].tolist() == [3, 4]
    assert folded["response_lengths"].tolist() == [11, 3]


def test_pack_traj_batch_merges_turn_ref_logprobs():
    """Keep earlier turns' ref_logprobs when folding multi-turn rows."""
    from rlinf.algorithms.utils import kl_penalty, masked_mean
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult

    full_logprobs = torch.tensor(
        [0.0, -7.2, -8.5, -6.4, -5.1, -4.9, -9.1, -7.8], dtype=torch.float32
    )
    turn0_mask = torch.tensor([False, False, True, True])
    turn1_mask = torch.tensor([False, False, False, False, False, False, True, True])
    turn0_lp = full_logprobs[:4].masked_fill(~turn0_mask, 0.0)
    turn1_lp = full_logprobs.masked_fill(~turn1_mask, 0.0)

    result = DynamicRolloutResult(
        num_sequence=2,
        group_size=1,
        idx_to_traj=[0, 0],
        input_ids=[[1, 2, 3, 4], [1, 2, 3, 4, 5, 6, 7, 8]],
        prompt_lengths=[2, 6],
        response_lengths=[2, 2],
        is_end=[False, True],
        rewards=[1.0, 1.0],
        recomputed_logprobs=[turn0_lp.clone(), turn1_lp.clone()],
        ref_logprobs=[turn0_lp.clone(), turn1_lp.clone()],
    )
    batch = result.to_actor_batch()
    batch["loss_scales"] = [mask.float() for mask in batch["response_mask"]]
    packed = DynamicRolloutResult.pack_traj_batch({"folding_scale": []}, batch)

    expected_mask = torch.tensor([False, False, True, True, False, False, True, True])
    expected_lp = full_logprobs.masked_fill(~expected_mask, 0.0)
    assert len(packed["ref_logprobs"]) == 1
    torch.testing.assert_close(packed["response_mask"][0], expected_mask)
    torch.testing.assert_close(packed["recomputed_logprobs"][0], expected_lp)
    torch.testing.assert_close(packed["ref_logprobs"][0], expected_lp)
    kld = kl_penalty(
        packed["recomputed_logprobs"][0].unsqueeze(0),
        packed["ref_logprobs"][0].unsqueeze(0),
        "low_var_kl",
    )
    kl_loss = masked_mean(
        kld * packed["loss_scales"][0].unsqueeze(0), expected_mask.unsqueeze(0)
    )
    torch.testing.assert_close(kl_loss, torch.tensor(0.0))


@pytest.mark.parametrize(
    ("adv_type", "advantage_mode"),
    [
        ("grpo_dynamic", "turn"),
        ("grpo_dynamic", "trajectory"),
    ],
)
def test_ragged_advantage_dispatch_matches_dense(adv_type, advantage_mode):
    """Keep the configured advantage algorithm when inputs have real lengths."""
    from rlinf.algorithms.registry import calculate_adv_and_returns

    lengths = [5, 9, 6, 8]
    masks = [torch.arange(n) >= 3 for n in lengths]
    logprobs = [torch.linspace(-0.8, -0.2, n) for n in lengths]
    reference = [row - 0.1 for row in logprobs]
    common = {
        "task_type": "reasoning",
        "adv_type": adv_type,
        "advantage_mode": advantage_mode,
        "rewards": torch.tensor([0.25, 0.5, 1.0, 0.0]),
        "group_size": 2,
        "num_sequence": 4,
        "idx_to_traj": [0, 0, 1, 1],
        "sequence_length": 32,
        "kl_beta": 0.1,
        "kl_penalty_type": "low_var_kl",
        "use_reinpp_baseline": False,
    }
    ragged, ragged_returns = calculate_adv_and_returns(
        **common, loss_mask=masks, logprob=logprobs, ref_logprob=reference
    )

    from rlinf.algorithms.advantages import compute_grpo_turn_advantages

    scalars = compute_grpo_turn_advantages(
        common["rewards"], 2, common["idx_to_traj"], advantage_mode
    )
    assert ragged_returns is None
    for actual, mask, scalar, length in zip(ragged, masks, scalars, lengths):
        assert actual.shape == (length,)
        torch.testing.assert_close(actual, mask * scalar)


def test_ragged_loss_materialization_preserves_gradients():
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult

    leaves = [torch.randn(n, requires_grad=True) for n in (101, 201, 301)]
    batch = DynamicRolloutResult.materialize_actor_batch({"logprobs": leaves}, 8192, 0)
    batch["logprobs"].square().sum().backward()
    for row in leaves:
        torch.testing.assert_close(row.grad, 2 * row.detach())


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_ragged_loss_materialization_preserves_output_devices(device):
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult

    rows = [torch.ones(n, device=device, requires_grad=True) for n in (1, 5)]
    batch = DynamicRolloutResult.materialize_actor_batch(
        {"log_probs": rows, "entropy": rows}, 8, 0, device
    )
    for values in batch.values():
        assert values.device == rows[0].device and values.shape == (2, 8)
        assert values.requires_grad


@pytest.mark.parametrize("key", ["log_probs", "entropy"])
def test_ragged_loss_materialization_does_not_truncate_outputs(key):
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult

    with pytest.raises(RuntimeError, match="negative"):
        DynamicRolloutResult.materialize_actor_batch({key: [torch.ones(9)]}, 8, 0)


@pytest.mark.parametrize("has_response", [False, True])
@pytest.mark.parametrize("fast_path", [False, True])
@pytest.mark.parametrize(
    "aggregation", ["token-mean", "seq-mean-token-mean", "seq-mean-token-sum"]
)
def test_ragged_loss_with_empty_first_row(has_response, aggregation, fast_path):
    from rlinf.algorithms.losses import compute_ppo_actor_loss
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult
    from rlinf.utils.utils import get_loss_agg_func

    leaves = [torch.zeros(n, requires_grad=True) for n in (1, 5)]
    mask = [torch.zeros(1, dtype=torch.bool), torch.full((5,), has_response)]
    batch = DynamicRolloutResult.materialize_actor_batch(
        {"logprobs": leaves, "response_mask": mask}, 32, 0
    )
    loss, _ = compute_ppo_actor_loss(
        logprobs=batch["logprobs"],
        old_logprobs=batch["logprobs"].detach(),
        advantages=torch.ones_like(batch["logprobs"]),
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        loss_mask=batch["response_mask"],
        loss_agg_func=get_loss_agg_func(aggregation),
        fast_path_zero_loss_mask=fast_path,
    )
    gradient = -1.0 if aggregation == "seq-mean-token-sum" else -0.2
    assert loss.item() == pytest.approx(5 * gradient if has_response else 0.0)
    loss.backward()
    torch.testing.assert_close(leaves[0].grad, torch.zeros_like(leaves[0]))
    expected = torch.full((5,), gradient) if has_response else torch.zeros(5)
    torch.testing.assert_close(leaves[1].grad, expected)


def test_ragged_logprobs_survive_result_merge_and_split():
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult

    results = [
        DynamicRolloutResult(
            num_sequence=1,
            group_size=1,
            idx_to_traj=[0],
            input_ids=[list(range(n))],
            prompt_lengths=[1],
            response_lengths=[n - 1],
            is_end=[True],
            rewards=[1.0],
            recomputed_logprobs=[torch.arange(n).float()],
            ref_logprobs=[torch.arange(n).float() - 0.1],
        )
        for n in (101, 201, 301)
    ]
    merged = DynamicRolloutResult.merge_result_list(results)
    restored = DynamicRolloutResult.split_results(merged, [1, 1, 1])
    for original, result in zip(results, restored):
        assert result.input_ids == original.input_ids
        assert result.prompt_lengths == original.prompt_lengths
        assert result.response_lengths == original.response_lengths
        assert result.rewards == [1.0]
        torch.testing.assert_close(
            result.recomputed_logprobs[0], original.recomputed_logprobs[0]
        )
        torch.testing.assert_close(result.ref_logprobs[0], original.ref_logprobs[0])


@pytest.mark.parametrize("ragged", [False, True])
@pytest.mark.parametrize("count", [0, 1, 5])
def test_ragged_batch_size_accepts_dense_and_list_rows(ragged, count):
    from rlinf.data.schema.reasoning_requests import get_batch_size

    rows = [torch.arange(n + 1) for n in range(count)]
    value = rows if ragged else torch.zeros(count, 8)
    assert get_batch_size({"input_ids": value}) == count
    assert get_batch_size({"responses": value}, "responses") == count


@pytest.mark.parametrize(
    ("count", "num_splits", "enforce_divisible", "sizes"),
    [
        (5, 2, False, [3, 2]),
        (5, 3, False, [2, 2, 1]),
        (5, [2, 2, 1], False, [2, 2, 1]),
        (10, 4, False, [3, 3, 2, 2]),
        (14, 4, False, [4, 4, 3, 3]),
        (12, 4, True, [3, 3, 3, 3]),
        (3, 5, False, [1, 1, 1, 0, 0]),
        (0, 4, True, [0, 0, 0, 0]),
    ],
)
@pytest.mark.parametrize("tensor_metadata", [False, True])
@pytest.mark.parametrize("shuffle", [False, True])
def test_ragged_fixed_split_preserves_every_row(
    count, num_splits, enforce_divisible, sizes, tensor_metadata, shuffle
):
    from rlinf.utils.data_iter_utils import get_iterator_k_split

    rows = [torch.full((n + 1,), n) for n in range(count)]
    batch = {"input_ids": rows, "logprobs": [row.float() for row in rows]}
    if tensor_metadata:
        batch["rewards"] = torch.arange(count)
    chunks = list(
        get_iterator_k_split(
            batch,
            num_splits,
            enforce_divisible_batch=enforce_divisible,
            shuffle=shuffle,
            shuffle_seed=42,
        )
    )
    assert [len(chunk["input_ids"]) for chunk in chunks] == sizes
    seen = []
    for chunk in chunks:
        for row, logprobs in zip(chunk["input_ids"], chunk["logprobs"], strict=True):
            identity = row[0].item()
            torch.testing.assert_close(row, rows[identity])
            torch.testing.assert_close(logprobs, rows[identity].float())
            seen.append(identity)
        if tensor_metadata:
            identities = torch.tensor(
                [row[0] for row in chunk["input_ids"]], dtype=torch.long
            )
            torch.testing.assert_close(chunk["rewards"], identities)
    expected = (
        torch.randperm(count, generator=torch.Generator().manual_seed(42)).tolist()
        if shuffle
        else list(range(count))
    )
    assert seen == expected


@pytest.mark.parametrize("count", [3, 10, 14])
def test_ragged_list_split_requires_divisible_rows(count):
    from rlinf.utils.data_iter_utils import split_list

    with pytest.raises(AssertionError, match="divisible"):
        split_list(list(range(count)), 4)


@pytest.mark.parametrize("adv_type", ["grpo_video", "opd"])
def test_multi_turn_batch_rejects_dense_only_advantages(adv_type):
    from rlinf.config import validate_searchr1_cfg

    cfg = OmegaConf.create(
        {
            "agentloop": {"is_dynamic_rollout_batch": True},
            "algorithm": {"adv_type": adv_type},
        }
    )
    with pytest.raises(ValueError, match=f"grpo_dynamic.*got {adv_type!r}"):
        validate_searchr1_cfg(cfg)


@pytest.mark.parametrize(
    ("dynamic", "adv_type", "use_critic"),
    [
        (True, "grpo_dynamic", False),
        (True, "grpo", False),
        (True, "reinpp", False),
        (True, "raw", False),
        (True, "gae", True),
        (True, "gae_dynamic", True),
        (False, "grpo", False),
        (False, "reinpp", False),
        (False, "raw", False),
    ],
)
def test_batch_validation_preserves_supported_advantages(dynamic, adv_type, use_critic):
    from rlinf.config import validate_searchr1_cfg

    cfg = OmegaConf.create(
        {
            "agentloop": {"is_dynamic_rollout_batch": dynamic},
            "critic": {"use_critic_model": use_critic},
            "algorithm": {"adv_type": adv_type},
        }
    )
    before = OmegaConf.to_container(cfg)
    assert validate_searchr1_cfg(cfg) is cfg
    assert OmegaConf.to_container(cfg) == before


@pytest.mark.parametrize("optimized", [False, True])
def test_multi_turn_batch_validation_survives_python_optimization(optimized):
    script = textwrap.dedent(
        """
        from omegaconf import OmegaConf
        from rlinf.config import validate_searchr1_cfg

        for adv_type in ("grpo_video", "opd", "gae"):
            cfg = OmegaConf.create({
                "agentloop": {"is_dynamic_rollout_batch": True},
                "algorithm": {"adv_type": adv_type},
            })
            try:
                validate_searchr1_cfg(cfg)
            except ValueError as error:
                if "grpo_dynamic" not in str(error) or repr(adv_type) not in str(error):
                    raise
            else:
                raise RuntimeError(f"Expected ValueError for {adv_type!r}.")

        for adv_type in ("grpo", "grpo_dynamic", "reinpp", "raw"):
            cfg.algorithm.adv_type = adv_type
            validate_searchr1_cfg(cfg)
        """
    )
    result = subprocess.run(
        [sys.executable, *(["-O"] if optimized else []), "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("adv_type", ["grpo", "reinpp", "raw"])
def test_multi_turn_shared_registry_keeps_dense_reasoning_layout(adv_type):
    from rlinf.algorithms.registry import calculate_adv_and_returns

    rewards = torch.tensor([1.0, 3.0, 2.0, 4.0])
    mask = torch.ones(4, 8, dtype=torch.bool)
    advantages, returns = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type=adv_type,
        rewards=rewards,
        loss_mask=mask,
        group_size=2,
    )
    expected = {
        "grpo": torch.tensor([-1.0, 1.0, -1.0, 1.0]) / (2**0.5 + 1e-6),
        "reinpp": torch.tensor([-1.5, 0.5, -0.5, 1.5]) / (1.25**0.5),
        "raw": rewards,
    }[adv_type]
    assert isinstance(advantages, torch.Tensor) and returns is None
    torch.testing.assert_close(advantages, expected[:, None].expand(4, 8))


def test_multi_turn_batch_preserves_real_lengths_through_merge_and_split():
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult

    results = []
    for lengths in ((5, 9), (7, 11)):
        results.append(
            DynamicRolloutResult(
                num_sequence=2,
                group_size=2,
                idx_to_traj=[0, 1],
                input_ids=[list(range(n)) for n in lengths],
                prompt_lengths=[2, 3],
                response_lengths=[lengths[0] - 2, lengths[1] - 3],
                is_end=[True, True],
                rewards=[1.0, 0.0],
                rollout_logprobs=[
                    [-0.5] * (lengths[0] - 2),
                    [-0.25] * (lengths[1] - 3),
                ],
                recomputed_logprobs=[torch.full((n,), -0.4) for n in lengths],
                ref_logprobs=[torch.full((n,), -0.6) for n in lengths],
                advantages=[torch.ones(n) for n in lengths],
            )
        )
    merged = DynamicRolloutResult.merge_batches(
        [result.to_actor_batch() for result in results], 2
    )
    assert merged["idx_to_traj"] == [0, 1, 2, 3]
    for key in (
        "input_ids",
        "attention_mask",
        "position_ids",
        "response_mask",
        "rollout_logprobs",
        "recomputed_logprobs",
        "ref_logprobs",
        "advantages",
    ):
        assert [len(row) for row in merged[key]] == [5, 9, 7, 11]
        assert all(row.device.type == "cpu" for row in merged[key])
    assert merged["rewards"].shape == (4,)


@pytest.mark.parametrize(
    "critic,adv_type", [(False, "grpo_dynamic"), (True, "gae_dynamic")]
)
def test_dynamic_advantage_contract_with_critic(critic, adv_type):
    from rlinf.config import validate_searchr1_cfg

    cfg = OmegaConf.create(
        {
            "agentloop": {"is_dynamic_rollout_batch": True},
            "critic": {"use_critic_model": critic},
            "algorithm": {"adv_type": adv_type},
        }
    )
    assert validate_searchr1_cfg(cfg) is cfg


def test_custom_dynamic_advantage_spec_dispatch_and_validation():
    from rlinf.algorithms.registry import (
        ADV_REGISTRY,
        AdvantageSpec,
        calculate_adv_and_returns,
        get_advantage_spec,
        register_advantage,
    )
    from rlinf.algorithms.utils import (
        build_dynamic_advantage_kwargs,
        extract_extra_fields,
    )
    from rlinf.config import adv_requires_group_baseline, validate_searchr1_cfg

    captured = {}

    @register_advantage(
        "test_custom_dynamic_adv",
        dynamic=True,
        requires_group_baseline=True,
    )
    def _custom_dynamic_adv(
        rewards,
        loss_mask,
        extra_fields,
        prompt_lengths,
        is_end,
        gamma,
        algorithm_cfg,
        **kwargs,
    ):
        captured["extra_fields"] = extra_fields
        captured["prompt_lengths"] = prompt_lengths
        captured["is_end"] = is_end
        captured["gamma"] = gamma
        captured["step_weight"] = algorithm_cfg["step_advantage_w"]
        weight = algorithm_cfg["step_advantage_w"]
        anchor = extra_fields["anchor_state_id"].to(rewards.dtype)
        return [
            mask.to(rewards.dtype) * (r + weight * a)
            for mask, r, a in zip(loss_mask, rewards, anchor)
        ], None

    try:
        spec = get_advantage_spec("test_custom_dynamic_adv")
        assert spec.dynamic is True
        assert spec.requires_critic is False
        assert spec.requires_group_baseline is True
        assert adv_requires_group_baseline("test_custom_dynamic_adv") is True

        cfg = OmegaConf.create(
            {
                "agentloop": {"is_dynamic_rollout_batch": True},
                "critic": {"use_critic_model": False},
                "algorithm": {
                    "adv_type": "test_custom_dynamic_adv",
                    "group_size": 2,
                    "gamma": 0.95,
                    "step_advantage_w": 0.5,
                },
            }
        )
        assert validate_searchr1_cfg(cfg) is cfg

        cfg.critic.use_critic_model = True
        with pytest.raises(ValueError, match="use_critic_model=True"):
            validate_searchr1_cfg(cfg)

        batch = {
            "response_mask": [
                torch.tensor([False, True, True]),
                torch.tensor([False, False, True]),
            ],
            "rewards": torch.tensor([1.0, 2.0]),
            "idx_to_traj": [0, 1],
            "prompt_lengths": torch.tensor([1, 2], dtype=torch.int32),
            "is_end": torch.tensor([False, True]),
            "extra:anchor_state_id": torch.tensor([10, 20], dtype=torch.int64),
            "extra:rewards": torch.tensor([99.0, 99.0]),
        }
        kwargs = build_dynamic_advantage_kwargs(
            batch, cfg.algorithm, task_type="reasoning"
        )
        advantages, returns = calculate_adv_and_returns(**kwargs)
        assert returns is None
        assert set(captured["extra_fields"].keys()) == {"anchor_state_id", "rewards"}
        torch.testing.assert_close(
            captured["extra_fields"]["anchor_state_id"],
            torch.tensor([10, 20], dtype=torch.int64),
        )
        torch.testing.assert_close(
            captured["prompt_lengths"], torch.tensor([1, 2], dtype=torch.int32)
        )
        torch.testing.assert_close(captured["is_end"], torch.tensor([False, True]))
        assert captured["gamma"] == 0.95
        assert captured["step_weight"] == 0.5
        torch.testing.assert_close(advantages[0], torch.tensor([0.0, 6.0, 6.0]))
        torch.testing.assert_close(advantages[1], torch.tensor([0.0, 0.0, 12.0]))

        with pytest.raises(TypeError, match="expects TokenRows"):
            calculate_adv_and_returns(
                task_type="reasoning",
                adv_type="test_custom_dynamic_adv",
                rewards=torch.tensor([1.0, 2.0]),
                loss_mask=torch.ones(2, 3, dtype=torch.bool),
                group_size=2,
            )
        with pytest.raises(TypeError, match="expects a dense tensor"):
            calculate_adv_and_returns(
                task_type="reasoning",
                adv_type="grpo_video",
                rewards=torch.tensor([1.0, 2.0]),
                loss_mask=[torch.ones(3, dtype=torch.bool)],
                group_size=2,
            )

        extra_rows = extract_extra_fields(
            {"extra:token_weights": [torch.tensor([1.0, 2.0]), torch.tensor([3.0])]},
            device=torch.device("cpu"),
        )
        assert [len(row) for row in extra_rows["token_weights"]] == [2, 1]

        def _plain_adv(rewards, loss_mask, **kwargs):
            return rewards, None

        ADV_REGISTRY["test_direct_adv_mutation"] = _plain_adv
        try:
            assert get_advantage_spec("test_direct_adv_mutation") == AdvantageSpec(
                fn=_plain_adv
            )
        finally:
            ADV_REGISTRY.pop("test_direct_adv_mutation", None)
    finally:
        ADV_REGISTRY.pop("test_custom_dynamic_adv", None)


def test_validate_searchr1_cfg_loads_out_of_tree_dynamic_advantage(
    tmp_path, monkeypatch
):
    from rlinf.algorithms.registry import ADV_REGISTRY
    from rlinf.config import adv_requires_group_baseline, validate_searchr1_cfg

    module_name = "test_ext_dynamic_adv_mod"
    (tmp_path / f"{module_name}.py").write_text(
        textwrap.dedent(
            """
            from rlinf.algorithms.registry import register_advantage


            def register():
                @register_advantage(
                    "ext_gigpo_like",
                    dynamic=True,
                    requires_group_baseline=True,
                )
                def _ext_adv(rewards, loss_mask, **kwargs):
                    return [
                        mask.to(rewards.dtype) * reward
                        for mask, reward in zip(loss_mask, rewards)
                    ], None
            """
        ),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("RLINF_EXT_MODULE", module_name)
    try:
        cfg = OmegaConf.create(
            {
                "agentloop": {"is_dynamic_rollout_batch": True},
                "critic": {"use_critic_model": False},
                "algorithm": {"adv_type": "ext_gigpo_like"},
            }
        )
        assert validate_searchr1_cfg(cfg) is cfg
        assert adv_requires_group_baseline("ext_gigpo_like") is True
    finally:
        ADV_REGISTRY.pop("ext_gigpo_like", None)
        sys.modules.pop(module_name, None)


def test_validate_searchr1_ppo_accepts_custom_critic_dynamic_advantage(monkeypatch):
    from types import SimpleNamespace

    import rlinf.config as cfg_mod
    from rlinf.algorithms.registry import ADV_REGISTRY, register_advantage

    @register_advantage(
        "test_custom_critic_dynamic",
        dynamic=True,
        requires_critic=True,
    )
    def _custom_critic_adv(rewards, values, loss_mask, **kwargs):
        return values, values

    monkeypatch.setattr(cfg_mod, "Cluster", lambda: None)
    monkeypatch.setattr(
        cfg_mod,
        "ModelParallelComponentPlacement",
        lambda *_args: SimpleNamespace(
            is_collocated=True,
            get_hardware_ranks=lambda _role: [0],
        ),
    )

    def _make_cfg(adv_type: str, kl_beta: float = 0.0):
        return OmegaConf.create(
            {
                "runner": {"task_type": "reasoning", "synchronous": True},
                "reward": {"reward_type": "searchr1"},
                "agentloop": {
                    "is_dynamic_rollout_batch": True,
                    "agentic_tokenizer": "default",
                },
                "actor": {
                    "training_backend": "megatron",
                    "model": {
                        "tensor_model_parallel_size": 1,
                        "pipeline_model_parallel_size": 1,
                        "context_parallel_size": 1,
                    },
                },
                "critic": {
                    "use_critic_model": True,
                    "training_backend": "megatron",
                    "model": {
                        "tensor_model_parallel_size": 1,
                        "pipeline_model_parallel_size": 1,
                        "context_parallel_size": 1,
                    },
                },
                "rollout": {
                    "rollout_backend": "sglang",
                    "return_logprobs": True,
                    "sglang": {"tool_call_parser": None},
                },
                "algorithm": {
                    "adv_type": adv_type,
                    "recompute_logprobs": False,
                    "kl_beta": kl_beta,
                    "reinpp_kl_beta": 0.0,
                    "group_size": 1,
                    "loss_agg_func": "token-mean",
                    "use_valid_token_scale": True,
                    "loss_scales": [],
                },
                "data": {},
            }
        )

    try:
        cfg_custom = _make_cfg("test_custom_critic_dynamic")
        assert cfg_mod.validate_searchr1_cfg(cfg_custom) is cfg_custom

        cfg_upper = _make_cfg("GAE_DYNAMIC")
        assert cfg_mod.validate_searchr1_cfg(cfg_upper) is cfg_upper

        with pytest.raises(ValueError, match="zero KL"):
            cfg_mod.validate_searchr1_cfg(
                _make_cfg("test_custom_critic_dynamic", kl_beta=0.1)
            )
    finally:
        ADV_REGISTRY.pop("test_custom_critic_dynamic", None)


def test_custom_single_turn_reasoning_advantage_and_struct_cfg_validation(monkeypatch):
    from types import SimpleNamespace

    import rlinf.config as cfg_mod
    from rlinf.algorithms.registry import (
        ADV_REGISTRY,
        calculate_adv_and_returns,
        register_advantage,
    )

    captured = {}

    @register_advantage("test_custom_rloo_like", requires_group_baseline=True)
    def _custom_rloo(
        rewards: torch.Tensor,
        loss_mask: torch.Tensor,
        group_size: int,
        algorithm_cfg: dict,
        **kwargs,
    ):
        captured["rewards_shape"] = tuple(rewards.shape)
        captured["mask_shape"] = tuple(loss_mask.shape)
        captured["rloo_scale"] = algorithm_cfg["rloo_scale"]
        grouped = rewards.reshape(-1, group_size)
        baseline = (grouped.sum(dim=-1, keepdim=True) - grouped) / (group_size - 1)
        scores = ((grouped - baseline) * algorithm_cfg["rloo_scale"]).reshape(-1)
        advantages = scores.unsqueeze(0).expand_as(loss_mask) * loss_mask.to(
            rewards.dtype
        )
        return advantages, None

    monkeypatch.setattr(cfg_mod, "Cluster", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        cfg_mod,
        "HybridComponentPlacement",
        lambda *_args, **_kwargs: SimpleNamespace(get_world_size=lambda _role: 1),
    )
    monkeypatch.setattr(cfg_mod, "validate_rollout_cfg", lambda rollout, *_: rollout)
    monkeypatch.setattr(cfg_mod, "validate_fsdp_cfg", lambda actor: actor)

    def _make_reasoning_cfg(group_size: int):
        return OmegaConf.create(
            {
                "runner": {
                    "task_type": "reasoning",
                    "seq_length": 64,
                    "logger": {"log_path": "/tmp/rlinf-test", "experiment_name": "exp"},
                },
                "cluster": {"num_nodes": 1, "component_placement": {}},
                "data": {"max_prompt_length": 16, "rollout_batch_size": 2},
                "rollout": {"return_logprobs": True},
                "actor": {"training_backend": "fsdp"},
                "algorithm": {
                    "adv_type": "test_custom_rloo_like",
                    "group_size": group_size,
                    "recompute_logprobs": False,
                    "rloo_scale": 2.0,
                },
            }
        )

    try:
        validated = cfg_mod.validate_cfg(_make_reasoning_cfg(group_size=2))
        assert OmegaConf.is_struct(validated)
        assert validated.algorithm.rloo_scale == 2.0

        with pytest.raises(AssertionError, match="group_size > 1"):
            cfg_mod.validate_cfg(_make_reasoning_cfg(group_size=1))

        rewards = torch.tensor([1.0, 3.0, 2.0, 6.0])
        loss_mask = torch.tensor(
            [
                [True, True, False],
                [True, False, False],
                [True, True, True],
                [False, True, True],
            ]
        )
        advantages, returns = calculate_adv_and_returns(
            task_type="reasoning",
            adv_type="test_custom_rloo_like",
            rewards=rewards,
            loss_mask=loss_mask,
            group_size=2,
            algorithm_cfg=validated.algorithm,
        )
        assert returns is None
        assert captured["rewards_shape"] == (4,)
        assert captured["mask_shape"] == (3, 4)
        assert captured["rloo_scale"] == 2.0
        expected_scores = torch.tensor([-4.0, 4.0, -8.0, 8.0])
        torch.testing.assert_close(
            advantages, expected_scores[:, None] * loss_mask.float()
        )
    finally:
        ADV_REGISTRY.pop("test_custom_rloo_like", None)


def test_dynamic_ppo_targets_survive_group_roundtrip():
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult

    results = []
    for length in (3, 7):
        result = DynamicRolloutResult(
            num_sequence=1,
            group_size=1,
            idx_to_traj=[0],
            input_ids=[list(range(length))],
            prompt_lengths=[1],
            response_lengths=[length - 1],
            is_end=[True],
            rewards=[1.0],
            values=[torch.arange(length).float()],
            returns=[torch.arange(length).float() + 1],
            advantages=[torch.arange(length).float() - 1],
        )
        results.append(result)
    merged = DynamicRolloutResult.merge_result_list(results)
    restored = DynamicRolloutResult.split_results(merged, [1, 1])
    for original, result in zip(results, restored):
        batch = result.to_actor_batch()
        for key in ("values", "returns", "advantages"):
            torch.testing.assert_close(batch[key], getattr(original, key))
            assert len(batch[key][0]) == len(original.input_ids[0])


@pytest.mark.parametrize("versioned", [False, True])
def test_dynamic_versions_and_training_rows_share_merge_split_order(versioned):
    results = []
    for group, lengths in enumerate(([3, 6], [5])):
        results.append(
            DynamicRolloutResult(
                num_sequence=len(lengths),
                group_size=1,
                idx_to_traj=[0] * len(lengths),
                input_ids=[[group + i] * n for i, n in enumerate(lengths)],
                prompt_lengths=[1] * len(lengths),
                response_lengths=[n - 1 for n in lengths],
                is_end=[True] * len(lengths),
                rewards=[float(group)] * len(lengths),
                advantages=[torch.arange(n).float() + group for n in lengths],
                recomputed_logprobs=[torch.arange(n).float() - group for n in lengths],
                version_start=[group + i + 5 for i in range(len(lengths))]
                if versioned
                else None,
                version_end=[group + i + 6 for i in range(len(lengths))]
                if versioned
                else None,
                group_id=group,
                task_name="searchr1",
            )
        )
    merged = DynamicRolloutResult.merge_result_list(results)
    restored = DynamicRolloutResult.split_results(merged, [2, 1])
    for actual, expected in zip(restored, results):
        assert actual.version_start == expected.version_start
        assert actual.version_end == expected.version_end
        assert actual.input_ids == expected.input_ids
        torch.testing.assert_close(actual.advantages, expected.advantages)
        torch.testing.assert_close(
            actual.recomputed_logprobs, expected.recomputed_logprobs
        )
        # Cross-group merge/split is a training operation, not buffer routing.
        assert actual.group_id is None and actual.task_name is None


def test_rollout_value_only_bootstrap_checks_policy_capability_and_config(probe_pool):
    from rlinf.config import validate_embodied_cfg

    cfg = OmegaConf.create(
        {
            "actor": {"model": {"model_type": "openvla"}},
            "rollout": {
                "model": {"model_type": "openvla"},
                "enable_torch_compile": False,
                "value_only_bootstrap": True,
            },
            "runner": {},
        }
    )

    def _scenario(worker):
        from rlinf.models.embodiment.base_policy import BasePolicy
        from rlinf.workers.rollout.hf import huggingface_worker as hf_mod

        class _NoValuePolicy(torch.nn.Module, BasePolicy):
            def default_forward(self, **kwargs):
                return {}

            def predict_action_batch(self, **kwargs):
                return np.zeros((1, 1, 1)), {}

        class _CustomValuePolicy(_NoValuePolicy):
            def predict_value_batch(self, env_obs):
                return torch.ones(1, 1)

        assert not _NoValuePolicy().supports_value_only_bootstrap()
        assert _CustomValuePolicy().supports_value_only_bootstrap()

        worker.device = 0
        worker.setup_sample_params = lambda: None
        with patch.object(hf_mod, "get_model", lambda _cfg: _NoValuePolicy()):
            with pytest.raises(ValueError, match="predict_value_batch"):
                worker.init_worker()

        with patch.object(hf_mod, "get_model", lambda _cfg: _CustomValuePolicy()):
            worker.init_worker()
        worker.enable_prefix = False
        worker.enable_dagger = False
        assert torch.equal(
            worker._predict_bootstrap({"states": torch.zeros(1, 2)})["prev_values"],
            torch.ones(1, 1),
        )

    _run_rollout_scenario(probe_pool, cfg, _scenario)

    bad_type_cfg = OmegaConf.create(
        {
            "runner": {"only_eval": False, "task_type": "embodied"},
            "actor": {"model": {"model_type": "openvla"}},
            "rollout": {
                "rollout_backend": "huggingface",
                "value_only_bootstrap": "yes",
            },
            "algorithm": {},
        }
    )
    with pytest.raises(
        ValueError, match="Expected bool for rollout.value_only_bootstrap"
    ):
        validate_embodied_cfg(bad_type_cfg)

    bad_backend_cfg = OmegaConf.create(
        {
            "runner": {"only_eval": False, "task_type": "embodied"},
            "actor": {"model": {"model_type": "openvla"}},
            "rollout": {
                "rollout_backend": "vllm",
                "batch_bootstrap_inference": True,
            },
            "algorithm": {},
        }
    )
    with pytest.raises(ValueError, match="rollout_backend='huggingface'"):
        validate_embodied_cfg(bad_backend_cfg)


def test_prompt_dataset_excludes_eval_and_preserves_unique_order(tmp_path):
    train = tmp_path / "train.json"
    held_out = tmp_path / "test.json"
    train.write_text(
        json.dumps(
            [
                {"text": " a fox "},
                {"prompt": "a cat"},
                {"text": "a fox"},
                {"text": "a dog"},
                {"text": "A CAT"},
            ]
        )
    )
    held_out.write_text(json.dumps([{"prompt": "a cat"}]))
    dataset = build_reward_dataset(
        {
            "type": "visual.prompt_dataset",
            "path": str(train),
            "exclude_path": str(held_out),
        }
    )

    assert [row["task_description"] for row in dataset] == ["a fox", "a dog"]
    obs, records = dataset.build_grouped_env_batch([1, 0], group_size=2, num_envs=4)
    assert obs["task_descriptions"] == ["a dog", "a dog", "a fox", "a fox"]
    assert len(records) == 4


def test_prompt_dataset_without_exclusion(tmp_path):
    path = tmp_path / "test.json"
    path.write_text(json.dumps([{"text": "a fox"}, {"prompt": "a cat"}]))
    dataset = build_reward_dataset({"type": "visual.prompt_dataset", "path": str(path)})
    assert len(dataset) == 2
    assert dataset[0] == {"task_description": "a fox"}


def test_image_text_dataset_preprocessing_and_batches(tmp_path):
    pytest.importorskip("torchvision")
    from torch.utils.data import DataLoader, DistributedSampler

    for index, caption in enumerate(("The image shows a fox", "a cat")):
        directory = tmp_path / str(index)
        directory.mkdir()
        Image.new("RGB", (12, 8), color=(255, 0, 0)).save(directory / "image.png")
        (directory / "image.txt").write_text(caption)
    dataset = build_reward_dataset(
        {
            "type": "visual.image_text_dataset",
            "path": str(tmp_path),
            "resolution": 8,
            "caption_prefix": "The image shows ",
        }
    )
    assert len(dataset) == 2
    assert [dataset[i]["prompts"] for i in range(2)] == ["a fox", "a cat"]
    torch.testing.assert_close(
        dataset[0]["images"],
        torch.tensor([1.0, -1.0, -1.0]).view(3, 1, 1).expand(3, 8, 8),
    )

    # Recreate the same CPU loader at a dataset boundary, as Lpre does.
    sampler = DistributedSampler(dataset, num_replicas=1, rank=0, drop_last=True)
    loader = DataLoader(dataset, batch_size=2, sampler=sampler, num_workers=0)
    for epoch in range(3):
        sampler.set_epoch(epoch)
        batches = list(loader)
        assert len(batches) == 1
        assert batches[0]["images"].shape == (2, 3, 8, 8)
        assert set(batches[0]["prompts"]) == {"a fox", "a cat"}


def test_dataset_factory_import_does_not_require_gym():
    import subprocess

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['gym'] = None; "
            "from rlinf.envs.sim.diffusion import build_reward_dataset; "
            "assert callable(build_reward_dataset)",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_epoch_aware_openpi_dataloader_advances_distributed_sampler(monkeypatch):
    from torch.utils.data import DistributedSampler

    from rlinf.data.datasets.common.epoch import forward_set_epoch
    from rlinf.data.datasets.openpi.official_sft_data_loader import (
        get_official_openpi_sft_num_batches,
        is_official_openpi_sft_dataloader,
    )
    from rlinf.data.datasets.openpi.torch_data_loader import (
        DataLoaderImpl,
        TorchDataLoader,
    )
    from rlinf.models.embodiment.openpi.dataconfig.base import DataConfig

    class _IndexDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 8

        def __getitem__(self, idx):
            return {"idx": idx, "actions": np.array([float(idx)], dtype=np.float32)}

    class _FakeObservation:
        @staticmethod
        def from_dict(d):
            return d["idx"]

    from rlinf.models.embodiment.openpi.modules import model as openpi_model

    monkeypatch.setattr(openpi_model, "Observation", _FakeObservation)

    dataset = _IndexDataset()
    sampler = DistributedSampler(dataset, num_replicas=2, rank=0, shuffle=True, seed=0)
    torch_loader = TorchDataLoader(
        dataset, local_batch_size=2, sampler=sampler, infinite=False
    )
    wrapped = DataLoaderImpl(DataConfig(repo_id="cfg"), torch_loader)
    assert len(wrapped) == 2
    assert is_official_openpi_sft_dataloader(wrapped) is True
    assert get_official_openpi_sft_num_batches(wrapped) == 2
    assert wrapped.sampler is sampler
    assert wrapped.dataset is dataset
    assert wrapped.data_config().repo_id == "cfg"

    forward_set_epoch(wrapped, 0)
    epoch0 = [int(x) for obs, _ in wrapped for x in obs.tolist()]
    forward_set_epoch(wrapped, 1)
    epoch1 = [int(x) for obs, _ in wrapped for x in obs.tolist()]
    assert len(epoch0) == 4 and len(epoch1) == 4
    assert epoch0 != epoch1

    # Infinite mode advances sampler epochs automatically across cycles.
    inf_loader = TorchDataLoader(
        dataset, local_batch_size=2, sampler=sampler, num_batches=4
    )
    inf_batches = [b["idx"].tolist() for b in inf_loader]
    assert [x for b in inf_batches[:2] for x in b] != [
        x for b in inf_batches[2:] for x in b
    ]

    too_few = DistributedSampler(
        dataset, num_replicas=8, rank=0, shuffle=True, drop_last=True
    )
    with pytest.raises(ValueError, match="0 batches per rank"):
        TorchDataLoader(dataset, local_batch_size=2, sampler=too_few)
    with pytest.raises(ValueError, match="local_batch_size must be positive"):
        TorchDataLoader(dataset, local_batch_size=0)


def test_openpi_model_overrides_shared_between_sft_and_eval(monkeypatch):
    import dataclasses
    import types

    from omegaconf import OmegaConf

    from rlinf.models.embodiment.openpi.transforms.pipeline import (
        apply_openpi_model_overrides,
        build_openpi_transforms,
        extract_openpi_model_overrides,
    )

    @dataclasses.dataclass(frozen=True)
    class _FakeModelCfg:
        pi05: bool = True
        action_horizon: int = 10
        action_dim: int = 32
        max_token_len: int = 200
        discrete_state_input: bool = True

    # 1. Explicit YAML overrides apply to both fields.
    yaml_openpi = OmegaConf.create(
        {"discrete_state_input": False, "max_token_len": 128}
    )
    overrides = extract_openpi_model_overrides(yaml_openpi)
    applied = apply_openpi_model_overrides(_FakeModelCfg(), overrides)
    assert applied.discrete_state_input is False
    assert applied.max_token_len == 128

    # 2. Generic template default (200 for pi0.5, 48 for pi0) does NOT clobber
    # non-default TrainConfig.model.max_token_len (e.g. 250 for pi05_dexjoco,
    # 96 for pi0_robocasa365_pretrain_human300).
    dexjoco_model = _FakeModelCfg(pi05=True, max_token_len=250)
    assert (
        apply_openpi_model_overrides(
            dexjoco_model, {"max_token_len": 200}
        ).max_token_len
        == 250
    )
    assert (
        apply_openpi_model_overrides(
            dexjoco_model, {"max_token_len": 300}
        ).max_token_len
        == 300
    )
    robocasa_model = _FakeModelCfg(pi05=False, max_token_len=96)
    assert (
        apply_openpi_model_overrides(
            robocasa_model, {"max_token_len": 48}
        ).max_token_len
        == 96
    )

    # Cross-family overrides (e.g. shared pi0.5 network on a pi0 upstream
    # TrainConfig, or vice versa) must still apply the target max_token_len.
    pi0_libero_model = _FakeModelCfg(pi05=False, max_token_len=48)
    cross_to_pi05 = apply_openpi_model_overrides(
        pi0_libero_model, {"pi05": True, "max_token_len": 200}
    )
    assert cross_to_pi05.pi05 is True
    assert cross_to_pi05.max_token_len == 200
    pi05_robolab_model = _FakeModelCfg(pi05=True, max_token_len=200)
    cross_to_pi0 = apply_openpi_model_overrides(
        pi05_robolab_model, {"pi05": False, "max_token_len": 48}
    )
    assert cross_to_pi0.pi05 is False
    assert cross_to_pi0.max_token_len == 48

    # 3. build_openpi_transforms (used by eval/RL/DAgger) forwards overrides to data.create.
    seen_models = []

    class _FakeDataFactory:
        def create(self, assets_dirs, model_config):
            seen_models.append(model_config)
            return types.SimpleNamespace(
                norm_stats={"state": {}},
                use_quantile_norm=False,
                data_transforms=types.SimpleNamespace(inputs=[], outputs=[]),
                model_transforms=types.SimpleNamespace(inputs=[], outputs=[]),
            )

    fake_train_cfg = types.SimpleNamespace(
        model=_FakeModelCfg(),
        assets_dirs="assets",
        data=_FakeDataFactory(),
    )
    fake_dataconfig = types.ModuleType("rlinf.models.embodiment.openpi.dataconfig")
    fake_dataconfig.get_openpi_config = lambda *args, **kwargs: fake_train_cfg
    monkeypatch.setitem(
        sys.modules, "rlinf.models.embodiment.openpi.dataconfig", fake_dataconfig
    )

    build_openpi_transforms(
        model_path="/tmp/fake",
        config_name="pi05_libero",
        data_kwargs={"norm_stats_path": "/tmp/norm_stats.json"},
        model_overrides=overrides,
    )
    assert len(seen_models) == 1
    assert seen_models[0].discrete_state_input is False
    assert seen_models[0].max_token_len == 128


def test_write_episode_parquet_batches_and_embeds_images(tmp_path):
    from io import BytesIO

    import datasets
    import pyarrow.parquet as pq

    from rlinf.data.storage.lerobot.writer import _write_episode_parquet

    features = datasets.Features(
        {
            "index": datasets.Value("int64"),
            "observation.state": datasets.Sequence(datasets.Value("float32")),
            "observation.images.cam_high": datasets.Image(),
        }
    )
    num_frames = 20  # Exceeds the 16-row write batch size.
    png_bytes = []
    for idx in range(num_frames):
        buf = BytesIO()
        Image.new("RGB", (4, 4), color=(idx * 10, 20, 30)).save(buf, format="PNG")
        png_bytes.append(buf.getvalue())

    out_path = tmp_path / "data" / "chunk-000" / "episode_000000.parquet"
    _write_episode_parquet(
        out_path,
        features,
        {
            "index": np.arange(num_frames, dtype=np.int64),
            "observation.state": np.zeros((num_frames, 4), dtype=np.float32),
            "observation.images.cam_high": [{"bytes": b} for b in png_bytes],
        },
    )

    assert out_path.is_file()
    assert not out_path.with_suffix(".parquet.tmp").exists()
    table = pq.read_table(out_path)
    assert table.num_rows == num_frames
    decoded = table["observation.images.cam_high"].to_pylist()
    with Image.open(BytesIO(decoded[-1]["bytes"])) as img:
        assert img.getpixel((0, 0)) == (190, 20, 30)


class _FakeLeRobotMeta:
    def __init__(self, root: Path, fps: int, features: dict, *, mkdir: bool = False):
        if mkdir:
            root.mkdir(parents=True, exist_ok=False)
        self.root = root
        self.fps = fps
        self.features = {
            **features,
            "index": {"dtype": "int64", "shape": (1,), "names": None},
            "frame_index": {"dtype": "int64", "shape": (1,), "names": None},
            "episode_index": {"dtype": "int64", "shape": (1,), "names": None},
            "task_index": {"dtype": "int64", "shape": (1,), "names": None},
            "timestamp": {"dtype": "float32", "shape": (1,), "names": None},
        }
        self.total_episodes = 0
        self.total_frames = 0
        self.tasks: dict[str, int] = {}
        self.saved: list[tuple[int, int, list[str], dict]] = []

    @classmethod
    def create(cls, *, repo_id, fps, root, robot_type, features, use_videos=False):
        del repo_id, robot_type, use_videos
        return cls(Path(root), fps, features, mkdir=True)

    def get_task_index(self, task: str):
        return self.tasks.get(task)

    def add_task(self, task: str):
        self.tasks[task] = len(self.tasks)

    def get_data_file_path(self, ep_index: int) -> Path:
        return Path(f"data/chunk-000/episode_{ep_index:06d}.parquet")

    def save_episode(self, ep_index, ep_length, ep_tasks, ep_stats):
        self.total_episodes += 1
        self.total_frames += ep_length
        self.saved.append((ep_index, ep_length, ep_tasks, ep_stats))


def _install_fake_lerobot_modules(
    monkeypatch, cameras, *, include_action: bool = False
):
    from types import ModuleType

    import datasets

    compute_stats_mod = ModuleType("lerobot.common.datasets.compute_stats")
    compute_stats_mod.auto_downsample_height_width = lambda arr: arr
    compute_stats_mod.sample_indices = lambda n: list(range(n))
    compute_stats_mod.get_feature_stats = lambda arr, axis, keepdims: {
        "min": np.min(arr, axis=axis, keepdims=keepdims),
        "max": np.max(arr, axis=axis, keepdims=keepdims),
        "mean": np.mean(arr, axis=axis, keepdims=keepdims),
        "std": np.std(arr, axis=axis, keepdims=keepdims),
        "count": np.array([len(arr)]),
    }
    compute_stats_mod.compute_episode_stats = lambda columns, features: {
        key: compute_stats_mod.get_feature_stats(
            np.asarray(columns[key]), axis=0, keepdims=True
        )
        for key, spec in features.items()
        if spec["dtype"] != "image"
    }

    hf_features = {
        "observation.state": datasets.Sequence(datasets.Value("float32")),
        **{f"observation.images.{cam}": datasets.Image() for cam in cameras},
        "index": datasets.Value("int64"),
        "frame_index": datasets.Value("int64"),
        "episode_index": datasets.Value("int64"),
        "task_index": datasets.Value("int64"),
        "timestamp": datasets.Value("float32"),
    }
    if include_action:
        hf_features["action"] = datasets.Sequence(datasets.Value("float32"))

    utils_mod = ModuleType("lerobot.common.datasets.utils")
    utils_mod.get_hf_features_from_features = lambda _feats: datasets.Features(
        hf_features
    )
    ds_mod = ModuleType("lerobot.common.datasets.lerobot_dataset")
    ds_mod.LeRobotDatasetMetadata = _FakeLeRobotMeta
    for mod_name, mod in (
        ("lerobot", ModuleType("lerobot")),
        ("lerobot.common", ModuleType("lerobot.common")),
        ("lerobot.common.datasets", ModuleType("lerobot.common.datasets")),
        ("lerobot.common.datasets.compute_stats", compute_stats_mod),
        ("lerobot.common.datasets.utils", utils_mod),
        ("lerobot.common.datasets.lerobot_dataset", ds_mod),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)


def _install_fake_h5py(monkeypatch):
    from types import ModuleType

    store: dict[Path, dict] = {}

    class _Dataset:
        def __init__(self, data):
            self._data = data

        def __getitem__(self, key):
            if key == ():
                return self._data
            return self._data[key]

    class _Group:
        def __init__(self, mapping: dict):
            self._mapping = mapping

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def create_group(self, name: str):
            return _Group(self._mapping.setdefault(name, {}))

        def create_dataset(self, name: str, data):
            node = self._mapping
            parts = name.split("/")
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = _Dataset(data)

        def __getitem__(self, key: str):
            node = self._mapping
            for part in key.split("/"):
                node = node[part]
            return _Group(node) if isinstance(node, dict) else node

    def _open_file(path, mode="r"):
        resolved = Path(path).resolve()
        if mode == "w":
            resolved.parent.mkdir(parents=True, exist_ok=True)
            resolved.touch()
            store[resolved] = {}
        return _Group(store[resolved])

    h5py_mod = ModuleType("h5py")
    h5py_mod.File = _open_file
    monkeypatch.setitem(sys.modules, "h5py", h5py_mod)
    return h5py_mod


def _encode_image(color: tuple[int, int, int], fmt: str = "PNG", **save_kw) -> bytes:
    from io import BytesIO

    buf = BytesIO()
    Image.new("RGB", (4, 4), color=color).save(buf, format=fmt, **save_kw)
    return buf.getvalue()


def test_write_embedded_episode_writes_parquet_and_validates_lengths(
    tmp_path, monkeypatch
):
    import pyarrow.parquet as pq

    from rlinf.data.storage.lerobot.writer import write_embedded_episode

    if importlib.util.find_spec("lerobot") is None:
        _install_fake_lerobot_modules(monkeypatch, ("cam_high",))

    meta = _FakeLeRobotMeta(
        tmp_path,
        fps=15,
        features={
            "observation.state": {"dtype": "float32", "shape": (2,), "names": None},
            "observation.images.cam_high": {
                "dtype": "image",
                "shape": (4, 4, 3),
                "names": ("height", "width", "channel"),
            },
        },
    )
    with pytest.raises(ValueError, match="Expected aligned, nonempty episode columns"):
        write_embedded_episode(
            meta,
            {"observation.state": np.zeros((2, 2), dtype=np.float32)},
            {"observation.images.cam_high": [_encode_image((255, 0, 0))]},
            "pick up cup",
        )
    with pytest.raises(ValueError, match="Expected aligned, nonempty episode columns"):
        write_embedded_episode(
            meta,
            {"observation.state": np.zeros((0, 2), dtype=np.float32)},
            {"observation.images.cam_high": []},
            "pick up cup",
        )

    write_embedded_episode(
        meta,
        {"observation.state": np.arange(6, dtype=np.float32).reshape(3, 2)},
        {"observation.images.cam_high": [_encode_image((255, 0, 0))] * 3},
        "pick up cup",
    )
    write_embedded_episode(
        meta,
        {"observation.state": np.ones((2, 2), dtype=np.float32)},
        {"observation.images.cam_high": [_encode_image((0, 255, 0))] * 2},
        "pick up cup",
    )

    assert meta.tasks == {"pick up cup": 0}
    assert (meta.total_episodes, meta.total_frames) == (2, 5)
    ep1_stats = meta.saved[1][3]["observation.images.cam_high"]
    np.testing.assert_allclose(ep1_stats["min"].reshape(-1), [0.0, 1.0, 0.0])
    np.testing.assert_allclose(ep1_stats["max"].reshape(-1), [0.0, 1.0, 0.0])

    table1 = pq.read_table(tmp_path / meta.get_data_file_path(1))
    assert table1["index"].to_pylist() == [3, 4]
    assert table1["frame_index"].to_pylist() == [0, 1]
    assert table1["episode_index"].to_pylist() == [1, 1]
    assert table1["task_index"].to_pylist() == [0, 0]
    np.testing.assert_allclose(table1["timestamp"].to_pylist(), [0.0, 1.0 / 15.0])


def test_rmbench_prepare_data_rgb_image_handles_xpl_rgb1_and_bgr_jpeg():
    from io import BytesIO

    from PIL import UnidentifiedImageError

    from toolkits.rmbench.prepare_data import _rgb_image

    # Unmarked JPEG storing BGR values (blue=(0, 0, 255) in RGB space) swaps back to red.
    bgr_jpeg = _encode_image((0, 0, 255), "JPEG", quality=100)
    for fmt, expected_fmt in (("jpeg", "JPEG"), ("png", "PNG")):
        with Image.open(BytesIO(_rgb_image(bgr_jpeg, image_format=fmt))) as img:
            assert img.format == expected_fmt
            r, g, b = img.getpixel((0, 0))
            assert r > 240 and g < 15 and b < 15

    # Marked JPEG with an XPL-RGB1 COM segment (after another COM segment) passes through unchanged.
    raw = _encode_image((255, 0, 0), "JPEG", quality=100)
    other_com = b"\xff\xfe" + (len(b"OTHER\x00") + 2).to_bytes(2, "big") + b"OTHER\x00"
    xpl_com = b"\xff\xfe" + (len(b"XPL-RGB1") + 2).to_bytes(2, "big") + b"XPL-RGB1"
    marked = raw[:2] + other_com + xpl_com + raw[2:]
    assert _rgb_image(marked) == marked

    # Malformed JPEG segment with seg_len < 2 breaks out cleanly without looping.
    with pytest.raises((UnidentifiedImageError, OSError)):
        _rgb_image(b"\xff\xd8\xff\xfe\x00\x01\xff\xfe\x00\x00")

    # Non-JPEG bytes skip COM scanning and swap channels.
    png_bytes = _encode_image((0, 0, 255), "PNG")
    with Image.open(BytesIO(_rgb_image(png_bytes, image_format="png"))) as img:
        assert img.format == "PNG" and img.getpixel((0, 0)) == (255, 0, 0)
    with pytest.raises(ValueError, match="image_format"):
        _rgb_image(png_bytes, image_format="webp")


def test_rmbench_prepare_data_update_stats_windows_and_tail_padding():
    from toolkits.rmbench.prepare_data import _update_stats

    class _Recorder:
        def __init__(self):
            self.batches: list[np.ndarray] = []

        def update(self, batch: np.ndarray) -> None:
            self.batches.append(np.asarray(batch))

    delta_mask = np.array([True] * 6 + [False] + [True] * 6 + [False], dtype=bool)

    def _aloha_delta_transform(item: dict) -> dict:
        actions = item["actions"].copy()
        actions[:, delta_mask] -= item["state"][delta_mask]
        return {"state": item["state"], "actions": actions}

    num_frames = 260  # Crosses the 256-frame batch boundary in _update_stats.
    states = np.arange(num_frames * 14, dtype=np.float32).reshape(num_frames, 14)
    actions = states + 10.0
    stats = {"state": _Recorder(), "actions": _Recorder()}

    _update_stats(stats, _aloha_delta_transform, {}, states, actions, np.arange(4))

    assert [b.shape for b in stats["state"].batches] == [(256, 14), (4, 14)]
    assert [b.shape for b in stats["actions"].batches] == [(256 * 4, 14), (4 * 4, 14)]
    last_window = stats["actions"].batches[-1][-4:]
    # At the final frame (index 259), all 4 horizon offsets clamp to frame 259.
    np.testing.assert_allclose(last_window[:, 0], 10.0)
    np.testing.assert_allclose(last_window[:, 6], actions[-1, 6])


def test_rmbench_prepare_data_contract(tmp_path, monkeypatch):
    import json
    from io import BytesIO
    from types import ModuleType, SimpleNamespace

    import pyarrow.parquet as pq

    from toolkits.rmbench.prepare_data import CAMERAS, FEATURES, prepare_data

    # Stub optional lerobot and h5py so this test runs in CPU-only CI.
    h5py = _install_fake_h5py(monkeypatch)
    _install_fake_lerobot_modules(monkeypatch, CAMERAS, include_action=True)

    requested_configs: list[str] = []
    dataconfig_mod = ModuleType("rlinf.models.embodiment.openpi.dataconfig")
    dataconfig_mod.get_openpi_config = lambda name: (
        requested_configs.append(name)
        or SimpleNamespace(
            data=SimpleNamespace(policy_transforms=lambda: SimpleNamespace(inputs=[])),
            model=SimpleNamespace(action_horizon=4),
        )
    )
    monkeypatch.setitem(
        sys.modules, "rlinf.models.embodiment.openpi.dataconfig", dataconfig_mod
    )

    raw_red = _encode_image((255, 0, 0), "JPEG", quality=95)
    xpl_red = (
        raw_red[:2]
        + b"\xff\xfe"
        + (len(b"XPL-RGB1") + 2).to_bytes(2, "big")
        + b"XPL-RGB1"
        + raw_red[2:]
    )

    def _write_episode(
        path: Path,
        *,
        fps: int = 15,
        frames: int = 3,
        state_val: float = 1.0,
        action_val: float = 2.0,
        arm_dim: int = 6,
        instructions: list[str] | None = None,
        image_bytes: bytes = xpl_red,
    ) -> None:
        with h5py.File(path, "w") as ep:
            ep.create_dataset("additional_info/frequency", data=fps)
            ep.create_dataset(
                "instructions",
                data=json.dumps(["pick cup"] if instructions is None else instructions),
            )
            for group_name, val in (("state", state_val), ("action", action_val)):
                grp = ep.create_group(group_name)
                for field, dim in (
                    ("left_arm_joint_states", arm_dim),
                    ("left_ee_joint_states", 1),
                    ("right_arm_joint_states", arm_dim),
                    ("right_ee_joint_states", 1),
                ):
                    grp.create_dataset(
                        field, data=np.full((frames, dim), val, dtype=np.float32)
                    )
            for source in CAMERAS.values():
                ep.create_dataset(
                    f"vision/{source}/colors", data=[image_bytes] * frames
                )

    # 1. Missing task dirs and under-sized tasks fail before creating output dirs.
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    with pytest.raises(ValueError, match="task/aloha_agilex/data"):
        prepare_data(empty_root, tmp_path / "out_empty")
    assert not (tmp_path / "out_empty").exists()

    short_root = tmp_path / "short"
    for task_name, count in (("task_a", 6), ("task_b", 5)):
        for i in range(count):
            _write_episode(
                short_root / f"{task_name}/aloha_agilex/data/ep_{i:02d}.hdf5"
            )
    with pytest.raises(ValueError, match="Expected more than 5 episodes"):
        prepare_data(short_root, tmp_path / "out_short")
    assert not (tmp_path / "out_short").exists()

    # 2. Deterministic 5-episode val split, ~ expansion, and train-only norm_stats.
    fake_home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(fake_home))
    val_indices = set(np.random.default_rng(42).permutation(6)[:5])
    for i in range(6):
        is_val = i in val_indices
        _write_episode(
            fake_home / f"raw/observe_and_pickup/aloha_agilex/data/ep_{i:02d}.hdf5",
            state_val=1000.0 if is_val else 1.0,
            action_val=2000.0 if is_val else 2.0,
        )
    prepare_data(Path("~/raw"), Path("~/out"))

    out_dir = fake_home / "out"
    train_parquets = sorted((out_dir / "train/data/chunk-000").glob("*.parquet"))
    val_parquets = sorted((out_dir / "val/data/chunk-000").glob("*.parquet"))
    assert (len(train_parquets), len(val_parquets)) == (1, 5)
    assert set(FEATURES).issubset(set(pq.read_table(train_parquets[0]).column_names))
    norm_stats = json.loads((out_dir / "norm_stats.json").read_text())["norm_stats"]
    np.testing.assert_allclose(norm_stats["state"]["mean"], np.full(14, 1.0))
    np.testing.assert_allclose(norm_stats["actions"]["mean"], np.full(14, 2.0))

    # 3. val_episodes_per_task=0, config_name forwarding, and image_format="png".
    bgr_jpeg = _encode_image((10, 20, 200), "JPEG", quality=100)
    small_root = tmp_path / "small"
    for i in range(2):
        _write_episode(
            small_root / f"task_a/aloha_agilex/data/ep_{i:02d}.hdf5",
            image_bytes=bgr_jpeg,
        )
    out_all_train = tmp_path / "out_all_train"
    prepare_data(
        small_root,
        out_all_train,
        val_episodes_per_task=0,
        config_name="custom_rmbench",
        image_format="png",
    )
    all_train_parquets = sorted(
        (out_all_train / "train/data/chunk-000").glob("*.parquet")
    )
    assert len(all_train_parquets) == 2 and not (out_all_train / "val").exists()
    assert requested_configs[-1] == "custom_rmbench"
    png_cell = (
        pq.read_table(all_train_parquets[0])
        .column("observation.images.cam_high")[0]
        .as_py()
    )
    assert png_cell["bytes"].startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(BytesIO(png_cell["bytes"])) as decoded:
        pixel = np.asarray(decoded.convert("RGB"))[0, 0]
    assert int(pixel[0]) > 180 and int(pixel[2]) < 30

    # 4. Parameter and episode content validation errors.
    for kw, pattern in (
        ({"val_episodes_per_task": -1}, "val_episodes_per_task >= 0"),
        ({"image_format": "webp"}, "image_format"),
    ):
        out_bad = tmp_path / f"out_bad_{next(iter(kw))}"
        with pytest.raises(ValueError, match=pattern):
            prepare_data(small_root, out_bad, **kw)
        assert not out_bad.exists()

    for name, ep_kw, pattern in (
        ("bad_fps", {"fps": 30}, "Expected 15 Hz"),
        ("bad_dim", {"arm_dim": 5}, "Expected aligned, nonempty 14D"),
        ("empty_instr", {"instructions": []}, r"non-empty instructions.*ep_00\.hdf5"),
    ):
        bad_root = tmp_path / name
        _write_episode(bad_root / "task_a/aloha_agilex/data/ep_00.hdf5", **ep_kw)
        with pytest.raises(ValueError, match=pattern):
            prepare_data(bad_root, tmp_path / f"out_{name}", val_episodes_per_task=0)


@pytest.mark.parametrize("phase", ["first_reset", "step", "next_reset"])
def test_data_collector_stop_requests_stop_and_closes_resources(probe_pool, phase):
    cfg = OmegaConf.create(
        {
            "runner": {
                "num_data_episodes": 2,
                "record_task_description": False,
                "logger": {"log_path": "."},
            },
            "env": {"eval": {"max_episode_steps": 10}},
        }
    )
    wg = probe_pool.get(make_probe_data_collector_cls(), _DATA_COLLECTOR_DEFAULT_CFG)

    async def _scenario(collector, cur_phase=phase):
        collector.action_dim = 1
        collector._target_step_period = 60
        collector.manual_episode_control_only = False
        collector.log_info = Mock()
        ready = asyncio.Event()
        loop = asyncio.get_running_loop()
        release = threading.Event()
        obs = {"states": torch.zeros(1, 2)}

        def wait_for_stop():
            loop.call_soon_threadsafe(ready.set)
            assert release.wait(3), "collector stop did not interrupt Pico wait"

        def reset(**kwargs):
            if cur_phase == "first_reset" or (cur_phase == "next_reset" and kwargs):
                wait_for_stop()
                raise KeyboardInterrupt()
            return obs, {}

        def step(action):
            if cur_phase == "step":
                wait_for_stop()
            done = torch.tensor([cur_phase == "next_reset"])
            return obs, done.float(), done, torch.tensor([False]), {}

        collector.replay_buffer = Mock()
        collector.env = SimpleNamespace(
            reset=reset,
            step=step,
            supports_cooperative_stop=True,
            request_stop=Mock(side_effect=release.set),
            close=Mock(),
        )
        task = asyncio.create_task(collector.run())
        await asyncio.wait_for(ready.wait(), 3)
        await asyncio.wait_for(collector.stop(), 2)
        await task
        await collector.stop()

        assert collector.replay_buffer.add_trajectories.call_count == int(
            cur_phase == "next_reset"
        )
        collector.env.request_stop.assert_called_once_with()
        collector.env.close.assert_called_once_with()
        collector.replay_buffer.close.assert_called_once_with()

    wg.run_scenario(cfg, _scenario).wait()


def test_collect_launcher_skips_cooperative_stop_for_blocking_envs(monkeypatch):
    module = _load_real_data_collector(monkeypatch)
    stop_called = False

    def stop():
        nonlocal stop_called
        stop_called = True
        return SimpleNamespace(wait=lambda: None)

    def run():
        def wait():
            raise KeyboardInterrupt()

        return SimpleNamespace(wait=wait)

    collector = SimpleNamespace(
        supports_cooperative_stop=lambda: SimpleNamespace(wait=lambda: [False]),
        run=run,
        stop=stop,
    )

    with pytest.raises(KeyboardInterrupt):
        module._run_collection(lambda: collector)

    assert not stop_called


def test_arx5_sft_public_builder_reads_export_and_applies_full_pipeline(
    tmp_path, monkeypatch
):
    pytest.importorskip("lerobot")
    import sentencepiece

    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ModuleNotFoundError:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    from rlinf.data.datasets.openpi import build_openpi_sft_dataloader
    from rlinf.data.storage.lerobot.compat import add_frame_to_dataset
    from rlinf.models.embodiment.openpi.transforms import download, normalize

    # Replace only the remote tokenizer asset with a real, small SentencePiece model.
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("pick up the cube\nmove the arm\nplace the cube\n")
    sentencepiece.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(tmp_path / "tokenizer"),
        vocab_size=24,
        hard_vocab_limit=False,
    )
    original_download = download.maybe_download

    def local_tokenizer(url, **kwargs):
        if str(url).endswith("tokenizer.model"):
            return tmp_path / "tokenizer.model"
        return original_download(url, **kwargs)

    monkeypatch.setattr(download, "maybe_download", local_tokenizer)

    root = tmp_path / "dataset"
    features = {
        key: {
            "dtype": "image",
            "shape": (3, 16, 16),
            "names": ["channels", "height", "width"],
        }
        for key in ["image", "extra_view_image-0", "extra_view_image-1"]
    }
    features.update(
        {
            key: {"dtype": "float32", "shape": (20,), "names": None}
            for key in ["state", "actions"]
        }
    )
    writer = LeRobotDataset.create(
        repo_id="test/arx5", root=root, fps=20, features=features, use_videos=False
    )
    state = np.zeros(20, dtype=np.float32)
    state[[5, 9, 14, 18]] = 1.0
    actions = np.zeros(20, dtype=np.float32)
    actions[[3, 7, 13, 17]] = 1.0
    for _ in range(4):
        frame = {
            key: np.zeros((16, 16, 3), dtype=np.uint8)
            for key in ["image", "extra_view_image-0", "extra_view_image-1"]
        }
        add_frame_to_dataset(
            writer,
            {
                **frame,
                "state": state.copy(),
                "actions": actions.copy(),
                "task": "pick up the cube",
            },
        )
    writer.save_episode()
    norm_dir = tmp_path / "stats"
    normalize.save(
        norm_dir,
        {
            key: normalize.NormStats(
                mean=np.zeros(20),
                std=np.ones(20),
                q01=np.full(20, -2.0),
                q99=np.full(20, 2.0),
            )
            for key in ["state", "actions"]
        },
    )
    cfg = OmegaConf.create(
        {
            "data": {"num_workers": 0},
            "actor": {
                "seed": 0,
                "micro_batch_size": 2,
                "eval_batch_size": 1,
                "model": {
                    "model_path": str(tmp_path / "model"),
                    "num_action_chunks": 20,
                    "openpi": {
                        "config_name": "pi05_dualarx5_tcp_rot6d",
                        "model_action_dim": 32,
                        "max_token_len": 200,
                    },
                    "openpi_data": {
                        "norm_stats_path": str(norm_dir / "norm_stats.json")
                    },
                },
            },
        }
    )
    loader, config = build_openpi_sft_dataloader(
        cfg, world_size=1, rank=0, data_paths=str(root)
    )
    observation, action_batch = next(iter(loader))
    assert config.action_sequence_keys == ("actions",)
    assert action_batch.shape == (2, 20, 32)
    assert observation.state.shape == (2, 32)
    assert observation.tokenized_prompt.shape == (2, 200)
    assert all(image.shape == (2, 3, 224, 224) for image in observation.images.values())
    assert torch.isfinite(action_batch).all()


@pytest.mark.placement
def test_collect_launcher_sigint(tmp_path):
    import signal

    driver = tmp_path / "driver.py"
    driver.write_text(
        textwrap.dedent(
            """\
            import os
            import threading
            import time
            from pathlib import Path
            from types import SimpleNamespace

            def simulated_driver():
                import ray

                import rlinf.envs.real as real
                from omegaconf import OmegaConf
                from rlinf.scheduler import Cluster, NodePlacementStrategy

                real.RealWorldEnv = object
                from examples.embodiment.collect_real_data import (
                    DataCollector,
                    _run_collection,
                )

                markers = Path(os.environ["RLINF_LOG_DIR"])

                class SimulatedCollector(DataCollector):
                    def _build_env(self, cfg):
                        del cfg
                        self._release = threading.Event()
                        return SimpleNamespace(
                            action_space=SimpleNamespace(shape=(1,)),
                            supports_cooperative_stop=True,
                            request_stop=self._release.set,
                            close=lambda: (markers / "parked").touch(),
                        )

                    def _build_replay_buffer(self, cfg):
                        del cfg
                        return SimpleNamespace(
                            close=lambda: (markers / "flushed").touch()
                        )

                    def _run_collection(self):
                        (markers / "waiting").touch()
                        if not self._release.wait(60):
                            raise RuntimeError("stop RPC never arrived")
                        raise KeyboardInterrupt

                # Use a private Ray instance. Never submit work to an existing robot cluster.
                cluster = Cluster(num_nodes=1)
                cfg = OmegaConf.create(
                    {"runner": {"num_data_episodes": 1}, "env": {"eval": {}}}
                )
                wg = SimulatedCollector.create_group(cfg).launch(
                    cluster=cluster,
                    name="collection",
                    placement_strategy=NodePlacementStrategy([0]),
                    disable_distributed_log=True,
                    failover=False,
                )
                try:
                    _run_collection(lambda: wg)
                    assert (markers / "parked").exists() and (
                        markers / "flushed"
                    ).exists()
                    print("parking acknowledged before driver exit", flush=True)
                finally:
                    wg.shutdown()
                    ray.shutdown()

            simulated_driver()
            """
        )
    )
    root = Path(__file__).resolve().parents[2]
    # Only substitute the driver's hardware setup; keep the real shell pipeline.
    shim = tmp_path / "python"
    shim.write_text('#!/bin/sh\nexec "$TEST_PYTHON" "$TEST_DRIVER"\n')
    shim.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "TEST_PYTHON": sys.executable,
        "TEST_DRIVER": str(driver),
        "RLINF_LOG_DIR": str(tmp_path),
        "RAY_ADDRESS": "local",
    }
    proc = subprocess.Popen(
        ["bash", "examples/embodiment/collect_data.sh"],
        cwd=root,
        env=env,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 90
        while not (tmp_path / "waiting").exists():
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        assert os.getpgid(proc.pid) == proc.pid
        os.killpg(proc.pid, signal.SIGINT)
        assert proc.wait(timeout=30) == 0
        assert (
            "parking acknowledged before driver exit"
            in (tmp_path / "run_embodiment.log").read_text()
        )
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=10)


def test_dynamic_rollout_result_topk_roundtrip_pack_and_zero_response_padding(
    monkeypatch,
):
    from rlinf.data.schema.actor_batch import pad_actor_batch_rows
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult

    # 1. Include a 0-response-token row at index 0 to verify 2-D (0, K) preservation.
    r_empty = DynamicRolloutResult(
        num_sequence=1,
        group_size=1,
        idx_to_traj=[0],
        input_ids=[[1, 2]],
        prompt_lengths=[2],
        response_lengths=[0],
        is_end=[False],
        rewards=[1.0],
        rollout_topk_ids=[[]],
        rollout_topk_logprobs=[[]],
    )
    r_turn0 = DynamicRolloutResult(
        num_sequence=1,
        group_size=1,
        idx_to_traj=[0],
        input_ids=[[1, 2, 3, 4]],
        prompt_lengths=[2],
        response_lengths=[2],
        is_end=[False],
        rewards=[1.0],
        rollout_topk_ids=[[[3, 5], [4, 6]]],
        rollout_topk_logprobs=[[[-0.3, -1.5], [-0.4, -1.2]]],
    )
    r_turn1 = DynamicRolloutResult(
        num_sequence=1,
        group_size=1,
        idx_to_traj=[0],
        input_ids=[[1, 2, 3, 4, 5, 6, 7]],
        prompt_lengths=[4],
        response_lengths=[3],
        is_end=[True],
        rewards=[1.0],
        rollout_topk_ids=[[[5, 7], [6, 8], [7, 9]]],
        rollout_topk_logprobs=[[[-0.2, -1.6], [-0.5, -1.1], [-0.6, -1.0]]],
    )
    r_no_topk = DynamicRolloutResult(
        num_sequence=1,
        group_size=1,
        idx_to_traj=[0],
        input_ids=[[1, 2, 3]],
        prompt_lengths=[1],
        response_lengths=[2],
        is_end=[True],
        rewards=[0.0],
    )

    with pytest.raises(ValueError, match="rollout_topk_ids"):
        DynamicRolloutResult.merge_result_list([r_turn0, r_no_topk])
    # Failed merge must not mutate caller fields in place.
    assert r_turn0.rewards == [1.0]

    merged = DynamicRolloutResult.merge_result_list([r_empty, r_turn0, r_turn1])
    assert len(merged.rollout_topk_ids) == 3
    assert len(merged.rollout_topk_logprobs) == 3

    split = DynamicRolloutResult.split_results(merged, [1, 1, 1])
    assert split[0].rollout_topk_ids == r_empty.rollout_topk_ids
    assert split[1].rollout_topk_ids == r_turn0.rollout_topk_ids
    assert split[2].rollout_topk_logprobs == r_turn1.rollout_topk_logprobs

    batch = merged.to_actor_batch()
    assert batch["rollout_topk_ids"][0].shape == (0, 2)
    assert batch["rollout_topk_logprobs"][0].shape == (0, 2)
    assert batch["rollout_topk_ids"][1].shape == (2, 2)
    assert batch["rollout_topk_ids"][2].shape == (3, 2)
    assert batch["rollout_topk_logprobs"][2].dtype == torch.float32

    materialized = DynamicRolloutResult.materialize_actor_batch(
        batch, seq_length=8, pad_token=0, device="cpu"
    )
    assert isinstance(materialized["rollout_topk_ids"], list)
    assert isinstance(materialized["rollout_topk_logprobs"], list)
    assert materialized["rollout_topk_ids"][0].shape == (0, 2)
    assert materialized["rollout_topk_ids"][1].shape == (2, 2)
    assert materialized["input_ids"].shape == (3, 8)

    # 2. pack_traj_batch genuinely folds disjoint prefix+suffix turns and aligns top-K heads.
    packable = DynamicRolloutResult.merge_result_list(
        [r_turn0, r_turn1]
    ).to_actor_batch()
    packed = DynamicRolloutResult.pack_traj_batch({}, packable)
    assert len(packed["input_ids"]) == 1
    assert packed["response_mask"][0].tolist() == [
        False,
        False,
        True,
        True,
        True,
        True,
        True,
    ]
    assert torch.equal(
        packed["rollout_topk_ids"][0],
        torch.tensor([[3, 5], [4, 6], [5, 7], [6, 8], [7, 9]], dtype=torch.long),
    )
    assert torch.allclose(
        packed["rollout_topk_logprobs"][0],
        torch.tensor(
            [[-0.3, -1.5], [-0.4, -1.2], [-0.2, -1.6], [-0.5, -1.1], [-0.6, -1.0]],
            dtype=torch.float32,
        ),
    )

    # 3. pad_actor_batch_rows pads dummy rows to (0, K) even when row 0 is empty.
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    padded = pad_actor_batch_rows(batch, divisor=4, dp_group=None, device="cpu")
    assert len(padded["input_ids"]) == 4
    assert padded["rollout_topk_ids"][3].shape == (0, 2)
    assert padded["rollout_topk_logprobs"][3].shape == (0, 2)

    # Even if row 0 is a degenerate (0,) or empty-group (0, 0) tensor, trailing dim
    # is inferred from the first non-zero-width row and pack_traj_batch handles it.
    empty_only_batch = r_empty.to_actor_batch()
    assert empty_only_batch["rollout_topk_ids"][0].shape == (0, 0)
    turn0_batch = r_turn0.to_actor_batch()
    mixed_zero_width = {
        key: (
            empty_only_batch[key] + turn0_batch[key]
            if isinstance(empty_only_batch[key], list)
            else torch.cat([empty_only_batch[key], turn0_batch[key]], dim=0)
        )
        for key in empty_only_batch
    }
    padded_zero_width = pad_actor_batch_rows(
        mixed_zero_width, divisor=4, dp_group=None, device="cpu"
    )
    assert padded_zero_width["rollout_topk_ids"][2].shape == (0, 2)
    assert padded_zero_width["rollout_topk_ids"][3].shape == (0, 2)
    assert padded_zero_width["rollout_topk_logprobs"][3].shape == (0, 2)

    packed_with_empty = DynamicRolloutResult.pack_traj_batch({}, mixed_zero_width)
    assert len(packed_with_empty["input_ids"]) == 1
    assert torch.equal(
        packed_with_empty["rollout_topk_ids"][0], turn0_batch["rollout_topk_ids"][0]
    )
    assert torch.allclose(
        packed_with_empty["rollout_topk_logprobs"][0],
        turn0_batch["rollout_topk_logprobs"][0],
    )

    degen_batch = {
        **batch,
        "rollout_topk_ids": [
            torch.zeros((0,), dtype=torch.long),
            *batch["rollout_topk_ids"][1:],
        ],
    }
    padded_degen = pad_actor_batch_rows(
        degen_batch, divisor=4, dp_group=None, device="cpu"
    )
    assert padded_degen["rollout_topk_ids"][3].shape == (0, 2)


def test_render_incremental_user_delta():
    from rlinf.data.multimodal_episode import render_incremental_user_delta

    class _ChatProcessor:
        tokenizer = type("_Tok", (), {"eos_token": "<|im_end|>"})()

        def apply_chat_template(
            self, messages, *, tokenize=False, add_generation_prompt=True, **kwargs
        ):
            del tokenize, kwargs
            parts = [
                f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
            ]
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n")
            return "".join(parts)

    full, no_eos = render_incremental_user_delta(
        _ChatProcessor(), {"role": "user", "content": "obs1"}, {}
    )
    assert (
        full == "<|im_end|>\n<|im_start|>user\nobs1<|im_end|>\n<|im_start|>assistant\n"
    )
    assert no_eos == "\n<|im_start|>user\nobs1<|im_end|>\n<|im_start|>assistant\n"

    # Fallback when template omits message content.
    class _OpaqueProcessor:
        tokenizer = type("_Tok", (), {"eos_token": "<eos>"})()

        def apply_chat_template(
            self, messages, *, tokenize=False, add_generation_prompt=True, **kwargs
        ):
            del tokenize, kwargs
            return f"PREFIX[{len(messages)}]" + (
                "<eos>GEN" if add_generation_prompt else ""
            )

    full2, no_eos2 = render_incremental_user_delta(
        _OpaqueProcessor(), {"role": "user", "content": "x"}, {}
    )
    assert full2.endswith("<eos>GEN")
    assert no_eos2 == full2


def test_dynamic_rollout_result_multimodal_merge_split_and_batch(monkeypatch):
    from rlinf.data.schema.actor_batch import pad_actor_batch_rows
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult

    r0 = DynamicRolloutResult(
        num_sequence=1,
        group_size=1,
        idx_to_traj=[0],
        prompt_lengths=[2],
        response_lengths=[3],
        input_ids=[[1, 2, 3, 4, 5]],
        rollout_logprobs=[[-0.1, 0.0, -0.2]],
        response_mask=[[False, False, True, False, True]],
        multi_modal_inputs=[{"pixel_values": torch.ones(2, 3)}],
        is_end=[True],
        rewards=[1.0],
    )
    r1 = DynamicRolloutResult(
        num_sequence=1,
        group_size=1,
        idx_to_traj=[0],
        prompt_lengths=[1],
        response_lengths=[2],
        input_ids=[[6, 7, 8]],
        rollout_logprobs=[[-0.3, -0.4]],
        response_mask=[[False, True, True]],
        multi_modal_inputs=[{"pixel_values": torch.zeros(1, 3)}],
        is_end=[True],
        rewards=[0.0],
    )
    r_text = DynamicRolloutResult(
        num_sequence=1,
        group_size=1,
        idx_to_traj=[0],
        prompt_lengths=[2],
        response_lengths=[2],
        input_ids=[[10, 11, 12, 13]],
        rollout_logprobs=[[-0.5, -0.6]],
        is_end=[True],
        rewards=[0.5],
    )
    merged = DynamicRolloutResult.merge_result_list([r0, r1])
    assert len(merged.multi_modal_inputs) == 2
    assert len(merged.response_mask) == 2
    split = DynamicRolloutResult.split_results(merged, [1, 1])
    assert split[0].response_mask == r0.response_mask
    assert split[1].multi_modal_inputs[0]["pixel_values"].shape == (1, 3)

    # Mixed text-only + multimodal merge_result_list in BOTH orders backfills
    # default response_mask and None multi_modal_inputs without row misalignment.
    for pair, mm_idx, text_idx in (([r_text, r0], 1, 0), ([r0, r_text], 0, 1)):
        mixed = DynamicRolloutResult.merge_result_list(pair)
        assert mixed.num_sequence == 2
        assert mixed.response_mask is not None and len(mixed.response_mask) == 2
        assert mixed.response_mask[text_idx] == [False, False, True, True]
        assert mixed.response_mask[mm_idx] == r0.response_mask[0]
        assert (
            mixed.multi_modal_inputs is not None and len(mixed.multi_modal_inputs) == 2
        )
        assert mixed.multi_modal_inputs[text_idx] is None
        assert mixed.multi_modal_inputs[mm_idx]["pixel_values"].shape == (2, 3)
        # Splitting back omits multi_modal_inputs on the text-only slice.
        parts = DynamicRolloutResult.split_results(mixed, [1, 1])
        assert parts[text_idx].multi_modal_inputs is None
        assert parts[mm_idx].multi_modal_inputs is not None

    # Mixed text-only + multimodal merge_batches in BOTH orders never raises
    # KeyError or drops multi_modal_inputs.
    text_batch = r_text.to_actor_batch()
    mm_batch = r0.to_actor_batch()
    assert "multi_modal_inputs" not in text_batch
    assert "multi_modal_inputs" in mm_batch
    assert len(mm_batch["attention_mask"][0]) == 5
    assert len(mm_batch["rollout_logprobs"][0]) == 5
    for pair, mm_idx, text_idx in (
        ([text_batch, mm_batch], 1, 0),
        ([mm_batch, text_batch], 0, 1),
    ):
        merged_mixed = DynamicRolloutResult.merge_batches(pair, group_size=1)
        assert len(merged_mixed["multi_modal_inputs"]) == 2
        assert merged_mixed["multi_modal_inputs"][text_idx] is None
        assert merged_mixed["multi_modal_inputs"][mm_idx]["pixel_values"].shape == (
            2,
            3,
        )

    # All-None multi_modal_inputs is omitted by to_actor_batch.
    r_all_none = DynamicRolloutResult(
        num_sequence=1,
        group_size=1,
        idx_to_traj=[0],
        prompt_lengths=[1],
        response_lengths=[1],
        input_ids=[[1, 2]],
        response_mask=[[False, True]],
        multi_modal_inputs=[None],
        is_end=[True],
        rewards=[0.0],
    )
    assert "multi_modal_inputs" not in r_all_none.to_actor_batch()

    batch = merged.to_actor_batch()
    assert batch["response_mask"][0].tolist() == [False, False, True, False, True]
    assert len(batch["multi_modal_inputs"]) == 2
    # pack_traj_batch leaves multimodal batches unpacked even when turns share a prefix.
    packable = DynamicRolloutResult(
        num_sequence=2,
        group_size=1,
        idx_to_traj=[0, 0],
        prompt_lengths=[2, 4],
        response_lengths=[1, 1],
        input_ids=[[1, 2, 3], [1, 2, 3, 4, 5]],
        rollout_logprobs=[[-0.1], [-0.2]],
        response_mask=[[False, False, True], [False, False, False, False, True]],
        multi_modal_inputs=[
            {"pixel_values": torch.ones(1, 3)},
            {"pixel_values": torch.zeros(2, 3)},
        ],
        is_end=[False, True],
        rewards=[1.0, 1.0],
    ).to_actor_batch()
    packed = DynamicRolloutResult.pack_traj_batch({}, packable)
    assert packed is packable
    materialized = DynamicRolloutResult.materialize_actor_batch(
        batch, seq_length=6, pad_token=0
    )
    assert materialized["input_ids"].shape == (2, 6)
    assert len(materialized["multi_modal_inputs"]) == 2

    # pad_actor_batch_rows pads multi_modal_inputs with None and NEVER puts None
    # into empty TokenRows when a DP rank has 0 rows.
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda tensor, op=None, group=None: tensor.fill_(2),
    )
    padded_mm = pad_actor_batch_rows(mm_batch, divisor=2, dp_group=None, device="cpu")
    assert len(padded_mm["input_ids"]) == 2
    assert torch.is_tensor(padded_mm["input_ids"][1])
    assert padded_mm["attention_mask"][1].tolist() == [True]
    assert padded_mm["multi_modal_inputs"][0] is not None
    assert padded_mm["multi_modal_inputs"][1] is None

    empty_batch = {
        "idx_to_traj": [],
        "input_ids": [],
        "attention_mask": [],
        "position_ids": [],
        "response_mask": [],
        "multi_modal_inputs": [],
        "prompt_lengths": torch.empty(0, dtype=torch.int32),
        "response_lengths": torch.empty(0, dtype=torch.int32),
        "rewards": torch.empty(0, dtype=torch.float32),
        "is_end": torch.empty(0, dtype=torch.bool),
    }
    padded_empty = pad_actor_batch_rows(
        empty_batch, divisor=2, dp_group=None, device="cpu"
    )
    assert len(padded_empty["input_ids"]) == 2
    assert all(
        torch.is_tensor(t) and t.dtype == torch.long for t in padded_empty["input_ids"]
    )
    assert all(
        torch.is_tensor(t) and t.tolist() == [True]
        for t in padded_empty["attention_mask"]
    )
    assert all(
        torch.is_tensor(t) and t.tolist() == [False]
        for t in padded_empty["response_mask"]
    )
    assert padded_empty["multi_modal_inputs"] == [None, None]


def test_normalize_rollout_result_to_dynamic():
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult, RolloutResult
    from rlinf.utils.actor_batch_ops import normalize_rollout_result_to_dynamic

    result = RolloutResult(
        num_sequence=2,
        group_size=2,
        prompt_lengths=[2, 3],
        prompt_ids=[[10, 11], [20, 21, 22]],
        response_lengths=[3, 2],
        response_ids=[[12, 13, 14], [23, 24]],
        is_end=[True, False],
        rewards=torch.tensor([1.0, 0.0]),
        response_mask=[[1, 0, 1], [1, 1]],
        rollout_logprobs=[[-0.1, -0.2, -0.3], [-0.4, -0.5]],
        recomputed_logprobs=torch.tensor(
            [[-0.11, -0.21, -0.31, 99.0], [-0.41, -0.51, 99.0, 99.0]]
        ),
        ref_logprobs=torch.tensor(
            [[-0.12, -0.22, -0.32, 0.0], [-0.42, -0.52, 0.0, 0.0]]
        ),
        values=torch.tensor([[0.5, 0.6, 0.7, 0.0], [0.1, 0.2, 0.0, 0.0]]),
        returns=torch.tensor([[1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]),
        advantages=[0.75, -0.75],
        multi_modal_inputs=[{"pixel_values": torch.ones(2, 3)}, None],
        group_id=7,
        task_name="math",
    )

    dynamic = normalize_rollout_result_to_dynamic(result)
    assert isinstance(dynamic, DynamicRolloutResult)
    assert normalize_rollout_result_to_dynamic(dynamic) is dynamic
    assert dynamic.idx_to_traj == [0, 1]
    assert dynamic.input_ids == [[10, 11, 12, 13, 14], [20, 21, 22, 23, 24]]
    assert dynamic.response_mask == [
        [False, False, True, False, True],
        [False, False, False, True, True],
    ]
    assert dynamic.group_id == 7
    assert dynamic.task_name == "math"

    batch = dynamic.to_actor_batch()
    assert [row.tolist() for row in batch["input_ids"]] == dynamic.input_ids
    assert [row.tolist() for row in batch["response_mask"]] == dynamic.response_mask
    torch.testing.assert_close(
        batch["recomputed_logprobs"][0],
        torch.tensor([0.0, 0.0, -0.11, -0.21, -0.31]),
    )
    torch.testing.assert_close(
        batch["recomputed_logprobs"][1],
        torch.tensor([0.0, 0.0, 0.0, -0.41, -0.51]),
    )
    torch.testing.assert_close(
        batch["advantages"][0],
        torch.tensor([0.0, 0.0, 0.75, 0.75, 0.75]),
    )
    torch.testing.assert_close(
        batch["values"][1],
        torch.tensor([0.0, 0.0, 0.0, 0.1, 0.2]),
    )
    assert batch["multi_modal_inputs"][0] is not None
    assert batch["multi_modal_inputs"][1] is None

    empty_result = RolloutResult(
        num_sequence=0,
        group_size=2,
        prompt_lengths=[],
        prompt_ids=[],
        response_lengths=[],
        response_ids=[],
        is_end=[],
        rewards=torch.empty(0, dtype=torch.float32),
    )
    empty_batch = normalize_rollout_result_to_dynamic(empty_result).to_actor_batch()
    assert empty_batch["input_ids"] == []
    assert empty_batch["rewards"].numel() == 0


def test_pack_traj_batch_single_row_short_circuit():
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult

    single_turn = DynamicRolloutResult(
        num_sequence=3,
        group_size=3,
        idx_to_traj=[0, 1, 2],
        input_ids=[[1, 2, 3], [4, 5, 6, 7], [8, 9]],
        prompt_lengths=[1, 2, 1],
        response_lengths=[2, 2, 1],
        is_end=[True, True, True],
        rewards=[1.0, 0.0, 1.0],
    ).to_actor_batch()
    assert DynamicRolloutResult.pack_traj_batch({}, single_turn) is single_turn


def test_batch_resizing_iterator_ragged_dynamic_actor_batch():
    from rlinf.data.schema.reasoning_results import (
        BatchResizingIterator,
        DynamicRolloutResult,
    )

    chunks = [
        DynamicRolloutResult(
            num_sequence=2,
            group_size=2,
            idx_to_traj=[0, 1],
            input_ids=[[1, 2, 3], [4, 5, 6, 7]],
            prompt_lengths=[1, 2],
            response_lengths=[2, 2],
            is_end=[True, False],
            rewards=[1.0, 0.0],
        ),
        DynamicRolloutResult(
            num_sequence=2,
            group_size=2,
            idx_to_traj=[0, 1],
            input_ids=[[8, 9, 10, 11, 12], [13, 14, 15]],
            prompt_lengths=[2, 1],
            response_lengths=[3, 2],
            is_end=[True, True],
            rewards=[0.5, 1.5],
        ),
    ]
    chunk_iter = iter((res.to_actor_batch(), res) for res in chunks)
    cfg = OmegaConf.create(
        {
            "algorithm": {"shuffle_rollout": False},
            "actor": {"seed": 42},
        }
    )
    iterator = BatchResizingIterator(
        cfg=cfg,
        get_batch_fn=lambda: next(chunk_iter),
        micro_batch_size=2,
        total_batch_size=4,
        num_global_batches=1,
        forward_only=True,
    )
    assert not hasattr(iterator, "batches")
    assert iterator.get_all_batches() == {}
    iterator.register_global_batch_handler(lambda batch: batch)

    prefetched = iterator.prefetch_one_batch()
    assert len(prefetched["input_ids"]) == 2
    first = next(iterator)
    assert first is prefetched
    assert not iterator.global_batch_done
    second = next(iterator)
    assert len(second["input_ids"]) == 2
    assert iterator.global_batch_done
    iterator.check_finished_global_batch()

    merged = iterator.get_all_batches()
    assert [row.tolist() for row in merged["input_ids"]] == [
        [1, 2, 3],
        [4, 5, 6, 7],
        [8, 9, 10, 11, 12],
        [13, 14, 15],
    ]
    assert merged["idx_to_traj"] == [0, 1, 2, 3]
    torch.testing.assert_close(merged["rewards"], torch.tensor([1.0, 0.0, 0.5, 1.5]))

    # Multi-global-batch streaming also offsets idx_to_traj cleanly across fetches
    # so downstream metrics and GRPO never collide on trajectory IDs.
    from rlinf.algorithms.registry import calculate_adv_and_returns
    from rlinf.utils.distributed import compute_unified_rollout_metrics

    multi_gb_iter = iter((res.to_actor_batch(), res) for res in chunks)
    iterator_multi = BatchResizingIterator(
        cfg=cfg,
        get_batch_fn=lambda: next(multi_gb_iter),
        micro_batch_size=1,
        total_batch_size=4,
        num_global_batches=2,
        forward_only=True,
    )
    for _ in range(4):
        next(iterator_multi)
    merged_multi = iterator_multi.get_all_batches()
    assert merged_multi["idx_to_traj"] == [0, 1, 2, 3]
    adv, _ = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="grpo",
        rewards=merged_multi["rewards"],
        loss_mask=merged_multi["response_mask"],
        group_size=2,
        idx_to_traj=merged_multi["idx_to_traj"],
    )
    merged_multi["advantages"] = adv
    metrics, _, _ = compute_unified_rollout_metrics(merged_multi)
    assert metrics["avg_turns_per_traj"] == pytest.approx(1.0)
    assert metrics["reward_scores_traj"] == pytest.approx(0.75)


def test_unified_advantage_single_turn_ragged_matches_dense():
    from rlinf.algorithms.registry import calculate_adv_and_returns

    rewards = torch.tensor([1.0, 3.0, 2.0, 4.0])
    dense_mask = torch.ones(4, 6, dtype=torch.bool)
    prompt_pad = torch.tensor([False, False])
    ragged_mask = [torch.cat((prompt_pad, dense_mask[i])) for i in range(4)]

    for adv_type in ("grpo", "reinpp", "raw"):
        dense_adv, dense_ret = calculate_adv_and_returns(
            task_type="reasoning",
            adv_type=adv_type,
            rewards=rewards,
            loss_mask=dense_mask,
            group_size=2,
            normalize_advantages=(adv_type in ("raw", "reinpp")),
        )
        ragged_adv, ragged_ret = calculate_adv_and_returns(
            task_type="reasoning",
            adv_type=adv_type,
            rewards=rewards,
            loss_mask=ragged_mask,
            group_size=2,
            normalize_advantages=(adv_type in ("raw", "reinpp")),
        )
        assert dense_ret is None and ragged_ret is None
        for i in range(4):
            torch.testing.assert_close(ragged_adv[i][:2], torch.zeros(2))
            torch.testing.assert_close(ragged_adv[i][2:], dense_adv[i])

    # Single valid token under raw normalize_advantages=True must not produce NaN.
    single_raw, _ = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="raw",
        rewards=torch.tensor([2.5]),
        loss_mask=[torch.tensor([False, False, True])],
        normalize_advantages=True,
    )
    assert torch.isfinite(single_raw[0]).all()
    torch.testing.assert_close(single_raw[0], torch.zeros(3))
    with pytest.raises(ValueError, match="Rewards size mismatch"):
        calculate_adv_and_returns(
            task_type="reasoning",
            adv_type="raw",
            rewards=torch.tensor([1.0, 2.0]),
            loss_mask=[torch.tensor([False, True])],
        )


def test_unified_gae_ragged_matches_dense_and_gae_dynamic():
    from rlinf.algorithms.registry import calculate_adv_and_returns

    values_dense = torch.tensor([[0.2, 0.4, 0.6], [0.1, 0.3, 0.5]])
    dense_gae_mask = torch.ones(2, 3, dtype=torch.bool)
    dense_gae_adv, dense_gae_ret = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="gae",
        rewards=torch.tensor([1.0, -0.5]),
        values=values_dense,
        loss_mask=dense_gae_mask,
        gamma=0.9,
        gae_lambda=0.95,
        normalize_advantages=False,
    )
    ragged_gae_adv, ragged_gae_ret = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="gae",
        rewards=torch.tensor([1.0, -0.5]),
        values=[torch.cat((torch.zeros(2), row)) for row in values_dense],
        loss_mask=[
            torch.cat((torch.zeros(2, dtype=torch.bool), row)) for row in dense_gae_mask
        ],
        gamma=0.9,
        gae_lambda=0.95,
        normalize_advantages=False,
    )
    for i in range(2):
        torch.testing.assert_close(ragged_gae_adv[i][:2], torch.zeros(2))
        torch.testing.assert_close(ragged_gae_adv[i][2:], dense_gae_adv[i])
        torch.testing.assert_close(ragged_gae_ret[i][2:], dense_gae_ret[i])

    # Multi-turn GAE through adv_type="gae" matches adv_type="gae_dynamic",
    # and integer 0/1 masks match boolean masks.
    mt_mask = [
        torch.tensor([False, True, True]),
        torch.tensor([False, False, False, True]),
    ]
    mt_int_mask = [row.to(torch.int64) for row in mt_mask]
    mt_values = [
        torch.tensor([0.0, 0.2, 0.3]),
        torch.tensor([0.0, 0.0, 0.0, 0.5]),
    ]
    base_kwargs = {
        "task_type": "reasoning",
        "rewards": torch.tensor([1.0, 1.0]),
        "values": mt_values,
        "idx_to_traj": [0, 0],
        "prompt_lengths": torch.tensor([1, 3]),
        "gamma": 0.9,
        "gae_lambda": 0.95,
        "normalize_advantages": True,
    }
    gae_adv, gae_ret = calculate_adv_and_returns(
        adv_type="gae", loss_mask=mt_mask, **base_kwargs
    )
    for adv_type, mask in (
        ("gae_dynamic", mt_mask),
        ("gae", mt_int_mask),
        ("gae_dynamic", mt_int_mask),
    ):
        other_adv, other_ret = calculate_adv_and_returns(
            adv_type=adv_type, loss_mask=mask, **base_kwargs
        )
        for a, b, c, d in zip(gae_adv, other_adv, gae_ret, other_ret):
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(c, d)

    # GAE TokenRows supports normalize_returns and validates reward count.
    _, norm_gae_ret = calculate_adv_and_returns(
        adv_type="gae",
        loss_mask=mt_mask,
        **{**base_kwargs, "normalize_advantages": False, "normalize_returns": True},
    )
    valid_norm_ret = torch.cat([row[m] for row, m in zip(norm_gae_ret, mt_mask)])
    torch.testing.assert_close(
        valid_norm_ret.mean(), torch.tensor(0.0), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        valid_norm_ret.var(unbiased=False), torch.tensor(1.0), atol=1e-5, rtol=0
    )
    with pytest.raises(ValueError, match="Rewards size mismatch"):
        calculate_adv_and_returns(
            task_type="reasoning",
            adv_type="gae",
            rewards=torch.tensor([1.0]),
            values=mt_values,
            loss_mask=mt_mask,
            idx_to_traj=[0, 0],
            prompt_lengths=torch.tensor([1, 3]),
        )


def test_unified_grpo_turn_vs_trajectory_mode():
    from rlinf.algorithms.registry import calculate_adv_and_returns

    unbal_masks = [torch.tensor([False, True]) for _ in range(4)]
    unbal_rewards = torch.tensor([1.0, 1.0, 1.0, 0.0])
    unbal_traj = [0, 0, 0, 1]
    grpo_default, _ = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="grpo",
        rewards=unbal_rewards,
        loss_mask=unbal_masks,
        group_size=2,
        idx_to_traj=unbal_traj,
    )
    grpo_dyn_default, _ = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="grpo_dynamic",
        rewards=unbal_rewards,
        loss_mask=unbal_masks,
        group_size=2,
        idx_to_traj=unbal_traj,
    )
    grpo_traj_mode, _ = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="grpo",
        rewards=unbal_rewards,
        loss_mask=unbal_masks,
        group_size=2,
        idx_to_traj=unbal_traj,
        advantage_mode="trajectory",
    )
    for a, b in zip(grpo_default, grpo_dyn_default):
        torch.testing.assert_close(a, b)
    assert not torch.allclose(grpo_default[0], grpo_traj_mode[0])


def test_unified_reinpp_variable_length_kl_and_trajectory_remapping():
    from rlinf.algorithms.registry import calculate_adv_and_returns

    # Variable-length reinpp with group baseline and KL penalty normalizes valid tokens.
    var_masks = [
        torch.tensor([False, False, True, True]),
        torch.tensor([False, True, True, True, True]),
    ]
    reinpp_adv, _ = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="reinpp",
        rewards=torch.tensor([1.0, 3.0]),
        loss_mask=var_masks,
        group_size=2,
        use_reinpp_baseline=True,
        kl_beta=0.1,
        logprob=[
            torch.tensor([0.0, 0.0, -0.5, -0.2]),
            torch.tensor([0.0, -0.3, -0.4, -0.1, -0.6]),
        ],
        ref_logprob=[
            torch.tensor([0.0, 0.0, -0.4, -0.2]),
            torch.tensor([0.0, -0.2, -0.4, -0.2, -0.5]),
        ],
        kl_penalty_type="kl",
    )
    assert [len(row) for row in reinpp_adv] == [4, 5]
    torch.testing.assert_close(reinpp_adv[0][:2], torch.zeros(2))
    torch.testing.assert_close(reinpp_adv[1][:1], torch.zeros(1))
    valid_vals = torch.cat([row[m] for row, m in zip(reinpp_adv, var_masks)])
    torch.testing.assert_close(valid_vals.mean(), torch.tensor(0.0), atol=1e-6, rtol=0)
    torch.testing.assert_close(
        valid_vals.var(unbiased=False), torch.tensor(1.0), atol=1e-5, rtol=0
    )

    # normalize_advantages=False keeps raw returns for global DP normalization.
    unnorm_reinpp, _ = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="reinpp",
        rewards=torch.tensor([1.0, 1.0]),
        loss_mask=[torch.tensor([False, True, True]), torch.tensor([False, True])],
        normalize_advantages=False,
    )
    torch.testing.assert_close(unnorm_reinpp[0], torch.tensor([0.0, 1.0, 1.0]))
    torch.testing.assert_close(unnorm_reinpp[1], torch.tensor([0.0, 1.0]))

    # Gapped and interleaved idx_to_traj preserve sorted trajectory group boundaries.
    unbal_masks = [torch.tensor([False, True]) for _ in range(4)]
    gapped_reinpp, _ = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="reinpp",
        rewards=torch.tensor([1.0, 1.0, 3.0, 3.0]),
        loss_mask=unbal_masks,
        group_size=2,
        use_reinpp_baseline=True,
        idx_to_traj=[2, 2, 5, 5],
        normalize_advantages=False,
    )
    contiguous_reinpp, _ = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="reinpp",
        rewards=torch.tensor([1.0, 1.0, 3.0, 3.0]),
        loss_mask=unbal_masks,
        group_size=2,
        use_reinpp_baseline=True,
        idx_to_traj=[0, 0, 1, 1],
        normalize_advantages=False,
    )
    for a, b in zip(gapped_reinpp, contiguous_reinpp):
        torch.testing.assert_close(a, b)

    interleaved_reinpp, _ = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="reinpp",
        rewards=torch.tensor([1.0, 10.0, 1.0, 10.0]),
        loss_mask=unbal_masks,
        group_size=2,
        use_reinpp_baseline=True,
        idx_to_traj=[0, 2, 1, 3],
        normalize_advantages=False,
    )
    for row in interleaved_reinpp:
        torch.testing.assert_close(row, torch.zeros_like(row))


def test_unified_reinpp_multiturn_kl_accumulation_and_validation():
    from rlinf.algorithms.registry import calculate_adv_and_returns

    mt_mask = [
        torch.tensor([False, True, True]),
        torch.tensor([False, False, False, True]),
    ]
    mt_lp = [
        torch.tensor([0.0, -0.2, -0.5]),
        torch.tensor([0.0, 0.0, 0.0, -0.8]),
    ]
    mt_ref_lp = [
        torch.tensor([0.0, -0.1, -0.1]),
        torch.tensor([0.0, 0.0, 0.0, -0.2]),
    ]
    mt_reinpp, _ = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="reinpp",
        rewards=torch.tensor([1.0, 1.0]),
        loss_mask=mt_mask,
        group_size=1,
        kl_beta=0.5,
        logprob=mt_lp,
        ref_logprob=mt_ref_lp,
        kl_penalty_type="kl",
        idx_to_traj=[3, 3],
        prompt_lengths=torch.tensor([1, 3]),
        normalize_advantages=False,
    )
    # Action KLs: [-0.1, -0.4, -0.6]; -kl_beta * kld = [0.05, 0.20, 0.30];
    # episode rewards = [0.05, 0.20, 1.30] => reverse cumsum = [1.55, 1.50, 1.30].
    torch.testing.assert_close(mt_reinpp[0], torch.tensor([0.0, 1.55, 1.50]))
    torch.testing.assert_close(mt_reinpp[1], torch.tensor([0.0, 0.0, 0.0, 1.30]))

    with pytest.raises(ValueError, match="nonnegative trajectory indices"):
        calculate_adv_and_returns(
            task_type="reasoning",
            adv_type="reinpp",
            rewards=torch.tensor([1.0, 2.0]),
            loss_mask=mt_mask,
            group_size=2,
            idx_to_traj=[-1, 0],
        )
    with pytest.raises(ValueError, match="prompt_lengths"):
        calculate_adv_and_returns(
            task_type="reasoning",
            adv_type="reinpp",
            rewards=torch.tensor([1.0, 1.0]),
            loss_mask=mt_mask,
            group_size=1,
            kl_beta=0.5,
            logprob=mt_lp,
            ref_logprob=mt_ref_lp,
            kl_penalty_type="kl",
            idx_to_traj=[0, 0],
            normalize_advantages=False,
        )


@pytest.mark.cpu_only
def test_env_layout_partition_and_weighting_invariants_property() -> None:
    """Hypothesis property test: EnvLayout partitions ranks cleanly and preserves trajectory weighting."""
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st
    from omegaconf import OmegaConf

    from rlinf.envs.layout import EnvLayout

    env_spec_st = st.tuples(
        st.integers(min_value=1, max_value=4),  # rank width
        st.integers(min_value=1, max_value=4),  # rollout_epoch
        st.integers(min_value=4, max_value=32),  # max_steps_per_rollout_epoch
        st.integers(min_value=4, max_value=32),  # max_episode_steps
        st.booleans(),  # auto_reset
        st.booleans(),  # ignore_terminations
    )

    @settings(
        max_examples=80,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    @given(
        envs_per_rank=st.integers(min_value=1, max_value=4),
        specs=st.lists(env_spec_st, min_size=1, max_size=5),
    )
    def _check(
        envs_per_rank: int,
        specs: list[tuple[int, int, int, int, bool, bool]],
    ) -> None:
        world_size = sum(width for width, *_ in specs)
        envs_cfg = {
            f"env_{idx}": {
                "env_type": "maniskill",
                "total_num_envs": width * envs_per_rank,
                "rollout_epoch": epoch,
                "max_steps_per_rollout_epoch": max_steps,
                "max_episode_steps": max_ep,
                "auto_reset": auto_reset,
                "ignore_terminations": ignore_term,
                "group_size": idx + 1,
            }
            for idx, (
                width,
                epoch,
                max_steps,
                max_ep,
                auto_reset,
                ignore_term,
            ) in enumerate(specs)
        }
        layout = EnvLayout(
            OmegaConf.create({"envs": envs_cfg}), world_size, "env.train"
        )

        covered: list[int] = []
        for spec in layout.specs:
            covered.extend(spec.ranks)
            assert spec.cfg.total_num_envs == len(spec.ranks) * envs_per_rank
            assert layout.spec(spec.name) == spec
        assert covered == list(range(world_size))

        for rank in range(world_size):
            assignment = layout.assign(rank)
            spec = layout.spec_of_rank(rank)
            assert assignment.name == spec.name
            assert assignment.world_size == len(spec.ranks)
            assert assignment.rank == rank - spec.ranks.start

        mode_fields = layout.mode_fields()
        assert mode_fields["total_num_envs"] == world_size * envs_per_rank

        sample_lens = layout.reference_lengths("sample")
        traj_lens = layout.reference_lengths("trajectory")
        assert len(set(traj_lens.values())) == 1
        counts = {
            spec.name: spec.cfg.total_num_envs * spec.cfg.rollout_epoch
            for spec in layout.specs
        }
        assert sum(counts[k] * traj_lens[k] for k in counts) == pytest.approx(
            sum(counts[k] * sample_lens[k] for k in counts)
        )

    _check()


@pytest.mark.cpu_only
def test_terminal_obs_and_reward_scatter_invariants_property(probe_pool) -> None:
    """Hypothesis property test: EnvWorker terminal obs restoration and sparse reward scattering."""
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st

    def _scenario(worker):
        @settings(
            max_examples=80,
            deadline=None,
            suppress_health_check=[HealthCheck.too_slow],
        )
        @given(
            num_envs=st.integers(min_value=1, max_value=6),
            num_steps=st.integers(min_value=1, max_value=5),
            seed=st.integers(min_value=0, max_value=10_000),
        )
        def _check(num_envs: int, num_steps: int, seed: int) -> None:
            gen = torch.Generator().manual_seed(seed)
            last_states = torch.randn((num_envs, 3), generator=gen)
            last_obs = {
                "states": last_states.clone(),
                "task_descriptions": [f"cur-{i}" for i in range(num_envs)],
            }
            infos: list[dict[str, object]] = []
            expected_states = last_states.clone()
            expected_tasks = list(last_obs["task_descriptions"])
            for step in range(num_steps):
                reset_mask = torch.randint(0, 2, (num_envs,), generator=gen).bool()
                term_states = torch.randn((num_envs, 3), generator=gen)
                term_tasks = [f"term-{step}-{i}" for i in range(num_envs)]
                infos.append(
                    {
                        "final_observation": {
                            "states": term_states,
                            "task_descriptions": term_tasks,
                        },
                        "_final_observation": reset_mask,
                    }
                )
                expected_states[reset_mask] = term_states[reset_mask]
                for idx in torch.nonzero(reset_mask, as_tuple=False).flatten().tolist():
                    expected_tasks[idx] = term_tasks[idx]

            merged = worker._build_chunk_final_obs([last_obs], infos)
            assert torch.equal(merged["states"], expected_states)
            assert merged["task_descriptions"] == expected_tasks
            assert torch.equal(last_obs["states"], last_states)

            from rlinf.data.schema.embodied_types import EnvTransition

            dones = torch.randint(0, 2, (num_envs, num_steps), generator=gen).bool()
            reward_out = torch.randn((num_envs,), generator=gen)
            env_out = EnvOutput(
                obs={},
                transition=EnvTransition(
                    rewards=torch.zeros((num_envs, num_steps), dtype=reward_out.dtype),
                    dones=dones,
                ),
            )
            scattered = worker._scatter_terminal_reward_output(env_out, reward_out)
            assert scattered.shape == (num_envs, num_steps)
            for env_idx in range(num_envs):
                if dones[env_idx].any():
                    first_done = int(
                        torch.nonzero(dones[env_idx], as_tuple=False)[0].item()
                    )
                    assert scattered[env_idx, first_done].item() == pytest.approx(
                        reward_out[env_idx].item()
                    )
                    assert scattered[env_idx].sum().item() == pytest.approx(
                        reward_out[env_idx].item()
                    )
                else:
                    assert torch.equal(scattered[env_idx], torch.zeros(num_steps))

        _check()

    _run_env_scenario(probe_pool, None, _scenario)


def test_openpi_fake_torch_data_loader_yields_observation_and_actions(
    tmp_path, monkeypatch
):
    import types

    from rlinf.data.datasets.openpi import torch_data_loader as rlinf_loader
    from rlinf.models.embodiment.openpi.dataconfig.base import DataConfig, TrainConfig
    from rlinf.models.embodiment.openpi.modules import model as rlinf_model
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config

    config = TrainConfig(
        name="fake_test",
        model=Pi0Config(pi05=True, action_horizon=8, action_dim=14, max_token_len=32),
        batch_size=4,
        num_workers=0,
    )
    loader = rlinf_loader.create_data_loader(
        config, num_batches=2, skip_norm_stats=True
    )
    batches = list(loader)
    assert len(batches) == 2
    obs, actions = batches[0]
    assert isinstance(obs, rlinf_model.Observation)
    assert actions.shape == (4, 8, 14)
    assert obs.state.shape == (4, 14)
    assert obs.tokenized_prompt.shape == (4, 32)
    assert set(obs.images.keys()) == set(rlinf_model.IMAGE_KEYS)
    for img in obs.images.values():
        assert img.shape == (4, 3, *rlinf_model.IMAGE_RESOLUTION)
        assert img.dtype == torch.float32

    # Uncached Hub repo IDs pass root=None (use HF_LEROBOT_HOME); local datasets pass resolved root.
    seen_roots = []

    class _StubMeta:
        def __init__(self, repo_id, root=None):
            seen_roots.append(("meta", repo_id, root))
            self.fps = 10
            self.tasks = {0: "task"}

    class _StubDS:
        def __init__(self, repo_id, root=None, delta_timestamps=None):
            seen_roots.append(("ds", repo_id, root))

    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "empty_hf_home"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        rlinf_loader,
        "_import_lerobot_dataset",
        lambda: types.SimpleNamespace(
            LeRobotDatasetMetadata=_StubMeta, LeRobotDataset=_StubDS
        ),
    )
    rlinf_loader.create_torch_dataset(
        DataConfig(repo_id="physical-intelligence/libero", prompt_from_task=False),
        action_horizon=4,
        model_config=config.model,
    )
    local_ds = tmp_path / "local_ds"
    (local_ds / "meta").mkdir(parents=True)
    (local_ds / "meta" / "info.json").write_text("{}")
    rlinf_loader.create_torch_dataset(
        DataConfig(repo_id=str(local_ds), prompt_from_task=False),
        action_horizon=4,
        model_config=config.model,
    )
    assert seen_roots == [
        ("meta", "physical-intelligence/libero", None),
        ("ds", "physical-intelligence/libero", None),
        ("meta", str(local_ds), local_ds.resolve()),
        ("ds", str(local_ds), local_ds.resolve()),
    ]


@pytest.mark.cpu_only
def test_ppo_actor_loss_algebraic_invariants() -> None:
    """Hypothesis property & differential test for PPO and decoupled PPO actor losses.

    Verifies mask-out invariance, fast-path vs standard equivalence, zero-KL
    identity, decoupled-vs-standard equivalence, and positive advantage scaling.
    """
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st

    from rlinf.algorithms.losses import (
        compute_decoupled_ppo_actor_loss,
        compute_ppo_actor_loss,
    )
    from rlinf.utils.utils import get_loss_agg_func

    @settings(
        max_examples=80,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    @given(
        bsz=st.integers(min_value=1, max_value=4),
        seq_len=st.integers(min_value=1, max_value=6),
        seed=st.integers(min_value=0, max_value=10_000),
        clip_low=st.floats(min_value=0.05, max_value=0.4),
        clip_high=st.floats(min_value=0.05, max_value=0.4),
        scale=st.floats(min_value=0.25, max_value=4.0),
        aggregation=st.sampled_from(
            ["token-mean", "seq-mean-token-mean", "seq-mean-token-sum"]
        ),
        data=st.data(),
    )
    def _check(
        bsz: int,
        seq_len: int,
        seed: int,
        clip_low: float,
        clip_high: float,
        scale: float,
        aggregation: str,
        data: st.DataObject,
    ) -> None:
        gen = torch.Generator().manual_seed(seed)
        base_lp = torch.randn((bsz, seq_len), generator=gen, dtype=torch.float32) * 0.3
        old_lp = torch.randn((bsz, seq_len), generator=gen, dtype=torch.float32) * 0.3
        adv = torch.randn((bsz, seq_len), generator=gen, dtype=torch.float32)
        mask = torch.tensor(
            data.draw(
                st.lists(st.booleans(), min_size=bsz * seq_len, max_size=bsz * seq_len)
            ),
            dtype=torch.bool,
        ).reshape(bsz, seq_len)
        agg = get_loss_agg_func(aggregation)

        def _eval(
            lp: torch.Tensor, old: torch.Tensor, a: torch.Tensor, **extra: object
        ):
            lp_var = lp.clone().requires_grad_(True)
            loss, metrics = compute_ppo_actor_loss(
                logprobs=lp_var,
                old_logprobs=old,
                advantages=a,
                clip_ratio_low=clip_low,
                clip_ratio_high=clip_high,
                loss_mask=mask,
                loss_agg_func=agg,
                **extra,
            )
            loss.backward()
            return loss.detach(), lp_var.grad, metrics

        # 1. Fast-path vs standard differential equivalence (loss and gradients).
        loss_std, grad_std, _ = _eval(
            base_lp, old_lp, adv, fast_path_zero_loss_mask=False
        )
        loss_fast, grad_fast, _ = _eval(
            base_lp, old_lp, adv, fast_path_zero_loss_mask=True
        )
        torch.testing.assert_close(loss_fast, loss_std, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(grad_fast, grad_std, atol=1e-5, rtol=1e-5)

        # 2. Mask-out invariance: perturbing masked-out positions leaves loss & grads identical.
        loss_pert, grad_pert, _ = _eval(
            torch.where(mask, base_lp, torch.full_like(base_lp, 1e4)),
            torch.where(mask, old_lp, torch.full_like(old_lp, -1e4)),
            torch.where(mask, adv, torch.full_like(adv, 1e5)),
        )
        torch.testing.assert_close(loss_pert, loss_std, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(grad_pert, grad_std, atol=1e-5, rtol=1e-5)
        assert torch.equal(grad_pert[~mask], torch.zeros_like(grad_pert[~mask]))

        # 3. Positive advantage scaling homogeneity (without dual-clip).
        loss_scaled, grad_scaled, _ = _eval(base_lp, old_lp, adv * scale)
        torch.testing.assert_close(loss_scaled, loss_std * scale, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(grad_scaled, grad_std * scale, atol=1e-4, rtol=1e-4)

        # 4. Zero-divergence identity + decoupled PPO equivalence when proximal == old.
        loss_zero, _, metrics_zero = _eval(old_lp, old_lp, adv)
        torch.testing.assert_close(loss_zero, agg(-adv, mask), atol=1e-5, rtol=1e-5)
        assert metrics_zero["actor/clip_fraction"].item() == pytest.approx(
            0.0, abs=1e-6
        )
        assert metrics_zero["actor/approx_kl"].item() == pytest.approx(0.0, abs=1e-6)

        loss_dec, _ = compute_decoupled_ppo_actor_loss(
            logprobs=base_lp.clone(),
            old_logprobs=old_lp,
            advantages=adv,
            clip_ratio_low=clip_low,
            clip_ratio_high=clip_high,
            loss_mask=mask,
            loss_agg_func=agg,
        )
        torch.testing.assert_close(loss_dec, loss_std, atol=1e-5, rtol=1e-5)

    _check()


@pytest.mark.cpu_only
def test_gae_and_grpo_algebraic_and_differential_invariants() -> None:
    """Hypothesis differential & invariance test for GAE (ragged vs dense) and GRPO."""
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st

    from rlinf.algorithms.advantages import (
        compute_gae_advantages_and_returns,
        compute_grpo_turn_advantages,
    )

    @settings(
        max_examples=80,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    @given(
        num_trajs=st.integers(min_value=2, max_value=4),
        gamma=st.floats(min_value=0.0, max_value=1.0),
        gae_lambda=st.floats(min_value=0.0, max_value=1.0),
        shift=st.floats(min_value=-10.0, max_value=10.0),
        seed=st.integers(min_value=0, max_value=10_000),
        data=st.data(),
    )
    def _check(
        num_trajs: int,
        gamma: float,
        gae_lambda: float,
        shift: float,
        seed: int,
        data: st.DataObject,
    ) -> None:
        gen = torch.Generator().manual_seed(seed)
        resp_lens = [
            data.draw(st.integers(min_value=1, max_value=5)) for _ in range(num_trajs)
        ]
        prompt_lens = [
            data.draw(st.integers(min_value=1, max_value=3)) for _ in range(num_trajs)
        ]
        masks = [
            torch.cat(
                [
                    torch.zeros(plen, dtype=torch.bool),
                    torch.ones(rlen, dtype=torch.bool),
                ]
            )
            for plen, rlen in zip(prompt_lens, resp_lens, strict=True)
        ]
        values = [
            torch.randn(plen + rlen, generator=gen, dtype=torch.float32)
            for plen, rlen in zip(prompt_lens, resp_lens, strict=True)
        ]
        rewards = torch.randn(num_trajs, generator=gen, dtype=torch.float32)

        # 1. Ragged TokenRows GAE matches dense [max_T, B] GAE at every active token.
        ragged_adv, ragged_ret = compute_gae_advantages_and_returns(
            rewards=rewards,
            values=values,
            loss_mask=masks,
            idx_to_traj=list(range(num_trajs)),
            prompt_lengths=torch.tensor(prompt_lens, dtype=torch.long),
            gamma=gamma,
            gae_lambda=gae_lambda,
            normalize_advantages=False,
        )
        max_len = max(resp_lens)
        dense_rewards = torch.zeros((max_len, num_trajs), dtype=torch.float32)
        dense_values = torch.zeros((max_len + 1, num_trajs), dtype=torch.float32)
        dones = torch.zeros((max_len + 1, num_trajs), dtype=torch.bool)
        for i, (plen, rlen) in enumerate(zip(prompt_lens, resp_lens, strict=True)):
            dense_rewards[rlen - 1, i] = rewards[i]
            dense_values[:rlen, i] = values[i][plen:]
            dones[rlen, i] = True
        dense_adv, dense_ret = compute_gae_advantages_and_returns(
            rewards=dense_rewards,
            values=dense_values,
            dones=dones,
            gamma=gamma,
            gae_lambda=gae_lambda,
            normalize_advantages=False,
        )
        for i, (plen, rlen) in enumerate(zip(prompt_lens, resp_lens, strict=True)):
            torch.testing.assert_close(ragged_adv[i][:plen], torch.zeros(plen))
            torch.testing.assert_close(ragged_ret[i][:plen], torch.zeros(plen))
            torch.testing.assert_close(
                ragged_adv[i][plen:], dense_adv[:rlen, i], atol=1e-5, rtol=1e-5
            )
            torch.testing.assert_close(
                ragged_ret[i][plen:], dense_ret[:rlen, i], atol=1e-5, rtol=1e-5
            )

        # 2. GRPO shift invariance & equal-reward zero property (float64 avoids
        # float32 ULP amplification by 1/1e-6 when std == 0).
        idx_to_traj = list(range(num_trajs))
        rewards64 = rewards.double()
        grpo_base = compute_grpo_turn_advantages(
            rewards64, group_size=num_trajs, idx_to_traj=idx_to_traj
        )
        grpo_shifted = compute_grpo_turn_advantages(
            rewards64 + shift, group_size=num_trajs, idx_to_traj=idx_to_traj
        )
        torch.testing.assert_close(grpo_shifted, grpo_base, atol=1e-6, rtol=1e-6)

        const_rewards = torch.full((num_trajs,), shift, dtype=torch.float64)
        grpo_const = compute_grpo_turn_advantages(
            const_rewards, group_size=num_trajs, idx_to_traj=idx_to_traj
        )
        torch.testing.assert_close(grpo_const, torch.zeros_like(grpo_const))

    _check()


@pytest.mark.cpu_only
def test_dynamic_rollout_result_merge_split_roundtrip() -> None:
    """Hypothesis roundtrip test: merge_result_list -> split_results conserves all fields."""
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st

    from rlinf.data.schema.reasoning_results import DynamicRolloutResult

    @settings(
        max_examples=80,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    @given(
        data=st.data(),
        num_items=st.integers(min_value=1, max_value=6),
    )
    def _check(data: st.DataObject, num_items: int) -> None:
        results: list[DynamicRolloutResult] = []
        for idx in range(num_items):
            plen = data.draw(st.integers(min_value=1, max_value=4))
            rlen = data.draw(st.integers(min_value=1, max_value=5))
            total = plen + rlen
            results.append(
                DynamicRolloutResult(
                    num_sequence=1,
                    group_size=1,
                    idx_to_traj=[0],
                    input_ids=[[idx * 100 + t for t in range(total)]],
                    prompt_lengths=[plen],
                    response_lengths=[rlen],
                    is_end=[data.draw(st.booleans())],
                    rewards=[float(idx)],
                    recomputed_logprobs=[torch.arange(rlen, dtype=torch.float32) - idx],
                    ref_logprobs=[torch.arange(rlen, dtype=torch.float32) * -0.1],
                    version_start=[idx],
                    version_end=[idx + 1],
                )
            )
        merged = DynamicRolloutResult.merge_result_list(results)
        assert merged.num_sequence == num_items
        remaining = num_items
        partition: list[int] = []
        while remaining > 0:
            take = data.draw(st.integers(min_value=1, max_value=remaining))
            partition.append(take)
            remaining -= take
        chunks = DynamicRolloutResult.split_results(merged, partition)
        assert len(chunks) == len(partition)
        assert [c.num_sequence for c in chunks] == partition
        re_merged = DynamicRolloutResult.merge_result_list(chunks)
        assert re_merged.input_ids == merged.input_ids
        assert re_merged.prompt_lengths == merged.prompt_lengths
        assert re_merged.response_lengths == merged.response_lengths
        assert re_merged.is_end == merged.is_end
        assert re_merged.rewards == merged.rewards
        assert re_merged.version_start == merged.version_start
        assert re_merged.version_end == merged.version_end
        for lhs, rhs in zip(
            re_merged.recomputed_logprobs, merged.recomputed_logprobs, strict=True
        ):
            torch.testing.assert_close(lhs, rhs)
        for lhs, rhs in zip(re_merged.ref_logprobs, merged.ref_logprobs, strict=True):
            torch.testing.assert_close(lhs, rhs)

    _check()


@pytest.mark.cpu_only
def test_embodied_batch_merge_split_roundtrip_property() -> None:
    """Hypothesis roundtrip test for embodied_types split_batch_value, merge_batch_values, and batch_format."""
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st

    from rlinf.data.schema.embodied_types import (
        ActionPayload,
        batch_format,
        merge_batch_values,
        split_batch_value,
    )

    @settings(
        max_examples=80,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    @given(
        total=st.integers(min_value=1, max_value=8),
        seed=st.integers(min_value=0, max_value=10_000),
        data=st.data(),
    )
    def _check(total: int, seed: int, data: st.DataObject) -> None:
        gen = torch.Generator().manual_seed(seed)
        remaining = total
        sizes: list[int] = []
        while remaining > 0:
            take = data.draw(st.integers(min_value=1, max_value=remaining))
            sizes.append(take)
            remaining -= take

        batch = {
            "obs": {
                "states": torch.randn((total, 3), generator=gen, dtype=torch.float32),
                "images": torch.randint(
                    0, 256, (total, 2, 2, 3), generator=gen, dtype=torch.uint8
                ),
                "absent": None,
            },
            "meta_arr": np.arange(total * 2, dtype=np.int64).reshape(total, 2),
            "labels": [f"env-{i}" for i in range(total)],
            "shared_tag": "eval",
            "payload": ActionPayload(
                actions=torch.randn((total, 2, 4), generator=gen, dtype=torch.float32),
                rollout_infos={
                    "intervene_flags": torch.randint(
                        0, 2, (total, 2), generator=gen
                    ).bool(),
                },
            ),
        }
        shards = split_batch_value(batch, sizes)
        assert len(shards) == len(sizes)
        expected_fmt = batch_format(batch)
        for shard, sz in zip(shards, sizes, strict=True):
            assert batch_format(shard) == expected_fmt
            assert shard["obs"]["states"].shape == (sz, 3)
            assert len(shard["labels"]) == sz
            assert shard["shared_tag"] == "eval"
            assert shard["obs"]["absent"] is None

        merged = merge_batch_values(shards)
        assert torch.equal(merged["obs"]["states"], batch["obs"]["states"])
        assert torch.equal(merged["obs"]["images"], batch["obs"]["images"])
        assert merged["obs"]["absent"] is None
        assert np.array_equal(merged["meta_arr"], batch["meta_arr"])
        assert merged["labels"] == batch["labels"]
        assert merged["shared_tag"] == batch["shared_tag"]
        assert torch.equal(merged["payload"].actions, batch["payload"].actions)
        assert torch.equal(
            merged["payload"].rollout_infos["intervene_flags"],
            batch["payload"].rollout_infos["intervene_flags"],
        )

    _check()


def test_reinpp_advantages_token_rows_invariants_property() -> None:
    """Property test: REINFORCE++ TokenRows masking, baseline shift invariance, and dense parity."""
    from hypothesis import given, settings
    from hypothesis import strategies as st

    from rlinf.algorithms.advantages import compute_reinpp_advantages

    @settings(max_examples=30, deadline=None)
    @given(
        num_groups=st.integers(min_value=1, max_value=3),
        group_size=st.integers(min_value=2, max_value=4),
        seq_len=st.integers(min_value=3, max_value=8),
        use_baseline=st.booleans(),
        normalize=st.booleans(),
        seed=st.integers(min_value=0, max_value=10_000),
    )
    def _check(
        num_groups: int,
        group_size: int,
        seq_len: int,
        use_baseline: bool,
        normalize: bool,
        seed: int,
    ) -> None:
        gen = torch.Generator().manual_seed(seed)
        bsz = num_groups * group_size
        resp_lens = torch.randint(1, seq_len + 1, (bsz,), generator=gen).tolist()
        seq_rewards = torch.randn((bsz,), generator=gen, dtype=torch.float32)

        row_masks = []
        for rl in resp_lens:
            m = torch.zeros(seq_len, dtype=torch.bool)
            m[:rl] = True
            row_masks.append(m)

        row_advs, _ = compute_reinpp_advantages(
            rewards=seq_rewards,
            loss_mask=row_masks,
            group_size=group_size,
            use_reinpp_baseline=use_baseline,
            normalize_advantages=normalize,
        )
        for adv, m in zip(row_advs, row_masks, strict=True):
            assert torch.isfinite(adv).all()
            assert torch.equal(adv[~m], torch.zeros_like(adv[~m]))

        if not normalize:
            expected_r = seq_rewards.clone()
            if use_baseline:
                g = expected_r.view(num_groups, group_size)
                expected_r = (g - g.mean(dim=1, keepdim=True)).view(-1)
            for adv, m, r in zip(row_advs, row_masks, expected_r, strict=True):
                assert torch.allclose(
                    adv[m], torch.full_like(adv[m], r.item()), atol=1e-5
                )

        if use_baseline:
            shifts = torch.randn((num_groups,), generator=gen).repeat_interleave(
                group_size
            )
            shifted_advs, _ = compute_reinpp_advantages(
                rewards=seq_rewards + shifts,
                loss_mask=row_masks,
                group_size=group_size,
                use_reinpp_baseline=True,
                normalize_advantages=normalize,
            )
            for a, b in zip(row_advs, shifted_advs, strict=True):
                assert torch.allclose(a, b, atol=1e-4, rtol=1e-4)

        kl_beta = 0.2 if (seed % 2 == 0) else 0.0
        logprob_tb = (
            torch.randn((seq_len, bsz), generator=gen, dtype=torch.float32) * 0.2
        )
        ref_logprob_tb = (
            torch.randn((seq_len, bsz), generator=gen, dtype=torch.float32) * 0.2
        )
        row_lps = [logprob_tb[:, i] for i in range(bsz)]
        row_ref_lps = [ref_logprob_tb[:, i] for i in range(bsz)]

        # Variable-length dense [L, B] with leading/trailing padding must match TokenRows.
        mask_tb = torch.stack(row_masks, dim=1)
        dense_adv, _ = compute_reinpp_advantages(
            rewards=seq_rewards.unsqueeze(0),
            loss_mask=mask_tb,
            group_size=group_size,
            use_reinpp_baseline=use_baseline,
            kl_beta=kl_beta,
            logprob=logprob_tb if kl_beta > 0 else None,
            ref_logprob=ref_logprob_tb if kl_beta > 0 else None,
            kl_penalty_type="low_var_kl",
        )
        assert torch.equal(dense_adv[~mask_tb], torch.zeros_like(dense_adv[~mask_tb]))
        norm_row_advs, _ = compute_reinpp_advantages(
            rewards=seq_rewards,
            loss_mask=row_masks,
            group_size=group_size,
            use_reinpp_baseline=use_baseline,
            kl_beta=kl_beta,
            logprob=row_lps if kl_beta > 0 else None,
            ref_logprob=row_ref_lps if kl_beta > 0 else None,
            kl_penalty_type="low_var_kl",
            normalize_advantages=True,
        )
        for i in range(bsz):
            assert torch.allclose(
                norm_row_advs[i], dense_adv[:, i], atol=1e-4, rtol=1e-4
            )

    _check()


def test_ppo_critic_loss_bounds_and_mask_invariants_property() -> None:
    """Property test: PPO critic loss upper-bounds unclipped Huber loss and ignores masked entries."""
    from hypothesis import given, settings
    from hypothesis import strategies as st

    from rlinf.algorithms.losses import compute_ppo_critic_loss
    from rlinf.algorithms.utils import huber_loss

    @settings(max_examples=30, deadline=None)
    @given(
        bsz=st.integers(min_value=2, max_value=8),
        seq_len=st.integers(min_value=2, max_value=8),
        value_clip=st.floats(min_value=0.0, max_value=2.0),
        huber_delta=st.floats(min_value=0.2, max_value=5.0),
        seed=st.integers(min_value=0, max_value=10_000),
    )
    def _check(
        bsz: int, seq_len: int, value_clip: float, huber_delta: float, seed: int
    ) -> None:
        gen = torch.Generator().manual_seed(seed)
        resp_lens = torch.randint(1, seq_len + 1, (bsz,), generator=gen).tolist()
        critic_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
        for i, rl in enumerate(resp_lens):
            critic_mask[i, :rl] = True

        values = torch.randn((bsz, seq_len), generator=gen, requires_grad=True)
        prev_values = torch.randn((bsz, seq_len), generator=gen)
        returns = torch.randn((bsz, seq_len), generator=gen)
        loss, metrics = compute_ppo_critic_loss(
            values=values,
            returns=returns,
            prev_values=prev_values,
            value_clip=value_clip,
            huber_delta=huber_delta,
            loss_mask=critic_mask,
        )
        unclipped = huber_loss(returns - values.detach(), huber_delta)
        assert torch.isfinite(loss)
        assert loss.item() + 1e-5 >= unclipped[critic_mask].mean().item()
        assert 0.0 <= metrics["critic/value_clip_ratio"].item() <= 1.0

        if (~critic_mask).any():
            values_mut = values.detach().clone()
            values_mut[~critic_mask] = 999.0
            loss_mut, _ = compute_ppo_critic_loss(
                values=values_mut,
                returns=returns,
                prev_values=prev_values,
                value_clip=value_clip,
                huber_delta=huber_delta,
                loss_mask=critic_mask,
            )
            assert torch.allclose(loss.detach(), loss_mut, atol=1e-6)

    _check()


def test_smooth_intervene_controller_state_machine() -> None:
    """Stateful model: SmoothInterveneController isolates stages, honors dones, and forwards hold actions."""
    from hypothesis import settings
    from hypothesis import strategies as st
    from hypothesis.stateful import (
        RuleBasedStateMachine,
        invariant,
        rule,
        run_state_machine_as_test,
    )

    class _FakeSmoothEnv:
        def __init__(self, active_override: bool | None, action_dim: int) -> None:
            self._active_override = active_override
            self._action_dim = action_dim
            self.seen_fallback: np.ndarray | None = None

        def smooth_intervention_active(self) -> bool | None:
            return self._active_override

        def get_hold_actions(self, fallback: np.ndarray | None) -> np.ndarray:
            self.seen_fallback = fallback
            if fallback is not None:
                return fallback
            return np.zeros((1, self._action_dim), dtype=np.float32)

    class SmoothInterveneStateMachine(RuleBasedStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.stage_num = 3
            self.chunks = 4
            self.action_dim = 5
            self.ctrl = SmoothInterveneController(
                stage_num=self.stage_num,
                num_envs_per_stage=1,
                num_action_chunks=self.chunks,
                action_dim=self.action_dim,
                enabled=True,
            )
            self.disabled = SmoothInterveneController(
                stage_num=self.stage_num,
                num_envs_per_stage=1,
                num_action_chunks=self.chunks,
                action_dim=self.action_dim,
                enabled=False,
            )
            self.expected_active = [False] * self.stage_num
            self.expected_last_step: list[np.ndarray | None] = [None] * self.stage_num

        @rule(
            stage_id=st.integers(min_value=0, max_value=2),
            is_flat=st.booleans(),
            seed=st.integers(min_value=0, max_value=10_000),
        )
        def remember_actions(self, stage_id: int, is_flat: bool, seed: int) -> None:
            gen = torch.Generator().manual_seed(seed)
            act_3d = torch.randn((1, self.chunks, self.action_dim), generator=gen)
            act = act_3d.reshape(1, -1) if is_flat else act_3d
            self.ctrl.remember_actions(stage_id, act)
            self.disabled.remember_actions(stage_id, act)
            self.expected_last_step[stage_id] = act_3d[:, -1, :].numpy()

        @rule(
            stage_id=st.integers(min_value=0, max_value=2),
            last_intervene=st.booleans(),
            done=st.booleans(),
            env_override=st.sampled_from([None, False, True]),
            flags_none=st.booleans(),
        )
        def on_chunk_done(
            self,
            stage_id: int,
            last_intervene: bool,
            done: bool,
            env_override: bool | None,
            flags_none: bool,
        ) -> None:
            flags = (
                None
                if flags_none
                else torch.tensor([[not last_intervene, last_intervene]])
            )
            dones = torch.tensor([[done]], dtype=torch.bool)
            env = _FakeSmoothEnv(env_override, self.action_dim)
            got = self.ctrl.on_chunk_done(stage_id, flags, dones, env=env)
            got_disabled = self.disabled.on_chunk_done(stage_id, flags, dones, env=env)
            assert got_disabled is False
            if done:
                exp = False
            elif env_override is not None:
                exp = bool(env_override)
            else:
                exp = False if flags is None else bool(last_intervene)
            assert got is exp
            self.expected_active[stage_id] = exp

        @rule(stage_id=st.integers(min_value=0, max_value=2))
        def build_external_input(self, stage_id: int) -> None:
            env = _FakeSmoothEnv(None, self.action_dim)
            obs = {"state": torch.zeros(1, 2)}
            policy_in = self.ctrl.build_external_policy_input(
                stage_id, env=env, obs=obs
            )
            exp_fb = self.expected_last_step[stage_id]
            if exp_fb is None:
                assert env.seen_fallback is None
                exp_hold = np.zeros((1, self.action_dim), dtype=np.float32)
            else:
                assert env.seen_fallback is not None
                np.testing.assert_allclose(env.seen_fallback, exp_fb, atol=1e-6)
                exp_hold = exp_fb
            assert policy_in.external_actions is not None
            assert policy_in.external_actions.shape == (1, self.chunks, self.action_dim)
            for t in range(self.chunks):
                np.testing.assert_allclose(
                    policy_in.external_actions[:, t, :].numpy(), exp_hold, atol=1e-6
                )

        @invariant()
        def stage_state_matches_model(self) -> None:
            for s in range(self.stage_num):
                assert self.ctrl.is_active(s) is self.expected_active[s]
                assert self.disabled.is_active(s) is False

    run_state_machine_as_test(
        SmoothInterveneStateMachine,
        settings=settings(max_examples=25, stateful_step_count=15, deadline=None),
    )


# ---------------------------------------------------------------------------
# PhyAI rollout worker tests (on a single reused CPU Ray PhyAIRolloutWorker)
# ---------------------------------------------------------------------------

_PHYAI_INSTALLED = importlib.util.find_spec("phyai") is not None
_requires_phyai = pytest.mark.skipif(
    not _PHYAI_INSTALLED, reason="PhyAI is not installed"
)
_PHYAI_IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def _phyai_cfg(
    *,
    only_eval=False,
    openpi=None,
    phyai=None,
    algorithm=None,
    collect_transitions=False,
    rollout_model=None,
    ckpt_path=None,
):
    model = {
        "model_type": "openpi",
        "model_path": "/checkpoint",
        "precision": "bf16",
        "num_action_chunks": 5,
        "action_dim": 7,
        "num_steps": 3,
        "add_value_head": True,
        "openpi": {
            "config_name": "pi05_libero",
            "action_horizon": 10,
            "model_action_dim": 32,
            "max_token_len": 200,
            "num_images_in_input": 2,
            "value_after_vlm": True,
            **(openpi or {}),
        },
    }
    env = {"rollout_epoch": 1, "total_num_envs": 2, "max_steps_per_rollout_epoch": 10}
    cfg = {
        "runner": {
            "only_eval": only_eval,
            "val_check_interval": -1,
            "ckpt_path": ckpt_path,
        },
        "env": {"group_name": "EnvGroup", "train": env, "eval": dict(env)},
        "actor": {"group_name": "ActorGroup", "model": model},
        "rollout": {
            "group_name": "RolloutGroup",
            "pipeline_stage_num": 1,
            "collect_transitions": collect_transitions,
            "model": {**model, **(rollout_model or {})},
            "phyai": {"plugin": "pi05", **(phyai or {})},
        },
        "weight_syncer": {
            "type": "bucket",
            "bucket": {
                "bucket_size": 1 << 20,
                "bucket_dtype": None,
                "bucket_device": "cpu",
            },
        },
    }
    if algorithm is not None:
        cfg["algorithm"] = algorithm
    cfg = OmegaConf.create(cfg)
    OmegaConf.set_struct(cfg, True)
    return cfg


class _OneGpuPlacement:
    def __init__(self, cfg=None, cluster=None):
        del cfg, cluster

    def get_world_size(self, component):
        del component
        return 1


@functools.lru_cache(maxsize=1)
def _make_probe_phyai_worker_cls():
    from rlinf.workers.rollout.phyai.phyai_rollout_worker import PhyAIRolloutWorker

    class _ProbePhyAIRolloutWorker(PhyAIRolloutWorker, WorkerReinitGuard):
        def _after_worker_init(self) -> None:
            self.global_accelerator_ids = [0]
            self.torch_platform = CpuTorchPlatform()
            self.torch_device_type = "cpu"

        def __init__(self, cfg):
            super().__init__(cfg, placement=_OneGpuPlacement())

        async def run_scenario(self, cfg, fn):
            orig_platform = self.torch_platform
            orig_device_type = self.torch_device_type
            orig_recv = self.recv_from
            orig_send = self.send_to
            orig_predict = self.predict
            orig_broadcast = self.broadcast
            self.global_accelerator_ids = [0]
            self.torch_platform = CpuTorchPlatform()
            self.torch_device_type = "cpu"
            try:
                PhyAIRolloutWorker.__init__(self, cfg, placement=_OneGpuPlacement())
                res = fn(self)
                if inspect.isawaitable(res):
                    res = await res
                return ("ok", res)
            except BaseException as exc:
                return ("err", exc)
            finally:
                self.torch_platform = orig_platform
                self.torch_device_type = orig_device_type
                self.recv_from = orig_recv
                self.send_to = orig_send
                self.predict = orig_predict
                self.broadcast = orig_broadcast

    return _ProbePhyAIRolloutWorker


def _run_phyai_scenario(probe_pool, cfg, fn):
    wg = probe_pool.get(_make_probe_phyai_worker_cls(), _phyai_cfg())
    status, payload = wg.run_scenario(cfg, fn).wait()[0]
    if status == "err":
        raise payload
    return payload


class _FakePhyAIEngine:
    def __init__(self, args=None):
        self.args = args
        self.kernel_env = os.environ.get("PHYAI_KERNEL_CONFIG")
        self.result = None
        self.requests = []
        self.events = []

    def step(self, request):
        self.requests.append(request)
        return self.result

    def rollout_step(self, request):
        self.requests.append(request)
        return self.result

    def begin_weight_update(self):
        self.events.append("begin")

    def update_weights(self, state_dict):
        self.events.append(("update", state_dict))

    def finish_weight_update(self, version=None):
        self.events.append(("finish", version))
        return SimpleNamespace(loaded=[])

    def abort_weight_update(self):
        self.events.append("abort")


def _phyai_input_transform(sample):
    base = np.asarray(sample["observation/image"], dtype=np.uint8)
    wrist = np.asarray(sample["observation/wrist_image"], dtype=np.uint8)
    state = np.asarray(sample["observation/state"], dtype=np.float64) / 10
    prompt_length = min(len(sample["prompt"]), 8)
    return {
        "image": {
            _PHYAI_IMAGE_KEYS[0]: base,
            _PHYAI_IMAGE_KEYS[1]: wrist,
            _PHYAI_IMAGE_KEYS[2]: np.zeros_like(base),
        },
        "image_mask": {
            _PHYAI_IMAGE_KEYS[0]: np.bool_(True),
            _PHYAI_IMAGE_KEYS[1]: np.bool_(True),
            _PHYAI_IMAGE_KEYS[2]: np.bool_(False),
        },
        "state": state,
        "tokenized_prompt": np.arange(8, dtype=np.int64),
        "tokenized_prompt_mask": np.arange(8) < prompt_length,
    }


def _phyai_output_transform(sample):
    return {"actions": sample["actions"][..., :7] + sample["state"][0]}


def _phyai_env_obs(batch_size=2):
    image_size = batch_size * 224 * 224 * 3
    main_images = torch.arange(image_size, dtype=torch.int64)
    wrist_images = torch.arange(image_size, dtype=torch.int64).flip(0)
    return {
        "main_images": main_images.remainder(251)
        .to(torch.uint8)
        .view(batch_size, 224, 224, 3),
        "wrist_images": wrist_images.remainder(251)
        .to(torch.uint8)
        .view(batch_size, 224, 224, 3),
        "states": torch.arange(batch_size * 8, dtype=torch.float32).view(batch_size, 8),
        "task_descriptions": ["pick", "place"][:batch_size],
    }


def _phyai_rollout_result(batch_size=2):
    return SimpleNamespace(
        actions=torch.arange(batch_size * 10 * 32, dtype=torch.float32).view(
            batch_size, 10, 32
        ),
        chains=torch.arange(batch_size * 4 * 10 * 32, dtype=torch.float32).view(
            batch_size, 4, 10, 32
        ),
        transition_logprobs=torch.arange(
            batch_size * 3 * 10 * 32, dtype=torch.float32
        ).view(batch_size, 3, 10, 32),
        raw_values=torch.tensor([[1.0], [2.0]]),
    )


def _run_phyai_init_scenario(worker, fn):
    import phyai.engine
    import phyai.engine_config
    import phyai.models.pi05.main_pi05

    from rlinf.workers.rollout.phyai import phyai_rollout_worker

    engines = []
    transform_calls = []

    def make_engine(args):
        engines.append(_FakePhyAIEngine(args))
        return engines[-1]

    def build_transforms(model_path, config_name, data_kwargs=None):
        transform_calls.append((model_path, config_name, data_kwargs))
        return [_phyai_input_transform], [_phyai_output_transform]

    with (
        mock.patch.object(phyai.engine_config, "RuntimeConfig", SimpleNamespace),
        mock.patch.object(phyai.engine_config, "DeviceConfig", SimpleNamespace),
        mock.patch.object(phyai.engine_config, "EngineConfig", SimpleNamespace),
        mock.patch.object(phyai.models.pi05.main_pi05, "PI05Args", SimpleNamespace),
        mock.patch.object(phyai.engine, "EngineArgs", SimpleNamespace),
        mock.patch.object(phyai.engine, "Engine", make_engine),
        mock.patch.object(
            phyai_rollout_worker, "build_openpi_transforms", build_transforms
        ),
        mock.patch.object(Worker, "torch_device_type", "cpu"),
    ):
        worker.init_worker()
        return fn(worker, engines[0], transform_calls)


def _phyai_bucket_header(total_buckets, policy_step, version):
    return {
        "total_buckets": torch.tensor(total_buckets),
        "syncer_policy_step": torch.tensor(policy_step),
        "syncer_version": torch.tensor(version),
    }


def _attach_phyai_broadcast_buckets(worker, buckets):
    class _Pending:
        def __init__(self, value):
            self.value = value

        async def async_wait(self):
            if isinstance(self.value, Exception):
                raise self.value
            return self.value

    pending = iter(buckets)
    worker.broadcast = lambda *args, **kwargs: _Pending(next(pending))


def test_phyai_worker_rejects_an_unknown_engine_plugin(probe_pool):
    with pytest.raises(NotImplementedError, match="pi05"):
        _run_phyai_scenario(
            probe_pool, _phyai_cfg(phyai={"plugin": "unknown"}), lambda _w: None
        )


def test_phyai_eval_worker_accepts_a_config_without_algorithm(probe_pool):
    def _check(worker):
        assert worker.only_eval
        assert not worker.enable_prefix
        assert worker.weight_syncer is None

    _run_phyai_scenario(probe_pool, _phyai_cfg(only_eval=True), _check)


@pytest.mark.parametrize(
    ("collect_transitions", "loss_type", "expected"),
    [
        (False, "actor_critic", False),
        (True, "actor_critic", True),
        (True, "prefix_off_policy", False),
    ],
)
def test_phyai_worker_sends_raw_transition_obs_only_when_the_actor_reads_them(
    probe_pool, collect_transitions, loss_type, expected
):
    cfg = _phyai_cfg(
        collect_transitions=collect_transitions,
        algorithm={"loss_type": loss_type},
    )
    actual = _run_phyai_scenario(
        probe_pool, cfg, lambda w: w.collect_raw_transition_obs
    )
    assert actual is expected


def test_phyai_evaluate_routes_each_pipeline_stage_through_the_env_channel(probe_pool):
    cfg = _phyai_cfg(only_eval=True)
    cfg.rollout.pipeline_stage_num = 2
    cfg.env.eval.total_num_envs = 4
    cfg.env.eval.max_steps_per_rollout_epoch = 5

    async def _scenario(worker):
        class _AsyncResult:
            def __init__(self, value):
                self.value = value

            async def async_wait(self):
                return self.value

        recv_calls = []
        send_calls = []
        predict_calls = []

        def recv_from(**kwargs):
            recv_calls.append(kwargs)
            stage_id = kwargs["route_key"]
            chunks = [
                {
                    "obs": {
                        "states": torch.tensor([[stage_id * 2 + offset]]),
                        "task_descriptions": [f"stage-{stage_id}-{offset}"],
                    },
                    "final_obs": {"states": torch.tensor([[99]])},
                    "rlt_switch_flags": torch.ones(1, dtype=torch.bool),
                    "intervene_flags": torch.ones(1, dtype=torch.bool),
                }
                for offset in range(2)
            ]
            assert all(kwargs["infer_batch_size_fn"](chunk) == 1 for chunk in chunks)
            merged = kwargs["merge_fn"](chunks)
            assert set(merged) == {"obs"}
            return _AsyncResult(merged)

        def predict(obs, mode):
            predict_calls.append((obs, mode))
            return torch.zeros(2, 1, 1), {}

        worker.recv_from = recv_from
        worker.send_to = lambda **kwargs: send_calls.append(kwargs)
        worker.predict = predict
        await worker.evaluate("input", "output")

        assert [call["route_key"] for call in recv_calls] == [0, 1]
        assert all(call["group_name"] == "EnvGroup" for call in recv_calls)
        assert all(call["channel"] == "input" for call in recv_calls)
        assert all(call["tag"] == "eval_rollout_results" for call in recv_calls)
        assert all(call["batch_size"] == 2 for call in recv_calls)
        assert len(predict_calls) == 2
        for stage_id, (obs, mode) in enumerate(predict_calls):
            assert mode == "eval"
            assert torch.equal(
                obs["states"], torch.tensor([[stage_id * 2], [stage_id * 2 + 1]])
            )
            assert obs["task_descriptions"] == [
                f"stage-{stage_id}-0",
                f"stage-{stage_id}-1",
            ]
        assert [call["route_key"] for call in send_calls] == [0, 1]
        assert all(call["group_name"] == "EnvGroup" for call in send_calls)
        assert all(call["channel"] == "output" for call in send_calls)
        assert all(call["tag"] == "eval_rollout_results" for call in send_calls)
        assert all(call["batch_size"] == 2 for call in send_calls)
        assert all(call["data"].device.type == "cpu" for call in send_calls)
        assert all(call["data"].is_contiguous() for call in send_calls)

    _run_phyai_scenario(probe_pool, cfg, _scenario)


@pytest.mark.parametrize("has_accelerator", [False, True])
def test_phyai_weight_sync_loads_every_bucket_in_phyai_layout(
    probe_pool, has_accelerator
):
    async def _scenario(worker, with_accel=has_accelerator):
        from rlinf.workers.rollout.phyai import phyai_rollout_worker

        engine = _FakePhyAIEngine()
        worker._engine = engine
        worker._weight_target = phyai_rollout_worker._PhyAIWeightTarget(engine)
        empty_cache = Mock()
        worker.torch_platform = (
            SimpleNamespace(empty_cache=empty_cache) if with_accel else None
        )
        qkv = torch.arange(18, dtype=torch.float32).reshape(6, 3)
        gating = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        value_bias = torch.ones(4)
        _attach_phyai_broadcast_buckets(
            worker,
            [
                {
                    **_phyai_bucket_header(total_buckets=2, policy_step=3, version=7),
                    "model.img.encoder.layers.0.attn.in_proj_weight": qkv,
                },
                {
                    "model.llm.layers.0.mlps.1.w_gating": gating,
                    "value_head.mlp.0.bias": value_bias,
                },
            ],
        )
        await worker.sync_model_from_actor()

        assert engine.events[0] == "begin"
        assert [event[0] for event in engine.events[1:3]] == ["update", "update"]
        assert engine.events[3] == ("finish", 7)
        assert worker.version == 7
        assert worker.policy_step == 3
        weights = {**engine.events[1][1], **engine.events[2][1]}
        vision_prefix = (
            "paligemma_with_expert.paligemma.model.vision_tower.vision_model."
            "encoder.layers.0.self_attn"
        )
        assert torch.equal(weights[f"{vision_prefix}.q_proj.weight"], qkv[:2])
        assert torch.equal(weights[f"{vision_prefix}.k_proj.weight"], qkv[2:4])
        assert torch.equal(weights[f"{vision_prefix}.v_proj.weight"], qkv[4:])
        expert_prefix = "paligemma_with_expert.gemma_expert.model.layers.0.mlp"
        assert torch.equal(weights[f"{expert_prefix}.gate_proj.weight"], gating[0].T)
        assert torch.equal(weights[f"{expert_prefix}.up_proj.weight"], gating[1].T)
        assert weights["value_head.mlp.0.bias"] is value_bias
        if with_accel:
            empty_cache.assert_called_once_with()
        else:
            empty_cache.assert_not_called()

    _run_phyai_scenario(probe_pool, _phyai_cfg(), _scenario)


def test_phyai_weight_sync_aborts_and_keeps_the_version_when_a_bucket_fails(probe_pool):
    async def _scenario(worker):
        from rlinf.workers.rollout.phyai import phyai_rollout_worker

        engine = _FakePhyAIEngine()
        worker._engine = engine
        worker._weight_target = phyai_rollout_worker._PhyAIWeightTarget(engine)
        _attach_phyai_broadcast_buckets(
            worker,
            [
                {
                    **_phyai_bucket_header(total_buckets=2, policy_step=3, version=7),
                    "value_head.mlp.0.bias": torch.ones(4),
                },
                ConnectionError("actor rank 0 went away"),
            ],
        )
        with pytest.raises(ConnectionError, match="went away"):
            await worker.sync_model_from_actor()
        assert [
            event if isinstance(event, str) else event[0] for event in engine.events
        ] == ["begin", "update", "abort"]
        assert worker.version == 0
        assert worker.policy_step == 0

    _run_phyai_scenario(probe_pool, _phyai_cfg(), _scenario)


@_requires_phyai
@pytest.mark.parametrize("only_eval", [False, True])
@pytest.mark.parametrize(
    "kernel_config",
    [
        None,
        "~/phyai-kernel.yaml",
        {
            "schema": "phyai.kernel/v1",
            "profile": "static",
            "defaults": {"fallback": "error"},
            "overrides": [],
        },
    ],
)
def test_phyai_init_builds_the_engine_from_the_model_config(
    probe_pool, tmp_path, only_eval, kernel_config
):
    trained_weight = torch.ones(4, 4)
    ckpt_path = tmp_path / "trained.pt"
    torch.save({"model.state_proj.weight": trained_weight}, ckpt_path)
    cfg = _phyai_cfg(
        only_eval=only_eval,
        ckpt_path=str(ckpt_path),
        phyai={"params_dtype": "bf16", "kernel_config": kernel_config},
        rollout_model={"model_path": "/rollout-checkpoint", "num_action_chunks": 10},
    )

    def _scenario(worker, cur_only_eval=only_eval, cur_kcfg=kernel_config):
        with mock.patch.dict(
            os.environ, {"PHYAI_KERNEL_CONFIG": "/environment/kernel.yaml"}
        ):

            def _verify(w, engine, transform_calls):
                assert engine.kernel_env == (
                    None if isinstance(cur_kcfg, dict) else "/environment/kernel.yaml"
                )
                assert os.environ["PHYAI_KERNEL_CONFIG"] == "/environment/kernel.yaml"
                engine_args = engine.args
                if isinstance(cur_kcfg, dict):
                    assert engine_args.config.kernel.policy_config == cur_kcfg
                    assert engine_args.config.kernel.config_path is None
                else:
                    expected_path = (
                        str(Path(cur_kcfg).expanduser()) if cur_kcfg else None
                    )
                    assert engine_args.config.kernel.config_path == expected_path
                    assert engine_args.config.kernel.policy_config is None
                plugin_args = engine_args.plugin_args
                plugin_cfg = plugin_args.config
                assert engine_args.config.device.params_dtype is torch.bfloat16
                assert plugin_args.checkpoint_dir == "/rollout-checkpoint"
                assert plugin_cfg.chunk_size == 10
                assert plugin_cfg.max_action_dim == 32
                assert plugin_cfg.num_inference_steps == 3
                assert plugin_cfg.critic_action_chunk is None
                assert plugin_cfg.add_value_head
                assert plugin_cfg.value_after_vlm
                assert w.model_cfg.num_action_chunks == (10 if cur_only_eval else 5)
                assert transform_calls == [("/rollout-checkpoint", "pi05_libero", None)]
                assert engine.events[0] == "begin"
                assert engine.events[1][0] == "update"
                assert torch.equal(
                    engine.events[1][1]["state_proj.weight"], trained_weight
                )
                assert engine.events[2] == ("finish", None)

            _run_phyai_init_scenario(worker, _verify)

    _run_phyai_scenario(probe_pool, cfg, _scenario)


@_requires_phyai
def test_phyai_eval_sends_the_preprocessed_observation_to_the_engine(probe_pool):
    def _scenario(worker):
        def _verify(w, engine, _calls):
            env_obs = _phyai_env_obs()
            engine.result = _phyai_rollout_result().actions
            actions, result = w.predict(env_obs, mode="eval")
            (request,) = engine.requests
            assert torch.equal(request.input_ids, torch.arange(8).expand(2, -1))
            assert torch.equal(request.lang_lens, torch.tensor([4, 5]))
            assert request.pixel_values.shape[1] == 2
            assert request.pixel_values.dtype is torch.float32
            assert request.pixel_values.is_contiguous()
            for index, images in enumerate(
                (env_obs["main_images"], env_obs["wrist_images"])
            ):
                normalized = images.to(torch.float32) / 255 * 2 - 1
                assert torch.equal(
                    request.pixel_values[:, index], normalized.permute(0, 3, 1, 2)
                )
            normalized_state = env_obs["states"] / 10
            assert torch.equal(
                actions, engine.result[:, :5, :7] + normalized_state[:, :1, None]
            )
            assert result["prev_logprobs"] is None
            assert result["prev_values"] is None

        _run_phyai_init_scenario(worker, _verify)

    _run_phyai_scenario(probe_pool, _phyai_cfg(only_eval=True), _scenario)


@_requires_phyai
def test_phyai_train_predict_returns_the_actor_replay_contract(probe_pool):
    cfg = _phyai_cfg(
        openpi={"noise_method": "flow_sde", "noise_level": 0.5, "ignore_last": True}
    )

    def _scenario(worker):
        import math

        from rlinf.workers.rollout.phyai import phyai_rollout_worker

        def _verify(w, engine, _calls):
            batch_size = 2
            env_obs = _phyai_env_obs(batch_size)
            rollout_result = _phyai_rollout_result(batch_size)
            engine.result = rollout_result

            def select_denoise_step(low, high):
                assert (low, high) == (0, 1)
                return 1

            with mock.patch.object(
                phyai_rollout_worker.random, "randint", select_denoise_step
            ):
                actions, result = w.predict(env_obs, mode="train")

            normalized_state = env_obs["states"] / 10
            model_actions = rollout_result.actions
            expected_actions = model_actions[:, :5, :7] + normalized_state[:, :1, None]
            (request,) = engine.requests
            assert request.pixel_values.dtype is torch.float32
            assert request.noise is None
            assert request.step_noise is None
            torch.testing.assert_close(
                request.sigmas,
                torch.tensor([[0.0, math.sqrt(0.5), 0.0]]).expand(2, -1),
            )
            assert actions.shape == (batch_size, 5, 7)
            assert torch.equal(actions, expected_actions)
            assert torch.equal(
                result["prev_logprobs"],
                rollout_result.transition_logprobs[:, 1, :5, :7],
            )
            assert torch.equal(result["prev_values"], torch.tensor([[1.0], [2.0]]))
            forward_inputs = result["forward_inputs"]
            assert torch.equal(forward_inputs["chains"], rollout_result.chains)
            assert forward_inputs["denoise_inds"].eq(1).all()
            assert torch.equal(
                forward_inputs["obs_state"],
                torch.nn.functional.pad(normalized_state, (0, 24)),
            )
            assert torch.equal(
                forward_inputs["tokenized_prompt"], torch.arange(8).expand(2, -1)
            )
            assert torch.equal(
                forward_inputs["tokenized_prompt_mask"],
                torch.arange(8)[None] < torch.tensor([[4], [5]]),
            )
            assert torch.equal(
                forward_inputs["action"], actions.reshape(batch_size, -1)
            )
            assert torch.equal(
                forward_inputs["model_action"], model_actions.reshape(batch_size, -1)
            )
            for key, image in zip(
                _PHYAI_IMAGE_KEYS,
                (
                    env_obs["main_images"],
                    env_obs["wrist_images"],
                    torch.zeros_like(env_obs["main_images"]),
                ),
                strict=True,
            ):
                assert torch.equal(
                    forward_inputs[f"obs_image__{key}"],
                    image.to(torch.float32) / 255 * 2 - 1,
                )
                assert torch.equal(
                    forward_inputs[f"obs_image_mask__{key}"],
                    torch.full((batch_size,), key != _PHYAI_IMAGE_KEYS[2]),
                )

        _run_phyai_init_scenario(worker, _verify)

    _run_phyai_scenario(probe_pool, cfg, _scenario)


@_requires_phyai
def test_phyai_train_predict_defaults_to_deterministic_denoising(probe_pool):
    def _scenario(worker):
        def _verify(w, engine, _calls):
            engine.result = _phyai_rollout_result()
            w.predict(_phyai_env_obs(), mode="train")
            (request,) = engine.requests
            assert request.sigmas.eq(0).all()

        _run_phyai_init_scenario(worker, _verify)

    _run_phyai_scenario(probe_pool, _phyai_cfg(), _scenario)


# ---------------------------------------------------------------------------
# Moved pure-CPU EnvWorker / RolloutWorker / AsyncMultiStepRolloutWorker tests
# (kept in test_data.py so accelerator-shared test_models / test_fsdp /
# test_weight_syncer stay Ray-free on Ascend / MUSA / ROCm / CUDA runners)
# ---------------------------------------------------------------------------


def test_hf_rollout_prepare_for_inference_guards_non_base_policy(probe_pool):
    cfg = OmegaConf.create(
        {
            "runner": {"ckpt_path": None},
            "rollout": {
                "model": {"model_type": "openpi", "precision": "fp32"},
                "rlt_feature_model": None,
            },
        }
    )

    def _scenario(worker):
        from rlinf.models.embodiment.base_policy import BasePolicy
        from rlinf.workers.rollout.hf import huggingface_worker as hf_mod

        class _NonBasePolicyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

        class _BasePolicyStub(torch.nn.Module, BasePolicy):
            def __init__(self):
                super().__init__()
                self.prepared_device = None

            def prepare_for_inference(self, device):
                self.prepared_device = device

            def default_forward(self, *args, **kwargs):
                return None

            def predict_action_batch(self, *args, **kwargs):
                return None, {}

        worker.device = 0
        worker.setup_sample_params = lambda: None
        for model, expect_prepared in (
            (_NonBasePolicyModel(), False),
            (_BasePolicyStub(), True),
        ):
            with (
                patch.object(hf_mod, "get_model", lambda _cfg, m=model: m),
                patch.object(
                    hf_mod.PrefixRolloutRuntime,
                    "build",
                    staticmethod(lambda _cfg, _m, device=None: None),
                ),
            ):
                worker.init_worker()
            if expect_prepared:
                assert model.prepared_device == torch.device("cpu:0")
            else:
                assert not hasattr(model, "prepare_for_inference")

    _run_rollout_scenario(probe_pool, cfg, _scenario)


def _build_steam_prefix_runtime():
    from rlinf.algorithms.prefix_off_policy.rollout import PrefixRolloutRuntime
    from rlinf.algorithms.rlt.rlt_steam_critical_phase_gate import SteamRoutingGate
    from rlinf.models.embodiment.mlp_policy.prefix_mlp_policy import PrefixPolicy

    class _SteamIP:
        def __init__(self, image_keys):
            self.image_keys = image_keys

        def __call__(self, images, image_masks, return_tensors, train):
            del return_tensors, train
            return {
                "pixel_values": {
                    k: v.permute(0, 3, 1, 2).float() for k, v in images.items()
                },
                "image_masks": image_masks,
            }

    class _SteamCritic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(
                max_token_len=4,
                num_bins=2,
                fusion_hidden_dim=2,
                num_frames_per_pair=2,
                ensemble_size=1,
            )
            self.processor = SimpleNamespace(
                image_processor=_SteamIP(["image"]),
                process_text=lambda prompts, max_length, return_tensors: {
                    "input_ids": torch.zeros(
                        len(prompts), max_length, dtype=torch.long
                    ),
                    "attention_mask": torch.ones(len(prompts), max_length),
                },
            )

        def predict(self, observation):
            pair = observation["images"]["image"]
            score = (pair[:, 1] - pair[:, 0]).mean(dim=(1, 2, 3))
            return SimpleNamespace(
                predicted_values=score,
                hidden_states=score[:, None].repeat(1, 6) + 1.0,
            )

    class _FeatureModel:
        z_dim = 8

        def extract_prefix_obs(self, env_obs):
            batch = env_obs["states"].shape[0]
            return {
                "z_rl": torch.ones(batch, self.z_dim),
                "proprio": env_obs["states"].to(dtype=torch.float32),
                "ref_chunk": torch.zeros(batch, 4, 7),
            }

    gate_cfg = OmegaConf.create(
        {
            "chunk_size": 1,
            "lookback_chunks": 1,
            "actor_switch": {"enable": False, "collect_phase_features": True},
            "expert_takeover": {
                "enable": True,
                "warmup_chunks": 1,
                "patience_chunks": 1,
                "enter_threshold": 0.0,
            },
        }
    )
    policy = PrefixPolicy(
        prefix_dim=8,
        proprio_dim=3,
        action_dim=7,
        num_action_chunks=4,
        ref_num_action_chunks=4,
        actor_head_cfg={"name": "fixed_std_mlp", "hidden_dims": [8]},
        critic_head_cfg={"name": "multi_q_mlp", "hidden_dims": [8]},
    )
    return PrefixRolloutRuntime(
        OmegaConf.create(
            {
                "runner": {},
                "algorithm": {},
                "env": {"train": {"env_type": "maniskill_rlt"}},
            }
        ),
        policy,
        _FeatureModel(),
        gate=SteamRoutingGate(_SteamCritic(), gate_cfg),
    )


def test_prefix_rollout_preserves_steam_sources_and_epoch_resets(probe_pool):
    def _scenario(rollout):
        rollout.prefix_runtime = _build_steam_prefix_runtime()

        def step(ranks, pixels, *, stage_id=0):
            shards = [
                {
                    "obs": {
                        "main_images": torch.full(
                            (1, 2, 2, 3), pixel, dtype=torch.uint8
                        ),
                        "states": torch.zeros(1, 3),
                        "task_descriptions": ["insert"],
                    }
                }
                for pixel in pixels
            ]
            for index, shard in enumerate(shards):
                shape = (1,) if index == 0 else (1, 4)
                shard["dones"] = torch.zeros(shape, dtype=torch.bool)
            payload = rollout._predict_eval_shards(
                shards, (), peer_ranks=ranks, stage_id=stage_id
            )
            assert isinstance(payload, ActionPayload)
            assert payload.actions.shape == (len(ranks), 4, 7)
            return payload.rollout_infos

        assert not step([7, 9], [10, 100])["rlt_gate_score_ready"].any()
        infos = step([9, 7], [105, 11])
        assert infos["rlt_gate_score_ready"].all()
        torch.testing.assert_close(
            infos["rlt_gate_score_min"][:, 0], torch.tensor([5.0, 1.0])
        )
        torch.testing.assert_close(
            step([7], [14])["rlt_gate_score_min"][:, 0], torch.tensor([3.0])
        )
        assert not step([7, 9], [14, 105], stage_id=1)["rlt_gate_score_ready"].any()

        rollout.train_layout = EnvLayout(
            OmegaConf.create({"auto_reset": False}), 10, "env.train"
        )
        for epoch, chunk, pixel, ready in [
            (0, 0, 10, False),
            (0, 1, 12, True),
            (1, 0, 50, False),
        ]:
            request = PolicyInput(
                obs={
                    "main_images": torch.full((1, 2, 2, 3), pixel, dtype=torch.uint8),
                    "states": torch.zeros(1, 3),
                    "task_descriptions": ["insert"],
                },
                sources=[TrajectorySource(TrajectoryKey(0, epoch, 7, 0, chunk), 1)],
            )
            _, result = rollout._predict_rollout_actions(request)
            assert bool(result["rollout_infos"]["rlt_gate_score_ready"].any()) is ready

    _run_rollout_scenario(probe_pool, OmegaConf.create({}), _scenario)


@pytest.mark.parametrize("match_actor_precision", [True, False])
def test_multi_step_rollout_worker_init_worker_match_actor_precision(
    probe_pool, match_actor_precision
):
    actor_cfg = OmegaConf.create(
        {
            "model": {"model_type": "openpi", "is_lora": False},
            "fsdp_config": {
                "use_orig_params": True,
                "mixed_precision": {
                    "param_dtype": "bf16",
                    "reduce_dtype": "fp32",
                    "buffer_dtype": "fp32",
                    "cast_forward_inputs": False,
                    "cast_root_forward_inputs": False,
                },
                "wrappers": {"head": {"module_names": ["head"]}},
                "mixed_precision_policies": {
                    "fp32": {
                        "param_dtype": "fp32",
                        "reduce_dtype": "fp32",
                        "buffer_dtype": "fp32",
                    }
                },
                "mixed_precision_rules": {"head": "fp32"},
            },
        }
    )
    cfg = OmegaConf.create(
        {
            "rollout": {
                "match_actor_precision": match_actor_precision,
                "model": {"model_type": "openpi"},
                "enable_torch_compile": False,
            },
            "actor": actor_cfg,
            "runner": {},
        }
    )

    def _scenario(worker, match_prec=match_actor_precision):
        import rlinf.hybrid_engines.fsdp.mixed_precision as mp_mod
        from rlinf.workers.rollout.hf import huggingface_worker as hf_mod

        class _TinyMPModel(torch.nn.Module):
            _no_split_modules = ["Linear"]

            def __init__(self):
                super().__init__()
                self.backbone = torch.nn.Linear(4, 4)
                self.head = torch.nn.Linear(4, 2)

            def forward(self, x):
                return self.head(self.backbone(x))

        apply_calls = 0
        orig_apply = mp_mod.apply_mixed_precision

        def spy_apply(model, a_cfg):
            nonlocal apply_calls
            apply_calls += 1
            return orig_apply(model, a_cfg)

        worker.model_cfg = OmegaConf.create({"model_type": "openpi"})
        worker.setup_sample_params = lambda: None
        with (
            patch.object(mp_mod, "apply_mixed_precision", spy_apply),
            patch.object(hf_mod, "get_model", lambda _cfg: _TinyMPModel()),
            patch.object(
                hf_mod.PrefixRolloutRuntime,
                "build",
                staticmethod(lambda *a, **kw: None),
            ),
        ):
            worker.init_worker()
        assert apply_calls == (1 if match_prec else 0)
        expected_backbone = torch.bfloat16 if match_prec else torch.float32
        assert worker.hf_model.backbone.weight.dtype == expected_backbone
        assert worker.hf_model.head.weight.dtype == torch.float32
        with torch.no_grad():
            out = worker.hf_model(torch.randn(2, 4, dtype=expected_backbone))
        assert out.dtype == torch.float32

    _run_rollout_scenario(probe_pool, cfg, _scenario)


def test_rollout_request_sync_state_machine_coalescing_and_retry(probe_pool):
    cfg = OmegaConf.create({"actor": {"sync_weight_no_wait": True}})

    async def _scenario(worker):
        # 1. Request completes only after weights are applied.
        apply_gate = asyncio.Event()
        apply_started = asyncio.Event()

        async def _recv_once():
            apply_started.set()
            await apply_gate.wait()
            worker.version += 1
            return worker.version

        worker._recv_and_apply_actor_sync = _recv_once
        req_task = asyncio.create_task(worker.request_actor_sync_model())
        await asyncio.wait_for(apply_started.wait(), timeout=5.0)
        await asyncio.sleep(0)
        assert not req_task.done()
        assert worker._weight_sync_apply_total == 0
        assert worker.version == 0
        apply_gate.set()
        assert await asyncio.wait_for(req_task, timeout=5.0) == 1
        assert worker._weight_sync_apply_total == 1
        assert worker._weight_sync_work is None

        # 2. Failed receive clears work and allows subsequent retry.
        attempts = 0

        async def _recv_flaky():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("receive failed")
            worker.version = 2
            return worker.version

        worker._recv_and_apply_actor_sync = _recv_flaky
        with pytest.raises(RuntimeError, match="receive failed"):
            await worker.request_actor_sync_model()
        assert worker._weight_sync_work is None
        assert await worker.request_actor_sync_model() == 2
        assert attempts == 2

    _run_async_rollout_scenario(probe_pool, cfg, _scenario)

    async def _scenario_coalesce(worker):
        gates = [asyncio.Event(), asyncio.Event()]
        started = [asyncio.Event(), asyncio.Event()]

        async def _recv_ordered():
            idx = worker.version
            started[idx].set()
            await gates[idx].wait()
            worker.version += 1
            return worker.version

        worker._recv_and_apply_actor_sync = _recv_ordered
        first_req = asyncio.create_task(worker.request_actor_sync_model())
        await asyncio.wait_for(started[0].wait(), timeout=5.0)
        second_req = asyncio.create_task(worker.request_actor_sync_model())
        await asyncio.sleep(0)
        assert worker._weight_sync_coalesced_total == 1
        assert not first_req.done() and not second_req.done()
        gates[0].set()
        assert await asyncio.wait_for(first_req, timeout=5.0) == 1
        await asyncio.wait_for(started[1].wait(), timeout=5.0)
        assert not second_req.done() and worker.version == 1
        gates[1].set()
        assert await asyncio.wait_for(second_req, timeout=5.0) == 2
        assert worker._weight_sync_apply_total == 2
        assert worker._weight_sync_work is None

    _run_async_rollout_scenario(probe_pool, cfg, _scenario_coalesce)


def test_async_rollout_worker_decouples_publication_version_from_policy_step(
    probe_pool,
):
    cfg = OmegaConf.create(
        {
            "actor": {
                "group_name": "ActorGroup",
                "model": {"num_action_chunks": 1},
            },
            "algorithm": {"staleness_threshold": 1},
            "rollout": {"group_name": "RolloutGroup", "collect_prev_infos": True},
            "env": {"train": {"total_num_envs": 4}},
        }
    )

    async def _scenario(worker):
        steps_seen: list[int] = []
        worker.global_step = 100
        worker.finished_episodes = None
        worker.train_trajectories_per_step = 4
        worker.hf_model = SimpleNamespace(
            set_global_step=lambda step: steps_seen.append(step)
        )
        syncs = iter([(1, 100), (2, 103)])

        class _FakeSyncer:
            last_policy_step: int | None = None

            def receiver_initialized(self) -> bool:
                return True

            async def apply(self, model, recv) -> int:
                del model, recv
                version, policy_step = next(syncs)
                self.last_policy_step = policy_step
                return version

        worker.weight_syncer = _FakeSyncer()
        assert await worker.sync_model_from_actor() == 1
        assert worker.version == 1 and worker.policy_step == 100
        assert worker.finished_episodes == 400 and steps_seen == [100]

        policy_result = {
            "prev_logprobs": torch.zeros(1, 1),
            "prev_values": torch.zeros(1, 1),
            "forward_inputs": {},
        }
        worker.finished_episodes = 404
        await asyncio.wait_for(worker.wait_if_stale(), timeout=1.0)
        assert (
            float(
                worker._build_policy_output(
                    torch.zeros(1, 1), policy_result
                ).versions.item()
            )
            == 100.0
        )
        assert await worker.sync_model_from_actor() == 2
        assert worker.version == 2 and worker.policy_step == 103
        assert steps_seen == [100, 103]
        worker.finished_episodes = 416
        await asyncio.wait_for(worker.wait_if_stale(), timeout=1.0)
        assert (
            float(
                worker._build_policy_output(
                    torch.zeros(1, 1), policy_result
                ).versions.item()
            )
            == 103.0
        )

    _run_async_rollout_scenario(probe_pool, cfg, _scenario)


def test_env_worker_overlap_bootstrap_prefetch_and_metrics(probe_pool):
    cfg = OmegaConf.create(
        {
            "env": {
                "train": {
                    "total_num_envs": 2,
                    "max_steps_per_rollout_epoch": 8,
                    "env_type": "dummy",
                    "auto_reset": True,
                    "video_cfg": {"save_video": False},
                    "max_episode_steps": 10,
                },
                "eval": {
                    "total_num_envs": 2,
                    "max_steps_per_rollout_epoch": 8,
                    "env_type": "dummy",
                    "video_cfg": {"save_video": False},
                    "max_episode_steps": 10,
                },
            },
            "actor": {
                "model": {
                    "model_type": "dummy",
                    "num_action_chunks": 4,
                    "action_dim": 7,
                }
            },
            "rollout": {
                "group_name": "RolloutGroup",
                "pipeline_stage_num": 1,
                "collect_transitions": False,
            },
            "runner": {"val_check_interval": -1},
            "algorithm": {"rollout_epoch": 1},
        }
    )

    async def _scenario_prefetch(worker):
        mock_env = Mock(
            wait_delay=AsyncMock(),
            insert_delay_metrics=Mock(return_value=torch.empty(0)),
        )
        worker.env_list = [mock_env]
        worker.last_obs_list = [{"main_images": torch.zeros(2, 3, 224, 224)}]
        worker.last_intervened_info_list = [(None, None)]
        worker.send_to = Mock()
        mock_policy_output = Mock(
            actions=torch.zeros(2, 28),
            bootstrap_values=None,
            forward_inputs={"action": torch.zeros(2, 28)},
            versions=torch.zeros(2, 1),
            intervene_flags=None,
        )
        worker.recv_from = Mock(
            return_value=Mock(async_wait=AsyncMock(return_value=mock_policy_output))
        )
        worker.env_interact_step = Mock(
            return_value=(
                EnvOutput(
                    obs={"main_images": torch.zeros(2, 3, 224, 224)},
                    transition=EnvTransition(
                        dones=torch.zeros(2, 4, dtype=torch.bool),
                        truncations=torch.zeros(2, 4, dtype=torch.bool),
                        terminations=torch.zeros(2, 4, dtype=torch.bool),
                    ),
                ),
                {"episode_len": torch.tensor([1, 2])},
                {},
            )
        )
        worker.send_env_batch = Mock()
        worker.store_last_obs_and_intervened_info = Mock()
        worker.finish_rollout = Mock()
        worker.compute_bootstrap_rewards = Mock(return_value=torch.zeros(2, 4))
        worker.record_env_metrics = Mock()
        dummy_bootstrap = [
            EnvOutput(
                obs={"m": torch.zeros(1)},
                transition=EnvTransition(dones=torch.zeros(1, 4)),
            )
        ]
        worker._bootstrap_and_send_train = Mock(return_value=dummy_bootstrap)
        worker.prefetch_train_bootstrap(Mock())
        assert worker._prefetched_train_bootstrap == dummy_bootstrap
        with pytest.raises(
            RuntimeError, match="A prefetched train bootstrap already exists"
        ):
            worker.prefetch_train_bootstrap(Mock())

        fut = asyncio.get_running_loop().create_future()
        fut.set_result(None)
        worker.send_rollout_trajectories = Mock(return_value=fut)
        await worker.interact(Mock(), Mock(), None)
        assert worker._prefetched_train_bootstrap is None
        worker._bootstrap_and_send_train.assert_called_once()
        assert worker.record_env_metrics.call_count == 2

        # record_env_metrics appends tensors as-is.
        env_metrics: dict = {}
        EnvWorker.record_env_metrics(
            worker, env_metrics, {"episode_len": torch.tensor([5, 6])}
        )
        EnvWorker.record_env_metrics(
            worker, env_metrics, {"episode_len": torch.tensor([7, 8])}
        )
        assert len(env_metrics["episode_len"]) == 2
        assert torch.equal(env_metrics["episode_len"][0], torch.tensor([5, 6]))
        assert torch.equal(env_metrics["episode_len"][1], torch.tensor([7, 8]))

        # Non-auto-reset records metrics only on final chunk.
        worker.cfg.env.train.auto_reset = False
        worker.train_assignment.cfg.auto_reset = False
        worker.record_env_metrics = Mock()
        worker.send_rollout_trajectories = Mock(
            return_value=Mock(wait=Mock(return_value=None))
        )
        await worker.interact(Mock(), Mock(), None)
        assert worker.record_env_metrics.call_count == 1

    _run_env_scenario(probe_pool, cfg, _scenario_prefetch)


@pytest.mark.parametrize("param_dtype", ["bf16", None])
def test_openwam_sft_model_provider_preserves_config_references(
    probe_pool, param_dtype
):
    """The shared SFT worker keeps root references and accepts null mixed precision."""
    import hydra

    config_dir = Path(__file__).resolve().parents[2] / "examples/sft/config"
    with hydra.initialize_config_dir(version_base="1.1", config_dir=str(config_dir)):
        cfg = hydra.compose(config_name="libero_sft_openwam")
    cfg.cluster.num_nodes = 1
    cfg.cluster.component_placement = OmegaConf.create(
        {"actor": {"node_group": "node", "placement": "0"}}
    )
    cfg.actor.global_batch_size = 1
    cfg.actor.micro_batch_size = 1
    cfg.actor.model.model_path = "${runner.logger.log_path}/model"
    if param_dtype is None:
        cfg.actor.fsdp_config.mixed_precision = None
    else:
        cfg.actor.fsdp_config.mixed_precision.param_dtype = param_dtype
    expected_model_path = cfg.runner.logger.log_path + "/model"

    def _scenario(worker):
        import rlinf.models as models

        def build_model(model_cfg, torch_dtype):
            assert model_cfg.model_path == expected_model_path
            assert model_cfg.runtime_dtype == param_dtype
            assert torch_dtype == torch.float32
            return torch.nn.Linear(1, 1)

        with mock.patch.dict(models._MODEL_REGISTRY, {"openwam": build_model}):
            assert isinstance(worker.model_provider_func(), torch.nn.Linear)

    _run_vla_sft_scenario(probe_pool, cfg, _scenario)


def test_openwam_sft_resume_forwards_the_epoch_via_shared_vla_worker(
    probe_pool, tmp_path
):
    """FSDPVlaSftWorker restores OpenWAM mixture epochs through forward_set_epoch."""
    pytest.importorskip("torchdata")
    ckpt_src = tmp_path / "src_ckpt"
    ckpt_src.mkdir()
    (ckpt_src / "config.yaml").write_text(
        "dataloader:\n"
        "  type: mixture\n"
        "  datasets:\n"
        "    libero: {enabled: true, dataset_dir: /train-host/libero}\n"
    )
    ckpt = tmp_path / "global_step_1" / "actor"
    ckpt.mkdir(parents=True)
    cfg = OmegaConf.create(
        {
            "actor": {
                "model": {"model_type": "openwam", "model_path": str(ckpt_src)},
                "global_batch_size": 2,
                "micro_batch_size": 2,
                "seed": 3,
            },
            "data": {"num_workers": 0},
        }
    )
    ckpt_dir = str(ckpt)

    def _scenario(worker):
        from rlinf.data.datasets.common.epoch import forward_set_epoch
        from rlinf.utils.utils import get_rng_state

        class _FakeMixture(torch.utils.data.Dataset):
            def __init__(self):
                self.epochs = []

            def __len__(self):
                return 6

            def __getitem__(self, index):
                return {"index": index, "epoch": self.epochs[-1] if self.epochs else 0}

            def set_epoch(self, epoch):
                self.epochs.append(int(epoch))

        built = []

        def fake_build_dataset(dl_cfg, split):
            built.append(_FakeMixture())
            return built[-1]

        registry = ModuleType("openwam.dataloader.registry")
        registry.build_dataset = fake_build_dataset
        fake_mods = {
            "openwam": ModuleType("openwam"),
            "openwam.dataloader": ModuleType("openwam.dataloader"),
            "openwam.dataloader.registry": registry,
        }
        with mock.patch.dict(sys.modules, fake_mods):
            worker._probe_build_dataloader = None
            source, _ = worker.build_dataloader("/root")
            forward_set_epoch(source, 2)
            iterator = iter(source)
            next(iterator)

            state = source.state_dict()
            state["_rlinf_data_epoch"] = 2
            torch.save([state], Path(ckpt_dir) / "data.pt")
            torch.save([get_rng_state()], Path(ckpt_dir) / "rng.pt")

            worker.data_loader, _ = worker.build_dataloader("/root")
            worker.data_iter = None
            worker._data_epoch = 0
            worker._load_data_checkpoint(ckpt_dir)
            assert worker._data_epoch == 2
            assert built[-1].epochs[-1] == 2
            remaining = [sample for batch in worker.data_iter for sample in batch]
            assert len(remaining) == 4
            assert {sample["epoch"] for sample in remaining} == {2}

    _run_vla_sft_scenario(probe_pool, cfg, _scenario)
