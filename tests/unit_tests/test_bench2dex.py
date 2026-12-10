# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Bench2Dex evaluation, scene lifecycle, and recipe contracts."""

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from evaluations.bench2dex.run_all_channels import (
    channel_command,
    evaluate_channel,
    parse_gpu_ids,
    plan_batches,
)
from rlinf.envs.sim.bench2dex.evaluation import configure_profile, normalize_profile


def test_runtime_releases_contact_reader_before_scene_teardown(monkeypatch):
    from rlinf.envs.sim.bench2dex.runtime import Bench2DexRuntime

    events = []

    class Reader:
        def __init__(self, name):
            self.name = name

        def close(self):
            events.append(self.name)

    class Stage:
        def GetPrimAtPath(self, path):
            return SimpleNamespace(IsValid=lambda: False)

    episode_runtime = ModuleType("utils.episode_runtime")
    episode_runtime.clear_scene_prims_preserve_robot = lambda **kwargs: events.append(
        "scene"
    )
    usd_prims = ModuleType("utils.usd_prims")
    usd_prims.get_current_stage_compat = Stage
    usd_prims.delete_prim_compat = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "utils.episode_runtime", episode_runtime)
    monkeypatch.setitem(sys.modules, "utils.usd_prims", usd_prims)

    runtime = object.__new__(Bench2DexRuntime)
    runtime.camera_rig = runtime.tactile_rig = None
    runtime.contact_reader = Reader("first")
    runtime.runtime = object()
    runtime._closed = False
    runtime.sim = SimpleNamespace(
        clear_all_callbacks=lambda: events.append("callbacks"),
        clear_instance=lambda: events.append("instance"),
    )
    runtime.app = Reader("app")

    runtime._clear_scene()
    runtime._clear_scene()
    assert events == ["first", "scene"]
    assert runtime.contact_reader is None

    runtime.contact_reader = Reader("second")
    runtime.runtime = object()
    runtime.close()
    runtime.close()
    assert events == [
        "first",
        "scene",
        "second",
        "scene",
        "callbacks",
        "instance",
        "app",
    ]
    assert runtime.contact_reader is None


@pytest.mark.parametrize(
    ("channel", "invariant", "covariant"),
    [
        ("none", False, False),
        ("cov", False, True),
        ("inv", True, False),
        ("inv_cov", True, True),
    ],
)
def test_evaluation_channels_keep_distinct_variation_axes(
    channel, invariant, covariant
):
    original = {"appearance": {"background": {"sentinel": "kept"}}}
    config = configure_profile(original, channel)
    for category, axis in (
        ("appearance", "background"),
        ("appearance", "table_surface"),
        ("appearance", "light"),
        ("clutter", "tabletop"),
        ("spatial", "camera"),
    ):
        assert config[category][axis]["enabled"] is invariant
    for axis in ("object_pose", "table_height"):
        assert config["spatial"][axis]["enabled"] is covariant
    if covariant:
        assert config["spatial"]["object_pose"]["position_jitter_cm"] == 2.0
        assert config["spatial"]["object_pose"]["yaw_jitter_deg"] == 10.0
        assert config["spatial"]["table_height"]["offset_m_range"] == [-0.05, 0.05]
    assert config["appearance"]["background"]["sentinel"] == "kept"
    assert original == {"appearance": {"background": {"sentinel": "kept"}}}


def test_evaluation_rejects_unknown_channel():
    with pytest.raises(ValueError):
        normalize_profile("unknown")


@pytest.mark.parametrize(("num_envs", "num_gpus"), [(3, 1), (8, 8)])
def test_parallel_evaluation_command_keeps_episode_and_seed_contract(
    num_envs, num_gpus, compose_bench2dex_recipe
):
    command = channel_command(
        Path("/repo"),
        "example",
        "inv_cov",
        4 * num_envs,
        7,
        Path("/output"),
        Path("/anchors"),
        123,
        456,
        "unseen",
        [],
        num_envs=num_envs,
        num_gpus=num_gpus,
    )
    placement = "0" if num_gpus == 1 else "0-7"
    assert "~cluster.component_placement" in command
    assert r"+cluster.component_placement={env\, rollout:" + placement + "}" in command
    cfg = compose_bench2dex_recipe(
        "evaluations/bench2dex",
        "bench2dex_task22_openpi_pi05_eval",
        overrides=command[4:],
    )
    assert dict(cfg.cluster.component_placement) == {
        "env, rollout": 0 if num_gpus == 1 else "0-7"
    }
    # Verify placement override also replaces a different base placement key.
    rekeyed = channel_command(
        Path("/repo"),
        "example",
        "inv_cov",
        4 * num_envs,
        7,
        Path("/output"),
        Path("/anchors"),
        123,
        456,
        "unseen",
        ["~cluster.component_placement", "+cluster.component_placement={all: 0-3}"],
        num_envs=num_envs,
        num_gpus=num_gpus,
    )
    rekeyed_cfg = compose_bench2dex_recipe(
        "evaluations/bench2dex",
        "bench2dex_task22_openpi_pi05_eval",
        overrides=rekeyed[4:],
    )
    assert dict(rekeyed_cfg.cluster.component_placement) == {
        "env, rollout": 0 if num_gpus == 1 else "0-7"
    }
    assert "env.eval.rollout_epoch=4" in command
    assert f"env.eval.total_num_envs={num_envs}" in command
    assert "env.eval.auto_reset=false" in command
    assert "env.eval.seed=123" in command
    assert "env.eval.init_params.inv_cov_seed=456" in command
    assert "env.eval.init_params.start_episode=7" in command
    assert "env.eval.init_params.anchor_dir=/anchors" in command
    assert "env.eval.init_params.generalization_profile=inv_cov" in command


@pytest.mark.parametrize(
    ("episodes", "num_envs", "num_gpus", "error"),
    [
        (5, 2, 1, "episodes divisible by num_envs"),
        (12, 3, 8, "num_envs divisible by num_gpus"),
    ],
)
def test_parallel_evaluation_rejects_incomplete_batch(
    episodes, num_envs, num_gpus, error
):
    with pytest.raises(ValueError, match=error):
        channel_command(
            Path("/repo"),
            "example",
            "none",
            episodes,
            1,
            Path("/out"),
            Path("/anchors"),
            1,
            2,
            "unseen",
            [],
            num_envs=num_envs,
            num_gpus=num_gpus,
        )


@pytest.mark.parametrize(
    ("episodes", "envs", "gpus"), [(49, 32, 8), (37, 16, 4), (50, 1, 4), (50, 6, 4)]
)
def test_parallel_evaluation_never_exceeds_per_gpu_density(episodes, envs, gpus):
    batches = plan_batches(episodes, envs, gpus, episodes)
    density = -(-min(envs, episodes) // min(gpus, envs))
    assert sum(count for _, count, _, _ in batches) == episodes
    for _, count, num_envs, num_gpus in batches:
        assert num_envs <= envs and num_gpus <= gpus
        assert num_envs % num_gpus == 0 and count % num_envs == 0
        assert num_envs // num_gpus <= density


@pytest.mark.parametrize("value", ["", "0,1,", "0,0", "a"])
def test_parallel_evaluation_rejects_invalid_gpu_ids(value):
    with pytest.raises(ValueError, match="GPU IDs"):
        parse_gpu_ids(value)


def test_parallel_evaluation_ignores_stale_results(tmp_path, monkeypatch):
    import json

    from evaluations.bench2dex import run_all_channels

    stale = tmp_path / "none"
    (stale / "shards" / "000007").mkdir(parents=True)
    (stale / "summary.json").write_text("{}")
    (stale / "shards" / "000007" / "summary.json").write_text("{}")
    args = SimpleNamespace(
        config_name="example",
        num_episodes=4,
        num_envs=4,
        gpu_ids=["0", "1"],
        episodes_per_process=0,
        anchor_dir=tmp_path,
        seed=1,
        inv_cov_seed=2,
        generalization_split="unseen",
    )

    def run(command, *, env, check):
        for rank in range(2):
            shard = stale / "shards" / f"{rank:06d}"
            shard.mkdir(parents=True)
            (shard / "summary.json").write_text("{}")
        return subprocess.CompletedProcess(command, 0)

    seen = {}

    def summarize(source, directories, output, *, expected_episodes=None):
        seen["directories"] = directories
        return {"metadata": {"n_episodes": 4}}

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(run_all_channels, "summarize_channel", summarize)
    status, _ = evaluate_channel(
        Path("/repo"), args, "none", tmp_path, {}, [], tmp_path
    )
    assert status == "ok"
    assert not (stale / "summary.json").exists()
    assert seen["directories"] == [
        stale / "shards" / "000000",
        stale / "shards" / "000001",
    ]
    assert json.loads((stale / "shards" / "000000" / "summary.json").read_text()) == {}


@pytest.mark.parametrize(
    ("num_envs", "expected"),
    [
        (32, [(1, 32, 1, 8), (33, 16, 1, 8), (49, 2, 1, 2)]),
        (1, [(1, 1, 50, 1)]),
    ],
)
def test_parallel_evaluation_places_each_batch(
    tmp_path,
    monkeypatch,
    compose_bench2dex_recipe,
    bench2dex_params,
    num_envs,
    expected,
):
    from rlinf.envs.sim.bench2dex.spec import validate_bench2dex_env_cfg

    args = SimpleNamespace(
        config_name="bench2dex_task22_openpi_pi05_eval",
        num_episodes=50,
        num_envs=num_envs,
        gpu_ids=[str(gpu) for gpu in range(8)],
        episodes_per_process=0,
        anchor_dir=tmp_path,
        seed=123,
        inv_cov_seed=456,
        generalization_split="unseen",
    )
    commands = []

    def collect_command(command, *, env, check):
        commands.append(command[4:])
        return subprocess.CompletedProcess(command, 0)

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", collect_command)
        evaluate_channel(Path("/repo"), args, "none", tmp_path, {}, [], tmp_path)

    assert len(commands) == len(expected)
    for command, (start, env_count, rollout_epoch, workers) in zip(
        commands, expected, strict=True
    ):
        cfg = compose_bench2dex_recipe(
            "evaluations/bench2dex", args.config_name, overrides=command
        )
        placement = 0 if workers == 1 else f"0-{workers - 1}"
        assert dict(cfg.cluster.component_placement) == {"env, rollout": placement}
        assert cfg.env.eval.total_num_envs == env_count
        assert cfg.env.eval.rollout_epoch == rollout_epoch
        assert cfg.env.eval.init_params.start_episode == start

        params = cfg.env.eval.init_params
        params.source_path = bench2dex_params["source_path"]
        params.task = bench2dex_params["task"]
        params.embodiment = bench2dex_params["embodiment"]
        params.max_control_steps = cfg.env.eval.max_episode_steps
        cfg.rollout.model.action_dim = 1
        validate_bench2dex_env_cfg(
            cfg, cfg.env.eval, cfg.rollout.model, workers, "eval", actor_world_size=None
        )


@dataclass
class _MetricsResult:
    stable_success: bool = True


class _CPURuntime:
    """Replace only the Isaac boundary while using real spawned workers."""

    def __init__(self, config, seed, shard, shards):
        self.episode_index = config.get("start_episode", 1) - 1 + shard
        self.episode_stride = shards
        self.base_seed = seed

    def reset(self, seed=None, reset_state_id=None):
        index = self.episode_index if reset_state_id is None else reset_state_id
        if reset_state_id is None:
            self.episode_index += self.episode_stride
        self.info = {
            "seed": self.base_seed + index if seed is None else seed,
            "episode_index": index + 1,
            "control_steps": 0,
            "episode_return": 0.0,
            "success_once": False,
        }
        self.obs = {
            "images": {"main": np.zeros((2, 2, 3), dtype=np.uint8)},
            "state": np.zeros(1, dtype=np.float32),
            "instruction": "test",
        }
        return self.obs, self.info

    def chunk_step(self, actions, *, capture_intermediate_observations=True):
        return [(self.obs, 0.0, True, False, dict(self.info, action_steps=1))]

    def close(self):
        pass


class _UnresponsiveCloseRuntime(_CPURuntime):
    """One simulator process ignores termination while closing its runtime."""

    def __init__(self, config, seed, shard, shards):
        super().__init__(config, seed, shard, shards)
        self.block_close = shard == 0

    def close(self):
        if self.block_close:
            import signal
            import time

            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            while True:
                time.sleep(1)


@pytest.fixture
def bench2dex_params(tmp_path):
    source = tmp_path / "bench2dex"
    metadata = {
        "scenes/test.yaml": {"metrics": {"expert_time_step": 4}},
        "robots/active_dof_maps.yml": {
            "robots": {
                "test": {
                    "full_dof": 1,
                    "active_dof": 1,
                    "full_joint_names": ["joint"],
                    "active_indices": [0],
                }
            }
        },
        "configs/collect/default.yaml": {},
    }
    for name, value in metadata.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    return {
        "source_path": str(source),
        "assets_path": str(tmp_path / "assets"),
        "task": "test",
        "embodiment": "test",
        "collect_config": "configs/collect/default.yaml",
        "physics_dt": 0.1,
        "control_decimation": 3,
        "cameras": {"main": "main"},
        "start_episode": 1,
    }


def test_scene_without_expert_duration_uses_configured_episode_limit(bench2dex_params):
    from rlinf.envs.sim.bench2dex.spec import Bench2DexSpec

    path = Path(bench2dex_params["source_path"]) / "scenes/test.yaml"
    scene = json.loads(path.read_text())
    scene["metrics"]["expert_time_step"] = None
    path.write_text(json.dumps(scene))

    with pytest.raises(ValueError, match="Set max_episode_steps"):
        Bench2DexSpec.from_config(bench2dex_params)
    spec = Bench2DexSpec.from_config(bench2dex_params, fallback_control_steps=7)
    assert spec.max_control_steps == 7
    explicit = Bench2DexSpec.from_config(
        dict(bench2dex_params, max_control_steps=9), fallback_control_steps=7
    )
    assert explicit.max_control_steps == 9


@pytest.fixture
def cpu_env_factory(monkeypatch, bench2dex_params):
    from omegaconf import OmegaConf

    from rlinf.envs.sim.bench2dex import bench2dex_env

    monkeypatch.setattr(bench2dex_env, "make_bench2dex_runtime", _CPURuntime)

    def create(*, fixed_ids=False, lazy=True, is_eval=False, rollout_epoch=1):
        cfg = OmegaConf.create(
            {
                "seed": 123,
                "auto_reset": False,
                "group_size": 2 if fixed_ids else 1,
                "use_fixed_reset_state_ids": fixed_ids,
                "enable_offload": lazy,
                "skip_intermediate_renders": True,
                "is_eval": is_eval,
                "rollout_epoch": rollout_epoch,
                "init_params": bench2dex_params,
            }
        )
        return bench2dex_env.Bench2DexEnv(cfg, 2, 0, 1, None)

    return create


@pytest.mark.parametrize("fixed_ids", [False, True])
@pytest.mark.parametrize("lazy", [False, True])
def test_offload_rebuild_preserves_episode_sequence(cpu_env_factory, fixed_ids, lazy):
    import torch

    env = cpu_env_factory(fixed_ids=fixed_ids, lazy=lazy)
    try:
        if lazy:
            assert env.env is None
            env.offload()
        _, info = env.reset()
        assert info["episode_index"] == ([1, 1] if fixed_ids else [1, 2])
        old_workers = list(env.env.workers)
        old_pids = {worker.process.pid for worker in old_workers}
        env.chunk_step(torch.zeros((2, 1, 1)))
        env.update_reset_state_ids()
        env.offload()
        assert env.env is None
        assert all(not worker.process.is_alive() for worker in old_workers)
        env.offload()
        _, info = env.reset()
        assert info["episode_index"] == ([2, 2] if fixed_ids else [3, 4])
        assert info["seed"] == ([124, 124] if fixed_ids else [125, 126])
        assert old_pids.isdisjoint(worker.process.pid for worker in env.env.workers)
    finally:
        env.close()
    env.close()
    env.offload()
    with pytest.raises(RuntimeError, match="closed"):
        env.reset()


class _FailingInitRuntime:
    def __init__(self, config, seed, shard, shards):
        if shard == 0:
            raise RuntimeError("unique_init_boom_12345")
        self.inner = _CPURuntime(config, seed, shard, shards)

    def __getattr__(self, name):
        return getattr(self.inner, name)


class _FailingResetRuntime(_CPURuntime):
    def reset(self, seed=None, reset_state_id=None):
        if self.episode_index % self.episode_stride == 0:
            raise RuntimeError("reset_boom")
        obs, info = super().reset(seed, reset_state_id)
        obs = dict(obs, images={"main": np.zeros((512, 512, 3), dtype=np.uint8)})
        return obs, info


def test_subprocess_init_failure_reports_child_traceback(monkeypatch, cpu_env_factory):
    from rlinf.envs.sim.bench2dex import bench2dex_env

    monkeypatch.setattr(bench2dex_env, "make_bench2dex_runtime", _FailingInitRuntime)
    with pytest.raises(RuntimeError, match="unique_init_boom_12345"):
        cpu_env_factory(lazy=False)


def test_subprocess_failure_closes_siblings_quickly(monkeypatch, cpu_env_factory):
    import time

    from rlinf.envs.sim.bench2dex import bench2dex_env

    monkeypatch.setattr(bench2dex_env, "make_bench2dex_runtime", _FailingResetRuntime)
    env = cpu_env_factory()
    try:
        with pytest.raises(RuntimeError, match="reset_boom"):
            env.reset()
        workers = list(env.env.workers)
        start = time.monotonic()
        env.close()
        assert time.monotonic() - start < 5
        assert all(not worker.process.is_alive() for worker in workers)
    finally:
        env.close()


def test_wrap_info_keeps_typed_terminal_metrics(cpu_env_factory):
    import torch

    env = cpu_env_factory()
    env.reward_coef = 2.0
    base = {"control_steps": 3, "episode_return": 1.0, "success_once": True}
    env._infos = [
        dict(
            base,
            metrics={
                "stable_success": True,
                "steps": 7,
                "score": 0.5,
                "time_to_stable_success_s": 1.25,
                "return": 999.0,
                "reward": 999.0,
                "episode_len": 999,
                "success_once": False,
            },
        ),
        dict(
            base,
            metrics={
                "stable_success": False,
                "steps": 9,
                "score": None,
                "time_to_stable_success_s": None,
                "return": -1.0,
            },
        ),
    ]
    episode = env._wrap_info([0, 1])["episode"]
    assert episode["stable_success"].dtype == torch.bool
    assert episode["steps"].tolist() == [7, 9]
    assert "score" not in episode
    assert "time_to_stable_success_s" not in episode
    # Core episode keys must not be overwritten by metrics.
    assert episode["return"].tolist() == [2.0, 2.0]
    assert episode["episode_len"].tolist() == [3, 3]
    assert episode["success_once"].tolist() == [True, True]

    # Unmasked training (is_eval=False, auto_reset=False) omits optional
    # terminal metrics when some scenes are still unfinished.
    env._infos[1] = dict(base)
    episode = env._wrap_info([0, 1])["episode"]
    assert "stable_success" not in episode
    assert "score" not in episode
    env.close()

    # Eval (where EnvWorker masks rows by newly_done) keeps typed terminal
    # metrics with typed defaults for unfinished rows, isolates newly finished
    # envs from stale prior-chunk None values, and omits success-only nullable metrics.
    eval_env = cpu_env_factory(is_eval=True)
    eval_env._infos = [
        dict(
            base,
            metrics={
                "stable_success": False,
                "steps": 7,
                "score": None,
                "time_to_stable_success_s": None,
            },
        ),
        dict(
            base,
            metrics={
                "stable_success": True,
                "steps": 9,
                "score": 0.5,
                "time_to_stable_success_s": 2.0,
            },
        ),
    ]
    episode = eval_env._wrap_info([0, 1], finished_env_ids=[1])["episode"]
    assert episode["stable_success"].tolist() == [False, True]
    assert episode["stable_success"].dtype == torch.bool
    assert episode["score"].tolist() == pytest.approx([0.0, 0.5])
    assert episode["score"].dtype == torch.float32
    assert "time_to_stable_success_s" not in episode
    eval_env.close()


def test_eval_results_require_policy_name(bench2dex_params, tmp_path):
    from omegaconf import OmegaConf

    from rlinf.envs.sim.bench2dex import bench2dex_env

    cfg = OmegaConf.create(
        {
            "seed": 1,
            "auto_reset": False,
            "use_fixed_reset_state_ids": False,
            "enable_offload": True,
            "is_eval": True,
            "init_params": dict(
                bench2dex_params, output_dir=str(tmp_path), policy_name=None
            ),
        }
    )
    with pytest.raises(ValueError, match="policy_name"):
        bench2dex_env.Bench2DexEnv(cfg, 1, 0, 1, None)


def test_auto_reset_keeps_action_steps(cpu_env_factory):
    import torch

    env = cpu_env_factory()
    env.auto_reset = True
    try:
        _, _, _, _, infos = env.chunk_step(torch.zeros((2, 1, 1)))
        assert infos[-1]["action_steps"].tolist() == [1, 1]
        assert infos[-1]["action_steps"].dtype == torch.int64
    finally:
        env.close()


def test_offload_rejects_live_episode(cpu_env_factory):
    env = cpu_env_factory()
    try:
        env.reset()
        with pytest.raises(RuntimeError, match="completed episodes"):
            env.offload()
        assert all(worker.process.is_alive() for worker in env.env.workers)
    finally:
        env.close()


def test_offload_reaps_child_ignoring_termination(cpu_env_factory, monkeypatch):
    import signal

    import torch

    from rlinf.envs.sim.bench2dex import bench2dex_env
    from rlinf.envs.sim.bench2dex import venv as bench2dex_venv

    monkeypatch.setattr(bench2dex_venv, "_CLOSE_TIMEOUT_S", 0.2)
    monkeypatch.setattr(bench2dex_venv, "_TERMINATE_TIMEOUT_S", 0.2)
    monkeypatch.setattr(
        bench2dex_env, "make_bench2dex_runtime", _UnresponsiveCloseRuntime
    )
    env = cpu_env_factory()
    workers = []
    try:
        env.reset()
        workers = list(env.env.workers)
        env.chunk_step(torch.zeros((2, 1, 1)))
        env.offload()
        assert env.env is None
        assert all(not worker.process.is_alive() for worker in workers)
        assert workers[0].process.exitcode == -signal.SIGKILL
        assert workers[1].process.exitcode == 0
        env.offload()
    finally:
        for worker in workers:
            if worker.process.is_alive():
                worker.process.kill()
            worker.process.join(timeout=5)
        env.close()


@pytest.mark.parametrize(
    "key,value",
    [
        ("env.train.auto_reset", True),
        ("env.train.max_steps_per_rollout_epoch", 1),
        ("runner.use_training_pipeline", True),
        ("runner.enable_decoupled_mode", True),
        ("algorithm.loss_type", "decoupled_actor_critic"),
    ],
)
def test_environment_offload_config_contract(bench2dex_params, key, value):
    from omegaconf import OmegaConf

    from rlinf.envs.sim.bench2dex.spec import validate_bench2dex_env_cfg

    cfg = OmegaConf.create(
        {
            "runner": {},
            "rollout": {"pipeline_stage_num": 1},
            "algorithm": {
                "group_size": 1,
                "adv_type": "gae",
                "loss_type": "actor_critic",
            },
            "env": {
                "train": {
                    "env_type": "bench2dex",
                    "total_num_envs": 2,
                    "enable_offload": True,
                    "auto_reset": False,
                    "max_episode_steps": 2,
                    "max_steps_per_rollout_epoch": 2,
                    "init_params": bench2dex_params,
                }
            },
        }
    )
    model = OmegaConf.create(
        {"action_dim": 1, "num_action_chunks": 1, "model_type": "mlp"}
    )
    validate_bench2dex_env_cfg(
        cfg, cfg.env.train, model, 1, "train", actor_world_size=1
    )
    OmegaConf.update(cfg, key, value)
    with pytest.raises(ValueError, match="offload"):
        validate_bench2dex_env_cfg(
            cfg, cfg.env.train, model, 1, "train", actor_world_size=1
        )


@pytest.fixture
def runtime_factory():
    from rlinf.envs.sim.bench2dex.runtime import Bench2DexRuntime

    def create(*, success_reward_coef=0.2):
        observations = []
        runtime = object.__new__(Bench2DexRuntime)
        runtime.config = {"success_reward_coef": success_reward_coef}
        runtime.task = {"metrics": {}}
        runtime.spec = SimpleNamespace(
            physics_dt=0.1, control_decimation=1, max_control_steps=30
        )
        runtime.dof = SimpleNamespace(
            active_joint_names=("joint",), full_joint_names=("joint",)
        )
        runtime.contact_reader = runtime.joint_limits = None
        runtime.early_stop = True

        def observe():
            observations.append(runtime.control_steps)
            return {"frame": len(observations)}

        runtime._advance_physics = lambda: None
        runtime._set_action = lambda action: {}
        runtime._read_object_states = lambda: {}
        runtime._read_robot_state = lambda: {}
        runtime._observe = observe
        runtime._info = lambda: {"episode_return": runtime.episode_return}
        runtime.metrics = SimpleNamespace(
            success=False,
            update=lambda *args, **kwargs: None,
            finalize=lambda **kwargs: _MetricsResult(),
        )
        runtime._reset_episode_counters()
        return runtime, observations

    return create


@pytest.mark.parametrize("capture_intermediate", [False, True])
def test_runtime_chunk_and_camera_semantics(runtime_factory, capture_intermediate):
    runtime, observations = runtime_factory()
    transitions = runtime.chunk_step(
        np.zeros((20, 1)), capture_intermediate_observations=capture_intermediate
    )
    assert len(transitions) == 20
    assert [item[1] for item in transitions] == [0.0] * 20
    assert len(observations) == (20 if capture_intermediate else 1)
    assert runtime.episode_return == 0.0

    runtime.metrics.success = True
    final = runtime.step(np.zeros(1))
    assert final[1] == pytest.approx(0.2)
    assert final[2] is True
    assert final[4]["episode_return"] == pytest.approx(0.2)
    assert "success_reward_return" not in final[4]["metrics"]
    assert runtime.episode_return == pytest.approx(0.2)
    assert runtime.step(np.zeros(1))[1] == 0.0


@pytest.fixture
def compose_bench2dex_recipe(monkeypatch):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    repo = Path(__file__).resolve().parents[2]
    for key, value in {
        "REPO_PATH": str(repo),
        "EMBODIED_PATH": str(repo / "examples/embodiment"),
        "BENCH2DEX_PATH": "/bench",
        "BENCH2DEX_ASSETS_PATH": "/assets",
        "BENCH2DEX_PI05_PATH": "/model",
        "BENCH2DEX_ANCHOR_DIR": "/anchors",
    }.items():
        monkeypatch.setenv(key, value)

    def load(config_dir, config_name, overrides=()):
        with initialize_config_dir(str(repo / config_dir), version_base="1.1"):
            cfg = compose(config_name=config_name, overrides=list(overrides))
        OmegaConf.resolve(cfg)
        return cfg

    return load


@pytest.mark.parametrize(
    "config_name,task,embodiment,action_dim,budget,slots",
    [
        (
            "bench2dex_task22_ppo_openpi_pi05",
            "22_tool_box_loading",
            "multi_panda_with_orca",
            40,
            681,
            700,
        ),
        (
            "bench2dex_task22_async_ppo_openpi_pi05",
            "22_tool_box_loading",
            "multi_panda_with_orca",
            40,
            681,
            700,
        ),
        (
            "bench2dex_task22_openpi_pi05_eval",
            "22_tool_box_loading",
            "multi_panda_with_orca",
            40,
            681,
            700,
        ),
        (
            "bench2dex_task64_ppo_openpi_pi05",
            "64_sports_ball_cup_sort",
            "multi_panda_with_allegro",
            32,
            665,
            680,
        ),
        (
            "bench2dex_task64_async_ppo_openpi_pi05",
            "64_sports_ball_cup_sort",
            "multi_panda_with_allegro",
            32,
            665,
            680,
        ),
        (
            "bench2dex_task64_grpo_openpi_pi05",
            "64_sports_ball_cup_sort",
            "multi_panda_with_allegro",
            32,
            665,
            680,
        ),
        (
            "bench2dex_task64_openpi_pi05_eval",
            "64_sports_ball_cup_sort",
            "multi_panda_with_allegro",
            32,
            665,
            680,
        ),
    ],
)
def test_bench2dex_recipes(
    compose_bench2dex_recipe, config_name, task, embodiment, action_dim, budget, slots
):
    only_eval = config_name.endswith("_eval")
    config_dir = "evaluations/bench2dex" if only_eval else "examples/embodiment/config"
    cfg = compose_bench2dex_recipe(config_dir, config_name)
    model = cfg.rollout.model if only_eval else cfg.actor.model
    from rlinf.config import validate_openpi_rl_cfg
    from rlinf.models.embodiment.openpi.rl_config import Pi0RLConfig

    validate_openpi_rl_cfg(model, None if only_eval else cfg.rollout.model)
    assert model.action_dim == model.openpi.model_action_dim == action_dim
    assert model.num_action_chunks == model.openpi.action_horizon == 20
    assert model.model_path == "/model"
    assert cfg.rollout.rollout_backend == "huggingface"
    for split in ("eval",) if only_eval else ("train", "eval"):
        env = cfg.env[split]
        assert env.init_params.task == task
        assert env.init_params.embodiment == embodiment
        assert env.auto_reset is False
        assert env.max_episode_steps == budget
        assert env.max_steps_per_rollout_epoch == slots
        assert env.init_params.success_reward_coef == 1
    if only_eval:
        assert "noise_rng" not in model.openpi
        assert cfg.env.eval.skip_intermediate_renders is False
        return
    is_async = "_async_" in config_name
    is_grpo = "_grpo_" in config_name
    from rlinf.utils.runner_utils import check_progress

    assert "independent_eval_and_save_intervals" not in cfg.runner
    assert "wait_for_offload_before_training" not in cfg.env.train
    assert "log_rollout_moments" not in cfg.env.train
    if is_async:
        assert cfg.runner.val_check_interval == -1
    expected_val_at_save = (
        cfg.runner.val_check_interval > 0
        and cfg.runner.save_interval % cfg.runner.val_check_interval == 0
    )
    for step, expected in (
        (1, (False, False, False)),
        (cfg.runner.save_interval, (expected_val_at_save, True, False)),
    ):
        assert (
            check_progress(
                step=step,
                max_steps=cfg.runner.max_epochs,
                val_check_interval=cfg.runner.val_check_interval,
                save_interval=cfg.runner.save_interval,
                limit_val_batches=1.0,
            )
            == expected
        )
    assert cfg.actor.enable_offload is (not is_async)
    assert cfg.rollout.enable_offload is (not is_async)
    assert cfg.env.train.enable_offload is (not is_async)
    assert cfg.env.eval.enable_offload is (not is_async)
    assert cfg.env.train.skip_intermediate_renders is True
    assert cfg.actor.model.add_value_head is (not is_grpo)
    assert cfg.algorithm.loss_type == (
        "decoupled_actor_critic" if is_async else "actor" if is_grpo else "actor_critic"
    )
    assert "use_dual_clip" not in cfg.algorithm
    assert cfg.algorithm.clip_ratio_c == (3.0 if action_dim == 40 or is_async else None)
    samples = cfg.env.train.total_num_envs * cfg.env.train.rollout_epoch * (slots // 20)
    world_size = 8 if action_dim == 40 else 4
    assert samples % cfg.actor.global_batch_size == 0
    assert cfg.actor.global_batch_size % (world_size * cfg.actor.micro_batch_size) == 0
    assert cfg.cluster.component_placement["actor,env,rollout"] == (
        "0-7" if action_dim == 40 else "0-3"
    )
    if action_dim == 40:
        assert cfg.runner.ckpt_path is cfg.runner.resume_dir is None
        for split in ("train", "eval"):
            params = cfg.env[split].init_params
            assert params.generalization_profile == "none"
            assert params.anchor_dir is params.anchor_hdf5 is None
            assert len(params.episode_manifest) == 1
        assert Pi0RLConfig.from_model_config(model).stochastic_step_bounds(
            model.num_steps
        ) == (0, 5)
    else:
        rl_cfg = Pi0RLConfig.from_model_config(model)
        assert rl_cfg.stochastic_step_range is None


@pytest.mark.parametrize(
    "config_name", ["bench2dex_ppo_openpi_pi05", "bench2dex_async_ppo_openpi_pi05"]
)
def test_bench2dex_e2e_recipes(compose_bench2dex_recipe, config_name):
    from rlinf.utils.runner_utils import check_progress

    cfg = compose_bench2dex_recipe("tests/e2e_tests/embodied", config_name)
    assert cfg.cluster.component_placement["actor,env,rollout"] == "0-1"
    assert cfg.runner.ckpt_path is None
    assert cfg.runner.max_steps == cfg.runner.save_interval == 2
    assert check_progress(
        step=2,
        max_steps=cfg.runner.max_steps,
        val_check_interval=cfg.runner.val_check_interval,
        save_interval=cfg.runner.save_interval,
        limit_val_batches=None,
    ) == (False, True, True)
    env = cfg.env.train
    steps = env.max_steps_per_rollout_epoch // cfg.actor.model.num_action_chunks
    assert (
        env.total_num_envs * env.rollout_epoch * steps
    ) % cfg.actor.global_batch_size == 0
    is_async = "_async_" in config_name
    assert cfg.env.train.enable_offload is (not is_async)
    assert cfg.actor.enable_offload is (not is_async)
    assert cfg.env.eval.enable_offload is (not is_async)
    assert cfg.rollout.enable_offload is (not is_async)


def test_task22_resolves_explicit_warmup_checkpoint(compose_bench2dex_recipe):
    weights = "/warmup10/full_weights.pt"
    cfg = compose_bench2dex_recipe(
        "examples/embodiment/config",
        "bench2dex_task22_ppo_openpi_pi05",
        overrides=[f"runner.ckpt_path={weights}"],
    )
    assert cfg.runner.ckpt_path == weights
    assert cfg.runner.resume_dir is None
    assert cfg.rollout.model.model_path == cfg.actor.model.model_path == "/model"


def test_task22_warmup_steps_match_epochs(compose_bench2dex_recipe):
    cfg = compose_bench2dex_recipe(
        "examples/embodiment/config", "bench2dex_task22_critic_warmup_openpi_pi05"
    )
    env = cfg.env.train
    steps = env.max_steps_per_rollout_epoch // cfg.actor.model.num_action_chunks
    samples = env.total_num_envs * env.rollout_epoch * steps
    batches, remainder = divmod(samples, cfg.actor.global_batch_size)
    assert remainder == 0
    assert cfg.runner.ckpt_path is cfg.runner.resume_dir is None
    assert cfg.runner.max_epochs % cfg.runner.save_interval == 0
    assert (
        batches * cfg.algorithm.update_epoch * cfg.runner.max_epochs
        == cfg.actor.optim.critic_warmup_steps
    )


@pytest.mark.parametrize("inline", [False, True])
def test_bench2dex_seeded_episode_manifest(tmp_path, monkeypatch, inline):
    from rlinf.envs.sim.bench2dex.spec import Bench2DexEpisode, load_episodes

    anchor = tmp_path / "episode_000001.hdf5"
    anchor.touch()
    entries = [{"anchor_hdf5": anchor.name, "seed": 2200001}]
    if inline:
        monkeypatch.chdir(tmp_path)
        manifest = entries
    else:
        manifest = tmp_path / "fixed-scene.json"
        manifest.write_text(json.dumps(entries))
    episodes = load_episodes({"episode_manifest": manifest})
    assert episodes == [Bench2DexEpisode(anchor, 2200001)]


def test_bench2dex_task22_recipe_loads_single_scene(
    compose_bench2dex_recipe, monkeypatch, tmp_path
):
    from omegaconf import OmegaConf

    from rlinf.envs.sim.bench2dex.spec import Bench2DexEpisode, load_episodes

    anchor = tmp_path / "episode_000001.hdf5"
    anchor.touch()
    monkeypatch.setenv("BENCH2DEX_ANCHOR_DIR", str(tmp_path))
    cfg = compose_bench2dex_recipe(
        "examples/embodiment/config", "bench2dex_task22_ppo_openpi_pi05"
    )
    for split in ("train", "eval"):
        episodes = load_episodes(OmegaConf.to_container(cfg.env[split].init_params))
        assert episodes == [Bench2DexEpisode(anchor, 2200001)]


def test_bench2dex_e2e_evaluation_recipe(compose_bench2dex_recipe):
    cfg = compose_bench2dex_recipe(
        "tests/e2e_tests/evaluations", "bench2dex_openpi_pi05_eval"
    )
    assert cfg.runner.only_eval is True
    assert cfg.runner.task_type == "embodied_eval"
    assert cfg.runner.save_interval == -1
    assert cfg.runner.logger.logger_backends is None
    assert cfg.runner.logger.log_path == "../results/bench2dex-eval"
    assert cfg.env.eval.total_num_envs * cfg.env.eval.rollout_epoch == 4
    assert cfg.env.eval.max_episode_steps == 60
    assert cfg.env.eval.max_steps_per_rollout_epoch == 60
    assert cfg.env.eval.init_params.max_control_steps == 60
    assert (
        cfg.env.eval.max_steps_per_rollout_epoch % cfg.rollout.model.num_action_chunks
        == 0
    )
    assert cfg.env.eval.skip_intermediate_renders is False
    assert cfg.env.eval.video_cfg.save_video is False
    assert cfg.env.eval.init_params.task == "22_tool_box_loading"
    assert cfg.rollout.model.openpi.task == "eval"
    assert "noise_rng" not in cfg.rollout.model.openpi
    assert cfg.rollout.rollout_backend == "huggingface"


@pytest.mark.parametrize(
    "override,error",
    [
        ("+rollout.model.openpi.stochastic_step_range=[0,4]", "stochastic_step_range"),
        ("+rollout.model.openpi.noise_level=0.7", "noise_level"),
        ("+rollout.model.openpi.num_steps=8", "num_steps"),
        ("+rollout.model.openpi.task=eval", "task='rl'"),
    ],
)
def test_bench2dex_rejects_conflicting_openpi_rollout_options(
    compose_bench2dex_recipe, override, error
):
    from rlinf.config import validate_embodied_cfg

    cfg = compose_bench2dex_recipe(
        "examples/embodiment/config", "bench2dex_task22_ppo_openpi_pi05", [override]
    )
    with pytest.raises(ValueError, match=error):
        validate_embodied_cfg(cfg)


def test_bench2dex_env_tactile_observation_is_opt_in_and_isolated(monkeypatch):
    from types import SimpleNamespace

    import torch

    from rlinf.data.schema.embodied_types import EnvOutput
    from rlinf.envs.sim.bench2dex.bench2dex_env import Bench2DexEnv

    env = Bench2DexEnv.__new__(Bench2DexEnv)
    env.spec = {
        "main_camera": "main",
        "extra_cameras": (),
        "wrist_cameras": (),
    }
    base_raw = {
        "images": {"main": np.zeros((2, 2, 3), dtype=np.uint8)},
        "state": np.zeros(2, dtype=np.float32),
        "instruction": "pick object",
    }

    obs_disabled = env._wrap_obs(base_raw)
    assert "tactile" not in obs_disabled
    assert "extra_obs" not in obs_disabled

    tactile_raw = {
        **base_raw,
        "tactile": {
            "site_names": ["thumb", "index"],
            "tacmap": np.ones((2, 4, 4), dtype=np.uint8),
            "distance_along_normal_m": np.full((2, 4, 4), 0.005, dtype=np.float32),
            "contact_mask": np.ones((2, 4, 4), dtype=bool),
            "valid": np.array([True, True]),
            "depth_valid": np.array([True, False]),
            "contact_valid": np.array([True, True]),
            "max_distance_m": np.float32(0.015),
            "resolution_step": np.int64(1),
        },
    }
    env._observations = [tactile_raw, tactile_raw]
    batched = env._batch_obs([0, 1])
    assert batched["tactile"]["site_names"] == [
        ["thumb", "index"],
        ["thumb", "index"],
    ]
    assert batched["tactile"]["tacmap"].shape == (2, 2, 4, 4)
    assert batched["tactile"]["contact_mask"].dtype == torch.bool

    # Shared EnvOutput must not forward env-only tactile payloads to RGB policies.
    prepared = EnvOutput(obs=batched).to_dict()["obs"]
    assert "tactile" not in prepared
    assert "extra_obs" not in prepared

    # Verify runtime _pack_observation omits tactile when tactile_rig is None
    # and populates tactile when tactile_rig is enabled.
    from rlinf.envs.sim.bench2dex.runtime import Bench2DexRuntime

    rt = Bench2DexRuntime.__new__(Bench2DexRuntime)
    rt.spec = SimpleNamespace(camera_names=("main",), physics_dt=0.01)
    rt.dof = SimpleNamespace(active_indices=[0, 1])
    rt.task = {"description": "pick object"}
    rt._joint_positions = lambda: np.array([0.1, 0.2], dtype=np.float32)

    fake_robots = ModuleType("robots")
    fake_active = ModuleType("robots.active_dof_utils")
    fake_active.select_active = lambda qpos, dof: qpos[dof.active_indices]
    monkeypatch.setitem(sys.modules, "robots", fake_robots)
    monkeypatch.setitem(sys.modules, "robots.active_dof_utils", fake_active)
    rt.tactile_rig = None
    packed_off = rt._pack_observation({"main": np.zeros((2, 2, 3), dtype=np.uint8)})
    assert "tactile" not in packed_off

    class _FakeTactileRig:
        site_names = ("thumb",)
        image_size = 4
        max_distance = 0.015
        resolution_step = 1

        def capture(self, *, dt: float) -> dict:
            assert dt == 0.01
            return {
                "tacmap": {"thumb": np.full((4, 4), 7, dtype=np.uint8)},
                "distance_along_normal_m": {
                    "thumb": np.full((4, 4), 0.002, dtype=np.float32)
                },
                "contact_mask": {"thumb": np.ones((4, 4), dtype=bool)},
            }

    rt.tactile_rig = _FakeTactileRig()
    packed_on = rt._pack_observation({"main": np.zeros((2, 2, 3), dtype=np.uint8)})
    assert packed_on["tactile"]["site_names"] == ["thumb"]
    assert packed_on["tactile"]["tacmap"].shape == (1, 4, 4)
    assert int(packed_on["tactile"]["tacmap"][0, 0, 0]) == 7
    assert bool(packed_on["tactile"]["valid"][0]) is True


def test_bench2dex_active_joint_targets_validate():
    from rlinf.envs.sim.bench2dex.spec import validate_active_joint_targets

    plain = validate_active_joint_targets(
        np.array([[1.0, 2.0]], dtype=np.float32),
        action_dim=2,
    )
    assert plain.tolist() == [[1.0, 2.0]]

    with pytest.raises(ValueError, match="Expected nonempty"):
        validate_active_joint_targets(
            np.zeros((1, 3), dtype=np.float32),
            action_dim=2,
        )

    with pytest.raises(ValueError, match="must be finite"):
        validate_active_joint_targets(
            np.array([[1.0, np.nan]], dtype=np.float32),
            action_dim=2,
        )


def test_runtime_clear_scene_closes_every_rig_when_one_fails():
    from rlinf.envs.sim.bench2dex.runtime import Bench2DexRuntime

    events = []

    class Rig:
        def __init__(self, name, fail=False):
            self.name, self.fail = name, fail

        def close(self):
            events.append(self.name)
            if self.fail:
                raise RuntimeError(self.name)

    runtime = object.__new__(Bench2DexRuntime)
    runtime.camera_rig = Rig("camera", fail=True)
    runtime.tactile_rig = Rig("tactile")
    runtime.contact_reader = Rig("contact")
    runtime.runtime = None
    with pytest.raises(RuntimeError, match="camera"):
        runtime._clear_scene()
    assert events == ["camera", "tactile", "contact"]
    assert runtime.camera_rig is runtime.tactile_rig is runtime.contact_reader is None
    runtime._clear_scene()
    assert events == ["camera", "tactile", "contact"]


def test_runtime_rejects_zero_start_episode_on_any_shard(monkeypatch):
    import rlinf.envs.sim.bench2dex.runtime as runtime_module

    for name in ("build.generalization", "robots", "utils.seed_policy"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["build.generalization"].resolve_sample_paths = None
    sys.modules["robots"].ROBOT_SPAWNERS = None
    for attr in ("resolve_task_seed_id", "seed_everything", "task_base_seed"):
        setattr(sys.modules["utils.seed_policy"], attr, None)
    with pytest.raises(ValueError, match="one-indexed"):
        runtime_module.Bench2DexRuntime(
            {"start_episode": 0}, SimpleNamespace(), None, [], 0, shard=3, shards=4
        )


def test_bench2dex_manifest_overrides_inherited_anchor_dir(tmp_path):
    from rlinf.envs.sim.bench2dex.spec import Bench2DexEpisode, load_episodes

    anchor = tmp_path / "episode_000001.hdf5"
    anchor.touch()
    episodes = load_episodes(
        {
            "anchor_dir": str(tmp_path / "missing"),
            "episode_manifest": [{"anchor_hdf5": str(anchor), "seed": None}],
        }
    )
    assert episodes == [Bench2DexEpisode(anchor, None)]


def test_launch_bench2dex_app_sets_eula_defaults_and_dataset_root(
    monkeypatch, tmp_path
):
    import os
    import sys
    from types import ModuleType, SimpleNamespace

    from rlinf.envs.sim.bench2dex.runtime import launch_bench2dex_app

    captured = {}

    class FakeApp:
        def __init__(self, args):
            self.app = SimpleNamespace()
            captured["args"] = args
            captured["ACCEPT_EULA"] = os.environ.get("ACCEPT_EULA")
            captured["OMNI_KIT_ACCEPT_EULA"] = os.environ.get("OMNI_KIT_ACCEPT_EULA")
            captured["DEX2BENCH_DATASET_ROOT"] = os.environ.get(
                "DEX2BENCH_DATASET_ROOT"
            )
            captured["DISPLAY"] = os.environ.get("DISPLAY")

    isaaclab_mod = ModuleType("isaaclab")
    isaaclab_app_mod = ModuleType("isaaclab.app")
    isaaclab_app_mod.AppLauncher = FakeApp
    utils_mod = ModuleType("utils")
    utils_render_mod = ModuleType("utils.isaac_rendering")
    utils_render_mod.configure_headless_camera_parity_experience = (
        lambda *args, **kwargs: None
    )
    isaacsim_root = tmp_path / "isaacsim"
    (isaacsim_root / "kit").mkdir(parents=True)

    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("DISPLAY", ":99")
    for env_key in ("ACCEPT_EULA", "OMNI_KIT_ACCEPT_EULA", "DEX2BENCH_DATASET_ROOT"):
        monkeypatch.setenv(env_key, "")
        monkeypatch.delenv(env_key)
    monkeypatch.setitem(sys.modules, "isaaclab", isaaclab_mod)
    monkeypatch.setitem(sys.modules, "isaaclab.app", isaaclab_app_mod)
    monkeypatch.setitem(sys.modules, "utils", utils_mod)
    monkeypatch.setitem(sys.modules, "utils.isaac_rendering", utils_render_mod)
    monkeypatch.setattr(
        "rlinf.envs.sim.bench2dex.runtime.importlib.util.find_spec",
        lambda name: SimpleNamespace(submodule_search_locations=[str(isaacsim_root)]),
    )
    from rlinf.envs.sim.bench2dex.runtime import _remove_kit_root

    cwd = os.getcwd()
    kit_root = None
    try:
        spec = SimpleNamespace(source_path=tmp_path, assets_path=tmp_path / "assets")
        _, out_kit_root = launch_bench2dex_app(
            {"output_dir": str(tmp_path / "out")}, spec, shard=0
        )
        assert out_kit_root is None
        _, kit_root = launch_bench2dex_app({}, spec, shard=0)
        assert kit_root.is_dir()
    finally:
        _remove_kit_root(kit_root)
        os.chdir(cwd)
    assert kit_root is not None and not kit_root.exists()

    assert captured["DISPLAY"] is None
    assert captured["ACCEPT_EULA"] == "Y"
    assert captured["OMNI_KIT_ACCEPT_EULA"] == "YES"
    assert captured["DEX2BENCH_DATASET_ROOT"] == str(
        tmp_path / "assets" / "dex2bench_dataset"
    )


def test_bench2dex_validation_skips_unused_eval_when_eval_disabled(
    compose_bench2dex_recipe, monkeypatch
):
    from types import SimpleNamespace

    import rlinf.config as rlinf_config
    from rlinf.envs.sim.bench2dex.spec import Bench2DexSpec

    class _ThreeGpuPlacement:
        def __init__(self, _cfg, _cluster):
            pass

        def get_world_size(self, _name: str) -> int:
            return 3

    monkeypatch.setattr(rlinf_config, "Cluster", lambda: None)
    monkeypatch.setattr(rlinf_config, "HybridComponentPlacement", _ThreeGpuPlacement)
    monkeypatch.setattr(
        Bench2DexSpec,
        "from_config",
        classmethod(
            lambda cls, _cfg, **_kwargs: SimpleNamespace(
                robot_key="multi_panda_with_allegro",
                action_dim=32,
                max_control_steps=int(_kwargs["fallback_control_steps"]),
                extra_cameras=("cam_stereo_right",),
                wrist_cameras=("cam_wrist_left", "cam_wrist_right"),
            )
        ),
    )

    cfg = compose_bench2dex_recipe(
        "examples/embodiment/config", "bench2dex_task64_ppo_openpi_pi05"
    )
    cfg.runner.val_check_interval = -1
    cfg.cluster.component_placement = {"actor,env,rollout": "0-2"}
    cfg.env.train.total_num_envs = 12
    cfg.actor.global_batch_size = 102
    # Unused env.eval.total_num_envs (16) is not divisible by 3 workers,
    # which must be ignored when validation is disabled.
    assert cfg.env.eval.total_num_envs == 16
    rlinf_config.validate_embodied_cfg(cfg)

    cfg.runner.val_check_interval = 1
    with pytest.raises(ValueError, match="divisible by env worker count 3, got 16"):
        rlinf_config.validate_embodied_cfg(cfg)


def test_openpi_install_env_ios_forwards_runtime_config_for_bench2dex(
    monkeypatch, tmp_path
):
    from omegaconf import OmegaConf

    from rlinf.models.embodiment.openpi import _install_env_ios
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
    from rlinf.models.embodiment.openpi.transforms import pipeline

    stats_path = tmp_path / "norm_stats.json"
    stats_path.write_text("{}")

    captured = {}
    registered = {}

    def fake_build_openpi_transforms(
        model_path,
        config_name,
        data_kwargs=None,
        model_overrides=None,
        *,
        runtime_model_config=None,
        action_env_dim=None,
        use_model_path_assets=True,
    ):
        captured.update(
            model_path=model_path,
            config_name=config_name,
            data_kwargs=data_kwargs,
            model_overrides=model_overrides,
            runtime_model_config=runtime_model_config,
            action_env_dim=action_env_dim,
            use_model_path_assets=use_model_path_assets,
        )
        return (["in_t"], ["out_t"])

    monkeypatch.setattr(
        pipeline, "build_openpi_transforms", fake_build_openpi_transforms
    )

    class DummyModel:
        pi05 = True
        action_dim = 32
        action_horizon = 20
        _config = Pi0Config(
            pi05=True,
            action_dim=32,
            action_horizon=20,
            max_token_len=200,
            paligemma_variant="gemma_2b",
            action_expert_variant="gemma_300m",
        )

        def register_env_io(
            self,
            env_name,
            *,
            config_name,
            action_env_dim,
            transforms,
            output_transforms,
        ):
            registered[env_name] = (
                config_name,
                action_env_dim,
                list(transforms),
                list(output_transforms),
            )

    model = DummyModel()
    cfg = OmegaConf.create(
        {
            "model_path": str(tmp_path),
            "openpi": {"task": "rl", "model_action_dim": 32},
            "envs": {
                "task_a": {
                    "config_name": "pi05_bench2dex",
                    "action_dim": 23,
                    "norm_stats_path": str(stats_path),
                }
            },
        }
    )
    _install_env_ios(model, cfg)
    assert captured["config_name"] == "pi05_bench2dex"
    assert captured["runtime_model_config"] is model._config
    assert captured["action_env_dim"] == 23
    assert captured["use_model_path_assets"] is False
    assert captured["data_kwargs"] == {"norm_stats_path": str(stats_path)}
    assert registered["task_a"] == ("pi05_bench2dex", 23, ["in_t"], ["out_t"])


def test_launch_bench2dex_app_resolves_relative_output_dir_before_chdir(
    monkeypatch, tmp_path
):
    import os
    from types import ModuleType, SimpleNamespace

    from rlinf.envs.sim.bench2dex.runtime import launch_bench2dex_app

    caller_dir = tmp_path / "caller"
    source_dir = tmp_path / "bench2dex_src"
    isaacsim_root = tmp_path / "isaacsim"
    caller_dir.mkdir()
    source_dir.mkdir()
    (isaacsim_root / "kit").mkdir(parents=True)

    captured = {}

    class FakeApp:
        def __init__(self, args):
            self.app = SimpleNamespace()
            captured["kit_args"] = args.kit_args
            captured["cwd_at_launch"] = Path.cwd()

    isaaclab_mod = ModuleType("isaaclab")
    isaaclab_app_mod = ModuleType("isaaclab.app")
    isaaclab_app_mod.AppLauncher = FakeApp
    utils_mod = ModuleType("utils")
    utils_render_mod = ModuleType("utils.isaac_rendering")
    utils_render_mod.configure_headless_camera_parity_experience = (
        lambda *args, **kwargs: None
    )
    monkeypatch.setattr(sys, "path", list(sys.path))
    for env_key in (
        "DISPLAY",
        "ACCEPT_EULA",
        "OMNI_KIT_ACCEPT_EULA",
        "DEX2BENCH_DATASET_ROOT",
    ):
        monkeypatch.setenv(env_key, "")
        monkeypatch.delenv(env_key)
    monkeypatch.setitem(sys.modules, "isaaclab", isaaclab_mod)
    monkeypatch.setitem(sys.modules, "isaaclab.app", isaaclab_app_mod)
    monkeypatch.setitem(sys.modules, "utils", utils_mod)
    monkeypatch.setitem(sys.modules, "utils.isaac_rendering", utils_render_mod)
    monkeypatch.setattr(
        "rlinf.envs.sim.bench2dex.runtime.importlib.util.find_spec",
        lambda name: SimpleNamespace(submodule_search_locations=[str(isaacsim_root)]),
    )
    monkeypatch.chdir(caller_dir)
    cwd = os.getcwd()
    try:
        spec = SimpleNamespace(source_path=source_dir, assets_path=tmp_path / "assets")
        _, kit_root = launch_bench2dex_app(
            {"output_dir": "relative_out"}, spec, shard=2
        )
        assert kit_root is None
    finally:
        os.chdir(cwd)

    expected_kit = (caller_dir / "relative_out" / "kit" / "2").resolve()
    assert expected_kit.is_dir()
    assert not (source_dir / "relative_out").exists()
    assert captured["kit_args"] == f"--portable-root {expected_kit}"
    assert captured["cwd_at_launch"] == source_dir.resolve()


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("fixed_ids", [False, True])
def test_eval_rounds_reset_episode_sequence_across_checkpoints(
    cpu_env_factory, lazy, fixed_ids
):
    import torch

    env = cpu_env_factory(fixed_ids=fixed_ids, lazy=lazy, is_eval=True, rollout_epoch=2)
    try:
        round0 = []
        for _ in range(2):
            _, info = env.reset()
            round0.append((info["episode_index"], info["seed"]))
            env.chunk_step(torch.zeros((2, 1, 1)))
            env.update_reset_state_ids()
        if lazy:
            env.offload()

        round1 = []
        for _ in range(2):
            _, info = env.reset()
            round1.append((info["episode_index"], info["seed"]))
            env.chunk_step(torch.zeros((2, 1, 1)))
            env.update_reset_state_ids()

        expected = (
            [([1, 1], [123, 123]), ([2, 2], [124, 124])]
            if fixed_ids
            else [([1, 2], [123, 124]), ([3, 4], [125, 126])]
        )
        assert round0 == expected
        assert round1 == expected
    finally:
        env.close()


def test_bench2dex_vector_env_reset_slices_seed_list_with_reset_state_ids():
    from rlinf.envs.sim.bench2dex.venv import Bench2DexVectorEnv

    sent = []

    class _FakeWorker:
        def __init__(self, idx):
            self.idx = idx
            self.is_closed = False

        def send(self, action, **kwargs):
            sent.append((self.idx, action, kwargs))

        def recv(self):
            return ({"obs": self.idx}, {"idx": self.idx})

    venv = object.__new__(Bench2DexVectorEnv)
    venv.is_closed = False
    venv.is_async = False
    venv.env_num = 2
    venv.waiting_id = []
    venv.ready_id = [0, 1]
    venv.workers = [_FakeWorker(0), _FakeWorker(1)]

    obs, infos = venv.reset(id=[0, 1], reset_state_ids=[10, 20], seed=[100, 200])
    assert len(obs) == 2
    assert infos == [{"idx": 0}, {"idx": 1}]
    assert sent == [
        (0, None, {"reset_state_id": 10, "seed": 100}),
        (1, None, {"reset_state_id": 20, "seed": 200}),
    ]
    with pytest.raises(ValueError, match="Expected 2 reset seeds"):
        venv.reset(id=[0, 1], reset_state_ids=[10, 20], seed=[100])
    with pytest.raises(ValueError, match="environment IDs"):
        venv.reset(id=[2], reset_state_ids=[10])
    with pytest.raises(ValueError, match="environment IDs"):
        venv.reset(id=[True], reset_state_ids=[10])
    with pytest.raises(ValueError, match="environment IDs"):
        venv.chunk_step([np.zeros((1, 1))], env_ids=[2])


def test_validate_bench2dex_env_cfg_uses_per_env_model_profile(bench2dex_params):
    from omegaconf import OmegaConf

    from rlinf.envs.sim.bench2dex.spec import validate_bench2dex_env_cfg

    params = dict(
        bench2dex_params,
        cameras={
            "main": "cam_stereo_left",
            "extra": ["cam_stereo_right"],
            "wrist": ["cam_wrist_left", "cam_wrist_right"],
        },
    )
    cfg = OmegaConf.create(
        {
            "runner": {},
            "rollout": {"pipeline_stage_num": 1},
            "algorithm": {
                "group_size": 4,
                "adv_type": "gae",
                "loss_type": "actor_critic",
                "reward_type": "chunk_level",
                "logprob_type": "chunk_level",
            },
            "env": {
                "train": {
                    "envs": {
                        "bench_a": {
                            "env_type": "bench2dex",
                            "total_num_envs": 2,
                            "group_size": 1,
                            "auto_reset": False,
                            "max_episode_steps": 2,
                            "max_steps_per_rollout_epoch": 2,
                            "init_params": params,
                        }
                    }
                }
            },
        }
    )
    model = OmegaConf.create(
        {
            "action_dim": 7,
            "num_action_chunks": 2,
            "model_type": "openpi",
            "openpi": {
                "config_name": "pi05_libero",
                "model_action_dim": 32,
                "action_horizon": 10,
                "image_keys": [
                    "base_0_rgb",
                    "base_1_rgb",
                    "left_wrist_0_rgb",
                    "right_wrist_0_rgb",
                ],
            },
            "envs": {
                "bench_a": {
                    "config_name": "pi05_bench2dex",
                    "action_dim": 1,
                }
            },
        }
    )
    env_cfg = cfg.env.train.envs.bench_a
    validate_bench2dex_env_cfg(
        cfg, env_cfg, model, 1, "train", actor_world_size=1, env_name="bench_a"
    )
    model.envs.bench_a.action_dim = 5
    with pytest.raises(ValueError, match="model declares 5"):
        validate_bench2dex_env_cfg(
            cfg, env_cfg, model, 1, "train", actor_world_size=1, env_name="bench_a"
        )
    model.envs.bench_a.action_dim = 1
    model.envs.bench_a.config_name = "pi05_libero"
    with pytest.raises(ValueError, match="config_name=pi05_bench2dex"):
        validate_bench2dex_env_cfg(
            cfg, env_cfg, model, 1, "train", actor_world_size=1, env_name="bench_a"
        )


def test_inv_cov_channel_does_not_require_anchor_dir(
    compose_bench2dex_recipe, monkeypatch, tmp_path
):
    from evaluations.bench2dex import run_all_channels

    command = channel_command(
        Path("/repo"),
        "example",
        "inv_cov",
        2,
        1,
        Path("/output"),
        None,
        123,
        456,
        "unseen",
        [],
        num_envs=1,
        num_gpus=1,
    )
    assert "env.eval.init_params.anchor_dir=null" in command
    cfg = compose_bench2dex_recipe(
        "evaluations/bench2dex",
        "bench2dex_task64_openpi_pi05_eval",
        overrides=command[4:],
    )
    assert cfg.env.eval.init_params.anchor_dir is None

    with pytest.raises(ValueError, match="requires an official replay anchor_dir"):
        channel_command(
            Path("/repo"),
            "example",
            "none",
            2,
            1,
            Path("/output"),
            None,
            123,
            456,
            "unseen",
            [],
        )

    called = {}

    def fake_evaluate_channel(repo, args, channel, output, env, overrides, source):
        called["channel"] = channel
        called["anchor_dir"] = args.anchor_dir
        return (
            "ok",
            {
                "metadata": {"n_episodes": 2, "successes": 1},
                "core_metrics": {"completion": {"success_rate": 0.5}},
            },
        )

    monkeypatch.delenv("BENCH2DEX_ANCHOR_DIR", raising=False)
    monkeypatch.setenv("BENCH2DEX_PATH", str(tmp_path))
    monkeypatch.setattr(run_all_channels, "evaluate_channel", fake_evaluate_channel)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_all_channels",
            "bench2dex_task64_openpi_pi05_eval",
            "--channels",
            "inv_cov",
            "--num-episodes",
            "2",
            "--output-root",
            str(tmp_path / "out"),
        ],
    )
    run_all_channels.main()
    assert called == {"channel": "inv_cov", "anchor_dir": None}


def test_bench2dex_summarize_channel_and_keep_going_resilience(tmp_path, monkeypatch):
    import csv

    from evaluations.bench2dex import run_all_channels

    monkeypatch.setattr(sys, "path", list(sys.path))
    benchmark_mod = ModuleType("benchmark")
    results_mod = ModuleType("benchmark.results")

    records_by_dir = {}

    def fake_load_episode_results(path):
        return list(records_by_dir[path])

    def fake_write_results(output, policy_name, results):
        output.mkdir(parents=True, exist_ok=True)
        summary = {
            "metadata": {
                "policy_name": policy_name,
                "n_episodes": len(results),
                "successes": sum(int(r.success) for r in results),
            },
            "core_metrics": {
                "completion": {
                    "success_rate": (
                        sum(int(r.success) for r in results) / len(results)
                        if results
                        else 0.0
                    )
                }
            },
        }
        (output / "summary.json").write_text(json.dumps(summary))

    results_mod.load_episode_results = fake_load_episode_results
    results_mod.write_results = fake_write_results
    monkeypatch.setitem(sys.modules, "benchmark", benchmark_mod)
    monkeypatch.setitem(sys.modules, "benchmark.results", results_mod)

    dir_a = tmp_path / "shard_a"
    dir_b = tmp_path / "shard_b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "summary.json").write_text(
        json.dumps({"metadata": {"policy_name": "pi05:none"}})
    )
    records_by_dir[dir_a] = [
        SimpleNamespace(scene="task64", episode_index=2, success=True)
    ]
    records_by_dir[dir_b] = [
        SimpleNamespace(scene="task64", episode_index=1, success=False)
    ]
    summary = run_all_channels.summarize_channel(
        tmp_path, [dir_a, dir_b], tmp_path / "merged", expected_episodes=2
    )
    assert summary["metadata"] == {
        "policy_name": "pi05:none",
        "n_episodes": 2,
        "successes": 1,
    }

    with pytest.raises(ValueError, match="Expected episodes 1..3"):
        run_all_channels.summarize_channel(
            tmp_path, [dir_a, dir_b], tmp_path / "merged_bad", expected_episodes=3
        )

    records_by_dir[dir_b] = [
        SimpleNamespace(scene="task64", episode_index=2, success=False)
    ]
    with pytest.raises(ValueError, match="unique scene/episode indices"):
        run_all_channels.summarize_channel(
            tmp_path, [dir_a, dir_b], tmp_path / "merged_dup"
        )

    # evaluate_channel catches KeyError / OSError from summarize_channel cleanly.
    args = SimpleNamespace(
        config_name="example",
        num_episodes=2,
        num_envs=2,
        gpu_ids=["0"],
        episodes_per_process=0,
        anchor_dir=tmp_path,
        seed=1,
        inv_cov_seed=2,
        generalization_split="unseen",
    )

    def fake_run(command, *, env, check):
        channel_out = tmp_path / "eval_err" / "none"
        channel_out.mkdir(parents=True, exist_ok=True)
        (channel_out / "summary.json").write_text("{}")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    for exc_type in (KeyError, OSError):
        monkeypatch.setattr(
            run_all_channels,
            "summarize_channel",
            lambda *a, _exc=exc_type, **kw: (_ for _ in ()).throw(_exc("boom")),
        )
        status, got_summary = evaluate_channel(
            Path("/repo"), args, "none", tmp_path / "eval_err", {}, [], tmp_path
        )
        assert (status, got_summary) == ("failed", None)

    # Empty BENCH2DEX_ANCHOR_DIR must not resolve to CWD, and --keep-going writes "-".
    monkeypatch.setenv("BENCH2DEX_ANCHOR_DIR", "")
    monkeypatch.setenv("BENCH2DEX_PATH", str(tmp_path))
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_all_channels", "bench2dex_task64_openpi_pi05_eval", "--channels", "none"],
    )
    with pytest.raises(SystemExit) as exc_info:
        run_all_channels.main()
    assert exc_info.value.code == 2

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_all_channels",
            "bench2dex_task64_openpi_pi05_eval",
            "--anchor-dir",
            "",
            "--channels",
            "inv_cov",
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        run_all_channels.main()
    assert exc_info.value.code == 2

    seen_channels = []

    def mixed_eval(repo, args, channel, output, env, overrides, source):
        seen_channels.append(channel)
        if channel == "none":
            return "failed", None
        return (
            "ok",
            {
                "metadata": {"n_episodes": 2, "successes": 2},
                "core_metrics": {"completion": {"success_rate": 1.0}},
            },
        )

    out_root = tmp_path / "keep_going_out"
    monkeypatch.setattr(run_all_channels, "evaluate_channel", mixed_eval)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_all_channels",
            "bench2dex_task64_openpi_pi05_eval",
            "--anchor-dir",
            str(tmp_path),
            "--channels",
            "none,inv_cov",
            "--num-episodes",
            "2",
            "--output-root",
            str(out_root),
            "--keep-going",
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        run_all_channels.main()
    assert exc_info.value.code == 1
    assert seen_channels == ["none", "inv_cov"]
    with (out_root / "success_rates.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert rows[0]["channel"] == "none"
    assert rows[0]["status"] == "failed"
    assert rows[0]["episodes"] == "-"
    assert rows[0]["successes"] == "-"
    assert rows[0]["success_rate"] == "-"
    assert rows[1]["channel"] == "inv_cov"
    assert rows[1]["episodes"] == "2"
    assert rows[1]["successes"] == "2"


def test_bench2dex_apply_asset_split_and_results_writer(tmp_path, monkeypatch):
    from rlinf.envs.sim.bench2dex.evaluation import Bench2DexResults, apply_asset_split

    raw = configure_profile({}, "inv_cov")
    for split in ("seen", "unseen", "all"):
        updated = apply_asset_split(raw, split)
        assert updated["asset_split"] == split
        assert updated["appearance"]["background"]["asset_split"] == split
        assert updated["appearance"]["table_surface"]["asset_split"] == split
        assert updated["clutter"]["tabletop"]["asset_split"] == split
    with pytest.raises(ValueError, match="asset split"):
        apply_asset_split(raw, "invalid")

    @dataclass
    class _FakeEpisodeResult:
        scene: str
        episode_index: int
        seed: int
        episode_seed: int
        base_seed: int
        seed_policy: str
        scene_generalization_sample: dict
        success: bool
        steps: int
        robot_key: str
        task_family: str
        perturbation_axis: str
        policy_query_count: int
        policy_queries_to_stable_success: int | None
        early_stop: bool
        max_episode_steps: int
        dwell_time_s: float

    appended = []
    monkeypatch.setattr(sys, "path", list(sys.path))
    benchmark_mod = ModuleType("benchmark")
    metrics_mod = ModuleType("benchmark.metrics")
    metrics_mod.EpisodeResult = _FakeEpisodeResult
    results_mod = ModuleType("benchmark.results")
    results_mod.initialize_incremental_results = lambda out: out.mkdir(
        parents=True, exist_ok=True
    )
    results_mod.append_episode_result = lambda out, policy, res, all_res: (
        appended.append((policy, res, len(all_res)))
    )
    monkeypatch.setitem(sys.modules, "benchmark", benchmark_mod)
    monkeypatch.setitem(sys.modules, "benchmark.metrics", metrics_mod)
    monkeypatch.setitem(sys.modules, "benchmark.results", results_mod)

    writer = Bench2DexResults(tmp_path, tmp_path / "res", "pi05:inv_cov")
    base_info = {
        "scene": "scenes/task.yaml",
        "episode_index": 1,
        "seed": 42,
        "base_seed": 100,
        "seed_policy": "eval",
        "scene_generalization_sample": {},
        "physics_steps": 60,
        "robot_key": "xhand",
        "task_family": "pick",
        "generalization_profile": "inv_cov",
        "max_control_steps": 20,
        "control_decimation": 3,
        "dwell_time_s": 0.5,
        "metrics": {"stable_success": True, "at_end_success_budget": False},
    }
    writer.append(
        dict(base_info, early_stop=True), policy_queries=4, query_at_success=2
    )
    writer.append(
        dict(base_info, early_stop=False, generalization_profile="cov_only"),
        policy_queries=6,
        query_at_success=None,
    )
    assert appended[0][1].success is True
    assert appended[0][1].perturbation_axis == "inv+cov"
    assert appended[0][1].policy_queries_to_stable_success == 2
    assert appended[1][1].success is False
    assert appended[1][1].perturbation_axis == "cov"
    assert appended[1][2] == 2


def test_bench2dex_spec_anchor_pool_and_null_guards(tmp_path, bench2dex_params):
    from omegaconf import OmegaConf

    from rlinf.envs.sim.bench2dex.spec import (
        Bench2DexEpisode,
        Bench2DexSpec,
        _anchor_pool,
        load_episodes,
        validate_bench2dex_env_cfg,
    )

    pool_dir = tmp_path / "anchors"
    pool_dir.mkdir()
    for name in (
        "episode_0.hdf5",
        "episode_24.hdf5",
        "episode_25.hdf5",
        "episode_25_1.hdf5",
        "ignore.hdf5",
    ):
        (pool_dir / name).write_bytes(b"")
    episodes = _anchor_pool(str(pool_dir))
    assert [ep.anchor_hdf5.name for ep in episodes] == [
        "episode_0.hdf5",
        "episode_24.hdf5",
        "episode_25_1.hdf5",
    ]

    fallback_dir = tmp_path / "anchors_fallback"
    fallback_dir.mkdir()
    (fallback_dir / "episode_30.hdf5").write_bytes(b"")
    assert [ep.anchor_hdf5.name for ep in _anchor_pool(str(fallback_dir))] == [
        "episode_30.hdf5"
    ]
    empty_dir = tmp_path / "empty_anchors"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="no episode files"):
        _anchor_pool(str(empty_dir))

    assert load_episodes({"generalization_profile": "inv_cov"}) == [
        Bench2DexEpisode(None)
    ]
    with pytest.raises(ValueError, match="nonempty JSON list"):
        load_episodes({"anchor_dir": str(pool_dir), "episode_manifest": []})
    for bad_seed in (-1, 2**32):
        with pytest.raises(ValueError, match="seed in"):
            load_episodes(
                {
                    "episode_manifest": [
                        {
                            "anchor_hdf5": str(pool_dir / "episode_0.hdf5"),
                            "seed": bad_seed,
                        }
                    ]
                }
            )

    null_cam_params = dict(
        bench2dex_params,
        cameras={"main": "main", "extra": None, "wrist": None},
    )
    spec = Bench2DexSpec.from_config(null_cam_params)
    assert spec.extra_cameras == ()
    assert spec.wrist_cameras == ()

    # Null reward, null per-env model overrides, start_episode validation, and eval auto_reset.
    openpi_params = dict(
        bench2dex_params,
        cameras={
            "main": "cam_stereo_left",
            "extra": ["cam_stereo_right"],
            "wrist": ["cam_wrist_left", "cam_wrist_right"],
        },
    )
    cfg = OmegaConf.create(
        {
            "runner": {},
            "rollout": {"pipeline_stage_num": 1},
            "reward": None,
            "algorithm": {
                "group_size": 1,
                "adv_type": "gae",
                "loss_type": "actor_critic",
                "reward_type": "chunk_level",
                "logprob_type": "chunk_level",
            },
            "env": {
                "eval": {
                    "env_type": "bench2dex",
                    "total_num_envs": 1,
                    "auto_reset": False,
                    "skip_intermediate_renders": True,
                    "max_episode_steps": 2,
                    "max_steps_per_rollout_epoch": 2,
                    "init_params": openpi_params,
                }
            },
        }
    )
    model = OmegaConf.create(
        {
            "action_dim": 1,
            "num_action_chunks": 1,
            "model_type": "openpi",
            "openpi": {
                "config_name": "pi05_bench2dex",
                "model_action_dim": 32,
                "action_horizon": 10,
                "image_keys": [
                    "base_0_rgb",
                    "base_1_rgb",
                    "left_wrist_0_rgb",
                    "right_wrist_0_rgb",
                ],
            },
            "envs": {"bench_a": {"action_dim": None, "config_name": None}},
        }
    )
    validate_bench2dex_env_cfg(
        cfg, cfg.env.eval, model, 1, "eval", actor_world_size=None, env_name="bench_a"
    )
    cfg.env.eval.auto_reset = True
    with pytest.raises(ValueError, match="evaluation requires auto_reset=false"):
        validate_bench2dex_env_cfg(
            cfg, cfg.env.eval, model, 1, "eval", actor_world_size=None
        )
    cfg.env.eval.auto_reset = False
    cfg.env.eval.init_params.start_episode = 0
    with pytest.raises(ValueError, match="start_episode"):
        validate_bench2dex_env_cfg(
            cfg, cfg.env.eval, model, 1, "eval", actor_world_size=None
        )
    cfg.env.eval.init_params.start_episode = 1
    model.openpi.image_keys = None
    with pytest.raises(ValueError, match="image_keys"):
        validate_bench2dex_env_cfg(
            cfg, cfg.env.eval, model, 1, "eval", actor_world_size=None
        )


def test_validate_online_lerobot_env_cfg_for_bench2dex():
    from omegaconf import OmegaConf

    from rlinf.config import validate_online_lerobot_env_cfg

    base = {
        "runner": {"only_eval": False},
        "algorithm": {"dagger": {"online_lerobot": {"enabled": True}}},
        "env": {"train": {"env_type": "bench2dex"}},
    }
    validate_online_lerobot_env_cfg(OmegaConf.create(base))
    cfg_false = OmegaConf.create(base)
    cfg_false.env.train.skip_intermediate_renders = False
    validate_online_lerobot_env_cfg(cfg_false)

    cfg_true = OmegaConf.create(base)
    cfg_true.env.train.skip_intermediate_renders = True
    with pytest.raises(AssertionError, match="skip_intermediate_renders=False"):
        validate_online_lerobot_env_cfg(cfg_true)


def test_runtime_tactile_null_sites_seed_policy_and_launch_cleanup(
    monkeypatch, tmp_path
):
    import os
    import tempfile

    from rlinf.envs.sim.bench2dex.runtime import Bench2DexRuntime, launch_bench2dex_app
    from rlinf.envs.sim.bench2dex.spec import Bench2DexEpisode

    # 1. Tactile capture with None/missing sites substitutes zeros and marks valid=False.
    rt = object.__new__(Bench2DexRuntime)
    rt.spec = SimpleNamespace(camera_names=("main",), physics_dt=0.01)
    rt.dof = SimpleNamespace(active_indices=[0, 1])
    rt.task = {"description": "pick object"}
    rt._joint_positions = lambda: np.array([0.1, 0.2], dtype=np.float32)

    fake_robots = ModuleType("robots")
    fake_active = ModuleType("robots.active_dof_utils")
    fake_active.select_active = lambda qpos, dof: qpos[dof.active_indices]
    monkeypatch.setitem(sys.modules, "robots", fake_robots)
    monkeypatch.setitem(sys.modules, "robots.active_dof_utils", fake_active)

    class _PartialTactileRig:
        site_names = ("thumb", "index")
        image_size = 4
        max_distance = 0.015
        resolution_step = 1

        def capture(self, *, dt: float) -> dict:
            return {
                "tacmap": {"thumb": None, "index": np.full((4, 4), 5, dtype=np.uint8)},
                "distance_along_normal_m": {"thumb": None},
                "contact_mask": {"index": np.ones((4, 4), dtype=bool)},
            }

    rt.tactile_rig = _PartialTactileRig()
    packed = rt._pack_observation({"main": np.zeros((2, 2, 3), dtype=np.uint8)})
    assert packed["tactile"]["valid"].tolist() == [False, True]
    assert packed["tactile"]["depth_valid"].tolist() == [False, False]
    assert packed["tactile"]["contact_valid"].tolist() == [False, True]
    assert int(packed["tactile"]["tacmap"][0].sum()) == 0
    assert int(packed["tactile"]["tacmap"][1, 0, 0]) == 5

    # 2. Explicit reset seed updates seed_policy to "explicit reset seed".
    build_mod = ModuleType("build")
    build_mod.scene_generalization_sample_to_dict = lambda sample: dict(sample)
    utils_mod = ModuleType("utils")
    seed_mod = ModuleType("utils.seed_policy")
    seed_mod.episode_seed_context = lambda **kwargs: SimpleNamespace(
        task_base_seed=10, episode_seed=20, seed_policy="derived"
    )
    seed_mod.resolve_task_seed_id = lambda path, override=None: "task"
    seed_mod.seed_everything = lambda seed: None
    monkeypatch.setitem(sys.modules, "build", build_mod)
    monkeypatch.setitem(sys.modules, "utils", utils_mod)
    monkeypatch.setitem(sys.modules, "utils.seed_policy", seed_mod)

    rt.episodes = [Bench2DexEpisode(None, seed=99)]
    rt.episode_index = 0
    rt.episode_stride = 1
    rt.namespace_base_seed = 0
    rt.profile = "inv_cov"
    rt.config = {}
    rt.spec = SimpleNamespace(task_path=tmp_path / "task.yaml")
    rt.generalization_cfg = SimpleNamespace(asset_split="unseen")
    rt._sample_scene = lambda ep: {}
    rt._prepare_episode_scene(seed=777)
    assert rt.episode_seed == 777
    assert rt.seed_policy == "explicit reset seed"

    # 3. runtime.reset rejects invalid env_ids (list/bool) and bool reset_state_id.
    for mod_name in (
        "collector",
        "collector.cameras",
        "collector.state_reader",
        "utils.episode_runtime",
        "utils.runtime_helpers",
    ):
        mod = ModuleType(mod_name)
        for attr in (
            "build_scene",
            "load_collect_config",
            "CameraRig",
            "read_joint_state",
            "initialize_scene_runtime_state",
            "move_controlled_articulations_home",
            "classify_interactive_objects",
        ):
            setattr(mod, attr, lambda *a, **kw: None)
        monkeypatch.setitem(sys.modules, mod_name, mod)
    build_mod.build_scene = lambda *a, **kw: None
    with pytest.raises(ValueError, match="only environment 0"):
        rt.reset(env_ids=[1])
    with pytest.raises(ValueError, match="only environment 0"):
        rt.reset(env_ids=[False])
    with pytest.raises(ValueError, match="reset_state_id"):
        rt.reset(reset_state_id=False)

    # 4. launch_bench2dex_app cleans up temp_kit_root if isaacsim spec is missing.
    created_kit = tmp_path / "temp_kit_leak_check"

    def fake_mkdtemp(prefix=""):
        created_kit.mkdir()
        return str(created_kit)

    isaaclab_mod = ModuleType("isaaclab")
    isaaclab_app_mod = ModuleType("isaaclab.app")
    isaaclab_app_mod.AppLauncher = object
    utils_mod = ModuleType("utils")
    utils_render_mod = ModuleType("utils.isaac_rendering")
    utils_render_mod.configure_headless_camera_parity_experience = lambda *a, **kw: None
    monkeypatch.setattr(sys, "path", list(sys.path))
    for env_key in (
        "DISPLAY",
        "ACCEPT_EULA",
        "OMNI_KIT_ACCEPT_EULA",
        "DEX2BENCH_DATASET_ROOT",
    ):
        monkeypatch.setenv(env_key, "")
        monkeypatch.delenv(env_key)
    monkeypatch.setitem(sys.modules, "isaaclab", isaaclab_mod)
    monkeypatch.setitem(sys.modules, "isaaclab.app", isaaclab_app_mod)
    monkeypatch.setitem(sys.modules, "utils", utils_mod)
    monkeypatch.setitem(sys.modules, "utils.isaac_rendering", utils_render_mod)
    monkeypatch.setattr(tempfile, "mkdtemp", fake_mkdtemp)
    monkeypatch.setattr(
        "rlinf.envs.sim.bench2dex.runtime.importlib.util.find_spec",
        lambda name: None,
    )
    cwd = os.getcwd()
    try:
        spec = SimpleNamespace(source_path=tmp_path, assets_path=tmp_path / "assets")
        with pytest.raises(RuntimeError, match="isaacsim"):
            launch_bench2dex_app({}, spec, shard=0)
    finally:
        os.chdir(cwd)
    assert not created_kit.exists()


class _TwoStepCPURuntime(_CPURuntime):
    def reset(self, seed=None, reset_state_id=None):
        self._steps = 0
        self._done = False
        return super().reset(seed=seed, reset_state_id=reset_state_id)

    def chunk_step(self, actions, *, capture_intermediate_observations=True):
        transitions = []
        for idx, _ in enumerate(actions):
            if self._done:
                break
            self._steps += 1
            self._done = self._steps >= 2
            info = dict(
                self.info,
                control_steps=self._steps,
                action_steps=1,
                success_once=self._done,
                episode_return=float(self._done),
            )
            if self._done:
                info["metrics"] = {"stable_success": True}
            obs = (
                self.obs
                if capture_intermediate_observations
                or idx == len(actions) - 1
                or self._done
                else None
            )
            transitions.append((obs, float(self._done), self._done, False, info))
        return transitions


def test_bench2dex_env_multi_action_chunk_bf16_prelaunch_and_finalizer(
    monkeypatch, bench2dex_params, tmp_path
):
    import torch
    from omegaconf import OmegaConf

    from rlinf.envs import get_env_cls
    from rlinf.envs.action_utils import prepare_actions
    from rlinf.envs.sim.bench2dex import Bench2DexEnv, bench2dex_env

    # 1. Registry and prepare_actions integration.
    assert get_env_cls("bench2dex") is Bench2DexEnv
    np_actions = np.ones((2, 3, 4), dtype=np.float32)
    prepared_np = prepare_actions(
        raw_chunk_actions=np_actions,
        env_type="bench2dex",
        model_type="openpi",
        num_action_chunks=3,
        action_dim=4,
    )
    assert isinstance(prepared_np, torch.Tensor)
    torch.testing.assert_close(prepared_np, torch.ones((2, 3, 4)))
    bf16_actions = torch.ones((2, 3, 4), dtype=torch.bfloat16)
    prepared_bf16 = prepare_actions(
        raw_chunk_actions=bf16_actions,
        env_type="bench2dex",
        model_type="openpi",
        num_action_chunks=3,
        action_dim=4,
    )
    assert isinstance(prepared_bf16, torch.Tensor)
    assert prepared_bf16.dtype == torch.float32
    torch.testing.assert_close(prepared_bf16, torch.ones((2, 3, 4)))

    # 2. Invalid start_episode or missing policy_name fails BEFORE starting children.
    started = []
    with monkeypatch.context() as patch:
        patch.setattr(Bench2DexEnv, "_start_envs", lambda self: started.append(True))
        bad_start_cfg = OmegaConf.create(
            {
                "seed": 1,
                "auto_reset": False,
                "use_fixed_reset_state_ids": False,
                "enable_offload": False,
                "is_eval": False,
                "init_params": dict(bench2dex_params, start_episode=0),
            }
        )
        with pytest.raises(ValueError, match="start_episode"):
            Bench2DexEnv(bad_start_cfg, 1, 0, 1, None)
        assert started == []

        bad_policy_cfg = OmegaConf.create(
            {
                "seed": 1,
                "auto_reset": False,
                "use_fixed_reset_state_ids": False,
                "enable_offload": False,
                "is_eval": True,
                "init_params": dict(
                    bench2dex_params, output_dir=str(tmp_path), policy_name=None
                ),
            }
        )
        with pytest.raises(ValueError, match="policy_name"):
            Bench2DexEnv(bad_policy_cfg, 1, 0, 1, None)
        assert started == []

    # 3. Multi-action chunk execution (C=3) with bf16 actions and Finalize cleanup.
    monkeypatch.setattr(bench2dex_env, "make_bench2dex_runtime", _TwoStepCPURuntime)
    cfg = OmegaConf.create(
        {
            "seed": 123,
            "auto_reset": False,
            "group_size": 1,
            "use_fixed_reset_state_ids": False,
            "enable_offload": False,
            "skip_intermediate_renders": False,
            "is_eval": False,
            "init_params": bench2dex_params,
        }
    )
    env = Bench2DexEnv(cfg, 2, 0, 1, None)
    try:
        assert env.env._finalizer.still_active()
        obs_list, rewards, terminated, truncated, infos = env.chunk_step(
            torch.zeros((2, 3, 1), dtype=torch.bfloat16)
        )
        assert len(obs_list) == 3
        assert rewards.tolist() == [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
        assert terminated.tolist() == [[False, True, True], [False, True, True]]
        assert infos[-1]["valid_action_mask"].tolist() == [
            [True, True, False],
            [True, True, False],
        ]
        assert env.policy_queries.tolist() == [1, 1]
        finalizer = env.env._finalizer
    finally:
        env.close()
    assert not finalizer.still_active()
