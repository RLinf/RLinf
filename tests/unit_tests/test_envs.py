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

"""Heterogeneous env modes, and the observations env workers send the policy."""

import json
import math
import os
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rlinf.config import (
    resolve_embodied_env_defaults,
    resolve_env_mode_cfg,
    validate_embodied_cfg,
    validate_env_policy_fields,
    validate_env_sandbox_cfg,
    validate_env_training_cfg,
    validate_eval_env_cfg,
)
from rlinf.data.schema.embodied_types import PolicyInput
from rlinf.envs.layout import EnvLayout
from rlinf.envs.policy_obs import PolicyObsSpec
from rlinf.envs.sim.rmbench import sim_worker as rmbench
from rlinf.models.embodiment.maniskill_eef import EEFNormalizer, decode_eef_actions
from rlinf.utils.metric_utils import compute_evaluate_metrics
from rlinf.utils.rot6d import canonicalize_rot6d, tensor_rot6d_to_matrix
from rlinf.workers.env.env_worker import EnvWorker


def _env(env_type: str, total_num_envs: int, **fields) -> dict:
    return {
        "env_type": env_type,
        "total_num_envs": total_num_envs,
        "rollout_epoch": 1,
        "max_steps_per_rollout_epoch": 80,
        "max_episode_steps": 80,
        "auto_reset": False,
        "ignore_terminations": False,
        "group_size": 1,
        "video_cfg": {"save_video": False},
        **fields,
    }


def test_go2_isaaclab_env_lifecycle_and_action_preparation(
    go2_manager_cfg, monkeypatch, tmp_path
):
    from rlinf.envs import ActionContext
    from rlinf.envs.sim.isaaclab.tasks import go2

    closed = []
    monkeypatch.setattr(
        sys.modules["isaaclab.app"],
        "AppLauncher",
        lambda **kw: SimpleNamespace(
            app=SimpleNamespace(close=lambda: closed.append("app"))
        ),
    )
    cfg = OmegaConf.create(
        {
            "seed": 0,
            "auto_reset": True,
            "ignore_terminations": False,
            "max_episode_steps": 7,
            "init_params": {"id": go2.FLAT},
        }
    )
    env = go2.Go2IsaacLabEnv(cfg, 2)
    monkeypatch.setattr(
        env.env.task, "close", lambda: closed.append("task"), raising=False
    )
    try:
        ctx = ActionContext(model_type="go2_policy", num_action_chunks=1, action_dim=12)
        prepared = env.prepare_actions(np.ones((2, 1, 12), dtype=np.float64), ctx)
        assert isinstance(prepared, torch.Tensor) and prepared.dtype == torch.float32
        obs, _ = env.reset(seed=3, env_ids=torch.tensor([0, 1]))
        assert obs["states"].shape == (2, 235) and env.is_start
        obs_list, rewards, terminated, truncated, infos = env.chunk_step(
            np.zeros((2, 1, 12), dtype=np.float32)
        )
        assert len(obs_list) == len(infos) == 1 and not env.is_start
        assert rewards.shape == terminated.shape == truncated.shape == (2, 1)
    finally:
        env.close()
    env.close()
    assert closed == ["task", "app"]


@pytest.mark.parametrize(
    "auto_reset,ignore_terminations", [(False, False), (True, True)]
)
def test_go2_rejects_episode_modes_its_simulator_cannot_honor(
    auto_reset, ignore_terminations
):
    from rlinf.envs.sim.isaaclab.tasks.go2 import Go2IsaacLabEnv

    cfg = OmegaConf.create(
        {"auto_reset": auto_reset, "ignore_terminations": ignore_terminations}
    )
    with pytest.raises(
        ValueError, match="auto_reset=true and ignore_terminations=false"
    ):
        Go2IsaacLabEnv(cfg, 2)


@pytest.mark.parametrize(
    "task,task_id,family_id,label,seed,legacy,checkpoint_format",
    [
        ("A", 1, 0, "A2_omni", None, False, "rlinf"),
        ("B", 2, 1, "B1_rough", 2, False, "rlinf"),
        ("C", 3, 1, "B2_stairs", None, False, "rlinf"),
        ("C", 3, 1, "B2_stairs", None, False, "rsl-rl"),
        ("C", 3, 1, "B2_stairs", None, True, "rlinf"),
        ("C", 3, 1, "B2_stairs", 2, True, "rlinf"),
    ],
)
def test_go2_evaluator_pools_same_task_episodes(
    tmp_path,
    monkeypatch,
    task,
    task_id,
    family_id,
    label,
    seed,
    legacy,
    checkpoint_format,
):
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from examples.embodiment.go2_abc import evaluate, evaluate_stairs
    from rlinf.envs.sim.isaaclab.tasks.go2 import FLAT, ROUGH, STAIRS
    from rlinf.models.embodiment.go2_policy import Go2Policy

    gym_id = {"A": FLAT, "B": ROUGH, "C": STAIRS}[task]
    report_seed = 0 if legacy and seed is None else seed
    train_name = label if report_seed is None else f"{label}_s{report_seed}"
    checkpoint, output = tmp_path / "full_weights.pt", tmp_path / "output"
    weights = Go2Policy().state_dict()
    torch.save(
        {"model_state_dict": weights} if checkpoint_format == "rsl-rl" else weights,
        checkpoint,
    )
    seeds = []

    def run_benchmark(command, cwd, check):
        assert check
        assert cwd == evaluate.PROJECT
        assert command[1:3] == ["-m", "examples.embodiment.go2_abc._evaluate_runtime"]
        options = command[3:]
        assert options[options.index("--task") + 1] == gym_id
        assert options[options.index("--eval_task") + 1] == label
        assert options[options.index("--report_train_task") + 1] == train_name
        assert options[options.index("--num_envs") + 1] == "256"
        assert options[options.index("--num_episodes") + 1] == "1024"
        policy = checkpoint if checkpoint_format == "rsl-rl" else output / "policy.pt"
        assert options[options.index("--checkpoint") + 1] == str(policy)
        assert (
            "--kit_args=--/app/extensions/excluded/0=omni.kit.telemetry "
            f"--/persistent/isaac/asset_root/cloud={tmp_path / 'assets'}"
        ) in options
        eval_seed = int(options[-1].removeprefix("--eval-seed="))
        seeds.append(eval_seed)
        directory = Path(options[options.index("--output_dir") + 1]) / train_name
        assert directory == output / str(eval_seed) / train_name
        directory.mkdir(parents=True)
        size = 1024 if eval_seed == 23456 else 1026
        success = eval_seed == 23456
        row = {"task_id": task_id, "family_id": family_id, "episode_success": success}
        summary = {
            "train_task": train_name,
            "eval_task": gym_id,
            "num_episodes": size,
            "success_rate": float(success),
        }
        if task == "C":
            row["physical_obstacle_passage"] = not success
            summary.update(
                required_obstacle_metrics_complete=True,
                physical_measured_episodes=size,
                physical_passage_successes=0 if success else size,
                physical_obstacle_passage_rate=float(not success),
            )
        (directory / "summary.json").write_text(json.dumps({label: summary}))
        (directory / f"{label}.json").write_text(
            json.dumps({"summary": summary, "episodes": [row] * size})
        )

    monkeypatch.setenv("GO2_ABC_DATA", str(tmp_path))
    arguments = [] if legacy else ["--task", task]
    if checkpoint_format == "rsl-rl":
        arguments += ["--checkpoint-format", checkpoint_format]
    if legacy:
        initial = tmp_path / "models/C/baseline.pt"
        if seed is not None:
            initial = tmp_path / "custom.pt"
            arguments += ["--initial-checkpoint", str(initial)]
        initial.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": Go2Policy().state_dict()}, initial)
    if seed is not None:
        arguments += ["--train-seed", str(seed)]
    arguments.extend(
        [str(checkpoint), str(output), "--asset-root", str(tmp_path / "assets")]
    )
    monkeypatch.setattr(sys, "argv", ["evaluate", *arguments])
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(evaluate, "subprocess", SimpleNamespace(run=run_benchmark))
    (evaluate_stairs.main if legacy else evaluate.main)()

    assert seeds == [23456, 34567]
    expected = {
        "num_episodes": 2050,
        "tracking_successes": 1024,
        "tracking_rate": 1024 / 2050,
    }
    if task == "C":
        expected.update(passage_successes=1026, passage_rate=1026 / 2050)
    assert json.loads((output / "summary.json").read_text()) == expected


@pytest.mark.parametrize(
    ("direction", "landing_steps", "contacting_feet", "reason", "expected"),
    [
        (1, 10, 4, "timeout", True),
        (-1, 10, 4, "timeout", False),
        (1, 9, 4, "timeout", False),
        (1, 10, 3, "timeout", False),
        (1, 10, 4, "failure", False),
    ],
)
def test_go2_stair_passage_requires_a_sustained_forward_landing(
    direction, landing_steps, contacting_feet, reason, expected
):
    from examples.embodiment.go2_abc._passage_metrics import Obstacle, PassageTracker

    stairs = Obstacle(
        task="B2",
        row=0,
        col=0,
        inner_radius=0.25,
        outer_radius=0.7,
        tile_radius=2.0,
        landing_height=0.2,
        rise=0.2,
        stair_rises=2,
        profile=(),
    )
    tracker = PassageTracker({(0, 0): stairs}, 1, step_dt=0.02)
    root = torch.tensor([[0.0, 0.0, 0.5]])
    feet = torch.tensor(
        [[[0.1, 0.1, 0.2], [0.1, -0.1, 0.2], [-0.1, 0.1, 0.2], [-0.1, -0.1, 0.2]]]
    )
    tile = torch.tensor([0])
    tracker.begin(root, feet, torch.zeros_like(root), tile, tile)
    forces = torch.zeros(1, 4)
    forces[:, :contacting_feet] = 2.0
    for distance in [0.3, 0.6] + [0.9] * landing_steps:
        offset = torch.tensor([[direction * distance, 0.0, 0.0]])
        tracker.observe(root + offset, feet + offset[:, None], forces, torch.ones(1))
    rows = tracker.finish(
        tile, [{"termination_reason": reason, "episode_success": True}]
    )
    assert rows[0]["physical_obstacle_passage"] is expected


def test_go2_evaluator_scores_executed_commands_before_resampling_and_reset(
    monkeypatch,
):
    import sys
    from types import SimpleNamespace

    from examples.embodiment.go2_abc._evaluate_runtime import _run_eval_on_env
    from examples.embodiment.go2_abc.evaluate import TASKS

    command = torch.zeros(3, 3)
    command[2] = torch.tensor([0.5, 0.0, -0.4])
    linear = torch.zeros_like(command)
    angular = torch.zeros_like(command)
    terminated = torch.zeros(3, dtype=torch.bool)
    timeout = torch.zeros_like(terminated)
    reset_batches = []
    reward = torch.tensor([4.0, 5.0, 6.0])

    def compute_reward(dt):
        assert dt == 0.02
        return reward

    def reset(ids):
        reset_batches.append(ids.tolist())
        command[ids] = 2
        linear[ids] = angular[ids] = -1

    raw = SimpleNamespace(
        scene={
            "robot": SimpleNamespace(
                data=SimpleNamespace(root_lin_vel_b=linear, root_ang_vel_b=angular)
            )
        },
        command_manager=SimpleNamespace(get_command=lambda name: command),
        reward_manager=SimpleNamespace(compute=compute_reward),
        termination_manager=SimpleNamespace(terminated=terminated, time_outs=timeout),
        num_envs=3,
        step_dt=0.02,
        _reset_idx=reset,
    )

    class Wrapper:
        def __init__(self, env):
            self.steps = 0

        def get_observations(self):
            return linear

        def step(self, actions):
            self.steps += 1
            terminated.zero_()
            timeout.zero_()
            if self.steps == 1:
                # Row 0 times out on target; row 1 falls; row 2 keeps moving.
                timeout[0] = terminated[1] = True
                linear[1, 0], angular[1, 2] = 0.75, 0.25
                linear[2, 0], angular[2, 2] = 0.5, -0.4
            elif self.steps == 3:
                timeout[:] = True
                linear[2, 0], angular[2, 2] = -0.5, 0.4
            assert raw.reward_manager.compute(dt=raw.step_dt) is reward
            done = terminated | timeout
            if done.any():
                raw._reset_idx(done.nonzero().flatten())
            # Isaac Lab updates commands after reset, including for live rows.
            if self.steps == 1:
                command[2, 0], command[2, 2] = -0.5, 0.4
            return self.get_observations(), None, done.long(), {}

    monkeypatch.setitem(
        sys.modules, "isaaclab_rl.rsl_rl", SimpleNamespace(RslRlVecEnvWrapper=Wrapper)
    )
    rows = _run_eval_on_env(
        lambda obs: obs, SimpleNamespace(unwrapped=raw), TASKS["A"], 5, "cpu", None
    )
    assert reset_batches == [[0, 1], [0, 1, 2]]
    assert [row["episode_success"] for row in rows] == [
        True,
        False,
        False,
        False,
        False,
    ]
    assert rows[-1]["success_step_ratio"] == pytest.approx(2 / 3)
    assert rows[1]["termination_reason"] == "failure"
    assert [row["mean_lin_vel_error_xy"] for row in rows] == pytest.approx(
        [0, 0.75, 3 * 2**0.5, 3 * 2**0.5, 1 / 3]
    )
    assert [row["mean_ang_vel_error_z"] for row in rows] == pytest.approx(
        [0, 0.25, 3, 3, 0.8 / 3]
    )
    assert raw._reset_idx is reset
    assert raw.reward_manager.compute is compute_reward

    monkeypatch.setattr(
        "examples.embodiment.go2_abc._evaluate_runtime.MAX_EVAL_STEPS", 1
    )
    with pytest.raises(RuntimeError, match="at least 5 completed episodes, got 2"):
        _run_eval_on_env(
            lambda obs: obs, SimpleNamespace(unwrapped=raw), TASKS["A"], 5, "cpu", None
        )


def test_go2_registers_in_tree_task_configs(monkeypatch):
    import gymnasium as gym

    from rlinf.envs.sim.isaaclab.tasks.go2 import (
        FLAT,
        ROUGH,
        STAIRS,
        register_go2_tasks,
    )

    monkeypatch.setattr(gym.envs.registration, "registry", {})
    monkeypatch.setattr(gym, "registry", gym.envs.registration.registry)
    register_go2_tasks()
    assert set(gym.registry) == {FLAT, ROUGH, STAIRS}
    cfgs = {
        FLAT: "Go2A2OmniWalkEnvCfg",
        ROUGH: "Go2B1RoughWalkEnvCfg",
        STAIRS: "Go2B2StairClimbEnvCfg",
    }
    for task_id, name in cfgs.items():
        assert gym.spec(task_id).kwargs["env_cfg_entry_point"] == (
            f"rlinf.envs.sim.isaaclab.tasks.go2_task_cfg:{name}"
        )


def test_go2_evaluator_rejects_negative_training_seed(monkeypatch, capsys):
    import sys

    from examples.embodiment.go2_abc.evaluate import main

    monkeypatch.setattr(
        sys, "argv", ["evaluate", "--task", "B", "--train-seed", "-1", "ckpt", "out"]
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "--train-seed must be nonnegative" in capsys.readouterr().err


def test_go2_stairs_checks_its_frozen_baseline_by_default(tmp_path, monkeypatch):
    import sys

    from examples.embodiment.go2_abc import evaluate_stairs
    from rlinf.models.embodiment.go2_policy import Go2Policy

    baseline = tmp_path / "models/C/baseline.pt"
    baseline.parent.mkdir(parents=True)
    weights = Go2Policy().state_dict()
    torch.save({"model_state_dict": weights}, baseline)
    checkpoint = tmp_path / "full_weights.pt"
    torch.save(weights, checkpoint)
    monkeypatch.setenv("SLURM_JOB_ID", "test")
    monkeypatch.setenv("GO2_ABC_DATA", str(tmp_path))
    monkeypatch.setattr(
        sys, "argv", ["evaluate_stairs", str(checkpoint), str(tmp_path / "out")]
    )
    with pytest.raises(ValueError, match="No update to actor"):
        evaluate_stairs.main()


@pytest.mark.parametrize(
    "entry",
    [
        ["-m", "examples.embodiment.go2_abc.evaluate_stairs"],
        ["examples/embodiment/go2_abc/evaluate_stairs.py"],
    ],
)
def test_go2_stairs_command_line_help(entry, monkeypatch):
    import subprocess
    import sys
    from pathlib import Path

    monkeypatch.delenv("PYTHONPATH", raising=False)
    result = subprocess.run(
        [sys.executable, *entry, "--help"],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "checkpoint output" in result.stdout


@pytest.mark.parametrize("wrapped,unchanged", [(False, "actor"), (True, "critic")])
def test_go2_evaluator_checks_supplied_starting_weights(tmp_path, wrapped, unchanged):
    from examples.embodiment.go2_abc.evaluate import export_policy
    from rlinf.models.embodiment.go2_policy import Go2Policy

    initial, checkpoint, policy = (
        tmp_path / name for name in ("start", "final", "policy")
    )
    weights = Go2Policy().state_dict()
    torch.save({"model_state_dict": weights} if wrapped else weights, initial)
    updated = "actor" if unchanged == "critic" else "critic"
    weights[f"{updated}.0.bias"].add_(1)
    torch.save(weights, checkpoint)
    with pytest.raises(ValueError, match=f"No update to {unchanged}"):
        export_policy(checkpoint, initial, policy)
    weights[f"{unchanged}.0.bias"].add_(1)
    torch.save(weights, checkpoint)
    export_policy(checkpoint, initial, policy)
    exported = torch.load(policy, map_location="cpu", weights_only=True)
    assert exported["iter"] is None
    assert all(
        torch.equal(value, exported["model_state_dict"][key])
        for key, value in weights.items()
    )
    native = tmp_path / "global_step_50/actor/model_state_dict/full_weights.pt"
    native.parent.mkdir(parents=True)
    checkpoint.rename(native)
    export_policy(native, None, policy)
    assert torch.load(policy, weights_only=True)["iter"] == 50


@pytest.fixture
def go2_manager_cfg(monkeypatch):
    import sys
    from types import SimpleNamespace

    class Manager:
        def __init__(self, cfg):
            self.device = "cpu"
            self.episode_length_buf = torch.zeros(cfg.scene.num_envs, dtype=torch.long)
            self.action_manager = SimpleNamespace(total_action_dim=12)
            self.observation_manager = SimpleNamespace(
                group_obs_dim={"policy": (235,)}, compute=self.compute
            )
            self.cfg = cfg

        def compute(self, update_history):
            assert not update_history
            torch.rand(1)
            return {"policy": torch.full((2, 235), 7.0)}

        def _reset_idx(self, ids):
            self.episode_length_buf[ids] = 0

        def reset(self, env_ids):
            return {"policy": torch.zeros(2, 235)}, {}

        def step(self, actions):
            self._reset_idx(torch.tensor([0]))
            obs = {"policy": torch.zeros(2, 235)}
            return (
                obs,
                actions[:, 0],
                torch.tensor([True, False]),
                torch.zeros(2, dtype=torch.bool),
                {},
            )

    task_cfg = SimpleNamespace(
        scene=SimpleNamespace(),
        sim=SimpleNamespace(dt=0.005),
        decimation=4,
        rewards=SimpleNamespace(
            base_height=SimpleNamespace(
                func=torch.square,
                weight=-10.0,
                params={
                    "target_height": 0.38,
                    "asset_cfg": SimpleNamespace(name="robot"),
                    "sensor_cfg": SimpleNamespace(name="height_scanner"),
                },
            )
        ),
    )
    modules = {
        "isaaclab.app": SimpleNamespace(
            AppLauncher=lambda **kw: SimpleNamespace(app=None)
        ),
        "envs.registry": SimpleNamespace(register_tasks=lambda: None),
        "isaaclab.envs": SimpleNamespace(ManagerBasedRLEnv=Manager),
        "isaaclab_tasks.utils": SimpleNamespace(
            load_cfg_from_registry=lambda *args: task_cfg
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return task_cfg


def test_go2_rough_action_boundary_and_terminal_observation(go2_manager_cfg):
    from rlinf.envs import EnvRegistry
    from rlinf.envs.sim.isaaclab.tasks.go2 import ROUGH, Go2IsaacLabEnv, _make_go2_env

    cfg = OmegaConf.create({"seed": 0, "init_params": {"id": ROUGH}})
    assert EnvRegistry.get("isaaclab").resolve_env_cls(cfg) is Go2IsaacLabEnv
    task, _ = _make_go2_env(cfg.init_params, cfg.seed, 2, max_episode_steps=7)
    assert task.task.max_episode_length == 7
    assert task.task.cfg.episode_length_s == pytest.approx(0.14)
    task.reset()
    assert (task.task.episode_length_buf < 7).all()
    state = torch.get_rng_state()
    actions = torch.tensor([[-150.0] * 12, [145.0] * 12])
    obs, reward, _, _, info = task.step(actions)
    assert torch.equal(torch.get_rng_state(), state)
    assert reward.tolist() == [-100.0, 100.0]
    assert obs["states"].eq(0).all()
    assert info["final_observation"]["states"][0].eq(7).all()
    assert info["_final_observation"].tolist() == [True, False]
    actions[1, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        task.step(actions)


@pytest.mark.parametrize("task_name", ["FLAT", "ROUGH", "STAIRS"])
def test_go2_base_height_uses_ground_returns(go2_manager_cfg, task_name):
    from types import SimpleNamespace

    from rlinf.envs.sim.isaaclab.tasks import go2

    params = OmegaConf.create({"id": getattr(go2, task_name)})
    task, _ = go2._make_go2_env(params, 0, 3, 1000)
    term = task.task.cfg.rewards.base_height
    assert term.func is go2.terrain_base_height_l2
    generator = torch.Generator().manual_seed(41)
    hits = torch.randn(3, 187, 3, generator=generator)
    root = torch.randn(3, 3, generator=generator)
    task.task.scene = {
        "robot": SimpleNamespace(data=SimpleNamespace(root_pos_w=root)),
        "height_scanner": SimpleNamespace(data=SimpleNamespace(ray_hits_w=hits)),
    }
    original = torch.square(root[:, 2] - (0.38 + torch.mean(hits[..., 2], dim=1)))
    assert torch.equal(term.func(task.task, **term.params), original)
    assert term.weight == -10.0

    hits[1, :-2] = torch.inf
    hits[1, -2:, 2] = torch.tensor([1.0, 3.0])
    hits[2] = torch.inf
    penalty = term.func(task.task, **term.params)
    assert torch.equal(penalty[0], original[0])
    assert torch.equal(penalty[1], (root[1, 2] - 2.38).square())
    assert penalty[2].item() == 0.0

    for invalid in (torch.nan, -torch.inf, 0.0):
        hits[2, 0, 0] = invalid
        with pytest.raises(FloatingPointError, match="terrain hit"):
            term.func(task.task, **term.params)
    hits[2] = torch.inf
    root[2, 0] = torch.nan
    with pytest.raises(FloatingPointError, match="root position"):
        term.func(task.task, **term.params)
    root[2, 0] = 0
    root[0, 2] = 1e30
    with pytest.raises(FloatingPointError, match="height penalty"):
        term.func(task.task, **term.params)


def test_go2_bootstrap_observation_mixes_terminal_and_continuing_rows():
    from types import SimpleNamespace

    from rlinf.envs.sim.isaaclab.tasks.go2 import STAIRS, _Go2Task

    terminal = torch.arange(3 * 235, dtype=torch.float32).reshape(3, 235)
    next_states = terminal + 1000

    class Simulator:
        device = "cpu"
        observation_manager = SimpleNamespace(group_obs_dim={"policy": (235,)})
        action_manager = SimpleNamespace(total_action_dim=12)

        def step(self, actions):
            self.terminal_observation = terminal
            terminated = torch.tensor([False, False, True])
            truncated = torch.tensor([True, False, False])
            return {"policy": next_states}, torch.zeros(3), terminated, truncated, {}

    task = _Go2Task(Simulator(), SimpleNamespace(id=STAIRS), 3)
    obs, _, _, _, info = task.step(torch.zeros(3, 12))

    assert info["_final_observation"].tolist() == [True, False, True]
    expected = torch.stack([terminal[0], next_states[1], terminal[2]])
    for key in ("states", "critic_states"):
        torch.testing.assert_close(obs[key], next_states)
        torch.testing.assert_close(info["final_observation"][key], expected)


def test_go2_last_step_fall_clears_truncation_and_skips_bootstrap():
    from types import SimpleNamespace

    from rlinf.data.schema.embodied_types import EnvTransition
    from rlinf.envs.sim.isaaclab.tasks.go2 import STAIRS, _Go2Task

    terminal = torch.arange(4 * 235, dtype=torch.float32).reshape(4, 235)
    next_states = terminal + 1000
    sim_terminated = torch.tensor([False, False, True, True])
    sim_truncated = torch.tensor([False, True, False, True])

    class Simulator:
        device = "cpu"
        observation_manager = SimpleNamespace(group_obs_dim={"policy": (235,)})
        action_manager = SimpleNamespace(total_action_dim=12)

        def step(self, actions):
            self.terminal_observation = terminal
            return (
                {"policy": next_states},
                torch.tensor([1.0, 2.0, -5.0, -5.0]),
                sim_terminated,
                sim_truncated,
                {},
            )

    task = _Go2Task(Simulator(), SimpleNamespace(id=STAIRS), 4)
    _, rewards, terminated, truncated, info = task.step(torch.zeros(4, 12))

    assert sim_truncated.tolist() == [False, True, False, True]
    assert terminated.tolist() == [False, False, True, True]
    assert truncated.tolist() == [False, True, False, False]
    assert info["_final_observation"].tolist() == [False, True, True, True]

    transition = EnvTransition(
        rewards=rewards.unsqueeze(1),
        terminations=terminated.unsqueeze(1),
        truncations=truncated.unsqueeze(1),
        dones=(terminated | truncated).unsqueeze(1),
    )
    bootstrapped = transition.compute_rewards(
        bootstrap_values=torch.tensor([10.0, 20.0, 30.0, 40.0]),
        env_reward_weight=1.0,
        reward_weight=0.0,
        reward_scale=1.0,
        auto_reset=True,
        bootstrap_type="standard",
        gamma=0.99,
    )
    torch.testing.assert_close(
        bootstrapped.squeeze(1),
        torch.tensor([1.0, 2.0 + 0.99 * 20.0, -5.0, -5.0]),
    )


def _hetero_mode(**envs: dict):
    return OmegaConf.create({"envs": envs})


class _FakeRMBenchTask:
    step_lim = 5
    max_reward = 0.0

    def __init__(
        self,
        *,
        success: bool = False,
        unstable_seeds: set[int] = frozenset(),
        fail_plan_seeds: set[int] = frozenset(),
        unstable_replay_seeds: set[int] = frozenset(),
        always_fail: bool = False,
    ):
        self._success = success
        self._unstable_seeds = unstable_seeds
        self._fail_plan_seeds = fail_plan_seeds
        self._unstable_replay_seeds = set(unstable_replay_seeds)
        self._always_fail = always_fail
        self.eval_success = False
        self.plan_success = True
        self.take_action_cnt = 0
        self.observation_calls = 0
        self.setup_seeds: list[int] = []
        self.close_clear_cache: list[bool] = []

    def setup_demo(self, *, seed, **kwargs):
        del kwargs
        is_replay = seed in self.setup_seeds
        self.setup_seeds.append(seed)
        self.take_action_cnt = 0
        self.eval_success = False
        self.plan_success = not self._always_fail and seed not in self._fail_plan_seeds
        if is_replay and seed in self._unstable_replay_seeds:
            self._unstable_replay_seeds.remove(seed)
            raise RuntimeError("unstable replay")

    def play_once(self):
        if self.setup_seeds[-1] in self._unstable_seeds:
            raise RuntimeError("unstable scene")
        return {"info": {"seed": self.setup_seeds[-1]}}

    def check_success(self):
        return self.plan_success

    def close_env(self, clear_cache=False):
        self.close_clear_cache.append(clear_cache)

    def set_instruction(self, instruction):
        self.instruction = instruction

    def get_obs(self):
        self.observation_calls += 1
        tick = self.take_action_cnt
        return {
            "observation": {
                name: {"rgb": np.full((2, 2, 3), tick + offset, dtype=np.uint8)}
                for name, offset in (
                    ("head_camera", 1),
                    ("left_camera", 21),
                    ("right_camera", 41),
                )
            },
            "joint_action": {"vector": np.full(14, tick)},
        }

    def take_action(self, action, action_type):
        del action
        assert action_type == "qpos"
        self.take_action_cnt += 1
        self.eval_success = self._success and self.take_action_cnt == self.step_lim


def _make_rmbench_simulator(
    monkeypatch, task: _FakeRMBenchTask, *, descriptions_fn=None, **cfg_overrides
):
    monkeypatch.setitem(
        sys.modules,
        "scripts.eval_policy_xpolicylab",
        SimpleNamespace(
            UnStableError=RuntimeError,
            class_decorator=lambda _name: task,
            load_task_args=lambda _args: (
                {"data_type": {}, "clear_cache_freq": 2},
                None,
            ),
            generate_episode_descriptions=descriptions_fn
            or (lambda _name, info, _episodes: [{"seen": [f"seed {info[0]['seed']}"]}]),
        ),
    )
    cfg = {
        "task_name": "observe_and_pickup",
        "instruction_type": "seen",
        "seed": 0,
        "episodes": 1,
        "max_episode_steps": 5,
        "record_video": False,
        "short_memory": None,
        **cfg_overrides,
    }
    return rmbench.RMBenchSimulator(cfg)


@pytest.mark.parametrize(
    "use_history, record_video, success",
    [(False, False, False), (True, False, False), (False, True, True)],
)
def test_rmbench_screens_seeds_and_steps_episode(
    monkeypatch, use_history, record_video, success
):
    task = _FakeRMBenchTask(
        success=success, unstable_seeds={100000}, fail_plan_seeds={100001}
    )
    simulator = _make_rmbench_simulator(
        monkeypatch,
        task,
        episodes=2,
        record_video=record_video,
        short_memory={"num_frames": 3, "stride": 2, "fps": 2} if use_history else None,
    )
    assert simulator.reset()["task_descriptions"] == ["seed 100002"]
    assert task.setup_seeds == [100000, 100001, 100002, 100002]

    observations, _, terminated, truncated, info = simulator.chunk_step(
        np.zeros((3, 14))
    )
    obs = observations[-1]
    assert not (terminated.any() or truncated.any() or info)
    np.testing.assert_array_equal(obs["states"], np.full((1, 14), 3))
    np.testing.assert_array_equal(obs["wrist_images"][0, :, 0, 0, 0], [24, 44])
    if record_video:
        assert [frame["main_images"].item(0) for frame in observations] == [2, 3, 4]
    else:
        assert len(observations) == 1
    if use_history:
        history = obs["history"]
        np.testing.assert_array_equal(history["main_images"][0, :, 0, 0, 0], [0, 2, 4])
        np.testing.assert_array_equal(history["frame_mask"], [[False, True, True]])
        np.testing.assert_allclose(history["time_offsets"][0], [0.0, -1.0, 0.0])
    else:
        assert "history" not in obs
    assert task.observation_calls == (4 if use_history or record_video else 2)

    observations, _, terminated, truncated, info = simulator.chunk_step(
        np.zeros((3, 14))
    )
    assert len(observations) == (2 if record_video else 1)
    np.testing.assert_array_equal(terminated, [[False, success, False]])
    np.testing.assert_array_equal(truncated, [[False, not success, False]])
    assert info["episode"]["episode_len"].item() == 5
    assert info["episode"]["success_once"].item() == success
    assert task.take_action_cnt == 5

    # Stepping after episode completion is a no-op until reset().
    idle_obs, idle_rew, idle_term, idle_trunc, idle_info = simulator.chunk_step(
        np.zeros((2, 14))
    )
    assert len(idle_obs) == 1
    np.testing.assert_array_equal(idle_rew, np.zeros((1, 2), dtype=np.float32))
    assert not (idle_term.any() or idle_trunc.any() or idle_info)
    assert task.take_action_cnt == 5

    obs = simulator.reset()
    assert obs["task_descriptions"] == ["seed 100003"]
    if use_history:
        np.testing.assert_array_equal(
            obs["history"]["frame_mask"], [[False, False, True]]
        )
    simulator.close()
    assert task.close_clear_cache == [False, False, False, False, False, True]


def test_rmbench_simulator_screening_replay_and_rng_determinism(monkeypatch):
    # Exhausting seed screening attempts raises and closes every attempt.
    fail_task = _FakeRMBenchTask(unstable_seeds={100000}, always_fail=True)
    fail_sim = _make_rmbench_simulator(
        monkeypatch, fail_task, max_seed_screen_attempts=3
    )
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        fail_sim.reset()
    assert len(fail_task.setup_seeds) == 3 and len(fail_task.close_clear_cache) == 3

    # An UnStableError during eval replay retries with the next seed cleanly.
    replay_task = _FakeRMBenchTask(unstable_replay_seeds={100000})
    replay_sim = _make_rmbench_simulator(monkeypatch, replay_task)
    obs = replay_sim.reset()
    assert obs["task_descriptions"] == ["seed 100001"]
    assert replay_task.setup_seeds == [100000, 100000, 100001, 100001]
    assert replay_sim.active and len(replay_task.close_clear_cache) == 3
    replay_sim.close()
    assert not replay_sim.active and len(replay_task.close_clear_cache) == 4

    # Instruction sampling uses random.seed(self.seed) and ignores NumPy's RNG state.
    candidates = [f"instr-{i}" for i in range(8)]
    picks = []
    for np_seed in (1, 999):
        np.random.seed(np_seed)
        sim = _make_rmbench_simulator(
            monkeypatch,
            _FakeRMBenchTask(),
            descriptions_fn=lambda *_: [{"seen": candidates}],
        )
        picks.append(sim.reset()["task_descriptions"][0])
        sim.close()
    assert picks[0] == picks[1] and picks[0] in candidates


def test_homogeneous_mode_is_hosted_unchanged_by_every_worker():
    mode_cfg = OmegaConf.create(_env("libero", 8))
    layout = EnvLayout(mode_cfg, world_size=2, path="env.train")

    assignment = layout.assign(1)

    assert assignment.cfg is mode_cfg
    assert (assignment.name, assignment.rank, assignment.world_size) == (None, 1, 2)
    assert layout.mode_fields() == {}
    metrics = {"success_once": torch.ones(2)}
    assert assignment.scoped(metrics) == metrics


def test_hetero_env_assigns_rank_blocks_and_sandboxes():
    mode_cfg = _hetero_mode(
        libero=_env("libero", 4, python="/opt/venv/libero/bin/python"),
        robodojo=_env("robodojo", 2, python="/opt/venv/robodojo/bin/python"),
    )
    layout = EnvLayout(mode_cfg, world_size=3, path="env.train")

    hosted = [(a.name, a.rank, a.world_size) for a in map(layout.assign, range(3))]

    assert hosted == [
        ("libero", 0, 2),
        ("libero", 1, 2),
        ("robodojo", 0, 1),
    ]
    cfg = OmegaConf.create({"env": {"train": mode_cfg}})
    validate_env_sandbox_cfg(cfg)


def test_removed_env_python_interpreter_path_fails_fast():
    homogeneous_cfg = OmegaConf.create(
        _env("libero", 2, python_interpreter_path="/opt/venv/libero/bin/python")
    )
    with pytest.raises(ValueError, match="python_interpreter_path has been removed"):
        EnvLayout(homogeneous_cfg, world_size=1, path="env.train")

    hetero_cfg = _hetero_mode(
        libero=_env(
            "libero",
            2,
            python_interpreter_path="/opt/venv/libero/bin/python",
        ),
        robodojo=_env("robodojo", 2),
    )
    with pytest.raises(ValueError, match="python_interpreter_path has been removed"):
        EnvLayout(hetero_cfg, world_size=2, path="env.train")

    full_cfg = OmegaConf.create({"env": {"train": homogeneous_cfg}})
    with pytest.raises(ValueError, match="python"):
        validate_env_sandbox_cfg(full_cfg)


def test_unified_env_registry_builtins_actions_and_hooks():
    from pathlib import Path

    import yaml

    from rlinf.envs import (
        ActionContext,
        EnvRegistry,
        LazyEnvLoader,
        ShellEnv,
        VectorEnv,
        register_env,
    )
    from rlinf.envs.sim.libero.libero_env import LiberoEnv
    from rlinf.envs.sim.robolab.robolab_env import RoboLabEnv
    from rlinf.envs.sim.world_model.env import WorldModelEnv

    # Every in-tree environment auto-discovers via @register_env without a central catalog.
    discovered = EnvRegistry.list_envs()
    assert len(discovered) >= 28
    expected_builtins = {
        "behavior",
        "calvin",
        "d4rl",
        "dexjoco",
        "diffusion",
        "embodichain",
        "frankasim",
        "g1_mimic",
        "genesis",
        "geniesim",
        "habitat",
        "isaaclab",
        "libero",
        "maniskill",
        "maniskill_rlt",
        "metaworld",
        "mujoco_warp",
        "polaris",
        "real",
        "robocasa",
        "robocasa365",
        "robodojo",
        "robolab",
        "robotwin",
        "roboverse",
        "shell",
        "simple",
        "world_model",
    }
    assert expected_builtins.issubset(set(discovered))
    for name in expected_builtins:
        manifest = EnvRegistry.get(name)
        assert manifest.name == name
        if name == "shell":
            assert manifest.batched is False
            assert manifest.resolve_env_cls() is ShellEnv
        else:
            assert manifest.batched is True
            assert isinstance(manifest.loader, LazyEnvLoader)

    # Auto-discovery imports zero torch/ray modules and stays order-invariant when a
    # built-in package is imported directly before EnvRegistry.get(..., env_dir=...).
    import subprocess
    import sys

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import json, sys, tempfile; from pathlib import Path; "
                "import rlinf.envs.shell; "
                "import rlinf.envs.sim.libero; "
                "from rlinf.envs import EnvRegistry; "
                "names = EnvRegistry.list_envs(); "
                "assert len(names) >= 28, names; "
                "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
                "assert 'ray' not in sys.modules, 'ray eagerly imported'; "
                "d = Path(tempfile.mkdtemp()); "
                "(d / 'registry.json').write_text(json.dumps({'envs': {'shell': {"
                "'sandbox': 'local', 'manifest': {'name': 'shell'}}}})); "
                "assert EnvRegistry.get('shell', env_dir=d).sandbox == 'local'; "
                "print('AUTODISCOVERY_OK')"
            ),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert probe.returncode == 0, f"stdout={probe.stdout}\nstderr={probe.stderr}"
    assert "AUTODISCOVERY_OK" in probe.stdout

    # Canonical names resolve cleanly; retired aliases are rejected.
    real_manifest = EnvRegistry.get("real")
    assert real_manifest.name == "real"
    assert real_manifest.physical is True
    with pytest.raises(KeyError):
        EnvRegistry.get("realworld")
    with pytest.raises(KeyError):
        EnvRegistry.get("wan_wm")

    assert EnvRegistry.get_config_policy("robodojo").supports_offload is False
    assert EnvRegistry.get_config_policy("robolab").supports_offload is False
    assert (
        EnvRegistry.get_config_policy("robotwin").skip_intermediate_renders_default
        is True
    )
    assert (
        EnvRegistry.get_config_policy("libero").skip_intermediate_renders_default
        is True
    )
    assert (
        EnvRegistry.get_config_policy("behavior").skip_intermediate_renders_default
        is False
    )
    for concurrent_env in (
        "libero",
        "calvin",
        "metaworld",
        "robocasa",
        "robocasa365",
        "dexjoco",
        "habitat",
    ):
        assert (
            EnvRegistry.get_config_policy(concurrent_env).supports_concurrent_reset
            is True
        )
    assert EnvRegistry.get_config_policy("maniskill").supports_concurrent_reset is False
    assert EnvRegistry.get_config_policy("d4rl").supports_concurrent_reset is False

    # Config policies derive defaults cleanly for dict configs (from_yaml path).
    ms_dict = {"use_fixed_reset_state_ids": True, "init_params": {"control_mode": None}}
    resolve_embodied_env_defaults(
        "maniskill",
        ms_dict,
        {"actor": {"model": {"policy_setup": "widowx_bridge"}}},
        mode="eval",
    )
    assert ms_dict["_reconfigure_on_full_reset"] is True
    assert "widowx" not in ms_dict["init_params"]["control_mode"]
    assert "pd_joint_pos" in ms_dict["init_params"]["control_mode"]

    with pytest.raises(ValueError, match="r1pro_behavior"):
        resolve_embodied_env_defaults(
            "behavior", {"base_config_name": "wrong_robot"}, {}, mode="train"
        )

    # Action preparation lives on each simulator env class via prepare_actions(raw, context).
    raw = np.array([[[0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.8]]], dtype=np.float32)
    libero_act = LiberoEnv.prepare_actions(
        raw.copy(),
        ActionContext(model_type="openvla", num_action_chunks=1, action_dim=7),
    )
    assert libero_act[0, 0, -1] == pytest.approx(-1.0)

    robolab_act = RoboLabEnv.prepare_actions(
        raw.copy(),
        ActionContext(model_type="openpi", num_action_chunks=1, action_dim=7),
    )
    assert robolab_act[0, 0, -1] == pytest.approx(1.0)

    wm_act = WorldModelEnv.prepare_actions(
        raw.copy(),
        ActionContext(
            model_type="openvla",
            num_action_chunks=1,
            action_dim=7,
            env_cfg={"wm_env_type": "libero"},
        ),
    )
    assert wm_act[0, 0, -1] == pytest.approx(-1.0)

    @register_env(
        "unit_registry_action_env",
        override=True,
    )
    class _DummyRegisteredEnv(VectorEnv):
        def reset(self, *, seed=None, options=None, env_ids=None):
            return {}, {}

        def step(self, actions):
            return {}, 0.0, False, False, {}

        @staticmethod
        def prepare_actions(raw_chunk_actions, context):
            return raw_chunk_actions * 2.0

    try:
        reg_manifest = EnvRegistry.get("unit_registry_action_env")
        assert reg_manifest.batched is True
        resolved_cls = reg_manifest.resolve_env_cls()
        assert resolved_cls is _DummyRegisteredEnv
        doubled = resolved_cls.prepare_actions(
            raw.copy(),
            ActionContext(model_type="openpi", num_action_chunks=1, action_dim=7),
        )
        np.testing.assert_allclose(doubled, raw * 2.0)
    finally:
        EnvRegistry.unregister("unit_registry_action_env")

    # Migrated multi-env config declares per-env python without env-level python_interpreter_path.
    repo_root = Path(__file__).resolve().parents[2]
    hetero_yaml = yaml.safe_load(
        (
            repo_root
            / "examples/embodiment/config/libero_robodojo_robolab_ppo_openpi_pi05.yaml"
        ).read_text(encoding="utf-8")
    )
    assert "sandboxes" not in hetero_yaml
    for split in ("train", "eval"):
        for env_name, block in hetero_yaml["env"][split]["envs"].items():
            assert "python_interpreter_path" not in block
            assert "sandbox" not in block
            assert env_name in block["python"]


def test_simulator_prepare_actions_accepts_unregistered_out_of_tree_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulator prepare_actions() handles custom unregistered model_type strings without raising."""
    import importlib
    import importlib.util
    import sys
    import types

    import torch

    from rlinf.envs.env import ActionContext
    from rlinf.envs.sim.isaaclab.isaaclab_env import IsaaclabBaseEnv
    from rlinf.envs.sim.libero.libero_env import LiberoEnv
    from rlinf.envs.sim.polaris.polaris_env import PolarisEnv

    # Stub only external third-party simulator SDKs when absent from the unit-test venv.
    stubbed_pkgs: list[str] = []
    if importlib.util.find_spec("genesis") is None:
        fake_gs = types.ModuleType("genesis")
        fake_gs.__path__ = []
        fake_gs_utils = types.ModuleType("genesis.utils")
        fake_gs_utils.__path__ = []
        fake_gs_geom = types.ModuleType("genesis.utils.geom")
        fake_gs_geom.transform_by_quat = None
        monkeypatch.setitem(sys.modules, "genesis", fake_gs)
        monkeypatch.setitem(sys.modules, "genesis.utils", fake_gs_utils)
        monkeypatch.setitem(sys.modules, "genesis.utils.geom", fake_gs_geom)
        stubbed_pkgs.append("rlinf.envs.sim.genesis.")
    if importlib.util.find_spec("metaworld") is None:
        fake_mw = types.ModuleType("metaworld")
        fake_mw.register_mw_envs = lambda: None
        monkeypatch.setitem(sys.modules, "metaworld", fake_mw)
        stubbed_pkgs.append("rlinf.envs.sim.metaworld.")

    try:
        GenesisEnv = importlib.import_module(
            "rlinf.envs.sim.genesis.genesis_env"
        ).GenesisEnv
        MetaWorldEnv = importlib.import_module(
            "rlinf.envs.sim.metaworld.metaworld_env"
        ).MetaWorldEnv

        raw = np.array([[[0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.8]]], dtype=np.float32)
        custom_ctx = ActionContext(
            model_type="custom_out_of_tree_vla", num_action_chunks=1, action_dim=7
        )
        openvla_ctx = ActionContext(
            model_type="openvla", num_action_chunks=1, action_dim=7
        )

        for env_cls in (
            LiberoEnv,
            IsaaclabBaseEnv,
            PolarisEnv,
            GenesisEnv,
            MetaWorldEnv,
        ):
            out_custom = env_cls.prepare_actions(raw.copy(), custom_ctx)
            actual_custom = (
                out_custom.detach().cpu().numpy()
                if isinstance(out_custom, torch.Tensor)
                else out_custom
            )
            np.testing.assert_allclose(actual_custom, raw)

        # Built-in OpenVLA adaptation stays intact on all five classes.
        for env_cls in (LiberoEnv, IsaaclabBaseEnv, PolarisEnv, GenesisEnv):
            out_vla = env_cls.prepare_actions(raw.copy(), openvla_ctx)
            actual_vla = (
                out_vla.detach().cpu().numpy()
                if isinstance(out_vla, torch.Tensor)
                else out_vla
            )
            assert actual_vla[0, 0, -1] == pytest.approx(-1.0)
        mw_vla = MetaWorldEnv.prepare_actions(raw.copy(), openvla_ctx)
        assert mw_vla.shape == (1, 1, 4)
        np.testing.assert_allclose(mw_vla[0, 0], [0.1, 0.2, 0.3, 0.8])
    finally:
        for prefix in stubbed_pkgs:
            for mod_name in list(sys.modules):
                if mod_name.startswith(prefix):
                    sys.modules.pop(mod_name, None)


def test_listed_envs_get_contiguous_worker_blocks_sized_by_their_share():
    mode_cfg = _hetero_mode(libero=_env("libero", 48), maniskill=_env("maniskill", 16))
    layout = EnvLayout(mode_cfg, world_size=4, path="env.train")

    hosted = [(a.name, a.rank, a.world_size) for a in map(layout.assign, range(4))]

    assert hosted == [
        ("libero", 0, 3),
        ("libero", 1, 3),
        ("libero", 2, 3),
        ("maniskill", 0, 1),
    ]
    assert layout.assign(3).cfg is mode_cfg.envs.maniskill


@pytest.mark.parametrize(
    ("libero_fields", "agreed"),
    [
        ({}, {"max_steps_per_rollout_epoch": 80, "max_episode_steps": 80}),
        ({"max_episode_steps": 300, "max_steps_per_rollout_epoch": 320}, {}),
    ],
)
def test_heterogeneous_mode_carries_only_the_loop_fields_its_envs_agree_on(
    libero_fields, agreed
):
    mode_cfg = _hetero_mode(
        libero=_env("libero", 8, **libero_fields),
        maniskill=_env("maniskill", 8),
    )

    fields = EnvLayout(mode_cfg, world_size=2, path="env.train").mode_fields()

    assert fields == {
        "total_num_envs": 16,
        "rollout_epoch": 1,
        "auto_reset": False,
        "ignore_terminations": False,
        **agreed,
    }


@pytest.mark.parametrize(
    ("mode", "world_size", "match"),
    [
        # 64 envs on 2 workers is 32 per worker, which 48 LIBERO envs cannot fill.
        (
            {
                "envs": {
                    "libero": _env("libero", 48),
                    "maniskill": _env("maniskill", 16),
                }
            },
            2,
            r"libero.total_num_envs must be a multiple of 32",
        ),
        (
            {
                "max_steps_per_rollout_epoch": 80,
                "envs": {
                    "libero": _env("libero", 8),
                    "maniskill": _env("maniskill", 8, max_steps_per_rollout_epoch=40),
                },
            },
            2,
            r"env.train.max_steps_per_rollout_epoch is 80, but the envs under "
            r"env.train.envs set max_steps_per_rollout_epoch to",
        ),
        (
            {"video_cfg": {"save_video": False}, "envs": {"libero": _env("libero", 8)}},
            1,
            r"env.train.video_cfg would apply to none of them",
        ),
        (
            {
                "total_num_envs": 32,
                "envs": {
                    "libero": _env("libero", 8),
                    "maniskill": _env("maniskill", 8),
                },
            },
            2,
            r"env.train.total_num_envs is 32, but the envs under env.train.envs give 16",
        ),
        (
            {"envs": {"libero": {"total_num_envs": 8}}},
            1,
            r"env.train.envs.libero must be an env config with env_type",
        ),
        (
            {"envs": {"libero": _env("libero", 0)}},
            1,
            r"total_num_envs must be a positive int",
        ),
    ],
)
def test_layout_rejects_modes_its_workers_cannot_run(mode, world_size, match):
    with pytest.raises(ValueError, match=match):
        EnvLayout(OmegaConf.create(mode), world_size=world_size, path="env.train")


def test_each_env_reports_its_own_metrics_beside_the_overall_ones():
    layout = EnvLayout(
        _hetero_mode(libero=_env("libero", 4), maniskill=_env("maniskill", 2)),
        world_size=3,
        path="env.eval",
    )
    success_per_rank = [
        torch.tensor([1.0, 1.0]),
        torch.tensor([1.0, 0.0]),
        torch.tensor([0.0, 0.0]),
    ]

    metrics = compute_evaluate_metrics(
        [
            {
                "success_once": success,
                **layout.assign(rank).scoped({"success_once": success}),
            }
            for rank, success in enumerate(success_per_rank)
        ]
    )

    assert float(metrics["success_once"]) == pytest.approx(0.5)
    assert float(metrics["libero/success_once"]) == pytest.approx(0.75)
    assert float(metrics["maniskill/success_once"]) == pytest.approx(0.0)
    assert metrics["num_trajectories"] == 6


def test_env_worker_runs_its_env_on_the_workers_hosting_that_env(monkeypatch):
    created = []

    class Simulator:
        def __init__(self, cfg, num_envs, seed_offset, total_num_processes, **_):
            created.append((cfg.env_type, num_envs, seed_offset, total_num_processes))

    requested = []

    def _make_resolver(name):
        def _resolve(_env_cfg):
            requested.append(name)
            return Simulator

        return _resolve

    import rlinf.envs as envs_module
    from rlinf.envs import EnvManifest, EnvRegistry, LazyEnvLoader

    for name in ("libero", "maniskill"):
        monkeypatch.setitem(
            EnvRegistry._MANIFESTS,
            name,
            EnvManifest(
                name=name,
                batched=True,
                loader=LazyEnvLoader(_make_resolver(name)),
            ),
        )
    mode_cfg = _hetero_mode(
        libero=_env("libero", 8),
        maniskill=_env(
            "maniskill", 8, override_cfgs=[{"scene": "first"}, {"scene": "second"}]
        ),
    )
    worker = object.__new__(EnvWorker)
    worker._rank = 3
    worker.cfg = OmegaConf.create({"env": {}})
    worker.stage_num = 2
    worker._worker_info = None
    worker.use_reward_model = False
    worker.use_realworld_reward = False
    worker.env_list = []
    worker.eval_env_list = []
    # The last of 4 workers is the second of the 2 hosting ManiSkill.
    worker.train_assignment = EnvLayout(mode_cfg, 4, "env.train").assign(3)
    worker.eval_assignment = None

    worker.update_env_cfg()
    envs = worker._setup_env_and_wrappers(
        worker.train_assignment,
        num_envs_per_stage=2,
        insert_delay=False,
    )
    try:
        assert requested == ["maniskill"]
        assert all(isinstance(env, envs_module.SyncEnvClient) for env in envs)
        assert created == [("maniskill", 2, 2, 4), ("maniskill", 2, 3, 4)]
        assert mode_cfg.envs.maniskill.override_cfg.scene == "second"
    finally:
        worker._close_env_clients()


def test_config_gives_a_heterogeneous_mode_the_loop_fields_rollout_reads():
    mode_cfg = _hetero_mode(libero=_env("libero", 8), maniskill=_env("maniskill", 8))
    OmegaConf.set_struct(mode_cfg, True)

    resolve_env_mode_cfg(mode_cfg, "env.train", env_world_size=2)

    assert mode_cfg.total_num_envs == 16
    assert mode_cfg.max_steps_per_rollout_epoch == 80
    assert mode_cfg.max_episode_steps == 80
    assert mode_cfg.auto_reset is False


def test_spec_normalizes_masked_and_unmasked_trajectories_to_their_own_length():
    layout = EnvLayout(
        _hetero_mode(
            libero=_env(
                "libero", 4, max_episode_steps=300, max_steps_per_rollout_epoch=320
            ),
            maniskill=_env("maniskill", 4, ignore_terminations=True),
        ),
        world_size=2,
        path="env.train",
    )
    libero, maniskill = layout.spec_of_rank(0), layout.spec_of_rank(1)

    assert (libero.name, libero.ranks) == ("libero", range(0, 1))
    assert (libero.has_loss_mask, libero.reference_length) == (True, 300)
    assert (maniskill.has_loss_mask, maniskill.reference_length) == (False, 80)
    assert libero.chunk_steps(num_action_chunks=8) == 40
    assert layout.spec("maniskill") is maniskill


@pytest.mark.parametrize(
    ("env_weighting", "expected"),
    [
        # 4 LIBERO trajectories of 320 steps and 8 ManiSkill ones of 80 steps.
        ("trajectory", {"libero": 160.0, "maniskill": 160.0}),
        ("sample", {"libero": 320.0, "maniskill": 80.0}),
    ],
)
def test_env_weighting_picks_one_shared_or_one_own_length_per_env(
    env_weighting, expected
):
    layout = EnvLayout(
        _hetero_mode(
            libero=_env(
                "libero", 4, max_episode_steps=320, max_steps_per_rollout_epoch=320
            ),
            maniskill=_env("maniskill", 4, rollout_epoch=2),
        ),
        world_size=2,
        path="env.train",
    )

    assert layout.reference_lengths(env_weighting) == expected


def test_one_env_keeps_its_own_length_under_either_weighting():
    layout = EnvLayout(OmegaConf.create(_env("libero", 8)), world_size=2, path="p")

    assert layout.reference_lengths("trajectory") == {None: 80.0}
    assert layout.reference_lengths("sample") == {None: 80.0}
    with pytest.raises(ValueError, match="'trajectory' or 'sample', got 'episode'"):
        layout.reference_lengths("episode")


def test_each_env_sees_the_algorithm_with_its_own_group_size_and_overrides():
    layout = EnvLayout(
        _hetero_mode(
            libero=_env("libero", 8, group_size=8),
            maniskill=_env("maniskill", 8, group_size=4),
        ),
        world_size=2,
        path="env.train",
    )
    algorithm_cfg = OmegaConf.create(
        {
            "group_size": 2,
            "gamma": 1.0,
            "envs": {"maniskill": {"gamma": 0.99, "loss_weight": 2.0}},
        }
    )

    libero = layout.spec("libero").algorithm_cfg(algorithm_cfg)
    maniskill = layout.spec("maniskill").algorithm_cfg(algorithm_cfg)

    assert (libero.group_size, libero.gamma, libero.get("loss_weight")) == (
        8,
        1.0,
        None,
    )
    assert (maniskill.group_size, maniskill.gamma, maniskill.loss_weight) == (
        4,
        0.99,
        2.0,
    )
    assert "envs" not in maniskill


def _training_cfg(algorithm=None, runner=None, **envs):
    return OmegaConf.create(
        {
            "env": {"train": {"envs": envs}},
            "algorithm": {"loss_type": "actor_critic", **(algorithm or {})},
            "runner": runner or {},
        }
    )


@pytest.mark.parametrize(
    ("algorithm", "runner", "match"),
    [
        ({"envs": {"metaworld": {}}}, None, r"must name an env under env.train.envs"),
        (
            {"envs": {"libero": {"group_size": 4}}},
            None,
            r"may set \['loss_weight'.*got \['group_size'\]",
        ),
        ({"adv_norm_scope": "rank"}, None, r"must be 'env' or 'all', got 'rank'"),
        (
            {"adv_type": "grpo", "adv_norm_scope": "all"},
            None,
            r"adv_norm_scope='all' sets the scope .* got adv_type='grpo'",
        ),
        (
            {"adv_type": "gae", "adv_norm_scope": "all", "normalize_advantages": False},
            None,
            r"normalize_advantages=False",
        ),
        (
            {"adv_type": "raw", "adv_norm_scope": "all"},
            None,
            r"normalize_advantages=False",
        ),
        (
            {"adv_type": "gae_dynamic", "adv_norm_scope": "all"},
            None,
            r"got adv_type='gae_dynamic'",
        ),
        (
            {"adv_type": "grpo", "group_size": 8},
            None,
            r"so env.train.envs.libero needs group_size > 1, got 1",
        ),
        (
            {"loss_type": "embodied_nft"},
            None,
            r"heterogeneous NFT needs algorithm.env_weighting='sample'",
        ),
        (
            {"envs": {"libero": {"loss_weight": 0.0}}},
            None,
            r"Expected a positive loss_weight for env.train.envs.libero, got 0.0",
        ),
        (
            {"envs": {"maniskill": {"loss_weight": -0.5}}},
            None,
            r"Expected a positive loss_weight for env.train.envs.maniskill, got -0.5",
        ),
        ({}, {"use_training_pipeline": True}, r"runner.use_training_pipeline"),
    ],
)
def test_config_rejects_per_env_settings_the_run_cannot_honor(algorithm, runner, match):
    cfg = _training_cfg(
        algorithm, runner, libero=_env("libero", 8), maniskill=_env("maniskill", 8)
    )
    layout = EnvLayout(cfg.env.train, world_size=2, path="env.train")

    with pytest.raises(AssertionError, match=match):
        validate_env_training_cfg(cfg, layout, stage_num=1, actor_world_size=2)


@pytest.mark.parametrize(("maniskill_steps", "accepted"), [(80, True), (84, False)])
def test_config_checks_the_horizon_of_each_eval_env(maniskill_steps, accepted):
    # The envs' horizons differ, so env.eval itself carries none.
    cfg = OmegaConf.create(
        {
            "env": {
                "eval": {
                    "envs": {
                        "libero": _env("libero", 8, max_steps_per_rollout_epoch=320),
                        "maniskill": _env(
                            "maniskill", 8, max_steps_per_rollout_epoch=maniskill_steps
                        ),
                    }
                }
            }
        }
    )

    if accepted:
        assert validate_eval_env_cfg(cfg, 2, 1, num_action_chunks=8) == 8
        return
    with pytest.raises(
        AssertionError, match=r"env.eval.envs.maniskill.max_steps_per_rollout_epoch"
    ):
        validate_eval_env_cfg(cfg, 2, 1, num_action_chunks=8)


def test_config_keeps_reward_models_to_one_env_configuration():
    cfg = _training_cfg(libero=_env("libero", 8), maniskill=_env("maniskill", 8))
    cfg.reward = {"use_reward_model": True}
    layout = EnvLayout(cfg.env.train, world_size=2, path="env.train")

    with pytest.raises(AssertionError, match=r"reward.use_reward_model"):
        validate_env_training_cfg(cfg, layout, stage_num=1, actor_world_size=2)


def test_config_runs_listed_envs_only_on_the_hf_rollout_backend():
    # The SGLang eval worker reads one loop per mode, as on a homogeneous run.
    cfg = OmegaConf.create(
        {
            "runner": {"only_eval": False, "task_type": "embodied"},
            "actor": {"model": {"model_type": "openvla_oft"}},
            "rollout": {
                "rollout_backend": "sglang",
                "sglang": {"backend_type": "server"},
            },
            "algorithm": {},
            "env": {
                "eval": {
                    "envs": {
                        "libero": _env("libero", 8),
                        "maniskill": _env("maniskill", 8),
                    }
                }
            },
        }
    )

    with pytest.raises(
        AssertionError, match=r"only rollout_backend='huggingface' runs listed envs"
    ):
        validate_embodied_cfg(cfg)


def test_config_needs_each_env_split_evenly_across_actors_in_whole_groups():
    # One worker of 8 ManiSkill envs feeds 4 actors 2 envs each, which splits
    # its groups of 4.
    cfg = _training_cfg(
        libero=_env("libero", 8), maniskill=_env("maniskill", 8, group_size=4)
    )
    layout = EnvLayout(cfg.env.train, world_size=2, path="env.train")

    validate_env_training_cfg(cfg, layout, stage_num=1, actor_world_size=2)
    with pytest.raises(AssertionError, match=r"4 shards of whole groups of 4"):
        validate_env_training_cfg(cfg, layout, stage_num=1, actor_world_size=4)


@pytest.mark.parametrize(
    ("model_type", "accepted"), [("openvla_oft", True), ("openpi", False)]
)
def test_config_gives_per_env_action_statistics_only_to_a_policy_that_reads_them(
    model_type, accepted
):
    cfg = OmegaConf.create(
        {
            "env": {
                "train": {
                    "envs": {
                        "libero": _env("libero", 8),
                        "maniskill": _env("maniskill", 8, unnorm_key="bridge_orig"),
                    }
                }
            }
        }
    )
    model_cfg = OmegaConf.create({"model_type": model_type})

    if accepted:
        validate_env_policy_fields(cfg, model_cfg)
        return
    with pytest.raises(
        AssertionError,
        match=r"maniskill.unnorm_key is read by model_type \['openvla_oft'\], "
        r"got 'openpi'",
    ):
        validate_env_policy_fields(cfg, model_cfg)


def test_config_keeps_smooth_intervention_to_a_homogeneous_mode():
    mode_cfg = _hetero_mode(
        real=_env("real", 1, smooth_intervene=True), maniskill=_env("maniskill", 1)
    )

    with pytest.raises(
        AssertionError, match="real.smooth_intervene requires a homogeneous"
    ):
        resolve_env_mode_cfg(mode_cfg, "env.train", env_world_size=2)


def test_policy_obs_spec_leaves_observations_alone_when_unset():
    obs = {"main_images": torch.zeros(1, 4, 4, 3, dtype=torch.uint8)}

    spec = PolicyObsSpec.from_cfg(OmegaConf.create(_env("libero", 1)))

    assert spec.apply(obs) is obs


def test_observations_of_different_simulators_conform_to_one_policy_batch():
    # LIBERO sends a 256x256 main and wrist view; this ManiSkill scene sends
    # one 480x640 view and a differently sized state.
    libero_obs = {
        "main_images": torch.randint(0, 256, (2, 256, 256, 3), dtype=torch.uint8),
        "wrist_images": torch.randint(0, 256, (2, 256, 256, 3), dtype=torch.uint8),
        "extra_view_images": None,
        "states": torch.zeros(2, 8),
        "task_descriptions": ["open the drawer", "open the drawer"],
    }
    maniskill_obs = {
        "main_images": torch.randint(0, 256, (1, 480, 640, 3), dtype=torch.uint8),
        "wrist_images": None,
        "extra_view_images": None,
        "states": torch.zeros(1, 7),
        "task_descriptions": ["put the carrot on the plate"],
    }
    spec = PolicyObsSpec.from_cfg(
        OmegaConf.create(
            {
                "policy_obs": {
                    "keys": ["main_images", "task_descriptions"],
                    "image_size": [224, 224],
                }
            }
        )
    )

    batch = PolicyInput.merge(
        [
            PolicyInput(obs=spec.apply(libero_obs)),
            PolicyInput(obs=spec.apply(maniskill_obs)),
        ]
    )

    assert batch.obs["main_images"].shape == (3, 224, 224, 3)
    assert batch.obs["main_images"].dtype == torch.uint8
    assert batch.obs["wrist_images"] is None
    assert batch.obs["states"] is None
    assert batch.obs["task_descriptions"] == [
        "open the drawer",
        "open the drawer",
        "put the carrot on the plate",
    ]
    assert libero_obs["wrist_images"] is not None


def test_policy_obs_spec_resizes_stacked_views_and_keeps_pixel_values():
    spec = PolicyObsSpec(image_size=[2, 2])
    obs = {
        "wrist_images": np.full((1, 3, 4, 4, 3), 200, dtype=np.uint8),
        "states": torch.ones(1, 7),
    }

    conformed = spec.apply(obs)

    assert conformed["wrist_images"].shape == (1, 3, 2, 2, 3)
    assert torch.equal(
        conformed["wrist_images"], torch.full((1, 3, 2, 2, 3), 200, dtype=torch.uint8)
    )
    assert conformed["states"] is obs["states"]


def test_policy_obs_spec_passes_control_entries_through_and_conforms_history():
    active_mask = torch.tensor([True, False])
    frame_mask = torch.ones(2, 3, dtype=torch.bool)
    history = {
        "main_images": torch.zeros(2, 3, 4, 4, 3, dtype=torch.uint8),
        "wrist_images": torch.zeros(2, 3, 4, 4, 3, dtype=torch.uint8),
        "frame_mask": frame_mask,
    }
    obs = {
        "main_images": torch.zeros(2, 4, 4, 3, dtype=torch.uint8),
        "states": torch.zeros(2, 8),
        "active_mask": active_mask,
        "history": history,
    }

    conformed = PolicyObsSpec(keys=["main_images"], image_size=[2, 2]).apply(obs)

    assert conformed["states"] is None
    assert conformed["active_mask"] is active_mask
    assert conformed["history"]["main_images"].shape == (2, 3, 2, 2, 3)
    assert conformed["history"]["wrist_images"] is None
    assert conformed["history"]["frame_mask"] is frame_mask
    assert history["main_images"].shape == (2, 3, 4, 4, 3)


@pytest.mark.parametrize("only_eval", [True, False])
def test_psi0_validation_checks_each_listed_env(only_eval):
    from rlinf.config import _validate_psi0_eval_cfg, _validate_psi0_train_cfg

    mode = "eval" if only_eval else "train"
    cfg = OmegaConf.create(
        {
            "runner": {
                "only_eval": only_eval,
                "val_check_interval": -1,
                "rtc": {"enabled": False},
                "enable_decoupled_mode": False,
            },
            "rollout": {
                "rollout_backend": "huggingface",
                "collect_prev_infos": not only_eval,
                "recompute_logprobs": False,
            },
            "actor": {
                "model": {
                    "num_action_chunks": 24,
                    "action_dim": 36,
                    "add_value_head": True,
                    "psi0": {
                        "plan_horizon": 30,
                        "overlap_horizon": 6,
                        "sampler": (
                            "deterministic_euler"
                            if only_eval
                            else "stochastic_transition"
                        ),
                        "rtc": {"enabled": True},
                    },
                },
                "fsdp_config": {"use_orig_params": True},
            },
            "algorithm": {"adv_type": "gae", "loss_type": "actor_critic"},
            "critic": {"use_critic_model": False},
            "env": {
                mode: {
                    "envs": {
                        "a": {"env_type": "simple", "total_num_envs": 1},
                        "b": {"env_type": "simple", "total_num_envs": 1},
                    }
                }
            },
        }
    )
    OmegaConf.set_struct(cfg, True)
    validator = _validate_psi0_eval_cfg if only_eval else _validate_psi0_train_cfg

    validator(cfg, cfg.actor.model, only_eval)

    cfg.env[mode].envs.b.env_type = "libero"
    with pytest.raises(AssertionError, match=r"env_type='simple'"):
        validator(cfg, cfg.actor.model, only_eval)


def test_policy_obs_spec_rejects_keys_the_policy_batch_does_not_carry():
    with pytest.raises(ValueError, match=r"unknown keys \['main_image'\]"):
        PolicyObsSpec(keys=["main_image"])


def test_policy_obs_spec_aligns_missing_camera_keys_across_eval_obs():
    from rlinf.data.schema.embodied_types import batch_format

    spec = PolicyObsSpec(keys=["main_images", "task_descriptions"], image_size=[8, 8])
    libero_obs = {
        "main_images": torch.zeros(2, 16, 16, 3),
        "wrist_images": torch.zeros(2, 16, 16, 3),
        "states": torch.zeros(2, 7),
        "task_descriptions": ["pick", "place"],
    }
    maniskill_obs = {
        "main_images": torch.zeros(2, 12, 20, 3),
        "states": torch.zeros(2, 8),
        "task_descriptions": ["put", "stack"],
    }
    assert batch_format(spec.apply(libero_obs)) == batch_format(
        spec.apply(maniskill_obs)
    )


def test_validate_eval_env_cfg_defaults_missing_group_size():
    eval_cfg = _env("d4rl", 4)
    eval_cfg.pop("group_size")
    cfg = OmegaConf.create({"env": {"eval": eval_cfg}})
    OmegaConf.set_struct(cfg, True)
    assert (
        validate_eval_env_cfg(cfg, env_world_size=2, stage_num=1, num_action_chunks=8)
        == 2
    )


def test_config_needs_grpo_envs_to_stop_trajectories_at_their_first_done():
    cfg = _training_cfg(
        {"adv_type": "grpo"},
        libero=_env("libero", 8, group_size=2),
        maniskill=_env("maniskill", 8, group_size=2, ignore_terminations=True),
    )
    layout = EnvLayout(cfg.env.train, world_size=2, path="env.train")

    with pytest.raises(AssertionError, match=r"env.train.envs.maniskill needs"):
        validate_env_training_cfg(cfg, layout, stage_num=1, actor_world_size=2)


def _make_fake_rmbench_checkout(
    root: Path, *, crash_exit_code: int | None = None
) -> Path:
    (root / "assets" / "embodiments" / "aloha-agilex").mkdir(parents=True)
    (root / "assets" / "objects").mkdir(parents=True)
    scripts_dir = root / "scripts"
    scripts_dir.mkdir(parents=True)
    (scripts_dir / "__init__.py").write_text("")
    setup_crash = (
        f"        os._exit({crash_exit_code})\n" if crash_exit_code is not None else ""
    )
    (scripts_dir / "eval_policy_xpolicylab.py").write_text(
        f"""
import json
import os
import numpy as np


class UnStableError(RuntimeError):
    pass


class _FakeTask:
    step_lim = 4

    def __init__(self):
        self.eval_success = False
        self.max_reward = 0.0
        self.plan_success = True
        self.take_action_cnt = 0
        self.instruction = ""

    def setup_demo(self, *, seed, **kwargs):
{setup_crash}        self.take_action_cnt = 0
        self.eval_success = False
        self.plan_success = True

    def play_once(self):
        return {{"info": {{"seed": 0}}}}

    def check_success(self):
        return self.plan_success

    def close_env(self, clear_cache=False):
        pass

    def set_instruction(self, instruction):
        self.instruction = instruction

    def get_obs(self):
        tick = self.take_action_cnt
        return {{
            "observation": {{
                "head_camera": {{"rgb": np.full((4, 4, 3), tick + 1, dtype=np.uint8)}},
                "left_camera": {{"rgb": np.full((4, 4, 3), tick + 11, dtype=np.uint8)}},
                "right_camera": {{"rgb": np.full((4, 4, 3), tick + 21, dtype=np.uint8)}},
            }},
            "joint_action": {{"vector": np.full(14, tick, dtype=np.float32)}},
        }}

    def take_action(self, action, action_type):
        assert action_type == "qpos"
        self.take_action_cnt += 1


def class_decorator(name):
    return _FakeTask()


def load_task_args(args):
    return {{"data_type": {{}}, "clear_cache_freq": 5}}, None


def generate_episode_descriptions(name, info, episodes):
    payload = json.dumps(
        {{
            "path": os.environ.get("PATH", ""),
            "virtual_env": os.environ.get("VIRTUAL_ENV"),
            "pythonutf8": os.environ.get("PYTHONUTF8"),
            "cwd": os.getcwd(),
        }}
    )
    return [{{"seen": [payload]}}]
""".lstrip()
    )
    return root


def _make_fake_sim_python(venv_dir: Path, *, with_pyvenv_cfg: bool) -> Path:
    bin_dir = venv_dir / "bin"
    bin_dir.mkdir(parents=True)
    if with_pyvenv_cfg:
        (venv_dir / "pyvenv.cfg").write_text("home = /usr/bin\n")
    python_path = bin_dir / "python"
    python_path.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    python_path.chmod(0o755)
    return python_path


def _rmbench_env_cfg(
    rmbench_path: Path,
    sim_python: Path,
    *,
    save_video: bool = False,
    video_dir: Path | None = None,
):
    return OmegaConf.create(
        {
            "env_type": "rmbench",
            "rollout_epoch": 1,
            "max_episode_steps": 4,
            "auto_reset": False,
            "ignore_terminations": False,
            "seed": 0,
            "init_params": {
                "rmbench_path": str(rmbench_path),
                "sim_python": str(sim_python),
                "task_name": "observe_and_pickup",
                "instruction_type": "seen",
            },
            "short_memory": None,
            "video_cfg": {
                "save_video": save_video,
                "video_base_dir": str(video_dir or rmbench_path / "videos"),
                "fps": 4,
            },
        }
    )


def test_env_registry_resolves_rmbench_env():
    from rlinf.envs import EnvRegistry
    from rlinf.envs.sim.rmbench.rmbench_env import RMBenchEnv

    manifest = EnvRegistry.get("rmbench")
    assert manifest.batched is True
    assert manifest.resolve_env_cls() is RMBenchEnv


@pytest.mark.parametrize(
    ("cfg_patch", "ctor_kwargs", "match"),
    [
        ({}, {"num_envs": 2}, "one environment and one worker"),
        ({}, {"total_num_processes": 2}, "one environment and one worker"),
        ({"auto_reset": True}, {}, "auto_reset=false and ignore_terminations=false"),
        (
            {"ignore_terminations": True},
            {},
            "auto_reset=false and ignore_terminations=false",
        ),
        ({"max_episode_steps": 0}, {}, "max_episode_steps > 0"),
        ({"max_episode_steps": -5}, {}, "max_episode_steps > 0"),
        (
            {"max_episode_steps": 600, "max_steps_per_rollout_epoch": 256},
            {},
            "max_steps_per_rollout_epoch >= max_episode_steps",
        ),
        (
            {"short_memory": {"num_frames": 0, "stride": 1, "fps": 15.0}},
            {},
            "short_memory requires",
        ),
        (
            {"short_memory": {"num_frames": 2, "stride": 0, "fps": 15.0}},
            {},
            "short_memory requires",
        ),
        (
            {"short_memory": {"num_frames": 2, "stride": 1, "fps": 0.0}},
            {},
            "short_memory requires",
        ),
    ],
)
def test_rmbench_env_validates_config(tmp_path, cfg_patch, ctor_kwargs, match):
    from rlinf.envs.sim.rmbench.rmbench_env import RMBenchEnv

    rmbench_dir = tmp_path / "RMBench"
    rmbench_dir.mkdir()
    cfg = OmegaConf.merge(_rmbench_env_cfg(rmbench_dir, tmp_path / "python"), cfg_patch)
    kwargs = {
        "num_envs": 1,
        "seed_offset": 0,
        "total_num_processes": 1,
        "worker_info": None,
    }
    kwargs.update(ctor_kwargs)
    with pytest.raises(ValueError, match=match):
        RMBenchEnv(cfg, **kwargs)


def test_rmbench_env_validates_assets(tmp_path):
    from rlinf.envs.sim.rmbench.rmbench_env import RMBenchEnv

    rmbench_dir = tmp_path / "RMBench"
    rmbench_dir.mkdir()
    cfg = _rmbench_env_cfg(rmbench_dir, tmp_path / "python")
    for mkdir_first in (False, True):
        if mkdir_first:
            (rmbench_dir / "assets" / "embodiments" / "aloha-agilex").mkdir(
                parents=True
            )
        with pytest.raises(FileNotFoundError, match="Missing RMBench assets"):
            RMBenchEnv(
                cfg,
                num_envs=1,
                seed_offset=0,
                total_num_processes=1,
                worker_info=None,
            )


@pytest.mark.parametrize("has_pyvenv", [True, False])
def test_rmbench_env_sanitizes_sim_env_and_runs_pipe_ipc(
    tmp_path, monkeypatch, has_pyvenv
):
    import json

    from rlinf.envs.sim.rmbench.rmbench_env import RMBenchEnv

    rmbench_dir = _make_fake_rmbench_checkout(tmp_path / "RMBench")
    sim_venv = tmp_path / "sim_venv"
    sim_python = _make_fake_sim_python(sim_venv, with_pyvenv_cfg=has_pyvenv)

    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path / "openpi_venv"))
    monkeypatch.setenv("PYTHONUTF8", "0")
    monkeypatch.setenv(
        "PATH",
        os.pathsep.join(
            [str(tmp_path / "openpi_venv" / "bin"), os.environ.get("PATH", "")]
        ),
    )

    env = RMBenchEnv(
        _rmbench_env_cfg(rmbench_dir, sim_python),
        num_envs=1,
        seed_offset=0,
        total_num_processes=1,
        worker_info=None,
    )
    try:
        obs, info = env.reset()
        assert info == {}
        assert isinstance(obs["main_images"], torch.Tensor)
        assert obs["main_images"].shape == (1, 4, 4, 3)
        assert obs["wrist_images"].shape == (1, 2, 4, 4, 3)
        assert obs["states"].shape == (1, 14)

        child_env = json.loads(obs["task_descriptions"][0])
        assert child_env["path"].split(os.pathsep)[0] == str(sim_python.parent)
        assert child_env["pythonutf8"] == "1"
        assert Path(child_env["cwd"]) == rmbench_dir.resolve()
        assert child_env["virtual_env"] == (str(sim_venv) if has_pyvenv else None)

        # Accepts both torch.Tensor and np.ndarray actions across the Pipe boundary.
        step_obs, reward, terminated, truncated, step_info = env.step(
            torch.zeros((1, 14), dtype=torch.float32)
        )
        assert step_obs["states"].shape == (1, 14)
        assert torch.equal(reward, torch.zeros(1))
        assert not terminated.item() and not truncated.item() and step_info == {}

        obs_list, rewards, terminations, truncations, infos = env.chunk_step(
            np.zeros((1, 3, 14), dtype=np.float32)
        )
        assert len(obs_list) == 1 and rewards.shape == (1, 3)
        assert not terminations.any()
        assert truncations.tolist() == [[False, False, True]]
        assert infos[-1]["episode"]["episode_len"].item() == 4
        assert not infos[-1]["episode"]["success_once"].item()
    finally:
        env.close()

    assert env._process is None
    env.close()


def test_rmbench_env_works_with_record_video(tmp_path, monkeypatch):
    from rlinf.envs.sim.rmbench.rmbench_env import RMBenchEnv
    from rlinf.envs.wrappers import record_video as record_video_mod
    from rlinf.envs.wrappers.record_video import RecordVideo

    writers = []

    class _FakeVideoWriter:
        def __init__(self, path, fps):
            self.path = Path(path)
            self.fps = fps
            self.frames = []
            self.closed = False

        def append_data(self, frame):
            self.frames.append(frame)

        def close(self):
            self.closed = True
            self.path.write_bytes(b"fake-mp4")

    def _fake_get_writer(path, fps=30, **kwargs):
        del kwargs
        writer = _FakeVideoWriter(path, fps)
        writers.append(writer)
        return writer

    monkeypatch.setattr(record_video_mod.imageio, "get_writer", _fake_get_writer)

    rmbench_dir = _make_fake_rmbench_checkout(tmp_path / "RMBench")
    sim_python = _make_fake_sim_python(tmp_path / "sim_venv", with_pyvenv_cfg=True)
    video_dir = tmp_path / "videos"
    cfg = _rmbench_env_cfg(
        rmbench_dir, sim_python, save_video=True, video_dir=video_dir
    )
    env = RecordVideo(
        RMBenchEnv(
            cfg, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=None
        ),
        cfg.video_cfg,
    )
    try:
        env.reset()
        env.chunk_step(np.zeros((1, 4, 14), dtype=np.float32))
        env.flush_video()
    finally:
        env.close()

    mp4_path = video_dir / "seed_0" / "0.mp4"
    assert len(writers) == 1
    assert writers[0].path == mp4_path
    assert writers[0].fps == 4
    assert len(writers[0].frames) == 5
    assert writers[0].closed
    assert mp4_path.is_file() and mp4_path.stat().st_size > 0


def test_rmbench_env_reports_exit_code_on_startup_and_request_crash(tmp_path):
    from rlinf.envs.sim.rmbench.rmbench_env import RMBenchEnv

    rmbench_dir = _make_fake_rmbench_checkout(tmp_path / "RMBench")

    # 1. Startup failure surfaces child exit code immediately in __init__.
    broken_python = tmp_path / "broken_venv" / "bin" / "python"
    broken_python.parent.mkdir(parents=True)
    broken_python.write_text("#!/bin/sh\nexit 42\n")
    broken_python.chmod(0o755)
    with pytest.raises(RuntimeError, match="during startup .*exit code 42"):
        RMBenchEnv(
            _rmbench_env_cfg(rmbench_dir, broken_python),
            num_envs=1,
            seed_offset=0,
            total_num_processes=1,
            worker_info=None,
        )

    # 2. Crash during reset() reaps the worker and surfaces its exit code.
    crash_dir = _make_fake_rmbench_checkout(
        tmp_path / "RMBenchCrash", crash_exit_code=17
    )
    sim_python = _make_fake_sim_python(tmp_path / "sim_venv", with_pyvenv_cfg=True)
    env = RMBenchEnv(
        _rmbench_env_cfg(crash_dir, sim_python),
        num_envs=1,
        seed_offset=0,
        total_num_processes=1,
        worker_info=None,
    )
    with pytest.raises(RuntimeError, match="during 'reset' .*exit code 17"):
        env.reset()
    assert env._process is None


@pytest.mark.parametrize("worker_exits_early", [False, True])
def test_rmbench_env_close_terminates_process_group(
    tmp_path, monkeypatch, worker_exits_early
):
    from rlinf.envs.sim.rmbench.rmbench_env import RMBenchEnv

    rmbench_dir = _make_fake_rmbench_checkout(tmp_path / "RMBench")
    pid_file = tmp_path / "grandchild.pid"
    term_file = tmp_path / "grandchild.term"
    pid_tmp = tmp_path / "grandchild.pid.tmp"
    grandchild_code = (
        "import os, signal, sys, time; "
        f"signal.signal(signal.SIGTERM, lambda *_: (open({str(term_file)!r}, 'w').write('term'), sys.exit(0))); "
        f"open({str(pid_tmp)!r}, 'w').write(str(os.getpid())); "
        f"os.replace({str(pid_tmp)!r}, {str(pid_file)!r}); "
        "time.sleep(30)"
    )
    worker_body = "conn.recv()" if worker_exits_early else "time.sleep(30)"
    worker_script = tmp_path / "pg_worker.py"
    worker_script.write_text(
        f"""
from multiprocessing.connection import Connection
import os
import subprocess
import sys
import time

child = subprocess.Popen([sys.executable, "-c", {grandchild_code!r}])
deadline = time.monotonic() + 5.0
while not os.path.exists({str(pid_file)!r}) and time.monotonic() < deadline:
    time.sleep(0.01)
with Connection(int(sys.argv[3])) as conn:
    conn.send("ready")
    try:
        {worker_body}
    except EOFError:
        pass
""".lstrip()
    )
    fake_python = tmp_path / "pg_venv" / "bin" / "python"
    fake_python.parent.mkdir(parents=True)
    fake_python.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(worker_script))} "$@"\n'
    )
    fake_python.chmod(0o755)

    monkeypatch.setattr(RMBenchEnv, "_CLOSE_WAIT_TIMEOUT", 0.2)
    monkeypatch.setattr(RMBenchEnv, "_GROUP_CLEANUP_TIMEOUT", 0.5)
    env = RMBenchEnv(
        _rmbench_env_cfg(rmbench_dir, fake_python),
        num_envs=1,
        seed_offset=0,
        total_num_processes=1,
        worker_info=None,
    )
    grandchild_pid = int(pid_file.read_text().strip())
    env.close()
    assert env._process is None
    assert term_file.read_text() == "term"
    # On Linux containers whose PID 1 does not reap zombies immediately, a
    # terminated reparented grandchild may briefly show State: Z in /proc.
    try:
        os.kill(grandchild_pid, 0)
    except ProcessLookupError:
        pass
    else:
        status_path = Path(f"/proc/{grandchild_pid}/status")
        assert status_path.is_file() and "State:\tZ" in status_path.read_text()


def test_rmbench_training_and_eval_configs_compose(monkeypatch):
    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("REPO_PATH", str(root))
    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/sft"))

    with initialize_config_dir(
        config_dir=str(root / "examples/sft/config"), version_base=None
    ):
        sft_cfg = compose(config_name="rmbench_sft_openpi_pi05")
    OmegaConf.resolve(sft_cfg)
    assert sft_cfg.runner.task_type == "sft"
    assert sft_cfg.runner.max_steps == 11642
    assert sft_cfg.runner.save_interval == 2329
    assert sft_cfg.actor.model.openpi.config_name == "pi05_rmbench"
    assert sft_cfg.actor.model.openpi.short_memory is True
    assert sft_cfg.data.short_memory.num_frames == 8
    assert sft_cfg.data.short_memory.stride == 53

    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/embodiment"))
    with initialize_config_dir(
        config_dir=str(root / "evaluations/rmbench"), version_base=None
    ):
        eval_cfg = compose(config_name="rmbench_openpi_pi05_eval")
    OmegaConf.resolve(eval_cfg)
    assert eval_cfg.runner.task_type == "embodied_eval"
    assert eval_cfg.env.eval.env_type == "rmbench"
    assert not eval_cfg.env.eval.auto_reset
    assert not eval_cfg.env.eval.ignore_terminations
    assert (
        eval_cfg.env.eval.max_steps_per_rollout_epoch
        >= eval_cfg.env.eval.max_episode_steps
    )
    assert (
        eval_cfg.env.eval.max_steps_per_rollout_epoch
        % eval_cfg.rollout.model.num_action_chunks
        == 0
    )
    assert eval_cfg.rollout.model.openpi.config_name == "pi05_rmbench"
    assert eval_cfg.rollout.model.model_path.endswith("global_step_11642")


@pytest.mark.parametrize(
    ("recipe", "env_type", "chunk_size"),
    [
        ("robodojo_put_bottles_into_dustbin_ppo_openpi_pi05", "robodojo", 50),
        ("robolab_banana_in_bowl_ppo_openpi_pi05", "robolab", 15),
    ],
)
def test_robodojo_and_robolab_training_recipes_compose(
    recipe, env_type, chunk_size, monkeypatch
):
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("REPO_PATH", str(root))
    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/embodiment"))
    config_dir = root / "examples/embodiment/config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name=recipe)
    OmegaConf.resolve(cfg)

    assert cfg.env.train.env_type == env_type
    assert cfg.env.train.auto_reset
    assert not cfg.env.train.enable_offload
    assert cfg.actor.model.num_action_chunks == chunk_size
    if env_type == "robolab":
        assert cfg.actor.model.openpi_data.norm_stats_path.endswith(
            "assets/droid/norm_stats.json"
        )
    samples = (
        cfg.env.train.total_num_envs
        * cfg.env.train.rollout_epoch
        * (cfg.env.train.max_steps_per_rollout_epoch // chunk_size)
    )
    assert samples % cfg.actor.global_batch_size == 0


def test_robolab_chunk_exposes_terminal_data_and_execution_mask(monkeypatch):
    from types import SimpleNamespace

    from rlinf.envs.sim.robolab.robolab_env import RoboLabEnv

    def _robolab_obs(num_envs: int) -> dict:
        return {
            "main_images": np.zeros((num_envs, 8, 8, 3), dtype=np.uint8),
            "wrist_images": np.zeros((num_envs, 8, 8, 3), dtype=np.uint8),
            "states": np.zeros((num_envs, 8), dtype=np.float32),
            "task_descriptions": ["put the banana in the bowl"] * num_envs,
            "active_mask": np.ones(num_envs, dtype=bool),
        }

    env = object.__new__(RoboLabEnv)
    env.num_envs = 2
    env._closed = True
    env.cfg = OmegaConf.create({"video_cfg": {"save_video": False}, "is_eval": False})
    terminal_obs = _robolab_obs(2)
    reset_obs = _robolab_obs(2)
    reset_obs["states"][0, 0] = 1

    result = {
        "observation": reset_obs,
        "final_observation": terminal_obs,
        "final_mask": np.array([True, False]),
        "executed_steps": np.array([2, 3]),
        "rewards": np.array([[0, 1, 0], [0, 0, 0]], dtype=np.float32),
        "terminations": np.array(
            [[False, False, True], [False, False, False]], dtype=bool
        ),
        "truncations": np.zeros((2, 3), dtype=bool),
        "episode": {
            "success_once": np.array([1, 0], dtype=np.float32),
            "return": np.array([1, 0], dtype=np.float32),
            "episode_len": np.array([2, 3], dtype=np.float32),
            "reward": np.array([0.5, 0], dtype=np.float32),
        },
    }
    # Simulate Ray Plasma read-only NumPy deserialization.
    for value in (
        result["final_mask"],
        result["executed_steps"],
        result["rewards"],
        result["terminations"],
        result["truncations"],
        *result["episode"].values(),
    ):
        value.setflags(write=False)

    class RemoteChunkStep:
        def remote(self, actions, collect_frames=False):
            del actions, collect_frames
            return result

    env._process = SimpleNamespace(chunk_step=RemoteChunkStep())
    monkeypatch.setattr(
        "rlinf.envs.sim.robolab.robolab_env.ray.get", lambda value: value
    )

    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        observations, rewards, terminations, truncations, infos = env.chunk_step(
            np.zeros((2, 3, 8), dtype=np.float32)
        )

    assert not [w for w in caught if "not writable" in str(w.message)]

    assert len(observations) == len(infos) == 1
    assert rewards.shape == terminations.shape == truncations.shape == (2, 3)
    assert infos[0]["valid_action_mask"].tolist() == [
        [True, True, False],
        [True, True, True],
    ]
    assert infos[0]["_final_observation"].tolist() == [True, False]
    assert infos[0]["final_info"]["episode"]["return"].tolist() == [1, 0]
    assert observations[0]["states"][0, 0].item() == 1
    assert infos[0]["final_observation"]["states"][0, 0].item() == 0

    # Eval envs must still emit valid_action_mask so CollectEpisode stays aligned.
    env.cfg.is_eval = True
    _, _, _, _, eval_infos = env.chunk_step(np.zeros((2, 3, 8), dtype=np.float32))
    assert eval_infos[0]["valid_action_mask"].tolist() == [
        [True, True, False],
        [True, True, True],
    ]


def test_robolab_process_done_flags_and_partial_reset_contract():
    from types import SimpleNamespace

    from rlinf.envs.sim.robolab.robolab_process import RoboLabProcess

    process_cls = RoboLabProcess.__ray_metadata__.modified_class

    def _raw_obs(value: float) -> dict:
        return {
            "image_obs": {
                "over_shoulder_left_camera": torch.full(
                    (1, 4, 4, 3), int(value), dtype=torch.uint8
                ),
                "wrist_cam": torch.zeros((1, 4, 4, 3), dtype=torch.uint8),
            },
            "proprio_obs": {
                "arm_joint_pos": torch.full((1, 7), value, dtype=torch.float32),
                "gripper_pos": torch.zeros((1, 1), dtype=torch.float32),
            },
        }

    def _make_process(
        *, auto_reset: bool, max_steps: int | None, finish_on_step: int | None
    ):
        events: list[tuple[str, Any]] = []
        step_counter = {"n": 0}

        class FakeRecorder:
            def export_episodes(self, env_ids=None):
                events.append(("export_episodes", list(env_ids)))

            def set_episode_index(self, episode_index, env_ids=None):
                events.append(("set_episode_index", episode_index, list(env_ids)))

        class FakeEnv:
            device = torch.device("cpu")

            def __init__(self):
                self._frozen_envs = torch.zeros(1, dtype=torch.bool)
                self._pre_step_frozen = torch.zeros(1, dtype=torch.bool)
                self._env_results = {}
                self._env_term_step = {}
                self._has_stepped = True
                self.recorder_manager = FakeRecorder()

            @property
            def active_env_ids(self):
                return (~self._frozen_envs).nonzero(as_tuple=False).squeeze(-1).tolist()

            def step(self, action):
                del action
                step_counter["n"] += 1
                if finish_on_step is not None and step_counter["n"] == finish_on_step:
                    self._frozen_envs[0] = True
                    self._env_results[0] = True
                return _raw_obs(float(step_counter["n"])), None, None, None, {}

            def get_env_results(self):
                return [
                    {
                        "env_id": 0,
                        "success": self._env_results.get(0),
                        "step": step_counter["n"],
                    }
                ]

            def reset(self, seed=None, env_ids=None):
                del seed
                assert not self._has_stepped
                events.append(("env.reset", env_ids.tolist()))
                return _raw_obs(99.0), {}

        proc = object.__new__(process_cls)
        proc.env = FakeEnv()
        proc._image_tools = SimpleNamespace(resize_with_pad=lambda img, h, w: img)
        proc._end_episode = lambda env: events.append(("end_episode", None))
        proc._get_current_subtask_info = lambda env, env_id=0: {"score": 0.5}
        proc.enable_subtask = False
        proc.prompt = "pick"
        proc.timeline = SimpleNamespace(is_playing=lambda: True)
        proc.kit_app = SimpleNamespace(update=lambda: None)
        proc.num_envs = 1
        proc.max_steps = max_steps
        proc.auto_reset = auto_reset
        proc.steps = np.zeros(1, dtype=np.int32)
        proc.finished = np.zeros(1, dtype=bool)
        proc.success = np.zeros(1, dtype=np.float32)
        proc.score = np.zeros(1, dtype=np.float32)
        proc.episode_indices = np.arange(1, dtype=np.int64)
        proc.last_obs = _raw_obs(0.0)
        proc.episode_open = True
        return proc, events

    # Eval (auto_reset=False): done appears once at finishing step, not duplicated at -1,
    # and no final_observation/final_mask is emitted (avoiding double-pack and duplicate video frames).
    eval_proc, _ = _make_process(auto_reset=False, max_steps=10, finish_on_step=2)
    pack_calls = {"n": 0}
    orig_pack = eval_proc._pack_obs

    def _counting_pack(*args, **kwargs):
        pack_calls["n"] += 1
        return orig_pack(*args, **kwargs)

    eval_proc._pack_obs = _counting_pack
    eval_res = eval_proc.chunk_step(np.zeros((1, 4, 8), dtype=np.float32))
    assert eval_res["terminations"].tolist() == [[False, True, False, False]]
    assert not eval_res["truncations"].any()
    assert eval_res["final_observation"] is None
    assert eval_res["final_mask"] is None
    assert pack_calls["n"] == 1

    # Training (auto_reset=True) timeout: done stays on the real finishing step,
    # recorder exports before reset, public env.reset(env_ids=...) supplies fresh
    # post-reset obs, and episode index advances after.
    train_proc, events = _make_process(
        auto_reset=True, max_steps=2, finish_on_step=None
    )
    train_res = train_proc.chunk_step(np.zeros((1, 4, 8), dtype=np.float32))
    assert not train_res["terminations"].any()
    assert train_res["truncations"].tolist() == [[False, True, False, False]]
    assert train_res["observation"]["states"][0, 0].item() == 99.0
    assert train_res["final_observation"]["states"][0, 0].item() == 2.0
    assert events == [
        ("export_episodes", [0]),
        ("env.reset", [0]),
        ("set_episode_index", 1, [0]),
    ]

    # Training (auto_reset=True) mid-chunk success keeps rewards and terminations on the real step.
    train_success_proc, _ = _make_process(
        auto_reset=True, max_steps=10, finish_on_step=2
    )
    train_success_res = train_success_proc.chunk_step(
        np.zeros((1, 4, 8), dtype=np.float32)
    )
    assert train_success_res["rewards"].tolist() == [[0.0, 1.0, 0.0, 0.0]]
    assert train_success_res["terminations"].tolist() == [[False, True, False, False]]
    assert not train_success_res["truncations"].any()

    # Multi-env mid-chunk timeout: slot 0 times out at step 2 while slot 1 stays active to step 4.
    # Slot 0 is frozen immediately and final_observation keeps its step-2 snapshot, not step-4 obs.
    def _multi_raw_obs(values: list[float]) -> dict:
        return {
            "image_obs": {
                "over_shoulder_left_camera": torch.stack(
                    [torch.full((4, 4, 3), int(v), dtype=torch.uint8) for v in values]
                ),
                "wrist_cam": torch.zeros((len(values), 4, 4, 3), dtype=torch.uint8),
            },
            "proprio_obs": {
                "arm_joint_pos": torch.stack(
                    [torch.full((7,), v, dtype=torch.float32) for v in values]
                ),
                "gripper_pos": torch.zeros((len(values), 1), dtype=torch.float32),
            },
        }

    frozen_during_steps: list[list[bool]] = []
    multi_step = {"n": 0}

    class MultiFakeEnv:
        device = torch.device("cpu")

        def __init__(self):
            self._frozen_envs = torch.zeros(2, dtype=torch.bool)
            self._pre_step_frozen = torch.zeros(2, dtype=torch.bool)
            self._env_results = {}
            self._env_term_step = {}
            self._has_stepped = True
            self.recorder_manager = None

        @property
        def active_env_ids(self):
            return (~self._frozen_envs).nonzero(as_tuple=False).squeeze(-1).tolist()

        def step(self, action):
            del action
            multi_step["n"] += 1
            frozen_during_steps.append(self._frozen_envs.tolist())
            # Overwrite both slots every step to confirm slot 0's snapshot came from step 2.
            val = float(multi_step["n"])
            return _multi_raw_obs([val * 10.0, val]), None, None, None, {}

        def get_env_results(self):
            return [
                {"env_id": i, "success": None, "step": multi_step["n"]}
                for i in range(2)
            ]

        def reset(self, seed=None, env_ids=None):
            del seed, env_ids
            return _multi_raw_obs([99.0, float(multi_step["n"])]), {}

    multi_proc = object.__new__(process_cls)
    multi_proc.env = MultiFakeEnv()
    multi_proc._image_tools = SimpleNamespace(resize_with_pad=lambda img, h, w: img)
    multi_proc._end_episode = lambda env: None
    multi_proc._get_current_subtask_info = lambda env, env_id=0: {"score": 0.5}
    multi_proc.enable_subtask = False
    multi_proc.prompt = "pick"
    multi_proc.timeline = SimpleNamespace(is_playing=lambda: True)
    multi_proc.kit_app = SimpleNamespace(update=lambda: None)
    multi_proc.num_envs = 2
    multi_proc.max_steps = 4
    multi_proc.auto_reset = True
    multi_proc.steps = np.array([2, 0], dtype=np.int32)
    multi_proc.finished = np.zeros(2, dtype=bool)
    multi_proc.success = np.zeros(2, dtype=np.float32)
    multi_proc.score = np.zeros(2, dtype=np.float32)
    multi_proc.episode_indices = np.arange(2, dtype=np.int64)
    multi_proc.last_obs = _multi_raw_obs([0.0, 0.0])
    multi_proc.episode_open = True

    multi_res = multi_proc.chunk_step(np.zeros((2, 3, 8), dtype=np.float32))
    # Slot 0 hit max_steps=4 at sub-step 2, so sub-step 3 saw slot 0 frozen.
    assert frozen_during_steps == [[False, False], [False, False], [True, False]]
    assert multi_res["final_mask"].tolist() == [True, False]
    assert multi_res["final_observation"]["states"][0, 0].item() == 20.0
    assert multi_res["observation"]["states"][0, 0].item() == 99.0
    assert multi_res["observation"]["states"][1, 0].item() == 3.0


def test_hetero_model_envs_config_validation(monkeypatch):
    from pathlib import Path

    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict

    from rlinf.config import validate_model_envs

    root = Path(__file__).resolve().parents[2]
    config_dir = root / "examples/embodiment/config"
    monkeypatch.setenv("EMBODIED_PATH", str(config_dir.parent))
    monkeypatch.setenv("REPO_PATH", str(root))
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name="libero_robodojo_robolab_ppo_openpi_pi05")

    validate_model_envs(cfg, cfg.actor.model)
    validate_env_policy_fields(cfg, cfg.actor.model)
    resolve_env_mode_cfg(cfg.env.train, "env.train", env_world_size=3)
    train_layout = EnvLayout(cfg.env.train, 3, "env.train")
    validate_env_training_cfg(
        cfg,
        train_layout,
        stage_num=cfg.rollout.pipeline_stage_num,
        actor_world_size=1,
    )
    validate_eval_env_cfg(
        cfg,
        env_world_size=3,
        stage_num=cfg.rollout.pipeline_stage_num,
        num_action_chunks=cfg.actor.model.num_action_chunks,
    )
    assert cfg.actor.model.model_path == cfg.rollout.model.model_path
    assert list(cfg.env.train.envs) == ["libero", "robodojo", "robolab"]
    assert list(cfg.actor.model.envs) == ["libero", "robodojo", "robolab"]

    # Unknown env key under model.envs is rejected.
    unknown_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    with open_dict(unknown_cfg):
        unknown_cfg.actor.model.envs.missing = {
            "config_name": "pi05_libero",
            "action_dim": 7,
        }
    with pytest.raises(AssertionError, match=r"model\.envs\.missing must name"):
        validate_model_envs(unknown_cfg, unknown_cfg.actor.model)

    # Multi-env model.envs under NFT is rejected at config validation.
    nft_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    with open_dict(nft_cfg):
        nft_cfg.algorithm.loss_type = "embodied_nft"
    with pytest.raises(AssertionError, match="NFT training requires"):
        validate_model_envs(nft_cfg, nft_cfg.actor.model)

    # OpenPI eval and cfg tasks also support model.envs.
    for ok_task in ("eval", "cfg"):
        task_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        with open_dict(task_cfg):
            task_cfg.actor.model.openpi.task = ok_task
        validate_model_envs(task_cfg, task_cfg.actor.model)

    # Unsupported OpenPI tasks, short_memory=True, and unknown keys fail fast.
    for bad_task in ("dagger", "dsrl", "sft", None):
        bad_task_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        with open_dict(bad_task_cfg):
            bad_task_cfg.actor.model.openpi.task = bad_task
        with pytest.raises(AssertionError, match="OpenPI task 'rl', 'eval', or 'cfg'"):
            validate_model_envs(bad_task_cfg, bad_task_cfg.actor.model)

    short_mem_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    with open_dict(short_mem_cfg):
        short_mem_cfg.actor.model.openpi.short_memory = True
    with pytest.raises(AssertionError, match=r"openpi\.short_memory=True"):
        validate_model_envs(short_mem_cfg, short_mem_cfg.actor.model)

    typo_key_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    with open_dict(typo_key_cfg):
        typo_key_cfg.actor.model.envs.libero.norm_stat_path = "/tmp/stats.json"
    with pytest.raises(AssertionError, match="norm_stat_path"):
        validate_model_envs(typo_key_cfg, typo_key_cfg.actor.model)

    # only_eval validates model.envs strictly against env.eval.envs, not unused env.train.envs.
    only_eval_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    with open_dict(only_eval_cfg):
        only_eval_cfg.runner.only_eval = True
        del only_eval_cfg.env.eval.envs["robolab"]
    with pytest.raises(AssertionError, match=r"env\.eval\.envs"):
        validate_model_envs(only_eval_cfg, only_eval_cfg.actor.model)

    # Models that have not registered per-env validation fail fast.
    unsupported_cfg = OmegaConf.create(
        {
            "env": {"train": _hetero_mode(libero=_env("libero", 2))},
            "actor": {
                "model": {
                    "model_type": "openvla",
                    "envs": {"libero": {"action_dim": 7}},
                }
            },
        }
    )
    with pytest.raises(ValueError, match="not supported by model_type='openvla'"):
        validate_model_envs(unsupported_cfg, unsupported_cfg.actor.model)


@pytest.mark.parametrize(
    ("config_name", "env_type"),
    [
        ("robodojo_put_bottles_into_dustbin_ppo_openpi_pi05", "robodojo"),
        ("robolab_banana_in_bowl_ppo_openpi_pi05", "robolab"),
    ],
)
def test_robodojo_and_robolab_reject_enable_offload(monkeypatch, config_name, env_type):
    from pathlib import Path
    from types import SimpleNamespace

    from hydra import compose, initialize_config_dir

    import rlinf.config as config_module

    root = Path(__file__).resolve().parents[2]
    config_dir = root / "examples/embodiment/config"
    monkeypatch.setenv("EMBODIED_PATH", str(config_dir.parent))
    monkeypatch.setenv("REPO_PATH", str(root))
    monkeypatch.setattr(config_module, "Cluster", lambda: None)
    monkeypatch.setattr(
        config_module,
        "EmbodiedComponentPlacement",
        lambda _cfg, _cluster: SimpleNamespace(get_world_size=lambda _name: 1),
    )
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name=config_name)

    validate_embodied_cfg(cfg)

    train_offload_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    train_offload_cfg.env.train.enable_offload = True
    with pytest.raises(
        AssertionError, match=f"enable_offload must be false for {env_type}"
    ):
        validate_embodied_cfg(train_offload_cfg)

    eval_offload_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    eval_offload_cfg.env.eval.enable_offload = True
    with pytest.raises(
        AssertionError, match=f"enable_offload must be false for {env_type}"
    ):
        validate_embodied_cfg(eval_offload_cfg)


def test_host_capabilities_probe_graphics_numa_and_doctor(tmp_path):
    from rlinf.envs import HostCapabilities
    from rlinf.envs.install.installer import EnvInstaller

    assert HostCapabilities.parse_cpu_list("0-3,8,10-11") == (0, 1, 2, 3, 8, 10, 11)
    assert HostCapabilities.parse_cpu_list("") == ()

    # NUMA probing filters each node's cpulist by the process affinity mask.
    node_root = tmp_path / "sys_node"
    (node_root / "node0").mkdir(parents=True)
    (node_root / "node1").mkdir(parents=True)
    (node_root / "node0" / "cpulist").write_text("0-3\n", encoding="utf-8")
    (node_root / "node1" / "cpulist").write_text("4-7\n", encoding="utf-8")
    assert HostCapabilities._probe_numa_cpus((0, 1, 4, 5), node_root=node_root) == (
        (0, 1),
        (4, 5),
    )
    assert HostCapabilities._probe_numa_cpus((0, 1), node_root=node_root) == ((0, 1),)

    # Graphics classification: NVIDIA devices and DRM VGA/3D controllers count
    # as hardware graphics; AMD CDNA compute-only (0x038000) and Ascend/empty do not.
    drm_cdna = tmp_path / "drm_cdna"
    (drm_cdna / "renderD128" / "device").mkdir(parents=True)
    (drm_cdna / "renderD128" / "device" / "class").write_text(
        "0x038000\n", encoding="utf-8"
    )
    assert (
        HostCapabilities._probe_has_hardware_graphics(
            "Linux",
            ("/dev/dri/renderD128",),
            dev_root=tmp_path / "empty_dev",
            drm_sys_root=drm_cdna,
        )
        is False
    )

    drm_vga = tmp_path / "drm_vga"
    (drm_vga / "renderD128" / "device").mkdir(parents=True)
    (drm_vga / "renderD128" / "device" / "class").write_text(
        "0x030000\n", encoding="utf-8"
    )
    assert (
        HostCapabilities._probe_has_hardware_graphics(
            "Linux",
            ("/dev/dri/renderD128",),
            dev_root=tmp_path / "empty_dev",
            drm_sys_root=drm_vga,
        )
        is True
    )

    drm_3d = tmp_path / "drm_3d"
    (drm_3d / "renderD128" / "device").mkdir(parents=True)
    (drm_3d / "renderD128" / "device" / "class").write_text(
        "0x030200\n", encoding="utf-8"
    )
    assert (
        HostCapabilities._probe_has_hardware_graphics(
            "Linux",
            ("/dev/dri/renderD128",),
            dev_root=tmp_path / "empty_dev",
            drm_sys_root=drm_3d,
        )
        is True
    )

    nv_dev = tmp_path / "nv_dev"
    nv_dev.mkdir()
    (nv_dev / "nvidiactl").write_text("", encoding="utf-8")
    (nv_dev / "nvidia0").write_text("", encoding="utf-8")
    # Graphics-enabled NVIDIA containers and bare-metal hosts count as hardware graphics.
    for nv_env in (
        {},
        {"NVIDIA_DRIVER_CAPABILITIES": "all"},
        {"NVIDIA_DRIVER_CAPABILITIES": "compute,utility,graphics"},
    ):
        assert (
            HostCapabilities._probe_has_hardware_graphics(
                "Linux",
                (),
                dev_root=nv_dev,
                drm_sys_root=tmp_path / "no_drm",
                environ=nv_env,
            )
            is True
        )
    # Compute-only NVIDIA containers lack graphics libraries and must fall back.
    assert (
        HostCapabilities._probe_has_hardware_graphics(
            "Linux",
            (),
            dev_root=nv_dev,
            drm_sys_root=tmp_path / "no_drm",
            environ={"NVIDIA_DRIVER_CAPABILITIES": "compute,utility"},
        )
        is False
    )
    assert HostCapabilities._probe_has_hardware_graphics("Darwin", ()) is True

    # Software Vulkan ICD lookup picks lavapipe JSON manifests.
    icd_dir = tmp_path / "icd.d"
    icd_dir.mkdir()
    (icd_dir / "radeon_icd.x86_64.json").write_text("{}", encoding="utf-8")
    lvp = icd_dir / "lvp_icd.x86_64.json"
    lvp.write_text("{}", encoding="utf-8")
    assert HostCapabilities._probe_software_vulkan_icd(
        "x86_64", icd_dirs=(icd_dir,)
    ) == str(lvp)

    # Probe caching and EnvInstaller doctor formatting stay consistent.
    HostCapabilities.clear_cache()
    caps = HostCapabilities.probe()
    assert caps is HostCapabilities.probe()
    assert caps.cpu_count >= 1
    assert len(caps.available_cpus) >= 1
    assert caps.numa_nodes == max(1, len(caps.numa_cpus))
    HostCapabilities.clear_cache()

    installer = EnvInstaller(tmp_path / ".rlinf")
    facts = installer.probe_host(env_dir=tmp_path / ".rlinf")
    assert facts.capabilities is not None
    report = installer.render_doctor("shell")
    assert "Compute:" in report
    assert "Graphics:" in report


def test_maniskill_configure_software_render_compute_only_vs_hardware_gpu(
    tmp_path, monkeypatch
):
    import os

    from rlinf.envs.host import HostCapabilities
    from rlinf.envs.sim.maniskill.utils import configure_software_render

    monkeypatch.delenv("VK_ICD_FILENAMES", raising=False)
    monkeypatch.delenv("VK_DRIVER_FILES", raising=False)
    monkeypatch.delenv("LP_NUM_THREADS", raising=False)
    monkeypatch.delenv("RLINF_MANAGED_LP_NUM_THREADS", raising=False)
    monkeypatch.delenv("MESA_SHADER_CACHE_DIR", raising=False)

    hw_host = HostCapabilities(
        os_name="Linux",
        arch="x86_64",
        kernel="6.8.0",
        cpu_count=64,
        available_cpus=tuple(range(64)),
        numa_cpus=(tuple(range(64)),),
        total_memory_mb=131072,
        has_kvm_rw=False,
        render_nodes=("/dev/dri/renderD128",),
        has_hardware_graphics=True,
        software_vulkan_icd="/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
        has_osmesa=True,
        default_shader_cache_dir=str(tmp_path / "cache_hw"),
    )
    hw_args = {"id": "PickCube-v1", "render_mode": "all"}
    assert configure_software_render(hw_args, save_video=False, host=hw_host) == {}
    assert hw_args["render_mode"] == "all"
    assert "VK_ICD_FILENAMES" not in os.environ

    # Compute-only GPU host with ROCm radeon_icd already exported: override with
    # lavapipe, create shader cache dir, cap LP_NUM_THREADS, and drop render_mode.
    monkeypatch.setenv("VK_ICD_FILENAMES", "/opt/rocm/share/vulkan/radeon_icd.json")
    cache_dir = tmp_path / "mesa_cache"
    soft_host = HostCapabilities(
        os_name="Linux",
        arch="x86_64",
        kernel="6.8.0",
        cpu_count=160,
        available_cpus=tuple(range(160)),
        numa_cpus=(tuple(range(80)), tuple(range(80, 160))),
        total_memory_mb=262144,
        has_kvm_rw=False,
        render_nodes=("/dev/dri/renderD128",),
        has_hardware_graphics=False,
        software_vulkan_icd="/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
        has_osmesa=True,
        default_shader_cache_dir=str(cache_dir),
    )
    soft_args = {"id": "PickCube-v1", "render_mode": "all"}
    applied = configure_software_render(
        soft_args,
        save_video=False,
        total_num_processes=32,
        host=soft_host,
    )
    assert applied["VK_ICD_FILENAMES"] == "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
    assert applied["VK_DRIVER_FILES"] == "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
    assert applied["LP_NUM_THREADS"] == "3"
    assert applied["MESA_SHADER_CACHE_DIR"] == str(cache_dir)
    assert cache_dir.is_dir()
    assert soft_args["render_backend"] == "pci:0000:00:00.0"
    assert soft_args["render_mode"] is None

    # Explicit pci:... or "none" render_backend is preserved.
    explicit_pci = {"id": "PickCube-v1", "render_backend": "pci:0000:c1:00.0"}
    configure_software_render(explicit_pci, save_video=False, host=soft_host)
    assert explicit_pci["render_backend"] == "pci:0000:c1:00.0"

    # Keeping save_video=True preserves render_mode even under software rendering.
    video_args = {"id": "PickCube-v1", "render_mode": "rgb_array"}
    configure_software_render(video_args, save_video=True, host=soft_host)
    assert video_args["render_mode"] == "rgb_array"

    # Compute-only non-CUDA accelerators (e.g. AMD ROCm where torch.cuda reports
    # available via HIP, or Ascend NPU) cannot run SAPIEN GPU PhysX and must
    # select physx_cpu even when the config leaves sim_backend at auto/gpu.
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    rocm_args = {"id": "PickCube-v1", "sim_backend": "auto"}
    configure_software_render(rocm_args, save_video=False, host=soft_host)
    assert rocm_args["sim_backend"] == "physx_cpu"

    rocm_gpu_args = {"id": "PickCube-v1", "sim_backend": "physx_cuda"}
    configure_software_render(rocm_gpu_args, save_video=False, host=soft_host)
    assert rocm_gpu_args["sim_backend"] == "physx_cpu"

    # Hardware-graphics non-NVIDIA GPUs (e.g. AMD Radeon running ROCm) also
    # require physx_cpu because SAPIEN GPU PhysX is CUDA-only.
    rocm_hw_args = {"id": "PickCube-v1", "sim_backend": "auto"}
    configure_software_render(rocm_hw_args, save_video=False, host=hw_host)
    assert rocm_hw_args["sim_backend"] == "physx_cpu"

    # NVIDIA CUDA hosts with explicit software render_backend activate lavapipe
    # (overriding nvidia_icd.json) while keeping GPU PhysX.
    monkeypatch.setattr(torch.version, "cuda", "12.4")
    monkeypatch.setenv("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/nvidia_icd.json")
    monkeypatch.delenv("VK_DRIVER_FILES", raising=False)
    monkeypatch.delenv("LP_NUM_THREADS", raising=False)
    monkeypatch.delenv("RLINF_MANAGED_LP_NUM_THREADS", raising=False)
    nvidia_soft_args = {
        "id": "PickCube-v1",
        "render_backend": "cpu",
        "sim_backend": "physx_cuda",
    }
    applied_nv_soft = configure_software_render(
        nvidia_soft_args, save_video=False, host=hw_host
    )
    assert (
        applied_nv_soft["VK_ICD_FILENAMES"]
        == "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
    )
    assert (
        os.environ["VK_ICD_FILENAMES"] == "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
    )
    assert nvidia_soft_args["render_backend"] == "pci:0000:00:00.0"
    assert nvidia_soft_args["sim_backend"] == "physx_cuda"


def test_env_worker_bootstrap_step_concurrent_vs_serial_by_policy():
    import threading
    import time
    from types import SimpleNamespace

    class _TimedResetEnv:
        def __init__(self, stage_id: int, barrier: threading.Barrier | None):
            self.stage_id = stage_id
            self.barrier = barrier

        def update_reset_state_ids(self) -> None:
            return None

        def reset(self):
            if self.barrier is not None:
                self.barrier.wait(timeout=2.0)
            else:
                time.sleep(0.05)
            return {"stage": torch.tensor([self.stage_id])}, {}

    def _make_worker(env_type: str, envs: list[_TimedResetEnv]) -> EnvWorker:
        worker = object.__new__(EnvWorker)
        worker.stage_num = len(envs)
        worker.train_num_envs_per_stage = 1
        worker.model_cfg = SimpleNamespace(num_action_chunks=2)
        worker.train_assignment = SimpleNamespace(
            cfg=OmegaConf.create({"env_type": env_type, "auto_reset": False})
        )
        worker.env_list = envs
        worker.enable_offload = False
        worker.train_enable_offload = False
        worker._accelerator_type = EnvWorker.accelerator_type
        worker._timer_metrics = {}
        return worker

    # Concurrent-capable env ("libero") hits the 2-thread barrier simultaneously
    # and returns outputs in stage order.
    barrier = threading.Barrier(2)
    concurrent_worker = _make_worker(
        "libero", [_TimedResetEnv(0, barrier), _TimedResetEnv(1, barrier)]
    )
    outputs = EnvWorker.bootstrap_step.__wrapped__(concurrent_worker)
    assert [int(out.obs["stage"].item()) for out in outputs] == [0, 1]

    # Non-concurrent env ("maniskill") runs stages serially on the calling thread.
    active = 0
    max_active = 0

    class _SerialCheckEnv:
        def __init__(self, stage_id: int):
            self.stage_id = stage_id

        def update_reset_state_ids(self) -> None:
            return None

        def reset(self):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            time.sleep(0.03)
            active -= 1
            return {"stage": torch.tensor([self.stage_id])}, {}

    serial_worker = _make_worker("maniskill", [_SerialCheckEnv(0), _SerialCheckEnv(1)])
    serial_outputs = EnvWorker.bootstrap_step.__wrapped__(serial_worker)
    assert max_active == 1
    assert [int(out.obs["stage"].item()) for out in serial_outputs] == [0, 1]


@pytest.mark.parametrize(
    ("config_name", "expected_overlap"),
    [
        ("libero_spatial_ppo_openpi_pi05", True),
        ("libero_10_ppo_openpi_pi05", True),
        ("libero_spatial_dagger_openpi_lerobot", False),
    ],
)
def test_libero_configs_validate_with_updated_render_and_bootstrap_defaults(
    monkeypatch, config_name, expected_overlap
):
    from pathlib import Path
    from types import SimpleNamespace

    from hydra import compose, initialize_config_dir

    import rlinf.config as config_module

    root = Path(__file__).resolve().parents[2]
    config_dir = root / "examples/embodiment/config"
    monkeypatch.setenv("EMBODIED_PATH", str(config_dir.parent))
    monkeypatch.setenv("REPO_PATH", str(root))
    monkeypatch.setattr(config_module, "Cluster", lambda: None)
    monkeypatch.setattr(
        config_module,
        "EmbodiedComponentPlacement",
        lambda _cfg, _cluster: SimpleNamespace(get_world_size=lambda _name: 4),
    )
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name=config_name)

    validate_embodied_cfg(cfg)
    assert bool(cfg.runner.overlap_env_bootstrap) is expected_overlap


def test_apply_software_render_env_and_sim_policies(tmp_path, monkeypatch):
    import os

    from rlinf.envs import EnvRegistry
    from rlinf.envs.host import HostCapabilities
    from rlinf.envs.process import ProcessConfig

    cache_dir = tmp_path / "mesa_cache"
    soft_host = HostCapabilities(
        os_name="Linux",
        arch="x86_64",
        kernel="6.8.0",
        cpu_count=64,
        available_cpus=tuple(range(64)),
        numa_cpus=(tuple(range(32)), tuple(range(32, 64))),
        total_memory_mb=131072,
        has_kvm_rw=False,
        render_nodes=(),
        has_hardware_graphics=False,
        software_vulkan_icd="/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
        has_osmesa=True,
        default_shader_cache_dir=str(cache_dir),
    )

    # Pre-import calls omit total_local_workers so LP_NUM_THREADS stays unset
    # until env initialization knows the worker pool size.
    preimport_env: dict[str, str] = {}
    applied_pre = ProcessConfig.apply_software_render_env(
        "opengl",
        host=soft_host,
        environ=preimport_env,
    )
    assert applied_pre["MUJOCO_GL"] == "osmesa"
    assert "LP_NUM_THREADS" not in applied_pre
    assert "LP_NUM_THREADS" not in preimport_env

    # Explicit target dict is populated without mutating parent os.environ.
    monkeypatch.delenv("VK_ICD_FILENAMES", raising=False)
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.delenv("LP_NUM_THREADS", raising=False)
    monkeypatch.delenv("RLINF_MANAGED_LP_NUM_THREADS", raising=False)
    child_env: dict[str, str] = {"PATH": "/usr/bin"}
    applied = ProcessConfig.apply_software_render_env(
        "vulkan",
        total_local_workers=1,
        host=soft_host,
        environ=child_env,
    )
    assert applied["VK_ICD_FILENAMES"] == "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
    assert (
        child_env["VK_ICD_FILENAMES"] == "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
    )
    assert applied["LP_NUM_THREADS"] == "8"
    assert child_env["MESA_SHADER_CACHE_DIR"] == str(cache_dir)
    assert cache_dir.is_dir()
    assert "VK_ICD_FILENAMES" not in os.environ

    # Stale EGL defaults in target dict are overridden to OSMesa on compute-only
    # hosts, while explicit process.env_vars and non-EGL backends are preserved.
    gl_env: dict[str, str] = {"MUJOCO_GL": "egl"}
    applied_gl = ProcessConfig.apply_software_render_env(
        "opengl",
        total_local_workers=8,
        host=soft_host,
        environ=gl_env,
    )
    assert applied_gl["MUJOCO_GL"] == "osmesa"
    assert gl_env["MUJOCO_GL"] == "osmesa"
    assert gl_env["PYOPENGL_PLATFORM"] == "osmesa"
    assert applied_gl["LP_NUM_THREADS"] == "7"
    assert "MESA_LOADER_DRIVER_OVERRIDE" not in applied_gl

    # Compute-only GPU with /dev/dri/renderD* (e.g. AMD CDNA) also gets
    # MESA_LOADER_DRIVER_OVERRIDE=kms_swrast so Mesa EGL uses llvmpipe.
    cdna_host = HostCapabilities(
        os_name="Linux",
        arch="x86_64",
        kernel="6.8.0",
        cpu_count=64,
        available_cpus=tuple(range(64)),
        numa_cpus=(tuple(range(64)),),
        total_memory_mb=131072,
        has_kvm_rw=False,
        render_nodes=("/dev/dri/renderD128",),
        has_hardware_graphics=False,
        software_vulkan_icd="/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
        has_osmesa=True,
        default_shader_cache_dir=str(tmp_path / "cdna_cache"),
    )
    cdna_gl_env: dict[str, str] = {}
    applied_cdna = ProcessConfig.apply_software_render_env(
        "opengl",
        total_local_workers=8,
        host=cdna_host,
        environ=cdna_gl_env,
    )
    assert applied_cdna["MESA_LOADER_DRIVER_OVERRIDE"] == "kms_swrast"
    assert cdna_gl_env["MESA_LOADER_DRIVER_OVERRIDE"] == "kms_swrast"

    pinned_gl_env: dict[str, str] = {}
    applied_pinned = ProcessConfig.apply_software_render_env(
        "opengl",
        total_local_workers=8,
        host=soft_host,
        explicit_env={"MUJOCO_GL": "egl"},
        environ=pinned_gl_env,
    )
    assert "MUJOCO_GL" not in applied_pinned

    # Updated EnvConfigPolicy defaults across adapted simulators.
    for env_name in (
        "libero",
        "calvin",
        "metaworld",
        "robocasa",
        "robocasa365",
    ):
        policy = EnvRegistry.get_config_policy(env_name)
        assert policy.supports_concurrent_reset is True, env_name
        assert policy.skip_intermediate_renders_default is True, env_name
    for env_name in ("dexjoco", "habitat"):
        policy = EnvRegistry.get_config_policy(env_name)
        assert policy.supports_concurrent_reset is True, env_name
    for env_name in ("maniskill", "robotwin"):
        policy = EnvRegistry.get_config_policy(env_name)
        assert policy.skip_intermediate_renders_default is True, env_name
        assert policy.supports_concurrent_reset is False, env_name
    assert EnvRegistry.get_config_policy("d4rl").supports_concurrent_reset is False

    # BatchVectorEnv(in_process=True, render_api="opengl") applies software
    # rendering env vars before invoking factories (used by default D4RLEnv).
    from rlinf.envs.vector_env import BatchVectorEnv

    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.delenv("PYOPENGL_PLATFORM", raising=False)
    monkeypatch.delenv("MESA_LOADER_DRIVER_OVERRIDE", raising=False)
    monkeypatch.delenv("MESA_SHADER_CACHE_DIR", raising=False)
    monkeypatch.delenv("LP_NUM_THREADS", raising=False)
    monkeypatch.delenv("RLINF_MANAGED_LP_NUM_THREADS", raising=False)
    seen_env: dict[str, str | None] = {}

    class _ProbeInProcessEnv:
        def __init__(self) -> None:
            seen_env["MUJOCO_GL"] = os.environ.get("MUJOCO_GL")
            seen_env["PYOPENGL_PLATFORM"] = os.environ.get("PYOPENGL_PLATFORM")
            seen_env["MESA_LOADER_DRIVER_OVERRIDE"] = os.environ.get(
                "MESA_LOADER_DRIVER_OVERRIDE"
            )
            seen_env["LP_NUM_THREADS"] = os.environ.get("LP_NUM_THREADS")

        def close(self) -> None:
            return None

    in_proc = BatchVectorEnv(
        [_ProbeInProcessEnv],
        in_process=True,
        total_local_workers=8,
        render_api="opengl",
        host=cdna_host,
    )
    try:
        assert seen_env == {
            "MUJOCO_GL": "osmesa",
            "PYOPENGL_PLATFORM": "osmesa",
            "MESA_LOADER_DRIVER_OVERRIDE": "kms_swrast",
            "LP_NUM_THREADS": "7",
        }
    finally:
        in_proc.close()


def test_robocasa_worker_and_chunk_step_skip_intermediate_renders():
    from types import SimpleNamespace

    from rlinf.envs.sim.robocasa.robocasa_env import RobocasaEnv
    from rlinf.envs.sim.robocasa.utils import RobocasaWorkerEnv

    # RobocasaWorkerEnv toggles only image/depth observables through nested .env wrappers.
    class _Obs:
        def __init__(self) -> None:
            self._enabled = True

    obs_map = {
        "robot0_agentview_left_image": _Obs(),
        "robot0_eye_in_hand_image": _Obs(),
        "robot0_agentview_left_depth": _Obs(),
        "robot0_eef_pos": _Obs(),
    }
    raw_robosuite = SimpleNamespace(_observables=obs_map)
    wrapped = SimpleNamespace(env=raw_robosuite)
    worker = RobocasaWorkerEnv(lambda: wrapped)

    worker.set_camera_rendering(False)
    assert obs_map["robot0_agentview_left_image"]._enabled is False
    assert obs_map["robot0_eye_in_hand_image"]._enabled is False
    assert obs_map["robot0_agentview_left_depth"]._enabled is False
    assert obs_map["robot0_eef_pos"]._enabled is True

    worker.set_camera_rendering(True)
    assert all(o._enabled for o in obs_map.values())

    # RobocasaEnv toggles set_camera_rendering and always re-enables in finally.
    rc_events: list[tuple[str, Any]] = []

    class _FakeRobocasaVec:
        def __init__(self, fail_at: int | None = None) -> None:
            self.fail_at = fail_at
            self.step_count = 0

        def set_camera_rendering(self, enabled: bool) -> None:
            rc_events.append(("render", enabled))

        def call(self, method: str, actions: Any):
            self.step_count += 1
            rc_events.append((method, self.step_count))
            if self.fail_at is not None and self.step_count == self.fail_at:
                raise RuntimeError("boom")
            return [
                (
                    {
                        "robot0_agentview_left_image": np.zeros(
                            (4, 4, 3), dtype=np.uint8
                        ),
                        "robot0_base_to_eef_pos": np.zeros(3, dtype=np.float32),
                    },
                    0.0,
                    False,
                    {"success": False, "ep_meta": {"lang": "close"}},
                )
                for _ in range(len(actions.values))
            ]

    renv = object.__new__(RobocasaEnv)
    renv.cfg = OmegaConf.create(
        {
            "max_episode_steps": 50,
            "image_space": "2views",
            "state_space": "16d",
            "reward_coef": 1.0,
        }
    )
    renv.num_envs = 2
    renv._is_start = False
    renv.auto_reset = False
    renv.ignore_terminations = False
    renv.use_rel_reward = False
    renv.prev_step_reward = np.zeros(2)
    renv.success_once = np.zeros(2, dtype=bool)
    renv.returns = np.zeros(2)
    renv._elapsed_steps = np.zeros(2, dtype=np.int32)
    renv._wrap_obs = lambda raw, _infos: {"wrapped": len(raw)}
    renv.env = _FakeRobocasaVec()
    renv.skip_intermediate_renders = True

    rc_obs, _, _, _, _ = renv.chunk_step(np.zeros((2, 3, 7), dtype=np.float32))
    assert rc_events == [
        ("render", False),
        ("step", 1),
        ("step", 2),
        ("render", True),
        ("step", 3),
    ]
    assert rc_obs == [None, None, {"wrapped": 2}]

    rc_events.clear()
    renv.env = _FakeRobocasaVec(fail_at=2)
    with pytest.raises(RuntimeError, match="boom"):
        renv.chunk_step(np.zeros((2, 3, 7), dtype=np.float32))
    assert rc_events[-1] == ("render", True)


def test_calvin_worker_and_chunk_step_skip_intermediate_renders(monkeypatch):
    pytest.importorskip("calvin_env")
    import os

    from rlinf.envs.host import HostCapabilities
    from rlinf.envs.sim.calvin import benchmark as calvin_benchmark
    from rlinf.envs.sim.calvin.calvin_gym_env import CalvinEnv, _CalvinWorkerEnv

    # On compute-only hosts, make_env disables EGL unless explicitly requested.
    soft_host = HostCapabilities(
        os_name="Linux",
        arch="aarch64",
        kernel="6.8.0",
        cpu_count=8,
        available_cpus=tuple(range(8)),
        numa_cpus=(tuple(range(8)),),
        total_memory_mb=65536,
        has_kvm_rw=False,
        render_nodes=(),
        has_hardware_graphics=False,
        software_vulkan_icd=None,
        has_osmesa=True,
        default_shader_cache_dir="/tmp/shader_cache",
    )
    monkeypatch.setattr(HostCapabilities, "probe", classmethod(lambda cls: soft_host))
    seen_use_egl: list[bool] = []
    monkeypatch.setattr(
        calvin_benchmark.hydra.utils,
        "instantiate",
        lambda _cfg, **kw: seen_use_egl.append(bool(kw["use_egl"])) or object(),
    )
    calvin_benchmark.make_env()
    calvin_benchmark.make_env(use_egl=True)
    assert seen_use_egl == [False, True]

    calls: list[str] = []

    class _FakeCalvin:
        def get_camera_obs(self):
            calls.append("render")
            return {"rgb_static": np.zeros((4, 4, 3), dtype=np.uint8)}, {}

        def step(self, _action):
            rgb, depth = self.get_camera_obs()
            return {"rgb_obs": rgb, "depth_obs": depth}, 0.0, False, {}

        def close(self):
            pass

    calvin_worker = _CalvinWorkerEnv(_FakeCalvin)
    calvin_worker.set_camera_rendering(False)
    obs_off, _, _, _ = calvin_worker.step(np.zeros(7))
    assert obs_off["rgb_obs"] == {}
    assert calls == []

    calvin_worker.set_camera_rendering(True)
    obs_on, _, _, _ = calvin_worker.step(np.zeros(7))
    assert "rgb_static" in obs_on["rgb_obs"]
    assert calls == ["render"]

    calvin_events: list[tuple[str, Any]] = []

    class _FakeCalvinVec:
        def set_camera_rendering(self, enabled: bool) -> None:
            calvin_events.append(("render", enabled))

        def call(self, method: str, actions: Any):
            calvin_events.append((method, len(actions.values)))
            return [
                (
                    {
                        # Match PyBullet TinyRenderer's int64 RGB output.
                        "rgb_obs": {
                            "rgb_static": np.zeros((4, 4, 3), dtype=np.int64),
                            "rgb_gripper": np.zeros((4, 4, 3), dtype=np.int64),
                        },
                        "robot_obs": np.zeros(15, dtype=np.float32),
                    },
                    0.0,
                    False,
                    {"scene_info": {}},
                )
                for _ in range(len(actions.values))
            ]

    cenv = object.__new__(CalvinEnv)
    cenv.cfg = OmegaConf.create(
        {
            "max_episode_steps": 50,
            "reward_coef": 1.0,
            "task_suite_name": "calvin_d",
        }
    )
    cenv.seed_offset = 1
    cenv.num_envs = 2
    cenv.auto_reset = False
    cenv.ignore_terminations = False
    cenv.use_rel_reward = False
    cenv.prev_step_reward = np.zeros(2)
    cenv.success_once = np.zeros(2, dtype=bool)
    cenv.returns = np.zeros(2)
    cenv._elapsed_steps = np.zeros(2, dtype=np.int32)
    cenv.current_task_idx = np.zeros(2, dtype=np.int32)
    cenv.task_descriptions = ["push", "push"]
    cenv._check_subtask_success = lambda _infos: np.zeros(2, dtype=bool)
    cenv._reset_current_task = lambda _s, _infos: None
    cenv.env = _FakeCalvinVec()
    cenv.skip_intermediate_renders = True

    # On compute-only hosts, get_env_fns leaves EGL_VISIBLE_DEVICES unset.
    monkeypatch.delenv("EGL_VISIBLE_DEVICES", raising=False)
    fns = cenv.get_env_fns()
    fns[0]()
    assert "EGL_VISIBLE_DEVICES" not in os.environ

    obs_list, _, _, _, _ = cenv.chunk_step(np.zeros((2, 4, 7), dtype=np.float32))
    assert calvin_events == [
        ("render", False),
        ("step", 2),
        ("step", 2),
        ("step", 2),
        ("render", True),
        ("step", 2),
    ]
    assert obs_list[:3] == [None, None, None]
    assert obs_list[-1] is not None and obs_list[-1]["main_images"].shape == (
        2,
        4,
        4,
        3,
    )
    assert obs_list[-1]["main_images"].dtype == torch.uint8
    assert obs_list[-1]["wrist_images"].dtype == torch.uint8


def test_metaworld_chunk_step_skip_intermediate_renders():
    pytest.importorskip("metaworld")
    from rlinf.envs.sim.metaworld.metaworld_env import MetaWorldEnv

    render_calls = 0

    class _FakeVecEnv:
        def call(self, method: str, actions: Any):
            assert method == "step"
            batch = len(actions.values)
            return [
                (np.zeros(39, dtype=np.float32), 0.0, False, False, {"success": 0.0})
                for _ in range(batch)
            ]

        def render(self):
            nonlocal render_calls
            render_calls += 1
            return [
                np.zeros((8, 8, 3), dtype=np.uint8),
                np.zeros((8, 8, 3), dtype=np.uint8),
            ]

    env = object.__new__(MetaWorldEnv)
    env.cfg = OmegaConf.create({"max_episode_steps": 50, "reward_coef": 1.0})
    env.num_envs = 2
    env.use_async_vector_env = False
    env.auto_reset = False
    env.ignore_terminations = False
    env.use_rel_reward = False
    env.prev_step_reward = np.zeros(2)
    env.success_once = np.zeros(2, dtype=bool)
    env.returns = np.zeros(2)
    env._elapsed_steps = np.zeros(2, dtype=np.int32)
    env.task_descriptions = ["reach", "reach"]
    env.env = _FakeVecEnv()
    env.skip_intermediate_renders = True

    actions = np.zeros((2, 5, 4), dtype=np.float32)
    obs_list, _, _, _, _ = env.chunk_step(actions)
    assert render_calls == 1
    assert obs_list[:4] == [None, None, None, None]
    assert obs_list[-1] is not None and obs_list[-1]["main_images"].shape == (
        2,
        8,
        8,
        3,
    )

    render_calls = 0
    env.skip_intermediate_renders = False
    obs_list_full, _, _, _, _ = env.chunk_step(actions)
    assert render_calls == 5
    assert all(o is not None for o in obs_list_full)


def test_maniskill_chunk_step_skip_intermediate_renders():
    pytest.importorskip("mani_skill")
    from mani_skill.envs.utils.observations import parse_obs_mode_to_struct

    from rlinf.envs.sim.maniskill.maniskill_env import ManiskillEnv

    seen_modes: list[tuple[str, bool]] = []

    class _FakeBaseEnv:
        def __init__(
            self, obs_mode: str = "rgb+state", fail_at: int | None = None
        ) -> None:
            self._obs_mode = obs_mode
            self.obs_mode_struct = parse_obs_mode_to_struct(obs_mode)
            self.device = torch.device("cpu")
            self.num_envs = 2
            self.fail_at = fail_at
            self.calls = 0

        @property
        def unwrapped(self):
            return self

        def step(self, _actions):
            self.calls += 1
            seen_modes.append((self._obs_mode, bool(self.obs_mode_struct.state)))
            # Mirrors ManiSkill BaseEnv._flatten_raw_obs: when obs_mode == "none"
            # returns {}, leaving obs_mode_struct.state=True raises KeyError("agent").
            raw_obs = {} if self._obs_mode == "none" else {"agent": {}, "extra": {}}
            if self.obs_mode_struct.state:
                raw_obs.pop("agent")
                raw_obs.pop("extra")
            if self.fail_at is not None and self.calls == self.fail_at:
                raise RuntimeError("step failed")
            return (
                None if self._obs_mode == "none" else {"rendered": True},
                torch.zeros(2),
                torch.zeros(2, dtype=torch.bool),
                torch.zeros(2, dtype=torch.bool),
                {},
            )

    ms_env = object.__new__(ManiskillEnv)
    ms_env.env = _FakeBaseEnv("rgb+state")
    orig_struct = ms_env.env.obs_mode_struct
    ms_env.auto_reset = False
    ms_env.ignore_terminations = False
    ms_env.use_rel_reward = False
    ms_env.record_metrics = False
    ms_env.skip_intermediate_renders = True
    ms_env._wrap_obs = lambda raw, infos=None: {"wrapped": raw["rendered"]}
    ms_env._calc_step_reward = lambda reward, _infos: reward
    ms_env._record_metrics = lambda _reward, infos: infos

    actions = torch.zeros((2, 4, 7))
    obs_list, _, _, _, _ = ms_env.chunk_step(actions)
    assert seen_modes == [
        ("none", False),
        ("none", False),
        ("none", False),
        ("rgb+state", True),
    ]
    assert obs_list == [None, None, None, {"wrapped": True}]
    assert ms_env.env._obs_mode == "rgb+state"
    assert ms_env.env.obs_mode_struct == orig_struct

    seen_modes.clear()
    ms_env.env = _FakeBaseEnv("rgb+state", fail_at=2)
    with pytest.raises(RuntimeError, match="step failed"):
        ms_env.chunk_step(actions)
    assert ms_env.env._obs_mode == "rgb+state"
    assert ms_env.env.obs_mode_struct == orig_struct


def test_robotwin_install_software_shader_fallback():
    from types import SimpleNamespace

    from rlinf.envs.sim.robotwin.robotwin_env import install_software_shader_fallback

    calls: list[str] = []

    def _set_shader(shader_dir: str) -> None:
        calls.append(shader_dir)

    fake_sapien_render = SimpleNamespace(set_camera_shader_dir=_set_shader)
    install_software_shader_fallback(fake_sapien_render)
    # Installing twice is idempotent and does not double-wrap.
    wrapped = fake_sapien_render.set_camera_shader_dir
    install_software_shader_fallback(fake_sapien_render)
    assert fake_sapien_render.set_camera_shader_dir is wrapped

    fake_sapien_render.set_camera_shader_dir("rt")
    fake_sapien_render.set_camera_shader_dir("default")
    fake_sapien_render.set_camera_shader_dir("ibl")
    assert calls == ["default", "default", "ibl"]


def test_resolve_skip_intermediate_renders_and_per_step_obs_validation():
    from rlinf.config import validate_env_per_step_obs_cfg
    from rlinf.envs.utils import resolve_skip_intermediate_renders

    # Defaults to True even when video_cfg.save_video is enabled, and respects default=False.
    assert (
        resolve_skip_intermediate_renders(
            OmegaConf.create({"video_cfg": {"save_video": True}})
        )
        is True
    )
    assert (
        resolve_skip_intermediate_renders({"video_cfg": {"save_video": True}}) is True
    )
    assert resolve_skip_intermediate_renders({}, default=False) is False
    assert (
        resolve_skip_intermediate_renders({"skip_intermediate_renders": False}) is False
    )

    # Eval video recording auto-disables skipping unless explicitly overridden.
    eval_video_cfg = OmegaConf.create(
        {"is_eval": True, "video_cfg": {"save_video": True}}
    )
    assert resolve_skip_intermediate_renders(eval_video_cfg) is False
    assert (
        resolve_skip_intermediate_renders(
            OmegaConf.create({"is_eval": True, "video_cfg": {"save_video": False}})
        )
        is True
    )
    assert (
        resolve_skip_intermediate_renders(
            OmegaConf.create(
                {
                    "is_eval": True,
                    "video_cfg": {"save_video": True},
                    "skip_intermediate_renders": True,
                }
            )
        )
        is True
    )

    # data_collection.enabled and short_memory automatically disable skipping when unset.
    dc_cfg = OmegaConf.create({"data_collection": {"enabled": True}})
    assert resolve_skip_intermediate_renders(dc_cfg) is False
    assert (
        resolve_skip_intermediate_renders({"data_collection": {"enabled": True}})
        is False
    )
    sm_cfg = OmegaConf.create(
        {"short_memory": {"num_frames": 4, "stride": 2, "fps": 10.0}}
    )
    assert resolve_skip_intermediate_renders(sm_cfg) is False

    # Explicit skip_intermediate_renders=True alongside either feature fails fast.
    with pytest.raises(ValueError, match="data_collection.enabled requires"):
        resolve_skip_intermediate_renders(
            OmegaConf.create(
                {
                    "data_collection": {"enabled": True},
                    "skip_intermediate_renders": True,
                }
            )
        )
    with pytest.raises(ValueError, match="short_memory requires"):
        resolve_skip_intermediate_renders(
            OmegaConf.create(
                {
                    "short_memory": {"num_frames": 4, "stride": 2, "fps": 10.0},
                    "skip_intermediate_renders": True,
                }
            )
        )

    # Config-level validation allows omitted skip_intermediate_renders (derived False at runtime)
    # and rejects explicit True on both train and eval envs.
    ok_cfg = OmegaConf.create(
        {
            "env": {
                "train": {
                    "env_type": "maniskill",
                    "data_collection": {"enabled": True},
                },
                "eval": {
                    "env_type": "libero",
                    "short_memory": {"num_frames": 4, "stride": 2, "fps": 10.0},
                },
            }
        }
    )
    validate_env_per_step_obs_cfg(ok_cfg)

    bad_dc_cfg = OmegaConf.create(
        {
            "env": {
                "eval": {
                    "env_type": "maniskill",
                    "data_collection": {"enabled": True},
                    "skip_intermediate_renders": True,
                }
            }
        }
    )
    with pytest.raises(AssertionError, match=r"env\.eval\.data_collection\.enabled"):
        validate_env_per_step_obs_cfg(bad_dc_cfg)

    bad_sm_cfg = OmegaConf.create(
        {
            "env": {
                "train": {
                    "env_type": "libero",
                    "short_memory": {"num_frames": 4, "stride": 2, "fps": 10.0},
                    "skip_intermediate_renders": True,
                }
            }
        }
    )
    with pytest.raises(AssertionError, match=r"env\.train\.short_memory"):
        validate_env_per_step_obs_cfg(bad_sm_cfg)


def test_record_video_aggregates_rewards_and_terminations_across_skipped_steps(
    tmp_path,
):
    from rlinf.envs.wrappers.record_video import RecordVideo

    class _DummyEnv:
        num_envs = 2
        seed = 0

    recorder = RecordVideo(
        _DummyEnv(),
        video_cfg={
            "save_video": True,
            "video_base_dir": str(tmp_path),
            "info_on_video": False,
        },
    )
    captured: list[tuple[Any, Any]] = []

    def _capture(obs, infos=None, rewards=None, terminations=None):
        captured.append((rewards, terminations))

    recorder.add_new_frames = _capture  # type: ignore[method-assign]
    obs_end = {"main_images": np.zeros((2, 4, 4, 3), dtype=np.uint8)}
    rewards = torch.tensor([[1.0, 2.0, 0.5, 0.0], [0.0, 0.0, 3.0, 1.0]])
    terminations = torch.tensor(
        [[False, True, False, False], [False, False, False, False]]
    )
    recorder.record_video_in_result(
        (
            [None, None, None, obs_end],
            rewards,
            terminations,
            terminations,
            [None, None, None, {}],
        )
    )
    assert len(captured) == 1
    agg_rewards, agg_terms = captured[0]
    assert agg_rewards.shape == (2, 1)
    assert torch.allclose(agg_rewards, torch.tensor([[3.5], [4.0]]))
    assert agg_terms.tolist() == [[True], [False]]


def test_local_worker_layout_stage_context_lp_recompute_and_numa_remainder(
    tmp_path, monkeypatch
):
    import os

    from rlinf.envs.host import HostCapabilities
    from rlinf.envs.process import ProcessConfig
    from rlinf.envs.sim.maniskill.utils import configure_software_render

    # F2: stage_context fixes heterogeneous env splits and worker_info=None.
    monkeypatch.setenv("NODE_LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("NODE_LOCAL_RANK", "2")
    with ProcessConfig.stage_context(stage_id=1, stages_per_worker=2):
        offset, total = ProcessConfig.local_worker_layout(
            8,
            seed_offset=1,
            total_num_processes=4,
            worker_info=None,
        )
    assert (offset, total) == ((2 * 2 + 1) * 8, 4 * 2 * 8)

    # F3: parent os.environ LP_NUM_THREADS applied by RLinf recomputes across splits,
    # while explicit user values remain untouched.
    soft_host = HostCapabilities(
        os_name="Linux",
        arch="x86_64",
        kernel="6.8.0",
        cpu_count=64,
        available_cpus=tuple(range(64)),
        numa_cpus=(tuple(range(64)),),
        total_memory_mb=131072,
        has_kvm_rw=False,
        render_nodes=(),
        has_hardware_graphics=False,
        software_vulkan_icd="/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
        has_osmesa=True,
        default_shader_cache_dir=str(tmp_path / "cache"),
    )
    monkeypatch.delenv("LP_NUM_THREADS", raising=False)
    monkeypatch.delenv("RLINF_MANAGED_LP_NUM_THREADS", raising=False)
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.delenv("PYOPENGL_PLATFORM", raising=False)
    monkeypatch.delenv("MESA_SHADER_CACHE_DIR", raising=False)
    applied_train = ProcessConfig.apply_software_render_env(
        "opengl", total_local_workers=1, host=soft_host
    )
    assert applied_train["LP_NUM_THREADS"] == "8"
    assert os.environ["LP_NUM_THREADS"] == "8"
    assert os.environ["RLINF_MANAGED_LP_NUM_THREADS"] == "8"

    eval_env = ProcessConfig.resolve_software_render_env(
        "opengl", total_local_workers=64, host=soft_host
    )
    assert eval_env["LP_NUM_THREADS"] == "1"

    # Copied env dicts (e.g. RMBenchEnv) and spawned children carry the
    # companion marker so high-concurrency pools tighten LP_NUM_THREADS cleanly.
    copied_env = os.environ.copy()
    applied_copy = ProcessConfig.apply_software_render_env(
        "vulkan", total_local_workers=32, host=soft_host, environ=copied_env
    )
    assert applied_copy["LP_NUM_THREADS"] == "1"
    assert copied_env["LP_NUM_THREADS"] == "1"
    child_resolved = ProcessConfig.resolve_software_render_env(
        "opengl",
        total_local_workers=32,
        host=soft_host,
        host_env={"LP_NUM_THREADS": "8", "RLINF_MANAGED_LP_NUM_THREADS": "8"},
    )
    assert child_resolved["LP_NUM_THREADS"] == "1"
    unmarked_child = ProcessConfig.resolve_software_render_env(
        "opengl",
        total_local_workers=32,
        host=soft_host,
        host_env={"LP_NUM_THREADS": "8"},
    )
    assert "LP_NUM_THREADS" not in unmarked_child

    # Shared os.environ clamps RLinf-managed LP_NUM_THREADS downward only so a
    # later 1-worker in-process eval split never raises a 64-worker train cap.
    ProcessConfig.apply_software_render_env(
        "opengl", total_local_workers=64, host=soft_host
    )
    assert os.environ["LP_NUM_THREADS"] == "1"
    ProcessConfig.apply_software_render_env(
        "opengl", total_local_workers=1, host=soft_host
    )
    assert os.environ["LP_NUM_THREADS"] == "1"
    # Fresh subprocess pools still resolve their own exact thread budget.
    assert (
        ProcessConfig.resolve_software_render_env(
            "opengl", total_local_workers=1, host=soft_host
        )["LP_NUM_THREADS"]
        == "8"
    )

    monkeypatch.setenv("LP_NUM_THREADS", "4")
    pinned_env = ProcessConfig.resolve_software_render_env(
        "opengl", total_local_workers=64, host=soft_host
    )
    assert "LP_NUM_THREADS" not in pinned_env

    # F8: pre-configured lavapipe env on a graphics host still selects pci:0000:00:00.0.
    hw_host = HostCapabilities(
        os_name="Linux",
        arch="x86_64",
        kernel="6.8.0",
        cpu_count=32,
        available_cpus=tuple(range(32)),
        numa_cpus=(tuple(range(32)),),
        total_memory_mb=131072,
        has_kvm_rw=False,
        render_nodes=("/dev/dri/renderD128",),
        has_hardware_graphics=True,
        software_vulkan_icd="/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
        has_osmesa=True,
        default_shader_cache_dir=str(tmp_path / "hw_cache"),
    )
    monkeypatch.setenv(
        "VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
    )
    monkeypatch.setenv("VK_DRIVER_FILES", "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json")
    monkeypatch.setenv("MESA_SHADER_CACHE_DIR", str(tmp_path / "hw_cache"))
    monkeypatch.setenv("LP_NUM_THREADS", "4")
    ms_args: dict[str, Any] = {"id": "PickCube-v1", "render_backend": "gpu"}
    applied_hw = configure_software_render(ms_args, save_video=False, host=hw_host)
    assert applied_hw == {}
    assert ms_args["render_backend"] == "pci:0000:00:00.0"

    # F9: unset USER falls back to POSIX UID instead of shared "default".
    monkeypatch.delenv("USER", raising=False)
    cache_path = HostCapabilities._resolve_shader_cache_dir(None)
    assert cache_path.endswith(f"rlinf_mesa_shader_cache_{os.getuid()}")

    # F10: NUMA partitioning distributes remainder cores instead of leaving them idle.
    affinities = ProcessConfig._partition_numa_affinity(
        (tuple(range(43)),),
        worker_offset=0,
        num_workers=16,
        total_local_workers=16,
    )
    sizes = [len(a) for a in affinities]
    assert sum(sizes) == 43
    assert sizes == [3] * 11 + [2] * 5
    flat = [c for a in affinities for c in a]
    assert flat == list(range(43))


def test_env_server_stage_context_and_concurrent_bootstrap_real_client(monkeypatch):
    import threading
    from types import SimpleNamespace

    from rlinf.envs.process import ProcessConfig
    from rlinf.envs.serving import EnvClient
    from rlinf.workers.env.env_worker import EnvWorker

    barrier = threading.Barrier(2)
    seen_layouts: list[tuple[int, int]] = []

    class _RealStageEnv:
        def __init__(self, cfg, num_envs, seed_offset, total_num_processes):
            self.seed_offset = seed_offset
            seen_layouts.append(
                ProcessConfig.local_worker_layout(
                    num_envs,
                    seed_offset=seed_offset,
                    total_num_processes=total_num_processes,
                    worker_info=None,
                )
            )

        def update_reset_state_ids(self) -> None:
            return None

        def reset(self):
            barrier.wait(timeout=5.0)
            return {"stage": torch.tensor([self.seed_offset])}, {}

        def close(self) -> None:
            return None

    monkeypatch.setenv("NODE_LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("NODE_LOCAL_RANK", "1")
    with EnvClient.launch(
        _RealStageEnv,
        num_envs=[2, 2],
        batched=True,
    ).sync() as root:
        # Real EnvServer propagates stage_context (stage_id=0,1; stages_per_worker=2)
        # even when worker_info=None and total_num_processes=1.
        assert seen_layouts == [(4, 16), (6, 16)]

        worker = object.__new__(EnvWorker)
        worker.stage_num = 2
        worker.train_num_envs_per_stage = 2
        worker.model_cfg = SimpleNamespace(num_action_chunks=2)
        worker.train_assignment = SimpleNamespace(
            cfg=OmegaConf.create({"env_type": "libero", "auto_reset": False})
        )
        worker.env_list = [root[0], root[1]]
        worker.enable_offload = False
        worker.train_enable_offload = False
        worker._accelerator_type = EnvWorker.accelerator_type
        worker._timer_metrics = {}

        outputs = EnvWorker.bootstrap_step.__wrapped__(worker)
        assert [int(out.obs["stage"].item()) for out in outputs] == [0, 1]


@pytest.fixture
def eef_stats(tmp_path):
    path = tmp_path / "norm_stats.json"
    path.write_text(
        json.dumps(
            {
                "norm_stats": {
                    key: {
                        "q01": torch.linspace(-1.5, -0.5, 10).tolist(),
                        "q99": torch.linspace(0.8, 2.0, 10).tolist(),
                    }
                    for key in ("state", "actions")
                }
            }
        )
    )
    return str(path)


def _raw_actions(batch=3, steps=2):
    actions = torch.randn(batch, steps, 10) * 0.01
    actions[..., 3] += 1
    actions[..., 7] += 1
    actions[..., 9] = -1
    return actions


@pytest.mark.parametrize("key", ["state", "actions"])
def test_eef_network_input_preserves_bfloat16(eef_stats, key):
    normalizer = EEFNormalizer(eef_stats)
    value = torch.linspace(-1, 1, 20).reshape(2, 10).bfloat16()
    expected = normalizer.network_input(value.float(), key).bfloat16()

    torch.testing.assert_close(normalizer.network_input(value, key), expected)


def test_eef_decoder_matches_dataset_output_and_normalization(eef_stats):
    from rlinf.models.embodiment.openpi.policies.maniskill_policy import (
        ManiSkillEEFRot6dOutputs,
    )

    raw = _raw_actions()
    normalizer = EEFNormalizer(eef_stats)
    normalized = normalizer.normalize(raw, "actions")
    decoded = decode_eef_actions(normalizer.unnormalize(normalized, "actions"))
    expected = ManiSkillEEFRot6dOutputs()({"actions": raw.numpy()})["actions"]
    torch.testing.assert_close(decoded, torch.tensor(expected), atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(raw, normalizer.unnormalize(normalized, "actions"))


@pytest.mark.parametrize("pitch", [-math.pi / 2, -0.1, 0.0, 0.1, math.pi / 2])
def test_eef_decoder_intrinsic_xyz_round_trip(pitch):
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    matrix = rotation.from_euler("XYZ", [0.08, pitch, -0.04]).as_matrix()
    raw = torch.zeros(1, 10, dtype=torch.float64)
    raw[:, 3:9] = torch.tensor(np.concatenate((matrix[:, 0], matrix[:, 1])))
    command = decode_eef_actions(raw)
    actual = rotation.from_euler("XYZ", command[0, 3:6].numpy() * -0.1).as_matrix()
    np.testing.assert_allclose(actual, matrix, atol=1e-6)


def test_eef_heads_ignore_redundant_rotation_coordinates(eef_stats):
    from rlinf.models.embodiment.mlp_policy.prefix_mlp_policy import PrefixPolicy

    cfg = {"hidden_dims": [16, 16], "norm_stats_path": eef_stats}
    policy = PrefixPolicy(
        prefix_dim=4,
        proprio_dim=10,
        action_dim=10,
        num_action_chunks=2,
        ref_num_action_chunks=2,
        actor_head_cfg=OmegaConf.create(
            {**cfg, "name": "eef_rot6d_residual_mlp", "edit_scale": 0.02}
        ),
        critic_head_cfg=OmegaConf.create(
            {**cfg, "name": "eef_rot6d_multi_q_mlp", "num_q_heads": 4}
        ),
    )
    # Exercise the learned conditioning path, beyond the zero-initialized editor.
    torch.nn.init.normal_(policy.actor_head.editor[-1].weight, std=0.1)
    normalizer = EEFNormalizer(eef_stats)
    raw = _raw_actions()
    equivalent = raw.clone()
    equivalent[..., 3:6] *= 2
    equivalent[..., 6:9] = 3 * raw[..., 6:9] + raw[..., 3:6]
    a = normalizer.normalize(raw, "actions")
    b = normalizer.normalize(equivalent, "actions")
    visual = torch.randn(3, 4)
    obs_a = {
        "z_rl": visual,
        "proprio": normalizer.normalize(raw[:, 0], "state"),
        "ref_chunk": a,
    }
    obs_b = {
        "z_rl": visual,
        "proprio": normalizer.normalize(equivalent[:, 0], "state"),
        "ref_chunk": b,
    }
    out_a, lp_a, _ = policy.sac_forward(obs_a, deterministic=True)
    out_b, lp_b, _ = policy.sac_forward(obs_b, deterministic=True)
    torch.testing.assert_close(
        out_a - a.flatten(1), out_b - b.flatten(1), atol=1e-6, rtol=1e-4
    )
    torch.testing.assert_close(lp_a, lp_b, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        policy.sac_q_forward(obs_a, a),
        policy.sac_q_forward(obs_b, b),
        atol=1e-6,
        rtol=1e-5,
    )
    assert (out_a - a.flatten(1)).abs().max() <= 0.020001
    loss = -policy.sac_q_forward(obs_a, out_a).mean()
    loss.backward()
    assert policy.actor_head.editor[-1].weight.grad.isfinite().all()
    assert policy.actor_head.editor[-1].weight.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "settings",
    [
        {"gap_m": 0},
        {"gap_m": -0.1},
        {"lateral_jitter_m": float("nan")},
        {"rotation_jitter_deg": 11},
    ],
)
def test_preinsert_validates_initial_distribution(settings):
    pytest.importorskip("mani_skill")
    from rlinf.envs.sim.maniskill.peg_preinsert import PegPreinsertConfig

    with pytest.raises(ValueError):
        PegPreinsertConfig(**settings)


def test_rot6d_degenerate_frames_have_finite_right_handed_rotations():
    vectors = torch.tensor(
        [[0.0, 0, 0, 0, 0, 0], [1.0, 0, 0, 2, 0, 0]], requires_grad=True
    )
    matrix = tensor_rot6d_to_matrix(vectors)
    torch.testing.assert_close(
        matrix.transpose(-1, -2) @ matrix, torch.eye(3).expand(2, -1, -1)
    )
    torch.testing.assert_close(torch.linalg.det(matrix), torch.ones(2))
    canonicalize_rot6d(vectors).sum().backward()
    assert vectors.grad.isfinite().all()


def test_preinsert_prefix_config_composes_and_builds_expo_ft(eef_stats, monkeypatch):
    from hydra import compose, initialize_config_dir

    from rlinf.algorithms.prefix_off_policy import build_prefix_off_policy_algorithm
    from rlinf.models.embodiment.mlp_policy.prefix_mlp_policy import get_model

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/embodiment"))
    with initialize_config_dir(
        config_dir=str(root / "examples/embodiment/config"), version_base="1.1"
    ):
        cfg = compose(
            config_name="maniskill_prefix_expo_ft_openpi_pi05_eef_preinsert_async"
        )
    assert not cfg.env.eval.use_fixed_reset_state_ids
    cfg.rollout.prefix_feature_model.openpi_data.norm_stats_path = eef_stats
    for env in (cfg.env.train, cfg.env.eval):
        assert env.normalized_actions_stats_path == eef_stats
    for model in (cfg.actor.model, cfg.rollout.model):
        assert model.actor_head.norm_stats_path == eef_stats
        assert model.critic_head.norm_stats_path == eef_stats
    assert dict(cfg.cluster.component_placement) == {
        "actor": "0-0",
        "env": "1-1",
        "rollout": "1-1",
    }
    cfg.cluster.component_placement = {"actor,env,rollout": "0"}
    from rlinf.config import validate_embodied_cfg

    validate_embodied_cfg(cfg)
    policy = get_model(cfg.actor.model)
    algorithm = build_prefix_off_policy_algorithm(cfg)
    assert cfg.env.train.init_params.preinsert.gap_m == 0.05
    assert cfg.env.train.init_params.hole_clearance == 0.001
    assert cfg.env.train.max_episode_steps == 100
    assert cfg.env.train.reward_mode == "only_success"
    assert cfg.env.eval.video_cfg.save_video
    assert cfg.rollout.prefix_feature_model.prefix.action_space == "normalized_model"
    assert policy.flat_action_dim == 100
    assert algorithm.target_entropy == pytest.approx(100 * (math.log(0.02) - 0.5))
    raw = _raw_actions(batch=2, steps=10)
    normalizer = EEFNormalizer(eef_stats)
    obs = {
        "z_rl": torch.zeros(2, 2048),
        "proprio": normalizer.normalize(raw[:, 0], "state"),
        "ref_chunk": normalizer.normalize(raw, "actions"),
    }
    obs["candidates"] = obs["ref_chunk"][:, None].expand(-1, 8, -1, -1)
    action, _ = algorithm.select_actions(policy, policy, obs)
    assert action.shape == (2, 100)
    assert torch.isfinite(action).all()


@pytest.fixture
def preinsert_gpu_cfg():
    cfg = OmegaConf.load(
        Path(__file__).resolve().parents[2]
        / "examples/embodiment/config/env/maniskill_peg_preinsert.yaml"
    )
    if os.environ.get("RLINF_TEST_RENDER_BACKEND"):
        cfg.init_params.render_backend = os.environ["RLINF_TEST_RENDER_BACKEND"]
    cfg.video_cfg.save_video = False
    return cfg


@pytest.mark.skipif(
    os.environ.get("RLINF_TEST_MANISKILL_GPU") != "1",
    reason="Requires ManiSkill GPU physics, renderer, and GPU IK assets.",
)
def test_preinsert_joint_ik_follows_controller_reconfiguration(preinsert_gpu_cfg):
    from rlinf.envs.sim.maniskill.maniskill_rlt_env import ManiskillRLTEnv
    from rlinf.envs.sim.maniskill.peg_preinsert import preinsert_kinematics

    preinsert_gpu_cfg.wrap_obs_mode = "rlt_openpi_joint"
    preinsert_gpu_cfg.init_params.control_mode = "pd_joint_delta_pos"
    env = ManiskillRLTEnv(preinsert_gpu_cfg, 1, 0, 1, None)
    try:
        task = env.env.unwrapped
        solver = preinsert_kinematics(task)
        assert preinsert_kinematics(task) is solver

        env.reset(seed=41, options={"reconfigure": True})
        new_solver = preinsert_kinematics(task)
        assert new_solver is not solver
        assert new_solver.articulation is task.agent.robot
    finally:
        env.env.close()


@pytest.mark.skipif(
    os.environ.get("RLINF_TEST_MANISKILL_GPU") != "1",
    reason="Requires ManiSkill GPU physics, renderer, and GPU IK assets.",
)
def test_preinsert_jitter_uses_each_environment_seed(preinsert_gpu_cfg):
    from rlinf.envs.sim.maniskill.maniskill_rlt_env import ManiskillRLTEnv

    env = ManiskillRLTEnv(preinsert_gpu_cfg, 2, 0, 1, None)
    try:
        task = env.env.unwrapped

        def offsets():
            return (
                task.box_hole_pose.inv() * task.peg_head_pose
            ).to_transformation_matrix()

        env.reset(seed=[41, 42])
        initial = offsets()
        env.reset(seed=[43, 42])
        reseeded = offsets()
        torch.testing.assert_close(initial[1], reseeded[1], atol=2e-6, rtol=0)
        assert not torch.allclose(initial[0], reseeded[0])
        env.reset()
        assert not torch.allclose(reseeded[1], offsets()[1])
    finally:
        env.env.close()


@pytest.mark.skipif(
    os.environ.get("RLINF_TEST_MANISKILL_GPU") != "1",
    reason="Requires ManiSkill GPU physics, renderer, and GPU IK assets.",
)
@pytest.mark.parametrize("seed", [420000, 420002])
def test_preinsert_gpu_reset_normalized_execution_and_replay(
    eef_stats, seed, preinsert_gpu_cfg
):
    from rlinf.envs.sim.maniskill.maniskill_rlt_env import ManiskillRLTEnv
    from toolkits.lerobot.collect_maniskill_peg_preinsert import (
        encode_action,
        expert_action,
    )

    cfg = preinsert_gpu_cfg
    cfg.normalized_actions_stats_path = eef_stats
    env = ManiskillRLTEnv(cfg, 1, 0, 1, None)
    normalizer = EEFNormalizer(eef_stats).to(env.device)
    try:
        task = env.env.unwrapped
        obs, info = env.reset(seed=seed, options={"reconfigure": True})
        initial = obs["states"].clone()
        head = (task.box_hole_pose.inv() * task.peg_head_pose).p
        torch.testing.assert_close(
            -task.peg_half_sizes[:, 0] - head[:, 0],
            torch.full((1,), 0.05, device=env.device),
            atol=2e-6,
            rtol=0,
        )
        assert head[:, 1:].abs().max() <= 0.030001
        assert task.hole_clearance == 0.001
        assert not info["success"].any()
        assert obs["states"].shape == (1, 10)
        assert "privileged_state" not in obs
        commands = []
        labels = []
        for _ in range(100):
            label = torch.tensor(
                encode_action(task, expert_action(task)), device=env.device
            )[None]
            labels.append(label.cpu().numpy())
            normalized = normalizer.normalize(label, "actions")
            commands.append(normalized.clone())
            result = env.chunk_step(normalized[:, None])
            if result[2].any() or result[3].any():
                break
        success = bool(result[-1][-1]["success"].all())
        if seed == 420000:
            assert success
        final = result[0][-1]["states"].clone()
        obs, _ = env.reset(seed=seed, options={"reconfigure": True})
        torch.testing.assert_close(obs["states"], initial, atol=2e-5, rtol=0)
        for command in commands:
            result = env.chunk_step(command[:, None])
        assert bool(result[-1][-1]["success"].all()) == success
        torch.testing.assert_close(result[0][-1]["states"], final, atol=0.002, rtol=0)
    finally:
        env.env.close()

    from rlinf.models.embodiment.openpi.policies.maniskill_policy import (
        ManiSkillEEFRot6dOutputs,
    )

    cfg.normalized_actions_stats_path = None
    env = ManiskillRLTEnv(cfg, 1, 0, 1, None)
    try:
        obs, _ = env.reset(seed=seed, options={"reconfigure": True})
        torch.testing.assert_close(obs["states"], initial, atol=2e-5, rtol=0)
        decoder = ManiSkillEEFRot6dOutputs()
        for label in labels:
            command = torch.tensor(
                decoder({"actions": label})["actions"], device=env.device
            )
            result = env.chunk_step(command[:, None])
        assert bool(result[-1][-1]["success"].all()) == success
        torch.testing.assert_close(result[0][-1]["states"], final, atol=0.002, rtol=0)
    finally:
        env.env.close()


def test_preinsert_sft_config_matches_eef_data_contract(monkeypatch):
    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/embodiment"))
    with initialize_config_dir(
        config_dir=str(root / "examples/sft/config"), version_base="1.1"
    ):
        cfg = compose(config_name="maniskill_peg_preinsert_eef_sft_openpi_pi05")
    assert (
        cfg.actor.fsdp_config.mixed_precision.param_dtype
        == cfg.actor.model.openpi.embed_dtype
    )
    assert cfg.runner.max_steps == 2000
    assert cfg.actor.global_batch_size == 256
    assert cfg.actor.model.action_dim == cfg.actor.model.openpi.action_env_dim == 10
    assert cfg.actor.model.openpi.config_name == "pi05_maniskill_eef_rot6d"
    assert not cfg.actor.model.openpi.use_rlt
    assert cfg.actor.model.prefix.pool == "masked_mean"
    assert cfg.actor.optim.total_training_steps == 3000
    assert cfg.actor.optim.lr_warmup_steps == 1000
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

    data = get_openpi_config(cfg.actor.model.openpi.config_name).data
    assert data.eef_rot6d and data.output_action_dim == 10
    assert not data.extra_delta_transform


class _CrashingRenderWorker:
    """Picklable subprocess worker for testing restore_camera_rendering fault safety."""

    def __init__(self) -> None:
        self.render_enabled = True

    def set_camera_rendering(self, enabled: bool) -> None:
        self.render_enabled = bool(enabled)

    def get_render_enabled(self) -> bool:
        return self.render_enabled

    def step(self, mode: str) -> str:
        if mode == "crash":
            import os

            os._exit(1)
        if mode == "error":
            raise ValueError("healthy boom")
        return "ok"

    def close(self) -> None:
        return None


def test_restore_camera_rendering_preserves_worker_crash_and_restores_healthy():
    from rlinf.envs.process import per_env
    from rlinf.envs.utils import restore_camera_rendering
    from rlinf.envs.vector_env import BatchVectorEnv

    # 1. Healthy worker exception: restore_camera_rendering re-enables rendering
    #    while the original exception propagates.
    healthy_vec = BatchVectorEnv([_CrashingRenderWorker], in_process=False)
    try:
        healthy_vec.set_camera_rendering(False)
        with pytest.raises(ValueError, match="healthy boom"):
            try:
                healthy_vec.step(["error"])
            finally:
                restore_camera_rendering(healthy_vec)
        assert healthy_vec.get_render_enabled() == [True]
    finally:
        healthy_vec.close()

    # 2. Fatal worker crash (os._exit): restore_camera_rendering in finally does
    #    not mask the worker-crash error with a secondary faulted-pool error.
    crashing_vec = BatchVectorEnv([_CrashingRenderWorker], in_process=False)
    try:
        crashing_vec.set_camera_rendering(False)
        with pytest.raises(
            RuntimeError, match="terminated unexpectedly|disconnected"
        ) as exc_info:
            try:
                crashing_vec.step(["crash"])
            finally:
                restore_camera_rendering(crashing_vec)
        assert "set_camera_rendering" not in str(exc_info.value)
    finally:
        crashing_vec.close()

    # 3. Subset proxy (vec.on([0])) behaves identically on worker crash.
    subset_vec = BatchVectorEnv([_CrashingRenderWorker], in_process=False)
    try:
        subset_vec.on([0]).set_camera_rendering(False)
        with pytest.raises(
            RuntimeError, match="terminated unexpectedly|disconnected"
        ) as exc_info:
            try:
                subset_vec.on([0]).step(per_env(["crash"]))
            finally:
                restore_camera_rendering(subset_vec.on([0]))
        assert "set_camera_rendering" not in str(exc_info.value)
    finally:
        subset_vec.close()


class _OpenBLASThreadProbeWorker:
    """Picklable subprocess worker inspecting active OpenBLAS thread counts."""

    def get_thread_counts(self) -> dict[str, Any]:
        import ctypes
        import os

        counts: dict[str, int] = {}
        with open("/proc/self/maps", encoding="utf-8") as f:
            paths = sorted(
                {
                    parts[5].strip()
                    for line in f.read().splitlines()
                    if len(parts := line.split(None, 5)) >= 6
                    and parts[5].strip().startswith("/")
                    and "openblas" in os.path.basename(parts[5].strip()).lower()
                    and ".so" in parts[5]
                }
            )
        rtld_noload = getattr(os, "RTLD_NOLOAD", ctypes.DEFAULT_MODE)
        for path in paths:
            try:
                handle = ctypes.CDLL(path, mode=rtld_noload)
            except OSError:
                continue
            for fn_name in (
                "openblas_get_num_threads64_",
                "openblas_get_num_threads",
                "scipy_openblas_get_num_threads64_",
                "scipy_openblas_get_num_threads",
            ):
                getter = getattr(handle, fn_name, None)
                if getter is not None:
                    getter.restype = ctypes.c_int
                    counts[f"{os.path.basename(path)}:{fn_name}"] = int(getter())
        return {
            "env": os.environ.get("OPENBLAS_NUM_THREADS"),
            "runtime": counts,
        }

    def close(self) -> None:
        return None


def test_review_regressions_collect_egl_openblas_policy_and_eval_video(
    tmp_path, monkeypatch
):
    import pickle

    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    from rlinf.config import (
        resolve_embodied_env_defaults,
        validate_online_lerobot_env_cfg,
    )
    from rlinf.envs.env import EnvConfigPolicy
    from rlinf.envs.host import HostCapabilities
    from rlinf.envs.process import ProcessConfig
    from rlinf.envs.utils import resolve_skip_intermediate_renders
    from rlinf.envs.vector_env import BatchVectorEnv
    from rlinf.envs.wrappers.collect_episode import CollectEpisode

    # F5: EnvConfigPolicy preserves positional constructor compatibility.
    policy_pos = EnvConfigPolicy(True, True, print)
    assert policy_pos.supports_offload is True
    assert policy_pos.skip_intermediate_renders_default is True
    assert policy_pos.validate is print
    assert policy_pos.supports_concurrent_reset is False

    # F1a: Direct CollectEpisode(env=base_env) disables skip_intermediate_renders
    #      and records valid observations for every step in a chunk.
    class _ChunkCollectBaseEnv:
        num_envs = 1

        def __init__(self) -> None:
            self.skip_intermediate_renders = True
            self._step = 0

        def reset(self):
            self._step = 0
            return {
                "main_images": torch.zeros((1, 4, 4, 3), dtype=torch.uint8),
                "states": torch.zeros((1, 2), dtype=torch.float32),
            }, {}

        def chunk_step(self, chunk_actions):
            chunk_size = chunk_actions.shape[1]
            obs_list = []
            infos_list = []
            for i in range(chunk_size):
                self._step += 1
                if self.skip_intermediate_renders and i < chunk_size - 1:
                    obs_list.append(None)
                else:
                    obs_list.append(
                        {
                            "main_images": torch.full(
                                (1, 4, 4, 3), self._step, dtype=torch.uint8
                            ),
                            "states": torch.full(
                                (1, 2), float(self._step), dtype=torch.float32
                            ),
                        }
                    )
                infos_list.append({})
            rewards = torch.zeros((1, chunk_size), dtype=torch.float32)
            terms = torch.zeros((1, chunk_size), dtype=torch.bool)
            terms[0, -1] = True
            truncs = torch.zeros((1, chunk_size), dtype=torch.bool)
            return obs_list, rewards, terms, truncs, infos_list

        def close(self) -> None:
            return None

    base_env = _ChunkCollectBaseEnv()
    collector = CollectEpisode(
        env=base_env,
        save_dir=str(tmp_path / "collect"),
        num_envs=1,
        export_format="pickle_episode",
    )
    assert base_env.skip_intermediate_renders is False
    try:
        collector.reset()
        collector.chunk_step(torch.zeros((1, 5, 7), dtype=torch.float32))
    finally:
        collector.close()
    episode_files = sorted((tmp_path / "collect" / "pickle_episode").rglob("*.pkl"))
    assert len(episode_files) == 1
    with open(episode_files[0], "rb") as f:
        saved_ep = pickle.load(f)
    assert len(saved_ep["observations"]) == 6
    assert all(obs is not None for obs in saved_ep["observations"])

    # F1b: validate_online_lerobot_env_cfg shares resolve_skip_intermediate_renders
    #      and rejects skip_intermediate_renders=None when default is True.
    null_skip_cfg = OmegaConf.create(
        {
            "runner": {"only_eval": False, "task_type": "embodied"},
            "algorithm": {"dagger": {"online_lerobot": {"enabled": True}}},
            "env": {
                "train": {
                    "env_type": "libero",
                    "skip_intermediate_renders": None,
                }
            },
        }
    )
    with pytest.raises(AssertionError, match="skip_intermediate_renders=False"):
        validate_online_lerobot_env_cfg(null_skip_cfg)
    null_skip_cfg.env.train.skip_intermediate_renders = False
    validate_online_lerobot_env_cfg(null_skip_cfg)

    # F3: Explicit MUJOCO_GL / PYOPENGL_PLATFORM resolve as one backend choice
    #     and contradictory explicit pairs are rejected at configuration time.
    soft_host = HostCapabilities(
        os_name="Linux",
        arch="x86_64",
        kernel="6.8.0",
        cpu_count=16,
        available_cpus=tuple(range(16)),
        numa_cpus=(tuple(range(16)),),
        total_memory_mb=65536,
        has_kvm_rw=False,
        render_nodes=(),
        has_hardware_graphics=False,
        software_vulkan_icd="/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
        has_osmesa=True,
        default_shader_cache_dir=str(tmp_path / "mesa_cache"),
    )
    egl_from_mj = ProcessConfig.resolve_software_render_env(
        "opengl",
        total_local_workers=1,
        host=soft_host,
        explicit_env={"MUJOCO_GL": "egl"},
        host_env={},
    )
    assert egl_from_mj.get("PYOPENGL_PLATFORM") == "egl"
    assert "MUJOCO_GL" not in egl_from_mj

    egl_from_pygl = ProcessConfig.resolve_software_render_env(
        "opengl",
        total_local_workers=1,
        host=soft_host,
        explicit_env={"PYOPENGL_PLATFORM": "egl"},
        host_env={},
    )
    assert egl_from_pygl.get("MUJOCO_GL") == "egl"
    assert "PYOPENGL_PLATFORM" not in egl_from_pygl

    with pytest.raises(ValueError, match="Contradictory OpenGL backends"):
        ProcessConfig(env_vars={"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "osmesa"})
    with pytest.raises(ValueError, match="Contradictory OpenGL backends"):
        ProcessConfig.resolve_software_render_env(
            "opengl",
            total_local_workers=1,
            host=soft_host,
            explicit_env={"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "egl"},
            host_env={},
        )

    # F4: Spawned multi-worker BatchVectorEnv caps already-loaded OpenBLAS pools to 1.
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "6")
    vec = BatchVectorEnv(
        [_OpenBLASThreadProbeWorker, _OpenBLASThreadProbeWorker],
        in_process=False,
    )
    try:
        reports = vec.get_thread_counts()
        assert all(r["env"] == "1" for r in reports)
        for report in reports:
            for lib_fn, count in report["runtime"].items():
                assert count == 1, f"{lib_fn} reported {count} threads instead of 1"
    finally:
        vec.close()

    # F6: Eval splits omitting is_eval (e.g. maniskill_ppo_openvlaoft_quickstart)
    #     derive is_eval=True so eval video recording does not skip frames.
    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/embodiment"))
    with initialize_config_dir(
        config_dir=str(root / "examples/embodiment/config"), version_base="1.1"
    ):
        ms_cfg = compose(config_name="maniskill_ppo_openvlaoft_quickstart")
    eval_dict = OmegaConf.to_container(ms_cfg.env.eval, resolve=False)
    assert isinstance(eval_dict, dict)
    assert eval_dict.get("is_eval") is None
    assert eval_dict["video_cfg"]["save_video"] is True
    resolve_embodied_env_defaults(
        "maniskill",
        eval_dict,
        OmegaConf.to_container(ms_cfg, resolve=False),
        mode="eval",
    )
    assert eval_dict["is_eval"] is True
    assert resolve_skip_intermediate_renders(eval_dict) is False


@pytest.mark.skipif(sys.platform != "linux", reason="Linux /proc/self/maps BLAS probe")
def test_apply_in_child_caps_mkl_via_c_abi(tmp_path):
    """Verify MKL thread capping calls C MKL_Set_Num_Threads, not Fortran mkl_set_num_threads."""
    import shutil
    import subprocess

    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("C compiler unavailable for MKL ABI shared-library test")

    src_path = tmp_path / "mkl_abi_probe.c"
    lib_path = tmp_path / "libmkl_rt.so"
    src_path.write_text(
        "static volatile int g_threads = 8;\n"
        "void MKL_Set_Num_Threads(int nt) { g_threads = nt; }\n"
        "int MKL_Get_Max_Threads(void) { return g_threads; }\n"
        "void mkl_set_num_threads(const int *nt) { g_threads = *nt; }\n",
        encoding="utf-8",
    )
    subprocess.run(
        [cc, "-shared", "-fPIC", str(src_path), "-o", str(lib_path)],
        check=True,
    )

    probe_code = (
        "import ctypes, sys\n"
        "from rlinf.envs.process import ProcessConfig\n"
        "lib = ctypes.CDLL(sys.argv[1])\n"
        "lib.MKL_Get_Max_Threads.restype = ctypes.c_int\n"
        "assert lib.MKL_Get_Max_Threads() == 8\n"
        "ProcessConfig(num_threads=1).apply_in_child(before_init=True)\n"
        "assert lib.MKL_Get_Max_Threads() == 1, lib.MKL_Get_Max_Threads()\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code, str(lib_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Expected exit code 0, got {proc.returncode}; "
        f"stdout={proc.stdout!r}, stderr={proc.stderr!r}"
    )

    # Verify per-library prefix dispatch skips libmkl_intel_* and prefers
    # already-loaded threadpoolctl on Linux too.
    import builtins
    import ctypes
    import io

    from rlinf.envs.process import ProcessConfig

    fake_maps = "\n".join(
        [
            "7f0000000000-7f0000001000 r-xp 00000000 00:00 1 /usr/lib/libmkl_intel_lp64.so.2",
            "7f0000002000-7f0000003000 r-xp 00000000 00:00 2 /usr/lib/libmkl_rt.so.2",
            "7f0000004000-7f0000005000 r-xp 00000000 00:00 3 /usr/lib/libiomp5.so",
        ]
    )
    opened_libs: list[tuple[str, int | None]] = []
    called_symbols: list[tuple[str, str, int]] = []

    class _FakeSetter:
        def __init__(self, path: str, sym: str) -> None:
            self._path = path
            self._sym = sym
            self.argtypes: list[Any] = []
            self.restype: Any = None

        def __call__(self, value: int) -> None:
            called_symbols.append((os.path.basename(self._path), self._sym, value))

    class _FakeLib:
        def __init__(self, path: str) -> None:
            self._path = path
            if "libmkl_rt" in path:
                self.MKL_Set_Num_Threads = _FakeSetter(path, "MKL_Set_Num_Threads")
                self.mkl_set_num_threads = _FakeSetter(path, "mkl_set_num_threads")
            elif "libiomp5" in path:
                self.omp_set_num_threads = _FakeSetter(path, "omp_set_num_threads")

    real_open = builtins.open

    def _fake_open(file, *args, **kwargs):
        if file == "/proc/self/maps":
            return io.StringIO(fake_maps)
        return real_open(file, *args, **kwargs)

    def _fake_cdll(path, mode=ctypes.DEFAULT_MODE, *args, **kwargs):
        opened_libs.append((path, mode))
        return _FakeLib(path)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "platform", "linux")
        mp.delitem(sys.modules, "threadpoolctl", raising=False)
        mp.setattr(builtins, "open", _fake_open)
        mp.setattr(ctypes, "CDLL", _fake_cdll)
        ProcessConfig._apply_runtime_blas_thread_limits(2)

        expected_mode = getattr(os, "RTLD_NOLOAD", ctypes.DEFAULT_MODE)
        assert opened_libs == [
            ("/usr/lib/libmkl_rt.so.2", expected_mode),
            ("/usr/lib/libiomp5.so", expected_mode),
        ]
        assert called_symbols == [
            ("libmkl_rt.so.2", "MKL_Set_Num_Threads", 2),
            ("libiomp5.so", "omp_set_num_threads", 2),
        ]

        tpc_calls: list[int] = []
        mp.setitem(
            sys.modules,
            "threadpoolctl",
            type(
                "_FakeThreadpoolctl",
                (),
                {
                    "threadpool_limits": staticmethod(
                        lambda *, limits: tpc_calls.append(limits)
                    )
                },
            )(),
        )
        opened_libs.clear()
        ProcessConfig._apply_runtime_blas_thread_limits(1)
        assert tpc_calls == [1]
        assert opened_libs == []


def test_robotwin_chunk_rewards_and_dones_align_with_valid_action_mask(monkeypatch):
    from types import SimpleNamespace

    from rlinf.envs.sim.robotwin.robotwin_env import RoboTwinEnv

    monkeypatch.setattr(
        RoboTwinEnv, "device", property(lambda self: torch.device("cpu"))
    )
    env = object.__new__(RoboTwinEnv)
    env.num_envs = 2
    env.auto_reset = True
    env.ignore_terminations = False
    env.use_custom_reward = True
    env.use_rel_reward = False
    env.record_metrics = True
    env.skip_intermediate_renders = True
    env.cfg = OmegaConf.create(
        {
            "reward_coef": 2.0,
            "max_episode_steps": 2,
            "is_eval": False,
        }
    )
    env.prev_step_reward = torch.zeros(2, dtype=torch.float32)
    env._elapsed_steps = torch.zeros(2, dtype=torch.long)
    env._init_metrics()
    env._extract_obs_image = lambda raw_obs: {"states": torch.zeros(2, 1)}
    env._handle_auto_reset = lambda dones, obs, infos: (
        {"states": torch.ones(2, 1)},
        {**infos, "final_observation": obs, "final_info": infos},
    )
    env.venv = SimpleNamespace(
        step=lambda actions: (
            [{} for _ in range(2)],
            [np.array([0], dtype=np.float32), np.array([0], dtype=np.float32)],
            [np.array([1], dtype=np.int32), np.array([0], dtype=np.int32)],
            [np.array([0], dtype=np.int32), np.array([0], dtype=np.int32)],
            [
                {"success": True, "executed_action_count": 2},
                {"success": False, "executed_action_count": 4},
            ],
        )
    )

    _, rewards, terminations, truncations, infos = env.chunk_step(
        np.zeros((2, 4, 7), dtype=np.float32)
    )

    assert rewards.tolist() == [[0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    assert terminations.tolist() == [
        [False, True, False, False],
        [False, False, False, False],
    ]
    # Natural termination on slot 0 at max_episode_steps must not also set truncation.
    assert truncations.tolist() == [
        [False, False, False, False],
        [False, False, False, True],
    ]
    assert infos[-1]["final_info"]["episode"]["episode_len"].tolist() == [2, 4]
    assert infos[-1]["valid_action_mask"].tolist() == [
        [True, True, False, False],
        [True, True, True, True],
    ]

    # use_custom_reward=False with NumPy step_reward and ignore_terminations=True with
    # mid-chunk truncation must not crash and must retain truncated executed_action_count.
    env_np = object.__new__(RoboTwinEnv)
    env_np.num_envs = 2
    env_np.auto_reset = False
    env_np.ignore_terminations = True
    env_np.use_custom_reward = False
    env_np.use_rel_reward = False
    env_np.record_metrics = True
    env_np.skip_intermediate_renders = True
    env_np.cfg = OmegaConf.create(
        {
            "reward_coef": 1.0,
            "max_episode_steps": 10,
            "is_eval": True,
        }
    )
    env_np.prev_step_reward = torch.zeros(2, dtype=torch.float32)
    env_np._elapsed_steps = torch.zeros(2, dtype=torch.long)
    env_np._init_metrics()
    env_np._extract_obs_image = lambda raw_obs: {"states": torch.zeros(2, 1)}
    env_np.venv = SimpleNamespace(
        step=lambda actions: (
            [{} for _ in range(2)],
            np.array([1.5, 0.0], dtype=np.float32),
            np.array([1, 0], dtype=np.int32),
            np.array([1, 0], dtype=np.int32),
            [
                {"success": True, "executed_action_count": 2},
                {"success": False, "executed_action_count": 4},
            ],
        )
    )
    _, np_rewards, np_terms, np_truncs, np_infos = env_np.chunk_step(
        np.zeros((2, 4, 7), dtype=np.float32)
    )
    assert np_rewards.tolist() == [[0.0, 1.5, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    assert not np_terms.any()
    assert np_truncs.tolist() == [
        [False, True, False, False],
        [False, False, False, False],
    ]
    assert env_np._elapsed_steps.tolist() == [2, 4]
    assert np_infos[-1]["valid_action_mask"].tolist() == [
        [True, True, False, False],
        [True, True, True, True],
    ]

    # scatter_at_last_valid_step branchless edge cases: zero counts and zero chunk_size.
    from rlinf.envs.utils import scatter_at_last_valid_step

    scattered = scatter_at_last_valid_step(
        torch.tensor([5.0, 1.0, 3.0]), 4, counts=[0, 2, 4]
    )
    assert scattered.tolist() == [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 3.0],
    ]
    assert scatter_at_last_valid_step(
        torch.tensor([1.0, 2.0]), 0, counts=[0, 0]
    ).shape == (
        2,
        0,
    )


def test_dexjoco_chunk_dones_align_with_valid_action_mask(tmp_path):
    import pickle
    from types import SimpleNamespace

    from rlinf.envs.sim.dexjoco.dexjoco_env import DexJoCoEnv
    from rlinf.envs.wrappers.collect_episode import CollectEpisode

    env = object.__new__(DexJoCoEnv)
    env.num_envs = 2
    env.auto_reset = True
    env.ignore_terminations = False
    env.cfg = OmegaConf.create(
        {"is_eval": False, "data_collection": {"enabled": False}}
    )
    env.video_cfg = OmegaConf.create({"save_video": False})
    env.env = SimpleNamespace(
        set_render_countdown=lambda *args, **kwargs: None,
        is_closed=True,
        close=lambda: None,
    )
    env._terminated = np.array([False, False], dtype=bool)
    env._truncated = np.array([False, False], dtype=bool)

    step_idx = {"n": 0}

    def fake_step(actions, auto_reset=False):
        del actions, auto_reset
        step_idx["n"] += 1
        if step_idx["n"] == 2:
            env._terminated[0] = True
        reward = torch.tensor([1.0 if step_idx["n"] == 2 else 0.0, 0.0])
        return (
            {"states": torch.zeros(2, 1)},
            reward,
            torch.as_tensor(env._terminated.copy()),
            torch.as_tensor(env._truncated.copy()),
            {},
        )

    env.step = fake_step
    env._handle_auto_reset = lambda dones, obs, infos: (obs, infos)

    _, rewards, terminations, truncations, infos = env.chunk_step(
        np.zeros((2, 4, 7), dtype=np.float32)
    )

    assert rewards.tolist() == [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    assert terminations.tolist() == [
        [False, True, False, False],
        [False, False, False, False],
    ]
    assert not truncations.any()
    assert infos[-1]["valid_action_mask"].tolist() == [
        [True, True, False, False],
        [True, True, True, True],
    ]

    # Eval DexJoCo wrapped in CollectEpisode must emit valid_action_mask so mid-chunk
    # auto-reset does not leak discarded tail actions into the next episode.
    eval_env = object.__new__(DexJoCoEnv)
    eval_env.num_envs = 1
    eval_env.auto_reset = True
    eval_env.ignore_terminations = False
    eval_env.cfg = OmegaConf.create(
        {"is_eval": True, "data_collection": {"enabled": True}}
    )
    eval_env.video_cfg = OmegaConf.create({"save_video": False})
    eval_env.env = SimpleNamespace(
        set_render_countdown=lambda *args, **kwargs: None,
        is_closed=True,
        close=lambda: None,
    )
    eval_env._terminated = np.array([False], dtype=bool)
    eval_env._truncated = np.array([False], dtype=bool)
    eval_state = {"chunk": 0, "step": 0}

    def eval_reset():
        eval_env._terminated[:] = False
        eval_env._truncated[:] = False
        return {"states": torch.tensor([[0.0]])}, {}

    def eval_step(actions, auto_reset=False):
        del actions, auto_reset
        eval_state["step"] += 1
        step_in_chunk = eval_state["step"]
        if eval_state["chunk"] == 0:
            if step_in_chunk == 2:
                eval_env._terminated[0] = True
            obs_val = float(min(step_in_chunk, 3))
        else:
            if step_in_chunk == 4:
                eval_env._terminated[0] = True
            obs_val = float(100 + step_in_chunk)
        return (
            {"states": torch.tensor([[obs_val]])},
            torch.tensor([1.0 if eval_env._terminated[0] else 0.0]),
            torch.as_tensor(eval_env._terminated.copy()),
            torch.as_tensor(eval_env._truncated.copy()),
            {},
        )

    def eval_auto_reset(dones, obs, infos):
        del dones, obs, infos
        eval_env._terminated[:] = False
        eval_env._truncated[:] = False
        if eval_state["chunk"] == 0:
            final_obs = {"states": torch.tensor([[2.0]])}
            reset_obs = {"states": torch.tensor([[99.0]])}
        else:
            final_obs = {"states": torch.tensor([[104.0]])}
            reset_obs = {"states": torch.tensor([[199.0]])}
        eval_state["chunk"] += 1
        eval_state["step"] = 0
        return (
            reset_obs,
            {
                "final_observation": final_obs,
                "final_info": {"success": np.array([True])},
            },
        )

    eval_env.reset = eval_reset
    eval_env.step = eval_step
    eval_env._handle_auto_reset = eval_auto_reset

    collector = CollectEpisode(eval_env, str(tmp_path), num_envs=1)
    collector.reset()
    _, _, _, _, eval_infos0 = collector.chunk_step(
        np.array([[[1.0], [2.0], [3.0], [4.0]]], dtype=np.float32)
    )
    assert eval_infos0[-1]["valid_action_mask"].tolist() == [[True, True, False, False]]
    collector.chunk_step(np.array([[[11.0], [12.0], [13.0], [14.0]]], dtype=np.float32))
    collector.close()

    files = sorted(tmp_path.rglob("*_env_0_*.pkl"))
    assert len(files) == 2
    ep0 = pickle.loads(files[0].read_bytes())
    ep1 = pickle.loads(files[1].read_bytes())
    assert np.asarray(ep0["actions"]).ravel().tolist() == [1.0, 2.0]
    assert [o["states"].item() for o in ep0["observations"]] == [0.0, 1.0, 2.0]
    assert np.asarray(ep1["actions"]).ravel().tolist() == [11.0, 12.0, 13.0, 14.0]
    assert [o["states"].item() for o in ep1["observations"]] == [
        99.0,
        101.0,
        102.0,
        103.0,
        104.0,
    ]


def test_simple_process_chunk_step_emits_aligned_valid_action_mask():
    from types import SimpleNamespace

    from rlinf.envs.sim.simple.simple_env import SimpleProcess
    from rlinf.envs.sim.simple.utils import (
        SIMPLE_ACTION_CHUNK_SHAPE,
        SIMPLE_ACTION_CHUNK_SIZE,
    )

    process_cls = SimpleProcess.__ray_metadata__.modified_class
    proc = object.__new__(process_cls)
    proc.auto_reset = False
    proc.ignore_terminations = False
    proc._elapsed_steps = 0
    proc._return = 0.0
    proc._frames = None
    proc._terminal_episode = None
    proc._last_observation = {"step": 0}
    proc._native_env = SimpleNamespace(_success=True)
    proc._controller = SimpleNamespace(
        action=lambda obs, high_level: high_level,
    )
    proc._wrap_observation = lambda obs, *, reset: {
        "states": torch.tensor([[float(obs["step"])]]),
        "reset_mask": torch.tensor([reset], dtype=torch.bool),
    }

    calls = {"n": 0}

    def fake_step(low_level_action):
        del low_level_action
        calls["n"] += 1
        truncated = calls["n"] == 3
        reward = 2.0 if truncated else 0.5
        return {"step": calls["n"]}, reward, False, truncated, {"step": calls["n"]}

    proc._raw_env = SimpleNamespace(step=fake_step)

    actions = np.zeros((1, *SIMPLE_ACTION_CHUNK_SHAPE), dtype=np.float32)
    obs_list, rewards, terminations, truncations, infos = proc.chunk_step(actions)

    assert len(obs_list) == len(infos) == SIMPLE_ACTION_CHUNK_SIZE
    assert calls["n"] == 3
    expected_mask = torch.zeros((1, SIMPLE_ACTION_CHUNK_SIZE), dtype=torch.bool)
    expected_mask[0, :3] = True
    assert torch.equal(infos[-1]["valid_action_mask"], expected_mask)

    expected_rewards = torch.zeros((1, SIMPLE_ACTION_CHUNK_SIZE), dtype=torch.float32)
    expected_rewards[0, 0] = 0.5
    expected_rewards[0, 1] = 0.5
    expected_rewards[0, 2] = 2.0
    assert torch.equal(rewards, expected_rewards)
    assert not terminations.any()
    expected_truncs = torch.zeros((1, SIMPLE_ACTION_CHUNK_SIZE), dtype=torch.bool)
    expected_truncs[0, 2] = True
    assert torch.equal(truncations, expected_truncs)

    # Subsequent padding chunk when auto_reset=False emits an all-False mask.
    _, pad_rewards, pad_terms, pad_truncs, pad_infos = proc.chunk_step(actions)
    assert not pad_infos[-1]["valid_action_mask"].any()
    assert pad_infos[-1]["valid_action_mask"].shape == (1, SIMPLE_ACTION_CHUNK_SIZE)
    assert not pad_rewards.any()
    assert not pad_terms.any()
    assert not pad_truncs.any()
