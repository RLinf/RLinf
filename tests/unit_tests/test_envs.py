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
        is False
    )
    assert (
        EnvRegistry.get_config_policy("behavior").skip_intermediate_renders_default
        is False
    )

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
    assert "executed_mask" not in infos[0]
    assert infos[0]["valid_action_mask"].tolist() == [
        [True, True, False],
        [True, True, True],
    ]
    assert infos[0]["_final_observation"].tolist() == [True, False]
    assert infos[0]["final_info"]["episode"]["return"].tolist() == [1, 0]
    assert observations[0]["states"][0, 0].item() == 1
    assert infos[0]["final_observation"]["states"][0, 0].item() == 0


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

    # Training (auto_reset=True) timeout: done folds cleanly to -1, recorder exports before reset,
    # public env.reset(env_ids=...) supplies fresh post-reset obs, and episode index advances after.
    train_proc, events = _make_process(
        auto_reset=True, max_steps=2, finish_on_step=None
    )
    train_res = train_proc.chunk_step(np.zeros((1, 4, 8), dtype=np.float32))
    assert not train_res["terminations"].any()
    assert train_res["truncations"].tolist() == [[False, False, False, True]]
    assert train_res["observation"]["states"][0, 0].item() == 99.0
    assert train_res["final_observation"]["states"][0, 0].item() == 2.0
    assert events == [
        ("export_episodes", [0]),
        ("env.reset", [0]),
        ("set_episode_index", 1, [0]),
    ]

    # Training (auto_reset=True) mid-chunk success folds rewards alongside terminations onto -1.
    train_success_proc, _ = _make_process(
        auto_reset=True, max_steps=10, finish_on_step=2
    )
    train_success_res = train_success_proc.chunk_step(
        np.zeros((1, 4, 8), dtype=np.float32)
    )
    assert train_success_res["rewards"].tolist() == [[0.0, 0.0, 0.0, 1.0]]
    assert train_success_res["terminations"].tolist() == [[False, False, False, True]]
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
    pytest.importorskip("openpi")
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
    pytest.importorskip("openpi")
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

    data = get_openpi_config(cfg.actor.model.openpi.config_name).data
    assert data.eef_rot6d and data.output_action_dim == 10
    assert not data.extra_delta_transform


class _Bench2DexFakeRuntime:
    """Minimal spawnable simulator stand-in exercising Bench2DexEnv contracts."""

    def __init__(self, shard: int, stride: int, *, crash_on_chunk: bool = False):
        self.episode_index = shard
        self.episode_stride = stride
        self.crash_on_chunk = crash_on_chunk
        self.control_steps = 0
        self.last_seed = None
        self.last_reset_state_id = None
        self.terminated = False

    def _obs(self):
        import numpy as np

        frame = np.full((4, 4, 3), self.control_steps % 255, dtype=np.uint8)
        return {
            "images": {
                "cam_stereo_left": frame,
                "cam_stereo_right": frame,
                "cam_wrist_left": frame,
                "cam_wrist_right": frame,
            },
            "state": np.zeros(4, dtype=np.float32),
            "instruction": "bench2dex test task",
        }

    def _info(self, *, done: bool = False):
        info = {
            "control_steps": self.control_steps,
            "episode_return": float(done),
            "success_once": done,
            "episode_index": self.episode_index - self.episode_stride,
            "seed": self.last_seed,
            "reset_state_id": self.last_reset_state_id,
        }
        if done:
            info["metrics"] = {"stable_success": True, "final_distance_m": 0.01}
        return info

    def reset(self, seed=None, *, reset_state_id=None):
        self.last_seed = seed
        self.last_reset_state_id = reset_state_id
        self.control_steps = 0
        self.terminated = False
        self.episode_index += self.episode_stride
        return self._obs(), self._info()

    def chunk_step(self, actions, *, capture_intermediate_observations=True):
        import os

        if self.crash_on_chunk:
            os._exit(42)
        if self.terminated:
            return []
        transitions = []
        for idx in range(len(actions)):
            self.control_steps += 1
            done = self.control_steps >= 2
            self.terminated = done
            capture = (
                capture_intermediate_observations or idx == len(actions) - 1 or done
            )
            transitions.append(
                (
                    self._obs() if capture else None,
                    1.0 if done else 0.0,
                    done,
                    False,
                    self._info(done=done),
                )
            )
            if done:
                break
        return transitions

    def close(self):
        return None


def _bench2dex_failing_init_runtime():
    raise RuntimeError("boom during Bench2Dex child init")


def _bench2dex_fake_source(tmp_path):
    import yaml

    source = tmp_path / "bench2dex_src"
    (source / "scenes").mkdir(parents=True)
    (source / "robots").mkdir(parents=True)
    (source / "scenes" / "test_task.yaml").write_text(
        yaml.safe_dump(
            {
                "description": "test task",
                "metrics": {"expert_time_step": 60},
            }
        )
    )
    (source / "scenes" / "no_budget_task.yaml").write_text(
        yaml.safe_dump({"description": "no budget", "metrics": {}})
    )
    (source / "robots" / "active_dof_maps.yml").write_text(
        yaml.safe_dump(
            {
                "robots": {
                    "test_bot": {
                        "full_dof": 4,
                        "active_dof": 4,
                        "full_joint_names": ["j0", "j1", "j2", "j3"],
                        "active_indices": [0, 1, 2, 3],
                    }
                }
            }
        )
    )
    assets = tmp_path / "assets"
    assets.mkdir()
    return source, assets


def _bench2dex_base_params(source, assets):
    return {
        "source_path": str(source),
        "assets_path": str(assets),
        "task": "test_task",
        "embodiment": "test_bot",
        "collect_config": "configs/collect/default.yaml",
        "physics_dt": 0.0166666,
        "control_decimation": 3,
        "max_control_steps": None,
        "success_reward_coef": 1.0,
        "cameras": {
            "main": "cam_stereo_left",
            "extra": ["cam_stereo_right"],
            "wrist": ["cam_wrist_left", "cam_wrist_right"],
        },
    }


def test_bench2dex_spec_validation_and_episode_loading(tmp_path):
    from rlinf.envs.sim.bench2dex.spec import (
        Bench2DexSpec,
        load_episodes,
        validate_active_joint_targets,
        validate_bench2dex_env_cfg,
    )

    source, assets = _bench2dex_fake_source(tmp_path)
    params = _bench2dex_base_params(source, assets)

    spec = Bench2DexSpec.from_config(params)
    assert spec.action_dim == 4
    assert spec.max_control_steps == 30

    # Non-finite or non-positive physics_dt fails fast.
    for bad_dt in (0.0, -0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="physics_dt"):
            Bench2DexSpec.from_config({**params, "physics_dt": bad_dt})

    # Scene without expert_time_step uses fallback_control_steps.
    no_budget = Bench2DexSpec.from_config(
        {**params, "task": "no_budget_task"}, fallback_control_steps=12
    )
    assert no_budget.max_control_steps == 12

    # Anchor pool + seeded manifest loading.
    anchors = tmp_path / "anchors"
    anchors.mkdir()
    (anchors / "episode_000002.hdf5").write_bytes(b"a")
    (anchors / "episode_000001.hdf5").write_bytes(b"b")
    loaded = load_episodes({"anchor_dir": str(anchors)})
    assert [ep.anchor_hdf5.name for ep in loaded] == [
        "episode_000001.hdf5",
        "episode_000002.hdf5",
    ]
    manifest = load_episodes(
        {
            "anchor_dir": str(anchors),
            "episode_manifest": [
                {"anchor_hdf5": str(anchors / "episode_000002.hdf5"), "seed": 77}
            ],
        }
    )
    assert len(manifest) == 1 and manifest[0].seed == 77

    # validate_bench2dex_env_cfg rejects invalid success_reward_coef upfront.
    cfg = OmegaConf.create(
        {
            "rollout": {"pipeline_stage_num": 1},
            "env": {"enable_offload": False},
            "runner": {},
            "algorithm": {
                "group_size": 1,
                "adv_type": "gae",
                "reward_type": "chunk_level",
                "logprob_type": "chunk_level",
            },
        }
    )
    env_cfg = OmegaConf.create(
        {
            "total_num_envs": 2,
            "auto_reset": False,
            "ignore_terminations": False,
            "use_fixed_reset_state_ids": False,
            "max_episode_steps": 30,
            "max_steps_per_rollout_epoch": 30,
            "init_params": params,
        }
    )
    model_cfg = OmegaConf.create(
        {
            "model_type": "openpi",
            "action_dim": 4,
            "num_action_chunks": 2,
            "openpi": {
                "config_name": "pi05_bench2dex",
                "action_horizon": 2,
                "model_action_dim": 4,
                "image_keys": [
                    "base_0_rgb",
                    "base_1_rgb",
                    "left_wrist_0_rgb",
                    "right_wrist_0_rgb",
                ],
            },
        }
    )
    validate_bench2dex_env_cfg(cfg, env_cfg, model_cfg, 1, "train", actor_world_size=1)
    for bad_coef in (-1.0, float("nan"), float("inf"), True):
        bad_env = OmegaConf.create(OmegaConf.to_container(env_cfg, resolve=True))
        bad_env.init_params.success_reward_coef = bad_coef
        with pytest.raises(ValueError, match="success_reward_coef"):
            validate_bench2dex_env_cfg(
                cfg, bad_env, model_cfg, 1, "train", actor_world_size=1
            )

    with pytest.raises(ValueError, match="finite"):
        validate_active_joint_targets([[0.0, float("nan"), 0.0, 0.0]], action_dim=4)


def test_bench2dex_evaluation_channels_and_sparse_asset_split():
    from rlinf.envs.sim.bench2dex.evaluation import (
        apply_asset_split,
        configure_profile,
        normalize_profile,
    )

    assert normalize_profile("cov") == "cov_only"
    assert normalize_profile("inv") == "inv_only"
    assert normalize_profile("inv+cov") == "inv_cov"
    with pytest.raises(ValueError, match="Bench2Dex channel"):
        normalize_profile("bogus")

    cov_cfg = configure_profile({}, "cov")
    assert cov_cfg["spatial"]["object_pose"]["enabled"] is True
    assert cov_cfg["appearance"]["background"]["enabled"] is False

    inv_cfg = configure_profile({}, "inv")
    assert inv_cfg["appearance"]["background"]["enabled"] is True
    assert inv_cfg["spatial"]["object_pose"]["enabled"] is False

    # apply_asset_split must safely populate sparse configs without KeyError.
    sparse = apply_asset_split({}, "seen")
    assert sparse["asset_split"] == "seen"
    assert sparse["appearance"]["background"]["asset_split"] == "seen"
    assert sparse["appearance"]["table_surface"]["asset_split"] == "seen"
    assert sparse["clutter"]["tabletop"]["asset_split"] == "seen"


def test_bench2dex_gpu_routing_and_isaac_env_cleanup(tmp_path, monkeypatch):
    import sys
    import types

    from rlinf.envs.sim.bench2dex.runtime import (
        _resolve_physical_gpu,
        launch_bench2dex_app,
    )
    from rlinf.envs.sim.bench2dex.spec import Bench2DexSpec

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    assert _resolve_physical_gpu("cuda:0") == 2
    assert _resolve_physical_gpu("cuda:1") == 5
    with pytest.raises(ValueError, match="outside CUDA_VISIBLE_DEVICES"):
        _resolve_physical_gpu("cuda:2")
    with pytest.raises(ValueError, match="nonnegative"):
        _resolve_physical_gpu("cuda:-1")

    source, assets = _bench2dex_fake_source(tmp_path)
    params = _bench2dex_base_params(source, assets)
    params["device"] = "cuda:1"
    spec = Bench2DexSpec.from_config(params)

    monkeypatch.setenv("ISAAC_PATH", "/stale/isaac")
    monkeypatch.setenv("EXP_PATH", "/stale/exp")
    monkeypatch.setenv("CARB_APP_PATH", "/stale/carb")

    captured = {}

    class _FakeAppLauncher:
        def __init__(self, args):
            captured["args"] = args
            captured["env_cleared"] = all(
                k not in os.environ for k in ("ISAAC_PATH", "EXP_PATH", "CARB_APP_PATH")
            )
            self.app = types.SimpleNamespace(close=lambda: None)

    import importlib.util
    import os

    isaaclab_mod = types.ModuleType("isaaclab")
    isaaclab_app_mod = types.ModuleType("isaaclab.app")
    isaaclab_app_mod.AppLauncher = _FakeAppLauncher
    isaaclab_mod.app = isaaclab_app_mod
    utils_mod = types.ModuleType("utils")
    rendering_mod = types.ModuleType("utils.isaac_rendering")
    rendering_mod.configure_headless_camera_parity_experience = lambda *a, **k: None
    utils_mod.isaac_rendering = rendering_mod

    sdk_root = tmp_path / "fake_isaacsim"
    (sdk_root / "kit").mkdir(parents=True)
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **k: (
            types.SimpleNamespace(submodule_search_locations=[str(sdk_root)])
            if name == "isaacsim"
            else orig_find_spec(name, *a, **k)
        ),
    )
    monkeypatch.setitem(sys.modules, "isaaclab", isaaclab_mod)
    monkeypatch.setitem(sys.modules, "isaaclab.app", isaaclab_app_mod)
    monkeypatch.setitem(sys.modules, "utils", utils_mod)
    monkeypatch.setitem(sys.modules, "utils.isaac_rendering", rendering_mod)
    monkeypatch.chdir(tmp_path)

    _, kit_root = launch_bench2dex_app(params, spec, shard=0)
    try:
        assert captured["env_cleared"] is True
        assert captured["args"].device == "cuda:1"
        assert "--/renderer/activeGpu=5" in captured["args"].kit_args
    finally:
        if kit_root is not None:
            import shutil

            shutil.rmtree(kit_root, ignore_errors=True)


def test_bench2dex_env_lifecycle_reset_step_and_chunk_contracts(tmp_path, monkeypatch):
    from functools import partial

    from rlinf.envs.sim.bench2dex import bench2dex_env as mod

    source, assets = _bench2dex_fake_source(tmp_path)
    params = _bench2dex_base_params(source, assets)

    def _fake_make(_cfg, _seed, shard, shards):
        return _Bench2DexFakeRuntime(shard, shards)

    monkeypatch.setattr(mod, "make_bench2dex_runtime", _fake_make)

    cfg = OmegaConf.create(
        {
            "seed": 11,
            "auto_reset": False,
            "ignore_terminations": False,
            "use_fixed_reset_state_ids": False,
            "skip_intermediate_renders": True,
            "is_eval": True,
            "rollout_epoch": 1,
            "max_episode_steps": 30,
            "init_params": params,
        }
    )
    env = mod.Bench2DexEnv(
        cfg, num_envs=2, seed_offset=0, total_num_processes=1, worker_info=None
    )
    try:
        # reset() accepts Gymnasium options=None and forwards seed.
        obs, info = env.reset(seed=123, options={"unused": True})
        assert info["seed"] == [123, 123]
        assert obs["states"].shape == (2, 4)

        # Single-step contract via Bench2DexEnv.step().
        step_obs, step_rew, step_term, step_trunc, step_info = env.step(
            torch.zeros((2, 4))
        )
        assert step_obs["states"].shape == (2, 4)
        assert step_rew.shape == (2,)
        assert not step_term.any()
        assert "action_steps" not in step_info

        # skip_intermediate_renders keeps len(obs) == len(infos) == 1
        # and omits unconsumed action_steps.
        chunk_obs, chunk_rew, chunk_term, _, chunk_infos = env.chunk_step(
            torch.zeros((2, 3, 4))
        )
        assert len(chunk_obs) == 1
        assert len(chunk_infos) == 1
        assert chunk_rew.shape == (2, 3)
        assert chunk_term.any()
        assert "action_steps" not in chunk_infos[0]

        # Multi-round eval rotation resets episode_index after completing 2 episodes.
        _, round1_info = env.reset()
        assert env._eval_round == 1
        assert round1_info["episode_index"] == [0, 1]

        # Offload rejects active episodes, succeeds once episodes terminate.
        with pytest.raises(RuntimeError, match="completed episodes"):
            env.offload()
        env.chunk_step(torch.zeros((2, 2, 4)))
        env.offload()
        assert env.env is None
        _, after_offload = env.reset()
        assert after_offload["episode_index"] == [0, 1]
    finally:
        env.close()

    # Closed env rejects reset(), step(), and chunk_step() without mutating eval round.
    prev_round = env._eval_round
    env._round_episodes_completed = env._episodes_per_round
    with pytest.raises(RuntimeError, match="closed Bench2Dex"):
        env.reset()
    assert env._eval_round == prev_round
    with pytest.raises(RuntimeError, match="closed Bench2Dex"):
        env.step(torch.zeros((2, 4)))
    with pytest.raises(RuntimeError, match="closed Bench2Dex"):
        env.chunk_step(torch.zeros((2, 2, 4)))

    # Subprocess crash (os._exit) and init-failure traceback propagation.
    def _crashing_make(_cfg, _seed, shard, shards):
        return _Bench2DexFakeRuntime(shard, shards, crash_on_chunk=(shard == 0))

    monkeypatch.setattr(mod, "make_bench2dex_runtime", _crashing_make)
    crash_env = mod.Bench2DexEnv(
        cfg, num_envs=2, seed_offset=0, total_num_processes=1, worker_info=None
    )
    try:
        crash_env.reset()
        with pytest.raises(RuntimeError, match="exit code 42"):
            crash_env.chunk_step(torch.zeros((2, 1, 4)))
    finally:
        crash_env.close()

    # Init failure closes sibling workers via _close_workers and surfaces child traceback.
    monkeypatch.setattr(
        mod,
        "make_bench2dex_runtime",
        lambda _cfg, _seed, shard, shards: (
            _bench2dex_failing_init_runtime()
            if shard == 1
            else _Bench2DexFakeRuntime(shard, shards)
        ),
    )
    with pytest.raises(RuntimeError, match="boom during Bench2Dex child init"):
        mod.Bench2DexEnv(
            cfg, num_envs=2, seed_offset=0, total_num_processes=1, worker_info=None
        )
    del partial


def test_bench2dex_run_all_channels_multi_chunk_and_fail_fast(tmp_path, monkeypatch):
    import json
    import sys
    import types
    from dataclasses import dataclass
    from pathlib import Path

    import evaluations.bench2dex.run_all_channels as runner

    assert runner.parse_gpu_ids("2,3") == ["2", "3"]
    with pytest.raises(ValueError, match="GPU IDs"):
        runner.parse_gpu_ids("0,0")
    assert runner.plan_batches(6, 2, 2, 4) == [(1, 4, 2, 2), (5, 2, 2, 2)]

    # Non-zero / non-contiguous GPU IDs must be placed directly in
    # component_placement instead of hardcoded 0..N-1.
    cmd_23 = runner.channel_command(
        tmp_path,
        "bench2dex_task22_openpi_pi05_eval",
        "none",
        4,
        1,
        tmp_path / "out",
        tmp_path,
        0,
        0,
        "unseen",
        [],
        num_envs=2,
        gpu_ids=["2", "3"],
    )
    assert r"+cluster.component_placement={env\, rollout:2\,3}" in cmd_23

    # Stub external Bench2Dex benchmark.results module for multi-chunk summary merge.
    @dataclass
    class _Row:
        scene: str
        episode_index: int
        success: bool

    bench_pkg = types.ModuleType("benchmark")
    results_mod = types.ModuleType("benchmark.results")

    def _load(directory):
        data = json.loads((directory / "rows.json").read_text())
        return [_Row(**item) for item in data]

    def _write(output, policy_name, rows):
        output.mkdir(parents=True, exist_ok=True)
        n = len(rows)
        succ = sum(r.success for r in rows)
        (output / "summary.json").write_text(
            json.dumps(
                {
                    "metadata": {
                        "policy_name": policy_name,
                        "n_episodes": n,
                        "successes": succ,
                    },
                    "core_metrics": {"completion": {"success_rate": succ / max(n, 1)}},
                }
            )
        )

    results_mod.load_episode_results = _load
    results_mod.write_results = _write
    bench_pkg.results = results_mod
    monkeypatch.setitem(sys.modules, "benchmark", bench_pkg)
    monkeypatch.setitem(sys.modules, "benchmark.results", results_mod)

    calls = []

    seen_envs = []

    def _fake_run(cmd, env=None, check=False):
        del check
        calls.append(cmd)
        seen_envs.append(env)
        out_arg = next(
            a for a in cmd if a.startswith("env.eval.init_params.output_dir=")
        )
        start = int(
            next(
                a for a in cmd if a.startswith("env.eval.init_params.start_episode=")
            ).split("=")[1]
        )
        epochs = int(
            next(a for a in cmd if a.startswith("env.eval.rollout_epoch=")).split("=")[
                1
            ]
        )
        envs = int(
            next(a for a in cmd if a.startswith("env.eval.total_num_envs=")).split("=")[
                1
            ]
        )
        channel = next(
            a
            for a in cmd
            if a.startswith("env.eval.init_params.generalization_profile=")
        ).split("=")[1]
        if channel == "cov_only":
            return types.SimpleNamespace(returncode=1)
        out_dir = Path(out_arg.split("=", 1)[1])
        # Multi-GPU runs write per-rank shards under shards/<rank:06d>.
        placement = next(
            a for a in cmd if a.startswith("+cluster.component_placement=")
        )
        shard_count = placement.split(":", 1)[1].rstrip("}").count(r"\,") + 1
        rows = [
            {"scene": "s", "episode_index": start + i, "success": (start + i) % 2 == 1}
            for i in range(epochs * envs)
        ]
        if shard_count == 1:
            shard_dirs = [out_dir]
        else:
            shard_dirs = [
                out_dir / "shards" / f"{rank:06d}" for rank in range(shard_count)
            ]
        for rank, sdir in enumerate(shard_dirs):
            sdir.mkdir(parents=True, exist_ok=True)
            (sdir / "rows.json").write_text(json.dumps(rows[rank::shard_count]))
            (sdir / "summary.json").write_text(
                json.dumps({"metadata": {"policy_name": "pi05"}})
            )
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", _fake_run)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    anchor_dir = tmp_path / "anchors"
    anchor_dir.mkdir()
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    monkeypatch.setenv("BENCH2DEX_PATH", str(src_dir))
    monkeypatch.setenv("BENCH2DEX_ANCHOR_DIR", str(anchor_dir))

    # Multi-chunk run succeeds across 2 chunks on non-zero GPUs 2,3 and stops
    # fail-fast on failing `cov` channel without launching `inv`.
    out_root = tmp_path / "out_failfast"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_all_channels",
            "bench2dex_task22_openpi_pi05_eval",
            "--channels",
            "none,cov,inv",
            "--num-episodes",
            "4",
            "--num-envs",
            "2",
            "--episodes-per-process",
            "2",
            "--gpu-id",
            "2,3",
            "--output-root",
            str(out_root),
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        runner.main()
    assert exc_info.value.code == 1
    assert all(r"+cluster.component_placement={env\, rollout:2\,3}" in c for c in calls)
    assert all("CUDA_VISIBLE_DEVICES" not in e for e in seen_envs)
    tsv_lines = (out_root / "success_rates.tsv").read_text().strip().splitlines()
    assert len(tsv_lines) == 3  # header + none (ok) + cov (failed); inv skipped
    assert tsv_lines[1].startswith("none\tok\t4\t2\t")
    assert tsv_lines[2].startswith("cov\tfailed\t")


def test_bench2dex_clear_scene_detaches_annotators_then_destroys_hydra_textures(
    monkeypatch,
):
    import sys
    import types

    from rlinf.envs.sim.bench2dex.runtime import Bench2DexRuntime

    events = []

    omni_mod = types.ModuleType("omni")
    rep_pkg = types.ModuleType("omni.replicator")
    rep_core = types.ModuleType("omni.replicator.core")

    def _destroy(*args, **kwargs):
        events.append(("destroy_hydra_textures", args, kwargs))

    rep_core.vp_manager = types.SimpleNamespace(destroy_hydra_textures=_destroy)
    rep_pkg.core = rep_core
    omni_mod.replicator = rep_pkg
    monkeypatch.setitem(sys.modules, "omni", omni_mod)
    monkeypatch.setitem(sys.modules, "omni.replicator", rep_pkg)
    monkeypatch.setitem(sys.modules, "omni.replicator.core", rep_core)

    annotator = types.SimpleNamespace(
        detach=lambda paths: events.append(("annotator.detach", list(paths)))
    )
    registry = {"rgb": [annotator]}
    cam = types.SimpleNamespace(
        _render_product_paths=["/Render/OmniverseKit/HydraTextures/Replicator"],
        _rep_registry=registry,
    )

    rt = object.__new__(Bench2DexRuntime)
    rt.camera_rig = types.SimpleNamespace(
        _cameras={"cam0": cam},
        close=lambda: events.append(("camera_rig.close",)),
    )
    rt.contact_reader = types.SimpleNamespace(
        close=lambda: events.append(("contact_reader.close",))
    )
    rt.runtime = None
    rt._clear_scene()

    assert registry == {}
    assert events == [
        ("annotator.detach", ["/Render/OmniverseKit/HydraTextures/Replicator"]),
        ("destroy_hydra_textures", (), {}),
        ("camera_rig.close",),
        ("contact_reader.close",),
    ]


@pytest.mark.parametrize(
    ("config_dir_rel", "config_name"),
    [
        ("examples/embodiment/config", "bench2dex_task22_ppo_openpi_pi05"),
        ("examples/embodiment/config", "bench2dex_task22_critic_warmup_openpi_pi05"),
        ("examples/embodiment/config", "bench2dex_task22_async_ppo_openpi_pi05"),
        ("examples/embodiment/config", "bench2dex_task64_ppo_openpi_pi05"),
        ("examples/embodiment/config", "bench2dex_task64_async_ppo_openpi_pi05"),
        ("examples/embodiment/config", "bench2dex_task64_grpo_openpi_pi05"),
        ("tests/e2e_tests/embodied", "bench2dex_ppo_openpi_pi05"),
        ("tests/e2e_tests/embodied", "bench2dex_async_ppo_openpi_pi05"),
        ("tests/e2e_tests/evaluations", "bench2dex_openpi_pi05_eval"),
    ],
)
def test_bench2dex_recipes_compose_and_validate(
    tmp_path, monkeypatch, config_dir_rel, config_name
):
    from pathlib import Path
    from types import SimpleNamespace

    import yaml
    from hydra import compose, initialize_config_dir

    import rlinf.config as config_module

    root = Path(__file__).resolve().parents[2]
    source = tmp_path / "bench2dex_src"
    (source / "scenes").mkdir(parents=True)
    (source / "robots").mkdir(parents=True)
    (source / "scenes" / "22_tool_box_loading.yaml").write_text(
        yaml.safe_dump({"description": "t22", "metrics": {"expert_time_step": 1362}})
    )
    (source / "scenes" / "64_sports_ball_cup_sort.yaml").write_text(
        yaml.safe_dump({"description": "t64", "metrics": {"expert_time_step": 1330}})
    )
    (source / "robots" / "active_dof_maps.yml").write_text(
        yaml.safe_dump(
            {
                "robots": {
                    "multi_panda_with_orca": {
                        "full_dof": 40,
                        "active_dof": 40,
                        "full_joint_names": [f"j{i}" for i in range(40)],
                        "active_indices": list(range(40)),
                    },
                    "multi_panda_with_allegro": {
                        "full_dof": 32,
                        "active_dof": 32,
                        "full_joint_names": [f"j{i}" for i in range(32)],
                        "active_indices": list(range(32)),
                    },
                }
            }
        )
    )
    assets = tmp_path / "assets"
    assets.mkdir()
    anchors = tmp_path / "anchors"
    anchors.mkdir()
    monkeypatch.setenv("REPO_PATH", str(root))
    monkeypatch.setenv("BENCH2DEX_PATH", str(source))
    monkeypatch.setenv("BENCH2DEX_ASSETS_PATH", str(assets))
    monkeypatch.setenv("BENCH2DEX_ANCHOR_DIR", str(anchors))
    monkeypatch.setenv("BENCH2DEX_PI05_PATH", str(tmp_path / "pi05"))
    monkeypatch.setattr(config_module, "Cluster", lambda: None)
    monkeypatch.setattr(
        config_module,
        "EmbodiedComponentPlacement",
        lambda _cfg, _cluster: SimpleNamespace(get_world_size=lambda _name: 1),
    )

    with initialize_config_dir(
        config_dir=str(root / config_dir_rel), version_base=None
    ):
        cfg = compose(config_name=config_name)
    validate_embodied_cfg(cfg)

    # Invalid algorithm.bootstrap_type fails fast in validate_embodied_cfg.
    if not (
        cfg.runner.get("only_eval", False)
        or cfg.runner.get("task_type") == "embodied_eval"
    ):
        bad_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        bad_cfg.algorithm.bootstrap_type = "invalid_mode"
        with pytest.raises(ValueError, match="Unsupported bootstrap_type"):
            validate_embodied_cfg(bad_cfg)
