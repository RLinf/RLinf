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

"""Unit tests for RoboDojoEnv in-process and Ray-backed runtime bridges."""

import os
import sys
import types
from types import MethodType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rlinf.envs.sim.robodojo import robodojo_env as mod
from rlinf.envs.sim.robodojo.robodojo_env import RoboDojoEnv, _RemoteVectorEnv


def _make_cfg(assets_path: str | None = None, *, random_task: bool = True):
    return OmegaConf.create(
        {
            "seed": 0,
            "is_eval": True,
            "use_fixed_reset_state_ids": True,
            "group_size": 1,
            "max_episode_steps": 10,
            "max_steps_per_rollout_epoch": 10,
            "use_rel_reward": False,
            "use_custom_reward": False,
            "reward_coef": 1.0,
            "auto_reset": False,
            "ignore_terminations": False,
            "video_cfg": {"save_video": False},
            "init_params": {"use_wrist_cam": False},
            "assets_path": assets_path,
            "task_config": {
                "task_name": "put_bottles_into_dustbin",
                "random": random_task,
            },
        }
    )


def _fake_obs(n_envs: int) -> list[dict]:
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    state = np.zeros((6,), dtype=np.float32)
    return [
        {"full_image": image, "state": state, "instruction": "put bottles"}
        for _ in range(n_envs)
    ]


class _FakeVectorEnv:
    def __init__(self, task_config, n_envs, env_seeds):
        self.task_config = task_config
        self.n_envs = n_envs
        self.env_seeds = list(env_seeds)
        self.assets_root_at_init = os.environ.get("ROBODOJO_ASSETS_ROOT")
        self.closed_calls: list[bool] = []
        self.check_seeds_calls: list[list[int]] = []
        self.reset_calls: list[tuple] = []

    def check_seeds(self, seeds):
        self.check_seeds_calls.append(list(seeds))
        return [True for _ in seeds]

    def reset(self, env_idx=None, env_seeds=None):
        self.reset_calls.append((env_idx, env_seeds))

    def get_obs(self):
        return _fake_obs(self.n_envs)

    def step(self, actions):
        n = self.n_envs
        return (
            _fake_obs(n),
            np.zeros((n,), dtype=np.float32),
            np.zeros((n,), dtype=bool),
            np.zeros((n,), dtype=bool),
            [{"success": False} for _ in range(n)],
        )

    def close(self, clear_cache=True):
        self.closed_calls.append(clear_cache)


def _install_fake_robodojo_runtime(monkeypatch):
    bridge_mod = types.ModuleType("robodojo_runtime.bridge")
    bridge_mod.VectorEnv = _FakeVectorEnv
    pkg_mod = types.ModuleType("robodojo_runtime")
    pkg_mod.bridge = bridge_mod
    monkeypatch.setitem(sys.modules, "robodojo_runtime", pkg_mod)
    monkeypatch.setitem(sys.modules, "robodojo_runtime.bridge", bridge_mod)


class _FakeActorHandle:
    def __init__(self, *, ready_exc: BaseException | None = None):
        self.ready_exc = ready_exc
        self.calls: list[tuple] = []
        self.ready = SimpleNamespace(remote=self._ready)
        self.reset = SimpleNamespace(remote=self._reset)
        self.get_obs = SimpleNamespace(remote=self._get_obs)
        self.step = SimpleNamespace(remote=self._step)
        self.check_seeds = SimpleNamespace(remote=self._check_seeds)
        self.close = SimpleNamespace(remote=self._close)

    def _ready(self):
        self.calls.append(("ready",))
        if self.ready_exc is not None:
            return ("raise", self.ready_exc)
        return ("ok", None)

    def _reset(self, env_idx=None, env_seeds=None):
        self.calls.append(("reset", env_idx, env_seeds))
        return ("ok", None)

    def _get_obs(self):
        self.calls.append(("get_obs",))
        return ("ok", _fake_obs(1))

    def _step(self, actions):
        self.calls.append(("step", actions.shape))
        return (
            "ok",
            (
                _fake_obs(1),
                np.zeros((1,), dtype=np.float32),
                np.zeros((1,), dtype=bool),
                np.zeros((1,), dtype=bool),
                [{"success": False}],
            ),
        )

    def _check_seeds(self, seeds):
        self.calls.append(("check_seeds", list(seeds)))
        return ("ok", [True for _ in seeds])

    def _close(self, clear_cache=True):
        self.calls.append(("close", clear_cache))
        return ("ok", None)


_FAKE_NODE_ID = "1" * 56


def _patch_ray_actor(monkeypatch, actor: _FakeActorHandle):
    spawned: list[dict] = []
    killed: list[tuple] = []
    state = {"initialized": True}

    def fake_options(**opts):
        def fake_remote(task_config, n_envs, env_seeds):
            spawned.append(
                {
                    "opts": opts,
                    "task_config": task_config,
                    "n_envs": n_envs,
                    "env_seeds": list(env_seeds),
                }
            )
            return actor

        return SimpleNamespace(remote=fake_remote)

    def fake_get(ref):
        status, payload = ref
        if status == "raise":
            raise payload
        return payload

    def fake_kill(handle, no_restart=False):
        killed.append((handle, no_restart))

    monkeypatch.setattr(mod.RoboDojoProcess, "options", staticmethod(fake_options))
    monkeypatch.setattr(
        mod.ray,
        "get_runtime_context",
        lambda: SimpleNamespace(get_node_id=lambda: _FAKE_NODE_ID),
    )
    monkeypatch.setattr(mod.ray, "get", fake_get)
    monkeypatch.setattr(mod.ray, "kill", fake_kill)
    monkeypatch.setattr(mod.ray, "is_initialized", lambda: state["initialized"])
    return spawned, killed, state


def test_robodojo_in_process_mode_uses_direct_vector_env_without_ray(
    monkeypatch, tmp_path
):
    _install_fake_robodojo_runtime(monkeypatch)
    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", "")
    monkeypatch.delenv("ROBODOJO_ASSETS_ROOT")
    monkeypatch.setattr(
        mod.ray,
        "get",
        lambda *_args, **_kwargs: pytest.fail("Ray must not be called in-process"),
    )
    monkeypatch.setattr(
        mod.ray,
        "kill",
        lambda *_args, **_kwargs: pytest.fail("Ray must not be called in-process"),
    )

    assets_dir = tmp_path / "assets_root"
    assets_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    curobo_roots: list[str] = []
    monkeypatch.setattr(
        mod, "_create_curobo_configs", lambda root: curobo_roots.append(root)
    )

    env = RoboDojoEnv(
        _make_cfg(assets_path="assets_root"),
        num_envs=1,
        seed_offset=0,
        total_num_processes=1,
        worker_info=None,
        record_metrics=False,
    )

    assert isinstance(env.venv, _FakeVectorEnv)
    expected_root = str(assets_dir.resolve())
    assert curobo_roots == [expected_root]
    assert env.venv.assets_root_at_init == expected_root
    assert os.environ["ROBODOJO_ASSETS_ROOT"] == expected_root
    assert os.environ["OMNI_KIT_ACCEPT_EULA"] == "YES"

    venv = env.venv
    env.offload(clear_cache=False)
    env.close(clear_cache=True)
    assert env.venv is None
    assert venv.closed_calls == [False]


def test_robodojo_close_is_idempotent_when_bridge_close_raises(monkeypatch):
    class _FailingCloseVectorEnv(_FakeVectorEnv):
        def close(self, clear_cache=True):
            super().close(clear_cache)
            raise RuntimeError("bridge close failed")

    bridge_mod = types.ModuleType("robodojo_runtime.bridge")
    bridge_mod.VectorEnv = _FailingCloseVectorEnv
    pkg_mod = types.ModuleType("robodojo_runtime")
    pkg_mod.bridge = bridge_mod
    monkeypatch.setitem(sys.modules, "robodojo_runtime", pkg_mod)
    monkeypatch.setitem(sys.modules, "robodojo_runtime.bridge", bridge_mod)
    monkeypatch.setattr(mod, "_create_curobo_configs", lambda _root: None)

    env = RoboDojoEnv(
        _make_cfg(assets_path=None),
        num_envs=1,
        seed_offset=0,
        total_num_processes=1,
        worker_info=None,
        record_metrics=False,
    )
    venv = env.venv

    with pytest.raises(RuntimeError, match="bridge close failed"):
        env.close(clear_cache=False)
    assert env.venv is None

    env.close(clear_cache=True)
    assert venv.closed_calls == [False]


def test_robodojo_worker_mode_uses_remote_vector_env(monkeypatch, tmp_path):
    actor = _FakeActorHandle()
    spawned, killed, _ray_state = _patch_ray_actor(monkeypatch, actor)
    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    monkeypatch.setattr(mod, "_create_curobo_configs", lambda _root: None)

    assets_dir = tmp_path / "assets_root"
    assets_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    env = RoboDojoEnv(
        _make_cfg(assets_path="assets_root"),
        num_envs=1,
        seed_offset=0,
        total_num_processes=1,
        worker_info=SimpleNamespace(rank=0),
        record_metrics=False,
    )

    assert isinstance(env.venv, _RemoteVectorEnv)
    assert len(spawned) == 1
    strategy = spawned[0]["opts"]["scheduling_strategy"]
    assert strategy.node_id == _FAKE_NODE_ID
    assert strategy.soft is False
    assert spawned[0]["opts"]["runtime_env"]["env_vars"]["ROBODOJO_ASSETS_ROOT"] == str(
        assets_dir.resolve()
    )
    assert (
        spawned[0]["opts"]["runtime_env"]["env_vars"]["OMNI_KIT_ACCEPT_EULA"] == "YES"
    )
    assert ("ready",) in actor.calls
    obs, _infos = env.reset()
    assert obs["main_images"].shape == (1, 4, 4, 3)
    assert any(call[0] == "reset" for call in actor.calls)
    assert ("get_obs",) in actor.calls

    env.close(clear_cache=False)
    env.close(clear_cache=True)
    assert env.venv is None
    assert ("close", False) in actor.calls
    assert killed == [(actor, True)]

    # Closing after Ray shuts down must be a safe no-op.
    actor2 = _FakeActorHandle()
    _spawned2, killed2, ray_state2 = _patch_ray_actor(monkeypatch, actor2)
    remote = _RemoteVectorEnv({}, 1, [0], {})
    actor2.calls.clear()
    ray_state2["initialized"] = False
    remote.close(clear_cache=True)
    assert actor2.calls == []
    assert killed2 == []


def test_remote_vector_env_kills_actor_when_ready_fails(monkeypatch):
    actor = _FakeActorHandle(ready_exc=RuntimeError("bridge boot failed"))
    _spawned, killed, _state = _patch_ray_actor(monkeypatch, actor)

    with pytest.raises(RuntimeError, match="bridge boot failed"):
        _RemoteVectorEnv({}, 1, [0], {})

    assert killed == [(actor, True)]


def test_robodojo_subclass_can_override_init_reset_state_ids(monkeypatch):
    _install_fake_robodojo_runtime(monkeypatch)
    monkeypatch.setattr(mod, "_create_curobo_configs", lambda _root: None)

    class _CustomRoboDojoEnv(RoboDojoEnv):
        def _init_reset_state_ids(self) -> None:
            self.reset_state_ids = np.array([42], dtype=np.int64)

    env = _CustomRoboDojoEnv(
        _make_cfg(assets_path=None, random_task=False),
        num_envs=1,
        seed_offset=0,
        total_num_processes=1,
        worker_info=None,
        record_metrics=False,
    )

    assert isinstance(env.venv, _FakeVectorEnv)
    assert env.reset_state_ids.tolist() == [42]
    env.close(clear_cache=False)


def test_robodojo_empty_assets_path_does_not_resolve_cwd(monkeypatch):
    _install_fake_robodojo_runtime(monkeypatch)
    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", "")
    curobo_roots: list[str] = []
    monkeypatch.setattr(
        mod, "_create_curobo_configs", lambda root: curobo_roots.append(root)
    )

    env = RoboDojoEnv(
        _make_cfg(assets_path=""),
        num_envs=1,
        seed_offset=0,
        total_num_processes=1,
        worker_info=None,
        record_metrics=False,
    )

    assert curobo_roots == []
    assert env.venv.assets_root_at_init == ""
    env.close(clear_cache=False)


def test_robodojo_in_process_reset_retries_unstable_scene(monkeypatch):
    class UnStableError(RuntimeError):
        pass

    class _FlakyVectorEnv(_FakeVectorEnv):
        def __init__(self, task_config, n_envs, env_seeds):
            super().__init__(task_config, n_envs, env_seeds)
            self.attempts = 0

        def reset(self, env_idx=None, env_seeds=None):
            self.attempts += 1
            super().reset(env_idx=env_idx, env_seeds=env_seeds)
            if self.attempts == 1:
                raise UnStableError("layout drifted")

    bridge_mod = types.ModuleType("robodojo_runtime.bridge")
    bridge_mod.VectorEnv = _FlakyVectorEnv
    pkg_mod = types.ModuleType("robodojo_runtime")
    pkg_mod.bridge = bridge_mod
    monkeypatch.setitem(sys.modules, "robodojo_runtime", pkg_mod)
    monkeypatch.setitem(sys.modules, "robodojo_runtime.bridge", bridge_mod)
    monkeypatch.setattr(mod, "_create_curobo_configs", lambda _root: None)

    env = RoboDojoEnv(
        _make_cfg(assets_path=None),
        num_envs=1,
        seed_offset=0,
        total_num_processes=1,
        worker_info=None,
        record_metrics=False,
    )

    obs, _infos = env.reset()
    assert env.venv.attempts == 2
    assert obs["main_images"].shape == (1, 4, 4, 3)
    env.close(clear_cache=False)


def test_robodojo_chunk_exposes_execution_mask_and_auto_reset():
    env = object.__new__(RoboDojoEnv)
    env.num_envs = 2
    env.auto_reset = True
    env.ignore_terminations = False
    env._done = torch.zeros(2, dtype=torch.bool)
    env.cfg = OmegaConf.create({"video_cfg": {"save_video": False}, "is_eval": False})
    obs = {"states": torch.zeros(2, 14)}
    info = {"executed_steps": np.array([2, 3])}

    env.step = MethodType(
        lambda self, actions, auto_reset=False: (
            obs,
            torch.tensor([1.0, 0.0]),
            torch.tensor([True, False]),
            torch.tensor([False, False]),
            info,
        ),
        env,
    )

    def auto_reset(self, dones, final_obs, final_info):
        return {"states": torch.ones(2, 14)}, {
            "final_observation": final_obs,
            "final_info": final_info,
            "_final_observation": dones,
            "_final_info": dones,
        }

    env._auto_reset = MethodType(auto_reset, env)
    observations, rewards, terminations, truncations, infos = env.chunk_step(
        np.zeros((2, 3, 14), dtype=np.float32)
    )

    assert rewards.tolist() == [[0, 1, 0], [0, 0, 0]]
    assert terminations.tolist() == [
        [False, True, False],
        [False, False, False],
    ]
    assert not truncations.any()
    assert observations[0]["states"].eq(1).all()
    assert infos[0]["valid_action_mask"].tolist() == [
        [True, True, False],
        [True, True, True],
    ]


def test_robodojo_save_video_chunk_step_does_not_inflate_reward_or_overshoot():
    env = object.__new__(RoboDojoEnv)
    env.num_envs = 2
    env.auto_reset = False
    env.ignore_terminations = False
    env.use_custom_reward = True
    env.use_rel_reward = False
    env.record_metrics = True
    env._action_perm = None
    env._state_perm = None
    env.center_crop = False
    env.cfg = OmegaConf.create(
        {
            "reward_coef": 1.0,
            "max_episode_steps": 3,
            "video_cfg": {"save_video": True},
            "is_eval": False,
        }
    )
    env._elapsed_steps = torch.zeros(2, dtype=torch.long)
    env.prev_step_reward = torch.zeros(2)
    env._done = torch.zeros(2, dtype=torch.bool)
    env._init_metrics()

    calls = {"n": 0}
    raw_obs = [
        {
            "full_image": np.zeros((4, 4, 3), dtype=np.uint8),
            "state": np.zeros(14, dtype=np.float32),
            "instruction": "task",
        }
        for _ in range(2)
    ]

    class FakeVenv:
        def step(self, actions):
            del actions
            calls["n"] += 1
            # Slot 0 latches terminated at step 2; slot 1 runs until RLinf max_episode_steps=3.
            slot0_done = calls["n"] >= 2
            return (
                raw_obs,
                [0.0, 0.0],
                [slot0_done, False],
                [False, False],
                [
                    {
                        "success": slot0_done,
                        "executed_steps": 0 if calls["n"] > 2 else 1,
                    },
                    {"success": False, "executed_steps": 1},
                ],
            )

    env.venv = FakeVenv()

    obs_list, rewards, terminations, truncations, infos = env.chunk_step(
        np.zeros((2, 5, 14), dtype=np.float32)
    )

    # Stopped stepping once both slots finished (slot 0 at step 2, slot 1 at step 3).
    assert calls["n"] == 3
    assert len(obs_list) == len(infos) == 3
    assert infos[:-1] == [{}, {}]
    assert rewards.tolist() == [
        [0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ]
    assert terminations.tolist() == [
        [False, True, False, False, False],
        [False, False, False, False, False],
    ]
    assert truncations.tolist() == [
        [False, False, False, False, False],
        [False, False, True, False, False],
    ]
    assert infos[-1]["episode"]["return"].tolist() == [1.0, 0.0]
    assert infos[-1]["episode"]["episode_len"].tolist() == [2, 3]
    assert infos[-1]["valid_action_mask"].tolist() == [
        [True, True, False, False, False],
        [True, True, True, False, False],
    ]

    # A second chunk without reset (auto_reset=False) must keep already-done slots latched
    # and not re-add reward or increment elapsed_steps.
    obs_list2, rewards2, terminations2, truncations2, infos2 = env.chunk_step(
        np.zeros((2, 5, 14), dtype=np.float32)
    )
    assert len(obs_list2) == len(infos2) == 1
    assert rewards2[:, -1].tolist() == [0.0, 0.0]
    assert terminations2[:, -1].tolist() == [False, False]
    assert truncations2[:, -1].tolist() == [False, False]
    assert infos2[-1]["episode"]["return"].tolist() == [1.0, 0.0]
    assert infos2[-1]["episode"]["episode_len"].tolist() == [2, 3]

    # save_video=True with ignore_terminations=True and use_rel_reward=False must not
    # re-add reward_coef across remaining sub-steps of a latched-terminal chunk.
    ignore_env = object.__new__(RoboDojoEnv)
    ignore_env.num_envs = 2
    ignore_env.auto_reset = False
    ignore_env.ignore_terminations = True
    ignore_env.use_custom_reward = True
    ignore_env.use_rel_reward = False
    ignore_env.record_metrics = True
    ignore_env._action_perm = None
    ignore_env._state_perm = None
    ignore_env.center_crop = False
    ignore_env.cfg = OmegaConf.create(
        {
            "reward_coef": 1.0,
            "max_episode_steps": 5,
            "video_cfg": {"save_video": True},
            "is_eval": True,
        }
    )
    ignore_env._elapsed_steps = torch.zeros(2, dtype=torch.long)
    ignore_env.prev_step_reward = torch.zeros(2)
    ignore_env._done = torch.zeros(2, dtype=torch.bool)
    ignore_env._init_metrics()
    calls["n"] = 0
    ignore_env.venv = FakeVenv()
    obs_ign, rew_ign, term_ign, trunc_ign, infos_ign = ignore_env.chunk_step(
        np.zeros((2, 5, 14), dtype=np.float32)
    )
    assert len(obs_ign) == len(infos_ign) == 5
    assert rew_ign.tolist() == [
        [0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ]
    assert not term_ign.any()
    assert trunc_ign[:, -1].tolist() == [True, True]
    assert infos_ign[-1]["episode"]["return"].tolist() == [1.0, 0.0]
    assert infos_ign[-1]["episode"]["success_at_end"].tolist() == [True, False]

    # save_video=True with auto_reset=True and wrist_images=None preserves None in terminal_obs.
    wristless_env = object.__new__(RoboDojoEnv)
    wristless_env.num_envs = 2
    wristless_env.auto_reset = True
    wristless_env.ignore_terminations = False
    wristless_env.use_custom_reward = True
    wristless_env.use_rel_reward = False
    wristless_env.record_metrics = True
    wristless_env._action_perm = None
    wristless_env._state_perm = None
    wristless_env.center_crop = False
    wristless_env.cfg = OmegaConf.create(
        {
            "reward_coef": 1.0,
            "max_episode_steps": 3,
            "video_cfg": {"save_video": True},
            "is_eval": False,
        }
    )
    wristless_env._elapsed_steps = torch.zeros(2, dtype=torch.long)
    wristless_env.prev_step_reward = torch.zeros(2)
    wristless_env._done = torch.zeros(2, dtype=torch.bool)
    wristless_env._init_metrics()
    calls["n"] = 0
    wristless_env.venv = FakeVenv()
    captured: dict[str, Any] = {}

    def _capture_auto_reset(self, dones, final_obs, final_info):
        captured["final_obs"] = final_obs
        return final_obs, {
            "final_observation": final_obs,
            "final_info": final_info,
            "_final_observation": dones,
            "_final_info": dones,
        }

    wristless_env._auto_reset = MethodType(_capture_auto_reset, wristless_env)
    obs_wl, _, _, _, infos_wl = wristless_env.chunk_step(
        np.zeros((2, 5, 14), dtype=np.float32)
    )
    assert len(obs_wl) == len(infos_wl) == 3
    assert captured["final_obs"]["wrist_images"] is None
    assert infos_wl[-1]["final_observation"]["wrist_images"] is None


def test_robodojo_no_video_separates_natural_termination_from_timeout():
    raw_obs = [
        {
            "full_image": np.zeros((4, 4, 3), dtype=np.uint8),
            "state": np.zeros(14, dtype=np.float32),
            "instruction": "task",
        }
    ]

    def _make_env(*, ignore_terminations: bool, max_episode_steps: int):
        env = object.__new__(RoboDojoEnv)
        env.num_envs = 1
        env.auto_reset = False
        env.ignore_terminations = ignore_terminations
        env.use_custom_reward = True
        env.use_rel_reward = False
        env.record_metrics = True
        env._action_perm = None
        env._state_perm = None
        env.center_crop = False
        env.cfg = OmegaConf.create(
            {
                "reward_coef": 1.0,
                "max_episode_steps": max_episode_steps,
                "video_cfg": {"save_video": False},
                "is_eval": False,
            }
        )
        env._elapsed_steps = torch.zeros(1, dtype=torch.long)
        env.prev_step_reward = torch.zeros(1)
        env._done = torch.zeros(1, dtype=torch.bool)
        env._init_metrics()
        return env

    class NaturalTermVenv:
        def step(self, actions):
            del actions
            return (
                raw_obs,
                [0.0],
                [True],
                [False],
                [{"success": True, "executed_steps": 2}],
            )

    # save_video=False, ignore_terminations=False: natural termination at step 2 on a
    # 5-step chunk with max_episode_steps=5 must not mark truncated=True and counts 2 steps.
    env_train = _make_env(ignore_terminations=False, max_episode_steps=5)
    env_train.venv = NaturalTermVenv()
    _, _, terminations, truncations, infos = env_train.chunk_step(
        np.zeros((1, 5, 14), dtype=np.float32)
    )
    assert terminations.tolist() == [[False, True, False, False, False]]
    assert not truncations.any()
    assert infos[0]["episode"]["episode_len"].tolist() == [2]

    # save_video=False, ignore_terminations=True (eval): after success, elapsed_steps still
    # advances by full chunk horizon and emits truncated=True at max_episode_steps.
    env_eval = _make_env(ignore_terminations=True, max_episode_steps=5)
    env_eval.venv = NaturalTermVenv()
    _, _, eval_term, eval_trunc, eval_infos = env_eval.chunk_step(
        np.zeros((1, 5, 14), dtype=np.float32)
    )
    assert eval_term[:, -1].tolist() == [False]
    assert eval_trunc[:, -1].tolist() == [True]
    assert eval_infos[0]["episode"]["episode_len"].tolist() == [5]
    assert eval_infos[0]["episode"]["success_once"].tolist() == [True]

    # ignore_terminations=True with mid-chunk truncation matches identically
    # between save_video=False and save_video=True and emits valid_action_mask.
    for save_video in (False, True):
        env_trunc = _make_env(ignore_terminations=True, max_episode_steps=10)
        env_trunc.use_custom_reward = False
        env_trunc.cfg.video_cfg.save_video = save_video

        class _MidChunkTruncVenv:
            def __init__(self):
                self.calls = 0

            def step(self, actions):
                self.calls += 1
                if save_video:
                    done_now = self.calls >= 2
                    return (
                        raw_obs,
                        [1.0 if done_now else 0.0],
                        [False],
                        [done_now],
                        [{"success": False, "executed_steps": 1}],
                    )
                return (
                    raw_obs,
                    [1.0],
                    [False],
                    [True],
                    [{"success": False, "executed_steps": 2}],
                )

        env_trunc.venv = _MidChunkTruncVenv()
        _, rew_t, term_t, trunc_t, infos_t = env_trunc.chunk_step(
            np.zeros((1, 4, 14), dtype=np.float32)
        )
        assert rew_t.tolist() == [[0.0, 1.0, 0.0, 0.0]]
        assert not term_t.any()
        assert trunc_t.tolist() == [[False, True, False, False]]
        assert infos_t[-1]["valid_action_mask"].tolist() == [[True, True, False, False]]

    # Simultaneous terminated=True and truncated=True under ignore_terminations=True
    # must still keep save_video=False and save_video=True in parity.
    for save_video in (False, True):
        env_both = _make_env(ignore_terminations=True, max_episode_steps=10)
        env_both.use_custom_reward = False
        env_both.cfg.video_cfg.save_video = save_video

        class _SimulTermTruncVenv:
            def __init__(self):
                self.calls = 0

            def step(self, actions):
                self.calls += 1
                if save_video:
                    done_now = self.calls >= 2
                    return (
                        raw_obs,
                        [1.0 if done_now else 0.0],
                        [done_now],
                        [done_now],
                        [{"success": done_now, "executed_steps": 1}],
                    )
                return (
                    raw_obs,
                    [1.0],
                    [True],
                    [True],
                    [{"success": True, "executed_steps": 2}],
                )

        env_both.venv = _SimulTermTruncVenv()
        _, rew_b, term_b, trunc_b, infos_b = env_both.chunk_step(
            np.zeros((1, 4, 14), dtype=np.float32)
        )
        assert rew_b.tolist() == [[0.0, 1.0, 0.0, 0.0]]
        assert not term_b.any()
        assert trunc_b.tolist() == [[False, True, False, False]]
        assert env_both.elapsed_steps.tolist() == [2]
        assert infos_b[-1]["valid_action_mask"].tolist() == [[True, True, False, False]]


def test_robodojo_eval_collect_episode_flushes_mid_chunk_done(tmp_path):
    import pickle

    from rlinf.envs.wrappers.collect_episode import CollectEpisode

    env = object.__new__(RoboDojoEnv)
    env.num_envs = 1
    env.auto_reset = True
    env.ignore_terminations = False
    env.use_custom_reward = True
    env.use_rel_reward = False
    env.record_metrics = True
    env._action_perm = None
    env._state_perm = None
    env.center_crop = False
    env.cfg = OmegaConf.create(
        {
            "reward_coef": 1.0,
            "max_episode_steps": 10,
            "video_cfg": {"save_video": False},
            "is_eval": True,
        }
    )
    env._elapsed_steps = torch.zeros(1, dtype=torch.long)
    env.prev_step_reward = torch.zeros(1)
    env._done = torch.zeros(1, dtype=torch.bool)
    env._init_metrics()

    raw_term_obs = [
        {
            "full_image": np.full((4, 4, 3), 2, dtype=np.uint8),
            "state": np.array([2.0], dtype=np.float32),
            "instruction": "task",
        }
    ]
    env.venv = SimpleNamespace(
        step=lambda actions: (
            raw_term_obs,
            [1.0],
            [True],
            [False],
            [{"success": True, "executed_steps": 2}],
        ),
        close=lambda *args, **kwargs: None,
    )
    env.reset = lambda: ({"states": torch.tensor([[0.0]])}, {})
    env._auto_reset = lambda dones, final_obs, infos: (
        {"states": torch.tensor([[99.0]])},
        {
            "final_observation": final_obs,
            "final_info": {"episode": infos["episode"], "success": np.array([True])},
        },
    )

    collector = CollectEpisode(env, str(tmp_path), num_envs=1)
    collector.reset()
    actions = np.array([[[1.0], [2.0], [3.0], [4.0]]], dtype=np.float32)
    _, _, _, _, infos = collector.chunk_step(actions)
    collector.close()

    assert infos[-1]["valid_action_mask"].tolist() == [[True, True, False, False]]
    files = sorted(tmp_path.rglob("*_env_0_*.pkl"))
    assert len(files) == 1
    ep = pickle.loads(files[0].read_bytes())
    assert np.asarray(ep["actions"]).ravel().tolist() == [2.0]
    assert [o["states"].item() for o in ep["observations"]] == [0.0, 2.0]
    assert ep["terminated"] == [False, True]
    assert ep["rewards"] == [0.0, 1.0]
