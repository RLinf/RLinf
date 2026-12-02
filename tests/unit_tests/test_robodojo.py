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
from types import SimpleNamespace

import numpy as np
import pytest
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
