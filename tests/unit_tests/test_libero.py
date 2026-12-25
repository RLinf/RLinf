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

"""LIBERO observations, episode history, grouped resets, and ART features."""

import importlib
import os
import sys
from collections import deque
from contextlib import closing
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rlinf.envs.sim.libero.utils import get_libero_image, get_libero_wrist_image


@pytest.mark.parametrize("extract_image", [get_libero_image, get_libero_wrist_image])
@pytest.mark.parametrize("is_libero_mem", [False, True])
def test_libero_camera_orientation(extract_image, is_libero_mem):
    image = np.arange(3 * 4 * 3, dtype=np.uint8).reshape(3, 4, 3)
    obs = {"agentview_image": image, "robot0_eye_in_hand_image": image}

    actual = extract_image(obs, is_libero_mem=is_libero_mem)

    expected = image[::-1] if is_libero_mem else image[::-1, ::-1]
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(extract_image(obs), image[::-1, ::-1])


@pytest.fixture(params=[torch.uint8, torch.float32])
def libero_history_env(request):
    pytest.importorskip("gymnasium")
    from rlinf.envs.sim.libero.libero_env import LiberoEnv

    env = LiberoEnv.__new__(LiberoEnv)
    env.num_envs = 2
    env.art_cluster_states = False
    env.history_length = 3
    env.history_stride = 2
    env.history_fps = 20.0
    env._elapsed_steps = np.zeros(2, dtype=np.int32)
    env._observation_history = [deque(maxlen=5), deque(maxlen=5)]
    for step in range(7):
        env._elapsed_steps[:] = step
        env._append_history(
            {
                "main_images": torch.full((2, 2, 2, 3), step, dtype=request.param),
                "wrist_images": torch.full(
                    (2, 2, 2, 3), step + 10, dtype=request.param
                ),
            },
            range(2),
        )
    return env


@pytest.mark.parametrize("history_length", [1, 3])
def test_libero_history_sampling_after_rollover(libero_history_env, history_length):
    libero_history_env.history_length = history_length
    history = libero_history_env._get_history_obs()
    expected_steps = [6] if history_length == 1 else [2, 4, 6]
    expected_offsets = [0.0] if history_length == 1 else [-0.2, -0.1, 0.0]

    assert history["main_images"][0, :, 0, 0, 0].tolist() == expected_steps
    assert history["wrist_images"][0, :, 0, 0, 0].tolist() == [
        step + 10 for step in expected_steps
    ]
    assert history["frame_mask"].tolist() == [[True] * history_length] * 2
    torch.testing.assert_close(
        history["time_offsets"], torch.tensor([expected_offsets] * 2)
    )
    assert all(value.is_contiguous() for value in history.values())
    assert (
        history["main_images"].dtype
        == libero_history_env._observation_history[0][-1][0].dtype
    )
    history["main_images"].zero_()
    assert libero_history_env._observation_history[0][-1][0][0, 0, 0] == 6


def test_libero_partial_reset_preserves_other_histories(libero_history_env):
    env = libero_history_env
    env._is_start = False
    env.is_eval = True
    env.is_libero_mem = True
    env.short_memory = {"num_frames": 3, "stride": 2, "fps": 20}
    env.cfg = OmegaConf.create({"num_steps_wait": 1, "reset_gripper_open": True})
    env.seed = 0
    env.cumsum_trial_id_bins = [2]
    env.task_ids = np.array([0, 0])
    env.trial_ids = np.array([0, 1])
    env.task_descriptions = ["task", "task"]
    env.prev_step_reward = np.zeros(2)
    env._init_metrics()
    image_dtype = env._observation_history[0][-1][0].numpy().dtype
    raw_obs = {
        "agentview_image": np.full((2, 2, 3), 9, dtype=image_dtype),
        "robot0_eye_in_hand_image": np.full((2, 2, 3), 19, dtype=image_dtype),
        "robot0_eef_pos": np.zeros(3),
        "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
        "robot0_gripper_qpos": np.zeros(2),
    }
    env.current_raw_obs = [raw_obs.copy(), raw_obs.copy()]
    from rlinf.envs import BatchVectorEnv

    class _StubLiberoWorker:
        def seed(self, _seed):
            return [_seed]

        def reset(self):
            return raw_obs

        def set_init_state(self, _state):
            return raw_obs

        def step(self, _action):
            return raw_obs, 0.0, False, {}

        def reset_memory_progress(self):
            return None

    env.task_suite = Mock()
    env.task_suite.get_task_init_states.return_value = [np.zeros(1), np.zeros(1)]
    env.env = BatchVectorEnv([_StubLiberoWorker, _StubLiberoWorker], in_process=True)

    before = env._get_history_obs()
    obs, _ = env.reset(env_idx=[0], reset_state_ids=[0])

    assert obs["history"]["frame_mask"][0].tolist() == [False, False, True]
    assert obs["history"]["main_images"][0, :, 0, 0, 0].tolist() == [0, 0, 9]
    assert obs["history"]["wrist_images"][0, :, 0, 0, 0].tolist() == [0, 0, 19]
    torch.testing.assert_close(obs["history"]["time_offsets"][0], torch.zeros(3))
    for key in before:
        torch.testing.assert_close(obs["history"][key][1], before[key][1])

    assert before["main_images"][0, :, 0, 0, 0].tolist() == [2, 4, 6]
    assert before["frame_mask"][0].tolist() == [True, True, True]


@pytest.mark.parametrize(
    "variant,available,packages",
    [
        ("standard", "libero.libero", ["libero.libero"]),
        (
            "standard",
            "liberopro.liberopro",
            ["libero.libero", "liberopro.liberopro"],
        ),
        (
            "standard",
            "liberoplus.liberoplus",
            ["libero.libero", "liberopro.liberopro", "liberoplus.liberoplus"],
        ),
        ("pro", "liberopro.liberopro", ["liberopro.liberopro"]),
        ("pro", "libero.libero", ["liberopro.liberopro", "libero.libero"]),
        ("plus", "liberoplus.liberoplus", ["liberoplus.liberoplus"]),
        ("plus", "libero.libero", ["liberoplus.liberoplus", "libero.libero"]),
    ],
)
def test_libero_import_uses_variant_order(monkeypatch, variant, available, packages):
    from types import ModuleType

    from rlinf.envs.sim.libero import utils

    selected = ModuleType(f"{available}.benchmark")
    attempted = []

    def import_module(name):
        attempted.append(name)
        if name != selected.__name__:
            raise ImportError(name)
        return selected

    monkeypatch.setattr(utils, "libero_type", variant)
    monkeypatch.setattr(utils, "import_module", import_module)

    assert utils.import_libero_module("benchmark") is selected
    assert attempted == [f"{package}.benchmark" for package in packages]


@pytest.mark.parametrize(
    "variant,packages",
    [
        ("standard", ["libero.libero", "liberopro.liberopro", "liberoplus.liberoplus"]),
        ("pro", ["liberopro.liberopro", "libero.libero"]),
        ("plus", ["liberoplus.liberoplus", "libero.libero"]),
    ],
)
def test_libero_import_limits_fallbacks(monkeypatch, variant, packages):
    from rlinf.envs.sim.libero import utils

    attempted = []

    def import_module(name):
        attempted.append(name)
        raise ImportError(name)

    monkeypatch.setattr(utils, "libero_type", variant)
    monkeypatch.setattr(utils, "import_module", import_module)

    with pytest.raises(ImportError, match="Cannot import LIBERO envs"):
        utils.import_libero_module("envs")
    assert attempted == [f"{package}.envs" for package in packages]


@pytest.mark.parametrize(
    ("switch", "backend"), [(None, "egl"), ("0", "egl"), ("1", "osmesa"), ("1", "glx")]
)
def test_libero_skips_egl_lookup(monkeypatch, switch, backend):
    from rlinf.envs.sim.libero.egl_lock import _egl_lock_uuid

    monkeypatch.setenv("MUJOCO_GL", backend)
    monkeypatch.delenv("MUJOCO_EGL_DEVICE_ID", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    if switch is None:
        monkeypatch.delenv("RLINF_LIBERO_EGL_LOCK", raising=False)
    else:
        monkeypatch.setenv("RLINF_LIBERO_EGL_LOCK", switch)
    assert _egl_lock_uuid(os.environ) is None


@pytest.mark.skipif(sys.platform != "linux", reason="Linux abstract sockets")
def test_libero_egl_reservations_are_per_gpu_and_release_on_error():
    from rlinf.envs.sim.libero.egl_lock import _reserve_gpu

    first, second = uuid4().hex, uuid4().hex
    with pytest.raises(ValueError, match="renderer"), _reserve_gpu(first):
        with _reserve_gpu(second, timeout=0), pytest.raises(TimeoutError, match=first):
            with _reserve_gpu(first, timeout=0):
                pytest.fail("acquired the same GPU twice")
        raise ValueError("renderer failed")
    with _reserve_gpu(first, timeout=0):
        pass


@pytest.fixture
def egl_simulator(monkeypatch, tmp_path):
    """Supply only the two simulator packages and the NVIDIA driver."""
    pytest.importorskip("gymnasium")
    from rlinf.envs.sim.libero.libero_env import LiberoEnv
    from rlinf.scheduler.hardware.accelerators import nvidia_gpu

    gpu = uuid4()
    monkeypatch.setenv("RLINF_LIBERO_EGL_LOCK", "1")
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,4")
    monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", "1")
    monkeypatch.setattr(nvidia_gpu, "_query_egl_index_by_cuda_ordinal", lambda: {0: 1})
    monkeypatch.setattr(
        nvidia_gpu.NvidiaGPUManager.get_torch_platform(),
        "get_device_properties",
        lambda ordinal: SimpleNamespace(uuid=gpu),
    )

    # Spawn imports both packages from disk, including on reconfiguration.
    for package in ["robosuite", "robosuite/utils", "libero", "libero/libero"]:
        (tmp_path / package).mkdir()
        (tmp_path / package / "__init__.py").touch()
    (tmp_path / "libero/libero/__init__.py").write_text(
        "from pathlib import Path\ndef get_libero_path(name):\n    return str(Path(__file__).parent)\n"
    )
    (tmp_path / "robosuite/utils/binding_utils.py").write_text(
        f"""
import time
from rlinf.envs.sim.libero.egl_lock import _reserve_gpu

def GLContext(stall=False, fail=False):
    if stall:
        time.sleep(60)
    if fail:
        raise ValueError("bad EGL configuration")
    try:
        with _reserve_gpu("{gpu.hex}", timeout=0):
            return False
    except TimeoutError:
        return True
"""
    )
    (tmp_path / "libero/libero/envs.py").write_text(
        """
from robosuite.utils import binding_utils

class Simulator:
    def reset(self, hard, fail, stall):
        if self.retry:
            self.retry = False
            raise ValueError("randomization failed")
        return binding_utils.GLContext(fail=fail, stall=stall) if hard else False

class OffScreenRenderEnv:
    def __init__(self, **kwargs):
        self.env = Simulator()
        self.initial = binding_utils.GLContext()

    def reset(self, hard=True, fail=False, stall=False, retry=False):
        self.env.retry = retry
        while True:
            try:
                result = self.env.reset(hard, fail, stall)
            except Exception:
                # ControlEnv.reset in LIBERO 0.1.3 retries even renderer errors.
                fail = False
                continue
            return [self.initial, result]

    def step(self, action):
        assert "reset" not in vars(self.env)
        return [False], 0, False, {}

    def seed(self, seed):
        return [seed]

    def close(self):
        pass
"""
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("LIBERO_TYPE", "standard")

    module_names = ("libero", "libero.libero", "libero.libero.envs")
    for name in module_names:
        monkeypatch.delitem(sys.modules, name, raising=False)

    def create(**process):
        env = LiberoEnv.__new__(LiberoEnv)
        env.cfg = OmegaConf.create(
            {"task_suite_name": "libero_goal", "init_params": {}, "process": process}
        )
        env.num_envs = 1
        env.seed = 42
        env.is_libero_mem = False
        env.task_ids = [0]
        env.task_suite = Mock()
        env.task_suite.get_task.return_value = SimpleNamespace(
            problem_folder="goal", bddl_file="test.bddl", language="open the drawer"
        )
        env._init_env()
        return env.env

    yield create, gpu.hex
    for name in module_names:
        sys.modules.pop(name, None)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux abstract sockets")
def test_libero_locks_each_context_creation(egl_simulator):
    from rlinf.envs.sim.libero.egl_lock import _reserve_gpu

    create, gpu = egl_simulator
    with closing(create()) as vector:
        assert vector.process_config.rpc_timeout_s == 120
        np.testing.assert_array_equal(vector.on([0]).reset(retry=True), [[True, True]])
        np.testing.assert_array_equal(vector.on([0]).reset(), [[True, True]])
        vector.reconfigure({"seed": 42})
        np.testing.assert_array_equal(vector.on([0]).reset(), [[True, True]])
        with _reserve_gpu(gpu, timeout=0):
            np.testing.assert_array_equal(
                vector.on([0]).reset(hard=False), [[True, False]]
            )
            vector.on([0]).step(np.zeros(7))


@pytest.mark.skipif(sys.platform != "linux", reason="Linux abstract sockets")
def test_libero_reports_egl_failure_even_if_reset_retries(egl_simulator):
    from rlinf.envs.sim.libero.egl_lock import _reserve_gpu

    create, gpu = egl_simulator
    with closing(create()) as vector:
        with pytest.raises(RuntimeError, match=f"GPU={gpu}.*bad EGL configuration"):
            vector.on([0]).reset(fail=True)
    with _reserve_gpu(gpu, timeout=0):
        pass


@pytest.mark.skipif(sys.platform != "linux", reason="Linux abstract sockets")
def test_libero_reset_reports_persistent_egl_contention(egl_simulator, monkeypatch):
    from rlinf.envs.sim.libero import egl_lock

    create, gpu = egl_simulator
    reserve = egl_lock._reserve_gpu
    # Fork inherits the short lock deadline. The parent holds the real socket
    # throughout reset, so a retry loop would hit the pool timeout instead.
    monkeypatch.setattr(egl_lock, "_reserve_gpu", partial(reserve, timeout=0.05))
    with closing(create(start_method="fork", rpc_timeout_s=3)) as vector:
        with (
            reserve(gpu),
            pytest.raises(RuntimeError, match=f"Could not reserve GPU {gpu}"),
        ):
            vector.on([0]).reset()
    with reserve(gpu, timeout=0):
        pass


@pytest.mark.skipif(sys.platform != "linux", reason="Linux abstract sockets")
def test_libero_uses_pool_timeout_for_stalled_egl(egl_simulator):
    from rlinf.envs.sim.libero.egl_lock import _reserve_gpu

    create, gpu = egl_simulator
    # Avoid interpreter startup in the short deadline used for this test.
    with closing(create(start_method="fork", rpc_timeout_s=3)) as vector:
        assert vector.process_config.rpc_timeout_s == 3
        with pytest.raises(TimeoutError, match="timed out"):
            vector.on([0]).reset(stall=True)
    with _reserve_gpu(gpu, timeout=0):
        pass


@pytest.mark.skipif(sys.platform != "linux", reason="Linux rendering")
def test_libero_honors_worker_osmesa_override(egl_simulator):
    create, _ = egl_simulator
    with closing(
        create(env_vars={"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"})
    ) as vector:
        assert vector.process_config.rpc_timeout_s is None
        assert vector.on([0]).reset() == [[False, False]]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux rendering")
def test_libero_rejects_worker_cuda_visibility_override(egl_simulator):
    create, _ = egl_simulator
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        create(env_vars={"CUDA_VISIBLE_DEVICES": "1"})


@pytest.mark.skipif(sys.platform != "linux", reason="Linux EGL rendering")
def test_libero_rejects_ambiguous_egl_device_before_spawn(monkeypatch):
    from rlinf.envs.sim.libero.egl_lock import _egl_lock_uuid

    monkeypatch.setenv("RLINF_LIBERO_EGL_LOCK", "1")
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.delenv("MUJOCO_EGL_DEVICE_ID", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(ValueError, match="MUJOCO_EGL_DEVICE_ID"):
        _egl_lock_uuid(os.environ)


@pytest.fixture(scope="module")
def libero_reset_env(tmp_path_factory):
    pytest.importorskip("gymnasium")
    # Only replace the external simulator and asset package. Physical modules
    # let spawned workers import the same fake; RLinf's vector path stays real.
    root = tmp_path_factory.mktemp("libero_vendor")
    package = root / "libero" / "libero"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").write_text("")
    (package / "__init__.py").write_text(
        "from pathlib import Path\n"
        "def get_libero_path(name):\n"
        "    return str(Path(__file__).parent)\n"
    )
    (package / "benchmark.py").write_text(
        "from types import SimpleNamespace\n"
        "import numpy as np\n"
        "class Benchmark:\n"
        "    def get_task(self, task_id):\n"
        "        return SimpleNamespace(problem_folder='spatial',\n"
        "            bddl_file='task.bddl', language='move the object')\n"
        "    def get_task_init_states(self, task_id):\n"
        "        return np.arange(6).reshape(3, 2)\n"
    )
    (package / "envs.py").write_text(
        """
import gymnasium as gym
import numpy as np

class OffScreenRenderEnv(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(2,))
    action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,))

    def __init__(self, **kwargs):
        self.fixture_pos = np.zeros(3)
        self.dynamic_state = np.zeros(2)

    def seed(self, seed):
        self.reset_seed = seed
        self.rng = np.random.default_rng(seed)
        return [seed]

    def reset(self):
        self.fixture_pos = self.rng.uniform(size=3)
        self.dynamic_state = np.zeros(2)
        return self.dynamic_state.copy()

    def set_init_state(self, state):
        # Like LIBERO, restoring dynamic state leaves fixture poses alone.
        self.dynamic_state = np.array(state, copy=True)
        return self.dynamic_state.copy()

    def get_sim_state(self):
        return {
            "reset_seed": self.reset_seed,
            "fixture_pos": self.fixture_pos.copy(),
            "dynamic_state": self.dynamic_state.copy(),
        }
"""
    )
    module_names = (
        "libero",
        "rlinf.envs.sim.libero.libero_env",
        "rlinf.envs.sim.libero.utils",
    )
    original_modules = set(sys.modules)
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(root))
        patch.setenv("LIBERO_TYPE", "standard")
        cls = importlib.import_module("rlinf.envs.sim.libero.libero_env").LiberoEnv
        benchmark = importlib.import_module("libero.libero.benchmark").Benchmark
        env = cls.__new__(cls)
        # Supply benchmark metadata without real assets or rendering. All reset
        # methods, seed expansion and subprocess IPC use the production classes.
        env.cfg = OmegaConf.create(
            {"task_suite_name": "libero_spatial", "init_params": {}}
        )
        env.num_envs = 4
        env.group_size = 2
        env.is_libero_mem = False
        env.short_memory = None
        env.seed = 42
        env.task_ids = np.zeros(env.num_envs, dtype=int)
        env.trial_ids = np.zeros(env.num_envs, dtype=int)
        env.cumsum_trial_id_bins = np.array([3])
        env.task_suite = benchmark()
        env._init_env()
        try:
            yield env
        finally:
            env.env.close()
            for name in set(sys.modules) - original_modules:
                if any(
                    name == prefix or name.startswith(prefix + ".")
                    for prefix in module_names
                ):
                    del sys.modules[name]


def test_art_grouped_reset_matches_static_fixtures(libero_reset_env):
    env = libero_reset_env
    env.cfg.art_grouped_reset = True
    env.is_eval = False
    env._reconfigure(np.zeros(4, dtype=int), np.arange(4))

    sim_states = env.env.get_sim_state()
    assert [s["reset_seed"] for s in sim_states] == [168, 168, 170, 170]
    fixtures = [s["fixture_pos"] for s in sim_states]
    np.testing.assert_array_equal(fixtures[0], fixtures[1])
    np.testing.assert_array_equal(fixtures[2], fixtures[3])
    assert not np.array_equal(fixtures[0], fixtures[2])
    for state in [s["dynamic_state"] for s in sim_states]:
        np.testing.assert_array_equal(state, [0, 1])

    # Partial/reordered resets retain absolute environment group membership.
    env._reconfigure(np.array([1, 1]), np.array([3, 2]))
    sim_states = env.env.get_sim_state()
    assert [s["reset_seed"] for s in sim_states] == [84, 84, 86, 86]
    fixtures = [s["fixture_pos"] for s in sim_states]
    np.testing.assert_array_equal(fixtures[2], fixtures[3])
    for state in [s["dynamic_state"] for s in env.env.on([2, 3]).get_sim_state()]:
        np.testing.assert_array_equal(state, [2, 3])


@pytest.mark.parametrize("grouped,is_eval", [(False, False), (True, True)])
def test_other_libero_modes_keep_independent_reset_seeds(
    libero_reset_env, grouped, is_eval
):
    env = libero_reset_env
    env.cfg.art_grouped_reset = grouped
    env.is_eval = is_eval
    env._reconfigure(np.zeros(4, dtype=int), np.arange(4))

    sim_states = env.env.get_sim_state()
    assert [s["reset_seed"] for s in sim_states] == [168, 169, 170, 171]
    fixtures = [s["fixture_pos"] for s in sim_states]
    assert not np.array_equal(fixtures[0], fixtures[1])

    env._reconfigure(np.array([1, 1]), np.array([3, 2]))
    sim_states = env.env.get_sim_state()
    assert [s["reset_seed"] for s in sim_states] == [84, 85, 86, 87]


def test_art_cluster_features_measure_full_eef_and_object_rotations():
    from rlinf.envs.sim.libero.art_state import ART_ANGLE_UNIT_RAD, cluster_features

    state = {
        "object_position": np.zeros(3),
        "goal_position": np.ones(3) * 0.01,
        "object_quaternion": np.array([1.0, 0.0, 0.0, 0.0]),
        "eef_position": np.ones(3) * 0.02,
        "eef_rotation": np.eye(3),
    }
    baseline = cluster_features(state, np.array([0.01, -0.01]), 20)
    assert baseline.shape == (26,)
    np.testing.assert_allclose(baseline[:6], [2, 2, 2, -1, -1, -1])
    np.testing.assert_allclose(baseline[-2:], [2, 1])
    for angle in np.radians([10, 45, 60, 90, 180]):
        c, s = np.cos(angle), np.sin(angle)
        for axis in range(3):
            rotation = np.eye(3)
            i, j = (axis + 1) % 3, (axis + 2) % 3
            rotation[i, i] = rotation[j, j] = c
            rotation[i, j], rotation[j, i] = -s, s
            quaternion = np.zeros(4)
            quaternion[0], quaternion[axis + 1] = np.cos(angle / 2), np.sin(angle / 2)
            expected = 2 * np.sin(angle / 2) / ART_ANGLE_UNIT_RAD
            for key, value in (
                ("eef_rotation", rotation),
                ("object_quaternion", quaternion),
            ):
                feature = cluster_features(
                    dict(state, **{key: value}), np.array([0.01, -0.01]), 20
                )
                np.testing.assert_allclose(np.linalg.norm(feature - baseline), expected)
                if key == "object_quaternion":
                    np.testing.assert_allclose(
                        feature,
                        cluster_features(
                            dict(state, object_quaternion=-quaternion),
                            np.array([0.01, -0.01]),
                            20,
                        ),
                    )


def test_art_cluster_observations_carry_policy_owned_inputs():
    pytest.importorskip("gymnasium")
    from rlinf.envs.sim.libero.art_state import ART_PHASES
    from rlinf.envs.sim.libero.libero_env import LiberoEnv

    state = {
        "phase": "free",
        "object_position": np.zeros(3),
        "goal_position": np.ones(3) * 0.01,
        "object_quaternion": np.array([1.0, 0.0, 0.0, 0.0]),
        "eef_position": np.ones(3) * 0.02,
        "eef_rotation": np.eye(3),
    }
    env = LiberoEnv.__new__(LiberoEnv)
    env.env = Mock()
    env.env.object_state.return_value = [state, state]
    env.cfg = OmegaConf.create({"max_episode_steps": 240})
    env._elapsed_steps = np.array([0, 25])
    env.task_ids = np.array([6, 7])
    env.current_raw_obs = [
        {"robot0_gripper_qpos": np.array([0.01, -0.01])} for _ in range(2)
    ]
    obs = {"states": torch.zeros(2, 8)}
    env._add_art_cluster_states(obs)
    assert set(obs) == {"states", "policy_inputs"}
    features = obs["policy_inputs"]["art_cluster_features"]
    assert features.shape == (2, 26)
    torch.testing.assert_close(features[:, -1], torch.tensor([12.0, 10.75]))
    assert obs["policy_inputs"]["art_cluster_bucket"].tolist() == [
        6 * len(ART_PHASES),
        7 * len(ART_PHASES),
    ]


@pytest.mark.parametrize("num_trials", [2, 3, 4])
def test_libero_eval_keeps_exhausted_slots_reset_without_recounting(
    monkeypatch, num_trials
):
    gym = pytest.importorskip("gymnasium")
    from rlinf.envs import BatchVectorEnv
    from rlinf.envs.sim.libero.libero_env import LiberoEnv

    raw_obs = {
        "agentview_image": np.zeros((2, 2, 3), dtype=np.uint8),
        "robot0_eye_in_hand_image": np.zeros((2, 2, 3), dtype=np.uint8),
        "robot0_eef_pos": np.zeros(3),
        "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
        "robot0_gripper_qpos": np.zeros(2),
    }

    class Simulator(gym.Env):
        def seed(self, seed):
            return [seed]

        def reset(self):
            self.timestep = 0
            return raw_obs

        def set_init_state(self, state):
            self.trial = int(state[0])
            return raw_obs

        def step(self, action):
            if self.timestep >= 8:
                raise ValueError("executing action in terminated episode")
            self.timestep += 1
            success = self.trial % 2 == 0 and self.timestep >= 3
            return raw_obs, float(success), success, {}

    monkeypatch.setenv("LIBERO_TYPE", "standard")
    env = LiberoEnv.__new__(LiberoEnv)
    env.cfg = OmegaConf.create(
        {
            "num_steps_wait": 1,
            "reset_gripper_open": True,
            "max_episode_steps": 2,
            "reward_coef": 1,
        }
    )
    env.num_envs = 2
    env.art_cluster_states = False
    env.seed = env.start_idx = 0
    env.is_eval = env.auto_reset = env.ignore_terminations = True
    env.is_start = env.is_libero_mem = env.use_rel_reward = env.use_step_penalty = False
    env.skip_intermediate_renders = False
    env.short_memory = env.specific_reset_id = env.current_raw_obs = None
    env._eval_reset_pool = np.arange(2, num_trials)
    env.reset_state_ids = np.array([0, 1])
    env.trial_ids = env.reset_state_ids.copy()
    env.cumsum_trial_id_bins = np.array([num_trials])
    env.task_ids = np.array([0, 0])
    env.task_descriptions = ["task", "task"]
    env.task_suite = Mock()
    env.task_suite.get_task_init_states.return_value = np.arange(num_trials)[:, None]
    env.prev_step_reward = np.zeros(2)
    env._elapsed_steps = np.zeros(2, dtype=np.int32)
    env._init_metrics()
    env.env = BatchVectorEnv([Simulator, Simulator], in_process=True)

    counts = []
    try:
        env.reset(reset_state_ids=env.reset_state_ids)
        for _ in range(6):
            _, _, terminations, truncations, infos = env.chunk_step(np.zeros((2, 2, 7)))
            counted = (terminations | truncations).any(dim=1)
            counts.append(int(counted.sum()))
            np.testing.assert_array_equal(infos[-1]["_final_info"], counted.numpy())
    finally:
        env.env.close()

    assert counts == [2, num_trials - 2, 0, 0, 0, 0]
    assert env._eval_seen_trials == {(0, trial) for trial in range(num_trials)}
    assert env._task_success_stats == {
        0: {"total": num_trials, "success": (num_trials + 1) // 2}
    }
