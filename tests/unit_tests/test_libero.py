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
import sys
from collections import deque
from contextlib import ExitStack, closing
from functools import partial
from types import SimpleNamespace
from typing import Any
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
    env.skip_intermediate_renders = False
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

        def set_camera_rendering(self, _enabled):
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
    from rlinf.envs.sim.libero.egl_lock import _egl_lock_device

    monkeypatch.setenv("MUJOCO_GL", backend)
    monkeypatch.delenv("MUJOCO_EGL_DEVICE_ID", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    if switch is None:
        monkeypatch.delenv("RLINF_LIBERO_EGL_LOCK", raising=False)
    else:
        monkeypatch.setenv("RLINF_LIBERO_EGL_LOCK", switch)
    assert _egl_lock_device({}) is None


@pytest.mark.skipif(sys.platform != "linux", reason="Linux rendering")
def test_libero_skips_egl_when_pool_selects_osmesa(monkeypatch):
    from dataclasses import replace

    from rlinf.envs import HostCapabilities
    from rlinf.envs.sim.libero.egl_lock import _egl_lock_device

    host = replace(
        HostCapabilities.probe(), has_hardware_graphics=False, has_osmesa=True
    )
    monkeypatch.setattr(HostCapabilities, "probe", lambda: host)
    monkeypatch.setenv("RLINF_LIBERO_EGL_LOCK", "1")
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("PYOPENGL_PLATFORM", "egl")
    monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", "0,1")
    assert _egl_lock_device({}) is None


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


@pytest.mark.skipif(sys.platform != "linux", reason="Linux abstract sockets")
@pytest.mark.parametrize("resume_at", [0.1, 0.2])
def test_libero_egl_rejects_lock_released_after_deadline(monkeypatch, resume_at):
    from rlinf.envs.sim.libero import egl_lock

    gpu = uuid4().hex
    now = 0.0
    with ExitStack() as owner:
        owner.enter_context(egl_lock._reserve_gpu(gpu))

        def wake_late(_delay):
            nonlocal now
            now = resume_at
            owner.close()

        clock = SimpleNamespace(monotonic=lambda: now, sleep=wake_late)
        monkeypatch.setattr(egl_lock, "time", clock)
        with (
            pytest.raises(TimeoutError, match=gpu),
            egl_lock._reserve_gpu(gpu, timeout=0.1),
        ):
            pytest.fail("acquired a free socket after the deadline")


@pytest.fixture
def egl_simulator(monkeypatch, tmp_path):
    """Supply only the two simulator packages and the NVIDIA driver."""
    pytest.importorskip("gymnasium")
    from rlinf.envs.sim.libero.libero_env import LiberoEnv
    from rlinf.scheduler.hardware.accelerators import nvidia_gpu

    gpus = [uuid4(), uuid4()]
    devices = {str(index): gpu.hex for index, gpu in enumerate(gpus)}
    monkeypatch.setenv("RLINF_LIBERO_EGL_LOCK", "1")
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,4")
    monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", "1")
    monkeypatch.setattr(
        nvidia_gpu, "_query_egl_index_by_cuda_ordinal", lambda: {0: 0, 1: 1}
    )
    monkeypatch.setattr(
        nvidia_gpu.NvidiaGPUManager.get_torch_platform(),
        "get_device_properties",
        lambda ordinal: SimpleNamespace(uuid=gpus[ordinal]),
    )

    # Workers import both packages from disk, including on reconfiguration.
    for package in ["robosuite", "robosuite/utils", "libero", "libero/libero"]:
        (tmp_path / package).mkdir()
        (tmp_path / package / "__init__.py").touch()
    (tmp_path / "libero/libero/__init__.py").write_text(
        "from pathlib import Path\ndef get_libero_path(name):\n    return str(Path(__file__).parent)\n"
    )
    (tmp_path / "robosuite/utils/binding_utils.py").write_text(
        f"""
import os
import time
from rlinf.envs.sim.libero.egl_lock import _reserve_gpu

def GLContext(stall=False, fail=False):
    if stall:
        time.sleep(60)
    if fail:
        raise ValueError("bad EGL configuration")
    try:
        device = os.environ["MUJOCO_EGL_DEVICE_ID"]
        with _reserve_gpu({devices!r}[device], timeout=0):
            return False
    except TimeoutError:
        return True
"""
    )
    (tmp_path / "libero/libero/envs.py").write_text(
        """
import os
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

    def get_sim_state(self):
        return os.environ["MUJOCO_EGL_DEVICE_ID"], self.initial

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
        # Exercise EGL even on CI hosts where the pool defaults to OSMesa.
        process.setdefault("env_vars", {}).setdefault("MUJOCO_GL", "egl")
        env = LiberoEnv.__new__(LiberoEnv)
        env.cfg = OmegaConf.create(
            {"task_suite_name": "libero_goal", "init_params": {}, "process": process}
        )
        env.num_envs = 1
        env.seed_offset = 0
        env.total_num_processes = 1
        env.worker_info = None
        env.seed = 42
        env.is_libero_mem = False
        env.task_ids = [0]
        env.task_suite = Mock()
        env.task_suite.get_task.return_value = SimpleNamespace(
            problem_folder="goal", bddl_file="test.bddl", language="open the drawer"
        )
        env._init_env()
        return env.env

    yield create, devices["1"]
    for name in module_names:
        sys.modules.pop(name, None)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux abstract sockets")
def test_libero_forkserver_renders_on_reserved_gpu(egl_simulator, monkeypatch):
    create, _ = egl_simulator
    # The forkserver keeps its original environment across both pools.
    for device in ("0", "1"):
        monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", device)
        with closing(create(start_method="forkserver")) as vector:
            assert vector.get_sim_state() == [(device, True)]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux abstract sockets")
def test_libero_reserves_worker_egl_override(egl_simulator):
    create, _ = egl_simulator
    with closing(create(env_vars={"MUJOCO_EGL_DEVICE_ID": "0"})) as vector:
        assert vector.get_sim_state() == [("0", True)]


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
    from rlinf.envs.sim.libero.egl_lock import _egl_lock_device

    monkeypatch.setenv("RLINF_LIBERO_EGL_LOCK", "1")
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.delenv("MUJOCO_EGL_DEVICE_ID", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(ValueError, match="MUJOCO_EGL_DEVICE_ID"):
        _egl_lock_device({"MUJOCO_GL": "egl"})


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
        env.seed_offset = 0
        env.total_num_processes = 1
        env.worker_info = None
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

        def set_camera_rendering(self, _enabled):
            return None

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


def test_libero_task_affinity_matching_preserves_multiset_and_groups():
    pytest.importorskip("gymnasium")
    from rlinf.envs.sim.libero.libero_env import LiberoEnv

    env = LiberoEnv.__new__(LiberoEnv)
    env.is_eval = False
    env.num_envs = 8
    env.group_size = 2
    env.num_group = 4
    # 4 tasks, 10 trials each -> reset_state_ids 0..9 -> task 0, 10..19 -> task 1, etc.
    env.cumsum_trial_id_bins = np.array([10, 20, 30, 40])
    # Current slots hold groups for tasks [2, 0, 3, 1].
    env.task_ids = np.array([2, 2, 0, 0, 3, 3, 1, 1])

    # Sampled groups contain tasks [0, 1, 2, 2] in a different order.
    sampled = np.array([5, 17, 21, 28])
    matched = env._match_task_affinity_groups(sampled)
    # Multiset is preserved identically.
    assert sorted(matched.tolist()) == sorted(sampled.tolist())
    # Groups 0 (task 2), 1 (task 0), and 3 (task 1) reuse their existing tasks,
    # and FIFO ordering keeps 21 on slot 0 and leftover 28 on unmatched slot 2.
    assert matched.tolist() == [21, 5, 28, 17]

    # When tasks already match, matching is an exact identity permutation.
    already_aligned = np.array([22, 3, 34, 15])
    assert env._match_task_affinity_groups(already_aligned).tolist() == [22, 3, 34, 15]

    # Evaluation mode leaves reset_state_ids ordering untouched.
    env.is_eval = True
    assert env._match_task_affinity_groups(sampled).tolist() == sampled.tolist()


def test_libero_worker_seeded_hard_reset_and_settling_render_skip(monkeypatch):
    pytest.importorskip("gymnasium")
    from rlinf.envs import BatchVectorEnv
    from rlinf.envs.sim.libero.libero_env import LiberoEnv, _LiberoWorkerEnv

    class _FakeObservable:
        def __init__(self) -> None:
            self._enabled = True

    class _FakeRobosuite:
        def __init__(self) -> None:
            self.hard_reset = True
            self.reset_hard_flags: list[bool] = []
            self.render_enabled_on_step: list[bool] = []
            self._observables = {
                "agentview_image": _FakeObservable(),
                "robot0_eye_in_hand_image": _FakeObservable(),
            }
            self.fail_on_step: int | None = None
            self.fail_next_reset = False
            self._step_calls = 0

        def _make_obs(self) -> dict[str, np.ndarray]:
            return {
                "agentview_image": np.zeros((2, 2, 3), dtype=np.uint8),
                "robot0_eye_in_hand_image": np.zeros((2, 2, 3), dtype=np.uint8),
                "robot0_eef_pos": np.zeros(3),
                "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
                "robot0_gripper_qpos": np.zeros(2),
            }

        def seed(self, _seed: int) -> list[int]:
            return [_seed]

        def reset(self) -> dict[str, np.ndarray]:
            self.reset_hard_flags.append(bool(self.hard_reset))
            if self.fail_next_reset:
                self.fail_next_reset = False
                raise RuntimeError("boom during reset")
            if self.hard_reset:
                # Real robosuite rebuilds observables enabled on hard_reset.
                for obs in self._observables.values():
                    obs._enabled = True
            return self._make_obs()

        def set_init_state(self, _state: Any) -> dict[str, np.ndarray]:
            return self._make_obs()

        def step(self, _action: Any):
            self._step_calls += 1
            enabled = all(obs._enabled for obs in self._observables.values())
            self.render_enabled_on_step.append(enabled)
            if self.fail_on_step is not None and self._step_calls == self.fail_on_step:
                raise RuntimeError("boom during settling")
            return self._make_obs(), 0.0, False, {}

        def close(self) -> None:
            return None

    # 1. _LiberoWorkerEnv reuses hard_reset=False for identical seeded resets,
    #    switches back to hard_reset=True on a new seed, and does not latch
    #    _last_hard_seed if the first hard reset raises.
    rob = _FakeRobosuite()
    worker = _LiberoWorkerEnv(lambda: rob)
    worker.seed(7)
    rob.fail_next_reset = True
    with pytest.raises(RuntimeError, match="boom during reset"):
        worker.reset()
    worker.reset()
    worker.seed(7)
    worker.reset()
    worker.seed(8)
    worker.reset()
    assert rob.reset_hard_flags == [True, True, False, True]

    # 2. LiberoEnv.reset() disables camera rendering during settling steps
    #    0..num_steps_wait-2, enables on num_steps_wait-1, and restores via finally.
    monkeypatch.setenv("LIBERO_TYPE", "standard")
    robs = [_FakeRobosuite(), _FakeRobosuite()]
    env = LiberoEnv.__new__(LiberoEnv)
    env.cfg = OmegaConf.create(
        {
            "num_steps_wait": 4,
            "reset_gripper_open": True,
            "max_episode_steps": 10,
            "reward_coef": 1.0,
        }
    )
    env.num_envs = 2
    env.group_size = 1
    env.num_group = 2
    env.art_cluster_states = False
    env.seed = 0
    env.is_eval = False
    env.is_start = False
    env.is_libero_mem = False
    env.auto_reset = False
    env.ignore_terminations = False
    env.use_rel_reward = False
    env.use_step_penalty = False
    env.use_fixed_reset_state_ids = True
    env.skip_intermediate_renders = True
    env.short_memory = None
    env.specific_reset_id = None
    env.current_raw_obs = None
    env.cumsum_trial_id_bins = np.array([5])
    env.task_ids = np.array([0, 0])
    env.trial_ids = np.array([0, 1])
    env.task_descriptions = ["task", "task"]
    env.task_suite = Mock()
    env.task_suite.get_task_init_states.return_value = np.zeros((5, 2))
    env.prev_step_reward = np.zeros(2)
    env._elapsed_steps = np.zeros(2, dtype=np.int32)
    env._init_metrics()
    env.env = BatchVectorEnv(
        [lambda r=r: _LiberoWorkerEnv(lambda: r) for r in robs],
        in_process=True,
    )
    try:
        env.reset(reset_state_ids=np.array([0, 1]))
        for r in robs:
            assert r.render_enabled_on_step == [False, False, False, True]
            assert r.reset_hard_flags == [True]
        # Second reset on the same task skips hard_reset.
        env.reset(reset_state_ids=np.array([2, 3]))
        for r in robs:
            assert r.reset_hard_flags == [True, False]
            assert r.render_enabled_on_step[-4:] == [False, False, False, True]

        # Exception mid-settling still re-enables camera rendering via finally.
        robs[0].fail_on_step = robs[0]._step_calls + 2
        with pytest.raises(RuntimeError, match="boom during settling"):
            env.reset(reset_state_ids=np.array([0, 1]))
        assert all(obs._enabled for obs in robs[0]._observables.values())
        assert all(obs._enabled for obs in robs[1]._observables.values())

        # Exception inside _reconfigure (after disable_render=True) also restores rendering.
        robs[0].fail_on_step = None
        env.task_suite.get_task_init_states.side_effect = RuntimeError(
            "boom during reconfigure"
        )
        with pytest.raises(RuntimeError, match="boom during reconfigure"):
            env.reset(reset_state_ids=np.array([0, 1]))
        assert all(obs._enabled for obs in robs[0]._observables.values())
        assert all(obs._enabled for obs in robs[1]._observables.values())

        # F2: explicit skip_intermediate_renders=False also disables settling skip.
        env.task_suite.get_task_init_states.side_effect = None
        env.skip_intermediate_renders = False
        robs[0].render_enabled_on_step.clear()
        robs[1].render_enabled_on_step.clear()
        env.reset(reset_state_ids=np.array([0, 1]))
        for r in robs:
            assert r.render_enabled_on_step == [True, True, True, True]
    finally:
        env.env.close()

    # F2: sensor-based robosuite observables keep _enabled=True (advancing
    #     sampling clocks identically) and handle hard_reset observable rebuilds.
    class _ClockObservable:
        def __init__(self, tag: str) -> None:
            self._enabled = True
            self.clock = 0
            self.render_calls = 0

            def _sensor(_cache):
                self.render_calls += 1
                return np.full((2, 2, 3), self.clock, dtype=np.uint8)

            _sensor.__modality__ = "image"
            self._sensor = _sensor
            self.tag = tag

        def update(self):
            if self._enabled:
                self.clock += 1
                return self._sensor({})
            return None

    class _ClockRobosuite:
        def __init__(self) -> None:
            self.hard_reset = True
            self._build_observables("v1")

        def _build_observables(self, tag: str) -> None:
            self._observables = {
                "agentview_image": _ClockObservable(tag),
                "robot0_eye_in_hand_image": _ClockObservable(tag),
            }

        def seed(self, _seed: int) -> list[int]:
            return [_seed]

        def reset(self):
            if self.hard_reset:
                self._build_observables("v2")
            return {}

        def step(self):
            return {k: obs.update() for k, obs in self._observables.items()}

        def close(self) -> None:
            return None

    clock_rob = _ClockRobosuite()
    clock_worker = _LiberoWorkerEnv(lambda: clock_rob)
    clock_worker.seed(1)
    clock_worker.set_camera_rendering(False)
    clock_worker.reset()  # hard_reset rebuilds observables to v2
    clock_worker.set_camera_rendering(False)
    for _ in range(3):
        clock_rob.step()
    # Clocks kept ticking while rendering calls were skipped.
    assert clock_rob._observables["agentview_image"].clock == 3
    assert clock_rob._observables["agentview_image"].render_calls == 0
    assert clock_rob._observables["agentview_image"]._enabled is True
    # Re-enabling restores the v2 sensor (not stale v1) and renders at clock=4.
    clock_worker.set_camera_rendering(True)
    out = clock_rob.step()
    assert clock_rob._observables["agentview_image"].tag == "v2"
    assert clock_rob._observables["agentview_image"].clock == 4
    assert clock_rob._observables["agentview_image"].render_calls == 1
    assert int(out["agentview_image"][0, 0, 0]) == 4


def test_libero_ordered_reset_state_ids_skips_task_affinity_permutation():
    from rlinf.envs.sim.libero.libero_env import LiberoEnv

    env = object.__new__(LiberoEnv)
    env.is_eval = False
    env.cfg = OmegaConf.create({"use_ordered_reset_state_ids": True})
    env.num_envs = 2
    env.num_group = 2
    env.group_size = 1
    env.task_ids = np.array([1, 0])
    env.cumsum_trial_id_bins = np.array([5, 10])
    env._get_ordered_reset_state_ids = lambda n: np.array([0, 5])[:n]

    env.update_reset_state_ids()
    # Ordered reset preserves exact slot-to-state ordering ([0, 5]) rather than
    # permuting to [5, 0] to match prior task_ids [1, 0].
    assert env.reset_state_ids.tolist() == [0, 5]

    env.cfg = OmegaConf.create({"use_ordered_reset_state_ids": False})
    env._get_random_reset_state_ids = lambda n: np.array([0, 5])[:n]
    env.update_reset_state_ids()
    assert env.reset_state_ids.tolist() == [5, 0]


def test_libero_plus_noise_task_keeps_agentview_enabled_when_skipping_renders():
    from rlinf.envs.sim.libero.libero_env import _LiberoWorkerEnv

    class _FakeObservable:
        def __init__(self) -> None:
            self._enabled = True

    class _FakeLiberoPlusEnv:
        def __init__(self, noise: int) -> None:
            self.noise = noise
            self._observables = {
                "agentview_image": _FakeObservable(),
                "robot0_eye_in_hand_image": _FakeObservable(),
            }

        def step(self, _action: Any):
            obs: dict[str, Any] = {}
            for name, observable in self._observables.items():
                if observable._enabled:
                    obs[name] = np.zeros((2, 2, 3), dtype=np.uint8)
            # Mirrors liberoplus ControlEnv.step(): reads agentview_image when noise != 0.
            if self.noise != 0:
                _ = obs["agentview_image"]
            return obs, 0.0, False, {}

        def close(self) -> None:
            return None

    noisy = _FakeLiberoPlusEnv(noise=12)
    worker = _LiberoWorkerEnv(lambda: noisy)
    worker.set_camera_rendering(False)
    assert noisy._observables["agentview_image"]._enabled is True
    assert noisy._observables["robot0_eye_in_hand_image"]._enabled is False
    obs, _, _, _ = worker.step(np.zeros(7))
    assert "agentview_image" in obs and "robot0_eye_in_hand_image" not in obs
    worker.set_camera_rendering(True)
    assert noisy._observables["robot0_eye_in_hand_image"]._enabled is True

    clean = _FakeLiberoPlusEnv(noise=0)
    clean_worker = _LiberoWorkerEnv(lambda: clean)
    clean_worker.set_camera_rendering(False)
    assert clean._observables["agentview_image"]._enabled is False
    assert clean._observables["robot0_eye_in_hand_image"]._enabled is False


def test_libero_chunk_step_aligns_rewards_dones_and_valid_action_mask():
    from rlinf.envs.sim.libero.libero_env import LiberoEnv

    env = LiberoEnv.__new__(LiberoEnv)
    env.num_envs = 2
    env.is_eval = False
    env.auto_reset = True
    env.ignore_terminations = False
    env.skip_intermediate_renders = False
    env.art_cluster_states = False

    step_idx = {"n": 0}

    def fake_step(
        actions, auto_reset=False, _skip_obs_wrap=False, _include_history=True
    ):
        del actions, auto_reset, _skip_obs_wrap, _include_history
        step_idx["n"] += 1
        # Slot 0 succeeds on step 2 and stays true on padded steps 3-4.
        slot0_done = step_idx["n"] >= 2
        return (
            {"states": torch.zeros(2, 1)},
            torch.tensor([1.0 if slot0_done else 0.0, 0.0]),
            torch.tensor([slot0_done, False]),
            torch.tensor([False, False]),
            {},
        )

    env.step = fake_step
    env._handle_auto_reset = lambda dones, obs, infos: (obs, infos, None)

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


def test_libero_eval_collect_episode_respects_mid_chunk_done(tmp_path):
    import pickle
    from types import SimpleNamespace

    from rlinf.envs.sim.libero.libero_env import LiberoEnv
    from rlinf.envs.wrappers.collect_episode import CollectEpisode

    env = LiberoEnv.__new__(LiberoEnv)
    env.num_envs = 1
    env.is_eval = True
    env.auto_reset = True
    env.ignore_terminations = False
    env.skip_intermediate_renders = False
    env.art_cluster_states = False
    env.env = SimpleNamespace(close=lambda: None)

    state = {"chunk": 0, "step": 0}

    def fake_reset():
        return {"states": torch.tensor([[0.0]])}, {}

    def fake_step(
        actions, auto_reset=False, _skip_obs_wrap=False, _include_history=True
    ):
        del auto_reset, _skip_obs_wrap, _include_history
        state["step"] += 1
        step_in_chunk = state["step"]
        if state["chunk"] == 0:
            done = step_in_chunk >= 2
            obs_val = float(min(step_in_chunk, 3))
        else:
            done = step_in_chunk >= 4
            obs_val = float(100 + step_in_chunk)
        return (
            {"states": torch.tensor([[obs_val]])},
            torch.tensor([1.0 if done else 0.0]),
            torch.tensor([done]),
            torch.tensor([False]),
            {"success": np.array([done])},
        )

    def fake_auto_reset(dones, obs, infos):
        del dones, obs, infos
        if state["chunk"] == 0:
            final_obs = {"states": torch.tensor([[2.0]])}
            reset_obs = {"states": torch.tensor([[99.0]])}
        else:
            final_obs = {"states": torch.tensor([[104.0]])}
            reset_obs = {"states": torch.tensor([[199.0]])}
        state["chunk"] += 1
        state["step"] = 0
        return (
            reset_obs,
            {
                "final_observation": final_obs,
                "final_info": {"success": np.array([True])},
            },
            np.array([True]),
        )

    env.reset = fake_reset
    env.step = fake_step
    env._handle_auto_reset = fake_auto_reset

    collector = CollectEpisode(env, str(tmp_path), num_envs=1)
    collector.reset()
    chunk0 = np.array([[[1.0], [2.0], [3.0], [4.0]]], dtype=np.float32)
    chunk1 = np.array([[[11.0], [12.0], [13.0], [14.0]]], dtype=np.float32)
    _, _, _, _, infos0 = collector.chunk_step(chunk0)
    assert infos0[-1]["valid_action_mask"].tolist() == [[True, True, False, False]]
    collector.chunk_step(chunk1)
    collector.close()

    files = sorted(tmp_path.rglob("*_env_0_*.pkl"))
    assert len(files) == 2
    ep0 = pickle.loads(files[0].read_bytes())
    ep1 = pickle.loads(files[1].read_bytes())

    assert np.asarray(ep0["actions"]).ravel().tolist() == [1.0, 2.0]
    assert [o["states"].item() for o in ep0["observations"]] == [0.0, 1.0, 2.0]
    assert len(ep0["observations"]) == len(ep0["actions"]) + 1
    assert ep0["terminated"] == [False, False, True]

    assert np.asarray(ep1["actions"]).ravel().tolist() == [11.0, 12.0, 13.0, 14.0]
    assert [o["states"].item() for o in ep1["observations"]] == [
        99.0,
        101.0,
        102.0,
        103.0,
        104.0,
    ]
    assert len(ep1["observations"]) == len(ep1["actions"]) + 1
    assert ep1["terminated"] == [False, False, False, False, True]
