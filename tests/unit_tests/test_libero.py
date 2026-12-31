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
import multiprocessing
import os
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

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
    env._shared_rendering = False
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


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("is_libero_mem", [False, True])
def test_libero_partial_reset_preserves_other_histories(
    libero_history_env, shared, is_libero_mem
):
    env = libero_history_env
    env._shared_rendering = shared
    env._is_start = False
    env.is_eval = True
    env.is_libero_mem = is_libero_mem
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
    other = dict(
        raw_obs,
        agentview_image=np.arange(12, dtype=image_dtype).reshape(2, 2, 3),
        robot0_eye_in_hand_image=np.arange(12, 24, dtype=image_dtype).reshape(2, 2, 3),
    )
    env.current_raw_obs = [raw_obs.copy(), other]
    from rlinf.envs import BatchVectorEnv

    class _StubLiberoWorker:
        def seed(self, _seed):
            return [_seed]

        def reset(self):
            return "scene" if shared else raw_obs

        def set_scenes(self, models):
            assert models == {0: "scene"}

        def render_batch(self, states):
            assert list(states) == [0]
            np.testing.assert_array_equal(states[0], [42])
            return {0: {k: v for k, v in raw_obs.items() if k.endswith("_image")}}

        def set_init_state(self, _state):
            return raw_obs

        def step(self, _action):
            if shared:
                obs = {k: v for k, v in raw_obs.items() if not k.endswith("_image")}
                obs["render_state"] = np.array([42])
                return obs, 0.0, False, {}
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

    for key, extract in (
        ("main_images", get_libero_image),
        ("wrist_images", get_libero_wrist_image),
    ):
        expected = extract(other, is_libero_mem=is_libero_mem)
        np.testing.assert_array_equal(obs[key][1].numpy(), expected)
        assert obs[key].is_contiguous()
    assert obs["history"]["frame_mask"][0].tolist() == [False, False, True]
    assert obs["history"]["main_images"][0, :, 0, 0, 0].tolist() == [0, 0, 9]
    assert obs["history"]["wrist_images"][0, :, 0, 0, 0].tolist() == [0, 0, 19]
    torch.testing.assert_close(obs["history"]["time_offsets"][0], torch.zeros(3))
    for key in before:
        torch.testing.assert_close(obs["history"][key][1], before[key][1])

    assert before["main_images"][0, :, 0, 0, 0].tolist() == [2, 4, 6]
    assert before["frame_mask"][0].tolist() == [True, True, True]


@pytest.fixture
def render_backend(monkeypatch):
    """Record vendor context bindings and frees without requiring a GPU."""
    active = []
    released = []

    def load(xml):
        data = SimpleNamespace(
            **{
                f"{prefix}_{suffix}": np.zeros((2, width))
                for prefix in ("geom", "site", "cam")
                for suffix, width in (("xpos", 3), ("xmat", 9))
            },
            light_xpos=np.zeros(3),
            light_xdir=np.zeros(3),
            xpos=np.zeros(3),
            xmat=np.zeros(9),
            xipos=np.zeros(3),
            ximat=np.zeros(9),
        )
        model = SimpleNamespace(
            geom_rgba=np.zeros(4), site_rgba=np.zeros(4), camera_name2id=lambda _: 0
        )
        return SimpleNamespace(
            name=xml,
            data=data,
            model=model,
            free=lambda: released.append((xml, active[-1])),
        )

    def context(sim, device_id):
        return SimpleNamespace(
            sim=sim,
            gl_ctx=SimpleNamespace(make_current=lambda: active.append(sim.name)),
            vopt=SimpleNamespace(geomgroup=np.zeros(2)),
            con=SimpleNamespace(sim=sim, offWidth=640, offHeight=480),
            render=Mock(),
        )

    monkeypatch.setitem(
        sys.modules,
        "robosuite.utils.binding_utils",
        SimpleNamespace(
            MjSim=SimpleNamespace(from_xml_string=load),
            MjRenderContextOffscreen=context,
        ),
    )
    monkeypatch.setitem(sys.modules, "mujoco", Mock())
    return load, active, released


@pytest.mark.parametrize("orientation", [1, -1])
def test_libero_shared_render_worker(monkeypatch, render_backend, orientation):
    """Run the worker and scene cache with only the vendor APIs replaced."""
    pytest.importorskip("gymnasium")
    from rlinf.envs.sim.libero.libero_env import _SharedRenderWorker

    load, active, released = render_backend
    sim = load("physics")
    rob = SimpleNamespace(
        render_gpu_device_id=0,
        render_collision_mesh=False,
        render_visual_mesh=True,
        control_freq=20,
        add_observable=Mock(),
        hard_reset=True,
        model=SimpleNamespace(get_xml=Mock(side_effect=["initial", "table", "sink"])),
        camera_names=["agentview", "wrist"],
        camera_widths=[4, 3],
        camera_heights=[3, 2],
        camera_depths=[True, False],
    )
    env = SimpleNamespace(env=rob, sim=sim, seed=Mock(), reset=Mock(), close=Mock())
    control = Mock(return_value=env)
    monkeypatch.setitem(
        sys.modules,
        "libero.libero.envs.env_wrapper",
        SimpleNamespace(ControlEnv=control),
    )
    sensor = Mock(return_value=lambda fn: fn)
    monkeypatch.setitem(
        sys.modules,
        "robosuite.utils.observables",
        SimpleNamespace(
            sensor=sensor,
            Observable=lambda name, **kw: SimpleNamespace(name=name, **kw),
        ),
    )
    macros = SimpleNamespace(IMAGE_CONVENTION="test")
    monkeypatch.setitem(sys.modules, "robosuite", SimpleNamespace(macros=macros))
    monkeypatch.setitem(
        sys.modules,
        "robosuite.utils.mjcf_utils",
        SimpleNamespace(IMAGE_CONVENTION_MAPPING={"test": orientation}),
    )

    def read_pixels(rgb, z, viewport, con):
        rows = np.arange(len(rgb)) + con.sim.data.cam_xpos[0, 0]
        rgb[:] = rows[:, None, None]
        rgb[-1] = [255, 0, 255]
        if z is not None:
            z[:] = rows[:, None] / 8

    sys.modules["mujoco"].mjr_readPixels.side_effect = read_pixels
    worker = _SharedRenderWorker(
        {"seed": 7, "bddl_file_name": "task.bddl"}, is_libero_mem=False
    )
    try:
        control.assert_called_once_with(
            bddl_file_name="task.bddl",
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
        )
        env.seed.assert_called_once_with(7)
        sensor.assert_called_once_with(modality="image")
        rob.add_observable.assert_called_once()
        observable = rob.add_observable.call_args.args[0]
        assert (observable.name, observable.sampling_rate) == ("render_state", 20)
        worker.set_camera_rendering(False)
        assert observable.sensor({}).size == 0
        worker.set_camera_rendering(True)
        sim.data.cam_xpos[0, 0] = 2
        sample = observable.sensor({})
        sim.data.cam_xpos[0, 0] = 4

        # A direct request before reset renders the live pose in native row order.
        assert not active
        live = worker.render_camera(width=4, height=3)
        np.testing.assert_array_equal(live[:, 0, 0], [4, 5, 6])
        assert active == ["initial"]
        worker.seed(7)
        xml = worker.reset()
        assert xml == "table"
        assert worker.reset() is None
        worker.seed(8)
        assert worker.reset() == "sink"
        worker.set_scenes({0: "sink", 1: xml})
        assert released == [("initial", "initial")]

        frames = worker.render_batch({1: sample})[1]
        assert set(frames) == {"agentview_image", "agentview_depth", "wrist_image"}
        rgb, z = frames["agentview_image"], frames["agentview_depth"]
        wrist = frames["wrist_image"]
        assert rgb.shape == (3, 4, 3) and z.shape == (3, 4, 1)
        assert wrist.shape == (2, 3, 3)
        rows = np.array([2, 3, 4])
        np.testing.assert_array_equal(rgb[:, 0, 0], rows[::orientation])
        np.testing.assert_array_equal(z[:, 0, 0], rows[::orientation] / 8)
        np.testing.assert_array_equal(wrist[:, 0, 0], rows[:2][::orientation])
    finally:
        worker.close()
    worker.close()
    env.close.assert_called_once()
    assert released == [("initial", "initial"), ("table", "table")]


def test_libero_shared_scene_lifetime_and_camera_samples(render_backend):
    """Two slots can reuse the same model with independent poses and visibility."""
    from rlinf.envs.sim.libero.rendering import RenderScenes, capture_visuals

    load, active, released = render_backend
    source = load("kitchen")
    source.data.cam_xpos[1] = [1, 2, 3]
    source.model.site_rgba[3] = 1
    first = capture_visuals(source)
    source.data.cam_xpos[1] = [4, 5, 6]
    source.model.site_rgba[3] = 0
    second = capture_visuals(source)

    scenes = RenderScenes(0, False, True)
    scenes.update({0: "kitchen", 1: "kitchen"})
    a = scenes.prepare(0, first).sim
    np.testing.assert_array_equal(a.data.cam_xpos[1], [1, 2, 3])
    assert a.model.site_rgba[3] == 1
    b = scenes.prepare(1, second).sim
    assert a is b
    np.testing.assert_array_equal(b.data.cam_xpos[1], [4, 5, 6])
    assert b.model.site_rgba[3] == 0

    scenes.update({0: "table"})
    assert not released
    assert scenes.prepare(0, second).sim.name == active[-1] == "table"
    assert scenes.prepare(1, first).sim.name == active[-1] == "kitchen"
    scenes.update({1: "table"})
    assert released == [("kitchen", "kitchen")]
    scenes.close()
    scenes.close()
    assert released == [("kitchen", "kitchen"), ("table", "table")]


@pytest.mark.parametrize(
    ("failures", "depth_only"), [(0, False), (1, False), (1, True), (2, False)]
)
def test_libero_readback_retries_same_sample_once(
    monkeypatch, render_backend, failures, depth_only
):
    """Recover unwritten buffers and preserve legitimate black frames."""
    from rlinf.envs.sim.libero.rendering import RenderScenes, capture_visuals

    load, _, released = render_backend
    source = load("table")
    source.data.cam_xpos[0] = [1, 2, 3]
    state = capture_visuals(source)
    calls = []

    def read_pixels(rgb, z, viewport, con):
        calls.append(con.sim)
        np.testing.assert_array_equal(con.sim.data.cam_xpos[0], [1, 2, 3])
        if depth_only or len(calls) > failures:
            rgb.fill(0)
            rgb[-1] = [255, 0, 255]
        if len(calls) > failures:
            z.fill(0.5)

    vendor = Mock(mjr_readPixels=read_pixels)
    monkeypatch.setitem(sys.modules, "mujoco", vendor)
    scenes = RenderScenes(0, False, True)
    scenes.update({1: "table"})
    if failures == 2:
        with pytest.raises(RuntimeError, match="wrist.*slot 1.*failed readback twice"):
            scenes.render(1, state, "wrist", 9, 5, True)
    else:
        rgb, z = scenes.render(1, state, "wrist", 9, 5, True)
        assert rgb.shape == (5, 9, 3) and not rgb.any()
        assert z.shape == (5, 9) and (z == 0.5).all()
    assert len(calls) == (2 if failures else 1)
    vendor.mjr_resizeOffscreen.assert_not_called()
    assert vendor.mjr_rectangle.call_count == len(calls)
    vendor.MjrRect.assert_any_call(0, 5, 9, 1)
    vendor.MjrRect.assert_any_call(0, 0, 9, 6)
    if failures:
        assert calls[0] is not calls[1]
        assert released == [("table", "table")]
    assert vendor.mjr_finish.call_count == int(bool(failures))
    scenes.close()
    assert vendor.mjr_finish.call_count == len(calls)


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [(641, 5, (641, 480)), (9, 480, (640, 481)), (641, 481, (641, 482))],
)
def test_libero_offscreen_resize(render_backend, width, height, expected):
    """Grow only the overflowing axes, including space for the readback marker."""
    from rlinf.envs.sim.libero.rendering import RenderScenes, capture_visuals

    load, _, _ = render_backend
    state = capture_visuals(load("table"))
    scenes = RenderScenes(0, False, True)
    scenes.update({0: "table"})
    context = scenes.prepare(0, state)
    vendor = sys.modules["mujoco"]

    def read_pixels(rgb, z, viewport, con):
        vendor.mjr_resizeOffscreen.assert_called_once_with(*expected, context.con)
        rgb[-1] = [255, 0, 255]

    vendor.mjr_readPixels.side_effect = read_pixels
    rgb = scenes.render(0, state, "agentview", width, height, False)
    assert rgb.shape == (height, width, 3)
    scenes.close()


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
        "            bddl_file=f'task{task_id}.bddl', language='move the object')\n"
        "    def get_task_init_states(self, task_id):\n"
        "        return np.arange(6).reshape(3, 2)\n"
    )
    robosuite_ctx = root / "robosuite" / "renderers" / "context"
    robosuite_ctx.mkdir(parents=True)
    for pkg_dir in (
        root / "robosuite",
        root / "robosuite" / "renderers",
        robosuite_ctx,
    ):
        (pkg_dir / "__init__.py").write_text("")
    (robosuite_ctx / "egl_context.py").write_text(
        """
import threading

EGL_DISPLAY = object()
_bound_by_thread = {}
_owner_by_ctx = {}


class EGL:
    EGL_NO_SURFACE = None
    EGL_NO_CONTEXT = None

    @staticmethod
    def eglMakeCurrent(display, draw, read, ctx):
        assert display is EGL_DISPLAY
        tid = threading.get_ident()
        prev = _bound_by_thread.pop(tid, None)
        if prev is not None and _owner_by_ctx.get(prev) == tid:
            del _owner_by_ctx[prev]
        if ctx is not None:
            owner = _owner_by_ctx.get(ctx)
            if owner is not None and owner != tid:
                raise RuntimeError("EGL_BAD_ACCESS: context current on another thread")
            _bound_by_thread[tid] = ctx
            _owner_by_ctx[ctx] = tid
        return True


def current_context():
    return _bound_by_thread.get(threading.get_ident())
"""
    )
    (package / "envs.py").write_text(
        """
import os
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
from robosuite.renderers.context import egl_context

class Context:
    def make_current(self):
        egl_context.EGL.eglMakeCurrent(
            egl_context.EGL_DISPLAY,
            egl_context.EGL.EGL_NO_SURFACE,
            egl_context.EGL.EGL_NO_SURFACE,
            self,
        )


class OffScreenRenderEnv(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(2,))
    action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,))

    def __init__(self, close_log=None, bddl_file_name="", **kwargs):
        if bddl_file_name.endswith("task1.bddl"):
            raise ValueError("invalid simulator")
        self.close_log = close_log
        self.fixture_pos = np.zeros(3)
        self.dynamic_state = np.zeros(2)
        self.new_context()

    def new_context(self):
        self.context = Context()
        self.context.make_current()
        self.sim = SimpleNamespace(
            _render_context_offscreen=SimpleNamespace(gl_ctx=self.context),
            render=self.render,
        )

    def seed(self, seed):
        self.reset_seed = seed
        np.random.seed(seed)
        return [seed]

    def reset(self):
        assert egl_context.current_context() is self.context
        self.new_context()
        self.fixture_pos = np.random.uniform(size=3)
        self.dynamic_state = np.zeros(2)
        return self.fixture_pos[0]

    def set_init_state(self, state):
        assert egl_context.current_context() is self.context
        # Like LIBERO, restoring dynamic state leaves fixture poses alone.
        self.dynamic_state = np.array(state, copy=True)
        return self.dynamic_state.copy()

    def get_sim_state(self):
        return {
            "pid": os.getpid(),
            "reset_seed": self.reset_seed,
            "fixture_pos": self.fixture_pos.copy(),
            "dynamic_state": self.dynamic_state.copy(),
        }

    def step(self, action):
        assert egl_context.current_context() is self.context
        if action is None:
            np.random.random()
            raise ValueError("missing action")
        return np.random.random(), 0.0, False, {}

    def render(self, **kwargs):
        assert egl_context.current_context() is self.context
        return self.dynamic_state.copy()

    def close(self):
        assert egl_context.current_context() is self.context
        egl_context.EGL.eglMakeCurrent(
            egl_context.EGL_DISPLAY,
            egl_context.EGL.EGL_NO_SURFACE,
            egl_context.EGL.EGL_NO_SURFACE,
            egl_context.EGL.EGL_NO_CONTEXT,
        )
        del self.sim
        if self.close_log is not None:
            with open(self.close_log, "a") as log:
                print(self.reset_seed, file=log)
"""
    )
    module_names = (
        "libero",
        "robosuite",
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


def _in_process_libero_env(template, **params):
    env = copy(template)
    env.num_envs = 2
    env.is_eval = False
    env.cfg = OmegaConf.create(
        OmegaConf.to_container(template.cfg), flags={"allow_objects": True}
    )
    env.cfg.use_subproc_vector_env = False
    env.cfg.init_params = params
    env.task_ids = template.task_ids[:2].copy()
    env.trial_ids = template.trial_ids[:2].copy()
    return env


def test_libero_in_process_switches_context_and_rng(libero_reset_env, tmp_path):
    from rlinf.envs.process import per_env

    log = str(tmp_path / "closed")
    env = _in_process_libero_env(libero_reset_env, close_log=log)
    parent = np.random.get_state()
    first, second = np.random.RandomState(11), np.random.RandomState(12)
    third = np.random.RandomState(13)
    try:
        env._init_env()
        assert env.env.in_process
        with env.env as batch:
            assert {s["pid"] for s in batch.get_sim_state()} == {os.getpid()}
            batch.seed(per_env([11, 12]))
            assert batch.on([1, 0]).reset() == [
                second.uniform(size=3)[0],
                first.uniform(size=3)[0],
            ]
            batch.on([1, 0]).set_init_state(per_env([[1], [0]]))
            assert [x.item() for x in batch.on([1, 0]).render_camera()] == [1, 0]
            assert batch[1].step(0)[0] == second.random()
            assert batch[0].step(0)[0] == first.random()
            batch[1].reconfigure({"seed": 13, "close_log": log})
            assert batch[1].reset() == third.uniform(size=3)[0]
            with pytest.raises(ValueError, match="missing action"):
                batch[1].step(None)
            third.random()
            assert batch[0].step(0)[0] == first.random()
            assert batch[1].step(0)[0] == third.random()
        assert (tmp_path / "closed").read_text().splitlines() == ["12", "11", "13"]
        np.testing.assert_equal(np.random.get_state(), parent)
    finally:
        np.random.set_state(parent)


def test_libero_in_process_batches_share_current_process(libero_reset_env):
    pids = {s["pid"] for s in libero_reset_env.env.get_sim_state()}
    assert len(pids) == libero_reset_env.num_envs
    assert os.getpid() not in pids

    before = {proc.pid for proc in multiprocessing.active_children()}
    train, evaluation, stage = [
        _in_process_libero_env(libero_reset_env) for _ in range(3)
    ]
    evaluation.is_eval = True
    batches = [train, evaluation, stage]
    with ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(lambda env: env._init_env(), batches))
    try:
        assert {s["pid"] for env in batches for s in env.env.get_sim_state()} == {
            os.getpid()
        }
        assert {proc.pid for proc in multiprocessing.active_children()} == before
        # Concurrent resets on different threads mirror EnvWorker.bootstrap_step().
        with ThreadPoolExecutor(max_workers=3) as executor:
            list(executor.map(lambda env: env.env.reset(), batches))
        train.close()
        train.close()
        stage.close()
        evaluation.env.on([1, 0]).reset()
        assert evaluation.env[0].get_sim_state()["pid"] == os.getpid()
    finally:
        for env in batches:
            env.close()


def test_libero_in_process_rolls_back_failed_batch(libero_reset_env, tmp_path):
    log = tmp_path / "closed"
    env = _in_process_libero_env(libero_reset_env, close_log=str(log))
    env.task_ids[1] = 1
    before = {proc.pid for proc in multiprocessing.active_children()}
    with pytest.raises(ValueError, match="invalid simulator"):
        env._init_env()
    assert log.read_text().splitlines() == [str(env.seed)]
    assert {proc.pid for proc in multiprocessing.active_children()} == before


def test_libero_in_process_config_validation(libero_reset_env):
    env = _in_process_libero_env(libero_reset_env)
    env.cfg.use_subproc_vector_env = "false"
    with pytest.raises(TypeError, match="use_subproc_vector_env"):
        env._init_env()


def test_libero_shared_renderer_config_validation(libero_reset_env, monkeypatch):
    """Reject incompatible modes before launching any worker."""
    env = _in_process_libero_env(libero_reset_env)
    for invalid in ("false", 1, None):
        env.cfg.shared_rendering = invalid
        with pytest.raises(TypeError, match="shared_rendering"):
            env._init_env()

    env.cfg.shared_rendering = True
    with pytest.raises(ValueError, match="use_subproc_vector_env"):
        env._init_env()

    env.cfg.use_subproc_vector_env = True
    for variant in ("pro", "plus"):
        monkeypatch.setenv("LIBERO_TYPE", variant)
        with pytest.raises(ValueError, match="standard LIBERO"):
            env._init_env()
    monkeypatch.setenv("LIBERO_TYPE", "standard")
    env.is_libero_mem = True
    with pytest.raises(ValueError, match="standard LIBERO"):
        env._init_env()
    env.is_libero_mem = False
    for renderer in ("nvisii", None):
        env.cfg.init_params.renderer = renderer
        with pytest.raises(ValueError, match=r"init_params\.renderer"):
            env._init_env()
    env.cfg.init_params.renderer = "mujoco"
    env.cfg.init_params.camera_segmentations = "instance"
    with pytest.raises(ValueError, match="camera_segmentations"):
        env._init_env()


def test_libero_in_process_failed_reconfigure(libero_reset_env, tmp_path):
    log = tmp_path / "closed"
    env = _in_process_libero_env(libero_reset_env, close_log=str(log))
    env._init_env()
    with env.env as batch:
        batch[0].seed(11)
        batch[1].seed(12)
        with pytest.raises(ValueError, match="invalid simulator"):
            batch[0].reconfigure({"seed": 13, "bddl_file_name": "task1.bddl"})
        batch[0].close()
        assert batch[1].get_sim_state()["reset_seed"] == 12
    assert log.read_text().splitlines() == ["11", "12"]


def test_libero_in_process_art_grouped_reset(libero_reset_env):
    parent = np.random.get_state()
    env = _in_process_libero_env(libero_reset_env)
    env.cfg.art_grouped_reset = True
    env._init_env()
    try:
        env._reconfigure([0, 0], [0, 1])
        left, right = env.env.get_sim_state()
        np.testing.assert_array_equal(left["fixture_pos"], right["fixture_pos"])
        np.testing.assert_array_equal(
            left["fixture_pos"], np.random.RandomState(84).uniform(size=3)
        )
        np.testing.assert_equal(np.random.get_state(), parent)
    finally:
        env.close()
        np.random.set_state(parent)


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
    env._shared_rendering = False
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
    env._shared_rendering = False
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
