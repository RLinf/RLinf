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

from __future__ import annotations

import copy
import functools
import glob
import importlib
import os
import re
import sys
import threading
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from types import ModuleType
from typing import TYPE_CHECKING, Any, ClassVar

import gymnasium as gym
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from rlinf.envs.env import ActionContext
from rlinf.envs.process import ProcessConfig, per_env
from rlinf.envs.sim.libero.art_state import ART_PHASES, cluster_features, object_state
from rlinf.envs.sim.libero.rendering import RenderScenes, capture_visuals
from rlinf.envs.sim.libero.utils import (
    build_interleaved_eval_reset_state_ids,
    distribute_reset_state_ids_round_robin,
    get_benchmark_overridden,
    get_libero_type,
    import_libero_module,
    quat2axisangle,
    record_completed_episode_task_stats,
)
from rlinf.envs.utils import (
    list_of_dict_to_dict_of_list,
    parse_short_memory_config,
    resolve_skip_intermediate_renders,
    restore_camera_rendering,
    sample_short_memory_frames,
    set_robosuite_camera_rendering,
    short_memory_window_capacity,
    to_tensor,
    valid_action_mask_from_counts,
)
from rlinf.envs.vector_env import BatchVectorEnv
from rlinf.utils.logging import get_logger

if TYPE_CHECKING:
    from libero.libero.benchmark import Benchmark
    from libero.libero.envs.env_wrapper import ControlEnv

    from rlinf.scheduler import WorkerInfo


def _repoint_libero_config(libero_module: ModuleType) -> None:
    """Point LIBERO's cached config at the package that is actually installed.

    LIBERO writes absolute paths into a config file under ``$HOME`` the first
    time it is imported and afterwards only reads it back, so a config left by
    another venv on the same machine silently redirects asset and init-state
    lookups to directories this venv does not have.
    """
    installed_root = os.path.dirname(os.path.abspath(libero_module.__file__))
    try:
        configured_root = libero_module.get_libero_path("benchmark_root")
    except Exception:
        configured_root = None
    if configured_root != installed_root:
        libero_module.set_libero_default_path(installed_root)


logger = get_logger()


class _LiberoWorkerEnv:
    """Single LIBERO simulator instance hosted inside a :class:`BatchVectorEnv` worker."""

    CAMERA_OBS_NAMES: tuple[str, ...] = (
        "agentview_image",
        "robot0_eye_in_hand_image",
    )

    def __init__(
        self,
        env_fn: Callable[[], gym.Env],
        *,
        is_libero_mem: bool = False,
    ) -> None:
        self.env = env_fn()
        self.is_libero_mem = is_libero_mem
        # Reset settling steps must not advance LIBERO-Mem subgoals.
        self._track_subgoals = False
        self._last_seed: int | None = None
        self._last_hard_seed: int | None = None
        self._saved_camera_sensors: dict[str, tuple[Any, Any]] = {}

    @staticmethod
    def _update_subgoal_progress(env: Any) -> dict[str, float | int | bool]:
        """Advance the ordered goals once per control step."""
        core = env.env
        core._check_success(inc=True)
        completed = len(core._satisfied_subgoals)
        total = core.get_goal_sequence_len()
        return {
            "strict_success": completed >= total and bool(core._check_success()),
            "subgoals_completed": completed,
            "subgoals_total": total,
            "subgoal_progress": completed / total,
            "overshot": bool(core._overshot),
        }

    @staticmethod
    def _unwrap_robosuite(env: Any) -> Any:
        rob = getattr(env, "env", env)
        while hasattr(rob, "env"):
            rob = rob.env
        return rob

    def step(self, action: Any) -> tuple[Any, Any, Any, dict[str, Any]]:
        env_return = self.env.step(action)
        if self.is_libero_mem and self._track_subgoals:
            obs, reward, _done, info = env_return
            progress = self._update_subgoal_progress(self.env)
            return (
                obs,
                reward,
                progress["strict_success"],
                {**info, **progress},
            )
        return env_return

    def reset(self, **kwargs: Any) -> Any:
        self._track_subgoals = False
        # After the first seeded hard_reset builds static fixtures for this
        # (task, seed), subsequent resets with the same seed are bit-exact with
        # hard_reset=False and avoid rebuilding the MuJoCo XML and GL context.
        rob = self._unwrap_robosuite(self.env)
        need_hard_reset = False
        if hasattr(rob, "hard_reset"):
            need_hard_reset = (
                self._last_seed is None or self._last_seed != self._last_hard_seed
            )
            rob.hard_reset = need_hard_reset
        res = self.env.reset(**kwargs)
        if need_hard_reset:
            self._last_hard_seed = self._last_seed
            self._saved_camera_sensors.clear()
        return res

    def seed(self, seed: int) -> Any:
        self._last_seed = seed
        return self.env.seed(seed)

    def set_init_state(self, state: Any) -> Any:
        return self.env.set_init_state(state)

    def get_sim_state(self) -> Any:
        return self.env.get_sim_state()

    def _create_simulator(self, params: dict[str, Any]) -> gym.Env:
        OffScreenRenderEnv = import_libero_module("envs").OffScreenRenderEnv
        init_params = dict(params)
        seed = init_params.pop("seed")
        env = OffScreenRenderEnv(**init_params)
        env.seed(seed)
        return env

    def _close_simulator(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None
            self._saved_camera_sensors.clear()

    def reconfigure(self, params: dict[str, Any]) -> None:
        self._close_simulator()
        self.env = self._create_simulator(params)
        self._track_subgoals = False
        self._last_seed = params["seed"]
        self._last_hard_seed = None

    def reset_memory_progress(self) -> None:
        core = self.env.env
        core.reset_subgoal_progress()
        # LIBERO-Mem 0eee0def workaround: reset leaves the overshoot latch set.
        core._overshot = False
        self._track_subgoals = True

    def object_state(self) -> dict[str, Any]:
        return object_state(self.env)

    def get_camera_meta(
        self,
        camera_name: str = "agentview",
        height: int = 256,
        width: int = 256,
    ) -> dict[str, Any]:
        from robosuite.utils import camera_utils

        sim = self._unwrap_robosuite(self.env).sim
        h, w = int(height), int(width)
        K = camera_utils.get_camera_intrinsic_matrix(sim, camera_name, h, w)
        E = camera_utils.get_camera_extrinsic_matrix(sim, camera_name)
        extent = float(sim.model.stat.extent)
        near = float(sim.model.vis.map.znear) * extent
        far = float(sim.model.vis.map.zfar) * extent
        return {
            "camera_name": camera_name,
            "height": h,
            "width": w,
            "intrinsic_K": K.tolist(),
            "extrinsic_cam2world": E.tolist(),
            "depth_near": near,
            "depth_far": far,
        }

    def render_camera(
        self,
        camera_name: str = "agentview",
        height: int = 1024,
        width: int = 1024,
        depth: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        sim = self._unwrap_robosuite(self.env).sim
        return sim.render(
            width=int(width),
            height=int(height),
            camera_name=camera_name,
            depth=bool(depth),
        )

    def set_camera_rendering(self, enabled: bool) -> None:
        observables = getattr(self._unwrap_robosuite(self.env), "_observables", None)
        if observables is None:
            return
        # LIBERO-Plus ControlEnv.step() reads obs[0]["agentview_image"] whenever
        # self.noise != 0, so keep agentview enabled on noise-perturbed tasks.
        keep_agentview = not enabled and bool(getattr(self.env, "noise", 0))
        names = tuple(
            name
            for name in self.CAMERA_OBS_NAMES
            if not (keep_agentview and name == "agentview_image")
        )
        set_robosuite_camera_rendering(
            observables, names, enabled, self._saved_camera_sensors
        )

    def close(self) -> None:
        self._close_simulator()


class _SharedRenderWorker(_LiberoWorkerEnv):
    """Run physics in every worker and service all camera RPCs on worker zero."""

    def __init__(self, params: dict[str, Any], *, is_libero_mem: bool) -> None:
        self._capture = True
        super().__init__(
            functools.partial(self._create_simulator, params),
            is_libero_mem=is_libero_mem,
        )
        rob = self.env.env
        self._scenes = RenderScenes(
            rob.render_gpu_device_id, rob.render_collision_mesh, rob.render_visual_mesh
        )

    def _create_simulator(self, params: dict[str, Any]) -> ControlEnv:
        from libero.libero.envs.env_wrapper import ControlEnv
        from robosuite.utils.observables import Observable, sensor

        # OffScreenRenderEnv unconditionally creates a GL context during construction.
        physics = dict(
            params,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
        )
        seed = physics.pop("seed")
        env = ControlEnv(**physics)
        env.seed(seed)

        @sensor(modality="image")
        def sample(_cache: dict) -> np.ndarray:
            # Keep the sampling clock running during skipped settling and chunk steps.
            return capture_visuals(env.sim) if self._capture else np.empty(0)

        env.env.add_observable(
            Observable(
                "render_state", sensor=sample, sampling_rate=env.env.control_freq
            )
        )
        return env

    def reset(self, **kwargs: Any) -> str | None:
        super().reset(**kwargs)
        return self.env.env.model.get_xml() if self.env.env.hard_reset else None

    def set_camera_rendering(self, enabled: bool) -> None:
        self._capture = enabled

    def set_scenes(self, models: dict[int, str]) -> None:
        """Install new scene definitions before the first frame after a hard reset."""
        self._scenes.update(models)

    def render_batch(
        self, states: dict[int, np.ndarray]
    ) -> dict[int, dict[str, np.ndarray]]:
        """Render the selected slots using robosuite's image convention."""
        from robosuite import macros
        from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING

        orientation = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
        rob = self.env.env
        frames: dict[int, dict[str, np.ndarray]] = {}
        for i, state in states.items():
            frames[i] = {}
            for name, w, h, depth in zip(
                rob.camera_names,
                rob.camera_widths,
                rob.camera_heights,
                rob.camera_depths,
                strict=True,
            ):
                rgb = self._scenes.render(i, state, name, w, h, depth)
                if depth:
                    rgb, z = rgb
                    frames[i][f"{name}_depth"] = z[::orientation, :, None]
                frames[i][f"{name}_image"] = rgb[::orientation]
        return frames

    def render_camera(
        self,
        camera_name: str = "agentview",
        height: int = 1024,
        width: int = 1024,
        depth: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        # A direct camera request can precede the first reset.
        if 0 not in self._scenes:
            self.set_scenes({0: self.env.env.model.get_xml()})
        return self._scenes.render(
            0,
            capture_visuals(self.env.sim),
            camera_name,
            int(width),
            int(height),
            depth,
        )

    def close(self) -> None:
        try:
            self._scenes.close()
        finally:
            super().close()


class _InProcessLiberoWorkerEnv(_LiberoWorkerEnv):
    """Run a LIBERO simulator in the caller process with isolated context and RNG."""

    # Multiple batches (train, eval, pipeline stages) can share one process.
    _rng_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(self, params: dict[str, Any], *, is_libero_mem: bool = False) -> None:
        self._rng_state: dict[str, Any] | tuple[Any, ...] | None = None
        with self._activate(render=False):
            super().__init__(
                functools.partial(self._create_simulator, params),
                is_libero_mem=is_libero_mem,
            )

    @staticmethod
    def _release_egl_context() -> None:
        egl_mod = sys.modules.get("robosuite.renderers.context.egl_context")
        if egl_mod is not None and egl_mod.EGL_DISPLAY is not None:
            egl_mod.EGL.eglMakeCurrent(
                egl_mod.EGL_DISPLAY,
                egl_mod.EGL.EGL_NO_SURFACE,
                egl_mod.EGL.EGL_NO_SURFACE,
                egl_mod.EGL.EGL_NO_CONTEXT,
            )

    @contextmanager
    def _activate(self, *, render: bool = True) -> Iterator[None]:
        # LIBERO/robosuite seeds and draws from NumPy's global generator, and
        # binds each simulator's offscreen context on creation or hard reset.
        with self._rng_lock:
            parent_state = np.random.get_state()
            if self._rng_state is not None:
                np.random.set_state(self._rng_state)
            try:
                if render and self.env is not None:
                    sim = self._unwrap_robosuite(self.env).sim
                    sim._render_context_offscreen.gl_ctx.make_current()
                yield
            finally:
                # Unbind the EGL context before releasing the lock so another
                # thread (e.g. concurrent stage resets) does not hit EGL_BAD_ACCESS.
                self._release_egl_context()
                self._rng_state = np.random.get_state()
                np.random.set_state(parent_state)

    def seed(self, seed: int) -> Any:
        with self._activate(render=False):
            return super().seed(seed)

    def reset(self, **kwargs: Any) -> Any:
        with self._activate():
            return super().reset(**kwargs)

    def set_init_state(self, state: Any) -> Any:
        with self._activate():
            return super().set_init_state(state)

    def step(self, action: Any) -> tuple[Any, Any, Any, dict[str, Any]]:
        with self._activate():
            return super().step(action)

    def reconfigure(self, params: dict[str, Any]) -> None:
        with self._activate():
            super().reconfigure(params)

    def render_camera(
        self,
        camera_name: str = "agentview",
        height: int = 1024,
        width: int = 1024,
        depth: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        with self._activate():
            return super().render_camera(camera_name, height, width, depth)

    def close(self) -> None:
        with self._activate():
            super().close()


def _read_bddl_language_and_goal(
    bddl_path: str,
) -> tuple[str | None, str | None]:
    """Parse (:language ...) and a compact (:goal ...) summary from a BDDL file."""
    try:
        with open(bddl_path, encoding="utf-8") as f:
            bddl_text = f.read()
    except OSError:
        return None, None
    lang_m = re.search(r"\(:language\s+([^)]+)\)", bddl_text)
    language = lang_m.group(1).strip() if lang_m else None
    goal_m = re.search(r"\(:goal\s*\n?\s*\(And\s*\(([^)]+)\)\)", bddl_text)
    if goal_m is None:
        goal_m = re.search(r"\(:goal[\s\S]*?\(And\s*\(([^)]+)\)\)", bddl_text)
    goal = goal_m.group(1).strip() if goal_m else None
    return language, goal


def _init_libero() -> None:
    """Load the selected simulator and configure its asset paths."""
    libero_type = get_libero_type()

    if libero_type in ["pro", "plus"]:
        sys.path[:] = [p for p in sys.path if "opt/libero" not in p]
        package_name = f"libero{libero_type}"
        module_path = f"{package_name}.{package_name}"
        try:
            real_libero_pkg = importlib.import_module(package_name)
            real_libero_core = importlib.import_module(module_path)

            try:
                real_libero_benchmark = importlib.import_module(
                    f"{module_path}.benchmark"
                )
            except ImportError:
                real_libero_benchmark = importlib.import_module(
                    f"{package_name}.benchmark"
                )

            try:
                real_libero_envs = importlib.import_module(f"{module_path}.envs")
            except ImportError:
                real_libero_envs = importlib.import_module(f"{package_name}.envs")

            sys.modules["libero"] = real_libero_pkg
            sys.modules["libero.libero"] = real_libero_core
            sys.modules["libero.libero.benchmark"] = real_libero_benchmark
            sys.modules["libero.libero.envs"] = real_libero_envs
        except ImportError as e:
            logger.error("Failed to import %s: %s", module_path, e)

    if libero_type == "pro":
        import liberopro.liberopro as _libero_core
    elif libero_type == "plus":
        import liberoplus.liberoplus as _libero_core
    else:
        import libero.libero as _libero_core

    # Must run before any benchmark lookup: get_task_init_states() reads the cached
    # config, so repointing it later (e.g. when resolving bddl_files) is too late.
    _repoint_libero_config(_libero_core)


class LiberoEnv(gym.Env):
    """Batched LIBERO simulation with task scheduling and episode-local history."""

    def __init__(
        self,
        cfg: DictConfig,
        num_envs: int,
        seed_offset: int,
        total_num_processes: int,
        worker_info: WorkerInfo,
    ) -> None:
        _init_libero()
        self.seed_offset = seed_offset
        self.cfg = cfg
        self.is_libero_mem = cfg.task_suite_name.lower() == "libero_mem"
        self.total_num_processes = total_num_processes
        self.worker_info = worker_info

        if seed_offset == 0:
            self._log_evaluation_mode()
        self.seed = self.cfg.seed + seed_offset
        self._is_start = True
        self.num_envs = num_envs
        self.group_size = self.cfg.group_size
        self.art_cluster_states = cfg.get("art_grouping", "index") == "cluster"
        self.num_group = self.num_envs // self.group_size
        self.use_fixed_reset_state_ids = cfg.use_fixed_reset_state_ids
        self.specific_reset_id = cfg.get("specific_reset_id", None)
        self.task_id_filter = cfg.get("task_id_filter", None)
        if self.task_id_filter is not None:
            self.task_id_filter = list(self.task_id_filter)

        self.ignore_terminations = cfg.ignore_terminations
        self.auto_reset = cfg.auto_reset
        self.is_eval = cfg.get("is_eval", False)

        self._generator = np.random.default_rng(seed=self.seed)
        self._generator_ordered = np.random.default_rng(seed=0)
        self.start_idx = 0

        self.task_suite: Benchmark = get_benchmark_overridden(cfg.task_suite_name)()

        self._compute_total_num_group_envs()
        self.reset_state_ids_all = self.get_reset_state_ids_all()
        if self.is_eval:
            pool = self.reset_state_ids_all[self.seed_offset]
            self._eval_reset_pool = pool[pool >= 0].copy()
        else:
            self._eval_reset_pool = np.array([], dtype=np.int64)
        self.task_ids: np.ndarray | None = None
        self.update_reset_state_ids()
        self._init_task_and_trial_ids()
        self.skip_intermediate_renders = resolve_skip_intermediate_renders(cfg)
        self._init_history()

        self._init_env()

        self.prev_step_reward = np.zeros(self.num_envs)
        self.use_rel_reward = cfg.use_rel_reward
        self.use_step_penalty = getattr(cfg, "use_step_penalty", False)

        self._init_metrics()
        self._elapsed_steps = np.zeros(self.num_envs, dtype=np.int32)

        self.video_cfg = cfg.video_cfg
        self.current_raw_obs = None

    def _init_history(self) -> None:
        self.short_memory = self.cfg.get("short_memory")
        parsed = parse_short_memory_config(self.short_memory)
        if parsed is not None:
            self.history_length, self.history_stride, self.history_fps = parsed
            capacity = short_memory_window_capacity(
                self.history_length, self.history_stride
            )
            self._observation_history = [
                deque(maxlen=capacity) for _ in range(self.num_envs)
            ]

    def _log_evaluation_mode(self) -> None:
        """Log the LIBERO evaluation mode banner (rank 0 env worker only)."""
        libero_type = get_libero_type()
        if libero_type == "pro":
            perturbation = os.environ.get("LIBERO_PERTURBATION", "all")
            logger.info(f"Evaluation Mode: LIBERO-PRO | Perturbation: {perturbation}")
        elif libero_type == "plus":
            suffix = os.environ.get("LIBERO_SUFFIX", "all")
            logger.info(f"Evaluation Mode: LIBERO-PLUS | Suffix: {suffix}")
        elif self.is_libero_mem:
            logger.info("Evaluation Mode: LIBERO-Mem | Ordered full-task success")
        else:
            logger.info("Evaluation Mode: Standard LIBERO")

    def _init_env(self) -> None:
        use_subproc = self.cfg.get("use_subproc_vector_env", True)
        if not isinstance(use_subproc, bool):
            raise TypeError(
                f"Expected use_subproc_vector_env to be a bool, got {use_subproc!r}."
            )
        self._shared_rendering = self.cfg.get("shared_rendering", False)
        if not isinstance(self._shared_rendering, bool):
            raise TypeError(
                f"Expected a bool for shared_rendering, got {self._shared_rendering!r}."
            )
        if self._shared_rendering:
            if not use_subproc:
                raise ValueError(
                    "shared_rendering requires use_subproc_vector_env=true, got false."
                )
            variant = os.environ.get(
                "LIBERO_TYPE", self.cfg.get("libero_variant", "standard")
            ).lower()
            if self.is_libero_mem:
                variant = "libero_mem"
            if variant != "standard":
                raise ValueError(
                    f"shared_rendering requires standard LIBERO, got {variant!r}."
                )
            renderer = self.cfg.init_params.get("renderer", "mujoco")
            if renderer != "mujoco":
                raise ValueError(
                    "shared_rendering requires init_params.renderer='mujoco', "
                    f"got {renderer!r}."
                )
            segmentation = self.cfg.init_params.get("camera_segmentations")
            if segmentation is not None:
                raise ValueError(
                    "shared_rendering supports RGB and depth cameras, "
                    f"got camera_segmentations={segmentation!r}."
                )
        process = ProcessConfig.from_cfg(self.cfg)
        worker_offset, total_local_workers = ProcessConfig.local_worker_layout(
            self.num_envs if use_subproc else 1,
            seed_offset=self.seed_offset,
            total_num_processes=self.total_num_processes,
            worker_info=self.worker_info,
        )
        if use_subproc and not self._shared_rendering:
            workers: list[Callable[[], _LiberoWorkerEnv]] = [
                functools.partial(
                    _LiberoWorkerEnv, fn, is_libero_mem=self.is_libero_mem
                )
                for fn in self.get_env_fns()
            ]
        else:
            worker_cls = (
                _SharedRenderWorker
                if self._shared_rendering
                else _InProcessLiberoWorkerEnv
            )
            workers = [
                functools.partial(worker_cls, params, is_libero_mem=self.is_libero_mem)
                for params in self.get_env_fn_params()
            ]
        self.env = BatchVectorEnv(
            workers,
            in_process=not use_subproc,
            process=process,
            worker_offset=worker_offset,
            total_local_workers=total_local_workers,
            render_api="opengl",
        )

    def get_env_fns(self) -> list[Callable[[], gym.Env]]:
        """Return simulator constructors for the current task assignments."""
        env_fn_params = self.get_env_fn_params()
        env_fns = []

        current_type_val = get_libero_type()

        for env_fn_param in env_fn_params:

            def env_fn(
                param: dict[str, Any] = env_fn_param,
                _type_val: str = current_type_val,
            ) -> gym.Env:
                os.environ["LIBERO_TYPE"] = _type_val
                seed = param.pop("seed")

                if _type_val in ["pro", "plus"]:
                    sys.path[:] = [p for p in sys.path if "opt/libero" not in p]

                    pkg_name = f"libero{_type_val}"
                    core_name = f"{pkg_name}.{pkg_name}"

                    try:
                        real_pkg = importlib.import_module(pkg_name)
                        real_core = importlib.import_module(core_name)
                        real_bench = importlib.import_module(f"{core_name}.benchmark")
                        real_envs = importlib.import_module(f"{core_name}.envs")

                        sys.modules["libero"] = real_pkg
                        sys.modules["libero.libero"] = real_core
                        sys.modules["libero.libero.benchmark"] = real_bench
                        sys.modules["libero.libero.envs"] = real_envs

                        loaded_path = os.path.dirname(real_core.__file__)
                        os.environ["LIBERO_ASSET_ROOT"] = os.path.join(
                            loaded_path, "assets"
                        )
                        os.environ["LIBERO_BDDL_PATH"] = os.path.join(
                            loaded_path, "bddl_files"
                        )
                        os.environ["LIBERO_INIT_STATES_PATH"] = os.path.join(
                            loaded_path, "init_files"
                        )

                        WorkerEnv = real_envs.OffScreenRenderEnv

                    except ImportError as e:
                        logger.error(
                            "Failed to import LIBERO worker environment: %s", e
                        )
                        raise
                else:
                    from libero.libero.envs import OffScreenRenderEnv as WorkerEnv

                env = WorkerEnv(**param)
                env.seed(seed)
                return env

            env_fns.append(env_fn)
        return env_fns

    def get_env_fn_params(
        self, env_idx: list[int] | np.ndarray | None = None
    ) -> list[dict[str, Any]]:
        """Build simulator arguments and update prompts for selected environments."""
        env_fn_params = []
        base_env_args = OmegaConf.to_container(self.cfg.init_params, resolve=True)

        variant = os.environ.get(
            "LIBERO_TYPE",
            self.cfg.get("libero_variant", "standard"),
        )
        raw_suffix = os.environ.get(
            "LIBERO_SUFFIX",
            os.environ.get(
                "LIBERO_PERTURBATION",
                self.cfg.get("perturbation_suffix", None)
                if hasattr(self.cfg, "get")
                else None,
            ),
        )
        if variant == "pro":
            import liberopro.liberopro as l_pro

            _repoint_libero_config(l_pro)
            bddl_root = l_pro.get_libero_path("bddl_files")
        elif variant == "plus":
            import liberoplus.liberoplus as l_plus

            _repoint_libero_config(l_plus)
            bddl_root = l_plus.get_libero_path("bddl_files")
        else:
            import libero.libero as l_base

            _repoint_libero_config(l_base)
            bddl_root = l_base.get_libero_path("bddl_files")

        suite_name = self.cfg.task_suite_name.lower()
        suite_keyword = suite_name.replace("libero_", "").strip()

        task_descriptions = []
        pert_init_folders = []
        if env_idx is None:
            env_idx = np.arange(self.num_envs)

        for env_id in range(self.num_envs):
            if env_id not in env_idx:
                task_descriptions.append(
                    self.task_descriptions[env_id]
                    if hasattr(self, "task_descriptions")
                    else ""
                )
                pert_init_folders.append(
                    self._pert_init_folders[env_id]
                    if hasattr(self, "_pert_init_folders")
                    else ""
                )
                continue

            task = self.task_suite.get_task(self.task_ids[env_id])
            folder_name = task.problem_folder
            file_name = task.bddl_file
            original_path = os.path.join(bddl_root, folder_name, file_name)

            final_path = original_path

            if variant == "pro":
                pro_suffix = raw_suffix.replace(".bddl", "") if raw_suffix else None

                valid_perts = ["_lan", "_object", "_swap", "_task"]
                if pro_suffix == "all":
                    filter_perts = valid_perts
                elif pro_suffix is not None:
                    # Map bare name (e.g. "task") to directory suffix (e.g. "_task")
                    normalized = (
                        f"_{pro_suffix}"
                        if not pro_suffix.startswith("_")
                        else pro_suffix
                    )
                    filter_perts = [normalized] if normalized in valid_perts else []
                else:
                    filter_perts = []

                if filter_perts:
                    all_sub_dirs = [
                        d
                        for d in os.listdir(bddl_root)
                        if os.path.isdir(os.path.join(bddl_root, d))
                        and suite_keyword in d
                        and any(d.endswith(pert) for pert in filter_perts)
                    ]

                    core_task_name = file_name.replace(".bddl", "")
                    all_candidates = []

                    for sub_dir in all_sub_dirs:
                        target_dir_path = os.path.join(bddl_root, sub_dir)
                        matches = [
                            os.path.join(target_dir_path, f)
                            for f in os.listdir(target_dir_path)
                            if core_task_name in f and f.endswith(".bddl")
                        ]
                        all_candidates.extend(matches)

                    if all_candidates:
                        all_candidates.sort()
                        if self.is_eval:
                            idx_offset = (
                                list(env_idx).index(env_id) if env_id in env_idx else 0
                            )
                            final_path = all_candidates[
                                (self.seed + idx_offset) % len(all_candidates)
                            ]
                        else:
                            final_path = self._generator.choice(all_candidates)

            elif variant == "plus":
                plus_suffix = raw_suffix.replace(".bddl", "") if raw_suffix else None

                valid_perts = [
                    "_light",
                    "_language",
                    "_table",
                    "_add",
                    "_tb",
                    "_sample",
                    "_level",
                ]
                if plus_suffix == "all":
                    filter_perts = valid_perts
                elif plus_suffix is not None:
                    normalized = (
                        f"_{plus_suffix}"
                        if not plus_suffix.startswith("_")
                        else plus_suffix
                    )
                    filter_perts = [normalized] if normalized in valid_perts else []
                else:
                    filter_perts = []

                if filter_perts:
                    clean_name = file_name.replace(".bddl", "")
                    for marker in valid_perts:
                        if marker in clean_name:
                            clean_name = clean_name.split(marker)[0]
                            break

                    suite_pattern = folder_name.replace("_", "").lower()
                    all_dirs = [
                        d
                        for d in os.listdir(bddl_root)
                        if os.path.isdir(os.path.join(bddl_root, d))
                    ]
                    search_dirs = [
                        os.path.join(bddl_root, d)
                        for d in all_dirs
                        if suite_pattern in d.lower().replace("_", "")
                    ]

                    if not search_dirs:
                        search_dirs = [os.path.join(bddl_root, folder_name)]

                    all_candidates = []
                    for target_dir in search_dirs:
                        matches = [
                            f
                            for f in glob.glob(os.path.join(target_dir, "*.bddl"))
                            if clean_name in os.path.basename(f)
                            and any(
                                pert in os.path.basename(f) for pert in filter_perts
                            )
                        ]
                        all_candidates.extend(matches)

                    if all_candidates:
                        all_candidates.sort()
                        if self.is_eval:
                            idx_offset = (
                                list(env_idx).index(env_id) if env_id in env_idx else 0
                            )
                            final_path = all_candidates[
                                (self.seed + idx_offset) % len(all_candidates)
                            ]
                        else:
                            final_path = self._generator.choice(all_candidates)

            env_fn_params.append(
                {
                    **base_env_args,
                    "bddl_file_name": final_path,
                    "seed": self.seed,
                }
            )
            # Keep the perturbation folder for LIBERO-PRO reset states.
            # LIBERO-Mem uses the BDDL prompt without filename task indices.
            pert_folder = os.path.basename(os.path.dirname(os.path.abspath(final_path)))
            pert_init_folders.append(pert_folder)
            if variant == "pro":
                bddl_lang, bddl_goal = _read_bddl_language_and_goal(final_path)
                desc = bddl_lang if bddl_lang else task.language
                task_descriptions.append(desc)
                if self.is_eval:
                    logger.info(
                        "[LIBERO-PRO lang] env=%s pert_folder=%s "
                        "prompt=%r suite_orig=%r bddl_lang=%r goal=%r bddl=%s",
                        env_id,
                        pert_folder,
                        desc,
                        task.language,
                        bddl_lang,
                        bddl_goal,
                        final_path,
                    )
            elif self.is_libero_mem:
                bddl_lang, _ = _read_bddl_language_and_goal(final_path)
                task_descriptions.append(bddl_lang)
            else:
                task_descriptions.append(task.language)

        self.task_descriptions = task_descriptions
        self._pert_init_folders = pert_init_folders
        return env_fn_params

    def _compute_total_num_group_envs(self) -> None:
        self.total_num_group_envs = 0
        self.trial_id_bins = []
        for task_id in range(self.task_suite.get_num_tasks()):
            task_num_trials = len(self.task_suite.get_task_init_states(task_id))
            self.trial_id_bins.append(task_num_trials)
            self.total_num_group_envs += task_num_trials
        self.cumsum_trial_id_bins = np.cumsum(self.trial_id_bins)

        if self.task_id_filter is not None:
            num_tasks = len(self.trial_id_bins)
            validated_tids = []
            for tid in self.task_id_filter:
                if not isinstance(tid, (int, np.integer)):
                    raise ValueError(
                        f"task_id_filter must contain ints, got "
                        f"{type(tid).__name__}: {tid}"
                    )
                tid_int = int(tid)
                if tid_int < 0 or tid_int >= num_tasks:
                    raise ValueError(
                        f"task_id {tid_int} in task_id_filter is out of range "
                        f"[0, {num_tasks - 1}]"
                    )
                validated_tids.append(tid_int)
            validated_tids = sorted(set(validated_tids))

            self._valid_reset_state_ids = []
            for tid in validated_tids:
                start = self.cumsum_trial_id_bins[tid - 1] if tid > 0 else 0
                end = self.cumsum_trial_id_bins[tid]
                self._valid_reset_state_ids.extend(range(start, end))
            self._valid_reset_state_ids = np.array(self._valid_reset_state_ids)
        else:
            self._valid_reset_state_ids = None

    def _match_task_affinity_groups(self, reset_state_ids: np.ndarray) -> np.ndarray:
        """Permute sampled groups onto slots already holding the same task_id.

        Preserves the exact multiset of sampled reset states, the RNG draw
        sequence, and contiguous ``group_size`` blocks while avoiding scene
        rebuilds for slots whose task does not change across epochs.
        """
        if (
            self.is_eval
            or self.task_ids is None
            or len(self.task_ids) != self.num_envs
            or len(reset_state_ids) != self.num_group
        ):
            return reset_state_ids

        new_tasks, _ = self._get_task_and_trial_ids_from_reset_state_ids(
            reset_state_ids
        )
        by_task: dict[int, deque[int]] = {}
        for rsid, tid in zip(reset_state_ids, new_tasks):
            by_task.setdefault(int(tid), deque()).append(int(rsid))

        matched = np.empty(self.num_group, dtype=reset_state_ids.dtype)
        unmatched_groups: list[int] = []
        for group_idx in range(self.num_group):
            cur_tid = int(self.task_ids[group_idx * self.group_size])
            bucket = by_task.get(cur_tid)
            if bucket:
                matched[group_idx] = bucket.popleft()
            else:
                unmatched_groups.append(group_idx)

        leftovers = [rsid for bucket in by_task.values() for rsid in bucket]
        for group_idx, rsid in zip(unmatched_groups, leftovers):
            matched[group_idx] = rsid
        return matched

    def update_reset_state_ids(self) -> None:
        """Assign one reset state per group, shared by its environments."""
        if self.is_eval or self.cfg.use_ordered_reset_state_ids:
            reset_state_ids = self._get_ordered_reset_state_ids(self.num_group)
        else:
            reset_state_ids = self._get_random_reset_state_ids(self.num_group)
        if not self.is_eval and not self.cfg.use_ordered_reset_state_ids:
            reset_state_ids = self._match_task_affinity_groups(reset_state_ids)
        self.reset_state_ids = reset_state_ids.repeat(self.group_size)

    def _init_task_and_trial_ids(self) -> None:
        self.task_ids, self.trial_ids = (
            self._get_task_and_trial_ids_from_reset_state_ids(self.reset_state_ids)
        )

    def _get_random_reset_state_ids(self, num_reset_states: int) -> np.ndarray:
        if self.specific_reset_id is not None:
            reset_state_ids = self.specific_reset_id * np.ones(
                (num_reset_states,), dtype=int
            )
        elif self._valid_reset_state_ids is not None:
            indices = self._generator.integers(
                low=0, high=len(self._valid_reset_state_ids), size=(num_reset_states,)
            )
            reset_state_ids = self._valid_reset_state_ids[indices]
        else:
            reset_state_ids = self._generator.integers(
                low=0, high=self.total_num_group_envs, size=(num_reset_states,)
            )
        return reset_state_ids

    def get_reset_state_ids_all(self) -> np.ndarray:
        """Distribute reset states across environment processes."""
        if self.is_eval:
            if self._valid_reset_state_ids is not None:
                reset_state_ids = self._valid_reset_state_ids.copy()
            else:
                reset_state_ids = build_interleaved_eval_reset_state_ids(
                    self.trial_id_bins, self.cumsum_trial_id_bins
                )
            return distribute_reset_state_ids_round_robin(
                reset_state_ids, self.total_num_processes
            )

        if self._valid_reset_state_ids is not None:
            reset_state_ids = self._valid_reset_state_ids.copy()
        else:
            reset_state_ids = np.arange(self.total_num_group_envs)

        self._generator_ordered.shuffle(reset_state_ids)

        # Ensure we have enough IDs for all processes by tiling if needed
        if len(reset_state_ids) < self.total_num_processes:
            repeats = (self.total_num_processes // len(reset_state_ids)) + 1
            reset_state_ids = np.tile(reset_state_ids, repeats)

        valid_size = len(reset_state_ids) - (
            len(reset_state_ids) % self.total_num_processes
        )
        reset_state_ids = reset_state_ids[:valid_size]
        reset_state_ids = reset_state_ids.reshape(self.total_num_processes, -1)
        return reset_state_ids

    def _get_ordered_reset_state_ids(self, num_reset_states: int) -> np.ndarray:
        if self.specific_reset_id is not None:
            return self.specific_reset_id * np.ones((num_reset_states,), dtype=int)

        if self.is_eval:
            pool = self._eval_reset_pool
            if self.start_idx >= len(pool):
                return np.full((num_reset_states,), -1, dtype=np.int64)
            end = min(self.start_idx + num_reset_states, len(pool))
            n_valid = end - self.start_idx
            result = np.full((num_reset_states,), -1, dtype=np.int64)
            if n_valid > 0:
                result[:n_valid] = pool[self.start_idx : end]
            self.start_idx = end
            return result

        if self.start_idx + num_reset_states > len(self.reset_state_ids_all[0]):
            self.reset_state_ids_all = self.get_reset_state_ids_all()
            self.start_idx = 0
        reset_state_ids = self.reset_state_ids_all[self.seed_offset][
            self.start_idx : self.start_idx + num_reset_states
        ]
        self.start_idx = self.start_idx + num_reset_states
        return reset_state_ids

    def _get_task_and_trial_ids_from_reset_state_ids(
        self, reset_state_ids: list[int] | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        task_ids = []
        trial_ids = []
        # get task id and trial id from reset state ids
        for reset_state_id in reset_state_ids:
            start_pivot = 0
            for task_id, end_pivot in enumerate(self.cumsum_trial_id_bins):
                if reset_state_id < end_pivot and reset_state_id >= start_pivot:
                    task_ids.append(task_id)
                    trial_ids.append(reset_state_id - start_pivot)
                    break
                start_pivot = end_pivot

        return np.array(task_ids), np.array(trial_ids)

    def _get_reset_states(
        self, env_idx: list[int] | np.ndarray | None
    ) -> list[np.ndarray | torch.Tensor]:
        if env_idx is None:
            env_idx = np.arange(self.num_envs)

        variant = os.environ.get(
            "LIBERO_TYPE",
            self.cfg.get("libero_variant", "standard"),
        )
        # LIBERO-PRO: load pruned_init from the selected perturbation folder
        # (e.g. libero_object_task/), not the original suite folder.
        if variant == "pro" and getattr(self, "_pert_init_folders", None):
            import liberopro.liberopro as l_pro

            init_root = l_pro.get_libero_path("init_states")
            init_state = []
            for env_id in env_idx:
                task = self.task_suite.get_task(self.task_ids[env_id])
                folder = self._pert_init_folders[env_id] or task.problem_folder
                pert_init_path = os.path.join(init_root, folder, task.init_states_file)
                states = None
                init_path = None
                used_folder = folder
                if os.path.exists(pert_init_path):
                    loaded = torch.load(pert_init_path, weights_only=False)
                    n = len(loaded) if hasattr(loaded, "__len__") else 0
                    if n == 0:
                        if self.is_eval:
                            logger.warning(
                                "[LIBERO-PRO init] empty pruned_init, skip: %s",
                                pert_init_path,
                            )
                    else:
                        states = loaded
                        init_path = pert_init_path
                if states is None:
                    msg = (
                        "[LIBERO-PRO init] perturbation init missing or empty; "
                        "suite fallback is invalid for eval "
                        f"env={env_id} wanted_folder={folder} "
                        f"file={task.init_states_file} path={pert_init_path}"
                    )
                    if self.is_eval:
                        logger.error(msg)
                        raise RuntimeError(msg)
                    states = self.task_suite.get_task_init_states(self.task_ids[env_id])
                    init_path = f"<suite:{task.problem_folder}/{task.init_states_file}>"
                    used_folder = task.problem_folder
                    logger.warning(
                        "%s; falling back to suite init for training: %s n=%s",
                        msg,
                        init_path,
                        len(states),
                    )
                trial = int(self.trial_ids[env_id])
                if trial >= len(states):
                    trial = trial % len(states)
                init_state.append(states[trial])
                if self.is_eval and env_id == env_idx[0]:
                    logger.info(
                        "[LIBERO-PRO init] env=%s folder=%s trial=%s path=%s n=%s",
                        env_id,
                        used_folder,
                        trial,
                        init_path,
                        len(states),
                    )
            return init_state

        init_state = [
            self.task_suite.get_task_init_states(self.task_ids[env_id])[
                self.trial_ids[env_id]
            ]
            for env_id in env_idx
        ]
        return init_state

    @property
    def elapsed_steps(self) -> np.ndarray:
        return self._elapsed_steps

    @property
    def info_logging_keys(self) -> list[str]:
        return []

    @property
    def is_start(self) -> bool:
        return self._is_start

    @is_start.setter
    def is_start(self, value: bool) -> None:
        self._is_start = value

    def _init_metrics(self) -> None:
        self.success_once = np.zeros(self.num_envs, dtype=bool)
        self.fail_once = np.zeros(self.num_envs, dtype=bool)
        self.returns = np.zeros(self.num_envs)
        self.success_episode_len = np.zeros(self.num_envs, dtype=np.int32)
        self._task_success_stats: dict[int, dict[str, int]] = {}
        self._eval_seen_trials: set[tuple[int, int]] = set()

    def _reset_metrics(self, env_idx: list[int] | np.ndarray | None = None) -> None:
        if env_idx is not None:
            mask = np.zeros(self.num_envs, dtype=bool)
            mask[env_idx] = True
            self.prev_step_reward[mask] = 0.0
            self.success_once[mask] = False
            self.fail_once[mask] = False
            self.returns[mask] = 0
            self.success_episode_len[mask] = 0
            self._elapsed_steps[env_idx] = 0
        else:
            self.prev_step_reward[:] = 0
            self.success_once[:] = False
            self.fail_once[:] = False
            self.returns[:] = 0.0
            self.success_episode_len[:] = 0
            self._elapsed_steps[:] = 0

    def _record_metrics(
        self,
        step_reward: np.ndarray,
        terminations: np.ndarray,
        infos: dict[str, Any],
    ) -> dict[str, Any]:
        episode_info = {}
        # Only accumulate returns while not yet succeeded
        self.returns += step_reward * (~self.success_once)
        # Record episode_len at first success
        new_success_mask = terminations & ~self.success_once
        if new_success_mask.any():
            self.success_episode_len[new_success_mask] = self.elapsed_steps[
                new_success_mask
            ]

        self.success_once = self.success_once | terminations
        episode_info["success_once"] = self.success_once.copy()
        episode_info["return"] = self.returns.copy()
        episode_info["episode_len"] = self.elapsed_steps.copy()

        # Use success episode_len for reward if already succeeded, else current elapsed
        episode_len_for_reward = np.where(
            self.success_once, self.success_episode_len, self.elapsed_steps
        )
        episode_info["reward"] = episode_info["return"] / np.maximum(
            episode_len_for_reward, 1
        )
        infos["episode"] = to_tensor(episode_info)
        return infos

    def _wrap_obs(self, obs_list: list[dict[str, np.ndarray]]) -> dict[str, Any]:
        if self._shared_rendering:
            # A partial reset retains the images of slots that did not reset.
            states = {
                i: obs["render_state"]
                for i, obs in enumerate(obs_list)
                if "render_state" in obs
            }
            for i, frames in self.env[0].render_batch(states).items():
                del obs_list[i]["render_state"]
                obs_list[i].update(frames)

        def camera_batch(name: str) -> torch.Tensor:
            # LIBERO-Mem only reverses whole rows, which NumPy can copy directly.
            if self.is_libero_mem:
                return to_tensor([obs[name][::-1] for obs in obs_list])
            # Stack before reversing columns to avoid a pixel-by-pixel NumPy copy.
            return to_tensor([obs[name] for obs in obs_list]).flip((1, 2))

        proprio = [
            np.concatenate(
                [
                    obs["robot0_eef_pos"],
                    quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                ]
            )
            for obs in obs_list
        ]
        return {
            "main_images": camera_batch("agentview_image"),
            "wrist_images": camera_batch("robot0_eye_in_hand_image"),
            "states": to_tensor(proprio),
            "task_descriptions": self.task_descriptions,
        }

    def _append_history(self, obs: dict[str, Any], env_idx: Iterable[int]) -> None:
        for index in env_idx:
            self._observation_history[index].append(
                (
                    obs["main_images"][index].clone(),
                    obs["wrist_images"][index].clone(),
                    int(self.elapsed_steps[index]),
                )
            )

    def _get_history_obs(self) -> dict[str, torch.Tensor]:
        """Sample oldest to current frames, with masked left padding."""
        main_image, wrist_image, _ = self._observation_history[0][-1]
        batch_shape = (self.num_envs, self.history_length)
        history = {
            "main_images": main_image.new_empty((*batch_shape, *main_image.shape)),
            "wrist_images": wrist_image.new_empty((*batch_shape, *wrist_image.shape)),
            "frame_mask": torch.zeros(batch_shape, dtype=torch.bool),
            "time_offsets": torch.zeros(batch_shape, dtype=torch.float32),
        }
        for env_index, frames in enumerate(self._observation_history):
            selected, missing, frame_mask, time_offsets = sample_short_memory_frames(
                frames,
                self.history_length,
                self.history_stride,
                self.history_fps,
                step_fn=lambda frame: frame[2],
            )
            for key, image_index in (
                ("main_images", 0),
                ("wrist_images", 1),
            ):
                images = history[key][env_index]
                images[:missing].zero_()
                torch.stack(
                    [frame[image_index] for frame in selected],
                    out=images[missing:],
                )
            history["frame_mask"][env_index] = torch.from_numpy(frame_mask)
            history["time_offsets"][env_index] = torch.from_numpy(time_offsets)
        return history

    def _reconfigure(
        self,
        reset_state_ids: list[int] | np.ndarray,
        env_idx: list[int] | np.ndarray,
        *,
        disable_render: bool = False,
    ) -> None:
        reconfig_env_idx = []
        task_ids, trial_ids = self._get_task_and_trial_ids_from_reset_state_ids(
            reset_state_ids
        )
        variant = os.environ.get(
            "LIBERO_TYPE",
            self.cfg.get("libero_variant", "standard"),
        )
        for j, env_id in enumerate(env_idx):
            task_changed = self.task_ids[env_id] != task_ids[j]
            self.task_ids[env_id] = task_ids[j]
            self.trial_ids[env_id] = trial_ids[j]
            # LIBERO-PRO / LIBERO-Plus resample perturbation BDDL files on every
            # training reset; standard LIBERO keeps the same BDDL for a task.
            if task_changed or (not self.is_eval and variant in ("pro", "plus")):
                reconfig_env_idx.append(env_id)
        if reconfig_env_idx:
            env_fn_params = self.get_env_fn_params(reconfig_env_idx)
            self.env.on(reconfig_env_idx).reconfigure(per_env(env_fn_params))
        base_seed = self.seed * len(env_idx)
        if self.cfg.get("art_grouped_reset", False) and not self.is_eval:
            # Saved MuJoCo states omit static fixture poses sampled by reset.
            # Match simulator seeds within each ART group, not policy noise.
            reset_seeds = [
                base_seed + (env_id // self.group_size) * self.group_size
                for env_id in range(self.num_envs)
            ]
        else:
            reset_seeds = [base_seed + env_id for env_id in range(self.num_envs)]
        self.env.seed(per_env(reset_seeds))
        if disable_render:
            self.env.on(env_idx).set_camera_rendering(False)
        if self._shared_rendering:
            reset_results = self.env.on(env_idx).reset()
            models = {
                int(i): xml
                for i, xml in zip(env_idx, reset_results, strict=True)
                if xml is not None
            }
            if models:
                self.env[0].set_scenes(models)
        else:
            self.env.on(env_idx).reset()
        if disable_render:
            # A hard_reset rebuilds robosuite observables with rendering enabled.
            self.env.on(env_idx).set_camera_rendering(False)
        if variant != "plus":
            init_state = self._get_reset_states(env_idx=env_idx)
            self.env.on(env_idx).set_init_state(per_env(init_state))

    def reset(
        self,
        env_idx: list[int] | np.ndarray | None = None,
        reset_state_ids: list[int] | np.ndarray | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reset selected environments and return observations for the full batch."""
        if env_idx is None:
            env_idx = np.arange(self.num_envs)

        if self.is_start:
            if self.is_eval:
                self._task_success_stats = {}
                self._eval_seen_trials = set()
                self.start_idx = 0
                pool = self.reset_state_ids_all[self.seed_offset]
                self._eval_reset_pool = pool[pool >= 0].copy()
                self.update_reset_state_ids()
            reset_state_ids = (
                self.reset_state_ids if self.use_fixed_reset_state_ids else None
            )
            self._is_start = False

        if reset_state_ids is None:
            num_reset_states = len(env_idx)
            reset_state_ids = self._get_random_reset_state_ids(num_reset_states)

        # Preserve LIBERO's existing 15-step settling behavior unless a model
        # explicitly requests a different reset wait (FastWAM uses 30).
        # Intermediate settling frames are always discarded, so camera rendering
        # only needs to be active on the final settling step.
        num_steps_wait = int(self.cfg.get("num_steps_wait", 15))
        skip_settling_renders = num_steps_wait > 0 and self.skip_intermediate_renders
        rendering_disabled = False
        try:
            rendering_disabled = skip_settling_renders
            self._reconfigure(
                reset_state_ids, env_idx, disable_render=skip_settling_renders
            )
            for step_i in range(num_steps_wait):
                if rendering_disabled and step_i == num_steps_wait - 1:
                    self.env.on(env_idx).set_camera_rendering(True)
                    rendering_disabled = False
                zero_actions = np.zeros((len(env_idx), 7))
                if self.cfg.reset_gripper_open:
                    zero_actions[:, -1] = -1
                step_results = self.env.on(env_idx).step(per_env(zero_actions))
                raw_obs = [r[0] for r in step_results]
        finally:
            if rendering_disabled:
                restore_camera_rendering(self.env.on(env_idx))
        if self.current_raw_obs is None:
            self.current_raw_obs = [None] * self.num_envs
        for i, idx in enumerate(env_idx):
            self.current_raw_obs[idx] = raw_obs[i]

        self._reset_metrics(env_idx)
        if self.is_libero_mem:
            self.env.on(env_idx).reset_memory_progress()
        obs = self._wrap_obs(self.current_raw_obs)
        if self.short_memory is not None:
            for index in env_idx:
                self._observation_history[index].clear()
            self._append_history(obs, env_idx)
            obs["history"] = self._get_history_obs()
        if self.art_cluster_states:
            self._add_art_cluster_states(obs)
        infos = {}
        return obs, infos

    def _add_art_cluster_states(self, obs: dict) -> None:
        """Attach ART cluster coordinates and task-phase buckets at a decision."""
        states = self.env.object_state()
        remaining = self.cfg.max_episode_steps - self.elapsed_steps
        features = torch.from_numpy(
            np.stack(
                [
                    cluster_features(state, raw["robot0_gripper_qpos"], steps)
                    for state, raw, steps in zip(
                        states, self.current_raw_obs, remaining
                    )
                ]
            )
        ).float()
        buckets = torch.tensor(
            [
                task_id * len(ART_PHASES) + ART_PHASES.index(state["phase"])
                for task_id, state in zip(self.task_ids, states)
            ]
        )
        obs["policy_inputs"] = {
            "art_cluster_features": features,
            "art_cluster_bucket": buckets,
        }

    def get_camera_meta(
        self, camera_name: str = "agentview", height: int = 256, width: int = 256
    ) -> dict[str, Any]:
        """Fetch camera intrinsics/extrinsics and depth planes.

        Returns camera calibration from worker 0's robosuite sim: intrinsic
        matrix, cam-to-world transform, and depth near/far.  The agentview
        camera is fixed in the world, so this is constant per episode.
        """
        return self.env[0].get_camera_meta(
            camera_name=camera_name, height=height, width=width
        )

    def render_camera(
        self,
        camera_name: str = "agentview",
        height: int = 1024,
        width: int = 1024,
        depth: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Render an arbitrary camera at the requested resolution.

        Returns:
            The rendered RGB image, or a ``(rgb, depth)`` tuple when
            *depth* is True.
        """
        return self.env[0].render_camera(
            camera_name=camera_name,
            height=height,
            width=width,
            depth=depth,
        )

    def step(
        self,
        actions: np.ndarray | torch.Tensor | None = None,
        auto_reset: bool = True,
        _skip_obs_wrap: bool = False,
        *,
        _include_history: bool = True,
    ) -> tuple[
        dict[str, Any] | None, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]
    ]:
        """Step the environment with the given actions."""
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().cpu().numpy()

        self._elapsed_steps += 1
        step_results = self.env.call("step", per_env(actions))
        raw_obs = [r[0] for r in step_results]
        terminations = np.asarray([r[2] for r in step_results], dtype=bool)
        info_lists = [r[3] for r in step_results]
        self.current_raw_obs = raw_obs
        infos = list_of_dict_to_dict_of_list(info_lists)
        truncations = self.elapsed_steps >= self.cfg.max_episode_steps
        obs = None if _skip_obs_wrap else self._wrap_obs(raw_obs)
        if self.short_memory is not None:
            self._append_history(obs, range(self.num_envs))
            if _include_history:
                obs["history"] = self._get_history_obs()

        step_reward = self._calc_step_reward(terminations)

        infos = self._record_metrics(step_reward, terminations, infos)
        if self.is_libero_mem:
            for key in (
                "strict_success",
                "subgoals_completed",
                "subgoals_total",
                "subgoal_progress",
                "overshot",
            ):
                infos["episode"][key] = to_tensor(np.asarray(infos[key]))
            infos["episode"]["success_at_end"] = to_tensor(terminations.copy())
        if self.ignore_terminations:
            infos["episode"]["success_at_end"] = to_tensor(terminations)
            terminations[:] = False

        dones = terminations | truncations
        _auto_reset = auto_reset and self.auto_reset
        if dones.any() and _auto_reset:
            obs, infos, _ = self._handle_auto_reset(dones, obs, infos)
        return (
            obs,
            to_tensor(step_reward),
            to_tensor(terminations),
            to_tensor(truncations),
            infos,
        )

    def chunk_step(
        self, chunk_actions: np.ndarray | torch.Tensor
    ) -> tuple[
        list[dict[str, Any] | None],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        list[dict[str, Any]],
    ]:
        """Execute actions shaped [num_envs, chunk_steps, action_dim]."""
        chunk_size = chunk_actions.shape[1]
        obs_list = []
        infos_list = []

        chunk_rewards = []

        raw_chunk_terminations = []
        raw_chunk_truncations = []
        rendering_disabled = False
        try:
            for i in range(chunk_size):
                should_render = (not self.skip_intermediate_renders) or (
                    i == chunk_size - 1
                )
                if self.skip_intermediate_renders and i == 0 and chunk_size > 1:
                    self.env.set_camera_rendering(False)
                    rendering_disabled = True
                elif (
                    self.skip_intermediate_renders
                    and i == chunk_size - 1
                    and rendering_disabled
                ):
                    self.env.set_camera_rendering(True)
                    rendering_disabled = False

                actions = chunk_actions[:, i]
                extracted_obs, step_reward, terminations, truncations, infos = (
                    self.step(
                        actions,
                        auto_reset=False,
                        _skip_obs_wrap=not should_render,
                        _include_history=i == chunk_size - 1,
                    )
                )
                obs_list.append(extracted_obs)
                infos_list.append(infos)

                chunk_rewards.append(step_reward)
                raw_chunk_terminations.append(terminations)
                raw_chunk_truncations.append(truncations)
        finally:
            if rendering_disabled:
                restore_camera_rendering(self.env)

        chunk_rewards = torch.stack(chunk_rewards, dim=1)  # [num_envs, chunk_steps]
        raw_chunk_terminations = torch.stack(
            raw_chunk_terminations, dim=1
        )  # [num_envs, chunk_steps]
        raw_chunk_truncations = torch.stack(
            raw_chunk_truncations, dim=1
        )  # [num_envs, chunk_steps]

        past_terminations = raw_chunk_terminations.any(dim=1)
        past_truncations = raw_chunk_truncations.any(dim=1)
        past_dones = torch.logical_or(past_terminations, past_truncations)
        raw_chunk_dones = torch.logical_or(
            raw_chunk_terminations, raw_chunk_truncations
        )
        first_done_steps = raw_chunk_dones.to(torch.int64).argmax(dim=1) + 1
        valid_action_counts = torch.where(
            past_dones,
            first_done_steps,
            torch.full_like(first_done_steps, chunk_size),
        )
        # Include the ending action and exclude later padded slots across rewards and dones.
        valid_action_mask = valid_action_mask_from_counts(
            valid_action_counts, chunk_size
        )
        chunk_rewards = chunk_rewards.masked_fill(~valid_action_mask, 0.0)

        # Count only completed trials admitted by the evaluation schedule.
        eval_count_mask = None
        if past_dones.any() and self.auto_reset:
            obs_list[-1], infos_list[-1], eval_count_mask = self._handle_auto_reset(
                past_dones.cpu().numpy(), obs_list[-1], infos_list[-1]
            )

        done_step_mask = torch.arange(
            chunk_size, device=raw_chunk_dones.device
        ).unsqueeze(0) == (valid_action_counts - 1).unsqueeze(1)
        chunk_terminations = raw_chunk_terminations & done_step_mask
        chunk_truncations = (
            raw_chunk_truncations & ~raw_chunk_terminations
        ) & done_step_mask
        if eval_count_mask is not None:
            eval_count_mask = torch.tensor(
                eval_count_mask,
                dtype=torch.bool,
                device=chunk_terminations.device,
            ).unsqueeze(1)
            chunk_terminations &= eval_count_mask
            chunk_truncations &= eval_count_mask
        infos_list[-1]["valid_action_mask"] = valid_action_mask
        if self.art_cluster_states:
            self._add_art_cluster_states(obs_list[-1])
        return (
            obs_list,
            chunk_rewards,
            chunk_terminations,
            chunk_truncations,
            infos_list,
        )

    def _handle_auto_reset(
        self,
        dones: np.ndarray,
        _final_obs: dict[str, Any],
        infos: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any], np.ndarray | None]:
        if self.is_eval:
            return self._handle_eval_auto_reset(dones, _final_obs, infos)
        obs, infos = self._handle_train_auto_reset(dones, _final_obs, infos)
        return obs, infos, None

    def _handle_eval_auto_reset(
        self,
        dones: np.ndarray,
        _final_obs: dict[str, Any],
        infos: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
        final_obs = copy.deepcopy(_final_obs)
        env_idx = np.arange(0, self.num_envs)[dones]
        final_info = copy.deepcopy(infos)

        count_mask = record_completed_episode_task_stats(
            env_idx,
            final_info,
            self.task_ids,
            self.trial_ids,
            self.num_envs,
            self._eval_seen_trials,
            self._task_success_stats,
            success_key="strict_success" if self.is_libero_mem else "success_once",
        )

        new_reset_state_ids = self._get_ordered_reset_state_ids(len(env_idx))
        valid_mask = new_reset_state_ids >= 0
        self.reset_state_ids[env_idx[valid_mask]] = new_reset_state_ids[valid_mask]
        # Exhausted slots replay their last trial; count_mask excludes repeats.
        obs, infos = self.reset(
            env_idx=env_idx,
            reset_state_ids=self.reset_state_ids[env_idx],
        )

        infos["final_observation"] = final_obs
        infos["final_info"] = final_info
        infos["_final_info"] = np.asarray(dones, dtype=bool) & count_mask
        infos["_final_observation"] = dones
        infos["_elapsed_steps"] = dones
        return obs, infos, count_mask

    def _handle_train_auto_reset(
        self,
        dones: np.ndarray,
        _final_obs: dict[str, Any],
        infos: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        final_obs = copy.deepcopy(_final_obs)
        env_idx = np.arange(0, self.num_envs)[dones]
        final_info = copy.deepcopy(infos)

        if self.use_fixed_reset_state_ids:
            self.update_reset_state_ids()
            obs, infos = self.reset(
                env_idx=env_idx,
                reset_state_ids=self.reset_state_ids[env_idx],
            )
        else:
            obs, infos = self.reset(env_idx=env_idx, reset_state_ids=None)

        infos["final_observation"] = final_obs
        infos["final_info"] = final_info
        infos["_final_info"] = np.asarray(dones, dtype=bool)
        infos["_final_observation"] = dones
        infos["_elapsed_steps"] = dones
        return obs, infos

    def _calc_step_reward(self, terminations: np.ndarray) -> np.ndarray:
        step_penalty = -1 if self.use_step_penalty else 0
        termination_bonus = self.cfg.reward_coef * terminations
        reward = step_penalty + termination_bonus

        if self.use_rel_reward:
            reward_diff = reward - self.prev_step_reward
            self.prev_step_reward = reward
            return reward_diff
        else:
            return reward

    def close(self) -> None:
        """Close simulator worker processes."""
        self.env.close()

    @staticmethod
    def _openwam_eef10_to_libero7(raw_chunk_actions: np.ndarray) -> np.ndarray:
        """Convert native OpenWAM EEF10 deltas to LIBERO's 7-D OSC action."""
        from scipy.spatial.transform import Rotation

        from rlinf.utils.rot6d import rot6d_to_quat_xyzw_safe

        raw = np.asarray(raw_chunk_actions, dtype=np.float32)
        if raw.shape[-1] != 10:
            raise ValueError(
                f"OpenWAM LIBERO rollout expects 10-D EEF actions, got {raw.shape}"
            )
        if not np.all(np.isfinite(raw)):
            raise ValueError(
                "OpenWAM EEF action contains non-finite values; refusing to send "
                "NaN or Inf into the LIBERO controller."
            )
        rotations = raw[..., 3:9].reshape(-1, 6)
        identity = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        quaternions = np.stack(
            [rot6d_to_quat_xyzw_safe(rotation, identity) for rotation in rotations]
        )
        rotvec = Rotation.from_quat(quaternions).as_rotvec().astype(np.float32)
        output = np.concatenate(
            [raw[..., :3], rotvec.reshape(raw.shape[:-1] + (3,)), -raw[..., 9:10]],
            axis=-1,
        )
        return np.clip(output, -1.0, 1.0).astype(np.float32)

    @classmethod
    def prepare_actions(
        cls, raw_chunk_actions: Any, context: ActionContext
    ) -> np.ndarray:
        """Adapt policy action chunks for LIBERO controllers."""
        from rlinf.config import SupportedModel

        chunk_actions = context.to_numpy(raw_chunk_actions, copy=True)
        model_type = SupportedModel.models.get(context.model_type)
        if model_type == SupportedModel.OPENWAM:
            return cls._openwam_eef10_to_libero7(chunk_actions)
        if model_type in (
            SupportedModel.OPENVLA,
            SupportedModel.OPENVLA_OFT,
            SupportedModel.GR00T_N1D6,
            SupportedModel.GR00T_N1D7,
            SupportedModel.COSMOS3,
        ):
            chunk_actions[..., -1] = 2 * chunk_actions[..., -1] - 1
            chunk_actions[..., -1] = np.sign(chunk_actions[..., -1]) * -1.0
        return chunk_actions
