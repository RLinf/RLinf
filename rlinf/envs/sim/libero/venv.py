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

import multiprocessing
import os
import warnings
from contextlib import contextmanager
from functools import cache
from multiprocessing import connection
from typing import Any, Callable, Optional, Union

import gym
import numpy as np

from rlinf.envs.sim.libero.art_state import object_state
from rlinf.envs.sim.libero.utils import import_libero_module
from rlinf.envs.venv import (
    BaseVectorEnv,
    CloudpickleWrapper,
    EnvWorker,
    ShArray,
    SubprocEnvWorker,
    SubprocVectorEnv,
    _setup_buf,
)

gym_old_venv_step_type = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
gym_new_venv_step_type = tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]
warnings.simplefilter("once", DeprecationWarning)

LIBERO_CAMERA_OBS_NAMES = ("agentview_image", "robot0_eye_in_hand_image")


@cache
def _libero_egl_gpu_uuid(egl_index: int) -> str:
    """Look up the selected EGL device in this worker's fixed GPU namespace."""
    from rlinf.scheduler.hardware.accelerators.nvidia_gpu import (
        NvidiaGPUManager,
        _query_egl_index_by_cuda_ordinal,
    )

    try:
        for ordinal, index in _query_egl_index_by_cuda_ordinal().items():
            if index == egl_index:
                cuda = NvidiaGPUManager.get_torch_platform()
                gpu_uuid = bytes(cuda.get_device_properties(ordinal).uuid.bytes)
                if len(gpu_uuid) == 16 and any(gpu_uuid):
                    return gpu_uuid.hex()
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(
            f"RLINF_LIBERO_EGL_LOCK=1 could not query the GPU for EGL device {egl_index}: {exc}"
        ) from exc
    raise RuntimeError(
        f"RLINF_LIBERO_EGL_LOCK=1 cannot identify the GPU for EGL device {egl_index}. "
        "Check that the rendering device is CUDA-visible and the NVIDIA EGL driver "
        "exposes its CUDA ordinal."
    )


def _libero_egl_lock_path() -> str | None:
    if os.environ.get("RLINF_LIBERO_EGL_LOCK", "0") != "1":
        return None
    # robosuite gives an explicit EGL index precedence over CUDA_VISIBLE_DEVICES.
    # A list leaves the choice to each environment's render_gpu_device_id.
    selected = os.environ.get(
        "MUJOCO_EGL_DEVICE_ID", os.environ.get("CUDA_VISIBLE_DEVICES")
    )
    if selected is None or not selected.isascii() or not selected.isdecimal():
        raise ValueError(
            "RLINF_LIBERO_EGL_LOCK=1 requires an unambiguous render device. "
            "Set MUJOCO_EGL_DEVICE_ID to the single EGL index used by this worker."
        )
    gpu_uuid = _libero_egl_gpu_uuid(int(selected))
    return f"/tmp/rlinf_libero_egl_gpu{gpu_uuid}.lock"


@contextmanager
def _libero_egl_lock(path: str | None):
    if path is None:
        yield
        return
    import fcntl

    with open(path, "a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        yield  # Closing this descriptor also releases the lock on exceptions.


def _update_subgoal_progress(env) -> dict[str, float | int | bool]:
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


def _set_camera_rendering(env, enabled: bool) -> None:
    """Enable or disable LIBERO camera observables without resetting the env."""
    rob = getattr(env, "env", env)
    while hasattr(rob, "env"):
        rob = rob.env
    observables = getattr(rob, "_observables", None)
    if observables is None:
        return
    for name in LIBERO_CAMERA_OBS_NAMES:
        if name in observables:
            observables[name]._enabled = enabled


def _worker(
    parent: connection.Connection,
    p: connection.Connection,
    env_fn_wrapper: CloudpickleWrapper,
    obs_bufs: Optional[Union[dict, tuple, ShArray]] = None,
    is_libero_mem: bool = False,
    egl_lock_path: str | None = None,
) -> None:
    def _encode_obs(
        obs: Union[dict, tuple, np.ndarray], buffer: Union[dict, tuple, ShArray]
    ) -> None:
        if isinstance(obs, np.ndarray) and isinstance(buffer, ShArray):
            buffer.save(obs)
        elif isinstance(obs, tuple) and isinstance(buffer, tuple):
            for o, b in zip(obs, buffer):
                _encode_obs(o, b)
        elif isinstance(obs, dict) and isinstance(buffer, dict):
            for k in obs.keys():
                _encode_obs(obs[k], buffer[k])
        return None

    parent.close()
    with _libero_egl_lock(egl_lock_path):
        env = env_fn_wrapper.data()
    _needs_egl_reset_lock = True
    _needs_egl_step_lock = True
    # Reset settling steps must not advance LIBERO-Mem subgoals.
    track_subgoals = False
    try:
        while True:
            try:
                cmd, data = p.recv()
            except EOFError:  # the pipe has been closed
                p.close()
                break
            if cmd == "step":
                if _needs_egl_step_lock:
                    with _libero_egl_lock(egl_lock_path):
                        env_return = env.step(data)
                    _needs_egl_step_lock = False
                else:
                    env_return = env.step(data)
                if is_libero_mem and track_subgoals:
                    obs, reward, _done, info = env_return
                    progress = _update_subgoal_progress(env)
                    env_return = (
                        obs,
                        reward,
                        progress["strict_success"],
                        {**info, **progress},
                    )
                if obs_bufs is not None:
                    _encode_obs(env_return[0], obs_bufs)
                    env_return = (None, *env_return[1:])
                p.send(env_return)
            elif cmd == "reset":
                track_subgoals = False
                if _needs_egl_reset_lock:
                    with _libero_egl_lock(egl_lock_path):
                        retval = env.reset(**data)
                    _needs_egl_reset_lock = False
                else:
                    retval = env.reset(**data)
                reset_returns_info = (
                    isinstance(retval, (tuple, list))
                    and len(retval) == 2
                    and isinstance(retval[1], dict)
                )
                if reset_returns_info:
                    obs, info = retval
                else:
                    obs = retval
                if obs_bufs is not None:
                    _encode_obs(obs, obs_bufs)
                    obs = None
                if reset_returns_info:
                    p.send((obs, info))
                else:
                    p.send(obs)
            elif cmd == "close":
                p.send(env.close())
                p.close()
                break
            elif cmd == "render":
                p.send(env.render(**data) if hasattr(env, "render") else None)
            elif cmd == "seed":
                if hasattr(env, "seed"):
                    p.send(env.seed(data))
                else:
                    env.reset(seed=data)
                    p.send(None)
            elif cmd == "getattr":
                p.send(getattr(env, data) if hasattr(env, data) else None)
            elif cmd == "setattr":
                setattr(env.unwrapped, data["key"], data["value"])
            elif cmd == "check_success":
                p.send(env.check_success())
            elif cmd == "get_segmentation_of_interest":
                p.send(env.get_segmentation_of_interest(data))
            elif cmd == "get_sim_state":
                p.send(env.get_sim_state())
            elif cmd == "object_state":
                p.send(object_state(env))
            elif cmd == "set_init_state":
                obs = env.set_init_state(data)
                p.send(obs)
            elif cmd == "reconfigure":
                OffScreenRenderEnv = import_libero_module("envs").OffScreenRenderEnv
                with _libero_egl_lock(egl_lock_path):
                    env.close()
                    seed = data.pop("seed")
                    env = OffScreenRenderEnv(**data)
                    env.seed(seed)
                _needs_egl_reset_lock = True
                _needs_egl_step_lock = True
                track_subgoals = False
                p.send(None)
            elif cmd == "reset_memory_progress":
                core = env.env
                core.reset_subgoal_progress()
                # LIBERO-Mem 0eee0def workaround: reset leaves the overshoot latch set.
                core._overshot = False
                track_subgoals = True
                p.send(None)
            elif cmd == "get_camera_meta":
                # Compute camera intrinsics/extrinsics and depth near/far
                # from the robosuite sim, which is only reachable inside the
                # worker subprocess.  Returns picklable lists/floats so the
                # driver can back-project pixels to world without GT poses.
                from robosuite.utils import camera_utils

                rob = getattr(env, "env", env)
                while hasattr(rob, "env"):
                    rob = rob.env
                sim = rob.sim
                cam = data.get("camera_name", "agentview")
                h = int(data.get("height", 256))
                w = int(data.get("width", 256))
                K = camera_utils.get_camera_intrinsic_matrix(sim, cam, h, w)
                E = camera_utils.get_camera_extrinsic_matrix(sim, cam)
                extent = float(sim.model.stat.extent)
                near = float(sim.model.vis.map.znear) * extent
                far = float(sim.model.vis.map.zfar) * extent
                p.send(
                    {
                        "camera_name": cam,
                        "height": h,
                        "width": w,
                        "intrinsic_K": K.tolist(),
                        "extrinsic_cam2world": E.tolist(),
                        "depth_near": near,
                        "depth_far": far,
                    }
                )
            elif cmd == "render_camera":
                rob = getattr(env, "env", env)
                while hasattr(rob, "env"):
                    rob = rob.env
                sim = rob.sim
                cam = data.get("camera_name", "agentview")
                h = int(data.get("height", 1024))
                w = int(data.get("width", 1024))
                depth = bool(data.get("depth", False))
                p.send(
                    sim.render(
                        width=w,
                        height=h,
                        camera_name=cam,
                        depth=depth,
                    )
                )
            elif cmd == "set_camera_rendering":
                _set_camera_rendering(env, data)
                p.send(None)
            else:
                p.close()
                raise NotImplementedError
    except KeyboardInterrupt:
        p.close()


class ReconfigureSubprocEnvWorker(SubprocEnvWorker):
    """Set RLINF_LIBERO_EGL_LOCK=1 to serialize EGL startup on each rendering GPU.

    A worker needs one explicit EGL index or a single numeric CUDA_VISIBLE_DEVICES
    value, and workers on the same host must share /tmp.
    """

    def __init__(
        self,
        env_fn: Callable[[], gym.Env],
        share_memory: bool = False,
        is_libero_mem: bool = False,
    ):
        egl_lock_path = _libero_egl_lock_path()
        ctx = multiprocessing.get_context("spawn")
        self.parent_remote, self.child_remote = ctx.Pipe()
        self.share_memory = share_memory
        self.buffer: Optional[Union[dict, tuple, ShArray]] = None
        if self.share_memory:
            with _libero_egl_lock(egl_lock_path):
                dummy = env_fn()
                obs_space = dummy.observation_space
                dummy.close()
                del dummy
            self.buffer = _setup_buf(obs_space)
        args = (
            self.parent_remote,
            self.child_remote,
            CloudpickleWrapper(env_fn),
            self.buffer,
            is_libero_mem,
            egl_lock_path,
        )
        self.process = ctx.Process(target=_worker, args=args, daemon=True)
        self.process.start()
        self.child_remote.close()
        EnvWorker.__init__(self, env_fn)

    def reconfigure_env_fn(self, env_fn_param):
        self.parent_remote.send(["reconfigure", env_fn_param])
        return self.parent_remote.recv()


class ReconfigureSubprocEnv(SubprocVectorEnv):
    """Run reconfigurable simulators in subprocesses.

    ``is_libero_mem`` selects ordered subgoal tracking in the worker that owns
    each simulator; visual observation history is managed by ``LiberoEnv``.
    """

    def __init__(
        self,
        env_fns: list[Callable[[], gym.Env]],
        is_libero_mem: bool = False,
        **kwargs: Any,
    ) -> None:
        def worker_fn(fn: Callable[[], gym.Env]) -> ReconfigureSubprocEnvWorker:
            return ReconfigureSubprocEnvWorker(
                fn, share_memory=False, is_libero_mem=is_libero_mem
            )

        BaseVectorEnv.__init__(self, env_fns, worker_fn, **kwargs)

    def reconfigure_env_fns(self, env_fns, id=None):
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        if self.is_async:
            self._assert_id(id)

        for j, i in enumerate(id):
            self.workers[i].reconfigure_env_fn(env_fns[j])

    def reset_memory_progress(self, id=None):
        """Start goal tracking after reset settling has completed."""
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        for i in id:
            self.workers[i].parent_remote.send(["reset_memory_progress", None])
        for i in id:
            self.workers[i].parent_remote.recv()

    def set_camera_rendering(self, enabled: bool, id=None):
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        if self.is_async:
            self._assert_id(id)
        for i in id:
            self.workers[i].parent_remote.send(["set_camera_rendering", enabled])
        for i in id:
            self.workers[i].parent_remote.recv()

    def object_states(self) -> list[dict]:
        """Read the task-object state of every subprocess."""
        for worker in self.workers:
            worker.parent_remote.send(["object_state", None])
        return [worker.parent_remote.recv() for worker in self.workers]
