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

"""LIBERO Robot-Use environment hosted by RLinf's unified ``EnvServer``."""

from __future__ import annotations

import importlib
import multiprocessing as mp
import os
import re
import threading
from collections.abc import Mapping
from contextlib import contextmanager
from typing import Any, Optional

from rlinf.envs.robot_use.base import RobotUseEnv, cfg_get
from rlinf.envs.robot_use.geometry import crop_zoom_region
from rlinf.envs.robot_use.overlay import draw_coord_ruler, encode_rgb_to_png_b64

LIBERO_CAMERAS: tuple[str, ...] = ("agentview", "wrist")

__all__ = [
    "LIBERO_CAMERAS",
    "NATIVE_STEP_BUDGET",
    "LiberoEpisodeBackend",
    "LiberoRobotUseEnv",
    "encode_rgb_to_png_b64",
    "mirror_instruction",
    "native_step_budget",
    "reset_wait_steps",
]

_LIBERO_CAMERA_TO_MUJOCO = {
    "agentview": "agentview",
    "wrist": "robot0_eye_in_hand",
}

NATIVE_STEP_BUDGET: dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
_MIRRORED_SIDE = {"left": "right", "right": "left"}


def reset_wait_steps(configured: Any = None) -> int:
    """Return the settling step count after a LIBERO reset (default 10)."""
    if configured is not None:
        return int(configured)
    return 10


def native_step_budget(suite: str) -> int:
    """Return the native-step budget for one LIBERO suite."""
    key = str(suite).lower()
    if key not in NATIVE_STEP_BUDGET:
        raise KeyError(f"no native-step budget for suite {suite!r}")
    return NATIVE_STEP_BUDGET[key]


def mirror_instruction(text: str) -> str:
    """Swap left and right so the instruction matches a 180-degree image."""
    return re.sub(
        r"\b(left|right)\b",
        lambda match: _MIRRORED_SIDE[match.group(1)],
        text,
    )


def _detect_local_egl_device_ids() -> list[int]:
    """Return physical NVIDIA GPU indices for EGL rendering."""
    device_ids: list[int] = []
    try:
        for entry in os.listdir("/dev"):
            if entry.startswith("nvidia") and entry[6:].isdigit():
                device_ids.append(int(entry[6:]))
    except OSError:
        pass
    return sorted(device_ids)


def _parse_egl_device_ids(raw: Any) -> list[int]:
    if raw is not None:
        if isinstance(raw, str):
            parts = [p.strip() for p in raw.split(",") if p.strip()]
            return [int(p) for p in parts]
        return [int(x) for x in raw]

    # Respect an already-configured EGL device binding (e.g. set by
    # NvidiaGPUManager, container runtime, or caller environment).
    preset_mujoco = os.environ.get("MUJOCO_EGL_DEVICE_ID", "").strip()
    if preset_mujoco:
        return []
    preset_egl = os.environ.get("EGL_DEVICE_ID", "").strip()
    if preset_egl:
        return [int(preset_egl)] if preset_egl.isdigit() else []

    # When CUDA_VISIBLE_DEVICES is set, restrict auto-detection to assigned GPUs
    # instead of binding rendering to unassigned physical devices on the host.
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        visible_raw = os.environ["CUDA_VISIBLE_DEVICES"].strip()
        if not visible_raw:
            return []
        tokens = [tok.strip() for tok in visible_raw.split(",") if tok.strip()]
        if not tokens or any(not tok.isdigit() for tok in tokens):
            return []
        cuda_ids = [int(tok) for tok in tokens]
        detected = _detect_local_egl_device_ids()
        if detected:
            detected_set = set(detected)
            return [gid for gid in cuda_ids if gid in detected_set]
        return cuda_ids

    return _detect_local_egl_device_ids()


class LiberoEpisodeBackend:
    """One stateful LIBERO simulator instance driven by unified JSON tool commands."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        camera_height: int = 512,
        camera_width: int = 512,
        reset_gripper_open: bool = True,
        num_steps_wait: Optional[int] = None,
        seed: int = 7,
        enable_depth_tools: bool = True,
        overlay_coord_ruler: bool = True,
    ) -> None:
        self._spec = dict(spec)
        self._camera_height = int(camera_height)
        self._camera_width = int(camera_width)
        self._reset_gripper_open = bool(reset_gripper_open)
        self._num_steps_wait = num_steps_wait
        self._seed = int(self._spec.get("seed", seed))
        self._enable_depth_tools = bool(enable_depth_tools)
        self._overlay_coord_ruler = bool(overlay_coord_ruler)
        self._env: Any = None
        self._initial_native_budget = 0
        self._remaining_native_budget = 0
        self._done = False
        self._instruction = ""
        self._last_gripper_cmd = "open"
        self._render_cache: dict[tuple[int, int, bool], Any] = {}
        self._rgb_disp: dict[str, Any] = {}
        self._depth_m_raw: dict[str, Any] = {}
        self._cam_K: dict[str, Any] = {}
        self._cam_T_world_from_cam: dict[str, Any] = {}
        self._base_pos: Any = None
        self._base_rot: Any = None
        self._last_state: dict[str, dict[str, float]] = {}

    def _noop_render(
        self,
        width: Optional[int] = None,
        height: Optional[int] = None,
        *,
        camera_name: Optional[str] = None,
        depth: bool = False,
        mode: str = "offscreen",
        device_id: int = -1,
        segmentation: bool = False,
    ) -> Any:
        del camera_name, mode, device_id, segmentation
        import numpy as np

        h, w = height or 1, width or 1
        key = (h, w, depth)
        result = self._render_cache.get(key)
        if result is None:
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            result = (frame, np.zeros((h, w), dtype=np.float32)) if depth else frame
            self._render_cache[key] = result
        return result

    @contextmanager
    def _no_render(self):
        from rlinf.envs.robot_use.libero.controller import _robosuite_env

        sim = _robosuite_env(self._env).sim
        render = sim.render
        sim.render = self._noop_render
        try:
            yield
        finally:
            sim.render = render

    def _capture_obs(self) -> tuple[dict[str, dict[str, float]], list[str]]:
        import numpy as np

        from rlinf.envs.robot_use.libero.controller import (
            _base,
            _robosuite_env,
            _round_state,
            measure_quantities,
        )
        from rlinf.envs.sim.libero.utils import (
            get_libero_image,
            get_libero_wrist_image,
        )

        scene = _robosuite_env(self._env)
        raw_obs = scene._get_observations(force_update=True)
        state = _round_state(measure_quantities(scene, raw_obs))
        self._last_state = state
        rgb_agent = get_libero_image(raw_obs).copy()
        rgb_wrist = get_libero_wrist_image(raw_obs).copy()
        self._rgb_disp = {"agentview": rgb_agent, "wrist": rgb_wrist}

        if self._enable_depth_tools:
            from robosuite.utils.camera_utils import (
                get_camera_extrinsic_matrix,
                get_camera_intrinsic_matrix,
                get_real_depth_map,
            )

            self._base_pos, self._base_rot = _base(scene)
            sim = scene.sim
            for alias, mj_cam in _LIBERO_CAMERA_TO_MUJOCO.items():
                raw_depth = raw_obs[f"{mj_cam}_depth"]
                if raw_depth.ndim == 3:
                    raw_depth = raw_depth[:, :, 0]
                self._depth_m_raw[alias] = get_real_depth_map(sim, raw_depth).astype(
                    np.float64
                )
                self._cam_K[alias] = get_camera_intrinsic_matrix(
                    sim, mj_cam, self._camera_height, self._camera_width
                ).astype(np.float64)
                self._cam_T_world_from_cam[alias] = get_camera_extrinsic_matrix(
                    sim, mj_cam
                ).astype(np.float64)

        img_agent = (
            draw_coord_ruler(rgb_agent) if self._overlay_coord_ruler else rgb_agent
        )
        img_wrist = (
            draw_coord_ruler(rgb_wrist) if self._overlay_coord_ruler else rgb_wrist
        )
        return state, [
            encode_rgb_to_png_b64(img_agent),
            encode_rgb_to_png_b64(img_wrist),
        ]

    def open(self) -> dict[str, Any]:
        """Create, reset, and settle the LIBERO episode; return Turn 0 obs."""
        import numpy as np

        from rlinf.envs.sim.libero.utils import (
            get_benchmark_overridden,
            import_libero_module,
            repoint_libero_config,
        )

        for required_key in ("task_suite_name", "task_id", "trial_id"):
            if required_key not in self._spec or self._spec[required_key] is None:
                raise ValueError(
                    f"LiberoRobotUseEnv.reset() requires {required_key!r} in options."
                )

        l_envs = import_libero_module("envs")
        l_base = importlib.import_module(l_envs.__name__.rsplit(".", 1)[0])
        OffScreenRenderEnv = l_envs.OffScreenRenderEnv

        repoint_libero_config(l_base)
        bddl_root = l_base.get_libero_path("bddl_files")

        suite_name = str(self._spec["task_suite_name"])
        task_id = int(self._spec["task_id"])
        trial_id = int(self._spec["trial_id"])
        suite = get_benchmark_overridden(suite_name)()
        task = suite.get_task(task_id)
        bddl_path = os.path.join(bddl_root, task.problem_folder, task.bddl_file)

        self._env = OffScreenRenderEnv(
            bddl_file_name=bddl_path,
            camera_heights=self._camera_height,
            camera_widths=self._camera_width,
            camera_depths=self._enable_depth_tools,
            hard_reset=False,
        )
        self._env.seed(self._seed)
        self._env.reset()
        init_states = suite.get_task_init_states(task_id)
        self._env.set_init_state(init_states[trial_id])

        wait_steps = reset_wait_steps(self._num_steps_wait)
        zero_action = np.zeros(7, dtype=np.float64)
        if self._reset_gripper_open:
            zero_action[-1] = -1.0
        with self._no_render():
            for _ in range(wait_steps):
                self._env.step(zero_action)

        source_suite = self._spec.get("source_suite")
        if not source_suite:
            suite_names = getattr(suite, "task_suite_names", None)
            if suite_names is not None and 0 <= task_id < len(suite_names):
                source_suite = suite_names[task_id]
            else:
                source_suite = suite_name
        self._initial_native_budget = native_step_budget(str(source_suite))
        self._remaining_native_budget = self._initial_native_budget
        self._instruction = str(
            self._spec.get("instruction") or mirror_instruction(str(task.language))
        )
        self._done = False
        self._last_gripper_cmd = "open" if self._reset_gripper_open else "close"
        state, image_data = self._capture_obs()
        return {
            "state": state,
            "image_data": image_data,
            "instruction": self._instruction,
            "cameras": list(LIBERO_CAMERAS),
            "native_budget": self._remaining_native_budget,
            "budget_left_pct": 100,
            "done": False,
            "reward": 0.0,
        }

    def query(self, request: dict[str, Any]) -> dict[str, Any]:
        """Execute a zero-step read-only sensor query (pixel_to_3d / zoom_crop)."""
        import numpy as np

        if self._env is None or self._done:
            return {"error": "episode_closed"}
        tool = str(request.get("tool", "")).strip()
        if tool == "pixel_to_3d":
            if not self._enable_depth_tools or not self._depth_m_raw:
                return {"error": "depth_tools_disabled"}
            points_in = request.get("points") or []
            results = []
            h, w = self._camera_height, self._camera_width
            eef = self._last_state["arm"]
            for pt in points_in:
                if not isinstance(pt, Mapping) or not all(
                    k in pt for k in ("camera", "u", "v")
                ):
                    return {"error": "each point must contain 'camera', 'u', and 'v'"}
                cam = str(pt["camera"]).lower()
                if cam not in self._depth_m_raw:
                    return {"error": f"unknown camera {cam!r}"}
                try:
                    u_f = float(pt["u"])
                    v_f = float(pt["v"])
                except (TypeError, ValueError):
                    return {"error": f"invalid (u, v) coordinates: {pt!r}"}
                if not (0.0 <= u_f <= 1000.0 and 0.0 <= v_f <= 1000.0):
                    return {"error": f"(u, v)=({u_f}, {v_f}) out of [0, 1000]"}
                c_disp = int(round(u_f / 1000.0 * (w - 1)))
                r_disp = int(round(v_f / 1000.0 * (h - 1)))
                # Displayed LIBERO frames are 180-deg rotated (img[::-1, ::-1]).
                # Robosuite camera intrinsics/extrinsics match img[::-1, :] (OpenCV).
                r_cv = r_disp
                c_cv = (w - 1) - c_disp
                r_raw = (h - 1) - r_disp
                c_raw = (w - 1) - c_disp

                depth_map = self._depth_m_raw[cam]
                r0, r1 = max(0, r_raw - 1), min(h, r_raw + 2)
                c0, c1 = max(0, c_raw - 1), min(w, c_raw + 2)
                patch = depth_map[r0:r1, c0:c1]
                valid = patch[np.isfinite(patch) & (patch > 0.01) & (patch < 5.0)]
                if valid.size == 0:
                    return {"error": f"no valid depth at ({u_f}, {v_f}) on {cam}"}
                z_m = float(np.median(valid))
                K = self._cam_K[cam]
                p_cam = np.array(
                    [
                        (c_cv - K[0, 2]) * z_m / K[0, 0],
                        (r_cv - K[1, 2]) * z_m / K[1, 1],
                        z_m,
                        1.0,
                    ],
                    dtype=np.float64,
                )
                p_world = (self._cam_T_world_from_cam[cam] @ p_cam)[:3]
                p_base_cm = self._base_rot.T @ (p_world - self._base_pos) * 100.0
                entry: dict[str, Any] = {
                    "camera": cam,
                    "u": round(u_f, 1),
                    "v": round(v_f, 1),
                    "depth_cm": round(z_m * 100.0, 1),
                    "pos_cm": {
                        "x": round(float(p_base_cm[0]), 1),
                        "y": round(float(p_base_cm[1]), 1),
                        "z": round(float(p_base_cm[2]), 1),
                    },
                    "delta_from_eef_cm": {
                        "dx": round(float(p_base_cm[0] - eef["x"]), 1),
                        "dy": round(float(p_base_cm[1] - eef["y"]), 1),
                        "dz": round(float(p_base_cm[2] - eef["z"]), 1),
                    },
                }
                if pt.get("label"):
                    entry["label"] = str(pt["label"])
                results.append(entry)
            return {
                "payload": {"tool_result": "pixel_to_3d", "points": results},
                "image_data": None,
            }

        if tool == "zoom_crop":
            cam = str(request.get("camera", "")).lower()
            if cam not in self._rgb_disp:
                return {"error": f"unknown camera {cam!r}"}
            return crop_zoom_region(
                self._rgb_disp[cam],
                camera=cam,
                bbox=request.get("bbox"),
                encode_fn=encode_rgb_to_png_b64,
                overlay_coord_ruler=self._overlay_coord_ruler,
            )

        return {"error": f"unsupported query tool {tool!r}"}

    def step(self, action: Optional[dict[str, Any]]) -> dict[str, Any]:
        """Execute one motion tool command inside the simulator."""
        from rlinf.envs.robot_use.libero.controller import execute_command

        if self._env is None or self._done:
            return {
                "state": None,
                "feedback": None,
                "image_data": None,
                "done": True,
                "reward": 0.0,
                "success": False,
                "outcome": "already_done",
                "native_steps": 0,
                "remaining_native_budget": self._remaining_native_budget,
            }

        with self._no_render():
            result = execute_command(
                self._env,
                action,
                native_budget=self._remaining_native_budget,
                last_gripper_cmd=self._last_gripper_cmd,
            )
            if "last_gripper_cmd" in result:
                self._last_gripper_cmd = str(result["last_gripper_cmd"])
        self._remaining_native_budget = max(
            self._remaining_native_budget - int(result["native_steps"]), 0
        )
        success = bool(result["success"])
        outcome = str(result["outcome"])
        done = bool(result["done"]) or self._remaining_native_budget <= 0
        self._done = done
        feedback = result.get("feedback")
        budget_left_pct = int(
            round(
                100.0
                * self._remaining_native_budget
                / max(self._initial_native_budget, 1)
            )
        )
        if isinstance(feedback, dict):
            feedback = dict(feedback)
            feedback["budget_left_pct"] = budget_left_pct
        state = result.get("state")
        image_data = None
        if not done:
            state, image_data = self._capture_obs()
        return {
            "state": state,
            "feedback": feedback,
            "image_data": image_data,
            "cameras": list(LIBERO_CAMERAS),
            "done": done,
            "reward": float(result["reward"]),
            "success": success,
            "outcome": outcome,
            "native_steps": int(result["native_steps"]),
            "remaining_native_budget": self._remaining_native_budget,
            "budget_left_pct": budget_left_pct,
        }

    def close(self) -> None:
        """Release the underlying simulator instance (idempotent)."""
        env = self._env
        self._env = None
        self._done = True
        self._render_cache.clear()
        self._rgb_disp.clear()
        self._depth_m_raw.clear()
        self._cam_K.clear()
        self._cam_T_world_from_cam.clear()
        self._base_pos = None
        self._base_rot = None
        self._last_state.clear()
        if env is not None:
            try:
                env.close()
            except Exception:
                pass


def _libero_slot_worker_main(conn: Any, init_kwargs: dict[str, Any]) -> None:
    """Run one LIBERO backend inside a dedicated spawned process.

    MuJoCo's OSMesa/EGL OpenGL contexts are thread-local and not thread-safe;
    isolating each ``EnvServer`` slot in a reusable spawned child process avoids
    cross-thread ``GLContext.free()`` segfaults and eliminates GIL contention.
    """
    init_kwargs = dict(init_kwargs)
    egl_device_id = init_kwargs.pop("egl_device_id", None)
    if egl_device_id is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_device_id)
        os.environ["EGL_DEVICE_ID"] = str(egl_device_id)
    backend: Optional[LiberoEpisodeBackend] = None
    try:
        while True:
            try:
                cmd, payload = conn.recv()
            except EOFError:
                break
            if cmd == "shutdown":
                break
            try:
                if cmd == "open":
                    if backend is not None:
                        backend.close()
                    backend = LiberoEpisodeBackend(payload, **init_kwargs)
                    conn.send(("ok", backend.open()))
                elif cmd == "step":
                    if backend is None:
                        raise RuntimeError("LIBERO slot received step before open.")
                    conn.send(("ok", backend.step(payload)))
                elif cmd == "query":
                    if backend is None:
                        raise RuntimeError("LIBERO slot received query before open.")
                    conn.send(("ok", backend.query(payload)))
                elif cmd == "close":
                    if backend is not None:
                        backend.close()
                        backend = None
                    conn.send(("ok", None))
                else:
                    raise ValueError(f"Unknown LIBERO slot command: {cmd!r}")
            except Exception as exc:
                conn.send(("err", f"{type(exc).__name__}: {exc}"))
    finally:
        if backend is not None:
            try:
                backend.close()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass


class _SubprocessLiberoSlot:
    """Persistent spawned child process hosting one ``LiberoEpisodeBackend``."""

    def __init__(
        self,
        init_kwargs: dict[str, Any],
        *,
        request_timeout_s: float = 300.0,
    ) -> None:
        self._init_kwargs = dict(init_kwargs)
        self._request_timeout_s = float(request_timeout_s)
        self._parent_conn: Any = None
        self._proc: Any = None
        self._spawn()

    def _spawn(self) -> None:
        ctx = mp.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe()
        proc = ctx.Process(
            target=_libero_slot_worker_main,
            args=(child_conn, self._init_kwargs),
            daemon=True,
        )
        proc.start()
        child_conn.close()
        self._parent_conn = parent_conn
        self._proc = proc

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    def request(self, cmd: str, payload: Any = None) -> Any:
        if not self.alive:
            self.shutdown()
            if cmd != "open":
                raise RuntimeError(
                    f"LIBERO slot process is not running during {cmd!r}."
                )
            self._spawn()
        assert self._parent_conn is not None
        try:
            self._parent_conn.send((cmd, payload))
            if not self._parent_conn.poll(self._request_timeout_s):
                self.shutdown()
                raise TimeoutError(
                    f"LIBERO slot process timed out after {self._request_timeout_s:.1f}s "
                    f"during {cmd!r}."
                )
            status, result = self._parent_conn.recv()
        except TimeoutError:
            raise
        except (EOFError, BrokenPipeError, OSError) as exc:
            self.shutdown()
            raise RuntimeError(
                f"LIBERO slot process crashed during {cmd}: {exc}"
            ) from exc
        if status != "ok":
            raise RuntimeError(str(result))
        return result

    def shutdown(self) -> None:
        conn = self._parent_conn
        proc = self._proc
        self._parent_conn = None
        self._proc = None
        if conn is not None:
            try:
                if proc is not None and proc.is_alive():
                    conn.send(("shutdown", None))
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        if proc is not None:
            proc.join(timeout=2.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=1.0)


class LiberoRobotUseEnv(RobotUseEnv):
    """Unified RLinf ``RobotUseEnv`` wrapping a process-isolated LIBERO episode.

    Hosted by ``EnvServer.from_name("robot_use_libero", num_slots=..., env_cfg=...)``
    and driven directly by ``EnvClient`` over HTTP / zero-pickle transport:

    - ``reset(options=spec)`` opens/resets the episode and returns ``(obs, info)``
    - ``step(action)`` executes a JSON tool command and returns ``(obs, reward, terminated, truncated, info)``
    - ``query(request)`` runs zero-step ``pixel_to_3d`` / ``zoom_crop`` via ``/rpc``
    - ``on_release()`` closes the active episode while keeping the MuJoCo child process warm
    - ``close()`` shuts down the child process on server teardown
    """

    EMBODIMENT = "libero"
    GROUP_PINNED = False
    DEFAULT_CAMERAS = LIBERO_CAMERAS

    _EGL_SLOT_LOCK = threading.Lock()
    _EGL_SLOT_COUNTER = 0

    def __init__(
        self,
        cfg: Any = None,
        *,
        seed_offset: Optional[int] = None,
        use_subprocess: bool = True,
    ) -> None:
        super().__init__(cfg)
        egl_ids = (
            _parse_egl_device_ids(cfg_get(cfg, "egl_device_ids", None))
            if os.environ.get("MUJOCO_GL", "egl").lower() == "egl"
            else []
        )
        if egl_ids:
            if seed_offset is None:
                with self._EGL_SLOT_LOCK:
                    slot_idx = LiberoRobotUseEnv._EGL_SLOT_COUNTER
                    LiberoRobotUseEnv._EGL_SLOT_COUNTER += 1
            else:
                slot_idx = int(seed_offset)
            egl_device_id = egl_ids[slot_idx % len(egl_ids)]
        else:
            egl_device_id = None
        self._init_kwargs: dict[str, Any] = {
            "camera_height": int(cfg_get(cfg, "camera_height", 512)),
            "camera_width": int(cfg_get(cfg, "camera_width", 512)),
            "reset_gripper_open": bool(cfg_get(cfg, "reset_gripper_open", True)),
            "num_steps_wait": cfg_get(cfg, "num_steps_wait", None),
            "seed": int(cfg_get(cfg, "seed", 7)),
            "enable_depth_tools": bool(cfg_get(cfg, "enable_depth_tools", True)),
            "overlay_coord_ruler": bool(cfg_get(cfg, "overlay_coord_ruler", True)),
            "egl_device_id": egl_device_id,
        }
        self._request_timeout_s = float(cfg_get(cfg, "request_timeout_s", 300.0))
        self._use_subprocess = bool(cfg_get(cfg, "use_subprocess", use_subprocess))
        self._slot: Optional[_SubprocessLiberoSlot] = None
        self._inline_backend: Optional[LiberoEpisodeBackend] = None

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        episode_spec = dict(options or {})
        if seed is not None and "seed" not in episode_spec:
            episode_spec["seed"] = int(seed)
        if self._use_subprocess:
            if self._slot is None:
                self._slot = _SubprocessLiberoSlot(
                    self._init_kwargs,
                    request_timeout_s=self._request_timeout_s,
                )
            raw = self._slot.request("open", episode_spec)
        else:
            if self._inline_backend is not None:
                self._inline_backend.close()
            kw = {k: v for k, v in self._init_kwargs.items() if k != "egl_device_id"}
            self._inline_backend = LiberoEpisodeBackend(episode_spec, **kw)
            raw = self._inline_backend.open()
        cameras = list(raw.get("cameras") or LIBERO_CAMERAS)
        obs = {
            "instruction": raw.get("instruction"),
            "state": raw.get("state"),
            "image_data": raw.get("image_data"),
            "cameras": cameras,
            "budget_left_pct": int(raw.get("budget_left_pct", 100)),
        }
        info = {
            "embodiment": self.EMBODIMENT,
            "cameras": cameras,
            "native_budget": raw.get("native_budget"),
        }
        return obs, info

    def step(
        self, action: Any
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        if self._use_subprocess:
            if self._slot is None:
                raise RuntimeError("LiberoRobotUseEnv.step() called before reset().")
            res = self._slot.request("step", action)
        else:
            if self._inline_backend is None:
                raise RuntimeError("LiberoRobotUseEnv.step() called before reset().")
            res = self._inline_backend.step(action)
        done = bool(res.get("done", False))
        success = bool(res.get("success", False))
        terminated = done and success
        truncated = done and not success
        reward = float(res.get("reward", 0.0))
        obs = {
            "state": res.get("state"),
            "image_data": res.get("image_data"),
            "feedback": res.get("feedback"),
            "budget_left_pct": res.get("budget_left_pct"),
            "cameras": list(res.get("cameras") or LIBERO_CAMERAS),
        }
        info = {
            "done": done,
            "success": success,
            "outcome": res.get("outcome"),
            "native_steps": int(res.get("native_steps", 0)),
            "remaining_native_budget": res.get("remaining_native_budget"),
            "budget_left_pct": res.get("budget_left_pct"),
        }
        return obs, reward, terminated, truncated, info

    def query(self, request: dict[str, Any]) -> dict[str, Any]:
        """Run a zero-step sensor query (``pixel_to_3d`` or ``zoom_crop``)."""
        if self._use_subprocess:
            if self._slot is None:
                return {"error": "episode_closed"}
            return self._slot.request("query", request)
        if self._inline_backend is None:
            return {"error": "episode_closed"}
        return self._inline_backend.query(request)

    def on_release(self) -> None:
        """Close the active episode while keeping the warm child process alive."""
        if self._use_subprocess:
            if self._slot is not None:
                if self._slot.alive:
                    try:
                        self._slot.request("close")
                    except Exception:
                        self._slot.shutdown()
                        self._slot = None
                else:
                    self._slot.shutdown()
                    self._slot = None
        elif self._inline_backend is not None:
            self._inline_backend.close()
            self._inline_backend = None

    def close(self) -> None:
        """Shut down the backing simulator process cleanly."""
        if self._slot is not None:
            self._slot.shutdown()
            self._slot = None
        if self._inline_backend is not None:
            self._inline_backend.close()
            self._inline_backend = None
