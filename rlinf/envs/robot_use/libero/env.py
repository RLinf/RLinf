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

"""LIBERO Robot-Use environment hosted by RLinf's unified ``EnvServer`` + ``ProcessSandbox``."""

from __future__ import annotations

import importlib
import os
import re
from collections.abc import Mapping
from contextlib import contextmanager
from typing import Any

from rlinf.envs.env import local_only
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


def _parse_explicit_egl_device_ids(raw: Any) -> list[int]:
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        return [int(p) for p in parts]
    return [int(x) for x in raw]


class LiberoEpisodeBackend:
    """One stateful LIBERO simulator instance driven by unified JSON tool commands."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        camera_height: int = 512,
        camera_width: int = 512,
        reset_gripper_open: bool = True,
        num_steps_wait: int | None = None,
        seed: int = 7,
        enable_depth_tools: bool = True,
        enable_zoom_crop: bool = True,
        overlay_coord_ruler: bool = True,
    ) -> None:
        self._spec = dict(spec)
        self._camera_height = int(camera_height)
        self._camera_width = int(camera_width)
        self._reset_gripper_open = bool(reset_gripper_open)
        self._num_steps_wait = num_steps_wait
        self._seed = int(self._spec.get("seed", seed))
        self._enable_depth_tools = bool(enable_depth_tools)
        self._enable_zoom_crop = bool(enable_zoom_crop)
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
        width: int | None = None,
        height: int | None = None,
        *,
        camera_name: str | None = None,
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
        scene.sim.forward()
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
            ensure_libero_config_before_import,
            get_benchmark_overridden,
            import_libero_module,
            repoint_libero_config,
        )

        for required_key in ("task_suite_name", "task_id", "trial_id"):
            if required_key not in self._spec or self._spec[required_key] is None:
                raise ValueError(
                    f"LiberoRobotUseEnv.reset() requires {required_key!r} in options."
                )

        ensure_libero_config_before_import()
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
        try:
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
            # Neutral hold (zero_action[-1] = 0.0 when reset_gripper_open=False)
            # never commands a closing grasp, so keep initial gripper command "open".
            self._last_gripper_cmd = "open"
            state, image_data = self._capture_obs()
        except BaseException:
            self.close()
            raise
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
            if not self._enable_zoom_crop:
                return {"error": "zoom_crop_disabled"}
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

    def step(self, action: dict[str, Any] | None) -> dict[str, Any]:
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


class LiberoRobotUseEnv(RobotUseEnv):
    """Unified RLinf ``RobotUseEnv`` wrapping one LIBERO episode.

    Registered with ``sandbox="process"`` so
    ``EnvServer.from_name("robot_use_libero", num_envs=..., env_cfg=...)``
    automatically isolates each instance in a persistent :class:`ProcessSandbox`
    child process (avoiding MuJoCo's non-thread-safe OpenGL contexts and Python
    GIL contention while reusing warm child processes across episodes):

    - ``reset(options=spec)`` opens/resets the episode and returns ``(obs, info)``
    - ``step(action)`` executes a JSON tool command and returns
      ``(obs, reward, terminated, truncated, info)``
    - ``query(request)`` runs zero-step ``pixel_to_3d`` / ``zoom_crop`` via ``/rpc``
    - ``on_release()`` closes the active episode while keeping the hosted child warm
    - ``close()`` releases the active episode on teardown
    """

    EMBODIMENT = "libero"
    GROUP_PINNED = False
    DEFAULT_CAMERAS = LIBERO_CAMERAS

    def __init__(
        self,
        cfg: Any = None,
        *,
        seed_offset: int | None = None,
    ) -> None:
        super().__init__(cfg)
        egl_ids = _parse_explicit_egl_device_ids(cfg_get(cfg, "egl_device_ids", None))
        if (
            egl_ids
            and os.environ.get("MUJOCO_GL", "egl").lower() == "egl"
            and not os.environ.get("MUJOCO_EGL_DEVICE_ID", "").strip()
            and not os.environ.get("EGL_DEVICE_ID", "").strip()
        ):
            egl_device_id = egl_ids[int(seed_offset or 0) % len(egl_ids)]
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_device_id)
            os.environ["EGL_DEVICE_ID"] = str(egl_device_id)
        self._init_kwargs: dict[str, Any] = {
            "camera_height": int(cfg_get(cfg, "camera_height", 512)),
            "camera_width": int(cfg_get(cfg, "camera_width", 512)),
            "reset_gripper_open": bool(cfg_get(cfg, "reset_gripper_open", True)),
            "num_steps_wait": cfg_get(cfg, "num_steps_wait", None),
            "seed": int(cfg_get(cfg, "seed", 7)),
            "enable_depth_tools": bool(cfg_get(cfg, "enable_depth_tools", True)),
            "enable_zoom_crop": bool(cfg_get(cfg, "enable_zoom_crop", True)),
            "overlay_coord_ruler": bool(cfg_get(cfg, "overlay_coord_ruler", True)),
        }
        self._backend: LiberoEpisodeBackend | None = None

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        episode_spec = dict(options or {})
        if seed is not None and "seed" not in episode_spec:
            episode_spec["seed"] = int(seed)
        if self._backend is not None:
            self._backend.close()
            self._backend = None
        backend = LiberoEpisodeBackend(episode_spec, **self._init_kwargs)
        self._backend = backend
        try:
            raw = backend.open()
        except BaseException:
            backend.close()
            if self._backend is backend:
                self._backend = None
            raise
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
        if self._backend is None:
            raise RuntimeError("LiberoRobotUseEnv.step() called before reset().")
        res = self._backend.step(action)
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
        if self._backend is None:
            return {"error": "episode_closed"}
        return self._backend.query(request)

    @local_only
    def on_release(self) -> None:
        """Close the active episode while keeping the hosted worker process warm."""
        if self._backend is not None:
            self._backend.close()
            self._backend = None

    def close(self) -> None:
        """Close the active episode cleanly."""
        self.on_release()
