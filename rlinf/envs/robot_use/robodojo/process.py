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

"""Subprocess cohort worker and runtime helpers for RoboDojo environments.

Runs each ``RoboDojoCohortProcess`` inside a dedicated OS child process over an
``AF_UNIX`` IPC socket (zero Ray and zero host-side ``torch`` dependencies),
preserving Isaac Sim's main-thread requirement while isolating stdout/stderr logs
from IPC frames.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import faulthandler
import logging
import multiprocessing.util
import os
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Client, Listener
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import yaml

from rlinf.envs.robot_use.base import to_plain_dict
from rlinf.envs.robot_use.overlay import draw_coord_ruler
from rlinf.envs.robot_use.overlay import (
    encode_rgb_to_png_b64 as _encode_rgb_to_png_b64,
)
from rlinf.envs.robot_use.robodojo.tools import (
    DEFAULT_MAX_GRIPPER_WIDTH_CM,
    ROBODOJO_CAMERA_TO_NATIVE,
    ROBODOJO_CAMERAS,
    ROBODOJO_IMAGE_KEYS,
    build_robodojo_feedback,
    crop_robodojo_zoom,
    project_robodojo_pixel_to_3d,
    translate_tool_cmd_to_macro_action,
)

logger = logging.getLogger(__name__)

__all__ = [
    "UNSTABLE_RESET_ATTEMPTS",
    "CohortProcessError",
    "RoboDojoCohortProcess",
    "SubprocessCohortClient",
    "build_robodojo_runtime_env_vars",
    "build_robodojo_task_config",
    "create_curobo_configs",
    "encode_rgb_to_png_b64",
    "is_unstable_scene",
    "resolve_visible_gpu_selector",
]


class CohortProcessError(RuntimeError):
    """Raised when a RoboDojo cohort child process crashes, exits, or times out."""


def encode_rgb_to_png_b64(image: Any, *, compress_level: int = 1) -> str:
    """Losslessly encode an HxWx3 uint8 RGB array (or PIL Image) to base64 PNG."""
    return _encode_rgb_to_png_b64(image, compress_level=compress_level)


UNSTABLE_RESET_ATTEMPTS = 8

_AUTHKEY_ENV_VAR = "RLINF_ROBODOJO_COHORT_AUTHKEY"


def resolve_visible_gpu_selector(gpu_id: int) -> str:
    """Map logical ``gpu_id`` through parent ``CUDA_VISIBLE_DEVICES`` when set."""
    visible_raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible_raw:
        tokens = [tok.strip() for tok in visible_raw.split(",") if tok.strip()]
        if 0 <= int(gpu_id) < len(tokens):
            return tokens[int(gpu_id)]
    return str(int(gpu_id))


def is_unstable_scene(exc: BaseException) -> bool:
    """Return whether a bridge error is RoboDojo's layout settle failure."""
    return type(exc).__name__ == "UnStableError" or "UnStableError" in str(exc)


def _curobo_config_resolves(config: Path) -> bool:
    try:
        kinematics = yaml.safe_load(config.read_text())["robot_cfg"]["kinematics"]
        asset_root = kinematics["asset_root_path"]
        urdf_path = kinematics["urdf_path"]
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return False
    return os.path.isdir(asset_root) and os.path.isfile(urdf_path)


def create_curobo_configs(assets_path: str) -> None:
    """Ensure every robot's ``curobo.yml`` resolves against ``assets_path``.

    Skips unrelated directories without a cuRobo config/template, uses atomic
    ``os.replace`` (compatible with NFS/Lustre/FUSE), and tolerates read-only
    asset mounts when ``curobo.yml`` already exists because
    ``RLinf/RoboDojo@dev/cohort-runtime`` resolves ``${ASSETS_PATH}`` in memory.
    """
    robots_dir = Path(assets_path) / "Assets" / "Robots"
    if not robots_dir.is_dir():
        return
    for robot in sorted(robots_dir.iterdir()):
        if not robot.is_dir():
            continue
        config = robot / "curobo.yml"
        template = robot / "curobo_tmp.yml"
        if not config.is_file() and not template.is_file():
            continue
        if config.is_file() and _curobo_config_resolves(config):
            continue
        if not template.is_file():
            logger.warning(
                "RoboDojo robot %s has curobo.yml with unresolved paths and no "
                "curobo_tmp.yml template; relying on runtime path resolution.",
                robot,
            )
            continue
        content = template.read_text().replace("${ASSETS_PATH}", assets_path)
        temporary = config.with_name(f".{config.name}.{os.getpid()}.tmp")
        try:
            temporary.write_text(content)
            os.replace(temporary, config)
        except OSError as exc:
            with contextlib.suppress(OSError):
                if temporary.exists():
                    temporary.unlink()
            if config.is_file() and exc.errno in (
                errno.EROFS,
                errno.EACCES,
                errno.EPERM,
            ):
                logger.warning(
                    "Cannot rewrite %s on read-only mount (%s); relying on runtime "
                    "in-memory asset path resolution.",
                    config,
                    exc,
                )
                continue
            raise


def _sanitize_vulkan_icd_env(env: dict[str, str]) -> None:
    """Drop non-existent Vulkan ICD overrides injected by venv activate scripts.

    Some simulator venvs export ``VK_DRIVER_FILES`` / ``VK_ICD_FILENAMES``
    pointing to ``/etc/vulkan/icd.d/nvidia_icd.json`` even on hosts that install
    the NVIDIA ICD under ``/usr/share/vulkan/icd.d/nvidia_icd.json``. Leaving a
    stale path set causes Isaac Sim's headless RTX renderer to find zero Vulkan
    devices and fail camera capture.
    """
    for key in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES"):
        raw = env.get(key, "")
        if not raw:
            continue
        existing = [p for p in raw.split(os.pathsep) if p and os.path.isfile(p)]
        if existing:
            env[key] = os.pathsep.join(existing)
        else:
            env.pop(key, None)


def build_robodojo_runtime_env_vars(
    assets_path: str | None = None,
    *,
    cuda_visible_devices: str | None = None,
    cuda_mps_pipe_dir: str | None = None,
    source_root: str | None = None,
    curobo_cuda_graph: bool | None = None,
) -> dict[str, str]:
    """Build explicit environment overrides for a RoboDojo cohort child process.

    Intentionally omits parent ``PYTHONPATH``, ``ISAAC_PATH``, ``EXP_PATH``, and
    ``CARB_APP_PATH`` so ``IsolatedVenvProcess.build_env()`` preserves values
    configured by the target simulator venv's ``bin/activate`` script.
    """
    env_vars: dict[str, str] = {}
    if assets_path is not None:
        env_vars["ROBODOJO_ASSETS_ROOT"] = str(assets_path)
    if source_root is not None:
        env_vars["ROBODOJO_SOURCE_ROOT"] = str(source_root)
        env_vars["ROBODOJO_ROOT"] = str(source_root)
    if cuda_visible_devices is not None:
        env_vars["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    if cuda_mps_pipe_dir is not None:
        env_vars["CUDA_MPS_PIPE_DIRECTORY"] = str(cuda_mps_pipe_dir)
    if curobo_cuda_graph is not None:
        env_vars["ROBODOJO_CUROBO_CUDA_GRAPH"] = "1" if curobo_cuda_graph else "0"
    return env_vars


def build_robodojo_task_config(
    task_config: Any,
    *,
    enable_depth_tools: bool = True,
) -> dict[str, Any]:
    """Return a plain task_config dict aligned with depth-tool & lazy-planner settings."""
    resolved = to_plain_dict(task_config)
    depth_default = bool(enable_depth_tools)
    resolved.setdefault("include_depth", depth_default)
    resolved.setdefault("include_camera_calibration", depth_default)
    resolved.setdefault("include_vision_dict", depth_default)
    resolved.setdefault("lazy_planner", True)
    return resolved


class RoboDojoCohortProcess:
    """Own one in-process RoboDojo ``CohortEnv`` on a child process's main thread.

    Handles unified Robot-Use JSON tool-call translation (``move_to``, ``move_delta``,
    ``set_gripper``), worker-local RGB-D sensor caching for zero-step
    ``pixel_to_3d`` / ``zoom_crop`` queries, optional 0..1000 coordinate ruler
    overlays, structured proprioceptive feedback, and parallel PNG encoding.
    """

    _enable_zoom_crop: bool = True
    _warned_progress_score_error: bool = False

    def __init__(
        self,
        task_config: dict,
        num_envs: int,
        env_seeds: list[int] | None = None,
        *,
        enable_depth_tools: bool = True,
        enable_zoom_crop: bool = True,
        overlay_coord_ruler: bool = True,
        png_compress_level: int = 1,
    ):
        from robodojo_runtime.bridge import CohortEnv

        self._num_envs = int(num_envs)
        self._task_config = dict(task_config)
        self._enable_depth_tools = bool(enable_depth_tools)
        self._enable_zoom_crop = bool(enable_zoom_crop)
        self._overlay_coord_ruler = bool(overlay_coord_ruler)
        self._png_compress_level = int(png_compress_level)
        self._warned_progress_score_error = False

        self.cohort = CohortEnv(
            task_config=self._task_config,
            num_envs=self._num_envs,
            env_seeds=env_seeds,
            in_process=True,
        )
        self._png_executor = ThreadPoolExecutor(
            max_workers=min(8, max(2, self._num_envs)),
            thread_name_prefix="cohort-png",
        )
        self._init_slot_tracking()

    def _init_slot_tracking(self) -> None:
        n = self._num_envs
        self._step_limit = int(self._task_config.get("max_episode_steps") or 400)
        self._max_gripper_width_cm = DEFAULT_MAX_GRIPPER_WIDTH_CM
        self._slot_states: list[dict[str, dict[str, float]] | None] = [None] * n
        self._slot_gripper_cmds: list[dict[str, str]] = [
            {"left": "open", "right": "open"} for _ in range(n)
        ]
        self._slot_remaining_budget: list[int] = [self._step_limit] * n
        self._slot_done: list[bool] = [False] * n
        self._slot_cameras: list[tuple[str, ...]] = [ROBODOJO_CAMERAS] * n
        self._slot_rgb: list[dict[str, np.ndarray]] = [{} for _ in range(n)]
        self._slot_depth: list[dict[str, np.ndarray]] = [{} for _ in range(n)]
        self._slot_K: list[dict[str, np.ndarray]] = [{} for _ in range(n)]
        self._slot_T: list[dict[str, np.ndarray]] = [{} for _ in range(n)]
        self._env_origins: np.ndarray = np.zeros((n, 3), dtype=np.float64)

    def _sync_runtime_metadata(self) -> None:
        native = getattr(self.cohort, "_backend", None)
        if native is None:
            return
        controller = getattr(native, "_macro_controller", None)
        if controller is not None:
            step_lim = getattr(controller, "step_limit", None)
            if step_lim is not None and int(step_lim) > 0:
                self._step_limit = int(step_lim)
            robots = getattr(controller, "robots", None) or {}
            for robot in robots.values():
                scale = getattr(robot, "gripper_scale", None)
                if scale is not None and len(scale) >= 2:
                    span_cm = 100.0 * 2.0 * abs(float(scale[1]) - float(scale[0]))
                    if span_cm > 1.0:
                        self._max_gripper_width_cm = span_cm
                        break
        env = getattr(native, "env", None)
        found_origins = False
        if env is not None:
            for candidate in (
                getattr(getattr(env, "scene_manager", None), "env_origins", None),
                getattr(
                    getattr(getattr(env, "robot_manager", None), "scene", None),
                    "env_origins",
                    None,
                ),
                getattr(
                    getattr(getattr(env, "sim", None), "scene", None),
                    "env_origins",
                    None,
                ),
                getattr(env, "env_origins", None),
                getattr(getattr(env, "scene", None), "env_origins", None),
            ):
                if candidate is None:
                    continue
                try:
                    torch_mod = sys.modules.get("torch")
                    if torch_mod is not None and isinstance(
                        candidate, torch_mod.Tensor
                    ):
                        arr = np.asarray(
                            candidate.detach().cpu().numpy(), dtype=np.float64
                        )
                    else:
                        arr = np.asarray(candidate, dtype=np.float64)
                except (TypeError, ValueError):
                    continue
                if (
                    arr.ndim >= 2
                    and arr.shape[0] >= self._num_envs
                    and arr.shape[1] >= 3
                ):
                    self._env_origins = arr[: self._num_envs, :3].copy()
                    found_origins = True
                    break
        if not found_origins and self._num_envs > 1:
            logger.warning(
                "Could not locate env_origins on RoboDojo env (num_envs=%d); "
                "pixel_to_3d may be offset on slots > 0.",
                self._num_envs,
            )

    def _read_exact_quantities(self) -> list[dict[str, dict[str, float]] | None]:
        """Read unrounded exact robot quantities from BatchMotionController if available."""
        native = getattr(self.cohort, "_backend", None)
        controller = (
            getattr(native, "_macro_controller", None) if native is not None else None
        )
        read_batch = getattr(controller, "_read_state_batch_checked", None)
        if callable(read_batch):
            try:
                poses, fingers, nonfinite = read_batch(list(range(self._num_envs)))
                out: list[dict[str, dict[str, float]] | None] = []
                for i in range(self._num_envs):
                    if i in nonfinite:
                        out.append(self._slot_states[i])
                    else:
                        out.append(
                            controller.quantities(
                                {arm: poses[arm][i] for arm in controller.ARMS},
                                {
                                    arm: [float(x) for x in fingers[arm][i]]
                                    for arm in controller.ARMS
                                },
                            )
                        )
                return out
            except Exception:
                pass
        return list(self._slot_states)

    def _read_progress_scores(self) -> list[float]:
        """Read normalized ``[0.0, 1.0]`` milestone progress scores from RewardManager.

        Prefers the public ``RewardManager.get_score()`` API, which returns the
        cached success-gated ``_gated_score_lst`` evaluated during ``step_macro``
        without extra PhysX queries. Falls back to ``_score_for_env(i, 1.0)``
        (where the second argument is ``reward_val`` matching upstream
        ``get_score()``'s ungated fallback) only if ``get_score`` is absent.
        Tasks without ``get_score()`` stages naturally return ``0.0``.
        """
        scores = [0.0] * self._num_envs
        native = getattr(self.cohort, "_backend", None)
        env = getattr(native, "env", None) if native is not None else None
        rm = getattr(env, "reward_manager", None) if env is not None else None
        if rm is None:
            return scores
        get_score = getattr(rm, "get_score", None)
        if callable(get_score):
            try:
                raw_list = get_score()
            except Exception as exc:
                if not self._warned_progress_score_error:
                    self._warned_progress_score_error = True
                    logger.warning(
                        "Failed to read RoboDojo RewardManager.get_score(): %r; "
                        "reporting 0.0 progress_score.",
                        exc,
                    )
                return scores
            for i in range(min(self._num_envs, len(raw_list))):
                try:
                    raw = float(raw_list[i])
                except (TypeError, ValueError):
                    raw = 0.0
                if np.isfinite(raw):
                    scores[i] = min(max(raw / 100.0, 0.0), 1.0)
            return scores
        score_for_env = getattr(rm, "_score_for_env", None)
        if callable(score_for_env):
            for i in range(self._num_envs):
                try:
                    raw = float(score_for_env(i, 1.0))
                except Exception as exc:
                    if not self._warned_progress_score_error:
                        self._warned_progress_score_error = True
                        logger.warning(
                            "Failed to read RoboDojo RewardManager._score_for_env(): "
                            "%r; reporting 0.0 progress_score.",
                            exc,
                        )
                    raw = 0.0
                if np.isfinite(raw):
                    scores[i] = min(max(raw / 100.0, 0.0), 1.0)
        return scores

    def _capture_sensor_cache(self, results: list[dict[str, Any]]) -> None:
        """Cache clean RGB frames and depth/calibration per live slot inside this actor."""
        native = getattr(self.cohort, "_backend", None)
        obs_batch = (
            getattr(native, "_last_obs_batch", None) if native is not None else None
        )
        for slot_idx, item in enumerate(results):
            imgs = item.get("images")
            if not imgs or item.get("done"):
                continue
            obs = (
                obs_batch[slot_idx]
                if obs_batch is not None and slot_idx < len(obs_batch)
                else None
            )
            rgb_map: dict[str, np.ndarray] = {}
            cam_order: list[str] = []
            if isinstance(obs, dict):
                for img_key, alias in ROBODOJO_IMAGE_KEYS:
                    if obs.get(img_key) is not None:
                        rgb_map[alias] = np.ascontiguousarray(
                            obs[img_key], dtype=np.uint8
                        )
                        cam_order.append(alias)
            if len(cam_order) != len(imgs):
                cam_order = list(ROBODOJO_CAMERAS[: len(imgs)])
                rgb_map = {
                    alias: np.ascontiguousarray(img, dtype=np.uint8)
                    for alias, img in zip(cam_order, imgs)
                }
            self._slot_cameras[slot_idx] = tuple(cam_order)
            self._slot_rgb[slot_idx] = rgb_map

            if self._enable_depth_tools and isinstance(obs, dict):
                vision = obs.get("vision") or {}
                depth_map: dict[str, np.ndarray] = {}
                k_map: dict[str, np.ndarray] = {}
                t_map: dict[str, np.ndarray] = {}
                for alias in cam_order:
                    native_cam = ROBODOJO_CAMERA_TO_NATIVE.get(alias)
                    cam_data = vision.get(native_cam) if native_cam else None
                    if not isinstance(cam_data, dict):
                        continue
                    depth = cam_data.get("depth")
                    k_mat = cam_data.get("intrinsic_matrix")
                    t_mat = cam_data.get("extrinsic_matrix")
                    if depth is not None and k_mat is not None and t_mat is not None:
                        depth_map[alias] = np.asarray(depth, dtype=np.float64)
                        k_map[alias] = np.asarray(k_mat, dtype=np.float64)
                        t_map[alias] = np.asarray(t_mat, dtype=np.float64)
                self._slot_depth[slot_idx] = depth_map
                self._slot_K[slot_idx] = k_map
                self._slot_T[slot_idx] = t_map

    def _encode_results_in_actor(
        self,
        results: list[dict[str, Any]],
        compress_level: int,
        *,
        overlay_coord_ruler: bool | None = None,
    ) -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        use_ruler = (
            self._overlay_coord_ruler
            if overlay_coord_ruler is None
            else bool(overlay_coord_ruler)
        )
        tasks: list[tuple[int, int, Any]] = []
        for slot_idx, item in enumerate(results):
            imgs = item.get("images")
            if imgs:
                for img_idx, img in enumerate(imgs):
                    tasks.append((slot_idx, img_idx, img))

        def _render_and_encode(img: Any) -> str:
            frame = draw_coord_ruler(img) if use_ruler else img
            return encode_rgb_to_png_b64(frame, compress_level=compress_level)

        encoded_map: dict[tuple[int, int], str] = {}
        if tasks:
            futs = [
                (s_i, im_i, self._png_executor.submit(_render_and_encode, img))
                for s_i, im_i, img in tasks
            ]
            for s_i, im_i, fut in futs:
                encoded_map[(s_i, im_i)] = fut.result()
        encode_s = time.perf_counter() - t0
        for slot_idx, item in enumerate(results):
            imgs = item.pop("images", None)
            if imgs:
                item["image_data"] = [
                    encoded_map[(slot_idx, im_i)] for im_i in range(len(imgs))
                ]
            else:
                item["image_data"] = None
            timing = dict(item.get("timing") or {})
            timing["encode_s"] = encode_s
            item["timing"] = timing
        return results

    def ready(self) -> bool:
        """Confirm construction without touching the scene."""
        return True

    def check_seeds(self, seeds: list[int]) -> list[bool]:
        """Check saved-layout readability against the native inventory."""
        return list(self.cohort.check_seeds(seeds))

    def reset_macro(
        self,
        env_seeds: list[int] | None = None,
        *,
        encode_png_compress_level: int | None = None,
        overlay_coord_ruler: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Reset all slots in this cohort and return initial Robot-Use tool observations."""
        results = self.cohort.reset_macro(env_seeds=env_seeds)
        self._sync_runtime_metadata()
        self._capture_sensor_cache(results)
        for slot_idx, item in enumerate(results):
            self._slot_states[slot_idx] = item.get("state")
            self._slot_gripper_cmds[slot_idx] = {"left": "open", "right": "open"}
            self._slot_remaining_budget[slot_idx] = self._step_limit
            self._slot_done[slot_idx] = bool(item.get("done", False))
            item["native_budget"] = self._step_limit
            item["budget_left_pct"] = 100
            item["cameras"] = list(self._slot_cameras[slot_idx])
        compress = (
            self._png_compress_level
            if encode_png_compress_level is None
            else int(encode_png_compress_level)
        )
        if encode_png_compress_level is not None:
            return self._encode_results_in_actor(
                results, compress, overlay_coord_ruler=overlay_coord_ruler
            )
        return results

    def step_macro(
        self,
        actions: list[dict[str, Any] | None],
        *,
        encode_png_compress_level: int | None = None,
        overlay_coord_ruler: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Execute one Robot-Use motion command (or raw macro delta) per active slot."""
        if len(actions) != self._num_envs:
            raise ValueError(f"Expected {self._num_envs} commands, got {len(actions)}")
        prev_states = list(self._slot_states)
        exact_states = self._read_exact_quantities()
        macro_actions: list[dict[str, dict[str, float]] | None] = []
        next_gripper_cmds: list[dict[str, str]] = [
            dict(cmds) for cmds in self._slot_gripper_cmds
        ]
        for slot_idx, cmd in enumerate(actions):
            if cmd is None or self._slot_done[slot_idx]:
                macro_actions.append(None)
                continue
            ref_state = exact_states[slot_idx] or prev_states[slot_idx]
            if ref_state is None:
                macro_actions.append(None)
                continue
            macro, updated_gcmds = translate_tool_cmd_to_macro_action(
                cmd, ref_state, self._slot_gripper_cmds[slot_idx]
            )
            macro_actions.append(macro)
            next_gripper_cmds[slot_idx] = updated_gcmds

        results = self.cohort.step_macro(macro_actions)
        self._capture_sensor_cache(results)
        progress_scores = self._read_progress_scores()

        for slot_idx, item in enumerate(results):
            if macro_actions[slot_idx] is None:
                continue
            native_steps = int(item.get("native_steps", 0))
            self._slot_remaining_budget[slot_idx] = max(
                self._slot_remaining_budget[slot_idx] - native_steps, 0
            )
            budget_left_pct = int(
                round(
                    100.0
                    * self._slot_remaining_budget[slot_idx]
                    / max(self._step_limit, 1)
                )
            )
            self._slot_gripper_cmds[slot_idx] = next_gripper_cmds[slot_idx]
            curr_state = item.get("state")
            self._slot_states[slot_idx] = curr_state
            self._slot_done[slot_idx] = bool(item.get("done", False))
            item["remaining_native_budget"] = self._slot_remaining_budget[slot_idx]
            item["budget_left_pct"] = budget_left_pct
            item["cameras"] = list(self._slot_cameras[slot_idx])
            p_score = float(progress_scores[slot_idx])
            item["progress_score"] = p_score
            item["task_score"] = float(p_score * 100.0)
            item["feedback"] = build_robodojo_feedback(
                outcome=str(item.get("outcome") or "stopped"),
                prev_state=prev_states[slot_idx],
                curr_state=curr_state,
                gripper_cmds=self._slot_gripper_cmds[slot_idx],
                budget_left_pct=budget_left_pct,
                max_width_cm=self._max_gripper_width_cm,
            )

        compress = (
            self._png_compress_level
            if encode_png_compress_level is None
            else int(encode_png_compress_level)
        )
        if encode_png_compress_level is not None:
            return self._encode_results_in_actor(
                results, compress, overlay_coord_ruler=overlay_coord_ruler
            )
        return results

    def query_slot(self, slot: int, request: dict[str, Any]) -> dict[str, Any]:
        """Execute a zero-step read-only sensor query on one cohort slot."""
        idx = int(slot)
        if idx < 0 or idx >= self._num_envs:
            return {"error": f"invalid cohort slot {idx}"}
        if self._slot_done[idx]:
            return {"error": "episode_closed"}

        tool = str(request.get("tool", "")).strip()
        if tool == "pixel_to_3d":
            if not self._enable_depth_tools:
                return {"error": "depth_tools_disabled"}
            return project_robodojo_pixel_to_3d(
                list(request.get("points") or []),
                depth_maps=self._slot_depth[idx],
                cam_K=self._slot_K[idx],
                cam_T_world_from_cam=self._slot_T[idx],
                env_origin=self._env_origins[idx],
                last_state=self._slot_states[idx],
            )
        if tool == "zoom_crop":
            if not self._enable_zoom_crop:
                return {"error": "zoom_crop_disabled"}
            return crop_robodojo_zoom(
                request,
                rgb_maps=self._slot_rgb[idx],
                encode_fn=lambda img: encode_rgb_to_png_b64(
                    img, compress_level=self._png_compress_level
                ),
                overlay_coord_ruler=self._overlay_coord_ruler,
            )
        return {"error": f"unsupported query tool {tool!r}"}

    def close(self, clear_cache: bool = True) -> None:
        """Release simulator resources owned by this cohort."""
        try:
            self._png_executor.shutdown(wait=False)
        finally:
            self.cohort.close(clear_cache)


class SubprocessCohortClient:
    """Host-side synchronous proxy for one ``RoboDojoCohortProcess`` child process.

    Communicates over a private ``AF_UNIX`` :class:`multiprocessing.connection`
    socket so Isaac Sim / Omniverse Kit stdout/stderr logs never interfere with
    IPC frames. Uses a two-lock hierarchy (``_rpc_lock`` serializes RPCs while
    ``_state_lock`` is a short leaf lock) so :meth:`close` terminates a hung
    child process immediately without blocking behind an in-flight ``_call()``.
    """

    _SIGUSR1_FLUSH_WAIT_S = 0.3
    _closed: bool = False
    _closing: bool = False
    _in_rpc: bool = False

    def __init__(
        self,
        *,
        task_config: dict[str, Any],
        num_envs: int,
        env_seeds: list[int] | None = None,
        enable_depth_tools: bool = True,
        enable_zoom_crop: bool = True,
        overlay_coord_ruler: bool = True,
        png_compress_level: int = 1,
        env_vars: dict[str, str] | None = None,
        python_executable: str | None = None,
        startup_timeout_s: float = 300.0,
        request_timeout_s: float = 300.0,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._task_name = str(task_config.get("task_name", ""))
        self._startup_timeout_s = float(startup_timeout_s)
        self._request_timeout_s = float(request_timeout_s)
        self._warmed_up = False
        self._rpc_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._closed = False
        self._closing = False
        self._in_rpc = False
        self._proc: subprocess.Popen[bytes] | None = None
        self._conn: Any = None
        sock_name = f"rd_cohort_{os.getpid()}_{uuid4().hex[:8]}.sock"
        sock_path = Path(tempfile.gettempdir()) / sock_name
        # AF_UNIX sun_path is capped at 104/108 bytes on macOS/Linux; fall back
        # to /tmp when TMPDIR points into a long cluster scratch path.
        if len(str(sock_path).encode("utf-8")) >= 100 and Path("/tmp").is_dir():
            sock_path = Path("/tmp") / sock_name
        self._sock_path = sock_path
        self._live_handles: list[Any] = [None, None, self._sock_path]
        # Reap the isolated child process group on GC or interpreter exit even
        # if close() is never called explicitly.
        self._exit_finalizer = multiprocessing.util.Finalize(
            self,
            self._finalize_child_handles,
            args=(self._state_lock, self._live_handles),
            exitpriority=0,
        )
        authkey_hex = secrets.token_hex(16)
        authkey = bytes.fromhex(authkey_hex)

        listener: Listener | None = None
        try:
            listener = Listener(
                address=str(self._sock_path),
                family="AF_UNIX",
                authkey=authkey,
            )
            # Set socket timeout so we can poll child exit while waiting for connect.
            raw_sock = getattr(getattr(listener, "_listener", None), "_socket", None)
            if raw_sock is not None:
                raw_sock.settimeout(0.2)

            py_exe = str(python_executable or sys.executable)
            from rlinf.envs.serving.process import IsolatedVenvProcess

            child_env = IsolatedVenvProcess.build_env(
                python_executable, manifest_env_vars=env_vars
            )
            child_env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
            _sanitize_vulkan_icd_env(child_env)
            child_env[_AUTHKEY_ENV_VAR] = authkey_hex

            proc = subprocess.Popen(
                [
                    py_exe,
                    "-m",
                    "rlinf.envs.robot_use.robodojo.process",
                    "--socket",
                    str(self._sock_path),
                    "--parent-pid",
                    str(os.getpid()),
                ],
                env=child_env,
                start_new_session=True,
            )
            with self._state_lock:
                self._proc = proc
                self._live_handles[1] = proc

            deadline = time.monotonic() + float(startup_timeout_s)
            conn = None
            while conn is None:
                if stop_event is not None and stop_event.is_set():
                    raise CohortProcessError(
                        "RoboDojo cohort startup aborted by pool stop"
                    )
                rc = self._proc.poll()
                if rc is not None:
                    raise CohortProcessError(
                        f"RoboDojo cohort child exited during startup with code {rc}"
                    )
                if time.monotonic() > deadline:
                    raise CohortProcessError(
                        f"RoboDojo cohort child did not connect within {startup_timeout_s:.1f}s"
                    )
                try:
                    conn = listener.accept()
                except socket.timeout:
                    continue
            with self._state_lock:
                self._conn = conn
                self._live_handles[0] = conn
            self._conn.send(
                (
                    "init",
                    {
                        "task_config": dict(task_config),
                        "num_envs": int(num_envs),
                        "env_seeds": list(env_seeds) if env_seeds is not None else None,
                        "enable_depth_tools": bool(enable_depth_tools),
                        "enable_zoom_crop": bool(enable_zoom_crop),
                        "overlay_coord_ruler": bool(overlay_coord_ruler),
                        "png_compress_level": int(png_compress_level),
                    },
                )
            )
            while True:
                if stop_event is not None and stop_event.is_set():
                    raise CohortProcessError(
                        "RoboDojo cohort init aborted by pool stop"
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    self._dump_hung_child_tracebacks(
                        self._proc, "init()", startup_timeout_s
                    )
                    raise CohortProcessError(
                        f"RoboDojo cohort child init timed out after {startup_timeout_s:.1f}s"
                    )
                if self._conn.poll(min(0.2, remaining)):
                    break
                rc = self._proc.poll()
                if rc is not None:
                    raise CohortProcessError(
                        f"RoboDojo cohort child exited during init with code {rc}"
                    )
            status, payload = self._conn.recv()
            if status != "ok":
                raise CohortProcessError(f"RoboDojo cohort init failed: {payload}")
        except BaseException:
            self.close(False)
            raise
        finally:
            if listener is not None:
                with contextlib.suppress(Exception):
                    listener.close()
            with contextlib.suppress(OSError):
                if self._sock_path.exists():
                    self._sock_path.unlink()

    def _dump_hung_child_tracebacks(
        self,
        proc: subprocess.Popen[bytes] | None,
        phase: str,
        timeout_s: float,
    ) -> None:
        """Ask a timed-out cohort child to dump all-thread tracebacks via SIGUSR1."""
        if proc is None or proc.poll() is not None:
            return
        task_name = self._task_name or "unknown"
        sigusr1 = getattr(signal, "SIGUSR1", None)
        if sigusr1 is None:
            logger.warning(
                "RoboDojo cohort process pid=%s (task=%s) timed out after %.1fs "
                "during %s.",
                proc.pid,
                task_name,
                timeout_s,
                phase,
            )
            return
        logger.warning(
            "RoboDojo cohort process pid=%s (task=%s) timed out after %.1fs "
            "during %s; requesting SIGUSR1 traceback dump before kill.",
            proc.pid,
            task_name,
            timeout_s,
            phase,
        )
        try:
            proc.send_signal(sigusr1)
        except OSError:
            return
        flush_wait_s = float(self._SIGUSR1_FLUSH_WAIT_S)
        if flush_wait_s > 0.0:
            time.sleep(flush_wait_s)

    def _detach_handles(self) -> tuple[Any, subprocess.Popen[bytes] | None]:
        with self._state_lock:
            conn = self._conn
            proc = self._proc
            self._conn = None
            self._proc = None
            live = getattr(self, "_live_handles", None)
            if live is not None:
                live[0] = None
                live[1] = None
            self._closed = True
        return conn, proc

    @classmethod
    def _finalize_child_handles(
        cls,
        state_lock: threading.Lock,
        live_handles: list[Any],
    ) -> None:
        with state_lock:
            conn = live_handles[0]
            proc = live_handles[1]
            sock_path = live_handles[2]
            live_handles[0] = None
            live_handles[1] = None
        cls._terminate_handles(conn, proc, sock_path)

    @staticmethod
    def _terminate_proc(
        proc: subprocess.Popen[bytes] | None,
        sock_path: Path,
    ) -> None:
        from rlinf.envs.sandbox.base import ProcessGroupMixin

        if proc is not None:
            pid = proc.pid
            try:
                if proc.poll() is None:
                    try:
                        os.killpg(pid, signal.SIGTERM)
                    except OSError:
                        proc.terminate()
                    proc.wait(timeout=5.0)
            except Exception:
                with contextlib.suppress(Exception):
                    ProcessGroupMixin.terminate_pgid(pid)
                    proc.wait(timeout=2.0)
            # Unconditionally reap surviving grandchildren left in the child's
            # session even if the direct child process already exited.
            ProcessGroupMixin.terminate_pgid(pid)
        with contextlib.suppress(OSError):
            if sock_path.exists():
                sock_path.unlink()

    @classmethod
    def _terminate_handles(
        cls,
        conn: Any,
        proc: subprocess.Popen[bytes] | None,
        sock_path: Path,
    ) -> None:
        # Always terminate the child process first before closing conn so peer
        # EOF unblocks cleanly and no live fd is closed out from under an RPC.
        cls._terminate_proc(proc, sock_path)
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()

    def _call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        with self._rpc_lock:
            with self._state_lock:
                if self._closed or self._conn is None:
                    raise CohortProcessError("RoboDojo cohort process is closed")
                self._in_rpc = True
                conn = self._conn
                proc = self._proc
            try:
                if proc is not None and proc.poll() is not None:
                    rc = proc.returncode
                    c, p = self._detach_handles()
                    self._terminate_handles(c, p, self._sock_path)
                    raise CohortProcessError(
                        f"RoboDojo cohort process exited unexpectedly (code={rc})"
                    )
                is_cold_reset = method == "reset_macro" and not self._warmed_up
                timeout_s = (
                    max(self._request_timeout_s, self._startup_timeout_s)
                    if is_cold_reset
                    else self._request_timeout_s
                )
                phase = f"{method}()[cold]" if is_cold_reset else f"{method}()"
                try:
                    conn.send((method, args, kwargs))
                    if not conn.poll(timeout_s):
                        with self._state_lock:
                            still_open = not self._closed
                        if still_open:
                            self._dump_hung_child_tracebacks(proc, phase, timeout_s)
                        c, p = self._detach_handles()
                        self._terminate_handles(c, p, self._sock_path)
                        raise CohortProcessError(
                            f"RoboDojo cohort process timed out after "
                            f"{timeout_s:.1f}s during {phase}"
                        )
                    status, payload = conn.recv()
                except CohortProcessError:
                    raise
                except (EOFError, BrokenPipeError, OSError, ValueError) as exc:
                    c, p = self._detach_handles()
                    self._terminate_handles(c, p, self._sock_path)
                    raise CohortProcessError(
                        f"RoboDojo cohort process IPC failed during {method}(): {exc}"
                    ) from exc
            finally:
                with self._state_lock:
                    self._in_rpc = False
                    close_conn_now = self._closed and self._conn is not None
                    stale_conn = self._conn if close_conn_now else None
                    if close_conn_now:
                        self._conn = None
                if stale_conn is not None:
                    with contextlib.suppress(Exception):
                        stale_conn.close()
            if status == "ok":
                if method == "reset_macro":
                    self._warmed_up = True
                return payload
            exc_type, msg = payload
            if exc_type == "UnStableError":
                raise RuntimeError(f"UnStableError: {msg}")
            raise RuntimeError(f"{exc_type}: {msg}")

    def ready(self) -> bool:
        return bool(self._call("ready"))

    def reset_macro(
        self,
        env_seeds: list[int] | None = None,
        *,
        encode_png_compress_level: int | None = None,
        overlay_coord_ruler: bool | None = None,
    ) -> list[dict[str, Any]]:
        return self._call(
            "reset_macro",
            env_seeds,
            encode_png_compress_level=encode_png_compress_level,
            overlay_coord_ruler=overlay_coord_ruler,
        )

    def step_macro(
        self,
        actions: list[dict[str, Any] | None],
        *,
        encode_png_compress_level: int | None = None,
        overlay_coord_ruler: bool | None = None,
    ) -> list[dict[str, Any]]:
        return self._call(
            "step_macro",
            actions,
            encode_png_compress_level=encode_png_compress_level,
            overlay_coord_ruler=overlay_coord_ruler,
        )

    def query_slot(self, slot: int, request: dict[str, Any]) -> dict[str, Any]:
        return self._call("query_slot", int(slot), request)

    def close(self, clear_cache: bool = False) -> None:
        """Close the child process immediately, even if another thread is blocked in ``_call()``."""
        acquired_rpc = self._rpc_lock.acquire(blocking=False)
        try:
            if acquired_rpc:
                with self._state_lock:
                    if self._closed and self._proc is None and self._conn is None:
                        return
                    self._closing = True
                    self._closed = True
                    conn = self._conn
                    proc = self._proc
                if conn is not None and proc is not None and proc.poll() is None:
                    with contextlib.suppress(Exception):
                        conn.send(("close", (bool(clear_cache),), {}))
                        if conn.poll(5.0):
                            conn.recv()
                c, p = self._detach_handles()
                self._terminate_handles(c, p, self._sock_path)
            else:
                with self._state_lock:
                    # Another close() already owns shutdown (e.g., graceful RPC);
                    # do not force-kill out from under it.
                    if self._closing:
                        return
                    self._closing = True
                    self._closed = True
                    proc = self._proc
                    self._proc = None
                    live = getattr(self, "_live_handles", None)
                    if live is not None:
                        live[1] = None
                    # If _call() has already exited its IPC finally block while
                    # still holding _rpc_lock to return, close() owns _conn.
                    conn = None if self._in_rpc else self._conn
                    if not self._in_rpc:
                        self._conn = None
                        if live is not None:
                            live[0] = None
                # Terminate the child process first so peer EOF unblocks any
                # active _call() thread, then close conn if close() took ownership.
                self._terminate_handles(conn, proc, self._sock_path)
        finally:
            if acquired_rpc:
                self._rpc_lock.release()
                finalizer = getattr(self, "_exit_finalizer", None)
                if finalizer is not None:
                    finalizer.cancel()


def _register_hang_dump_signal_handler() -> None:
    """Enable faulthandler and bind SIGUSR1 to dump all-thread tracebacks on hang."""
    target = sys.__stderr__ if sys.__stderr__ is not None else sys.stderr
    with contextlib.suppress(OSError, RuntimeError, ValueError, AttributeError):
        faulthandler.enable(file=target, all_threads=True)
    sigusr1 = getattr(signal, "SIGUSR1", None)
    if sigusr1 is not None:
        with contextlib.suppress(OSError, RuntimeError, ValueError, AttributeError):
            faulthandler.register(sigusr1, file=target, all_threads=True, chain=False)


def _worker_main(socket_path: str, parent_pid: int | None = None) -> None:
    """Main-thread IPC loop for one ``RoboDojoCohortProcess`` child worker."""
    _register_hang_dump_signal_handler()
    parent_watch: threading.Event | None = None
    if parent_pid is not None:
        from rlinf.envs.sandbox.base import ProcessGroupMixin

        parent_watch = ProcessGroupMixin.watch_parent_death(parent_pid, kill_group=True)
        if parent_watch is None:
            return
    authkey_hex = os.environ.pop(_AUTHKEY_ENV_VAR, "")
    if not authkey_hex:
        raise RuntimeError(f"Missing {_AUTHKEY_ENV_VAR} for cohort worker")
    conn = Client(socket_path, family="AF_UNIX", authkey=bytes.fromhex(authkey_hex))
    worker: RoboDojoCohortProcess | None = None
    try:
        msg = conn.recv()
        if not isinstance(msg, tuple) or len(msg) != 2 or msg[0] != "init":
            conn.send(("err", f"Expected init message, got {msg!r}"))
            return
        init_kw = dict(msg[1])
        try:
            worker = RoboDojoCohortProcess(**init_kw)
            # Re-register after Isaac Sim / Kit init in case it overwrote SIGUSR1.
            _register_hang_dump_signal_handler()
            conn.send(("ok", True))
        except Exception as exc:
            conn.send(("err", f"{type(exc).__name__}: {exc}"))
            return

        while True:
            try:
                req = conn.recv()
            except EOFError:
                break
            method, args, kwargs = req
            if method == "close":
                try:
                    worker.close(*args, **kwargs)
                    conn.send(("ok", True))
                except Exception as exc:
                    conn.send(("err", (type(exc).__name__, str(exc))))
                worker = None
                break
            fn = getattr(worker, method, None)
            if not callable(fn):
                conn.send(("err", ("AttributeError", f"Unknown method {method!r}")))
                continue
            try:
                result = fn(*args, **kwargs)
                conn.send(("ok", result))
            except Exception as exc:
                conn.send(("err", (type(exc).__name__, str(exc))))
    finally:
        if parent_watch is not None:
            parent_watch.set()
        if worker is not None:
            with contextlib.suppress(Exception):
                worker.close(False)
        with contextlib.suppress(Exception):
            conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RLinf RoboDojo cohort worker")
    parser.add_argument("--socket", required=True, help="AF_UNIX IPC socket path")
    parser.add_argument(
        "--parent-pid",
        type=int,
        default=None,
        help="Parent PID to watch; terminate process group if parent dies.",
    )
    parsed = parser.parse_args()
    _worker_main(parsed.socket, parent_pid=parsed.parent_pid)
