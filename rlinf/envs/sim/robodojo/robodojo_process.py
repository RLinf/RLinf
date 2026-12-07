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

"""Ray actors and runtime helpers for RoboDojo cohort simulator processes."""

from __future__ import annotations

import base64
import io
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import ray
import yaml
from omegaconf import DictConfig, OmegaConf

__all__ = [
    "UNSTABLE_RESET_ATTEMPTS",
    "RoboDojoCohortProcess",
    "build_robodojo_runtime_env_vars",
    "build_robodojo_task_config",
    "create_curobo_configs",
    "encode_rgb_to_png_b64",
    "is_unstable_scene",
]


def encode_rgb_to_png_b64(image: Any, *, compress_level: int = 1) -> str:
    """Losslessly encode an HxWx3 uint8 RGB array (or PIL Image) to base64 PNG."""
    from PIL import Image

    if isinstance(image, Image.Image):
        pil_img = image if image.mode == "RGB" else image.convert("RGB")
    else:
        arr = np.asarray(image)
        pil_img = Image.fromarray(arr)
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", compress_level=compress_level)
    return base64.b64encode(buf.getvalue()).decode("ascii")


UNSTABLE_RESET_ATTEMPTS = 8

_PASSTHROUGH_ENV_VARS = (
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "PYTHONPATH",
    "ROBODOJO_ASSETS_ROOT",
    "OMNI_KIT_ACCEPT_EULA",
    "ISAAC_PATH",
    "EXP_PATH",
    "CARB_APP_PATH",
)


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
    """Ensure every robot's ``curobo.yml`` resolves against ``assets_path``."""
    robots_dir = Path(assets_path) / "Assets" / "Robots"
    if not robots_dir.is_dir():
        return
    for robot in sorted(robots_dir.iterdir()):
        if not robot.is_dir():
            continue
        config = robot / "curobo.yml"
        if config.is_file() and _curobo_config_resolves(config):
            continue
        template = robot / "curobo_tmp.yml"
        if not template.is_file():
            raise FileNotFoundError(
                f"{robot} has no usable curobo.yml and no curobo_tmp.yml "
                "template; the RoboDojo runtime cannot build its motion planner."
            )
        content = template.read_text().replace("${ASSETS_PATH}", assets_path)
        temporary = config.with_name(f".{config.name}.{os.getpid()}.tmp")
        temporary.write_text(content)
        if config.exists():
            os.replace(temporary, config)
        else:
            try:
                os.link(temporary, config)
            except FileExistsError:
                pass
            finally:
                temporary.unlink()


def build_robodojo_runtime_env_vars(
    assets_path: str | None = None,
    *,
    cuda_visible_devices: str | None = None,
    cuda_mps_pipe_dir: str | None = None,
    pythonpath: str | None = None,
) -> dict[str, str]:
    """Build ``runtime_env['env_vars']`` for a RoboDojo Ray cohort actor."""
    env_vars = {
        key: os.environ[key] for key in _PASSTHROUGH_ENV_VARS if key in os.environ
    }
    if assets_path is not None:
        env_vars["ROBODOJO_ASSETS_ROOT"] = str(assets_path)
    if cuda_visible_devices is not None:
        env_vars["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    if cuda_mps_pipe_dir is not None:
        env_vars["CUDA_MPS_PIPE_DIRECTORY"] = str(cuda_mps_pipe_dir)
    if pythonpath is not None:
        env_vars["PYTHONPATH"] = str(pythonpath)
    env_vars.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    env_vars["RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"] = "1"
    return env_vars


def build_robodojo_task_config(task_config: dict | DictConfig) -> dict[str, Any]:
    """Return a plain task_config dict with RLinf's lean simulator defaults."""
    resolved = (
        OmegaConf.to_container(task_config, resolve=True)
        if isinstance(task_config, DictConfig)
        else dict(task_config)
    )
    resolved.setdefault("include_depth", False)
    resolved.setdefault("include_camera_calibration", False)
    resolved.setdefault("include_vision_dict", False)
    resolved.setdefault("lazy_planner", True)
    return resolved


@ray.remote(
    num_cpus=0, num_gpus=0, max_concurrency=1, max_restarts=0, max_task_retries=0
)
class RoboDojoCohortProcess:
    """Own one in-process RoboDojo ``CohortEnv`` on a synchronous Ray actor's main thread."""

    def __init__(
        self,
        task_config: dict,
        num_envs: int,
        env_seeds: list[int] | None = None,
    ):
        from robodojo_runtime.bridge import CohortEnv

        self.cohort = CohortEnv(
            task_config=task_config,
            num_envs=num_envs,
            env_seeds=env_seeds,
            in_process=True,
        )
        self._png_executor = ThreadPoolExecutor(
            max_workers=min(8, max(2, int(num_envs))),
            thread_name_prefix="cohort-png",
        )

    def _encode_results_in_actor(
        self, results: list[dict], compress_level: int
    ) -> list[dict]:
        t0 = time.perf_counter()
        tasks: list[tuple[int, int, Any]] = []
        for slot_idx, item in enumerate(results):
            imgs = item.get("images")
            if imgs:
                for img_idx, img in enumerate(imgs):
                    tasks.append((slot_idx, img_idx, img))
        encoded_map: dict[tuple[int, int], str] = {}
        if tasks:
            futs = [
                (
                    s_i,
                    im_i,
                    self._png_executor.submit(
                        encode_rgb_to_png_b64, img, compress_level=compress_level
                    ),
                )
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

    def ready(self) -> None:
        """Confirm construction without touching the scene."""

    def reset_macro(
        self,
        env_seeds: list[int] | None = None,
        *,
        encode_png_compress_level: int | None = None,
    ) -> list[dict]:
        """Reset all slots in this cohort and return initial PEAR macro observations."""
        results = self.cohort.reset_macro(env_seeds=env_seeds)
        if encode_png_compress_level is not None:
            return self._encode_results_in_actor(results, encode_png_compress_level)
        return results

    def step_macro(
        self,
        actions: list[dict[str, dict[str, float]] | None],
        *,
        encode_png_compress_level: int | None = None,
    ) -> list[dict]:
        """Execute one PEAR macro action per active slot in this cohort."""
        results = self.cohort.step_macro(actions)
        if encode_png_compress_level is not None:
            return self._encode_results_in_actor(results, encode_png_compress_level)
        return results

    def close(self, clear_cache: bool = True) -> None:
        """Release simulator resources owned by this cohort."""
        try:
            self._png_executor.shutdown(wait=False)
        finally:
            self.cohort.close(clear_cache)
