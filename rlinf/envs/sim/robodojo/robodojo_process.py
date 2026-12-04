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

"""Ray actors and runtime helpers for RoboDojo simulator processes.

``RoboDojoCohortProcess`` owns one in-process ``CohortEnv`` (a single Isaac Sim
Kit instance with ``num_envs`` vectorized slots) on its main thread so both
synchronous VLA environments (``RoboDojoEnv``) and asynchronous agentic tool
workers can schedule cohorts independently without cross-cohort barriers.
``RoboDojoProcess`` preserves the legacy ``VectorEnv`` bridge for single-slot
(``cohort_size == 1``) configurations.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import ray
import yaml
from omegaconf import DictConfig, OmegaConf

__all__ = [
    "UNSTABLE_RESET_ATTEMPTS",
    "RoboDojoCohortProcess",
    "RoboDojoProcess",
    "build_robodojo_runtime_env_vars",
    "build_robodojo_task_config",
    "create_curobo_configs",
    "failed_reset_indices",
    "is_unstable_scene",
]

# Saved layouts occasionally fail RoboDojo's settle check: an object drifts past
# its 4 cm / 5 degree threshold, differently on each replay of the same layout.
# The official evaluator abandons such a layout and continues; here the reset is
# retried instead, otherwise UnStableError reaches the worker and ends the run.
UNSTABLE_RESET_ATTEMPTS = 8

_PASSTHROUGH_ENV_VARS = (
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "ROBODOJO_ASSETS_ROOT",
    "OMNI_KIT_ACCEPT_EULA",
    "ISAAC_PATH",
    "EXP_PATH",
    "CARB_APP_PATH",
)


def is_unstable_scene(exc: BaseException) -> bool:
    """Return whether a bridge error is RoboDojo's layout settle failure.

    An in-process slot raises ``UnStableError`` directly; a remote worker
    re-raises it as a ``RuntimeError`` containing the traceback text.
    """
    return type(exc).__name__ == "UnStableError" or "UnStableError" in str(exc)


def failed_reset_indices(exc: BaseException) -> list[int] | None:
    """Extract failing slot indices from a bridge ``PartialResetError`` or Ray wrapper."""
    for candidate in (exc, getattr(exc, "cause", None), exc.__cause__):
        indices = getattr(candidate, "failed_indices", None)
        if indices:
            return list(indices)
    return None


def _curobo_config_resolves(config: Path) -> bool:
    """Return whether a curobo config's asset root and URDF exist on this machine."""
    try:
        kinematics = yaml.safe_load(config.read_text())["robot_cfg"]["kinematics"]
        asset_root = kinematics["asset_root_path"]
        urdf_path = kinematics["urdf_path"]
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return False
    return os.path.isdir(asset_root) and os.path.isfile(urdf_path)


def create_curobo_configs(assets_path: str) -> None:
    """Ensure every robot's ``curobo.yml`` resolves against ``assets_path``.

    The dataset ships ``curobo_tmp.yml`` templates whose ``${ASSETS_PATH}``
    placeholder the runtime does not expand. Render missing or stale files
    atomically while preserving valid existing files.
    """
    for robot in sorted((Path(assets_path) / "Assets" / "Robots").iterdir()):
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


def build_robodojo_runtime_env_vars(assets_path: str | None = None) -> dict[str, str]:
    """Build the ``runtime_env['env_vars']`` mapping for a RoboDojo Ray actor."""
    env_vars = {
        key: os.environ[key] for key in _PASSTHROUGH_ENV_VARS if key in os.environ
    }
    if assets_path is not None:
        env_vars["ROBODOJO_ASSETS_ROOT"] = str(assets_path)
    env_vars.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    # RLinf assigns GPU visibility independently of Ray GPU resources.
    env_vars["RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"] = "1"
    return env_vars


def build_robodojo_task_config(task_config: dict | DictConfig) -> dict[str, Any]:
    """Return a plain task_config dict with RLinf's lean simulator defaults."""
    resolved = (
        OmegaConf.to_container(task_config, resolve=True)
        if isinstance(task_config, DictConfig)
        else dict(task_config)
    )
    # RLinf consumes RGB, joint state, and instruction; skip depth annotators,
    # calibration matrices, redundant vision payloads, and eager cuRobo planner
    # construction unless explicitly requested.
    resolved.setdefault("include_depth", False)
    resolved.setdefault("include_camera_calibration", False)
    resolved.setdefault("include_vision_dict", False)
    resolved.setdefault("lazy_planner", True)
    return resolved


@ray.remote(
    num_cpus=0, num_gpus=0, max_concurrency=1, max_restarts=0, max_task_retries=0
)
class RoboDojoCohortProcess:
    """Own one RoboDojo ``CohortEnv`` directly on a synchronous Ray actor's main thread.

    Running one Kit process per Ray actor removes the intermediate ``VectorEnv``
    manager and ``multiprocessing.Pipe`` hop, isolates cohort failures, and lets
    both synchronous ``RoboDojoEnv`` and asynchronous agent tool workers drive
    each cohort independently.
    """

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

    def ready(self) -> None:
        """Confirm construction without touching the scene."""

    def reset(self, env_seeds: list[int] | None = None) -> None:
        """Reset all slots in this cohort synchronously."""
        self.cohort.reset(env_seeds=env_seeds)

    def reset_and_get_obs(self, env_seeds: list[int] | None = None) -> list[dict]:
        """Reset all slots in this cohort and return initial observations."""
        return self.cohort.reset_and_get_obs(env_seeds=env_seeds)

    def get_obs(self) -> list[dict]:
        """Return observations for every slot in this cohort."""
        return self.cohort.get_obs()

    def step(self, actions: np.ndarray) -> tuple:
        """Execute ``(M, H, A)`` actions across all slots in this cohort."""
        return self.cohort.step(actions)

    def check_seeds(self, seeds: list[int]) -> list[bool]:
        """Validate seeds against the native layout inventory."""
        return self.cohort.check_seeds(seeds)

    def close(self, clear_cache: bool = True) -> None:
        """Release simulator resources owned by this cohort."""
        self.cohort.close(clear_cache)


@ray.remote(
    num_cpus=1, num_gpus=0, max_concurrency=1, max_restarts=0, max_task_retries=0
)
class RoboDojoProcess:
    """Own a legacy RoboDojo ``VectorEnv`` bridge on a synchronous Ray actor's main thread.

    Used when ``cohort_size == 1`` so single-slot isolated subprocesses and
    ``auto_reset=True`` preserve exact PR #1930 behavior.
    """

    def __init__(self, task_config: dict, n_envs: int, env_seeds: list[int]):
        from robodojo_runtime.bridge import VectorEnv

        self.venv = VectorEnv(
            task_config=task_config, n_envs=n_envs, env_seeds=env_seeds
        )

    def ready(self) -> None:
        """Confirm construction without touching the scene."""

    def reset(self, env_idx: Any = None, env_seeds: list[int] | None = None) -> None:
        self.venv.reset(env_idx=env_idx, env_seeds=env_seeds)

    def reset_and_get_obs(
        self, env_idx: Any = None, env_seeds: list[int] | None = None
    ) -> list[dict]:
        if hasattr(self.venv, "reset_and_get_obs"):
            return self.venv.reset_and_get_obs(env_idx=env_idx, env_seeds=env_seeds)
        self.venv.reset(env_idx=env_idx, env_seeds=env_seeds)
        return self.venv.get_obs()

    def get_obs(self) -> list[dict]:
        return self.venv.get_obs()

    def step(self, actions: np.ndarray) -> tuple:
        return self.venv.step(actions)

    def check_seeds(self, seeds: list[int]) -> list[bool]:
        return self.venv.check_seeds(seeds)

    def close(self, clear_cache: bool = True) -> None:
        self.venv.close(clear_cache)
