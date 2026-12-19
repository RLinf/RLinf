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

"""Lightweight shared helpers for RoboDojo simulation environments.

Kept free of ``torch`` and ``ray`` imports so both vector ``RoboDojoEnv`` and
pure-Python session ``RoboDojoRobotUseEnv`` can share them without pulling
heavy dependencies into lightweight environment hosts.
"""

from __future__ import annotations

import errno
import logging
import os
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

# Saved layouts occasionally fail RoboDojo's settle check: an object drifts past
# its 4 cm / 5 degree threshold, differently on each replay of the same layout.
# Retrying avoids letting UnStableError abort an episode or training run.
UNSTABLE_RESET_ATTEMPTS = 8

__all__ = [
    "UNSTABLE_RESET_ATTEMPTS",
    "create_curobo_configs",
    "is_unstable_scene",
]


def is_unstable_scene(exc: BaseException) -> bool:
    """Return whether a bridge error is RoboDojo's layout settle failure.

    A single in-process slot raises ``UnStableError`` itself; a remote or
    subprocess slot may re-raise it as a ``RuntimeError`` carrying the
    exception class name in its message.
    """
    return type(exc).__name__ == "UnStableError" or "UnStableError" in str(exc)


def _curobo_config_resolves(config: Path) -> bool:
    """Return whether a cuRobo config's asset root and URDF exist locally."""
    try:
        kinematics = yaml.safe_load(config.read_text())["robot_cfg"]["kinematics"]
        asset_root = kinematics["asset_root_path"]
        urdf_path = kinematics["urdf_path"]
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return False
    return os.path.isdir(asset_root) and os.path.isfile(urdf_path)


def create_curobo_configs(assets_path: str) -> None:
    """Ensure every robot's ``curobo.yml`` resolves against ``assets_path``.

    Skips unrelated directories without a cuRobo config or template, uses atomic
    ``os.replace`` (compatible with NFS/Lustre/FUSE), and tolerates read-only
    asset mounts when ``curobo.yml`` already exists because the RoboDojo runtime
    can resolve ``${ASSETS_PATH}`` in memory.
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
            if config.is_file():
                logger.warning(
                    "RoboDojo robot %s has curobo.yml with unresolved paths and no "
                    "curobo_tmp.yml template; relying on runtime path resolution.",
                    robot,
                )
                continue
            raise FileNotFoundError(
                f"{robot} has no usable curobo.yml and no curobo_tmp.yml "
                "template; the RoboDojo runtime cannot build its motion planner."
            )
        content = template.read_text().replace("${ASSETS_PATH}", assets_path)
        temporary = config.with_name(f".{config.name}.{os.getpid()}.tmp")
        try:
            temporary.write_text(content)
            os.replace(temporary, config)
        except OSError as exc:
            try:
                if temporary.exists():
                    temporary.unlink()
            except OSError:
                pass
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
