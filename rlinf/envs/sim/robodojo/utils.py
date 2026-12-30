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

"""Lightweight shared RoboDojo runtime helpers (no torch/ray/Isaac imports)."""

from __future__ import annotations

import contextlib
import errno
import logging
import os
from pathlib import Path
from uuid import uuid4

import yaml

logger = logging.getLogger(__name__)

# Saved layouts occasionally fail RoboDojo's settle check: an object drifts past
# its 4 cm / 5 degree threshold, differently on each replay of the same layout.
UNSTABLE_RESET_ATTEMPTS = 8

__all__ = [
    "UNSTABLE_RESET_ATTEMPTS",
    "create_curobo_configs",
    "curobo_config_resolves",
    "is_unstable_scene",
]


def is_unstable_scene(exc: BaseException) -> bool:
    """Return whether a bridge error is RoboDojo's layout settle failure.

    An in-process slot raises ``UnStableError`` directly; a remote/subprocess
    slot re-raises it as ``RuntimeError`` carrying the error name.
    """
    return type(exc).__name__ == "UnStableError" or "UnStableError" in str(exc)


def curobo_config_resolves(config: Path) -> bool:
    """Return whether a cuRobo config's asset root and URDF exist on this machine."""
    try:
        kinematics = yaml.safe_load(config.read_text())["robot_cfg"]["kinematics"]
        asset_root = kinematics["asset_root_path"]
        urdf_path = kinematics["urdf_path"]
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return False
    return os.path.isdir(asset_root) and os.path.isfile(urdf_path)


def create_curobo_configs(assets_path: str) -> None:
    """Ensure every robot's ``curobo.yml`` resolves against ``assets_path``.

    Fails fast with ``FileNotFoundError`` when ``Assets/Robots`` is missing or
    contains no robot directories with a ``curobo.yml`` / ``curobo_tmp.yml``.
    Skips unrelated non-cuRobo subdirectories, tolerates an existing
    ``curobo.yml`` without a template (relying on runtime in-memory path
    resolution), uses atomic temp-file + ``os.replace`` (safe across
    NFS/Lustre/FUSE and concurrent threads/processes), and tolerates read-only
    asset mounts when an existing ``curobo.yml`` is present.
    """
    robots_dir = Path(assets_path) / "Assets" / "Robots"
    if not robots_dir.is_dir():
        raise FileNotFoundError(
            f"{robots_dir} does not exist; check RoboDojo assets_path={assets_path!r}."
        )
    found_robot_config = False
    for robot in sorted(robots_dir.iterdir()):
        if not robot.is_dir():
            continue
        config = robot / "curobo.yml"
        template = robot / "curobo_tmp.yml"
        if not config.is_file() and not template.is_file():
            continue
        found_robot_config = True
        if config.is_file() and curobo_config_resolves(config):
            continue
        if not template.is_file():
            logger.warning(
                "RoboDojo robot %s has curobo.yml with unresolved paths and no "
                "curobo_tmp.yml template; relying on runtime path resolution.",
                robot,
            )
            continue
        content = template.read_text().replace("${ASSETS_PATH}", assets_path)
        temporary = config.with_name(
            f".{config.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
        )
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
    if not found_robot_config:
        raise FileNotFoundError(
            f"{robots_dir} contains no robot directories with curobo.yml or "
            "curobo_tmp.yml; check RoboDojo assets_path."
        )
