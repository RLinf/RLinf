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

"""Declarative built-in manifest catalog for embodied simulators and agentic sandboxes."""

from __future__ import annotations

from typing import ClassVar

from .manifest import EnvManifest, ResourceSpec


class BuiltinManifestCatalog:
    """Catalog of built-in agentic sandbox and embodied simulator manifests."""

    @staticmethod
    def _embodied(
        name: str,
        *,
        verify_import: str | None = None,
        gpu: float = 1.0,
        cpu: float = 4.0,
        memory_mb: int = 8192,
        install_target: str | None = None,
    ) -> EnvManifest:
        return EnvManifest(
            name=name,
            mode="vector",
            runtime="venv",
            env_vars={"RLINF_INSTALL_TARGET": install_target or name},
            resources=ResourceSpec(cpu=cpu, memory_mb=memory_mb, gpu=gpu),
            verify_import=verify_import,
        )

    AGENTIC: ClassVar[dict[str, EnvManifest]] = {
        "python_sandbox": EnvManifest(
            name="python_sandbox",
            mode="session",
            runtime="nono",
            fallback_runtimes=("bwrap", "container", "venv"),
            command=("python3",),
            network=False,
        ),
        "swe_bench": EnvManifest(
            name="swe_bench",
            mode="session",
            runtime="container",
            fallback_runtimes=("bwrap", "k8s"),
            network=False,
            resources=ResourceSpec(cpu=2.0, memory_mb=4096, pids_limit=512),
        ),
        "osworld": EnvManifest(
            name="osworld",
            mode="session",
            runtime="crosvm",
            fallback_runtimes=("qemu", "lite_desktop", "container"),
            network=False,
            resources=ResourceSpec(cpu=2.0, memory_mb=4096, kvm=True, disk_mb=8192),
        ),
        "androidworld": EnvManifest(
            name="androidworld",
            mode="session",
            runtime="crosvm",
            fallback_runtimes=("qemu", "redroid", "adb", "container"),
            network=False,
            resources=ResourceSpec(cpu=2.0, memory_mb=4096, kvm=True, disk_mb=8192),
        ),
        "browser_sandbox": EnvManifest(
            name="browser_sandbox",
            mode="session",
            runtime="lite_desktop",
            fallback_runtimes=("container", "k8s"),
            network=True,
            resources=ResourceSpec(cpu=2.0, memory_mb=2048, pids_limit=512),
        ),
        "remote_sandbox": EnvManifest(
            name="remote_sandbox",
            mode="session",
            runtime="remote",
            fallback_runtimes=("cloud", "k8s"),
            network=True,
        ),
    }

    EMBODIED: ClassVar[dict[str, EnvManifest]] = {
        "maniskill": _embodied("maniskill", verify_import="mani_skill"),
        "maniskill_rlt": _embodied(
            "maniskill_rlt", verify_import="mani_skill", install_target="maniskill"
        ),
        "libero": _embodied("libero", verify_import="libero"),
        "robotwin": _embodied("robotwin", verify_import="sapien"),
        "robodojo": _embodied("robodojo", verify_import="mujoco"),
        "isaaclab": _embodied(
            "isaaclab", verify_import="isaaclab", cpu=8.0, memory_mb=16384
        ),
        "metaworld": _embodied("metaworld", verify_import="metaworld", gpu=0.0),
        "behavior": _embodied(
            "behavior", verify_import="omnigibson", cpu=8.0, memory_mb=16384
        ),
        "calvin": _embodied("calvin", verify_import="calvin_env"),
        "robocasa": _embodied("robocasa", verify_import="robocasa"),
        "robocasa365": _embodied(
            "robocasa365", verify_import="robocasa", install_target="robocasa"
        ),
        "real": _embodied("real", verify_import=None, gpu=0.0, cpu=2.0, memory_mb=4096),
        "frankasim": _embodied("frankasim", verify_import="gymnasium"),
        "habitat": _embodied("habitat", verify_import="habitat_sim"),
        "world_model": _embodied("world_model", verify_import="torch"),
        "genesis": _embodied("genesis", verify_import="genesis"),
        "embodichain": _embodied("embodichain", verify_import="embodichain"),
        "roboverse": _embodied("roboverse", verify_import="metasim"),
        "geniesim": _embodied("geniesim", verify_import="geniesim"),
        "d4rl": _embodied("d4rl", verify_import="d4rl", gpu=0.0),
        "mujoco_warp": _embodied("mujoco_warp", verify_import="mujoco"),
        "diffusion": _embodied("diffusion", verify_import="torch"),
        "polaris": _embodied("polaris", verify_import="polaris"),
        "dexjoco": _embodied("dexjoco", verify_import="mujoco"),
        "robolab": _embodied("robolab", verify_import="isaaclab"),
        "simple": _embodied("simple", verify_import="gymnasium", gpu=0.0),
        "g1_mimic": _embodied("g1_mimic", verify_import="mujoco"),
    }

    @classmethod
    def all(cls) -> dict[str, EnvManifest]:
        """Return a merged dictionary of all built-in agentic and embodied manifests."""
        return {**cls.EMBODIED, **cls.AGENTIC}


__all__ = ["BuiltinManifestCatalog"]
