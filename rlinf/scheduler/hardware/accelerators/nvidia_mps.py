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

"""Client settings for workers using an existing NVIDIA MPS service."""

import os
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from omegaconf import ListConfig

from .accelerator import AcceleratorType


def gpu_inventory() -> dict[int, tuple[str, str]]:
    """Return physical GPU indices mapped to UUIDs and compute capabilities."""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,compute_cap", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    available: dict[int, tuple[str, str]] = {}
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        index, uuid, capability = (field.strip() for field in line.split(","))
        available[int(index)] = (uuid, capability)
    return available


@dataclass(frozen=True)
class MPSConfig:
    """Per-client thread limits for a node-local MPS pipe."""

    pipe_directory: str
    worker_groups: dict[str, int]

    @classmethod
    def parse(cls, raw: object) -> "MPSConfig | None":
        """Normalize public cluster.mps options without starting a daemon."""
        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise ValueError("cluster.mps must be a mapping")
        unknown = raw.keys() - {"enabled", "worker_groups", "pipe_directory"}
        if unknown:
            raise ValueError(f"Unknown cluster.mps keys: {sorted(unknown)}")
        enabled = raw.get("enabled", True)
        if not raw or enabled is False:
            return None
        if enabled is not True:
            raise ValueError("cluster.mps.enabled must be a boolean")

        groups = raw.get("worker_groups")
        if isinstance(groups, (list, tuple, ListConfig)):
            items = ((name, None) for name in groups)
        elif isinstance(groups, Mapping):
            items = groups.items()
        else:
            raise ValueError("cluster.mps.worker_groups must be a mapping or list")
        quotas = {}
        for name, cap in items:
            if not isinstance(name, str) or not name.strip() or "${" in name:
                raise ValueError(
                    f"Expected a literal MPS worker group name, got {name!r}"
                )
            name = name.strip()
            if name in quotas:
                raise ValueError(f"Duplicate MPS worker group {name!r}")
            if cap is None:
                cap = 100
            if type(cap) is not int or not 1 <= cap <= 100:
                raise ValueError(
                    f"cluster.mps.worker_groups[{name!r}] must be an int in [1, 100] or null"
                )
            quotas[name] = cap
        if not quotas:
            raise ValueError("cluster.mps.worker_groups must be non-empty")

        pipe = raw.get("pipe_directory")
        if not isinstance(pipe, str) or not Path(pipe).is_absolute():
            raise ValueError(
                "cluster.mps.pipe_directory must be an absolute path to an existing MPS service"
            )
        return cls(pipe, quotas)

    @cached_property
    def _device_uuids(self) -> dict[int, str]:
        """Check the service and query physical device IDs once on first use."""
        pipe = {"CUDA_MPS_PIPE_DIRECTORY": self.pipe_directory}
        # A stopped daemon can leave a stale control socket behind.
        status = subprocess.run(
            ["nvidia-cuda-mps-control"],
            input="get_server_list\n",
            text=True,
            env={**os.environ, **pipe},
            capture_output=True,
            timeout=10,
        )
        if status.returncode:
            raise RuntimeError(
                f"Cannot reach NVIDIA MPS at {self.pipe_directory}: {status.stderr.strip()}"
            )
        return {index: uuid for index, (uuid, _) in gpu_inventory().items()}

    def worker_env(self, env_vars: Mapping[str, str]) -> dict[str, str]:
        """Connect selected workers before CUDA starts, preserving physical placement."""
        group = env_vars["GROUP_NAME"]
        if group not in self.worker_groups:
            return {}
        devices = env_vars.get("VISIBLE_DEVICES")
        if env_vars["ACCELERATOR_TYPE"] != AcceleratorType.NV_GPU or not devices:
            raise ValueError(
                f"MPS worker group {group!r} requires NVIDIA GPU placement"
            )
        # The daemon can renumber a subset of GPUs. UUIDs keep the placement stable.
        uuids = self._device_uuids
        return {
            "CUDA_MPS_PIPE_DIRECTORY": self.pipe_directory,
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": str(self.worker_groups[group]),
            "CUDA_VISIBLE_DEVICES": ",".join(uuids[int(i)] for i in devices.split(",")),
        }
