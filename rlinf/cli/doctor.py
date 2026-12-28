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

"""Environment diagnostics behind ``rlinf doctor``."""

from __future__ import annotations

import ctypes.util
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TextIO

from .catalog import RecipeCatalog


class CheckStatus(str, Enum):
    """Outcome level for a single diagnostic check."""

    OK = "OK"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass(frozen=True)
class CheckResult:
    """Single diagnostic line rendered by ``rlinf doctor``."""

    name: str
    status: CheckStatus
    detail: str


class EnvironmentDoctor:
    """Runs local environment checks for Python, accelerators, rendering, Ray, and HF."""

    _VISIBLE_DEVICE_KEYS: tuple[str, ...] = (
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "ASCEND_RT_VISIBLE_DEVICES",
        "MUSA_VISIBLE_DEVICES",
        "MACA_VISIBLE_DEVICES",
        "SUPA_VISIBLE_DEVICES",
        "ZE_AFFINITY_MASK",
    )

    def __init__(self, repo_root: Path | None = None) -> None:
        self._repo_root = repo_root

    @staticmethod
    def _check_python() -> CheckResult:
        venv = os.environ.get("VIRTUAL_ENV")
        venv_note = f", venv={venv}" if venv else ""
        return CheckResult(
            name="Python",
            status=CheckStatus.OK,
            detail=f"{platform.python_version()} ({sys.executable}{venv_note})",
        )

    def _check_repo(self) -> CheckResult:
        try:
            root = RecipeCatalog.find_repo_root(self._repo_root)
        except FileNotFoundError as exc:
            return CheckResult(
                name="Repository", status=CheckStatus.FAIL, detail=str(exc)
            )
        recipes = RecipeCatalog(root).discover()
        return CheckResult(
            name="Repository",
            status=CheckStatus.OK,
            detail=f"{root} ({len(recipes)} recipes discovered)",
        )

    @classmethod
    def _visible_device_env_summary(cls) -> str:
        parts = [
            f"{k}={os.environ[k]!r}" if os.environ[k] == "" else f"{k}={os.environ[k]}"
            for k in cls._VISIBLE_DEVICE_KEYS
            if k in os.environ
        ]
        return f" ({', '.join(parts)})" if parts else ""

    @classmethod
    def _check_accelerators(cls) -> CheckResult:
        try:
            import torch
        except ImportError as exc:
            return CheckResult(
                name="Accelerators",
                status=CheckStatus.FAIL,
                detail=f"PyTorch not importable: {exc}",
            )

        torch_ver = torch.__version__
        vis = cls._visible_device_env_summary()
        try:
            from rlinf.scheduler.hardware.accelerators import Accelerator

            hw_resource = Accelerator.enumerate()
        except Exception as exc:
            return CheckResult(
                name="Accelerators",
                status=CheckStatus.WARN,
                detail=f"torch {torch_ver}, accelerator probe failed: {exc}{vis}",
            )

        if hw_resource is None or not hw_resource.infos:
            return CheckResult(
                name="Accelerators",
                status=CheckStatus.WARN,
                detail=f"torch {torch_ver}, no accelerators detected (CPU-only){vis}",
            )

        model = hw_resource.infos[0].model
        count = len(hw_resource.infos)
        return CheckResult(
            name="Accelerators",
            status=CheckStatus.OK,
            detail=f"torch {torch_ver}, {count}x {model}{vis}",
        )

    @staticmethod
    def _check_rendering() -> CheckResult:
        found = [
            label
            for label, lib in (
                ("EGL", "EGL"),
                ("Vulkan", "vulkan"),
                ("OSMesa", "OSMesa"),
            )
            if ctypes.util.find_library(lib) is not None
        ]
        mujoco_gl = os.environ.get("MUJOCO_GL", "unset (defaults to egl)")
        if found:
            return CheckResult(
                name="Rendering",
                status=CheckStatus.OK,
                detail=f"libraries={', '.join(found)}; MUJOCO_GL={mujoco_gl}",
            )
        return CheckResult(
            name="Rendering",
            status=CheckStatus.WARN,
            detail=(
                f"none of EGL/Vulkan/OSMesa found via ldconfig; MUJOCO_GL={mujoco_gl} "
                "(needed for embodied simulators)"
            ),
        )

    @staticmethod
    def _check_ray() -> CheckResult:
        try:
            import ray
        except ImportError as exc:
            return CheckResult(
                name="Ray",
                status=CheckStatus.FAIL,
                detail=f"Ray not importable: {exc}",
            )

        ray_version = getattr(ray, "__version__", None)
        if not isinstance(ray_version, str):
            return CheckResult(
                name="Ray",
                status=CheckStatus.FAIL,
                detail="Ray is not installed (imported namespace package without __version__)",
            )

        ray_candidate = Path(sys.executable).parent / (
            "ray.exe" if os.name == "nt" else "ray"
        )
        ray_bin = str(ray_candidate) if ray_candidate.is_file() else shutil.which("ray")
        cluster_note = "no active cluster"
        status = CheckStatus.OK
        if ray_bin is not None:
            try:
                proc = subprocess.run(
                    [ray_bin, "status"],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                if proc.returncode == 0:
                    cluster_note = "active cluster detected"
                else:
                    combined = f"{proc.stderr}\n{proc.stdout}"
                    if "version mismatch" in combined.lower():
                        status = CheckStatus.WARN
                        cluster_note = (
                            "version mismatch with active cluster "
                            "(check 'ray status' before stopping or align Ray versions)"
                        )
            except subprocess.TimeoutExpired:
                status = CheckStatus.WARN
                cluster_note = (
                    "ray status timed out (stale Ray session? "
                    "check 'ray status' or set RAY_ADDRESS=local)"
                )
            except OSError as exc:
                status = CheckStatus.WARN
                cluster_note = f"ray status failed: {exc}"

        extra_parts = [cluster_note]
        node_rank = os.environ.get("RLINF_NODE_RANK")
        net_dev = os.environ.get("RLINF_COMM_NET_DEVICES")
        if node_rank is not None:
            extra_parts.append(f"RLINF_NODE_RANK={node_rank}")
        if net_dev:
            extra_parts.append(f"RLINF_COMM_NET_DEVICES={net_dev}")

        return CheckResult(
            name="Ray",
            status=status,
            detail=f"{ray_version} ({', '.join(extra_parts)})",
        )

    @staticmethod
    def _check_huggingface(*, check_network: bool) -> CheckResult:
        endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        try:
            import huggingface_hub

            version = huggingface_hub.__version__
        except ImportError:
            return CheckResult(
                name="Hugging Face",
                status=CheckStatus.WARN,
                detail=f"huggingface_hub not installed; endpoint={endpoint}",
            )

        if not check_network:
            return CheckResult(
                name="Hugging Face",
                status=CheckStatus.OK,
                detail=(
                    f"huggingface_hub {version}, endpoint={endpoint} "
                    "(pass --network to test reachability)"
                ),
            )

        try:
            req = urllib.request.Request(endpoint, method="HEAD")
            with urllib.request.urlopen(req, timeout=5) as resp:
                return CheckResult(
                    name="Hugging Face",
                    status=CheckStatus.OK,
                    detail=f"huggingface_hub {version}, {endpoint} reachable (HTTP {resp.status})",
                )
        except (urllib.error.URLError, ValueError, TimeoutError, OSError) as exc:
            return CheckResult(
                name="Hugging Face",
                status=CheckStatus.WARN,
                detail=(
                    f"huggingface_hub {version}, {endpoint} unreachable ({exc}); "
                    "set HF_ENDPOINT or use local model paths"
                ),
            )

    def run(self, *, check_network: bool = False) -> list[CheckResult]:
        """Run all local environment diagnostics and return structured results."""
        return [
            self._check_python(),
            self._check_repo(),
            self._check_accelerators(),
            self._check_rendering(),
            self._check_ray(),
            self._check_huggingface(check_network=check_network),
        ]

    @staticmethod
    def format_report(results: list[CheckResult]) -> str:
        """Format diagnostic checks into an aligned plain-text report."""
        name_width = max((len(r.name) for r in results), default=12)
        lines = [
            f"[{r.status.value:4s}] {r.name:<{name_width}}  {r.detail}" for r in results
        ]
        return "\n".join(lines) + "\n"

    def render(
        self,
        *,
        check_network: bool = False,
        as_json: bool = False,
        stream: TextIO | None = None,
    ) -> int:
        """Execute ``rlinf doctor``, write the report to ``stream``, and return exit code."""
        out = sys.stdout if stream is None else stream
        results = self.run(check_network=check_network)
        if as_json:
            payload = [
                {"name": r.name, "status": r.status.value, "detail": r.detail}
                for r in results
            ]
            out.write(json.dumps(payload, indent=2) + "\n")
        else:
            out.write(self.format_report(results))
        out.flush()
        return 1 if any(r.status == CheckStatus.FAIL for r in results) else 0
