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

"""Iluvatar CoreX GPU accelerator manager for RLinf."""

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from .accelerator import AcceleratorManager, AcceleratorType, ProfileConfig

if TYPE_CHECKING:
    from ...collective import CollectiveGroupOptions


@AcceleratorManager.register_profiling_config(AcceleratorType.ILUVATAR_GPU)
@dataclass
class IluvatarGPUProfileConfig(ProfileConfig):
    """Iluvatar GPU profiling configuration."""


@AcceleratorManager.register_manager(AcceleratorType.ILUVATAR_GPU)
class IluvatarGPUManager(AcceleratorManager):
    """Utility class for Iluvatar CoreX GPUs (CUDA-API-compatible)."""

    _IXSMI_CANDIDATES = (
        "/usr/local/corex/bin/ixsmi",
        "/usr/local/ix/bin/ixsmi",
    )

    @staticmethod
    def _is_iluvatar_node() -> bool:
        """Report whether this process is on a CoreX node.

        Enumeration keeps the first manager that reports a device, and CoreX
        torch uses ``torch.cuda``. This returns True for a CoreX install or a
        torch device named Iluvatar or BI-V.
        """
        if os.path.isdir("/usr/local/corex") or os.environ.get("COREX_PATH"):
            return True
        try:
            import torch

            if not torch.cuda.is_available() or torch.cuda.device_count() <= 0:
                return False
            name = torch.cuda.get_device_name(0).lower()
            return "iluvatar" in name or name.startswith("bi-v")
        except Exception:
            return False

    @classmethod
    def _ixsmi_path(cls) -> Optional[str]:
        override = os.environ.get("IXSMI_PATH")
        if override and os.path.isfile(override) and os.access(override, os.X_OK):
            return override
        found = shutil.which("ixsmi")
        if found:
            return found
        for candidate in cls._IXSMI_CANDIDATES:
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
        return None

    @classmethod
    def _run_ixsmi(cls, args: list[str]) -> Optional[str]:
        ixsmi = cls._ixsmi_path()
        if ixsmi is None:
            return None
        try:
            result = subprocess.run(
                [ixsmi, *args],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        return result.stdout

    @classmethod
    def _masked_device_count(cls) -> Optional[int]:
        """Return how many devices ``CUDA_VISIBLE_DEVICES`` already exposes.

        Counting the mask avoids initializing CUDA during placement. A later
        ``ixsmi -L`` would otherwise list every board on the machine and ignore
        the launcher mask.
        """
        parent_mask = os.environ.get("CUDA_VISIBLE_DEVICES")
        if parent_mask is None or parent_mask.strip() == "":
            return None
        return len([part for part in parent_mask.split(",") if part.strip()])

    @classmethod
    def get_num_devices(cls) -> int:
        """Return the number of Iluvatar GPUs visible to this process."""
        if not cls._is_iluvatar_node():
            return 0
        masked = cls._masked_device_count()
        if masked is not None:
            return masked
        try:
            import torch

            if torch.cuda.is_available():
                count = int(torch.cuda.device_count())
                if count > 0:
                    return count
        except Exception:
            pass
        output = cls._run_ixsmi(["-L"])
        if output is None:
            return 0
        return len(re.findall(r"^GPU\s+\d+:", output, flags=re.MULTILINE))

    @staticmethod
    def get_accelerator_type() -> AcceleratorType:
        """Get the type of the accelerator.

        Returns:
            AcceleratorType: The type of the accelerator.
        """
        return AcceleratorType.ILUVATAR_GPU

    @classmethod
    def get_accelerator_model(cls) -> str:
        """Get the model of the Iluvatar GPU.

        Returns:
            str: The device name, or ``"UNKNOWN"`` when it cannot be read.
        """
        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                return torch.cuda.get_device_name(0).strip()
        except Exception:
            pass
        output = cls._run_ixsmi(["-L"])
        if output:
            match = re.search(r"GPU\s+\d+:\s+(.+?)\s+\(", output)
            if match:
                return match.group(1).strip()
        return "UNKNOWN"

    @staticmethod
    def _resolve_visible_accelerator_ids(visible_accelerators: list[str]) -> list[str]:
        """Map placement local ranks through the launcher's CUDA_VISIBLE_DEVICES mask.

        A child process reads ``CUDA_VISIBLE_DEVICES`` as physical device ids.
        Placement hands this method ranks inside the launcher's existing mask,
        so those ranks are resolved before the variable is rewritten. Ranks
        outside that mask are omitted; passing them through repeats a physical
        id and makes CoreX ``cudaGetDeviceCount`` return invalid device ordinal.

        Args:
            visible_accelerators (list[str]): Placement-local accelerator ranks.

        Returns:
            list[str]: Physical device ids after applying the parent mask.
        """
        if not visible_accelerators:
            return visible_accelerators
        parent_mask = os.environ.get("CUDA_VISIBLE_DEVICES")
        if parent_mask is None or parent_mask.strip() == "":
            return visible_accelerators
        parent_ids = [part.strip() for part in parent_mask.split(",") if part.strip()]
        if not parent_ids:
            return visible_accelerators
        resolved: list[str] = []
        for accel in visible_accelerators:
            try:
                idx = int(accel)
            except ValueError:
                resolved.append(accel)
                continue
            if 0 <= idx < len(parent_ids):
                resolved.append(parent_ids[idx])
        return resolved

    @classmethod
    def get_accelerator_env_var(cls, visible_accelerators: list[str]) -> dict[str, str]:
        """Return environment variables that expose the worker's CoreX devices.

        Args:
            visible_accelerators (list[str]): Placement-local accelerator ranks.

        Returns:
            dict[str, str]: Environment variables that expose those devices.
        """
        resolved = cls._resolve_visible_accelerator_ids(visible_accelerators)
        # Present before the worker imports torch. Ray must not replace this
        # with its own ordinals, or the first CUDA call sees an invalid device.
        env_vars = {"RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1"}
        if resolved:
            env_vars["CUDA_VISIBLE_DEVICES"] = ",".join(resolved)
        return env_vars

    @staticmethod
    def get_visible_devices() -> list[int]:
        """Return placement local accelerator ranks.

        ``CUDA_VISIBLE_DEVICES`` holds physical ids after the worker env is
        applied. ``VISIBLE_DEVICES`` still carries the placement ranks.

        Returns:
            list[int]: Local accelerator ranks visible to this process.
        """
        visible = os.environ.get("VISIBLE_DEVICES", None)
        if visible is not None and visible.strip() != "":
            try:
                return [int(v.strip()) for v in visible.split(",")]
            except ValueError as exc:
                raise ValueError(
                    f"Invalid VISIBLE_DEVICES: {visible}. "
                    "Expected comma-separated local accelerator ranks."
                ) from exc
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", None)
        if visible_devices is None or visible_devices == "":
            return []
        try:
            return [int(v.strip()) for v in visible_devices.split(",")]
        except ValueError as exc:
            raise ValueError(
                f"Invalid visible device IDs: {visible_devices}. "
                "Please ensure they are integers separated by commas."
            ) from exc

    @staticmethod
    def get_ccl_backend() -> str:
        """Get the CCL backend.

        Returns:
            str: The CCL backend.
        """
        return "nccl"

    @staticmethod
    def get_ccl_socket_ifname_env_var() -> str:
        """Get the network socket interface name environment variable.

        Returns:
            str: The network socket interface name environment variable.
        """
        return "NCCL_SOCKET_IFNAME"

    @staticmethod
    def get_torch_platform():
        """Get the PyTorch platform module.

        Returns:
            torch.cuda: The PyTorch CUDA platform. CoreX torch is
            CUDA-API-compatible, so ``torch.cuda`` drives these devices.
        """
        import torch

        return torch.cuda

    @staticmethod
    def get_device_type() -> str:
        """Get the device type.

        Returns:
            str: The device type.
        """
        return "cuda"

    @staticmethod
    def get_accel_pg_options(options: Optional["CollectiveGroupOptions"]):
        """Get the accelerator CCL process group options.

        Args:
            options (Optional[CollectiveGroupOptions]): The options for the
                collective group.

        Returns:
            None: CoreX uses the default NCCL process group options.
        """
        return None
