# Copyright 2025 The RLinf Authors.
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

import logging
import os
import shlex
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Optional

from omegaconf import ListConfig

from .accelerator import AcceleratorManager, AcceleratorType, ProfileConfig

if TYPE_CHECKING:
    from ...connection import ConnectionOptions

logger = logging.getLogger(__name__)

_kunlun_profiling_active: bool = False


@AcceleratorManager.register_profiling_config(AcceleratorType.KUNLUN_XPU)
@dataclass
class XprofilerConfig(ProfileConfig):
    """Configuration for profiling Kunlun XPU workers with Xprofiler."""

    BACKEND_TYPE: ClassVar[str] = "xprofiler"

    backend: str = "xprofiler"
    options: Optional[dict[str, str]] = None
    """Additional Xprofiler options keyed by flag name."""

    flags: Optional[list[str] | str] = None
    """Additional bare Xprofiler flags."""

    socket_dir: str = "/tmp"
    """Parent directory for a unique temporary socket directory per worker launch."""

    library_path: Optional[str] = None
    """Optional absolute path to the NVTX compatibility library.

    Sets ``NVTX_INJECTION64_PATH`` when provided. Otherwise, the worker's
    existing environment is used.
    """

    env: Optional[dict[str, str]] = None
    """Extra worker environment settings, excluding managed connection variables."""

    @staticmethod
    def _stringify_option_value(option_value: object) -> str:
        if isinstance(option_value, bool):
            return str(option_value).lower()
        return str(option_value)

    def __post_init__(self) -> None:
        """Normalize Xprofiler options and flags after parsing YAML."""
        super().__post_init__()
        if not os.path.isabs(self.socket_dir):
            raise ValueError(
                f"Xprofiler socket_dir must be an absolute path. Got: {self.socket_dir!r}"
            )
        self.socket_dir = os.path.normpath(self.socket_dir)
        socket_path = os.path.join(self.socket_dir, "xp.XXXXXX", "xprofiler.sock")
        socket_path_len = len(os.fsencode(socket_path))
        if socket_path_len >= 108:
            raise ValueError(
                "Xprofiler socket path must be shorter than 108 bytes. "
                f"Got {socket_path_len} bytes for {socket_path!r}"
            )
        if self.library_path is not None and not os.path.isabs(self.library_path):
            raise ValueError(
                f"Xprofiler library_path must be an absolute path. Got: {self.library_path!r}"
            )

        if self.flags is not None:
            flags = self.flags
            if isinstance(flags, str):
                self.flags = [flags]
            else:
                assert isinstance(flags, (list, ListConfig)), (
                    "flags must be a list of strings or a single string "
                    "in cluster profiling config."
                )
                self.flags = [str(flag_name) for flag_name in flags]
            assert all(flag_name != "" for flag_name in self.flags), (
                "Xprofiler flags must not contain empty names."
            )

        if self.options is not None:
            assert hasattr(self.options, "keys"), (
                "Xprofiler options must be a dictionary in cluster profiling config."
            )
            self.options = {
                str(option_name): self._stringify_option_value(option_value)
                for option_name, option_value in self.options.items()
            }

        if "socket-path" in (self.flags or []) or "socket-path" in (self.options or {}):
            raise ValueError(
                "Xprofiler socket-path is managed by RLinf; configure socket_dir instead."
            )

        option_flags = sorted(
            set(self.flags or []).intersection({"xpu", "r", "e", "report-csv-file"})
        )
        if option_flags:
            raise ValueError(
                "Xprofiler parameters requiring values must be set in options, "
                f"not flags. Got: {option_flags}"
            )

        for flag_name in ("report", "xputx", "cpu"):
            if flag_name in (self.options or {}) and self.options[flag_name] not in (
                "true",
                "false",
            ):
                raise ValueError(
                    f"Xprofiler option '{flag_name}' must be true or false. "
                    f"Got: {self.options[flag_name]!r}"
                )

        if self.flags is not None and self.options is not None:
            overlapping_names = sorted(set(self.flags).intersection(self.options))
            assert not overlapping_names, (
                "Xprofiler flags and options must not specify the same names. "
                f"Got duplicates: {overlapping_names}"
            )

        if self.env is not None:
            assert hasattr(self.env, "keys"), "Xprofiler env must be a dictionary."
            self.env = {str(name): str(value) for name, value in self.env.items()}
            managed = {
                "XPU_ENABLE_PROFILER_TRACING",
                "XPU_TRACING_OUTPUT_NAME",
                "NVTX_INJECTION64_PATH",
                "XPUTX_RUN_MODE",
                "XPUTX_LISTEN_ADDR",
                "XPROFILER_PYBIND_DISABLE_DEVICES",
            }
            managed_conflicts = sorted(managed.intersection(self.env))
            if managed_conflicts:
                raise ValueError(
                    "Configure Xprofiler connections through socket_dir and "
                    "library_path; env must not override tracing connection settings. "
                    f"Got: {managed_conflicts}"
                )

    def check(self) -> bool:
        """Return ``True`` if the ``xprofiler`` executable is available on PATH."""
        import shutil

        return shutil.which("xprofiler") is not None

    def to_cli_tokens(
        self,
        default_output_prefix: Optional[str] = None,
    ) -> list[str]:
        """Render Xprofiler options into CLI tokens."""
        flags = list(
            dict.fromkeys(
                [
                    "report",
                    "xputx",
                    "cpu",
                    *(self.flags or []),
                ]
            )
        )
        options = dict(self.options or {})
        for flag_name in ("report", "xputx", "cpu"):
            if options.pop(flag_name, "true") == "false":
                flags.remove(flag_name)
        options.setdefault("xpu", "all")
        options.setdefault("r", "500")
        options["socket-path"] = self.socket_dir
        if default_output_prefix is not None:
            profile_prefix = default_output_prefix.removesuffix("_%p").replace("%p", "")
            options.setdefault("e", profile_prefix + ".json")
            options.setdefault("report-csv-file", profile_prefix + ".csv")

        option_tokens = []
        for flag_name in flags:
            if flag_name == "":
                raise ValueError("Xprofiler option names must not be empty.")
            option_tokens.append(
                f"--{flag_name}" if len(flag_name) > 1 else f"-{flag_name}"
            )
        for option_name, option_value in options.items():
            if option_name == "":
                raise ValueError("Xprofiler option names must not be empty.")
            if len(option_name) > 1:
                option_tokens.append(f"--{option_name}={option_value}")
            else:
                option_tokens.extend([f"-{option_name}", option_value])
        return option_tokens


@AcceleratorManager.register_manager(AcceleratorType.KUNLUN_XPU)
class KunlunXPUManager(AcceleratorManager):
    """Utility Class for Kunlun XPU."""

    @staticmethod
    def get_num_devices():
        """Get the number of Kunlun XPU devices on the node."""
        initialized = False
        try:
            import xpuml

            xpuml.xpumlInit()
            initialized = True
            device_count = xpuml.xpumlDeviceGetCount()
            xpuml.xpumlShutdown()
            return device_count
        except Exception:
            return 0
        finally:
            if initialized:
                try:
                    xpuml.xpumlShutdown()
                except Exception:
                    # Ignore shutdown errors to avoid masking earlier exceptions.
                    pass

    @staticmethod
    def get_accelerator_type():
        """Get the type of the accelerator."""
        return AcceleratorType.KUNLUN_XPU

    @staticmethod
    def get_accelerator_model():
        """Get the model of the Kunlun XPU."""
        initialized = False
        try:
            import xpuml

            xpuml.xpumlInit()
            initialized = True
            device_count = xpuml.xpumlDeviceGetCount()
            if device_count > 0:
                device = xpuml.xpumlDeviceGetHandleByIndex(0)
                model = xpuml.xpumlDeviceGetName(device)
                return model
            else:
                return "UNKNOWN"
        except Exception:
            return "UNKNOWN"
        finally:
            if initialized:
                try:
                    xpuml.xpumlShutdown()
                except Exception:
                    # Ignore shutdown errors to avoid masking earlier exceptions.
                    pass

    @staticmethod
    def get_accelerator_env_var(visible_accelerators: list[str]) -> dict[str, str]:
        """Get the environment variables related to the accelerator.

        Args:
            visible_accelerators (List[str]): A list of visible accelerator IDs.

        Returns:
            Dict[str, str]: A dictionary containing the accelerator environment variables.
        """
        env_vars = {}
        visible_accelerators_str = ",".join(visible_accelerators)

        env_vars["CUDA_VISIBLE_DEVICES"] = visible_accelerators_str
        env_vars["RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"] = "1"
        return env_vars

    @staticmethod
    def get_visible_devices():
        """Get the visible device IDs."""
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", None)

        if visible_devices is None or visible_devices == "":
            return []
        else:
            try:
                visible_devices = [int(v.strip()) for v in visible_devices.split(",")]
            except ValueError:
                raise ValueError(
                    f"Invalid visible device IDs: {visible_devices}. "
                    "Please ensure they are integers separated by commas."
                )
            return visible_devices

    @staticmethod
    def get_ccl_backend():
        """Get the CCL backend."""
        return "kccl"

    @staticmethod
    def supports_tensor_ipc() -> bool:
        """Return whether Kunlun XPU cross-process tensor IPC handles are supported."""
        return True

    @staticmethod
    def supports_cached_pinned_host_memory() -> bool:
        """Return whether Kunlun XPU page-locked host memory supports cached CPU reads."""
        return False

    @staticmethod
    def get_ccl_socket_ifname_env_var() -> str:
        """Get the network socket interface name environment variable.

        Returns:
            str: The network socket interface name environment variable.
        """
        return "BKCL_SOCKET_IFNAME"

    @staticmethod
    def get_torch_platform():
        """Get the PyTorch platform module."""
        import torch

        return torch.cuda

    @staticmethod
    def get_device_type() -> str:
        """Get the device type."""
        return "cuda"

    @staticmethod
    def get_accel_pg_options(options: Optional["ConnectionOptions"]):
        """Get the accelerator CCL process group options."""
        from torch.distributed import ProcessGroupNCCL

        if options is None or options.is_empty_options():
            return None
        else:
            pg_options = ProcessGroupNCCL.Options()
            pg_options.is_high_priority_stream = options.is_high_priority_stream

            return pg_options

    # ------------------------------------------------------------------
    # Profiling API — Kunlun XPU-specific implementation
    # ------------------------------------------------------------------

    @staticmethod
    def get_profiling_env_vars(
        profiling_cfg: XprofilerConfig,
        output_prefix: str,
    ) -> dict[str, str]:
        """Return static profiling settings for the worker environment."""
        env_vars = dict(profiling_cfg.env or {})
        env_vars.update(
            {
                # The fork-mode CLI owns device capture for the worker lifetime.
                "XPROFILER_PYBIND_DISABLE_DEVICES": "0",
                "XPU_ENABLE_PROFILER_TRACING": "1",
                "XPUTX_RUN_MODE": "client",
            }
        )
        if profiling_cfg.library_path is not None:
            env_vars["NVTX_INJECTION64_PATH"] = profiling_cfg.library_path
        return env_vars

    @staticmethod
    def modify_profiling_context(
        py_executable: str,
        profiling_cfg: XprofilerConfig,
        output_prefix: str,
    ) -> str:
        """Wrap ``py_executable`` with an isolated Xprofiler socket directory."""
        socket_template = os.path.join(profiling_cfg.socket_dir, "xp.XXXXXX")
        profiler_options = profiling_cfg.to_cli_tokens(
            default_output_prefix=output_prefix,
        )
        profiler_options.remove(f"--socket-path={profiling_cfg.socket_dir}")
        profiler_cmd = ["xprofiler", *profiler_options]

        script = [
            "set -eu",
            f"mkdir -p -- {shlex.quote(profiling_cfg.socket_dir)}",
            f"worker_socket_dir=$(mktemp -d -- {shlex.quote(socket_template)})",
            "exec env "
            '"XPU_TRACING_OUTPUT_NAME=$worker_socket_dir/xprofiler.sock" '
            '"XPUTX_LISTEN_ADDR=unix:$worker_socket_dir/xputx.sock" '
            f'{shlex.join(profiler_cmd)} "--socket-path=$worker_socket_dir" '
            f'{shlex.quote(py_executable)} "$@"',
        ]
        return shlex.join(["bash", "-c", "\n".join(script), "rlinf-xprofiler"])

    @staticmethod
    def start_profiling(step_idx: Optional[int] = None) -> None:
        """Open a step NVTX range and enable worker NVTX annotations."""
        global _kunlun_profiling_active
        if _kunlun_profiling_active:
            return
        # Embodied runners broadcast to every compute group, including workers
        # that were not selected for this profiling backend.
        if os.environ.get("XPU_ENABLE_PROFILER_TRACING") != "1":
            return
        import torch

        label = (
            f"rlinf/profile/step_{step_idx}"
            if step_idx is not None
            else "rlinf/profile/step"
        )
        torch.cuda.nvtx.range_push(label)
        _kunlun_profiling_active = True
        if step_idx is not None:
            logger.info("Xprofiler step annotations started at step %d", step_idx)

    @staticmethod
    def stop_profiling() -> None:
        """Close the step NVTX range and disable worker NVTX annotations."""
        global _kunlun_profiling_active
        if not _kunlun_profiling_active:
            return
        import torch

        torch.cuda.nvtx.range_pop()
        _kunlun_profiling_active = False

    @staticmethod
    def is_profiling_active() -> bool:
        """Return whether NVTX annotations are enabled for this worker."""
        return _kunlun_profiling_active

    @staticmethod
    @contextmanager
    def profiling_range(
        label: str,
        color: Optional[str] = None,
        domain: Optional[str] = None,
    ):
        """Annotate the worker's timeline through the Kunlun NVTX interface."""
        if not _kunlun_profiling_active:
            yield
            return
        import torch

        torch.cuda.nvtx.range_push(label)
        try:
            yield
        finally:
            torch.cuda.nvtx.range_pop()
