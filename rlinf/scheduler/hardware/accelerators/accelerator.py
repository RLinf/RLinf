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

import contextlib
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, ClassVar, Optional

import torch
from omegaconf import ListConfig

from ..hardware import Hardware, HardwareConfig, HardwareInfo, HardwareResource

if TYPE_CHECKING:
    from ...connection import ConnectionOptions


# ---------------------------------------------------------------------------
# ProfileConfig — generic base for per-accelerator profiling configurations
# ---------------------------------------------------------------------------


@dataclass
class ProfileConfig:
    """Base configuration for profiling worker processes.

    Concrete backends subclass this and set ``BACKEND_TYPE`` to their
    backend name string (e.g. ``"nsight"``).  Non-profiling accelerators
    register an empty subclass so that the registry is always complete.
    """

    BACKEND_TYPE: ClassVar[str] = ""
    """Backend identifier.  Subclasses override this to their backend name."""

    backend: str = ""
    """Profiling backend name matching the subclass's ``BACKEND_TYPE``."""

    enabled: bool = True
    """Whether to enable profiling for matching worker groups."""

    worker_groups: Optional[list[str] | str] = None
    """Worker group names to profile.  ``None`` means no groups are profiled."""

    steps: Optional[list[int]] = None
    """Function step indices to gate profiling around.

    When ``None`` (default), every training step is profiled if profiling is
    enabled.
    """

    output_dir: Optional[str] = None
    """Directory for profiling output files.

    When ``None``, ``validate_cfg`` derives a default path under the run's log directory.
    """

    def __post_init__(self) -> None:
        """Normalize common profiling fields."""
        if self.worker_groups is not None:
            worker_groups = self.worker_groups
            if isinstance(worker_groups, str):
                self.worker_groups = [worker_groups]
            else:
                assert isinstance(worker_groups, (list, ListConfig)), (
                    "worker_groups must be a list of strings or a single string "
                    "in profiling config. "
                    f"But got {type(worker_groups)}: {worker_groups}"
                )
                self.worker_groups = [str(g) for g in worker_groups]

        if self.steps is not None:
            assert isinstance(self.steps, (list, ListConfig)), (
                "steps must be a list of ints in profiling config. "
                f"But got {type(self.steps)}: {self.steps}"
            )
            self.steps = [int(s) for s in self.steps]
            assert all(s >= 0 for s in self.steps), (
                f"Profiling steps must be non-negative ints. But got: {self.steps}"
            )

    def profiles_worker_group(self, worker_group_name: str) -> bool:
        """Return whether this config should profile the given worker group."""
        if not self.enabled or not self.worker_groups:
            return False
        normalized = {g.lower() for g in self.worker_groups}
        return "all" in normalized or worker_group_name.lower() in normalized

    def should_profile_step(self, step_idx: int) -> bool:
        """Return whether the given step should be gated for profiling."""
        if not self.enabled:
            return False
        if self.steps is None:
            return True
        return step_idx in self.steps

    def check(self) -> bool:
        """Return ``True`` if all required profiling tools are available on this node.

        Subclasses override this to check backend-specific executables.
        """
        return True


class AcceleratorType(str, Enum):
    """Enum representing different types of accelerators."""

    NV_GPU = "NV_GPU"
    AMD_GPU = "AMD_GPU"
    INTEL_GPU = "INTEL_GPU"
    NPU = "NPU"  # Huawei Ascend
    NO_ACCEL = "NO_ACCEL"
    MUSA_GPU = "MUSA_GPU"
    KUNLUN_XPU = "KUNLUN_XPU"
    BIREN_GPU = "BIREN_GPU"
    METAX_GPU = "METAX_GPU"
    ILUVATAR_GPU = "ILUVATAR_GPU"


class DeviceIpcRuntime:
    """Base interface for cross-process raw device-memory IPC slabs.

    Backends whose PyTorch runtime does not expose per-tensor IPC handles
    (such as Huawei Ascend CANN ``aclrtIpcMem*``) can provide a persistent
    slab-based D2D IPC runtime here so :class:`Connection` transfers tensors
    directly between device HBM without vendor branches in shared transport code.
    """

    def get_peer_pid(self) -> Optional[int]:
        """Return the host-namespace PID for importer whitelisting, or ``None``."""
        return None

    def alloc_exported_slab(
        self,
        size_bytes: int,
        device: torch.device,
        peer_pid: Optional[int] = None,
    ) -> tuple[int, bytes]:
        """Allocate ``size_bytes`` of device memory on ``device`` and export its IPC key."""
        raise NotImplementedError

    def import_slab(self, key: bytes, device: torch.device) -> int:
        """Map an exported IPC ``key`` onto ``device`` and return its device pointer."""
        raise NotImplementedError

    def close_imported_slab(self, key: bytes, device: torch.device) -> None:
        """Unmap a previously imported IPC ``key`` on ``device``."""
        raise NotImplementedError

    def free_exported_slab(
        self, dev_ptr: int, key: bytes, device: torch.device
    ) -> None:
        """Close the exported IPC ``key`` and free ``dev_ptr`` on ``device``."""
        raise NotImplementedError

    def copy_d2d_async(
        self,
        dst_ptr: int,
        src_ptr: int,
        nbytes: int,
        device: torch.device,
    ) -> None:
        """Enqueue an asynchronous device-to-device copy on ``device``'s current stream."""
        raise NotImplementedError

    def sync_stream(self, device: torch.device) -> None:
        """Synchronize the current stream on ``device``."""
        raise NotImplementedError


class AcceleratorManager:
    """Base Manager for accelerator-related operations."""

    manager_register: dict[AcceleratorType, type["AcceleratorManager"]] = {}
    profiling_config_register: dict[AcceleratorType, type["ProfileConfig"]] = {}
    profile_backend_register: dict[str, type["ProfileConfig"]] = {}

    @staticmethod
    def register_manager(accelerator_type: AcceleratorType):
        """Register an accelerator manager for a specific accelerator type."""

        def manager_decorator(manager):
            AcceleratorManager.manager_register[accelerator_type] = manager
            return manager

        return manager_decorator

    @staticmethod
    def register_profiling_config(accelerator_type: AcceleratorType):
        """Register a profiling config class for a specific accelerator type.

        Also registers the class in ``profile_backend_register`` keyed by
        ``cls.BACKEND_TYPE`` when that string is non-empty.
        """

        def decorator(cls):
            AcceleratorManager.profiling_config_register[accelerator_type] = cls
            if getattr(cls, "BACKEND_TYPE", ""):
                AcceleratorManager.profile_backend_register[cls.BACKEND_TYPE] = cls
            return cls

        return decorator

    @staticmethod
    def get_num_devices():
        """Get the number of devices for the accelerator."""
        raise NotImplementedError

    @staticmethod
    def get_accelerator_type() -> AcceleratorType:
        """Get the type of the accelerator."""
        raise NotImplementedError

    @staticmethod
    def get_accelerator_model() -> str:
        """Get the model of the accelerator."""
        raise NotImplementedError

    @staticmethod
    def get_accelerator_env_var(visible_accelerators: list[str]) -> dict[str, str]:
        """Get the environment variables for a specific accelerator.

        Args:
            visible_accelerators (List[str]): A list of visible accelerator IDs.

        Returns:
            Dict[str, str]: A dictionary containing the accelerator environment variables.
        """
        raise NotImplementedError

    @staticmethod
    def get_worker_local_env_var(visible_accelerators: list[int]) -> dict[str, str]:
        """Get the environment variables a worker resolves on its own node.

        ``get_accelerator_env_var`` runs in the driver process, which may be on
        another node. Values that depend on the hardware layout of the worker's
        node are resolved here instead, inside the worker process before it
        initializes any device or renderer.

        Args:
            visible_accelerators (List[int]): The worker's accelerator IDs.

        Returns:
            Dict[str, str]: The environment variables to set in the worker
            process. Empty unless an accelerator overrides this.
        """
        return {}

    @staticmethod
    def get_visible_devices() -> list[int]:
        """Get the visible device IDs.

        Returns:
            List[int]: A list of visible device IDs.

        """
        raise NotImplementedError

    @staticmethod
    def get_ccl_backend() -> str:
        """Get the CCL backend.

        Returns:
            str: The CCL backend.
        """
        raise NotImplementedError

    @staticmethod
    def get_ccl_env_vars() -> dict[str, str]:
        """Return default CCL environment variables shared by workers and servers.

        Returns:
            dict[str, str]: Default CCL environment variables for this accelerator.
        """
        return {}

    @staticmethod
    def supports_native_ccl() -> bool:
        """Whether the accelerator's native CCL backend is available in this build.

        Returns:
            bool: ``True`` when the installed runtime ships the CCL backend.
            Accelerators may override this with a runtime probe so a build
            without CCL uses host staging instead of failing at group creation.
        """
        return True

    @staticmethod
    def get_ccl_disable_config_field() -> Optional[str]:
        """``CollectiveConfig`` field that forces host staging despite native CCL.

        Returns:
            Optional[str]: ``None`` when the accelerator has no escape valve and
            always uses native CCL when eligible. A field name makes the escape
            valve opt-in per job.
        """
        return None

    @staticmethod
    def supports_tensor_ipc() -> bool:
        """Return whether cross-process same-device tensor IPC handles are supported.

        Returns:
            bool: ``True`` if native tensor IPC handles are supported; ``False``
            to stage same-device transfers over shared host memory.
        """
        return False

    @staticmethod
    def supports_cached_pinned_host_memory() -> bool:
        """Return whether CPU reads from page-locked host memory are cacheable.

        Returns:
            bool: ``True`` if page-locked host buffers support fast cached CPU
            reads; ``False`` when pinned host memory is uncached or
            write-combining so D2H staging buffers read by the CPU should stay
            pageable.
        """
        return True

    @staticmethod
    def get_device_ipc_runtime() -> Optional["DeviceIpcRuntime"]:
        """Return a raw device-memory IPC slab runtime when supported, else ``None``."""
        return None

    @staticmethod
    def get_ccl_socket_ifname_env_var() -> str:
        """Get the network socket interface name environment variable.

        Returns:
            str: The network socket interface name environment variable.
        """
        raise NotImplementedError

    @staticmethod
    def get_torch_platform():
        """Get the PyTorch platform module."""
        raise NotImplementedError

    @staticmethod
    def setup_worker_torch() -> None:
        """Install torch adaptations for a worker process on this accelerator."""
        return None

    @staticmethod
    def get_device_type() -> str:
        """Get the device type."""
        raise NotImplementedError

    @staticmethod
    def get_accel_pg_options(options: Optional["ConnectionOptions"]):
        """Get the accelerator CCL process group options.

        Args:
            options (Optional[ConnectionOptions]): The options for the connection.

        Returns:
            Optional[dist.ProcessGroup.Options]: The accelerator CCL process group options.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Profiling API — no-op defaults, overridden per accelerator type.
    # ------------------------------------------------------------------

    @staticmethod
    def modify_profiling_context(
        py_executable: str,
        profiling_cfg,
        output_prefix: str,
    ) -> str:
        """Prepend a profiling wrapper command to the Python interpreter path.

        Returns the unmodified ``py_executable`` by default (no profiling).
        NVIDIA overrides this to prepend ``nsys profile ...``.
        """
        return py_executable

    @staticmethod
    def start_profiling(step_idx: Optional[int] = None) -> None:
        """Open a step-gated profiling capture window. No-op by default."""

    @staticmethod
    def stop_profiling() -> None:
        """Close the current profiling capture window. No-op by default."""

    @staticmethod
    def is_profiling_active() -> bool:
        """Return whether a profiling capture window is currently open."""
        return False

    @staticmethod
    def profiling_range(
        label: str,
        color: Optional[str] = None,
        domain: Optional[str] = None,
    ):
        """Return a context manager that annotates a code range for profiling.

        The default implementation is a no-op. NVIDIA overrides this to emit
        an NVTX range when profiling is active.
        """
        return contextlib.nullcontext()

    @staticmethod
    def get_profiling_env_vars(
        profiling_cfg: "ProfileConfig",
        output_prefix: str,
    ) -> dict[str, str]:
        """Return additional environment variables required by the profiling backend.

        Called once per worker allocation when profiling is active.  The default
        implementation returns an empty dict; backends that need env-var-based
        configuration (e.g. ``ROCPROFSYS_OUTPUT_PATH``) override this.
        """
        return {}

    @staticmethod
    def check_profiler(profiling_cfg: "ProfileConfig") -> bool:
        """Return ``True`` if all tools required by the profiling backend are available on this node.

        Delegates to ``profiling_cfg.check()``.
        """
        return profiling_cfg.check()


@Hardware.register(is_default_hw=True)
class Accelerator(Hardware):
    """Enumeration policy for accelerators."""

    HW_TYPE = "Accelerator"

    @classmethod
    def enumerate(
        cls,
        node_rank: Optional[int] = None,
        configs: Optional[list[HardwareConfig]] = None,
    ) -> Optional[HardwareResource]:
        """Enumerate the hardware resources on a node.

        Args:
            node_rank (Optional[int]): The rank of the node being enumerated.
            configs (Optional[list[HardwareConfig]]): The configurations for the hardware on a node.

        Returns:
            Optional[HardwareResource]: A list of HardwareInfo representing the hardware resources. None if no hardware is found.
        """
        for accel_type in AcceleratorManager.manager_register.keys():
            manager = AcceleratorManager.manager_register[accel_type]
            num_devices = manager.get_num_devices()
            if num_devices > 0:
                hardware_infos = [
                    HardwareInfo(
                        type=cls.HW_TYPE,
                        model=f"{accel_type.value}:{manager.get_accelerator_model()}",
                    )
                ] * num_devices
                return HardwareResource(type=cls.HW_TYPE, infos=hardware_infos)
        return None

    @classmethod
    def get_accelerator_type_from_model(cls, model: str) -> str:
        """Get the AcceleratorType from the model string.

        Args:
            model (str): The model string in the format "ACCELERATOR_TYPE:MODEL_NAME".

        Returns:
            str: The corresponding AcceleratorType.
        """
        accel_type_str = model.split(":")
        assert len(accel_type_str) == 2, (
            f"Invalid accelerator model format: {model}. Expected format: ACCELERATOR_TYPE:MODEL_NAME."
        )
        return accel_type_str[0]


class AcceleratorUtil:
    """Utility class representing an accelerator and abstracting device operations."""

    # Accelerators whose CCL backend is supported by the transport planes.
    CCL_SUPPORT_LIST = [
        AcceleratorType.NV_GPU,
        AcceleratorType.AMD_GPU,
        AcceleratorType.MUSA_GPU,
        AcceleratorType.KUNLUN_XPU,
        AcceleratorType.BIREN_GPU,
        AcceleratorType.METAX_GPU,
        AcceleratorType.ILUVATAR_GPU,
        AcceleratorType.NPU,
    ]

    @staticmethod
    def get_accelerator_type() -> AcceleratorType:
        """Get the current accelerator type even not in Worker environment."""
        hw_res = Accelerator.enumerate()
        if hw_res is not None and len(hw_res.infos) > 0:
            return Accelerator.get_accelerator_type_from_model(hw_res.infos[0].model)
        return AcceleratorType.NO_ACCEL

    @staticmethod
    def get_accelerator_model(accelerator_type: AcceleratorType) -> Optional[str]:
        """Get the accelerator model string for ``accelerator_type``, or ``None``."""
        if accelerator_type == AcceleratorType.NO_ACCEL:
            return None
        if accelerator_type in AcceleratorManager.manager_register:
            return AcceleratorManager.manager_register[
                accelerator_type
            ].get_accelerator_model()
        raise ValueError(f"Unsupported accelerator type: {accelerator_type}")

    @staticmethod
    def get_accelerator_env_var(
        accelerator_type: AcceleratorType, visible_accelerators: list[str]
    ) -> dict[str, str]:
        """Get the environment variables related to the accelerator.

        Args:
            accelerator_type (AcceleratorType): The type of the accelerator.
            visible_accelerators (List[str]): A list of visible accelerator IDs.

        Returns:
            Dict[str, str]: A dictionary containing the accelerator environment variables.
        """
        env_vars = {}
        if accelerator_type in AcceleratorManager.manager_register:
            manager = AcceleratorManager.manager_register[accelerator_type]
            env_vars = manager.get_accelerator_env_var(visible_accelerators)
        return env_vars

    @staticmethod
    def get_worker_local_env_var(
        accelerator_type: AcceleratorType, visible_accelerators: list[int]
    ) -> dict[str, str]:
        """Get the environment variables a worker resolves on its own node.

        Args:
            accelerator_type (AcceleratorType): The type of the accelerator.
            visible_accelerators (List[int]): The worker's accelerator IDs.

        Returns:
            Dict[str, str]: The environment variables to set in the worker process.
        """
        env_vars = {}
        if accelerator_type in AcceleratorManager.manager_register:
            manager = AcceleratorManager.manager_register[accelerator_type]
            env_vars = manager.get_worker_local_env_var(visible_accelerators)
        return env_vars

    @staticmethod
    def get_visible_devices(accelerator_type: AcceleratorType) -> list[int]:
        """Get the visible device environment variable based on accelerator type.

        Args:
            accelerator_type (AcceleratorType): The type of the accelerator.

        Returns:
            List[int]: A list of visible device IDs.

        """
        visible_devices = []
        if accelerator_type in AcceleratorManager.manager_register:
            manager = AcceleratorManager.manager_register[accelerator_type]
            visible_devices = manager.get_visible_devices()
        return visible_devices

    @staticmethod
    def get_ccl_backend(accelerator_type: AcceleratorType):
        """Get the CCL backend based on the accelerator type.

        Args:
            accelerator_type (AcceleratorType): The type of the accelerator.

        Returns:
            str: The CCL backend.
        """
        if accelerator_type == AcceleratorType.NO_ACCEL:
            return None
        elif accelerator_type in AcceleratorManager.manager_register:
            manager = AcceleratorManager.manager_register[accelerator_type]
            return manager.get_ccl_backend()
        raise ValueError(f"Unsupported accelerator type: {accelerator_type}")

    @staticmethod
    def get_ccl_env_vars(accelerator_type: AcceleratorType) -> dict[str, str]:
        """Return default CCL environment variables for ``accelerator_type``.

        Args:
            accelerator_type (AcceleratorType): The type of the accelerator.

        Returns:
            dict[str, str]: Default CCL environment variables to apply.
        """
        if accelerator_type in AcceleratorManager.manager_register:
            manager = AcceleratorManager.manager_register[accelerator_type]
            return manager.get_ccl_env_vars()
        return {}

    @staticmethod
    def supports_native_ccl(accelerator_type: AcceleratorType) -> bool:
        """Return whether the accelerator's native CCL backend is available.

        Args:
            accelerator_type (AcceleratorType): The type of the accelerator.

        Returns:
            bool: ``True`` when the installed runtime ships the CCL backend.
        """
        if accelerator_type == AcceleratorType.NO_ACCEL:
            return False
        if accelerator_type in AcceleratorManager.manager_register:
            manager = AcceleratorManager.manager_register[accelerator_type]
            return manager.supports_native_ccl()
        return True

    @staticmethod
    def get_ccl_disable_config_field(
        accelerator_type: AcceleratorType,
    ) -> Optional[str]:
        """Get the ``CollectiveConfig`` field that forces host staging.

        Args:
            accelerator_type (AcceleratorType): The type of the accelerator.

        Returns:
            Optional[str]: The field name, or ``None`` when there is no escape valve.
        """
        if accelerator_type in AcceleratorManager.manager_register:
            manager = AcceleratorManager.manager_register[accelerator_type]
            return manager.get_ccl_disable_config_field()
        return None

    @staticmethod
    def supports_tensor_ipc(accelerator_type: AcceleratorType) -> bool:
        """Return whether ``accelerator_type`` supports native tensor IPC handles.

        Args:
            accelerator_type (AcceleratorType): The type of the accelerator.

        Returns:
            bool: ``True`` if native same-device tensor IPC handles are supported.
        """
        if accelerator_type in AcceleratorManager.manager_register:
            manager = AcceleratorManager.manager_register[accelerator_type]
            return manager.supports_tensor_ipc()
        return False

    @staticmethod
    def supports_cached_pinned_host_memory(
        accelerator_type: AcceleratorType,
    ) -> bool:
        """Return whether CPU reads from pinned host memory are cacheable on ``accelerator_type``.

        Args:
            accelerator_type (AcceleratorType): The type of the accelerator.

        Returns:
            bool: ``True`` if page-locked host memory supports cached CPU reads.
        """
        if accelerator_type in AcceleratorManager.manager_register:
            manager = AcceleratorManager.manager_register[accelerator_type]
            return manager.supports_cached_pinned_host_memory()
        return True

    @staticmethod
    def get_device_ipc_runtime(
        accelerator_type: AcceleratorType,
    ) -> Optional[DeviceIpcRuntime]:
        """Return the raw device-memory IPC runtime for ``accelerator_type``, or ``None``."""
        if accelerator_type in AcceleratorManager.manager_register:
            manager = AcceleratorManager.manager_register[accelerator_type]
            return manager.get_device_ipc_runtime()
        return None

    @staticmethod
    def get_ccl_socket_ifname_env_var(accelerator_type: AcceleratorType):
        """Get the network socket interface name environment variable based on the accelerator type.

        Args:
            accelerator_type (AcceleratorType): The type of the accelerator.

        Returns:
            str: The network socket interface name environment variable.
        """
        if accelerator_type == AcceleratorType.NO_ACCEL:
            return "GLOO_SOCKET_IFNAME"
        elif accelerator_type in AcceleratorManager.manager_register:
            manager = AcceleratorManager.manager_register[accelerator_type]
            return manager.get_ccl_socket_ifname_env_var()
        raise ValueError(f"Unsupported accelerator type: {accelerator_type}")

    @staticmethod
    def get_torch_platform(accelerator_type: AcceleratorType) -> torch.cuda:
        """Get the PyTorch platform module based on the accelerator type."""
        if accelerator_type == AcceleratorType.NO_ACCEL:
            return None
        elif accelerator_type in AcceleratorManager.manager_register:
            manager = AcceleratorManager.manager_register[accelerator_type]
            return manager.get_torch_platform()
        raise ValueError(f"Unsupported accelerator type: {accelerator_type}")

    @staticmethod
    def setup_worker_torch(accelerator_type: AcceleratorType) -> None:
        """Install torch adaptations for a worker process on this accelerator."""
        manager = AcceleratorManager.manager_register.get(accelerator_type)
        if manager is not None:
            manager.setup_worker_torch()

    @staticmethod
    def get_device_type(accelerator_type: AcceleratorType) -> str | None:
        """Get the device type based on the accelerator type."""
        if accelerator_type == AcceleratorType.NO_ACCEL:
            return None
        elif accelerator_type in AcceleratorManager.manager_register:
            manager = AcceleratorManager.manager_register[accelerator_type]
            return manager.get_device_type()
        raise ValueError(f"Unsupported accelerator type: {accelerator_type}")

    @staticmethod
    def get_accel_pg_options(
        accelerator_type: AcceleratorType, options: Optional["ConnectionOptions"]
    ):
        """Get the accelerator CCL process group options based on the accelerator type."""
        if accelerator_type == AcceleratorType.NO_ACCEL:
            return None
        elif accelerator_type in AcceleratorManager.manager_register:
            manager = AcceleratorManager.manager_register[accelerator_type]
            return manager.get_accel_pg_options(options=options)
        raise ValueError(f"Unsupported accelerator type: {accelerator_type}")

    @staticmethod
    def start_profiling(
        accelerator_type: AcceleratorType, step_idx: Optional[int] = None
    ) -> None:
        """Open a step-gated profiling capture window for the given accelerator."""
        if accelerator_type in AcceleratorManager.manager_register:
            AcceleratorManager.manager_register[accelerator_type].start_profiling(
                step_idx
            )

    @staticmethod
    def stop_profiling(accelerator_type: AcceleratorType) -> None:
        """Close the current profiling capture window for the given accelerator."""
        if accelerator_type in AcceleratorManager.manager_register:
            AcceleratorManager.manager_register[accelerator_type].stop_profiling()

    @staticmethod
    def profiling_range(
        accelerator_type: AcceleratorType,
        label: str,
        color: Optional[str] = None,
        domain: Optional[str] = None,
    ):
        """Return a context manager that annotates a code region for profiling.

        Dispatches to the registered manager for the given accelerator type.
        Falls back to a no-op context manager when no manager is registered.
        """
        if accelerator_type in AcceleratorManager.manager_register:
            return AcceleratorManager.manager_register[
                accelerator_type
            ].profiling_range(label, color=color, domain=domain)
        return contextlib.nullcontext()


def _register_builtins() -> None:
    """Ensure built-in accelerator managers are registered on direct module import."""
    from . import _ensure_builtin_managers_registered

    _ensure_builtin_managers_registered()


_register_builtins()
