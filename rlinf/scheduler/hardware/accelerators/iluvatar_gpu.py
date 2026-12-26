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
    from ...connection import ConnectionOptions

_TO_OPTION_NAMES = ("non_blocking", "copy", "memory_format")


def _torch():
    import torch

    return torch


def _device_kind(device) -> str:
    # ``bool`` is an ``int``, but ``Tensor.to(False)`` casts to bool.
    if device is None or isinstance(device, bool):
        return ""
    if isinstance(device, int):
        return "cuda"
    if isinstance(device, str):
        return device.split(":", 1)[0].lower()
    kind = getattr(device, "type", "")
    return kind if isinstance(kind, str) else ""


def _is_accelerator_device(device) -> bool:
    return _device_kind(device) not in ("", "cpu", "meta")


def _default_device(torch_mod):
    get_default = getattr(torch_mod, "get_default_device", None)
    if get_default is None:
        return torch_mod.device("cpu")
    try:
        return get_default()
    except (AssertionError, RuntimeError):
        return torch_mod.device("cpu")


def _split_to_call(args: tuple, kwargs: dict, torch_mod):
    """Return ``(device, dtype, options)`` for a ``Tensor.to`` call.

    ``None`` means the call is not the device or dtype overload, so the
    original arguments must be forwarded unchanged.
    """
    device = kwargs.get("device")
    dtype = kwargs.get("dtype")
    consumed = 0
    if args:
        first = args[0]
        if isinstance(first, bool):
            return None
        if isinstance(first, torch_mod.Tensor):
            device = first.device
            dtype = first.dtype
            consumed = 1
        elif isinstance(first, torch_mod.dtype):
            dtype = first
            consumed = 1
        else:
            device = first
            consumed = 1
            if len(args) > 1:
                second = args[1]
                # ``nn.Module.to`` passes an omitted dtype as None.
                if second is None or isinstance(second, torch_mod.dtype):
                    if isinstance(second, torch_mod.dtype):
                        dtype = second
                    consumed = 2
                else:
                    return None
    options = {}
    rest = list(args[consumed:])
    for name in _TO_OPTION_NAMES:
        if name in kwargs:
            options[name] = kwargs[name]
        elif rest:
            options[name] = rest.pop(0)
    return device, dtype, options


def _rewrite_float64_to(tensor, args: tuple, kwargs: dict, torch_mod=None):
    """Return ``(args, kwargs)`` that copy float64 onto the accelerator as float32.

    ``None`` means the original ``Tensor.to`` arguments stay as the caller wrote them.
    """
    torch_mod = torch_mod or _torch()
    parsed = _split_to_call(args, kwargs, torch_mod)
    if parsed is None:
        return None
    device, dtype, options = parsed
    target = tensor.device if device is None else device
    if not _is_accelerator_device(target):
        return None
    result_dtype = tensor.dtype if dtype is None else dtype
    if result_dtype == torch_mod.float64:
        options["device"] = target
        options["dtype"] = torch_mod.float32
        return (), options
    if tensor.dtype == torch_mod.float64 and result_dtype.is_floating_point:
        options["device"] = target
        options["dtype"] = result_dtype
        return (), options
    return None


_USE_DEFAULT_DTYPE = object()


def _python_uses_default_float(value) -> bool:
    """Return whether ``torch.tensor`` would take the default dtype from ``value``."""
    if isinstance(value, bool):
        return False
    if isinstance(value, float):
        return True
    if isinstance(value, int):
        return False
    if isinstance(value, (list, tuple)):
        return any(_python_uses_default_float(item) for item in value)
    return False


def _inferred_float_dtype(value, torch_mod):
    """Return the floating dtype a factory would infer from ``value``.

    Python ints and bools stay integral. A Python float uses the default dtype.
    """
    if isinstance(value, torch_mod.Tensor):
        return value.dtype
    np_dtype = getattr(value, "dtype", None)
    kind = getattr(np_dtype, "kind", None) if np_dtype is not None else None
    if kind == "f" and getattr(np_dtype, "itemsize", None) == 8:
        return torch_mod.float64
    if kind == "f":
        return torch_mod.float32
    if kind is not None:
        return None
    if _python_uses_default_float(value):
        return torch_mod.get_default_dtype()
    return None


def _rewrite_factory_kwargs(
    kwargs: dict, torch_mod=None, inferred_dtype=_USE_DEFAULT_DTYPE
):
    """Return kwargs that allocate float32 when a factory would place float64 on the accelerator.

    ``None`` means the caller's dtype and device stay as written. CPU and meta
    stay float64. A float64 ``out`` buffer keeps its dtype. A float32 ``out``
    buffer on the accelerator keeps the call on that dtype.
    """
    torch_mod = torch_mod or _torch()
    out = kwargs.get("out")
    if out is not None:
        if (
            kwargs.get("dtype") == torch_mod.float64
            and getattr(out, "dtype", None) == torch_mod.float32
            and _is_accelerator_device(getattr(out, "device", None))
        ):
            rewritten = dict(kwargs)
            rewritten["dtype"] = torch_mod.float32
            return rewritten
        return None
    dtype = kwargs.get("dtype", None)
    if dtype is None:
        dtype = (
            torch_mod.get_default_dtype()
            if inferred_dtype is _USE_DEFAULT_DTYPE
            else inferred_dtype
        )
    if dtype != torch_mod.float64:
        return None
    device = kwargs.get("device", None)
    if device is None:
        device = _default_device(torch_mod)
    if not _is_accelerator_device(device):
        return None
    rewritten = dict(kwargs)
    rewritten["dtype"] = torch_mod.float32
    return rewritten


def _cast_float64_before_copy(tensor, original_to):
    """Return ``tensor`` as float32 on its current device.

    CoreX can zero a float64 value when that value is the source of a copy
    onto the accelerator, including ``to(device, dtype=float32)``.
    """
    torch_mod = _torch()
    if tensor.dtype != torch_mod.float64:
        return tensor
    return original_to(tensor, dtype=torch_mod.float32)


def _factory_source(args: tuple, kwargs: dict):
    """Return the data argument of ``torch.tensor`` or ``torch.as_tensor``."""
    if args:
        return args[0]
    return kwargs.get("data")


def _rewrite_tensor_factory(args: tuple, kwargs: dict, torch_mod=None):
    """Rewrite ``torch.tensor`` and ``torch.as_tensor`` that would land float64 on the accelerator."""
    torch_mod = torch_mod or _torch()
    inferred = None
    if kwargs.get("dtype") is None:
        source = _factory_source(args, kwargs)
        if source is not None:
            inferred = _inferred_float_dtype(source, torch_mod)
    return _rewrite_factory_kwargs(kwargs, torch_mod, inferred)


def _rewrite_full_factory(args: tuple, kwargs: dict, torch_mod=None):
    """Rewrite ``torch.full`` when its fill value would land float64 on the accelerator.

    An integer or bool fill keeps the caller's dtype. A Python float uses the
    default dtype.
    """
    torch_mod = torch_mod or _torch()
    inferred = None
    if kwargs.get("dtype") is None:
        fill = args[1] if len(args) > 1 else kwargs.get("fill_value")
        if fill is not None:
            inferred = _inferred_float_dtype(fill, torch_mod)
    return _rewrite_factory_kwargs(kwargs, torch_mod, inferred)


def _rewrite_reduction(tensor, args: tuple, kwargs: dict, torch_mod=None):
    """Return ``(cast_input, args, kwargs)`` for a float64 accelerator reduction.

    ``None`` means both the input dtype and the reduction dtype stay as written.
    ``cast_input`` is true when the tensor itself is float64 and must be
    downcast before the reduction.
    """
    torch_mod = torch_mod or _torch()
    if not isinstance(tensor, torch_mod.Tensor):
        return None
    if not _is_accelerator_device(tensor.device):
        return None
    cast_input = tensor.dtype == torch_mod.float64
    new_kwargs = kwargs
    # ``dtype`` is keyword-only on ``sum``, ``mean``, and ``var``.
    if kwargs.get("dtype") == torch_mod.float64:
        new_kwargs = dict(kwargs)
        new_kwargs["dtype"] = torch_mod.float32
    elif not cast_input:
        return None
    return cast_input, args, new_kwargs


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
    # One ``ixsmi -L`` listing is reused by the device count and the model name.
    # ``None`` is a cached failure. The sentinel means the listing was never read.
    _GPU_LIST_UNSET: object = object()
    _gpu_list_output: object = _GPU_LIST_UNSET
    _FLOAT64_MODEL_RE = re.compile(r"(?<![A-Z0-9])V(?:150|100|50)(?![0-9])")
    _GPU_LINE_RE = re.compile(r"^GPU\s+\d+:\s+([^\n(]+)", re.MULTILINE)
    _float64_patch_installed = False

    @classmethod
    def _is_iluvatar_node(cls) -> bool:
        """Report whether this process is on a CoreX node without initializing CUDA.

        Enumeration keeps the first manager that reports a device, and CoreX
        torch uses ``torch.cuda``. Detect the vendor install or ``ixsmi`` so
        importing the scheduler on an NVIDIA node does not call ``torch.cuda``.
        """
        return (
            os.path.isdir("/usr/local/corex")
            or bool(os.environ.get("COREX_PATH"))
            or cls._ixsmi_path() is not None
        )

    @classmethod
    def _ixsmi_path(cls) -> Optional[str]:
        override = os.environ.get("IXSMI_PATH")
        if override and os.path.isfile(override) and os.access(override, os.X_OK):
            return override
        found = shutil.which("ixsmi")
        if found:
            return found
        corex_path = os.environ.get("COREX_PATH")
        candidates = cls._IXSMI_CANDIDATES
        if corex_path:
            candidates = (os.path.join(corex_path, "bin", "ixsmi"), *candidates)
        for candidate in candidates:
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
    def _read_gpu_list(cls) -> Optional[str]:
        if cls._gpu_list_output is not cls._GPU_LIST_UNSET:
            cached = cls._gpu_list_output
            if isinstance(cached, str):
                return cached
            return None
        if not cls._is_iluvatar_node():
            cls._gpu_list_output = None
            return None
        output = cls._run_ixsmi(["-L"])
        cls._gpu_list_output = output
        return output

    @classmethod
    def _model_from_worker_env(cls) -> Optional[str]:
        raw = os.environ.get("ACCELERATOR_MODEL", "")
        prefix = f"{AcceleratorType.ILUVATAR_GPU.value}:"
        if not raw.startswith(prefix):
            return None
        name = raw[len(prefix) :].replace(":", "").strip()
        return name or "UNKNOWN"

    @classmethod
    def get_num_devices(cls) -> int:
        """Return the number of Iluvatar GPUs on the node."""
        output = cls._read_gpu_list()
        if not output:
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
        from_env = cls._model_from_worker_env()
        if from_env is not None:
            return from_env
        output = cls._read_gpu_list()
        if not output:
            return "UNKNOWN"
        match = cls._GPU_LINE_RE.search(output)
        if match is None:
            return "UNKNOWN"
        name = match.group(1).replace(":", "").strip()
        return name or "UNKNOWN"

    @staticmethod
    def get_accelerator_env_var(visible_accelerators: list[str]) -> dict[str, str]:
        """Get the environment variables related to the accelerator.

        Args:
            visible_accelerators (list[str]): A list of visible accelerator IDs.

        Returns:
            dict[str, str]: A dictionary containing the accelerator environment variables.
        """
        return {
            "CUDA_VISIBLE_DEVICES": ",".join(visible_accelerators),
            "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
        }

    @staticmethod
    def get_visible_devices() -> list[int]:
        """Get the visible device IDs.

        Returns:
            list[int]: A list of visible device IDs.
        """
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

    @classmethod
    def casts_float64_to_float32(cls) -> bool:
        """Return whether this CoreX model downcasts float64 to float32.

        BI-V150, BI-V150S, MR-V100, and MR-V50 warn on float64 copies and can
        return zeros from float64 reductions. The model name must contain a
        ``V50``, ``V100``, or ``V150`` token that is not part of a longer
        number. BI-V200 and TG-V300 keep float64.
        """
        return cls._FLOAT64_MODEL_RE.search(cls.get_accelerator_model()) is not None

    @classmethod
    def setup_worker_torch(cls) -> None:
        """Downcast float64 accelerator copies and reductions on V50, V100, and V150.

        CPU and meta tensors stay float64. ``with torch.device`` and
        ``set_default_device`` still select the device. ``Tensor.to`` accepts
        ``tensor=``, and ``torch.sum``, ``torch.mean``, and ``torch.var`` accept
        ``input=``. ``Tensor.cuda`` with no device uses the current CUDA device.
        ``Tensor.to``, ``Tensor.cuda``, and the factories ``tensor``,
        ``as_tensor``, ``linspace``, ``zeros``, ``ones``, ``empty``, and ``full``
        place float32 on the accelerator. A float64 tensor is cast to float32
        on its current device before that copy. That includes a NumPy float64
        source, a keyword ``data=`` source, and a float64 ``dtype`` selected by
        the default device. Python ints, bools, and an integer ``full`` value
        keep their dtype. A float64 ``out`` buffer keeps its dtype. A float32
        ``out`` buffer on the accelerator keeps the call on float32. ``sum``,
        ``mean``, and ``var`` downcast a float64 input or a float64 ``dtype``
        before the reduction. A second call leaves the wrappers in place.
        """
        if not cls.casts_float64_to_float32() or cls._float64_patch_installed:
            return
        import torch
        from torch.utils._device import _device_constructors

        # ``with torch.device`` injects a device only for the factory functions
        # captured here. Capture them before the names below are replaced.
        _device_constructors()

        original_to = torch.Tensor.to
        original_double = torch.Tensor.double
        original_cuda = torch.Tensor.cuda

        def _to(self, *args, **kwargs):
            call_args = args
            call_kwargs = kwargs
            if "tensor" in kwargs:
                if args:
                    return original_to(self, *args, **kwargs)
                call_kwargs = dict(kwargs)
                call_args = (call_kwargs.pop("tensor"),)
            rewritten = _rewrite_float64_to(self, call_args, call_kwargs, torch)
            if rewritten is None:
                return original_to(self, *args, **kwargs)
            new_args, new_kwargs = rewritten
            source = _cast_float64_before_copy(self, original_to)
            return original_to(source, *new_args, **new_kwargs)

        def _double(tensor, memory_format=torch.preserve_format):
            if _is_accelerator_device(tensor.device):
                return original_to(
                    tensor, dtype=torch.float32, memory_format=memory_format
                )
            return original_double(tensor, memory_format=memory_format)

        def _cuda(
            tensor,
            device=None,
            non_blocking=False,
            memory_format=torch.preserve_format,
        ):
            if tensor.dtype == torch.float64:
                tensor = _cast_float64_before_copy(tensor, original_to)
            return original_cuda(
                tensor,
                device=device,
                non_blocking=non_blocking,
                memory_format=memory_format,
            )

        def _apply_reduction(original, tensor, args, kwargs):
            plan = _rewrite_reduction(tensor, args, kwargs, torch)
            if plan is None:
                return original(tensor, *args, **kwargs)
            cast_input, new_args, new_kwargs = plan
            if cast_input:
                tensor = original_to(tensor, dtype=torch.float32)
            return original(tensor, *new_args, **new_kwargs)

        def _tensor_reduction(original):
            def _reduced(self, *args, **kwargs):
                return _apply_reduction(original, self, args, kwargs)

            return _reduced

        def _torch_reduction(original):
            def _reduced(input, *args, **kwargs):
                return _apply_reduction(original, input, args, kwargs)

            return _reduced

        def _factory(original, rewrite):
            def _allocated(*args, **kwargs):
                rewritten = rewrite(args, kwargs, torch)
                if rewritten is None:
                    return original(*args, **kwargs)
                return original(*args, **rewritten)

            return _allocated

        def _alloc_factory(original):
            return _factory(
                original,
                lambda _args, kwargs, torch_mod: _rewrite_factory_kwargs(
                    kwargs, torch_mod
                ),
            )

        replacements = (
            (torch.Tensor, "to", _to),
            (torch.Tensor, "double", _double),
            (torch.Tensor, "cuda", _cuda),
            (torch.Tensor, "sum", _tensor_reduction(torch.Tensor.sum)),
            (torch.Tensor, "mean", _tensor_reduction(torch.Tensor.mean)),
            (torch.Tensor, "var", _tensor_reduction(torch.Tensor.var)),
            (torch, "sum", _torch_reduction(torch.sum)),
            (torch, "mean", _torch_reduction(torch.mean)),
            (torch, "var", _torch_reduction(torch.var)),
            (torch, "tensor", _factory(torch.tensor, _rewrite_tensor_factory)),
            (torch, "as_tensor", _factory(torch.as_tensor, _rewrite_tensor_factory)),
            (torch, "linspace", _alloc_factory(torch.linspace)),
            (torch, "zeros", _alloc_factory(torch.zeros)),
            (torch, "ones", _alloc_factory(torch.ones)),
            (torch, "empty", _alloc_factory(torch.empty)),
            (torch, "full", _factory(torch.full, _rewrite_full_factory)),
        )
        for owner, name, wrapper in replacements:
            setattr(owner, name, wrapper)
        cls._float64_patch_installed = True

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
    def supports_tensor_ipc() -> bool:
        """Return whether CUDA-compatible cross-process tensor IPC handles are supported."""
        return True

    @staticmethod
    def get_device_type() -> str:
        """Get the device type.

        Returns:
            str: The device type.
        """
        return "cuda"

    @staticmethod
    def get_accel_pg_options(options: Optional["ConnectionOptions"]):
        """Get the accelerator CCL process group options.

        Args:
            options (Optional[ConnectionOptions]): The options for the
                connection.

        Returns:
            None: CoreX uses the default NCCL process group options.
        """
        return None
