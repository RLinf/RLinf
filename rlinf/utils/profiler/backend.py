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

"""Profiler backends for torch and torch_npu."""

from __future__ import annotations

import inspect
import os
import re
from typing import Any, Callable, Optional

import torch
from torch.profiler import (
    ProfilerActivity,
    profile,
    tensorboard_trace_handler,
)

from rlinf.scheduler import Worker
from rlinf.utils.logging import get_logger

logger = get_logger()


class _ProfilerBackend:
    """Adapter that keeps vendor profiler details out of ``PyTorchProfiler``."""

    name: str = ""

    def resolve_activities(self, names: list[str]) -> list[Any]:
        raise NotImplementedError

    def make_profile(
        self,
        *,
        activities: list[Any],
        trace_dir: Optional[str] = None,
        chrome_path: Optional[str] = None,
        **kwargs: Any,
    ) -> Any:
        raise NotImplementedError

    def export_chrome_trace(self, profiler: Any, path: str) -> bool:
        raise NotImplementedError

    def _chrome_handler(self, chrome_path: str) -> Callable[[Any], None]:
        def on_trace_ready(profiler: Any) -> None:
            self.export_chrome_trace(profiler, chrome_path)

        return on_trace_ready

    def sanitize_output_dir(self, path: str) -> str:
        return path


class _TorchBackend(_ProfilerBackend):
    """``torch.profiler`` backend for CPU and CUDA activities."""

    def __init__(self, device: str) -> None:
        self.name = device

    def resolve_activities(self, names: list[str]) -> list[ProfilerActivity]:
        activities: list[ProfilerActivity] = []
        for name in names:
            key = name.lower()
            if key == "cpu":
                activities.append(ProfilerActivity.CPU)
            elif key == "cuda":
                if torch.cuda.is_available():
                    activities.append(ProfilerActivity.CUDA)
                else:
                    logger.warning(
                        "Profiler activity 'cuda' requested but CUDA is not "
                        "available; skipping it."
                    )
            else:
                raise ValueError(
                    f"Unsupported profiler activity {name!r} for device "
                    f"{self.name!r}; expected 'cpu' or 'cuda'."
                )
        return activities

    def make_profile(
        self,
        *,
        activities: list[ProfilerActivity],
        trace_dir: Optional[str] = None,
        chrome_path: Optional[str] = None,
        **kwargs: Any,
    ) -> Any:
        if trace_dir is not None:
            on_trace_ready = tensorboard_trace_handler(dir_name=trace_dir)
        elif chrome_path is not None:
            on_trace_ready = self._chrome_handler(chrome_path)
        else:
            on_trace_ready = None
        return profile(activities=activities, on_trace_ready=on_trace_ready, **kwargs)

    def export_chrome_trace(self, profiler: Any, path: str) -> bool:
        platform = Worker.torch_platform
        if platform is not None and platform.is_available():
            platform.synchronize()
        try:
            profiler.export_chrome_trace(path)
        except Exception as error:  # noqa: BLE001 - export is best-effort
            logger.warning(f"Failed to export Chrome trace to {path}: {error}")
            return False
        return True


def _check_npu_enum(enum_type: Any, value: str, name: str) -> None:
    try:
        getattr(enum_type, value)
    except AttributeError as error:
        raise ValueError(
            f"Unknown profiler {name}={value!r}; expected a torch_npu enum member name."
        ) from error


class _NoopProfile:
    """Profiler stand-in for steps whose trace is discarded."""

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def __enter__(self) -> "_NoopProfile":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.stop()
        return False


class _TorchNpuBackend(_ProfilerBackend):
    """``torch_npu.profiler`` backend for Ascend NPU traces."""

    name = "npu"
    _INVALID_PATH_CHARS = re.compile(r"[^0-9A-Za-z_./\-\s~\u4e00-\u9fa5]")

    def __init__(
        self, profiler_level: str = "Level1", aic_metrics: str = "PipeUtilization"
    ) -> None:
        self.profiler_level = profiler_level
        self.aic_metrics = aic_metrics
        self._warned_cuda_mapping = False
        self._warned_options: set[str] = set()
        npu_profiler = self._module()
        _check_npu_enum(npu_profiler.ProfilerLevel, profiler_level, "profiler_level")
        _check_npu_enum(npu_profiler.AiCMetrics, aic_metrics, "aic_metrics")

    @staticmethod
    def _module():
        import torch_npu.profiler as npu_profiler

        return npu_profiler

    def _warn_once(self, message: str) -> None:
        if message not in self._warned_options:
            self._warned_options.add(message)
            logger.warning(message)

    def resolve_activities(self, names: list[str]) -> list[Any]:
        npu_profiler = self._module()
        activities: list[Any] = []
        for name in names:
            key = name.lower()
            if key == "cpu":
                activities.append(npu_profiler.ProfilerActivity.CPU)
            elif key in ("npu", "cuda"):
                if key == "cuda" and not self._warned_cuda_mapping:
                    self._warned_cuda_mapping = True
                    logger.warning(
                        "Profiler activity 'cuda' mapped to 'npu' on Ascend; "
                        "write 'npu' in activities to make the target explicit."
                    )
                activities.append(npu_profiler.ProfilerActivity.NPU)
            else:
                raise ValueError(
                    f"Unsupported profiler activity {name!r} for device 'npu'; "
                    "expected 'cpu' or 'npu'."
                )
        return activities

    def make_profile(
        self,
        *,
        activities: list[Any],
        trace_dir: Optional[str] = None,
        chrome_path: Optional[str] = None,
        record_shapes: bool,
        profile_memory: bool,
        with_stack: bool,
        with_flops: bool,
        with_modules: bool,
        **kwargs: Any,
    ) -> Any:
        npu_profiler = self._module()
        if trace_dir is not None:
            os.makedirs(trace_dir, exist_ok=True)
            on_trace_ready = npu_profiler.tensorboard_trace_handler(trace_dir)
        elif chrome_path is not None:
            on_trace_ready = self._chrome_handler(chrome_path)
        else:
            return _NoopProfile()
        try:
            experimental_config = npu_profiler._ExperimentalConfig
        except AttributeError as error:
            raise RuntimeError(
                "torch_npu.profiler._ExperimentalConfig is unavailable; upgrade "
                "torch_npu to a version that supports profiler_level and "
                "aic_metrics."
            ) from error
        options: dict[str, Any] = {
            "activities": activities,
            "on_trace_ready": on_trace_ready,
            "record_shapes": record_shapes,
            "profile_memory": profile_memory,
            "with_stack": with_stack,
            "with_modules": with_modules,
            "experimental_config": experimental_config(
                profiler_level=getattr(npu_profiler.ProfilerLevel, self.profiler_level),
                aic_metrics=getattr(npu_profiler.AiCMetrics, self.aic_metrics),
            ),
        }
        accepted = inspect.signature(npu_profiler.profile).parameters
        if "with_flops" in accepted:
            options["with_flops"] = with_flops
        elif with_flops:
            self._warn_once(
                "Profiler option with_flops is not supported by this torch_npu "
                "version; ignored."
            )
        return npu_profiler.profile(
            **{key: value for key, value in options.items() if key in accepted}
        )

    def export_chrome_trace(self, profiler: Any, path: str) -> bool:
        try:
            export = profiler.export_chrome_trace
        except AttributeError:
            logger.warning(
                "The NPU profiler does not expose export_chrome_trace; read "
                "trace_view.json from the on_trace_ready output directory "
                f"instead of expecting {path}."
            )
            return False
        try:
            export(path)
        except Exception as error:  # noqa: BLE001 - export is best-effort
            logger.warning(f"Failed to export NPU Chrome trace to {path}: {error}")
            return False
        return True

    def sanitize_output_dir(self, path: str) -> str:
        return self._INVALID_PATH_CHARS.sub("_", path)


def _npu_available() -> bool:
    """Return whether the active worker platform is an available NPU."""
    if Worker.torch_device_type != "npu":
        return False
    platform = Worker.torch_platform
    return platform is not None and bool(platform.is_available())


def _default_device() -> str:
    """Resolve ``auto`` from the worker's accelerator type."""
    device_type = Worker.torch_device_type
    if device_type == "npu":
        return "npu"
    if device_type is None:
        return "cpu"
    return "cuda"


def _npu_unavailable_message(role: Optional[str]) -> str:
    prefix = f"{role}.profiler: " if role else ""
    return (
        f"{prefix}device 'npu' requires an available NPU platform; "
        f"the active worker device type is {Worker.torch_device_type!r}."
    )


def _resolve_backend(
    device: str, *, profiler_level: str, aic_metrics: str
) -> _ProfilerBackend:
    if device == "auto":
        device = _default_device()
    if device == "npu":
        if not _npu_available():
            raise ValueError(_npu_unavailable_message(None))
        return _TorchNpuBackend(profiler_level=profiler_level, aic_metrics=aic_metrics)
    if device in ("cuda", "cpu"):
        return _TorchBackend(device)
    raise ValueError(
        f"Unknown profiler device {device!r}; expected one of "
        "'auto', 'cuda', 'npu', 'cpu'."
    )
