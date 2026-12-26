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

"""Configuration validation and parsing for ``PyTorchProfiler``."""

from __future__ import annotations

import sys
from typing import Any, Optional

from .backend import _check_npu_enum, _npu_available, _npu_unavailable_message

_PROFILER_CONFIG_FIELDS = frozenset(
    {
        "output_dir",
        "activities",
        "device",
        "steps",
        "max_calls",
        "profiler_level",
        "aic_metrics",
        "record_shapes",
        "profile_memory",
        "with_stack",
        "with_flops",
        "with_modules",
        "export_tensorboard",
        "export_chrome_trace",
        "chrome_filename_prefix",
        "schedule_warmup",
        "schedule_active",
        "schedule_repeat",
    }
)


def _validate_npu_options(profiler_level: str, aic_metrics: str) -> None:
    """Validate NPU-only profiler options when torch_npu is loaded."""
    if "torch_npu" not in sys.modules:
        return
    import torch_npu.profiler as npu_profiler

    _check_npu_enum(npu_profiler.ProfilerLevel, profiler_level, "profiler_level")
    _check_npu_enum(npu_profiler.AiCMetrics, aic_metrics, "aic_metrics")


def _parse_steps(steps: Any) -> Optional[tuple[int, ...]]:
    if steps is None:
        return None
    expected = "a non-empty list of non-negative ints"
    if isinstance(steps, (str, bytes)):
        raise ValueError(f"Expected profiler steps to be {expected}, got {steps!r}.")
    try:
        items = list(steps)
    except TypeError as error:
        raise ValueError(
            f"Expected profiler steps to be {expected}, got {steps!r}."
        ) from error
    if not items:
        raise ValueError(f"Expected profiler steps to be {expected}, got {steps!r}.")
    parsed: list[int] = []
    for step in items:
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError(
                f"Expected profiler steps entries to be non-negative ints, got {step!r}."
            )
        parsed.append(step)
    return tuple(parsed)


def _parse_max_calls(max_calls: Any) -> Optional[int]:
    if max_calls is None:
        return None
    if isinstance(max_calls, bool) or not isinstance(max_calls, int) or max_calls <= 0:
        raise ValueError(
            f"Expected profiler max_calls to be a positive int or None, got {max_calls!r}."
        )
    return max_calls


def parse_profiler_config(
    profiler_config: Optional[dict[str, Any]],
    *,
    default_output_dir: Optional[str] = None,
    device: Optional[str] = None,
    role: Optional[str] = None,
) -> dict[str, Any]:
    """Validate a profiler config block and return ``PyTorchProfiler`` kwargs."""
    config = dict(profiler_config or {})
    unknown_params = set(config) - _PROFILER_CONFIG_FIELDS
    if unknown_params:
        raise ValueError(f"Unknown profiler parameters: {sorted(unknown_params)}")

    output_dir = config.pop("output_dir", None) or default_output_dir
    if output_dir is None:
        raise ValueError(
            "Profiler output_dir is required; set profiler.output_dir or pass "
            "default_output_dir."
        )
    steps = _parse_steps(config.pop("steps", None))
    max_calls = _parse_max_calls(config.pop("max_calls", None))
    resolved_device = config.pop("device", None) or device or "auto"
    if resolved_device == "npu" and not _npu_available():
        raise ValueError(_npu_unavailable_message(role))
    activities = config.pop("activities", None)
    if activities is None:
        activities = ["cpu", "cuda"]
    if isinstance(activities, (str, bytes)):
        raise ValueError(
            f"Expected profiler activities to be a list of strings, got {activities!r}."
        )
    activities = list(activities)
    for activity in activities:
        if not isinstance(activity, str):
            raise ValueError(
                f"Expected profiler activities entries to be strings, got {activity!r}."
            )
    profiler_level = str(config.pop("profiler_level", "Level1"))
    aic_metrics = str(config.pop("aic_metrics", "PipeUtilization"))
    _validate_npu_options(profiler_level, aic_metrics)

    return {
        "output_dir": str(output_dir),
        "activities": activities,
        "device": resolved_device,
        "steps": steps,
        "max_calls": max_calls,
        "profiler_level": profiler_level,
        "aic_metrics": aic_metrics,
        "schedule_warmup": config.pop("schedule_warmup", 1),
        "schedule_active": config.pop("schedule_active", 3),
        "schedule_repeat": config.pop("schedule_repeat", 2),
        "record_shapes": config.pop("record_shapes", False),
        "profile_memory": config.pop("profile_memory", True),
        "with_stack": config.pop("with_stack", False),
        "with_flops": config.pop("with_flops", True),
        "with_modules": config.pop("with_modules", False),
        "export_tensorboard": config.pop("export_tensorboard", True),
        "export_chrome_trace": config.pop("export_chrome_trace", True),
        "chrome_filename_prefix": str(
            config.pop("chrome_filename_prefix", "chrome_trace")
        ),
    }
