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

"""Profiler session and schedule/window lifecycle."""

from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any, Optional

import torch
from torch.profiler import schedule
from torch.profiler.profiler import ProfilerAction

from rlinf.utils.logging import get_logger

from . import backend as _backend
from .config import parse_profiler_config

logger = get_logger()


class PyTorchProfilerFunc:
    """
    Helper Class to create record_function and start/stop gracefully.
    """

    def __init__(self, name: str):
        self.context = torch.profiler.record_function(name)

    def start(self):
        self.context.__enter__()

    def stop(self):
        self.context.__exit__(None, None, None)


class PyTorchProfiler:
    """Backend-agnostic profiler for CPU, CUDA, and Ascend NPU.

    Two usage modes share one config and one output convention:

    - schedule mode (``steps`` is ``None``): ``init_fwd_bwd_schedule`` plus
      ``start()``/``stop()`` around each micro-batch.
    - step-window mode (``steps`` is a list): ``window(step, rank)`` around one
      training or rollout call.
    """

    def __init__(
        self,
        output_dir: str = "./profiler_output",
        activities: list[str] = ["cpu", "cuda"],
        device: str = "auto",
        steps: Optional[tuple[int, ...]] = None,
        max_calls: Optional[int] = None,
        profiler_level: str = "Level1",
        aic_metrics: str = "PipeUtilization",
        schedule_warmup: int = 1,
        schedule_active: int = 3,
        schedule_repeat: int = 2,
        record_shapes: bool = False,
        profile_memory: bool = True,
        with_stack: bool = False,
        with_flops: bool = True,
        with_modules: bool = False,
        export_tensorboard: bool = True,
        export_chrome_trace: bool = True,
        chrome_filename_prefix: str = "chrome_trace",
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._backend = _backend._resolve_backend(
            device, profiler_level=profiler_level, aic_metrics=aic_metrics
        )
        self.device = self._backend.name
        self._activities = list(
            dict.fromkeys(self._backend.resolve_activities(activities))
        )

        self.steps = set(steps) if steps is not None else None
        self.max_calls = max_calls
        self._calls = 0
        self._warned_excess_calls = False
        self._window_active = False

        self.record_shapes = record_shapes
        self.profile_memory = profile_memory
        self.with_stack = with_stack
        self.with_flops = with_flops
        self.with_modules = with_modules
        self.chrome_filename_prefix = chrome_filename_prefix
        self.export_tensorboard = export_tensorboard
        self.export_chrome_trace = export_chrome_trace

        self.fwd_bwd_step_counter = 0  # training's micro_batch steps
        self.fwd_step_counter = 0  # inference's micro_batch steps
        self.current_action = ProfilerAction.NONE  # schedule's status
        self.active_profiler = None  # current used profiler
        self.fwd_bwd_schedule = None  # schedule for training

        self.schedule_repeat = schedule_repeat
        self.schedule_active = schedule_active
        self.schedule_warmup = schedule_warmup
        self.schedule_wait = 0

    def _profile_kwargs(self) -> dict[str, Any]:
        return {
            "record_shapes": self.record_shapes,
            "profile_memory": self.profile_memory,
            "with_stack": self.with_stack,
            "with_flops": self.with_flops,
            "with_modules": self.with_modules,
        }

    def _chrome_trace_path(self, prefix: str, forward_only: bool) -> str:
        fname = prefix
        if torch.distributed.is_initialized():
            fname += f"_rank{torch.distributed.get_rank()}"
        fname = f"{fname}_{self.fwd_bwd_step_counter}.json"
        subdir = "fwd" if forward_only else "fwd_bwd"
        path = self.output_dir / subdir / fname
        path.parent.mkdir(parents=True, exist_ok=True)
        return self._backend.sanitize_output_dir(str(path))

    def _trace_target(self, forward_only: bool) -> tuple[Optional[str], Optional[str]]:
        if self.export_tensorboard:
            tb_dir = str(
                self.output_dir / "tensorboard" / ("fwd" if forward_only else "fwd_bwd")
            )
            return self._backend.sanitize_output_dir(tb_dir), None
        if self.export_chrome_trace:
            return None, self._chrome_trace_path(
                self.chrome_filename_prefix, forward_only
            )
        return None, None

    def init_fwd_bwd_schedule(self, num_minibatches: int = 0) -> None:
        schedule_wait = num_minibatches - self.schedule_warmup - self.schedule_active
        if self.fwd_bwd_schedule is None:
            self.schedule_wait = schedule_wait
            assert self.schedule_wait >= 0, (
                f"schedule_wait should greater than or equal to 0,got {self.schedule_wait}"
            )
            self.fwd_bwd_schedule = schedule(
                wait=self.schedule_wait,
                warmup=self.schedule_warmup,
                active=self.schedule_active,
                repeat=self.schedule_repeat,
            )
        else:
            assert schedule_wait == self.schedule_wait, (
                "num_minibatches changed, please create a new profiler instance,"
                f"old is {self.schedule_wait} new is {schedule_wait}"
            )

    def start(self, forward_only: bool = False) -> None:
        if self.active_profiler:
            raise RuntimeError(
                "Profiler is already running. Call stop() before start()."
            )

        if forward_only:
            if self.fwd_step_counter < self.schedule_repeat:
                trace_dir, chrome_path = self._trace_target(True)
            else:
                trace_dir, chrome_path = None, None
            self.active_profiler = self._backend.make_profile(
                activities=self._activities,
                trace_dir=trace_dir,
                chrome_path=chrome_path,
                **self._profile_kwargs(),
            )
            self.active_profiler.start()
        else:
            self.current_action = self.fwd_bwd_schedule(self.fwd_bwd_step_counter)
            if self.current_action != ProfilerAction.NONE:
                if self.current_action == ProfilerAction.RECORD_AND_SAVE:
                    trace_dir, chrome_path = self._trace_target(False)
                else:
                    trace_dir, chrome_path = None, None
                self.active_profiler = self._backend.make_profile(
                    activities=self._activities,
                    trace_dir=trace_dir,
                    chrome_path=chrome_path,
                    **self._profile_kwargs(),
                )
                self.active_profiler.start()

    def stop(self, forward_only: bool = False):
        if self.active_profiler:
            self.active_profiler.stop()
            self.active_profiler = None
        if forward_only:
            self.fwd_step_counter += 1
        else:
            self.fwd_bwd_step_counter += 1

    def should_profile(self, step: int) -> bool:
        """Return whether a window opened at ``step`` should be recorded."""
        if self.steps is None or int(step) not in self.steps:
            return False
        return self.max_calls is None or self._calls < self.max_calls

    def _window_dir(self, step: int, rank: int) -> str:
        path = self.output_dir / f"rank{rank}" / f"step{step}"
        return self._backend.sanitize_output_dir(str(path))

    @contextmanager
    def window(self, step: int, rank: int = 0):
        """Record one profiling window for ``step``; yields whether it is active."""
        # Nested step windows (for example a decorated override delegating to a
        # decorated base method) share one profiler instance and cannot nest.
        if self._window_active:
            yield False
            return
        if not self.should_profile(step):
            yield False
            return
        if (
            self.steps is not None
            and self._calls >= len(self.steps)
            and not self._warned_excess_calls
        ):
            self._warned_excess_calls = True
            logger.warning(
                f"Profiler recorded more than the {len(self.steps)} listed step(s); "
                "the caller's step did not advance, so the step gate may be ineffective."
            )
        out_dir = self._window_dir(step, rank)
        prof = self._backend.make_profile(
            activities=self._activities,
            trace_dir=out_dir,
            **self._profile_kwargs(),
        )
        self._calls += 1
        self._window_active = True
        try:
            with prof:
                yield True
        finally:
            self._window_active = False

    @asynccontextmanager
    async def async_window(self, step: int, rank: int = 0):
        """Async counterpart of :meth:`window` for coroutine step methods."""
        with self.window(step, rank):
            yield

    @classmethod
    def from_config(
        cls,
        profiler_config: Optional[dict[str, Any]],
        *,
        default_output_dir: Optional[str] = None,
        device: Optional[str] = None,
        role: Optional[str] = None,
    ) -> "PyTorchProfiler":
        """Build a profiler from a ``profiler`` config block.

        Args:
            profiler_config: Config block, or ``None`` to use defaults.
            default_output_dir: Output directory used when the config omits
                ``output_dir``.
            device: Backend override used when the config omits ``device``.
            role: Component name included in validation error messages.

        Returns:
            The configured profiler.
        """
        return cls(
            **parse_profiler_config(
                profiler_config,
                default_output_dir=default_output_dir,
                device=device,
                role=role,
            )
        )
