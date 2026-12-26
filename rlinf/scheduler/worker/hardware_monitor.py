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

"""Background hardware sampling for one Worker."""

from __future__ import annotations

import collections
import threading
import traceback
from typing import Callable

_HW_MAX_SAMPLES = 4096


class HardwareMonitor:
    """Sample a worker's device in a background thread and buffer windows."""

    def __init__(
        self,
        sample_fn: Callable[[], dict[str, float]],
        log_warning: Callable[[str], None],
        name: str,
    ) -> None:
        """Initialize the monitor.

        Args:
            sample_fn: Returns one device sample; may return an empty mapping.
            log_warning: Logs a one-time sampling or shutdown warning.
            name: Thread and diagnostic name.
        """
        self._sample_fn = sample_fn
        self._log_warning = log_warning
        self._name = name
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._interval = 1.0
        self._samples: collections.deque[dict[str, float]] = collections.deque(
            maxlen=_HW_MAX_SAMPLES
        )
        self._warned = False

    @property
    def running(self) -> bool:
        """Whether the sampler thread is alive."""
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def start(self, interval: float = 1.0) -> None:
        """Start sampling; idempotent while the thread is alive."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._interval = max(float(interval), 0.05)
            self._samples = collections.deque(maxlen=_HW_MAX_SAMPLES)
            self._warned = False
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run,
                name=self._name,
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        """Stop sampling and discard buffered samples."""
        with self._lock:
            self._stop_event.set()
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5)
            if thread.is_alive():
                self._log_warning(
                    f"Hardware monitor thread for {self._name} did not "
                    "exit within timeout."
                )
        with self._lock:
            self._thread = None
            self._samples.clear()

    def pop(self) -> dict[str, float]:
        """Drain and aggregate the samples buffered since the last call."""
        with self._lock:
            samples = list(self._samples)
            self._samples.clear()
        return self.aggregate(samples)

    @staticmethod
    def aggregate(samples: list[dict[str, float]]) -> dict[str, float]:
        """Reduce a window of samples to mean/max/min per metric key.

        Returns an empty dict when the window holds no samples, so a caller can
        tell "not collecting" from "collected zeros".
        """
        if not samples:
            return {}
        buckets: dict[str, list[float]] = collections.defaultdict(list)
        for sample in samples:
            for key, value in sample.items():
                buckets[key].append(float(value))
        out: dict[str, float] = {}
        for key, values in buckets.items():
            if not values:
                continue
            out[f"{key}/mean"] = sum(values) / len(values)
            out[f"{key}/max"] = max(values)
            out[f"{key}/min"] = min(values)
        out["samples"] = float(len(samples))
        return out

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                sample = self._sample_fn()
            except Exception:  # noqa: BLE001 - keep sampling on transient errors
                if not self._warned:
                    self._warned = True
                    self._log_warning(
                        "Hardware monitor sampling failed on "
                        f"{self._name}:\n{traceback.format_exc()}"
                    )
            else:
                if sample:
                    with self._lock:
                        self._samples.append(sample)
            if self._stop_event.wait(self._interval):
                break
