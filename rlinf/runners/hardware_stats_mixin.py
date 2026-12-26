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

"""Runner-side glue for per-worker hardware and process statistics.

Mixing this in wraps a runner's ``run`` method to start sampling at entry and
stop it at exit; a ``MetricLogger`` log hook drains hardware windows and
buffered process metrics once per logged step. Hardware sampling is opt-in
through ``cluster.hardware_stats`` and process sampling through
``runner.perf_monitor``; either can be disabled independently.
"""

import collections
import functools
import inspect

from rlinf.scheduler.cluster.config import HardwareStatsConfig
from rlinf.utils.logging import get_logger

_PROCESS_METRIC_PREFIXES = {
    "actor": "train/actor/",
    "actor_inference": "train/actor_inference/",
    "critic": "train/critic/",
    "critic_inference": "train/critic_inference/",
    "rollout": "rollout/",
    "env": "env/",
}


def _wrap_runner_run(run):
    """Wrap a runner's training loop in the worker-stats lifecycle."""
    if inspect.iscoroutinefunction(run):

        @functools.wraps(run)
        async def async_wrapper(self, *args, **kwargs):
            outermost = self._stats_run_depth == 0
            self._stats_run_depth += 1
            if outermost:
                self._start_worker_stats()
            try:
                return await run(self, *args, **kwargs)
            finally:
                self._stats_run_depth -= 1
                if outermost:
                    self._stop_worker_stats()

        return async_wrapper

    @functools.wraps(run)
    def wrapper(self, *args, **kwargs):
        outermost = self._stats_run_depth == 0
        self._stats_run_depth += 1
        if outermost:
            self._start_worker_stats()
        try:
            return run(self, *args, **kwargs)
        finally:
            self._stats_run_depth -= 1
            if outermost:
                self._stop_worker_stats()

    return wrapper


def aggregate_hw_metrics(per_rank: list[dict[str, float]]) -> dict[str, float]:
    """Reduce per-rank window dictionaries into one group-level dictionary.

    Each worker already reduced its own samples to ``<key>/mean|max|min`` plus
    ``samples``. Across ranks, a ``/max`` key takes the maximum, ``/min`` the
    minimum, ``samples`` the sum, and every other key the mean.
    """
    if not per_rank:
        return {}
    buckets: dict[str, list[float]] = collections.defaultdict(list)
    for metrics in per_rank:
        for key, value in metrics.items():
            buckets[key].append(float(value))
    out: dict[str, float] = {}
    for key, values in buckets.items():
        if not values:
            continue
        if key == "samples":
            out[key] = float(sum(values))
        elif key.endswith("/max"):
            out[key] = max(values)
        elif key.endswith("/min"):
            out[key] = min(values)
        else:
            out[key] = sum(values) / len(values)
    return out


class HardwareStatsMixin:
    """Start, collect, and stop per-worker hardware and process sampling.

    A runner that mixes this in implements :meth:`_hw_candidate_groups` to name
    the worker groups it owns and calls :meth:`_setup_worker_stats` in
    ``__init__``. Subclass ``run`` methods are wrapped automatically to start
    sampling at entry and stop it at exit; a ``MetricLogger`` log hook drains
    buffered windows once per logged step.
    """

    # Disabled until ``_setup_worker_stats`` reads the config, so every entry
    # point is a no-op on a runner whose setup never ran.
    _hw_cfg: HardwareStatsConfig | None = None
    _hw_enabled: bool = False
    _process_enabled: bool = False
    _stats_started: bool = False
    _stats_run_depth: int = 0
    _stats_last_collected_step: int | None = None
    _last_stats_metrics: dict[str, float] = {}

    def __init_subclass__(cls, **kwargs):
        """Wrap a subclass's ``run`` method with the worker-stats lifecycle."""
        super().__init_subclass__(**kwargs)
        run = cls.__dict__.get("run")
        if callable(run):
            cls.run = _wrap_runner_run(run)

    def _setup_worker_stats(self) -> None:
        """Read hardware and process sampling switches into validated config."""
        self._hw_cfg: HardwareStatsConfig | None = None
        self._hw_enabled = False
        self._process_enabled = False
        self._stats_started = False
        self._stats_run_depth = 0
        self._stats_last_collected_step = None
        self._last_stats_metrics = {}
        cluster_cfg = self.cfg.get("cluster") if self.cfg is not None else None
        raw = cluster_cfg.get("hardware_stats") if cluster_cfg is not None else None
        if raw is not None:
            self._hw_cfg = HardwareStatsConfig.from_dict_cfg(raw)
            self._hw_enabled = self._hw_cfg.enable
        runner_cfg = self.cfg.get("runner") if self.cfg is not None else None
        if runner_cfg is not None:
            self._process_enabled = bool(runner_cfg.get("perf_monitor", False))
        if self._hw_enabled or self._process_enabled:
            self.metric_logger.add_log_hook(self._collect_worker_stats_for_log)

    def _hw_candidate_groups(self) -> list[tuple[str, object]]:
        """Return ``(label, group)`` pairs owned by this runner, in log order."""
        raise NotImplementedError

    def _hw_unique_groups(self) -> list[tuple[list[str], object]]:
        """Return candidate groups with every label that names each group.

        Collocated setups reuse one group under several labels (for example
        actor and actor_inference). The group is sampled and drained once, and
        the same window is published under each selected label.
        """
        groups: dict[int, tuple[list[str], object]] = {}
        for label, group in self._hw_candidate_groups():
            if group is None:
                continue
            entry = groups.setdefault(id(group), ([], group))
            if label not in entry[0]:
                entry[0].append(label)
        return list(groups.values())

    def _hw_selected_groups(self) -> list[tuple[list[str], object]]:
        """Return unique groups and the config-selected labels for each."""
        if not self._hw_enabled or self._hw_cfg is None:
            return []
        selected: list[tuple[list[str], object]] = []
        for labels, group in self._hw_unique_groups():
            chosen = [
                label for label in labels if self._hw_cfg.profiles_worker_group(label)
            ]
            if chosen:
                selected.append((chosen, group))
        return selected

    def _start_worker_stats(self) -> None:
        """Start sampling for the runner's worker groups. Idempotent."""
        if self._stats_started or not (self._hw_enabled or self._process_enabled):
            return
        self._stats_started = True
        self._stats_last_collected_step = None
        self._last_stats_metrics = {}
        if not self._hw_enabled or self._hw_cfg is None:
            return
        for labels, group in self._hw_selected_groups():
            try:
                group.start_hardware_monitor(self._hw_cfg.interval).wait()
            except Exception as exc:  # noqa: BLE001 - sampling is best-effort
                get_logger().warning(
                    f"Failed to start hardware monitor for {', '.join(labels)}: {exc!r}"
                )

    def _collect_hardware_stats(self, step: int) -> dict[str, float]:
        """Drain each selected group's window and return group-level metrics."""
        if not self._hw_enabled:
            return {}
        out: dict[str, float] = {}
        for labels, group in self._hw_selected_groups():
            try:
                per_rank = group.pop_hardware_metrics().wait()
            except Exception as exc:  # noqa: BLE001 - sampling is best-effort
                get_logger().warning(
                    f"Failed to collect hardware metrics for {', '.join(labels)}: "
                    f"{exc!r}"
                )
                continue
            if not per_rank:
                continue
            if self.enable_per_worker_metric_log:
                for rank, metrics in enumerate(per_rank):
                    if not metrics:
                        continue
                    self.metric_logger.log(
                        data={
                            f"hw/{label}/{k}": v
                            for label in labels
                            for k, v in metrics.items()
                        },
                        step=step,
                        worker_group_name=group.worker_group_name,
                        rank=rank,
                    )
            aggregated = aggregate_hw_metrics([m for m in per_rank if m])
            if aggregated:
                out.update(
                    {
                        f"hw/{label}/{k}": v
                        for label in labels
                        for k, v in aggregated.items()
                    }
                )
        return out

    @staticmethod
    def _process_metric_name(label: str, key: str) -> str:
        """Return the public metric name for one worker process metric."""
        return _PROCESS_METRIC_PREFIXES.get(label, f"process/{label}/") + key

    @staticmethod
    def _aggregate_process_metrics(
        metric_samples: list[dict[str, float]],
    ) -> dict[str, float]:
        """Reduce process metric samples across steps or ranks.

        Peak metrics keep their maximum; other metrics are averaged per sample.
        """
        buckets: dict[str, list[float]] = collections.defaultdict(list)
        for metrics in metric_samples:
            for key, value in metrics.items():
                buckets[key].append(float(value))
        out: dict[str, float] = {}
        for key, values in buckets.items():
            if key.endswith("peak_gb"):
                out[key] = max(values)
            else:
                out[key] = sum(values) / len(values)
        return out

    def _collect_process_stats(self, step: int) -> dict[str, float]:
        """Drain each worker group's buffered process metrics."""
        if not self._process_enabled:
            return {}
        out: dict[str, float] = {}
        for labels, group in self._hw_unique_groups():
            try:
                per_rank_samples = group.pop_process_metrics().wait()
            except Exception as exc:  # noqa: BLE001 - sampling is best-effort
                get_logger().warning(
                    f"Failed to collect process metrics for {', '.join(labels)}: "
                    f"{exc!r}"
                )
                continue
            if not per_rank_samples:
                continue
            per_rank_metrics = [
                self._aggregate_process_metrics(samples or [])
                for samples in per_rank_samples
            ]
            if self.enable_per_worker_metric_log:
                for rank, metrics in enumerate(per_rank_metrics):
                    if not metrics:
                        continue
                    self.metric_logger.log(
                        data={
                            self._process_metric_name(label, key): value
                            for label in labels
                            for key, value in metrics.items()
                        },
                        step=step,
                        worker_group_name=group.worker_group_name,
                        rank=rank,
                    )
            aggregated = self._aggregate_process_metrics(
                [metrics for metrics in per_rank_metrics if metrics]
            )
            for label in labels:
                for key, value in aggregated.items():
                    out[self._process_metric_name(label, key)] = value
        return out

    def _collect_worker_stats_for_log(self, step: int) -> dict[str, float]:
        """Collect one step's windows for the global ``MetricLogger`` log hook."""
        if not self._stats_started:
            return {}
        step = int(step)
        if self._stats_last_collected_step == step:
            return {}
        self._stats_last_collected_step = step
        out: dict[str, float] = {}
        if self._hw_enabled:
            out.update(self._collect_hardware_stats(step))
        if self._process_enabled:
            out.update(self._collect_process_stats(step))
        self._last_stats_metrics = out
        return out

    def _stop_worker_stats(self) -> None:
        """Stop sampling for every selected worker group. Idempotent."""
        if not self._stats_started:
            return
        if self._hw_enabled and self._hw_cfg is not None:
            for labels, group in self._hw_selected_groups():
                try:
                    group.stop_hardware_monitor().wait()
                except Exception as exc:  # noqa: BLE001 - shutdown is best-effort
                    get_logger().warning(
                        f"Failed to stop hardware monitor for {', '.join(labels)}: "
                        f"{exc!r}"
                    )
        self._stats_started = False
        self._stats_last_collected_step = None
        self._last_stats_metrics = {}
