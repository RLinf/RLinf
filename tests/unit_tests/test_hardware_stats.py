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

"""Hardware-stat collection: DCMI/npu-smi probes, worker sampler, runner glue."""

import ctypes
import time
from types import SimpleNamespace

import pytest

from rlinf.runners.hardware_stats_mixin import aggregate_hw_metrics
from rlinf.scheduler import AcceleratorType
from rlinf.scheduler.hardware import AcceleratorUtil
from rlinf.scheduler.hardware.accelerators import ascend_dcmi
from rlinf.scheduler.hardware.accelerators.ascend_npu import AscendNPUManager
from rlinf.scheduler.worker.hardware_monitor import HardwareMonitor
from rlinf.scheduler.worker.worker import Worker

# ---------------------------------------------------------------------------
# DCMI probe
# ---------------------------------------------------------------------------


class _DcmiLib:
    """Minimal stand-in for a loaded ``libdcmi.so``."""

    def __init__(self, value, ret=0, raise_exc=False):
        self._value = value
        self._ret = ret
        self._raise = raise_exc

    def dcmi_get_device_utilization_rate(self, card, dev, input_type, rate_ptr):
        del card, dev, input_type
        if self._raise:
            raise RuntimeError("dcmi boom")
        ctypes.cast(
            rate_ptr, ctypes.POINTER(ctypes.c_uint)
        ).contents.value = self._value
        return self._ret


def test_physical_id_maps_logical_index_through_visible_order():
    assert ascend_dcmi._physical_id(0, [2, 5]) == 2
    assert ascend_dcmi._physical_id(1, [2, 5]) == 5
    assert ascend_dcmi._physical_id(0, None) == 0


def test_physical_id_tolerates_out_of_range_logical_index():
    assert ascend_dcmi._physical_id(3, [7]) == 7
    assert ascend_dcmi._physical_id(6, [1, 2, 3]) == 6


def test_read_utilization_returns_dcmi_rate():
    lib = _DcmiLib(value=42)
    assert ascend_dcmi.read_utilization(0, lib=lib) == 42.0


def test_read_utilization_returns_none_on_nonzero_return_code():
    lib = _DcmiLib(value=42, ret=-1)
    assert ascend_dcmi.read_utilization(0, lib=lib) is None


def test_read_utilization_returns_none_when_out_of_range():
    lib = _DcmiLib(value=150)
    assert ascend_dcmi.read_utilization(0, lib=lib) is None


def test_read_utilization_swallows_backend_exception():
    lib = _DcmiLib(value=42, raise_exc=True)
    assert ascend_dcmi.read_utilization(0, lib=lib) is None


def test_read_utilization_returns_none_without_symbol():
    assert ascend_dcmi.read_utilization(0, lib=object()) is None


def test_parse_npu_smi_usages_reads_ai_core_rate():
    assert ascend_dcmi.parse_npu_smi_usages("Aicore Usage Rate(%) : 42") == 42.0
    assert ascend_dcmi.parse_npu_smi_usages("AI Core Usage Rate(%): 37.5") == 37.5
    assert ascend_dcmi.parse_npu_smi_usages("Aicore Usage Rate(%)： 12") == 12.0


def test_parse_npu_smi_usages_returns_none_for_missing_or_bad_values():
    assert ascend_dcmi.parse_npu_smi_usages("") is None
    assert ascend_dcmi.parse_npu_smi_usages("no usage here") is None
    assert ascend_dcmi.parse_npu_smi_usages("Aicore Usage Rate(%) : 150") is None


def test_query_npu_stats_prefers_dcmi(monkeypatch):
    monkeypatch.setattr(ascend_dcmi, "read_utilization", lambda *args, **kwargs: 55.0)
    monkeypatch.setattr(
        ascend_dcmi,
        "read_hbm_info",
        lambda *args, **kwargs: {"hbm_used_gib": 10.0, "hbm_total_gib": 64.0},
    )

    def _unexpected(*args, **kwargs):
        raise AssertionError("npu-smi fallback must not run when DCMI answers")

    monkeypatch.setattr(ascend_dcmi, "read_utilization_via_npu_smi", _unexpected)
    monkeypatch.setattr(ascend_dcmi, "read_hbm_via_npu_smi", _unexpected)

    assert ascend_dcmi.query_npu_stats(0, lib=None) == {
        "util": 55.0,
        "hbm_used_gib": 10.0,
        "hbm_total_gib": 64.0,
    }


def test_query_npu_stats_falls_back_to_npu_smi(monkeypatch):
    monkeypatch.setattr(ascend_dcmi, "read_utilization", lambda *args, **kwargs: None)
    monkeypatch.setattr(ascend_dcmi, "read_hbm_info", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        ascend_dcmi, "read_utilization_via_npu_smi", lambda *args, **kwargs: 44.0
    )
    monkeypatch.setattr(
        ascend_dcmi,
        "read_hbm_via_npu_smi",
        lambda *args, **kwargs: {"hbm_used_gib": 12.0, "hbm_total_gib": 64.0},
    )

    assert ascend_dcmi.query_npu_stats(0, lib=None) == {
        "util": 44.0,
        "hbm_used_gib": 12.0,
        "hbm_total_gib": 64.0,
    }


def test_query_npu_stats_returns_empty_when_no_source_answers(monkeypatch):
    monkeypatch.setattr(ascend_dcmi, "read_utilization", lambda *args, **kwargs: None)
    monkeypatch.setattr(ascend_dcmi, "read_hbm_info", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        ascend_dcmi, "read_utilization_via_npu_smi", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(ascend_dcmi, "read_hbm_via_npu_smi", lambda *args, **kwargs: {})

    assert ascend_dcmi.query_npu_stats(0, lib=None) == {}


def test_read_hbm_info_returns_gib_from_dcmi():
    class _Lib:
        def dcmi_get_device_hbm_info(self, card, dev, info_ptr):
            del card, dev
            info = ctypes.cast(
                info_ptr, ctypes.POINTER(ascend_dcmi._DcmiHbmInfo)
            ).contents
            info.memory_size = 65536
            info.memory_usage = 32768
            return 0

    stats = ascend_dcmi.read_hbm_info(0, lib=_Lib())
    assert stats == {"hbm_used_gib": 32.0, "hbm_total_gib": 64.0}


def test_read_hbm_info_rejects_bad_values_and_errors():
    class _BadLib:
        def __init__(self, ret=0, total=0, used=0, raise_exc=False):
            self.ret = ret
            self.total = total
            self.used = used
            self.raise_exc = raise_exc

        def dcmi_get_device_hbm_info(self, card, dev, info_ptr):
            del card, dev
            if self.raise_exc:
                raise RuntimeError("boom")
            info = ctypes.cast(
                info_ptr, ctypes.POINTER(ascend_dcmi._DcmiHbmInfo)
            ).contents
            info.memory_size = self.total
            info.memory_usage = self.used
            return self.ret

    assert ascend_dcmi.read_hbm_info(0, lib=_BadLib(ret=-1, total=1, used=1)) == {}
    assert ascend_dcmi.read_hbm_info(0, lib=_BadLib(total=0, used=0)) == {}
    assert (
        ascend_dcmi.read_hbm_info(0, lib=_BadLib(total=1, used=0, raise_exc=True)) == {}
    )
    assert ascend_dcmi.read_hbm_info(0, lib=object()) == {}


def test_parse_npu_smi_hbm_reads_selected_card():
    text = """\
+--------------------------------------------------------------------+
| 0     910B4-1             | OK            | 94.5   36   0 / 0    |
| 0                         | 0000:C1:00.0  | 0      0 / 0   1024/ 65536 |
+--------------------------------------------------------------------+
| 7     910B4-1             | OK            | 90.0   35   0 / 0    |
| 0                         | 0000:C8:00.0  | 18     0 / 0   32768/ 65536 |
+--------------------------------------------------------------------+
"""
    assert ascend_dcmi.parse_npu_smi_hbm(text, physical_card=7) == (32768.0, 65536.0)
    assert ascend_dcmi.parse_npu_smi_hbm(text, physical_card=0) == (1024.0, 65536.0)
    assert ascend_dcmi.parse_npu_smi_hbm(text, physical_card=3) is None
    assert ascend_dcmi.parse_npu_smi_hbm("") is None


def test_read_hbm_via_npu_smi_uses_runner_output():
    text = """\
| 2     910B4-1             | OK            | 90.0   35   0 / 0    |
| 0                         | 0000:C8:00.0  | 18     0 / 0   10240/ 65536 |
"""

    stats = ascend_dcmi.read_hbm_via_npu_smi(
        0, visible_devices=[2], runner=lambda cmd: text
    )
    assert stats == {"hbm_used_gib": 10.0, "hbm_total_gib": 64.0}


def test_load_dcmi_caches_a_single_handle(monkeypatch):
    ascend_dcmi._reset_cache()
    created: list[str] = []

    class _Lib:
        def dcmi_init(self):
            return 0

    def fake_cdll(path):
        created.append(path)
        return _Lib()

    monkeypatch.setattr(ascend_dcmi, "_candidate_paths", lambda: ["/fake/libdcmi.so"])
    monkeypatch.setattr(ascend_dcmi.ctypes, "CDLL", fake_cdll)
    try:
        first = ascend_dcmi.load_dcmi()
        second = ascend_dcmi.load_dcmi()
    finally:
        ascend_dcmi._reset_cache()

    assert first is second
    assert created == ["/fake/libdcmi.so"]


# ---------------------------------------------------------------------------
# Accelerator dispatch
# ---------------------------------------------------------------------------


def test_accelerator_util_returns_empty_without_a_manager():
    assert AcceleratorUtil.get_hardware_stats(AcceleratorType.NO_ACCEL) == {}


def test_ascend_manager_delegates_to_dcmi_with_visible_mapping(monkeypatch):
    calls: dict[str, object] = {}

    def fake_query(logical_device_id, *, visible_devices=None, **_kwargs):
        calls["logical"] = logical_device_id
        calls["visible"] = visible_devices
        return {"util": 12.0}

    monkeypatch.setattr(ascend_dcmi, "query_npu_stats", fake_query)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2,5")

    assert AscendNPUManager.get_hardware_stats(1) == {"util": 12.0}
    assert calls["logical"] == 1
    assert calls["visible"] == [2, 5]

    assert AscendNPUManager.get_hardware_stats(None) == {"util": 12.0}
    assert calls["logical"] == 0


def test_ascend_manager_swallows_query_errors(monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("dcmi unavailable")

    monkeypatch.setattr(ascend_dcmi, "query_npu_stats", boom)

    assert AscendNPUManager.get_hardware_stats(0) == {}


# ---------------------------------------------------------------------------
# Worker sampler
# ---------------------------------------------------------------------------


def _worker_stub(accelerator_type: AcceleratorType) -> Worker:
    worker = object.__new__(Worker)
    worker._accelerator_type = accelerator_type
    worker._worker_name = "hw-test"
    worker._local_accelerator_rank = 0
    worker.torch_platform = None
    worker._hardware_sample_device = None
    worker.log_warning = lambda *args, **kwargs: None
    worker._hardware_monitor = HardwareMonitor(
        sample_fn=lambda: worker._sample_hardware_once(),
        log_warning=worker.log_warning,
        name="hw-test-hw-monitor",
    )
    return worker


def test_hardware_sampler_skips_allocator_stats_on_ascend(monkeypatch):
    class _FakePlatform:
        def mem_get_info(self, device):
            assert device == 0
            return 50 * 2**30, 100 * 2**30

        def memory_allocated(self, device):
            raise AssertionError("allocator query must be skipped on Ascend")

        def memory_reserved(self, device):
            raise AssertionError("allocator query must be skipped on Ascend")

    monkeypatch.setattr(
        AcceleratorUtil,
        "get_hardware_stats",
        lambda accelerator_type, device_id=None: {
            "util": 42.0,
            "hbm_used_gib": 30.0,
            "hbm_total_gib": 64.0,
        },
    )
    worker = _worker_stub(AcceleratorType.NPU)
    worker.torch_platform = _FakePlatform()

    sample = worker._sample_hardware_once()

    assert sample["util"] == 42.0
    assert sample["mem"] == pytest.approx(50.0)
    assert sample["hbm_used_gib"] == 30.0
    assert sample["hbm_total_gib"] == 64.0
    assert "mem_allocated_gib" not in sample
    assert "mem_reserved_gib" not in sample


def test_hardware_sampler_reads_allocator_stats_on_gpu():
    class _FakePlatform:
        def mem_get_info(self, device):
            assert device == 0
            return 50 * 2**30, 100 * 2**30

        def memory_allocated(self, device):
            assert device == 0
            return 10 * 2**30

        def memory_reserved(self, device):
            assert device == 0
            return 20 * 2**30

    worker = _worker_stub(AcceleratorType.NV_GPU)
    worker.torch_platform = _FakePlatform()

    sample = worker._sample_hardware_once()

    assert sample["mem"] == pytest.approx(50.0)
    assert sample["mem_allocated_gib"] == pytest.approx(10.0)
    assert sample["mem_reserved_gib"] == pytest.approx(20.0)


def test_hardware_sampler_uses_explicit_device_on_background_thread():
    calls = []

    class _FakePlatform:
        def mem_get_info(self, device):
            calls.append(("mem", device))
            return 50 * 2**30, 100 * 2**30

        def memory_allocated(self, device):
            calls.append(("allocated", device))
            return 10 * 2**30

        def memory_reserved(self, device):
            calls.append(("reserved", device))
            return 20 * 2**30

    worker = _worker_stub(AcceleratorType.NV_GPU)
    worker.torch_platform = _FakePlatform()
    worker._hardware_sample_device = 3

    worker._sample_hardware_once()

    assert calls == [("mem", 3), ("allocated", 3), ("reserved", 3)]


def test_start_hardware_monitor_captures_device_before_thread_start():
    class _Platform:
        def current_device(self):
            return 3

    worker = _worker_stub(AcceleratorType.NV_GPU)
    worker.torch_platform = _Platform()
    started = []
    worker._hardware_monitor = SimpleNamespace(running=False, start=started.append)

    worker.start_hardware_monitor(2.0)
    worker.start_hardware_monitor(2.0)

    assert worker._hardware_sample_device == 3
    assert started == [2.0, 2.0]


def test_aggregate_hw_samples_reduces_each_key():
    samples = [{"util": 10.0, "mem": 50.0}, {"util": 30.0, "mem": 60.0}]

    out = HardwareMonitor.aggregate(samples)

    assert out["util/mean"] == pytest.approx(20.0)
    assert out["util/max"] == 30.0
    assert out["util/min"] == 10.0
    assert out["mem/mean"] == pytest.approx(55.0)
    assert out["samples"] == 2.0


def test_aggregate_hw_samples_skips_keys_missing_from_some_samples():
    samples = [{"util": 10.0}, {"mem": 80.0}]

    out = HardwareMonitor.aggregate(samples)

    assert out["util/mean"] == 10.0
    assert out["mem/max"] == 80.0
    assert out["samples"] == 2.0


def test_aggregate_hw_samples_empty_window_returns_empty():
    assert HardwareMonitor.aggregate([]) == {}


def test_pop_hardware_metrics_drains_and_clears():
    worker = _worker_stub(AcceleratorType.NO_ACCEL)
    with worker._hardware_monitor._lock:
        worker._hardware_monitor._samples.extend([{"util": 10.0}, {"util": 30.0}])

    first = worker.pop_hardware_metrics()

    assert first["util/mean"] == pytest.approx(20.0)
    assert first["samples"] == 2.0
    assert worker.pop_hardware_metrics() == {}


def test_start_hardware_monitor_is_a_noop_without_accelerator():
    worker = _worker_stub(AcceleratorType.NO_ACCEL)

    worker.start_hardware_monitor(0.05)

    assert not worker._hardware_monitor.running


def test_stop_hardware_monitor_is_a_noop_when_never_started():
    worker = _worker_stub(AcceleratorType.NPU)

    worker.stop_hardware_monitor()

    assert not worker._hardware_monitor.running


def test_hardware_monitor_samples_immediately():
    worker = _worker_stub(AcceleratorType.NPU)
    worker._sample_hardware_once = lambda: {"util": 10.0}

    worker.start_hardware_monitor(10.0)
    deadline = time.time() + 1.0
    metrics: dict[str, float] = {}
    while time.time() < deadline:
        metrics = worker.pop_hardware_metrics()
        if metrics:
            break
        time.sleep(0.01)
    worker.stop_hardware_monitor()

    assert metrics.get("util/mean") == 10.0
    assert metrics.get("samples") == 1.0


def test_hardware_monitor_lifecycle_samples_and_stops():
    worker = _worker_stub(AcceleratorType.NPU)
    worker._sample_hardware_once = lambda: {"util": 10.0}

    worker.start_hardware_monitor(0.05)
    thread = worker._hardware_monitor._thread
    assert thread is not None

    worker.start_hardware_monitor(0.05)
    assert worker._hardware_monitor._thread is thread, "second start must be idempotent"

    deadline = time.time() + 3.0
    metrics: dict[str, float] = {}
    while time.time() < deadline:
        metrics = worker.pop_hardware_metrics()
        if metrics:
            break
        time.sleep(0.02)

    worker.stop_hardware_monitor()

    assert metrics.get("util/mean") == 10.0
    assert not worker._hardware_monitor.running
    assert worker.pop_hardware_metrics() == {}


# ---------------------------------------------------------------------------
# Cross-rank aggregation
# ---------------------------------------------------------------------------


def test_aggregate_hw_metrics_reduces_max_min_and_mean_across_ranks():
    per_rank = [
        {"util/mean": 10.0, "util/max": 20.0, "util/min": 5.0, "samples": 3.0},
        {"util/mean": 30.0, "util/max": 50.0, "util/min": 25.0, "samples": 2.0},
    ]

    out = aggregate_hw_metrics(per_rank)

    assert out["util/mean"] == pytest.approx(20.0)
    assert out["util/max"] == 50.0
    assert out["util/min"] == 5.0
    assert out["samples"] == 5.0


def test_aggregate_hw_metrics_empty_returns_empty():
    assert aggregate_hw_metrics([]) == {}


def test_hardware_mixin_publishes_shared_group_under_each_selected_label():
    from types import SimpleNamespace

    from rlinf.runners.hardware_stats_mixin import HardwareStatsMixin
    from rlinf.scheduler.cluster.config import HardwareStatsConfig

    class _Group:
        worker_group_name = "SharedGroup"

        def __init__(self):
            self.started = []
            self.stopped = 0
            self.popped = 0

        def start_hardware_monitor(self, interval):
            self.started.append(interval)
            return SimpleNamespace(wait=lambda: None)

        def pop_hardware_metrics(self):
            self.popped += 1
            return SimpleNamespace(
                wait=lambda: [
                    {
                        "util/mean": 10.0,
                        "util/max": 20.0,
                        "util/min": 5.0,
                        "samples": 2.0,
                    }
                ]
            )

        def stop_hardware_monitor(self):
            self.stopped += 1
            return SimpleNamespace(wait=lambda: None)

    class _Runner(HardwareStatsMixin):
        def __init__(self):
            self.shared = _Group()
            self.enable_per_worker_metric_log = False
            self.logged = []
            self.metric_logger = SimpleNamespace(
                log=lambda data, step: self.logged.append((data, step))
            )

        def _hw_candidate_groups(self):
            return [("actor", self.shared), ("critic", self.shared)]

    runner = _Runner()
    runner._hw_cfg = HardwareStatsConfig(
        enable=True, interval=2.0, worker_groups=["actor", "critic"]
    )
    runner._hw_enabled = True
    runner._stats_started = False
    runner._stats_last_collected_step = None

    runner._start_worker_stats()
    assert runner.shared.started == [2.0]
    out = runner._collect_worker_stats_for_log(step=3)
    assert runner._collect_worker_stats_for_log(step=3) == {}
    runner._stop_worker_stats()

    assert runner.shared.popped == 1
    assert runner.shared.stopped == 1
    assert out["hw/actor/util/mean"] == 10.0
    assert out["hw/critic/util/mean"] == 10.0
    assert out["hw/actor/samples"] == 2.0
    assert out["hw/critic/samples"] == 2.0
    assert runner.logged == []


def test_hardware_mixin_wraps_run_and_merges_metrics_through_logger_hook():
    from types import SimpleNamespace

    from rlinf.runners.hardware_stats_mixin import HardwareStatsMixin
    from rlinf.utils.metric_logger import MetricLogger

    class _Group:
        worker_group_name = "ActorGroup"

        def __init__(self):
            self.started = []
            self.stopped = 0
            self.popped = 0
            self.popped_process = 0

        def start_hardware_monitor(self, interval):
            self.started.append(interval)
            return SimpleNamespace(wait=lambda: None)

        def pop_hardware_metrics(self):
            self.popped += 1
            return SimpleNamespace(wait=lambda: [{"util/mean": 10.0, "samples": 1.0}])

        def pop_process_metrics(self):
            self.popped_process += 1
            return SimpleNamespace(
                wait=lambda: [
                    [
                        {
                            "cpu_time_s": 1.5,
                            "mem_allocated_gb": 2.0,
                            "mem_peak_gb": 3.0,
                        },
                        {
                            "cpu_time_s": 2.5,
                            "mem_allocated_gb": 4.0,
                            "mem_peak_gb": 6.0,
                        },
                    ]
                ]
            )

        def stop_hardware_monitor(self):
            self.stopped += 1
            return SimpleNamespace(wait=lambda: None)

    class _Cfg:
        def get(self, key):
            if key == "cluster":
                return {
                    "hardware_stats": {
                        "enable": True,
                        "interval": 2.0,
                        "worker_groups": "all",
                    }
                }
            if key == "runner":
                return {"perf_monitor": True}
            return None

    class _Runner(HardwareStatsMixin):
        def __init__(self):
            self.group = _Group()
            self.cfg = _Cfg()
            self.enable_per_worker_metric_log = False
            self.logged = []
            self.metric_logger = object.__new__(MetricLogger)
            self.metric_logger._log_hooks = []
            self.metric_logger._all_loggers = []
            self.metric_logger.logger = {
                "fake": SimpleNamespace(
                    log=lambda data, step: self.logged.append((data, step))
                )
            }
            self.metric_logger.per_worker_log = False
            self._setup_worker_stats()

        def _hw_candidate_groups(self):
            return [("actor", self.group)]

        def run(self):
            self.metric_logger.log({"train/x": 1.0}, 3)
            self.metric_logger.log({"train/y": 2.0}, 3)
            return "ok"

    runner = _Runner()

    assert runner.run() == "ok"
    assert runner.group.started == [2.0]
    assert runner.group.stopped == 1
    assert runner.group.popped == 1
    assert runner.group.popped_process == 1
    first_data, first_step = runner.logged[0]
    assert first_step == 3
    assert first_data["train/x"] == 1.0
    assert first_data["hw/actor/util/mean"] == 10.0
    assert first_data["train/actor/cpu_time_s"] == 2.0
    assert first_data["train/actor/mem_allocated_gb"] == 3.0
    assert first_data["train/actor/mem_peak_gb"] == 6.0
    second_data, second_step = runner.logged[1]
    assert second_step == 3
    assert "hw/actor/util/mean" not in second_data


def test_sft_runner_uses_shared_worker_stats_lifecycle():
    from rlinf.runners.hardware_stats_mixin import HardwareStatsMixin
    from rlinf.runners.sft_runner import SFTRunner

    assert issubclass(SFTRunner, HardwareStatsMixin)

    runner = object.__new__(SFTRunner)
    actor = object()
    runner.actor = actor
    assert runner._hw_candidate_groups() == [("actor", actor)]
