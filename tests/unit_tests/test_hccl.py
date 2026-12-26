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

"""CPU-only tests for Ascend NPU HCCL selection, build probe, and fallback."""

import logging
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch.distributed as dist

from rlinf.scheduler.cluster.config import CollectiveConfig
from rlinf.scheduler.connection.spec import ConnectionSpec, PeerSpec
from rlinf.scheduler.hardware import AcceleratorType, AcceleratorUtil
from rlinf.scheduler.hardware.accelerators.ascend_npu import AscendNPUManager
from rlinf.scheduler.transport import accel_plane as accel_plane_mod
from rlinf.scheduler.transport import transport as transport_mod
from rlinf.scheduler.transport.accel_plane import AccelPlane
from rlinf.scheduler.transport.transport import Transport

NPU = AcceleratorType.NPU
NV_GPU = AcceleratorType.NV_GPU

_AGREEMENT_PREFIX = "__rlinf_ccl_agreement__"


@pytest.fixture(autouse=True)
def _reset_ccl_process_state():
    """Isolate module-level warning dedupe and the cached HCCL build probe."""
    transport_mod._warned_ccl_reasons.clear()
    AscendNPUManager.supports_native_ccl.cache_clear()
    yield
    transport_mod._warned_ccl_reasons.clear()
    AscendNPUManager.supports_native_ccl.cache_clear()


def _peer(
    rank: int,
    accel_type: AcceleratorType,
    *,
    model: str | None = "910B",
    pid: int | None = None,
    host_id: str | None = None,
    device_ids: tuple[int, ...] | None = None,
) -> PeerSpec:
    if device_ids is None:
        device_ids = (rank,) if accel_type != AcceleratorType.NO_ACCEL else ()
    return PeerSpec(
        rank=rank,
        name=f"worker{rank}",
        ip="127.0.0.1",
        host_id=host_id,
        pid=pid,
        accelerator_type=accel_type,
        accelerator_model=model if accel_type != AcceleratorType.NO_ACCEL else None,
        global_accelerator_ids=device_ids,
    )


def _spec(peers: list[PeerSpec]) -> ConnectionSpec:
    return ConnectionSpec(
        name="hccl-test-group", peers=tuple(peers), master_addr="127.0.0.1"
    )


def _patch_static_gates(
    monkeypatch: pytest.MonkeyPatch,
    *,
    config_disabled: bool = False,
    build_available: bool = True,
) -> None:
    monkeypatch.setattr(
        Transport,
        "_ccl_disabled_by_config",
        staticmethod(lambda _accel_type: config_disabled),
    )
    monkeypatch.setattr(
        AcceleratorUtil,
        "supports_native_ccl",
        staticmethod(lambda _accel_type: build_available),
    )


class _AgreementStore:
    """Minimal ``dist.Store`` double used by the CCL agreement handshake."""

    def __init__(self, *, wait_result: bool = True) -> None:
        self._values: dict[str, bytes] = {}
        self.wait_result = wait_result
        self.set_calls: list[tuple[str, bytes]] = []

    def seed(self, key: str, value: bytes) -> None:
        self._values[key] = value

    def set(self, key: str, value: str | bytes) -> None:
        encoded = value.encode() if isinstance(value, str) else value
        self._values[key] = encoded
        self.set_calls.append((key, encoded))

    def get(self, key: str) -> bytes:
        return self._values.get(key, b"")

    def wait(self, keys: list[str], timeout: timedelta) -> bool:
        return self.wait_result


def _agreement_store(
    results: dict[int, bool], *, wait_result: bool = True
) -> _AgreementStore:
    store = _AgreementStore(wait_result=wait_result)
    for rank, ok in results.items():
        store.seed(
            f"{_AGREEMENT_PREFIX}/hccl-test-group/hccl/{rank}",
            b"1" if ok else b"0",
        )
    return store


def _plane(
    store: _AgreementStore | None,
    *,
    backend: str = "hccl",
    accel_type: AcceleratorType = NPU,
    world_size: int = 2,
) -> AccelPlane:
    return AccelPlane(
        rank=0,
        world_size=world_size,
        num_channels=1,
        group_name="hccl-test-group",
        accel_type=accel_type,
        ccl_backend=backend,
        store=store,
        timeout=timedelta(seconds=1),
    )


def test_collective_config_disable_npu_ccl_defaults_and_validation():
    assert CollectiveConfig().disable_npu_ccl is False
    assert CollectiveConfig(disable_npu_ccl=True).disable_npu_ccl is True

    with pytest.raises(ValueError, match="disable_npu_ccl must be a boolean"):
        CollectiveConfig(disable_npu_ccl="yes")


def test_accelerator_util_ccl_capability_hooks():
    assert AcceleratorUtil.get_ccl_disable_config_field(NPU) == "disable_npu_ccl"
    assert AcceleratorUtil.get_ccl_disable_config_field(NV_GPU) is None
    assert (
        AcceleratorUtil.get_ccl_disable_config_field(AcceleratorType.NO_ACCEL) is None
    )

    assert AcceleratorUtil.supports_native_ccl(NV_GPU) is True
    assert AcceleratorUtil.supports_native_ccl(AcceleratorType.NO_ACCEL) is False


def test_npu_build_probe_follows_torch_hccl_availability(monkeypatch):
    monkeypatch.setattr(dist, "is_hccl_available", lambda: True, raising=False)
    AscendNPUManager.supports_native_ccl.cache_clear()
    assert AcceleratorUtil.supports_native_ccl(NPU) is True

    monkeypatch.setattr(dist, "is_hccl_available", lambda: False, raising=False)
    AscendNPUManager.supports_native_ccl.cache_clear()
    assert AcceleratorUtil.supports_native_ccl(NPU) is False


def test_npu_build_probe_without_api_is_false(monkeypatch):
    monkeypatch.delattr(dist, "is_hccl_available", raising=False)
    AscendNPUManager.supports_native_ccl.cache_clear()
    assert AcceleratorUtil.supports_native_ccl(NPU) is False


def test_transport_selects_hccl_for_eligible_npu(monkeypatch):
    _patch_static_gates(monkeypatch)
    transport = Transport(
        rank=0, num_channels=1, spec=_spec([_peer(0, NPU), _peer(1, NPU)])
    )

    assert transport._accel_ccl_backend == "hccl"
    assert transport._no_accel_ccl is False
    assert transport._ccl_fallback_reason is None


def test_transport_honors_disable_npu_ccl(monkeypatch):
    _patch_static_gates(monkeypatch, config_disabled=True)
    transport = Transport(
        rank=0, num_channels=1, spec=_spec([_peer(0, NPU), _peer(1, NPU)])
    )

    assert transport._accel_ccl_backend is None
    assert transport._no_accel_ccl is True
    assert transport._ccl_fallback_reason == "disabled_by_config"


def test_transport_falls_back_when_hccl_build_is_unavailable(monkeypatch, caplog):
    _patch_static_gates(monkeypatch, build_available=False)

    with caplog.at_level(logging.WARNING, logger=transport_mod.__name__):
        transport = Transport(
            rank=0, num_channels=1, spec=_spec([_peer(0, NPU), _peer(1, NPU)])
        )

    assert transport._ccl_fallback_reason == "build_unavailable"
    assert transport._no_accel_ccl is True
    warnings = [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING
        and "build_unavailable" in record.getMessage()
    ]
    assert len(warnings) == 1

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=transport_mod.__name__):
        Transport(rank=0, num_channels=1, spec=_spec([_peer(0, NPU), _peer(1, NPU)]))
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


def test_transport_rejects_heterogeneous_models(monkeypatch):
    _patch_static_gates(monkeypatch)
    transport = Transport(
        rank=0,
        num_channels=1,
        spec=_spec([_peer(0, NPU, model="910B"), _peer(1, NPU, model="910C")]),
    )

    assert transport._accel_ccl_backend is None
    assert transport._ccl_fallback_reason == "heterogeneous_model"


def test_transport_uses_host_staging_for_cpu_only_and_same_process(monkeypatch):
    _patch_static_gates(monkeypatch)

    cpu = Transport(
        rank=0,
        num_channels=1,
        spec=_spec(
            [_peer(0, AcceleratorType.NO_ACCEL), _peer(1, AcceleratorType.NO_ACCEL)]
        ),
    )
    assert cpu._ccl_fallback_reason == "cpu_only"

    same_process = Transport(
        rank=0,
        num_channels=1,
        spec=_spec(
            [
                _peer(0, NPU, pid=4242, host_id="node-a"),
                _peer(1, NPU, pid=4242, host_id="node-a"),
            ]
        ),
    )
    assert same_process._ccl_fallback_reason == "same_process"


def test_transport_uses_host_staging_for_shared_device(monkeypatch):
    _patch_static_gates(monkeypatch)
    transport = Transport(
        rank=0,
        num_channels=1,
        spec=_spec(
            [
                _peer(0, NPU, device_ids=(0,)),
                _peer(1, NPU, device_ids=(0,)),
            ]
        ),
    )

    assert transport._ccl_fallback_reason == "shared_device"


def test_transport_treats_missing_device_identity_as_shared(monkeypatch):
    _patch_static_gates(monkeypatch)
    transport = Transport(
        rank=0,
        num_channels=1,
        spec=_spec(
            [
                _peer(0, NPU, device_ids=()),
                _peer(1, NPU, device_ids=()),
            ]
        ),
    )

    assert transport._ccl_fallback_reason == "shared_device"


def test_transport_rejects_unsupported_accelerator_type(monkeypatch):
    _patch_static_gates(monkeypatch)
    transport = Transport(
        rank=0,
        num_channels=1,
        spec=_spec(
            [
                _peer(0, AcceleratorType.INTEL_GPU),
                _peer(1, AcceleratorType.INTEL_GPU),
            ]
        ),
    )

    assert transport._ccl_fallback_reason == "unsupported_type"


def test_ccl_disable_config_field_reads_job_config(monkeypatch):
    import rlinf.scheduler.cluster as cluster_pkg

    config = SimpleNamespace(disable_npu_ccl=True)
    monkeypatch.setattr(
        cluster_pkg, "Cluster", lambda: SimpleNamespace(collective_config=config)
    )
    assert Transport._ccl_disabled_by_config(NPU) is True

    config.disable_npu_ccl = False
    assert Transport._ccl_disabled_by_config(NPU) is False

    monkeypatch.setattr(
        cluster_pkg, "Cluster", lambda: SimpleNamespace(collective_config=None)
    )
    assert Transport._ccl_disabled_by_config(NPU) is False


def test_initialize_with_fallback_succeeds_when_all_ranks_ready(monkeypatch):
    store = _agreement_store({0: True, 1: True})
    plane = _plane(store)
    init_calls: list[int] = []
    monkeypatch.setattr(plane, "ensure_initialized", lambda: init_calls.append(1))

    assert plane.initialize_with_fallback(agreement_timeout=timedelta(seconds=1))
    assert init_calls == [1]
    assert plane.enabled is True
    assert plane._disabled is False
    assert store.set_calls == [(f"{_AGREEMENT_PREFIX}/hccl-test-group/hccl/0", b"1")]


def test_initialize_with_fallback_disables_plane_on_local_failure(monkeypatch, caplog):
    store = _agreement_store({0: True, 1: True})
    plane = _plane(store)

    def _boom() -> None:
        raise RuntimeError("hccl communicator init failed")

    monkeypatch.setattr(plane, "ensure_initialized", _boom)

    with caplog.at_level(logging.WARNING, logger=accel_plane_mod.__name__):
        assert (
            plane.initialize_with_fallback(agreement_timeout=timedelta(seconds=1))
            is False
        )

    assert plane.enabled is False
    assert plane._disabled is True
    assert plane._closed is False
    assert "hccl communicator init failed" in caplog.text


def test_initialize_with_fallback_tears_down_when_peer_fails(monkeypatch, caplog):
    store = _agreement_store({0: True, 1: False})
    plane = _plane(store)
    monkeypatch.setattr(plane, "ensure_initialized", lambda: None)
    shutdown_calls: list[bool] = []
    monkeypatch.setattr(
        plane, "shutdown", lambda *, peer_dead=False: shutdown_calls.append(peer_dead)
    )

    with caplog.at_level(logging.WARNING, logger=accel_plane_mod.__name__):
        assert (
            plane.initialize_with_fallback(agreement_timeout=timedelta(seconds=1))
            is False
        )

    assert shutdown_calls == [True]
    assert plane._disabled is True
    assert "another rank failed HCCL initialization" in caplog.text


def test_initialize_with_fallback_times_out_after_cleanup(monkeypatch):
    store = _agreement_store({0: True, 1: True}, wait_result=False)
    plane = _plane(store)
    monkeypatch.setattr(plane, "ensure_initialized", lambda: None)
    shutdown_calls: list[bool] = []
    monkeypatch.setattr(
        plane, "shutdown", lambda *, peer_dead=False: shutdown_calls.append(peer_dead)
    )

    with pytest.raises(TimeoutError, match="Timed out"):
        plane.initialize_with_fallback(agreement_timeout=timedelta(milliseconds=5))

    assert shutdown_calls == [True]
    assert plane._disabled is True


def test_initialize_with_fallback_requires_store(monkeypatch):
    plane = _plane(None)
    monkeypatch.setattr(plane, "ensure_initialized", lambda: None)
    shutdown_calls: list[bool] = []
    monkeypatch.setattr(
        plane, "shutdown", lambda *, peer_dead=False: shutdown_calls.append(peer_dead)
    )

    with pytest.raises(RuntimeError, match="requires a dist.Store"):
        plane.initialize_with_fallback()

    assert shutdown_calls == [True]
    assert plane._disabled is True


def test_initialize_with_fallback_keeps_other_backends_lazy(monkeypatch):
    store = _agreement_store({0: True, 1: True})
    plane = _plane(store, backend="nccl", accel_type=NV_GPU)
    init_calls: list[int] = []
    monkeypatch.setattr(plane, "ensure_initialized", lambda: init_calls.append(1))

    assert plane.initialize_with_fallback() is True
    assert init_calls == [1]
    assert plane._disabled is False
    assert store.set_calls == []


def test_initialize_with_fallback_rejects_closed_plane():
    plane = _plane(_agreement_store({0: True, 1: True}))
    plane._closed = True

    with pytest.raises(RuntimeError, match="closed or aborted"):
        plane.initialize_with_fallback()


def test_ensure_initialized_rejects_disabled_plane():
    plane = _plane(_agreement_store({0: True, 1: True}))
    plane._disabled = True

    with pytest.raises(RuntimeError, match="fell back to host staging"):
        plane.ensure_initialized()
