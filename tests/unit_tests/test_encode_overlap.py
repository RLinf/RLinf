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

"""Unit tests for the SFT encode-overlap machinery.

The iterator, preflight, and prefetcher tests run on scripted sentinel
queues and fake platforms, so they need no accelerator and no fastwam
install. The FastWAM policy tests stub the vendor ``FastWAM`` base class and
exercise the real adapter methods on a tiny fake instance; they skip when
the fastwam package is absent (as in the unit CI environment).
"""

from __future__ import annotations

import contextlib
import threading
import time
import types
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.tensor import DTensor

from rlinf.workers.sft.encode_overlap import (
    PREFETCH_EPOCH_END,
    PREFETCH_ERR,
    PREFETCH_OK,
    PREFETCH_STOPPED,
    AsyncEncodePrefetcher,
    EncodePrefetchIter,
    record_payload_streams,
)
from rlinf.workers.sft.fsdp_sft_worker import FSDPSftWorker


class _FakePrefetcher:
    """Scripted sentinel source standing in for a running prefetcher."""

    def __init__(self, script):
        self._script = list(script)

    def get_next(self):
        assert self._script, "sentinel script exhausted"
        return self._script.pop(0)


class _StreamSpy:
    """Stream stub recording which streams it was ordered after."""

    def __init__(self):
        self.waited = []

    def wait_stream(self, other):
        self.waited.append(other)


class _RecordingTensor(torch.Tensor):
    """Tensor subclass that records the stream passed to record_stream."""

    def record_stream(self, stream):
        self.recorded_stream = stream

    @classmethod
    def wrap(cls, tensor):
        return tensor.as_subclass(cls)


def _make_iter(script):
    """An EncodePrefetchIter over a scripted prefetcher, with spy streams."""
    prefetcher = _FakePrefetcher(script)
    spy = _StreamSpy()
    counter = SimpleNamespace(epochs=0)

    def advance_epoch():
        counter.epochs += 1
        return counter.epochs

    iterator = EncodePrefetchIter(
        prefetcher, "encode-stream", lambda: spy, advance_epoch
    )
    return iterator, spy, counter


class TestEncodePrefetchIter:
    def test_ok_payload_orders_current_stream_after_encode(self):
        iterator, spy, _ = _make_iter([(PREFETCH_OK, {"x": 1})])

        assert next(iterator) == {"x": 1}
        assert spy.waited == ["encode-stream"]

    def test_epoch_end_advances_epoch_and_keeps_iterating(self):
        iterator, _, counter = _make_iter(
            [(PREFETCH_EPOCH_END, None), (PREFETCH_OK, {"x": 2})]
        )

        assert next(iterator) == {"x": 2}
        assert counter.epochs == 1

    def test_err_sentinel_reraises_on_consuming_thread(self):
        iterator, _, _ = _make_iter([(PREFETCH_ERR, ValueError("boom"))])

        with pytest.raises(ValueError, match="boom"):
            next(iterator)

    def test_stopped_sentinel_raises_runtime_error(self):
        iterator, _, _ = _make_iter([(PREFETCH_STOPPED, None)])

        with pytest.raises(RuntimeError, match="stopped before the run finished"):
            next(iterator)

    def test_ok_payload_records_cuda_tensors(self):
        if not torch.cuda.is_available():
            pytest.skip("needs a CUDA device")
        cuda_tensor = _RecordingTensor.wrap(torch.zeros(2, device="cuda"))
        payload = {"a": cuda_tensor, "b": [cuda_tensor], "c": torch.zeros(1)}
        iterator, spy, _ = _make_iter([(PREFETCH_OK, payload)])

        result = next(iterator)

        assert result["a"] is cuda_tensor
        # The cuda tensor is marked for the consuming stream, the cpu one is
        # left alone, and both occurrences walk the same nested structure.
        assert cuda_tensor.recorded_stream is spy
        assert spy.waited == ["encode-stream"]


class TestRecordPayloadStreams:
    def test_walks_nested_structures_and_skips_cpu_and_non_tensors(self):
        payload = {
            "a": torch.zeros(2),
            "b": [torch.ones(1), ("leaf", None, 5)],
            "c": {"d": torch.zeros(1)},
        }

        record_payload_streams(payload, object())

    def test_records_cuda_tensors_in_every_container(self):
        if not torch.cuda.is_available():
            pytest.skip("needs a CUDA device")
        stream = object()
        tensor = _RecordingTensor.wrap(torch.zeros(2, device="cuda"))

        record_payload_streams({"a": tensor, "b": (tensor,)}, stream)

        assert tensor.recorded_stream is stream


class _ContractModel:
    """Model stub implementing the full encode-overlap contract."""

    async_encode_safe = True

    def build_inputs(self, sample):
        raise AssertionError("the prefetcher must call prefetch_encode_fn")

    def training_loss_from_inputs(self, inputs):
        return inputs

    def prefetch_encode_fn(self, sample):
        return {"payload": sample}


class _NoSplitModel:
    """Model stub missing training_loss_from_inputs."""

    async_encode_safe = True

    def build_inputs(self, sample):
        return {}

    def prefetch_encode_fn(self, sample):
        return {}


class _UnsafeModel:
    """Model stub whose encode path is not replication-safe."""

    async_encode_safe = False

    def build_inputs(self, sample):
        return {}

    def training_loss_from_inputs(self, inputs):
        return inputs

    def prefetch_encode_fn(self, sample):
        return {}


class _FakeStream:
    """Opaque stream token produced by the fake platform."""

    def __init__(self, device=None):
        self.device = device


class _FakePlatform:
    """Accelerator-platform stub with the stream API surface."""

    def __init__(self, has_stream=True):
        self._has_stream = has_stream
        self.set_device_calls = []
        self.current = _StreamSpy()

    def set_device(self, device):
        self.set_device_calls.append(device)

    def stream(self, stream):
        return contextlib.nullcontext()

    def current_stream(self):
        return self.current

    @property
    def Stream(self):
        if not self._has_stream:
            raise AttributeError("no stream API on this platform")
        return _FakeStream


def _make_worker(model, platform, data_loader=None, enable_offload=False):
    """A worker-shaped namespace with the real overlap methods bound to it."""
    worker = SimpleNamespace(
        model=model,
        data_loader=[{"i": 0}] if data_loader is None else data_loader,
        data_iter=iter(()),
        device=0,
        torch_platform=platform,
        cfg=SimpleNamespace(actor={"enable_offload": enable_offload}),
        _encode_prefetch_factor=2,
        _encode_overlap_enabled=True,
        _encode_stream=None,
        _encode_prefetcher=None,
        _data_epoch=0,
    )
    worker._advance_data_epoch = types.MethodType(
        FSDPSftWorker._advance_data_epoch, worker
    )
    worker._start_encode_prefetcher = types.MethodType(
        FSDPSftWorker._start_encode_prefetcher, worker
    )
    logs = []
    worker.log_info = lambda msg: logs.append(("info", msg))
    worker.log_warning = lambda msg: logs.append(("warning", msg))
    return worker, logs


class TestStartEncodePrefetcher:
    def test_arms_and_feeds_batches_through_the_contract(self):
        worker, logs = _make_worker(
            _ContractModel(), _FakePlatform(), data_loader=[{"i": 0}]
        )

        worker._start_encode_prefetcher()

        assert worker._encode_overlap_enabled
        assert isinstance(worker.data_iter, EncodePrefetchIter)
        assert ("info", "encode_overlap enabled (prefetch_factor=2)") in logs

        # Epoch rollover inside the armed iterator goes through the bound
        # _advance_data_epoch, so the worker's epoch bookkeeping stays the
        # single owner.
        assert next(worker.data_iter) == {"payload": {"i": 0}}
        assert next(worker.data_iter) == {"payload": {"i": 0}}
        assert worker._data_epoch == 1

        worker._encode_prefetcher.stop()

    def test_model_without_contract_downgrades_to_sync(self):
        worker, logs = _make_worker(_NoSplitModel(), _FakePlatform())
        original_iter = worker.data_iter

        worker._start_encode_prefetcher()

        assert worker._encode_overlap_enabled is False
        assert worker.data_iter is original_iter
        assert any(
            "encode-overlap contract" in msg
            for level, msg in logs
            if level == "warning"
        )

    def test_model_without_async_encode_safety_downgrades_to_sync(self):
        worker, logs = _make_worker(_UnsafeModel(), _FakePlatform())
        original_iter = worker.data_iter

        worker._start_encode_prefetcher()

        assert worker._encode_overlap_enabled is False
        assert worker.data_iter is original_iter
        assert any(
            "encode-overlap contract" in msg
            for level, msg in logs
            if level == "warning"
        )

    def test_platform_without_stream_api_downgrades_to_sync(self):
        worker, logs = _make_worker(_ContractModel(), _FakePlatform(has_stream=False))
        original_iter = worker.data_iter

        worker._start_encode_prefetcher()

        assert worker._encode_overlap_enabled is False
        assert worker.data_iter is original_iter
        assert any("stream API" in msg for level, msg in logs if level == "warning")

    def test_enable_offload_downgrades_to_sync(self):
        worker, logs = _make_worker(
            _ContractModel(), _FakePlatform(), enable_offload=True
        )
        original_iter = worker.data_iter

        worker._start_encode_prefetcher()

        assert worker._encode_overlap_enabled is False
        assert worker.data_iter is original_iter
        assert any("enable_offload" in msg for level, msg in logs if level == "warning")

    def test_eval_only_run_disables_silently(self):
        worker, logs = _make_worker(_ContractModel(), _FakePlatform())
        worker.data_loader = None

        worker._start_encode_prefetcher()

        assert worker._encode_overlap_enabled is False
        assert logs == []


class TestAdvanceDataEpoch:
    def test_increments_epoch_and_forwards_to_loader(self):
        worker, _ = _make_worker(_ContractModel(), _FakePlatform())
        worker.data_loader = SimpleNamespace(
            set_epoch=lambda epoch: worker.__setattr__("seen_epoch", epoch)
        )

        assert worker._advance_data_epoch() == 1
        assert worker._data_epoch == 1
        assert worker.seen_epoch == 1
        assert worker._advance_data_epoch() == 2
        assert worker.seen_epoch == 2


class _TinyLoader:
    """Re-iterable loader yielding the same batches every epoch."""

    def __init__(self, batches):
        self._batches = list(batches)

    def __iter__(self):
        return iter(self._batches)


def _cuda_encode(batch):
    return {
        key: value.to("cuda", non_blocking=True) * 2 for key, value in batch.items()
    }


class TestAsyncEncodePrefetcherCuda:
    """End-to-end thread tests on a real CUDA stream; skipped without a GPU."""

    @pytest.fixture
    def prefetcher(self):
        loader = _TinyLoader([{"x": torch.ones(2)}, {"x": torch.ones(2) + 1}])
        stream = torch.cuda.Stream()
        prefetcher = AsyncEncodePrefetcher(
            dataloader=loader,
            encode_fn=_cuda_encode,
            stream=stream,
            device=torch.cuda.current_device(),
            platform=torch.cuda,
            prefetch_factor=1,
        )
        prefetcher.start()
        yield prefetcher
        prefetcher.stop()

    def test_roundtrip_epoch_rollover_and_stop(self, prefetcher):
        counter = SimpleNamespace(epochs=0)

        def advance_epoch():
            counter.epochs += 1
            return counter.epochs

        iterator = EncodePrefetchIter(
            prefetcher,
            prefetcher._stream,
            torch.cuda.current_stream,
            advance_epoch,
        )

        first = next(iterator)
        assert first["x"].is_cuda
        assert torch.allclose(first["x"].cpu(), torch.full((2,), 2.0))

        second = next(iterator)
        assert torch.allclose(second["x"].cpu(), torch.full((2,), 4.0))

        # Both batches consumed: the epoch rolls over inside the iterator and
        # the next batch comes from the re-created loader iteration.
        first_again = next(iterator)
        assert counter.epochs == 1
        assert torch.allclose(first_again["x"].cpu(), torch.full((2,), 2.0))

        prefetcher.stop()
        assert not prefetcher._thread.is_alive()

    def test_err_sentinel_carries_the_exception(self):
        def _boom(batch):
            raise ValueError("encode boom")

        prefetcher = AsyncEncodePrefetcher(
            dataloader=_TinyLoader([{"x": torch.ones(1)}]),
            encode_fn=_boom,
            stream=torch.cuda.Stream(),
            device=torch.cuda.current_device(),
            platform=torch.cuda,
            prefetch_factor=1,
        )
        prefetcher.start()
        try:
            status, payload = prefetcher.get_next()
        finally:
            prefetcher.stop()

        assert status == PREFETCH_ERR
        assert isinstance(payload, ValueError)
        assert str(payload) == "encode boom"

    def test_queue_stays_bounded_by_prefetch_factor(self):
        prefetcher = AsyncEncodePrefetcher(
            dataloader=_TinyLoader([{"x": torch.ones(1)}] * 5),
            encode_fn=_cuda_encode,
            stream=torch.cuda.Stream(),
            device=torch.cuda.current_device(),
            platform=torch.cuda,
            prefetch_factor=1,
        )
        prefetcher.start()
        try:
            time.sleep(0.5)
            assert prefetcher._q.qsize() <= 1
        finally:
            prefetcher.stop()


def _policy_sample():
    return {
        "video": torch.zeros(1, 3, 5, 32, 32),
        "context": torch.zeros(2, 3, 4),
        "context_mask": torch.ones(2, 3, dtype=torch.bool),
        "proprio": torch.randn(2, 8),
    }


@pytest.fixture
def policy_env(monkeypatch):
    """A fake FastWAMPolicy over stubbed vendor methods.

    The vendor ``FastWAM.build_inputs`` stub mirrors the real dispatch that
    matters here: it calls ``self._append_proprio_to_context``, which resolves
    to the adapter's override (deferred or real) on the fake instance.
    """
    pytest.importorskip("fastwam")
    import fastwam.models.wan22.fastwam as vendor_module

    from rlinf.models.embodiment.fastwam import fastwam_policy as policy_module

    policy = object.__new__(policy_module.FastWAMPolicy)
    torch.nn.Module.__init__(policy)
    policy.proprio_encoder = torch.nn.Linear(8, 4)
    policy.proprio_dim = 8
    policy.device = torch.device("cpu")
    policy.torch_dtype = torch.float32
    policy.video_expert = SimpleNamespace()
    policy.action_expert = SimpleNamespace()

    calls = []

    def vendor_build_inputs(self, sample, tiled=False):
        if sample.get("boom"):
            raise RuntimeError("boom")
        context, context_mask = self._append_proprio_to_context(
            sample["context"], sample["context_mask"], sample.get("proprio")
        )
        return {
            "context": context,
            "context_mask": context_mask,
            "input_latents": torch.zeros(1, 2, 2),
            "action": torch.zeros(1, 3, 4),
        }

    def vendor_training_loss(self, sample, tiled=False):
        calls.append(("training_loss", sample))
        return torch.tensor(1.0), {"loss_video": 2.0, "loss_action": 3.0}

    def vendor_training_loss_from_inputs(self, inputs):
        calls.append(("training_loss_from_inputs", inputs))
        return torch.tensor(1.5), {"loss_video": 2.5, "loss_action": 3.5}

    monkeypatch.setattr(vendor_module.FastWAM, "build_inputs", vendor_build_inputs)
    monkeypatch.setattr(vendor_module.FastWAM, "training_loss", vendor_training_loss)
    monkeypatch.setattr(
        vendor_module.FastWAM,
        "training_loss_from_inputs",
        vendor_training_loss_from_inputs,
    )

    return SimpleNamespace(
        policy=policy,
        module=policy_module,
        vendor=vendor_module,
        calls=calls,
    )


class TestFastWAMPolicyEncodeOverlap:
    def test_sft_forward_raw_sample_uses_training_loss(self, policy_env):
        out = policy_env.policy.sft_forward(_policy_sample())

        assert [name for name, _ in policy_env.calls] == ["training_loss"]
        torch.testing.assert_close(out["loss"], torch.tensor(1.0))
        torch.testing.assert_close(out["dynamics_loss"], torch.tensor(2.0))
        torch.testing.assert_close(out["action_loss"], torch.tensor(3.0))

    def test_sft_forward_rejects_none_data(self, policy_env):
        with pytest.raises(ValueError, match="requires `data`"):
            policy_env.policy.sft_forward(None)

    def test_build_inputs_without_defer_appends_proprio(self, policy_env):
        inputs = policy_env.policy.build_inputs(_policy_sample())

        assert policy_env.module._PENDING_PROPRIO_KEY not in inputs
        assert inputs["context"].shape == (2, 4, 4)
        assert inputs["context_mask"].shape == (2, 4)

    def test_prefetch_encode_fn_defers_proprio_append(self, policy_env):
        sample = _policy_sample()

        inputs = policy_env.policy.prefetch_encode_fn(sample)

        assert inputs[policy_env.module._PENDING_PROPRIO_KEY] is sample["proprio"]
        assert inputs["context"].shape == (2, 3, 4)
        assert inputs["context_mask"].shape == (2, 3)
        assert not getattr(policy_env.module._defer_state, "active", False)

    def test_prefetch_encode_fn_resets_defer_flag_on_error(self, policy_env):
        sample = _policy_sample()
        sample["boom"] = True

        with pytest.raises(RuntimeError, match="boom"):
            policy_env.policy.prefetch_encode_fn(sample)

        assert not getattr(policy_env.module._defer_state, "active", False)

    def test_defer_state_is_thread_local(self, policy_env):
        result = {}

        def defer_on_other_thread():
            result["inputs"] = policy_env.policy.prefetch_encode_fn(_policy_sample())

        thread = threading.Thread(target=defer_on_other_thread)
        thread.start()
        thread.join()

        assert policy_env.module._PENDING_PROPRIO_KEY in result["inputs"]
        # The training thread never sees the other thread's defer flag, so a
        # direct append still runs the real proprio encoder.
        context, context_mask = policy_env.policy._append_proprio_to_context(
            torch.zeros(2, 3, 4), torch.ones(2, 3, dtype=torch.bool), torch.randn(2, 8)
        )
        assert context.shape == (2, 4, 4)

    def test_sft_forward_consumes_prebuilt_inputs(self, policy_env):
        inputs = policy_env.policy.prefetch_encode_fn(_policy_sample())

        out = policy_env.policy.sft_forward(inputs)

        assert [name for name, _ in policy_env.calls] == ["training_loss_from_inputs"]
        consumed = policy_env.calls[0][1]
        assert policy_env.module._PENDING_PROPRIO_KEY not in consumed
        # The deferred append ran on the consuming call, extending context.
        assert consumed["context"].shape == (2, 4, 4)
        torch.testing.assert_close(out["loss"], torch.tensor(1.5))

    def test_sft_forward_prebuilt_without_pending_skips_append(self, policy_env):
        prebuilt = {
            "input_latents": torch.zeros(1, 2, 2),
            "context": torch.zeros(2, 3, 4),
            "context_mask": torch.ones(2, 3, dtype=torch.bool),
            "action": torch.zeros(1, 3, 4),
        }

        policy_env.policy.sft_forward(prebuilt)

        consumed = policy_env.calls[0][1]
        assert consumed["context"].shape == (2, 3, 4)

    def test_sft_forward_prebuilt_without_split_raises(self, policy_env, monkeypatch):
        monkeypatch.delattr(policy_env.vendor.FastWAM, "training_loss_from_inputs")
        prebuilt = {
            "input_latents": torch.zeros(1),
            "context": torch.zeros(2, 3, 4),
            "context_mask": torch.ones(2, 3, dtype=torch.bool),
            "action": torch.zeros(1, 3, 4),
        }

        with pytest.raises(RuntimeError, match="upgrade the fastwam dependency"):
            policy_env.policy.sft_forward(prebuilt)

    def test_async_encode_safe_true_for_replicated_vae(self, policy_env):
        policy_env.policy.vae = torch.nn.Linear(2, 2)

        assert policy_env.policy.async_encode_safe

    def test_async_encode_safe_false_for_sharded_vae(self, policy_env):
        sharded_param = torch.Tensor.__new__(DTensor)
        policy_env.policy.vae = SimpleNamespace(
            parameters=lambda: iter([sharded_param])
        )

        assert not policy_env.policy.async_encode_safe
