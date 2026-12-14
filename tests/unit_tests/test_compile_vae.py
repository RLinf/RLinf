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

"""Unit tests for the fastwam compile-VAE knob.

The policy tests build a bare ``FastWAMPolicy`` around a fake VAE and patch
``torch.compile`` with a recorder: mode wiring, the ``reduce-overhead`` clone
wrapper (against cudagraph output aliasing), the missing-``single_encode``
warning no-op, and the one-time device moves of ``mean`` / ``std`` / ``scale``.
They skip when fastwam is absent (as in the unit CI environment). The worker
tests bind the real ``FSDPSftWorker`` methods to a fake worker and cover the
knob gating, the offload and missing-method downgrades, and the
``init_worker`` wiring.
"""

from __future__ import annotations

import logging
from types import MethodType, SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from rlinf.workers.sft.fsdp_sft_worker import FSDPSftWorker


class _FakeVae:
    """Minimal VAE stand-in exposing the surface compile_vae touches."""

    def __init__(self, mean=None, std=None, scale=None):
        self.mean = mean
        self.std = std
        self.scale = scale
        self.single_encode_calls = []

    def single_encode(self, video):
        self.single_encode_calls.append(video)
        return video


class _EncodelessVae:
    """VAE stand-in without the compile target method."""

    mean = None
    std = None
    scale = None


class _RecordingModel:
    """Model stand-in recording compile_vae invocations."""

    def __init__(self, with_compile_vae=True):
        self.compile_vae_modes = []
        if with_compile_vae:

            def _compile_vae(mode="default"):
                self.compile_vae_modes.append(mode)

            self.compile_vae = _compile_vae


def _make_policy(vae, device="cpu"):
    """Build a bare FastWAMPolicy carrying only what compile_vae reads."""
    pytest.importorskip("fastwam")
    from rlinf.models.embodiment.fastwam import fastwam_policy as policy_module

    policy = object.__new__(policy_module.FastWAMPolicy)
    policy.vae = vae
    policy.device = torch.device(device)
    return policy


def _patch_torch_compile(monkeypatch):
    """Replace torch.compile with a recorder; the wrapper stays callable."""
    calls = []

    def fake_compile(fn, mode=None, **kwargs):
        calls.append((fn, mode))

        def wrapped(*args, **kwargs2):
            return fn(*args, **kwargs2)

        return wrapped

    monkeypatch.setattr(torch, "compile", fake_compile)
    return calls


def _make_worker(*, compile_vae=False, enable_offload=False, cfg=None, model=None):
    """Build a fake SFT worker with the real hook methods bound."""
    if cfg is None:
        cfg = {
            "actor": {
                "enable_offload": enable_offload,
                "model": {"compile_vae": compile_vae},
            }
        }
    worker = SimpleNamespace(
        cfg=OmegaConf.create(cfg),
        model=model if model is not None else _RecordingModel(),
        log_lines=[],
    )
    worker.log_info = lambda message: worker.log_lines.append(("info", message))
    worker.log_warning = lambda message: worker.log_lines.append(("warning", message))
    for name in ("_compile_model_encode", "init_worker"):
        setattr(worker, name, MethodType(getattr(FSDPSftWorker, name), worker))
    return worker


class TestFastWAMPolicyCompileVae:
    """FastWAMPolicy.compile_vae wiring, clone wrapper, and stat moves."""

    def test_default_mode_compiles_single_encode(self, monkeypatch):
        """Default mode replaces single_encode with the compiled wrapper."""
        calls = _patch_torch_compile(monkeypatch)
        vae = _FakeVae()
        original = vae.single_encode
        policy = _make_policy(vae)

        policy.compile_vae()

        assert len(calls) == 1
        compiled_fn, mode = calls[0]
        assert compiled_fn == original
        assert mode == "default"
        assert vae.single_encode is not original
        # the wrapped callable still routes to the original encode
        out = vae.single_encode(torch.zeros(2))
        assert out.shape == (2,)
        assert len(vae.single_encode_calls) == 1

    def test_reduce_overhead_clones_the_compiled_output(self, monkeypatch):
        """reduce-overhead: two calls must not alias one static buffer."""
        shared = torch.zeros(3)

        def fake_compile(fn, mode=None, **kwargs):
            def compiled(*args, **kwargs2):
                return shared

            return compiled

        monkeypatch.setattr(torch, "compile", fake_compile)
        vae = _FakeVae()
        policy = _make_policy(vae)

        policy.compile_vae(mode="reduce-overhead")

        first = vae.single_encode(torch.zeros(1))
        second = vae.single_encode(torch.zeros(1))
        assert first is not second
        assert torch.equal(first, shared)
        assert torch.equal(second, shared)

    def test_reduce_overhead_requests_the_mode(self, monkeypatch):
        """reduce-overhead is forwarded to torch.compile."""
        calls = _patch_torch_compile(monkeypatch)
        policy = _make_policy(_FakeVae())

        policy.compile_vae(mode="reduce-overhead")

        assert calls[0][1] == "reduce-overhead"

    def test_missing_single_encode_warns_and_skips(self, monkeypatch, caplog):
        """A VAE without single_encode logs a warning and compiles nothing."""
        calls = _patch_torch_compile(monkeypatch)
        policy = _make_policy(_EncodelessVae())

        with caplog.at_level(logging.WARNING):
            policy.compile_vae()

        assert calls == []
        assert "single_encode" in caplog.text
        assert "skipping" in caplog.text

    def test_moves_off_device_stats_once(self, monkeypatch):
        """mean / std / scale move to the device; non-tensors pass through."""
        _patch_torch_compile(monkeypatch)
        in_scale = torch.zeros(2)
        vae = _FakeVae(
            mean=torch.zeros(3),
            std=torch.zeros(3),
            scale=[in_scale, "raw", 3],
        )
        policy = _make_policy(vae, device="meta")

        policy.compile_vae()

        assert vae.mean.device.type == "meta"
        assert vae.std.device.type == "meta"
        assert vae.scale[0].device.type == "meta"
        assert vae.scale[1] == "raw"
        assert vae.scale[2] == 3

    def test_keeps_on_device_stats_alone(self, monkeypatch):
        """Stats already on the device are not copied or reassigned."""
        calls = _patch_torch_compile(monkeypatch)
        mean = torch.zeros(3)
        std = torch.zeros(3)
        scale_member = torch.zeros(2)
        vae = _FakeVae(mean=mean, std=std, scale=[scale_member])
        policy = _make_policy(vae, device="cpu")

        policy.compile_vae()

        assert vae.mean is mean
        assert vae.std is std
        assert vae.scale[0] is scale_member
        assert len(calls) == 1


class TestFSDPSftWorkerCompileHook:
    """FSDPSftWorker._compile_model_encode and its init_worker wiring."""

    def test_hook_invokes_model_compile_vae(self):
        """The hook calls model.compile_vae and logs the engagement line."""
        worker = _make_worker(compile_vae=True)

        worker._compile_model_encode()

        assert worker.model.compile_vae_modes == ["default"]
        assert ("info", "compile_vae enabled") in worker.log_lines

    def test_hook_skips_when_offload_enabled(self):
        """enable_offload wins over compile_vae with a warning."""
        worker = _make_worker(compile_vae=True, enable_offload=True)

        worker._compile_model_encode()

        assert worker.model.compile_vae_modes == []
        assert any(
            level == "warning" and "enable_offload" in message
            for level, message in worker.log_lines
        )

    def test_hook_skips_when_model_has_no_compile_vae(self):
        """A model without compile_vae is skipped with a warning."""
        worker = _make_worker(
            compile_vae=True, model=_RecordingModel(with_compile_vae=False)
        )

        worker._compile_model_encode()

        assert worker.model.compile_vae_modes == []
        assert any(
            level == "warning" and "compile_vae()" in message
            for level, message in worker.log_lines
        )

    def test_init_worker_wires_the_hook(self):
        """init_worker runs the hook after model setup when the knob is set."""
        worker = _make_worker(compile_vae=True)
        order = []
        worker._infer_total_training_steps = lambda: order.append("steps")
        worker.setup_model_and_optimizer = lambda: order.append("setup")

        worker.init_worker()

        assert order == ["steps", "setup"]
        assert worker.model.compile_vae_modes == ["default"]
        assert ("info", "compile_vae enabled") in worker.log_lines

    def test_init_worker_leaves_the_knob_off_by_default(self):
        """The knob off: no compile call, no log lines."""
        worker = _make_worker(compile_vae=False)
        worker._infer_total_training_steps = lambda: None
        worker.setup_model_and_optimizer = lambda: None

        worker.init_worker()

        assert worker.model.compile_vae_modes == []
        assert worker.log_lines == []

    def test_init_worker_tolerates_a_missing_knob(self):
        """A model config without the key defaults to off."""
        worker = _make_worker(cfg={"actor": {"model": {}}})
        worker._infer_total_training_steps = lambda: None
        worker.setup_model_and_optimizer = lambda: None

        worker.init_worker()

        assert worker.model.compile_vae_modes == []

    def test_init_worker_offload_takes_precedence(self):
        """Offload runs and the compile hook then downgrades with a warning."""
        worker = _make_worker(compile_vae=True, enable_offload=True)
        order = []
        worker._infer_total_training_steps = lambda: order.append("steps")
        worker.setup_model_and_optimizer = lambda: order.append("setup")
        worker.offload_param_and_grad = lambda: order.append("offload_p")
        worker.offload_optimizer = lambda: order.append("offload_o")

        worker.init_worker()

        assert order == ["steps", "setup", "offload_p", "offload_o"]
        assert worker.model.compile_vae_modes == []
        assert any(level == "warning" for level, _ in worker.log_lines)
