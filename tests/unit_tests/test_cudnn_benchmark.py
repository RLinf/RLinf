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

"""Unit tests for the cudnn-benchmark knob on the SFT worker path.

The worker tests bind the real ``FSDPSftWorker`` methods to a fake worker
and flip the real ``torch.backends.cudnn.benchmark`` global, saving and
restoring it around each flip. The config test pins the shipped default so
the knob stays opt-in.
"""

from __future__ import annotations

from pathlib import Path
from types import MethodType, SimpleNamespace

import torch
from omegaconf import OmegaConf

from rlinf.workers.sft.fsdp_sft_worker import FSDPSftWorker

MODEL_CONFIG_PATH = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "sft"
    / "config"
    / "model"
    / "fastwam.yaml"
)


def _make_worker(*, cudnn_benchmark=False, enable_offload=False, cfg=None):
    """Build a fake SFT worker with the real init and hook methods bound."""
    if cfg is None:
        cfg = {
            "actor": {
                "enable_offload": enable_offload,
                "model": {"cudnn_benchmark": cudnn_benchmark},
            }
        }
    worker = SimpleNamespace(cfg=OmegaConf.create(cfg), log_lines=[])
    worker.log_info = lambda message: worker.log_lines.append(("info", message))
    for name in ("_enable_cudnn_benchmark", "init_worker"):
        setattr(worker, name, MethodType(getattr(FSDPSftWorker, name), worker))
    return worker


class TestFSDPSftWorkerCudnnBenchmark:
    """FSDPSftWorker cudnn_benchmark gating and the torch global it sets."""

    def test_init_worker_enables_the_torch_global(self):
        """The knob on: init_worker flips torch.backends.cudnn.benchmark."""
        worker = _make_worker(cudnn_benchmark=True)
        worker._infer_total_training_steps = lambda: None
        worker.setup_model_and_optimizer = lambda: None

        previous = torch.backends.cudnn.benchmark
        try:
            worker.init_worker()
            assert torch.backends.cudnn.benchmark is True
        finally:
            torch.backends.cudnn.benchmark = previous
        assert any(
            level == "info" and "cudnn_benchmark enabled" in message
            for level, message in worker.log_lines
        )

    def test_init_worker_leaves_the_global_alone_by_default(self):
        """The knob off: the torch global and the worker log stay untouched."""
        worker = _make_worker(cudnn_benchmark=False)
        worker._infer_total_training_steps = lambda: None
        worker.setup_model_and_optimizer = lambda: None

        previous = torch.backends.cudnn.benchmark
        try:
            worker.init_worker()
            assert torch.backends.cudnn.benchmark is previous
        finally:
            torch.backends.cudnn.benchmark = previous
        assert worker.log_lines == []

    def test_init_worker_tolerates_a_missing_knob(self):
        """A model config without the key runs with no flag change."""
        worker = _make_worker(cfg={"actor": {"model": {}}})
        worker._infer_total_training_steps = lambda: None
        worker.setup_model_and_optimizer = lambda: None

        previous = torch.backends.cudnn.benchmark
        try:
            worker.init_worker()
            assert torch.backends.cudnn.benchmark is previous
        finally:
            torch.backends.cudnn.benchmark = previous

    def test_offload_runs_before_the_flag_is_set(self):
        """With offload on, the autotune flag is still set after it."""
        worker = _make_worker(cudnn_benchmark=True, enable_offload=True)
        order = []
        worker._infer_total_training_steps = lambda: order.append("steps")
        worker.setup_model_and_optimizer = lambda: order.append("setup")
        worker.offload_param_and_grad = lambda: order.append("offload_p")
        worker.offload_optimizer = lambda: order.append("offload_o")

        previous = torch.backends.cudnn.benchmark
        try:
            worker.init_worker()
            assert order == ["steps", "setup", "offload_p", "offload_o"]
            assert torch.backends.cudnn.benchmark is True
        finally:
            torch.backends.cudnn.benchmark = previous


class TestFastwamModelConfigCudnnBenchmark:
    """The shipped fastwam model config default."""

    def test_ships_the_knob_off(self):
        """examples/.../model/fastwam.yaml ships cudnn_benchmark: false."""
        model_cfg = OmegaConf.load(MODEL_CONFIG_PATH)
        assert model_cfg.cudnn_benchmark is False
