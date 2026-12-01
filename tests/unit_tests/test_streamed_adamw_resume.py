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

from unittest.mock import MagicMock

import pytest
import torch

from rlinf.hybrid_engines.fsdp.optim import StreamedAdamW


def test_preserve_host_state_on_load_keeps_cpu_fp32_precision():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16, device=device))
    opt = torch.optim.AdamW([p], lr=1e-6, fused=False, foreach=True)
    streamed = StreamedAdamW(opt)

    # Values with FP32 precision that BF16 truncation would destroy.
    expected_m = torch.full((16,), 1.0 + 1e-6, dtype=torch.float32)
    expected_v = torch.full((16,), 1e-7, dtype=torch.float32)
    expected_master = torch.full((16,), 2.0 + 1e-6, dtype=torch.float32)
    sd = {
        "state": {
            0: {
                "step": torch.tensor(8.0, dtype=torch.float32),
                "exp_avg": expected_m.clone(),
                "exp_avg_sq": expected_v.clone(),
                "fp32_master_param": expected_master.clone(),
            }
        },
        "param_groups": opt.state_dict()["param_groups"],
    }

    with streamed.preserve_host_state_on_load():
        opt.load_state_dict(sd)
    streamed.restore_host_state()

    # Check optimizer state stays on CPU in exact FP32 (never truncated to BF16 or moved to CUDA).
    state = opt.state[p]
    assert state["step"].device.type == "cpu"
    assert state["step"].dtype == torch.float32
    assert float(state["step"].item()) == 8.0

    for key, expected in (
        ("exp_avg", expected_m),
        ("exp_avg_sq", expected_v),
        ("fp32_master_param", expected_master),
    ):
        tensor = state[key]
        assert tensor.device.type == "cpu"
        assert tensor.dtype == torch.float32
        if torch.cuda.is_available():
            assert tensor.is_pinned()
        assert torch.equal(tensor, expected)

    p.grad = torch.ones_like(p)
    assert streamed.is_ready()


def test_preserve_host_state_restores_policy_and_ignores_other_optimizers():
    p_stream = torch.nn.Parameter(torch.randn(8, dtype=torch.bfloat16))
    p_other = torch.nn.Parameter(torch.randn(8, dtype=torch.bfloat16))
    opt_stream = torch.optim.AdamW([p_stream], fused=False, foreach=True)
    opt_other = torch.optim.AdamW([p_other], fused=False, foreach=True)
    streamed = StreamedAdamW(opt_stream)

    orig_policy = torch.optim.Optimizer._process_value_according_to_param_policy

    other_sd = {
        "state": {
            0: {
                "step": torch.tensor(3.0, dtype=torch.float32),
                "exp_avg": torch.ones(8, dtype=torch.float32),
                "exp_avg_sq": torch.ones(8, dtype=torch.float32),
            }
        },
        "param_groups": opt_other.state_dict()["param_groups"],
    }
    with streamed.preserve_host_state_on_load():
        # Unrelated optimizer still follows PyTorch's default policy.
        opt_other.load_state_dict(other_sd)
        assert opt_other.state[p_other]["exp_avg"].dtype == torch.bfloat16

    # Policy must be restored after exiting the context manager.
    assert (
        torch.optim.Optimizer._process_value_according_to_param_policy is orig_policy
    )


def test_restore_host_state_moves_gpu_or_bf16_state_back_to_cpu_fp32():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = torch.nn.Parameter(torch.randn(8, dtype=torch.bfloat16, device=device))
    opt = torch.optim.AdamW([p], fused=False, foreach=True)
    streamed = StreamedAdamW(opt)

    # Simulate state having been forced onto device/bf16.
    opt.state[p] = {
        "step": torch.tensor(5.0, device=device, dtype=torch.float32),
        "exp_avg": torch.ones(8, device=device, dtype=torch.bfloat16),
        "exp_avg_sq": torch.ones(8, device=device, dtype=torch.bfloat16),
    }

    streamed.restore_host_state()

    state = opt.state[p]
    assert state["step"].device.type == "cpu"
    assert state["exp_avg"].device.type == "cpu"
    assert state["exp_avg"].dtype == torch.float32
    assert state["exp_avg_sq"].device.type == "cpu"
    assert state["exp_avg_sq"].dtype == torch.float32
    assert "fp32_master_param" in state
    assert state["fp32_master_param"].device.type == "cpu"
    assert state["fp32_master_param"].dtype == torch.float32

    p.grad = torch.ones_like(p)
    assert streamed.is_ready()


def test_fsdp_model_manager_load_checkpoint_preserves_streamed_adamw():
    pytest.importorskip("transformers")
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = torch.nn.Parameter(torch.randn(8, dtype=torch.bfloat16, device=device))
    opt = torch.optim.AdamW([p], fused=False, foreach=True)
    streamed = StreamedAdamW(opt)

    mgr = FSDPModelManager.__new__(FSDPModelManager)
    mgr.is_weight_offloaded = False
    mgr.is_optimizer_offloaded = False
    mgr.model = torch.nn.Module()
    mgr.optimizer = opt
    mgr.lr_scheduler = MagicMock()
    mgr._streamed_adamw = streamed
    mgr.torch_platform = MagicMock()

    expected_m = torch.full((8,), 1.0 + 1e-6, dtype=torch.float32)
    sd = {
        "state": {
            0: {
                "step": torch.tensor(8.0, dtype=torch.float32),
                "exp_avg": expected_m.clone(),
                "exp_avg_sq": torch.full((8,), 2e-6, dtype=torch.float32),
                "fp32_master_param": torch.full((8,), 3.0 + 1e-6, dtype=torch.float32),
            }
        },
        "param_groups": opt.state_dict()["param_groups"],
    }

    mgr._strategy = MagicMock()
    mgr._strategy.load_checkpoint.side_effect = lambda m, o, s, path: o.load_state_dict(
        sd
    )

    mgr.load_checkpoint("/tmp/fake_ckpt")

    assert opt.state[p]["exp_avg"].device.type == "cpu"
    assert opt.state[p]["exp_avg"].dtype == torch.float32
    assert torch.equal(opt.state[p]["exp_avg"], expected_m)
    mgr.torch_platform.empty_cache.assert_called_once()
