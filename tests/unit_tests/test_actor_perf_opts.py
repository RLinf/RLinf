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

"""Unit tests for Actor micro-batch length sorting and selective gradient checkpointing."""

import torch
import torch.nn as nn

from rlinf.hybrid_engines.fsdp.fsdp_model_manager import (
    _apply_selective_gradient_checkpointing,
)
from rlinf.workers.actor.ma_fsdp_actor_worker import _sort_dynamic_batch_by_length


class _DummyLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gradient_checkpointing = True
        self.proj = nn.Linear(4, 4)


class _DummyModel(nn.Module):
    def __init__(self, num_layers: int) -> None:
        super().__init__()
        self.gradient_checkpointing = True
        self.layers = nn.ModuleList([_DummyLayer() for _ in range(num_layers)])


def test_sort_dynamic_batch_by_length_reorders_lists_and_tensors() -> None:
    batch = {
        "input_ids": [
            torch.arange(10),
            torch.arange(40),
            torch.arange(25),
            torch.arange(5),
        ],
        "response_mask": [
            torch.ones(10),
            torch.ones(40),
            torch.ones(25),
            torch.ones(5),
        ],
        "rewards": torch.tensor([0.0, 0.4, 0.2, 1.0]),
        "multi_modal_inputs": [{"id": 0}, {"id": 1}, {"id": 2}, {"id": 3}],
        "scalar_meta": "keep_me",
    }

    sorted_batch = _sort_dynamic_batch_by_length(batch)
    assert [len(row) for row in sorted_batch["input_ids"]] == [40, 25, 10, 5]
    assert [len(row) for row in sorted_batch["response_mask"]] == [40, 25, 10, 5]
    assert torch.allclose(sorted_batch["rewards"], torch.tensor([0.4, 0.2, 0.0, 1.0]))
    assert [m["id"] for m in sorted_batch["multi_modal_inputs"]] == [1, 2, 0, 3]
    assert sorted_batch["scalar_meta"] == "keep_me"


def test_sort_dynamic_batch_by_length_edge_cases() -> None:
    single = {"input_ids": [torch.arange(7)], "rewards": torch.tensor([1.0])}
    assert _sort_dynamic_batch_by_length(single) is single

    already = {
        "input_ids": [torch.arange(20), torch.arange(10)],
        "rewards": torch.tensor([0.2, 0.0]),
    }
    assert _sort_dynamic_batch_by_length(already) is already


def test_selective_gradient_checkpointing_uniform_ratios() -> None:
    model_75 = _DummyModel(64)
    num_ckpt, total = _apply_selective_gradient_checkpointing(model_75, 0.75)
    assert (num_ckpt, total) == (48, 64)
    flags = [layer.gradient_checkpointing for layer in model_75.layers]
    assert sum(flags) == 48
    # Uniform interleaving: every window of 4 layers has exactly 3 checkpointed.
    for start in range(0, 64, 4):
        assert sum(flags[start : start + 4]) == 3

    model_50 = _DummyModel(64)
    num_ckpt, total = _apply_selective_gradient_checkpointing(model_50, 0.5)
    assert (num_ckpt, total) == (32, 64)
    flags_50 = [layer.gradient_checkpointing for layer in model_50.layers]
    for start in range(0, 64, 2):
        assert sum(flags_50[start : start + 2]) == 1

    model_100 = _DummyModel(16)
    num_ckpt, total = _apply_selective_gradient_checkpointing(model_100, 1.0)
    assert (num_ckpt, total) == (16, 16)
    assert all(layer.gradient_checkpointing for layer in model_100.layers)
