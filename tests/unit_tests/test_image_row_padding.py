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

"""DP row padding of image batches: a rank with fewer rows than its peers must still
run the vision tower in every micro-batch, or its FSDP collectives fall out of step
with the other ranks and training hangs."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from rlinf.data.schema.actor_batch import pad_actor_batch_rows
from rlinf.scheduler import Worker
from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor


def peer_has(monkeypatch, rows):
    """The DP peers' largest row count is ``rows``."""

    def all_reduce(tensor, op=None, group=None):
        tensor.fill_(max(int(tensor), rows))

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)


def rows(n, images=True):
    """``n`` rows of 2 prompt + 2 response tokens; row i's patches are filled with i + 1."""
    batch = {
        "idx_to_traj": list(range(n)),
        "input_ids": [torch.tensor([i + 1, 7, 8, 9]) for i in range(n)],
        "attention_mask": [torch.ones(4, dtype=torch.bool) for _ in range(n)],
        "position_ids": [torch.arange(4) for _ in range(n)],
        "response_mask": [torch.tensor([False, False, True, True]) for _ in range(n)],
        "loss_scales": [torch.tensor([0.0, 0.0, 1.0, 1.0]) for _ in range(n)],
        "advantages": [torch.full((4,), 0.5) for _ in range(n)],
        "rollout_logprobs": [torch.full((4,), -0.1) for _ in range(n)],
        "rewards": torch.ones(n),
        "prompt_lengths": torch.full((n,), 2),
    }
    if images:
        batch["multi_modal_inputs"] = [
            {"pixel_values": torch.full((4, 3), float(i + 1)), "image_grid_thw": torch.tensor([[1, 2, 2]])}
            for i in range(n)
        ]
        batch["multi_modal_inputs"][0] = None
    return batch


def test_image_padding_rows_copy_an_image_row_without_loss(monkeypatch):
    peer_has(monkeypatch, 5)
    batch = rows(3)
    padded = pad_actor_batch_rows(batch, 1, None, "cpu")

    assert len(batch["input_ids"]) == 3
    assert all(len(v) == 5 for v in padded.values())
    for i in (3, 4):
        assert padded["multi_modal_inputs"][i] is batch["multi_modal_inputs"][1]
        assert torch.equal(padded["input_ids"][i], batch["input_ids"][1])
        assert torch.equal(padded["position_ids"][i], batch["position_ids"][1])
        assert padded["attention_mask"][i].all()
        for key in ("response_mask", "loss_scales", "advantages", "rollout_logprobs"):
            assert padded[key][i].shape == (4,) and not padded[key][i].any()
    assert padded["rewards"][3:].eq(0).all() and padded["idx_to_traj"][3:] == [0, 0]


def test_text_padding_rows_stay_one_token(monkeypatch):
    peer_has(monkeypatch, 4)
    padded = pad_actor_batch_rows(rows(3, images=False), 1, None, "cpu")
    assert "multi_modal_inputs" not in padded
    assert padded["input_ids"][3].shape == (1,) and padded["attention_mask"][3].all()
    assert not padded["response_mask"][3].any()


@pytest.mark.parametrize("divisor", [1, 2])
def test_every_micro_batch_of_a_padded_rank_feeds_images(monkeypatch, divisor):
    seen = []

    class CaptureModel(torch.nn.Module):
        def forward(self, input_ids, attention_mask=None, position_ids=None, **kwargs):
            seen.append(kwargs)
            return SimpleNamespace(logits=torch.zeros((*input_ids.shape, 16)))

    monkeypatch.setattr(Worker, "torch_device_type", "cpu")
    actor = MAFSDPActor.__new__(MAFSDPActor)
    actor.enable_dynamic_batch_size = False
    actor.torch_platform = SimpleNamespace(current_device=lambda: "cpu")
    actor.tokenizer = SimpleNamespace(eos_token_id=0)
    actor.cfg = OmegaConf.create({"algorithm": {"sampling_params": {"temperature": 1.0}}})
    actor.model, actor.amp_context, actor.entropy_op_type = CaptureModel(), nullcontext(), "torch"

    peer_has(monkeypatch, 6)
    batch = rows(2)
    batch["multi_modal_inputs"][0] = batch["multi_modal_inputs"][1]
    padded = pad_actor_batch_rows(batch, divisor, None, "cpu")
    micros, _, _ = MAFSDPActor._split_to_micro_batch(padded, False, split_num=len(padded["input_ids"]))
    for micro in micros:
        actor.forward_batch(micro)
    assert len(seen) == 6 and all("pixel_values" in kwargs for kwargs in seen)
