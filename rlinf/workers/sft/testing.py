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

"""CPU verification helper for registered SFT dataloaders and losses."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Mapping
from contextlib import nullcontext
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig

from rlinf.algorithms.sft import (
    SftLossOutput,
    SftStepContext,
    get_sft_loss_spec,
)
from rlinf.config import validate_sft_cfg
from rlinf.data.sft import SftDataScheduler


def _snapshot_batch(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _snapshot_batch(getattr(value, f.name))
            for f in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {k: _snapshot_batch(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_snapshot_batch(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_snapshot_batch(v) for v in value)
    return copy.deepcopy(value)


def _assert_batch_equal(expected: Any, actual: Any, *, path: str) -> None:
    if torch.is_tensor(expected):
        if not torch.is_tensor(actual) or not torch.equal(expected, actual):
            raise AssertionError(f"Tensor mismatch after resume at {path}.")
        return
    if isinstance(expected, np.ndarray):
        if not isinstance(actual, np.ndarray) or not np.array_equal(expected, actual):
            raise AssertionError(f"Numpy array mismatch after resume at {path}.")
        return
    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping) or set(expected.keys()) != set(
            actual.keys()
        ):
            raise AssertionError(f"Mapping key mismatch after resume at {path}.")
        for key in expected:
            _assert_batch_equal(expected[key], actual[key], path=f"{path}.{key}")
        return
    if isinstance(expected, (list, tuple)):
        if len(expected) != len(actual):
            raise AssertionError(f"Sequence length mismatch after resume at {path}.")
        for i, (e_item, a_item) in enumerate(zip(expected, actual)):
            _assert_batch_equal(e_item, a_item, path=f"{path}[{i}]")
        return
    if expected != actual:
        raise AssertionError(
            f"Value mismatch after resume at {path}: expected {expected!r}, got {actual!r}."
        )


def verify_sft_extension(
    *,
    cfg: DictConfig,
    model: torch.nn.Module,
    steps: int = 2,
    world_size: int = 1,
    rank: int = 0,
) -> dict[str, Any]:
    """Run a fast CPU verification for registered SFT datasets and losses.

    Validates schema conformance via ``validate_sft_cfg``, exercises multi-dataset
    scheduling and backward pass on a deep-copied model, verifies all active
    gradients are finite, and checks exact mid-run resume parity.
    """
    if steps < 2:
        raise ValueError(f"Expected steps >= 2 for resume check, got {steps}.")
    if world_size <= 0:
        raise ValueError(f"Expected world_size > 0, got {world_size}.")

    validate_sft_cfg(cfg)

    global_bs = int(cfg.actor.global_batch_size)
    micro_bs = int(cfg.actor.micro_batch_size)
    if global_bs % (micro_bs * world_size) != 0:
        raise ValueError(
            f"actor.global_batch_size ({global_bs}) must be divisible by "
            f"micro_batch_size ({micro_bs}) * world_size ({world_size})."
        )
    grad_accum = global_bs // micro_bs // world_size

    datasets_raw = cfg.data.get("train_datasets", None)
    if not datasets_raw:
        raise ValueError(
            "Expected cfg.data.train_datasets to be non-empty for verification."
        )

    def _build_scheduler() -> SftDataScheduler:
        return SftDataScheduler.from_config(
            cfg,
            datasets_cfg=datasets_raw,
            world_size=world_size,
            rank=rank,
            gradient_accumulation=grad_accum,
        )

    working_model = copy.deepcopy(model)
    scheduler = _build_scheduler()
    optimizer = torch.optim.SGD(working_model.parameters(), lr=1e-2)
    recorded_steps: list[dict[str, float]] = []
    saved_state: dict[str, Any] | None = None
    post_resume_reference: list[tuple[str, Any]] = []

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        step_losses: dict[str, list[float]] = {}
        for item in scheduler.iter_step(step):
            if step == 1:
                post_resume_reference.append(
                    (item.dataset_name, _snapshot_batch(item.batch))
                )
            loss_spec = get_sft_loss_spec(item.dataset_config.loss)
            ctx = SftStepContext(
                dataset_name=item.dataset_name,
                global_step=step,
                micro_batch_idx=item.micro_batch_idx,
                gradient_accumulation=grad_accum,
                dataset_micro_batches=item.dataset_micro_batches,
                forward_mode=item.dataset_config.forward_mode,
                loss_weight=item.dataset_config.loss_weight,
                rank=rank,
                world_size=world_size,
                device=torch.device("cpu"),
                amp_context=nullcontext(),
                dataloader_config=item.dataset_config.dataloader_config,
                loss_config=item.dataset_config.loss_config,
            )
            loss_out = loss_spec.fn(working_model, item.batch, ctx, cfg)
            if not isinstance(loss_out, SftLossOutput):
                raise TypeError(
                    f"SFT loss '{loss_spec.name}' must return SftLossOutput, "
                    f"got {type(loss_out).__name__}."
                )
            if loss_out.loss.ndim != 0:
                raise ValueError(
                    f"SFT loss '{loss_spec.name}' must return a scalar tensor, "
                    f"got shape {tuple(loss_out.loss.shape)}."
                )
            (loss_out.loss * item.loss_scale).backward()
            step_losses.setdefault(item.dataset_name, []).append(
                float(loss_out.loss.detach().item())
            )

        grads = [
            p.grad
            for p in working_model.parameters()
            if p.requires_grad and p.grad is not None
        ]
        if not grads:
            raise AssertionError(
                f"Expected at least one trainable parameter with gradient at step {step}."
            )
        if not all(torch.isfinite(g).all() for g in grads):
            raise AssertionError(
                f"Found non-finite (NaN/Inf) gradients at step {step}."
            )
        optimizer.step()
        recorded_steps.append(
            {
                f"{name}/loss": sum(vals) / len(vals)
                for name, vals in step_losses.items()
            }
        )
        if step == 0:
            saved_state = scheduler.state_dict()

    resumed_scheduler = _build_scheduler()
    assert saved_state is not None
    resumed_scheduler.load_state_dict(saved_state)
    resumed_items = [
        (item.dataset_name, _snapshot_batch(item.batch))
        for item in resumed_scheduler.iter_step(1)
    ]
    if len(resumed_items) != len(post_resume_reference):
        raise AssertionError(
            "Resumed scheduler micro-batch count mismatch: expected "
            f"{len(post_resume_reference)}, got {len(resumed_items)}."
        )
    for idx, ((exp_name, exp_batch), (got_name, got_batch)) in enumerate(
        zip(post_resume_reference, resumed_items)
    ):
        if exp_name != got_name:
            raise AssertionError(
                f"Resumed dataset mismatch at micro-batch {idx}: expected "
                f"'{exp_name}', got '{got_name}'."
            )
        _assert_batch_equal(exp_batch, got_batch, path=f"micro_batch[{idx}]")

    return {"steps": recorded_steps, "resume_verified": True}
