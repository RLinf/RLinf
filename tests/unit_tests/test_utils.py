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

"""Shared helpers: metrics, padding, rollout redistribution, and checkpointing."""

from __future__ import annotations

import copy
import importlib.util
import inspect
import logging
import math
import os
import signal
import subprocess
import sys
import textwrap
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from rlinf.algorithms.registry import calculate_adv_and_returns, policy_loss
from rlinf.algorithms.utils import (
    apply_importance_sampling_correction,
    compute_entropy_loss,
    safe_normalize,
)
from rlinf.config import SupportedModel, validate_cfg
from rlinf.data.schema.reasoning_results import DynamicRolloutResult
from rlinf.models import validate_model_kl_cfg
from rlinf.models.embodiment.openpi.kl import (
    KL_CLIP_TRANSITION_MEAN,
    KL_CLIP_TRANSITION_STD,
    OpenPIKLController,
    OpenPIUpdateKLProbe,
    compute_kl_clip_scale,
    gaussian_transition_kl,
)
from rlinf.runners.reasoning_runner import ReasoningRunner
from rlinf.utils.distributed import balance_rollout_groups
from rlinf.utils.metric_utils import (
    VersionedTrajectoryRecord,
    aggregate_agent_metrics,
    compute_evaluate_metrics,
    compute_rollout_metrics,
    compute_staleness_metrics,
)
from rlinf.utils.runner_utils import (
    CheckpointManager,
    checkpoint_resume_step,
    is_temporary_checkpoint,
)
from rlinf.utils.torch_functionals import batch_pad_to_fixed_len
from rlinf.utils.utils import masked_mean
from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor


def _run_spawn_target(rank: int, fn, args) -> None:
    """Invoke a spawned worker target and guard against NPU/Ray exit deadlocks."""
    fn(rank, *args)
    if "torch_npu" in sys.modules and "ray._raylet" in sys.modules:
        ray_mod = sys.modules.get("ray")
        if (
            ray_mod is not None
            and hasattr(ray_mod, "is_initialized")
            and ray_mod.is_initialized()
        ):
            ray_mod.shutdown(_exiting_interpreter=True)
        logging.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def _spawn_with_timeout(
    fn, *, args=(), nprocs: int = 1, timeout_s: float = 120.0
) -> None:
    """Run ``torch.multiprocessing.spawn`` with a bounded wall-clock deadline."""
    ctx = torch.multiprocessing.spawn(
        _run_spawn_target, args=(fn, args), nprocs=nprocs, join=False
    )
    deadline = time.monotonic() + timeout_s
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            alive = [
                (i, p.pid, p.exitcode)
                for i, p in enumerate(ctx.processes)
                if p.is_alive()
            ]
            for p in ctx.processes:
                if p.is_alive():
                    p.terminate()
            for p in ctx.processes:
                p.join(timeout=5)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=5)
            raise TimeoutError(
                f"Spawned worker {fn.__name__} timed out after {timeout_s:.0f}s "
                f"(still alive: {alive})."
            )
        if ctx.join(timeout=min(remaining, 1.0)):
            return


@pytest.mark.parametrize("left_pad", [False, True])
@pytest.mark.parametrize(
    "dtype", [torch.bool, torch.int64, torch.float32, torch.float64]
)
def test_batch_padding_preserves_values_and_dtype(left_pad, dtype):
    rows = [torch.tensor(values, dtype=dtype) for values in ([], [1], [2, 3, 4])]
    padded = batch_pad_to_fixed_len(rows, 3, -1, left_pad=left_pad)
    expected = torch.tensor(
        [[-1, -1, -1], [-1, -1, 1] if left_pad else [1, -1, -1], [2, 3, 4]],
        dtype=dtype,
    )
    torch.testing.assert_close(padded, expected)
    assert [len(row) for row in rows] == [0, 1, 3]


@pytest.mark.parametrize("left_pad", [False, True])
@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_batch_padding_preserves_input_device(device, left_pad):
    rows = [torch.ones(n, device=device) for n in (1, 3)]
    padded = batch_pad_to_fixed_len(rows, 5, 0, left_pad=left_pad)
    assert padded.device == rows[0].device
    assert padded.dtype == rows[0].dtype and padded.shape == (2, 5)


@pytest.mark.parametrize("left_pad", [False, True])
def test_batch_padding_preserves_gradients(left_pad):
    rows = [
        torch.arange(1, n + 1, dtype=torch.float32).requires_grad_() for n in (1, 3, 5)
    ]
    padded = batch_pad_to_fixed_len(rows, 8, 0, left_pad=left_pad)
    padded.square().sum().backward()
    for row in rows:
        torch.testing.assert_close(row.grad, 2 * row.detach())


@pytest.mark.parametrize("left_pad", [False, True])
def test_batch_padding_does_not_truncate_overlength_rows(left_pad):
    with pytest.raises(RuntimeError, match="negative"):
        batch_pad_to_fixed_len([torch.arange(5)], 4, 0, left_pad=left_pad)


@pytest.mark.parametrize("valid_tokens", [0, 5])
@pytest.mark.parametrize("aggregation", ["seq-mean-token-mean", "seq-mean-token-sum"])
def test_sequence_loss_aggregation_handles_empty_rows(valid_tokens, aggregation):
    from rlinf.utils.utils import get_loss_agg_func

    values = torch.ones(2, 8, requires_grad=True)
    mask = torch.zeros(2, 8, dtype=torch.bool)
    mask[1, :valid_tokens] = True
    loss = get_loss_agg_func(aggregation)(values, mask)
    expected_loss = 1.0 if aggregation == "seq-mean-token-mean" else valid_tokens
    assert loss.item() == (expected_loss if valid_tokens else 0.0)
    loss.backward()
    expected = torch.zeros_like(values)
    if valid_tokens:
        expected[1, :valid_tokens] = expected_loss / valid_tokens
    torch.testing.assert_close(values.grad, expected)


@pytest.mark.parametrize("aggregation", ["seq-mean-token-mean", "seq-mean-token-sum"])
@pytest.mark.parametrize(
    "row_order",
    [
        pytest.param((0, 1, 2), id="no-padding"),
        pytest.param((None, 0, 1, 2), id="leading-padding"),
        pytest.param((0, 1, 2, None), id="trailing-padding"),
        pytest.param((None, None, 0, 1, 2), id="two-leading-padding-rows"),
        pytest.param((0, None, 1, None, 2), id="interleaved-padding"),
    ],
)
def test_sequence_loss_and_gradients_ignore_padding_rows(aggregation, row_order):
    from rlinf.utils.utils import get_loss_agg_func

    real_values = torch.arange(1, 13, dtype=torch.float32).reshape(3, 4)
    real_values.requires_grad_()
    real_mask = torch.arange(4).unsqueeze(0) < torch.tensor([1, 2, 3]).unsqueeze(1)
    values = torch.full((len(row_order), 4), 99.0)
    mask = torch.zeros_like(values, dtype=torch.bool)
    for index, source in enumerate(row_order):
        if source is not None:
            values[index] = real_values[source].detach()
            mask[index] = real_mask[source]
    values.requires_grad_()

    expected_rows = []
    for row, row_mask in zip(real_values, real_mask, strict=True):
        tokens = row[row_mask]
        expected_rows.append(
            tokens.mean() if aggregation == "seq-mean-token-mean" else tokens.sum()
        )
    expected = torch.stack(expected_rows).mean()
    actual = get_loss_agg_func(aggregation)(values, mask)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    expected.backward()
    for index, source in enumerate(row_order):
        expected_grad = torch.zeros(4) if source is None else real_values.grad[source]
        torch.testing.assert_close(values.grad[index], expected_grad)


@pytest.mark.parametrize("diagnostics", [False, True])
@pytest.mark.parametrize("importance_sampling", [False, True])
@pytest.mark.parametrize("broadcast_mask", [False, True])
def test_ppo_empty_batch_preserves_metric_contract(
    diagnostics, importance_sampling, broadcast_mask
):
    logprobs = -torch.ones(2, 4)
    common = {
        "task_type": "reasoning",
        "loss_type": "actor",
        "logprobs": logprobs,
        "old_logprobs": logprobs - 0.1,
        "advantages": torch.ones_like(logprobs),
        "clip_ratio_low": 0.2,
        "clip_ratio_high": 0.2,
        "log_logprob_diagnostics": diagnostics,
        "rollout_logprobs": logprobs - 0.2 if importance_sampling else None,
        "importance_sampling_clip": 2.0 if importance_sampling else None,
    }
    mask = torch.zeros(2, 1 if broadcast_mask else 4, dtype=torch.bool)
    empty_loss, empty_metrics = policy_loss(
        **common, loss_mask=mask, fast_path_zero_loss_mask=True
    )
    expected_loss, expected_metrics = policy_loss(
        **common, loss_mask=mask, fast_path_zero_loss_mask=False
    )
    _, nonempty_metrics = policy_loss(
        **common, loss_mask=torch.ones_like(mask), fast_path_zero_loss_mask=True
    )
    torch.testing.assert_close(empty_loss, expected_loss)
    assert list(empty_metrics) == list(expected_metrics) == list(nonempty_metrics)
    for key, value in empty_metrics.items():
        torch.testing.assert_close(value, expected_metrics[key])


def _ppo_empty_rank_process(rank, counts, aggregation, init_file):
    from torch.nn.parallel import DistributedDataParallel

    from rlinf.utils.utils import get_loss_agg_func

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        torch.manual_seed(42)
        model = DistributedDataParallel(torch.nn.Linear(2, 1, bias=False))
        reference = copy.deepcopy(model.module)
        inputs = [torch.arange(24).reshape(3, 4, 2).float() / 24 + i for i in range(2)]
        masks = [torch.zeros(3, 4, dtype=torch.bool) for _ in counts]
        for mask, count in zip(masks, counts, strict=True):
            if count:
                mask[-count:, 1:] = True
                mask[-1, -1] = False

        logprobs = model(inputs[rank]).squeeze(-1)
        loss, metrics = policy_loss(
            task_type="reasoning",
            loss_type="actor",
            logprobs=logprobs,
            old_logprobs=logprobs.detach(),
            advantages=torch.ones_like(logprobs),
            loss_mask=masks[rank],
            loss_agg_func=get_loss_agg_func(aggregation),
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
            fast_path_zero_loss_mask=True,
        )
        keys = [None, None]
        dist.all_gather_object(keys, list(metrics))
        assert keys[0] == keys[1]
        for key, value in metrics.items():
            value = value.detach().clone()
            dist.all_reduce(value)
            metrics[key] = value / 2
            assert torch.isfinite(value)
        loss.backward()

        expected = reference.weight.sum() * 0.0
        for values, mask in zip(inputs, masks, strict=True):
            if not mask.any():
                continue
            probabilities = reference(values).squeeze(-1)
            token_losses = -(probabilities - probabilities.detach()).exp()
            if aggregation == "token-mean":
                source_loss = token_losses[mask].mean()
            else:
                rows = [
                    row[row_mask]
                    for row, row_mask in zip(token_losses, mask, strict=True)
                    if row_mask.any()
                ]
                source_loss = torch.stack(
                    [
                        row.mean()
                        if aggregation == "seq-mean-token-mean"
                        else row.sum()
                        for row in rows
                    ]
                ).mean()
            expected = expected + source_loss / 2
        expected.backward()
        torch.testing.assert_close(model.module.weight.grad, reference.weight.grad)
        torch.testing.assert_close(metrics["actor/policy_loss"], expected.detach())
        assert bool(model.module.weight.grad.any()) == bool(sum(counts))
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "aggregation", ["token-mean", "seq-mean-token-mean", "seq-mean-token-sum"]
)
@pytest.mark.parametrize("counts", [(0, 2), (1, 2), (0, 0)])
def test_ppo_empty_rank_preserves_distributed_gradients_and_metrics(
    tmp_path, counts, aggregation
):
    _spawn_with_timeout(
        _ppo_empty_rank_process,
        args=(counts, aggregation, str(tmp_path / "rendezvous")),
        nprocs=2,
    )


@pytest.mark.parametrize("scalar", [None, True, 1, 1.0])
def test_graph_signatures_distinguish_static_metadata_types(scalar):
    from rlinf.utils.cuda_graph import graph_signature

    inputs = {"pixels": torch.zeros(2, 3), "mode": scalar}
    assert graph_signature(inputs) != graph_signature({**inputs, "mode": str(scalar)})
    assert graph_signature(inputs) == graph_signature(
        dict(reversed(list(inputs.items())))
    )
    assert graph_signature({1: torch.zeros(2)}) is None
    assert graph_signature([torch.zeros(2)]) != graph_signature((torch.zeros(2),))


def test_graph_buffer_updates_preserve_structure_and_validate_static_inputs():
    from rlinf.utils.cuda_graph import clone_tensor_tree, copy_tensor_tree

    source = {"x": [torch.ones(2, 3), {"mode": "train"}], "unused": None}
    buffers = clone_tensor_tree(source)
    source["x"][0].mul_(2)
    copy_tensor_tree(buffers, source)
    torch.testing.assert_close(buffers["x"][0], source["x"][0])
    source["x"][0].zero_()
    assert torch.count_nonzero(buffers["x"][0]) == 6
    with pytest.raises(ValueError, match="shape mismatch"):
        copy_tensor_tree(buffers, {"x": [torch.ones(3), {"mode": "train"}]})
    with pytest.raises(ValueError, match="dtype mismatch"):
        copy_tensor_tree(
            buffers, {"x": [torch.ones(2, 3, dtype=torch.float64), {"mode": "train"}]}
        )
    with pytest.raises(ValueError, match="static metadata changed"):
        copy_tensor_tree(buffers, {"x": [torch.ones(2, 3), {"mode": "eval"}]})


def test_graph_manager_rejects_unsupported_devices_before_initialization():
    from rlinf.utils.cuda_graph import CUDAGraphManager

    with pytest.raises(ValueError, match="requires CUDA or NPU"):
        CUDAGraphManager(device=torch.device("cpu"))


def test_graph_manager_destroy_named_graph_keeps_shared_pool_until_empty():
    from rlinf.utils.cuda_graph import CUDAGraphManager

    pool = object()
    manager = object.__new__(CUDAGraphManager)
    manager.backend = SimpleNamespace(
        synchronize=lambda: None,
        empty_cache=lambda: None,
    )
    manager.graphs = {"g1": object(), "g2": object()}
    manager.graph_pool = pool

    manager.destroy("g1")
    assert "g1" not in manager.graphs
    assert "g2" in manager.graphs
    assert manager.graph_pool is pool

    manager.destroy("g2")
    assert not manager.graphs
    assert manager.graph_pool is None


def test_graph_manager_restores_generators_after_failed_capture():
    from rlinf.utils.cuda_graph import CUDAGraphManager, GraphCaptureSpec

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for intragraph generator state capture")
    device = torch.device("cuda", torch.cuda.current_device())
    manager = CUDAGraphManager(device=device, create_graph_pool=False)
    x = torch.ones(4, device=device)
    torch.cuda.manual_seed(1234)
    _ = torch.randn(4, device=device)
    expected = torch.randn(4, device=device)

    torch.cuda.manual_seed(1234)
    calls = 0

    def fail_on_capture(inputs):
        nonlocal calls
        calls += 1
        noise = torch.randn_like(inputs["x"])
        if calls > 1:
            # Boolean mask indexing invalidates CUDA stream capture after the
            # RNG kernel has already incremented offset_intragraph_.
            _ = noise[noise > -10]
        return {"y": noise}

    spec = GraphCaptureSpec(
        name="failing_capture",
        func=fail_on_capture,
        inputs={"x": x},
        warmup_iters=1,
        register_default_cuda_generator=True,
    )
    with pytest.raises(RuntimeError):
        manager.capture(spec, use_shared_pool=False)

    actual = torch.randn(4, device=device)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_compute_evaluate_metrics_reports_interact_delay_wait_time_stats():
    metrics = compute_evaluate_metrics(
        [
            {
                "success": torch.tensor([1.0, 0.0]),
                "interact_delay": torch.tensor([0.10, 0.30]),
            },
            {
                "success": torch.tensor([0.0, 1.0]),
                "interact_delay": torch.tensor([0.20, 0.40]),
            },
        ]
    )

    assert math.isclose(float(metrics["success"]), 0.5)
    assert float(metrics["average_delay"]) == pytest.approx(0.25)
    assert float(metrics["median_delay"]) == pytest.approx(0.25)
    assert float(metrics["max_delay"]) == pytest.approx(0.40)
    assert float(metrics["min_delay"]) == pytest.approx(0.10)
    assert metrics["num_trajectories"] == 4


def test_compute_evaluate_metrics_ignores_delay_samples_for_trajectory_count():
    metrics = compute_evaluate_metrics(
        [{"interact_delay": torch.tensor([0.05, 0.15, 0.25])}]
    )

    assert float(metrics["average_delay"]) == pytest.approx(0.15)
    assert metrics["num_trajectories"] == 0


def test_compute_evaluate_metrics_reports_prefixed_interact_delay_stats():
    metrics = compute_evaluate_metrics(
        [
            {
                "env/success": torch.tensor([1.0]),
                "env/interact_delay": torch.tensor([0.12, 0.24]),
            }
        ]
    )

    assert float(metrics["env/average_delay"]) == pytest.approx(0.18)
    assert float(metrics["env/median_delay"]) == pytest.approx(0.18)
    assert float(metrics["env/max_delay"]) == pytest.approx(0.24)
    assert float(metrics["env/min_delay"]) == pytest.approx(0.12)


@pytest.fixture
def single_rank_reduction(monkeypatch):
    from rlinf.scheduler.worker.worker import Worker

    monkeypatch.setattr(
        Worker, "torch_platform", SimpleNamespace(current_device=lambda: "cpu")
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)


def test_compute_rollout_metrics_reports_loss_mask_fraction(single_rank_reduction):
    metrics = compute_rollout_metrics(
        {
            "loss_mask": torch.tensor([[[True], [False]], [[True], [True]]]),
            "rewards": torch.tensor([[[1.0], [8.0]], [[2.0], [3.0]]]),
        }
    )

    assert metrics["loss_mask_fraction"] == pytest.approx(0.75)
    assert metrics["rewards"] == pytest.approx(2.0)


def test_compute_rollout_metrics_omits_loss_mask_fraction_without_mask(
    single_rank_reduction,
):
    metrics = compute_rollout_metrics({"rewards": torch.tensor([[[1.0], [3.0]]])})

    assert "loss_mask_fraction" not in metrics
    assert metrics["rewards"] == pytest.approx(2.0)


# The embodied actor's entropy bonus aggregation. The shapes below are the ones
# the shipped models actually emit: openpi, lingbotvla,
# dexbotic_pi, dexbotic_dm0 and flow_policy all reduce entropy to [bsz, 1],
# cnn_policy returns [bsz, action_dim], openvla_oft returns [bsz, seq_len], and
# the StarVLA action heads return [bsz, num_action_chunks, action_dim].
# loss_mask is [bsz, 1] under reward_type: chunk_level and
# [bsz, num_action_chunks] otherwise.


def _entropy(*shape, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(*shape, generator=generator) + 0.5


@pytest.mark.parametrize("batch_size", [4, 16, 64, 500])
def test_chunk_level_entropy_does_not_scale_with_batch_size(batch_size):
    """The bug signature: entropy_loss came out multiplied by the micro-batch size."""
    entropy = _entropy(batch_size, 1)
    loss_mask = torch.ones(batch_size, 1, dtype=torch.bool)

    got = compute_entropy_loss(entropy, "chunk_level", loss_mask)

    assert float(got) == pytest.approx(float(entropy.mean()), rel=1e-6)


def test_chunk_level_entropy_averages_only_the_valid_rows():
    entropy = _entropy(16, 1)
    loss_mask = torch.zeros(16, 1, dtype=torch.bool)
    loss_mask[:6] = True

    got = compute_entropy_loss(entropy, "chunk_level", loss_mask)

    assert float(got) == pytest.approx(float(entropy[:6].mean()), rel=1e-6)


def test_chunk_level_sums_a_wide_entropy_before_averaging():
    # cnn_policy shape: one entropy per action dimension.
    entropy = _entropy(12, 4)
    loss_mask = torch.zeros(12, 1, dtype=torch.bool)
    loss_mask[:5] = True

    got = compute_entropy_loss(entropy, "chunk_level", loss_mask)

    assert float(got) == pytest.approx(float(entropy[:5].sum(dim=-1).mean()), rel=1e-6)


def test_token_level_averages_over_every_valid_element():
    # openvla_oft shape: entropy per token, mask per chunk step.
    entropy = _entropy(10, 7)
    loss_mask = torch.zeros(10, 1, dtype=torch.bool)
    loss_mask[:4] = True

    got = compute_entropy_loss(entropy, "token_level", loss_mask)

    assert float(got) == pytest.approx(float(entropy[:4].mean()), rel=1e-6)


def test_action_level_sums_action_dim_then_averages():
    entropy = _entropy(6, 3 * 7)
    loss_mask = torch.zeros(6, 1, dtype=torch.bool)
    loss_mask[:2] = True

    got = compute_entropy_loss(
        entropy, "action_level", loss_mask, action_dim=7, batch_size=6
    )

    per_chunk = entropy.reshape(6, 3, 7).sum(dim=-1)
    assert float(got) == pytest.approx(float(per_chunk[:2].mean()), rel=1e-6)


def test_a_wider_mask_than_entropy_still_weights_by_valid_steps():
    # lingbotvla: entropy is [bsz, 1] while reward_type != chunk_level keeps the
    # mask at [bsz, num_action_chunks]. Each sample is weighted by its valid steps.
    entropy = _entropy(5, 1)
    loss_mask = torch.zeros(5, 4, dtype=torch.bool)
    loss_mask[0, :4] = True
    loss_mask[1, :1] = True

    got = compute_entropy_loss(entropy, "token_level", loss_mask)

    expected = (entropy[0, 0] * 4 + entropy[1, 0] * 1) / 5
    assert float(got) == pytest.approx(float(expected), rel=1e-6)


def test_three_dim_entropy_reduces_to_the_mask_rank():
    # StarVLA action heads return [bsz, num_action_chunks, action_dim]; the
    # chunk_level sum already lands on the mask's rank, so nothing is unsqueezed.
    entropy = _entropy(4, 8, 7)
    loss_mask = torch.zeros(4, 8, dtype=torch.bool)
    loss_mask[:, :3] = True

    got = compute_entropy_loss(entropy, "chunk_level", loss_mask)

    per_chunk = entropy.sum(dim=-1)
    assert float(got) == pytest.approx(float(per_chunk[:, :3].mean()), rel=1e-6)


def test_three_dim_entropy_is_right_when_batch_equals_num_chunks():
    # Same shape family with bsz == num_action_chunks, where a rank mismatch
    # broadcasts successfully instead of raising and would go unnoticed.
    entropy = _entropy(8, 8, 7)
    loss_mask = torch.zeros(8, 8, dtype=torch.bool)
    loss_mask[:3] = True

    got = compute_entropy_loss(entropy, "chunk_level", loss_mask)

    per_chunk = entropy.sum(dim=-1)
    assert float(got) == pytest.approx(float(per_chunk[:3].mean()), rel=1e-6)


def test_no_mask_averages_everything():
    entropy = _entropy(9, 1)

    got = compute_entropy_loss(entropy, "chunk_level", None)

    assert float(got) == pytest.approx(float(entropy.mean()), rel=1e-6)


def test_a_fully_masked_batch_contributes_zero():
    entropy = _entropy(8, 1)
    loss_mask = torch.zeros(8, 1, dtype=torch.bool)

    got = compute_entropy_loss(entropy, "chunk_level", loss_mask)

    assert float(got) == pytest.approx(0.0)


def test_entropy_loss_keeps_the_gradient_path():
    entropy = _entropy(8, 1).requires_grad_(True)
    loss_mask = torch.ones(8, 1, dtype=torch.bool)

    compute_entropy_loss(entropy, "chunk_level", loss_mask).backward()

    # A correct mean spreads 1/8 of the gradient onto each row; the outer-product
    # bug put 1.0 on each instead.
    assert torch.allclose(entropy.grad, torch.full((8, 1), 1 / 8))


def test_entropy_loss_rejects_a_model_that_computes_no_entropy():
    # gr00t, abot_m0 and evo1 return entropy=None; pairing one with a non-zero
    # entropy_bonus is a config error, not a zero bonus.
    with pytest.raises(ValueError, match="algorithm.entropy_bonus"):
        compute_entropy_loss(None, "chunk_level", torch.ones(4, 1, dtype=torch.bool))


# ReinForce++ advantages on the reasoning path: rewards are one scalar per
# response and response_mask is [bsz, seq_len], right-padded.


def _reinpp_advantages(rewards, use_reinpp_baseline):
    response_mask = torch.tensor(
        [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0], [1, 1, 1, 1, 0]]
    )
    advantages, _ = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="reinpp",
        rewards=rewards,
        loss_mask=response_mask,
        group_size=2,
        use_reinpp_baseline=use_reinpp_baseline,
    )
    return advantages


def test_reinpp_baseline_subtracts_the_group_mean_reward():
    rewards = torch.tensor([1.0, 0.0, 1.0, 1.0])

    with_baseline = _reinpp_advantages(rewards, use_reinpp_baseline=True)
    centered = torch.tensor([0.5, -0.5, 0.0, 0.0])
    expected = _reinpp_advantages(centered, use_reinpp_baseline=False)

    assert torch.allclose(with_baseline, expected)


def test_reinpp_baseline_leaves_the_caller_rewards_unchanged():
    # The workers pass batch["rewards"] straight through and log it afterwards.
    rewards = torch.tensor([1.0, 0.0, 1.0, 1.0])

    _reinpp_advantages(rewards, use_reinpp_baseline=True)

    assert rewards.tolist() == [1.0, 0.0, 1.0, 1.0]


# Importance-sampling correction: the actor rescores rollout actions, and
# each advantage is scaled by the clipped actor/rollout probability ratio.


class _ReplayModel:
    def __init__(self, offset: float = 0.25) -> None:
        self.batch_sizes = []
        self.kwargs = []
        self.offset = offset

    def __call__(self, *, forward_inputs, **kwargs):
        expected = forward_inputs["expected_logprobs"]
        self.batch_sizes.append(expected.shape[0])
        self.kwargs.append(kwargs)
        return {"logprobs": expected + self.offset}


def test_importance_sampling_correction_scales_advantages_by_clipped_weight():
    advantages = torch.tensor([1.0, 2.0], dtype=torch.float32)
    rollout_logprobs = torch.zeros(2, dtype=torch.float32)
    recomputed_logprobs = torch.tensor(
        [math.log(2.0), math.log(4.0)], dtype=torch.float32
    )

    corrected, weights, log_ratios = apply_importance_sampling_correction(
        advantages,
        recomputed_logprobs,
        rollout_logprobs,
        clip=3.0,
    )

    torch.testing.assert_close(corrected, torch.tensor([2.0, 6.0]))
    torch.testing.assert_close(weights, torch.tensor([2.0, 4.0]))
    torch.testing.assert_close(log_ratios, recomputed_logprobs)


@pytest.mark.parametrize("importance_sampling_fix", [False, True])
def test_embodied_actor_recompute_preserves_behavior_logprobs_when_enabled(
    monkeypatch, importance_sampling_fix
):
    monkeypatch.setattr(
        "rlinf.workers.actor.embodied_fsdp_actor_worker.clear_memory", lambda: None
    )
    worker = object.__new__(EmbodiedFSDPActor)
    worker.cfg = OmegaConf.create(
        {
            "actor": {
                "micro_batch_size": 3,
                "model": {"model_type": "openpi"},
            },
            "algorithm": {"importance_sampling_fix": importance_sampling_fix},
            "rollout": {},
        }
    )
    worker.device = torch.device("cpu")
    worker.amp_context = nullcontext()
    worker.is_weight_offloaded = False
    worker.model = _ReplayModel()
    expected = torch.arange(24, dtype=torch.float32).reshape(6, 2, 2)
    behavior = torch.zeros_like(expected)
    batch = {
        "prev_logprobs": behavior,
        "forward_inputs": {"expected_logprobs": expected},
    }

    metrics = inspect.unwrap(EmbodiedFSDPActor.recompute_prev_logprobs)(worker, batch)

    assert worker.model.batch_sizes == [3, 3]
    assert all("temperature" not in kwargs for kwargs in worker.model.kwargs)
    assert all("top_k" not in kwargs for kwargs in worker.model.kwargs)
    if importance_sampling_fix:
        assert batch["rollout_logprobs"] is behavior
    else:
        assert "rollout_logprobs" not in batch
    assert torch.equal(batch["prev_logprobs"], expected + 0.25)
    assert metrics["actor/rollout_train_logprob_gap"] == pytest.approx(11.75)
    assert metrics["actor/rollout_train_joint_logprob_gap_max"] == pytest.approx(87.0)


def test_lingbot_recompute_restores_action_layout_before_masking(monkeypatch):
    monkeypatch.setattr(
        "rlinf.workers.actor.embodied_fsdp_actor_worker.clear_memory", lambda: None
    )
    worker = object.__new__(EmbodiedFSDPActor)
    worker.cfg = OmegaConf.create(
        {
            "actor": {
                "micro_batch_size": 3,
                "model": {"model_type": "lingbotvlav2", "action_dim": 2},
            },
            "algorithm": {"max_recompute_logprob_gap": 1.0e-3},
            "rollout": {},
        }
    )
    worker.device = torch.device("cpu")
    worker.amp_context = nullcontext()
    worker.is_weight_offloaded = False
    worker.model = _ReplayModel(offset=0.0)

    recomputed = torch.zeros(6, 4, dtype=torch.float32)
    per_action_gap = torch.linspace(5.0e-5, 2.0e-4, 6).unsqueeze(-1)
    rollout = recomputed - per_action_gap
    batch = {
        "prev_logprobs": rollout,
        "forward_inputs": {"expected_logprobs": recomputed},
        "loss_mask": torch.ones(6, 1, dtype=torch.bool),
    }

    metrics = inspect.unwrap(EmbodiedFSDPActor.recompute_prev_logprobs)(worker, batch)

    assert metrics["actor/rollout_train_joint_logprob_gap_max"] == pytest.approx(8.0e-4)


def test_recompute_prev_logprobs_excludes_unexecuted_actions_from_gap(monkeypatch):
    monkeypatch.setattr(
        "rlinf.workers.actor.embodied_fsdp_actor_worker.clear_memory", lambda: None
    )
    worker = object.__new__(EmbodiedFSDPActor)
    worker.cfg = OmegaConf.create(
        {
            "actor": {
                "micro_batch_size": 2,
                "model": {"model_type": "psi0", "action_dim": 2},
            },
            "algorithm": {
                "logprob_type": "chunk_level",
                "max_recompute_logprob_gap": 0.5,
            },
            "rollout": {},
        }
    )
    worker.device = torch.device("cpu")
    worker.amp_context = nullcontext()
    worker.is_weight_offloaded = False
    worker.model = _ReplayModel(offset=0.0)

    recomputed = torch.zeros(2, 4, 2, dtype=torch.float32)
    rollout = torch.zeros(2, 4, 2, dtype=torch.float32)
    # Executed slots have a tiny 0.05 gap per element; unexecuted slots [0, 2:] have a
    # huge 100.0 gap that must be masked out by valid_action_mask.
    rollout[:, :2, :] = -0.05
    rollout[0, 2:, :] = -100.0
    rollout[1, 2:, :] = -0.05
    valid_action_mask = torch.tensor(
        [[True, True, False, False], [True, True, True, True]], dtype=torch.bool
    )
    batch = {
        "prev_logprobs": rollout,
        "forward_inputs": {"expected_logprobs": recomputed},
        "loss_mask": torch.ones(2, 1, dtype=torch.bool),
        "valid_action_mask": valid_action_mask,
    }

    metrics = inspect.unwrap(EmbodiedFSDPActor.recompute_prev_logprobs)(worker, batch)

    # Row 0 has 4 valid elements (0.20 joint gap); row 1 has 8 valid elements (0.40).
    assert metrics["actor/rollout_train_logprob_gap"] == pytest.approx(0.05)
    assert metrics["actor/rollout_train_joint_logprob_gap_max"] == pytest.approx(0.40)


@pytest.mark.parametrize(
    (
        "logprob_type",
        "expected_loss",
        "mean_weight",
        "max_weight",
        "clip_fraction",
        "log_gap",
    ),
    [
        ("token_level", -2.5, 2.5, 3.0, 0.0, math.log(6.0) / 2),
        ("action_level", -4.5, 6.5, 9.0, 0.5, math.log(6.0)),
        ("chunk_level", -5.0, 36.0, 36.0, 1.0, math.log(36.0)),
    ],
)
def test_embodied_importance_sampling_uses_loss_logprob_granularity(
    logprob_type, expected_loss, mean_weight, max_weight, clip_fraction, log_gap
):
    rollout_logprobs = torch.zeros(2, 2, 2, dtype=torch.float32)
    recomputed_logprobs = torch.tensor(
        [[[math.log(2.0)] * 2, [math.log(3.0)] * 2]] * 2,
        dtype=torch.float32,
    )

    loss, metrics = policy_loss(
        task_type="embodied",
        loss_type="actor",
        logprob_type=logprob_type,
        reward_type="chunk_level",
        single_action_dim=2,
        logprobs=recomputed_logprobs.clone(),
        old_logprobs=recomputed_logprobs,
        rollout_logprobs=rollout_logprobs,
        advantages=torch.ones(2, dtype=torch.float32),
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        importance_sampling_clip=5.0,
    )

    assert loss.item() == pytest.approx(expected_loss)
    assert metrics["actor/ratio"] == pytest.approx(1.0)
    assert metrics["actor/importance_sampling_weight"] == pytest.approx(mean_weight)
    assert metrics["actor/importance_sampling_weight_max"] == pytest.approx(max_weight)
    assert metrics["actor/importance_sampling_clip_fraction"] == pytest.approx(
        clip_fraction
    )
    assert metrics["actor/recomputed_logprob_abs_diff"] == pytest.approx(log_gap)


def test_embodied_importance_sampling_metrics_broadcast_loss_mask():
    rollout_logprobs = torch.zeros(1, 2, 2, dtype=torch.float32)
    recomputed_logprobs = torch.tensor(
        [[[math.log(2.0), math.log(4.0)], [math.log(128.0), math.log(256.0)]]],
        dtype=torch.float32,
    )

    _, metrics = policy_loss(
        task_type="embodied",
        loss_type="actor",
        logprob_type="token_level",
        reward_type="action_level",
        single_action_dim=2,
        logprobs=recomputed_logprobs.clone(),
        old_logprobs=recomputed_logprobs,
        rollout_logprobs=rollout_logprobs,
        advantages=torch.ones(1, 2, dtype=torch.float32),
        loss_mask=torch.tensor([[True, False]]),
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        importance_sampling_clip=3.0,
    )

    assert metrics["actor/importance_sampling_weight"] == pytest.approx(3.0)
    assert metrics["actor/importance_sampling_weight_max"] == pytest.approx(4.0)
    assert metrics["actor/importance_sampling_clip_fraction"] == pytest.approx(0.5)
    assert metrics["actor/recomputed_logprob_abs_diff"] == pytest.approx(
        math.log(8.0) / 2
    )


def test_embodied_loss_is_unchanged_without_importance_sampling():
    logprobs = torch.tensor([[[0.2, -0.1]]], dtype=torch.float32)
    old_logprobs = torch.tensor([[[0.1, -0.2]]], dtype=torch.float32)

    loss, metrics = policy_loss(
        task_type="embodied",
        loss_type="actor",
        logprob_type="token_level",
        reward_type="chunk_level",
        single_action_dim=2,
        logprobs=logprobs,
        old_logprobs=old_logprobs,
        advantages=torch.ones(1, 1, dtype=torch.float32),
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
    )

    expected_ratio = torch.exp(logprobs - old_logprobs)
    assert loss.item() == pytest.approx(-expected_ratio.mean().item())
    assert metrics["actor/ratio"] == pytest.approx(expected_ratio.mean().item())
    assert "actor/importance_sampling_weight" not in metrics


def _kl_ctrl_cfg(**overrides):
    cfg = OmegaConf.create(
        {
            "runner": {
                "task_type": "embodied",
                "use_training_pipeline": False,
                "only_eval": False,
                "per_worker_log": False,
                "logger": {"log_path": "/tmp", "experiment_name": "test"},
            },
            "cluster": {"num_nodes": 1},
            "actor": {
                "training_backend": "fsdp",
                "model": {
                    "model_type": "openpi",
                    "num_steps": 5,
                    "openpi": {
                        "task": "rl",
                        "noise_method": "flow_sde",
                        "noise_level": 0.5,
                        "joint_logprob": False,
                        "is_nft": False,
                        "num_steps": 5,
                        "train_expert_only": True,
                    },
                },
            },
            "rollout": {"rollout_backend": "huggingface", "model": {}},
            "algorithm": {
                "kl_clip_target": 0.05,
                "loss_type": "actor_critic",
                "logprob_type": "chunk_level",
                "reward_type": "chunk_level",
                "recompute_logprobs": False,
                "update_epoch": 2,
            },
        }
    )
    for key, value in overrides.items():
        OmegaConf.update(cfg, key, value, merge=False, force_add=True)
    return cfg


def test_validate_openpi_kl_cfg_accepts_valid_and_derives_flag():
    # Default actor_critic + omitted rollout_backend + case-insensitive task + kl_stop.
    cfg = _kl_ctrl_cfg(
        **{
            "algorithm.loss_type": "actor",
            "actor.model.openpi.task": "RL",
            "algorithm.kl_stop": {
                "enabled": True,
                "target_kl": 0.05,
                "cache_prefix": True,
            },
        }
    )
    del cfg.rollout["rollout_backend"]
    validate_model_kl_cfg(cfg, SupportedModel.OPENPI, only_eval=False)
    assert cfg.actor.model.openpi._collect_kl_stats is True

    # Struct configs with new rollout.model.openpi keys keep struct=True and reject bad overrides.
    struct_cfg = _kl_ctrl_cfg()
    del struct_cfg.actor.model.openpi["joint_logprob"]
    del struct_cfg.actor.model.openpi["is_nft"]
    OmegaConf.update(struct_cfg, "rollout.model", {"openpi": {"ignore_last": True}})
    OmegaConf.set_struct(struct_cfg, True)
    OmegaConf.set_struct(struct_cfg.actor.model.openpi, True)
    validate_model_kl_cfg(struct_cfg, SupportedModel.OPENPI, only_eval=False)
    assert OmegaConf.is_struct(struct_cfg) is True
    assert OmegaConf.is_struct(struct_cfg.actor.model.openpi) is True
    assert struct_cfg.actor.model.openpi._collect_kl_stats is True

    bad_struct_cfg = _kl_ctrl_cfg()
    del bad_struct_cfg.actor.model.openpi["joint_logprob"]
    OmegaConf.update(
        bad_struct_cfg, "rollout.model", {"openpi": {"joint_logprob": True}}
    )
    OmegaConf.set_struct(bad_struct_cfg, True)
    OmegaConf.set_struct(bad_struct_cfg.actor.model.openpi, True)
    with pytest.raises(ValueError, match="rollout.model.openpi.joint_logprob=False"):
        validate_model_kl_cfg(bad_struct_cfg, SupportedModel.OPENPI, only_eval=False)

    # Disabled kl_stop is allowed on non-OpenPI models; only_eval skips checks entirely.
    non_openpi_disabled = _kl_ctrl_cfg(
        **{"algorithm.kl_clip_target": None, "algorithm.kl_stop": {"enabled": False}}
    )
    validate_model_kl_cfg(non_openpi_disabled, SupportedModel.OPENVLA, only_eval=False)
    eval_cfg = _kl_ctrl_cfg(
        **{"algorithm.kl_clip_target": 0.0, "algorithm.kl_stop": True}
    )
    validate_model_kl_cfg(eval_cfg, SupportedModel.OPENPI, only_eval=True)


def test_validate_openpi_kl_cfg_rejects_invalid():
    stop = {"enabled": True, "target_kl": 0.05}
    cases = [
        (
            {"algorithm.kl_clip_target": True},
            "finite positive algorithm.kl_clip_target",
        ),
        (
            {"algorithm.kl_clip_target": float("nan")},
            "finite positive algorithm.kl_clip_target",
        ),
        ({"algorithm.kl_stop": True}, "Expected mapping for algorithm.kl_stop"),
        ({"algorithm.kl_stop": {**stop, "extra": 1}}, "Unexpected keys"),
        (
            {"algorithm.kl_stop": {"enabled": "yes"}},
            "boolean algorithm.kl_stop.enabled",
        ),
        (
            {"algorithm.kl_stop": {**stop, "cache_prefix": 1}},
            "boolean algorithm.kl_stop.cache_prefix",
        ),
        (
            {"algorithm.kl_stop": {**stop, "target_kl": 0.0}},
            "finite positive algorithm.kl_stop.target_kl",
        ),
        (
            {
                "algorithm.kl_stop": {**stop, "cache_prefix": True},
                "actor.model.openpi.train_expert_only": False,
            },
            "cache_prefix requires",
        ),
        ({"algorithm.kl_stop": stop, "algorithm.update_epoch": 0}, "update_epoch >= 1"),
        ({"runner.use_training_pipeline": True}, "use_training_pipeline"),
        ({"actor.training_backend": "megatron"}, "training_backend"),
        ({"algorithm.loss_type": "embodied_refl"}, "loss_type"),
        ({"algorithm.logprob_type": "token_level"}, "logprob_type"),
        ({"algorithm.reward_type": "action_level"}, "reward_type"),
        ({"algorithm.envs": "bad"}, "Expected mapping for algorithm.envs"),
        (
            {"algorithm.envs": {"libero": "bad"}},
            "Expected mapping for algorithm.envs.libero",
        ),
        (
            {"algorithm.envs": {"libero": {"reward_type": "action_level"}}},
            "reward_type",
        ),
        ({"rollout.rollout_backend": "sglang"}, "rollout_backend"),
        ({"algorithm.recompute_logprobs": True}, "recompute_logprobs"),
        ({"actor.model.openpi": True}, "Expected mapping for actor.model.openpi"),
        (
            {"rollout.model": {"openpi": "bad"}},
            "Expected mapping for rollout.model.openpi",
        ),
        ({"actor.model.openpi.task": "eval"}, "actor.model.openpi.task='rl'"),
        (
            {"rollout.model": {"openpi": {"task": "eval"}}},
            "rollout.model.openpi.task='rl'",
        ),
        ({"actor.model.openpi.noise_method": "flow_ode"}, "noise_method"),
        ({"actor.model.openpi.noise_level": 0.0}, "noise_level"),
        ({"actor.model.openpi.joint_logprob": True}, "joint_logprob"),
        ({"actor.model.openpi.is_nft": True}, "is_nft"),
        ({"actor.model.openpi.num_steps": 0}, "num_steps"),
        ({"actor.model.openpi.num_steps": True}, "integer actor num_steps"),
        (
            {"rollout.model": {"openpi": {"noise_level": 0.2}}},
            "matching actor and rollout openpi.noise_level",
        ),
        (
            {
                "actor.model.openpi.num_steps": "${..num_steps}",
                "rollout.model": {"num_steps": 10},
            },
            "matching actor and rollout denoise num_steps",
        ),
        (
            {
                "actor.model.num_action_chunks": 5,
                "rollout.model": {"num_action_chunks": 10},
            },
            "matching actor and rollout action_chunk",
        ),
        (
            {"actor.model.action_dim": 7, "rollout.model": {"action_dim": 14}},
            "matching actor and rollout action_env_dim",
        ),
    ]
    for overrides, pattern in cases:
        with pytest.raises(ValueError, match=pattern):
            validate_model_kl_cfg(
                _kl_ctrl_cfg(**overrides), SupportedModel.OPENPI, only_eval=False
            )

    with pytest.raises(
        ValueError, match="algorithm.kl_clip_target currently only supports openpi"
    ):
        validate_model_kl_cfg(_kl_ctrl_cfg(), SupportedModel.OPENVLA, only_eval=False)
    with pytest.raises(
        ValueError, match="algorithm.kl_stop currently only supports openpi"
    ):
        validate_model_kl_cfg(
            _kl_ctrl_cfg(
                **{"algorithm.kl_clip_target": None, "algorithm.kl_stop": stop}
            ),
            SupportedModel.OPENVLA,
            only_eval=False,
        )


@pytest.mark.parametrize("task_type", ["reasoning", "sft"])
def test_validate_cfg_kl_controls_reject_non_embodied_tasks(monkeypatch, task_type):
    monkeypatch.setattr("rlinf.config.Cluster", lambda *args, **kwargs: None)
    for extra in (
        {},
        {
            "algorithm.kl_clip_target": None,
            "algorithm.kl_stop": {"enabled": True, "target_kl": 0.05},
        },
    ):
        with pytest.raises(ValueError, match="runner.task_type='embodied'"):
            validate_cfg(_kl_ctrl_cfg(**{"runner.task_type": task_type, **extra}))


def test_openpi_kl_math_and_clip_scaling():
    # Differing std: 0.5 * ((1/1)^2 + (2/1)^2 - 1 - 2*ln(2)) = 2 - ln(2) per dim
    old_mean = torch.tensor(
        [[1.0, 1.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    )
    old_std = torch.tensor(
        [[2.0, 2.0], [0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 1.0]]
    )
    new_mean = torch.tensor(
        [[0.0, 0.0], [1.0, 2.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    )
    new_std = torch.tensor([[1.0, 1.0], [0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 1.0]])

    kl = gaussian_transition_kl(old_mean, old_std, new_mean, new_std)
    assert kl[0].item() == pytest.approx(2 * (2.0 - math.log(2.0)))
    assert kl[1].item() == 0.0
    assert torch.isinf(kl[2]) and torch.isinf(kl[3]) and torch.isnan(kl[4])

    kl_bf16 = gaussian_transition_kl(
        old_mean[:1].bfloat16(),
        old_std[:1].bfloat16(),
        new_mean[:1].bfloat16(),
        new_std[:1].bfloat16(),
    )
    assert kl_bf16.dtype == torch.float32
    assert kl_bf16[0].item() == pytest.approx(kl[0].item(), rel=1e-3)

    for bad_args in (
        (torch.zeros(2, 3), torch.ones(2, 3), torch.zeros(2, 4), torch.ones(2, 4)),
        (torch.zeros(2), torch.ones(2), torch.zeros(2), torch.ones(2)),
    ):
        with pytest.raises(
            ValueError, match="matching >=2D Gaussian transition shapes"
        ):
            gaussian_transition_kl(*bad_args)

    # kl <= target keeps full bounds; kl > 16*target hits MIN_CLIP_SCALE=0.25; NaN -> 1.0; +inf -> 0.25.
    sample_kls = torch.tensor([0.02, 0.05, 0.2, 1.0, float("nan"), float("inf")])
    scale, detached_kl, _ = compute_kl_clip_scale(
        sample_kls, torch.ones(6, dtype=torch.bool), target_kl=0.05
    )
    torch.testing.assert_close(detached_kl[:4], sample_kls[:4])
    torch.testing.assert_close(scale, torch.tensor([1.0, 1.0, 0.5, 0.25, 1.0, 0.25]))
    torch.testing.assert_close(
        torch.tensor([1.5, 0.5, 1.5]).clamp(
            min=1.0 - 0.2 * scale[:3], max=1.0 + 0.4 * scale[:3]
        ),
        torch.tensor([1.4, 0.8, 1.2]),
    )

    for args, pattern in (
        ((torch.ones(2, 1), torch.ones(2, 1, dtype=torch.bool), 0.05), "1D per-chunk"),
        ((torch.ones(2), torch.ones(3, dtype=torch.bool), 0.05), "loss_mask with 2"),
        ((torch.ones(2), torch.ones(2, dtype=torch.bool), 0.0), "finite positive"),
    ):
        with pytest.raises(ValueError, match=pattern):
            compute_kl_clip_scale(*args)


def test_openpi_kl_clip_policy_loss_and_weighted_reduction():
    def _run_loss(
        controller: OpenPIKLController,
        kl_vals: list[float],
        logprobs: torch.Tensor,
        *,
        advantages: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
        loss_type: str = "actor",
        **extra,
    ):
        n = len(kl_vals)
        kl = torch.tensor(kl_vals, dtype=torch.float32)
        is_inf = torch.isinf(kl)
        loss_kwargs = {
            "task_type": "embodied",
            "loss_type": loss_type,
            "logprob_type": "chunk_level",
            "reward_type": "chunk_level",
            "single_action_dim": 1,
            "logprobs": logprobs,
            "old_logprobs": torch.zeros_like(logprobs),
            "advantages": torch.ones(n, 1) if advantages is None else advantages,
            "loss_mask": (
                torch.ones(n, 1, dtype=torch.bool) if loss_mask is None else loss_mask
            ),
            "loss_mask_ratio": torch.ones(n, 1),
            "clip_ratio_low": 0.2,
            "clip_ratio_high": 0.2,
            **extra,
        }
        _, _, state = controller.before_forward(
            {
                KL_CLIP_TRANSITION_MEAN: torch.zeros(n, 1),
                KL_CLIP_TRANSITION_STD: torch.where(is_inf, 0.0, 1.0).unsqueeze(1),
            }
        )
        controller.after_forward(
            {
                "transition_stats": {
                    "mean": torch.where(is_inf, 0.0, (2.0 * kl).sqrt()).unsqueeze(1),
                    "std": torch.ones(n, 1),
                }
            },
            loss_kwargs,
            state,
        )
        return policy_loss(**loss_kwargs)

    # 1. Tightened clipping, exact gradients, masked rows, and valid NaN/+inf KL rows.
    ratios = torch.tensor([1.15, 1.05, 1.14, 1.15, 0.85, 1.25, 1.15, 1.15])
    logprobs = ratios.log().reshape(-1, 1, 1).requires_grad_()
    controller = OpenPIKLController(kl_clip_target=0.05)
    loss, metrics = _run_loss(
        controller,
        [0.2, 0.2, float("nan"), 0.2, 0.2, 0.2, float("nan"), float("inf")],
        logprobs,
        advantages=torch.tensor(
            [[1], [1], [1], [-1], [-1], [1], [1], [1]], dtype=torch.float32
        ),
        loss_mask=torch.tensor(
            [[True], [True], [False], [True], [True], [True], [True], [True]]
        ),
    )
    loss.backward()
    metrics.update(controller.reduce_round_metrics(lambda d, op: d))
    assert loss.item() == pytest.approx(
        (-1.1 - 1.05 + 1.15 + 0.9 - 1.1 - 1.15 - 1.05) / 8
    )
    torch.testing.assert_close(
        logprobs.grad.flatten(),
        torch.tensor([0.0, -1.05, 0.0, 1.15, 0.0, 0.0, -1.15, 0.0]) / 8,
    )
    assert metrics["actor/conditional_kl_mean"] == pytest.approx(0.2)
    assert metrics["actor/kl_clip_tightened_fraction"] == pytest.approx(6 / 7)
    assert metrics["actor/kl_clip_extra_fraction"] == pytest.approx(3 / 7)

    # 2. Dual-clip coexistence on negative-advantage rows.
    dual_controller = OpenPIKLController(kl_clip_target=0.05)
    _, dual_metrics = _run_loss(
        dual_controller,
        [0.2, 0.2],
        torch.tensor([4.0, 0.85]).log().reshape(-1, 1, 1),
        advantages=torch.tensor([[-1.0], [-1.0]]),
        clip_ratio_c=3.0,
    )
    dual_metrics.update(dual_controller.reduce_round_metrics(lambda d, op: d))
    assert dual_metrics["actor/dual_clip_fraction"] == pytest.approx(0.5)
    assert dual_metrics["actor/kl_clip_extra_fraction"] == pytest.approx(0.5)

    # 3. actor_critic with critic_warmup still emits KL-clip metrics without actor grads.
    ac_lp = torch.tensor([1.15, 1.05]).log().reshape(-1, 1, 1).requires_grad_()
    ac_vals = torch.tensor([[0.5], [0.2]], requires_grad=True)
    ac_controller = OpenPIKLController(kl_clip_target=0.05)
    ac_loss, ac_metrics = _run_loss(
        ac_controller,
        [0.2, 0.2],
        ac_lp,
        loss_type="actor_critic",
        values=ac_vals,
        prev_values=torch.zeros(2, 1),
        returns=torch.ones(2, 1),
        value_clip=0.2,
        huber_delta=10.0,
        critic_warmup=True,
    )
    ac_loss.backward()
    assert torch.isfinite(ac_loss)
    assert ac_lp.grad is None or torch.all(ac_lp.grad == 0)
    assert ac_vals.grad is not None and torch.isfinite(ac_vals.grad).all()
    ac_metrics.update(ac_controller.reduce_round_metrics(lambda d, op: d))
    assert ac_metrics["actor/conditional_kl_mean"] == pytest.approx(0.2)
    assert ac_metrics["actor/kl_clip_extra_fraction"] == pytest.approx(0.5)

    # 4. Empty mask zeroes loss/metrics; unequal valid counts use sample-weighted SUM reduction.
    empty_controller = OpenPIKLController(kl_clip_target=0.05)
    empty_loss, _ = _run_loss(
        empty_controller,
        [0.2, 0.2],
        torch.zeros(2, 1, 1, requires_grad=True),
        loss_mask=torch.zeros(2, 1, dtype=torch.bool),
    )
    assert empty_loss.item() == 0.0
    assert empty_controller.reduce_round_metrics(lambda d, op: d) == {
        "actor/conditional_kl_mean": 0.0,
        "actor/kl_clip_tightened_fraction": 0.0,
        "actor/kl_clip_extra_fraction": 0.0,
    }

    agg_controller = OpenPIKLController(kl_clip_target=0.2)
    for kl_vals, mask_vals in (
        ([0.5, 9.0], [[True], [False]]),
        ([0.1, 0.1, 0.1], [[True], [True], [True]]),
        ([0.8], [[False]]),
    ):
        _run_loss(
            agg_controller,
            kl_vals,
            torch.full((len(kl_vals), 1, 1), math.log(1.15)),
            loss_mask=torch.tensor(mask_vals, dtype=torch.bool),
        )
    stats = agg_controller.reduce_round_metrics(lambda d, op: d)
    # Weighted mean: (0.5 + 0.1*3) / 4 = 0.2 (unweighted microbatch mean would be 0.3).
    assert stats["actor/conditional_kl_mean"] == pytest.approx(0.2)
    assert stats["actor/kl_clip_tightened_fraction"] == pytest.approx(1 / 4)
    assert stats["actor/kl_clip_extra_fraction"] == pytest.approx(1 / 4)

    with pytest.raises(ValueError, match="requires rollout transition stats"):
        controller.before_forward({"chains": torch.zeros(2, 2, 1)})


def test_kl_clip_actor_multi_epoch_flow():
    seen_actor_inputs: list[dict] = []

    class _FakeActorModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, forward_inputs, return_transition_stats=False, **kwargs):
            seen_actor_inputs.append(
                {
                    "keys": set(forward_inputs.keys()),
                    "return_transition_stats": return_transition_stats,
                }
            )
            ratios = torch.tensor([1.15, 1.05]).reshape(2, 1, 1)
            logprobs = ratios.log() * self.scale
            out = {"logprobs": logprobs}
            if return_transition_stats:
                out["transition_stats"] = {
                    "mean": torch.full((2, 1, 1), 0.25 + 0.4**0.5),
                    "std": torch.ones(2, 1, 1),
                }
            return out

    class _NoopScaler:
        def scale(self, loss):
            return loss

    actor_worker = EmbodiedFSDPActor.__new__(EmbodiedFSDPActor)
    actor_worker.model = _FakeActorModel()
    actor_worker.device = torch.device("cpu")
    actor_worker.gradient_accumulation = 1
    actor_worker.amp_context = nullcontext()
    actor_worker.grad_scaler = _NoopScaler()
    actor_worker.enable_sft_co_train = False
    actor_worker.optimizer_steps = 0
    actor_worker.critic_warmup_steps = 0
    actor_worker._kl_controller = OpenPIKLController(kl_clip_target=0.05)
    actor_worker.before_micro_batch = lambda model, is_last_micro_batch: nullcontext()
    actor_worker.cfg = OmegaConf.create(
        {
            "runner": {"task_type": "embodied"},
            "actor": {"model": {"model_type": "openpi", "action_dim": 1}},
            "algorithm": {
                "adv_type": "grpo",
                "loss_type": "actor",
                "logprob_type": "chunk_level",
                "reward_type": "chunk_level",
                "clip_ratio_low": 0.2,
                "clip_ratio_high": 0.2,
                "entropy_bonus": 0.0,
                "importance_sampling_fix": False,
                "kl_clip_target": 0.05,
            },
        }
    )

    micro_batch = {
        "advantages": torch.ones(2, 1),
        "prev_logprobs": torch.zeros(2, 1, 1),
        "loss_mask": torch.ones(2, 1, dtype=torch.bool),
        "loss_mask_ratio": torch.ones(2, 1),
        "forward_inputs": {
            "chains": torch.zeros(2, 2, 1),
            KL_CLIP_TRANSITION_MEAN: torch.full((2, 1, 1), 0.25),
            KL_CLIP_TRANSITION_STD: torch.ones(2, 1, 1),
        },
    }
    metrics: dict[str, list[float]] = {}
    for _ in range(2):
        actor_worker.train_micro_batch(
            micro_batch=micro_batch, metrics=metrics, is_last=True
        )

    # Caller's forward_inputs retains KL-clip stats for later epochs while the model never sees them.
    assert KL_CLIP_TRANSITION_MEAN in micro_batch["forward_inputs"]
    assert KL_CLIP_TRANSITION_STD in micro_batch["forward_inputs"]
    assert len(seen_actor_inputs) == 2
    assert all(call["return_transition_stats"] for call in seen_actor_inputs)
    assert all(
        KL_CLIP_TRANSITION_MEAN not in call["keys"]
        and KL_CLIP_TRANSITION_STD not in call["keys"]
        for call in seen_actor_inputs
    )

    mean_metrics = {key: sum(val) / len(val) for key, val in metrics.items()}
    mean_metrics.update(
        actor_worker._kl_controller.reduce_round_metrics(lambda d, op: d)
    )
    assert mean_metrics["actor/conditional_kl_mean"] == pytest.approx(0.2)
    assert mean_metrics["actor/kl_clip_tightened_fraction"] == 1.0
    assert mean_metrics["actor/kl_clip_extra_fraction"] == pytest.approx(0.5)


def _load_checkpoint_utils():
    module_path = (
        Path(__file__).resolve().parents[2] / "rlinf" / "utils" / "checkpoint.py"
    )
    assert module_path.exists(), "checkpoint path utilities are not implemented"
    spec = importlib.util.spec_from_file_location(
        "_rlinf_utils_checkpoint_under_test", module_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "checkpoint_path",
    [
        "/tmp/checkpoints/global_step_30",
        "/tmp/checkpoints/global_step_30/",
        "/tmp/checkpoints/global_step_30///",
    ],
)
def test_parse_global_step_accepts_trailing_slashes(checkpoint_path):
    checkpoint_utils = _load_checkpoint_utils()

    assert (
        checkpoint_utils.parse_global_step_from_checkpoint_path(checkpoint_path) == 30
    )


@pytest.mark.parametrize(
    "checkpoint_path",
    [
        "/tmp/checkpoints/step_30",
        "/tmp/checkpoints/global_step_latest/",
        "/tmp/checkpoints/global_step_30/actor",
    ],
)
def test_parse_global_step_rejects_invalid_checkpoint_directories(checkpoint_path):
    checkpoint_utils = _load_checkpoint_utils()

    with pytest.raises(ValueError, match="global_step_<step>"):
        checkpoint_utils.parse_global_step_from_checkpoint_path(checkpoint_path)


class _StubRunner:
    """Expose only the checkpoint helpers and state used by these tests."""

    def __init__(self, critic=None):
        self.critic = critic

    _is_complete_checkpoint = ReasoningRunner._is_complete_checkpoint
    _save_checkpoint = ReasoningRunner._save_checkpoint
    _stop_rollouts = ReasoningRunner._stop_rollouts


class _ImmediateHandle:
    def wait(self):
        return [False]


class _Actor:
    def save_checkpoint(self, path: str, _step: int, *, is_temporary: bool):
        os.makedirs(path, exist_ok=True)
        return _ImmediateHandle()


class _Dataloader:
    def state_dict(self):
        return {"offset": 3}


def _write_checkpoint(
    root: Path, step: int, *, complete: bool, with_critic: bool = False
) -> Path:
    checkpoint_dir = root / f"global_step_{step}"
    (checkpoint_dir / "actor").mkdir(parents=True)
    if with_critic:
        (checkpoint_dir / "critic").mkdir()
    if complete:
        data_dir = checkpoint_dir / "data"
        data_dir.mkdir()
        (data_dir / "data.pt").write_bytes(b"dataloader-state")
    return checkpoint_dir


def _resolve_auto_resume(log_path: Path, *, critic=None) -> str | None:
    cfg = OmegaConf.create(
        {"runner": {"resume_dir": "auto", "logger": {"log_path": str(log_path)}}}
    )
    runner = _StubRunner(critic=critic)
    runner.cfg = cfg
    runner.init_rollout_workers = lambda: None
    runner.init_actor_critic_workers = lambda: None

    ReasoningRunner.init_workers(runner)
    return cfg.runner.resume_dir


def _saving_runner(tmp_path: Path, *, max_ckpt_to_keep=None) -> _StubRunner:
    runner = _StubRunner()
    runner._checkpoint_manager = CheckpointManager(
        max_ckpt_to_keep=max_ckpt_to_keep, is_complete_fn=runner._is_complete_checkpoint
    )
    runner.cfg = OmegaConf.create(
        {
            "runner": {
                "output_dir": str(tmp_path),
                "experiment_name": "experiment",
            }
        }
    )
    runner.global_steps = 8
    runner.actor = _Actor()
    runner.train_dataloader = _Dataloader()
    return runner


@pytest.mark.parametrize(
    "completeness,expected_step",
    [
        pytest.param({40: True, 80: False}, 40, id="skips-the-incomplete-newest"),
        pytest.param({40: True, 80: True}, 80, id="takes-the-newest-complete"),
        pytest.param({40: False}, None, id="starts-fresh-when-none-is-complete"),
    ],
)
def test_auto_resume_selects_the_newest_complete_checkpoint(
    tmp_path, completeness, expected_step
):
    checkpoints_dir = tmp_path / "checkpoints"
    checkpoints_dir.mkdir()
    for step, complete in completeness.items():
        _write_checkpoint(checkpoints_dir, step, complete=complete)

    expected = (
        None
        if expected_step is None
        else str(checkpoints_dir / f"global_step_{expected_step}")
    )
    assert _resolve_auto_resume(tmp_path) == expected


def test_checkpoint_requires_the_critic_only_when_configured(tmp_path):
    checkpoints_dir = tmp_path / "checkpoints"
    checkpoints_dir.mkdir()
    checkpoint = _write_checkpoint(checkpoints_dir, 40, complete=True)

    assert _StubRunner()._is_complete_checkpoint(str(checkpoint))
    assert not _StubRunner(critic=object())._is_complete_checkpoint(str(checkpoint))


@pytest.mark.parametrize(
    "task,options,error",
    [
        ("sft", {"runner.enable_per_step_save": True}, "enable_per_step_save"),
        ("reasoning", {"runner.enable_per_step_save": 1}, "must be a boolean"),
        (
            "embodied",
            {"actor.training_backend": "fsdp", "actor.fsdp_config.async_save": True},
            "actor.fsdp_config.async_save",
        ),
        (
            "sft",
            {"actor.training_backend": "megatron", "actor.megatron.async_save": True},
            "actor.megatron.async_save",
        ),
        (
            "reasoning",
            {
                "critic.use_critic_model": True,
                "critic.training_backend": "fsdp",
                "critic.fsdp_config.async_save": True,
            },
            "only for the actor",
        ),
    ],
)
def test_checkpoint_options_reject_unsupported_tasks_and_roles(task, options, error):
    from rlinf.config import validate_cfg

    cfg = OmegaConf.create({"cluster": {}, "runner": {"task_type": task}})
    for key, value in options.items():
        OmegaConf.update(cfg, key, value)
    with pytest.raises(ValueError, match=error):
        validate_cfg(cfg)


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({}, None),
        ({"use_dist_ckpt": False}, "use_dist_ckpt=True"),
        ({"ckpt_format": "torch"}, "ckpt_format='torch_dist'"),
        ({"async_strategy": "nvrx"}, "async_strategy='mcore'"),
    ],
)
def test_megatron_async_checkpoint_options(overrides, error):
    from rlinf.config import validate_megatron_cfg

    cfg = OmegaConf.create(
        {
            "model": {
                "model_type": "qwen2.5",
                "precision": "bf16",
                "activation": "swiglu",
                "normalization": "rmsnorm",
            },
            "optim": {},
            "lr_sched": {},
            "megatron": {
                "use_hf_ckpt": True,
                "async_save": True,
                "use_dist_ckpt": True,
                **overrides,
            },
        }
    )
    if error is not None:
        with pytest.raises(AssertionError, match=error):
            validate_megatron_cfg(cfg)
        return

    pytest.importorskip("megatron.training")
    options = validate_megatron_cfg(cfg).megatron
    assert options.async_strategy == "mcore"
    assert options.ckpt_format == "torch_dist"
    assert options.save_hf_ckpt is True


def test_per_step_checkpoint_retains_the_last_scheduled_save(tmp_path):
    runner = _saving_runner(tmp_path, max_ckpt_to_keep=1)
    root = tmp_path / "experiment" / "checkpoints"
    ReasoningRunner._maybe_save_checkpoint(runner, save_model=False)
    assert not root.exists()

    runner.cfg.runner.enable_per_step_save = True
    ReasoningRunner._maybe_save_checkpoint(runner, save_model=True)
    scheduled = root / "global_step_8"
    assert not is_temporary_checkpoint(scheduled)

    for step in (9, 10):
        runner.global_steps = step
        ReasoningRunner._maybe_save_checkpoint(runner, save_model=False)
        temporary = root / f"global_step_{step}"
        assert is_temporary_checkpoint(temporary)
        assert set(root.iterdir()) == {scheduled, temporary}
        assert _resolve_auto_resume(root.parent) == str(temporary)

    runner.global_steps = 11
    ReasoningRunner._maybe_save_checkpoint(runner, save_model=True)
    assert list(root.iterdir()) == [root / "global_step_11"]
    assert not is_temporary_checkpoint(root / "global_step_11")


@pytest.fixture
def async_actor():
    # One rank saved synchronously and the other still has an outstanding write.
    actor = MagicMock()
    actor.save_checkpoint.return_value.wait.return_value = [False, True]
    return actor


def test_async_checkpoint_publishes_only_after_all_ranks_finish(tmp_path, async_actor):
    runner = _saving_runner(tmp_path, max_ckpt_to_keep=1)
    root = tmp_path / "experiment" / "checkpoints"
    previous = _write_checkpoint(root, 7, complete=True)
    current = root / "global_step_8"
    runner.actor = async_actor
    runner.actor.poll_checkpoint.return_value.wait.side_effect = [
        [True, False],
        [True, True],
    ]
    manager = runner._checkpoint_manager
    try:
        runner._save_checkpoint()
        assert (current / "data" / "data.pt").is_file()
        assert not manager.poll()
        assert _resolve_auto_resume(root.parent) == str(previous)
        with pytest.raises(RuntimeError, match="incomplete checkpoint"):
            checkpoint_resume_step(str(current))

        assert manager.poll()
        assert checkpoint_resume_step(str(current)) == 8
        assert _resolve_auto_resume(root.parent) == str(current)
    finally:
        manager.close()
    assert list(root.iterdir()) == [current]


@pytest.mark.parametrize("failure", ["poll", "next_save", "close"])
def test_failed_async_checkpoint_preserves_last_recovery_point(
    tmp_path, async_actor, failure
):
    runner = _saving_runner(tmp_path, max_ckpt_to_keep=1)
    runner._save_checkpoint(is_temporary=True)
    root = tmp_path / "experiment" / "checkpoints"
    runner.global_steps = 9
    runner.actor = async_actor
    runner._save_checkpoint()
    manager = runner._checkpoint_manager
    error = OSError("disk full")
    with pytest.raises(OSError, match="disk full"):
        if failure == "poll":
            runner.actor.poll_checkpoint.return_value.wait.side_effect = error
            manager.poll()
        elif failure == "next_save":
            runner.actor.wait_checkpoint.return_value.wait.side_effect = error
            runner.global_steps = 10
            runner._save_checkpoint()
        else:
            runner.actor.close_checkpoint.return_value.wait.side_effect = error
            manager.close()

    manager.close()
    assert not (root / "global_step_10").exists()
    assert not runner._is_complete_checkpoint(str(root / "global_step_9"))
    assert _resolve_auto_resume(root.parent) == str(root / "global_step_8")


def test_async_checkpoint_closes_before_rollout_shutdown_at_step_limit(
    tmp_path, async_actor
):
    from rlinf.utils.metric_logger import MetricLogger

    runner = _saving_runner(tmp_path)
    runner.epoch = 0
    runner.cfg.runner.max_epochs = 2
    runner.cfg.runner.logger = {"logger_backends": []}
    runner.metric_logger = MetricLogger(runner.cfg)
    runner.max_steps = runner.global_steps
    runner.actor = async_actor
    runner.rollout = MagicMock()
    runner._save_checkpoint()
    current = tmp_path / "experiment" / "checkpoints" / "global_step_8"
    assert not runner._is_complete_checkpoint(str(current))

    def stop():
        assert checkpoint_resume_step(str(current)) == 8
        return _ImmediateHandle()

    runner.rollout.stop.side_effect = stop
    ReasoningRunner.run(runner)
    runner.rollout.stop.assert_called_once()
    runner.rollout.rollout.assert_not_called()


def test_dataloader_state_is_published_atomically(tmp_path, monkeypatch):
    runner = _saving_runner(tmp_path)
    written_paths = []

    def save(_state, path):
        written_paths.append(path)
        Path(path).write_bytes(b"complete")

    monkeypatch.setattr("rlinf.runners.reasoning_runner.torch.save", save)

    ReasoningRunner._save_checkpoint(runner)

    checkpoint = tmp_path / "experiment" / "checkpoints" / "global_step_8"
    final_path = checkpoint / "data" / "data.pt"
    assert written_paths == [f"{final_path}.tmp"]
    assert final_path.read_bytes() == b"complete"
    assert not Path(f"{final_path}.tmp").exists()
    assert runner._is_complete_checkpoint(str(checkpoint))


@pytest.mark.parametrize("async_save", [False, True])
def test_interrupted_dataloader_save_does_not_publish_completion(
    tmp_path, monkeypatch, async_actor, async_save
):
    runner = _saving_runner(tmp_path)
    if async_save:
        runner.actor = async_actor

    def interrupted_save(_state, path):
        Path(path).write_bytes(b"partial")
        raise RuntimeError("interrupted")

    monkeypatch.setattr("rlinf.runners.reasoning_runner.torch.save", interrupted_save)

    with pytest.raises(RuntimeError, match="interrupted"):
        ReasoningRunner._save_checkpoint(runner)

    runner._checkpoint_manager.close()
    if async_save:
        async_actor.abort_checkpoint.return_value.wait.assert_called_once()
    checkpoint = tmp_path / "experiment" / "checkpoints" / "global_step_8"
    with pytest.raises(RuntimeError, match="incomplete checkpoint"):
        checkpoint_resume_step(str(checkpoint))
    final_path = checkpoint / "data" / "data.pt"
    assert not final_path.exists()
    assert not Path(f"{final_path}.tmp").exists()
    assert not runner._is_complete_checkpoint(str(checkpoint))


_REDIRECTED_ENTRYPOINT = textwrap.dedent(
    """
    import hydra

    from rlinf.scheduler import Cluster
    from rlinf.utils.utils import output_redirector


    @hydra.main(version_base="1.1", config_path=None)
    @output_redirector
    def main(cfg):
        Cluster(num_nodes=1)
        print("entrypoint ran")
        if cfg.outcome == "raise":
            raise RuntimeError("entrypoint failed")


    main()
    """
)


def _run_redirected_entrypoint(tmp_path, outcome):
    script = tmp_path / "entrypoint.py"
    script.write_text(_REDIRECTED_ENTRYPOINT)
    return subprocess.run(
        [
            sys.executable,
            str(script),
            f"+outcome={outcome}",
            f"+runner.output_dir={tmp_path}",
            "+runner.experiment_name=exp",
            f"hydra.run.dir={tmp_path / 'hydra'}",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )


@pytest.mark.cpu_only
def test_redirected_entrypoint_exits_zero_and_keeps_its_log(tmp_path):
    result = _run_redirected_entrypoint(tmp_path, "return")

    assert result.returncode == 0, result.stderr
    assert "entrypoint ran" in (tmp_path / "exp" / "log" / "main.log").read_text()


@pytest.mark.cpu_only
def test_redirected_entrypoint_failure_is_not_reported_as_success(tmp_path):
    # Hydra catches the exception and calls sys.exit(1) itself, so the failure
    # never reaches sys.excepthook.
    result = _run_redirected_entrypoint(tmp_path, "raise")

    assert result.returncode == 1, result.stderr
    assert "entrypoint failed" in (tmp_path / "exp" / "log" / "main.log").read_text()


def _flash_availability(monkeypatch, **installed):
    """Pretend transformers reports exactly the given flash variants."""
    import transformers.utils as transformers_utils

    for version in (2, 3, 4):
        name = f"is_flash_attn_{version}_available"
        monkeypatch.setattr(
            transformers_utils,
            name,
            lambda version=version: installed.get(f"fa{version}", False),
            raising=False,
        )


def test_attn_implementation_keeps_the_preferred_variant(monkeypatch):
    from rlinf.utils.attention import resolve_attn_implementation

    _flash_availability(monkeypatch, fa2=True)
    assert resolve_attn_implementation() == "flash_attention_2"


def test_attn_implementation_falls_back_to_the_installed_variant(monkeypatch):
    """An sm90+ image ships FA4 instead of FA2, so FA2 must not be requested."""
    from rlinf.utils.attention import resolve_attn_implementation

    _flash_availability(monkeypatch, fa4=True)
    assert resolve_attn_implementation("flash_attention_2") == "flash_attention_4"


def test_attn_implementation_falls_back_to_sdpa_without_flash_attn(monkeypatch):
    from rlinf.utils.attention import resolve_attn_implementation

    _flash_availability(monkeypatch)
    assert resolve_attn_implementation("flash_attention_2") == "sdpa"


def test_attn_implementation_survives_a_probe_that_raises(monkeypatch):
    """A probe can import kernels and fail on platforms without flash-attn."""
    import transformers.utils as transformers_utils

    from rlinf.utils.attention import resolve_attn_implementation

    _flash_availability(monkeypatch)

    def explode():
        raise RuntimeError("no flash-attn kernels for this platform")

    monkeypatch.setattr(
        transformers_utils, "is_flash_attn_2_available", explode, raising=False
    )
    assert resolve_attn_implementation("flash_attention_2") == "sdpa"


def test_attn_implementation_passes_through_non_flash_choices(monkeypatch):
    from rlinf.utils.attention import resolve_attn_implementation

    _flash_availability(monkeypatch)
    assert resolve_attn_implementation("eager") == "eager"


def test_msgpack_codec_roundtrips_numpy_payloads():
    import numpy as np

    from rlinf.utils.msgpack_codec import pack_msgpack, unpack_msgpack

    contiguous = np.arange(6, dtype=np.uint8).reshape(2, 3)
    non_contiguous = contiguous[:, ::2]
    payload = {
        "codec": "ok",
        "contiguous": contiguous,
        "non_contiguous": non_contiguous,
        "scalar": np.float32(1.5),
        "zero_dim": np.array(7, dtype=np.int32),
        "empty": np.zeros((0, 4), dtype=np.float16),
        "nested": {"images": [np.ones((2, 2, 3), dtype=np.uint8)]},
    }

    decoded = unpack_msgpack(pack_msgpack(payload))

    assert decoded["codec"] == "ok"
    assert decoded["contiguous"].dtype == contiguous.dtype
    assert decoded["contiguous"].flags.writeable
    assert np.array_equal(decoded["contiguous"], contiguous)
    assert np.array_equal(decoded["non_contiguous"], non_contiguous)
    assert isinstance(decoded["scalar"], np.float32)
    assert float(decoded["scalar"]) == pytest.approx(1.5)
    assert decoded["zero_dim"].shape == ()
    assert int(decoded["zero_dim"]) == 7
    assert decoded["empty"].shape == (0, 4) and decoded["empty"].dtype == np.float16
    assert np.array_equal(
        decoded["nested"]["images"][0], payload["nested"]["images"][0]
    )


def test_msgpack_codec_matches_the_gateway_wire_format():
    import msgpack
    import numpy as np

    from rlinf.utils.msgpack_codec import pack_msgpack, unpack_msgpack

    array = np.arange(4, dtype=np.float32)
    raw = msgpack.unpackb(pack_msgpack({"x": array}), raw=False)

    assert raw["x"][b"__ndarray__"] is True
    assert raw["x"][b"dtype"] == array.dtype.str
    assert tuple(raw["x"][b"shape"]) == (4,)
    assert raw["x"][b"data"] == array.tobytes()

    # The Gateway may emit string keys; both spellings must decode.
    string_keyed = msgpack.packb(
        {
            "x": {
                "__ndarray__": True,
                "data": array.tobytes(),
                "dtype": array.dtype.str,
                "shape": [4],
            }
        },
        use_bin_type=True,
    )
    assert np.array_equal(unpack_msgpack(string_keyed)["x"], array)


def test_msgpack_codec_rejects_unsupported_dtypes():
    import msgpack
    import numpy as np

    from rlinf.utils.msgpack_codec import pack_msgpack, unpack_msgpack

    with pytest.raises(ValueError, match="Unsupported dtype"):
        pack_msgpack({"x": np.array([1 + 2j], dtype=np.complex64)})

    # Non-string map keys decode cleanly without requiring msgspec.
    raw = msgpack.packb([{1: b"blob", "ok": True}], use_bin_type=True)
    assert unpack_msgpack(raw) == [{1: b"blob", "ok": True}]

    # Case-insensitive header defaults do not overwrite lowercase caller headers.
    from rlinf.utils.http_client import InferenceHTTPClient

    req_headers, _, _ = InferenceHTTPClient._prepare_post_request(
        {"a": 1},
        headers={
            "accept": "application/x-msgpack",
            "content-type": "application/x-msgpack",
        },
        msgpack=True,
    )
    assert req_headers == {
        "accept": "application/x-msgpack",
        "content-type": "application/x-msgpack",
    }


def test_inference_http_client_concurrent_sync_init_shares_single_client():
    import json
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from rlinf.utils.http_client import InferenceHTTPClient

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps({"ok": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    before_loop_threads = {
        t.ident for t in threading.enumerate() if t.name == "rlinf-http-client-loop"
    }
    try:
        client = InferenceHTTPClient(f"http://127.0.0.1:{server.server_port}")
        created: list[object] = []
        orig_build = client._build_http_client

        def _counting_build():
            inst = orig_build()
            created.append(inst)
            return inst

        client._build_http_client = _counting_build
        barrier = threading.Barrier(8)

        def _worker(idx: int) -> dict:
            barrier.wait()
            return client.post("/generate", {"idx": idx})

        try:
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(_worker, range(8)))
            assert results == [{"ok": True}] * 8
            assert len(created) == 1
        finally:
            client.close()

        after_loop_threads = {
            t.ident for t in threading.enumerate() if t.name == "rlinf-http-client-loop"
        }
        assert after_loop_threads - before_loop_threads == set()

        # Closing still tears down the second client if the first close raises.
        client2 = InferenceHTTPClient(f"http://127.0.0.1:{server.server_port}")
        assert client2.post("/generate", {"idx": 0}) == {"ok": True}
        async_client = client2._get_async_client()
        orig_sync_close = client2._sync_http.close

        def _failing_sync_close():
            orig_sync_close()
            raise RuntimeError("boom")

        client2._sync_http.close = _failing_sync_close
        with pytest.raises(RuntimeError, match="boom"):
            client2.close()
        assert async_client.closed
    finally:
        server.shutdown()
        server.server_close()


def test_inference_http_client_msgpack_path_does_not_import_sglang(monkeypatch):
    import asyncio
    import json
    import sys
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    import msgpack
    import numpy as np

    from rlinf.utils import http_client as http_client_module
    from rlinf.utils.msgpack_codec import pack_msgpack, unpack_msgpack

    class BlockOptionalModules:
        def find_spec(self, fullname, path=None, target=None):
            if fullname in ("sglang", "msgspec") or fullname.startswith(
                ("sglang.", "msgspec.")
            ):
                raise ImportError(f"blocked optional import: {fullname}")
            return None

    for name in [
        m
        for m in sys.modules
        if m in ("sglang", "msgspec") or m.startswith(("sglang.", "msgspec."))
    ]:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "meta_path", [BlockOptionalModules(), *sys.meta_path])
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")

    seen_requests: list[tuple[str, str, bytes]] = []
    response_actions = np.zeros((2, 5, 7), dtype=np.float32)

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            seen_requests.append((self.path, self.headers.get("Content-Type", ""), raw))
            if self.path == "/v1/actions/generations":
                req = unpack_msgpack(raw)
                assert req["observation"]["states"].shape == (2, 8)
                body = pack_msgpack({"actions": response_actions})
            elif self.path == "/rollout/generate":
                req = json.loads(raw.decode("utf-8"))
                assert req == {"prompt": "pick cube"}
                body = msgpack.packb(
                    [{"step": 1, 0: b"raw-tensor-bytes"}], use_bin_type=True
                )
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/msgpack")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        request_actions = np.zeros((2, 8), dtype=np.float32)

        with http_client_module.InferenceHTTPClient(base_url) as client:
            assert client.health() is True
            decoded = client.post(
                "/v1/actions/generations",
                {"observation": {"states": request_actions}},
                msgpack=True,
                timeout_s=5.0,
                max_retries=0,
            )
            assert np.array_equal(decoded["actions"], response_actions)

            rollout_decoded = client.post(
                "/rollout/generate",
                {"prompt": "pick cube"},
                response_msgpack=True,
                timeout_s=5.0,
            )
            assert rollout_decoded == [{"step": 1, 0: b"raw-tensor-bytes"}]

        async def _run_async():
            async with http_client_module.InferenceHTTPClient(base_url) as client:
                assert await client.async_health() is True
                async_decoded = await client.async_post(
                    "/v1/actions/generations",
                    {"observation": {"states": request_actions}},
                    msgpack=True,
                    timeout_s=5.0,
                )
                assert np.array_equal(async_decoded["actions"], response_actions)
                async_rollout = await client.async_post(
                    "/rollout/generate",
                    {"prompt": "pick cube"},
                    response_msgpack=True,
                    timeout_s=5.0,
                )
                assert async_rollout == [{"step": 1, 0: b"raw-tensor-bytes"}]

        asyncio.run(_run_async())

        action_reqs = [r for r in seen_requests if r[0] == "/v1/actions/generations"]
        assert len(action_reqs) == 2
        assert all(ct == "application/msgpack" for _, ct, _ in action_reqs)
    finally:
        server.shutdown()
        server.server_close()


def test_no_proxy_env_strips_http_and_grpc_proxies_and_restores_them(monkeypatch):
    from rlinf.utils.http_client import no_proxy_env

    proxy_vars = (
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "grpc_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "GRPC_PROXY",
    )
    for var in proxy_vars:
        monkeypatch.setenv(var, f"http://proxy.invalid/{var}")
    monkeypatch.setenv("RLINF_UNRELATED_VAR", "keep")

    with no_proxy_env():
        for var in proxy_vars:
            assert var not in os.environ
        assert os.environ["RLINF_UNRELATED_VAR"] == "keep"

    for var in proxy_vars:
        assert os.environ[var] == f"http://proxy.invalid/{var}"


def test_loss_weights_count_every_step_of_an_unmasked_trajectory_and_keep_filters():
    from rlinf.utils.utils import add_loss_weights

    dones = torch.zeros(4, 2, 1, dtype=torch.bool)
    reward_filter = torch.tensor([True, False]).reshape(1, 2, 1).expand(3, 2, 1)
    batch = add_loss_weights(
        {"dones": dones, "loss_mask": reward_filter},
        reward_type="action_level",
        reference_length=6.0,
        loss_weight=2.0,
    )

    assert batch["loss_mask"] is reward_filter
    assert batch["loss_mask_sum"].unique().tolist() == [3]
    assert torch.allclose(batch["loss_mask_ratio"], torch.full((3, 2, 1), 0.25))


def test_action_level_gae_and_loss_mask_align_with_mid_chunk_valid_action_mask():
    from rlinf.utils.utils import (
        add_loss_weights,
        compute_trajectory_loss_mask,
        preprocess_embodied_batch,
    )

    # 2 chunks x 4 actions, 1 env, auto_reset=True:
    # Chunk 0 ends at slot 1 (reward 1.0 + gamma*bootstrap 0.45 = 1.45); slots 2-3 are padding.
    # Chunk 1 is a fresh episode that runs all 4 slots and bootstraps from V_final = 0.2.
    gamma = 0.9
    gae_lambda = 0.95
    rewards = torch.tensor(
        [
            [[0.0, 1.45, 0.0, 0.0]],
            [[0.0, 0.0, 0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    dones = torch.tensor(
        [
            [[False, False, False, False]],
            [[False, True, False, False]],
            [[False, False, False, False]],
        ],
        dtype=torch.bool,
    )
    valid_action_mask = torch.tensor(
        [
            [[True, True, False, False]],
            [[True, True, True, True]],
        ],
        dtype=torch.bool,
    )
    values = torch.tensor(
        [
            [[0.3, 0.4, 9.0, 9.0]],  # 9.0 are ghost predictions on padded slots
            [[0.5, 0.6, 0.7, 0.8]],
            [[0.2, 0.0, 0.0, 0.0]],  # final_prev_values
        ],
        dtype=torch.float32,
    )

    batch = preprocess_embodied_batch(
        {
            "rewards": rewards.clone(),
            "dones": dones.clone(),
            "prev_values": values.clone(),
            "valid_action_mask": valid_action_mask.clone(),
        },
        rollout_epoch=1,
        auto_reset=True,
        ignore_terminations=False,
        reward_type="action_level",
        filter_rewards=False,
        group_size=1,
    )
    assert torch.equal(batch["loss_mask"], valid_action_mask)
    assert batch["loss_mask_sum"].unique().tolist() == [6]

    out = calculate_adv_and_returns(
        task_type="embodied",
        adv_type="gae",
        rewards=batch["rewards"],
        dones=batch["dones"],
        values=batch["prev_values"],
        gamma=gamma,
        gae_lambda=gae_lambda,
        reward_type="action_level",
        loss_mask=batch["loss_mask"],
        loss_mask_sum=batch["loss_mask_sum"],
        valid_action_mask=batch["valid_action_mask"],
        normalize_advantages=False,
    )
    ret = out["returns"]
    adv = out["advantages"]

    # Slot 1 sees exact terminal target 1.45 (no ghost V=9.0 or chunk 1 bleed).
    assert ret[0, 0, 1].item() == pytest.approx(1.45)
    delta1 = 1.45 - 0.4
    delta0 = 0.0 + gamma * 0.4 - 0.3
    expected_adv0 = delta0 + gamma * gae_lambda * delta1
    assert adv[0, 0, 1].item() == pytest.approx(delta1)
    assert adv[0, 0, 0].item() == pytest.approx(expected_adv0)
    assert ret[0, 0, 0].item() == pytest.approx(expected_adv0 + 0.3)

    # Padded slots 2 and 3 are strictly zero.
    assert ret[0, 0, 2:].tolist() == [0.0, 0.0]
    assert adv[0, 0, 2:].tolist() == [0.0, 0.0]

    # Normalized advantages exclude padded slots from mean/std and stay zero on padding.
    out_norm = calculate_adv_and_returns(
        task_type="embodied",
        adv_type="gae",
        rewards=batch["rewards"],
        dones=batch["dones"],
        values=batch["prev_values"],
        gamma=gamma,
        gae_lambda=gae_lambda,
        reward_type="action_level",
        loss_mask=batch["loss_mask"],
        loss_mask_sum=batch["loss_mask_sum"],
        valid_action_mask=batch["valid_action_mask"],
        normalize_advantages=True,
    )
    assert out_norm["advantages"][0, 0, 2:].tolist() == [0.0, 0.0]
    assert out_norm["advantages"][valid_action_mask].mean().item() == pytest.approx(
        0.0, abs=1e-5
    )

    # Action-level loss weights normalize by executed steps (6 / 8 = 0.75).
    weighted_action = add_loss_weights(
        dict(batch),
        reward_type="action_level",
        reference_length=8.0,
        loss_weight=1.0,
    )
    torch.testing.assert_close(
        weighted_action["loss_mask_ratio"], torch.full((2, 1, 4), 0.75)
    )

    # Chunk-level keeps both executed chunks valid with weight 1.0 (8 / 8) and matches folded chunk-end.
    chunk_mask, chunk_sum = compute_trajectory_loss_mask(
        torch.zeros_like(dones), "chunk_level", valid_action_mask=valid_action_mask
    )
    assert chunk_mask.tolist() == [[[True]], [[True]]]
    assert chunk_sum.unique().tolist() == [8]
    chunk_values = torch.tensor([[[0.4]], [[0.5]], [[0.2]]], dtype=torch.float32)
    chunk_out = calculate_adv_and_returns(
        task_type="embodied",
        adv_type="gae",
        rewards=rewards,
        dones=dones,
        values=chunk_values,
        gamma=gamma,
        gae_lambda=gae_lambda,
        reward_type="chunk_level",
        loss_mask=chunk_mask,
        loss_mask_sum=chunk_sum,
        valid_action_mask=valid_action_mask,
        normalize_advantages=False,
    )
    folded_dones = torch.tensor(
        [
            [[False, False, False, False]],
            [[False, False, False, True]],
            [[False, False, False, False]],
        ],
        dtype=torch.bool,
    )
    folded_rewards = torch.tensor(
        [[[0.0, 0.0, 0.0, 1.45]], [[0.0, 0.0, 0.0, 0.0]]], dtype=torch.float32
    )
    folded_out = calculate_adv_and_returns(
        task_type="embodied",
        adv_type="gae",
        rewards=folded_rewards,
        dones=folded_dones,
        values=chunk_values,
        gamma=gamma,
        gae_lambda=gae_lambda,
        reward_type="chunk_level",
        normalize_advantages=False,
    )
    torch.testing.assert_close(chunk_out["returns"], folded_out["returns"])
    torch.testing.assert_close(chunk_out["advantages"], folded_out["advantages"])

    # auto_reset=False GRPO stops loss_mask at slot 1 and preserves exact score.
    grpo_rewards = torch.tensor(
        [
            [[0.0, 5.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    grpo_dones = torch.tensor(
        [
            [[False, False, False, False], [False, False, False, False]],
            [[False, True, False, False], [False, False, False, False]],
            [[False, False, False, False], [False, False, False, True]],
        ],
        dtype=torch.bool,
    )
    grpo_valid = torch.tensor(
        [
            [[True, True, False, False], [True, True, True, True]],
            [[False, False, False, False], [True, True, True, True]],
        ],
        dtype=torch.bool,
    )
    grpo_batch = preprocess_embodied_batch(
        {
            "rewards": grpo_rewards,
            "dones": grpo_dones,
            "valid_action_mask": grpo_valid,
        },
        rollout_epoch=1,
        auto_reset=False,
        ignore_terminations=False,
        reward_type="action_level",
        filter_rewards=False,
        group_size=2,
    )
    assert torch.equal(grpo_batch["loss_mask"], grpo_valid)
    assert grpo_batch["loss_mask_sum"][0, :, 0].tolist() == [2, 8]
    grpo_out = calculate_adv_and_returns(
        task_type="embodied",
        adv_type="grpo",
        rewards=grpo_batch["rewards"],
        dones=grpo_batch["dones"],
        group_size=2,
        reward_type="action_level",
        loss_mask=grpo_batch["loss_mask"],
        loss_mask_sum=grpo_batch["loss_mask_sum"],
        valid_action_mask=grpo_batch["valid_action_mask"],
    )
    assert (grpo_out["advantages"][0, 0, :2] > 0).all()
    assert grpo_out["advantages"][0, 0, 2:].tolist() == [0.0, 0.0]
    assert grpo_out["advantages"][1, 0].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert (grpo_out["advantages"][:, 1] < 0).all()

    # Non-terminal shortened chunk (e.g. multi-env early chunk stop) keeps GAE
    # and critic bootstrapping intact across padded slots until an explicit done.
    nonterm_rewards = torch.zeros((2, 2, 4), dtype=torch.float32)
    nonterm_rewards[0, 0, 1] = 2.0  # env 0 terminates mid-chunk
    nonterm_rewards[1, 1, 0] = 1.0  # env 1 continues into chunk 1
    nonterm_dones = torch.zeros((3, 2, 4), dtype=torch.bool)
    nonterm_dones[1, 0, 1] = True
    nonterm_valid = torch.ones((2, 2, 4), dtype=torch.bool)
    nonterm_valid[0, :, 2:] = False
    nonterm_values = torch.zeros((3, 2, 4), dtype=torch.float32)
    nonterm_values[0, 1, 2:] = 999.0  # garbage on padded slots must be skipped
    nonterm_values[1, 1, 0] = 10.0  # next valid state for env 1 after padding

    gae_prop = calculate_adv_and_returns(
        task_type="embodied",
        adv_type="gae",
        rewards=nonterm_rewards,
        dones=nonterm_dones,
        values=torch.zeros_like(nonterm_values),
        gamma=1.0,
        gae_lambda=1.0,
        reward_type="action_level",
        valid_action_mask=nonterm_valid,
        normalize_advantages=False,
    )
    assert gae_prop["returns"][0, 0].tolist() == [2.0, 2.0, 0.0, 0.0]
    assert gae_prop["returns"][0, 1].tolist() == [1.0, 1.0, 0.0, 0.0]

    td_boot = calculate_adv_and_returns(
        task_type="embodied",
        adv_type="gae",
        rewards=nonterm_rewards,
        dones=nonterm_dones,
        values=nonterm_values,
        gamma=0.5,
        gae_lambda=0.0,
        reward_type="action_level",
        valid_action_mask=nonterm_valid,
        normalize_advantages=False,
    )
    assert td_boot["returns"][0, 0].tolist() == [0.0, 2.0, 0.0, 0.0]
    assert td_boot["returns"][0, 1].tolist() == [0.0, 5.0, 0.0, 0.0]


def test_decoupled_loss_counts_dropped_steps_as_zero_and_logs_versions():
    from rlinf.algorithms.losses import compute_decoupled_ppo_actor_loss

    # An unmasked batch weighted by add_loss_weights: every step is valid.
    old_logprobs = torch.zeros(4, 2, 3)
    old_logprobs[0] = -1.0  # behaviour weight e > 2, so these steps are dropped
    loss, metrics = compute_decoupled_ppo_actor_loss(
        logprobs=torch.zeros(4, 2, 3),
        old_logprobs=old_logprobs,
        proximal_logprobs=torch.zeros(4, 2, 3),
        advantages=torch.ones(4, 2, 3),
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        loss_mask=torch.ones(4, 2, 1, dtype=torch.bool),
        loss_mask_ratio=torch.ones(4, 2, 1),
        behave_weight_threshold=2.0,
        versions=torch.full((4, 2, 3), 3.0),
        current_version=4,
    )

    # Every step weighs the same, so a dropped step adds zero to the mean
    # instead of leaving it; a quarter of the steps are dropped.
    assert loss.item() == pytest.approx(-0.75)
    assert metrics["actor/behav_clip_fraction"] == pytest.approx(0.25)
    assert metrics["actor/average_version"].item() == pytest.approx(3.0)


def test_boolean_attention_mask_casts_only_binary_float_masks():
    # The NPU keeps its fused SDPA kernel for boolean masks; the cast must
    # accept exactly the {0, dtype-min} masks HF models build and refuse any
    # mask that encodes a real bias.
    import torch

    from rlinf.scheduler.hardware.accelerators.ascend_npu import (
        boolean_attention_mask,
    )

    causal = torch.zeros(2, 1, 4, 4, dtype=torch.bfloat16)
    causal[:, :, :, 2:] = torch.finfo(torch.bfloat16).min
    out = boolean_attention_mask(causal)
    assert out is not None and out.dtype == torch.bool
    assert torch.equal(out, causal >= 0)

    assert boolean_attention_mask(None) is None
    assert boolean_attention_mask(causal.bool()) is None
    biased = causal.clone()
    biased[0, 0, 0, 0] = -1.5
    assert boolean_attention_mask(biased) is None


def test_boolean_attention_mask_caches_per_live_tensor():
    # One mask tensor flows through every layer of a forward; the verdict is
    # cached so only the first layer pays the device sync, and an in-place
    # edit or a new tensor gets a fresh verdict.
    import gc
    import weakref

    import torch

    from rlinf.scheduler.hardware.accelerators.ascend_npu import (
        boolean_attention_mask,
    )

    mask = torch.zeros(1, 1, 3, 3, dtype=torch.float32)
    first = boolean_attention_mask(mask)
    assert boolean_attention_mask(mask) is first

    mask[0, 0, 0, 0] = -2.0  # bias now; version bump must invalidate
    assert boolean_attention_mask(mask) is None

    ephemeral = torch.zeros(1, 1, 2, 2, dtype=torch.float32)
    cached_ref = weakref.ref(boolean_attention_mask(ephemeral))
    assert cached_ref() is not None
    del ephemeral
    gc.collect()
    assert cached_ref() is None


@pytest.mark.parametrize("capturing", [False, True])
def test_npu_sdpa_mask_cast_preserves_updates_and_biases(monkeypatch, capturing):
    from rlinf.scheduler.hardware.accelerators.ascend_npu import (
        install_npu_sdpa_mask_cast,
    )

    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            is_available=lambda: True,
            is_current_stream_capturing=lambda: capturing,
        ),
        raising=False,
    )
    original = torch.nn.functional.scaled_dot_product_attention
    # Restore the public entry point when this test ends.
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", original)
    assert install_npu_sdpa_mask_cast()
    query = torch.randn(2, 4, 5, 8)
    key, value = torch.randn_like(query), torch.randn_like(query)
    mask = torch.zeros(2, 1, 5, 5)
    mask[..., 3:] = torch.finfo(mask.dtype).min
    expected = original(query, key, value, mask)
    scalar_reads = []
    original_bool = torch.Tensor.__bool__

    def record_scalar_read(tensor):
        scalar_reads.append(tensor.shape)
        return original_bool(tensor)

    with monkeypatch.context() as guard:
        guard.setattr(torch.Tensor, "__bool__", record_scalar_read)
        for _ in range(6):
            actual = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, mask
            )
    assert len(scalar_reads) == (0 if capturing else 1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # Reusing the same mask object must not retain an old conversion.
    for changed in (0.0, -0.5, 0.5):
        mask[..., 3:] = changed
        actual = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, mask
        )
        torch.testing.assert_close(
            actual, original(query, key, value, mask), rtol=0, atol=0
        )

    # Inference tensors have no version counter and cannot enter the cache.
    with torch.inference_mode():
        inference_mask = torch.zeros_like(mask)
    actual = torch.nn.functional.scaled_dot_product_attention(
        query, key, value, inference_mask
    )
    torch.testing.assert_close(
        actual, original(query, key, value, inference_mask), rtol=0, atol=0
    )

    # Finite additive masks retain a softmax distribution for an entirely
    # masked row; boolean masks instead produce zero for that row.
    for blocked_value in (torch.finfo(mask.dtype).min, -torch.inf):
        blocked_mask = torch.full_like(mask, blocked_value)
        torch.testing.assert_close(
            torch.nn.functional.scaled_dot_product_attention(
                query, key, value, blocked_mask
            ),
            original(query, key, value, blocked_mask),
            rtol=0,
            atol=0,
        )

    additive_mask = torch.zeros_like(mask, requires_grad=True)
    expected = original(query, key, value, additive_mask)
    actual = torch.nn.functional.scaled_dot_product_attention(
        query, key, value, additive_mask
    )
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), additive_mask)[0],
        torch.autograd.grad(expected.sum(), additive_mask)[0],
        rtol=0,
        atol=0,
    )


class TestComputeStalenessMetrics:
    """The pure metric function over per-trajectory records."""

    @staticmethod
    def _record(
        group_index: int,
        earliest_version: int,
        completion_version: int,
        generated_tokens: int,
        call_count: int = 1,
        cross_version_calls: int = 0,
        reward: float = 0.0,
        token_weighted: int | None = None,
    ):
        if token_weighted is None:
            token_weighted = earliest_version * generated_tokens
        return VersionedTrajectoryRecord(
            group_index=group_index,
            earliest_version=earliest_version,
            completion_version=completion_version,
            generated_tokens=generated_tokens,
            call_count=call_count,
            cross_version_calls=cross_version_calls,
            reward=reward,
            token_weighted_version_start_sum=token_weighted,
        )

    def test_metric_values_on_a_known_step(self):
        # Two groups of two trajectories each. Group 0 started on version 8
        # and finished on version 9; group 1 started and finished on 9.
        records = [
            self._record(0, 8, 9, 100, 2, 1, reward=1.0, token_weighted=800),
            self._record(0, 8, 8, 100, 1, 0, reward=1.0, token_weighted=800),
            self._record(1, 9, 9, 200, 1, 0, reward=0.0, token_weighted=1800),
            self._record(1, 9, 9, 300, 1, 0, reward=0.0, token_weighted=2700),
        ]
        metrics = compute_staleness_metrics(records, version=10)

        assert metrics["data_staleness_2/ratio"] == 0.5
        assert metrics["data_staleness_1/ratio"] == 0.5
        # Tokens: staleness 2 carries group 0's 200 tokens, staleness 1 the
        # remaining 500 of the 700 total.
        assert metrics["data_staleness_2/token_ratio"] == 200 / 700
        assert metrics["data_staleness_1/token_ratio"] == 500 / 700
        assert metrics["data_staleness/mean"] == 1.5
        assert metrics["data_staleness/max"] == 2
        assert metrics["data_staleness/token_mean"] == pytest.approx(10 - 6100 / 700)
        # Group 0 spans versions 8..9, group 1 spans nothing.
        assert metrics["version_span/mean"] == 0.5
        assert metrics["version_span/max"] == 1
        assert metrics["queue_steps/mean"] == 1.0
        assert metrics["queue_steps/max"] == 1
        # 1 cross-version call out of 5 total.
        assert metrics["cross_version_call_ratio"] == 1 / 5
        # Trajectory staleness by length quartile (all lengths distinct).
        assert metrics["data_staleness/length_q1"] == 2
        assert metrics["data_staleness/length_q2"] == 2
        assert metrics["data_staleness/length_q3"] == 1
        assert metrics["data_staleness/length_q4"] == 1
        # Group rewards: [1.0, 1.0] and [0.0, 0.0].
        assert metrics["equal_reward_group_ratio"] == 1.0
        assert metrics["zero_reward_group_ratio"] == 0.5

    def test_self_consistency(self):
        # staleness = version_span + queue_steps per group; ratio sets sum
        # to 1; token_ratio sets sum to 1.
        records = [
            self._record(0, 7, 8, 40),
            self._record(1, 8, 10, 60),
            self._record(1, 9, 9, 10),
            self._record(2, 6, 7, 25),
            self._record(3, 7, 7, 75),
        ]
        metrics = compute_staleness_metrics(records, version=11)

        assert (
            metrics["data_staleness/mean"]
            == metrics["version_span/mean"] + metrics["queue_steps/mean"]
        )
        assert sum(
            v
            for k, v in metrics.items()
            if k.startswith("data_staleness_") and k.endswith("/ratio")
        ) == pytest.approx(1.0)
        assert sum(
            v
            for k, v in metrics.items()
            if k.startswith("data_staleness_") and k.endswith("/token_ratio")
        ) == pytest.approx(1.0)
        # queue_steps is version - completion, never negative.
        assert metrics["queue_steps/mean"] >= 0
        assert metrics["queue_steps/max"] >= 0

    def test_length_quartiles(self):
        # Four trajectories with increasing token counts and decreasing
        # staleness: each quartile holds exactly one trajectory.
        records = [
            self._record(0, 10, 10, 10),
            self._record(1, 11, 11, 20),
            self._record(2, 12, 12, 30),
            self._record(3, 13, 13, 40),
        ]
        metrics = compute_staleness_metrics(records, version=15)
        assert metrics["data_staleness/length_q1"] == 5
        assert metrics["data_staleness/length_q2"] == 4
        assert metrics["data_staleness/length_q3"] == 3
        assert metrics["data_staleness/length_q4"] == 2

    def test_length_quartiles_skipped_below_four_trajectories(self):
        records = [self._record(0, 10, 10, 10) for _ in range(3)]
        metrics = compute_staleness_metrics(records, version=12)
        assert not any(k.startswith("data_staleness/length_q") for k in metrics)

    def test_empty_records_return_empty_dict(self):
        assert compute_staleness_metrics([], version=5) == {}

    def test_zero_generated_tokens_do_not_divide_by_zero(self):
        records = [self._record(0, 10, 10, 0), self._record(0, 10, 10, 0)]
        metrics = compute_staleness_metrics(records, version=12)
        assert metrics["data_staleness_2/ratio"] == 1.0
        # No tokens anywhere: no token-weighted metric is defined.
        assert "data_staleness/token_mean" not in metrics
        assert not any(k.endswith("token_ratio") for k in metrics)


class TestAggregateAgentMetrics:
    """aggregate_agent_metrics over per-group agent metric dicts."""

    def test_aggregates_each_stat_kind(self):
        aggregated = aggregate_agent_metrics(
            [
                {"__sum__/a": 1, "__max__/b": 3, "__min__/c": 2, "__mean__/d": (1, 4)},
                {"__sum__/a": 2, "__max__/b": 5, "__min__/c": 1, "__mean__/d": (2, 4)},
            ]
        )
        assert aggregated == {"a": 3, "b": 5, "c": 1, "d": 3 / 8}

    def test_drops_keys_without_a_stat_prefix(self):
        assert aggregate_agent_metrics([{"stray": 1}]) == {}

    def test_empty_list_returns_empty(self):
        assert aggregate_agent_metrics([]) == {}


class TestRewardsAllEqual:
    """rewards_all_equal over per-trajectory reward views."""

    def test_equal_rewards_are_detected(self):
        from rlinf.utils.down_sampling import rewards_all_equal

        assert rewards_all_equal([1.0, 1.0, 1.0])
        assert rewards_all_equal([0.5, 0.5])

    def test_unequal_rewards_are_kept(self):
        from rlinf.utils.down_sampling import rewards_all_equal

        assert not rewards_all_equal([1.0, 0.0])
        assert not rewards_all_equal([0.0, 0.0, 0.1])

    def test_none_or_empty_rewards_are_kept(self):
        """A None reward cannot be judged; the group is kept, not crashed."""
        from rlinf.utils.down_sampling import rewards_all_equal

        assert not rewards_all_equal(None)
        assert not rewards_all_equal([])
        assert not rewards_all_equal([1.0, None])
        assert not rewards_all_equal([None, None])


def test_pinned_offload_context_restores_after_overlapping_exits():
    from rlinf.utils.pinned_offload import pinned_offload_context

    original_to = torch.Tensor.to
    first = pinned_offload_context()
    second = pinned_offload_context()
    first_active = True
    first.__enter__()
    second.__enter__()
    try:
        patched_to = torch.Tensor.to
        assert patched_to is not original_to

        tensor = torch.ones(2)
        assert tensor.to(torch.float64).dtype == torch.float64
        torch.testing.assert_close(tensor.to(torch.zeros(2)), tensor)

        first.__exit__(None, None, None)
        first_active = False
        assert torch.Tensor.to is patched_to
    finally:
        if first_active:
            first.__exit__(None, None, None)
        second.__exit__(None, None, None)

    assert torch.Tensor.to is original_to


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "source_format", [torch.contiguous_format, torch.channels_last]
)
@pytest.mark.parametrize(
    "memory_format",
    [torch.preserve_format, torch.contiguous_format, torch.channels_last],
)
def test_pinned_offload_preserves_cuda_tensor_values_and_layout(
    dtype, source_format, memory_format
):
    from rlinf.utils.pinned_offload import pinned_offload_context

    source = torch.randn(2, 3, 8, 8, device="cuda", dtype=dtype).contiguous(
        memory_format=source_format
    )
    expected = source.to("cpu", memory_format=memory_format)
    original_to = torch.Tensor.to
    with pinned_offload_context():
        result = source.to("cpu", None, False, memory_format=memory_format)
        assert result.is_pinned()
        assert result.device.type == "cpu"
        assert result.dtype == source.dtype
        assert result.stride() == expected.stride()
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(result.to(source.device), source)
    assert torch.Tensor.to is original_to


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_pinned_offload_restores_after_cuda_copy_and_exception():
    from rlinf.utils.pinned_offload import pinned_offload_context

    source = torch.ones(2, device="cuda")
    original_to = torch.Tensor.to
    with pytest.raises(RuntimeError, match="abort offload"):
        with pinned_offload_context():
            assert source.to(device=torch.device("cpu")).is_pinned()
            raise RuntimeError("abort offload")
    assert torch.Tensor.to is original_to


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_pinned_offload_reports_allocation_failure_and_restores_patch(monkeypatch):
    from rlinf.utils.pinned_offload import pinned_offload_context

    source = torch.ones(2, device="cuda", dtype=torch.float32)
    original_to = torch.Tensor.to
    allocator_error = RuntimeError("pinned allocator exhausted")

    def fail_allocation(*args, **kwargs):
        assert kwargs["pin_memory"] is True
        raise allocator_error

    monkeypatch.setattr(torch, "empty_like", fail_allocation)
    with pytest.raises(
        RuntimeError, match="Failed to allocate pinned CPU memory"
    ) as info:
        with pinned_offload_context():
            source.to("cpu")
    assert info.value.__cause__ is allocator_error
    assert "shape=(2,)" in str(info.value)
    assert "dtype=torch.float32" in str(info.value)
    assert f"source_device={source.device}" in str(info.value)
    assert "requested_bytes=8" in str(info.value)
    assert torch.Tensor.to is original_to


@pytest.mark.parametrize("normalize", [False, True])
def test_multiturn_gae_matches_discounted_targets_in_shuffled_turn_order(normalize):
    values = torch.full((4, 6), 99.0)
    mask = torch.zeros_like(values, dtype=torch.bool)
    mask[0, 4] = mask[3, 1] = True
    mask[1, 3:5] = mask[2, 1:3] = True
    values[mask] = torch.tensor([0.4, 0.5, 0.6, 0.2, 0.3, 0.1])
    advantages, returns = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="gae_dynamic",
        rewards=torch.tensor([1.0, -0.5, 1.0, -0.5]),
        values=[row[:n] for row, n in zip(values, [5, 5, 3, 2])],
        loss_mask=[row[:n] for row, n in zip(mask, [5, 5, 3, 2])],
        idx_to_traj=[0, 1, 0, 1],
        prompt_lengths=torch.tensor([4, 3, 1, 1]),
        gamma=0.9,
        gae_lambda=0.95,
        normalize_advantages=normalize,
    )
    advantages = torch.nn.utils.rnn.pad_sequence(advantages, batch_first=True)
    returns = torch.nn.utils.rnn.pad_sequence(returns, batch_first=True)
    advantages = torch.nn.functional.pad(advantages, (0, 1))
    returns = torch.nn.functional.pad(returns, (0, 1))
    expected_advantages = torch.zeros_like(values)
    expected_returns = torch.zeros_like(values)
    episodes = [([(2, 1), (2, 2), (0, 4)], 1.0), ([(3, 1), (1, 3), (1, 4)], -0.5)]
    for actions, reward in episodes:
        gae, next_value = 0.0, 0.0
        for step in reversed(range(len(actions))):
            row, token = actions[step]
            value = values[row, token]
            terminal_reward = reward if step == len(actions) - 1 else 0.0
            delta = terminal_reward + 0.9 * next_value - value
            gae = delta + 0.9 * 0.95 * gae
            expected_advantages[row, token] = gae
            expected_returns[row, token] = gae + value
            next_value = value
    if normalize:
        valid = expected_advantages[mask]
        expected_advantages[mask] = (valid - valid.mean()) / valid.std(unbiased=False)
        torch.testing.assert_close(
            advantages[mask].mean(), torch.tensor(0.0), atol=1e-6, rtol=0
        )
        torch.testing.assert_close(
            advantages[mask].var(unbiased=False), torch.tensor(1.0)
        )
    torch.testing.assert_close(advantages, expected_advantages)
    torch.testing.assert_close(returns, expected_returns)


def test_multiturn_gae_rejects_duplicate_prompt_lengths_in_one_episode():
    with pytest.raises(ValueError, match="distinct prompt lengths"):
        calculate_adv_and_returns(
            task_type="reasoning",
            adv_type="gae_dynamic",
            rewards=torch.ones(2),
            values=list(torch.zeros(2, 3)),
            loss_mask=list(torch.tensor([[False, True, False], [False, True, False]])),
            idx_to_traj=[0, 0],
            prompt_lengths=torch.tensor([1, 1]),
            gamma=0.9,
            gae_lambda=0.95,
        )


# Multi-agent Megatron actor and critic losses on a single CPU rank.


class _TokenModel(torch.nn.Module):
    pre_process = True
    post_process = True

    def __init__(self, role="critic"):
        super().__init__()
        self.role = role
        self.weight = torch.nn.Parameter(torch.tensor(0.01))

    def forward(self, input_ids, attention_mask, position_ids, packed_seq_params):
        output = (input_ids.float() * self.weight).unsqueeze(-1)
        if self.role == "actor":
            output = output * torch.arange(8, dtype=torch.float32)
        return output


@pytest.fixture
def megatron_cpu(monkeypatch, tmp_path):
    pytest.importorskip("megatron.training")
    from megatron.core import parallel_state

    from rlinf.scheduler import Worker
    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor
    from rlinf.workers.critic.ma_megatron_critic_worker import MAMegatronCritic

    monkeypatch.setattr(Worker, "torch_device_type", "cpu")
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    torch.distributed.init_process_group(
        "gloo", init_method=(tmp_path / "megatron-group").as_uri(), rank=0, world_size=1
    )
    for name in (
        "_TENSOR_MODEL_PARALLEL_GROUP",
        "_CONTEXT_PARALLEL_GROUP",
        "_DATA_PARALLEL_GROUP",
    ):
        monkeypatch.setattr(parallel_state, name, torch.distributed.group.WORLD)
    monkeypatch.setattr(parallel_state, "get_context_parallel_rank", lambda: 0)

    def make_worker(role, valid_token_scale=False):
        worker = object.__new__(
            MAMegatronActor if role == "actor" else MAMegatronCritic
        )
        worker.cfg = OmegaConf.create(
            {
                "runner": {"task_type": "reasoning"},
                "algorithm": {
                    "loss_type": "actor",
                    "use_valid_token_scale": valid_token_scale,
                    "sampling_params": {"temperature": 1.0},
                    "early_stop_imp_ratio": None,
                },
            }
        )
        worker.cfg.actor = {"model": {"encoder_seq_length": 6}}
        worker.role_cfg = OmegaConf.create({"model": {"encoder_seq_length": 6}})
        worker.tokenizer = SimpleNamespace(eos_token_id=0)
        worker.transformer_config = SimpleNamespace(sequence_parallel=False)
        worker.return_loss = True
        worker.trains_mtp = False
        worker.torch_platform = SimpleNamespace(
            current_device=lambda: torch.device("cpu")
        )
        worker.loss_agg_func = masked_mean
        worker.calculate_entropy = False
        worker.kl_beta = 0
        worker.clip_ratio_c = None
        worker.clip_ratio_low = worker.clip_ratio_high = 0.2
        worker.lm_head_chunk_size = 0
        worker.value_clip = 0.5
        worker.num_microbatches = 1
        worker.enable_dynamic_batch_size = False
        if role == "actor":
            worker.loss_scale_fns = []
            worker.pack_traj = True
        return worker

    try:
        yield make_worker, parallel_state
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("abort", [False, True])
def test_megatron_async_checkpoint_finalizes_only_on_success(
    megatron_cpu, monkeypatch, tmp_path, abort
):
    from megatron.core.dist_checkpointing.strategies.async_utils import (
        AsyncCallsQueue,
        AsyncRequest,
    )
    from megatron.training import async_utils, global_vars

    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        MegatronCheckpointTask,
    )

    args = SimpleNamespace(async_save=True, async_strategy="mcore")
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", args)
    monkeypatch.setattr(async_utils, "_async_calls_queue", AsyncCallsQueue())

    # A rank with no local shards still participates in distributed finalization.
    tracker = tmp_path / "latest_checkpointed_iteration.txt"
    async_utils.schedule_async_save(AsyncRequest(None, (), [tracker.touch]))
    task = MegatronCheckpointTask()
    task.pending = True
    assert not tracker.exists()
    if abort:
        task.abort()
    else:
        task.close()

    assert async_utils.is_empty_async_queue()
    assert tracker.exists() is not abort


@pytest.mark.parametrize("role", ["actor", "critic"])
def test_valid_token_scaling_preserves_unsplit_gradient(
    megatron_cpu, monkeypatch, role
):
    make_worker, parallel_state = megatron_cpu
    worker = make_worker(role)
    input_ids = torch.arange(64).reshape(16, 4) % 7 + 1
    positions = torch.arange(4).expand_as(input_ids).clone()
    mask = (positions > 0) & (positions <= (torch.arange(16) % 3 + 1)[:, None])
    mask[[0, 2, 3, 15]] = False
    batch = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(mask),
        "position_ids": positions,
        "response_mask": mask,
        "loss_scales": mask.float(),
        "advantages": input_ids.float() / 7 - 0.5,
        "recomputed_logprobs": torch.zeros_like(mask, dtype=torch.float32),
        "values": torch.zeros_like(mask, dtype=torch.float32),
        "returns": torch.full_like(mask, 0.7, dtype=torch.float32),
    }
    worker.cfg.actor.model.encoder_seq_length = 4
    worker.role_cfg.model.encoder_seq_length = 4
    batch = {key: list(value) for key, value in batch.items()}
    forward = worker.get_forward_step_func()
    expected_model = _TokenModel(role)
    output, loss_func = forward(iter([copy.deepcopy(batch)]), expected_model)
    expected_loss, _ = loss_func(output)
    expected_loss.backward()
    assert expected_model.weight.grad.abs() > 0

    worker.cfg.algorithm.use_valid_token_scale = True
    dp_size, micro_batch_size = 4, 2
    worker.num_microbatches = len(input_ids) // dp_size // micro_batch_size
    monkeypatch.setattr(parallel_state, "get_data_parallel_world_size", lambda: dp_size)
    loss_ctx = worker._build_microbatch_loss_context(
        batch, num_microbatches=worker.num_microbatches, forward_only=False
    )
    forward = worker.get_forward_step_func(loss_ctx)
    model = _TokenModel(role)
    for rank_rows in torch.chunk(torch.arange(len(input_ids)), dp_size):
        for rows in rank_rows.split(micro_batch_size):
            microbatch = {
                key: [value[i] for i in rows.tolist()] for key, value in batch.items()
            }
            output, loss_func = forward(iter([microbatch]), model)
            loss, _ = loss_func(output)
            assert loss.requires_grad and torch.isfinite(loss)
            # Megatron averages microbatch losses and then DP gradients.
            (loss / worker.num_microbatches / dp_size).backward()
    torch.testing.assert_close(
        model.weight.grad, expected_model.weight.grad, rtol=1e-5, atol=1e-7
    )


def test_critic_packing_preserves_values_loss_and_optimizer_update(megatron_cpu):
    make_worker, _ = megatron_cpu
    worker = make_worker("critic", valid_token_scale=True)
    result = DynamicRolloutResult(
        num_sequence=3,
        group_size=2,
        idx_to_traj=[0, 0, 1],
        input_ids=[[10, 11, 12], [10, 11, 12, 50, 51, 13], [20, 21, 22]],
        prompt_lengths=[1, 5, 1],
        response_lengths=[2, 1, 2],
        is_end=[False, True, True],
        rewards=[1.0, 1.0, 0.0],
        values=torch.tensor(
            [[0, 0.2, 0.3, 0, 0, 0], [0, 0, 0, 0, 0, 0.4], [0, 0.1, 0.2, 0, 0, 0]]
        ),
        returns=torch.tensor(
            [[0, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0]],
            dtype=torch.float32,
        ),
    )
    result.values = [
        row[: len(ids)] for row, ids in zip(result.values, result.input_ids)
    ]
    result.returns = [
        row[: len(ids)] for row, ids in zip(result.returns, result.input_ids)
    ]
    batch = result.to_actor_batch()
    frozen = copy.deepcopy(batch)
    outcomes = []
    for pack in (False, True):
        minibatch = copy.deepcopy(batch)
        if pack:
            minibatch = DynamicRolloutResult.pack_traj_batch({}, minibatch)
        assert len(minibatch["input_ids"]) == (2 if pack else 3)
        mask = minibatch["response_mask"]
        model = _TokenModel()
        loss_ctx = worker._build_microbatch_loss_context(
            minibatch, num_microbatches=worker.num_microbatches, forward_only=False
        )
        forward = worker.get_forward_step_func(loss_ctx)
        worker.return_loss = False
        output, collect = forward(iter([minibatch]), model)
        values = collect(output)
        expected_values = [
            torch.nn.functional.pad(row.float()[:-1] * model.weight, (1, 0)) * m
            for row, m in zip(minibatch["input_ids"], mask)
        ]
        torch.testing.assert_close(values, expected_values)

        worker.return_loss = True
        output, loss_func = forward(iter([minibatch]), model)
        loss, _ = loss_func(output)
        loss.backward()
        assert torch.isfinite(model.weight.grad) and model.weight.grad.abs() > 0
        torch.optim.SGD(model.parameters(), lr=0.01).step()
        outcomes.append(
            (
                torch.cat([row[m] for row, m in zip(values, mask)]).detach(),
                loss.detach(),
                model.weight.detach(),
            )
        )
    for unpacked, packed in zip(*outcomes, strict=True):
        torch.testing.assert_close(unpacked, packed)
    for key in ("values", "returns"):
        torch.testing.assert_close(batch[key], frozen[key])


def test_pinned_offload_skips_pinning_for_musa_tensors(monkeypatch):
    from rlinf.utils.pinned_offload import pinned_offload_context

    class _MusaDeviceTensor(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="musa")

    def forbid_pinned_alloc(*args, **kwargs):
        raise AssertionError("MUSA offload must not allocate pinned host memory")

    monkeypatch.setattr(torch, "empty_like", forbid_pinned_alloc)
    source = torch.ones(2, dtype=torch.float32).as_subclass(_MusaDeviceTensor)
    with pinned_offload_context():
        result = source.to("cpu")
    assert not result.is_pinned()
    torch.testing.assert_close(result.as_subclass(torch.Tensor), torch.ones(2))


def _balance_groups_process(rank, counts, num_groups, init_file):
    world_size = len(counts) * num_groups
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=45),
    )
    try:
        dp_group = dist.group.WORLD
        if num_groups > 1:
            groups = [
                dist.new_group(list(range(i, world_size, num_groups)))
                for i in range(num_groups)
            ]
            dp_group = groups[rank % num_groups]
        dp_rank = dist.get_rank(dp_group)
        total = sum(counts)
        first_identity = (rank % num_groups) * total
        start = first_identity + sum(counts[:dp_rank])
        results = []
        for i in range(counts[dp_rank]):
            identity = start + i
            length = 11 + identity * 7
            results.append(
                DynamicRolloutResult(
                    num_sequence=2,
                    group_size=2,
                    idx_to_traj=[0, 1],
                    input_ids=[[identity] * length, [identity] * (length + 1)],
                    prompt_lengths=[3, 3],
                    response_lengths=[length - 3, length - 2],
                    is_end=[True, True],
                    rewards=[float(identity), -float(identity)],
                    rollout_logprobs=[[-0.5] * (length - 3), [-0.25] * (length - 2)],
                    group_id=identity,
                    task_name="searchr1",
                    version_start=[identity + 1, identity + 2],
                    version_end=[identity + 2, identity + 2],
                    extra_fields_group={"identity": identity},
                    extra_fields_train={"idx_to_sub_traj": [0, 0]},
                )
            )
        snapshots = copy.deepcopy(results)
        output = balance_rollout_groups(results, dp_group)
        assert len(output) == total // len(counts)
        local = {res.extra_fields_group["identity"]: res for res in results}
        for result in output:
            identity = result.extra_fields_group["identity"]
            if identity in local:
                assert result is local[identity]
            length = 11 + identity * 7
            assert result.group_id == identity
            assert result.task_name == "searchr1"
            assert result.version_start == [identity + 1, identity + 2]
            assert result.version_end == [identity + 2, identity + 2]
            metadata = result.group_metadata()
            assert metadata.earliest_version == identity + 1
            assert metadata.completion_version == identity + 2
            assert result.idx_to_traj == [0, 1]
            assert result.input_ids == [[identity] * length, [identity] * (length + 1)]
            assert result.rewards == [float(identity), -float(identity)]
            assert result.rollout_logprobs == [
                [-0.5] * (length - 3),
                [-0.25] * (length - 2),
            ]
            assert result.extra_fields_train == {"idx_to_sub_traj": [0, 0]}
        assert results == snapshots
        identities = [None] * len(counts)
        dist.all_gather_object(
            identities,
            [res.extra_fields_group["identity"] for res in output],
            group=dp_group,
        )
        assert sorted(sum(identities, [])) == list(
            range(first_identity, first_identity + total)
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("counts", "num_groups"),
    [
        pytest.param((2,), 1, id="dp1"),
        pytest.param((2, 2), 1, id="dp2"),
        pytest.param((2, 2, 2, 2), 1, id="dp4"),
        pytest.param((1, 3), 1, id="dp2-uneven-increasing"),
        pytest.param((3, 1), 1, id="dp2-uneven-decreasing"),
        pytest.param((0, 4), 1, id="dp2-empty-first"),
        pytest.param((4, 0), 1, id="dp2-empty-last"),
        pytest.param((1, 2, 0, 5), 1, id="dp4-uneven-empty-middle"),
        pytest.param((0, 0, 0, 8), 1, id="dp4-single-source"),
        pytest.param((5, 0, 2, 1), 1, id="dp4-uneven-decreasing"),
        pytest.param((1, 3), 2, id="dp2-interleaved-subgroups"),
    ],
)
def test_balance_complete_rollout_groups(tmp_path, counts, num_groups):
    _spawn_with_timeout(
        _balance_groups_process,
        args=(counts, num_groups, str(tmp_path / "rendezvous")),
        nprocs=len(counts) * num_groups,
    )


def _balance_groups_chunked_process(rank, counts, num_groups, chunk_bytes, init_file):
    world_size = len(counts) * num_groups
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=45),
    )
    try:
        dp_group = dist.group.WORLD
        if num_groups > 1:
            groups = [
                dist.new_group(list(range(i, world_size, num_groups)))
                for i in range(num_groups)
            ]
            dp_group = groups[rank % num_groups]
        dp_rank = dist.get_rank(dp_group)
        total = sum(counts)
        first_identity = (rank % num_groups) * total
        start = first_identity + sum(counts[:dp_rank])
        results = []
        for i in range(counts[dp_rank]):
            identity = start + i
            length = 11 + identity * 7
            results.append(
                DynamicRolloutResult(
                    num_sequence=2,
                    group_size=2,
                    idx_to_traj=[0, 1],
                    input_ids=[[identity] * length, [identity] * (length + 1)],
                    prompt_lengths=[3, 3],
                    response_lengths=[length - 3, length - 2],
                    is_end=[True, True],
                    rewards=[float(identity), -float(identity)],
                    rollout_logprobs=[
                        [-0.5] * (length - 3),
                        [-0.25] * (length - 2),
                    ],
                    group_id=identity,
                    task_name="osworld",
                    extra_fields_group={"identity": identity},
                    extra_fields_train={
                        "pixel_values": [
                            torch.full((4, 8), float(identity)),
                            torch.full((2, 8), float(identity) + 0.5),
                        ]
                    },
                )
            )
        output = balance_rollout_groups(results, dp_group, chunk_bytes=chunk_bytes)
        assert len(output) == total // len(counts)
        for result in output:
            identity = result.extra_fields_group["identity"]
            pvs = result.extra_fields_train["pixel_values"]
            assert len(pvs) == 2
            torch.testing.assert_close(pvs[0], torch.full((4, 8), float(identity)))
            torch.testing.assert_close(
                pvs[1], torch.full((2, 8), float(identity) + 0.5)
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("counts", "num_groups"),
    [
        pytest.param((2, 2), 1, id="dp2-chunked"),
        pytest.param((1, 2, 0, 5), 1, id="dp4-uneven-empty-middle-chunked"),
        pytest.param((0, 0, 0, 8), 1, id="dp4-single-source-chunked"),
        pytest.param((1, 3), 2, id="dp2-interleaved-subgroups-chunked"),
    ],
)
def test_balance_complete_rollout_groups_chunked(tmp_path, counts, num_groups):
    _spawn_with_timeout(
        _balance_groups_chunked_process,
        args=(counts, num_groups, 128, str(tmp_path / "rendezvous")),
        nprocs=len(counts) * num_groups,
    )


def test_balance_complete_rollout_groups_rejects_nonpositive_chunk_bytes():
    with pytest.raises(ValueError, match="chunk_bytes must be positive"):
        balance_rollout_groups([], None, chunk_bytes=0)
    with pytest.raises(ValueError, match="chunk_bytes must be positive"):
        balance_rollout_groups([], None, chunk_bytes=-1)


def test_collate_vision_tensors_and_load_multimodal_processor(monkeypatch):
    from transformers import AutoProcessor

    from rlinf.utils.multimodal import collate_vision_tensors, load_multimodal_processor

    # Text-only mm_token_type_ids and None rows produce an empty vision dict.
    assert (
        collate_vision_tensors(
            [
                {"mm_token_type_ids": torch.tensor([0, 0, 0], dtype=torch.uint8)},
                None,
            ],
            "cpu",
            require_paired_grids=True,
        )
        == {}
    )

    # Image, video, and sequence-of-tensors entries concatenate in row order.
    mixed = collate_vision_tensors(
        [
            {
                "mm_token_type_ids": torch.tensor([0, 1], dtype=torch.uint8),
                "pixel_values": [torch.ones(1, 3), torch.full((2, 3), 2.0)],
                "image_grid_thw": [
                    torch.tensor([[1, 2, 2]]),
                    torch.tensor([[1, 2, 4]]),
                ],
            },
            {
                "mm_token_type_ids": torch.tensor([2, 2], dtype=torch.uint8),
                "pixel_values_videos": torch.full((2, 3), 3.0),
                "video_grid_thw": torch.tensor([[2, 2, 2]]),
            },
        ],
        "cpu",
        require_paired_grids=True,
    )
    assert "mm_token_type_ids" not in mixed
    assert mixed["pixel_values"].shape == (3, 3)
    assert mixed["image_grid_thw"].tolist() == [[1, 2, 2], [1, 2, 4]]
    assert mixed["pixel_values_videos"].shape == (2, 3)
    assert mixed["video_grid_thw"].tolist() == [[2, 2, 2]]

    # Default require_paired_grids=False keeps non-grid VLMs working (e.g. FSDP LLaVA).
    no_grid = collate_vision_tensors([{"pixel_values": torch.ones(2, 3)}], "cpu")
    assert no_grid["pixel_values"].shape == (2, 3)

    # require_paired_grids=True rejects unpaired image or video grid keys.
    with pytest.raises(ValueError, match="pixel_values and image_grid_thw together"):
        collate_vision_tensors(
            [{"pixel_values": torch.ones(1, 3)}], "cpu", require_paired_grids=True
        )
    with pytest.raises(
        ValueError, match="pixel_values_videos and video_grid_thw together"
    ):
        collate_vision_tensors(
            [{"pixel_values_videos": torch.ones(1, 3)}],
            "cpu",
            require_paired_grids=True,
        )

    calls: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        AutoProcessor,
        "from_pretrained",
        lambda path, *, trust_remote_code=True: (
            calls.append((path, trust_remote_code)) or (path, trust_remote_code)
        ),
    )
    assert load_multimodal_processor(
        OmegaConf.create(
            {
                "actor": {
                    "model": {"model_path": "/m1", "trust_remote_code": False},
                    "tokenizer": {"tokenizer_model": "/m2"},
                },
                "rollout": {"model": {"model_path": "/m3"}},
            }
        )
    ) == ("/m1", False)
    assert load_multimodal_processor(
        OmegaConf.create(
            {
                "actor": {"tokenizer": {"tokenizer_model": "/m2"}},
                "rollout": {"model": {"model_path": "/m3"}},
            }
        )
    ) == ("/m2", True)
    assert load_multimodal_processor(
        OmegaConf.create({"rollout": {"model": {"model_path": "/m3"}}})
    ) == ("/m3", True)
    with pytest.raises(ValueError, match="Cannot load multimodal AutoProcessor"):
        load_multimodal_processor(OmegaConf.create({}))


def _source_weights_process(rank, redistribute, init_file):
    import torch

    from rlinf.algorithms.loss_scales import restore_source_dp_normalization

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        sources = (
            ([0, 0, 1] if rank == 0 else [0]) if redistribute else [rank] * (3, 1)[rank]
        )
        batch = {
            "extra:source_dp": torch.tensor(sources),
            "advantages": [torch.ones(i + 1) for i in range(len(sources))],
        }
        restore_source_dp_normalization(
            batch, {"folding_scale": ["group_level"]}, dist.group.WORLD, "cpu"
        )
        expected = (
            ([1.0, 1.0, 1.0 / 3] if rank == 0 else [3.0])
            if redistribute
            else [1.0] * len(sources)
        )
        for row, value in zip(batch["advantages"], expected, strict=True):
            torch.testing.assert_close(row, torch.full_like(row, value))
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
@pytest.mark.parametrize("redistribute", [False, True])
def test_source_dp_loss_weights_survive_uneven_redistribution(tmp_path, redistribute):
    _spawn_with_timeout(
        _source_weights_process,
        args=(redistribute, str(tmp_path / "rendezvous")),
        nprocs=2,
    )


@pytest.mark.parametrize("normalize", [False, True])
def test_critic_targets_are_fixed_real_length_rows(megatron_cpu, normalize):
    make_worker, _ = megatron_cpu
    worker = make_worker("critic")
    worker.cfg.algorithm.update(
        {
            "adv_type": "gae_dynamic",
            "group_size": 1,
            "gamma": 0.9,
            "gae_lambda": 0.95,
            "normalize_advantages": normalize,
        }
    )
    batch = {
        "values": [
            torch.tensor([0.0, 0.2, 0.3]),
            torch.tensor([0.0, 0.0, 0.0, 0.0, 0.4]),
        ],
        "response_mask": [
            torch.tensor([False, True, True]),
            torch.tensor([False, False, False, False, True]),
        ],
        "rewards": torch.ones(2),
        "idx_to_traj": [0, 0],
        "prompt_lengths": torch.tensor([1, 4]),
    }
    worker.compute_advantages_and_returns(batch)
    frozen = copy.deepcopy(batch)
    assert list(map(len, batch["advantages"])) == [3, 5]
    for target in ("advantages", "returns"):
        for row, mask in zip(batch[target], batch["response_mask"]):
            assert torch.count_nonzero(row[~mask]) == 0
    for row in batch["values"]:
        row.add_(10)
    worker.compute_advantages_and_returns(batch)
    for target in ("advantages", "returns"):
        torch.testing.assert_close(batch[target], frozen[target])


def test_megatron_actor_forwards_extra_fields_and_algorithm_cfg(megatron_cpu):
    from rlinf.algorithms.registry import ADV_REGISTRY, register_advantage

    make_worker, _ = megatron_cpu
    worker = make_worker("actor")
    worker.cfg.critic = {"use_critic_model": False}
    worker.cfg.algorithm.update(
        {
            "adv_type": "test_megatron_custom_dynamic",
            "group_size": 2,
            "step_advantage_w": 0.5,
        }
    )
    worker.kl_penalty_type = "low_var_kl"
    worker._timer_metrics = {}

    captured = {}

    @register_advantage("test_megatron_custom_dynamic", dynamic=True)
    def _custom_adv(
        rewards,
        loss_mask,
        extra_fields,
        prompt_lengths,
        is_end,
        algorithm_cfg,
        **kwargs,
    ):
        captured["anchor_state_id"] = extra_fields["anchor_state_id"].cpu()
        captured["prompt_lengths"] = prompt_lengths.cpu()
        captured["is_end"] = is_end.cpu()
        captured["step_advantage_w"] = algorithm_cfg["step_advantage_w"]
        weight = algorithm_cfg["step_advantage_w"]
        anchors = extra_fields["anchor_state_id"].to(rewards.dtype)
        return [
            mask.to(rewards.dtype) * (reward + weight * anchor)
            for mask, reward, anchor in zip(loss_mask, rewards, anchors)
        ], None

    batch = {
        "input_ids": [torch.tensor([1, 2, 3]), torch.tensor([1, 2, 3, 4])],
        "response_mask": [
            torch.tensor([False, True, True]),
            torch.tensor([False, False, True, True]),
        ],
        "rollout_logprobs": [
            torch.tensor([0.0, -0.5, -0.5]),
            torch.tensor([0.0, 0.0, -0.25, -0.25]),
        ],
        "rewards": torch.tensor([1.0, 2.0]),
        "idx_to_traj": [0, 1],
        "prompt_lengths": torch.tensor([1, 2], dtype=torch.int32),
        "is_end": torch.tensor([False, True]),
        "extra:anchor_state_id": torch.tensor([2, 6], dtype=torch.int64),
    }
    try:
        batch = worker.compute_advantages_and_returns(batch)
        torch.testing.assert_close(
            captured["anchor_state_id"], torch.tensor([2, 6], dtype=torch.int64)
        )
        torch.testing.assert_close(
            captured["prompt_lengths"], torch.tensor([1, 2], dtype=torch.int32)
        )
        torch.testing.assert_close(captured["is_end"], torch.tensor([False, True]))
        assert captured["step_advantage_w"] == 0.5
        torch.testing.assert_close(
            batch["advantages"][0], torch.tensor([0.0, 2.0, 2.0])
        )
        torch.testing.assert_close(
            batch["advantages"][1], torch.tensor([0.0, 0.0, 5.0, 5.0])
        )
    finally:
        ADV_REGISTRY.pop("test_megatron_custom_dynamic", None)


@pytest.mark.parametrize(
    "folding_scale,with_sources",
    [
        (["group_level"], False),
        ([], False),
        ([], True),
    ],
)
def test_source_dp_normalization_preserves_unredistributed_weights(
    folding_scale, with_sources
):
    from rlinf.algorithms.loss_scales import restore_source_dp_normalization

    rows = [
        torch.tensor([0.0, 2.0], requires_grad=True),
        torch.tensor([0.0, -3.0, 4.0], requires_grad=True),
    ]
    batch = {"advantages": rows}
    if with_sources:
        batch["extra:source_dp"] = torch.tensor([0, 0])
    expected = [row.detach().clone() for row in rows]
    # A local batch needs no process group or collective to retain its weights.
    restore_source_dp_normalization(
        batch, {"folding_scale": folding_scale}, None, "cpu"
    )
    assert batch["advantages"] is rows
    torch.testing.assert_close(batch["advantages"], expected)
    sum(row.sum() for row in batch["advantages"]).backward()
    for row in rows:
        torch.testing.assert_close(row.grad, torch.ones_like(row))


def _empty_rollout_metrics_process(rank, empty_rank, init_file):
    from rlinf.scheduler import Worker
    from rlinf.utils.distributed import compute_unified_rollout_metrics

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    Worker.torch_platform = torch.cpu
    try:
        empty = rank == empty_rank
        batch = {
            "advantages": [] if empty else [torch.tensor([0.0, 2.0, 4.0])],
            "response_mask": [] if empty else [torch.tensor([False, True, True])],
            "prompt_lengths": torch.tensor([] if empty else [1], dtype=torch.int32),
            "response_lengths": torch.tensor([] if empty else [2], dtype=torch.int32),
            "rewards": torch.tensor([] if empty else [1.0]),
            "is_end": torch.tensor([] if empty else [True], dtype=torch.bool),
            "idx_to_traj": [] if empty else [0],
        }
        metrics, prompts, responses = compute_unified_rollout_metrics(
            batch, data_parallel_group=dist.group.WORLD
        )
        assert metrics["total_num_sequence"] == 1
        assert metrics["reward_scores_traj"] == 1.0
        assert metrics["advantages_mean"] == 3.0
        assert metrics["advantages_min"] == 2.0
        assert metrics["advantages_max"] == 4.0
        assert metrics["max_total_length"] == 3
        assert prompts.tolist() == [1]
        assert responses.tolist() == [2]
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
@pytest.mark.parametrize("empty_rank", [0, 1])
def test_dynamic_rollout_metrics_allow_empty_dp_rank(tmp_path, empty_rank):
    _spawn_with_timeout(
        _empty_rollout_metrics_process,
        args=(empty_rank, str(tmp_path / "empty-metrics")),
        nprocs=2,
    )


def _empty_static_rollout_metrics_process(rank, empty_rank, init_file):
    from rlinf.data.schema.reasoning_results import RolloutResult
    from rlinf.scheduler import Worker
    from rlinf.utils.distributed import compute_rollout_metrics

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    Worker.torch_platform = torch.cpu
    Worker.torch_device_type = "cpu"
    try:
        max_prompt_len = 4
        training_seq_len = 8
        response_len = training_seq_len - max_prompt_len
        empty_result = RolloutResult(
            num_sequence=2,
            group_size=2,
            prompt_lengths=[],
            prompt_ids=[],
            response_lengths=[],
            response_ids=[],
            is_end=[],
            rewards=torch.zeros(0, dtype=torch.float32),
            advantages=torch.zeros(0, dtype=torch.float32),
            values=torch.zeros(0, dtype=torch.float32),
        )
        empty_batch = RolloutResult.merge_batches(
            [
                empty_result.to_actor_batch(max_prompt_len, training_seq_len, 0),
                empty_result.to_actor_batch(max_prompt_len, training_seq_len, 0),
            ]
        )
        assert empty_batch["response_mask"].shape == (0, training_seq_len)
        assert empty_batch["advantages"].shape == (0, response_len)
        assert empty_batch["values"].shape == (0, response_len)

        if rank == empty_rank:
            batch = empty_batch
        else:
            non_empty = RolloutResult(
                num_sequence=2,
                group_size=2,
                prompt_lengths=[2, 3],
                prompt_ids=[[1, 2], [1, 2, 3]],
                response_lengths=[2, 3],
                response_ids=[[4, 5], [4, 5, 6]],
                is_end=[True, False],
                rewards=torch.tensor([1.0, 3.0]),
                advantages=torch.tensor(
                    [[1.0, 3.0, 0.0, 0.0], [-1.0, 2.0, 5.0, 0.0]],
                    dtype=torch.float32,
                ),
                values=torch.tensor(
                    [[0.5, 1.5, 0.0, 0.0], [2.5, 3.5, 4.5, 0.0]],
                    dtype=torch.float32,
                ),
            )
            batch = non_empty.to_actor_batch(max_prompt_len, training_seq_len, 0)

        metrics, prompts, responses = compute_rollout_metrics(
            batch, max_prompt_len, response_len, dist.group.WORLD
        )
        assert metrics["total_num_sequence"] == 2
        assert metrics["reward_scores"] == pytest.approx(2.0)
        assert metrics["advantages_mean"] == pytest.approx(2.0)
        assert metrics["advantages_min"] == pytest.approx(-1.0)
        assert metrics["advantages_max"] == pytest.approx(5.0)
        assert metrics["values_mean"] == pytest.approx(2.5)
        assert metrics["values_min"] == pytest.approx(0.5)
        assert metrics["values_max"] == pytest.approx(4.5)
        assert prompts.tolist() == [2, 3]
        assert responses.tolist() == [2, 3]

        all_empty_metrics, all_empty_prompts, all_empty_responses = (
            compute_rollout_metrics(
                empty_batch, max_prompt_len, response_len, dist.group.WORLD
            )
        )
        assert all_empty_metrics["total_num_sequence"] == 0
        assert all_empty_metrics["advantages_mean"] == 0.0
        assert all_empty_metrics["advantages_min"] == 0.0
        assert all_empty_metrics["advantages_max"] == 0.0
        assert all_empty_metrics["values_mean"] == 0.0
        assert all_empty_prompts.numel() == 0
        assert all_empty_responses.numel() == 0
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
@pytest.mark.parametrize("empty_rank", [0, 1])
def test_rollout_metrics_allow_empty_dp_rank(tmp_path, empty_rank):
    _spawn_with_timeout(
        _empty_static_rollout_metrics_process,
        args=(empty_rank, str(tmp_path / "empty-static-metrics")),
        nprocs=2,
    )


class TestMegatronModelConfig:
    @pytest.fixture(autouse=True)
    def model_config_dependencies(self):
        pytest.importorskip("megatron.training")
        pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")

    @pytest.mark.parametrize(
        "load_mtp,sglang_options,accepted",
        [
            (None, {}, True),
            (True, {}, True),
            (False, {}, True),
            (True, {"speculative_algorithm": None}, True),
            (
                False,
                {
                    "speculative_algorithm": "NEXTN",
                    "speculative_draft_model_path": "/old/checkpoint",
                },
                False,
            ),
            (
                True,
                {
                    "speculative_algorithm": "STANDALONE",
                },
                False,
            ),
            (False, {"speculative_algorithm": "NEXTN"}, True),
            (False, {"speculative_algorithm": ""}, True),
            (False, {"speculative_algorithm": "NONE"}, True),
            (False, {"speculative_algorithm": " nextn "}, True),
            (True, {"speculative_algorithm": "NONE"}, True),
            (
                False,
                {
                    "speculative_algorithm": "EAGLE",
                    "speculative_draft_model_path": "/unused/checkpoint",
                },
                True,
            ),
            (
                False,
                {"speculative_draft_model_path": "/unused/checkpoint"},
                False,
            ),
            (False, {"speculative_algorithm": "STANDALONE"}, False),
            (False, {"speculative_algorithm": 123}, False),
            (
                False,
                {
                    "speculative_algorithm": "STANDALONE",
                    "speculative_draft_model_path": "/external/draft",
                },
                False,
            ),
            (
                True,
                {
                    "speculative_algorithm": "eagle",
                    "speculative_num_steps": 3,
                    "speculative_num_draft_tokens": 8,
                    "speculative_eagle_topk": 2,
                },
                True,
            ),
            (True, {"speculative_draft_model_path": "/compatible/draft"}, False),
            (
                True,
                {
                    "mamba_scheduler_strategy": "extra_buffer",
                    "disable_radix_cache": False,
                },
                True,
            ),
            (True, {"mamba_scheduler_strategy": "extra_buffer"}, True),
            (True, {"disable_radix_cache": False}, True),
            (False, {"disable_radix_cache": False}, True),
            ("false", {}, False),
        ],
    )
    def test_qwen35_mtp_loading_needs_only_one_switch(
        self, load_mtp, sglang_options, accepted
    ):
        from omegaconf import OmegaConf

        from rlinf.config import validate_megatron_cfg, validate_rollout_cfg

        actor = OmegaConf.create(
            {
                "training_backend": "megatron",
                "megatron": {"mbridge": True, "use_hf_ckpt": True},
                "optim": {},
                "lr_sched": {},
                "model": {
                    "model_type": "qwen3_5",
                    "tensor_model_parallel_size": 2,
                    "precision": "bf16",
                    "activation": "swiglu",
                    "normalization": "rmsnorm",
                },
            }
        )
        if load_mtp is not None:
            actor.model.load_mtp = load_mtp
        rollout = OmegaConf.create(
            {
                "model": {"model_type": "qwen3_5", "model_path": "/unused/checkpoint"},
                "sglang": sglang_options,
                "vllm": {},
                "enforce_eager": False,
                "tensor_parallel_size": 4,
                "return_logprobs": True,
            }
        )
        if accepted:
            validate_megatron_cfg(actor)
            original_actor = OmegaConf.to_container(actor, resolve=True)
            result = validate_rollout_cfg(rollout, OmegaConf.create({}), actor)
            assert OmegaConf.to_container(actor, resolve=True) == original_actor
            assert result.sync_mtp is (load_mtp is True)
            raw_algo = sglang_options.get("speculative_algorithm")
            norm_algo = (
                None
                if raw_algo is None or str(raw_algo).strip().upper() in ("", "NONE")
                else str(raw_algo).strip().upper()
            )
            for name, value in sglang_options.items():
                if value is None:
                    continue
                if name == "speculative_algorithm" and (
                    load_mtp is True and norm_algo is None
                ):
                    assert result.sglang[name] == "NEXTN"
                elif name == "speculative_algorithm" and value != str(value).strip():
                    assert result.sglang[name] == norm_algo
                else:
                    assert result.sglang[name] == value
            assert actor.model.load_mtp is (load_mtp is True)
            assert actor.model.mtp_loss_scaling_factor == 0.1
            if load_mtp is True or norm_algo is not None:
                assert result.sglang.speculative_algorithm.upper() in ("NEXTN", "EAGLE")
                assert result.sglang.speculative_draft_model_path == sglang_options.get(
                    "speculative_draft_model_path", rollout.model.model_path
                )
                assert result.sglang.disable_radix_cache is sglang_options.get(
                    "disable_radix_cache",
                    sglang_options.get("mamba_scheduler_strategy", "no_buffer")
                    == "no_buffer",
                )
            else:
                assert "speculative_draft_model_path" not in result.sglang
                if "speculative_algorithm" not in sglang_options:
                    assert "speculative_algorithm" not in result.sglang
                if "disable_radix_cache" not in sglang_options:
                    assert "disable_radix_cache" not in result.sglang
            normalized = OmegaConf.to_container(result, resolve=True)
            validate_rollout_cfg(result, OmegaConf.create({}), actor)
            assert OmegaConf.to_container(result, resolve=True) == normalized
        else:
            algo = sglang_options.get("speculative_algorithm")
            draft_path = sglang_options.get("speculative_draft_model_path")
            bad_algo = algo is not None and not (
                isinstance(algo, str) and algo.upper() in ("NEXTN", "EAGLE")
            )
            error = (
                "NEXTN or its EAGLE alias"
                if bad_algo and draft_path in (None, rollout.model.model_path)
                else "speculative_algorithm|load_mtp|external draft"
            )
            with pytest.raises(AssertionError, match=error):
                validate_megatron_cfg(actor)
                validate_rollout_cfg(rollout, OmegaConf.create({}), actor)

    @pytest.mark.cpu_only
    @pytest.mark.placement
    @pytest.mark.parametrize("backend", ["sglang", "vllm"])
    @pytest.mark.parametrize("actor_present", [False, True])
    @pytest.mark.parametrize("rollout_path", ["explicit", "missing", "null"])
    def test_reasoning_eval_ignores_inherited_actor_training_options(
        self, actor_present, rollout_path, backend
    ):
        from rlinf.config import validate_cfg

        cfg = OmegaConf.create(
            {
                "runner": {"task_type": "reasoning_eval", "seq_length": 128},
                "data": {"max_prompt_length": 32},
                "cluster": {"num_nodes": 1, "component_placement": {}},
                "algorithm": {},
                "rollout": {
                    "model": {"model_type": "qwen3_5"},
                    "return_logprobs": True,
                    "rollout_backend": backend,
                    "vllm": {},
                    "sglang": {},
                },
            }
        )
        if actor_present:
            cfg.actor = {
                "training_backend": "megatron",
                "model": {
                    "model_type": "qwen2.5",
                    "model_path": "/inherited/checkpoint",
                    "load_mtp": True,
                },
            }
        if rollout_path == "explicit":
            cfg.rollout.model.model_path = "/evaluation/checkpoint"
        elif rollout_path == "null":
            cfg.rollout.model.model_path = None
        if not actor_present and rollout_path != "explicit":
            with pytest.raises(AssertionError, match="model_path"):
                validate_cfg(cfg)
            return
        original_actor = (
            OmegaConf.to_container(cfg.get("actor")) if actor_present else None
        )
        result = validate_cfg(cfg)
        assert result.rollout.model.model_path == (
            "/evaluation/checkpoint"
            if rollout_path == "explicit"
            else "/inherited/checkpoint"
        )
        assert result.rollout.sync_mtp is False
        assert "speculative_algorithm" not in result.rollout.sglang
        if actor_present:
            assert OmegaConf.to_container(result.actor) == original_actor

    @pytest.mark.cpu_only
    @pytest.mark.placement
    @pytest.mark.parametrize("task", ["sft", "reasoning"])
    @pytest.mark.parametrize("explicit_null", [False, True])
    def test_missing_megatron_model_path_fails_before_hf_loading(
        self, task, explicit_null, monkeypatch
    ):
        from transformers import AutoConfig

        from rlinf.config import validate_cfg

        def unexpected_load(*args, **kwargs):
            pytest.fail("AutoConfig must not load a missing checkpoint path")

        monkeypatch.setattr(AutoConfig, "from_pretrained", unexpected_load)
        cfg = OmegaConf.create(
            {
                "runner": {"task_type": task},
                "cluster": {"num_nodes": 1, "component_placement": {}},
                "actor": {"training_backend": "megatron", "model": {}},
                "rollout": {"model": {}},
            }
        )
        if explicit_null:
            cfg.actor.model.model_path = None
            cfg.rollout.model.model_path = None
        field = "actor" if task == "sft" else "rollout"
        with pytest.raises(
            ValueError, match=field + r"\.model\.model_path must be specified"
        ):
            validate_cfg(cfg)

    @pytest.mark.parametrize(
        "model_type,hf_class,architecture",
        [
            ("qwen3_5", "Qwen3_5Config", "Qwen3_5ForConditionalGeneration"),
            ("qwen3_vl", "Qwen3VLConfig", "Qwen3VLForConditionalGeneration"),
            ("qwen3_vl_moe", "Qwen3VLMoeConfig", "Qwen3VLMoeForConditionalGeneration"),
            ("qwen3", "Qwen3Config", "Qwen3ForCausalLM"),
        ],
    )
    @pytest.mark.parametrize("bias", [False, True])
    @pytest.mark.parametrize(
        "rope_type,expected", [("default", 7.0), ("linear", 2.0), ("mrope", None)]
    )
    def test_language_config_bias_and_rope(
        self, model_type, hf_class, architecture, bias, rope_type, expected
    ):
        import transformers

        from rlinf.config import validate_model_cfg_by_hf_config

        options = (
            {} if model_type == "qwen3" else {"text_config": {"intermediate_size": 128}}
        )
        hf = getattr(transformers, hf_class)(architectures=[architecture], **options)
        text = hf if model_type == "qwen3" else hf.text_config
        text.attention_bias = bias
        text.rope_parameters = {"rope_type": rope_type, "rope_theta": 12345.0}
        if rope_type == "linear":
            text.rope_parameters["factor"] = 2.0
        cfg = OmegaConf.create(
            {"model": {"model_type": model_type, "seq_len_interpolation_factor": 7.0}}
        )
        result = validate_model_cfg_by_hf_config(cfg, "unused", hf_config=hf)
        assert result.model.add_qkv_bias is bias
        assert result.model.seq_len_interpolation_factor == expected
        assert result.model.rotary_base == 12345.0
        assert result.model.hidden_size == text.hidden_size
        assert result.model.qk_layernorm is True

    @pytest.mark.parametrize("model_type", ["qwen3_5", "deepseek_v3", "glm4_moe_lite"])
    @pytest.mark.parametrize("backend", ["sglang", "vllm"])
    @pytest.mark.parametrize("load_mtp", [False, True])
    def test_mtp_backend_capability(self, model_type, backend, load_mtp):
        from rlinf.config import validate_rollout_cfg

        actor = OmegaConf.create(
            {
                "training_backend": "megatron",
                "model": {
                    "model_type": model_type,
                    "load_mtp": load_mtp,
                },
            }
        )
        rollout = OmegaConf.create(
            {
                "model": {"model_type": model_type, "model_path": "/unused/checkpoint"},
                "rollout_backend": backend,
                "return_logprobs": True,
                "sglang": {},
                "vllm": {},
            }
        )
        if model_type == "qwen3_5" and load_mtp and backend == "vllm":
            with pytest.raises(
                ValueError, match="MTP weight synchronization requires.*sglang"
            ):
                validate_rollout_cfg(rollout, OmegaConf.create({}), actor)
        else:
            result = validate_rollout_cfg(rollout, OmegaConf.create({}), actor)
            assert result.sync_mtp is (model_type == "qwen3_5" and load_mtp)

    @pytest.mark.parametrize(
        "model_type,mbridge",
        [
            ("qwen3_5", None),
            ("qwen3_5", False),
            ("qwen3_5", True),
            ("qwen2.5", False),
            ("glm4_moe_lite", True),
            ("deepseek_v3", True),
        ],
    )
    def test_megatron_bridge_requirement_at_config_boundary(self, model_type, mbridge):
        pytest.importorskip("megatron.training")
        from omegaconf import OmegaConf

        from rlinf.config import validate_megatron_cfg

        cfg = OmegaConf.create(
            {
                "model": {
                    "model_type": model_type,
                    "precision": "bf16",
                    "activation": "swiglu",
                    "normalization": "rmsnorm",
                },
                "megatron": {"use_hf_ckpt": True},
                "optim": {},
                "lr_sched": {},
            }
        )
        if mbridge is not None:
            cfg.megatron.mbridge = mbridge
        if model_type == "qwen3_5" and not mbridge:
            with pytest.raises(AssertionError, match="mbridge=True"):
                validate_megatron_cfg(cfg)
        else:
            result = validate_megatron_cfg(cfg)
            assert result.model.model_type == model_type
            assert result.megatron.get("mbridge", False) is bool(mbridge)

    @pytest.mark.cpu_only
    @pytest.mark.placement
    @pytest.mark.parametrize("explicit_type", [False, True])
    @pytest.mark.parametrize(
        "checkpoint_type,mbridge,mtp_options,error",
        [
            ("qwen3_5", True, {}, None),
            ("qwen3_5", True, {"load_mtp": False}, None),
            ("qwen3_5", True, {"load_mtp": True, "mtp_loss_scaling_factor": 0.2}, None),
            ("qwen3_5", False, {}, "mbridge=True"),
            ("qwen3_5", True, {"load_mtp": "false"}, "load_mtp"),
            (
                "qwen3_5",
                True,
                {"mtp_loss_scaling_factor": "invalid"},
                "mtp_loss_scaling_factor",
            ),
            ("qwen2.5", False, {}, None),
            ("qwen2.5", True, {}, None),
        ],
    )
    def test_critic_model_identity_before_megatron_validation(
        self, tmp_path, explicit_type, checkpoint_type, mbridge, mtp_options, error
    ):
        from transformers import Qwen2Config, Qwen3_5Config

        from rlinf.config import validate_cfg

        actor_path = tmp_path / "actor"
        critic_path = tmp_path / "critic"
        Qwen2Config(architectures=["Qwen2ForCausalLM"]).save_pretrained(actor_path)
        hf = (
            Qwen3_5Config(architectures=["Qwen3_5ForConditionalGeneration"])
            if checkpoint_type == "qwen3_5"
            else Qwen2Config(architectures=["Qwen2ForCausalLM"])
        )
        hf.save_pretrained(critic_path)
        actor = {
            "training_backend": "megatron",
            "global_batch_size": 1,
            "micro_batch_size": 1,
            "model": {
                "model_type": "qwen2.5",
                "model_path": str(actor_path),
                "precision": "bf16",
                "activation": "swiglu",
                "normalization": "rmsnorm",
            },
            "megatron": {"mbridge": True, "use_hf_ckpt": True},
            "optim": {},
            "lr_sched": {},
        }
        critic = copy.deepcopy(actor)
        critic["use_critic_model"] = True
        critic["model"]["model_path"] = str(critic_path)
        if explicit_type:
            critic["model"]["model_type"] = checkpoint_type
        else:
            del critic["model"]["model_type"]
        critic["model"].update(mtp_options)
        critic["megatron"]["mbridge"] = mbridge
        cfg = OmegaConf.create(
            {
                "runner": {"task_type": "sft"},
                "cluster": {"num_nodes": 1, "component_placement": {}},
                "data": {"train_data_paths": ["unused"]},
                "actor": actor,
                "critic": critic,
                "rollout": {"model": {"model_path": str(critic_path)}},
            }
        )
        if error:
            with pytest.raises(AssertionError, match=error):
                validate_cfg(cfg)
            return
        result = validate_cfg(cfg).critic
        text = hf.text_config if checkpoint_type == "qwen3_5" else hf
        assert result.model.hidden_size == text.hidden_size
        assert result.megatron.mbridge is mbridge
        if checkpoint_type == "qwen3_5":
            assert result.model.model_type == checkpoint_type
            assert result.model.load_mtp is mtp_options.get("load_mtp", False)
            assert result.model.mtp_loss_scaling_factor == mtp_options.get(
                "mtp_loss_scaling_factor", 0.1
            )
        else:
            assert result.model.get("model_type") == (
                checkpoint_type if explicit_type else None
            )
            assert "load_mtp" not in result.model
            assert "mtp_loss_scaling_factor" not in result.model

    def test_qwen35_rejects_text_only_architecture(self, tmp_path):
        import transformers
        from omegaconf import OmegaConf

        Qwen3_5TextConfig = getattr(transformers, "Qwen3_5TextConfig", None)
        if Qwen3_5TextConfig is None:
            pytest.skip("transformers does not define Qwen3_5TextConfig")

        from rlinf.config import validate_model_cfg_by_hf_config

        Qwen3_5TextConfig(architectures=["Qwen3_5ForCausalLM"]).save_pretrained(
            tmp_path
        )
        cfg = OmegaConf.create({"model": {"model_type": "qwen3_5"}})
        with pytest.raises(ValueError, match="architectures=.*Qwen3_5ForCausalLM"):
            validate_model_cfg_by_hf_config(cfg, str(tmp_path))

    @pytest.mark.parametrize("model_type", [None, "qwen3_5", "qwen2.5"])
    @pytest.mark.parametrize("checkpoint_type", ["qwen3_5", "qwen2.5"])
    @pytest.mark.parametrize("preloaded", [False, True])
    def test_megatron_model_identity_from_checkpoint(
        self, tmp_path, model_type, checkpoint_type, preloaded
    ):
        from omegaconf import OmegaConf
        from transformers import Qwen2Config, Qwen3_5Config

        from rlinf.config import (
            validate_megatron_cfg,
            validate_model_cfg_by_hf_config,
            validate_rollout_cfg,
        )

        hf = (
            Qwen3_5Config(architectures=["Qwen3_5ForConditionalGeneration"])
            if checkpoint_type == "qwen3_5"
            else Qwen2Config(architectures=["Qwen2ForCausalLM"])
        )
        hf.save_pretrained(tmp_path)
        config_path = "/not-read-when-preloaded" if preloaded else str(tmp_path)
        options = {"hf_config": hf} if preloaded else {}
        actor = OmegaConf.create({"training_backend": "megatron", "model": {}})
        if model_type is not None:
            actor.model.model_type = model_type
        if model_type is not None and model_type != checkpoint_type:
            with pytest.raises((ValueError, AssertionError), match="model_type"):
                validate_model_cfg_by_hf_config(actor, config_path, **options)
            return
        validate_model_cfg_by_hf_config(actor, config_path, **options)
        expected_type = "qwen3_5" if checkpoint_type == "qwen3_5" else model_type
        assert actor.model.get("model_type") == expected_type
        text = hf.text_config if checkpoint_type == "qwen3_5" else hf
        assert actor.model.padded_vocab_size == text.vocab_size
        rollout = OmegaConf.create(
            {
                "model": {"model_type": checkpoint_type, "model_path": str(tmp_path)},
                "sglang": {},
                "return_logprobs": True,
            }
        )
        actor.megatron = {"mbridge": True, "use_hf_ckpt": True}
        actor.optim = {}
        actor.lr_sched = {}
        actor.model.precision = "bf16"
        actor.model.activation = "swiglu"
        actor.model.normalization = "rmsnorm"
        validate_megatron_cfg(actor)
        original_actor = OmegaConf.to_container(actor, resolve=True)
        validate_rollout_cfg(rollout, OmegaConf.create({}), actor)
        assert OmegaConf.to_container(actor, resolve=True) == original_actor
        if checkpoint_type == "qwen3_5":
            assert actor.model.load_mtp is False

    @pytest.mark.parametrize(
        "actor_type,rollout_type",
        [(None, "qwen3_5"), ("qwen2.5", "qwen3_5"), ("qwen3_5", "qwen2.5")],
    )
    def test_rollout_rejects_unresolved_or_conflicting_megatron_type(
        self, actor_type, rollout_type
    ):
        from omegaconf import OmegaConf

        from rlinf.config import validate_rollout_cfg

        actor = OmegaConf.create(
            {"training_backend": "megatron", "model": {"model_type": actor_type}}
        )
        rollout = OmegaConf.create(
            {
                "model": {"model_type": rollout_type, "model_path": "/unused"},
                "sglang": {},
                "return_logprobs": True,
            }
        )
        with pytest.raises(AssertionError, match="model_type must match"):
            validate_rollout_cfg(rollout, OmegaConf.create({}), actor)

    @pytest.mark.parametrize(
        "load_mtp,scale,valid",
        [
            (False, 0.0, True),
            (True, 0.1, True),
            (True, 2.0, True),
            ("false", 0.1, False),
            (1, 0.1, False),
            (True, "0.1", False),
            (True, -0.1, True),
            (True, float("nan"), False),
            (True, float("inf"), False),
            (True, True, False),
        ],
    )
    def test_standalone_megatron_validates_mtp_options(self, load_mtp, scale, valid):
        pytest.importorskip("megatron.training")
        from omegaconf import OmegaConf

        from rlinf.config import validate_megatron_cfg

        cfg = OmegaConf.create(
            {
                "model": {
                    "model_type": "qwen3_5",
                    "precision": "bf16",
                    "activation": "swiglu",
                    "normalization": "rmsnorm",
                    "load_mtp": load_mtp,
                    "mtp_loss_scaling_factor": scale,
                },
                "megatron": {"mbridge": True, "use_hf_ckpt": True},
                "optim": {},
                "lr_sched": {},
            }
        )
        if valid:
            validate_megatron_cfg(cfg)
            assert cfg.model.load_mtp is load_mtp
            assert cfg.model.mtp_loss_scaling_factor == scale
        else:
            with pytest.raises(
                AssertionError, match="load_mtp|mtp_loss_scaling_factor"
            ):
                validate_megatron_cfg(cfg)


def _run_kl_probe(rank, init_file):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        shift = 0.0

        def score(inputs):
            return {
                "mean": inputs["delta"] * shift,
                "std": inputs["std"],
                "probe_inputs": inputs,
            }

        batches = [
            {
                "delta": torch.tensor([[[1.0, 20.0]], [[10.0, 0.0]]]),
                "std": torch.tensor([[[1.0, 0.0]], [[1.0, 0.0]]]),
            },
            {
                "delta": torch.tensor([[[2.0, 0.0]], [[100.0, 0.0]]]),
                "std": torch.tensor([[[0.0, 0.0]], [[1.0, 0.0]]]),
            },
        ]
        masks = [
            torch.tensor([[rank == 1], [False]]),
            torch.ones(2, 1, dtype=torch.bool),
        ]
        probe = OpenPIUpdateKLProbe(
            score, target_kl=0.5, group=dist.group.WORLD, cache_prefix=True
        )
        probe.configure_capture(
            lambda cache_prefix: "prefix" if cache_prefix else "vision"
        )
        assert probe.capture_kwargs == {
            "denoise_probe": "capture",
            "replay_cache": "prefix",
        }

        def capture(loss_masks):
            probe.begin_round(3)
            for batch, mask in zip(batches, loss_masks, strict=True):
                probe.capture_reference(score(batch), mask)
            assert not probe.needs_reference
            probe.finish_reference()

        capture(masks)
        assert probe.valid_count == 1
        for shift, kl in ((0.5, 0.125), (1.0, 0.5)):
            with probe.check():
                pass
            assert probe.last_kl == kl
            assert probe.stopped == (shift == 1.0)
        assert probe.round_metrics(2, 4) == {
            "actor/kl_stop/steps_used": 2,
            "actor/kl_stop/used_frac": 0.5,
            "actor/kl_stop/stopped": 1,
            "actor/kl_stop/probe_count": 1,
            "actor/kl_stop/first_kl": 0.125,
            "actor/kl_stop/last_kl": 0.5,
        }
        probe.end_round()

        # Calling begin_round() again without end_round() must discard stale state.
        shift = 0.0
        probe.begin_round(3)
        probe.capture_reference(score(batches[0]), masks[0])
        capture(masks)
        with probe.check():
            pass
        assert not probe.stopped
        assert probe.valid_count == 1
        assert probe.last_kl == 0.0
        assert probe.round_metrics(4, 4) == {
            "actor/kl_stop/steps_used": 4,
            "actor/kl_stop/used_frac": 1.0,
            "actor/kl_stop/stopped": 0,
            "actor/kl_stop/probe_count": 1,
            "actor/kl_stop/first_kl": 0.0,
            "actor/kl_stop/last_kl": 0.0,
        }
        probe.end_round()

        # Heterogeneous microbatches with differing action_env_dim (e.g. 7 vs 14).
        hetero_batches = [
            {
                "delta": torch.cat([torch.ones(2, 4, 1), torch.zeros(2, 4, 6)], dim=-1),
                "std": torch.cat([torch.ones(2, 4, 1), torch.zeros(2, 4, 6)], dim=-1),
            },
            {
                "delta": torch.cat(
                    [torch.full((2, 4, 1), 2.0), torch.zeros(2, 4, 13)], dim=-1
                ),
                "std": torch.cat([torch.ones(2, 4, 1), torch.zeros(2, 4, 13)], dim=-1),
            },
        ]
        hetero_masks = [
            torch.tensor([[rank == 0], [False]]),
            torch.tensor([[rank == 1], [False]]),
        ]
        shift = 0.0
        probe.begin_round(4)
        for batch, mask in zip(hetero_batches, hetero_masks, strict=True):
            probe.capture_reference(score(batch), mask)
        assert not probe.needs_reference
        probe.finish_reference()
        assert probe.valid_count == 2
        # Rank 0 valid chunk: 4 * 0.5 * (0.5 * 1)^2 = 0.5
        # Rank 1 valid chunk: 4 * 0.5 * (0.5 * 2)^2 = 2.0
        # Mean KL across 2 valid chunks = 1.25 >= 0.5
        shift = 0.5
        with probe.check():
            pass
        assert probe.last_kl == pytest.approx(1.25)
        assert probe.stopped
        probe.end_round()

        capture([torch.zeros_like(mask) for mask in masks])
        assert probe.valid_count == 0
        with probe.check():
            pass
        assert not probe.stopped
        assert probe.last_kl is None
        assert probe.round_metrics(4, 4) == {
            "actor/kl_stop/steps_used": 4,
            "actor/kl_stop/used_frac": 1.0,
            "actor/kl_stop/stopped": 0,
            "actor/kl_stop/probe_count": 0,
        }
        probe.end_round()
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
def test_update_kl_probe_dp(tmp_path):
    _spawn_with_timeout(
        _run_kl_probe,
        args=(tmp_path / "ppo-kl-probe",),
        nprocs=2,
    )


def test_embodied_fsdp_actor_run_policy_updates_kl_stop(monkeypatch):
    import rlinf.models.embodiment.openpi.kl as kl_mod

    class _NoOpWork:
        def wait(self) -> None:
            return None

    def _local_all_reduce(tensor, group=None, async_op=False):
        return _NoOpWork() if async_op else None

    monkeypatch.setattr(kl_mod.dist, "all_reduce", _local_all_reduce)

    step = 0
    seen_probes: list[tuple[int, bool]] = []
    zero_grad_calls = 0
    opt_step_calls = 0

    def _score(inputs):
        return {
            "mean": inputs["delta"] * float(step),
            "std": inputs["std"],
            "probe_inputs": inputs,
        }

    probe = OpenPIUpdateKLProbe(_score, target_kl=1.5, group=None)
    controller = OpenPIKLController(probe=probe)

    worker = object.__new__(EmbodiedFSDPActor)
    worker.cfg = OmegaConf.create({"actor": {"global_batch_size": 4}})
    worker._world_size = 1
    worker.update_epoch = 2
    worker._kl_controller = controller
    worker._global_batch_plan = [[0], [1]]
    worker.torch_platform = SimpleNamespace(empty_cache=lambda: None)
    worker.worker_timer = lambda _name: nullcontext()

    def _zero_grad():
        nonlocal zero_grad_calls
        zero_grad_calls += 1

    worker.optimizer = SimpleNamespace(zero_grad=_zero_grad)

    def _optimizer_step():
        nonlocal step, opt_step_calls
        step += 1
        opt_step_calls += 1
        return 1.0, [1e-5]

    worker.optimizer_step = _optimizer_step
    worker.build_optimizer_step_metrics = lambda grad_norm, lr_list: {
        "actor/grad_norm": grad_norm,
        "actor/lr": lr_list[0],
    }

    def _make_micro_batch(rows: int, dim: int):
        return {
            "prev_logprobs": torch.zeros(rows, 1),
            "loss_mask": torch.ones(rows, 1, dtype=torch.bool),
            "probe_inputs": {
                "delta": torch.cat(
                    [torch.ones(rows, 1, 1), torch.zeros(rows, 1, dim - 1)], dim=-1
                ),
                "std": torch.cat(
                    [torch.ones(rows, 1, 1), torch.zeros(rows, 1, dim - 1)], dim=-1
                ),
            },
        }

    def _global_batch_entries():
        # First global batch has 3 microbatches (2 + 2 + 1 rows); the 3rd must
        # skip probe capture once the 4-sample probe quota is met.
        yield [
            (None, _make_micro_batch(2, 7)),
            (None, _make_micro_batch(2, 14)),
            (None, _make_micro_batch(1, 7)),
        ]
        yield [(None, _make_micro_batch(4, 7))]

    worker._global_batch_entries = _global_batch_entries

    def _train_micro_batch(
        micro_batch,
        metrics,
        *,
        is_last,
        global_batch_rows=None,
        env_name=None,
    ):
        _, _, kl_state = controller.before_forward(None)
        seen_probes.append(
            (micro_batch["prev_logprobs"].shape[0], kl_state.captured_probe)
        )
        if kl_state.captured_probe:
            controller.after_forward(
                {"denoise_probe": _score(micro_batch["probe_inputs"])},
                {"loss_mask": micro_batch["loss_mask"]},
                kl_state,
            )

    worker.train_micro_batch = _train_micro_batch

    metrics: dict[str, list[float]] = {}
    worker._run_policy_updates(metrics)

    # Step 1: KL = 0.5 * 1^2 = 0.5 < 1.5; Step 2: KL = 0.5 * 2^2 = 2.0 >= 1.5 -> stop.
    assert opt_step_calls == 2
    assert zero_grad_calls == 3  # 1 before loop + 2 inside finish_global_batch
    assert seen_probes == [
        (2, True),
        (2, True),
        (1, False),
        (4, False),
    ]
    assert metrics["actor/kl_stop/steps_used"] == [2]
    assert metrics["actor/kl_stop/used_frac"] == [0.5]
    assert metrics["actor/kl_stop/stopped"] == [1]
    assert metrics["actor/kl_stop/probe_count"] == [4]
    assert metrics["actor/kl_stop/first_kl"] == [pytest.approx(0.5)]
    assert metrics["actor/kl_stop/last_kl"] == [pytest.approx(2.0)]
    assert probe._reference is None
    assert probe._captured == []
    assert probe._remaining == 0

    # Verify finally cleans up probe state even when an error interrupts the round.
    def _failing_train_micro_batch(
        micro_batch,
        metrics,
        *,
        is_last,
        global_batch_rows=None,
        env_name=None,
    ):
        _, _, kl_state = controller.before_forward(None)
        if kl_state.captured_probe:
            controller.after_forward(
                {"denoise_probe": _score(micro_batch["probe_inputs"])},
                {"loss_mask": micro_batch["loss_mask"]},
                kl_state,
            )
        raise RuntimeError("boom")

    worker.train_micro_batch = _failing_train_micro_batch
    with pytest.raises(RuntimeError, match="boom"):
        worker._run_policy_updates({})
    assert probe._reference is None
    assert probe._captured == []
    assert probe._remaining == 0


def test_update_kl_probe_masks_unexecuted_action_slots(monkeypatch):
    import rlinf.models.embodiment.openpi.kl as kl_mod

    class _NoOpWork:
        def wait(self) -> None:
            return None

    def _local_all_reduce(tensor, group=None, async_op=False):
        return _NoOpWork() if async_op else None

    monkeypatch.setattr(kl_mod.dist, "all_reduce", _local_all_reduce)

    shift = 0.0

    def _score(inputs):
        return {
            "mean": inputs["delta"] * shift,
            "std": inputs["std"],
            "probe_inputs": inputs,
        }

    probe = OpenPIUpdateKLProbe(_score, target_kl=10.0, group=None)
    # Row 0: slot 0 valid (delta=2 -> KL=0.5*4=2.0), slot 1 padded (huge delta=100 ignored)
    # Row 1: all slots padded -> excluded from valid_count even with loss_mask=True
    inputs = {
        "delta": torch.tensor([[[2.0, 0.0], [100.0, 0.0]], [[50.0, 0.0], [50.0, 0.0]]]),
        "std": torch.ones(2, 2, 2),
    }
    loss_mask = torch.ones(2, 1, dtype=torch.bool)
    valid_action_mask = torch.tensor([[True, False], [False, False]])

    probe.begin_round(2)
    probe.capture_reference(
        _score(inputs), loss_mask, valid_action_mask=valid_action_mask
    )
    probe.finish_reference()
    assert probe.valid_count == 1

    shift = 1.0
    with probe.check():
        pass
    assert probe.last_kl == pytest.approx(2.0)
    assert not probe.stopped
    probe.end_round()

    probe.begin_round(2)
    with pytest.raises(ValueError, match="valid_action_mask shape"):
        probe.capture_reference(
            _score(inputs),
            loss_mask,
            valid_action_mask=torch.ones(2, 3, dtype=torch.bool),
        )

    # OpenPIKLController also masks padded slots in gaussian_transition_kl & _apply_kl_clip.
    controller = kl_mod.OpenPIKLController(kl_clip_target=2.0, probe=None)
    controller.begin_round(2)
    fwd_inputs, _, kl_state = controller.before_forward(
        {
            kl_mod.KL_CLIP_TRANSITION_MEAN: torch.zeros(2, 2, 2),
            kl_mod.KL_CLIP_TRANSITION_STD: torch.ones(2, 2, 2),
        }
    )
    assert kl_mod.KL_CLIP_TRANSITION_MEAN not in fwd_inputs
    out_dict = {
        "transition_stats": {
            "mean": inputs["delta"],
            "std": inputs["std"],
        }
    }
    loss_kwargs = {
        "logprobs": torch.tensor(
            [[[-0.5, -0.5], [999.0, 999.0]], [[50.0, 50.0], [50.0, 50.0]]]
        ),
        "old_logprobs": torch.tensor(
            [[[-0.5, -0.5], [-999.0, -999.0]], [[0.0, 0.0], [0.0, 0.0]]]
        ),
        "advantages": torch.tensor([[1.0], [1.0]]),
        "loss_mask": loss_mask,
        "valid_action_mask": valid_action_mask,
        "clip_ratio_low": 0.2,
        "clip_ratio_high": 0.2,
    }
    controller.after_forward(out_dict, loss_kwargs, kl_state)
    # Row 0 has valid KL == 2.0 == target_kl -> scale == 1.0 (padded delta=100 ignored).
    assert loss_kwargs["clip_ratio_high"][0].item() == pytest.approx(0.2)
    assert controller._kl_clip_totals[0].item() == pytest.approx(2.0)
    assert controller._kl_clip_totals[2].item() == pytest.approx(1.0)
    probe.end_round()


def test_policy_loss_spec_and_case_insensitive_lookup():
    import rlinf.algorithms.losses  # noqa: F401
    from rlinf.algorithms.registry import (
        LOSS_REGISTRY,
        get_policy_loss,
        get_policy_loss_spec,
        register_policy_loss,
    )

    actor_spec = get_policy_loss_spec("ACTOR")
    assert not actor_spec.requires_value_head
    assert actor_spec.supports_importance_sampling_fix
    assert get_policy_loss("Actor") is actor_spec.fn

    ac_spec = get_policy_loss_spec("actor_critic")
    assert ac_spec.requires_value_head
    assert ac_spec.supports_importance_sampling_fix

    decoupled_spec = get_policy_loss_spec("decoupled_actor_critic")
    assert decoupled_spec.requires_value_head
    assert not decoupled_spec.supports_importance_sampling_fix

    opd_spec = get_policy_loss_spec("opd")
    assert not opd_spec.requires_value_head
    assert not opd_spec.supports_importance_sampling_fix

    @register_policy_loss(
        "Test_Custom_Spec_Loss",
        requires_value_head=True,
        supports_importance_sampling_fix=True,
    )
    def _custom_loss(**kwargs):
        return torch.tensor(0.0), {}

    def _raw_direct_loss(**kwargs):
        return torch.tensor(0.0), {}

    LOSS_REGISTRY["test_raw_direct_loss"] = _raw_direct_loss
    try:
        custom_spec = get_policy_loss_spec("test_custom_spec_loss")
        assert custom_spec.requires_value_head
        assert custom_spec.supports_importance_sampling_fix
        assert get_policy_loss("TEST_CUSTOM_SPEC_LOSS") is custom_spec.fn

        raw_spec = get_policy_loss_spec("test_raw_direct_loss")
        assert raw_spec.fn is _raw_direct_loss
        assert not raw_spec.requires_value_head
        assert not raw_spec.supports_importance_sampling_fix

        # Case-insensitive OPD dispatch must also preserve token_level shape in
        # preprocess_loss_inputs.
        opd_loss, opd_metrics = policy_loss(
            loss_type="OPD",
            task_type="embodied",
            logprob_type="token_level",
            single_action_dim=2,
            logprobs=torch.zeros((2, 2, 2), dtype=torch.float32, requires_grad=True),
            old_logprobs=torch.zeros((2, 2, 2), dtype=torch.float32),
            advantages=torch.ones((2, 2, 2), dtype=torch.float32),
            loss_mask=torch.ones((2, 2), dtype=torch.bool),
            loss_mask_ratio=torch.ones((2, 2), dtype=torch.float32),
        )
        assert torch.isfinite(opd_loss)
        assert "actor/policy_loss" in opd_metrics
    finally:
        LOSS_REGISTRY.pop("test_custom_spec_loss", None)
        LOSS_REGISTRY.pop("test_raw_direct_loss", None)


def test_loss_agg_registry_and_seq_mean_token_sum_norm():
    from omegaconf import OmegaConf

    from rlinf.algorithms.registry import (
        LOSS_AGG_REGISTRY,
        get_loss_agg_func,
        register_loss_agg,
    )
    from rlinf.config import _validate_loss_agg_cfg
    from rlinf.utils.utils import get_loss_agg_func as utils_get_loss_agg_func
    from rlinf.utils.utils import seq_mean_token_sum_norm

    values = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0], [9.0, 9.0, 9.0, 9.0]],
        requires_grad=True,
    )
    mask = torch.tensor(
        [
            [True, True, False, False],
            [True, False, True, False],
            [False, False, False, False],
        ]
    )

    # Default norm constant falls back to values.shape[-1] == 4.
    agg_default = utils_get_loss_agg_func("seq-mean-token-sum-norm")
    expected_default = ((1.0 + 2.0) / 4.0 + (2.0 + 6.0) / 4.0) / 2.0
    torch.testing.assert_close(
        agg_default(values, mask), torch.tensor(expected_default)
    )
    torch.testing.assert_close(
        agg_default(values, mask=mask), torch.tensor(expected_default)
    )

    # Explicit config constant overrides default_norm_constant and values.shape[-1].
    agg_cfg = get_loss_agg_func(
        "seq-mean-token-sum-norm",
        algorithm_cfg=OmegaConf.create({"loss_agg_norm_constant": 10.0}),
        default_norm_constant=8.0,
    )
    expected_cfg = ((1.0 + 2.0) / 10.0 + (2.0 + 6.0) / 10.0) / 2.0
    loss_cfg = agg_cfg(values, mask)
    torch.testing.assert_close(loss_cfg, torch.tensor(expected_cfg))
    loss_cfg.backward()
    assert values.grad is not None and torch.isfinite(values.grad).all()

    # Fallback to default_norm_constant (e.g. response_len) when config omits it.
    agg_resp = get_loss_agg_func(
        "seq-mean-token-sum-norm",
        algorithm_cfg=OmegaConf.create({}),
        default_norm_constant=8.0,
    )
    expected_resp = ((1.0 + 2.0) / 8.0 + (2.0 + 6.0) / 8.0) / 2.0
    torch.testing.assert_close(
        agg_resp(values.detach(), mask), torch.tensor(expected_resp)
    )

    # All-zero mask and empty sequences stay finite and differentiable.
    zero_values = torch.tensor([[1.0, 2.0]], requires_grad=True)
    zero_mask = torch.zeros((1, 2), dtype=torch.bool)
    zero_loss = agg_default(zero_values, zero_mask)
    assert zero_loss.item() == 0.0
    zero_loss.backward()
    torch.testing.assert_close(zero_values.grad, torch.zeros_like(zero_values))

    empty_values = torch.zeros((2, 0), requires_grad=True)
    empty_mask = torch.zeros((2, 0), dtype=torch.bool)
    empty_loss = agg_default(empty_values, empty_mask)
    assert empty_loss.item() == 0.0
    empty_loss.backward()
    assert empty_values.grad is not None and empty_values.grad.shape == (2, 0)

    for bad_const in (0, -4.0, True, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="loss_agg_norm_constant"):
            _validate_loss_agg_cfg(
                OmegaConf.create(
                    {
                        "loss_agg_func": "seq-mean-token-sum-norm",
                        "loss_agg_norm_constant": bad_const,
                    }
                )
            )
        with pytest.raises(ValueError, match="norm_constant"):
            seq_mean_token_sum_norm(values.detach(), mask, norm_constant=bad_const)

    with pytest.raises(ValueError, match="default_norm_constant"):
        get_loss_agg_func(
            "seq-mean-token-sum-norm",
            algorithm_cfg=OmegaConf.create({}),
            default_norm_constant=0,
        )

    with pytest.raises(ValueError, match="Unsupported loss aggregation method"):
        get_loss_agg_func("no_such_agg_func")

    @register_loss_agg("test_custom_scale_agg", factory=True)
    def _build_scaled_agg(algorithm_cfg=None, default_norm_constant=None):
        scale = float(algorithm_cfg.get("agg_scale", 1.0)) if algorithm_cfg else 1.0

        def _agg(v, m):
            return masked_mean(v, m) * scale

        return _agg

    @register_loss_agg("test_dim_default_agg")
    def _dim_default_agg(v, m, dim=-1):
        denom = float(max(v.shape[dim], 1))
        return torch.where(m.bool(), v, 0.0).sum(dim=dim).mean() / denom

    try:
        cfg = OmegaConf.create(
            {"loss_agg_func": "test_custom_scale_agg", "agg_scale": 2.5}
        )
        _validate_loss_agg_cfg(cfg)
        custom_agg = get_loss_agg_func("TEST_CUSTOM_SCALE_AGG", algorithm_cfg=cfg)
        torch.testing.assert_close(
            custom_agg(values.detach(), mask), masked_mean(values.detach(), mask) * 2.5
        )

        # Built-in actor and decoupled PPO losses must call custom loss_agg_func
        # with 2 positional arguments (values, mask), not a 3rd None argument.
        from rlinf.algorithms.losses import compute_decoupled_ppo_actor_loss
        from rlinf.algorithms.registry import policy_loss

        lp = torch.tensor([[-0.5, -1.0], [-0.2, -0.8]], dtype=torch.float32)
        old_lp = torch.tensor([[-0.4, -1.1], [-0.3, -0.7]], dtype=torch.float32)
        adv = torch.tensor([[1.0, -0.5], [0.5, 1.5]], dtype=torch.float32)
        lm = torch.tensor([[True, True], [True, False]])

        loss_2arg, _ = policy_loss(
            loss_type="actor",
            task_type="reasoning",
            logprobs=lp,
            old_logprobs=old_lp,
            advantages=adv,
            loss_mask=lm,
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
            loss_agg_func=custom_agg,
        )
        assert torch.isfinite(loss_2arg)

        loss_decoupled, _ = compute_decoupled_ppo_actor_loss(
            logprobs=lp,
            old_logprobs=old_lp,
            advantages=adv,
            loss_mask=lm,
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
            loss_agg_func=custom_agg,
        )
        assert torch.isfinite(loss_decoupled)

        dim_agg = get_loss_agg_func("test_dim_default_agg")
        loss_dim, _ = policy_loss(
            loss_type="actor",
            task_type="reasoning",
            logprobs=lp,
            old_logprobs=old_lp,
            advantages=adv,
            loss_mask=lm,
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
            loss_agg_func=dim_agg,
        )
        assert torch.isfinite(loss_dim)
    finally:
        LOSS_AGG_REGISTRY.pop("test_custom_scale_agg", None)
        LOSS_AGG_REGISTRY.pop("test_dim_default_agg", None)


def test_megatron_actors_forward_algorithm_cfg_and_skip_ratio_when_early_stop_disabled(
    megatron_cpu,
):
    from rlinf.algorithms.registry import (
        LOSS_REGISTRY,
        get_loss_agg_func,
        register_policy_loss,
    )
    from rlinf.workers.actor.megatron_actor_worker import MegatronActor

    make_worker, _ = megatron_cpu
    captured: list[float] = []

    @register_policy_loss("test_megatron_ratioless_loss")
    def _ratioless_loss(
        logprobs,
        advantages,
        loss_mask,
        loss_agg_func,
        algorithm_cfg,
        **kwargs,
    ):
        scale = float(algorithm_cfg["custom_scale"])
        captured.append(scale)
        loss = loss_agg_func(-logprobs * advantages * scale, loss_mask)
        return loss, {"actor/policy_loss": loss.detach()}

    try:
        # 1. Multi-turn MAMegatronActor
        ma_worker = make_worker("actor")
        ma_worker.cfg.algorithm.update(
            {
                "loss_type": "test_megatron_ratioless_loss",
                "loss_agg_func": "seq-mean-token-sum-norm",
                "loss_agg_norm_constant": 4.0,
                "custom_scale": 1.5,
                "early_stop_imp_ratio": None,
            }
        )
        ma_worker.loss_agg_func = get_loss_agg_func(
            ma_worker.cfg.algorithm.loss_agg_func,
            algorithm_cfg=ma_worker.cfg.algorithm,
            default_norm_constant=4,
        )
        ma_worker.cfg.actor.model.encoder_seq_length = 4
        ma_worker.role_cfg.model.encoder_seq_length = 4
        ma_batch = {
            "input_ids": [torch.tensor([1, 2, 3, 4]), torch.tensor([2, 3, 4, 5])],
            "attention_mask": [torch.ones(4, dtype=torch.bool)] * 2,
            "position_ids": [torch.arange(4), torch.arange(4)],
            "response_mask": [
                torch.tensor([False, True, True, False]),
                torch.tensor([False, False, True, True]),
            ],
            "loss_scales": [torch.ones(4), torch.ones(4)],
            "advantages": [torch.full((4,), 0.5), torch.full((4,), -0.25)],
            "recomputed_logprobs": [torch.zeros(4), torch.zeros(4)],
        }
        model = _TokenModel("actor")
        output, loss_func = ma_worker.get_forward_step_func()(
            iter([copy.deepcopy(ma_batch)]), model
        )
        loss, metrics = loss_func(output)
        loss.backward()
        assert captured[-1] == 1.5
        assert "actor/policy_loss" in metrics
        assert model.weight.grad is not None and torch.isfinite(model.weight.grad).all()

        ma_worker.cfg.algorithm.early_stop_imp_ratio = 5.0
        output2, loss_func2 = ma_worker.get_forward_step_func()(
            iter([copy.deepcopy(ma_batch)]), _TokenModel("actor")
        )
        with pytest.raises(ValueError, match="actor/ratio"):
            loss_func2(output2)

        # 2. Single-turn MegatronActor
        st_worker = object.__new__(MegatronActor)
        st_worker.cfg = OmegaConf.create(
            {
                "runner": {"task_type": "reasoning"},
                "algorithm": {
                    "loss_type": "test_megatron_ratioless_loss",
                    "loss_agg_func": "seq-mean-token-sum-norm",
                    "loss_agg_norm_constant": 4.0,
                    "custom_scale": 2.25,
                    "use_valid_token_scale": False,
                    "sampling_params": {"temperature": 1.0},
                    "early_stop_imp_ratio": None,
                },
                "actor": {"model": {"encoder_seq_length": 4}},
            }
        )
        st_worker.response_len = 3
        st_worker.variable_seq_lengths = False
        st_worker.enable_dynamic_batch_size = False
        st_worker.encoder_seq_length = 4
        st_worker.tokenizer = SimpleNamespace(eos_token_id=0)
        st_worker.transformer_config = SimpleNamespace(sequence_parallel=False)
        st_worker.return_loss = True
        st_worker.trains_mtp = False
        st_worker.lm_head_chunk_size = 0
        st_worker.calculate_entropy = False
        st_worker.kl_beta = 0
        st_worker.clip_ratio_c = None
        st_worker.clip_ratio_low = st_worker.clip_ratio_high = 0.2
        st_worker.num_microbatches = 1
        st_worker.loss_agg_func = get_loss_agg_func(
            st_worker.cfg.algorithm.loss_agg_func,
            algorithm_cfg=st_worker.cfg.algorithm,
            default_norm_constant=st_worker.response_len,
        )
        st_batch = {
            "input_ids": torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]]),
            "attention_mask": torch.ones((2, 4), dtype=torch.bool),
            "position_ids": torch.arange(4).unsqueeze(0).expand(2, 4).clone(),
            "response_mask": torch.tensor(
                [[False, True, True, False], [False, False, True, True]]
            ),
            "advantages": torch.full((2, 3), 0.5),
            "recomputed_logprobs": torch.zeros((2, 3)),
        }
        st_model = _TokenModel("actor")
        st_out, st_loss_fn = st_worker.get_forward_step_func()(
            iter([copy.deepcopy(st_batch)]), st_model
        )
        st_loss, st_metrics = st_loss_fn(st_out)
        st_loss.backward()
        assert captured[-1] == 2.25
        assert "actor/policy_loss" in st_metrics
        assert (
            st_model.weight.grad is not None
            and torch.isfinite(st_model.weight.grad).all()
        )

        st_worker.cfg.algorithm.early_stop_imp_ratio = 5.0
        st_out2, st_loss_fn2 = st_worker.get_forward_step_func()(
            iter([copy.deepcopy(st_batch)]), _TokenModel("actor")
        )
        with pytest.raises(ValueError, match="actor/ratio"):
            st_loss_fn2(st_out2)

        # Ratio=None raises ValueError; ratio > threshold zeroes loss and grad;
        # ratio <= threshold keeps non-zero loss.
        ratio_value: list[float | None] = [None]

        @register_policy_loss("test_megatron_ratio_threshold_loss")
        def _ratio_loss(
            logprobs,
            advantages,
            loss_mask,
            loss_agg_func,
            **kwargs,
        ):
            loss = loss_agg_func(-logprobs * advantages, loss_mask)
            r = ratio_value[0]
            metrics = {
                "actor/policy_loss": loss.detach(),
                "actor/ratio": None
                if r is None
                else torch.tensor(r, device=loss.device, dtype=loss.dtype),
            }
            return loss, metrics

        st_worker.log_warning = lambda *_args, **_kwargs: None
        st_worker.cfg.algorithm.loss_type = "test_megatron_ratio_threshold_loss"
        try:
            out_none, fn_none = st_worker.get_forward_step_func()(
                iter([copy.deepcopy(st_batch)]), _TokenModel("actor")
            )
            with pytest.raises(ValueError, match="actor/ratio"):
                fn_none(out_none)

            ratio_value[0] = 10.0
            m_stop = _TokenModel("actor")
            out_stop, fn_stop = st_worker.get_forward_step_func()(
                iter([copy.deepcopy(st_batch)]), m_stop
            )
            loss_stop, _ = fn_stop(out_stop)
            loss_stop.backward()
            assert loss_stop.item() == 0.0
            torch.testing.assert_close(
                m_stop.weight.grad, torch.zeros_like(m_stop.weight)
            )

            ratio_value[0] = 1.0
            m_keep = _TokenModel("actor")
            out_keep, fn_keep = st_worker.get_forward_step_func()(
                iter([copy.deepcopy(st_batch)]), m_keep
            )
            loss_keep, _ = fn_keep(out_keep)
            loss_keep.backward()
            assert loss_keep.item() != 0.0
            assert m_keep.weight.grad is not None and m_keep.weight.grad.abs().sum() > 0
        finally:
            LOSS_REGISTRY.pop("test_megatron_ratio_threshold_loss", None)
    finally:
        LOSS_REGISTRY.pop("test_megatron_ratioless_loss", None)


def test_config_policy_loss_spec_validation_with_ext_module(monkeypatch):
    import sys
    import types

    from omegaconf import OmegaConf

    import rlinf.config as cfg_mod
    from rlinf.algorithms.registry import (
        LOSS_AGG_REGISTRY,
        LOSS_REGISTRY,
        register_loss_agg,
        register_policy_loss,
    )

    ext_name = "_test_rlinf_ext_policy_loss_spec"
    ext_mod = types.ModuleType(ext_name)

    def _register():
        @register_policy_loss(
            "ext_vh_is_loss",
            requires_value_head=True,
            supports_importance_sampling_fix=True,
        )
        def _loss(**kwargs):
            return torch.tensor(0.0), {}

        @register_policy_loss("ext_no_is_loss")
        def _no_is_loss(**kwargs):
            return torch.tensor(0.0), {}

        @register_loss_agg("ext_mean_agg")
        def _agg(values, mask, *args, **kwargs):
            return masked_mean(values, mask)

    ext_mod.register = _register
    monkeypatch.setitem(sys.modules, ext_name, ext_mod)
    monkeypatch.setenv("RLINF_EXT_MODULE", ext_name)
    monkeypatch.setattr(cfg_mod, "Cluster", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        cfg_mod,
        "HybridComponentPlacement",
        lambda *_args, **_kwargs: SimpleNamespace(get_world_size=lambda _role: 1),
    )
    monkeypatch.setattr(
        cfg_mod,
        "EmbodiedComponentPlacement",
        lambda *_args, **_kwargs: SimpleNamespace(get_world_size=lambda _role: 1),
    )
    monkeypatch.setattr(cfg_mod, "validate_rollout_cfg", lambda rollout, *_: rollout)
    monkeypatch.setattr(cfg_mod, "validate_fsdp_cfg", lambda actor: actor)

    def _make_embodied_cfg(
        *,
        loss_type: str,
        add_value_head: bool,
        importance_sampling_fix: bool = False,
    ):
        return OmegaConf.create(
            {
                "runner": {"task_type": "embodied", "only_eval": False},
                "actor": {
                    "training_backend": "fsdp",
                    "global_batch_size": 1,
                    "micro_batch_size": 1,
                    "model": {
                        "model_type": "openvla",
                        "add_value_head": add_value_head,
                        "action_dim": 7,
                        "num_action_chunks": 1,
                    },
                },
                "rollout": {
                    "rollout_backend": "huggingface",
                    "pipeline_stage_num": 1,
                    "model": {"model_type": "openvla"},
                    "sampling_params": {"max_new_tokens": 8},
                },
                "env": {
                    "train": {
                        "env_type": "libero",
                        "total_num_envs": 1,
                        "group_size": 1,
                        "rollout_epoch": 1,
                        "max_episode_steps": 8,
                        "max_steps_per_rollout_epoch": 8,
                        "auto_reset": True,
                        "ignore_terminations": False,
                    },
                    "eval": {
                        "env_type": "libero",
                        "total_num_envs": 1,
                        "max_episode_steps": 8,
                    },
                },
                "algorithm": {
                    "loss_type": loss_type,
                    "adv_type": "gae",
                    "reward_type": "chunk_level",
                    "logprob_type": "chunk_level",
                    "loss_agg_func": "token-mean",
                    "n_chunk_steps": 1,
                    "n_eval_chunk_steps": 1,
                    "n_minibatches": 1,
                    "num_group_envs": 1,
                    "group_size": 1,
                    "importance_sampling_fix": importance_sampling_fix,
                    "importance_sampling_clip": 2.0,
                    "recompute_logprobs": importance_sampling_fix,
                },
            }
        )

    def _make_reasoning_cfg(loss_agg_func: str):
        return OmegaConf.create(
            {
                "runner": {
                    "task_type": "reasoning",
                    "seq_length": 64,
                    "logger": {"log_path": "/tmp/rlinf-test", "experiment_name": "exp"},
                },
                "cluster": {"num_nodes": 1, "component_placement": {}},
                "data": {"max_prompt_length": 16, "rollout_batch_size": 2},
                "rollout": {"return_logprobs": True},
                "actor": {"training_backend": "fsdp"},
                "algorithm": {
                    "adv_type": "raw",
                    "loss_type": "ext_no_is_loss",
                    "loss_agg_func": loss_agg_func,
                    "group_size": 1,
                    "recompute_logprobs": False,
                    "custom_algo_knob": 0.42,
                },
            }
        )

    try:
        # Public validate_embodied_cfg enforces PolicyLossSpec flags from RLINF_EXT_MODULE.
        with pytest.raises(AssertionError, match="add_value_head must be True"):
            cfg_mod.validate_embodied_cfg(
                _make_embodied_cfg(loss_type="ext_vh_is_loss", add_value_head=False)
            )
        ok_vh = cfg_mod.validate_embodied_cfg(
            _make_embodied_cfg(
                loss_type="ext_vh_is_loss",
                add_value_head=True,
                importance_sampling_fix=True,
            )
        )
        assert ok_vh.algorithm.loss_type == "ext_vh_is_loss"

        with pytest.raises(
            AssertionError, match="supports_importance_sampling_fix=True"
        ):
            cfg_mod.validate_embodied_cfg(
                _make_embodied_cfg(
                    loss_type="ext_no_is_loss",
                    add_value_head=False,
                    importance_sampling_fix=True,
                )
            )

        # Public validate_cfg loads RLINF_EXT_MODULE and validates loss_agg_func.
        validated = cfg_mod.validate_cfg(_make_reasoning_cfg("ext_mean_agg"))
        assert OmegaConf.is_struct(validated)
        assert validated.algorithm.custom_algo_knob == 0.42

        with pytest.raises(ValueError, match="Unsupported loss aggregation method"):
            cfg_mod.validate_cfg(_make_reasoning_cfg("no_such_agg"))
    finally:
        LOSS_REGISTRY.pop("ext_vh_is_loss", None)
        LOSS_REGISTRY.pop("ext_no_is_loss", None)
        LOSS_AGG_REGISTRY.pop("ext_mean_agg", None)


def test_masked_mean_skips_nonfinite_padding_and_empty_rows():
    values = torch.tensor(
        [[2.0, 4.0, float("nan")], [7.0, float("inf"), 1.0]],
        requires_grad=True,
    )
    mask = torch.tensor([[True, True, False], [False, False, False]])

    row_means = masked_mean(values, mask, axis=-1)
    torch.testing.assert_close(row_means, torch.tensor([3.0, 0.0]))
    torch.testing.assert_close(masked_mean(values, mask), torch.tensor(3.0))
    torch.testing.assert_close(
        masked_mean(values, mask, axis=0), torch.tensor([2.0, 4.0, 0.0])
    )
    row_means.sum().backward()
    torch.testing.assert_close(
        values.grad, torch.tensor([[0.5, 0.5, 0.0], [0.0, 0.0, 0.0]])
    )


def test_masked_mean_keeps_valid_nonfinite_values_and_mask_counts():
    values = torch.tensor([[2.0, 4.0], [8.0, 12.0]], requires_grad=True)
    mask = torch.tensor([[True], [False]])
    torch.testing.assert_close(masked_mean(values, mask), torch.tensor(6.0))
    torch.testing.assert_close(masked_mean(values, None), values.mean())

    empty = masked_mean(values, torch.zeros_like(mask))
    torch.testing.assert_close(empty, torch.tensor(0.0))
    empty.backward()
    torch.testing.assert_close(values.grad, torch.zeros_like(values))

    invalid = torch.tensor([float("nan"), 1.0])
    assert masked_mean(invalid, torch.tensor([True, False])).isnan()


@pytest.mark.parametrize("mask_dtype", [torch.float16, torch.bfloat16])
def test_masked_mean_counts_large_masks_exactly(mask_dtype):
    values = torch.ones(100_000, dtype=torch.float32)
    mask = torch.ones_like(values, dtype=mask_dtype)
    torch.testing.assert_close(masked_mean(values, mask), torch.tensor(1.0))


@pytest.mark.parametrize("mask, expected", [([2, 0], 10.0), ([0.5, 0.5], 15.0)])
def test_masked_mean_counts_each_nonzero_entry_once(mask, expected):
    values = torch.tensor([[10.0, 20.0]], dtype=torch.float16)
    result = masked_mean(values, torch.tensor([mask]), axis=-1)
    torch.testing.assert_close(result, values.new_tensor([expected]))


def test_sequence_masked_primitives_and_hub_parity():
    from rlinf.utils.utils import (
        seq_mean_token_mean,
        seq_mean_token_sum,
        seq_mean_token_sum_norm,
        sequence_masked_mean,
        sequence_masked_sum,
    )

    # Masked non-finite entries and mixed empty/non-empty rows must stay finite
    # in both forward and backward passes.
    raw_values = torch.tensor(
        [
            [2.0, 4.0, float("-inf"), float("nan")],
            [float("-inf"), float("nan"), 1.0, 3.0],
            [float("nan"), float("inf"), 5.0, 6.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    mask = torch.tensor(
        [
            [True, True, False, False],
            [False, False, True, True],
            [False, False, False, False],
        ]
    )

    seq_sum = sequence_masked_sum(raw_values, mask)
    seq_mean = sequence_masked_mean(raw_values, mask)
    seq_mean_keepdim = sequence_masked_mean(raw_values, mask, keepdim=True)
    torch.testing.assert_close(seq_sum, torch.tensor([6.0, 4.0, 0.0]))
    torch.testing.assert_close(seq_mean, torch.tensor([3.0, 2.0, 0.0]))
    assert seq_mean_keepdim.shape == (3, 1)
    torch.testing.assert_close(seq_mean_keepdim.squeeze(-1), seq_mean)

    (seq_sum.sum() + seq_mean.sum()).backward()
    assert raw_values.grad is not None and torch.isfinite(raw_values.grad).all()
    torch.testing.assert_close(
        raw_values.grad,
        torch.tensor(
            [
                [1.5, 1.5, 0.0, 0.0],
                [0.0, 0.0, 1.5, 1.5],
                [0.0, 0.0, 0.0, 0.0],
            ]
        ),
    )

    # Empty (B, 0) sequence tensors return differentiable zeros without NaN.
    empty_values = torch.empty((2, 0), dtype=torch.float32, requires_grad=True)
    empty_mask = torch.empty((2, 0), dtype=torch.bool)
    empty_sum = sequence_masked_sum(empty_values, empty_mask)
    empty_mean = sequence_masked_mean(empty_values, empty_mask)
    torch.testing.assert_close(empty_sum, torch.zeros(2))
    torch.testing.assert_close(empty_mean, torch.zeros(2))
    (empty_sum.sum() + empty_mean.sum()).backward()
    assert empty_values.grad is not None and empty_values.grad.shape == (2, 0)

    # Non-default dim and broadcastable masks.
    vals_2d = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    bcast_mask = torch.tensor([[True], [False]])
    torch.testing.assert_close(
        sequence_masked_sum(vals_2d, bcast_mask, dim=-1),
        torch.tensor([6.0, 0.0]),
    )
    torch.testing.assert_close(
        sequence_masked_mean(vals_2d, bcast_mask, dim=-1),
        torch.tensor([2.0, 0.0]),
    )
    torch.testing.assert_close(
        sequence_masked_mean(vals_2d, bcast_mask, dim=0),
        torch.tensor([1.0, 2.0, 3.0]),
    )

    # Built-in sequence aggregators stay finite with masked non-finite values.
    torch.testing.assert_close(
        seq_mean_token_sum(raw_values.detach(), mask), torch.tensor(5.0)
    )
    torch.testing.assert_close(
        seq_mean_token_mean(raw_values.detach(), mask), torch.tensor(2.5)
    )
    torch.testing.assert_close(
        seq_mean_token_sum_norm(raw_values.detach(), mask, norm_constant=10.0),
        torch.tensor(0.5),
    )

    # Parity with Dr. GRPO fixed_length_mean (sum / (B * L_max)) when all rows are valid.
    valid_vals = torch.tensor([[1.0, 3.0, -99.0, 0.0], [2.0, 4.0, 6.0, -99.0]])
    valid_mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
    dr_grpo_ref = torch.where(valid_mask, valid_vals, 0.0).sum() / valid_vals.numel()
    torch.testing.assert_close(
        seq_mean_token_sum_norm(
            valid_vals, valid_mask, norm_constant=valid_vals.shape[-1]
        ),
        dr_grpo_ref,
    )

    # Parity with RLOO sequence loss: mean over sequences of -sum_t (logprob * adv).
    rloo_lp = torch.tensor([[-0.5, -1.0, float("-inf")], [-0.2, float("nan"), -0.8]])
    rloo_adv = torch.tensor([[1.5, 1.5, 0.0], [-0.5, 0.0, -0.5]])
    rloo_mask = torch.tensor([[True, True, False], [True, False, True]])
    rloo_via_prim = -sequence_masked_sum(rloo_lp * rloo_adv, rloo_mask).mean()
    rloo_ref = (
        -(torch.where(rloo_mask, rloo_lp, 0.0) * torch.where(rloo_mask, rloo_adv, 0.0))
        .sum(dim=1)
        .mean()
    )
    torch.testing.assert_close(rloo_via_prim, rloo_ref)


def test_gspo_sequence_loss_cp_sharded_autograd_parity():
    from rlinf.utils.utils import seq_mean_token_mean, sequence_masked_mean

    def _gspo_loss(
        logprobs: torch.Tensor,
        old_logprobs: torch.Tensor,
        advantages: torch.Tensor,
        loss_mask: torch.Tensor,
        clip_low: float = 0.2,
        clip_high: float = 0.2,
    ) -> torch.Tensor:
        seq_log_ratio = sequence_masked_mean(
            logprobs - old_logprobs, loss_mask, dim=-1, keepdim=True
        )
        seq_ratio = seq_log_ratio.exp()
        pg1 = -advantages * seq_ratio
        pg2 = -advantages * torch.clamp(seq_ratio, 1.0 - clip_low, 1.0 + clip_high)
        return seq_mean_token_mean(torch.maximum(pg1, pg2), loss_mask)

    torch.manual_seed(7)
    base_lp = torch.randn(3, 8, dtype=torch.float32) * 0.1 - 1.0
    old_lp = base_lp.detach() + torch.randn(3, 8) * 0.05
    adv = torch.tensor([[1.2], [-0.7], [0.5]]).expand(3, 8).clone()
    # Include an all-zero padded row and valid tokens spanning both CP halves.
    mask = torch.tensor(
        [
            [False, True, True, True, True, True, False, False],
            [True, True, False, True, True, False, True, False],
            [False, False, False, False, False, False, False, False],
        ]
    )

    # Single-rank full-sequence reference.
    lp_full = base_lp.clone().detach().requires_grad_(True)
    loss_full = _gspo_loss(lp_full, old_lp, adv, mask)
    loss_full.backward()

    # Simulated 2-rank Megatron CP: postprocess_packed_seqs gathers full [B, T]
    # keeping autograd on the local shard and detaching the remote shard.
    lp_r0_local = base_lp[:, :4].clone().detach().requires_grad_(True)
    lp_r1_local = base_lp[:, 4:].clone().detach().requires_grad_(True)

    lp_r0_full = torch.cat([lp_r0_local, lp_r1_local.detach()], dim=-1)
    loss_r0 = _gspo_loss(lp_r0_full, old_lp, adv, mask)
    loss_r0.backward()

    lp_r1_full = torch.cat([lp_r0_local.detach(), lp_r1_local], dim=-1)
    loss_r1 = _gspo_loss(lp_r1_full, old_lp, adv, mask)
    loss_r1.backward()

    torch.testing.assert_close(loss_r0, loss_full)
    torch.testing.assert_close(loss_r1, loss_full)
    cp_grad = torch.cat([lp_r0_local.grad, lp_r1_local.grad], dim=-1)
    torch.testing.assert_close(cp_grad, lp_full.grad)
    assert torch.isfinite(cp_grad).all()
    torch.testing.assert_close(cp_grad[2], torch.zeros(8))


def test_build_policy_loss_kwargs_and_ppo_importance_sampling_flag():
    from omegaconf import OmegaConf

    from rlinf.algorithms.losses import compute_ppo_actor_loss
    from rlinf.algorithms.utils import build_policy_loss_kwargs

    logprobs = torch.tensor([[-0.5, -1.0], [-0.2, -0.8]], dtype=torch.float32)
    old_logprobs = torch.tensor([[-0.4, -1.1], [-0.3, -0.7]], dtype=torch.float32)
    rollout_logprobs = torch.tensor([[-0.9, -0.6], [-0.8, -0.2]], dtype=torch.float32)
    ref_logprobs = torch.tensor([[-0.6, -0.9], [-0.4, -0.9]], dtype=torch.float32)
    advantages = torch.tensor([[1.0, -0.5], [0.5, 1.5]], dtype=torch.float32)
    mask = torch.tensor([[True, True], [True, False]])

    cfg_off = OmegaConf.create(
        {
            "loss_type": "actor",
            "clip_ratio_low": 0.2,
            "clip_ratio_high": 0.2,
            "importance_sampling_fix": False,
        }
    )
    kwargs_off = build_policy_loss_kwargs(
        task_type="reasoning",
        algorithm_cfg=cfg_off,
        loss_agg_func=masked_mean,
        logprobs=logprobs,
        old_logprobs=old_logprobs,
        advantages=advantages,
        loss_mask=mask,
        ref_logprobs=ref_logprobs,
        rollout_logprobs=rollout_logprobs,
    )
    assert kwargs_off["ref_logprobs"] is ref_logprobs
    assert kwargs_off["rollout_logprobs"] is rollout_logprobs
    assert kwargs_off["importance_sampling_fix"] is False
    assert kwargs_off["importance_sampling_clip"] is None

    # Passing rollout_logprobs with importance_sampling_fix=False must NOT trigger IS.
    loss_off, metrics_off = compute_ppo_actor_loss(**kwargs_off)
    loss_no_rollout, metrics_no_rollout = compute_ppo_actor_loss(
        logprobs=logprobs,
        old_logprobs=old_logprobs,
        advantages=advantages,
        loss_mask=mask,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        loss_agg_func=masked_mean,
    )
    torch.testing.assert_close(loss_off, loss_no_rollout)
    assert "actor/importance_sampling_weight" not in metrics_off
    assert set(metrics_off.keys()) == set(metrics_no_rollout.keys())

    # importance_sampling_fix=True applies IS and emits IS metrics.
    cfg_on = OmegaConf.create(
        {
            "loss_type": "actor",
            "clip_ratio_low": 0.2,
            "clip_ratio_high": 0.2,
            "importance_sampling_fix": True,
            "importance_sampling_clip": 2.0,
        }
    )
    kwargs_on = build_policy_loss_kwargs(
        task_type="reasoning",
        algorithm_cfg=cfg_on,
        loss_agg_func=masked_mean,
        logprobs=logprobs,
        old_logprobs=old_logprobs,
        advantages=advantages,
        loss_mask=mask,
        ref_logprobs=ref_logprobs,
        rollout_logprobs=rollout_logprobs,
    )
    loss_on, metrics_on = compute_ppo_actor_loss(**kwargs_on)
    assert not torch.allclose(loss_on, loss_off)
    for key in (
        "actor/importance_sampling_weight",
        "actor/importance_sampling_weight_max",
        "actor/importance_sampling_clip_fraction",
        "actor/behav_approx_kl",
        "actor/recomputed_logprob_abs_diff",
    ):
        assert key in metrics_on

    # Missing rollout_logprobs or clip when importance_sampling_fix=True fails clearly.
    with pytest.raises(ValueError, match="rollout_logprobs is required"):
        compute_ppo_actor_loss(
            logprobs=logprobs,
            old_logprobs=old_logprobs,
            advantages=advantages,
            loss_mask=mask,
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
            importance_sampling_fix=True,
            importance_sampling_clip=2.0,
        )
    with pytest.raises(ValueError, match="importance_sampling_clip is required"):
        compute_ppo_actor_loss(
            logprobs=logprobs,
            old_logprobs=old_logprobs,
            rollout_logprobs=rollout_logprobs,
            advantages=advantages,
            loss_mask=mask,
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
            importance_sampling_fix=True,
        )

    # Masked non-finite / huge-magnitude rollout_logprobs and empty tensors stay finite.
    lp_inf = torch.tensor(
        [[-0.5, -1.0], [-0.2, -0.8]], dtype=torch.float32, requires_grad=True
    )
    old_inf = torch.tensor([[-0.4, 0.0], [-0.3, float("-inf")]], dtype=torch.float32)
    rollout_inf = torch.tensor(
        [[-0.9, -1000.0], [-0.8, float("-inf")]], dtype=torch.float32
    )
    mask_inf = torch.tensor([[True, False], [True, False]])
    loss_inf, metrics_inf = compute_ppo_actor_loss(
        logprobs=lp_inf,
        old_logprobs=old_inf,
        rollout_logprobs=rollout_inf,
        advantages=advantages,
        loss_mask=mask_inf,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        importance_sampling_fix=True,
        importance_sampling_clip=2.0,
    )
    loss_inf.backward()
    assert torch.isfinite(loss_inf)
    assert lp_inf.grad is not None and torch.isfinite(lp_inf.grad).all()
    for val in metrics_inf.values():
        assert torch.isfinite(val).all()

    empty_lp = torch.empty((2, 0), dtype=torch.float32, requires_grad=True)
    empty_loss, empty_metrics = compute_ppo_actor_loss(
        logprobs=empty_lp,
        old_logprobs=torch.empty((2, 0), dtype=torch.float32),
        rollout_logprobs=torch.empty((2, 0), dtype=torch.float32),
        advantages=torch.empty((2, 0), dtype=torch.float32),
        loss_mask=torch.empty((2, 0), dtype=torch.bool),
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        importance_sampling_fix=True,
        importance_sampling_clip=2.0,
    )
    assert torch.isfinite(empty_loss)
    assert empty_metrics["actor/importance_sampling_weight_max"].item() == 0.0

    # Non-string loss_agg_func raises ValueError (not AttributeError).
    from rlinf.algorithms.registry import get_loss_agg_func

    for bad_name in (123, True, None):
        with pytest.raises(ValueError, match="Unsupported loss aggregation method"):
            get_loss_agg_func(bad_name)


def test_megatron_actors_forward_ref_and_rollout_logprobs_and_handle_is_fix(
    megatron_cpu, monkeypatch
):
    from rlinf.algorithms.registry import (
        LOSS_REGISTRY,
        get_loss_agg_func,
        register_policy_loss,
    )
    from rlinf.workers.actor.megatron_actor_worker import MegatronActor

    make_worker, _ = megatron_cpu
    seen: list[dict] = []

    @register_policy_loss("test_mg_stage2_capture")
    def _capture_loss(
        logprobs,
        old_logprobs,
        advantages,
        loss_mask,
        loss_agg_func,
        ref_logprobs=None,
        rollout_logprobs=None,
        importance_sampling_fix=False,
        **kwargs,
    ):
        seen.append(
            {
                "ref_logprobs": ref_logprobs,
                "rollout_logprobs": rollout_logprobs,
                "importance_sampling_fix": importance_sampling_fix,
            }
        )
        loss = loss_agg_func(-logprobs * advantages, loss_mask)
        return loss, {"actor/policy_loss": loss.detach()}

    try:
        # 1. MAMegatronActor forwards ref_logprobs & rollout_logprobs and supports
        # importance_sampling_fix=True with both rollout and recomputed logprobs.
        ma_worker = make_worker("actor")
        ma_worker.cfg.algorithm.update(
            {
                "loss_type": "test_mg_stage2_capture",
                "loss_agg_func": "token-mean",
                "early_stop_imp_ratio": None,
                "importance_sampling_fix": False,
            }
        )
        ma_worker.loss_agg_func = get_loss_agg_func("token-mean")
        ma_worker.cfg.actor.model.encoder_seq_length = 4
        ma_worker.role_cfg.model.encoder_seq_length = 4
        ma_batch = {
            "input_ids": [torch.tensor([1, 2, 3, 4]), torch.tensor([2, 3, 4, 5])],
            "attention_mask": [torch.ones(4, dtype=torch.bool)] * 2,
            "position_ids": [torch.arange(4), torch.arange(4)],
            "response_mask": [
                torch.tensor([False, True, True, False]),
                torch.tensor([False, False, True, True]),
            ],
            "loss_scales": [torch.ones(4), torch.ones(4)],
            "advantages": [torch.full((4,), 0.5), torch.full((4,), -0.25)],
            "recomputed_logprobs": [torch.full((4,), -0.5), torch.full((4,), -0.4)],
            "rollout_logprobs": [torch.full((4,), -0.8), torch.full((4,), -0.7)],
            "ref_logprobs": [torch.full((4,), -0.6), torch.full((4,), -0.3)],
        }
        ma_out, ma_loss_fn = ma_worker.get_forward_step_func()(
            iter([copy.deepcopy(ma_batch)]), _TokenModel("actor")
        )
        ma_loss, _ = ma_loss_fn(ma_out)
        ma_loss.backward()
        assert seen[-1]["ref_logprobs"] is not None
        assert seen[-1]["rollout_logprobs"] is not None
        assert seen[-1]["importance_sampling_fix"] is False

        # Dynamic MAMegatronActor accepts importance_sampling_fix=True (including
        # IcePop mask bounds) and enforces both rollout_logprobs and recomputed_logprobs.
        ma_worker.cfg.algorithm.loss_type = "actor"
        ma_worker.cfg.algorithm.importance_sampling_fix = True
        ma_worker.cfg.algorithm.importance_sampling_clip = 2.0
        ma_worker.cfg.algorithm.importance_sampling_mask_low = 0.2
        ma_worker.cfg.algorithm.importance_sampling_mask_high = 5.0
        ma_out_is, ma_loss_fn_is = ma_worker.get_forward_step_func()(
            iter([copy.deepcopy(ma_batch)]), _TokenModel("actor")
        )
        ma_loss_is, ma_metrics_is = ma_loss_fn_is(ma_out_is)
        ma_loss_is.backward()
        assert "actor/importance_sampling_weight" in ma_metrics_is
        assert "actor/importance_sampling_masked_fraction" in ma_metrics_is
        assert "actor/behav_approx_kl" in ma_metrics_is
        bad_ma_batch = copy.deepcopy(ma_batch)
        del bad_ma_batch["recomputed_logprobs"]
        bad_out, bad_loss_fn = ma_worker.get_forward_step_func()(
            iter([bad_ma_batch]), _TokenModel("actor")
        )
        with pytest.raises(
            ValueError, match="requires both rollout_logprobs and recomputed_logprobs"
        ):
            bad_loss_fn(bad_out)

        # 2. Single-turn MegatronActor forwards ref_logprobs & rollout_logprobs
        # and delegates importance_sampling_fix to policy_loss.
        st_worker = object.__new__(MegatronActor)
        st_worker.cfg = OmegaConf.create(
            {
                "runner": {"task_type": "reasoning"},
                "algorithm": {
                    "loss_type": "test_mg_stage2_capture",
                    "loss_agg_func": "token-mean",
                    "use_valid_token_scale": False,
                    "sampling_params": {"temperature": 1.0},
                    "early_stop_imp_ratio": None,
                    "importance_sampling_fix": False,
                    "importance_sampling_clip": 2.0,
                },
                "actor": {"model": {"encoder_seq_length": 4}},
            }
        )
        st_worker.response_len = 3
        st_worker.variable_seq_lengths = False
        st_worker.enable_dynamic_batch_size = False
        st_worker.encoder_seq_length = 4
        st_worker.tokenizer = SimpleNamespace(eos_token_id=0)
        st_worker.transformer_config = SimpleNamespace(sequence_parallel=False)
        st_worker.return_loss = True
        st_worker.trains_mtp = False
        st_worker.lm_head_chunk_size = 0
        st_worker.calculate_entropy = False
        st_worker.kl_beta = 0
        st_worker.clip_ratio_c = None
        st_worker.clip_ratio_low = st_worker.clip_ratio_high = 0.2
        st_worker.num_microbatches = 1
        st_worker.loss_agg_func = get_loss_agg_func("token-mean")
        st_batch = {
            "input_ids": torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]]),
            "attention_mask": torch.ones((2, 4), dtype=torch.bool),
            "position_ids": torch.arange(4).unsqueeze(0).expand(2, 4).clone(),
            "response_mask": torch.tensor(
                [[False, True, True, False], [False, False, True, True]]
            ),
            "advantages": torch.full((2, 3), 0.5),
            "recomputed_logprobs": torch.full((2, 3), -0.4),
            "rollout_logprobs": torch.full((2, 3), -1.0),
            "ref_logprobs": torch.full((2, 3), -0.7),
        }
        st_out, st_loss_fn = st_worker.get_forward_step_func()(
            iter([copy.deepcopy(st_batch)]), _TokenModel("actor")
        )
        st_loss_fn(st_out)
        assert torch.equal(seen[-1]["ref_logprobs"], st_batch["ref_logprobs"])
        assert torch.equal(seen[-1]["rollout_logprobs"], st_batch["rollout_logprobs"])
        assert seen[-1]["importance_sampling_fix"] is False

        # Built-in actor loss with importance_sampling_fix=False vs True.
        st_worker.cfg.algorithm.loss_type = "actor"
        model_off = _TokenModel("actor")
        out_off, fn_off = st_worker.get_forward_step_func()(
            iter([copy.deepcopy(st_batch)]), model_off
        )
        loss_off, metrics_off = fn_off(out_off)
        assert "actor/importance_sampling_weight" not in metrics_off

        st_worker.cfg.algorithm.importance_sampling_fix = True
        model_on = _TokenModel("actor")
        model_on.load_state_dict(model_off.state_dict())
        out_on, fn_on = st_worker.get_forward_step_func()(
            iter([copy.deepcopy(st_batch)]), model_on
        )
        loss_on, metrics_on = fn_on(out_on)
        assert not torch.allclose(loss_on, loss_off)
        assert "actor/importance_sampling_weight" in metrics_on
        assert "actor/behav_approx_kl" in metrics_on

        # Missing rollout_logprobs raises ValueError when importance_sampling_fix=True.
        bad_batch = copy.deepcopy(st_batch)
        del bad_batch["rollout_logprobs"]
        out_bad, fn_bad = st_worker.get_forward_step_func()(
            iter([bad_batch]), _TokenModel("actor")
        )
        with pytest.raises(
            ValueError, match="requires both rollout_logprobs and recomputed_logprobs"
        ):
            fn_bad(out_bad)
    finally:
        LOSS_REGISTRY.pop("test_mg_stage2_capture", None)


def test_config_importance_sampling_validation_reasoning_and_dynamic(monkeypatch):
    from omegaconf import OmegaConf

    import rlinf.config as cfg_mod

    monkeypatch.setattr(cfg_mod, "validate_rollout_cfg", lambda rollout, *_: rollout)

    def _make_reasoning_is_cfg(
        *,
        loss_type: str = "actor",
        importance_sampling_fix: bool = True,
        importance_sampling_clip=2.0,
        dynamic: bool = False,
    ):
        return OmegaConf.create(
            {
                "runner": {"task_type": "reasoning", "seq_length": 64},
                "data": {"max_prompt_length": 16, "rollout_batch_size": 2},
                "rollout": {"return_logprobs": True},
                "actor": {"training_backend": "megatron"},
                "agentloop": {"is_dynamic_rollout_batch": dynamic},
                "algorithm": {
                    "adv_type": "grpo_dynamic" if dynamic else "grpo",
                    "loss_type": loss_type,
                    "group_size": 2,
                    "recompute_logprobs": False,
                    "importance_sampling_fix": importance_sampling_fix,
                    "importance_sampling_clip": importance_sampling_clip,
                },
            }
        )

    ok_cfg = cfg_mod.validate_reasoning_cfg(_make_reasoning_is_cfg())
    assert ok_cfg.algorithm.recompute_logprobs is True

    with pytest.raises(AssertionError, match="supports_importance_sampling_fix=True"):
        cfg_mod.validate_reasoning_cfg(_make_reasoning_is_cfg(loss_type="opd"))

    for bad_clip in (None, 0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(AssertionError, match="importance_sampling_clip"):
            cfg_mod.validate_reasoning_cfg(
                _make_reasoning_is_cfg(importance_sampling_clip=bad_clip)
            )

    # Dynamic rollout batch + importance_sampling_fix is supported on Megatron
    # (including IcePop bounds and Dr.GRPO) and still rejected on FSDP.
    dyn_mg_cfg = _make_reasoning_is_cfg(dynamic=True)
    dyn_mg_cfg.algorithm.importance_sampling_mask_low = 0.2
    dyn_mg_cfg.algorithm.importance_sampling_mask_high = 5.0
    dyn_mg_cfg.algorithm.grpo_normalize_std = False
    validated_dyn_mg = cfg_mod.validate_reasoning_cfg(dyn_mg_cfg)
    assert validated_dyn_mg.algorithm.recompute_logprobs is True

    bad_band_cfg = _make_reasoning_is_cfg(dynamic=True)
    bad_band_cfg.algorithm.importance_sampling_mask_low = 5.0
    bad_band_cfg.algorithm.importance_sampling_mask_high = 0.2
    with pytest.raises(ValueError, match="importance_sampling_mask_low"):
        cfg_mod.validate_reasoning_cfg(bad_band_cfg)

    for bad_bound in (0.0, -1.0, float("nan"), float("inf")):
        bad_bound_cfg = _make_reasoning_is_cfg(dynamic=True)
        bad_bound_cfg.algorithm.importance_sampling_mask_high = bad_bound
        with pytest.raises(ValueError, match="positive finite"):
            cfg_mod.validate_reasoning_cfg(bad_bound_cfg)

    dyn_fsdp_cfg = _make_reasoning_is_cfg(dynamic=True)
    dyn_fsdp_cfg.actor.training_backend = "fsdp"
    with pytest.raises(ValueError, match="actor.training_backend='megatron'"):
        cfg_mod.validate_reasoning_cfg(dyn_fsdp_cfg)

    # IcePop mask bounds require importance_sampling_fix=True.
    disabled_with_bounds = _make_reasoning_is_cfg(importance_sampling_fix=False)
    disabled_with_bounds.algorithm.importance_sampling_mask_low = 0.2
    with pytest.raises(ValueError, match="importance_sampling_fix=True"):
        cfg_mod.validate_reasoning_cfg(disabled_with_bounds)

    # Dr.GRPO toggle accepts both grpo and grpo_dynamic, rejects other estimators
    # and non-bool values, and ignores explicit None.
    for adv_type in ("grpo", "grpo_dynamic"):
        cfg_mod._validate_grpo_normalize_std_cfg(
            OmegaConf.create({"adv_type": adv_type, "grpo_normalize_std": False})
        )
    with pytest.raises(ValueError, match="grpo.*grpo_dynamic"):
        cfg_mod._validate_grpo_normalize_std_cfg(
            OmegaConf.create({"adv_type": "gae", "grpo_normalize_std": False})
        )
    with pytest.raises(ValueError, match="must be a bool"):
        cfg_mod._validate_grpo_normalize_std_cfg(
            OmegaConf.create({"adv_type": "grpo", "grpo_normalize_std": 0})
        )
    cfg_mod._validate_grpo_normalize_std_cfg(
        OmegaConf.create({"adv_type": "gae", "grpo_normalize_std": None})
    )

    from rlinf.algorithms.utils import build_dynamic_advantage_kwargs

    adv_kwargs = build_dynamic_advantage_kwargs(
        batch={
            "rewards": torch.tensor([1.0, 0.0]),
            "response_mask": [torch.tensor([True]), torch.tensor([True])],
            "idx_to_traj": [0, 1],
            "rollout_logprobs": [torch.tensor([0.0]), torch.tensor([0.0])],
        },
        algorithm_cfg=OmegaConf.create(
            {
                "adv_type": "grpo_dynamic",
                "group_size": 2,
                "grpo_normalize_std": None,
            }
        ),
        task_type="reasoning",
        device="cpu",
        kl_beta=0.0,
        kl_penalty_type="kl",
    )
    assert "grpo_normalize_std" not in adv_kwargs

    # Direct _validate_importance_sampling_cfg rejects dynamic non-Megatron.
    with pytest.raises(ValueError, match="actor.training_backend='megatron'"):
        cfg_mod._validate_importance_sampling_cfg(
            OmegaConf.create(
                {
                    "adv_type": "grpo_dynamic",
                    "loss_type": "actor",
                    "recompute_logprobs": True,
                    "importance_sampling_fix": True,
                    "importance_sampling_clip": 2.0,
                }
            ),
            is_dynamic_rollout_batch=True,
            training_backend="fsdp",
        )

    # SearchR1 allows recompute_logprobs=True + return_logprobs=True when
    # importance_sampling_fix=True, and still rejects that pair when fix=False.
    monkeypatch.setattr(cfg_mod, "Cluster", lambda: object())
    monkeypatch.setattr(
        cfg_mod,
        "ModelParallelComponentPlacement",
        lambda _cfg, _cluster: SimpleNamespace(is_collocated=True),
    )

    def _make_searchr1_cfg(*, importance_sampling_fix: bool):
        return OmegaConf.create(
            {
                "runner": {"synchronous": False},
                "data": {},
                "critic": {"use_critic_model": False},
                "reward": {"reward_type": "searchr1"},
                "rollout": {"return_logprobs": True},
                "actor": {"training_backend": "megatron"},
                "agentloop": {"is_dynamic_rollout_batch": True},
                "algorithm": {
                    "adv_type": "grpo_dynamic",
                    "recompute_logprobs": True,
                    "importance_sampling_fix": importance_sampling_fix,
                },
            }
        )

    cfg_mod.validate_searchr1_cfg(_make_searchr1_cfg(importance_sampling_fix=True))
    with pytest.raises(ValueError, match="return_logprobs"):
        cfg_mod.validate_searchr1_cfg(_make_searchr1_cfg(importance_sampling_fix=False))

    # runner.logprob_max_tokens_per_mbs validates positive int and Megatron RL tasks.
    for valid_task_type in ("reasoning", "coding_online_rl"):
        cfg_mod._validate_logprob_max_tokens_per_mbs(
            OmegaConf.create(
                {
                    "runner": {
                        "task_type": valid_task_type,
                        "logprob_max_tokens_per_mbs": 32768,
                    },
                    "actor": {"training_backend": "megatron"},
                }
            )
        )
    cfg_mod._validate_logprob_max_tokens_per_mbs(
        OmegaConf.create(
            {
                "runner": {"task_type": "sft", "logprob_max_tokens_per_mbs": None},
                "actor": {"training_backend": "fsdp"},
            }
        )
    )
    for bad_cap in (0, -1, True, 1.5, "8192"):
        with pytest.raises(ValueError, match="logprob_max_tokens_per_mbs"):
            cfg_mod._validate_logprob_max_tokens_per_mbs(
                OmegaConf.create(
                    {
                        "runner": {
                            "task_type": "reasoning",
                            "logprob_max_tokens_per_mbs": bad_cap,
                        },
                        "actor": {"training_backend": "megatron"},
                    }
                )
            )
    for bad_backend, bad_task_type in (
        ("fsdp", "reasoning"),
        ("megatron", "sft"),
        ("megatron", "reasoning_eval"),
    ):
        with pytest.raises(ValueError, match="Megatron RL"):
            cfg_mod._validate_logprob_max_tokens_per_mbs(
                OmegaConf.create(
                    {
                        "runner": {
                            "task_type": bad_task_type,
                            "logprob_max_tokens_per_mbs": 16384,
                        },
                        "actor": {"training_backend": bad_backend},
                    }
                )
            )


def test_safe_normalize_handles_single_valid_element():
    single_mask = torch.tensor([True, False, False])
    single_values = torch.tensor([5.0, 1.0, 2.0])
    normalized = safe_normalize(single_values, single_mask)
    assert torch.isfinite(normalized).all()
    assert normalized[0].item() == pytest.approx(0.0)

    multi_mask = torch.tensor([True, True, False])
    multi_values = torch.tensor([2.0, 4.0, 99.0])
    normalized_multi = safe_normalize(multi_values, multi_mask)
    expected_std = multi_values[multi_mask].std()
    expected = (multi_values - 3.0) / (expected_std + 1e-5)
    torch.testing.assert_close(normalized_multi, expected)


def test_resolve_clip_ratio_c_and_validate_ppo_clip_cfg(monkeypatch):
    import rlinf.config as cfg_mod
    from rlinf.algorithms.utils import resolve_clip_ratio_c

    assert resolve_clip_ratio_c(None) is None
    assert resolve_clip_ratio_c(3) == 3.0
    assert resolve_clip_ratio_c(3.5) == 3.5

    for bad in (1.0, 0.5, -1.0, float("inf"), float("nan"), True, False, "3.0"):
        with pytest.raises(ValueError, match="clip_ratio_c"):
            resolve_clip_ratio_c(bad)

    cfg_mod._validate_ppo_clip_cfg(OmegaConf.create({}))
    cfg_mod._validate_ppo_clip_cfg(OmegaConf.create({"clip_ratio_c": None}))
    cfg_mod._validate_ppo_clip_cfg(
        OmegaConf.create(
            {
                "clip_ratio_c": 3.0,
                "clip_log_ratio_min": -20.0,
                "clip_log_ratio_max": 20.0,
            }
        )
    )

    with pytest.raises(ValueError, match="clip_ratio_c"):
        cfg_mod._validate_ppo_clip_cfg(OmegaConf.create({"clip_ratio_c": 1.0}))
    for key in ("clip_log_ratio_min", "clip_log_ratio_max"):
        for bad in (float("inf"), float("nan"), True, "10"):
            with pytest.raises(ValueError, match=key):
                cfg_mod._validate_ppo_clip_cfg(OmegaConf.create({key: bad}))
    with pytest.raises(
        ValueError, match="clip_log_ratio_min <= algorithm.clip_log_ratio_max"
    ):
        cfg_mod._validate_ppo_clip_cfg(
            OmegaConf.create({"clip_log_ratio_min": 5.0, "clip_log_ratio_max": -5.0})
        )

    # Wiring checks: embodied, reasoning, and coding_online_rl validators each
    # reject invalid PPO clipping configs before launch.
    for bad_alg, match in (
        ({"clip_ratio_c": 1.0}, "clip_ratio_c"),
        (
            {"clip_log_ratio_min": 5.0, "clip_log_ratio_max": -5.0},
            "clip_log_ratio_min <= algorithm.clip_log_ratio_max",
        ),
    ):
        embodied_cfg = OmegaConf.create(
            {
                "runner": {"only_eval": False},
                "rollout": {"model": {}},
                "actor": {"model": {"model_type": "mlp_policy"}},
                "algorithm": bad_alg,
            }
        )
        with pytest.raises(ValueError, match=match):
            cfg_mod.validate_embodied_cfg(embodied_cfg)

    monkeypatch.setattr(cfg_mod, "validate_rollout_cfg", lambda rollout, *_: rollout)

    def _make_reasoning_clip_cfg(**alg_overrides):
        return OmegaConf.create(
            {
                "runner": {"task_type": "reasoning", "seq_length": 64},
                "data": {"max_prompt_length": 16, "rollout_batch_size": 2},
                "rollout": {"return_logprobs": True},
                "actor": {"training_backend": "megatron"},
                "algorithm": {
                    "adv_type": "grpo",
                    "loss_type": "actor",
                    "group_size": 2,
                    "recompute_logprobs": False,
                    **alg_overrides,
                },
            }
        )

    cfg_mod.validate_reasoning_cfg(
        _make_reasoning_clip_cfg(
            clip_ratio_c=3.0, clip_log_ratio_min=-20.0, clip_log_ratio_max=20.0
        )
    )
    with pytest.raises(ValueError, match="clip_ratio_c"):
        cfg_mod.validate_reasoning_cfg(_make_reasoning_clip_cfg(clip_ratio_c=1.0))
    with pytest.raises(
        ValueError, match="clip_log_ratio_min <= algorithm.clip_log_ratio_max"
    ):
        cfg_mod.validate_reasoning_cfg(
            _make_reasoning_clip_cfg(clip_log_ratio_min=5.0, clip_log_ratio_max=-5.0)
        )

    monkeypatch.setattr(cfg_mod, "Cluster", lambda: None)
    monkeypatch.setattr(
        cfg_mod,
        "ModelParallelComponentPlacement",
        lambda *_: SimpleNamespace(placement_mode=cfg_mod.PlacementMode.DISAGGREGATED),
    )
    coding_cfg = OmegaConf.create(
        {
            "runner": {"task_type": "coding_online_rl", "seq_length": 64},
            "data": {"max_prompt_length": 16, "rollout_batch_size": 2},
            "rollout": {
                "model": {"model_type": "qwen2.5"},
                "return_logprobs": False,
            },
            "actor": {"training_backend": "megatron"},
            "algorithm": {
                "loss_type": "actor",
                "group_size": 2,
                "recompute_logprobs": True,
                "clip_ratio_c": 1.0,
            },
        }
    )
    with pytest.raises(ValueError, match="clip_ratio_c"):
        cfg_mod.validate_coding_online_rl_cfg(coding_cfg)


def test_build_policy_loss_kwargs_unifies_clip_ratio_c_and_extra_kwargs():
    from rlinf.algorithms.utils import build_policy_loss_kwargs

    assert (
        inspect.signature(build_policy_loss_kwargs).parameters["clip_ratio_c"].default
        is None
    )

    t = torch.zeros((2, 2), dtype=torch.float32)
    mask = torch.ones((2, 2), dtype=torch.bool)

    omitted = build_policy_loss_kwargs(
        task_type="embodied",
        algorithm_cfg=OmegaConf.create(
            {"loss_type": "actor_critic", "clip_ratio_low": 0.2, "clip_ratio_high": 0.2}
        ),
        logprobs=t,
        old_logprobs=t,
        advantages=t,
        loss_mask=mask,
        fast_path_zero_loss_mask=False,
        critic_warmup=True,
        value_clip=0.2,
    )
    assert omitted["clip_ratio_c"] is None
    assert "loss_agg_func" not in omitted
    assert omitted["fast_path_zero_loss_mask"] is False
    assert omitted["critic_warmup"] is True
    assert omitted["value_clip"] == 0.2

    enabled = build_policy_loss_kwargs(
        task_type="embodied",
        algorithm_cfg=OmegaConf.create(
            {
                "loss_type": "actor",
                "clip_ratio_low": 0.2,
                "clip_ratio_high": 0.2,
                "clip_ratio_c": 3.0,
                "clip_log_ratio_min": -20.0,
                "clip_log_ratio_max": 20.0,
            }
        ),
        logprobs=t,
        old_logprobs=t,
        advantages=t,
        loss_mask=mask,
    )
    assert enabled["clip_ratio_c"] == 3.0
    assert enabled["clip_log_ratio_min"] == -20.0
    assert enabled["clip_log_ratio_max"] == 20.0

    # clip_ratio_c=None falls back to algorithm_cfg; explicit float overrides.
    from_cfg = build_policy_loss_kwargs(
        task_type="reasoning",
        algorithm_cfg=OmegaConf.create(
            {"loss_type": "actor", "ratio_clip_eps": 0.2, "clip_ratio_c": 3.0}
        ),
        loss_agg_func=masked_mean,
        logprobs=t,
        old_logprobs=t,
        advantages=t,
        loss_mask=mask,
        clip_ratio_c=None,
    )
    assert from_cfg["clip_ratio_c"] == 3.0
    assert from_cfg["loss_agg_func"] is masked_mean

    overridden = build_policy_loss_kwargs(
        task_type="reasoning",
        algorithm_cfg=OmegaConf.create(
            {"loss_type": "actor", "ratio_clip_eps": 0.2, "clip_ratio_c": None}
        ),
        loss_agg_func=masked_mean,
        logprobs=t,
        old_logprobs=t,
        advantages=t,
        loss_mask=mask,
        clip_ratio_c=2.5,
    )
    assert overridden["clip_ratio_c"] == 2.5

    # ratio_clip_eps fallback and non-PPO loss types without clip keys work cleanly.
    eps_only = build_policy_loss_kwargs(
        task_type="embodied",
        algorithm_cfg=OmegaConf.create({"loss_type": "actor", "ratio_clip_eps": 0.15}),
        logprobs=t,
        old_logprobs=t,
        advantages=t,
        loss_mask=mask,
    )
    assert eps_only["clip_ratio_low"] == 0.15
    assert eps_only["clip_ratio_high"] == 0.15
    assert eps_only["clip_ratio_c"] is None

    opd_kwargs = build_policy_loss_kwargs(
        task_type="embodied",
        algorithm_cfg=OmegaConf.create({"loss_type": "opd"}),
        logprobs=t,
        old_logprobs=t,
        advantages=t,
        loss_mask=mask,
    )
    assert opd_kwargs["clip_ratio_low"] is None
    assert opd_kwargs["clip_ratio_high"] is None
    assert opd_kwargs["clip_ratio_c"] is None

    with pytest.raises(ValueError, match="clip_ratio_c"):
        build_policy_loss_kwargs(
            task_type="reasoning",
            algorithm_cfg=OmegaConf.create(
                {"loss_type": "actor", "ratio_clip_eps": 0.2, "clip_ratio_c": 1.0}
            ),
            logprobs=t,
            old_logprobs=t,
            advantages=t,
            loss_mask=mask,
        )


def test_ppo_actor_losses_emit_dual_clip_fraction_and_validate_clip_ratio_c():
    from rlinf.algorithms.losses import (
        compute_decoupled_ppo_actor_loss,
        compute_ppo_actor_loss,
    )

    # First entry has ratio=4.0 with negative advantage (hits dual-clip at c=3.0);
    # second entry has ratio=1.0 with positive advantage (no dual-clip).
    old_logprobs = torch.zeros((1, 2), dtype=torch.float32)
    logprobs = torch.tensor([[math.log(4.0), 0.0]], dtype=torch.float32)
    advantages = torch.tensor([[-2.0, 1.0]], dtype=torch.float32)
    mask = torch.ones((1, 2), dtype=torch.bool)

    for loss_fn in (compute_ppo_actor_loss, compute_decoupled_ppo_actor_loss):
        loss_off, metrics_off = loss_fn(
            logprobs=logprobs,
            old_logprobs=old_logprobs,
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
            advantages=advantages,
            loss_mask=mask,
            clip_ratio_c=None,
        )
        loss_on, metrics_on = loss_fn(
            logprobs=logprobs,
            old_logprobs=old_logprobs,
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
            advantages=advantages,
            loss_mask=mask,
            clip_ratio_c=3.0,
        )
        assert metrics_off["actor/dual_clip_fraction"].item() == pytest.approx(0.0)
        assert metrics_on["actor/dual_clip_fraction"].item() == pytest.approx(0.5)
        assert loss_on.item() < loss_off.item()

        for bad in (1.0, float("inf"), float("nan")):
            with pytest.raises(ValueError, match="clip_ratio_c"):
                loss_fn(
                    logprobs=logprobs,
                    old_logprobs=old_logprobs,
                    clip_ratio_low=0.2,
                    clip_ratio_high=0.2,
                    advantages=advantages,
                    loss_mask=mask,
                    clip_ratio_c=bad,
                )

    # Zero-mask fast path still validates clip_ratio_c before returning early.
    zero_mask = torch.zeros((1, 2), dtype=torch.bool)
    _, zero_metrics = compute_ppo_actor_loss(
        logprobs=logprobs,
        old_logprobs=old_logprobs,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        advantages=advantages,
        loss_mask=zero_mask,
        clip_ratio_c=3.0,
        fast_path_zero_loss_mask=True,
    )
    assert zero_metrics["actor/dual_clip_fraction"].item() == pytest.approx(0.0)

    with pytest.raises(ValueError, match="clip_ratio_c"):
        compute_ppo_actor_loss(
            logprobs=logprobs,
            old_logprobs=old_logprobs,
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
            advantages=advantages,
            loss_mask=zero_mask,
            clip_ratio_c=0.5,
            fast_path_zero_loss_mask=True,
        )

    # Decoupled PPO honors clip_log_ratio_min / clip_log_ratio_max to prevent
    # exp overflow and NaN gradients.
    extreme_logprobs = torch.tensor(
        [[100.0, 100.0]], dtype=torch.float32, requires_grad=True
    )
    extreme_loss, extreme_metrics = compute_decoupled_ppo_actor_loss(
        logprobs=extreme_logprobs,
        old_logprobs=old_logprobs,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        advantages=torch.tensor([[1.0, -1.0]], dtype=torch.float32),
        loss_mask=mask,
        clip_log_ratio_min=-20.0,
        clip_log_ratio_max=20.0,
    )
    assert torch.isfinite(extreme_loss)
    assert torch.isfinite(extreme_metrics["actor/proximal_ratio"])
    extreme_loss.backward()
    assert extreme_logprobs.grad is not None
    assert torch.isfinite(extreme_logprobs.grad).all()

    _, clamped_metrics = compute_decoupled_ppo_actor_loss(
        logprobs=torch.tensor([[2.0, -2.0]], dtype=torch.float32),
        old_logprobs=old_logprobs,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        advantages=advantages,
        loss_mask=mask,
        clip_log_ratio_min=-0.5,
        clip_log_ratio_max=0.5,
    )
    assert clamped_metrics["actor/proximal_ratio"].item() == pytest.approx(
        0.5 * (math.exp(0.5) + math.exp(-0.5))
    )
    assert clamped_metrics["actor/proximal_approx_kl"].item() == pytest.approx(0.0)


def test_megatron_actor_init_resolves_optional_clip_ratio_c(monkeypatch):
    pytest.importorskip("megatron.training")
    from rlinf.workers.actor.megatron_actor_worker import MegatronActor
    from rlinf.workers.megatron_worker import MegatronWorker

    monkeypatch.setattr(
        MegatronWorker,
        "__init__",
        lambda self, cfg, placement, role="actor": setattr(self, "cfg", cfg),
    )

    def _make_cfg(**alg_overrides):
        return OmegaConf.create(
            {
                "algorithm": {
                    "calculate_entropy": False,
                    "entropy_bonus": 0.0,
                    "ratio_clip_eps": 0.2,
                    **alg_overrides,
                },
                "rollout": {"group_name": "RolloutGroup"},
            }
        )

    actor_omitted = MegatronActor(_make_cfg(), placement=None)
    assert actor_omitted.clip_ratio_c is None
    assert actor_omitted.clip_ratio_low == 0.2
    assert actor_omitted.clip_ratio_high == 0.2

    actor_enabled = MegatronActor(_make_cfg(clip_ratio_c=3.0), placement=None)
    assert actor_enabled.clip_ratio_c == 3.0

    with pytest.raises(ValueError, match="clip_ratio_c"):
        MegatronActor(_make_cfg(clip_ratio_c=1.0), placement=None)


@pytest.mark.parametrize(
    ("agg_name", "norm_constant"),
    [
        ("token-mean", None),
        ("seq-mean-token-mean", None),
        ("seq-mean-token-sum", None),
        ("seq-mean-token-sum-norm", None),
        ("seq-mean-token-sum-norm", 16.0),
    ],
)
def test_packed_row_sum_agg_func_matches_single_row_mean(agg_name, norm_constant):
    from rlinf.utils.utils import get_loss_agg_func, get_packed_row_sum_agg_func

    algo_cfg = (
        {"loss_agg_norm_constant": norm_constant} if norm_constant is not None else None
    )
    agg_fn = get_loss_agg_func(agg_name, algorithm_cfg=algo_cfg)
    packed_fn = get_packed_row_sum_agg_func(agg_fn)
    assert packed_fn is not None

    # 5 rows with uneven valid lengths, one all-masked dummy row, and non-zero masked entries.
    torch.manual_seed(0)
    values = torch.randn(5, 8, requires_grad=True)
    mask = torch.tensor(
        [
            [True, False, False, False, False, False, False, False],
            [True, True, True, True, True, True, False, False],
            [False, False, False, False, False, False, False, False],
            [True, True, False, False, False, False, False, False],
            [True, True, True, True, True, True, True, True],
        ]
    )
    masked_values = torch.where(mask, values, 999.0)

    # Reference: single-row (mbs=1) mean over all 5 rows.
    ref_losses = [
        agg_fn(masked_values[i : i + 1], mask[i : i + 1]) for i in range(len(values))
    ]
    ref_loss = torch.stack(ref_losses).mean()
    ref_grad = torch.autograd.grad(ref_loss, values, retain_graph=True)[0]

    # Packed into 2 uneven microbatches: 1 row in MB 0, 4 rows (incl. dummy) in MB 1.
    partitions = [[4], [0, 1, 2, 3]]
    scale = len(partitions) / len(values)
    packed_losses = [
        packed_fn(masked_values[part], mask[part]) * scale for part in partitions
    ]
    packed_loss = torch.stack(packed_losses).mean()
    packed_grad = torch.autograd.grad(packed_loss, values)[0]

    torch.testing.assert_close(packed_loss, ref_loss, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(packed_grad, ref_grad, atol=1e-6, rtol=1e-6)

    # Masked-out non-finite entries must not poison packed_fn.
    nan_values = torch.where(mask, values.detach(), float("nan"))
    assert torch.isfinite(packed_fn(nan_values, mask))


def test_packed_row_sum_agg_func_returns_none_for_custom_callable():
    from rlinf.utils.utils import get_packed_row_sum_agg_func

    assert get_packed_row_sum_agg_func(lambda v, m: (v * m).sum()) is None


def test_count_valid_tokens_and_microbatch_loss_context_modes():
    from rlinf.utils.utils import (
        build_microbatch_loss_context,
        count_valid_tokens,
        masked_mean,
        seq_mean_token_mean,
    )

    def _ctx(fn=masked_mean, *, dyn=True, num_rows=4, **kw):
        return build_microbatch_loss_context(
            fn,
            enable_dynamic_batch_size=dyn,
            num_microbatches=2,
            num_rows=num_rows,
            **kw,
        )

    # Shared token counter: dense, non-binary, ragged, empty, and device preservation.
    dense_mask = torch.tensor([[True, False], [True, True]])
    assert count_valid_tokens(dense_mask).item() == 3.0
    assert count_valid_tokens(dense_mask).device == dense_mask.device
    nb_mask = torch.tensor([[2.0, 0.0], [3.0, 0.0]])
    assert count_valid_tokens(nb_mask, "cpu").item() == 2.0
    ragged = [torch.tensor([2.0, 0.0]), torch.tensor([5.0])]
    assert count_valid_tokens(ragged).item() == 2.0
    assert count_valid_tokens([]).item() == 0.0

    # 1) packed_row_sum mode (explicit preserve_row_mean or seq-mean-*).
    row_ctx = _ctx(num_rows=5, preserve_row_mean=True)
    assert row_ctx.mode == "packed_row_sum"
    metrics = {
        "actor/policy_loss": torch.tensor(5.0),
        "actor/kl_loss": torch.tensor(2.5),
    }
    scaled = row_ctx.scale_loss_and_metrics(
        torch.tensor(10.0), metrics, torch.ones(2, 4, dtype=torch.bool)
    )
    assert scaled.item() == pytest.approx(4.0)
    assert metrics["actor/policy_loss"].item() == pytest.approx(2.0)
    assert metrics["actor/kl_loss"].item() == pytest.approx(1.0)
    assert _ctx(seq_mean_token_mean, num_rows=6, preserve_row_mean=False).mode == (
        "packed_row_sum"
    )

    # 2) token_mean mode evaluates lazy token counter once and scales loss + metrics.
    lazy_calls = 0

    def _lazy_tokens():
        nonlocal lazy_calls
        lazy_calls += 1
        return torch.tensor(10.0)

    tok_ctx = _ctx(
        global_valid_tokens=_lazy_tokens, dp_world_size=2, preserve_row_mean=False
    )
    assert tok_ctx.mode == "token_mean" and lazy_calls == 1
    # Static token-mean (dyn=False, preserve_row_mean=False) also uses global token_mean,
    # including single-MB multi-DP (dp_world_size > 1).
    static_tok_ctx = _ctx(dyn=False, global_valid_tokens=_lazy_tokens, dp_world_size=2)
    assert static_tok_ctx.mode == "token_mean" and lazy_calls == 2
    dp_single_mb = build_microbatch_loss_context(
        masked_mean,
        enable_dynamic_batch_size=False,
        num_microbatches=1,
        num_rows=4,
        global_valid_tokens=_lazy_tokens,
        dp_world_size=2,
    )
    assert dp_single_mb.mode == "token_mean" and lazy_calls == 3
    tok_mask = torch.tensor([[True, True, False], [True, False, False]])  # 3 tokens
    expected_scale = 3.0 / 10.0 * 2 * 2
    tok_metrics = {
        "actor/policy_loss": torch.tensor(3.0),
        "critic/value_loss": torch.tensor(2.0),
    }
    scaled_tok = tok_ctx.scale_loss_and_metrics(
        torch.tensor(3.0), tok_metrics, tok_mask
    )
    assert scaled_tok.item() == pytest.approx(3.0 * expected_scale)
    assert tok_metrics["actor/policy_loss"].item() == pytest.approx(
        3.0 * expected_scale
    )
    assert tok_metrics["critic/value_loss"].item() == pytest.approx(
        2.0 * expected_scale
    )

    # 3) use_valid_token_scale shares token_mean; handles non-binary masks and 0 * NaN.
    vts_ctx = _ctx(
        use_valid_token_scale=True, global_valid_tokens=10.0, dp_world_size=2
    )
    assert vts_ctx.mode == "token_mean"
    non_bool = torch.tensor([[2.0, 3.0, 0.0], [4.0, 0.0, 0.0]])  # 3 valid tokens
    nb_scaled = vts_ctx.scale_loss_and_metrics(
        torch.tensor(3.0), {"actor/policy_loss": torch.tensor(3.0)}, non_bool
    )
    assert nb_scaled.item() == pytest.approx(3.0 * expected_scale)

    nan_m = {
        "actor/policy_loss": torch.tensor(float("nan")),
        "actor/kl_loss": torch.tensor(float("inf")),
    }
    vts_ctx.scale_loss_and_metrics(
        torch.tensor(0.0), nan_m, torch.zeros(2, 3, dtype=torch.bool)
    )
    assert nan_m["actor/policy_loss"].item() == 0.0
    assert nan_m["actor/kl_loss"].item() == 0.0

    zero_ctx = _ctx(
        use_valid_token_scale=True, global_valid_tokens=0.0, dp_world_size=2
    )
    zero_m = {"actor/policy_loss": torch.tensor(float("nan"))}
    assert (
        zero_ctx.scale_loss_and_metrics(torch.tensor(3.0), zero_m, tok_mask).item()
        == 0.0
    )
    assert zero_m["actor/policy_loss"].item() == 0.0

    # 4) Non-token-mean, passthrough, and invalid configs must not call lazy callback.
    def _fail():
        raise AssertionError("lazy token counter should not run")

    assert _ctx(seq_mean_token_mean, global_valid_tokens=_fail).mode == "packed_row_sum"
    assert (
        build_microbatch_loss_context(
            seq_mean_token_mean,
            enable_dynamic_batch_size=False,
            num_microbatches=4,
            num_rows=4,
            global_valid_tokens=_fail,
        ).mode
        == "passthrough"
    )
    static_seq_ctx = _ctx(seq_mean_token_mean, dyn=False, global_valid_tokens=_fail)
    assert static_seq_ctx.mode == "packed_row_sum"
    # Static mbs=2 under seq-mean-token-mean with a padded row matches mbs=1 (1.75).
    pad_vals = torch.tensor([[1.0], [2.0], [4.0], [999.0]])
    pad_mask = torch.tensor([[True], [True], [True], [False]])
    mb_losses = [
        static_seq_ctx.scale_loss_and_metrics(
            static_seq_ctx.agg_func(pad_vals[s], pad_mask[s]), {}, pad_mask[s]
        )
        for s in (slice(0, 2), slice(2, 4))
    ]
    assert torch.stack(mb_losses).mean().item() == pytest.approx(1.75)
    assert (
        build_microbatch_loss_context(
            masked_mean,
            enable_dynamic_batch_size=False,
            num_microbatches=4,
            num_rows=4,
            preserve_row_mean=True,
            global_valid_tokens=_fail,
        ).mode
        == "passthrough"
    )
    assert (
        _ctx(dyn=False, preserve_row_mean=True, global_valid_tokens=_fail).mode
        == "packed_row_sum"
    )
    assert _ctx(dyn=False, num_rows=0, global_valid_tokens=_fail).mode == "passthrough"
    for dyn_1mb in (False, True):
        assert (
            build_microbatch_loss_context(
                masked_mean,
                enable_dynamic_batch_size=dyn_1mb,
                num_microbatches=1,
                num_rows=4,
                global_valid_tokens=_fail,
                dp_world_size=1,
            ).mode
            == "passthrough"
        )
    with pytest.raises(ValueError, match="token-mean"):
        _ctx(seq_mean_token_mean, use_valid_token_scale=True, global_valid_tokens=_fail)

    def custom_fn(v, m):
        return (v * m).sum()

    custom_ctx = _ctx(custom_fn, global_valid_tokens=_fail)
    assert custom_ctx.mode == "passthrough" and custom_ctx.agg_func is custom_fn


def test_validate_loss_agg_cfg_valid_token_scale_and_critic_conflicts():
    from omegaconf import OmegaConf

    from rlinf.config import _validate_loss_agg_cfg
    from rlinf.utils.utils import (
        build_microbatch_loss_context,
        build_worker_microbatch_loss_context,
        masked_mean,
    )

    def _val(alg, crit=None, task_type=None):
        _validate_loss_agg_cfg(
            OmegaConf.create(alg),
            None if crit is None else OmegaConf.create(crit),
            task_type=task_type,
        )

    for kw in (
        {"enable_dynamic_batch_size": True, "use_valid_token_scale": True},
        {"enable_dynamic_batch_size": True, "preserve_row_mean": False},
        {"enable_dynamic_batch_size": False, "preserve_row_mean": False},
    ):
        with pytest.raises(ValueError, match="global_valid_tokens"):
            build_microbatch_loss_context(
                masked_mean,
                num_microbatches=2,
                num_rows=4,
                global_valid_tokens=None,
                **kw,
            )

    def _reject(alg, err, **kw):
        with pytest.raises(ValueError, match=err):
            _val(alg, **kw)

    tm, sm, ls = "token-mean", "seq-mean-token-mean", ["group_level"]
    _reject(
        {"loss_agg_func": sm, "use_valid_token_scale": True}, "use_valid_token_scale"
    )
    _reject(
        {"loss_agg_func": tm, "use_valid_token_scale": True, "loss_scales": ls},
        "loss_scales",
    )
    _reject({"use_valid_token_scale": True, "loss_scales": ls}, "loss_scales")
    _reject(
        {"loss_agg_func": tm, "loss_scales": ls},
        "use_critic_model",
        crit={"use_critic_model": True},
    )
    _reject(
        {"loss_agg_func": tm, "use_valid_token_scale": True},
        "embodied",
        task_type="embodied",
    )
    for v in ("false", "true", 1, 0):
        _reject({"loss_agg_func": tm, "use_valid_token_scale": v}, "bool")

    _val({"loss_agg_func": tm, "loss_scales": []}, {"use_critic_model": True})
    _val({"loss_agg_func": sm, "use_valid_token_scale": None, "loss_scales": ls})
    _val({"loss_agg_func": tm, "use_valid_token_scale": False}, task_type="embodied")

    # Struct DictConfig omitting use_valid_token_scale must not raise ConfigAttributeError.
    struct_cfg = OmegaConf.create({"loss_agg_func": tm})
    OmegaConf.set_struct(struct_cfg, True)
    _validate_loss_agg_cfg(struct_cfg)
    mask = torch.tensor([[True, False], [True, True]])
    struct_ctx = build_worker_microbatch_loss_context(
        algorithm_cfg=struct_cfg,
        loss_agg_func=masked_mean,
        batch={"input_ids": torch.zeros(2, 2), "response_mask": mask},
        num_microbatches=2,
        enable_dynamic_batch_size=True,
        dp_size=1,
        get_response_mask=lambda b: b["response_mask"],
    )
    assert struct_ctx.mode == "token_mean"
    assert struct_ctx.global_valid_tokens.item() == pytest.approx(3.0)


def test_token_weighted_metrics_roundtrip_and_diagnostics():
    from rlinf.utils.metric_utils import (
        TOKEN_METRIC_WEIGHT_KEY,
        TOKEN_WEIGHTED_METRIC_KEYS,
        attach_token_weighted_metrics,
        finalize_token_weighted_metrics,
        pop_token_weighted_metrics,
    )

    assert {
        "actor/behav_approx_kl",
        "actor/rollout_train_kl",
        "actor/logprob_finite_fraction",
        "actor/logprob_delta_mean",
        "actor/logprob_delta_abs",
        "actor/logprob_new_mean",
        "actor/logprob_old_mean",
    }.issubset(TOKEN_WEIGHTED_METRIC_KEYS)

    # Non-binary float masks weight via .bool().
    non_bool_tw = {"actor/clip_fraction": torch.tensor(0.5)}
    attach_token_weighted_metrics(
        non_bool_tw, torch.tensor([[2.0, 3.0, 0.0], [4.0, 0.0, 0.0]])
    )
    assert non_bool_tw[TOKEN_METRIC_WEIGHT_KEY].item() == pytest.approx(3.0)
    assert non_bool_tw["actor/clip_fraction"].item() == pytest.approx(1.5)

    # Uneven MBs + None filtering + empty MB with NaN/Inf (0.0 * NaN guard).
    mb_keys = (
        "actor/clip_fraction",
        "actor/rollout_train_kl",
        "actor/logprob_delta_mean",
        "actor/final_loss",
    )
    mb_rows = [
        ((1.0, 0.4, -0.5, 0.5), [True, False]),
        ((0.0, 0.8, 0.3, 0.2), [True, True, True]),
        ((float("inf"), float("nan"), float("nan"), 0.0), [False, False]),
    ]
    mbs = []
    for vals, mask_vals in mb_rows:
        mb = {k: torch.tensor(v) for k, v in zip(mb_keys, vals)}
        attach_token_weighted_metrics(mb, torch.tensor(mask_vals))
        mbs.append(mb)
    combined = {k: [mbs[0][k], None, mbs[1][k], mbs[2][k]] for k in mbs[0]}
    popped = pop_token_weighted_metrics(combined)
    assert "actor/final_loss" in combined and TOKEN_METRIC_WEIGHT_KEY not in combined
    finalized = finalize_token_weighted_metrics(popped)
    assert finalized["actor/clip_fraction"] == pytest.approx(0.25)
    assert finalized["actor/rollout_train_kl"] == pytest.approx(0.7)
    assert finalized["actor/logprob_delta_mean"] == pytest.approx(0.1)
    assert finalize_token_weighted_metrics(
        {TOKEN_METRIC_WEIGHT_KEY: 0.0, "actor/clip_fraction": 0.0}
    ) == {"actor/clip_fraction": 0.0}

    # All-masked minibatch preserves 1.0 default for actor/logprob_finite_fraction.
    all_masked = {
        "actor/logprob_finite_fraction": torch.tensor(1.0),
        "actor/logprob_new_mean": torch.tensor(0.0),
        "actor/clip_fraction": torch.tensor(0.0),
    }
    attach_token_weighted_metrics(all_masked, torch.zeros(3, dtype=torch.bool))
    empty_final = finalize_token_weighted_metrics(
        pop_token_weighted_metrics({k: [v] for k, v in all_masked.items()})
    )
    assert empty_final == {
        "actor/logprob_finite_fraction": pytest.approx(1.0),
        "actor/logprob_new_mean": pytest.approx(0.0),
        "actor/clip_fraction": pytest.approx(0.0),
    }


def test_compute_ppo_critic_loss_handles_none_mask_with_non_default_agg():
    from rlinf.algorithms.losses import compute_ppo_critic_loss
    from rlinf.algorithms.utils import huber_loss
    from rlinf.utils.utils import (
        get_packed_row_sum_agg_func,
        masked_mean,
        masked_mean_ratio,
        seq_mean_token_mean,
    )

    values = torch.tensor([[0.2, 0.7, -0.1], [0.5, -0.3, 0.4]], requires_grad=True)
    prev_values = torch.tensor([[0.1, 0.2, 0.0], [0.4, 0.1, 0.3]])
    returns = torch.tensor([[0.8, 0.9, -0.2], [0.1, -0.6, 0.5]])
    ones_mask = torch.ones_like(values, dtype=torch.bool)

    def _critic(agg=masked_mean, mask=None, ratio=None):
        return compute_ppo_critic_loss(
            values=values,
            returns=returns,
            prev_values=prev_values,
            value_clip=0.2,
            huber_delta=10.0,
            loss_agg_func=agg,
            loss_mask=mask,
            loss_mask_ratio=ratio,
        )

    raw_loss = torch.max(
        huber_loss(returns - values, 10.0),
        huber_loss(
            returns - (prev_values + (values - prev_values).clamp(-0.2, 0.2)), 10.0
        ),
    )

    packed_agg = get_packed_row_sum_agg_func(seq_mean_token_mean)
    losses_by_agg, grads_by_agg = [], []
    for agg_fn in (seq_mean_token_mean, packed_agg):
        loss_none, m_none = _critic(agg_fn, None)
        loss_ones, m_ones = _critic(agg_fn, ones_mask)
        grad_none = torch.autograd.grad(loss_none, values, retain_graph=True)[0]
        grad_ones = torch.autograd.grad(loss_ones, values, retain_graph=True)[0]
        assert torch.isfinite(loss_none) and torch.isfinite(grad_none).all()
        assert grad_none.abs().max().item() > 0.0
        torch.testing.assert_close(loss_none, agg_fn(raw_loss, ones_mask))
        torch.testing.assert_close(loss_none, loss_ones)
        torch.testing.assert_close(grad_none, grad_ones)
        torch.testing.assert_close(
            m_none["critic/value_clip_ratio"], m_ones["critic/value_clip_ratio"]
        )
        losses_by_agg.append(loss_none)
        grads_by_agg.append(grad_none)
    # packed_row_sum sums across 2 rows, proving loss_agg_func is honored.
    torch.testing.assert_close(losses_by_agg[1], losses_by_agg[0] * 2.0)
    torch.testing.assert_close(grads_by_agg[1], grads_by_agg[0] * 2.0)

    # loss_agg_func=None defaults cleanly to masked_mean.
    torch.testing.assert_close(_critic(None, None)[0], masked_mean(raw_loss, ones_mask))

    # Embodied loss_mask_ratio routes through masked_mean_ratio for None and masks.
    ratio = torch.tensor([[0.5, 1.0, 2.0], [1.5, 0.5, 1.0]])
    loss_r_none, _ = _critic(seq_mean_token_mean, None, ratio)
    loss_r_ones, _ = _critic(seq_mean_token_mean, ones_mask, ratio)
    expected_ratio = masked_mean_ratio(raw_loss, ones_mask, ratio)
    torch.testing.assert_close(loss_r_none, expected_ratio)
    torch.testing.assert_close(loss_r_none, loss_r_ones)
    torch.testing.assert_close(
        torch.autograd.grad(loss_r_none, values, retain_graph=True)[0],
        torch.autograd.grad(expected_ratio, values, retain_graph=True)[0],
    )

    # Non-bool int64 mask and broadcastable [B, 1] mask match boolean masks.
    bool_mask = torch.tensor([[True, True, False], [True, False, False]])
    loss_bool, m_bool = _critic(masked_mean, bool_mask)
    loss_int, m_int = _critic(masked_mean, bool_mask.long())
    torch.testing.assert_close(loss_int, loss_bool)
    torch.testing.assert_close(
        m_int["critic/value_clip_ratio"], m_bool["critic/value_clip_ratio"]
    )
    bcast_mask = torch.tensor([[True], [False]])
    torch.testing.assert_close(
        _critic(masked_mean, bcast_mask)[0],
        _critic(masked_mean, bcast_mask.expand_as(values))[0],
    )


def _all_reduce_dict_gloo_avg_process(rank: int, init_file: str):
    from rlinf.scheduler import Worker
    from rlinf.utils.distributed import all_reduce_dict

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    # Gloo path must allocate on CPU without touching Worker.torch_platform.
    Worker.torch_platform = None
    try:
        values = (
            {"a": 1.0, "b": torch.tensor(2.0)}
            if rank == 0
            else {"a": 3.0, "b": torch.tensor(6.0)}
        )
        reduced = all_reduce_dict(values, op=dist.ReduceOp.AVG)
        assert reduced["a"] == pytest.approx(2.0)
        assert reduced["b"] == pytest.approx(4.0)

        int_vals = {"n": 2} if rank == 0 else {"n": 5}
        reduced_int = all_reduce_dict(int_vals, dtype=torch.int64, op=dist.ReduceOp.AVG)
        assert reduced_int["n"] == 3 and isinstance(reduced_int["n"], int)
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
def test_all_reduce_dict_emulates_avg_on_gloo(tmp_path):
    # 2-rank Gloo: AVG is emulated via SUM / world_size without touching Worker.torch_platform.
    _spawn_with_timeout(
        _all_reduce_dict_gloo_avg_process,
        args=(str(tmp_path / "gloo_avg_pg"),),
        nprocs=2,
    )


def test_reinforce_policy_loss_and_score_centering_math():
    import torch.nn.functional as F

    import rlinf.algorithms.losses  # noqa: F401
    from rlinf.algorithms.registry import get_loss_agg_func, policy_loss
    from rlinf.algorithms.score_centering import (
        build_score_centering_kwargs,
        gather_train_head_logprobs,
        score_centering_correction,
    )

    torch.manual_seed(0)
    # 1. On-policy heads produce exact zero correction and exact zero gradient from centering.
    train_lp = torch.log_softmax(torch.randn(5, 4), dim=-1).requires_grad_(True)
    corr_on, s_mass, t_mass = score_centering_correction(train_lp, train_lp.detach())
    assert torch.allclose(corr_on, torch.zeros_like(corr_on), atol=1e-6)
    assert torch.allclose(s_mass, t_mass, atol=1e-6)
    corr_on.sum().backward()
    assert torch.allclose(train_lp.grad, torch.zeros_like(train_lp), atol=1e-6)

    # 2. Off-policy heads yield closed-form residual * train_head_log_probs and live gradients.
    train_lp2 = torch.log_softmax(torch.randn(4, 3), dim=-1).requires_grad_(True)
    sampler_lp = torch.log_softmax(torch.randn(4, 3), dim=-1)
    corr_off, _, _ = score_centering_correction(train_lp2, sampler_lp)
    with torch.no_grad():
        p_t = train_lp2.to(torch.float64).exp()
        p_s = sampler_lp.to(torch.float64).exp()
        t_tail = (1.0 - p_t.sum(-1)).clamp_min(0.0)
        s_tail = (1.0 - p_s.sum(-1)).clamp_min(0.0)
        rho = torch.where(
            t_tail > 1e-6,
            (s_tail / t_tail.clamp_min(1e-6)).clamp(max=10.0),
            torch.ones_like(t_tail),
        )
        expected_residual = (p_s - rho.unsqueeze(-1) * p_t).to(torch.float32)
        expected_corr = (expected_residual * train_lp2).sum(-1)
    assert torch.allclose(corr_off, expected_corr, atol=1e-6)
    corr_off.sum().backward()
    assert torch.allclose(train_lp2.grad, expected_residual, atol=1e-6)

    # 3. Peaked trainer tokens (trainer_tail <= eps) and extreme tail ratios stay bounded
    # without FP32 catastrophic cancellation in logsumexp backward.
    peaked_logits = torch.tensor([[10.0, 9.152702, -30.0]], requires_grad=True)
    peaked_train_lp = F.log_softmax(peaked_logits, dim=-1)[:, :2]
    peaked_sampler_lp = torch.tensor([[0.6, 0.3]]).log()
    corr_peak, _, _ = score_centering_correction(peaked_train_lp, peaked_sampler_lp)
    assert torch.isfinite(corr_peak).all()
    assert float(corr_peak.abs().item()) < 5.0
    corr_peak.sum().backward()
    assert torch.isfinite(peaked_logits.grad).all()
    assert peaked_logits.grad[0, 0].item() < 0.0

    # Zero residual with -inf head log-prob stays finite (0.0) in forward & backward.
    inf_train_lp = torch.tensor([[0.0, float("-inf")]], requires_grad=True)
    inf_sampler_lp = torch.tensor([[0.0, float("-inf")]])
    corr_inf, _, _ = score_centering_correction(inf_train_lp, inf_sampler_lp)
    assert torch.isfinite(corr_inf).all()
    assert corr_inf.item() == pytest.approx(0.0)
    corr_inf.sum().backward()
    assert torch.isfinite(inf_train_lp.grad).all()
    assert torch.allclose(inf_train_lp.grad, torch.zeros_like(inf_train_lp))

    # 4. Registered REINFORCE policy loss works across all LOSS_AGG_REGISTRY aggregators
    # and custom 2-argument callables.
    lp_full = torch.randn(2, 5, requires_grad=True)
    adv_full = torch.tensor([[1.0, -0.5, 0.25, 0.0, 0.0], [0.5, 0.5, -1.0, 2.0, -0.25]])
    mask_full = torch.tensor(
        [
            [False, True, True, False, False],
            [False, True, True, True, True],
        ]
    )
    for agg_name in (
        "token-mean",
        "seq-mean-token-mean",
        "seq-mean-token-sum",
        "seq-mean-token-sum-norm",
    ):
        agg_fn = get_loss_agg_func(
            agg_name,
            default_norm_constant=5 if agg_name == "seq-mean-token-sum-norm" else None,
        )
        loss_val, metrics_val = policy_loss(
            loss_type="reinforce",
            task_type="reasoning",
            logprobs=lp_full,
            advantages=adv_full,
            loss_mask=mask_full,
            loss_agg_func=agg_fn,
        )
        assert torch.isfinite(loss_val)
        assert metrics_val["actor/ratio"].item() == pytest.approx(1.0)
        assert metrics_val["actor/clip_fraction"].item() == pytest.approx(0.0)

    custom_loss, _ = policy_loss(
        loss_type="REINFORCE",
        task_type="reasoning",
        logprobs=lp_full,
        advantages=adv_full,
        loss_mask=mask_full,
        loss_agg_func=lambda vals, mask: (vals * mask).sum(),
    )
    assert torch.allclose(
        custom_loss, (-adv_full * lp_full * mask_full).sum(), atol=1e-6
    )

    from rlinf.utils.utils import masked_mean_ratio

    emb_lp = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]], requires_grad=True)
    emb_adv = torch.ones_like(emb_lp)
    emb_mask = torch.ones_like(emb_lp, dtype=torch.bool)
    emb_ratio = torch.tensor([[2.0, 2.0], [0.5, 0.5]])
    emb_loss, emb_metrics = policy_loss(
        loss_type="reinforce",
        task_type="embodied",
        logprobs=emb_lp,
        old_logprobs=emb_lp.detach(),
        advantages=emb_adv,
        loss_mask=emb_mask,
        loss_mask_ratio=emb_ratio,
    )
    expected_emb = masked_mean_ratio(-emb_adv * emb_lp, emb_mask, emb_ratio)
    assert torch.allclose(emb_loss, expected_emb, atol=1e-6)
    assert emb_loss.item() == pytest.approx(3.875)
    assert emb_metrics["actor/policy_loss"] == pytest.approx(3.875)

    # 5. gather_train_head_logprobs matches log_softmax.gather in padded, packed, and
    # chunked modes, and handles 0-response rows gracefully.
    vocab = 11
    lengths = [2, 4, 6]
    padded_logits = torch.randn(3, 6, vocab, requires_grad=True)
    packed_logits = (
        torch.cat(
            [padded_logits[0, :2], padded_logits[1, :4], padded_logits[2, :6]], dim=0
        )
        .unsqueeze(0)
        .detach()
        .requires_grad_(True)
    )
    masks = [
        torch.tensor([False, False]),
        torch.tensor([False, False, True, True]),
        torch.tensor([False, False, False, True, True, True]),
    ]
    topk_ids = [
        torch.zeros((0, 3), dtype=torch.long),
        torch.tensor([[1, 3, 5], [2, 4, 6]]),
        torch.tensor([[0, 2, 7], [3, 8, 9], [1, 4, 10]]),
    ]
    heads_padded = gather_train_head_logprobs(
        padded_logits, masks, topk_ids, lengths=lengths, packed=False, chunk_size=2
    )
    heads_packed = gather_train_head_logprobs(
        packed_logits, masks, topk_ids, lengths=lengths, packed=True, chunk_size=2
    )
    assert heads_padded[0].shape == (0, 3)
    assert heads_packed[0].shape == (0, 3)
    for row_idx in (1, 2):
        resp_pos = masks[row_idx].nonzero(as_tuple=False).flatten()
        ref = F.log_softmax(padded_logits[row_idx, resp_pos - 1], dim=-1).gather(
            -1, topk_ids[row_idx]
        )
        assert torch.allclose(heads_padded[row_idx], ref, atol=1e-6)
        assert torch.allclose(heads_packed[row_idx], ref, atol=1e-6)

    # 6. build_score_centering_kwargs skips resp_pos == 0 and validates row count & shape.
    pos0_mask = torch.tensor([[True, True, False, False, False]])
    pos0_out = build_score_centering_kwargs(
        lp_full[:1],
        pos0_mask,
        [torch.tensor([[0.0, 0.0, 0.0], [-0.5, -1.2, -2.0]])],
        [torch.tensor([[-0.5, -1.0, -2.0], [-0.5, -1.2, -2.0]])],
        device="cpu",
    )
    assert pos0_out["sc_train_head_mass"][0, 0].item() == pytest.approx(0.0)
    assert pos0_out["sc_correction"][0, 0].item() == pytest.approx(0.0)
    assert pos0_out["sc_correction"][0, 1].item() == pytest.approx(0.0, abs=1e-6)

    with pytest.raises(RuntimeError, match="rollout_topk_ids"):
        build_score_centering_kwargs(
            lp_full,
            mask_full,
            None,
            [torch.zeros(2, 3), torch.zeros(4, 3)],
            device="cpu",
        )
    with pytest.raises(ValueError, match="row count mismatch"):
        build_score_centering_kwargs(
            lp_full,
            mask_full,
            [torch.zeros(2, 3)],
            [torch.zeros(2, 3)],
            device="cpu",
        )
    with pytest.raises(ValueError, match="head shape mismatch"):
        build_score_centering_kwargs(
            lp_full,
            mask_full,
            [torch.zeros(2, 3), torch.zeros(4, 3)],
            [torch.zeros(2, 1), torch.zeros(4, 3)],
            device="cpu",
        )

    # On CUDA, CPU rollout_topk_logprobs must be moved to device before indexing by CUDA valid mask.
    if torch.cuda.is_available():
        cuda_dev = torch.device("cuda:0")
        cuda_out = build_score_centering_kwargs(
            lp_full[:1].to(cuda_dev),
            pos0_mask.to(cuda_dev),
            [torch.tensor([[0.0, 0.0, 0.0], [-0.5, -1.2, -2.0]], device=cuda_dev)],
            [torch.tensor([[-0.5, -1.0, -2.0], [-0.5, -1.2, -2.0]], device="cpu")],
            device=cuda_dev,
        )
        assert cuda_out["sc_correction"].device == cuda_dev
        assert cuda_out["sc_correction"][0, 1].item() == pytest.approx(0.0, abs=1e-6)


def test_validate_score_centering_cfg(monkeypatch):
    from omegaconf import OmegaConf

    import rlinf.config as cfg_mod
    import rlinf.workers.agent.agent_loop as agent_loop_mod
    from rlinf.config import validate_reasoning_cfg, validate_score_centering_cfg
    from rlinf.scheduler import Worker
    from rlinf.workers.agent.agent_loop import AgentLoopWorker

    def _make_cfg(**overrides):
        base = {
            "runner": {"task_type": "reasoning"},
            "actor": {"training_backend": "fsdp"},
            "agentloop": {"is_dynamic_rollout_batch": True},
            "algorithm": {
                "score_centering": True,
                "loss_type": "reinforce",
                "loss_agg_func": "token-mean",
                "use_valid_token_scale": True,
                "importance_sampling_fix": False,
                "sampling_params": {
                    "temperature": 1.0,
                    "do_sample": True,
                    "use_greedy": False,
                    "top_p": 1.0,
                    "top_k": -1,
                    "min_p": 0.0,
                    "repetition_penalty": 1.0,
                },
            },
            "session_server": {"enable": True, "topk_log_probs": 8},
        }
        cfg = OmegaConf.create(base)
        for key, value in overrides.items():
            OmegaConf.update(cfg, key, value, merge=True)
        return cfg

    # Disabled score_centering passes; unified _validate_loss_agg_cfg accepts
    # case-insensitive token-mean valid-token scaling and rejects other aggregators.
    cfg_disabled = _make_cfg(
        **{
            "algorithm.score_centering": False,
            "algorithm.loss_type": "actor",
            "algorithm.loss_agg_func": "TOKEN-MEAN",
        }
    )
    assert validate_score_centering_cfg(cfg_disabled) is not None
    cfg_mod._validate_loss_agg_cfg(cfg_disabled.algorithm, task_type="reasoning")

    # Valid score_centering configs pass when session_server collects top-K logprobs.
    for valid_overrides in (
        {},
        {"algorithm.loss_type": "REINFORCE"},
        {"session_server.topk_log_probs": "16"},
        {
            "algorithm.sampling_params.top_p": None,
            "algorithm.sampling_params.top_k": None,
            "algorithm.sampling_params.min_p": None,
            "algorithm.sampling_params.repetition_penalty": None,
        },
        {
            "algorithm.sampling_params.temperature": 0.7,
            "rollout.sampling_params": {
                "temperature": 0.7,
                "do_sample": True,
                "top_p": 1.0,
                "top_k": -1,
                "repetition_penalty": 1.0,
            },
        },
    ):
        assert validate_score_centering_cfg(_make_cfg(**valid_overrides)) is not None

    # Eval-only configs consistently skip score-centering training validation.
    for eval_overrides in (
        {"runner.task_type": "embodied_eval"},
        {"runner.task_type": "reasoning_eval"},
        {"runner.task_type": "embodied", "runner.only_eval": True},
    ):
        assert validate_score_centering_cfg(_make_cfg(**eval_overrides)) is not None

    with pytest.raises(ValueError, match="session_server.enable=True"):
        validate_score_centering_cfg(_make_cfg(**{"session_server.enable": False}))

    for bad_topk, err_pat in (
        (0, "topk_log_probs > 0"),
        (-4, "topk_log_probs > 0"),
        (None, "topk_log_probs > 0"),
        (True, "must be an integer"),
        (1.5, "must be an integer"),
    ):
        with pytest.raises(ValueError, match=err_pat):
            validate_score_centering_cfg(
                _make_cfg(**{"session_server.topk_log_probs": bad_topk})
            )

    with pytest.raises(ValueError, match="algorithm.loss_type='reinforce'"):
        validate_score_centering_cfg(_make_cfg(**{"algorithm.loss_type": "actor"}))

    with pytest.raises(ValueError, match="importance_sampling_fix"):
        validate_score_centering_cfg(
            _make_cfg(**{"algorithm.importance_sampling_fix": True})
        )

    for bad_task in ("embodied", "sft", "offline", "coding_online_rl"):
        with pytest.raises(ValueError, match=bad_task):
            validate_score_centering_cfg(_make_cfg(**{"runner.task_type": bad_task}))

    with pytest.raises(ValueError, match="training_backend='fsdp'"):
        validate_score_centering_cfg(
            _make_cfg(**{"actor.training_backend": "megatron"})
        )

    with pytest.raises(ValueError, match="is_dynamic_rollout_batch=True"):
        validate_score_centering_cfg(
            _make_cfg(**{"agentloop.is_dynamic_rollout_batch": False})
        )

    with pytest.raises(ValueError, match="loss_agg_func='token-mean'"):
        cfg_mod._validate_loss_agg_cfg(
            _make_cfg(
                **{
                    "algorithm.score_centering": False,
                    "algorithm.use_valid_token_scale": True,
                    "algorithm.loss_agg_func": "seq-mean-token-mean",
                }
            ).algorithm,
            task_type="reasoning",
        )

    for bad_temp in (0.0, -0.5, None, True, False, float("nan"), float("inf"), "1.0"):
        with pytest.raises(ValueError, match="temperature"):
            validate_score_centering_cfg(
                _make_cfg(**{"algorithm.sampling_params.temperature": bad_temp})
            )

    for key, bad_val in (
        ("algorithm.sampling_params.do_sample", False),
        ("algorithm.sampling_params.use_greedy", True),
        ("algorithm.sampling_params.top_p", 0.9),
        ("algorithm.sampling_params.top_p", True),
        ("algorithm.sampling_params.top_k", 50),
        ("algorithm.sampling_params.top_k", True),
        ("algorithm.sampling_params.min_p", 0.05),
        ("algorithm.sampling_params.repetition_penalty", 1.1),
    ):
        with pytest.raises(ValueError, match="full-support"):
            validate_score_centering_cfg(_make_cfg(**{key: bad_val}))

    # rollout.sampling_params takes precedence over algorithm.sampling_params.
    for bad_rollout_sp, err_pat in (
        ({"temperature": 0.0}, "temperature"),
        ({"do_sample": False}, "do_sample=True"),
        ({"top_p": 0.5}, "top_p=1.0"),
        ({"top_k": 10}, "top_k=-1"),
        ({"temperature": 0.7}, "temperature to match"),
    ):
        with pytest.raises(ValueError, match=err_pat):
            validate_score_centering_cfg(
                _make_cfg(**{"rollout.sampling_params": bad_rollout_sp})
            )

    # When rollout.sampling_params is set, algorithm.sampling_params.temperature
    # must also be present and match so MAFSDPActor.forward_batch scales logits
    # with the same temperature instead of crashing at runtime.
    for extra_overrides in (
        {"algorithm.sampling_params.temperature": None},
        {"algorithm.sampling_params": None},
    ):
        with pytest.raises(ValueError, match="temperature to match"):
            validate_score_centering_cfg(
                _make_cfg(
                    **{"rollout.sampling_params": {"temperature": 0.7}},
                    **extra_overrides,
                )
            )
    cfg_missing_algo_sp = _make_cfg(**{"rollout.sampling_params": {"temperature": 0.7}})
    del cfg_missing_algo_sp.algorithm["sampling_params"]
    with pytest.raises(ValueError, match="temperature to match"):
        validate_score_centering_cfg(cfg_missing_algo_sp)
    cfg_missing_algo_temp = _make_cfg(
        **{"rollout.sampling_params": {"temperature": 0.7}}
    )
    del cfg_missing_algo_temp.algorithm.sampling_params["temperature"]
    with pytest.raises(ValueError, match="temperature to match"):
        validate_score_centering_cfg(cfg_missing_algo_temp)

    # validate_cfg runs validate_score_centering_cfg fail-fast before Cluster/AutoConfig
    # so importance_sampling_fix mutual exclusion and non-reasoning task rejection are reachable.
    with monkeypatch.context() as mp:

        def _forbid_cluster(*a, **kw):
            raise AssertionError("Cluster must not run before score_centering check")

        mp.setattr(cfg_mod, "Cluster", _forbid_cluster)
        for early_overrides, err_pat in (
            ({"algorithm.importance_sampling_fix": True}, "importance_sampling_fix"),
            ({"runner.task_type": "sft"}, "runner.task_type='reasoning'"),
        ):
            early_cfg = _make_cfg(**early_overrides)
            OmegaConf.update(early_cfg, "cluster", {}, merge=True)
            with pytest.raises(ValueError, match=err_pat):
                cfg_mod.validate_cfg(early_cfg)

    # validate_reasoning_cfg allows logprob-free REINFORCE only for MAFSDPActor
    # (fsdp + is_dynamic_rollout_batch=True), rejecting other actors.
    monkeypatch.setattr(cfg_mod, "validate_rollout_cfg", lambda rollout, *_: rollout)

    def _make_reasoning_cfg(backend: str, is_dynamic: bool):
        return OmegaConf.create(
            {
                "runner": {"task_type": "reasoning", "seq_length": 64},
                "data": {"max_prompt_length": 16, "rollout_batch_size": 2},
                "rollout": {"return_logprobs": False},
                "actor": {"training_backend": backend},
                "agentloop": {"is_dynamic_rollout_batch": is_dynamic},
                "algorithm": {
                    "adv_type": "grpo_dynamic",
                    "loss_type": "reinforce",
                    "group_size": 2,
                    "recompute_logprobs": False,
                },
            }
        )

    assert validate_reasoning_cfg(_make_reasoning_cfg("fsdp", True)) is not None
    for backend, is_dynamic in (
        ("fsdp", False),
        ("megatron", False),
        ("megatron", True),
    ):
        with pytest.raises(AssertionError, match="prev_logprobs"):
            validate_reasoning_cfg(_make_reasoning_cfg(backend, is_dynamic))

    # AgentLoopWorker honors explicit rollout.return_logprobs=False even when
    # algorithm.recompute_logprobs=False, falling back to not recompute_logprobs if absent.
    with monkeypatch.context() as mp:
        mp.setattr(Worker, "__init__", lambda self: None)
        mp.setattr(agent_loop_mod, "hf_tokenizer", lambda *a, **kw: None)

        def _make_agent_cfg(return_logprobs):
            rollout_cfg = {
                "model": {"model_path": "dummy", "trust_remote_code": False},
            }
            if return_logprobs is not None:
                rollout_cfg["return_logprobs"] = return_logprobs
            return OmegaConf.create(
                {
                    "runner": {"task_type": "reasoning"},
                    "agentloop": {
                        "print_outputs": False,
                        "is_dynamic_rollout_batch": False,
                    },
                    "algorithm": {"recompute_logprobs": False},
                    "rollout": rollout_cfg,
                }
            )

        for val, expected in ((False, False), (True, True), (None, True)):
            worker = object.__new__(AgentLoopWorker)
            AgentLoopWorker.__init__(worker, _make_agent_cfg(val), None)
            assert worker.return_logprobs is expected

    # validate_searchr1_cfg allows logprob-free REINFORCE for MAFSDPActor while
    # still rejecting mismatches (both True, non-REINFORCE, or non-FSDP).
    with monkeypatch.context() as mp:
        from types import SimpleNamespace

        mp.setattr(cfg_mod, "Cluster", lambda: object())
        mp.setattr(
            cfg_mod,
            "ModelParallelComponentPlacement",
            lambda *a, **kw: SimpleNamespace(is_collocated=True),
        )

        def _make_searchr1_cfg(
            *,
            backend: str = "fsdp",
            loss_type: str = "reinforce",
            recompute_logprobs: bool = False,
            return_logprobs: bool = False,
        ):
            return OmegaConf.create(
                {
                    "runner": {"task_type": "reasoning"},
                    "actor": {"training_backend": backend},
                    "agentloop": {
                        "is_dynamic_rollout_batch": True,
                        "agentic_tokenizer": "default",
                    },
                    "algorithm": {
                        "adv_type": "grpo_dynamic",
                        "loss_type": loss_type,
                        "recompute_logprobs": recompute_logprobs,
                    },
                    "rollout": {"return_logprobs": return_logprobs},
                    "reward": {"reward_type": "searchr1"},
                    "critic": {"use_critic_model": False},
                    "data": {},
                }
            )

        assert cfg_mod.validate_searchr1_cfg(_make_searchr1_cfg()) is not None
        assert (
            cfg_mod.validate_searchr1_cfg(_make_searchr1_cfg(loss_type="REINFORCE"))
            is not None
        )
        for bad_kwargs in (
            {"recompute_logprobs": True, "return_logprobs": True},
            {"loss_type": "actor"},
            {"backend": "megatron"},
        ):
            with pytest.raises(
                ValueError, match="SearchR1 requires rollout.return_logprobs"
            ):
                cfg_mod.validate_searchr1_cfg(_make_searchr1_cfg(**bad_kwargs))


class TestSGLangServerArgsConfig:
    """CPU-only tests for rollout.sglang validation, env resolution, and ServerArgs helpers."""

    @pytest.mark.parametrize(
        "sglang_options,with_actor,error_pattern",
        [
            ({"host": "0.0.0.0"}, False, "RLinf-managed field 'host'"),
            ({"pp_size": 2}, False, "RLinf-managed field 'pp_size'"),
            ({"api_key": "secret"}, False, "RLinf-managed field 'api_key'"),
            ({"tp_size": 4}, False, "configure 'rollout.tensor_parallel_size' instead"),
            (
                {"cuda_graph_max_bs_decode": 64},
                False,
                "configure 'rollout.cuda_graph_max_bs' instead",
            ),
            (
                {"backend_type": "engine", "env": {"SGLANG_MM_PRECOMPUTE_HASH": "1"}},
                False,
                "only supported with rollout.sglang.backend_type='server'",
            ),
            (
                {"backend_type": "server", "env": {"SGLANG_MM_PRECOMPUTE_HASH": 1}},
                False,
                "must be a string",
            ),
            (
                {"backend_type": "server", "env": {"CUDA_VISIBLE_DEVICES": "1"}},
                False,
                "scheduler-managed device visibility variable 'CUDA_VISIBLE_DEVICES'",
            ),
            (
                {"backend_type": "server", "env": {"ASCEND_RT_VISIBLE_DEVICES": "0"}},
                False,
                "scheduler-managed device visibility variable 'ASCEND_RT_VISIBLE_DEVICES'",
            ),
            (
                {
                    "speculative_algorithm": "NEXTN",
                    "speculative_accept_threshold_single": 0.9,
                },
                True,
                "speculative_accept_threshold_single == 1.0",
            ),
            (
                {
                    "speculative_algorithm": "NEXTN",
                    "speculative_accept_threshold_acc": 0.8,
                },
                True,
                "speculative_accept_threshold_acc == 1.0",
            ),
            (
                {
                    "speculative_algorithm": "NEXTN",
                    "speculative_accept_threshold_single": True,
                },
                True,
                "speculative_accept_threshold_single == 1.0",
            ),
            (
                {
                    "speculative_algorithm": "NEXTN",
                    "speculative_draft_load_format": "DUMMY",
                },
                True,
                "speculative_draft_load_format='dummy'",
            ),
            ({"attn_cp_size": 2}, True, "attn_cp_size > 1 is not supported"),
        ],
    )
    def test_validate_rollout_cfg_rejects_invalid_sglang_and_rl_options(
        self, sglang_options, with_actor, error_pattern
    ):
        from omegaconf import OmegaConf

        from rlinf.config import validate_rollout_cfg

        actor = (
            OmegaConf.create(
                {"training_backend": "fsdp", "model": {"model_type": "qwen2.5"}}
            )
            if with_actor
            else None
        )
        rollout = OmegaConf.create(
            {
                "model": {"model_type": "qwen2.5", "model_path": "/unused"},
                "sglang": sglang_options,
                "return_logprobs": True,
            }
        )
        with pytest.raises(ValueError, match=error_pattern):
            validate_rollout_cfg(rollout, OmegaConf.create({}), actor)

    def test_validate_rollout_cfg_accepts_passthrough_worker_http_eval_and_rejects_embodied(
        self,
    ):
        from omegaconf import OmegaConf

        from rlinf.config import validate_rollout_cfg

        actor = OmegaConf.create(
            {"training_backend": "fsdp", "model": {"model_type": "qwen2.5"}}
        )
        rollout = OmegaConf.create(
            {
                "model": {"model_type": "qwen2.5", "model_path": "/unused"},
                "sglang": {
                    "backend_type": "server",
                    "kv_cache_dtype": "fp8_e4m3",
                    "attn_cp_size": 1,
                    "env": {"SGLANG_MM_PRECOMPUTE_HASH": "1"},
                },
                "return_logprobs": True,
            }
        )
        result = validate_rollout_cfg(rollout, OmegaConf.create({}), actor)
        assert result.sglang.kv_cache_dtype == "fp8_e4m3"
        assert result.sglang.env.SGLANG_MM_PRECOMPUTE_HASH == "1"

        validate_rollout_cfg(
            OmegaConf.create(
                {
                    "model": {"model_type": "qwen2.5", "model_path": "/unused"},
                    "sglang": {
                        "serving_mode": "worker_http",
                        "backend_type": "engine",
                    },
                    "return_logprobs": True,
                }
            ),
            OmegaConf.create({}),
        )

        with pytest.raises(AssertionError, match="serving_mode"):
            validate_rollout_cfg(
                OmegaConf.create(
                    {
                        "model": {"model_type": "qwen2.5", "model_path": "/unused"},
                        "sglang": {"serving_mode": "embodied"},
                        "return_logprobs": False,
                    }
                ),
                OmegaConf.create({}),
            )

        validate_rollout_cfg(
            OmegaConf.create(
                {
                    "model": {"model_type": "qwen2.5", "model_path": "/unused"},
                    "sglang": {
                        "speculative_algorithm": "NEXTN",
                        "speculative_accept_threshold_single": 0.9,
                        "attn_cp_size": 2,
                    },
                    "return_logprobs": False,
                }
            ),
            OmegaConf.create({}),
        )

    def test_validate_reasoning_cfg_searchr1_ppo_defaults_server_before_env_check(
        self,
    ):
        from omegaconf import OmegaConf

        from rlinf.config import validate_reasoning_cfg

        def _make_cfg(
            *,
            synchronous: bool = True,
            actor_backend: str = "megatron",
            critic_backend: str = "megatron",
        ):
            return OmegaConf.create(
                {
                    "runner": {"seq_length": 2048, "synchronous": synchronous},
                    "data": {"rollout_batch_size": 4, "max_prompt_length": 512},
                    "algorithm": {
                        "group_size": 1,
                        "recompute_logprobs": False,
                    },
                    "reward": {"reward_type": "searchr1"},
                    "actor": {
                        "training_backend": actor_backend,
                        "model": {"model_type": "qwen2.5"},
                    },
                    "critic": {
                        "use_critic_model": True,
                        "training_backend": critic_backend,
                    },
                    "rollout": {
                        "rollout_backend": "sglang",
                        "model": {"model_type": "qwen2.5", "model_path": "/unused"},
                        "sglang": {"env": {"SGLANG_MM_PRECOMPUTE_HASH": "1"}},
                        "return_logprobs": True,
                    },
                }
            )

        validated = validate_reasoning_cfg(_make_cfg())
        assert validated.rollout.sglang.backend_type == "server"
        assert validated.rollout.sglang.env.SGLANG_MM_PRECOMPUTE_HASH == "1"

        # Non-synchronous or non-Megatron critic configs must not silently
        # rewrite backend_type to 'server'.
        for overrides in (
            {"synchronous": False},
            {"critic_backend": "fsdp"},
            {"actor_backend": "fsdp"},
        ):
            with pytest.raises(ValueError, match="backend_type='server'"):
                validate_reasoning_cfg(_make_cfg(**overrides))

    def test_validate_cfg_offload_draft_backup_uses_component_placement(
        self, monkeypatch
    ):
        from omegaconf import OmegaConf
        from test_placement import create_fake_cluster

        import rlinf.config as cfg_mod

        monkeypatch.setattr(cfg_mod, "validate_fsdp_cfg", lambda actor: actor)

        def _make_cfg(
            component_placement,
            *,
            auto_scheduler: bool = False,
            enforce_eager: bool = False,
            extra_sglang: dict | None = None,
        ):
            return OmegaConf.create(
                {
                    "runner": {
                        "task_type": "reasoning",
                        "seq_length": 2048,
                        "logger": {
                            "log_path": "/tmp/rlinf-test",
                            "experiment_name": "sglang-spec-placement",
                        },
                    },
                    "cluster": {
                        "num_nodes": 1,
                        "auto_scheduler": auto_scheduler,
                        "component_placement": component_placement,
                    },
                    "data": {"rollout_batch_size": 8, "max_prompt_length": 512},
                    "algorithm": {
                        "adv_type": "grpo",
                        "group_size": 2,
                        "recompute_logprobs": False,
                    },
                    "actor": {
                        "training_backend": "fsdp",
                        "model": {"model_type": "qwen2.5"},
                    },
                    "rollout": {
                        "rollout_backend": "sglang",
                        "model": {"model_type": "qwen2.5", "model_path": "/unused"},
                        "enforce_eager": enforce_eager,
                        "sglang": {
                            "backend_type": "server",
                            "speculative_algorithm": "EAGLE3",
                            "enable_draft_weights_cpu_backup": False,
                            **(extra_sglang or {}),
                        },
                        "return_logprobs": True,
                    },
                }
            )

        cluster_8gpu = create_fake_cluster(num_nodes=1, accelerators_per_node=8)
        monkeypatch.setattr(cfg_mod, "Cluster", lambda *a, **kw: cluster_8gpu)

        # Equivalent collocated spellings ("0-3" vs "0,1,2,3"), AUTO mode, and
        # multi-engine subset overlap all offload and must reject disabling
        # enable_draft_weights_cpu_backup.
        for placement, auto_scheduler in (
            ({"actor": "0-3", "rollout": "0,1,2,3"}, False),
            ({"actor": "0-3", "rollout": "4-7"}, True),
            ({"actor": "0-7", "rollout": "0-3", "rollout_1": "4-7"}, False),
        ):
            with pytest.raises(
                ValueError, match="cannot disable enable_draft_weights_cpu_backup"
            ):
                cfg_mod.validate_cfg(
                    _make_cfg(placement, auto_scheduler=auto_scheduler)
                )

        # Disaggregated placement (including comma-merged component keys) does
        # not offload and accepts explicit enable_draft_weights_cpu_backup=False.
        cfg_mod.validate_cfg(_make_cfg({"actor": "0-3", "rollout,reward": "4-7"}))

        # Collocated runs with enforce_eager=True or enable_weights_cpu_backup=True
        # also accept enable_draft_weights_cpu_backup=False.
        cfg_mod.validate_cfg(_make_cfg({"actor,rollout": "0-3"}, enforce_eager=True))
        cfg_mod.validate_cfg(
            _make_cfg(
                {"actor,rollout": "0-3"},
                extra_sglang={"enable_weights_cpu_backup": True},
            )
        )

        # Disaggregated placement across separate node_groups (same local ranks
        # 0-3 on different nodes) is physically disjoint and accepted.
        cluster_2node = create_fake_cluster(
            num_nodes=2,
            accelerators_per_node=4,
            extra_group_mapping={"train": [0], "gen": [1]},
        )
        monkeypatch.setattr(cfg_mod, "Cluster", lambda *a, **kw: cluster_2node)
        cfg_mod.validate_cfg(
            _make_cfg(
                {
                    "actor": {"node_group": "train", "placement": "0-3"},
                    "rollout": {"node_group": "gen", "placement": "0-3"},
                }
            )
        )

    def test_resolve_extra_env_and_session_keep_alive_conflict(self):
        from omegaconf import OmegaConf

        from rlinf.workers.rollout.sglang.server_args import (
            resolve_extra_env,
            validate_env,
        )

        sglang_cfg = OmegaConf.create(
            {
                "backend_type": "server",
                "env": {"SGLANG_MM_PRECOMPUTE_HASH": "1"},
            }
        )
        assert resolve_extra_env(sglang_cfg) == {"SGLANG_MM_PRECOMPUTE_HASH": "1"}
        assert resolve_extra_env(OmegaConf.create({"backend_type": "server"})) is None

        # Explicit user REQUEST_TIMEOUT takes precedence over session_server default.
        resolved = resolve_extra_env(
            OmegaConf.create(
                {
                    "backend_type": "server",
                    "env": {"REQUEST_TIMEOUT": "90"},
                }
            ),
            server_type="srt",
            session_server_enabled=True,
            engine_keep_alive_s=120,
            use_media_urls=True,
        )
        assert resolved["REQUEST_TIMEOUT"] == "90"
        assert resolved["SGLANG_TIMEOUT_KEEP_ALIVE"] == "120"

        with pytest.raises(ValueError, match="SGLANG_TIMEOUT_KEEP_ALIVE"):
            validate_env(
                {"SGLANG_TIMEOUT_KEEP_ALIVE": "90"},
                backend_type="server",
                session_server_enabled=True,
            )

        with pytest.raises(
            ValueError,
            match="scheduler-managed device visibility variable 'HIP_VISIBLE_DEVICES'",
        ):
            validate_env({"HIP_VISIBLE_DEVICES": "0"}, backend_type="server")

    def test_build_server_args_edge_cases(self):
        from rlinf.workers.rollout.sglang.server_args import build_server_args

        fields = {
            "model_path",
            "dtype",
            "load_format",
            "cuda_graph_max_bs",
            "enable_memory_saver",
            "attn_cp_size",
            "speculative_algorithm",
            "speculative_draft_load_format",
            "speculative_token_map",
            "speculative_accept_threshold_single",
            "enable_weights_cpu_backup",
            "enable_draft_weights_cpu_backup",
            "moe_a2a_backend",
            "log_level",
        }
        logs: list[str] = []
        base = {
            "model_path": "/unused",
            "dtype": "torch.bfloat16",
            "load_format": "dummy",
            "cuda_graph_max_bs": 32,
            "enable_memory_saver": True,
        }

        with pytest.raises(ValueError, match="valid_fields must be non-empty"):
            build_server_args(
                derived_args=base,
                sglang_cfg={},
                valid_fields=set(),
                sync_mtp=False,
                is_rl_weight_sync=True,
                will_offload=True,
                log_info=logs.append,
            )

        # Precision=None omits dtype rather than passing dtype=None so SGLang
        # keeps its native 'auto' default.
        none_dtype = build_server_args(
            derived_args={**base, "dtype": None},
            sglang_cfg={},
            valid_fields=fields,
            sync_mtp=False,
            is_rl_weight_sync=True,
            will_offload=False,
            log_info=logs.append,
        )
        assert "dtype" not in none_dtype

        # Context parallelism (attn_cp_size > 1) and mixed-case dummy draft
        # formats are rejected during RL weight sync, while eval permits
        # approximate acceptance thresholds and attn_cp_size > 1.
        with pytest.raises(ValueError, match="attn_cp_size > 1 is not supported"):
            build_server_args(
                derived_args=base,
                sglang_cfg={"attn_cp_size": 2},
                valid_fields=fields,
                sync_mtp=False,
                is_rl_weight_sync=True,
                will_offload=False,
                log_info=logs.append,
            )
        with pytest.raises(ValueError, match="speculative_draft_load_format='dummy'"):
            build_server_args(
                derived_args=base,
                sglang_cfg={
                    "speculative_algorithm": "NEXTN",
                    "speculative_draft_load_format": "Dummy",
                },
                valid_fields=fields,
                sync_mtp=False,
                is_rl_weight_sync=True,
                will_offload=False,
                log_info=logs.append,
            )
        eval_args = build_server_args(
            derived_args={**base, "load_format": "auto"},
            sglang_cfg={
                "attn_cp_size": 2,
                "speculative_algorithm": "NEXTN",
                "speculative_accept_threshold_single": 0.9,
            },
            valid_fields=fields,
            sync_mtp=False,
            is_rl_weight_sync=False,
            will_offload=False,
            log_info=logs.append,
        )
        assert eval_args["attn_cp_size"] == 2
        assert eval_args["speculative_accept_threshold_single"] == 0.9

        # EAGLE + speculative_token_map keeps load_format='auto' even when
        # speculative_draft_load_format is explicitly configured.
        for extra_opts in ({}, {"speculative_draft_load_format": "auto"}):
            eagle_map = build_server_args(
                derived_args=base,
                sglang_cfg={
                    "speculative_algorithm": "EAGLE",
                    "speculative_token_map": "/unused/frspec.pt",
                    **extra_opts,
                },
                valid_fields=fields,
                sync_mtp=False,
                is_rl_weight_sync=True,
                will_offload=True,
                log_info=logs.append,
            )
            assert eagle_map["load_format"] == "auto"
            assert eagle_map["enable_draft_weights_cpu_backup"] is True
            assert "moe_a2a_backend" not in eagle_map
            assert eagle_map["dtype"] == "bfloat16"

        # NGRAM has no draft weights; blank/"NONE" disables speculative decoding
        # and strips the field so SGLang does not see a non-None sentinel string.
        for alg in ("NGRAM", "", "  ", "NONE", "none"):
            res = build_server_args(
                derived_args=base,
                sglang_cfg={"speculative_algorithm": alg},
                valid_fields=fields,
                sync_mtp=False,
                is_rl_weight_sync=True,
                will_offload=True,
                log_info=logs.append,
            )
            assert res["load_format"] == "dummy"
            if alg == "NGRAM":
                assert res["speculative_algorithm"] == "NGRAM"
            else:
                assert "speculative_algorithm" not in res
            assert "speculative_draft_load_format" not in res
            assert "enable_draft_weights_cpu_backup" not in res

        # Collocated weight_reload='cpu' still offloads and needs draft CPU backup;
        # explicit enable_weights_cpu_backup=True satisfies draft preservation.
        cpu_reload = build_server_args(
            derived_args={**base, "load_format": "auto"},
            sglang_cfg={"speculative_algorithm": "NEXTN"},
            valid_fields=fields,
            sync_mtp=False,
            is_rl_weight_sync=False,
            will_offload=True,
            log_info=logs.append,
        )
        assert cpu_reload["enable_draft_weights_cpu_backup"] is True
        weights_backup = build_server_args(
            derived_args=base,
            sglang_cfg={
                "speculative_algorithm": "NEXTN",
                "enable_weights_cpu_backup": True,
                "enable_draft_weights_cpu_backup": False,
            },
            valid_fields=fields,
            sync_mtp=False,
            is_rl_weight_sync=True,
            will_offload=True,
            log_info=logs.append,
        )
        assert weights_backup["enable_weights_cpu_backup"] is True
        assert weights_backup["enable_draft_weights_cpu_backup"] is False

        # Missing enable_draft_weights_cpu_backup fails only when offloading.
        legacy_fields = set(fields)
        legacy_fields.discard("enable_draft_weights_cpu_backup")
        disagg = build_server_args(
            derived_args=base,
            sglang_cfg={"speculative_algorithm": "NEXTN"},
            valid_fields=legacy_fields,
            sync_mtp=False,
            is_rl_weight_sync=True,
            will_offload=False,
            log_info=logs.append,
        )
        assert disagg["speculative_draft_load_format"] == "auto"
        assert "enable_draft_weights_cpu_backup" not in disagg
        with pytest.raises(
            ValueError, match="requires enable_draft_weights_cpu_backup"
        ):
            build_server_args(
                derived_args=base,
                sglang_cfg={"speculative_algorithm": "NEXTN"},
                valid_fields=legacy_fields,
                sync_mtp=False,
                is_rl_weight_sync=True,
                will_offload=True,
                log_info=logs.append,
            )

    def test_run_sglang_server_extra_env_overrides_inherited_env(self, monkeypatch):
        import os
        import sys
        import types

        from rlinf.workers.rollout.sglang import process as process_mod

        monkeypatch.setenv("SGLANG_MM_PRECOMPUTE_HASH", "0")
        monkeypatch.setenv("SGLANG_TIMEOUT_KEEP_ALIVE", "5")
        monkeypatch.setattr(process_mod.os, "setpgrp", lambda: None)
        monkeypatch.setattr(process_mod, "_watch_parent", lambda _pid: None)

        captured_env: dict[str, str] = {}

        class _FakeServerArgs:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        def _fake_launch_server(server_args, pipe_finish_writer=None):
            captured_env["SGLANG_MM_PRECOMPUTE_HASH"] = os.environ[
                "SGLANG_MM_PRECOMPUTE_HASH"
            ]
            captured_env["SGLANG_TIMEOUT_KEEP_ALIVE"] = os.environ[
                "SGLANG_TIMEOUT_KEEP_ALIVE"
            ]
            if pipe_finish_writer is not None:
                pipe_finish_writer.send("ready")

        fake_sglang = types.ModuleType("sglang")
        fake_srt = types.ModuleType("sglang.srt")
        fake_entrypoints = types.ModuleType("sglang.srt.entrypoints")
        fake_http_server = types.ModuleType("sglang.srt.entrypoints.http_server")
        fake_http_server.launch_server = _fake_launch_server
        fake_http_server.app = SimpleNamespace(
            state=SimpleNamespace(reward_video_support=True)
        )
        fake_server_args_mod = types.ModuleType("sglang.srt.server_args")
        fake_server_args_mod.ServerArgs = _FakeServerArgs

        for mod_name, mod_obj in (
            ("sglang", fake_sglang),
            ("sglang.srt", fake_srt),
            ("sglang.srt.entrypoints", fake_entrypoints),
            ("sglang.srt.entrypoints.http_server", fake_http_server),
            ("sglang.srt.server_args", fake_server_args_mod),
        ):
            monkeypatch.setitem(sys.modules, mod_name, mod_obj)

        sent: list[object] = []

        class _FakePipe:
            def send(self, msg):
                sent.append(msg)

            def close(self):
                pass

        process_mod._run_sglang_server(
            server_type="srt",
            server_args_kwargs={"model_path": "/unused"},
            dist_port=0,
            ready_pipe=_FakePipe(),
            apply_rlinf_patch=False,
            dist_init_addr=None,
            extra_env={
                "SGLANG_MM_PRECOMPUTE_HASH": "1",
                "SGLANG_TIMEOUT_KEEP_ALIVE": "120",
            },
            parent_pid=os.getpid(),
        )
        assert captured_env == {
            "SGLANG_MM_PRECOMPUTE_HASH": "1",
            "SGLANG_TIMEOUT_KEEP_ALIVE": "120",
        }
        assert sent == ["ready"]


def _npu_ray_exit_bomb_worker(rank: int, marker_path: str) -> None:
    import atexit
    import types

    sys.modules["torch_npu"] = types.ModuleType("torch_npu")
    sys.modules["ray._raylet"] = types.ModuleType("ray._raylet")
    atexit.register(lambda: os.kill(os.getpid(), signal.SIGSEGV))
    Path(marker_path).write_text(f"rank-{rank}-ok", encoding="utf-8")


def _failing_spawn_worker(rank: int) -> None:
    raise ValueError(f"boom-{rank}")


def _hanging_spawn_worker(rank: int) -> None:
    del rank
    time.sleep(60)


@pytest.mark.skipif(not hasattr(signal, "SIGSEGV"), reason="POSIX SIGSEGV required")
def test_spawn_with_timeout_guards_npu_ray_exit_and_enforces_deadline(tmp_path: Path):
    """_spawn_with_timeout skips NPU/Ray exit races, propagates errors, and enforces deadlines."""
    marker = tmp_path / "ok.txt"
    _spawn_with_timeout(_npu_ray_exit_bomb_worker, args=(str(marker),), nprocs=1)
    assert marker.read_text(encoding="utf-8") == "rank-0-ok"

    with pytest.raises(Exception, match="boom-0"):
        _spawn_with_timeout(_failing_spawn_worker, nprocs=1, timeout_s=30.0)

    with pytest.raises(TimeoutError, match="_hanging_spawn_worker"):
        _spawn_with_timeout(_hanging_spawn_worker, nprocs=1, timeout_s=1.5)


def _worker_normalize_and_metrics(rank: int, world_size: int, init_file: str):
    from rlinf.utils.actor_batch_ops import normalize_ragged_advantages
    from rlinf.utils.distributed import compute_unified_rollout_metrics

    torch.distributed.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        pg = torch.distributed.group.WORLD
        # Case 1: both ranks have multi-turn data with distinct traj vs turn rewards
        if rank == 0:
            batch = {
                "input_ids": [
                    torch.tensor([1, 2, 3, 4]),
                    torch.tensor([1, 2, 3, 4, 5, 6]),
                ],
                "response_mask": [
                    torch.tensor([False, False, True, True]),
                    torch.tensor([False, False, False, False, True, True]),
                ],
                "advantages": [
                    torch.tensor([9.0, 9.0, 1.0, 3.0]),
                    torch.tensor([9.0, 9.0, 9.0, 9.0, 5.0, 7.0]),
                ],
                "values": [
                    torch.tensor([0.0, 0.0, 0.2, 0.4]),
                    torch.tensor([0.0, 0.0, 0.0, 0.0, 0.6, 0.8]),
                ],
                "prompt_lengths": torch.tensor([2, 4], dtype=torch.int32),
                "response_lengths": torch.tensor([2, 2], dtype=torch.int32),
                "rewards": torch.tensor([1.0, 1.0]),
                "is_end": torch.tensor([False, True]),
                "idx_to_traj": [0, 0],
            }
        else:
            batch = {
                "input_ids": [torch.tensor([7, 8, 9, 10, 11])],
                "response_mask": [
                    torch.tensor([False, True, True, True, True]),
                ],
                "advantages": [
                    torch.tensor([-5.0, 2.0, 4.0, 6.0, 8.0]),
                ],
                "values": [
                    torch.tensor([0.0, 0.1, 0.3, 0.5, 0.7]),
                ],
                "prompt_lengths": torch.tensor([1], dtype=torch.int32),
                "response_lengths": torch.tensor([4], dtype=torch.int32),
                "rewards": torch.tensor([0.0]),
                "is_end": torch.tensor([True]),
                "idx_to_traj": [0],
            }

        metrics, total_prompts, total_decodes = compute_unified_rollout_metrics(
            batch, data_parallel_group=pg
        )
        assert total_prompts.tolist() == [2, 4, 1]
        assert total_decodes.tolist() == [2, 2, 4]
        assert metrics["total_num_sequence"] == 3.0
        assert metrics["avg_turns_per_traj"] == pytest.approx(1.5)
        assert metrics["reward_scores_traj"] == pytest.approx(0.5)
        assert metrics["reward_scores_turn"] == pytest.approx(2.0 / 3.0)
        assert metrics["max_prompt_length"] == 4
        assert metrics["max_response_length"] == 4
        assert metrics["min_response_length"] == 2
        assert metrics["max_total_length"] == 6
        assert metrics["var_response_length"] == pytest.approx(
            torch.tensor([2.0, 2.0, 4.0]).var().item()
        )
        assert metrics["advantages_mean"] == pytest.approx(4.5)
        assert metrics["advantages_max"] == pytest.approx(8.0)
        assert metrics["advantages_min"] == pytest.approx(1.0)
        assert metrics["values_mean"] == pytest.approx(0.45)
        assert metrics["values_max"] == pytest.approx(0.8)
        assert metrics["values_min"] == pytest.approx(0.1)

        norm_adv = normalize_ragged_advantages(
            batch["advantages"], batch["response_mask"], dp_group=pg, device="cpu"
        )
        global_valid = torch.tensor(
            [1.0, 3.0, 5.0, 7.0, 2.0, 4.0, 6.0, 8.0], dtype=torch.float64
        )
        expected_mean = global_valid.mean()
        expected_rstd = torch.rsqrt(global_valid.var(unbiased=False) + 1e-5)
        for adv_in, mask, adv_out in zip(
            batch["advantages"], batch["response_mask"], norm_adv
        ):
            expected_row = torch.where(
                mask,
                ((adv_in.double() - expected_mean) * expected_rstd).float(),
                torch.zeros_like(adv_in),
            )
            torch.testing.assert_close(adv_out, expected_row, atol=1e-5, rtol=1e-5)

        # Case 2: rank 1 has zero rows AND omits "values" while rank 0 carries
        # "values"; collectives must stay symmetric with no deadlock or NaN.
        if rank == 1:
            empty_batch = {
                "input_ids": [],
                "response_mask": [],
                "advantages": [],
                "prompt_lengths": torch.empty(0, dtype=torch.int32),
                "response_lengths": torch.empty(0, dtype=torch.int32),
                "rewards": torch.empty(0, dtype=torch.float32),
                "is_end": torch.empty(0, dtype=torch.bool),
                "idx_to_traj": [],
            }
            empty_norm = normalize_ragged_advantages(
                empty_batch["advantages"],
                empty_batch["response_mask"],
                dp_group=pg,
                device="cpu",
            )
            assert empty_norm == []
            empty_metrics, _, _ = compute_unified_rollout_metrics(
                empty_batch, data_parallel_group=pg
            )
        else:
            _ = normalize_ragged_advantages(
                batch["advantages"], batch["response_mask"], dp_group=pg, device="cpu"
            )
            empty_metrics, _, _ = compute_unified_rollout_metrics(
                batch, data_parallel_group=pg
            )
        assert empty_metrics["total_num_sequence"] == 2.0
        assert empty_metrics["min_response_length"] == 2
        assert empty_metrics["values_max"] == pytest.approx(0.8)
        assert empty_metrics["values_min"] == pytest.approx(0.2)

        # Case 3: multi-rank REINFORCE++ via prepare_actor_step_batch with a
        # constant-reward rank preserves cross-DP relative signal (does not zero
        # rank 0 before global normalization).
        from rlinf.utils.actor_batch_ops import prepare_actor_step_batch

        reinpp_batch = {
            "input_ids": [torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6])],
            "response_mask": [
                torch.tensor([False, True, True]),
                torch.tensor([False, True, True]),
            ],
            "prompt_lengths": torch.tensor([1, 1], dtype=torch.int32),
            "response_lengths": torch.tensor([2, 2], dtype=torch.int32),
            "rewards": torch.tensor([1.0, 1.0] if rank == 0 else [0.0, 0.0]),
            "is_end": torch.tensor([True, True]),
            "idx_to_traj": [0, 1],
        }
        reinpp_cfg = OmegaConf.create(
            {
                "adv_type": "reinpp",
                "group_size": 2,
                "n_minibatches": 1,
                "normalize_advantages": True,
                "use_valid_token_scale": False,
            }
        )
        reinpp_prepared, reinpp_metrics = prepare_actor_step_batch(
            reinpp_batch,
            algorithm_cfg=reinpp_cfg,
            task_type="reasoning",
            device="cpu",
            dp_group=pg,
            dp_world_size=2,
            rollout_batch_size=2,
            compute_metrics=(rank == 0),
            metrics_group=None,
        )
        expected_sign = 1.0 if rank == 0 else -1.0
        for adv_row in reinpp_prepared["advantages"]:
            assert adv_row[0].item() == 0.0
            assert adv_row[1].item() == pytest.approx(expected_sign, abs=1e-4)
            assert adv_row[2].item() == pytest.approx(expected_sign, abs=1e-4)
        # metrics_group=None computes local-only metrics even when distributed is initialized
        # (so idle ranks skipping compute_metrics never deadlock).
        if rank == 0:
            assert reinpp_metrics is not None
            assert reinpp_metrics["total_num_sequence"] == 2.0
        else:
            assert reinpp_metrics is None

        # Case 4: non-zero-based and gapped idx_to_traj must count only present
        # trajectories (not max(idx_to_traj) + 1).
        if rank == 0:
            gapped_batch = {
                "input_ids": [torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6])],
                "response_mask": [
                    torch.tensor([False, True, True]),
                    torch.tensor([False, True, True]),
                ],
                "advantages": [
                    torch.tensor([0.0, 1.0, 1.0]),
                    torch.tensor([0.0, 1.0, 1.0]),
                ],
                "prompt_lengths": torch.tensor([1, 1], dtype=torch.int32),
                "response_lengths": torch.tensor([2, 2], dtype=torch.int32),
                "rewards": torch.tensor([0.8, 0.8]),
                "is_end": torch.tensor([False, True]),
                "idx_to_traj": [1, 1],
            }
        else:
            gapped_batch = {
                "input_ids": [
                    torch.tensor([1, 2]),
                    torch.tensor([3, 4, 5]),
                    torch.tensor([6, 7, 8]),
                ],
                "response_mask": [
                    torch.tensor([False, True]),
                    torch.tensor([False, True, True]),
                    torch.tensor([False, True, True]),
                ],
                "advantages": [
                    torch.tensor([0.0, 2.0]),
                    torch.tensor([0.0, 2.0, 2.0]),
                    torch.tensor([0.0, 2.0, 2.0]),
                ],
                "prompt_lengths": torch.tensor([1, 1, 1], dtype=torch.int32),
                "response_lengths": torch.tensor([1, 2, 2], dtype=torch.int32),
                "rewards": torch.tensor([1.0, 0.4, 0.4]),
                "is_end": torch.tensor([True, False, True]),
                "idx_to_traj": [0, 2, 2],
            }
        gapped_metrics, _, _ = compute_unified_rollout_metrics(
            gapped_batch, data_parallel_group=pg
        )
        assert gapped_metrics["total_num_sequence"] == 5.0
        assert gapped_metrics["avg_turns_per_traj"] == pytest.approx(5.0 / 3.0)
        assert gapped_metrics["reward_scores_traj"] == pytest.approx(2.2 / 3.0)
        assert gapped_metrics["reward_scores_turn"] == pytest.approx(3.4 / 5.0)
    finally:
        torch.distributed.destroy_process_group()


def test_actor_batch_ops_normalize_ragged_advantages_and_unified_metrics(tmp_path):
    init_file = str(tmp_path / "dist_norm_metrics")
    torch.multiprocessing.spawn(
        _worker_normalize_and_metrics,
        args=(2, init_file),
        nprocs=2,
        join=True,
    )


def _worker_balance_ragged_samples(rank: int, world_size: int, init_file: str):
    import rlinf.utils.actor_batch_ops as batch_ops_mod
    from rlinf.utils.actor_batch_ops import balance_ragged_samples
    from rlinf.utils.distributed import _exchange_chunked_all_to_all

    torch.distributed.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    orig_exchange = batch_ops_mod._exchange_chunked_all_to_all
    try:
        pg = torch.distributed.group.WORLD
        # Skewed lengths on rank 0 vs rank 1, including multimodal, topk, and 2D extra tensor.
        if rank == 0:
            lengths = [20, 18]
            batch = {
                "input_ids": [torch.arange(n, dtype=torch.long) for n in lengths],
                "response_mask": [torch.ones(n, dtype=torch.bool) for n in lengths],
                "advantages": [torch.full((n,), float(n)) for n in lengths],
                "prompt_lengths": torch.tensor([4, 4], dtype=torch.int32),
                "response_lengths": torch.tensor([16, 14], dtype=torch.int32),
                "rewards": torch.tensor([1.0, 2.0]),
                "is_end": torch.tensor([True, False]),
                "multi_modal_inputs": [{"pixel_values": torch.full((2, 3), 1.0)}, None],
                "rollout_topk_ids": [
                    torch.zeros((16, 2), dtype=torch.long),
                    torch.ones((14, 2), dtype=torch.long),
                ],
                "rollout_topk_logprobs": [
                    torch.full((16, 2), -0.5),
                    torch.full((14, 2), -0.25),
                ],
                "extra:vec": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            }
        else:
            lengths = [4, 2]
            batch = {
                "input_ids": [
                    torch.arange(100, 100 + n, dtype=torch.long) for n in lengths
                ],
                "response_mask": [torch.ones(n, dtype=torch.bool) for n in lengths],
                "advantages": [torch.full((n,), float(n)) for n in lengths],
                "prompt_lengths": torch.tensor([1, 1], dtype=torch.int32),
                "response_lengths": torch.tensor([3, 1], dtype=torch.int32),
                "rewards": torch.tensor([3.0, 4.0]),
                "is_end": torch.tensor([True, True]),
                "rollout_topk_ids": [
                    torch.full((3, 2), 2, dtype=torch.long),
                    torch.full((1, 2), 3, dtype=torch.long),
                ],
                "rollout_topk_logprobs": [
                    torch.full((3, 2), -0.1),
                    torch.full((1, 2), -0.2),
                ],
                "extra:vec": torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
            }

        # Force tiny chunk_bytes via the shared internal exchange helper to
        # exercise multi-round chunked all_to_all_single.
        batch_ops_mod._exchange_chunked_all_to_all = (
            lambda outgoing, group: _exchange_chunked_all_to_all(
                outgoing, group, chunk_bytes=64
            )
        )
        balanced = balance_ragged_samples(batch, pg)
        local_lengths = [len(row) for row in balanced["input_ids"]]
        assert len(local_lengths) == 2
        assert sum(local_lengths) == 22  # {20, 2} and {18, 4}
        assert balanced["extra:vec"].shape == (2, 2)
        for row_ids, adv, topk_ids, resp_len in zip(
            balanced["input_ids"],
            balanced["advantages"],
            balanced["rollout_topk_ids"],
            balanced["response_lengths"].tolist(),
        ):
            assert adv[0].item() == float(len(row_ids))
            assert topk_ids.shape == (resp_len, 2)

        # Uneven total rows (3 rows across 2 ranks, with rank 1 starting empty).
        if rank == 0:
            uneven_batch = {
                "input_ids": [
                    torch.arange(10, dtype=torch.long),
                    torch.arange(6, dtype=torch.long),
                    torch.arange(4, dtype=torch.long),
                ],
                "response_mask": [torch.ones(n, dtype=torch.bool) for n in (10, 6, 4)],
                "rewards": torch.tensor([1.0, 2.0, 3.0]),
            }
        else:
            uneven_batch = {
                "input_ids": [],
                "response_mask": [],
                "rewards": torch.empty(0, dtype=torch.float32),
            }
        batch_ops_mod._exchange_chunked_all_to_all = (
            lambda outgoing, group: _exchange_chunked_all_to_all(
                outgoing, group, chunk_bytes=32
            )
        )
        balanced_uneven = balance_ragged_samples(uneven_batch, pg)
        assert sum(len(row) for row in balanced_uneven["input_ids"]) == 10

        # Single row total across 2 ranks: empty receiver must omit multi_modal_inputs.
        if rank == 0:
            single_mm_batch = {
                "input_ids": [torch.arange(5, dtype=torch.long)],
                "response_mask": [torch.ones(5, dtype=torch.bool)],
                "rewards": torch.tensor([1.0]),
                "multi_modal_inputs": [{"pixel_values": torch.ones(1, 3)}],
            }
        else:
            single_mm_batch = {
                "input_ids": [],
                "response_mask": [],
                "rewards": torch.empty(0, dtype=torch.float32),
                "multi_modal_inputs": [],
            }
        balanced_single = balance_ragged_samples(single_mm_batch, pg)
        if rank == 1:
            assert balanced_single["input_ids"] == []
            assert "multi_modal_inputs" not in balanced_single

        # group_level + dp_balance_mode="sample" must preserve uniform 1/B_global
        # effective row weights across DP ranks when pre-balance counts differ.
        from rlinf.algorithms.registry import get_loss_scales
        from rlinf.utils.actor_batch_ops import prepare_actor_step_batch

        batch_ops_mod._exchange_chunked_all_to_all = orig_exchange
        gl_cfg = OmegaConf.create(
            {
                "adv_type": "grpo",
                "group_size": 2,
                "n_minibatches": 1,
                "normalize_advantages": False,
                "use_valid_token_scale": False,
            }
        )
        if rank == 0:
            gl_lengths = [10, 8, 6, 6, 4, 4]
            gl_batch = {
                "input_ids": [torch.arange(n, dtype=torch.long) for n in gl_lengths],
                "response_mask": [
                    torch.tensor([False] + [True] * (n - 1), dtype=torch.bool)
                    for n in gl_lengths
                ],
                "advantages": [
                    torch.tensor([0.0] + [1.0] * (n - 1), dtype=torch.float32)
                    for n in gl_lengths
                ],
                "prompt_lengths": torch.ones(6, dtype=torch.int32),
                "response_lengths": torch.tensor(
                    [n - 1 for n in gl_lengths], dtype=torch.int32
                ),
                "rewards": torch.ones(6, dtype=torch.float32),
                "is_end": torch.ones(6, dtype=torch.bool),
                "idx_to_traj": list(range(6)),
            }
        else:
            gl_lengths = [12, 2]
            gl_batch = {
                "input_ids": [torch.arange(n, dtype=torch.long) for n in gl_lengths],
                "response_mask": [
                    torch.tensor([False] + [True] * (n - 1), dtype=torch.bool)
                    for n in gl_lengths
                ],
                "advantages": [
                    torch.tensor([0.0] + [1.0] * (n - 1), dtype=torch.float32)
                    for n in gl_lengths
                ],
                "prompt_lengths": torch.ones(2, dtype=torch.int32),
                "response_lengths": torch.tensor(
                    [n - 1 for n in gl_lengths], dtype=torch.int32
                ),
                "rewards": torch.ones(2, dtype=torch.float32),
                "is_end": torch.ones(2, dtype=torch.bool),
                "idx_to_traj": [0, 1],
            }
        gl_prepared, _ = prepare_actor_step_batch(
            gl_batch,
            algorithm_cfg=gl_cfg,
            task_type="reasoning",
            device="cpu",
            dp_group=pg,
            dp_world_size=2,
            rollout_batch_size=4,
            loss_scale_fns=get_loss_scales(["group_level"]),
            dp_balance_mode="sample",
        )
        assert len(gl_prepared["input_ids"]) == 4
        assert not any(key.startswith("extra:") for key in gl_prepared)
        # B_global = 4 * 2 = 8; dp_world_size = 2; post_n = 4 =>
        # effective weight (1 / dp_world_size) * (1 / post_n) * adv = 1 / 8 => adv == 1.0.
        for adv_row, mask_row, scale_row in zip(
            gl_prepared["advantages"],
            gl_prepared["response_mask"],
            gl_prepared["loss_scales"],
        ):
            eff_row = (adv_row * scale_row)[mask_row]
            torch.testing.assert_close(eff_row, torch.ones_like(eff_row))

        # Same check with pack_traj=True folding 6 -> 4 rows on rank 0 vs 2 -> 2 on rank 1.
        if rank == 0:
            fold_batch = {
                "input_ids": [
                    torch.tensor([1, 2, 3]),
                    torch.tensor([1, 2, 3, 4, 5, 6]),
                    torch.tensor([10, 11, 12]),
                    torch.tensor([10, 11, 12, 13, 14, 15]),
                    torch.tensor([20, 21, 22]),
                    torch.tensor([30, 31, 32]),
                ],
                "response_mask": [
                    torch.tensor([False, True, True]),
                    torch.tensor([False, False, False, False, True, True]),
                    torch.tensor([False, True, True]),
                    torch.tensor([False, False, False, False, True, True]),
                    torch.tensor([False, True, True]),
                    torch.tensor([False, True, True]),
                ],
                "advantages": [
                    torch.tensor([0.0, 1.0, 1.0]),
                    torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0]),
                    torch.tensor([0.0, 1.0, 1.0]),
                    torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0]),
                    torch.tensor([0.0, 1.0, 1.0]),
                    torch.tensor([0.0, 1.0, 1.0]),
                ],
                "prompt_lengths": torch.tensor([1, 4, 1, 4, 1, 1], dtype=torch.int32),
                "response_lengths": torch.tensor([2, 2, 2, 2, 2, 2], dtype=torch.int32),
                "rewards": torch.ones(6, dtype=torch.float32),
                "is_end": torch.tensor([False, True, False, True, True, True]),
                "idx_to_traj": [0, 0, 1, 1, 2, 3],
            }
        else:
            fold_batch = {
                "input_ids": [
                    torch.tensor([40, 41, 42]),
                    torch.tensor([50, 51, 52]),
                ],
                "response_mask": [
                    torch.tensor([False, True, True]),
                    torch.tensor([False, True, True]),
                ],
                "advantages": [
                    torch.tensor([0.0, 1.0, 1.0]),
                    torch.tensor([0.0, 1.0, 1.0]),
                ],
                "prompt_lengths": torch.tensor([1, 1], dtype=torch.int32),
                "response_lengths": torch.tensor([2, 2], dtype=torch.int32),
                "rewards": torch.ones(2, dtype=torch.float32),
                "is_end": torch.tensor([True, True]),
                "idx_to_traj": [0, 1],
            }
        fold_prepared, _ = prepare_actor_step_batch(
            fold_batch,
            algorithm_cfg=gl_cfg,
            task_type="reasoning",
            device="cpu",
            dp_group=pg,
            dp_world_size=2,
            rollout_batch_size=4,
            loss_scale_fns=get_loss_scales(["group_level"]),
            pack_traj=True,
            dp_balance_mode="sample",
        )
        assert len(fold_prepared["input_ids"]) == 3
        # B_global = 8, dp_world_size = 2, post_n = 3 =>
        # 1-turn row (2 valid tokens): adv * scale = 3 * 2 / 8 = 0.75 (weight 1/8);
        # 2-turn folded row (4 valid tokens, 2 per turn): adv * scale = 1.5 (weight 2/8).
        for adv_row, mask_row, scale_row in zip(
            fold_prepared["advantages"],
            fold_prepared["response_mask"],
            fold_prepared["loss_scales"],
        ):
            eff_row = (adv_row * scale_row)[mask_row]
            expected_val = 1.5 if int(mask_row.sum().item()) == 4 else 0.75
            torch.testing.assert_close(eff_row, torch.full_like(eff_row, expected_val))

        # Combining prior cross-rank group DP balancing (extra:source_dp) with
        # dp_balance_mode="sample" + group_level must fail symmetrically across
        # ALL ranks even when only rank 1 holds a remote row (no deadlock).
        conflict_batch = {
            "input_ids": [torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6])],
            "response_mask": [
                torch.tensor([False, True, True]),
                torch.tensor([False, True, True]),
            ],
            "advantages": [
                torch.tensor([0.0, 1.0, 1.0]),
                torch.tensor([0.0, 1.0, 1.0]),
            ],
            "prompt_lengths": torch.tensor([1, 1], dtype=torch.int32),
            "response_lengths": torch.tensor([2, 2], dtype=torch.int32),
            "rewards": torch.ones(2, dtype=torch.float32),
            "is_end": torch.tensor([True, True]),
            "idx_to_traj": [0, 1],
            "extra:source_dp": torch.tensor(
                [0, 0] if rank == 0 else [0, 1], dtype=torch.long
            ),
        }
        with pytest.raises(ValueError, match="extra:source_dp"):
            prepare_actor_step_batch(
                conflict_batch,
                algorithm_cfg=gl_cfg,
                task_type="reasoning",
                device="cpu",
                dp_group=pg,
                dp_world_size=2,
                rollout_batch_size=2,
                loss_scale_fns=get_loss_scales(["group_level"]),
                dp_balance_mode="sample",
            )

        # Empty rank with an extra empty placeholder column must not inject that
        # column into post-exchange schema or cause spurious schema mismatch errors.
        if rank == 0:
            empty_extra_col_batch = {
                "input_ids": [torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6, 7])],
                "response_mask": [
                    torch.tensor([False, True, True]),
                    torch.tensor([False, True, True, True]),
                ],
                "advantages": [
                    torch.tensor([0.0, 1.0, 1.0]),
                    torch.tensor([0.0, 1.0, 1.0, 1.0]),
                ],
            }
        else:
            empty_extra_col_batch = {
                "input_ids": [],
                "response_mask": [],
                "advantages": [],
                "returns": [],
            }
        balanced_no_spurious = balance_ragged_samples(empty_extra_col_batch, pg)
        assert len(balanced_no_spurious["input_ids"]) == 1
        assert "returns" not in balanced_no_spurious

        # Cross-rank non-multimodal schema mismatch in balance_ragged_samples raises.
        mismatch_batch = {
            "input_ids": [torch.tensor([1, 2, 3])],
            "response_mask": [torch.tensor([False, True, True])],
            "advantages": [torch.tensor([0.0, 1.0, 1.0])],
        }
        if rank == 0:
            mismatch_batch["returns"] = [torch.tensor([0.0, 2.0, 2.0])]
        with pytest.raises(ValueError, match="Cross-rank schema mismatch"):
            balance_ragged_samples(mismatch_batch, pg)

        # Empty rank with critic-backed adv_type="gae" initializes returns=[].
        if rank == 0:
            gae_empty_rank_batch = {
                "input_ids": [torch.tensor([1, 2, 3])],
                "response_mask": [torch.tensor([False, True, True])],
                "values": [torch.tensor([0.0, 0.2, 0.3])],
                "prompt_lengths": torch.tensor([1], dtype=torch.int32),
                "response_lengths": torch.tensor([2], dtype=torch.int32),
                "rewards": torch.tensor([1.0]),
                "is_end": torch.tensor([True]),
                "idx_to_traj": [0],
            }
        else:
            gae_empty_rank_batch = {
                "input_ids": [],
                "response_mask": [],
                "values": [],
                "prompt_lengths": torch.empty(0, dtype=torch.int32),
                "response_lengths": torch.empty(0, dtype=torch.int32),
                "rewards": torch.empty(0, dtype=torch.float32),
                "is_end": torch.empty(0, dtype=torch.bool),
                "idx_to_traj": [],
            }
        gae_cfg = OmegaConf.create(
            {
                "adv_type": "gae",
                "group_size": 1,
                "n_minibatches": 1,
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "normalize_advantages": False,
                "use_valid_token_scale": False,
            }
        )
        gae_prepared, _ = prepare_actor_step_batch(
            gae_empty_rank_batch,
            algorithm_cfg=gae_cfg,
            task_type="reasoning",
            device="cpu",
            dp_group=pg,
            dp_world_size=2,
            rollout_batch_size=1,
            dp_balance_mode="none",
        )
        assert "returns" in gae_prepared
        if rank == 1:
            assert gae_prepared["returns"] == []
    finally:
        batch_ops_mod._exchange_chunked_all_to_all = orig_exchange
        torch.distributed.destroy_process_group()


def test_actor_batch_ops_balance_ragged_samples_chunked(tmp_path):
    init_file = str(tmp_path / "dist_balance_samples")
    torch.multiprocessing.spawn(
        _worker_balance_ragged_samples,
        args=(2, init_file),
        nprocs=2,
        join=True,
    )


def test_actor_batch_ops_receive_prepare_split_and_restore(tmp_path):
    from rlinf.algorithms.registry import get_loss_scales
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult, RolloutResult
    from rlinf.utils.actor_batch_ops import (
        prepare_actor_step_batch,
        receive_step_groups,
        restore_ragged_order,
        split_ragged_microbatches,
    )

    class _LocalChannel:
        is_local = True

        def __init__(self, items):
            self._iter = iter(items)

        def get(self):
            return next(self._iter)

    single_turn = RolloutResult(
        num_sequence=2,
        group_size=2,
        prompt_lengths=[2, 2],
        prompt_ids=[[1, 2], [3, 4]],
        response_lengths=[2, 3],
        response_ids=[[5, 6], [7, 8, 9]],
        is_end=[True, True],
        rewards=[1.0, 0.0],
        rollout_logprobs=[[-0.2, -0.3], [-0.4, -0.5, -0.6]],
    )
    results = receive_step_groups(
        _LocalChannel([single_turn]), count=1, dp_balance_mode="none"
    )
    assert len(results) == 1
    assert isinstance(results[0], DynamicRolloutResult)
    batch = results[0].to_actor_batch()

    algo_cfg = OmegaConf.create(
        {
            "adv_type": "grpo",
            "group_size": 2,
            "n_minibatches": 1,
            "normalize_advantages": True,
            "use_valid_token_scale": False,
        }
    )
    prepared, metrics = prepare_actor_step_batch(
        batch,
        algorithm_cfg=algo_cfg,
        task_type="reasoning",
        device="cpu",
        dp_world_size=1,
        rollout_batch_size=1,
        loss_scale_fns=get_loss_scales(["group_level"]),
        pack_traj=True,
        dp_balance_mode="none",
        compute_metrics=True,
    )
    assert "idx_to_traj" not in prepared
    assert not any(key.startswith("extra:") for key in prepared)
    assert metrics is not None
    assert metrics["reward_scores_traj"] == pytest.approx(0.5)
    assert metrics["avg_turns_per_traj"] == pytest.approx(1.0)
    assert metrics["min_response_length"] == 2
    assert metrics["max_response_length"] == 3

    # Fixed split and dynamic batch size split + restore_ragged_order.
    fixed_iter, total_seqlen, num_mbs, dbs_indices = split_ragged_microbatches(
        prepared, enable_dynamic_batch_size=False, split_num=2
    )
    assert total_seqlen == 9
    assert num_mbs == 2
    assert dbs_indices is None
    assert sum(len(mb["input_ids"]) for mb in fixed_iter) == 2

    torch.distributed.init_process_group(
        backend="gloo",
        init_method=f"file://{tmp_path / 'single_rank_dbs'}",
        rank=0,
        world_size=1,
    )
    try:
        dbs_iter, _, dbs_count, dbs_idx = split_ragged_microbatches(
            prepared,
            enable_dynamic_batch_size=True,
            max_tokens_per_mbs=8,
            alignment=2,
        )
        assert dbs_count >= 1
        emitted = [row for mb in dbs_iter for row in mb["input_ids"]]
        restored = restore_ragged_order(emitted, dbs_idx)
        for got, expected in zip(restored, prepared["input_ids"]):
            assert torch.equal(got, expected)
    finally:
        torch.distributed.destroy_process_group()

    with pytest.raises(ValueError, match="dp_balance_mode"):
        receive_step_groups(_LocalChannel([]), count=0, dp_balance_mode="invalid")

    # Non-local channel without dp_group/dp_rank must not write source_dp=[None, ...].
    class _RemoteChannel(_LocalChannel):
        is_local = False

    remote_results = receive_step_groups(
        _RemoteChannel([single_turn]), count=1, dp_balance_mode="none"
    )
    assert "source_dp" not in remote_results[0].extra_fields_train
    assert len(remote_results[0].to_actor_batch()["input_ids"]) == 2

    with pytest.raises(ValueError, match="cfg is required"):
        receive_step_groups(_LocalChannel([]), count=0, payload_channels=[])

    with pytest.raises(ValueError, match="rollout_batch_size is required"):
        prepare_actor_step_batch(
            results[0].to_actor_batch(),
            algorithm_cfg=algo_cfg,
            task_type="reasoning",
            device="cpu",
            dp_world_size=1,
            rollout_batch_size=None,
            loss_scale_fns=get_loss_scales(["group_level"]),
        )


def test_policy_loss_and_entropy_respect_valid_action_mask():
    from rlinf.algorithms.losses import (
        compute_ppo_actor_loss,
        compute_ppo_critic_loss,
    )
    from rlinf.algorithms.registry import policy_loss
    from rlinf.algorithms.utils import huber_loss, preprocess_loss_inputs

    valid_action_mask = torch.tensor(
        [[True, True, False, False], [True, True, True, True]], dtype=torch.bool
    )
    chunk_loss_mask = torch.ones((2, 1), dtype=torch.bool)
    advantages = torch.tensor([[1.5], [-0.5]], dtype=torch.float32)
    values = torch.tensor([[0.2], [0.8]], dtype=torch.float32)
    prev_values = torch.tensor([[0.1], [0.7]], dtype=torch.float32)
    returns = torch.tensor([[1.0], [0.0]], dtype=torch.float32)

    # 1. chunk_level logprob (Psi0 / OpenPI): unexecuted slots must contribute zero to
    # summed logprobs, loss, and gradients for both 3D [B, C, A] and 2D [B, C*A].
    base_old = torch.full((2, 4, 3), -0.5, dtype=torch.float32)
    base_new = torch.full((2, 4, 3), -0.49, dtype=torch.float32)
    corrupted_old = base_old.clone()
    corrupted_new = base_new.clone()
    corrupted_old[0, 2:, :] = -999.0
    corrupted_new[0, 2:, :] = 777.0

    ref_old = base_old.masked_fill(~valid_action_mask.unsqueeze(-1), 0.0)
    ref_new = base_new.masked_fill(~valid_action_mask.unsqueeze(-1), 0.0)
    ref_loss, _ = policy_loss(
        task_type="embodied",
        loss_type="actor_critic",
        logprobs=ref_new,
        old_logprobs=ref_old,
        advantages=advantages,
        values=values,
        prev_values=prev_values,
        returns=returns,
        loss_mask=chunk_loss_mask,
        logprob_type="chunk_level",
        reward_type="chunk_level",
        single_action_dim=3,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        value_clip=0.2,
        huber_delta=10.0,
    )

    for shape in ((2, 4, 3), (2, 12)):
        lp = corrupted_new.reshape(shape).clone().detach().requires_grad_(True)
        loss, _ = policy_loss(
            task_type="embodied",
            loss_type="actor_critic",
            logprobs=lp,
            old_logprobs=corrupted_old.reshape(shape),
            advantages=advantages,
            values=values,
            prev_values=prev_values,
            returns=returns,
            loss_mask=chunk_loss_mask,
            valid_action_mask=valid_action_mask,
            logprob_type="chunk_level",
            reward_type="chunk_level",
            single_action_dim=3,
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
            value_clip=0.2,
            huber_delta=10.0,
        )
        assert float(loss.detach()) == pytest.approx(float(ref_loss.detach()), rel=1e-6)
        loss.backward()
        grad_3d = lp.grad.reshape(2, 4, 3)
        assert torch.equal(grad_3d[0, 2:], torch.zeros(2, 3))
        assert grad_3d[0, :2].abs().sum().item() > 0.0

    # 2. chunk_level reward + token_level / action_level logprob with actor_critic and
    # decoupled_actor_critic: actor masks out unexecuted slots (including corrupted
    # proximal_logprobs for behav_weight) while critic keeps chunk mask.
    corrupted_prox = base_old.clone()
    corrupted_prox[0, 2:, :] = 500.0
    expected_critic = huber_loss(returns - values, 10.0).mean()
    for loss_type in ("actor_critic", "decoupled_actor_critic"):
        for logprob_type in ("token_level", "action_level"):
            lp = corrupted_new.clone().detach().requires_grad_(True)
            extra = (
                {"proximal_logprobs": corrupted_prox}
                if loss_type == "decoupled_actor_critic"
                else {}
            )
            loss, metrics = policy_loss(
                task_type="embodied",
                loss_type=loss_type,
                logprobs=lp,
                old_logprobs=corrupted_old,
                advantages=advantages,
                values=values,
                prev_values=prev_values,
                returns=returns,
                loss_mask=chunk_loss_mask,
                valid_action_mask=valid_action_mask,
                logprob_type=logprob_type,
                reward_type="chunk_level",
                single_action_dim=3,
                clip_ratio_low=0.2,
                clip_ratio_high=0.2,
                value_clip=0.2,
                huber_delta=10.0,
                **extra,
            )
            assert torch.isfinite(loss)
            loss.backward()
            assert torch.equal(lp.grad[0, 2:], torch.zeros(2, 3))
            assert lp.grad[0, :2].abs().sum().item() > 0.0
            assert metrics["critic/value_loss"] == pytest.approx(
                float(expected_critic), rel=1e-6
            )

    # 3. compute_entropy_loss applies valid_action_mask across 3D, 2D token, and action_level
    # layouts while leaving per-chunk [B, 1] OpenPI entropy intact.
    ent_3d = torch.full((2, 4, 3), 2.0, dtype=torch.float32)
    ent_3d[0, 2:, :] = 100.0
    assert float(
        compute_entropy_loss(
            ent_3d,
            "token_level",
            chunk_loss_mask,
            action_dim=3,
            batch_size=2,
            valid_action_mask=valid_action_mask,
        )
    ) == pytest.approx(2.0, rel=1e-6)
    assert float(
        compute_entropy_loss(
            ent_3d.reshape(2, 12),
            "token_level",
            chunk_loss_mask,
            action_dim=3,
            batch_size=2,
            valid_action_mask=valid_action_mask,
        )
    ) == pytest.approx(2.0, rel=1e-6)
    assert float(
        compute_entropy_loss(
            ent_3d.reshape(2, 12),
            "action_level",
            chunk_loss_mask,
            action_dim=3,
            batch_size=2,
            valid_action_mask=valid_action_mask,
        )
    ) == pytest.approx(6.0, rel=1e-6)
    openpi_ent = torch.tensor([[1.0], [3.0]], dtype=torch.float32)
    assert float(
        compute_entropy_loss(
            openpi_ent,
            "token_level",
            chunk_loss_mask,
            action_dim=3,
            batch_size=2,
            valid_action_mask=valid_action_mask,
        )
    ) == pytest.approx(2.0, rel=1e-6)
    # 2D flattened [B, C*A] entropy with action_level loss_mask [B, C] must not crash.
    assert float(
        compute_entropy_loss(
            ent_3d.reshape(2, 12),
            "token_level",
            valid_action_mask,
            action_dim=3,
            batch_size=2,
            valid_action_mask=valid_action_mask,
        )
    ) == pytest.approx(2.0, rel=1e-6)
    # 2D flattened [B, C*A] chunk_level entropy excludes unexecuted slots and empty rows.
    partial_and_empty_mask = torch.tensor(
        [[True, True, False, False], [False, False, False, False]], dtype=torch.bool
    )
    assert float(
        compute_entropy_loss(
            ent_3d.reshape(2, 12),
            "chunk_level",
            None,
            action_dim=3,
            batch_size=2,
            valid_action_mask=partial_and_empty_mask,
        )
    ) == pytest.approx(12.0, rel=1e-6)

    # Per-chunk [B, 1] entropy excludes all-False valid_action_mask rows for both
    # chunk_level and token_level even when loss_mask is None.
    per_chunk_ent = torch.tensor([[1.0], [100.0]], dtype=torch.float32)
    for ent_mode in ("chunk_level", "token_level"):
        assert float(
            compute_entropy_loss(
                per_chunk_ent,
                ent_mode,
                None,
                action_dim=3,
                batch_size=2,
                valid_action_mask=partial_and_empty_mask,
            )
        ) == pytest.approx(1.0, rel=1e-6)

    # 4. preprocess_loss_inputs masks all-False valid_action_mask rows across all three
    # logprob_type modes even when loss_mask is None so neither actor nor critic leaks.
    chunk_lp = torch.zeros((2, 4, 3), dtype=torch.float32)
    for lp_mode in ("chunk_level", "action_level", "token_level"):
        processed = preprocess_loss_inputs(
            logprobs=chunk_lp,
            old_logprobs=chunk_lp.clone(),
            advantages=torch.tensor([[1.0], [100.0]]),
            values=torch.zeros((2, 1)),
            prev_values=torch.zeros((2, 1)),
            returns=torch.tensor([[1.0], [100.0]]),
            loss_mask=None,
            valid_action_mask=partial_and_empty_mask,
            logprob_type=lp_mode,
            reward_type="chunk_level",
            single_action_dim=3,
        )
        actor_loss, _ = compute_ppo_actor_loss(
            logprobs=processed["logprobs"],
            old_logprobs=processed["old_logprobs"],
            advantages=processed["advantages"],
            loss_mask=processed["loss_mask"],
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
        )
        critic_loss, _ = compute_ppo_critic_loss(
            values=processed["values"],
            prev_values=processed["prev_values"],
            returns=processed["returns"],
            loss_mask=processed["loss_mask"],
            value_clip=0.2,
            huber_delta=10.0,
            **(
                {"critic_loss_mask": processed["critic_loss_mask"]}
                if "critic_loss_mask" in processed
                else {}
            ),
        )
        expected_actor = -3.0 if lp_mode == "token_level" else -1.0
        assert actor_loss.item() == pytest.approx(expected_actor)
        assert critic_loss.item() == pytest.approx(0.5)


def test_prepare_actor_step_minibatches_group_split_and_fallback(monkeypatch):
    """prepare_actor_step_minibatches keeps GRPO groups intact without double-rescaling."""
    from rlinf.algorithms.loss_scales import group_scale
    from rlinf.utils import actor_batch_ops as ops

    restore_calls: list[bool] = []
    orig_restore = ops.restore_source_dp_normalization
    monkeypatch.setattr(
        ops,
        "restore_source_dp_normalization",
        lambda *a, **kw: (restore_calls.append(True), orig_restore(*a, **kw))[1],
    )

    def _make_batch():
        # Group 0 (trajs 0, 1: 2 turns + 1 turn) and Group 1 (trajs 2, 3: 1 turn each).
        return {
            "input_ids": [torch.tensor([1, 2, 3, 4]) for _ in range(5)],
            "attention_mask": [torch.ones(4, dtype=torch.bool) for _ in range(5)],
            "position_ids": [torch.arange(4) for _ in range(5)],
            "response_mask": [
                torch.tensor([False, False, True, True]) for _ in range(5)
            ],
            "rewards": torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0]),
            "rollout_logprobs": [torch.full((4,), -0.5) for _ in range(5)],
            "idx_to_traj": [0, 0, 1, 2, 3],
            "extra:source_dp": torch.zeros(5, dtype=torch.long),
        }

    algo_cfg = OmegaConf.create(
        {
            "adv_type": "grpo_dynamic",
            "advantage_mode": "trajectory",
            "group_size": 2,
            "n_minibatches": 2,
            "normalize_advantages": False,
            "grpo_normalize_std": False,
            "loss_agg_func": "token-mean",
            "use_valid_token_scale": False,
        }
    )

    # 1. Group-preserving split (num_splits=2): skips restore_source_dp_normalization,
    # strips metadata, preserves group boundaries, and aligns minibatch scale to G_k.
    mbs, _ = ops.prepare_actor_step_minibatches(
        _make_batch(),
        num_splits=2,
        micro_batch_size=1,
        shuffle=False,
        shuffle_seed=0,
        min_row_len=4,
        algorithm_cfg=algo_cfg,
        task_type="reasoning",
        device="cpu",
        dp_group=None,
        dp_world_size=1,
        rollout_batch_size=2,
        sequence_length=16,
        loss_scale_fns=[group_scale],
        pack_traj=False,
    )
    assert len(mbs) == 2
    assert restore_calls == []
    for mb in mbs:
        assert "idx_to_traj" not in mb
        assert not any(k.startswith("extra:") for k in mb)
    # Larger group (3 rows) and smaller group (2 rows, padded to 2) stay separated:
    # each minibatch holds 2 trajectories -> M_k / G_k keeps effective traj weight 1/2.
    assert sorted(len(mb["input_ids"]) for mb in mbs) == [2, 3]
    for mb in mbs:
        m_k = len(mb["input_ids"])
        # Non-zero valid response tokens carry signed advantage +-0.5 * (m_k / 2).
        valid_advs = [
            row[mask][0].item()
            for row, mask in zip(mb["advantages"], mb["response_mask"])
            if mask.any()
        ]
        assert all(
            abs(v) == pytest.approx(0.5 * (m_k / 2.0), abs=1e-6) for v in valid_advs
        )

    # 2. Fallback path (num_splits=1): runs pad_fn and standard finalization.
    padded_called: list[int] = []
    algo_cfg_single = OmegaConf.merge(algo_cfg, {"n_minibatches": 1})
    fallback_iter, _ = ops.prepare_actor_step_minibatches(
        _make_batch(),
        num_splits=1,
        micro_batch_size=1,
        shuffle=False,
        shuffle_seed=0,
        pad_fn=lambda b: (padded_called.append(len(b["input_ids"])) or b),
        algorithm_cfg=algo_cfg_single,
        task_type="reasoning",
        device="cpu",
        dp_group=None,
        dp_world_size=1,
        rollout_batch_size=2,
        sequence_length=16,
        loss_scale_fns=[group_scale],
        pack_traj=False,
    )
    fallback_mbs = list(fallback_iter)
    assert padded_called == [5]
    assert len(fallback_mbs) == 1
    assert len(fallback_mbs[0]["input_ids"]) == 5
    assert "idx_to_traj" not in fallback_mbs[0]
