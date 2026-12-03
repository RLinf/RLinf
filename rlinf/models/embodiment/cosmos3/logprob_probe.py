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

"""Compare original rollout scores with frozen Actor replay at different batches."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from rlinf.hybrid_engines.fsdp import FSDPModule
from rlinf.utils.nested_dict_process import (
    process_nested_dict_for_train,
    put_tensor_device,
    split_dict_to_chunk,
)


def _reshard(model):
    for module in reversed(list(model.modules())):
        if isinstance(module, FSDPModule):
            module.reshard()


def _parameter_digest(model):
    """Hash all local parameter shards without gathering full model weights."""
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        value = parameter.detach()
        if isinstance(value, DTensor):
            value = value.to_local()
        digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}".encode())
        raw = value.cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        digest.update(memoryview(raw))
    return digest.hexdigest()


def _compare(new, old, logprob_atol, ratio_atol):
    """Keep production FP32 chunk sums; aggregate diagnostic statistics in FP64."""
    new, old = new.float().cpu(), old.float().cpu()
    if new.shape != old.shape or new.ndim != 3:
        raise ValueError(
            f"Expected matching [B,C,D] scores, got {new.shape}, {old.shape}."
        )
    delta = (new.sum(dim=(-2, -1)) - old.sum(dim=(-2, -1))).double()
    element_delta = (new.double() - old.double()).abs()
    ratio = delta.exp()
    finite = bool(torch.isfinite(element_delta).all() and torch.isfinite(ratio).all())
    stats = {
        "samples": len(new),
        "finite": finite,
        "exact_equal_fraction": float((new == old).flatten(1).all(1).double().mean()),
        "element_logprob_abs_mean": float(element_delta.mean()),
        "element_logprob_abs_max": float(element_delta.max()),
        "chunk_logprob_delta_mean": float(delta.mean()),
        "chunk_logprob_abs_mean": float(delta.abs().mean()),
        "chunk_logprob_abs_max": float(delta.abs().max()),
        "approx_kl": float(-delta.mean()),
        "ratio_mean": float(ratio.mean()),
        "ratio_abs_mean": float((ratio - 1).abs().mean()),
        "ratio_abs_max": float((ratio - 1).abs().max()),
    }
    stats["within_tolerance"] = (
        finite
        and stats["chunk_logprob_abs_max"] <= logprob_atol
        and stats["ratio_abs_max"] <= ratio_atol
    )
    return stats


def _merge_comparisons(items):
    """Weight means by sample count and take maxima across ranks."""
    total = sum(item["samples"] for item in items)
    result = {"samples": total}
    for key in items[0]:
        if key == "samples":
            continue
        if key in ("finite", "within_tolerance"):
            result[key] = all(item[key] for item in items)
        elif key.endswith("_max"):
            result[key] = max(item[key] for item in items)
        else:
            result[key] = sum(item[key] * item["samples"] for item in items) / total
    return result


def _json_finite(value):
    if isinstance(value, dict):
        return {key: _json_finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_finite(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@torch.no_grad()
def run_frozen_logprob_probe(worker):
    """Replay fixed samples, optionally check backward, and never update weights."""
    cfg = worker.cfg
    probe_cfg = cfg.algorithm.wam_frozen_logprob_probe
    if not cfg.algorithm.get("freeze_actor_updates", False):
        raise ValueError("Frozen logprob probe requires freeze_actor_updates=true.")
    if cfg.algorithm.get("recompute_logprobs", False) or cfg.rollout.get(
        "recompute_logprobs", False
    ):
        raise ValueError("Frozen probe must retain original rollout logprobs.")
    if cfg.actor.model.model_type != "cosmos3" or cfg.actor.model.cosmos3.task != "rl":
        raise ValueError("Frozen logprob probe requires the Cosmos3 RL policy.")
    if not isinstance(worker.model, FSDPModule):
        raise ValueError("Frozen logprob probe currently requires FSDP2.")
    sizes = {
        name: worker._component_placement.get_world_size(name)
        for name in ("actor", "rollout", "env")
    }
    if len(set(sizes.values())) != 1 or cfg.rollout.pipeline_stage_num != 1:
        raise ValueError(
            f"Probe needs equal actor/rollout/env groups and one stage: {sizes}."
        )
    if cfg.env.train.rollout_epoch != 1 or cfg.runner.get(
        "enable_decoupled_mode", False
    ):
        raise ValueError(
            "Probe needs one rollout epoch and coupled environment routing."
        )
    rollout_batch_size = cfg.env.train.total_num_envs // sizes["rollout"]
    actor_batch_size = cfg.actor.micro_batch_size
    raw = {
        "forward_inputs": worker.rollout_batch["forward_inputs"],
        "prev_logprobs": worker.rollout_batch["prev_logprobs"],
    }
    if raw["prev_logprobs"].shape[1] != rollout_batch_size:
        raise ValueError("Actor trajectory does not preserve original rollout groups.")
    count = raw["prev_logprobs"].shape[0] * raw["prev_logprobs"].shape[1]
    if count % rollout_batch_size or count % actor_batch_size:
        raise ValueError(
            f"{count} samples must divide into batches {rollout_batch_size}/{actor_batch_size}."
        )
    order = torch.arange(count)
    generator = torch.Generator().manual_seed(cfg.actor.seed + worker._rank)
    permutation = torch.randperm(count, generator=generator)
    old = (
        raw["prev_logprobs"]
        .reshape(count, *raw["prev_logprobs"].shape[2:])
        .cpu()
        .clone()
    )
    logprob_atol = float(probe_cfg.chunk_logprob_atol)
    ratio_atol = float(probe_cfg.ratio_atol)
    if not all(
        math.isfinite(value) and value >= 0 for value in (logprob_atol, ratio_atol)
    ):
        raise ValueError("Diagnostic tolerances must be finite and nonnegative.")

    _reshard(worker.model)
    before = _parameter_digest(worker.model)
    optimizer_before = worker.optimizer_steps
    scheduler_before = worker.lr_scheduler.last_epoch
    worker.model.train()
    cases = (
        ("original_group", rollout_batch_size, order, False),
        ("large_batch", actor_batch_size, order, False),
        ("shuffled_large_batch", actor_batch_size, permutation, False),
        ("training_forward", actor_batch_size, permutation, True),
        ("shuffled_original_group", rollout_batch_size, permutation, False),
        ("training_original_group", rollout_batch_size, permutation, True),
        ("repeat_original_group", rollout_batch_size, order, False),
        ("repeat_large_batch", actor_batch_size, order, False),
    )
    outputs = {}
    for name, batch_size, indices, grad_enabled in cases:
        worker.log_info(
            f"[WAM frozen probe] pass={name} batch={batch_size} samples={count}"
        )
        batch = process_nested_dict_for_train(raw, indices)
        collected = {key: [] for key in ("logprobs", "sde_mean", "sde_std")}
        micro_batches = split_dict_to_chunk(batch, count // batch_size)
        for index, micro in enumerate(micro_batches):
            try:
                micro = put_tensor_device(micro, worker.device)
                # Match the training forward as well, without ever calling backward.
                with torch.set_grad_enabled(grad_enabled), worker.amp_context:
                    output = worker.model(
                        forward_inputs=micro["forward_inputs"],
                        compute_logprobs=True,
                        compute_values=False,
                        compute_entropy=False,
                        use_cache=False,
                        return_sde_params=True,
                    )
                for key in collected:
                    collected[key].append(output[key].detach().float().cpu())
                del output
            finally:
                # No backward hooks run during this diagnostic.
                _reshard(worker.model)
            micro_batches[index] = None
            del micro
        inverse = torch.argsort(indices)
        outputs[name] = {
            key: torch.cat(value)[inverse] for key, value in collected.items()
        }
        del batch, micro_batches, collected

    backward_check = None
    if probe_cfg.get("check_backward", False):
        worker.log_info(
            "[WAM frozen probe] checking one PPO backward; optimizer disabled"
        )
        worker.optimizer.zero_grad()
        micro = process_nested_dict_for_train(
            worker.rollout_batch, permutation[:actor_batch_size]
        )
        try:
            with torch.enable_grad():
                worker.train_micro_batch(micro_batch=micro, metrics={}, is_last=True)
            gradients = [
                parameter.grad
                for parameter in worker.model.parameters()
                if parameter.grad is not None
            ]
            gradients = [
                gradient.to_local() if isinstance(gradient, DTensor) else gradient
                for gradient in gradients
            ]
            backward_check = {
                "parameters_with_grad": len(gradients),
                "gradients_finite": all(
                    bool(torch.isfinite(gradient).all()) for gradient in gradients
                ),
            }
        finally:
            worker.optimizer.zero_grad()
            _reshard(worker.model)
        del micro, gradients

    _reshard(worker.model)
    after = _parameter_digest(worker.model)
    checks = {
        "parameter_sha256_before": before,
        "parameter_sha256_after": after,
        "weights_unchanged": before == after,
        "optimizer_steps_before": optimizer_before,
        "optimizer_steps_after": worker.optimizer_steps,
        "scheduler_last_epoch_before": scheduler_before,
        "scheduler_last_epoch_after": worker.lr_scheduler.last_epoch,
        "backward_check": backward_check,
        "old_logprobs_unchanged": torch.equal(
            old, raw["prev_logprobs"].reshape_as(old).cpu()
        ),
    }
    comparisons = {
        f"{name}_vs_rollout": _compare(
            output["logprobs"], old, logprob_atol, ratio_atol
        )
        for name, output in outputs.items()
    }
    for name, reference in (
        ("large_batch", "original_group"),
        ("shuffled_large_batch", "large_batch"),
        ("training_forward", "shuffled_large_batch"),
        ("repeat_original_group", "original_group"),
        ("repeat_large_batch", "large_batch"),
    ):
        stats = _compare(
            outputs[name]["logprobs"],
            outputs[reference]["logprobs"],
            logprob_atol,
            ratio_atol,
        )
        mean_delta = (outputs[name]["sde_mean"] - outputs[reference]["sde_mean"]).abs()
        stats["sde_mean_abs_mean"] = float(mean_delta.mean())
        stats["sde_mean_abs_max"] = float(mean_delta.max())
        stats["sde_std_abs_max"] = float(
            (outputs[name]["sde_std"] - outputs[reference]["sde_std"]).abs().max()
        )
        comparisons[f"{name}_vs_{reference}"] = stats

    directory = Path(cfg.runner.logger.log_path) / "frozen_logprob"
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {
        "rollout_old_logprobs": old.numpy(),
        "shuffle_permutation": permutation.numpy(),
    }
    for name, output in outputs.items():
        arrays.update({f"{name}_{key}": value.numpy() for key, value in output.items()})
    np.savez_compressed(directory / f"rank_{worker._rank}.npz", **arrays)
    local_report = {"rank": worker._rank, "checks": checks, "comparisons": comparisons}
    reports = [None] * worker._world_size
    dist.all_gather_object(reports, local_report)
    merged = {
        name: _merge_comparisons([report["comparisons"][name] for report in reports])
        for name in comparisons
    }
    unchanged = all(
        report["checks"]["weights_unchanged"]
        and report["checks"]["old_logprobs_unchanged"]
        and report["checks"]["optimizer_steps_before"]
        == report["checks"]["optimizer_steps_after"]
        and report["checks"]["scheduler_last_epoch_before"]
        == report["checks"]["scheduler_last_epoch_after"]
        for report in reports
    )
    exact_logprobs = all(
        stats["finite"] and stats["exact_equal_fraction"] == 1.0
        for stats in merged.values()
    )
    if worker._rank == 0:
        report = {
            "rollout_version": worker.version,
            "world_sizes": sizes,
            "rollout_batch_size": rollout_batch_size,
            "actor_micro_batch_size": actor_batch_size,
            "chunk_logprob_atol": logprob_atol,
            "ratio_atol": ratio_atol,
            "unchanged": unchanged,
            "exact_logprobs": exact_logprobs,
            "forward_only": not probe_cfg.get("check_backward", False),
            "sample_scope": "all collected chunks, without training loss_mask",
            "chunk_sum_device": "cpu",
            "comparisons": merged,
            "ranks": reports,
        }
        (directory / "summary.json").write_text(
            json.dumps(_json_finite(report), indent=2, allow_nan=False) + "\n"
        )
        for name, stats in merged.items():
            worker.log_info(
                f"[WAM frozen probe] {name}: ratio={stats['ratio_mean']:.9g} "
                f"ratio_abs={stats['ratio_abs_mean']:.9g} "
                f"ratio_abs_max={stats['ratio_abs_max']:.9g} "
                f"logprob_abs_max={stats['chunk_logprob_abs_max']:.9g} "
                f"within_tolerance={stats['within_tolerance']}"
            )
        worker.log_info(
            f"[WAM frozen probe] weights_unchanged={unchanged}; report={directory / 'summary.json'}"
        )
    if not unchanged:
        raise RuntimeError(
            "Frozen probe changed parameters, old scores, or update counters; see summary.json."
        )
    if any(
        report["checks"]["backward_check"] is not None
        and (
            not report["checks"]["backward_check"]["parameters_with_grad"]
            or not report["checks"]["backward_check"]["gradients_finite"]
        )
        for report in reports
    ):
        raise RuntimeError(
            "Frozen PPO backward produced missing or nonfinite gradients; see summary.json."
        )
    if not exact_logprobs:
        raise RuntimeError(
            "Frozen rollout/replay logprobs are not exactly equal; "
            "see frozen_logprob/summary.json and rank_*.npz. "
            "Original rollout scores were preserved."
        )
    return {
        f"frozen_logprob/{name}/{key}": value
        for name, stats in merged.items()
        for key, value in stats.items()
        if isinstance(value, (int, float)) and math.isfinite(value)
    }
