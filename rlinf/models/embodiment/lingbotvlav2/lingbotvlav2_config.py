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

import math

import torch
from omegaconf import DictConfig

from rlinf.envs.layout import EnvLayout
from rlinf.utils.precision import torch_dtype_from_precision


def validate_actor_fsdp(actor_cfg: DictConfig) -> None:
    fsdp_cfg = actor_cfg.fsdp_config
    if fsdp_cfg.strategy != "fsdp2":
        raise ValueError(
            "Expected actor.fsdp_config.strategy=fsdp2 for LingBot-VLA V2, "
            f"got {fsdp_cfg.strategy!r}."
        )
    param_dtype = fsdp_cfg.mixed_precision.get("param_dtype", None)
    if (
        torch_dtype_from_precision(actor_cfg.model.precision) != torch.float32
        or torch_dtype_from_precision(param_dtype) != torch.bfloat16
    ):
        raise ValueError(
            "LingBot-VLA V2 keeps trainable weights in fp32 and computes "
            "in bf16; expected actor.model.precision=fp32 and "
            "actor.fsdp_config.mixed_precision.param_dtype=bf16, got "
            f"{actor_cfg.model.precision!r} and {param_dtype!r}."
        )
    if fsdp_cfg.mixed_precision.get("cast_forward_inputs", True):
        raise ValueError(
            "Expected actor.fsdp_config.mixed_precision.cast_forward_inputs="
            "false for LingBot-VLA V2, which keeps its SDE samples in fp32."
        )


def validate_batch_shape(
    cfg: DictConfig,
    layout: EnvLayout,
    *,
    rollout_world_size: int,
    actor_world_size: int,
    stage_num: int,
) -> None:
    """Keep rollout scoring and actor replay at one MoE/GEMM batch shape.

    A bf16 grouped GEMM gives a different result at a different batch size, so
    both passes split their input into chunks of ``forward_micro_batch_size``.
    The actor also splits every global batch, and every env-format pool of a
    heterogeneous ``env.train``, on its own, so those sizes must divide evenly
    too.

    Args:
        cfg: The run configuration.
        layout: Layout of ``env.train``.
        rollout_world_size: Number of rollout workers.
        actor_world_size: Number of actor workers.
        stage_num: ``rollout.pipeline_stage_num``.

    Raises:
        ValueError: If a batch the rollout or the actor splits is not a whole
            number of ``forward_micro_batch_size`` chunks, or if
            ``actor.micro_batch_size`` is not a positive multiple of it.
    """
    fmb = cfg.actor.model.forward_micro_batch_size
    if not isinstance(fmb, int) or isinstance(fmb, bool) or fmb < 1:
        raise ValueError(
            "Expected a positive int for actor.model.forward_micro_batch_size, "
            f"got {fmb!r}."
        )
    rollout_fmb = cfg.rollout.model.get("forward_micro_batch_size", fmb)
    if rollout_fmb != fmb:
        raise ValueError(
            "Expected rollout.model.forward_micro_batch_size to equal "
            f"actor.model.forward_micro_batch_size ({fmb}), got {rollout_fmb}."
        )
    micro_batch_size = cfg.actor.micro_batch_size
    if (
        not isinstance(micro_batch_size, int)
        or isinstance(micro_batch_size, bool)
        or micro_batch_size < 1
    ):
        raise ValueError(
            "Expected a positive int for actor.micro_batch_size, got "
            f"{micro_batch_size!r}."
        )
    if micro_batch_size % fmb != 0:
        raise ValueError(
            "Expected actor.micro_batch_size to be a multiple of "
            f"actor.model.forward_micro_batch_size ({fmb}), got "
            f"{micro_batch_size}."
        )

    divisor = rollout_world_size * stage_num
    if divisor < 1:
        raise ValueError(
            "Expected at least one rollout worker and one pipeline stage, got "
            f"{rollout_world_size} rollout workers and {stage_num} stages."
        )
    # Rollout groups requests by env format, so each format's share of the
    # batch also has to split into forward_micro_batch_size chunks.
    for spec in layout.specs:
        env_path = layout.spec_path(spec)
        total_envs = spec.cfg.total_num_envs
        if not isinstance(total_envs, int) or total_envs <= 0 or total_envs % divisor:
            raise ValueError(
                f"Expected {env_path}.total_num_envs to be a positive multiple of "
                "rollout workers * rollout.pipeline_stage_num "
                f"({divisor}), got {total_envs!r}."
            )
        envs_per_stage = total_envs // divisor
        if envs_per_stage % fmb != 0:
            raise ValueError(
                "Expected the envs per rollout worker and pipeline stage of "
                f"{env_path} (total_num_envs / rollout workers / "
                "rollout.pipeline_stage_num) to be a multiple of "
                f"actor.model.forward_micro_batch_size ({fmb}), got {envs_per_stage}."
            )

    global_batch_size = cfg.actor.global_batch_size
    if not isinstance(global_batch_size, int) or global_batch_size < 1:
        raise ValueError(
            "Expected a positive int for actor.global_batch_size, got "
            f"{global_batch_size!r}."
        )
    if global_batch_size % actor_world_size:
        raise ValueError(
            "Expected actor.global_batch_size to be divisible by the "
            f"{actor_world_size} actor workers, got {global_batch_size}."
        )
    samples_per_rank = global_batch_size // actor_world_size
    if samples_per_rank % micro_batch_size:
        raise ValueError(
            "Expected actor.global_batch_size / actor workers "
            f"({samples_per_rank}) to be a multiple of actor.micro_batch_size "
            f"({micro_batch_size})."
        )

    num_action_chunks = cfg.actor.model.num_action_chunks
    pool_rows = []
    for spec in layout.specs:
        env_path = layout.spec_path(spec)
        rollout_steps = spec.cfg.max_steps_per_rollout_epoch
        if rollout_steps % num_action_chunks:
            raise ValueError(
                f"Expected {env_path}.max_steps_per_rollout_epoch to be divisible by "
                f"actor.model.num_action_chunks ({num_action_chunks}), got "
                f"{rollout_steps}."
            )
        rows = (
            spec.cfg.total_num_envs
            * spec.cfg.rollout_epoch
            * spec.chunk_steps(num_action_chunks)
        )
        rows, remainder = divmod(rows, actor_world_size)
        if remainder:
            raise ValueError(
                f"Expected the samples of {env_path} to split evenly across the "
                f"{actor_world_size} actor workers, got a remainder of {remainder}."
            )
        pool_rows.append(rows)

    total_rows = sum(pool_rows)
    num_global_batches, remainder = divmod(total_rows, samples_per_rank)
    if remainder or num_global_batches < 1:
        raise ValueError(
            f"Expected the {total_rows} samples each actor takes per rollout epoch "
            f"to fill whole global batches of {samples_per_rank}, got a remainder of "
            f"{remainder}."
        )
    if not cfg.actor.get("mix_envs", True):
        # Each global batch then takes one env's samples, so the per-rank check
        # above already covers its split.
        return
    for spec, rows in zip(layout.specs, pool_rows):
        env_path = layout.spec_path(spec)
        per_batch, remainder = divmod(rows, num_global_batches)
        if remainder:
            raise ValueError(
                f"Expected the {rows} samples of {env_path} to split evenly into the "
                f"{num_global_batches} global batches of a rollout epoch, got a "
                f"remainder of {remainder}."
            )
        chunks = math.ceil(per_batch / micro_batch_size)
        chunk_rows = [
            per_batch // chunks + (index < per_batch % chunks)
            for index in range(chunks)
        ]
        if any(size % fmb for size in chunk_rows):
            raise ValueError(
                f"Expected every micro batch the actor takes from {env_path} to be a "
                f"multiple of actor.model.forward_micro_batch_size ({fmb}); its "
                f"{per_batch} samples per global batch split into chunks of "
                f"{chunk_rows} for actor.micro_batch_size={micro_batch_size}."
            )
