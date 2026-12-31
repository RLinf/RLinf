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
from omegaconf import DictConfig, OmegaConf

from rlinf.envs.layout import EnvLayout
from rlinf.utils.precision import torch_dtype_from_precision


def decoded_action_dim(model: DictConfig) -> int:
    """Validate the robot controls and return the number of scored coordinates."""
    dataset = OmegaConf.select(model, "lingbotvlav2.data_type", default="robotwin")
    if dataset == "libero":
        mode = model.lingbotvlav2.get("libero_action_mode", "abs_pose")
        if mode not in ("raw_delta", "abs_pose"):
            raise ValueError(f"Expected raw_delta or abs_pose for LIBERO, got {mode!r}")
        controls = 7
        # Absolute poses use a quaternion before conversion to axis-angle controls.
        width = 7 if mode == "raw_delta" else 8
    else:
        controls = width = 14
    declared = model.get("decoded_action_dim", width)
    if model.action_dim != controls or declared != width:
        raise ValueError(
            f"Expected {dataset} action_dim={controls} and decoded_action_dim={width}, "
            f"got {model.action_dim} and {declared}."
        )
    return width


def _chunk_rows(rows: int, max_chunk: int) -> list[int]:
    """Return the row counts produced by splitting ``rows`` into micro-batches."""
    chunks = math.ceil(rows / max_chunk)
    base, remainder = divmod(rows, chunks)
    return [base + (index < remainder) for index in range(chunks)]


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

    if rollout_world_size < 1 or stage_num < 1:
        raise ValueError(
            "Expected at least one rollout worker and one pipeline stage, got "
            f"{rollout_world_size} rollout workers and {stage_num} stages."
        )
    env_world_size = sum(len(spec.ranks) for spec in layout.specs)
    total_num_envs = sum(spec.cfg.total_num_envs for spec in layout.specs)
    if (
        not isinstance(total_num_envs, int)
        or total_num_envs <= 0
        or total_num_envs % (env_world_size * stage_num)
    ):
        raise ValueError(
            "Expected the total training envs to be a positive multiple of "
            "env workers * rollout.pipeline_stage_num "
            f"({env_world_size * stage_num}), got {total_num_envs!r}."
        )
    stage_batch_size = total_num_envs // stage_num
    if stage_batch_size % rollout_world_size:
        raise ValueError(
            "Expected the training envs per pipeline stage to be a positive "
            f"multiple of rollout workers ({rollout_world_size}), got "
            f"{stage_batch_size}."
        )

    from rlinf.scheduler.worker.routing import CommMapper

    # Rollout groups requests by env format, so each format's share of the
    # batch received by a rollout worker has to split into
    # forward_micro_batch_size chunks.
    for rollout_rank in range(rollout_world_size):
        envs_by_spec = {}
        for env_rank, size in CommMapper.get_src_ranks(
            batch_size=stage_batch_size,
            src_world_size=env_world_size,
            dst_world_size=rollout_world_size,
            dst_rank=rollout_rank,
        ):
            env_path = layout.spec_path(layout.spec_of_rank(env_rank))
            envs_by_spec[env_path] = envs_by_spec.get(env_path, 0) + size
        for env_path, envs in envs_by_spec.items():
            if envs % fmb:
                raise ValueError(
                    "Expected the envs per rollout worker and pipeline stage of "
                    f"{env_path} to be a multiple of "
                    f"actor.model.forward_micro_batch_size ({fmb}), got {envs} "
                    f"on rollout rank {rollout_rank}."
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
        for spec, rows in zip(layout.specs, pool_rows):
            env_path = layout.spec_path(spec)
            if rows % samples_per_rank:
                raise ValueError(
                    f"Expected the {rows} samples of {env_path} per actor to fill "
                    f"whole global batches of {samples_per_rank} when "
                    "actor.mix_envs=False."
                )
    else:
        for spec, rows in zip(layout.specs, pool_rows):
            env_path = layout.spec_path(spec)
            per_batch, remainder = divmod(rows, num_global_batches)
            if remainder:
                raise ValueError(
                    f"Expected the {rows} samples of {env_path} to split evenly "
                    f"into the {num_global_batches} global batches of a rollout "
                    f"epoch, got a remainder of {remainder}."
                )
            chunk_rows = _chunk_rows(per_batch, micro_batch_size)
            if any(size % fmb for size in chunk_rows):
                raise ValueError(
                    f"Expected every micro batch the actor takes from {env_path} "
                    "to be a multiple of "
                    f"actor.model.forward_micro_batch_size ({fmb}); its "
                    f"{per_batch} samples per global batch split into chunks of "
                    f"{chunk_rows} for actor.micro_batch_size={micro_batch_size}."
                )
    for spec, rows in zip(layout.specs, pool_rows):
        env_path = layout.spec_path(spec)
        recompute_chunk_rows = _chunk_rows(rows, micro_batch_size)
        if any(size % fmb for size in recompute_chunk_rows):
            raise ValueError(
                "Expected every recompute micro batch the actor takes from "
                f"{env_path} to be a multiple of "
                f"actor.model.forward_micro_batch_size ({fmb}); its {rows} "
                "samples per rollout epoch split into chunks of "
                f"{recompute_chunk_rows} for "
                f"actor.micro_batch_size={micro_batch_size}."
            )
