# Copyright 2025 The RLinf Authors.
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
from collections import defaultdict
from contextlib import nullcontext
from functools import cached_property
from itertools import chain
from typing import Any, Callable, Iterator

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

import rlinf.algorithms  # noqa: F401
from rlinf.algorithms.expert import build_expert_model_config
from rlinf.algorithms.registry import calculate_adv_and_returns, policy_loss
from rlinf.algorithms.utils import (
    build_policy_loss_kwargs,
    compute_entropy_loss,
    safe_normalize,
)
from rlinf.config import SupportedModel, torch_dtype_from_precision
from rlinf.data.schema.embodied_trajectory import RolloutGeometry
from rlinf.data.schema.embodied_types import Trajectory, batch_format
from rlinf.data.storage.lerobot import resolve_lerobot_repo_id
from rlinf.data.storage.replay import EnvReplayBuffer, TrajectoryReplayBuffer
from rlinf.envs.layout import EnvSpec
from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
from rlinf.hybrid_engines.weight_syncer import WeightSyncer
from rlinf.models import get_model
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.scheduler import Channel, Cluster, Worker
from rlinf.utils.distributed import (
    all_reduce_dict,
)
from rlinf.utils.metric_utils import (
    CRITIC_EXPLAINED_VARIANCE_KEY,
    append_to_dict,
    compute_critic_explained_variance_from_stats,
    compute_group_success_metrics,
    compute_rollout_metric_stats,
    format_rollout_metrics,
    merge_rollout_metric_stats,
    pop_critic_explained_variance_stats,
)
from rlinf.utils.nested_dict_process import (
    cat_list_of_dict_tensor,
    flatten_nested_tensor_time_batch,
    process_nested_dict_for_adv,
    process_nested_dict_for_train,
    put_tensor_device,
    select_nested_rows,
    split_dict_to_chunk,
    trim_nested_tensor_time_dim,
)
from rlinf.utils.placement import EmbodiedComponentPlacement
from rlinf.utils.utils import (
    add_loss_weights,
    clear_memory,
    compute_trajectory_loss_mask,
    masked_mean,
)
from rlinf.workers.actor.update_kl_probe import UpdateKLProbe


def _reshape_recompute_logprob_gap(
    logprob_gap: torch.Tensor, cfg: DictConfig
) -> torch.Tensor:
    """Return the logprob gap as ``[..., chunks, action_dim]``.

    OpenVLA, OpenVLA-OFT, and LingBot-VLA V2 return one flat logprob per action
    dimension; OpenPI already returns this layout.
    """
    model_type = SupportedModel(cfg.actor.model.model_type)
    if model_type in (
        SupportedModel.OPENVLA,
        SupportedModel.OPENVLA_OFT,
        SupportedModel.LINGBOTVLAV2,
    ):
        action_dim = cfg.actor.model.get("action_dim", 7)
        return logprob_gap.reshape(*logprob_gap.shape[:-1], -1, action_dim)
    return logprob_gap


def _gaussian_kl_stats(kl: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Sum joint KL over valid actions and count the contributing rollout rows."""
    if mask is None:
        return torch.stack((kl.sum(), kl.new_tensor(len(kl))))
    mask = mask.reshape(len(kl), -1).bool()
    per_action = kl.reshape(len(kl), mask.shape[1], -1).sum(dim=-1)
    total = per_action.masked_fill(~mask, 0).sum()
    return torch.stack((total, mask.any(dim=-1).sum()))


class EmbodiedFSDPActor(FSDPModelManager, Worker):
    """FSDP-backed actor worker for embodied RL policy training.

    Owns the sharded embodied policy model, optimizer, and weight syncer.
    Receives trajectory batches over channels, computes advantages and policy
    updates, and broadcasts updated parameters to rollout workers.
    """

    def __init__(self, cfg: DictConfig):
        Worker.__init__(self)
        super().__init__(cfg.actor, self._world_size, self._rank)
        self.cfg = cfg
        self._pool_env_names: list[str | None] = []
        self._env_group_name = cfg.env.group_name
        self.rollout_backend = cfg.rollout.get("rollout_backend", "huggingface")
        self._rollout_group_name = cfg.rollout.group_name
        self._component_placement = EmbodiedComponentPlacement(cfg, Cluster())

        # stage_num: default to 2, use for pipeline rollout process
        self.stage_num = cfg.rollout.pipeline_stage_num
        self.enable_offload = self.cfg.actor.get("enable_offload", False)
        self._opd_teacher_model = None
        self.entropy_op_type = self.cfg.algorithm.get("entropy_op_type", "torch")
        self._group_success_metrics: dict[str, float] = {}

        self.enable_sft_co_train = cfg.actor.get("enable_sft_co_train", False)
        self.version = 0
        self._training_round = 0
        if self.enable_sft_co_train:
            self._build_sft_data_loader()

        # create weight syncer
        weight_syncer_cfg = OmegaConf.select(cfg, "weight_syncer")
        if self.rollout_backend in ("huggingface", "phyai"):
            self.weight_syncer = WeightSyncer.create(weight_syncer_cfg)
        elif self.rollout_backend == "sglang" and weight_syncer_cfg is not None:
            self.weight_syncer = WeightSyncer.create(weight_syncer_cfg)
        else:
            self.weight_syncer = None

        assert (
            self.cfg.actor.global_batch_size
            % (self.cfg.actor.micro_batch_size * self._world_size)
            == 0
        ), "global_batch_size is not divisible by micro_batch_size * world_size"

        self.gradient_accumulation = (
            self.cfg.actor.global_batch_size
            // self.cfg.actor.micro_batch_size
            // self._world_size
        )
        self.update_epoch = self.cfg.algorithm.get("update_epoch", 1)

        self._update_kl_probe = None
        kl_stop = self.cfg.algorithm.get("kl_stop") or {}
        if kl_stop.get("enabled", False):
            self._update_kl_probe = UpdateKLProbe(
                self._score_update_kl_probe,
                target_kl=kl_stop["target_kl"],
                group=torch.distributed.group.WORLD,
                cache_prefix=kl_stop.get("cache_prefix", False),
            )

        self._sync_weight_comm_options = (
            self.weight_syncer.comm_options if self.weight_syncer is not None else None
        )

        self._is_weight_sender = self._rank == 0
        self._actor_world_size = self._world_size
        self._rollout_all_ranks = list(
            range(self._component_placement.get_world_size("rollout"))
        )
        if self.rollout_backend == "sglang":
            from rlinf.workers.rollout.utils import DisaggRankMapper

            placement = self._component_placement
            self._sglang_weight_targets = (
                DisaggRankMapper.get_actor_rank_to_rollout_rank_map(
                    actor_world_size=self._world_size,
                    rollout_tp_size=placement.rollout_tp_size,
                    rollout_world_size=placement.rollout_world_size,
                    rollout_sp_degree=placement.rollout_sp_degree,
                    rollout_dp_size=placement.rollout_dp_size,
                )[self._rank]
            )
            self._sglang_all_weight_targets = [
                (instance, rank)
                for instance in range(placement.get_world_size("rollout"))
                for rank in range(placement.rollout_gpus_per_process)
            ]

    # Built on first use: offline actors have no env.train and never read them.
    @cached_property
    def _rollout_geometry(self) -> RolloutGeometry:
        return RolloutGeometry.from_cfg(self.cfg)

    @cached_property
    def _env_algorithm_cfgs(self) -> dict[str | None, DictConfig]:
        return {
            spec.name: spec.algorithm_cfg(self.cfg.algorithm)
            for spec in self._rollout_geometry.layout.specs
        }

    def _env_values(
        self, field: str, env_index: torch.Tensor | None, dtype: torch.dtype
    ) -> float | torch.Tensor:
        """Return ``algorithm.<field>`` as it applies to each sample's env.

        Each env takes its ``algorithm.envs.<name>`` value. A sample with env
        index -1, such as a demo sample, and a batch without ``env_index`` take
        ``algorithm.<field>``.

        Args:
            field: One of :attr:`EnvSpec.ALGORITHM_FIELDS`.
            env_index: Env of each sample, shape ``[B]``.
            dtype: Dtype of per-sample values.

        Returns:
            The float when every env shares it, so one env computes as before;
            otherwise per-sample values of shape ``[B, 1]``.
        """
        default = self.cfg.algorithm[field]
        values = [
            self._env_algorithm_cfgs[spec.name][field]
            for spec in self._rollout_geometry.layout.specs
        ]
        if env_index is None or all(value == default for value in values):
            return default
        table = torch.tensor([*values, default], dtype=dtype, device=env_index.device)
        return table[env_index].unsqueeze(-1)

    def init_worker(self) -> None:
        """
        Initialize the actor worker. build the model and use corresponding training backend,
        if needed, offload model parameters and optimizer states to CPU.
        """
        self.setup_model_and_optimizer()

        if self.enable_offload:
            self.offload_param_and_grad()
            self.offload_optimizer()

    def model_provider_func(self) -> nn.Module:
        model = get_model(self.cfg.actor.model)
        if model is None:
            model = super().model_provider_func()

        if self.cfg.runner.get("ckpt_path", None):
            model_dict = torch.load(self.cfg.runner.ckpt_path)
            model.load_state_dict(model_dict)

        if self._update_kl_probe is not None:
            self._update_kl_probe.configure_capture(model.select_replay_cache)
        return model

    def get_rollout_sync_version(self) -> int:
        return self.version

    def get_rollout_state_dict(self) -> dict:
        return self.get_model_state_dict(cpu_offload=False, full_state_dict=False)

    @Worker.timer("actor/sync_model_to_rollout")
    async def sync_model_to_rollout(self) -> None:
        if self.enable_offload:
            if not self.is_optimizer_offloaded:
                self.offload_optimizer()

            if self.is_weight_offloaded:
                self.load_param_and_grad(self.device, False)

        state_dict = self.get_rollout_state_dict()

        if self.rollout_backend == "sglang":
            from rlinf.models.embodiment.sglang_adapter import get_sglang_adapter_cls

            adapter_cls = get_sglang_adapter_cls(self.cfg.rollout.model.model_type)
            serving_state = {
                name: tensor
                for name, tensor in state_dict.items()
                if adapter_cls.map_weight_name(name) is not None
            }
            if self.weight_syncer is not None:
                await self._sync_sglang_patch_weights(serving_state, adapter_cls)
            else:
                precision = self.cfg.actor.get("sync_precision") or OmegaConf.select(
                    self.cfg,
                    "actor.fsdp_config.mixed_precision.param_dtype",
                    default=None,
                )
                rollout_dtype = (
                    torch_dtype_from_precision(precision)
                    if precision is not None
                    else None
                )
                self.send_hf_weights(
                    serving_state,
                    self._rollout_group_name,
                    self._sglang_weight_targets,
                    dtype=rollout_dtype,
                    cpu_offload=True,
                    version=self.get_rollout_sync_version(),
                )
        elif self.rollout_backend in ("huggingface", "phyai"):

            async def send_func(data):
                if not self._is_weight_sender:
                    return
                await self.broadcast(
                    data,
                    groups=[
                        (self._group_name, 0),
                        (self._rollout_group_name, self._rollout_all_ranks),
                    ],
                    src=(self._group_name, 0),
                    async_op=True,
                    options=self._sync_weight_comm_options,
                ).async_wait()

            async def recv_func():
                return await self.recv(
                    src_group_name=self._rollout_group_name,
                    src_rank=0,
                    async_op=True,
                    options=self._sync_weight_comm_options,
                ).async_wait()

            if not self.weight_syncer.sender_initialized():
                await self.weight_syncer.init_sender(
                    state_dict=state_dict,
                    send=send_func,
                    recv=recv_func,
                    param_names_need_sync=self.param_names_need_sync,
                    is_sender=self._is_weight_sender,
                )

            await self.weight_syncer.sync(
                state_dict, send_func, version=self.get_rollout_sync_version()
            )
        else:
            raise ValueError(
                "Embodied weight synchronization supports 'sglang', 'huggingface', "
                "and 'phyai', "
                f"got rollout_backend={self.rollout_backend!r}"
            )

        if self.enable_offload:
            assert not self.is_weight_offloaded, (
                "weight should be offloaded in sync_model_to_rollout"
            )
            self.offload_param_and_grad(True)

    def _prepare_sglang_patch_state(
        self, serving_state: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        prepared = {}
        for key in self._sglang_patch_keys:
            tensor = serving_state[key]
            if self._sglang_patch_shapes.get(key) == () and tensor.shape == (1,):
                if hasattr(tensor, "full_tensor"):
                    tensor = tensor.full_tensor()
                tensor = tensor.reshape(())
            prepared[key] = tensor
        return prepared

    async def _sync_sglang_patch_weights(
        self, state_dict: dict[str, torch.Tensor], adapter_cls: type
    ) -> None:
        """Send one patch to all server ranks in serving checkpoint names."""
        serving_state = {
            adapter_cls.map_weight_name(name): tensor
            for name, tensor in state_dict.items()
        }
        if len(serving_state) != len(state_dict):
            raise ValueError("Actor weights must map to unique serving names")

        async def send(data):
            if self._is_weight_sender:
                for target in self._sglang_all_weight_targets:
                    await self.send(
                        data,
                        dst_group_name=self._rollout_group_name,
                        dst_rank=list(target),
                        async_op=True,
                        options=self._sync_weight_comm_options,
                    ).async_wait()

        async def recv():
            return metadata

        if not self.weight_syncer.sender_initialized():
            metadata = await self.recv(
                src_group_name=self._rollout_group_name,
                src_rank=[0, 0],
                async_op=True,
                options=self._sync_weight_comm_options,
            ).async_wait()
            self._sglang_patch_keys = metadata["ordered_keys"]
            self._sglang_patch_shapes = metadata.get("original_shapes", {})
            serving_state = self._prepare_sglang_patch_state(serving_state)
            names = list(
                dict.fromkeys(
                    key
                    for name in self.param_names_need_sync
                    if (key := adapter_cls.map_weight_name(name)) in serving_state
                )
            )
            if not names:
                raise ValueError("SGLang patch sync found no trainable serving weights")
            await self.weight_syncer.init_sender(
                state_dict=serving_state,
                param_names_need_sync=names,
                send=send,
                recv=recv,
                is_sender=self._is_weight_sender,
            )
        else:
            serving_state = self._prepare_sglang_patch_state(serving_state)
        await self.weight_syncer.sync(
            serving_state, send, version=self.get_rollout_sync_version()
        )

    @Worker.timer("actor/recv_traj")
    async def recv_rollout_trajectories(self, input_channel: Channel) -> None:
        """Receive this actor's trajectory shards and preprocess each env's batch.

        Args:
            input_channel: The input channel to read from.
        """
        clear_memory(sync=False)

        trajectories: dict[str | None, list[Trajectory]] = defaultdict(list)
        for _ in range(self._rollout_geometry.shards_per_actor()):
            trajectory: Trajectory = await input_channel.get(async_op=True).async_wait()
            trajectories[trajectory.env_name].append(trajectory)

        self.env_batches: dict[str | None, dict[str, Any]] = {}
        self._group_success_metrics = {}
        for spec in self._rollout_geometry.layout.specs:
            assert trajectories[spec.name], (
                "Expected trajectories of every env on each actor, but env "
                f"{spec.name!r} sent none; received envs {sorted(trajectories)}."
            )
            batch, metrics = self._process_received_rollout_batch(
                Trajectory.to_batch(trajectories[spec.name]), spec
            )
            self.env_batches[spec.name] = batch
            self._group_success_metrics.update(spec.scoped(metrics))

    def _process_received_rollout_batch(
        self, rollout_batch: dict[str, torch.Tensor], spec: EnvSpec
    ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        """Reshape one env's batch, then build its loss mask and reward filter.

        original shape: [rollout_epoch x n_chunk_steps, bsz, num_action_chunks, ...]
        target shape: [n_chunk_steps, rollout_epoch x bsz, num_action_chunks, ...]

        Args:
            rollout_batch: The env's stacked trajectories.
            spec: The env's spec.

        Returns:
            The processed batch and its group success metrics.
        """
        algorithm_cfg = self._env_algorithm_cfgs[spec.name]
        rollout_batch = process_nested_dict_for_adv(
            rollout_batch, spec.cfg.rollout_epoch
        )

        if spec.has_loss_mask:
            loss_mask, loss_mask_sum = compute_trajectory_loss_mask(
                rollout_batch["dones"], algorithm_cfg.reward_type
            )
            rollout_batch["loss_mask"] = loss_mask
            rollout_batch["loss_mask_sum"] = loss_mask_sum

        group_success_metrics = {}
        if algorithm_cfg.get("log_group_success_metrics", False):
            group_success_metrics = compute_group_success_metrics(
                rollout_batch["rewards"],
                group_size=algorithm_cfg.group_size,
                loss_mask=rollout_batch.get("loss_mask", None),
                rewards_lower_bound=algorithm_cfg.get("rewards_lower_bound", None),
                rewards_upper_bound=algorithm_cfg.get("rewards_upper_bound", None),
            )

        # filter data by rewards
        if algorithm_cfg.get("filter_rewards", False):
            rewards = rollout_batch[
                "rewards"
            ]  # [n_chunk_step, batch, num_action_chunks]
            if rollout_batch.get("loss_mask", None) is not None:
                rewards = rewards * rollout_batch["loss_mask"]
            n_chunk_step, batch_size, num_action_chunks = rewards.shape

            group_size = algorithm_cfg.group_size
            assert batch_size % group_size == 0, (
                f"batch {batch_size} not divisible by group_size {group_size}"
            )
            n_prompts = batch_size // group_size

            # calculate rewards by prompt
            rewards = rewards.transpose(
                0, 1
            )  # [batch, n_chunk_step, num_action_chunks]
            rewards = rewards.reshape(rewards.shape[0], -1)  # [batch, n_step]
            reward_matrix = rewards.reshape(
                n_prompts, group_size, rewards.shape[-1]
            )  # [n_prompts, group_size, n_step]
            reward_matrix = reward_matrix.sum(dim=-1)  # [n_prompts, group_size]
            mean_reward_in_group = reward_matrix.mean(dim=1)  # [n_prompts]

            # mask
            reward_filter_mask = (
                mean_reward_in_group >= algorithm_cfg.rewards_lower_bound
            ) & (
                mean_reward_in_group <= algorithm_cfg.rewards_upper_bound
            )  # [n_prompts]

            # extend mask dimension
            reward_filter_mask = reward_filter_mask.repeat_interleave(
                group_size
            )  # [batch]
            reward_filter_mask = (
                reward_filter_mask.unsqueeze(0).expand(n_chunk_step, -1).unsqueeze(-1)
            )  # [n_chunk_step, batch, 1]

            # update loss_mask
            if rollout_batch.get("loss_mask", None) is not None:
                rollout_batch["loss_mask"] = (
                    reward_filter_mask & rollout_batch["loss_mask"]
                )
            else:
                rollout_batch["loss_mask"] = reward_filter_mask

        return rollout_batch, group_success_metrics

    @Worker.timer("actor/compute_adv")
    def compute_advantages_and_returns(self) -> dict[str, torch.Tensor]:
        """Compute each env's advantages and returns, then merge the envs.

        Returns:
            Rollout metrics over all envs, plus a ``<name>/`` copy for each env
            of a heterogeneous run.
        """
        normalize_jointly = self.cfg.algorithm.get("adv_norm_scope", "env") == "all"
        for spec in self._rollout_geometry.layout.specs:
            batch = self.env_batches[spec.name]
            algorithm_cfg = self._env_algorithm_cfgs[spec.name]
            if algorithm_cfg.adv_type == "opd":
                self.compute_opd_teacher_logprobs(batch)

            kwargs = {
                "task_type": self.cfg.runner.task_type,
                "adv_type": algorithm_cfg.adv_type,
                "rewards": batch["rewards"],
                "dones": batch["dones"],
                # Async training scores values with the proximal policy.
                "values": batch.get("proximal_values", batch.get("prev_values", None)),
                "prev_logprobs": batch.get("prev_logprobs", None),
                "teacher_logprobs": batch.get("teacher_logprobs", None),
                "num_action_chunks": self.cfg.actor.model.num_action_chunks,
                "gamma": algorithm_cfg.get("gamma", 1),
                "gae_lambda": algorithm_cfg.get("gae_lambda", 1),
                "group_size": algorithm_cfg.get("group_size", 8),
                "reward_type": algorithm_cfg.reward_type,
                "loss_mask": batch.get("loss_mask", None),
                "loss_mask_sum": batch.get("loss_mask_sum", None),
                "advantage_mode": algorithm_cfg.get("advantage_mode", None),
                "algorithm_cfg": algorithm_cfg,
            }
            if normalize_jointly:
                kwargs["normalize_advantages"] = False
            elif (
                normalize_advantages := algorithm_cfg.get("normalize_advantages")
            ) is not None:
                kwargs["normalize_advantages"] = normalize_advantages

            self._compute_rollout_advantages(batch, **kwargs)

        if normalize_jointly:
            self._normalize_advantages_jointly()

        rollout_metrics = dict(self._group_success_metrics)
        per_env_stats = [
            (spec, compute_rollout_metric_stats(self.env_batches[spec.name]))
            for spec in self._rollout_geometry.layout.specs
        ]
        for spec, stats in per_env_stats:
            rollout_metrics.update(spec.scoped(format_rollout_metrics(stats)))
        self.rollout_batches = self._merge_env_batches()
        rollout_metrics.update(
            format_rollout_metrics(
                merge_rollout_metric_stats([stats for _, stats in per_env_stats])
            )
        )
        return rollout_metrics

    def _compute_rollout_advantages(self, batch: dict[str, Any], **kwargs) -> None:
        batch.update(calculate_adv_and_returns(**kwargs))
        if kwargs["loss_mask"] is not None:
            batch["loss_mask"] = kwargs["loss_mask"]
        if kwargs["loss_mask_sum"] is not None:
            batch["loss_mask_sum"] = kwargs["loss_mask_sum"]

    def _normalize_advantages_jointly(self) -> None:
        """Normalize advantages over the valid steps of every env together.

        This applies the estimator's own batch normalization, which config
        validation allows only for estimators that have one, to the union of
        the envs' batches.
        """
        batches = list(self.env_batches.values())
        advantages = [batch["advantages"] for batch in batches]
        masks = [
            torch.ones_like(values, dtype=torch.bool)
            if batch.get("loss_mask") is None
            else batch["loss_mask"].expand_as(values).bool()
            for batch, values in zip(batches, advantages)
        ]
        normalized = safe_normalize(
            torch.cat([values.reshape(-1) for values in advantages]),
            torch.cat([mask.reshape(-1) for mask in masks]),
        )
        for batch, values, part in zip(
            batches,
            advantages,
            normalized.split([values.numel() for values in advantages]),
        ):
            batch["advantages"] = part.view_as(values)

    def _model_env_name(self, env_name: str | None) -> str | None:
        """Return ``env_name`` when ``actor.model.envs`` defines a profile for it."""
        if env_name is None:
            return None
        model_envs = self.cfg.actor.model.get("envs", None)
        if model_envs and env_name in model_envs:
            return env_name
        return None

    def _merge_env_batches(self) -> list[dict[str, Any]]:
        """Weight each env's steps, flatten them to transitions, and pool them.

        Every step gets a ``loss_mask`` and a ``loss_mask_ratio`` (see
        :func:`add_loss_weights`), so the loss treats all envs with one rule.
        Envs whose transitions share a format (keys and trailing shapes) and
        model I/O profile are concatenated into one pool; envs that differ get
        separate pools. Rows keep env order; :meth:`_order_training_batch`
        shuffles them.

        Returns:
            One ``[N, ...]`` batch per pool, usually a single one.
        """
        reference_lengths = self._rollout_geometry.layout.reference_lengths(
            self.cfg.algorithm.get("env_weighting", "trajectory")
        )
        pools: dict[tuple[Any, str | None], list[dict[str, Any]]] = {}
        # Env name -> (pool index, first row in the pool, rows).
        self._env_rows: dict[str | None, tuple[int, int, int]] = {}
        for spec in self._rollout_geometry.layout.specs:
            batch = self.env_batches[spec.name]
            algorithm_cfg = self._env_algorithm_cfgs[spec.name]
            if algorithm_cfg.loss_type == "opd":
                target_steps = int(batch["advantages"].shape[0])
                for key in [
                    "prev_logprobs",
                    "forward_inputs",
                    "loss_mask",
                    "loss_mask_sum",
                ]:
                    assert key in batch, f"OPD training requires {key}."
                    batch[key] = trim_nested_tensor_time_dim(
                        batch[key], target_steps, (key,)
                    )
            add_loss_weights(
                batch,
                reward_type=algorithm_cfg.reward_type,
                reference_length=reference_lengths[spec.name],
                loss_weight=algorithm_cfg.get("loss_weight", 1.0),
            )
            rows = batch["prev_logprobs"].shape[0] * batch["prev_logprobs"].shape[1]
            flat = process_nested_dict_for_train(batch)
            pool_key = (batch_format(flat), self._model_env_name(spec.name))
            pool = pools.setdefault(pool_key, [])
            self._env_rows[spec.name] = (
                list(pools).index(pool_key),
                sum(entry["prev_logprobs"].shape[0] for entry in pool),
                rows,
            )
            pool.append(flat)
        self.env_batches = {}
        self._pool_env_names = [pool_env_name for _, pool_env_name in pools]
        return [
            entries[0] if len(entries) == 1 else cat_list_of_dict_tensor(entries)
            for entries in pools.values()
        ]

    def _order_training_batch(self) -> None:
        """Order each pool's rows and plan the rows every global batch takes.

        Rows are ordered so each pool hands them out front to back, and
        ``self._global_batch_plan`` lists, per global batch, the rows it takes
        from each pool. With ``actor.mix_envs`` every global batch takes the same
        share of each pool; otherwise each takes the rows of one env, in a
        random order every actor rank shares.
        """
        g = torch.Generator()
        g.manual_seed(self.cfg.actor.seed + self._rank)
        self._training_round += 1
        batch_size_per_rank = self.cfg.actor.global_batch_size // self._world_size
        pool_rows = [pool["prev_logprobs"].shape[0] for pool in self.rollout_batches]
        num_global_batches, remainder = divmod(sum(pool_rows), batch_size_per_rank)
        if not num_global_batches or (
            remainder and not self.cfg.actor.get("allow_larger_last_batch", False)
        ):
            raise ValueError(
                f"Expected the {sum(pool_rows)} samples on each actor to fill whole "
                f"global batches of {batch_size_per_rank}."
            )
        if self.cfg.actor.get("mix_envs", True):
            group_size = self.cfg.actor.get("shuffle_group_size", 1)
            if group_size > 1:
                (rows,) = pool_rows
                g.manual_seed(self.cfg.actor.seed + self._rank + self._training_round)
                steps = self._rollout_geometry.chunk_count(0)
                indices = torch.arange(rows).view(steps, -1).T.flatten()
                # Shuffle group starts, then discard offsets beyond the short tail.
                starts = (
                    torch.randperm(math.ceil(rows / group_size), generator=g)
                    * group_size
                )
                offsets = (
                    starts[:, None] + torch.arange(min(group_size, rows))
                ).flatten()
                orders = [indices[offsets[offsets < rows]]]
            else:
                orders = [torch.randperm(rows, generator=g) for rows in pool_rows]
            # A larger final batch is supported for single-env runs only.
            if remainder:
                pool_rows[0] -= remainder
            plan = [
                [rows // num_global_batches for rows in pool_rows]
                for _ in range(num_global_batches)
            ]
            plan[-1][0] += remainder
            cursor = 0
            for pool_index, rows in enumerate(pool_rows):
                for _ in range(rows % num_global_batches):
                    plan[cursor % num_global_batches][pool_index] += 1
                    cursor += 1
        else:
            env_parts = []
            for name, (pool_index, offset, rows) in self._env_rows.items():
                assert rows % batch_size_per_rank == 0, (
                    "actor.mix_envs=False needs each env's samples per actor to "
                    f"fill whole global batches of {batch_size_per_rank}, but env "
                    f"{name!r} has {rows}."
                )
                shuffled = offset + torch.randperm(rows, generator=g)
                env_parts.extend(
                    (pool_index, part) for part in shuffled.split(batch_size_per_rank)
                )
            shared = torch.Generator()
            shared.manual_seed(self.cfg.actor.seed + self._training_round)
            env_parts = [
                env_parts[index]
                for index in torch.randperm(len(env_parts), generator=shared)
            ]
            orders = [
                torch.cat([part for index, part in env_parts if index == pool_index])
                for pool_index in range(len(pool_rows))
            ]
            plan = [
                [
                    batch_size_per_rank if index == pool_index else 0
                    for pool_index in range(len(pool_rows))
                ]
                for index, _ in env_parts
            ]
        with torch.no_grad():
            self.rollout_batches = [
                select_nested_rows(pool, order)
                for pool, order in zip(self.rollout_batches, orders)
            ]
        self._global_batch_plan = plan

    def _global_batch_entries(
        self,
    ) -> Iterator[list[tuple[str | None, dict[str, Any]]]]:
        """Yield each planned global batch as ``(env_name, micro_batch)`` pairs.

        Each micro-batch holds rows of one pool, so it never mixes observation
        formats or per-env model I/O profiles.
        """
        micro_batch_size = self.cfg.actor.micro_batch_size
        offsets = [0] * len(self.rollout_batches)
        assert len(self._pool_env_names) == len(self.rollout_batches), (
            f"Expected {len(self.rollout_batches)} pool env names to match "
            f"rollout_batches, got {len(self._pool_env_names)}."
        )
        for takes in self._global_batch_plan:
            entries: list[tuple[str | None, dict[str, Any]]] = []
            for pool_index, rows in enumerate(takes):
                if rows == 0:
                    continue
                start = offsets[pool_index]
                part = select_nested_rows(
                    self.rollout_batches[pool_index], slice(start, start + rows)
                )
                offsets[pool_index] += rows
                env_name = self._pool_env_names[pool_index]
                entries.extend(
                    (env_name, chunk)
                    for chunk in split_dict_to_chunk(
                        part, math.ceil(rows / micro_batch_size)
                    )
                )
            yield entries

    def _build_env_replay_buffer(
        self,
        auto_save_path: str,
        make_buffer: Callable[[str], TrajectoryReplayBuffer],
    ) -> EnvReplayBuffer:
        """Build one replay buffer per env, sampled by the transitions it collects.

        Each env's weight is the transitions it collects per step times its
        ``loss_weight``, so the sampled mix follows the env counts and not how
        full each buffer is.

        Args:
            auto_save_path: Save path of a homogeneous run's buffer; each env of a
                heterogeneous run saves under ``<auto_save_path>/<name>``.
            make_buffer: Builds one buffer given its save path.

        Returns:
            The buffers of all envs, used as one.
        """
        buffers, weights = {}, {}
        for spec in self._rollout_geometry.layout.specs:
            buffers[spec.name] = make_buffer(
                EnvReplayBuffer._path(auto_save_path, spec.name)
            )
            weights[spec.name] = (
                spec.cfg.total_num_envs
                * spec.cfg.rollout_epoch
                * spec.chunk_steps(self._rollout_geometry.num_action_chunks)
                * self._env_algorithm_cfgs[spec.name].get("loss_weight", 1.0)
            )
        return EnvReplayBuffer(
            buffers,
            weights,
            mix_envs=self.cfg.actor.get("mix_envs", True),
            seed=self.cfg.actor.get("seed", 1234),
        )

    @Worker.timer("actor/compute_opd_teacher_logprobs")
    def compute_opd_teacher_logprobs(self, batch: dict[str, Any]) -> None:
        assert batch.get("teacher_logprobs", None) is None, (
            "OPD teacher_logprobs must be computed after rollout on actor workers."
        )
        assert self.cfg.rollout.get("expert_model", None) is not None, (
            "OPD requires rollout.expert_model as teacher model config."
        )
        assert "forward_inputs" in batch, (
            "OPD teacher logprob computation requires rollout forward_inputs."
        )
        assert "prev_logprobs" in batch, (
            "OPD teacher logprob computation requires student prev_logprobs."
        )
        assert SupportedModel(self.cfg.actor.model.model_type) in [
            SupportedModel.OPENVLA,
            SupportedModel.OPENVLA_OFT,
        ], "OPD teacher logprob computation currently supports OpenVLA models."

        prev_logprobs = batch["prev_logprobs"]
        time_dim, batch_dim = prev_logprobs.shape[:2]
        flat_batch_size = time_dim * batch_dim

        assert self.enable_offload and self.is_weight_offloaded, (
            "OPD teacher logprob computation expects actor weights to be "
            "offloaded before moving the teacher model to GPU."
        )
        teacher_model = self._get_opd_teacher_model()
        teacher_model.to(self.device)

        flat_forward_inputs = flatten_nested_tensor_time_batch(
            batch["forward_inputs"], ("forward_inputs",)
        )
        num_chunks = (
            flat_batch_size + self.cfg.actor.micro_batch_size - 1
        ) // self.cfg.actor.micro_batch_size
        teacher_logprobs = []
        kwargs = {
            "temperature": self.cfg.rollout.sampling_params.temperature_train,
            "top_k": self.cfg.rollout.sampling_params.top_k,
        }
        with torch.no_grad():
            for micro_batch in split_dict_to_chunk(flat_forward_inputs, num_chunks):
                micro_batch = put_tensor_device(micro_batch, self.device)
                with self.amp_context:
                    teacher_output = teacher_model(
                        forward_inputs=micro_batch,
                        compute_logprobs=True,
                        compute_entropy=False,
                        compute_values=False,
                        use_cache=False,
                        **kwargs,
                    )
                teacher_logprobs.append(teacher_output["logprobs"].detach().cpu())

        teacher_logprobs = torch.cat(teacher_logprobs, dim=0)
        expected_shape = (flat_batch_size, *prev_logprobs.shape[2:])
        assert teacher_logprobs.shape == expected_shape, (
            f"teacher_logprobs shape {teacher_logprobs.shape} must match "
            f"flattened student logprobs shape {expected_shape}."
        )
        batch["teacher_logprobs"] = teacher_logprobs.reshape(
            time_dim, batch_dim, *teacher_logprobs.shape[1:]
        )

        teacher_model.to("cpu")
        clear_memory()

    @Worker.timer("actor/recompute_logprobs")
    def recompute_prev_logprobs(
        self, batch: dict[str, Any], *, env_name: str | None = None
    ) -> dict[str, float]:
        """
        Recompute ``prev_logprobs`` with the actor's own forward, so both ends of
        the PPO ratio come from the same path. Runs after the shuffle and scores
        the pool front to back in micro-batches of ``actor.micro_batch_size``,
        the same micro-batches the update loop trains on when a global batch's
        share of the pool is a multiple of that size.

        Args:
            batch: One ordered pool of training transitions; its
                ``prev_logprobs`` are replaced.
            env_name: Optional ``actor.model.envs`` key for this pool.

        Returns:
            Dict with ``actor/rollout_train_logprob_gap`` (mean absolute logprob
            difference) and ``actor/rollout_train_joint_logprob_gap_max`` (largest
            absolute difference of a sample's summed log-probability).

        Raises:
            ValueError: If ``algorithm.max_recompute_logprob_gap`` is set and the
                joint gap exceeds it or is not finite.
        """
        assert "forward_inputs" in batch, (
            "Recomputing logprobs requires rollout forward_inputs."
        )

        rollout_logprobs = batch["prev_logprobs"]
        rollout_size = rollout_logprobs.shape[0]
        kwargs: dict[str, Any] = {}
        if SupportedModel(self.cfg.actor.model.model_type) in [
            SupportedModel.OPENVLA,
            SupportedModel.OPENVLA_OFT,
        ]:
            kwargs = {
                "temperature": self.cfg.rollout.sampling_params.temperature_train,
                "top_k": self.cfg.rollout.sampling_params.top_k,
            }
        if env_name is not None:
            kwargs["env_name"] = env_name

        recomputed_logprobs = []
        with torch.no_grad():
            for micro_batch in split_dict_to_chunk(
                batch, math.ceil(rollout_size / self.cfg.actor.micro_batch_size)
            ):
                micro_batch = put_tensor_device(micro_batch, self.device)
                with self.amp_context:
                    output = self.model(
                        forward_inputs=micro_batch["forward_inputs"],
                        compute_logprobs=True,
                        compute_entropy=False,
                        compute_values=False,
                        use_cache=False,
                        **kwargs,
                    )
                recomputed_logprobs.append(output["logprobs"].detach().cpu())

        recomputed_logprobs = torch.cat(recomputed_logprobs, dim=0).to(
            rollout_logprobs.dtype
        )
        assert recomputed_logprobs.shape == rollout_logprobs.shape, (
            f"recomputed logprobs shape {recomputed_logprobs.shape} must match "
            f"rollout logprobs shape {rollout_logprobs.shape}."
        )
        clear_memory()

        log_ratio = _reshape_recompute_logprob_gap(
            recomputed_logprobs - rollout_logprobs, self.cfg
        )
        loss_mask = batch.get("loss_mask", None)
        mask = None
        if loss_mask is not None:
            mask = loss_mask.bool()
            while mask.ndim < log_ratio.ndim:
                mask = mask.unsqueeze(-1)
            mask = mask.expand_as(log_ratio)
        joint_log_ratio = (
            log_ratio if mask is None else log_ratio.masked_fill(~mask, 0)
        ).sum(dim=(-2, -1))
        joint_gap = joint_log_ratio.abs().max().item()
        metrics = {
            "actor/rollout_train_logprob_gap": masked_mean(
                log_ratio.abs(), mask=mask
            ).item(),
            "actor/rollout_train_joint_logprob_gap_max": joint_gap,
        }
        max_gap = self.cfg.algorithm.get("max_recompute_logprob_gap", None)
        # Written so that a NaN gap also fails.
        if max_gap is not None and not joint_gap <= max_gap:
            raise ValueError(
                "Expected the rollout/actor log-probability of every sample to "
                f"differ by at most algorithm.max_recompute_logprob_gap={max_gap}, "
                f"found {joint_gap}."
            )

        if self.cfg.algorithm.get("importance_sampling_fix", False):
            batch["rollout_logprobs"] = rollout_logprobs
        batch["prev_logprobs"] = recomputed_logprobs
        return metrics

    def _get_opd_teacher_model(self):
        if self._opd_teacher_model is None:
            teacher_model_config = build_expert_model_config(
                self.cfg, self.cfg.actor.model
            )
            teacher_model = get_model(teacher_model_config)
            if self.cfg.runner.get("expert_ckpt_path", None):
                teacher_model_dict = torch.load(
                    self.cfg.runner.expert_ckpt_path, map_location="cpu"
                )
                teacher_model.load_state_dict(teacher_model_dict)
            teacher_model.eval()
            teacher_model.requires_grad_(False)
            teacher_model.to("cpu")
            self._opd_teacher_model = teacher_model
        return self._opd_teacher_model

    def _build_sft_data_loader(self):
        if SupportedModel(self.cfg.actor.model.model_type) == SupportedModel.OPENPI:
            repo_id = resolve_lerobot_repo_id(self.cfg.actor.get("sft_data_path"))
            if repo_id is None:
                raise ValueError(
                    "actor.sft_data_path must be set to a local dataset path or "
                    "LeRobot repo id when enable_sft_co_train=True."
                )

            import openpi.training.data_loader as _data

            from rlinf.models.embodiment.openpi.dataconfig import (
                get_openpi_config,
            )

            training_config_name = OmegaConf.select(
                self.cfg.actor.model, "openpi.config_name", default=None
            )
            if not training_config_name:
                raise ValueError(
                    "enable_sft_co_train=True requires actor.model.openpi.config_name."
                )
            data_loader_config = get_openpi_config(
                training_config_name,
                model_path=self.cfg.actor.model.model_path,
                repo_id=repo_id,
                data_kwargs=getattr(self.cfg.actor.model, "openpi_data", None),
            )
            self.data_loader = _data.create_data_loader(
                data_loader_config, framework="pytorch", shuffle=True
            )
            self.sft_iterator = iter(self.data_loader)
            self.train_epoch = 0
            self.sft_loss_weight = self.cfg.actor.get("sft_loss_weight", 0.1)
        else:
            raise KeyError(
                f"not support such model type {self.cfg.actor.model.model_type} for SFT right now."
            )

    def _train_sft_epoch(
        self, metrics_data: dict[str, torch.Tensor], loss: torch.Tensor
    ) -> torch.Tensor:
        """
        Train one epoch of SFT.
        """
        metrics_data["ppo_loss"] = loss.clone().detach().item()

        # Get next data batch
        try:
            observation, actions = next(self.sft_iterator)
        except StopIteration:
            self.train_epoch += 1
            self.data_loader.set_epoch(self.train_epoch)
            self.sft_iterator = iter(self.data_loader)
            observation, actions = next(self.sft_iterator)

        sft_loss = self.model(
            data=(observation, actions),
            forward_type=ForwardType.SFT,
        )
        metrics_data["sft_loss"] = sft_loss.detach().item()
        total_loss = loss + self.sft_loss_weight * sft_loss
        loss = total_loss

        metrics_data["loss_ratio"] = (
            np.abs(metrics_data["sft_loss"]) / np.abs(metrics_data["ppo_loss"])
            if np.abs(metrics_data["ppo_loss"]) > 0
            else float("inf")
        )
        if metrics_data["loss_ratio"] > 1e5:
            self.logger.warning(
                "SFT/PPO loss imbalance detected: "
                f"ratio={metrics_data['loss_ratio']:.3e}, "
                f"sft_loss={metrics_data['sft_loss']:.6f}, "
                f"ppo_loss={metrics_data['ppo_loss']:.6f}, "
                f"sft_loss_weight={self.sft_loss_weight:.6f}"
            )
        return loss

    @torch.no_grad()
    def _score_update_kl_probe(self, forward_inputs: Any) -> dict[str, Any]:
        with (
            torch.random.fork_rng(
                devices=[self.device], device_type=self.torch_device_type
            ),
            self.amp_context,
        ):
            return self.model(forward_inputs=forward_inputs, denoise_probe="score")

    @Worker.timer("run_training")
    def run_training(self) -> None:
        """
        Run the training process using the received rollout batch.
        """
        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device)
        if self.is_optimizer_offloaded:
            self.load_optimizer(self.device)

        self.model.train()
        self._order_training_batch()

        metrics = {}
        if self.cfg.actor.model.get("normalize_values", False):
            stats = self.model.value_stats
            for pool in self.rollout_batches:
                for key in ("prev_values", "returns"):
                    stats.update(
                        pool[key],
                        mask=pool.get("loss_mask"),
                        world_size=self._world_size,
                    )
            for pool in self.rollout_batches:
                for key in ("prev_values", "returns"):
                    pool[key] = stats.normalize(pool[key].to(self.device)).cpu()
            append_to_dict(
                metrics, {"normalization/value_count": stats.count.mean().item()}
            )
        if self.cfg.algorithm.get("recompute_logprobs", False):
            for pool, env_name in zip(
                self.rollout_batches, self._pool_env_names, strict=True
            ):
                append_to_dict(
                    metrics, self.recompute_prev_logprobs(pool, env_name=env_name)
                )
        self._run_policy_updates(metrics)

        if self.cfg.actor.model.get("normalize_observations", False):
            stats = self.model.obs_stats
            for pool in self.rollout_batches:
                states = pool["forward_inputs"]["states"]
                stats.update(
                    states[..., : stats.mean.numel()],
                    mask=pool.get("loss_mask"),
                    world_size=self._world_size,
                )
            append_to_dict(metrics, {"normalization/obs_count": stats.count.item()})
        if self.cfg.algorithm.get("adaptive_kl_threshold") is None:
            self.lr_scheduler.step()
        clear_memory()
        explained_variance_stats = pop_critic_explained_variance_stats(metrics)
        mean_metric_dict = {key: np.mean(value) for key, value in metrics.items()}
        mean_metric_dict = all_reduce_dict(
            mean_metric_dict, op=torch.distributed.ReduceOp.AVG
        )
        if explained_variance_stats:
            reduced_stats = all_reduce_dict(
                explained_variance_stats, op=torch.distributed.ReduceOp.SUM
            )
            mean_metric_dict[CRITIC_EXPLAINED_VARIANCE_KEY] = (
                compute_critic_explained_variance_from_stats(reduced_stats).item()
            )

        return mean_metric_dict

    def needs_entropy_for_loss(self) -> bool:
        """Whether the policy loss consumes per-sample entropy.

        Subclasses whose loss uses entropy beyond the global entropy bonus
        override this to force the forward to compute it.
        """
        return False

    def extra_loss_kwargs(
        self,
        micro_batch: dict[str, torch.Tensor],
        output_dict: dict[str, torch.Tensor],
    ) -> dict:
        """Extra keyword arguments forwarded to the policy loss."""
        return {}

    def _mean_gaussian_kl(self, batches: list[torch.Tensor]) -> float | None:
        """Average global batch means, ignoring batches with no valid samples."""
        stats = torch.stack(batches)
        if self._world_size > 1:
            torch.distributed.all_reduce(stats)
        totals, counts = stats.unbind(dim=-1)
        valid = counts > 0
        if not valid.any():
            return None
        return (totals[valid] / counts[valid]).mean().item()

    def _step_adaptive_lr(self, kl: float, threshold: float) -> None:
        """Adjust the learning rate using the mean Gaussian KL across actor ranks."""
        if not math.isfinite(kl):
            raise FloatingPointError(f"Expected finite Gaussian KL, got {kl}.")
        for group in self.optimizer.param_groups:
            if kl > 2 * threshold:
                group["lr"] = max(group["lr"] / 1.5, 1e-6)
            elif kl < threshold / 2:
                group["lr"] = min(group["lr"] * 1.5, 1e-2)

    def _run_policy_updates(self, metrics: dict[str, list[float]]) -> None:
        threshold = OmegaConf.select(self.cfg, "algorithm.adaptive_kl_threshold")
        epoch_kl = []
        kl_probe = self._update_kl_probe
        if kl_probe is not None:
            kl_probe.begin_round(self.cfg.actor.global_batch_size // self._world_size)

        try:
            updates_used = 0
            self.optimizer.zero_grad()
            global_batches = chain.from_iterable(
                self._global_batch_entries() for _ in range(self.update_epoch)
            )
            for micro_batch_entries in global_batches:
                global_batch_rows = sum(
                    batch["prev_logprobs"].shape[0] for _, batch in micro_batch_entries
                )
                batch_kl = []
                for idx, (env_name, batch) in enumerate(micro_batch_entries):
                    kl_stats = self.train_micro_batch(
                        micro_batch=batch,
                        metrics=metrics,
                        is_last=(idx + 1) == len(micro_batch_entries),
                        global_batch_rows=global_batch_rows,
                        env_name=env_name,
                        kl_probe=kl_probe
                        if kl_probe is not None and kl_probe.needs_reference
                        else None,
                    )
                    if kl_stats is not None:
                        batch_kl.append(kl_stats)
                    # Drop device tensors before staging the next microbatch.
                    micro_batch_entries[idx] = None
                    del batch

                if kl_probe is not None and updates_used == 0:
                    with self.worker_timer("update_kl_reference"):
                        kl_probe.finish_reference()

                self.finish_global_batch(metrics, kl_probe=kl_probe)
                updates_used += 1
                if threshold is not None:
                    epoch_kl.append(torch.stack(batch_kl).sum(dim=0))
                    complete = len(epoch_kl) == len(self._global_batch_plan)
                    if complete or (kl_probe is not None and kl_probe.stopped):
                        kl = self._mean_gaussian_kl(epoch_kl)
                        if kl is not None and complete:
                            self._step_adaptive_lr(kl, threshold)
                        append_to_dict(metrics, {"actor/gaussian_kl": kl or 0.0})
                        epoch_kl.clear()
                if kl_probe is not None and kl_probe.stopped:
                    break

            if kl_probe is not None:
                append_to_dict(
                    metrics,
                    kl_probe.round_metrics(
                        updates_used, len(self._global_batch_plan) * self.update_epoch
                    ),
                )
        finally:
            if kl_probe is not None:
                kl_probe.end_round()

    def train_micro_batch(
        self,
        micro_batch: dict[str, torch.Tensor],
        metrics: dict[str, list[float]],
        *,
        is_last: bool,
        global_batch_rows: int | None = None,
        env_name: str | None = None,
        kl_probe: UpdateKLProbe | None = None,
    ) -> torch.Tensor | None:
        """Accumulate the gradient of one micro-batch.

        Args:
            micro_batch: Transitions of one observation format and model I/O profile.
            metrics: Metrics to append to.
            is_last: Whether this micro-batch ends its global batch.
            global_batch_rows: Rows in the global batch; defaults to
                ``gradient_accumulation`` micro-batches of this size.
            env_name: Optional ``actor.model.envs`` key for this micro-batch.
            kl_probe: Probe capturing the reference statistics for this batch.

        Returns:
            Gaussian KL sum and valid row count when adaptive scheduling is enabled.
        """
        micro_batch_rows = micro_batch["prev_logprobs"].shape[0]
        if global_batch_rows is None:
            global_batch_rows = micro_batch_rows * self.gradient_accumulation
        adaptive_kl = self.cfg.algorithm.get("adaptive_kl_threshold") is not None
        if adaptive_kl:
            # Device staging replaces the tensors in the input dictionary.
            host_inputs = dict(micro_batch["forward_inputs"])
        micro_batch = put_tensor_device(micro_batch, self.device)
        backward_ctx = self.before_micro_batch(self.model, is_last_micro_batch=is_last)
        advantages = micro_batch["advantages"]
        prev_logprobs = micro_batch["prev_logprobs"]
        returns = micro_batch.get("returns", None)
        prev_values = micro_batch.get("prev_values", None)
        loss_mask = micro_batch.get("loss_mask", None)
        loss_mask_ratio = micro_batch.get("loss_mask_ratio", None)
        forward_inputs = micro_batch.get("forward_inputs", None)

        kwargs: dict[str, Any] = (
            kl_probe.capture_kwargs.copy() if kl_probe is not None else {}
        )
        if env_name is not None:
            kwargs["env_name"] = env_name
        if SupportedModel(self.cfg.actor.model.model_type) in [
            SupportedModel.OPENVLA,
            SupportedModel.OPENVLA_OFT,
            SupportedModel.PI0_FAST,
        ]:
            temperature = self.cfg.rollout.sampling_params.temperature_train
            if (
                SupportedModel(self.cfg.actor.model.model_type)
                == SupportedModel.PI0_FAST
                and not self.cfg.rollout.sampling_params.do_sample
            ):
                temperature = 1.0
            kwargs["temperature"] = temperature
            kwargs["top_k"] = self.cfg.rollout.sampling_params.top_k
        elif SupportedModel(self.cfg.actor.model.model_type) in [
            SupportedModel.GR00T,
            SupportedModel.GR00T_N1D6,
            SupportedModel.GR00T_N1D7,
            SupportedModel.ABOT_M0,
        ]:
            kwargs["prev_logprobs"] = prev_logprobs

        if adaptive_kl:
            kwargs["compute_action_distribution"] = True
        if self.cfg.actor.model.get("normalize_values", False):
            kwargs["normalized_values"] = True
        if self.cfg.algorithm.loss_type == "ppo_gaussian":
            kwargs["compute_action_means"] = True
        compute_values = self.cfg.algorithm.adv_type == "gae"
        compute_entropy = (
            self.cfg.algorithm.entropy_bonus > 0
            or self.cfg.algorithm.get("log_entropy_metrics", False)
            or self.needs_entropy_for_loss()
        )
        with self.amp_context:
            output_dict = self.model(
                forward_inputs=forward_inputs,
                compute_logprobs=True,
                compute_entropy=compute_entropy,
                compute_values=compute_values,
                use_cache=False,
                **kwargs,
            )

        if kl_probe is not None:
            kl_probe.capture_reference(output_dict.pop("denoise_probe"), loss_mask)

        if SupportedModel(self.cfg.actor.model.model_type) in [
            SupportedModel.GR00T,
            SupportedModel.GR00T_N1D6,
            SupportedModel.GR00T_N1D7,
            SupportedModel.ABOT_M0,
        ]:
            prev_logprobs = output_dict["prev_logprobs"]

        rollout_logprobs = (
            micro_batch["rollout_logprobs"]
            if self.cfg.algorithm.get("importance_sampling_fix", False)
            else None
        )
        loss_kwargs = build_policy_loss_kwargs(
            task_type=self.cfg.runner.task_type,
            algorithm_cfg=self.cfg.algorithm,
            logprobs=output_dict["logprobs"],
            old_logprobs=prev_logprobs,
            advantages=advantages,
            loss_mask=loss_mask,
            rollout_logprobs=rollout_logprobs,
            fast_path_zero_loss_mask=False,
            logprob_type=self.cfg.algorithm.logprob_type,
            reward_type=self.cfg.algorithm.reward_type,
            single_action_dim=self.cfg.actor.model.get("action_dim", 7),
            values=output_dict.get("values", None),
            returns=returns,
            prev_values=prev_values,
            value_clip=self.cfg.algorithm.get("value_clip", None),
            huber_delta=self.cfg.algorithm.get("huber_delta", None),
            loss_mask_ratio=loss_mask_ratio,
            critic_warmup=self.optimizer_steps < self.critic_warmup_steps,
            logprob_mask=output_dict.get("logprob_mask", None),
            log_logprob_diagnostics=self.cfg.algorithm.get(
                "log_logprob_diagnostics", False
            ),
        )
        if self.cfg.algorithm.loss_type == "ppo_gaussian":
            loss_kwargs.update(
                action_means=output_dict["action_means"],
                critic_coef=self.cfg.algorithm.get("critic_coef", 4.0),
                bounds_loss_coef=self.cfg.algorithm.get("bounds_loss_coef", 0.0001),
            )
        loss_kwargs.update(self.extra_loss_kwargs(micro_batch, output_dict))

        loss, metrics_data = policy_loss(**loss_kwargs)
        kl_stats = None
        if adaptive_kl:
            with torch.no_grad():
                mean = output_dict["action_means"].detach()
                logstd = output_dict["action_logstd"].detach()
                old_mean = forward_inputs["old_action_mean"]
                old_logstd = forward_inputs["old_action_logstd"]
                log_ratio = old_logstd - logstd
                normalized_delta = (mean - old_mean) * (-old_logstd).exp()
                kl = log_ratio + 0.5 * (
                    (-2 * log_ratio).expm1() + normalized_delta.square()
                )
                kl_stats = _gaussian_kl_stats(kl.float(), loss_mask)
                host_inputs["old_action_mean"].copy_(mean)
                host_inputs["old_action_logstd"].copy_(logstd)
        entropy_loss = torch.tensor(0.0, device=Worker.torch_platform.current_device())
        if compute_entropy and not loss_kwargs["critic_warmup"]:
            entropy = output_dict.get("entropy", None)
            if entropy is not None and self.cfg.algorithm.entropy_bonus <= 0:
                entropy = entropy.detach()
            if entropy is not None:
                entropy_mask = loss_mask
                logprob_mask = output_dict.get("logprob_mask", None)
                if logprob_mask is not None:
                    entropy_mask = logprob_mask.to(dtype=torch.bool)
                    if loss_mask is not None:
                        env_mask = loss_mask.to(
                            device=entropy_mask.device, dtype=torch.bool
                        )
                        while env_mask.ndim > 1 and env_mask.shape[-1] == 1:
                            env_mask = env_mask.squeeze(-1)
                        while env_mask.ndim < entropy_mask.ndim:
                            env_mask = env_mask.unsqueeze(-1)
                        entropy_mask = entropy_mask & env_mask
                entropy_loss = compute_entropy_loss(
                    entropy,
                    entropy_type=self.cfg.algorithm.entropy_type,
                    loss_mask=entropy_mask,
                    action_dim=self.cfg.actor.model.get("action_dim", 7),
                    batch_size=output_dict["logprobs"].shape[0],
                )
                if self.cfg.algorithm.entropy_bonus > 0:
                    loss -= self.cfg.algorithm.entropy_bonus * entropy_loss
        metrics_data["actor/entropy_loss"] = entropy_loss.detach().item()
        if compute_entropy:
            metrics_data["actor/entropy"] = entropy_loss.detach().item()
            metrics_data["actor/entropy_bonus_term"] = (
                self.cfg.algorithm.entropy_bonus * entropy_loss.detach().item()
            )

        if self.enable_sft_co_train:
            loss = self._train_sft_epoch(metrics_data, loss)

        # The loss is this micro-batch's mean; dividing by its share of the global
        # batch makes the accumulated gradient the global batch's mean.
        loss /= global_batch_rows / micro_batch_rows
        with backward_ctx:
            self.grad_scaler.scale(loss).backward()

        metrics_data["actor/total_loss"] = loss.detach().item()
        append_to_dict(metrics, metrics_data)
        return kl_stats

    def set_global_step(self, global_step: int) -> None:
        """
        Set the global step for the model, if needed.
        """
        self.version = global_step
        if hasattr(self.model, "set_global_step"):
            self.model.set_global_step(global_step)

    def finish_global_batch(
        self,
        metrics: dict[str, list[float]],
        *,
        kl_probe: UpdateKLProbe | None = None,
    ) -> None:
        """Apply the optimizer step and optionally check the updated policy."""
        self.torch_platform.empty_cache()
        grad_norm, lr_list = self.optimizer_step()
        self.optimizer.zero_grad()
        with (
            self.worker_timer("update_kl_probe")
            if kl_probe is not None
            else nullcontext(),
            kl_probe.check() if kl_probe is not None else nullcontext(),
        ):
            metric_data = self.build_optimizer_step_metrics(grad_norm, lr_list)
            append_to_dict(metrics, metric_data)
