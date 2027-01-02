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

import time
from functools import partial
from typing import Callable, Optional, Sequence

import torch
import torch.distributed
from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.num_microbatches_calculator import get_num_microbatches
from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
from megatron.core.transformer import TransformerConfig
from megatron.training.global_vars import get_args
from megatron.training.training import unwrap_model
from megatron.training.utils import average_losses_across_data_parallel_group
from omegaconf import DictConfig

import rlinf.algorithms  # noqa: F401
from rlinf.algorithms.registry import (
    calculate_adv_and_returns,
)
from rlinf.data.schema.actor_batch import DynamicActorBatch, pad_actor_batch_rows
from rlinf.data.schema.reasoning_requests import get_batch_size, get_seq_length
from rlinf.data.schema.reasoning_results import (
    BatchResizingIterator,
    DynamicRolloutResult,
    RolloutResult,
)
from rlinf.hybrid_engines.megatron.megatron_model_manager import (
    MegatronModelManager,
)
from rlinf.hybrid_engines.megatron.utils import collect_mtp_loss
from rlinf.scheduler import Channel, Worker
from rlinf.scheduler.worker.routing import get_group_world_size
from rlinf.utils.actor_batch_ops import (
    receive_step_groups,
    restore_ragged_order,
    split_ragged_microbatches,
)
from rlinf.utils.data_iter_utils import (
    get_iterator_k_split,
    get_last_rank,
    get_reverse_idx,
    get_seqlen_balanced_partitions,
    split_dynamic_batch_size,
)
from rlinf.utils.distributed import (
    RolloutDataBalance,
    all_reduce_int,
    broadcast_tensor_within_pp,
    compute_rollout_metrics,
    masked_normalization,
)
from rlinf.utils.metric_utils import (
    CRITIC_EXPLAINED_VARIANCE_KEY,
    CRITIC_EXPLAINED_VARIANCE_STAT_KEYS,
    EFFECTIVE_TOKEN_METRIC_WEIGHT_KEY,
    TOKEN_METRIC_WEIGHT_KEY,
    attach_token_weighted_metrics,
    compute_critic_explained_variance_from_stats,
    finalize_token_weighted_metrics,
    is_token_weighted_metric_key,
)
from rlinf.utils.placement import ModelParallelComponentPlacement, PlacementMode
from rlinf.utils.resharding.mcore_weight_reshard import MegatronCoreWeightReshard
from rlinf.utils.resharding.reshard_config import ReshardConfig
from rlinf.utils.train_utils import (
    set_eval,
    set_sync_funcs,
    set_train,
)
from rlinf.utils.utils import (
    MicrobatchLossContext,
    build_worker_microbatch_loss_context,
    clear_memory,
    configure_batch_sizes,
    cpu_dict,
    cpu_weight_swap,
    get_loss_agg_func,
)
from rlinf.workers.dynamic_scheduler.utils import (
    get_scheduler_channel,
    get_scheduler_request_queue,
    get_scheduler_response_queue,
    get_valid_dp_sizes,
)

try:
    from params_resharding import resharding_init

    HAVE_RESHARDING = True
except ImportError:
    HAVE_RESHARDING = False


# base model for MegatronActor and MegatronCritic
class MegatronWorker(MegatronModelManager, Worker):
    """The class for running the actor/critic training using Megatron."""

    def __init__(
        self, cfg: DictConfig, placement: ModelParallelComponentPlacement, role
    ):
        """Initialize the MegatronWorker.

        Args:
            cfg (DictConfig): The configuration for the worker.
        """
        Worker.__init__(self)
        self.role = role
        role_cfg = getattr(cfg, role, None)
        self.role_cfg = role_cfg
        if role_cfg is None:
            raise ValueError(f"Role {role} is not defined in the configuration.")
        super().__init__(role_cfg)
        self.cfg = cfg
        self.inference_cfg = getattr(cfg, "_".join([role, "inference"]), None)
        if self.inference_cfg is None:
            # compatible with old code
            self.inference_cfg = getattr(cfg, "inference", None)

        self.component_placement = placement

        # Data configurations
        self.response_len = (
            role_cfg.model.encoder_seq_length - cfg.data.max_prompt_length
        )
        self.average_response_len = self.response_len

        # value inference of critic model uses this option as well
        # will use a better unifed name in the future
        self.logprob_forward_micro_batch_size = (
            self.cfg.algorithm.logprob_forward_micro_batch_size
        )

        self.kl_beta = self.cfg.algorithm.kl_beta
        self.kl_penalty_type = self.cfg.algorithm.kl_penalty_type
        self.loss_agg_func = get_loss_agg_func(
            self.cfg.algorithm.loss_agg_func,
            algorithm_cfg=self.cfg.algorithm,
            default_norm_constant=self.response_len,
        )

        # Actor configurations
        self.enable_dynamic_batch_size = self.cfg.runner.enable_dynamic_batch_size
        self.max_tokens_per_mbs = self.cfg.runner.max_tokens_per_mbs
        self.logprob_max_tokens_per_mbs = self.cfg.runner.get(
            "logprob_max_tokens_per_mbs", None
        )
        self.offload_optimizer = self.role_cfg.offload_optimizer
        self.offload_weight = self.role_cfg.offload_weight
        self.offload_grad = self.role_cfg.offload_grad

        self.ref_policy_state_dict = None
        self.is_pipeline = self._use_streaming_pipeline(placement)
        self.placement_mode = placement._placement_mode
        self.rollout_sync_mode = placement._rollout_sync_mode
        self.enable_dp_load_balance = self.role_cfg.get("enable_dp_load_balance", False)
        self.variable_seq_lengths = self.cfg.actor.model.variable_seq_lengths
        self.encoder_seq_length = self.cfg.actor.model.encoder_seq_length

        # Data I/O configurations
        self.num_train_steps = self.cfg.algorithm.n_minibatches
        self.is_data_io_rank = (
            parallel_state.get_tensor_model_parallel_rank() == 0
            and parallel_state.get_context_parallel_rank() == 0
            and parallel_state.get_pipeline_model_parallel_rank() == 0
        )
        assert (
            self.cfg.data.rollout_batch_size * self.cfg.algorithm.group_size
        ) % parallel_state.get_data_parallel_world_size() == 0, (
            f"rollout_batch_size * group_size must be divisible by {role} data parallel size."
        )
        self.total_batch_size_per_dp = (
            self.cfg.data.rollout_batch_size
            * self.cfg.algorithm.group_size
            // parallel_state.get_data_parallel_world_size()
        )
        self.do_down_sampling = (
            self.cfg.algorithm.get("down_sampling", False)
            and self.cfg.algorithm.down_sampling.do_down_sampling
        )
        if self.do_down_sampling:
            self.down_sampling_config = (
                self.cfg.algorithm.down_sampling.down_sampling_config
            )

        self.use_profiler = self.role_cfg.megatron.use_profiler
        if self.use_profiler:
            self.init_profiler()

        self._init_auto_scheduler(role)

    def _use_streaming_pipeline(
        self, placement: ModelParallelComponentPlacement
    ) -> bool:
        """Whether this worker streams rollout chunks through the base pipeline path."""
        return placement.is_pipeline

    def _init_auto_scheduler(self, role: str):
        self.use_auto_scheduler = self.placement_mode == PlacementMode.AUTO
        self.use_pre_process_policy = (
            getattr(self.cfg.cluster, "use_pre_process_policy", False)
            and self.use_auto_scheduler
        )
        self.recreate_nccl_groups = (
            getattr(self.cfg.cluster, "recreate_nccl_groups", False)
            and self.use_pre_process_policy
        )

        if self.use_auto_scheduler:
            assert HAVE_RESHARDING, (
                "params_resharding is not installed, resharding is not supported"
            )
        if self.use_auto_scheduler and self._rank == 0:
            self.schedule_channel = self.connect_channel(
                get_scheduler_channel(role, self._rank)
            )
            self.scheduler_request_queue = get_scheduler_request_queue()
            self.scheduler_response_queue = get_scheduler_response_queue()

    def _load_weight_and_optimizer(self):
        # Acquire the GPUs to ensure that no one is using them before loading models
        # Otherwise, it may lead to OOM
        if not self.is_running:
            return
        with self.device_lock:
            self.onload_model_weights_and_grad(load_grad=self.offload_grad)
            self.onload_megatron_optimizer()

    def _offload_weight_and_optimizer(self):
        self.offload_weight_and_optimizer()

    def offload_weight_and_optimizer(
        self,
        offload_weight: bool = True,
        offload_optimizer: bool = True,
        offload_grad: bool = True,
    ) -> None:
        """Offload configured model weights, gradients, and optimizer states to CPU."""
        if not self.is_running:
            return
        with self.device_lock:
            if offload_weight or offload_grad:
                self.offload_model_weights_and_grad(
                    offload_grad=offload_grad and self.offload_grad,
                    offload_weight=offload_weight and self.offload_weight,
                )
            if offload_optimizer and self.offload_optimizer:
                self.offload_megatron_optimizer()

    def _checkpoint_offload_flags(self) -> tuple[bool, bool, bool]:
        """Preserve residency on dedicated GPUs and free shared GPUs after I/O."""
        if (
            self.placement_mode == PlacementMode.COLLOCATED
            or self.use_pre_process_policy
        ):
            return super()._checkpoint_offload_flags()
        return (
            self.is_weight_offloaded,
            self.is_grad_offloaded,
            self.is_optimizer_offloaded,
        )

    # will be overrided in subclasses
    def init_worker_customize(self):
        pass

    @property
    def reshard_model_config(self) -> TransformerConfig:
        """Configuration of the model whose parameters are being resharded."""
        return self.provider if self.mbridge else self.transformer_config

    def init_worker(self):
        self.setup_model_and_optimizer()

        if self.use_auto_scheduler:
            self.init_trainer_resharding()
            if not self.is_running:
                return

        # initialization of ref_policy_state_dict and rollout_resharding_conf
        # are moved to MegatronActor.init_worker
        self.init_worker_customize()

        if self.component_placement.has_dedicated_inference_for_role(self.role):
            model_config = self.reshard_model_config
            inference_reshard_config = ReshardConfig(
                model_type=self.inference_cfg.model_type,
                model_config=model_config,
                vision_config=getattr(model_config, "vision_config", None),
                reshard_weights_format="mcore",
                reshard_tp_size=self.inference_cfg.model.tensor_model_parallel_size,
                reshard_pp_size=self.inference_cfg.model.pipeline_model_parallel_size,
                mg_ep_size=self.role_cfg.model.expert_model_parallel_size,
                mg_tpe_size=self.role_cfg.model.expert_tensor_parallel_size,
                moe_grouped_gemm=self.role_cfg.model.get("moe_grouped_gemm", None),
            )
            self.inference_weights_reshard = MegatronCoreWeightReshard(
                inference_reshard_config
            )
            self._setup_inference_weight_dst_ranks()

        # Offload after init only when GPUs are shared with rollout or critic.
        if (
            self.placement_mode == PlacementMode.COLLOCATED
            or self.use_pre_process_policy
        ):
            self.offload_weight_and_optimizer()
        torch.distributed.barrier()

    def get_batch(
        self, channel: Channel, tag: Optional[str] = None
    ) -> tuple[dict[str, torch.Tensor], RolloutResult]:
        if tag is not None:
            # for pipeline mode to filter channel communicate time.
            start_time = time.perf_counter()
        if channel.is_local:
            # Local channel, every process will put its own data locally
            # No need to broadcast
            result: RolloutResult = channel.get()
        else:
            if self.is_data_io_rank:
                result: RolloutResult = channel.get()
            else:
                result = None
            result = self.broadcast(
                result,
                groups=[
                    (self._group_name, parallel_state._MODEL_PARALLEL_GLOBAL_RANKS)
                ],
            )
            result = self.broadcast(
                result,
                groups=[
                    (self._group_name, parallel_state._CONTEXT_PARALLEL_GLOBAL_RANKS)
                ],
            )

        batch = result.to_actor_batch(
            self.cfg.data.max_prompt_length,
            self.role_cfg.model.encoder_seq_length,
            self.tokenizer.eos_token_id,
        )

        if tag is not None:
            duration = time.perf_counter() - start_time
            self._timer_metrics[tag] = self._timer_metrics.get(tag, 0.0) - duration
        return batch, result

    def _get_sample_count_from_rollout_results(
        self, rollout_results: list[RolloutResult]
    ):
        return sum(r.num_sequence for r in rollout_results)

    def get_dynamic_batch_as_much(
        self,
        input_channel: Channel,
        min_num_samples: int,
        max_num_samples: int,
        cliped_results=[],
        unfinished_result=None,
    ):
        assert not input_channel.is_local
        rollout_results = cliped_results
        if self.is_data_io_rank:
            # get min_num_samples
            while (
                self._get_sample_count_from_rollout_results(rollout_results)
                < min_num_samples
            ):
                if unfinished_result is not None:
                    rollout_result: RolloutResult = unfinished_result.wait()
                    unfinished_result = None
                else:
                    rollout_result: RolloutResult = input_channel.get()
                rollout_results.append(rollout_result)

            # try to get result as much
            # get result in every 0.1s and do all reduce to get the min result between dp (result_len)
            # stop at: the min result between dp (result_len) is same as the last min result
            last_result_len = 0
            result_len = len(rollout_results)
            time_until = time.time() + 0.1
            while last_result_len < result_len:
                if (
                    self._get_sample_count_from_rollout_results(rollout_results)
                    < max_num_samples
                ):
                    if unfinished_result is None:
                        unfinished_result = input_channel.get(async_op=True)
                    else:
                        time.sleep(0.001)
                    if unfinished_result.done():
                        rollout_results.append(unfinished_result.wait())
                        unfinished_result = None
                    if time.time() >= time_until:
                        last_result_len = result_len
                        result_len = all_reduce_int(
                            len(rollout_results),
                            group=parallel_state.get_data_parallel_group(),
                        )
                        if last_result_len < result_len:
                            time_until = time.time() + 0.1
                else:
                    last_result_len = result_len
                    result_len = all_reduce_int(
                        len(rollout_results),
                        group=parallel_state.get_data_parallel_group(),
                    )

        # broadcast to other ranks
        if not self.is_data_io_rank:
            result_len = None
        result_len = self.broadcast(
            result_len,
            groups=[(self._group_name, parallel_state._MODEL_PARALLEL_GLOBAL_RANKS)],
        )
        result_len = self.broadcast(
            result_len,
            groups=[(self._group_name, parallel_state._CONTEXT_PARALLEL_GLOBAL_RANKS)],
        )
        if self.is_data_io_rank:
            cliped_results = list(rollout_results[result_len:])
            rollout_results = rollout_results[:result_len]
        else:
            rollout_results = [None for _ in range(result_len)]
        for i in range(result_len):
            rollout_result = rollout_results[i]
            rollout_result = self.broadcast(
                rollout_result,
                groups=[
                    (self._group_name, parallel_state._MODEL_PARALLEL_GLOBAL_RANKS)
                ],
            )
            rollout_result = self.broadcast(
                rollout_result,
                groups=[
                    (self._group_name, parallel_state._CONTEXT_PARALLEL_GLOBAL_RANKS)
                ],
            )
            rollout_results[i] = rollout_result

        batches = []
        for rollout_result in rollout_results:
            batch = rollout_result.to_actor_batch(
                self.cfg.data.max_prompt_length,
                self.role_cfg.model.encoder_seq_length,
                self.tokenizer.eos_token_id,
            )
            batches.append(batch)

        batch = RolloutResult.merge_batches(batches)
        rollout_result = RolloutResult.merge_result_list(rollout_results)
        return batch, rollout_result, result_len, cliped_results, unfinished_result

    def put_result(self, result: RolloutResult, channel: Channel | list[Channel]):
        # consider the case that this megatron worker needs to
        # transfer data to multiple destinations through
        # multiple channels
        if not isinstance(channel, list):
            channel = [channel]
        for ch in channel:
            if ch.is_local:
                # Local channel, every process will put its own data locally
                # No need to broadcast
                ch.put(result)
            else:
                if self.is_data_io_rank:
                    ch.put(result, async_op=True)

    def _get_num_microbatches(self, batch: dict[str, torch.Tensor], forward_only: bool):
        if forward_only:
            batch_size = get_batch_size(batch)
            return max(1, batch_size // self.logprob_forward_micro_batch_size)
        else:
            return get_num_microbatches()

    def _get_response_loss_mask(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return the response-token mask used to count valid minibatch tokens."""
        return batch["response_mask"][:, -self.response_len :]

    def _preserve_row_mean(self) -> bool:
        """Whether ``token-mean`` batches normalize per sequence."""
        return False

    def _build_microbatch_loss_context(
        self,
        batch: Optional[dict[str, torch.Tensor] | DynamicActorBatch],
        num_microbatches: int,
        forward_only: bool,
    ) -> Optional[MicrobatchLossContext]:
        """Build the stateless loss normalization context for one minibatch."""
        if forward_only:
            return None
        dp_size = parallel_state.get_data_parallel_world_size()
        return build_worker_microbatch_loss_context(
            algorithm_cfg=self.cfg.algorithm,
            loss_agg_func=self.loss_agg_func,
            batch=batch,
            num_microbatches=num_microbatches,
            enable_dynamic_batch_size=self.enable_dynamic_batch_size,
            dp_size=dp_size,
            dp_group=parallel_state.get_data_parallel_group() if dp_size > 1 else None,
            pipeline_tokens_per_mbs=(
                self.average_response_len * self.role_cfg.micro_batch_size
                if batch is None
                else None
            ),
            get_response_mask=self._get_response_loss_mask,
            preserve_row_mean=self._preserve_row_mean(),
            torch_platform=self.torch_platform,
        )

    def _apply_microbatch_loss_scale(
        self,
        loss: torch.Tensor,
        metrics_data: dict[str, torch.Tensor],
        mask: torch.Tensor,
        loss_ctx: Optional[MicrobatchLossContext],
    ) -> torch.Tensor:
        """Apply microbatch loss scaling from ``loss_ctx`` when provided."""
        if loss_ctx is not None:
            return loss_ctx.scale_loss_and_metrics(loss, metrics_data, mask)
        return loss

    def _reduce_microbatch_metrics(
        self,
        metrics_data: dict[str, torch.Tensor],
        mask: torch.Tensor,
        loss_ctx: Optional[MicrobatchLossContext],
    ) -> None:
        """Reduce microbatch metrics across DP ranks, summing sufficient statistics."""
        attach_token_weighted_metrics(
            metrics_data,
            mask if loss_ctx is not None and loss_ctx.weight_token_metrics else None,
        )
        has_token_weight = TOKEN_METRIC_WEIGHT_KEY in metrics_data
        has_eff_weight = EFFECTIVE_TOKEN_METRIC_WEIGHT_KEY in metrics_data
        dp_group = parallel_state.get_data_parallel_group()
        for k in sorted(metrics_data.keys()):
            v = metrics_data[k]
            if v is None:
                continue
            is_sum_stat = (
                k in CRITIC_EXPLAINED_VARIANCE_STAT_KEYS
                or is_token_weighted_metric_key(
                    k,
                    has_token_weight=has_token_weight,
                    has_eff_weight=has_eff_weight,
                )
            )
            if is_sum_stat:
                v = v.detach().clone()
                torch.distributed.all_reduce(
                    v,
                    op=torch.distributed.ReduceOp.SUM,
                    group=dp_group,
                )
                metrics_data[k] = v
            else:
                metrics_data[k] = average_losses_across_data_parallel_group([v])

    def _max_tokens_per_mbs(self, forward_only: bool) -> int:
        if forward_only and self.logprob_max_tokens_per_mbs is not None:
            return self.logprob_max_tokens_per_mbs
        return self.max_tokens_per_mbs

    def _dummy_row_len(self) -> int:
        """Minimum padded dummy-row length compatible with CP and sequence parallelism."""
        tp = (
            parallel_state.get_tensor_model_parallel_world_size()
            if torch.distributed.is_initialized()
            else 1
        )
        cp = (
            parallel_state.get_context_parallel_world_size()
            if torch.distributed.is_initialized()
            else 1
        )
        if cp > 1:
            return tp * cp * 2
        if self.transformer_config.sequence_parallel:
            return tp
        return 1

    def run_forward_backward(self, batch: dict[str, torch.Tensor], forward_only=True):
        """Run the forward and backward pass on the model.

        Args:
            batch (Dict[str, torch.Tensor]): The input batch for the forward pass.
            forward_only (bool): If True, only run the forward pass without backpropagation.
        """
        clear_memory()
        if self.enable_dynamic_batch_size:
            # Enable dynamic batch sizing
            batch_iter, total_seqlen, num_microbatches, self.dbs_indices = (
                split_dynamic_batch_size(
                    batch=batch,
                    cp_world_size=parallel_state.get_context_parallel_world_size(),
                    vpp_world_size=parallel_state.get_virtual_pipeline_model_parallel_world_size(),
                    max_tokens_per_mbs=self._max_tokens_per_mbs(forward_only),
                    microbatch_group_size_per_vp_stage=self.transformer_config.microbatch_group_size_per_vp_stage,
                )
            )
        else:
            total_seqlen = get_seq_length(batch)
            num_microbatches = self._get_num_microbatches(batch, forward_only)
            batch_iter = get_iterator_k_split(batch, num_splits=num_microbatches)

        fwd_bwd_function = get_forward_backward_func()
        self.num_microbatches = num_microbatches
        self.return_loss = not forward_only
        loss_ctx = self._build_microbatch_loss_context(
            batch, num_microbatches, forward_only
        )

        self.log_debug(f"{total_seqlen=}, {num_microbatches=}")

        if self.use_profiler:
            self.profiler.start(forward_only=forward_only)
            forward_backward_record = (
                self.forward_only_record
                if forward_only
                else self.megatron_forward_backward_record
            )
            forward_backward_record.start()
        forward_outputs = fwd_bwd_function(
            forward_step_func=self.get_forward_step_func(loss_ctx),
            data_iterator=self.make_data_iterator_list(batch_iter),
            model=self.model,
            num_microbatches=num_microbatches,
            forward_only=forward_only,
            seq_length=total_seqlen,
            micro_batch_size=1,
            collect_non_loss_data=forward_only,
        )
        if self.use_profiler:
            forward_backward_record.stop()
            self.profiler.stop(forward_only=forward_only)

        outputs = self._process_fwd_bwd_outputs(forward_outputs, forward_only)

        return outputs

    def run_forward_backward_iterator(
        self, batch_iterator: BatchResizingIterator, forward_only: bool = False
    ):
        """Run the forward and backward pass on the model using batch resizing iterator.

        This function is solely intended for the training step of pipeline mode, which mixes RL pipeline with training pipeline parallelism.
        So this function enforces forward_only to be false.

        Args:
            batch_iterator (Iterator): The input batch iterator for the forward pass.
        """
        clear_memory()
        assert not self.enable_dynamic_batch_size, (
            "Dynamic batch size is not supported in pipeline mode."
        )

        sample_batch = batch_iterator.prefetch_one_batch()
        total_seqlen = get_seq_length(sample_batch)
        num_microbatches = self._get_num_microbatches(sample_batch, forward_only)

        fwd_bwd_function = get_forward_backward_func()
        self.num_microbatches = num_microbatches
        self.return_loss = not forward_only
        loss_ctx = self._build_microbatch_loss_context(
            None, num_microbatches, forward_only
        )

        self.log_debug(f"{total_seqlen=}, {num_microbatches=}")

        if self.use_profiler:
            self.profiler.start(forward_only=forward_only)
            forward_backward_record = (
                self.forward_only_record
                if forward_only
                else self.megatron_forward_backward_record
            )
            forward_backward_record.start()
        forward_outputs = fwd_bwd_function(
            forward_step_func=self.get_forward_step_func(loss_ctx),
            data_iterator=self.make_data_iterator_list(batch_iterator),
            model=self.model,
            num_microbatches=num_microbatches,
            forward_only=forward_only,
            seq_length=total_seqlen,
            micro_batch_size=1,
            collect_non_loss_data=forward_only,
        )
        if self.use_profiler:
            forward_backward_record.stop()
            self.profiler.stop(forward_only=forward_only)

        outputs = self._process_fwd_bwd_outputs(forward_outputs, forward_only)

        return outputs

    def _process_fwd_bwd_outputs(
        self, forward_outputs: dict[str, torch.Tensor], forward_only: bool
    ):
        if forward_only:
            outputs = torch.cat(forward_outputs) if len(forward_outputs) > 0 else None
            if self.enable_dynamic_batch_size and outputs is not None:
                indices = sum(self.dbs_indices, [])
                assert len(indices) == outputs.size(0), (
                    f"Dynamic batch size indices length {len(indices)} does not equal output length {outputs.size()}"
                )
                revert_indices = torch.tensor(
                    get_reverse_idx(indices), dtype=torch.long
                )
                outputs = outputs[revert_indices]
            outputs = broadcast_tensor_within_pp(outputs)
        else:
            outputs = {}
            if forward_outputs:
                keys = forward_outputs[0].keys()
                explained_variance_stats = {}
                has_explained_variance_stats = any(
                    key in keys for key in CRITIC_EXPLAINED_VARIANCE_STAT_KEYS
                )
                token_weighted_metrics = {}
                has_token_metric_weight = TOKEN_METRIC_WEIGHT_KEY in keys
                has_eff_token_weight = EFFECTIVE_TOKEN_METRIC_WEIGHT_KEY in keys
                for key in keys:
                    if key in CRITIC_EXPLAINED_VARIANCE_STAT_KEYS:
                        explained_variance_stats[key] = torch.stack(
                            [loss_reduced[key] for loss_reduced in forward_outputs]
                        ).sum()
                        continue
                    if (
                        key == CRITIC_EXPLAINED_VARIANCE_KEY
                        and has_explained_variance_stats
                    ):
                        continue
                    if is_token_weighted_metric_key(
                        key,
                        has_token_weight=has_token_metric_weight,
                        has_eff_weight=has_eff_token_weight,
                    ):
                        token_weighted_metrics[key] = torch.stack(
                            [loss_reduced[key] for loss_reduced in forward_outputs]
                        ).sum()
                        continue
                    metric_mean = torch.stack(
                        [loss_reduced[key] for loss_reduced in forward_outputs]
                    ).mean()
                    outputs[key] = metric_mean.cpu().item()
                if token_weighted_metrics:
                    outputs.update(
                        finalize_token_weighted_metrics(token_weighted_metrics)
                    )
                if explained_variance_stats:
                    outputs[CRITIC_EXPLAINED_VARIANCE_KEY] = (
                        compute_critic_explained_variance_from_stats(
                            explained_variance_stats
                        )
                        .cpu()
                        .item()
                    )
            output_list = [outputs]
            torch.distributed.broadcast_object_list(output_list, get_last_rank())
            outputs = output_list[0]
        return outputs

    # Training
    def training_step(self, batch: dict[str, torch.Tensor] | BatchResizingIterator):
        """Run a single training step on the model.

        Args:
            batch (Dict[str, torch.Tensor] | BatchResizingIterator): The input batch containing the data for the forward pass.
        """
        set_sync_funcs(self, forward_only=False)
        for model_chunk in self.model:
            model_chunk.zero_grad_buffer()
        self.optimizer.zero_grad()

        if isinstance(batch, BatchResizingIterator):
            train_metrics = self.run_forward_backward_iterator(batch)
        else:
            train_metrics = self.run_forward_backward(batch, forward_only=False)
        increment = (
            self.total_batch_size_per_dp
            * parallel_state.get_data_parallel_world_size()
            // self.cfg.algorithm.n_minibatches
        )
        success, grad_norm, num_zeros_in_grad, lr = self.optimizer_step(increment)

        if self.trains_mtp:
            train_metrics[f"{self.role}/mtp_loss"] = collect_mtp_loss(
                self.num_microbatches,
                self.provider.mtp_num_layers,
                next(self.model[-1].parameters()).device,
            ).item()

        # Training metrics
        train_metrics[f"{self.role}/grad_norm"] = (
            grad_norm if grad_norm is not None else float("nan")
        )
        train_metrics[f"{self.role}/num_zeros_in_grad"] = (
            num_zeros_in_grad if num_zeros_in_grad is not None else float("nan")
        )
        train_metrics[f"{self.role}/lr"] = lr if lr is not None else float("nan")
        train_metrics[f"{self.role}/update_success"] = int(success)

        return train_metrics

    def _training_setup(self):
        set_train(self)
        self.calc_num_microbatches()

    def _dp_load_balance(self, batch: dict[str, torch.Tensor]):
        if not self.do_down_sampling:
            batch_size = batch["input_ids"].shape[0]
            assert batch_size == self.total_batch_size_per_dp, (
                f"DP Load balance is only available when a single batch contains all data, e.g., in collocated mode. But got {batch_size=} and {self.total_batch_size_per_dp=}."
            )
        batch = RolloutDataBalance.from_rollout_batches(
            rollout_batches=batch,
            dp_world_size=parallel_state.get_data_parallel_world_size(),
            dp_rank=parallel_state.get_data_parallel_rank(),
            dp_group=parallel_state.get_data_parallel_group(),
            partitioning_tool=get_seqlen_balanced_partitions,
        )
        return batch

    def _gather_weights_among_dp(self):
        """Gather weights across DP when using distributed optimizer with overlap_param_gather.

        When overlap_param_gather is enabled, weights are scattered across DP and gathered in the next forward pass.
        We need to force a gather here to ensure all weights are correct before the next weight sync.
        """
        if not self.is_running:
            return
        if (
            self.role_cfg.optim.use_distributed_optimizer
            and self.role_cfg.optim.overlap_param_gather
        ):
            for model_chunk in self.model:
                assert isinstance(model_chunk, DDP)
                model_chunk.start_param_sync(force_sync=True)

    def run_training(
        self,
        input_channel: Channel,
        output_channel: Channel | None = None,
        do_offload: bool = True,
        compute_rollout_metrics: bool = True,
    ):
        """Run the training loop."""
        if self.is_pipeline:
            with self.worker_timer():
                return self.run_training_pipeline(input_channel)

        # Get all batches for this DP
        batches = []
        rollout_results = []
        recv_batch_size = 0
        while recv_batch_size < self.total_batch_size_per_dp:
            batch, rollout_result = self.get_batch(input_channel)
            batches.append(batch)
            rollout_results.append(rollout_result)
            recv_batch_size += rollout_result.num_sequence
        assert recv_batch_size == self.total_batch_size_per_dp, (
            f"Expected {self.total_batch_size_per_dp} sequences from channel, but got {recv_batch_size}"
        )
        batch = RolloutResult.merge_batches(batches)
        rollout_result = RolloutResult.merge_result_list(rollout_results)

        assert "recomputed_logprobs" in batch or "rollout_logprobs" in batch
        # Compute advantages and returns
        if "advantages" not in batch:
            batch = self.compute_advantages_and_returns(batch)
            if self.cfg.algorithm.normalize_advantages:
                mask = batch["attention_mask"][:, -self.response_len :]
                batch["advantages"] = masked_normalization(
                    batch["advantages"],
                    mask,
                    unbiased=True,
                    group=parallel_state.get_data_parallel_group(),
                )

            if output_channel is not None:
                rollout_result.returns = batch["returns"].cpu()
                rollout_result.advantages = batch["advantages"].cpu()

        # Rollout metrics
        rollout_metrics = None
        if compute_rollout_metrics:
            rollout_metrics = self._compute_rollout_metrics(batch)

        # Must be called after batch is retrieved, which is when rollout has stopped
        # Otherwise, loading model might cause OOM
        self._load_weight_and_optimizer()
        self._training_setup()

        # DP batch load balance
        if (
            self.role_cfg.get("enable_dp_load_balance", False)
            and parallel_state.get_data_parallel_world_size() > 1
        ):
            batch = self._dp_load_balance(batch)

        if not batch:
            return None, None

        # Advantage normalization
        if self.cfg.algorithm.normalize_advantages:
            mask = batch["response_mask"][:, -self.response_len :]
            batch["advantages"] = masked_normalization(
                batch["advantages"],
                mask,
                group=parallel_state.get_data_parallel_group(),
            )

        if self.use_profiler:
            self.profiler.init_fwd_bwd_schedule(self.cfg.algorithm.n_minibatches)

        global_batches = get_iterator_k_split(
            batch,
            num_splits=self.num_train_steps,
            shuffle=self.cfg.algorithm.get("shuffle_rollout", True),
            shuffle_seed=self.role_cfg.seed,
        )

        # Global batch iterations
        with self.worker_timer():
            training_metrics_list = []
            for global_batch in global_batches:
                if self.do_down_sampling:
                    global_batch_size_per_dp = global_batch["input_ids"].shape[0]
                    dp_size = parallel_state.get_data_parallel_world_size()
                    configure_batch_sizes(
                        rank=torch.distributed.get_rank(),
                        mbs=self.cfg.actor.micro_batch_size,
                        gbs=global_batch_size_per_dp * dp_size,
                        dp=dp_size,
                    )
                    num_microbatches = get_num_microbatches()
                    assert num_microbatches == global_batch_size_per_dp
                training_metrics = self.training_step(global_batch)
                training_metrics_list.append(training_metrics)

        # Gather weights if overlap_param_gather before the next weight sync
        self._gather_weights_among_dp()

        if output_channel is not None:
            self.put_result(rollout_result, output_channel)

        if do_offload:
            # this is training, so we offload both weights and optimizer states
            self._offload_weight_and_optimizer()

        return rollout_metrics, training_metrics_list

    def _check_pipeline_training_config(self):
        """Assert the config restrictions of the pipeline code paths."""
        assert not self.enable_dp_load_balance, (
            "DP load balance is not supported in pipeline mode."
        )
        assert not self.cfg.runner.enable_dynamic_batch_size, (
            "Dynamic batch size is not supported in pipeline mode."
        )

    def run_training_pipeline(self, input_channel: Channel):
        """Run the training loop for the actor."""
        self._check_pipeline_training_config()
        self.scheduler_pre_process()
        self._load_weight_and_optimizer()
        self._training_setup()
        # Built iterator for Megatron's pipeline schedule to run
        # NOTE: We cannot iterate over the iterator here, as Megatron's pipeline schedule is responsible for iterating over data
        # As a result, we need to separate the implementation for pipeline and non-pipeline mode for Megatron
        train_batch_iterator = BatchResizingIterator(
            cfg=self.cfg,
            get_batch_fn=partial(self.get_batch, input_channel),
            micro_batch_size=self.role_cfg.micro_batch_size,
            total_batch_size=self.total_batch_size_per_dp,
            num_global_batches=self.num_train_steps,
            forward_only=False,
        )

        # Compute advantages and returns
        train_batch_iterator.register_get_batch_handler(
            self.compute_advantages_and_returns
        )

        # Advantage normalization
        if self.cfg.algorithm.normalize_advantages:

            def normalize_advantages(batch: dict[str, torch.Tensor]):
                mask = batch["response_mask"][:, -self.response_len :]
                batch["advantages"] = masked_normalization(
                    batch["advantages"],
                    mask,
                    group=parallel_state.get_data_parallel_group(),
                )
                return batch

            train_batch_iterator.register_global_batch_handler(normalize_advantages)

        # DP batch load balance
        assert not self.role_cfg.get("enable_dp_load_balance", False), (
            "DP load balance is not supported in pipeline mode."
        )

        if self.use_profiler:
            self.profiler.init_fwd_bwd_schedule(self.cfg.algorithm.n_minibatches)

        # Global batch iterations
        training_metrics_list = []
        for _ in range(self.num_train_steps):
            if self.is_running:
                train_batch_iterator.reset_total_batch_size(
                    self.total_batch_size_per_dp
                )
                training_metrics = self.training_step(train_batch_iterator)
                train_batch_iterator.check_finished_global_batch()
                training_metrics_list.append(training_metrics)
            self.scheduler_scale_sync()

        # Gather weights if overlap_param_gather before the next weight sync
        self._gather_weights_among_dp()

        # Rollout metrics
        batch = train_batch_iterator.get_all_batches()
        rollout_metrics = self._compute_rollout_metrics(batch)

        return rollout_metrics, training_metrics_list

    # Elastic-Training
    def get_scheduler_response(self, send_request_first: bool):
        if self._rank == 0:
            if send_request_first:
                self.schedule_channel.put(None, key=self.scheduler_response_queue)

            response = self.schedule_channel.get(key=self.scheduler_request_queue)
        else:
            response = None
        return self.broadcast_obj(response)

    def scheduler_pre_process(self):
        """Wait for the scheduler to send the pre-process response."""
        if not self.use_pre_process_policy:
            return
        self.get_scheduler_response(False)

    def scheduler_scale_sync(self):
        """Get a resharding response from the scheduler and apply this resharding response if it's not None."""
        if not self.use_auto_scheduler:
            return
        resharding_response = self.get_scheduler_response(True)
        if resharding_response is not None:
            self.apply_parallel_strategy(resharding_response)
            self.calc_num_microbatches()

    def scheduler_offload_sync(self):
        """Send offloaded signal to the scheduler."""
        inference_world_size = self.component_placement.inference_world_size
        if inference_world_size == 0 or not self.use_auto_scheduler:
            return
        assert not self.is_weight_offloaded
        self.offload_model_weights_and_grad(offload_grad=True)
        self.broadcast(
            None,
            groups=[(self._group_name, list(range(inference_world_size)))],
        )
        self.is_weight_offloaded = True
        if self._rank == 0:
            self.schedule_channel.put(None, key=self.scheduler_response_queue)

    def get_rollout_metrics_group(self, batch):
        if not self.use_auto_scheduler:
            return parallel_state.get_data_parallel_group()

        if len(batch) == 0:
            trained_batch_size = 0
        else:
            trained_batch_size = get_batch_size(batch)

        max_data_parallel_group = parallel_state.get_data_parallel_group_elastic_max()
        max_data_parallel_ranks = torch.distributed.get_process_group_ranks(
            max_data_parallel_group
        )

        rollout_metrics_dp_ranks_states = torch.tensor(
            [
                (dp_rank == self._rank and trained_batch_size > 0)
                for dp_rank in max_data_parallel_ranks
            ]
        ).cuda()
        torch.distributed.all_reduce(
            rollout_metrics_dp_ranks_states,
            torch.distributed.ReduceOp.MAX,
            group=max_data_parallel_group,
        )

        rollout_metrics_dp_ranks_states = rollout_metrics_dp_ranks_states.tolist()
        rollout_metrics_valid_dp_ranks = [
            rank
            for rank, state in zip(
                max_data_parallel_ranks, rollout_metrics_dp_ranks_states
            )
            if state
        ]

        if trained_batch_size > 0:
            return parallel_state.create_group(rollout_metrics_valid_dp_ranks)
        return None

    def calc_num_microbatches(self):
        if not self.is_running:
            return
        configure_batch_sizes(
            rank=torch.distributed.get_rank(),
            mbs=self.role_cfg.micro_batch_size,
            gbs=self.role_cfg.global_batch_size,
            dp=parallel_state.get_data_parallel_world_size(),
        )
        self.total_batch_size_per_dp = (
            self.cfg.data.rollout_batch_size
            * self.cfg.algorithm.group_size
            // parallel_state.get_data_parallel_world_size()
        )
        if self._rank == 0:
            self.log_info(
                f"run_training_pipeline: mbs={self.role_cfg.micro_batch_size}, gbs={self.role_cfg.global_batch_size}, dp={parallel_state.get_data_parallel_world_size()}, self.total_batch_size_per_dp={self.total_batch_size_per_dp}"
            )

    def init_trainer_resharding(self, first_world_size: int = -1):
        """Init resharding func."""
        from megatron.core import __version__ as megatron_version
        from packaging import version

        assert version.parse(megatron_version).minor == 11, (
            "only megatron 0.11 is supported for online-resharding now"
        )

        args = get_args()
        args.rank = torch.distributed.get_rank()
        args.world_size = torch.distributed.get_world_size()

        default_model_parallel_size_with_cp = (
            args.tensor_model_parallel_size
            * args.pipeline_model_parallel_size
            * args.context_parallel_size
        )
        args.data_parallel_size = args.world_size // default_model_parallel_size_with_cp
        args.load = None
        self.default_parallel_strategy = {
            "tensor_model_parallel_size": args.tensor_model_parallel_size,
            "pipeline_model_parallel_size": args.pipeline_model_parallel_size,
            "context_parallel_size": args.context_parallel_size,
        }

        assert args.world_size == self.component_placement._cluster_num_gpus, (
            "In Auto-Scheduler mode, actor should be initialized on all GPUs."
        )
        assert self.component_placement.actor_world_size < args.world_size

        valid_dp_sizes = get_valid_dp_sizes(
            self.cfg,
            self.component_placement._cluster_num_gpus,
            default_model_parallel_size_with_cp,
        )
        assert len(valid_dp_sizes) > 0
        resharding_strategies = []

        for valid_dp_size in reversed(valid_dp_sizes):
            world_size = default_model_parallel_size_with_cp * valid_dp_size
            assert world_size <= self.component_placement._cluster_num_gpus

            resharding_strategies.append(
                {
                    "world_size": world_size,
                    "tensor_model_parallel_size": args.tensor_model_parallel_size,
                    "pipeline_model_parallel_size": args.pipeline_model_parallel_size,
                    "context_parallel_size": args.context_parallel_size,
                }
            )

        assert resharding_strategies[0]["world_size"] == args.world_size

        self.trainer_resharding_func: Callable = resharding_init(
            model=self.model,
            optimizer=self.optimizer,
            opt_param_scheduler=self.lr_scheduler,
            trainer_parallel_strategies=resharding_strategies,
            offload_frist_strategy=False,
            model_provider=self.model_provider_func,
            _logger=self._logger,
        )

        if first_world_size == -1:
            first_world_size = self.component_placement.actor_world_size

        self.is_running = True
        self.apply_parallel_strategy({"world_size": first_world_size})

    def apply_parallel_strategy(self, parallel_strategy):
        """Apply specified training parallel strategy"""

        args = get_args()
        args.load = None

        parallel_keys = [
            "world_size",
            "tensor_model_parallel_size",
            "pipeline_model_parallel_size",
            "context_parallel_size",
        ]
        assert parallel_strategy.get("world_size") is not None, (
            "Error : can't find world_size in parallel_strategy"
        )
        if parallel_strategy.get("context_parallel_size") is not None:
            assert (
                parallel_strategy["context_parallel_size"]
                == self.default_parallel_strategy["context_parallel_size"]
            ), "change context_parallel_size is not supported"

        new_parallel_strategy = {}
        for parallel_key in parallel_keys:
            if parallel_strategy.get(parallel_key) is not None:
                new_parallel_strategy[parallel_key] = parallel_strategy[parallel_key]
            else:
                new_parallel_strategy[parallel_key] = self.default_parallel_strategy[
                    parallel_key
                ]

        if self._rank == 0:
            self.log_info(
                f"[ElasticMegatron-Info] start resharing with new_parallel_strategy = {new_parallel_strategy}"
            )
        self.wait_checkpoint()
        training_states, _ = self.trainer_resharding_func(
            new_parallel_strategy=new_parallel_strategy
        )

        if training_states is not None:
            self.model = training_states.model
            self.optimizer = training_states.optimizer
            self.lr_scheduler = training_states.opt_param_scheduler
            self.is_running = True
        else:
            self.is_running = False
        self._cpu_staging.invalidate()

    def broadcast_obj(self, obj):
        parallel_state.global_barrier_by_gloo()
        device = torch.cuda.current_device()

        if self._rank == 0:
            torch.distributed.broadcast_object_list(
                [obj], src=0, device=device, group=torch.distributed.GroupMember.WORLD
            )
        else:
            obj_list = [None]
            torch.distributed.broadcast_object_list(
                obj_list,
                src=0,
                device=device,
                group=torch.distributed.GroupMember.WORLD,
            )
            obj = obj_list[0]
        return obj

    # Inference
    def _setup_inference_weight_dst_ranks(self):
        inference_world_size = get_group_world_size(
            self._worker_manager, self.inference_cfg.group_name
        )
        self._weight_dst_rank_in_inference = list(
            range(self._rank, inference_world_size, self._world_size)
        )
        self._inference_weight_layouts = None

    @torch.no_grad()
    def sync_model_to_inference(self):
        if not self.is_running:
            return

        # ensure weights are on GPU before sync model to inference
        with self.device_lock:
            self.onload_model_weights_and_grad(load_grad=False)

        if self._inference_weight_layouts is None:
            self._inference_weight_layouts = {
                rank: self.recv(self.inference_cfg.group_name, rank)
                for rank in self._weight_dst_rank_in_inference
            }
            self._inference_local_layout = (
                MegatronCoreWeightReshard.get_model_weight_layout(
                    self.model, self.reshard_model_config
                )
            )
            local_layout = self._inference_local_layout
            local_keys = {key for chunk in local_layout["chunks"] for key in chunk}
            local_sync = all(
                all(
                    layout[key] == local_layout[key]
                    for key in ("tp_rank", "tp_size", "expert_tp")
                )
                and all(set(chunk) <= local_keys for chunk in layout["chunks"])
                for layout in self._inference_weight_layouts.values()
            )
            device = (
                "cpu"
                if torch.distributed.get_backend() == "gloo"
                else self.torch_platform.current_device()
            )
            local_sync = torch.tensor(int(local_sync), device=device)
            torch.distributed.all_reduce(local_sync, op=torch.distributed.ReduceOp.MIN)
            self._inference_local_sync = bool(local_sync.item())

        resharder = self.inference_weights_reshard
        if self._inference_local_sync:
            local_state = {}
            for model, names in zip(
                unwrap_model(self.model),
                self._inference_local_layout["chunks"],
                strict=True,
            ):
                state = model.state_dict()
                local_state.update(
                    {key: (state[name], None) for key, name in names.items()}
                )
            for rank, layout in self._inference_weight_layouts.items():
                self.send(1, self.inference_cfg.group_name, rank)
                self.send(
                    resharder.narrow_to_model(local_state, layout),
                    self.inference_cfg.group_name,
                    rank,
                )
            return

        buckets = resharder.divide_model_to_bucket(self.model)
        for rank in self._weight_dst_rank_in_inference:
            self.send(len(buckets), self.inference_cfg.group_name, rank)
        for bucket in buckets:
            # Ranks without a destination still participate in model collectives.
            full_state = resharder.gather_full_model(bucket)
            for rank, layout in self._inference_weight_layouts.items():
                state = resharder.narrow_to_model(full_state, layout)
                self.send(state, self.inference_cfg.group_name, rank)

        self.log_debug(
            f"{self.__class__.__name__}: sync_model_to_inference resharding done."
        )

    @torch.no_grad()
    def inference_step(self, batch):
        # set the megatron worker in inference step
        set_sync_funcs(self, forward_only=True)
        set_eval(self)
        return self.run_forward_backward(batch, forward_only=True)

    def process_inference_output(self, rollout_result, infer_out):
        raise NotImplementedError(
            f"process_inference_output is not implemented for {self.role}"
        )

    def run_inference(
        self,
        input_channel: Channel,
        output_channel: Channel,
        compute_ref_logprobs: bool = False,
        do_offload=True,
    ):
        """
        For actor model, compute prev/ref logprobs using the actor model's forward.
        For critic model, compute values

        Args:
            input_channel: The input channel to read from.
            output_channel: The output channel to send results to.
            compute_ref_logprobs: Whether to compute reference logprobs.
            do_offload: Whether offload weights after inference done
        """
        if self.is_pipeline:
            self._check_pipeline_training_config()
        inference_split = self.role_cfg.get("inference_split", None)
        if inference_split is None:
            if not self.is_pipeline:
                inference_split = 1
            else:
                inference_split = (
                    self.total_batch_size_per_dp
                    // self.logprob_forward_micro_batch_size
                )
        assert self.total_batch_size_per_dp % inference_split == 0, (
            f"MegatronWorker: total_batch_size_per_dp[{self.total_batch_size_per_dp}] should be divisible by inference_split[{inference_split}]"
        )

        min_num_samples = 1
        max_num_samples = self.total_batch_size_per_dp // inference_split
        if not self.is_pipeline:
            min_num_samples = max_num_samples
            coll_rollout_results = []
        total_num_samples = 0
        total_result_len = 0

        cliped_results, unfinished_result = [], None
        while total_num_samples < self.total_batch_size_per_dp:
            batch, rollout_result, result_len, cliped_results, unfinished_result = (
                self.get_dynamic_batch_as_much(
                    input_channel,
                    min(
                        min_num_samples,
                        self.total_batch_size_per_dp - total_num_samples,
                    ),
                    min(
                        max_num_samples,
                        self.total_batch_size_per_dp - total_num_samples,
                    ),
                    cliped_results,
                    unfinished_result,
                )
            )
            total_result_len += result_len
            total_num_samples += rollout_result.num_sequence
            self.log_debug(
                f"[dynamic inference rank-{self._rank}] inference result_len={result_len}, total_num_samples={total_num_samples}/{self.total_batch_size_per_dp}"
            )
            self._load_weight_and_optimizer()

            with self.worker_timer():
                # prev logprobs for actor, values for critic
                infer_out = self.inference_step(batch).cpu()

                # For actor, infer_out is logprobs.
                # For critic, infer_out is values
                # The specific logic is implemented in subclasses.
                self.process_inference_output(rollout_result, infer_out)

                # Ref logprobs
                if compute_ref_logprobs:
                    assert self.ref_policy_state_dict is not None
                    with cpu_weight_swap(
                        self.model[0],
                        self.ref_policy_state_dict,
                        self.offload_model_buffer,
                    ):
                        ref_logprobs = self.inference_step(batch).cpu()
                        rollout_result.ref_logprobs = ref_logprobs
            if self.is_pipeline:
                # for pipeline mode, send after inference to reduce latency.
                # should do split to ensure actor won't get too much batches.
                split_results = RolloutResult.split_results(rollout_result, result_len)
                for split_result in split_results:
                    self.put_result(split_result, output_channel)
            else:
                coll_rollout_results.append(rollout_result)

        if not self.is_pipeline:
            # for coll mode, merge results to reduce send time.
            rollout_result = RolloutResult.merge_result_list(coll_rollout_results)
            split_results = RolloutResult.split_results(
                rollout_result,
                min(total_result_len, self.cfg.algorithm.n_minibatches),
            )
            for split_result in split_results:
                self.put_result(split_result, output_channel)
        assert total_num_samples == self.total_batch_size_per_dp, (
            f"Expected {self.total_batch_size_per_dp} sequences from channel, but got {total_result_len}"
        )
        self.scheduler_offload_sync()
        if do_offload:
            self._offload_weight_and_optimizer()

    # Advantages and returns
    def compute_advantages_and_returns(self, batch: dict[str, torch.Tensor]):
        """Compute the advantages and returns.

        Args:
            batch (Dict[str, torch.Tensor]): The rollout batch.
        """
        with self.worker_timer():
            if batch["rewards"].numel() == 0:
                batch["advantages"] = torch.zeros(
                    (0, self.response_len),
                    dtype=torch.float32,
                    device=batch["rewards"].device,
                )
                batch["returns"] = torch.zeros(
                    (0, self.response_len),
                    dtype=torch.float32,
                    device=batch["rewards"].device,
                )
                return batch
            prev_values = batch["values"].cuda() if "values" in batch else None
            # Prefer recomputed_logprobs, fallback to rollout_logprobs
            logprob = batch.get("recomputed_logprobs")
            if logprob is None:
                logprob = batch.get("rollout_logprobs")
            logprobs = logprob.cuda()
            ref_logprobs = (
                batch["ref_logprobs"].cuda() if "ref_logprobs" in batch else None
            )

            if batch.get("advantages", None) is None:
                assert batch.get("returns", None) is None
                mask = batch["response_mask"][:, -self.response_len :]
                advantages, returns = calculate_adv_and_returns(
                    task_type=self.cfg.runner.task_type,
                    adv_type=self.cfg.algorithm.adv_type,
                    rewards=batch["rewards"].cuda(),
                    loss_mask=mask.cuda(),
                    values=prev_values,
                    group_size=self.down_sampling_config.down_sample_to_n
                    if self.do_down_sampling
                    else self.cfg.algorithm.group_size,
                    kl_beta=self.cfg.algorithm.get("reinpp_kl_beta", 0.0),
                    kl_penalty_type=self.kl_penalty_type,
                    logprob=logprobs,
                    ref_logprob=ref_logprobs,
                    use_reinpp_baseline=self.cfg.algorithm.get(
                        "use_reinpp_baseline", False
                    ),
                    gamma=self.cfg.algorithm.get("gamma", 1),
                    gae_lambda=self.cfg.algorithm.get("gae_lambda", 1),
                    # Normalization of advantages is done in run_training,
                    # so we set this argument to False here
                    normalize_advantages=False,
                    algorithm_cfg=self.cfg.algorithm,
                )
                batch["advantages"] = advantages
                if returns is not None:
                    # grpo returns None; merge_batches() has no branch for
                    # None-typed values and would raise ValueError.
                    batch["returns"] = returns

        return batch

    def del_reshard_state_dict(self):
        if hasattr(self, "reshard_state_dict"):
            del self.reshard_state_dict
            clear_memory()

    def _compute_rollout_metrics(self, batch):
        rollout_metrics_compute_data_group = self.get_rollout_metrics_group(batch)
        if rollout_metrics_compute_data_group is None:
            return None
        rollout_metrics, total_prompt_lengths, total_decode_lengths = (
            compute_rollout_metrics(
                batch,
                self.cfg.data.max_prompt_length,
                self.response_len,
                rollout_metrics_compute_data_group,
            )
        )

        rollout_metrics = cpu_dict(rollout_metrics)

        if self.role_cfg.get("calculate_flops", False):
            rollout_tflops = self.flops_calculator.flops_generate(
                total_prompt_lengths, total_decode_lengths
            )
            rollout_tflops = rollout_tflops.float().sum().item() / 1e12
            inference_tflops = self.flops_calculator.flops_inference(
                total_prompt_lengths + total_decode_lengths
            )
            inference_tflops = inference_tflops.float().sum().item() / 1e12

            rollout_metrics.update(
                {
                    "rollout_tflops": rollout_tflops,
                    "inference_tflops": inference_tflops,
                    "training_tflops": inference_tflops * 3,  # factor
                }
            )
        return rollout_metrics


class DynamicMegatronBatchMixin:
    """Shared real-length group transport and microbatch scheduling."""

    def _validate_mbridge_provider(self, provider) -> None:
        super()._validate_mbridge_provider(provider)
        if (
            hasattr(provider, "vision_config")
            and self._cfg.optim.get("overlap_grad_reduce", False)
            and (
                not provider.freeze_vision_model
                or not provider.freeze_vision_projection
            )
        ):
            raise ValueError(
                "Megatron-Bridge VLM training with unfrozen vision modules does not "
                "support optim.overlap_grad_reduce=True because text-only "
                "microbatches skip the vision tower and stall DDP grad-bucket "
                "synchronization. Set optim.overlap_grad_reduce=False or "
                "freeze both vision model and vision projection."
            )

    def _get_response_loss_mask(
        self, batch: DynamicActorBatch
    ) -> Sequence[torch.Tensor]:
        """Return the full ragged response-token mask for multi-agent minibatches."""
        return batch["response_mask"]

    def _receive_rollout_result(
        self, channel: Channel
    ) -> RolloutResult | DynamicRolloutResult:
        """Fetch one rollout result from ``channel``.

        A subclass may override this to transform the result on the
        fetching rank before get_step_batch balances and broadcasts it.
        """
        return channel.get()

    def get_step_batch(
        self, channel: Channel
    ) -> tuple[DynamicActorBatch, list[DynamicRolloutResult]]:
        """Receive this data-parallel rank's groups for one step, balance them
        once, and broadcast them to model-parallel peers.

        Unlike get_batch, which receives one rollout result, this receives
        all of the step's groups and returns them as a list.
        """
        count = (
            self.cfg.data.rollout_batch_size
            // parallel_state.get_data_parallel_world_size()
        )
        results = None
        if channel.is_local or self.is_data_io_rank:
            results = receive_step_groups(
                channel,
                count,
                receive_fn=lambda: self._receive_rollout_result(channel),
                dp_group=(
                    None
                    if channel.is_local
                    else parallel_state.get_data_parallel_group()
                ),
                dp_rank=(
                    None
                    if channel.is_local
                    else parallel_state.get_data_parallel_rank()
                ),
                dp_balance_mode=("group" if self.enable_dp_load_balance else "none"),
                timer_ctx=self.worker_timer,
            )
        if not channel.is_local:
            with self.worker_timer("ragged_model_broadcast"):
                results = self.broadcast(
                    results,
                    groups=[
                        (self._group_name, parallel_state._MODEL_PARALLEL_GLOBAL_RANKS)
                    ],
                )
                results = self.broadcast(
                    results,
                    groups=[
                        (
                            self._group_name,
                            parallel_state._CONTEXT_PARALLEL_GLOBAL_RANKS,
                        )
                    ],
                )
        batch = DynamicRolloutResult.merge_batches(
            [result.to_actor_batch() for result in results],
            self.cfg.algorithm.group_size,
        )
        return batch, results

    def _pad_ragged_rows(self, batch: DynamicActorBatch) -> DynamicActorBatch:
        """Align every column with the minibatch and microbatch schedule."""
        return pad_actor_batch_rows(
            batch,
            self.num_train_steps * self.role_cfg.micro_batch_size,
            parallel_state.get_data_parallel_group(),
            self.torch_platform.current_device(),
            min_row_len=self._dummy_row_len(),
        )

    def _get_num_microbatches(
        self, batch: DynamicActorBatch, forward_only: bool
    ) -> int:
        """Include partial inference microbatches; retain the training schedule."""
        if not forward_only:
            return super()._get_num_microbatches(batch, forward_only)
        micro_batch_size = self.logprob_forward_micro_batch_size
        return max(
            1, (len(batch["input_ids"]) + micro_batch_size - 1) // micro_batch_size
        )

    def run_forward_backward(self, batch: DynamicActorBatch, forward_only=True):
        """Run the forward and backward pass on the model.

        Args:
            batch (dict): Real-length token rows and per-sequence metadata.
            forward_only (bool): If True, only run the forward pass without backpropagation.
        """
        clear_memory()
        row_count = len(batch["input_ids"])
        if forward_only:
            vpp_size = parallel_state.get_virtual_pipeline_model_parallel_world_size()
            divisor = (
                self.transformer_config.microbatch_group_size_per_vp_stage
                if vpp_size is not None and vpp_size > 1
                else 1
            )
            batch = pad_actor_batch_rows(
                batch,
                divisor,
                parallel_state.get_data_parallel_group(),
                self.torch_platform.current_device(),
                min_row_len=self._dummy_row_len(),
            )
        cp_size = parallel_state.get_context_parallel_world_size()
        alignment = parallel_state.get_tensor_model_parallel_world_size() * (
            2 * cp_size if cp_size > 1 else 1
        )
        split_num = (
            1
            if self.enable_dynamic_batch_size
            else self._get_num_microbatches(batch, forward_only)
        )
        batch_iter, total_seqlen, num_microbatches, self.dbs_indices = (
            split_ragged_microbatches(
                batch,
                enable_dynamic_batch_size=self.enable_dynamic_batch_size,
                max_tokens_per_mbs=self._max_tokens_per_mbs(forward_only),
                split_num=split_num,
                cp_world_size=cp_size,
                vpp_world_size=parallel_state.get_virtual_pipeline_model_parallel_world_size(),
                microbatch_group_size_per_vp_stage=self.transformer_config.microbatch_group_size_per_vp_stage,
                alignment=alignment,
            )
        )

        fwd_bwd_function = get_forward_backward_func()
        self.num_microbatches = num_microbatches
        self.return_loss = not forward_only
        loss_ctx = self._build_microbatch_loss_context(
            batch, num_microbatches, forward_only
        )

        self.log_debug(f"{total_seqlen=}, {num_microbatches=}")

        if self.use_profiler:
            self.profiler.start(forward_only=forward_only)
            forward_backward_record = (
                self.forward_only_record
                if forward_only
                else self.megatron_forward_backward_record
            )
            forward_backward_record.start()
        forward_outputs = fwd_bwd_function(
            forward_step_func=self.get_forward_step_func(loss_ctx),
            data_iterator=self.make_data_iterator_list(batch_iter),
            model=self.model,
            num_microbatches=num_microbatches,
            forward_only=forward_only,
            seq_length=total_seqlen,
            micro_batch_size=1,
            collect_non_loss_data=forward_only,
        )
        if self.use_profiler:
            forward_backward_record.stop()
            self.profiler.stop(forward_only=forward_only)

        outputs = self._process_fwd_bwd_outputs(forward_outputs, forward_only)

        return outputs[:row_count] if forward_only else outputs

    def _process_fwd_bwd_outputs(self, forward_outputs, forward_only):
        if not forward_only:
            return super()._process_fwd_bwd_outputs(forward_outputs, forward_only)
        rows = [row for microbatch in forward_outputs for row in microbatch]
        if self.enable_dynamic_batch_size and rows:
            rows = restore_ragged_order(rows, self.dbs_indices)
        if parallel_state.get_pipeline_model_parallel_world_size() == 1:
            return rows
        lengths = broadcast_tensor_within_pp(
            torch.tensor([len(row) for row in rows], dtype=torch.int64)
            if rows
            else None
        )
        values = broadcast_tensor_within_pp(torch.cat(rows) if rows else None)
        return list(values.cpu().split(lengths.cpu().tolist()))
