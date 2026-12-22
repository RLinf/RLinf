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
from contextlib import contextmanager, nullcontext
from functools import cached_property, partial
from typing import Callable, ContextManager, Iterator, Optional

import torch
import torch.distributed
from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.num_microbatches_calculator import get_num_microbatches
from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
from megatron.core.transformer import TransformerConfig
from megatron.training.global_vars import get_args
from megatron.training.training import unwrap_model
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
from rlinf.scheduler.dynamic_scheduler.utils import (
    get_scheduler_channel,
    get_scheduler_request_queue,
    get_scheduler_response_queue,
    get_valid_dp_sizes,
)
from rlinf.scheduler.worker.routing import get_group_world_size
from rlinf.utils.data_iter_utils import (
    DEFAULT_FLOP_HIDDEN_COEFF,
    get_iterator_k_split,
    get_last_rank,
    get_reverse_idx,
    get_seqlen_balanced_partitions,
    split_dynamic_batch_size,
)
from rlinf.utils.distributed import (
    RolloutDataBalance,
    _ShmBroadcastEnvelope,
    all_reduce_int,
    balance_rollout_groups,
    broadcast_tensor_within_pp,
    close_and_unlink_shm,
    compute_rollout_metrics,
    masked_normalization,
    open_shm_untracked,
    pack_cpu_tensors_to_shm,
    unpack_cpu_tensors_from_shm,
)
from rlinf.utils.metric_utils import (
    ACTOR_TOKEN_WEIGHT_KEY_MAP,
    CRITIC_EXPLAINED_VARIANCE_KEY,
    CRITIC_EXPLAINED_VARIANCE_STAT_KEYS,
    compute_critic_explained_variance_from_stats,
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
    clear_memory,
    configure_batch_sizes,
    cpu_dict,
    cpu_weight_swap,
    masked_mean,
    seq_mean_token_mean,
    seq_mean_token_sum,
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
        if self.cfg.algorithm.loss_agg_func == "token-mean":
            self.loss_agg_func = masked_mean
        elif self.cfg.algorithm.loss_agg_func == "seq-mean-token-sum":
            self.loss_agg_func = seq_mean_token_sum
        elif self.cfg.algorithm.loss_agg_func == "seq-mean-token-mean":
            self.loss_agg_func = seq_mean_token_mean
        else:
            raise NotImplementedError(
                f"algorithm.loss_agg_func={self.cfg.algorithm.loss_agg_func} is not supported!"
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
        self.is_pipeline = placement.is_pipeline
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
        dp_size = parallel_state.get_data_parallel_world_size()
        dynamic_balanced = self.enable_dp_load_balance and bool(
            self.cfg.get("agentloop", {}).get("is_dynamic_rollout_batch", False)
        )
        if not dynamic_balanced:
            assert (
                self.cfg.data.rollout_batch_size * self.cfg.algorithm.group_size
            ) % dp_size == 0, (
                f"rollout_batch_size * group_size must be divisible by {role} data parallel size."
            )
        self.total_batch_size_per_dp = (
            self.cfg.data.rollout_batch_size * self.cfg.algorithm.group_size // dp_size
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
        if not self.is_running:
            return
        with self.device_lock:
            if self.offload_weight:
                self.offload_model_weights_and_grad(offload_grad=self.offload_grad)
            if self.offload_optimizer:
                self.offload_megatron_optimizer()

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

        # offload weights and optimizers after initialization if offload is enabled
        # this is necessary if actor and critic are colocated
        self._offload_weight_and_optimizer()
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

    def _mp_cp_global_ranks(self) -> tuple[list[int], list[int]]:
        return (
            list(getattr(parallel_state, "_MODEL_PARALLEL_GLOBAL_RANKS", None) or ()),
            list(getattr(parallel_state, "_CONTEXT_PARALLEL_GLOBAL_RANKS", None) or ()),
        )

    def _bcast_mp_cp(self, payload, mp_ranks: list[int], cp_ranks: list[int]):
        for ranks in (mp_ranks, cp_ranks):
            if len(ranks) > 1:
                payload = self.broadcast(payload, groups=[(self._group_name, ranks)])
        return payload

    def _ack_mp_cp(
        self, local_ok: bool, mp_ranks: list[int], cp_ranks: list[int]
    ) -> bool:
        """Pure-CPU 2-hop reverse sync/AND-reduce from MP/CP peers to data-I/O rank."""
        ok = bool(local_ok)
        my_rank = getattr(self, "_rank", None)
        for ranks in (cp_ranks, mp_ranks):
            for src_r in ranks[1:]:
                peer_ok = self.broadcast(
                    ok if my_rank == src_r else None,
                    groups=[(self._group_name, ranks)],
                    src=(self._group_name, src_r),
                )
                ok = ok and bool(peer_ok)
        return ok

    def _can_use_shm_broadcast(self, mp_ranks: list[int], cp_ranks: list[int]) -> bool:
        """Probe once whether all MP/CP peers share POSIX /dev/shm visibility."""
        cached = getattr(self, "_shm_broadcast_capable", None)
        if cached is not None:
            return cached
        import os
        from multiprocessing.shared_memory import SharedMemory

        probe, probe_info = None, None
        if self.is_data_io_rank:
            try:
                probe = SharedMemory(create=True, size=1)
                probe_info = (probe.name, os.getpid())
            except OSError:
                pass
        try:
            probe_info = self._bcast_mp_cp(probe_info, mp_ranks, cp_ranks)
            if probe_info is None:
                local_ok = False
            elif self.is_data_io_rank:
                local_ok = True
            else:
                try:
                    open_shm_untracked(probe_info[0], sender_pid=probe_info[1]).close()
                    local_ok = True
                except OSError:
                    local_ok = False
            all_ok = self._ack_mp_cp(local_ok, mp_ranks, cp_ranks)
        finally:
            close_and_unlink_shm(probe)
        capable = bool(
            self._bcast_mp_cp(
                all_ok if self.is_data_io_rank else None, mp_ranks, cp_ranks
            )
        )
        self._shm_broadcast_capable = capable
        return capable

    def _broadcast_from_data_io(self, payload):
        """Broadcast from DP data-I/O rank to MP/CP peers, via /dev/shm when co-located."""
        mp_ranks, cp_ranks = self._mp_cp_global_ranks()
        if len(mp_ranks) <= 1 and len(cp_ranks) <= 1:
            return payload
        if not self._can_use_shm_broadcast(mp_ranks, cp_ranks):
            return self._bcast_mp_cp(payload, mp_ranks, cp_ranks)

        shm, wire = (
            pack_cpu_tensors_to_shm(payload) if self.is_data_io_rank else (None, None)
        )
        try:
            wire = self._bcast_mp_cp(wire, mp_ranks, cp_ranks)
            if isinstance(wire, _ShmBroadcastEnvelope):
                result = (
                    payload
                    if self.is_data_io_rank
                    else unpack_cpu_tensors_from_shm(wire)
                )
                self._ack_mp_cp(True, mp_ranks, cp_ranks)
                return result
            return payload if self.is_data_io_rank else wire
        finally:
            close_and_unlink_shm(shm)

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

    def data_iterator_context(
        self, iterator: Iterator[dict]
    ) -> ContextManager[Iterator[dict]]:
        """Scope optional iterator resources to one forward/backward schedule."""
        return nullcontext(self.make_data_iterator_list(iterator))

    def run_forward_backward(self, batch: dict[str, torch.Tensor], forward_only=True):
        """Run the forward and backward pass on the model.

        Args:
            batch (Dict[str, torch.Tensor]): The input batch for the forward pass.
            forward_only (bool): If True, only run the forward pass without backpropagation.
        """
        clear_memory()
        if self.enable_dynamic_batch_size:
            # Enable dynamic batch sizing
            flop_coeff = (
                self._flop_hidden_coeff()
                if hasattr(self, "_flop_hidden_coeff")
                else DEFAULT_FLOP_HIDDEN_COEFF
            )
            mbs_token_limit = (
                int(self.logprob_max_tokens_per_mbs)
                if forward_only and getattr(self, "logprob_max_tokens_per_mbs", None)
                else self.max_tokens_per_mbs
            )
            batch_iter, total_seqlen, num_microbatches, self.dbs_indices = (
                split_dynamic_batch_size(
                    batch=batch,
                    cp_world_size=parallel_state.get_context_parallel_world_size(),
                    vpp_world_size=parallel_state.get_virtual_pipeline_model_parallel_world_size(),
                    max_tokens_per_mbs=mbs_token_limit,
                    microbatch_group_size_per_vp_stage=self.transformer_config.microbatch_group_size_per_vp_stage,
                    balance_by_flops=True,
                    flop_hidden_coeff=flop_coeff,
                )
            )
        else:
            total_seqlen = get_seq_length(batch)
            num_microbatches = self._get_num_microbatches(batch, forward_only)
            batch_iter = get_iterator_k_split(batch, num_splits=num_microbatches)

        fwd_bwd_function = get_forward_backward_func()
        self.num_microbatches = num_microbatches
        self.return_loss = not forward_only

        self.log_debug(f"{total_seqlen=}, {num_microbatches=}")

        if self.use_profiler:
            self.profiler.start(forward_only=forward_only)
            forward_backward_record = (
                self.forward_only_record
                if forward_only
                else self.megatron_forward_backward_record
            )
            forward_backward_record.start()
        with self.data_iterator_context(batch_iter) as data_iterator:
            forward_outputs = fwd_bwd_function(
                forward_step_func=self.get_forward_step_func(),
                data_iterator=data_iterator,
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
            forward_step_func=self.get_forward_step_func(),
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
                for key in keys:
                    if key.startswith("__weight__/"):
                        continue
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
                    weight_key = ACTOR_TOKEN_WEIGHT_KEY_MAP.get(key)
                    if weight_key is not None and weight_key in keys:
                        vals = torch.stack(
                            [
                                loss_reduced[key].reshape(())
                                for loss_reduced in forward_outputs
                            ]
                        )
                        weights = torch.stack(
                            [
                                loss_reduced[weight_key].reshape(())
                                for loss_reduced in forward_outputs
                            ]
                        )
                        total_weight = weights.sum()
                        weighted_mean = torch.where(
                            total_weight > 0,
                            (vals * weights).sum() / total_weight.clamp_min(1.0),
                            torch.zeros_like(total_weight),
                        )
                        outputs[key] = weighted_mean.cpu().item()
                        continue
                    metric_mean = torch.stack(
                        [loss_reduced[key] for loss_reduced in forward_outputs]
                    ).mean()
                    outputs[key] = metric_mean.cpu().item()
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
        import time as _time

        set_sync_funcs(self, forward_only=False)
        for model_chunk in self.model:
            model_chunk.zero_grad_buffer()
        self.optimizer.zero_grad()

        _t0 = _time.perf_counter()
        if isinstance(batch, BatchResizingIterator):
            train_metrics = self.run_forward_backward_iterator(batch)
        else:
            train_metrics = self.run_forward_backward(batch, forward_only=False)
        _t1 = _time.perf_counter()
        increment = (
            self.total_batch_size_per_dp
            * parallel_state.get_data_parallel_world_size()
            // self.cfg.algorithm.n_minibatches
        )
        success, grad_norm, num_zeros_in_grad, lr = self.optimizer_step(increment)
        _t2 = _time.perf_counter()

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
        train_metrics[f"{self.role}/phase/fwd_bwd_s"] = _t1 - _t0
        train_metrics[f"{self.role}/phase/optim_step_s"] = _t2 - _t1

        return train_metrics

    def _training_setup(self):
        set_train(self)
        self.calc_num_microbatches()

    def _setup_valid_token_scale(self, batch: Optional[dict[str, torch.Tensor]] = None):
        if batch is None:
            self.global_valid_token = (
                self.average_response_len
                * get_num_microbatches()
                * self.role_cfg.micro_batch_size
            )
        else:
            loss_mask = batch["response_mask"][:, -self.response_len :]
            global_valid_token = loss_mask.to(dtype=torch.float32).sum().cuda()
            torch.distributed.all_reduce(
                global_valid_token, group=parallel_state.get_data_parallel_group()
            )
            self.global_valid_token = global_valid_token
            return batch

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

        # Valid token scale
        if self.cfg.algorithm.use_valid_token_scale:
            self._setup_valid_token_scale(batch)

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

        # Valid token scale
        if self.cfg.algorithm.use_valid_token_scale:
            self._setup_valid_token_scale()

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
        dp_size = parallel_state.get_data_parallel_world_size()
        gbs = self.role_cfg.global_batch_size
        denom = self.role_cfg.micro_batch_size * dp_size
        if self.enable_dp_load_balance and gbs % denom != 0:
            gbs = ((gbs + denom - 1) // denom) * denom
        configure_batch_sizes(
            rank=torch.distributed.get_rank(),
            mbs=self.role_cfg.micro_batch_size,
            gbs=gbs,
            dp=dp_size,
        )
        self.total_batch_size_per_dp = (
            self.cfg.data.rollout_batch_size * self.cfg.algorithm.group_size // dp_size
        )
        if self._rank == 0:
            self.log_info(
                f"run_training_pipeline: mbs={self.role_cfg.micro_batch_size}, gbs={gbs}, dp={dp_size}, self.total_batch_size_per_dp={self.total_batch_size_per_dp}"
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
            self._manager_proxy, self.inference_cfg.group_name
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
                    0, dtype=torch.float32, device=batch["rewards"].device
                )
                batch["returns"] = torch.zeros(
                    0, dtype=torch.float32, device=batch["rewards"].device
                )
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
        # Streaming buckets also leave allocator and CUDA IPC cache to release.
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

    @cached_property
    def multimodal_preparer(self):
        from rlinf.utils.multimodal import MultimodalBatchPreparer

        settings = self.role_cfg.get("multimodal") or {}
        return MultimodalBatchPreparer(
            self.cfg.rollout.model.model_path,
            prefetch_batches=settings.get("prefetch_batches", 0),
            prefetch_bytes=settings.get("prefetch_bytes", 0),
        )

    @contextmanager
    def data_iterator_context(self, iterator):
        settings = self.role_cfg.get("multimodal") or {}
        if not settings.get("prefetch_batches", 0):
            with super().data_iterator_context(iterator) as data:
                yield data
            return
        with self.multimodal_preparer.iterator_context(iterator) as prepared:
            yield self.make_data_iterator_list(prepared)

    def ragged_model_inputs(self, batch, model, input_ids, position_ids, packed_params):
        if "multi_modal_inputs" in batch:
            from rlinf.config import rollout_aligns_multimodal_inputs
            from rlinf.utils.multimodal import has_aligned_mm_token_type_ids

            if has_aligned_mm_token_type_ids(
                batch.get("multi_modal_inputs")
            ) or rollout_aligns_multimodal_inputs(getattr(self, "cfg", None)):
                from rlinf.hybrid_engines.megatron.multimodal_inputs import (
                    ragged_multimodal_inputs,
                    sanitize_literal_visual_tokens_context,
                )

                rows = (
                    [row.to(input_ids.device) for row in batch["input_ids"]]
                    if not torch.is_tensor(batch["input_ids"])
                    else [batch["input_ids"].to(input_ids.device)]
                )
                return sanitize_literal_visual_tokens_context(
                    model,
                    ragged_multimodal_inputs(batch, model, rows, aligned_mode=True),
                )
            from rlinf.hybrid_engines.megatron.qwen_vl_inputs import (
                ragged_qwen_vl_inputs,
            )

            return ragged_qwen_vl_inputs(
                batch, self.multimodal_preparer, model, packed_params, input_ids.device
            )
        return nullcontext(
            {
                "input_ids": input_ids,
                "position_ids": position_ids,
                "attention_mask": None,
                "packed_seq_params": packed_params,
            }
        )

    def _receive_rollout_result(
        self, channel: Channel
    ) -> RolloutResult | DynamicRolloutResult:
        """Fetch one rollout result from ``channel``.

        A subclass may override this to transform the result on the
        fetching rank before get_step_batch balances and broadcasts it.
        """
        return channel.get()

    def _receive_rollout_results(
        self, channel: Channel, count: int
    ) -> list[RolloutResult | DynamicRolloutResult]:
        """Fetch ``count`` rollout results from ``channel``."""
        return [self._receive_rollout_result(channel) for _ in range(count)]

    def get_step_batch(
        self, channel: Channel
    ) -> tuple[DynamicActorBatch, list[DynamicRolloutResult]]:
        """Receive this data-parallel rank's groups for one step, balance them
        once, and broadcast them to model-parallel peers.

        Unlike get_batch, which receives one rollout result, this receives
        all of the step's groups and returns them as a list.
        """
        groups = self.cfg.data.rollout_batch_size
        dp_size = parallel_state.get_data_parallel_world_size()
        dp_rank = parallel_state.get_data_parallel_rank()
        count, remainder = divmod(groups, dp_size)
        if not count or (remainder and not self.enable_dp_load_balance):
            raise ValueError(
                f"rollout_batch_size={groups} must divide evenly across {dp_size} data-parallel ranks"
            )
        local_count = count + (1 if dp_rank < remainder else 0)
        results = None
        if channel.is_local or self.is_data_io_rank:
            results = self._receive_rollout_results(channel, local_count)
            if not channel.is_local:
                for result in results:
                    result.extra_fields_train["source_dp"] = [
                        parallel_state.get_data_parallel_rank()
                    ] * result.num_sequence
            if (
                not channel.is_local
                and self.enable_dp_load_balance
                and getattr(self, "_balance_groups_in_get_step_batch", True)
            ):
                with self.worker_timer("ragged_dp_balance"):
                    results = balance_rollout_groups(
                        results, parallel_state.get_data_parallel_group()
                    )
        if not channel.is_local:
            with self.worker_timer("ragged_model_broadcast"):
                results = self._broadcast_from_data_io(results)
        batch = DynamicRolloutResult.merge_batches(
            [result.to_actor_batch() for result in results],
            self.cfg.algorithm.group_size,
        )
        return batch, results

    def _flop_hidden_coeff(self) -> int:
        """Estimate linear-to-quadratic crossover ``a`` in ``a * S + S^2``.

        For dense causal Transformers, per-layer dense FLOPs scale as
        ``2 * h * (4 * h + 3 * ffn) * S`` while causal attention scales as
        ``2 * q_dim * S^2``, giving ``a = h * (4 * h + 3 * ffn) / q_dim``.
        Hybrid linear-attention models (e.g. Qwen3.5/3.8 3:1 GDN + FullAttn)
        have sparser full-attention layers, scaling ``a`` proportionally so
        quadratic cost is not over-weighted relative to linear MLP/GDN layers.
        """
        tc = getattr(self, "transformer_config", None)
        if tc is None:
            return DEFAULT_FLOP_HIDDEN_COEFF
        h = int(getattr(tc, "hidden_size", 0) or 0)
        ffn = int(getattr(tc, "ffn_hidden_size", 0) or 0)
        n_heads = int(getattr(tc, "num_attention_heads", 0) or 0)
        kv_ch = int(getattr(tc, "kv_channels", 0) or 0)
        q_dim = (n_heads * kv_ch) if (n_heads > 0 and kv_ch > 0) else h
        if h <= 0 or q_dim <= 0:
            return DEFAULT_FLOP_HIDDEN_COEFF
        if ffn <= 0:
            ffn = 4 * h
        base_a = (h * (4 * h + 3 * ffn)) / q_dim
        is_hybrid = bool(
            getattr(tc, "linear_num_value_heads", None)
            or getattr(tc, "linear_attention_freq", None)
            or str(
                getattr(getattr(self, "cfg", None), "actor", {})
                .get("model", {})
                .get("model_type", "")
            )
            == "qwen3_5"
        )
        if is_hybrid:
            freq = int(getattr(tc, "linear_attention_freq", 4) or 4)
            base_a *= max(freq, 1)
        return max(int(base_a), 1)

    def _dummy_row_len(self) -> int:
        cp_size = parallel_state.get_context_parallel_world_size()
        if cp_size <= 1:
            return 1
        return parallel_state.get_tensor_model_parallel_world_size() * cp_size * 2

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
        if self.enable_dynamic_batch_size:
            alignment = parallel_state.get_tensor_model_parallel_world_size() * (
                2 * parallel_state.get_context_parallel_world_size()
                if parallel_state.get_context_parallel_world_size() > 1
                else 1
            )
            mbs_token_limit = (
                int(self.logprob_max_tokens_per_mbs)
                if forward_only and getattr(self, "logprob_max_tokens_per_mbs", None)
                else self.max_tokens_per_mbs
            )
            batch_iter, total_seqlen, num_microbatches, self.dbs_indices = (
                split_dynamic_batch_size(
                    batch=batch,
                    cp_world_size=parallel_state.get_context_parallel_world_size(),
                    vpp_world_size=parallel_state.get_virtual_pipeline_model_parallel_world_size(),
                    max_tokens_per_mbs=mbs_token_limit,
                    microbatch_group_size_per_vp_stage=self.transformer_config.microbatch_group_size_per_vp_stage,
                    seq_len_effective=(
                        (
                            torch.tensor(list(map(len, batch["input_ids"])))
                            + alignment
                            - 1
                        )
                        // alignment
                        * alignment
                    ),
                    balance_by_flops=True,
                    flop_hidden_coeff=self._flop_hidden_coeff(),
                )
            )
        else:
            total_seqlen = sum(map(len, batch["input_ids"]))
            num_microbatches = self._get_num_microbatches(batch, forward_only)
            batch_iter = get_iterator_k_split(
                batch, num_splits=num_microbatches, enforce_divisible_batch=False
            )

        fwd_bwd_function = get_forward_backward_func()
        self.num_microbatches = num_microbatches
        self.return_loss = not forward_only

        self.log_debug(f"{total_seqlen=}, {num_microbatches=}")

        if self.use_profiler:
            self.profiler.start(forward_only=forward_only)
            forward_backward_record = (
                self.forward_only_record
                if forward_only
                else self.megatron_forward_backward_record
            )
            forward_backward_record.start()
        with self.data_iterator_context(batch_iter) as data_iterator:
            forward_outputs = fwd_bwd_function(
                forward_step_func=self.get_forward_step_func(),
                data_iterator=data_iterator,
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
        if self.enable_dynamic_batch_size:
            indices = sum(self.dbs_indices, [])
            restored = [None] * len(rows)
            for index, row in zip(indices, rows):
                restored[index] = row
            rows = restored
        if parallel_state.get_pipeline_model_parallel_world_size() == 1:
            return rows
        lengths = broadcast_tensor_within_pp(
            torch.tensor([len(row) for row in rows], dtype=torch.int64)
            if rows
            else None
        )
        values = broadcast_tensor_within_pp(torch.cat(rows) if rows else None)
        return list(values.cpu().split(lengths.cpu().tolist()))
