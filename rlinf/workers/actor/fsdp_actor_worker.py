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

import contextlib
import time
from functools import partial
from typing import Any, Optional

import torch
from omegaconf import DictConfig, OmegaConf
from torch.distributed.tensor import DTensor

import rlinf.algorithms  # noqa: F401
from rlinf.algorithms.registry import calculate_adv_and_returns, policy_loss
from rlinf.algorithms.utils import (
    build_policy_loss_kwargs,
    kl_penalty,
)
from rlinf.config import torch_dtype_from_precision
from rlinf.data.schema.actor_batch import DynamicActorBatch, TokenRows
from rlinf.data.schema.reasoning_results import BatchResizingIterator, RolloutResult
from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
from rlinf.hybrid_engines.fsdp.utils import (
    pack_fsdp_input,
    prepare_pack_fsdp,
    unpack_fsdp_logprobs,
    unpack_sequences,
)
from rlinf.scheduler import Channel, Worker
from rlinf.utils.data_iter_utils import (
    get_iterator_k_split,
    get_reverse_idx,
    get_seqlen_balanced_partitions,
    split_dynamic_batch_size,
)
from rlinf.utils.distributed import (
    RolloutDataBalance,
    all_reduce_dict,
    all_reduce_int,
    masked_normalization,
)
from rlinf.utils.distributed import (
    compute_rollout_metrics as compute_math_rollout_metrics,
)
from rlinf.utils.logging import get_logger
from rlinf.utils.metric_utils import (
    CRITIC_EXPLAINED_VARIANCE_KEY,
    append_to_dict,
    attach_token_weighted_metrics,
    compute_critic_explained_variance_from_stats,
    finalize_token_weighted_metrics,
    pop_critic_explained_variance_stats,
    pop_token_weighted_metrics,
)
from rlinf.utils.placement import (
    ModelParallelComponentPlacement,
)
from rlinf.utils.utils import (
    MicrobatchLossContext,
    build_worker_microbatch_loss_context,
    clear_memory,
    compute_entropy_from_logits,
    compute_logprobs_from_logits,
    cpu_weight_swap,
    get_loss_agg_func,
    masked_mean,
    retrieve_model_state_dict_in_cpu,
)
from rlinf.workers.rollout.utils import (
    RankMapper,
    instance_ids_to_entry_process_ranks,
)


def compute_rollout_train_kl(
    m_batch: dict, loss_mask: torch.Tensor | TokenRows
) -> Optional[torch.Tensor]:
    """
    Compute the masked mean of absolute difference between rollout and training logprobs.

    Args:
        m_batch: Dictionary containing 'rollout_logprobs' and 'recomputed_logprobs'.
        loss_mask: A dense mask or real-length mask rows for the weighted mean.

    Returns:
        Masked mean of abs(recomputed_logprobs - rollout_logprobs), or None if keys are missing.
    """
    if (
        m_batch.get("rollout_logprobs") is None
        or m_batch.get("recomputed_logprobs") is None
    ):
        return None
    rollout_logprobs = m_batch["rollout_logprobs"]
    recomputed_logprobs = m_batch["recomputed_logprobs"]
    if isinstance(loss_mask, list):
        loss_mask = torch.cat(loss_mask)
        rollout_logprobs = torch.cat(rollout_logprobs)
        recomputed_logprobs = torch.cat(recomputed_logprobs)
    kl = torch.abs(recomputed_logprobs - rollout_logprobs)
    return masked_mean(kl, loss_mask)


class FSDPActorCore:
    """Pure-Python FSDP actor orchestration core.

    Holds config validation, batching, logprob/advantage/loss computation,
    and weight-sync orchestration without requiring Ray or distributed
    FSDP initialization.
    """

    def __init__(
        self,
        cfg: Optional[DictConfig] = None,
        placement: Optional[ModelParallelComponentPlacement] = None,
        cfg_fsdp: Optional[DictConfig] = None,
        *,
        rank: int = 0,
        world_size: int = 1,
        device: Any = "cpu",
        torch_platform: Any = torch.cpu,
        torch_device_type: str = "cpu",
        amp_context: Any = None,
        strategy: Any = None,
        logger: Any = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else OmegaConf.create({})
        actor_cfg = self.cfg.get("actor", {}) or {}
        if cfg_fsdp is None:
            cfg_fsdp = actor_cfg
        self._cfg = cfg_fsdp
        self._rank = int(rank)
        self._world_size = int(world_size)
        self.device = device
        self._torch_platform = torch_platform
        self._torch_device_type = torch_device_type
        self.amp_context = (
            amp_context if amp_context is not None else contextlib.nullcontext()
        )
        self._strategy = strategy
        self._logger = logger if logger is not None else get_logger()
        self.is_weight_offloaded = False
        self.is_optimizer_offloaded = False
        self.bucket_capacity = (
            self._cfg.get("sync_bucket_capacity", 512 * 1024 * 1024)
            if self._cfg is not None
            else 512 * 1024 * 1024
        )

        data_cfg = self.cfg.get("data", {}) or {}
        algo_cfg = self.cfg.get("algorithm", {}) or {}
        rollout_cfg = self.cfg.get("rollout", {}) or {}
        runner_cfg = self.cfg.get("runner", {}) or {}
        model_cfg = actor_cfg.get("model", {}) or {}

        encoder_seq_len = model_cfg.get("encoder_seq_length", None)
        max_prompt_len = data_cfg.get("max_prompt_length", None)
        self.response_len = (
            int(encoder_seq_len) - int(max_prompt_len)
            if encoder_seq_len is not None and max_prompt_len is not None
            else 0
        )
        self.calculate_entropy = bool(algo_cfg.get("calculate_entropy", False))
        self.calculate_entropy_loss = (
            float(algo_cfg.get("entropy_bonus", 0.0)) > 0 and self.calculate_entropy
        )
        self.kl_beta = algo_cfg.get("kl_beta", 0.0)
        self.kl_penalty_type = algo_cfg.get("kl_penalty_type", "low_var_kl")
        self.reinpp_kl_beta = algo_cfg.get("reinpp_kl_beta", 0.0)
        self.combine_reference_model = actor_cfg.get("combine_reference_model", True)

        rollout_bs = data_cfg.get("rollout_batch_size", None)
        group_size = algo_cfg.get("group_size", None)
        self.total_batch_size_per_dp = (
            int(rollout_bs) * int(group_size) // self._world_size
            if rollout_bs is not None and group_size is not None
            else 0
        )

        self._rollout_group_name = rollout_cfg.get("group_name", "RolloutGroup")
        self._component_placement = placement
        self.is_disaggregated = (
            bool(self._component_placement.is_disaggregated)
            if self._component_placement is not None
            else False
        )
        self.is_pipeline = self._use_streaming_pipeline()
        self.ref_policy_state_dict = None
        if (
            self.is_disaggregated
            and self._component_placement is not None
            and self._component_placement.has_dedicated_actor_inference
        ):
            self._inference_group_name = self.cfg.inference.group_name
            self._inference_world_size = self._component_placement.get_world_size(
                "inference"
            )
            self._inference_dst_map: dict[int, list[str]] = {}
        else:
            self._inference_group_name = None
            self._inference_world_size = 0
            self._inference_dst_map = None
        loss_agg_name = algo_cfg.get("loss_agg_func", None)
        self.loss_agg_func = (
            get_loss_agg_func(
                loss_agg_name,
                algorithm_cfg=algo_cfg,
                default_norm_constant=self.response_len,
            )
            if loss_agg_name is not None
            else None
        )
        self.enable_offload = not self.is_disaggregated and bool(
            actor_cfg.get("enable_offload", False)
        )
        self.micro_batch_size = int(actor_cfg.get("micro_batch_size", 1))
        self.n_mini_batches = int(algo_cfg.get("n_minibatches", 1))
        self.task_type = runner_cfg.get("task_type", "reasoning")
        self.entropy_op_type = algo_cfg.get("entropy_op_type", "flash_attn")
        self.enable_dp_load_balance = bool(
            actor_cfg.get("enable_dp_load_balance", False)
        )
        self.lr_sched_sync_with_optim = bool(
            actor_cfg.get("lr_sched_sync_with_optim", True)
        )
        self.enable_dynamic_batch_size = bool(
            runner_cfg.get("enable_dynamic_batch_size", False)
        )
        if self.is_pipeline:
            assert not self.enable_dp_load_balance, (
                "DP load balance is not supported in pipeline mode."
            )
            assert not self.enable_dynamic_batch_size, (
                "Dynamic batch size is not supported in pipeline mode."
            )
        self.max_tokens_per_mbs = int(runner_cfg.get("max_tokens_per_mbs", 2048))
        self.variable_seq_lengths = bool(model_cfg.get("variable_seq_lengths", False))

    @property
    def torch_platform(self) -> Any:
        return self._torch_platform

    @torch_platform.setter
    def torch_platform(self, value: Any) -> None:
        self._torch_platform = value

    @property
    def torch_device_type(self) -> str:
        return self._torch_device_type

    def log_info(self, msg: str) -> None:
        self._logger.info(msg)

    def log_debug(self, msg: str) -> None:
        self._logger.debug(msg)

    def worker_timer(self, *args: Any, **kwargs: Any):
        del args, kwargs
        return contextlib.nullcontext()

    def before_micro_batch(self, model: Any, is_last_micro_batch: bool):
        if self._strategy is None:
            return contextlib.nullcontext()
        return self._strategy.before_micro_batch(model, is_last_micro_batch)

    def _use_streaming_pipeline(self) -> bool:
        """Whether this actor streams rollout chunks through the base pipeline path."""
        return self.is_disaggregated

    def init_worker(self) -> None:
        """
        Initialize the actor worker. build the model and use corresponding training backend
        (FSDP/FSDP2) to wrap it. If needed, offload model parameters and optimizer states to CPU.
        If kl_beta > 0, retrieve the reference policy model state dict to CPU.
        If mode is disaggregated, setup which inference ranks it needs to sync weights to by
        doing a handshake with inference workers.
        """
        self.setup_model_and_optimizer()
        if (
            self.kl_beta > 0 or self.reinpp_kl_beta > 0
        ) and self.combine_reference_model:
            self.ref_policy_state_dict = retrieve_model_state_dict_in_cpu(
                self,
                is_fsdp=True,
            )

        if self.enable_offload and not self.is_disaggregated:
            self.offload_param_and_grad()
            self.offload_optimizer()
        self._setup_rollout_weight_dst_ranks()

    def _setup_rollout_weight_dst_ranks(self) -> None:
        """Setup destination ranks for token and weight communication.

        RankMapper's ``(engine_id, rank_in_engine)`` is converted into
        ``(entry process rank, rank_in_engine)``: scheduler
        child workers register under the instance's entry process.
        """
        rank_map = RankMapper.get_actor_rank_to_rollout_rank_map(
            self._component_placement
        )
        self._weight_dst_rank_in_rollout = instance_ids_to_entry_process_ranks(
            rank_map[self._rank], self._component_placement
        )
        self.log_info(
            f"Actor rank {self._rank} will send weights to {self._weight_dst_rank_in_rollout}"
        )

    def del_reshard_state_dict(self) -> None:
        """Just for interface compatibility with MegatronActor."""
        pass

    def sync_model_to_inference(self) -> None:
        """
        Sync the model's full state dict to the inference worker.
        The model state_dict is the reference of actor's model
        parameters(by setting cpu_offload=False).
        """
        if not self._inference_dst_map:
            self._strategy.setup_actor_sync_inference_ranks(self)

        if self.enable_offload and not self.is_optimizer_offloaded:
            self.offload_optimizer()

        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device, False)

        inference_state_dict = self.get_model_state_dict(
            cpu_offload=False, full_state_dict=False
        )
        # NOTE: we have already know which inference rank needs which params
        # by calling _strategy.setup_actor_sync_inference_ranks() to do handshake
        # with each inference rank. just send them accordingly.
        for rank, needed_params in self._inference_dst_map.items():
            sended_params = {}
            for name in needed_params:
                if name in inference_state_dict:
                    # mentioned again, no ShardedTensor here.
                    sended_params[name] = (
                        inference_state_dict[name].to_local()
                        if isinstance(inference_state_dict[name], DTensor)
                        else inference_state_dict[name]
                    )
            self.send(
                object=sended_params,
                dst_group_name=self._inference_group_name,
                dst_rank=rank,
                async_op=True,
            )

        if self.enable_offload and not self.is_weight_offloaded:
            self.offload_param_and_grad()

        torch.distributed.barrier()

    def sync_model_to_rollout(self):
        """
        Sync the model's full state dict to the rollout worker.
        """
        if self.enable_offload:
            if not self.is_optimizer_offloaded:
                self.offload_optimizer()

            if self.is_weight_offloaded:
                self.load_param_and_grad(self.device, False)

        rollout_dtype = None
        if self._cfg.get("sync_precision", None) is not None:
            rollout_dtype = torch_dtype_from_precision(self._cfg.sync_precision)

        rollout_state_dict = self.get_model_state_dict(
            cpu_offload=False, full_state_dict=False
        )
        targets = (
            self._weight_dst_rank_in_rollout
            if self.is_disaggregated
            else [self._weight_dst_rank_in_rollout]
        )
        self.send_hf_weights(
            rollout_state_dict,
            self._rollout_group_name,
            targets,
            use_cuda_ipc=not self.is_disaggregated,
            dtype=rollout_dtype,
            rename_vlm_keys=True,
        )

        del rollout_state_dict
        if self.enable_offload:
            assert not self.is_weight_offloaded, (
                "weight should be offloaded in sync_model_to_rollout"
            )
            self.offload_param_and_grad()
        elif not self.is_disaggregated:
            # Collocated without offload shares the GPU with rollout and exports
            # CUDA IPC handles, so reclaim IPC handles and cached blocks.
            clear_memory(sync=False)

    def get_batch(
        self, channel: Channel
    ) -> tuple[dict[str, torch.Tensor], RolloutResult]:
        result: RolloutResult = channel.get()

        batch = result.to_actor_batch(
            self.cfg.data.max_prompt_length,
            self.cfg.actor.model.encoder_seq_length,
            self.tokenizer.eos_token_id,
        )
        return batch, result

    def get_dynamic_batch_as_much(
        self,
        input_channel: Channel,
        min_result_len: int,
        max_result_len: int,
        cliped_results=[],
        unfinished_result=None,
    ):
        assert not input_channel.is_local
        rollout_results = cliped_results
        # get min_result_len
        while len(rollout_results) < min_result_len:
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
            if len(rollout_results) < max_result_len:
                if unfinished_result is None:
                    unfinished_result = input_channel.get(async_op=True)
                else:
                    time.sleep(0.001)
                if unfinished_result.done():
                    rollout_results.append(unfinished_result.wait())
                    unfinished_result = None
                if time.time() >= time_until:
                    last_result_len = result_len
                    result_len = all_reduce_int(len(rollout_results))
                    if last_result_len < result_len:
                        time_until = time.time() + 0.1
            else:
                last_result_len = result_len
                result_len = all_reduce_int(len(rollout_results))

        cliped_results = list(rollout_results[result_len:])
        rollout_results = rollout_results[:result_len]

        batches = []
        for rollout_result in rollout_results:
            batch = rollout_result.to_actor_batch(
                self.cfg.data.max_prompt_length,
                self.cfg.actor.model.encoder_seq_length,
                self.tokenizer.eos_token_id,
            )
            batches.append(batch)

        batch = RolloutResult.merge_batches(batches)
        rollout_result = RolloutResult.merge_result_list(rollout_results)
        return batch, rollout_result, result_len, cliped_results, unfinished_result

    @staticmethod
    def _split_to_micro_batch(
        batch,
        enable_dynamic_batch_size: bool,
        *,
        max_tokens_per_mbs: Optional[int] = None,
        split_num,
    ):
        if enable_dynamic_batch_size:
            (
                micro_batches_iter,
                _,
                micro_batch_cnt,
                dbs_indices,
            ) = split_dynamic_batch_size(
                batch=batch,
                cp_world_size=1,
                vpp_world_size=1,
                max_tokens_per_mbs=max_tokens_per_mbs,
                microbatch_group_size_per_vp_stage=1,
            )
        else:
            micro_batch_cnt = split_num
            micro_batches_iter = get_iterator_k_split(batch, micro_batch_cnt)
            dbs_indices = None
        return micro_batches_iter, micro_batch_cnt, dbs_indices

    def offload_weight_and_optimizer(self) -> None:
        """Release the actor's devices before a colocated worker loads its state."""
        if not self.enable_offload:
            return
        with self.device_lock:
            if not self.is_weight_offloaded:
                self.offload_param_and_grad()
            if not self.is_optimizer_offloaded:
                self.offload_optimizer()

    def _load_weight_and_optimizer(self) -> None:
        # Acquire the GPUs to ensure that no one is using them before loading models
        # Otherwise, it may lead to OOM
        with self.device_lock:
            if not self.enable_offload:
                return
            if self.is_weight_offloaded:
                self.load_param_and_grad(self.device)
            if self.is_optimizer_offloaded:
                self.load_optimizer(self.device)

    def compute_logprobs(self, logits, target):
        return compute_logprobs_from_logits(
            logits,
            target,
            op_type=self.entropy_op_type,
        )

    def forward_batch(
        self, m_batch: dict[str, torch.Tensor], calculate_entropy: bool = False
    ) -> torch.Tensor:
        input_ids = m_batch["input_ids"]
        attention_mask = m_batch["attention_mask"]
        position_ids = m_batch["position_ids"]

        multi_modal_inputs = {}
        if "multi_modal_inputs" in m_batch.keys():
            for key in m_batch["multi_modal_inputs"][0].keys():
                multi_modal_inputs[key] = torch.cat(
                    [inputs[key] for inputs in m_batch["multi_modal_inputs"]],
                    dim=0,
                ).to(self.torch_device_type)

        if self.enable_dynamic_batch_size or self.variable_seq_lengths:
            max_seq_len_pack = self.max_tokens_per_mbs
            max_seq_len_unpack = self.cfg.actor.model.encoder_seq_length
            max_prompt_len = self.cfg.data.max_prompt_length
            max_response_len = max_seq_len_unpack - max_prompt_len
            idx_starts, idx_ends = prepare_pack_fsdp(m_batch, max_prompt_len)

            input_ids, position_ids, attention_mask = pack_fsdp_input(
                input_ids,
                position_ids,
                idx_starts=idx_starts,
                idx_ends=idx_ends,
                max_seq_len_pack=max_seq_len_pack,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_to_fixed_len=not self.variable_seq_lengths,
            )

        with self.amp_context:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
                **multi_modal_inputs,
            )

        logits: torch.Tensor = outputs.logits

        logits.div_(self.cfg.algorithm.sampling_params.temperature)

        if self.enable_dynamic_batch_size or self.variable_seq_lengths:
            logprobs = unpack_fsdp_logprobs(
                logits,
                input_ids,
                idx_starts=idx_starts,
                idx_ends=idx_ends,
                max_seq_len_unpack=max_seq_len_unpack,
                eos_token_id=self.tokenizer.eos_token_id,
                compute_logprobs_fn=self.compute_logprobs,
            )
            logprobs = logprobs[:, -max_response_len:]
        else:
            # (bsz, response_length, vocab_size)
            logits = logits[:, -self.response_len - 1 : -1, :]
            responses = input_ids[:, -self.response_len :]
            logprobs = self.compute_logprobs(logits, responses)

        if calculate_entropy:
            entropy = compute_entropy_from_logits(logits)

            if self.enable_dynamic_batch_size or self.variable_seq_lengths:
                entropy = unpack_sequences(
                    entropy, idx_starts, idx_ends, max_seq_len_unpack, pad_val=0
                )[:, -self.response_len - 1 : -1]

            return logprobs, entropy

        return logprobs

    def inference_step(
        self,
        batch: dict[str, torch.Tensor],
        num_sequences: int,
        compute_ref_logprobs: bool,
    ):
        micro_batches_iter, _, dbs_indices = self._split_to_micro_batch(
            batch,
            self.enable_dynamic_batch_size,
            max_tokens_per_mbs=self.max_tokens_per_mbs,
            split_num=num_sequences
            // self.cfg.algorithm.logprob_forward_micro_batch_size,
        )
        if self.enable_dynamic_batch_size:
            indices = sum(dbs_indices, [])
            revert_indices = torch.tensor(
                get_reverse_idx(indices),
                dtype=torch.long,
            )
        micro_batches = list(micro_batches_iter)

        recomputed_logprobs, ref_logprobs = None, None

        # Recompute logprobs
        recomputed_logprobs = torch.cat(
            [self.forward_batch(batch) for batch in micro_batches]
        ).cpu()

        if self.enable_dynamic_batch_size:
            assert len(indices) == recomputed_logprobs.size(0), (
                f"Dynamic batch size indices length {len(indices)} does not equal "
                f"output length {recomputed_logprobs.size(0)}"
            )
            recomputed_logprobs = recomputed_logprobs[revert_indices]

        # Ref logprobs
        if compute_ref_logprobs:
            assert self.ref_policy_state_dict is not None, (
                "Reference policy state dict is None but compute_ref_logprobs is True"
            )
            with cpu_weight_swap(self, self.ref_policy_state_dict, is_fsdp=True):
                ref_logprobs = torch.cat(
                    [self.forward_batch(batch) for batch in micro_batches]
                ).cpu()

                if self.enable_dynamic_batch_size:
                    assert len(indices) == ref_logprobs.size(0), (
                        f"Dynamic batch size indices length {len(indices)} does not equal "
                        f"output length {ref_logprobs.size(0)}"
                    )
                    ref_logprobs = ref_logprobs[revert_indices]

        return recomputed_logprobs, ref_logprobs

    def run_inference(
        self,
        input_channel: Channel,
        output_channel: Channel,
        compute_ref_logprobs: bool,
        do_offload=False,
    ):
        """
        Compute prev/ref logprobs using the actor Model's forward.

        Args:
            input_channel: The input channel to read from.
            output_channel: The output channel to send results to.
            compute_ref_logprobs: Whether to compute reference logprobs.
            do_offload: Whether offload weights after inference is done
        """
        assert not do_offload, (
            "do_offload argument of run_inference/run_training is not supported in FSDP for now"
        )

        inference_split = self.cfg.actor.get("inference_split", None)
        if inference_split is None:
            if not self.is_pipeline:
                inference_split = 1
            else:
                inference_split = self.cfg.algorithm.n_minibatches
        assert self.total_batch_size_per_dp % inference_split == 0, (
            f"FSDPActor: total_batch_size_per_dp[{self.total_batch_size_per_dp}] should be divisible by inference_split[{inference_split}]"
        )

        min_result_len = 1
        max_result_len = (
            self.cfg.data.rollout_batch_size // self._world_size // inference_split
        )
        if not self.is_pipeline:
            min_result_len = max_result_len
            coll_rollout_results = []
        total_result_len = 0
        total_result_len_per_dp = self.cfg.data.rollout_batch_size // self._world_size
        cliped_results, unfinished_result = [], None
        while total_result_len < total_result_len_per_dp:
            batch, rollout_result, result_len, cliped_results, unfinished_result = (
                self.get_dynamic_batch_as_much(
                    input_channel,
                    min(min_result_len, total_result_len_per_dp - total_result_len),
                    min(max_result_len, total_result_len_per_dp - total_result_len),
                    cliped_results,
                    unfinished_result,
                )
            )
            total_result_len += result_len
            self.log_debug(
                f"[dynamic inference rank-{self._rank}] inference result_len={result_len}, total_result_len={total_result_len}/{total_result_len_per_dp}"
            )
            self._load_weight_and_optimizer()
            self.model.eval()

            with self.worker_timer():
                with torch.no_grad():
                    recomputed_logprobs, ref_logprobs = self.inference_step(
                        batch, rollout_result.num_sequence, compute_ref_logprobs
                    )

                rollout_result.recomputed_logprobs = recomputed_logprobs

                # Ref logprobs
                if compute_ref_logprobs:
                    rollout_result.ref_logprobs = ref_logprobs

            if self.is_pipeline:
                # for pipeline mode, send after inference to reduce latency.
                # should do split to ensure actor won't get too much batches.
                split_results = RolloutResult.split_results(rollout_result, result_len)
                for split_result in split_results:
                    output_channel.put(split_result, async_op=True)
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
                output_channel.put(split_result)
        assert total_result_len == total_result_len_per_dp, (
            f"Expected {total_result_len_per_dp} sequences from channel, but got {total_result_len}"
        )

    def get_response_loss_mask(self, m_batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return the response-token mask used by FSDP losses and metrics."""
        return m_batch["response_mask"][:, -self.response_len :]

    def _preserve_row_mean(self) -> bool:
        """Whether ``token-mean`` batches normalize per sequence."""
        return False

    def _build_microbatch_loss_context(
        self,
        batch: Optional[DynamicActorBatch | dict[str, torch.Tensor]],
        num_microbatches: int,
    ) -> MicrobatchLossContext:
        """Build the stateless loss normalization context for one FSDP minibatch."""
        return build_worker_microbatch_loss_context(
            algorithm_cfg=self.cfg.algorithm,
            loss_agg_func=self.loss_agg_func,
            batch=batch,
            num_microbatches=num_microbatches,
            enable_dynamic_batch_size=self.enable_dynamic_batch_size,
            dp_size=torch.distributed.get_world_size(),
            pipeline_tokens_per_mbs=(
                self.response_len * self.micro_batch_size if batch is None else None
            ),
            get_response_mask=self.get_response_loss_mask,
            preserve_row_mean=self._preserve_row_mean(),
            torch_platform=self.torch_platform,
        )

    def _scale_and_backward_microbatch(
        self,
        loss: torch.Tensor,
        mbs_metrics_data: dict[str, torch.Tensor],
        loss_mask: torch.Tensor,
        loss_ctx: Optional[MicrobatchLossContext],
        backward_ctx: Any,
        *,
        m_batch: Optional[dict[str, Any]] = None,
    ) -> dict[str, torch.Tensor]:
        """Scale microbatch loss/metrics, attach token weights, and run backward."""
        if m_batch is not None:
            with torch.no_grad():
                rollout_train_kl = compute_rollout_train_kl(m_batch, loss_mask)
            if rollout_train_kl is not None:
                mbs_metrics_data["actor/rollout_train_kl"] = rollout_train_kl.detach()
        if loss_ctx is not None:
            loss = loss_ctx.scale_loss_and_metrics(loss, mbs_metrics_data, loss_mask)
            if loss_ctx.weight_token_metrics:
                attach_token_weighted_metrics(mbs_metrics_data, loss_mask)

        # scale loss for gradient accumulation and backprop
        final_loss_metric = loss.detach()
        loss = loss / self.gradient_accumulation
        with backward_ctx:
            self.grad_scaler.scale(loss).backward()

        mbs_metrics_data["actor/final_loss"] = final_loss_metric
        return mbs_metrics_data

    def forward_backward_batch(
        self,
        idx: int,
        m_batch: dict[str, torch.Tensor],
        micro_batch_cnt: int,
        *,
        loss_ctx: Optional[MicrobatchLossContext] = None,
    ) -> dict[str, torch.Tensor]:
        """Run forward, loss computation, and backward for one micro-batch."""
        backward_ctx = self.before_micro_batch(
            self.model,
            is_last_micro_batch=(idx + 1) == micro_batch_cnt,
        )
        for k, v in m_batch.items():
            m_batch[k] = (
                v.to(self.torch_device_type) if isinstance(v, torch.Tensor) else v
            )

        # batch for forward
        logprobs, entropy = self.forward_batch(m_batch, True)

        # batch for backward
        # Prefer recomputed_logprobs (from actor inference), fallback to rollout_logprobs
        old_logprobs = m_batch.get("recomputed_logprobs")
        if old_logprobs is None:
            old_logprobs = m_batch["rollout_logprobs"]
        advantages = m_batch["advantages"]
        ref_logprobs = None
        if "ref_logprobs" in m_batch:
            ref_logprobs = m_batch["ref_logprobs"]

        loss_mask = self.get_response_loss_mask(m_batch)

        if self.cfg.algorithm.get("importance_sampling_fix", False):
            if (
                m_batch.get("rollout_logprobs") is None
                or m_batch.get("recomputed_logprobs") is None
            ):
                raise ValueError(
                    "importance_sampling_fix requires both rollout_logprobs and recomputed_logprobs"
                )

        loss_agg_func = (
            loss_ctx.agg_func if loss_ctx is not None else self.loss_agg_func
        )

        loss, mbs_metrics_data = policy_loss(
            **build_policy_loss_kwargs(
                task_type=self.task_type,
                algorithm_cfg=self.cfg.algorithm,
                loss_agg_func=loss_agg_func,
                logprobs=logprobs,
                old_logprobs=old_logprobs,
                advantages=advantages,
                loss_mask=loss_mask,
                ref_logprobs=ref_logprobs,
                rollout_logprobs=m_batch.get("rollout_logprobs"),
            )
        )

        entropy_loss = torch.tensor(0.0, device=loss.device)
        if self.calculate_entropy:
            entropy_loss = loss_agg_func(entropy, loss_mask)
            if self.calculate_entropy_loss:
                loss = loss - self.cfg.algorithm.entropy_bonus * entropy_loss

        kl_loss = torch.tensor(0.0, device=loss.device)
        if self.kl_beta > 0 and ref_logprobs is not None:
            kld = kl_penalty(logprobs, ref_logprobs, self.kl_penalty_type)
            kl_loss = loss_agg_func(kld, loss_mask)
            loss = loss + kl_loss * self.kl_beta

        mbs_metrics_data.update(
            {
                "actor/entropy_loss": entropy_loss.detach(),
                "actor/kl_loss": kl_loss.detach(),
            }
        )
        return self._scale_and_backward_microbatch(
            loss=loss,
            mbs_metrics_data=mbs_metrics_data,
            loss_mask=loss_mask,
            loss_ctx=loss_ctx,
            backward_ctx=backward_ctx,
            m_batch=m_batch,
        )

    def training_step(
        self, batch: DynamicActorBatch | dict[str, torch.Tensor] | BatchResizingIterator
    ) -> tuple[dict[str, torch.Tensor], float, list[float]]:
        loss_ctx: Optional[MicrobatchLossContext] = None
        if isinstance(batch, dict):
            global_batch_size = len(batch["input_ids"])
            assert global_batch_size % self.micro_batch_size == 0, (
                f"global batch size {global_batch_size} can not divide micro_batch_size {self.micro_batch_size}"
            )
            micro_batches_iter, micro_batch_cnt, _ = self._split_to_micro_batch(
                batch,
                self.enable_dynamic_batch_size,
                max_tokens_per_mbs=self.max_tokens_per_mbs,
                split_num=global_batch_size // self.micro_batch_size,
            )
            self.gradient_accumulation = micro_batch_cnt
            loss_ctx = self._build_microbatch_loss_context(batch, micro_batch_cnt)
        else:
            global_batch_size = self.total_batch_size_per_dp // self.n_mini_batches
            micro_batch_cnt = global_batch_size // self.micro_batch_size
            self.gradient_accumulation = micro_batch_cnt

            def iterator_wrapper():
                for _ in range(micro_batch_cnt):
                    yield next(batch)

            micro_batches_iter = iterator_wrapper()
            loss_ctx = self._build_microbatch_loss_context(None, micro_batch_cnt)
        self.optimizer.zero_grad()
        mbs_metrics_list = {}
        for idx, m_batch in enumerate(micro_batches_iter):
            mbs_metrics_data = self.forward_backward_batch(
                idx,
                m_batch,
                micro_batch_cnt,
                loss_ctx=loss_ctx,
            )
            append_to_dict(mbs_metrics_list, mbs_metrics_data)

        grad_norm, lr_list = self.optimizer_step()

        if self.lr_sched_sync_with_optim:
            self.lr_scheduler.step()

        # aggregate metrics across micro-batches
        explained_variance_stats = pop_critic_explained_variance_stats(mbs_metrics_list)
        token_weighted_metrics = pop_token_weighted_metrics(mbs_metrics_list)
        mean_metric_dict = {
            key: torch.mean(torch.stack(value))
            for key, value in mbs_metrics_list.items()
        }

        mean_metric_dict = all_reduce_dict(
            mean_metric_dict, op=torch.distributed.ReduceOp.AVG
        )
        if token_weighted_metrics:
            reduced_weighted = all_reduce_dict(
                token_weighted_metrics, op=torch.distributed.ReduceOp.SUM
            )
            mean_metric_dict.update(finalize_token_weighted_metrics(reduced_weighted))
        if explained_variance_stats:
            reduced_stats = all_reduce_dict(
                explained_variance_stats, op=torch.distributed.ReduceOp.SUM
            )
            mean_metric_dict[CRITIC_EXPLAINED_VARIANCE_KEY] = (
                compute_critic_explained_variance_from_stats(reduced_stats).item()
            )

        mean_metric_dict["actor/grad_norm"] = float(grad_norm)
        mean_metric_dict["actor/lr"] = lr_list[0]
        return mean_metric_dict

    def run_training_pipeline(self, input_channel: Channel) -> tuple[dict, list]:
        self.model.train()
        train_batch_iterator = BatchResizingIterator(
            cfg=self.cfg,
            get_batch_fn=partial(self.get_batch, input_channel),
            micro_batch_size=self.micro_batch_size,
            total_batch_size=self.total_batch_size_per_dp,
            num_global_batches=self.n_mini_batches,
            forward_only=False,
        )
        train_batch_iterator.register_get_batch_handler(
            self.compute_advantages_and_returns
        )

        if self.cfg.algorithm.normalize_advantages:

            def normalize_advantages(batch: dict[str, torch.Tensor]):
                mask = batch["response_mask"][:, -self.response_len :]
                batch["advantages"] = masked_normalization(batch["advantages"], mask)
                return batch

            train_batch_iterator.register_global_batch_handler(normalize_advantages)

        self._load_weight_and_optimizer()
        training_metrics_list = []
        with self.worker_timer("run_training"):
            for _ in range(self.n_mini_batches):
                mean_metric_dict = self.training_step(batch=train_batch_iterator)
                training_metrics_list.append(mean_metric_dict)
            if not self.lr_sched_sync_with_optim:
                self.lr_scheduler.step()

        # Rollout metrics
        batch = train_batch_iterator.get_all_batches()
        rollout_metrics, _, _ = compute_math_rollout_metrics(
            batch, self.cfg.data.max_prompt_length, self.response_len
        )

        return rollout_metrics, training_metrics_list

    def _dp_load_balance(self, batch: dict[str, torch.Tensor]):
        batch_size = batch["input_ids"].shape[0]
        assert batch_size == self.total_batch_size_per_dp, (
            f"DP Load balance is only available when a single batch contains all data, e.g., in collocated mode. But got {batch_size=} and {self.total_batch_size_per_dp=}."
        )
        batch = RolloutDataBalance.from_rollout_batches(
            rollout_batches=batch,
            dp_world_size=torch.distributed.get_world_size(),
            dp_rank=torch.distributed.get_rank(),
            dp_group=torch.distributed.group.WORLD,
            partitioning_tool=get_seqlen_balanced_partitions,
        )
        return batch

    def run_training(
        self, input_channel: Channel, do_offload=False
    ) -> tuple[dict, list]:
        # Get all batches for this DP
        assert not do_offload, (
            "do_offload argument of run_inference/run_training is not supported in FSDP for now"
        )

        if self.is_pipeline:
            return self.run_training_pipeline(input_channel)

        batches = []
        recv_batch_size = 0
        while recv_batch_size < self.total_batch_size_per_dp:
            batch, rollout_result = self.get_batch(input_channel)
            batches.append(batch)
            recv_batch_size += rollout_result.num_sequence
        assert recv_batch_size == self.total_batch_size_per_dp, (
            f"Expected {self.total_batch_size_per_dp} sequences from channel, but got {recv_batch_size}"
        )
        global_batch = RolloutResult.merge_batches(batches)

        assert (
            "recomputed_logprobs" in global_batch or "rollout_logprobs" in global_batch
        )

        # Compute advantages and returns
        global_batch = self.compute_advantages_and_returns(global_batch)

        if self.enable_dp_load_balance:
            global_batch = self._dp_load_balance(global_batch)

        if self.cfg.algorithm.normalize_advantages:
            mask = global_batch["response_mask"][:, -self.response_len :]
            global_batch["advantages"] = masked_normalization(
                global_batch["advantages"], mask
            )

        # Must be called after batch is retrieved, which is when rollout has stopped
        # Otherwise, loading model might cause OOM
        self._load_weight_and_optimizer()

        mini_batches = get_iterator_k_split(
            global_batch,
            num_splits=self.cfg.algorithm.n_minibatches,
            shuffle=self.cfg.algorithm.get("shuffle_rollout", True),
            shuffle_seed=self.cfg.actor.seed,
        )

        self.model.train()
        assert (
            self.cfg.actor.global_batch_size
            % (self.cfg.actor.micro_batch_size * self._world_size)
            == 0
        )

        training_metrics_list = []
        # Global batch iterations
        with self.worker_timer():
            for mini_batch in mini_batches:
                mean_metric_dict = self.training_step(batch=mini_batch)
                training_metrics_list.append(mean_metric_dict)
            if not self.lr_sched_sync_with_optim:
                self.lr_scheduler.step()

        # Rollout metrics
        rollout_metrics, _, _ = compute_math_rollout_metrics(
            global_batch, self.cfg.data.max_prompt_length, self.response_len
        )

        return rollout_metrics, training_metrics_list

    # Advantages and returns
    def compute_advantages_and_returns(self, batch: dict[str, torch.Tensor]):
        """Compute the advantages and returns.

        Args:
            batch (Dict[str, torch.Tensor]): The rollout batch.
        """
        with self.worker_timer():
            if batch.get("advantages", None) is None:
                device_type = self.torch_device_type
                mask = batch["response_mask"][:, -self.response_len :]
                logprob = batch.get("recomputed_logprobs")
                if logprob is None:
                    logprob = batch.get("rollout_logprobs")
                logprob = logprob.to(device_type)

                advantages, _ = calculate_adv_and_returns(
                    task_type=self.task_type,
                    adv_type=self.cfg.algorithm.adv_type,
                    rewards=batch["rewards"].to(device_type),
                    loss_mask=mask.to(device_type),
                    group_size=self.cfg.algorithm.group_size,
                    kl_beta=self.reinpp_kl_beta,
                    kl_penalty_type=self.kl_penalty_type,
                    logprob=logprob,
                    ref_logprob=batch["ref_logprobs"].to(device_type)
                    if "ref_logprobs" in batch
                    else None,
                    use_reinpp_baseline=self.cfg.algorithm.get(
                        "use_reinpp_baseline", False
                    ),
                    algorithm_cfg=self.cfg.algorithm,
                )
                batch["advantages"] = advantages
        return batch


class FSDPActor(FSDPModelManager, Worker, FSDPActorCore):
    """FSDP-backed actor worker for reasoning and agentic RL training.

    Owns the sharded policy model, optimizer, and optional CPU reference copy.
    Receives rollout batches over channels, computes logprobs, advantages, and
    policy updates, and syncs updated weights to rollout workers.
    """

    def __init__(
        self,
        cfg: DictConfig,
        placement: ModelParallelComponentPlacement,
        cfg_fsdp: Optional[DictConfig] = None,
    ) -> None:
        """
        FSDPActor worker used to train the model with data from rollout workers.

        Args:
            cfg (DictConfig): The global yaml configuration.
            placement (ModelParallelComponentPlacement): The accelerator placement for actor worker.
        """
        if cfg_fsdp is None:
            cfg_fsdp = cfg.actor
        Worker.__init__(self)
        FSDPModelManager.__init__(self, cfg_fsdp, self._world_size, self._rank)
        FSDPActorCore.__init__(
            self,
            cfg,
            placement,
            cfg_fsdp,
            rank=self._rank,
            world_size=self._world_size,
            device=self.device,
            torch_platform=self.torch_platform,
            torch_device_type=self.torch_device_type,
            amp_context=self.amp_context,
            strategy=self._strategy,
            logger=self._logger,
        )

    def init_worker(self) -> None:
        return FSDPActorCore.init_worker(self)

    def del_reshard_state_dict(self) -> None:
        return FSDPActorCore.del_reshard_state_dict(self)

    def sync_model_to_inference(self) -> None:
        return FSDPActorCore.sync_model_to_inference(self)

    @Worker.timer("actor/sync_model_to_rollout")
    def sync_model_to_rollout(self):
        return FSDPActorCore.sync_model_to_rollout(self)

    def offload_weight_and_optimizer(self) -> None:
        return FSDPActorCore.offload_weight_and_optimizer(self)

    def run_inference(
        self,
        input_channel: Channel,
        output_channel: Channel,
        compute_ref_logprobs: bool,
        do_offload: bool = False,
    ) -> None:
        return FSDPActorCore.run_inference(
            self,
            input_channel,
            output_channel,
            compute_ref_logprobs,
            do_offload=do_offload,
        )

    @Worker.timer("training_step")
    def training_step(
        self, batch: DynamicActorBatch | dict[str, torch.Tensor] | BatchResizingIterator
    ) -> tuple[dict[str, torch.Tensor], float, list[float]]:
        return FSDPActorCore.training_step(self, batch)

    def run_training_pipeline(self, input_channel: Channel) -> tuple[dict, list]:
        return FSDPActorCore.run_training_pipeline(self, input_channel)

    @Worker.timer("run_training")
    def run_training(
        self, input_channel: Channel, do_offload=False
    ) -> tuple[dict, list]:
        return FSDPActorCore.run_training(self, input_channel, do_offload=do_offload)

    @Worker.timer("compute_advantages_and_returns")
    def compute_advantages_and_returns(self, batch: dict[str, torch.Tensor]):
        return FSDPActorCore.compute_advantages_and_returns(self, batch)
