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

from typing import Any, Optional

import torch
import torch.distributed
from megatron.core import parallel_state
from megatron.core.num_microbatches_calculator import get_num_microbatches
from megatron.training.training import unwrap_model
from omegaconf import DictConfig

import rlinf.algorithms  # noqa: F401
from rlinf.algorithms.loss_scales import (
    align_finalized_minibatch_scale,
    restore_source_dp_normalization,
)
from rlinf.algorithms.registry import (
    calculate_adv_and_returns,
    get_loss_scales,
    policy_loss,
)
from rlinf.algorithms.utils import (
    build_dynamic_advantage_kwargs,
    build_policy_loss_kwargs,
    kl_penalty,
)
from rlinf.data.schema.actor_batch import (
    DynamicActorBatch,
    partition_group_minibatches,
)
from rlinf.data.schema.reasoning_results import (
    DynamicRolloutResult,
    RolloutResult,
)
from rlinf.hybrid_engines.megatron.multimodal_inputs import build_ragged_model_inputs
from rlinf.hybrid_engines.megatron.utils import (
    align_next_token_scores,
    model_packs_inputs,
    postprocess_ragged_seqs,
    preprocess_ragged_seqs,
)
from rlinf.scheduler import Channel
from rlinf.utils.data_iter_utils import (
    get_iterator_k_split,
)
from rlinf.utils.distributed import (
    compute_rollout_metrics_dynamic,
    masked_normalization,
    vocab_parallel_entropy_and_log_probs,
    vocab_parallel_log_probs_from_logits,
)
from rlinf.utils.metric_utils import (
    compute_dp_staleness_metrics,
)
from rlinf.utils.multimodal import load_multimodal_processor
from rlinf.utils.placement import (
    ModelParallelComponentPlacement,
    PlacementMode,
)
from rlinf.utils.utils import (
    MicrobatchLossContext,
    clear_memory,
    configure_batch_sizes,
    cpu_dict,
    cpu_weight_swap,
    validate_valid_token_scale_cfg,
)
from rlinf.workers.actor.megatron_actor_worker import (
    MegatronActor,
)
from rlinf.workers.megatron_worker import DynamicMegatronBatchMixin
from rlinf.workers.rollout.session_server.assembly import receive_rollout_result


class MAMegatronActor(DynamicMegatronBatchMixin, MegatronActor):
    """The class for running the actor training using Megatron."""

    def __init__(
        self, cfg: DictConfig, placement: ModelParallelComponentPlacement, role="actor"
    ):
        super().__init__(cfg, placement)
        self._init_auto_scheduler(role)
        self._train_step_counter = 0
        # Set by run_training for the duration of get_step_batch and read by
        # _receive_rollout_result.
        self._payload_channels: Optional[list[Channel]] = None
        self._mm_processor: Any = None
        self._mm_image_cache: dict[Any, Any] = {}
        self.is_dynamic_rollout_batch = self.cfg.agentloop.is_dynamic_rollout_batch
        assert self.is_dynamic_rollout_batch
        self.placement = placement

        assert self.placement_mode in [
            PlacementMode.COLLOCATED,
            PlacementMode.DISAGGREGATED,
        ], (
            "Multi-agent actor supports only collocated or disaggregated "
            f"placement, got {self.placement_mode}"
        )
        loss_scales = self.cfg.algorithm.get("loss_scales", [])
        self.loss_scale_fns = get_loss_scales(loss_scales)
        self.pack_traj = self.cfg.actor.get("pack_traj", True)

    def _use_streaming_pipeline(
        self, placement: ModelParallelComponentPlacement
    ) -> bool:
        """MAMegatronActor gathers the full step batch instead of streaming chunks."""
        return False

    def _uses_critic_model(self) -> bool:
        """Whether a critic model supplies PPO targets for this actor."""
        return bool((self.cfg.get("critic") or {}).get("use_critic_model", False))

    def _preserve_row_mean(self) -> bool:
        """Keep per-row normalization when row-level or pack-traj scaling is active.

        ``pack_traj_batch`` injects per-turn ``masked_count_all / masked_counts[i]``
        factors intended for per-row ``masked_mean`` (matching static ``mbs=1``).
        Enabling ``use_valid_token_scale=True`` or ``critic.use_critic_model=True``
        resets folded ``loss_scales`` to uniform action-token weights instead.
        """
        if self.loss_scale_fns:
            return True
        if self._uses_critic_model():
            return False
        return bool(self.pack_traj)

    @staticmethod
    def _reject_multimodal_payload() -> None:
        raise NotImplementedError(
            "Multimodal SessionServer payloads and multi_modal_inputs require a "
            "Megatron-Bridge Qwen3VLModel; non-Bridge Megatron models are not "
            "supported (use MAFSDPActor or Megatron-Bridge VLM instead)."
        )

    def _supports_multimodal(self) -> bool:
        """Whether this Megatron actor supports multimodal payloads."""
        if not self.mbridge:
            return False
        if self.model:
            return model_packs_inputs(self.model[0])
        return True

    def _get_mm_processor(self) -> Any:
        """Lazily load the HuggingFace processor when a multimodal payload arrives."""
        if not self._supports_multimodal():
            self._reject_multimodal_payload()
        if self._mm_processor is None:
            self._mm_processor = load_multimodal_processor(self.cfg)
        return self._mm_processor

    def _receive_rollout_result(
        self, channel: Channel
    ) -> RolloutResult | DynamicRolloutResult:
        """Fetch one rollout result, assembling delivered groups.

        Overrides DynamicMegatronBatchMixin._receive_rollout_result, which
        is a plain channel.get(). When the session server is enabled, the
        rollout buffer puts a GroupDelivery on the channel instead of the
        group's data; it is assembled here, before get_step_batch balances
        the groups across data-parallel ranks and broadcasts them to the
        model-parallel ranks.
        """
        result = receive_rollout_result(
            channel,
            self._payload_channels,
            self.cfg,
            processor_factory=self._get_mm_processor,
            image_cache=self._mm_image_cache,
        )
        if (
            isinstance(result, DynamicRolloutResult)
            and result.multi_modal_inputs is not None
            and any(item is not None for item in result.multi_modal_inputs)
            and not self._supports_multimodal()
        ):
            self._reject_multimodal_payload()
        return result

    def _restore_source_normalization(
        self, batch: DynamicActorBatch, scale_context: dict
    ) -> None:
        """Retain the original source-DP loss weights after early redistribution."""
        restore_source_dp_normalization(
            batch,
            scale_context,
            parallel_state.get_data_parallel_group(),
            self.torch_platform.current_device(),
        )

    def get_forward_step_func(self, loss_ctx: Optional[MicrobatchLossContext] = None):
        """Acquire the forward step function for the model."""

        def forward_output_and_loss_func(dataloader_iter, model):
            batch = next(dataloader_iter)

            rows = [
                row.to(self.torch_platform.current_device())
                for row in batch["input_ids"]
            ]
            lengths = [len(row) for row in rows]
            labels = [torch.cat((row[1:], row.new_zeros(1))) for row in rows]
            label, _ = preprocess_ragged_seqs(labels)
            label_mask, _ = preprocess_ragged_seqs(
                [torch.arange(n, device=rows[0].device) < n - 1 for n in lengths]
            )
            module = unwrap_model(model)
            model_inputs = build_ragged_model_inputs(batch, module, rows)
            packed_params = model_inputs["packed_seq_params"]

            def logits_processor(logits, label, label_mask):
                assert logits.shape[:2] == label.shape[:2]
                assert label.shape == label_mask.shape

                if self.calculate_entropy:
                    entropy, log_probs = vocab_parallel_entropy_and_log_probs(
                        logits,
                        label,
                        calculate_entropy_loss=self.calculate_entropy_loss,
                    )
                    log_probs = log_probs.masked_fill(~label_mask, 0.0)
                    ret = {"log_probs": log_probs, "entropy": entropy}
                else:
                    log_probs = vocab_parallel_log_probs_from_logits(logits, label)
                    log_probs = log_probs.masked_fill(~label_mask, 0.0)
                    ret = {"log_probs": log_probs}

                return ret

            logits_processor_args = {"label": label, "label_mask": label_mask}

            train_mtp = self.return_loss and self.trains_mtp
            mtp_mask = None
            if train_mtp:
                response_rows = [
                    mask.to(device=rows[0].device, dtype=torch.float32)
                    for mask in batch["response_mask"]
                ]
                mtp_mask, _ = preprocess_ragged_seqs(
                    [torch.cat((mask[1:], mask.new_zeros(1))) for mask in response_rows]
                )
            output = self.custom_forward(
                model,
                **model_inputs,
                sequence_parallel=self.transformer_config.sequence_parallel,
                logits_processor=logits_processor,
                logits_processor_args=logits_processor_args,
                mtp_labels=label if train_mtp else None,
                mtp_loss_mask=mtp_mask,
                temperature=self.cfg.algorithm.sampling_params.temperature,
                lm_head_chunk_size=self.lm_head_chunk_size,
                calculate_entropy=(
                    self.calculate_entropy if self.lm_head_chunk_size else False
                ),
            )

            if module.post_process:
                output_rows = {
                    key: postprocess_ragged_seqs(value, packed_params, lengths)
                    for key, value in output.items()
                }
                if not self.return_loss:
                    logprob_rows = [
                        align_next_token_scores(row).detach().cpu()
                        for row in output_rows["log_probs"]
                    ]
                    # Megatron inspects the tensor device before collecting non-loss data.
                    return (
                        output["log_probs"],
                        lambda output, non_loss_data=True: logprob_rows,
                    )
                width = self.cfg.actor.model.encoder_seq_length
                output = DynamicRolloutResult.materialize_actor_batch(
                    output_rows, width, 0, rows[0].device
                )
                batch = DynamicRolloutResult.materialize_actor_batch(
                    {
                        key: batch[key]
                        for key in (
                            "advantages",
                            "loss_scales",
                            "response_mask",
                            "rollout_logprobs",
                            "recomputed_logprobs",
                            "ref_logprobs",
                        )
                        if key in batch
                    },
                    width,
                    self.tokenizer.eos_token_id,
                    rows[0].device,
                )

            if not self.return_loss:

                def id_func(output, non_loss_data=True):
                    return output

                return output, id_func

            def loss_func(output):
                curr_logprobs = align_next_token_scores(output["log_probs"])

                advantages = batch["advantages"]
                advantages *= batch["loss_scales"]
                # Prefer recomputed_logprobs, fallback to rollout_logprobs.
                recomputed_logprobs = batch.get("recomputed_logprobs")
                rollout_logprobs = batch.get("rollout_logprobs")
                if self.cfg.algorithm.get("importance_sampling_fix", False) and (
                    recomputed_logprobs is None or rollout_logprobs is None
                ):
                    raise ValueError(
                        "importance_sampling_fix=True requires both "
                        "rollout_logprobs and recomputed_logprobs."
                    )
                old_logprobs = (
                    recomputed_logprobs
                    if recomputed_logprobs is not None
                    else rollout_logprobs
                )
                ref_logprobs = None
                if "ref_logprobs" in batch:
                    ref_logprobs = batch["ref_logprobs"]

                mask = batch["response_mask"]
                loss_agg_func = (
                    loss_ctx.agg_func if loss_ctx is not None else self.loss_agg_func
                )

                loss, metrics_data = policy_loss(
                    **build_policy_loss_kwargs(
                        task_type=self.cfg.runner.task_type,
                        algorithm_cfg=self.cfg.algorithm,
                        loss_agg_func=loss_agg_func,
                        logprobs=curr_logprobs,
                        old_logprobs=old_logprobs,
                        advantages=advantages,
                        loss_mask=mask,
                        clip_ratio_low=self.clip_ratio_low,
                        clip_ratio_high=self.clip_ratio_high,
                        clip_ratio_c=self.clip_ratio_c,
                        ref_logprobs=ref_logprobs,
                        rollout_logprobs=batch.get("rollout_logprobs"),
                    )
                )

                entropy_loss = torch.zeros(1, device=loss.device)
                if self.calculate_entropy:
                    entropy = align_next_token_scores(output["entropy"])
                    entropy_loss = loss_agg_func(entropy, mask)
                    if self.calculate_entropy_loss:
                        loss = loss - self.cfg.algorithm.entropy_bonus * entropy_loss

                kl_loss = torch.tensor(0.0, device=loss.device)
                if self.kl_beta > 0 and ref_logprobs is not None:
                    kld = kl_penalty(curr_logprobs, ref_logprobs, self.kl_penalty_type)
                    kl_loss = loss_agg_func(kld * batch["loss_scales"], mask)
                    loss = loss + kl_loss * self.kl_beta

                loss = self._apply_early_stop_imp_ratio(loss, metrics_data, mask)

                metrics_data.update(
                    {
                        "actor/entropy_loss": entropy_loss.detach(),
                        "actor/kl_loss": kl_loss.detach(),
                    }
                )
                loss = self._apply_microbatch_loss_scale(
                    loss, metrics_data, mask, loss_ctx
                )
                metrics_data["actor/final_loss"] = loss.detach()

                self._reduce_microbatch_metrics(metrics_data, mask, loss_ctx)

                return loss, metrics_data

            return output, loss_func

        return forward_output_and_loss_func

    def run_training(
        self,
        input_channel: Channel,
        version: Optional[int] = None,
        payload_channels: Optional[list[Channel]] = None,
    ):
        """Run the training loop for the actor.

        Args:
            input_channel: The channel to read rollout results from.
            version: Weight version the actor had loaded at step start, used
                for staleness statistics; None skips them (synchronous
                training passes no version).
            payload_channels: The payload channels for groups delivered as
                payload refs instead of inline results; held for the
                duration of fetching this step's batch.
        """
        self._payload_channels = payload_channels
        try:
            batch, rollout_results = self.get_step_batch(input_channel)
        finally:
            self._payload_channels = None
        need_ref_logprobs = (
            self.kl_beta > 0 or self.cfg.algorithm.get("reinpp_kl_beta", 0.0) > 0
        ) and "ref_logprobs" not in batch
        if (
            self.cfg.algorithm.get("recompute_logprobs", False)
            and "recomputed_logprobs" not in batch
        ):
            # In-place weights-only dynamic-batch recomputation before grad and
            # optimizer offload/onload so peak GPU memory stays bounded and
            # multimodal inputs need not be re-serialized over a separate RPC.
            if self.is_running:
                with self.device_lock:
                    self.onload_model_weights_and_grad(load_grad=False)
            infer_keys = (
                "input_ids",
                "attention_mask",
                "position_ids",
                "response_mask",
                "prompt_lengths",
                "response_lengths",
                "multi_modal_inputs",
            )
            infer_batch = {key: batch[key] for key in infer_keys if key in batch}
            with self.worker_timer("run_training"):
                batch["recomputed_logprobs"] = self.inference_step(infer_batch)
                if need_ref_logprobs:
                    assert self.ref_policy_state_dict is not None, (
                        "ref_policy_state_dict must be set to compute ref_logprobs"
                    )
                    with cpu_weight_swap(
                        self.model[0],
                        self.ref_policy_state_dict,
                        self.offload_model_buffer,
                    ):
                        batch["ref_logprobs"] = self.inference_step(infer_batch)
            clear_memory()
        fixed_ppo_targets = self._uses_critic_model()
        assert "recomputed_logprobs" in batch or "rollout_logprobs" in batch
        batch = self.compute_advantages_and_returns(batch)
        batch["loss_scales"] = [
            mask.to(dtype=torch.float32) for mask in batch["response_mask"]
        ]
        # Advantage normalization
        if self.cfg.algorithm.normalize_advantages and not fixed_ppo_targets:
            assert False, "not implemented in multi-agent"
            mask = batch["response_mask"][:, -self.response_len :]
            batch["advantages"] = masked_normalization(
                batch["advantages"],
                mask,
                group=parallel_state.get_data_parallel_group(),
            )

        # metrics
        rollout_metrics_group = self.get_rollout_metrics_group(batch)
        rollout_metrics = self._compute_rollout_metrics(batch, rollout_metrics_group)
        staleness_metrics = compute_dp_staleness_metrics(
            rollout_results, version, rollout_metrics_group
        )
        del rollout_results
        if staleness_metrics is not None:
            if rollout_metrics is None:
                rollout_metrics = {}
            rollout_metrics.update(staleness_metrics)

        # pack traj
        scale_context = {
            "folding_scale": [],
            "enable_scale_of_group": False,
            "actor_global_batch_size": (
                self.cfg.data.rollout_batch_size
                * self.cfg.algorithm.get("group_size", 1)
                / self.cfg.algorithm.n_minibatches
            ),
            "data_parallel_world_size": parallel_state.get_data_parallel_world_size(),
        }
        use_valid_token_scale = validate_valid_token_scale_cfg(self.cfg.algorithm)
        if fixed_ppo_targets and self.loss_scale_fns:
            raise ValueError(
                "critic.use_critic_model=True cannot be combined with "
                f"non-empty algorithm.loss_scales={self.cfg.algorithm.get('loss_scales')!r}."
            )
        for loss_scale_fn in self.loss_scale_fns:
            batch = loss_scale_fn(scale_context, batch)
        if self.pack_traj:
            batch = DynamicRolloutResult.pack_traj_batch(scale_context, batch)
            if fixed_ppo_targets or use_valid_token_scale:
                # Uniform token-weighted objectives weight action tokens equally across folded turns.
                batch["loss_scales"] = [mask.float() for mask in batch["response_mask"]]
        idx_to_traj = list(batch.get("idx_to_traj", []))
        group_size = int(self.cfg.algorithm.get("group_size", 1))
        dp_world_size = parallel_state.get_data_parallel_world_size()
        dp_group = parallel_state.get_data_parallel_group()
        use_group_split = (
            self.num_train_steps > 1
            and len(idx_to_traj) == len(batch["input_ids"])
            and len({int(t) // max(group_size, 1) for t in idx_to_traj})
            >= self.num_train_steps
        )
        if (
            dp_group is not None
            and torch.distributed.is_initialized()
            and dp_world_size > 1
        ):
            agree = torch.tensor(
                1 if use_group_split else 0,
                dtype=torch.int32,
                device=self.torch_platform.current_device(),
            )
            torch.distributed.all_reduce(
                agree, op=torch.distributed.ReduceOp.MIN, group=dp_group
            )
            use_group_split = bool(agree.item())

        if not use_group_split:
            self._restore_source_normalization(batch, scale_context)
        for key in list(batch.keys()):
            if key == "idx_to_traj" or key.startswith("extra:"):
                batch.pop(key, None)

        # Must be called after batch is retrieved, which is when rollout has stopped
        # Otherwise, loading model might cause OOM
        self._load_weight_and_optimizer()
        self._training_setup()

        if use_group_split:
            dp_rank = parallel_state.get_data_parallel_rank()
            step_seed = (
                int(self.cfg.actor.seed)
                + int(version if version is not None else self._train_step_counter)
                * 1009
                + dp_rank
            )
            self._train_step_counter += 1
            global_batches, mb_traj_counts = partition_group_minibatches(
                batch,
                idx_to_traj=idx_to_traj,
                group_size=group_size,
                num_splits=self.num_train_steps,
                shuffle=self.cfg.algorithm.get("shuffle_rollout", True),
                shuffle_seed=step_seed,
                micro_batch_size=self.role_cfg.micro_batch_size,
                dp_group=dp_group,
                device=self.torch_platform.current_device(),
                min_row_len=self._dummy_row_len(),
                return_traj_counts=True,
            )
            if not use_valid_token_scale:
                global_batches = [
                    align_finalized_minibatch_scale(
                        gb,
                        real_local_trajs=real_cnt,
                        scale_context=scale_context,
                        dp_group=dp_group,
                        device=self.torch_platform.current_device(),
                    )
                    for gb, real_cnt in zip(global_batches, mb_traj_counts, strict=True)
                ]
        else:
            batch = self._pad_ragged_rows(batch)
            global_batches = get_iterator_k_split(
                batch,
                num_splits=self.num_train_steps,
                shuffle=self.cfg.algorithm.get("shuffle_rollout", True),
                shuffle_seed=self.cfg.actor.seed,
            )

        if self.use_profiler:
            self.profiler.init_fwd_bwd_schedule(self.cfg.algorithm.n_minibatches)

        # Global batch iterations
        with self.worker_timer("run_training"):
            training_metrics_list = []
            for idx, global_batch in enumerate(global_batches):
                assert len(global_batch["input_ids"]) > 0, (
                    "Dynamic DP load balancing must produce nonempty actor minibatches."
                )
                global_batch_size_per_dp = len(global_batch["input_ids"])
                dp_size = parallel_state.get_data_parallel_world_size()
                configure_batch_sizes(
                    rank=torch.distributed.get_rank(),
                    mbs=self.cfg.actor.micro_batch_size,
                    gbs=global_batch_size_per_dp * dp_size,
                    dp=dp_size,
                )
                num_microbatches = get_num_microbatches()
                assert (
                    num_microbatches * self.cfg.actor.micro_batch_size
                    == global_batch_size_per_dp
                )
                training_metrics = self.training_step(global_batch)
                training_metrics_list.append(training_metrics)

        # Gather weights if overlap_param_gather before the next weight sync
        self._gather_weights_among_dp()

        if fixed_ppo_targets:
            clear_memory()

        return rollout_metrics, training_metrics_list

    def _compute_rollout_metrics(self, batch, rollout_metrics_compute_data_group):
        if rollout_metrics_compute_data_group is None:
            return None

        rollout_metrics, total_prompt_lengths, total_decode_lengths = (
            compute_rollout_metrics_dynamic(
                batch,
                self.cfg.data.max_prompt_length,
                self.response_len,
                rollout_metrics_compute_data_group,
            )
        )

        rollout_metrics = cpu_dict(rollout_metrics)

        if self.cfg.actor.get("calculate_flops", False):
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

    def run_inference(
        self,
        input_channel: Channel,
        output_channel: Channel,
        compute_ref_logprobs: bool,
    ):
        """
        Compute prev/ref logprobs using the actor Model's forward.
        Override to handle DynamicRolloutResult which has different structure.
        Args:
            input_channel: The input channel to read from.
            output_channel: The output channel to send results to.
            compute_ref_logprobs: Whether to compute reference logprobs.
        """
        batch, results = self.get_step_batch(input_channel)
        self._load_weight_and_optimizer()
        with self.worker_timer():
            probabilities = self.inference_step(batch)
            reference = None
            if compute_ref_logprobs:
                assert self.ref_policy_state_dict is not None, (
                    "ref_policy_state_dict must be set to compute ref_logprobs"
                )
                with cpu_weight_swap(self.model[0], self.ref_policy_state_dict):
                    reference = self.inference_step(batch)
        offset = 0
        for result in results:
            end = offset + result.num_sequence
            result.recomputed_logprobs = probabilities[offset:end]
            if reference is not None:
                result.ref_logprobs = reference[offset:end]
            self.put_result(result, output_channel)
            offset = end
        self.scheduler_offload_sync()

    # Advantages and returns
    def compute_advantages_and_returns(
        self, batch: DynamicActorBatch
    ) -> DynamicActorBatch:
        """Compute the advantages and returns.

        Args:
            batch: Real-length token rows and per-sequence metadata.
        """
        if self._uses_critic_model():
            assert batch.get("advantages") is not None, (
                "Critic-owned PPO advantages are missing from the actor batch."
            )
            return batch
        with self.worker_timer():
            if batch.get("advantages") is None:
                advantages, _ = calculate_adv_and_returns(
                    **build_dynamic_advantage_kwargs(
                        batch,
                        self.cfg.algorithm,
                        task_type=self.cfg.runner.task_type,
                        device=self.torch_platform.current_device(),
                        kl_beta=self.cfg.algorithm.get("reinpp_kl_beta", 0.0),
                        kl_penalty_type=self.kl_penalty_type,
                        sequence_length=self.cfg.actor.model.encoder_seq_length,
                    )
                )
                batch["advantages"] = [row.cpu() for row in advantages]
        return batch
