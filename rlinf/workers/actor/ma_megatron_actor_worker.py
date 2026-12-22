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

from contextlib import nullcontext
from dataclasses import replace
from typing import Optional

import torch
import torch.distributed
from megatron.core import parallel_state
from megatron.core.num_microbatches_calculator import get_num_microbatches
from megatron.training.training import unwrap_model
from megatron.training.utils import average_losses_across_data_parallel_group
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
    compute_tis_icepop_correction,
    kl_penalty,
)
from rlinf.data.schema.actor_batch import (
    DynamicActorBatch,
)
from rlinf.data.schema.reasoning_results import (
    DynamicRolloutResult,
    GroupDelivery,
    RolloutResult,
)
from rlinf.hybrid_engines.megatron.utils import (
    align_next_token_scores,
    output_layer_positions,
    postprocess_ragged_seqs,
    prepare_ragged_model_inputs,
    preprocess_ragged_seqs,
    supports_fp32_output,
)
from rlinf.scheduler import Channel
from rlinf.utils.data_iter_utils import (
    get_iterator_k_split,
)
from rlinf.utils.distributed import (
    DynamicDPBalancePlan,
    balance_dynamic_actor_batch,
    compute_rollout_metrics_dynamic,
    masked_normalization,
    unbalance_dynamic_row_tensors,
    vocab_parallel_entropy_and_log_probs,
    vocab_parallel_log_probs_from_logits,
)
from rlinf.utils.metric_utils import (
    ACTOR_DIAG_TOKEN_WEIGHTED_KEYS,
    ACTOR_TOKEN_WEIGHT_KEY_MAP,
    ACTOR_WEIGHT_DIAG_STAT_TOKENS_KEY,
    ACTOR_WEIGHT_EFFECTIVE_TOKENS_KEY,
    ACTOR_WEIGHT_RAW_TOKENS_KEY,
    CRITIC_EXPLAINED_VARIANCE_STAT_KEYS,
    VersionedTrajectoryRecord,
    compute_staleness_metrics,
)
from rlinf.utils.placement import (
    ModelParallelComponentPlacement,
    PlacementMode,
)
from rlinf.utils.utils import (
    clear_memory,
    configure_batch_sizes,
    cpu_dict,
    cpu_weight_swap,
    masked_mean,
    row_masked_mean_with_denom,
)
from rlinf.workers.actor.megatron_actor_worker import (
    MegatronActor,
)
from rlinf.workers.megatron_worker import DynamicMegatronBatchMixin
from rlinf.workers.rollout.session_server.assembly import (
    assemble_deliveries,
    assemble_delivery,
)

_RESPONSE_LOGPROB_CHUNK_SIZE = 256


class MAMegatronActor(DynamicMegatronBatchMixin, MegatronActor):
    """The class for running the actor training using Megatron."""

    # MAMegatronActor balances rows by FLOP cost directly before each GPU pass,
    # avoiding a redundant cross-DP multimodal group serialization in get_step_batch.
    _balance_groups_in_get_step_batch: bool = False

    def __init__(
        self, cfg: DictConfig, placement: ModelParallelComponentPlacement, role="actor"
    ):
        super().__init__(cfg, placement)
        self.response_only_logits = cfg.actor.get("response_only_logits", False)
        self._init_auto_scheduler(role)
        # Set by run_training for the duration of a training call and read
        # by _assemble_delivery.
        self._payload_channels: Optional[list[Channel]] = None
        self.is_dynamic_rollout_batch = self.cfg.agentloop.is_dynamic_rollout_batch
        assert self.is_dynamic_rollout_batch
        self.placement = placement

        assert self.placement_mode in [
            PlacementMode.COLLOCATED,
            PlacementMode.DISAGGREGATED,
            PlacementMode.HYBRID,
        ], (
            "Multi-agent actor supports collocated, disaggregated, and hybrid "
            f"placement, got {self.placement_mode}"
        )
        loss_scales = self.cfg.algorithm.get("loss_scales", [])
        self.loss_scale_fns = get_loss_scales(loss_scales)
        self.pack_traj = self.cfg.actor.get("pack_traj", True)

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
        result = channel.get()
        if isinstance(result, GroupDelivery):
            result = self._assemble_delivery(result)
        return result

    def _receive_rollout_results(
        self, channel: Channel, count: int
    ) -> list[RolloutResult | DynamicRolloutResult]:
        """Fetch ``count`` rollout results, pipelining async payload fetches."""
        items = [channel.get() for _ in range(count)]
        delivery_indices = [
            idx for idx, item in enumerate(items) if isinstance(item, GroupDelivery)
        ]
        if len(delivery_indices) <= 1 or "_assemble_delivery" in self.__dict__:
            return [
                self._assemble_delivery(item)
                if isinstance(item, GroupDelivery)
                else item
                for item in items
            ]
        assembled = assemble_deliveries(
            [items[idx] for idx in delivery_indices],
            self._payload_channels,
            self.cfg,
        )
        for idx, result in zip(delivery_indices, assembled, strict=True):
            items[idx] = result
        return items

    def _assemble_delivery(self, delivery: GroupDelivery) -> DynamicRolloutResult:
        """Fetch, assemble, and verify/fold one delivered group via assembly.py."""
        return assemble_delivery(delivery, self._payload_channels, self.cfg)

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

    def _score_packed_tokens(
        self,
        model,
        module,
        model_inputs,
        label,
        label_mask,
        *,
        mtp_labels=None,
        mtp_loss_mask=None,
    ):
        """Project packed tokens and return scores in their original positions."""
        temperature = self.cfg.algorithm.sampling_params.temperature
        response_only = getattr(self, "response_only_logits", False)
        calculate_entropy = getattr(self, "calculate_entropy", False)
        positions = None
        projection = nullcontext()
        if response_only and module.post_process:
            positions = label_mask[0].nonzero(as_tuple=True)[0]
            if positions.numel() == 0:
                positions = positions.new_zeros(1)
            projection = output_layer_positions(module, positions)

        actor_cfg = self.cfg.get("actor") if hasattr(self.cfg, "get") else None
        chunk_size = actor_cfg.get("logprob_chunk_size", 0) if actor_cfg else 0
        scale_in_softmax = response_only and not calculate_entropy

        def process_logits(logits, label, label_mask):
            assert logits.shape[:2] == label.shape == label_mask.shape
            if calculate_entropy:
                entropy, log_probs = vocab_parallel_entropy_and_log_probs(
                    logits, label, calculate_entropy_loss=self.calculate_entropy_loss
                )
                output = {"entropy": entropy}
            else:
                log_probs = vocab_parallel_log_probs_from_logits(
                    logits,
                    label,
                    chunk_size=chunk_size
                    or (_RESPONSE_LOGPROB_CHUNK_SIZE if scale_in_softmax else 0),
                    temperature=temperature if scale_in_softmax else 1.0,
                )
                output = {}
            output["log_probs"] = log_probs.masked_fill(~label_mask, 0.0)
            return output

        with projection:
            output = self.custom_forward(
                model,
                **model_inputs,
                sequence_parallel=self.transformer_config.sequence_parallel,
                logits_processor=process_logits,
                logits_processor_args={
                    "label": label if positions is None else label[:, positions],
                    "label_mask": label_mask
                    if positions is None
                    else label_mask[:, positions],
                },
                mtp_labels=mtp_labels,
                mtp_loss_mask=mtp_loss_mask,
                temperature=1.0 if scale_in_softmax else temperature,
                **(
                    {"fp32_output": False}
                    if scale_in_softmax and supports_fp32_output(model)
                    else {}
                ),
            )
        if positions is None:
            return output
        return {
            key: value.new_zeros(label.shape).index_copy(1, positions, value)
            for key, value in output.items()
        }

    def get_forward_step_func(self):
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
            module = unwrap_model(model)
            if "multi_modal_inputs" in batch:
                input_ids, packed_params = preprocess_ragged_seqs(rows)
                position_ids, _ = preprocess_ragged_seqs(
                    [torch.arange(n, device=input_ids.device) for n in lengths]
                )
                inputs_ctx = self.ragged_model_inputs(
                    batch, module, input_ids, position_ids, packed_params
                )
            else:
                input_ids, attention_mask, position_ids, packed_params = (
                    prepare_ragged_model_inputs(rows, model)
                )
                inputs_ctx = nullcontext(
                    {
                        "input_ids": input_ids,
                        "attention_mask": attention_mask,
                        "position_ids": position_ids,
                        "packed_seq_params": packed_params,
                    }
                )
            if getattr(self, "response_only_logits", False):
                # Shift in each trajectory before the packing step inserts TP padding.
                masks = [
                    torch.cat((mask[1:], mask.new_zeros(1))).to(input_ids.device)
                    for mask in batch["response_mask"]
                ]
            else:
                masks = [
                    torch.arange(n, device=input_ids.device) < n - 1 for n in lengths
                ]
            label_mask, _ = preprocess_ragged_seqs(masks)
            train_mtp = self.return_loss and getattr(self, "trains_mtp", False)
            mtp_mask = None
            if train_mtp:
                response_rows = [
                    mask.to(device=rows[0].device, dtype=torch.float32)
                    for mask in batch["response_mask"]
                ]
                mtp_mask, _ = preprocess_ragged_seqs(
                    [torch.cat((mask[1:], mask.new_zeros(1))) for mask in response_rows]
                )
            with inputs_ctx as model_inputs:
                output = MAMegatronActor._score_packed_tokens(
                    self,
                    model,
                    module,
                    model_inputs,
                    label,
                    label_mask,
                    mtp_labels=label if train_mtp else None,
                    mtp_loss_mask=mtp_mask,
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
                materialize_keys = (
                    "advantages",
                    "loss_scales",
                    "response_mask",
                    "rollout_logprobs",
                    "recomputed_logprobs",
                    "ref_logprobs",
                )
                width = max(
                    max(lengths, default=0),
                    *(
                        max((int(row.shape[-1]) for row in batch[key]), default=0)
                        for key in materialize_keys
                        if key in batch and isinstance(batch[key], list)
                    ),
                )
                output = DynamicRolloutResult.materialize_actor_batch(
                    output_rows, width, 0, input_ids.device
                )
                batch = DynamicRolloutResult.materialize_actor_batch(
                    {key: batch[key] for key in materialize_keys if key in batch},
                    width,
                    self.tokenizer.eos_token_id,
                    input_ids.device,
                )

            if not self.return_loss:

                def id_func(output, non_loss_data=True):
                    return output

                return output, id_func

            def loss_func(output):
                curr_logprobs = align_next_token_scores(output["log_probs"])

                advantages = batch["advantages"]
                advantages *= batch["loss_scales"]
                # Prefer recomputed_logprobs, reusing curr_logprobs.detach() on
                # minibatch 0 when deferred recomputation is active, else
                # fallback to rollout_logprobs.
                reuse_curr = bool(getattr(self, "_reuse_curr_logprobs_as_old", False))
                old_logprobs = batch.get("recomputed_logprobs")
                if old_logprobs is None and reuse_curr:
                    old_logprobs = curr_logprobs.detach()
                has_recomputed = "recomputed_logprobs" in batch or reuse_curr
                if old_logprobs is None:
                    old_logprobs = batch["rollout_logprobs"]
                ref_logprobs = None
                if "ref_logprobs" in batch:
                    ref_logprobs = batch["ref_logprobs"]

                raw_mask = batch["response_mask"]
                mask = raw_mask
                correction_metrics = {}
                if self.cfg.algorithm.get("importance_sampling_fix", False):
                    if not has_recomputed or "rollout_logprobs" not in batch:
                        raise ValueError(
                            "Importance sampling requires both recomputed_logprobs "
                            "and rollout_logprobs"
                        )
                    clip = self.cfg.algorithm.importance_sampling_clip
                    mask_low = self.cfg.algorithm.get(
                        "importance_sampling_mask_low", None
                    )
                    mask_high = self.cfg.algorithm.get(
                        "importance_sampling_mask_high", None
                    )
                    advantages, mask, weights, raw_log_ratio, in_band = (
                        compute_tis_icepop_correction(
                            advantages,
                            old_logprobs,
                            batch["rollout_logprobs"],
                            raw_mask,
                            clip,
                            mask_low=mask_low,
                            mask_high=mask_high,
                        )
                    )
                    correction_metrics = {
                        "actor/recomputed_logprob_abs_diff": masked_mean(
                            raw_log_ratio.abs(), raw_mask
                        ),
                        "actor/behav_approx_kl": -masked_mean(raw_log_ratio, raw_mask),
                        "actor/importance_sampling_weight": masked_mean(weights, mask),
                        "actor/importance_sampling_clip_fraction": masked_mean(
                            (weights > clip).float(), raw_mask
                        ),
                        "actor/importance_sampling_masked_fraction": masked_mean(
                            (~in_band).float(), raw_mask
                        ),
                    }

                configured_scales = self.cfg.algorithm.get("loss_scales") or ()
                use_row_pre_filter_denom = not self.cfg.algorithm.get(
                    "use_valid_token_scale", False
                ) and (
                    "turn_level" in configured_scales
                    or (
                        self.cfg.algorithm.get("importance_sampling_fix", False)
                        and raw_mask.shape[0] == 1
                    )
                )
                denom_mask = raw_mask if use_row_pre_filter_denom else None

                loss, metrics_data = policy_loss(
                    task_type=self.cfg.runner.task_type,
                    loss_type=self.cfg.algorithm.loss_type,
                    loss_agg_func=self.loss_agg_func,
                    logprobs=curr_logprobs,
                    old_logprobs=old_logprobs,
                    advantages=advantages,
                    clip_ratio_c=self.clip_ratio_c,
                    clip_ratio_low=self.clip_ratio_low,
                    clip_ratio_high=self.clip_ratio_high,
                    loss_mask=mask,
                    denom_mask=denom_mask,
                    clip_log_ratio_min=self.cfg.algorithm.get(
                        "clip_log_ratio_min", None
                    ),
                    clip_log_ratio_max=self.cfg.algorithm.get(
                        "clip_log_ratio_max", None
                    ),
                    fast_path_zero_loss_mask=True,
                )

                entropy_loss = torch.zeros(1, device=loss.device)
                if self.calculate_entropy:
                    entropy = align_next_token_scores(output["entropy"])
                    entropy_loss = self.loss_agg_func(entropy, mask=mask)
                    if self.calculate_entropy_loss:
                        loss = loss - self.cfg.algorithm.entropy_bonus * entropy_loss

                kl_loss = torch.tensor(0.0, device=self.torch_platform.current_device())
                if self.kl_beta > 0 and ref_logprobs is not None:
                    kld = kl_penalty(curr_logprobs, ref_logprobs, self.kl_penalty_type)
                    if denom_mask is not None:
                        kl_loss = row_masked_mean_with_denom(
                            kld * batch["loss_scales"], mask, denom_mask=denom_mask
                        )
                    else:
                        kl_loss = self.loss_agg_func(kld * batch["loss_scales"], mask)
                    loss = loss + kl_loss * self.kl_beta

                metrics_data.update(
                    {
                        **correction_metrics,
                        "actor/entropy_loss": entropy_loss.detach(),
                        "actor/kl_loss": kl_loss.detach(),
                    }
                )

                # Single packed SUM all_reduce across DP for all token-weighted
                # metrics so dummy/zero-mask rows never dilute ratios or IS stats.
                eff_mask_bool = mask.bool()
                if eff_mask_bool.shape != curr_logprobs.shape:
                    eff_mask_bool = torch.broadcast_to(
                        eff_mask_bool, curr_logprobs.shape
                    )
                raw_mask_bool = raw_mask.bool()
                if raw_mask_bool.shape != curr_logprobs.shape:
                    raw_mask_bool = torch.broadcast_to(
                        raw_mask_bool, curr_logprobs.shape
                    )
                local_weights: dict[str, torch.Tensor] = {
                    ACTOR_WEIGHT_EFFECTIVE_TOKENS_KEY: eff_mask_bool.sum().to(
                        device=loss.device, dtype=torch.float32
                    ),
                    ACTOR_WEIGHT_RAW_TOKENS_KEY: raw_mask_bool.sum().to(
                        device=loss.device, dtype=torch.float32
                    ),
                }
                if any(
                    k in metrics_data and metrics_data[k] is not None
                    for k in ACTOR_DIAG_TOKEN_WEIGHTED_KEYS
                ):
                    diag_mask_bool = eff_mask_bool & torch.isfinite(
                        curr_logprobs - old_logprobs
                    )
                    local_weights[ACTOR_WEIGHT_DIAG_STAT_TOKENS_KEY] = (
                        diag_mask_bool.sum().to(device=loss.device, dtype=torch.float32)
                    )

                weighted_keys = [
                    k
                    for k in sorted(metrics_data.keys())
                    if k in ACTOR_TOKEN_WEIGHT_KEY_MAP and metrics_data[k] is not None
                ]
                weight_keys_ordered = sorted(local_weights.keys())
                packed_terms: list[torch.Tensor] = []
                for k in weighted_keys:
                    val = (
                        torch.as_tensor(
                            metrics_data[k], device=loss.device, dtype=torch.float32
                        )
                        .detach()
                        .reshape(())
                    )
                    w_loc = local_weights[ACTOR_TOKEN_WEIGHT_KEY_MAP[k]]
                    packed_terms.append(
                        torch.where(w_loc > 0, val * w_loc, torch.zeros_like(w_loc))
                    )
                for wk in weight_keys_ordered:
                    packed_terms.append(local_weights[wk].reshape(()))

                dp_group = parallel_state.get_data_parallel_group()
                packed_vec = torch.stack(packed_terms)
                if dp_group is not None and torch.distributed.is_initialized():
                    torch.distributed.all_reduce(
                        packed_vec,
                        op=torch.distributed.ReduceOp.SUM,
                        group=dp_group,
                    )
                global_weights = {
                    wk: packed_vec[len(weighted_keys) + i]
                    for i, wk in enumerate(weight_keys_ordered)
                }
                for i, k in enumerate(weighted_keys):
                    w_tot = global_weights[ACTOR_TOKEN_WEIGHT_KEY_MAP[k]]
                    num_tot = packed_vec[i]
                    orig = metrics_data[k]
                    mean_val = torch.where(
                        w_tot > 0,
                        num_tot / w_tot.clamp_min(1.0),
                        torch.zeros_like(w_tot),
                    )
                    if torch.is_tensor(orig) and orig.ndim > 0:
                        mean_val = mean_val.reshape_as(orig)
                    metrics_data[k] = mean_val
                for wk, w_tot in global_weights.items():
                    metrics_data[wk] = w_tot

                # Early stopping uses exact DP effective-token-weighted ratio.
                _imp: torch.Tensor = metrics_data["actor/ratio"]
                if (
                    self.cfg.algorithm.early_stop_imp_ratio is not None
                    and _imp > self.cfg.algorithm.early_stop_imp_ratio
                ):
                    self.log_warning(
                        f"Current importance ratio {_imp.item():.4f} is larger "
                        f"than early stop threshold {self.cfg.algorithm.early_stop_imp_ratio}. Abandon this microbatch."
                    )
                    loss = loss * 0.0

                if self.cfg.algorithm.use_valid_token_scale:
                    loss_scale = (
                        mask.sum()
                        / self.global_valid_token.clamp_min(1)
                        * parallel_state.get_data_parallel_world_size(
                            with_context_parallel=True
                        )
                        * self.num_microbatches
                    )
                    loss *= loss_scale.item()
                elif (
                    getattr(self, "enable_dynamic_batch_size", False)
                    and getattr(self, "_active_minibatch_rows", 0) > 0
                ):
                    # Preserve exact per-row/trajectory Spec v2.0 weight under variable-size
                    # dynamic microbatches: cancels 1/B_mb inside row-mean and 1/num_microbatches
                    # inside Megatron so every logical trajectory keeps weight 1 / G_k.
                    loss = loss * (
                        float(mask.shape[0])
                        * float(self.num_microbatches)
                        / float(self._active_minibatch_rows)
                    )

                metrics_data["actor/final_loss"] = loss.detach()
                already_reduced = set(weighted_keys) | set(weight_keys_ordered)

                for k in sorted(metrics_data.keys()):
                    if k in already_reduced:
                        continue
                    v = metrics_data[k]
                    if v is None:
                        continue
                    if k in CRITIC_EXPLAINED_VARIANCE_STAT_KEYS:
                        v = v.detach().clone()
                        if dp_group is not None and torch.distributed.is_initialized():
                            torch.distributed.all_reduce(
                                v,
                                op=torch.distributed.ReduceOp.SUM,
                                group=dp_group,
                            )
                        metrics_data[k] = v
                    else:
                        metrics_data[k] = average_losses_across_data_parallel_group([v])

                return loss, metrics_data

            return output, loss_func

        return forward_output_and_loss_func

    def _setup_valid_token_scale(self, batch: Optional[DynamicActorBatch] = None):
        if batch is None:
            self.global_valid_token = (
                self.average_response_len
                * get_num_microbatches()
                * self.cfg.actor.micro_batch_size
            )
        else:
            loss_mask = batch["response_mask"]
            global_valid_token = (
                torch.stack([row.sum() for row in loss_mask])
                .sum()
                .to(self.torch_platform.current_device(), dtype=torch.float32)
            )
            torch.distributed.all_reduce(
                global_valid_token, group=parallel_state.get_data_parallel_group()
            )
            self.global_valid_token = global_valid_token
            return batch

    def prepare_step_batch(
        self,
        input_channel: Channel,
        payload_channels: Optional[list[Channel]] = None,
    ) -> None:
        """Fetch and assemble the step batch on CPU so it can overlap with rollout offload.

        Performs only channel I/O, multimodal payload assembly, and CPU Gloo
        broadcasts — zero GPU memory allocation. In-place logprob recomputation
        and advantage computation run later in :meth:`run_training` once the
        rollout engine has released GPU memory.
        """
        import time as _time

        _t0 = _time.perf_counter()
        self._payload_channels = payload_channels
        try:
            batch, rollout_results = self.get_step_batch(input_channel)
        finally:
            self._payload_channels = None
        self._prepared_step_batch = (
            batch,
            rollout_results,
            _time.perf_counter() - _t0,
        )

    def _can_defer_minibatch_recompute(self, batch: DynamicActorBatch) -> bool:
        """Return True when minibatch 0 can reuse training logprobs as old_logprobs.

        Valid when advantages do not consume ``recomputed_logprobs`` (GRPO with
        zero KL beta and no critic) and model dropout is zero so minibatch-0
        training forward before the first optimizer step is bit-identical to
        ``eval()`` ``no_grad`` recomputation.
        """
        if not (
            self.cfg.algorithm.get("recompute_logprobs", False)
            and "recomputed_logprobs" not in batch
            and "rollout_logprobs" in batch
        ):
            return False
        if self.cfg.critic.get("use_critic_model", False):
            return False
        if self.cfg.algorithm.get("adv_type", None) not in ("grpo", "grpo_dynamic"):
            return False
        if float(self.cfg.algorithm.get("reinpp_kl_beta", 0.0) or 0.0) != 0.0:
            return False
        actor_cfg = self.cfg.get("actor", None)
        model_cfg = actor_cfg.get("model", None) if actor_cfg is not None else None
        if model_cfg is None:
            return False
        if model_cfg.get("attention_dropout", None) != 0.0:
            return False
        if model_cfg.get("hidden_dropout", None) != 0.0:
            return False
        return True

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
                duration of this call, where _assemble_delivery reads them.
        """
        import time as _time

        _t_start = _time.perf_counter()
        prepared = getattr(self, "_prepared_step_batch", None)
        if prepared is not None:
            self._prepared_step_batch = None
            batch, rollout_results, _get_batch_s = prepared
            _t_got_batch = _time.perf_counter()
        else:
            self._payload_channels = payload_channels
            try:
                batch, rollout_results = self.get_step_batch(input_channel)
            finally:
                self._payload_channels = None
            _t_got_batch = _time.perf_counter()
            _get_batch_s = _t_got_batch - _t_start
        from rlinf.utils.image_replay import cleanup_replay_dirs, collect_replay_dirs

        step_replay_dirs = collect_replay_dirs(batch.get("multi_modal_inputs"))
        deferred_recompute = self._can_defer_minibatch_recompute(batch)
        _infer_keys = (
            "input_ids",
            "attention_mask",
            "position_ids",
            "response_mask",
            "prompt_lengths",
            "response_lengths",
            "multi_modal_inputs",
        )
        _t_recompute_start = _time.perf_counter()
        if (
            not deferred_recompute
            and self.cfg.algorithm.get("recompute_logprobs", False)
            and "recomputed_logprobs" not in batch
        ):
            # Collocated async in-place weights-only logprob recomputation:
            # runs before grad_data/optimizer onload so peak VRAM stays bounded
            # and avoids re-serializing multimodal inputs over a separate RPC.
            if self.is_running:
                with self.device_lock:
                    self.onload_model_weights_and_grad(load_grad=False)
            infer_batch = {key: batch[key] for key in _infer_keys if key in batch}
            dp_group_infer = (
                parallel_state.get_data_parallel_group()
                if torch.distributed.is_initialized()
                else None
            )
            dp_size_infer = (
                parallel_state.get_data_parallel_world_size()
                if dp_group_infer is not None
                else 1
            )
            recompute_plan = None
            if (
                getattr(self, "enable_dp_load_balance", False)
                and dp_size_infer > 1
                and dp_group_infer is not None
            ):
                infer_div = (
                    1
                    if self.enable_dynamic_batch_size
                    else max(
                        1, int(getattr(self, "logprob_forward_micro_batch_size", 1))
                    )
                )
                infer_batch, recompute_plan = self._balance_batch_across_dp(
                    infer_batch,
                    dp_group_infer,
                    equal_size=True,
                    divisor=infer_div,
                    pad_rows=True,
                )
            with self.worker_timer():
                recomputed = self.inference_step(infer_batch)
            if recompute_plan is not None:
                dp_rank_infer = torch.distributed.get_rank(dp_group_infer)
                recomputed = recomputed[: len(recompute_plan.partitions[dp_rank_infer])]
                recomputed = self._unbalance_row_outputs_across_dp(
                    recomputed, recompute_plan, dp_group_infer
                )
            batch["recomputed_logprobs"] = recomputed
            clear_memory()
        _t_recompute_end = _time.perf_counter()
        _recompute_s = _t_recompute_end - _t_recompute_start
        fixed_ppo_targets = self.cfg.critic.get("use_critic_model", False)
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
        staleness_metrics = self._compute_staleness_metrics(
            rollout_results, version, rollout_metrics_group
        )
        if staleness_metrics is not None:
            if rollout_metrics is None:
                rollout_metrics = {}
            rollout_metrics.update(staleness_metrics)

        # pack traj
        dp_world_size = parallel_state.get_data_parallel_world_size()
        # Use full-step trajectory count (rollout_batch_size * group_size) so
        # Megatron's per-minibatch average over S_pad / n_minibatches microbatches
        # does not introduce an unintended extra factor of n_minibatches.
        scale_context = {
            "folding_scale": [],
            "enable_scale_of_group": False,
            "actor_global_batch_size": (
                self.cfg.data.rollout_batch_size
                * self.cfg.algorithm.get("group_size", 1)
            ),
            "data_parallel_world_size": dp_world_size,
            "uneven_dp_groups": self.cfg.data.rollout_batch_size % dp_world_size != 0,
        }
        for loss_scale_fn in self.loss_scale_fns:
            batch = loss_scale_fn(scale_context, batch)
        if self.pack_traj:
            batch = DynamicRolloutResult.pack_traj_batch(scale_context, batch)
            if fixed_ppo_targets:
                # PPO weights action tokens equally across folded turns.
                batch["loss_scales"] = [mask.float() for mask in batch["response_mask"]]
        self._restore_source_normalization(batch, scale_context)
        idx_to_traj = list(batch.get("idx_to_traj", []))
        for key in list(batch.keys()):
            if key == "idx_to_traj" or key.startswith("extra:"):
                batch.pop(key, None)

        # Exact token & quadratic seqlen statistics for accurate MFU telemetry
        _local_tok_sum = float(sum(len(s) for s in batch["input_ids"]))
        _local_quad_sum = float(sum(len(s) * len(s) for s in batch["input_ids"]))
        _local_resp_tok_sum = float(
            sum(int(m.sum().item()) for m in batch["response_mask"])
        )

        group_size = int(self.cfg.algorithm.get("group_size", 1))
        dp_rank = parallel_state.get_data_parallel_rank()
        step_seed = (
            int(self.cfg.actor.seed)
            + int(
                version
                if version is not None
                else getattr(self, "_train_step_counter", 0)
            )
            * 1009
            + dp_rank
        )
        self._train_step_counter = getattr(self, "_train_step_counter", 0) + 1
        use_group_split = (
            len(idx_to_traj) == len(batch["input_ids"])
            and len({int(t) // max(group_size, 1) for t in idx_to_traj})
            >= self.num_train_steps
        )
        dp_group = parallel_state.get_data_parallel_group()
        if (
            dp_group is not None
            and torch.distributed.is_initialized()
            and dp_world_size > 1
        ):
            # All DP ranks must agree on the split path before running per-minibatch
            # collectives; otherwise uneven group counts (e.g. rollout_batch_size not
            # divisible by dp_world_size) cause half the ranks to enter
            # partition_group_minibatches and half to enter _pad_ragged_rows, producing
            # mismatched microbatch counts per minibatch and an NCCL deadlock.
            agree = torch.tensor(
                1 if use_group_split else 0,
                dtype=torch.int32,
                device=self.torch_platform.current_device(),
            )
            torch.distributed.all_reduce(
                agree,
                op=torch.distributed.ReduceOp.MIN,
                group=dp_group,
            )
            use_group_split = bool(agree.item())
        batch["_is_real_row"] = torch.ones(len(batch["input_ids"]), dtype=torch.int64)
        if use_group_split:
            from rlinf.data.schema.actor_batch import partition_group_minibatches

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
        else:
            local_total_trajs = (
                len(set(idx_to_traj))
                if idx_to_traj
                else len(batch.get("input_ids", ()))
            )
            batch = self._pad_ragged_rows(batch)
            global_batches = list(
                get_iterator_k_split(
                    batch,
                    num_splits=self.num_train_steps,
                    shuffle=self.cfg.algorithm.get("shuffle_rollout", True),
                    shuffle_seed=step_seed,
                )
            )
            per_mb_trajs = local_total_trajs / max(1, len(global_batches))
            mb_traj_counts = [per_mb_trajs] * len(global_batches)

        if not self.cfg.algorithm.get("use_valid_token_scale", False):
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

        # Balance each minibatch once across DP so both deferred logprob
        # recomputation (mb >= 1) and training share the exact balanced layout.
        balanced_batches: list[tuple[DynamicActorBatch, dict[str, float]]] = []
        for global_batch in global_batches:
            dp_balance_metrics: dict[str, float] = {}
            pre_balance_rows = len(global_batch["input_ids"])
            if (
                getattr(self, "enable_dp_load_balance", False)
                and dp_world_size > 1
                and dp_group is not None
                and torch.distributed.is_initialized()
            ):
                with self.worker_timer("row_dp_balance"):
                    global_batch, balance_plan = self._balance_batch_across_dp(
                        global_batch,
                        dp_group,
                        equal_size=True,
                        divisor=self.cfg.actor.micro_batch_size,
                        pad_rows=True,
                    )
                post_balance_rows = len(global_batch["input_ids"])
                if (
                    not self.cfg.algorithm.get("use_valid_token_scale", False)
                    and "loss_scales" in global_batch
                    and pre_balance_rows > 0
                    and post_balance_rows != pre_balance_rows
                ):
                    row_ratio = float(post_balance_rows) / float(pre_balance_rows)
                    global_batch["loss_scales"] = [
                        row * row_ratio for row in global_batch["loss_scales"]
                    ]
                role = getattr(self, "role", "actor")
                dp_balance_metrics = {
                    f"{role}/dp_balance/{k}": v for k, v in balance_plan.metrics.items()
                }
            balanced_batches.append((global_batch, dp_balance_metrics))
        del global_batches
        _prep_adv_s = _time.perf_counter() - _t_recompute_end

        if deferred_recompute and len(balanced_batches) > 1:
            # Recompute old-policy logprobs only for minibatches >= 1 (mb 0
            # runs before any optimizer step and reuses curr_logprobs.detach()).
            _t_def_start = _time.perf_counter()
            if self.is_running:
                with self.device_lock:
                    self.onload_model_weights_and_grad(load_grad=False)
            for global_batch, _ in balanced_batches[1:]:
                infer_batch = {
                    key: global_batch[key] for key in _infer_keys if key in global_batch
                }
                with self.worker_timer():
                    global_batch["recomputed_logprobs"] = self.inference_step(
                        infer_batch
                    )
            clear_memory()
            _recompute_s = _time.perf_counter() - _t_def_start

        # Must be called after batch is retrieved, which is when rollout has stopped
        # Otherwise, loading model might cause OOM
        _t_pre_onload = _time.perf_counter()
        self._load_weight_and_optimizer()
        self._training_setup()
        _t_post_onload = _time.perf_counter()

        if self.use_profiler:
            self.profiler.init_fwd_bwd_schedule(self.cfg.algorithm.n_minibatches)

        # Global batch iterations
        with self.worker_timer("run_training"):
            training_metrics_list = []
            for idx, (global_batch, dp_balance_metrics) in enumerate(balanced_batches):
                if self.cfg.algorithm.use_valid_token_scale:
                    self._setup_valid_token_scale(global_batch)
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
                self._active_minibatch_rows = global_batch_size_per_dp
                self._reuse_curr_logprobs_as_old = deferred_recompute and idx == 0
                try:
                    training_metrics = self.training_step(global_batch)
                finally:
                    self._active_minibatch_rows = 0
                    self._reuse_curr_logprobs_as_old = False
                if dp_balance_metrics:
                    training_metrics.update(dp_balance_metrics)
                training_metrics_list.append(training_metrics)

        # Gather weights if overlap_param_gather before the next weight sync
        _t_pre_gather = _time.perf_counter()
        self._gather_weights_among_dp()
        _t_post_gather = _time.perf_counter()

        # Record DP-synchronized max phase timings + exact global token sums so
        # all DP ranks agree and M4 MFU/TPM metrics are exact.
        if training_metrics_list:
            role = getattr(self, "role", "actor")
            _phase_device = (
                "cpu"
                if dp_group is None
                or not torch.distributed.is_initialized()
                or torch.distributed.get_backend(dp_group) == "gloo"
                else self.torch_platform.current_device()
            )
            _phase_max = torch.tensor(
                [
                    _get_batch_s,
                    _recompute_s,
                    _prep_adv_s,
                    _t_post_onload - _t_pre_onload,
                    _t_post_gather - _t_pre_gather,
                ],
                dtype=torch.float64,
                device=_phase_device,
            )
            _tok_sums = torch.tensor(
                [_local_tok_sum, _local_quad_sum, _local_resp_tok_sum],
                dtype=torch.float64,
                device=_phase_device,
            )
            if (
                dp_group is not None
                and torch.distributed.is_initialized()
                and dp_world_size > 1
            ):
                torch.distributed.all_reduce(
                    _phase_max, op=torch.distributed.ReduceOp.MAX, group=dp_group
                )
                torch.distributed.all_reduce(
                    _tok_sums, op=torch.distributed.ReduceOp.SUM, group=dp_group
                )
            training_metrics_list[-1].update(
                {
                    f"{role}/phase/get_batch_s": _phase_max[0].item(),
                    f"{role}/phase/recompute_s": _phase_max[1].item(),
                    f"{role}/phase/prep_adv_s": _phase_max[2].item(),
                    f"{role}/phase/onload_s": _phase_max[3].item(),
                    f"{role}/phase/gather_weights_s": _phase_max[4].item(),
                    f"{role}/train_total_tokens": _tok_sums[0].item(),
                    f"{role}/train_quad_seqlen_sum": _tok_sums[1].item(),
                    f"{role}/train_resp_tokens": _tok_sums[2].item(),
                }
            )

        if (self.cfg.actor.get("multimodal") or {}).get("cleanup_after_step", True):
            # Ensure every TP/CP/PP/DP rank has finished reading replay files.
            # Unconditional across ranks (independent of DP-local step_replay_dirs)
            # so a DP shard with zero multimodal rows never triggers a barrier deadlock.
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
            if self.is_data_io_rank and step_replay_dirs:
                cleanup_replay_dirs(step_replay_dirs)

        if fixed_ppo_targets:
            clear_memory()

        return rollout_metrics, training_metrics_list

    @staticmethod
    def _need_mp_broadcast() -> bool:
        return (
            parallel_state.get_tensor_model_parallel_world_size() > 1
            or parallel_state.get_pipeline_model_parallel_world_size() > 1
            or parallel_state.get_context_parallel_world_size() > 1
        )

    def _balance_batch_across_dp(
        self,
        batch: DynamicActorBatch,
        dp_group: torch.distributed.ProcessGroup,
        *,
        equal_size: bool,
        divisor: int,
        pad_rows: bool,
    ) -> tuple[DynamicActorBatch, DynamicDPBalancePlan]:
        """Rebalance real sequence rows across DP ranks by FLOP cost."""
        need_mp_bcast = self._need_mp_broadcast()
        if not need_mp_bcast or self.is_data_io_rank:
            result = balance_dynamic_actor_batch(
                batch,
                dp_group,
                balance_by_flops=True,
                flop_hidden_coeff=self._flop_hidden_coeff(),
                equal_size=equal_size,
                divisor=divisor,
                min_row_len=self._dummy_row_len(),
                pad_rows=pad_rows,
                return_plan=True,
            )
        else:
            result = None
        if need_mp_bcast:
            result = self._broadcast_from_data_io(result)
        return result

    def _unbalance_row_outputs_across_dp(
        self,
        rows: list[torch.Tensor],
        plan: DynamicDPBalancePlan,
        dp_group: torch.distributed.ProcessGroup,
    ) -> list[torch.Tensor]:
        """Restore balanced forward-only per-row outputs back to their owner DP ranks."""
        need_mp_bcast = self._need_mp_broadcast()
        if not need_mp_bcast or self.is_data_io_rank:
            restored = unbalance_dynamic_row_tensors(rows, plan, dp_group)
        else:
            restored = None
        if need_mp_bcast:
            restored = self._broadcast_from_data_io(restored)
        return restored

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

    def _extract_versioned_trajectory_records(
        self, rollout_results: list[DynamicRolloutResult]
    ) -> Optional[list[VersionedTrajectoryRecord]]:
        """Extract per-trajectory weight-version records from rollout results.

        Returns None when any result lacks versions (synchronous training).
        Group indices are the position of each result in the local list, so
        they are unique within a rank; `_compute_staleness_metrics` offsets
        them per rank after gathering.
        """
        records = []
        for result_index, rollout_result in enumerate(rollout_results):
            if (
                rollout_result is None
                or rollout_result.version_start is None
                or rollout_result.version_end is None
            ):
                return None
            num_trajectories = (
                max(rollout_result.idx_to_traj) + 1 if rollout_result.idx_to_traj else 0
            )
            earliest_versions = [None] * num_trajectories
            completion_versions = [None] * num_trajectories
            generated_tokens = [0] * num_trajectories
            call_counts = [0] * num_trajectories
            cross_version_calls = [0] * num_trajectories
            turn_rewards = [0.0] * num_trajectories
            turn_counts = [0] * num_trajectories
            token_weighted_version_start_sums = [0] * num_trajectories
            versions = (rollout_result.extra_fields_turn or {}).get(
                "rollout_weight_versions"
            )
            calls = (rollout_result.extra_fields_turn or {}).get("generate_calls")
            folded_cross_calls = (rollout_result.extra_fields_turn or {}).get(
                "cross_version_calls"
            )
            folded_version_sums = (rollout_result.extra_fields_turn or {}).get(
                "token_weighted_version_start_sum"
            )
            sampled_sums = [0] * num_trajectories if versions is not None else None
            for turn_index, traj_index in enumerate(rollout_result.idx_to_traj):
                turn_tokens = rollout_result.response_lengths[turn_index]
                if rollout_result.response_mask is not None:
                    turn_tokens = sum(rollout_result.response_mask[turn_index])
                if sampled_sums is not None:
                    sampled = versions[turn_index]
                    if (
                        rollout_result.response_mask is not None
                        and len(sampled) == rollout_result.response_lengths[turn_index]
                    ):
                        sampled = [
                            version
                            for version, valid in zip(
                                sampled,
                                rollout_result.response_mask[turn_index],
                                strict=True,
                            )
                            if valid
                        ]
                    if len(sampled) != turn_tokens:
                        raise ValueError(
                            "One sampled policy version is required per response token"
                        )
                    sampled_sums[traj_index] += sum(sampled)
                version_start = rollout_result.version_start[turn_index]
                version_end = rollout_result.version_end[turn_index]
                earliest_versions[traj_index] = (
                    version_start
                    if earliest_versions[traj_index] is None
                    else min(earliest_versions[traj_index], version_start)
                )
                completion_versions[traj_index] = (
                    version_end
                    if completion_versions[traj_index] is None
                    else max(completion_versions[traj_index], version_end)
                )
                generated_tokens[traj_index] += turn_tokens
                call_counts[traj_index] += calls[turn_index] if calls is not None else 1
                cross_version_calls[traj_index] += (
                    folded_cross_calls[turn_index]
                    if folded_cross_calls is not None
                    else int(version_start != version_end)
                )
                turn_rewards[traj_index] += rollout_result.rewards[turn_index]
                turn_counts[traj_index] += 1
                token_weighted_version_start_sums[traj_index] += (
                    folded_version_sums[turn_index]
                    if folded_version_sums is not None
                    else version_start * turn_tokens
                )
            for traj_index in range(num_trajectories):
                records.append(
                    VersionedTrajectoryRecord(
                        group_index=result_index,
                        earliest_version=earliest_versions[traj_index],
                        completion_version=completion_versions[traj_index],
                        generated_tokens=generated_tokens[traj_index],
                        call_count=call_counts[traj_index],
                        cross_version_calls=cross_version_calls[traj_index],
                        reward=turn_rewards[traj_index]
                        / max(turn_counts[traj_index], 1),
                        sampled_token_version_sum=sampled_sums[traj_index]
                        if sampled_sums is not None
                        else None,
                        token_weighted_version_start_sum=(
                            token_weighted_version_start_sums[traj_index]
                        ),
                    )
                )
        return records

    def _compute_staleness_metrics(
        self,
        rollout_results: list[DynamicRolloutResult],
        version: Optional[int],
        dp_group,
    ) -> Optional[dict[str, float]]:
        """Compute staleness metrics over all DP ranks, or None to skip.

        MP ranks hold broadcast copies of the same results, so records are
        gathered only across the DP group and group indices are offset by
        rank to stay unique. If any DP rank lacks versions, all ranks skip
        (the has-version flag is gathered first).
        """
        if version is None or dp_group is None:
            return None

        local_records = self._extract_versioned_trajectory_records(rollout_results)
        dp_world_size = torch.distributed.get_world_size(dp_group)
        has_version_list = [None] * dp_world_size
        torch.distributed.all_gather_object(
            has_version_list, local_records is not None, group=dp_group
        )
        if not all(flag is True for flag in has_version_list):
            return None

        local_records = local_records or []
        records_by_rank = [None] * dp_world_size
        torch.distributed.all_gather_object(
            records_by_rank, local_records, group=dp_group
        )
        # Offset group indices by the number of records on preceding ranks
        # (deterministic on every rank) so groups from different DP ranks
        # stay distinct.
        all_records = []
        group_index_offset = 0
        for rank_records in records_by_rank:
            for record in rank_records:
                all_records.append(
                    replace(record, group_index=group_index_offset + record.group_index)
                )
            group_index_offset += len(rank_records)
        return compute_staleness_metrics(all_records, version)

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
        if self.cfg.critic.get("use_critic_model", False):
            assert batch.get("advantages") is not None, (
                "Critic-owned PPO advantages are missing from the actor batch."
            )
            return batch
        with self.worker_timer():
            if batch.get("advantages") is None:
                device = self.torch_platform.current_device()
                logprobs = batch.get("recomputed_logprobs")
                if logprobs is None:
                    logprobs = batch["rollout_logprobs"]
                reference = batch.get("ref_logprobs")
                advantages, _ = calculate_adv_and_returns(
                    task_type=self.cfg.runner.task_type,
                    adv_type=self.cfg.algorithm.adv_type,
                    advantage_mode=self.cfg.algorithm.advantage_mode,
                    rewards=batch["rewards"].to(device),
                    loss_mask=[row.to(device) for row in batch["response_mask"]],
                    num_sequence=len(batch["input_ids"]),
                    sequence_length=self.cfg.actor.model.encoder_seq_length,
                    group_size=self.cfg.algorithm.group_size,
                    idx_to_traj=batch["idx_to_traj"],
                    kl_beta=self.cfg.algorithm.get("reinpp_kl_beta", 0.0),
                    kl_penalty_type=self.kl_penalty_type,
                    logprob=[row.to(device) for row in logprobs],
                    ref_logprob=[row.to(device) for row in reference]
                    if reference is not None
                    else None,
                    use_reinpp_baseline=self.cfg.algorithm.get(
                        "use_reinpp_baseline", False
                    ),
                    normalize_std=bool(
                        self.cfg.algorithm.get("grpo_normalize_std", True)
                    ),
                )
                batch["advantages"] = [row.cpu() for row in advantages]
        return batch
