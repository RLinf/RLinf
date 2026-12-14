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

import copy
from typing import Optional

import torch
from megatron.training.training import unwrap_model
from omegaconf import DictConfig

from rlinf.algorithms.losses import compute_ppo_critic_loss
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.utils.utils import MicrobatchLossContext
from rlinf.workers.megatron_worker import MegatronWorker


class MegatronCritic(MegatronWorker):
    def __init__(
        self, cfg: DictConfig, placement: ModelParallelComponentPlacement, role="critic"
    ):
        """Initialize the MegatronWorker.

        Args:
            cfg (DictConfig): The configuration for the actor.
        """
        super().__init__(cfg, placement, role)

        self.value_clip = self.cfg.algorithm.value_cliprange

    def process_inference_output(self, rollout_result, infer_out):
        values = infer_out
        rollout_result.values = values

    def get_forward_step_func(self, loss_ctx: Optional[MicrobatchLossContext] = None):
        """Acquire the forward step function for the model."""

        def forward_output_and_loss_func(dataloader_iter, model):
            batch = next(dataloader_iter)

            batch = {key: val.cuda() for key, val in batch.items()}

            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            position_ids = batch["position_ids"]

            response_len = self.response_len
            responses = input_ids[:, -response_len:]
            label = copy.deepcopy(position_ids)
            label[:, -response_len - 1 : -1] = responses

            output = self.custom_forward(
                model,
                input_ids,
                attention_mask,
                position_ids,
                sequence_parallel=self.transformer_config.sequence_parallel,
                # we don't need temperature parameter for critic
            )

            if not self.return_loss:

                def id_func(output, non_loss_data=True):
                    return output

                if unwrap_model(model).post_process:
                    mask = batch["response_mask"][:, -response_len:]
                    output = output[:, -response_len - 1 : -1].contiguous().squeeze(-1)
                    output = output * mask

                return output, id_func

            def loss_func(output):
                values = output[:, -response_len - 1 : -1].contiguous().squeeze(-1)
                mask = batch["response_mask"][:, -response_len:]
                return self._compute_value_loss(values, batch, mask, loss_ctx=loss_ctx)

            return output, loss_func

        return forward_output_and_loss_func

    def _compute_value_loss(
        self,
        values: torch.Tensor,
        batch: dict[str, torch.Tensor],
        mask: torch.Tensor,
        loss_ctx: Optional[MicrobatchLossContext] = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute clipped value loss and reduce metrics across data parallel ranks."""
        loss_agg_func = (
            loss_ctx.agg_func if loss_ctx is not None else self.loss_agg_func
        )
        loss, metrics_data = compute_ppo_critic_loss(
            values=values,
            returns=batch["returns"],
            prev_values=batch["values"],
            value_clip=self.value_clip,
            huber_delta=10000,
            loss_agg_func=loss_agg_func,
            loss_mask=mask,
        )
        loss = self._apply_microbatch_loss_scale(loss, metrics_data, mask, loss_ctx)
        metrics_data["critic/final_value_loss"] = loss.detach()

        self._reduce_microbatch_metrics(metrics_data, mask, loss_ctx)

        return loss, metrics_data
