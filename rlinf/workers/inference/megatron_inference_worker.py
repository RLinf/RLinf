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

import torch
from omegaconf import DictConfig, open_dict

from rlinf.scheduler.worker.routing import get_group_world_size
from rlinf.utils.placement import ComponentPlacement
from rlinf.utils.resharding.mcore_weight_reshard import MegatronCoreWeightReshard
from rlinf.utils.utils import retrieve_model_state_dict_in_cpu

from ..actor.megatron_actor_worker import MegatronActor
from ..critic.megatron_critic_worker import MegatronCritic


def make_megatron_inference(base_class, trainer_role):
    class MegatronInference(base_class):
        """The class for running inference using Megatron.

        This class is only used for disaggregated mode, where the model is not trained in the same process as the inference.
        The inference model is loaded from the checkpoint, and sync weights with the training model after a iteration of training is done.
        """

        def __init__(
            self,
            cfg: DictConfig,
            placement: ComponentPlacement,
        ):
            """Initialize the Megatron inference task.

            Args:
                cfg (DictConfig): Configuration for the inference task, including model parameters and other settings.
            """

            self.cfg = cfg
            self.trainer_role = trainer_role if len(trainer_role) > 0 else "actor"
            self.trainer_role_cfg = getattr(self.cfg, self.trainer_role)
            self.role = "_".join([trainer_role, "inference"])
            # If there is no 'actor_inference' in config yaml, try 'inference'
            # For PPO, there should be 'actor_inference' and 'critic_inference' in config yaml
            # For GRPO, there is only 'inference' in config yaml
            if self.trainer_role == "actor" and not hasattr(self.cfg, self.role):
                self.role = "inference"

            self._build_inference_cfg()
            super().__init__(self.cfg, placement, role=self.role)

            self.role_cfg = getattr(self.cfg, self.role)
            self._iteration = 0

            # Actor information
            self._train_group_name = self.trainer_role_cfg.group_name
            self._weight_layout_sent = False
            self.offload_weight = False
            self.offload_optimizer = False

        def init_worker(self):
            self.setup_model_and_optimizer()
            self.optimizer, self.lr_scheduler = None, None

            ref_policy_state_dict = None
            # only need this if we are running with inital kl penalty & full-parameter tuning
            if (
                self.cfg.algorithm.kl_beta > 0
                or self.cfg.algorithm.get("reinpp_kl_beta", 0) > 0
            ) and self.trainer_role_cfg.get("combine_reference_model", True):
                ref_policy_state_dict = retrieve_model_state_dict_in_cpu(self.model[0])
            self.ref_policy_state_dict = ref_policy_state_dict

            train_world_size = get_group_world_size(
                self._worker_manager, self._train_group_name
            )
            self._weight_sync_train_src_rank = self._rank % train_world_size

        def _build_inference_cfg(self):
            """Build the configuration for inference based on the actor config."""
            inference_cfg = getattr(self.cfg, self.role)
            train_cfg = self.trainer_role_cfg
            merged_cfg = copy.deepcopy(train_cfg)
            with open_dict(merged_cfg):
                merged_cfg.merge_with(inference_cfg)

            with open_dict(self.cfg):
                setattr(self.cfg, self.role, merged_cfg)

        @torch.no_grad()
        def sync_model_from_actor(self):
            if self.is_weight_offloaded:
                self.onload_model_weights_and_grad(load_grad=False)
                self.is_weight_offloaded = False
            if not self._weight_layout_sent:
                self._weight_layout = MegatronCoreWeightReshard.get_model_weight_layout(
                    self.model, self.reshard_model_config
                )
                self.send(
                    self._weight_layout,
                    self._train_group_name,
                    self._weight_sync_train_src_rank,
                )
                self._weight_layout_sent = True
            bucket_count = self.recv(
                self._train_group_name, self._weight_sync_train_src_rank
            )
            received = [set() for _ in self.model]
            for _ in range(bucket_count):
                state_dict = self.recv(
                    self._train_group_name, self._weight_sync_train_src_rank
                )
                self.load_state_dict(state_dict, strict=False)
                for idx, names in enumerate(received):
                    chunk = (
                        state_dict
                        if len(self.model) == 1
                        else state_dict[f"model{idx}"]
                    )
                    names.update(chunk)
            for idx, chunk in enumerate(self._weight_layout["chunks"]):
                missing = set(chunk.values()) - received[idx]
                assert not missing, (
                    f"Inference sync omitted chunk {idx} weights: {sorted(missing)}"
                )

            self.log_debug("Inference sync_model_from_actor: resharding done")

    return MegatronInference


MegatronActorInference = make_megatron_inference(MegatronActor, "actor")
MegatronCriticInference = make_megatron_inference(MegatronCritic, "critic")
MegatronInference = MegatronActorInference
