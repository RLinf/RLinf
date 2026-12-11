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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.models.embodiment.modules.obs_norm import EmpiricalNormalization
from rlinf.models.embodiment.modules.q_head import MultiCrossQHead, MultiQHead
from rlinf.models.embodiment.modules.utils import get_act_func, layer_init
from rlinf.models.embodiment.modules.value_head import ValueHead


class MLPPolicy(nn.Module, BasePolicy):
    def __init__(
        self,
        obs_dim,
        action_dim,
        num_action_chunks,
        add_value_head,
        add_q_head,
        q_head_type="default",
        value_granularity="action_level",
        critic_obs_dim=None,
        hidden_sizes=(256, 256, 256),
        critic_hidden_sizes=None,
        activation="tanh",
        init_logstd=-0.5,
        obs_normalization=False,
        obs_norm_eps=1e-2,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.critic_obs_dim = critic_obs_dim or obs_dim
        self.action_dim = action_dim
        self.num_action_chunks = num_action_chunks
        self.torch_compile_enabled = False
        # default setting
        self.independent_std = True
        self.final_tanh = False
        action_scale = None
        hidden_sizes = tuple(hidden_sizes)
        critic_hidden_sizes = (
            tuple(critic_hidden_sizes)
            if critic_hidden_sizes is not None
            else hidden_sizes
        )

        self.value_granularity = value_granularity
        self.obs_normalization = bool(obs_normalization)
        self.has_value_head = bool(add_value_head)

        assert add_value_head + add_q_head <= 1
        output_dim = (
            1 if self.value_granularity == "chunk_level" else self.num_action_chunks
        )

        self.actor_obs_normalizer = (
            EmpiricalNormalization(obs_dim, eps=obs_norm_eps)
            if self.obs_normalization
            else nn.Identity()
        )
        self.critic_obs_normalizer = (
            EmpiricalNormalization(self.critic_obs_dim, eps=obs_norm_eps)
            if self.obs_normalization and (add_value_head or add_q_head)
            else nn.Identity()
        )

        if self.has_value_head:
            self.value_head = ValueHead(
                self.critic_obs_dim,
                hidden_sizes=critic_hidden_sizes,
                activation=activation,
                output_dim=output_dim,
            )
        if add_q_head:
            self.independent_std = False
            self.final_tanh = True
            self.logstd_range = (-5, 2)
            action_scale = -1, 1
            if q_head_type == "default":
                self.q_head = MultiQHead(
                    hidden_size=self.critic_obs_dim,
                    hidden_dims=list(critic_hidden_sizes),
                    num_q_heads=2,
                    output_dim=output_dim,
                    action_feature_dim=action_dim * self.num_action_chunks,
                )
            elif q_head_type == "crossq":
                self.q_head = MultiCrossQHead(
                    hidden_size=self.critic_obs_dim,
                    hidden_dims=list(critic_hidden_sizes),
                    num_q_heads=2,
                    output_dim=output_dim,
                    action_feature_dim=action_dim * self.num_action_chunks,
                )
            else:
                raise ValueError(f"Invalid q_head_type: {q_head_type}")

        act = get_act_func(activation)

        backbone_layers = []
        in_dim = obs_dim
        for h in hidden_sizes:
            backbone_layers.append(layer_init(nn.Linear(in_dim, h)))
            backbone_layers.append(act())
            in_dim = h
        self.backbone = nn.Sequential(*backbone_layers)
        self.actor_mean = layer_init(
            nn.Linear(in_dim, self.num_action_chunks * action_dim),
            std=0.01 * np.sqrt(2),
        )
        if self.independent_std:
            self.actor_logstd = nn.Parameter(
                torch.ones(1, self.num_action_chunks * action_dim) * float(init_logstd)
            )
        else:
            self.actor_logstd = nn.Linear(in_dim, self.num_action_chunks * action_dim)

        if action_scale is not None:
            l, h = action_scale
            self.register_buffer(
                "action_scale", torch.tensor((h - l) / 2.0, dtype=torch.float32)
            )
            self.register_buffer(
                "action_bias", torch.tensor((h + l) / 2.0, dtype=torch.float32)
            )
        else:
            self.action_scale = None

        self.cuda_graph_manager = None

    def preprocess_env_obs(self, env_obs):
        device = next(self.parameters()).device
        obs = {"states": env_obs["states"].to(device)}
        critic_states = env_obs.get("critic_states")
        if critic_states is not None:
            obs["critic_states"] = critic_states.to(device)
        return obs

    def update_obs_normalizer(self, forward_inputs):
        """Update running actor and critic observation normalizers once per batch."""
        if not self.obs_normalization:
            return
        states = forward_inputs["states"]
        self.actor_obs_normalizer.update(states)
        if isinstance(self.critic_obs_normalizer, EmpiricalNormalization):
            self.critic_obs_normalizer.update(
                self._critic_inputs(states, forward_inputs.get("critic_states"))
            )

    def _critic_inputs(
        self, states: torch.Tensor, critic_states: torch.Tensor | None
    ) -> torch.Tensor:
        """Return the raw critic input; ``states`` stands in only when dims match."""
        if critic_states is not None:
            return critic_states
        if self.critic_obs_dim != self.obs_dim:
            raise ValueError(
                f"Expected critic_states of dim {self.critic_obs_dim} because "
                f"critic_obs_dim differs from obs_dim {self.obs_dim}, got None."
            )
        return states

    def _encode_actor_obs(self, states: torch.Tensor) -> torch.Tensor:
        return self.actor_obs_normalizer(states)

    def _encode_critic_obs(
        self, states: torch.Tensor, critic_states: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.critic_obs_normalizer(self._critic_inputs(states, critic_states))

    def prepare_dagger_sft_batch(self, batch):
        """Prepare replay-buffer samples for DAgger SFT updates."""
        target_actions = (
            batch["model_action"] if "model_action" in batch else batch["action"]
        )
        return {"states": batch["states"], "action": target_actions}

    def prepare_lerobot_sft_batch(self, batch):
        """Prepare replay-buffer samples for DAgger SFT updates."""
        return {"states": batch["state"], "action": batch["actions"]}

    def forward(self, forward_type=ForwardType.DEFAULT, **kwargs):
        obs = kwargs.get("obs")
        if obs is not None:
            obs = self.preprocess_env_obs(obs)
            kwargs.update({"obs": obs})
        next_obs = kwargs.get("next_obs")
        if next_obs is not None:
            next_obs = self.preprocess_env_obs(next_obs)
            kwargs.update({"next_obs": next_obs})

        if forward_type == ForwardType.SFT:
            return self.sft_forward(**kwargs)
        elif forward_type == ForwardType.SAC:
            return self.sac_forward(**kwargs)
        elif forward_type == ForwardType.SAC_Q:
            return self.sac_q_forward(**kwargs)
        elif forward_type == ForwardType.CROSSQ:
            return self.crossq_forward(**kwargs)
        elif forward_type == ForwardType.CROSSQ_Q:
            return self.crossq_q_forward(**kwargs)
        elif forward_type == ForwardType.DEFAULT:
            return self.default_forward(**kwargs)
        else:
            raise NotImplementedError

    def sft_forward(self, data, **kwargs):
        states = self._encode_actor_obs(data["states"])
        target_actions = data["action"]

        feat = self.backbone(states)
        pred_actions = self.actor_mean(feat)

        if pred_actions.shape != target_actions.shape:
            if pred_actions.numel() != target_actions.numel():
                raise ValueError(
                    "MLP DAgger targets must match the predicted action shape, "
                    f"got predicted {pred_actions.shape} and target {target_actions.shape}."
                )
            target_actions = target_actions.reshape_as(pred_actions)

        return F.mse_loss(pred_actions, target_actions, reduction="none")

    def sac_forward(self, obs, **kwargs):
        feat = self.backbone(self._encode_actor_obs(obs["states"]))
        action_mean = self.actor_mean(feat)
        action_logstd = self.actor_logstd(feat)
        action_logstd = torch.tanh(action_logstd)
        action_logstd = self.logstd_range[0] + 0.5 * (
            self.logstd_range[1] - self.logstd_range[0]
        ) * (action_logstd + 1)

        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)
        raw_action = probs.rsample()

        action_normalized = torch.tanh(raw_action)
        action = action_normalized * self.action_scale + self.action_bias

        chunk_logprobs = probs.log_prob(raw_action)
        chunk_logprobs = chunk_logprobs - torch.log(
            self.action_scale * (1 - action_normalized.pow(2)) + 1e-6
        )

        return action, chunk_logprobs, None

    def default_forward(
        self,
        forward_inputs,
        compute_logprobs=True,
        compute_entropy=True,
        compute_values=True,
        **kwargs,
    ):
        states = forward_inputs["states"]
        critic_states = forward_inputs.get("critic_states")
        action = forward_inputs["action"]

        feat = self.backbone(self._encode_actor_obs(states))
        action_mean = self.actor_mean(feat)

        if self.independent_std:
            action_logstd = self.actor_logstd.expand_as(action_mean)
        else:
            action_logstd = self.actor_logstd(feat)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)

        output_dict = {}
        if compute_logprobs:
            logprobs = probs.log_prob(action)
            output_dict.update(logprobs=logprobs)
        if compute_entropy:
            entropy = probs.entropy()
            output_dict.update(entropy=entropy)
        if compute_values:
            if self.has_value_head:
                values = self.value_head(self._encode_critic_obs(states, critic_states))
                output_dict.update(values=values)
            else:
                raise NotImplementedError
        return output_dict

    def _sample_actions(
        self, states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(self._encode_actor_obs(states))
        action_mean = self.actor_mean(feat)

        if self.independent_std:
            action_logstd = self.actor_logstd.expand_as(action_mean)
        else:
            action_logstd = self.actor_logstd(feat)
        if self.final_tanh:
            action_logstd = torch.tanh(action_logstd)
            action_logstd = self.logstd_range[0] + 0.5 * (
                self.logstd_range[1] - self.logstd_range[0]
            ) * (action_logstd + 1)

        return action_mean, action_logstd

    def _generate_actions(
        self,
        states: torch.Tensor,
        mode: str = "train",
        calculate_values: bool = True,
        use_rsample: bool = False,
        critic_states: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        action_mean, action_logstd = self._sample_actions(states)

        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)

        if mode == "train":
            raw_action = probs.rsample() if use_rsample else probs.sample()
        elif mode == "eval":
            raw_action = action_mean.clone()
        else:
            raise NotImplementedError(f"{mode=}")

        chunk_logprobs = probs.log_prob(raw_action)

        if self.action_scale is not None:
            action_normalized = torch.tanh(raw_action)
            action = action_normalized * self.action_scale + self.action_bias

            chunk_logprobs = chunk_logprobs - torch.log(
                self.action_scale * (1 - action_normalized.pow(2)) + 1e-6
            )
        else:
            action = raw_action

        chunk_actions = action.reshape(-1, self.num_action_chunks, self.action_dim)
        if self.has_value_head and calculate_values:
            chunk_values = self.value_head(
                self._encode_critic_obs(states, critic_states)
            )
        else:
            chunk_values = torch.zeros_like(chunk_logprobs[..., :1])

        return action, chunk_actions, chunk_logprobs, chunk_values

    def supports_value_only_bootstrap(self) -> bool:
        """Return whether this policy instance has a value head for bootstrap."""
        return self.has_value_head

    @torch.inference_mode()
    def predict_value_batch(self, env_obs):
        """Compute value estimates without sampling actions."""
        if not self.has_value_head:
            raise NotImplementedError(
                "MLPPolicy.predict_value_batch requires add_value_head=True."
            )
        env_obs = self.preprocess_env_obs(env_obs=env_obs)
        return self.value_head(
            self._encode_critic_obs(env_obs["states"], env_obs.get("critic_states"))
        )

    @torch.inference_mode()
    def predict_action_batch(
        self,
        env_obs,
        calculate_logprobs=True,
        calculate_values=True,
        return_obs=True,
        mode="train",
        **kwargs,
    ):
        env_obs = self.preprocess_env_obs(env_obs=env_obs)
        critic_states = env_obs.get("critic_states")

        action, chunk_actions, chunk_logprobs, chunk_values = self._generate_actions(
            env_obs["states"],
            mode=mode,
            calculate_values=calculate_values,
            critic_states=critic_states,
        )

        forward_inputs = {"action": action, "model_action": action}
        if return_obs:
            forward_inputs["states"] = env_obs["states"]
            if critic_states is not None:
                forward_inputs["critic_states"] = critic_states

        result = {
            "prev_logprobs": chunk_logprobs,
            "prev_values": chunk_values,
            "forward_inputs": forward_inputs,
        }
        return chunk_actions, result

    def sac_q_forward(self, obs, actions, shared_feature=None, detach_encoder=False):
        critic_obs = self._encode_critic_obs(obs["states"], obs.get("critic_states"))
        return self.q_head(critic_obs, actions)

    def crossq_q_forward(
        self,
        obs,
        actions,
        next_obs=None,
        next_actions=None,
        shared_feature=None,
        detach_encoder=False,
    ):
        critic_obs = self._encode_critic_obs(obs["states"], obs.get("critic_states"))
        next_critic_obs = (
            self._encode_critic_obs(next_obs["states"], next_obs.get("critic_states"))
            if next_obs is not None
            else None
        )
        return self.q_head(
            critic_obs,
            actions,
            next_state_features=next_critic_obs,
            next_action_features=next_actions,
        )

    def crossq_forward(self, obs, **kwargs):
        return self.sac_forward(obs, **kwargs)

    def capture_action_generation(
        self,
        batch_size: int,
        independent_std: bool,
        final_tanh: bool,
        mode: str,
        calculate_values: bool,
    ):
        from rlinf.utils.cuda_graph import GraphCaptureSpec

        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        inputs = {
            "states": torch.zeros(
                (batch_size, self.obs_dim), device=device, dtype=dtype
            ),
        }
        external_inputs = {"states"}
        if calculate_values and self.has_value_head:
            inputs["critic_states"] = torch.zeros(
                (batch_size, self.critic_obs_dim), device=device, dtype=dtype
            )
            external_inputs.add("critic_states")

        def action_generation_func(
            inputs: dict[str, torch.Tensor],
        ) -> dict[str, torch.Tensor]:
            action, chunk_actions, chunk_logprobs, chunk_values = (
                self._generate_actions(
                    inputs["states"],
                    mode=mode,
                    calculate_values=calculate_values,
                    use_rsample=True,
                    critic_states=inputs.get("critic_states"),
                )
            )
            outputs = {
                "chunk_actions": chunk_actions,
                "chunk_logprobs": chunk_logprobs,
                "chunk_values": chunk_values,
                "action": action,
            }
            return outputs

        name = f"action_generation_{independent_std}_{final_tanh}_{mode}_{calculate_values}"
        spec = GraphCaptureSpec(
            name=name,
            inputs=inputs,
            external_inputs=external_inputs,
            func=action_generation_func,
            register_default_cuda_generator=True,
        )
        self.cuda_graph_manager.capture(spec)

    def capture_cuda_graph(self, train_batch_size: int, eval_batch_size: int):
        from rlinf.utils.cuda_graph import CUDAGraphManager

        if self.cuda_graph_manager is None:
            self.cuda_graph_manager = CUDAGraphManager()
        self.capture_action_generation(
            batch_size=train_batch_size,
            independent_std=self.independent_std,
            final_tanh=self.final_tanh,
            mode="train",
            calculate_values=True,
        )
        self.capture_action_generation(
            batch_size=train_batch_size,
            independent_std=self.independent_std,
            final_tanh=self.final_tanh,
            mode="train",
            calculate_values=False,
        )

        self.capture_action_generation(
            batch_size=eval_batch_size,
            independent_std=self.independent_std,
            final_tanh=self.final_tanh,
            mode="eval",
            calculate_values=True,
        )
        self.capture_action_generation(
            batch_size=eval_batch_size,
            independent_std=self.independent_std,
            final_tanh=self.final_tanh,
            mode="eval",
            calculate_values=False,
        )

        if not hasattr(self, "_eager_generate_actions"):
            self._eager_generate_actions = self._generate_actions

        def generate_actions_func(
            states: torch.Tensor,
            mode: str,
            calculate_values: bool,
            critic_states: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            expected_batch_size = (
                train_batch_size if mode == "train" else eval_batch_size
            )
            if states.shape[0] != expected_batch_size:
                return self._eager_generate_actions(
                    states,
                    mode,
                    calculate_values,
                    critic_states=critic_states,
                )
            graph_name = f"action_generation_{self.independent_std}_{self.final_tanh}_{mode}_{calculate_values}"
            inputs = {"states": states}
            if calculate_values and self.has_value_head:
                inputs["critic_states"] = self._critic_inputs(states, critic_states)
            outputs = self.cuda_graph_manager.replay(graph_name, inputs=inputs)
            return (
                outputs["action"],
                outputs["chunk_actions"],
                outputs["chunk_logprobs"],
                outputs["chunk_values"],
            )

        self._generate_actions = generate_actions_func

    def enable_torch_compile(
        self,
        mode: str = "max-autotune-no-cudagraphs",
    ):
        if self.torch_compile_enabled:
            return

        self._sample_actions = torch.compile(self._sample_actions, mode=mode)
        self.torch_compile_enabled = True
