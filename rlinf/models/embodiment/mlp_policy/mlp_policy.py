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

from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig
from torch.distributions.normal import Normal

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.models.embodiment.modules.q_head import MultiCrossQHead, MultiQHead
from rlinf.models.embodiment.modules.utils import get_act_func, layer_init
from rlinf.models.embodiment.modules.value_head import ValueHead


class RunningMoments(nn.Module):
    """Track per-feature population moments with checkpointed buffers."""

    def __init__(self, size: int, *, per_feature_count: bool = False):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("variance", torch.ones(size))
        shape = (size,) if per_feature_count else ()
        self.register_buffer("count", torch.ones(shape, dtype=torch.float64))

    @torch.no_grad()
    def update(
        self,
        samples: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        world_size: int = 1,
    ) -> None:
        """Merge valid samples, including ranks with no valid rows."""
        samples = samples.to(self.mean)
        if mask is None:
            count = torch.full_like(self.count, samples.shape[0])
        else:
            mask = mask.to(device=samples.device, dtype=torch.bool)
            if mask.ndim == 1:
                mask = mask.unsqueeze(-1)
            if self.count.ndim == 0:
                # A single observation represents all actions in its chunk.
                mask = mask.any(dim=-1, keepdim=True)
            else:
                mask = mask.expand_as(samples)
            count = mask.sum(dim=0, dtype=self.count.dtype).reshape_as(self.count)
            samples = samples.masked_fill(~mask, 0)
        summed = samples.sum(dim=0)
        if world_size > 1:
            torch.distributed.all_reduce(count)
            torch.distributed.all_reduce(summed)
        divisor = count.clamp_min(1).to(self.mean)
        mean = summed / divisor
        centered = samples - mean
        if mask is not None:
            centered.masked_fill_(~mask, 0)
        squared = centered.square_().sum(dim=0)
        if world_size > 1:
            torch.distributed.all_reduce(squared)
        variance = squared / divisor
        total = self.count + count
        weight = (count / total).to(self.mean)
        delta = mean - self.mean
        self.variance.copy_(
            (1 - weight) * self.variance
            + weight * variance
            + weight * (1 - weight) * delta.square()
        )
        self.mean.add_(weight * delta)
        self.count.copy_(total)

    def normalize(self, value: torch.Tensor) -> torch.Tensor:
        return ((value - self.mean) * (self.variance + 1e-5).rsqrt()).clamp(-5, 5)

    def denormalize(self, value: torch.Tensor) -> torch.Tensor:
        return value.clamp(-5, 5) * (self.variance + 1e-5).sqrt() + self.mean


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
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.critic_obs_dim = critic_obs_dim or obs_dim
        self.action_dim = action_dim
        self.num_action_chunks = num_action_chunks
        self.torch_compile_enabled = False
        self.shared_actor_critic = False
        self.clip_actions = False
        self.obs_stats = None
        self.value_stats = None
        # default setting
        self.independent_std = True
        self.final_tanh = False
        activation = "tanh"
        action_scale = None

        self.value_granularity = value_granularity

        assert add_value_head + add_q_head <= 1
        self.has_value_head = add_value_head
        self.has_q_head = add_q_head
        output_dim = (
            1 if self.value_granularity == "chunk_level" else self.num_action_chunks
        )

        if add_value_head:
            self.value_head = ValueHead(
                obs_dim,
                hidden_sizes=(256, 256, 256),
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
                    hidden_dims=[256, 256, 256],
                    num_q_heads=2,
                    output_dim=output_dim,
                    action_feature_dim=action_dim * self.num_action_chunks,
                )
            elif q_head_type == "crossq":
                self.q_head = MultiCrossQHead(
                    hidden_size=self.critic_obs_dim,
                    hidden_dims=[256, 256, 256],
                    num_q_heads=2,
                    output_dim=output_dim,
                    action_feature_dim=action_dim * self.num_action_chunks,
                )
            else:
                raise ValueError(f"Invalid q_head_type: {q_head_type}")

        act = get_act_func(activation)

        self.backbone = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            act(),
            layer_init(nn.Linear(256, 256)),
            act(),
            layer_init(nn.Linear(256, 256)),
            act(),
        )
        self.actor_mean = layer_init(
            nn.Linear(256, self.num_action_chunks * action_dim), std=0.01 * np.sqrt(2)
        )
        if self.independent_std:
            self.actor_logstd = nn.Parameter(
                torch.ones(1, self.num_action_chunks * action_dim) * -0.5
            )
        else:
            self.actor_logstd = nn.Linear(256, self.num_action_chunks * action_dim)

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
        return {"states": env_obs["states"].to(device)}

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
        states = data["states"]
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
        feat = self.backbone(obs["states"])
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

    def configure_actor_critic(self, cfg: DictConfig) -> None:
        """Configure optional MLP features independently of the PPO objective."""
        self.clip_actions = cfg.get("clip_actions", False)
        if cfg.get("normalize_observations", False):
            self.obs_stats = RunningMoments(cfg.obs_dim)
        if cfg.get("normalize_values", False):
            self.value_stats = RunningMoments(
                self.num_action_chunks, per_feature_count=self.num_action_chunks > 1
            )
        self.shared_actor_critic = cfg.get("shared_actor_critic", False)
        if not self.shared_actor_critic:
            return
        self.backbone = nn.Sequential(
            nn.Linear(self.obs_dim, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
        )
        self.actor_mean = nn.Linear(128, self.num_action_chunks * self.action_dim)
        self.value_head = nn.Linear(128, self.num_action_chunks)
        with torch.no_grad():
            self.actor_logstd.zero_()

    def _normalize_policy_obs(self, states: torch.Tensor) -> torch.Tensor:
        return (
            self.obs_stats.normalize(states) if self.obs_stats is not None else states
        )

    def _value_prediction(
        self, states: torch.Tensor, *, normalized: bool = False
    ) -> torch.Tensor:
        features = self.backbone(states) if self.shared_actor_critic else states
        values = self.value_head(features)
        if self.value_stats is not None and not normalized:
            return self.value_stats.denormalize(values)
        return values

    def default_forward(
        self,
        forward_inputs,
        compute_logprobs=True,
        compute_entropy=True,
        compute_values=True,
        compute_action_means=False,
        compute_action_distribution=False,
        normalized_values=False,
        **kwargs,
    ):
        states = forward_inputs["states"]
        output_dict = {}
        if (
            compute_logprobs
            or compute_entropy
            or compute_action_means
            or compute_action_distribution
        ):
            action_mean, action_logstd = self._action_parameters(states)
            probs = Normal(action_mean, torch.exp(action_logstd))
            if compute_logprobs:
                output_dict["logprobs"] = probs.log_prob(forward_inputs["action"])
            if compute_entropy:
                output_dict["entropy"] = probs.entropy()
            if compute_action_means or compute_action_distribution:
                output_dict["action_means"] = action_mean
            if compute_action_distribution:
                output_dict["action_logstd"] = action_logstd
        if compute_values:
            output_dict["values"] = (
                self._predict_values(states, normalized=True)
                if normalized_values
                else self._predict_values(states)
            )
        return output_dict

    def _predict_values(
        self, states: torch.Tensor, *, normalized: bool = False
    ) -> torch.Tensor:
        if not self.has_value_head:
            raise NotImplementedError
        return self._value_prediction(
            self._normalize_policy_obs(states), normalized=normalized
        )

    def _action_parameters(
        self, states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(self._normalize_policy_obs(states))
        action_mean = self.actor_mean(feat)
        if self.independent_std:
            action_logstd = self.actor_logstd.expand_as(action_mean)
        else:
            action_logstd = self.actor_logstd(feat)
        return action_mean, action_logstd

    def _sample_actions(
        self, states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        action_mean, action_logstd = self._action_parameters(states)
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
        distribution: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        action_mean, action_logstd = self._sample_actions(states)
        if distribution is not None:
            distribution["old_action_mean"] = action_mean
            distribution["old_action_logstd"] = action_logstd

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
            chunk_values = self._predict_values(states)
        else:
            chunk_values = torch.zeros_like(chunk_logprobs[..., :1])

        return action, chunk_actions, chunk_logprobs, chunk_values

    def rollout_action_kwargs(
        self, mode: Literal["train", "eval"], sampling_kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        return {"mode": mode, "return_obs": not self.has_q_head}

    def _preprocess_action_obs(self, env_obs, mode):
        return self.preprocess_env_obs(env_obs=env_obs)

    @torch.inference_mode()
    def predict_action_batch(
        self,
        env_obs,
        calculate_logprobs=True,
        calculate_values=True,
        return_obs=True,
        return_action_distribution=False,
        mode="train",
        **kwargs,
    ):
        env_obs = self._preprocess_action_obs(env_obs, mode)

        forward_inputs = {}
        action, chunk_actions, chunk_logprobs, chunk_values = self._generate_actions(
            env_obs["states"],
            mode=mode,
            calculate_values=calculate_values,
            distribution=forward_inputs if return_action_distribution else None,
        )
        if self.clip_actions:
            chunk_actions = chunk_actions.clamp(-1, 1)
        forward_inputs.update(action=action, model_action=action)
        if return_obs:
            forward_inputs["states"] = env_obs["states"]

        result = {
            "prev_logprobs": chunk_logprobs,
            "prev_values": chunk_values,
            "forward_inputs": forward_inputs,
        }
        if "episode_masks" in env_obs:
            result["episode_masks"] = env_obs["episode_masks"]
        return chunk_actions, result

    def sac_q_forward(self, obs, actions, shared_feature=None, detach_encoder=False):
        return self.q_head(obs["states"], actions)

    def crossq_q_forward(
        self,
        obs,
        actions,
        next_obs=None,
        next_actions=None,
        shared_feature=None,
        detach_encoder=False,
    ):
        return self.q_head(
            obs["states"],
            actions,
            next_state_features=next_obs["states"] if next_obs is not None else None,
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

        def action_generation_func(
            inputs: dict[str, torch.Tensor],
        ) -> dict[str, torch.Tensor]:
            action, chunk_actions, chunk_logprobs, chunk_values = (
                self._generate_actions(
                    inputs["states"],
                    mode=mode,
                    calculate_values=calculate_values,
                    use_rsample=True,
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
            distribution: dict[str, torch.Tensor] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            if distribution is not None:
                return self._eager_generate_actions(
                    states, mode, calculate_values, distribution=distribution
                )
            expected_batch_size = (
                train_batch_size if mode == "train" else eval_batch_size
            )
            if states.shape[0] != expected_batch_size:
                return self._eager_generate_actions(states, mode, calculate_values)
            graph_name = f"action_generation_{self.independent_std}_{self.final_tanh}_{mode}_{calculate_values}"
            inputs = {"states": states}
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
