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

from typing import Any

import torch
import torch.nn.functional as F
from torch.distributions.normal import Normal

from rlinf.models.embodiment.mlp_policy.heads import _ActionBound
from rlinf.models.embodiment.mlp_policy.mlp_policy import MLPPolicy


class RLTMLPPolicy(MLPPolicy):
    """MLP actor-critic policy for standard RLT Stage 2 heads.

    Actor input follows RLT: reference action chunk, RL token feature, and
    proprioceptive state. Critic input follows RLT: action chunk, RL token
    feature, and proprioceptive state.

    Action bounding is configurable via ``action_bound`` (``"none"``,
    ``"clamp"``, or ``"tanh"``) and defaults to ``"none"`` so physical action
    spaces (e.g., radians/meters matching Stage 1 unnormalized ``ref_chunk``)
    are not silently squashed into ``(-1, 1)``.
    """

    def __init__(
        self,
        z_dim: int,
        proprio_dim: int,
        action_dim: int,
        num_action_chunks: int,
        ref_num_action_chunks: int | None = None,
        add_q_head: bool = True,
        q_head_type: str = "default",
        fixed_std: float = 0.002,
        action_bound: str = "none",
        action_low: Any = None,
        action_high: Any = None,
        residual_to_ref: bool = False,
        residual_scale: float | None = None,
    ):
        if not add_q_head:
            raise ValueError(
                "RLTMLPPolicy requires add_q_head=True for actor-critic training."
            )
        z_dim = int(z_dim)
        proprio_dim = int(proprio_dim)
        step_action_dim = int(action_dim)
        chunk_len = int(num_action_chunks)
        ref_chunk_len = (
            chunk_len if ref_num_action_chunks is None else int(ref_num_action_chunks)
        )
        if ref_chunk_len < chunk_len:
            raise ValueError(
                "ref_num_action_chunks must be >= num_action_chunks, got "
                f"{ref_chunk_len} < {chunk_len}."
            )
        flat_action_dim = chunk_len * step_action_dim

        actor_obs_dim = z_dim + proprio_dim + flat_action_dim
        critic_obs_dim = z_dim + proprio_dim

        super().__init__(
            obs_dim=actor_obs_dim,
            action_dim=flat_action_dim,
            num_action_chunks=1,
            add_value_head=False,
            add_q_head=add_q_head,
            q_head_type=q_head_type,
            critic_obs_dim=critic_obs_dim,
        )
        self.z_dim = z_dim
        self.proprio_dim = proprio_dim
        self.step_action_dim = step_action_dim
        self.chunk_len = chunk_len
        self.ref_chunk_len = ref_chunk_len
        self.flat_action_dim = flat_action_dim
        self.fixed_std = float(fixed_std)
        if self.fixed_std <= 0:
            raise ValueError(f"fixed_std must be positive, got {self.fixed_std}.")
        self.action_bound = _ActionBound(
            mode=action_bound,
            action_dim=flat_action_dim,
            action_low=action_low,
            action_high=action_high,
        )
        self.residual_to_ref = bool(residual_to_ref)
        if residual_scale is not None:
            residual_scale = float(residual_scale)
            if residual_scale <= 0.0:
                raise ValueError(
                    f"residual_scale must be positive, got {residual_scale}."
                )
        self.residual_scale = residual_scale

    def preprocess_env_obs(self, env_obs: dict[str, Any]) -> dict[str, Any]:
        device = next(self.parameters()).device
        processed = {}
        for key, value in env_obs.items():
            processed[key] = value.to(device) if torch.is_tensor(value) else value
        return processed

    @staticmethod
    def _flatten_batch(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.dim() <= 2:
            return tensor
        return tensor.reshape(tensor.shape[0], -1)

    def _get_z(self, obs: dict) -> torch.Tensor:
        return self._flatten_batch(obs["z_rl"])

    def _get_proprio(self, obs: dict) -> torch.Tensor:
        return self._flatten_batch(obs["proprio"])

    def _get_ref_chunk(self, obs: dict) -> torch.Tensor:
        ref_chunk = self._flatten_batch(obs["ref_chunk"]).reshape(
            obs["ref_chunk"].shape[0], -1, self.step_action_dim
        )
        ref_chunk = ref_chunk[:, : self.chunk_len]
        return ref_chunk.reshape(ref_chunk.shape[0], -1)

    def _maybe_drop_reference(
        self,
        ref_chunk: torch.Tensor,
        reference_dropout_prob: float,
    ) -> torch.Tensor:
        if reference_dropout_prob <= 0:
            return ref_chunk
        keep_prob = 1.0 - float(reference_dropout_prob)
        keep_mask = (
            torch.rand((ref_chunk.shape[0], 1), device=ref_chunk.device) < keep_prob
        )
        return ref_chunk * keep_mask.to(dtype=ref_chunk.dtype)

    def _actor_state(
        self,
        obs: dict,
        *,
        apply_reference_dropout: bool = False,
        reference_dropout_prob: float = 0.0,
    ) -> torch.Tensor:
        ref_chunk = self._get_ref_chunk(obs)
        if apply_reference_dropout:
            ref_chunk = self._maybe_drop_reference(ref_chunk, reference_dropout_prob)
        return torch.cat([ref_chunk, self._get_z(obs), self._get_proprio(obs)], dim=-1)

    def _critic_state(self, obs: dict) -> torch.Tensor:
        return torch.cat([self._get_z(obs), self._get_proprio(obs)], dim=-1)

    def _format_chunk_actions(self, actions: torch.Tensor) -> torch.Tensor:
        return actions.reshape(-1, self.chunk_len, self.step_action_dim)

    def _apply_residual(
        self, raw_mean: torch.Tensor, ref_chunk: torch.Tensor
    ) -> torch.Tensor:
        if not self.residual_to_ref:
            return raw_mean
        delta = (
            self.residual_scale * torch.tanh(raw_mean)
            if self.residual_scale is not None
            else raw_mean
        )
        return ref_chunk + delta

    def sac_forward(
        self,
        obs: dict[str, torch.Tensor],
        apply_reference_dropout: bool = False,
        reference_dropout_prob: float | None = 0.0,
        deterministic: bool = False,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        del kwargs
        ref_chunk = self._get_ref_chunk(obs)
        actor_ref = (
            self._maybe_drop_reference(ref_chunk, float(reference_dropout_prob or 0.0))
            if apply_reference_dropout
            else ref_chunk
        )
        actor_state = torch.cat(
            [actor_ref, self._get_z(obs), self._get_proprio(obs)], dim=-1
        )
        feat = self.backbone(actor_state)
        action_mean = self._apply_residual(self.actor_mean(feat), ref_chunk)
        action_std = torch.full_like(action_mean, self.fixed_std)
        probs = Normal(action_mean, action_std)
        raw_action = action_mean if deterministic else probs.rsample()
        chunk_logprobs = probs.log_prob(raw_action)
        action = self.action_bound(raw_action)
        return action, chunk_logprobs, None

    def sac_q_forward(
        self,
        obs: dict[str, torch.Tensor],
        actions: torch.Tensor,
        shared_feature: Any = None,
        detach_encoder: bool = False,
    ) -> torch.Tensor:
        del shared_feature
        critic_state = self._critic_state(obs)
        if detach_encoder:
            critic_state = critic_state.detach()
        return self.q_head(critic_state, self._flatten_batch(actions))

    def crossq_q_forward(
        self,
        obs: dict[str, torch.Tensor],
        actions: torch.Tensor,
        next_obs: dict[str, torch.Tensor] | None = None,
        next_actions: torch.Tensor | None = None,
        shared_feature: Any = None,
        detach_encoder: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del shared_feature
        critic_state = self._critic_state(obs)
        next_critic_state = (
            self._critic_state(next_obs) if next_obs is not None else None
        )
        if detach_encoder:
            critic_state = critic_state.detach()
            if next_critic_state is not None:
                next_critic_state = next_critic_state.detach()
        return self.q_head(
            critic_state,
            self._flatten_batch(actions),
            next_state_features=next_critic_state,
            next_action_features=(
                self._flatten_batch(next_actions) if next_actions is not None else None
            ),
        )

    def crossq_forward(
        self, obs: dict[str, torch.Tensor], **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        return self.sac_forward(obs, **kwargs)

    def sft_forward(self, data: dict[str, Any], **kwargs: Any) -> torch.Tensor:
        del kwargs
        obs = data["obs"] if "obs" in data else data
        target_actions = self._flatten_batch(
            data["action"] if "action" in data else data["actions"]
        )
        ref_chunk = self._get_ref_chunk(obs)
        actor_state = torch.cat(
            [ref_chunk, self._get_z(obs), self._get_proprio(obs)], dim=-1
        )
        action_mean = self._apply_residual(
            self.actor_mean(self.backbone(actor_state)), ref_chunk
        )
        pred_actions = self.action_bound(action_mean)
        return F.mse_loss(pred_actions, target_actions, reduction="none")

    @torch.inference_mode()
    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        calculate_logprobs: bool = True,
        calculate_values: bool = True,
        return_obs: bool = True,
        mode: str = "train",
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        del calculate_logprobs, calculate_values, kwargs
        obs = self.preprocess_env_obs(env_obs=env_obs)
        action, chunk_logprobs, _ = self.sac_forward(
            obs, deterministic=(mode == "eval")
        )
        chunk_actions = self._format_chunk_actions(action)

        forward_inputs = {"action": action, "model_action": action}
        if return_obs:
            forward_inputs.update(obs)

        result = {
            "prev_logprobs": chunk_logprobs,
            "prev_values": torch.zeros_like(chunk_logprobs[..., :1]),
            "forward_inputs": forward_inputs,
        }
        return chunk_actions, result

    def set_critic_requires_grad(self, requires_grad: bool) -> None:
        """Set critic parameter trainability."""
        for parameter in self.q_head.parameters():
            parameter.requires_grad_(requires_grad)
