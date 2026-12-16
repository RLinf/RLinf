# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, Literal, Sequence

import torch
import torch.nn.functional as F

from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.models.embodiment.modules.compact_encoders import (
    CompactMultiQHead,
    CompactStateEncoder,
    LightweightImageEncoder64,
)
from rlinf.models.embodiment.modules.gaussian_policy import GaussianPolicy
from rlinf.models.embodiment.openpi.env_io import EnvIO
from rlinf.models.embodiment.openpi.pi0 import Pi0
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
from rlinf.utils.nested_dict_process import select_nested_rows

if TYPE_CHECKING:
    from rlinf.data.schema.embodied_types import Trajectory


@dataclasses.dataclass(frozen=True)
class Pi0DSRLConfig:
    state_dim: int = 8
    action_noise_dim: int = 32
    num_q_heads: int = 10
    image_latent_dim: int = 64
    state_latent_dim: int = 64
    hidden_dims: tuple[int, ...] = (128, 128, 128)
    architecture: str = "compact"
    color_jitter: bool = True


class Pi0DSRL(EnvIO, Pi0):
    """Off-policy DSRL: SAC in noise space with a frozen Pi0 decoder."""

    def __init__(
        self,
        config: Pi0Config,
        *,
        num_steps: int = 10,
        action_env_dim: int | None = None,
        action_chunk: int | None = None,
        config_name: str = "",
        state_indices: Sequence[int] | None = None,
        dsrl_cfg: Pi0DSRLConfig | None = None,
    ):
        super().__init__(
            config,
            num_steps=num_steps,
            action_env_dim=action_env_dim,
            action_chunk=action_chunk,
            config_name=config_name,
            state_indices=state_indices,
        )
        cfg = dsrl_cfg or Pi0DSRLConfig()
        self.dsrl_cfg = cfg
        if cfg.architecture not in ("compact", "reference"):
            raise ValueError(
                f"Expected DSRL architecture compact or reference; got {cfg.architecture!r}"
            )
        if cfg.architecture == "reference":
            from rlinf.models.embodiment.openpi.tasks.dsrl_reference import (
                DSRLReferenceGaussianPolicy,
                DSRLReferenceImageEncoder,
                DSRLReferenceQEnsemble,
            )

            self.actor_image_encoder = DSRLReferenceImageEncoder(cfg.image_latent_dim)
            self.critic_image_encoder = DSRLReferenceImageEncoder(cfg.image_latent_dim)
            self.actor_state_encoder = torch.nn.Identity()
            self.critic_state_encoder = torch.nn.Identity()
            self.dsrl_action_noise_net = DSRLReferenceGaussianPolicy(
                cfg.image_latent_dim + cfg.state_dim,
                cfg.action_noise_dim,
                cfg.hidden_dims,
                self.action_horizon,
            )
            self.q_head = DSRLReferenceQEnsemble(
                cfg.state_dim,
                cfg.image_latent_dim,
                cfg.action_noise_dim,
                cfg.hidden_dims,
                cfg.num_q_heads,
            )
            for module in (
                self.actor_image_encoder,
                self.critic_image_encoder,
                self.dsrl_action_noise_net,
                self.q_head,
            ):
                module.float()
            self.register_buffer("dsrl_updates", torch.zeros((), dtype=torch.long))
            self._mark_fsdp_wrap_names()
            return
        dsrl_dtype = torch.bfloat16
        input_dim = cfg.state_latent_dim + cfg.image_latent_dim
        self.dsrl_action_noise_net = GaussianPolicy(
            input_dim=input_dim,
            output_dim=cfg.action_noise_dim,
            hidden_dims=cfg.hidden_dims,
            low=None,
            high=None,
            action_horizon=self.action_horizon,
        ).to(dtype=dsrl_dtype)
        self.actor_image_encoder = LightweightImageEncoder64(
            num_images=1, latent_dim=cfg.image_latent_dim, image_size=64
        ).to(dtype=dsrl_dtype)
        self.actor_state_encoder = CompactStateEncoder(
            state_dim=cfg.state_dim, hidden_dim=cfg.state_latent_dim
        ).to(dtype=dsrl_dtype)
        self.critic_image_encoder = LightweightImageEncoder64(
            num_images=1, latent_dim=cfg.image_latent_dim, image_size=64
        ).to(dtype=dsrl_dtype)
        self.critic_state_encoder = CompactStateEncoder(
            state_dim=cfg.state_dim, hidden_dim=cfg.state_latent_dim
        ).to(dtype=dsrl_dtype)
        self.q_head = CompactMultiQHead(
            state_dim=cfg.state_latent_dim,
            image_dim=cfg.image_latent_dim,
            action_dim=cfg.action_noise_dim,
            hidden_dims=cfg.hidden_dims,
            num_q_heads=cfg.num_q_heads,
            output_dim=1,
        ).to(dtype=dsrl_dtype)
        self._mark_fsdp_wrap_names()

    @property
    def _no_split_modules(self) -> list[str] | None:
        names = super()._no_split_modules or []
        if self.dsrl_cfg.architecture == "reference":
            dsrl_names = [
                "DSRLReferenceGaussianPolicy",
                "DSRLReferenceImageEncoder",
                "DSRLReferenceQEnsemble",
            ]
        else:
            dsrl_names = [
                "GaussianPolicy",
                "CompactMultiQHead",
                "LightweightImageEncoder64",
                "CompactStateEncoder",
            ]
        return list(names) + dsrl_names

    def _normalize_dsrl_obs(self, obs: dict[str, Any]) -> dict[str, Any]:
        if "images" in obs:
            return obs
        if "main_images" in obs:
            normalized = {"images": [obs["main_images"]], "states": obs["states"]}
            if self.dsrl_cfg.architecture == "reference" and "dsrl_pixels" in obs:
                normalized["dsrl_pixels"] = obs["dsrl_pixels"]
            return normalized
        raise ValueError(
            f"Invalid DSRL obs format: {obs.keys()}. Expected 'images' or 'main_images'."
        )

    def _preprocess_dsrl_images(self, images, train=False):
        del train
        agentview_img = images[0] if isinstance(images, list) else images
        if agentview_img.shape[-1] == 3:
            agentview_img = agentview_img.permute(0, 3, 1, 2)
        if agentview_img.dtype == torch.uint8:
            agentview_img = agentview_img.float() / 255.0
        elif agentview_img.min() < 0:
            agentview_img = (agentview_img + 1.0) / 2.0
        agentview_img = agentview_img.clamp(0.0, 1.0)
        resized = F.interpolate(
            agentview_img, size=(64, 64), mode="bilinear", align_corners=False
        )
        return (resized * 2.0 - 1.0).unsqueeze(1)

    def _preprocess_states(self, states):
        if states.dim() > 2:
            states = states.reshape(states.shape[0], -1)
        return states.to(torch.bfloat16)

    def _actor_features(self, obs: dict[str, Any], train: bool = False):
        obs = self._normalize_dsrl_obs(obs)
        if self.dsrl_cfg.architecture == "reference":
            pixels, states = self._reference_inputs(obs)
            return torch.cat([self.actor_image_encoder(pixels), states], dim=-1)
        images = self._preprocess_dsrl_images(obs["images"], train=train)
        states = self._preprocess_states(obs["states"])
        device = next(self.actor_image_encoder.parameters()).device
        images = images.to(device=device, dtype=torch.bfloat16)
        states = states.to(device=device, dtype=torch.bfloat16)
        image_features = self.actor_image_encoder(images)
        state_features = self.actor_state_encoder(states)
        return torch.cat([state_features, image_features], dim=-1)

    def prepare_sac_trajectories(
        self, trajectories: list[Trajectory]
    ) -> list[Trajectory]:
        """Prepare episode queries for noise-space replay.

        Args:
            trajectories: Collected rollouts with latent actions in forward_inputs.

        Returns:
            Reference episodes through the first done query, inclusive, with
            repeated noise actions and resized pixels. Compact returns the input.
        """
        if self.dsrl_cfg.architecture != "reference":
            return trajectories
        from rlinf.models.embodiment.openpi.tasks.dsrl_reference import prepare_pixels

        result = []
        for trajectory in trajectories:
            for single in trajectory.split(trajectory.rewards.shape[1]):
                length = single.rewards.shape[0]
                for name in ("dones", "terminations", "truncations"):
                    value = getattr(single, name)
                    if value is None:
                        raise ValueError(f"Expected a DSRL {name} tensor; got None")
                    if value.shape[0] == length + 1:
                        value = value[1:]
                    if value.shape[0] != length:
                        raise ValueError(
                            f"Expected {name} time length {length} or {length + 1}; "
                            f"got shape {tuple(value.shape)}"
                        )
                    setattr(single, name, value)
                done = (single.terminations | single.truncations).flatten(1).any(-1)
                indices = done.nonzero()
                keep = int(indices[0, 0]) + 1 if len(indices) else length
                for name in single.__dataclass_fields__:
                    value = getattr(single, name)
                    if isinstance(value, torch.Tensor):
                        setattr(single, name, value[:keep].contiguous())
                    elif isinstance(value, dict):
                        setattr(
                            single,
                            name,
                            select_nested_rows(value, slice(keep)),
                        )
                noise = single.forward_inputs.get("action")
                noise_dim = self.dsrl_cfg.action_noise_dim
                if noise is None or noise.ndim != 4 or noise.shape[-1] != noise_dim:
                    raise ValueError(
                        f"Expected DSRL latent noise shaped [T,B,H,{noise_dim}]; "
                        f"got {None if noise is None else tuple(noise.shape)}"
                    )
                if not torch.equal(noise, noise[:, :, :1].expand_as(noise)):
                    raise ValueError(
                        "Expected identical noise across the horizon; "
                        f"got unequal slices in shape {tuple(noise.shape)}"
                    )
                single.actions = noise[:, :, :1].contiguous()
                single.forward_inputs = {}
                for name in ("curr_obs", "next_obs"):
                    obs = getattr(single, name)
                    pixels = prepare_pixels(obs["main_images"].flatten(0, 1))
                    setattr(
                        single,
                        name,
                        {
                            "main_images": pixels.permute(0, 2, 3, 1)
                            .unsqueeze(1)
                            .contiguous(),
                            "states": obs["states"],
                        },
                    )
                result.append(single)
        return result

    def prepare_sac_batch(self, batch: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """Augment each reference observation once for all SAC forward passes.

        Args:
            batch: Device-resident replay microbatch, modified in place.

        Returns:
            The batch and whether model augmentation replaces generic DRQ.
            Reference consumes RNG for current pixels before next pixels;
            compact returns the unchanged batch and False.
        """
        if self.dsrl_cfg.architecture != "reference":
            return batch, False
        from rlinf.models.embodiment.openpi.tasks.dsrl_reference import (
            augment_pixels,
            prepare_pixels,
        )

        for key in ("curr_obs", "next_obs"):
            obs = dict(batch[key])
            images = obs["images"] if "images" in obs else obs["main_images"]
            obs["dsrl_pixels"] = augment_pixels(
                prepare_pixels(images), color_jitter=self.dsrl_cfg.color_jitter
            )
            batch[key] = obs
        return batch, True

    def sac_query_reward(
        self, rewards: torch.Tensor, terminations: torch.Tensor
    ) -> torch.Tensor:
        """Return the immediate query reward without changing the replay microbatch."""
        if self.dsrl_cfg.architecture == "reference":
            from rlinf.models.embodiment.openpi.tasks.dsrl_reference import query_reward

            return query_reward(terminations)
        return rewards[:, :1]

    def select_sac_target_parameter(self, name: str) -> bool | None:
        """Select the reference critic for direct target EMA.

        Args:
            name: Parameter name from the wrapped online model.

        Returns:
            True for reference critic parameters, False for other reference
            parameters, or None to retain compact target-update rules.
        """
        if self.dsrl_cfg.architecture != "reference":
            return None
        return any(part in name for part in ("critic_image_encoder", "q_head"))

    def after_sac_actor_update(self) -> None:
        """Advance the persistent reference counter after the actor/alpha phase."""
        if self.dsrl_cfg.architecture == "reference":
            self.dsrl_updates.add_(1)

    def _reference_inputs(
        self, obs: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from rlinf.models.embodiment.openpi.tasks.dsrl_reference import prepare_pixels

        pixels = obs.get("dsrl_pixels")
        if pixels is None:
            pixels = prepare_pixels(obs["images"])
        device = next(self.actor_image_encoder.parameters()).device
        states = (
            obs["states"]
            .reshape(pixels.shape[0], -1)
            .to(device=device, dtype=torch.float32)
        )
        return pixels.to(device), states

    @torch.no_grad()
    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        mode: Literal["train", "eval"] = "eval",
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        del kwargs
        dsrl_obs = {"images": [env_obs["main_images"]], "states": env_obs["states"]}
        if self.dsrl_cfg.architecture == "reference" and self.dsrl_updates.item() == 0:
            # Before the first optimizer update, collect with the frozen policy's
            # standard Gaussian prior, repeated across the entire horizon.
            state = env_obs["states"]
            noise_actions = torch.randn(
                state.shape[0], 1, self.dsrl_cfg.action_noise_dim, device=self.device
            )
            noise_actions = noise_actions.expand(-1, self.action_horizon, -1)
            noise_logprob = torch.zeros(state.shape[0], device=self.device)
        else:
            noise_actions, noise_logprob, _ = self.sac_forward(
                obs=dsrl_obs, train=False, mode=mode
            )
        observation = self.env_obs_to_observation(env_obs)
        noise = noise_actions.to(dtype=torch.float32)
        if noise.shape[-1] != self.action_dim:
            pad = self.action_dim - noise.shape[-1]
            if pad < 0:
                noise = noise[..., : self.action_dim]
            else:
                noise = F.pad(noise, (0, pad))
        actions, result = self._predict_eval(observation, noise=noise)
        result["prev_logprobs"] = noise_logprob
        # SAC trains on noise, not the decoded env action. Keep the unflattened
        # [B, H, noise_dim] tensor so ``sac_q_forward`` can take ``actions[:, 0]``.
        result["forward_inputs"]["action"] = noise_actions
        return actions, result

    def forward(self, forward_type: ForwardType = ForwardType.SAC, **kwargs):
        if forward_type == ForwardType.SAC:
            return self.sac_forward(**kwargs)
        if forward_type == ForwardType.SAC_Q:
            return self.sac_q_forward(**kwargs)
        raise NotImplementedError(
            f"{type(self).__name__} only supports SAC / SAC_Q; got {forward_type!r}."
        )

    def sac_forward(
        self, obs=None, data=None, train=False, return_dist_params=False, **kwargs
    ):
        if obs is None:
            obs = data.get("obs", data) if data is not None else kwargs.get("obs", {})
        features = self._actor_features(obs, train=train)
        if self.dsrl_cfg.architecture == "reference":
            return self.dsrl_action_noise_net(
                features, return_dist_params=return_dist_params
            )
        action_noise, logprobs = self.dsrl_action_noise_net.sample(
            features, deterministic=kwargs.get("mode", "train") == "eval"
        )
        dist_params = None
        if return_dist_params:
            dist = self.dsrl_action_noise_net.forward(features)
            dist_params = (dist.mean, dist.stddev)
        return action_noise, logprobs, dist_params

    def sac_q_forward(
        self,
        obs=None,
        data=None,
        actions=None,
        detach_encoder=False,
        train=False,
        **kwargs,
    ):
        if obs is None:
            obs = data.get("obs", data) if data is not None else kwargs.get("obs", {})
        if actions is None:
            actions = kwargs.get("actions")
        obs = self._normalize_dsrl_obs(obs)
        if self.dsrl_cfg.architecture == "reference":
            pixels, states = self._reference_inputs(obs)
            features = self.critic_image_encoder(pixels)
            if detach_encoder:
                features = features.detach()
            actions = actions[:, 0] if actions.ndim == 3 else actions
            return self.q_head(
                states, features, actions.to(device=states.device, dtype=torch.float32)
            )
        images = self._preprocess_dsrl_images(obs["images"], train=train)
        states = self._preprocess_states(obs["states"])
        device = next(self.critic_image_encoder.parameters()).device
        images = images.to(device=device, dtype=torch.bfloat16)
        states = states.to(device=device, dtype=torch.bfloat16)
        actions = actions.to(device=device, dtype=torch.bfloat16)
        image_features = self.critic_image_encoder(images)
        state_features = self.critic_state_encoder(states)
        if detach_encoder:
            image_features = image_features.detach()
            state_features = state_features.detach()
        if actions.dim() == 3:
            actions = actions[:, 0, :]
        return self.q_head(state_features, image_features, actions)
