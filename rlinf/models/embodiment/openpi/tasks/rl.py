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
import random
from typing import Any, Literal, Sequence

import numpy as np
import torch

from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.models.embodiment.modules.value_head import ValueHead
from rlinf.models.embodiment.openpi.env_io import EnvIO
from rlinf.models.embodiment.openpi.kl import (
    KL_CLIP_TRANSITION_MEAN,
    validate_openpi_rl_transition_cfg,
)
from rlinf.models.embodiment.openpi.modules import gemma
from rlinf.models.embodiment.openpi.modules.model import (
    IMAGE_KEYS,
    Observation,
    preprocess_observation,
)
from rlinf.models.embodiment.openpi.pi0 import ImageFeatures, Pi0, ReplayCache
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
from rlinf.models.embodiment.openpi.sampling import rl_sampler
from rlinf.models.embodiment.openpi.transforms.env import repack_env_obs


@dataclasses.dataclass(frozen=True)
class Pi0RLConfig:
    """Static RL knobs read from ``actor.model.openpi`` in YAML."""

    add_value_head: bool = False
    noise_method: str = "flow_ode"
    noise_level: float = 0.0
    noise_logvar_range: tuple[float, float] = (0.08, 0.16)
    joint_logprob: bool = False
    ignore_last: bool = False
    value_after_vlm: bool = False
    value_vlm_mode: str = "mean_token"
    value_head_hidden_sizes: tuple[int, ...] | None = None
    detach_critic_input: bool = False
    chunk_critic_input: bool = False
    train_expert_only: bool = False
    is_nft: bool = False
    rl_mode: str = "default"
    collect_kl_stats: bool = False
    config_name: str = ""

    def __post_init__(self) -> None:
        if self.rl_mode not in {"default", "art"}:
            raise ValueError(
                f"openpi.rl_mode must be 'default' or 'art', got {self.rl_mode!r}"
            )
        if self.rl_mode == "art" and (
            self.is_nft or self.noise_method != "flow_ode" or self.noise_level != 0
        ):
            raise ValueError(
                "OpenPi ART requires is_nft=False, noise_method='flow_ode', "
                "and noise_level=0.0"
            )


PrefixKV = tuple[torch.Tensor, tuple[tuple[torch.Tensor, torch.Tensor], ...]]


def _slice_batch(value: torch.Tensor, count: int) -> torch.Tensor:
    return value[:count].clone() if count < value.shape[0] else value


def _slice_observation(obs: Observation, count: int) -> Observation:
    updates: dict[str, Any] = {}
    for field in dataclasses.fields(obs):
        value = getattr(obs, field.name)
        if isinstance(value, dict):
            updates[field.name] = {k: _slice_batch(v, count) for k, v in value.items()}
        elif torch.is_tensor(value):
            updates[field.name] = _slice_batch(value, count)
    return dataclasses.replace(obs, **updates)


class _DenoiseProbeInputs:
    # This is a leaf for FSDP input casting. The wrapped reference forward
    # already applied its precision policy before preparing these inputs.
    def __init__(
        self,
        chains: torch.Tensor,
        denoise_inds: torch.Tensor,
        observation: Observation,
        *,
        image_features: ImageFeatures | None,
        prefix_kv: PrefixKV | None,
        env_dim: int,
        slice_count: int | None = None,
    ) -> None:
        count = chains.shape[0] if slice_count is None else slice_count
        self.chains = _slice_batch(chains, count)
        self.denoise_inds = _slice_batch(denoise_inds, count)
        self.image_features = (
            tuple(
                (_slice_batch(tok, count), _slice_batch(mask, count))
                for tok, mask in image_features
            )
            if image_features is not None
            else None
        )
        self.prefix_kv = (
            (
                _slice_batch(prefix_kv[0], count),
                tuple(
                    (_slice_batch(k, count), _slice_batch(v, count))
                    for k, v in prefix_kv[1]
                ),
            )
            if prefix_kv is not None
            else None
        )
        self.env_dim = env_dim
        if prefix_kv is not None:
            observation = Observation(
                images={}, image_masks={}, state=_slice_batch(observation.state, count)
            )
        elif image_features is not None:
            observation = _slice_observation(
                dataclasses.replace(observation, images={}, image_masks={}), count
            )
        else:
            observation = _slice_observation(observation, count)
        self.observation = observation


class Pi0RL(EnvIO, Pi0):
    """Flow RL (PPO / GRPO / NFT / ART) inheriting vendored Pi0."""

    def __init__(
        self,
        config: Pi0Config,
        *,
        num_steps: int = 10,
        action_chunk: int | None = None,
        action_env_dim: int | None = None,
        rl_cfg: Pi0RLConfig,
        config_name: str = "",
        state_indices: Sequence[int] | None = None,
    ):
        super().__init__(
            config,
            num_steps=num_steps,
            action_env_dim=action_env_dim,
            action_chunk=action_chunk,
            config_name=config_name or rl_cfg.config_name,
            state_indices=state_indices,
        )
        self.model_action_dim = self.action_dim
        self.rl_cfg = rl_cfg
        self.global_step = 0
        if rl_cfg.collect_kl_stats:
            self.validate_transition_stats_support()
        paligemma_width = gemma.get_config(config.paligemma_variant).width
        action_expert_width = gemma.get_config(config.action_expert_variant).width

        if rl_cfg.add_value_head:
            input_dim = (
                paligemma_width if rl_cfg.value_after_vlm else action_expert_width
            )
            hidden = (1024, 512, 256) if rl_cfg.value_after_vlm else (512, 256, 128)
            if any(
                name in rl_cfg.config_name
                for name in (
                    "pi05_maniskill",
                    "pi05_libero",
                    "pi05_droid_polaris",
                    "pi05_droid_robolab",
                )
            ):
                hidden = (1024, 512, 256)
            if rl_cfg.value_head_hidden_sizes is not None:
                hidden = tuple(rl_cfg.value_head_hidden_sizes)
            # Stay fp32 like OpenPI: action/value heads sit outside
            # paligemma_with_expert and are never converted to bf16.
            self.value_head = ValueHead(
                input_dim=input_dim,
                hidden_sizes=hidden,
                output_dim=1,
                activation="relu",
                bias_last=True,
            )

        if rl_cfg.noise_method == "flow_noise":
            from rlinf.models.embodiment.modules.explore_noise_net import (
                ExploreNoiseNet,
            )

            self.noise_head = ExploreNoiseNet(
                in_dim=action_expert_width,
                out_dim=self.model_action_dim,
                hidden_dims=[128, 64],
                activation_type="tanh",
                noise_logvar_range=list(rl_cfg.noise_logvar_range),
                noise_scheduler_type="learn",
            )

        if config.batch_invariant_ops:
            from rlinf.models.embodiment.openpi.modules.batch_invariant import (
                replace_linear_modules,
            )

            if rl_cfg.add_value_head:
                replace_linear_modules(self.value_head)
            if rl_cfg.noise_method == "flow_noise":
                replace_linear_modules(self.noise_head)

        self._mark_fsdp_wrap_names()

    def train(self, mode: bool = True) -> Pi0RL:
        """Keep the frozen vision encoder identical in rollout and actor replay."""
        super().train(mode)
        if self.rl_cfg.train_expert_only:
            self.img.eval()
        return self

    @property
    def _no_split_modules(self) -> list[str] | None:
        names = list(super()._no_split_modules or [])
        if self.rl_cfg.add_value_head:
            names.append("ValueHead")
        if self.rl_cfg.noise_method == "flow_noise":
            names.append("ExploreNoiseNet")
        return names

    def set_global_step(self, global_step: int) -> None:
        self.global_step = int(global_step)

    def validate_transition_stats_support(self) -> None:
        """Require one stochastic Flow-SDE transition per action chunk."""
        validate_openpi_rl_transition_cfg(self.rl_cfg, self.num_steps)

    def enable_transition_stats(self) -> None:
        """Validate Flow-SDE support and emit rollout transition mean for KL clipping."""
        self.validate_transition_stats_support()
        self.rl_cfg = dataclasses.replace(self.rl_cfg, collect_kl_stats=True)

    def _build_prefix_cache_for_actor(
        self,
        observation: Observation,
        *,
        return_prefix: bool = True,
        image_features: ImageFeatures | None = None,
        prefix_kv: PrefixKV | None = None,
    ):
        """Prefix KV for actor recompute.

        ``train_expert_only`` freezes the VLM, so prefix must not record
        autograd. OpenPI gets this for free: paligemma is a separate module
        with ``requires_grad=False``. Here expert-0/1 share an FSDP Block, so
        a training prefix forward would keep 18 layers of fp32 attention
        (~2.5GiB/layer at micro_batch=128) and OOM. When the VLM is trained,
        prefix stays in the graph.
        """
        if prefix_kv is not None:
            prefix_mask, kv_cache = prefix_kv
            return None, prefix_mask, kv_cache

        with torch.set_grad_enabled(
            torch.is_grad_enabled() and not self.rl_cfg.train_expert_only
        ):
            return self.build_prefix_cache(
                observation, return_prefix=return_prefix, image_features=image_features
            )

    @torch.no_grad()
    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        mode: Literal["train", "eval"] = "eval",
        compute_values: bool = True,
        *,
        noise: torch.Tensor | None = None,
        rng: torch.Generator | None = None,
        art_anchor_noise: torch.Tensor | None = None,
        env_name: str | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Sample action chunks; ``art_anchor_noise`` adds ``art_anchor`` in ART train mode."""
        del kwargs
        io_spec = self._env_io(env_name)
        repack_name = self.config_name if io_spec is None else io_spec.config_name
        repacked = repack_env_obs(
            repack_name,
            env_obs,
            select_state=self._select_configured_state,
        )
        observation = self._observation_dict_to_device(
            self.input_transform(repacked, transpose=False, env_name=env_name)
        )
        if mode == "eval":
            return self._predict_eval(
                observation, noise=noise, rng=rng, env_name=env_name
            )
        actions, result = self._predict_train(
            observation,
            noise=noise,
            rng=rng,
            compute_values=compute_values,
            art_anchor_noise=art_anchor_noise,
            env_name=env_name,
        )
        # Match OpenPI: stash raw env obs so the actor can re-transform.
        result["forward_inputs"].update(_clone_replay_obs(repacked))
        return actions, result

    def _predict_train(
        self,
        observation: Observation,
        *,
        noise: torch.Tensor | None,
        rng: torch.Generator | None,
        compute_values: bool,
        art_anchor_noise: torch.Tensor | None = None,
        env_name: str | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        rl_cfg = self.rl_cfg
        if rl_cfg.collect_kl_stats:
            self.validate_transition_stats_support()
        device = self.device
        io_spec = self._env_io(env_name)
        env_dim = self.action_env_dim if io_spec is None else io_spec.action_env_dim
        observation = preprocess_observation(observation, train=False)
        B = observation.state.shape[0]
        num_steps = self.num_steps

        if noise is None:
            noise = torch.randn(
                B,
                self.action_horizon,
                self.model_action_dim,
                device=device,
                dtype=torch.float32,
                generator=rng,
            )

        prefix_out, prefix_mask, kv_cache = self.build_prefix_cache(observation)
        vlm_value = None
        if rl_cfg.add_value_head and rl_cfg.value_after_vlm:
            vlm_value = rl_sampler.value_from_prefix(
                self.value_head, prefix_out, prefix_mask, mode=rl_cfg.value_vlm_mode
            )

        collect_nft = rl_cfg.is_nft
        collect_art = rl_cfg.rl_mode == "art"
        if art_anchor_noise is not None and not collect_art:
            raise ValueError(
                "art_anchor_noise requires openpi.rl_mode='art', "
                f"got {rl_cfg.rl_mode!r}."
            )
        if rl_cfg.joint_logprob or collect_nft or collect_art:
            chosen_per_step = torch.arange(num_steps, device=device)
            denoise_inds = chosen_per_step[None].expand(B, -1).contiguous()
        else:
            hi = num_steps - 2 if rl_cfg.ignore_last else num_steps - 1
            chosen = random.randint(0, max(hi, 0))
            denoise_inds = torch.full(
                (B, num_steps), chosen, device=device, dtype=torch.long
            )

        nft_state = self._init_nft_state(collect_nft, noise, num_steps, device)
        timesteps = rl_sampler.get_timesteps(num_steps, device)
        idx_step = torch.empty(B, device=device, dtype=torch.long)
        chains = [noise]
        log_probs: list[torch.Tensor] = []
        suffix_values: list[torch.Tensor] = []
        transition_stats = None
        x_t = noise

        if rl_cfg.joint_logprob:
            log_probs.append(
                rl_sampler.gaussian_logprob(
                    x_t, torch.zeros_like(x_t), torch.ones_like(x_t)
                )
            )

        for idx in range(num_steps):
            selected = idx == int(denoise_inds[0, idx].item())
            method = rl_cfg.noise_method if selected else "flow_ode"
            t_val = float(timesteps[idx].item())
            t_tensor = torch.full((B,), t_val, device=device, dtype=torch.float32)
            suffix_act = self.run_suffix(
                observation, x_t, t_tensor, kv_cache, prefix_mask
            )
            v_t = self.velocity_from_suffix(suffix_act).to(torch.float32)
            noise_std = None
            if method == "flow_noise":
                noise_std = self.noise_head(suffix_act).to(torch.float32)
            idx_step.fill_(idx)
            x_t_mean, x_t_std = rl_sampler.sample_mean_var(
                x_t.to(torch.float32),
                v_t,
                idx_step,
                noise_method=method,
                noise_level=rl_cfg.noise_level,
                num_steps=num_steps,
                noise_std=noise_std,
            )
            if rl_cfg.collect_kl_stats and selected:
                transition_stats = (
                    x_t_mean[:, : self.action_chunk, :env_dim]
                    .detach()
                    .float()
                    .contiguous()
                )
            x_t_prev = x_t
            step_noise = torch.randn(
                x_t.shape, device=device, dtype=torch.float32, generator=rng
            )
            x_t = x_t_mean + step_noise * x_t_std
            self._update_nft_state(nft_state, idx, x_t_prev, v_t, x_t, method)
            log_probs.append(rl_sampler.gaussian_logprob(x_t, x_t_mean, x_t_std))
            chains.append(x_t)
            if compute_values and rl_cfg.add_value_head and not rl_cfg.value_after_vlm:
                suffix_values.append(
                    rl_sampler.value_from_suffix(
                        self.value_head,
                        suffix_act,
                        action_chunk=self.action_chunk,
                        chunk_critic_input=rl_cfg.chunk_critic_input,
                        detach_critic_input=rl_cfg.detach_critic_input,
                    )
                )

        x_0 = x_t
        chains_tensor = torch.stack(chains, dim=1).contiguous()
        log_probs_stacked = torch.stack(log_probs, dim=1)
        log_probs_stacked = log_probs_stacked[:, :, : self.action_chunk, :env_dim]
        if rl_cfg.joint_logprob:
            log_probs_picked = log_probs_stacked.mean(dim=1)
        else:
            log_probs_picked = log_probs_stacked[
                torch.arange(B, device=device), denoise_inds[:, 0]
            ]
        log_probs_picked = log_probs_picked.float().contiguous()

        if vlm_value is not None:
            prev_values = vlm_value[:, None].float().contiguous()
        elif suffix_values:
            prev_values = torch.stack(suffix_values, dim=1).mean(dim=1, keepdim=True)
        else:
            prev_values = torch.zeros((B, 1), device=device, dtype=torch.float32)

        actions = self.decode_actions(x_0, observation.state, env_name=env_name)

        forward_inputs: dict[str, torch.Tensor] = {
            "chains": chains_tensor,
            "denoise_inds": denoise_inds,
            "tokenized_prompt": observation.tokenized_prompt.contiguous(),
            "tokenized_prompt_mask": observation.tokenized_prompt_mask.contiguous(),
            "action": actions.reshape(B, -1).contiguous(),
            "model_action": x_0.reshape(B, -1).contiguous(),
        }
        if nft_state is not None:
            forward_inputs.update(nft_state)
            forward_inputs["nft_x0"] = x_0.detach()
        if collect_art:
            forward_inputs.update(
                art_endpoint=x_0[:, : self.action_chunk, :env_dim]
                .detach()
                .contiguous(),
                art_states=chains_tensor[:, :-1].detach().contiguous(),
                art_sigmas=timesteps[:-1][None].expand(B, -1).contiguous(),
                art_sigmas_next=timesteps[1:][None].expand(B, -1).contiguous(),
            )
            if art_anchor_noise is not None:
                forward_inputs["art_anchor"] = self._art_anchor(
                    observation,
                    art_anchor_noise,
                    kv_cache,
                    prefix_mask,
                    env_dim=env_dim,
                )

        if transition_stats is not None:
            forward_inputs[KL_CLIP_TRANSITION_MEAN] = transition_stats

        return actions, {
            "prev_logprobs": log_probs_picked,
            "prev_values": prev_values,
            "forward_inputs": forward_inputs,
            "model_actions": x_0,
        }

    def _transition_stats(
        self, mean: torch.Tensor, std: torch.Tensor, *, env_dim: int
    ) -> dict[str, torch.Tensor]:
        return {
            "mean": mean[:, : self.action_chunk, :env_dim]
            .detach()
            .float()
            .contiguous(),
            "std": std[:, : self.action_chunk, :env_dim].detach().float().contiguous(),
        }

    def _art_anchor(
        self,
        observation: Observation,
        reference_noise: torch.Tensor,
        kv_cache: tuple,
        prefix_mask: torch.Tensor,
        *,
        env_dim: int | None = None,
    ) -> torch.Tensor:
        """Average the ODE endpoints of ``+reference_noise`` and ``-reference_noise``.

        Every row shares the reference noise, so the anchor depends on the
        observation and estimates its mean executed chunk; two endpoints need
        not equal the true mean. It draws no random numbers, so enabling it
        leaves sampled actions unchanged.
        """
        shape = (
            observation.state.shape[0],
            self.action_horizon,
            self.model_action_dim,
        )
        try:
            reference = torch.broadcast_to(
                reference_noise.to(device=self.device, dtype=torch.float32), shape
            )
        except RuntimeError as error:
            raise ValueError(
                f"art_anchor_noise must broadcast to {shape}, "
                f"got {tuple(reference_noise.shape)}."
            ) from error
        endpoint_sum = sum(
            self._flow_ode_endpoint(
                observation, sign * reference, kv_cache, prefix_mask
            )
            for sign in (1.0, -1.0)
        )
        anchor = 0.5 * endpoint_sum
        dim = self.action_env_dim if env_dim is None else env_dim
        return anchor[:, : self.action_chunk, :dim].contiguous()

    def _flow_ode_endpoint(
        self,
        observation: Observation,
        x_t: torch.Tensor,
        kv_cache: tuple,
        prefix_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Integrate the deterministic flow ODE from ``x_t`` with a cached prefix."""
        batch_size = x_t.shape[0]
        timesteps = rl_sampler.get_timesteps(self.num_steps, x_t.device)
        idx_step = torch.empty(batch_size, device=x_t.device, dtype=torch.long)
        for idx in range(self.num_steps):
            t_tensor = torch.full(
                (batch_size,),
                float(timesteps[idx].item()),
                device=x_t.device,
                dtype=torch.float32,
            )
            suffix_act = self.run_suffix(
                observation, x_t, t_tensor, kv_cache, prefix_mask
            )
            v_t = self.velocity_from_suffix(suffix_act).to(torch.float32)
            idx_step.fill_(idx)
            x_t, _ = rl_sampler.sample_mean_var(
                x_t.to(torch.float32),
                v_t,
                idx_step,
                noise_method="flow_ode",
                noise_level=0.0,
                num_steps=self.num_steps,
            )
        return x_t

    def _init_nft_state(
        self,
        collect: bool,
        x_t: torch.Tensor,
        num_steps: int,
        device: torch.device,
    ) -> dict[str, torch.Tensor] | None:
        if not collect:
            return None
        return {
            "nft_step_index": torch.randint(
                0, num_steps, (x_t.shape[0],), device=device
            ),
            "nft_xcur": torch.zeros_like(x_t),
            "nft_v": torch.zeros_like(x_t),
            "nft_xnext": torch.zeros_like(x_t),
            "nft_noise_level": torch.zeros(
                x_t.shape[0], device=device, dtype=x_t.dtype
            ),
        }

    def _update_nft_state(
        self,
        nft_state: dict[str, torch.Tensor] | None,
        idx: int,
        x_t_prev: torch.Tensor,
        v_t: torch.Tensor,
        x_t: torch.Tensor,
        sample_method: str,
    ) -> None:
        if nft_state is None:
            return
        mask = nft_state["nft_step_index"] == idx
        if not mask.any():
            return
        mask_bc = mask[:, None, None]
        nft_state["nft_xcur"] = torch.where(
            mask_bc, x_t_prev.detach(), nft_state["nft_xcur"]
        )
        nft_state["nft_v"] = torch.where(mask_bc, v_t.detach(), nft_state["nft_v"])
        nft_state["nft_xnext"] = torch.where(
            mask_bc, x_t.detach(), nft_state["nft_xnext"]
        )
        level = 0.0 if sample_method == "flow_ode" else float(self.rl_cfg.noise_level)
        nft_state["nft_noise_level"] = torch.where(
            mask,
            torch.full_like(nft_state["nft_noise_level"], level),
            nft_state["nft_noise_level"],
        )

    def _observation_from_forward_inputs(
        self,
        forward_inputs: dict[str, torch.Tensor],
        *,
        env_name: str | None = None,
    ) -> Observation:
        """Rebuild the rollout observation so actor logprobs match sampling.

        Prefer raw ``observation/*`` tensors (OpenPI path): re-run
        ``input_transform`` then ``preprocess_observation``. Fall back to the
        older ``obs_image__*`` layout, assembling cameras in ``IMAGE_KEYS``
        order rather than ``dict`` iteration order.
        """
        has_raw_obs = any(key.startswith("observation/") for key in forward_inputs)
        if has_raw_obs:
            processed = self.input_transform(
                forward_inputs, transpose=False, env_name=env_name
            )
            observation = self._observation_dict_to_device(processed)
        else:
            images: dict[str, torch.Tensor] = {}
            image_masks: dict[str, torch.Tensor] = {}
            for name in IMAGE_KEYS:
                image_key = f"obs_image__{name}"
                if image_key in forward_inputs:
                    images[name] = forward_inputs[image_key]
                mask_key = f"obs_image_mask__{name}"
                if mask_key in forward_inputs:
                    image_masks[name] = forward_inputs[mask_key]
            for key, value in forward_inputs.items():
                if key.startswith("obs_image__"):
                    name = key[len("obs_image__") :]
                    images.setdefault(name, value)
                elif key.startswith("obs_image_mask__"):
                    name = key[len("obs_image_mask__") :]
                    image_masks.setdefault(name, value)
            observation = Observation(
                images=images,
                image_masks=image_masks,
                state=forward_inputs["obs_state"],
                tokenized_prompt=forward_inputs["tokenized_prompt"],
                tokenized_prompt_mask=forward_inputs["tokenized_prompt_mask"],
            )
        return preprocess_observation(observation, train=False)

    def forward(self, forward_type: ForwardType = ForwardType.DEFAULT, **kwargs):
        if forward_type == ForwardType.DEFAULT:
            return self.default_forward(**kwargs)
        if forward_type == ForwardType.NFT:
            return self.nft_forward(**kwargs)
        if forward_type == ForwardType.ART:
            return self.art_forward(**kwargs)
        if forward_type == ForwardType.SFT:
            return super().sft_forward(**kwargs)
        raise NotImplementedError(
            f"{type(self).__name__} does not support forward_type={forward_type!r}."
        )

    def default_forward(
        self,
        forward_inputs: dict[str, torch.Tensor] | _DenoiseProbeInputs,
        *,
        env_name: str | None = None,
        return_transition_stats: bool = False,
        denoise_probe: Literal["capture", "score"] | None = None,
        denoise_probe_count: int | None = None,
        replay_cache: ReplayCache = "observation",
        **kwargs,
    ) -> dict[str, Any]:
        """Score the stored chain, optionally collecting transition stats or a KL probe."""
        if return_transition_stats:
            self.validate_transition_stats_support()
        rl_cfg = self.rl_cfg
        if denoise_probe is not None and rl_cfg.joint_logprob:
            raise ValueError(
                "Denoise statistics require a single selected transition, "
                "got joint_logprob=True."
            )
        compute_values = kwargs.get("compute_values", True)
        image_features = None
        prefix_kv = None
        capture_prefix_kv = denoise_probe == "capture" and replay_cache == "prefix"
        if isinstance(forward_inputs, _DenoiseProbeInputs):
            chains = forward_inputs.chains
            denoise_inds = forward_inputs.denoise_inds
            observation = forward_inputs.observation
            image_features = forward_inputs.image_features
            prefix_kv = forward_inputs.prefix_kv
            env_dim = forward_inputs.env_dim
        else:
            io_spec = self._env_io(env_name)
            env_dim = self.action_env_dim if io_spec is None else io_spec.action_env_dim
            chains = forward_inputs["chains"]
            denoise_inds = forward_inputs["denoise_inds"]
            observation = self._observation_from_forward_inputs(
                forward_inputs, env_name=env_name
            )
            if denoise_probe == "capture" and replay_cache == "vision":
                with torch.no_grad():
                    image_features = self.embed_images(observation)
        rollout_steps = chains.shape[1] - 1
        if return_transition_stats and rollout_steps != self.num_steps:
            raise ValueError(
                f"Expected {self.num_steps} denoise steps in actor replay, "
                f"got {rollout_steps} from rollout."
            )
        B = chains.shape[0]
        device = chains.device

        prefix_out, prefix_mask, kv_cache = self._build_prefix_cache_for_actor(
            observation,
            return_prefix=denoise_probe != "score",
            image_features=image_features,
            prefix_kv=prefix_kv,
        )

        timesteps = rl_sampler.get_timesteps(self.num_steps, device)
        if rl_cfg.joint_logprob:
            num_recompute = self.num_steps
            initial = rl_sampler.gaussian_logprob(
                chains[:, 0].to(torch.float32),
                torch.zeros_like(chains[:, 0], dtype=torch.float32),
                torch.ones_like(chains[:, 0], dtype=torch.float32),
            )
            step_logprobs = [initial]
            step_entropy = [
                rl_sampler.gaussian_entropy(
                    torch.ones_like(chains[:, 0], dtype=torch.float32)
                )
            ]
        else:
            num_recompute = 1
            step_logprobs = []
            step_entropy = []

        suffix_values = []
        transition_stats = None
        arange_B = torch.arange(B, device=device)
        for idx in range(num_recompute):
            denoise_ind = denoise_inds[:, idx].to(torch.long)
            chains_pre = chains[arange_B, denoise_ind]
            t_input = timesteps[denoise_ind].to(torch.float32)
            suffix_act = self.run_suffix(
                observation, chains_pre, t_input, kv_cache, prefix_mask
            )
            v_t = self.velocity_from_suffix(suffix_act).to(torch.float32)
            noise_std = None
            if rl_cfg.noise_method == "flow_noise":
                noise_std = self.noise_head(suffix_act).to(torch.float32)
            x_t_mean, x_t_std = rl_sampler.sample_mean_var(
                chains_pre.to(torch.float32),
                v_t,
                denoise_ind,
                noise_method=rl_cfg.noise_method,
                noise_level=rl_cfg.noise_level,
                num_steps=self.num_steps,
                noise_std=noise_std,
            )
            if return_transition_stats or denoise_probe is not None:
                transition_stats = self._transition_stats(
                    x_t_mean, x_t_std, env_dim=env_dim
                )
                if denoise_probe == "score":
                    return transition_stats
            chains_next = chains[arange_B, denoise_ind + 1]
            step_logprobs.append(
                rl_sampler.gaussian_logprob(
                    chains_next.to(torch.float32), x_t_mean, x_t_std
                )
            )
            step_entropy.append(rl_sampler.gaussian_entropy(x_t_std))
            if compute_values and rl_cfg.add_value_head and not rl_cfg.value_after_vlm:
                suffix_values.append(
                    rl_sampler.value_from_suffix(
                        self.value_head,
                        suffix_act,
                        action_chunk=self.action_chunk,
                        chunk_critic_input=rl_cfg.chunk_critic_input,
                        detach_critic_input=rl_cfg.detach_critic_input,
                    )
                )

        log_probs = torch.stack(step_logprobs, dim=1)
        log_probs = log_probs[:, :, : self.action_chunk, :env_dim].float()
        if rl_cfg.joint_logprob:
            log_probs = log_probs.mean(dim=1)
        else:
            log_probs = log_probs[:, 0]

        if compute_values and rl_cfg.add_value_head and rl_cfg.value_after_vlm:
            values = rl_sampler.value_from_prefix(
                self.value_head, prefix_out, prefix_mask, mode=rl_cfg.value_vlm_mode
            )
        elif suffix_values:
            values = torch.stack(suffix_values, dim=1).mean(dim=1)
        else:
            values = torch.zeros(B, device=device, dtype=torch.float32)

        entropy = torch.stack(step_entropy, dim=1)
        entropy = entropy[:, :, : self.action_chunk, :env_dim]
        if rl_cfg.noise_method == "flow_noise":
            entropy = entropy.mean(dim=[1, 2, 3], keepdim=False)[:, None]
        else:
            entropy = torch.zeros((B, 1), device=device, dtype=torch.float32)
        result: dict[str, Any] = {
            "logprobs": log_probs.contiguous(),
            "values": values.float(),
            "entropy": entropy.float(),
        }
        if return_transition_stats:
            result["transition_stats"] = transition_stats
        if denoise_probe == "capture":
            assert transition_stats is not None
            if denoise_probe_count is not None and denoise_probe_count < 1:
                raise ValueError(
                    f"Expected positive denoise_probe_count, got {denoise_probe_count!r}."
                )
            probe_count = (
                B if denoise_probe_count is None else min(B, denoise_probe_count)
            )
            result["denoise_probe"] = {
                **{
                    k: _slice_batch(v, probe_count) for k, v in transition_stats.items()
                },
                "probe_inputs": _DenoiseProbeInputs(
                    chains,
                    denoise_inds,
                    observation,
                    image_features=None if capture_prefix_kv else image_features,
                    prefix_kv=(prefix_mask, kv_cache) if capture_prefix_kv else None,
                    env_dim=env_dim,
                    slice_count=probe_count,
                ),
            }
        return result

    def nft_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        *,
        env_name: str | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Predict NFT velocities on the configured action chunk."""
        result = self._velocity_forward(
            forward_inputs,
            kwargs["nft_inputs"],
            kwargs.get("compute_values", False),
            env_name=env_name,
        )
        result["v_theta"] = result["v_theta"][:, : self.action_chunk, :]
        return result

    def art_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        *,
        env_name: str | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Predict ART velocities over the full cached denoising state."""
        return self._velocity_forward(
            forward_inputs,
            kwargs["art_inputs"],
            False,
            env_name=env_name,
        )

    def _velocity_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        state_inputs: dict[str, torch.Tensor],
        compute_values: bool,
        *,
        env_name: str | None = None,
    ) -> dict[str, Any]:
        observation = self._observation_from_forward_inputs(
            forward_inputs, env_name=env_name
        )
        device = self.device
        x_t = state_inputs["x_t"].to(device)
        t = state_inputs["timesteps"].to(device)
        if t.dim() > 1:
            t = t.reshape(t.shape[0], -1)[:, 0]
        prefix_out, prefix_mask, kv_cache = self._build_prefix_cache_for_actor(
            observation
        )
        suffix_act = self.run_suffix(observation, x_t, t, kv_cache, prefix_mask)
        v_theta = self.velocity_from_suffix(suffix_act)
        result: dict[str, Any] = {"v_theta": v_theta, "x_t": x_t, "timesteps": t}
        if compute_values and self.rl_cfg.add_value_head:
            if self.rl_cfg.value_after_vlm:
                result["values"] = rl_sampler.value_from_prefix(
                    self.value_head,
                    prefix_out,
                    prefix_mask,
                    mode=self.rl_cfg.value_vlm_mode,
                )[:, None]
            else:
                result["values"] = rl_sampler.value_from_suffix(
                    self.value_head, suffix_act, action_chunk=self.action_chunk
                )[:, None]
        return result


def _clone_replay_obs(repacked: dict[str, Any]) -> dict[str, Any]:
    """Clone env-repacked tensors for ``forward_inputs`` (skip the prompt)."""
    cloned: dict[str, Any] = {}
    for key, value in repacked.items():
        if key == "prompt":
            continue
        if torch.is_tensor(value):
            cloned[key] = value.detach().contiguous()
        elif isinstance(value, np.ndarray):
            cloned[key] = torch.from_numpy(np.ascontiguousarray(value))
        else:
            cloned[key] = value
    return cloned
