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

"""Classifier-Free Guidance (CFG) task subclass for OpenPI PyTorch Pi0/Pi0.5."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import torch

from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.models.embodiment.openpi.env_io import EnvIO
from rlinf.models.embodiment.openpi.modules.model import (
    Observation,
    preprocess_observation,
)
from rlinf.models.embodiment.openpi.pi0 import Pi0
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config

_VALID_GUIDANCE_TYPES = ("positive", "negative", "no_guide")


def _validate_num_steps(num_steps: Any) -> int:
    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps <= 0:
        raise ValueError(f"num_steps must be a positive integer, got {num_steps!r}")
    return num_steps


@dataclasses.dataclass
class CFGObservation(Observation):
    """OpenPI observation extended with positive/negative CFG guidance prompts."""

    tokenized_positive_guidance_prompt: torch.Tensor | None = None
    tokenized_positive_guidance_prompt_mask: torch.Tensor | None = None
    tokenized_negative_guidance_prompt: torch.Tensor | None = None
    tokenized_negative_guidance_prompt_mask: torch.Tensor | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CFGObservation:
        """Convert a nested dict to a :class:`CFGObservation` without mutating ``data``."""
        if ("tokenized_prompt" in data) != ("tokenized_prompt_mask" in data):
            raise ValueError(
                "tokenized_prompt and tokenized_prompt_mask must be provided together."
            )
        if ("tokenized_positive_guidance_prompt" in data) != (
            "tokenized_positive_guidance_prompt_mask" in data
        ):
            raise ValueError(
                "tokenized_positive_guidance_prompt and "
                "tokenized_positive_guidance_prompt_mask must be provided together."
            )
        if ("tokenized_negative_guidance_prompt" in data) != (
            "tokenized_negative_guidance_prompt_mask" in data
        ):
            raise ValueError(
                "tokenized_negative_guidance_prompt and "
                "tokenized_negative_guidance_prompt_mask must be provided together."
            )

        def _as_tensor(value: Any) -> Any:
            if isinstance(value, np.ndarray):
                return torch.from_numpy(value)
            return value

        images: dict[str, torch.Tensor] = {}
        for key, img in data["image"].items():
            if isinstance(img, torch.Tensor) and img.dtype == torch.uint8:
                images[key] = img.to(torch.float32) / 255.0 * 2.0 - 1.0
            elif isinstance(img, np.ndarray) and img.dtype == np.uint8:
                images[key] = (
                    torch.from_numpy(img.astype(np.float32)) / 255.0 * 2.0 - 1.0
                )
            else:
                images[key] = _as_tensor(img)

        return cls(
            images=images,
            image_masks={k: _as_tensor(v) for k, v in data["image_mask"].items()},
            state=_as_tensor(data["state"]),
            tokenized_prompt=_as_tensor(data.get("tokenized_prompt")),
            tokenized_prompt_mask=_as_tensor(data.get("tokenized_prompt_mask")),
            tokenized_positive_guidance_prompt=_as_tensor(
                data.get("tokenized_positive_guidance_prompt")
            ),
            tokenized_positive_guidance_prompt_mask=_as_tensor(
                data.get("tokenized_positive_guidance_prompt_mask")
            ),
            tokenized_negative_guidance_prompt=_as_tensor(
                data.get("tokenized_negative_guidance_prompt")
            ),
            tokenized_negative_guidance_prompt_mask=_as_tensor(
                data.get("tokenized_negative_guidance_prompt_mask")
            ),
            token_ar_mask=_as_tensor(data.get("token_ar_mask")),
            token_loss_mask=_as_tensor(data.get("token_loss_mask")),
            pcd_xyz=_as_tensor(data.get("pcd_xyz")),
            history_time_offsets=_as_tensor(data.get("history_time_offsets")),
        )


@dataclasses.dataclass(frozen=True)
class TokenizePromptWithGuidance:
    """Tokenize base prompt alongside positive and negative CFG guidance prompts."""

    tokenizer: Any
    discrete_state_input: bool = False

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        if (prompt := data.pop("prompt", None)) is None:
            raise ValueError("Prompt is required")

        if self.discrete_state_input:
            if (state := data.get("state", None)) is None:
                raise ValueError("State is required.")
        else:
            state = None

        if not isinstance(prompt, str):
            prompt = prompt.item()

        tokens, token_masks = self.tokenizer.tokenize(prompt, state)
        positive_tokens, positive_masks = self.tokenizer.tokenize(
            f"{prompt}\nAdvantage: positive", state
        )
        negative_tokens, negative_masks = self.tokenizer.tokenize(
            f"{prompt}\nAdvantage: negative", state
        )

        return {
            **data,
            "tokenized_prompt": tokens,
            "tokenized_prompt_mask": token_masks,
            "tokenized_positive_guidance_prompt": positive_tokens,
            "tokenized_positive_guidance_prompt_mask": positive_masks,
            "tokenized_negative_guidance_prompt": negative_tokens,
            "tokenized_negative_guidance_prompt_mask": negative_masks,
        }


def replace_prompt_tokenizer_with_guidance(
    transforms: Sequence[Callable[[dict[str, Any]], dict[str, Any]]],
) -> list[Callable[[dict[str, Any]], dict[str, Any]]]:
    """Swap ``TokenizePrompt`` for ``TokenizePromptWithGuidance`` in-place.

    Keeps the tokenizer at its exact position in the pipeline (after
    ``Normalize`` and before ``PadStatesAndActions``) so guidance prompts see
    the same unpadded normalized state as the base prompt during Pi0.5 discrete
    state tokenization.
    """
    replaced: list[Callable[[dict[str, Any]], dict[str, Any]]] = []
    found = False
    for transform in transforms:
        name = type(transform).__name__
        if name == "TokenizePromptWithGuidance":
            replaced.append(transform)
            found = True
        elif name == "TokenizePrompt":
            tokenizer = transform.tokenizer
            if tokenizer is None:
                raise ValueError("TokenizePrompt transform is missing a tokenizer.")
            replaced.append(
                TokenizePromptWithGuidance(
                    tokenizer=tokenizer,
                    discrete_state_input=bool(transform.discrete_state_input),
                )
            )
            found = True
        else:
            replaced.append(transform)
    if not found:
        raise ValueError(
            "Cannot find TokenizePrompt or TokenizePromptWithGuidance in transforms."
        )
    return replaced


def compute_cfg_routing_masks(
    advantage: torch.Tensor,
    *,
    positive_only_conditional: bool,
    unconditional_prob: float,
    random_values: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute sample routing masks for CFG training.

    Args:
        advantage: Boolean tensor where True marks positive samples.
        positive_only_conditional: Route only positive samples to the
            conditional branch when True.
        unconditional_prob: Dropout probability for unconditional routing.
            When ``positive_only_conditional`` is True, applies only to
            positive samples; otherwise applies to all samples.
        random_values: Optional pre-sampled uniform noise in ``[0, 1)`` used to
            make routing deterministic in tests.

    Returns:
        Dictionary of boolean masks describing how the batch is routed.
    """
    advantage = advantage.to(dtype=torch.bool)
    batch_size = advantage.shape[0]
    device = advantage.device

    if random_values is None:
        random_values = torch.rand(batch_size, device=device)
    else:
        random_values = random_values.to(device=device)

    positive_mask = advantage
    negative_mask = ~positive_mask

    if positive_only_conditional:
        positive_conditional_mask = positive_mask & (random_values > unconditional_prob)
        negative_conditional_mask = torch.zeros_like(positive_mask)
    else:
        guidance_mask = random_values > unconditional_prob
        positive_conditional_mask = positive_mask & guidance_mask
        negative_conditional_mask = negative_mask & guidance_mask

    conditional_mask = positive_conditional_mask | negative_conditional_mask
    positive_unconditional_mask = positive_mask & ~positive_conditional_mask
    negative_unconditional_mask = negative_mask & ~negative_conditional_mask

    return {
        "positive_mask": positive_mask,
        "negative_mask": negative_mask,
        "conditional_mask": conditional_mask,
        "positive_conditional_mask": positive_conditional_mask,
        "positive_unconditional_mask": positive_unconditional_mask,
        "negative_conditional_mask": negative_conditional_mask,
        "negative_unconditional_mask": negative_unconditional_mask,
    }


@dataclasses.dataclass(frozen=True)
class Pi0CFGConfig:
    """Static Classifier-Free Guidance knobs read from ``actor.model.openpi``."""

    cfgrl_guidance_scale: float = 1.0
    unconditional_prob: float = 0.3
    guidance_type: str = "positive"
    positive_only_conditional: bool = False
    train_expert_only: bool = False

    def __post_init__(self) -> None:
        if self.guidance_type not in _VALID_GUIDANCE_TYPES:
            raise ValueError(
                f"guidance_type must be one of {_VALID_GUIDANCE_TYPES}, "
                f"got '{self.guidance_type}'"
            )
        if not 0.0 <= self.unconditional_prob <= 1.0:
            raise ValueError(
                f"unconditional_prob must be in [0, 1], got {self.unconditional_prob}"
            )
        if self.positive_only_conditional and self.guidance_type == "negative":
            raise ValueError(
                "guidance_type='negative' is incompatible with "
                "positive_only_conditional training."
            )


class Pi0CFG(EnvIO, Pi0):
    """Classifier-Free Guidance (RECAP / STEAM) inheriting vendored Pi0."""

    def __init__(
        self,
        config: Pi0Config,
        *,
        num_steps: int = 10,
        action_env_dim: int | None = None,
        action_chunk: int | None = None,
        config_name: str = "",
        state_indices: Sequence[int] | None = None,
        cfg_cfg: Pi0CFGConfig | None = None,
    ):
        num_steps = _validate_num_steps(num_steps)
        super().__init__(
            config,
            num_steps=num_steps,
            action_env_dim=action_env_dim,
            action_chunk=action_chunk,
            config_name=config_name,
            state_indices=state_indices,
        )
        self.cfg_cfg = cfg_cfg or Pi0CFGConfig()

    def train(self, mode: bool = True) -> Pi0CFG:
        """Keep the frozen vision encoder in eval mode when training expert-only."""
        super().train(mode)
        if self.cfg_cfg.train_expert_only:
            self.img.eval()
        return self

    def setup_transforms(
        self,
        transforms: Sequence,
        output_transforms: Sequence,
    ) -> None:
        """Install guidance-aware input transforms and standard output transforms."""
        super().setup_transforms(
            replace_prompt_tokenizer_with_guidance(transforms),
            output_transforms,
        )

    def register_env_io(
        self,
        env_name: str,
        *,
        config_name: str,
        action_env_dim: int,
        transforms: Sequence,
        output_transforms: Sequence,
    ) -> None:
        """Install per-env guidance-aware transforms on the shared network."""
        super().register_env_io(
            env_name,
            config_name=config_name,
            action_env_dim=action_env_dim,
            transforms=replace_prompt_tokenizer_with_guidance(transforms),
            output_transforms=output_transforms,
        )

    def _move_cfg_observation(
        self, observation: CFGObservation, device: torch.device
    ) -> CFGObservation:
        def _move(x: Any) -> Any:
            return x.to(device) if isinstance(x, torch.Tensor) else x

        def _move_state(x: Any) -> Any:
            return (
                x.to(device=device, dtype=torch.float32)
                if isinstance(x, torch.Tensor)
                else x
            )

        return CFGObservation(
            images={k: _move(v) for k, v in observation.images.items()},
            image_masks={k: _move(v) for k, v in observation.image_masks.items()},
            state=_move_state(observation.state),
            tokenized_prompt=_move(observation.tokenized_prompt),
            tokenized_prompt_mask=_move(observation.tokenized_prompt_mask),
            tokenized_positive_guidance_prompt=_move(
                observation.tokenized_positive_guidance_prompt
            ),
            tokenized_positive_guidance_prompt_mask=_move(
                observation.tokenized_positive_guidance_prompt_mask
            ),
            tokenized_negative_guidance_prompt=_move(
                observation.tokenized_negative_guidance_prompt
            ),
            tokenized_negative_guidance_prompt_mask=_move(
                observation.tokenized_negative_guidance_prompt_mask
            ),
            token_ar_mask=_move(observation.token_ar_mask),
            token_loss_mask=_move(observation.token_loss_mask),
            pcd_xyz=_move(observation.pcd_xyz),
            history_time_offsets=_move(observation.history_time_offsets),
        )

    def _observation_dict_to_device(self, processed: dict) -> CFGObservation:
        """Convert a per-key dict into a device-resident :class:`CFGObservation`."""
        device = self.device
        if self._config.pytorch_numerics:
            from torch.utils._pytree import tree_map

            processed = tree_map(
                lambda x: x.to(device) if isinstance(x, torch.Tensor) else x, processed
            )
        return self._move_cfg_observation(CFGObservation.from_dict(processed), device)

    @staticmethod
    def _masked_loss_sum(per_sample_loss: torch.Tensor, mask: torch.Tensor) -> float:
        """Return the summed loss over a boolean mask."""
        if mask.numel() == 0 or not torch.any(mask):
            return 0.0
        return (per_sample_loss * mask.float()).sum().item()

    def forward(self, forward_type: ForwardType = ForwardType.CFG, **kwargs):
        if forward_type == ForwardType.CFG:
            return self.cfg_forward(**kwargs)
        if forward_type == ForwardType.SFT:
            return super().sft_forward(**kwargs)
        raise NotImplementedError(
            f"{type(self).__name__} supports ForwardType.CFG and ForwardType.SFT; "
            f"got forward_type={forward_type!r}."
        )

    def cfg_forward(
        self,
        data: Mapping[str, Any],
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """CFG flow-matching loss with advantage-based conditional routing.

        Expects ``data`` with ``observation`` (:class:`CFGObservation` or dict),
        ``actions`` (normalized + padded ``[B, action_horizon, action_dim]``),
        and ``advantage`` (or ``advantages``) boolean tensor.
        """
        if "observation" not in data or "actions" not in data:
            raise ValueError(
                "CFG batch must contain 'observation' and 'actions'; "
                f"got keys {sorted(data)}."
            )

        device = self.device
        raw_obs = data["observation"]
        if isinstance(raw_obs, CFGObservation):
            observation = self._move_cfg_observation(raw_obs, device)
        elif isinstance(raw_obs, Mapping):
            observation = self._move_cfg_observation(
                CFGObservation.from_dict(raw_obs), device
            )
        else:
            raise TypeError(
                "CFG observation must be a CFGObservation or mapping; "
                f"got {type(raw_obs)!r}."
            )
        actions = data["actions"].to(device=device, dtype=torch.float32)

        if "advantage" in data:
            advantage = data["advantage"].to(device)
        elif "advantages" in data:
            advantage = data["advantages"].to(device)
        else:
            raise ValueError(
                "Missing 'advantage' field in data. "
                "Please run compute_advantages.py first to generate "
                "meta/advantages.parquet for your dataset."
            )

        routing = compute_cfg_routing_masks(
            advantage,
            positive_only_conditional=self.cfg_cfg.positive_only_conditional,
            unconditional_prob=self.cfg_cfg.unconditional_prob,
            random_values=kwargs.get("random_values"),
        )
        positive_mask = routing["positive_mask"]
        negative_mask = routing["negative_mask"]
        conditional_mask = routing["conditional_mask"]
        positive_conditional_mask = routing["positive_conditional_mask"]
        positive_unconditional_mask = routing["positive_unconditional_mask"]
        negative_conditional_mask = routing["negative_conditional_mask"]
        negative_unconditional_mask = routing["negative_unconditional_mask"]

        lang_tokens = observation.tokenized_prompt
        lang_masks = observation.tokenized_prompt_mask
        pos_tokens = observation.tokenized_positive_guidance_prompt
        pos_masks = observation.tokenized_positive_guidance_prompt_mask
        neg_tokens = observation.tokenized_negative_guidance_prompt
        neg_masks = observation.tokenized_negative_guidance_prompt_mask

        if self.cfg_cfg.positive_only_conditional:
            if pos_tokens is None or pos_masks is None:
                raise ValueError(
                    "Observation must include tokenized_positive_guidance_prompt "
                    "and tokenized_positive_guidance_prompt_mask."
                )
            final_lang_tokens = torch.where(
                positive_conditional_mask.unsqueeze(-1), pos_tokens, lang_tokens
            )
            final_lang_masks = torch.where(
                positive_conditional_mask.unsqueeze(-1), pos_masks, lang_masks
            )
        else:
            if (
                pos_tokens is None
                or pos_masks is None
                or neg_tokens is None
                or neg_masks is None
            ):
                raise ValueError(
                    "Observation must include positive and negative tokenized "
                    "guidance prompts and masks."
                )
            guidance_lang_tokens = torch.where(
                positive_mask.unsqueeze(-1), pos_tokens, neg_tokens
            )
            guidance_lang_masks = torch.where(
                positive_mask.unsqueeze(-1), pos_masks, neg_masks
            )
            final_lang_tokens = torch.where(
                conditional_mask.unsqueeze(-1), guidance_lang_tokens, lang_tokens
            )
            final_lang_masks = torch.where(
                conditional_mask.unsqueeze(-1), guidance_lang_masks, lang_masks
            )

        routed_obs = Observation(
            images=observation.images,
            image_masks=observation.image_masks,
            state=observation.state,
            tokenized_prompt=final_lang_tokens,
            tokenized_prompt_mask=final_lang_masks,
            token_ar_mask=observation.token_ar_mask,
            token_loss_mask=observation.token_loss_mask,
            pcd_xyz=observation.pcd_xyz,
            history_time_offsets=observation.history_time_offsets,
        )

        time = kwargs.get("time")
        if time is not None:
            time = time.to(device=device, dtype=torch.float32)
        noise = kwargs.get("noise")
        if noise is not None:
            noise = noise.to(device=device, dtype=torch.float32)

        per_element_loss = self.compute_loss(
            routed_obs,
            actions,
            train=True,
            noise=noise,
            time=time,
        )
        flow_loss = per_element_loss.mean()
        per_sample_loss = per_element_loss.detach().mean(dim=(-1, -2))

        metrics = {
            "conditional_count": conditional_mask.sum().item(),
            "unconditional_count": (~conditional_mask).sum().item(),
            "conditional_loss_sum": self._masked_loss_sum(
                per_sample_loss, conditional_mask
            ),
            "unconditional_loss_sum": self._masked_loss_sum(
                per_sample_loss, ~conditional_mask
            ),
            "positive_label_count": positive_mask.sum().item(),
            "negative_label_count": negative_mask.sum().item(),
            "positive_conditional_count": positive_conditional_mask.sum().item(),
            "positive_unconditional_count": positive_unconditional_mask.sum().item(),
            "negative_conditional_count": negative_conditional_mask.sum().item(),
            "negative_unconditional_count": negative_unconditional_mask.sum().item(),
            "positive_conditional_loss_sum": self._masked_loss_sum(
                per_sample_loss, positive_conditional_mask
            ),
            "positive_unconditional_loss_sum": self._masked_loss_sum(
                per_sample_loss, positive_unconditional_mask
            ),
            "negative_conditional_loss_sum": self._masked_loss_sum(
                per_sample_loss, negative_conditional_mask
            ),
            "negative_unconditional_loss_sum": self._masked_loss_sum(
                per_sample_loss, negative_unconditional_mask
            ),
        }

        return flow_loss, metrics

    @torch.no_grad()
    def sample_actions(
        self,
        observation: CFGObservation,
        *,
        num_steps: int | None = None,
        noise: torch.Tensor | None = None,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample actions with Classifier-Free Guidance Euler ODE integration.

        Uses ``v = (1 - w) * v_uncond + w * v_cond`` when
        ``guidance_type != "no_guide"``, and ``v = v_uncond`` otherwise.
        """
        guidance_type = self.cfg_cfg.guidance_type
        steps = self.num_steps if num_steps is None else _validate_num_steps(num_steps)
        bsize = observation.state.shape[0]
        device = observation.state.device
        if noise is None:
            noise = torch.randn(
                bsize,
                self.action_horizon,
                self.action_dim,
                device=device,
                dtype=torch.float32,
                generator=rng,
            )
        else:
            noise = noise.to(device=device, dtype=torch.float32)

        base_obs = preprocess_observation(
            observation, train=False, image_keys=self.image_keys
        )
        _, prefix_mask_uncond, kv_cache_uncond = self.build_prefix_cache(base_obs)

        if guidance_type != "no_guide":
            if guidance_type == "positive":
                guidance_lang_tokens = observation.tokenized_positive_guidance_prompt
                guidance_lang_masks = (
                    observation.tokenized_positive_guidance_prompt_mask
                )
            elif guidance_type == "negative":
                guidance_lang_tokens = observation.tokenized_negative_guidance_prompt
                guidance_lang_masks = (
                    observation.tokenized_negative_guidance_prompt_mask
                )
            else:
                raise ValueError(f"Unknown guidance_type: {guidance_type}")

            if guidance_lang_tokens is None or guidance_lang_masks is None:
                raise ValueError(
                    f"Observation is missing tokenized {guidance_type} guidance "
                    "prompt and mask."
                )

            cond_obs = Observation(
                images=base_obs.images,
                image_masks=base_obs.image_masks,
                state=base_obs.state,
                tokenized_prompt=guidance_lang_tokens.to(device),
                tokenized_prompt_mask=guidance_lang_masks.to(device),
                token_ar_mask=base_obs.token_ar_mask,
                token_loss_mask=base_obs.token_loss_mask,
                pcd_xyz=base_obs.pcd_xyz,
                history_time_offsets=base_obs.history_time_offsets,
            )
            _, prefix_mask_cond, kv_cache_cond = self.build_prefix_cache(cond_obs)
        else:
            cond_obs = None
            prefix_mask_cond = None
            kv_cache_cond = None

        dt: float | torch.Tensor = -1.0 / steps
        x_t = noise
        time: float | torch.Tensor = 1.0
        if self._config.pytorch_numerics:
            time = torch.tensor(time, dtype=torch.float32, device=device)
            dt = torch.tensor(dt, dtype=torch.float32, device=device)

        scale = self.cfg_cfg.cfgrl_guidance_scale
        while time >= -dt / 2:
            expanded_time = (
                time.expand(bsize)
                if self._config.pytorch_numerics
                else torch.full((bsize,), time, dtype=torch.float32, device=device)
            )
            suffix_out_uncond = self.run_suffix(
                base_obs,
                x_t,
                expanded_time,
                kv_cache_uncond,
                prefix_mask_uncond,
            )
            v_t_uncond = self.velocity_from_suffix(suffix_out_uncond)

            if guidance_type == "no_guide":
                v_t = v_t_uncond
            else:
                suffix_out_cond = self.run_suffix(
                    cond_obs,
                    x_t,
                    expanded_time,
                    kv_cache_cond,
                    prefix_mask_cond,
                )
                v_t_cond = self.velocity_from_suffix(suffix_out_cond)
                v_t = (1.0 - scale) * v_t_uncond + scale * v_t_cond

            x_t = x_t + dt * v_t
            time = time + dt

        return x_t

    @torch.no_grad()
    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        mode: Literal["train", "eval"] = "eval",
        compute_values: bool = False,
        *,
        noise: torch.Tensor | None = None,
        rng: torch.Generator | None = None,
        env_name: str | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        del mode, compute_values, kwargs
        observation = self.env_obs_to_observation(env_obs, env_name=env_name)
        return self._predict_eval(observation, noise=noise, rng=rng, env_name=env_name)
