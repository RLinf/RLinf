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

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import torch
from torch.utils._pytree import tree_map

from rlinf.data.datasets.openpi.transform_fn import compose
from rlinf.models.embodiment.base_policy import BasePolicy
from rlinf.models.embodiment.openpi.modules import model as openpi_model
from rlinf.models.embodiment.openpi.pi0 import Pi0
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
from rlinf.models.embodiment.openpi.transforms.apply import (
    _to_numpy,
    apply_output_transform,
)

_VALID_GUIDANCE_TYPES = ("positive", "negative", "no_guide")
_TOKENIZER_TRANSFORM_NAMES = ("TokenizePrompt", "TokenizePromptWithGuidance")


@dataclasses.dataclass
class Observation(openpi_model.Observation):
    """OpenPI observation extended with CFG positive/negative guidance prompts."""

    tokenized_positive_guidance_prompt: torch.Tensor | None = None
    tokenized_positive_guidance_prompt_mask: torch.Tensor | None = None
    tokenized_negative_guidance_prompt: torch.Tensor | None = None
    tokenized_negative_guidance_prompt_mask: torch.Tensor | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Observation:
        """Convert a nested dict to a CFG Observation."""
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

        images: dict[str, torch.Tensor] = {}
        for key, img in data["image"].items():
            if isinstance(img, torch.Tensor) and img.dtype == torch.uint8:
                images[key] = img.to(torch.float32) / 255.0 * 2.0 - 1.0
            elif isinstance(img, np.ndarray) and img.dtype == np.uint8:
                images[key] = (
                    torch.from_numpy(img.astype(np.float32)) / 255.0 * 2.0 - 1.0
                )
            elif isinstance(img, np.ndarray):
                images[key] = torch.from_numpy(img)
            else:
                images[key] = img

        return cls(
            images=images,
            image_masks=dict(data["image_mask"]),
            state=data["state"],
            tokenized_prompt=data.get("tokenized_prompt"),
            tokenized_prompt_mask=data.get("tokenized_prompt_mask"),
            tokenized_positive_guidance_prompt=data.get(
                "tokenized_positive_guidance_prompt"
            ),
            tokenized_positive_guidance_prompt_mask=data.get(
                "tokenized_positive_guidance_prompt_mask"
            ),
            tokenized_negative_guidance_prompt=data.get(
                "tokenized_negative_guidance_prompt"
            ),
            tokenized_negative_guidance_prompt_mask=data.get(
                "tokenized_negative_guidance_prompt_mask"
            ),
            token_ar_mask=data.get("token_ar_mask"),
            token_loss_mask=data.get("token_loss_mask"),
            pcd_xyz=data.get("pcd_xyz"),
            history_time_offsets=data.get("history_time_offsets"),
        )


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


@dataclasses.dataclass
class OpenPi0Config(Pi0Config):
    """Pi0 configuration extended with Classifier-Free Guidance (CFG) options."""

    config_name: str = "pi0_libero"
    num_images_in_input: int = 2
    action_chunk: int = 5
    action_env_dim: int = 7
    num_steps: int = 10
    train_expert_only: bool = False

    cfgrl_guidance_scale: float = 1.0
    unconditional_prob: float = 0.3
    guidance_type: str = "positive"
    positive_only_conditional: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.guidance_type not in _VALID_GUIDANCE_TYPES:
            raise ValueError(
                f"guidance_type must be one of {_VALID_GUIDANCE_TYPES}, "
                f"got '{self.guidance_type}'"
            )
        if not 0.0 <= self.unconditional_prob <= 1.0:
            raise ValueError(
                f"unconditional_prob must be in [0, 1], got {self.unconditional_prob}"
            )
        if not isinstance(self.num_steps, int) or self.num_steps <= 0:
            raise ValueError(
                f"num_steps must be a positive integer, got {self.num_steps}"
            )


class OpenPi0ForCFGActionPrediction(BasePolicy, Pi0):
    """Pi0 model for Classifier-Free Guidance (CFG) training and inference."""

    config: OpenPi0Config

    def __init__(self, config: OpenPi0Config):
        super().__init__(
            config,
            num_steps=config.num_steps,
            action_env_dim=config.action_env_dim,
            action_chunk=config.action_chunk,
            config_name=config.config_name,
        )
        self.config = config
        self.global_step = 0
        self._input_transform: Callable | None = None
        self._output_transform: Callable | None = None
        self._pre_tokenize_transform: Callable | None = None
        self._tokenize_transform: Any = None
        self._post_tokenize_transform: Callable | None = None

    def set_global_step(self, global_step: int) -> None:
        self.global_step = global_step

    def setup_wrappers(
        self,
        transforms: Sequence[Callable[[dict[str, Any]], dict[str, Any]]] = (),
        output_transforms: Sequence[Callable[[dict[str, Any]], dict[str, Any]]] = (),
    ) -> None:
        transform_tuple = tuple(transforms)
        tok_idx = next(
            (
                idx
                for idx, t in enumerate(transform_tuple)
                if type(t).__name__ in _TOKENIZER_TRANSFORM_NAMES
            ),
            None,
        )
        if tok_idx is None:
            raise ValueError(
                "Cannot find TokenizePrompt or TokenizePromptWithGuidance "
                "in input transforms"
            )

        self._input_transform = compose(transform_tuple)
        self._output_transform = compose(tuple(output_transforms))
        # Split around the tokenizer so guidance prompts see the same unpadded
        # normalized state as the main prompt (before PadStatesAndActions).
        self._pre_tokenize_transform = compose(transform_tuple[:tok_idx])
        self._tokenize_transform = transform_tuple[tok_idx]
        self._post_tokenize_transform = compose(transform_tuple[tok_idx + 1 :])

    def input_transform(self, obs: dict, transpose: bool = True) -> dict:
        if (
            self._pre_tokenize_transform is None
            or self._tokenize_transform is None
            or self._post_tokenize_transform is None
        ):
            raise RuntimeError(
                "setup_wrappers(...) must be called before input_transform."
            )
        inputs = tree_map(lambda x: x, obs)
        first_process = "prompt" in inputs.keys()
        if first_process:
            inputs.pop("prompt")
            inputs.pop("positive_guidance_prompt")
            inputs.pop("negative_guidance_prompt")
        else:
            inputs = {key: inputs[key] for key in inputs.keys() if "/" in key}
        inputs = tree_map(_to_numpy, inputs)
        batch_size = next(v.shape[0] for v in inputs.values() if hasattr(v, "shape"))
        is_guidance_tokenizer = (
            type(self._tokenize_transform).__name__ == "TokenizePromptWithGuidance"
        )
        transformed_samples = []
        for i in range(batch_size):
            sample = tree_map(lambda x: x[i], inputs)
            if transpose:
                sample = tree_map(
                    lambda x: (
                        x.transpose(1, 2, 0)
                        if isinstance(x, np.ndarray) and x.ndim == 3
                        else x
                    ),
                    sample,
                )
            sample["prompt"] = obs["prompt"][i] if first_process else "xxxx"
            pre_sample = self._pre_tokenize_transform(sample)
            if first_process and not is_guidance_tokenizer:
                guidance_base = (
                    {"state": pre_sample["state"]} if "state" in pre_sample else {}
                )
                positive_guidance_dict = self._tokenize_transform(
                    {**guidance_base, "prompt": obs["positive_guidance_prompt"][i]}
                )
                negative_guidance_dict = self._tokenize_transform(
                    {**guidance_base, "prompt": obs["negative_guidance_prompt"][i]}
                )
                tokenized = self._tokenize_transform(pre_sample)
                tokenized.update(
                    {
                        "tokenized_positive_guidance_prompt": positive_guidance_dict[
                            "tokenized_prompt"
                        ],
                        "tokenized_positive_guidance_prompt_mask": positive_guidance_dict[
                            "tokenized_prompt_mask"
                        ],
                        "tokenized_negative_guidance_prompt": negative_guidance_dict[
                            "tokenized_prompt"
                        ],
                        "tokenized_negative_guidance_prompt_mask": negative_guidance_dict[
                            "tokenized_prompt_mask"
                        ],
                    }
                )
            else:
                tokenized = self._tokenize_transform(pre_sample)
            transformed_samples.append(self._post_tokenize_transform(tokenized))
        inputs = tree_map(
            lambda *torch_arr: torch.from_numpy(np.asarray(torch_arr).copy()),
            *transformed_samples,
        )
        if not first_process:
            inputs["tokenized_prompt"] = obs["tokenized_prompt"]
            inputs["tokenized_prompt_mask"] = obs["tokenized_prompt_mask"]
            inputs["tokenized_positive_guidance_prompt"] = obs[
                "tokenized_positive_guidance_prompt"
            ]
            inputs["tokenized_positive_guidance_prompt_mask"] = obs[
                "tokenized_positive_guidance_prompt_mask"
            ]
            inputs["tokenized_negative_guidance_prompt"] = obs[
                "tokenized_negative_guidance_prompt"
            ]
            inputs["tokenized_negative_guidance_prompt_mask"] = obs[
                "tokenized_negative_guidance_prompt_mask"
            ]
        return inputs

    def output_transform(self, outputs: dict) -> dict:
        if self._output_transform is None:
            raise RuntimeError(
                "setup_wrappers(...) must be called before output_transform."
            )
        return apply_output_transform(
            self._output_transform,
            outputs,
            action_chunk=self.config.action_chunk,
        )

    def default_forward(self, **kwargs):
        """Default forward — delegates to forward()."""
        return self.forward(**kwargs)

    @staticmethod
    def _move_observation_to_device(
        observation: Observation, device: torch.device
    ) -> Observation:
        def _move(x):
            return x.to(device) if isinstance(x, torch.Tensor) else x

        return Observation(
            images={k: _move(v) for k, v in observation.images.items()},
            image_masks={k: _move(v) for k, v in observation.image_masks.items()},
            state=_move(observation.state),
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

    @staticmethod
    def _masked_loss_sum(per_sample_loss: torch.Tensor, mask: torch.Tensor) -> float:
        """Return the summed loss over a boolean mask."""
        if mask.numel() == 0 or not torch.any(mask):
            return 0.0
        return (per_sample_loss * mask.float()).sum().item()

    def forward(
        self,
        data: dict[str, Any],
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """CFGRL forward — unified for both SFT and CFGRL training.

        Supports two data formats:
        1. SFT mode: data contains "observation" and "actions"
        2. CFGRL mode: data contains "dones", "advantages", "raw_actions", etc.
        """
        is_sft_mode = "observation" in data and "actions" in data

        if is_sft_mode:
            observation = data["observation"]
            actions = data["actions"]
            device = actions.device
        else:
            device = data["dones"].device
            observation = self.input_transform(data, transpose=False)
            observation = Observation.from_dict(observation)
            actions = data["raw_actions"]

        observation = self._move_observation_to_device(observation, device)
        actions = actions.to(device=device, dtype=torch.float32)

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
        advantage = advantage.to(dtype=torch.bool)
        routing = compute_cfg_routing_masks(
            advantage,
            positive_only_conditional=self.config.positive_only_conditional,
            unconditional_prob=self.config.unconditional_prob,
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
        positive_guidance_lang_tokens = observation.tokenized_positive_guidance_prompt
        positive_guidance_lang_masks = (
            observation.tokenized_positive_guidance_prompt_mask
        )
        negative_guidance_lang_tokens = observation.tokenized_negative_guidance_prompt
        negative_guidance_lang_masks = (
            observation.tokenized_negative_guidance_prompt_mask
        )

        if self.config.positive_only_conditional:
            if (
                positive_guidance_lang_tokens is None
                or positive_guidance_lang_masks is None
            ):
                raise ValueError(
                    "Observation must include tokenized_positive_guidance_prompt "
                    "and tokenized_positive_guidance_prompt_mask."
                )
            final_lang_tokens = torch.where(
                positive_conditional_mask.unsqueeze(-1),
                positive_guidance_lang_tokens,
                lang_tokens,
            )
            final_lang_masks = torch.where(
                positive_conditional_mask.unsqueeze(-1),
                positive_guidance_lang_masks,
                lang_masks,
            )
        else:
            if (
                positive_guidance_lang_tokens is None
                or positive_guidance_lang_masks is None
                or negative_guidance_lang_tokens is None
                or negative_guidance_lang_masks is None
            ):
                raise ValueError(
                    "Observation must include positive and negative tokenized "
                    "guidance prompts and masks."
                )
            guidance_lang_tokens = torch.where(
                positive_mask.unsqueeze(-1),
                positive_guidance_lang_tokens,
                negative_guidance_lang_tokens,
            )
            guidance_lang_masks = torch.where(
                positive_mask.unsqueeze(-1),
                positive_guidance_lang_masks,
                negative_guidance_lang_masks,
            )
            final_lang_tokens = torch.where(
                conditional_mask.unsqueeze(-1),
                guidance_lang_tokens,
                lang_tokens,
            )
            final_lang_masks = torch.where(
                conditional_mask.unsqueeze(-1),
                guidance_lang_masks,
                lang_masks,
            )

        routed_obs = openpi_model.Observation(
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

        conditional_count = conditional_mask.sum().item()
        unconditional_count = (~conditional_mask).sum().item()
        positive_label_count = positive_mask.sum().item()
        negative_label_count = negative_mask.sum().item()

        metrics = {
            "conditional_count": conditional_count,
            "unconditional_count": unconditional_count,
            "conditional_loss_sum": self._masked_loss_sum(
                per_sample_loss, conditional_mask
            ),
            "unconditional_loss_sum": self._masked_loss_sum(
                per_sample_loss, ~conditional_mask
            ),
            "positive_label_count": positive_label_count,
            "negative_label_count": negative_label_count,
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

    def obs_processor(self, env_obs: dict[str, Any]) -> dict[str, Any]:
        processed_obs = {
            "observation/image": env_obs["main_images"],
            "prompt": env_obs["task_descriptions"],
        }
        positive_guidance_prompt = [
            f"{desc}\nAdvantage: positive" for desc in env_obs["task_descriptions"]
        ]
        negative_guidance_prompt = [
            f"{desc}\nAdvantage: negative" for desc in env_obs["task_descriptions"]
        ]
        processed_obs["positive_guidance_prompt"] = positive_guidance_prompt
        processed_obs["negative_guidance_prompt"] = negative_guidance_prompt
        if "calvin" in self.config.config_name:
            state = env_obs["states"]
            processed_obs["observation/state_ee_pos"] = state[:, :3]
            processed_obs["observation/state_ee_rot"] = state[:, 3:6]
            processed_obs["observation/state_gripper"] = state[:, 6:7]
        else:
            state = env_obs["states"]
            if torch.is_tensor(state):
                state = state.to(dtype=torch.float32)
            processed_obs["observation/state"] = state
        if env_obs["wrist_images"] is not None:
            processed_obs["observation/wrist_image"] = env_obs["wrist_images"]
        return processed_obs

    def precision_processor(self, processed_obs: dict[str, Any]) -> dict[str, Any]:
        device = self.device
        for key, value in processed_obs.items():
            if isinstance(value, list):
                processed_obs[key] = [
                    item.to(device=device).contiguous()
                    if torch.is_tensor(item)
                    else item
                    for item in value
                ]
            elif torch.is_tensor(value):
                processed_obs[key] = value.to(device=device).contiguous()
            elif isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    processed_obs[key][sub_key] = sub_value.to(
                        device=device
                    ).contiguous()
        return processed_obs

    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        mode: Literal["train", "eval"] = "train",
        compute_values: bool = True,
        return_obs: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del mode, compute_values, return_obs
        to_process_obs = self.obs_processor(env_obs)
        processed_obs = self.input_transform(to_process_obs, transpose=False)
        processed_obs = self.precision_processor(processed_obs)
        observation = Observation.from_dict(processed_obs)
        outputs = self.sample_actions(observation)
        actions = self.output_transform(
            {"actions": outputs["actions"], "state": observation.state}
        )["actions"].numpy()
        forward_inputs = {
            "raw_actions": outputs["actions"],
            "tokenized_prompt": processed_obs["tokenized_prompt"],
            "tokenized_prompt_mask": processed_obs["tokenized_prompt_mask"],
            "tokenized_positive_guidance_prompt": processed_obs[
                "tokenized_positive_guidance_prompt"
            ],
            "tokenized_positive_guidance_prompt_mask": processed_obs[
                "tokenized_positive_guidance_prompt_mask"
            ],
            "tokenized_negative_guidance_prompt": processed_obs[
                "tokenized_negative_guidance_prompt"
            ],
            "tokenized_negative_guidance_prompt_mask": processed_obs[
                "tokenized_negative_guidance_prompt_mask"
            ],
        }
        forward_inputs.update(to_process_obs)
        forward_inputs.pop("prompt", None)
        forward_inputs.pop("positive_guidance_prompt", None)
        forward_inputs.pop("negative_guidance_prompt", None)
        return actions, {"forward_inputs": forward_inputs}

    @torch.no_grad()
    def sample_actions(
        self,
        observation: Observation,
        noise: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample actions with Classifier-Free Guidance.

        Uses ``v = (1 - w) * v_uncond + w * v_cond`` when
        ``guidance_type != "no_guide"``, and ``v = v_uncond`` otherwise.
        """
        guidance_type = self.config.guidance_type
        if self.config.positive_only_conditional and guidance_type == "negative":
            raise ValueError(
                "guidance_type='negative' is incompatible with "
                "positive_only_conditional training."
            )

        bsize = observation.state.shape[0]
        device = observation.state.device
        num_steps = self.config.num_steps
        if noise is None:
            noise = torch.randn(
                bsize,
                self.action_horizon,
                self.action_dim,
                device=device,
                dtype=torch.float32,
            )
        else:
            noise = noise.to(device=device, dtype=torch.float32)

        base_obs = openpi_model.preprocess_observation(observation, train=False)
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

            cond_obs = openpi_model.Observation(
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

        dt = -1.0 / num_steps
        x_t = noise
        time: float | torch.Tensor = 1.0
        if self.config.pytorch_numerics:
            time = torch.tensor(time, dtype=torch.float32, device=device)
            dt = torch.tensor(dt, dtype=torch.float32, device=device)

        while time >= -dt / 2:
            expanded_time = (
                time.expand(bsize)
                if self.config.pytorch_numerics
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
                scale = self.config.cfgrl_guidance_scale
                v_t = (1.0 - scale) * v_t_uncond + scale * v_t_cond

            x_t = x_t + dt * v_t
            time = time + dt

        return {"actions": x_t}
