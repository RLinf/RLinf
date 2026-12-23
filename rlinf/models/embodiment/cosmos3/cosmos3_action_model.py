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

"""Cosmos3 action model: SFT and NFT forwards with native HF action sampling."""

from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.models.embodiment.cosmos3.action_codec import (
    build_policy_action_batch,
    shifted_timesteps,
)
from rlinf.models.embodiment.cosmos3.cosmos3_policy import (
    Cosmos3Policy,
    decode_prompts,
)


def flow_sde_transition(
    x_t: torch.Tensor,
    velocity: torch.Tensor,
    t: torch.Tensor,
    t_next: torch.Tensor,
    noise_level: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the Pi0-style Gaussian transition in Cosmos3's flattened state."""
    delta = t - t_next
    if bool((delta <= 0).any()):
        raise ValueError("Cosmos3 flow timesteps must strictly decrease")
    # Match Pi0's finite first-step variance: use the next timestep in the
    # denominator when t=1 instead of dividing by zero.
    t_safe = torch.where(t >= 1.0, t_next, t).clamp(max=1.0 - 1e-4)
    sigma = noise_level * torch.sqrt(t / (1.0 - t_safe))
    std = torch.sqrt(delta) * sigma
    x0 = x_t - t * velocity
    x1 = x_t + (1.0 - t) * velocity
    mean = (1.0 - t_next) * x0 + (t_next - sigma.square() * delta / (2.0 * t)) * x1
    return mean, std


class Cosmos3ActionModel(Cosmos3Policy, nn.Module, BasePolicy):
    """Train and sample the native OmniMoT action model."""

    @property
    def uses_native_lora(self) -> bool:
        """Report adapters installed by Cosmos before FSDP wrapping."""
        return bool(self.omni.config.lora_enabled)

    def weight_sync_parameter_names(self) -> list[str]:
        """Use the native state-dict names after activation-checkpoint hooks."""
        from rlinf.models.embodiment.cosmos3.weight_mapping import (
            strip_wrapper_prefixes,
        )
        from rlinf.utils.utils import collect_param_names_need_sync

        return [
            strip_wrapper_prefixes(name) for name in collect_param_names_need_sync(self)
        ]

    _no_split_modules: list[str] = [
        "MoTDecoderLayer",
        "PackedAttentionMoT",
        "Cosmos3VFMNetwork",
    ]
    _fsdp_wrap_embeddings: bool = False

    def __init__(
        self,
        model: nn.Module,
        *,
        model_cfg: Any = None,
        lr_multipliers: dict[str, float] | None = None,
        ema_enabled: bool = True,
    ):
        super().__init__()
        self.omni = model
        self.model_cfg = model_cfg
        self.config = SimpleNamespace(
            num_steps=int(self._option("num_inference_steps", 30))
        )
        self.lr_multipliers = dict(lr_multipliers or {})
        self._ema_enabled = bool(ema_enabled) and bool(
            getattr(getattr(model, "config", None), "ema", None)
            and model.config.ema.enabled
        )
        self._global_step = 0
        self._frozen_cpu_weights = {}
        if bool(self._option("is_lora", False)):
            self._refresh_frozen_cpu_weights()

    def _refresh_frozen_cpu_weights(self) -> None:
        from torch.distributed.tensor import DTensor

        for name, parameter in self.omni.net.named_parameters():
            if parameter.requires_grad or isinstance(parameter, DTensor):
                self._frozen_cpu_weights.pop(name, None)
            elif parameter.device.type == "cpu":
                self._frozen_cpu_weights[name] = parameter.detach()

    def to(self, *args: Any, **kwargs: Any) -> "Cosmos3ActionModel":
        """Use frozen CPU views for unsharded native-adapter offload."""
        if self._frozen_cpu_weights:
            from torch.distributed.tensor import DTensor

            device, dtype, _, _ = torch._C._nn._parse_to(*args, **kwargs)
            if dtype is not None:
                self._frozen_cpu_weights = {
                    name: value.to(dtype=dtype)
                    for name, value in self._frozen_cpu_weights.items()
                }
            if device is not None and device.type == "cpu":
                for name, parameter in self.omni.net.named_parameters():
                    if (
                        name in self._frozen_cpu_weights
                        and not parameter.requires_grad
                        and not isinstance(parameter, DTensor)
                    ):
                        parameter.data = self._frozen_cpu_weights[name].to(
                            dtype=parameter.dtype
                        )
        result = super().to(*args, **kwargs)
        if self._frozen_cpu_weights:
            self._refresh_frozen_cpu_weights()
        return result

    @property
    def device(self) -> torch.device:
        return next(self.omni.parameters()).device

    def _compute_device(self) -> torch.device:
        from rlinf.scheduler import Worker

        device = getattr(self.omni, "tensor_kwargs", {}).get("device")
        if isinstance(device, torch.device):
            if (
                device.type == Worker.torch_device_type
                and device.index is None
                and Worker.torch_platform.is_available()
            ):
                return torch.device(
                    Worker.torch_device_type, Worker.torch_platform.current_device()
                )
            return device
        if isinstance(device, int) and not isinstance(device, bool):
            return torch.device(Worker.torch_device_type, device)
        if device is not None:
            device_str = str(device)
            if device_str.isdigit():
                return torch.device(Worker.torch_device_type, int(device_str))
            if (
                device_str == Worker.torch_device_type
                and Worker.torch_platform.is_available()
            ):
                return torch.device(
                    Worker.torch_device_type, Worker.torch_platform.current_device()
                )
            return torch.device(device_str)
        return self.device

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Accept EMA-enabled SFT weights and wrapper-normalized keys."""
        from rlinf.models.embodiment.cosmos3.weight_mapping import (
            strip_wrapper_prefixes,
        )

        target_by_stripped = {
            strip_wrapper_prefixes(key): key for key in self.state_dict().keys()
        }
        remapped = {}
        for key, value in state_dict.items():
            stripped = strip_wrapper_prefixes(key)
            if not self._ema_enabled and stripped.startswith("omni.net_ema."):
                continue
            remapped[target_by_stripped.get(stripped, key)] = value
        result = super().load_state_dict(remapped, strict=strict, assign=assign)
        if self._frozen_cpu_weights:
            state_names = {strip_wrapper_prefixes(name) for name in state_dict}
            for name, parameter in self.omni.net.named_parameters():
                if f"omni.net.{strip_wrapper_prefixes(name)}" in state_names:
                    if not parameter.requires_grad:
                        self._frozen_cpu_weights[name] = parameter.detach().cpu()
        return result

    def prepare_lerobot_sft_batch(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        """Build a supervised batch from online LeRobot samples."""
        from rlinf.models.embodiment.cosmos3.tasks.dagger import (
            prepare_lerobot_sft_batch,
        )

        return prepare_lerobot_sft_batch(batch, self._codec(), self.omni)

    def set_global_step(self, step: int) -> None:
        # DAgger can take multiple optimizer steps per rollout version.
        if self._option("task", None) != "dagger":
            self.on_optimizer_step(step)

    def on_optimizer_step(self, step: int, *, restored: bool = False) -> None:
        """Advance the native training clock and update EMA after successful steps."""
        step = int(step)
        if not restored and self._ema_enabled and step == self._global_step + 1:
            self._update_ema(self._global_step)
        self._global_step = step

    @torch.no_grad()
    def _update_ema(self, iteration: int) -> None:
        model = self.omni
        if not getattr(model, "config", None) or not model.config.ema.enabled:
            return
        net = getattr(model, "net", None)
        net_ema = getattr(model, "net_ema", None)
        worker = getattr(model, "net_ema_worker", None)
        if net is None or net_ema is None or worker is None:
            return
        if getattr(model, "_uses_aux_loss_free_load_balancing", False) or getattr(
            model, "_uses_ema_router_bias", False
        ):
            for sync_fn in ("sync_expert_biases_to_ema", "sync_router_biases_to_ema"):
                fn = getattr(model, sync_fn, None)
                if callable(fn):
                    fn()
        beta = model.ema_beta(iteration)
        worker.update_average(net, net_ema, beta=beta)

    def forward(
        self, forward_type: ForwardType = ForwardType.DEFAULT, **kwargs
    ) -> dict[str, torch.Tensor]:
        """Use SFT by default, or dispatch to the NFT training forward."""
        if forward_type in (ForwardType.DEFAULT, ForwardType.SFT):
            return self.default_forward(**kwargs)
        if forward_type == ForwardType.NFT:
            return self.nft_forward(**kwargs)
        raise NotImplementedError(
            f"Cosmos3 supports DEFAULT (SFT), SFT or NFT, got {forward_type}"
        )

    def nft_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        nft_inputs: dict[str, torch.Tensor],
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """Predict raw action velocities on a resampled joint flow state.

        The visual endpoint and noise are shared by the frozen reference and
        training forwards. Only unpadded action dimensions contribute to NFT.
        """
        actions = nft_inputs["x_t"].float()
        sigmas = nft_inputs["timesteps"].float().reshape(-1, 1)
        n, horizon, raw_dim = actions.shape
        self._set_device(actions.device)
        self._ensure_vision_device_patch()
        batch = self._build_batch(
            forward_inputs["images"], forward_inputs["prompts"], device=actions.device
        )
        with torch.no_grad():
            plans, clean, cond, _, _, reference, mask, has_actions = (
                self.omni._prepare_inference_data(batch, seed=[0] * n)
            )
        if not has_actions:
            raise ValueError("Cosmos3 NFT requires an action target")
        expected_horizon = int(self._option("num_action_chunks", 16))
        expected_raw_dim = int(self._option("raw_action_dim", 10))
        if horizon != expected_horizon or raw_dim != expected_raw_dim:
            raise ValueError(
                f"Invalid Cosmos3 NFT action shape: {tuple(actions.shape)}"
            )
        model_dim = self._validate_action_layout(
            clean, horizon=horizon, raw_dim=raw_dim
        )
        endpoint = forward_inputs["nft_joint_x0"].float()
        noise = forward_inputs["nft_joint_noise"].float()
        ref = torch.stack(reference).float()
        cond_mask = torch.stack(mask).float()
        if endpoint.shape != ref.shape or noise.shape != ref.shape:
            raise ValueError(
                f"Cosmos3 NFT joint state must match native shape {tuple(ref.shape)}, "
                f"got endpoint={tuple(endpoint.shape)}, noise={tuple(noise.shape)}"
            )
        action_width = horizon * model_dim
        x = (1 - sigmas) * endpoint + sigmas * noise
        x = cond_mask * ref + (1 - cond_mask) * x
        # Preserve the native visual layout; replace only the noisy action tail.
        padded_actions = torch.nn.functional.pad(actions, (0, model_dim - raw_dim))
        action_mask = cond_mask[:, -action_width:]
        action_state = action_mask * ref[:, -action_width:] + (
            1 - action_mask
        ) * padded_actions.flatten(1)
        x = torch.cat((x[:, :-action_width], action_state), dim=1)
        velocity = torch.stack(
            self.omni._get_velocity(
                noise_x=list(x.unbind(0)),
                timestep=self._velocity_timesteps(sigmas),
                text_tokens=cond,
                sequence_plans=plans,
                gen_data_clean=clean,
                has_noisy_actions=True,
            )
        ).float()
        return {
            "v_theta": velocity[:, -action_width:].reshape(n, horizon, model_dim)[
                :, :, :raw_dim
            ]
        }

    def default_forward(self, data: Any = None, **kwargs) -> dict[str, torch.Tensor]:
        """Compute the native Cosmos flow-matching SFT loss."""
        torch.compiler.cudagraph_mark_step_begin()
        if data is None:
            data = kwargs.get("data")
        if data is None:
            raise ValueError(
                "Cosmos3 default_forward requires `data` from the SFT dataloader."
            )
        from cosmos_framework.utils.misc import to as _cosmos_to

        # Cosmos reads token IDs and image sizes back as Python lists/integers.
        # Keep these on the host instead of copying them to CUDA and back.
        host_keys = {"text_token_ids", "image_size"}
        compute_device = self._compute_device()
        data = {
            key: value if key in host_keys else _cosmos_to(value, compute_device)
            for key, value in data.items()
        }
        self._ensure_vision_device_patch()
        output_batch, loss = self.omni.training_step(data, self._global_step)
        result: dict[str, Any] = {"loss": loss}
        if isinstance(output_batch, dict):
            for key, value in output_batch.items():
                if key != "loss" and torch.is_tensor(value) and value.numel() == 1:
                    result[key] = value.detach()
        return result

    def gradient_checkpointing_enable(self, **kwargs) -> None:
        return None

    def _ensure_vision_device_patch(self) -> None:
        """Cosmos builds image batches on CPU; move frames to the VAE device."""
        if getattr(self, "_vae_patch_applied", False):
            return
        import functools

        self._vae_patch_applied = True
        original = type(self.omni)._encode_vision_item

        def _patched(omni_self, state, *args, **kwargs):
            if hasattr(state, "device") and state.device.type == "cpu":
                state = state.to(self._compute_device())
            return original(omni_self, state, *args, **kwargs)

        self.omni._encode_vision_item = functools.partial(_patched, self.omni)

    def _validate_action_layout(self, clean: Any, *, horizon: int, raw_dim: int) -> int:
        if getattr(self.omni.config, "sound_gen", False):
            raise ValueError("Cosmos3 action replay requires a vision-action model")
        actual_horizon = int(clean.x0_tokens_action[0].shape[0])
        model_dim = int(clean.x0_tokens_action[0].shape[-1])
        if actual_horizon != horizon:
            raise ValueError(
                f"Cosmos3 action horizon mismatch: expected {horizon}, "
                f"got {actual_horizon}"
            )
        if raw_dim > model_dim:
            raise ValueError(
                f"Cosmos3 raw_action_dim ({raw_dim}) exceeds model_dim ({model_dim})"
            )
        return model_dim

    def _option(self, name: str, default):
        return (
            self.model_cfg.get(name, default) if self.model_cfg is not None else default
        )

    def _set_device(self, device: torch.device) -> None:
        self.omni.tensor_kwargs = {**self.omni.tensor_kwargs, "device": device}
        self.omni.tensor_kwargs_fp32 = {
            **self.omni.tensor_kwargs_fp32,
            "device": device,
        }
        sampler = getattr(self.omni, "sampler", None)
        if sampler is not None and getattr(sampler, "tensor_kwargs", None) is not None:
            sampler.tensor_kwargs = {**sampler.tensor_kwargs, "device": device}

    def prepare_for_inference(self, device: torch.device) -> None:
        """Move the rollout replica after the shared CPU model construction."""
        self.omni.to(device)
        self._set_device(device)

    def _build_batch(
        self,
        images: torch.Tensor,
        prompts: torch.Tensor,
        *,
        device: torch.device | None = None,
    ) -> dict:
        from cosmos_framework.inference.args import ModelMode
        from cosmos_framework.inference.inference import _merge_data_batches

        target_device = device if device is not None else self._compute_device()
        model_mode = getattr(ModelMode, "POLICY", None)
        mode_kwargs = {"model_mode": model_mode} if model_mode is not None else {}
        horizon = self._codec().action_horizon
        resolution = self._option("resolution", "256")
        batches = []
        for image, prompt in zip(images, decode_prompts(prompts), strict=True):
            batches.append(
                build_policy_action_batch(
                    video=image.cpu().permute(2, 0, 1).unsqueeze(1).contiguous(),
                    action=torch.zeros(horizon, int(self.omni.config.max_action_dim)),
                    raw_action_dim=int(self._option("raw_action_dim", 10)),
                    prompt=prompt,
                    view_point=str(self._option("action_view_point", "ego_view")),
                    additional_view_description=self._option(
                        "action_view_description", None
                    ),
                    domain_name=str(self._option("domain_name", "libero")),
                    action_chunk_size=horizon,
                    fps=int(self._option("fps", 20)),
                    resolution=str(resolution) if resolution is not None else None,
                    input_video_key=self.omni.input_video_key,
                    device=target_device,
                    **mode_kwargs,
                )
            )
        return _merge_data_batches(batches)

    @torch.no_grad()
    def generate_eval_actions(
        self,
        images: torch.Tensor,
        prompts: torch.Tensor,
        *,
        seed: int | list[int] | None = None,
        num_steps: int | None = None,
        guidance: float | None = None,
        has_wrist: bool = False,
    ) -> list[torch.Tensor]:
        """Sample native policy actions for HF evaluation and DAgger relabeling."""
        compute_device = self._compute_device()
        self._set_device(compute_device)
        self._ensure_vision_device_patch()
        batch = self._build_batch(images, prompts, device=compute_device)
        n = images.shape[0]
        codec = self._codec()
        if codec.is_dagger:
            captions = [
                codec.action_caption(task, video, size, fps, has_wrist=has_wrist)
                for task, (video,), size, fps in zip(
                    batch["prompt"],
                    batch[self.omni.input_video_key],
                    batch["image_size"],
                    batch["conditioning_fps"],
                    strict=True,
                )
            ]
            batch[self.omni.input_caption_key] = captions
            batch["prompt"] = captions

        if seed is None:
            seed = self._option("seed", 1140)
        if seed is None:
            seed = torch.randint(0, 2**31, (n,)).tolist()
        elif isinstance(seed, int):
            seed = [seed] * n
        if guidance is None:
            guidance = self._option("guidance", 1.5)
        output = self.omni.generate_samples_from_batch(
            batch,
            seed=seed,
            num_steps=self.config.num_steps if num_steps is None else int(num_steps),
            shift=float(self._option("shift", 10.0)),
            guidance=float(guidance),
        )
        if len(output.get("action", [])) != n:
            raise RuntimeError("Cosmos3 native eval returned no action batch")
        return output["action"]

    @torch.no_grad()
    def sample_train_actions(self, images: torch.Tensor, prompts: torch.Tensor):
        """Sample an SDE trajectory and return endpoints for NFT resampling."""
        compute_device = self._compute_device()
        self._set_device(compute_device)
        self._ensure_vision_device_patch()
        batch = self._build_batch(images, prompts, device=compute_device)
        n = images.shape[0]
        horizon = int(self._option("num_action_chunks", 16))
        raw_dim = int(self._option("raw_action_dim", 10))
        action_dim = int(self._option("action_dim", 7))
        steps = int(self._option("num_inference_steps", 30))
        shift = float(self._option("shift", 10.0))
        seeds = torch.randint(0, 2**31 - 1, (n,)).tolist()
        plans, clean, cond, _, initial, reference, mask, has_actions = (
            self.omni._prepare_inference_data(batch, seed=seeds)
        )
        if not has_actions:
            raise RuntimeError("Cosmos3 policy plan has no action target")
        model_dim = self._validate_action_layout(
            clean, horizon=horizon, raw_dim=raw_dim
        )
        x = torch.stack([value.float() for value in initial])
        ref = torch.stack([value.float() for value in reference])
        cond_mask = torch.stack([value.float() for value in mask])
        action_width = horizon * model_dim
        cond_mask[:, -action_width:].view(n, horizon, model_dim)[..., raw_dim:].fill_(1)
        ref[:, -action_width:].view(n, horizon, model_dim)[..., raw_dim:].zero_()
        x = cond_mask * ref + (1 - cond_mask) * x
        times = shifted_timesteps(steps, shift, compute_device)
        noise_level = float(self._option("noise_level", 0.5))
        if noise_level <= 0:
            raise ValueError("Cosmos3 RL noise_level must be positive")
        for step in range(steps):
            t = times[step].expand(n)
            velocity = torch.stack(
                self.omni._get_velocity(
                    noise_x=list(x.unbind(0)),
                    timestep=self._velocity_timesteps(t[:, None]),
                    text_tokens=cond,
                    sequence_plans=plans,
                    gen_data_clean=clean,
                    has_noisy_actions=True,
                )
            ).float()
            mean, std = flow_sde_transition(
                x, velocity, t[:, None], times[step + 1].expand(n, 1), noise_level
            )
            x_next = mean + std * torch.randn_like(mean)
            x_next = cond_mask * ref + (1 - cond_mask) * x_next
            x = x_next
        model_actions = x[:, -action_width:].reshape(n, horizon, model_dim)[
            :, :, :raw_dim
        ]
        endpoint = x.cpu()
        return list(model_actions.unbind(0)), {
            "prev_logprobs": torch.zeros(n, horizon, action_dim),
            "prev_values": None,
            "forward_inputs": {
                "images": images,
                "prompts": prompts,
                "nft_x0": model_actions.cpu(),
                "nft_joint_x0": endpoint,
                "nft_joint_noise": torch.randn(endpoint.shape),
                "nft_noise_level": torch.zeros(n),
            },
        }

    def _velocity_timesteps(self, sigmas: torch.Tensor) -> torch.Tensor:
        """Convert sampler sigmas to the native model's training timestep units."""
        scale = self.omni.config.rectified_flow_inference_config.num_train_timesteps
        return sigmas * float(scale)
