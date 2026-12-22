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

"""Native Flux Action SFT, Libero rollout, and joint flow-SDE replay."""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.models.embodiment.flux3_action.codec import Flux3ActionCodec


def flow_sde_transition(
    x_t: torch.Tensor,
    velocity: torch.Tensor,
    t: torch.Tensor,
    t_next: torch.Tensor,
    noise_level: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the Gaussian transition for ``x_t = t * noise + (1-t) * x0``."""
    delta = t - t_next
    if bool((delta <= 0).any()):
        raise ValueError(
            f"Flux3 flow timesteps must strictly decrease, got delta range "
            f"[{delta.min().item()}, {delta.max().item()}]"
        )
    # The first step has t=1; use t_next in its finite-variance denominator.
    t_safe = torch.where(t >= 1.0, t_next, t).clamp(max=1.0 - 1e-4)
    sigma = noise_level * torch.sqrt(t / (1.0 - t_safe))
    std = torch.sqrt(delta) * sigma
    x0 = x_t - t * velocity
    x1 = x_t + (1.0 - t) * velocity
    mean = (1.0 - t_next) * x0 + (t_next - sigma.square() * delta / (2.0 * t)) * x1
    return mean, std


class Flux3ActionPolicy(nn.Module, BasePolicy):
    """Keep the native policy under one stable prefix for actor/rollout parity."""

    _no_split_modules = ["ModeBlock", "SingleStreamBlock"]
    _fsdp_wrap_embeddings = False

    def __init__(
        self,
        native_policy: nn.Module,
        *,
        model_cfg: Mapping[str, Any] | None = None,
        nft_num_steps: int = 4,
        noise_level: float = 0.5,
    ):
        super().__init__()
        if nft_num_steps < 1:
            raise ValueError(
                f"Flux3 nft_num_steps must be at least 1, got {nft_num_steps}"
            )
        if not math.isfinite(noise_level) or noise_level <= 0:
            raise ValueError(
                f"Flux3 noise_level must be finite and positive, got {noise_level}"
            )
        self.flux = native_policy
        self.model_cfg = model_cfg if model_cfg is not None else {}
        self.codec = Flux3ActionCodec(self.flux.config, self.model_cfg)
        self.config = SimpleNamespace(num_steps=int(nft_num_steps))
        self.noise_level = float(noise_level)
        self._text_encoder_offloaded = False

    @property
    def device(self) -> torch.device:
        return self.flux.device

    def _option(self, name: str, default: Any) -> Any:
        return self.model_cfg.get(name, default)

    def forward(
        self, forward_type: ForwardType = ForwardType.DEFAULT, **kwargs: Any
    ) -> dict[str, Any]:
        if forward_type in (ForwardType.DEFAULT, ForwardType.SFT):
            return self.default_forward(**kwargs)
        if forward_type == ForwardType.NFT:
            return self.nft_forward(**kwargs)
        raise NotImplementedError(
            f"Flux3 supports DEFAULT (SFT), SFT and NFT, got {forward_type}"
        )

    def prepare_for_inference(self, device: Any) -> None:
        """Place the rollout replica without replacing its trainable DiT modules."""
        if not self._text_encoder_offloaded:
            self.flux.set_text_encoder_offload(True)
            self._text_encoder_offloaded = True
        self.flux.to(device)

    def _place_frozen(self, offload_text_encoder: bool = False) -> None:
        """Move the eval-only VAE and text encoder onto the trainable DiT device.

        FSDP2 shards and places only the DiT, so ``frozen`` starts on the CPU it
        was loaded on; encoding frames and captions there costs minutes per step.
        Offloading the text encoder keeps its 8.9 GB off the device; upstream
        visits the device only for a caption that is not cached yet.
        """
        device = self.device
        for module in self.flux.frozen.modules():
            if offload_text_encoder and module is self.flux.frozen.text_encoder:
                continue
            parameter = next(module.parameters(), None)
            if parameter is None or parameter.device != device:
                module.to(device)
        if offload_text_encoder and not self._text_encoder_offloaded:
            self.flux.set_text_encoder_offload(True)
            self._text_encoder_offloaded = True

    def gradient_checkpointing_enable(self, **kwargs: Any) -> None:
        del kwargs
        from flux_action.training.distributed import apply_activation_checkpointing

        apply_activation_checkpointing(self.flux.dit)

    def _prepare_native(self, batch: dict[str, Any]) -> dict[str, Any]:
        if self.flux.config.inference_profile != "history":
            return batch
        from flux_action.processing import history

        return history.observation_window(batch, self.flux.config)

    @torch.no_grad()
    def _conditioning(
        self, batch: dict[str, Any]
    ) -> tuple[dict[str, torch.Tensor], list[torch.Tensor]]:
        from flux_action.processing import history

        cfg = self.flux.config
        cams = self.flux._cameras(batch)
        if cfg.inference_profile == "history":
            states, commands = batch["state"], batch["command_history"]
            if cams.shape[0] != states.shape[0] or cams.device != states.device:
                raise ValueError(
                    "Flux3 history states and cameras must share batch size and device"
                )
            conditions = [
                history.pack_conditioning(
                    self.flux.video_vae,
                    cams[index],
                    states[index : index + 1],
                    commands[index : index + 1],
                    cfg,
                )
                for index in range(states.shape[0])
            ]
            captions = self.flux._captions(batch, states.shape[0])
        else:
            cams = cams[:, :, :1]
            states = self.flux._flip(self.flux._state(batch))
            token = self.flux._normalize_state(states)
            conditions = [
                self.flux._encode_observation(cams[index], token[index : index + 1])
                for index in range(states.shape[0])
            ]
            captions = self.flux._captions(batch, states.shape[0])
        contexts = self.flux._contexts(
            captions,
            self.device,
            fixed_length=cfg.text_fixed_length
            if cfg.inference_profile == "history"
            else None,
        )
        merged = {
            key: torch.cat([condition[key] for condition in conditions], dim=0)
            for key in conditions[0]
        }
        return merged, [context for context, _ in contexts]

    def _video_frames(self) -> int:
        from flux_action.processing import packing

        cfg = self.flux.config
        if cfg.inference_profile == "history":
            return packing.latent_frames(cfg.chunk_size)
        return packing.latent_frames(cfg.window_frames) - 1

    def _stream_ids(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from flux_action.models.positional import (
            batched_prc_action,
            batched_prc_vid,
            times_to_ids,
        )
        from flux_action.processing import packing

        cfg = self.flux.config
        rich_history = cfg.inference_profile == "history"
        n_pred = self._video_frames()
        _, video_ids = batched_prc_vid(
            torch.zeros(batch_size, packing.LATENT_CHANNELS, n_pred, *cfg.latent_hw),
            packing.video_time_ids(
                n_pred,
                packing.latent_frames(cfg.n_obs_steps) if rich_history else 1,
                batch_size,
                fps=cfg.video_position_fps if rich_history else cfg.fps,
            ),
        )
        times = (
            torch.arange(cfg.chunk_size).float()[None].expand(batch_size, -1) / cfg.fps
            if rich_history
            else packing.default_action_times(batch_size, cfg.chunk_size, cfg.fps)
        )
        _, action_ids = batched_prc_action(
            torch.zeros(batch_size, cfg.action_dim, cfg.chunk_size), times_to_ids(times)
        )
        return video_ids.to(device), action_ids.to(device)

    def _initial_streams(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from flux_action.models.positional import (
            batched_prc_action,
            batched_prc_vid,
            times_to_ids,
        )
        from flux_action.processing import packing

        cfg = self.flux.config
        n_pred = self._video_frames()
        base_seed = int(self._option("seed", 0))
        video_noise, action_noise = [], []
        for index in range(batch_size):
            rng = torch.Generator().manual_seed(base_seed + index)
            video_noise.append(
                torch.randn(
                    1, packing.LATENT_CHANNELS, n_pred, *cfg.latent_hw, generator=rng
                )
            )
            action_noise.append(
                torch.randn(1, cfg.action_dim, cfg.chunk_size, generator=rng)
            )
        video_noise = torch.cat(video_noise)
        action_noise = torch.cat(action_noise)
        rich_history = cfg.inference_profile == "history"
        video, video_ids = batched_prc_vid(
            video_noise,
            packing.video_time_ids(
                n_pred,
                packing.latent_frames(cfg.n_obs_steps) if rich_history else 1,
                batch_size,
                fps=cfg.video_position_fps if rich_history else cfg.fps,
            ),
        )
        times = (
            torch.arange(cfg.chunk_size).float()[None].expand(batch_size, -1) / cfg.fps
            if rich_history
            else packing.default_action_times(batch_size, cfg.chunk_size, cfg.fps)
        )
        action, action_ids = batched_prc_action(action_noise, times_to_ids(times))
        joint_noise = torch.cat([video.flatten(1), action.flatten(1)], dim=1)
        return (
            video.to(device),
            action.to(device),
            video_ids.to(device),
            action_ids.to(device),
            joint_noise,
        )

    def _joint_velocity(
        self,
        video: torch.Tensor,
        action: torch.Tensor,
        timesteps: torch.Tensor,
        video_ids: torch.Tensor,
        action_ids: torch.Tensor,
        conditioning: dict[str, torch.Tensor],
        contexts: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from flux_action.models.text_encoder import VEC_DIM
        from flux_action.processing import packing

        batch_size = action.shape[0]
        action_key = f"x_{self.flux.modality}"
        kwargs = {
            "x_video": video,
            "x_video_ids": video_ids,
            "x_video_timesteps": timesteps[:, None].expand(video.shape[:2]),
            action_key: action,
            f"{action_key}_ids": action_ids,
            f"{action_key}_timesteps": timesteps[:, None].expand(action.shape[:2]),
            **conditioning,
            "x_video_cond_timesteps": torch.zeros(
                *conditioning["x_video_cond"].shape[:2], device=self.device
            ),
            f"{action_key}_cond_timesteps": torch.zeros(
                *conditioning[f"{action_key}_cond"].shape[:2], device=self.device
            ),
        }
        packed, seqlens = packing.pack_windows(kwargs, contexts, VEC_DIM)
        prediction = self.flux.dit(**self.flux._cast_inputs(packed), seqlens=seqlens)
        video_velocity = prediction["x_video"].reshape(batch_size, *video.shape[1:])
        action_velocity = prediction[action_key].reshape(batch_size, *action.shape[1:])
        return video_velocity.float(), action_velocity.float()

    def _joint_shape(self, batch_size: int) -> tuple[int, int, int]:
        from flux_action.processing import packing

        cfg = self.flux.config
        video_tokens = self._video_frames() * math.prod(cfg.latent_hw)
        video_width = video_tokens * packing.LATENT_CHANNELS
        action_width = cfg.chunk_size * cfg.action_dim
        expected = (batch_size, video_width + action_width)
        return expected, video_width, action_width

    def sft_forward(self, data: dict[str, Any]) -> dict[str, Any]:
        """Run the upstream prepare/forward pair and expose its detached sub-losses."""
        # Captions repeat across windows, so the cache keeps the encoder's 8.9 GB
        # off the device after the first encode while the VAE stays resident.
        self._place_frozen(offload_text_encoder=True)
        host_keys = {"task", "window_seed", "episode_index", "start"}
        batch = {
            key: (
                value
                if key in host_keys
                or key.startswith("images.")
                or not isinstance(value, torch.Tensor)
                else value.to(self.device)
            )
            for key, value in data.items()
        }
        prepared = self.flux.prepare(batch)
        loss, info = self.flux(batch, prepared=prepared)
        return {
            "loss": loss,
            "loss_video": torch.as_tensor(
                info["video_mse"], device=loss.device
            ).detach(),
            "loss_action": torch.as_tensor(
                info["action_mse"], device=loss.device
            ).detach(),
            "n_valid_windows": info["n_valid_windows"],
        }

    def default_forward(
        self, data: dict[str, Any] | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        if data is None:
            data = kwargs.get("data")
        if data is None:
            raise ValueError(
                "Flux3 default_forward requires data from the SFT dataloader"
            )
        return self.sft_forward(data)

    @torch.no_grad()
    def predict_action_batch(
        self, env_obs: dict[str, Any], mode: str = "eval", **kwargs: Any
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        del kwargs
        encoded = self.codec.encode(env_obs)
        if mode == "eval":
            return self._predict_eval(encoded)
        if mode == "train":
            return self._predict_train(encoded)
        raise ValueError(
            f"Unsupported Flux3 rollout mode {mode!r}; expected 'eval' or 'train'"
        )

    def _predict_eval(self, encoded: dict[str, torch.Tensor]):
        batch = self._prepare_native(self.codec.native_batch(encoded, self.device))
        was_training = self.flux.training
        try:
            native_actions = self.flux.predict_action_chunk(batch)
        finally:
            self.flux.train(was_training)
        actions = self.codec.actions_to_env(native_actions)
        batch_size = actions.shape[0]
        return actions, {
            "prev_logprobs": torch.zeros_like(actions),
            # Flux3 has no value head and GRPO is critic-free, so the batch
            # carries no prev_values. A tensor here would be time-truncated
            # independently of prev_logprobs and desync the trainer's row count.
            "prev_values": None,
            "forward_inputs": {"action": actions.reshape(batch_size, -1)},
        }

    def _predict_train(self, encoded: dict[str, torch.Tensor]):
        cfg = self.flux.config
        if self.codec.spec.chunk != cfg.chunk_size:
            raise ValueError(
                "Flux3 NFT v1 requires num_action_chunks == native chunk_size so action-level "
                f"masks align, got {self.codec.spec.chunk} and {cfg.chunk_size}"
            )
        batch = self._prepare_native(self.codec.native_batch(encoded, self.device))
        conditioning, contexts = self._conditioning(batch)
        batch_size = encoded["state"].shape[0]
        video, action, video_ids, action_ids, initial_noise = self._initial_streams(
            batch_size, self.device
        )
        schedule = torch.linspace(
            1.0, 0.0, self.config.num_steps + 1, device=self.device
        )
        shift = cfg.sampler_shift
        if shift is not None:
            if not math.isfinite(shift) or shift <= 0.0:
                raise ValueError(
                    f"Flux3 sampler_shift must be finite and positive, got {shift}"
                )
            # Use the eval sampler's rational shift so both grids space the
            # noise levels the same way.
            from flux_action.processing import packing

            schedule = packing.rational_time_shift(schedule, shift)
        for step in range(self.config.num_steps):
            t = schedule[step].expand(batch_size)
            t_next = schedule[step + 1].expand(batch_size)
            video_velocity, action_velocity = self._joint_velocity(
                video, action, t, video_ids, action_ids, conditioning, contexts
            )
            video_mean, video_std = flow_sde_transition(
                video,
                video_velocity,
                t[:, None, None],
                t_next[:, None, None],
                self.noise_level,
            )
            action_mean, action_std = flow_sde_transition(
                action,
                action_velocity,
                t[:, None, None],
                t_next[:, None, None],
                self.noise_level,
            )
            video = video_mean + video_std * torch.randn_like(video_mean)
            action = action_mean + action_std * torch.randn_like(action_mean)
        native_targets = action / cfg.action_scale
        reference = (
            self.flux._action_reference(batch)
            if cfg.inference_profile == "history"
            else self.flux._state(batch)
        )
        native_actions = self.flux.actions_from_targets(native_targets, reference)
        actions = self.codec.actions_to_env(native_actions)
        joint_endpoint = torch.cat([video.flatten(1), action.flatten(1)], dim=1).cpu()
        forward_inputs = self.codec.replay_observations(batch, encoded["prompts"])
        forward_inputs.update(
            action=actions.reshape(batch_size, -1),
            nft_x0=action.cpu(),
            nft_joint_x0=joint_endpoint,
            nft_joint_noise=initial_noise,
            nft_noise_level=torch.full(
                (batch_size,), self.noise_level, dtype=torch.float32
            ),
        )
        return actions, {
            "prev_logprobs": torch.zeros_like(actions),
            # Flux3 has no value head and GRPO is critic-free, so the batch
            # carries no prev_values. A tensor here would be time-truncated
            # independently of prev_logprobs and desync the trainer's row count.
            "prev_values": None,
            "forward_inputs": forward_inputs,
        }

    def nft_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        nft_inputs: dict[str, torch.Tensor],
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Recompute action velocity while preserving the shared noisy video stream."""
        del kwargs
        action = nft_inputs["x_t"].float()
        cfg = self.flux.config
        expected_action = (-1, cfg.chunk_size, cfg.action_dim)
        if (
            action.ndim != 3
            or action.shape[1:] != expected_action[1:]
            or not torch.isfinite(action).all()
        ):
            raise ValueError(
                f"Flux3 NFT x_t must be finite (B, {cfg.chunk_size}, {cfg.action_dim}), "
                f"got {tuple(action.shape)}"
            )
        batch_size = action.shape[0]
        timesteps = nft_inputs["timesteps"].float()
        if timesteps.numel() != batch_size:
            raise ValueError(
                f"Flux3 NFT needs one timestep per sample ({batch_size}), got {tuple(timesteps.shape)}"
            )
        timesteps = timesteps.reshape(batch_size)
        if not torch.isfinite(timesteps).all() or bool(
            ((timesteps < 0) | (timesteps > 1)).any()
        ):
            raise ValueError("Flux3 NFT timesteps must be finite values in [0, 1]")
        endpoint = forward_inputs["nft_joint_x0"].to(action.device).float()
        noise = forward_inputs["nft_joint_noise"].to(action.device).float()
        expected_joint, video_width, _ = self._joint_shape(batch_size)
        if (
            endpoint.shape != expected_joint
            or noise.shape != expected_joint
            or not torch.isfinite(endpoint).all()
            or not torch.isfinite(noise).all()
        ):
            raise ValueError(
                f"Flux3 joint endpoint/noise must be finite {expected_joint}, "
                f"got endpoint={tuple(endpoint.shape)}, noise={tuple(noise.shape)}"
            )
        action_endpoint = forward_inputs["nft_x0"].to(action.device).float()
        if (
            action_endpoint.shape != action.shape
            or not torch.isfinite(action_endpoint).all()
            or not torch.equal(
                endpoint[:, video_width:].reshape(action.shape), action_endpoint
            )
        ):
            raise ValueError(
                "Flux3 joint endpoint action slice must match finite nft_x0 with shape "
                f"{tuple(action.shape)}, got {tuple(action_endpoint.shape)}"
            )
        video_tokens = video_width // (self._video_frames() * math.prod(cfg.latent_hw))
        video = (
            (1.0 - timesteps[:, None]) * endpoint[:, :video_width]
            + timesteps[:, None] * noise[:, :video_width]
        ).reshape(batch_size, -1, video_tokens)
        batch = self._prepare_native(
            self.codec.native_batch(forward_inputs, action.device)
        )
        self._place_frozen(offload_text_encoder=True)
        conditioning, contexts = self._conditioning(batch)
        video_ids, action_ids = self._stream_ids(batch_size, action.device)
        _, velocity = self._joint_velocity(
            video, action, timesteps, video_ids, action_ids, conditioning, contexts
        )
        return {"v_theta": velocity}
