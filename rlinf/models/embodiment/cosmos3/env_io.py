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

"""Environment observation packing, native sampling and action decoding for Cosmos3."""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

import torch

from rlinf.models.embodiment.cosmos3.action_codec import (
    Cosmos3ActionCodec,
    encode_prompts,
)
from rlinf.models.embodiment.cosmos3.transforms import (
    CONCAT_VIEW_DESCRIPTION,
    prepare_camera_frames,
)


class Cosmos3EnvIO:
    """Handle native rollout I/O and provide the policy's LIBERO action normalizer."""

    @property
    def action_horizon(self) -> int:
        """Predict one action per transition between video frames."""
        return int(self.model_cfg.get("num_frames", 17)) - 1

    @cached_property
    def _action_codec(self) -> Cosmos3ActionCodec:
        from cosmos_framework.data.generator.action import action_processing

        stats_path = self.model_cfg.get("action_stats_path") or (
            Path(action_processing.__file__).parent
            / "normalizer_stats/libero_native_frame_wise_relative_rot6d.json"
        )
        return Cosmos3ActionCodec(
            {
                "action_stats_path": stats_path,
                "action_normalization": "quantile_rot",
                "num_action_chunks": self.model_cfg.get(
                    "num_action_chunks", self.action_horizon
                ),
            }
        )

    @cached_property
    def _action_normalizer(self):
        from cosmos_framework.data.generator.action.action_processing import (
            resolve_action_normalization,
        )

        stats = self._codec().stats
        if any(stats[key].shape != (10,) for key in ("q01", "q99")):
            raise ValueError("LIBERO rot6d requires 10-channel action statistics.")
        return resolve_action_normalization(
            "quantile_rot",
            {key: torch.from_numpy(value) for key, value in stats.items()},
        )

    def _action_caption(self, task, video, image_size, fps, viewpoint, idle_frames=0):
        from cosmos_framework.data.generator.action.json_formatter import (
            ActionPromptJsonFormatter,
        )

        data = {
            "ai_caption": task,
            "viewpoint": viewpoint,
            "video": video,
            "image_size": image_size,
            "conditioning_fps": fps,
            "idle_frames": idle_frames,
            "idle_frames_total": self.action_horizon,
            "mode": "policy",
        }
        if viewpoint == "concat_view":
            data["additional_view_description"] = CONCAT_VIEW_DESCRIPTION
        return json.dumps(ActionPromptJsonFormatter()(data)["ai_caption"])

    def _prepare_rollout_batch(self, env_obs: dict[str, Any]) -> dict[str, Any]:
        main = env_obs.get("main_images")
        if main is None:
            main = env_obs["images"]
        size = int(self.model_cfg.get("image_size", 256))
        images = prepare_camera_frames(main, size)
        viewpoint = "third_person_view"
        if env_obs.get("wrist_images") is not None:
            wrist = prepare_camera_frames(env_obs["wrist_images"], size)
            images = torch.cat([images, wrist], dim=-1)
            viewpoint = "concat_view"

        tasks = self._codec().extract_tasks(env_obs)
        batch = self._build_batch(
            images.permute(0, 2, 3, 1),
            encode_prompts(tasks, int(self._option("prompt_bytes", 512))),
            device=self.device,
            horizon=self.action_horizon,
        )
        captions = []
        for i, video in enumerate(batch[self.omni.input_video_key]):
            captions.append(
                self._action_caption(
                    tasks[i],
                    video[0],
                    batch["image_size"][i],
                    batch["conditioning_fps"][i],
                    viewpoint,
                )
            )
            video[0] = video[0].to(self.device)
        batch[self.omni.input_caption_key] = captions
        batch["prompt"] = captions
        return batch

    @torch.no_grad()
    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        mode: Literal["train", "eval"] = "eval",
        *,
        seed: int | list[int] | None = None,
        num_steps: int | None = None,
        guidance: float | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Generate LIBERO actions and expert labels using the native Cosmos sampler.

        Args:
            env_obs: Batched RGB cameras, task descriptions and optional states.
            mode: Both train and eval use the same no-grad policy sampler.
            seed: One seed per sample, or an integer shared by the batch.
            num_steps: Override the configured diffusion integration steps.
            guidance: Override the configured classifier-free guidance scale.

        Returns:
            Environment actions [B,num_action_chunks,7] and OpenPI-compatible
            metadata. model_action contains normalized, padded rot6d actions.
        """
        del kwargs
        from cosmos_framework.data.generator.action.action_processing import (
            pad_action_to_max_dim,
        )

        cfg = self.model_cfg
        batch = self._prepare_rollout_batch(env_obs)
        batch_size = len(batch["action"])
        if seed is None:
            seed = cfg.get("inference_seed")
        if seed is None:
            seed = torch.randint(0, 2**31, (batch_size,)).tolist()
        elif isinstance(seed, int):
            seed = [seed] * batch_size

        predictions = self.omni.generate_samples_from_batch(
            batch,
            seed=seed,
            num_steps=int(
                num_steps
                if num_steps is not None
                else cfg.get("num_inference_steps", 30)
            ),
            shift=float(cfg.get("shift", 5.0)),
            guidance=float(
                guidance if guidance is not None else cfg.get("guidance", 1.0)
            ),
        )["action"]
        normalized = torch.stack(
            [p.squeeze(0) if p.ndim == 3 else p for p in predictions]
        ).to(self.device, dtype=torch.float32)
        model_actions = pad_action_to_max_dim(
            normalized, int(self.omni.config.max_action_dim)
        )
        actions = self._env_actions(normalized.cpu()).to(self.device)
        return actions, {
            "prev_logprobs": None,
            "prev_values": None,
            "forward_inputs": {
                "action": actions.reshape(batch_size, -1).clone(),
                "model_action": model_actions.reshape(batch_size, -1).clone(),
            },
            "model_actions": model_actions,
        }
