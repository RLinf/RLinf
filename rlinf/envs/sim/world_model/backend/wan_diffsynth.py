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

"""DiffSynth inference for the Wan world model."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np
import torch
from omegaconf import DictConfig
from PIL import Image

from . import autocast

if TYPE_CHECKING:
    from diffsynth.pipelines.wan_video_new import WanVideoPipeline


class DiffSynthEngine:
    """Run Wan with DiffSynth's PIL condition windows."""

    def __init__(self, cfg: DictConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        self._pipe = self._build_pipeline()

    def _build_pipeline(self) -> WanVideoPipeline:
        from diffsynth.pipelines.wan_video_new import ModelConfig, WanVideoPipeline

        from rlinf.utils.patcher import Patcher

        from .npu_patches import apply_npu_patches

        Patcher.clear()
        apply_npu_patches(Patcher)
        Patcher.apply()
        # diffsynth takes the device as a string, torch.device stringifies to one.
        pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=str(self.device),
            model_configs=[
                ModelConfig(path=self.cfg.model_path, offload_device="cpu"),
                ModelConfig(path=self.cfg.VAE_path, offload_device="cpu"),
            ],
        )
        pipe.dit.to(self.device)
        pipe.vae.to(self.device)
        return pipe

    @staticmethod
    def _to_pil(frame: torch.Tensor) -> Image.Image:
        """``[C, 1, H, W]`` in ``[-1, 1]`` or ``[0, 1]`` to the pipeline's uint8 image."""
        img = np.transpose(frame[:, 0].cpu().numpy(), (1, 2, 0))
        if img.max() <= 1.2:
            img = ((img + 1.0) / 2.0 * 255.0).clip(0, 255)
        return Image.fromarray(img.astype(np.uint8))

    def prepare_frames(self, frames: Sequence[torch.Tensor]) -> list[Image.Image]:
        """Keep the reference and history in DiffSynth's native image format."""
        return [self._to_pil(frame) for frame in frames]

    def generate(
        self, windows: list[list[Image.Image]], actions: torch.Tensor, seed: int
    ) -> torch.Tensor:
        """Generate a chunk and advance each PIL window without requantizing it."""
        with autocast(self.device, torch.bfloat16):
            output = self._pipe(
                seed=seed,
                tiled=False,
                input_image=[frames[0] for frames in windows],
                input_image4=[frames[-4:] for frames in windows],
                action=actions,
                height=256,
                width=256,
                num_frames=self.cfg.num_frames,
                num_inference_steps=self.cfg.num_inference_steps,
                cfg_scale=1.0,
                progress_bar_cmd=lambda x: x,
                batch_size=len(windows),
            )

        videos = []
        for env_idx, window in enumerate(windows):
            # Keep the pipeline's own frames as-is; a [-1, 1] round trip costs a gray level.
            window[1:] = output[env_idx][-(self.cfg.condition_frame_length - 1) :]

            frames = []
            # The pipeline regenerates the conditioned frames; only the new ones leave here.
            for img in output[env_idx][self.cfg.condition_frame_length :]:
                # Keep frame tensors in fp32 to avoid silent fp64 promotion
                # that can significantly increase GPU memory usage.
                arr = np.asarray(img, dtype=np.float32) / 255.0
                arr = arr * 2.0 - 1.0
                frames.append(arr)

            video = np.stack(frames, axis=0)  # [T, H, W, 3]
            video = video.transpose(0, 3, 1, 2)  # [T, 3, H, W]
            video = torch.from_numpy(video)
            videos.append(video.transpose(0, 1))  # [3, T, H, W]

        return torch.stack(videos, dim=0)

    def offload(self) -> None:
        self._pipe.vae = self._pipe.vae.to("cpu")
        self._pipe.dit = self._pipe.dit.to("cpu")

    def onload(self) -> None:
        self._pipe.dit = self._pipe.dit.to(self.device)
        self._pipe.vae = self._pipe.vae.to(self.device)
