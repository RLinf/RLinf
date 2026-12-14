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

"""Camera transforms shared by Cosmos3 training and rollout."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

CONCAT_VIEW_DESCRIPTION = (
    "The left half shows the third-person view; the right half "
    "shows the wrist-mounted camera."
)


def prepare_camera_frames(
    images: Any, image_size: int, *, device="cpu"
) -> torch.Tensor:
    """Convert a batch of RGB frames to uint8 BCHW at the policy resolution."""
    if isinstance(images, (list, tuple)):
        images = torch.stack([torch.as_tensor(image) for image in images])
    frames = torch.as_tensor(images).detach().to(device, non_blocking=True)
    if frames.ndim == 5 and frames.shape[1] == 1:
        frames = frames[:, 0]
    if frames.shape[-1] == 3:
        frames = frames.permute(0, 3, 1, 2)
    if frames.is_floating_point() and frames.amax() <= 1:
        frames = frames * 255
    frames = frames.to(torch.uint8)
    if frames.shape[-2:] == (image_size, image_size):
        return frames
    return F.interpolate(
        frames.float(),
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    ).to(torch.uint8)
