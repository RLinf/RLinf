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

"""Reconstruct GR00T N1.5 PPO inputs from the images sent to SGLang.

The rollout adapter checks the reconstructed frames against the server's
pixel fingerprints. The actor restores the normalized pixels at replay time.
"""

import functools

import numpy as np
import torch

# Same weights as SGLang's GR00T N1.5 `pixel_fingerprint`.
_FINGERPRINT_PERIOD = 4093


def eagle_frames(
    images: torch.Tensor, *, crop_scale: float = 0.95, size: int = 224
) -> torch.Tensor:
    """Run GR00T N1.5's eval video transforms on the CPU.

    The same ops as gr00t's ``VideoToTensor``, ``VideoCrop`` (eval),
    ``VideoResize`` and ``VideoToNumpy`` in ``LiberoFrankaDataConfig``, the
    host path the HF rollout runs, on contiguous NCHW frames (gr00t resizes a
    channels-last view; the per-pixel arithmetic is the same and NCHW is about
    twice as fast on one thread). The final cast truncates, so the result
    depends on how this host's torch CPU build rounds the antialiased resize.

    Args:
        images: uint8 camera frames ``[N, H, W, 3]``.
        crop_scale: Center-crop scale of ``VideoCrop``.
        size: Square output size of ``VideoResize``.

    Returns:
        uint8 frames ``[N, 3, size, size]``, the Eagle processor's input.
    """
    import torchvision.transforms.v2.functional as TVF

    if images.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 camera frames, got {images.dtype}")
    height, width = images.shape[1:3]
    frames = images.cpu().permute(0, 3, 1, 2).contiguous().to(torch.float32) / 255.0
    frames = TVF.center_crop(
        frames, [int(height * crop_scale), int(width * crop_scale)]
    )
    frames = TVF.resize(
        frames,
        [size, size],
        interpolation=TVF.InterpolationMode.BILINEAR,
        antialias=True,
    )
    return (frames * 255).to(torch.uint8)


def eagle_pixel_table(dtype: torch.dtype) -> torch.Tensor:
    """Eagle pixel value of each uint8 level: ``(x - 127.5) / 127.5`` in fp32, cast to ``dtype``.

    Computed on the CPU, as the Eagle processor does; a CUDA division by a
    Python scalar multiplies by the reciprocal and differs by one ulp.
    """
    levels = torch.arange(256, dtype=torch.uint8).to(torch.float32)
    return ((levels - 127.5) / 127.5).to(dtype)


def eagle_pixel_values_from_frames(
    frames: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Map uint8 Eagle frames to pixel values on their device, bitwise as on the CPU."""
    table = eagle_pixel_table(dtype).to(frames.device)
    return table[frames.to(torch.int32)]


def rebuild_eagle_frames(
    main_images: np.ndarray, wrist_images: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rebuild the Eagle frames of one request and fingerprint their pixel values.

    Args:
        main_images: uint8 ``[N, H, W, 3]`` main camera frames as sent.
        wrist_images: uint8 ``[N, H, W, 3]`` wrist camera frames as sent.

    Returns:
        uint8 frames ``[N, 2, 3, 224, 224]`` and the int64 ``[N, 2]``
        fingerprint SGLang's GR00T N1.5 ``pixel_fingerprint`` gives for their
        fp32 pixel values.
    """
    images = torch.stack(
        [torch.from_numpy(main_images), torch.from_numpy(wrist_images)], dim=1
    )
    batch, cameras = images.shape[:2]
    frames = eagle_frames(images.flatten(0, 1))
    frames = frames.reshape(batch, cameras, *frames.shape[1:])
    return frames, pixel_fingerprint(frames)


def pixel_fingerprint(frames: torch.Tensor) -> torch.Tensor:
    """Per sample ``[sum(bits), sum(bits * w)]`` of the frames' fp32 pixel values.

    ``bits`` is the int32 view of each pixel value and ``w_i = i % 4093 + 1``
    over the sample's flattened values; per-level counts give both sums
    exactly without materializing the pixels.
    """
    bits = eagle_pixel_table(torch.float32).view(torch.int32).to(torch.int64)
    flat = frames.reshape(frames.shape[0], -1)
    weights = _fingerprint_weights(flat.shape[1])
    out = torch.empty(flat.shape[0], 2, dtype=torch.int64)
    for row, levels in enumerate(flat):
        counts = torch.bincount(levels, minlength=256)
        # Per-level weight sums stay below 2**53, so float64 adds them exactly.
        weighted = torch.bincount(levels, weights=weights, minlength=256)
        out[row, 0] = (counts * bits).sum()
        out[row, 1] = (weighted.to(torch.int64) * bits).sum()
    return out


@functools.cache
def _fingerprint_weights(count: int) -> torch.Tensor:
    return (torch.arange(count) % _FINGERPRINT_PERIOD + 1).double()
