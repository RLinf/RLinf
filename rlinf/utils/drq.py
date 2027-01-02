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

import torch
import torch.nn.functional as F


def _sample_crop_spatial_indices(batch_size, height, width, pad, device):
    top = torch.randint(0, 2 * pad + 1, (batch_size,), device=device)
    left = torch.randint(0, 2 * pad + 1, (batch_size,), device=device)
    row = torch.arange(-pad, height - pad, device=device)
    col = torch.arange(-pad, width - pad, device=device)
    y_idx = (top.unsqueeze(1) + row).clamp_(0, height - 1)
    x_idx = (left.unsqueeze(1) + col).clamp_(0, width - 1)
    return (y_idx.unsqueeze(2) * width + x_idx.unsqueeze(1)).reshape(
        batch_size, height * width
    )


def _crop_bchw_unfold(x, pad):
    B, _C, H, W = x.shape
    x_pad = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    Hp, Wp = x_pad.shape[-2], x_pad.shape[-1]
    top = torch.randint(0, Hp - H + 1, (B,), device=x_pad.device)
    left = torch.randint(0, Wp - W + 1, (B,), device=x_pad.device)
    windows = x_pad.unfold(2, H, 1).unfold(3, W, 1)
    b = torch.arange(B, device=x_pad.device)
    return windows[b, :, top, left, :, :].contiguous()


def _crop_bchw_gather(x, pad=4):
    if pad < 0:
        raise ValueError(f"pad must be non-negative, got {pad}")
    if x.ndim != 4:
        raise ValueError(f"expected 4D BCHW tensor, got {tuple(x.shape)}")
    B, C, H, W = x.shape
    if pad == 0:
        return x.clone()
    if H <= 0 or W <= 0:
        raise ValueError(
            f"spatial dimensions must be positive when pad > 0, got {(H, W)}"
        )

    # For narrow element types (e.g. uint8/float16), an int64 spatial index
    # grid costs more memory bandwidth than replicate padding the image itself.
    if x.element_size() < 4:
        return _crop_bchw_unfold(x, pad)

    x_flat = x if x.is_contiguous() else x.contiguous()
    spatial = _sample_crop_spatial_indices(B, H, W, pad, x_flat.device)
    idx = spatial.unsqueeze(1).expand(B, C, H * W)
    return torch.gather(x_flat.view(B, C, H * W), 2, idx).view(B, C, H, W)


def _crop_bhwc_gather(x, pad=4):
    if pad < 0:
        raise ValueError(f"pad must be non-negative, got {pad}")
    if x.ndim != 4:
        raise ValueError(f"expected 4D BHWC tensor, got {tuple(x.shape)}")
    B, H, W, C = x.shape
    if pad == 0:
        return x.clone()
    if H <= 0 or W <= 0:
        raise ValueError(
            f"spatial dimensions must be positive when pad > 0, got {(H, W)}"
        )

    if x.element_size() < 4:
        y_bchw = _crop_bchw_unfold(x.permute(0, 3, 1, 2).contiguous(), pad)
        return y_bchw.permute(0, 2, 3, 1).contiguous()

    x_flat = x if x.is_contiguous() else x.contiguous()
    spatial = _sample_crop_spatial_indices(B, H, W, pad, x_flat.device)
    idx = spatial.unsqueeze(-1).expand(B, H * W, C)
    return torch.gather(x_flat.view(B, H * W, C), 1, idx).view(B, H, W, C)


@torch.no_grad()
def crop_bchw_fast(x, pad=4):
    return _crop_bchw_gather(x, pad=pad)


@torch.no_grad()
def drq_crop_main(x, pad=4):
    # accept BCHW or BHWC
    if pad < 0:
        raise ValueError(f"pad must be non-negative, got {pad}")
    if x.ndim != 4:
        raise ValueError(f"main_images expected 4D, got {tuple(x.shape)}")

    if x.shape[1] == 3:  # BCHW
        return _crop_bchw_gather(x, pad=pad)

    if x.shape[-1] == 3:  # BHWC
        return _crop_bhwc_gather(x, pad=pad)

    raise ValueError(
        f"main_images expected [B,3,H,W] or [B,H,W,3], got {tuple(x.shape)}"
    )


@torch.no_grad()
def drq_crop_extra(x, pad=4):
    if x is None:
        return None
    if pad < 0:
        raise ValueError(f"pad must be non-negative, got {pad}")
    if x.ndim != 5:
        raise ValueError(f"extra_view_images expected 5D, got {tuple(x.shape)}")

    # accept BVCHW or BVHWC
    if x.shape[2] == 3:  # [B,V,3,H,W]
        B, V, C, H, W = x.shape
        y = _crop_bchw_gather(x.reshape(B * V, C, H, W), pad=pad)
        return y.view(B, V, C, H, W)

    if x.shape[-1] == 3:  # [B,V,H,W,3]
        B, V, H, W, C = x.shape
        y = _crop_bhwc_gather(x.reshape(B * V, H, W, C), pad=pad)
        return y.view(B, V, H, W, C)

    raise ValueError(
        f"extra_view_images expected C=3 in dim2 or last dim, got {tuple(x.shape)}"
    )


@torch.no_grad()
def apply_drq(obs, pad=4):
    """
    Apply DRQ (random crop data regularization) to an observation dict.

    DRQ / DRP is commonly used in pixel-based RL algorithms (e.g., DrQ, DrQ-v2)
    to stabilize training and improve generalization by augmenting visual inputs.

    This function modifies the observation dict in-place.

    Expected keys:
      - "main_images": main camera images
      - "extra_view_images": optional multi-view images

    Args:
        obs (dict): Observation dictionary.
        pad (int): Padding size for random crop.

    Returns:
        dict: Observation dictionary with DRQ applied.
    """
    if obs.get("main_images", None) is not None:
        obs["main_images"] = drq_crop_main(obs["main_images"], pad=pad)

    if obs.get("extra_view_images", None) is not None:
        obs["extra_view_images"] = drq_crop_extra(obs["extra_view_images"], pad=pad)

    return obs
