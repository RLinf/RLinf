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

"""FP32 PyTorch networks matching jaxrl2 PixelSACLearner's small encoder.

Tensor ordering, LayerNorm epsilon and initialization scales follow the JAX
reference. Adapted from Luoxi's RLinf-Striding implementation (de13bc4e).
The caller owns augmentation and reuses each augmented batch across
Critic and Actor updates. No JAX dependency is needed at runtime.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def _linear(
    in_features: int, out_features: int, gain: float = math.sqrt(2)
) -> nn.Linear:
    layer = nn.Linear(in_features, out_features)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class DSRLReferenceImageEncoder(nn.Module):
    """NHWC-flattened VALID CNN with the reference's 50-dimensional bottleneck."""

    def __init__(self, latent_dim: int = 50) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        for i, stride in enumerate((2, 1, 1, 1)):
            conv = nn.Conv2d(3 if i == 0 else 32, 32, 3, stride=stride)
            # Flax initializes HWIO kernels as a (H*W*I, O) matrix.
            kernel = torch.empty(3 * 3 * conv.in_channels, 32)
            nn.init.orthogonal_(kernel, gain=math.sqrt(2))
            with torch.no_grad():
                conv.weight.copy_(
                    kernel.reshape(3, 3, conv.in_channels, 32).permute(3, 2, 0, 1)
                )
            nn.init.zeros_(conv.bias)
            self.convs.append(conv)
        self.projection = nn.Linear(25 * 25 * 32, latent_dim)
        nn.init.xavier_normal_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        self.norm = nn.LayerNorm(latent_dim, eps=1e-6)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """Encode a batch of 64-pixel RGB images.

        Args:
            pixels: NCHW uint8 pixels or normalized floating-point pixels.

        Returns:
            FP32 features shaped [batch, latent_dim].
        """
        x = pixels.float() / 255.0 if pixels.dtype == torch.uint8 else pixels.float()
        for conv in self.convs:
            x = F.relu(conv(x))
        x = x.permute(0, 2, 3, 1).reshape(x.shape[0], -1)
        return torch.tanh(self.norm(self.projection(x)))


class DSRLReferenceGaussianPolicy(nn.Module):
    """32-dimensional tanh Normal; repeat one sample across the decoder horizon."""

    def __init__(
        self,
        input_dim: int = 58,
        output_dim: int = 32,
        hidden_dims: tuple[int, ...] = (128, 128, 128),
        action_horizon: int = 10,
    ) -> None:
        super().__init__()
        self.action_horizon = action_horizon
        self.layers = nn.ModuleList()
        for width in hidden_dims:
            self.layers.append(_linear(input_dim, width))
            input_dim = width
        self.mean_layer = _linear(input_dim, output_dim, 0.01)
        self.log_std_layer = _linear(input_dim, output_dim, 0.01)

    def distribution_parameters(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the diagonal Normal parameters without sampling.

        Args:
            features: FP32 features shaped [batch, input_dim].

        Returns:
            Means and bounded log standard deviations, each [batch, output_dim].
        """
        for layer in self.layers:
            features = F.relu(layer(features))
        return self.mean_layer(features), self.log_std_layer(features).clamp(-20, 2)

    def forward(
        self, features: torch.Tensor, *, return_dist_params: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Sample inside the FSDP forward boundary, including optional SAC statistics."""
        actions, log_probs = self.sample(features)
        dist_params = None
        if return_dist_params:
            mean, log_std = self.distribution_parameters(features)
            dist_params = (mean, log_std.exp())
        return actions, log_probs, dist_params

    def sample(
        self,
        features: torch.Tensor,
        deterministic: bool = False,
        epsilon: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw tanh-Normal noise repeated across the action horizon.

        Args:
            features: FP32 policy inputs shaped [batch, input_dim].
            deterministic: Use the mean and return zero log probabilities.
            epsilon: Optional standard Normal samples shaped [batch, output_dim].
                When absent in stochastic mode, consume torch RNG once.

        Returns:
            Noise shaped [batch, action_horizon, output_dim] and summed,
            tanh-corrected log probabilities shaped [batch].
        """
        mean, log_std = self.distribution_parameters(features)
        if deterministic:
            z = mean
            log_prob = torch.zeros_like(mean[:, 0])
        else:
            epsilon = torch.randn_like(mean) if epsilon is None else epsilon
            z = mean + log_std.exp() * epsilon
            normal_log_prob = (
                -0.5 * (epsilon.square() + math.log(2 * math.pi)) - log_std
            )
            # Stable even when tanh(z) rounds to exactly +/-1.
            log_jacobian = 2 * (math.log(2) - z - F.softplus(-2 * z))
            log_prob = (normal_log_prob - log_jacobian).sum(-1)
        output = torch.tanh(z)
        return output.unsqueeze(1).expand(-1, self.action_horizon, -1), log_prob


class DSRLReferenceQEnsemble(nn.Module):
    """Independent LayerNorm MLPs over [noise, image features, raw state]."""

    def __init__(
        self,
        state_dim: int = 8,
        image_dim: int = 50,
        action_dim: int = 32,
        hidden_dims: tuple[int, ...] = (128, 128, 128),
        num_q_heads: int = 10,
    ) -> None:
        super().__init__()
        self.q_heads = nn.ModuleList()
        for _ in range(num_q_heads):
            layers = []
            width = state_dim + image_dim + action_dim
            for hidden in hidden_dims:
                layers.extend(
                    [_linear(width, hidden), nn.LayerNorm(hidden, eps=1e-6), nn.ReLU()]
                )
                width = hidden
            layers.append(_linear(width, 1))
            self.q_heads.append(nn.Sequential(*layers))

    def forward(
        self, states: torch.Tensor, images: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate every critic on the same state, image features and noise.

        Args:
            states: Raw FP32 states shaped [batch, state_dim].
            images: FP32 image features shaped [batch, image_dim].
            actions: FP32 latent noise shaped [batch, action_dim].

        Returns:
            Q values shaped [batch, num_q_heads].
        """
        x = torch.cat([actions, images, states], -1)
        return torch.cat([head(x) for head in self.q_heads], -1)


def prepare_pixels(images: torch.Tensor | list[torch.Tensor]) -> torch.Tensor:
    """Resize oriented LIBERO uint8 images using the reference's PIL bicubic."""
    images = images[0] if isinstance(images, list) else images
    if images.ndim != 4:
        raise ValueError(
            f"Expected a 4D batched RGB camera; got shape {tuple(images.shape)}"
        )
    if images.shape[-1] == 3:
        images = images.permute(0, 3, 1, 2)
    if images.dtype != torch.uint8:
        raise ValueError(
            f"Expected raw uint8 reference DSRL images; got dtype {images.dtype}"
        )
    if images.shape[-2:] == (64, 64):
        return images.contiguous()
    resized = [
        np.asarray(Image.fromarray(x).resize((64, 64), Image.Resampling.BICUBIC)).copy()
        for x in images.permute(0, 2, 3, 1).cpu().numpy()
    ]
    return torch.from_numpy(np.stack(resized)).permute(0, 3, 1, 2).to(images.device)


def _hsv(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r, g, b = rgb.unbind(-3)
    v = rgb.amax(-3)
    span = v - rgb.amin(-3)
    s = torch.where(v > 0, span / v.clamp_min(1e-30), 0)
    norm = torch.where(span != 0, 1 / (6 * span.clamp_min(1e-30)), 1e9)
    h = torch.where(
        r == v,
        norm * (g - b),
        torch.where(g == v, norm * (b - r) + 2 / 6, norm * (r - g) + 4 / 6),
    )
    h = h * (span > 0)
    return h + (h < 0), s, v


def _rgb(h: torch.Tensor, s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    c = s * v
    m = v - c
    dh = (h % 1) * 6
    x = c * (1 - ((dh % 2) - 1).abs())
    k = dh.floor().long()
    r = torch.where((k == 0) | (k == 5), c, torch.where((k == 1) | (k == 4), x, 0)) + m
    g = torch.where((k == 1) | (k == 2), c, torch.where((k == 0) | (k == 3), x, 0)) + m
    b = torch.where((k == 3) | (k == 4), c, torch.where((k == 2) | (k == 5), x, 0)) + m
    return torch.stack([r, g, b], dim=-3)


def augment_pixels(
    pixels: torch.Tensor,
    *,
    color_jitter: bool = True,
    offsets: torch.Tensor | list[list[int]] | None = None,
) -> torch.Tensor:
    """Apply an edge-padded crop and independently ordered jitter per image."""
    n, channels, h, w = pixels.shape
    device = pixels.device
    if offsets is None:
        offsets = torch.randint(0, 9, (n, 2), device=device)
    else:
        offsets = torch.as_tensor(offsets, device=device)
    rows = (torch.arange(h, device=device) + offsets[:, :1] - 4).clamp(0, h - 1)
    cols = (torch.arange(w, device=device) + offsets[:, 1:] - 4).clamp(0, w - 1)
    indices = (rows[:, :, None] * w + cols[:, None, :]).reshape(n, 1, h * w)
    cropped = (
        pixels.flatten(2).gather(2, indices.expand(-1, channels, -1)).view_as(pixels)
    )
    if not color_jitter:
        return cropped

    brightness, contrast, saturation, hue = torch.rand(n, 4, device=device).unbind(1)
    brightness = brightness * 0.4 - 0.2
    contrast = contrast * 0.2 + 0.9
    saturation = saturation * 0.2 + 0.9
    hue = hue * 0.06 - 0.03
    # Relative ranks in disjoint blocks of a uniform permutation are independent.
    orders = torch.randperm(4 * n, device=device).reshape(n, 4).argsort(dim=1)
    apply_color = (torch.rand(n, device=device) <= 0.8).view(n, 1, 1, 1)
    rgb = cropped.float() / 255
    for operation in orders.unbind(1):
        op = operation.view(n, 1, 1)
        hh, ss, vv = _hsv(rgb)
        ss = torch.where(op == 2, (ss * saturation[:, None, None]).clamp(0, 1), ss)
        hh = torch.where(op == 3, (hh + hue[:, None, None]) % 1, hh)
        mean = rgb.mean((-2, -1), keepdim=True)
        intensity = torch.where(
            op[:, None] == 0,
            rgb + brightness[:, None, None, None],
            contrast[:, None, None, None] * (rgb - mean) + mean,
        )
        rgb = torch.where(op[:, None] < 2, intensity, _rgb(hh, ss, vv)).clamp(0, 1)
    return torch.where(apply_color, (rgb * 255).to(torch.uint8), cropped)


def query_reward(terminations: torch.Tensor) -> torch.Tensor:
    """Return 0 for terminated queries and -1 otherwise, with shape [B, 1]."""
    success = terminations.bool().any(dim=-1, keepdim=True)
    return success.float() - 1
