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

"""Flow-SDE transitions and Gaussian scores for Cosmos3 PPO."""

from __future__ import annotations

import math

import torch


def get_timesteps(num_steps: int, device: torch.device) -> torch.Tensor:
    """Return the Cosmos denoising grid from noise to data."""
    return torch.linspace(1.0, 0.0, num_steps + 1, device=device)


def sample_mean_var(
    x_t: torch.Tensor,
    v_t: torch.Tensor,
    idx: torch.Tensor,
    *,
    noise_level: float,
    timesteps: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the Flow-SDE mean and standard deviation for each replay step."""
    t = timesteps[idx].reshape(-1, 1, 1)
    next_t = timesteps[idx + 1].reshape(-1, 1, 1)
    delta = t - next_t
    noise_prediction = x_t + (1 - t) * v_t
    safe_t = torch.where(t == 1, next_t, t)
    sigma_squared = noise_level**2 * (t / (1 - safe_t))
    mean = x_t + (next_t - t) * v_t
    mean = mean - (sigma_squared * delta / (2 * t)) * noise_prediction
    std = torch.sqrt(sigma_squared * delta).expand_as(x_t)
    return mean, std


def gaussian_logprob(
    sample: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    *,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Score the active coordinates of the sampled LIBERO action."""
    safe_sigma = torch.where(mask, sigma, torch.ones_like(sigma))
    residual = torch.where(mask, sample - mu, torch.zeros_like(sample))
    score = (
        -torch.log(safe_sigma)
        - 0.5 * math.log(2 * math.pi)
        - 0.5 * (residual / safe_sigma) ** 2
    )
    return torch.where(mask, score, torch.zeros_like(score))
