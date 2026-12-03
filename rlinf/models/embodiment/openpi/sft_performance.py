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

"""Gemma SDPA settings for OpenPI supervised fine-tuning."""

from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from typing import Any

import torch
from omegaconf import DictConfig
from torch.nn.attention import SDPBackend, sdpa_kernel

from rlinf.models.embodiment.openpi.modules.utils import (
    sdpa_attention_enabled,
    sdpa_attention_scope,
)
from rlinf.scheduler import AcceleratorType

_MODES = {"auto": None, "enabled": True, "disabled": False}
_KERNELS = {
    "flash": (SDPBackend.FLASH_ATTENTION, torch.backends.cuda.flash_sdp_enabled),
    "efficient": (
        SDPBackend.EFFICIENT_ATTENTION,
        torch.backends.cuda.mem_efficient_sdp_enabled,
    ),
    "math": (SDPBackend.MATH, torch.backends.cuda.math_sdp_enabled),
    "cudnn": (SDPBackend.CUDNN_ATTENTION, torch.backends.cuda.cudnn_sdp_enabled),
}


class OpenPISftSdpa:
    """Select the attention path and allowed SDPA kernels for an SFT worker."""

    def __init__(
        self,
        cfg: DictConfig | None,
        *,
        accelerator: AcceleratorType,
        pytorch_numerics: bool,
    ) -> None:
        cfg = cfg or {}
        self.mode = cfg.get("mode", "auto")
        kernels = cfg.get("kernels", "auto")
        self.cuda = accelerator == AcceleratorType.NV_GPU
        self.pytorch_numerics = pytorch_numerics

        if self.mode not in _MODES:
            raise ValueError(f"Expected sdpa.mode in {list(_MODES)}, got {self.mode!r}")
        if self.mode == "enabled" and pytorch_numerics:
            raise ValueError(
                "sdpa.mode=enabled conflicts with openpi.pytorch_numerics=true (explicit matmul)"
            )
        if kernels == "auto":
            self.kernels = ()
        else:
            if isinstance(kernels, str):
                kernels = [kernels]
            if (
                not isinstance(kernels, Sequence)
                or not kernels
                or any(k not in _KERNELS for k in kernels)
            ):
                raise ValueError(
                    f"Expected sdpa.kernels=auto or a nonempty allowlist from {list(_KERNELS)}, got {kernels!r}"
                )
            if self.mode != "enabled":
                raise ValueError(
                    f"An explicit sdpa.kernels allowlist requires sdpa.mode=enabled, got {self.mode!r}"
                )
            self.kernels = tuple(kernels)

        if self.kernels and not self.cuda:
            raise ValueError(
                f"An explicit sdpa.kernels allowlist requires NVIDIA CUDA, got {accelerator.value}"
            )

    def _state(self) -> dict[str, Any]:
        attention = "sdpa" if sdpa_attention_enabled() else "einsum"
        return {
            "gemma_attention": "matmul" if self.pytorch_numerics else attention,
            "allowed_cuda_kernels": [
                name for name, (_, enabled) in _KERNELS.items() if enabled()
            ]
            if self.cuda
            else None,
        }

    @contextmanager
    def activate(self, log_init: Callable[[str], None] | None = None) -> Iterator[None]:
        """Apply the policy during model initialization or a full training step."""
        with ExitStack() as stack:
            stack.enter_context(sdpa_attention_scope(_MODES[self.mode]))
            if self.kernels:
                stack.enter_context(
                    sdpa_kernel([_KERNELS[name][0] for name in self.kernels])
                )
            if log_init is not None:
                log_init(
                    f"OpenPI SFT SDPA mode={self.mode} kernels={self.kernels or 'auto'} "
                    f"effective={self._state()} actual_sdpa_kernel=unconfirmed"
                )
            yield
