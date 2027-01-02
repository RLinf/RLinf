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

"""Pi0 config for PyTorch, aligned with JAX models/pi0_config.py."""

from __future__ import annotations

import dataclasses

import torch

from rlinf.models.embodiment.openpi.modules import gemma, model, pointnet


@dataclasses.dataclass
class Pi0Config:
    dtype: str = "bfloat16"
    attn_implementation: str = "eager"
    # Match native OpenPI Torch rounding and attention kernels when enabled.
    pytorch_numerics: bool = False
    paligemma_variant: gemma.Variant = "gemma_2b"
    action_expert_variant: gemma.Variant = "gemma_300m"
    pointnet_variant: pointnet.Variant = "pcd"

    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = 48

    pi05: bool = False
    discrete_state_input: bool | None = None
    pcd: bool = False
    short_memory: bool = False
    # Mix history every fourth block through index 15; later blocks use only
    # the current frame.
    short_memory_temporal_layers: tuple[int, ...] = (3, 7, 11, 15)
    short_memory_drop_history_layer: int = 15
    batch_invariant_ops: bool = False

    def __post_init__(self):
        if self.attn_implementation not in (
            "eager",
            "flash_attention_2",
            "flash_attention_3",
        ):
            raise ValueError(
                "attn_implementation must be 'eager', 'flash_attention_2', or "
                "'flash_attention_3', "
                f"got {self.attn_implementation!r}"
            )
        if self.attn_implementation != "eager" and (
            not self.pi05 or self.dtype not in ("bfloat16", "float16")
        ):
            raise ValueError(
                f"{self.attn_implementation} requires pi05=True and FP16/BF16 "
                f"embed_dtype, got pi05={self.pi05}, dtype={self.dtype!r}"
            )
        if self.pytorch_numerics and self.attn_implementation != "eager":
            raise ValueError(
                "pytorch_numerics=True requires attn_implementation='eager' to "
                "preserve native OpenPI Torch rounding and masked-query gradients, "
                f"got {self.attn_implementation!r}"
            )
        if self.pi05 and self.max_token_len == 48:
            object.__setattr__(self, "max_token_len", 200)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)
        if self.batch_invariant_ops and self.pytorch_numerics:
            raise ValueError(
                "batch_invariant_ops=True cannot be combined with pytorch_numerics=True."
            )
        if self.batch_invariant_ops and self.attn_implementation != "eager":
            raise ValueError(
                "batch_invariant_ops=True requires attn_implementation='eager', "
                f"got {self.attn_implementation!r}."
            )

    @property
    def model_type(self) -> model.ModelType:
        return model.ModelType.PI05 if self.pi05 else model.ModelType.PI0

    def fake_obs(self, batch_size: int = 1) -> model.Observation:
        image = torch.ones(batch_size, *model.IMAGE_RESOLUTION, 3)
        image_mask = torch.ones(batch_size, dtype=torch.bool)
        if self.short_memory:
            image = image[:, None]
            image_mask = image_mask[:, None]
        return model.Observation(
            images={
                "base_0_rgb": image,
                "left_wrist_0_rgb": image,
                "right_wrist_0_rgb": image,
            },
            image_masks={
                "base_0_rgb": image_mask,
                "left_wrist_0_rgb": image_mask,
                "right_wrist_0_rgb": image_mask,
            },
            state=torch.ones(batch_size, self.action_dim),
            tokenized_prompt=torch.ones(
                batch_size, self.max_token_len, dtype=torch.long
            ),
            tokenized_prompt_mask=torch.ones(
                batch_size, self.max_token_len, dtype=torch.bool
            ),
            pcd_xyz=torch.ones(batch_size, 16, 2025, 3) if self.pcd else None,
            history_time_offsets=(
                torch.zeros(batch_size, 1) if self.short_memory else None
            ),
        )

    def fake_act(self, batch_size: int = 1) -> torch.Tensor:
        return torch.ones(batch_size, self.action_horizon, self.action_dim)
