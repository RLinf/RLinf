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

"""SigLIP vision encoder for PyTorch, aligned with JAX models/siglip.py.

Implements the So400m/14 ViT variant with pool_type="none" used by Pi0.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .short_memory import factorized_space_time_attention, fixed_relative_time_encoding
from .utils import _str_to_dtype, linear_cls_for_ops

PatchEmbedFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor | None], torch.Tensor]
LinearFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor | None], torch.Tensor]


def posemb_sincos_2d(
    h: int, w: int, width: int, temperature: float = 10000.0
) -> torch.Tensor:
    """2D sine-cosine positional embedding following MoCo v3 logic."""
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")

    assert width % 4 == 0, "Width must be multiple of 4 for sincos posemb"
    omega = torch.arange(width // 4) / (width // 4 - 1)
    omega = 1.0 / (temperature**omega)

    y = torch.einsum("m,d->md", y.flatten().float(), omega)
    x = torch.einsum("m,d->md", x.flatten().float(), omega)

    pe = torch.cat([torch.sin(x), torch.cos(x), torch.sin(y), torch.cos(y)], dim=1)
    return pe[None, :, :]  # (1, h*w, width)


class Float32Conv2d(nn.Conv2d):
    """Run patch embedding in FP32 through the module's forward boundary."""

    def __init__(
        self,
        *args,
        patch_embed_fn: PatchEmbedFn | None = None,
        batch_invariant_ops: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if batch_invariant_ops and patch_embed_fn is None:
            from .batch_invariant import batch_invariant_patch_embedding

            patch_embed_fn = batch_invariant_patch_embedding
        self.patch_embed_fn = patch_embed_fn

    @property
    def patch_embed_fn(self) -> PatchEmbedFn | None:
        return self._patch_embed_fn

    @patch_embed_fn.setter
    def patch_embed_fn(self, fn: PatchEmbedFn | None) -> None:
        if fn is not None and (
            self.stride != self.kernel_size
            or self.padding != (0, 0)
            or self.dilation != (1, 1)
            or self.groups != 1
        ):
            raise ValueError(
                "patch_embed_fn requires non-overlapping unpadded Conv2d "
                "(stride == kernel_size, padding == (0, 0), dilation == (1, 1), groups == 1)."
            )
        self._patch_embed_fn = fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        image = x.float()
        weight = self.weight.float()
        bias = None if self.bias is None else self.bias.float()
        if self._patch_embed_fn is not None:
            return self._patch_embed_fn(image, weight, bias)
        return self._conv_forward(image, weight, bias)


class MlpBlock(nn.Module):
    """Transformer MLP / feed-forward block."""

    def __init__(
        self,
        dim: int,
        mlp_dim: int | None = None,
        dropout: float = 0.0,
        batch_invariant_ops: bool = False,
    ):
        super().__init__()
        mlp_dim = mlp_dim or 4 * dim
        linear_cls = linear_cls_for_ops(batch_invariant_ops)
        self.fc1 = linear_cls(dim, mlp_dim)
        self.fc2 = linear_cls(mlp_dim, dim)
        self.dropout = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x, approximate="tanh")
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class Encoder1DBlock(nn.Module):
    """Single transformer encoder block (MHSA + MLP)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_dim: int | None = None,
        dropout: float = 0.0,
        pytorch_numerics: bool = False,
        batch_invariant_ops: bool = False,
        linear_fn: LinearFn | None = None,
        batch_invariant_attention: bool | None = None,
    ):
        super().__init__()
        self.pytorch_numerics = pytorch_numerics
        if batch_invariant_ops and linear_fn is None:
            from .batch_invariant import batch_invariant_linear

            linear_fn = batch_invariant_linear
        self.linear_fn = linear_fn
        self.batch_invariant_attention = (
            batch_invariant_ops
            if batch_invariant_attention is None
            else batch_invariant_attention
        )
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.mlp = MlpBlock(
            dim, mlp_dim, dropout, batch_invariant_ops=batch_invariant_ops
        )
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        *,
        frame_mask: torch.Tensor | None = None,
        time_offsets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shape = x.shape
        if time_offsets is not None:
            x = (
                x
                + fixed_relative_time_encoding(time_offsets, shape[-1]).to(x.dtype)[
                    :, :, None, :
                ]
            )
        x = x.reshape(-1, shape[-2], shape[-1])
        # Cast only the LayerNorm input. Keep residual dtype (OpenPI mixed precision).
        norm_dtype = self.norm1.weight.dtype
        y = self.norm1(x.to(norm_dtype))
        if time_offsets is not None:
            y = factorized_space_time_attention(
                self.attn, y.reshape(shape), frame_mask
            ).reshape_as(x)
        elif self.linear_fn is not None or self.batch_invariant_attention:
            batch, length, width = y.shape
            heads = self.attn.num_heads
            proj_fn = self.linear_fn if self.linear_fn is not None else F.linear
            qkv = proj_fn(y, self.attn.in_proj_weight, self.attn.in_proj_bias).reshape(
                batch, length, 3, heads, width // heads
            )
            q, k, v = (part.transpose(1, 2) for part in qkv.unbind(dim=2))
            dropout_p = self.attn.dropout if self.training else 0.0
            if self.batch_invariant_attention:
                with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    y = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
            else:
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
            y = y.transpose(1, 2).reshape(batch, length, width)
            out_proj = self.attn.out_proj
            if self.linear_fn is not None and type(out_proj) in (
                nn.Linear,
                nn.modules.linear.NonDynamicallyQuantizableLinear,
            ):
                y = self.linear_fn(y, out_proj.weight, out_proj.bias)
            else:
                # Preserve wrappers such as PEFT LoRA adapters on out_proj.
                y = out_proj(y)
        elif self.pytorch_numerics:
            batch, length, width = y.shape
            heads = self.attn.num_heads
            qkv = [
                F.linear(y, weight, bias)
                .view(batch, length, heads, width // heads)
                .transpose(1, 2)
                for weight, bias in zip(
                    self.attn.in_proj_weight.chunk(3), self.attn.in_proj_bias.chunk(3)
                )
            ]
            y = (
                F.scaled_dot_product_attention(*qkv)
                .transpose(1, 2)
                .reshape(batch, length, width)
            )
            y = self.attn.out_proj(y)
        else:
            y, _ = self.attn(y, y, y, need_weights=False)
        y = self.dropout1(y)
        x = x + y

        y = self.norm2(x.to(norm_dtype))
        y = self.mlp(y)
        y = self.dropout2(y)
        x = x + y
        return x.reshape(shape)


class Encoder(nn.Module):
    """Transformer encoder stack."""

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        mlp_dim: int | None = None,
        dropout: float = 0.0,
        pytorch_numerics: bool = False,
        use_gradient_checkpointing: bool = False,
        temporal_layers: Sequence[int] = (),
        drop_history_layer: int | None = None,
        batch_invariant_ops: bool = False,
    ):
        super().__init__()
        self.temporal_layers = tuple(temporal_layers)
        self.drop_history_layer = drop_history_layer
        if tuple(sorted(set(self.temporal_layers))) != self.temporal_layers:
            raise ValueError("Temporal layers must be unique and sorted.")
        if drop_history_layer is not None and not 0 <= drop_history_layer < depth:
            raise ValueError(
                f"History-drop layer {drop_history_layer} must be within "
                f"the {depth} SigLIP layers."
            )
        if any(
            drop_history_layer is None or not 0 <= index <= drop_history_layer
            for index in self.temporal_layers
        ):
            raise ValueError(
                "Temporal layers must precede or equal the history-drop layer."
            )
        self.layers = nn.ModuleList(
            [
                Encoder1DBlock(
                    dim,
                    num_heads,
                    mlp_dim,
                    dropout,
                    pytorch_numerics=pytorch_numerics,
                    batch_invariant_ops=batch_invariant_ops,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.gradient_checkpointing = use_gradient_checkpointing
        # Whether the activation checkpoint uses reentrant autograd. Configurable
        # via Pi0.gradient_checkpointing_enable(gradient_checkpointing_kwargs=...).
        self.gradient_checkpointing_use_reentrant = False

    def forward(
        self,
        x: torch.Tensor,
        *,
        frame_mask: torch.Tensor | None = None,
        time_offsets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if frame_mask is not None:
            x = x * frame_mask[:, :, None, None]
        for index, layer in enumerate(self.layers):
            layer_forward = (
                partial(layer, frame_mask=frame_mask, time_offsets=time_offsets)
                if index in self.temporal_layers
                else layer
            )
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    layer_forward,
                    x,
                    use_reentrant=self.gradient_checkpointing_use_reentrant,
                )
            else:
                x = layer_forward(x)
            if frame_mask is not None:
                x = x * frame_mask[:, :, None, None]
                if index == self.drop_history_layer:
                    x = x[:, -1]
                    frame_mask = None
                    time_offsets = None
        x = self.norm(x.to(self.norm.weight.dtype))
        return x


class SigLIPViT(nn.Module):
    """SigLIP Vision Transformer for Pi0. Uses So400m/14 by default with pool_type="none".

    Mimics JAX behavior: stem + pos_embed run in float32, then cast to dtype_mm for encoder.
    """

    def __init__(
        self,
        variant: str = "So400m/14",
        pool_type: str = "none",
        num_classes: int = 0,
        use_gradient_checkpointing: bool = False,
        dtype_mm: str = "float32",
        pytorch_numerics: bool = False,
        temporal_layers: Sequence[int] = (),
        drop_history_layer: int | None = None,
        batch_invariant_ops: bool = False,
    ):
        super().__init__()

        # Decode variant
        params = _decode_variant(variant)
        self.width = params["width"]
        self.depth = params["depth"]
        self.num_heads = params["num_heads"]
        self.mlp_dim = params["mlp_dim"]
        self.patch_size = params.get("patch_size", (16, 16))
        self.pool_type = pool_type
        self.dtype_mm = (
            _str_to_dtype(dtype_mm) if isinstance(dtype_mm, str) else dtype_mm
        )

        self.stem = Float32Conv2d(
            3,
            self.width,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            padding=0,
            bias=True,
            batch_invariant_ops=batch_invariant_ops,
        )

        # Positional embedding — stored as learnable parameter (matching JAX)
        # For 224x224 input with patch_size=16: 14x14 patches = 256 tokens
        # For 224x224 input with patch_size=14: 16x16 patches = 256 tokens
        num_patches = (224 // self.patch_size[0]) * (224 // self.patch_size[1])
        self.pos_embedding = nn.Parameter(torch.zeros(1, num_patches, self.width))

        # Encoder
        self.encoder = Encoder(
            dim=self.width,
            depth=self.depth,
            num_heads=self.num_heads,
            mlp_dim=self.mlp_dim,
            dropout=0.0,
            pytorch_numerics=pytorch_numerics,
            use_gradient_checkpointing=use_gradient_checkpointing,
            temporal_layers=temporal_layers,
            drop_history_layer=drop_history_layer,
            batch_invariant_ops=batch_invariant_ops,
        )

        # Output head: projects width -> num_classes (used when num_classes matches PaliGemma width)
        if num_classes > 0:
            linear_cls = linear_cls_for_ops(batch_invariant_ops)
            self.head = linear_cls(self.width, num_classes)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
        else:
            self.head = None

        # CLS token for pool_type="tok"
        if pool_type == "tok":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, self.width))

        # MAP head for pool_type="map"
        if pool_type == "map":
            self.map_head = MAPHead(
                self.width,
                self.num_heads,
                self.mlp_dim,
                batch_invariant_ops=batch_invariant_ops,
            )

        # Determine expected input size for pos emb
        # Default input is 224x224, so features = 14x14 with patch_size=16
        self._init_weights()

    def _init_weights(self):
        # Initialize patch embedding
        nn.init.xavier_uniform_(self.stem.weight)
        if not hasattr(self, "_pos_emb_cache"):
            self._pos_emb_cache = {}

    def _get_pos_emb(
        self, h: int, w: int, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        """Get or compute positional embeddings for given feature map size."""
        key = (h, w)
        if key not in self._pos_emb_cache:
            pe = posemb_sincos_2d(h, w, self.width)
            self._pos_emb_cache[key] = pe
        return self._pos_emb_cache[key].to(dtype=dtype, device=device)

    def forward(
        self,
        image: torch.Tensor,
        *,
        frame_mask: torch.Tensor | None = None,
        time_offsets: torch.Tensor | None = None,
        current_only: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            image: [B, H, W, 3] or [B, K, H, W, 3] in [-1, 1] float32.
            frame_mask: Valid frames [B, K] for video inputs.
            time_offsets: Relative frame times [B, K] in seconds.
            current_only: Whether every sample has at most one valid frame;
                inferred from the mask when omitted.

        Returns:
            tokens: (B, num_patches, width) - all patch tokens when pool_type="none"
            _: placeholder for compatibility (None)
        """
        if (frame_mask is None) != (time_offsets is None):
            raise ValueError("frame_mask and time_offsets must be provided together.")
        if image.ndim == 5:
            if image.shape[1] == 1:
                current_only = True
            elif current_only is None:
                current_only = bool(torch.all(frame_mask.sum(dim=1) <= 1))
            if current_only:
                image = image[:, -1]
                frame_mask = None
                time_offsets = None
            elif self.pool_type != "none":
                raise ValueError("Short memory requires SigLIP pool_type='none'.")

        # --- Stem + pos_embed in float32 (matching JAX) ---
        # image is (B, H, W, C) -> (B, C, H, W)
        history_shape = image.shape[:2] if image.ndim == 5 else None
        x = image.reshape(-1, *image.shape[-3:]).permute(0, 3, 1, 2)
        x = self.stem(x)
        B, C, h, w = x.shape
        x = x.reshape(B, C, h * w).permute(0, 2, 1)  # (B, h*w, width)

        # Add position embedding in float32
        x = x + self.pos_embedding.float()

        if self.pool_type == "tok":
            cls_tokens = self.cls_token.float().expand(B, -1, -1)
            x = torch.cat([cls_tokens, x], dim=1)

        # --- Cast to model dtype for encoder (matching JAX x.astype(self.dtype_mm)) ---
        x = x.to(self.dtype_mm)
        if history_shape is not None:
            x = x.reshape(*history_shape, *x.shape[1:])

        # Encoder
        x = self.encoder(
            x,
            frame_mask=frame_mask,
            time_offsets=time_offsets,
        )

        if self.pool_type == "map":
            x = self.map_head(x)
        elif self.pool_type == "gap":
            x = x.mean(dim=1)
        elif self.pool_type == "tok":
            x = x[:, 0]
        # pool_type == "none": keep all tokens

        # Apply output head projection (no tanh — JAX num_classes head doesn't apply activation)
        if self.head is not None:
            x = self.head(x)

        return x, None


class MAPHead(nn.Module):
    """Multihead Attention Pooling head."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_dim: int | None = None,
        batch_invariant_ops: bool = False,
    ):
        super().__init__()
        self.probe = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.xavier_uniform_(self.probe)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MlpBlock(dim, mlp_dim, batch_invariant_ops=batch_invariant_ops)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        probe = self.probe.expand(B, -1, -1)
        x, _ = self.attn(probe, x, x)
        y = self.norm(x)
        x = x + self.mlp(y)
        return x[:, 0]


def _decode_variant(variant: str) -> dict:
    """Converts a string like "B" or "B/32" into a params dict."""
    v, patch = variant, {}
    if "/" in variant:
        v, patch = variant.split("/")
        patch = {"patch_size": (int(patch), int(patch))}

    return {
        # pylint:disable=line-too-long
        # Reference: Table 2 of https://arxiv.org/abs/2106.04560.
        "width": {
            "mu": 32,
            "Ti": 192,
            "S": 384,
            "M": 512,
            "B": 768,
            "L": 1024,
            "So400m": 1152,
            "H": 1280,
            "g": 1408,
            "g-opt": 1536,
            "G": 1664,
            "G-opt": 1536,
            "e": 1792,
        }[v],
        "depth": {
            "mu": 1,
            "Ti": 12,
            "S": 12,
            "M": 12,
            "B": 12,
            "L": 24,
            "So400m": 27,
            "H": 32,
            "g": 40,
            "g-opt": 40,
            "G": 48,
            "G-opt": 48,
            "e": 56,
        }[v],
        "mlp_dim": {
            "mu": 128,
            "Ti": 768,
            "S": 1536,
            "M": 2048,
            "B": 3072,
            "L": 4096,
            "So400m": 4304,
            "H": 5120,
            "g": 6144,
            "g-opt": 6144,
            "G": 8192,
            "G-opt": 8192,
            "e": 15360,
        }[v],
        "num_heads": {
            "mu": 2,
            "Ti": 3,
            "S": 6,
            "M": 8,
            "B": 12,
            "L": 16,
            "So400m": 16,
            "H": 16,
            "g": 16,
            "g-opt": 16,
            "G": 16,
            "G-opt": 16,
            "e": 16,
        }[v],
        # pylint:enable=line-too-long
        **patch,
    }
