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

"""PhyAI inference for the Wan world model."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator, Sequence

import torch
import torch.distributed as dist
from omegaconf import DictConfig

if TYPE_CHECKING:
    from phyai.engine import Engine


@contextmanager
def _isolated_single_rank_engine_init() -> Iterator[None]:
    """Preserve caller PyTorch globals and mask launcher env vars for 1-GPU env workers.

    RLinf ``EnvWorker`` actors are independent data-parallel replicas that do not
    form a tensor-parallel ``torch.distributed`` group, even when group-level
    environment variables such as ``WORLD_SIZE`` are present in the worker process.
    ``EngineCore.__init__`` also sets process-wide default dtype and disables grad,
    so both are restored before ``WorldModelEnv`` constructs its FP32 reward model.
    """
    prev_dtype = torch.get_default_dtype()
    prev_grad = torch.is_grad_enabled()
    saved_env: dict[str, str] = {}
    if not dist.is_initialized():
        for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK"):
            if key in os.environ:
                saved_env[key] = os.environ.pop(key)
    try:
        yield
    finally:
        os.environ.update(saved_env)
        torch.set_default_dtype(prev_dtype)
        torch.set_grad_enabled(prev_grad)


class PhyAIEngine:
    """Run the wan22_wm plugin with on-device uint8 condition windows."""

    def __init__(self, cfg: DictConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        self._engine = self._build_engine()

    def _build_engine(self) -> Engine:
        from phyai.engine import Engine, EngineArgs
        from phyai.engine_config import DeviceConfig, EngineConfig, RuntimeConfig
        from phyai.models.wan22_wm.main_wan22_wm import Wan22WMArgs

        params_dtype = torch.float32 if self.device.type == "cpu" else torch.bfloat16
        use_cuda_graph = (
            bool(self.cfg.get("use_cuda_graph", True)) and self.device.type == "cuda"
        )
        engine_cfg = EngineConfig(
            device=DeviceConfig(
                target=str(self.device),
                params_dtype=params_dtype,
            ),
            runtime=RuntimeConfig(
                use_cuda_graph=use_cuda_graph,
                allow_tf32=bool(self.cfg.get("allow_tf32", False)),
            ),
        )
        plugin_args = Wan22WMArgs(
            checkpoint_dir=self.cfg.get("wan_wm_hf_ckpt_path", None),
            dit_checkpoint=self.cfg.get("model_path", None),
            vae_checkpoint=self.cfg.get("VAE_path", None),
            load_vae=True,
            vae_max_batch_size=int(self.cfg.get("vae_max_batch_size", 8)),
            vae_cudnn_benchmark=bool(self.cfg.get("vae_cudnn_benchmark", True)),
            attn_backend=self.cfg.get("attn_backend", None),
            torch_compile=bool(self.cfg.get("torch_compile", False)),
            use_cuda_graph=use_cuda_graph,
            max_cached_graphs=int(self.cfg.get("max_cached_graphs", 4)),
        )
        with _isolated_single_rank_engine_init():
            return Engine(
                EngineArgs(
                    plugin="wan22_wm",
                    plugin_args=plugin_args,
                    config=engine_cfg,
                )
            )

    @staticmethod
    def _frame_to_uint8(frame: torch.Tensor) -> torch.Tensor:
        """Convert ``[C, 1, H, W]`` in ``[-1, 1]`` or ``[0, 255]`` to ``uint8`` ``[C, H, W]``."""
        img = frame[:, 0]
        if img.dtype == torch.uint8:
            return img.clone()
        img_f = img.detach().to(dtype=torch.float32)
        if float(img_f.max().item()) <= 1.2:
            img_f = ((img_f + 1.0) / 2.0 * 255.0).clamp(0.0, 255.0)
        else:
            img_f = img_f.clamp(0.0, 255.0)
        return img_f.to(dtype=torch.uint8)

    def prepare_frames(self, frames: Sequence[torch.Tensor]) -> torch.Tensor:
        """Pack one trajectory's condition frames as a uint8 CTHW tensor."""
        if len(frames) != self.cfg.condition_frame_length:
            raise ValueError(
                f"Expected {self.cfg.condition_frame_length} initial frames, got {len(frames)}"
            )
        return torch.stack([self._frame_to_uint8(f) for f in frames], dim=1).to(
            self.device, non_blocking=True
        )

    def generate(
        self, windows: list[torch.Tensor], actions: torch.Tensor, seed: int
    ) -> torch.Tensor:
        """Advance condition windows using the plugin's quantized output."""
        from phyai.models.wan22_wm.requests_wan22_wm import Wan22WMRequest

        output = self._engine.step(
            Wan22WMRequest(
                condition_frames=torch.stack(windows),
                action=actions,
                num_frames=self.cfg.num_frames,
                num_inference_steps=self.cfg.num_inference_steps,
                sigma_shift=float(self.cfg.get("sigma_shift", 5.0)),
                seed=seed,
                rand_device="cpu",
                decode_video=True,
                quantize_uint8=True,
                output_device=self.device,
            )
        )
        history = self.cfg.condition_frame_length - 1
        for row, window in enumerate(windows):
            window[:, 1:] = output["video_uint8"][row, :, -history:]
        return output["new_frames"]

    def offload(self) -> None:
        """Move Wan weights to the CPU."""
        self._engine.entry.offload()

    def onload(self) -> None:
        """Restore Wan weights to the inference device."""
        self._engine.entry.onload()
