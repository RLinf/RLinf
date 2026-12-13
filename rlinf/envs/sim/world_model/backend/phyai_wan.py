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

"""PhyAI-accelerated backend for the action-conditioned Wan2.2 world model."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from rlinf.envs.sim.world_model.registry import register_backend

from . import FrameQueue

__all__ = ["PhyAIWanBackend"]


_LIBERO_TASK_SUITES: dict[str, dict[str, int]] = {
    "libero_goal": {
        "open the middle drawer of the cabinet": 0,
        "open the top drawer and put the bowl inside": 1,
        "push the plate to the front of the stove": 2,
        "put the bowl on the plate": 3,
        "put the bowl on the stove": 4,
        "put the bowl on top of the cabinet": 5,
        "put the cream cheese in the bowl": 6,
        "put the wine bottle on the rack": 7,
        "put the wine bottle on top of the cabinet": 8,
        "turn on the stove": 9,
    },
    "libero_10": {
        "pick up the book and place it in the back compartment of the caddy": 0,
        "put both moka pots on the stove": 1,
        "put both the alphabet soup and the cream cheese box in the basket": 2,
        "put both the alphabet soup and the tomato sauce in the basket": 3,
        "put both the cream cheese box and the butter in the basket": 4,
        "put the black bowl in the bottom drawer of the cabinet and close it": 5,
        "put the white mug on the left plate and put the yellow and white mug on the right plate": 6,
        "put the white mug on the plate and put the chocolate pudding to the right of the plate": 7,
        "put the yellow and white mug in the microwave and close it": 8,
        "turn on the stove and put the moka pot on it": 9,
    },
    "libero_spatial": {
        "pick up the black bowl between the plate and the ramekin and place it on the plate": 0,
        "pick up the black bowl from table center and place it on the plate": 1,
        "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate": 2,
        "pick up the black bowl next to the cookie box and place it on the plate": 3,
        "pick up the black bowl next to the plate and place it on the plate": 4,
        "pick up the black bowl next to the ramekin and place it on the plate": 5,
        "pick up the black bowl on the cookie box and place it on the plate": 6,
        "pick up the black bowl on the ramekin and place it on the plate": 7,
        "pick up the black bowl on the stove and place it on the plate": 8,
        "pick up the black bowl on the wooden cabinet and place it on the plate": 9,
    },
    "libero_object": {
        "pick up the alphabet soup and place it in the basket": 0,
        "pick up the bbq sauce and place it in the basket": 1,
        "pick up the butter and place it in the basket": 2,
        "pick up the chocolate pudding and place it in the basket": 3,
        "pick up the cream cheese and place it in the basket": 4,
        "pick up the ketchup and place it in the basket": 5,
        "pick up the milk and place it in the basket": 6,
        "pick up the orange juice and place it in the basket": 7,
        "pick up the salad dressing and place it in the basket": 8,
        "pick up the tomato sauce and place it in the basket": 9,
    },
}


class _Residual(nn.Module):
    def __init__(
        self,
        input_channels: int,
        num_channels: int,
        use_1x1conv: bool = False,
        strides: int = 1,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            input_channels, num_channels, kernel_size=3, padding=1, stride=strides
        )
        self.conv2 = nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1)
        self.conv3 = (
            nn.Conv2d(input_channels, num_channels, kernel_size=1, stride=strides)
            if use_1x1conv
            else None
        )
        self.bn1 = nn.BatchNorm2d(num_channels)
        self.bn2 = nn.BatchNorm2d(num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        if self.conv3 is not None:
            x = self.conv3(x)
        return F.relu(y + x)


def _resnet_block(
    input_channels: int,
    num_channels: int,
    num_residuals: int,
    first_block: bool = False,
) -> list[nn.Module]:
    return [
        _Residual(
            input_channels if (i == 0 and not first_block) else num_channels,
            num_channels,
            use_1x1conv=(i == 0 and not first_block),
            strides=2 if (i == 0 and not first_block) else 1,
        )
        for i in range(num_residuals)
    ]


class _NativeResnetRewModel(nn.Module):
    """Zero-diffsynth standalone implementation matching ``diffsynth.models.reward_model.ResnetRewModel``."""

    def __init__(self, checkpoint_path: str) -> None:
        super().__init__()
        b1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.net = nn.Sequential(
            b1,
            nn.Sequential(*_resnet_block(64, 64, 2, first_block=True)),
            nn.Sequential(*_resnet_block(64, 128, 2)),
            nn.Sequential(*_resnet_block(128, 256, 2)),
            nn.Sequential(*_resnet_block(256, 512, 2)),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, 1),
            nn.Sigmoid(),
        )
        if checkpoint_path is None:
            raise ValueError("checkpoint_path is required")
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        self.load_state_dict(state)

    @torch.no_grad()
    def predict_rew(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.round(self.net(obs.clamp(-1.0, 1.0).to(dtype=torch.float32)))

    def forward(self, obs: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.predict_rew(obs)


class _NativeTaskEmbedResnetRewModel(nn.Module):
    """Zero-diffsynth standalone implementation matching ``TaskEmbedResnetRewModel``."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        num_tasks: int = 10,
        task_embed_dim: int = 64,
        task_suite_name: str = "libero_goal",
    ) -> None:
        super().__init__()
        b1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.visual_encoder = nn.Sequential(
            b1,
            nn.Sequential(*_resnet_block(64, 64, 2, first_block=True)),
            nn.Sequential(*_resnet_block(64, 128, 2)),
            nn.Sequential(*_resnet_block(128, 256, 2)),
            nn.Sequential(*_resnet_block(256, 512, 2)),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.task_embedding = nn.Embedding(num_tasks, task_embed_dim)
        self.fusion_layer = nn.Sequential(
            nn.Linear(512 + task_embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )
        self.task_suite_name = task_suite_name
        if checkpoint_path is not None:
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            self.load_state_dict(state)

    @torch.no_grad()
    def predict_rew(
        self, obs: torch.Tensor, instruction: str | Sequence[str]
    ) -> torch.Tensor:
        suite = _LIBERO_TASK_SUITES.get(self.task_suite_name)
        if suite is None:
            raise ValueError(f"Unknown task suite name: {self.task_suite_name!r}")
        if isinstance(instruction, str):
            task_ids = [suite[instruction]]
        else:
            task_ids = []
            for inst in instruction:
                if isinstance(inst, bytes):
                    inst = inst.decode("utf-8")
                elif isinstance(inst, np.generic):
                    inst = inst.item()
                    if isinstance(inst, bytes):
                        inst = inst.decode("utf-8")
                task_ids.append(suite[str(inst).strip()])
        tid = torch.tensor(task_ids, dtype=torch.long, device=obs.device)
        vis = self.visual_encoder(obs.clamp(-1.0, 1.0).to(dtype=torch.float32))
        emb = self.task_embedding(tid)
        return torch.round(self.fusion_layer(torch.cat([vis, emb], dim=1)))

    def forward(
        self,
        obs: Optional[torch.Tensor] = None,
        instruction: Optional[str | Sequence[str]] = None,
    ) -> torch.Tensor:
        return self.predict_rew(obs, instruction)


@contextmanager
def _isolated_single_rank_engine_init():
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


@register_backend("phyai_wan")
class PhyAIWanBackend:
    """In-process world-model backend backed by PhyAI's ``wan22_wm`` plugin.

    Matches :class:`~rlinf.envs.sim.world_model.backend.wan.WanBackend` session,
    action-window, seed, and uint8 frame-quantization semantics while keeping
    condition windows on-device and running the 5B DiT under CUDA Graph replay.
    """

    supports_kir = True

    def __init__(self, cfg, device: torch.device):
        """Build the PhyAI ``wan22_wm`` engine for one environment worker.

        Args:
            cfg: ``env.train`` or ``env.eval`` config of a Wan world-model env.
                Reads the same keys as ``WanBackend`` plus the optional PhyAI
                keys ``use_cuda_graph``, ``vae_max_batch_size``,
                ``vae_cudnn_benchmark``, ``attn_backend``, ``torch_compile``,
                ``max_cached_graphs``, and ``allow_tf32``.
            device: Device that runs the world model.

        Raises:
            ValueError: If ``num_frames`` is not
                ``condition_frame_length + chunk``.
        """
        self.cfg = cfg
        self.device = torch.device(device)
        self.num_inference_steps = int(cfg.num_inference_steps)
        self.num_frames = int(cfg.num_frames)
        self.condition_frame_length = int(cfg.condition_frame_length)
        self.chunk = int(cfg.chunk)
        self.image_size = tuple(int(x) for x in cfg.image_size)
        self.retain_action = bool(cfg.get("retain_action", True))
        self.sigma_shift = float(cfg.get("sigma_shift", 5.0))
        if self.num_frames != self.condition_frame_length + self.chunk:
            raise ValueError(
                f"num_frames must be condition_frame_length + chunk; got {self.num_frames} != "
                f"{self.condition_frame_length} + {self.chunk}"
            )
        self._sessions: dict[int, dict[str, Any]] = {}
        self._offloaded = False
        self._engine = self._build_engine()

    @staticmethod
    def load_reward_model(cfg):
        """Load the reward model named by ``cfg.reward_model.type``.

        Uses diffsynth's implementation when it is installed and an equivalent
        built-in implementation otherwise.

        Args:
            cfg: World-model env config with a ``reward_model`` section.

        Returns:
            The reward model that scores generated frames.

        Raises:
            ValueError: If ``cfg.reward_model.type`` is not supported.
        """
        try:
            from diffsynth.models.reward_model import (
                ResnetRewModel,
                TaskEmbedResnetRewModel,
            )
        except ImportError:
            ResnetRewModel = _NativeResnetRewModel
            TaskEmbedResnetRewModel = _NativeTaskEmbedResnetRewModel

        if cfg.reward_model.type == "ResnetRewModel":
            return ResnetRewModel(cfg.reward_model.from_pretrained)
        if cfg.reward_model.type == "TaskEmbedResnetRewModel":
            return TaskEmbedResnetRewModel(
                checkpoint_path=cfg.reward_model.from_pretrained,
                task_suite_name=cfg.task_suite_name,
            )
        raise ValueError(f"Unknown reward model type: {cfg.reward_model.type}")

    def reward_instructions(self, env) -> Optional[list[str]]:
        """Return per-frame task instructions for task-conditioned reward models.

        Args:
            env: The ``WorldModelEnv`` whose generated frames are scored.

        Returns:
            One instruction per generated frame, or ``None`` when the reward
            model does not use the task description.
        """
        if env.cfg.reward_model.type != "TaskEmbedResnetRewModel":
            return None
        instructions = []
        for env_idx in range(env.num_envs):
            instructions.extend([env.task_descriptions[env_idx]] * self.chunk)
        return instructions

    def _build_engine(self) -> Any:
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

    def _session_device(self) -> torch.device:
        return torch.device("cpu") if self._offloaded else self.device

    def open_session(
        self,
        env_ids: Sequence[int],
        init_frames: FrameQueue,
        init_actions: torch.Tensor,
        seeds: Sequence[int],
    ) -> None:
        """Start one trajectory per env slot from its initial condition window.

        Args:
            env_ids: Env slots to start.
            init_frames: Per-slot initial frames, ``condition_frame_length``
                frames of shape ``[C, 1, H, W]`` each.
            init_actions: Initial action history, shape
                ``[len(env_ids), condition_frame_length, action_dim]``.
            seeds: Per-slot noise seeds.

        Raises:
            ValueError: If a slot does not have ``condition_frame_length``
                initial frames.
        """
        sess_dev = self._session_device()
        for row, (env_id, seed) in enumerate(zip(env_ids, seeds)):
            frames_u8 = torch.stack(
                [self._frame_to_uint8(f) for f in init_frames[row]], dim=1
            ).to(device=sess_dev, non_blocking=True)
            if frames_u8.shape[1] != self.condition_frame_length:
                raise ValueError(
                    f"Expected {self.condition_frame_length} init frames, "
                    f"got {frames_u8.shape[1]} for env_id={env_id}."
                )
            self._sessions[int(env_id)] = {
                "seed": int(seed),
                "frames": frames_u8,
                "actions": init_actions[row].detach().clone().to(device=sess_dev),
            }

    def close_session(self, env_ids: Sequence[int]) -> None:
        """End the trajectories of these env slots; unknown slots are ignored.

        Args:
            env_ids: Env slots to close.
        """
        for env_id in env_ids:
            self._sessions.pop(int(env_id), None)

    def _batch_seed(self, env_ids: Sequence[int]) -> int:
        missing = [int(i) for i in env_ids if int(i) not in self._sessions]
        if missing:
            raise RuntimeError(
                f"generate called for env slots without a session: {missing}"
            )
        seeds = {self._sessions[int(i)]["seed"] for i in env_ids}
        if len(seeds) > 1:
            raise NotImplementedError(
                f"Wan22WMPipeline draws one noise tensor per batch, so the batch needs a single "
                f"seed; got {sorted(seeds)}"
            )
        return seeds.pop()

    def _window_frames(self, env_ids: Sequence[int]) -> torch.Tensor:
        """Assemble ``[B, 3, condition_frame_length, H, W]`` uint8 condition frames."""
        return torch.stack(
            [self._sessions[int(i)]["frames"] for i in env_ids], dim=0
        ).to(device=self.device, non_blocking=True)

    def _window_actions(
        self, env_ids: Sequence[int], actions: torch.Tensor
    ) -> torch.Tensor:
        """Prepend each session's action history to its chunk, then roll it forward."""
        history = torch.stack(
            [self._sessions[int(i)]["actions"] for i in env_ids], dim=0
        ).to(device=actions.device, dtype=actions.dtype)

        if self.retain_action:
            actions = torch.cat([history, actions], dim=1)

        tail = actions[:, -(self.condition_frame_length - 1) :, :]
        for row, env_id in enumerate(env_ids):
            session_actions = self._sessions[int(env_id)]["actions"]
            session_actions[1 : self.condition_frame_length] = tail[row].to(
                device=session_actions.device, dtype=session_actions.dtype
            )
        return actions

    def _make_request(self, **kwargs: Any) -> Any:
        from phyai.models.wan22_wm.requests_wan22_wm import Wan22WMRequest

        return Wan22WMRequest(**kwargs)

    def generate(
        self,
        env_ids: Sequence[int],
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Generate the next action chunk of frames for each env slot.

        Each slot's condition window then advances by the generated frames and
        actions, as in ``WanBackend``.

        Args:
            env_ids: Env slots to advance; each needs an open session, and all
                must share one seed.
            actions: Action chunk per slot, shape
                ``[len(env_ids), chunk, action_dim]``.

        Returns:
            The generated frames as ``[len(env_ids), C, chunk, H, W]`` in
            ``[-1, 1]`` on the backend device.

        Raises:
            ValueError: If ``env_ids`` and ``actions`` have different batch
                sizes.
        """
        env_ids = [int(i) for i in env_ids]
        batch_size = len(env_ids)
        if actions.shape[0] != batch_size:
            raise ValueError(
                f"env_ids and actions must describe the same batch rows; got "
                f"{batch_size}, {actions.shape[0]}"
            )
        if self._offloaded:
            self.onload()

        actions_t = (
            torch.from_numpy(actions).to(self.device)
            if isinstance(actions, np.ndarray)
            else actions.to(self.device)
        )
        seed = self._batch_seed(env_ids)
        cond_frames = self._window_frames(env_ids)
        window_actions = self._window_actions(env_ids, actions_t)

        output = self._engine.step(
            self._make_request(
                condition_frames=cond_frames,
                action=window_actions,
                num_frames=self.num_frames,
                num_inference_steps=self.num_inference_steps,
                sigma_shift=self.sigma_shift,
                seed=seed,
                rand_device="cpu",
                decode_video=True,
                quantize_uint8=True,
                output_device=self.device,
            )
        )

        video_u8 = output["video_uint8"]
        tail_u8 = video_u8[:, :, -(self.condition_frame_length - 1) :]
        for row, env_id in enumerate(env_ids):
            session_frames = self._sessions[env_id]["frames"]
            session_frames[:, 1:] = tail_u8[row].to(device=session_frames.device)

        return output["new_frames"]

    def offload(self) -> None:
        """Move the PhyAI weights and all session windows to the CPU."""
        if self._offloaded:
            return
        entry = self._engine.entry
        if entry is not None:
            entry.offload()
        for session in self._sessions.values():
            session["frames"] = session["frames"].to("cpu")
            session["actions"] = session["actions"].to("cpu")
        self._offloaded = True

    def onload(self) -> None:
        """Move the PhyAI weights and all session windows back to the device."""
        if not self._offloaded:
            return
        entry = self._engine.entry
        if entry is not None:
            entry.onload()
        for session in self._sessions.values():
            session["frames"] = session["frames"].to(self.device, non_blocking=True)
            session["actions"] = session["actions"].to(self.device, non_blocking=True)
        self._offloaded = False

    def close(self) -> None:
        """Drop all sessions and release the PhyAI engine."""
        self._sessions.clear()
        self._engine.close()
