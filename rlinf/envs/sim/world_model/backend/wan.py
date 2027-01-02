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

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Sequence

import numpy as np
import torch
from omegaconf import DictConfig

from rlinf.envs.sim.world_model.registry import register_backend

from . import FrameQueue

if TYPE_CHECKING:
    from ..env import WorldModelEnv

__all__ = ["WanBackend"]


@register_backend("wan")
class WanBackend:
    """Manage Wan trajectories and rewards for either video generation engine."""

    supports_kir = True

    def __init__(self, cfg: DictConfig, device: torch.device) -> None:
        self.device = device
        self.num_frames = cfg.num_frames
        self.condition_frame_length = cfg.condition_frame_length
        self.chunk = cfg.chunk
        self.image_size = tuple(cfg.image_size)
        self.retain_action = cfg.get("retain_action", True)
        if self.num_frames != self.condition_frame_length + self.chunk:
            raise ValueError(
                f"num_frames must be condition_frame_length + chunk; got {self.num_frames} != "
                f"{self.condition_frame_length} + {self.chunk}"
            )
        self._sessions: dict[int, dict[str, Any]] = {}
        self._offloaded = False
        engine = cfg.get("engine", "diffsynth")
        if engine == "diffsynth":
            from .wan_diffsynth import DiffSynthEngine

            self._engine = DiffSynthEngine(cfg, device)
        elif engine == "phyai":
            from .wan_phyai import PhyAIEngine

            self._engine = PhyAIEngine(cfg, device)
        else:
            raise ValueError(
                f"Expected Wan engine 'diffsynth' or 'phyai', got {engine!r}"
            )

    @staticmethod
    def load_reward_model(cfg: DictConfig) -> torch.nn.Module:
        """Use the same Wan reward checkpoint with both engines."""
        from diffsynth.models.reward_model import (
            ResnetRewModel,
            TaskEmbedResnetRewModel,
        )

        if cfg.reward_model.type == "ResnetRewModel":
            return ResnetRewModel(cfg.reward_model.from_pretrained)
        if cfg.reward_model.type == "TaskEmbedResnetRewModel":
            return TaskEmbedResnetRewModel(
                checkpoint_path=cfg.reward_model.from_pretrained,
                task_suite_name=cfg.task_suite_name,
            )
        raise ValueError(f"Unknown reward model type: {cfg.reward_model.type}")

    def reward_instructions(self, env: WorldModelEnv) -> Optional[list[str]]:
        if env.cfg.reward_model.type != "TaskEmbedResnetRewModel":
            return None
        # One instruction per scored frame, so each description repeats over its chunk
        instructions = []
        for env_idx in range(env.num_envs):
            instructions.extend([env.task_descriptions[env_idx]] * self.chunk)
        return instructions

    def open_session(
        self,
        env_ids: Sequence[int],
        init_frames: FrameQueue,
        init_actions: torch.Tensor,
        seeds: Sequence[int],
    ) -> None:
        self.onload()
        for row, (env_id, seed) in enumerate(zip(env_ids, seeds)):
            self._sessions[int(env_id)] = {
                "seed": int(seed),
                "frames": self._engine.prepare_frames(init_frames[row]),
                "actions": init_actions[row].clone(),
            }

    def close_session(self, env_ids: Sequence[int]) -> None:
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
                f"Wan draws one noise tensor per batch, so the batch needs a single "
                f"seed; got {sorted(seeds)}"
            )
        return seeds.pop()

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

    def generate(
        self,
        env_ids: Sequence[int],
        actions: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = len(env_ids)
        if actions.shape[0] != batch_size:
            raise ValueError(
                f"env_ids and actions must describe the same batch rows; got "
                f"{batch_size}, {actions.shape[0]}"
            )
        seed = self._batch_seed(env_ids)
        self.onload()
        actions = (
            torch.from_numpy(actions).to(self.device)
            if isinstance(actions, np.ndarray)
            else actions.to(self.device)
        )
        windows = [self._sessions[int(i)]["frames"] for i in env_ids]
        return self._engine.generate(
            windows, self._window_actions(env_ids, actions), seed
        )

    def offload(self) -> None:
        """Move the engine and any on-device trajectory state to the CPU."""
        if self._offloaded:
            return
        self._engine.offload()
        self._move_sessions(torch.device("cpu"))
        self._offloaded = True

    def onload(self) -> None:
        """Restore the engine and its trajectory state."""
        if not self._offloaded:
            return
        self._engine.onload()
        self._move_sessions(self.device)
        self._offloaded = False

    def _move_sessions(self, device: torch.device) -> None:
        for session in self._sessions.values():
            if isinstance(session["frames"], torch.Tensor):
                session["frames"] = session["frames"].to(device, non_blocking=True)
                session["actions"] = session["actions"].to(device, non_blocking=True)
