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

"""FSDP workers for online Cosmos3 DAgger training."""

import asyncio
import threading
from pathlib import Path

import torch

from rlinf.models.embodiment.cosmos3.weight_mapping import strip_wrapper_prefixes
from rlinf.runners.async_embodied_runner import AsyncEmbodiedRunner
from rlinf.workers.actor.async_fsdp_dagger_policy_worker import (
    AsyncEmbodiedDAGGERFSDPPolicy,
)
from rlinf.workers.actor.fsdp_dagger_policy_worker import EmbodiedDAGGERFSDPPolicy


class Cosmos3DAggerActor(EmbodiedDAGGERFSDPPolicy):
    """Train the Cosmos policy on expert actions and optional video windows."""

    def __init__(self, cfg):
        super().__init__(cfg)
        if not self.enable_online_lerobot:
            raise ValueError(
                "Cosmos3 DAgger requires algorithm.dagger.online_lerobot.enabled=True."
            )
        self._lerobot_ingest_lock = threading.RLock()

    def init_worker(self) -> None:
        super().init_worker()
        # Cosmos activation checkpoint wrappers omit their prefixes in the state dict.
        self.param_names_need_sync = [
            strip_wrapper_prefixes(name) for name in self.param_names_need_sync
        ]

    def _make_lerobot_dataset(self, **kwargs):
        return self.model.build_dagger_dataset(**kwargs)

    def _stage_lerobot_batch(self, batch):
        if self.enable_drq:
            return super()._stage_lerobot_batch(batch)
        return self.model.stage_lerobot_sft_batch(batch, self.device)

    def _discover_lerobot_resume_shards(self) -> list[dict]:
        # Incomplete shard directories also occupy IDs, even though they cannot be read.
        rank_dir = Path(self._online_lerobot_cfg().data_path) / f"rank_{self._rank}"
        for child in rank_dir.glob("id_*"):
            if not child.is_dir():
                continue
            try:
                shard_id = int(child.name.removeprefix("id_"))
            except ValueError:
                continue
            self._next_lerobot_archive_id = max(
                self._next_lerobot_archive_id, shard_id + 1
            )
        return super()._discover_lerobot_resume_shards()

    def _select_lerobot_resume_shards(self, valid_shards: list[dict]) -> list[dict]:
        if not self.dataset.require_full_window:
            return super()._select_lerobot_resume_shards(valid_shards)

        # Each episode loses up to one action horizon of possible window starts.
        horizon = self.dataset.chunk_size
        windows = [
            {
                **shard,
                "num_frames": max(
                    0, shard["num_frames"] - horizon * shard["num_episodes"]
                ),
            }
            for shard in valid_shards
        ]
        selected = super()._select_lerobot_resume_shards(windows)
        return valid_shards[-len(selected) :]

    def _append_lerobot_episode(self, ep_frames):
        # Checkpointing must not rotate the shard while an episode is being appended.
        with self._lerobot_ingest_lock:
            return super()._append_lerobot_episode(ep_frames)

    def _archive_pending_lerobot_episodes(self):
        with self._lerobot_ingest_lock:
            return super()._archive_pending_lerobot_episodes()

    def _step_lerobot_optimizer(self) -> dict:
        grad_norm, _ = self.optimizer_step()
        successful = bool(torch.isfinite(torch.as_tensor(grad_norm)))
        if successful:
            self.lr_scheduler.step()
            self.model.on_dagger_optimizer_step(self.lr_scheduler.last_epoch)
        self.optimizer.zero_grad(set_to_none=True)

        return {
            "dagger/update_skipped": float(not successful),
            "actor/lr": self.optimizer.param_groups[0]["lr"],
            "actor/grad_norm": grad_norm,
        }

    def load_checkpoint(self, load_base_path):
        super().load_checkpoint(load_base_path)
        # The scheduler advances only when the native optimizer update succeeds.
        self.update_step = max(0, int(self.lr_scheduler.last_epoch))
        self.optimizer_steps = self.update_step
        self.model.on_dagger_optimizer_step(self.update_step, restored=True)


class Cosmos3AsyncDAggerActor(AsyncEmbodiedDAGGERFSDPPolicy, Cosmos3DAggerActor):
    """Collect online episodes while the Cosmos student trains."""

    _receiver_future = None

    async def recv_rollout_trajectories(self, input_channel):
        if self.should_stop or input_channel is None:
            return
        if self._receiver_future is None:
            self._receiver_future = asyncio.get_running_loop().run_in_executor(
                None, self._recv_lerobot_thread_main, input_channel
            )
        await asyncio.shield(self._receiver_future)

    def _recv_lerobot_thread_main(self, input_channel):
        try:
            super()._recv_lerobot_thread_main(input_channel)
        finally:
            self._archive_pending_lerobot_episodes()

    async def stop(self):
        self.should_stop = True
        if self._receiver_future is not None:
            await asyncio.shield(self._receiver_future)
        else:
            await asyncio.to_thread(self._archive_pending_lerobot_episodes)


class Cosmos3AsyncDAggerRunner(AsyncEmbodiedRunner):
    """Publish Cosmos3 actor versions with each rollout weight sync."""

    def update_rollout_weights(self, no_wait: bool = False) -> None:
        self.actor.set_global_step(self.global_step).wait()
        super().update_rollout_weights(no_wait=no_wait)

    def run(self) -> None:
        super().run()
        self._finish_run()
