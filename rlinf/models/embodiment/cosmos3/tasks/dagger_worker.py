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
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch

from rlinf.runners.async_embodied_runner import AsyncEmbodiedRunner
from rlinf.utils.utils import collect_param_names_need_sync
from rlinf.workers.actor.async_fsdp_dagger_policy_worker import (
    AsyncEmbodiedDAGGERFSDPPolicy,
)
from rlinf.workers.actor.fsdp_dagger_policy_worker import EmbodiedDAGGERFSDPPolicy


class Cosmos3DAggerActor(EmbodiedDAGGERFSDPPolicy):
    """Train the Cosmos policy on expert actions and optional video windows."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self._lerobot_ingest_lock = threading.RLock()

    @staticmethod
    def _collect_param_names_need_sync(module: torch.nn.Module) -> list[str]:
        """Collect serialized trainable parameter and persistent buffer names for sync."""
        named = dict(module.named_parameters(remove_duplicate=False))
        named.update(module.named_buffers(remove_duplicate=False))
        selected = {id(named[key]) for key in collect_param_names_need_sync(module)}
        # Activation checkpoint wrappers can rename tensors in the state dict.
        return [
            name
            for name, tensor in module.state_dict(keep_vars=True).items()
            if id(tensor) in selected
        ]

    def _make_lerobot_dataset(self, **kwargs):
        kwargs["chunk_size"] = self._online_lerobot_cfg().get(
            "training_action_horizon", kwargs["chunk_size"]
        )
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

    def _append_lerobot_episode(self, ep_frames):
        # Checkpointing must not rotate the shard while an episode is being appended.
        with self._lerobot_ingest_lock:
            return super()._append_lerobot_episode(ep_frames)

    def _archive_pending_lerobot_episodes(self):
        with self._lerobot_ingest_lock:
            return super()._archive_pending_lerobot_episodes()

    def update_buffer_one_epoch(self):
        batches = [batch["forward_inputs"] for batch in self._sample_replay_batches()]
        return self._update_sft_batches(batches)

    def update_lerobot_one_epoch(self):
        result = self._update_sft_batches(self._sample_lerobot_batches())
        self._advance_lerobot_epoch()
        return result

    def _update_sft_batches(self, batches: list[dict]) -> dict:
        num_batches = len(batches)
        self.optimizer.zero_grad()
        losses = []
        for idx, batch in enumerate(batches):
            backward_ctx = self.before_micro_batch(
                self.model, is_last_micro_batch=(idx + 1) == num_batches
            )
            with backward_ctx:
                with self.amp_context:
                    actor_loss = self.forward_actor(batch)
                actor_loss = actor_loss / num_batches
                self.grad_scaler.scale(actor_loss).backward()
            losses.append(actor_loss.detach())

        grad_norm, _ = self.optimizer_step()
        successful = bool(torch.isfinite(torch.as_tensor(grad_norm)))
        if successful:
            self.lr_scheduler.step()
            self.model.on_dagger_optimizer_step(self.lr_scheduler.last_epoch)
        self.optimizer.zero_grad(set_to_none=True)

        return {
            "dagger/actor_loss": np.mean([loss.item() for loss in losses])
            * num_batches,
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
            if self.enable_online_lerobot:
                receive = self._recv_lerobot_thread_main
            else:
                self._recv_queue = queue.Queue()
                receive = self._recv_rollout_thread_main
            self._receiver_future = asyncio.get_running_loop().run_in_executor(
                None, receive, input_channel
            )
        await asyncio.shield(self._receiver_future)

    def _recv_lerobot_thread_main(self, input_channel):
        try:
            super()._recv_lerobot_thread_main(input_channel)
        finally:
            self._archive_pending_lerobot_episodes()

    def _recv_rollout_thread_main(self, input_channel):
        split_num = self._rollout_geometry.shards_per_actor()
        while not self.should_stop:
            try:
                for _ in range(split_num):
                    trajectory = input_channel.get_nowait()
                    self._recv_queue.put(trajectory)
            except asyncio.QueueEmpty:
                time.sleep(0.1)

    async def _wait_for_replay_buffer_ready(self, min_buffer_size: int):
        while not self.should_stop:
            self._drain_received_trajectories(
                max_trajectories=self.cfg.actor.get("recv_drain_max_trajectories", 1024)
            )
            if await self.replay_buffer.is_ready_async(min_buffer_size):
                break
            await asyncio.sleep(1)
        if self.should_stop:
            raise asyncio.CancelledError

    async def run_training(self):
        if self.should_stop:
            return {}
        try:
            return await super().run_training()
        except asyncio.CancelledError:
            if self.should_stop:
                return {}
            raise

    async def stop(self):
        self.should_stop = True
        if self._receiver_future is not None:
            await asyncio.shield(self._receiver_future)
        elif self.enable_online_lerobot:
            await asyncio.to_thread(self._archive_pending_lerobot_episodes)


class Cosmos3AsyncDAggerRunner(AsyncEmbodiedRunner):
    """Publish Cosmos3 actor versions with each rollout weight sync."""

    def update_rollout_weights(self, no_wait: bool = False) -> None:
        self.actor.set_global_step(self.global_step).wait()
        super().update_rollout_weights(no_wait=no_wait)

    def run(self) -> None:
        super().run()
        self._finish_run()
