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

"""FSDP DAgger training for a Cosmos3 student."""

from __future__ import annotations

import asyncio
import bisect
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rlinf.data.datasets.dagger.dataset import RollingLeRobotDataset
from rlinf.data.datasets.dagger.in_memory_store import InMemoryArrowStore
from rlinf.data.datasets.dagger.lerobot_io import _hf_column_to_numpy_bool_1d
from rlinf.models import get_model
from rlinf.models.embodiment.cosmos3 import Cosmos3Policy, load_inference_checkpoint
from rlinf.models.embodiment.cosmos3.transforms.lerobot import (
    prepare_lerobot_batch,
    prepare_sft_observation_batch,
)
from rlinf.runners.async_embodied_runner import AsyncEmbodiedRunner
from rlinf.scheduler import Worker
from rlinf.utils import drq
from rlinf.utils.logging import get_logger
from rlinf.utils.metric_utils import append_to_dict
from rlinf.utils.nested_dict_process import put_tensor_device, split_dict_to_chunk
from rlinf.workers.actor.async_fsdp_dagger_policy_worker import (
    AsyncEmbodiedDAGGERFSDPPolicy,
)
from rlinf.workers.actor.fsdp_dagger_policy_worker import EmbodiedDAGGERFSDPPolicy

logger = get_logger()


def _weight_sync_param_names(module: torch.nn.Module) -> list[str]:
    """Resolve Cosmos checkpoint-wrapper names in the outermost model state dict."""
    # Checkpoint wrappers rewrite parameter names. Resolve their serialized keys
    # by tensor identity, including every alias of a tied weight or buffer.
    state = module.state_dict(keep_vars=True)
    names_by_id: dict[int, list[str]] = {}
    for name, tensor in state.items():
        names_by_id.setdefault(id(tensor), []).append(name)

    trainable_names = set()
    for param in module.parameters():
        if param.requires_grad:
            trainable_names.update(names_by_id[id(param)])

    buffer_names = set()
    for submodule in module.modules():
        for name, buffer in submodule.named_buffers(
            recurse=False, remove_duplicate=False
        ):
            if name not in submodule._non_persistent_buffers_set:
                buffer_names.update(names_by_id[id(buffer)])

    buffer_names.difference_update(trainable_names)
    return [name for name in state if name in trainable_names] + [
        name for name in state if name in buffer_names
    ]


def prepare_lerobot_sft_batch(
    policy: Cosmos3Policy, batch: Mapping[str, Any]
) -> dict[str, Any]:
    """Prepare expert actions and optional observed video for online SFT."""
    return prepare_lerobot_batch(
        batch,
        max_action_dim=int(policy.omni.config.max_action_dim),
        normalizer=policy._get_action_normalizer(),
        prepare_observation_batch=partial(
            prepare_sft_observation_batch,
            cfg=policy._rollout_config,
            device=policy.device,
            tokenize_text=policy.omni.tokenize_text,
            input_video_key=policy.omni.input_video_key,
        ),
        include_vision=policy._rollout_config.get("sft_objective") == "joint",
    )


class Cosmos3InMemoryArrowStore(InMemoryArrowStore):
    """Add same-episode video windows and optional CHW uint8 camera storage."""

    def __init__(
        self,
        chunk_size: int = 1,
        action_sequence_keys: list[str] | None = None,
        fps: int = 10,
        image_transforms: Callable | None = None,
        vision_horizon: int = 0,
        keep_uint8_images: bool = False,
    ) -> None:
        super().__init__(chunk_size, action_sequence_keys, fps, image_transforms)
        self._vision_horizon = vision_horizon
        self._keep_uint8_images = keep_uint8_images
        self._episode_images: deque[dict[str, torch.Tensor]] = deque()

    def _infer_hf_features(self, frame: dict) -> tuple[Any, set[str]]:
        features, image_keys = super()._infer_hf_features(frame)
        if self._keep_uint8_images:
            from datasets import Features

            # The cached pixels live outside Arrow; all other columns use LeRobot.
            features = Features(
                {
                    key: feature
                    for key, feature in features.items()
                    if key not in image_keys
                }
            )
        return features, image_keys

    def _prepare_episode_dataset(
        self,
        ep_frames: list[dict],
        base: int | None = None,
        episode_index: int | None = None,
    ) -> dict[str, Any]:
        prepared = super()._prepare_episode_dataset(ep_frames, base, episode_index)
        if prepared and self._keep_uint8_images:
            images = {}
            for key in prepared["image_keys"]:
                pixels = np.stack([frame[key] for frame in ep_frames])
                images[key] = torch.from_numpy(pixels).permute(0, 3, 1, 2).contiguous()
            prepared["images"] = images
        return prepared

    def _commit_prepared_episode(self, prepared_episode: dict[str, Any]) -> int:
        num_frames = super()._commit_prepared_episode(prepared_episode)
        if num_frames and self._keep_uint8_images:
            self._episode_images.append(prepared_episode["images"])
        return num_frames

    def __getitem__(self, local_idx: int) -> dict[str, Any]:
        item = super().__getitem__(local_idx)
        if not self._keep_uint8_images and not self._vision_horizon:
            return item

        local_idx = max(0, min(local_idx, self._total_frames - 1))
        ep_idx = bisect.bisect_right(self._ep_to, local_idx)
        local_frame = local_idx - self._ep_from[ep_idx]
        images = self._episode_images[ep_idx] if self._keep_uint8_images else {}
        for key, frames in images.items():
            image = frames[local_frame].clone()
            if self._image_transforms is not None:
                image = self._image_transforms(image)
            item[key] = image

        if self._vision_horizon:
            valid = local_idx + self._vision_horizon < self._ep_to[ep_idx]
            self._add_vision_window(
                item, self._episode_datasets[ep_idx], images, local_frame, valid
            )
        return item

    def _add_vision_window(
        self,
        item: dict[str, Any],
        ep_ds: Any,
        images: dict[str, torch.Tensor],
        local_frame: int,
        valid: bool,
    ) -> None:
        image_to_window = {"image": "vision_images"}
        if "wrist_image" in self._image_keys:
            image_to_window["wrist_image"] = "vision_wrist_images"

        item["vision_valid"] = valid
        if not valid:
            for image_key, window_key in image_to_window.items():
                item[window_key] = (
                    item[image_key]
                    .unsqueeze(0)
                    .expand(self._vision_horizon + 1, -1, -1, -1)
                )
            return

        end = local_frame + self._vision_horizon + 1
        if images:
            for image_key, window_key in image_to_window.items():
                item[window_key] = images[image_key][local_frame:end].clone()
            return

        future_frames = ep_ds.select_columns(list(image_to_window))[
            local_frame + 1 : end
        ]
        for image_key, window_key in image_to_window.items():
            frames = future_frames[image_key]
            if self._image_transforms is not None:
                frames = [self._image_transforms(frame) for frame in frames]
            item[window_key] = torch.stack([item[image_key], *frames])


class Cosmos3RollingLeRobotDataset(RollingLeRobotDataset):
    """Extend action chunks with same-episode future camera frames.

    Args:
        vision_horizon: Number of future frames after the current observation.
        keep_uint8_images: Cache decoded uint8 camera frames in each shard.
        require_full_window: Limit sampling to complete action and vision windows.
    """

    def __init__(
        self,
        *args: Any,
        vision_horizon: int = 0,
        keep_uint8_images: bool = False,
        require_full_window: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._vision_horizon = vision_horizon
        self._keep_uint8_images = keep_uint8_images
        self.require_full_window = bool(require_full_window)
        if self.require_full_window and self._valid_physical_indices is None:
            self._valid_physical_indices = []
            self._valid_physical_set = set()

    def _new_in_memory_store(self) -> InMemoryArrowStore:
        return Cosmos3InMemoryArrowStore(
            chunk_size=self._shard_cache_chunk_size,
            action_sequence_keys=self._shard_cache_action_keys,
            fps=self._shard_cache_fps,
            image_transforms=self.image_transforms,
            vision_horizon=self._vision_horizon,
            keep_uint8_images=self._keep_uint8_images,
        )

    def append_episode_to_memory(self, path: str | Path, ep_frames: list[dict]) -> None:
        if not ep_frames:
            return
        path = Path(path)
        with self._rolling_access_lock:
            if path in self._in_memory_shards:
                ds_idx = self._sub_datasets.index(path)
                if ds_idx != len(self._sub_datasets) - 1:
                    raise ValueError(
                        "Can only append to the latest in-memory LeRobot shard."
                    )
                store = self._in_memory_shards[path]
            else:
                store = self._new_in_memory_store()
            old_len = len(store)
            episode_index = store.num_episodes

        # Build the expensive HuggingFace episode outside the sampling lock.
        prepared_episode = store._prepare_episode_dataset(
            ep_frames,
            base=old_len,
            episode_index=episode_index,
        )
        if not prepared_episode:
            return

        with self._rolling_access_lock:
            if path in self._in_memory_shards:
                ds_idx = self._sub_datasets.index(path)
                if ds_idx != len(self._sub_datasets) - 1:
                    raise ValueError(
                        "Can only append to the latest in-memory LeRobot shard."
                    )
                store = self._in_memory_shards[path]
                physical_base = self._cumulative_lengths[ds_idx]
            else:
                self._in_memory_shards[path] = store
                self._sub_datasets.append(path)
                physical_base = self._cumulative_lengths[-1]
                self._cumulative_lengths.append(physical_base)

            old_len = int(prepared_episode["base"])
            added_frames = store._commit_prepared_episode(prepared_episode)
            if added_frames <= 0:
                return

            self._cumulative_lengths[-1] += added_frames
            self._total_episodes += 1
            self._append_valid_episode_indices(
                prepared_episode["dataset"], physical_base + old_len, added_frames
            )

            self._update_window_sampling_bounds()
            self._evict_stale_shards()
            logger.debug(
                "[RollingLeRobotDataset] episode appended: %s "
                "(+%d frames, physical_frames=%d, logical_samples=%d)",
                path.name,
                added_frames,
                self._num_physical_frames(),
                len(self),
            )

    def _evict_stale_shards(self) -> int:
        """Evict shards before the sampling window while keeping the latest writable."""
        if not self._in_memory_shards or not self._window_enabled():
            return 0
        n_evicted = 0
        for ds_idx, path in enumerate(self._sub_datasets):
            # The latest shard can receive episodes even if none is usable yet.
            if ds_idx == len(self._sub_datasets) - 1:
                break
            shard_end = self._cumulative_lengths[ds_idx + 1]
            if (
                shard_end <= self._window_physical_start
                and self._in_memory_shards.pop(path, None) is not None
            ):
                n_evicted += 1
        if n_evicted:
            logger.debug(
                "[RollingLeRobotDataset] evicted %d shard(s) from shard cache "
                "(window_physical_start=%d)",
                n_evicted,
                self._window_physical_start,
            )
        return n_evicted

    def _append_valid_episode_indices(
        self, episode: Any, physical_base: int, num_frames: int
    ) -> None:
        """Index eligible sample starts for an online or restored episode."""
        if self._valid_physical_indices is None:
            return
        assert self._valid_physical_set is not None

        num_starts = num_frames
        if self.require_full_window:
            window_length = max(int(self.chunk_size), self._vision_horizon + 1)
            num_starts = max(0, num_frames - window_length + 1)
        if num_starts == 0:
            return

        offsets = range(num_starts)
        if self.require_all_intervene:
            if self.intervene_flag_key not in episode.column_names:
                logger.warning(
                    "[RollingLeRobotDataset] require_all_intervene=True but "
                    "column %r missing in appended in-memory episode; keeping "
                    "all %d chunk starts for this episode.",
                    self.intervene_flag_key,
                    num_starts,
                )
            else:
                flags = _hf_column_to_numpy_bool_1d(episode, self.intervene_flag_key)
                assert int(flags.shape[0]) == num_frames
                deltas = np.arange(max(1, int(self.chunk_size)), dtype=np.int64)
                frame_indices = np.arange(num_starts, dtype=np.int64)[:, None] + deltas
                in_episode = frame_indices < num_frames
                step_ok = np.ones_like(in_episode, dtype=np.bool_)
                step_ok[in_episode] = flags[frame_indices[in_episode]]
                offsets = np.flatnonzero(step_ok.all(axis=1))

        for offset in offsets:
            index = physical_base + int(offset)
            self._valid_physical_indices.append(index)
            self._valid_physical_set.add(index)

    def _append_valid_indices_for_store(
        self, store: InMemoryArrowStore, physical_base: int
    ) -> None:
        """Add eligible indices for one attached in-memory store."""
        if self._valid_physical_indices is None:
            return
        # Resume rebuilds the index under the sampling lock, starting at frame zero.
        if physical_base == 0:
            self._valid_physical_indices.clear()
            self._valid_physical_set.clear()

        for ep_ds, ep_from, ep_to in zip(
            store._episode_datasets,
            store._ep_from,
            store._ep_to,
            strict=True,
        ):
            self._append_valid_episode_indices(
                ep_ds, int(physical_base) + int(ep_from), int(ep_to) - int(ep_from)
            )

    def get_stats(self) -> dict[str, Any]:
        return {**super().get_stats(), "require_full_window": self.require_full_window}


class Cosmos3DAggerActor(EmbodiedDAGGERFSDPPolicy):
    """Train on expert actions and optional future video with the native Cosmos loss."""

    def model_provider_func(self) -> torch.nn.Module:
        checkpoint = self.cfg.runner.get("ckpt_path")
        if checkpoint:
            model = get_model(self.cfg.actor.model)
            load_inference_checkpoint(model, checkpoint)
        else:
            model = super().model_provider_func()
        # Checkpoint wrappers serialize different names from named_parameters().
        self._cosmos_sync_names = _weight_sync_param_names(model)
        return model

    def init_worker(self):
        super().init_worker()
        self.param_names_need_sync = self._cosmos_sync_names
        del self._cosmos_sync_names

    def _build_lerobot_dataset(self):
        cfg = self._online_lerobot_cfg()
        self._lerobot_resume_num_workers = int(cfg.get("lerobot_num_workers", 0))
        if self._lerobot_resume_num_workers < 0:
            raise ValueError(
                "algorithm.dagger.online_lerobot.lerobot_num_workers must be non-negative."
            )
        only_expert = self.cfg.algorithm.dagger.get("only_save_expert", False)
        model_cfg = self.cfg.actor.model
        horizon = cfg.get("training_action_horizon", model_cfg.num_action_chunks)
        joint = model_cfg.get("sft_objective") == "joint"
        window_size = cfg.get("rolling_lerobot_window_size")
        self.dataset = Cosmos3RollingLeRobotDataset(
            root_dir=cfg.data_path,
            min_frames=cfg.get("min_frames", 1),
            wait_interval_s=cfg.get("wait_interval_s", 10.0),
            require_all_intervene=only_expert,
            window_size=window_size,
            in_memory_mode=True,
            fps=int(cfg.get("fps", 10)),
            chunk_size=horizon,
            vision_horizon=horizon if joint else 0,
            require_full_window=joint,
            keep_uint8_images=(
                joint
                and not only_expert
                and window_size is not None
                and int(window_size) > 0
            ),
        )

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

    @Worker.timer("prepare_sft_inputs")
    def _prepare_sft_batch(self, batch):
        return super()._prepare_sft_batch(batch)

    def set_global_step(self, global_step: int) -> None:
        """Publish the rollout version. The optimizer owns the model step."""
        self.version = global_step

    def update_buffer_one_epoch(self):
        """Run one replay-buffer update epoch for DAgger."""
        global_batch_size_per_rank = (
            self.cfg.actor.global_batch_size // self._world_size
        )
        with self.worker_timer("sample"):
            global_batch = self.replay_buffer.sample(
                num_chunks=global_batch_size_per_rank
            )

        train_micro_batch_list = split_dict_to_chunk(
            global_batch,
            global_batch_size_per_rank // self.cfg.actor.micro_batch_size,
        )
        for idx, batch in enumerate(train_micro_batch_list):
            batch = put_tensor_device(batch, device=self.device)
            if self.enable_drq:
                drq.apply_drq(batch["curr_obs"], pad=4)
                drq.apply_drq(batch["next_obs"], pad=4)
            train_micro_batch_list[idx] = batch

        return self._update_sft_batches(
            (batch["forward_inputs"] for batch in train_micro_batch_list),
            self.gradient_accumulation,
        )

    def update_lerobot_one_epoch(self):
        """Run one LeRobot update epoch."""

        with self.worker_timer("prepare_micro_batches"):
            with self._lerobot_loader_lock:
                num_batches = len(self._lerobot_loader)
                train_micro_batch_list = [
                    next(self._lerobot_iter) for _ in range(num_batches)
                ]
            for idx, batch in enumerate(train_micro_batch_list):
                train_micro_batch_list[idx] = self._stage_lerobot_batch(batch)

        result = self._update_sft_batches(train_micro_batch_list, num_batches)
        with self._lerobot_loader_lock:
            self._data_epoch += 1
            if hasattr(self._lerobot_loader.sampler, "set_epoch"):
                self._lerobot_loader.sampler.set_epoch(self._data_epoch)
            self._lerobot_iter = iter(self._lerobot_loader)
        return result

    def _stage_lerobot_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        if self.enable_drq:
            batch = put_tensor_device(batch, device=self.device)
            drq.apply_drq(batch["curr_obs"], pad=4)
            return batch
        # Video packing moves pixels. Sequence plans read the padding mask on the CPU.
        prepared = {
            key: batch[key]
            for key in (
                "task",
                "image",
                "wrist_image",
                "vision_images",
                "vision_wrist_images",
                "vision_valid",
                "actions_is_pad",
            )
            if key in batch
        }
        if "actions" in batch:
            prepared["actions"] = put_tensor_device(
                batch["actions"], device=self.device
            )
        return prepared

    @staticmethod
    def _loss_and_metrics(
        output: torch.Tensor | dict,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Keep the native loss graph and snapshot metrics for later reporting."""
        if not isinstance(output, dict):
            return output, {}
        metrics = {
            f"dagger/{key}": value.detach().to(torch.float32, copy=True).reshape(())
            for key, value in output.items()
            if key != "loss" and torch.is_tensor(value) and value.numel() == 1
        }
        return output["loss"], metrics

    def _update_sft_batches(self, batches: Iterable[dict], num_batches: int) -> dict:
        self.optimizer.zero_grad()
        logged_batches = []
        for idx, batch in enumerate(batches):
            backward_ctx = self.before_micro_batch(
                self.model, is_last_micro_batch=(idx + 1) == num_batches
            )
            with backward_ctx:
                with self.amp_context:
                    loss, step_metrics = self._loss_and_metrics(
                        self.forward_actor(batch)
                    )
                loss = loss / num_batches
                self.grad_scaler.scale(loss).backward()
            logged_batches.append((loss.detach().reshape(()), step_metrics))

        grad_norm, _ = self.optimizer_step()
        successful = bool(torch.isfinite(torch.as_tensor(grad_norm)).all())
        if successful:
            self.lr_scheduler.step()
            self.update_step += 1
            self.model.set_global_step(self.update_step)
        self.optimizer.zero_grad(set_to_none=True)
        # Defer host reads until the optimizer has finished with the gradients.
        actor_losses = []
        metrics = {}
        for scaled_loss, step_metrics in logged_batches:
            scalars = [scaled_loss, *step_metrics.values()]
            if all(
                type(value) is torch.Tensor and value.device == scaled_loss.device
                for value in scalars
            ):
                loss_value, *metric_values = torch.stack(scalars).tolist()
            else:
                loss_value, *metric_values = [value.item() for value in scalars]
            actor_losses.append(loss_value * num_batches)
            append_to_dict(metrics, dict(zip(step_metrics, metric_values, strict=True)))
        result = {key: float(np.mean(values)) for key, values in metrics.items()}
        result.update(
            {
                "dagger/update_skipped": float(not successful),
                "dagger/actor_loss": np.mean(actor_losses),
                "actor/lr": self.optimizer.param_groups[0]["lr"],
                "actor/grad_norm": grad_norm,
            }
        )
        return result

    @Worker.timer("run_training")
    def run_training(self):
        """Run DAgger updates with replay-buffer samples."""
        if self.cfg.actor.get("enable_offload", False):
            self.load_param_and_grad(self.device)
            self.load_optimizer(self.device)
        if not self.enable_online_lerobot:
            min_buffer_size = self.cfg.algorithm.replay_buffer.get(
                "min_buffer_size", 100
            )
            if not self.replay_buffer.is_ready(min_buffer_size):
                self.log_on_first_rank(
                    f"Replay buffer size {len(self.replay_buffer)} < {min_buffer_size}, skipping training"
                )
                return {}
        elif self._skip_lerobot_training():
            return {}
        self._begin_sft_updates()
        metrics = {}
        for _ in range(self.cfg.algorithm.get("update_epoch", 1)):
            append_to_dict(metrics, self.update_one_epoch())
        return self._finish_sft_updates(metrics)

    def _begin_sft_updates(self):
        assert (
            self.cfg.actor.global_batch_size
            % (self.cfg.actor.micro_batch_size * self._world_size)
            == 0
        )
        self.gradient_accumulation = (
            self.cfg.actor.global_batch_size
            // self.cfg.actor.micro_batch_size
            // self._world_size
        )

        self.model.train()

    def _finish_sft_updates(self, metrics):
        self.torch_platform.synchronize()
        torch.distributed.barrier()
        self.torch_platform.empty_cache()
        return self.process_train_metrics(metrics)

    def load_checkpoint(self, load_base_path):
        super().load_checkpoint(load_base_path)
        # The scheduler advances only when the native optimizer update succeeds.
        self.update_step = max(0, int(self.lr_scheduler.last_epoch))
        self.optimizer_steps = self.update_step
        self.model.set_global_step(self.update_step, update_ema=False)


class Cosmos3AsyncDAggerActor(AsyncEmbodiedDAGGERFSDPPolicy, Cosmos3DAggerActor):
    """Collect online episodes while the Cosmos student trains."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self._lerobot_ingest_lock = threading.RLock()
        self._receiver_future = None

    async def recv_rollout_trajectories(self, input_channel):
        if self.should_stop or input_channel is None:
            return
        if self._receiver_future is None:
            receive = self._recv_lerobot_thread_main
            if not self.enable_online_lerobot:
                self._recv_queue = queue.Queue()
                receive = self._recv_rollout_thread_main
            # Keep the receive RPC alive so the runner can join the final archive write.
            self._receiver_future = asyncio.get_running_loop().run_in_executor(
                None, receive, input_channel
            )
        await self._receiver_future

    def _recv_lerobot_thread_main(self, input_channel):
        try:
            super()._recv_lerobot_thread_main(input_channel)
        finally:
            self._archive_pending_lerobot_episodes()

    def _append_lerobot_episode(self, ep_frames):
        # Checkpointing must not rotate the shard while an episode is being appended.
        with self._lerobot_ingest_lock:
            return super()._append_lerobot_episode(ep_frames)

    def _archive_pending_lerobot_episodes(self):
        with self._lerobot_ingest_lock:
            return super()._archive_pending_lerobot_episodes()

    def _recv_rollout_thread_main(self, input_channel):
        split_num = self._rollout_geometry.shards_per_actor()
        while not self.should_stop:
            received_any = False
            for _ in range(split_num):
                if self.should_stop:
                    break
                try:
                    trajectory = input_channel.get_nowait()
                except asyncio.QueueEmpty:
                    break
                self._recv_queue.put(trajectory)
                received_any = True
            if not received_any:
                time.sleep(0.1)

    async def _wait_for_replay_buffer_ready(self, min_buffer_size: int):
        while not self.should_stop:
            self._drain_received_trajectories(
                max_trajectories=self.cfg.actor.get("recv_drain_max_trajectories", 1024)
            )
            if await self.replay_buffer.is_ready_async(min_buffer_size):
                return
            await asyncio.sleep(1)

    @Worker.timer("run_training")
    async def run_training(self):
        if self.cfg.actor.get("enable_offload", False):
            self.load_param_and_grad(self.device)
            self.load_optimizer(self.device)
        if not self.enable_online_lerobot:
            await self._wait_for_replay_buffer_ready(
                self.cfg.algorithm.replay_buffer.get("min_buffer_size", 100)
            )
        elif self._skip_lerobot_training():
            return {}
        if self.should_stop:
            return {}

        self._begin_sft_updates()
        metrics = {}
        for _ in range(self.cfg.algorithm.get("update_epoch", 1)):
            await asyncio.sleep(0)
            append_to_dict(metrics, self.update_one_epoch())
        return self._finish_sft_updates(metrics)

    async def stop(self):
        self.should_stop = True
        if self._receiver_future is not None:
            await self._receiver_future
        elif self.enable_online_lerobot:
            await asyncio.to_thread(self._archive_pending_lerobot_episodes)


class Cosmos3AsyncDAggerRunner(AsyncEmbodiedRunner):
    """Publish Cosmos3 weight versions and finish logging after worker shutdown."""

    def update_rollout_weights(self, no_wait: bool = False) -> None:
        self.actor.set_global_step(self.global_step).wait()
        super().update_rollout_weights(no_wait=no_wait)

    def run(self) -> None:
        super().run()
        self._finish_run()
