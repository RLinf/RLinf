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

"""Cosmos3 DAgger policy and training components."""

from __future__ import annotations

import asyncio
import bisect
import json
import math
import queue
import random
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import open_dict

from rlinf.data.datasets.dagger.dataset import RollingLeRobotDataset
from rlinf.data.datasets.dagger.in_memory_store import InMemoryArrowStore
from rlinf.models import get_model
from rlinf.models.embodiment.cosmos3 import load_inference_checkpoint
from rlinf.models.embodiment.cosmos3.cosmos3_policy import Cosmos3Policy
from rlinf.models.embodiment.cosmos3.transforms import (
    CONCAT_VIEW_DESCRIPTION,
    as_uint8_bhwc,
    resize_camera_frames,
)
from rlinf.runners.async_embodied_runner import AsyncEmbodiedRunner
from rlinf.scheduler import Worker
from rlinf.utils import drq
from rlinf.utils.logging import get_logger
from rlinf.utils.metric_utils import append_to_dict
from rlinf.utils.nested_dict_process import put_tensor_device, split_dict_to_chunk
from rlinf.utils.utils import collect_param_names_need_sync
from rlinf.workers.actor.async_fsdp_dagger_policy_worker import (
    AsyncEmbodiedDAGGERFSDPPolicy,
)
from rlinf.workers.actor.fsdp_dagger_policy_worker import EmbodiedDAGGERFSDPPolicy

logger = get_logger()


def _weight_sync_param_names(module: torch.nn.Module) -> list[str]:
    """Resolve Cosmos checkpoint-wrapper names in the outermost model state dict."""
    named_tensors = dict(module.named_parameters(remove_duplicate=False))
    named_tensors.update(module.named_buffers(remove_duplicate=False))
    serialized_names: dict[int, list[str]] = {}
    for name, tensor in module.state_dict(keep_vars=True).items():
        serialized_names.setdefault(id(tensor), []).append(name)

    # Activation checkpoint wrappers can rename tensors in the state dict.
    # Include every serialized alias of the weights selected by the FSDP syncer.
    return list(
        dict.fromkeys(
            alias
            for name in collect_param_names_need_sync(module)
            for alias in serialized_names[id(named_tensors[name])]
        )
    )


class Cosmos3DAgger(Cosmos3Policy):
    """Train the native Cosmos3 policy on expert-labeled LeRobot windows."""

    def prepare_lerobot_sft_batch(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        """Pack LeRobot expert actions and cameras for native Cosmos3 supervision."""
        raw7 = torch.as_tensor(batch["actions"]).detach().to(dtype=torch.float32)
        pad = torch.as_tensor(batch["actions_is_pad"])
        pad_cpu = pad.cpu()
        pad = pad.to(device=raw7.device)
        # Episode padding can contain repeated actions or NaNs; neither is a label.
        raw7 = raw7.masked_fill(pad.unsqueeze(-1), 0)

        from cosmos_framework.data.generator.action.utils.action_processing import (
            pad_action_to_max_dim,
        )
        from cosmos_framework.data.generator.action.utils.pose_utils import (
            convert_rotation,
        )

        raw10 = torch.cat(
            [
                raw7[..., :3],
                convert_rotation(raw7[..., 3:6], "axisangle", "rot6d"),
                raw7[..., 6:7],
            ],
            dim=-1,
        )
        normalizer = self._get_action_normalizer()
        normalized = normalizer.normalize_action(raw10).detach().to(dtype=torch.float32)
        actions = pad_action_to_max_dim(
            normalized, int(self.omni.config.max_action_dim)
        )
        actions = actions.masked_fill(pad.unsqueeze(-1), 0)

        data = self._prepare_sft_observation_batch(batch, raw10, pad_cpu)
        data["action"] = [[sample.contiguous()] for sample in actions]
        data["sequence_plan"] = [
            replace(
                plan, condition_frame_indexes_action=torch.where(sample_pad)[0].tolist()
            )
            for plan, sample_pad in zip(data["sequence_plan"], pad_cpu, strict=True)
        ]
        return data

    def _prepare_sft_observation_batch(
        self,
        batch: Mapping[str, Any],
        raw_actions: torch.Tensor,
        action_padding: torch.Tensor,
    ) -> dict[str, Any]:
        """Build only the native training inputs, batching image transforms by mode."""
        from cosmos_framework.data.generator.action.utils.action_spec import (
            Gripper,
            Pos,
            Rot,
            build_action_spec,
        )
        from cosmos_framework.data.generator.action.utils.domain_utils import (
            get_domain_id,
        )
        from cosmos_framework.data.generator.action.utils.json_formatter import (
            ActionPromptJsonFormatter,
        )
        from cosmos_framework.data.generator.action.utils.pose_utils import (
            compute_idle_frames,
        )
        from cosmos_framework.data.generator.action.utils.transforms import (
            build_sequence_plan_from_mode,
            find_closest_target_size,
            reflection_pad_to_target,
        )
        from cosmos_framework.data.generator.augmentors.text_tokenizer import (
            _MAX_NUM_TOKENS,
        )
        from cosmos_framework.utils.generator.data_utils import (
            get_vision_data_resolution,
        )

        cfg = self._rollout_config
        device = self.device
        horizon = int(cfg.get("num_frames", 17)) - 1
        image_size = int(cfg.get("image_size", 256))
        fps = int(cfg.get("fps", 20))

        joint = cfg.get("sft_objective") == "joint"
        cameras = [(batch["image"], batch["vision_images"] if joint else None)]
        if batch.get("wrist_image") is not None:
            cameras.append(
                (
                    batch["wrist_image"],
                    batch.get("vision_wrist_images") if joint else None,
                )
            )
        batch_size = len(cameras[0][0])
        tasks = batch["task"]
        if isinstance(tasks, str):
            tasks = [tasks] * batch_size

        valid = (
            torch.as_tensor(batch["vision_valid"], device="cpu").tolist()
            if joint
            else [False] * batch_size
        )
        modes = ["wam" if has_clip else "policy" for has_clip in valid]
        viewpoint = "concat_view" if len(cameras) == 2 else "third_person_view"
        formatter = ActionPromptJsonFormatter()
        fps_tensor = torch.tensor(fps, dtype=torch.long)
        domain_id = torch.tensor(get_domain_id("libero"), dtype=torch.long)
        spec = build_action_spec(Pos(), Rot("rot6d"), Gripper())
        idle_frames = [
            compute_idle_frames(
                action[~sample_pad],
                spec,
                eps_t=5e-3 / fps,
                eps_r=math.radians(1.5) / fps,
                eps_g=1e-2,
                joint_threshold=5e-3 / fps,
                min_streak=3,
            )
            for action, sample_pad in zip(
                raw_actions.detach().cpu(), action_padding, strict=True
            )
        ]
        dropout_rate = float(cfg.get("sft_cfg_dropout_rate", 0.1))
        prepared = {}
        for mode in ("wam", "policy"):
            indices = [
                index for index, item_mode in enumerate(modes) if item_mode == mode
            ]
            if not indices:
                continue
            frame_count = horizon + 1 if mode == "wam" else 1
            views = []
            for current, clip in cameras:
                if mode == "wam":
                    frames = torch.as_tensor(clip).to(device, non_blocking=True)
                    if len(indices) != batch_size:
                        frames = frames[indices]
                    frames = frames.flatten(0, 1)
                    # Cached camera frames already have the target uint8 NCHW layout.
                    if (
                        frames.dtype == torch.uint8
                        and frames.shape[1:] == (3, image_size, image_size)
                        and frames.shape[-1] != 3
                        and frames.is_contiguous()
                    ):
                        views.append(frames)
                        continue
                    frames = as_uint8_bhwc(frames, device=device)
                else:
                    frames = as_uint8_bhwc(current, device=device)[indices]
                views.append(resize_camera_frames(frames, image_size))

            video = torch.cat(views, dim=-1) if len(views) > 1 else views[0]
            del views, frames
            height, width = video.shape[-2:]
            resolution = cfg.get("resolution")
            if resolution is None:
                resolution = get_vision_data_resolution((height, width))
            target_w, target_h = find_closest_target_size(height, width, resolution)
            resized = reflection_pad_to_target(
                {"video": video}, ["video"], True, target_w, target_h
            )
            video = (
                resized["video"]
                .unflatten(0, (len(indices), frame_count))
                .transpose(1, 2)
                .contiguous()
            )
            for index, sample in zip(indices, video, strict=True):
                caption_data = {
                    "ai_caption": random.choice(
                        [
                            part.strip()
                            for part in tasks[index].split(" | ")
                            if part.strip()
                        ]
                        or [tasks[index]]
                    ),
                    "viewpoint": viewpoint,
                    "video": sample,
                    "video_num_frames": horizon + 1,
                    "image_size": resized["image_size"],
                    "conditioning_fps": fps_tensor,
                    "idle_frames": idle_frames[index],
                    "idle_frames_total": horizon,
                    "mode": mode,
                }
                if len(cameras) == 2:
                    caption_data["additional_view_description"] = (
                        CONCAT_VIEW_DESCRIPTION
                    )
                caption = json.dumps(formatter(caption_data)["ai_caption"])
                if dropout_rate > 0 and random.random() < dropout_rate:
                    caption = ""
                plan = build_sequence_plan_from_mode(
                    mode=mode, video_length=frame_count, action_length=horizon
                )
                prepared[index] = (sample, resized["image_size"], plan, caption)

        videos, sizes, plans, captions = zip(
            *(prepared[i] for i in range(batch_size)), strict=True
        )
        tokens = self.omni.tokenize_text(
            list(captions),
            pad_token_id=-1,
            device="cpu",
            is_video=False,
            use_system_prompt=False,
        )
        tokens = tokens[:, :_MAX_NUM_TOKENS]
        return {
            self.omni.input_video_key: [[video] for video in videos],
            "text_token_ids": [
                [row[row != -1].to(dtype=torch.long).contiguous()] for row in tokens
            ],
            "image_size": torch.stack(sizes),
            "sequence_plan": list(plans),
            "mode": modes,
            "raw_action_dim": [torch.tensor(10, dtype=torch.long)] * batch_size,
            "conditioning_fps": [fps_tensor] * batch_size,
            "domain_id": [domain_id] * batch_size,
        }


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
        if not self._vision_horizon and not self._keep_uint8_images:
            return super()._new_in_memory_store()
        return Cosmos3InMemoryArrowStore(
            chunk_size=self._shard_cache_chunk_size,
            action_sequence_keys=self._shard_cache_action_keys,
            fps=self._shard_cache_fps,
            image_transforms=self.image_transforms,
            vision_horizon=self._vision_horizon,
            keep_uint8_images=self._keep_uint8_images,
        )

    def _update_window_sampling_bounds(self) -> None:
        # The parent calls this under the sampling lock after append or restore,
        # before it exposes the new bounds or evicts a shard.
        if self.require_full_window and self._sub_datasets:
            store = self._in_memory_shards[self._sub_datasets[-1]]
            base = self._cumulative_lengths[-2]
            self._index_complete_windows(
                [(base + store._ep_from[-1], base + store._ep_to[-1])]
            )
        super()._update_window_sampling_bounds()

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

    def _index_complete_windows(self, episodes: list[tuple[int, int]]) -> None:
        """Restrict the newest episodes to complete action and video windows."""
        indices = self._valid_physical_indices
        suffix = bisect.bisect_left(indices, episodes[0][0])
        length = max(int(self.chunk_size), self._vision_horizon + 1)
        starts = []
        for first, end in episodes:
            stop = max(first, end - length + 1)
            if self.require_all_intervene:
                # The parent has already checked the expert flag for each chunk.
                left = bisect.bisect_left(indices, first, suffix)
                right = bisect.bisect_left(indices, stop, left)
                starts.extend(indices[left:right])
            else:
                starts.extend(range(first, stop))

        self._valid_physical_set.difference_update(indices[suffix:])
        indices[suffix:] = starts
        self._valid_physical_set.update(starts)

    def _append_valid_indices_for_store(
        self, store: InMemoryArrowStore, physical_base: int
    ) -> None:
        if self.require_full_window and physical_base == 0:
            self._valid_physical_indices.clear()
            self._valid_physical_set.clear()
        super()._append_valid_indices_for_store(store, physical_base)
        if self.require_full_window:
            self._index_complete_windows(
                [
                    (physical_base + start, physical_base + end)
                    for start, end in zip(store._ep_from, store._ep_to, strict=True)
                ]
            )

    def get_stats(self) -> dict[str, Any]:
        return {**super().get_stats(), "require_full_window": self.require_full_window}


class Cosmos3DAggerActor(EmbodiedDAGGERFSDPPolicy):
    """Train on expert actions and optional future video with the native Cosmos loss."""

    def model_provider_func(self) -> torch.nn.Module:
        model_cfg = self.cfg.actor.model
        # Older DAgger configurations predate the model task field.
        if "task" not in model_cfg:
            model_cfg = model_cfg.copy()
            with open_dict(model_cfg):
                model_cfg.task = "dagger"
        model = get_model(model_cfg)
        checkpoint = self.cfg.runner.get("ckpt_path")
        if checkpoint:
            load_inference_checkpoint(model, checkpoint)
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
            self.model.set_global_step(self.lr_scheduler.last_epoch)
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
            await self._receiver_future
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
