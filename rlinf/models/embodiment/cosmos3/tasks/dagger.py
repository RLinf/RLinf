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

import bisect
import json
import math
import random
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import torch

from rlinf.data.datasets.dagger.dataset import RollingLeRobotDataset
from rlinf.data.datasets.dagger.in_memory_store import InMemoryArrowStore
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.models.embodiment.cosmos3.cosmos3_action_model import Cosmos3ActionModel
from rlinf.models.embodiment.cosmos3.env_io import Cosmos3EnvIO
from rlinf.models.embodiment.cosmos3.transforms import (
    CONCAT_VIEW_DESCRIPTION,
    as_uint8_bhwc,
    resize_camera_frames,
)
from rlinf.models.embodiment.cosmos3.weight_mapping import strip_wrapper_prefixes
from rlinf.utils.logging import get_logger
from rlinf.utils.nested_dict_process import put_tensor_device

logger = get_logger()


class Cosmos3DAgger(Cosmos3EnvIO, Cosmos3ActionModel):
    """Train the native Cosmos3 policy on expert-labeled LeRobot windows."""

    requires_online_lerobot = True
    # The native state dict omits activation-checkpoint wrapper prefixes.
    rollout_sync_param_name = staticmethod(strip_wrapper_prefixes)

    def forward(
        self, forward_type: ForwardType = ForwardType.SFT, **kwargs: Any
    ) -> torch.Tensor:
        return super().forward(forward_type=forward_type, **kwargs)["loss"]

    def build_dagger_dataset(self, **kwargs: Any) -> Cosmos3RollingLeRobotDataset:
        """Sample full action and video windows for the joint objective."""
        kwargs["chunk_size"] = self.action_horizon
        joint = self.model_cfg.get("sft_objective", "joint") == "joint"
        window_size = kwargs.get("window_size")
        return Cosmos3RollingLeRobotDataset(
            **kwargs,
            vision_horizon=kwargs["chunk_size"] if joint else 0,
            require_full_window=joint,
            keep_uint8_images=(
                joint
                and not kwargs.get("require_all_intervene", False)
                and window_size is not None
                and int(window_size) > 0
            ),
        )

    def stage_lerobot_sft_batch(
        self, batch: dict[str, Any], device: torch.device | str | int
    ) -> dict[str, Any]:
        """Stage actions now and transfer camera frames when packing each video."""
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
            prepared["actions"] = put_tensor_device(batch["actions"], device=device)
        return prepared

    def set_global_step(self, step: int, *, update_ema: bool = True) -> None:
        """The DAgger optimizer owns the model step independently of rollout versions."""

    def on_dagger_optimizer_step(self, step: int, *, restored: bool = False) -> None:
        """Restore the optimizer clock or update EMA after a successful step."""
        if restored:
            self._global_step = int(step)
        else:
            super().set_global_step(step)

    def prepare_lerobot_sft_batch(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        """Pack LeRobot expert actions and cameras for native Cosmos3 supervision."""
        raw7 = torch.as_tensor(batch["actions"]).detach().to(dtype=torch.float32)
        pad = torch.as_tensor(batch["actions_is_pad"])
        pad_cpu = pad.cpu()
        pad = pad.to(device=raw7.device)
        # Episode padding can contain repeated actions or NaNs; neither is a label.
        raw7 = raw7.masked_fill(pad.unsqueeze(-1), 0)

        from cosmos_framework.data.generator.action.action_processing import (
            pad_action_to_max_dim,
        )
        from cosmos_framework.data.generator.action.pose_utils import (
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
        from cosmos_framework.data.generator.action.action_spec import (
            Gripper,
            Pos,
            Rot,
            build_action_spec,
        )
        from cosmos_framework.data.generator.action.domain_utils import (
            get_domain_id,
        )
        from cosmos_framework.data.generator.action.json_formatter import (
            ActionPromptJsonFormatter,
        )
        from cosmos_framework.data.generator.action.pose_utils import (
            compute_idle_frames,
        )
        from cosmos_framework.data.generator.action.transforms import (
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

        cfg = self.model_cfg
        device = self.device
        horizon = self.action_horizon
        image_size = int(cfg.get("image_size", 256))
        fps = int(cfg.get("fps", 20))

        joint = cfg.get("sft_objective", "joint") == "joint"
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
        for use_clip in (True, False):
            indices = [
                index for index, has_clip in enumerate(valid) if has_clip == use_clip
            ]
            if not indices:
                continue
            frame_count = horizon + 1 if use_clip else 1
            views = []
            for current, clip in cameras:
                if use_clip:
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
                    "image_size": resized["image_size"],
                    "conditioning_fps": fps_tensor,
                    "idle_frames": idle_frames[index],
                    "idle_frames_total": horizon,
                    "mode": "policy",
                }
                if len(cameras) == 2:
                    caption_data["additional_view_description"] = (
                        CONCAT_VIEW_DESCRIPTION
                    )
                caption = json.dumps(formatter(caption_data)["ai_caption"])
                if dropout_rate > 0 and random.random() < dropout_rate:
                    caption = ""
                plan = build_sequence_plan_from_mode(
                    mode="policy", video_length=frame_count, action_length=horizon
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
            "mode": ["policy"] * batch_size,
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

    def archived_shard_info(self, path):
        """Count usable window starts when choosing shards for resume."""
        info = super().archived_shard_info(path)
        if info is not None and self.require_full_window:
            info["num_frames"] = max(
                0, info["num_frames"] - self._vision_horizon * info["num_episodes"]
            )
        return info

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
