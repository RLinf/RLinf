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
import math
import random
from collections import deque
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import torch

from rlinf.data.datasets.dagger.dataset import RollingLeRobotDataset
from rlinf.data.datasets.dagger.in_memory_store import InMemoryArrowStore
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.models.embodiment.cosmos3.cosmos3_action_model import Cosmos3ActionModel
from rlinf.models.embodiment.cosmos3.env_io import Cosmos3EnvIO
from rlinf.models.embodiment.cosmos3.transforms import prepare_camera_frames
from rlinf.models.embodiment.cosmos3.weight_mapping import strip_wrapper_prefixes
from rlinf.utils.nested_dict_process import put_tensor_device


class Cosmos3DAgger(Cosmos3EnvIO, Cosmos3ActionModel):
    """Train the native Cosmos3 policy on expert-labeled LeRobot windows."""

    # The native state dict omits activation-checkpoint wrapper prefixes.
    rollout_sync_param_name = staticmethod(strip_wrapper_prefixes)

    def forward(
        self, forward_type: ForwardType = ForwardType.SFT, **kwargs: Any
    ) -> torch.Tensor:
        return super().forward(forward_type=forward_type, **kwargs)["loss"]

    @property
    def _joint(self) -> bool:
        return self.model_cfg.get("sft_objective", "joint") == "joint"

    def build_dagger_dataset(self, **kwargs: Any) -> RollingLeRobotDataset:
        """Only joint supervision needs a complete video alongside each action chunk."""
        kwargs["chunk_size"] = self.action_horizon
        if not self._joint:
            return RollingLeRobotDataset(**kwargs)
        return Cosmos3RollingLeRobotDataset(
            **kwargs,
            keep_uint8_images=(
                not kwargs.get("require_all_intervene", False)
                and int(kwargs.get("window_size") or 0) > 0
            ),
        )

    def stage_lerobot_sft_batch(
        self, batch: dict[str, Any], device: torch.device | str | int
    ) -> dict[str, Any]:
        """Stage actions now and transfer camera frames when packing each video."""
        return {**batch, "actions": put_tensor_device(batch["actions"], device=device)}

    def set_global_step(self, step: int) -> None:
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
        normalized = (
            self._action_normalizer.normalize_action(raw10)
            .detach()
            .to(dtype=torch.float32)
        )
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

        frame_count = horizon + 1 if self._joint else 1
        keys = (
            ("vision_images", "vision_wrist_images")
            if self._joint
            else ("image", "wrist_image")
        )
        batch_size = len(batch[keys[0]])
        views = []
        for key in keys:
            if key not in batch:
                continue
            frames = torch.as_tensor(batch[key])
            if self._joint:
                frames = frames.flatten(0, 1)
            views.append(prepare_camera_frames(frames, image_size, device=device))
        viewpoint = "concat_view" if len(views) == 2 else "third_person_view"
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
        videos = (
            resized["video"]
            .unflatten(0, (batch_size, frame_count))
            .transpose(1, 2)
            .contiguous()
        )
        tasks = batch["task"]
        if isinstance(tasks, str):
            tasks = [tasks] * batch_size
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
        captions = []
        for task, video, idle in zip(tasks, videos, idle_frames, strict=True):
            task = random.choice(
                [part.strip() for part in task.split(" | ") if part.strip()] or [task]
            )
            caption = self._action_caption(
                task, video, resized["image_size"], fps_tensor, viewpoint, idle
            )
            if dropout_rate > 0 and random.random() < dropout_rate:
                caption = ""
            captions.append(caption)

        plan = build_sequence_plan_from_mode(
            mode="policy", video_length=frame_count, action_length=horizon
        )
        tokens = self.omni.tokenize_text(
            captions,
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
            "image_size": torch.stack([resized["image_size"]] * batch_size),
            "sequence_plan": [plan] * batch_size,
            "mode": ["policy"] * batch_size,
            "raw_action_dim": [torch.tensor(10, dtype=torch.long)] * batch_size,
            "conditioning_fps": [fps_tensor] * batch_size,
            "domain_id": [domain_id] * batch_size,
        }


class Cosmos3InMemoryArrowStore(InMemoryArrowStore):
    """Add same-episode video windows and optional CHW uint8 camera storage."""

    def __init__(self, *, keep_uint8_images: bool, **kwargs: Any) -> None:
        super().__init__(**kwargs)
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
        local_idx = max(0, min(local_idx, self._total_frames - 1))
        ep_idx = bisect.bisect_right(self._ep_to, local_idx)
        local_frame = local_idx - self._ep_from[ep_idx]
        end = local_frame + self._chunk_size + 1
        image_to_window = {"image": "vision_images"}
        if "wrist_image" in self._image_keys:
            image_to_window["wrist_image"] = "vision_wrist_images"

        if self._keep_uint8_images:
            images = self._episode_images[ep_idx]
            for key, window_key in image_to_window.items():
                item[window_key] = images[key][local_frame:end]
                item[key] = item[window_key][0]
            return item

        ep_ds = self._episode_datasets[ep_idx]
        future_frames = ep_ds.select_columns(list(image_to_window))[
            local_frame + 1 : end
        ]
        for image_key, window_key in image_to_window.items():
            frames = future_frames[image_key]
            if self._image_transforms is not None:
                frames = [self._image_transforms(frame) for frame in frames]
            item[window_key] = torch.stack([item[image_key], *frames])
        return item


class Cosmos3RollingLeRobotDataset(RollingLeRobotDataset):
    """Sample complete same-episode clips with one more frame than actions."""

    def __init__(self, *, keep_uint8_images: bool, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._keep_uint8_images = keep_uint8_images
        self._valid_physical_indices = []
        self._valid_physical_set = set()

    def archived_shard_info(self, path):
        """Count usable window starts when choosing shards for resume."""
        info = super().archived_shard_info(path)
        if info is not None:
            info["num_frames"] = max(
                0, info["num_frames"] - self.chunk_size * info["num_episodes"]
            )
        return info

    def _new_in_memory_store(self) -> InMemoryArrowStore:
        return Cosmos3InMemoryArrowStore(
            chunk_size=self._shard_cache_chunk_size,
            action_sequence_keys=self._shard_cache_action_keys,
            fps=self._shard_cache_fps,
            image_transforms=self.image_transforms,
            keep_uint8_images=self._keep_uint8_images,
        )

    def _update_window_sampling_bounds(self) -> None:
        # The parent calls this under the sampling lock after append or restore,
        # before it exposes the new bounds or evicts a shard.
        if self._sub_datasets:
            store = self._in_memory_shards[self._sub_datasets[-1]]
            base = self._cumulative_lengths[-2]
            self._index_complete_windows(
                [(base + store._ep_from[-1], base + store._ep_to[-1])]
            )
        super()._update_window_sampling_bounds()

        # Keep the latest writable shard until it has a complete clip.
        if self._sub_datasets and not self._valid_physical_indices:
            self._window_physical_start = self._cumulative_lengths[-2]

    def _index_complete_windows(self, episodes: list[tuple[int, int]]) -> None:
        """Restrict the newest episodes to complete action and video windows."""
        indices = self._valid_physical_indices
        suffix = bisect.bisect_left(indices, episodes[0][0])
        starts = []
        for first, end in episodes:
            stop = max(first, end - self.chunk_size)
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
        if physical_base == 0:
            self._valid_physical_indices.clear()
            self._valid_physical_set.clear()
        super()._append_valid_indices_for_store(store, physical_base)
        self._index_complete_windows(
            [
                (physical_base + start, physical_base + end)
                for start, end in zip(store._ep_from, store._ep_to, strict=True)
            ]
        )
