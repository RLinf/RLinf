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

"""Prepare expert-labeled LeRobot windows for native Cosmos3 supervision."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import torch

from rlinf.models.embodiment.cosmos3.action_codec import Cosmos3ActionCodec


def prepare_lerobot_sft_batch(
    batch: Mapping[str, Any], codec: Cosmos3ActionCodec, omni: torch.nn.Module
) -> dict[str, Any]:
    """Pack expert actions, camera frames and text for a policy training step."""
    from cosmos_framework.data.generator.action.action_processing import (
        pad_action_to_max_dim,
    )

    raw7 = batch["actions"].float()
    pad = batch["actions_is_pad"]
    # Episode padding can contain repeated actions or NaNs.
    raw10, normalized = codec.env_to_action(raw7.masked_fill(pad.unsqueeze(-1), 0))
    actions = pad_action_to_max_dim(normalized, int(omni.config.max_action_dim))
    actions = actions.masked_fill(pad.unsqueeze(-1), 0)

    data = _prepare_observations(batch, codec, omni, raw10, pad.cpu())
    data["action"] = [[sample.contiguous()] for sample in actions]
    return data


def _prepare_observations(
    batch: Mapping[str, Any],
    codec: Cosmos3ActionCodec,
    omni: torch.nn.Module,
    raw_actions: torch.Tensor,
    action_padding: torch.Tensor,
) -> dict[str, Any]:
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

    cfg = codec.model_cfg
    horizon = codec.action_horizon
    fps = int(cfg.get("fps", 20))
    if cfg.get("sft_objective", "joint") == "action_only":
        main, wrist = batch["image"], batch.get("wrist_image")
        frame_count = 1
    else:
        main = batch["vision_images"].flatten(0, 1)
        wrist = batch.get("vision_wrist_images")
        if wrist is not None:
            wrist = wrist.flatten(0, 1)
        frame_count = horizon + 1

    batch_size = len(raw_actions)
    video = codec.camera_frames(main, wrist, image_size=int(cfg.get("image_size", 256)))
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
        caption = codec.action_caption(
            task,
            video,
            resized["image_size"],
            fps_tensor,
            has_wrist=wrist is not None,
            idle_frames=idle,
        )
        if dropout_rate > 0 and random.random() < dropout_rate:
            caption = ""
        captions.append(caption)
    if frame_count > 1:
        # Future frames match the expert labels only when the expert acted throughout.
        joint = batch["expert_executed"].all(dim=1).tolist()
        videos = [
            video if use_joint else video[:, :1].contiguous()
            for video, use_joint in zip(videos, joint, strict=True)
        ]
    plan = build_sequence_plan_from_mode(
        mode=codec.action_mode, video_length=frame_count, action_length=horizon
    )
    tokens = omni.tokenize_text(
        captions,
        pad_token_id=-1,
        device="cpu",
        is_video=False,
        use_system_prompt=False,
    )
    tokens = tokens[:, :_MAX_NUM_TOKENS]
    return {
        omni.input_video_key: [[video] for video in videos],
        "text_token_ids": [
            [row[row != -1].to(dtype=torch.long).contiguous()] for row in tokens
        ],
        "image_size": torch.stack([resized["image_size"]] * batch_size),
        "sequence_plan": [
            replace(plan, condition_frame_indexes_action=torch.where(pad)[0].tolist())
            for pad in action_padding
        ],
        "mode": [codec.action_mode] * batch_size,
        "raw_action_dim": [torch.tensor(10, dtype=torch.long)] * batch_size,
        "conditioning_fps": [fps_tensor] * batch_size,
        "domain_id": [domain_id] * batch_size,
    }
