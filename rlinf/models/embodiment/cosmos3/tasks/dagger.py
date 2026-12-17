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
from typing import Any

import torch

from rlinf.models.embodiment.cosmos3.action_codec import Cosmos3ActionCodec


def prepare_lerobot_sft_batch(
    batch: Mapping[str, Any], codec: Cosmos3ActionCodec, omni: torch.nn.Module
) -> dict[str, Any]:
    """Pack complete LeRobot windows with one expert action per frame transition."""
    from cosmos_framework.data.generator.action.action_processing import (
        pad_action_to_max_dim,
    )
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
        VideoResize,
        build_sequence_plan_from_mode,
    )
    from cosmos_framework.data.generator.augmentors.text_tokenizer import (
        _MAX_NUM_TOKENS,
    )
    from cosmos_framework.model.generator.reasoner.qwen3_vl.utils import (
        tokenize_caption,
    )

    cfg = codec.model_cfg
    raw_actions, normalized = codec.env_to_action(batch["actions"].float())
    actions = pad_action_to_max_dim(normalized, int(omni.config.max_action_dim))
    batch_size, horizon, raw_dim = raw_actions.shape
    frame_count = horizon + 1
    fps = int(cfg.get("fps", 20))

    main = batch["vision_images"].flatten(0, 1)
    wrist = batch.get("vision_wrist_images")
    if wrist is not None:
        wrist = wrist.flatten(0, 1)
    video = codec.camera_frames(main, wrist, image_size=int(cfg.get("image_size", 256)))
    resized = VideoResize()({"video": video}, cfg.get("resolution"))
    videos = (
        resized["video"]
        .unflatten(0, (batch_size, frame_count))
        .transpose(1, 2)
        .contiguous()
    )
    fps_tensor = torch.tensor(fps, dtype=torch.long)
    domain_id = torch.tensor(get_domain_id(cfg.get("domain_name", "libero")))
    spec = build_action_spec(Pos(), Rot("rot6d"), Gripper())
    dropout_rate = float(cfg.get("sft_cfg_dropout_rate", 0.1))
    text_token_ids = []
    for task, video, action in zip(
        batch["task"], videos, raw_actions.cpu(), strict=True
    ):
        idle = compute_idle_frames(
            action,
            spec,
            eps_t=5e-3 / fps,
            eps_r=math.radians(1.5) / fps,
            joint_threshold=5e-3 / fps,
        )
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
        tokens = tokenize_caption(caption, omni.vlm_tokenizer)
        text_token_ids.append(
            [torch.tensor(tokens[:_MAX_NUM_TOKENS], dtype=torch.long)]
        )

    # Future frames match the expert labels only when the expert acted throughout.
    joint = batch["expert_executed"].all(dim=1).tolist()
    plan = build_sequence_plan_from_mode(
        mode=codec.action_mode, video_length=frame_count, action_length=horizon
    )
    return {
        "action": [[action] for action in actions],
        omni.input_video_key: [
            [video if use_joint else video[:, :1].contiguous()]
            for video, use_joint in zip(videos, joint, strict=True)
        ],
        "text_token_ids": text_token_ids,
        "image_size": torch.stack([resized["image_size"]] * batch_size),
        "sequence_plan": [plan] * batch_size,
        "mode": [codec.action_mode] * batch_size,
        "raw_action_dim": [torch.tensor(raw_dim)] * batch_size,
        "conditioning_fps": [fps_tensor] * batch_size,
        "domain_id": [domain_id] * batch_size,
    }
