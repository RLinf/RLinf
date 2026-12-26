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
"""Policy transforms for dual-arm TCP rot6d SFT and evaluation.

state = [L_grip, R_grip, L_xyz(3), L_rot6d(6), R_xyz(3), R_rot6d(6)].
actions[:20] = per-arm [xyz(3), rot6d(6), grip(1)] (training layout).
"""

import dataclasses

import einops
import numpy as np

from rlinf.models.embodiment.openpi.modules import model as _model
from rlinf.models.embodiment.openpi.transforms import core as transforms

_STATE_SLICE_DIM = 20
_CAMERA_NAMES = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


def _rearrange_state(state: np.ndarray) -> np.ndarray:
    # RealWorldEnv._wrap_obs concatenates the env state dict in alphabetical
    # key order, so the rot6d env emits [L_grip, R_grip, L_xyz, L_rot6d,
    # R_xyz, R_rot6d] (gripper_position < tcp_pose_rot6d). Reorder to
    # training-time [L_xyz, L_rot6d, L_grip, R_xyz, R_rot6d, R_grip] so
    # RigidBodyDeltaActions sees state and actions in identical slot order.
    # The slice is a compatibility guard for old 68-D backfilled datasets.
    s = np.asarray(state)[..., :_STATE_SLICE_DIM]
    return np.concatenate(
        [s[..., 2:11], s[..., 0:1], s[..., 11:20], s[..., 1:2]], axis=-1
    )


def _extract_extra_views(data: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return the two extra views in the environment's sorted camera order."""
    stacked = data.get("observation/extra_view_image")
    if stacked is not None:
        extra = np.asarray(stacked)
        return _parse_image(extra[0]), _parse_image(extra[1])
    return (
        _parse_image(data["observation/extra_view_image-0"]),
        _parse_image(data["observation/extra_view_image-1"]),
    )


@dataclasses.dataclass(frozen=True)
class DualArmTcpRot6dInputs(transforms.DataTransformFn):
    """Feed dual-arm TCP rot6d observations into pi0 / pi05."""

    action_dim: int | None = None
    model_type: _model.ModelType = _model.ModelType.PI0
    main_image_key: str = "left_wrist_0_rgb"
    pad_in_input: bool = True

    def __post_init__(self) -> None:
        if self.main_image_key not in _CAMERA_NAMES:
            raise ValueError(
                f"Expected main_image_key in {_CAMERA_NAMES}, "
                f"got {self.main_image_key!r}."
            )
        if self.pad_in_input and self.action_dim is None:
            raise ValueError("action_dim is required when pad_in_input is True.")

    def __call__(self, data: dict) -> dict:
        state = _rearrange_state(data["observation/state"])
        if self.pad_in_input:
            state = transforms.pad_to_dim(state, self.action_dim)

        # Collection stores the main camera separately and sorts the other names.
        extra_names = [key for key in _CAMERA_NAMES if key != self.main_image_key]
        images = {self.main_image_key: _parse_image(data["observation/image"])}
        images.update(zip(extra_names, _extract_extra_views(data), strict=True))

        inputs = {
            "state": state,
            "image": {key: images[key] for key in _CAMERA_NAMES},
            "image_mask": dict.fromkeys(_CAMERA_NAMES, np.True_),
        }

        if "actions" in data:
            actions = np.asarray(data["actions"])
            if self.pad_in_input:
                actions = transforms.pad_to_dim(actions, self.action_dim)
            inputs["actions"] = actions

        if "prompt" in data:
            prompt = data["prompt"]
            if isinstance(prompt, bytes):
                prompt = prompt.decode("utf-8")
            inputs["prompt"] = prompt

        return inputs


@dataclasses.dataclass(frozen=True)
class DualArmTcpRot6dOutputs(transforms.DataTransformFn):
    """Recover 20-d rot6d action from padded model output."""

    output_action_dim: int = 20

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, : self.output_action_dim])}
