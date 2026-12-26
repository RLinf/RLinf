# Copyright 2025 The RLinf Authors.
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
import dataclasses

import einops
import numpy as np

from rlinf.models.embodiment.openpi.modules import model as _model
from rlinf.models.embodiment.openpi.transforms import core as transforms


def make_maniskill_example() -> dict:
    """Creates a random input example for the ManiSkill policy."""
    return {
        "observation/state": np.random.rand(7),
        "observation/image": np.random.randint(256, size=(3, 480, 640), dtype=np.uint8),
        "prompt": "do something",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class ManiSkillInputs(transforms.DataTransformFn):
    """
    This class is used to convert inputs to the model to the expected format. It is used for both training and inference.

    For your own dataset, you can copy this class and modify the keys based on the comments below to pipe
    the correct elements of your dataset into the model.
    """

    # Determines which model will be used.
    # Do not change this for your own dataset.
    model_type: _model.ModelType
    use_wrist_image: bool = False
    default_prompt: str | None = None

    def __call__(self, data: dict) -> dict:
        """

        print(f"data={data.keys()}") # data=dict_keys(['observation/image', 'observation/state', 'prompt'])

        Return values:
        inputs: dict, keys=['state', 'image', 'image_mask', 'prompt']
            state: torch.shape=8, float32
            image:dict[str, torch.Tensor]
                base_0_rgb: torch.shape=(480, 640, 3), uint8
                ...
            ...
        """

        base_image = _parse_image(data["observation/image"])
        wrist_image = (
            _parse_image(data["observation/wrist_image"])
            if self.use_wrist_image and data.get("observation/wrist_image") is not None
            else np.zeros_like(base_image)
        )
        has_wrist_image = (
            self.use_wrist_image and data.get("observation/wrist_image") is not None
        )

        # Create inputs dict. Do not change the keys in the dict below.
        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                # Pad any non-existent images with zero-arrays of the appropriate shape.
                "right_wrist_0_rgb": np.zeros_like(base_image),
                # Pad any non-existent images with zero-arrays of the appropriate shape.
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_ if has_wrist_image else np.False_,
                "right_wrist_0_rgb": np.False_,
            },
        }

        # Pad actions to the model action dimension. Keep this for your own dataset.
        # Actions are only available during training.
        if "actions" in data:
            inputs["actions"] = data["actions"]

        # Pass the prompt (aka language instruction) to the model.
        # Keep this for your own dataset (but modify the key if the instruction is not
        # stored in "prompt"; the output dict always needs to have the key "prompt").
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        elif "task" in data:
            inputs["prompt"] = data["task"]
        elif self.default_prompt is not None:
            inputs["prompt"] = self.default_prompt

        return inputs


@dataclasses.dataclass(frozen=True)
class ManiSkillOutputs(transforms.DataTransformFn):
    """
    This class is used to convert outputs from the model back the the dataset specific format. It is
    used for inference only.

    For your own dataset, you can copy this class and modify the action dimension based on the comments below.
    """

    output_action_dim: int = 7

    def __call__(self, data: dict) -> dict:
        # Only return the first N actions -- since we padded actions above to fit the model action
        # dimension, we need to now parse out the correct number of actions in the return dict.
        # For Libero, we only return the first 7 actions (since the rest is padding).
        # For your own dataset, replace `7` with the action dimension of your dataset.
        return {"actions": np.asarray(data["actions"][:, : self.output_action_dim])}


@dataclasses.dataclass(frozen=True)
class ManiSkillEEFInputs(ManiSkillInputs):
    """Canonicalize raw EEF state/action rotations before pi05 normalization."""

    def __call__(self, data: dict) -> dict:
        import torch

        from rlinf.utils.rot6d import canonicalize_rot6d

        inputs = super().__call__(data)
        for key in ("state", "actions"):
            if key not in inputs:
                continue
            value = np.asarray(inputs[key], dtype=np.float32).copy()
            if value.shape[-1] != 10 or not np.isfinite(value).all():
                raise ValueError(
                    f"Expected finite 10-D EEF rot6d {key}, got {value.shape}."
                )
            value[..., 3:9] = canonicalize_rot6d(
                torch.from_numpy(value[..., 3:9])
            ).numpy()
            inputs[key] = value
        return inputs


@dataclasses.dataclass(frozen=True)
class ManiSkillEEFRot6dOutputs(transforms.DataTransformFn):
    """Decode delta-rotation columns to normalized pd_ee_delta_pose commands.

    Translation and gripper already use controller coordinates. The installed
    ManiSkill controller scales root-aligned XYZ Euler angles by rot_lower.
    """

    def __call__(self, data: dict) -> dict:
        import torch

        from rlinf.models.embodiment.maniskill_eef import decode_eef_actions

        action = np.asarray(data["actions"], dtype=np.float32)[..., :10]
        return {"actions": decode_eef_actions(torch.from_numpy(action.copy())).numpy()}
