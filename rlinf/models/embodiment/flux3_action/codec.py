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

"""Flux Action observation and Libero end-effector action conversion."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class ActionSpec:
    """Layout of native commands and the environment commands they become."""

    raw_dim: int
    action_dim: int
    rotation: str
    gripper: str
    chunk: int
    fps: float

    @property
    def rotation_width(self) -> int:
        return {"none": 0, "axisangle": 3, "quat": 4, "rot6d": 6}[self.rotation]

    @classmethod
    def from_config(
        cls, native_config: Any, model_cfg: Mapping[str, Any]
    ) -> "ActionSpec":
        spec = cls(
            raw_dim=int(native_config.action_dim),
            action_dim=int(model_cfg.get("action_dim", 7)),
            rotation=str(model_cfg.get("rotation", "axisangle")),
            gripper=str(model_cfg.get("gripper", "pm1")),
            chunk=int(model_cfg.get("num_action_chunks", native_config.chunk_size)),
            fps=float(native_config.fps),
        )
        if spec.rotation not in ("none", "axisangle", "quat", "rot6d"):
            raise ValueError(
                "Flux3 rotation must be 'none', 'axisangle', 'quat' or 'rot6d', "
                f"got {spec.rotation!r}"
            )
        if spec.gripper not in ("pm1", "sigmoid", "binary"):
            raise ValueError(
                f"Flux3 gripper must be 'pm1', 'sigmoid' or 'binary', got {spec.gripper!r}"
            )
        if spec.rotation == "none":
            if spec.raw_dim != spec.action_dim:
                raise ValueError(
                    "Flux3 rotation='none' cannot change action width: expected "
                    f"raw_dim=action_dim, got {spec.raw_dim} and {spec.action_dim}"
                )
        else:
            expected = 4 + spec.rotation_width
            if spec.raw_dim != expected or spec.action_dim != 7:
                raise ValueError(
                    f"Flux3 {spec.rotation} Libero conversion expects raw_dim={expected} "
                    f"and action_dim=7, got {spec.raw_dim} and {spec.action_dim}. "
                    "Joint-space checkpoints require embodiment-specific SFT, not channel truncation."
                )
        if spec.chunk < 1 or not np.isfinite(spec.fps) or spec.fps <= 0:
            raise ValueError(
                f"Flux3 action chunk and fps must be positive, got {spec.chunk} and {spec.fps}"
            )
        return spec


def encode_prompts(prompts: list[str], width: int) -> torch.Tensor:
    """Encode UTF-8 instructions as fixed-width, sliceable trajectory tensors."""
    if width < 1:
        raise ValueError(f"Flux3 prompt_bytes must be positive, got {width}")
    encoded = torch.zeros((len(prompts), width), dtype=torch.uint8)
    for index, prompt in enumerate(prompts):
        data = prompt.encode("utf-8")
        if len(data) > width:
            raise ValueError(
                f"Flux3 prompt needs {len(data)} bytes, but prompt_bytes={width}"
            )
        encoded[index, : len(data)] = torch.tensor(list(data), dtype=torch.uint8)
    return encoded


def decode_prompts(encoded: torch.Tensor) -> list[str]:
    """Decode fixed-width instruction tensors saved in a trajectory."""
    if encoded.ndim != 2 or encoded.dtype != torch.uint8:
        raise ValueError(
            f"Flux3 prompts must be uint8 (B, bytes), got {encoded.dtype} {tuple(encoded.shape)}"
        )
    return [bytes(row[row != 0].cpu().tolist()).decode("utf-8") for row in encoded]


def _tasks(env_obs: Mapping[str, Any]) -> list[str]:
    for key in ("task_descriptions", "task", "language", "language_instruction"):
        value = env_obs.get(key)
        if value is not None:
            if isinstance(value, torch.Tensor):
                value = value.tolist()
            if isinstance(value, str):
                return [value]
            return [str(item) for item in value]
    raise ValueError("Flux3 env_obs has no task_descriptions/task/language instruction")


def _image_tensor(value: Any, source: str, batch_size: int) -> torch.Tensor:
    if isinstance(value, (list, tuple)):
        value = torch.stack([torch.as_tensor(item) for item in value])
    image = torch.as_tensor(value).detach().cpu()
    if image.ndim == 4:
        image = image[:, None]
    if image.ndim != 5 or image.shape[-1] != 3 or image.shape[0] != batch_size:
        raise ValueError(
            f"Flux3 camera {source!r} must be (B, H, W, 3) or (B, T, H, W, 3) "
            f"with B={batch_size}, got {tuple(image.shape)}"
        )
    if image.is_floating_point() and not torch.isfinite(image).all():
        raise ValueError(f"Flux3 camera {source!r} contains non-finite pixels")
    return image.clamp(0, 255).to(torch.uint8)


class Flux3ActionCodec:
    """Map explicit environment camera/state layouts to a native Flux Action batch."""

    def __init__(self, native_config: Any, model_cfg: Mapping[str, Any] | None = None):
        self.native_config = native_config
        self.model_cfg = model_cfg if model_cfg is not None else {}
        self.spec = ActionSpec.from_config(native_config, self.model_cfg)
        self.prompt_bytes = int(self.model_cfg.get("prompt_bytes", 512))
        self.state_input = str(self.model_cfg.get("state_input", "libero"))
        if self.state_input not in ("libero", "native"):
            raise ValueError(
                f"Flux3 state_input must be 'libero' or 'native', got {self.state_input!r}"
            )
        sources = self.model_cfg.get("camera_sources")
        if sources is None:
            sources = {
                1: ["main_images"],
                2: ["main_images", "wrist_images"],
            }.get(len(native_config.camera_keys))
        if sources is None or len(sources) != len(native_config.camera_keys):
            raise ValueError(
                "Flux3 camera_sources must name one env observation per native camera: "
                f"expected {len(native_config.camera_keys)}, got {sources}"
            )
        self.camera_sources = tuple(str(source) for source in sources)

    def native_state(self, state: Any) -> torch.Tensor:
        """Convert Libero ``xyz, axis-angle, gripper-qpos`` states without truncation."""
        value = torch.as_tensor(state).detach().cpu().float()
        if value.ndim not in (2, 3) or not torch.isfinite(value).all():
            raise ValueError(
                f"Flux3 state must be finite (B, S) or (B, T, S), got {tuple(value.shape)}"
            )
        if self.state_input == "native":
            if value.shape[-1] != self.spec.raw_dim:
                raise ValueError(
                    f"Flux3 native state width must be {self.spec.raw_dim}, got {value.shape[-1]}"
                )
            return value
        if value.shape[-1] != 8:
            raise ValueError(
                "Flux3 Libero state expects 8 channels (xyz, axis-angle, two gripper qpos), "
                f"got {value.shape[-1]}. Set state_input='native' only for checkpoint-native states."
            )
        rotation = value[..., 3:6].numpy()
        if self.spec.rotation == "rot6d":
            from scipy.spatial.transform import Rotation

            from rlinf.utils.rot6d import matrix_to_rot6d

            matrices = Rotation.from_rotvec(rotation.reshape(-1, 3)).as_matrix()
            converted = matrix_to_rot6d(matrices).reshape(*value.shape[:-1], 6)
        elif self.spec.rotation == "quat":
            from scipy.spatial.transform import Rotation

            converted = (
                Rotation.from_rotvec(rotation.reshape(-1, 3))
                .as_quat()
                .reshape(*value.shape[:-1], 4)
                .astype(np.float32)
            )
        elif self.spec.rotation == "axisangle":
            converted = rotation.astype(np.float32)
        else:
            raise ValueError(
                "Flux3 rotation='none' needs state_input='native'; an 8-D Libero state "
                "cannot be truncated to the native state layout"
            )
        width = value[..., 6] - value[..., 7]
        openness = (2.0 * width / 0.08 - 1.0).clamp(-1.0, 1.0)
        if self.spec.gripper == "sigmoid":
            probability = ((openness + 1.0) / 2.0).clamp(1e-4, 1.0 - 1e-4)
            gripper = torch.logit(probability)
        elif self.spec.gripper == "binary":
            gripper = (openness > 0).float()
        else:
            gripper = openness
        result = np.concatenate(
            [value[..., :3].numpy(), converted, gripper[..., None].numpy()], axis=-1
        ).astype(np.float32)
        if result.shape[-1] != self.spec.raw_dim:
            raise ValueError(
                f"Flux3 converted state width must be {self.spec.raw_dim}, got {result.shape[-1]}"
            )
        return torch.from_numpy(result)

    def encode(self, env_obs: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        """Encode environment observations into replayable image, prompt and state tensors."""
        tasks = _tasks(env_obs)
        state_value = env_obs.get("states", env_obs.get("state"))
        if state_value is None:
            raise ValueError("Flux3 env_obs requires states/state")
        state = self.native_state(state_value)
        if state.shape[0] != len(tasks):
            raise ValueError(
                f"Flux3 state batch must match {len(tasks)} prompts, got {state.shape[0]}"
            )
        cameras = []
        for source in self.camera_sources:
            if source not in env_obs:
                raise ValueError(f"Flux3 env_obs lacks configured camera {source!r}")
            cameras.append(_image_tensor(env_obs[source], source, len(tasks)))
        shapes = {tuple(camera.shape) for camera in cameras}
        if len(shapes) != 1:
            raise ValueError(f"Flux3 camera shapes must match, got {sorted(shapes)}")
        if self.native_config.inference_profile == "history":
            expected_t = self.native_config.n_obs_steps if state.ndim == 3 else 1
            if cameras[0].shape[1] != expected_t:
                raise ValueError(
                    f"Flux3 history images need T={expected_t} for state rank {state.ndim}, "
                    f"got T={cameras[0].shape[1]}"
                )
        elif cameras[0].shape[1] != 1 or state.ndim != 2:
            raise ValueError(
                "Flux3 default inference expects one frame and one state per environment, "
                f"got image T={cameras[0].shape[1]} and state shape {tuple(state.shape)}"
            )
        encoded = {
            "images": torch.stack(cameras, dim=1).contiguous(),
            "prompts": encode_prompts(tasks, self.prompt_bytes),
            "state": state,
        }
        if self.native_config.inference_profile == "history" and state.ndim == 3:
            if "command_history" not in env_obs:
                raise ValueError(
                    "Flux3 history observations with measured state history require command_history"
                )
            commands = (
                torch.as_tensor(env_obs["command_history"]).detach().cpu().float()
            )
            if commands.shape != state.shape or not torch.isfinite(commands).all():
                raise ValueError(
                    "Flux3 command_history must be finite and match the state history shape "
                    f"{tuple(state.shape)}, got {tuple(commands.shape)}"
                )
            encoded["command_history"] = commands
        return encoded

    def native_batch(
        self, encoded: Mapping[str, Any], device: torch.device | str | None = None
    ) -> dict[str, Any]:
        """Reconstruct the upstream batch from live or trajectory-saved observations."""
        images = encoded["images"]
        if images.ndim != 6 or images.shape[1] != len(self.native_config.camera_keys):
            raise ValueError(
                "Flux3 images must be (B, cameras, T, H, W, 3) with "
                f"cameras={len(self.native_config.camera_keys)}, got {tuple(images.shape)}"
            )
        batch: dict[str, Any] = {
            "task": decode_prompts(encoded["prompts"]),
            "state": encoded["state"],
        }
        for index, key in enumerate(self.native_config.camera_keys):
            batch[key] = images[:, index].permute(0, 1, 4, 2, 3).contiguous()
        if (
            self.native_config.inference_profile == "history"
            and "command_history" in encoded
        ):
            batch["command_history"] = encoded["command_history"]
        if device is not None:
            batch = {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()
            }
        return batch

    def replay_observations(
        self, native_batch: Mapping[str, Any], prompts: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Save the exact, possibly history-expanded native conditioning as CPU tensors."""
        images = torch.stack(
            [
                native_batch[key].permute(0, 1, 3, 4, 2)
                for key in self.native_config.camera_keys
            ],
            dim=1,
        ).cpu()
        result = {
            "images": images.contiguous(),
            "prompts": prompts.cpu(),
            "state": native_batch["state"].detach().cpu(),
        }
        if self.native_config.inference_profile == "history":
            result["command_history"] = native_batch["command_history"].detach().cpu()
        return result

    def actions_to_env(self, actions: Any) -> torch.Tensor:
        """Convert dataset-unit commands to fixed-length Libero delta actions."""
        array = torch.as_tensor(actions).detach().cpu().float().numpy()
        single = array.ndim == 2
        if single:
            array = array[None]
        expected = (self.spec.raw_dim,)
        if array.ndim != 3 or array.shape[2:] != expected or array.shape[1] < 1:
            raise ValueError(
                f"Flux3 actions must be (B, H, {self.spec.raw_dim}) or (H, {self.spec.raw_dim}), "
                f"got {tuple(array.shape)}"
            )
        if not np.isfinite(array).all():
            raise ValueError("Flux3 native action contains non-finite values")
        if self.spec.rotation == "none":
            converted = array
        else:
            from scipy.spatial.transform import Rotation

            rotation = array[..., 3:-1]
            flat = rotation.reshape(-1, self.spec.rotation_width)
            if self.spec.rotation == "rot6d":
                from rlinf.utils.rot6d import rot6d_to_matrix

                matrices = rot6d_to_matrix(flat)
                axisangle = Rotation.from_matrix(matrices).as_rotvec()
            elif self.spec.rotation == "quat":
                axisangle = Rotation.from_quat(flat).as_rotvec()
            else:
                axisangle = flat
            axisangle = axisangle.reshape(*array.shape[:2], 3).astype(np.float32)
            gripper = array[..., -1]
            if self.spec.gripper == "sigmoid":
                gripper = 2.0 / (1.0 + np.exp(-gripper)) - 1.0
            elif self.spec.gripper == "binary":
                gripper = np.where(gripper >= 0.5, 1.0, -1.0)
            converted = np.concatenate(
                [array[..., :3], axisangle, gripper[..., None]], axis=-1
            ).astype(np.float32)
        if converted.shape[1] < self.spec.chunk:
            padding = np.repeat(
                converted[:, -1:], self.spec.chunk - converted.shape[1], axis=1
            )
            converted = np.concatenate([converted, padding], axis=1)
        converted = converted[:, : self.spec.chunk]
        if not np.isfinite(converted).all():
            raise ValueError("Flux3 environment action contains non-finite values")
        result = torch.from_numpy(np.ascontiguousarray(converted)).float()
        return result[0] if single else result
