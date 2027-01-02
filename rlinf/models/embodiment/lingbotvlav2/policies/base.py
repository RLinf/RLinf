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

"""Robot config schema and generic observation/action I/O adapter for LingBot-VLA 2.0."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
import yaml
from omegaconf import DictConfig, OmegaConf


@dataclass(frozen=True)
class RobotConfigSchema:
    """Normalized column, slice, and camera layout parsed from a V2 robot YAML."""

    state_column: str
    min_state_dim: int
    action_column: str
    decoded_action_dim: int
    camera_columns: tuple[str, ...]
    state_slices: Mapping[str, tuple[tuple[int, int], ...]]
    action_slices: Mapping[str, tuple[tuple[int, int], ...]]

    @classmethod
    def from_yaml(cls, path: str | Path) -> RobotConfigSchema:
        """Parse a LingBot-VLA 2.0 robot config YAML into a :class:`RobotConfigSchema`."""
        robot_cfg = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8"))
        state_cols: set[str] = set()
        min_state_dim = 0
        state_slices: dict[str, tuple[tuple[int, int], ...]] = {}
        for entry in robot_cfg.get("states", ()):
            if isinstance(entry, str):
                state_cols.add(entry)
                continue
            feature, spec = next(iter(entry.items()))
            origin = spec.get("origin_keys")
            if isinstance(origin, str):
                state_cols.add(origin)
                continue
            bounds_list: list[tuple[int, int]] = []
            for item in origin:
                for column, bounds in item.items():
                    state_cols.add(str(column))
                    start = int(bounds["start"])
                    end = int(bounds["end"])
                    min_state_dim = max(min_state_dim, end)
                    bounds_list.append((start, end))
            state_slices[str(feature)] = tuple(bounds_list)
        if len(state_cols) != 1:
            raise ValueError(
                f"Expected one raw state column in {path}, got {sorted(state_cols)}."
            )

        action_cols: set[str] = set()
        decoded_action_dim = 0
        action_slices: dict[str, tuple[tuple[int, int], ...]] = {}
        for entry in robot_cfg.get("actions", ()):
            if isinstance(entry, str):
                action_cols.add(entry)
                continue
            feature, spec = next(iter(entry.items()))
            origin = spec.get("origin_keys")
            if isinstance(origin, str):
                action_cols.add(origin)
                continue
            bounds_list = []
            for item in origin:
                for column, bounds in item.items():
                    action_cols.add(str(column))
                    start = int(bounds["start"])
                    end = int(bounds["end"])
                    decoded_action_dim = max(decoded_action_dim, end)
                    bounds_list.append((start, end))
            action_slices[str(feature)] = tuple(bounds_list)
        if len(action_cols) != 1 or decoded_action_dim <= 0:
            raise ValueError(
                f"Expected one positive-width raw action column in {path}, "
                f"got {sorted(action_cols)} (width={decoded_action_dim})."
            )

        cameras: list[str] = []
        for entry in robot_cfg.get("images", ()):
            if isinstance(entry, str):
                cameras.append(entry)
            else:
                spec = next(iter(entry.values()))
                cameras.append(str(spec["origin_keys"]))
        if not cameras:
            raise ValueError(f"Expected at least one camera column in {path}.")

        return cls(
            state_column=next(iter(state_cols)),
            min_state_dim=min_state_dim,
            action_column=next(iter(action_cols)),
            decoded_action_dim=decoded_action_dim,
            camera_columns=tuple(cameras),
            state_slices=state_slices,
            action_slices=action_slices,
        )

    @classmethod
    def from_transform(
        cls, transform: Any, *, fallback_action_dim: int = 0
    ) -> RobotConfigSchema:
        """Derive a :class:`RobotConfigSchema` from an initialized ``FeatureTransform``."""
        state_cols = list(transform.org_features["states"])
        action_cols = list(transform.org_features["actions"])
        if len(state_cols) != 1:
            raise ValueError(
                f"Expected one raw states column in transform, got {state_cols}."
            )
        if len(action_cols) != 1:
            raise ValueError(
                f"Expected one raw actions column in transform, got {action_cols}."
            )
        key_mapping = transform.key_mapping
        cameras = tuple(
            str(key_mapping[img]["origin_keys"]) if img in key_mapping else str(img)
            for img in transform.images
        )
        if not cameras:
            raise ValueError("Expected at least one image feature in transform.images.")

        min_state_dim = 0
        state_slices: dict[str, tuple[tuple[int, int], ...]] = {}
        decoded_action_dim = 0
        action_slices: dict[str, tuple[tuple[int, int], ...]] = {}
        for target_key, spec in key_mapping.items():
            origin = spec.get("origin_keys")
            if not isinstance(origin, Mapping):
                continue
            bounds_list: list[tuple[int, int]] = []
            for info in origin.values():
                if isinstance(info, Mapping) and "start" in info and "end" in info:
                    start = int(info["start"])
                    end = int(info["end"])
                    bounds_list.append((start, end))
            if not bounds_list:
                continue
            max_end = max(end for _, end in bounds_list)
            if str(target_key).startswith("observation.state."):
                min_state_dim = max(min_state_dim, max_end)
                state_slices[str(target_key)] = tuple(bounds_list)
            elif str(target_key).startswith("action."):
                decoded_action_dim = max(decoded_action_dim, max_end)
                action_slices[str(target_key)] = tuple(bounds_list)

        if decoded_action_dim <= 0:
            decoded_action_dim = int(fallback_action_dim)

        return cls(
            state_column=str(state_cols[0]),
            min_state_dim=min_state_dim,
            action_column=str(action_cols[0]),
            decoded_action_dim=decoded_action_dim,
            camera_columns=cameras,
            state_slices=state_slices,
            action_slices=action_slices,
        )

    def extract_action_feature(
        self, actions: np.ndarray | torch.Tensor, feature: str
    ) -> np.ndarray | torch.Tensor:
        """Concatenate the slices mapped to ``feature`` along the last axis."""
        if feature not in self.action_slices:
            raise KeyError(
                f"Action feature {feature!r} not in {sorted(self.action_slices)}."
            )
        parts = [actions[..., start:end] for start, end in self.action_slices[feature]]
        if isinstance(actions, torch.Tensor):
            return torch.cat(parts, dim=-1)
        return np.concatenate(parts, axis=-1)


class RobotIOAdapter(Protocol):
    """Translates RLinf ``env_obs`` and decoded V2 actions for a robot family."""

    schema: RobotConfigSchema
    decoded_action_dim: int
    env_action_dim: int
    camera_names: tuple[str, ...] | None

    def build_raw_samples(self, env_obs: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Convert batched ``env_obs`` into per-sample raw dicts for ``FeatureTransform.apply``."""

    def format_env_action(self, decoded_actions: torch.Tensor) -> torch.Tensor:
        """Format decoded ``[batch, horizon, decoded_action_dim]`` actions for the environment."""

    def pack_named_frames(self, frames: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        """Pack single-env ``{camera_name: HWC_frame}`` in the layout ``RealWorldEnv`` emits."""


def resolve_extra_view_order(
    num_cameras: int, camera_names: Sequence[str] | None
) -> tuple[tuple[str, ...] | None, tuple[int, ...]]:
    """Map configured ``camera_names`` onto ``RealWorldEnv``'s sorted ``extra_view_images`` slots."""
    if num_cameras < 1:
        raise ValueError(f"Expected num_cameras >= 1, got {num_cameras}.")
    if camera_names is None:
        return None, tuple(range(num_cameras - 1))
    names = tuple(str(name) for name in camera_names)
    if len(names) != num_cameras:
        raise ValueError(
            f"Expected {num_cameras} camera_names matching robot_config_path, "
            f"got {list(names)}."
        )
    if len(set(names)) != len(names):
        raise ValueError(f"camera_names must be unique, got {list(names)}.")
    extra = names[1:]
    sorted_extra = sorted(extra)
    return names, tuple(sorted_extra.index(name) for name in extra)


class GenericRobotIOAdapter:
    """Default robot-agnostic I/O adapter driven solely by ``RobotConfigSchema``."""

    def __init__(
        self,
        schema: RobotConfigSchema,
        *,
        env_action_dim: int,
        image_size: int,
        camera_names: Sequence[str] | None = None,
    ) -> None:
        self.schema = schema
        self.decoded_action_dim = int(schema.decoded_action_dim)
        self.env_action_dim = int(env_action_dim)
        self.image_size = int(image_size)
        if (
            self.decoded_action_dim > 0
            and self.decoded_action_dim != self.env_action_dim
        ):
            raise ValueError(
                f"Generic V2 I/O adapter expects action_dim ({self.env_action_dim}) "
                f"to match robot_config_path decoded action width "
                f"({self.decoded_action_dim}); set lingbotvlav2.io_adapter for "
                "robots requiring custom state/action translation."
            )
        self.camera_names, self._extra_view_order = resolve_extra_view_order(
            len(schema.camera_columns), camera_names
        )

    def pack_named_frames(self, frames: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        """Pack single-env ``{camera_name: HWC_frame}`` matching ``RealWorldEnv._wrap_obs``."""
        names = (
            self.camera_names
            if self.camera_names is not None
            else self.schema.camera_columns
        )
        missing = [name for name in names if name not in frames]
        if missing:
            raise KeyError(
                f"Missing camera frames {missing}; available={sorted(frames)}."
            )
        main = torch.as_tensor(np.asarray(frames[names[0]]))[None]
        packed: dict[str, torch.Tensor] = {"main_images": main}
        if len(names) > 1:
            extra_order = (
                sorted(names[1:]) if self.camera_names is not None else list(names[1:])
            )
            packed["extra_view_images"] = torch.as_tensor(
                np.stack([np.asarray(frames[name]) for name in extra_order], axis=0)
            )[None]
        return packed

    def _translate_states(self, states: torch.Tensor) -> torch.Tensor:
        min_dim = max(1, self.schema.min_state_dim)
        if states.ndim != 2 or states.shape[-1] < min_dim:
            raise ValueError(
                f"Expected states [batch, >= {min_dim}], got {tuple(states.shape)}."
            )
        return states

    def _extract_camera_frames(
        self, env_obs: Mapping[str, Any], batch_size: int
    ) -> list[tuple[Any, ...]]:
        main_images = env_obs["main_images"]
        if len(main_images) != batch_size:
            raise ValueError(
                f"Expected {batch_size} main_images, got {len(main_images)}."
            )
        num_extra = len(self.schema.camera_columns) - 1
        if num_extra == 0:
            return [(main_images[idx],) for idx in range(batch_size)]

        # Simulators emit wrist_images in canonical camera order; RealWorldEnv
        # emits extra_view_images sorted alphabetically by camera name.
        use_wrist = env_obs.get("wrist_images") is not None
        extra_views = (
            env_obs["wrist_images"] if use_wrist else env_obs.get("extra_view_images")
        )
        if (
            extra_views is None
            or extra_views.ndim != 5
            or len(extra_views) != batch_size
            or extra_views.shape[1] != num_extra
        ):
            raise ValueError(
                f"Expected {num_extra} extra camera view(s) in wrist_images or "
                "extra_view_images, got "
                f"{None if extra_views is None else tuple(extra_views.shape)}."
            )
        order = tuple(range(num_extra)) if use_wrist else self._extra_view_order
        return [
            (main_images[idx], *(extra_views[idx, slot] for slot in order))
            for idx in range(batch_size)
        ]

    def build_raw_samples(self, env_obs: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Build per-sample raw dicts matching ``FeatureTransform``'s expected keys."""
        from torchvision.transforms.v2 import Resize

        states = self._translate_states(torch.as_tensor(env_obs["states"]))
        batch_size = len(states)
        per_sample_frames = self._extract_camera_frames(env_obs, batch_size)
        resize = Resize((self.image_size, self.image_size))
        samples: list[dict[str, Any]] = []
        for index in range(batch_size):
            raw: dict[str, Any] = {
                "task": env_obs["task_descriptions"][index],
                self.schema.state_column: states[index].detach().float().cpu(),
            }
            for column, frame in zip(
                self.schema.camera_columns, per_sample_frames[index], strict=True
            ):
                tensor_frame = torch.as_tensor(frame).detach().cpu()
                if tensor_frame.ndim != 3 or tensor_frame.shape[-1] != 3:
                    raise ValueError(
                        f"Expected HWC RGB image for {column!r}, "
                        f"got {tuple(tensor_frame.shape)}."
                    )
                raw[column] = resize(tensor_frame.permute(2, 0, 1).float())
            samples.append(raw)
        return samples

    def format_env_action(self, decoded_actions: torch.Tensor) -> torch.Tensor:
        """Validate decoded action width and return physical environment actions."""
        if decoded_actions.shape[-1] != self.env_action_dim:
            raise ValueError(
                f"Expected decoded action width {self.env_action_dim}, "
                f"got {tuple(decoded_actions.shape)}."
            )
        return decoded_actions


def build_robot_io_adapter(
    config: DictConfig,
    *,
    schema: RobotConfigSchema,
    image_size: int,
) -> RobotIOAdapter:
    """Instantiate the configured :class:`RobotIOAdapter` for ``config``."""
    from rlinf.models.embodiment.lingbotvlav2.policies.r2_policy import (
        R2RobotIOAdapter,
    )

    vla_cfg = config.get("lingbotvlav2") or {}
    adapter_name = str(
        OmegaConf.select(config, "lingbotvlav2.io_adapter", default="generic")
        or "generic"
    ).lower()
    raw_cameras = OmegaConf.select(config, "lingbotvlav2.camera_names", default=None)
    camera_names = None if raw_cameras is None else [str(c) for c in raw_cameras]
    env_action_dim = int(config.action_dim)

    if adapter_name == "generic":
        return GenericRobotIOAdapter(
            schema,
            env_action_dim=env_action_dim,
            image_size=image_size,
            camera_names=camera_names,
        )
    if adapter_name == "r2":
        raw_arms = vla_cfg.get("active_arms", ("left", "right"))
        active_arms = tuple(str(side) for side in raw_arms)
        end_effector_type = str(vla_cfg.get("end_effector_type", "gripper"))
        enable_base = bool(vla_cfg.get("enable_base", True))
        return R2RobotIOAdapter(
            schema,
            env_action_dim=env_action_dim,
            image_size=image_size,
            camera_names=camera_names,
            active_arms=active_arms,
            end_effector_type=end_effector_type,
            enable_base=enable_base,
        )
    raise ValueError(
        f"Unknown lingbotvlav2.io_adapter {adapter_name!r}; expected 'generic' or 'r2'."
    )
