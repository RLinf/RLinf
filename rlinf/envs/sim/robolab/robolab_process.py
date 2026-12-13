# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ray actor that owns the RoboLab Isaac Sim runtime."""

from __future__ import annotations

import os
from importlib import import_module
from typing import Any
from uuid import uuid4

import numpy as np
import ray
import torch

from rlinf.utils.logging import get_logger


@ray.remote(
    num_cpus=1, num_gpus=0, max_concurrency=1, max_restarts=0, max_task_retries=0
)
class RoboLabProcess:
    """Own one RoboLab Isaac application in a synchronous Ray actor."""

    def __init__(self, robolab_dir: str, settings: dict):
        # Isaac's async engine patches asyncio.BaseEventLoop. A Ray worker that
        # has uvloop installed hands Isaac that loop, which has neither
        # _check_closed nor _ready, and the Kit extension then fails to start.
        import asyncio

        asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())
        asyncio.set_event_loop(asyncio.new_event_loop())
        # RoboLab resolves assets relative to its source checkout. Change the
        # actor's private working directory before importing RoboLab or Isaac.
        os.chdir(robolab_dir)
        import cv2  # noqa: F401 -- RoboLab imports OpenCV before Isaac Lab.
        from isaaclab.app import AppLauncher

        self.logger = get_logger()
        self.app = None
        self.env = None
        self._closed = False
        self.episode_open = False
        try:
            self.app = AppLauncher(
                headless=True,
                enable_cameras=True,
                device=settings.get("device", "cuda:0"),
                renderer=settings.get("renderer", "realtime"),
                kit_args=settings.get("kit_args", ""),
            ).app
            self._init_env(settings)
        except BaseException:
            self.close()
            raise

    def _prepare_scene_and_extensions(
        self, settings: dict, env_options: dict
    ) -> tuple[Any, dict[str, type]]:
        extensions = settings.get("extensions", {})
        native_steps = settings.get("native_episode_steps")
        if not extensions and native_steps is None:
            return self.task, {}

        from robolab.core.environments.config import parse_env_cfg

        # Match the defaults create_env passes when given a task name.
        env_cfg = parse_env_cfg(
            self.task,
            **env_options,
            env_spacing=None,
            eye=None,
            lookat=None,
            use_fabric=True,
        )
        classes = {}
        for name, path in extensions.items():
            module, cls_name = path.split(":")
            cls = getattr(import_module(module), cls_name)
            if not callable(cls):
                raise TypeError(
                    f"Expected a callable extension at {path}, found {cls!r}"
                )
            if (configure := getattr(cls, "configure", None)) is not None:
                configure(env_cfg, settings)
            classes[name] = cls

        if native_steps is not None:
            # Isaac rounds up, so keep the quotient away from the next step.
            step_dt = env_cfg.sim.dt * env_cfg.decimation
            env_cfg.episode_length_s = (native_steps - 0.5) * step_dt
        return env_cfg, classes

    def _init_env(self, settings: dict) -> None:
        import omni.kit.app
        import omni.timeline
        import robolab.constants
        from openpi_client import image_tools
        from robolab.constants import set_output_dir
        from robolab.core.environments.runtime import create_env, end_episode
        from robolab.core.logging.results import get_current_subtask_info
        from robolab.core.task.instruction import instruction_text
        from robolab.registrations.droid.auto_env_registrations_jointpos import (
            auto_register_droid_envs,
        )

        self._image_tools = image_tools
        self._end_episode = end_episode
        self._get_current_subtask_info = get_current_subtask_info
        self.enable_subtask = bool(settings.get("enable_subtask", True))
        robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = self.enable_subtask
        self.task = settings["task"]
        auto_register_droid_envs(task=self.task)
        set_output_dir(settings["output_dir"])
        env_options = {
            "device": settings.get("device", "cuda:0"),
            "seed": settings["seed"],
            "num_envs": settings["num_envs"],
        }
        scene, classes = self._prepare_scene_and_extensions(settings, env_options)
        self.env, env_cfg = create_env(
            scene,
            **env_options,
            instruction_type=settings.get("instruction_type"),
            policy="rlinf",
            renderer=settings.get("renderer", "realtime"),
            rendering_mode=settings.get("rendering_mode"),
        )
        self.extensions = {name: cls(self.env) for name, cls in classes.items()}
        self.prompt = instruction_text(env_cfg.instruction)
        self.timeline = omni.timeline.get_timeline_interface()
        self.kit_app = omni.kit.app.get_app()
        self.num_envs = settings["num_envs"]
        self.max_steps = settings["max_episode_steps"]
        self.session_id = uuid4().hex
        self.slot_episodes = np.full(self.num_envs, -1, dtype=np.int64)
        self.auto_reset = bool(settings.get("auto_reset", False))
        self.steps = np.zeros(self.num_envs, dtype=np.int32)
        self.finished = np.zeros(self.num_envs, dtype=bool)
        self.success = np.zeros(self.num_envs, dtype=np.float32)
        self.score = np.zeros(self.num_envs, dtype=np.float32)
        self.episode_indices = np.arange(self.num_envs, dtype=np.int64)
        self.last_obs = None
        self.run_index = -1
        self.episode_open = False

    def ready(self) -> dict:
        """Return metadata after Isaac and the RoboLab environment are ready."""
        return {
            "task_descriptions": [self.prompt] * self.num_envs,
            "max_episode_length": int(self.env.max_episode_length),
            "extensions": {
                name: getattr(ext, "version", None)
                for name, ext in self.extensions.items()
            },
            "action_bounds": {
                "low": np.asarray(self.env.single_action_space.low),
                "high": np.asarray(self.env.single_action_space.high),
            },
        }

    def _finish_episode(self) -> None:
        if self.episode_open:
            self._end_episode(self.env)
            self.episode_open = False

    def _reset_selected(self, env_ids: list[int]):
        """Finalize open recordings and reset selected slots via ``env.reset``."""
        ids = torch.as_tensor(env_ids, device=self.env.device, dtype=torch.long)
        if not ids.numel():
            return self.last_obs
        id_list = ids.tolist()
        if self.env.recorder_manager is not None:
            self.env.recorder_manager.export_episodes(env_ids=id_list)
        self.env._frozen_envs[ids] = False
        self.env._pre_step_frozen[ids] = False
        for env_id in id_list:
            self.env._env_results.pop(env_id, None)
            self.env._env_term_step.pop(env_id, None)
        has_stepped = self.env._has_stepped
        self.env._has_stepped = False
        try:
            self.last_obs, _ = self.env.reset(env_ids=ids)
        finally:
            self.env._has_stepped = has_stepped
        if self.env.recorder_manager is not None:
            for env_id in id_list:
                self.episode_indices[env_id] += self.num_envs
                self.env.recorder_manager.set_episode_index(
                    int(self.episode_indices[env_id]), env_ids=[env_id]
                )
        indices = ids.cpu().numpy()
        self.slot_episodes[indices] += 1
        self.steps[indices] = 0
        self.finished[indices] = False
        self.success[indices] = 0
        self.score[indices] = 0
        return self.last_obs

    def _pack_obs(
        self,
        raw,
        slot_overrides: dict[int, dict[str, np.ndarray]] | None = None,
    ) -> dict:
        active_mask = np.zeros(self.num_envs, dtype=bool)
        active_mask[self.env.active_env_ids] = True
        active_mask &= ~self.finished
        images = raw["image_obs"]
        proprio = raw["proprio_obs"]
        main_images = images["over_shoulder_left_camera"].detach().cpu().numpy()
        wrist_images = images["wrist_cam"].detach().cpu().numpy()
        arm_joint_pos = proprio["arm_joint_pos"].detach().cpu().numpy()
        gripper_pos = proprio["gripper_pos"].detach().cpu().numpy()
        if slot_overrides:
            main_images = main_images.copy()
            wrist_images = wrist_images.copy()
            arm_joint_pos = arm_joint_pos.copy()
            gripper_pos = gripper_pos.copy()
            for env_id, slot in slot_overrides.items():
                main_images[env_id] = slot["main_image"]
                wrist_images[env_id] = slot["wrist_image"]
                arm_joint_pos[env_id] = slot["arm_joint_pos"]
                gripper_pos[env_id] = slot["gripper_pos"]
        return {
            "main_images": np.stack(
                [
                    self._image_tools.resize_with_pad(image, 224, 224)
                    for image in main_images
                ]
            ),
            "wrist_images": np.stack(
                [
                    self._image_tools.resize_with_pad(image, 224, 224)
                    for image in wrist_images
                ]
            ),
            "states": np.concatenate(
                [arm_joint_pos, gripper_pos],
                axis=-1,
            ).astype(np.float32),
            "task_descriptions": [self.prompt] * self.num_envs,
            "active_mask": active_mask,
        }

    @staticmethod
    def _snapshot_slot_obs(raw, env_id: int) -> dict[str, np.ndarray]:
        images = raw["image_obs"]
        proprio = raw["proprio_obs"]
        return {
            "main_image": images["over_shoulder_left_camera"][env_id]
            .detach()
            .cpu()
            .numpy()
            .copy(),
            "wrist_image": images["wrist_cam"][env_id].detach().cpu().numpy().copy(),
            "arm_joint_pos": proprio["arm_joint_pos"][env_id]
            .detach()
            .cpu()
            .numpy()
            .copy(),
            "gripper_pos": proprio["gripper_pos"][env_id].detach().cpu().numpy().copy(),
        }

    def reset(self, seed: int | None = None, env_ids: list[int] | None = None) -> dict:
        """Reset all or selected environment slots."""
        if env_ids is None:
            self._finish_episode()
            self.env.reset_eval_state()
            # RoboLab's evaluator resets twice before taking the first action.
            self.last_obs, _ = self.env.reset(seed=seed)
            self.last_obs, _ = self.env.reset()
            self.run_index += 1
            self.slot_episodes += 1
            self.episode_indices[:] = np.arange(self.num_envs)
            if self.env.recorder_manager is not None:
                self.env.recorder_manager.set_hdf5_file(f"run_{self.run_index}.hdf5")
                for env_id in range(self.num_envs):
                    self.env.recorder_manager.set_episode_index(
                        env_id, env_ids=[env_id]
                    )
            self.episode_open = True
            self.steps[:] = 0
            self.finished[:] = False
            self.success[:] = 0
            self.score[:] = 0
        else:
            if self.last_obs is None:
                raise RuntimeError(
                    "Reset the full RoboLab batch before a partial reset"
                )
            self._reset_selected(env_ids)
        return self._pack_obs(self.last_obs)

    def chunk_step(self, actions: np.ndarray, collect_frames: bool = False) -> dict:
        """Execute one action chunk and return RLinf-compatible arrays.

        ``collect_frames`` keeps the main camera after every sim step so the
        video wrapper can show the motion, not only the chunk's last image.
        """
        horizon = actions.shape[1]
        rewards = np.zeros((self.num_envs, horizon), dtype=np.float32)
        terminations = np.zeros((self.num_envs, horizon), dtype=bool)
        truncations = np.zeros((self.num_envs, horizon), dtype=bool)
        executed_steps = np.zeros(self.num_envs, dtype=np.int32)
        newly_finished = np.zeros(self.num_envs, dtype=bool)
        terminal_slots: dict[int, dict[str, np.ndarray]] = {}
        frames: list[np.ndarray] = []
        for index in range(horizon):
            if self.finished.all():
                break
            while not self.timeline.is_playing():
                self.kit_app.update()
            active = ~self.finished
            action = torch.as_tensor(actions[:, index], device=self.env.device)
            action[~torch.as_tensor(active, device=self.env.device)] = 0
            self.last_obs, _, _, _, _ = self.env.step(action)
            if collect_frames:
                frames.append(self._main_frame(self.last_obs))
            self.steps[active] += 1
            executed_steps[active] += 1
            for env_id, result in enumerate(self.env.get_env_results()):
                if self.finished[env_id]:
                    continue
                native_success = result["success"]
                if native_success is None and (
                    self.max_steps is None or self.steps[env_id] < self.max_steps
                ):
                    continue
                self.finished[env_id] = True
                # Freeze RLinf-timed-out slots so later sub-steps do not step or
                # record them while other slots remain active.
                self.env._frozen_envs[env_id] = True
                newly_finished[env_id] = True
                if self.auto_reset:
                    terminal_slots[env_id] = self._snapshot_slot_obs(
                        self.last_obs, env_id
                    )
                self.success[env_id] = float(native_success is True)
                if self.enable_subtask:
                    subtask_info = self._get_current_subtask_info(
                        self.env, env_id=env_id
                    )
                    if subtask_info is None or subtask_info.get("score") is None:
                        raise RuntimeError(
                            f"Expected a subtask score for {self.task}, env "
                            f"{env_id}, but received {subtask_info}"
                        )
                    self.score[env_id] = (
                        1.0 if native_success is True else float(subtask_info["score"])
                    )
                rewards[env_id, index] = self.success[env_id]
                terminations[env_id, index] = bool(native_success is True)
                truncations[env_id, index] = not terminations[env_id, index]

        did_auto_reset = self.auto_reset and bool(newly_finished.any())
        final_observation = (
            self._pack_obs(self.last_obs, slot_overrides=terminal_slots)
            if did_auto_reset
            else None
        )
        episode = {
            "success_once": self.success.copy(),
            "return": self.success.copy(),
            "episode_len": self.steps.astype(np.float32),
            "reward": self.success / np.maximum(self.steps, 1),
        }
        if self.enable_subtask:
            episode["score"] = self.score.copy()
        if did_auto_reset:
            rewards[newly_finished, :] = 0.0
            rewards[newly_finished, -1] = self.success[newly_finished]
            terminations[newly_finished, :] = False
            truncations[newly_finished, :] = False
            terminations[newly_finished, -1] = self.success[newly_finished].astype(bool)
            truncations[newly_finished, -1] = ~self.success[newly_finished].astype(bool)
            self._reset_selected(np.flatnonzero(newly_finished).tolist())
        elif self.finished.all():
            self._finish_episode()
        return {
            "observation": self._pack_obs(self.last_obs),
            "final_observation": final_observation,
            "final_mask": newly_finished if did_auto_reset else None,
            "executed_steps": executed_steps,
            "rewards": rewards,
            "terminations": terminations,
            "truncations": truncations,
            "episode": episode,
            "frames": np.stack(frames) if frames else None,
        }

    def _main_frame(self, raw) -> np.ndarray:
        """Resize the third-person camera to the video frame size."""
        images = raw["image_obs"]["over_shoulder_left_camera"].detach().cpu().numpy()
        return np.stack(
            [self._image_tools.resize_with_pad(image, 224, 224) for image in images]
        )

    def render_camera(self, camera_name: str, env_id: int) -> np.ndarray:
        """Return one native camera frame without stepping."""
        if self.last_obs is None:
            raise RuntimeError("Reset RoboLab before reading a camera")
        return self.last_obs["image_obs"][camera_name][env_id].detach().cpu().numpy()

    def call_extension(
        self,
        name: str,
        method: str,
        kwargs: dict[str, Any] | None = None,
        *,
        env_id: int = 0,
    ) -> Any:
        """Run an extension method in the actor with the current slot state."""
        if method.startswith("_"):
            raise ValueError(f"Expected a public extension method, found {method!r}")
        target = getattr(self.extensions[name], method)
        episode_index = int(self.slot_episodes[env_id])
        context = {
            "env_id": env_id,
            "episode_index": episode_index,
            "episode_id": (
                f"{self.session_id}:{env_id}:{episode_index}"
                if episode_index >= 0
                else None
            ),
            "control_steps": int(self.steps[env_id]),
            "task_status": self.get_status()[env_id],
        }
        return target(context=context, **(kwargs or {}))

    def get_status(self) -> list[dict[str, Any]]:
        """Return native and RLinf termination status for every slot."""
        statuses = []
        for env_id, result in enumerate(self.env.get_env_results()):
            native_success = result["success"]
            statuses.append(
                {
                    "steps": int(result["step"])
                    if native_success is not None
                    else int(self.env.episode_length_buf[env_id].item()),
                    "step_limit": int(self.env.max_episode_length),
                    "success": native_success,
                    "terminated": bool(self.finished[env_id] and self.success[env_id]),
                    "truncated": bool(
                        self.finished[env_id] and not self.success[env_id]
                    ),
                }
            )
        return statuses

    def close(self) -> None:
        """Close recording, the environment, and the Isaac application."""
        if self._closed:
            return
        self._closed = True
        if self.env is not None:
            try:
                self._finish_episode()
                self.env.close()
            except Exception:
                self.logger.exception("Failed to close the RoboLab environment")
            finally:
                self.env = None
        if self.app is not None:
            try:
                self.app.close()
            finally:
                self.app = None
