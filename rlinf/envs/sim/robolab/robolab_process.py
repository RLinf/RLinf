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

import fcntl
import math
import os
import tempfile
from collections.abc import Sequence
from typing import Any

import numpy as np
import ray
import torch
import torch.nn.functional as F

from rlinf.utils.logging import get_logger


def _resize_with_pad_gpu(
    images: torch.Tensor, height: int = 224, width: int = 224
) -> np.ndarray:
    """Resize and zero-pad an NHWC uint8 CUDA batch on GPU before host copy."""
    batch, cur_h, cur_w, channels = images.shape
    if cur_h == height and cur_w == width:
        return images.detach().cpu().numpy()
    ratio = max(cur_w / width, cur_h / height)
    resized_h = int(cur_h / ratio)
    resized_w = int(cur_w / ratio)
    nchw = images.permute(0, 3, 1, 2).float()
    resized = (
        F.interpolate(
            nchw,
            size=(resized_h, resized_w),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        .round()
        .clamp(0.0, 255.0)
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
    )
    out = torch.zeros(
        (batch, height, width, channels), dtype=torch.uint8, device=images.device
    )
    pad_h0 = (height - resized_h) // 2
    pad_w0 = (width - resized_w) // 2
    out[:, pad_h0 : pad_h0 + resized_h, pad_w0 : pad_w0 + resized_w, :] = resized
    return out.cpu().numpy()


def resolve_task_settings(settings: dict) -> tuple[list[str], list[int] | None, int]:
    """Validate and resolve RoboLab task names, optional slot counts, and group size."""
    raw_tasks = settings.get("tasks")
    if raw_tasks is not None:
        if isinstance(raw_tasks, (str, bytes)) or not isinstance(raw_tasks, Sequence):
            raise ValueError(
                f"Expected init_params.tasks to be a sequence of task names, found {raw_tasks!r}"
            )
        tasks = [str(task) for task in raw_tasks]
        if not tasks:
            raise ValueError("Expected non-empty init_params.tasks, found empty list")
    else:
        task = settings.get("task")
        if not task:
            raise ValueError("Expected init_params.task or init_params.tasks to be set")
        tasks = [str(task)]

    num_envs = int(settings["num_envs"])
    group_size = int(settings.get("group_size", 1))
    if num_envs <= 0:
        raise ValueError(f"Expected num_envs > 0, found {num_envs}")
    if group_size <= 0:
        raise ValueError(f"Expected group_size > 0, found {group_size}")
    if num_envs % group_size != 0:
        raise ValueError(
            f"Expected num_envs ({num_envs}) to be divisible by group_size ({group_size})"
        )

    raw_counts = settings.get("task_slot_counts")
    slot_counts: list[int] | None = None
    if raw_counts is not None:
        if isinstance(raw_counts, (str, bytes)) or not isinstance(raw_counts, Sequence):
            raise ValueError(
                f"Expected init_params.task_slot_counts to be a sequence of ints, found {raw_counts!r}"
            )
        slot_counts = [int(count) for count in raw_counts]
        if len(slot_counts) != len(tasks):
            raise ValueError(
                f"Expected task_slot_counts length {len(tasks)} to match tasks, found {len(slot_counts)}"
            )
        if any(count <= 0 for count in slot_counts):
            raise ValueError(f"Expected all task_slot_counts > 0, found {slot_counts}")
        if sum(slot_counts) != num_envs:
            raise ValueError(
                f"Expected sum(task_slot_counts) == num_envs ({num_envs}), "
                f"found {sum(slot_counts)} ({slot_counts})"
            )
        if any(count % group_size != 0 for count in slot_counts):
            raise ValueError(
                f"Expected every task_slot_count to be a multiple of group_size ({group_size}), "
                f"found {slot_counts}"
            )
    elif len(tasks) > 1:
        num_groups = num_envs // group_size
        if num_groups < len(tasks):
            raise ValueError(
                f"Expected at least {len(tasks)} groups (num_envs // group_size) for "
                f"{len(tasks)} tasks, found {num_groups} (num_envs={num_envs}, group_size={group_size})"
            )
    return tasks, slot_counts, group_size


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
        try:
            lock_path = os.path.join(
                tempfile.gettempdir(), "rlinf_robolab_kit_init.lock"
            )
            with open(lock_path, "w") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    self.app = AppLauncher(
                        headless=True,
                        enable_cameras=True,
                        device=settings.get("device", "cuda:0"),
                        renderer=settings.get("renderer", "realtime"),
                        kit_args=settings.get("kit_args", ""),
                    ).app
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            self._init_env(settings)
        except BaseException:
            self.close()
            raise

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
        self.render_on_visual_request = bool(
            settings.get("render_on_visual_request", True)
        )
        self.record_hdf5 = bool(settings.get("record_hdf5", False))
        self.slim_physx = bool(settings.get("slim_physx", True))
        self.drop_unused_sensors = bool(settings.get("drop_unused_sensors", True))
        self.gpu_resize = bool(settings.get("gpu_resize", True))
        robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = self.enable_subtask
        self.tasks, slot_counts, group_size = resolve_task_settings(settings)
        self.task = self.tasks[0]
        unique_tasks = list(dict.fromkeys(self.tasks))
        auto_register_droid_envs(
            task=unique_tasks if len(unique_tasks) > 1 else unique_tasks[0]
        )
        set_output_dir(settings["output_dir"])
        scene_arg = (
            self.tasks if len(self.tasks) > 1 or slot_counts is not None else self.task
        )
        self.env, env_cfg = create_env(
            scene_arg,
            device=settings.get("device", "cuda:0"),
            seed=settings["seed"],
            num_envs=settings["num_envs"],
            instruction_type=settings.get("instruction_type"),
            policy="rlinf",
            renderer=settings.get("renderer", "realtime"),
            rendering_mode=settings.get("rendering_mode"),
            render_on_visual_request=self.render_on_visual_request,
            record_hdf5=self.record_hdf5,
            slim_physx=self.slim_physx,
            drop_unused_sensors=self.drop_unused_sensors,
            slot_counts=slot_counts,
            group_size=group_size,
        )
        self.num_envs = settings["num_envs"]
        slot_instructions = getattr(env_cfg, "slot_instructions", None)
        if slot_instructions is not None:
            self.prompts = [instruction_text(instr) for instr in slot_instructions]
        else:
            self.prompts = [instruction_text(env_cfg.instruction)] * self.num_envs
        self.prompt = self.prompts[0]
        self.slot_task_names = list(
            getattr(env_cfg, "slot_task_names", None) or ([self.task] * self.num_envs)
        )
        slot_ep_len_s = getattr(env_cfg, "slot_episode_length_s", None)
        if slot_ep_len_s is not None:
            self.slot_step_limits = [
                int(math.ceil(float(length_s) / float(self.env.step_dt)))
                for length_s in slot_ep_len_s
            ]
        else:
            self.slot_step_limits = [int(self.env.max_episode_length)] * self.num_envs
        self.timeline = omni.timeline.get_timeline_interface()
        self.kit_app = omni.kit.app.get_app()
        self.max_steps = settings["max_episode_steps"]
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
            "task_descriptions": list(self.prompts),
            "slot_task_names": list(self.slot_task_names),
            "max_episode_length": int(self.env.max_episode_length),
            "action_bounds": {
                "low": np.asarray(self.env.single_action_space.low),
                "high": np.asarray(self.env.single_action_space.high),
            },
        }

    def _finish_episode(self) -> None:
        if getattr(self, "episode_open", False):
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
        arm_joint_pos = proprio["arm_joint_pos"].detach().cpu().numpy()
        gripper_pos = proprio["gripper_pos"].detach().cpu().numpy()
        if self.gpu_resize:
            main_resized = _resize_with_pad_gpu(
                images["over_shoulder_left_camera"], 224, 224
            )
            wrist_resized = _resize_with_pad_gpu(images["wrist_cam"], 224, 224)
            if slot_overrides:
                main_resized = main_resized.copy()
                wrist_resized = wrist_resized.copy()
                arm_joint_pos = arm_joint_pos.copy()
                gripper_pos = gripper_pos.copy()
                for env_id, slot in slot_overrides.items():
                    main_resized[env_id] = slot["main_image"]
                    wrist_resized[env_id] = slot["wrist_image"]
                    arm_joint_pos[env_id] = slot["arm_joint_pos"]
                    gripper_pos[env_id] = slot["gripper_pos"]
        else:
            main_images = images["over_shoulder_left_camera"].detach().cpu().numpy()
            wrist_images = images["wrist_cam"].detach().cpu().numpy()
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
            main_resized = np.stack(
                [
                    self._image_tools.resize_with_pad(image, 224, 224)
                    for image in main_images
                ]
            )
            wrist_resized = np.stack(
                [
                    self._image_tools.resize_with_pad(image, 224, 224)
                    for image in wrist_images
                ]
            )
        return {
            "main_images": main_resized,
            "wrist_images": wrist_resized,
            "states": np.concatenate(
                [arm_joint_pos, gripper_pos],
                axis=-1,
            ).astype(np.float32),
            "task_descriptions": list(self.prompts),
            "active_mask": active_mask,
        }

    def _snapshot_slot_obs(self, raw, env_id: int) -> dict[str, np.ndarray]:
        images = raw["image_obs"]
        proprio = raw["proprio_obs"]
        if self.gpu_resize:
            main_img = _resize_with_pad_gpu(
                images["over_shoulder_left_camera"][env_id : env_id + 1], 224, 224
            )[0]
            wrist_img = _resize_with_pad_gpu(
                images["wrist_cam"][env_id : env_id + 1], 224, 224
            )[0]
        else:
            main_img = (
                images["over_shoulder_left_camera"][env_id]
                .detach()
                .cpu()
                .numpy()
                .copy()
            )
            wrist_img = images["wrist_cam"][env_id].detach().cpu().numpy().copy()
        return {
            "main_image": main_img,
            "wrist_image": wrist_img,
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
            # RoboLab's evaluator resets twice before taking the first action;
            # skip discarded render and observation computation on the first reset.
            self.env.reset(seed=seed, compute_obs=False)
            self.last_obs, _ = self.env.reset()
            self.run_index += 1
            self.episode_indices[:] = np.arange(self.num_envs)
            if self.record_hdf5 and self.env.recorder_manager is not None:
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
        actions_t = torch.tensor(actions, dtype=torch.float32, device=self.env.device)
        defer_render = self.render_on_visual_request and not collect_frames
        for index in range(horizon):
            if self.finished.all():
                break
            while not self.timeline.is_playing():
                self.kit_app.update()
            active = ~self.finished
            action = actions_t[:, index]
            if not active.all():
                action = action.clone()
                action[~torch.as_tensor(active, device=self.env.device)] = 0
            if defer_render:
                self.last_obs, _, _, _, _ = self.env.step(
                    action, render=False, compute_obs=False
                )
            else:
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
                if self.auto_reset and not defer_render:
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
                            f"Expected a subtask score for {self.slot_task_names[env_id]}, env "
                            f"{env_id}, but received {subtask_info}"
                        )
                    self.score[env_id] = (
                        1.0 if native_success is True else float(subtask_info["score"])
                    )
                rewards[env_id, index] = self.success[env_id]
                terminations[env_id, index] = bool(native_success is True)
                truncations[env_id, index] = not terminations[env_id, index]

        did_auto_reset = self.auto_reset and bool(newly_finished.any())
        # Under deferred rendering, render once at chunk end instead of forcing
        # an RTX pass on every substep where any slot finishes mid-chunk.
        if defer_render:
            self.last_obs = self.env.render_visual_observation(compute_obs=True)

        final_observation = (
            self._pack_obs(
                self.last_obs,
                slot_overrides=terminal_slots if terminal_slots else None,
            )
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

    def get_status(self) -> list[dict[str, Any]]:
        """Return native and RLinf termination status for every slot."""
        statuses = []
        for env_id, result in enumerate(self.env.get_env_results()):
            native_success = result["success"]
            statuses.append(
                {
                    "task_name": self.slot_task_names[env_id],
                    "steps": int(result["step"])
                    if native_success is not None
                    else int(self.env.episode_length_buf[env_id].item()),
                    "step_limit": self.slot_step_limits[env_id],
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
