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

import ctypes
import functools
import json
import os
from typing import Optional, Union

import gymnasium as gym
import numpy as np
import torch
import torch.multiprocessing as mp
from omegaconf import OmegaConf
from PIL import Image

from rlinf.envs.process import ProcessConfig
from rlinf.envs.utils import (
    center_crop_image,
    list_of_dict_to_dict_of_list,
    partition_success_seeds,
    resolve_skip_intermediate_renders,
    scatter_at_last_valid_step,
    valid_action_mask_from_counts,
)

__all__ = ["RoboTwinEnv"]

# RoboTwin creates its cameras with a 0.1 m near plane. SAPIEN 3.0.1 clips
# everything closer, which hides the gripper fingers from the wrist cameras the
# released checkpoints were trained with.
DEFAULT_CAMERA_NEAR = 0.01
# Task argument that carries the near plane to RoboTwin's Camera.
CAMERA_NEAR_ARG = "camera_near"


class _NearPlaneScene:
    """Forward a SAPIEN scene, creating every camera with a fixed near plane."""

    def __init__(self, scene, near: float) -> None:
        self._scene = scene
        self._near = near

    def add_camera(self, *args, **kwargs):
        kwargs["near"] = self._near
        return self._scene.add_camera(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._scene, name)


def install_camera_near_plane(camera_cls: type) -> None:
    """Let each RoboTwin task choose the near plane of its cameras.

    RoboTwin builds a new ``Camera`` from the task arguments every time it sets
    up a task, which happens on every reset. After this call, a ``camera_near``
    task argument sets the near plane of every camera that ``Camera`` creates;
    ``None`` or no argument keeps RoboTwin's own value. The value travels with
    each task, so tasks in one process can use different values. The class is
    changed in memory, so the RoboTwin checkout stays untouched, and installing
    the hook again has no further effect.

    Args:
        camera_cls: RoboTwin's ``envs.camera.Camera`` class.
    """
    if getattr(camera_cls, "_rlinf_camera_near_installed", False):
        return
    init = camera_cls.__init__
    load_camera = camera_cls.load_camera

    @functools.wraps(init)
    def init_with_near(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self._rlinf_camera_near = kwargs.get(CAMERA_NEAR_ARG)

    @functools.wraps(load_camera)
    def load_camera_with_near(self, scene, *args, **kwargs):
        near = getattr(self, "_rlinf_camera_near", None)
        if near is not None:
            scene = _NearPlaneScene(scene, near)
        return load_camera(self, scene, *args, **kwargs)

    camera_cls.__init__ = init_with_near
    camera_cls.load_camera = load_camera_with_near
    camera_cls._rlinf_camera_near_installed = True


def install_software_shader_fallback(sapien_render_module) -> None:
    """Redirect SAPIEN ray tracing to rasterization on software Vulkan.

    RoboTwin unconditionally calls ``sapien.render.set_camera_shader_dir("rt")``
    during scene setup. Software Vulkan ICDs such as Mesa lavapipe do not
    expose ray-tracing extensions and segfault inside ``svulkan2`` when ``"rt"``
    is active. The hook stays in memory so the RoboTwin checkout remains
    untouched and is idempotent across repeated calls.

    Args:
        sapien_render_module: SAPIEN's ``sapien.render`` module.
    """
    if getattr(sapien_render_module, "_rlinf_software_shader_installed", False):
        return
    set_camera_shader_dir = sapien_render_module.set_camera_shader_dir

    @functools.wraps(set_camera_shader_dir)
    def set_camera_shader_dir_safe(shader_dir: str, *args, **kwargs):
        if shader_dir == "rt":
            shader_dir = "default"
        return set_camera_shader_dir(shader_dir, *args, **kwargs)

    sapien_render_module.set_camera_shader_dir = set_camera_shader_dir_safe
    sapien_render_module._rlinf_software_shader_installed = True


class RoboTwinEnv(gym.Env):
    def __init__(
        self,
        cfg,
        num_envs,
        seed_offset,
        total_num_processes,
        worker_info,
        record_metrics=True,
    ):
        env_seed = cfg.seed
        self.seed = env_seed + seed_offset
        self.base_seed = env_seed
        self.num_envs = num_envs
        self.seed_offset = seed_offset
        self.total_num_processes = total_num_processes
        self.worker_info = worker_info
        self.auto_reset = cfg.auto_reset
        self.use_rel_reward = cfg.use_rel_reward
        self.ignore_terminations = cfg.ignore_terminations

        self.group_size = cfg.group_size
        self.num_group = self.num_envs // self.group_size
        self.use_fixed_reset_state_ids = cfg.use_fixed_reset_state_ids
        self.use_custom_reward = cfg.use_custom_reward

        self.video_cfg = cfg.video_cfg

        self.cfg = cfg
        self.record_metrics = record_metrics
        self.skip_intermediate_renders = resolve_skip_intermediate_renders(cfg)
        self._is_start = True
        self._reset_count = 0

        self.task_name = cfg.task_config.task_name

        self.center_crop = cfg.get("center_crop", False)
        self._init_reset_state_ids()

        self._init_env()

        self.prev_step_reward = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        if self.record_metrics:
            self._init_metrics()
            self._elapsed_steps = torch.zeros(
                self.num_envs, dtype=torch.long, device=self.device
            )

    def _init_env(self):
        mp.set_start_method("spawn", force=True)
        os.environ["ASSETS_PATH"] = self.cfg.assets_path
        _, total_local_workers = ProcessConfig.local_worker_layout(
            self.num_envs,
            seed_offset=self.seed_offset,
            total_num_processes=self.total_num_processes,
            worker_info=self.worker_info,
        )
        applied = ProcessConfig.apply_software_render_env(
            "vulkan",
            total_local_workers=total_local_workers,
        )
        vulkan_icd = (
            applied.get("VK_ICD_FILENAMES")
            or os.environ.get("VK_ICD_FILENAMES")
            or os.environ.get("VK_DRIVER_FILES")
            or ""
        )
        if "lvp_icd" in vulkan_icd:
            import sapien.render as sapien_render

            install_software_shader_fallback(sapien_render)

        from envs.camera import Camera
        from robotwin.envs.vector_env import VectorEnv

        install_camera_near_plane(Camera)
        # RoboTwin hands the task arguments to every Camera it builds.
        task_config = OmegaConf.to_container(self.cfg.task_config, resolve=True)
        task_config[CAMERA_NEAR_ARG] = self.cfg.get("camera_near", DEFAULT_CAMERA_NEAR)

        env_seeds = self.reset_state_ids.tolist()

        self.venv = VectorEnv(
            task_config=task_config,
            n_envs=self.num_envs,
            env_seeds=env_seeds,
        )

    @property
    def device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def elapsed_steps(self):
        return self._elapsed_steps

    @property
    def is_start(self):
        return self._is_start

    @is_start.setter
    def is_start(self, value):
        self._is_start = value

    def _init_metrics(self):
        self.success_once = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self.fail_once = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self.returns = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float32
        )

    def _reset_metrics(self, env_idx=None):
        if env_idx is not None:
            mask = torch.zeros(self.num_envs, dtype=bool, device=self.device)
            mask[env_idx] = True
            self.prev_step_reward[mask] = 0.0
            if self.record_metrics:
                self.success_once[mask] = False
                self.fail_once[mask] = False
                self.returns[mask] = 0
                self._elapsed_steps[env_idx] = 0
        else:
            self.prev_step_reward[:] = 0
            if self.record_metrics:
                self.success_once[:] = False
                self.fail_once[:] = False
                self.returns[:] = 0.0
                self._elapsed_steps[:] = 0

    def _record_metrics(self, step_reward, infos):
        episode_info = {}
        self.returns += step_reward
        if "success" in infos:
            if isinstance(infos["success"], list):
                infos["success"] = torch.as_tensor(
                    np.array(infos["success"]).reshape(-1), device=self.device
                )
            self.success_once = self.success_once | infos["success"]
            episode_info["success_once"] = self.success_once.clone()
        episode_info["return"] = self.returns.clone()
        episode_info["episode_len"] = self.elapsed_steps.clone()
        episode_info["reward"] = episode_info["return"] / episode_info["episode_len"]
        infos["episode"] = episode_info
        return infos

    def center_and_crop(self, image, center_crop=False):
        image = np.array(image)

        image = Image.fromarray(image).convert("RGB")
        if center_crop:
            image = center_crop_image(image)
        return np.array(image)

    def _extract_obs_image(self, raw_obs):
        batch_images = []
        batch_wrist_images = []
        batch_states = []
        batch_instructions = []
        for obs in raw_obs:
            batch_images.append(
                self.center_and_crop(obs["full_image"], center_crop=self.center_crop)
            )
            wrist_images = []
            if "left_wrist_image" in obs and obs["left_wrist_image"] is not None:
                wrist_images.append(
                    self.center_and_crop(
                        obs["left_wrist_image"], center_crop=self.center_crop
                    )
                )
            if "right_wrist_image" in obs and obs["right_wrist_image"] is not None:
                wrist_images.append(
                    self.center_and_crop(
                        obs["right_wrist_image"], center_crop=self.center_crop
                    )
                )
            if len(wrist_images) > 0:
                batch_wrist_images.append(
                    torch.stack([torch.from_numpy(img) for img in wrist_images])
                )
            batch_states.append(obs["state"])
            batch_instructions.append(obs["instruction"])

        batch_images = torch.stack([torch.from_numpy(img) for img in batch_images])
        if len(batch_wrist_images) > 0:
            batch_wrist_images = torch.stack(batch_wrist_images)
        else:
            batch_wrist_images = None
        batch_states = torch.stack([torch.from_numpy(state) for state in batch_states])

        extracted_obs = {
            "main_images": batch_images,
            "wrist_images": batch_wrist_images,
            "states": batch_states,
            "task_descriptions": batch_instructions,
        }

        return extracted_obs

    def _calc_step_reward(self, terminations):
        reward = self.cfg.reward_coef * terminations

        reward_diff = reward - self.prev_step_reward
        self.prev_step_reward = reward

        if self.use_rel_reward:
            return reward_diff
        else:
            return reward

    def _cal_chunk_rewards(
        self, step_reward, chunk_step, terminations, executed_action_count=None
    ):
        terminal_rewards = torch.where(
            terminations.to(device=self.device, dtype=torch.bool),
            step_reward.to(device=self.device, dtype=torch.float32),
            torch.zeros(self.num_envs, device=self.device, dtype=torch.float32),
        )
        return scatter_at_last_valid_step(
            terminal_rewards, chunk_step, counts=executed_action_count
        )

    def reset(
        self,
        env_idx: Optional[Union[int, list[int]]] = None,
        env_seeds=None,
    ):
        if self._is_start:
            self._is_start = False

        env_seeds = self.reset_state_ids.tolist() if env_seeds is None else env_seeds

        self.venv.reset(env_idx=env_idx, env_seeds=env_seeds)
        raw_obs = self.venv.get_obs()
        infos = {}

        self._reset_metrics(env_idx)

        extracted_obs = self._extract_obs_image(raw_obs)

        self._reset_count += 1
        trim_interval = self.cfg.get("malloc_trim_reset_interval", 0)
        if trim_interval > 0 and self._reset_count % trim_interval == 0:
            ctypes.CDLL("libc.so.6").malloc_trim(0)

        return extracted_obs, infos

    def step(
        self, actions: Union[torch.Tensor, np.ndarray, dict] = None, auto_reset=True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        if actions is None:
            assert self._is_start, "Actions must be provided after the first reset."

        if isinstance(actions, torch.Tensor):
            actions = actions.cpu().numpy()
        elif isinstance(actions, dict):
            actions = actions.get("actions", actions)

        # [n_envs, horizon, action_dim]
        if len(actions.shape) == 2:
            # [n_envs, action_dim] -> [n_envs, 1, action_dim]
            actions = actions[:, None, :]

        raw_obs, step_reward, terminations, truncations, info_list = self.venv.step(
            actions
        )
        extracted_obs = self._extract_obs_image(raw_obs)
        infos = list_of_dict_to_dict_of_list(info_list)

        if isinstance(terminations, list):
            terminations = torch.as_tensor(
                np.array(terminations).reshape(-1),
                dtype=torch.bool,
                device=self.device,
            )
        else:
            terminations = torch.as_tensor(
                terminations, dtype=torch.bool, device=self.device
            ).reshape(-1)
        if isinstance(truncations, list):
            truncations = torch.as_tensor(
                np.array(truncations).reshape(-1),
                dtype=torch.bool,
                device=self.device,
            )
        else:
            truncations = torch.as_tensor(
                truncations, dtype=torch.bool, device=self.device
            ).reshape(-1)

        if self.use_custom_reward:
            step_reward = self._calc_step_reward(terminations)
        elif isinstance(step_reward, list):
            step_reward = torch.as_tensor(
                np.array(step_reward, dtype=np.float32).reshape(-1),
                device=self.device,
            )
        else:
            step_reward = torch.as_tensor(
                step_reward, dtype=torch.float32, device=self.device
            ).reshape(-1)

        self._elapsed_steps += actions.shape[1]
        truncated = self._elapsed_steps >= self.cfg.max_episode_steps
        if truncated.any():
            truncations = torch.logical_or(truncated, truncations)

        infos = self._record_metrics(step_reward, infos)

        if self.ignore_terminations:
            terminations[:] = False
            if self.record_metrics:
                if "success" in infos:
                    infos["episode"]["success_at_end"] = infos["success"].clone()

        dones = torch.logical_or(terminations, truncations)

        _auto_reset = auto_reset and self.auto_reset
        if dones.any() and _auto_reset:
            extracted_obs, infos = self._handle_auto_reset(dones, extracted_obs, infos)

        return extracted_obs, step_reward, terminations, truncations, infos

    def chunk_step(self, chunk_actions):
        if isinstance(chunk_actions, torch.Tensor):
            chunk_actions = chunk_actions.cpu().numpy()

        # chunk_actions: [num_envs, chunk_step, action_dim]
        chunk_step = chunk_actions.shape[1]
        obs_list = []
        infos_list = []

        if not self.skip_intermediate_renders:
            raw_obs_list, step_reward, terminations, truncations, info_list = (
                self.venv.step_with_full_obs(chunk_actions)
            )
            obs_list = [self._extract_obs_image(raw_obs) for raw_obs in raw_obs_list]
            infos_list = [{} for _ in range(chunk_step)]
        else:
            raw_obs, step_reward, terminations, truncations, info_list = self.venv.step(
                chunk_actions
            )
            obs_list.append(self._extract_obs_image(raw_obs))
            infos_list.append({})

        infos = list_of_dict_to_dict_of_list(info_list)
        infos_list[-1] = infos
        # RoboTwin pads the observation list to the chunk length and reports
        # how many actions were actually executed.
        executed_action_count = None
        if isinstance(infos, dict):
            executed_action_count = infos.pop("executed_action_count", None)
        if isinstance(terminations, list):
            terminations = torch.as_tensor(
                np.array(terminations).reshape(-1),
                dtype=torch.bool,
                device=self.device,
            )
        else:
            terminations = torch.as_tensor(
                terminations, dtype=torch.bool, device=self.device
            ).reshape(-1)
        if isinstance(truncations, list):
            truncations = torch.as_tensor(
                np.array(truncations).reshape(-1),
                dtype=torch.bool,
                device=self.device,
            )
        else:
            truncations = torch.as_tensor(
                truncations, dtype=torch.bool, device=self.device
            ).reshape(-1)

        if self.use_custom_reward:
            step_reward = self._calc_step_reward(terminations)
        elif isinstance(step_reward, list):
            step_reward = torch.as_tensor(
                np.array(step_reward, dtype=np.float32).reshape(-1),
                device=self.device,
            )
        else:
            step_reward = torch.as_tensor(
                step_reward, dtype=torch.float32, device=self.device
            ).reshape(-1)

        placement_counts: torch.Tensor | None = None
        if executed_action_count is not None:
            executed_counts = (
                torch.as_tensor(
                    np.asarray(executed_action_count),
                    dtype=torch.long,
                    device=self.device,
                )
                .reshape(self.num_envs)
                .clamp(min=0, max=chunk_step)
            )
            if self.ignore_terminations:
                full_chunk = torch.full(
                    (self.num_envs,),
                    chunk_step,
                    dtype=torch.long,
                    device=self.device,
                )
                placement_counts = torch.where(truncations, executed_counts, full_chunk)
            else:
                placement_counts = executed_counts
        chunk_rewards = self._cal_chunk_rewards(
            step_reward, chunk_step, terminations, placement_counts
        )

        if placement_counts is not None:
            self._elapsed_steps += placement_counts.to(
                dtype=self._elapsed_steps.dtype,
                device=self._elapsed_steps.device,
            )
        else:
            self._elapsed_steps += chunk_actions.shape[1]
        truncated = self._elapsed_steps >= self.cfg.max_episode_steps
        if truncated.any():
            truncations = torch.logical_or(truncated, truncations)

        infos = self._record_metrics(step_reward, infos)

        if self.ignore_terminations:
            terminations[:] = False
            if self.record_metrics:
                if "success" in infos:
                    infos["episode"]["success_at_end"] = infos["success"].clone()
        else:
            truncations = truncations & ~terminations

        past_dones = torch.logical_or(terminations, truncations)
        if past_dones.any() and self.auto_reset:
            obs_list[-1], infos_list[-1] = self._handle_auto_reset(
                past_dones, obs_list[-1], infos_list[-1]
            )

        chunk_terminations = scatter_at_last_valid_step(
            terminations.to(dtype=torch.bool), chunk_step, counts=placement_counts
        )
        chunk_truncations = scatter_at_last_valid_step(
            truncations.to(dtype=torch.bool), chunk_step, counts=placement_counts
        )

        if placement_counts is not None and not self.cfg.get("is_eval", False):
            infos_list[-1]["valid_action_mask"] = valid_action_mask_from_counts(
                placement_counts, chunk_step
            )

        return (
            obs_list,
            chunk_rewards,
            chunk_terminations,
            chunk_truncations,
            infos_list,
        )

    def _handle_auto_reset(self, dones, extracted_obs, infos):
        final_obs = extracted_obs.copy()
        env_idx = torch.arange(0, self.num_envs, device=self.device)[dones]
        final_info = infos.copy()
        if self.cfg.is_eval:
            self.update_reset_state_ids(env_idx=env_idx)

        extracted_obs, infos = self.reset(env_idx=env_idx.tolist())
        # gymnasium calls it final observation but it really is just o_{t+1} or the true next observation
        infos["final_observation"] = final_obs
        infos["final_info"] = final_info
        infos["_final_info"] = dones
        infos["_final_observation"] = dones
        infos["_elapsed_steps"] = dones
        return extracted_obs, infos

    def offload(self, clear_cache=True):
        if hasattr(self, "venv"):
            self.venv.close(clear_cache)

    def sample_action_space(self):
        return np.random.randn(self.num_envs, self.horizon, 14)

    def _init_reset_state_ids(self):
        if self.cfg.get("seeds_path", None) is not None and os.path.exists(
            self.cfg.seeds_path
        ):
            with open(self.cfg.seeds_path, "r") as f:
                data = json.load(f)
            success_seeds = data[self.task_name].get("success_seeds", None)
            if success_seeds is not None:
                success_seeds = torch.as_tensor(success_seeds, dtype=torch.long)
                self.success_seeds = partition_success_seeds(
                    success_seeds,
                    base_seed=self.base_seed,
                    seed_offset=self.seed_offset,
                    total_num_processes=self.total_num_processes,
                    num_group=self.num_group,
                )
                self._current_seed_index = 0
            else:
                self.success_seeds = None
                self._current_seed_index = 0
        else:
            self.success_seeds = None
            self._current_seed_index = 0

        if not hasattr(self, "_generator"):
            self._generator = torch.Generator()
            self._generator.manual_seed(self.seed)
        self.update_reset_state_ids()

    def update_reset_state_ids(self, env_idx=None):
        if self.use_fixed_reset_state_ids and hasattr(self, "reset_state_ids"):
            return

        if env_idx is not None and hasattr(self, "reset_state_ids"):
            if self.success_seeds is not None:
                total_seeds = self.success_seeds.numel()
                indices = (
                    torch.arange(self.num_group, device=self.success_seeds.device)
                    + self._current_seed_index
                ) % total_seeds
                reset_state_ids = self.success_seeds[indices]
                reset_state_ids = reset_state_ids.repeat_interleave(
                    repeats=self.group_size
                )
                self._current_seed_index = (
                    self._current_seed_index + self.num_group
                ) % total_seeds
            else:
                reset_state_ids = torch.randint(
                    low=10000,
                    high=200000,
                    size=(self.num_group,),
                    generator=self._generator,
                )
                reset_state_ids = reset_state_ids.repeat_interleave(
                    repeats=self.group_size
                )
            for idx in env_idx:
                self.reset_state_ids[idx] = reset_state_ids[idx]
        else:
            if self.success_seeds is not None:
                total_seeds = self.success_seeds.numel()
                indices = (
                    torch.arange(self.num_group, device=self.success_seeds.device)
                    + self._current_seed_index
                ) % total_seeds
                reset_state_ids = self.success_seeds[indices]
                reset_state_ids = reset_state_ids.repeat_interleave(
                    repeats=self.group_size
                )
                self._current_seed_index = (
                    self._current_seed_index + self.num_group
                ) % total_seeds
            else:
                reset_state_ids = torch.randint(
                    low=10000,
                    high=200000,
                    size=(self.num_group,),
                    generator=self._generator,
                )
                reset_state_ids = reset_state_ids.repeat_interleave(
                    repeats=self.group_size
                )
            self.reset_state_ids = reset_state_ids

    def check_seeds(self, seeds):
        resutls = self.venv.check_seeds(seeds)

        return resutls
