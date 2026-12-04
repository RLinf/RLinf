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

"""Adapt a RoboDojo runtime bridge to RLinf's vector environment contract.

The optional rlinf-robodojo-runtime>=0.3.0 distribution exports
robodojo_runtime.bridge.VectorEnv:
* VectorEnv(task_config: dict, n_envs: int, env_seeds: list[int]) owns simulator
  resources. ROBODOJO_ASSETS_ROOT is set from cfg.assets_path when provided;
  it names the directory containing Assets/, not Assets/ itself.
* reset(env_idx=None, env_seeds=...) resets all or selected slots. Seeds always
  contain n_envs entries, indexed by global slot, even for a partial reset.
* get_obs() returns n_envs dictionaries with full_image (H, W, 3 uint8),
  optional left_wrist_image/right_wrist_image of the same shape, state (D
  float32), and instruction (str). Camera availability must match across slots.
* step(actions) accepts a NumPy array (N, H, A) and returns
  (obs, rewards, terminations, truncations, infos). Obs has the get_obs format;
  rewards and boolean flags have shape (N,), and infos is N dictionaries with
  matching keys (optional success: bool). Rewards are totals over the chunk.
  The bridge must not auto-reset. Terminal slots stay latched until reset.
* check_seeds(seeds) returns one validity boolean per input seed.
* close(clear_cache: bool) releases simulator resources.

The runtime converts vision.cam_head/cam_left_wrist/cam_right_wrist and state.*
to the observation schema above, and maps policy vectors to RoboDojo's
left_arm_joint_state, right_arm_joint_state, left_ee_joint_state and
right_ee_joint_state action keys. Joint ordering and widths belong to task_config;
the wrapper does not assume a particular robot or import simulator code.

step returns batched observations and (N,) tensors. chunk_step returns one final
observation/info entry and (N, H) tensors: aggregate reward and terminal flags
occupy the last column. elapsed_steps counts submitted control steps, including
the padded remainder after early termination; simulator step limits are conveyed
through truncations. RLinf also enforces cfg.max_episode_steps.
Keep enable_offload false: this adapter exposes terminal offload, not suspend/resume.
"""

import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

import gymnasium as gym
import numpy as np
import ray
import torch
from omegaconf import DictConfig
from PIL import Image
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from rlinf.envs.sim.robodojo.robodojo_process import (
    UNSTABLE_RESET_ATTEMPTS,
    RoboDojoCohortProcess,
    RoboDojoProcess,
    build_robodojo_runtime_env_vars,
    build_robodojo_task_config,
    create_curobo_configs,
    failed_reset_indices,
    is_unstable_scene,
)
from rlinf.envs.utils import (
    center_crop_image,
    list_of_dict_to_dict_of_list,
    partition_success_seeds,
    valid_action_mask_from_counts,
)

__all__ = ["RoboDojoCohortProcess", "RoboDojoEnv", "RoboDojoProcess"]

_NATIVE_ACTION_LABELS = ("left_arm", "right_arm", "left_gripper", "right_gripper")
_ALOHA_ACTION_LABELS = ("left_arm", "left_gripper", "right_arm", "right_gripper")

_is_unstable_scene = is_unstable_scene
_failed_reset_indices = failed_reset_indices
_create_curobo_configs = create_curobo_configs


def state_action_permutations(action_order: str, action_dims):
    """Return the index lists that convert between the runtime and model layouts.

    The runtime emits ``[left arm, right arm, left gripper, right gripper]``.
    OpenPI Aloha checkpoints (including RoboDojo's official Pi_05) are trained
    on ``[left arm, left gripper, right arm, right gripper]``. ``native`` keeps
    the runtime layout; ``aloha`` returns ``(env_to_model, model_to_env)``.
    """
    if action_order == "native":
        return None, None
    if action_order != "aloha":
        raise ValueError(
            f"state_action_order must be 'native' or 'aloha', got {action_order!r}."
        )
    if action_dims is None or len(action_dims) != 4:
        raise ValueError(
            "state_action_order='aloha' requires task_config.action_dims with "
            f"four widths, got {action_dims!r}."
        )
    widths = {
        label: int(width) for label, width in zip(_NATIVE_ACTION_LABELS, action_dims)
    }
    if any(width <= 0 for width in widths.values()):
        raise ValueError(f"action_dims must be positive, got {action_dims!r}.")

    starts = {}
    offset = 0
    for label in _NATIVE_ACTION_LABELS:
        starts[label] = offset
        offset += widths[label]

    native_to_model = [
        index
        for label in _ALOHA_ACTION_LABELS
        for index in range(starts[label], starts[label] + widths[label])
    ]
    model_to_native = [0] * len(native_to_model)
    for model_index, native_index in enumerate(native_to_model):
        model_to_native[native_index] = model_index
    return native_to_model, model_to_native


class RoboDojoEnv(gym.Env):
    """Own a runtime bridge and expose RoboTwin-style rollout operations.

    Args:
        cfg: RoboTwin-style settings, with RoboDojo-specific task_config.
        num_envs: Number of local vector slots, divisible by group_size.
        seed_offset: Worker seed offset.
        total_num_processes: Number of environment processes for seed partitioning.
        worker_info: Scheduler metadata retained for the worker.
        record_metrics: Whether to include episode summaries in infos.
    """

    def __init__(
        self,
        cfg: DictConfig,
        num_envs: int,
        seed_offset: int,
        total_num_processes: int,
        worker_info: Any,
        record_metrics: bool = True,
    ):
        self.cfg = cfg
        self.num_envs = num_envs
        self.seed = cfg.seed + seed_offset
        self.base_seed = cfg.seed
        self.seed_offset = seed_offset
        self.total_num_processes = total_num_processes
        self.worker_info = worker_info
        self.group_size = cfg.group_size
        if self.group_size <= 0 or num_envs <= 0 or num_envs % self.group_size:
            raise ValueError("num_envs must be positive and divisible by group_size.")
        self.num_group = num_envs // self.group_size
        self.auto_reset = cfg.auto_reset
        self.cohort_size = int(cfg.task_config.get("cohort_size", 1))
        if self.cohort_size <= 0:
            raise ValueError(
                f"Expected positive task_config.cohort_size, got {self.cohort_size}."
            )
        if self.cohort_size > 1 and self.auto_reset:
            raise ValueError(
                f"task_config.cohort_size={self.cohort_size} requires auto_reset=False "
                "because RoboDojo resets all slots in a cohort together."
            )
        self.ignore_terminations = cfg.ignore_terminations
        self.use_rel_reward = cfg.use_rel_reward
        self.use_custom_reward = cfg.use_custom_reward
        self.use_fixed_reset_state_ids = cfg.use_fixed_reset_state_ids
        self.task_name = cfg.task_config.task_name
        self.center_crop = cfg.get("center_crop", False)
        self.state_action_order = str(cfg.get("state_action_order", "native")).lower()
        self._state_perm, self._action_perm = state_action_permutations(
            self.state_action_order, cfg.task_config.get("action_dims")
        )
        self.record_metrics = record_metrics
        self._is_start = True
        self._process = None
        self._cohort_processes: list[Any] = []
        self._cohort_slices: list[tuple[int, int]] = []
        self._last_cohort_obs: list[list[dict] | None] = []
        self._generator = torch.Generator().manual_seed(self.seed)
        self.success_seeds = None
        self._current_seed_index = 0
        if cfg.get("seeds_path") is not None:
            with open(cfg.seeds_path) as stream:
                seeds = json.load(stream)[self.task_name].get("success_seeds")
            if seeds is not None:
                self.success_seeds = partition_success_seeds(
                    torch.as_tensor(seeds, dtype=torch.long),
                    base_seed=self.base_seed,
                    seed_offset=seed_offset,
                    total_num_processes=total_num_processes,
                    num_group=self.num_group,
                )
                if not self.success_seeds.numel():
                    raise ValueError(
                        "Not enough success seeds for this worker's groups."
                    )
        if not cfg.task_config.get("random", False) and self.success_seeds is None:
            raise ValueError(
                "task_config.random=False replays saved layouts with ids 0..N-1, "
                f"so env.seeds_path must list them; got seeds_path={cfg.get('seeds_path')!r}."
            )
        self.update_reset_state_ids()
        self._elapsed_steps = torch.zeros(num_envs, dtype=torch.long)
        self.prev_step_reward = torch.zeros(num_envs)
        self._done = torch.zeros(num_envs, dtype=torch.bool)
        if record_metrics:
            self._init_metrics()
        self._init_env()

    def _init_env(self) -> None:
        assets_root = self.cfg.get("assets_path") or os.environ.get(
            "ROBODOJO_ASSETS_ROOT"
        )
        if assets_root is not None:
            _create_curobo_configs(str(assets_root))
        env_vars = build_robodojo_runtime_env_vars(self.cfg.get("assets_path"))
        task_config = build_robodojo_task_config(self.cfg.task_config)
        cohort_size = int(task_config.get("cohort_size", 1))
        node_strategy = NodeAffinitySchedulingStrategy(
            node_id=ray.get_runtime_context().get_node_id(), soft=False
        )
        seeds = self.reset_state_ids.tolist()
        if cohort_size > 1:
            effective_cohort = min(cohort_size, self.num_envs)
            self._process = None
            self._cohort_slices = [
                (start, min(start + effective_cohort, self.num_envs))
                for start in range(0, self.num_envs, effective_cohort)
            ]
            self._last_cohort_obs = [None] * len(self._cohort_slices)
            base_save_dir = Path(task_config.get("save_dir", os.getcwd()))
            self._cohort_processes = []
            try:
                for index, (start, end) in enumerate(self._cohort_slices):
                    cohort_cfg = dict(task_config)
                    cohort_cfg["save_dir"] = str(base_save_dir / f"cohort_{index}")
                    actor = RoboDojoCohortProcess.options(
                        name=f"RoboDojoCohortProcess-{index}-{uuid4().hex}",
                        scheduling_strategy=node_strategy,
                        runtime_env={"env_vars": env_vars},
                    ).remote(
                        cohort_cfg,
                        end - start,
                        seeds[start:end],
                    )
                    self._cohort_processes.append(actor)
                ready_refs = [actor.ready.remote() for actor in self._cohort_processes]
                for ref in ready_refs:
                    ray.get(ref)
            except BaseException:
                self._kill_process()
                raise
            return

        self._cohort_processes = []
        self._cohort_slices = []
        self._last_cohort_obs = []
        self._process = RoboDojoProcess.options(
            name=f"RoboDojoProcess-{uuid4().hex}",
            scheduling_strategy=node_strategy,
            runtime_env={"env_vars": env_vars},
        ).remote(
            task_config,
            self.num_envs,
            seeds,
        )
        try:
            ray.get(self._process.ready.remote())
        except BaseException:
            # The bridge may have partially created simulator resources.
            self._kill_process()
            raise

    def _kill_process(self) -> None:
        processes: list[Any] = []
        if self._process is not None:
            processes.append(self._process)
            self._process = None
        if self._cohort_processes:
            processes.extend(self._cohort_processes)
            self._cohort_processes = []
        if processes and ray.is_initialized():
            for process in processes:
                try:
                    ray.kill(process, no_restart=True)
                except ray.exceptions.RayActorError:
                    pass

    def _resolve_cohort_indices(self, env_idx: int | list[int] | None) -> list[int]:
        """Map global slot indices to whole cohorts, rejecting partial slices."""
        if env_idx is None:
            return list(range(len(self._cohort_slices)))
        indices = [env_idx] if isinstance(env_idx, (int, np.integer)) else list(env_idx)
        reset_set = set(indices)
        selected: list[int] = []
        for c_idx, (start, end) in enumerate(self._cohort_slices):
            in_slice = [slot for slot in range(start, end) if slot in reset_set]
            if not in_slice:
                continue
            if len(in_slice) != end - start:
                raise ValueError(
                    f"Cohort {c_idx} owns slots [{start}, {end}) and must be reset "
                    f"as a whole cohort; got partial indices {in_slice}."
                )
            selected.append(c_idx)
        return selected

    @property
    def elapsed_steps(self) -> torch.Tensor:
        """Return submitted control-step counts for each slot."""
        return self._elapsed_steps

    @property
    def is_start(self) -> bool:
        """Whether this wrapper has not yet been reset."""
        return self._is_start

    @is_start.setter
    def is_start(self, value: bool) -> None:
        self._is_start = value

    def _init_metrics(self) -> None:
        self.success_once = torch.zeros(self.num_envs, dtype=torch.bool)
        self.returns = torch.zeros(self.num_envs)

    def _reset_metrics(self, env_idx: Any = None) -> None:
        index = slice(None) if env_idx is None else env_idx
        self._elapsed_steps[index] = 0
        self.prev_step_reward[index] = 0
        self._done[index] = False
        if self.record_metrics:
            self.success_once[index] = False
            self.returns[index] = 0

    def _record_metrics(
        self,
        reward: torch.Tensor,
        infos: dict,
        active_mask: torch.Tensor | None = None,
    ) -> None:
        self.returns += reward
        episode = {
            "return": self.returns.clone(),
            "episode_len": self.elapsed_steps.clone(),
            "reward": self.returns / self.elapsed_steps.clamp_min(1),
        }
        if "success" in infos:
            infos["success"] = torch.as_tensor(
                infos["success"], dtype=torch.bool
            ).reshape(-1)
            success = (
                infos["success"]
                if active_mask is None
                else infos["success"] & active_mask
            )
            self.success_once |= success
            episode["success_once"] = self.success_once.clone()
            if self.ignore_terminations:
                episode["success_at_end"] = infos["success"].clone()
        infos["episode"] = episode

    def _extract_obs_image(self, raw_obs: list[dict]) -> dict:
        def image_tensor(image: np.ndarray) -> torch.Tensor:
            array = np.asarray(image)
            if (
                not self.center_crop
                and array.dtype == np.uint8
                and array.ndim == 3
                and array.shape[2] == 3
            ):
                if not array.flags.writeable or not array.flags.c_contiguous:
                    array = np.array(array, copy=True)
                return torch.from_numpy(array)
            pil_image = Image.fromarray(array).convert("RGB")
            if self.center_crop:
                pil_image = center_crop_image(pil_image)
            return torch.from_numpy(np.array(pil_image))

        wrists = [
            [
                image_tensor(obs[key])
                for key in ("left_wrist_image", "right_wrist_image")
                if obs.get(key) is not None
            ]
            for obs in raw_obs
        ]
        states = torch.stack(
            [
                torch.from_numpy(np.array(obs["state"], dtype=np.float32, copy=True))
                for obs in raw_obs
            ]
        )
        if self._state_perm is not None:
            states = states[..., self._state_perm]
        return {
            "main_images": torch.stack(
                [image_tensor(obs["full_image"]) for obs in raw_obs]
            ),
            "wrist_images": torch.stack([torch.stack(images) for images in wrists])
            if wrists[0]
            else None,
            "states": states,
            "task_descriptions": [obs["instruction"] for obs in raw_obs],
        }

    def _reset_cohorts(
        self,
        env_idx: int | list[int] | None,
        env_seeds: list[int] | None,
    ) -> list[dict]:
        seeds = self.reset_state_ids.tolist() if env_seeds is None else list(env_seeds)
        pending_cohorts = self._resolve_cohort_indices(env_idx)
        for attempt in range(UNSTABLE_RESET_ATTEMPTS):
            refs = [
                (
                    c_idx,
                    self._cohort_processes[c_idx].reset_and_get_obs.remote(
                        seeds[
                            self._cohort_slices[c_idx][0] : self._cohort_slices[c_idx][
                                1
                            ]
                        ]
                    ),
                )
                for c_idx in pending_cohorts
            ]
            failed_cohorts: list[int] = []
            first_exc: BaseException | None = None
            non_unstable_exc: BaseException | None = None
            for c_idx, ref in refs:
                try:
                    self._last_cohort_obs[c_idx] = ray.get(ref)
                except Exception as exc:
                    if first_exc is None:
                        first_exc = exc
                    if not _is_unstable_scene(exc) and non_unstable_exc is None:
                        non_unstable_exc = exc
                    failed_cohorts.append(c_idx)
            if not failed_cohorts:
                break
            if non_unstable_exc is not None:
                raise non_unstable_exc
            if attempt == UNSTABLE_RESET_ATTEMPTS - 1:
                assert first_exc is not None
                raise first_exc
            pending_cohorts = failed_cohorts
            if env_seeds is None:
                failed_slots = [
                    slot
                    for c_idx in failed_cohorts
                    for slot in range(*self._cohort_slices[c_idx])
                ]
                self.update_reset_state_ids(failed_slots)
                seeds = self.reset_state_ids.tolist()
        missing = [
            c_idx
            for c_idx, cached in enumerate(self._last_cohort_obs)
            if cached is None
        ]
        if missing:
            obs_refs = [
                (c_idx, self._cohort_processes[c_idx].get_obs.remote())
                for c_idx in missing
            ]
            for c_idx, ref in obs_refs:
                self._last_cohort_obs[c_idx] = ray.get(ref)
        return [
            item
            for batch in self._last_cohort_obs
            if batch is not None
            for item in batch
        ]

    def reset(
        self, env_idx: int | list[int] | None = None, env_seeds: list[int] | None = None
    ) -> tuple[dict, dict]:
        """Reset selected slots and return all slots' observations and empty infos."""
        if self._cohort_processes:
            raw_obs = self._reset_cohorts(env_idx, env_seeds)
        else:
            seeds = (
                self.reset_state_ids.tolist() if env_seeds is None else list(env_seeds)
            )
            pending_idx = env_idx
            for attempt in range(UNSTABLE_RESET_ATTEMPTS):
                try:
                    raw_obs = ray.get(
                        self._process.reset_and_get_obs.remote(
                            env_idx=pending_idx, env_seeds=seeds
                        )
                    )
                    break
                except Exception as exc:
                    if (
                        not _is_unstable_scene(exc)
                        or attempt == UNSTABLE_RESET_ATTEMPTS - 1
                    ):
                        raise
                    failed_idx = _failed_reset_indices(exc)
                    if failed_idx is not None:
                        pending_idx = failed_idx
                    # A saved layout failed the runtime's settle check. Draw the
                    # next layout only for failed slots when this call owns the
                    # seeds; otherwise replay the requested ones, since the check is
                    # not deterministic.
                    if env_seeds is None:
                        self.update_reset_state_ids(pending_idx)
                        seeds = self.reset_state_ids.tolist()
        observations = self._extract_obs_image(raw_obs)
        self._reset_metrics(env_idx)
        self._is_start = False
        return observations, {}

    def step(
        self,
        actions: torch.Tensor | np.ndarray | dict,
        auto_reset: bool = True,
        active_mask: torch.Tensor | None = None,
    ) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Submit (N, A) or (N, H, A) actions and return aggregate chunk results."""
        if isinstance(actions, dict):
            actions = actions["actions"]
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().cpu().numpy()
        actions = np.asarray(actions)
        if actions.ndim == 2:
            actions = actions[:, None, :]
        if (
            actions.ndim != 3
            or actions.shape[0] != self.num_envs
            or actions.shape[1] == 0
        ):
            raise ValueError(
                "Actions must have shape (num_envs, positive horizon, action_dim)."
            )
        if self._action_perm is not None:
            actions = actions[..., self._action_perm]
        if self._cohort_processes:
            refs = [
                proc.step.remote(actions[start:end])
                for proc, (start, end) in zip(
                    self._cohort_processes, self._cohort_slices
                )
            ]
            raw_obs: list[dict] = []
            reward_parts: list[np.ndarray] = []
            terminated_parts: list[np.ndarray] = []
            truncated_parts: list[np.ndarray] = []
            info_list: list[dict] = []
            for c_idx, ref in enumerate(refs):
                obs_c, rew_c, term_c, trunc_c, info_c = ray.get(ref)
                self._last_cohort_obs[c_idx] = obs_c
                raw_obs.extend(obs_c)
                reward_parts.append(np.asarray(rew_c, dtype=np.float32))
                terminated_parts.append(np.asarray(term_c, dtype=bool))
                truncated_parts.append(np.asarray(trunc_c, dtype=bool))
                info_list.extend(info_c)
            reward = np.concatenate(reward_parts, axis=0)
            terminated = np.concatenate(terminated_parts, axis=0)
            truncated = np.concatenate(truncated_parts, axis=0)
        else:
            raw_obs, reward, terminated, truncated, info_list = ray.get(
                self._process.step.remote(actions)
            )
        obs = self._extract_obs_image(raw_obs)
        infos = list_of_dict_to_dict_of_list(info_list)
        active = (
            None
            if active_mask is None
            else active_mask.to(dtype=torch.bool).reshape(self.num_envs)
        )
        terminated = (
            torch.as_tensor(terminated, dtype=torch.bool).reshape(self.num_envs).clone()
        )
        truncated = (
            torch.as_tensor(truncated, dtype=torch.bool).reshape(self.num_envs).clone()
        )
        reward = torch.as_tensor(reward, dtype=torch.float32).reshape(self.num_envs)
        if self.use_custom_reward:
            current = self.cfg.reward_coef * terminated.float()
            reward = current - self.prev_step_reward if self.use_rel_reward else current
            if active is not None:
                reward = torch.where(active, reward, torch.zeros_like(reward))
                self.prev_step_reward = torch.where(
                    active, current, self.prev_step_reward
                )
            else:
                self.prev_step_reward = current
        elif active is not None:
            reward = torch.where(active, reward, torch.zeros_like(reward))
        if not self.ignore_terminations and "executed_steps" in infos:
            step_delta = torch.as_tensor(
                infos["executed_steps"], dtype=torch.long
            ).reshape(self.num_envs)
        else:
            step_delta = torch.full(
                (self.num_envs,), actions.shape[1], dtype=torch.long
            )
        if active is not None:
            self._elapsed_steps[active] += step_delta[active]
        else:
            self._elapsed_steps += step_delta
        if self.ignore_terminations:
            terminated.zero_()
        truncated = (
            truncated | (self.elapsed_steps >= self.cfg.max_episode_steps)
        ) & ~terminated
        if active is not None:
            terminated = terminated & active
            truncated = truncated & active
            if "executed_steps" in infos:
                executed = torch.as_tensor(infos["executed_steps"]).reshape(
                    self.num_envs
                )
                infos["executed_steps"] = torch.where(
                    active, executed, torch.zeros_like(executed)
                )
        if self.record_metrics:
            self._record_metrics(reward, infos, active_mask=active)
        dones = terminated | truncated
        if auto_reset and self.auto_reset and dones.any():
            obs, infos = self._auto_reset(dones, obs, infos)
        return obs, reward, terminated, truncated, infos

    def _auto_reset(
        self, dones: torch.Tensor, obs: dict, infos: dict
    ) -> tuple[dict, dict]:
        """Reset finished slots and keep their last step under ``final_info``."""
        final_obs, final_info = obs, infos
        env_idx = dones.nonzero(as_tuple=True)[0].tolist()
        if self.cfg.get("is_eval", False):
            self.update_reset_state_ids(env_idx)
        obs, infos = self.reset(env_idx)
        infos.update(
            final_observation=final_obs,
            final_info=final_info,
            _final_observation=dones,
            _final_info=dones,
            _elapsed_steps=dones,
        )
        return obs, infos

    def chunk_step(
        self, chunk_actions: torch.Tensor | np.ndarray
    ) -> tuple[list[dict], torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
        """Return observations and place aggregate results at chunk end.

        Video runs step one action at a time so the recording has a frame per
        sim step. The reward and done flags stay the chunk totals.
        """
        if chunk_actions.ndim != 3 or chunk_actions.shape[1] == 0:
            raise ValueError("Chunk actions must have shape (N, positive horizon, A).")
        if self.cfg.video_cfg.save_video:
            obs_list = []
            reward = torch.zeros(self.num_envs, dtype=torch.float32)
            terminated = torch.zeros(self.num_envs, dtype=torch.bool)
            truncated = torch.zeros(self.num_envs, dtype=torch.bool)
            already_done = self._done.clone()
            executed_action_count = None
            infos = {}
            for index in range(chunk_actions.shape[1]):
                if already_done.all() and obs_list:
                    break
                active = ~already_done
                obs, reward_t, terminated_t, truncated_t, infos = self.step(
                    chunk_actions[:, index : index + 1],
                    auto_reset=False,
                    active_mask=active,
                )
                obs_list.append(obs)
                reward = reward + torch.where(
                    active, reward_t, torch.zeros_like(reward_t)
                )
                terminated = terminated | (terminated_t & active)
                truncated = truncated | (truncated_t & active)
                executed_t = infos.pop("executed_steps", None)
                if executed_t is not None:
                    executed_t = torch.as_tensor(executed_t).reshape(self.num_envs)
                    executed_t = torch.where(
                        active, executed_t, torch.zeros_like(executed_t)
                    )
                    executed_action_count = (
                        executed_t
                        if executed_action_count is None
                        else executed_action_count + executed_t
                    )
                already_done = already_done | terminated | truncated
            self._done = already_done
        else:
            obs_list = None
            step_kwargs = {"auto_reset": False}
            if self._done.any():
                step_kwargs["active_mask"] = ~self._done
            obs, reward, terminated, truncated, infos = self.step(
                chunk_actions, **step_kwargs
            )
            executed_action_count = infos.pop("executed_steps", None)
            self._done = self._done | terminated | truncated
        dones = terminated | truncated
        if self.auto_reset and dones.any():
            obs, infos = self._auto_reset(
                dones, obs if obs_list is None else obs_list[-1], infos
            )
            if obs_list is not None:
                obs_list[-1] = obs
        shape = (self.num_envs, chunk_actions.shape[1])
        rewards = torch.zeros(shape, dtype=torch.float32)
        terminations = torch.zeros(shape, dtype=torch.bool)
        truncations = torch.zeros(shape, dtype=torch.bool)
        rewards[:, -1] = reward
        terminations[:, -1] = terminated
        truncations[:, -1] = truncated
        if executed_action_count is not None and not self.cfg.get("is_eval", False):
            infos["valid_action_mask"] = valid_action_mask_from_counts(
                executed_action_count, chunk_actions.shape[1]
            )
        if obs_list is None:
            obs_list = [obs]
        return obs_list, rewards, terminations, truncations, [infos]

    def update_reset_state_ids(self, env_idx: list[int] | None = None) -> None:
        """Select grouped seeds, preserving unselected slots and fixed reset IDs."""
        if self.use_fixed_reset_state_ids and hasattr(self, "reset_state_ids"):
            return
        if self.success_seeds is None:
            seeds = torch.randint(
                10000, 200000, (self.num_group,), generator=self._generator
            )
        else:
            indices = (
                torch.arange(self.num_group) + self._current_seed_index
            ) % self.success_seeds.numel()
            seeds = self.success_seeds[indices]
            self._current_seed_index = (
                self._current_seed_index + self.num_group
            ) % self.success_seeds.numel()
        seeds = seeds.repeat_interleave(self.group_size)
        if env_idx is None:
            self.reset_state_ids = seeds
        else:
            self.reset_state_ids[env_idx] = seeds[env_idx]

    def check_seeds(self, seeds: list[int]) -> list[bool]:
        """Delegate seed validity checks to the runtime."""
        target = self._cohort_processes[0] if self._cohort_processes else self._process
        return ray.get(target.check_seeds.remote(seeds))

    def offload(self, clear_cache: bool = True) -> None:
        """Release all owned bridges once; repeated calls are harmless."""
        processes: list[Any] = []
        if self._process is not None:
            processes.append(self._process)
            self._process = None
        if self._cohort_processes:
            processes.extend(self._cohort_processes)
            self._cohort_processes = []
            self._last_cohort_obs = []
        if not processes:
            return
        close_refs = [proc.close.remote(clear_cache) for proc in processes]
        try:
            if ray.is_initialized():
                ready_refs, _ = ray.wait(
                    close_refs,
                    num_returns=len(close_refs),
                    timeout=5.0,
                )
            else:
                ready_refs = close_refs
            for ref in ready_refs:
                try:
                    ray.get(ref)
                except ray.exceptions.RayActorError:
                    pass
        finally:
            for proc in processes:
                try:
                    ray.kill(proc, no_restart=True)
                except ray.exceptions.RayActorError:
                    pass

    def close(self) -> None:
        """Release simulator resources using Gymnasium's lifecycle convention."""
        self.offload()
