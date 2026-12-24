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

step returns batched observations and (N,) tensors. chunk_step returns
observation/info lists (one entry normally, or one per simulated step when
save_video is enabled) and (N, H) tensors: aggregate reward and terminal
flags are placed on each env's last executed action slot, with
valid_action_mask marking the executed prefix whenever the runtime reports
shortened chunks. elapsed_steps counts executed steps when the runtime reports
executed_steps (preserving truncated mid-chunk counts under
ignore_terminations), and submitted control steps otherwise; simulator step
limits are conveyed through truncations. RLinf also enforces
cfg.max_episode_steps.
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
import yaml
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from rlinf.envs.utils import (
    center_crop_image,
    list_of_dict_to_dict_of_list,
    partition_success_seeds,
    scatter_at_last_valid_step,
    valid_action_mask_from_counts,
)

__all__ = ["RoboDojoEnv"]

_NATIVE_ACTION_LABELS = ("left_arm", "right_arm", "left_gripper", "right_gripper")
_ALOHA_ACTION_LABELS = ("left_arm", "left_gripper", "right_arm", "right_gripper")

# Saved layouts occasionally fail RoboDojo's settle check: an object drifts past
# its 4 cm / 5 degree threshold, differently on each replay of the same layout.
# The official evaluator abandons such a layout and continues; here the reset is
# retried instead, otherwise UnStableError reaches the worker and ends the run.
UNSTABLE_RESET_ATTEMPTS = 8


def _is_unstable_scene(exc: BaseException) -> bool:
    """Whether a bridge error is the runtime's layout settle failure.

    A single in-process slot raises ``UnStableError`` itself; a remote slot
    re-raises it as a ``RuntimeError`` that carries the traceback text.
    """
    return type(exc).__name__ == "UnStableError" or "UnStableError" in str(exc)


def _curobo_config_resolves(config: Path) -> bool:
    """Whether a curobo config's asset root and URDF exist on this machine."""
    try:
        kinematics = yaml.safe_load(config.read_text())["robot_cfg"]["kinematics"]
        asset_root = kinematics["asset_root_path"]
        urdf_path = kinematics["urdf_path"]
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return False
    return os.path.isdir(asset_root) and os.path.isfile(urdf_path)


def _create_curobo_configs(assets_path: str) -> None:
    """Make each robot's ``curobo.yml`` readable by the runtime.

    The dataset publishes ``curobo_tmp.yml`` templates whose ``${ASSETS_PATH}``
    placeholder the runtime does not expand, while the runtime opens
    ``curobo.yml`` directly. Render a missing file, and rerender one whose paths
    do not resolve (for example after moving the asset tree); keep a usable file
    because it may carry local edits.
    """
    for robot in sorted((Path(assets_path) / "Assets" / "Robots").iterdir()):
        if not robot.is_dir():
            continue
        config = robot / "curobo.yml"
        if config.is_file() and _curobo_config_resolves(config):
            continue
        template = robot / "curobo_tmp.yml"
        if not template.is_file():
            raise FileNotFoundError(
                f"{robot} has no usable curobo.yml and no curobo_tmp.yml "
                "template; the RoboDojo runtime cannot build its motion planner."
            )
        content = template.read_text().replace("${ASSETS_PATH}", assets_path)
        temporary = config.with_name(f".{config.name}.{os.getpid()}.tmp")
        temporary.write_text(content)
        if config.exists():
            os.replace(temporary, config)
        else:
            try:
                os.link(temporary, config)
            except FileExistsError:
                pass
            finally:
                temporary.unlink()


@ray.remote(
    num_cpus=1, num_gpus=0, max_concurrency=1, max_restarts=0, max_task_retries=0
)
class RoboDojoProcess:
    """Own a RoboDojo bridge on a synchronous Ray actor's main thread.

    The runtime builds an in-process Isaac application when ``n_envs == 1``,
    which must be created and torn down on the interpreter's main thread. An
    EnvWorker is an async Ray actor, so it cannot host the bridge directly.
    """

    def __init__(self, task_config: dict, n_envs: int, env_seeds: list[int]):
        from robodojo_runtime.bridge import VectorEnv

        self.venv = VectorEnv(
            task_config=task_config, n_envs=n_envs, env_seeds=env_seeds
        )

    def ready(self) -> None:
        """Confirm construction without touching the scene."""

    def reset(self, env_idx: Any = None, env_seeds: list[int] | None = None) -> None:
        self.venv.reset(env_idx=env_idx, env_seeds=env_seeds)

    def get_obs(self) -> list[dict]:
        return self.venv.get_obs()

    def step(self, actions: np.ndarray) -> tuple:
        return self.venv.step(actions)

    def check_seeds(self, seeds: list[int]) -> list[bool]:
        return self.venv.check_seeds(seeds)

    def close(self, clear_cache: bool = True) -> None:
        self.venv.close(clear_cache)


class _RemoteVectorEnv:
    """Own a ``RoboDojoProcess`` actor and expose it through the ``VectorEnv`` API.

    ``RoboDojoEnv`` then drives one bridge type whether the runtime lives in
    this process or in the actor.
    """

    def __init__(
        self,
        task_config: dict,
        n_envs: int,
        env_seeds: list[int],
        env_vars: dict[str, str],
    ) -> None:
        process = RoboDojoProcess.options(
            name=f"RoboDojoProcess-{uuid4().hex}",
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=ray.get_runtime_context().get_node_id(), soft=False
            ),
            runtime_env={"env_vars": env_vars},
        ).remote(task_config, n_envs, env_seeds)
        try:
            ray.get(process.ready.remote())
        except BaseException:
            # The bridge may have partially created simulator resources.
            self._kill(process)
            raise
        self._process: Any = process

    @staticmethod
    def _kill(process: Any) -> None:
        if ray.is_initialized():
            try:
                ray.kill(process, no_restart=True)
            except ray.exceptions.RayActorError:
                pass

    def reset(self, env_idx: Any = None, env_seeds: list[int] | None = None) -> None:
        ray.get(self._process.reset.remote(env_idx=env_idx, env_seeds=env_seeds))

    def get_obs(self) -> list[dict]:
        return ray.get(self._process.get_obs.remote())

    def step(self, actions: np.ndarray) -> tuple:
        return ray.get(self._process.step.remote(actions))

    def check_seeds(self, seeds: list[int]) -> list[bool]:
        return ray.get(self._process.check_seeds.remote(seeds))

    def close(self, clear_cache: bool = True) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        try:
            if ray.is_initialized():
                try:
                    ray.get(process.close.remote(clear_cache))
                except ray.exceptions.RayActorError:
                    pass
        finally:
            self._kill(process)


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
        worker_info: Scheduler metadata for an ``EnvWorker`` (uses
            ``_RemoteVectorEnv``), or ``None`` to own ``VectorEnv`` directly
            on ``self.venv`` (requires the main thread when ``num_envs == 1``).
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
        self.venv = None
        self._init_reset_state_ids()
        self._elapsed_steps = torch.zeros(num_envs, dtype=torch.long)
        self.prev_step_reward = torch.zeros(num_envs)
        self._done = torch.zeros(num_envs, dtype=torch.bool)
        if record_metrics:
            self._init_metrics()
        self._init_env()

    def _init_reset_state_ids(self) -> None:
        """Populate ``self.reset_state_ids`` from config or ``seeds_path``.

        Subclasses overriding this hook must set ``self.reset_state_ids``
        (and ``self._generator``, ``self.success_seeds``, and
        ``self._current_seed_index`` unless ``use_fixed_reset_state_ids`` is True).
        """
        self._generator = torch.Generator().manual_seed(self.seed)
        self.success_seeds = None
        self._current_seed_index = 0
        if self.cfg.get("seeds_path") is not None:
            with open(self.cfg.seeds_path) as stream:
                seeds = json.load(stream)[self.task_name].get("success_seeds")
            if seeds is not None:
                self.success_seeds = partition_success_seeds(
                    torch.as_tensor(seeds, dtype=torch.long),
                    base_seed=self.base_seed,
                    seed_offset=self.seed_offset,
                    total_num_processes=self.total_num_processes,
                    num_group=self.num_group,
                )
                if not self.success_seeds.numel():
                    raise ValueError(
                        "Not enough success seeds for this worker's groups."
                    )
        if not self.cfg.task_config.get("random", False) and self.success_seeds is None:
            raise ValueError(
                "task_config.random=False replays saved layouts with ids 0..N-1, "
                f"so env.seeds_path must list them; got seeds_path={self.cfg.get('seeds_path')!r}."
            )
        self.update_reset_state_ids()

    def _init_env(self) -> None:
        assets_root = self.cfg.get("assets_path") or os.environ.get(
            "ROBODOJO_ASSETS_ROOT"
        )
        resolved_assets = (
            str(Path(assets_root).expanduser().resolve()) if assets_root else None
        )
        if resolved_assets is not None:
            _create_curobo_configs(resolved_assets)
        task_config = OmegaConf.to_container(self.cfg.task_config, resolve=True)
        env_seeds = self.reset_state_ids.tolist()
        if self.worker_info is None:
            if resolved_assets is not None:
                os.environ["ROBODOJO_ASSETS_ROOT"] = resolved_assets
            os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
            from robodojo_runtime.bridge import VectorEnv

            self.venv = VectorEnv(
                task_config=task_config,
                n_envs=self.num_envs,
                env_seeds=env_seeds,
            )
            return
        env_vars = {
            key: os.environ[key]
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "NVIDIA_VISIBLE_DEVICES",
                "OMNI_KIT_ACCEPT_EULA",
                "ISAAC_PATH",
                "EXP_PATH",
                "CARB_APP_PATH",
            )
            if key in os.environ
        }
        if resolved_assets is not None:
            env_vars["ROBODOJO_ASSETS_ROOT"] = resolved_assets
        env_vars.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        # RLinf assigns GPU visibility independently of Ray GPU resources.
        env_vars["RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"] = "1"
        self.venv = _RemoteVectorEnv(task_config, self.num_envs, env_seeds, env_vars)

    @property
    def elapsed_steps(self) -> torch.Tensor:
        """Return elapsed control-step counts for each slot."""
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
        self.success_at_end = torch.zeros(self.num_envs, dtype=torch.bool)
        self.returns = torch.zeros(self.num_envs)

    def _reset_metrics(self, env_idx: Any = None) -> None:
        index = slice(None) if env_idx is None else env_idx
        self._elapsed_steps[index] = 0
        self.prev_step_reward[index] = 0
        self._done[index] = False
        if self.record_metrics:
            self.success_once[index] = False
            self.success_at_end[index] = False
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
                if active_mask is None:
                    self.success_at_end = infos["success"].clone()
                else:
                    self.success_at_end = torch.where(
                        active_mask, infos["success"], self.success_at_end
                    )
                episode["success_at_end"] = self.success_at_end.clone()
        infos["episode"] = episode

    def _extract_obs_image(self, raw_obs: list[dict]) -> dict:
        def image_tensor(image: np.ndarray) -> torch.Tensor:
            image = Image.fromarray(np.asarray(image)).convert("RGB")
            if self.center_crop:
                image = center_crop_image(image)
            return torch.from_numpy(np.array(image))

        wrists = [
            [
                image_tensor(obs[key])
                for key in ("left_wrist_image", "right_wrist_image")
                if obs.get(key) is not None
            ]
            for obs in raw_obs
        ]
        states = torch.stack(
            [torch.as_tensor(obs["state"], dtype=torch.float32) for obs in raw_obs]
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

    def reset(
        self, env_idx: int | list[int] | None = None, env_seeds: list[int] | None = None
    ) -> tuple[dict, dict]:
        """Reset selected slots and return all slots' observations and empty infos."""
        seeds = self.reset_state_ids.tolist() if env_seeds is None else list(env_seeds)
        for attempt in range(UNSTABLE_RESET_ATTEMPTS):
            try:
                self.venv.reset(env_idx=env_idx, env_seeds=seeds)
                break
            except Exception as exc:
                if (
                    not _is_unstable_scene(exc)
                    or attempt == UNSTABLE_RESET_ATTEMPTS - 1
                ):
                    raise
                # A saved layout failed the runtime's settle check. Draw the
                # next layout when this call owns the seeds; otherwise replay
                # the requested ones, since the check is not deterministic.
                if env_seeds is None:
                    self.update_reset_state_ids(env_idx)
                    seeds = self.reset_state_ids.tolist()
        observations = self._extract_obs_image(self.venv.get_obs())
        self._reset_metrics(env_idx)
        self._is_start = False
        return observations, {}

    def step(
        self,
        actions: torch.Tensor | np.ndarray | dict,
        auto_reset: bool = True,
        active_mask: torch.Tensor | None = None,
        reward_active_mask: torch.Tensor | None = None,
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
        raw_obs, reward, terminated, truncated, info_list = self.venv.step(actions)
        obs = self._extract_obs_image(raw_obs)
        infos = list_of_dict_to_dict_of_list(info_list)
        active = (
            None
            if active_mask is None
            else active_mask.to(dtype=torch.bool).reshape(self.num_envs)
        )
        reward_active = (
            active
            if reward_active_mask is None
            else reward_active_mask.to(dtype=torch.bool).reshape(self.num_envs)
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
            if reward_active is not None:
                reward = torch.where(reward_active, reward, torch.zeros_like(reward))
            if active is not None:
                self.prev_step_reward = torch.where(
                    active, current, self.prev_step_reward
                )
            else:
                self.prev_step_reward = current
        elif reward_active is not None:
            reward = torch.where(reward_active, reward, torch.zeros_like(reward))
        raw_truncated = truncated
        if "executed_steps" in infos:
            venv_executed = torch.as_tensor(
                infos["executed_steps"], dtype=torch.long
            ).reshape(self.num_envs)
            if self.ignore_terminations:
                full_horizon = torch.full(
                    (self.num_envs,), actions.shape[1], dtype=torch.long
                )
                step_delta = torch.where(raw_truncated, venv_executed, full_horizon)
                infos["executed_steps"] = step_delta
            else:
                step_delta = venv_executed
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
        """Return observations with rewards and dones on executed steps.

        Video runs step one action at a time so each frame aligns with its own
        reward and done flags; non-video chunks place aggregate outcomes on the
        last executed action slot.
        """
        if chunk_actions.ndim != 3 or chunk_actions.shape[1] == 0:
            raise ValueError("Chunk actions must have shape (N, positive horizon, A).")
        horizon = chunk_actions.shape[1]
        shape = (self.num_envs, horizon)
        if self.cfg.video_cfg.save_video:
            obs_list = []
            rewards = torch.zeros(shape, dtype=torch.float32)
            terminations = torch.zeros(shape, dtype=torch.bool)
            truncations = torch.zeros(shape, dtype=torch.bool)
            terminated = torch.zeros(self.num_envs, dtype=torch.bool)
            truncated = torch.zeros(self.num_envs, dtype=torch.bool)
            already_done = self._done.clone()
            custom_reward_paid = torch.zeros(self.num_envs, dtype=torch.bool)
            latch_custom_reward = (
                self.use_custom_reward
                and not self.use_rel_reward
                and self.ignore_terminations
            )
            terminal_obs: dict[str, Any] | None = None
            executed_action_count = None
            step_active_counts = torch.zeros(self.num_envs, dtype=torch.long)
            infos = {}
            for index in range(horizon):
                if already_done.all() and obs_list:
                    break
                active = ~already_done
                step_active_counts += active.long()
                step_kwargs: dict[str, Any] = {
                    "auto_reset": False,
                    "active_mask": active,
                }
                if latch_custom_reward:
                    step_kwargs["reward_active_mask"] = active & ~custom_reward_paid
                obs, reward_t, terminated_t, truncated_t, infos = self.step(
                    chunk_actions[:, index : index + 1],
                    **step_kwargs,
                )
                obs_list.append(obs)
                rewards[:, index] = reward_t
                terminations[:, index] = terminated_t
                truncations[:, index] = truncated_t
                if latch_custom_reward:
                    custom_reward_paid = custom_reward_paid | (reward_t != 0)
                newly_done = terminated_t | truncated_t
                if self.auto_reset and newly_done.any():
                    if terminal_obs is None:
                        terminal_obs = {
                            k: (
                                None
                                if v is None
                                else (
                                    v.clone()
                                    if isinstance(v, torch.Tensor)
                                    else list(v)
                                )
                            )
                            for k, v in obs.items()
                        }
                    else:
                        done_ids = newly_done.nonzero(as_tuple=True)[0].tolist()
                        for k, v in obs.items():
                            if v is None:
                                continue
                            if isinstance(v, torch.Tensor):
                                terminal_obs[k][newly_done] = v[newly_done]
                            else:
                                for idx in done_ids:
                                    terminal_obs[k][idx] = v[idx]
                terminated = terminated | terminated_t
                truncated = truncated | truncated_t
                executed_t = infos.pop("executed_steps", None)
                if executed_t is not None:
                    executed_action_count = (
                        executed_t
                        if executed_action_count is None
                        else executed_action_count + executed_t
                    )
                already_done = already_done | terminated | truncated
            if executed_action_count is None and (step_active_counts < horizon).any():
                executed_action_count = step_active_counts
            self._done = already_done
        else:
            obs_list = None
            terminal_obs = None
            step_kwargs = {"auto_reset": False}
            if self._done.any():
                step_kwargs["active_mask"] = ~self._done
            obs, reward, terminated, truncated, infos = self.step(
                chunk_actions, **step_kwargs
            )
            executed_action_count = infos.pop("executed_steps", None)
            self._done = self._done | terminated | truncated
            rewards = scatter_at_last_valid_step(
                reward, horizon, counts=executed_action_count
            )
            terminations = scatter_at_last_valid_step(
                terminated, horizon, counts=executed_action_count
            )
            truncations = scatter_at_last_valid_step(
                truncated, horizon, counts=executed_action_count
            )
        dones = terminated | truncated
        if self.auto_reset and dones.any():
            final_obs = (
                terminal_obs
                if terminal_obs is not None
                else (obs if obs_list is None else obs_list[-1])
            )
            obs, infos = self._auto_reset(dones, final_obs, infos)
            if obs_list is not None:
                obs_list[-1] = obs
        if executed_action_count is not None and not self.cfg.get("is_eval", False):
            infos["valid_action_mask"] = valid_action_mask_from_counts(
                executed_action_count, horizon
            )
        if obs_list is None:
            obs_list = [obs]
        return (
            obs_list,
            rewards,
            terminations,
            truncations,
            [{}] * (len(obs_list) - 1) + [infos],
        )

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
        return self.venv.check_seeds(seeds)

    def offload(self, clear_cache: bool = True) -> None:
        """Release the simulator bridge so the worker can free its GPU."""
        self.close(clear_cache)

    def close(self, clear_cache: bool = True) -> None:
        """Release the owned bridge once; repeated calls are harmless."""
        venv, self.venv = self.venv, None
        if venv is not None:
            venv.close(clear_cache)
