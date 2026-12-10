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

"""RLinf transitions for configurable Bench2Dex tasks and embodiments."""

from __future__ import annotations

import copy
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from omegaconf import OmegaConf

from rlinf.utils.logging import get_logger
from rlinf.utils.nested_dict_process import cat_list_of_dict_tensor

from .evaluation import Bench2DexResults, normalize_profile
from .runtime import make_bench2dex_runtime
from .spec import Bench2DexSpec
from .venv import Bench2DexSubprocEnvWorker, Bench2DexVectorEnv


class Bench2DexEnv(gym.Env):
    """Expose batched transitions from independently owned simulator processes."""

    def __init__(
        self,
        cfg,
        num_envs: int,
        seed_offset: int,
        total_num_processes: int,
        worker_info,
    ):
        if num_envs < 1 or not 0 <= seed_offset < total_num_processes:
            raise ValueError(
                f"Expected positive num_envs and 0<=seed_offset<total_num_processes; "
                f"got {num_envs}, {seed_offset}, {total_num_processes}"
            )
        if cfg.get("ignore_terminations", False):
            raise ValueError(
                "Use ignore_terminations=false; early_stop selects the Bench2Dex evaluation protocol"
            )
        self.cfg, self.num_envs = cfg, num_envs
        self.seed = int(cfg.seed) + seed_offset
        self.auto_reset = bool(cfg.auto_reset)
        self.skip_intermediate_renders = bool(
            cfg.get("skip_intermediate_renders", False)
        )
        self.group_size = int(cfg.get("group_size", 1))
        self.use_fixed_reset_state_ids = bool(cfg.use_fixed_reset_state_ids)
        if self.group_size < 1 or num_envs % self.group_size:
            raise ValueError(
                f"Expected num_envs={num_envs} divisible by positive "
                f"group_size, got {self.group_size}"
            )
        if self.group_size > 1 and (
            not self.use_fixed_reset_state_ids or self.auto_reset
        ):
            raise ValueError(
                "Grouped Bench2Dex rollouts require "
                "use_fixed_reset_state_ids=true and auto_reset=false"
            )
        self.reward_coef = float(cfg.get("reward_coef", 1.0))
        self.is_start = True
        self.policy_queries = np.zeros(num_envs, dtype=np.int64)
        self.query_at_success = [None] * num_envs
        self._episode_recorded = np.zeros(num_envs, dtype=bool)
        self._initialized = np.zeros(num_envs, dtype=bool)
        self._elapsed_steps = torch.zeros(num_envs, dtype=torch.int32)
        self._terminated = torch.zeros(num_envs, dtype=torch.bool)
        self._truncated = torch.zeros_like(self._terminated)
        self._observations = [None] * num_envs
        self._infos = [None] * num_envs
        self.results = None
        self.is_eval = bool(cfg.get("is_eval", False))
        self._episodes_per_round = num_envs * int(cfg.get("rollout_epoch", 1))
        self._eval_round = 0
        self._round_episodes_completed = 0
        params = OmegaConf.to_container(cfg.init_params, resolve=True)
        if params.get("output_dir"):
            params["output_dir"] = str(
                Path(params["output_dir"]).expanduser().resolve()
            )
        tactile_cfg = params.get("tactile")
        if isinstance(tactile_cfg, dict) and tactile_cfg.get("sensor_map_dir"):
            tactile_cfg["sensor_map_dir"] = str(
                Path(tactile_cfg["sensor_map_dir"]).expanduser().resolve()
            )
        raw_start_episode = params.get("start_episode")
        start_episode = 1 if raw_start_episode is None else raw_start_episode
        if (
            isinstance(start_episode, bool)
            or not isinstance(start_episode, int)
            or start_episode < 1
        ):
            raise ValueError(
                "Bench2Dex start_episode must be one-indexed, "
                f"got {raw_start_episode!r}"
            )
        num_groups = num_envs // self.group_size
        self._initial_reset_state_id = start_episode - 1 + seed_offset * num_groups
        self._next_reset_state_id = self._initial_reset_state_id
        self._reset_state_stride = total_num_processes * num_groups
        self.reset_state_ids = None
        self.update_reset_state_ids()
        spec = Bench2DexSpec.from_config(
            params, fallback_control_steps=cfg.get("max_episode_steps")
        )
        params["max_control_steps"] = spec.max_control_steps
        self.spec = {
            name: getattr(spec, name)
            for name in (
                "action_dim",
                "main_camera",
                "extra_cameras",
                "wrist_cameras",
            )
        }
        self.action_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(spec.action_dim,), dtype=np.float32
        )
        self.env = None
        self._closed = False
        self._initial_episode_indices = [
            start_episode - 1 + seed_offset * num_envs + env_id
            for env_id in range(num_envs)
        ]
        self._episode_indices = None
        self._env_fns = [
            partial(
                make_bench2dex_runtime,
                params,
                int(cfg.seed),
                seed_offset * num_envs + env_id,
                total_num_processes * num_envs,
            )
            for env_id in range(num_envs)
        ]
        self._results_args = None
        if self.is_eval and params.get("output_dir"):
            if not params.get("policy_name"):
                raise ValueError(
                    "Bench2Dex evaluation with output_dir requires init_params.policy_name"
                )
            profile = normalize_profile(params.get("generalization_profile", "none"))
            channel = {"cov_only": "cov", "inv_only": "inv"}.get(profile, profile)
            self._results_args = (
                spec.source_path,
                Path(params["output_dir"]),
                f"{params['policy_name']}:{channel}",
                f"{seed_offset:06d}" if total_num_processes > 1 else None,
            )
        if not cfg.get("enable_offload", False):
            self._start_envs()
        if self._results_args is not None:
            try:
                self.results = self._make_results()
            except BaseException:
                self.close()
                raise

    def _make_results(self) -> Bench2DexResults:
        """Write each evaluation round to its own directory; round 0 keeps the base."""
        source, output, policy_name, shard = self._results_args
        if self._eval_round:
            output = output.with_name(f"{output.name}_round{self._eval_round:06d}")
        if shard is not None:
            output = output / "shards" / shard
        return Bench2DexResults(source, output, policy_name)

    def _start_envs(self) -> None:
        if self._closed:
            raise RuntimeError("Cannot restart a closed Bench2Dex environment")
        if self.env is not None:
            return
        workers = []

        def worker_fn(env_fn):
            worker = Bench2DexSubprocEnvWorker(env_fn)
            workers.append(worker)
            return worker

        try:
            self.env = Bench2DexVectorEnv(self._env_fns, worker_fn)
            if self._episode_indices is not None:
                for env_id, episode_index in enumerate(self._episode_indices):
                    self.env.set_env_attr("episode_index", episode_index, id=env_id)
            get_logger().info(
                "Bench2Dex simulator pool started: pids=%s",
                [worker.process.pid for worker in workers],
            )
        except BaseException:
            if self.env is not None:
                self.env.close()
            else:
                for worker in workers:
                    worker.close()
            self.env = None
            raise

    @property
    def elapsed_steps(self) -> torch.Tensor:
        return self._elapsed_steps

    def _wrap_obs(self, raw: dict) -> dict:
        """Convert one scene observation to the policy input format."""
        images = raw["images"]
        obs = {
            "main_images": torch.as_tensor(images[self.spec["main_camera"]]).unsqueeze(
                0
            ),
            "states": torch.as_tensor(raw["state"]).unsqueeze(0),
            "task_descriptions": [raw["instruction"]],
        }
        for field, cameras in (
            ("extra_view_images", self.spec["extra_cameras"]),
            ("wrist_images", self.spec["wrist_cameras"]),
        ):
            if cameras:
                obs[field] = torch.stack(
                    [torch.as_tensor(images[name]) for name in cameras]
                ).unsqueeze(0)
        if "tactile" in raw:
            tactile = raw["tactile"]
            obs["tactile"] = {
                "site_names": [list(tactile["site_names"])],
                **{
                    key: torch.as_tensor(value).unsqueeze(0)
                    for key, value in tactile.items()
                    if key != "site_names"
                },
            }
        return obs

    def _batch_obs(self, env_ids) -> dict:
        return cat_list_of_dict_tensor(
            [self._wrap_obs(self._observations[i]) for i in env_ids]
        )

    # Success-only metrics that are None on failed episodes cannot be averaged
    # unbiasedly through EnvWorker's dense [num_envs] episode tensor contract;
    # native Bench2DexResults records their exact conditional statistics.
    _NULLABLE_TERMINAL_METRICS = frozenset(
        {
            "time_to_stable_success_s",
            "steps_to_stable_success",
            "policy_queries_to_stable_success",
        }
    )

    def _wrap_info(self, env_ids, *, finished_env_ids=None) -> dict:
        raw = [self._infos[i] for i in env_ids]
        info = {key: [item.get(key) for item in raw] for key in set().union(*raw)}
        counts = torch.tensor(
            [item["control_steps"] for item in raw], dtype=torch.int32
        )
        self._elapsed_steps[env_ids] = counts
        # Episode metrics use the same reward scale as the emitted transitions.
        totals = (
            torch.tensor([item["episode_return"] for item in raw], dtype=torch.float32)
            * self.reward_coef
        )
        episode = {
            "success_once": torch.tensor([item["success_once"] for item in raw]),
            "return": totals,
            "episode_len": counts,
            "reward": totals / counts.clamp_min(1),
        }
        core_keys = frozenset(episode)
        # During unmasked training (is_eval=False, auto_reset=False), EnvWorker
        # records all rows of infos["episode"] without masking by done; omit
        # optional terminal metrics until all scenes in the batch have finished
        # so unfinished rows do not dilute logged averages with placeholders.
        if finished_env_ids is None:
            finished = [item["metrics"] for item in raw if "metrics" in item]
        else:
            finished = [
                self._infos[i]["metrics"]
                for i in finished_env_ids
                if "metrics" in self._infos[i]
            ]
        emit_terminal_metrics = bool(finished) and (
            len(finished) == len(raw) or self.is_eval or self.auto_reset
        )
        if emit_terminal_metrics:
            finished_set = (
                None if finished_env_ids is None else frozenset(finished_env_ids)
            )
            for key in sorted(set().union(*finished)):
                if key in core_keys or key in self._NULLABLE_TERMINAL_METRICS:
                    continue
                values = [metrics.get(key) for metrics in finished]
                if all(isinstance(value, bool) for value in values):
                    dtype, default = torch.bool, False
                elif all(
                    isinstance(value, int) and not isinstance(value, bool)
                    for value in values
                ):
                    dtype, default = torch.int64, 0
                elif all(
                    isinstance(value, (int, float)) and not isinstance(value, bool)
                    for value in values
                ):
                    dtype, default = torch.float32, 0.0
                else:
                    continue
                episode[key] = torch.tensor(
                    [
                        item["metrics"][key]
                        if (
                            (finished_set is None or env_id in finished_set)
                            and "metrics" in item
                            and item["metrics"].get(key) is not None
                        )
                        else default
                        for env_id, item in zip(env_ids, raw, strict=True)
                    ],
                    dtype=dtype,
                )
        info["episode"] = episode
        return info

    def reset(
        self, seed: int | None = None, env_ids=None, reset_state_ids=None
    ) -> tuple[dict, dict]:
        """Reset selected scenes and return their batch in the requested order."""
        ids = (
            list(range(self.num_envs))
            if env_ids is None
            else torch.as_tensor(env_ids).cpu().reshape(-1).tolist()
        )
        if (
            not ids
            or len(set(ids)) != len(ids)
            or any(
                isinstance(i, bool)
                or not isinstance(i, int)
                or not 0 <= i < self.num_envs
                for i in ids
            )
        ):
            raise ValueError(
                f"Expected unique env_ids in [0,{self.num_envs}), got {ids}"
            )
        if (
            self.is_eval
            and len(ids) == self.num_envs
            and self._round_episodes_completed >= self._episodes_per_round
        ):
            self._round_episodes_completed = 0
            self._eval_round += 1
            if self.results is not None:
                self.results = self._make_results()
            self._episode_indices = list(self._initial_episode_indices)
            if self.env is not None:
                for env_id, episode_index in enumerate(self._episode_indices):
                    self.env.set_env_attr("episode_index", episode_index, id=env_id)
            if self.use_fixed_reset_state_ids:
                self._next_reset_state_id = self._initial_reset_state_id
                self.update_reset_state_ids()
        if reset_state_ids is None and self.use_fixed_reset_state_ids:
            reset_state_ids = self.reset_state_ids[ids]
        self._start_envs()
        observations, infos = self.env.reset(
            id=ids, seed=seed, reset_state_ids=reset_state_ids
        )
        for i, obs, info in zip(ids, observations, infos, strict=True):
            self._observations[i], self._infos[i] = obs, info
            self.policy_queries[i] = 0
            self.query_at_success[i] = None
            self._episode_recorded[i] = False
            self._terminated[i] = self._truncated[i] = False
            self._initialized[i] = True
        self.is_start = not self._initialized.all()
        return self._batch_obs(ids), self._wrap_info(ids)

    def step(self, actions, auto_reset: bool = True) -> tuple:
        """Execute absolute targets [N,J], then optionally reset completed scenes."""
        actions = torch.as_tensor(actions).unsqueeze(1)
        obs, reward, terminated, truncated, info = self._execute_chunk(
            actions, auto_reset=auto_reset and self.auto_reset
        )
        return obs[-1], reward[:, 0], terminated[:, 0], truncated[:, 0], info[-1]

    def chunk_step(self, actions) -> tuple:
        """Return post-action observations and outcome tensors [N,C].

        With ``skip_intermediate_renders``, return one observation batch at
        the chunk boundary; otherwise return C batches, one per action.
        """
        return self._execute_chunk(actions, auto_reset=self.auto_reset)

    def _execute_chunk(self, actions, *, auto_reset: bool) -> tuple:
        positions = (
            torch.as_tensor(actions).detach().to(dtype=torch.float32).cpu().numpy()
        )
        width = self.spec["action_dim"]
        if (
            positions.ndim != 3
            or positions.shape[0] != self.num_envs
            or positions.shape[2] != width
            or positions.shape[1] < 1
        ):
            raise ValueError(
                f"Expected actions [{self.num_envs},C,{width}] with C>0, got {positions.shape}"
            )
        if not np.isfinite(positions).all():
            raise ValueError("Expected finite Bench2Dex joint targets")
        if self.is_start:
            ids = np.flatnonzero(~self._initialized)
            self.reset(env_ids=ids if len(ids) else None)
        count = positions.shape[1]
        observations, infos = [], []
        rewards = torch.zeros((self.num_envs, count), dtype=torch.float32)
        terminated = torch.zeros((self.num_envs, count), dtype=torch.bool)
        truncated = torch.zeros_like(terminated)
        valid = torch.zeros_like(terminated)
        ids = torch.where(~(self._terminated | self._truncated))[0].tolist()
        commands = [positions[i] for i in ids]
        transitions = self.env.chunk_step(
            commands,
            env_ids=ids,
            capture_intermediate_observations=not self.skip_intermediate_renders,
        )
        all_ids = list(range(self.num_envs))
        newly_finished: list[int] = []
        for t in range(count):
            for i, scene_transitions in zip(ids, transitions, strict=True):
                if t >= len(scene_transitions):
                    continue
                obs, reward, term, trunc, info = scene_transitions[t]
                if obs is not None:
                    self._observations[i] = obs
                self._infos[i] = info
                self._terminated[i], self._truncated[i] = bool(term), bool(trunc)
                rewards[i, t] = float(reward) * self.reward_coef
                valid[i, t] = info["action_steps"] > 0
                if t == 0 and valid[i, t]:
                    self.policy_queries[i] += 1
                if self.query_at_success[i] is None and info["success_once"]:
                    self.query_at_success[i] = int(self.policy_queries[i])
                if "metrics" in info:
                    info["metrics"] = dict(
                        info["metrics"], policy_query_count=int(self.policy_queries[i])
                    )
                if not self._episode_recorded[i] and (term or trunc):
                    newly_finished.append(i)
                    if self.results is not None:
                        self.results.append(
                            info, int(self.policy_queries[i]), self.query_at_success[i]
                        )
                    self._episode_recorded[i] = True
                    if self.is_eval:
                        self._round_episodes_completed += 1
            if not self.skip_intermediate_renders or t == count - 1:
                observations.append(self._batch_obs(all_ids))
            finished_scope = (
                newly_finished if (self.is_eval or self.auto_reset) else None
            )
            info = self._wrap_info(all_ids, finished_env_ids=finished_scope)
            info["action_steps"] = valid[:, t].to(torch.int64)
            infos.append(info)
            terminated[:, t] = self._terminated
            truncated[:, t] = self._truncated
        done = terminated.any(dim=1) | truncated.any(dim=1)
        chunk_info = {"valid_action_mask": valid}
        infos[-1] = dict(infos[-1], **chunk_info)
        if auto_reset and done.any():
            final_obs, final_info = observations[-1], copy.deepcopy(infos[-1])
            self.reset(env_ids=torch.where(done)[0])
            ids = list(range(self.num_envs))
            observations[-1] = self._batch_obs(ids)
            infos[-1] = dict(
                self._wrap_info(ids),
                action_steps=valid[:, -1].to(torch.int64),
                final_observation=final_obs,
                final_info=final_info,
                _final_observation=done.clone(),
                _final_info=done.clone(),
                **chunk_info,
            )
            terminated[:, -1], truncated[:, -1] = (
                terminated.any(dim=1),
                truncated.any(dim=1),
            )
            terminated[:, :-1] = False
            truncated[:, :-1] = False
        return observations, rewards, terminated, truncated, infos

    def update_reset_state_ids(self) -> None:
        """Select the next scene per group for the following rollout."""
        if not self.use_fixed_reset_state_ids:
            return
        num_groups = self.num_envs // self.group_size
        self.reset_state_ids = np.repeat(
            np.arange(num_groups, dtype=np.int64) + self._next_reset_state_id,
            self.group_size,
        )
        self._next_reset_state_id += self._reset_state_stride

    def offload(self) -> None:
        """Release simulator GPU resources after all initialized episodes end.

        Close and join this environment's simulator children, retaining episode
        cursors and parent-side results on CPU. The next reset creates a new
        pool with the same shard assignments and next-episode indices.

        Raises:
            RuntimeError: An initialized episode is still in progress. Live
                physics state cannot be restored after process shutdown.
        """
        if self.env is None:
            return
        active = self._initialized & ~(
            self._terminated.numpy() | self._truncated.numpy()
        )
        if active.any():
            raise RuntimeError(
                "Bench2Dex offload requires completed episodes; "
                "use auto_reset=false and a full episode rollout budget"
            )
        self._episode_indices = self.env.get_env_attr("episode_index")
        pids = [worker.process.pid for worker in self.env.workers]
        try:
            self.env.close()
        finally:
            self.env = None
            self._initialized[:] = False
            self.is_start = True
        get_logger().info("Bench2Dex simulator pool offloaded: exited_pids=%s", pids)

    def close(self) -> None:
        """Permanently close owned simulators; subsequent reset is invalid."""
        self._closed = True
        if self.env is not None and not self.env.is_closed:
            self.env.close()
        self.env = None
