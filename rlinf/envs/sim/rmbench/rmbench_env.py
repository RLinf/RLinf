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


"""RLinf adapter for the RMBench SAPIEN/CuRobo simulator."""

import contextlib
import os
import random
import sys
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils._pytree import tree_map_only

from rlinf.envs.process import ProcessConfig
from rlinf.envs.utils import (
    parse_short_memory_config,
    sample_short_memory_frames,
    short_memory_window_capacity,
)
from rlinf.utils.logging import get_logger

MAX_SEED_SCREEN_ATTEMPTS = 1000


class RMBenchEnv:
    """Run serial RMBench episodes in the simulator's Python environment."""

    def __init__(
        self,
        cfg: DictConfig,
        num_envs: int,
        seed_offset: int,
        total_num_processes: int,
        worker_info: Any,
    ) -> None:
        del seed_offset, worker_info
        self.active = False
        self._added_sys_path = False
        self._rmbench_path: Path | None = None
        if num_envs != 1 or total_num_processes != 1:
            raise ValueError(
                "RMBench expects one environment and one worker to preserve seed "
                f"order, got {num_envs} environments and {total_num_processes} workers."
            )
        if cfg.auto_reset or cfg.ignore_terminations:
            raise ValueError(
                "RMBench expects auto_reset=false and ignore_terminations=false, "
                f"got {cfg.auto_reset} and {cfg.ignore_terminations}."
            )
        if cfg.max_episode_steps is None or cfg.max_episode_steps <= 0:
            raise ValueError(
                f"RMBench expects max_episode_steps > 0, got {cfg.max_episode_steps}."
            )
        max_rollout_steps = cfg.get("max_steps_per_rollout_epoch")
        if max_rollout_steps is not None and max_rollout_steps < cfg.max_episode_steps:
            raise ValueError(
                "RMBench expects max_steps_per_rollout_epoch >= max_episode_steps so "
                f"episodes finish and report metrics, got {max_rollout_steps} < "
                f"{cfg.max_episode_steps}."
            )
        parsed_sm = parse_short_memory_config(cfg.get("short_memory"))

        params = cfg.init_params
        if "sim_python" in params:
            raise ValueError(
                "RMBench no longer supports init_params.sim_python; "
                "set env.eval.python to the simulator venv Python executable instead."
            )
        max_seed_screen_attempts = int(
            params.get("max_seed_screen_attempts", MAX_SEED_SCREEN_ATTEMPTS)
        )
        if max_seed_screen_attempts <= 0:
            raise ValueError(
                "RMBench expects max_seed_screen_attempts > 0, "
                f"got {max_seed_screen_attempts}."
            )
        rmbench_path = Path(params.rmbench_path).expanduser().resolve()
        for relative_path in ("assets/embodiments/aloha-agilex", "assets/objects"):
            if not (rmbench_path / relative_path).is_dir():
                raise FileNotFoundError(
                    f"Missing RMBench assets at {rmbench_path / relative_path}. "
                    "Run bash scripts/_download_assets.sh from the RMBench checkout."
                )

        self.cfg = cfg
        self.num_envs = num_envs
        self.seed = int(cfg.seed)
        self._next_seed = 100_000 * (1 + self.seed)
        self._rng = random.Random(self._next_seed)
        self.is_start = True
        self.task_name = params.task_name
        self.instruction_type = params.instruction_type
        self.episodes = cfg.rollout_epoch
        self.max_episode_steps = cfg.max_episode_steps
        self.max_seed_screen_attempts = max_seed_screen_attempts
        self.record_video = bool(cfg.video_cfg.save_video)
        self.episode = 0
        self._observation: dict[str, Any] | None = None
        self.history = None
        if parsed_sm is not None:
            self.history_length, self.stride, self.history_fps = parsed_sm
            self.history = deque(
                maxlen=short_memory_window_capacity(self.history_length, self.stride)
            )

        self._rmbench_path = rmbench_path
        rmbench_path_str = str(rmbench_path)
        if rmbench_path_str not in sys.path:
            sys.path.insert(0, rmbench_path_str)
            self._added_sys_path = True
        try:
            ProcessConfig.apply_software_render_env("vulkan", total_local_workers=1)
            with self._rmbench_cwd():
                from scripts.eval_policy_xpolicylab import (
                    UnStableError,
                    class_decorator,
                    generate_episode_descriptions,
                    load_task_args,
                )

                self._unstable_error = UnStableError
                self._generate_descriptions = generate_episode_descriptions
                self.args, _ = load_task_args(
                    {"task_name": self.task_name, "policy_name": "RLinf"}
                )
                self.args.update(eval_mode=True, render_freq=0)
                self.args["data_type"].update(endpose=False, third_view=False)
                self.task = class_decorator(self.task_name)
        except BaseException:
            self.close()
            raise

    @contextlib.contextmanager
    def _rmbench_cwd(self) -> Iterator[None]:
        assert self._rmbench_path is not None
        previous_cwd = Path.cwd()
        if previous_cwd == self._rmbench_path:
            yield
            return
        os.chdir(self._rmbench_path)
        try:
            yield
        finally:
            os.chdir(previous_cwd)

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Screen seeds with the expert and recreate the accepted scene."""
        self._release_scene()
        start_seed = self._next_seed
        with self._rmbench_cwd():
            for _ in range(self.max_seed_screen_attempts):
                seed = self._next_seed
                self._next_seed += 1
                try:
                    self.task.setup_demo(
                        now_ep_num=self.episode, seed=seed, is_test=True, **self.args
                    )
                    expert_info = self.task.play_once()
                except self._unstable_error:
                    continue
                finally:
                    self.task.close_env()
                if not (self.task.plan_success and self.task.check_success()):
                    continue
                try:
                    self.task.setup_demo(
                        now_ep_num=self.episode, seed=seed, is_test=True, **self.args
                    )
                except self._unstable_error:
                    self.task.close_env()
                    continue
                self.active = True
                break
            else:
                raise RuntimeError(
                    f"RMBench expert failed to find a valid seed for task "
                    f"{self.task_name!r} after {self.max_seed_screen_attempts} "
                    f"attempts starting from seed {start_seed}."
                )

            descriptions = self._generate_descriptions(
                self.task_name, [expert_info["info"]], self.episodes
            )
            self.instruction = str(
                self._rng.choice(descriptions[0][self.instruction_type])
            )
            self.task.set_instruction(instruction=self.instruction)
            self.episode += 1
            get_logger().info("RMBench episode %d, seed %d", self.episode, seed)
            if self.history is not None:
                self.history.clear()
            self._observation = self._observe()
        return tree_map_only(np.ndarray, torch.from_numpy, self._observation), {}

    def chunk_step(self, chunk_actions: np.ndarray | torch.Tensor) -> tuple:
        """Execute a chunk of Aloha joint and gripper targets."""
        actions = chunk_actions[0]
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().cpu().numpy()
        else:
            actions = np.asarray(actions)

        shape = (1, len(actions))
        rewards = np.zeros(shape, dtype=np.float32)
        terminations = np.zeros(shape, dtype=np.bool_)
        truncations = np.zeros(shape, dtype=np.bool_)
        if not self.active:
            return (
                [tree_map_only(np.ndarray, torch.from_numpy, self._observation)],
                torch.from_numpy(rewards),
                torch.from_numpy(terminations),
                torch.from_numpy(truncations),
                [{}],
            )

        limit = min(self.task.step_lim, self.max_episode_steps)
        info: dict[str, Any] = {}
        observations: list[dict[str, Any]] = []
        with self._rmbench_cwd():
            for i, action in enumerate(actions):
                previous_reward = self.task.max_reward
                self.task.take_action(action, action_type="qpos")
                rewards[0, i] = self.task.max_reward - previous_reward
                success = self.task.eval_success
                at_limit = self.task.take_action_cnt >= limit
                if success or at_limit:
                    terminations[0, i] = success
                    truncations[0, i] = not success and at_limit
                    info["episode"] = {
                        "success_once": np.array([success], dtype=np.bool_),
                        "max_reward": np.array(
                            [self.task.max_reward], dtype=np.float32
                        ),
                        "episode_len": np.array(
                            [self.task.take_action_cnt], dtype=np.int64
                        ),
                    }
                    break
                if (self.history is not None or self.record_video) and i + 1 < len(
                    actions
                ):
                    main, _, _, _ = self._capture()
                    if self.record_video:
                        observations.append({"main_images": main[None]})

            self._observation = self._observe()
            if info:
                self._release_scene()
            observations.append(self._observation)

        return (
            tree_map_only(np.ndarray, torch.from_numpy, observations),
            torch.from_numpy(rewards),
            torch.from_numpy(terminations),
            torch.from_numpy(truncations),
            [{} for _ in observations[:-1]]
            + [tree_map_only(np.ndarray, torch.from_numpy, info)],
        )

    def step(self, actions: np.ndarray | torch.Tensor) -> tuple:
        """Execute one joint target per environment."""
        observations, rewards, terminations, truncations, infos = self.chunk_step(
            actions[:, None, :]
        )
        return (
            observations[-1],
            rewards[:, 0],
            terminations[:, 0],
            truncations[:, 0],
            infos[-1],
        )

    def update_reset_state_ids(self) -> None:
        """RMBench advances through accepted seeds during reset."""

    def _capture(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        raw = self.task.get_obs()
        cameras = raw["observation"]
        main = cameras["head_camera"]["rgb"]
        left = cameras["left_camera"]["rgb"]
        right = cameras["right_camera"]["rgb"]
        if self.history is not None:
            self.history.append((main, left, right))
        return main, left, right, raw["joint_action"]["vector"]

    def _observe(self) -> dict[str, Any]:
        main, left, right, state = self._capture()
        observation: dict[str, Any] = {
            "main_images": main[None],
            "wrist_images": np.stack((left, right))[None],
            "states": np.asarray(state, dtype=np.float32)[None],
            "task_descriptions": [self.instruction],
        }
        if self.history is not None:
            n = self.history_length
            frames, missing, frame_mask, time_offsets = sample_short_memory_frames(
                self.history, n, self.stride, self.history_fps
            )
            main_history = np.zeros((1, n, *main.shape), dtype=main.dtype)
            wrist_history = np.zeros((1, n, 2, *left.shape), dtype=left.dtype)
            for i, (head, left_wrist, right_wrist) in enumerate(frames, start=missing):
                main_history[0, i] = head
                wrist_history[0, i, 0] = left_wrist
                wrist_history[0, i, 1] = right_wrist
            observation["history"] = {
                "main_images": main_history,
                "wrist_images": wrist_history,
                "frame_mask": frame_mask[None],
                "time_offsets": time_offsets[None],
            }
        return observation

    def _release_scene(self) -> None:
        if self.active:
            self.active = False
            with self._rmbench_cwd():
                self.task.close_env(
                    clear_cache=self.episode % self.args["clear_cache_freq"] == 0
                )

    def close(self) -> None:
        """Release the current scene and restore ``sys.path``."""
        try:
            self._release_scene()
        finally:
            if self._added_sys_path and self._rmbench_path is not None:
                rmbench_path_str = str(self._rmbench_path)
                with contextlib.suppress(ValueError):
                    sys.path.remove(rmbench_path_str)
                self._added_sys_path = False
