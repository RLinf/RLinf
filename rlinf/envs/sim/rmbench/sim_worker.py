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


"""Subprocess worker hosting an RMBench SAPIEN/CuRobo simulator instance."""

import ctypes
import json
import os
import random
import signal
import sys
from collections import deque
from multiprocessing.connection import Connection
from typing import Any

import numpy as np

from rlinf.envs.utils import (
    parse_short_memory_config,
    sample_short_memory_frames,
    short_memory_window_capacity,
)
from rlinf.utils.logging import get_logger

MAX_SEED_SCREEN_ATTEMPTS = 1000
_PR_SET_PDEATHSIG = 1


class RMBenchSimulator:
    """Own an RMBench task in the simulator's Python environment."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        from scripts.eval_policy_xpolicylab import (
            UnStableError,
            class_decorator,
            generate_episode_descriptions,
            load_task_args,
        )

        self.task_name = cfg["task_name"]
        self.instruction_type = cfg["instruction_type"]
        self.episodes = cfg["episodes"]
        self.max_episode_steps = cfg["max_episode_steps"]
        self.max_seed_screen_attempts = int(
            cfg.get("max_seed_screen_attempts", MAX_SEED_SCREEN_ATTEMPTS)
        )
        if self.max_seed_screen_attempts <= 0:
            raise ValueError(
                "RMBench expects max_seed_screen_attempts > 0, "
                f"got {self.max_seed_screen_attempts}."
            )
        self.record_video = cfg["record_video"]
        self.seed = 100_000 * (1 + cfg["seed"])
        self.episode = 0
        self.active = False
        self._unstable_error = UnStableError
        self._generate_descriptions = generate_episode_descriptions
        random.seed(self.seed)
        self.args, _ = load_task_args(
            {"task_name": self.task_name, "policy_name": "RLinf"}
        )
        self.args.update(eval_mode=True, render_freq=0)
        self.args["data_type"].update(endpose=False, third_view=False)
        self.task = class_decorator(self.task_name)
        self.history = None
        if (parsed_sm := parse_short_memory_config(cfg["short_memory"])) is not None:
            self.history_length, self.stride, self.history_fps = parsed_sm
            self.history = deque(
                maxlen=short_memory_window_capacity(self.history_length, self.stride)
            )

    def reset(self) -> dict[str, Any]:
        """Screen seeds with the expert and recreate the accepted scene."""
        self.close()
        start_seed = self.seed
        for _ in range(self.max_seed_screen_attempts):
            seed = self.seed
            self.seed += 1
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
        self.instruction = str(np.random.choice(descriptions[0][self.instruction_type]))
        self.task.set_instruction(instruction=self.instruction)
        self.episode += 1
        get_logger().info("RMBench episode %d, seed %d", self.episode, seed)
        if self.history is not None:
            self.history.clear()
        self.observation = self._observe()
        return self.observation

    def chunk_step(
        self, actions: np.ndarray
    ) -> tuple[
        list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray, dict[str, Any]
    ]:
        """Execute native joint targets through the episode boundary."""
        shape = (1, len(actions))
        rewards = np.zeros(shape, dtype=np.float32)
        terminations = np.zeros(shape, dtype=np.bool_)
        truncations = np.zeros(shape, dtype=np.bool_)
        if not self.active:
            return [self.observation], rewards, terminations, truncations, {}

        limit = min(self.task.step_lim, self.max_episode_steps)
        infos = {}
        observations = []
        for i, action in enumerate(actions):
            previous_reward = self.task.max_reward
            self.task.take_action(action, action_type="qpos")
            rewards[0, i] = self.task.max_reward - previous_reward
            success = self.task.eval_success
            at_limit = self.task.take_action_cnt >= limit
            if success or at_limit:
                terminations[0, i] = success
                truncations[0, i] = not success and at_limit
                infos["episode"] = {
                    "success_once": np.array([success], dtype=np.bool_),
                    "max_reward": np.array([self.task.max_reward], dtype=np.float32),
                    "episode_len": np.array(
                        [self.task.take_action_cnt], dtype=np.int64
                    ),
                }
                break
            if (self.history is not None or self.record_video) and i + 1 < len(actions):
                main, _, _, _ = self._capture()
                if self.record_video:
                    observations.append({"main_images": main[None]})

        self.observation = self._observe()
        if infos:
            self.close()
        observations.append(self.observation)
        return observations, rewards, terminations, truncations, infos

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
        observation = {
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

    def close(self) -> None:
        """Release the current scene."""
        if self.active:
            self.active = False
            self.task.close_env(
                clear_cache=self.episode % self.args["clear_cache_freq"] == 0
            )


def _set_parent_death_signal() -> None:
    if sys.platform != "linux":
        return
    parent_pid = os.getppid()
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
    ]
    libc.prctl.restype = ctypes.c_int
    if libc.prctl(_PR_SET_PDEATHSIG, int(signal.SIGTERM), 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    if os.getppid() != parent_pid:
        os.kill(os.getpid(), signal.SIGTERM)


def run(connection: Connection, cfg: dict[str, Any]) -> None:
    """Serve the owning RMBench environment adapter."""
    simulator = RMBenchSimulator(cfg)
    try:
        connection.send("ready")
        while True:
            try:
                command, payload = connection.recv()
            except EOFError:
                break
            if command == "reset":
                connection.send(simulator.reset())
            elif command == "chunk_step":
                connection.send(simulator.chunk_step(payload))
            else:
                raise ValueError(f"Unknown RMBench simulator command {command!r}.")
    finally:
        simulator.close()


def main() -> None:
    """Run the simulator command loop in the benchmark's Python environment."""
    _set_parent_death_signal()
    with Connection(int(sys.argv[1])) as connection:
        run(connection, json.loads(sys.argv[2]))


if __name__ == "__main__":
    main()
