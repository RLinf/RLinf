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

import functools
import io
from typing import Any

import torch

from rlinf.envs.env import ActionContext
from rlinf.envs.sandbox.process import ProcessEnvGroup
from rlinf.envs.sim.maniskill.maniskill_env import ManiskillEnv
from rlinf.envs.sim.maniskill.utils import (
    get_batch_rng_state,
    set_batch_rng_state,
)
from rlinf.envs.utils import recursive_to_device


class EnvOffloadMixin:
    def get_state(self) -> bytes:
        pass

    def load_state(self, state: bytes):
        pass


class _ManiskillEnvCore(ManiskillEnv, EnvOffloadMixin):
    def set_attr(self, name: str, value: Any) -> None:
        setattr(self, name, value)

    def get_state(self) -> bytes:
        env_state = self.env.get_state()
        rng_state = {
            "_main_rng": self.env.unwrapped._main_rng,
            "_batched_main_rng": get_batch_rng_state(
                self.env.unwrapped._batched_main_rng
            ),
            "_main_seed": self.env.unwrapped._main_seed,
            "_episode_rng": self.env.unwrapped._episode_rng,
            "_batched_episode_rng": get_batch_rng_state(
                self.env.unwrapped._batched_episode_rng
            ),
            "_episode_seed": self.env.unwrapped._episode_seed,
        }
        action_space_state = {
            "action_space": self.env.unwrapped.action_space,
            "single_action_space": self.env.unwrapped.single_action_space,
            "_orig_single_action_space": self.env.unwrapped._orig_single_action_space,
        }
        physx_state = {
            "cuda_articulation_link_data": self.env.unwrapped.scene.px.cuda_articulation_link_data.torch().cpu(),
            "cuda_articulation_qacc": self.env.unwrapped.scene.px.cuda_articulation_qacc.torch().cpu(),
            "cuda_articulation_qf": self.env.unwrapped.scene.px.cuda_articulation_qf.torch().cpu(),
            "cuda_articulation_qpos": self.env.unwrapped.scene.px.cuda_articulation_qpos.torch().cpu(),
            "cuda_articulation_qvel": self.env.unwrapped.scene.px.cuda_articulation_qvel.torch().cpu(),
            "cuda_articulation_target_qpos": self.env.unwrapped.scene.px.cuda_articulation_target_qpos.torch().cpu(),
            "cuda_articulation_target_qvel": self.env.unwrapped.scene.px.cuda_articulation_target_qvel.torch().cpu(),
            "cuda_rigid_body_data": self.env.unwrapped.scene.px.cuda_rigid_body_data.torch().cpu(),
            "cuda_rigid_dynamic_data": self.env.unwrapped.scene.px.cuda_rigid_dynamic_data.torch().cpu(),
        }

        user_defined_task_reset_states = getattr(self.env, "task_reset_states", {})
        for key, value in user_defined_task_reset_states.items():
            if torch.is_tensor(value):
                user_defined_task_reset_states[key] = value.cpu()

        user_defined_task_metric_states = getattr(self.env, "task_metric_states", {})

        simulator_state = {
            "sim_state": env_state,
            "sim_timestep": self.env.unwrapped.scene.get_timestep(),
            "elapsed_steps": self.env.unwrapped._elapsed_steps.cpu(),
            "rng_state": rng_state,
            "action_space_state": action_space_state,
            "prev_step_reward": self.prev_step_reward.cpu(),
            "reset_state_ids": self.reset_state_ids.cpu(),
            "generator_state": self._generator.get_state(),
            "is_start": self.is_start,
            "_init_raw_obs": self.env.unwrapped._init_raw_obs,
            "agent_controller_state": recursive_to_device(
                self.env.agent.controller.get_state(), "cpu"
            ),
            "physx_state": physx_state,
            "user_defined_task_reset_states": user_defined_task_reset_states,
            "user_defined_task_metric_states": recursive_to_device(
                user_defined_task_metric_states, "cpu"
            ),
        }

        if self.record_metrics:
            simulator_state.update(
                {
                    "success_once": self.success_once.cpu(),
                    "fail_once": self.fail_once.cpu(),
                    "returns": self.returns.cpu(),
                }
            )
        buffer = io.BytesIO()
        torch.save(simulator_state, buffer)

        # force refresh GPU state
        self.env.unwrapped.scene._gpu_apply_all()
        self.env.unwrapped.scene.px.gpu_update_articulation_kinematics()
        self.env.unwrapped.scene._gpu_fetch_all()

        return buffer.getvalue()

    def load_state(self, state_buffer: bytes):
        """Load simulator state from bytes buffer."""

        buffer = io.BytesIO(state_buffer)
        state = torch.load(buffer, map_location="cpu", weights_only=False)

        options = {
            "reconfigure": False,
        }
        for key, value in state["user_defined_task_reset_states"].items():
            options[key] = value.to(self.env.device)

        self.env.reset(seed=self.seed, options=options)

        self.env.set_state(state["sim_state"])

        self.env.unwrapped.scene.set_timestep(state["sim_timestep"])
        self.env.unwrapped._elapsed_steps = state["elapsed_steps"].to(
            self.env.unwrapped.device
        )
        controller_state = recursive_to_device(
            state["agent_controller_state"], self.env.device
        )
        self.env.agent.controller.set_state(controller_state)

        # Restore RNG state
        rng_state = state["rng_state"]
        self.env.unwrapped._main_rng = rng_state["_main_rng"]
        self.env.unwrapped._batched_main_rng = set_batch_rng_state(
            rng_state["_batched_main_rng"]
        )
        self.env.unwrapped._main_seed = rng_state["_main_seed"]
        self.env.unwrapped._episode_rng = rng_state["_episode_rng"]
        self.env.unwrapped._batched_episode_rng = set_batch_rng_state(
            rng_state["_batched_episode_rng"]
        )
        self.env.unwrapped._episode_seed = rng_state["_episode_seed"]

        # Restore simulator task state
        self.prev_step_reward = state["prev_step_reward"].to(self.device)
        self.reset_state_ids = state["reset_state_ids"].to(self.device)
        self._generator.set_state(state["generator_state"])
        self.is_start = state["is_start"]

        task_metric_states = recursive_to_device(
            state["user_defined_task_metric_states"], self.device
        )
        for key, value in task_metric_states.items():
            setattr(self.env, key, value)

        if self.record_metrics and "success_once" in state:
            self.success_once = state["success_once"].to(self.device)
            self.fail_once = state["fail_once"].to(self.device)
            self.returns = state["returns"].to(self.device)


class ManiskillOffloadEnv(EnvOffloadMixin):
    """Proxy environment running ManiSkill in a respawnable :class:`ProcessEnvGroup`.

    Lifecycle:
    - ``offload()`` snapshots state via ``get_state()`` and exits the worker
      process to release 100% GPU memory.
    - ``onload()`` respawns the worker and restores state via ``load_state()``,
      or runs an initial reset when ``auto_reset`` is enabled without saved state.
    - Any env method call auto-onloads if the worker is currently offloaded.
    """

    _LOCAL_ATTRS = {
        "cfg",
        "num_envs",
        "seed_offset",
        "total_num_processes",
        "worker_info",
        "rpc_timeout_s",
        "_group",
        "_has_valid_state",
    }
    # Proxy lifecycle methods resolve locally instead of forwarding to the worker.
    _PROXY_METHODS = {
        "offload",
        "onload",
        "close",
        "get_state",
        "load_state",
        "get_wrapper_attr",
        "prepare_actions",
    }

    def __init__(
        self,
        cfg,
        num_envs,
        seed_offset,
        total_num_processes,
        worker_info,
        record_metrics=True,
        rpc_timeout_s: int = 120,
    ):
        del record_metrics
        self.cfg = cfg
        self.num_envs = num_envs
        self.seed_offset = seed_offset
        self.total_num_processes = total_num_processes
        self.worker_info = worker_info
        self.rpc_timeout_s = rpc_timeout_s
        self._has_valid_state = False
        self._group: ProcessEnvGroup[_ManiskillEnvCore] = ProcessEnvGroup(
            [
                functools.partial(
                    _ManiskillEnvCore,
                    cfg,
                    num_envs,
                    seed_offset,
                    total_num_processes,
                    worker_info,
                )
            ],
            offload="process_respawn",
            rpc_timeout_s=float(rpc_timeout_s),
            daemon=False,
        )
        self._bootstrap_if_needed()

    def _bootstrap_if_needed(self) -> None:
        # If no serialized state was restored, bootstrap with one reset so
        # auto-reset environments can step immediately after onload.
        if (not self._has_valid_state) and self.cfg.get("auto_reset", False):
            options = (
                {"reconfigure": False}
                if self.cfg.get("_reconfigure_on_full_reset", False)
                else None
            )
            self._group[0].reset(options=options)
            self._has_valid_state = True

    def _worker(self):
        if self._group.is_offloaded:
            self.onload()
        return self._group[0]

    def onload(self, force: bool = False):
        if not force and not self._group.is_offloaded:
            return
        if self._group.is_offloaded:
            self._has_valid_state = self._group.onload()
        self._bootstrap_if_needed()

    def offload(self, keep_state: bool = True):
        if self._group.is_offloaded or self._group.is_closed:
            return
        if keep_state:
            try:
                self._group.offload(keep_state=True)
                self._has_valid_state = True
                return
            except Exception:
                # Pre-reset ManiSkill scenes may not be serializable yet; still
                # release GPU memory by dropping the worker without state.
                pass
        self._has_valid_state = False
        self._group.offload(keep_state=False)

    def close(self):
        self._group.close()

    def get_state(self) -> bytes:
        return self._worker().get_state()

    def load_state(self, state: bytes):
        self._worker().load_state(state)
        self._has_valid_state = True

    def reset(self, *args, **kwargs):
        result = self._worker().reset(*args, **kwargs)
        self._has_valid_state = True
        return result

    def step(self, *args, **kwargs):
        return self._worker().step(*args, **kwargs)

    def chunk_step(self, chunk_actions):
        return self._worker().chunk_step(chunk_actions)

    def update_reset_state_ids(self):
        return self._worker().update_reset_state_ids()

    def capture_image(self, infos=None):
        return self._worker().capture_image(infos)

    def render(self, info, rew=None):
        return self._worker().render(info, rew)

    def sample_action_space(self):
        return self._worker().sample_action_space()

    def get_wrapper_attr(self, name: str):
        """Resolve attributes for gymnasium wrapper compatibility.

        ``RecordVideo`` and ``get_env_attr`` walk the wrapper stack via
        ``get_wrapper_attr``. Without this method, lookups fall through to
        ``__getattr__`` and are incorrectly forwarded to the worker process.
        """
        if name in self._LOCAL_ATTRS:
            return object.__getattribute__(self, name)
        if name in self._PROXY_METHODS or name in type(self).__dict__:
            return getattr(self, name)
        return self.__getattr__(name)

    async def wait_delay(self):
        """No-op: delays are sampled by ``InsertDelay`` wrappers, never here."""

    def insert_delay_metrics(self):
        """Report no recorded delays; samples live in ``InsertDelay`` wrappers."""
        return torch.tensor([], dtype=torch.float32)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )

        def method_proxy(*args, **kwargs):
            return getattr(self._worker(), name)(*args, **kwargs)

        return method_proxy

    def __setattr__(self, name, value):
        if name in self._LOCAL_ATTRS:
            super().__setattr__(name, value)
            return

        if name.startswith("_"):
            raise AttributeError(
                f"Cannot set private attribute '{name}' on offloaded environment"
            )
        self._worker().set_attr(name, value)

    @staticmethod
    def prepare_actions(raw_chunk_actions: Any, context: ActionContext) -> Any:
        """Delegate action adaptation to :meth:`ManiskillEnv.prepare_actions`."""
        return ManiskillEnv.prepare_actions(raw_chunk_actions, context)
