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

import asyncio

from omegaconf.omegaconf import DictConfig

from rlinf.envs.utils import get_env_attr
from rlinf.scheduler import Channel, Worker
from rlinf.workers.env.env_worker import EnvWorker


class AsyncEnvWorker(EnvWorker):
    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        self._interact_task: asyncio.Task = None
        self._env_future: asyncio.Future | None = None
        self._train_stop_task: asyncio.Task | None = None
        assert not (self.train_enable_offload or self.eval_enable_offload), (
            "Offload not supported in AsyncEnvWorker"
        )

    def _can_stop_train(self) -> bool:
        return bool(self.env_list) and all(
            get_env_attr(env, "supports_cooperative_stop", False)
            for env in self.env_list
        )

    def _call_stoppable(self, func, *args):
        try:
            return func(*args)
        except KeyboardInterrupt:
            if self._train_stop_task is None:
                raise

    async def _wait_env_call(self):
        try:
            result = await asyncio.shield(self._env_future)
            if self._train_stop_task is not None:
                raise asyncio.CancelledError
            return result
        finally:
            if self._env_future is not None and self._env_future.done():
                self._env_future = None

    async def init_worker(self):
        self._setup_envs()
        try:
            await self._call_train_env(self._init_env)
        except asyncio.CancelledError:
            if self._train_stop_task is None:
                raise

    async def _call_train_env(self, func, *args):
        if not self._can_stop_train():
            return func(*args)
        if self._train_stop_task is not None:
            raise asyncio.CancelledError
        self._env_future = asyncio.get_running_loop().run_in_executor(
            None, self._call_stoppable, func, *args
        )
        return await self._wait_env_call()

    @Worker.timer("interact")
    async def interact(
        self,
        input_channel: Channel,
        rollout_channel: Channel,
        reward_channel: Channel | None,
        metric_channel: Channel,
    ):
        assert self._interact_task is None or self._interact_task.done(), (
            "Previous interact task is still running while a new interact call is made."
        )
        self._interact_task = asyncio.create_task(
            self._interact(
                input_channel,
                rollout_channel,
                reward_channel,
                metric_channel,
            )
        )
        try:
            await self._interact_task
        except asyncio.CancelledError:
            pass

    async def _interact(
        self,
        input_channel: Channel,
        rollout_channel: Channel,
        reward_channel: Channel | None,
        metric_channel: Channel,
    ):
        while True:
            env_metrics = await self._run_interact_once(
                input_channel,
                rollout_channel,
                reward_channel,
                cooperative_yield=True,
            )

            env_metrics = {f"env/{k}": v for k, v in env_metrics.items()}
            env_interact_time_metrics = self.pop_execution_times()
            env_interact_time_metrics = {
                f"time/env/{k}": v for k, v in env_interact_time_metrics.items()
            }
            metrics = {
                "rank": self._rank,
                "env": env_metrics,
                "time": env_interact_time_metrics,
            }
            metric_channel.put(metrics, async_op=True)

    async def close_train_envs(self) -> bool:
        if not self._can_stop_train():
            return False
        await self.stop()
        return True

    async def stop(self):
        if self._can_stop_train():
            if self._train_stop_task is None:
                self._train_stop_task = asyncio.create_task(self._stop_train())
            await asyncio.shield(self._train_stop_task)
        elif self._interact_task is not None and not self._interact_task.done():
            self._interact_task.cancel()

    async def _stop_train(self):
        await self._close_envs(
            self.env_list,
            (self._env_future, self._interact_task),
            cancel_task=self._interact_task,
            raise_pending_errors=True,
        )
        self.log_info("Training environments closed.")
