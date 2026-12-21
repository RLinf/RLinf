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

from omegaconf import DictConfig, OmegaConf

from rlinf.envs import EnvRegistry, SupportedEnvType
from rlinf.envs.utils import get_env_attr
from rlinf.scheduler import Channel, Worker
from rlinf.workers.env.env_worker import EnvWorker


class AsyncEnvWorker(EnvWorker):
    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        self._interact_task: asyncio.Task | None = None
        self._env_future: asyncio.Future | None = None
        self._train_stop_task: asyncio.Task | None = None
        self._train_stop_requested: bool = False
        self._envs_ready: bool = False
        assert not (self.train_enable_offload or self.eval_enable_offload), (
            "Offload not supported in AsyncEnvWorker"
        )

    def _can_stop_train(self) -> bool:
        return bool(self.env_list) and all(
            get_env_attr(env, "supports_cooperative_stop", False)
            for env in self.env_list
        )

    def cooperative_stop_targets(self) -> tuple[bool, bool]:
        """Return the training and evaluation tasks' stop capabilities."""
        if self._envs_ready:
            train, eval_ = self._can_stop_train(), self.supports_cooperative_stop()
            if (self.enable_train and not train) or (self.enable_eval and not eval_):
                return False, False
            return train, eval_
        targets = []
        for assignment in (self.train_assignment, self.eval_assignment):
            if assignment is None:
                targets.append(False)
                continue
            cfg = assignment.cfg
            env_dir = cfg.get("dir") or self.cfg.env.get("dir") or ".rlinf"
            env_type = EnvRegistry.resolve_supported_env_type(
                cfg.env_type, env_dir=env_dir
            )
            if env_type is not SupportedEnvType.REAL:
                return False, False
            from rlinf.envs.real.registry import task_supports_cooperative_stop

            task_id = OmegaConf.select(cfg, "init_params.id")
            if not task_supports_cooperative_stop(task_id):
                return False, False
            targets.append(True)
        return tuple(targets)

    def _call_stoppable(self, func, args, kwargs):
        try:
            return func(*args, **kwargs)
        except KeyboardInterrupt as exc:
            if not self._train_stop_requested:
                # Re-raising KeyboardInterrupt into an asyncio task kills Ray's
                # AsyncIO loop thread; report unexpected interrupts as Exception.
                detail = f": {exc}" if str(exc) else "."
                raise RuntimeError(f"Environment interrupted{detail}") from exc

    async def _wait_env_call(self):
        try:
            result = await asyncio.shield(self._env_future)
            if self._train_stop_requested:
                raise asyncio.CancelledError
            return result
        finally:
            if self._env_future is not None and self._env_future.done():
                self._env_future = None

    async def init_worker(self):
        await self._sync_setup_barrier(async_op=True).async_wait()
        if self._train_stop_requested or self.should_stop:
            return
        train, eval_ = self.cooperative_stop_targets()
        if (not self.enable_train or train) and (not self.enable_eval or eval_):
            self._setup_future = asyncio.get_running_loop().run_in_executor(
                None, self._setup_envs
            )
            try:
                await asyncio.shield(self._setup_future)
            finally:
                if self._setup_future.done():
                    self._setup_future = None
        else:
            self._setup_envs()
        self._envs_ready = True
        await asyncio.sleep(0)
        if self._train_stop_requested or self._train_stop_task is not None:
            await self.close_train_envs()
            if self.should_stop and self.supports_cooperative_stop():
                await self.close_eval_envs()
            return
        if self.should_stop:
            if self.supports_cooperative_stop():
                await self.close_eval_envs()
            return
        try:
            await self._call_train_env(self._init_env)
        except asyncio.CancelledError:
            if not self._train_stop_requested:
                raise

    async def _call_train_env(self, func, *args, **kwargs):
        if not self._can_stop_train():
            return func(*args, **kwargs)
        if self._train_stop_requested or self._train_stop_task is not None:
            raise asyncio.CancelledError
        self._env_future = asyncio.get_running_loop().run_in_executor(
            None, self._call_stoppable, func, args, kwargs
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
        if self._train_stop_requested:
            return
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

    async def close_train_envs(self) -> bool | None:
        self._train_stop_requested = True
        if self._setup_future is not None:
            await asyncio.wait([self._setup_future])
        if not self.env_list:
            return None
        if not self._can_stop_train():
            return False
        await self.stop()
        return True

    async def stop(self):
        self._train_stop_requested = True
        if self._can_stop_train():
            if self._train_stop_task is None:
                self._train_stop_task = asyncio.create_task(self._stop_train())
            await asyncio.shield(self._train_stop_task)
        elif self._interact_task is not None and not self._interact_task.done():
            self._interact_task.cancel()

    async def _stop_train(self):
        try:
            await self._close_envs(
                self.env_list,
                (self._env_future, self._interact_task),
                cancel_tasks=(self._interact_task,),
            )
        finally:
            if self._env_future is not None and self._env_future.done():
                self._env_future = None
        self.log_info("Training environments closed.")
