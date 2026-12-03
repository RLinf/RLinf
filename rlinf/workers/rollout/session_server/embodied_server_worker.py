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

"""Embodied session server mediating between EnvWorker, SGLang, and Actor.

Owns the model-specific :class:`SGLangEmbodiedAdapter` plugin, receives
environment observations over RLinf channels, dispatches HTTP generation
requests to an SGLang router or directly across SGLang server instances,
returns action chunks to ``EnvWorker``, and publishes training trajectory
parts directly to ``actor_channel``.
"""

import asyncio
import time
from contextlib import asynccontextmanager
from typing import Any, Literal, Optional

import torch
from omegaconf import DictConfig

from rlinf.data.schema.embodied_types import (
    PolicyInput,
    PolicyOutput,
    PolicyPart,
    split_batch_value,
)
from rlinf.scheduler import Channel, Cluster, Worker
from rlinf.utils.obs_compression import decompress_obs, infer_obs_batch_size
from rlinf.utils.placement import EmbodiedComponentPlacement
from rlinf.workers.rollout.session_server.server_worker import SessionServerWorker


class EmbodiedSessionServerWorker(SessionServerWorker):
    """Data-plane session server for SGLang-backed embodied training and eval."""

    def __init__(
        self,
        config: DictConfig,
        config_rollout: Optional[DictConfig] = None,
    ):
        super().__init__(config)
        self.cfg = config
        self.cfg_rollout = (
            config_rollout if config_rollout is not None else config.rollout
        )
        self.model_cfg = self.cfg_rollout.model
        self.model_type = str(getattr(self.model_cfg, "model_type", "")).lower()
        self.sglang_adapter = None
        self._placement = EmbodiedComponentPlacement(config, Cluster())
        self.only_eval = bool(
            config.runner.get("only_eval", False)
            or config.runner.get("task_type") == "embodied_eval"
        )
        assert not config.runner.get("enable_decoupled_mode", False), (
            "EmbodiedSessionServerWorker does not support runner.enable_decoupled_mode"
        )

        eval_env_cfg = config.env.get("eval", None)
        self.num_pipeline_stages = int(config.rollout.pipeline_stage_num)
        total_eval = int(eval_env_cfg.total_num_envs) if eval_env_cfg else 0
        self.eval_batch_size = (
            total_eval // self.num_pipeline_stages
            if self.num_pipeline_stages
            else total_eval
        )
        self.eval_rollout_epoch = int(eval_env_cfg.rollout_epoch) if eval_env_cfg else 1
        if eval_env_cfg is not None:
            self.n_eval_chunk_steps = int(
                eval_env_cfg.max_steps_per_rollout_epoch
            ) // int(self.model_cfg.num_action_chunks)
        else:
            self.n_eval_chunk_steps = 0

        if not self.only_eval:
            train_env_cfg = config.env.train
            self.rollout_epoch = int(train_env_cfg.rollout_epoch)
            self.train_batch_size = (
                int(train_env_cfg.total_num_envs) // self.num_pipeline_stages
            )
            self.n_train_chunk_steps = int(
                train_env_cfg.max_steps_per_rollout_epoch
            ) // int(self.model_cfg.num_action_chunks)
            self.collect_prev_infos = config.rollout.get("collect_prev_infos", True)
            self.collect_transitions = config.rollout.get("collect_transitions", False)

        self._http_timeout_s = 120.0
        self._http_max_retries = 5 if self.only_eval else 0
        self._http_retry_backoff_s = 1.0
        self._max_concurrent_requests = 2
        self._stopping = False
        self._active_tasks: dict[asyncio.Task, int] = {}

    @asynccontextmanager
    async def _track_active_task(self):
        if self._stopping:
            raise RuntimeError(
                "EmbodiedSessionServerWorker is stopping; refusing new rollout work"
            )
        task = asyncio.current_task()
        if task is not None:
            self._active_tasks[task] = self._active_tasks.get(task, 0) + 1
        try:
            yield
        finally:
            if task is not None:
                remaining = self._active_tasks.get(task, 0) - 1
                if remaining > 0:
                    self._active_tasks[task] = remaining
                else:
                    self._active_tasks.pop(task, None)

    async def _on_stop(self) -> None:
        """Cancel and drain active rollout tasks before closing backend clients."""
        self._stopping = True
        current = asyncio.current_task()
        tasks = [
            task
            for task in list(self._active_tasks)
            if not task.done() and task is not current
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def init_worker(self) -> None:
        """Load the model adapter plugin and validate HTTP serving parameters."""
        adapter_cls = None
        if self.model_type:
            from rlinf.models.embodiment.sglang_adapter import (
                get_sglang_adapter_cls,
            )

            adapter_cls = get_sglang_adapter_cls(self.model_type)
        if adapter_cls is None:
            raise RuntimeError(
                f"no sglang adapter registered for model_type "
                f"'{self.model_type}'; cannot run the embodied sglang path"
            )
        self.sglang_adapter = adapter_cls(self.cfg, self._rank)
        if not self.only_eval:
            self.sglang_adapter.validate_training(self.cfg)
            torch.manual_seed(int(self.model_cfg.get("seed", 1140)) + self._rank)

        sglang_cfg = self.cfg_rollout.sglang
        if bool(sglang_cfg.get("launch_router", False)) and not getattr(
            self.sglang_adapter, "supports_router", True
        ):
            raise ValueError(
                f"{type(self.sglang_adapter).__name__} maintains per-server session "
                "state and does not support rollout.sglang.launch_router=true"
            )
        self._http_timeout_s = float(
            sglang_cfg.get("http_timeout_s", sglang_cfg.get("timeout_s", 120.0))
        )
        self._http_max_retries = int(
            sglang_cfg.get("http_max_retries", 5 if self.only_eval else 0)
        )
        self._http_retry_backoff_s = float(sglang_cfg.get("http_retry_backoff_s", 1.0))
        configured_concurrency = sglang_cfg.get("max_concurrent_requests")
        default_concurrency = max(
            2,
            self._placement.get_world_size("rollout")
            * self._placement.rollout_dp_size
            * 2,
        )
        self._max_concurrent_requests = (
            default_concurrency
            if configured_concurrency is None
            else int(configured_concurrency)
        )
        if self._max_concurrent_requests < 1:
            raise ValueError("SGLang max_concurrent_requests must be positive")
        if not self.only_eval and self._http_max_retries != 0:
            raise ValueError("SGLang training requires http_max_retries=0")

    async def set_backend_endpoints(
        self,
        *,
        router_url: Optional[str] = None,
        server_urls: Optional[list[str]] = None,
        keepalive_timeout: float = 4.0,
    ) -> None:
        await super().set_backend_endpoints(
            router_url=router_url,
            server_urls=server_urls,
            keepalive_timeout=keepalive_timeout,
        )
        if self._backend_clients and getattr(self, "_rank", None) is not None:
            self._next_backend_index = self._rank % len(self._backend_clients)

    def get_required_router_paths(self) -> list[str]:
        """Return the router HTTP paths required by the active adapter and mode."""
        paths = [self.sglang_adapter.action_path]
        if not self.only_eval:
            rollout_path = getattr(self.sglang_adapter, "rollout_path", None)
            if rollout_path and rollout_path not in paths:
                paths.append(rollout_path)
        return paths

    @staticmethod
    def _infer_env_batch_size(obs_batch: dict[str, Any]) -> int:
        return infer_obs_batch_size(obs_batch)

    @staticmethod
    def _merge_obs_batches(obs_batches: list[dict[str, Any]]) -> dict[str, Any]:
        if not obs_batches:
            return {}
        obs_batches = [decompress_obs(batch) for batch in obs_batches]
        obs_dicts = [batch["obs"] if "obs" in batch else batch for batch in obs_batches]
        merged: dict[str, Any] = {}
        for key in obs_dicts[0].keys():
            values = [obs_dict[key] for obs_dict in obs_dicts]
            first = next((val for val in values if val is not None), None)
            if first is None:
                merged[key] = None
            elif isinstance(first, torch.Tensor):
                merged[key] = torch.cat(values, dim=0)
            elif isinstance(first, list):
                merged[key] = [item for sub in values for item in sub]
            else:
                merged[key] = values
        reset = any(batch.get("final_obs") is not None for batch in obs_batches)
        return {
            "obs": merged,
            "reset": reset,
            "eval_epoch_done": any(
                bool(batch.get("eval_epoch_done")) for batch in obs_batches
            ),
        }

    async def predict(
        self, env_obs: dict[str, Any], mode: Literal["train", "eval"] = "eval"
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Encode observations through the adapter, forward over HTTP, and decode."""
        async with self._track_active_task():
            return await self._predict(env_obs, mode)

    async def _predict(
        self, env_obs: dict[str, Any], mode: Literal["train", "eval"] = "eval"
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if not self.only_eval and self.min_loaded_version() is None:
            raise RuntimeError(
                "SGLang serving weights are not ready for rollout; synchronize "
                "weights and update loaded versions before generation"
            )
        if self._router_client is None and not self._backend_clients:
            raise RuntimeError(
                "EmbodiedSessionServerWorker backend endpoints are not configured"
            )

        from rlinf.models.embodiment.sglang_adapter import (
            gather_env_rows,
            select_env_rows,
        )

        t0 = time.perf_counter()
        request_groups = getattr(self.sglang_adapter, "request_groups", None)
        groups = request_groups(env_obs) if request_groups is not None else None
        if groups is not None and len(groups) > 0:
            if len(groups) == 1 and groups[0] == list(
                range(self._infer_env_batch_size(env_obs))
            ):
                actions, info = await self._request_actions(
                    self.select_backend_client(), env_obs, mode
                )
                self.record_forward(time.perf_counter() - t0, count=1)
                return actions, info

            prepared = []
            for group in groups:
                group_obs = select_env_rows(env_obs, group)
                request_context = self.sglang_adapter.prepare_request_context(
                    group_obs, mode=mode
                )
                prepared.append(
                    (self.select_backend_client(), group_obs, request_context)
                )
            outputs = await self._dispatch_prepared_requests(prepared, mode)
            self.record_forward(time.perf_counter() - t0, count=len(groups))
            order = [index for group in groups for index in group]
            actions = gather_env_rows([act for act, _ in outputs], order)
            info = gather_env_rows([meta for _, meta in outputs], order)
            return actions, info

        batch_size = self._infer_env_batch_size(env_obs)
        if (
            self._router_client is None
            and len(self._backend_clients) > 1
            and batch_size > 1
        ):
            num_shards = min(len(self._backend_clients), batch_size)
            shards = [
                chunk.tolist()
                for chunk in torch.chunk(torch.arange(batch_size), num_shards)
            ]
            prepared = []
            for shard_id, indices in enumerate(shards):
                shard_obs = {
                    **select_env_rows(env_obs, indices),
                    "_rlinf_session_shard": shard_id,
                }
                request_context = self.sglang_adapter.prepare_request_context(
                    shard_obs, mode=mode
                )
                client_idx = (self._rank * num_shards + shard_id) % len(
                    self._backend_clients
                )
                prepared.append(
                    (self._backend_clients[client_idx], shard_obs, request_context)
                )
            outputs = await self._dispatch_prepared_requests(prepared, mode)
            self.record_forward(time.perf_counter() - t0, count=num_shards)
            order = [index for indices in shards for index in indices]
            actions = gather_env_rows([act for act, _ in outputs], order)
            info = gather_env_rows([meta for _, meta in outputs], order)
            return actions, info

        actions, info = await self._request_actions(
            self.select_backend_client(self._rank), env_obs, mode
        )
        self.record_forward(time.perf_counter() - t0, count=1)
        return actions, info

    async def _build_request(
        self,
        env_obs: dict[str, Any],
        mode: Literal["train", "eval"],
        request_context: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], Any]:
        """Run adapter encoding off the event loop to overlap CPU work with HTTP I/O."""
        return await asyncio.to_thread(
            self.sglang_adapter.build_request_with_context,
            env_obs,
            mode,
            request_context,
        )

    async def _send_request(
        self,
        client,
        payload: dict[str, Any],
        state: Any,
        mode: Literal["train", "eval"],
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Post a prepared adapter payload over HTTP and decode the response."""
        adapter = self.sglang_adapter
        training = mode == "train"
        if training and not adapter.supports_training:
            raise ValueError(
                f"{type(adapter).__name__} does not support training rollout"
            )
        response = await client.async_post(
            adapter.rollout_path if training else adapter.action_path,
            payload,
            msgpack=(
                adapter.rollout_request_msgpack
                if training
                else adapter.action_request_msgpack
            ),
            response_msgpack=(
                adapter.rollout_response_msgpack
                if training
                else adapter.action_response_msgpack
            ),
            timeout_s=self._http_timeout_s,
            max_retries=self._http_max_retries,
            retry_backoff_s=self._http_retry_backoff_s,
        )
        if training:
            return adapter.parse_rollout_response(response, state)
        return adapter.parse_response(response, state)

    async def _dispatch_prepared_requests(
        self,
        prepared: list[tuple[Any, dict[str, Any], dict[str, Any]]],
        mode: Literal["train", "eval"],
    ) -> list[tuple[torch.Tensor, dict[str, Any]]]:
        if self._max_concurrent_requests == 1 or len(prepared) == 1:
            outputs = []
            for client, group_obs, request_context in prepared:
                payload, state = await self._build_request(
                    group_obs, mode, request_context
                )
                outputs.append(await self._send_request(client, payload, state, mode))
            return outputs

        concurrency = min(self._max_concurrent_requests, len(prepared))
        encode_semaphore = asyncio.Semaphore(concurrency)
        http_semaphore = asyncio.Semaphore(concurrency)

        async def _run_request(client, group_obs, request_context):
            async with encode_semaphore:
                payload, state = await self._build_request(
                    group_obs, mode, request_context
                )
            async with http_semaphore:
                return await self._send_request(client, payload, state, mode)

        return await asyncio.gather(
            *(
                _run_request(client, group_obs, request_context)
                for client, group_obs, request_context in prepared
            )
        )

    async def _request_actions(
        self, client, env_obs: dict[str, Any], mode: Literal["train", "eval"]
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if mode == "train" and not self.sglang_adapter.supports_training:
            raise ValueError(
                f"{type(self.sglang_adapter).__name__} does not support training rollout"
            )
        request_context = self.sglang_adapter.prepare_request_context(
            env_obs, mode=mode
        )
        payload, state = await self._build_request(env_obs, mode, request_context)
        return await self._send_request(client, payload, state, mode)

    async def evaluate(self, input_channel: Channel, output_channel: Channel) -> None:
        """Channel-based embodied eval loop driven by EmbodiedEvalRunner."""
        async with self._track_active_task():
            await self._evaluate(input_channel, output_channel)

    async def _evaluate(self, input_channel: Channel, output_channel: Channel) -> None:
        from tqdm import tqdm

        for _ in tqdm(
            range(self.eval_rollout_epoch),
            desc="Evaluating Rollout Epochs",
            disable=(self._rank != 0),
        ):
            eval_epoch_done = False
            for _ in range(self.n_eval_chunk_steps):
                for stage_id in range(self.num_pipeline_stages):
                    env_output = await self.recv_from(
                        group_name=self.cfg.env.group_name,
                        channel=input_channel,
                        tag="eval_rollout_results",
                        route_key=stage_id,
                        async_op=True,
                        batch_size=self.eval_batch_size,
                        merge_fn=self._merge_obs_batches,
                        infer_batch_size_fn=self._infer_env_batch_size,
                    ).async_wait()
                    if env_output.get("eval_epoch_done"):
                        eval_epoch_done = True
                        break
                    obs = {
                        **env_output["obs"],
                        "_rlinf_stage_id": stage_id,
                        "_rlinf_reset": env_output.get("reset", False),
                    }
                    actions, _ = await self.predict(obs, mode="eval")
                    if isinstance(actions, torch.Tensor):
                        actions = actions.detach().cpu().contiguous()
                    self.send_to(
                        group_name=self.cfg.env.group_name,
                        channel=output_channel,
                        data=actions,
                        tag="eval_rollout_results",
                        route_key=stage_id,
                        async_op=True,
                        batch_size=self.eval_batch_size,
                        split_fn=self._split_actions,
                    )

                if eval_epoch_done:
                    break

    @classmethod
    def _merge_policy_inputs(cls, inputs: list[PolicyInput]) -> PolicyInput:
        for item in inputs:
            item.obs = decompress_obs(item.obs)
            for part in item.env_parts:
                if part is not None and part.next_obs is not None:
                    part.next_obs = decompress_obs(part.next_obs)
        return PolicyInput.merge(inputs)

    async def _receive_policy_input(
        self, channel: Channel, stage_id: int
    ) -> PolicyInput:
        return await self.recv_from(
            group_name=self.cfg.env.group_name,
            channel=channel,
            tag="train_policy",
            route_key=stage_id,
            async_op=True,
            batch_size=self.train_batch_size,
            merge_fn=self._merge_policy_inputs,
            infer_batch_size_fn=lambda item: self._infer_env_batch_size(item.obs),
        ).async_wait()

    async def _publish_env_parts(
        self, policy_input: PolicyInput, actor_channel: Channel
    ) -> None:
        """Complete the environment halves of previously executed chunks."""
        if not policy_input.env_parts:
            return
        if len(policy_input.env_parts) != len(policy_input.request_sizes):
            raise ValueError("Environment parts and request sizes must align")
        observations = split_batch_value(policy_input.obs, policy_input.request_sizes)
        for part, obs in zip(policy_input.env_parts, observations):
            if part is None:
                continue
            next_obs = part.next_obs if part.next_obs is not None else obs
            final_values = None
            if part.requires_inference:
                if next_obs is None:
                    raise ValueError(
                        "Terminal inference requires a post-action observation"
                    )
                _, result = await self.predict(next_obs, mode="train")
                final_values = result.get("prev_values")
            actor_channel.put(
                part.complete(
                    next_obs=next_obs if self.collect_transitions else None,
                    next_rlt_obs=None,
                    final_prev_values=final_values,
                ),
                async_op=True,
            )

    @staticmethod
    def _split_actions(actions: torch.Tensor, sizes: list[int]) -> list[torch.Tensor]:
        return list(torch.split(actions, sizes, dim=0))

    @Worker.timer("generate_one_epoch")
    async def generate_one_epoch(
        self,
        input_channel: Channel,
        output_channel: Channel,
        actor_channel: Channel,
    ) -> None:
        """Forward observations to SGLang, return actions, and emit actor data."""
        version = float(self.min_loaded_version() or 0)
        for _ in range(self.n_train_chunk_steps):
            for stage_id in range(self.num_pipeline_stages):
                policy_input = await self._receive_policy_input(input_channel, stage_id)
                if policy_input.is_last:
                    raise ValueError("Received a final input in the policy stream")
                output = None
                external_actions = None
                if policy_input.requires_inference:
                    actions, result = await self.predict(policy_input.obs, mode="train")
                    logprobs = (
                        result["prev_logprobs"] if self.collect_prev_infos else None
                    )
                    output = PolicyOutput(
                        forward_inputs=result["forward_inputs"],
                        prev_logprobs=logprobs,
                        prev_values=result.get("prev_values")
                        if self.collect_prev_infos
                        else None,
                        versions=torch.full_like(logprobs, version, dtype=torch.float32)
                        if logprobs is not None
                        else None,
                    )
                    actions = actions.detach().cpu().contiguous()
                    self.send_to(
                        group_name=self.cfg.env.group_name,
                        channel=output_channel,
                        data=actions,
                        tag="policy",
                        route_key=stage_id,
                        async_op=True,
                        batch_size=self.train_batch_size,
                        split_fn=self._split_actions,
                    )
                else:
                    external_actions = (
                        policy_input.external_actions.detach().cpu().contiguous()
                    )
                actor_channel.put(
                    PolicyPart(
                        sources=policy_input.sources,
                        obs=policy_input.obs if self.collect_transitions else {},
                        output=output,
                        external_actions=external_actions,
                    ),
                    async_op=True,
                )
                await self._publish_env_parts(policy_input, actor_channel)

        for stage_id in range(self.num_pipeline_stages):
            policy_input = await self._receive_policy_input(input_channel, stage_id)
            if not policy_input.is_last:
                raise ValueError("Expected a final policy input at epoch end")
            await self._publish_env_parts(policy_input, actor_channel)

    @Worker.timer("rollout/generate")
    async def generate(
        self,
        input_channel: Channel,
        output_channel: Channel,
        actor_channel: Channel,
    ) -> None:
        """Run the synchronous training rollout requested by EmbodiedRunner."""
        if self.only_eval:
            raise RuntimeError("Training rollout requires runner.only_eval=false")
        async with self._track_active_task():
            for _ in range(self.rollout_epoch):
                await self.generate_one_epoch(
                    input_channel, output_channel, actor_channel
                )
