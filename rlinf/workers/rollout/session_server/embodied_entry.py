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

"""Pure-Python embodied inference entry for :class:`SessionServerWorker`.

Mirrors :class:`~rlinf.workers.rollout.session_server.chat_completions.ChatCompletions`
for embodied external serving models (SGLang and vLLM-Omni): owns an :class:`EmbodiedServingAdapter`,
handles prompt grouping or direct-backend sharding, offloads CPU image encoding
to worker threads with bounded concurrency, dispatches HTTP requests through the
session server's backend pool, and emits ``PolicyPart`` / ``EnvPart`` payloads
through :class:`PayloadWriter`.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable, Literal, Optional

import torch
from omegaconf import DictConfig, OmegaConf

from rlinf.data.schema.embodied_types import (
    PolicyInput,
    PolicyOutput,
    PolicyPart,
    split_batch_value,
)
from rlinf.models.embodiment.sglang_adapter import (
    EmbodiedServingAdapter,
    RequestContext,
    gather_env_rows,
    get_embodied_adapter_cls,
    select_env_rows,
)
from rlinf.scheduler.channel.channel import DEFAULT_KEY
from rlinf.utils.obs_compression import decompress_obs, infer_obs_batch_size


class EmbodiedEntry:
    """Model-plugin runtime executing embodied serving requests (SGLang and vLLM-Omni) on CPU."""

    def __init__(
        self,
        cfg: DictConfig,
        *,
        rank: int,
        select_backend_client: Callable[[Optional[int]], Any],
        backend_client_count: Callable[[], int],
        has_router: Callable[[], bool],
        get_min_loaded_version: Callable[[], Optional[int]],
        record_forward: Callable[[float, int], None],
        only_eval: bool = False,
        http_timeout_s: float = 120.0,
        http_max_retries: int = 0,
        http_retry_backoff_s: float = 1.0,
        max_concurrent_requests: int = 2,
        adapter: Optional[EmbodiedServingAdapter] = None,
    ) -> None:
        self._rank = rank
        self._select_backend_client = select_backend_client
        self._backend_client_count = backend_client_count
        self._has_router = has_router
        self._get_min_loaded_version = get_min_loaded_version
        self._record_forward = record_forward
        self._only_eval = only_eval
        self._http_timeout_s = float(http_timeout_s)
        self._http_max_retries = int(http_max_retries)
        self._http_retry_backoff_s = float(http_retry_backoff_s)
        self._max_concurrent_requests = int(max_concurrent_requests)
        self._collect_prev_infos = bool(
            OmegaConf.select(cfg, "rollout.collect_prev_infos", default=True)
        )
        self._collect_transitions = bool(
            OmegaConf.select(cfg, "rollout.collect_transitions", default=False)
        )

        if self._max_concurrent_requests < 1:
            raise ValueError("session_server.max_concurrent_requests must be positive")
        if not self._only_eval and self._http_max_retries != 0:
            raise ValueError("Embodied training requires http_max_retries=0")
        self._encode_semaphore = asyncio.Semaphore(self._max_concurrent_requests)
        self._http_semaphore = asyncio.Semaphore(self._max_concurrent_requests)

        if adapter is not None:
            self.adapter = adapter
        else:
            rollout_backend = str(
                OmegaConf.select(cfg, "rollout.rollout_backend", default="sglang")
                or "sglang"
            ).lower()
            model_type = str(
                OmegaConf.select(cfg, "rollout.model.model_type", default="")
                or OmegaConf.select(cfg, "actor.model.model_type", default="")
                or ""
            ).lower()
            adapter_cls = (
                get_embodied_adapter_cls(rollout_backend, model_type)
                if model_type
                else None
            )
            if adapter_cls is None:
                raise RuntimeError(
                    f"no embodied serving adapter registered for "
                    f"backend={rollout_backend!r}, model_type={model_type!r}"
                )
            if not self._only_eval:
                adapter_cls.validate_training(cfg)
            router_enabled = bool(
                OmegaConf.select(cfg, "rollout.router.enable", default=False)
            )
            if router_enabled and not adapter_cls.supports_router:
                raise ValueError(
                    f"{adapter_cls.__name__} maintains per-server session "
                    "state and does not support rollout.router.enable=true"
                )
            self.adapter = adapter_cls(cfg, rank)
            if not self._only_eval:
                seed = int(OmegaConf.select(cfg, "rollout.model.seed", default=1140))
                torch.manual_seed(seed + rank)

    @property
    def http_max_retries(self) -> int:
        return self._http_max_retries

    @property
    def http_retry_backoff_s(self) -> float:
        return self._http_retry_backoff_s

    def required_router_paths(self) -> list[str]:
        """Return HTTP paths the router must expose for the active adapter."""
        paths = [self.adapter.endpoint_spec("eval").path]
        if not self._only_eval:
            train_path = self.adapter.endpoint_spec("train").path
            if train_path not in paths:
                paths.append(train_path)
        return paths

    @staticmethod
    def _slice_reset(reset: bool | list[bool], indices: list[int]) -> bool | list[bool]:
        if isinstance(reset, list):
            return [bool(reset[index]) for index in indices]
        return reset

    async def predict(
        self,
        env_obs: dict[str, Any],
        *,
        mode: Literal["train", "eval"] = "eval",
        stage_id: Optional[int] = None,
        reset: bool | list[bool] = False,
        routing_key: Optional[int] = None,
        caller_rank: Optional[int] = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Encode observations through the adapter, forward over HTTP, and decode."""
        weight_version = self._get_min_loaded_version()
        if mode == "train" and weight_version is None:
            raise RuntimeError(
                "Serving weights are not ready for rollout; synchronize "
                "weights and update loaded versions before generation"
            )
        if not self._has_router() and self._backend_client_count() == 0:
            raise RuntimeError(
                "SessionServerWorker backend endpoints are not configured"
            )

        start_time = time.perf_counter()
        owner_rank = self._rank if caller_rank is None else int(caller_rank)
        base_context = RequestContext(
            mode=mode,
            stage_id=stage_id,
            reset=reset,
            routing_key=routing_key,
            caller_rank=caller_rank,
            weight_version=weight_version,
        )

        groups = self.adapter.request_groups(env_obs)
        if groups is not None and len(groups) > 0:
            batch_size = infer_obs_batch_size(env_obs)
            if len(groups) == 1 and groups[0] == list(range(batch_size)):
                actions, info = await self._request_actions(
                    self._select_backend_client(routing_key),
                    env_obs,
                    base_context,
                )
                self._record_forward(time.perf_counter() - start_time, 1)
                return actions, info

            prepared = []
            for group in groups:
                group_obs = select_env_rows(env_obs, group)
                group_context = RequestContext(
                    mode=mode,
                    stage_id=stage_id,
                    reset=self._slice_reset(reset, group),
                    routing_key=routing_key,
                    caller_rank=caller_rank,
                    weight_version=weight_version,
                )
                request_context = self.adapter.prepare_request_context(
                    group_obs, group_context
                )
                prepared.append(
                    (
                        self._select_backend_client(routing_key),
                        group_obs,
                        request_context,
                    )
                )
            outputs = await self._dispatch_prepared_requests(prepared, mode)
            self._record_forward(time.perf_counter() - start_time, len(groups))
            order = [index for group in groups for index in group]
            actions = gather_env_rows([act for act, _ in outputs], order)
            info = gather_env_rows([meta for _, meta in outputs], order)
            return actions, info

        batch_size = infer_obs_batch_size(env_obs)
        backend_count = self._backend_client_count()
        if not self._has_router() and backend_count > 1 and batch_size > 1:
            num_shards = min(backend_count, batch_size)
            shards = [
                chunk.tolist()
                for chunk in torch.tensor_split(torch.arange(batch_size), num_shards)
            ]
            prepared = []
            for shard_id, indices in enumerate(shards):
                shard_obs = select_env_rows(env_obs, indices)
                shard_context = RequestContext(
                    mode=mode,
                    shard_id=shard_id,
                    stage_id=stage_id,
                    reset=self._slice_reset(reset, indices),
                    routing_key=routing_key,
                    caller_rank=caller_rank,
                    weight_version=weight_version,
                )
                request_context = self.adapter.prepare_request_context(
                    shard_obs, shard_context
                )
                client_index = (owner_rank * num_shards + shard_id) % backend_count
                prepared.append(
                    (
                        self._select_backend_client(client_index),
                        shard_obs,
                        request_context,
                    )
                )
            outputs = await self._dispatch_prepared_requests(prepared, mode)
            self._record_forward(time.perf_counter() - start_time, len(shards))
            order = [index for indices in shards for index in indices]
            actions = gather_env_rows([act for act, _ in outputs], order)
            info = gather_env_rows([meta for _, meta in outputs], order)
            return actions, info

        pinned_index = owner_rank if routing_key is None else routing_key
        actions, info = await self._request_actions(
            self._select_backend_client(pinned_index),
            env_obs,
            base_context,
        )
        self._record_forward(time.perf_counter() - start_time, 1)
        return actions, info

    async def handle_eval_request(
        self,
        obs: dict[str, Any],
        *,
        stage_id: Optional[int] = None,
        reset: bool | list[bool] = False,
        routing_key: Optional[int] = None,
        caller_rank: Optional[int] = None,
    ) -> torch.Tensor:
        """Handle one embodied evaluation observation batch and return CPU actions."""
        decompressed = decompress_obs(obs)
        actions, _ = await self.predict(
            decompressed,
            mode="eval",
            stage_id=stage_id,
            reset=reset,
            routing_key=routing_key,
            caller_rank=caller_rank,
        )
        if isinstance(actions, torch.Tensor):
            return actions.detach().cpu().contiguous()
        return actions

    async def handle_train_request(
        self,
        policy_input: PolicyInput,
        payload_writer: Any,
        *,
        stage_id: Optional[int] = None,
        routing_key: Optional[int] = None,
        caller_rank: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        """Handle one embodied training step, emit trajectory parts, and return actions."""
        if self._only_eval:
            raise RuntimeError("Training rollout requires runner.only_eval=false")

        policy_input.obs = decompress_obs(policy_input.obs)
        for part in policy_input.env_parts:
            if part is not None and part.next_obs is not None:
                part.next_obs = decompress_obs(part.next_obs)

        reply_actions: Optional[torch.Tensor] = None
        if not policy_input.is_last:
            version = float(self._get_min_loaded_version() or 0)
            output = None
            external_actions = None
            if policy_input.requires_inference:
                actions, result = await self.predict(
                    policy_input.obs,
                    mode="train",
                    stage_id=stage_id,
                    routing_key=routing_key,
                    caller_rank=caller_rank,
                )
                logprobs = result["prev_logprobs"] if self._collect_prev_infos else None
                output = PolicyOutput(
                    forward_inputs=result["forward_inputs"],
                    prev_logprobs=logprobs,
                    prev_values=(
                        result.get("prev_values") if self._collect_prev_infos else None
                    ),
                    versions=(
                        torch.full_like(logprobs, version, dtype=torch.float32)
                        if logprobs is not None
                        else None
                    ),
                )
                reply_actions = actions.detach().cpu().contiguous()
            else:
                external_actions = (
                    policy_input.external_actions.detach().cpu().contiguous()
                )

            policy_part = PolicyPart(
                sources=policy_input.sources,
                obs=policy_input.obs if self._collect_transitions else {},
                output=output,
                external_actions=external_actions,
            )
            await payload_writer.emit(0, policy_part, key=DEFAULT_KEY)

        await self._publish_env_parts(
            policy_input,
            payload_writer,
            stage_id=stage_id,
            routing_key=routing_key,
            caller_rank=caller_rank,
        )

        if policy_input.is_last or not policy_input.requires_inference:
            await payload_writer.flush()
            return None
        return reply_actions

    async def _publish_env_parts(
        self,
        policy_input: PolicyInput,
        payload_writer: Any,
        *,
        stage_id: Optional[int] = None,
        routing_key: Optional[int] = None,
        caller_rank: Optional[int] = None,
    ) -> None:
        if not policy_input.env_parts:
            return
        if policy_input.request_sizes:
            if len(policy_input.env_parts) != len(policy_input.request_sizes):
                raise ValueError("Environment parts and request sizes must align")
            observations = split_batch_value(
                policy_input.obs, policy_input.request_sizes
            )
        elif len(policy_input.env_parts) == 1:
            observations = [policy_input.obs]
        else:
            raise ValueError(
                "Merged environment parts require matching policy_input.request_sizes"
            )

        for part, obs in zip(policy_input.env_parts, observations):
            if part is None:
                continue
            next_obs = part.next_obs if part.next_obs is not None else obs
            final_values = None
            final_forward_inputs = None
            if part.requires_inference:
                if next_obs is None:
                    raise ValueError(
                        "Terminal inference requires a post-action observation"
                    )
                needs_fwd = bool(
                    getattr(self.adapter, "needs_final_forward_inputs", False)
                )
                if needs_fwd:
                    final_forward_inputs = await asyncio.to_thread(
                        self.adapter.build_terminal_forward_inputs, next_obs
                    )
                if final_forward_inputs is None:
                    _, result = await self.predict(
                        next_obs,
                        mode="train",
                        stage_id=stage_id,
                        routing_key=routing_key,
                        caller_rank=caller_rank,
                    )
                    final_values = result.get("prev_values")
                    if needs_fwd:
                        final_forward_inputs = result.get("forward_inputs")
            completed = part.complete(
                next_obs=next_obs if self._collect_transitions else None,
                next_rlt_obs=None,
                final_prev_values=final_values,
                final_forward_inputs=final_forward_inputs,
            )
            await payload_writer.emit(0, completed, key=DEFAULT_KEY)

    async def _encode_request(
        self,
        env_obs: dict[str, Any],
        mode: Literal["train", "eval"],
        request_context: RequestContext,
    ) -> tuple[dict[str, Any], Any]:
        """Run adapter encoding off the event loop with per-server concurrency bound."""
        async with self._encode_semaphore:
            return await asyncio.to_thread(
                self.adapter.encode_request,
                env_obs,
                mode,
                request_context,
            )

    async def _send_request(
        self,
        client: Any,
        payload: dict[str, Any],
        state: Any,
        mode: Literal["train", "eval"],
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Post a prepared adapter payload over HTTP and decode the response."""
        endpoint = self.adapter.endpoint_spec(mode)
        async with self._http_semaphore:
            response = await client.async_post(
                endpoint.path,
                payload,
                msgpack=endpoint.request_msgpack,
                response_msgpack=endpoint.response_msgpack,
                timeout_s=self._http_timeout_s,
                max_retries=self._http_max_retries,
                retry_backoff_s=self._http_retry_backoff_s,
            )
        return self.adapter.decode_response(response, state, mode)

    async def _dispatch_prepared_requests(
        self,
        prepared: list[tuple[Any, dict[str, Any], RequestContext]],
        mode: Literal["train", "eval"],
    ) -> list[tuple[torch.Tensor, dict[str, Any]]]:
        if self._max_concurrent_requests == 1 or len(prepared) == 1:
            outputs = []
            for client, group_obs, request_context in prepared:
                payload, state = await self._encode_request(
                    group_obs, mode, request_context
                )
                outputs.append(await self._send_request(client, payload, state, mode))
            return outputs

        async def _run_request(client, group_obs, request_context):
            payload, state = await self._encode_request(
                group_obs, mode, request_context
            )
            return await self._send_request(client, payload, state, mode)

        return await asyncio.gather(
            *(
                _run_request(client, group_obs, request_context)
                for client, group_obs, request_context in prepared
            )
        )

    async def _request_actions(
        self,
        client: Any,
        env_obs: dict[str, Any],
        base_context: RequestContext,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        # Validate mode support before encoding.
        self.adapter.endpoint_spec(base_context.mode)
        request_context = self.adapter.prepare_request_context(env_obs, base_context)
        payload, state = await self._encode_request(
            env_obs, base_context.mode, request_context
        )
        return await self._send_request(client, payload, state, base_context.mode)
