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

"""sglang implementations of :class:`RolloutBackend`.

`SGLangEngineBackend` wraps the in-process sglang :class:`Engine`.
`SGLangServerBackend` runs the same rollout contract against a spawned
sglang HTTP server subprocess.
"""

import asyncio
from collections.abc import Collection
from functools import partial
from typing import TYPE_CHECKING, Callable, Optional

import aiohttp
from omegaconf import OmegaConf

from rlinf.utils.http_client import InferenceHTTPClient
from rlinf.workers.rollout.backend import RlinfContext, RolloutBackend
from rlinf.workers.rollout.sglang.process import SGLangServerProcess
from rlinf.workers.rollout.sglang.server_args import resolve_extra_env
from rlinf.workers.rollout.utils import RolloutEngineStats

if TYPE_CHECKING:
    from . import Engine


def _io_struct():
    from . import io_struct

    return io_struct


class SGLangEngineBackend(RolloutBackend):
    """In-process sglang Engine as a rollout backend."""

    def __init__(self, server_args: dict, rlinf_ctx: RlinfContext):
        super().__init__(server_args, rlinf_ctx)
        self._engine: Optional["Engine"] = None

    @property
    def engine(self) -> "Engine":
        """The wrapped sglang Engine (set by `initialize`)."""
        if self._engine is None:
            raise RuntimeError(
                "SGLangEngineBackend.engine is not available before initialize()"
            )
        return self._engine

    @property
    def tokenizer_manager(self):
        """The sglang TokenizerManager of the wrapped Engine.

        sglang-specific accessor for consumers that need the real sglang
        object: `SGLangAgentWorkerWithHTTPServer` (the serving_mode=
        worker_http path) drives its OpenAI-compatible chat endpoints
        through here.
        """
        return self.engine.tokenizer_manager

    async def initialize(self) -> None:
        from . import Engine

        self._engine = Engine(**self._server_args)
        await self.engine.tokenizer_manager.run_task_method(
            _io_struct().TaskMethodInput(
                method_name="init_rlinf_worker",
                args=(
                    self._rlinf_ctx.parent_address,
                    self._rlinf_ctx.weight_reload,
                    self._rlinf_ctx.placement,
                    self._rlinf_ctx.cfg,
                    self._rlinf_ctx.model_instance_id,
                ),
            )
        )

    async def async_generate(
        self,
        *,
        prompt: Optional[list[str] | str] = None,
        input_ids: Optional[list[list[int]] | list[int]] = None,
        sampling_params: list[dict] | dict,
        image_data: Optional[list],
        return_logprob: list[bool] | bool,
    ) -> dict:
        return await self.engine.async_generate(
            prompt=prompt,
            sampling_params=sampling_params,
            input_ids=input_ids,
            image_data=image_data,
            return_logprob=return_logprob,
        )

    async def sync_weights(self, pause_mode: Optional[str] = None) -> None:
        await self.engine.tokenizer_manager.sync_hf_weight(
            obj=_io_struct().SyncHFWeightInput(pause_mode=pause_mode)
        )

    async def offload(self, tags: Optional[list[str]] = None) -> None:
        from sglang.srt.managers.io_struct import ReleaseMemoryOccupationReqInput

        await self.engine.tokenizer_manager.release_memory_occupation(
            obj=ReleaseMemoryOccupationReqInput(tags=tags)
        )

    async def onload(self, tags: Optional[list[str]] = None) -> None:
        from sglang.srt.managers.io_struct import ResumeMemoryOccupationReqInput

        await self.engine.tokenizer_manager.resume_memory_occupation(
            obj=ResumeMemoryOccupationReqInput(tags=tags)
        )

    async def abort_generation(self) -> None:
        await self.engine.tokenizer_manager.abort_generation(
            obj=_io_struct().AbortGenerationInput()
        )

    async def pause_generation(self, mode: str) -> None:
        raise NotImplementedError(
            "Pausing generation for a weight sync requires the sglang HTTP "
            f"server routes (/pause_generation), i.e. rollout.sglang.backend_type: "
            f"server; the in-process engine backend does not support it (got "
            f"mode={mode!r})"
        )

    async def continue_generation(self) -> None:
        raise NotImplementedError(
            "Continuing generation after a pause requires the sglang HTTP "
            "server routes (/continue_generation), i.e. rollout.sglang."
            "backend_type: server; the in-process engine backend does not "
            "support it"
        )

    async def get_running_state(self) -> RolloutEngineStats:
        state = await self.engine.tokenizer_manager.run_task_method(
            _io_struct().TaskMethodInput(method_name="get_scheduler_running_state")
        )
        return RolloutEngineStats(**state)

    def shutdown(self) -> None:
        engine = self._engine
        self._engine = None
        if engine is not None:
            engine.shutdown()


class SGLangServerBackend(RolloutBackend):
    """Own an SRT or SGLang Diffusion server and its direct HTTP client.

    Control requests use shared ``/rlinf/*`` routes; actor weights travel
    directly to scheduler workers. Embodied adapters use ``http_client`` for
    their model-specific generation endpoints.

    SRT uses loopback control HTTP. With ``session_server.enable`` it binds
    0.0.0.0 and advertises the node IP for router access; the peer-address
    whitelist keeps other endpoints loopback-only.
    """

    def __init__(
        self,
        server_args: dict,
        rlinf_ctx: RlinfContext,
        *,
        acquire_free_port: Callable[[Optional[int]], int],
        log_info: Callable[[str], None],
        log_error: Callable[[str], None],
        extra_env: Optional[dict[str, str]] = None,
        nnodes: int = 1,
        node_rank: int = 0,
        dist_init_addr: Optional[str] = None,
        server_type: str = "srt",
        expose_to_router: bool = False,
        apply_rlinf_patch: bool = True,
        allowed_paths: Optional[Collection[str]] = None,
    ):
        super().__init__(server_args, rlinf_ctx)
        self._acquire_free_port = acquire_free_port
        self._log_info = log_info or (lambda msg: None)
        self._log_error = log_error or (lambda msg: None)
        self._extra_env: Optional[dict[str, str]] = (
            dict(extra_env) if extra_env is not None else None
        )
        self._nnodes = nnodes
        self._node_rank = node_rank
        self._dist_init_addr = dist_init_addr
        self._server_type = server_type
        self._expose_to_router = expose_to_router
        self._apply_rlinf_patch = apply_rlinf_patch
        self._allowed_paths = allowed_paths
        self._process: Optional[SGLangServerProcess] = None
        self._client: Optional[InferenceHTTPClient] = None

    @property
    def http_client(self) -> InferenceHTTPClient:
        """The client for the server subprocess (set by `initialize`)."""
        if self._client is None:
            raise RuntimeError(
                "SGLangServerBackend.http_client is not available before initialize()"
            )
        return self._client

    @property
    def server_url(self) -> str:
        """The advertised URL for router registration.

        The direct client uses ``SGLangServerProcess.get_control_url()``.
        """
        if self._process is None:
            raise RuntimeError(
                "SGLangServerBackend.server_url is not available before initialize()"
            )
        return self._process.get_server_url()

    def is_server_process_alive(self) -> bool:
        """Whether the sglang server subprocess is still running."""
        return self._process is not None and self._process.is_child_alive()

    def poll_server_process_failure(
        self,
    ) -> Optional[tuple[Optional[int], Optional[str]]]:
        """Dead-child probe: ``(exitcode, pipe_error)`` or ``None`` if alive.

        Feeds the non-entry readiness wait - see
        ``SGLangServerProcess.poll_child_failure`` for what the pipe does
        and does not carry.
        """
        if self._process is None:
            return (None, None)
        return self._process.poll_child_failure()

    def _launch_server(self, env: dict[str, str] | None = None) -> SGLangServerProcess:
        # Loopback unless exposed to a router (via session_server.enable
        # or expose_to_router). advertise_host=None lets SGLangServerProcess
        # advertise the node IP (ray.util.get_node_ip_address()).
        session_server_enabled = bool(
            OmegaConf.select(
                self._rlinf_ctx.cfg, "session_server.enable", default=False
            )
        )
        server_args_kwargs = dict(self._server_args)
        # With the session server, the router's forwarding client holds
        # idle connections to the engines for 50 s (sgl-model-gateway
        # app_context.rs, hardcoded `.pool_idle_timeout(50s)` in
        # sglang-router 0.3.x; the CLI flag of newer routers defaults to
        # the same). The engine's uvicorn keep-alive must outlive that or
        # the router reuses a connection the engine just closed
        # (ECONNRESET race); validate_session_server_cfg checks the
        # configured values. Without the session server, uvicorn's
        # default of 5 s stays.
        if self._extra_env is not None:
            extra_env_arg = dict(self._extra_env) or None
        else:
            extra_env_arg = resolve_extra_env(
                OmegaConf.select(self._rlinf_ctx.cfg, "rollout.sglang", default=None),
                backend_type="server",
                server_type=self._server_type,
                session_server_enabled=session_server_enabled,
                engine_keep_alive_s=(
                    self._rlinf_ctx.cfg.session_server.engine_keep_alive_s
                    if session_server_enabled
                    else None
                ),
                use_media_urls=bool(
                    OmegaConf.select(
                        self._rlinf_ctx.cfg,
                        "session_server.use_media_urls",
                        default=True,
                    )
                ),
            )
        expose_to_router = (
            session_server_enabled and self._server_type == "srt"
        ) or self._expose_to_router
        process = SGLangServerProcess(
            server_args_kwargs=server_args_kwargs,
            acquire_free_port=self._acquire_free_port,
            server_type=self._server_type,
            nnodes=self._nnodes,
            node_rank=self._node_rank,
            dist_init_addr=self._dist_init_addr,
            bind_host="0.0.0.0" if expose_to_router else "127.0.0.1",
            advertise_host=None if expose_to_router else "127.0.0.1",
            apply_rlinf_patch=self._apply_rlinf_patch,
            extra_env={**(extra_env_arg or {}), **(env or {})} or None,
            allowed_paths=self._allowed_paths,
            log_info=self._log_info,
            log_error=self._log_error,
        )
        process.start()
        return process

    async def initialize(self) -> None:
        self._process = self._launch_server()
        try:
            await self._initialize_entry_frontend()
        except BaseException:
            # start() already succeeded: without this the sglang process
            # tree would linger until the actor teardown path reaps it.
            await self.async_shutdown()
            raise

    async def _initialize_entry_frontend(self, **init_kwargs) -> None:
        if self._node_rank != 0:
            # Non-entry nodes have no HTTP frontend. The entry's
            # init_rlinf_worker still reaches every SRT scheduler: sglang
            # delivers it to tp rank 0 (or each DP-group leader under DP
            # attention), which broadcasts to the whole TP group.
            return
        # keepalive_timeout must be shorter than the server's keep-alive
        # (uvicorn default 5s) so we never reuse a connection the server
        # is about to close (an ECONNRESET race).
        # Control stays on loopback even when exposed to a router.
        self._client = InferenceHTTPClient(
            self._process.get_control_url(),
            keepalive_timeout=4.0,
        )
        if self._apply_rlinf_patch:
            await self._client.async_run_task_method(
                _io_struct().TaskMethodInput(
                    method_name="init_rlinf_worker",
                    kwargs=init_kwargs,
                    args=(
                        self._rlinf_ctx.parent_address,
                        self._rlinf_ctx.weight_reload,
                        self._rlinf_ctx.placement,
                        self._rlinf_ctx.cfg,
                        self._rlinf_ctx.model_instance_id,
                    ),
                )
            )

    async def _generation_client(self) -> InferenceHTTPClient:
        return self.http_client

    async def async_generate(
        self,
        *,
        prompt: Optional[list[str] | str] = None,
        input_ids: Optional[list[list[int]] | list[int]] = None,
        sampling_params: list[dict] | dict,
        image_data: Optional[list],
        return_logprob: list[bool] | bool,
    ) -> dict:
        # A request can still race the server closing an idle keep-alive
        # connection, or hit a transient disconnect. Resending only draws
        # another sample, so retry connection errors; HTTP status errors
        # are not retried.
        max_retries = 3
        for attempt in range(max_retries + 1):
            client = await self._generation_client()
            try:
                return await client.async_generate(
                    prompt=prompt,
                    input_ids=input_ids,
                    sampling_params=sampling_params,
                    return_logprob=return_logprob,
                    image_data=image_data,
                )
            except aiohttp.ClientConnectionError as e:
                if attempt == max_retries:
                    raise
                self._log_info(
                    f"sglang server connection error on generate attempt "
                    f"{attempt + 1}/{max_retries + 1} ({type(e).__name__}: {e}), retrying"
                )
                await asyncio.sleep(0.5 * (attempt + 1))

    async def sync_weights(self, pause_mode: Optional[str] = None) -> dict:
        return await self.http_client.async_sync_hf_weight(
            obj=_io_struct().SyncHFWeightInput(pause_mode=pause_mode)
        )

    async def update_weight_version(self, version: int) -> None:
        """Tell the engine which weight version it now serves.

        Point-to-point on the loopback control URL, never via the router.
        The engine's `abort_all_requests` defaults to true and would kill
        every in-flight generate - under retract exactly the queued
        requests of a just-paused instance - so it is passed as false
        explicitly.
        """
        await self.http_client.async_post(
            "/update_weight_version",
            # Field name and type per sglang's UpdateWeightVersionReqInput
            # (new_version: str); the session server parses it back with
            # int().
            {"new_version": str(version), "abort_all_requests": False},
        )

    async def offload(self, tags: Optional[list[str]] = None) -> Optional[dict]:
        if self._server_type == "embodied":
            return await self.http_client.async_run_task_method(
                _io_struct().TaskMethodInput(
                    method_name="release_memory_occupation",
                    kwargs={"tags": tags},
                )
            )
        await self.http_client.async_release_memory_occupation(tags=tags)
        return None

    async def onload(self, tags: Optional[list[str]] = None) -> Optional[dict]:
        if self._server_type == "embodied":
            return await self.http_client.async_run_task_method(
                _io_struct().TaskMethodInput(
                    method_name="resume_memory_occupation",
                    kwargs={"tags": tags},
                )
            )
        await self.http_client.async_resume_memory_occupation(tags=tags)
        return None

    async def abort_generation(self) -> None:
        await self.http_client.async_abort_generation(
            obj=_io_struct().AbortGenerationInput()
        )

    async def pause_generation(self, mode: str) -> None:
        # Native sglang routes, JSON body: no pickled payload involved.
        await self.http_client.async_pause_generation(mode)

    async def continue_generation(self) -> None:
        await self.http_client.async_continue_generation()

    async def get_running_state(self) -> RolloutEngineStats:
        state = await self.http_client.async_run_task_method(
            _io_struct().TaskMethodInput(method_name="get_scheduler_running_state")
        )
        return RolloutEngineStats(**state)

    async def async_shutdown(self) -> None:
        """Close the HTTP session cleanly and terminate the server subprocess."""
        try:
            if self._client is not None:
                client = self._client
                self._client = None
                await client.aclose()
        finally:
            if self._process is not None:
                proc = self._process
                self._process = None
                proc.terminate()

    def shutdown(self) -> None:
        try:
            if self._client is not None:
                client = self._client
                self._client = None
                client.close()
        finally:
            if self._process is not None:
                proc = self._process
                self._process = None
                proc.terminate()


def make_backend(
    backend_type: str,
    server_args: dict,
    rlinf_ctx: RlinfContext,
    *,
    acquire_free_port: Optional[Callable[[Optional[int]], int]] = None,
    log_info: Optional[Callable[[str], None]] = None,
    log_error: Optional[Callable[[str], None]] = None,
    extra_env: Optional[dict[str, str]] = None,
    nnodes: int = 1,
    node_rank: int = 0,
    dist_init_addr: Optional[str] = None,
    server_type: str = "srt",
    expose_to_router: bool = False,
    apply_rlinf_patch: bool = True,
    allowed_paths: Optional[Collection[str]] = None,
    memory_backend: str = "torch_memory_saver",
    standby: bool = False,
) -> RolloutBackend:
    """Select a rollout backend implementation by config value.

    Args:
        backend_type: Value of `rollout.sglang.backend_type` (`engine` or
            `server`).
        server_args: Shared kwargs dict produced by
            `SGLangWorker._build_server_args`.
        rlinf_ctx: RLinf runtime context consumed during `initialize`.
        acquire_free_port: Worker-bound port allocator (uses the worker's
            port lock); required by the server backend.
        log_info: Worker-bound info logger (server backend only).
        log_error: Worker-bound error logger (server backend only).
        extra_env: Environment variable overrides for the spawned server
            subprocess (server backend only).
        nnodes: Nodes spanned by one model instance (server backend only,
            multi-node; the engine backend is always single-node).
        node_rank: This process's node rank within its model instance
            (server backend only, multi-node).
        dist_init_addr: Rendezvous `host:port` on the entry node,
            negotiated via `negotiate_model_instance_dist_addr` (server
            backend only, multi-node).
        server_type: Native server runtime, ``srt`` or ``embodied``.
        expose_to_router: Bind 0.0.0.0 and advertise the Ray node IP for
            router access; otherwise use loopback (server backend only).
        apply_rlinf_patch: Inject RLinf scheduler/app hooks into the
            spawned server subprocess (server backend only).
        standby: Park one SRT server for recovery with GMS.
        memory_backend: Use the default memory saver or a GMS-backed server.

    Returns:
        A backend instance (not yet initialized).
    """
    backend_cls = SGLangServerBackend
    if standby and memory_backend == "torch_memory_saver":
        raise ValueError("SGLang standby requires memory_backend=gms")
    if memory_backend != "torch_memory_saver":
        from .gms_backend import GMSServerBackend

        if memory_backend not in ("gms", "gms_shadow"):
            raise ValueError(f"Unknown SGLang memory backend: {memory_backend!r}")
        if backend_type != "server" or server_type != "srt" or nnodes != 1:
            raise ValueError("GMS requires a single-node SRT server per model instance")
        backend_cls = partial(
            GMSServerBackend, standby=standby or memory_backend == "gms_shadow"
        )
    if backend_type == "engine":
        if server_type != "srt":
            raise ValueError("Embodied SGLang requires backend_type='server'")
        return SGLangEngineBackend(server_args, rlinf_ctx)
    if backend_type == "server":
        assert acquire_free_port is not None, (
            "rollout.sglang.backend_type=server requires the worker's "
            "acquire_free_port (node-local port lock)."
        )
        return backend_cls(
            server_args,
            rlinf_ctx,
            acquire_free_port=acquire_free_port,
            log_info=log_info,
            log_error=log_error,
            extra_env=extra_env,
            nnodes=nnodes,
            node_rank=node_rank,
            dist_init_addr=dist_init_addr,
            server_type=server_type,
            expose_to_router=expose_to_router,
            apply_rlinf_patch=apply_rlinf_patch,
            allowed_paths=allowed_paths,
        )
    raise ValueError(f"Unsupported rollout.sglang.backend_type: {backend_type!r}")
