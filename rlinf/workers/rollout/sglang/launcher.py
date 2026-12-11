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

"""Top-level helper that wires placement → server group → router group.

Entrypoints:

* :func:`attach_workers_to_router` — register an existing worker group's
  servers on an existing ``SGLangRouterWorker`` group and return its URL.
* :func:`launch_sglang_session_server` — launch the CPU
  :class:`SessionServerWorker` group and optional ``SGLangRouterWorker``
  group over the rollout nodes.
* :func:`launch_sglang_router_and_server` — returns the worker-group
  handles.
* :func:`launch_sglang_api` — same launch, but also resolves the
  OpenAI-compatible API base URL for callers that only need an endpoint.

``launch_sglang_router_and_server``:

1. Takes the flat list of hardware ranks the sglang engines should
   occupy (typically ``ComponentPlacement.get_hardware_ranks("<name>")``)
   and builds a ``PackedPlacementStrategy`` whose process width is
   ``server.num_gpus`` GPUs when specified, otherwise
   ``tensor_parallel_size * pipeline_parallel_size`` GPUs — one sglang engine
   per process.
2. Launches a ``SGLangServerWorker`` group on that strategy.
3. Spawns each server's sglang process and collects its URL.
4. Launches a single ``SGLangRouterWorker`` on the chosen node and
   points it at the server URLs.

"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Callable, Sequence

from omegaconf import DictConfig, OmegaConf

from rlinf.scheduler import (
    Cluster,
    FlexiblePlacementStrategy,
    NodePlacementStrategy,
    PackedPlacementStrategy,
)
from rlinf.scheduler.placement import PlacementStrategy

from .router_worker import SGLangRouterWorker
from .server_worker import SGLangServerWorker

if TYPE_CHECKING:
    from rlinf.scheduler.worker import WorkerGroup


def attach_workers_to_router(
    router_group,
    worker_group,
    *,
    init_router: bool = False,
    required_routes: Sequence[str] | None = None,
) -> str:
    """Register every server owned by ``worker_group`` onto ``router_group``.

    Args:
        router_group: Launched ``SGLangRouterWorker`` group.
        worker_group: Worker group exposing ``get_server_url()``.
        init_router: Call ``router_group.init_router().wait()`` first when True.
        required_routes: Optional HTTP paths the router must expose before
            backend servers are attached.

    Returns:
        The router's HTTP base URL.
    """
    if init_router:
        router_group.init_router().wait()
    if required_routes:
        router_group.verify_routes(list(required_routes)).wait()
    server_urls = [
        url for url in worker_group.get_server_url().wait() if url is not None
    ]
    if not server_urls:
        raise ValueError(
            "Expected at least one worker server URL to register with the router, "
            "got none"
        )
    for url in server_urls:
        router_group.register_server(url).wait()
    return router_group.get_router_url().wait()[0]


def launch_sglang_session_server(
    cfg: DictConfig,
    cluster: Cluster,
    rollout_placement: PlacementStrategy,
) -> tuple[WorkerGroup, WorkerGroup | None]:
    """Launch the unified :class:`SessionServerWorker` group and optional router.

    Reads placement and routing settings exclusively from ``cfg.session_server``
    and ``cfg.rollout.router``. When ``session_server.num_servers`` is unset,
    defaults to one session server per rollout node. Agentic tasks enable the
    router by default unless ``rollout.router.enable`` is explicitly ``False``;
    embodied tasks enable the router only when ``rollout.router.enable`` is
    ``True``.
    """
    from rlinf.config import resolve_session_task_type
    from rlinf.workers.rollout.session_server.server_worker import (
        SessionServerWorker,
    )

    task_type = resolve_session_task_type(cfg)
    rollout_placements = rollout_placement.get_placement(cluster)
    rollout_node_ranks = list(
        dict.fromkeys(placement.cluster_node_rank for placement in rollout_placements)
    ) or [0]

    raw_num_servers = OmegaConf.select(cfg, "session_server.num_servers", default=None)
    num_session_servers = (
        len(rollout_node_ranks) if raw_num_servers is None else int(raw_num_servers)
    )
    if num_session_servers < 1:
        raise ValueError(
            f"Expected session_server.num_servers >= 1, got {num_session_servers}"
        )

    session_node_group = OmegaConf.select(
        cfg, "session_server.node_group", default=None
    )
    if session_node_group is not None:
        labels = (
            [session_node_group]
            if isinstance(session_node_group, str)
            else [str(label) for label in session_node_group]
        )
        group_nodes = 0
        for label in labels:
            node_group = cluster.get_node_group(label)
            if node_group is None:
                raise ValueError(f"Unknown session_server.node_group label {label!r}.")
            group_nodes += len(node_group.node_ranks)
        num_nodes = max(1, group_nodes)
        session_node_ranks = [idx % num_nodes for idx in range(num_session_servers)]
    else:
        session_node_ranks = [
            rollout_node_ranks[idx % len(rollout_node_ranks)]
            for idx in range(num_session_servers)
        ]

    session_group_name = str(
        OmegaConf.select(cfg, "session_server.group_name", default="SessionServer")
        or "SessionServer"
    )
    session_server = SessionServerWorker.create_group(cfg).launch(
        cluster=cluster,
        name=session_group_name,
        placement_strategy=NodePlacementStrategy(
            node_ranks=session_node_ranks,
            node_group_label=session_node_group,
        ),
    )

    session_router = None
    default_router_enable = task_type == "agentic"
    router_enabled = bool(
        OmegaConf.select(cfg, "rollout.router.enable", default=default_router_enable)
    )
    if router_enabled:
        router_cfg = OmegaConf.select(cfg, "rollout.router", default=None)
        router_node_group = OmegaConf.select(
            cfg, "rollout.router.node_group", default=None
        )
        default_router_group_name = (
            "SessionServerRouter" if task_type == "agentic" else "SGLangRouterGroup"
        )
        router_group_name = str(
            OmegaConf.select(
                cfg, "rollout.router.group_name", default=default_router_group_name
            )
            or default_router_group_name
        )
        router_node_rank = 0 if router_node_group is not None else rollout_node_ranks[0]
        default_router_cfg = OmegaConf.create(
            {
                "type": "sglang",
                "policy": "manual" if task_type == "agentic" else "round_robin",
                "disable_retries": True,
                "disable_health_check": True,
                "request_timeout_secs": 1800 if task_type == "agentic" else 600,
            }
        )
        effective_router_cfg = (
            OmegaConf.merge(
                default_router_cfg,
                OmegaConf.to_container(router_cfg, resolve=True),
            )
            if router_cfg is not None
            else default_router_cfg
        )
        session_router = SGLangRouterWorker.create_group(
            config=cfg,
            router_cfg=effective_router_cfg,
        ).launch(
            cluster=cluster,
            name=router_group_name,
            placement_strategy=NodePlacementStrategy(
                node_ranks=[router_node_rank],
                node_group_label=router_node_group,
            ),
        )

    return session_server, session_router


def connect_embodied_session_server(
    session_server: WorkerGroup,
    rollout_group: WorkerGroup,
    session_router: WorkerGroup | None = None,
) -> None:
    """Bind initialized embodied SGLang servers to the session server group."""
    if session_router is not None:
        required_routes = session_server.get_required_router_paths().wait()[0]
        router_url = attach_workers_to_router(
            session_router,
            rollout_group,
            init_router=True,
            required_routes=required_routes,
        )
        session_server.set_backend_endpoints(router_url=router_url).wait()
        return

    server_urls = [
        url for url in rollout_group.get_server_url().wait() if url is not None
    ]
    if not server_urls:
        raise ValueError("Expected at least one embodied SGLang server URL, got none")
    session_server.set_backend_endpoints(server_urls=server_urls).wait()


def start_embodied_session_server(
    *,
    session_server: WorkerGroup,
    rollout_group: WorkerGroup,
    env_group: WorkerGroup,
    env_init_handle,
    req_channel,
    resp_channel,
    session_router: WorkerGroup | None = None,
    actor_channel=None,
    serve_handles_out: list | None = None,
    on_env_proxy_bound: Callable[[], None] | None = None,
) -> list:
    """Connect, serve, and bind the embodied session server group to env workers."""
    serve_handles: list = []
    env_proxy_bound = False
    try:
        connect_embodied_session_server(session_server, rollout_group, session_router)
        serve_kwargs = {
            "req_channel": req_channel,
            "resp_channel": resp_channel,
        }
        if actor_channel is not None:
            serve_kwargs["actor_channel"] = actor_channel
        session_server.serve(**serve_kwargs).wait()
        serve_handles = [
            session_server.execute_on(rank).wait_until_stopped()
            for rank in range(len(session_server.worker_info_list))
        ]
        if serve_handles_out is not None:
            serve_handles_out.extend(serve_handles)
        env_init_handle.wait()
        session_proxy = session_server.get_proxy()
        env_proxy_bound = True
        if on_env_proxy_bound is not None:
            on_env_proxy_bound()
        env_group.set_session_proxy(session_proxy).wait()
        return serve_handles
    except BaseException:
        if serve_handles_out is None:
            from rlinf.utils.logging import get_logger

            stop_embodied_session_server(
                env_group=env_group,
                session_server=session_server,
                session_router=session_router,
                rollout_group=rollout_group,
                serve_handles=serve_handles,
                logger=get_logger(),
                close_env_proxy=env_proxy_bound,
            )
        raise


def wait_with_session_server(handle, serve_handles: Sequence):
    """Wait on ``handle`` while surfacing any unexpected session-server exit immediately."""
    if not serve_handles:
        return handle.wait()
    while not handle.done():
        for serve_handle in serve_handles:
            if serve_handle.done():
                serve_handle.wait()
                raise RuntimeError(
                    "SessionServerWorker stopped unexpectedly while waiting on environment rollout."
                )
        time.sleep(0.05)
    return handle.wait()


def stop_embodied_session_server(
    *,
    env_group,
    session_server,
    session_router,
    rollout_group,
    serve_handles: Sequence,
    logger,
    close_env_proxy: bool = True,
) -> list[BaseException]:
    """Stop embodied session-server components in order with per-step error isolation."""
    errors: list[BaseException] = []
    steps: list[tuple[str, Callable[[], object]]] = []
    if close_env_proxy:
        steps.append(
            (
                "env.close_session_proxy",
                lambda: env_group.close_session_proxy().wait(),
            )
        )
    steps.append(("session_server.stop", lambda: session_server.stop().wait()))
    for idx, serve_handle in enumerate(serve_handles):
        steps.append(
            (
                f"session_server.wait_until_stopped[{idx}]",
                serve_handle.wait,
            )
        )
    if session_router is not None:
        steps.append(("session_router.stop", lambda: session_router.stop().wait()))
    steps.append(("rollout.stop", lambda: rollout_group.stop().wait()))
    for label, action in steps:
        try:
            action()
        except BaseException as exc:
            logger.warning(f"Teardown step {label} failed: {exc!r}")
            errors.append(exc)
    return errors


def launch_sglang_router_and_server(
    config: DictConfig,
    cluster: Cluster,
    rollout_hardware_ranks: list[int] | None,
    router_server_args: DictConfig,
    *,
    rollout_node_group: str | Sequence[str] | None = None,
    placement_strategy: PlacementStrategy | None = None,
    router_node_rank: int = 0,
) -> tuple["object | None", "object | None"]:
    """Launch the sglang server group and a single router worker.

    Args:
        config: Full RLinf ``DictConfig`` passed through to the worker
            groups for cluster/runtime context.
        cluster: Active :class:`rlinf.scheduler.Cluster`.
        rollout_hardware_ranks: Flat list of global hardware ranks the
            sglang engines should occupy — typically
            ``ComponentPlacement.get_hardware_ranks("<name>")``. The
            launcher repacks them into engines and asserts the ranks form a
            contiguous range (the prerequisite for a
            ``PackedPlacementStrategy``). Ignored when
            ``placement_strategy`` is provided or when ``launch_server``
            is ``False``.
        router_server_args: ``DictConfig`` carrying the
            ``{tensor_parallel_size, pipeline_parallel_size, server_type,
            server, router, group_name, router_group_name, launch_server,
            launch_router}`` keys the launcher consumes directly
            (typically ``config.rollout``).
        rollout_node_group: Optional node-group label(s) to forward to
            the repacked ``PackedPlacementStrategy``. Lets the caller
            preserve the node-group selection (e.g. when the rollout
            component is pinned to a non-default node group in
            ``cluster.component_placement``). Pass the same value
            originally given to ``component_placement[<name>].node_group``,
            e.g.  ``"rollout_gpu"`` or ``["a800", "4090"]``. Ignored when
            ``placement_strategy`` is provided.
        placement_strategy: A fully-built placement strategy to use as-is
            for the sglang server group — typically
            ``ComponentPlacement.get_strategy("<name>")``. When provided,
            this short-circuits the repacking path: it preserves the
            original node-group selection, process-to-resource mapping,
            and non-contiguous rank layouts (e.g. a
            ``FlexiblePlacementStrategy`` produced from a fancy
            ``placement: 0-1:0-3,3-5`` config). The caller is responsible
            for ensuring the strategy already encodes
            the server's accelerator width per process.
        router_node_rank: Node rank within router_node_group when configured;
            otherwise cluster-global. Defaults to 0.

    Returns:
        ``(server_group, router_group)`` — two ``WorkerGroup`` handles
        (or ``None`` for any side gated off by config). The router's URL
        can be retrieved with ``router_group.get_router_url().wait()[0]``.
    """
    launch_server = router_server_args.get("launch_server", True)
    launch_router = router_server_args.get("launch_router", True)

    server_group = None
    if launch_server:
        if placement_strategy is not None:
            server_ps = placement_strategy
        else:
            assert rollout_hardware_ranks is not None, (
                "rollout_hardware_ranks must be provided when "
                "placement_strategy is not."
            )
            num_accelerators_per_engine = _num_accelerators_per_engine(
                router_server_args
            )
            ranks = sorted(int(r) for r in rollout_hardware_ranks)
            assert ranks, "rollout_hardware_ranks must not be empty."
            assert ranks == list(range(ranks[0], ranks[-1] + 1)), (
                f"rollout_hardware_ranks must be contiguous to repack as a "
                f"PackedPlacementStrategy; got {ranks}."
            )
            server_ps = PackedPlacementStrategy(
                start_hardware_rank=ranks[0],
                end_hardware_rank=ranks[-1],
                num_hardware_per_process=num_accelerators_per_engine,
                node_group=rollout_node_group,
            )

        server_group = SGLangServerWorker.create_group(
            config=config,
            sglang_cfg=router_server_args.server,
            server_type=router_server_args.get("server_type", "srt"),
        ).launch(
            cluster=cluster,
            name=router_server_args.group_name,
            placement_strategy=server_ps,
        )

    # Bring up the router subprocess first WITHOUT any workers, then
    # spin up the servers in parallel. This decouples router startup
    # from server warmup: the router is reachable immediately, and we
    # register each server as soon as its /health goes 200.
    router_group = None
    if launch_router:
        router_ps = NodePlacementStrategy(
            node_ranks=[router_node_rank],
            node_group_label=router_server_args.get("router_node_group"),
        )
        router_group = SGLangRouterWorker.create_group(
            config=config,
            router_cfg=router_server_args.router,
        ).launch(
            cluster=cluster,
            name=router_server_args.router_group_name,
            placement_strategy=router_ps,
        )

    router_handle = router_group.init_router() if router_group is not None else None
    server_handle = server_group.init_server() if server_group is not None else None

    if server_handle is not None:
        server_handle.wait()
    if router_handle is not None:
        router_handle.wait()

    # Register every server with the running router. Done from the
    # driver (serialized) so the order of attached workers is stable —
    # if you want concurrent registration, call from N workers instead.
    if server_group is not None and router_group is not None:
        attach_workers_to_router(router_group, server_group)

    return server_group, router_group


def get_sglang_api_url(server_group, router_group) -> str:
    """Resolve the OpenAI-compatible API base URL from launched groups.

    Prefers the router URL when a router was launched; otherwise falls
    back to the first server URL.
    """
    if router_group is not None:
        return router_group.get_router_url().wait()[0].rstrip("/")
    if server_group is not None:
        server_urls = server_group.get_server_url().wait()
        if server_urls:
            return str(server_urls[0]).rstrip("/")
    raise RuntimeError(
        "Unable to resolve SGLang API URL: neither router nor server group "
        "is available."
    )


def launch_sglang_api(
    config: DictConfig,
    cluster: Cluster,
    rollout_hardware_ranks: list[int] | None,
    router_server_args: DictConfig,
    *,
    rollout_node_group: str | Sequence[str] | None = None,
    placement_strategy: PlacementStrategy | None = None,
    router_node_rank: int = 0,
) -> tuple[str, "object | None", "object | None"]:
    """Launch SGLang and return ``(api_url, server_group, router_group)``.

    Same arguments as :func:`launch_sglang_router_and_server`. Use this when
    the caller needs a ready-to-use OpenAI-compatible base URL (for example
    ``reward.api.api_base``) rather than only the worker-group handles.
    """
    server_group, router_group = launch_sglang_router_and_server(
        config=config,
        cluster=cluster,
        rollout_hardware_ranks=rollout_hardware_ranks,
        router_server_args=router_server_args,
        rollout_node_group=rollout_node_group,
        placement_strategy=placement_strategy,
        router_node_rank=router_node_rank,
    )
    return get_sglang_api_url(server_group, router_group), server_group, router_group


def _get_active_ranks(worker_group) -> list[int]:
    """Return sorted active ranks of a running ``WorkerGroup``."""
    return sorted(int(w.rank) for w in worker_group.worker_info_list)


def _set_failover(worker_group, failover: bool) -> bool:
    prev = getattr(worker_group, "_failover", True)
    if hasattr(worker_group, "set_fail_fast_mode"):
        worker_group.set_fail_fast_mode(failover)
    if hasattr(worker_group, "set_failover_mode"):
        worker_group.set_failover_mode(failover)
    return prev


def scale_out_sglang_servers(
    server_group,
    router_group,
    *,
    hardware_ranks_list: list[list[int]],
    node_group: str | Sequence[str] | None = None,
) -> tuple[list[int], list[str]]:
    """Dynamically add new SGLang servers to a running group and attach them to the router.

    Existing servers keep serving requests without interruption. Newly joined
    Ray nodes are discovered automatically by :class:`NodeManager`. If
    initializing or registering any new server fails, only the newly spawned
    servers are unregistered, stopped, and removed from ``server_group``.

    Args:
        server_group: Running :class:`WorkerGroup` of :class:`SGLangServerWorker`.
        router_group: Optional running :class:`WorkerGroup` of :class:`SGLangRouterWorker`.
        hardware_ranks_list: Per-server lists of global hardware ranks (e.g.
            ``[[2, 3]]`` for one new TP2 server on GPUs 2 and 3).
        node_group: Optional node-group label(s) for ``FlexiblePlacementStrategy``.

    Returns:
        ``(new_ranks, new_urls)`` of the newly added and registered servers.
    """
    placement = FlexiblePlacementStrategy(
        hardware_ranks_list=[list(g) for g in hardware_ranks_list],
        node_group_label=node_group,
    )
    before_ranks = set(_get_active_ranks(server_group))
    server_group.scale_up(placement)
    new_ranks = sorted(set(_get_active_ranks(server_group)) - before_ranks)
    registered_urls: list[str] = []
    try:
        prev_server_failover = _set_failover(server_group, False)
        try:
            server_group.execute_on(*new_ranks).init_server().wait()
            missing = [
                r for r in new_ranks if r not in set(_get_active_ranks(server_group))
            ]
            if missing:
                raise RuntimeError(f"New SGLang server rank(s) {missing} failed init.")
            new_urls = list(server_group.execute_on(*new_ranks).get_server_url().wait())
        finally:
            _set_failover(server_group, prev_server_failover)
        if router_group is not None:
            prev_router_failover = _set_failover(router_group, False)
            try:
                for url in new_urls:
                    router_group.register_server(url).wait()
                    registered_urls.append(url)
            finally:
                _set_failover(router_group, prev_router_failover)
    except BaseException:
        if router_group is not None:
            prev_router_failover = _set_failover(router_group, False)
            try:
                for url in registered_urls:
                    try:
                        router_group.unregister_server(url).wait()
                    except Exception:
                        pass
            finally:
                _set_failover(router_group, prev_router_failover)
        active = set(_get_active_ranks(server_group))
        live_new_ranks = [rank for rank in new_ranks if rank in active]
        stop_handles = []
        prev_server_failover = _set_failover(server_group, False)
        try:
            for rank in live_new_ranks:
                try:
                    stop_handles.append(server_group.execute_on(rank).stop())
                except Exception:
                    pass
        finally:
            _set_failover(server_group, prev_server_failover)
        for handle in stop_handles:
            try:
                handle.wait()
            except Exception:
                pass
        remaining = [
            rank
            for rank in live_new_ranks
            if rank in set(_get_active_ranks(server_group))
        ]
        if remaining:
            server_group.scale_down(remaining)
        raise
    return new_ranks, new_urls


def scale_in_sglang_servers(
    server_group,
    router_group,
    *,
    ranks: list[int],
) -> tuple[list[int], list[str]]:
    """Dynamically unregister, stop, and remove SGLang servers from a running group.

    Args:
        server_group: Running :class:`WorkerGroup` of :class:`SGLangServerWorker`.
        router_group: Optional running :class:`WorkerGroup` of :class:`SGLangRouterWorker`.
        ranks: Worker ranks in ``server_group`` to remove.

    Returns:
        ``(removed_ranks, removed_urls)``.
    """
    ordered_ranks = list(dict.fromkeys(int(r) for r in ranks))
    if not ordered_ranks:
        return [], []
    before_ranks = set(_get_active_ranks(server_group))
    removed_urls: list[str] = []
    prev_server_failover = _set_failover(server_group, False)
    try:
        for rank in ordered_ranks:
            if rank not in set(_get_active_ranks(server_group)):
                continue
            try:
                urls = server_group.execute_on(rank).get_server_url().wait()
                for u in urls:
                    if u is not None:
                        removed_urls.append(str(u))
            except Exception:
                continue
    finally:
        _set_failover(server_group, prev_server_failover)

    if router_group is not None:
        prev_router_failover = _set_failover(router_group, False)
        try:
            for url in removed_urls:
                try:
                    router_group.unregister_server(url).wait()
                except Exception:
                    pass
        finally:
            _set_failover(router_group, prev_router_failover)

    stop_handles = []
    prev_server_failover = _set_failover(server_group, False)
    try:
        for rank in ordered_ranks:
            if rank not in set(_get_active_ranks(server_group)):
                continue
            try:
                stop_handles.append(server_group.execute_on(rank).stop())
            except Exception:
                pass
    finally:
        _set_failover(server_group, prev_server_failover)
    try:
        for handle in stop_handles:
            try:
                handle.wait()
            except Exception:
                pass
    finally:
        remaining = [
            rank
            for rank in ordered_ranks
            if rank in set(_get_active_ranks(server_group))
        ]
        if remaining:
            server_group.scale_down(remaining)
    removed = [rank for rank in ordered_ranks if rank in before_ranks]
    return removed, removed_urls


def _num_accelerators_per_engine(router_server_args: DictConfig) -> int:
    server_args = router_server_args.get("server") or {}
    if (num_gpus := int(server_args.get("num_gpus", 0) or 0)) > 0:
        return num_gpus
    return int(router_server_args.tensor_parallel_size) * int(
        router_server_args.pipeline_parallel_size
    )
