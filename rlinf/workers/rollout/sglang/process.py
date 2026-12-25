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


from __future__ import annotations

import functools
import importlib
import inspect
import multiprocessing as mp
import os
import signal
import threading
import time
from collections.abc import Collection
from contextlib import contextmanager
from typing import Callable, Iterator, Optional

import aiohttp

from rlinf.scheduler import SyncHTTPClient
from rlinf.utils.http_client import no_proxy_env
from rlinf.utils.logging import get_logger

# How often the parent-death watchdog in the spawned server child checks
# whether the spawning actor is still alive (seconds).
_PARENT_WATCH_INTERVAL = 1.0


def _ensure_no_proxy_for_localhost() -> None:
    """Make sure sglang's intra-node IPC never tunnels through a proxy."""
    local = "127.0.0.1,localhost,::1"
    current = os.environ.get("NO_PROXY", os.environ.get("no_proxy", ""))
    if not any(h in current for h in ("127.0.0.1", "localhost")):
        os.environ["NO_PROXY"] = f"{current},{local}".strip(",") if current else local


def _kill_own_group() -> None:
    """SIGKILL the whole process group of the calling process.

    If ``os.setpgrp()`` failed during startup the caller never got its own
    group and ``killpg`` would hit the Ray actor's group — only kill the
    group when it is truly ours (we are its leader).
    """
    try:
        if os.getpgrp() == os.getpid():
            os.killpg(os.getpgrp(), signal.SIGKILL)
        else:
            os.kill(os.getpid(), signal.SIGKILL)
    except OSError:
        os.kill(os.getpid(), signal.SIGKILL)


def _watch_parent(parent_pid: int) -> None:
    """Daemon thread body: die with the whole group once the parent is gone.

    The spawned server child outlives its parent (a Ray actor) by default:
    it called ``os.setpgrp()``, so group signals to the actor reach nothing,
    and sglang's own ``PR_SET_PDEATHSIG`` chain only covers the children of
    *this* process. Polling ``os.getppid()`` covers every parent-death mode
    (Ray kill, driver crash, Ctrl-C) and killing the group takes the whole
    sglang tree along in one shot.
    """
    if os.getppid() != parent_pid:
        _kill_own_group()
    while True:
        time.sleep(_PARENT_WATCH_INTERVAL)
        if os.getppid() != parent_pid:
            _kill_own_group()


def _apply_embodied_keep_alive_from_env() -> None:
    """Forward ``SGLANG_TIMEOUT_KEEP_ALIVE`` to ``uvicorn.run`` for embodied servers.

    ``sglang.srt`` reads ``SGLANG_TIMEOUT_KEEP_ALIVE`` natively, whereas
    ``sglang.multimodal_gen`` invokes ``uvicorn.run`` without
    ``timeout_keep_alive`` (keeping uvicorn's 5 s default).
    """
    raw = os.environ.get("SGLANG_TIMEOUT_KEEP_ALIVE")
    if not raw:
        return
    try:
        keep_alive = int(raw)
    except ValueError:
        get_logger().warning(
            "Ignoring invalid SGLANG_TIMEOUT_KEEP_ALIVE=%r; expected a positive integer.",
            raw,
        )
        return
    if keep_alive <= 0:
        return

    import uvicorn

    orig_run = getattr(uvicorn.run, "_rlinf_orig_run", uvicorn.run)

    @functools.wraps(orig_run)
    def _run_with_keep_alive(*args, **kwargs):
        kwargs.setdefault("timeout_keep_alive", keep_alive)
        return orig_run(*args, **kwargs)

    _run_with_keep_alive._rlinf_orig_run = orig_run
    uvicorn.run = _run_with_keep_alive


def _run_sglang_server(
    server_type: str,
    server_args_kwargs: dict,
    dist_port: int,
    ready_pipe,
    apply_rlinf_patch: bool = False,
    dist_init_addr: Optional[str] = None,
    extra_env: Optional[dict[str, str]] = None,
    allowed_paths: Optional[tuple[str, ...]] = None,
    *,
    parent_pid: int,
) -> None:
    """Child-process entrypoint: launches a single sglang HTTP server.

    Runs in a *spawned* subprocess so the parent's Ray actor isn't blocked
    by sglang's uvicorn loop. ``ready_pipe`` is a one-shot
    ``multiprocessing.Pipe`` end the child writes to once initialization
    either completes or throws (mirrors sglang's ``pipe_finish_writer``
    contract).

    ``parent_pid`` is the pid of the spawning process (the Ray actor). The
    child watches it from a daemon thread (see ``_watch_parent``) so the
    whole server tree dies even when the actor is SIGKILLed and no cleanup
    callback ever runs.

    With ``apply_rlinf_patch`` the child first imports the RLinf sglang
    patch module (so the Patcher rewrites the module-level bindings loaded
    by sglang's import chain, e.g. TokenizerManager) and then injects the
    RLinf ``run_scheduler_process`` into ``launch_server`` explicitly —
    the scheduler subprocess is where RLinf weight sync lives, and both
    measures are needed because the spawned child starts with an empty
    ``sys.modules`` where the parent's patches never ran.
    """
    # Put this process in its own group so SIGTERM to the parent can
    # forward via os.killpg without killing the Ray actor itself.
    try:
        os.setpgrp()
    except OSError:
        pass

    watchdog = threading.Thread(
        target=_watch_parent,
        args=(parent_pid,),
        name="sglang-server-parent-watchdog",
        daemon=True,
    )
    watchdog.start()

    # Environment overrides for this subprocess only; the spawning worker's
    # own os.environ stays untouched. Explicit config overrides inherited
    # env vars so stale shell exports cannot silently disable
    # rollout.sglang.env or session keep-alive settings.
    for key, value in (extra_env or {}).items():
        os.environ[key] = value

    _ensure_no_proxy_for_localhost()
    os.environ.setdefault("FLASHINFER_DISABLE_VERSION_CHECK", "1")

    # Bypass user proxies for sglang's local HTTP calls; otherwise router
    # metadata discovery hangs.
    with no_proxy_env():
        if server_type == "embodied":
            try:
                _apply_embodied_keep_alive_from_env()
                from sglang.multimodal_gen.runtime.launch_server import dispatch_launch
                from sglang.multimodal_gen.runtime.server_args import (
                    ServerArgs,
                    set_global_server_args,
                )

                server_args_kwargs["master_port"] = dist_port
                server_args = ServerArgs.from_kwargs(**server_args_kwargs)
                server_args.scheduler_ports = server_args_kwargs["scheduler_ports"]
                server_args.scheduler_port = server_args.scheduler_ports[0]
                set_global_server_args(server_args)
                if apply_rlinf_patch:
                    from rlinf.hybrid_engines.sglang.common import embodied_scheduler

                    app_factory = (
                        functools.partial(
                            embodied_scheduler.create_app,
                            allowed_paths=allowed_paths,
                        )
                        if allowed_paths is not None
                        else embodied_scheduler.create_app
                    )
                    dispatch_launch(
                        server_args,
                        run_scheduler_process_func=embodied_scheduler.run_scheduler_process,
                        app_factory=app_factory,
                    )
                else:
                    dispatch_launch(server_args)
            except Exception as e:  # pragma: no cover — surface to parent
                try:
                    ready_pipe.send(repr(e))
                except Exception:
                    pass
                raise
        else:
            if apply_rlinf_patch:
                # Must precede the launch_server import below: the Patcher
                # rewrites module-level bindings as sglang's import chain
                # loads them (TokenizerManager etc.).
                from rlinf.hybrid_engines.sglang.common import (  # noqa: F401
                    sgl_engine,
                    sgl_scheduler,
                )

            from sglang.srt.entrypoints import http_server
            from sglang.srt.entrypoints.http_server import launch_server
            from sglang.srt.server_args import ServerArgs

            from rlinf.workers.rollout.sglang.video_processor import (
                install_reward_video_support,
            )

            install_reward_video_support(http_server)

            # Multi-node: the rendezvous address negotiated by the entry
            # node is authoritative (identical on every node of the model
            # instance); single-node uses the loopback address.
            if dist_init_addr is not None:
                server_args_kwargs["dist_init_addr"] = dist_init_addr
            else:
                server_args_kwargs["dist_init_addr"] = f"127.0.0.1:{dist_port}"
            server_args = ServerArgs(**server_args_kwargs)
            # sglang dropped pipe_finish_writer after 0.5.4; readiness is established by
            # polling /health either way, so the pipe is only used to surface exceptions.
            launch_kwargs = {}
            if "pipe_finish_writer" in inspect.signature(launch_server).parameters:
                launch_kwargs["pipe_finish_writer"] = ready_pipe
            if apply_rlinf_patch:
                from sglang.srt.entrypoints import http_server as sgl_http_server

                from rlinf.hybrid_engines.sglang.common import http_routes

                http_routes.add_rlinf_routes(sgl_http_server.app)
                launch_kwargs["run_scheduler_process_func"] = (
                    sgl_scheduler.run_scheduler_process
                )
                get_logger().info("RLinf patch applied to sglang server subprocess")
            try:
                launch_server(server_args, **launch_kwargs)
            except Exception as e:  # pragma: no cover — surface to parent
                try:
                    ready_pipe.send(repr(e))
                except Exception:
                    pass
                raise


def _wait_for_http_health(
    host: str,
    port: int,
    timeout: float = 900.0,
    is_alive: Optional[Callable[[], bool]] = None,
) -> None:
    """Block until ``GET http://host:port/health`` returns 200, or raise."""
    deadline = time.perf_counter() + timeout
    base_url = f"http://{host}:{port}"
    url = f"{base_url}/health"
    last_err: Optional[BaseException] = None
    with SyncHTTPClient(base_url, transport="http-json", timeout_s=5.0) as client:
        while time.perf_counter() < deadline:
            if is_alive is not None and not is_alive():
                raise RuntimeError(
                    f"sglang server subprocess exited before /health went 200 "
                    f"({url}); see the worker log for the child's error."
                )
            try:
                if client.request("GET", "/health", timeout_s=5.0).status == 200:
                    return
            except (aiohttp.ClientError, TimeoutError, OSError) as e:
                last_err = e
            time.sleep(1.0)
    raise RuntimeError(
        f"sglang server at {url} did not become healthy within {timeout:.0f}s "
        f"(last error: {last_err!r})."
    )


# sglang derives its gRPC port as ``port + SGLANG_GRPC_PORT_OFFSET`` and rejects
# the result above 65535, so the HTTP port has to leave room for it.
SGLANG_GRPC_PORT_OFFSET = 10000
MAX_SGLANG_HTTP_PORT = 65535 - SGLANG_GRPC_PORT_OFFSET


class SGLangServerProcess:
    """Owns one sglang HTTP server subprocess: spawn, health-wait, kill.

    Single implementation of the spawn/monitor/terminate orchestration:
    callers that are a ``Worker`` wrap it in a thin delegation
    (``SGLangServerWorker``), the server backend layer uses it directly.
    ``acquire_free_port`` is injected so port allocation still goes
    through the caller's port lock.

    ``server_type`` is an RLinf selector: ``srt`` launches SGLang's LLM
    runtime, and ``embodied`` launches SGLang Diffusion for embodied policies.
    """

    def __init__(
        self,
        server_args_kwargs: dict,
        acquire_free_port: Callable[[Optional[int]], int],
        server_type: str = "srt",
        nnodes: int = 1,
        node_rank: int = 0,
        dist_init_addr: Optional[str] = None,
        bind_host: str = "0.0.0.0",
        advertise_host: Optional[str] = None,
        apply_rlinf_patch: bool = False,
        extra_env: Optional[dict[str, str]] = None,
        allowed_paths: Optional[Collection[str]] = None,
        log_info: Callable[[str], None] = lambda msg: None,
        log_error: Callable[[str], None] = lambda msg: None,
    ):
        if server_type not in ("srt", "embodied"):
            raise ValueError(
                f"Unsupported server_type {server_type!r}; "
                "expected 'srt' (language model) or 'embodied' (VLA/diffusion)."
            )
        if not 0 <= node_rank < max(nnodes, 1):
            raise ValueError(f"node_rank {node_rank} out of range for nnodes {nnodes}.")
        if nnodes > 1 and server_type != "srt":
            raise ValueError(
                "Multi-node launch is only supported for server_type='srt'."
            )
        if nnodes > 1 and dist_init_addr is None:
            raise ValueError(
                "dist_init_addr (the entry node's rendezvous host:port) is "
                "required when nnodes > 1."
            )
        if apply_rlinf_patch:
            if server_type == "srt":
                _assert_sglang_supports_rlinf_patch()
            elif server_type == "embodied":
                _assert_embodied_sglang_supports_rlinf_patch()
        self._server_args_kwargs = dict(server_args_kwargs)
        self._acquire_free_port = acquire_free_port
        self._server_type = server_type
        self._nnodes = nnodes
        self._node_rank = node_rank
        self._dist_init_addr = dist_init_addr
        self._bind_host = bind_host
        self._advertise_host = advertise_host
        self._apply_rlinf_patch = apply_rlinf_patch
        self._extra_env = dict(extra_env) if extra_env else None
        self._allowed_paths = (
            tuple(sorted(set(allowed_paths))) if allowed_paths is not None else None
        )
        self._log_info = log_info
        self._log_error = log_error

        self._server_proc: Optional[mp.Process] = None
        self._server_port: Optional[int] = None
        self._ready_pipe = None

    def start(self, *, wait_for_health: bool = True) -> None:
        """Spawn the sglang server subprocess and establish readiness.

        With ``wait_for_health=False``, the caller owns the HTTP readiness
        check and cleanup so a standby can warm up in the background.

        Node rank 0 waits for ``/health`` (its readiness covers the whole
        model instance, since the entry node's health wait covers every
        node's schedulers). Non-zero node ranks only verify the child
        survived spawn: they never serve the real HTTP frontend, so their
        local ``/health`` says nothing about model loading.

        On failure the subprocess is torn down via ``terminate`` before
        ``RuntimeError`` is re-raised, so the caller can retry or fail fast
        without leaking a zombie sglang process.
        """
        assert self._server_proc is None, "sglang server already initialized."

        from . import sglang_version

        # Every node needs an HTTP port (non-entry nodes bind a dummy
        # /health); a local dist port only on single node, cross-node uses
        # the negotiated dist_init_addr.
        http_port = self._acquire_free_port(max_port_num=MAX_SGLANG_HTTP_PORT)
        if self._dist_init_addr is None:
            dist_port = self._acquire_free_port()
        else:
            dist_port = 0

        server_kwargs = dict(self._server_args_kwargs)
        server_kwargs["host"] = self._bind_host
        server_kwargs["port"] = http_port
        if self._server_type == "embodied":
            server_kwargs["scheduler_ports"] = [
                self._acquire_free_port()
                for _ in range(server_kwargs.get("dp_size") or 1)
            ]
            server_kwargs["scheduler_port"] = server_kwargs["scheduler_ports"][0]
        if self._nnodes > 1:
            # Only multi-node injects these; nnodes=1 passes no
            # multi-node kwargs at all.
            server_kwargs["nnodes"] = self._nnodes
            server_kwargs["node_rank"] = self._node_rank

        self._log_info(
            f"Launching sglang server (version={sglang_version}, "
            f"server_type={self._server_type}): "
            f"http=:{http_port}, dist_port={dist_port}, "
            f"scheduler_ports={server_kwargs.get('scheduler_ports')}, "
            f"dist_init_addr={self._dist_init_addr}, "
            f"node_rank={self._node_rank}/{self._nnodes}, "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}"
        )

        ctx = mp.get_context("spawn")
        parent_pipe, child_pipe = ctx.Pipe(duplex=False)
        self._ready_pipe = parent_pipe
        try:
            proc = ctx.Process(
                target=_run_sglang_server,
                args=(
                    self._server_type,
                    server_kwargs,
                    dist_port,
                    child_pipe,
                ),
                kwargs={
                    "apply_rlinf_patch": self._apply_rlinf_patch,
                    "dist_init_addr": self._dist_init_addr,
                    "extra_env": self._extra_env,
                    "allowed_paths": self._allowed_paths,
                    "parent_pid": os.getpid(),
                },
                daemon=False,
            )
            with _pin_bundled_cudart():
                proc.start()
            self._server_proc = proc
            self._server_port = http_port
        except BaseException:
            try:
                child_pipe.close()
            except OSError:
                pass
            self.terminate()
            raise
        # We hand the write end to the child; close ours so the read end
        # signals EOF if the child dies before sending anything.
        child_pipe.close()
        try:
            if self._advertise_host is None:
                import ray.util

                self._advertise_host = ray.util.get_node_ip_address()

            if self._node_rank == 0:
                if not wait_for_health:
                    return
                try:
                    # Readiness is probed from this process; loopback is
                    # reachable for both bind hosts (0.0.0.0 / 127.0.0.1).
                    _wait_for_http_health(
                        host="127.0.0.1",
                        port=http_port,
                        is_alive=lambda: self._server_proc.is_alive(),
                    )
                except RuntimeError as e:
                    # If the child exited, include the error it wrote to the
                    # pipe (launch_server level only; scheduler tracebacks are
                    # in this log).
                    child_failure = self.poll_child_failure()
                    self._log_error(f"sglang server failed to become healthy: {e!r}")
                    self.terminate()
                    if child_failure is not None:
                        exitcode, child_error = child_failure
                        raise RuntimeError(
                            f"{e} Child process exited with code {exitcode}: "
                            f"{child_error or '<no exception captured>'}. See the "
                            f"worker log for the child's full traceback."
                        ) from e
                    raise
                self._log_info(f"sglang server ready at {self.get_server_url()}")
                return

            # Non-entry: launch_server never returns here and readiness is the
            # entry's /health; only check that the child survived spawn.
            time.sleep(2.0)
            if not proc.is_alive():
                msg = (
                    f"sglang server subprocess on node_rank {self._node_rank} of "
                    f"{self._nnodes} exited during spawn; see the worker log."
                )
                self._log_error(msg)
                self.terminate()
                raise RuntimeError(msg)
            self._log_info(
                f"sglang server node_rank={self._node_rank}/{self._nnodes} spawned; "
                f"readiness is delegated to the entry node's /health."
            )
        except BaseException:
            self.terminate()
            raise

    def is_child_alive(self) -> bool:
        """Whether the sglang server subprocess is still running."""
        return self._server_proc is not None and self._server_proc.is_alive()

    def poll_child_failure(self) -> Optional[tuple[Optional[int], Optional[str]]]:
        """Report a dead child: ``(exitcode, pipe_error)``; ``None`` if alive.

        The ready pipe only carries exceptions raised by the
        ``launch_server`` layer (the child writes ``repr(e)`` right before
        dying); scheduler-level failures (OOM, NCCL errors) leave it empty.
        This limitation is accepted: the goal is naming *which
        node* failed and where its log is, not recovering the traceback.
        """
        proc = self._server_proc
        if proc is None or proc.is_alive():
            return None
        proc.join()
        error: Optional[str] = None
        if self._ready_pipe is not None:
            try:
                if self._ready_pipe.poll(0):
                    error = str(self._ready_pipe.recv())
            except Exception:
                error = None
        return (proc.exitcode, error)

    def get_server_url(self) -> str:
        """The advertised ``http://host:port`` URL of this server.

        This is the address cross-node clients (the sglang router, other
        nodes) use. Same-process control-plane clients must use
        :meth:`get_control_url` instead: SRT's peer-address whitelist treats
        only loopback peers as local, and connecting to this host from the
        same machine presents the node IP as the TCP peer.
        """
        assert self._server_port is not None, "start() has not been called."
        host = self._advertise_host or "0.0.0.0"
        return f"http://{host}:{self._server_port}"

    def get_control_url(self) -> str:
        """The local control URL: always loopback for direct worker control.

        Even when the server binds ``0.0.0.0`` and advertises its node IP for a
        router, direct control clients use ``127.0.0.1`` so the peer-address
        whitelist can reject off-host ``/rlinf/*`` control requests.
        """
        assert self._server_port is not None, "start() has not been called."
        return f"http://127.0.0.1:{self._server_port}"

    def is_healthy(self) -> bool:
        if self._server_proc is None or not self._server_proc.is_alive():
            return False
        if self._node_rank != 0:
            # Non-entry nodes only run a dummy /health server, whose 200
            # says nothing about model loading; liveness is the honest
            # local signal.
            return True
        try:
            with SyncHTTPClient(
                self.get_control_url(), transport="http-json", timeout_s=2.0
            ) as client:
                return client.request("GET", "/health", timeout_s=2.0).status == 200
        except (aiohttp.ClientError, TimeoutError, OSError):
            return False

    def terminate(self) -> None:
        """Terminate the sglang server subprocess (and its process group)."""
        proc = self._server_proc
        if proc is not None:
            self._log_info(f"Shutting down sglang server pid={proc.pid}.")
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                proc.terminate()
            proc.join(timeout=10)
            if proc.is_alive():  # pragma: no cover — best-effort kill
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    proc.kill()
                proc.join(timeout=5)
            self._server_proc = None
            self._server_port = None
        if self._ready_pipe is not None:
            try:
                self._ready_pipe.close()
            except OSError:
                pass
            self._ready_pipe = None


def _assert_embodied_sglang_supports_rlinf_patch() -> None:
    """Refuse ``apply_rlinf_patch`` on embodied SGLang lacking launch hooks."""
    try:
        from sglang.multimodal_gen.runtime.launch_server import dispatch_launch
    except ImportError as e:
        raise RuntimeError(
            "Embodied RLinf patch requires SGLang multimodal_gen launch_server."
        ) from e
    params = inspect.signature(dispatch_launch).parameters
    missing = [
        name
        for name in ("run_scheduler_process_func", "app_factory")
        if name not in params
    ]
    if missing:
        raise RuntimeError(
            "apply_rlinf_patch for embodied servers requires dispatch_launch to "
            f"accept {', '.join(missing)}; install the modified SGLang checkout."
        )


def _assert_sglang_supports_rlinf_patch() -> None:
    """Refuse ``apply_rlinf_patch`` on sglang versions lacking the hooks.

    Server-mode patching needs ``launch_server``'s ``run_scheduler_process_func``
    injection parameter (sglang > 0.5.5). Checked in the parent process so the
    failure surfaces as a readable error instead of a dead child.
    """
    from importlib.metadata import PackageNotFoundError, version

    from packaging.version import parse

    try:
        sglang_version = parse(version("sglang"))
    except PackageNotFoundError as e:
        raise RuntimeError("sglang is not installed.") from e
    assert sglang_version > parse("0.5.5"), (
        f"apply_rlinf_patch requires sglang > 0.5.5 "
        f"(launch_server run_scheduler_process_func injection); "
        f"installed: {sglang_version}"
    )


def _resolve_bundled_cudart_paths() -> list[str]:
    """Return existing ``lib`` directories for torch's bundled CUDA runtime.

    CUDA 12 wheels (``nvidia-cuda-runtime-cu12``) ship ``nvidia/cuda_runtime/lib``
    (a PEP 420 namespace package without ``__file__`` since 12.9), while CUDA 13+
    wheels (``nvidia-cuda-runtime`` via ``cuda-toolkit[cudart]``) ship
    ``nvidia/cu13/lib`` under ``nvidia.cu13``. Ordering candidates by the active
    torch CUDA major version prevents a stale cu12 wheel from shadowing cu13.
    """
    cuda_major: Optional[int] = None
    try:
        import torch

        cuda_ver = getattr(getattr(torch, "version", None), "cuda", None) or ""
        major_str = cuda_ver.split(".", 1)[0]
        if major_str.isdigit():
            cuda_major = int(major_str)
    except ImportError:
        pass

    if cuda_major is not None and cuda_major >= 13:
        candidate_modules = (f"nvidia.cu{cuda_major}", "nvidia.cuda_runtime")
    elif cuda_major is not None:
        candidate_modules = ("nvidia.cuda_runtime",)
    else:
        candidate_modules = ("nvidia.cu13", "nvidia.cuda_runtime")

    for module_name in candidate_modules:
        try:
            mod = importlib.import_module(module_name)
        except ImportError:
            continue
        package_roots = list(getattr(mod, "__path__", ()) or ())
        if not package_roots and getattr(mod, "__file__", None):
            package_roots = [os.path.dirname(mod.__file__)]
        bundled_paths = list(
            dict.fromkeys(
                os.path.join(path, "lib")
                for path in package_roots
                if os.path.isdir(os.path.join(path, "lib"))
            )
        )
        if bundled_paths:
            return bundled_paths
    return []


@contextmanager
def _pin_bundled_cudart() -> Iterator[None]:
    """Temporarily prepend torch's bundled CUDA runtime to ``LD_LIBRARY_PATH``.

    With ``enable_memory_saver``, sglang LD_PRELOADs a torch_memory_saver
    hook that has no RUNPATH, so it would otherwise resolve libcudart via
    ld.so.cache to the (older) system CUDA and crash torch with
    "undefined symbol: cudaGetDriverEntryPointByVersion". LD_LIBRARY_PATH
    is searched before ld.so.cache; scoping it to child spawn ensures the
    child inherits it at exec time without mutating the parent process
    environment permanently.
    """
    previous = os.environ.get("LD_LIBRARY_PATH")
    updated = False
    bundled_paths = _resolve_bundled_cudart_paths()
    if bundled_paths:
        existing_paths = [
            path
            for path in (previous or "").split(os.pathsep)
            if path and path not in bundled_paths
        ]
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(
            [*bundled_paths, *existing_paths]
        )
        updated = True
    try:
        yield
    finally:
        if updated:
            if previous is None:
                os.environ.pop("LD_LIBRARY_PATH", None)
            else:
                os.environ["LD_LIBRARY_PATH"] = previous
