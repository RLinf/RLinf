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

import ctypes
import dataclasses
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any, Optional

import aiohttp
import ray.util
from omegaconf import DictConfig, OmegaConf

from rlinf.scheduler import SyncHTTPClient, Worker
from rlinf.utils.http_client import no_proxy_env
from rlinf.utils.logging import get_logger

# RouterArgs fields the launch_router CLI does NOT accept and that we
# therefore must not forward as flags.
_ROUTER_ARGS_NOT_ON_CLI = {
    # These are derived inside RouterArgs.from_cli_args() from --prefill /
    # --decode / --selector flags, not exposed as direct flags.
    "prefill_urls",
    "decode_urls",
    "control_plane_api_keys",
}

# RouterArgs flag names that map to a CLI name other than
# `--<field>.replace('_', '-')`.
_FIELD_NAME_TO_FLAG = {
    "server_cert_path": "tls-cert-path",
    "server_key_path": "tls-key-path",
}

_VALID_ROUTER_FIELDS: Optional[set[str]] = None  # lazily populated


def _get_router_args():
    """Lazily import and return ``sglang_router.router_args.RouterArgs``"""
    from sglang_router.router_args import RouterArgs

    return RouterArgs


def _valid_router_fields() -> set[str]:
    global _VALID_ROUTER_FIELDS
    if _VALID_ROUTER_FIELDS is None:
        _VALID_ROUTER_FIELDS = {f.name for f in dataclasses.fields(_get_router_args())}
    return _VALID_ROUTER_FIELDS


def _flag_for_field(field_name: str) -> str:
    """Map a RouterArgs field name to the corresponding CLI flag."""
    cli_name = _FIELD_NAME_TO_FLAG.get(field_name, field_name.replace("_", "-"))
    return f"--{cli_name}"


def _router_cfg_to_cli(router_cfg: dict) -> list[str]:
    """Turn a ``{field_name: value}`` dict into ``launch_router`` CLI args.

    The dict's keys MUST be valid :class:`RouterArgs` field names. Bools
    map to flag-only args; lists/tuples become ``--flag a b c``; ``None``
    is dropped. Unknown keys raise.
    """
    args: list[str] = []
    valid = _valid_router_fields()
    for key, value in router_cfg.items():
        if key not in valid:
            raise ValueError(
                f"Unknown router config key {key!r}. Expected one of {sorted(valid)}."
            )
        if key in _ROUTER_ARGS_NOT_ON_CLI:
            raise ValueError(
                f"Router config key {key!r} cannot be set via the launch_router "
                f"CLI; configure it through a dedicated method (e.g. "
                f"register_server) or by extending this helper."
            )
        if value is None:
            continue
        flag = _flag_for_field(key)
        if isinstance(value, bool):
            if value:
                args.append(flag)
        elif isinstance(value, (list, tuple)):
            args.append(flag)
            args.extend(str(v) for v in value)
        else:
            args.extend([flag, str(value)])
    return args


class SGLangRouter:
    """Pure-Python manager for an ``sglang_router.launch_router`` subprocess.

    Owns the router subprocess lifecycle, HTTP client, route checks, and dynamic
    backend registration without requiring Ray worker initialization.
    """

    def __init__(
        self,
        router_cfg: DictConfig | dict[str, Any] | None = None,
        *,
        router_url: Optional[str] = None,
        advertise_host: Optional[str] = None,
        advertise_host_fn: Optional[Callable[[], str]] = None,
        acquire_free_port: Optional[Callable[[], int]] = None,
        logger: Any = None,
    ):
        self._router_cfg = (
            router_cfg if router_cfg is not None else OmegaConf.create({})
        )
        self._proc: Optional[subprocess.Popen] = None
        self._router_url: Optional[str] = router_url
        self._http_client: Optional[SyncHTTPClient] = None
        self._advertise_host: Optional[str] = advertise_host
        self._advertise_host_fn = advertise_host_fn
        self._acquire_free_port = acquire_free_port
        self._logger = logger if logger is not None else get_logger()
        self._port: Optional[int] = None
        # Tracks server URL -> worker_id (uuid) so we can DELETE by id later.
        self._registered: dict[str, str] = {}

    def _log_info(self, msg: str) -> None:
        self._logger.info(msg)

    def _log_error(self, msg: str) -> None:
        self._logger.error(msg)

    def _require_http_client(self) -> SyncHTTPClient:
        assert self._router_url is not None, "init_router() has not been called."
        if self._http_client is None or self._http_client.closed:
            self._http_client = SyncHTTPClient(
                self._router_url,
                transport="http-json",
                timeout_s=60.0,
            )
        return self._http_client

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def init_router(self) -> None:
        """Spawn the router subprocess with NO workers attached.

        Attach workers afterwards with :meth:`register_server`. On failure
        the subprocess is torn down via ``stop`` before ``RuntimeError``
        is re-raised, so the caller can retry or fail fast without leaking
        a zombie router process.

        Raises:
            RuntimeError: if the router subprocess exits before becoming
                healthy or fails the ``/health`` probe within the timeout.
        """
        assert self._proc is None, "router subprocess already started."

        router_cfg = (
            OmegaConf.to_container(self._router_cfg, resolve=True)
            if OmegaConf.is_config(self._router_cfg)
            else dict(self._router_cfg)
        )
        # `port: null` in the config must also grab a free port, and the
        # grab must only happen when no usable port was configured.
        port = router_cfg.pop("port", None)
        if not port:
            if self._acquire_free_port is None:
                raise RuntimeError(
                    "router_cfg.port is unset and no acquire_free_port callback was provided."
                )
            port = self._acquire_free_port()
        self._port = port
        # RLinf-side orchestration keys; not RouterArgs fields, so they never
        # reach the CLI.
        for key in ("type", "enable", "group_name", "node_group"):
            router_cfg.pop(key, None)

        cmd = [
            sys.executable,
            "-m",
            "sglang_router.launch_router",
            "--port",
            str(self._port),
            *_router_cfg_to_cli(router_cfg),
        ]

        self._log_info(
            "Launching sglang router subprocess: "
            + " ".join(shlex.quote(c) for c in cmd)
        )

        # Strip proxy env vars around the spawn so the router's own (Rust)
        # HTTP client doesn't tunnel intra-cluster /health probes through a
        # user-configured proxy — that shows up server-side as "Invalid HTTP
        # request received" and keeps registration stuck retrying. The child
        # inherits the (stripped) env at fork; the parent's env is restored
        # on context exit.
        # PDEATHSIG fires when the thread that spawned the router exits,
        # not when the whole actor process exits: on a thread-pool thread
        # (max_concurrency > 1) it would kill the router while the actor
        # is still alive, so only the main thread may spawn it. A raise,
        # not an assert: -O strips asserts and the violation would then
        # kill a live router silently.
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError(
                f"init_router must run on the actor's main thread, got "
                f"{threading.current_thread().name!r}: PR_SET_PDEATHSIG "
                f"fires when the spawning thread exits and would kill the "
                f"router while the actor is alive."
            )
        with no_proxy_env():
            # start_new_session=True makes the child a session leader, so a
            # SIGTERM to it doesn't propagate to the Ray actor (and vice
            # versa). stdout/stderr inherit the actor's so router logs land
            # in the same place as the worker's own logs.
            # prctl is resolved before the fork so the preexec callback
            # only issues the syscall in the child.
            libc = ctypes.CDLL(None)

            def _arm_parent_death_signal() -> None:
                # 1 is PR_SET_PDEATHSIG (linux/prctl.h). The router is a
                # session leader, so nothing else (signals to the actor,
                # sglang's own child chains) reaps it when the actor is
                # SIGKILLed; without this the router process leaks.
                libc.prctl(1, signal.SIGKILL)
                if os.getppid() == 1:
                    # The parent died between fork and prctl, so the
                    # signal was never armed for it.
                    os.kill(os.getpid(), signal.SIGKILL)

            self._proc = subprocess.Popen(
                cmd,
                start_new_session=True,
                preexec_fn=_arm_parent_death_signal,
            )

        if self._advertise_host is None:
            self._advertise_host = (
                self._advertise_host_fn()
                if self._advertise_host_fn is not None
                else "127.0.0.1"
            )
        self._router_url = f"http://{self._advertise_host}:{self._port}"

        try:
            self._wait_for_router_health(self._port)
        except RuntimeError as e:
            self._log_error(f"sglang router failed to become healthy: {e!r}")
            self.stop()
            raise
        self._log_info(f"sglang router ready at {self._router_url}")

    def _wait_for_router_health(self, port: int, timeout: float = 300.0) -> None:
        """Block until ``GET /health`` on the router returns 200."""
        deadline = time.perf_counter() + timeout
        base_url = f"http://{self._advertise_host}:{port}"
        url = f"{base_url}/health"
        last_err: Optional[BaseException] = None
        with SyncHTTPClient(base_url, transport="http-json", timeout_s=5.0) as client:
            while time.perf_counter() < deadline:
                assert self._proc is not None
                ret = self._proc.poll()
                if ret is not None:
                    raise RuntimeError(
                        f"sglang router subprocess exited with code {ret} before "
                        f"becoming healthy."
                    )
                try:
                    if client.request("GET", "/health", timeout_s=5.0).status == 200:
                        return
                except (aiohttp.ClientError, TimeoutError, OSError) as e:
                    last_err = e
                time.sleep(0.5)
        raise RuntimeError(
            f"router at {url} not healthy within {timeout:.0f}s "
            f"(last error: {last_err!r})."
        )

    def get_router_url(self) -> str:
        """Return the advertised ``http://host:port`` URL of the router."""
        assert self._router_url is not None, "init_router() has not been called."
        return self._router_url

    def is_healthy(self) -> bool:
        if (
            self._router_url is None
            or self._proc is None
            or self._proc.poll() is not None
        ):
            return False
        try:
            return (
                self._require_http_client()
                .request("GET", "/health", timeout_s=2.0)
                .status
                == 200
            )
        except (aiohttp.ClientError, TimeoutError, OSError):
            return False

    def verify_routes(self, paths: Sequence[str], timeout: float = 5.0) -> None:
        """Fail fast if the running router returns 404 for any required route.

        Uses ``GET`` so POST-only routes answer 405 without forwarding to
        backend workers, while unimplemented routes return 404.
        """
        client = self._require_http_client()
        missing: list[str] = []
        for path in paths:
            normalized = "/" + str(path).lstrip("/")
            resp = client.request("GET", normalized, timeout_s=timeout)
            if resp.status == 404:
                missing.append(normalized)
        if missing:
            raise RuntimeError(
                f"SGLang router at {self._router_url} does not expose required "
                f"route(s) {missing} (HTTP 404). Install a router build with "
                "embodied route support or set rollout.router.enable=false."
            )

    # ------------------------------------------------------------------
    # Dynamic worker registration
    # ------------------------------------------------------------------
    def register_server(
        self,
        server_url: str,
        worker_type: str = "regular",
        timeout: float = 300.0,
        poll_interval: float = 0.5,
    ) -> dict:
        """Attach an sglang server to the running router and wait until ready.

        ``POST /workers`` returns 202 immediately and the router runs the
        registration workflow asynchronously (probe metadata, activate,
        load tokenizer, …). This method blocks until that workflow's job
        has finished (the worker row's ``job_status`` disappears - see
        ``job_queue.rs::record_job_completion``, which removes the entry
        on success and only keeps it on failure) and ``GET /workers/<id>``
        reports ``is_healthy=true``, so a follow-up ``/generate`` won't
        race against an unactivated worker (which would return 503) and
        the metadata check below won't race the metadata attach.

        Equivalent to::

            curl -X POST http://<router>/workers \\
                 -H "Content-Type: application/json" \\
                 -d '{"url":"<server_url>","worker_type":"<worker_type>"}'

        Args:
            server_url: ``http://host:port`` of the sglang server to add.
            worker_type: ``"regular"`` (default), ``"prefill"`` or
                ``"decode"`` for PD-disaggregated setups.
            timeout: Total seconds to wait for the registration job to
                finish and the worker to reach ``is_healthy=true``. Failed
                registrations raise sooner.
            poll_interval: Seconds between ``GET /workers/<id>`` polls.

        Returns:
            The final worker-status dict from ``GET /workers/<id>``, with
            its metadata verified (see the Raises section).
        """
        client = self._require_http_client()
        self._log_info(f"Registering worker {server_url!r} ({worker_type}) on router.")
        resp = client.request(
            "POST",
            "/workers",
            json={"url": server_url, "worker_type": worker_type},
            timeout_s=60.0,
        )
        resp.raise_for_status(f"{self._router_url}/workers")
        data = resp.json()
        worker_id = data.get("worker_id")
        if not worker_id:
            raise RuntimeError(
                f"router did not return a worker_id for {server_url!r}: {data!r}"
            )
        self._registered[server_url] = worker_id

        deadline = time.perf_counter() + timeout
        status: dict = {}
        while time.perf_counter() < deadline:
            time.sleep(poll_interval)
            r = client.request("GET", f"/workers/{worker_id}", timeout_s=10.0)
            if r.status == 404:
                continue  # router hasn't persisted the row yet — keep polling
            r.raise_for_status(f"{self._router_url}/workers/{worker_id}")
            status = r.json()
            job = status.get("job_status") or {}
            if job.get("status") == "failed":
                raise RuntimeError(f"Router refused worker {server_url!r}: {job!r}")
            if job.get("status") in ("pending", "processing"):
                # is_healthy flips true mid-workflow, before the
                # registration job finishes; verifying that early races
                # the metadata attach.
                continue
            if status.get("is_healthy"):
                self._log_info(
                    f"Worker {server_url!r} active (id={worker_id}, "
                    f"model_id={status.get('model_id')!r})."
                )
                self._verify_worker_metadata(server_url, worker_id)
                return status
        raise RuntimeError(
            f"Worker {server_url!r} (id={worker_id}) did not become healthy "
            f"within {timeout:.0f}s; last status={status!r}."
        )

    def _verify_worker_metadata(self, server_url: str, worker_id: str) -> None:
        """Read a registered worker's row back and require /server_info metadata.

        The router only warns ("Failed to fetch metadata") when a worker's
        /server_info or /model_info discovery fails and registers it anyway.
        Require ``dp_size``, which the router's discovery only copies into
        the worker metadata when /server_info answered, so a worker whose
        /server_info failed fails loudly here instead of silently losing
        dp_size-dependent routing.
        """
        r = self._require_http_client().request(
            "GET", f"/workers/{worker_id}", timeout_s=10.0
        )
        r.raise_for_status(f"{self._router_url}/workers/{worker_id}")
        row = r.json()
        metadata = row.get("metadata") or {}
        if "dp_size" not in metadata:
            raise RuntimeError(
                f"router registered worker {server_url!r} without dp_size "
                f"in its metadata (dp_size comes from the worker's "
                f"/server_info; its discovery must have failed): {row!r}"
            )

    def unregister_server(self, server_url: str, timeout: float = 60.0) -> dict:
        """Remove a previously-registered server from the router.

        Issues ``DELETE /workers/<id>`` using the worker_id captured at
        register time. Quietly returns ``{}`` if the URL isn't tracked
        (already removed / never registered through this worker).
        """
        client = self._require_http_client()
        worker_id = self._registered.pop(server_url, None)
        if worker_id is None:
            return {}
        self._log_info(
            f"Unregistering worker {server_url!r} (id={worker_id}) from router."
        )
        resp = client.request("DELETE", f"/workers/{worker_id}", timeout_s=timeout)
        if resp.status == 404:
            return {}
        resp.raise_for_status(f"{self._router_url}/workers/{worker_id}")
        return resp.json() if resp.body else {}

    # ------------------------------------------------------------------
    # Client-side helpers — call the router over HTTP.
    # ------------------------------------------------------------------
    def generate(
        self,
        prompt: Optional[str] = None,
        input_ids: Optional[list] = None,
        sampling_params: Optional[dict] = None,
        timeout: float = 600.0,
    ) -> dict:
        """POST a single request to the router's ``/generate`` endpoint."""
        client = self._require_http_client()
        body: dict = {}
        if prompt is not None:
            body["text"] = prompt
        if input_ids is not None:
            body["input_ids"] = input_ids
        if sampling_params is not None:
            body["sampling_params"] = sampling_params
        resp = client.request("POST", "/generate", json=body, timeout_s=timeout)
        resp.raise_for_status(f"{self._router_url}/generate")
        return resp.json()

    def stop(self) -> None:
        """SIGTERM the router subprocess (and its process group)."""
        if self._http_client is not None:
            client = self._http_client
            self._http_client = None
            client.close()
        proc = self._proc
        if proc is None:
            return
        self._log_info(f"Stopping sglang router pid={proc.pid}.")
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            try:
                proc.terminate()
            except Exception:  # pragma: no cover — best-effort
                pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:  # pragma: no cover
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
            proc.wait(timeout=5)
        self._proc = None
        self._router_url = None


class SGLangRouterWorker(Worker):
    """Worker that owns a single ``sglang_router.launch_router`` subprocess.

    The router boots with no workers attached. Use :meth:`register_server`
    to add backends dynamically, and :meth:`unregister_server` to remove
    them.

    Args:
        config: Full RLinf ``DictConfig``. Kept for parity with other
            workers / future use; the router itself is configured entirely
            from ``router_cfg``.
        router_cfg: The sub-config block whose keys are forwarded to
            ``launch_router`` as ``--<field>`` CLI flags (underscores
            replaced by dashes); keys MUST match :class:`RouterArgs` field
            names. Typically ``config.rollout.router`` when used inside a
            rollout, but any compatible block works (the router isn't tied
            to the rollout pipeline). Of the RLinf-side keys, ``host``
            reaches the CLI as a RouterArgs field (default ``0.0.0.0``);
            ``port`` never does — it is passed to the subprocess
            separately, and a missing or ``None`` port grabs a free one
            via the worker's PortLock at :meth:`init_router` time — and
            ``type``, the selector of whether a router runs at all, is
            popped before CLI assembly.
    """

    def __init__(
        self,
        config: DictConfig,
        router_cfg: DictConfig,
    ):
        Worker.__init__(self)
        self._cfg = config
        self._router = SGLangRouter(
            router_cfg,
            advertise_host_fn=ray.util.get_node_ip_address,
            acquire_free_port=self.acquire_free_port,
            logger=self._logger,
        )

    def init_router(self) -> None:
        self._router.init_router()

    def get_router_url(self) -> str:
        return self._router.get_router_url()

    def is_healthy(self) -> bool:
        return self._router.is_healthy()

    def verify_routes(self, paths: Sequence[str], timeout: float = 5.0) -> None:
        self._router.verify_routes(paths, timeout=timeout)

    def register_server(
        self,
        server_url: str,
        worker_type: str = "regular",
        timeout: float = 300.0,
        poll_interval: float = 0.5,
    ) -> dict:
        return self._router.register_server(
            server_url,
            worker_type=worker_type,
            timeout=timeout,
            poll_interval=poll_interval,
        )

    def unregister_server(self, server_url: str, timeout: float = 60.0) -> dict:
        return self._router.unregister_server(server_url, timeout=timeout)

    def generate(
        self,
        prompt: Optional[str] = None,
        input_ids: Optional[list] = None,
        sampling_params: Optional[dict] = None,
        timeout: float = 600.0,
    ) -> dict:
        return self._router.generate(
            prompt=prompt,
            input_ids=input_ids,
            sampling_params=sampling_params,
            timeout=timeout,
        )

    def stop(self) -> None:
        self._router.stop()
