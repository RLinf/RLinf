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

"""Spawn the vLLM HTTP frontend in the rollout worker's environment."""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import socket
import threading
import time
from ipaddress import ip_address
from typing import TYPE_CHECKING

import psutil
import requests

from rlinf.utils.http_client import no_proxy_env
from rlinf.workers.rollout.peer_whitelist import PeerWhitelistMiddleware

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Receive, Scope, Send


class WtePeerWhitelist:
    """Allow remote weight updates only from this instance's assigned actor node."""

    def __init__(self, app: ASGIApp) -> None:
        self._local = app
        inference = {"/v1/completions"}
        self._inference = PeerWhitelistMiddleware(app, allowed_paths=inference)
        self._sender = PeerWhitelistMiddleware(
            app,
            allowed_paths=inference
            | {
                "/init_weight_transfer_engine",
                "/start_weight_update",
                "/update_weights",
                "/finish_weight_update",
                "/shutdown_weight_transfer_engine",
            },
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        handler = self._inference
        client = scope.get("client")
        if scope["type"] == "http" and client:
            args = scope["app"].state.args
            if client[0] == args.host:
                # The owner uses its bound node address for pause and version reads.
                handler = self._local
            elif client[0] == args.rlinf_wte_sender_ip:
                handler = self._sender
        await handler(scope, receive, send)


def _watch_parent(parent_pid: int) -> None:
    # Ray can kill the owning worker without running its shutdown hook.
    while os.getppid() == parent_pid:
        time.sleep(1)
    os.killpg(os.getpgrp(), signal.SIGKILL)


def _configure_server_env(backend: str, engine_keep_alive_s: int) -> None:
    # The frontend creates its own distributed group on the assigned GPU.
    for key in (
        "MASTER_ADDR",
        "MASTER_PORT",
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "GROUP_RANK",
    ):
        os.environ.pop(key, None)
    os.environ["VLLM_HTTP_TIMEOUT_KEEP_ALIVE"] = str(engine_keep_alive_s)
    os.environ["VLLM_SERVER_DEV_MODE"] = "1"
    if backend == "ipc":
        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    else:
        os.environ.pop("VLLM_ALLOW_INSECURE_SERIALIZATION", None)


def _run_vllm_server(
    server_args: dict, parent_pid: int, engine_keep_alive_s: int
) -> None:
    os.setpgrp()
    threading.Thread(target=_watch_parent, args=(parent_pid,), daemon=True).start()
    _configure_server_env(
        server_args["weight_transfer_config"]["backend"], engine_keep_alive_s
    )
    with no_proxy_env():
        import uvloop
        from vllm.entrypoints.common.cli_args import (
            make_arg_parser,
            validate_parsed_serve_args,
        )
        from vllm.entrypoints.common.startup import cli_env_setup
        from vllm.entrypoints.launchers.api_server.entry import run_server
        from vllm.logger import configure_logging_from_args
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        cli_env_setup()
        parser = make_arg_parser(FlexibleArgumentParser())
        parser.set_defaults(**server_args)
        args = parser.parse_args([])
        configure_logging_from_args(args)
        validate_parsed_serve_args(args)
        # Only the TCP peer may identify a control request.
        uvloop.run(run_server(args, proxy_headers=False))


class VLLMServerProcess:
    """Own the local frontend, its engine processes and its control client."""

    def __init__(
        self,
        server_args: dict,
        port: int,
        *,
        engine_keep_alive_s: int,
        host: str = "127.0.0.1",
    ):
        address = ip_address(host)
        self._server_args = dict(server_args, host=str(address), port=port)
        self._engine_keep_alive_s = engine_keep_alive_s
        self._family = socket.AF_INET6 if address.version == 6 else socket.AF_INET
        authority = f"[{address}]" if address.version == 6 else str(address)
        self.base_url = f"http://{authority}:{port}"
        self._http = requests.Session()
        self._http.trust_env = False
        self._proc: mp.Process | None = None

    def start(self) -> None:
        """Spawn a server and wait until its own HTTP endpoint is healthy."""
        if self._proc is not None:
            raise RuntimeError(f"vLLM already started at {self.base_url}")
        with socket.socket(self._family) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((self._server_args["host"], self._server_args["port"]))
            probe.listen(1)
        # vLLM starts its own ready timer after frontend setup. Allow that
        # full window (600s by default) plus time to spawn and serve HTTP.
        timeout_s = int(os.environ.get("VLLM_ENGINE_READY_TIMEOUT_S", "600")) + 300
        proc = mp.get_context("spawn").Process(
            target=_run_vllm_server,
            args=(self._server_args, os.getpid(), self._engine_keep_alive_s),
            daemon=False,
        )
        proc.start()
        self._proc = proc
        try:
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                if not proc.is_alive():
                    raise RuntimeError(
                        f"vLLM at {self.base_url} exited during startup (code {proc.exitcode})"
                    )
                if self.is_alive():
                    return
                time.sleep(1)
            raise TimeoutError(
                f"vLLM at {self.base_url} was not ready after {timeout_s}s"
            )
        except BaseException:
            self.stop()
            raise

    def is_alive(self) -> bool:
        """Require the listening socket to belong to our own process group."""
        proc = self._proc
        if proc is None or not proc.is_alive():
            return False
        try:
            if self._http.get(f"{self.base_url}/health", timeout=2).status_code != 200:
                return False
        except requests.RequestException:
            return False
        # Never send IPC handles to a different process that won the port race.
        for conn in psutil.net_connections(kind="tcp"):
            if (
                conn.status == psutil.CONN_LISTEN
                and conn.laddr == (self._server_args["host"], self._server_args["port"])
                and conn.pid is not None
            ):
                try:
                    return os.getpgid(conn.pid) == proc.pid
                except (ProcessLookupError, PermissionError):
                    return False
        return False

    def control(self, path: str, **params: str) -> None:
        """Pause or resume the local generation scheduler."""
        self._http.post(
            self.base_url + path, params=params, timeout=120
        ).raise_for_status()

    def weight_info(self) -> dict:
        """Read the version actually loaded on this server."""
        response = self._http.get(f"{self.base_url}/weight_info", timeout=10)
        response.raise_for_status()
        return response.json()

    def stop(self) -> None:
        """Stop the entire server group even if its leader already exited."""
        proc, self._proc = self._proc, None
        try:
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    # The child may still be starting, before os.setpgrp().
                    if proc.is_alive():
                        proc.terminate()
                proc.join(timeout=10)
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    if proc.is_alive():
                        proc.kill()
                proc.join(timeout=5)
        finally:
            self._http.close()
