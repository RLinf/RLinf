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

"""Control-plane worker for external vLLM-Omni embodied rollout servers."""

from __future__ import annotations

import gc
import json
import os
import signal
import socket
import subprocess
import time
import uuid
from contextlib import contextmanager
from ipaddress import ip_address
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import requests
import torch
import yaml
from omegaconf import DictConfig, OmegaConf

from rlinf.hybrid_engines.weight_syncer import WeightSyncer
from rlinf.hybrid_engines.weight_syncer.bucket_syncer import BucketWeightSyncer
from rlinf.scheduler import Cluster, ComponentPlacement, Worker
from rlinf.utils.ckpt_convertor.openpi.openpi_to_openpi_pytorch import (
    new_to_old_state_dict,
)
from rlinf.utils.placement import HybridComponentPlacement

_DIST_ENV_KEYS = (
    "MASTER_ADDR",
    "MASTER_PORT",
    "RANK",
    "LOCAL_RANK",
    "WORLD_SIZE",
    "LOCAL_WORLD_SIZE",
    "GROUP_RANK",
)
_FINISH_MAX_ATTEMPTS = 3
_FINISH_RETRY_DELAY_S = 0.5


def _resolve_deploy_config_backends(deploy_cfg_path: str) -> set[str]:
    """Extract normalized weight-transfer backend names from an Omni deploy YAML."""
    path = Path(deploy_cfg_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"vLLM-Omni deploy_config file not found: {deploy_cfg_path!r}"
        )
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return set()

    backends: set[str] = set()

    def _collect(node: Any) -> None:
        if not isinstance(node, dict):
            return
        wte_cfg = node.get("weight_transfer_config")
        if isinstance(wte_cfg, dict) and wte_cfg.get("backend") is not None:
            value = str(wte_cfg["backend"]).strip().lower()
            if value:
                backends.add(value)

    _collect(data)
    stages = data.get("stages")
    if isinstance(stages, list):
        for stage in stages:
            if not isinstance(stage, dict):
                continue
            _collect(stage)
            _collect(stage.get("engine_args"))
    return backends


def _validate_deploy_config_backend(deploy_cfg_path: str, wte_backend: str) -> None:
    """Reject mismatches between client weight_transfer_backend and deploy YAML."""
    expected = str(wte_backend).strip().lower()
    backends = _resolve_deploy_config_backends(deploy_cfg_path)
    if len(backends) > 1:
        raise ValueError(
            f"Conflicting weight_transfer_config.backend values {sorted(backends)} "
            f"in deploy_config {deploy_cfg_path!r} (expected {expected!r} from "
            "rollout.vllm_omni.weight_transfer_backend)."
        )
    if backends and next(iter(backends)) != expected:
        yaml_backend = next(iter(backends))
        raise ValueError(
            f"weight_transfer_backend mismatch: rollout.vllm_omni.weight_transfer_backend "
            f"is {expected!r}, but deploy_config {deploy_cfg_path!r} configures "
            f"{yaml_backend!r}. Update one so both sides match before launching the server."
        )


def _is_ip_literal(host: str) -> bool:
    try:
        ip_address(host)
        return True
    except ValueError:
        return False


class _ManagedOmniServer:
    """Spawn and tear down an external ``vllm serve --omni`` subprocess."""

    def __init__(
        self,
        *,
        command: list[str],
        host: str,
        port: int,
        gpu_ids: str,
        env: dict[str, str],
        log_path: str,
        startup_timeout_s: float = 300.0,
    ) -> None:
        self.command = list(command)
        self.host = host
        self.port = int(port)
        self.gpu_ids = str(gpu_ids)
        self.env = dict(env)
        self.log_path = str(log_path)
        self.startup_timeout_s = float(startup_timeout_s)
        addr = ip_address(host) if _is_ip_literal(host) else None
        self._family = (
            socket.AF_INET6
            if addr is not None and addr.version == 6
            else socket.AF_INET
        )
        authority = f"[{host}]" if addr is not None and addr.version == 6 else host
        self.base_url = f"http://{authority}:{self.port}"
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._log_file = None
        self._http = requests.Session()
        self._http.trust_env = False

    def _build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        for key in _DIST_ENV_KEYS:
            env.pop(key, None)
        env["CUDA_VISIBLE_DEVICES"] = self.gpu_ids
        env.pop("VLLM_ALLOW_INSECURE_SERIALIZATION", None)
        env.update(self.env)
        return env

    def _check_port_available(self) -> None:
        with socket.socket(self._family, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((self.host, self.port))
            probe.listen(1)

    def start(self, wait_ready: bool = True) -> None:
        """Launch the server process group and optionally wait for ``/health``."""
        if self._proc is not None and self._proc.poll() is None:
            raise RuntimeError(f"vLLM-Omni server already running at {self.base_url}")
        self._check_port_available()
        log_file_path = Path(self.log_path)
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = log_file_path.open("ab")
        try:
            proc = subprocess.Popen(
                self.command,
                env=self._build_env(),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except BaseException:
            log_file.close()
            raise
        self._log_file = log_file
        self._proc = proc
        if wait_ready:
            try:
                self.wait_ready()
            except BaseException:
                self.stop()
                raise

    def wait_ready(self) -> None:
        """Poll ``GET /health`` until HTTP 200 or startup timeout."""
        if self._proc is None:
            raise RuntimeError("Server process has not been started.")
        deadline = time.monotonic() + self.startup_timeout_s
        health_url = f"{self.base_url}/health"
        while time.monotonic() < deadline:
            rc = self._proc.poll()
            if rc is not None:
                raise RuntimeError(
                    f"vLLM-Omni server at {self.base_url} exited during startup "
                    f"(code={rc}, log={self.log_path})."
                )
            try:
                if self._http.get(health_url, timeout=2.0).status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(0.5)
        raise TimeoutError(
            f"vLLM-Omni server at {self.base_url} was not ready after "
            f"{self.startup_timeout_s}s (log={self.log_path})."
        )

    def stop(self) -> None:
        """Terminate the entire process group and release HTTP/log handles."""
        proc, self._proc = self._proc, None
        try:
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    proc.terminate()
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        proc.kill()
                    proc.wait(timeout=5.0)
        finally:
            if self._log_file is not None:
                try:
                    self._log_file.close()
                finally:
                    self._log_file = None
            self._http.close()


class _VllmOmniWteClient:
    """Named-session Omni WTE client reusing PR #2000's ``vllm.wte`` transport."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 120.0,
        wte_backend: str = "ipc",
        nccl_lib_path: Optional[str] = None,
        device_index: int = 0,
        workers_per_server: int = 1,
    ) -> None:
        from rlinf.workers.rollout.vllm.wte.client import WteHttpClient

        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.wte_backend = str(wte_backend).strip().lower()
        if self.wte_backend not in ("ipc", "nccl"):
            raise ValueError(
                f"Unsupported weight_transfer_backend {wte_backend!r}; expected 'ipc' or 'nccl'."
            )
        self.nccl_lib_path = nccl_lib_path
        self.device_index = int(device_index)
        self.workers_per_server = int(workers_per_server)
        self._wte_client = WteHttpClient(
            self.base_url, timeout=self.timeout, device_index=self.device_index
        )
        self._nccl_sender: Any = None
        self._wte_initialized = False
        self._active_update_id: Optional[str] = None

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        resp = self._wte_client._session.post(
            self.base_url + path, json=payload, timeout=self.timeout
        )
        resp.raise_for_status()
        if not resp.content:
            return {}
        data = resp.json()
        return data if isinstance(data, dict) else {"value": data}

    def get_json(self, path: str, timeout: Optional[float] = None) -> dict[str, Any]:
        """Issue a GET request using the pooled HTTP session."""
        resp = self._wte_client._session.get(
            self.base_url + path,
            timeout=self.timeout if timeout is None else float(timeout),
        )
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, dict) else {"value": data}

    async def post_collective(
        self,
        path: str,
        payload: dict[str, Any],
        deadline: float,
        *,
        session: Any,
    ) -> dict[str, Any]:
        """Inject ``update_info.update_id`` for NCCL chunks, then delegate to #2000."""
        if (
            path == "/update_weights"
            and self._active_update_id is not None
            and isinstance(payload.get("update_info"), dict)
            and "update_id" not in payload["update_info"]
        ):
            payload = dict(payload)
            update_info = dict(payload["update_info"])
            update_info["update_id"] = self._active_update_id
            payload["update_info"] = update_info
        return await self._wte_client.post_collective(
            path, payload, deadline, session=session
        )

    def ensure_wte_initialized(self) -> None:
        """Lazily initialize the IPC or NCCL WTE transport once."""
        if self._wte_initialized:
            return
        if self.wte_backend == "ipc":
            from rlinf.workers.rollout.vllm.wte.cuda_ipc import validate_cuda_device

            validate_cuda_device(self.device_index)
            self._wte_client.init_weight_transfer_engine()
        else:
            from rlinf.workers.rollout.vllm.wte.nccl_sender import NcclWteSender

            sender = NcclWteSender(
                device_index=self.device_index,
                nccl_lib_path=self.nccl_lib_path,
                timeout=self.timeout,
            )
            try:
                sender.init_group([self], workers_per_server=self.workers_per_server)
            except BaseException:
                sender.destroy(shutdown_receivers=False)
                raise
            self._nccl_sender = sender
        self._wte_initialized = True

    def start_weight_update(self, *, update_id: str) -> dict[str, Any]:
        """Open a named Omni weight-update session."""
        self._active_update_id = update_id
        return self._post_json("/start_weight_update", {"update_id": update_id})

    def update_weights(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        update_id: Optional[str] = None,
    ) -> None:
        """Send one weight chunk carrying the active session ``update_id``."""
        self.ensure_wte_initialized()
        effective_id = update_id if update_id is not None else self._active_update_id
        if self.wte_backend == "ipc":
            from rlinf.workers.rollout.vllm.wte.cuda_ipc import (
                _encode_cuda_ipc_handles,
            )

            payload, live_tensors = _encode_cuda_ipc_handles(
                tensors, device_index=self.device_index
            )
            if effective_id is not None:
                payload["update_id"] = effective_id
            try:
                self._wte_client._post("/update_weights", {"update_info": payload})
            finally:
                del live_tensors
        else:
            prev_id = self._active_update_id
            self._active_update_id = effective_id
            try:
                self._nccl_sender.broadcast_tensors(tensors)
            finally:
                self._active_update_id = prev_id

    def finish_weight_update(
        self, *, update_id: str, weight_version: str
    ) -> dict[str, Any]:
        """Commit the named session at ``weight_version``."""
        result = self._post_json(
            "/finish_weight_update",
            {"update_id": update_id, "weight_version": str(weight_version)},
        )
        self._active_update_id = None
        return result

    def abort_weight_update(self, *, update_id: str) -> dict[str, Any]:
        """Abort the named session without advancing ``weight_version``."""
        result = self._post_json("/abort_weight_update", {"update_id": update_id})
        self._active_update_id = None
        return result

    def close(self) -> None:
        """Destroy any active NCCL communicator and close the HTTP session."""
        try:
            if self._nccl_sender is not None:
                self._nccl_sender.destroy(shutdown_receivers=False)
                self._nccl_sender = None
        finally:
            self._wte_client.close()


class _VllmOmniWTEWeightTarget(torch.nn.Module):
    """BucketWeightSyncer target streaming actor weights via WTE."""

    def __init__(self, client: _VllmOmniWteClient) -> None:
        super().__init__()
        self.client = client
        self.active_update_id: Optional[str] = None
        self.loaded_count = 0

    def load_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        strict: bool = True,
        assign: bool = False,
    ) -> None:
        del strict, assign
        normalized = {
            (name[len("model.") :] if name.startswith("model.") else name): tensor
            for name, tensor in state_dict.items()
            if not name.startswith(("value_head.", "model.value_head."))
        }
        if not normalized:
            return
        converted = new_to_old_state_dict(normalized)
        self.client.update_weights(converted, update_id=self.active_update_id)
        self.loaded_count += len(converted)


def _load_checkpoint_state_dict(ckpt_path: str) -> dict[str, Any]:
    """Load a PyTorch checkpoint file and unwrap common ``model``/``state_dict`` dicts."""
    raw = torch.load(ckpt_path, map_location="cpu")
    if isinstance(raw, dict) and not any(torch.is_tensor(v) for v in raw.values()):
        for key in ("model", "state_dict"):
            if isinstance(raw.get(key), dict):
                return raw[key]
    return raw


class VllmOmniWorker(Worker):
    """Control-plane worker owning vLLM-Omni server lifecycle and WTE sync."""

    def __init__(
        self,
        cfg: DictConfig,
        placement: Optional[ComponentPlacement] = None,
    ) -> None:
        Worker.__init__(self)
        self.cfg = cfg
        raw_task_type = str(cfg.runner.get("task_type", "") or "")
        self.only_eval = bool(
            cfg.runner.get("only_eval", False) or raw_task_type == "embodied_eval"
        )
        self.model_cfg = cfg.rollout.model if self.only_eval else cfg.actor.model
        self.actor_group_name = (
            cfg.actor.get("group_name", None)
            if cfg.get("actor", None) is not None
            else None
        )

        if bool(cfg.rollout.get("enable_offload", False)):
            raise NotImplementedError(
                "VllmOmniWorker does not support rollout.enable_offload yet."
            )
        if bool(cfg.runner.get("enable_decoupled_mode", False)):
            raise NotImplementedError(
                "VllmOmniWorker does not support runner.enable_decoupled_mode yet."
            )

        self.placement = (
            placement
            if placement is not None
            else HybridComponentPlacement(cfg, Cluster())
        )
        rollout_world_size = self.placement.get_world_size("rollout")
        self.actor_weight_src_rank = 0
        self._weight_sync_rollout_ranks = list(range(rollout_world_size))
        self._weight_sync_is_sender = self._rank == 0

        self._omni_cfg = cfg.rollout.get("vllm_omni", {}) or {}
        self._server_url = self._resolve_server_url(rollout_world_size)
        self._timeout = float(self._omni_cfg.get("timeout", 120.0))
        ipc_devices = self._omni_cfg.get("ipc_device_indices", None)
        self._ipc_device_index = (
            int(list(ipc_devices)[self._rank % len(ipc_devices)])
            if ipc_devices
            else int(self._omni_cfg.get("ipc_device_index", 0))
        )

        self.version = 0
        self.policy_step = 0
        self._launcher: Optional[_ManagedOmniServer] = None
        self._client: Optional[_VllmOmniWteClient] = None
        self._weight_target: Optional[_VllmOmniWTEWeightTarget] = None
        self.weight_syncer = None
        self._sync_weight_comm_options = None
        if not self.only_eval:
            weight_syncer_cfg = OmegaConf.select(cfg, "weight_syncer", default=None)
            if weight_syncer_cfg is None:
                raise ValueError(
                    "weight_syncer config must be provided for VllmOmniWorker training"
                )
            self.weight_syncer = WeightSyncer.create(weight_syncer_cfg)
            self._sync_weight_comm_options = self.weight_syncer.comm_options

    def _resolve_server_url(self, rollout_world_size: int) -> str:
        auto_launch = bool(self._omni_cfg.get("auto_launch", False))
        server_urls = self._omni_cfg.get("server_urls", None)
        if server_urls is not None:
            urls = [str(u).strip().rstrip("/") for u in server_urls if str(u).strip()]
            if len(urls) != rollout_world_size or len(set(urls)) != rollout_world_size:
                raise ValueError(
                    f"Expected {rollout_world_size} distinct non-empty URLs in "
                    f"rollout.vllm_omni.server_urls, got {len(urls)} ({urls!r})."
                )
            return urls[self._rank]
        base_url = (
            str(self._omni_cfg.get("server_url", "http://127.0.0.1:8100"))
            .strip()
            .rstrip("/")
        )
        if rollout_world_size > 1 and not auto_launch:
            raise ValueError(
                "Multiple VllmOmniWorker ranks require "
                "rollout.vllm_omni.server_urls with one distinct URL per rank "
                "when auto_launch=false."
            )
        if auto_launch:
            parsed = urlparse(base_url)
            scheme = parsed.scheme or "http"
            host = parsed.hostname or "127.0.0.1"
            base_port = parsed.port or 8100
            port = base_port + (self._rank if rollout_world_size > 1 else 0)
            return f"{scheme}://{host}:{port}"
        return base_url

    def _launch_managed_server(self, wte_backend: str) -> None:
        deploy_cfg = self._omni_cfg.get("deploy_config", None)
        if deploy_cfg:
            _validate_deploy_config_backend(str(deploy_cfg), wte_backend)

        parsed = urlparse(self._server_url)
        port = parsed.port or (8100 + self._rank)
        host = parsed.hostname or "127.0.0.1"
        omni_bin = str(self._omni_cfg.get("server_bin", "vllm"))
        model_path = str(self._omni_cfg.get("model_path", self.model_cfg.model_path))
        gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", str(self._ipc_device_index))
        gpu_tag = str(gpu_id).replace(",", "_")
        extra_env = {
            "VLLM_OMNI_PI05_COMPILE": (
                "1" if bool(self._omni_cfg.get("compile_policy", False)) else "0"
            ),
            "VLLM_SERVER_DEV_MODE": "0",
        }
        if wte_backend == "ipc":
            extra_env["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
        cmd = [
            omni_bin,
            "serve",
            model_path,
            "--omni",
            "--host",
            host,
            "--port",
            str(port),
            "--enforce-eager",
            "--disable-log-stats",
        ]
        cmd.extend(
            ["--deploy-config", str(deploy_cfg)]
            if deploy_cfg
            else ["--weight-transfer-config", json.dumps({"backend": wte_backend})]
        )
        log_dir = str(self._omni_cfg.get("server_log_dir", "/tmp/rlinf_omni_servers"))
        self._launcher = _ManagedOmniServer(
            command=cmd,
            host=host,
            port=port,
            gpu_ids=gpu_id,
            env=extra_env,
            log_path=f"{log_dir}/omni_rank{self._rank}_gpu{gpu_tag}.log",
            startup_timeout_s=float(self._omni_cfg.get("startup_timeout_s", 300.0)),
        )
        self._launcher.start(wait_ready=True)

    def init_worker(self) -> None:
        """Optionally spawn ``vllm serve --omni``, verify capabilities, and bind WTE."""
        wte_backend = str(self._omni_cfg.get("weight_transfer_backend", "ipc"))
        self._launcher = None
        try:
            if bool(self._omni_cfg.get("auto_launch", False)):
                self._launch_managed_server(wte_backend)

            nccl_lib_path = self._omni_cfg.get("nccl_lib_path", None)
            workers_per_server = int(self._omni_cfg.get("workers_per_server", 1))
            self._client = _VllmOmniWteClient(
                self._server_url,
                timeout=self._timeout,
                wte_backend=wte_backend,
                nccl_lib_path=str(nccl_lib_path) if nccl_lib_path else None,
                device_index=self._ipc_device_index,
                workers_per_server=workers_per_server,
            )
            caps = self._client.get_json("/v1/rl/capabilities")
            ckpt_path = self.cfg.runner.get("ckpt_path", None)
            if not self.only_eval:
                for req_cap in ("train_trace", "weight_reload"):
                    if not caps.get(req_cap):
                        raise RuntimeError(
                            f"vLLM-Omni server at {self._server_url} lacks {req_cap} capability: {caps}"
                        )
            elif ckpt_path and not caps.get("weight_reload"):
                raise RuntimeError(
                    f"vLLM-Omni server at {self._server_url} lacks weight_reload "
                    f"capability required to load runner.ckpt_path={ckpt_path!r}. "
                    "Start vllm serve with --weight-transfer-config or set "
                    "rollout.model.model_path instead."
                )
            ver_str = str(caps.get("weight_version", "0"))
            self.version = int(ver_str) if ver_str.isdigit() else 0
            if not self.only_eval or ckpt_path:
                self._weight_target = _VllmOmniWTEWeightTarget(self._client)
            if self.only_eval and ckpt_path:
                raw = _load_checkpoint_state_dict(ckpt_path)
                with self._wte_update(self.version + 1):
                    self._weight_target.load_state_dict(raw, strict=False)
        except BaseException:
            self.stop()
            raise
        self.log_info(
            f"VllmOmniWorker[rank={self._rank}] ready at {self._server_url} "
            f"(version={self.version}, ipc_device={self._ipc_device_index})."
        )

    def get_server_url(self) -> str:
        """Return the HTTP endpoint URL registered with :class:`SessionServerWorker`."""
        return self._server_url

    def _finish_weight_update_with_retry(
        self, update_id: str, weight_version: str
    ) -> dict[str, Any]:
        assert self._client is not None
        for attempt in range(_FINISH_MAX_ATTEMPTS):
            if attempt > 0:
                try:
                    status = self._client.get_json("/get_weight_version", timeout=10.0)
                    if (
                        str(status.get("weight_version", "")) == weight_version
                        and status.get("inference_ready") is True
                        and status.get("requires_recovery") is False
                        and status.get("active_update_id") is None
                    ):
                        return status
                except requests.RequestException:
                    pass
            try:
                return self._client.finish_weight_update(
                    update_id=update_id, weight_version=weight_version
                )
            except requests.HTTPError:
                raise
            except requests.RequestException as exc:
                if attempt + 1 >= _FINISH_MAX_ATTEMPTS:
                    raise
                self.log_warning(
                    f"Transient error finishing WTE update {update_id!r} "
                    f"(v{weight_version}, attempt {attempt + 1}/{_FINISH_MAX_ATTEMPTS}): "
                    f"{exc}; retrying idempotently."
                )
                time.sleep(_FINISH_RETRY_DELAY_S * (attempt + 1))
        raise RuntimeError(f"Unreachable retry state for update_id={update_id!r}")

    def _abort_safely(self, token: str) -> None:
        if self._client is None:
            return
        try:
            self._client.abort_weight_update(update_id=token)
        except Exception as exc:
            self.log_warning(f"Failed to abort WTE update {token!r}: {exc}")

    @contextmanager
    def _wte_update(self, default_version: Any = None):
        if self._client is None or self._weight_target is None:
            raise RuntimeError("init_worker() must be called before weight sync.")
        self._weight_target.loaded_count = 0
        ver_hint = self.version + 1 if default_version is None else int(default_version)
        token = f"rlinf-rank{self._rank}-v{ver_hint}-{uuid.uuid4().hex[:8]}"
        state = {"version": ver_hint}
        self._client.ensure_wte_initialized()
        self._client.start_weight_update(update_id=token)
        self._weight_target.active_update_id = token
        stream_ok = False
        try:
            yield state
            target_ver = int(state["version"])
            if target_ver <= self.version:
                raise ValueError(
                    f"Weight publication version must strictly advance past "
                    f"{self.version}, got {target_ver}."
                )
            stream_ok = True
        except BaseException:
            self._abort_safely(token)
            raise
        finally:
            self._weight_target.active_update_id = None

        if stream_ok:
            try:
                fin = self._finish_weight_update_with_retry(token, str(target_ver))
            except requests.HTTPError:
                self._abort_safely(token)
                raise
            echoed = fin.get("weight_version") if isinstance(fin, dict) else None
            if echoed is not None and str(echoed) != str(target_ver):
                raise RuntimeError(
                    f"vLLM-Omni committed weight_version={echoed!r}, expected {target_ver!r}."
                )
            self.version = target_ver

    @Worker.timer("sync_model_from_actor")
    async def sync_model_from_actor(self) -> int:
        """Receive actor weights via BucketWeightSyncer and push via WTE."""
        if self.only_eval:
            raise RuntimeError("Standalone evaluation has no actor to synchronize")
        if self._client is None or self._weight_target is None:
            raise RuntimeError("init_worker() must be called before weight sync.")
        if not isinstance(self.weight_syncer, BucketWeightSyncer):
            raise NotImplementedError(
                f"Expected BucketWeightSyncer for VllmOmniWorker, got "
                f"{type(self.weight_syncer).__name__ if self.weight_syncer else None}."
            )

        async def recv_func() -> Any:
            return await self.broadcast(
                None,
                groups=[
                    (self.actor_group_name, self.actor_weight_src_rank),
                    (self._group_name, self._weight_sync_rollout_ranks),
                ],
                src=(self.actor_group_name, self.actor_weight_src_rank),
                async_op=True,
                options=self._sync_weight_comm_options,
            ).async_wait()

        async def send_func(data: Any) -> None:
            if not self._weight_sync_is_sender:
                return
            for actor_rank in range(self.placement.get_world_size("actor")):
                await self.send(
                    data,
                    dst_group_name=self.actor_group_name,
                    dst_rank=actor_rank,
                    async_op=True,
                    options=self._sync_weight_comm_options,
                ).async_wait()

        if not self.weight_syncer.receiver_initialized():
            await self.weight_syncer.init_receiver(
                state_dict=None, recv=recv_func, send=send_func
            )

        with self._wte_update() as state:
            state["version"] = int(
                await self.weight_syncer.apply(self._weight_target, recv_func)
            )
        try:
            self.policy_step = int(self.weight_syncer.last_policy_step)
        except RuntimeError:
            pass
        self.log_info(
            f"VllmOmniWorker weight update applied: version={self.version}, "
            f"policy_step={self.policy_step}, loaded={self._weight_target.loaded_count}."
        )
        gc.collect()
        if self.torch_platform is not None:
            self.torch_platform.empty_cache()
        return int(self.version)

    def stop(self) -> None:
        """Close the control client and stop any auto-launched server."""
        if self._client is not None:
            try:
                self._client.close()
            except Exception as exc:
                self.log_warning(f"Failed to close vLLM-Omni WTE client: {exc}")
            finally:
                self._client = None
        if self._launcher is not None:
            try:
                self._launcher.stop()
            finally:
                self._launcher = None

    def _shutdown(self, unregister: bool = True) -> None:
        try:
            self.stop()
        finally:
            super()._shutdown(unregister=unregister)
