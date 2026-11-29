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

"""Unified HTTP + Native Weight Transfer Engine (WTE) client and managed server
launcher shared by RLinf's vLLM and vLLM-Omni rollout workers.

Requires zero ``vllm`` / ``vllm_omni`` imports in the RLinf training venv:
- Control plane: HTTP (``vllm#69590`` WTE lifecycle, ``vllm#70513`` WTE LoRA,
  ``vllm#70514`` pure-HTTP ``safetensors_b64`` LoRA, ``/sleep``, ``/wake_up``,
  ``/pause``, ``/resume``, ``/v1/chat/completions``, ``/v1/realtime/batch_step``).
- Data plane: PyTorch CUDA IPC handles (``reduce_tensor``) or pure HTTP
  base64 safetensors for lightweight LoRA updates.
"""

from __future__ import annotations

import atexit
import base64
import logging
import os
import pickle
import signal
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import requests
import torch

logger = logging.getLogger(__name__)


def _encode_cuda_ipc_handles(
    tensors: dict[str, torch.Tensor],
) -> dict[str, Any]:
    """Serialize a dict of CUDA tensors into vLLM IPCWeightTransferEngine payload."""
    from torch.multiprocessing.reductions import reduce_tensor

    names: list[str] = []
    dtype_names: list[str] = []
    shapes: list[list[int]] = []
    handle_dicts: list[dict[str, tuple]] = []

    for name, tensor in tensors.items():
        t = tensor.detach().contiguous()
        if not t.is_cuda:
            t = t.cuda()
        dev_uuid = str(torch.cuda.get_device_properties(t.device).uuid)
        _, args = reduce_tensor(t)
        names.append(name)
        dtype_names.append(str(t.dtype).replace("torch.", ""))
        shapes.append(list(t.shape))
        handle_dicts.append({dev_uuid: args})

    torch.cuda.synchronize()
    return {
        "names": names,
        "dtype_names": dtype_names,
        "shapes": shapes,
        "ipc_handles_pickled": base64.b64encode(pickle.dumps(handle_dicts)).decode("ascii"),
    }


def _encode_safetensors_b64(tensors: dict[str, torch.Tensor]) -> str:
    """Serialize a dict of tensors into base64-encoded safetensors bytes (#70514)."""
    from safetensors.torch import save as safetensors_save

    cpu_tensors = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    raw_bytes = safetensors_save(cpu_tensors)
    return base64.b64encode(raw_bytes).decode("ascii")


class WteHttpClient:
    """Unified HTTP + Native WTE client for vLLM nightly & vLLM-Omni servers."""

    def __init__(self, base_url: str, timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()
        self._wte_initialized = False

    def _post(self, path: str, payload: Optional[dict[str, Any]] = None, timeout: Optional[float] = None) -> dict[str, Any]:
        resp = self._session.post(
            f"{self.base_url}{path}",
            json=payload if payload is not None else {},
            timeout=timeout or self.timeout,
        )
        resp.raise_for_status()
        if not resp.content:
            return {}
        return resp.json()

    def _get(self, path: str, timeout: Optional[float] = None) -> Any:
        resp = self._session.get(
            f"{self.base_url}{path}",
            timeout=timeout or self.timeout,
        )
        resp.raise_for_status()
        if not resp.content:
            return {}
        try:
            return resp.json()
        except ValueError:
            return resp.text

    # ------------------------------------------------------------------
    # Health, version & lifecycle
    # ------------------------------------------------------------------
    def is_healthy(self, timeout: float = 3.0) -> bool:
        try:
            resp = self._session.get(f"{self.base_url}/health", timeout=timeout)
            return resp.status_code == 200
        except Exception:
            return False

    def wait_ready(self, timeout_s: float = 300.0, poll_interval: float = 1.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.is_healthy(timeout=2.0):
                return
            time.sleep(poll_interval)
        raise TimeoutError(f"Server at {self.base_url} did not become healthy within {timeout_s}s")

    def get_weight_version(self) -> Any:
        return self._get("/get_weight_version", timeout=10.0)

    def sleep(self, level: int = 1) -> dict[str, Any]:
        return self._post(f"/sleep?level={level}")

    def wake_up(self, tags: Optional[list[str]] = None) -> dict[str, Any]:
        q = ""
        if tags:
            q = "?" + "&".join(f"tags={t}" for t in tags)
        return self._post(f"/wake_up{q}")

    def pause(self, mode: str = "wait", clear_cache: bool = False) -> dict[str, Any]:
        return self._post(f"/pause?mode={mode}&clear_cache={'true' if clear_cache else 'false'}")

    def resume(self) -> dict[str, Any]:
        return self._post("/resume")

    # ------------------------------------------------------------------
    # Native WTE Full-Weight Lifecycle (vllm#69590)
    # ------------------------------------------------------------------
    def init_weight_transfer_engine(self, init_info: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        res = self._post("/init_weight_transfer_engine", {"init_info": init_info or {}})
        self._wte_initialized = True
        return res

    def ensure_wte_initialized(self) -> None:
        if not self._wte_initialized:
            self.init_weight_transfer_engine({})

    def start_weight_update(
        self,
        weight_version: Optional[str] = None,
        lora_adapter: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if weight_version is not None:
            payload["weight_version"] = str(weight_version)
        if lora_adapter is not None:
            payload["lora_adapter"] = lora_adapter
        return self._post("/start_weight_update", payload)

    def update_weights_ipc(
        self,
        tensors: dict[str, torch.Tensor],
        lora_name: Optional[str] = None,
        is_checkpoint_format: bool = True,
    ) -> dict[str, Any]:
        """Push tensors over CUDA IPC WTE (works for both base weights and #70513 LoRA)."""
        self.ensure_wte_initialized()
        if lora_name is not None:
            prefixed = {
                (k if k.startswith(f"{lora_name}:") else f"{lora_name}:{k}"): v
                for k, v in tensors.items()
            }
        else:
            prefixed = tensors
        ipc_payload = _encode_cuda_ipc_handles(prefixed)
        return self._post("/update_weights", {"update_info": ipc_payload})

    def update_lora_weights_http(
        self,
        tensors: dict[str, torch.Tensor],
        lora_name: Optional[str] = None,
    ) -> dict[str, Any]:
        """Push LoRA tensors via pure-HTTP base64 safetensors (#70514, no WTE required)."""
        b64 = _encode_safetensors_b64(tensors)
        info: dict[str, Any] = {"safetensors_b64": b64}
        if lora_name is not None:
            info["lora_name"] = lora_name
        return self._post("/update_weights", {"update_info": info})

    def finish_weight_update(
        self,
        weight_version: Optional[str] = None,
        abort: bool = False,
        reset_prefix_cache: Optional[bool] = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if weight_version is not None:
            payload["weight_version"] = str(weight_version)
        if abort:
            payload["abort"] = True
        if reset_prefix_cache is not None:
            payload["reset_prefix_cache"] = reset_prefix_cache
        return self._post("/finish_weight_update", payload)

    def abort_weight_update(self) -> dict[str, Any]:
        return self._post("/abort_weight_update", {})

    # ------------------------------------------------------------------
    # Convenience high-level sync helpers
    # ------------------------------------------------------------------
    def sync_full_weights_ipc(
        self,
        tensors: dict[str, torch.Tensor],
        weight_version: Optional[str] = None,
        chunk_size: int = 64,
    ) -> dict[str, Any]:
        self.ensure_wte_initialized()
        self.start_weight_update(weight_version=weight_version)
        items = list(tensors.items())
        try:
            for i in range(0, len(items), chunk_size):
                chunk = dict(items[i : i + chunk_size])
                self.update_weights_ipc(chunk)
            return self.finish_weight_update(weight_version=weight_version)
        except Exception:
            try:
                self.finish_weight_update(abort=True)
            except Exception:
                try:
                    self.abort_weight_update()
                except Exception:
                    pass
            raise

    def sync_lora_adapters(
        self,
        lora_adapters: list[dict[str, Any]],
        adapter_tensors: dict[str, dict[str, torch.Tensor]],
        mode: str = "ipc",
        weight_version: Optional[str] = None,
        reset_prefix_cache: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Sync one or more LoRA adapters via #70513 (mode='ipc') or #70514 (mode='http')."""
        if mode == "ipc":
            self.ensure_wte_initialized()
        results: dict[str, Any] = {}
        for spec in lora_adapters:
            name = spec["lora_name"]
            tdict = adapter_tensors[name]
            start_res = self.start_weight_update(lora_adapter=spec)
            if mode == "ipc":
                self.update_weights_ipc(tdict)
            elif mode == "http":
                self.update_lora_weights_http(tdict)
            else:
                raise ValueError(f"Unsupported LoRA sync mode: {mode}")
            fin_res = self.finish_weight_update(
                weight_version=weight_version,
                reset_prefix_cache=reset_prefix_cache,
            )
            results[name] = {"start": start_res, "finish": fin_res}
        return {"adapters": results, "finish": results[lora_adapters[-1]["lora_name"]]["finish"]}

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------
    def chat_completions(self, payload: dict[str, Any], timeout: Optional[float] = None) -> dict[str, Any]:
        return self._post("/v1/chat/completions", payload, timeout=timeout)

    def completions(self, payload: dict[str, Any], timeout: Optional[float] = None) -> dict[str, Any]:
        return self._post("/v1/completions", payload, timeout=timeout)


@dataclass
class ManagedServerConfig:
    """Configuration for auto-launching an external vLLM or vLLM-Omni HTTP server."""

    command: list[str]
    host: str = "127.0.0.1"
    port: int = 8100
    gpu_ids: str = "0"
    env: dict[str, str] = field(default_factory=dict)
    log_path: Optional[str] = None
    startup_timeout_s: float = 300.0


class ManagedHttpServerLauncher:
    """Lifecycle & fault-tolerance manager for an external vLLM / vLLM-Omni server."""

    def __init__(self, cfg: ManagedServerConfig):
        self.cfg = cfg
        self.base_url = f"http://{cfg.host}:{cfg.port}"
        self.client = WteHttpClient(self.base_url)
        self._proc: Optional[subprocess.Popen] = None
        self._log_file: Optional[Any] = None
        self.restart_count = 0
        atexit.register(self.stop)

    def start(self, wait_ready: bool = True) -> WteHttpClient:
        if self._proc is not None and self._proc.poll() is None:
            return self.client

        env = os.environ.copy()
        for _k in ("MASTER_ADDR", "MASTER_PORT", "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK"):
            env.pop(_k, None)
        env["MASTER_ADDR"] = "127.0.0.1"
        env["MASTER_PORT"] = str(29500 + (self.cfg.port % 1000))
        env["CUDA_VISIBLE_DEVICES"] = str(self.cfg.gpu_ids)
        env.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        env.setdefault("VLLM_SERVER_DEV_MODE", "1")
        env.update(self.cfg.env)

        stdout_target = subprocess.DEVNULL
        stderr_target = subprocess.STDOUT
        if self.cfg.log_path:
            os.makedirs(os.path.dirname(self.cfg.log_path), exist_ok=True)
            self._log_file = open(self.cfg.log_path, "ab")
            stdout_target = self._log_file

        logger.info(
            "ManagedHttpServerLauncher: starting server on GPU %s (%s): %s",
            self.cfg.gpu_ids,
            self.base_url,
            " ".join(self.cfg.command),
        )
        self._proc = subprocess.Popen(
            self.cfg.command,
            env=env,
            stdout=stdout_target,
            stderr=stderr_target,
            start_new_session=True,
        )
        self.client._wte_initialized = False

        if wait_ready:
            self.wait_ready()
        return self.client

    def wait_ready(self) -> None:
        deadline = time.monotonic() + self.cfg.startup_timeout_s
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(
                    f"Managed server at {self.base_url} exited prematurely with code {self._proc.returncode} "
                    f"(log: {self.cfg.log_path})"
                )
            if self.client.is_healthy(timeout=2.0):
                return
            time.sleep(1.0)
        raise TimeoutError(f"Managed server at {self.base_url} failed to become ready within {self.cfg.startup_timeout_s}s")

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and self.client.is_healthy(timeout=2.0)

    def stop(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    os.killpg(os.getpgid(self._proc.pid), signal.SIGTERM)
                    try:
                        self._proc.wait(timeout=10.0)
                    except subprocess.TimeoutExpired:
                        os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
                        self._proc.wait(timeout=5.0)
            except ProcessLookupError:
                pass
            except Exception as exc:
                logger.warning("ManagedHttpServerLauncher: stop error: %s", exc)
            finally:
                self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    def ensure_healthy_or_restart(
        self,
        on_restart_catchup: Optional[Callable[[WteHttpClient], None]] = None,
    ) -> bool:
        """Check server liveness; if dead/unhealthy, respawn and replay latest weights.

        Returns True if a restart occurred, False if server was already healthy.
        """
        if self.is_alive():
            return False
        logger.warning(
            "ManagedHttpServerLauncher: server %s unhealthy/dead; restarting (attempt #%d)",
            self.base_url,
            self.restart_count + 1,
        )
        self.stop()
        self.restart_count += 1
        self.start(wait_ready=True)
        if on_restart_catchup is not None:
            on_restart_catchup(self.client)
        return True
