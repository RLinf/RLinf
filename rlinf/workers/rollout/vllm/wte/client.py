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

"""Control external vLLM and vLLM-Omni servers and synchronize weights over WTE."""

from __future__ import annotations

import base64
import os
import ssl
import time
import uuid
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Optional
from urllib.parse import urlsplit

if TYPE_CHECKING:
    import aiohttp

import requests
import torch

from rlinf.utils.logging import get_logger
from rlinf.workers.rollout.vllm.wte.cuda_ipc import (
    _encode_cuda_ipc_handles,
    validate_cuda_device,
)


def _encode_safetensors_b64(tensors: dict[str, torch.Tensor]) -> str:
    """Serialize a dict of tensors into base64-encoded safetensors bytes (#70514)."""
    from safetensors.torch import save as safetensors_save

    cpu_tensors = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    return base64.b64encode(safetensors_save(cpu_tensors)).decode("ascii")


class WteHttpClient:
    """Control vLLM and vLLM-Omni receivers and transfer trainer weights.

    IPC requires a shared NVIDIA GPU. NCCL connects NVIDIA GPUs across
    processes or hosts. HTTP control and HTTP LoRA need no CUDA device.
    Keep inference paused through the update. After a partial transfer,
    restore a consistent checkpoint before resuming inference.
    """

    def __init__(
        self,
        base_url: str,
        timeout: float = 120.0,
        wte_backend: str = "ipc",
        nccl_lib_path: Optional[str] = None,
        device_index: int = 0,
    ) -> None:
        if wte_backend not in ("ipc", "nccl"):
            raise ValueError(f"Unsupported WTE backend: {wte_backend}")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.wte_backend = wte_backend
        self.nccl_lib_path = nccl_lib_path
        self.device_index = device_index
        self._uncertain_update: Optional[str] = None
        # Legacy receivers bind start/finish IDs but reject them on chunks.
        self._active_update_id: Optional[str] = None
        self._chunk_update_id: Optional[str] = None
        self._session = requests.Session()
        endpoint = urlsplit(self.base_url)
        if endpoint.scheme == "http" and endpoint.hostname in {
            "localhost",
            "127.0.0.1",
            "::1",
        }:
            self._session.trust_env = False
        self._tls_context: Optional[ssl.SSLContext] = None
        self._wte_initialized = False
        self._nccl_sender: Any = None

    @classmethod
    def for_initialized_ipc(cls, base_url: str, device_index: int) -> WteHttpClient:
        """Attach an actor to IPC already initialized by its server worker."""
        client = cls(base_url, device_index=device_index)
        client._wte_initialized = True
        return client

    def close(self) -> None:
        """Release the trainer communicator and pooled HTTP connections."""
        try:
            if self._nccl_sender is not None:
                self._nccl_sender.destroy()
        finally:
            self._nccl_sender = None
            self._wte_initialized = False
            self._session.close()

    def _post(
        self,
        path: str,
        payload: Optional[dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        resp = self._session.post(
            f"{self.base_url}{path}",
            json=payload if payload is not None else {},
            timeout=timeout or self.timeout,
        )
        resp.raise_for_status()
        return resp.json() if resp.content else {}

    async def post_collective(
        self,
        path: str,
        payload: dict,
        deadline: float,
        *,
        session: aiohttp.ClientSession,
    ) -> dict:
        """Send a collective control request within the group's wall-clock deadline."""
        import aiohttp

        url = self.base_url + path
        tls = True
        if url.lower().startswith("https://"):
            settings = self._session.merge_environment_settings(
                url, {}, None, None, None
            )
            verify = settings["verify"]
            if verify is False:
                tls = False
            elif self._tls_context is not None:
                tls = self._tls_context
            else:
                ca = requests.certs.where() if verify is True else verify
                if ca and os.path.isdir(ca):
                    tls = ssl.create_default_context(capath=ca)
                else:
                    tls = ssl.create_default_context(cafile=ca)
                cert = settings["cert"]
                if cert:
                    if isinstance(cert, tuple):
                        tls.load_cert_chain(*cert)
                    else:
                        tls.load_cert_chain(cert)
                self._tls_context = tls
        remaining = min(self.timeout, deadline - time.monotonic())
        if remaining <= 0:
            raise TimeoutError(f"Weight transfer deadline expired before {path}")
        timeout = aiohttp.ClientTimeout(total=remaining, ceil_threshold=float("inf"))
        try:
            async with session.post(
                url, json=payload, ssl=tls, timeout=timeout
            ) as response:
                response.raise_for_status()
                return (
                    await response.json(content_type=None)
                    if await response.read()
                    else {}
                )
        except aiohttp.ClientResponseError as exc:
            reply = requests.Response()
            reply.status_code = exc.status
            reply.url = str(exc.request_info.real_url)
            raise requests.HTTPError(str(exc), response=reply) from exc
        except aiohttp.ClientConnectionError as exc:
            raise requests.ConnectionError(str(exc)) from exc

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
    # Health, version & server lifecycle
    # ------------------------------------------------------------------
    def is_healthy(self, timeout: float = 3.0) -> bool:
        """Return whether the health endpoint responds with HTTP 200."""
        try:
            resp = self._session.get(f"{self.base_url}/health", timeout=timeout)
            return resp.status_code == 200
        except Exception:
            return False

    def wait_ready(self, timeout_s: float = 300.0, poll_interval: float = 1.0) -> None:
        """Poll the health endpoint until ready or raise TimeoutError."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.is_healthy(timeout=2.0):
                return
            time.sleep(poll_interval)
        raise TimeoutError(
            f"Server at {self.base_url} did not become healthy within {timeout_s}s"
        )

    def get_weight_version(self) -> Any:
        """Fetch receiver version metadata, including legacy Omni responses."""
        try:
            return self._get("/weight_info", timeout=10.0)
        except requests.HTTPError as exc:
            if exc.response is None or exc.response.status_code != 404:
                raise
            return self._get("/get_weight_version", timeout=10.0)

    def sleep(self, level: int = 1) -> dict[str, Any]:
        """Release receiver resources according to the requested sleep level."""
        return self._post(f"/sleep?level={level}")

    def wake_up(self, tags: Optional[list[str]] = None) -> dict[str, Any]:
        """Restore all receiver resources or just the specified tags."""
        q = "?" + "&".join(f"tags={t}" for t in tags) if tags else ""
        return self._post(f"/wake_up{q}")

    def pause(self, mode: str = "wait", clear_cache: bool = True) -> dict[str, Any]:
        """Pause inference and clear cached prefixes by default."""
        return self._post(
            f"/pause?mode={mode}&clear_cache={'true' if clear_cache else 'false'}"
        )

    def resume(self) -> dict[str, Any]:
        """Resume inference after all receivers have consistent weights."""
        return self._post("/resume")

    # ------------------------------------------------------------------
    # Native WTE Weight Transfer Lifecycle (vllm#69590, #70513, #70514)
    # ------------------------------------------------------------------
    def init_weight_transfer_engine(
        self,
        init_info: Optional[dict[str, Any]] = None,
        *,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        """Initialize the receiver with the transport-specific group settings."""
        res = self._post(
            "/init_weight_transfer_engine",
            {"init_info": init_info or {}},
            timeout=min(self.timeout, timeout) if timeout is not None else self.timeout,
        )
        self._wte_initialized = True
        return res

    def _receiver_world_size(self) -> int:
        try:
            info = self._get("/get_world_size")
        except requests.HTTPError as exc:
            if exc.response is None or exc.response.status_code != 404:
                raise
            # Legacy Omni deployments expose one receiver per HTTP endpoint.
            return 1
        size = info["world_size"]
        if type(size) is not int or size < 1:
            raise ValueError(f"Expected a positive receiver world size, got {size!r}")
        return size

    def ensure_wte_initialized(self, packed: bool = False) -> None:
        """Initialize the selected transport once per live receiver group."""
        if self._wte_initialized and (
            self._nccl_sender is None or self._nccl_sender.is_initialized
        ):
            return
        if self.wte_backend == "nccl":
            from rlinf.workers.rollout.vllm.wte.nccl_sender import NcclWteSender

            if self._nccl_sender is None:
                self._nccl_sender = NcclWteSender(
                    device_index=self.device_index,
                    nccl_lib_path=self.nccl_lib_path,
                    timeout=self.timeout,
                )
            try:
                self._nccl_sender.init_group(
                    [self],
                    packed=packed,
                    receiver_world_sizes=[self._receiver_world_size()],
                )
            except Exception:
                self._wte_initialized = False
                raise
            self._wte_initialized = True
            return
        if packed:
            raise ValueError("Packed updates require NCCL")
        self.init_weight_transfer_engine({})

    def start_weight_update(
        self,
        weight_version: Optional[str] = None,
        lora_adapter: Optional[dict[str, Any]] = None,
        update_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Open an update after the caller has paused inference on the receiver."""
        self.ensure_wte_initialized()
        payload: dict[str, Any] = {}
        if weight_version is not None:
            payload["weight_version"] = str(weight_version)
        if lora_adapter is not None:
            payload["lora_adapter"] = lora_adapter
        if update_id is not None:
            payload["update_id"] = update_id
        return self._start_update(payload)

    def _resolve_chunk_update_id(
        self, update_id: Optional[str], response: dict[str, Any]
    ) -> Optional[str]:
        """Check chunk ownership once per named session, before sending tensors."""
        if not isinstance(response, dict):
            raise requests.RequestException(
                "Expected a JSON object from start_weight_update"
            )
        if update_id is None or "update_id" not in response:
            return None
        echoed_id = response["update_id"]
        if echoed_id != update_id:
            raise requests.RequestException(
                f"Expected update_id {update_id!r}, got {echoed_id!r}"
            )
        if response.get("outcome") == "COMMITTED":
            # A retry after a lost finish response returns the published version.
            return None

        # Legacy Omni echoes the ID but forwards update_info to a strict vLLM
        # schema. Only receivers reporting an active session consume chunk IDs.
        status = self._get("/get_weight_version", timeout=min(self.timeout, 10.0))
        if not isinstance(status, dict) or "weight_version" not in status:
            raise requests.RequestException("Missing weight_version in session status")
        if "active_update_id" not in status:
            return None
        if status["active_update_id"] != update_id:
            raise requests.RequestException(
                f"Expected active_update_id {update_id!r}, got {status['active_update_id']!r}"
            )
        return update_id

    def _start_update(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._uncertain_update is not None:
            raise RuntimeError(
                f"Update {self._uncertain_update} at {self.base_url} is unresolved. "
                "Keep inference paused, restore the receiver, then reconnect with a new client."
            )
        update_id = payload.get("update_id")
        if self._active_update_id is not None and update_id != self._active_update_id:
            raise ValueError(f"Already updating {self._active_update_id!r}")
        response = None
        try:
            response = self._post("/start_weight_update", payload)
            self._chunk_update_id = self._resolve_chunk_update_id(update_id, response)
            self._active_update_id = (
                None if response.get("outcome") == "COMMITTED" else update_id
            )
            return response
        except requests.RequestException as exc:
            # Only a rejected start can skip abort. The status request runs after start.
            code = exc.response.status_code if exc.response is not None else None
            if response is None and code in {400, 401, 403, 404, 405, 409, 422}:
                raise
            if update_id is not None:
                try:
                    self.abort_weight_update(update_id=update_id)
                except requests.RequestException:
                    get_logger().warning(
                        "Could not confirm abort of %s", update_id, exc_info=True
                    )
                else:
                    raise exc
            self._uncertain_update = update_id or "(unidentified)"
            raise RuntimeError(
                f"Unknown start outcome at {self.base_url}. Keep inference paused, "
                "restore the receiver, then reconnect with a new client."
            ) from exc

    def weight_update_payload(self, info: dict[str, Any]) -> dict[str, Any]:
        """Bind a chunk to this receiver's acknowledged session."""
        if self._uncertain_update is not None:
            raise RuntimeError(
                "Unresolved weight update; restore the receiver before sending weights"
            )
        if self._chunk_update_id is not None:
            info = {**info, "update_id": self._chunk_update_id}
        return {"update_info": info}

    def update_weights_ipc(
        self,
        tensors: dict[str, torch.Tensor],
        lora_name: Optional[str] = None,
        device_index: Optional[int] = None,
        is_checkpoint_format: bool = True,
    ) -> dict[str, Any]:
        """Push tensors over CUDA IPC WTE (base weights and #70513 LoRA)."""
        if self.wte_backend != "ipc":
            raise ValueError("IPC updates require wte_backend='ipc'")
        if not is_checkpoint_format:
            raise ValueError("CUDA IPC updates require checkpoint-format tensors")
        if not tensors:
            return {"message": "empty"}
        self.ensure_wte_initialized()
        prefixed = (
            {
                (k if k.startswith(f"{lora_name}:") else f"{lora_name}:{k}"): v
                for k, v in tensors.items()
            }
            if lora_name is not None
            else tensors
        )
        dev_idx = self.device_index if device_index is None else device_index
        ipc_payload, live_tensors = _encode_cuda_ipc_handles(
            prefixed, device_index=dev_idx
        )
        try:
            return self._post(
                "/update_weights", self.weight_update_payload(ipc_payload)
            )
        finally:
            del live_tensors

    def update_weights_nccl(self, tensors: dict[str, torch.Tensor]) -> list[Any]:
        """Push tensors over cross-node NCCL WTE via :class:`NcclWteSender`."""
        if self.wte_backend != "nccl":
            raise ValueError("NCCL updates require wte_backend='nccl'")
        if not tensors:
            return []
        self.ensure_wte_initialized()
        if self._nccl_sender is None:
            raise RuntimeError("NCCL updates require a client-owned NCCL sender")
        return self._nccl_sender.broadcast_tensors(tensors, [self])

    def update_weights(
        self,
        tensors: dict[str, torch.Tensor],
        lora_name: Optional[str] = None,
        device_index: Optional[int] = None,
    ) -> Any:
        """Dispatch tensor transfer to the configured WTE backend (``ipc`` or ``nccl``)."""
        if self.wte_backend == "nccl":
            if lora_name is not None:
                raise ValueError("For NCCL, pass lora_adapter to start_weight_update()")
            if device_index is not None and device_index != self.device_index:
                raise ValueError(
                    f"NCCL uses device_index={self.device_index}, got {device_index}"
                )
            return self.update_weights_nccl(tensors)
        return self.update_weights_ipc(
            tensors, lora_name=lora_name, device_index=device_index
        )

    def update_lora_weights_http(
        self,
        tensors: dict[str, torch.Tensor],
        lora_name: Optional[str] = None,
    ) -> dict[str, Any]:
        """Push LoRA tensors via pure-HTTP base64 safetensors (#70514, no WTE required)."""
        info: dict[str, Any] = {"safetensors_b64": _encode_safetensors_b64(tensors)}
        if lora_name is not None:
            info["lora_name"] = lora_name
        return self._post("/update_weights", self.weight_update_payload(info))

    def finish_weight_update(
        self,
        weight_version: Optional[str] = None,
        abort: bool = False,
        reset_prefix_cache: Optional[bool] = None,
        update_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Publish the update or abort it when requested by the caller."""
        payload: dict[str, Any] = {}
        if weight_version is not None:
            payload["weight_version"] = str(weight_version)
        if abort:
            return self.abort_weight_update(update_id=update_id)
        if reset_prefix_cache is not None:
            payload["reset_prefix_cache"] = reset_prefix_cache
        return self._end_update("/finish_weight_update", payload, update_id)

    def abort_weight_update(self, update_id: Optional[str] = None) -> dict[str, Any]:
        """Request cancellation without assuming previously written tensors roll back."""
        return self._end_update("/abort_weight_update", {}, update_id)

    def _end_update(self, path: str, payload: dict, update_id: Optional[str]) -> dict:
        active = self._active_update_id
        if update_id is None:
            update_id = active
        elif active is not None and update_id != active:
            raise ValueError(f"Expected active update {active!r}, got {update_id!r}")
        if update_id is not None:
            payload["update_id"] = update_id
        try:
            return self._post(path, payload)
        except Exception:
            # Losing the response does not prove that the receiver rolled back.
            self._uncertain_update = update_id or "(unidentified)"
            raise
        finally:
            self._chunk_update_id = None
            self._active_update_id = None

    # ------------------------------------------------------------------
    # High-level sync helpers
    # ------------------------------------------------------------------
    def sync_full_weights(
        self,
        tensors: dict[str, torch.Tensor],
        weight_version: Optional[str] = None,
        chunk_size: int = 64,
    ) -> dict[str, Any]:
        """Send a full update while the caller keeps inference quiesced.

        A lost finish response leaves the outcome unknown. Query the version
        and restore the receiver if a partial update cannot be ruled out.
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not tensors:
            raise ValueError("Expected at least one weight tensor")
        if self.wte_backend == "nccl":
            from rlinf.workers.rollout.vllm.wte.nccl_sender import validate_nccl_dtypes

            validate_nccl_dtypes(tensors)
        # Snapshot the chunk order before opening the receiver session.
        items = list(tensors.items())
        return self.sync_buckets(
            (dict(items[i : i + chunk_size]) for i in range(0, len(items), chunk_size)),
            weight_version,
        )

    def sync_buckets(
        self,
        buckets: Iterable[dict[str, torch.Tensor]],
        weight_version: Optional[str] = None,
    ) -> dict[str, Any]:
        """Publish a nonempty, prevalidated stream while inference is paused.

        The caller owns distributed gather order and metadata validation.
        A failed stream can leave partial weights. Keep the receiver paused
        until a consistent checkpoint has been restored.
        """
        validate_cuda_device(self.device_index)
        stream = iter(buckets)
        first = next(stream, None)
        if not first:
            raise ValueError("Expected a nonempty first weight bucket")
        update_id = uuid.uuid4().hex
        start = self.start_weight_update(
            weight_version=weight_version, update_id=update_id
        )
        if start.get("outcome") == "COMMITTED":
            return start
        try:
            self.update_weights(first)
            del first
            for bucket in stream:
                if not bucket:
                    raise ValueError("Unexpected empty weight bucket")
                self.update_weights(bucket)
                del bucket
            return self.finish_weight_update(
                weight_version=weight_version, update_id=update_id
            )
        except Exception:
            self._abort_failed_update(update_id)
            raise

    def _abort_failed_update(self, update_id: str) -> None:
        try:
            self.abort_weight_update(update_id=update_id)
        except Exception:
            get_logger().exception(
                "Could not abort weight update at %s; restore the receiver before serving",
                self.base_url,
            )

    def sync_lora_adapters(
        self,
        lora_adapters: list[dict[str, Any]],
        adapter_tensors: dict[str, dict[str, torch.Tensor]],
        mode: str = "ipc",
        weight_version: Optional[str] = None,
        reset_prefix_cache: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Sync adapters over colocated IPC or device-independent HTTP."""
        if mode not in ("ipc", "http"):
            raise ValueError(f"Unsupported LoRA sync mode: {mode}")
        if not lora_adapters:
            raise ValueError("Expected at least one LoRA adapter")
        if mode == "ipc":
            if self.wte_backend != "ipc":
                raise ValueError("IPC LoRA requires wte_backend='ipc'")
            validate_cuda_device(self.device_index)
        for spec in lora_adapters:
            name = spec["lora_name"]
            if not adapter_tensors.get(name):
                raise ValueError(f"Expected at least one tensor for adapter {name!r}")
        if mode == "ipc":
            self.ensure_wte_initialized()
        results: dict[str, Any] = {}
        for spec in lora_adapters:
            name = spec["lora_name"]
            tdict = adapter_tensors[name]
            update_id = uuid.uuid4().hex
            start_res = self._start_update(
                {"lora_adapter": spec, "update_id": update_id}
            )
            try:
                if mode == "ipc":
                    self.update_weights_ipc(tdict)
                else:
                    self.update_lora_weights_http(tdict)
                fin_res = self.finish_weight_update(
                    weight_version=weight_version,
                    reset_prefix_cache=reset_prefix_cache,
                    update_id=update_id,
                )
            except Exception:
                self._abort_failed_update(update_id)
                raise
            results[name] = {"start": start_res, "finish": fin_res}
        return {
            "adapters": results,
            "finish": results[lora_adapters[-1]["lora_name"]]["finish"],
        }
