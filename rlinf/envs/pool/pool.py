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

"""Unified EnvPool supporting batched stepping and async session leases."""

from __future__ import annotations

import asyncio
import contextlib
import os
import pickle
import struct
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import numpy as np
import torch

from rlinf.scheduler import (
    BinaryFrameCodec,
    CompressionCodec,
    HTTPClient,
    RPCError,
    TransportError,
    TransportMode,
)
from rlinf.utils.logging import get_logger

from ..install.manifest import EnvManifest
from ..registry import EnvRegistry
from ..sandbox import (
    ExecResult,
    LeaseSpec,
    Sandbox,
    SandboxRegistry,
)
from .session import EnvSession, EvalResult, StepResult

logger = get_logger()


class _VectorMicroBatcher:
    """Coalesce concurrent per-lane async ``step()`` calls into one vec-env step."""

    @staticmethod
    def extract_lane_slice(batch_val: Any, lane_idx: int) -> Any:
        if isinstance(batch_val, (torch.Tensor, np.ndarray)) and batch_val.ndim > 0:
            return batch_val[lane_idx]
        if isinstance(batch_val, dict):
            return {
                k: _VectorMicroBatcher.extract_lane_slice(v, lane_idx)
                for k, v in batch_val.items()
            }
        if isinstance(batch_val, list) and lane_idx < len(batch_val):
            return batch_val[lane_idx]
        return batch_val

    def __init__(
        self,
        vec_env: Any,
        *,
        num_envs: int,
        window_ms: float = 2.0,
        active_lane_count_fn: Any,
    ) -> None:
        self._vec_env = vec_env
        self._num_envs = num_envs
        self._window_s = max(0.0, window_ms / 1000.0)
        self._active_lane_count_fn = active_lane_count_fn
        self._pending: dict[int, tuple[Any, asyncio.Future[StepResult]]] = {}
        self._flush_handle: asyncio.TimerHandle | None = None
        self._last_actions: dict[int, Any] = {}
        self.dispatch_count = 0

    async def submit(self, lane_id: int, action: Any) -> StepResult:
        if lane_id in self._pending and not self._pending[lane_id][1].done():
            raise RuntimeError(
                f"Concurrent step() on vector lane {lane_id} while a previous step is still pending."
            )
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[StepResult] = loop.create_future()
        self._pending[lane_id] = (action, fut)
        self._last_actions[lane_id] = action
        active_lanes = max(1, int(self._active_lane_count_fn()))
        if len(self._pending) >= active_lanes or self._window_s == 0.0:
            if self._flush_handle is not None:
                self._flush_handle.cancel()
                self._flush_handle = None
            self._flush()
        elif self._flush_handle is None:
            self._flush_handle = loop.call_later(self._window_s, self._flush)
        return await fut

    def _build_batch_actions(
        self,
        pending: dict[int, tuple[Any, asyncio.Future[StepResult]]],
        sample_action: Any,
    ) -> Any:
        if isinstance(sample_action, torch.Tensor):
            batched = torch.zeros(
                (self._num_envs, *sample_action.shape),
                dtype=sample_action.dtype,
                device=sample_action.device,
            )
            for idx, (act, _) in pending.items():
                batched[idx] = act
            return batched
        if isinstance(sample_action, np.ndarray):
            batched_np = np.zeros(
                (self._num_envs, *sample_action.shape),
                dtype=sample_action.dtype,
            )
            for idx, (act, _) in pending.items():
                batched_np[idx] = act
            return batched_np
        return [
            pending[i][0] if i in pending else self._last_actions.get(i, sample_action)
            for i in range(self._num_envs)
        ]

    def close(self) -> None:
        if self._flush_handle is not None:
            self._flush_handle.cancel()
            self._flush_handle = None
        for _, fut in self._pending.values():
            if not fut.done():
                fut.cancel()
        self._pending.clear()

    def _flush(self) -> None:
        self._flush_handle = None
        if not self._pending:
            return
        pending = self._pending
        self._pending = {}
        if all(fut.done() for _, fut in pending.values()):
            return
        sample_action = next(iter(pending.values()))[0]
        try:
            batched_actions = self._build_batch_actions(pending, sample_action)
            self.dispatch_count += 1
            raw = self._vec_env.step(batched_actions)
        except BaseException as exc:
            for _, fut in pending.values():
                if not fut.done():
                    fut.set_exception(exc)
            return

        for lane_id, (_, fut) in pending.items():
            if fut.done():
                continue
            if isinstance(raw, StepResult):
                res = raw
            elif isinstance(raw, tuple) and len(raw) == 5:
                obs, reward, term, trunc, info = raw
                res = StepResult(
                    observation=self.extract_lane_slice(obs, lane_id),
                    reward=float(self.extract_lane_slice(reward, lane_id)),
                    done=bool(self.extract_lane_slice(term, lane_id)),
                    truncated=bool(self.extract_lane_slice(trunc, lane_id)),
                    info=self.extract_lane_slice(info, lane_id)
                    if isinstance(info, (dict, list))
                    else {},
                )
            elif isinstance(raw, tuple) and len(raw) == 4:
                obs, reward, done, info = raw
                res = StepResult(
                    observation=self.extract_lane_slice(obs, lane_id),
                    reward=float(self.extract_lane_slice(reward, lane_id)),
                    done=bool(self.extract_lane_slice(done, lane_id)),
                    info=self.extract_lane_slice(info, lane_id)
                    if isinstance(info, (dict, list))
                    else {},
                )
            else:
                res = StepResult(observation=self.extract_lane_slice(raw, lane_id))
            fut.set_result(res)


class _SubprocessVectorEnv:
    """Isolated-venv proxy executing a ``mode="vector"`` env in its slot Python.

    Communicates over dedicated pipe file descriptors (leaving stdout/stderr
    untouched for simulator output) using length-prefixed pickle frames so
    installed packages in ``<dir>/envs/<name>`` do not need to exist in the
    caller's interpreter.
    """

    _HEADER = struct.Struct("!Q")
    _WORKER_SCRIPT = (
        "import importlib, importlib.util, os, pickle, struct, sys\n"
        "HDR = struct.Struct('!Q')\n"
        "r_fd, w_fd = int(sys.argv[1]), int(sys.argv[2])\n"
        "r_f = os.fdopen(r_fd, 'rb', buffering=0)\n"
        "w_f = os.fdopen(w_fd, 'wb', buffering=0)\n"
        "def _read_exact(n):\n"
        "    buf = bytearray()\n"
        "    while len(buf) < n:\n"
        "        chunk = r_f.read(n - len(buf))\n"
        "        if not chunk:\n"
        "            return None\n"
        "        buf.extend(chunk)\n"
        "    return bytes(buf)\n"
        "def _recv():\n"
        "    hdr = _read_exact(HDR.size)\n"
        "    if hdr is None:\n"
        "        return None\n"
        "    (size,) = HDR.unpack(hdr)\n"
        "    body = _read_exact(size)\n"
        "    return None if body is None else pickle.loads(body)\n"
        "def _send(obj):\n"
        "    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)\n"
        "    w_f.write(HDR.pack(len(data)) + data)\n"
        "env = None\n"
        "try:\n"
        "    while True:\n"
        "        req = _recv()\n"
        "        if req is None:\n"
        "            break\n"
        "        op = req[0]\n"
        "        if op == 'close':\n"
        "            if env is not None and callable(getattr(env, 'close', None)):\n"
        "                env.close()\n"
        "            _send(('ok', None))\n"
        "            break\n"
        "        try:\n"
        "            if op == 'init':\n"
        "                _, loader_spec, num_envs, env_cfg = req\n"
        "                mod_name, attr_name = loader_spec.split(':', 1)\n"
        "                loader = getattr(importlib.import_module(mod_name), attr_name)\n"
        "                env = loader(num_envs=num_envs, **env_cfg)\n"
        "                _send(('ok', {\n"
        "                    'has_chunk_step': callable(getattr(env, 'chunk_step', None)),\n"
        "                    'has_torch': importlib.util.find_spec('torch') is not None,\n"
        "                    'has_numpy': importlib.util.find_spec('numpy') is not None,\n"
        "                }))\n"
        "            elif op == 'reset':\n"
        "                _, args, kwargs = req\n"
        "                _send(('ok', env.reset(*args, **kwargs)))\n"
        "            elif op == 'step':\n"
        "                _send(('ok', env.step(req[1])))\n"
        "            elif op == 'chunk_step':\n"
        "                _send(('ok', env.chunk_step(req[1])))\n"
        "            elif op == 'call_opt':\n"
        "                fn = getattr(env, req[1], None)\n"
        "                _send(('ok', fn() if callable(fn) else None))\n"
        "            elif op == 'get_attr':\n"
        "                _send(('ok', getattr(env, req[1], req[2])))\n"
        "            elif op == 'set_attr':\n"
        "                setattr(env, req[1], req[2])\n"
        "                _send(('ok', None))\n"
        "            else:\n"
        "                _send(('err', ('ValueError', f'Unknown vector worker op {op!r}')))\n"
        "        except Exception as exc:\n"
        "            _send(('err', (type(exc).__name__, str(exc))))\n"
        "finally:\n"
        "    try:\n"
        "        r_f.close()\n"
        "    except Exception:\n"
        "        pass\n"
        "    try:\n"
        "        w_f.close()\n"
        "    except Exception:\n"
        "        pass\n"
    )

    def __init__(
        self,
        *,
        python_executable: Path,
        loader_spec: str,
        num_envs: int,
        env_cfg: dict[str, Any],
        env_vars: dict[str, str] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._closed = False
        self._has_chunk_step = False
        self._child_has_torch = True
        self._child_has_numpy = True
        p_to_c_r, p_to_c_w = os.pipe()
        c_to_p_r, c_to_p_w = os.pipe()
        merged_env = dict(os.environ)
        bin_dir = os.path.dirname(os.path.abspath(str(python_executable)))
        merged_env["PATH"] = f"{bin_dir}:{merged_env.get('PATH', '')}"
        if env_vars:
            merged_env.update(env_vars)
        try:
            self._proc = subprocess.Popen(
                [
                    str(python_executable),
                    "-c",
                    self._WORKER_SCRIPT,
                    str(p_to_c_r),
                    str(c_to_p_w),
                ],
                pass_fds=(p_to_c_r, c_to_p_w),
                env=merged_env,
            )
        except BaseException:
            for fd in (p_to_c_r, p_to_c_w, c_to_p_r, c_to_p_w):
                with contextlib.suppress(OSError):
                    os.close(fd)
            raise
        os.close(p_to_c_r)
        os.close(c_to_p_w)
        self._w_file = os.fdopen(p_to_c_w, "wb", buffering=0)
        self._r_file = os.fdopen(c_to_p_r, "rb", buffering=0)
        try:
            info = self._rpc(("init", loader_spec, num_envs, dict(env_cfg)))
            if isinstance(info, dict):
                self._has_chunk_step = bool(info.get("has_chunk_step"))
                self._child_has_torch = bool(info.get("has_torch", True))
                self._child_has_numpy = bool(info.get("has_numpy", True))
        except BaseException:
            self.close()
            raise

    def _prepare_outbound(self, obj: Any) -> Any:
        if self._child_has_torch and self._child_has_numpy:
            return obj
        if isinstance(obj, torch.Tensor):
            if not self._child_has_torch:
                cpu_t = obj.detach().cpu()
                return cpu_t.numpy() if self._child_has_numpy else cpu_t.tolist()
            return obj
        if not self._child_has_numpy:
            import numpy as np

            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, np.generic):
                return obj.item()
        if isinstance(obj, dict):
            return {k: self._prepare_outbound(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._prepare_outbound(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(self._prepare_outbound(v) for v in obj)
        return obj

    def _read_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self._r_file.read(n - len(buf))
            if not chunk:
                rc = self._proc.poll()
                raise RuntimeError(
                    f"Isolated vector environment subprocess exited unexpectedly (rc={rc})."
                )
            buf.extend(chunk)
        return bytes(buf)

    def _rpc(self, payload: Any) -> Any:
        with self._lock:
            if self._closed:
                raise RuntimeError("Isolated vector environment has been closed.")
            raw = pickle.dumps(
                self._prepare_outbound(payload), protocol=pickle.HIGHEST_PROTOCOL
            )
            self._w_file.write(self._HEADER.pack(len(raw)) + raw)
            (size,) = self._HEADER.unpack(self._read_exact(self._HEADER.size))
            status, value = pickle.loads(self._read_exact(size))
            if status == "ok":
                return value
            exc_name, exc_msg = value
            if exc_name == "NotImplementedError":
                raise NotImplementedError(exc_msg)
            if exc_name == "ValueError":
                raise ValueError(exc_msg)
            if exc_name == "ModuleNotFoundError":
                raise ModuleNotFoundError(exc_msg)
            raise RuntimeError(f"{exc_name}: {exc_msg}")

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        return self._rpc(("reset", args, kwargs))

    def step(self, actions: Any) -> Any:
        return self._rpc(("step", actions))

    @property
    def has_chunk_step(self) -> bool:
        return self._has_chunk_step

    def chunk_step(self, chunk_actions: Any) -> Any:
        if not self._has_chunk_step:
            raise NotImplementedError(
                "Isolated vector environment does not implement chunk_step()."
            )
        return self._rpc(("chunk_step", chunk_actions))

    def update_reset_state_ids(self) -> None:
        self._rpc(("call_opt", "update_reset_state_ids"))

    def offload(self) -> None:
        self._rpc(("call_opt", "offload"))

    def onload(self) -> None:
        self._rpc(("call_opt", "onload"))

    @property
    def is_start(self) -> bool:
        return bool(self._rpc(("get_attr", "is_start", True)))

    @is_start.setter
    def is_start(self, value: bool) -> None:
        self._rpc(("set_attr", "is_start", bool(value)))

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            with contextlib.suppress(Exception):
                raw = pickle.dumps(("close",), protocol=pickle.HIGHEST_PROTOCOL)
                self._w_file.write(self._HEADER.pack(len(raw)) + raw)
                (size,) = self._HEADER.unpack(self._read_exact(self._HEADER.size))
                pickle.loads(self._read_exact(size))
            with contextlib.suppress(Exception):
                self._w_file.close()
            with contextlib.suppress(Exception):
                self._r_file.close()
        if self._proc.poll() is None:
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)


class EnvPool:
    """Single user-facing pool for both embodied simulators and agentic sandboxes.

    Supports two calling styles through the same object:

    * Batched lockstep stepping: ``await pool.reset()`` and ``await pool.step(actions)``.
    * Async session leases: ``async with await pool.acquire(task=...) as env:``.

    Operates in embedded local mode when ``endpoint`` and ``cluster`` are unset,
    distributes across ``rlinf.scheduler.Cluster`` when ``cluster`` is passed,
    or attaches to a pre-warmed standalone :class:`EnvServer` over standard HTTP
    with zero-pickle binary frames when ``endpoint`` is provided.
    """

    def __init__(
        self,
        name: str,
        *,
        num_envs: int = 1,
        sandbox: Sandbox | None = None,
        dir: str | Path = ".rlinf",
        endpoint: str | None = None,
        cluster: Any | None = None,
        placement: Any | None = None,
        scratch_dir: str | Path | None = None,
        env_cfg: Any | None = None,
        seed_offset: int | None = None,
        total_num_processes: int | None = None,
        worker_info: Any | None = None,
        warm_size: int | None = None,
        envd_binary: str | Path | None = None,
        compression: CompressionCodec = "none",
        transport: TransportMode = "auto",
        local_device: str | torch.device | None = None,
        heartbeat_interval_s: float = 30.0,
        coalesce_window_ms: float | None = None,
    ) -> None:
        if num_envs <= 0:
            raise ValueError(f"Expected num_envs > 0, got {num_envs}.")
        if coalesce_window_ms is not None:
            if (
                isinstance(coalesce_window_ms, bool)
                or not isinstance(coalesce_window_ms, (int, float))
                or coalesce_window_ms < 0
            ):
                raise ValueError(
                    f"Expected coalesce_window_ms >= 0, got {coalesce_window_ms!r}."
                )
        if sandbox is not None:
            if not isinstance(sandbox, Sandbox):
                raise TypeError(
                    f"Expected Sandbox instance for 'sandbox', got "
                    f"{type(sandbox).__name__} ({sandbox!r}). Pass a Sandbox "
                    "object such as VenvSandbox(), NonoSandbox(), "
                    "BwrapSandbox(), or ContainerSandbox()."
                )
            if sandbox.is_started:
                raise ValueError(
                    f"Expected an unstarted Sandbox blueprint, got started "
                    f"{type(sandbox).__name__}."
                )
            sandbox = sandbox.clone()
        resolved_warm = (
            int(warm_size)
            if warm_size is not None
            else (
                sandbox.warm_size
                if sandbox is not None and sandbox.warm_size is not None
                else 0
            )
        )
        if resolved_warm < 0:
            raise ValueError(f"Expected warm_size >= 0, got {resolved_warm}.")
        if endpoint is not None and cluster is not None:
            raise ValueError("Cannot pass both 'endpoint' and 'cluster' to EnvPool.")

        self.name = name
        self.num_envs = num_envs
        self.sandbox_override: Sandbox | None = sandbox
        self.dir = Path(dir).expanduser().resolve()
        self.endpoint = endpoint.rstrip("/") if endpoint else None
        self._cluster = cluster
        self._placement = placement
        self.scratch_dir = (
            Path(scratch_dir).expanduser().resolve() if scratch_dir else None
        )
        self._raw_env_cfg = env_cfg
        self.env_cfg = self._normalize_env_cfg(env_cfg)
        self._seed_offset = seed_offset
        self._total_num_processes = total_num_processes
        self._worker_info = worker_info
        self.warm_size = min(resolved_warm, num_envs)
        self._envd_binary = self._resolve_envd_binary(envd_binary)
        self._codec = BinaryFrameCodec(compression=compression)
        self._codec.register_dataclass(StepResult)
        self._transport: TransportMode = transport
        if local_device is not None:
            self._local_device: torch.device | None = torch.device(local_device)
        elif self.endpoint is not None:
            from rlinf.scheduler.transport import AccelPlane

            self._local_device = AccelPlane.current_device(init_if_needed=False)
        else:
            self._local_device = None
        self._heartbeat_interval_s = heartbeat_interval_s
        self._coalesce_window_ms: float | None = (
            float(coalesce_window_ms) if coalesce_window_ms is not None else None
        )

        self._client_id = f"client-{uuid.uuid4().hex[:12]}"
        self._http_client: HTTPClient | None = None
        self._heartbeat_task: asyncio.Task[None] | None = None
        self._ray_backend: Any | None = None
        self._manifest: EnvManifest | None = None
        self._sandbox_template: Sandbox | None = None
        self._vec_env: Any | None = None
        self._vec_batcher: _VectorMicroBatcher | None = None
        self._free_vector_lanes: deque[int] = deque(range(num_envs))
        self._warm_standby: deque[Sandbox] = deque()
        self._task_warm: dict[str, deque[Sandbox]] = {}
        self._queued_prefetch: deque[dict[str, Any]] = deque()
        self._active_sessions: dict[str, EnvSession] = {}
        self._group_sessions: dict[str, set[str]] = {}
        self._batch_sessions: list[EnvSession] = []
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._paused_instances: set[int] = set()
        self._remote_extra_clients: dict[str, HTTPClient] = {}
        self._remote_batch_active = False
        self._remote_batch_size: int | None = None
        self._permit_cond: asyncio.Condition | None = None
        self._available_permits: int = num_envs
        self._warming_count: int = 0
        self._generation: int = 0
        self._start_lock: asyncio.Lock | None = None
        self._batch_lock: asyncio.Lock | None = None
        self._started = False
        self._closing = False
        self._paused = False
        self._warm_hits = 0
        self._cold_misses = 0
        self._fault_count = 0
        self._acquire_wait_ms_ema = 0.0

    def _resolve_envd_binary(self, explicit: str | Path | None) -> Path | None:
        if explicit is not None:
            p = Path(explicit)
            return p if p.is_file() else None
        candidate = self.dir / "sandboxes" / "bin" / "rlinf-envd"
        return candidate if candidate.is_file() else None

    @property
    def warm_count(self) -> int:
        """Number of currently pre-warmed standby instances in local mode."""
        return len(self._warm_standby) + sum(len(q) for q in self._task_warm.values())

    @property
    def active_count(self) -> int:
        """Number of currently leased active sessions."""
        return len(self._active_sessions)

    def pool_stats(self) -> dict[str, Any]:
        """Return runtime pool utilization, warm hit rate, and fault counters."""
        total = self._warm_hits + self._cold_misses
        return {
            "name": self.name,
            "num_envs": self.num_envs,
            "warm_size": self.warm_size,
            "warm_count": self.warm_count,
            "task_warm_keys": len(self._task_warm),
            "active_count": self.active_count,
            "warm_hits": self._warm_hits,
            "cold_misses": self._cold_misses,
            "warm_hit_rate": (self._warm_hits / total) if total > 0 else 0.0,
            "fault_count": self._fault_count,
            "acquire_wait_ms_ema": self._acquire_wait_ms_ema,
            "paused": self._paused,
        }

    async def _heartbeat_loop(self) -> None:
        while self._http_client is not None:
            await asyncio.sleep(self._heartbeat_interval_s)
            if self._http_client is None:
                break
            try:
                await self._http_client.post_json(
                    "/heartbeat", {"client_id": self._client_id}
                )
            except Exception as exc:
                logger.warning(
                    "EnvPool %r heartbeat to %s failed: %s",
                    self.name,
                    self.endpoint,
                    exc,
                )

    @staticmethod
    def _normalize_env_cfg(env_cfg: Any | None) -> dict[str, Any]:
        if env_cfg is None:
            return {}
        if isinstance(env_cfg, dict):
            return dict(env_cfg)
        try:
            from omegaconf import OmegaConf

            if OmegaConf.is_config(env_cfg):
                container = OmegaConf.to_container(env_cfg, resolve=False)
                return dict(container) if isinstance(container, dict) else {}
        except ImportError:
            pass
        return dict(env_cfg)

    def _build_builtin_vector_env(self) -> Any | None:
        """Construct a built-in RLinf embodied simulator via ``get_env_cls()``."""
        if self._raw_env_cfg is None and not self.env_cfg:
            return None
        from omegaconf import OmegaConf

        from .. import SupportedEnvType, get_env_cls

        try:
            SupportedEnvType(self.name)
        except ValueError:
            return None

        if OmegaConf.is_config(self._raw_env_cfg):
            cfg_obj = self._raw_env_cfg
        else:
            cfg_dict = dict(self.env_cfg)
            cfg_dict.setdefault("env_type", self.name)
            cfg_obj = OmegaConf.create(cfg_dict)
        seed_offset = (
            self._seed_offset
            if self._seed_offset is not None
            else int(self.env_cfg.get("seed_offset", 0))
        )
        total_num_processes = (
            self._total_num_processes
            if self._total_num_processes is not None
            else int(self.env_cfg.get("total_num_processes", 1))
        )
        env_cls = get_env_cls(self.name, cfg_obj)
        return env_cls(
            cfg=cfg_obj,
            num_envs=self.num_envs,
            seed_offset=seed_offset,
            total_num_processes=total_num_processes,
            worker_info=self._worker_info,
        )

    def _resolve_local_vector_sandbox(self, manifest: EnvManifest) -> Sandbox | None:
        """Validate an explicit sandbox override for local vectorized execution."""
        if self.sandbox_override is None:
            return None
        resolved_sb = SandboxRegistry.resolve(manifest, override=self.sandbox_override)
        if not type(resolved_sb).probe().supports_vectorized:
            raise ValueError(
                f"Sandbox {resolved_sb.sandbox_name!r} does not support local "
                f"vectorized environment {manifest.name!r}."
            )
        return resolved_sb

    def _resolve_isolated_vector_python(
        self, manifest: EnvManifest, sandbox: Sandbox | None = None
    ) -> Path | None:
        """Return the configured or installed venv interpreter if distinct from this process."""
        from ..sandbox.venv import VenvSandbox

        if isinstance(sandbox, VenvSandbox) and sandbox.python is not None:
            resolved_py = VenvSandbox._resolve_python_executable(sandbox.python)
            if os.path.abspath(resolved_py) == os.path.abspath(sys.executable):
                return None
            return Path(resolved_py)
        candidate = self.dir / "envs" / manifest.name / "bin" / "python"
        if not candidate.is_file():
            return None
        if os.path.abspath(str(candidate)) == os.path.abspath(sys.executable):
            return None
        return candidate

    def _build_vector_env_from_manifest(self, manifest: EnvManifest) -> Any | None:
        """Instantiate a local vector env, honoring sandbox overrides and isolated venvs."""
        resolved_sb = self._resolve_local_vector_sandbox(manifest)
        merged_env_vars = dict(manifest.env_vars)
        if resolved_sb is not None and resolved_sb.env_vars:
            merged_env_vars.update(resolved_sb.env_vars)
        if manifest.loader is not None:
            isolated_py = (
                self._resolve_isolated_vector_python(manifest, resolved_sb)
                if isinstance(manifest.loader, str)
                else None
            )
            if isolated_py is not None:
                return _SubprocessVectorEnv(
                    python_executable=isolated_py,
                    loader_spec=manifest.loader,
                    num_envs=self.num_envs,
                    env_cfg=self.env_cfg,
                    env_vars=merged_env_vars,
                )
            loader = manifest.resolve_loader()
            return loader(num_envs=self.num_envs, **self.env_cfg)
        envhub_dir = manifest.env_vars.get("RLINF_ENVHUB_DIR")
        if envhub_dir and Path(envhub_dir).is_dir():
            from .envhub import EnvHubAdapter

            loader = EnvHubAdapter(envhub_dir).make_loader()
            return loader(num_envs=self.num_envs, **self.env_cfg)
        return self._build_builtin_vector_env()

    def _try_start_local_vector_sync(self) -> bool:
        """Initialize a local vector environment directly on the calling thread.

        Preserves thread-local GPU/EGL/MuJoCo/ROS contexts and avoids per-step
        event-loop hops when :class:`SyncEnvPool` drives an in-process simulator.
        """
        if self.endpoint is not None or self._cluster is not None:
            return False
        if self._started:
            return self._vec_env is not None

        manifest = EnvRegistry.get(self.name, env_dir=self.dir)
        if manifest.mode != "vector":
            return False

        vec_env = self._build_vector_env_from_manifest(manifest)
        if vec_env is None:
            return False

        self._manifest = manifest
        self._vec_env = vec_env
        self._available_permits = self.num_envs
        self._started = True
        return True

    def _ensure_permit_cond(self) -> asyncio.Condition:
        if self._permit_cond is None:
            self._permit_cond = asyncio.Condition()
        return self._permit_cond

    async def _reserve_permits(self, n: int, *, wait: bool = True) -> int:
        cond = self._ensure_permit_cond()
        async with cond:
            gen = self._generation
            if self._closing:
                raise RuntimeError(f"EnvPool {self.name!r} is closing.")
            if not wait:
                if self._available_permits < n:
                    raise RuntimeError(
                        f"Cannot reserve {n} slots in EnvPool {self.name!r}: only "
                        f"{self._available_permits} of {self.num_envs} slots are free."
                    )
                self._available_permits -= n
                return gen
            await cond.wait_for(
                lambda: (
                    self._closing
                    or self._generation != gen
                    or self._available_permits >= n
                )
            )
            if self._closing or self._generation != gen:
                raise RuntimeError(f"EnvPool {self.name!r} was closed while waiting.")
            self._available_permits -= n
            return gen

    async def _release_permits(
        self, n: int = 1, *, generation: int | None = None
    ) -> None:
        cond = self._permit_cond
        if cond is None:
            return
        async with cond:
            if generation is not None and generation != self._generation:
                return
            self._available_permits = min(self.num_envs, self._available_permits + n)
            cond.notify_all()

    async def start(self) -> None:
        """Initialize the pool backend and pre-warm configured standby slots."""
        if self._started:
            return
        if self._start_lock is None:
            self._start_lock = asyncio.Lock()
        async with self._start_lock:
            if self._started:
                return
            self._permit_cond = asyncio.Condition()
            self._available_permits = self.num_envs

            if self.endpoint is not None:
                client = HTTPClient(
                    self.endpoint,
                    codec=self._codec,
                    transport=self._transport,
                    local_device=self._local_device,
                )
                try:
                    health = await client.get_json("/health")
                    if isinstance(health, dict):
                        srv_env = health.get("env")
                        if srv_env is not None and str(srv_env) != self.name:
                            raise ValueError(
                                f"Env endpoint {self.endpoint!r} serves environment "
                                f"{srv_env!r}, expected {self.name!r}."
                            )
                        srv_num_envs = health.get("num_envs")
                        srv_mode = health.get("mode")
                        if srv_num_envs is not None:
                            srv_n = int(srv_num_envs)
                            if srv_mode == "vector" and srv_n != self.num_envs:
                                raise ValueError(
                                    f"Env endpoint {self.endpoint!r} serves {srv_n} "
                                    f"vectorized environments for {self.name!r}, "
                                    f"expected {self.num_envs}."
                                )
                            if srv_mode != "vector" and srv_n < self.num_envs:
                                raise ValueError(
                                    f"Env endpoint {self.endpoint!r} has capacity "
                                    f"{srv_n} for {self.name!r}, smaller than "
                                    f"requested num_envs={self.num_envs}."
                                )
                        if self._seed_offset is not None:
                            srv_seed_offset = health.get("seed_offset")
                            if srv_seed_offset is None or int(srv_seed_offset) != int(
                                self._seed_offset
                            ):
                                raise ValueError(
                                    f"Env endpoint {self.endpoint!r} reports "
                                    f"seed_offset={srv_seed_offset!r} for {self.name!r}, "
                                    f"expected {self._seed_offset}."
                                )
                        if self._total_num_processes is not None:
                            srv_total_procs = health.get("total_num_processes")
                            if srv_total_procs is None or int(srv_total_procs) != int(
                                self._total_num_processes
                            ):
                                raise ValueError(
                                    f"Env endpoint {self.endpoint!r} reports "
                                    f"total_num_processes={srv_total_procs!r} for {self.name!r}, "
                                    f"expected {self._total_num_processes}."
                                )
                except BaseException:
                    await client.close()
                    raise
                self._http_client = client
                if self._heartbeat_interval_s > 0:
                    self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
                self._started = True
                return

            if self._cluster is not None:
                from .ray_pool import DistributedEnvPoolBackend

                self._manifest = EnvRegistry.get(self.name, env_dir=self.dir)
                backend = DistributedEnvPoolBackend(
                    env_name=self.name,
                    num_envs=self.num_envs,
                    cluster=self._cluster,
                    placement=self._placement,
                    sandbox=self.sandbox_override,
                    env_dir=self.dir,
                    scratch_dir=self.scratch_dir,
                    env_cfg=self.env_cfg,
                    warm_size=self.warm_size,
                    envd_binary=self._envd_binary,
                    is_vector=(self._manifest.mode == "vector"),
                )
                await backend.start()
                self._ray_backend = backend
                self._started = True
                return

            manifest = EnvRegistry.get(self.name, env_dir=self.dir)
            self._manifest = manifest
            if manifest.mode == "vector":
                vec_env = self._build_vector_env_from_manifest(manifest)
                if vec_env is not None:
                    self._vec_env = vec_env
                    self._started = True
                    return

            manifest_for_resolve = manifest
            if self.sandbox_override is None:
                installed_sb = EnvRegistry.get_installed_sandbox(
                    self.name, env_dir=self.dir
                )
                if installed_sb is not None:
                    manifest_for_resolve = replace(manifest, sandbox=installed_sb)
            self._sandbox_template = SandboxRegistry.resolve(
                manifest_for_resolve, override=self.sandbox_override
            )
            if self.warm_size > 0:
                try:
                    await self._warm_local(self.warm_size)
                except BaseException:
                    await self.close()
                    raise
            self._started = True

    async def _pause_instance_if_pool_paused(self, inst: Sandbox) -> None:
        if not self._paused:
            return
        try:
            await inst.pause()
            self._paused_instances.add(id(inst))
        except NotImplementedError:
            pass

    async def _close_sandbox_instance(self, inst: Sandbox) -> None:
        self._paused_instances.discard(id(inst))
        await inst.close()

    def _pop_any_standby(self) -> Sandbox | None:
        if self._warm_standby:
            return self._warm_standby.popleft()
        for key in list(self._task_warm):
            q = self._task_warm[key]
            if q:
                inst = q.popleft()
                if not q:
                    self._task_warm.pop(key, None)
                return inst
            self._task_warm.pop(key, None)
        return None

    async def _warm_local(self, count: int | None = None) -> int:
        template = self._sandbox_template
        manifest = self._manifest
        if template is None or manifest is None or self._closing:
            return 0
        cond = self._ensure_permit_cond()
        target = self.num_envs if count is None else min(count, self.num_envs)
        async with cond:
            if self._closing:
                return 0
            gen = self._generation
            max_standby = max(0, self._available_permits)
            desired_standby = min(target, max_standby)
            needed = max(0, desired_standby - self.warm_count - self._warming_count)
            if needed == 0:
                return self.warm_count
            self._warming_count += needed

        async def _create_one() -> Sandbox:
            lease = self._make_lease(lease_id=f"warm-{uuid.uuid4().hex[:10]}")
            inst = template.clone()
            return await inst.start(manifest, lease)

        try:
            results = await asyncio.gather(
                *(_create_one() for _ in range(needed)), return_exceptions=True
            )
            created: list[Sandbox] = []
            first_err: BaseException | None = None
            for item in results:
                if isinstance(item, BaseException):
                    if first_err is None:
                        first_err = item
                else:
                    created.append(item)
            if first_err is not None:
                for inst in created:
                    try:
                        await self._close_sandbox_instance(inst)
                    except Exception as exc:
                        logger.warning("Cleanup after warm() failure failed: %s", exc)
                raise first_err
            if self._paused:
                for inst in created:
                    await self._pause_instance_if_pool_paused(inst)
            async with cond:
                if self._closing or self._generation != gen:
                    to_destroy = created
                else:
                    headroom = max(
                        0, min(target, self._available_permits) - self.warm_count
                    )
                    keep = created[:headroom]
                    to_destroy = created[headroom:]
                    self._warm_standby.extend(keep)
            for inst in to_destroy:
                with contextlib.suppress(Exception):
                    await self._close_sandbox_instance(inst)
            return self.warm_count
        finally:
            async with cond:
                if self._generation == gen:
                    self._warming_count = max(0, self._warming_count - needed)
                cond.notify_all()

    async def scale_warm(self, target_warm: int) -> int:
        """Dynamically adjust the warm standby watermark up or down."""
        await self.start()
        if self._http_client is not None or self._ray_backend is not None:
            raise NotImplementedError(
                "scale_warm() is currently supported on local EnvPool instances only."
            )
        clamped = max(0, min(int(target_warm), self.num_envs))
        self.warm_size = clamped
        if self._sandbox_template is None:
            return self.warm_count
        if self.warm_count < clamped:
            return await self._warm_local(clamped)
        cond = self._ensure_permit_cond()
        evicted: list[Sandbox] = []
        async with cond:
            while self.warm_count > clamped:
                inst = self._pop_any_standby()
                if inst is None:
                    break
                evicted.append(inst)
        for inst in evicted:
            with contextlib.suppress(Exception):
                await self._close_sandbox_instance(inst)
        return self.warm_count

    async def warm(self, count: int | None = None) -> int:
        """Pre-warm ``count`` standby instances into the local or cluster pool."""
        await self.start()
        if self._ray_backend is not None:
            return await self._ray_backend.warm(
                self.num_envs if count is None else count
            )
        return await self._warm_local(count)

    async def prefetch(self, tasks: Sequence[dict[str, Any]]) -> None:
        """Hint upcoming DataLoader tasks so the pool pre-warms affinity-keyed slots."""
        await self.start()
        if self._http_client is not None:
            await self._http_client.post_json(
                "/prefetch",
                {"client_id": self._client_id, "tasks": list(tasks)},
            )
            return
        if self._ray_backend is not None:
            await self._ray_backend.prefetch(tasks)
            return
        template = self._sandbox_template
        manifest = self._manifest
        if template is None or manifest is None or self._closing:
            return

        cond = self._ensure_permit_cond()
        async with cond:
            if self._closing:
                return
            gen = self._generation
            budget = max(
                0, self._available_permits - self.warm_count - self._warming_count
            )
            to_spawn: list[tuple[str | None, dict[str, Any]]] = []
            for task in tasks:
                key = self._task_affinity_key(task)
                if len(to_spawn) < budget:
                    to_spawn.append((key, dict(task)))
                else:
                    self._queued_prefetch.append(dict(task))
            if not to_spawn:
                return
            self._warming_count += len(to_spawn)

        async def _spawn_for_task(
            key: str | None, task: dict[str, Any]
        ) -> tuple[str | None, Sandbox]:
            lease = self._make_lease(lease_id=f"pf-{uuid.uuid4().hex[:10]}", task=task)
            inst = template.clone()
            return key, await inst.start(manifest, lease)

        try:
            results = await asyncio.gather(
                *(_spawn_for_task(k, t) for k, t in to_spawn), return_exceptions=True
            )
            spawned_pairs: list[tuple[str | None, Sandbox]] = []
            for item in results:
                if isinstance(item, BaseException):
                    logger.warning("Prefetch spawn failed: %s", item)
                    continue
                spawned_pairs.append(item)
            if self._paused:
                for _, inst in spawned_pairs:
                    await self._pause_instance_if_pool_paused(inst)
            to_destroy: list[Sandbox] = []
            async with cond:
                for key, inst in spawned_pairs:
                    if (
                        self._closing
                        or self._generation != gen
                        or self.warm_count >= self._available_permits
                    ):
                        to_destroy.append(inst)
                        continue
                    if key is not None:
                        self._task_warm.setdefault(key, deque()).append(inst)
                    else:
                        self._warm_standby.append(inst)
            for inst in to_destroy:
                with contextlib.suppress(Exception):
                    await self._close_sandbox_instance(inst)
        finally:
            async with cond:
                if self._generation == gen:
                    self._warming_count = max(0, self._warming_count - len(to_spawn))
                cond.notify_all()

    def _make_lease(
        self,
        *,
        lease_id: str,
        task: dict[str, Any] | None = None,
        base_workdir: Path | None = None,
    ) -> LeaseSpec:
        assert self._manifest is not None
        return LeaseSpec(
            lease_id=lease_id,
            task=dict(task) if task else {},
            resources=self._manifest.resources,
            base_workdir=base_workdir,
            scratch_root=self.scratch_dir,
            env_dir=self.dir,
            envd_binary=self._envd_binary,
        )

    def _register_group_session(self, sess: EnvSession) -> None:
        if sess.group_id is not None:
            self._group_sessions.setdefault(sess.group_id, set()).add(sess.session_id)

    def _unregister_group_session(self, sess: EnvSession) -> None:
        if sess.group_id is not None:
            members = self._group_sessions.get(sess.group_id)
            if members is not None:
                members.discard(sess.session_id)
                if not members:
                    self._group_sessions.pop(sess.group_id, None)

    async def cancel_group(self, group_id: str) -> int:
        """Cancel and reclaim all active sessions belonging to ``group_id``."""
        if self._http_client is not None:
            resp = await self._http_client.post_json(
                "/cancel_group",
                {"client_id": self._client_id, "group_id": group_id},
            )
            member_ids = list(self._group_sessions.pop(group_id, ()))
            for sid in member_ids:
                sess = self._active_sessions.pop(sid, None)
                if sess is not None:
                    sess._closed = True
                extra_client = self._remote_extra_clients.pop(sid, None)
                if extra_client is not None:
                    with contextlib.suppress(Exception):
                        await extra_client.close()
            return int(resp.get("cancelled", 0))
        member_ids = list(self._group_sessions.pop(group_id, ()))
        cancelled = 0
        for sid in member_ids:
            sess = self._active_sessions.get(sid)
            if sess is not None:
                with contextlib.suppress(Exception):
                    await sess.close()
                cancelled += 1
        return cancelled

    def _track_session(self, sess: EnvSession) -> EnvSession:
        """Register ``sess`` in ``_active_sessions`` and untrack on close/fork."""
        self._active_sessions[sess.session_id] = sess
        self._register_group_session(sess)
        orig_close = sess._on_close
        orig_fork = sess._on_fork

        async def _tracked_close(s: EnvSession) -> None:
            self._active_sessions.pop(s.session_id, None)
            self._unregister_group_session(s)
            if orig_close is not None:
                await orig_close(s)

        sess._on_close = _tracked_close
        if orig_fork is not None:

            async def _tracked_fork(s: EnvSession, n: int) -> list[EnvSession]:
                children = await orig_fork(s, n)
                for c in children:
                    if c.group_id is None:
                        c.group_id = s.group_id
                return [self._track_session(c) for c in children]

            sess._on_fork = _tracked_fork
        return sess

    def _schedule_bg(self, coro: Awaitable[Any]) -> None:
        if self._closing:
            return
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)

        def _done_cb(t: asyncio.Task[Any]) -> None:
            self._bg_tasks.discard(t)
            if not t.cancelled():
                exc = t.exception()
                if exc is not None:
                    logger.warning(
                        "EnvPool %r background task failed: %s", self.name, exc
                    )

        task.add_done_callback(_done_cb)

    async def acquire(
        self,
        task: dict[str, Any] | None = None,
        *,
        base_workdir: str | Path | None = None,
        group_id: str | None = None,
    ) -> EnvSession:
        """Acquire a single isolated :class:`EnvSession` lease from the pool."""
        await self.start()
        if self._http_client is not None:
            if base_workdir is not None:
                raise ValueError(
                    "base_workdir is only supported for local sandbox EnvPools, "
                    "not remote HTTP endpoints."
                )
            return await self._acquire_remote(task, group_id=group_id)

        if self._ray_backend is not None:
            if base_workdir is not None:
                raise ValueError(
                    "base_workdir is only supported for local sandbox EnvPools, "
                    "not distributed Ray cluster pools."
                )
            if self._closing:
                raise RuntimeError(f"EnvPool {self.name!r} is closing.")
            sess = await self._ray_backend.acquire(task=task)
            sess.group_id = group_id
            if self._closing:
                with contextlib.suppress(Exception):
                    await sess.close()
                raise RuntimeError(f"EnvPool {self.name!r} was closed during acquire.")
            return self._track_session(sess)

        if self._vec_env is not None:
            if base_workdir is not None:
                raise ValueError(
                    "base_workdir is not supported for vector-mode EnvPools."
                )
            return self._acquire_vector_lane(task, group_id=group_id)

        template = self._sandbox_template
        manifest = self._manifest
        assert template is not None
        assert manifest is not None
        t0 = time.monotonic()
        gen = await self._reserve_permits(1, wait=True)
        wait_ms = (time.monotonic() - t0) * 1000.0
        self._acquire_wait_ms_ema = 0.2 * wait_ms + 0.8 * self._acquire_wait_ms_ema

        inst: Sandbox | None = None
        try:
            cond = self._ensure_permit_cond()
            evicted: list[Sandbox] = []
            async with cond:
                if self._closing or self._generation != gen:
                    raise RuntimeError(
                        f"EnvPool {self.name!r} was closed during acquire."
                    )
                if base_workdir is None:
                    affinity_key = self._task_affinity_key(task)
                    if affinity_key is not None and affinity_key in self._task_warm:
                        q = self._task_warm[affinity_key]
                        if q:
                            inst = q.popleft()
                            if not q:
                                self._task_warm.pop(affinity_key, None)
                    if inst is None and self._warm_standby:
                        inst = self._warm_standby.popleft()
                if inst is None:
                    while self.warm_count > self._available_permits:
                        victim = self._pop_any_standby()
                        if victim is None:
                            break
                        evicted.append(victim)
            for victim in evicted:
                with contextlib.suppress(Exception):
                    await self._close_sandbox_instance(victim)
            if inst is not None:
                self._warm_hits += 1
                if not self._paused and id(inst) in self._paused_instances:
                    self._paused_instances.discard(id(inst))
                    with contextlib.suppress(NotImplementedError):
                        await inst.resume()
            else:
                self._cold_misses += 1
                lease = self._make_lease(
                    lease_id=f"s-{uuid.uuid4().hex[:10]}",
                    task=task,
                    base_workdir=Path(base_workdir) if base_workdir else None,
                )
                inst = template.clone()
                await inst.start(manifest, lease)
            async with cond:
                if self._closing or self._generation != gen:
                    raise RuntimeError(
                        f"EnvPool {self.name!r} was closed during acquire."
                    )
                session = self._wrap_local_instance(
                    inst,
                    task=task,
                    generation=gen,
                    template=template,
                    group_id=group_id,
                )
                self._active_sessions[session.session_id] = session
                self._register_group_session(session)
                return session
        except BaseException:
            try:
                if inst is not None:
                    with contextlib.suppress(Exception):
                        await asyncio.shield(self._close_sandbox_instance(inst))
            finally:
                await asyncio.shield(self._release_permits(1, generation=gen))
            raise

    @staticmethod
    def _bind_adapter_method(adapter: Any, method_name: str) -> Any | None:
        try:
            fn = getattr(adapter, method_name)
        except AttributeError:
            return None
        return fn if callable(fn) else None

    def _wrap_local_instance(
        self,
        inst: Sandbox,
        *,
        task: dict[str, Any] | None = None,
        generation: int | None = None,
        template: Sandbox | None = None,
        group_id: str | None = None,
    ) -> EnvSession:
        active_template = template if template is not None else self._sandbox_template
        assert active_template is not None
        session_gen = self._generation if generation is None else generation

        async def _release(sess: EnvSession) -> None:
            self._active_sessions.pop(sess.session_id, None)
            self._unregister_group_session(sess)
            cond = self._ensure_permit_cond()
            need_replace = False
            try:
                if sess.faulted:
                    self._fault_count += 1
                    need_replace = self.warm_size > 0
                    await self._close_sandbox_instance(inst)
                    return
                if self._closing:
                    await self._close_sandbox_instance(inst)
                    return
                try:
                    healthy = await inst.health()
                except Exception:
                    healthy = False
                if not healthy:
                    self._fault_count += 1
                    need_replace = self.warm_size > 0
                    await self._close_sandbox_instance(inst)
                    return

                should_try_recycle = False
                async with cond:
                    should_try_recycle = (
                        not self._closing
                        and self._generation == session_gen
                        and self.warm_count < self.warm_size
                    )
                if should_try_recycle:
                    try:
                        await inst.reset()
                        if self._paused:
                            await self._pause_instance_if_pool_paused(inst)
                        async with cond:
                            if (
                                not self._closing
                                and self._generation == session_gen
                                and self.warm_count < self.warm_size
                            ):
                                self._warm_standby.append(inst)
                                return
                    except Exception as exc:
                        logger.warning(
                            "Resetting instance %r before recycle failed; destroying: %s",
                            inst.instance_id,
                            exc,
                        )
                await self._close_sandbox_instance(inst)
            finally:
                await self._release_permits(1, generation=session_gen)
                if (
                    need_replace
                    and self._started
                    and not self._closing
                    and self._generation == session_gen
                ):
                    self._schedule_bg(self._warm_local(self.warm_size))

        async def _fork(sess: EnvSession, n: int) -> list[EnvSession]:
            assert self._manifest is not None
            fork_gen = await self._reserve_permits(n, wait=False)
            cond = self._ensure_permit_cond()
            children: list[EnvSession] = []
            unassigned = n
            try:
                for _ in range(n):
                    lease = self._make_lease(
                        lease_id=f"s-{uuid.uuid4().hex[:10]}",
                        task=sess.task,
                        base_workdir=inst.workdir,
                    )
                    child_inst = active_template.clone()
                    await child_inst.start(self._manifest, lease)
                    attached = False
                    try:
                        async with cond:
                            if self._closing or self._generation != fork_gen:
                                closed_mid_fork = True
                            else:
                                closed_mid_fork = False
                                child = self._wrap_local_instance(
                                    child_inst,
                                    task=sess.task,
                                    generation=fork_gen,
                                    template=active_template,
                                    group_id=sess.group_id,
                                )
                                self._active_sessions[child.session_id] = child
                                self._register_group_session(child)
                                children.append(child)
                                unassigned -= 1
                                attached = True
                    finally:
                        if not attached:
                            with contextlib.suppress(Exception):
                                await asyncio.shield(
                                    self._close_sandbox_instance(child_inst)
                                )
                    if closed_mid_fork:
                        raise RuntimeError(
                            f"EnvPool {self.name!r} was closed during fork."
                        )
            except BaseException:
                try:
                    for child in children:
                        with contextlib.suppress(Exception):
                            await asyncio.shield(child.close())
                finally:
                    if unassigned > 0:
                        await asyncio.shield(
                            self._release_permits(unassigned, generation=fork_gen)
                        )
                raise
            return children

        session_adapter: Any | None = None
        if self._manifest is not None and self._manifest.loader is not None:
            loader = self._manifest.resolve_loader()
            if callable(loader):
                session_adapter = loader(instance=inst, task=dict(task) if task else {})

        reset_handler = None
        step_handler = None
        eval_handler = None
        if session_adapter is not None:
            adapter_reset_fn = self._bind_adapter_method(session_adapter, "reset")
            if adapter_reset_fn is not None:

                async def _adapter_reset(
                    s: EnvSession, t: dict[str, Any] | None, seed: int | None
                ) -> StepResult:
                    del s
                    res = adapter_reset_fn(task=t, seed=seed)
                    return await res if asyncio.iscoroutine(res) else res

                reset_handler = _adapter_reset
            adapter_step_fn = self._bind_adapter_method(session_adapter, "step")
            if adapter_step_fn is not None:

                async def _adapter_step(s: EnvSession, action: Any) -> StepResult:
                    del s
                    res = adapter_step_fn(action)
                    return await res if asyncio.iscoroutine(res) else res

                step_handler = _adapter_step
            adapter_eval_fn = self._bind_adapter_method(session_adapter, "evaluate")
            if adapter_eval_fn is not None:

                async def _adapter_eval(s: EnvSession) -> EvalResult:
                    del s
                    res = adapter_eval_fn()
                    return await res if asyncio.iscoroutine(res) else res

                eval_handler = _adapter_eval

        assert inst.instance_id is not None
        sess = EnvSession(
            session_id=inst.instance_id,
            env_name=self.name,
            sandbox_name=inst.sandbox_name,
            instance=inst,
            on_close=_release,
            on_fork=_fork,
            reset_handler=reset_handler,
            step_handler=step_handler,
            eval_handler=eval_handler,
            group_id=group_id,
        )
        if task:
            sess.task = dict(task)
        return sess

    @staticmethod
    def _to_scalar_bool(val: Any) -> bool:
        if isinstance(val, bool):
            return val
        if isinstance(val, torch.Tensor):
            if val.numel() != 1:
                raise ValueError(
                    f"Expected scalar boolean for single-lane step, got tensor with {val.numel()} elements."
                )
            return bool(val.item())
        if isinstance(val, np.ndarray):
            if val.size != 1:
                raise ValueError(
                    f"Expected scalar boolean for single-lane step, got array with {val.size} elements."
                )
            return bool(val.item())
        return bool(val)

    def _acquire_vector_lane(
        self, task: dict[str, Any] | None, *, group_id: str | None = None
    ) -> EnvSession:
        use_batcher = self._coalesce_window_ms is not None
        if not use_batcher and self.num_envs > 1:
            raise NotImplementedError(
                f"EnvPool {self.name!r} runs a lockstep vector simulator with "
                f"num_envs={self.num_envs}; use batch pool.reset()/pool.step() "
                "or set coalesce_window_ms for micro-batched per-lane acquire()."
            )
        if not self._free_vector_lanes:
            raise RuntimeError(
                f"All {self.num_envs} vector lanes in EnvPool {self.name!r} are active."
            )
        if use_batcher and self._vec_batcher is None:
            assert self._coalesce_window_ms is not None
            self._vec_batcher = _VectorMicroBatcher(
                self._vec_env,
                num_envs=self.num_envs,
                window_ms=self._coalesce_window_ms,
                active_lane_count_fn=lambda: len(self._active_sessions),
            )
        lane_id = self._free_vector_lanes.popleft()
        sid = f"lane-{lane_id}"

        async def _reset(
            sess: EnvSession, t: dict[str, Any] | None, seed: int | None
        ) -> StepResult:
            del sess, t
            obs = (
                self._vec_env.reset()
                if seed is None
                else self._vec_env.reset(seed=seed)
            )
            if use_batcher:
                return StepResult(
                    observation=_VectorMicroBatcher.extract_lane_slice(obs, lane_id)
                )
            return StepResult(observation=obs)

        async def _step(sess: EnvSession, action: Any) -> StepResult:
            del sess
            if use_batcher:
                assert self._vec_batcher is not None
                return await self._vec_batcher.submit(lane_id, action)
            res = self._vec_env.step(action)
            if isinstance(res, StepResult):
                return res
            if isinstance(res, tuple) and len(res) == 5:
                obs, reward, terminated, truncated, info = res
                return StepResult(
                    observation=obs,
                    reward=reward,
                    done=self._to_scalar_bool(terminated),
                    truncated=self._to_scalar_bool(truncated),
                    info=info if isinstance(info, dict) else {},
                )
            if isinstance(res, tuple) and len(res) == 4:
                obs, reward, done, info = res
                return StepResult(
                    observation=obs,
                    reward=reward,
                    done=self._to_scalar_bool(done),
                    info=info if isinstance(info, dict) else {},
                )
            return StepResult(observation=res)

        async def _close(sess: EnvSession) -> None:
            self._active_sessions.pop(sess.session_id, None)
            self._unregister_group_session(sess)
            self._free_vector_lanes.append(lane_id)

        sess = EnvSession(
            session_id=sid,
            env_name=self.name,
            sandbox_name="venv",
            reset_handler=_reset,
            step_handler=_step,
            on_close=_close,
            group_id=group_id,
        )
        if task:
            sess.task = dict(task)
        self._active_sessions[sid] = sess
        self._register_group_session(sess)
        return sess

    async def _acquire_remote(
        self, task: dict[str, Any] | None, *, group_id: str | None = None
    ) -> EnvSession:
        assert self._http_client is not None
        resp = await self._http_client.post_json(
            "/acquire",
            {
                "client_id": self._client_id,
                "name": self.name,
                "task": task or {},
                "group_id": group_id,
            },
        )
        return self._build_remote_session_from_lease(resp, task=task, group_id=group_id)

    def _build_remote_session_from_lease(
        self,
        lease_info: dict[str, Any],
        *,
        task: dict[str, Any] | None = None,
        group_id: str | None = None,
    ) -> EnvSession:
        assert self._http_client is not None
        assert self.endpoint is not None
        lease_id = str(lease_info["lease_id"])
        raw_worker_url = lease_info.get("worker_url")
        worker_url = self.endpoint
        if raw_worker_url:
            candidate = str(raw_worker_url).rstrip("/")
            if urlparse(candidate).hostname not in ("0.0.0.0", "::", "", None):
                worker_url = candidate
        sandbox_name = str(lease_info.get("sandbox", "remote"))
        client = (
            self._http_client
            if worker_url == self.endpoint
            else HTTPClient(
                worker_url,
                transport=self._transport,
                codec=self._codec,
                local_device=self._local_device,
            )
        )
        owns_client = client is not self._http_client
        if owns_client:
            self._remote_extra_clients[lease_id] = client

        async def _reset(
            sess: EnvSession, t: dict[str, Any] | None, seed: int | None
        ) -> StepResult:
            del sess
            data = await client.post_frame(
                "/reset",
                {
                    "client_id": self._client_id,
                    "lease_id": lease_id,
                    "task": t,
                    "seed": seed,
                },
            )
            return self._dict_to_step_result(data)

        async def _step(sess: EnvSession, action: Any) -> StepResult:
            del sess
            data = await client.post_frame(
                "/step",
                {
                    "client_id": self._client_id,
                    "lease_id": lease_id,
                    "action": action,
                },
            )
            return self._dict_to_step_result(data)

        async def _exec(
            sess: EnvSession,
            command: str | Sequence[str],
            timeout_s: float,
            cwd: str | None,
            env: dict[str, str] | None,
        ) -> ExecResult:
            del sess
            data = await client.post_json(
                "/exec",
                {
                    "client_id": self._client_id,
                    "lease_id": lease_id,
                    "command": command if isinstance(command, str) else list(command),
                    "timeout_s": timeout_s,
                    "cwd": cwd,
                    "env": env,
                },
                timeout_s=timeout_s + 10.0,
            )
            return ExecResult(
                exit_code=int(data["exit_code"]),
                stdout=str(data["stdout"]),
                stderr=str(data["stderr"]),
                timed_out=bool(data["timed_out"]),
                duration_s=float(data.get("duration_s", 0.0)),
            )

        async def _put_file(sess: EnvSession, rel_path: str, content: bytes) -> None:
            del sess
            await client.post_frame(
                "/put_file",
                {
                    "client_id": self._client_id,
                    "lease_id": lease_id,
                    "rel_path": rel_path,
                    "content": content,
                },
            )

        async def _get_file(sess: EnvSession, rel_path: str) -> bytes:
            del sess
            data = await client.post_frame(
                "/get_file",
                {
                    "client_id": self._client_id,
                    "lease_id": lease_id,
                    "rel_path": rel_path,
                },
            )
            return bytes(data["content"])

        async def _evaluate(sess: EnvSession) -> EvalResult:
            del sess
            data = await client.post_json(
                "/evaluate",
                {"client_id": self._client_id, "lease_id": lease_id},
            )
            return EvalResult(
                score=float(data["score"]),
                passed=bool(data["passed"]),
                details=dict(data.get("details") or {}),
            )

        async def _fork(sess: EnvSession, n: int) -> list[EnvSession]:
            fork_resp = await client.post_json(
                "/fork",
                {"client_id": self._client_id, "lease_id": lease_id, "n": n},
            )
            return [
                self._build_remote_session_from_lease(
                    item, task=sess.task, group_id=sess.group_id
                )
                for item in fork_resp["leases"]
            ]

        async def _close(sess: EnvSession) -> None:
            self._active_sessions.pop(sess.session_id, None)
            self._unregister_group_session(sess)
            self._remote_extra_clients.pop(lease_id, None)
            try:
                if self._http_client is not None:
                    await self._http_client.post_json(
                        "/release",
                        {"client_id": self._client_id, "lease_id": lease_id},
                    )
            finally:
                if owns_client:
                    await client.close()

        sess = EnvSession(
            session_id=lease_id,
            env_name=self.name,
            sandbox_name=sandbox_name,
            reset_handler=_reset,
            step_handler=_step,
            exec_handler=_exec,
            put_file_handler=_put_file,
            get_file_handler=_get_file,
            eval_handler=_evaluate,
            on_fork=_fork,
            on_close=_close,
            remote_endpoint=worker_url,
            group_id=group_id,
        )
        if task:
            sess.task = dict(task)
        self._active_sessions[lease_id] = sess
        self._register_group_session(sess)
        return sess

    def _ensure_batch_lock(self) -> asyncio.Lock:
        if self._batch_lock is None:
            self._batch_lock = asyncio.Lock()
        return self._batch_lock

    async def _call_remote_batch(self, coro: Awaitable[Any]) -> Any:
        was_active = self._remote_batch_active
        self._remote_batch_active = True
        try:
            return await coro
        except (RPCError, TransportError):
            self._remote_batch_active = was_active
            raise

    async def _reset_batch_sessions_locked(
        self,
        *,
        seed: int | None = None,
        tasks: Sequence[dict[str, Any]] | None = None,
        batch_size: int | None = None,
    ) -> list[StepResult]:
        target = self.num_envs if batch_size is None else int(batch_size)
        if target <= 0 or target > self.num_envs:
            raise ValueError(
                f"Expected 1 <= batch_size <= {self.num_envs} for EnvPool "
                f"{self.name!r}, got {target}."
            )
        newly_acquired: list[EnvSession] = []
        try:
            while len(self._batch_sessions) > target:
                extra = self._batch_sessions.pop()
                await extra.close()
            while len(self._batch_sessions) < target:
                idx = len(self._batch_sessions)
                task = tasks[idx] if tasks is not None and idx < len(tasks) else None
                sess = await self.acquire(task=task)
                newly_acquired.append(sess)
                self._batch_sessions.append(sess)
            return list(
                await asyncio.gather(
                    *(
                        sess.reset(
                            task=tasks[i]
                            if tasks is not None and i < len(tasks)
                            else None,
                            seed=None if seed is None else seed + i,
                        )
                        for i, sess in enumerate(self._batch_sessions)
                    )
                )
            )
        except BaseException:
            for sess in newly_acquired:
                if sess in self._batch_sessions:
                    self._batch_sessions.remove(sess)
                with contextlib.suppress(Exception):
                    await sess.close()
            raise

    async def reset(
        self,
        *,
        seed: int | None = None,
        tasks: Sequence[dict[str, Any]] | None = None,
        batch_size: int | None = None,
    ) -> Any:
        """Reset all ``num_envs`` lanes/sessions in batch."""
        await self.start()
        if self._paused:
            await self.resume()
        if self._http_client is not None:
            requested_batch = self.num_envs if batch_size is None else int(batch_size)
            raw = await self._call_remote_batch(
                self._http_client.post_frame(
                    "/reset",
                    {
                        "client_id": self._client_id,
                        "batch": True,
                        "num_envs": requested_batch,
                        "seed": seed,
                        "tasks": list(tasks) if tasks is not None else None,
                    },
                )
            )
            self._remote_batch_size = requested_batch
            return self._wire_to_batch_result(raw)
        if self._ray_backend is not None:
            return await self._ray_backend.reset(
                seed=seed, tasks=tasks, batch_size=batch_size
            )
        if self._vec_env is not None:
            if batch_size is not None and int(batch_size) != self.num_envs:
                raise ValueError(
                    f"Expected batch_size={self.num_envs} for vector EnvPool "
                    f"{self.name!r}, got {batch_size}."
                )
            if seed is None:
                return self._vec_env.reset()
            return self._vec_env.reset(seed=seed)

        async with self._ensure_batch_lock():
            return await self._reset_batch_sessions_locked(
                seed=seed, tasks=tasks, batch_size=batch_size
            )

    async def step(self, actions: Any, *, batch_size: int | None = None) -> Any:
        """Step all ``num_envs`` lanes/sessions in batch.

        Takes the direct zero-copy vector path for embodied sims, sharded
        batching on Ray clusters, and concurrent async dispatch for sandboxes.
        """
        await self.start()
        if self._paused:
            await self.resume()
        if self._http_client is not None:
            effective_batch = (
                int(batch_size)
                if batch_size is not None
                else (
                    self._remote_batch_size
                    if self._remote_batch_size is not None
                    else self.num_envs
                )
            )
            raw = await self._call_remote_batch(
                self._http_client.post_frame(
                    "/step",
                    {
                        "client_id": self._client_id,
                        "batch": True,
                        "num_envs": effective_batch,
                        "actions": actions,
                    },
                )
            )
            self._remote_batch_size = effective_batch
            return self._wire_to_batch_result(raw)
        if self._ray_backend is not None:
            return await self._ray_backend.step(actions, batch_size=batch_size)
        if self._vec_env is not None:
            if batch_size is not None and int(batch_size) != self.num_envs:
                raise ValueError(
                    f"Expected batch_size={self.num_envs} for vector EnvPool "
                    f"{self.name!r}, got {batch_size}."
                )
            return self._vec_env.step(actions)

        async with self._ensure_batch_lock():
            target = self.num_envs if batch_size is None else int(batch_size)
            if not self._batch_sessions:
                if len(actions) != target:
                    raise ValueError(
                        f"Expected {target} actions for batch step, got {len(actions)}."
                    )
                await self._reset_batch_sessions_locked(batch_size=target)
            else:
                if batch_size is not None and len(self._batch_sessions) != target:
                    raise ValueError(
                        f"Expected batch_size={len(self._batch_sessions)} for active batch "
                        f"in EnvPool {self.name!r}, got {target}."
                    )
                if len(actions) != len(self._batch_sessions):
                    raise ValueError(
                        f"Expected {len(self._batch_sessions)} actions for batch step, "
                        f"got {len(actions)}."
                    )
            return await asyncio.gather(
                *(sess.step(act) for sess, act in zip(self._batch_sessions, actions))
            )

    @classmethod
    def _snapshot_step_value(cls, value: Any) -> Any:
        """Detach step outputs from in-place buffers reused across sequential steps."""
        if isinstance(value, torch.Tensor):
            return value.clone()
        if isinstance(value, np.ndarray):
            return value.copy()
        if isinstance(value, dict):
            return {k: cls._snapshot_step_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [cls._snapshot_step_value(v) for v in value]
        if isinstance(value, tuple):
            return tuple(cls._snapshot_step_value(v) for v in value)
        return value

    def _run_local_vec_chunk_step(self, chunk_actions: Any) -> Any:
        """Execute a chunk on ``self._vec_env``, falling back to sequential ``step()``."""
        assert self._vec_env is not None
        if isinstance(self._vec_env, _SubprocessVectorEnv):
            if self._vec_env.has_chunk_step:
                return self._vec_env.chunk_step(chunk_actions)
        elif callable(getattr(self._vec_env, "chunk_step", None)):
            return self._vec_env.chunk_step(chunk_actions)

        raw_actions = (
            chunk_actions["actions"]
            if isinstance(chunk_actions, dict) and "actions" in chunk_actions
            else chunk_actions
        )
        if isinstance(raw_actions, torch.Tensor):
            num_chunks = int(raw_actions.shape[1])
            step_iter = [raw_actions[:, i] for i in range(num_chunks)]
        elif isinstance(raw_actions, np.ndarray) and raw_actions.ndim >= 2:
            num_chunks = int(raw_actions.shape[1])
            step_iter = [raw_actions[:, i] for i in range(num_chunks)]
        else:
            step_iter = list(raw_actions)

        obs_list: list[Any] = []
        rewards: list[torch.Tensor] = []
        terminations: list[torch.Tensor] = []
        truncations: list[torch.Tensor] = []
        infos_list: list[Any] = []
        for step_act in step_iter:
            res = self._vec_env.step(step_act)
            if not (isinstance(res, tuple) and len(res) == 5):
                raise TypeError(
                    f"Default chunk_step expects vec_env.step() to return a 5-tuple "
                    f"(obs, reward, terminated, truncated, info), got {type(res).__name__}."
                )
            obs, rew, term, trunc, info = res
            obs_list.append(self._snapshot_step_value(obs))
            rewards.append(torch.as_tensor(rew).clone())
            terminations.append(torch.as_tensor(term, dtype=torch.bool).clone())
            truncations.append(torch.as_tensor(trunc, dtype=torch.bool).clone())
            infos_list.append(self._snapshot_step_value(info))
        return (
            obs_list,
            torch.stack(rewards, dim=1),
            torch.stack(terminations, dim=1),
            torch.stack(truncations, dim=1),
            infos_list,
        )

    async def chunk_step(self, chunk_actions: Any) -> Any:
        """Execute a multi-step action chunk on a vectorized embodied environment."""
        await self.start()
        if self._paused:
            await self.resume()
        if self._http_client is not None:
            return await self._call_remote_batch(
                self._http_client.post_frame(
                    "/chunk_step",
                    {
                        "client_id": self._client_id,
                        "actions": chunk_actions,
                    },
                )
            )
        if self._ray_backend is not None:
            return await self._ray_backend.chunk_step(chunk_actions)
        if self._vec_env is not None:
            return self._run_local_vec_chunk_step(chunk_actions)
        raise NotImplementedError(
            f"EnvPool {self.name!r} does not implement chunk_step()."
        )

    async def update_reset_state_ids(self) -> None:
        """Advance reset-state sampling on embodied environments."""
        await self.start()
        if self._http_client is not None:
            await self._call_remote_batch(
                self._http_client.post_json(
                    "/update_reset_state_ids", {"client_id": self._client_id}
                )
            )
            return
        if self._ray_backend is not None:
            await self._ray_backend.update_reset_state_ids()
            return
        if self._vec_env is not None and callable(
            getattr(self._vec_env, "update_reset_state_ids", None)
        ):
            self._vec_env.update_reset_state_ids()

    async def set_is_start(self, value: bool) -> None:
        """Set ``is_start`` flag on embodied environments for rollout boundaries."""
        await self.start()
        if self._http_client is not None:
            await self._call_remote_batch(
                self._http_client.post_json(
                    "/set_is_start",
                    {"client_id": self._client_id, "value": bool(value)},
                )
            )
            return
        if self._ray_backend is not None:
            await self._ray_backend.set_is_start(bool(value))
            return
        if self._vec_env is not None and hasattr(self._vec_env, "is_start"):
            self._vec_env.is_start = bool(value)

    async def pause(self) -> None:
        """Suspend GPU/CPU consumption during actor update phases."""
        if self._paused:
            return
        if self._http_client is not None:
            await self._call_remote_batch(
                self._http_client.post_json(
                    "/phase", {"client_id": self._client_id, "phase": "actor_update"}
                )
            )
            self._paused = True
            return
        if self._ray_backend is not None:
            await self._ray_backend.pause()
            self._paused = True
            return
        if self._vec_env is not None and callable(
            getattr(self._vec_env, "offload", None)
        ):
            self._vec_env.offload()
            self._paused = True
            return

        instances = [
            *(s.instance for s in self._active_sessions.values() if s.instance),
            *self._warm_standby,
            *(inst for q in self._task_warm.values() for inst in q),
        ]
        for inst in instances:
            if id(inst) in self._paused_instances:
                continue
            try:
                await inst.pause()
                self._paused_instances.add(id(inst))
            except NotImplementedError:
                pass
        self._paused = True
        # Use idle host CPU/IO during actor update to replenish queued lookahead tasks.
        if self._queued_prefetch and self._sandbox_template is not None:
            queued = list(self._queued_prefetch)
            self._queued_prefetch.clear()
            await self.prefetch(queued)

    async def resume(self) -> None:
        """Resume environment execution when entering rollout."""
        if not self._paused:
            return
        if self._http_client is not None:
            await self._call_remote_batch(
                self._http_client.post_json(
                    "/phase", {"client_id": self._client_id, "phase": "rollout"}
                )
            )
            self._paused = False
            return
        if self._ray_backend is not None:
            await self._ray_backend.resume()
            self._paused = False
            return
        if self._vec_env is not None and callable(
            getattr(self._vec_env, "onload", None)
        ):
            self._vec_env.onload()
            self._paused = False
            return

        instances = [
            *(s.instance for s in self._active_sessions.values() if s.instance),
            *self._warm_standby,
            *(inst for q in self._task_warm.values() for inst in q),
        ]
        for inst in instances:
            if id(inst) not in self._paused_instances:
                continue
            try:
                await inst.resume()
            except NotImplementedError:
                pass
            finally:
                self._paused_instances.discard(id(inst))
        self._paused_instances.clear()
        self._paused = False

    async def on_phase_change(self, phase: Literal["rollout", "actor_update"]) -> None:
        """Notify the pool of an RL training phase transition."""
        if phase == "actor_update":
            await self.pause()
        elif phase == "rollout":
            await self.resume()
        else:
            raise ValueError(
                f"Expected phase in ('rollout', 'actor_update'), got {phase!r}."
            )

    async def release_batch_sessions(self) -> int:
        """Close and release all batch sessions allocated by batch ``reset()``."""
        self._remote_batch_size = None
        if self._http_client is not None:
            if not self._remote_batch_active:
                return 0
            resp = await self._http_client.post_json(
                "/release",
                {"client_id": self._client_id, "batch": True},
            )
            self._remote_batch_active = False
            if isinstance(resp, dict):
                return int(resp.get("released_batch", 0))
            return 0
        if self._ray_backend is not None:
            return await self._ray_backend.release_batch_sessions()
        async with self._ensure_batch_lock():
            released = 0
            for sess in list(self._batch_sessions):
                try:
                    await sess.close()
                    released += 1
                except Exception as exc:
                    logger.warning(
                        "Closing batch session %r failed: %s", sess.session_id, exc
                    )
            self._batch_sessions.clear()
            return released

    async def close(self) -> None:
        """Release all active sessions, destroy warm instances, and close clients."""
        cond = self._permit_cond
        if cond is not None:
            async with cond:
                self._closing = True
                self._generation += 1
                self._warming_count = 0
                cond.notify_all()
        else:
            self._closing = True
            self._generation += 1
            self._warming_count = 0
        try:
            for bg in list(self._bg_tasks):
                bg.cancel()
            if self._bg_tasks:
                await asyncio.gather(*self._bg_tasks, return_exceptions=True)
            self._bg_tasks.clear()

            if self._heartbeat_task is not None:
                self._heartbeat_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._heartbeat_task
                self._heartbeat_task = None

            if self._ray_backend is not None:
                await self._ray_backend.mark_closing()

            try:
                await self.release_batch_sessions()
            except Exception as exc:
                self._remote_batch_active = False
                logger.warning("Releasing batch sessions on close failed: %s", exc)

            for sess in list(self._active_sessions.values()):
                try:
                    await sess.close()
                except Exception as exc:
                    logger.warning(
                        "Closing active session %r failed: %s", sess.session_id, exc
                    )
            self._active_sessions.clear()
            self._group_sessions.clear()

            while self._warm_standby:
                inst = self._warm_standby.popleft()
                try:
                    await self._close_sandbox_instance(inst)
                except Exception as exc:
                    logger.warning(
                        "Destroying warm instance %r failed: %s",
                        inst.instance_id,
                        exc,
                    )
            for q in self._task_warm.values():
                while q:
                    inst = q.popleft()
                    with contextlib.suppress(Exception):
                        await self._close_sandbox_instance(inst)
            self._task_warm.clear()
            self._paused_instances.clear()
            self._queued_prefetch.clear()
            for extra_client in list(self._remote_extra_clients.values()):
                with contextlib.suppress(Exception):
                    await extra_client.close()
            self._remote_extra_clients.clear()
            if self._vec_batcher is not None:
                self._vec_batcher.close()
                self._vec_batcher = None
            self._sandbox_template = None

            if self._vec_env is not None:
                vec_env = self._vec_env
                self._vec_env = None
                close_fn = getattr(vec_env, "close", None)
                if callable(close_fn):
                    close_fn()

            if self._http_client is not None:
                await self._http_client.close()
                self._http_client = None

            if self._ray_backend is not None:
                await self._ray_backend.close()
                self._ray_backend = None

            self._free_vector_lanes = deque(range(self.num_envs))
            self._available_permits = self.num_envs
            self._permit_cond = None
            self._batch_lock = None
            self._paused = False
            self._started = False
        finally:
            self._closing = False

    async def __aenter__(self) -> EnvPool:
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        await self.close()

    def sync(self) -> SyncEnvPool:
        """Return a blocking synchronous view over this :class:`EnvPool`."""
        return SyncEnvPool(self)

    @staticmethod
    def _task_affinity_key(task: dict[str, Any] | None) -> str | None:
        if not task:
            return None
        for field in ("affinity_key", "snapshot_id", "image", "repo"):
            val = task.get(field)
            if val:
                return f"{field}:{val}"
        return None

    @staticmethod
    def _dict_to_step_result(data: Any) -> StepResult:
        if isinstance(data, StepResult):
            return data
        if isinstance(data, dict) and "observation" in data:
            return StepResult(
                observation=data["observation"],
                reward=float(data.get("reward", 0.0)),
                done=bool(data.get("done", False)),
                truncated=bool(data.get("truncated", False)),
                info=dict(data.get("info") or {}),
            )
        return StepResult(observation=data)

    _STEP_RESULT_KEYS = frozenset(
        {"observation", "reward", "done", "truncated", "info"}
    )

    @classmethod
    def _wire_to_batch_result(cls, data: Any) -> Any:
        if isinstance(data, StepResult):
            return data
        if isinstance(data, dict) and data.keys() == cls._STEP_RESULT_KEYS:
            return cls._dict_to_step_result(data)
        if isinstance(data, dict):
            return {k: cls._wire_to_batch_result(v) for k, v in data.items()}
        if isinstance(data, list):
            return [cls._wire_to_batch_result(item) for item in data]
        return data


class SyncEnvPool:
    """Synchronous facade over :class:`EnvPool` for sync embodied/eval loops.

    Local vector environments run directly on the calling thread so GPU, EGL,
    MuJoCo, and ROS contexts stay thread-affine with zero thread-hop overhead.
    Remote HTTP, Ray cluster, and session-mode pools run on a dedicated
    background asyncio thread so sync callers inside async Ray workers stay
    deadlock-free and keep HTTP heartbeats ticking during blocking training.
    """

    def __init__(self, pool: EnvPool) -> None:
        self._pool = pool
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._is_start = True
        self._direct_local = bool(pool._started and pool._vec_env is not None)

    @property
    def env(self) -> Any:
        """Underlying local vector environment, if running in-process."""
        return self._pool._vec_env

    @property
    def num_envs(self) -> int:
        """Number of parallel environment lanes managed by this pool."""
        return self._pool.num_envs

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None or self._loop.is_closed():
            loop = asyncio.new_event_loop()
            ready = threading.Event()

            def _runner() -> None:
                asyncio.set_event_loop(loop)
                ready.set()
                loop.run_forever()

            thread = threading.Thread(
                target=_runner,
                name=f"rlinf-sync-env-{self._pool.name}",
                daemon=True,
            )
            thread.start()
            ready.wait()
            self._loop = loop
            self._thread = thread
        return self._loop

    def _run(self, coro: Awaitable[Any]) -> Any:
        loop = self._ensure_loop()
        return asyncio.run_coroutine_threadsafe(coro, loop).result()

    def start(self) -> None:
        """Initialize the underlying :class:`EnvPool`."""
        if self._pool._try_start_local_vector_sync():
            self._direct_local = True
            return
        try:
            self._run(self._pool.start())
        except BaseException:
            self.close()
            raise

    @property
    def is_start(self) -> bool:
        """Current embodied rollout start flag."""
        if self._direct_local and self._pool._vec_env is not None:
            return bool(getattr(self._pool._vec_env, "is_start", self._is_start))
        return self._is_start

    @is_start.setter
    def is_start(self, value: bool) -> None:
        if not self._pool._started:
            self.start()
        self._is_start = bool(value)
        if self._direct_local and self._pool._vec_env is not None:
            setattr(self._pool._vec_env, "is_start", self._is_start)
            return
        self._run(self._pool.set_is_start(self._is_start))

    def reset(
        self,
        *args: Any,
        seed: int | None = None,
        tasks: Sequence[dict[str, Any]] | None = None,
        batch_size: int | None = None,
        **kwargs: Any,
    ) -> Any:
        if not self._pool._started:
            self.start()
        if self._direct_local and self._pool._vec_env is not None:
            if batch_size is not None and int(batch_size) != self.num_envs:
                raise ValueError(
                    f"Expected batch_size={self.num_envs} for vector EnvPool "
                    f"{self._pool.name!r}, got {batch_size}."
                )
            if self._pool._paused:
                self.resume()
            if seed is not None:
                kwargs["seed"] = seed
            return self._pool._vec_env.reset(*args, **kwargs)
        return self._run(
            self._pool.reset(seed=seed, tasks=tasks, batch_size=batch_size)
        )

    def step(self, actions: Any, *, batch_size: int | None = None) -> Any:
        if not self._pool._started:
            self.start()
        if self._direct_local and self._pool._vec_env is not None:
            if batch_size is not None and int(batch_size) != self.num_envs:
                raise ValueError(
                    f"Expected batch_size={self.num_envs} for vector EnvPool "
                    f"{self._pool.name!r}, got {batch_size}."
                )
            if self._pool._paused:
                self.resume()
            return self._pool._vec_env.step(actions)
        return self._run(self._pool.step(actions, batch_size=batch_size))

    def chunk_step(self, chunk_actions: Any) -> Any:
        if not self._pool._started:
            self.start()
        if self._direct_local and self._pool._vec_env is not None:
            if self._pool._paused:
                self.resume()
            return self._pool._run_local_vec_chunk_step(chunk_actions)
        return self._run(self._pool.chunk_step(chunk_actions))

    def update_reset_state_ids(self) -> None:
        if not self._pool._started:
            self.start()
        if self._direct_local and self._pool._vec_env is not None:
            fn = getattr(self._pool._vec_env, "update_reset_state_ids", None)
            if callable(fn):
                fn()
            return
        self._run(self._pool.update_reset_state_ids())

    def pause(self) -> None:
        if not self._pool._started:
            self.start()
        if self._direct_local and self._pool._vec_env is not None:
            if self._pool._paused:
                return
            fn = getattr(self._pool._vec_env, "offload", None)
            if callable(fn):
                fn()
            self._pool._paused = True
            return
        self._run(self._pool.pause())

    def resume(self) -> None:
        if not self._pool._started:
            self.start()
        if self._direct_local and self._pool._vec_env is not None:
            if not self._pool._paused:
                return
            fn = getattr(self._pool._vec_env, "onload", None)
            if callable(fn):
                fn()
            self._pool._paused = False
            return
        self._run(self._pool.resume())

    def __getattr__(self, name: str) -> Any:
        vec_env = self._pool._vec_env
        if vec_env is not None:
            return getattr(vec_env, name)
        if (
            self._pool._http_client is not None
            or self._pool._ray_backend is not None
            or self._pool.endpoint is not None
            or self._pool._cluster is not None
        ):
            if name == "seed":
                return self._pool._seed_offset or 0
            if name == "offload":
                return self.pause
            if name == "onload":
                return self.resume
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def release_batch_sessions(self) -> int:
        """Release active batch sessions (and remote batch ownership)."""
        if self._direct_local or not self._pool._started:
            return 0
        return int(self._run(self._pool.release_batch_sessions()))

    def close(self) -> None:
        if self._direct_local:
            vec_env = self._pool._vec_env
            try:
                if vec_env is not None:
                    close_fn = getattr(vec_env, "close", None)
                    if callable(close_fn):
                        close_fn()
            finally:
                self._pool._vec_env = None
                self._pool._free_vector_lanes = deque(range(self._pool.num_envs))
                self._pool._available_permits = self._pool.num_envs
                self._pool._permit_cond = None
                self._pool._started = False
                self._pool._paused = False
                self._direct_local = False
            return
        try:
            if self._loop is not None and not self._loop.is_closed():
                self._run(self._pool.close())
        finally:
            loop = self._loop
            thread = self._thread
            self._loop = None
            self._thread = None
            if loop is not None and not loop.is_closed():
                loop.call_soon_threadsafe(loop.stop)
                if thread is not None and thread.is_alive():
                    thread.join(timeout=5.0)
                if thread is None or not thread.is_alive():
                    loop.close()

    def __enter__(self) -> SyncEnvPool:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        self.close()


class MultiEnvPool:
    """Heterogeneous pool coordinating multiple named :class:`EnvPool` instances.

    Enables mixed embodied + agentic training (for example ``code`` in containers
    plus ``gui`` in ``lite_desktop``/``crosvm`` plus ``maniskill`` in venvs)
    under one shared lifecycle, phase-change hook, and HTTP :class:`EnvServer`.
    """

    def __init__(self, pools: dict[str, EnvPool], *, name: str = "multi") -> None:
        if not pools:
            raise ValueError("MultiEnvPool requires at least one named EnvPool.")
        self.name = name
        self._pools: dict[str, EnvPool] = dict(pools)

    @property
    def pools(self) -> dict[str, EnvPool]:
        """Mapping of sub-pool alias to :class:`EnvPool`."""
        return dict(self._pools)

    @property
    def num_envs(self) -> int:
        """Total capacity across all managed sub-pools."""
        return sum(p.num_envs for p in self._pools.values())

    @property
    def warm_count(self) -> int:
        """Total warm standby instances across all managed sub-pools."""
        return sum(p.warm_count for p in self._pools.values())

    @property
    def active_count(self) -> int:
        """Total active leased sessions across all managed sub-pools."""
        return sum(p.active_count for p in self._pools.values())

    def __getitem__(self, alias: str) -> EnvPool:
        return self._pools[alias]

    def resolve_pool(self, alias_or_env_name: str) -> EnvPool:
        """Look up a sub-pool by its alias or underlying environment name."""
        if alias_or_env_name in self._pools:
            return self._pools[alias_or_env_name]
        for pool in self._pools.values():
            if pool.name == alias_or_env_name:
                return pool
        raise KeyError(
            f"Unknown sub-pool {alias_or_env_name!r}; available: {sorted(self._pools)}."
        )

    async def start(self) -> None:
        pools = list(self._pools.values())
        results = await asyncio.gather(
            *(p.start() for p in pools), return_exceptions=True
        )
        first_err = next((r for r in results if isinstance(r, BaseException)), None)
        if first_err is not None:
            await asyncio.gather(*(p.close() for p in pools), return_exceptions=True)
            raise first_err

    async def warm(self, count: int | None = None) -> int:
        counts = await asyncio.gather(*(p.warm(count) for p in self._pools.values()))
        return sum(counts)

    async def prefetch(
        self, tasks: dict[str, Sequence[dict[str, Any]]] | Sequence[dict[str, Any]]
    ) -> None:
        if isinstance(tasks, dict):
            await asyncio.gather(
                *(
                    self.resolve_pool(alias).prefetch(items)
                    for alias, items in tasks.items()
                )
            )
            return
        # Route each task dict by its ``pool`` / ``env`` key when given a flat list.
        grouped: dict[str, list[dict[str, Any]]] = {}
        default_alias = next(iter(self._pools))
        for t in tasks:
            alias = str(t.get("pool") or t.get("env") or default_alias)
            grouped.setdefault(alias, []).append(t)
        await asyncio.gather(
            *(
                self.resolve_pool(alias).prefetch(items)
                for alias, items in grouped.items()
            )
        )

    async def acquire(
        self,
        pool: str | None = None,
        *,
        task: dict[str, Any] | None = None,
        group_id: str | None = None,
    ) -> EnvSession:
        target = (
            self.resolve_pool(pool)
            if pool is not None
            else next(iter(self._pools.values()))
        )
        return await target.acquire(task=task, group_id=group_id)

    async def reset(
        self,
        *,
        seed: int | None = None,
        tasks: dict[str, Sequence[dict[str, Any]]] | None = None,
        batch_size: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        keys = list(self._pools)
        results = await asyncio.gather(
            *(
                self._pools[k].reset(
                    seed=seed,
                    tasks=tasks.get(k) if isinstance(tasks, dict) else None,
                    batch_size=batch_size.get(k)
                    if isinstance(batch_size, dict)
                    else None,
                )
                for k in keys
            )
        )
        return dict(zip(keys, results))

    async def step(
        self,
        actions: dict[str, Any],
        *,
        batch_size: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        keys = list(actions)
        results = await asyncio.gather(
            *(
                self.resolve_pool(k).step(
                    actions[k],
                    batch_size=batch_size.get(k)
                    if isinstance(batch_size, dict)
                    else None,
                )
                for k in keys
            )
        )
        return dict(zip(keys, results))

    async def pause(self) -> None:
        await asyncio.gather(*(p.pause() for p in self._pools.values()))

    async def resume(self) -> None:
        await asyncio.gather(*(p.resume() for p in self._pools.values()))

    async def on_phase_change(self, phase: Literal["rollout", "actor_update"]) -> None:
        await asyncio.gather(*(p.on_phase_change(phase) for p in self._pools.values()))

    async def cancel_group(self, group_id: str) -> int:
        counts = await asyncio.gather(
            *(p.cancel_group(group_id) for p in self._pools.values())
        )
        return sum(counts)

    async def release_batch_sessions(self) -> int:
        counts = await asyncio.gather(
            *(p.release_batch_sessions() for p in self._pools.values())
        )
        return sum(counts)

    def pool_stats(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "num_envs": self.num_envs,
            "warm_count": self.warm_count,
            "active_count": self.active_count,
            "sub_pools": {k: p.pool_stats() for k, p in self._pools.items()},
        }

    async def close(self) -> None:
        await asyncio.gather(
            *(p.close() for p in self._pools.values()), return_exceptions=True
        )

    async def __aenter__(self) -> MultiEnvPool:
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        await self.close()


__all__ = ["EnvPool", "MultiEnvPool", "SyncEnvPool"]
