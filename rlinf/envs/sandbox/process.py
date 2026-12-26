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

"""OS child-process Sandbox hosting an ``Env`` or ``VectorEnv`` over LocalConnection."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any, ClassVar, TypeVar

from ..manifest import EnvManifest
from ..process.config import OffloadMode, ProcessConfig, StartMethod
from .base import IsolationLevel, Sandbox, SandboxCapabilities, SandboxSpec
from .registry import SandboxRegistry

_ProcessSandboxSelfT = TypeVar("_ProcessSandboxSelfT", bound="ProcessSandbox")


@SandboxRegistry.register("process")
class ProcessSandbox(Sandbox):
    """Isolate an :class:`Env` or :class:`VectorEnv` in a dedicated OS child process.

    Runs the hosted environment on the child process's main thread over
    :class:`LocalConnection` (shared memory, zero-pickle binary frames, and
    CUDA IPC) with CPU thread caps, core pinning, RPC timeouts, and
    ``offload="process_respawn"`` GPU memory release.
    """

    name: ClassVar[str] = "process"

    def __init__(
        self,
        *,
        start_method: StartMethod | str = StartMethod.SPAWN,
        offload: OffloadMode | str = OffloadMode.NONE,
        rpc_timeout_s: float | None = None,
        num_threads: int | None = None,
        cpu_affinity: Sequence[int] | None = None,
        env_vars: Mapping[str, str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        daemon: bool = False,
        isolate_device: bool = False,
    ) -> None:
        super().__init__(env_vars=env_vars)
        self._process_cfg = ProcessConfig(
            start_method=StartMethod.parse(start_method),
            offload=OffloadMode.parse(offload),
            rpc_timeout_s=rpc_timeout_s,
            num_threads=num_threads,
            cpu_affinity=(tuple(cpu_affinity) if cpu_affinity is not None else None),
            env_vars=dict(self.env_vars),
            cwd=os.fspath(cwd) if cwd is not None else None,
            daemon=daemon,
            isolate_device=bool(isolate_device),
        )
        self._hosted_env: Any = None
        self._runtime_env: dict[str, str] = {}

    @property
    def process_config(self) -> ProcessConfig:
        """Resolved :class:`ProcessConfig` applied to the child process."""
        return self._process_cfg

    @property
    def start_method(self) -> StartMethod:
        return self._process_cfg.start_method

    @property
    def offload(self) -> OffloadMode:
        return self._process_cfg.offload

    @property
    def rpc_timeout_s(self) -> float | None:
        return self._process_cfg.rpc_timeout_s

    @property
    def num_threads(self) -> int | None:
        return self._process_cfg.num_threads

    @property
    def cpu_affinity(self) -> tuple[int, ...] | None:
        return self._process_cfg.cpu_affinity

    @property
    def cwd(self) -> str | None:
        return self._process_cfg.cwd

    @property
    def daemon(self) -> bool:
        return self._process_cfg.daemon

    @property
    def isolate_device(self) -> bool:
        """Whether child processes receive single-accelerator visibility and EGL env isolation."""
        return self._process_cfg.isolate_device

    @classmethod
    def from_process_config(
        cls,
        cfg: ProcessConfig,
        *,
        isolate_device: bool | None = None,
    ) -> ProcessSandbox:
        """Construct an unstarted :class:`ProcessSandbox` from a :class:`ProcessConfig`."""
        return cls(
            start_method=cfg.start_method,
            offload=cfg.offload,
            rpc_timeout_s=cfg.rpc_timeout_s,
            num_threads=cfg.num_threads,
            cpu_affinity=cfg.cpu_affinity,
            env_vars=cfg.env_vars,
            cwd=cfg.cwd,
            daemon=cfg.daemon,
            isolate_device=(
                cfg.isolate_device if isolate_device is None else bool(isolate_device)
            ),
        )

    def with_offload(
        self,
        offload: OffloadMode | str = OffloadMode.PROCESS_RESPAWN,
        *,
        rpc_timeout_s: float | None = None,
        daemon: bool | None = None,
    ) -> ProcessSandbox:
        """Return an unstarted copy with ``offload`` enabled for respawn GPU release."""
        cfg = self.to_config()
        cfg["offload"] = OffloadMode.parse(offload).value
        if rpc_timeout_s is not None:
            cfg["rpc_timeout_s"] = rpc_timeout_s
        if daemon is not None:
            cfg["daemon"] = daemon
        return type(self).from_config(cfg)

    def to_config(self) -> dict[str, Any]:
        data = super().to_config()
        proc_dict = self._process_cfg.to_dict()
        proc_dict.pop("env_vars", None)
        data.update(proc_dict)
        return data

    def _merge_env_vars(
        self,
        manifest: EnvManifest | None,
        spec: SandboxSpec | None,
    ) -> dict[str, str]:
        merged = dict(self._runtime_env)
        if manifest is not None and manifest.env_vars:
            merged.update(manifest.env_vars)
        merged.update(self._process_cfg.env_vars)
        if spec is not None and spec.env_vars:
            merged.update(spec.env_vars)
        return merged

    @classmethod
    def probe(cls) -> SandboxCapabilities:
        return SandboxCapabilities(
            isolation=IsolationLevel.OS,
            supports_pause=True,
            supports_env_host=True,
            supports_exec=False,
            available=True,
        )

    @staticmethod
    def _reject_physical_manifest(manifest: EnvManifest | None) -> None:
        if manifest is not None and manifest.physical:
            raise ValueError(
                f"Cannot host physical environment {manifest.name!r} inside "
                "ProcessSandbox: busy teardown terminates the child process without "
                "running close(). Run physical environments in-process instead."
            )

    def host_env(
        self,
        env_fn: Callable[[], Any],
        *,
        manifest: EnvManifest | None = None,
        spec: SandboxSpec | None = None,
        default_num_envs: int = 1,
        cfg: Any = None,
        device: Any = None,
    ) -> Any:
        """Launch ``env_fn`` inside a dedicated child process and return its handle."""
        from ..process.host import ProcessEnv
        from ..serving.inspector import _EnvInspector

        if self._hosted_env is not None:
            raise RuntimeError(
                f"ProcessSandbox {self.instance_id!r} is already hosting an environment."
            )
        if self._started and not self._alive:
            raise RuntimeError(
                f"Sandbox {self.instance_id!r} ({self.sandbox_name}) has already been closed."
            )
        self._reject_physical_manifest(manifest)
        resolved = self._resolve_spec(manifest, spec)
        if self.instance_id is None:
            self.instance_id = resolved.instance_id
        if self.isolate_device:
            child_device, device_env = _EnvInspector.resolve_device_isolation(device)
        else:
            child_device, device_env = device, {}
        merged_env = dict(device_env)
        merged_env.update(self._merge_env_vars(manifest, resolved))
        self._runtime_env = merged_env
        effective_cfg = replace(self._process_cfg, env_vars=merged_env)
        hosted = ProcessEnv(
            env_fn,
            process=effective_cfg,
            default_num_envs=default_num_envs,
            cfg=cfg,
            device=child_device,
        )
        self._hosted_env = hosted
        self._started = True
        self._alive = True
        return hosted

    async def start(
        self: _ProcessSandboxSelfT,
        manifest: EnvManifest | None = None,
        spec: SandboxSpec | None = None,
    ) -> _ProcessSandboxSelfT:
        self._require_unstarted()
        self._reject_physical_manifest(manifest)
        resolved = self._resolve_spec(manifest, spec)
        self.instance_id = resolved.instance_id
        self._runtime_env = self._merge_env_vars(manifest, resolved)
        self._started = True
        self._alive = True
        return self

    async def health(self) -> bool:
        if not self._alive:
            return False
        if self._hosted_env is not None:
            return bool(self._hosted_env.is_healthy)
        return True

    async def pause(self) -> None:
        self._require_alive()
        if self._hosted_env is not None:
            from ..serving.inspector import _EnvInspector

            offload_fn = _EnvInspector.resolve_method(self._hosted_env, "offload")
            if offload_fn is not None:
                await asyncio.to_thread(offload_fn)

    async def resume(self) -> None:
        self._require_alive()
        if self._hosted_env is not None:
            from ..serving.inspector import _EnvInspector

            onload_fn = _EnvInspector.resolve_method(self._hosted_env, "onload")
            if onload_fn is not None:
                await asyncio.to_thread(onload_fn)

    async def close(self) -> None:
        self._alive = False
        hosted = self._hosted_env
        self._hosted_env = None
        if hosted is not None:
            await asyncio.to_thread(hosted.close)
