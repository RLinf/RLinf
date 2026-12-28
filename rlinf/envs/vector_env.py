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

"""Vectorized environment contract and parallel ``Env × N`` batch engine."""

from __future__ import annotations

import inspect
import numbers
import operator
import os
import sys
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar, overload

from .env import ActionContext, local_only

if TYPE_CHECKING:
    from .host import HostCapabilities
    from .process.config import OffloadMode, ProcessConfig, RenderAPI, StartMethod
    from .process.worker import _ProcessPool

EnvT = TypeVar("EnvT")


class VectorEnv(ABC):
    """Batched environment contract for GPU-parallel simulators and multi-env tasks."""

    num_envs: int
    physical: bool = False
    supports_state_offload: ClassVar[bool] = True

    @abstractmethod
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
        env_ids: Any = None,
    ) -> tuple[Any, dict[str, Any]] | Awaitable[tuple[Any, dict[str, Any]]]:
        """Reset all environments (or ``env_ids``) and return ``(obs, info)``."""

    @abstractmethod
    def step(self, actions: Any) -> Any:
        """Step the vector of environments with ``actions``."""

    @staticmethod
    def _stack_chunk_values(values: list[Any]) -> Any:
        first = values[0]
        if "torch" in sys.modules:
            torch: Any = sys.modules["torch"]
            if isinstance(first, torch.Tensor):
                return torch.stack(values, dim=1)
        if "numpy" in sys.modules:
            np: Any = sys.modules["numpy"]
            if isinstance(first, np.ndarray):
                return np.stack(values, axis=1)
        if isinstance(first, (list, tuple)):
            return [
                [values[t][i] for t in range(len(values))] for i in range(len(first))
            ]
        return values

    @staticmethod
    def _is_chunk_array(value: Any) -> bool:
        if "torch" in sys.modules and isinstance(value, sys.modules["torch"].Tensor):
            return True
        if "numpy" in sys.modules and isinstance(value, sys.modules["numpy"].ndarray):
            return True
        return False

    def chunk_step(self, chunk_actions: Any) -> Any:
        """Step an action chunk shaped ``[num_envs, chunk_len, ...]`` via ``step()``."""
        if self._is_chunk_array(chunk_actions) and chunk_actions.ndim >= 2:
            chunk_len = int(chunk_actions.shape[1])
            step_slices = [chunk_actions[:, t] for t in range(chunk_len)]
        elif (
            isinstance(chunk_actions, Sequence)
            and not isinstance(chunk_actions, (str, bytes))
            and len(chunk_actions) > 0
            and isinstance(chunk_actions[0], Sequence)
            and not isinstance(chunk_actions[0], (str, bytes))
        ):
            chunk_len = len(chunk_actions[0])
            step_slices = [
                [chunk_actions[i][t] for i in range(len(chunk_actions))]
                for t in range(chunk_len)
            ]
        else:
            return self.step(chunk_actions)

        if chunk_len <= 0:
            raise ValueError(
                f"Expected positive chunk length in chunk_actions, got {chunk_len}."
            )
        first = self.step(step_slices[0])
        if inspect.isawaitable(first):
            return self._finish_async_chunk_step(first, step_slices[1:])
        results = [first]
        for step_actions in step_slices[1:]:
            results.append(self.step(step_actions))
        return self._pack_chunk_steps(results)

    @classmethod
    def _pack_chunk_steps(cls, step_results: list[Any]) -> Any:
        obs_list: list[Any] = []
        rewards: list[Any] = []
        terminations: list[Any] = []
        truncations: list[Any] = []
        infos_list: list[Any] = []
        for obs, reward, terminated, truncated, info in step_results:
            obs_list.append(obs)
            rewards.append(reward)
            terminations.append(terminated)
            truncations.append(truncated)
            infos_list.append(info)
        return (
            obs_list,
            cls._stack_chunk_values(rewards),
            cls._stack_chunk_values(terminations),
            cls._stack_chunk_values(truncations),
            infos_list,
        )

    async def _finish_async_chunk_step(
        self, first_awaitable: Awaitable[Any], rest_slices: list[Any]
    ) -> Any:
        results = [await first_awaitable]
        for step_actions in rest_slices:
            res = self.step(step_actions)
            results.append(await res if inspect.isawaitable(res) else res)
        return self._pack_chunk_steps(results)

    def prepare_actions(self, raw_chunk_actions: Any, context: ActionContext) -> Any:
        """Adapt raw policy action chunks into this environment's action format."""
        return context.to_numpy(raw_chunk_actions)

    @classmethod
    @local_only
    def static_spec(cls, cfg: Any = None) -> dict[str, Any]:
        """Return pre-instantiation metadata advertised on ``GET /health``."""
        del cfg
        return {}

    def update_reset_state_ids(self) -> None:
        """Advance reset state schedule between rollouts (optional no-op by default)."""
        return None

    def close(self) -> None | Awaitable[None]:
        """Release simulator resources idempotently."""
        return None


class _WorkerProxy(Generic[EnvT]):
    """Typed single-worker proxy returning bare method results."""

    def __init__(self, pool: _ProcessPool[EnvT], index: int) -> None:
        self._pool = pool
        self._index = index

    def __getattr__(self, name: str) -> Callable[..., Any]:
        if name.startswith("_"):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )

        def _forward(*args: Any, **kwargs: Any) -> Any:
            return self._pool.invoke([self._index], name, args, kwargs)[0]

        _forward.__name__ = name
        return _forward


class _BatchSubset(Generic[EnvT]):
    """Typed subset view returned by :meth:`BatchVectorEnv.on`."""

    def __init__(self, pool: _ProcessPool[EnvT], indices: list[int]) -> None:
        self._pool = pool
        self._indices = indices

    def __len__(self) -> int:
        return len(self._indices)

    def __getattr__(self, name: str) -> Callable[..., list[Any]]:
        if name.startswith("_"):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )

        def _forward(*args: Any, **kwargs: Any) -> list[Any]:
            return self._pool.invoke(self._indices, name, args, kwargs)

        _forward.__name__ = name
        return _forward


class BatchVectorEnv(VectorEnv, Generic[EnvT]):
    """Parallel ``Env × N`` :class:`VectorEnv` backed by :class:`LocalConnection` subprocesses.

    Combines standard vectorized stepping (``reset``, ``step``, ``chunk_step``)
    with direct per-worker scatter/gather primitives for simulator adapters:

    - ``vec.reset(...)`` / ``vec.step(actions)`` / ``vec.chunk_step(...)`` follow
      the batched :class:`VectorEnv` contract and stack homogeneous observations.
    - ``vec.call(method, *args, **kwargs)`` invokes ``method`` across all workers
      and returns raw per-worker ``list[R]`` (use :func:`per_env` to scatter args).
    - ``vec.on(ids).method(...)`` targets only worker indices ``ids`` in order.
    - ``vec[i].method(...)`` targets worker ``i`` and returns bare ``R``.
    - ``vec.<custom_method>(...)`` broadcasts custom methods to all workers.
    - ``offload="process_respawn"`` snapshots via ``get_state() -> bytes``,
      exits workers to free memory, and respawns + restores on :meth:`onload`.
    """

    @overload
    def __init__(
        self,
        env_fns: Sequence[Callable[[], EnvT]],
        *,
        num_envs: int | None = None,
        in_process: bool = False,
        process: ProcessConfig | Mapping[str, Any] | None = None,
        offload: OffloadMode | str | None = None,
        start_method: StartMethod | str | None = None,
        rpc_timeout_s: float | None = None,
        num_threads: int | None = None,
        cpu_affinity: Sequence[int] | None = None,
        env_vars: Mapping[str, str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        daemon: bool | None = None,
        worker_offset: int = 0,
        total_local_workers: int | None = None,
        render_api: RenderAPI | None = None,
        host: HostCapabilities | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self,
        env_fns: Callable[[], EnvT],
        *,
        num_envs: int,
        in_process: bool = False,
        process: ProcessConfig | Mapping[str, Any] | None = None,
        offload: OffloadMode | str | None = None,
        start_method: StartMethod | str | None = None,
        rpc_timeout_s: float | None = None,
        num_threads: int | None = None,
        cpu_affinity: Sequence[int] | None = None,
        env_vars: Mapping[str, str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        daemon: bool | None = None,
        worker_offset: int = 0,
        total_local_workers: int | None = None,
        render_api: RenderAPI | None = None,
        host: HostCapabilities | None = None,
    ) -> None: ...

    def __init__(
        self,
        env_fns: Sequence[Callable[[], EnvT]] | Callable[[], EnvT],
        *,
        num_envs: int | None = None,
        in_process: bool = False,
        process: ProcessConfig | Mapping[str, Any] | None = None,
        offload: OffloadMode | str | None = None,
        start_method: StartMethod | str | None = None,
        rpc_timeout_s: float | None = None,
        num_threads: int | None = None,
        cpu_affinity: Sequence[int] | None = None,
        env_vars: Mapping[str, str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        daemon: bool | None = None,
        worker_offset: int = 0,
        total_local_workers: int | None = None,
        render_api: RenderAPI | None = None,
        host: HostCapabilities | None = None,
    ) -> None:
        """Create a parallel :class:`BatchVectorEnv` from one factory or ``N`` factories."""
        if num_envs is not None:
            if isinstance(num_envs, bool):
                raise TypeError(f"Expected int num_envs, got bool ({num_envs!r}).")
            num_envs = operator.index(num_envs)
        if callable(env_fns):
            if num_envs is None or num_envs <= 0:
                raise ValueError(
                    f"Expected num_envs > 0 when passing a single factory, got {num_envs!r}."
                )
            factories: list[Callable[[], EnvT]] = [env_fns for _ in range(num_envs)]
        else:
            factories = list(env_fns)
            if not factories:
                raise ValueError(
                    "Expected at least one environment factory in env_fns."
                )
            if num_envs is not None and num_envs != len(factories):
                raise ValueError(
                    f"Expected num_envs ({num_envs}) to match len(env_fns) ({len(factories)})."
                )

        from .process.config import ProcessConfig
        from .process.worker import _ProcessPool

        if process is False:
            raise ValueError(
                "BatchVectorEnv does not accept process=False; pass in_process=True "
                "to run workers in the current process."
            )
        if in_process:
            if worker_offset < 0:
                raise ValueError(f"Expected worker_offset >= 0, got {worker_offset}.")
            base_cfg = ProcessConfig.resolve(
                process,
                start_method=start_method,
                offload=offload,
                rpc_timeout_s=rpc_timeout_s,
                num_threads=num_threads,
                cpu_affinity=cpu_affinity,
                env_vars=env_vars,
                cwd=cwd,
                daemon=daemon,
            )
            if render_api is not None:
                ProcessConfig.apply_software_render_env(
                    render_api,
                    total_local_workers=(
                        int(total_local_workers)
                        if total_local_workers is not None
                        else 1
                    ),
                    host=host,
                    explicit_env=base_cfg.env_vars,
                )
            resolved_cfgs: tuple[ProcessConfig, ...] = (base_cfg,) * len(factories)
        else:
            resolved_cfgs = ProcessConfig.resolve_pool(
                process,
                num_workers=len(factories),
                worker_offset=worker_offset,
                total_local_workers=total_local_workers,
                render_api=render_api,
                host=host,
                start_method=start_method,
                offload=offload,
                rpc_timeout_s=rpc_timeout_s,
                num_threads=num_threads,
                cpu_affinity=cpu_affinity,
                env_vars=env_vars,
                cwd=cwd,
                daemon=daemon,
            )

        self._pool: _ProcessPool[EnvT] = _ProcessPool(
            factories,
            in_process=in_process,
            process_cfg=resolved_cfgs,
        )
        self.num_envs = len(self._pool)
        self.physical = self._pool.is_physical
        if self._pool.supports_offload:
            self.offload = self._offload
            self.onload = self._onload

    def __len__(self) -> int:
        return len(self._pool)

    @property
    def is_closed(self) -> bool:
        """Whether this batch environment has been closed."""
        return self._pool.is_closed

    @property
    def supports_offload(self) -> bool:
        """Whether this batch environment supports ``offload()`` / ``onload()``."""
        return self._pool.supports_offload

    @property
    def is_offloaded(self) -> bool:
        """Whether worker processes are currently offloaded."""
        return self._pool.is_offloaded

    @property
    def has_saved_state(self) -> bool:
        """Whether serialized states are buffered for the next :meth:`onload`."""
        return self._pool.has_saved_state

    @property
    def in_process(self) -> bool:
        """Whether environments run directly in the caller process."""
        return self._pool.in_process

    @property
    def offload_mode(self) -> OffloadMode:
        """Configured offload policy (``"none"`` or ``"process_respawn"``)."""
        return self._pool.offload_mode

    @property
    def process_config(self) -> ProcessConfig:
        """Resolved :class:`ProcessConfig` applied to worker subprocesses."""
        return self._pool.process_config

    @property
    def worker_process_configs(self) -> tuple[ProcessConfig, ...]:
        """Per-worker :class:`ProcessConfig` objects resolved for this pool."""
        return self._pool.worker_process_configs

    @local_only
    def normalize_indices(
        self, ids: int | numbers.Integral | Iterable[int] | None
    ) -> list[int]:
        """Validate and normalize worker indices (``None`` selects all workers)."""
        return self._pool.normalize_indices(ids)

    if TYPE_CHECKING:

        def __getitem__(self, index: int) -> EnvT: ...
        def offload(self, *, keep_state: bool = True) -> None: ...
        def onload(self) -> bool: ...
    else:

        def __getitem__(self, index: int) -> _WorkerProxy[EnvT]:
            return _WorkerProxy(self._pool, self._pool.normalize_index(index))

    @local_only
    def on(self, ids: int | numbers.Integral | Iterable[int]) -> _BatchSubset[EnvT]:
        """Return a view targeting only the worker indices in ``ids``."""
        return _BatchSubset(self._pool, self._pool.normalize_indices(ids))

    @local_only
    def call(self, method_name: str, *args: Any, **kwargs: Any) -> list[Any]:
        """Invoke ``method_name`` across all workers in parallel and return raw per-worker outputs."""
        all_ids = list(range(len(self._pool)))
        return self._pool.invoke(all_ids, method_name, args, kwargs)

    def __getattr__(self, name: str) -> Callable[..., list[Any]]:
        if name.startswith("_") or (
            name in ("offload", "onload") and not self._pool.supports_offload
        ):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )

        def _forward(*args: Any, **kwargs: Any) -> list[Any]:
            return self.call(name, *args, **kwargs)

        _forward.__name__ = name
        return _forward

    @staticmethod
    def _batch_values(values: list[Any]) -> Any:
        """Stack homogeneous arrays, tensors, or nested mappings; keep lists otherwise."""
        if not values:
            return []
        first: Any = values[0]

        if isinstance(first, Mapping):
            if all(
                isinstance(v, Mapping) and v.keys() == first.keys() for v in values[1:]
            ):
                return {
                    k: BatchVectorEnv._batch_values([v[k] for v in values])
                    for k in first
                }
            return values

        if "torch" in sys.modules:
            torch: Any = sys.modules["torch"]
            if isinstance(first, torch.Tensor):
                first_shape = first.shape
                if all(
                    isinstance(v, torch.Tensor) and v.shape == first_shape
                    for v in values[1:]
                ):
                    return torch.stack(values, dim=0)

        if "numpy" in sys.modules:
            np: Any = sys.modules["numpy"]
            if isinstance(first, np.ndarray):
                first_shape = first.shape
                if all(
                    isinstance(v, np.ndarray) and v.shape == first_shape
                    for v in values[1:]
                ):
                    return np.stack(values, axis=0)

        return values

    def reset(
        self,
        *,
        seed: int | numbers.Integral | Sequence[int] | None = None,
        options: dict[str, Any] | Sequence[dict[str, Any] | None] | None = None,
        env_ids: Any = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Reset all (or ``env_ids``) instances in parallel and return batched ``(obs, info)``."""
        from .process.worker import per_env

        target_ids = self.normalize_indices(env_ids)
        kwargs: dict[str, Any] = {}
        if seed is not None:
            if isinstance(seed, (bool, str, bytes, bytearray)):
                raise TypeError(
                    f"Expected seed to be an integer or sequence of integers, got {seed!r}."
                )
            if isinstance(seed, (int, numbers.Integral)):
                base_seed = operator.index(seed)
                kwargs["seed"] = per_env([base_seed + idx for idx in target_ids])
            else:
                seed_list = list(seed)
                if len(seed_list) != len(target_ids):
                    raise ValueError(
                        f"Expected {len(target_ids)} seeds for env_ids={target_ids}, "
                        f"got {len(seed_list)}."
                    )
                kwargs["seed"] = per_env(seed_list)
        if options is not None:
            if isinstance(options, (str, bytes, bytearray)):
                raise TypeError(
                    f"Expected options to be a dict or sequence of dicts, got {type(options).__name__}."
                )
            if isinstance(options, Mapping):
                kwargs["options"] = dict(options)
            else:
                opt_list = list(options)
                if len(opt_list) != len(target_ids):
                    raise ValueError(
                        f"Expected {len(target_ids)} options entries for env_ids={target_ids}, "
                        f"got {len(opt_list)}."
                    )
                kwargs["options"] = per_env(opt_list)

        results = self.on(target_ids).reset(**kwargs)
        obs_items: list[Any] = []
        info_items: list[dict[str, Any]] = []
        for item in results:
            if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], dict):
                obs_items.append(item[0])
                info_items.append(item[1])
            else:
                obs_items.append(item)
                info_items.append({})

        return self._batch_values(obs_items), {"per_env": info_items}

    def step(
        self, actions: Any
    ) -> tuple[Any, list[Any], list[bool], list[bool], dict[str, Any]]:
        """Scatter ``actions`` across all instances in parallel and batch step outputs."""
        from .process.worker import per_env

        if isinstance(actions, (Mapping, str, bytes, bytearray)):
            raise TypeError(
                "BatchVectorEnv.step() expects a per-env sequence of length "
                f"{self.num_envs}, got {type(actions).__name__}."
            )
        action_list = list(actions)
        if len(action_list) != self.num_envs:
            raise ValueError(
                f"Expected {self.num_envs} actions, got {len(action_list)}."
            )
        results = self.call("step", per_env(action_list))
        obs_items = [r[0] for r in results]
        rewards = [r[1] for r in results]
        terminateds = [bool(r[2]) for r in results]
        truncateds = [bool(r[3]) for r in results]
        info_items = [r[4] for r in results]
        return (
            self._batch_values(obs_items),
            rewards,
            terminateds,
            truncateds,
            {"per_env": info_items},
        )

    def chunk_step(
        self, chunk_actions: Any
    ) -> tuple[
        list[Any],
        list[list[Any]],
        list[list[bool]],
        list[list[bool]],
        list[dict[str, Any]],
    ]:
        """Step a sequence of chunk slices shaped ``[num_envs, chunk_len, ...]``."""
        if len(chunk_actions) != self.num_envs:
            raise ValueError(
                f"Expected outer length {self.num_envs} in chunk_actions, got {len(chunk_actions)}."
            )
        chunk_len = len(chunk_actions[0])
        if chunk_len <= 0:
            raise ValueError(
                f"Expected positive chunk length in chunk_actions, got {chunk_len}."
            )
        obs_list: list[Any] = []
        rewards_steps: list[list[Any]] = []
        term_steps: list[list[bool]] = []
        trunc_steps: list[list[bool]] = []
        infos_list: list[dict[str, Any]] = []
        for t in range(chunk_len):
            step_actions = [chunk_actions[i][t] for i in range(self.num_envs)]
            obs, rew, term, trunc, info = self.step(step_actions)
            obs_list.append(obs)
            rewards_steps.append(rew)
            term_steps.append(term)
            trunc_steps.append(trunc)
            infos_list.append(info)
        per_env_rewards = [
            [rewards_steps[t][i] for t in range(chunk_len)]
            for i in range(self.num_envs)
        ]
        per_env_terms = [
            [term_steps[t][i] for t in range(chunk_len)] for i in range(self.num_envs)
        ]
        per_env_truncs = [
            [trunc_steps[t][i] for t in range(chunk_len)] for i in range(self.num_envs)
        ]
        return obs_list, per_env_rewards, per_env_terms, per_env_truncs, infos_list

    def _offload(self, *, keep_state: bool = True) -> None:
        """Offload worker processes when configured with :attr:`OffloadMode.PROCESS_RESPAWN`."""
        self._pool.offload(keep_state=keep_state)

    def _onload(self) -> bool:
        """Respawn worker processes and restore saved states if available."""
        restored = self._pool.onload()
        self.physical = self._pool.is_physical
        return restored

    def close(self) -> None:
        """Close all underlying environment instances and worker processes."""
        self._pool.close()

    def __enter__(self) -> BatchVectorEnv[EnvT]:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
