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

"""Vectorized environment contract and transparent ``Env × N`` batch wrapper."""

from __future__ import annotations

import numbers
import operator
import sys
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Generic, TypeVar, overload

from .env import ActionContext

if TYPE_CHECKING:
    from .process.group import OffloadMode, ProcessEnvGroup, StartMethod

EnvT = TypeVar("EnvT")


class VectorEnv(ABC):
    """Batched environment contract for GPU-parallel simulators and multi-env tasks."""

    num_envs: int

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

    def chunk_step(self, chunk_actions: Any) -> Any:
        """Step an action chunk; subclasses with chunk semantics override this."""
        return self.step(chunk_actions)

    def prepare_actions(self, raw_chunk_actions: Any, context: ActionContext) -> Any:
        """Adapt raw policy action chunks into this environment's action format."""
        return context.to_numpy(raw_chunk_actions)

    @classmethod
    def static_spec(cls, cfg: Any = None) -> dict[str, Any]:
        """Return pre-instantiation metadata advertised on ``GET /health``."""
        del cfg
        return {}

    def on_release(self) -> None | Awaitable[None]:
        """Clean up active episode state when a lease ends while keeping the instance warm."""
        return None

    def close(self) -> None | Awaitable[None]:
        """Release simulator resources idempotently."""
        return None


class BatchVectorEnv(VectorEnv, Generic[EnvT]):
    """Transparent ``Env × N`` wrapper batching single-instance envs over :class:`ProcessEnvGroup`."""

    @overload
    def __init__(
        self,
        env_fns: Sequence[Callable[[], EnvT]],
        *,
        num_envs: int | None = None,
        in_process: bool = False,
        offload: OffloadMode | str = ...,
        start_method: StartMethod | str | None = None,
        rpc_timeout_s: float | None = None,
        daemon: bool = True,
    ) -> None: ...

    @overload
    def __init__(
        self,
        env_fns: Callable[[], EnvT],
        *,
        num_envs: int,
        in_process: bool = False,
        offload: OffloadMode | str = ...,
        start_method: StartMethod | str | None = None,
        rpc_timeout_s: float | None = None,
        daemon: bool = True,
    ) -> None: ...

    def __init__(
        self,
        env_fns: Sequence[Callable[[], EnvT]] | Callable[[], EnvT],
        *,
        num_envs: int | None = None,
        in_process: bool = False,
        offload: OffloadMode | str = "none",
        start_method: StartMethod | str | None = None,
        rpc_timeout_s: float | None = None,
        daemon: bool = True,
    ) -> None:
        """Create a batched :class:`VectorEnv` from one factory or ``N`` factories.

        Args:
            env_fns: Either a sequence of ``N`` zero-arg env factories, or a single
                factory repeated ``num_envs`` times.
            num_envs: Required when ``env_fns`` is a single callable; optional check
                when ``env_fns`` is a sequence.
            in_process: Run all instances directly in the caller process instead of
                spawning worker subprocesses.
            offload: :attr:`OffloadMode.PROCESS_RESPAWN` enables state snapshot and
                worker exit on :meth:`offload`, restoring on :meth:`onload` or the
                next call.
            start_method: Multiprocessing start method (defaults to :attr:`StartMethod.SPAWN`).
            rpc_timeout_s: Optional per-call RPC timeout in seconds.
            daemon: Whether worker subprocesses are created as daemon processes.
        """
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

        from .process.group import ProcessEnvGroup

        self.group: ProcessEnvGroup[EnvT] = ProcessEnvGroup(
            factories,
            in_process=in_process,
            offload=offload,
            start_method=start_method,
            rpc_timeout_s=rpc_timeout_s,
            daemon=daemon,
        )
        self.num_envs = len(self.group)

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
        from .process.group import per_env

        target_ids = self.group.normalize_indices(env_ids)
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

        results = self.group.on(target_ids).reset(**kwargs)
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
        from .process.group import per_env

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
        results = self.group.step(per_env(action_list))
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

    def offload(self, *, keep_state: bool = True) -> None:
        """Offload worker processes when configured with :attr:`OffloadMode.PROCESS_RESPAWN`."""
        self.group.offload(keep_state=keep_state)

    def onload(self) -> bool:
        """Respawn worker processes and restore saved states if available."""
        return self.group.onload()

    def close(self) -> None:
        """Close all underlying environment instances and worker processes."""
        self.group.close()

    def __enter__(self) -> BatchVectorEnv[EnvT]:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
