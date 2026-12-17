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

"""Lightweight base contracts for single-instance and vectorized environments."""

from __future__ import annotations

import importlib
import logging
import os
import threading
import types
import weakref
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar

_logger = logging.getLogger(__name__)
_LOCAL_EXT_MODULES: weakref.WeakSet[types.ModuleType] = weakref.WeakSet()
_LOCAL_EXT_LOCK = threading.RLock()


class EnvPhase(str, Enum):
    """RL lifecycle phase signaled to :class:`EnvServer`."""

    ROLLOUT = "rollout"
    ACTOR_UPDATE = "actor_update"
    EVAL = "eval"
    IDLE = "idle"


@dataclass(frozen=True)
class ShardConfig:
    """Shard placement and server-side wrapper metadata for distributed :class:`EnvServer`s."""

    seed_offset: int = 0
    total_num_processes: int = 1
    worker_info: Any = None
    wrapper_cfg: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.seed_offset < 0:
            raise ValueError(f"Expected seed_offset >= 0, got {self.seed_offset}.")
        if self.total_num_processes <= 0:
            raise ValueError(
                f"Expected total_num_processes > 0, got {self.total_num_processes}."
            )


def load_env_extension_modules(log: logging.Logger | None = None) -> None:
    """Load ``RLINF_EXT_MODULE`` once per process without requiring ``torch`` or ``ray``.

    When ``rlinf.scheduler.cluster.utils`` is importable, delegates to its shared
    loader so ``register()`` runs at most once per process across worker init,
    config validation, :class:`EnvRegistry`, and :class:`SandboxRegistry`.
    """
    ext_spec = os.environ.get("RLINF_EXT_MODULE", "").strip()
    if not ext_spec:
        return

    active_log = log or _logger
    try:
        from rlinf.scheduler.cluster.utils import load_user_extension_module
    except ImportError:
        load_user_extension_module = None

    if load_user_extension_module is not None:
        load_user_extension_module(logger=active_log)
        return

    module_names = [m.strip() for m in ext_spec.split(",") if m.strip()]
    with _LOCAL_EXT_LOCK:
        for mod_name in module_names:
            mod: types.ModuleType | None = None
            try:
                mod = importlib.import_module(mod_name)
                if mod in _LOCAL_EXT_MODULES:
                    continue
                _LOCAL_EXT_MODULES.add(mod)
                register_fn = getattr(mod, "register", None)
                if callable(register_fn):
                    register_fn()
            except ImportError as exc:
                active_log.warning(
                    "Failed to import extension module %r: %s", mod_name, exc
                )
            except Exception:
                if mod is not None:
                    _LOCAL_EXT_MODULES.discard(mod)
                raise


@dataclass(frozen=True)
class EvalResult:
    """Structured grading output returned by :meth:`EnvClient.evaluate`."""

    reward: float
    success: bool = False
    info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation fields to a plain dictionary."""
        return {
            "reward": float(self.reward),
            "success": bool(self.success),
            "info": dict(self.info),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvalResult:
        """Construct an :class:`EvalResult` from a serialized dictionary."""
        return cls(
            reward=float(data.get("reward", 0.0)),
            success=bool(data.get("success", False)),
            info=dict(data.get("info") or {}),
        )


class Env(ABC):
    """Single-instance environment contract hosted by :class:`EnvServer`.

    Subclasses implement :meth:`reset` and :meth:`step`. Set ``physical = True``
    on hardware-backed tasks and override :meth:`hold` so the owning server puts
    the robot into a safe state on timeouts, faults, or lease expiry.
    """

    physical: ClassVar[bool] = False

    @abstractmethod
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Reset the environment and return ``(observation, info)``."""

    @abstractmethod
    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Advance one step and return ``(obs, reward, terminated, truncated, info)``."""

    def hold(self) -> None:
        """Move a physical environment into a safe holding state on abort or fault."""
        if self.physical:
            raise NotImplementedError(
                f"Physical environment {type(self).__name__} must implement hold()."
            )

    @classmethod
    def static_spec(cls, cfg: Any = None) -> dict[str, Any]:
        """Return pre-instantiation metadata advertised on ``GET /health``.

        Override in session-mode environments whose slots are created lazily on
        first ``reset()`` so clients can discover routing/embodiment metadata
        (e.g. ``embodiment``, ``group_pinned``, ``cameras``) prior to resetting.
        """
        del cfg
        return {}

    def on_release(self) -> None:
        """Clean up active episode state when a session lease ends on a warm slot.

        Invoked by :class:`EnvServer` outside ``_lease_lock`` when a lease is
        released, expired, or cancelled while the slot keeps its warm env
        instance alive (i.e. :meth:`close` is not called). Always runs after
        :meth:`hold` for physical environments. May be overridden as either a
        regular function or an ``async def`` coroutine.
        """

    def close(self) -> None:
        """Release any resources owned by this environment instance."""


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
    ) -> tuple[Any, dict[str, Any]]:
        """Reset all environments (or ``env_ids``) and return ``(obs, info)``."""

    @abstractmethod
    def step(self, actions: Any) -> Any:
        """Step the vector of environments with ``actions``."""

    def chunk_step(self, chunk_actions: Any) -> Any:
        """Step an action chunk; subclasses with chunk semantics override this."""
        return self.step(chunk_actions)

    def close(self) -> None:
        """Release simulator resources idempotently."""
