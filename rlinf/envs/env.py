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

"""Lightweight base contracts, enums, and action context for RLinf environments."""

from __future__ import annotations

import importlib
import logging
import os
import threading
import types
import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar

_logger = logging.getLogger(__name__)


class EnvMode(str, Enum):
    """Execution mode of an environment hosted by :class:`EnvServer`."""

    VECTOR = "vector"
    SESSION = "session"


class EnvPhase(str, Enum):
    """RL lifecycle phase signaled to :class:`EnvServer`."""

    ROLLOUT = "rollout"
    ACTOR_UPDATE = "actor_update"
    EVAL = "eval"
    IDLE = "idle"


EnvConfigValidator = Callable[..., None]


@dataclass(frozen=True)
class EnvConfigPolicy:
    """Embodied training-config rules for a registered environment.

    Kept separate from :class:`EnvManifest` so install/runtime manifests stay
    minimal and free of embodied-training hooks.
    """

    supports_offload: bool = True
    skip_intermediate_renders_default: bool | None = None
    validate: EnvConfigValidator | None = None


@dataclass(frozen=True)
class ActionContext:
    """Policy metadata passed when adapting raw policy action chunks for an env."""

    model_type: str
    num_action_chunks: int
    action_dim: int
    action_scale: float = 1.0
    policy: str | None = None
    wm_env_type: str | None = None
    env_cfg: Any = None

    @property
    def is_openpi(self) -> bool:
        """Whether ``model_type`` is an OpenPI policy."""
        return str(self.model_type) == "openpi"

    @staticmethod
    def to_numpy(raw_chunk_actions: Any) -> Any:
        """Convert CPU/GPU PyTorch tensors (including bfloat16) to contiguous NumPy arrays."""
        import sys

        if "torch" in sys.modules:
            torch = sys.modules["torch"]
            if isinstance(raw_chunk_actions, torch.Tensor):
                tensor = raw_chunk_actions.detach().cpu().contiguous()
                if tensor.dtype == torch.bfloat16:
                    tensor = tensor.float()
                return tensor.numpy()
        return raw_chunk_actions

    def to_dict(self) -> dict[str, Any]:
        """Serialize transportable action metadata to a plain dictionary."""
        return {
            "model_type": str(self.model_type),
            "num_action_chunks": int(self.num_action_chunks),
            "action_dim": int(self.action_dim),
            "action_scale": float(self.action_scale),
            "policy": self.policy,
            "wm_env_type": self.wm_env_type,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        env_cfg: Any = None,
    ) -> ActionContext:
        """Construct an :class:`ActionContext` from a serialized dictionary."""
        return cls(
            model_type=str(data["model_type"]),
            num_action_chunks=int(data["num_action_chunks"]),
            action_dim=int(data["action_dim"]),
            action_scale=float(data.get("action_scale", 1.0)),
            policy=data.get("policy"),
            wm_env_type=data.get("wm_env_type"),
            env_cfg=env_cfg,
        )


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


class EnvExtensionLoader:
    """Process-local loader for ``RLINF_EXT_MODULE`` without requiring ``torch`` or ``ray``."""

    _LOADED_MODULES: ClassVar[weakref.WeakSet[types.ModuleType]] = weakref.WeakSet()
    _LOCK: ClassVar[threading.RLock] = threading.RLock()

    @classmethod
    def load(cls, log: logging.Logger | None = None) -> None:
        """Load ``RLINF_EXT_MODULE`` once per process.

        Delegates to ``rlinf.scheduler.cluster.utils.load_user_extension_module``
        when importable so ``register()`` runs at most once per process across
        worker init, config validation, :class:`EnvRegistry`, and
        :class:`SandboxRegistry`.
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
        with cls._LOCK:
            for mod_name in module_names:
                mod: types.ModuleType | None = None
                try:
                    mod = importlib.import_module(mod_name)
                    if mod in cls._LOADED_MODULES:
                        continue
                    cls._LOADED_MODULES.add(mod)
                    register_fn = getattr(mod, "register", None)
                    if callable(register_fn):
                        register_fn()
                except ImportError as exc:
                    active_log.warning(
                        "Failed to import extension module %r: %s", mod_name, exc
                    )
                except Exception:
                    if mod is not None:
                        cls._LOADED_MODULES.discard(mod)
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

    def prepare_actions(self, raw_chunk_actions: Any, context: ActionContext) -> Any:
        """Adapt raw policy action chunks into this environment's action format."""
        del context
        return raw_chunk_actions

    def hold(self) -> None:
        """Move a physical environment into a safe holding state on abort or fault."""
        if self.physical:
            raise NotImplementedError(
                f"Physical environment {type(self).__name__} must implement hold()."
            )

    def close(self) -> None:
        """Release any resources owned by this environment instance."""
