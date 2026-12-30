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

import inspect
import sys
from abc import ABC, ABCMeta, abstractmethod
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

if TYPE_CHECKING:
    from .agent_env import ToolSpec
    from .sandbox.base import Sandbox, SandboxCapabilities

EnvConfigValidator = Callable[..., None]
_FnT = TypeVar("_FnT")


def local_only(fn: _FnT) -> _FnT:
    """Mark a public method as host-local so proxies and ``EnvServer`` never expose it."""
    raw = fn.__func__ if isinstance(fn, (classmethod, staticmethod)) else fn
    setattr(raw, "_rlinf_local_only", True)
    return fn


class SandboxMode(str, Enum):
    """How :class:`EnvServer` pairs a :class:`Sandbox` with an environment."""

    NONE = "none"
    HOST = "host"
    INJECT = "inject"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class EnvConfigPolicy:
    """Embodied training-config rules for a registered environment.

    Kept separate from :class:`EnvManifest` so install/runtime manifests stay
    minimal and free of embodied-training hooks.
    """

    supports_offload: bool = True
    skip_intermediate_renders_default: bool | None = None
    validate: EnvConfigValidator | None = None
    supports_concurrent_reset: bool = False


@dataclass(frozen=True)
class ActionContext:
    """Policy metadata passed when adapting raw policy action chunks for an env."""

    model_type: str
    num_action_chunks: int
    action_dim: int
    action_scale: float = 1.0
    policy: str | None = None
    env_cfg: Any = None

    @property
    def is_openpi(self) -> bool:
        """Whether ``model_type`` is an OpenPI policy."""
        return str(self.model_type) == "openpi"

    @staticmethod
    def to_numpy(raw_chunk_actions: Any, *, copy: bool = False) -> Any:
        """Convert CPU/GPU PyTorch tensors (including bfloat16) to contiguous NumPy arrays.

        Pass ``copy=True`` before mutating the returned array in place so
        in-process callers' tensors and read-only buffers are never aliased.
        """
        import sys

        if "torch" in sys.modules:
            torch = sys.modules["torch"]
            if isinstance(raw_chunk_actions, torch.Tensor):
                tensor = raw_chunk_actions.detach().cpu().contiguous()
                if tensor.dtype == torch.bfloat16:
                    tensor = tensor.float()
                arr = tensor.numpy()
                return arr.copy() if copy else arr
        if "numpy" in sys.modules:
            np_mod = sys.modules["numpy"]
            if isinstance(raw_chunk_actions, np_mod.ndarray):
                if copy or not raw_chunk_actions.flags.writeable:
                    return raw_chunk_actions.copy()
                return raw_chunk_actions
        return raw_chunk_actions

    def to_dict(self) -> dict[str, Any]:
        """Serialize transportable action metadata to a plain dictionary."""
        return {
            "model_type": str(self.model_type),
            "num_action_chunks": int(self.num_action_chunks),
            "action_dim": int(self.action_dim),
            "action_scale": float(self.action_scale),
            "policy": self.policy,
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
            env_cfg=env_cfg,
        )


@dataclass(frozen=True)
class ShardConfig:
    """Shard placement metadata for distributed :class:`EnvServer` instances."""

    seed_offset: int = 0
    total_num_processes: int = 1
    worker_info: Any = None
    rank: int = 0

    def __post_init__(self) -> None:
        if self.seed_offset < 0:
            raise ValueError(f"Expected seed_offset >= 0, got {self.seed_offset}.")
        if self.total_num_processes <= 0:
            raise ValueError(
                f"Expected total_num_processes > 0, got {self.total_num_processes}."
            )
        if self.rank < 0:
            raise ValueError(f"Expected rank >= 0, got {self.rank}.")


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


class EnvMeta(ABCMeta):
    """Bind injected sandboxes before ``__init__`` via class-owned hooks.

    Python forwards ``__new__`` keyword arguments straight into ``__init__``, so
    stripping and binding injected sandbox kwargs happens in ``__call__``.
    """

    @property
    def __signature__(cls) -> inspect.Signature:
        """Expose the subclass ``__init__`` signature (plus injected sandbox kwarg)."""
        if cls.__init__ is object.__init__:
            params: list[inspect.Parameter] = []
        else:
            params = list(inspect.signature(cls.__init__).parameters.values())[1:]
        env_cls: Any = cls
        param_name: str | None = env_cls._sandbox_init_param
        if param_name is not None:
            sandbox_param = inspect.Parameter(
                param_name,
                inspect.Parameter.KEYWORD_ONLY,
                default=(
                    None
                    if env_cls._sandbox_param_optional()
                    else inspect.Parameter.empty
                ),
            )
            var_kw = [p for p in params if p.kind is inspect.Parameter.VAR_KEYWORD]
            rest = [p for p in params if p.kind is not inspect.Parameter.VAR_KEYWORD]
            params = [*rest, sandbox_param, *var_kw]
        return inspect.Signature(params)

    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        env_cls: Any = cls
        bound_sandboxes: dict[str, Any] = env_cls._bind_sandboxes(kwargs)
        instance: Any = cls.__new__(cls, *args, **kwargs)
        if isinstance(instance, cls):
            instance._sandboxes = bound_sandboxes
            instance.__init__(*args, **kwargs)
        return instance


class Env(ABC, metaclass=EnvMeta):
    """Single-instance environment contract hosted by :class:`EnvServer`.

    Subclasses implement :meth:`reset` and :meth:`step`. Set ``physical = True``
    on hardware-backed tasks so the server hosts them in-process (rejecting
    ``ProcessSandbox``) and retires the instance when its allocation ends
    (calling ``request_stop()`` if implemented and waiting for active calls to
    exit before :meth:`close`) rather than keeping it warm for another client.
    Set ``max_clients = None`` on shared concurrent environments (such as
    retrieval or code-execution services) so :class:`EnvServer` initializes
    them eagerly and lets multiple clients share each hosted instance;
    single-client exclusive ownership is the special case ``max_clients = 1``.
    """

    physical: ClassVar[bool] = False
    max_clients: ClassVar[int | None] = 1
    supports_state_offload: ClassVar[bool] = True
    sandbox_mode: ClassVar[SandboxMode] = SandboxMode.HOST
    _sandbox_init_param: ClassVar[str | None] = None
    _sandboxes: dict[str, Sandbox]

    @classmethod
    def _sandbox_param_optional(cls) -> bool:
        """Whether the injected sandbox constructor kwarg defaults to ``None``."""
        return False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.max_clients is not None and (
            isinstance(cls.max_clients, bool)
            or not isinstance(cls.max_clients, int)
            or cls.max_clients <= 0
        ):
            raise ValueError(
                f"Expected {cls.__name__}.max_clients to be None or a positive int, "
                f"got {cls.max_clients!r}."
            )
        if cls.physical and cls.max_clients != 1:
            raise ValueError(
                f"Physical environment {cls.__name__} requires max_clients = 1, "
                f"got {cls.max_clients!r}."
            )
        init_fn = cls.__dict__.get("__init__")
        param_name = cls._sandbox_init_param
        if param_name is not None and callable(init_fn):
            code = init_fn.__code__
            declared = set(
                code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]
            )
            forbidden = (
                {"sandbox", "sandboxes"} if param_name == "sandboxes" else {"sandbox"}
            )
            clash = sorted(declared & forbidden)
            if clash:
                target = f"a {clash[0]!r} parameter" if len(clash) == 1 else str(clash)
                raise TypeError(
                    f"{cls.__name__}.__init__() must not declare {target}; "
                    f"self.{param_name} is injected automatically before __init__."
                )

    @classmethod
    def _bind_sandboxes(cls, kwargs: dict[str, Any]) -> dict[str, Sandbox]:
        """Consume and validate injected sandbox kwargs for direct construction."""
        if kwargs.pop("sandbox", None) is not None or (
            kwargs.pop("sandboxes", None) is not None
        ):
            raise TypeError(
                f"{cls.__name__} does not accept an injected sandbox "
                f"(sandbox_mode={cls.sandbox_mode.value!r}); declare "
                "required_sandboxes or sandbox_mode=SandboxMode.INJECT on AgentEnv "
                "(or subclass SandboxedEnv) for injected mode, or host it via ProcessSandbox."
            )
        return {}

    @abstractmethod
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]] | Awaitable[tuple[Any, dict[str, Any]]]:
        """Reset the environment and return ``(observation, info)``."""

    @abstractmethod
    def step(
        self, action: Any
    ) -> (
        tuple[Any, float, bool, bool, dict[str, Any]]
        | Awaitable[tuple[Any, float, bool, bool, dict[str, Any]]]
    ):
        """Advance one step and return ``(obs, reward, terminated, truncated, info)``."""

    def prepare_actions(self, raw_chunk_actions: Any, context: ActionContext) -> Any:
        """Adapt raw policy action chunks into this environment's action format."""
        return context.to_numpy(raw_chunk_actions)

    @staticmethod
    def _is_chunk_array(value: Any) -> bool:
        if "torch" in sys.modules and isinstance(value, sys.modules["torch"].Tensor):
            return True
        if "numpy" in sys.modules and isinstance(value, sys.modules["numpy"].ndarray):
            return True
        return False

    def chunk_step(
        self, actions: Any
    ) -> (
        tuple[list[Any], list[float], list[bool], list[bool], list[dict[str, Any]]]
        | Awaitable[
            tuple[list[Any], list[float], list[bool], list[bool], list[dict[str, Any]]]
        ]
    ):
        """Execute a sequence or 1D+ array/tensor of actions in one round-trip, stopping early if done.

        Returns ``(obs_list, rewards, terminations, truncations, infos)`` matching
        :meth:`VectorEnv.chunk_step`'s 5-tuple contract, with each list containing
        the executed steps up to and including the first terminal/truncated step.
        Subclasses with custom batch semantics (such as closed-loop servo
        execution or deferred camera rendering) may override this method.
        """
        if self._is_chunk_array(actions):
            if actions.ndim == 0:
                raise ValueError(
                    "Expected at least 1D array/tensor of actions for chunk_step(), "
                    "got 0D scalar."
                )
            chunk_len = int(actions.shape[0])
            if chunk_len <= 0:
                raise ValueError(
                    "Expected non-empty actions sequence for chunk_step()."
                )
            step_actions: Sequence[Any] = [actions[i] for i in range(chunk_len)]
        elif isinstance(actions, (str, bytes, bytearray)) or not isinstance(
            actions, Sequence
        ):
            raise TypeError(
                f"Expected a sequence of actions or 1D+ array/tensor for chunk_step(), "
                f"got {type(actions).__name__}."
            )
        else:
            if len(actions) == 0:
                raise ValueError(
                    "Expected non-empty actions sequence for chunk_step()."
                )
            step_actions = actions
        first = self.step(step_actions[0])
        if inspect.isawaitable(first):
            return self._finish_async_chunk_step(first, step_actions[1:])
        results: list[tuple[Any, float, bool, bool, dict[str, Any]]] = [first]
        if first[2] or first[3]:
            return self._pack_chunk_steps(results)
        for action in step_actions[1:]:
            step_out = self.step(action)
            if inspect.isawaitable(step_out):
                raise TypeError(
                    f"Expected synchronous step() result in {type(self).__name__}.chunk_step(), "
                    f"got awaitable {type(step_out).__name__}."
                )
            results.append(step_out)
            if step_out[2] or step_out[3]:
                break
        return self._pack_chunk_steps(results)

    @staticmethod
    def _pack_chunk_steps(
        results: Sequence[tuple[Any, float, bool, bool, dict[str, Any]]],
    ) -> tuple[list[Any], list[float], list[bool], list[bool], list[dict[str, Any]]]:
        obs_list: list[Any] = []
        rewards: list[float] = []
        terminations: list[bool] = []
        truncations: list[bool] = []
        infos: list[dict[str, Any]] = []
        for obs, reward, terminated, truncated, info in results:
            obs_list.append(obs)
            rewards.append(reward)
            terminations.append(terminated)
            truncations.append(truncated)
            infos.append(info)
        return obs_list, rewards, terminations, truncations, infos

    async def _finish_async_chunk_step(
        self,
        first_awaitable: Awaitable[tuple[Any, float, bool, bool, dict[str, Any]]],
        remaining: Sequence[Any],
    ) -> tuple[list[Any], list[float], list[bool], list[bool], list[dict[str, Any]]]:
        first = await first_awaitable
        results: list[tuple[Any, float, bool, bool, dict[str, Any]]] = [first]
        if first[2] or first[3]:
            return self._pack_chunk_steps(results)
        for action in remaining:
            res = self.step(action)
            step_out = await res if inspect.isawaitable(res) else res
            results.append(step_out)
            if step_out[2] or step_out[3]:
                break
        return self._pack_chunk_steps(results)

    def list_tools(
        self,
    ) -> Sequence[ToolSpec] | Awaitable[Sequence[ToolSpec]]:
        """Return MCP / agent-callable tools exposed by this environment instance.

        Defaults to static ``@tool`` methods declared on this class. Override
        alongside :meth:`call_tool` to expose dynamic or externally composed tools.
        """
        from .agent_env import ToolSpec

        return ToolSpec.collect(self)

    def call_tool(
        self, name: str, arguments: Mapping[str, Any] | str | None = None
    ) -> Any:
        """Invoke a tool exposed by this environment instance.

        Defaults to validating ``arguments`` and calling the matching ``@tool``
        method. Override alongside :meth:`list_tools` for dynamic tool dispatch.
        """
        from .agent_env import ToolArgumentError, ToolSpec

        kwargs = ToolSpec.normalize_arguments(arguments, tool_name=name)
        specs = {spec.name: spec for spec in ToolSpec.collect(self)}
        spec = specs.get(name)
        if spec is None or spec.method_name is None:
            raise ToolArgumentError(
                f"Unknown tool {name!r} on {type(self).__name__}; "
                f"available tools: {sorted(specs)}."
            )
        spec.validate_arguments(kwargs)
        return getattr(self, spec.method_name)(**kwargs)

    @local_only
    def on_release(self) -> None | Awaitable[None]:
        """Clean up active episode state when an allocation ends on a warm instance.

        Invoked by :class:`EnvServer` outside the pool lock when an allocation
        is released, expired, or cancelled while the hosted instance stays warm
        across episodes (i.e. :meth:`close` is not called). May be overridden
        as either a regular function or an ``async def`` coroutine.
        """
        return None

    @classmethod
    @local_only
    def static_spec(cls, cfg: Any = None) -> dict[str, Any]:
        """Return pre-instantiation metadata advertised on ``GET /health``."""
        del cfg
        return {}

    @staticmethod
    def _lookup_sandbox_caps(
        role: str,
        sb: Sandbox,
        caps_map: Mapping[str, SandboxCapabilities] | None,
    ) -> SandboxCapabilities:
        """Resolve cached capabilities for ``role`` or fall back to ``type(sb).probe()``."""
        if caps_map is not None:
            if role in caps_map:
                return caps_map[role]
            if len(caps_map) == 1:
                return next(iter(caps_map.values()))
        return type(sb).probe()

    @classmethod
    @local_only
    def resolve_sandboxes(
        cls,
        sandboxes: Mapping[str, Sandbox] | None,
        caps_map: Mapping[str, SandboxCapabilities] | None = None,
        *,
        env_name: str | None = None,
    ) -> tuple[dict[str, Sandbox], SandboxMode]:
        """Validate ``sandboxes`` against this class's contract and return ``(normalized, mode)``."""
        label = env_name or cls.__name__
        normalized = dict(sandboxes) if sandboxes else {}
        if len(normalized) > 1:
            raise ValueError(
                f"Environment {label!r} does not accept multiple sandboxes "
                f"({sorted(normalized)}); declare required_sandboxes or "
                "sandbox_mode=SandboxMode.INJECT on AgentEnv for multi-sandbox tasks."
            )
        if cls.sandbox_mode is SandboxMode.NONE:
            if normalized:
                sole_sb = next(iter(normalized.values()))
                raise ValueError(
                    f"Environment {label!r} declares sandbox_mode=SandboxMode.NONE "
                    f"and cannot be paired with sandbox {sole_sb.sandbox_name!r}."
                )
            return {}, SandboxMode.NONE

        if not normalized:
            return {}, SandboxMode.NONE

        role, sole_sb = next(iter(normalized.items()))
        resolved_caps = cls._lookup_sandbox_caps(role, sole_sb, caps_map)
        if not resolved_caps.supports_env_host:
            raise ValueError(
                f"Environment {label!r} uses hosted mode, and sandbox "
                f"{sole_sb.sandbox_name!r} does not support host_env() "
                "(supports_env_host=False). Declare required_sandboxes or "
                "sandbox_mode=SandboxMode.INJECT on AgentEnv (or subclass "
                "SandboxedEnv) for injected mode, or use ProcessSandbox (type: process)."
            )
        return normalized, SandboxMode.HOST

    @classmethod
    @local_only
    def sandbox_init_kwargs(
        cls, sandboxes: Mapping[str, Sandbox] | None
    ) -> dict[str, Any]:
        """Return constructor kwargs injecting bound sandboxes into this class."""
        del sandboxes
        return {}

    def close(self) -> None | Awaitable[None]:
        """Release any resources owned by this environment instance."""
        return None


class SandboxedEnv(Env):
    """Environment executing actions inside an injected :class:`Sandbox`.

    :class:`EnvMeta` binds :attr:`sandbox` before ``__init__`` runs, so
    subclasses access ``self.sandbox`` directly without declaring or validating
    a ``sandbox`` constructor parameter.
    """

    sandbox_mode: ClassVar[SandboxMode] = SandboxMode.INJECT
    _sandbox_init_param: ClassVar[str | None] = "sandbox"

    @classmethod
    def _bind_sandboxes(cls, kwargs: dict[str, Any]) -> dict[str, Sandbox]:
        if kwargs.pop("sandboxes", None) is not None:
            raise TypeError(
                f"{cls.__name__} accepts a single sandbox=... argument, not "
                "sandboxes=...; subclass AgentEnv for multi-sandbox environments."
            )
        sandbox = kwargs.pop("sandbox", None)
        if sandbox is None:
            raise TypeError(
                f"{cls.__name__} requires a Sandbox instance (pass sandbox=...)."
            )
        from .sandbox.base import Sandbox

        if not isinstance(sandbox, Sandbox):
            raise TypeError(
                f"Expected Sandbox instance for {cls.__name__}, "
                f"got {type(sandbox).__name__}."
            )
        return {"default": sandbox}

    @classmethod
    @local_only
    def resolve_sandboxes(
        cls,
        sandboxes: Mapping[str, Sandbox] | None,
        caps_map: Mapping[str, SandboxCapabilities] | None = None,
        *,
        env_name: str | None = None,
    ) -> tuple[dict[str, Sandbox], SandboxMode]:
        label = env_name or cls.__name__
        normalized = dict(sandboxes) if sandboxes else {}
        if not normalized:
            raise ValueError(
                f"Environment {label!r} subclasses SandboxedEnv and requires an "
                "injected sandbox; pass sandbox=... (e.g. LocalSandbox() or NonoSandbox())."
            )
        if len(normalized) > 1:
            raise ValueError(
                f"Environment {label!r} subclasses SandboxedEnv and accepts only one "
                f"sandbox (got {sorted(normalized)}); subclass AgentEnv for multiple sandboxes."
            )
        role, sole_sb = next(iter(normalized.items()))
        resolved_caps = cls._lookup_sandbox_caps(role, sole_sb, caps_map)
        if not resolved_caps.supports_exec:
            raise ValueError(
                f"Environment {label!r} requires an exec-capable sandbox "
                f"(injected mode), but sandbox {sole_sb.sandbox_name!r} does not "
                "support command/file execution (supports_exec=False)."
            )
        return normalized, SandboxMode.INJECT

    @classmethod
    @local_only
    def sandbox_init_kwargs(
        cls, sandboxes: Mapping[str, Sandbox] | None
    ) -> dict[str, Any]:
        """Pass the sole sandbox as ``sandbox=...`` when constructing ``SandboxedEnv``."""
        if not sandboxes:
            return {}
        return {"sandbox": next(iter(sandboxes.values()))}

    @property
    def sandbox(self) -> Sandbox:
        """Active sandbox bound to this environment instance."""
        if not self._sandboxes:
            raise RuntimeError(
                f"{type(self).__name__}.sandbox is not initialized; "
                "pass sandbox=... when constructing this environment."
            )
        return next(iter(self._sandboxes.values()))
