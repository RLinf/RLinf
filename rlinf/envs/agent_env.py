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

"""Agent environment base class (:class:`AgentEnv`) and ``@tool`` metadata."""

from __future__ import annotations

import functools
import inspect
import sys
import types
import typing
from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import (
    Any,
    ClassVar,
    Literal,
    TypeVar,
    Union,
    get_args,
    get_origin,
    get_type_hints,
    overload,
)

from .env import Env, EvalResult, SandboxMode, local_only
from .manifest import EnvManifest
from .mcp import MCPInvalidParamsError
from .sandbox.base import Sandbox, SandboxCapabilities

_ToolTargetT = TypeVar("_ToolTargetT")


@dataclass(frozen=True)
class ToolSpec:
    """Typed descriptor and schema builder for ``@tool``-decorated :class:`AgentEnv` methods."""

    TOOL_ATTR: ClassVar[str] = "_rlinf_tool_meta"
    _BASE_TYPING_NS: ClassVar[dict[str, Any]] = {
        "Any": Any,
        "Literal": Literal,
        "Mapping": Mapping,
        "Optional": typing.Optional,
        "Sequence": Sequence,
        "Union": Union,
    }

    name: str
    description: str
    input_schema: dict[str, Any]
    method_name: str | None = None
    annotations: dict[str, Any] | None = None
    output_schema: dict[str, Any] | None = None
    _bound_signature: inspect.Signature | None = field(
        default=None, repr=False, compare=False
    )

    def __getstate__(self) -> dict[str, Any]:
        """Drop ``_bound_signature`` when pickling across ``ProcessEnv`` IPC."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
            "method_name": self.method_name,
            "annotations": self.annotations,
            "output_schema": self.output_schema,
        }

    def __setstate__(self, state: Mapping[str, Any]) -> None:
        object.__setattr__(self, "name", state["name"])
        object.__setattr__(self, "description", state["description"])
        object.__setattr__(self, "input_schema", state["input_schema"])
        object.__setattr__(self, "method_name", state.get("method_name"))
        object.__setattr__(self, "annotations", state.get("annotations"))
        object.__setattr__(self, "output_schema", state.get("output_schema"))
        object.__setattr__(self, "_bound_signature", None)

    def to_mcp_dict(self) -> dict[str, Any]:
        """Serialize as an MCP ``tools/list`` entry."""
        out: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "inputSchema": dict(self.input_schema),
        }
        if self.annotations is not None:
            out["annotations"] = dict(self.annotations)
        if self.output_schema is not None:
            out["outputSchema"] = dict(self.output_schema)
        return out

    @classmethod
    def from_mcp_dict(cls, data: Mapping[str, Any]) -> ToolSpec:
        """Construct a :class:`ToolSpec` from an MCP ``tools/list`` entry."""
        raw_schema = data.get("inputSchema")
        raw_ann = data.get("annotations")
        raw_out = data.get("outputSchema")
        return cls(
            name=str(data["name"]),
            description=str(data.get("description") or ""),
            input_schema=(
                dict(raw_schema)
                if isinstance(raw_schema, Mapping)
                else {"type": "object", "properties": {}}
            ),
            annotations=dict(raw_ann) if isinstance(raw_ann, Mapping) else None,
            output_schema=dict(raw_out) if isinstance(raw_out, Mapping) else None,
        )

    def validate_arguments(self, arguments: Mapping[str, Any]) -> None:
        """Validate keyword ``arguments`` against the cached tool signature."""
        if self._bound_signature is None:
            return
        try:
            self._bound_signature.bind(**arguments)
        except TypeError as exc:
            raise MCPInvalidParamsError(
                f"Invalid arguments for tool {self.name!r}: {exc}"
            ) from None

    @classmethod
    def mark(
        cls,
        target: _ToolTargetT,
        *,
        name: str | None = None,
        description: str | None = None,
        annotations: Mapping[str, Any] | None = None,
        output_schema: Mapping[str, Any] | None = None,
    ) -> _ToolTargetT:
        """Attach ``@tool`` metadata to a method, ``staticmethod``, or ``classmethod``."""
        raw: Any = target
        inner: Any = (
            raw.__func__ if isinstance(raw, (staticmethod, classmethod)) else raw
        )
        if not inspect.isfunction(inner):
            raise TypeError(
                f"@tool expects a Python function or method, got {target!r}."
            )
        if inner.__dict__.get("_rlinf_local_only"):
            raise ValueError(
                f"Method {inner.__name__!r} cannot combine @tool with @local_only."
            )
        tool_name = (name or inner.__name__).strip()
        if not tool_name:
            raise ValueError("@tool target must have a non-empty name.")
        if description is not None:
            tool_desc = str(description).strip()
        else:
            doc = inspect.getdoc(inner) or ""
            tool_desc = doc.splitlines()[0].strip() if doc else ""
        tool_annotations = dict(annotations) if annotations is not None else None
        tool_output_schema = dict(output_schema) if output_schema is not None else None
        setattr(
            inner,
            cls.TOOL_ATTR,
            (tool_name, tool_desc, tool_annotations, tool_output_schema),
        )
        return target

    @classmethod
    def from_method(
        cls,
        fn: Callable[..., Any],
        *,
        method_name: str,
        is_staticmethod: bool = False,
    ) -> ToolSpec:
        """Build a :class:`ToolSpec` and JSON Schema from a ``@tool``-decorated method."""
        if not inspect.isfunction(fn):
            raise TypeError(
                f"Expected Python function for tool {method_name!r}, got {fn!r}."
            )
        meta = fn.__dict__.get(cls.TOOL_ATTR)
        if meta is None:
            raise ValueError(f"Method {method_name!r} is not decorated with @tool.")
        if fn.__dict__.get("_rlinf_local_only"):
            raise ValueError(
                f"Method {method_name!r} cannot combine @tool with @local_only."
            )
        tool_name, tool_desc, tool_annotations, tool_output_schema = meta
        sig = inspect.signature(fn)
        hints = cls._resolve_param_hints(fn)

        properties: dict[str, Any] = {}
        required: list[str] = []
        params = list(sig.parameters.values())
        if not is_staticmethod and params:
            params = params[1:]
        has_var_kw = False
        for param in params:
            if param.kind is inspect.Parameter.POSITIONAL_ONLY:
                raise TypeError(
                    f"@tool method {method_name!r} parameter {param.name!r} cannot be "
                    "positional-only; MCP tools are invoked with keyword arguments."
                )
            if param.kind is inspect.Parameter.VAR_POSITIONAL:
                continue
            if param.kind is inspect.Parameter.VAR_KEYWORD:
                has_var_kw = True
                continue
            ann = hints.get(param.name, param.annotation)
            prop_schema = cls._annotation_to_json_schema(ann)
            if param.default is not inspect.Parameter.empty:
                if (
                    isinstance(param.default, (str, int, float, bool))
                    or param.default is None
                ):
                    prop_schema = {**prop_schema, "default": param.default}
            else:
                required.append(param.name)
            properties[param.name] = prop_schema

        input_schema: dict[str, Any] = {
            "type": "object",
            "properties": properties,
        }
        if not has_var_kw:
            input_schema["additionalProperties"] = False
        if required:
            input_schema["required"] = required
        return cls(
            name=tool_name,
            description=tool_desc,
            input_schema=input_schema,
            method_name=method_name,
            annotations=tool_annotations,
            output_schema=tool_output_schema,
            _bound_signature=inspect.Signature(params),
        )

    @classmethod
    def collect(
        cls,
        env_or_cls: Env | type[Env] | object,
        *,
        layers: Sequence[object] | None = None,
    ) -> tuple[ToolSpec, ...]:
        """Discover all ``@tool``-decorated methods on an env class, instance, or wrapper chain."""
        targets = tuple(layers) if layers else (env_or_cls,)
        classes = tuple(t if isinstance(t, type) else type(t) for t in targets)
        return cls._collect_for_classes(classes)

    @staticmethod
    @functools.lru_cache(maxsize=256)
    def _collect_for_classes(classes: tuple[type, ...]) -> tuple[ToolSpec, ...]:
        seen_methods: set[str] = set()
        seen_tool_names: dict[str, str] = {}
        specs: list[ToolSpec] = []
        for target_cls in classes:
            for cls in target_cls.__mro__:
                if cls is object:
                    continue
                for attr_name, raw_attr in cls.__dict__.items():
                    if attr_name in seen_methods:
                        continue
                    seen_methods.add(attr_name)
                    is_static = isinstance(raw_attr, staticmethod)
                    fn = (
                        raw_attr.__func__
                        if isinstance(raw_attr, (staticmethod, classmethod))
                        else raw_attr
                    )
                    if not inspect.isfunction(fn):
                        continue
                    if ToolSpec.TOOL_ATTR not in fn.__dict__:
                        continue
                    spec = ToolSpec.from_method(
                        fn, method_name=attr_name, is_staticmethod=is_static
                    )
                    if spec.name in seen_tool_names:
                        raise ValueError(
                            f"Duplicate @tool name {spec.name!r} declared on methods "
                            f"{seen_tool_names[spec.name]!r} and {attr_name!r}."
                        )
                    seen_tool_names[spec.name] = attr_name
                    specs.append(spec)
        return tuple(specs)

    @classmethod
    def _annotation_to_json_schema(cls, annotation: Any) -> dict[str, Any]:
        """Convert a Python type annotation into a minimal JSON Schema fragment."""
        if annotation is inspect.Parameter.empty or annotation is Any:
            return {}
        if annotation is str:
            return {"type": "string"}
        if annotation is bool:
            return {"type": "boolean"}
        if annotation is int:
            return {"type": "integer"}
        if annotation is float:
            return {"type": "number"}
        if annotation is type(None):
            return {"type": "null"}

        origin = get_origin(annotation)
        args = get_args(annotation)

        if origin is Literal:
            values = list(args)
            schema: dict[str, Any] = {"enum": values}
            types_found = {type(v) for v in values}
            if len(types_found) == 1:
                base = cls._annotation_to_json_schema(next(iter(types_found)))
                if "type" in base:
                    schema["type"] = base["type"]
            return schema

        if origin in (Union, types.UnionType):
            non_none = [arg for arg in args if arg is not type(None)]
            if len(non_none) == 1 and len(args) == 2:
                inner = cls._annotation_to_json_schema(non_none[0])
                if "type" in inner and "enum" not in inner:
                    return {**inner, "type": [inner["type"], "null"]}
                return {"anyOf": [inner, {"type": "null"}]}
            return {"anyOf": [cls._annotation_to_json_schema(arg) for arg in args]}

        if origin in (list, tuple, set, frozenset, Sequence):
            item_schema = cls._annotation_to_json_schema(args[0]) if args else {}
            return {"type": "array", "items": item_schema}

        if origin in (dict, Mapping):
            val_schema = (
                cls._annotation_to_json_schema(args[1]) if len(args) >= 2 else {}
            )
            return (
                {"type": "object", "additionalProperties": val_schema}
                if val_schema
                else {"type": "object"}
            )

        return {}

    @classmethod
    def _resolve_param_hints(cls, fn: types.FunctionType) -> dict[str, Any]:
        """Resolve parameter type hints, tolerating TYPE_CHECKING-only return hints."""
        mod = sys.modules.get(fn.__module__)
        globalns = dict(cls._BASE_TYPING_NS)
        if mod is not None:
            globalns.update(vars(mod))
        try:
            return get_type_hints(fn, globalns=globalns)
        except (NameError, TypeError, AttributeError, SyntaxError):
            pass
        resolved: dict[str, Any] = {}
        for key, val in fn.__annotations__.items():
            if key == "return":
                continue
            if not isinstance(val, str):
                resolved[key] = val
                continue
            try:
                stub = types.SimpleNamespace(__annotations__={key: val})
                resolved[key] = get_type_hints(stub, globalns=globalns)[key]
            except (NameError, TypeError, AttributeError, SyntaxError):
                resolved[key] = val
        return resolved


@overload
def tool(fn: _ToolTargetT) -> _ToolTargetT: ...


@overload
def tool(
    fn: None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    annotations: Mapping[str, Any] | None = None,
    output_schema: Mapping[str, Any] | None = None,
) -> Callable[[_ToolTargetT], _ToolTargetT]: ...


def tool(
    fn: _ToolTargetT | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    annotations: Mapping[str, Any] | None = None,
    output_schema: Mapping[str, Any] | None = None,
) -> _ToolTargetT | Callable[[_ToolTargetT], _ToolTargetT]:
    """Mark an :class:`Env` or :class:`AgentEnv` method as an MCP / agent-callable tool.

    Works both bare (``@tool``) and parameterized (``@tool(name=..., description=...)``),
    supports optional MCP ``annotations`` and ``output_schema``, and composes with
    ``@staticmethod`` and ``@classmethod`` in either decorator order.
    """
    if fn is not None:
        return ToolSpec.mark(
            fn,
            name=name,
            description=description,
            annotations=annotations,
            output_schema=output_schema,
        )

    def _decorate(target: _ToolTargetT) -> _ToolTargetT:
        return ToolSpec.mark(
            target,
            name=name,
            description=description,
            annotations=annotations,
            output_schema=output_schema,
        )

    return _decorate


class AgentEnv(Env):
    """Async agent environment backed by one or more named :class:`Sandbox` instances.

    :class:`EnvMeta` injects :attr:`sandboxes` before ``__init__`` runs, so
    subclasses never declare ``sandbox`` or ``sandboxes`` in ``__init__``.
    Single-sandbox and multi-sandbox tasks share the same ``self.sandboxes``
    mapping contract; declare :attr:`required_sandboxes` to enforce role names.
    """

    sandbox_mode: ClassVar[SandboxMode] = SandboxMode.INJECT
    _sandbox_init_param: ClassVar[str | None] = "sandboxes"
    required_sandboxes: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def _bind_sandboxes(cls, kwargs: dict[str, Any]) -> dict[str, Sandbox]:
        if kwargs.pop("sandbox", None) is not None:
            roles_hint = (
                f" (required roles: {list(cls.required_sandboxes)})"
                if cls.required_sandboxes
                else ""
            )
            raise TypeError(
                f"{cls.__name__} accepts sandboxes={{role: Sandbox, ...}}{roles_hint}, "
                "not sandbox=..."
            )
        sandboxes = kwargs.pop("sandboxes", None)
        if not isinstance(sandboxes, Mapping) or not sandboxes:
            raise TypeError(
                f"{cls.__name__} requires a non-empty sandboxes mapping "
                f"(pass sandboxes={{...}}), got {sandboxes!r}."
            )
        validated: dict[str, Sandbox] = {}
        for role, sb in sandboxes.items():
            if not isinstance(role, str) or not role.strip():
                raise TypeError(
                    f"Expected non-empty string sandbox role name for "
                    f"{cls.__name__}, got {role!r}."
                )
            role_name = role.strip()
            EnvManifest.validate_safe_name(
                role_name, field_name=f"{cls.__name__} sandbox role"
            )
            if not isinstance(sb, Sandbox):
                raise TypeError(
                    f"Expected Sandbox instance for {cls.__name__} role "
                    f"{role_name!r}, got {type(sb).__name__}."
                )
            validated[role_name] = sb
        missing = [role for role in cls.required_sandboxes if role not in validated]
        if missing:
            raise TypeError(
                f"{cls.__name__} missing required sandbox roles {missing}; "
                f"got {sorted(validated)}."
            )
        return validated

    @classmethod
    @local_only
    def resolve_sandboxes(
        cls,
        sandboxes: Mapping[str, Sandbox] | None,
        caps_map: Mapping[str, SandboxCapabilities] | None = None,
        *,
        env_name: str | None = None,
    ) -> tuple[dict[str, Sandbox], SandboxMode]:
        """Normalize roles and validate every bound sandbox supports command execution."""
        label = env_name or cls.__name__
        if not sandboxes:
            raise ValueError(
                f"Environment {label!r} subclasses AgentEnv and requires at least one "
                "injected sandbox; pass sandbox=..."
            )
        normalized = dict(sandboxes)
        if (
            len(normalized) == 1
            and "default" in normalized
            and len(cls.required_sandboxes) == 1
        ):
            normalized = {cls.required_sandboxes[0]: normalized["default"]}
        else:
            missing = [
                role for role in cls.required_sandboxes if role not in normalized
            ]
            if missing:
                raise ValueError(
                    f"Environment {label!r} requires sandbox roles {missing}; "
                    f"configured roles: {sorted(normalized)}."
                )

        for role, sb in normalized.items():
            resolved_caps = cls._lookup_sandbox_caps(role, sb, caps_map)
            if not resolved_caps.supports_exec:
                raise ValueError(
                    f"Environment {label!r} role {role!r} requires an exec-capable "
                    f"sandbox (injected mode), but sandbox {sb.sandbox_name!r} "
                    "does not support command/file execution (supports_exec=False)."
                )
        return normalized, SandboxMode.INJECT

    @classmethod
    @local_only
    def sandbox_init_kwargs(
        cls, sandboxes: Mapping[str, Sandbox] | None
    ) -> dict[str, Any]:
        """Pass the sandbox mapping as ``sandboxes=...`` when constructing ``AgentEnv``."""
        return {"sandboxes": dict(sandboxes)} if sandboxes else {}

    @property
    def sandboxes(self) -> Mapping[str, Sandbox]:
        """Read-only mapping of ``{role_name: Sandbox}`` bound to this instance."""
        if not self._sandboxes:
            raise RuntimeError(
                f"{type(self).__name__}.sandboxes is not initialized; "
                "pass sandboxes={...} when constructing this environment."
            )
        return types.MappingProxyType(self._sandboxes)

    @property
    def endpoints(self) -> dict[str, dict[str, str]]:
        """Published ``{role_name: {port_name: host:port}}`` map across sandboxes."""
        return {name: dict(sb.endpoints) for name, sb in self.sandboxes.items()}

    @local_only
    @abstractmethod
    async def setup(self, sample: dict[str, Any]) -> Any:
        """Initialize sandbox state for ``sample`` and return the task instruction."""

    @abstractmethod
    async def evaluate(
        self, sample: dict[str, Any] | None = None
    ) -> float | EvalResult:
        """Grade the current sandbox state and return a scalar reward or :class:`EvalResult`."""

    async def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Reset all bound sandboxes, call :meth:`setup`, and return ``(instruction, info)``."""
        del seed
        sample = dict(options) if isinstance(options, Mapping) else {}
        for name in sorted(self.sandboxes):
            await self.sandboxes[name].reset()
        instruction = await self.setup(sample)
        return instruction, {"endpoints": self.endpoints}

    async def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Execute a structured ``@tool`` or shell command action."""
        if isinstance(action, Mapping) and "tool" in action:
            tool_name = str(action["tool"])
            raw_args = action.get("arguments")
            if raw_args is None:
                kwargs: dict[str, Any] = {}
            elif isinstance(raw_args, Mapping):
                kwargs = dict(raw_args)
            else:
                raise ValueError(
                    f"Expected mapping for action['arguments'], got {raw_args!r}."
                )
            res = self.call_tool(tool_name, kwargs)
            if inspect.isawaitable(res):
                res = await res
            return res, 0.0, False, False, {"tool": tool_name}

        if isinstance(action, Mapping) and "command" in action:
            role = action.get("sandbox")
            target = self._pick_step_sandbox(str(role) if role is not None else None)
            raw_timeout = action.get("timeout_s")
            raw_env = action.get("env")
            exec_res = await target.exec(
                action["command"],
                timeout_s=float(raw_timeout) if raw_timeout is not None else None,
                cwd=str(action["cwd"]) if action.get("cwd") is not None else None,
                env=dict(raw_env) if isinstance(raw_env, Mapping) else None,
            )
            return exec_res.stdout, 0.0, False, exec_res.timed_out, exec_res.to_dict()

        if isinstance(action, (str, list, tuple)):
            exec_res = await self._pick_step_sandbox(None).exec(action)
            return exec_res.stdout, 0.0, False, exec_res.timed_out, exec_res.to_dict()

        raise ValueError(
            f"{type(self).__name__}.step() expects a command string/argv, "
            "{{'command': ...}}, or {{'tool': ..., 'arguments': {{...}}}}, "
            f"got {action!r}."
        )

    def _pick_step_sandbox(self, role: str | None) -> Sandbox:
        sbs = self.sandboxes
        if role is not None:
            if role not in sbs:
                raise KeyError(
                    f"Unknown sandbox role {role!r} on {type(self).__name__}; "
                    f"available roles: {sorted(sbs)}."
                )
            return sbs[role]
        if len(sbs) == 1:
            return next(iter(sbs.values()))
        raise ValueError(
            f"{type(self).__name__} has multiple sandboxes ({sorted(sbs)}); "
            "pass 'sandbox': '<role_name>' in the action."
        )


__all__ = [
    "AgentEnv",
    "ToolSpec",
    "tool",
]
