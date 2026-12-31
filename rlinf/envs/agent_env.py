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

"""Agent environment base class (:class:`AgentEnv`), ``@tool`` metadata, and :class:`ToolResult`."""

from __future__ import annotations

import base64
import functools
import inspect
import json
import re
import sys
import types
import typing
from abc import abstractmethod
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import InitVar, dataclass
from typing import (
    Annotated,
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
from .sandbox.base import Sandbox, SandboxCapabilities

_ToolTargetT = TypeVar("_ToolTargetT")

_DOC_SECTION_RE = re.compile(
    r"^(Args|Arguments|Parameters|Params|Returns|Return|Yields|Raises|Note|Notes|Example|Examples)\s*:\s*$"
)
_DOC_ARG_RE = re.compile(
    r"^(\*{0,2}[A-Za-z_][A-Za-z0-9_]*)(?:\s*\([^)]*\))?\s*:\s*(.*)$"
)


class ToolArgumentError(ValueError):
    """Raised when a tool name is unknown or tool arguments fail validation."""


@dataclass(frozen=True)
class ToolResult:
    """Structured tool return value supporting text, raw-byte images, and optional RL step metadata."""

    content: tuple[dict[str, Any], ...] = ()
    structured_content: dict[str, Any] | None = None
    is_error: bool = False
    reward: float | None = None
    terminated: bool = False
    truncated: bool = False
    info: dict[str, Any] | None = None

    @staticmethod
    def _normalize_image_data(
        data: bytes | bytearray | memoryview | str,
    ) -> bytes | str:
        """Keep raw image bytes unencoded on binary paths; preserve existing base64 strings."""
        if isinstance(data, (bytes, bytearray, memoryview)):
            return bytes(data)
        return data

    @staticmethod
    def _encode_block_base64(block: Mapping[str, Any]) -> dict[str, Any]:
        """Return a shallow copy of ``block`` with any raw-byte image encoded as base64 ASCII."""
        out = dict(block)
        if out.get("type") == "image":
            raw = out.get("data")
            if isinstance(raw, (bytes, bytearray, memoryview)):
                out["data"] = base64.b64encode(bytes(raw)).decode("ascii")
        return out

    @classmethod
    def text(
        cls,
        text: str,
        *,
        structured_content: Mapping[str, Any] | None = None,
        is_error: bool = False,
        reward: float | None = None,
        terminated: bool = False,
        truncated: bool = False,
        info: Mapping[str, Any] | None = None,
    ) -> ToolResult:
        """Create a text-only tool result."""
        return cls(
            content=({"type": "text", "text": text},),
            structured_content=(
                dict(structured_content) if structured_content is not None else None
            ),
            is_error=is_error,
            reward=None if reward is None else float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            info=dict(info) if info is not None else None,
        )

    @classmethod
    def image(
        cls,
        data: bytes | bytearray | memoryview | str,
        *,
        mime_type: str = "image/png",
        text: str | None = None,
        structured_content: Mapping[str, Any] | None = None,
        is_error: bool = False,
        reward: float | None = None,
        terminated: bool = False,
        truncated: bool = False,
        info: Mapping[str, Any] | None = None,
    ) -> ToolResult:
        """Create a multimodal tool result carrying a single image (raw bytes kept until JSON/MCP encoding)."""
        return cls.images(
            (data,),
            mime_type=mime_type,
            text=text,
            structured_content=structured_content,
            is_error=is_error,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info=info,
        )

    @classmethod
    def images(
        cls,
        images: Sequence[bytes | bytearray | memoryview | str],
        *,
        mime_type: str | Sequence[str] = "image/png",
        text: str | None = None,
        structured_content: Mapping[str, Any] | None = None,
        is_error: bool = False,
        reward: float | None = None,
        terminated: bool = False,
        truncated: bool = False,
        info: Mapping[str, Any] | None = None,
    ) -> ToolResult:
        """Create a multimodal tool result carrying one or more image blocks without eager base64 encoding."""
        if isinstance(images, (str, bytes, bytearray, memoryview)):
            raise TypeError(
                "ToolResult.images() expects a sequence of images, not a single "
                f"{type(images).__name__}; use ToolResult.image() instead."
            )
        if isinstance(mime_type, str):
            mimes = [mime_type] * len(images)
        else:
            mimes = [str(m) for m in mime_type]
            if len(mimes) != len(images):
                raise ValueError(
                    f"Expected mime_type sequence of length {len(images)}, got {len(mimes)}."
                )
        blocks: list[dict[str, Any]] = []
        if text is not None:
            blocks.append({"type": "text", "text": text})
        for raw, mime in zip(images, mimes, strict=True):
            blocks.append(
                {
                    "type": "image",
                    "data": cls._normalize_image_data(raw),
                    "mimeType": mime,
                }
            )
        return cls(
            content=tuple(blocks),
            structured_content=(
                dict(structured_content) if structured_content is not None else None
            ),
            is_error=is_error,
            reward=None if reward is None else float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            info=dict(info) if info is not None else None,
        )

    @classmethod
    def from_value(cls, value: Any, *, is_error: bool = False) -> ToolResult:
        """Normalize any Python tool return value into a :class:`ToolResult`."""
        if isinstance(value, cls):
            if is_error and not value.is_error:
                return cls(
                    content=value.content,
                    structured_content=value.structured_content,
                    is_error=True,
                    reward=value.reward,
                    terminated=value.terminated,
                    truncated=value.truncated,
                    info=value.info,
                )
            return value
        if value is None:
            formatted = ""
        elif isinstance(value, str):
            formatted = value
        elif isinstance(value, (bytes, bytearray, memoryview)):
            formatted = bytes(value).decode("utf-8", errors="replace")
        else:
            try:
                formatted = json.dumps(value, ensure_ascii=False)
            except TypeError:
                formatted = str(value)
        return cls.text(formatted, is_error=is_error)

    def raw_images(self) -> list[bytes]:
        """Extract all image blocks as raw ``bytes`` (for multimodal TITO / ``SessionServer``)."""
        out: list[bytes] = []
        for block in self.content:
            if block.get("type") != "image":
                continue
            raw = block.get("data")
            if isinstance(raw, (bytes, bytearray, memoryview)):
                out.append(bytes(raw))
            elif isinstance(raw, str):
                out.append(base64.b64decode(raw))
        return out

    def to_text(self) -> str:
        """Extract plain text content from text blocks (or serialized ``structured_content``)."""
        texts = [
            str(block.get("text", ""))
            for block in self.content
            if block.get("type") == "text"
        ]
        if texts:
            return "\n".join(texts)
        if self.structured_content is not None:
            return json.dumps(self.structured_content, ensure_ascii=False)
        return ""

    def to_message(
        self,
        *,
        tool_call_id: str | None = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        """Convert to a chat ``{"role": "tool", ...}`` message for LLMs / ``apply_chat_template``."""
        has_non_text = any(block.get("type") != "text" for block in self.content)
        if not has_non_text:
            content: Any = self.to_text()
        else:
            parts: list[dict[str, Any]] = []
            for block in self.content:
                btype = block.get("type")
                if btype == "text":
                    parts.append({"type": "text", "text": str(block.get("text", ""))})
                elif btype == "image":
                    encoded_block = self._encode_block_base64(block)
                    mime = str(encoded_block.get("mimeType") or "image/png")
                    data = str(encoded_block.get("data") or "")
                    parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{data}"},
                        }
                    )
                else:
                    parts.append(dict(block))
            content = parts
        msg: dict[str, Any] = {"role": "tool", "content": content}
        if tool_call_id is not None:
            msg["tool_call_id"] = tool_call_id
        if name is not None:
            msg["name"] = name
        return msg

    def to_dict(self) -> dict[str, Any]:
        """Serialize losslessly (preserving raw ``bytes`` image blocks for binary transports)."""
        out: dict[str, Any] = {
            "content": [dict(block) for block in self.content],
            "is_error": bool(self.is_error),
        }
        if self.structured_content is not None:
            out["structured_content"] = dict(self.structured_content)
        if self.reward is not None:
            out["reward"] = float(self.reward)
        if self.terminated:
            out["terminated"] = True
        if self.truncated:
            out["truncated"] = True
        if self.info is not None:
            out["info"] = dict(self.info)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolResult:
        """Reconstruct a :class:`ToolResult` from :meth:`to_dict` or :meth:`to_mcp_dict`."""
        raw_content = data.get("content") or ()
        raw_structured = data.get("structured_content", data.get("structuredContent"))
        raw_reward = data.get("reward")
        raw_info = data.get("info")
        return cls(
            content=tuple(dict(b) for b in raw_content if isinstance(b, Mapping)),
            structured_content=(
                dict(raw_structured) if isinstance(raw_structured, Mapping) else None
            ),
            is_error=bool(data.get("is_error", data.get("isError", False))),
            reward=None if raw_reward is None else float(raw_reward),
            terminated=bool(data.get("terminated", False)),
            truncated=bool(data.get("truncated", False)),
            info=dict(raw_info) if isinstance(raw_info, Mapping) else None,
        )

    def to_mcp_dict(self) -> dict[str, Any]:
        """Serialize as an MCP ``tools/call`` result object (encoding raw-byte images to base64)."""
        out: dict[str, Any] = {
            "content": [self._encode_block_base64(block) for block in self.content],
            "isError": bool(self.is_error),
        }
        if self.structured_content is not None:
            out["structuredContent"] = dict(self.structured_content)
        return out


@dataclass(frozen=True)
class ToolSpec:
    """Typed descriptor and schema builder for ``@tool``-decorated :class:`Env` or :class:`AgentEnv` methods."""

    TOOL_ATTR: ClassVar[str] = "_rlinf_tool_meta"
    _BASE_TYPING_NS: ClassVar[dict[str, Any]] = {
        "Annotated": Annotated,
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
    bound_signature: InitVar[inspect.Signature | None] = None

    def __post_init__(self, bound_signature: inspect.Signature | None) -> None:
        # Store outside dataclass fields so dataclasses.asdict() stays JSON-serializable.
        object.__setattr__(self, "_bound_signature", bound_signature)

    def __getstate__(self) -> dict[str, Any]:
        """Drop ``_bound_signature`` when pickling across ``ProcessEnv`` IPC."""
        state = dict(self.__dict__)
        state.pop("_bound_signature", None)
        return state

    def __setstate__(self, state: Mapping[str, Any]) -> None:
        self.__dict__.update(state)
        self.__dict__.setdefault("_bound_signature", None)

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

    def to_openai_dict(self) -> dict[str, Any]:
        """Serialize as an OpenAI / HuggingFace ``apply_chat_template(tools=...)`` entry."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": dict(self.input_schema),
            },
        }

    @classmethod
    def from_openai_dict(cls, data: Mapping[str, Any]) -> ToolSpec:
        """Construct a :class:`ToolSpec` from an OpenAI function-tool definition."""
        fn_spec = (
            data["function"]
            if data.get("type") == "function"
            and isinstance(data.get("function"), Mapping)
            else data
        )
        raw_params = fn_spec.get("parameters")
        return cls(
            name=str(fn_spec["name"]),
            description=str(fn_spec.get("description") or ""),
            input_schema=(
                dict(raw_params)
                if isinstance(raw_params, Mapping)
                else {"type": "object", "properties": {}}
            ),
        )

    @staticmethod
    def normalize_arguments(
        arguments: Mapping[str, Any] | str | None, *, tool_name: str = ""
    ) -> dict[str, Any]:
        """Normalize mapping, JSON string, or ``None`` tool arguments into a dict."""
        label = f" for tool {tool_name!r}" if tool_name else ""
        if arguments is None:
            return {}
        if isinstance(arguments, Mapping):
            return dict(arguments)
        if isinstance(arguments, str):
            text = arguments.strip()
            if not text:
                return {}
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ToolArgumentError(
                    f"Invalid JSON arguments{label}: {exc}"
                ) from None
            if not isinstance(parsed, Mapping):
                raise ToolArgumentError(
                    f"Expected JSON object arguments{label}, got {type(parsed).__name__}."
                )
            return dict(parsed)
        raise ToolArgumentError(
            f"Expected mapping or JSON string arguments{label}, got {type(arguments).__name__}."
        )

    def validate_arguments(self, arguments: Mapping[str, Any]) -> None:
        """Validate keyword ``arguments`` against the cached tool signature."""
        sig: inspect.Signature | None = self.__dict__.get("_bound_signature")
        if sig is None:
            return
        try:
            sig.bind(**arguments)
        except TypeError as exc:
            raise ToolArgumentError(
                f"Invalid arguments for tool {self.name!r}: {exc}"
            ) from None

    @staticmethod
    def _parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
        """Extract the summary text and Google-style ``Args:`` parameter descriptions."""
        if not doc:
            return "", {}
        lines = doc.splitlines()
        summary_lines: list[str] = []
        param_descs: dict[str, str] = {}
        in_args = False
        section_started = False
        args_indent: int | None = None
        current_param: str | None = None
        current_chunks: list[str] = []

        def _flush_param() -> None:
            nonlocal current_param, current_chunks
            if current_param is not None:
                text = " ".join(chunk for chunk in current_chunks if chunk).strip()
                if text:
                    param_descs[current_param] = text
            current_param = None
            current_chunks = []

        for line in lines:
            stripped = line.strip()
            m_sec = _DOC_SECTION_RE.match(stripped)
            if m_sec is not None:
                _flush_param()
                section_started = True
                in_args = m_sec.group(1) in (
                    "Args",
                    "Arguments",
                    "Parameters",
                    "Params",
                )
                args_indent = None
                continue
            if not section_started:
                summary_lines.append(line.rstrip())
                continue
            if not in_args:
                continue
            if not stripped:
                continue
            indent = len(line) - len(line.lstrip())
            if args_indent is not None and indent < args_indent:
                _flush_param()
                in_args = False
                continue
            if args_indent is None or indent == args_indent:
                m_arg = _DOC_ARG_RE.match(stripped)
                if m_arg is not None:
                    _flush_param()
                    args_indent = indent
                    current_param = m_arg.group(1).lstrip("*")
                    first = m_arg.group(2).strip()
                    current_chunks = [first] if first else []
                    continue
                if args_indent is not None:
                    _flush_param()
                    in_args = False
                    continue
            if current_param is not None:
                current_chunks.append(stripped)
        _flush_param()

        while summary_lines and not summary_lines[-1].strip():
            summary_lines.pop()
        summary = "\n".join(summary_lines).strip()
        return summary, param_descs

    @staticmethod
    def _unwrap_annotated(annotation: Any) -> tuple[Any, str | None]:
        """Unwrap ``Annotated[T, ...]`` into ``(base_type, first_str_description)``."""
        desc: str | None = None
        current = annotation
        while get_origin(current) is Annotated:
            ann_args = get_args(current)
            if not ann_args:
                break
            current = ann_args[0]
            if desc is None:
                for meta in ann_args[1:]:
                    if isinstance(meta, str) and meta.strip():
                        desc = meta.strip()
                        break
        return current, desc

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
            tool_desc, _ = cls._parse_docstring(doc)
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
        _, doc_param_descs = cls._parse_docstring(inspect.getdoc(fn) or "")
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
                    "positional-only; tools are invoked with keyword arguments."
                )
            if param.kind is inspect.Parameter.VAR_POSITIONAL:
                continue
            if param.kind is inspect.Parameter.VAR_KEYWORD:
                has_var_kw = True
                continue
            ann = hints.get(param.name, param.annotation)
            base_ann, ann_desc = cls._unwrap_annotated(ann)
            prop_schema = cls._annotation_to_json_schema(base_ann)
            param_desc = ann_desc or doc_param_descs.get(param.name)
            if param_desc:
                prop_schema = {**prop_schema, "description": param_desc}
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
            bound_signature=inspect.Signature(params),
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
        annotation, _ = cls._unwrap_annotated(annotation)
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
        if annotation in (list, tuple, set, frozenset, Sequence):
            return {"type": "array", "items": {}}
        if annotation in (dict, Mapping):
            return {"type": "object"}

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
            return get_type_hints(fn, globalns=globalns, include_extras=True)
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
                resolved[key] = get_type_hints(
                    stub, globalns=globalns, include_extras=True
                )[key]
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
    """Agent environment supporting ``setup``/``evaluate``, ``@tool`` methods, and any :class:`SandboxMode`.

    By default, ``AgentEnv`` inherits :attr:`SandboxMode.HOST` from :class:`Env`,
    so simulator- or API-backed agents work out of the box with
    :class:`ProcessSandbox` or in-process (no sandbox). Subclasses that operate
    on injected exec sandboxes declare :attr:`required_sandboxes` (e.g.
    ``("desktop",)``) or ``sandbox_mode = SandboxMode.INJECT``, and
    :class:`EnvMeta` injects :attr:`sandboxes` before ``__init__`` runs.
    ``AgentEnv`` defaults to ``max_clients = None`` so concurrent rollouts share
    each hosted instance; subclasses with per-episode mutable state or
    per-episode sandboxes declare ``max_clients = 1``.
    """

    max_clients: ClassVar[int | None] = None
    required_sandboxes: ClassVar[tuple[str, ...]] = ()
    optional_sandboxes: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def _normalize_sandbox_roles(
        cls, raw_roles: Any, *, attr_name: str
    ) -> tuple[str, ...]:
        if isinstance(raw_roles, (str, bytes)) or not isinstance(raw_roles, Sequence):
            raise TypeError(
                f"{cls.__name__}.{attr_name} must be a sequence of role name "
                f"strings (for example ('app',)), got {raw_roles!r}."
            )
        normalized: list[str] = []
        for role in raw_roles:
            if not isinstance(role, str) or not role.strip():
                raise TypeError(
                    f"{cls.__name__}.{attr_name} entries must be non-empty "
                    f"strings, got {role!r}."
                )
            role_name = role.strip()
            EnvManifest.validate_safe_name(
                role_name, field_name=f"{cls.__name__}.{attr_name} role"
            )
            normalized.append(role_name)
        return tuple(normalized)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        cls.required_sandboxes = cls._normalize_sandbox_roles(
            cls.required_sandboxes, attr_name="required_sandboxes"
        )
        cls.optional_sandboxes = cls._normalize_sandbox_roles(
            cls.optional_sandboxes, attr_name="optional_sandboxes"
        )
        overlap = sorted(set(cls.required_sandboxes) & set(cls.optional_sandboxes))
        if overlap:
            raise TypeError(
                f"{cls.__name__} cannot list sandbox roles {overlap} in both "
                "required_sandboxes and optional_sandboxes."
            )

        explicit_raw = cls.__dict__.get("sandbox_mode")
        explicit_mode: SandboxMode | None = None
        if explicit_raw is not None:
            if isinstance(explicit_raw, SandboxMode):
                explicit_mode = explicit_raw
            elif isinstance(explicit_raw, str):
                try:
                    explicit_mode = SandboxMode(explicit_raw)
                except ValueError as exc:
                    raise TypeError(
                        f"{cls.__name__}.sandbox_mode must be a SandboxMode "
                        f"({[m.value for m in SandboxMode]}), got {explicit_raw!r}."
                    ) from exc
            else:
                raise TypeError(
                    f"{cls.__name__}.sandbox_mode must be a SandboxMode, "
                    f"got {explicit_raw!r}."
                )
            cls.sandbox_mode = explicit_mode
        elif not isinstance(cls.sandbox_mode, SandboxMode):
            cls.sandbox_mode = SandboxMode(cls.sandbox_mode)

        if cls.required_sandboxes:
            if explicit_mode is not None and explicit_mode is not SandboxMode.INJECT:
                raise TypeError(
                    f"{cls.__name__} declares required_sandboxes="
                    f"{cls.required_sandboxes!r} and cannot set "
                    f"sandbox_mode={explicit_mode.value!r}; use SandboxMode.INJECT."
                )
            cls.sandbox_mode = SandboxMode.INJECT
        elif cls.optional_sandboxes:
            if explicit_mode is SandboxMode.NONE:
                raise TypeError(
                    f"{cls.__name__} declares optional_sandboxes="
                    f"{cls.optional_sandboxes!r} and cannot set "
                    "sandbox_mode='none'."
                )
        cls._sandbox_init_param = (
            "sandboxes"
            if (cls.sandbox_mode is SandboxMode.INJECT or cls.optional_sandboxes)
            else None
        )
        super().__init_subclass__(**kwargs)

    @classmethod
    def _sandbox_param_optional(cls) -> bool:
        return bool(cls.optional_sandboxes and not cls.required_sandboxes)

    @classmethod
    def _bind_sandboxes(cls, kwargs: dict[str, Any]) -> dict[str, Sandbox]:
        accepts_inject = cls.sandbox_mode is SandboxMode.INJECT or bool(
            cls.optional_sandboxes
        )
        if not accepts_inject:
            return super()._bind_sandboxes(kwargs)
        if kwargs.pop("sandbox", None) is not None:
            declared_roles = [*cls.required_sandboxes, *cls.optional_sandboxes]
            roles_hint = f" (roles: {declared_roles})" if declared_roles else ""
            raise TypeError(
                f"{cls.__name__} accepts sandboxes={{role: Sandbox, ...}}{roles_hint}, "
                "not sandbox=..."
            )
        sandboxes = kwargs.pop("sandboxes", None)
        if sandboxes is None and not cls.required_sandboxes and cls.optional_sandboxes:
            return {}
        if not isinstance(sandboxes, Mapping) or (
            not sandboxes and not cls.optional_sandboxes
        ):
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
        allowed_roles = set(cls.required_sandboxes) | set(cls.optional_sandboxes)
        if allowed_roles:
            unknown = sorted(set(validated) - allowed_roles)
            if unknown:
                raise ValueError(
                    f"{cls.__name__} got unknown sandbox role(s) {unknown}; "
                    f"allowed roles: {sorted(allowed_roles)}."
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
        """Resolve sandboxes according to this class's declared :attr:`sandbox_mode`."""
        has_optional_only = bool(cls.optional_sandboxes) and not cls.required_sandboxes
        if cls.sandbox_mode is not SandboxMode.INJECT and not has_optional_only:
            return super().resolve_sandboxes(sandboxes, caps_map, env_name=env_name)
        label = env_name or cls.__name__
        if not sandboxes:
            if has_optional_only:
                return {}, SandboxMode.NONE
            raise ValueError(
                f"Environment {label!r} uses injected mode (SandboxMode.INJECT) and "
                "requires at least one injected sandbox; pass sandbox=..."
            )
        normalized = dict(sandboxes)
        if has_optional_only and len(normalized) == 1 and "default" in normalized:
            sole_sb = normalized["default"]
            sole_caps = cls._lookup_sandbox_caps("default", sole_sb, caps_map)
            if not sole_caps.supports_exec and sole_caps.supports_env_host:
                return normalized, SandboxMode.HOST
            if len(cls.optional_sandboxes) == 1:
                normalized = {cls.optional_sandboxes[0]: sole_sb}
        elif (
            len(normalized) == 1
            and "default" in normalized
            and len(cls.required_sandboxes) == 1
            and not cls.optional_sandboxes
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

        allowed_roles = set(cls.required_sandboxes) | set(cls.optional_sandboxes)
        if allowed_roles:
            unknown = sorted(set(normalized) - allowed_roles)
            if unknown:
                raise ValueError(
                    f"Environment {label!r} got unknown sandbox role(s) {unknown}; "
                    f"allowed roles: {sorted(allowed_roles)}."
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
        """Pass the sandbox mapping as ``sandboxes=...`` for injected ``AgentEnv`` subclasses."""
        if cls.sandbox_mode is not SandboxMode.INJECT and not cls.optional_sandboxes:
            return {}
        return {"sandboxes": dict(sandboxes)} if sandboxes else {}

    @property
    def sandboxes(self) -> Mapping[str, Sandbox]:
        """Read-only mapping of ``{role_name: Sandbox}`` bound to this instance."""
        if (
            self.sandbox_mode is SandboxMode.INJECT
            and not self._sandboxes
            and not self.optional_sandboxes
        ):
            raise RuntimeError(
                f"{type(self).__name__}.sandboxes is not initialized; "
                "pass sandboxes={...} when constructing this environment."
            )
        return types.MappingProxyType(self._sandboxes)

    @property
    def endpoints(self) -> dict[str, dict[str, str]]:
        """Published ``{role_name: {port_name: host:port}}`` map across injected sandboxes."""
        return {name: dict(sb.endpoints) for name, sb in self._sandboxes.items()}

    @local_only
    @abstractmethod
    def setup(self, sample: dict[str, Any]) -> Any | Awaitable[Any]:
        """Initialize episode state for ``sample`` and return the task instruction/observation."""

    @abstractmethod
    def evaluate(
        self, sample: dict[str, Any] | None = None
    ) -> float | EvalResult | Awaitable[float | EvalResult]:
        """Grade the current episode state and return a scalar reward or :class:`EvalResult`."""

    async def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Reset any injected sandboxes, call :meth:`setup`, and return ``(instruction, info)``."""
        del seed
        sample = dict(options) if isinstance(options, Mapping) else {}
        if self.max_clients == 1:
            for name in sorted(self._sandboxes):
                await self._sandboxes[name].reset()
        instruction = self.setup(sample)
        if inspect.isawaitable(instruction):
            instruction = await instruction
        info: dict[str, Any] = {}
        if self._sandboxes:
            info["endpoints"] = self.endpoints
        return instruction, info

    async def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Execute a structured ``@tool`` or shell command action."""
        if isinstance(action, Mapping) and "tool" in action:
            tool_name = str(action["tool"])
            kwargs = ToolSpec.normalize_arguments(
                action.get("arguments"), tool_name=tool_name
            )
            res = self.call_tool(tool_name, kwargs)
            if inspect.isawaitable(res):
                res = await res
            if isinstance(res, ToolResult):
                reward = 0.0 if res.reward is None else float(res.reward)
                step_info = {"tool": tool_name, **(res.info or {})}
                return res, reward, res.terminated, res.truncated, step_info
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
        sbs = self._sandboxes
        if not sbs:
            raise RuntimeError(
                f"{type(self).__name__} has no injected sandboxes "
                f"(sandbox_mode={self.sandbox_mode.value!r}); command actions require "
                "required_sandboxes or sandbox_mode=SandboxMode.INJECT."
            )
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
    "ToolArgumentError",
    "ToolResult",
    "ToolSpec",
    "tool",
]
