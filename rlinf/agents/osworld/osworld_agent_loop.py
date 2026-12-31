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

"""OSWorld agent loop driving official OSWorld agents over EnvServer and Session Server."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import importlib
import inspect
import json
import logging
import os
import sys
import threading
import types
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Optional

from omegaconf import DictConfig, OmegaConf

from rlinf.envs.agent.osworld.adapter import OSWorldDesktopAdapter
from rlinf.scheduler.connection.http import RPCError
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.workers.agent.agent_loop import (
    GroupDiscarded,
    MultiAgentLoopOutput,
    MultiAgentLoopWorker,
    SessionBinding,
)
from rlinf.workers.rollout.session_server.proxy import SessionDiscardedError

if TYPE_CHECKING:
    from rlinf.envs.serving.client import EnvClient


class _ContextLengthExceededError(RuntimeError):
    """Raised when Session Server rejects a turn due to context_length_exceeded."""


class _TransientGenerationError(RuntimeError):
    """Raised on transient HTTP 5xx, timeout, or connection errors so only one group discards."""


class _BoundAgentClientHandle:
    """Thread-safe deferred closer and committed-turn tracker for one agent's OpenAI client."""

    def __init__(self, close_now: Callable[[], None]) -> None:
        self._close_now = close_now
        self._lock = threading.Lock()
        self._in_flight = 0
        self._close_requested = False
        self._closed = False
        self._total_committed_turns = 0
        self._trained_turn_count = 0
        self._last_request_digest: Optional[str] = None

    @staticmethod
    def fingerprint_request(messages: Any, tools: Any) -> str:
        """Return a compact SHA-256 digest matching repeated ``(messages, tools)`` retries."""
        normalized_tools = None if not tools else tools
        hasher = hashlib.sha256()
        try:
            encoded = json.dumps(
                {"messages": messages, "tools": normalized_tools},
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8", errors="replace")
        except Exception:
            encoded = repr((messages, normalized_tools)).encode(
                "utf-8", errors="replace"
            )
        hasher.update(encoded)
        return hasher.hexdigest()

    def begin_request(self) -> None:
        """Acquire an in-flight lease before issuing a chat completion request."""
        with self._lock:
            if self._close_requested:
                raise SessionDiscardedError("group_discarded")
            self._in_flight += 1

    def commit_turn(self, request_digest: str) -> None:
        """Record one committed chat completion turn, mirroring same-request rollback."""
        with self._lock:
            is_rollback = (
                self._last_request_digest is not None
                and request_digest == self._last_request_digest
                and self._trained_turn_count > 0
            )
            self._total_committed_turns += 1
            if not is_rollback:
                self._trained_turn_count += 1
            self._last_request_digest = request_digest

    def end_request(self) -> None:
        """Release the in-flight lease and perform deferred client close if requested."""
        should_close = False
        with self._lock:
            self._in_flight = max(0, self._in_flight - 1)
            if self._close_requested and self._in_flight == 0 and not self._closed:
                self._closed = True
                should_close = True
        if should_close:
            self._close_now()

    @property
    def trained_turn_count(self) -> int:
        with self._lock:
            return self._trained_turn_count

    @property
    def last_committed_turn_index(self) -> Optional[int]:
        with self._lock:
            if self._total_committed_turns <= 0:
                return None
            return self._total_committed_turns - 1

    def __call__(self) -> None:
        """Request client close immediately if idle, or as soon as the active call finishes."""
        should_close = False
        with self._lock:
            self._close_requested = True
            if self._in_flight == 0 and not self._closed:
                self._closed = True
                should_close = True
        if should_close:
            self._close_now()


class OfficialOSWorldAgentFactory:
    """Resolve, validate, and instantiate official OSWorld agents for Session Server.

    Resolves the configured external OSWorld agent class once at startup so
    invalid repository paths, unknown classes, missing ``predict`` methods, or
    typos in ``agentloop.agent_kwargs`` fail fast before GPU workers allocate
    resources.
    """

    AGENT_CLASS_ALIASES: Mapping[str, str] = MappingProxyType(
        {
            "qwen": "mm_agents.qwen:QwenAgent",
        }
    )
    CONVENIENCE_KWARG_KEYS: tuple[str, ...] = (
        "coordinate_type",
        "image_max",
        "fold_size",
        "history_n",
        "collapse_text",
    )
    FORBIDDEN_SAMPLING_KWARGS: frozenset[str] = frozenset(
        {"temperature", "top_p", "top_k"}
    )

    def __init__(
        self,
        *,
        agent_class_spec: str,
        official_agent_repo: Optional[str],
        model_name: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
        enable_thinking: bool,
        timeout_s: float,
        keepalive_timeout_s: float = 4.0,
        default_agent_kwargs: Optional[Mapping[str, Any]] = None,
        explicit_agent_kwargs: Optional[Mapping[str, Any]] = None,
        wrap_call_llm: bool = True,
    ) -> None:
        self.agent_class_spec = str(agent_class_spec)
        self.official_agent_repo = official_agent_repo
        self.model_name = str(model_name)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_tokens = int(max_tokens)
        self.enable_thinking = bool(enable_thinking)
        self.timeout_s = float(timeout_s)
        self.keepalive_timeout_s = float(keepalive_timeout_s)
        self.wrap_call_llm = bool(wrap_call_llm)

        self.agent_cls = self._load_agent_class(
            self.agent_class_spec, official_agent_repo=self.official_agent_repo
        )
        self._accepted_init_params, self._accepts_var_keyword, required_params = (
            self._inspect_init_signature(self.agent_cls)
        )
        self._explicit_agent_kwargs = dict(explicit_agent_kwargs or {})
        self._validate_explicit_kwargs(self._explicit_agent_kwargs)

        self._base_candidate_kwargs: dict[str, Any] = {
            "model": self.model_name,
            "api_key": "EMPTY",
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "enable_thinking": self.enable_thinking,
        }
        if default_agent_kwargs:
            self._base_candidate_kwargs.update(default_agent_kwargs)
        self._base_candidate_kwargs.update(self._explicit_agent_kwargs)

        provided_keys = set(self._base_candidate_kwargs) | {"base_url"}
        missing_required = sorted(required_params - provided_keys)
        if missing_required:
            raise ValueError(
                f"Official OSWorld agent {self.agent_cls.__module__}:"
                f"{self.agent_cls.__name__} requires constructor parameter(s) "
                f"{missing_required}, which were not provided in config or "
                "agentloop.agent_kwargs."
            )

    @classmethod
    def from_cfg(
        cls,
        cfg: DictConfig,
        *,
        keepalive_timeout_s: float = 4.0,
    ) -> OfficialOSWorldAgentFactory:
        """Build and validate a factory directly from RLinf Hydra config."""
        loop_cfg = cfg.agentloop
        default_agent_kwargs: dict[str, Any] = {}
        for key in cls.CONVENIENCE_KWARG_KEYS:
            value = loop_cfg.get(key, None)
            if value is not None:
                default_agent_kwargs[key] = value

        raw_agent_kwargs = loop_cfg.get("agent_kwargs", None)
        explicit_agent_kwargs: dict[str, Any] = {}
        if raw_agent_kwargs is not None:
            container = OmegaConf.to_container(raw_agent_kwargs, resolve=True)
            if not isinstance(container, dict):
                raise ValueError(
                    "agentloop.agent_kwargs must be a mapping, "
                    f"got {type(container).__name__}."
                )
            explicit_agent_kwargs = dict(container)

        # Mirror SGLangWorker.get_default_sampling_params: prefer rollout.sampling_params
        # when configured, otherwise fall back to algorithm.sampling_params.
        rollout_cfg = cfg.get("rollout", None)
        sampling_cfg = (
            rollout_cfg.get("sampling_params", None)
            if isinstance(rollout_cfg, Mapping)
            else None
        )
        if sampling_cfg is None:
            sampling_cfg = cfg.algorithm.sampling_params
        do_sample = bool(sampling_cfg.get("do_sample", True))
        temperature = float(sampling_cfg.get("temperature", 1.0)) if do_sample else 0.0
        top_p = float(sampling_cfg.get("top_p", 1.0)) if do_sample else 1.0

        generate_timeout_s = float(
            cfg.session_server.get("generate_timeout_s", 600.0)
            if cfg.get("session_server", None) is not None
            else 600.0
        )
        model_path_str = str(cfg.rollout.model.model_path).strip()
        model_name = (
            os.path.basename(os.path.normpath(model_path_str)) if model_path_str else ""
        )
        if not model_name or model_name in {".", ".."}:
            model_name = "policy"
        return cls(
            agent_class_spec=str(
                loop_cfg.get("agent_class", "mm_agents.qwen:QwenAgent")
            ),
            official_agent_repo=loop_cfg.get("official_agent_repo", None),
            model_name=model_name,
            temperature=temperature,
            top_p=top_p,
            max_tokens=int(sampling_cfg.get("max_new_tokens", 2048)),
            enable_thinking=bool(loop_cfg.get("enable_thinking", False)),
            timeout_s=generate_timeout_s,
            keepalive_timeout_s=keepalive_timeout_s,
            default_agent_kwargs=default_agent_kwargs,
            explicit_agent_kwargs=explicit_agent_kwargs,
        )

    @classmethod
    def _load_agent_class(
        cls, agent_class_spec: str, official_agent_repo: Optional[str] = None
    ) -> type:
        """Import and validate the configured official OSWorld agent class."""
        resolved_spec = cls.AGENT_CLASS_ALIASES.get(agent_class_spec, agent_class_spec)
        if ":" not in resolved_spec:
            raise ValueError(
                "agentloop.agent_class must be 'module.path:ClassName' or a "
                f"known alias {sorted(cls.AGENT_CLASS_ALIASES)}, "
                f"got {agent_class_spec!r}."
            )
        module_name, class_name = resolved_spec.split(":", 1)
        if not module_name or not class_name:
            raise ValueError(
                "agentloop.agent_class must specify non-empty module and class "
                f"names, got {agent_class_spec!r}."
            )
        if official_agent_repo:
            repo_abs = os.path.abspath(os.path.expanduser(str(official_agent_repo)))
            if not os.path.isdir(repo_abs):
                raise FileNotFoundError(
                    f"agentloop.official_agent_repo does not exist: {repo_abs!r}"
                )
            if repo_abs not in sys.path:
                sys.path.insert(0, repo_abs)
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise ImportError(
                f"Failed to import official OSWorld agent module {module_name!r} "
                f"(official_agent_repo={official_agent_repo!r}): {exc}"
            ) from exc

        cls._disable_official_debug_dumps(module)
        agent_cls = vars(module).get(class_name)
        if agent_cls is None or not inspect.isclass(agent_cls):
            raise ImportError(
                f"Could not find class {class_name!r} in module {module_name!r} "
                f"(official_agent_repo={official_agent_repo!r})."
            )
        if not callable(vars(agent_cls).get("predict")) and not any(
            callable(vars(base).get("predict")) for base in agent_cls.__mro__
        ):
            raise TypeError(
                f"Official OSWorld agent class {module_name}:{class_name} must "
                "define a callable predict(instruction, obs) method."
            )
        return agent_cls

    @staticmethod
    def _disable_official_debug_dumps(agent_module: Any) -> None:
        """Suppress hardcoded per-step disk writes in upstream OSWorld Qwen modules.

        Upstream ``mm_agents.qwen.main`` unconditionally calls
        ``dump_debug_messages`` into ``./draft/message_cache`` on every turn
        with no constructor flag to disable it.
        """
        for module_name in (
            agent_module.__name__,
            "mm_agents.qwen.main",
            "mm_agents.qwen.history",
        ):
            if not module_name:
                continue
            loaded_module = sys.modules.get(module_name)
            if loaded_module is not None and "dump_debug_messages" in vars(
                loaded_module
            ):
                setattr(
                    loaded_module,
                    "dump_debug_messages",
                    lambda *_args, **_kwargs: None,
                )

    @staticmethod
    def _inspect_init_signature(
        agent_cls: type,
    ) -> tuple[frozenset[str], bool, frozenset[str]]:
        """Return ``(accepted_params, accepts_var_keyword, required_params)``.

        Walks ``agent_cls.__mro__`` whenever a subclass ``__init__`` forwards
        ``**kwargs`` to a base class (such as upstream ``QwenAgent`` forwarding
        into ``_QwenBaseAgent``) so typos in ``agentloop.agent_kwargs`` still
        fail fast at startup.
        """
        accepted: set[str] = set()
        required: set[str] = set()
        optional: set[str] = set()
        accepts_var_keyword = False
        inspected_any = False

        for base in agent_cls.__mro__:
            if base is object:
                break
            init_fn = base.__dict__.get("__init__")
            if init_fn is None:
                continue
            inspected_any = True
            try:
                signature = inspect.signature(init_fn)
            except (TypeError, ValueError):
                return frozenset(), True, frozenset()
            has_var_kw = False
            for param_name, param in signature.parameters.items():
                if param_name == "self":
                    continue
                if param.kind == inspect.Parameter.VAR_KEYWORD:
                    has_var_kw = True
                elif param.kind in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                ):
                    accepted.add(param_name)
                    if param.default is inspect.Parameter.empty:
                        if param_name not in optional:
                            required.add(param_name)
                    else:
                        optional.add(param_name)
                        required.discard(param_name)
            accepts_var_keyword = has_var_kw
            if not has_var_kw:
                break

        if not inspected_any:
            return frozenset(), False, frozenset()
        return frozenset(accepted), accepts_var_keyword, frozenset(required)

    def _validate_explicit_kwargs(self, explicit_kwargs: Mapping[str, Any]) -> None:
        """Fail fast if ``agentloop.agent_kwargs`` contains unsupported or sampling keys."""
        if not explicit_kwargs:
            return
        forbidden_sampling = sorted(
            set(explicit_kwargs) & self.FORBIDDEN_SAMPLING_KWARGS
        )
        if forbidden_sampling:
            raise ValueError(
                f"agentloop.agent_kwargs cannot override sampling parameter(s) "
                f"{forbidden_sampling}; configure sampling under "
                "algorithm.sampling_params or rollout.sampling_params so rollout "
                "and training logprobs stay aligned."
            )
        if self._accepts_var_keyword:
            return
        unknown_keys = sorted(set(explicit_kwargs) - self._accepted_init_params)
        if unknown_keys:
            raise ValueError(
                f"Unsupported agentloop.agent_kwargs for "
                f"{self.agent_cls.__module__}:{self.agent_cls.__name__}: "
                f"{unknown_keys}. Accepted constructor parameters: "
                f"{sorted(self._accepted_init_params)}."
            )

    def _build_init_kwargs(self, base_url: str) -> dict[str, Any]:
        """Filter candidate constructor kwargs to match ``agent_cls.__init__``."""
        candidate_kwargs = dict(self._base_candidate_kwargs)
        candidate_kwargs["base_url"] = base_url
        if self._accepts_var_keyword:
            return candidate_kwargs
        return {
            param_name: value
            for param_name, value in candidate_kwargs.items()
            if param_name in self._accepted_init_params
        }

    @staticmethod
    def _silent_logger() -> logging.Logger:
        """Return a NullHandler logger so official agents open no log file handles."""
        silent = logging.getLogger("rlinf.osworld.official_agent")
        if not silent.handlers:
            silent.addHandler(logging.NullHandler())
        silent.propagate = False
        return silent

    @staticmethod
    def _extract_content_text(content: Any) -> str:
        """Flatten OpenAI response message content into plain text."""
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("text"):
                        parts.append(str(item["text"]))
                else:
                    text = getattr(item, "text", None)
                    if text:
                        parts.append(str(text))
            return "".join(parts)
        return str(content)

    @staticmethod
    def _extract_message_field(message: Any, field_name: str) -> Any:
        """Read a field from an OpenAI SDK message object or dict."""
        if isinstance(message, Mapping):
            return message.get(field_name)
        value = getattr(message, field_name, None)
        if value is not None:
            return value
        model_dump = getattr(message, "model_dump", None)
        if callable(model_dump):
            return model_dump().get(field_name)
        return None

    @classmethod
    def _merge_reasoning_and_content(cls, content: Any, reasoning_content: Any) -> str:
        """Recombine reasoning_content and content matching OSWorld QwenAgent."""
        content_text = cls._extract_content_text(content)
        reasoning_text = cls._extract_content_text(reasoning_content).strip()
        if not reasoning_text:
            return content_text
        return f"<think>\n{reasoning_text}\n</think>\n\n{content_text.lstrip()}"

    def _bind_rlinf_openai_client(
        self,
        agent: Any,
        *,
        base_url: str,
        timeout_s: float,
        keepalive_timeout_s: float,
    ) -> Optional[_BoundAgentClientHandle]:
        """Attach a zero-retry pooled OpenAI client to ``agent.call_llm``."""
        if not callable(getattr(agent, "call_llm", None)):
            return None

        import httpx
        from openai import (
            APIConnectionError,
            APIStatusError,
            APITimeoutError,
            BadRequestError,
            OpenAI,
        )

        effective_timeout = max(1.0, float(timeout_s))
        http_client = httpx.Client(
            timeout=httpx.Timeout(
                effective_timeout, connect=min(10.0, effective_timeout)
            ),
            limits=httpx.Limits(
                max_connections=4,
                max_keepalive_connections=2,
                keepalive_expiry=max(1.0, float(keepalive_timeout_s)),
            ),
            trust_env=False,
        )
        client = OpenAI(
            base_url=base_url,
            api_key="EMPTY",
            max_retries=0,
            http_client=http_client,
        )
        default_max_tokens = self.max_tokens
        extract_field = self._extract_message_field
        merge_reasoning = self._merge_reasoning_and_content

        def _close_now() -> None:
            try:
                client.close()
            except Exception:
                pass
            try:
                http_client.close()
            except Exception:
                pass

        handle = _BoundAgentClientHandle(_close_now)

        def _rlinf_call_llm(_self: Any, payload: dict[str, Any], model: str) -> str:
            # Omit temperature/top_p/top_k so Session Server fills them from the
            # authoritative RL rollout sampling config without HTTP 400 drift.
            create_kwargs: dict[str, Any] = {
                "model": model or payload.get("model") or "policy",
                "messages": payload["messages"],
                "max_tokens": payload.get("max_tokens", default_max_tokens),
            }
            if payload.get("tools") is not None:
                create_kwargs["tools"] = payload["tools"]
            if payload.get("tool_choice") is not None:
                create_kwargs["tool_choice"] = payload["tool_choice"]
            if payload.get("stop") is not None:
                create_kwargs["stop"] = payload["stop"]
            extra_body = payload.get("extra_body")
            if isinstance(extra_body, Mapping):
                filtered_extra_body = {
                    key: value
                    for key, value in extra_body.items()
                    if key not in OfficialOSWorldAgentFactory.FORBIDDEN_SAMPLING_KWARGS
                }
                if filtered_extra_body:
                    create_kwargs["extra_body"] = filtered_extra_body
            elif extra_body:
                create_kwargs["extra_body"] = extra_body

            request_digest = handle.fingerprint_request(
                payload["messages"], payload.get("tools")
            )
            handle.begin_request()
            try:
                try:
                    response = client.chat.completions.create(**create_kwargs)
                except BadRequestError as exc:
                    error_code = exc.code
                    body = exc.body
                    if error_code is None and isinstance(body, dict):
                        error_obj = body.get("error")
                        if isinstance(error_obj, dict):
                            error_code = error_obj.get("code")
                    if (
                        error_code == "context_length_exceeded"
                        or "context_length_exceeded" in str(exc)
                    ):
                        raise _ContextLengthExceededError(str(exc)) from exc
                    raise
                except APIStatusError as exc:
                    if exc.status_code == 410:
                        raise SessionDiscardedError("group_discarded") from exc
                    if exc.status_code >= 500:
                        raise _TransientGenerationError(
                            f"Session server returned HTTP {exc.status_code}: {exc}"
                        ) from exc
                    raise
                except (APITimeoutError, APIConnectionError) as exc:
                    raise _TransientGenerationError(
                        f"Session server request failed ({type(exc).__name__}): {exc}"
                    ) from exc

                handle.commit_turn(request_digest)
            finally:
                handle.end_request()

            choices = response.choices
            if not choices:
                return ""
            message = choices[0].message
            if message is None:
                return ""
            content = extract_field(message, "content")
            reasoning_content = extract_field(message, "reasoning_content")
            return merge_reasoning(content, reasoning_content)

        agent.call_llm = types.MethodType(_rlinf_call_llm, agent)
        return handle

    def create(
        self,
        base_url: str,
        *,
        timeout_s: Optional[float] = None,
        keepalive_timeout_s: Optional[float] = None,
    ) -> tuple[Any, Optional[Callable[[], None]]]:
        """Instantiate one official OSWorld agent bound to a Session Server URL."""
        agent = self.agent_cls(**self._build_init_kwargs(base_url))
        close_fn: Optional[Callable[[], None]] = None
        if self.wrap_call_llm:
            effective_timeout = (
                self.timeout_s if timeout_s is None else float(timeout_s)
            )
            effective_keepalive = (
                self.keepalive_timeout_s
                if keepalive_timeout_s is None
                else float(keepalive_timeout_s)
            )
            close_fn = self._bind_rlinf_openai_client(
                agent,
                base_url=base_url,
                timeout_s=effective_timeout,
                keepalive_timeout_s=effective_keepalive,
            )
        reset_fn = getattr(agent, "reset", None)
        if callable(reset_fn):
            try:
                reset_fn(self._silent_logger())
            except TypeError:
                reset_fn()
        return agent, close_fn


class OSWorldAgentLoopWorker(MultiAgentLoopWorker):
    """Drive official OSWorld agents over RLinf ``EnvServer`` and Session Server.

    Uses :meth:`AgentLoopWorker.open_env` (unified :class:`EnvClient`) for VM
    allocation, task setup, stepping, grading, and automatic group-discard
    cancellation while delegating prompt construction, screenshot
    resizing/folding, and action parsing to the configured official OSWorld
    agent class (for example ``mm_agents.qwen:QwenAgent``).
    """

    TERMINAL_ACTIONS: frozenset[str] = frozenset({"DONE", "FAIL"})
    _predict_max_workers: int = 32
    _predict_executor: Optional[ThreadPoolExecutor] = None

    def __init__(
        self,
        cfg: DictConfig,
        placement: ModelParallelComponentPlacement,
    ) -> None:
        super().__init__(cfg, placement)
        self.agent_factory = self.validate_osworld_cfg(cfg)
        loop_cfg = cfg.agentloop
        self.max_turns = int(loop_cfg.get("max_turns", 50))
        self.max_consecutive_parse_errors = int(
            loop_cfg.get("max_consecutive_parse_errors", 3)
        )
        self.step_pause_s = float(loop_cfg.get("step_pause_s", 2.0))
        self.env_reset_timeout_s = float(loop_cfg.get("env_reset_timeout_s", 600.0))
        self.env_step_timeout_s = float(loop_cfg.get("env_step_timeout_s", 60.0))
        self.env_evaluate_timeout_s = float(
            loop_cfg.get("env_evaluate_timeout_s", 120.0)
        )
        self.env_allocate_timeout_s = float(
            loop_cfg.get("env_allocate_timeout_s", 300.0)
        )
        self.env_setup_retries = int(loop_cfg.get("env_setup_retries", 2))
        buf_cfg = cfg.get("rollout_buffer", None)
        max_inflight = (
            int(buf_cfg.get("max_inflight_groups", 8))
            if isinstance(buf_cfg, Mapping)
            else 8
        )
        group_size = int(cfg.algorithm.get("group_size", 4))
        self._predict_max_workers = max(32, min(256, max_inflight * group_size))
        self._predict_executor: Optional[ThreadPoolExecutor] = None

    def _get_predict_executor(self) -> ThreadPoolExecutor:
        if self._predict_executor is None:
            self._predict_executor = ThreadPoolExecutor(
                max_workers=self._predict_max_workers,
                thread_name_prefix="rlinf-osworld-predict",
            )
        return self._predict_executor

    async def aclose_env_clients(self) -> None:
        """Close EnvClient transport pools and shut down the predict thread pool."""
        try:
            await super().aclose_env_clients()
        finally:
            executor = self._predict_executor
            self._predict_executor = None
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)

    @staticmethod
    def _validate_env_cfg(cfg: DictConfig) -> None:
        """Ensure either ``env.train.endpoint`` or ``env.train.env_type`` is configured."""
        env_cfg = cfg.get("env", None)
        if not isinstance(env_cfg, Mapping):
            raise ValueError(
                "OSWorldAgentLoopWorker requires 'env.train' configuration with "
                "either env.train.env_type or env.train.endpoint."
            )
        train_cfg = env_cfg.get("train", None)
        raw_endpoint = (
            train_cfg.get("endpoint", None) if isinstance(train_cfg, Mapping) else None
        )
        if raw_endpoint is None:
            raw_endpoint = env_cfg.get("endpoint", None)
        env_type = (
            train_cfg.get("env_type", None) if isinstance(train_cfg, Mapping) else None
        )
        if raw_endpoint is None and not env_type:
            raise ValueError(
                "OSWorldAgentLoopWorker requires env.train.env_type (managed "
                "EnvServer) or env.train.endpoint (external EnvServer URLs)."
            )
        if raw_endpoint is not None:
            if isinstance(raw_endpoint, str):
                urls = [raw_endpoint.strip()]
            elif isinstance(raw_endpoint, Sequence) and not isinstance(
                raw_endpoint, (bytes, bytearray)
            ):
                urls = [str(url).strip() for url in raw_endpoint]
            else:
                raise ValueError(
                    "Expected string or list of HTTP URLs for env.train.endpoint, "
                    f"got {type(raw_endpoint).__name__}."
                )
            if not urls or any(
                not url.startswith(("http://", "https://")) for url in urls
            ):
                raise ValueError(
                    "env.train.endpoint entries must start with 'http://' or "
                    f"'https://', got {urls!r}."
                )

    @classmethod
    def validate_osworld_cfg(cls, cfg: DictConfig) -> OfficialOSWorldAgentFactory:
        """Validate OSWorld agent-loop and EnvServer config fail-fast at startup."""
        runner_cfg = cfg.get("runner", None)
        if runner_cfg is None or not bool(runner_cfg.get("async_mode", False)):
            raise ValueError("OSWorldAgentLoopWorker requires runner.async_mode=True.")

        session_cfg = cfg.get("session_server", None)
        if session_cfg is None or not bool(session_cfg.get("enable", False)):
            raise ValueError(
                "OSWorldAgentLoopWorker requires session_server.enable=True."
            )

        loop_cfg = cfg.agentloop
        max_turns = int(loop_cfg.get("max_turns", 50))
        if max_turns < 1:
            raise ValueError(f"agentloop.max_turns must be >= 1, got {max_turns}.")

        max_parse_errors = int(loop_cfg.get("max_consecutive_parse_errors", 3))
        if max_parse_errors < 1:
            raise ValueError(
                "agentloop.max_consecutive_parse_errors must be >= 1, "
                f"got {max_parse_errors}."
            )

        step_pause_s = float(loop_cfg.get("step_pause_s", 2.0))
        if step_pause_s < 0:
            raise ValueError(
                f"agentloop.step_pause_s must be >= 0, got {step_pause_s!r}."
            )

        for key, default_val in (
            ("env_reset_timeout_s", 600.0),
            ("env_step_timeout_s", 60.0),
            ("env_evaluate_timeout_s", 120.0),
            ("env_allocate_timeout_s", 300.0),
        ):
            val = float(loop_cfg.get(key, default_val))
            if val <= 0:
                raise ValueError(f"agentloop.{key} must be > 0, got {val!r}.")

        env_setup_retries = int(loop_cfg.get("env_setup_retries", 2))
        if env_setup_retries < 1:
            raise ValueError(
                f"agentloop.env_setup_retries must be >= 1, got {env_setup_retries!r}."
            )

        cls._validate_env_cfg(cfg)
        return OfficialOSWorldAgentFactory.from_cfg(cfg)

    @staticmethod
    def _normalize_predict_output(raw_output: Any) -> tuple[str, list[str]]:
        """Normalize official ``agent.predict(...)`` output to ``(response, actions)``."""
        if not isinstance(raw_output, (tuple, list)) or len(raw_output) < 2:
            raise ValueError(
                "Official agent predict() must return (response, actions), "
                f"got {type(raw_output).__name__}."
            )
        response_text = str(raw_output[0] or "")
        raw_actions = raw_output[1]
        if raw_actions is None:
            return response_text, []
        if isinstance(raw_actions, str):
            return response_text, [raw_actions]
        return response_text, [
            str(action) for action in raw_actions if action is not None
        ]

    @classmethod
    def _find_terminal_action(cls, actions: list[str]) -> Optional[str]:
        """Return ``DONE`` or ``FAIL`` if present in ``actions``, else None."""
        for action in actions:
            normalized = action.strip().upper()
            if normalized in cls.TERMINAL_ACTIONS:
                return normalized
        return None

    @staticmethod
    def _extract_screenshot_bytes(obs: Any) -> bytes:
        """Extract validated raw PNG screenshot bytes from an ``EnvServer`` observation."""
        data: Optional[bytes] = None
        if isinstance(obs, (bytes, bytearray, memoryview)):
            data = bytes(obs)
        elif isinstance(obs, Mapping):
            raw_shot = obs.get("screenshot")
            if isinstance(raw_shot, (bytes, bytearray, memoryview)) and raw_shot:
                data = bytes(raw_shot)
            else:
                raw_b64 = obs.get("screenshot_b64")
                if isinstance(raw_b64, str) and raw_b64:
                    data = base64.b64decode(raw_b64)
        if not data:
            raise ValueError(
                "OSWorld EnvServer observation did not contain non-empty 'screenshot' "
                f"bytes, got {type(obs).__name__}."
            )
        if not OSWorldDesktopAdapter.is_valid_png(data):
            raise ValueError(
                "OSWorld EnvServer observation contained an invalid or truncated "
                f"PNG screenshot ({len(data)} bytes)."
            )
        return data

    async def _reset_env_with_retry(
        self,
        env: EnvClient[Any],
        task_spec: dict[str, Any],
    ) -> bytes:
        """Acquire and reset an OSWorld VM, waiting on HTTP 409 saturation and retrying setup."""
        last_err: Exception | None = None
        for attempt in range(self.env_setup_retries):
            # Phase 1: acquire a VM slot (using EnvClient's built-in HTTP 409
            # backoff up to env_allocate_timeout_s) and run task setup.
            try:
                obs, _info = await env.reset(
                    options=task_spec,
                    timeout_s=self.env_reset_timeout_s,
                    allocate_wait_s=self.env_allocate_timeout_s,
                )
                return self._extract_screenshot_bytes(obs)
            except RPCError as exc:
                if exc.status == 410:
                    raise GroupDiscarded("osworld_env_group_cancelled") from exc
                if exc.status == 409:
                    self.log_warning(
                        f"OSWorld env allocation timed out after "
                        f"{self.env_allocate_timeout_s}s: {exc.message}"
                    )
                    raise GroupDiscarded("osworld_env_allocate_timeout") from exc
                last_err = exc
            except Exception as exc:
                last_err = exc

            # Phase 2: release the failed/timed-out allocation before retrying so
            # EnvServer cancels any stuck setup op, retires the bad container, and
            # assigns a fresh VM slot on the next reset().
            self.log_warning(
                f"OSWorld env reset failed (attempt {attempt + 1}/{self.env_setup_retries}): "
                f"{type(last_err).__name__}: {last_err}"
            )
            if attempt + 1 < self.env_setup_retries:
                with contextlib.suppress(Exception):
                    await env.release()
        raise GroupDiscarded("osworld_env_reset_failed")

    def _build_agent(self, base_url: str) -> tuple[Any, Optional[Callable[[], None]]]:
        timeout_s: Optional[float] = None
        keepalive_timeout_s = 4.0
        if self.session_proxy is not None:
            keepalive_timeout_s = float(self.session_proxy.keepalive_timeout_s)
            if self.session_proxy.endpoints:
                timeout_s = float(self.session_proxy.endpoints[0].request_timeout_s)
        return self.agent_factory.create(
            base_url,
            timeout_s=timeout_s,
            keepalive_timeout_s=keepalive_timeout_s,
        )

    async def run_one_query(self, prompt_ids: list[int], answer: str) -> Any:
        del prompt_ids, answer
        raise NotImplementedError(
            "OSWorldAgentLoopWorker requires session_server.enable=True "
            "and runs trajectories through run_session_trajectory()."
        )

    async def run_session_trajectory(
        self,
        binding: SessionBinding,
        input_ids: list[int],
        answer: Any,
    ) -> tuple[Optional[MultiAgentLoopOutput], dict[str, Any], float]:
        """Run one OSWorld episode with an official OSWorld agent over ``EnvServer``."""
        del input_ids
        assert self.session_proxy is not None, (
            "OSWorldAgentLoopWorker requires an active session_proxy"
        )
        task_spec = json.loads(answer) if isinstance(answer, str) else dict(answer)
        task_config = task_spec["task_config"]
        domain = str(task_spec.get("domain", "unknown"))
        task_id = str(task_spec.get("task_id", task_config.get("id", "unknown")))
        instruction = str(task_config.get("instruction", ""))

        base_url = self.session_proxy.session_base_url(
            binding.group_id, binding.session_id
        )
        close_agent_client: Optional[Callable[[], None]] = None
        try:
            async with self.open_env() as env:
                current_screenshot = await self._reset_env_with_retry(env, task_spec)
                agent, close_agent_client = self._build_agent(base_url)

                num_turns = 0
                consecutive_parse_errors = 0
                total_parse_errors = 0
                end_reason = "max_turns"
                properly_ended = False
                loop = asyncio.get_running_loop()
                predict_executor = self._get_predict_executor()

                for turn_idx in range(self.max_turns):
                    try:
                        raw_result = await loop.run_in_executor(
                            predict_executor,
                            agent.predict,
                            instruction,
                            {"screenshot": current_screenshot},
                        )
                    except SessionDiscardedError as exc:
                        raise GroupDiscarded(exc.reason) from exc
                    except _TransientGenerationError as exc:
                        self.log_warning(
                            f"Discarding OSWorld group {binding.group_id} "
                            f"(traj {binding.traj_index}, turn {turn_idx}) after "
                            f"transient generation error: {exc}"
                        )
                        raise GroupDiscarded("osworld_chat_transient_error") from exc
                    except _ContextLengthExceededError:
                        end_reason = "context_length_exceeded"
                        break

                    _response_text, actions = self._normalize_predict_output(raw_result)
                    num_turns += 1

                    terminal_code = self._find_terminal_action(actions)
                    if not actions:
                        consecutive_parse_errors += 1
                        total_parse_errors += 1
                    else:
                        consecutive_parse_errors = 0

                    if consecutive_parse_errors >= self.max_consecutive_parse_errors:
                        end_reason = "parse_error_limit"
                        break

                    try:
                        (
                            step_obs,
                            _step_r,
                            terminated,
                            truncated,
                            step_info,
                        ) = await env.step(
                            {"actions": actions, "pause": self.step_pause_s},
                            timeout_s=self.env_step_timeout_s,
                        )
                    except RPCError as exc:
                        if exc.status == 410:
                            raise GroupDiscarded("osworld_env_group_cancelled") from exc
                        self.log_warning(
                            f"Discarding OSWorld group {binding.group_id} "
                            f"(traj {binding.traj_index}, turn {turn_idx}) after "
                            f"env step RPC error: {exc.message}"
                        )
                        raise GroupDiscarded("osworld_step_failed") from exc
                    except Exception as exc:
                        self.log_warning(
                            f"Discarding OSWorld group {binding.group_id} "
                            f"(traj {binding.traj_index}, turn {turn_idx}) after "
                            f"env step error: {type(exc).__name__}: {exc}"
                        )
                        raise GroupDiscarded("osworld_step_failed") from exc

                    info_done = (
                        bool(step_info.get("done", False))
                        if isinstance(step_info, Mapping)
                        else False
                    )
                    done = (
                        bool(terminated)
                        or bool(truncated)
                        or info_done
                        or (terminal_code is not None)
                    )
                    is_last_turn = done or (turn_idx + 1 >= self.max_turns)
                    if is_last_turn:
                        if done:
                            properly_ended = True
                            end_reason = f"terminal:{terminal_code or 'env_done'}"
                        break

                    try:
                        current_screenshot = self._extract_screenshot_bytes(step_obs)
                    except ValueError as exc:
                        self.log_warning(
                            f"Discarding OSWorld group {binding.group_id} "
                            f"(traj {binding.traj_index}, turn {turn_idx}) after "
                            f"invalid screenshot observation: {exc}"
                        )
                        raise GroupDiscarded("osworld_step_failed") from exc

                if isinstance(close_agent_client, _BoundAgentClientHandle):
                    trained_turns = close_agent_client.trained_turn_count
                    last_turn_index = close_agent_client.last_committed_turn_index
                else:
                    trained_turns = num_turns
                    last_turn_index = num_turns - 1 if num_turns > 0 else None

                if trained_turns == 0 or last_turn_index is None:
                    raise GroupDiscarded(f"osworld_empty_trajectory:{end_reason}")

                if consecutive_parse_errors >= self.max_consecutive_parse_errors:
                    reward = 0.0
                else:
                    try:
                        eval_result = await env.evaluate(
                            timeout_s=self.env_evaluate_timeout_s
                        )
                        reward = float(eval_result.reward)
                    except RPCError as exc:
                        if exc.status == 410:
                            raise GroupDiscarded("osworld_env_group_cancelled") from exc
                        self.log_warning(
                            f"Discarding OSWorld group {binding.group_id} "
                            f"(traj {binding.traj_index}) after env evaluate RPC "
                            f"error: {exc.message}"
                        )
                        raise GroupDiscarded("osworld_evaluate_failed") from exc
                    except Exception as exc:
                        self.log_warning(
                            f"Discarding OSWorld group {binding.group_id} "
                            f"(traj {binding.traj_index}) after env evaluate "
                            f"error: {type(exc).__name__}: {exc}"
                        )
                        raise GroupDiscarded("osworld_evaluate_failed") from exc

                self.log_info(
                    f"[OSWorld] group={binding.group_id} traj={binding.traj_index} "
                    f"domain={domain} task={task_id} turns={num_turns} "
                    f"parse_errs={total_parse_errors} end={end_reason} reward={reward:.3f}"
                )

                # Mark is_end True only when the episode ended cleanly (DONE/FAIL
                # or env termination); max_turns, parse_error_limit, and
                # context_length_exceeded remain False for the properly-ended metric.
                is_end = {last_turn_index: properly_ended}
                close_fields = {
                    "is_end": is_end,
                    "extra_fields_train": {"idx_to_sub_traj": [0] * trained_turns},
                }
                return None, close_fields, reward
        finally:
            if close_agent_client is not None:
                close_agent_client()
