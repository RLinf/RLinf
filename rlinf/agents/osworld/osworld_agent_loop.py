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

"""OSWorld agent loop driving official OSWorld agents over Session Server."""

from __future__ import annotations

import asyncio
import base64
import importlib
import inspect
import json
import logging
import os
import sys
import types
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, Optional
from uuid import uuid4

from omegaconf import DictConfig, OmegaConf

from rlinf.agents.osworld.env_tool_worker import OSWorldEnvToolWorker
from rlinf.agents.tool_call.schema import ToolChannelRequest, ToolChannelResponse
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.workers.agent.agent_loop import (
    GroupDiscarded,
    MultiAgentLoopOutput,
    MultiAgentLoopWorker,
)
from rlinf.workers.agent.session_server_client import (
    SessionBinding,
    SessionDiscardedError,
)


class _ContextLengthExceededError(RuntimeError):
    """Raised when Session Server rejects a turn due to context_length_exceeded."""


class _TransientGenerationError(RuntimeError):
    """Raised on transient HTTP 5xx generation errors so only one group discards."""


class OfficialOSWorldAgentFactory:
    """Resolve, validate, and instantiate official OSWorld agents for Session Server.

    Resolves the configured agent class once at startup so invalid repository
    paths, unknown agent classes, missing ``predict`` methods, or typos in
    ``agentloop.agent_kwargs`` fail fast before GPU workers allocate resources.
    """

    AGENT_CLASS_ALIASES: Mapping[str, str] = MappingProxyType(
        {
            "qwen": "mm_agents.qwen:QwenAgent",
            "qwen3vl": "mm_agents.qwen3vl_agent:Qwen3VLAgent",
        }
    )
    CONVENIENCE_KWARG_KEYS: tuple[str, ...] = (
        "coordinate_type",
        "image_max",
        "fold_size",
        "history_n",
        "collapse_text",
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
        keepalive_timeout_s: float = 5.0,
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
        keepalive_timeout_s: float = 5.0,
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

        sampling_cfg = cfg.algorithm.sampling_params
        generate_timeout_s = float(
            cfg.session_server.get("generate_timeout_s", 600.0)
            if cfg.get("session_server", None) is not None
            else 600.0
        )
        return cls(
            agent_class_spec=str(
                loop_cfg.get("agent_class", "mm_agents.qwen:QwenAgent")
            ),
            official_agent_repo=loop_cfg.get("official_agent_repo", None),
            model_name=os.path.basename(str(cfg.rollout.model.model_path)),
            temperature=float(sampling_cfg.get("temperature", 1.0)),
            top_p=float(sampling_cfg.get("top_p", 1.0)),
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
        agent_cls = getattr(module, class_name, None)
        if agent_cls is None or not inspect.isclass(agent_cls):
            raise ImportError(
                f"Could not find class {class_name!r} in module {module_name!r} "
                f"(official_agent_repo={official_agent_repo!r})."
            )
        if not callable(getattr(agent_cls, "predict", None)):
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
            getattr(agent_module, "__name__", ""),
            "mm_agents.qwen.main",
            "mm_agents.qwen.history",
        ):
            if not module_name:
                continue
            loaded_module = sys.modules.get(module_name)
            if loaded_module is not None and hasattr(
                loaded_module, "dump_debug_messages"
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
        """Return ``(accepted_params, accepts_var_keyword, required_params)``."""
        try:
            signature = inspect.signature(agent_cls.__init__)
        except (TypeError, ValueError):
            return frozenset(), True, frozenset()
        accepted: set[str] = set()
        required: set[str] = set()
        accepts_var_keyword = False
        for param_name, param in signature.parameters.items():
            if param_name == "self":
                continue
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                accepts_var_keyword = True
            elif param.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                accepted.add(param_name)
                if param.default is inspect.Parameter.empty:
                    required.add(param_name)
        return frozenset(accepted), accepts_var_keyword, frozenset(required)

    def _validate_explicit_kwargs(self, explicit_kwargs: Mapping[str, Any]) -> None:
        """Fail fast if ``agentloop.agent_kwargs`` contains unsupported keys."""
        if self._accepts_var_keyword or not explicit_kwargs:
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
                    if "text" in item and item["text"]:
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
        value = getattr(message, field_name, None)
        if value is not None:
            return value
        model_dump = getattr(message, "model_dump", None)
        if callable(model_dump):
            return model_dump().get(field_name)
        if isinstance(message, dict):
            return message.get(field_name)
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
        self, agent: Any, *, base_url: str, keepalive_timeout_s: float
    ) -> Optional[Callable[[], None]]:
        """Attach a zero-retry pooled OpenAI client to ``agent.call_llm``."""
        if not hasattr(agent, "call_llm") or not callable(agent.call_llm):
            return None

        import httpx
        from openai import APIStatusError, BadRequestError, OpenAI

        http_client = httpx.Client(
            timeout=httpx.Timeout(self.timeout_s, connect=min(10.0, self.timeout_s)),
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
        default_temperature = self.temperature
        default_top_p = self.top_p
        extract_field = self._extract_message_field
        merge_reasoning = self._merge_reasoning_and_content

        def _rlinf_call_llm(_self: Any, payload: dict[str, Any], model: str) -> str:
            create_kwargs: dict[str, Any] = {
                "model": model or payload.get("model") or "policy",
                "messages": payload["messages"],
                "max_tokens": payload.get("max_tokens", default_max_tokens),
                "temperature": payload.get("temperature", default_temperature),
                "top_p": payload.get("top_p", default_top_p),
            }
            if payload.get("tools") is not None:
                create_kwargs["tools"] = payload["tools"]
            if payload.get("tool_choice") is not None:
                create_kwargs["tool_choice"] = payload["tool_choice"]
            if payload.get("stop") is not None:
                create_kwargs["stop"] = payload["stop"]
            extra_body = payload.get("extra_body")
            if extra_body:
                create_kwargs["extra_body"] = extra_body

            try:
                response = client.chat.completions.create(**create_kwargs)
            except BadRequestError as exc:
                error_code = getattr(exc, "code", None)
                body = getattr(exc, "body", None)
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

            choices = getattr(response, "choices", None)
            if not choices:
                return ""
            message = getattr(choices[0], "message", None)
            if message is None:
                return ""
            content = extract_field(message, "content")
            reasoning_content = extract_field(message, "reasoning_content")
            return merge_reasoning(content, reasoning_content)

        agent.call_llm = types.MethodType(_rlinf_call_llm, agent)

        def _close_client() -> None:
            try:
                client.close()
            except Exception:
                pass
            try:
                http_client.close()
            except Exception:
                pass

        return _close_client

    def create(
        self,
        base_url: str,
        *,
        keepalive_timeout_s: Optional[float] = None,
    ) -> tuple[Any, Optional[Callable[[], None]]]:
        """Instantiate one official OSWorld agent bound to a Session Server URL."""
        agent = self.agent_cls(**self._build_init_kwargs(base_url))
        close_fn: Optional[Callable[[], None]] = None
        if self.wrap_call_llm:
            effective_keepalive = (
                self.keepalive_timeout_s
                if keepalive_timeout_s is None
                else float(keepalive_timeout_s)
            )
            close_fn = self._bind_rlinf_openai_client(
                agent,
                base_url=base_url,
                keepalive_timeout_s=effective_keepalive,
            )
        if hasattr(agent, "reset") and callable(agent.reset):
            try:
                agent.reset(self._silent_logger())
            except TypeError:
                agent.reset()
        return agent, close_fn


class OSWorldAgentLoopWorker(MultiAgentLoopWorker):
    """Drive official OSWorld agents over Session Server ``/v1/chat/completions``.

    Reuses :class:`OSWorldEnvToolWorker` (HTTP Warm Pool) for VM lifecycle and
    reward evaluation while delegating prompt construction, screenshot
    resizing/folding, and action parsing entirely to the configured official
    OSWorld agent class (for example ``mm_agents.qwen:QwenAgent``).
    """

    TERMINAL_ACTIONS: frozenset[str] = frozenset({"DONE", "FAIL"})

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
        self.step_pause_s = float(cfg.tools.osworld.get("step_pause_s", 2.0))
        self.tool_worker_name = str(loop_cfg.get("osworld_tool_worker_name", "osworld"))

    @classmethod
    def validate_osworld_cfg(cls, cfg: DictConfig) -> OfficialOSWorldAgentFactory:
        """Validate OSWorld agent-loop and Warm Pool config fail-fast at startup."""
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

        tools_cfg = cfg.get("tools", None)
        osworld_tools_cfg = (
            tools_cfg.get("osworld", None) if tools_cfg is not None else None
        )
        if osworld_tools_cfg is None:
            raise ValueError(
                "OSWorldAgentLoopWorker requires tools.osworld configuration "
                "with at least one Warm Pool server_url."
            )
        OSWorldEnvToolWorker._parse_server_urls(osworld_tools_cfg)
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

    def _env_channel(self):
        return self.tool_channel_info_map[self.tool_worker_name].input_channel

    async def _call_env_tool(self, request: ToolChannelRequest) -> ToolChannelResponse:
        await self._env_channel().put(request, async_op=True).async_wait()
        return await self.tool_worker_output_channel.get(
            request.session_id, async_op=True
        ).async_wait()

    async def _start_env_session(
        self, env_session_id: str, task_spec: dict[str, Any]
    ) -> dict[str, Any]:
        resp = await self._call_env_tool(
            ToolChannelRequest(
                session_id=env_session_id,
                request_type="session_start",
                tool_args=task_spec,
            )
        )
        if not resp.success:
            raise GroupDiscarded(f"osworld_session_start_failed: {resp.result}")
        return resp.result

    async def _step_env_session(
        self, env_session_id: str, actions: list[str]
    ) -> dict[str, Any]:
        resp = await self._call_env_tool(
            ToolChannelRequest(
                session_id=env_session_id,
                request_type="execute",
                tool_name="osworld_step",
                tool_args={"actions": actions, "pause": self.step_pause_s},
            )
        )
        if not resp.success:
            raise GroupDiscarded(f"osworld_step_failed: {resp.result}")
        return resp.result

    async def _evaluate_env_session(self, env_session_id: str) -> dict[str, Any]:
        resp = await self._call_env_tool(
            ToolChannelRequest(
                session_id=env_session_id,
                request_type="execute",
                tool_name="osworld_evaluate",
            )
        )
        if not resp.success:
            raise GroupDiscarded(f"osworld_evaluate_failed: {resp.result}")
        return resp.result

    async def _end_env_session(self, env_session_id: str) -> None:
        try:
            await self._call_env_tool(
                ToolChannelRequest(
                    session_id=env_session_id,
                    request_type="session_end",
                )
            )
        except Exception as exc:
            self.log_warning(
                f"Failed to release OSWorld env session {env_session_id}: {exc}"
            )

    def _build_agent(self, base_url: str) -> tuple[Any, Optional[Callable[[], None]]]:
        keepalive_timeout_s = (
            self.session_server_client.keepalive_timeout_s
            if self.session_server_client is not None
            else 5.0
        )
        return self.agent_factory.create(
            base_url, keepalive_timeout_s=keepalive_timeout_s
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
        """Run one OSWorld episode with an official OSWorld agent."""
        del input_ids
        assert self.session_server_client is not None, (
            "OSWorldAgentLoopWorker requires an active session_server_client"
        )
        task_spec = json.loads(answer) if isinstance(answer, str) else dict(answer)
        task_config = task_spec["task_config"]
        domain = str(task_spec.get("domain", "unknown"))
        task_id = str(task_spec.get("task_id", task_config.get("id", "unknown")))
        instruction = str(task_config.get("instruction", ""))

        env_session_id = (
            f"oswbb_{binding.group_id}_{binding.traj_index}_{uuid4().hex[:8]}"
        )
        base_url = self.session_server_client.session_base_url(
            binding.group_id, binding.session_id
        )
        env_start_attempted = False
        close_agent_client: Optional[Callable[[], None]] = None
        try:
            env_start_attempted = True
            start_data = await self._start_env_session(env_session_id, task_spec)
            current_screenshot = base64.b64decode(start_data["screenshot_b64"])

            agent, close_agent_client = self._build_agent(base_url)

            num_turns = 0
            consecutive_parse_errors = 0
            total_parse_errors = 0
            end_reason = "max_turns"
            is_end: dict[int, bool] = {}

            for turn_idx in range(self.max_turns):
                try:
                    raw_result = await asyncio.to_thread(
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
                    if num_turns > 0:
                        is_end[num_turns - 1] = True
                    break

                _response_text, actions = self._normalize_predict_output(raw_result)
                completed_turn_idx = num_turns
                num_turns += 1

                terminal_code = self._find_terminal_action(actions)
                if not actions:
                    consecutive_parse_errors += 1
                    total_parse_errors += 1
                else:
                    consecutive_parse_errors = 0

                if consecutive_parse_errors >= self.max_consecutive_parse_errors:
                    end_reason = "parse_error_limit"
                    is_end[completed_turn_idx] = True
                    break

                step_data = await self._step_env_session(env_session_id, actions)
                done = bool(step_data.get("done", False)) or (terminal_code is not None)
                is_last_turn = done or (turn_idx + 1 >= self.max_turns)
                is_end[completed_turn_idx] = is_last_turn
                if is_last_turn:
                    if done:
                        end_reason = f"terminal:{terminal_code or 'env_done'}"
                    break

                current_screenshot = base64.b64decode(step_data["screenshot_b64"])

            if num_turns == 0:
                raise GroupDiscarded(f"osworld_empty_trajectory:{end_reason}")

            if consecutive_parse_errors >= self.max_consecutive_parse_errors:
                reward = 0.0
            else:
                eval_data = await self._evaluate_env_session(env_session_id)
                reward = float(eval_data["reward"])

            self.log_info(
                f"[OSWorld] group={binding.group_id} traj={binding.traj_index} "
                f"domain={domain} task={task_id} turns={num_turns} "
                f"parse_errs={total_parse_errors} end={end_reason} reward={reward:.3f}"
            )

            close_fields = {
                "is_end": is_end,
                "extra_fields_train": {"idx_to_sub_traj": [0] * num_turns},
            }
            return None, close_fields, reward
        finally:
            if close_agent_client is not None:
                close_agent_client()
            if env_start_attempted:
                await asyncio.shield(self._end_env_session(env_session_id))
