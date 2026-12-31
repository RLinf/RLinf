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

"""OSWorld :class:`AgentEnv` backed by an injected Docker-in-KVM :class:`ContainerSandbox`."""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
import threading
import time
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, ClassVar

from rlinf.envs.agent_env import AgentEnv, ToolResult, tool
from rlinf.envs.env import EvalResult

from .adapter import OSWorldDesktopAdapter


@dataclass(frozen=True)
class OSWorldEnvConfig:
    """Validated runtime settings for :class:`OSWorldAgentEnv`."""

    osworld_repo: str | None = None
    client_password: str = "osworld-public-evaluation"
    screen_width: int = 1920
    screen_height: int = 1080
    os_type: str = "Ubuntu"
    setup_sleep_s: float = 5.0
    eval_sleep_s: float = 3.0
    step_pause_s: float = 2.0
    shared_url_cache_dir: str | None = None
    screenshot_ready_timeout_s: float = 30.0
    min_screenshot_bytes: int = 1000
    eval_network_retries: int = 3

    def __post_init__(self) -> None:
        if self.screen_width <= 0 or self.screen_height <= 0:
            raise ValueError(
                "Expected positive screen_width and screen_height, "
                f"got ({self.screen_width}, {self.screen_height})."
            )
        if self.setup_sleep_s < 0 or self.eval_sleep_s < 0 or self.step_pause_s < 0:
            raise ValueError(
                "Expected non-negative setup_sleep_s, eval_sleep_s, and step_pause_s, "
                f"got ({self.setup_sleep_s}, {self.eval_sleep_s}, {self.step_pause_s})."
            )
        if self.screenshot_ready_timeout_s <= 0:
            raise ValueError(
                "Expected positive screenshot_ready_timeout_s, "
                f"got {self.screenshot_ready_timeout_s!r}."
            )
        if self.min_screenshot_bytes < 0:
            raise ValueError(
                "Expected non-negative min_screenshot_bytes, "
                f"got {self.min_screenshot_bytes!r}."
            )
        if self.eval_network_retries < 1:
            raise ValueError(
                "Expected eval_network_retries >= 1, "
                f"got {self.eval_network_retries!r}."
            )

    @classmethod
    def from_cfg(cls, cfg: Any) -> OSWorldEnvConfig:
        """Build :class:`OSWorldEnvConfig` from a mapping, ``DictConfig``, or ``None``."""
        if cfg is None:
            return cls()
        if isinstance(cfg, cls):
            return cfg
        if not isinstance(cfg, Mapping):
            raise TypeError(
                f"Expected mapping or DictConfig for OSWorld env cfg, got {type(cfg).__name__}."
            )

        def _opt_str(key: str) -> str | None:
            raw = cfg.get(key)
            if raw is None:
                return None
            text = str(raw).strip()
            return text or None

        return cls(
            osworld_repo=_opt_str("osworld_repo"),
            client_password=str(
                cfg.get("client_password", cls.client_password) or cls.client_password
            ),
            screen_width=int(cfg.get("screen_width", cls.screen_width)),
            screen_height=int(cfg.get("screen_height", cls.screen_height)),
            os_type=str(cfg.get("os_type", cls.os_type) or cls.os_type),
            setup_sleep_s=float(cfg.get("setup_sleep_s", cls.setup_sleep_s)),
            eval_sleep_s=float(cfg.get("eval_sleep_s", cls.eval_sleep_s)),
            step_pause_s=float(cfg.get("step_pause_s", cls.step_pause_s)),
            shared_url_cache_dir=_opt_str("shared_url_cache_dir"),
            screenshot_ready_timeout_s=float(
                cfg.get("screenshot_ready_timeout_s", cls.screenshot_ready_timeout_s)
            ),
            min_screenshot_bytes=int(
                cfg.get("min_screenshot_bytes", cls.min_screenshot_bytes)
            ),
            eval_network_retries=int(
                cfg.get("eval_network_retries", cls.eval_network_retries)
            ),
        )


class OSWorldAgentEnv(AgentEnv):
    """OSWorld desktop environment backed by one injected VM sandbox.

    Runs OSWorld's synchronous ``PythonController`` and evaluator suite through
    :class:`EnvServer`'s tracked per-instance worker thread while delegating
    Docker-in-KVM container lifecycle management to :class:`ContainerSandbox`.
    """

    max_clients: ClassVar[int | None] = 1
    required_sandboxes: ClassVar[tuple[str, ...]] = ("vm",)

    def __init__(
        self,
        cfg: Any = None,
        *,
        controller_loader: Callable[[str | None], tuple[Any, Any, Any, Any]]
        | None = None,
    ) -> None:
        self._config = OSWorldEnvConfig.from_cfg(cfg)
        self._controller_loader = (
            controller_loader or OSWorldDesktopAdapter.load_osworld_modules
        )
        self._adapter: OSWorldDesktopAdapter | None = None
        self._bound_api_endpoint: str | None = None
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._active_setup_count = 0
        self._closed = False
        self._temp_cache_dir: str | None = None

    @staticmethod
    def _parse_host_port(endpoint: str, *, port_name: str) -> tuple[str, int]:
        parsed = urllib.parse.urlsplit(f"tcp://{endpoint}")
        if not parsed.hostname or parsed.port is None:
            raise ValueError(
                f"Expected '<host>:<port>' for OSWorld sandbox endpoint {port_name!r}, "
                f"got {endpoint!r}."
            )
        return parsed.hostname, int(parsed.port)

    def _resolve_cache_dir_base(self) -> str:
        vm_sandbox = self.sandboxes["vm"]
        if vm_sandbox.workdir is not None:
            return str(Path(vm_sandbox.workdir) / "osworld_cache")
        with self._state_lock:
            if self._temp_cache_dir is None:
                self._temp_cache_dir = tempfile.mkdtemp(prefix="rlinf-osworld-cache-")
            return self._temp_cache_dir

    def _ensure_adapter_sync(self) -> OSWorldDesktopAdapter:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("OSWorldAgentEnv is already closed.")
            vm_endpoints = self.endpoints.get("vm", {})
            api_endpoint = vm_endpoints.get("api")
            if not api_endpoint:
                raise ValueError(
                    "OSWorldAgentEnv requires a published 'api' port (container port 5000) "
                    f"on sandbox role 'vm'; found endpoints={vm_endpoints!r}."
                )
            if self._adapter is not None and self._bound_api_endpoint == api_endpoint:
                return self._adapter

        vm_ip, server_port = self._parse_host_port(api_endpoint, port_name="api")
        chromium_port = (
            self._parse_host_port(vm_endpoints["chromium"], port_name="chromium")[1]
            if "chromium" in vm_endpoints
            else 0
        )
        vlc_port = (
            self._parse_host_port(vm_endpoints["vlc"], port_name="vlc")[1]
            if "vlc" in vm_endpoints
            else 0
        )

        python_cls, setup_cls, metrics_mod, getters_mod = self._controller_loader(
            self._config.osworld_repo
        )
        adapter = OSWorldDesktopAdapter(
            vm_ip=vm_ip,
            server_port=server_port,
            chromium_port=chromium_port,
            vlc_port=vlc_port,
            cache_dir_base=self._resolve_cache_dir_base(),
            client_password=self._config.client_password,
            screen_width=self._config.screen_width,
            screen_height=self._config.screen_height,
            os_type=self._config.os_type,
            python_controller_cls=python_cls,
            setup_controller_cls=setup_cls,
            metrics_mod=metrics_mod,
            getters_mod=getters_mod,
            setup_sleep_s=self._config.setup_sleep_s,
            eval_sleep_s=self._config.eval_sleep_s,
            shared_url_cache_dir=self._config.shared_url_cache_dir,
            stop_event=self._stop_event,
        )
        # Guard against containers whose HTTP /screenshot returns 200 with an
        # empty body before X11 finishes initializing.
        adapter.wait_for_screenshot(
            timeout_s=self._config.screenshot_ready_timeout_s,
            min_bytes=self._config.min_screenshot_bytes,
        )
        adapter.disable_key_autorepeat()
        with self._state_lock:
            if self._closed:
                raise RuntimeError("OSWorldAgentEnv is already closed.")
            self._adapter = adapter
            self._bound_api_endpoint = api_endpoint
        return adapter

    def _require_adapter_sync(self) -> OSWorldDesktopAdapter:
        if self._adapter is None:
            raise RuntimeError(
                "OSWorldAgentEnv is not initialized; call reset() with a task sample first."
            )
        return self._adapter

    @staticmethod
    def _extract_task_spec(
        sample: Mapping[str, Any],
    ) -> tuple[dict[str, Any], str, str]:
        if "task_config" in sample:
            raw_task_config = sample["task_config"]
            if not isinstance(raw_task_config, Mapping):
                raise ValueError(
                    "Expected mapping for sample['task_config'], "
                    f"got {type(raw_task_config).__name__}."
                )
            task_config = dict(raw_task_config)
        elif "evaluator" in sample or "instruction" in sample:
            task_config = dict(sample)
        else:
            raise ValueError(
                "OSWorldAgentEnv.setup() requires sample['task_config'] (or a direct "
                f"OSWorld task_config mapping), got keys {sorted(sample)}."
            )
        domain = str(sample.get("domain", "unknown"))
        task_id = str(sample.get("task_id", task_config.get("id", "unknown")))
        return task_config, domain, task_id

    async def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Reset the VM sandbox, run :meth:`setup`, and signal cooperative stop on cancel."""
        with self._state_lock:
            if self._closed:
                raise RuntimeError("OSWorldAgentEnv is already closed.")
            self._stop_event.clear()
        try:
            return await super().reset(seed=seed, options=options)
        except asyncio.CancelledError:
            self.request_stop()
            raise

    def setup(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Configure the OSWorld desktop for ``sample`` and return initial screenshot bytes."""
        task_config, domain, task_id = self._extract_task_spec(sample)
        with self._state_lock:
            if self._closed:
                raise RuntimeError("OSWorldAgentEnv is already closed.")
            self._active_setup_count += 1
        try:
            adapter = self._ensure_adapter_sync()
            screenshot = adapter.setup_task(task_config)
        finally:
            temp_dir_to_clean: str | None = None
            with self._state_lock:
                self._active_setup_count -= 1
                if self._closed and self._active_setup_count == 0:
                    temp_dir_to_clean = self._temp_cache_dir
                    self._temp_cache_dir = None
            if temp_dir_to_clean is not None and os.path.exists(temp_dir_to_clean):
                shutil.rmtree(temp_dir_to_clean, ignore_errors=True)
        return {
            "screenshot": screenshot,
            "instruction": str(task_config.get("instruction", "")),
            "domain": domain,
            "task_id": task_id,
        }

    @staticmethod
    def _normalize_actions(
        action: Any, default_pause_s: float
    ) -> tuple[list[str], float]:
        if isinstance(action, Mapping):
            if "actions" not in action:
                raise ValueError(
                    "OSWorldAgentEnv.step() mapping action requires 'actions' or "
                    f"'tool', got keys {sorted(action)}."
                )
            raw_actions = action["actions"]
            raw_pause = action.get("pause", default_pause_s)
            pause_s = default_pause_s if raw_pause is None else float(raw_pause)
        elif isinstance(action, str):
            raw_actions = [action]
            pause_s = default_pause_s
        elif isinstance(action, Sequence) and not isinstance(
            action, (bytes, bytearray)
        ):
            raw_actions = action
            pause_s = default_pause_s
        else:
            raise ValueError(
                "OSWorldAgentEnv.step() expects {'actions': [...]}, action string/list, "
                f"or {{'tool': ..., 'arguments': {{...}}}}, got {type(action).__name__}."
            )

        if isinstance(raw_actions, str):
            actions = [raw_actions]
        elif isinstance(raw_actions, Sequence) and not isinstance(
            raw_actions, (bytes, bytearray)
        ):
            actions = [str(item) for item in raw_actions if item is not None]
        else:
            raise ValueError(
                "Expected sequence of action strings for 'actions', "
                f"got {type(raw_actions).__name__}."
            )
        if pause_s < 0:
            raise ValueError(f"Expected non-negative pause, got {pause_s!r}.")
        return actions, pause_s

    def _step_actions_sync(
        self, actions: list[str], pause_s: float
    ) -> tuple[bytes | None, bool, int]:
        adapter = self._require_adapter_sync()
        return adapter.step_actions(actions, pause_s)

    async def step(
        self, action: Any
    ) -> tuple[dict[str, Any] | Any, float, bool, bool, dict[str, Any]]:
        """Execute OSWorld desktop actions or dispatch a registered ``@tool``."""
        if isinstance(action, Mapping) and "tool" in action:
            return await super().step(action)

        actions, pause_s = self._normalize_actions(action, self._config.step_pause_s)
        screenshot, done, executed = await self._call_maybe_async(
            self._step_actions_sync, actions, pause_s
        )
        return (
            {"screenshot": screenshot},
            0.0,
            done,
            False,
            {"done": done, "executed": executed},
        )

    def evaluate(self, sample: dict[str, Any] | None = None) -> EvalResult:
        """Grade the current OSWorld desktop state on the trusted server side."""
        del sample
        start_ts = time.monotonic()
        adapter = self._require_adapter_sync()
        reward = float(
            adapter.evaluate(network_retries=self._config.eval_network_retries)
        )
        elapsed_s = round(time.monotonic() - start_ts, 3)
        return EvalResult(
            reward=reward,
            success=reward > 0.0,
            info={"eval_time_s": elapsed_s},
        )

    @tool(
        name="execute_actions",
        description=(
            "Execute OSWorld desktop action commands (PyAutoGUI Python snippets, "
            "WAIT, DONE, or FAIL) and return the updated desktop screenshot."
        ),
    )
    def execute_actions(
        self,
        actions: Annotated[
            list[str],
            "Ordered OSWorld action strings (PyAutoGUI Python snippets, WAIT, DONE, or FAIL).",
        ],
        pause: Annotated[
            float | None,
            "Optional pause in seconds after executing actions (defaults to env step_pause_s).",
        ] = None,
    ) -> ToolResult:
        """MCP tool executing one or more OSWorld actions and returning a PNG image."""
        pause_s = self._config.step_pause_s if pause is None else float(pause)
        if pause_s < 0:
            raise ValueError(f"Expected non-negative pause, got {pause_s!r}.")

        adapter = self._require_adapter_sync()
        screenshot, done, executed = adapter.step_actions(actions, pause_s)
        structured = {"done": done, "executed": executed}
        if screenshot is None:
            return ToolResult.text(
                "Episode terminated.",
                structured_content=structured,
                terminated=done,
                info=structured,
            )
        return ToolResult.image(
            screenshot,
            mime_type="image/png",
            text=f"Executed {executed} action(s).",
            structured_content=structured,
            terminated=done,
            info=structured,
        )

    @tool(
        name="get_screenshot",
        description="Capture the current OSWorld desktop screenshot as a PNG image.",
        annotations={"readOnlyHint": True},
    )
    def get_screenshot(self) -> ToolResult:
        """MCP tool returning the current desktop screenshot."""
        adapter = self._require_adapter_sync()
        screenshot = adapter.capture_screenshot()
        return ToolResult.image(screenshot, mime_type="image/png")

    def request_stop(self) -> None:
        """Cooperatively interrupt pending waits or retry loops on cancellation."""
        self._stop_event.set()

    def close(self) -> None:
        """Signal cooperative stop and safely clean up any temporary cache directory."""
        self._stop_event.set()
        temp_dir_to_clean: str | None = None
        with self._state_lock:
            self._closed = True
            self._adapter = None
            self._bound_api_endpoint = None
            if self._active_setup_count == 0:
                temp_dir_to_clean = self._temp_cache_dir
                self._temp_cache_dir = None
        if temp_dir_to_clean is not None and os.path.exists(temp_dir_to_clean):
            shutil.rmtree(temp_dir_to_clean, ignore_errors=True)


__all__ = ["OSWorldAgentEnv", "OSWorldEnvConfig"]
