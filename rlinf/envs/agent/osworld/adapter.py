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

"""DesktopEnv-compatible OSWorld controller and evaluator adapter."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sys
import threading
import time
import zlib
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar
from uuid import NAMESPACE_URL, uuid4, uuid5

logger = logging.getLogger(__name__)


class OSWorldDesktopAdapter:
    """Bridge OSWorld ``SetupController``, ``PythonController``, and evaluators.

    Exposes the attribute surface expected by ``desktop_env.evaluators.getters``
    (``vm_ip``, ``server_port``, ``chromium_port``, ``vlc_port``, ``controller``,
    ``setup_controller``, ``cache_dir``, ``current_use_proxy``,
    ``is_environment_used``, ``vm_platform``, and ``vm_machine``) while keeping
    container lifecycle management in :class:`ContainerSandbox`.
    """

    DISABLE_AUTOREPEAT_SCRIPT: ClassVar[str] = """import json, os, re, subprocess
def run(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=5,
                                env=dict(os.environ, LC_ALL='C'))
        return result.returncode == 0, result.stdout
    except (OSError, subprocess.TimeoutExpired):
        return False, ''
persisted, _ = run(['gsettings', 'set', 'org.gnome.desktop.peripherals.keyboard', 'repeat', 'false'])
read_back, policy = run(['gsettings', 'get', 'org.gnome.desktop.peripherals.keyboard', 'repeat'])
persisted = persisted and read_back and policy.strip() == 'false'
run(['xset', 'r', 'off'])
queried, state = run(['xset', 'q'])
print(json.dumps({'x11_disabled': bool(queried and re.search(r'auto repeat:\\s*off\\b', state)),
                  'gnome_persisted': persisted}))
"""

    PYTHON_EVAL_RUNNER: ClassVar[str] = """import json, subprocess
proc = subprocess.run(
    ["python3", "/home/user/_rlinf_reward.py"],
    capture_output=True,
    text=True,
    timeout=90,
    cwd="/home/user",
)
print(json.dumps({
    "returncode": proc.returncode,
    "stdout": proc.stdout,
    "stderr": proc.stderr,
}))
"""

    _url_cache_lock_guard: ClassVar[threading.Lock] = threading.Lock()
    _url_cache_locks: ClassVar[dict[tuple[str, str], threading.Lock]] = {}

    def __init__(
        self,
        *,
        vm_ip: str,
        server_port: int,
        chromium_port: int,
        vlc_port: int,
        cache_dir_base: str,
        client_password: str,
        screen_width: int,
        screen_height: int,
        os_type: str,
        python_controller_cls: Any,
        setup_controller_cls: Any,
        metrics_mod: Any,
        getters_mod: Any,
        setup_sleep_s: float = 5.0,
        eval_sleep_s: float = 3.0,
        shared_url_cache_dir: str | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.vm_ip = vm_ip
        self.server_port = server_port
        self.chromium_port = chromium_port
        self.vlc_port = vlc_port
        self.cache_dir_base = cache_dir_base
        self.cache_dir = cache_dir_base
        self.client_password = client_password
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.os_type = os_type
        self.setup_sleep_s = float(setup_sleep_s)
        self.eval_sleep_s = float(eval_sleep_s)
        self.shared_url_cache_dir = shared_url_cache_dir
        self._stop_event = stop_event or threading.Event()

        self.enable_proxy = False
        self.current_use_proxy = False
        self.is_environment_used = False
        self.action_history: list[Any] = []
        self.task_id: str = ""
        self.instruction: str = ""
        self.config: list[dict[str, Any]] = []
        self.evaluator: dict[str, Any] = {}
        self._python_eval_path: str | None = None
        self.metric: Any = None
        self.metric_conj: str = "and"
        self.result_getter: Any = None
        self.expected_getter: Any = None
        self.metric_options: Any = {}
        self._metrics_mod = metrics_mod
        self._getters_mod = getters_mod

        os.makedirs(self.cache_dir_base, exist_ok=True)
        self.controller = python_controller_cls(
            vm_ip=self.vm_ip,
            server_port=self.server_port,
        )
        self.setup_controller = setup_controller_cls(
            vm_ip=self.vm_ip,
            server_port=self.server_port,
            chromium_port=self.chromium_port,
            vlc_port=self.vlc_port,
            cache_dir=self.cache_dir_base,
            client_password=self.client_password,
            screen_width=self.screen_width,
            screen_height=self.screen_height,
            os_type=self.os_type,
        )

    @staticmethod
    def load_osworld_modules(
        osworld_repo: str | None = None,
    ) -> tuple[Any, Any, Any, Any]:
        """Import OSWorld controller and evaluator modules from ``osworld_repo`` or ``sys.path``."""
        if osworld_repo is not None:
            repo_abs = os.path.abspath(os.path.expanduser(str(osworld_repo)))
            if not os.path.isdir(repo_abs):
                raise FileNotFoundError(
                    f"Expected existing directory for osworld_repo, got {repo_abs!r}."
                )
            if repo_abs not in sys.path:
                sys.path.insert(0, repo_abs)

        from desktop_env.controllers.python import PythonController
        from desktop_env.controllers.setup import SetupController
        from desktop_env.evaluators import getters, metrics

        return PythonController, SetupController, metrics, getters

    @staticmethod
    def parse_python_reward(stdout: str) -> float:
        """Parse ``REWARD: <float>`` or a trailing numeric line clamped to ``[0, 1]``."""
        matches = re.findall(
            r"(?:^|\n)\s*reward\s*:\s*([0-9]+(?:\.[0-9]+)?)",
            stdout,
            flags=re.IGNORECASE,
        )
        if matches:
            return max(0.0, min(1.0, float(matches[-1])))
        for line in reversed(stdout.splitlines()):
            stripped = line.strip()
            if not stripped:
                continue
            if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", stripped):
                return max(0.0, min(1.0, float(stripped)))
            break
        return 0.0

    @classmethod
    def prefetch_shared_url(
        cls,
        url: str,
        filename: str,
        shared_cache_dir: str,
        *,
        stop_event: threading.Event | None = None,
    ) -> str:
        """Atomically download ``url`` once into ``shared_cache_dir`` with per-file locking."""
        cache_root = os.path.abspath(shared_cache_dir)
        os.makedirs(cache_root, exist_ok=True)
        target = os.path.join(cache_root, filename)
        if os.path.exists(target) and os.path.getsize(target) > 0:
            return target
        lock_key = (cache_root, filename)
        with cls._url_cache_lock_guard:
            lock = cls._url_cache_locks.setdefault(lock_key, threading.Lock())
        with lock:
            if os.path.exists(target) and os.path.getsize(target) > 0:
                return target
            import requests

            tmp_path = f"{target}.{uuid4().hex[:8]}.tmp"
            last_exc: Exception | None = None
            for attempt in range(4):
                if stop_event is not None and stop_event.is_set():
                    raise RuntimeError("OSWorld URL prefetch stopped by cancellation.")
                try:
                    resp = requests.get(url, stream=True, timeout=(15, 180))
                    resp.raise_for_status()
                    with open(tmp_path, "wb") as handle:
                        for chunk in resp.iter_content(chunk_size=65536):
                            if stop_event is not None and stop_event.is_set():
                                raise RuntimeError(
                                    "OSWorld URL prefetch stopped by cancellation."
                                )
                            if chunk:
                                handle.write(chunk)
                    os.replace(tmp_path, target)
                    return target
                except Exception as exc:
                    last_exc = exc
                    if os.path.exists(tmp_path):
                        try:
                            os.remove(tmp_path)
                        except OSError:
                            pass
                    if stop_event is not None and stop_event.is_set():
                        raise
                    if attempt < 3:
                        if stop_event is not None:
                            stop_event.wait(1.5 * (attempt + 1))
                        else:
                            time.sleep(1.5 * (attempt + 1))
            raise RuntimeError(
                f"Failed to prefetch {url} after 4 attempts: {last_exc}"
            ) from last_exc

    def _check_stopped(self, phase: str) -> None:
        if self._stop_event.is_set():
            raise RuntimeError(f"OSWorld {phase} aborted by stop request.")

    def _sleep_interruptible(self, seconds: float, *, phase: str) -> None:
        if seconds <= 0:
            return
        if self._stop_event.wait(seconds):
            raise RuntimeError(f"OSWorld {phase} aborted by stop request.")

    @property
    def vm_platform(self) -> Any:
        return self.controller.get_vm_platform()

    @property
    def vm_machine(self) -> Any:
        return self.controller.get_vm_machine()

    @property
    def vm_screen_size(self) -> Any:
        return self.controller.get_vm_screen_size()

    @staticmethod
    def is_valid_png(data: bytes) -> bool:
        """Validate PNG signature, chunk framing, CRC32 checksums, and trailing IEND."""
        if len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n":
            return False
        offset = 8
        total = len(data)
        saw_ihdr = False
        while offset + 12 <= total:
            length = int.from_bytes(data[offset : offset + 4], "big")
            tag = data[offset + 4 : offset + 8]
            chunk_end = offset + 12 + length
            if chunk_end > total:
                return False
            if not saw_ihdr:
                if tag != b"IHDR" or length != 13:
                    return False
                saw_ihdr = True
            elif not all(65 <= byte <= 90 or 97 <= byte <= 122 for byte in tag):
                return False
            expected_crc = int.from_bytes(data[chunk_end - 4 : chunk_end], "big")
            actual_crc = zlib.crc32(data[offset + 4 : chunk_end - 4]) & 0xFFFFFFFF
            if actual_crc != expected_crc:
                return False
            offset = chunk_end
            if tag == b"IEND":
                return length == 0
        return False

    def capture_screenshot(
        self,
        *,
        retries: int = 3,
        retry_interval_s: float = 0.3,
    ) -> bytes:
        """Capture and return validated raw PNG screenshot bytes from the VM.

        Retries transient mid-write corrupt/truncated PNG responses occasionally
        served by the guest screenshot daemon under concurrent KVM I/O. Empty
        responses fail immediately because upstream ``PythonController.get_screenshot``
        already performs its own multi-attempt HTTP retry loop.
        """
        attempts = max(1, int(retries))
        last_reason = "empty response"
        for attempt in range(attempts):
            self._check_stopped("screenshot")
            raw = self.controller.get_screenshot()
            if not raw:
                raise RuntimeError(
                    "Empty screenshot returned by OSWorld VM controller."
                )
            data = bytes(raw)
            if self.is_valid_png(data):
                return data
            last_reason = f"corrupt or truncated PNG ({len(data)} bytes)"
            logger.warning(
                "OSWorld VM %s:%s returned %s (attempt %d/%d).",
                self.vm_ip,
                self.server_port,
                last_reason,
                attempt + 1,
                attempts,
            )
            if attempt + 1 < attempts:
                self._sleep_interruptible(retry_interval_s, phase="screenshot")
        raise RuntimeError(
            f"Invalid screenshot returned by OSWorld VM controller after "
            f"{attempts} attempts: {last_reason}."
        )

    def wait_for_screenshot(
        self,
        *,
        timeout_s: float = 30.0,
        min_bytes: int = 1000,
        interval_s: float = 0.5,
    ) -> bytes:
        """Poll ``get_screenshot`` until the VM returns a valid non-empty PNG image."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        last_err: str | None = None
        while True:
            self._check_stopped("wait_for_screenshot")
            try:
                screenshot = self.controller.get_screenshot()
                if screenshot:
                    data = bytes(screenshot)
                    if len(data) >= min_bytes and self.is_valid_png(data):
                        return data
                    last_err = (
                        f"received {len(data)} bytes "
                        f"(expected >= {min_bytes} valid PNG)"
                    )
                else:
                    last_err = f"received 0 bytes (expected >= {min_bytes} valid PNG)"
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"OSWorld VM at {self.vm_ip}:{self.server_port} failed to return "
                    f"a valid screenshot within {timeout_s:g}s (last error: {last_err})."
                )
            self._sleep_interruptible(
                min(interval_s, remaining), phase="wait_for_screenshot"
            )

    def disable_key_autorepeat(self) -> None:
        """Best-effort disable X11/GNOME keyboard autorepeat on Linux guests."""
        if self.os_type.lower() not in {"ubuntu", "linux"}:
            return
        try:
            result = self.controller.execute_python_command(
                self.DISABLE_AUTOREPEAT_SCRIPT
            )
            if (
                not isinstance(result, dict)
                or result.get("status") != "success"
                or result.get("returncode") != 0
            ):
                logger.warning(
                    "Guest autorepeat script returned unexpected result: %r", result
                )
                return
            status = json.loads(result.get("output", "{}"))
            if not status.get("x11_disabled"):
                logger.warning(
                    "Could not verify X11 key autorepeat disabled: %r", status
                )
        except Exception as exc:
            logger.warning("Could not disable key autorepeat: %s", exc)

    def _set_evaluator_info(self, task_config: dict[str, Any]) -> None:
        self.evaluator = task_config["evaluator"]
        if self.evaluator.get("type") == "python":
            local_path = self.evaluator.get("local_path")
            if not local_path:
                raise ValueError(
                    "OSWorld python evaluator requires 'local_path'; remote 'url' "
                    "scripts are not supported."
                )
            self._python_eval_path = str(local_path)
            self.metric = None
            self.result_getter = None
            self.expected_getter = None
            self.metric_options = {}
            return
        self._python_eval_path = None
        func_cfg = self.evaluator["func"]
        if func_cfg == "infeasible":
            self.metric = None
            self.result_getter = None
            self.expected_getter = None
            self.metric_options = {}
            return
        if isinstance(func_cfg, list):
            self.metric = [getattr(self._metrics_mod, fn) for fn in func_cfg]
        else:
            self.metric = getattr(self._metrics_mod, func_cfg)
        self.metric_conj = self.evaluator.get("conj", "and")

        raw_result = self.evaluator.get("result")
        if isinstance(func_cfg, list):
            if not isinstance(raw_result, list) or len(raw_result) != len(self.metric):
                raise ValueError(
                    "OSWorld evaluator requires a 'result' list matching 'func' length "
                    f"({len(self.metric)}), got {raw_result!r}."
                )
            getters_list: list[Any] = []
            for idx, res in enumerate(raw_result):
                if not isinstance(res, Mapping) or not res.get("type"):
                    raise ValueError(
                        f"OSWorld evaluator result[{idx}] requires a mapping with "
                        f"'type', got {res!r}."
                    )
                getters_list.append(getattr(self._getters_mod, f"get_{res['type']}"))
            self.result_getter = getters_list
        else:
            if not isinstance(raw_result, Mapping) or not raw_result.get("type"):
                raise ValueError(
                    "OSWorld evaluator requires a non-empty 'result' mapping with "
                    f"'type' for metric {func_cfg!r}, got {raw_result!r}."
                )
            self.result_getter = getattr(self._getters_mod, f"get_{raw_result['type']}")

        if "expected" in self.evaluator and len(self.evaluator["expected"]) > 0:
            exp_cfg = self.evaluator["expected"]
            if isinstance(exp_cfg, list):
                self.expected_getter = [
                    getattr(self._getters_mod, f"get_{exp['type']}") if exp else None
                    for exp in exp_cfg
                ]
            else:
                self.expected_getter = getattr(
                    self._getters_mod, f"get_{exp_cfg['type']}"
                )
        else:
            self.expected_getter = (
                [None] * len(self.metric) if isinstance(self.metric, list) else None
            )

        if isinstance(self.evaluator.get("options", {}), list):
            self.metric_options = [
                opt if opt else {} for opt in self.evaluator["options"]
            ]
        elif "options" in self.evaluator:
            self.metric_options = self.evaluator["options"]
        elif isinstance(self.metric, list):
            self.metric_options = [{}] * len(self.metric)
        else:
            self.metric_options = {}

        if isinstance(func_cfg, list):
            if not (
                len(self.metric)
                == len(self.result_getter)
                == len(self.expected_getter)
                == len(self.metric_options)
            ):
                raise ValueError(
                    "Evaluator list fields (func, result, expected, options) must "
                    "have matching lengths."
                )

    def _populate_download_cache(self, config_steps: list[dict[str, Any]]) -> None:
        if not self.shared_url_cache_dir:
            return
        for step in config_steps:
            if step.get("type") != "download":
                continue
            params = step.get("parameters") or {}
            for item in params.get("files") or []:
                url = item.get("url")
                path = item.get("path")
                if not url or not path:
                    continue
                fname = f"{uuid5(NAMESPACE_URL, url)}_{os.path.basename(path)}"
                dst = os.path.join(self.cache_dir, fname)
                if os.path.exists(dst):
                    continue
                src = self.prefetch_shared_url(
                    url,
                    fname,
                    self.shared_url_cache_dir,
                    stop_event=self._stop_event,
                )
                try:
                    os.symlink(src, dst)
                except FileExistsError:
                    pass
                except OSError:
                    shutil.copy2(src, dst)

    def setup_task(self, task_config: dict[str, Any]) -> bytes:
        """Initialize one OSWorld task on the VM and return initial PNG screenshot bytes."""
        self._check_stopped("setup")
        self.action_history.clear()
        self.task_id = str(task_config.get("id", "unknown"))
        self.instruction = str(task_config.get("instruction", ""))
        self.config = list(task_config.get("config", []) or [])
        self.current_use_proxy = False
        self.cache_dir = os.path.join(self.cache_dir_base, self.task_id)
        os.makedirs(self.cache_dir, exist_ok=True)
        self._set_evaluator_info(task_config)
        self.setup_controller.reset_cache_dir(self.cache_dir)

        if self.config:
            self._populate_download_cache(self.config)
            self._check_stopped("setup")
            self.is_environment_used = True
            ok = self.setup_controller.setup(self.config, False)
            if not ok:
                raise RuntimeError(
                    f"SetupController.setup returned False for task {self.task_id!r}."
                )
            self._sleep_interruptible(self.setup_sleep_s, phase="setup")

        return self.capture_screenshot()

    @staticmethod
    def _is_fail_action(action: Any) -> bool:
        if isinstance(action, str):
            return action.strip().upper() == "FAIL"
        if isinstance(action, dict):
            return str(action.get("action_type", "")).strip().upper() == "FAIL"
        return False

    def step_actions(
        self, actions: Sequence[str], pause: float
    ) -> tuple[bytes | None, bool, int]:
        """Execute ``actions`` sequentially on the VM and return ``(screenshot, done, count)``."""
        self._check_stopped("step")
        self.is_environment_used = True
        done = False
        executed = 0

        for idx, action in enumerate(actions):
            self._check_stopped("step")
            executed += 1
            normalized = action.strip().upper() if isinstance(action, str) else ""
            if normalized == "WAIT":
                self.action_history.append("WAIT")
                self.controller.execute_action("WAIT")
            elif normalized == "FAIL":
                self.action_history.append("FAIL")
                self.controller.execute_action("FAIL")
                done = True
                break
            elif normalized == "DONE":
                self.action_history.append("DONE")
                self.controller.execute_action("DONE")
                done = True
                break
            else:
                self.action_history.append(action)
                self.controller.execute_python_command(action)
            if idx < len(actions) - 1 and pause > 0:
                self._sleep_interruptible(min(0.3, pause), phase="step")

        if done:
            return None, True, executed

        if executed > 0 and pause > 0:
            self._sleep_interruptible(pause, phase="step")

        return self.capture_screenshot(), False, executed

    def _evaluate_once(self) -> float:
        self._sleep_interruptible(self.eval_sleep_s, phase="evaluate")
        postconfig = self.evaluator.get("postconfig", [])
        if postconfig:
            self.is_environment_used = True
            if self.setup_controller.setup(postconfig, self.enable_proxy) is False:
                raise RuntimeError("Postconfig setup failed.")

        if self.evaluator.get("func") == "infeasible":
            if self.action_history and self._is_fail_action(self.action_history[-1]):
                return 1.0
            return 0.0

        if self.action_history and self._is_fail_action(self.action_history[-1]):
            return 0.0

        if self._python_eval_path:
            if not os.path.exists(self._python_eval_path):
                raise FileNotFoundError(
                    f"Python evaluator script not found: {self._python_eval_path}"
                )
            ok = self.setup_controller.setup(
                [
                    {
                        "type": "upload_file",
                        "parameters": {
                            "files": [
                                {
                                    "local_path": self._python_eval_path,
                                    "path": "/home/user/_rlinf_reward.py",
                                }
                            ]
                        },
                    }
                ],
                False,
            )
            if ok is False:
                raise RuntimeError(
                    f"Failed to upload python evaluator script: {self._python_eval_path}"
                )
            raw = self.controller.execute_python_command(self.PYTHON_EVAL_RUNNER)
            if not isinstance(raw, dict) or raw.get("status") != "success":
                logger.warning(
                    "Python evaluator execution failed for %s: %r", self.task_id, raw
                )
                return 0.0
            try:
                payload = json.loads(raw.get("output") or "{}")
            except json.JSONDecodeError:
                logger.warning(
                    "Python evaluator returned non-JSON wrapper for %s: %r",
                    self.task_id,
                    (raw.get("output") or "")[:400],
                )
                return 0.0
            stdout = str(payload.get("stdout") or "")
            if payload.get("returncode", 0) != 0:
                logger.warning(
                    "Python evaluator rc=%s for %s stderr=%s",
                    payload.get("returncode"),
                    self.task_id,
                    str(payload.get("stderr") or "")[:400],
                )
            return self.parse_python_reward(stdout)

        if isinstance(self.metric, list):
            results: list[float] = []
            for idx, metric_fn in enumerate(self.metric):
                try:
                    res_cfg = self.evaluator["result"][idx]
                    result_state = self.result_getter[idx](self, res_cfg)
                except FileNotFoundError:
                    if self.metric_conj == "and":
                        return 0.0
                    results.append(0.0)
                    continue

                if (
                    "expected" in self.evaluator
                    and self.expected_getter
                    and self.evaluator["expected"]
                    and self.expected_getter[idx] is not None
                ):
                    expected_state = self.expected_getter[idx](
                        self, self.evaluator["expected"][idx]
                    )
                    score = float(
                        metric_fn(
                            result_state, expected_state, **self.metric_options[idx]
                        )
                    )
                else:
                    score = float(metric_fn(result_state, **self.metric_options[idx]))

                if self.metric_conj == "and" and score == 0.0:
                    return 0.0
                if self.metric_conj == "or" and score == 1.0:
                    return 1.0
                results.append(score)

            if not results:
                return 0.0
            return (
                sum(results) / len(results)
                if self.metric_conj == "and"
                else max(results)
            )

        try:
            result_state = self.result_getter(self, self.evaluator["result"])
        except FileNotFoundError:
            return 0.0

        if (
            "expected" in self.evaluator
            and self.expected_getter
            and self.evaluator["expected"]
        ):
            expected_state = self.expected_getter(self, self.evaluator["expected"])
            return float(
                self.metric(result_state, expected_state, **self.metric_options)
            )
        return float(self.metric(result_state, **self.metric_options))

    def evaluate(self, *, network_retries: int = 3) -> float:
        """Grade the current VM state, retrying transient network errors."""
        attempts = max(1, int(network_retries))
        retryable_types: tuple[type[BaseException], ...] = (
            ConnectionError,
            TimeoutError,
        )
        try:
            import requests

            retryable_types = (
                requests.exceptions.RequestException,
                ConnectionError,
                TimeoutError,
            )
        except ImportError:
            pass

        last_exc: Exception | None = None
        for attempt in range(attempts):
            self._check_stopped("evaluate")
            try:
                return self._evaluate_once()
            except retryable_types as exc:
                last_exc = exc
                logger.warning(
                    "OSWorld evaluate transient error for %s (attempt %d/%d): %s",
                    self.task_id,
                    attempt + 1,
                    attempts,
                    exc,
                )
                if attempt + 1 < attempts:
                    self._sleep_interruptible(2.0 * (attempt + 1), phase="evaluate")
        assert last_exc is not None
        raise last_exc


__all__ = ["OSWorldDesktopAdapter"]
