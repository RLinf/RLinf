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

"""Thin ``rlinf install`` wrapper backed by ``requirements/install.sh``."""

from __future__ import annotations

import difflib
import json
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, TextIO

from .launcher import LaunchPlanner
from .shell import ShellHookManager


@dataclass(frozen=True)
class InstallOptions:
    """Supported install targets and option values parsed from ``requirements/install.sh``."""

    targets: tuple[str, ...]
    models: tuple[str, ...]
    envs: tuple[str, ...]
    engines: tuple[str, ...]
    platforms: tuple[str, ...]


@dataclass(frozen=True)
class InstallPlan:
    """Resolved ``requirements/install.sh`` subprocess invocation."""

    target: str
    venv_dir: str
    script_path: Path
    repo_root: Path
    command: list[str]


class EnvironmentInstaller:
    """Parses, validates, and executes ``requirements/install.sh`` plans."""

    _ARRAY_RE = re.compile(
        r"^(SUPPORTED_(?:TARGETS|ENGINES|MODELS|ENVS|PLATFORMS))=\(([^)]*)\)",
        re.MULTILINE,
    )

    def __init__(self, repo_root: Path) -> None:
        self._repo_root = repo_root

    def load_options(self) -> InstallOptions:
        """Parse ``SUPPORTED_*`` arrays directly from ``requirements/install.sh``."""
        script = self._repo_root / "requirements/install.sh"
        if not script.is_file():
            raise FileNotFoundError(
                f"Installer script not found at '{script}'. Expected an RLinf checkout."
            )

        text = script.read_text(encoding="utf-8")
        parsed: dict[str, tuple[str, ...]] = {}
        for match in self._ARRAY_RE.finditer(text):
            key = match.group(1)
            parsed[key] = tuple(re.findall(r'"([^"]+)"', match.group(2)))

        return InstallOptions(
            targets=parsed.get("SUPPORTED_TARGETS", ("embodied", "agentic", "docs")),
            models=parsed.get("SUPPORTED_MODELS", ()),
            envs=parsed.get("SUPPORTED_ENVS", ()),
            engines=parsed.get("SUPPORTED_ENGINES", ()),
            platforms=parsed.get("SUPPORTED_PLATFORMS", ("nvidia",)),
        )

    @staticmethod
    def _validate_choice(flag: str, value: str | None, allowed: Sequence[str]) -> None:
        if value is None or not allowed or value in allowed:
            return
        close = difflib.get_close_matches(value, allowed, n=4, cutoff=0.45)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        raise ValueError(
            f"Unsupported {flag} '{value}'.{hint} "
            "Run 'rlinf install --list' to see all supported values."
        )

    def build_plan(
        self,
        *,
        target: str = "embodied",
        model: str | None = None,
        env: str | None = None,
        engine: str | None = None,
        venv: str | None = None,
        platform: str | None = None,
        python_version: str | None = None,
        torch_version: str | None = None,
        rocm_version: str | None = None,
        sglang_version: str | None = None,
        vllm_version: str | None = None,
        transformers_version: str | None = None,
        use_mirror: bool = False,
        paddle_gpu: bool = False,
        no_root: bool = False,
        no_flash_attn: bool = False,
        no_apex: bool = False,
        no_natten: bool = False,
        install_rlinf: bool = False,
        no_install_rlinf: bool = False,
        extra_args: Sequence[str] = (),
    ) -> InstallPlan:
        """Validate install options and build the ``requirements/install.sh`` command."""
        options = self.load_options()
        self._validate_choice("target", target, options.targets)
        self._validate_choice("--model", model, options.models)
        self._validate_choice("--env", env, options.envs)
        self._validate_choice("--engine", engine, options.engines)
        self._validate_choice("--platform", platform, options.platforms)

        if target != "embodied" and (model is not None or env is not None):
            raise ValueError(
                f"'--model' and '--env' apply only to target 'embodied', not '{target}'."
            )
        if install_rlinf and no_install_rlinf:
            raise ValueError(
                "Cannot pass both '--install-rlinf' and '--no-install-rlinf'."
            )

        script_path = self._repo_root / "requirements/install.sh"
        cmd: list[str] = ["bash", str(script_path), target]

        kv_flags: tuple[tuple[str, str | None], ...] = (
            ("--model", model),
            ("--env", env),
            ("--engine", engine),
            ("--venv", venv),
            ("--platform", platform),
            ("--python", python_version),
            ("--torch", torch_version),
            ("--rocm", rocm_version),
            ("--sglang", sglang_version),
            ("--vllm", vllm_version),
            ("--transformers", transformers_version),
        )
        for flag, val in kv_flags:
            if val is not None:
                cmd.extend([flag, val])

        bool_flags: tuple[tuple[str, bool], ...] = (
            ("--use-mirror", use_mirror),
            ("--paddle-gpu", paddle_gpu),
            ("--no-root", no_root),
            ("--no-flash-attn", no_flash_attn),
            ("--no-apex", no_apex),
            ("--no-natten", no_natten),
            ("--install-rlinf", install_rlinf),
            ("--no-install-rlinf", no_install_rlinf),
        )
        for flag, enabled in bool_flags:
            if enabled:
                cmd.append(flag)

        cmd.extend(extra_args)
        return InstallPlan(
            target=target,
            venv_dir=venv or ".venv",
            script_path=script_path,
            repo_root=self._repo_root,
            command=cmd,
        )

    @staticmethod
    def format_options(options: InstallOptions, *, as_json: bool = False) -> str:
        """Format supported install targets/models/envs/engines/platforms."""
        if as_json:
            payload = {
                "targets": list(options.targets),
                "models": list(options.models),
                "envs": list(options.envs),
                "engines": list(options.engines),
                "platforms": list(options.platforms),
            }
            return json.dumps(payload, indent=2) + "\n"

        lines = [
            f"Targets ({len(options.targets)}):    {', '.join(options.targets)}",
            f"Platforms ({len(options.platforms)}):  {', '.join(options.platforms)}",
            f"Engines ({len(options.engines)}):    {', '.join(options.engines)}",
            f"Models ({len(options.models)}):   {', '.join(options.models)}",
            f"Envs ({len(options.envs)}):     {', '.join(options.envs)}",
            "",
            "Examples:",
            "  rlinf install embodied --env maniskill_libero",
            "  rlinf install embodied --model openvla --env maniskill_libero",
            "  rlinf install agentic --engine sglang",
            "  rlinf install docs --venv .docs-venv",
        ]
        return "\n".join(lines) + "\n"

    @staticmethod
    def execute(
        plan: InstallPlan,
        *,
        dry_run: bool = False,
        auto_install_shell_hook: bool = True,
        stream: TextIO | None = None,
    ) -> int:
        """Execute ``plan`` in ``plan.repo_root`` or print the command on ``dry_run``."""
        out = sys.stdout if stream is None else stream
        if dry_run:
            out.write(f"# cwd: {plan.repo_root}\n")
            out.write(shlex.join(plan.command) + "\n")
            out.flush()
            return 0

        out.write(f"[rlinf] Installing target '{plan.target}' into '{plan.venv_dir}'\n")
        out.flush()

        start_time = time.monotonic()
        proc = subprocess.Popen(plan.command, cwd=plan.repo_root)

        prev_sigterm = None
        if threading.current_thread() is threading.main_thread():

            def _forward_sigterm(_signum, _frame) -> None:
                if proc.poll() is None:
                    proc.terminate()

            prev_sigterm = signal.signal(signal.SIGTERM, _forward_sigterm)

        rc = 1
        interrupted = False
        try:
            while True:
                try:
                    rc = proc.wait()
                    break
                except KeyboardInterrupt:
                    if not interrupted:
                        interrupted = True
                        if (
                            proc.poll() is None
                            and not LaunchPlanner.same_foreground_pgrp()
                        ):
                            proc.send_signal(signal.SIGINT)
                    else:
                        if proc.poll() is None:
                            proc.terminate()
                            try:
                                rc = proc.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                rc = proc.wait()
                        else:
                            rc = proc.returncode
                        break
        finally:
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

        rc = LaunchPlanner.normalize_returncode(rc)
        elapsed = time.monotonic() - start_time
        if rc == 0:
            if (
                not ShellHookManager.is_hook_active()
                and auto_install_shell_hook
                and not ShellHookManager.is_ci_environment()
                and ShellHookManager.is_interactive_tty()
            ):
                hook_res = ShellHookManager.install_hook()
                if hook_res.status in ("installed", "updated"):
                    assert hook_res.rc_path is not None and hook_res.shell is not None
                    reload_cmd = ShellHookManager.manual_reload_command(
                        hook_res.rc_path, hook_res.shell
                    )
                    verb = "Installed" if hook_res.status == "installed" else "Updated"
                    out.write(
                        f"[rlinf] {verb} {hook_res.shell} shell hook in {hook_res.rc_path} "
                        f"(enables in-shell activation for 'rlinf install' and 'rlinf use'; "
                        f"reload now with '{reload_cmd}').\n"
                    )
                elif hook_res.status in ("unsupported", "error"):
                    out.write(
                        "[rlinf] Shell hook could not be installed automatically "
                        f"({hook_res.detail}). Run 'rlinf shell-init <shell>' to set it up.\n"
                    )

            venv_path = Path(plan.venv_dir).expanduser()
            venv_path = (
                (plan.repo_root / venv_path).resolve()
                if not venv_path.is_absolute()
                else venv_path.resolve()
            )

            if (
                ShellHookManager.is_hook_active()
                and ShellHookManager.request_activation(venv_path)
            ):
                out.write(
                    f"[rlinf] Install complete in {elapsed:.1f}s. "
                    f"Activating '{plan.venv_dir}' in the current shell.\n"
                )
            else:
                activate_cmd = ShellHookManager.manual_activate_command(plan.venv_dir)
                default_venv = (plan.repo_root / ".venv").resolve()
                if venv_path == default_venv:
                    out.write(
                        f"[rlinf] Install complete in {elapsed:.1f}s. "
                        "You can run 'rlinf doctor' or 'rlinf train <recipe>' directly.\n"
                        f"[rlinf] To also use python/pytest in this shell, run: {activate_cmd}\n"
                    )
                else:
                    out.write(
                        f"[rlinf] Install complete in {elapsed:.1f}s.\n"
                        f"[rlinf] Run with '--venv {plan.venv_dir}' (e.g. 'rlinf doctor --venv {plan.venv_dir}'), "
                        f"or activate in this shell:\n  {activate_cmd}\n"
                    )
        else:
            out.write(f"[rlinf] Install failed (exit {rc}) after {elapsed:.1f}s.\n")
        out.flush()
        return rc
