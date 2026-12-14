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

"""Shell hook generation, rc-file installation, and ``rlinf use`` management.

Pure Python standard library so this module works identically inside both the
zero-dependency ``rlinf-cli`` package and ``rlinf.cli``.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, TextIO


@dataclass(frozen=True)
class ShellHookResult:
    """Outcome of installing or removing the ``rlinf`` shell hook."""

    shell: str | None
    rc_path: Path | None
    status: str  # installed | updated | already_installed | removed | not_found | unsupported | error
    detail: str = ""


class ShellHookManager:
    """Manages shell hook snippets, rc-file installation, and venv switching."""

    SUPPORTED_SHELLS: tuple[str, ...] = ("bash", "zsh", "fish", "pwsh")
    ACTIVATE_FILE_ENV: str = "RLINF_ACTIVATE_FILE"
    HOOK_START: str = "# >>> rlinf shell hook >>>"
    HOOK_END: str = "# <<< rlinf shell hook <<<"

    _HOOK_BLOCK_RE = re.compile(
        rf"\n?{re.escape(HOOK_START)}.*?{re.escape(HOOK_END)}\n?",
        re.DOTALL,
    )

    _POSIX_HOOK: str = f"""{HOOK_START}
rlinf() {{
  case "${{1:-}}" in
    use|install)
      local _rlinf_act_file=""
      local _rlinf_rc=0
      _rlinf_act_file="$(mktemp "${{TMPDIR:-/tmp}}/rlinf-activate.XXXXXX" 2>/dev/null || true)"
      if [ -n "$_rlinf_act_file" ]; then
        trap 'rm -f "$_rlinf_act_file"' INT
        {ACTIVATE_FILE_ENV}="$_rlinf_act_file" command rlinf "$@" || _rlinf_rc=$?
        trap - INT
        if [ "$_rlinf_rc" -eq 0 ] && [ -s "$_rlinf_act_file" ]; then
          local _rlinf_venv=""
          IFS= read -r _rlinf_venv < "$_rlinf_act_file" || true
          rm -f "$_rlinf_act_file"
          if [ -n "$_rlinf_venv" ] && [ -f "$_rlinf_venv/bin/activate" ]; then
            set --
            . "$_rlinf_venv/bin/activate"
          fi
        else
          rm -f "$_rlinf_act_file"
        fi
      else
        command rlinf "$@" || _rlinf_rc=$?
      fi
      return "$_rlinf_rc"
      ;;
    *)
      command rlinf "$@"
      ;;
  esac
}}
{HOOK_END}"""

    _FISH_HOOK: str = f"""{HOOK_START}
function rlinf --wraps=rlinf --description "RLinf CLI with venv activation for install/use"
    if test (count $argv) -ge 1; and contains -- $argv[1] use install
        set -l _rlinf_tmp /tmp
        if test -n "$TMPDIR"
            set _rlinf_tmp "$TMPDIR"
        end
        set -l _rlinf_act_file (mktemp "$_rlinf_tmp/rlinf-activate.XXXXXX" 2>/dev/null)
        if test -n "$_rlinf_act_file"
            begin
                set -lx {ACTIVATE_FILE_ENV} "$_rlinf_act_file"
                command rlinf $argv
            end
            set -l _rlinf_rc $status
            if test $_rlinf_rc -eq 0 -a -s "$_rlinf_act_file"
                set -l _rlinf_venv (string trim -- (cat "$_rlinf_act_file"))
                rm -f "$_rlinf_act_file"
                if test -n "$_rlinf_venv" -a -f "$_rlinf_venv/bin/activate.fish"
                    source "$_rlinf_venv/bin/activate.fish"
                end
            else
                rm -f "$_rlinf_act_file"
            end
            return $_rlinf_rc
        else
            command rlinf $argv
        end
    else
        command rlinf $argv
    end
end
{HOOK_END}"""

    _PWSH_HOOK: str = f"""{HOOK_START}
function rlinf {{
    $bin = (Get-Command rlinf -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
    if ($args.Count -eq 0 -or ($args[0] -ne "use" -and $args[0] -ne "install")) {{
        & $bin @args
        return
    }}
    $actFile = [System.IO.Path]::GetTempFileName()
    $prev = $env:{ACTIVATE_FILE_ENV}
    $env:{ACTIVATE_FILE_ENV} = $actFile
    $rc = 0
    try {{
        & $bin @args
        $rc = $LASTEXITCODE
        if ($rc -eq 0 -and (Test-Path $actFile)) {{
            $raw = Get-Content -Path $actFile -Raw -ErrorAction SilentlyContinue
            if ($raw) {{
                $venv = $raw.Trim()
                if ($venv) {{
                    foreach ($rel in @("Scripts/Activate.ps1", "Scripts/activate.ps1", "bin/Activate.ps1", "bin/activate.ps1")) {{
                        $script = Join-Path $venv $rel
                        if (Test-Path $script) {{
                            . $script
                            break
                        }}
                    }}
                }}
            }}
        }}
    }} finally {{
        if ($null -eq $prev) {{ Remove-Item Env:{ACTIVATE_FILE_ENV} -ErrorAction SilentlyContinue }} else {{ $env:{ACTIVATE_FILE_ENV} = $prev }}
        Remove-Item -Path $actFile -Force -ErrorAction SilentlyContinue
    }}
    $global:LASTEXITCODE = $rc
}}
{HOOK_END}"""

    _SHELL_SNIPPETS: dict[str, str] = {
        "bash": _POSIX_HOOK,
        "zsh": _POSIX_HOOK,
        "fish": _FISH_HOOK,
        "pwsh": _PWSH_HOOK,
        "powershell": _PWSH_HOOK,
    }

    @staticmethod
    def detect_shell(env: Mapping[str, str] | None = None) -> str | None:
        """Detect the active user shell from environment variables."""
        env_map = os.environ if env is None else env
        shell_path = env_map.get("SHELL", "")
        if shell_path:
            name = Path(shell_path).name.lower()
            if name.endswith(".exe"):
                name = name[:-4]
            if name in ("bash", "zsh", "fish"):
                return name
            if name in ("pwsh", "powershell"):
                return "pwsh"
        if os.name == "nt" or env_map.get("PSModulePath"):
            return "pwsh"
        return None

    @classmethod
    def is_hook_active(cls, env: Mapping[str, str] | None = None) -> bool:
        """Return ``True`` when invoked through the ``rlinf`` shell hook function."""
        env_map = os.environ if env is None else env
        return bool(env_map.get(cls.ACTIVATE_FILE_ENV))

    @staticmethod
    def is_ci_environment(env: Mapping[str, str] | None = None) -> bool:
        """Return ``True`` when running inside a CI environment."""
        env_map = os.environ if env is None else env
        return bool(env_map.get("CI") or env_map.get("GITHUB_ACTIONS"))

    @staticmethod
    def is_interactive_tty() -> bool:
        """Return ``True`` when both stdin and stdout are attached to an interactive TTY."""
        try:
            return bool(sys.stdin.isatty() and sys.stdout.isatty())
        except (OSError, ValueError, AttributeError):
            return False

    @classmethod
    def render_hook(cls, shell: str) -> str:
        """Return the shell hook function snippet for ``shell``."""
        snippet = cls._SHELL_SNIPPETS.get(shell.lower())
        if snippet is None:
            raise ValueError(
                f"Unsupported shell '{shell}'. Expected one of: {', '.join(cls.SUPPORTED_SHELLS)}."
            )
        return snippet + "\n"

    @classmethod
    def rc_path(
        cls,
        shell: str,
        *,
        home: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> Path:
        """Return the startup profile file path for ``shell``."""
        env_map = os.environ if env is None else env
        home_dir = Path.home() if home is None else home
        normalized = shell.lower()
        xdg = env_map.get("XDG_CONFIG_HOME")
        cfg_root = Path(xdg).expanduser() if xdg else home_dir / ".config"
        zdotdir = env_map.get("ZDOTDIR")

        bash_rc = home_dir / ".bashrc"
        if (
            normalized == "bash"
            and sys.platform == "darwin"
            and not bash_rc.exists()
            and (home_dir / ".bash_profile").exists()
        ):
            bash_rc = home_dir / ".bash_profile"

        pwsh_rc = (
            home_dir / "Documents" / "PowerShell" / "Microsoft.PowerShell_profile.ps1"
            if os.name == "nt"
            else cfg_root / "powershell" / "Microsoft.PowerShell_profile.ps1"
        )
        rc_map = {
            "bash": bash_rc,
            "zsh": (Path(zdotdir).expanduser() if zdotdir else home_dir) / ".zshrc",
            "fish": cfg_root / "fish" / "config.fish",
            "pwsh": pwsh_rc,
            "powershell": pwsh_rc,
        }
        target = rc_map.get(normalized)
        if target is None:
            raise ValueError(
                f"Unsupported shell '{shell}'. Expected one of: {', '.join(cls.SUPPORTED_SHELLS)}."
            )
        return target

    @classmethod
    def manual_activate_command(
        cls,
        venv_dir: Path | str,
        *,
        shell: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> str:
        """Format the manual activation command for ``venv_dir`` and ``shell``."""
        detected = shell or cls.detect_shell(env) or "bash"
        venv_str = str(venv_dir)
        if detected == "fish":
            return f"source {venv_str}/bin/activate.fish"
        if detected == "pwsh":
            venv_path = Path(venv_dir)
            for rel in (
                "Scripts/Activate.ps1",
                "Scripts/activate.ps1",
                "bin/activate.ps1",
                "bin/Activate.ps1",
            ):
                if (venv_path / rel).is_file():
                    return f". {venv_str}/{rel}"
            script = "Scripts/Activate.ps1" if os.name == "nt" else "bin/activate.ps1"
            return f". {venv_str}/{script}"
        return f"source {venv_str}/bin/activate"

    @staticmethod
    def manual_reload_command(rc_path: Path, shell: str) -> str:
        """Format the shell rc reload command for ``rc_path``."""
        return f". {rc_path}" if shell == "pwsh" else f"source {rc_path}"

    @classmethod
    def install_hook(
        cls,
        shell: str | None = None,
        *,
        home: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> ShellHookResult:
        """Idempotently install or update the ``rlinf`` shell hook in the user's rc file."""
        target_shell = shell or cls.detect_shell(env)
        if target_shell is None:
            return ShellHookResult(
                shell=None,
                rc_path=None,
                status="unsupported",
                detail=(
                    "Could not detect shell from $SHELL. Specify one explicitly: "
                    f"rlinf shell-init <{'|'.join(cls.SUPPORTED_SHELLS)}>"
                ),
            )

        hook_text = cls.render_hook(target_shell).rstrip("\n")
        rc: Path | None = None
        try:
            rc = cls.rc_path(target_shell, home=home, env=env)
            rc.parent.mkdir(parents=True, exist_ok=True)
            existing = rc.read_text(encoding="utf-8") if rc.exists() else ""
            match = cls._HOOK_BLOCK_RE.search(existing)
            if match:
                if match.group(0).strip("\n") == hook_text:
                    return ShellHookResult(
                        shell=target_shell, rc_path=rc, status="already_installed"
                    )
                updated = (
                    existing[: match.start()].rstrip("\n")
                    + ("\n\n" if existing[: match.start()].strip() else "")
                    + hook_text
                    + "\n"
                    + existing[match.end() :].lstrip("\n")
                )
                rc.write_text(updated, encoding="utf-8")
                return ShellHookResult(shell=target_shell, rc_path=rc, status="updated")

            prefix = existing.rstrip("\n")
            content = (prefix + "\n\n" if prefix else "") + hook_text + "\n"
            rc.write_text(content, encoding="utf-8")
            return ShellHookResult(shell=target_shell, rc_path=rc, status="installed")
        except (OSError, RuntimeError, UnicodeError) as exc:
            return ShellHookResult(
                shell=target_shell, rc_path=rc, status="error", detail=str(exc)
            )

    @classmethod
    def uninstall_hook(
        cls,
        shell: str | None = None,
        *,
        home: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> ShellHookResult:
        """Remove the ``rlinf`` shell hook block from the user's rc file."""
        target_shell = shell or cls.detect_shell(env)
        if target_shell is None:
            return ShellHookResult(
                shell=None,
                rc_path=None,
                status="unsupported",
                detail="Could not detect shell from $SHELL.",
            )

        rc: Path | None = None
        try:
            rc = cls.rc_path(target_shell, home=home, env=env)
            if not rc.exists():
                return ShellHookResult(
                    shell=target_shell, rc_path=rc, status="not_found"
                )
            existing = rc.read_text(encoding="utf-8")
            if not cls._HOOK_BLOCK_RE.search(existing):
                return ShellHookResult(
                    shell=target_shell, rc_path=rc, status="not_found"
                )
            cleaned = cls._HOOK_BLOCK_RE.sub("\n", existing).strip("\n")
            rc.write_text((cleaned + "\n") if cleaned else "", encoding="utf-8")
            return ShellHookResult(shell=target_shell, rc_path=rc, status="removed")
        except (OSError, RuntimeError, UnicodeError) as exc:
            return ShellHookResult(
                shell=target_shell, rc_path=rc, status="error", detail=str(exc)
            )

    @classmethod
    def request_activation(
        cls,
        venv_dir: Path,
        *,
        env: Mapping[str, str] | None = None,
    ) -> bool:
        """Write ``venv_dir`` to ``RLINF_ACTIVATE_FILE`` when the shell hook is active."""
        env_map = os.environ if env is None else env
        act_file = env_map.get(cls.ACTIVATE_FILE_ENV)
        if not act_file:
            return False
        try:
            Path(act_file).write_text(str(venv_dir.resolve()) + "\n", encoding="utf-8")
        except OSError:
            return False
        return True

    @staticmethod
    def _has_venv_python(venv_dir: Path) -> bool:
        py = (
            venv_dir / "Scripts" / "python.exe"
            if os.name == "nt"
            else venv_dir / "bin" / "python"
        )
        return py.is_file()

    @classmethod
    def resolve_venv_dir(
        cls,
        venv_arg: str | None,
        *,
        repo_root: Path | None = None,
    ) -> Path:
        """Resolve ``venv_arg`` (default ``.venv``) against cwd and optional ``repo_root``."""
        raw = venv_arg or ".venv"
        expanded = Path(raw).expanduser()
        candidates: list[Path] = []
        if expanded.is_absolute():
            candidates.append(expanded)
        else:
            candidates.append(Path.cwd() / expanded)
            if repo_root is not None:
                candidates.append(repo_root / expanded)

        for candidate in candidates:
            if cls._has_venv_python(candidate):
                return candidate.resolve()

        searched = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(
            f"Virtual environment '{raw}' not found (checked: {searched}). "
            f"Create it with 'rlinf install ... --venv {raw}'."
        )

    @classmethod
    def discover_venvs(cls, repo_root: Path | None = None) -> list[Path]:
        """List virtual environments matching ``.venv`` or ``.venv-*`` in cwd / repo root."""
        roots = [Path.cwd().resolve()]
        if repo_root is not None and repo_root.resolve() not in roots:
            roots.append(repo_root.resolve())

        found: list[Path] = []
        seen: set[Path] = set()
        for base in roots:
            if not base.is_dir():
                continue
            for entry in sorted(base.iterdir()):
                if not entry.is_dir():
                    continue
                if entry.name == ".venv" or entry.name.startswith(".venv"):
                    resolved = entry.resolve()
                    if resolved not in seen and cls._has_venv_python(resolved):
                        seen.add(resolved)
                        found.append(resolved)
        return found

    @classmethod
    def handle_shell_init(
        cls,
        *,
        shell: str | None = None,
        print_only: bool = False,
        uninstall: bool = False,
        stream: TextIO | None = None,
        err_stream: TextIO | None = None,
        home: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> int:
        """Execute ``rlinf shell-init`` (install by default, ``--print``, or ``--uninstall``)."""
        out = sys.stdout if stream is None else stream
        err = sys.stderr if err_stream is None else err_stream

        if print_only and uninstall:
            err.write("error: Cannot pass both '--print' and '--uninstall'.\n")
            err.flush()
            return 2

        if print_only:
            target_shell = shell or cls.detect_shell(env) or "bash"
            out.write(cls.render_hook(target_shell))
            out.flush()
            return 0

        if uninstall:
            result = cls.uninstall_hook(shell, home=home, env=env)
            if result.status == "removed":
                out.write(
                    f"[rlinf] Removed {result.shell} shell hook from {result.rc_path}.\n"
                )
                out.flush()
                return 0
            if result.status == "not_found":
                out.write(f"[rlinf] No shell hook found in {result.rc_path}.\n")
                out.flush()
                return 0
            err.write(f"error: Could not remove shell hook: {result.detail}\n")
            err.flush()
            return 2

        result = cls.install_hook(shell, home=home, env=env)
        if result.status in ("installed", "updated", "already_installed"):
            assert result.rc_path is not None and result.shell is not None
            reload_cmd = cls.manual_reload_command(result.rc_path, result.shell)
            if result.status == "already_installed":
                out.write(
                    f"[rlinf] Shell hook ({result.shell}) is already installed in {result.rc_path}.\n"
                )
            else:
                verb = "Installed" if result.status == "installed" else "Updated"
                out.write(
                    f"[rlinf] {verb} {result.shell} shell hook in {result.rc_path}.\n"
                )
            if not cls.is_hook_active(env):
                out.write(f"[rlinf] Activate in this shell now with:\n  {reload_cmd}\n")
            out.flush()
            return 0
        err.write(f"error: Could not install shell hook: {result.detail}\n")
        err.flush()
        return 2

    @classmethod
    def handle_use(
        cls,
        venv_arg: str | None = None,
        *,
        list_venvs: bool = False,
        auto_install_shell_hook: bool = True,
        repo_root: Path | None = None,
        stream: TextIO | None = None,
        err_stream: TextIO | None = None,
        home: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> int:
        """Execute ``rlinf use [venv]`` or ``rlinf use --list``."""
        out = sys.stdout if stream is None else stream
        err = sys.stderr if err_stream is None else err_stream
        env_map = os.environ if env is None else env

        if list_venvs:
            active = env_map.get("VIRTUAL_ENV")
            active_resolved = Path(active).resolve() if active else None
            venvs = cls.discover_venvs(repo_root)
            if (
                active_resolved is not None
                and active_resolved not in venvs
                and cls._has_venv_python(active_resolved)
            ):
                venvs.insert(0, active_resolved)
            if not venvs:
                out.write(
                    "No virtual environments found (.venv / .venv-*). "
                    "Create one with 'rlinf install ...'.\n"
                )
                out.flush()
                return 0
            for item in venvs:
                marker = "*" if active_resolved == item else " "
                out.write(f"{marker} {item}\n")
            out.flush()
            return 0

        try:
            resolved = cls.resolve_venv_dir(venv_arg, repo_root=repo_root)
        except FileNotFoundError as exc:
            err.write(f"error: {exc}\n")
            err.flush()
            return 2

        if cls.request_activation(resolved, env=env_map):
            out.write(f"[rlinf] Activated virtual environment: {resolved}\n")
            out.flush()
            return 0

        activate_cmd = cls.manual_activate_command(resolved, env=env_map)
        reload_hint: str | None = None
        if (
            auto_install_shell_hook
            and not cls.is_ci_environment(env_map)
            and (home is not None or cls.is_interactive_tty())
        ):
            hook_res = cls.install_hook(home=home, env=env_map)
            if hook_res.status in ("installed", "updated"):
                assert hook_res.rc_path is not None and hook_res.shell is not None
                verb = "Installed" if hook_res.status == "installed" else "Updated"
                out.write(
                    f"[rlinf] {verb} {hook_res.shell} shell hook in {hook_res.rc_path} "
                    "(enables in-shell activation for 'rlinf install' and 'rlinf use').\n"
                )
                reload_hint = cls.manual_reload_command(
                    hook_res.rc_path, hook_res.shell
                )
            elif hook_res.status == "already_installed":
                assert hook_res.rc_path is not None and hook_res.shell is not None
                reload_hint = cls.manual_reload_command(
                    hook_res.rc_path, hook_res.shell
                )

        out.write(
            "[rlinf] Shell hook is not active in this shell, so 'rlinf use' cannot "
            "switch the parent shell automatically.\n"
            f"Activate manually:\n  {activate_cmd}\n"
        )
        if reload_hint is not None:
            out.write(f"Reload shell hook in this shell:\n  {reload_hint}\n")
        else:
            out.write("Enable automatic switching once:\n  rlinf shell-init\n")
        out.flush()
        return 0
