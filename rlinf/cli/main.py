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

"""Command-line argument parsing and subcommand dispatch for ``rlinf``."""

from __future__ import annotations

import argparse
import difflib
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence, TextIO

from .catalog import RecipeCatalog, RecipeFamily, RecipeMode, RecipeSpec
from .doctor import EnvironmentDoctor
from .env import EnvCLI
from .installer import EnvironmentInstaller
from .launcher import LaunchPlanner, VenvResolver
from .shell import ShellHookManager


class RLinfCLI:
    """Unified CLI controller for environment management, discovery, and launching."""

    _KNOWN_LAUNCH_FLAGS: tuple[str, ...] = (
        "--family",
        "--subgroup",
        "--benchmark",
        "--log-dir",
        "--venv",
        "--placement",
        "--dry-run",
        "--check",
        "--async",
        "--help",
    )

    _HYDRA_CLI_FLAGS: frozenset[str] = frozenset(
        {
            "-c",
            "--cfg",
            "-m",
            "--multirun",
            "--info",
            "--resolve",
            "-p",
            "--package",
            "--hydra-help",
            "--shell-completion",
            "-cd",
            "--config-dir",
            "-cp",
            "--config-path",
            "-cn",
            "--config-name",
        }
    )

    _LAUNCH_MODES: dict[str, RecipeMode] = {
        "train": RecipeMode.TRAIN,
        "eval": RecipeMode.EVAL,
        "collect": RecipeMode.COLLECT,
    }

    def __init__(
        self,
        *,
        repo_root: Path | None = None,
        stream: TextIO | None = None,
        err_stream: TextIO | None = None,
    ) -> None:
        self._repo_root = repo_root
        self._custom_streams = stream is not None or err_stream is not None
        self._out = sys.stdout if stream is None else stream
        self._err = sys.stderr if err_stream is None else err_stream

    @staticmethod
    def _get_version() -> str:
        for dist_name in ("rlinf", "rlinf-cli"):
            try:
                return importlib.metadata.version(dist_name)
            except importlib.metadata.PackageNotFoundError:
                continue
        return "0.5.0.dev0"

    @classmethod
    def _build_parser(cls) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            prog="rlinf",
            allow_abbrev=False,
            description=(
                "Thin unified CLI for discovering, inspecting, checking, and "
                "launching RLinf training, evaluation, and data collection runs."
            ),
        )
        parser.add_argument(
            "-V",
            "--version",
            action="version",
            version=f"%(prog)s {cls._get_version()}",
        )
        subparsers = parser.add_subparsers(dest="command", required=True)

        install_parser = subparsers.add_parser(
            "install",
            help="Install an RLinf virtual environment via requirements/install.sh.",
            description=(
                "Install an RLinf environment (embodied, agentic, or docs) backed by "
                "requirements/install.sh. Run 'rlinf install --list' to inspect all "
                "supported models, environments, engines, and platforms."
            ),
        )
        install_parser.add_argument(
            "target",
            nargs="?",
            default="embodied",
            help="Install target: embodied (default), agentic, or docs.",
        )
        install_parser.add_argument(
            "--list",
            dest="list_options",
            action="store_true",
            help="List all supported targets, models, envs, engines, and platforms.",
        )
        install_parser.add_argument(
            "--json",
            dest="as_json",
            action="store_true",
            help="Emit machine-readable JSON when combined with --list.",
        )
        install_parser.add_argument("--model", help="Embodied model to install.")
        install_parser.add_argument("--env", help="Embodied environment to install.")
        install_parser.add_argument(
            "--engine",
            help="Rollout engine (sglang, vllm for agentic; sglang, phyai for embodied).",
        )
        install_parser.add_argument(
            "--venv", help="Virtual environment directory (default: .venv)."
        )
        install_parser.add_argument(
            "--dir",
            dest="install_dir",
            help="Unified RLinf root directory (places training venv at <dir>/venv).",
        )
        install_parser.add_argument(
            "--platform",
            help="Hardware platform (nvidia, amd, ascend, musa, kunlun, biren, metax, iluvatar).",
        )
        install_parser.add_argument(
            "--python",
            dest="python_version",
            help="Python version for the virtual environment (e.g. 3.11.14).",
        )
        install_parser.add_argument(
            "--torch", dest="torch_version", help="Override PyTorch version."
        )
        install_parser.add_argument(
            "--rocm",
            dest="rocm_version",
            help="ROCm version override for --platform amd.",
        )
        install_parser.add_argument(
            "--sglang", dest="sglang_version", help="Override SGLang version."
        )
        install_parser.add_argument(
            "--vllm", dest="vllm_version", help="Override vLLM version."
        )
        install_parser.add_argument(
            "--transformers",
            dest="transformers_version",
            help="Override Transformers version.",
        )
        install_parser.add_argument(
            "--use-mirror",
            action="store_true",
            help="Use mainland China download mirrors.",
        )
        install_parser.add_argument(
            "--paddle-gpu",
            action="store_true",
            help="Install CUDA PaddlePaddle for diffusion OCR rewards.",
        )
        install_parser.add_argument(
            "--no-root",
            action="store_true",
            help="Skip system dependency installation.",
        )
        install_parser.add_argument(
            "--no-flash-attn",
            action="store_true",
            help="Skip flash-attn installation.",
        )
        install_parser.add_argument(
            "--no-apex", action="store_true", help="Skip apex installation."
        )
        install_parser.add_argument(
            "--no-natten", action="store_true", help="Skip natten installation."
        )
        install_parser.add_argument(
            "--install-rlinf",
            action="store_true",
            help="Explicitly install RLinf editable into the venv.",
        )
        install_parser.add_argument(
            "--no-install-rlinf",
            action="store_true",
            help="Skip installing RLinf itself (--no-install-project).",
        )
        install_parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Print the resolved requirements/install.sh command without running it.",
        )
        install_parser.add_argument(
            "--no-shell-hook",
            action="store_true",
            help="Skip installing the rlinf shell hook into your shell rc file.",
        )

        EnvCLI.register_subparser(subparsers)

        use_parser = subparsers.add_parser(
            "use",
            help="Switch to an RLinf virtual environment (auto-activates when shell hook is installed).",
        )
        use_parser.add_argument(
            "venv",
            nargs="?",
            help="Virtual environment directory (defaults to .venv).",
        )
        use_parser.add_argument(
            "--list",
            dest="list_venvs",
            action="store_true",
            help="List discovered virtual environments (.venv, .venv-*).",
        )
        use_parser.add_argument(
            "--no-shell-hook",
            action="store_true",
            help="Skip installing the rlinf shell hook into your shell rc file.",
        )

        shell_init_parser = subparsers.add_parser(
            "shell-init",
            help="Install (default), print, or remove the rlinf shell hook (bash, zsh, fish, pwsh).",
        )
        shell_init_parser.add_argument(
            "shell",
            nargs="?",
            choices=ShellHookManager.SUPPORTED_SHELLS,
            help="Target shell (defaults to detecting $SHELL).",
        )
        shell_init_parser.add_argument(
            "--print",
            dest="print_only",
            action="store_true",
            help="Print the shell hook snippet to stdout without modifying startup files.",
        )
        shell_init_parser.add_argument(
            "--uninstall",
            action="store_true",
            help="Remove the shell hook from your shell startup file.",
        )

        list_parser = subparsers.add_parser(
            "list", help="List curated or filtered RLinf recipes."
        )
        list_parser.add_argument(
            "--all",
            action="store_true",
            help="Show every discovered recipe instead of the curated default list.",
        )
        list_parser.add_argument(
            "--family",
            choices=[f.value for f in RecipeFamily],
            help="Filter recipes by task family.",
        )
        list_parser.add_argument(
            "--mode",
            choices=[m.value for m in RecipeMode],
            help="Filter recipes by execution mode.",
        )
        list_parser.add_argument(
            "--env",
            help="Filter recipes whose name or subgroup matches an environment token.",
        )
        list_parser.add_argument(
            "--model", help="Filter recipes whose name matches a model token."
        )
        list_parser.add_argument(
            "--search",
            nargs="+",
            help="Filter recipes by one or more space-separated tokens across family, mode, subgroup, and name.",
        )
        list_parser.add_argument(
            "-v",
            "--verbose",
            action="store_true",
            help="Show entry script and config file paths alongside each recipe.",
        )
        list_parser.add_argument(
            "--json",
            dest="as_json",
            action="store_true",
            help="Emit machine-readable JSON.",
        )

        show_parser = subparsers.add_parser(
            "show",
            help="Inspect a recipe's config path, placement, env requirements, and launch command.",
        )
        show_parser.add_argument(
            "target",
            help="Recipe name (from 'rlinf list') or path to a local YAML file.",
        )
        show_parser.add_argument(
            "--mode",
            choices=[m.value for m in RecipeMode],
            help="Disambiguate recipes that exist under multiple modes.",
        )
        show_parser.add_argument(
            "--family",
            choices=[f.value for f in RecipeFamily],
            help="Disambiguate a recipe name or set the family for an external YAML.",
        )
        show_parser.add_argument(
            "--subgroup",
            help="Optional subgroup (e.g. searchr1, wideseek_r1, libero).",
        )
        show_parser.add_argument(
            "--venv",
            type=Path,
            help="Virtual environment directory used for YAML inspection when PyYAML is unavailable.",
        )
        show_parser.add_argument(
            "--raw",
            action="store_true",
            help="Print the raw YAML configuration file.",
        )
        show_parser.add_argument(
            "--json",
            dest="as_json",
            action="store_true",
            help="Emit machine-readable JSON metadata.",
        )

        def _add_launch_subparser(name: str, help_text: str) -> argparse.ArgumentParser:
            sub = subparsers.add_parser(
                name,
                allow_abbrev=False,
                help=help_text,
                description=(
                    f"{help_text} Any extra Hydra overrides (e.g. runner.max_epochs=10, "
                    "+key=value, ~key) are forwarded verbatim. Use '--' to forward "
                    "arbitrary raw flags."
                ),
            )
            sub.add_argument(
                "target",
                help="Recipe name (from 'rlinf list') or path to a local YAML file.",
            )
            sub.add_argument(
                "--family",
                choices=[f.value for f in RecipeFamily],
                help="Disambiguate a recipe name or set the family for an external YAML.",
            )
            sub.add_argument(
                "--subgroup",
                help="Optional subgroup (e.g. searchr1, wideseek_r1, rstar2, coding_online_rl, calc_x, libero).",
            )
            sub.add_argument(
                "--log-dir",
                type=Path,
                help="Explicit log directory passed as runner.logger.log_path.",
            )
            sub.add_argument(
                "--venv",
                type=Path,
                help="Virtual environment directory whose Python should run this command.",
            )
            sub.add_argument(
                "--placement",
                action="append",
                dest="placements",
                default=[],
                metavar="SPEC",
                help=(
                    "Override cluster.component_placement (e.g. '--placement 0', "
                    "'--placement 0-3@a800', or repeatable '--placement actor=0-3@4090 "
                    "--placement env=0@franka')."
                ),
            )
            sub.add_argument(
                "--dry-run",
                action="store_true",
                help="Print the resolved command and environment without launching.",
            )
            sub.add_argument(
                "--check",
                action="store_true",
                help="Validate Hydra config composition (--cfg job) without starting Ray.",
            )
            sub.set_defaults(benchmark=None, use_async=False)
            return sub

        train_parser = _add_launch_subparser(
            "train", "Launch an RLinf training recipe or custom YAML."
        )
        train_parser.add_argument(
            "--async",
            dest="use_async",
            action="store_true",
            help="Force the async embodied training script (train_async.py).",
        )
        eval_parser = _add_launch_subparser(
            "eval", "Launch an RLinf evaluation recipe or custom YAML."
        )
        eval_parser.add_argument(
            "--benchmark",
            help="Evaluation benchmark subgroup (e.g. libero, robotwin, realworld).",
        )
        _add_launch_subparser(
            "collect", "Launch an RLinf data collection recipe or custom YAML."
        )

        doctor_parser = subparsers.add_parser(
            "doctor",
            help="Inspect Python, accelerators, rendering libraries, Ray, and Hugging Face.",
        )
        doctor_parser.add_argument(
            "--venv",
            type=Path,
            help="Virtual environment directory to inspect instead of the active Python.",
        )
        doctor_parser.add_argument(
            "--network",
            action="store_true",
            help="Probe HF_ENDPOINT reachability with a 5-second HEAD request.",
        )
        doctor_parser.add_argument(
            "--json",
            dest="as_json",
            action="store_true",
            help="Emit machine-readable JSON.",
        )
        return parser

    @classmethod
    def _validate_forwarded_overrides(cls, overrides: list[str]) -> None:
        for token in overrides:
            if not token.startswith("-"):
                continue
            flag_name = token.split("=", 1)[0]
            if flag_name in cls._HYDRA_CLI_FLAGS:
                continue
            close = difflib.get_close_matches(
                flag_name, cls._KNOWN_LAUNCH_FLAGS, n=2, cutoff=0.5
            )
            hint = f" Did you mean '{close[0]}'?" if close else ""
            raise ValueError(
                f"Unknown option '{token}'.{hint} Pass '--' before raw flags to "
                "forward them verbatim."
            )

    @staticmethod
    def _format_recipe_table(
        recipes: list[RecipeSpec],
        repo_root: Path,
        *,
        featured: bool,
        total_count: int,
        verbose: bool = False,
    ) -> str:
        if not recipes:
            return "No matching recipes found. Run 'rlinf list --all' to view all recipes.\n"

        family_w = max(len("FAMILY"), *(len(r.family.value) for r in recipes))
        mode_w = max(len("MODE"), *(len(r.mode.value) for r in recipes))
        name_w = max(len("RECIPE"), *(len(r.qualified_name) for r in recipes))

        if verbose:
            scripts = [str(r.entry_script.relative_to(repo_root)) for r in recipes]
            configs = [str(r.config_file.relative_to(repo_root)) for r in recipes]
            script_w = max(len("SCRIPT"), *(len(s) for s in scripts))
            config_w = max(len("CONFIG"), *(len(c) for c in configs))
            lines = [
                f"{'FAMILY':<{family_w}}  {'MODE':<{mode_w}}  {'RECIPE':<{name_w}}  "
                f"{'SCRIPT':<{script_w}}  {'CONFIG':<{config_w}}",
                f"{'-' * family_w}  {'-' * mode_w}  {'-' * name_w}  "
                f"{'-' * script_w}  {'-' * config_w}",
            ]
            for r, s, c in zip(recipes, scripts, configs):
                lines.append(
                    f"{r.family.value:<{family_w}}  {r.mode.value:<{mode_w}}  "
                    f"{r.qualified_name:<{name_w}}  {s:<{script_w}}  {c:<{config_w}}"
                )
        else:
            lines = [
                f"{'FAMILY':<{family_w}}  {'MODE':<{mode_w}}  {'RECIPE':<{name_w}}",
                f"{'-' * family_w}  {'-' * mode_w}  {'-' * name_w}",
            ]
            for r in recipes:
                lines.append(
                    f"{r.family.value:<{family_w}}  {r.mode.value:<{mode_w}}  {r.qualified_name:<{name_w}}"
                )

        if featured:
            lines.append(
                f"\nShowing {len(recipes)} featured recipes out of {total_count} total. "
                "Pass --all or filter with --family / --env / --model / --search."
            )
        else:
            lines.append(f"\n{len(recipes)} recipe(s) matched.")
        return "\n".join(lines) + "\n"

    @staticmethod
    def _format_show_summary(info: dict[str, Any]) -> str:
        lines = [
            f"Recipe:    {info['qualified_name']} ({info['family']}/{info['mode']})",
            f"Config:    {info['config_file']}",
            f"Entry:     {info['entry_script']}",
        ]
        if info["task_type"] is not None:
            lines.append(f"Task type: {info['task_type']}")
        if info["num_nodes"] is not None:
            lines.append(f"Nodes:     {info['num_nodes']}")
        if info["component_placement"] is not None:
            lines.append(f"Placement: {info['component_placement']}")
        if info["max_epochs"] is not None or info["max_steps"] is not None:
            lines.append(
                f"Schedule:  max_epochs={info['max_epochs']}, max_steps={info['max_steps']}"
            )
        if info["model_path"]:
            lines.append(f"Model:     {info['model_path']}")
        if info["defaults"]:
            lines.append(f"Defaults:  {', '.join(info['defaults'])}")
        if info["required_env_vars"]:
            status_items = [
                f"{var} [{'set' if os.environ.get(var) else 'UNSET'}]"
                for var in info["required_env_vars"]
            ]
            lines.append(f"Env vars:  {', '.join(status_items)}")
        lines.append(f"Run:       {info['launch_command']}")
        return "\n".join(lines) + "\n"

    @staticmethod
    def _build_delegated_env(
        *,
        resolved_venv: Path | None,
        repo_root: Path | None,
        marker_env: str,
    ) -> dict[str, str]:
        child_env = (
            VenvResolver.load_activate_env(resolved_venv, os.environ)
            if resolved_venv is not None
            else dict(os.environ)
        )
        child_env.pop(ShellHookManager.ACTIVATE_FILE_ENV, None)
        child_env[marker_env] = "1"
        import_root = (
            repo_root if repo_root is not None else Path(__file__).resolve().parents[2]
        )
        if repo_root is not None:
            child_env["REPO_PATH"] = str(repo_root)
            child_env["RLINF_REPO_PATH"] = str(repo_root)
        existing_pp = child_env.get("PYTHONPATH", "")
        child_env["PYTHONPATH"] = (
            f"{import_root}{os.pathsep}{existing_pp}"
            if existing_pp
            else str(import_root)
        )
        return child_env

    def _run_delegated(
        self, target_py: str, cmd: list[str], child_env: dict[str, str]
    ) -> int:
        proc = subprocess.run(
            cmd,
            env=child_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.stdout:
            self._out.write(proc.stdout)
            self._out.flush()
        if proc.stderr:
            self._err.write(proc.stderr)
            self._err.flush()
        return proc.returncode

    def _maybe_delegate_for_yaml(
        self, raw_args: list[str], args: argparse.Namespace
    ) -> int | None:
        if os.environ.get("_RLINF_CLI_DELEGATED") == "1":
            return None
        if importlib.util.find_spec("yaml") is not None:
            return None
        if args.command == "show" and args.raw:
            return None

        root = RecipeCatalog.find_repo_root(self._repo_root)
        target_py, resolved_venv = VenvResolver.resolve_python(root, venv=args.venv)
        if os.path.abspath(target_py) == os.path.abspath(sys.executable):
            return None

        child_env = self._build_delegated_env(
            resolved_venv=resolved_venv,
            repo_root=root,
            marker_env="_RLINF_CLI_DELEGATED",
        )
        cmd = [target_py, "-m", "rlinf.cli", *raw_args]
        if not self._custom_streams and os.name == "posix":
            os.execve(target_py, cmd, child_env)
        return self._run_delegated(target_py, cmd, child_env)

    def _handle_install(self, args: argparse.Namespace, extra_args: list[str]) -> int:
        installer = EnvironmentInstaller(RecipeCatalog.find_repo_root(self._repo_root))
        if args.list_options:
            options = installer.load_options()
            self._out.write(installer.format_options(options, as_json=args.as_json))
            self._out.flush()
            return 0

        if args.install_dir is not None and args.venv is not None:
            raise ValueError(
                "Cannot pass both '--dir' and '--venv' to 'rlinf install'."
            )
        resolved_venv = (
            str(Path(args.install_dir) / "venv")
            if args.install_dir is not None
            else args.venv
        )

        plan = installer.build_plan(
            target=args.target,
            model=args.model,
            env=args.env,
            engine=args.engine,
            venv=resolved_venv,
            platform=args.platform,
            python_version=args.python_version,
            torch_version=args.torch_version,
            rocm_version=args.rocm_version,
            sglang_version=args.sglang_version,
            vllm_version=args.vllm_version,
            transformers_version=args.transformers_version,
            use_mirror=args.use_mirror,
            paddle_gpu=args.paddle_gpu,
            no_root=args.no_root,
            no_flash_attn=args.no_flash_attn,
            no_apex=args.no_apex,
            no_natten=args.no_natten,
            install_rlinf=args.install_rlinf,
            no_install_rlinf=args.no_install_rlinf,
            extra_args=extra_args,
        )
        return installer.execute(
            plan,
            dry_run=args.dry_run,
            auto_install_shell_hook=not args.no_shell_hook,
            stream=self._out,
        )

    def _handle_use(self, args: argparse.Namespace, _extra: list[str]) -> int:
        try:
            resolved_root = RecipeCatalog.find_repo_root(self._repo_root)
        except FileNotFoundError:
            resolved_root = None
        return ShellHookManager.handle_use(
            args.venv,
            list_venvs=args.list_venvs,
            auto_install_shell_hook=not args.no_shell_hook,
            repo_root=resolved_root,
            stream=self._out,
            err_stream=self._err,
        )

    def _handle_shell_init(self, args: argparse.Namespace, _extra: list[str]) -> int:
        return ShellHookManager.handle_shell_init(
            shell=args.shell,
            print_only=args.print_only,
            uninstall=args.uninstall,
            stream=self._out,
            err_stream=self._err,
        )

    def _handle_list(self, args: argparse.Namespace, _extra: list[str]) -> int:
        root = RecipeCatalog.find_repo_root(self._repo_root)
        catalog = RecipeCatalog(root)
        all_recipes = catalog.discover()
        search_query = " ".join(args.search) if args.search else None
        has_filters = any(
            [args.all, args.family, args.mode, args.env, args.model, search_query]
        )
        featured_only = not has_filters
        selected = catalog.filter_recipes(
            all_recipes,
            featured_only=featured_only,
            family=RecipeFamily(args.family) if args.family else None,
            mode=RecipeMode(args.mode) if args.mode else None,
            env=args.env,
            model=args.model,
            search=search_query,
        )
        if args.as_json:
            payload = [
                {
                    "family": r.family.value,
                    "mode": r.mode.value,
                    "name": r.name,
                    "qualified_name": r.qualified_name,
                    "config_file": str(r.config_file.relative_to(root)),
                    "entry_script": str(r.entry_script.relative_to(root)),
                }
                for r in selected
            ]
            self._out.write(json.dumps(payload, indent=2) + "\n")
        else:
            self._out.write(
                self._format_recipe_table(
                    selected,
                    root,
                    featured=featured_only,
                    total_count=len(all_recipes),
                    verbose=args.verbose,
                )
            )
        self._out.flush()
        return 0

    def _handle_show(self, args: argparse.Namespace, _extra: list[str]) -> int:
        root = RecipeCatalog.find_repo_root(self._repo_root)
        catalog = RecipeCatalog(root)
        spec = catalog.resolve_any_mode(
            args.target,
            mode=RecipeMode(args.mode) if args.mode else None,
            family=RecipeFamily(args.family) if args.family else None,
            subgroup=args.subgroup,
        )
        if args.raw:
            self._out.write(spec.config_file.read_text(encoding="utf-8"))
            self._out.flush()
            return 0

        if importlib.util.find_spec("yaml") is None:
            self._err.write(
                "[rlinf] warning: PyYAML is not installed in the current Python; "
                "YAML metadata fields (placement, nodes, model, env vars) are unavailable. "
                "Run 'rlinf install ...' or pass '--venv <dir>'.\n"
            )
            self._err.flush()

        info = catalog.inspect(spec)
        if args.as_json:
            self._out.write(json.dumps(info, indent=2) + "\n")
        else:
            self._out.write(self._format_show_summary(info))
        self._out.flush()
        return 0

    def _handle_doctor(self, args: argparse.Namespace, _extra: list[str]) -> int:
        if os.environ.get("_RLINF_DOCTOR_DELEGATED") != "1":
            try:
                root = RecipeCatalog.find_repo_root(self._repo_root)
            except FileNotFoundError:
                root = None
            target_py: str | None = None
            resolved_venv: Path | None = None
            if root is not None:
                target_py, resolved_venv = VenvResolver.resolve_python(
                    root, venv=args.venv
                )
            elif args.venv is not None:
                target_py, resolved_venv = VenvResolver.resolve_python(
                    Path.cwd(), venv=args.venv
                )

            active_raw = os.environ.get("VIRTUAL_ENV")
            active_venv = (
                Path(active_raw).expanduser().resolve() if active_raw else None
            )
            needs_env_reload = (
                resolved_venv is not None and active_venv != resolved_venv
            )
            needs_py_switch = target_py is not None and os.path.abspath(
                target_py
            ) != os.path.abspath(sys.executable)
            if target_py is not None and (needs_py_switch or needs_env_reload):
                child_env = self._build_delegated_env(
                    resolved_venv=resolved_venv,
                    repo_root=root,
                    marker_env="_RLINF_DOCTOR_DELEGATED",
                )
                cmd = [target_py, "-m", "rlinf.cli", "doctor"]
                if args.network:
                    cmd.append("--network")
                if args.as_json:
                    cmd.append("--json")
                return self._run_delegated(target_py, cmd, child_env)

        return EnvironmentDoctor(self._repo_root).render(
            check_network=args.network,
            as_json=args.as_json,
            stream=self._out,
        )

    def _handle_launch(self, args: argparse.Namespace, overrides: list[str]) -> int:
        root = RecipeCatalog.find_repo_root(self._repo_root)
        mode = self._LAUNCH_MODES[args.command]
        spec = RecipeCatalog(root).resolve(
            args.target,
            mode,
            family=RecipeFamily(args.family) if args.family else None,
            subgroup=args.subgroup,
            benchmark=args.benchmark,
            use_async=args.use_async,
        )
        planner = LaunchPlanner(root)
        plan = planner.build_plan(
            spec,
            overrides,
            log_dir=args.log_dir,
            venv=args.venv,
            placements=args.placements,
        )
        return planner.execute(
            plan,
            dry_run=args.dry_run,
            check_only=args.check,
            stream=self._out,
            err_stream=self._err,
        )

    def run(self, argv: Sequence[str] | None = None) -> int:
        """Parse CLI arguments and dispatch to the requested subcommand."""
        parser = self._build_parser()
        raw_args = list(sys.argv[1:] if argv is None else argv)
        if not raw_args:
            parser.print_help(self._out)
            return 0

        if raw_args[0] in self._LAUNCH_MODES:
            if "--" in raw_args:
                sep = raw_args.index("--")
                cli_part = raw_args[:sep]
                passthrough = raw_args[sep + 1 :]
            else:
                cli_part = raw_args
                passthrough = []
            args, unknown = parser.parse_known_args(cli_part)
            try:
                self._validate_forwarded_overrides(unknown)
            except ValueError as exc:
                self._err.write(f"error: {exc}\n")
                self._err.flush()
                return 2
            overrides = [*unknown, *passthrough]
        elif raw_args[0] == "install" and "--" in raw_args:
            sep = raw_args.index("--")
            args = parser.parse_args(raw_args[:sep])
            overrides = raw_args[sep + 1 :]
        else:
            args = parser.parse_args(raw_args)
            overrides = []

        handlers = {
            "install": self._handle_install,
            "env": lambda a, _extra: EnvCLI.handle(
                a,
                raw_env_args=raw_args[1:],
                repo_root=self._repo_root,
                stream=self._out,
                err_stream=self._err,
            ),
            "use": self._handle_use,
            "shell-init": self._handle_shell_init,
            "list": self._handle_list,
            "show": self._handle_show,
            "doctor": self._handle_doctor,
            "train": self._handle_launch,
            "eval": self._handle_launch,
            "collect": self._handle_launch,
        }
        try:
            if args.command in {"show", "train", "eval", "collect"}:
                delegated_rc = self._maybe_delegate_for_yaml(raw_args, args)
                if delegated_rc is not None:
                    return delegated_rc
            return handlers[args.command](args, overrides)
        except (FileNotFoundError, ValueError) as exc:
            self._err.write(f"error: {exc}\n")
            self._err.flush()
            return 2


def main(
    argv: Sequence[str] | None = None,
    *,
    repo_root: Path | None = None,
    stream: TextIO | None = None,
    err_stream: TextIO | None = None,
) -> int:
    """Entry point for the ``rlinf`` command-line interface."""
    return RLinfCLI(
        repo_root=repo_root,
        stream=stream,
        err_stream=err_stream,
    ).run(argv)
