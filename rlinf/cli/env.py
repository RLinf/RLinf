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

"""``rlinf env`` subcommands integrated into the unified ``rlinf`` CLI.

Stays bare-Python safe at import time: when invoked outside an RLinf virtual
environment, delegates to the resolved venv Python before importing ``rlinf.envs``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TextIO

from .catalog import RecipeCatalog, RecipeMode
from .launcher import VenvResolver


class EnvCLI:
    """Subcommand controller for ``rlinf env <install|doctor|list|remove|serve>``."""

    @staticmethod
    def register_subparser(
        subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
    ) -> None:
        """Attach the ``rlinf env`` command group to the top-level CLI parser."""
        env_parser = subparsers.add_parser(
            "env",
            help="Install, diagnose, list, remove, or serve isolated RLinf environments.",
            description=(
                "Manage embodied simulators and agentic sandboxes under one "
                "explicit --dir root (default ./.rlinf)."
            ),
        )
        env_sub = env_parser.add_subparsers(dest="env_command", required=True)

        # rlinf env install
        p_install = env_sub.add_parser(
            "install",
            help="Install an environment into an isolated slot under --dir.",
        )
        p_install.add_argument(
            "target",
            help="Environment name or path to a manifest.yaml / openenv.yaml directory.",
        )
        p_install.add_argument(
            "--dir",
            dest="env_dir",
            default=".rlinf",
            help="Root directory for isolated envs and sandboxes (default: .rlinf).",
        )
        p_install.add_argument(
            "--sandbox",
            help="Explicit registered sandbox name override.",
        )
        p_install.add_argument(
            "--use-mirror",
            action="store_true",
            help="Use mainland China download mirrors.",
        )
        p_install.add_argument(
            "--dry-run",
            action="store_true",
            help="Print the resolved install plan without modifying disk.",
        )
        p_install.add_argument(
            "--no-verify",
            action="store_true",
            help="Skip Stage 4 live verification after install.",
        )
        p_install.add_argument(
            "--venv",
            type=Path,
            help="RLinf core virtual environment used to run the installer.",
        )

        # rlinf env doctor
        p_doctor = env_sub.add_parser(
            "doctor",
            help="Probe host sandbox capabilities and installed environments.",
        )
        p_doctor.add_argument(
            "name",
            nargs="?",
            help="Optional environment name to check readiness for.",
        )
        p_doctor.add_argument(
            "--dir",
            dest="env_dir",
            default=".rlinf",
            help="Root directory for isolated envs and sandboxes (default: .rlinf).",
        )
        p_doctor.add_argument(
            "--venv",
            type=Path,
            help="RLinf core virtual environment used to run doctor.",
        )

        # rlinf env list
        p_list = env_sub.add_parser(
            "list",
            help="List all built-in, registered, and installed environments.",
        )
        p_list.add_argument(
            "--dir",
            dest="env_dir",
            default=".rlinf",
            help="Root directory for isolated envs and sandboxes (default: .rlinf).",
        )
        p_list.add_argument(
            "--json",
            dest="as_json",
            action="store_true",
            help="Emit machine-readable JSON.",
        )
        p_list.add_argument(
            "--venv",
            type=Path,
            help="RLinf core virtual environment used to run list.",
        )

        # rlinf env remove
        p_remove = env_sub.add_parser(
            "remove",
            help="Remove an installed environment slot from --dir.",
        )
        p_remove.add_argument(
            "name",
            help="Environment name to remove from --dir.",
        )
        p_remove.add_argument(
            "--dir",
            dest="env_dir",
            default=".rlinf",
            help="Root directory for isolated envs and sandboxes (default: .rlinf).",
        )
        p_remove.add_argument(
            "--venv",
            type=Path,
            help="RLinf core virtual environment used to run remove.",
        )

        # rlinf env serve
        p_serve = env_sub.add_parser(
            "serve",
            help="Start a standalone, federated, or Ray-cluster EnvServer.",
        )
        p_serve.add_argument(
            "--config",
            default=None,
            help="Path to a training/env YAML or catalog recipe name (e.g. searchr1/train_qwen2.5).",
        )
        p_serve.add_argument(
            "--backends",
            nargs="+",
            default=None,
            help=(
                "Aggregate one or more remote EnvServer HTTP URLs behind a single "
                "head discovery endpoint (no Ray required)."
            ),
        )
        p_serve.add_argument(
            "--split",
            dest="split",
            default=None,
            choices=("train", "eval"),
            help="Config slice under env.* to serve (defaults to 'eval' for eval recipes, else 'train').",
        )
        p_serve.add_argument(
            "--env-name",
            dest="env_name",
            default=None,
            help=(
                "Named environment under env.<split>.envs.<name> to serve when "
                "using a heterogeneous multi-env config."
            ),
        )
        p_serve.add_argument(
            "--host",
            default="0.0.0.0",
            help="Bind host address (default: 0.0.0.0).",
        )
        p_serve.add_argument(
            "--port",
            type=int,
            default=8000,
            help="Bind port (default: 8000).",
        )
        p_serve.add_argument(
            "--cluster",
            action="store_true",
            help="Launch EnvServer shards across the active Ray cluster with single-URL head discovery.",
        )
        p_serve.add_argument(
            "--device",
            default=None,
            help=(
                "Optional device or comma-separated device list assigned across "
                "hosted instances (e.g. 'cuda:0' or 'cuda:0,cuda:1' with ProcessSandbox)."
            ),
        )
        p_serve.add_argument(
            "--compression",
            default=None,
            choices=("none", "lz4", "zstd"),
            help="Binary frame compression codec (default: none).",
        )
        p_serve.add_argument(
            "--idle-timeout",
            dest="idle_timeout_s",
            type=float,
            default=None,
            help="Optional idle timeout in seconds for automatic instance reclamation (default: unlimited).",
        )
        p_serve.add_argument(
            "--dir",
            dest="env_dir",
            default=None,
            help="Optional root directory for isolated envs and sandboxes.",
        )
        p_serve.add_argument(
            "--venv",
            type=Path,
            help="RLinf core virtual environment used to run serve.",
        )
        p_serve.add_argument(
            "overrides",
            nargs="*",
            help="Optional Hydra/OmegaConf dotlist overrides (e.g. env.train.total_num_envs=8).",
        )

    @classmethod
    def _current_python_is(cls, target_python: Path) -> bool:
        return VenvResolver.python_env_identity(
            sys.executable
        ) == VenvResolver.python_env_identity(target_python)

    @classmethod
    def _maybe_delegate_to_venv(
        cls,
        args: argparse.Namespace,
        *,
        raw_env_args: list[str],
        repo_root: Path | None,
        stream: TextIO,
        err_stream: TextIO,
    ) -> int | None:
        """Delegate to the resolved RLinf venv when invoked from another Python."""
        if os.environ.get("_RLINF_ENV_CLI_DELEGATED") == "1":
            return None
        explicit_venv: Path | None = args.venv

        if explicit_venv is None and args.env_command != "serve":
            try:
                import aiohttp  # noqa: F401
                import msgpack  # noqa: F401
                import yaml  # noqa: F401

                return None
            except ImportError:
                pass

        try:
            resolved_root: Path | None = RecipeCatalog.find_repo_root(repo_root)
        except FileNotFoundError:
            resolved_root = None

        def _resolve_default_venv() -> tuple[Path, Path | None]:
            candidate_venv: Path | None = None
            raw_dir = args.env_dir
            if raw_dir:
                dir_venv = Path(raw_dir).expanduser() / "venv"
                if VenvResolver.venv_python_path(dir_venv).is_file():
                    candidate_venv = dir_venv
            if resolved_root is None:
                if candidate_venv is None:
                    return Path(sys.executable), None
                target_py_str, res_venv = VenvResolver.resolve_python(
                    Path.cwd(), venv=candidate_venv
                )
                return Path(target_py_str), res_venv
            target_py_str, res_venv = VenvResolver.resolve_python(
                resolved_root, venv=candidate_venv
            )
            return Path(target_py_str), res_venv

        if explicit_venv is not None:
            base_dir = resolved_root if resolved_root is not None else Path.cwd()
            target_python_str, resolved_venv = VenvResolver.resolve_python(
                base_dir, venv=explicit_venv
            )
            target_python = Path(target_python_str)
        elif args.env_command == "serve":
            target_python, resolved_venv = _resolve_default_venv()
            if cls._current_python_is(target_python) and resolved_root is not None:
                try:
                    import aiohttp  # noqa: F401
                    import msgpack  # noqa: F401
                    import yaml  # noqa: F401

                    if args.config is not None:
                        import hydra  # noqa: F401
                        import omegaconf  # noqa: F401

                    if args.cluster:
                        import ray  # noqa: F401
                except ImportError:
                    for fallback_venv in (
                        resolved_root / ".venv",
                        resolved_root / ".rlinf" / "venv",
                    ):
                        if VenvResolver.venv_python_path(fallback_venv).is_file():
                            target_python = VenvResolver.venv_python_path(fallback_venv)
                            resolved_venv = fallback_venv.resolve()
                            break
        else:
            target_python, resolved_venv = _resolve_default_venv()

        if cls._current_python_is(target_python):
            return None

        env = (
            VenvResolver.load_activate_env(resolved_venv, os.environ)
            if resolved_venv is not None
            else dict(os.environ)
        )
        env["_RLINF_ENV_CLI_DELEGATED"] = "1"
        if resolved_root is not None:
            env["REPO_PATH"] = str(resolved_root)
            env["RLINF_REPO_PATH"] = str(resolved_root)
        cmd = [str(target_python), "-m", "rlinf.cli", "env", *raw_env_args]
        custom_streams = stream is not sys.stdout or err_stream is not sys.stderr
        if custom_streams:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if proc.stdout:
                stream.write(proc.stdout)
                stream.flush()
            if proc.stderr:
                err_stream.write(proc.stderr)
                err_stream.flush()
            return proc.returncode
        if os.name == "posix":
            os.execve(str(target_python), cmd, env)
        proc = subprocess.run(cmd, env=env, check=False)
        return proc.returncode

    @classmethod
    def handle(
        cls,
        args: argparse.Namespace,
        *,
        raw_env_args: list[str],
        repo_root: Path | None,
        stream: TextIO,
        err_stream: TextIO,
    ) -> int:
        """Dispatch ``rlinf env <install|doctor|list|remove|serve>``."""
        try:
            delegated_rc = cls._maybe_delegate_to_venv(
                args,
                raw_env_args=raw_env_args,
                repo_root=repo_root,
                stream=stream,
                err_stream=err_stream,
            )
            if delegated_rc is not None:
                return delegated_rc
            return cls._dispatch(
                args,
                raw_env_args=raw_env_args,
                repo_root=repo_root,
                stream=stream,
                err_stream=err_stream,
            )
        except (KeyError, FileNotFoundError, ValueError) as exc:
            err_stream.write(f"error: {exc}\n")
            err_stream.flush()
            return 2
        except ModuleNotFoundError as exc:
            err_stream.write(
                f"error: missing dependency {exc.name!r}; run 'rlinf install ...' "
                "or pass '--venv <path>'.\n"
            )
            err_stream.flush()
            return 1
        except (RuntimeError, subprocess.CalledProcessError) as exc:
            err_stream.write(f"error: {exc}\n")
            err_stream.flush()
            return 1

    @staticmethod
    def _resolve_serve_config(
        raw_config: str,
        *,
        explicit_split: str | None,
        repo_root: Path | None,
    ) -> tuple[str | Path, str]:
        """Resolve ``--config`` as a YAML path or a catalog recipe name."""
        candidate = Path(raw_config).expanduser()
        if candidate.is_file():
            resolved = candidate.resolve()
            if explicit_split is not None:
                return resolved, explicit_split
            try:
                root = RecipeCatalog.find_repo_root(repo_root)
                spec = RecipeCatalog(root).resolve_any_mode(str(resolved))
                return resolved, ("eval" if spec.mode is RecipeMode.EVAL else "train")
            except (FileNotFoundError, ValueError):
                return resolved, "train"

        if candidate.suffix.lower() in {".yaml", ".yml"}:
            return raw_config, explicit_split or "train"

        try:
            root = RecipeCatalog.find_repo_root(repo_root)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"YAML config not found: {candidate.resolve()}"
            ) from None
        spec = RecipeCatalog(root).resolve_any_mode(raw_config)
        split = explicit_split or ("eval" if spec.mode is RecipeMode.EVAL else "train")
        return spec.config_file.resolve(), split

    @classmethod
    def _dispatch(
        cls,
        args: argparse.Namespace,
        *,
        raw_env_args: list[str],
        repo_root: Path | None,
        stream: TextIO,
        err_stream: TextIO,
    ) -> int:
        if args.env_command == "install":
            from rlinf.envs import EnvInstaller, SandboxRegistry

            sandbox_override = (
                SandboxRegistry.get(args.sandbox)()
                if args.sandbox is not None
                else None
            )
            installer = EnvInstaller(env_dir=args.env_dir)
            plan = installer.resolve_plan(
                args.target,
                sandbox=sandbox_override,
                use_mirror=args.use_mirror,
            )
            stream.write(
                f"Env install plan: {plan.manifest.name} "
                f"(sandbox={plan.sandbox_name or 'none'}, dir={plan.env_dir})\n"
            )
            for step in plan.steps:
                stream.write(f"  - {step}\n")
            stream.flush()

            record, report = installer.install(
                plan, dry_run=args.dry_run, verify=not args.no_verify
            )
            if args.dry_run:
                stream.write("Dry run complete; no files modified.\n")
                stream.flush()
                return 0

            if report is not None:
                status = "PASS" if report.passed else "FAIL"
                stream.write(
                    f"Verify [{status}] ({report.sandbox or 'none'}, {report.duration_s:.2f}s): "
                    f"{report.detail}\n"
                )
                if not report.passed:
                    stream.flush()
                    return 1
            stream.write(f"Installed {record.name} -> {record.slot_dir}\n")
            stream.flush()
            return 0

        if args.env_command == "doctor":
            from rlinf.envs import EnvInstaller

            stream.write(
                EnvInstaller(env_dir=args.env_dir).render_doctor(args.name) + "\n"
            )
            stream.flush()
            return 0

        if args.env_command == "list":
            from rlinf.envs import EnvRegistry

            names = EnvRegistry.list_envs(env_dir=args.env_dir)
            if args.as_json:
                stream.write(json.dumps({"envs": names}, indent=2) + "\n")
            else:
                for name in names:
                    stream.write(f"{name}\n")
            stream.flush()
            return 0

        if args.env_command == "remove":
            from rlinf.envs import EnvInstaller

            removed = EnvInstaller(env_dir=args.env_dir).remove(args.name)
            if removed:
                stream.write(f"Removed {args.name} from {args.env_dir}\n")
            else:
                stream.write(
                    f"Environment {args.name!r} is not installed in {args.env_dir}\n"
                )
            stream.flush()
            return 0

        if args.env_command == "serve":
            has_config = bool(args.config)
            has_backends = bool(args.backends)
            if has_config == has_backends:
                raise ValueError(
                    "rlinf env serve requires exactly one of '--config' or '--backends'."
                )
            if has_backends and (
                args.cluster
                or args.env_name is not None
                or args.device is not None
                or args.idle_timeout_s is not None
                or bool(args.overrides)
            ):
                raise ValueError(
                    "'--backends' cannot be combined with '--cluster', '--env-name', "
                    "'--device', '--idle-timeout', or positional overrides."
                )
            parsed_device: str | list[str] | None = None
            if args.device is not None:
                parts = [
                    part.strip() for part in str(args.device).split(",") if part.strip()
                ]
                if not parts:
                    raise ValueError(
                        f"Expected non-empty '--device' specification, got {args.device!r}."
                    )
                parsed_device = parts if len(parts) > 1 else parts[0]

            from rlinf.envs import EnvServer

            if has_backends:
                server = EnvServer.from_endpoints(
                    args.backends,
                    host=args.host,
                    port=args.port,
                    compression=args.compression or "none",
                )
            else:
                cluster_obj = None
                if args.cluster:
                    from rlinf.scheduler import Cluster

                    cluster_obj = Cluster()

                config_path, resolved_split = cls._resolve_serve_config(
                    args.config,
                    explicit_split=args.split,
                    repo_root=repo_root,
                )
                server = EnvServer.from_yaml(
                    config_path,
                    split=resolved_split,
                    env_name=args.env_name,
                    host=args.host,
                    port=args.port,
                    dir=args.env_dir,
                    cluster=cluster_obj,
                    compression=args.compression,
                    device=parsed_device,
                    idle_timeout_s=args.idle_timeout_s,
                    overrides=args.overrides,
                )
            if not args.cluster and not has_backends:
                target_py = server.target_python
                if target_py is not None and not os.environ.get("RLINF_ENV_EXECV_DONE"):
                    spec_dir = Path(tempfile.mkdtemp(prefix="rlinf-env-serve-"))
                    spec_path = spec_dir / "spec.json"
                    try:
                        server.write_launch_spec(
                            spec_path,
                            ready_path=None,
                            announce_banner=True,
                            unlink_spec=True,
                        )
                        env = server.build_subprocess_env(target_py)
                        env["RLINF_ENV_EXECV_DONE"] = "1"
                        os.execve(
                            target_py,
                            [
                                target_py,
                                "-m",
                                "rlinf.envs.serving.process",
                                "--spec-file",
                                str(spec_path),
                            ],
                            env,
                        )
                    except BaseException:
                        shutil.rmtree(spec_dir, ignore_errors=True)
                        raise

            def _announce(srv: object) -> None:
                stream.write(f"{server.format_banner()}\n")
                stream.flush()

            asyncio.run(server.serve_forever(on_ready=_announce))
            return 0

        err_stream.write(f"error: unknown env subcommand {args.env_command!r}\n")
        err_stream.flush()
        return 2
