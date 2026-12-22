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
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TextIO

from .catalog import RecipeCatalog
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
            help="Explicit sandbox type override (process, local, nono, bwrap, container).",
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
            help="Start a standalone or Ray-cluster EnvServer from YAML.",
        )
        p_serve.add_argument(
            "--config",
            required=True,
            help="Path to a training YAML or standalone env YAML.",
        )
        p_serve.add_argument(
            "--split",
            "--mode",
            dest="split",
            default="train",
            choices=("train", "eval"),
            help="Config slice under env.* to serve (default: train).",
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
            "--compression",
            default="none",
            choices=("none", "lz4", "zstd"),
            help="Binary frame compression codec (default: none).",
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

        resolved_root = RecipeCatalog.find_repo_root(repo_root)

        def _resolve_default_venv() -> tuple[Path, Path | None]:
            candidate_venv: Path | None = None
            raw_dir = args.env_dir
            if raw_dir:
                dir_venv = Path(raw_dir).expanduser() / "venv"
                if VenvResolver.venv_python_path(dir_venv).is_file():
                    candidate_venv = dir_venv
            target_py_str, res_venv = VenvResolver.resolve_python(
                resolved_root, venv=candidate_venv
            )
            return Path(target_py_str), res_venv

        if explicit_venv is not None:
            target_python_str, resolved_venv = VenvResolver.resolve_python(
                resolved_root, venv=explicit_venv
            )
            target_python = Path(target_python_str)
        elif args.env_command == "serve":
            target_python, resolved_venv = _resolve_default_venv()
            if cls._current_python_is(target_python):
                try:
                    import aiohttp  # noqa: F401
                    import hydra  # noqa: F401
                    import msgpack  # noqa: F401
                    import omegaconf  # noqa: F401
                    import yaml  # noqa: F401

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
        env["REPO_PATH"] = str(resolved_root)
        env["RLINF_REPO_PATH"] = str(resolved_root)
        existing_pp = env.get("PYTHONPATH", "")
        root_str = str(resolved_root)
        env["PYTHONPATH"] = (
            f"{root_str}{os.pathsep}{existing_pp}" if existing_pp else root_str
        )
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
    def _dispatch(
        args: argparse.Namespace,
        *,
        raw_env_args: list[str],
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
                    f"Verify [{status}] ({report.sandbox}, {report.duration_s:.2f}s): "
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
            from rlinf.envs import EnvServer

            cluster_obj = None
            if args.cluster:
                from rlinf.scheduler import Cluster

                cluster_obj = Cluster()

            server = EnvServer.from_yaml(
                args.config,
                split=args.split,
                host=args.host,
                port=args.port,
                dir=args.env_dir,
                cluster=cluster_obj,
                compression=args.compression,
                overrides=args.overrides,
            )
            if not args.cluster:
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

            async def _serve_forever() -> int:
                stop_event = asyncio.Event()
                loop = asyncio.get_running_loop()
                for sig in (signal.SIGINT, signal.SIGTERM):
                    try:
                        loop.add_signal_handler(sig, stop_event.set)
                    except NotImplementedError:
                        pass
                async with server:
                    wrappers_part = (
                        f", wrappers=[{', '.join(server.wrappers)}]"
                        if server.wrappers
                        else ""
                    )
                    stream.write(
                        f"Serving env={server.name} (num_envs={server.num_envs}, "
                        f"instances={len(server)}, warm={server.warm_count}"
                        f"{wrappers_part}) at {server.url}\n"
                    )
                    stream.flush()
                    await stop_event.wait()
                return 0

            return asyncio.run(_serve_forever())

        err_stream.write(f"error: unknown env subcommand {args.env_command!r}\n")
        err_stream.flush()
        return 2
