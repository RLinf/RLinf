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
environment, delegates to the resolved venv Python (matching ``rlinf doctor``)
before importing ``rlinf.envs``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import TextIO

from .catalog import find_repo_root
from .launcher import load_venv_activate_env, resolve_venv_python


def register_env_subparser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Attach the ``rlinf env`` command group to the top-level CLI parser."""
    env_parser = subparsers.add_parser(
        "env",
        help="Install, diagnose, list, or serve isolated RLinf environments.",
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
        help="Environment name, envhub:// or openenv:// URI, or path to manifest.yaml / openenv.yaml / pyproject.toml.",
    )
    p_install.add_argument(
        "--dir",
        dest="env_dir",
        default=".rlinf",
        help="Root directory for isolated envs and runtimes (default: .rlinf).",
    )
    p_install.add_argument(
        "--cache-dir",
        dest="cache_dir",
        help="Optional shared read-only cache directory for large VM images, snapshots, and EnvHub repos.",
    )
    p_install.add_argument(
        "--runtime",
        help="Explicit runtime driver override (venv, nono, bwrap, container, lite_desktop, crosvm, qemu, firecracker, remote, k8s, cloud, adb).",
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
        help="Skip Stage 4 live smoke verification after install.",
    )
    p_install.add_argument(
        "--venv",
        type=Path,
        help="RLinf core virtual environment used to run the installer.",
    )

    # rlinf env doctor
    p_doctor = env_sub.add_parser(
        "doctor",
        help="Probe host runtime capabilities and installed environments.",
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
        help="Root directory for isolated envs and runtimes (default: .rlinf).",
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
        help="Root directory for isolated envs and runtimes (default: .rlinf).",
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

    # rlinf env serve
    p_serve = env_sub.add_parser(
        "serve",
        help="Start a pre-warmed standalone HTTP environment pool from YAML.",
    )
    p_serve.add_argument(
        "--config",
        required=True,
        help="Path to a training YAML or standalone env YAML.",
    )
    p_serve.add_argument(
        "--mode",
        default="train",
        choices=("train", "eval"),
        help="Config slice under env.* to serve (default: train).",
    )
    p_serve.add_argument(
        "--host",
        help="Optional bind host override (defaults to env.endpoint host or 0.0.0.0).",
    )
    p_serve.add_argument(
        "--port",
        type=int,
        help="Optional bind port override (defaults to env.endpoint port or 9090).",
    )
    p_serve.add_argument(
        "--compression",
        default="none",
        choices=("none", "lz4", "zstd"),
        help="Binary frame compression codec (default: none).",
    )
    p_serve.add_argument(
        "--venv",
        type=Path,
        help="RLinf core virtual environment used to run serve.",
    )
    p_serve.add_argument(
        "overrides",
        nargs="*",
        help="Optional Hydra overrides applied when composing a training YAML.",
    )

    # rlinf env snapshot
    p_snap = env_sub.add_parser(
        "snapshot",
        help="List or remove golden VM snapshots stored under --dir.",
    )
    p_snap.add_argument(
        "action",
        choices=("list", "remove"),
        help="Snapshot management action.",
    )
    p_snap.add_argument(
        "env_name",
        nargs="?",
        help="Optional environment name filter (required for 'remove').",
    )
    p_snap.add_argument(
        "snapshot_id",
        nargs="?",
        help="Snapshot ID (required for 'remove').",
    )
    p_snap.add_argument(
        "--dir",
        dest="env_dir",
        default=".rlinf",
        help="Root directory containing runtimes/snapshots (default: .rlinf).",
    )
    p_snap.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit machine-readable JSON for 'list'.",
    )
    p_snap.add_argument(
        "--venv",
        type=Path,
        help="RLinf core virtual environment used to run snapshot commands.",
    )


def _maybe_delegate_to_venv(
    args: argparse.Namespace,
    *,
    raw_env_args: list[str],
    repo_root: Path | None,
    stream: TextIO,
    err_stream: TextIO,
) -> int | None:
    if os.environ.get("_RLINF_ENV_DELEGATED") == "1":
        return None
    try:
        root = find_repo_root(repo_root)
    except FileNotFoundError:
        return None

    venv_arg: Path | None = args.venv
    if venv_arg is None and args.env_command != "serve" and args.env_dir:
        dir_venv = Path(args.env_dir) / "venv"
        if (dir_venv / "bin" / "python").is_file():
            venv_arg = dir_venv

    target_py, resolved_venv = resolve_venv_python(root, venv=venv_arg)
    if os.path.abspath(target_py) == os.path.abspath(sys.executable):
        return None

    child_env = (
        load_venv_activate_env(resolved_venv, os.environ)
        if resolved_venv is not None
        else dict(os.environ)
    )
    child_env["_RLINF_ENV_DELEGATED"] = "1"
    child_env["REPO_PATH"] = str(root)
    existing_pp = child_env.get("PYTHONPATH", "")
    child_env["PYTHONPATH"] = (
        f"{root}{os.pathsep}{existing_pp}" if existing_pp else str(root)
    )
    cmd = [target_py, "-m", "rlinf.cli", "env", *raw_env_args]
    if args.env_command == "serve":
        os.execve(target_py, cmd, child_env)

    proc = subprocess.run(
        cmd, env=child_env, capture_output=True, text=True, check=False
    )
    if proc.stdout:
        stream.write(proc.stdout)
        stream.flush()
    if proc.stderr:
        err_stream.write(proc.stderr)
        err_stream.flush()
    return proc.returncode


def handle_env(
    args: argparse.Namespace,
    *,
    raw_env_args: list[str],
    repo_root: Path | None,
    stream: TextIO,
    err_stream: TextIO,
) -> int:
    """Dispatch ``rlinf env <install|doctor|list|serve>``."""
    delegated_rc = _maybe_delegate_to_venv(
        args,
        raw_env_args=raw_env_args,
        repo_root=repo_root,
        stream=stream,
        err_stream=err_stream,
    )
    if delegated_rc is not None:
        return delegated_rc

    try:
        return _dispatch_env(args, stream=stream, err_stream=err_stream)
    except (KeyError, FileNotFoundError, ValueError) as exc:
        err_stream.write(f"error: {exc}\n")
        err_stream.flush()
        return 2
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        err_stream.write(f"error: {exc}\n")
        err_stream.flush()
        return 1


def _dispatch_env(
    args: argparse.Namespace,
    *,
    stream: TextIO,
    err_stream: TextIO,
) -> int:
    if args.env_command == "install":
        from rlinf.envs.installer import EnvInstaller

        installer = EnvInstaller(env_dir=args.env_dir)
        plan = installer.resolve_plan(
            args.target,
            cache_dir=args.cache_dir,
            runtime=args.runtime,
            use_mirror=args.use_mirror,
            dry_run=args.dry_run,
        )
        stream.write(
            f"Env install plan: {plan.manifest.name} (runtime={plan.runtime_name}, dir={plan.env_dir})\n"
        )
        for step in plan.steps:
            stream.write(f"  - {step}\n")
        stream.flush()

        record = installer.execute(plan, dry_run=args.dry_run)
        if args.dry_run:
            stream.write("Dry run complete; no files modified.\n")
            stream.flush()
            return 0

        stream.write(f"Installed {record.name} -> {record.slot_dir}\n")
        if not args.no_verify:
            report = installer.verify_sync(record.name, runtime=record.runtime)
            status = "PASS" if report.passed else "FAIL"
            stream.write(
                f"Verify [{status}] ({report.runtime}, {report.duration_s:.2f}s): {report.detail}\n"
            )
            stream.flush()
            return 0 if report.passed else 1
        stream.flush()
        return 0

    if args.env_command == "doctor":
        from rlinf.envs.installer import EnvInstaller

        stream.write(EnvInstaller(env_dir=args.env_dir).render_doctor(args.name) + "\n")
        stream.flush()
        return 0

    if args.env_command == "list":
        from rlinf.envs.registry import EnvRegistry

        names = EnvRegistry.list_envs(env_dir=args.env_dir)
        if args.as_json:
            stream.write(json.dumps({"envs": names}, indent=2) + "\n")
        else:
            for name in names:
                stream.write(f"{name}\n")
        stream.flush()
        return 0

    if args.env_command == "serve":
        from rlinf.envs.serve import EnvServer

        async def _serve_forever() -> int:
            server = EnvServer.from_yaml(
                args.config,
                mode=args.mode,
                host=args.host,
                port=args.port,
                compression=args.compression,
                overrides=args.overrides,
            )
            stop_event = asyncio.Event()
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    loop.add_signal_handler(sig, stop_event.set)
                except NotImplementedError:
                    pass
            async with server:
                stream.write(
                    f"Serving env={server.pool.name} (num_envs={server.pool.num_envs}, "
                    f"warm={server.pool.warm_count}) at {server.url}\n"
                )
                stream.flush()
                await stop_event.wait()
            return 0

        return asyncio.run(_serve_forever())

    if args.env_command == "snapshot":
        from rlinf.envs.runtime.vm import SnapshotStore

        store = SnapshotStore(args.env_dir)
        if args.action == "list":
            snaps = store.list(env_name=args.env_name)
            if args.as_json:
                stream.write(
                    json.dumps({"snapshots": [s.to_dict() for s in snaps]}, indent=2)
                    + "\n"
                )
            else:
                for s in snaps:
                    stream.write(f"{s.env_name}/{s.snapshot_id} ({s.runtime})\n")
            stream.flush()
            return 0
        if args.action == "remove":
            if not args.env_name or not args.snapshot_id:
                err_stream.write(
                    "error: 'rlinf env snapshot remove' requires <env_name> <snapshot_id>\n"
                )
                err_stream.flush()
                return 2
            removed = store.remove(args.env_name, args.snapshot_id)
            stream.write(
                f"{'Removed' if removed else 'Not found'}: {args.env_name}/{args.snapshot_id}\n"
            )
            stream.flush()
            return 0 if removed else 1

    err_stream.write(f"error: unknown env subcommand {args.env_command!r}\n")
    err_stream.flush()
    return 2
