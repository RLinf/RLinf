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

"""Isolated virtual-environment subprocess launcher and CLI entry point for :class:`EnvServer`."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import ctypes
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from rlinf.cli.launcher import VenvResolver

from ..env import ShardConfig
from ..manifest import EnvManifest
from ..sandbox import ProcessGroupMixin, SandboxRegistry
from ..wrappers.spec import WrapperSpec
from .inspector import _EnvInspector


class IsolatedVenvProcess:
    """Lifecycle owner and subprocess entry point for isolated-venv :class:`EnvServer` instances."""

    def __init__(self) -> None:
        self.proc: subprocess.Popen[bytes] | None = None
        self._log_tail: deque[str] = deque(maxlen=64)

    @staticmethod
    def resolve_python(python_spec: str | Path) -> str:
        """Resolve and validate an explicit Python executable path or command name."""
        raw = str(python_spec).strip()
        if not raw:
            raise ValueError(
                f"Expected non-empty Python executable, got {python_spec!r}."
            )
        expanded = os.path.expanduser(raw)
        if os.sep not in expanded and (os.altsep is None or os.altsep not in expanded):
            found = shutil.which(expanded)
            if found is None:
                raise FileNotFoundError(
                    f"Configured Python executable {raw!r} not found in PATH."
                )
            return os.path.abspath(found)
        resolved = os.path.abspath(expanded)
        if not os.path.isfile(resolved):
            raise FileNotFoundError(
                f"Configured Python executable {raw!r} does not exist at {resolved!r}."
            )
        return resolved

    @staticmethod
    def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
        """Publish ``payload`` to ``path`` atomically via a sibling temp file + ``os.replace``."""
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{path.name}-", suffix=".tmp", dir=path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fp:
                fp.write(json.dumps(payload))
            os.replace(tmp_name, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise

    @staticmethod
    def build_env(
        target_python: str | Path | None,
        *,
        manifest_env_vars: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Build the environment dict for launching an :class:`EnvServer` in an isolated interpreter."""
        if target_python is not None:
            venv_root = VenvResolver.python_env_identity(target_python)
            if (venv_root / "pyvenv.cfg").is_file():
                child_env = VenvResolver.load_activate_env(venv_root, os.environ)
            else:
                child_env = dict(os.environ)
        else:
            child_env = dict(os.environ)
        if manifest_env_vars:
            child_env.update(manifest_env_vars)
        # Prepend repo_root after manifest env_vars so isolated venvs (which do not
        # install rlinf) can always import rlinf.envs.serving.process while keeping
        # any manifest PYTHONPATH entries intact.
        repo_root = str(Path(__file__).resolve().parents[3])
        existing_pp = child_env.get("PYTHONPATH", "")
        existing_entries = [p for p in existing_pp.split(os.pathsep) if p]
        if not existing_entries or existing_entries[0] != repo_root:
            child_env["PYTHONPATH"] = (
                f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
            )
        return child_env

    def _drain_output(self, stream: Any) -> None:
        """Continuously drain child stdout/stderr so pipe buffers never deadlock."""
        try:
            for raw_line in iter(stream.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if line:
                    self._log_tail.append(line)
        except Exception:
            pass
        finally:
            with contextlib.suppress(Exception):
                stream.close()

    async def start(
        self,
        target_python: str,
        *,
        write_spec: Callable[[Path, Path], None],
        env: dict[str, str],
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Spawn ``<target_python> -m rlinf.envs.serving.process`` and return its ready payload."""
        spec_dir = Path(tempfile.mkdtemp(prefix="rlinf-envsrv-"))
        try:
            os.chmod(spec_dir, 0o700)
            spec_path = spec_dir / "spec.json"
            ready_path = spec_dir / "ready.json"
            write_spec(spec_path, ready_path)

            self._log_tail.clear()
            proc = subprocess.Popen(
                [
                    target_python,
                    "-m",
                    "rlinf.envs.serving.process",
                    "--spec-file",
                    str(spec_path),
                ],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.proc = proc
            drain_thread = threading.Thread(
                target=self._drain_output,
                args=(proc.stdout,),
                name=f"rlinf-envsrv-log-{proc.pid}",
                daemon=True,
            )
            drain_thread.start()

            deadline = time.monotonic() + timeout_s if timeout_s is not None else None
            while deadline is None or time.monotonic() < deadline:
                if ready_path.is_file():
                    raw = ready_path.read_text(encoding="utf-8").strip()
                    if raw:
                        info = json.loads(raw)
                        if "error" in info:
                            raise RuntimeError(
                                f"Isolated EnvServer failed to start: {info['error']}"
                            )
                        return info
                if proc.poll() is not None:
                    drain_thread.join(timeout=2.0)
                    tail = "\n".join(self._log_tail).strip()
                    raise RuntimeError(
                        f"Isolated EnvServer ({target_python}) exited with code "
                        f"{proc.returncode}: {tail}"
                    )
                await asyncio.sleep(0.05)
            raise TimeoutError(
                f"Timed out waiting for isolated EnvServer ({target_python}) to bind."
            )
        except BaseException:
            await asyncio.shield(asyncio.to_thread(self.terminate_sync))
            raise
        finally:
            shutil.rmtree(spec_dir, ignore_errors=True)

    @staticmethod
    def _bind_parent_death_signal(parent_pid: int) -> bool:
        """Arm Linux ``PR_SET_PDEATHSIG(SIGTERM)`` and report whether ``parent_pid`` is alive."""
        if sys.platform == "linux":
            try:
                libc = ctypes.CDLL(None)
                # 1 is PR_SET_PDEATHSIG from <linux/prctl.h>.
                libc.prctl(
                    ctypes.c_int(1),
                    ctypes.c_ulong(int(signal.SIGTERM)),
                    ctypes.c_ulong(0),
                    ctypes.c_ulong(0),
                    ctypes.c_ulong(0),
                )
            except (OSError, AttributeError):
                pass
        return os.getppid() == parent_pid

    def terminate_sync(self) -> None:
        """Idempotently terminate the isolated process group and close its pipes."""
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        pgid = proc.pid
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    ProcessGroupMixin.terminate_pgid(pgid)
                with contextlib.suppress(Exception):
                    proc.wait(timeout=2.0)
        # Reap any surviving grandchildren left in the isolated process group
        # (e.g., non-daemon ProcessSandbox workers or native helper subprocesses).
        with contextlib.suppress(OSError):
            ProcessGroupMixin.terminate_pgid(pgid)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                with contextlib.suppress(Exception):
                    pipe.close()

    @classmethod
    def run_from_spec(cls, spec_path: Path) -> int:
        """Entry point invoked inside an isolated ``.venv`` by :meth:`EnvServer.start` or CLI."""
        from .server import EnvServer

        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        if spec.get("unlink_spec"):
            with contextlib.suppress(OSError):
                spec_path.unlink(missing_ok=True)
                spec_path.parent.rmdir()
        raw_parent_pid = spec.get("parent_pid")
        parent_pid = int(raw_parent_pid) if raw_parent_pid is not None else None
        if parent_pid is not None and not cls._bind_parent_death_signal(parent_pid):
            return 0
        ready_file = spec.get("ready_file")
        ready_path = Path(ready_file) if ready_file else None

        async def _main() -> int:
            manifest = EnvManifest.from_dict(spec["manifest"])
            sandbox_cfg = spec.get("sandbox")
            sandbox = (
                SandboxRegistry.from_config(sandbox_cfg)
                if isinstance(sandbox_cfg, Mapping)
                else None
            )
            raw_env_cfg = spec.get("env_cfg")
            env_cfg = (
                _EnvInspector.to_cfg_obj(raw_env_cfg)
                if raw_env_cfg is not None
                else None
            )
            raw_wi = spec.get("worker_info")
            worker_info = (
                argparse.Namespace(**raw_wi) if isinstance(raw_wi, Mapping) else None
            )
            raw_num_envs = spec["num_envs"]
            num_envs: int | list[int] = (
                [int(n) for n in raw_num_envs]
                if isinstance(raw_num_envs, list)
                else int(raw_num_envs)
            )
            raw_ttl = spec.get("lease_ttl_s")
            lease_ttl_s = float(raw_ttl) if raw_ttl is not None else None
            raw_wrappers = spec.get("wrappers")
            wrappers = [
                WrapperSpec.from_dict(item)
                for item in (raw_wrappers if isinstance(raw_wrappers, Sequence) else ())
            ]
            server = EnvServer.from_manifest(
                manifest,
                num_envs=num_envs,
                host=str(spec["host"]),
                port=int(spec["port"]),
                python=sys.executable,
                sandbox=sandbox,
                dir=spec["dir"],
                warm_size=int(spec["warm_size"]),
                env_cfg=env_cfg,
                compression=spec["compression"],
                device=spec.get("device"),
                lease_ttl_s=lease_ttl_s,
                shard=ShardConfig(
                    seed_offset=int(spec["seed_offset"]),
                    total_num_processes=int(spec["total_num_processes"]),
                    worker_info=worker_info,
                    rank=int(spec.get("rank", 0)),
                ),
                wrappers=wrappers,
            )

            def _on_start_error(exc: BaseException) -> None:
                if ready_path is not None:
                    cls.write_json_atomic(ready_path, {"error": repr(exc)})

            def _on_ready(srv: EnvServer[Any]) -> None:
                if ready_path is not None:
                    cls.write_json_atomic(
                        ready_path,
                        {
                            "url": srv.url,
                            "pid": os.getpid(),
                            "envs": srv.env_descriptors(),
                            "methods": sorted(srv.allowed_methods),
                            "meta": dict(srv.meta),
                            "warm_count": srv.warm_count,
                        },
                    )
                if spec.get("announce_banner"):
                    sys.stdout.write(f"{srv.format_banner()}\n")
                    sys.stdout.flush()

            await server.serve_forever(
                on_ready=_on_ready,
                on_start_error=_on_start_error,
            )
            return 0

        try:
            return asyncio.run(_main())
        finally:
            if (
                parent_pid is not None
                and os.getppid() != parent_pid
                and os.getpgrp() == os.getpid()
            ):
                with contextlib.suppress(OSError, ValueError):
                    signal.signal(signal.SIGTERM, signal.SIG_IGN)
                    os.killpg(os.getpid(), signal.SIGTERM)

    @classmethod
    def cli_main(cls, argv: Sequence[str] | None = None) -> int:
        """Parse CLI arguments and launch the isolated :class:`EnvServer` process."""
        parser = argparse.ArgumentParser(
            description="RLinf EnvServer process entry point."
        )
        parser.add_argument(
            "--spec-file",
            required=True,
            help="Path to the JSON launch specification.",
        )
        args = parser.parse_args(argv)
        return cls.run_from_spec(Path(args.spec_file))


if __name__ == "__main__":
    raise SystemExit(IsolatedVenvProcess.cli_main())
