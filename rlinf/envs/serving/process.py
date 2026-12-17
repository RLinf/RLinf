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
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from rlinf.cli.launcher import VenvResolver

from ..env import ShardConfig
from ..install.manifest import EnvManifest, LazyEnvLoader
from ..sandbox import SandboxRegistry, VenvSandbox
from .inspector import _EnvInspector


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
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


def serialize_manifest_for_remote(
    manifest: EnvManifest, *, context: str
) -> dict[str, Any]:
    """Serialize ``manifest`` for subprocess or cluster worker startup."""
    loader_ref = manifest.loader
    if isinstance(loader_ref, LazyEnvLoader):
        fn = loader_ref.resolve
        mod = getattr(fn, "__module__", None)
        qual = getattr(fn, "__qualname__", None)
        if mod and qual and "<locals>" not in qual:
            data = manifest.to_dict()
            data["loader"] = {"lazy_resolver": f"{mod}:{qual}"}
            return data
        raise ValueError(
            f"{context} requires a top-level importable LazyEnvLoader resolver "
            "(local closures cannot be imported across processes)."
        )
    if callable(loader_ref) and not isinstance(loader_ref, str):
        mod = getattr(loader_ref, "__module__", None)
        qual = getattr(loader_ref, "__qualname__", None)
        if mod and qual and "<locals>" not in qual:
            return replace(manifest, loader=f"{mod}:{qual}").to_dict()
        raise ValueError(
            f"{context} requires a top-level importable Env class/factory "
            "or registered EnvManifest (local closures cannot be imported across processes)."
        )
    return manifest.to_dict()


def build_isolated_subprocess_env(
    target_python: str | Path | None,
    *,
    manifest_env_vars: Mapping[str, str] | None = None,
    sandbox_env_vars: Mapping[str, str] | None = None,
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
    repo_root = str(Path(__file__).resolve().parents[3])
    existing_pp = child_env.get("PYTHONPATH", "")
    child_env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
    )
    if manifest_env_vars:
        child_env.update(manifest_env_vars)
    if sandbox_env_vars:
        child_env.update(sandbox_env_vars)
    return child_env


class IsolatedVenvProcess:
    """Lifecycle owner for an isolated-venv child running ``rlinf.envs.serving.process``."""

    def __init__(self) -> None:
        self.proc: subprocess.Popen[bytes] | None = None
        self._log_tail: deque[str] = deque(maxlen=64)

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
        timeout_s: float = 60.0,
    ) -> dict[str, Any]:
        """Spawn ``<target_python> -m rlinf.envs.serving.process`` and return its ready payload."""
        spec_dir = Path(tempfile.mkdtemp(prefix="rlinf-envsrv-"))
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
        )
        self.proc = proc
        drain_thread = threading.Thread(
            target=self._drain_output,
            args=(proc.stdout,),
            name=f"rlinf-envsrv-log-{proc.pid}",
            daemon=True,
        )
        drain_thread.start()

        deadline = time.monotonic() + timeout_s
        try:
            while time.monotonic() < deadline:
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
            self.terminate_sync()
            raise
        finally:
            with contextlib.suppress(OSError):
                spec_path.unlink(missing_ok=True)
                ready_path.unlink(missing_ok=True)
                spec_dir.rmdir()

    def terminate_sync(self) -> None:
        """Idempotently terminate the child process and close its output pipes."""
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(Exception):
                    proc.wait(timeout=2.0)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                with contextlib.suppress(Exception):
                    pipe.close()


def _run_subprocess_server(spec_path: Path) -> int:
    """Entry point invoked inside an isolated ``.venv`` by :meth:`EnvServer.start` or CLI."""
    from .server import EnvServer

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if spec.get("unlink_spec"):
        with contextlib.suppress(OSError):
            spec_path.unlink(missing_ok=True)
            spec_path.parent.rmdir()
    ready_file = spec.get("ready_file")
    ready_path = Path(ready_file) if ready_file else None

    async def _main() -> int:
        manifest = EnvManifest.from_dict(spec["manifest"])
        sandbox_cfg = spec.get("sandbox")
        sandbox = (
            SandboxRegistry.from_config(sandbox_cfg)
            if isinstance(sandbox_cfg, Mapping)
            else VenvSandbox()
        )
        # Inside the isolated child venv, sys.executable IS the target python.
        if isinstance(sandbox, VenvSandbox):
            sandbox = VenvSandbox(
                python=sys.executable,
                env_vars=sandbox.env_vars,
                warm_size=sandbox.warm_size,
            )
        raw_env_cfg = spec.get("env_cfg")
        env_cfg = (
            _EnvInspector.to_cfg_obj(raw_env_cfg) if raw_env_cfg is not None else None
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
        server = EnvServer.from_manifest(
            manifest,
            num_envs=num_envs,
            host=str(spec["host"]),
            port=int(spec["port"]),
            sandbox=sandbox,
            dir=spec["dir"],
            warm_size=int(spec["warm_size"]),
            env_cfg=env_cfg,
            compression=spec["compression"],
            device=spec.get("device"),
            lease_ttl_s=float(spec["lease_ttl_s"]),
            shard=ShardConfig(
                seed_offset=int(spec["seed_offset"]),
                total_num_processes=int(spec["total_num_processes"]),
                worker_info=worker_info,
                wrapper_cfg=spec.get("wrapper_cfg"),
            ),
        )
        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, stop_event.set)
        try:
            await server.start()
        except BaseException as exc:
            if ready_path is not None:
                _atomic_write_json(ready_path, {"error": repr(exc)})
            raise
        if ready_path is not None:
            _atomic_write_json(
                ready_path,
                {
                    "url": server.url,
                    "pid": os.getpid(),
                    "envs": server.env_descriptors(),
                    "methods": sorted(server.allowed_methods),
                    "meta": dict(server.meta),
                },
            )
        if spec.get("announce_banner"):
            sys.stdout.write(
                f"Serving env={server.name} (num_envs={server.num_envs}, "
                f"instances={len(server)}, warm={server.warm_count}) "
                f"at {server.url}\n"
            )
            sys.stdout.flush()
        try:
            await stop_event.wait()
        finally:
            await server.close()
        return 0

    return asyncio.run(_main())


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RLinf EnvServer process entry point.")
    parser.add_argument(
        "--spec-file",
        required=True,
        help="Path to the JSON launch specification.",
    )
    args = parser.parse_args(argv)
    return _run_subprocess_server(Path(args.spec_file))


if __name__ == "__main__":
    raise SystemExit(_cli_main())
