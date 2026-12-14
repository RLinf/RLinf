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

"""Four-stage environment installer (Probe -> Resolve -> Execute -> Verify).

All installed environments, isolated venvs, sandboxes, and metadata live under
one explicit ``--dir`` root (default ``./.rlinf``) with no hidden environment
variables. Designed to plug directly into the unified ``rlinf`` CLI.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar

from rlinf.utils.logging import get_logger

from ..registry import EnvRegistry
from ..sandbox import LeaseSpec, Sandbox, SandboxCapabilities, SandboxRegistry
from .manifest import EnvManifest

logger = get_logger()


@dataclass(frozen=True)
class HostFacts:
    """Host capability snapshot captured in Stage 1 (Probe)."""

    os_name: str
    kernel: str
    has_kvm: bool
    uv_bin: str | None
    cargo_bin: str | None
    sandboxes: dict[str, SandboxCapabilities]


@dataclass(frozen=True)
class EnvInstallPlan:
    """Resolved installation plan produced in Stage 2 (Resolve)."""

    manifest: EnvManifest
    env_dir: Path
    sandbox: Sandbox
    slot_dir: Path
    cache_dir: Path | None = None
    envd_target: Path | None = None
    install_venv_deps: bool = False
    use_mirror: bool = False
    steps: tuple[str, ...] = ()

    @property
    def sandbox_name(self) -> str:
        """Registered name of the selected sandbox."""
        return self.sandbox.name


@dataclass(frozen=True)
class InstalledEnvRecord:
    """Registry record stored in ``<dir>/registry.json`` after Stage 3."""

    name: str
    sandbox: str
    slot_dir: str
    manifest: dict[str, Any]
    installed_at: float
    envd_binary: str | None = None
    cache_dir: str | None = None


@dataclass(frozen=True)
class VerifyReport:
    """Quick verification result produced in Stage 4 (Verify)."""

    name: str
    sandbox: str
    passed: bool
    detail: str
    duration_s: float = 0.0


class EnvRegistryStore:
    """Atomic reader/writer for ``<env_dir>/registry.json``."""

    def __init__(self, env_dir: str | Path) -> None:
        self.env_dir = Path(env_dir).expanduser().resolve()

    @property
    def path(self) -> Path:
        """Path to ``registry.json`` under ``env_dir``."""
        return self.env_dir / "registry.json"

    def read(self) -> dict[str, Any]:
        """Read ``registry.json`` or return an empty schema v1 structure."""
        if not self.path.is_file():
            return {"version": 1, "envs": {}}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        data.setdefault("version", 1)
        data.setdefault("envs", {})
        return data

    def write(self, data: dict[str, Any]) -> None:
        """Atomically persist ``data`` to ``registry.json``."""
        self.env_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".registry-", suffix=".tmp", dir=self.env_dir
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fp:
                fp.write(json.dumps(data, indent=2, sort_keys=True) + "\n")
            os.replace(tmp_name, self.path)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def update(self, mutator: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        """Perform an exclusive-locked read-modify-write on ``registry.json``."""
        self.env_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.env_dir / ".registry.lock"
        with open(lock_path, "a+", encoding="utf-8") as lock_fp:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
            try:
                reg = self.read()
                mutator(reg)
                self.write(reg)
                return reg
            finally:
                fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)


class EnvInstaller:
    """Four-stage environment installer scoped to one explicit ``--dir`` root."""

    CN_PYPI_MIRROR: ClassVar[str] = "https://mirrors.aliyun.com/pypi/simple/"
    ENVD_SANDBOXES: ClassVar[frozenset[str]] = frozenset(
        {
            "container",
            "lite_desktop",
            "bwrap",
            "nono",
            "crosvm",
            "qemu",
            "firecracker",
        }
    )

    def __init__(self, env_dir: str | Path = ".rlinf") -> None:
        self.env_dir = Path(env_dir).expanduser().resolve()
        self._store = EnvRegistryStore(self.env_dir)

    @classmethod
    def probe_host(cls) -> HostFacts:
        """Stage 1 (Probe): inspect OS, kernel, KVM, toolchain, and sandboxes."""
        return HostFacts(
            os_name=platform.system(),
            kernel=platform.release(),
            has_kvm=Path("/dev/kvm").exists(),
            uv_bin=shutil.which("uv"),
            cargo_bin=shutil.which("cargo"),
            sandboxes=SandboxRegistry.probe_all(),
        )

    def _load_target_manifest(
        self,
        target: str | Path,
        *,
        cache_dir: Path | None = None,
        dry_run: bool = False,
    ) -> EnvManifest:
        target_str = str(target).strip()
        if target_str.startswith("envhub://"):
            from ..pool.envhub import EnvHubAdapter

            repo_id, _ = EnvHubAdapter.parse_uri(target_str)
            if dry_run:
                slug = EnvHubAdapter.sanitize_name(repo_id.replace("/", "_"))
                return EnvManifest(
                    name=slug,
                    mode="vector",
                    sandbox="venv",
                    env_vars={"RLINF_ENVHUB_URI": target_str},
                )
            local_repo = EnvHubAdapter.fetch_repo(
                target_str,
                cache_dir=cache_dir or (self.env_dir / "cache"),
                fallback_cache_dir=self.env_dir / "cache",
            )
            return EnvHubAdapter.parse_pyproject(local_repo)
        if target_str.startswith("openenv://"):
            from ..pool.envhub import EnvHubAdapter

            raw_ref = target_str.removeprefix("openenv://").strip("/")
            slug = EnvHubAdapter.sanitize_name(raw_ref.replace("/", "_"))
            return EnvManifest(
                name=slug or "openenv",
                mode="session",
                sandbox="container",
                image=raw_ref,
            )
        candidate = Path(target).expanduser()
        if candidate.is_file():
            if candidate.name == "openenv.yaml":
                from ..pool.openenv import OpenEnvAdapter

                return OpenEnvAdapter.parse_yaml(candidate)
            if candidate.name == "pyproject.toml":
                from ..pool.envhub import EnvHubAdapter

                return EnvHubAdapter.parse_pyproject(candidate)
            return EnvManifest.from_yaml(candidate)
        if candidate.is_dir():
            if (candidate / "manifest.yaml").is_file():
                return EnvManifest.from_yaml(candidate / "manifest.yaml")
            if (candidate / "openenv.yaml").is_file():
                from ..pool.openenv import OpenEnvAdapter

                return OpenEnvAdapter.parse_yaml(candidate / "openenv.yaml")
            if (candidate / "pyproject.toml").is_file():
                from ..pool.envhub import EnvHubAdapter

                return EnvHubAdapter.parse_pyproject(candidate / "pyproject.toml")
        return EnvRegistry.get(target_str, env_dir=self.env_dir)

    def resolve_plan(
        self,
        target: str | Path,
        *,
        cache_dir: str | Path | None = None,
        sandbox: Sandbox | None = None,
        use_mirror: bool = False,
        dry_run: bool = False,
    ) -> EnvInstallPlan:
        """Stage 2 (Resolve): resolve manifest, target sandbox, and install steps."""
        resolved_cache = Path(cache_dir).expanduser().resolve() if cache_dir else None
        manifest = self._load_target_manifest(
            target, cache_dir=resolved_cache, dry_run=dry_run
        )
        resolved_sandbox = SandboxRegistry.resolve(manifest, override=sandbox)
        slot_dir = self.env_dir / "envs" / manifest.name

        steps: list[str] = [f"create slot {slot_dir}"]
        if resolved_cache is not None:
            steps.append(f"reuse shared read-only cache {resolved_cache}")
        install_venv_deps = resolved_sandbox.name == "venv" and len(manifest.deps) > 0
        if install_venv_deps:
            steps.append(f"uv venv + install {len(manifest.deps)} deps into {slot_dir}")

        envd_target: Path | None = None
        if resolved_sandbox.name in self.ENVD_SANDBOXES:
            envd_target = self.env_dir / "sandboxes" / "bin" / "rlinf-envd"
            if not envd_target.is_file():
                steps.append(f"provision rlinf-envd into {envd_target}")

        steps.append(f"write registry entry into {self._store.path}")
        return EnvInstallPlan(
            manifest=manifest,
            env_dir=self.env_dir,
            sandbox=resolved_sandbox,
            slot_dir=slot_dir,
            cache_dir=resolved_cache,
            envd_target=envd_target,
            install_venv_deps=install_venv_deps,
            use_mirror=use_mirror,
            steps=tuple(steps),
        )

    @staticmethod
    def _detect_static_musl_target() -> str | None:
        """Return an installed Linux musl Rust target triple for static ``rlinf-envd`` builds."""
        if platform.system().lower() != "linux":
            return None
        machine = platform.machine().lower()
        triple = {
            "x86_64": "x86_64-unknown-linux-musl",
            "amd64": "x86_64-unknown-linux-musl",
            "aarch64": "aarch64-unknown-linux-musl",
            "arm64": "aarch64-unknown-linux-musl",
        }.get(machine)
        if triple is None:
            return None
        rustup = shutil.which("rustup")
        if rustup is not None:
            proc = subprocess.run(
                [rustup, "target", "list", "--installed"],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and triple in proc.stdout.splitlines():
                return triple
        rustc = shutil.which("rustc")
        if rustc is not None:
            proc = subprocess.run(
                [rustc, "--print", "sysroot"],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                sysroot = Path(proc.stdout.strip())
                if (sysroot / "lib" / "rustlib" / triple / "lib").is_dir():
                    return triple
        return None

    @classmethod
    def _maybe_build_local_envd(cls, target: Path) -> Path | None:
        if target.is_file():
            return target
        cargo = shutil.which("cargo")
        crate_toml = (
            Path(__file__).resolve().parent.parent / "sandbox" / "envd" / "Cargo.toml"
        )
        if cargo is None or not crate_toml.is_file():
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        build_dir = target.parent / ".envd-build"
        musl_target = cls._detect_static_musl_target()
        cmd = [
            cargo,
            "build",
            "--release",
            "--manifest-path",
            str(crate_toml),
            "--target-dir",
            str(build_dir),
        ]
        if musl_target is not None:
            cmd.extend(["--target", musl_target])
            built = build_dir / musl_target / "release" / "rlinf-envd"
        else:
            built = build_dir / "release" / "rlinf-envd"
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        if (proc.returncode != 0 or not built.is_file()) and musl_target is not None:
            logger.warning(
                "Static musl rlinf-envd build (%s) failed (rc=%s); falling back to host target: %s",
                musl_target,
                proc.returncode,
                proc.stderr.strip()[:400],
            )
            musl_target = None
            built = build_dir / "release" / "rlinf-envd"
            proc = subprocess.run(
                [
                    cargo,
                    "build",
                    "--release",
                    "--manifest-path",
                    str(crate_toml),
                    "--target-dir",
                    str(build_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        if proc.returncode != 0 or not built.is_file():
            logger.warning(
                "Building local rlinf-envd failed (rc=%s): %s",
                proc.returncode,
                proc.stderr.strip()[:400],
            )
            return None
        if musl_target is None and platform.system().lower() == "linux":
            logger.info(
                "Built host-linked rlinf-envd (install a static musl Rust target "
                "such as x86_64-unknown-linux-musl for portable container binaries)."
            )
        fd, tmp_name = tempfile.mkstemp(prefix=".rlinf-envd-", dir=str(target.parent))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            shutil.copy2(built, tmp_path)
            os.replace(tmp_path, target)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return target

    @contextlib.contextmanager
    def _env_lock(self, env_dir: Path, name: str):
        """Serialize install, verify, and rollback operations per environment name."""
        lock_dir = env_dir / ".locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        safe_name = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)
        lock_path = lock_dir / f"{safe_name}.lock"
        with lock_path.open("a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def _provision_slot(
        self, plan: EnvInstallPlan, now: float
    ) -> tuple[InstalledEnvRecord, Any]:
        """Build the slot and sandbox artifacts at ``plan.slot_dir`` (caller holds lock)."""
        if plan.install_venv_deps:
            uv_bin = shutil.which("uv")
            if uv_bin is None:
                raise RuntimeError(
                    "`uv` is required to install isolated Python venv dependencies."
                )
            uv_env = dict(os.environ)
            if plan.cache_dir is not None:
                uv_cache = plan.cache_dir / "uv"
                if uv_cache.is_dir() or os.access(plan.cache_dir, os.W_OK):
                    uv_env["UV_CACHE_DIR"] = str(uv_cache)
            venv_cmd = [uv_bin, "venv", str(plan.slot_dir)]
            if plan.manifest.python:
                venv_cmd.extend(["--python", plan.manifest.python])
            subprocess.run(venv_cmd, check=True, env=uv_env)

            pip_cmd = [
                uv_bin,
                "pip",
                "install",
                "--python",
                str(plan.slot_dir / "bin" / "python"),
            ]
            if plan.use_mirror:
                pip_cmd.extend(["--default-index", self.CN_PYPI_MIRROR])
            pip_cmd.extend(plan.manifest.deps)
            subprocess.run(pip_cmd, check=True, env=uv_env)
        else:
            plan.slot_dir.mkdir(parents=True, exist_ok=True)

        artifact = plan.sandbox.prepare(plan.manifest, plan.env_dir)

        envd_bin: Path | None = None
        if plan.envd_target is not None:
            envd_bin = self._maybe_build_local_envd(plan.envd_target)

        record = InstalledEnvRecord(
            name=plan.manifest.name,
            sandbox=plan.sandbox_name,
            slot_dir=str(plan.slot_dir),
            manifest=plan.manifest.to_dict(),
            installed_at=now,
            envd_binary=str(envd_bin) if envd_bin else None,
            cache_dir=str(plan.cache_dir) if plan.cache_dir else None,
        )
        return record, artifact

    @staticmethod
    def _commit_registry_record(
        env_dir: Path, record: InstalledEnvRecord, artifact: Any
    ) -> None:
        store = EnvRegistryStore(env_dir)

        def _apply_record(reg: dict[str, Any]) -> None:
            reg["envs"][record.name] = {
                "sandbox": record.sandbox,
                "slot_dir": record.slot_dir,
                "cache_dir": record.cache_dir,
                "manifest": record.manifest,
                "installed_at": record.installed_at,
                "envd_binary": record.envd_binary,
                "artifact": {
                    "path": str(artifact.path) if artifact.path else None,
                    "image": artifact.image,
                    "python_executable": artifact.python_executable,
                },
            }

        store.update(_apply_record)

    def install(
        self,
        plan: EnvInstallPlan,
        *,
        dry_run: bool = False,
        verify: bool = True,
    ) -> tuple[InstalledEnvRecord, VerifyReport | None]:
        """Run Stage 3 + optional Stage 4 atomically under a per-environment lock.

        An existing slot is moved aside into a backup directory before building
        the new slot and restored if provisioning or verification fails.
        ``registry.json`` is updated only after verification succeeds.
        """
        now = time.time()
        if dry_run:
            return (
                InstalledEnvRecord(
                    name=plan.manifest.name,
                    sandbox=plan.sandbox_name,
                    slot_dir=str(plan.slot_dir),
                    manifest=plan.manifest.to_dict(),
                    installed_at=now,
                    envd_binary=str(plan.envd_target) if plan.envd_target else None,
                    cache_dir=str(plan.cache_dir) if plan.cache_dir else None,
                ),
                None,
            )

        plan.env_dir.mkdir(parents=True, exist_ok=True)
        plan.slot_dir.parent.mkdir(parents=True, exist_ok=True)

        with self._env_lock(plan.env_dir, plan.manifest.name):
            backup_dir: Path | None = None
            if plan.slot_dir.exists():
                backup_dir = (
                    plan.slot_dir.parent
                    / f".backup-{plan.manifest.name}-{uuid.uuid4().hex[:8]}"
                )
                os.replace(plan.slot_dir, backup_dir)

            def _restore_slot() -> None:
                if plan.slot_dir.exists():
                    shutil.rmtree(plan.slot_dir, ignore_errors=True)
                if backup_dir is not None and backup_dir.exists():
                    os.replace(backup_dir, plan.slot_dir)

            try:
                record, artifact = self._provision_slot(plan, now)
                report: VerifyReport | None = None
                if verify:
                    report = self.verify_sync(
                        record.name,
                        sandbox=plan.sandbox,
                        manifest=plan.manifest,
                        envd_binary=Path(record.envd_binary)
                        if record.envd_binary
                        else None,
                    )
                    if not report.passed:
                        _restore_slot()
                        return record, report
                self._commit_registry_record(plan.env_dir, record, artifact)
            except BaseException:
                _restore_slot()
                raise
            else:
                if backup_dir is not None and backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)
                return record, report

    def execute(
        self,
        plan: EnvInstallPlan,
        *,
        dry_run: bool = False,
    ) -> InstalledEnvRecord:
        """Stage 3 (Execute): install isolated env slot and update ``registry.json``."""
        record, _ = self.install(plan, dry_run=dry_run, verify=False)
        return record

    async def verify(
        self,
        name: str,
        *,
        sandbox: Sandbox | None = None,
        manifest: EnvManifest | None = None,
        envd_binary: Path | None = None,
    ) -> VerifyReport:
        """Stage 4 (Verify): run a live quick check on an installed environment."""
        start = time.monotonic()
        reg = self._store.read()
        entry = (reg.get("envs") or {}).get(name)
        resolved_manifest = (
            manifest
            if manifest is not None
            else EnvRegistry.get(name, env_dir=self.env_dir)
        )
        manifest_for_resolve = resolved_manifest
        if sandbox is None and entry and entry.get("sandbox"):
            manifest_for_resolve = replace(
                resolved_manifest, sandbox=str(entry["sandbox"])
            )
        inst = SandboxRegistry.resolve(manifest_for_resolve, override=sandbox)

        envd_path = (
            envd_binary
            if manifest is not None
            else (
                envd_binary
                or (
                    Path(entry["envd_binary"])
                    if entry and entry.get("envd_binary")
                    else None
                )
            )
        )
        lease = LeaseSpec(
            lease_id=f"verify-{name}-{uuid.uuid4().hex[:8]}",
            resources=resolved_manifest.resources,
            env_dir=self.env_dir,
            envd_binary=envd_path,
        )
        await inst.start(resolved_manifest, lease)
        try:
            healthy = await inst.health()
            if not healthy:
                return VerifyReport(
                    name=name,
                    sandbox=inst.name,
                    passed=False,
                    detail="sandbox health() returned False",
                    duration_s=time.monotonic() - start,
                )
            if resolved_manifest.verify_import:
                res = await inst.exec(
                    [
                        "python3",
                        "-c",
                        "import importlib, sys; importlib.import_module(sys.argv[1])",
                        resolved_manifest.verify_import,
                    ],
                    timeout_s=15.0,
                )
            else:
                res = await inst.exec("echo rlinf-env-ok", timeout_s=10.0)
            passed = res.exit_code == 0 and not res.timed_out
            detail = (
                "quick check passed"
                if passed
                else f"exit={res.exit_code}, stderr={res.stderr.strip()}"
            )
            return VerifyReport(
                name=name,
                sandbox=inst.name,
                passed=passed,
                detail=detail,
                duration_s=time.monotonic() - start,
            )
        finally:
            await inst.close()

    def verify_sync(
        self,
        name: str,
        *,
        sandbox: Sandbox | None = None,
        manifest: EnvManifest | None = None,
        envd_binary: Path | None = None,
    ) -> VerifyReport:
        """Synchronous convenience wrapper around :meth:`verify`."""
        return asyncio.run(
            self.verify(
                name,
                sandbox=sandbox,
                manifest=manifest,
                envd_binary=envd_binary,
            )
        )

    def render_doctor(self, name: str | None = None) -> str:
        """Format a human-readable host and environment diagnostic report."""
        facts = self.probe_host()
        reg = self._store.read()
        lines = [
            f"Host: {facts.os_name} {facts.kernel} | KVM: {'yes' if facts.has_kvm else 'no'} | uv: {'yes' if facts.uv_bin else 'no'}",
            f"Env dir: {self.env_dir}",
            "Sandboxes:",
        ]
        for sb_name, caps in facts.sandboxes.items():
            status = "ok" if caps.available else f"unavailable ({caps.reason})"
            lines.append(f"  - {sb_name} [{caps.isolation}]: {status}")

        installed = reg.get("envs") or {}
        lines.append(f"Installed envs ({len(installed)}):")
        for env_name, info in sorted(installed.items()):
            lines.append(
                f"  - {env_name} (sandbox={info['sandbox']}, slot={info['slot_dir']})"
            )

        if name is not None:
            manifest = EnvRegistry.get(name, env_dir=self.env_dir)
            try:
                chosen = SandboxRegistry.resolve(manifest)
                lines.append(
                    f"Target {name!r}: ready via sandbox={chosen.name} "
                    f"(installed={'yes' if name in installed else 'no'})"
                )
            except RuntimeError as exc:
                lines.append(f"Target {name!r}: NOT READY ({exc})")

        return "\n".join(lines)
