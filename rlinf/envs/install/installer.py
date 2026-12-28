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

"""Pure-Python four-stage environment installer (Probe -> Resolve -> Execute -> Verify).

All installed environments, isolated venvs, sandboxes, and metadata live under
one explicit ``--dir`` root (default ``./.rlinf``) with no hidden environment
variables or Rust toolchain dependencies.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import fcntl
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar

from ..host import HostCapabilities
from ..manifest import EnvManifest
from ..registry import EnvRegistry
from ..sandbox import (
    ArtifactRef,
    Sandbox,
    SandboxCapabilities,
    SandboxRegistry,
    SandboxSpec,
)

logger = logging.getLogger(__name__)
_PEP508_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*")


@dataclass(frozen=True)
class HostFacts:
    """Host capability snapshot captured in Stage 1 (Probe)."""

    os_name: str
    kernel: str
    has_kvm: bool
    uv_bin: str | None
    sandboxes: dict[str, SandboxCapabilities]
    capabilities: HostCapabilities | None = None


@dataclass(frozen=True)
class EnvInstallPlan:
    """Resolved installation plan produced in Stage 2 (Resolve)."""

    manifest: EnvManifest
    env_dir: Path
    sandbox: Sandbox | dict[str, Sandbox] | None
    slot_dir: Path
    install_venv_deps: bool = False
    use_mirror: bool = False
    steps: tuple[str, ...] = ()

    @property
    def sandbox_name(self) -> str | dict[str, str] | None:
        """Registered name(s) of the selected sandbox(es), or ``None`` if unsandboxed."""
        if isinstance(self.sandbox, Mapping):
            return {role: sb.name for role, sb in self.sandbox.items()}
        return self.sandbox.name if self.sandbox is not None else None


@dataclass(frozen=True)
class InstalledEnvRecord:
    """Registry record stored in ``<dir>/registry.json`` after Stage 3."""

    name: str
    sandbox: str | dict[str, str] | None
    slot_dir: str
    manifest: dict[str, Any]
    installed_at: float


@dataclass(frozen=True)
class VerifyReport:
    """Quick verification result produced in Stage 4 (Verify)."""

    name: str
    sandbox: str | None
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
    """Four-stage pure-Python environment installer scoped to one explicit ``--dir`` root."""

    CN_PYPI_MIRROR: ClassVar[str] = "https://mirrors.aliyun.com/pypi/simple/"
    SERVER_RUNTIME_DEPS: ClassVar[tuple[str, ...]] = ("aiohttp", "msgpack", "pyyaml")

    def __init__(self, env_dir: str | Path = ".rlinf") -> None:
        self.env_dir = Path(env_dir).expanduser().resolve()
        self._store = EnvRegistryStore(self.env_dir)

    @classmethod
    def probe_host(cls, *, env_dir: str | Path | None = None) -> HostFacts:
        """Stage 1 (Probe): inspect OS, kernel, CPU/NUMA, graphics, KVM, ``uv``, and sandboxes."""
        caps = HostCapabilities.probe(env_dir=env_dir)
        return HostFacts(
            os_name=caps.os_name,
            kernel=caps.kernel,
            has_kvm=Path("/dev/kvm").exists(),
            uv_bin=shutil.which("uv"),
            sandboxes=SandboxRegistry.probe_all(),
            capabilities=caps,
        )

    def _load_target_manifest(self, target: str | Path) -> EnvManifest:
        candidate = Path(target).expanduser()
        if candidate.is_file():
            if candidate.name == "openenv.yaml":
                from ..serving.openenv import OpenEnvAdapter

                return OpenEnvAdapter.parse_yaml(candidate)
            return EnvRegistry.from_raw_manifest(EnvManifest.read_raw_yaml(candidate))
        if candidate.is_dir():
            if (candidate / "manifest.yaml").is_file():
                return EnvRegistry.from_raw_manifest(
                    EnvManifest.read_raw_yaml(candidate / "manifest.yaml")
                )
            if (candidate / "openenv.yaml").is_file():
                from ..serving.openenv import OpenEnvAdapter

                return OpenEnvAdapter.parse_yaml(candidate / "openenv.yaml")
        return EnvRegistry.get(str(target), env_dir=self.env_dir)

    @staticmethod
    def _validate_manifest_sandbox(
        manifest: EnvManifest,
        sandboxes: Mapping[str, Sandbox],
        caps_map: Mapping[str, SandboxCapabilities],
        *,
        named: bool = False,
    ) -> None:
        """Require a declared loader and validate sandbox mode when the loader is importable."""
        if manifest.loader is None:
            raise ValueError(
                f"Environment {manifest.name!r} must declare an Env or VectorEnv loader."
            )
        try:
            factory = manifest.resolve_env_cls(None)
        except (ImportError, ValueError, KeyError, AttributeError):
            # Out-of-tree venv packages or cfg-dependent loaders (e.g. IsaacLab)
            # may not be resolvable in the installer host process; defer until launch.
            return
        from ..serving.inspector import _EnvInspector

        _EnvInspector.resolve_sandboxes(
            manifest.name, factory, sandboxes, caps_map, named=named
        )

    def resolve_plan(
        self,
        target: str | Path,
        *,
        sandbox: Sandbox | Mapping[str, Sandbox] | None = None,
        use_mirror: bool = False,
    ) -> EnvInstallPlan:
        """Stage 2 (Resolve): resolve manifest, target sandbox, and install steps."""
        manifest = self._load_target_manifest(target)
        blueprints, caps_map, named = SandboxRegistry.resolve_with_caps(
            manifest, override=sandbox
        )
        self._validate_manifest_sandbox(manifest, blueprints, caps_map, named=named)
        resolved_sandbox: Sandbox | dict[str, Sandbox] | None
        if not blueprints:
            resolved_sandbox = None
            resolved_manifest_sb: str | dict[str, str] | None = None
        elif named:
            resolved_sandbox = dict(blueprints)
            resolved_manifest_sb = {role: sb.name for role, sb in blueprints.items()}
        else:
            resolved_sandbox = next(iter(blueprints.values()))
            resolved_manifest_sb = resolved_sandbox.name
        manifest = replace(manifest, sandbox=resolved_manifest_sb)
        slot_dir = self.env_dir / "envs" / manifest.name

        steps: list[str] = [f"create slot {slot_dir}"]
        install_venv_deps = len(manifest.deps) > 0
        if install_venv_deps:
            steps.append(f"uv venv + install {len(manifest.deps)} deps into {slot_dir}")

        steps.append(f"write registry entry into {self._store.path}")
        return EnvInstallPlan(
            manifest=manifest,
            env_dir=self.env_dir,
            sandbox=resolved_sandbox,
            slot_dir=slot_dir,
            install_venv_deps=install_venv_deps,
            use_mirror=use_mirror,
            steps=tuple(steps),
        )

    @contextlib.contextmanager
    def _env_lock(self, env_dir: Path, name: str):
        """Serialize install, verify, remove, and rollback operations per environment."""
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

    @staticmethod
    def _resolve_rlinf_install_args() -> list[str] | None:
        """Resolve ``uv pip install --no-deps`` args for ``rlinf`` via standard package metadata."""
        import importlib.metadata
        from urllib.parse import unquote, urlsplit

        try:
            dist = importlib.metadata.distribution("rlinf")
        except importlib.metadata.PackageNotFoundError:
            return None

        raw_direct = dist.read_text("direct_url.json")
        if raw_direct:
            direct = json.loads(raw_direct)
            url = direct.get("url")
            if isinstance(url, str) and url:
                dir_info = direct.get("dir_info")
                if isinstance(dir_info, dict):
                    parsed = urlsplit(url)
                    local_path = (
                        unquote(parsed.path) if parsed.scheme == "file" else url
                    )
                    return (
                        ["-e", local_path] if dir_info.get("editable") else [local_path]
                    )
                vcs_info = direct.get("vcs_info")
                if isinstance(vcs_info, dict) and vcs_info.get("vcs"):
                    vcs = str(vcs_info["vcs"])
                    rev = vcs_info.get("commit_id") or vcs_info.get(
                        "requested_revision"
                    )
                    return [f"{vcs}+{url}@{rev}" if rev else f"{vcs}+{url}"]
                return [url]
        return [f"rlinf=={dist.version}"]

    def _provision_slot(
        self, plan: EnvInstallPlan, now: float
    ) -> tuple[InstalledEnvRecord, ArtifactRef]:
        """Build the slot and sandbox artifacts at ``plan.slot_dir`` (caller holds lock)."""
        if plan.install_venv_deps:
            uv_bin = shutil.which("uv")
            if uv_bin is None:
                raise RuntimeError(
                    "`uv` is required to install isolated Python venv dependencies."
                )
            venv_cmd = [uv_bin, "venv", str(plan.slot_dir)]
            if plan.manifest.python:
                venv_cmd.extend(["--python", plan.manifest.python])
            subprocess.run(venv_cmd, check=True)

            slot_python = str(plan.slot_dir / "bin" / "python")
            pip_cmd = [
                uv_bin,
                "pip",
                "install",
                "--python",
                slot_python,
            ]
            if plan.use_mirror:
                pip_cmd.extend(["--default-index", self.CN_PYPI_MIRROR])
            declared_pkgs: set[str] = set()
            for dep in plan.manifest.deps:
                match = _PEP508_NAME_RE.match(dep.strip())
                if match is not None:
                    declared_pkgs.add(re.sub(r"[-_.]+", "-", match.group(0)).lower())
            runtime_deps = [
                pkg for pkg in self.SERVER_RUNTIME_DEPS if pkg not in declared_pkgs
            ]
            pip_cmd.extend([*runtime_deps, *plan.manifest.deps])
            subprocess.run(pip_cmd, check=True)

            if "rlinf" not in declared_pkgs:
                rlinf_args = self._resolve_rlinf_install_args()
                if rlinf_args is not None:
                    rlinf_cmd = [
                        uv_bin,
                        "pip",
                        "install",
                        "--no-deps",
                        "--python",
                        slot_python,
                    ]
                    if plan.use_mirror:
                        rlinf_cmd.extend(["--default-index", self.CN_PYPI_MIRROR])
                    rlinf_cmd.extend(rlinf_args)
                    subprocess.run(rlinf_cmd, check=True)
        else:
            plan.slot_dir.mkdir(parents=True, exist_ok=True)

        if isinstance(plan.sandbox, Mapping):
            role_artifacts: dict[str, dict[str, str | None]] = {}
            summary_image: str | None = None
            summary_python: str | None = None
            for role, sb in plan.sandbox.items():
                ref = sb.prepare(plan.manifest, plan.env_dir)
                role_artifacts[role] = {
                    "path": str(ref.path) if ref.path else None,
                    "image": ref.image,
                    "python_executable": ref.python_executable,
                }
                if summary_image is None and ref.image is not None:
                    summary_image = ref.image
                if summary_python is None and ref.python_executable is not None:
                    summary_python = ref.python_executable
            artifact = ArtifactRef(
                path=plan.slot_dir,
                image=summary_image,
                python_executable=summary_python,
                metadata={"sandboxes": role_artifacts},
            )
        elif plan.sandbox is not None:
            artifact = plan.sandbox.prepare(plan.manifest, plan.env_dir)
        else:
            py_candidate = plan.slot_dir / "bin" / "python"
            artifact = ArtifactRef(
                path=plan.slot_dir,
                python_executable=(
                    str(py_candidate) if py_candidate.is_file() else sys.executable
                ),
            )

        record = InstalledEnvRecord(
            name=plan.manifest.name,
            sandbox=plan.sandbox_name,
            slot_dir=str(plan.slot_dir),
            manifest=plan.manifest.to_dict(),
            installed_at=now,
        )
        return record, artifact

    @staticmethod
    def _commit_registry_record(
        env_dir: Path, record: InstalledEnvRecord, artifact: ArtifactRef
    ) -> None:
        store = EnvRegistryStore(env_dir)

        def _apply_record(reg: dict[str, Any]) -> None:
            artifact_payload: dict[str, Any] = {
                "path": str(artifact.path) if artifact.path else None,
                "image": artifact.image,
                "python_executable": artifact.python_executable,
            }
            if artifact.metadata:
                artifact_payload["metadata"] = dict(artifact.metadata)
            reg["envs"][record.name] = {
                "sandbox": record.sandbox,
                "slot_dir": record.slot_dir,
                "manifest": record.manifest,
                "installed_at": record.installed_at,
                "artifact": artifact_payload,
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

    async def ainstall(
        self,
        plan: EnvInstallPlan,
        *,
        dry_run: bool = False,
        verify: bool = True,
    ) -> tuple[InstalledEnvRecord, VerifyReport | None]:
        """Asynchronous counterpart to :meth:`install` safe inside a running event loop."""
        return await asyncio.to_thread(
            self.install, plan, dry_run=dry_run, verify=verify
        )

    def remove(self, name: str) -> bool:
        """Remove an installed environment slot and its ``registry.json`` entry."""
        EnvManifest.validate_safe_name(name, field_name="name")
        removed = False
        with self._env_lock(self.env_dir, name):
            slot_dir = self.env_dir / "envs" / name
            if slot_dir.exists():
                shutil.rmtree(slot_dir, ignore_errors=True)
                removed = True

            def _drop(reg: dict[str, Any]) -> None:
                nonlocal removed
                if name in (reg.get("envs") or {}):
                    del reg["envs"][name]
                    removed = True

            if self._store.path.is_file():
                self._store.update(_drop)
        return removed

    async def verify(
        self,
        name: str,
        *,
        sandbox: Sandbox | Mapping[str, Sandbox] | None = None,
        manifest: EnvManifest | None = None,
    ) -> VerifyReport:
        """Stage 4 (Verify): run a live quick check on an installed environment."""
        start = time.monotonic()
        resolved_manifest = (
            manifest
            if manifest is not None
            else EnvRegistry.get(name, env_dir=self.env_dir)
        )
        blueprints, caps_map, named = SandboxRegistry.resolve_with_caps(
            resolved_manifest, override=sandbox
        )
        self._validate_manifest_sandbox(
            resolved_manifest, blueprints, caps_map, named=named
        )
        exec_roles = [
            (role, sb)
            for role, sb in blueprints.items()
            if caps_map[role].supports_exec
        ]
        sb_label = (
            ",".join(f"{r}:{sb.name}" for r, sb in blueprints.items())
            if named
            else (next(iter(blueprints.values())).name if blueprints else None)
        )
        if not exec_roles:
            py_candidate = (
                self.env_dir / "envs" / resolved_manifest.name / "bin" / "python"
            )
            python_cmd = str(py_candidate) if py_candidate.is_file() else sys.executable
            if resolved_manifest.verify_import:
                proc = await asyncio.to_thread(
                    subprocess.run,
                    [
                        python_cmd,
                        "-c",
                        "import importlib, sys; importlib.import_module(sys.argv[1])",
                        resolved_manifest.verify_import,
                    ],
                    capture_output=True,
                    text=True,
                )
                passed = proc.returncode == 0
                detail = (
                    "quick check passed"
                    if passed
                    else f"exit={proc.returncode}, stderr={proc.stderr.strip()}"
                )
            else:
                passed = True
                detail = "python environment ready"
            return VerifyReport(
                name=name,
                sandbox=sb_label,
                passed=passed,
                detail=detail,
                duration_s=time.monotonic() - start,
            )

        if any(sb.requires_task_start(resolved_manifest) for _, sb in exec_roles):
            return VerifyReport(
                name=name,
                sandbox=sb_label,
                passed=True,
                detail="sandbox available; templated runtime startup deferred until reset()",
                duration_s=time.monotonic() - start,
            )

        started: list[Sandbox] = []
        try:
            for role, inst in exec_roles:
                spec = SandboxSpec(
                    instance_id=f"verify-{name}-{role}-{uuid.uuid4().hex[:6]}",
                    resources=resolved_manifest.resources,
                    env_dir=self.env_dir,
                )
                await inst.start(resolved_manifest, spec)
                started.append(inst)
                healthy = await inst.health()
                if not healthy:
                    return VerifyReport(
                        name=name,
                        sandbox=sb_label,
                        passed=False,
                        detail=f"sandbox {role!r} health() returned False",
                        duration_s=time.monotonic() - start,
                    )
            primary_inst = exec_roles[0][1]
            if resolved_manifest.verify_import:
                py_candidate = (
                    self.env_dir / "envs" / resolved_manifest.name / "bin" / "python"
                )
                if py_candidate.is_file():
                    host_proc = await asyncio.to_thread(
                        subprocess.run,
                        [
                            str(py_candidate),
                            "-c",
                            "import importlib, sys; importlib.import_module(sys.argv[1])",
                            resolved_manifest.verify_import,
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if host_proc.returncode != 0:
                        return VerifyReport(
                            name=name,
                            sandbox=sb_label,
                            passed=False,
                            detail=(
                                f"exit={host_proc.returncode}, "
                                f"stderr={host_proc.stderr.strip()}"
                            ),
                            duration_s=time.monotonic() - start,
                        )
                    res = await primary_inst.exec("echo rlinf-env-ok")
                else:
                    res = await primary_inst.exec(
                        [
                            "python3",
                            "-c",
                            "import importlib, sys; importlib.import_module(sys.argv[1])",
                            resolved_manifest.verify_import,
                        ],
                    )
            else:
                res = await primary_inst.exec("echo rlinf-env-ok")
            passed = res.exit_code == 0 and not res.timed_out
            detail = (
                "quick check passed"
                if passed
                else f"exit={res.exit_code}, stderr={res.stderr.strip()}"
            )
            return VerifyReport(
                name=name,
                sandbox=sb_label,
                passed=passed,
                detail=detail,
                duration_s=time.monotonic() - start,
            )
        finally:
            for inst in reversed(started):
                await inst.close()

    def verify_sync(
        self,
        name: str,
        *,
        sandbox: Sandbox | Mapping[str, Sandbox] | None = None,
        manifest: EnvManifest | None = None,
    ) -> VerifyReport:
        """Synchronous convenience wrapper around :meth:`verify`."""

        def _run() -> VerifyReport:
            return asyncio.run(
                self.verify(
                    name,
                    sandbox=sandbox,
                    manifest=manifest,
                )
            )

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return _run()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(_run).result()

    def render_doctor(self, name: str | None = None) -> str:
        """Format a human-readable host and environment diagnostic report."""
        facts = self.probe_host(env_dir=self.env_dir)
        reg = self._store.read()
        lines = [
            f"Host: {facts.os_name} {facts.kernel} | KVM: {'yes' if facts.has_kvm else 'no'} | uv: {'yes' if facts.uv_bin else 'no'}",
        ]
        if facts.capabilities is not None:
            caps = facts.capabilities
            gfx_mode = "hardware" if caps.has_hardware_graphics else "software"
            lines.append(
                f"Compute: {len(caps.available_cpus)}/{caps.cpu_count} CPUs | "
                f"NUMA nodes: {caps.numa_nodes} | RAM: {caps.total_memory_mb} MiB"
            )
            lines.append(
                f"Graphics: {gfx_mode} | OSMesa: {'yes' if caps.has_osmesa else 'no'} | "
                f"lavapipe ICD: {caps.software_vulkan_icd or 'none'}"
            )
        lines.extend(
            [
                f"Env dir: {self.env_dir}",
                "Sandboxes:",
            ]
        )
        for sb_name, caps in facts.sandboxes.items():
            status = "ok" if caps.available else f"unavailable ({caps.reason})"
            lines.append(f"  - {sb_name} [{caps.isolation}]: {status}")

        installed = reg.get("envs") or {}
        lines.append(f"Installed envs ({len(installed)}):")
        for env_name, info in sorted(installed.items()):
            sb_label = info.get("sandbox") or "none"
            lines.append(
                f"  - {env_name} (sandbox={sb_label}, slot={info['slot_dir']})"
            )

        if name is not None:
            manifest = EnvRegistry.get(name, env_dir=self.env_dir)
            try:
                blueprints, caps_map, named = SandboxRegistry.resolve_with_caps(
                    manifest
                )
                self._validate_manifest_sandbox(
                    manifest, blueprints, caps_map, named=named
                )
                installed_flag = "yes" if name in installed else "no"
                if blueprints:
                    label = (
                        ",".join(f"{r}:{sb.name}" for r, sb in blueprints.items())
                        if named
                        else next(iter(blueprints.values())).name
                    )
                    lines.append(
                        f"Target {name!r}: ready via sandbox={label} "
                        f"(installed={installed_flag})"
                    )
                else:
                    lines.append(
                        f"Target {name!r}: ready (python env, "
                        f"installed={installed_flag})"
                    )
            except (RuntimeError, ValueError) as exc:
                lines.append(f"Target {name!r}: NOT READY ({exc})")

        return "\n".join(lines)
