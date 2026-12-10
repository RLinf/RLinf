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

All installed environments, isolated venvs, runtimes, and metadata live under
one explicit ``--dir`` root (default ``./.rlinf``) with no hidden environment
variables. Designed to plug directly into the unified ``rlinf`` CLI.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from rlinf.utils.logging import get_logger

from .manifest import EnvManifest
from .protocols.envhub import EnvHubAdapter
from .protocols.openenv import OpenEnvAdapter
from .registry import EnvRegistry
from .runtime import LeaseSpec, RuntimeCapabilities, RuntimeRegistry
from .tuning import HostCapabilities, TuningResolver, TuningSpec, TuningUnavailableError

logger = get_logger()


@dataclass(frozen=True)
class HostFacts:
    """Host capability snapshot captured in Stage 1 (Probe)."""

    os_name: str
    kernel: str
    has_kvm: bool
    uv_bin: str | None
    cargo_bin: str | None
    runtimes: dict[str, RuntimeCapabilities]


@dataclass(frozen=True)
class EnvInstallPlan:
    """Resolved installation plan produced in Stage 2 (Resolve)."""

    manifest: EnvManifest
    env_dir: Path
    runtime_name: str
    slot_dir: Path
    cache_dir: Path | None = None
    envd_target: Path | None = None
    install_venv_deps: bool = False
    use_mirror: bool = False
    steps: tuple[str, ...] = ()


@dataclass(frozen=True)
class InstalledEnvRecord:
    """Registry record stored in ``<dir>/registry.json`` after Stage 3."""

    name: str
    runtime: str
    slot_dir: str
    manifest: dict[str, Any]
    installed_at: float
    envd_binary: str | None = None


@dataclass(frozen=True)
class VerifyReport:
    """Smoke verification result produced in Stage 4 (Verify)."""

    name: str
    runtime: str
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


class EnvInstaller:
    """Four-stage environment installer scoped to one explicit ``--dir`` root."""

    CN_PYPI_MIRROR: ClassVar[str] = "https://mirrors.aliyun.com/pypi/simple/"
    ENVD_RUNTIMES: ClassVar[frozenset[str]] = frozenset(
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
        """Stage 1 (Probe): inspect OS, kernel, KVM, toolchain, and runtime drivers."""
        return HostFacts(
            os_name=platform.system(),
            kernel=platform.release(),
            has_kvm=Path("/dev/kvm").exists(),
            uv_bin=shutil.which("uv"),
            cargo_bin=shutil.which("cargo"),
            runtimes=RuntimeRegistry.probe_all(),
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
            repo_id, _ = EnvHubAdapter.parse_uri(target_str)
            if dry_run:
                slug = EnvHubAdapter.sanitize_name(repo_id.replace("/", "_"))
                return EnvManifest(
                    name=slug,
                    mode="vector",
                    runtime="venv",
                    env_vars={"RLINF_ENVHUB_URI": target_str},
                )
            local_repo = EnvHubAdapter.fetch_repo(
                target_str,
                cache_dir=cache_dir or (self.env_dir / "cache"),
                fallback_cache_dir=self.env_dir / "cache",
            )
            return EnvHubAdapter.parse_pyproject(local_repo)
        if target_str.startswith("openenv://"):
            raw_ref = target_str.removeprefix("openenv://").strip("/")
            slug = EnvHubAdapter.sanitize_name(raw_ref.replace("/", "_"))
            return EnvManifest(
                name=slug or "openenv",
                mode="session",
                runtime="container",
                fallback_runtimes=("venv",),
                image=raw_ref,
            )
        candidate = Path(target)
        if candidate.is_file():
            if candidate.name == "openenv.yaml":
                return OpenEnvAdapter.parse_yaml(candidate)
            if candidate.name == "pyproject.toml":
                return EnvHubAdapter.parse_pyproject(candidate)
            return EnvManifest.from_yaml(candidate)
        if candidate.is_dir():
            if (candidate / "manifest.yaml").is_file():
                return EnvManifest.from_yaml(candidate / "manifest.yaml")
            if (candidate / "openenv.yaml").is_file():
                return OpenEnvAdapter.parse_yaml(candidate / "openenv.yaml")
            if (candidate / "pyproject.toml").is_file():
                return EnvHubAdapter.parse_pyproject(candidate / "pyproject.toml")
        return EnvRegistry.get(target_str, env_dir=self.env_dir)

    def resolve_plan(
        self,
        target: str | Path,
        *,
        cache_dir: str | Path | None = None,
        runtime: str | None = None,
        use_mirror: bool = False,
        dry_run: bool = False,
    ) -> EnvInstallPlan:
        """Stage 2 (Resolve): resolve manifest, target runtime, and install steps."""
        resolved_cache = Path(cache_dir).expanduser().resolve() if cache_dir else None
        manifest = self._load_target_manifest(
            target, cache_dir=resolved_cache, dry_run=dry_run
        )
        driver_cls = RuntimeRegistry.resolve(manifest, override=runtime)
        slot_dir = self.env_dir / "envs" / manifest.name

        steps: list[str] = [f"create slot {slot_dir}"]
        if resolved_cache is not None:
            steps.append(f"reuse shared read-only cache {resolved_cache}")
        install_venv_deps = driver_cls.name == "venv" and len(manifest.deps) > 0
        if install_venv_deps:
            steps.append(f"uv venv + install {len(manifest.deps)} deps into {slot_dir}")

        envd_target: Path | None = None
        if driver_cls.name in self.ENVD_RUNTIMES:
            envd_target = self.env_dir / "runtimes" / "bin" / "rlinf-envd"
            if not envd_target.is_file():
                steps.append(f"provision rlinf-envd into {envd_target}")

        steps.append(f"write registry entry into {self._store.path}")
        return EnvInstallPlan(
            manifest=manifest,
            env_dir=self.env_dir,
            runtime_name=driver_cls.name,
            slot_dir=slot_dir,
            cache_dir=resolved_cache,
            envd_target=envd_target,
            install_venv_deps=install_venv_deps,
            use_mirror=use_mirror,
            steps=tuple(steps),
        )

    @staticmethod
    def _maybe_build_local_envd(target: Path) -> Path | None:
        if target.is_file():
            return target
        cargo = shutil.which("cargo")
        crate_toml = Path(__file__).resolve().parent / "runtime" / "envd" / "Cargo.toml"
        if cargo is None or not crate_toml.is_file():
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        build_dir = target.parent / ".envd-build"

        # Prefer a fully static musl binary when the musl target is installed
        # so the same binary runs unmodified inside any container or VM guest.
        musl_triple = HostCapabilities.musl_target_triple()
        if HostCapabilities.has_musl_target():
            musl_env = dict(os.environ)
            existing_flags = musl_env.get("RUSTFLAGS", "").strip()
            static_flag = "-C target-feature=+crt-static"
            musl_env["RUSTFLAGS"] = (
                f"{existing_flags} {static_flag}".strip()
                if static_flag not in existing_flags
                else existing_flags
            )
            musl_proc = subprocess.run(
                [
                    cargo,
                    "build",
                    "--release",
                    "--target",
                    musl_triple,
                    "--manifest-path",
                    str(crate_toml),
                    "--target-dir",
                    str(build_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
                env=musl_env,
            )
            musl_built = build_dir / musl_triple / "release" / "rlinf-envd"
            if musl_proc.returncode == 0 and musl_built.is_file():
                shutil.copy2(musl_built, target)
                return target
            logger.warning(
                "Static musl build of rlinf-envd (%s) failed (rc=%s), falling back to native target: %s",
                musl_triple,
                musl_proc.returncode,
                musl_proc.stderr.strip()[:300],
            )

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
        built = build_dir / "release" / "rlinf-envd"
        if proc.returncode != 0 or not built.is_file():
            logger.warning(
                "Building local rlinf-envd failed (rc=%s): %s",
                proc.returncode,
                proc.stderr.strip()[:400],
            )
            return None
        shutil.copy2(built, target)
        return target

    def execute(
        self,
        plan: EnvInstallPlan,
        *,
        dry_run: bool = False,
    ) -> InstalledEnvRecord:
        """Stage 3 (Execute): install isolated env slot and update ``registry.json``."""
        now = time.time()
        if dry_run:
            return InstalledEnvRecord(
                name=plan.manifest.name,
                runtime=plan.runtime_name,
                slot_dir=str(plan.slot_dir),
                manifest=plan.manifest.to_dict(),
                installed_at=now,
                envd_binary=str(plan.envd_target) if plan.envd_target else None,
            )

        plan.env_dir.mkdir(parents=True, exist_ok=True)
        plan.slot_dir.parent.mkdir(parents=True, exist_ok=True)
        created_slot = not plan.slot_dir.exists()

        driver = RuntimeRegistry.get(plan.runtime_name)()
        try:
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

            artifact = driver.prepare(plan.manifest, plan.env_dir)
        except BaseException:
            if created_slot:
                shutil.rmtree(plan.slot_dir, ignore_errors=True)
            raise

        envd_bin: Path | None = None
        if plan.envd_target is not None:
            envd_bin = self._maybe_build_local_envd(plan.envd_target)

        record = InstalledEnvRecord(
            name=plan.manifest.name,
            runtime=plan.runtime_name,
            slot_dir=str(plan.slot_dir),
            manifest=plan.manifest.to_dict(),
            installed_at=now,
            envd_binary=str(envd_bin) if envd_bin else None,
        )
        store = EnvRegistryStore(plan.env_dir)
        reg = store.read()
        reg["envs"][record.name] = {
            "runtime": record.runtime,
            "slot_dir": record.slot_dir,
            "cache_dir": str(plan.cache_dir) if plan.cache_dir else None,
            "manifest": record.manifest,
            "installed_at": record.installed_at,
            "envd_binary": record.envd_binary,
            "artifact": {
                "path": str(artifact.path) if artifact.path else None,
                "image": artifact.image,
                "python_executable": artifact.python_executable,
            },
        }
        store.write(reg)
        return record

    async def verify(
        self,
        name: str,
        *,
        runtime: str | None = None,
    ) -> VerifyReport:
        """Stage 4 (Verify): run a live smoke check on an installed environment."""
        start = time.monotonic()
        reg = self._store.read()
        entry = (reg.get("envs") or {}).get(name)
        manifest = EnvRegistry.get(name, env_dir=self.env_dir)
        chosen_runtime = runtime or (entry["runtime"] if entry else None)
        driver_cls = RuntimeRegistry.resolve(manifest, override=chosen_runtime)
        driver = driver_cls()

        envd_path = (
            Path(entry["envd_binary"]) if entry and entry.get("envd_binary") else None
        )
        lease = LeaseSpec(
            lease_id=f"verify-{name}",
            resources=manifest.resources,
            env_dir=self.env_dir,
            envd_binary=envd_path,
        )
        inst = await driver.spawn(manifest, lease)
        try:
            healthy = await inst.health()
            if not healthy:
                return VerifyReport(
                    name=name,
                    runtime=driver_cls.name,
                    passed=False,
                    detail="instance health() returned False",
                    duration_s=time.monotonic() - start,
                )
            if manifest.verify_import:
                res = await inst.exec(
                    [
                        "python3",
                        "-c",
                        "import importlib, sys; importlib.import_module(sys.argv[1])",
                        manifest.verify_import,
                    ],
                    timeout_s=15.0,
                )
            else:
                res = await inst.exec("echo rlinf-env-ok", timeout_s=10.0)
            passed = res.exit_code == 0 and not res.timed_out
            detail = (
                "smoke check passed"
                if passed
                else f"exit={res.exit_code}, stderr={res.stderr.strip()}"
            )
            return VerifyReport(
                name=name,
                runtime=driver_cls.name,
                passed=passed,
                detail=detail,
                duration_s=time.monotonic() - start,
            )
        finally:
            await driver.destroy(inst)

    def verify_sync(
        self,
        name: str,
        *,
        runtime: str | None = None,
    ) -> VerifyReport:
        """Synchronous convenience wrapper around :meth:`verify`."""
        return asyncio.run(self.verify(name, runtime=runtime))

    def render_doctor(
        self,
        name: str | None = None,
        *,
        num_envs: int = 1,
        tuning: TuningSpec | dict[str, Any] | None = None,
    ) -> str:
        """Format a human-readable host, tuning, and environment diagnostic report."""
        facts = self.probe_host()
        host_caps = HostCapabilities.probe(env_dir=self.env_dir, use_cache=False)
        reg = self._store.read()
        lines = [
            f"Host: {facts.os_name} {facts.kernel} ({host_caps.arch}) | "
            f"CPUs: {host_caps.cpu_count} | RAM: {host_caps.total_memory_mb}MiB | "
            f"NUMA: {host_caps.numa_nodes} | KVM: {'yes' if host_caps.has_kvm_rw else 'no'} | "
            f"uv: {'yes' if facts.uv_bin else 'no'}",
            f"Env dir: {self.env_dir}",
            "Host Tuning Capabilities:",
            f"  - KSM: {'enabled' if host_caps.ksm_enabled else ('available (disabled)' if host_caps.ksm_available else 'unavailable')}",
            f"  - HugePages free: {host_caps.hugepages_free_mb}MiB",
            f"  - DRM render nodes: {', '.join(host_caps.render_nodes) if host_caps.render_nodes else 'none'}",
            f"  - vhost: net={'yes' if host_caps.has_vhost_net else 'no'}, vsock={'yes' if host_caps.has_vhost_vsock else 'no'}",
            f"  - Helpers: pasta={'yes' if host_caps.pasta_bin else 'no'}, virtiofsd={'yes' if host_caps.virtiofsd_bin else 'no'}",
        ]
        musl_triple = HostCapabilities.musl_target_triple(host_caps.arch)
        if host_caps.musl_target_installed:
            lines.append(f"  - rlinf-envd static musl ({musl_triple}): ok")
        else:
            lines.append(
                f"  - rlinf-envd static musl ({musl_triple}): missing "
                f"(hint: rustup target add {musl_triple})"
            )
        if host_caps.qemu.binary:
            q = host_caps.qemu
            lines.append(
                f"  - QEMU ({q.binary}): slirp={'yes' if q.has_slirp else 'no'}, "
                f"virgl={'yes' if q.has_virgl else 'no'}, "
                f"egl-headless={'yes' if q.has_egl_headless else 'no'}, "
                f"vsock={'yes' if q.has_vsock else 'no'}, "
                f"microvm={'yes' if q.has_microvm else 'no'}"
            )
        else:
            lines.append("  - QEMU: not found in PATH or <dir>/runtimes/bin")

        lines.append("Runtimes:")
        for rt_name, caps in facts.runtimes.items():
            status = "ok" if caps.available else f"unavailable ({caps.reason})"
            lines.append(f"  - {rt_name} [{caps.isolation}]: {status}")

        installed = reg.get("envs") or {}
        lines.append(f"Installed envs ({len(installed)}):")
        for env_name, info in sorted(installed.items()):
            lines.append(
                f"  - {env_name} (runtime={info['runtime']}, slot={info['slot_dir']})"
            )

        if name is not None:
            manifest = EnvRegistry.get(name, env_dir=self.env_dir)
            try:
                chosen = RuntimeRegistry.resolve(manifest)
                lines.append(
                    f"Target {name!r}: ready via runtime={chosen.name} "
                    f"(installed={'yes' if name in installed else 'no'})"
                )
                base_tuning = manifest.tuning or TuningSpec()
                override_tuning = (
                    tuning
                    if isinstance(tuning, TuningSpec)
                    else TuningSpec.from_dict(tuning)
                )
                effective_tuning = base_tuning.merge(override_tuning)
                envd_bin = self.env_dir / "runtimes" / "bin" / "rlinf-envd"
                has_kernel = bool(
                    effective_tuning.boot.kernel
                    or manifest.env_vars.get("RLINF_VM_KERNEL")
                )
                try:
                    plan = TuningResolver.resolve(
                        resources=manifest.resources,
                        tuning=effective_tuning,
                        runtime_name=chosen.name,
                        mode=manifest.mode,
                        network_enabled=manifest.network,
                        num_envs_per_node=num_envs,
                        host=host_caps,
                        env_dir=self.env_dir,
                        has_envd_binary=envd_bin.is_file(),
                        has_kernel=has_kernel,
                    )
                    lines.append(
                        f"  LaunchPlan: preset={plan.preset}, "
                        f"memory={plan.memory.memory_mb}MiB/{plan.memory.backing} (shm={plan.memory.shm_mb}MiB), "
                        f"disk={plan.disk.device}/{plan.disk.io_engine}/{plan.disk.shared_fs}, "
                        f"net={plan.network.mode}/{plan.network.control_channel}, "
                        f"gfx={plan.graphics.backend}, "
                        f"boot={plan.boot.mode}/{plan.boot.machine}/envd={plan.boot.envd_inject}"
                    )
                    for dec in plan.decisions:
                        lines.append(f"  - {dec.format_line()}")
                except TuningUnavailableError as exc:
                    lines.append(f"  Tuning NOT READY:\n{exc}")
            except RuntimeError as exc:
                lines.append(f"Target {name!r}: NOT READY ({exc})")

        return "\n".join(lines)
