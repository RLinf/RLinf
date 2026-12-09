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
from typing import Any

from rlinf.utils.logging import get_logger

from .manifest import EnvManifest
from .protocols.openenv import parse_openenv_yaml
from .registry import get_env_manifest
from .runtime import (
    LeaseSpec,
    RuntimeCapabilities,
    get_runtime_driver,
    probe_all_runtimes,
    resolve_runtime_driver,
)

logger = get_logger()

_CN_PYPI_MIRROR = "https://mirrors.aliyun.com/pypi/simple/"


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


def probe_host() -> HostFacts:
    """Stage 1 (Probe): inspect OS, kernel, KVM, toolchain, and runtime drivers."""
    return HostFacts(
        os_name=platform.system(),
        kernel=platform.release(),
        has_kvm=Path("/dev/kvm").exists(),
        uv_bin=shutil.which("uv"),
        cargo_bin=shutil.which("cargo"),
        runtimes=probe_all_runtimes(),
    )


def _load_target_manifest(target: str | Path, *, env_dir: Path) -> EnvManifest:
    candidate = Path(target)
    if candidate.is_file():
        if candidate.name == "openenv.yaml":
            return parse_openenv_yaml(candidate)
        return EnvManifest.from_yaml(candidate)
    if candidate.is_dir():
        if (candidate / "manifest.yaml").is_file():
            return EnvManifest.from_yaml(candidate / "manifest.yaml")
        if (candidate / "openenv.yaml").is_file():
            return parse_openenv_yaml(candidate / "openenv.yaml")
    return get_env_manifest(str(target), env_dir=env_dir)


def resolve_env_install_plan(
    target: str | Path,
    *,
    env_dir: str | Path = ".rlinf",
    runtime: str | None = None,
    use_mirror: bool = False,
) -> EnvInstallPlan:
    """Stage 2 (Resolve): resolve manifest, target runtime, and install steps."""
    root = Path(env_dir).expanduser().resolve()
    manifest = _load_target_manifest(target, env_dir=root)
    driver_cls = resolve_runtime_driver(manifest, override=runtime)
    slot_dir = root / "envs" / manifest.name

    steps: list[str] = [f"create slot {slot_dir}"]
    install_venv_deps = driver_cls.name == "venv" and len(manifest.deps) > 0
    if install_venv_deps:
        steps.append(f"uv venv + install {len(manifest.deps)} deps into {slot_dir}")

    envd_target: Path | None = None
    if driver_cls.name in ("container", "bwrap", "nono"):
        envd_target = root / "runtimes" / "bin" / "rlinf-envd"
        if not envd_target.is_file():
            steps.append(f"provision rlinf-envd into {envd_target}")

    steps.append(f"write registry entry into {root / 'registry.json'}")
    return EnvInstallPlan(
        manifest=manifest,
        env_dir=root,
        runtime_name=driver_cls.name,
        slot_dir=slot_dir,
        envd_target=envd_target,
        install_venv_deps=install_venv_deps,
        use_mirror=use_mirror,
        steps=tuple(steps),
    )


def _read_registry(env_dir: Path) -> dict[str, Any]:
    reg_path = env_dir / "registry.json"
    if not reg_path.is_file():
        return {"version": 1, "envs": {}}
    data = json.loads(reg_path.read_text(encoding="utf-8"))
    data.setdefault("version", 1)
    data.setdefault("envs", {})
    return data


def _write_registry(env_dir: Path, data: dict[str, Any]) -> None:
    env_dir.mkdir(parents=True, exist_ok=True)
    reg_path = env_dir / "registry.json"
    fd, tmp_name = tempfile.mkstemp(prefix=".registry-", suffix=".tmp", dir=env_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(json.dumps(data, indent=2, sort_keys=True) + "\n")
        os.replace(tmp_name, reg_path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _maybe_build_local_envd(target: Path) -> Path | None:
    if target.is_file():
        return target
    cargo = shutil.which("cargo")
    crate_toml = Path(__file__).resolve().parent / "runtime" / "envd" / "Cargo.toml"
    if cargo is None or not crate_toml.is_file():
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    build_dir = target.parent / ".envd-build"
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


def execute_env_install(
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

    driver = get_runtime_driver(plan.runtime_name)()
    try:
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

            pip_cmd = [
                uv_bin,
                "pip",
                "install",
                "--python",
                str(plan.slot_dir / "bin" / "python"),
            ]
            if plan.use_mirror:
                pip_cmd.extend(["--default-index", _CN_PYPI_MIRROR])
            pip_cmd.extend(plan.manifest.deps)
            subprocess.run(pip_cmd, check=True)
        else:
            plan.slot_dir.mkdir(parents=True, exist_ok=True)

        artifact = driver.prepare(plan.manifest, plan.env_dir)
    except BaseException:
        if created_slot:
            shutil.rmtree(plan.slot_dir, ignore_errors=True)
        raise

    envd_bin: Path | None = None
    if plan.envd_target is not None:
        envd_bin = _maybe_build_local_envd(plan.envd_target)

    record = InstalledEnvRecord(
        name=plan.manifest.name,
        runtime=plan.runtime_name,
        slot_dir=str(plan.slot_dir),
        manifest=plan.manifest.to_dict(),
        installed_at=now,
        envd_binary=str(envd_bin) if envd_bin else None,
    )
    reg = _read_registry(plan.env_dir)
    reg["envs"][record.name] = {
        "runtime": record.runtime,
        "slot_dir": record.slot_dir,
        "manifest": record.manifest,
        "installed_at": record.installed_at,
        "envd_binary": record.envd_binary,
        "artifact": {
            "path": str(artifact.path) if artifact.path else None,
            "image": artifact.image,
            "python_executable": artifact.python_executable,
        },
    }
    _write_registry(plan.env_dir, reg)
    return record


async def verify_installed_env(
    name: str,
    *,
    env_dir: str | Path = ".rlinf",
    runtime: str | None = None,
) -> VerifyReport:
    """Stage 4 (Verify): run a live smoke check on an installed environment."""
    root = Path(env_dir).expanduser().resolve()
    start = time.monotonic()
    reg = _read_registry(root)
    entry = (reg.get("envs") or {}).get(name)
    manifest = get_env_manifest(name, env_dir=root)
    chosen_runtime = runtime or (entry["runtime"] if entry else None)
    driver_cls = resolve_runtime_driver(manifest, override=chosen_runtime)
    driver = driver_cls()

    envd_path = (
        Path(entry["envd_binary"]) if entry and entry.get("envd_binary") else None
    )
    lease = LeaseSpec(
        lease_id=f"verify-{name}",
        resources=manifest.resources,
        env_dir=root,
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


def verify_installed_env_sync(
    name: str,
    *,
    env_dir: str | Path = ".rlinf",
    runtime: str | None = None,
) -> VerifyReport:
    """Synchronous convenience wrapper around :func:`verify_installed_env`."""
    return asyncio.run(verify_installed_env(name, env_dir=env_dir, runtime=runtime))


def render_env_doctor(
    name: str | None = None,
    *,
    env_dir: str | Path = ".rlinf",
) -> str:
    """Format a human-readable host and environment diagnostic report."""
    facts = probe_host()
    root = Path(env_dir).expanduser().resolve()
    reg = _read_registry(root)
    lines = [
        f"Host: {facts.os_name} {facts.kernel} | KVM: {'yes' if facts.has_kvm else 'no'} | uv: {'yes' if facts.uv_bin else 'no'}",
        f"Env dir: {root}",
        "Runtimes:",
    ]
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
        manifest = get_env_manifest(name, env_dir=root)
        try:
            chosen = resolve_runtime_driver(manifest)
            lines.append(
                f"Target {name!r}: ready via runtime={chosen.name} "
                f"(installed={'yes' if name in installed else 'no'})"
            )
        except RuntimeError as exc:
            lines.append(f"Target {name!r}: NOT READY ({exc})")

    return "\n".join(lines)
