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

"""Run-local NVIDIA MPS daemon lifecycle, config validation, and runtime context."""

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

from omegaconf import DictConfig

from rlinf.scheduler.cluster.utils import parse_rank_config
from rlinf.scheduler.hardware.accelerators.accelerator import (
    AcceleratorType,
    AcceleratorUtil,
)
from rlinf.scheduler.hardware.accelerators.nvidia_gpu import (
    MPS_SESSION_ENV,
    mps_control,
)
from rlinf.utils.logging import get_logger

FULL_CAPS = {"rollout": 100, "env": 100}

# Linux sockaddr_un.sun_path is 108 bytes including NUL; keep CUDA_MPS_PIPE_DIRECTORY
# at or below 90 bytes so libcuda/MPS control socket suffixes always fit.
_MAX_MPS_PIPE_DIR_BYTES = 90
_CLIENT_SHUTDOWN_GRACE_S = 2.0
_CLIENT_SHUTDOWN_TERM_S = 5.0
_CLIENT_SHUTDOWN_KILL_S = 2.0
_CLIENT_POLL_INTERVAL_S = 0.1


def validate_int(
    name: str, value: object, *, minimum: int, maximum: int | None = None
) -> int:
    """Validate that a config value is a non-bool int within optional bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise ValueError(f"{name} must be {bound}, got {value!r}")
    return value


def component_placements(cfg: DictConfig) -> dict[str, object]:
    """Map each component name in cluster.component_placement to its raw placement spec."""
    raw = (cfg.get("cluster") or {}).get("component_placement") or {}
    placements: dict[str, object] = {}
    for components, placement in raw.items():
        for component in str(components).split(","):
            placements[component.strip()] = placement
    return placements


def parse_placement_gpus(spec: object) -> tuple[int, ...] | None:
    """Normalize a component_placement entry to sorted GPU indices, or None for 'all'."""
    if isinstance(spec, Mapping):
        if spec.get("node_group") == "node":
            return ()
        spec = spec.get("placement")
    if spec is None or isinstance(spec, bool):
        raise ValueError(f"Invalid component placement: {spec!r}")
    text = str(spec).strip()
    if not text:
        raise ValueError(f"Invalid component placement: {spec!r}")
    gpus: set[int] = set()
    use_all = False
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        fields = part.split(":")
        if len(fields) > 2:
            raise ValueError(f"Invalid component placement: {spec!r}")
        resource_spec = fields[0].strip()
        if not resource_spec:
            raise ValueError(f"Invalid component placement: {spec!r}")
        if resource_spec.lower() == "all":
            use_all = True
            continue
        try:
            ranks = parse_rank_config(resource_spec)
        except (AssertionError, ValueError) as error:
            raise ValueError(
                f"Invalid component placement {spec!r}: {error}"
            ) from error
        if not ranks or any(rank < 0 for rank in ranks):
            raise ValueError(f"Invalid component placement: {spec!r}")
        gpus.update(ranks)
    if use_all:
        return None
    if not gpus:
        raise ValueError(f"Invalid component placement: {spec!r}")
    return tuple(sorted(gpus))


def resolve_mps_gpu_indices(cfg: DictConfig) -> tuple[int, ...] | None:
    """Resolve physical GPU indices placed for env/rollout, or None for all host GPUs."""
    placements = component_placements(cfg)
    gpus: set[int] = set()
    use_all = False
    for side in ("env", "rollout"):
        if side not in placements:
            use_all = True
            continue
        parsed = parse_placement_gpus(placements[side])
        if parsed is None:
            use_all = True
        elif not parsed:
            raise ValueError(
                f"Managed MPS requires GPU placement for both env and rollout; "
                f"{side} has no GPU placement"
            )
        else:
            gpus.update(parsed)
    if use_all:
        return None
    if not gpus:
        raise ValueError("Managed MPS requires GPU placement for env or rollout")
    return tuple(sorted(gpus))


def resolve_group_caps(
    cfg: DictConfig, caps: dict[str, int] | None
) -> dict[str, int] | None:
    """Resolve logical worker sides (env/rollout) into configured group names."""
    if not caps:
        return None
    return {cfg[side]["group_name"]: cap for side, cap in caps.items()}


def validate_mps_config(
    cfg: DictConfig,
) -> tuple[dict[str, int], tuple[int, ...] | None]:
    """Validate formal-training MPS config and resolve quotas (defaulting to 100/100)."""
    mps = dict(cfg.get("mps") or {})
    cluster_cfg = cfg.get("cluster") or {}
    if int(cluster_cfg.get("num_nodes", 1)) != 1:
        raise ValueError("Managed MPS requires a single node")
    names = [(cfg.get(side) or {}).get("group_name") for side in ("env", "rollout")]
    if not all(isinstance(name, str) and name.strip() for name in names):
        raise ValueError("MPS requires non-empty env.group_name and rollout.group_name")
    other_names = [
        (cfg.get(side) or {}).get("group_name") for side in ("actor", "reward")
    ]
    if names[0] == names[1] or any(name in other_names for name in names):
        raise ValueError("MPS worker group names must be distinct from other groups")
    rollout_cfg = cfg.get("rollout") or {}
    rollout_backend = str(rollout_cfg.get("rollout_backend", "huggingface")).lower()
    if rollout_backend == "sglang":
        raise ValueError(
            "Managed MPS requires an in-process CUDA rollout backend; "
            "rollout.rollout_backend='sglang' is unsupported"
        )
    gpu_indices = resolve_mps_gpu_indices(cfg)
    caps = {
        side: 100
        if mps.get(f"{side}_percentage") is None
        else validate_int(
            f"mps.{side}_percentage",
            mps.get(f"{side}_percentage"),
            minimum=1,
            maximum=100,
        )
        for side in ("env", "rollout")
    }
    return caps, gpu_indices


@contextmanager
def handle_shutdown_signals() -> Iterator[Callable[[], None]]:
    """Convert SIGTERM to SystemExit(143) and guard teardown from repeat signals."""
    if threading.current_thread() is not threading.main_thread():
        yield lambda: None
        return

    teardown_started = False
    previous_sigint = signal.getsignal(signal.SIGINT)

    def _mark_teardown() -> None:
        nonlocal teardown_started
        teardown_started = True

    def _handle_shutdown_signal(signum: int, frame: object) -> None:
        nonlocal teardown_started
        if teardown_started:
            return
        teardown_started = True
        if signum == signal.SIGTERM:
            raise SystemExit(128 + signal.SIGTERM)
        if callable(previous_sigint):
            previous_sigint(signum, frame)

    previous_sigterm = signal.signal(signal.SIGTERM, _handle_shutdown_signal)
    if callable(previous_sigint):
        signal.signal(signal.SIGINT, _handle_shutdown_signal)
    else:
        previous_sigint = None
    try:
        yield _mark_teardown
    finally:
        teardown_started = True
        signal.signal(signal.SIGTERM, previous_sigterm)
        if previous_sigint is not None:
            signal.signal(signal.SIGINT, previous_sigint)


def _short_temp_dir(reserve_bytes: int) -> Path:
    """Return a temp base directory short enough for UNIX domain socket paths."""
    candidate = Path(tempfile.gettempdir()).resolve()
    if len(os.fsencode(str(candidate))) + 1 + reserve_bytes <= _MAX_MPS_PIPE_DIR_BYTES:
        return candidate
    return Path("/tmp")


def _pids(output: str) -> set[int]:
    """Parse the PID list returned by an MPS control command."""
    return {int(line) for line in output.splitlines() if line.strip().isdigit()}


def _env_pipe_pids(pipe_dir: str, *, exclude: set[int]) -> set[int]:
    """Find non-MPS processes still carrying this private daemon's pipe directory."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return set()
    target = os.fsencode(f"CUDA_MPS_PIPE_DIRECTORY={pipe_dir}")
    pids: set[int] = set()
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return set()
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid <= 1 or pid in exclude:
            continue
        pdir = proc_root / entry
        try:
            stat_fields = (pdir / "stat").read_text().rsplit(")", 1)[1].split()
            if stat_fields and stat_fields[0] == "Z":
                continue
            environ = (pdir / "environ").read_bytes()
            if target not in environ.split(b"\x00"):
                continue
            cmdline = (pdir / "cmdline").read_bytes().split(b"\x00", 1)[0]
            exe = os.path.basename(cmdline.decode(errors="ignore"))
            if exe.startswith("nvidia-cuda-mps"):
                continue
        except OSError:
            continue
        pids.add(pid)
    return pids


def _lingering_client_pids(
    environment: dict[str, str], *, exclude: set[int]
) -> set[int]:
    """Return attached MPS clients and child processes holding this daemon's pipe."""
    servers = _pids(mps_control(environment, "get_server_list"))
    attached: set[int] = set()
    for server in servers:
        attached |= _pids(mps_control(environment, f"get_client_list {server}"))
    env_holders = _env_pipe_pids(
        environment["CUDA_MPS_PIPE_DIRECTORY"],
        exclude=exclude | servers,
    )
    return {
        pid
        for pid in (attached | env_holders)
        if pid > 1 and pid not in exclude and pid not in servers
    }


def _wait_clients_empty(
    environment: dict[str, str], timeout_s: float, *, exclude: set[int]
) -> set[int]:
    """Poll until no other clients remain attached, returning any lingering PIDs."""
    deadline = time.monotonic() + timeout_s
    while True:
        remaining = _lingering_client_pids(environment, exclude=exclude)
        if not remaining:
            return set()
        left = deadline - time.monotonic()
        if left <= 0:
            return remaining
        time.sleep(min(_CLIENT_POLL_INTERVAL_S, left))


def _signal_clients(pids: set[int], sig: signal.Signals) -> None:
    for pid in sorted(pids):
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass


def _drain_clients(environment: dict[str, str]) -> None:
    """Wait briefly for private MPS clients to disconnect, then terminate stragglers."""
    exclude = {os.getpid(), os.getppid()}
    remaining = _wait_clients_empty(
        environment, _CLIENT_SHUTDOWN_GRACE_S, exclude=exclude
    )
    if not remaining:
        return
    get_logger().warning(
        f"MPS clients {sorted(remaining)} still attached at shutdown; sending SIGTERM"
    )
    _signal_clients(remaining, signal.SIGTERM)
    remaining = _wait_clients_empty(
        environment, _CLIENT_SHUTDOWN_TERM_S, exclude=exclude
    )
    if not remaining:
        return
    get_logger().warning(
        f"MPS clients {sorted(remaining)} ignored SIGTERM; sending SIGKILL"
    )
    _signal_clients(remaining, signal.SIGKILL)
    _wait_clients_empty(environment, _CLIENT_SHUTDOWN_KILL_S, exclude=exclude)


def gpu_inventory(gpu_indices: Sequence[int] | None = None) -> dict[str, str]:
    """Query physical GPU UUIDs for the selected indices and validate Volta+/non-MIG."""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,compute_cap", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    available: dict[int, tuple[str, str]] = {}
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        index, uuid, capability = (field.strip() for field in line.split(","))
        available[int(index)] = (uuid, capability)
    if not available:
        raise RuntimeError("No NVIDIA GPUs available for MPS")
    if gpu_indices is None:
        selected = sorted(available)
    else:
        selected = sorted(set(gpu_indices))
        if not selected:
            raise ValueError("Managed MPS requires at least one GPU index")
        missing = [idx for idx in selected if idx not in available]
        if missing:
            raise ValueError(
                f"Placed GPU index(es) {missing} not found on host "
                f"(available: {sorted(available)})"
            )
    devices: dict[str, str] = {}
    for idx in selected:
        uuid, capability = available[idx]
        if uuid.startswith("MIG-"):
            raise ValueError("Managed MPS does not support MIG devices")
        if float(capability) < 7:
            raise ValueError("Managed MPS requires Volta or newer NVIDIA GPUs")
        devices[str(idx)] = uuid
    # RLinf places workers by physical index independently of the shell's mask.
    if "MIG-" in os.environ.get("CUDA_VISIBLE_DEVICES", ""):
        raise ValueError("Managed MPS does not support MIG devices")
    return devices


def check_mps_prerequisites(gpu_indices: Sequence[int] | None = None) -> None:
    """Verify the current host supports NVIDIA MPS before starting trials."""
    accel_type = AcceleratorUtil.get_accelerator_type()
    if accel_type != AcceleratorType.NV_GPU:
        raise RuntimeError(
            f"NVIDIA MPS requires NVIDIA GPUs ({AcceleratorType.NV_GPU.value}), "
            f"but detected accelerator type {accel_type!r}"
        )
    missing = [
        binary
        for binary in ("nvidia-smi", "nvidia-cuda-mps-control")
        if shutil.which(binary) is None
    ]
    if missing:
        raise RuntimeError(
            "NVIDIA MPS requires executable(s) on PATH: " + ", ".join(missing)
        )
    gpu_inventory(gpu_indices)


def disabled_mps_environment(log_dir: Path) -> dict[str, str]:
    """Isolate native trials and unselected workers from inherited MPS daemons."""
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("CUDA_MPS_") and key != MPS_SESSION_ENV
    }
    digest = hashlib.sha256(os.fsencode(str(Path(log_dir).resolve()))).hexdigest()[:12]
    name = f"rlinf-mps-disabled-{digest}"
    environment["CUDA_MPS_PIPE_DIRECTORY"] = str(_short_temp_dir(len(name)) / name)
    return environment


@contextmanager
def mps_daemon(
    log_dir: Path, gpu_indices: Sequence[int] | None = None
) -> Iterator[tuple[dict[str, str], dict[str, str]]]:
    """Own a private daemon without changing os.environ.

    Args:
        log_dir: Directory for daemon logs.
        gpu_indices: Optional physical GPU indices to expose; defaults to all host GPUs.

    Yields:
        Client environment and the physical-index to GPU UUID mapping.
    """
    devices = gpu_inventory(gpu_indices)
    directory = Path(log_dir).resolve() / "mps"
    directory.mkdir(parents=True, exist_ok=True)
    # Reserve 24 bytes for "rlinf-mps-XXXXXXXX/pipes".
    pipe_root = Path(
        tempfile.mkdtemp(prefix="rlinf-mps-", dir=str(_short_temp_dir(24)))
    )
    pipes = pipe_root / "pipes"
    pipes.mkdir()
    environment = disabled_mps_environment(pipe_root)
    environment.update(
        CUDA_VISIBLE_DEVICES=",".join(devices.values()),
        CUDA_MPS_PIPE_DIRECTORY=str(pipes),
        CUDA_MPS_LOG_DIRECTORY=str(directory),
        CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="100",
    )
    started = False
    try:
        subprocess.run(
            ["nvidia-cuda-mps-control", "-d"],
            env=environment,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        started = True
        mps_control(environment, f"start_server -uid {os.getuid()}")
        yield environment, devices
    finally:
        try:
            if started:
                try:
                    _drain_clients(environment)
                    mps_control(environment, "quit")
                except subprocess.TimeoutExpired:
                    get_logger().warning(
                        "MPS daemon shutdown timed out; it will exit when remaining "
                        "clients disconnect"
                    )
                except (subprocess.CalledProcessError, OSError) as error:
                    get_logger().warning(
                        f"MPS daemon shutdown failed ({error}); continuing cleanup"
                    )
        finally:
            shutil.rmtree(pipe_root, ignore_errors=True)


@contextmanager
def mps_session(
    log_dir: Path,
    *,
    group_caps: dict[str, int] | None = None,
    gpu_indices: Sequence[int] | None = None,
) -> Iterator[dict[str, str]]:
    """Yield a child environment with worker quotas; absent caps disable MPS.

    The driver and unselected groups inherit a nonexistent pipe directory.
    Selected workers connect to the owned daemon before CUDA initializes.
    """
    if not group_caps:
        yield disabled_mps_environment(log_dir)
        return
    with mps_daemon(log_dir, gpu_indices=gpu_indices) as (environment, devices):
        session = {
            "groups": dict(group_caps),
            "devices": devices,
            "pipe_directory": environment["CUDA_MPS_PIPE_DIRECTORY"],
            "log_directory": environment["CUDA_MPS_LOG_DIRECTORY"],
        }
        child_environment = disabled_mps_environment(log_dir)
        child_environment[MPS_SESSION_ENV] = json.dumps(session)
        yield child_environment


@contextmanager
def managed_mps_context(cfg: DictConfig) -> Iterator[dict[str, int]]:
    """Own an in-process private MPS daemon and session env for formal training."""
    caps, gpu_indices = validate_mps_config(cfg)
    check_mps_prerequisites(gpu_indices)
    log_dir = Path(cfg.runner.logger.log_path).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    get_logger().info(f"Starting managed NVIDIA MPS with quotas {caps}")
    group_caps = resolve_group_caps(cfg, caps)
    with (
        handle_shutdown_signals() as mark_teardown,
        mps_session(
            log_dir, group_caps=group_caps, gpu_indices=gpu_indices
        ) as session_env,
    ):
        managed_keys = {key for key in os.environ if key.startswith("CUDA_MPS_")} | {
            "CUDA_MPS_PIPE_DIRECTORY",
            MPS_SESSION_ENV,
            "RAY_ADDRESS",
        }
        saved_env = {key: os.environ.get(key) for key in managed_keys}
        try:
            for key in list(os.environ):
                if key.startswith("CUDA_MPS_") or key == MPS_SESSION_ENV:
                    del os.environ[key]
            os.environ["CUDA_MPS_PIPE_DIRECTORY"] = session_env[
                "CUDA_MPS_PIPE_DIRECTORY"
            ]
            os.environ[MPS_SESSION_ENV] = session_env[MPS_SESSION_ENV]
            os.environ["RAY_ADDRESS"] = "local"
            yield caps
        finally:
            mark_teardown()
            try:
                from rlinf.scheduler.cluster.cluster import Cluster

                if Cluster.has_initialized() and getattr(
                    Cluster._instance, "_has_initialized", False
                ):
                    Cluster._instance.stop_distributed_log_collector()
            except Exception as error:
                get_logger().warning(
                    f"Failed to stop distributed log collector during MPS teardown: {error}"
                )
            if "ray" in sys.modules:
                import ray

                if ray.is_initialized():
                    ray.shutdown()
            for key, value in saved_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
