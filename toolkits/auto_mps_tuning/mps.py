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

"""Own private NVIDIA MPS daemons for tuning and training subprocesses."""

import hashlib
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from rlinf.scheduler.hardware.accelerators.accelerator import (
    AcceleratorType,
    AcceleratorUtil,
)
from rlinf.scheduler.hardware.accelerators.nvidia_mps import gpu_inventory
from rlinf.utils.logging import get_logger

# Linux sockaddr_un.sun_path is 108 bytes including NUL; keep CUDA_MPS_PIPE_DIRECTORY
# at or below 90 bytes so libcuda/MPS control socket suffixes always fit.
_MAX_MPS_PIPE_DIR_BYTES = 90
_MPS_CLIENT_POLL_INTERVAL_S = 0.1
_CLIENT_SHUTDOWN_GRACE_S = 2.0
_CLIENT_SHUTDOWN_TERM_S = 5.0
_CLIENT_SHUTDOWN_KILL_S = 2.0


@contextmanager
def handle_signals() -> Iterator[None]:
    """Convert SIGTERM to SystemExit(143) and shield teardown from repeat signals."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    prev_term = signal.getsignal(signal.SIGTERM)
    prev_int = signal.getsignal(signal.SIGINT)

    def _on_signal(signum: int, frame: Any) -> None:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if callable(prev_int):
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        if signum == signal.SIGTERM:
            raise SystemExit(128 + signal.SIGTERM)
        if callable(prev_int):
            prev_int(signum, frame)

    signal.signal(signal.SIGTERM, _on_signal)
    if callable(prev_int):
        signal.signal(signal.SIGINT, _on_signal)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)


def run_child(
    command: list[str],
    env: dict[str, str],
    *,
    stdout: Any = None,
    stderr: Any = None,
    timeout: float | None = None,
) -> int:
    """Run a child process, sending SIGTERM before escalating to SIGKILL on unwind."""
    with subprocess.Popen(command, stdout=stdout, stderr=stderr, env=env) as process:
        try:
            return process.wait(timeout=timeout)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def mps_control(environment: dict[str, str], command: str) -> str:
    """Send a command to the private MPS service."""
    return subprocess.run(
        ["nvidia-cuda-mps-control"],
        input=command + "\n",
        text=True,
        capture_output=True,
        env=environment,
        check=True,
        timeout=60 if command == "quit" else 30,
    ).stdout.strip()


def _parse_mps_pids(output: str) -> set[int]:
    """Parse integer PIDs returned by an MPS control query."""
    return {int(line) for line in output.splitlines() if line.strip().isdigit()}


def wait_for_mps_clients(
    environment: dict[str, str], expected: set[int], timeout_s: float = 30
) -> None:
    """Wait until all expected client PIDs appear on the private MPS server."""
    deadline = time.monotonic() + timeout_s
    missing = expected.copy()
    while missing:
        missing -= attached_client_pids(environment, exclude=set())
        if not missing:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"CUDA clients {sorted(missing)} did not attach to MPS")
        time.sleep(min(_MPS_CLIENT_POLL_INTERVAL_S, remaining))


def _short_temp_dir(reserve_bytes: int) -> Path:
    """Return a temp base directory short enough for UNIX domain socket paths."""
    candidate = Path(tempfile.gettempdir()).resolve()
    if len(os.fsencode(str(candidate))) + 1 + reserve_bytes <= _MAX_MPS_PIPE_DIR_BYTES:
        return candidate
    return Path("/tmp")


def attached_client_pids(environment: dict[str, str], *, exclude: set[int]) -> set[int]:
    """Return CUDA client PIDs currently attached to this private MPS server."""
    servers = _parse_mps_pids(mps_control(environment, "get_server_list"))
    attached: set[int] = set()
    for server in servers:
        attached |= _parse_mps_pids(
            mps_control(environment, f"get_client_list {server}")
        )
    return {
        pid for pid in attached if pid > 1 and pid not in exclude and pid not in servers
    }


def _wait_clients_empty(
    environment: dict[str, str], timeout_s: float, *, exclude: set[int]
) -> set[int]:
    """Poll until no attached CUDA clients remain, returning any lingering PIDs."""
    deadline = time.monotonic() + timeout_s
    while True:
        remaining = attached_client_pids(environment, exclude=exclude)
        if not remaining:
            return set()
        left = deadline - time.monotonic()
        if left <= 0:
            return remaining
        time.sleep(min(_MPS_CLIENT_POLL_INTERVAL_S, left))


def _signal_clients(pids: set[int], sig: signal.Signals) -> None:
    for pid in sorted(pids):
        try:
            os.kill(pid, sig)
        except OSError:
            pass


def _drain_clients(environment: dict[str, str]) -> None:
    """Wait briefly for attached CUDA clients to disconnect, then terminate stragglers."""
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


def _selected_devices(gpu_indices: Sequence[int] | None = None) -> dict[str, str]:
    """Query physical GPU UUIDs for the selected indices and validate Volta+/non-MIG."""
    available = gpu_inventory()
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


def check_mps_prerequisites(gpu_indices: Sequence[int] | None = None) -> dict[str, str]:
    """Verify the current host supports NVIDIA MPS before starting a daemon."""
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
    return _selected_devices(gpu_indices)


def disabled_mps_environment(log_dir: Path) -> dict[str, str]:
    """Isolate native trials and unselected workers from inherited MPS daemons."""
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("CUDA_MPS_")
    }
    digest = hashlib.sha256(os.fsencode(str(Path(log_dir).resolve()))).hexdigest()[:12]
    name = f"rlinf-mps-disabled-{digest}"
    environment["CUDA_MPS_PIPE_DIRECTORY"] = str(_short_temp_dir(len(name)) / name)
    return environment


def _stop_daemon_process(environment: dict[str, str]) -> None:
    """Always try to quit the private daemon even if a client query failed."""
    try:
        _drain_clients(environment)
    except (subprocess.SubprocessError, OSError) as error:
        get_logger().warning(
            f"MPS client drain failed ({error}), attempting daemon quit"
        )
    try:
        mps_control(environment, "quit")
    except (subprocess.SubprocessError, OSError) as error:
        get_logger().warning(
            f"MPS daemon shutdown failed ({error}), continuing cleanup"
        )


@contextmanager
def mps_daemon(
    log_dir: Path | None, devices: dict[str, str]
) -> Iterator[dict[str, str]]:
    """Own a private daemon for the lifetime of the calling context."""
    with tempfile.TemporaryDirectory(
        prefix="rlinf-mps-", dir=_short_temp_dir(24)
    ) as root:
        pipes = Path(root) / "pipes"
        pipes.mkdir()
        log_dir = log_dir or Path(root) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        environment = disabled_mps_environment(log_dir)
        environment.update(
            CUDA_VISIBLE_DEVICES=",".join(devices.values()),
            CUDA_MPS_PIPE_DIRECTORY=str(pipes),
            CUDA_MPS_LOG_DIRECTORY=str(log_dir),
            CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="100",
        )
        try:
            subprocess.run(
                ["nvidia-cuda-mps-control", "-d"],
                env=environment,
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            mps_control(environment, f"start_server -uid {os.getuid()}")
            yield environment
        finally:
            _stop_daemon_process(environment)
