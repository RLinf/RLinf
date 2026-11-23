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

"""Run-local NVIDIA MPS lifecycle and pre-CUDA worker selection."""

import fcntl
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from rlinf.utils.logging import get_logger

SESSION_ENV = "RLINF_MPS_SESSION"


def _control(environment: dict[str, str], command: str) -> str:
    """Serialize daemon commands, with a timeout for each control subprocess."""
    pipes = Path(environment["CUDA_MPS_PIPE_DIRECTORY"])
    with (pipes / "control.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return subprocess.run(
            ["nvidia-cuda-mps-control"],
            input=command + "\n",
            text=True,
            capture_output=True,
            env=environment,
            check=True,
            timeout=60 if command == "quit" else 30,
        ).stdout.strip()


def _pids(output: str) -> set[int]:
    """Parse the PID list returned by an MPS control command."""
    return {int(line) for line in output.splitlines() if line.strip().isdigit()}


def wait_for_clients(
    environment: dict[str, str], expected: set[int], timeout_s: float = 30
) -> None:
    """Wait for existing CUDA contexts to attach until all expected clients appear."""
    deadline = time.monotonic() + timeout_s
    missing = expected.copy()
    while missing:
        servers = _pids(_control(environment, "get_server_list"))
        for server in servers:
            missing -= _pids(_control(environment, f"get_client_list {server}"))
        if not missing:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"CUDA clients {sorted(missing)} did not attach to MPS")
        time.sleep(min(0.1, remaining))


def verify_current_process(
    environment: dict[str, str] | None = None,
    *,
    pid: int | None = None,
    timeout_s: float = 30,
) -> None:
    """Verify this process attached to an active MPS session when its group is selected."""
    env = os.environ if environment is None else environment
    raw_session = env.get(SESSION_ENV)
    if not raw_session:
        return
    session = json.loads(raw_session)
    group = env.get("GROUP_NAME")
    if group not in session.get("groups", {}):
        return
    pipe_dir = env.get("CUDA_MPS_PIPE_DIRECTORY")
    if not pipe_dir or not Path(pipe_dir).is_dir():
        raise RuntimeError(
            f"MPS worker group {group!r} is missing an active "
            f"CUDA_MPS_PIPE_DIRECTORY ({pipe_dir!r})"
        )
    wait_for_clients(
        dict(env),
        {os.getpid() if pid is None else pid},
        timeout_s=timeout_s,
    )


def _inventory() -> dict[str, str]:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,compute_cap", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    devices = {}
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        index, uuid, capability = (field.strip() for field in line.split(","))
        if float(capability) < 7:
            raise ValueError("Managed MPS requires Volta or newer NVIDIA GPUs")
        devices[index] = uuid
    if not devices:
        raise RuntimeError("No NVIDIA GPUs available for MPS")
    # RLinf places workers by physical index independently of the shell's mask.
    if "MIG-" in os.environ.get("CUDA_VISIBLE_DEVICES", ""):
        raise ValueError("Managed MPS does not support MIG devices")
    return devices


@contextmanager
def mps_daemon(log_dir: Path) -> Iterator[tuple[dict[str, str], dict[str, str]]]:
    """Own a private daemon without changing os.environ.

    Args:
        log_dir: Directory for daemon logs.

    Yields:
        Client environment and the physical-index to GPU UUID mapping.
    """
    devices = _inventory()
    directory = Path(log_dir).resolve() / "mps"
    directory.mkdir(parents=True, exist_ok=True)
    pipe_root = Path(tempfile.mkdtemp(prefix="rlinf-mps-"))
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
        _control(environment, f"start_server -uid {os.getuid()}")
        yield environment, devices
    finally:
        try:
            if started:
                try:
                    _control(environment, "quit")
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
    log_dir: Path, *, group_caps: dict[str, int] | None = None
) -> Iterator[dict[str, str]]:
    """Yield a child environment with worker quotas; absent caps disable MPS.

    The driver and unselected groups inherit a nonexistent pipe directory.
    Selected workers connect to the owned daemon before CUDA initializes.
    """
    if not group_caps:
        yield disabled_mps_environment(log_dir)
        return
    with mps_daemon(log_dir) as (environment, devices):
        session = {
            "groups": dict(group_caps),
            "devices": devices,
            "pipe_directory": environment["CUDA_MPS_PIPE_DIRECTORY"],
            "log_directory": environment["CUDA_MPS_LOG_DIRECTORY"],
        }
        child_environment = disabled_mps_environment(log_dir)
        child_environment[SESSION_ENV] = json.dumps(session)
        yield child_environment


def disabled_mps_environment(log_dir: Path) -> dict[str, str]:
    """Isolate native trials and fallback training from inherited MPS daemons."""
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("CUDA_MPS_") and key != SESSION_ENV
    }
    environment["CUDA_MPS_PIPE_DIRECTORY"] = str(
        Path(log_dir).resolve() / "mps-disabled"
    )
    return environment


def worker_environment(environment: dict[str, str]) -> dict[str, str]:
    """Return overrides applied by Cluster.allocate before the worker imports CUDA."""
    raw_session = environment.get(SESSION_ENV)
    if not raw_session:
        return {}
    session = json.loads(raw_session)
    group = environment.get("GROUP_NAME")
    if group not in session["groups"]:
        return {}
    raw_visible = environment.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not raw_visible:
        return {}
    visible = [item.strip() for item in raw_visible.split(",") if item.strip()]
    return {
        "CUDA_MPS_PIPE_DIRECTORY": session["pipe_directory"],
        "CUDA_VISIBLE_DEVICES": ",".join(
            session["devices"][index] for index in visible
        ),
        "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": str(session["groups"][group]),
        "CUDA_MPS_LOG_DIRECTORY": session["log_directory"],
    }


def visible_device_indices(visible: str) -> list[int]:
    """Resolve worker visibility using the managed session's physical GPU IDs.

    Args:
        visible: Comma-separated GPU UUIDs or physical indices, in CUDA order.

    Returns:
        Physical indices in the same order, without querying the driver.
    """
    devices = json.loads(os.environ[SESSION_ENV])["devices"]
    indices = {uuid: index for index, uuid in devices.items()}
    try:
        return [
            int(indices.get(item.strip(), item.strip())) for item in visible.split(",")
        ]
    except ValueError as error:
        raise ValueError(
            f"Invalid MPS visible devices: {visible}; expected physical indices "
            "or GPU UUIDs from the managed session"
        ) from error
