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

"""Connect RLinf workers to MPS or manage a private NVIDIA MPS service."""

import argparse
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

_MPS_CLIENT_POLL_INTERVAL_S = 0.1
_SERVICE_BASE = Path("/tmp")
_GPU_FILE = ".rlinf-gpus"


def gpu_inventory() -> dict[int, tuple[str, str, str]]:
    """Return physical GPU indices mapped to UUID, compute capability and current MIG mode."""
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,compute_cap,mig.mode.current",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    available: dict[int, tuple[str, str, str]] = {}
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        index, uuid, capability, mig_mode = (field.strip() for field in line.split(","))
        available[int(index)] = (uuid, capability, mig_mode)
    return available


@dataclass(frozen=True)
class MPSConfig:
    """Per-client thread limits for a node-local MPS pipe."""

    pipe_directory: str
    worker_groups: dict[str, int]

    @classmethod
    def parse(cls, raw: object) -> "MPSConfig | None":
        """Normalize public cluster.mps options without starting a daemon."""
        from omegaconf import ListConfig

        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise ValueError("cluster.mps must be a mapping")
        unknown = raw.keys() - {"enabled", "worker_groups", "pipe_directory"}
        if unknown:
            raise ValueError(f"Unknown cluster.mps keys: {sorted(unknown)}")
        enabled = raw.get("enabled", True)
        if not raw or enabled is False:
            return None
        if enabled is not True:
            raise ValueError("cluster.mps.enabled must be a boolean")

        groups = raw.get("worker_groups")
        if isinstance(groups, (list, tuple, ListConfig)):
            items = ((name, None) for name in groups)
        elif isinstance(groups, Mapping):
            items = groups.items()
        else:
            raise ValueError("cluster.mps.worker_groups must be a mapping or list")
        quotas = {}
        for name, cap in items:
            if not isinstance(name, str) or not name.strip() or "${" in name:
                raise ValueError(
                    f"Expected a literal MPS worker group name, got {name!r}"
                )
            name = name.strip()
            if name in quotas:
                raise ValueError(f"Duplicate MPS worker group {name!r}")
            if cap is None:
                cap = 100
            if type(cap) is not int or not 1 <= cap <= 100:
                raise ValueError(
                    f"cluster.mps.worker_groups[{name!r}] must be an int in [1, 100] or null"
                )
            quotas[name] = cap
        if not quotas:
            raise ValueError("cluster.mps.worker_groups must be non-empty")

        pipe = raw.get("pipe_directory")
        if not isinstance(pipe, str) or not Path(pipe).is_absolute():
            raise ValueError(
                "cluster.mps.pipe_directory must be an absolute path to an existing MPS service"
            )
        return cls(pipe, quotas)

    @cached_property
    def _device_uuids(self) -> dict[int, str]:
        """Check the service and query physical device IDs once on first use."""
        pipe = Path(self.pipe_directory)
        try:
            mps_control(_pipe_env(pipe), "get_server_list")
        except (subprocess.SubprocessError, OSError) as error:
            raise RuntimeError(f"Cannot reach NVIDIA MPS at {pipe}: {error}") from error
        uuids = {index: uuid for index, (uuid, _, _) in gpu_inventory().items()}
        # External daemons need no RLinf metadata.
        if (pipe / _GPU_FILE).is_file():
            allowed = set(_read_devices(pipe).values())
            uuids = {i: uuid for i, uuid in uuids.items() if uuid in allowed}
        return uuids

    def worker_env(self, env_vars: Mapping[str, str]) -> dict[str, str]:
        """Connect selected workers before CUDA starts, preserving physical placement."""
        from .accelerator import AcceleratorType

        group = env_vars["GROUP_NAME"]
        if group not in self.worker_groups:
            return {}
        devices = env_vars.get("VISIBLE_DEVICES")
        if env_vars["ACCELERATOR_TYPE"] != AcceleratorType.NV_GPU or not devices:
            raise ValueError(
                f"MPS worker group {group!r} requires NVIDIA GPU placement"
            )
        # The daemon can renumber a subset of GPUs. UUIDs keep the placement stable.
        uuids = self._device_uuids
        indices = [int(i) for i in devices.split(",")]
        if set(indices).difference(uuids):
            raise ValueError(
                f"MPS worker group {group!r} needs GPUs {indices}, "
                f"but {self.pipe_directory} covers {sorted(uuids)}"
            )
        return {
            "CUDA_MPS_PIPE_DIRECTORY": self.pipe_directory,
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": str(self.worker_groups[group]),
            "CUDA_VISIBLE_DEVICES": ",".join(uuids[i] for i in indices),
        }


def _pipe_env(pipe: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("CUDA_MPS_")}
    env["CUDA_MPS_PIPE_DIRECTORY"] = str(pipe)
    return env


def mps_control(environment: dict[str, str], command: str) -> str:
    """Send one command to the control daemon at the specified pipe."""
    result = subprocess.run(
        ["nvidia-cuda-mps-control"],
        input=command + "\n",
        text=True,
        capture_output=True,
        env=environment,
        timeout=60 if command == "quit" else 30,
    )
    result.check_returncode()
    return result.stdout.strip()


def _parse_mps_pids(output: str) -> set[int]:
    """Parse integer PIDs returned by an MPS control query."""
    # Unexpected replies must not be mistaken for an idle service.
    return {int(line) for line in output.splitlines() if line.strip()}


def wait_for_mps_clients(
    environment: dict[str, str], expected: set[int], timeout_s: float = 30
) -> None:
    """Wait until all expected client PIDs appear on the private MPS server."""
    deadline = time.monotonic() + timeout_s
    missing = expected.copy()
    while missing:
        missing -= attached_client_pids(environment)
        if not missing:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"CUDA clients {sorted(missing)} did not attach to MPS")
        time.sleep(min(_MPS_CLIENT_POLL_INTERVAL_S, remaining))


def attached_client_pids(environment: dict[str, str]) -> set[int]:
    """Return CUDA client PIDs currently attached to this private MPS server."""
    servers = _parse_mps_pids(mps_control(environment, "get_server_list"))
    attached: set[int] = set()
    for server in servers:
        attached |= _parse_mps_pids(
            mps_control(environment, f"get_client_list {server}")
        )
    return {pid for pid in attached if pid > 1 and pid not in servers}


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
        uuid, capability, mig_mode = available[idx]
        # A physical GPU retains its GPU- UUID even when MIG is enabled.
        if mig_mode.lower() == "enabled" or uuid.startswith("MIG-"):
            raise ValueError(f"Managed MPS does not support MIG on GPU {idx}")
        if float(capability) < 7:
            raise ValueError("Managed MPS requires Volta or newer NVIDIA GPUs")
        devices[str(idx)] = uuid
    # RLinf places workers by physical index independently of the shell's mask.
    if "MIG-" in os.environ.get("CUDA_VISIBLE_DEVICES", ""):
        raise ValueError("Managed MPS does not support MIG devices")
    return devices


def check_mps_prerequisites(gpu_indices: Sequence[int] | None = None) -> dict[str, str]:
    """Verify the current host supports NVIDIA MPS before starting a daemon."""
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


def disabled_mps_environment() -> dict[str, str]:
    """Point native trials at a short, unused pipe instead of an inherited daemon."""
    return _pipe_env(_SERVICE_BASE / f"rlinf-mps-disabled-{os.urandom(12).hex()}")


def _read_devices(pipe: Path) -> dict[str, str]:
    return dict(line.split() for line in (pipe / _GPU_FILE).read_text().splitlines())


def _server_status(env: dict[str, str]) -> str:
    servers = _parse_mps_pids(mps_control(env, "get_server_list"))
    if not servers:
        return "NO SERVER"
    if len(servers) != 1:
        raise RuntimeError(f"Expected a single private MPS server, found {servers}")
    return mps_control(env, f"get_server_status {servers.pop()}")


def start_mps(pipe: Path, devices: dict[str, str], log_dir: Path) -> dict[str, str]:
    """Start a daemon in a fresh private directory and wait for its server."""
    log_dir.mkdir(parents=True, exist_ok=True)
    env = _pipe_env(pipe)
    env.update(
        CUDA_VISIBLE_DEVICES=",".join(devices.values()),
        CUDA_MPS_LOG_DIRECTORY=str(log_dir),
    )
    subprocess.run(
        ["nvidia-cuda-mps-control", "-d"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    try:
        mps_control(env, f"start_server -uid {os.getuid()}")
        deadline = time.monotonic() + 30
        while True:
            status = _server_status(env)
            if status == "ACTIVE":
                return env
            if time.monotonic() >= deadline or status not in (
                "INITIALIZING",
                "NO SERVER",
            ):
                raise RuntimeError(
                    f"MPS server status: {status}. See {log_dir}/server.log"
                )
            time.sleep(_MPS_CLIENT_POLL_INTERVAL_S)
    except BaseException:
        try:
            mps_control(env, "quit")
        except (subprocess.SubprocessError, OSError) as error:
            logging.getLogger(__name__).warning("MPS startup cleanup failed: %s", error)
        raise


def _managed_status(pipe: Path, env: dict[str, str]) -> str | None:
    if not pipe.exists():
        return None
    if pipe.is_symlink() or not (pipe / _GPU_FILE).is_file():
        raise RuntimeError(f"Refusing to manage an unknown directory: {pipe}")
    try:
        return _server_status(env)
    except subprocess.CalledProcessError:
        # Control sockets can survive a clean shutdown or a crashed daemon.
        pid_file = pipe / "nvidia-cuda-mps-control.pid"
        if pid_file.is_file() and Path(f"/proc/{int(pid_file.read_text())}").exists():
            raise
        return None


def _manage_service(pipe: Path, action: str, gpus: str | None) -> str:
    env = _pipe_env(pipe)
    status = _managed_status(pipe, env)
    if action == "stop":
        if status is not None:
            clients = attached_client_pids(env)
            if clients:
                raise RuntimeError(
                    f"MPS clients still connected: {sorted(clients)}. Stop their jobs first."
                )
            mps_control(env, "quit")
        if pipe.exists():
            shutil.rmtree(pipe)
        return "STOPPED"

    if action == "status":
        if status is None:
            return "STOPPED"
        clients = sorted(attached_client_pids(env))
        return (
            f"Status: {status}\nGPUs: {','.join(_read_devices(pipe))}\n"
            f"Pipe: {pipe}\nClient PIDs: {clients}"
        )

    indices = None if gpus is None else [int(s) for s in gpus.split(",")]
    devices = check_mps_prerequisites(indices)
    if status is None:
        if pipe.exists():
            shutil.rmtree(pipe)
        pipe.mkdir(mode=0o700)
        (pipe / _GPU_FILE).write_text("".join(f"{k} {v}\n" for k, v in devices.items()))
        start_mps(pipe, devices, pipe)
    else:
        existing = _read_devices(pipe)
        if existing != devices or status != "ACTIVE":
            raise RuntimeError(
                f"MPS at {pipe} is {status} on GPUs {','.join(existing)}. "
                "Stop it before changing GPUs or use a different --name."
            )
    return (
        "Add the following settings to your training YAML:\n"
        f"cluster:\n  mps:\n    pipe_directory: {pipe}"
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Manage the current user's node-local MPS service."""
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("start", "status", "stop"):
        command = commands.add_parser(action)
        command.add_argument("--name", default="default", help="Private service name")
        if action == "start":
            command.add_argument(
                "--gpus", help="Physical GPU indices, e.g. 0,2 (default: all)"
            )
    parser.set_defaults(gpus=None)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", args.name):
        parser.error("--name requires 1-48 letters, digits, underscores or hyphens")
    root = _SERVICE_BASE / f"rlinf-mps-{os.getuid()}"
    try:
        root.mkdir(mode=0o700, exist_ok=True)
        info = root.lstat()
        if root.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise RuntimeError(
                f"Expected {root} to be a private directory owned by this user"
            )
        with (root / f".{args.name}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            output = _manage_service(root / args.name, args.action, args.gpus)
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"{error}: {(error.stderr or error.stdout or '').strip()}\n")
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"{error}\n")
    sys.stdout.write(output + "\n")


if __name__ == "__main__":
    main()
