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

"""Run-local NVIDIA MPS daemon lifecycle, prerequisite checks, and runtime."""

import atexit
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from omegaconf import ListConfig

from rlinf.utils.logging import get_logger

from ...cluster.utils import parse_rank_config

MPS_SESSION_ENV = "RLINF_MPS_SESSION"

# Linux sockaddr_un.sun_path is 108 bytes including NUL; keep CUDA_MPS_PIPE_DIRECTORY
# at or below 90 bytes so libcuda/MPS control socket suffixes always fit.
_MAX_MPS_PIPE_DIR_BYTES = 90
_MPS_CLIENT_POLL_INTERVAL_S = 0.1
_CLIENT_SHUTDOWN_GRACE_S = 2.0
_CLIENT_SHUTDOWN_TERM_S = 5.0
_CLIENT_SHUTDOWN_KILL_S = 2.0


def parse_placement_gpus(spec: object) -> tuple[int, ...] | None:
    """Read GPU ranks before worker placement, with None for all and () for CPU."""
    if isinstance(spec, Mapping):
        if spec.get("node_group") == "node":
            return ()
        spec = spec.get("placement")
    resources = []
    for part in str(spec).split(","):
        if not part.strip():
            continue
        rank, _, workers = part.partition(":")
        if not rank.strip() or ":" in workers:
            raise ValueError(f"Invalid component placement: {spec!r}")
        resources.append(rank.strip().lower())
    if not resources:
        raise ValueError(f"Invalid component placement: {spec!r}")
    try:
        ranks = parse_rank_config(",".join(r for r in resources if r != "all"))
    except (AssertionError, ValueError) as error:
        raise ValueError(f"Invalid component placement {spec!r}: {error}") from error
    return None if "all" in resources else tuple(ranks)


def component_placement_gpus(
    placements: Mapping[str, Any],
) -> dict[str, tuple[int, ...] | None]:
    """Expand combined component keys, parsing each shared placement once."""
    result = {}
    for names, spec in placements.items():
        gpus = parse_placement_gpus(spec)
        for name in names.split(","):
            result[name.strip()] = gpus
    return result


@dataclass(frozen=True)
class MPSConfig:
    """Single-node MPS settings. Only quotas and GPU scope define compatibility."""

    worker_groups: dict[str, int]
    gpu_indices: tuple[int, ...] | None = None
    log_dir: Path | None = field(default=None, compare=False)
    components: dict[str, str] = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def parse(cls, raw: object) -> "MPSConfig | None":
        """Normalize public cluster.mps options without starting a daemon."""
        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise ValueError("cluster.mps must be a mapping")
        unknown = raw.keys() - {"enabled", "worker_groups", "log_dir"}
        if unknown:
            raise ValueError(f"Unknown cluster.mps keys: {sorted(unknown)}")
        enabled = raw.get("enabled")
        if enabled is None or enabled is False:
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

        log_dir = raw.get("log_dir")
        if log_dir is not None and (
            not isinstance(log_dir, str) or not log_dir.strip()
        ):
            raise ValueError("cluster.mps.log_dir must be a non-empty string or null")
        return cls(quotas, log_dir=Path(log_dir).resolve() if log_dir else None)

    @classmethod
    def for_cluster(
        cls,
        raw: object,
        num_nodes: int,
        placements: Mapping[str, Any],
        components: dict[str, str] | None = None,
    ) -> "MPSConfig | None":
        """Accept resolved settings or parse a direct Cluster request."""
        if isinstance(raw, cls):
            cls._check_node_count(num_nodes)
            return raw
        mps = cls.parse(raw)
        return mps.resolve(num_nodes, placements, components) if mps else None

    @staticmethod
    def _check_node_count(num_nodes: int) -> None:
        if num_nodes != 1:
            raise ValueError(
                "Managed MPS requires a single node (cluster.num_nodes == 1)"
            )

    @classmethod
    def check_compatible(
        cls, active: "MPSConfig | None", cluster: Mapping[str, Any]
    ) -> None:
        """Reject changes in quotas or placed GPUs before starting more workers."""
        requested = cls.for_cluster(
            cluster.get("mps"),
            cluster.get("num_nodes"),
            cluster.get("component_placement"),
            active.components if active else None,
        )
        if requested != active:
            raise ValueError(
                f"Requested MPS config {requested!r} conflicts with active config {active!r}"
            )

    def resolve(
        self,
        num_nodes: int,
        placements: Mapping[str, Any] | None,
        components: dict[str, str] | None = None,
        log_path: str | None = None,
    ) -> "MPSConfig":
        """Scope the daemon to physical GPUs used by selected worker groups."""
        from .accelerator import AcceleratorType, AcceleratorUtil

        self._check_node_count(num_nodes)
        if AcceleratorUtil.get_accelerator_type() != AcceleratorType.NV_GPU:
            raise RuntimeError("cluster.mps.enabled=True requires NVIDIA GPUs")
        components = components or {}
        placement = component_placement_gpus(placements or {})
        gpus = set()
        use_all = not placement
        for group in self.worker_groups:
            component = components.get(group, group)
            if placement and component not in placement:
                raise ValueError(
                    f"MPS worker group {group!r} is missing from cluster.component_placement. "
                    "Use validate_cfg(cfg) to resolve group names."
                )
            indices = placement.get(component)
            if indices is None:
                use_all = True
            elif not indices:
                raise ValueError(f"MPS worker group {group!r} has no GPU placement")
            else:
                gpus.update(indices)
        log_dir = self.log_dir
        if log_dir is None and log_path:
            log_dir = (Path(log_path) / "mps").resolve()
        return replace(
            self,
            gpu_indices=None if use_all else tuple(sorted(gpus)),
            log_dir=log_dir,
            components=components,
        )


def mps_control(environment: dict[str, str], command: str) -> str:
    """Serialize nvidia-cuda-mps-control commands against a private pipe directory."""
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
        missing -= _attached_client_pids(environment, exclude=set())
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


def _attached_client_pids(
    environment: dict[str, str], *, exclude: set[int]
) -> set[int]:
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
        remaining = _attached_client_pids(environment, exclude=exclude)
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


def check_mps_prerequisites(gpu_indices: Sequence[int] | None = None) -> dict[str, str]:
    """Verify the current host supports NVIDIA MPS before starting a daemon."""
    from .accelerator import AcceleratorType, AcceleratorUtil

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
    return gpu_inventory(gpu_indices)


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
    """Own a private daemon for a resource probe or a training run."""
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


@contextmanager
def _isolate_driver(log_dir: Path) -> Iterator[None]:
    """Keep Ray and unselected workers off both inherited and private MPS servers."""
    keys = {key for key in os.environ if key.startswith("CUDA_MPS_")}
    keys.update(("CUDA_MPS_PIPE_DIRECTORY", MPS_SESSION_ENV, "RAY_ADDRESS"))
    saved = {key: os.environ.get(key) for key in keys}
    disabled = disabled_mps_environment(log_dir)
    try:
        for key in keys:
            os.environ.pop(key, None)
        os.environ["CUDA_MPS_PIPE_DIRECTORY"] = disabled["CUDA_MPS_PIPE_DIRECTORY"]
        os.environ["RAY_ADDRESS"] = "local"
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class NvidiaMPSRuntime:
    """Driver-owned private NVIDIA MPS runtime implementing ClusterRuntime."""

    def __init__(self, cfg: MPSConfig) -> None:
        """Keep ownership, signal handlers and private pipes local to the driver."""
        self._cfg = cfg
        self._owner_pid = os.getpid()
        self._resources = ExitStack()
        self._signals: dict[int, Any] = {}
        self._devices: dict[str, str] = {}
        self._daemon_env: dict[str, str] = {}

    @property
    def is_owner(self) -> bool:
        """Return True only in the driver process that created this runtime."""
        return os.getpid() == self._owner_pid

    def start(self, shutdown_workers: Callable[[], None]) -> None:
        """Start the private daemon and isolate the driver before Ray initializes."""
        if threading.current_thread() is threading.main_thread():
            self._signals = {
                sig: signal.getsignal(sig)
                for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1)
            }
            for sig, handler in self._signals.items():
                self._resources.callback(signal.signal, sig, handler)
            signal.signal(signal.SIGTERM, self._on_signal)
            if callable(self._signals[signal.SIGINT]):
                signal.signal(signal.SIGINT, self._on_signal)
        atexit.register(self.close)
        self._resources.callback(atexit.unregister, self.close)
        self._devices = check_mps_prerequisites(self._cfg.gpu_indices)
        self._daemon_env = self._resources.enter_context(
            mps_daemon(self._cfg.log_dir, self._devices)
        )
        self._resources.enter_context(
            _isolate_driver(Path(self._daemon_env["CUDA_MPS_LOG_DIRECTORY"]))
        )
        # Ray may reset SIGTERM during shutdown. Shield the daemon until it quits.
        self._resources.callback(self._ignore_signals)
        self._resources.callback(shutdown_workers)
        get_logger().info(
            f"Starting managed NVIDIA MPS for worker_groups={self._cfg.worker_groups}"
        )

    def worker_env(self, env_vars: dict[str, str]) -> dict[str, str]:
        """Return pre-CUDA MPS overrides for an opted-in worker group."""
        group_name = env_vars["GROUP_NAME"]
        if group_name not in self._cfg.worker_groups:
            return {}
        devices = env_vars.get("VISIBLE_DEVICES", "")
        if not devices:
            raise ValueError(
                f"MPS-enabled worker group {group_name!r} requires GPU placement "
                "(CUDA_VISIBLE_DEVICES is empty)"
            )
        visible_devices = devices.split(",")
        missing = set(visible_devices) - self._devices.keys()
        if missing:
            raise ValueError(
                f"MPS worker group {group_name!r} requested GPUs {sorted(missing)} outside the active session"
            )
        pipe_dir = self._daemon_env["CUDA_MPS_PIPE_DIRECTORY"]
        session = json.dumps({"devices": self._devices, "pipe_directory": pipe_dir})
        return {
            "CUDA_MPS_PIPE_DIRECTORY": pipe_dir,
            "CUDA_MPS_LOG_DIRECTORY": self._daemon_env["CUDA_MPS_LOG_DIRECTORY"],
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": str(
                self._cfg.worker_groups[group_name]
            ),
            "CUDA_VISIBLE_DEVICES": ",".join(
                self._devices[index] for index in visible_devices
            ),
            MPS_SESSION_ENV: session,
        }

    def _ignore_signals(self) -> None:
        for sig in self._signals:
            signal.signal(sig, signal.SIG_IGN)

    def _on_signal(self, signum, frame) -> None:
        self._ignore_signals()
        if signum == signal.SIGTERM:
            raise SystemExit(128 + signum)
        self._signals[signum](signum, frame)

    def on_ray_initialized(self, stop_logs: Callable[[], None] | None) -> None:
        """Restore the signal handler Ray replaces and drain logs before workers."""
        if self._signals:
            signal.signal(signal.SIGTERM, self._on_signal)
        if stop_logs is not None:
            self._resources.callback(stop_logs)

    def close(self) -> None:
        """Shield worker teardown and daemon cleanup from repeated signals."""
        if self.is_owner:
            self._ignore_signals()
            try:
                self._resources.close()
            finally:
                self._signals.clear()


def mps_visible_device_indices(visible: str) -> list[int]:
    """Resolve worker GPU UUIDs or physical indices using the managed MPS session."""
    devices = json.loads(os.environ[MPS_SESSION_ENV])["devices"]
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


def verify_mps_process(
    environment: dict[str, str] | None = None,
    *,
    pid: int | None = None,
    timeout_s: float = 30,
) -> None:
    """Verify this worker attached to an active private MPS daemon."""
    env = os.environ if environment is None else environment
    if not env.get(MPS_SESSION_ENV):
        return
    pipe_dir = env.get("CUDA_MPS_PIPE_DIRECTORY")
    if not pipe_dir or not Path(pipe_dir).is_dir():
        raise RuntimeError(
            f"MPS worker is missing an active CUDA_MPS_PIPE_DIRECTORY ({pipe_dir!r})"
        )
    wait_for_mps_clients(
        dict(env),
        {os.getpid() if pid is None else pid},
        timeout_s=timeout_s,
    )
