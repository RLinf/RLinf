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

"""Standalone NVIDIA MPS quota auto-tuner for colocated env/rollout rollouts."""

import argparse
import json
import math
import os
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import hydra
import yaml
from omegaconf import DictConfig, OmegaConf, open_dict

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
os.environ.setdefault("REPO_PATH", str(_REPO_ROOT))
os.environ.setdefault("EMBODIED_PATH", str(_REPO_ROOT / "examples" / "embodiment"))

from rlinf.scheduler.cluster.utils import parse_rank_config  # noqa: E402
from rlinf.scheduler.hardware.accelerators.nvidia_mps import (  # noqa: E402
    attached_client_pids,
    check_mps_prerequisites,
    disabled_mps_environment,
    mps_control,
    start_mps,
    wait_for_mps_clients,
)
from rlinf.utils.logging import get_logger  # noqa: E402
from toolkits.auto_mps_tuning.run_trial import (  # noqa: E402
    MEASURE_WINDOWS_ENV,
    WARMUP_WINDOWS_ENV,
)

FULL_CAPS = {"env": 100, "rollout": 100}

_OOM_MARKERS = (
    "out of memory",
    "outofmemoryerror",
    "cudaerrormemoryallocation",
    "cublas_status_alloc_failed",
)

_UNSUPPORTED_AUTO_TUNING_LOSS_TYPES = frozenset(
    {
        "embodied_art",
        "embodied_refl",
        "supermimic",
        "prefix_off_policy",
        "rlt_ac",
        "rlt_td3",
    }
)

_CLI_TUNING_OVERRIDES: dict[str, Any] = {}


_MPS_CLIENT_POLL_INTERVAL_S = 0.1
_CLIENT_SHUTDOWN_GRACE_S = 2.0
_CLIENT_SHUTDOWN_TERM_S = 5.0
_CLIENT_SHUTDOWN_KILL_S = 2.0


@contextmanager
def _handle_signals() -> Iterator[None]:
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


def _run_child(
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


def _wait_clients_empty(
    environment: dict[str, str], timeout_s: float, *, exclude: set[int]
) -> set[int]:
    """Poll until no attached CUDA clients remain, returning any lingering PIDs."""
    deadline = time.monotonic() + timeout_s
    while True:
        remaining = attached_client_pids(environment) - exclude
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


@contextmanager
def _trial_service(log_dir: Path, devices: dict[str, str]) -> Iterator[dict[str, str]]:
    """Own a short-lived service exclusively for a probe or calibration trial."""
    with tempfile.TemporaryDirectory(prefix="rlinf-mps-trial-", dir="/tmp") as root:
        env = start_mps(Path(root), devices, log_dir)
        try:
            yield env
        finally:
            try:
                _drain_clients(env)
            finally:
                # This temporary pipe belongs exclusively to this trial.
                mps_control(env, "quit")


class _TrialOOMError(RuntimeError):
    """Raised when an optional pipeline=1 validation trial fails due to OOM."""


def _validate_int(
    name: str, value: Any, *, minimum: int, maximum: int | None = None
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
        or (maximum is not None and value > maximum)
    ):
        bound = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise ValueError(f"{name} must be an integer {bound}, got {value!r}")
    return value


def _parse_optional_window_chunks(raw: str) -> int | None:
    if raw.strip().lower() in ("none", "null"):
        return None
    try:
        return int(raw)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"--window-chunks must be an integer >= 1 or 'none', got {raw!r}"
        ) from error


def _build_tuning_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--warmup-windows", type=int, default=None)
    parser.add_argument("--measure-windows", type=int, default=None)
    parser.add_argument(
        "--window-chunks", type=_parse_optional_window_chunks, default=argparse.SUPPRESS
    )
    parser.add_argument("--validation-warmup-windows", type=int, default=None)
    parser.add_argument("--validation-windows", type=int, default=None)
    parser.add_argument("--min-percentage", type=int, default=None)
    parser.add_argument("--max-trials", type=int, default=None)
    parser.add_argument("--trial-timeout-s", type=float, default=None)
    return parser


def parse_tuning_cli_args(argv: Sequence[str]) -> tuple[dict[str, Any], list[str]]:
    """Strip tuning budget CLI flags before forwarding remaining args to Hydra."""
    parser = _build_tuning_arg_parser()
    parsed, remaining = parser.parse_known_args(list(argv))
    overrides: dict[str, Any] = {}
    for key, value in vars(parsed).items():
        if key == "window_chunks" or value is not None:
            overrides[key] = value
    return overrides, remaining


def _validate_tuning_settings(
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    defaults = OmegaConf.to_container(
        OmegaConf.load(Path(__file__).with_name("defaults.yaml")), resolve=True
    )
    assert isinstance(defaults, dict)
    settings = {**defaults, **dict(overrides or {})}
    _validate_int("--warmup-windows", settings["warmup_windows"], minimum=0)
    _validate_int("--measure-windows", settings["measure_windows"], minimum=1)
    if settings.get("window_chunks") is not None:
        _validate_int("--window-chunks", settings["window_chunks"], minimum=1)
    _validate_int(
        "--validation-warmup-windows", settings["validation_warmup_windows"], minimum=0
    )
    _validate_int("--validation-windows", settings["validation_windows"], minimum=1)
    _validate_int("--min-percentage", settings["min_percentage"], minimum=1, maximum=99)
    _validate_int("--max-trials", settings["max_trials"], minimum=1)
    timeout = settings["trial_timeout_s"]
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError(f"--trial-timeout-s must be finite and > 0, got {timeout!r}")
    return settings


def _is_oom_log(log_path: Path) -> bool:
    """Return True when a trial log indicates a CUDA or host OOM failure."""
    try:
        content = log_path.read_text(errors="ignore").lower()
    except OSError:
        return False
    return any(marker in content for marker in _OOM_MARKERS)


def _child_launch_environment(
    environment: Mapping[str, str], trial_settings: Mapping[str, Any]
) -> dict[str, str]:
    """Build trial subprocess environment with local Ray and trial window settings."""
    child_env = dict(environment)
    child_env["RAY_ADDRESS"] = "local"
    child_env.setdefault("REPO_PATH", str(_REPO_ROOT))
    child_env.setdefault("EMBODIED_PATH", str(_REPO_ROOT / "examples" / "embodiment"))
    child_env[WARMUP_WINDOWS_ENV] = str(trial_settings["warmup_windows"])
    child_env[MEASURE_WINDOWS_ENV] = str(trial_settings["measure_windows"])
    repo_root = str(_REPO_ROOT)
    existing = child_env.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p] if existing else []
    if repo_root not in parts:
        child_env["PYTHONPATH"] = os.pathsep.join([repo_root, *parts])
    return child_env


def quota_levels(sm_by_percentage: dict[int, int]) -> list[int]:
    """Return one quota per measured SM count, using 100 for the full-SM limit."""
    levels = []
    previous = None
    for percentage, sms in sorted(sm_by_percentage.items()):
        if sms <= 0 or (previous is not None and sms < previous):
            raise ValueError("MPS SM limits must be positive and nondecreasing")
        if sms != previous:
            levels.append(percentage)
        elif percentage == 100:
            levels[-1] = percentage
        previous = sms
    return levels


def _probe(environment: dict[str, str], *, mps: bool = False) -> dict[str, Any]:
    command = [sys.executable, str(Path(__file__).with_name("probe.py"))]
    with subprocess.Popen(
        command,
        env=environment,
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as process:
        try:
            if not select.select([process.stdout], [], [], 60)[0]:
                raise subprocess.TimeoutExpired(command, 60)
            result = process.stdout.readline()
            if result and mps:
                wait_for_mps_clients(environment, {process.pid})
            _, stderr = process.communicate(timeout=60)
        except BaseException:
            process.kill()
            process.communicate()
            raise
        if process.returncode:
            raise RuntimeError(f"CUDA SM probe failed: {stderr.strip()}")
        return json.loads(result)


def discover_resources(
    directory: Path, min_percentage: int, devices: dict[str, str]
) -> dict[str, Any]:
    """Measure SM limits using fresh CUDA contexts in probe subprocesses."""
    directory.mkdir(parents=True, exist_ok=True)
    probe_env = disabled_mps_environment()
    probe_env["CUDA_VISIBLE_DEVICES"] = ",".join(devices.values())
    inventory = _probe(probe_env)["devices"]
    drivers = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True,
        timeout=10,
    ).splitlines()
    driver = drivers[0].strip()
    signatures = {
        (d["name"], d["sms"], tuple(d["compute_capability"])) for d in inventory
    }
    if len(signatures) != 1:
        raise ValueError("MPS tuning currently requires homogeneous placed GPUs")
    physical_sms = inventory[0]["sms"]
    get_logger().info(
        f"MPS resource probe: {inventory[0]['name']}, "
        f"{physical_sms} SMs/GPU, {len(inventory)} GPUs, driver={driver}",
    )
    mapping: dict[int, int] = {}
    with _trial_service(directory / "mps", devices) as environment:
        for percentage in range(min_percentage, 101):
            environment["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(percentage)
            probe_devices = _probe(environment, mps=True)["devices"]
            limits = {device["sms"] for device in probe_devices}
            if len(limits) != 1:
                raise RuntimeError("MPS probe returned inconsistent GPU limits")
            mapping[percentage] = limits.pop()
    if mapping[100] != physical_sms:
        raise RuntimeError("MPS probe limits disagree with native GPU SM count")
    levels = quota_levels(mapping)
    if len(levels) < 2:
        raise RuntimeError("MPS probe did not observe the requested SM reduction")
    result = {
        "gpu": inventory[0]["name"],
        "devices": inventory,
        "driver": driver,
        "physical_sms": physical_sms,
        "sm_by_percentage": mapping,
        "quota_levels": levels,
    }
    resource_path = directory / "resources.json"
    resource_path.write_text(json.dumps(result, indent=2))
    get_logger().info(
        f"MPS SM mapping: {min_percentage}% -> {mapping[min_percentage]} ... "
        f"100% -> {mapping[100]} SMs; {len(set(mapping.values()))} distinct limits; "
        f"saved to {resource_path}"
    )
    return result


def _check_measurement(measured: dict[str, Any]) -> None:
    values = [measured["window_s"], *measured["service_s"].values()]
    if any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("Calibration requires finite positive window/service times")


def search_pair(
    measure: Callable[[dict[str, int]], dict[str, Any]],
    *,
    mps_baseline: dict[str, Any],
    min_percentage: int,
    max_trials: int,
    levels: list[int],
) -> dict[str, Any]:
    """Search over distinct measured SM levels with coarse 3-level and fine 1-level steps."""
    target = min(("rollout", "env"), key=mps_baseline["service_s"].get)
    baseline = {**mps_baseline, "caps": FULL_CAPS.copy()}
    cache = {100: baseline}
    search_levels = [level for level in levels if min_percentage <= level <= 100]

    def evaluate(position: int) -> dict[str, Any] | None:
        quota = search_levels[position]
        if quota in cache:
            return cache[quota]
        if len(cache) >= max_trials:
            return None
        caps = FULL_CAPS.copy()
        caps[target] = quota
        measured = {**measure(caps.copy()), "caps": caps}
        cache[quota] = measured
        return measured

    best_position = search_levels.index(100)
    best = baseline
    position = best_position
    while position > 0:
        position = max(0, position - 3)
        candidate = evaluate(position)
        if candidate is None or candidate["window_s"] > best["window_s"]:
            break
        if candidate["window_s"] < best["window_s"]:
            best_position, best = position, candidate

    while True:
        neighbors = []
        for position in (best_position - 1, best_position + 1):
            if 0 <= position < len(search_levels):
                candidate = evaluate(position)
                if candidate is not None and candidate["window_s"] < best["window_s"]:
                    neighbors.append((position, candidate))
        if not neighbors:
            break
        best_position, best = min(neighbors, key=lambda pair: pair[1]["window_s"])

    return {
        "target": target,
        "best": best,
        "trials": list(cache.values()),
    }


def validate_pair(
    measure: Callable[[dict[str, int]], dict[str, Any]],
    search: dict[str, Any],
    *,
    levels: list[int],
    reuse_search: bool = False,
) -> dict[str, Any]:
    """Compare the short winner and adjacent measured SM limits against 100/100."""
    target = search["target"]
    anchor = search["best"]["caps"][target]
    position = levels.index(anchor)
    candidates = [anchor] + [
        levels[index]
        for index in (position - 1, position + 1)
        if 0 <= index < len(levels)
    ]
    observations = {trial["caps"][target]: trial for trial in search["trials"]}
    cache = {}

    for quota in dict.fromkeys([*candidates, 100]):
        caps = FULL_CAPS.copy()
        caps[target] = quota
        measured = (
            observations[quota]
            if reuse_search and quota in observations
            else measure(caps.copy())
        )
        cache[quota] = {**measured, "caps": caps}

    best = min((cache[quota] for quota in candidates), key=lambda m: m["window_s"])
    baseline = cache[100]
    selected = best if best["window_s"] < baseline["window_s"] else baseline
    return {
        "relative_window_gain": 1 - selected["window_s"] / baseline["window_s"],
        "selected_caps": selected["caps"],
        "window_s": selected["window_s"],
    }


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


def validate_auto_tuning(
    cfg: DictConfig,
    tuning_overrides: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], tuple[int, ...] | None, str, str]:
    """Validate config for offline MPS auto-tuning.

    Returns ``(settings, gpu_indices, env_group_name, rollout_group_name)``.
    """
    settings = _validate_tuning_settings(tuning_overrides)
    rollout_cfg = cfg.get("rollout") or {}
    rollout_backend = str(rollout_cfg.get("rollout_backend", "huggingface")).lower()
    env_cfg = cfg.get("env") or {}
    env_train = env_cfg.get("train")
    if not isinstance(env_train, Mapping):
        raise ValueError(
            "Automatic MPS tuning requires a non-null env.train config; "
            "configure fixed cluster.mps quotas in your training YAML instead"
        )
    if env_train.get("envs") is not None:
        raise ValueError(
            "Automatic MPS tuning requires a single-env env.train config; "
            "configure fixed cluster.mps quotas in your training YAML instead"
        )
    _validate_int(
        "env.train.max_steps_per_rollout_epoch",
        env_train.get("max_steps_per_rollout_epoch"),
        minimum=1,
    )
    loss_type = (cfg.get("algorithm") or {}).get("loss_type")
    if loss_type in _UNSUPPORTED_AUTO_TUNING_LOSS_TYPES:
        raise ValueError(
            f"Automatic MPS tuning does not support algorithm.loss_type={loss_type!r}; "
            "configure fixed cluster.mps quotas in your training YAML instead"
        )
    if rollout_cfg.get("prefix_feature_model") or rollout_cfg.get("rlt_feature_model"):
        raise ValueError(
            "Automatic MPS tuning does not support rollout.prefix_feature_model "
            "or rollout.rlt_feature_model; configure fixed cluster.mps quotas instead"
        )
    if rollout_backend != "huggingface":
        raise ValueError(
            f"Automatic MPS tuning requires rollout.rollout_backend='huggingface' "
            f"(got {rollout_backend!r}); configure fixed cluster.mps quotas for other "
            "in-process CUDA rollout backends"
        )
    runner_cfg = cfg.get("runner") or {}
    if runner_cfg.get("use_training_pipeline", False):
        raise ValueError(
            "Automatic MPS tuning measures synchronous rollouts; "
            "runner.use_training_pipeline requires fixed cluster.mps quotas"
        )
    if runner_cfg.get("only_eval", False):
        raise ValueError("Automatic MPS tuning is not supported with runner.only_eval")
    if (cfg.get("reward") or {}).get("use_reward_model", False):
        raise ValueError(
            "Automatic MPS tuning does not run compute_rewards; reward workers require "
            "fixed cluster.mps quotas"
        )
    pipeline_stage_num = rollout_cfg.get("pipeline_stage_num", 1)
    if pipeline_stage_num is None:
        pipeline_stage_num = 1
    if (
        isinstance(pipeline_stage_num, bool)
        or not isinstance(pipeline_stage_num, int)
        or pipeline_stage_num < 2
    ):
        raise ValueError(
            "MPS pair tuning requires at least two pipeline stages for overlap"
        )

    env_group = str(env_cfg.get("group_name") or "").strip()
    rollout_group = str(rollout_cfg.get("group_name") or "").strip()
    if not env_group or not rollout_group or env_group == rollout_group:
        raise ValueError(
            "Automatic MPS tuning requires distinct non-empty env.group_name and "
            f"rollout.group_name (got {env_group!r}, {rollout_group!r})"
        )

    if cfg.cluster.num_nodes != 1:
        raise ValueError("Automatic MPS tuning requires a single node")

    placements = component_placement_gpus(cfg.cluster.get("component_placement") or {})
    if "env" not in placements or "rollout" not in placements:
        raise ValueError(
            "MPS tuning requires matching env/rollout placement for colocated pairs"
        )
    env_gpus = placements["env"]
    rollout_gpus = placements["rollout"]
    if env_gpus == () or env_gpus != rollout_gpus:
        raise ValueError(
            "MPS tuning requires matching env/rollout placement for colocated pairs"
        )
    return settings, env_gpus, env_group, rollout_group


def trial_config(
    cfg: DictConfig,
    directory: Path,
    settings: dict[str, Any],
    *,
    worker_groups: Mapping[str, int],
    pipe_directory: str | None,
    pipeline_stage_num: int | None = None,
) -> DictConfig:
    """Create a disposable, resolved calibration config without mutating the input."""
    trial = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    with open_dict(trial):
        if "mps" in trial:
            del trial["mps"]
        if pipe_directory is not None:
            trial.cluster.mps = {
                "enabled": True,
                "worker_groups": dict(worker_groups),
                "pipe_directory": pipe_directory,
            }
        else:
            trial.cluster.mps = {"enabled": False}
        if pipeline_stage_num is not None:
            trial.rollout.pipeline_stage_num = pipeline_stage_num
        trial.cluster.profiling = None
        trial.cluster.tracer = {"enable": False}
        trial.runner.logger.log_path = str(directory)
        trial.runner.logger.logger_backends = []
        trial.runner.per_worker_log = False
        trial.runner.val_check_interval = -1
        trial.runner.save_interval = -1
        trial.runner.max_steps = (
            settings["warmup_windows"] + settings["measure_windows"]
        )
        if settings.get("window_chunks") is not None:
            num_action_chunks = ((trial.get("actor") or {}).get("model") or {}).get(
                "num_action_chunks", 1
            )
            trial.env.train.max_steps_per_rollout_epoch = (
                settings["window_chunks"] * num_action_chunks
            )
        trial.hydra = {
            "run": {"dir": str(directory)},
            "output_subdir": None,
            "job": {"chdir": False},
        }
    OmegaConf.resolve(trial)
    return trial


def _recommended_yaml_dict(recommendation: Mapping[str, Any]) -> dict[str, Any]:
    """Return the settings measured by the tuner, independent of the service path."""
    return {
        "rollout": {
            "pipeline_stage_num": int(recommendation["recommended_pipeline_stage_num"]),
        },
        "cluster": {
            "mps": dict(recommendation["recommended_mps"]),
        },
    }


def _format_recommendation(recommendation: dict[str, Any], path: Path) -> str:
    """Format a copy-pasteable YAML recommendation summary for the user."""
    if recommendation["recommended_mps"]["enabled"]:
        gpus = ",".join(map(str, recommendation["gpu_indices"]))
        heading = (
            f"python rlinf/scheduler/hardware/accelerators/nvidia_mps.py start --gpus {gpus}\n"
            "Combine the reported pipe_directory with these settings in your training YAML:"
        )
    else:
        heading = "Run without MPS. Apply these settings to your training YAML:"
    snippet = yaml.safe_dump(
        _recommended_yaml_dict(recommendation), sort_keys=False
    ).rstrip()
    return f"MPS auto-tuning complete. Summary saved to {path}\n{heading}\n{snippet}"


def _atomic_write_text(path: Path, text: str) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _save_recommendation(
    root: Path, run_dir: Path, recommendation: dict[str, Any]
) -> dict[str, Any]:
    payload = {**recommendation, "run_dir": str(run_dir)}
    encoded = json.dumps(payload, indent=2)
    (run_dir / "recommendation.json").write_text(encoded)
    latest_path = root / "recommendation.json"
    _atomic_write_text(latest_path, encoded)
    get_logger().info(_format_recommendation(payload, latest_path))
    return payload


def tune_config(
    cfg: DictConfig,
    log_dir: Path | None = None,
    trial_script: Path | None = None,
    tuning_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run offline MPS quota calibration and return the recommendation summary."""
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    settings, gpu_indices, env_group, rollout_group = validate_auto_tuning(
        cfg, tuning_overrides=tuning_overrides
    )
    devices = check_mps_prerequisites(gpu_indices)
    num_action_chunks = _validate_int(
        "actor.model.num_action_chunks",
        ((cfg.get("actor") or {}).get("model") or {}).get("num_action_chunks", 1),
        minimum=1,
    )
    full_chunks = cfg.env.train.max_steps_per_rollout_epoch // num_action_chunks
    if full_chunks < 1:
        raise ValueError(
            "Automatic MPS tuning requires env.train.max_steps_per_rollout_epoch >= "
            "actor.model.num_action_chunks"
        )
    if settings["window_chunks"] is not None:
        settings["window_chunks"] = min(settings["window_chunks"], full_chunks)

    resolved_log_dir = Path(
        log_dir if log_dir is not None else cfg.runner.logger.log_path
    ).resolve()
    root = resolved_log_dir / "mps_tuning"
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    run_dir = root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    script = trial_script or Path(__file__).with_name("run_trial.py")
    resources: dict[str, Any] | None = None
    index = 0

    def measure(
        caps: dict[str, int],
        *,
        phase: str = "search",
        trial_settings: dict[str, Any] | None = None,
        use_mps: bool = True,
        pipeline_stage_num: int | None = None,
    ) -> dict[str, Any]:
        nonlocal index
        index += 1
        effective_sms = (
            {side: resources["sm_by_percentage"][cap] for side, cap in caps.items()}
            if resources is not None and use_mps
            else None
        )
        active = trial_settings or settings
        p_tag = f"_p{pipeline_stage_num}" if pipeline_stage_num is not None else ""
        label = (
            f"env{caps['env']}_rollout{caps['rollout']}{p_tag}"
            if use_mps
            else f"native_no_mps{p_tag}"
        )
        trial_dir = run_dir / f"{phase}_{index:02d}_{label}"
        trial_dir.mkdir(parents=True)
        worker_groups = {env_group: caps["env"], rollout_group: caps["rollout"]}
        command = [
            sys.executable,
            str(script),
            "--config-path",
            str(trial_dir),
            "--config-name",
            "input",
        ]
        log_path = trial_dir / "run.log"
        child_env = _child_launch_environment(disabled_mps_environment(), active)
        daemon = (
            _trial_service(trial_dir / "mps", devices) if use_mps else nullcontext()
        )
        with daemon as service, log_path.open("w") as log:
            trial = trial_config(
                cfg,
                trial_dir,
                active,
                worker_groups=worker_groups,
                pipe_directory=service["CUDA_MPS_PIPE_DIRECTORY"] if service else None,
                pipeline_stage_num=pipeline_stage_num,
            )
            OmegaConf.save(trial, trial_dir / "input.yaml")
            returncode = _run_child(
                command,
                child_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=active["trial_timeout_s"],
            )
        if returncode:
            if not use_mps and pipeline_stage_num == 1 and _is_oom_log(log_path):
                raise _TrialOOMError(
                    f"pipeline_stage_num=1 trial OOMed (exit {returncode}); see {log_path}"
                )
            raise RuntimeError(
                f"Calibration trial {trial_dir.name} failed with exit code "
                f"{returncode}; see {log_path}"
            )
        measurement_path = trial_dir / "measurement.json"
        if not measurement_path.exists():
            raise RuntimeError(
                f"Calibration trial {trial_dir.name} did not write {measurement_path}"
            )
        measured = json.loads(measurement_path.read_text())
        _check_measurement(measured)
        sms_note = f", sms={effective_sms}" if effective_sms is not None else ""
        get_logger().info(
            f"MPS {phase} trial {index:02d} ({label}{sms_note}): "
            f"window={measured['window_s']:.3f}s, "
            f"env={measured['service_s']['env']:.3f}s, "
            f"rollout={measured['service_s']['rollout']:.3f}s"
        )
        return measured

    with _handle_signals():
        native_baseline = measure(FULL_CAPS.copy(), phase="baseline", use_mps=False)
        resources = discover_resources(
            run_dir / "resource_probe",
            settings["min_percentage"],
            devices=devices,
        )
        baseline = measure(FULL_CAPS.copy(), phase="baseline")
        if baseline["window_s"] > native_baseline["window_s"]:
            get_logger().warning(
                f"MPS 100/100 window {baseline['window_s']:.3f}s is slower than "
                f"native no-MPS {native_baseline['window_s']:.3f}s; recommending "
                "cluster.mps.enabled=false."
            )
            return _save_recommendation(
                root,
                run_dir,
                {
                    "reason": "native_faster",
                    "recommended_mps": {"enabled": False},
                    "recommended_pipeline_stage_num": int(
                        cfg.rollout.pipeline_stage_num
                    ),
                    "native_window_s": native_baseline["window_s"],
                    "mps_100_window_s": baseline["window_s"],
                    "selected_window_s": native_baseline["window_s"],
                },
            )
        search = search_pair(
            measure,
            mps_baseline=baseline,
            min_percentage=settings["min_percentage"],
            max_trials=settings["max_trials"],
            levels=resources["quota_levels"],
        )
        validation_settings = {
            **settings,
            "window_chunks": None,
            "warmup_windows": settings["validation_warmup_windows"],
            "measure_windows": settings["validation_windows"],
        }
        validation = validate_pair(
            lambda caps: measure(
                caps, phase="validation", trial_settings=validation_settings
            ),
            search,
            levels=resources["quota_levels"],
            reuse_search=(
                settings["window_chunks"] in (None, full_chunks)
                and settings["warmup_windows"] >= settings["validation_warmup_windows"]
                and settings["measure_windows"] >= settings["validation_windows"]
            ),
        )
        caps = validation["selected_caps"]
        pipeline_1_oom = False
        try:
            native_p1 = measure(
                FULL_CAPS.copy(),
                phase="validation",
                trial_settings=validation_settings,
                use_mps=False,
                pipeline_stage_num=1,
            )
        except _TrialOOMError as error:
            pipeline_1_oom = True
            get_logger().warning(
                f"rollout.pipeline_stage_num=1 OOMed at current "
                f"env.train.total_num_envs={cfg.env.train.get('total_num_envs')} "
                f"({error}); keeping MPS {caps} with "
                f"rollout.pipeline_stage_num={cfg.rollout.pipeline_stage_num}."
            )
            native_p1 = None
        if native_p1 is not None and native_p1["window_s"] < validation["window_s"]:
            get_logger().warning(
                f"Pipeline=1 native window {native_p1['window_s']:.3f}s is faster than "
                f"MPS {caps} ({validation['window_s']:.3f}s) at "
                f"rollout.pipeline_stage_num={cfg.rollout.pipeline_stage_num}. "
                "Consider setting rollout.pipeline_stage_num=1 and "
                "cluster.mps.enabled=false for this workload."
            )
            return _save_recommendation(
                root,
                run_dir,
                {
                    "reason": "pipeline_1_faster",
                    "recommended_mps": {"enabled": False},
                    "recommended_pipeline_stage_num": 1,
                    "native_window_s": native_baseline["window_s"],
                    "mps_100_window_s": baseline["window_s"],
                    "selected_window_s": native_p1["window_s"],
                    "pipeline_1_window_s": native_p1["window_s"],
                    "pipeline_1_oom": False,
                },
            )
        p1_note = (
            f", vs pipeline=1 native={native_p1['window_s']:.3f}s"
            if native_p1 is not None
            else ""
        )
        get_logger().info(
            f"MPS calibration selected {caps}; window={validation['window_s']:.3f}s, "
            f"gain vs MPS 100/100={validation['relative_window_gain']:.2%}{p1_note}"
        )
        return _save_recommendation(
            root,
            run_dir,
            {
                "reason": "mps_tuned",
                "gpu_indices": [int(index) for index in devices],
                "recommended_mps": {
                    "enabled": True,
                    "worker_groups": {
                        env_group: caps["env"],
                        rollout_group: caps["rollout"],
                    },
                },
                "recommended_pipeline_stage_num": int(cfg.rollout.pipeline_stage_num),
                "native_window_s": native_baseline["window_s"],
                "mps_100_window_s": baseline["window_s"],
                "selected_window_s": validation["window_s"],
                "relative_window_gain": validation["relative_window_gain"],
                "pipeline_1_window_s": (
                    native_p1["window_s"] if native_p1 is not None else None
                ),
                "pipeline_1_oom": pipeline_1_oom,
            },
        )


@hydra.main(
    version_base="1.1",
    config_path="../../examples/embodiment/config",
    config_name=None,
)
def main(cfg: DictConfig) -> None:
    """CLI entry point for standalone NVIDIA MPS quota auto-tuning."""
    tune_config(cfg, tuning_overrides=_CLI_TUNING_OVERRIDES)


def _normalize_cli_config_path(argv: list[str]) -> list[str]:
    """Resolve CWD-relative --config-path / -cp values before Hydra parses argv."""
    out = list(argv)
    for index, arg in enumerate(out):
        if arg in ("--config-path", "-cp") and index + 1 < len(out):
            candidate = Path(out[index + 1])
            if not candidate.is_absolute() and candidate.exists():
                out[index + 1] = str(candidate.resolve())
        elif arg.startswith(("--config-path=", "-cp=")):
            flag, value = arg.split("=", 1)
            candidate = Path(value)
            if not candidate.is_absolute() and candidate.exists():
                out[index] = f"{flag}={candidate.resolve()}"
    return out


if __name__ == "__main__":
    _CLI_TUNING_OVERRIDES, _hydra_args = parse_tuning_cli_args(sys.argv[1:])
    sys.argv[1:] = _normalize_cli_config_path(_hydra_args)
    main()
