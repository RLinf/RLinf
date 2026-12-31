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
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext, suppress
from pathlib import Path
from typing import Any

import hydra
import yaml
from omegaconf import DictConfig, OmegaConf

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
)
from rlinf.utils.logging import get_logger  # noqa: E402
from toolkits.auto_mps_tuning import (  # noqa: E402
    MEASURE_WINDOWS_ENV,
    WARMUP_WINDOWS_ENV,
)
from toolkits.auto_mps_tuning.probe import probe_inventory, probe_limits  # noqa: E402

FULL_CAPS = {"env": 100, "rollout": 100}

_OOM_MARKERS = (
    "out of memory",
    "outofmemoryerror",
    "cudaerrormemoryallocation",
    "cublas_status_alloc_failed",
)

_UNSUPPORTED_LOSSES = {
    "embodied_art",
    "embodied_refl",
    "supermimic",
    "prefix_off_policy",
    "rlt_ac",
    "rlt_td3",
}

# The same options are accepted by the CLI and the programmatic tuner.
_INT_OPTIONS = {
    "warmup_windows": 0,
    "measure_windows": 1,
    "window_chunks": 1,
    "validation_warmup_windows": 0,
    "validation_windows": 1,
    "min_percentage": 1,
    "max_trials": 1,
}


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


def _drain_clients(env: dict[str, str]) -> None:
    """Give this trial's clients time to exit before escalating termination."""
    exclude = {os.getpid(), os.getppid()}
    for grace, sig in ((2, signal.SIGTERM), (5, signal.SIGKILL), (2, None)):
        deadline = time.monotonic() + grace
        while clients := attached_client_pids(env) - exclude:
            if time.monotonic() >= deadline:
                break
            time.sleep(0.1)
        if not clients or sig is None:
            return
        get_logger().warning(
            f"MPS clients {sorted(clients)} still attached, sending {sig.name}"
        )
        for pid in sorted(clients):
            with suppress(OSError):
                os.kill(pid, sig)


def _stop_trial_service(env: dict[str, str]) -> None:
    """Always attempt to stop this private daemon, even if client lookup fails."""
    try:
        _drain_clients(env)
    finally:
        mps_control(env, "quit")


@contextmanager
def _trial_service(log_dir: Path, devices: dict[str, str]) -> Iterator[dict[str, str]]:
    """Own a short-lived service exclusively for a probe or calibration trial."""
    with tempfile.TemporaryDirectory(prefix="rlinf-mps-trial-", dir="/tmp") as root:
        env = start_mps(Path(root), devices, log_dir)
        try:
            yield env
        except BaseException:
            try:
                _stop_trial_service(env)
            except (subprocess.SubprocessError, OSError, ValueError) as error:
                get_logger().warning(f"MPS trial cleanup failed: {error}")
            raise
        else:
            _stop_trial_service(env)


def _window_chunks(raw: str) -> int | None:
    return None if raw.strip().lower() in ("none", "null") else int(raw)


def parse_tuning_cli_args(argv: Sequence[str]) -> tuple[dict[str, Any], list[str]]:
    """Extract tuning overrides and leave the remaining arguments for Hydra."""
    parser = argparse.ArgumentParser(
        add_help=False, argument_default=argparse.SUPPRESS, allow_abbrev=False
    )
    for key in _INT_OPTIONS:
        parser.add_argument(
            "--" + key.replace("_", "-"),
            type=_window_chunks if key == "window_chunks" else int,
        )
    parser.add_argument("--trial-timeout-s", type=float)
    parser.add_argument("-cp", "--config-path")
    parsed, remaining = parser.parse_known_args(argv)
    overrides = vars(parsed)
    # Resolve existing paths from the caller's directory before Hydra sees them.
    if "config_path" in overrides:
        path = overrides.pop("config_path")
        candidate = Path(path)
        if not candidate.is_absolute() and candidate.exists():
            path = str(candidate.resolve())
        remaining[:0] = ["--config-path", path]
    return overrides, remaining


def _validate_tuning_settings(
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    settings = dict(OmegaConf.load(Path(__file__).with_name("defaults.yaml")))
    settings.update(overrides or {})
    for key, minimum in _INT_OPTIONS.items():
        value = settings[key]
        if key == "window_chunks" and value is None:
            continue
        if type(value) is not int or value < minimum:
            raise ValueError(
                f"--{key.replace('_', '-')} must be an integer >= {minimum}"
            )
    if settings["min_percentage"] > 99:
        raise ValueError("--min-percentage must be at most 99")
    timeout = settings["trial_timeout_s"]
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"--trial-timeout-s must be finite and > 0, got {timeout!r}")
    return settings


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


def discover_resources(
    directory: Path, min_percentage: int, devices: dict[str, str]
) -> dict[str, Any]:
    """Measure SM limits using fresh CUDA contexts in probe subprocesses."""
    directory.mkdir(parents=True, exist_ok=True)
    result = probe_inventory(devices)
    get_logger().info(
        f"MPS resource probe: {result['gpu']}, {result['physical_sms']} SMs/GPU, "
        f"{len(result['devices'])} GPUs, driver={result['driver']}"
    )
    with _trial_service(directory / "mps", devices) as env:
        mapping = probe_limits(env, min_percentage)
    if mapping[100] != result["physical_sms"]:
        raise RuntimeError("MPS probe limits disagree with native GPU SM count")
    levels = quota_levels(mapping)
    if len(levels) < 2:
        raise RuntimeError("MPS probe did not observe the requested SM reduction")
    result.update(sm_by_percentage=mapping, quota_levels=levels)
    resource_path = directory / "resources.json"
    resource_path.write_text(json.dumps(result, indent=2))
    get_logger().info(
        f"MPS SM mapping: {min_percentage}% -> {mapping[min_percentage]} ... "
        f"100% -> {mapping[100]} SMs; {len(levels)} distinct limits; "
        f"saved to {resource_path}"
    )
    return result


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
        caps = {**FULL_CAPS, target: quota}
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
    neighbors = levels[max(0, position - 1) : position + 2]
    cached = (
        {trial["caps"][target]: trial for trial in search["trials"]}
        if reuse_search
        else {}
    )
    times = {}
    for quota in dict.fromkeys([anchor, *neighbors, 100]):
        trial = cached.get(quota) or measure({**FULL_CAPS, target: quota})
        times[quota] = trial["window_s"]

    best = min(times, key=times.get)
    # Prefer the unrestricted baseline on ties.
    selected = best if times[best] < times[100] else 100
    return {
        "relative_window_gain": 1 - times[selected] / times[100],
        "selected_caps": {**FULL_CAPS, target: selected},
        "window_s": times[selected],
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
    """Return validated trial settings, colocated GPUs and worker group names."""
    settings = _validate_tuning_settings(tuning_overrides)
    env = cfg.get("env") or {}
    train = env.get("train")
    rollout = cfg.get("rollout") or {}
    runner = cfg.get("runner") or {}
    if cfg.cluster.num_nodes != 1:
        raise ValueError("Automatic MPS tuning requires a single node")
    if not isinstance(train, Mapping) or train.get("envs") is not None:
        raise ValueError("MPS tuning requires a single environment in env.train")
    steps = train.get("max_steps_per_rollout_epoch")
    if type(steps) is not int or steps < 1:
        raise ValueError(
            "env.train.max_steps_per_rollout_epoch must be a positive integer"
        )
    loss = (cfg.get("algorithm") or {}).get("loss_type")
    if loss in _UNSUPPORTED_LOSSES:
        raise ValueError(f"MPS tuning does not support algorithm.loss_type={loss!r}")
    if rollout.get("prefix_feature_model") or rollout.get("rlt_feature_model"):
        raise ValueError(
            "MPS tuning does not support prefix_feature_model or rlt_feature_model"
        )
    if str(rollout.get("rollout_backend", "huggingface")).lower() != "huggingface":
        raise ValueError("MPS tuning requires rollout.rollout_backend='huggingface'")
    if runner.get("use_training_pipeline"):
        raise ValueError("MPS tuning requires runner.use_training_pipeline=false")
    if runner.get("only_eval"):
        raise ValueError("MPS tuning requires runner.only_eval=false")
    if (cfg.get("reward") or {}).get("use_reward_model"):
        raise ValueError("MPS tuning does not support reward workers")
    stages = rollout.get("pipeline_stage_num")
    if type(stages) is not int or stages < 2:
        raise ValueError("MPS tuning requires rollout.pipeline_stage_num >= 2")

    env_group = str(env.get("group_name") or "").strip()
    rollout_group = str(rollout.get("group_name") or "").strip()
    if not env_group or not rollout_group or env_group == rollout_group:
        raise ValueError(
            "MPS tuning requires distinct env.group_name and rollout.group_name"
        )
    placements = component_placement_gpus(cfg.cluster.get("component_placement") or {})
    # None denotes all GPUs, while an empty tuple denotes CPU placement.
    gpus = placements.get("env", ())
    if gpus == () or gpus != placements.get("rollout", ()):
        raise ValueError(
            "MPS tuning requires matching env/rollout placement for colocated pairs"
        )
    return settings, gpus, env_group, rollout_group


def trial_config(
    cfg: DictConfig,
    directory: Path,
    settings: dict[str, Any],
    *,
    worker_groups: Mapping[str, int],
    pipe_directory: str | None,
    pipeline_stage_num: int | None = None,
) -> DictConfig:
    """Create a resolved calibration config without mutating the input."""
    trial = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    if "mps" in trial:
        del trial["mps"]
    trial.cluster.mps = {"enabled": pipe_directory is not None}
    if pipe_directory is not None:
        trial.cluster.mps.worker_groups = dict(worker_groups)
        trial.cluster.mps.pipe_directory = pipe_directory
    if pipeline_stage_num is not None:
        trial.rollout.pipeline_stage_num = pipeline_stage_num
    trial.cluster.profiling = None
    trial.cluster.tracer = {"enable": False}
    trial.runner.logger.log_path = str(directory)
    trial.runner.logger.logger_backends = []
    trial.runner.per_worker_log = False
    trial.runner.val_check_interval = -1
    trial.runner.save_interval = -1
    trial.runner.max_steps = settings["warmup_windows"] + settings["measure_windows"]
    if settings.get("window_chunks") is not None:
        num_action_chunks = OmegaConf.select(
            trial, "actor.model.num_action_chunks", default=1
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
    settings = {
        "rollout": {
            "pipeline_stage_num": recommendation["recommended_pipeline_stage_num"]
        },
        "cluster": {"mps": recommendation["recommended_mps"]},
    }
    snippet = yaml.safe_dump(settings, sort_keys=False).rstrip()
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


class _TrialOOMError(RuntimeError):
    """An out-of-memory failure can rule out the optional single-stage trial."""


def _wait_for_trial(process: subprocess.Popen, timeout: float) -> int:
    """Allow the trial driver to shut down Ray on timeout or interruption."""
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


def _run_trial(
    script: Path, directory: Path, settings: Mapping[str, Any]
) -> dict[str, Any]:
    """Run one isolated Ray job and read its timings after the driver exits."""
    command = [
        sys.executable,
        str(script),
        "--config-path",
        str(directory),
        "--config-name",
        "input",
    ]
    env = disabled_mps_environment()
    env["RAY_ADDRESS"] = "local"
    env[WARMUP_WINDOWS_ENV] = str(settings["warmup_windows"])
    env[MEASURE_WINDOWS_ENV] = str(settings["measure_windows"])
    paths = env.get("PYTHONPATH", "").split(os.pathsep)
    if str(_REPO_ROOT) not in paths:
        env["PYTHONPATH"] = os.pathsep.join([str(_REPO_ROOT), *filter(None, paths)])

    log_path = directory / "run.log"
    with (
        log_path.open("w") as log,
        subprocess.Popen(
            command, env=env, stdout=log, stderr=subprocess.STDOUT
        ) as process,
    ):
        code = _wait_for_trial(process, settings["trial_timeout_s"])

    if code:
        message = f"Calibration trial {directory.name} failed with exit code {code}. See {log_path}"
        with log_path.open(errors="ignore") as log:
            for line in log:
                line = line.lower()
                if any(marker in line for marker in _OOM_MARKERS):
                    raise _TrialOOMError(message)
        raise RuntimeError(message)
    path = directory / "measurement.json"
    if not path.exists():
        raise RuntimeError(f"Calibration trial {directory.name} did not write {path}")
    measured = json.loads(path.read_text())
    values = [measured["window_s"], *measured["service_s"].values()]
    if any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("Calibration requires finite positive window/service times")
    return measured


class _TuningRun:
    """Own the configuration, trial directories and measurements of one search."""

    def __init__(
        self,
        cfg: DictConfig,
        root: Path,
        script: Path,
        overrides: Mapping[str, Any] | None,
    ):
        self.cfg = cfg
        self.script = script
        settings, gpus, env, rollout = validate_auto_tuning(cfg, overrides)
        self.groups = {"env": env, "rollout": rollout}
        self.devices = check_mps_prerequisites(gpus)
        self.index = 0
        self.sm_limits: dict[int, int] = {}

        chunks = OmegaConf.select(cfg, "actor.model.num_action_chunks", default=1)
        if type(chunks) is not int or chunks < 1:
            raise ValueError("actor.model.num_action_chunks must be a positive integer")
        full = cfg.env.train.max_steps_per_rollout_epoch // chunks
        if not full:
            raise ValueError(
                "env.train.max_steps_per_rollout_epoch must be >= actor.model.num_action_chunks"
            )

        self.settings = settings
        if settings["window_chunks"] is not None:
            settings["window_chunks"] = min(settings["window_chunks"], full)
        self.validation = {
            **settings,
            "window_chunks": None,
            "warmup_windows": settings["validation_warmup_windows"],
            "measure_windows": settings["validation_windows"],
        }
        self.reuse_search = (
            settings["window_chunks"] in (None, full)
            and settings["warmup_windows"] >= self.validation["warmup_windows"]
            and settings["measure_windows"] >= self.validation["measure_windows"]
        )
        run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        self.directory = root / "runs" / run_id
        self.directory.mkdir(parents=True)

    def worker_groups(self, caps: dict[str, int]) -> dict[str, int]:
        return {self.groups[role]: quota for role, quota in caps.items()}

    def measure(
        self,
        caps: dict[str, int] | None = None,
        *,
        phase: str = "search",
        pipeline_stage_num: int | None = None,
    ) -> dict[str, Any]:
        """Measure one window configuration, using native CUDA when caps are absent."""
        self.index += 1
        settings = self.validation if phase == "validation" else self.settings
        label = (
            f"env{caps['env']}_rollout{caps['rollout']}" if caps else "native_no_mps"
        )
        if pipeline_stage_num is not None:
            label += f"_p{pipeline_stage_num}"
        directory = self.directory / f"{phase}_{self.index:02d}_{label}"
        directory.mkdir()
        service = (
            _trial_service(directory / "mps", self.devices) if caps else nullcontext()
        )
        with service as env:
            trial = trial_config(
                self.cfg,
                directory,
                settings,
                worker_groups=self.worker_groups(caps) if caps else {},
                pipe_directory=env["CUDA_MPS_PIPE_DIRECTORY"] if env else None,
                pipeline_stage_num=pipeline_stage_num,
            )
            OmegaConf.save(trial, directory / "input.yaml")
            measured = _run_trial(self.script, directory, settings)
        if caps:
            sms = {k: self.sm_limits[v] for k, v in caps.items()}
            label += f", sms={sms}"
        get_logger().info(
            f"MPS {phase} trial {self.index:02d} ({label}): window={measured['window_s']:.3f}s, "
            f"env={measured['service_s']['env']:.3f}s, rollout={measured['service_s']['rollout']:.3f}s"
        )
        return measured

    def run(self) -> dict[str, Any]:
        """Check MPS against native CUDA, tune quotas, then test one native stage."""
        native_s = self.measure(phase="baseline")["window_s"]
        minimum = self.settings["min_percentage"]
        resources = discover_resources(
            self.directory / "resource_probe", minimum, self.devices
        )
        self.sm_limits = resources["sm_by_percentage"]
        levels = resources["quota_levels"]
        baseline = self.measure(FULL_CAPS, phase="baseline")
        result = {
            "reason": "native_faster",
            "recommended_mps": {"enabled": False},
            "recommended_pipeline_stage_num": self.cfg.rollout.pipeline_stage_num,
            "native_window_s": native_s,
            "mps_100_window_s": baseline["window_s"],
            "selected_window_s": native_s,
        }
        if baseline["window_s"] > native_s:
            get_logger().info(
                "MPS 100/100 was slower than native. Skipping quota search."
            )
            return result

        search = search_pair(
            self.measure,
            mps_baseline=baseline,
            levels=levels,
            min_percentage=minimum,
            max_trials=self.settings["max_trials"],
        )
        validation = validate_pair(
            lambda caps: self.measure(caps, phase="validation"),
            search,
            levels=levels,
            reuse_search=self.reuse_search,
        )
        try:
            single = self.measure(phase="validation", pipeline_stage_num=1)
            single_s = single["window_s"]
        except _TrialOOMError as error:
            get_logger().warning(
                f"Single-stage validation ran out of memory. Keeping MPS. {error}"
            )
            single_s = None

        result.update(pipeline_1_window_s=single_s, pipeline_1_oom=single_s is None)
        if single_s is not None and single_s < validation["window_s"]:
            result.update(
                reason="pipeline_1_faster",
                recommended_pipeline_stage_num=1,
                selected_window_s=single_s,
            )
            return result

        caps = validation["selected_caps"]
        gain = validation["relative_window_gain"]
        get_logger().info(f"MPS selected {caps}, gain vs MPS 100/100={gain:.2%}")
        result.update(
            reason="mps_tuned",
            gpu_indices=[int(index) for index in self.devices],
            recommended_mps={
                "enabled": True,
                "worker_groups": self.worker_groups(caps),
            },
            selected_window_s=validation["window_s"],
            relative_window_gain=gain,
        )
        return result


def tune_config(
    cfg: DictConfig,
    log_dir: Path | None = None,
    trial_script: Path | None = None,
    tuning_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run offline MPS quota calibration and return the recommendation summary."""
    root = (
        Path(log_dir if log_dir is not None else cfg.runner.logger.log_path).resolve()
        / "mps_tuning"
    )
    script = trial_script or Path(__file__).with_name("run_trial.py")
    tuner = _TuningRun(cfg, root, script, tuning_overrides)
    with _handle_signals():
        result = tuner.run()
    return _save_recommendation(root, tuner.directory, result)


_CLI_TUNING_OVERRIDES: dict[str, Any] = {}


@hydra.main(
    version_base="1.1", config_path="../../examples/embodiment/config", config_name=None
)
def main(cfg: DictConfig) -> None:
    """Tune env and rollout MPS quotas for an embodied training config."""
    tune_config(cfg, tuning_overrides=_CLI_TUNING_OVERRIDES)


if __name__ == "__main__":
    _CLI_TUNING_OVERRIDES, hydra_args = parse_tuning_cli_args(sys.argv[1:])
    sys.argv[1:] = hydra_args
    main()
