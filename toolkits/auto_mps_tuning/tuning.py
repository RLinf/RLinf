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

import json
import math
import os
import select
import shutil
import signal
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig, OmegaConf, open_dict

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
os.environ.setdefault("REPO_PATH", str(_REPO_ROOT))
os.environ.setdefault("EMBODIED_PATH", str(_REPO_ROOT / "examples" / "embodiment"))

from rlinf.scheduler.hardware.accelerators.nvidia_gpu import (  # noqa: E402
    wait_for_mps_clients,
)
from rlinf.utils.logging import get_logger  # noqa: E402
from toolkits.auto_mps_tuning.mps import (  # noqa: E402
    FULL_CAPS,
    check_mps_prerequisites,
    component_placements,
    disabled_mps_environment,
    gpu_inventory,
    handle_shutdown_signals,
    mps_daemon,
    mps_session,
    parse_placement_gpus,
    resolve_group_caps,
    validate_int,
    validate_mps_config,
)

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


class _TrialOOMError(RuntimeError):
    """Raised when an optional pipeline=1 validation trial fails due to OOM."""


def _is_oom_log(log_path: Path) -> bool:
    """Return True when a trial log indicates a CUDA or host OOM failure."""
    try:
        content = log_path.read_text(errors="ignore").lower()
    except OSError:
        return False
    return any(marker in content for marker in _OOM_MARKERS)


def _child_launch_environment(environment: dict[str, str]) -> dict[str, str]:
    """Isolate launched trial subprocesses on a local Ray cluster with repo on PYTHONPATH."""
    child_env = dict(environment)
    child_env["RAY_ADDRESS"] = "local"
    child_env.setdefault("REPO_PATH", str(_REPO_ROOT))
    child_env.setdefault("EMBODIED_PATH", str(_REPO_ROOT / "examples" / "embodiment"))
    repo_root = str(_REPO_ROOT)
    existing = child_env.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p] if existing else []
    if repo_root not in parts:
        child_env["PYTHONPATH"] = os.pathsep.join([repo_root, *parts])
    return child_env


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
                # Allow cleanup after SIGTERM before forcing the child to exit.
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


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
            # EOF releases the probe's CUDA contexts after client verification.
            _, stderr = process.communicate(timeout=60)
        except BaseException:
            process.kill()
            process.communicate()
            raise
        if process.returncode:
            raise RuntimeError(f"CUDA SM probe failed: {stderr.strip()}")
        return json.loads(result)


def discover_resources(
    directory: Path, min_percentage: int, gpu_indices: Sequence[int] | None = None
) -> dict[str, Any]:
    """Measure SM limits using fresh CUDA contexts in probe subprocesses.

    The tuner process does not create CUDA contexts. The owned MPS daemon stops
    after probing completes.
    """
    directory.mkdir(parents=True, exist_ok=True)
    devices = gpu_inventory(gpu_indices)
    # Inspect only the placed physical GPUs (same set mps_daemon exposes), ignoring shell masks.
    probe_env = disabled_mps_environment(directory)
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
    with mps_daemon(directory, gpu_indices=gpu_indices) as (environment, _):
        for percentage in range(min_percentage, 101):
            environment["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(percentage)
            devices = _probe(environment, mps=True)["devices"]
            limits = {device["sms"] for device in devices}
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
    """Search over distinct measured SM levels with coarse 3-level and fine 1-level steps.

    Inputs have already passed configuration and measurement validation.
    The supplied 100/100 baseline counts toward max_trials.
    """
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
    """Compare the short winner and adjacent measured SM limits against 100/100.

    Full validation measures at most four distinct quotas and does not hill-climb.
    A neighbor is the nearest different measured SM count, not a fixed percentage.
    """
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


def validate_auto_tuning(
    cfg: DictConfig,
) -> tuple[dict[str, Any], tuple[int, ...] | None]:
    """Validate config for offline MPS auto-tuning and return (settings, gpu_indices)."""
    _, gpu_indices = validate_mps_config(cfg)
    mps = dict(cfg.get("mps") or {})
    rollout_cfg = cfg.get("rollout") or {}
    rollout_backend = str(rollout_cfg.get("rollout_backend", "huggingface")).lower()
    env_train = (cfg.get("env") or {}).get("train")
    if not isinstance(env_train, Mapping):
        raise ValueError(
            "Automatic MPS tuning requires a non-null env.train config; "
            "configure fixed MPS quotas in your training YAML instead"
        )
    if env_train.get("envs") is not None:
        raise ValueError(
            "Automatic MPS tuning requires a single-env env.train config; "
            "configure fixed MPS quotas in your training YAML instead"
        )
    validate_int(
        "env.train.max_steps_per_rollout_epoch",
        env_train.get("max_steps_per_rollout_epoch"),
        minimum=1,
    )
    loss_type = (cfg.get("algorithm") or {}).get("loss_type")
    if loss_type in _UNSUPPORTED_AUTO_TUNING_LOSS_TYPES:
        raise ValueError(
            f"Automatic MPS tuning does not support algorithm.loss_type={loss_type!r}; "
            "configure fixed MPS quotas in your training YAML instead"
        )
    if rollout_cfg.get("prefix_feature_model") or rollout_cfg.get("rlt_feature_model"):
        raise ValueError(
            "Automatic MPS tuning does not support rollout.prefix_feature_model "
            "or rollout.rlt_feature_model; configure fixed MPS quotas in your training YAML instead"
        )
    if rollout_backend != "huggingface":
        raise ValueError(
            f"Automatic MPS tuning requires rollout.rollout_backend='huggingface' "
            f"(got {rollout_backend!r}); configure fixed MPS quotas for other in-process "
            "CUDA rollout backends"
        )
    runner_cfg = cfg.get("runner") or {}
    if runner_cfg.get("use_training_pipeline", False):
        raise ValueError(
            "Automatic MPS tuning measures synchronous rollouts; "
            "runner.use_training_pipeline requires fixed MPS quotas"
        )
    if runner_cfg.get("only_eval", False):
        raise ValueError("Automatic MPS tuning is not supported with runner.only_eval")
    if (cfg.get("reward") or {}).get("use_reward_model", False):
        raise ValueError(
            "Automatic MPS tuning does not run compute_rewards; reward workers require fixed MPS quotas"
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
    placements = component_placements(cfg)
    if "env" not in placements or "rollout" not in placements:
        raise ValueError(
            "MPS tuning requires matching env/rollout placement for colocated pairs"
        )
    env_gpus = parse_placement_gpus(placements["env"])
    rollout_gpus = parse_placement_gpus(placements["rollout"])
    if env_gpus == () or env_gpus != rollout_gpus:
        raise ValueError(
            "MPS tuning requires matching env/rollout placement for colocated pairs"
        )
    settings = dict(
        OmegaConf.merge(
            OmegaConf.load(Path(__file__).with_name("defaults.yaml")),
            mps.get("auto_tuning") or {},
        )
    )
    validate_int(
        "mps.auto_tuning.warmup_windows", settings["warmup_windows"], minimum=0
    )
    validate_int(
        "mps.auto_tuning.measure_windows", settings["measure_windows"], minimum=1
    )
    if settings.get("window_chunks") is not None:
        validate_int(
            "mps.auto_tuning.window_chunks", settings["window_chunks"], minimum=1
        )
    validate_int(
        "mps.auto_tuning.validation_warmup_windows",
        settings["validation_warmup_windows"],
        minimum=0,
    )
    validate_int(
        "mps.auto_tuning.validation_windows",
        settings["validation_windows"],
        minimum=1,
    )
    validate_int(
        "mps.auto_tuning.min_percentage",
        settings["min_percentage"],
        minimum=1,
        maximum=99,
    )
    validate_int("mps.auto_tuning.max_trials", settings["max_trials"], minimum=1)
    timeout = settings["trial_timeout_s"]
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError(
            f"mps.auto_tuning.trial_timeout_s must be finite and > 0, got {timeout!r}"
        )
    return settings, gpu_indices


def trial_config(
    cfg: DictConfig,
    directory: Path,
    settings: dict[str, Any],
    *,
    pipeline_stage_num: int | None = None,
) -> DictConfig:
    """Create a disposable, resolved calibration config without mutating the input."""
    trial = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    with open_dict(trial):
        trial.mps = {"enabled": False, "auto_tuning": settings}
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
    # Resolve output-path interpolations after assigning the private trial path.
    OmegaConf.resolve(trial)
    return trial


def _format_recommendation(recommendation: dict[str, Any], path: Path) -> str:
    """Format a copy-pasteable YAML recommendation summary for the user."""
    lines = [f"MPS auto-tuning complete. Summary saved to {path}"]
    reason = recommendation["reason"]
    mps_rec = recommendation["recommended_mps"]
    if reason == "mps_tuned":
        lines.extend(
            [
                "Add the following to your training YAML:",
                "mps:",
                "  enabled: true",
                f"  env_percentage: {mps_rec['env_percentage']}",
                f"  rollout_percentage: {mps_rec['rollout_percentage']}",
            ]
        )
    elif reason == "pipeline_1_faster":
        lines.extend(
            [
                "Disabling pipelining without MPS is faster for this workload. "
                "Update your training YAML:",
                "rollout:",
                "  pipeline_stage_num: 1",
                "mps:",
                "  enabled: false",
            ]
        )
    else:
        lines.extend(
            [
                "MPS 100/100 is slower than native no-MPS. Keep MPS disabled in your "
                "training YAML:",
                "mps:",
                "  enabled: false",
            ]
        )
    return "\n".join(lines)


def _save_recommendation(root: Path, recommendation: dict[str, Any]) -> dict[str, Any]:
    path = root / "recommendation.json"
    path.write_text(json.dumps(recommendation, indent=2))
    get_logger().info(_format_recommendation(recommendation, path))
    return recommendation


def tune_config(
    cfg: DictConfig,
    log_dir: Path | None = None,
    trial_script: Path | None = None,
) -> dict[str, Any]:
    """Run offline MPS quota calibration and return the recommendation summary."""
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    settings, gpu_indices = validate_auto_tuning(cfg)
    check_mps_prerequisites(gpu_indices)
    num_action_chunks = validate_int(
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
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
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
        label = (
            "p1"
            if pipeline_stage_num == 1
            else "-".join(f"{side}{cap}" for side, cap in caps.items())
        )
        directory = root / f"{index:02d}-{phase}-{label}"
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)
        config = trial_config(
            cfg,
            directory,
            trial_settings or settings,
            pipeline_stage_num=pipeline_stage_num,
        )
        OmegaConf.save(config, directory / "input.yaml")
        command = [
            sys.executable,
            str(script),
            "--config-path",
            str(directory),
            "--config-name",
            "input",
        ]
        with (
            mps_session(
                directory,
                group_caps=resolve_group_caps(config, caps) if use_mps else None,
                gpu_indices=gpu_indices,
            ) as environment,
            (directory / "run.log").open("w") as log,
        ):
            try:
                returncode = _run_child(
                    command,
                    _child_launch_environment(environment),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=settings["trial_timeout_s"],
                )
            except subprocess.TimeoutExpired as error:
                raise TimeoutError(
                    f"MPS trial exceeded {settings['trial_timeout_s']}s; "
                    f"inspect {directory / 'run.log'}"
                ) from error
            if returncode:
                log_path = directory / "run.log"
                if pipeline_stage_num == 1 and (
                    returncode in (-signal.SIGKILL, 128 + signal.SIGKILL)
                    or _is_oom_log(log_path)
                ):
                    raise _TrialOOMError(
                        f"Pipeline=1 native validation OOMed (exit {returncode}); "
                        f"inspect {log_path}"
                    )
                raise RuntimeError(f"MPS trial exited {returncode}; inspect {log_path}")
        measured = json.loads((directory / "measurement.json").read_text())
        _check_measurement(measured)
        get_logger().info(
            f"Calibration trial {index} ({phase}) finished: use_mps={use_mps}, "
            f"caps={caps}, SMs={effective_sms}; window={measured['window_s']:.3f}s, "
            f"service rollout={measured['service_s']['rollout']:.3f}s/"
            f"env={measured['service_s']['env']:.3f}s; log: {directory / 'run.log'}",
        )
        return measured

    with handle_shutdown_signals():
        native_baseline = measure(FULL_CAPS.copy(), phase="native", use_mps=False)
        baseline = measure(FULL_CAPS.copy())
        if baseline["window_s"] > native_baseline["window_s"]:
            get_logger().info(
                f"MPS 100/100 window {baseline['window_s']:.3f}s exceeds "
                f"native {native_baseline['window_s']:.3f}s; recommending no MPS."
            )
            return _save_recommendation(
                root,
                {
                    "reason": "native_faster_than_mps_100",
                    "recommended_mps": {"enabled": False},
                    "recommended_pipeline_stage_num": int(
                        cfg.rollout.pipeline_stage_num
                    ),
                    "native_window_s": native_baseline["window_s"],
                    "mps_100_window_s": baseline["window_s"],
                    "selected_window_s": native_baseline["window_s"],
                    "pipeline_1_window_s": None,
                    "pipeline_1_oom": False,
                },
            )
        resources = discover_resources(
            root / "resource_probe", settings["min_percentage"], gpu_indices=gpu_indices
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
                "Consider setting rollout.pipeline_stage_num=1 and mps.enabled=false "
                "for this workload."
            )
            return _save_recommendation(
                root,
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
            {
                "reason": "mps_tuned",
                "recommended_mps": {
                    "enabled": True,
                    "env_percentage": caps["env"],
                    "rollout_percentage": caps["rollout"],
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
    tune_config(cfg)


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
    sys.argv[:] = _normalize_cli_config_path(sys.argv)
    main()
