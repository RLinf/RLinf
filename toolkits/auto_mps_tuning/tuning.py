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

"""Cold-start MPS pair calibration with native rollout completion windows."""

import json
import math
import select
import shutil
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

from omegaconf import DictConfig, OmegaConf, open_dict

from rlinf.scheduler.cluster.utils import parse_rank_config
from rlinf.scheduler.hardware.accelerators.nvidia_gpu import wait_for_mps_clients
from rlinf.utils.logging import get_logger
from toolkits.auto_mps_tuning.mps import (
    check_mps_prerequisites,
    disabled_mps_environment,
    gpu_inventory,
    mps_daemon,
    mps_session,
)

FULL_CAPS = {"rollout": 100, "env": 100}
_OOM_MARKERS = (
    "out of memory",
    "outofmemoryerror",
    "cudaerrormemoryallocation",
    "cublas_status_alloc_failed",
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


def _resolve_group_caps(
    cfg: DictConfig, caps: dict[str, int] | None
) -> dict[str, int] | None:
    """Resolve logical worker sides (env/rollout) into configured group names."""
    if not caps:
        return None
    return {cfg[side]["group_name"]: cap for side, cap in caps.items()}


def _component_placements(cfg: DictConfig) -> dict[str, object]:
    """Map each component name in cluster.component_placement to its raw placement spec."""
    raw = (cfg.get("cluster") or {}).get("component_placement") or {}
    placements: dict[str, object] = {}
    for components, placement in raw.items():
        for component in str(components).split(","):
            placements[component.strip()] = placement
    return placements


def _parse_placement_gpus(spec: object) -> tuple[int, ...] | None:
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


def _resolve_mps_gpu_indices(cfg: DictConfig) -> tuple[int, ...] | None:
    """Resolve physical GPU indices placed for env/rollout, or None for all host GPUs."""
    placements = _component_placements(cfg)
    gpus: set[int] = set()
    use_all = False
    for side in ("env", "rollout"):
        if side not in placements:
            use_all = True
            continue
        parsed = _parse_placement_gpus(placements[side])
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


def _child_launch_environment(environment: dict[str, str]) -> dict[str, str]:
    """Isolate launched trial and training child processes on a local Ray cluster."""
    child_env = dict(environment)
    child_env["RAY_ADDRESS"] = "local"
    return child_env


def _validate_int(
    name: str, value: object, *, minimum: int, maximum: int | None = None
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise ValueError(f"{name} must be {bound}, got {value!r}")
    return value


@contextmanager
def _handle_sigterm() -> Iterator[None]:
    """Convert SIGTERM into SystemExit(143) and guard teardown from repeat signals."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    teardown_started = False
    previous_sigint = signal.getsignal(signal.SIGINT)

    def _handle_shutdown_signal(signum, frame):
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
        yield
    finally:
        teardown_started = True
        signal.signal(signal.SIGTERM, previous_sigterm)
        if previous_sigint is not None:
            signal.signal(signal.SIGINT, previous_sigint)


def _run_child(
    command: list[str],
    env: dict[str, str],
    *,
    stdout=None,
    stderr=None,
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


def launch_config(cfg: DictConfig, training_script: Path) -> int:
    """Tune a composed configuration and launch training with session-owned quotas.

    Args:
        cfg: Training configuration; only mps.enabled is required to opt in.
        training_script: Entry point used for trials and the final training process.

    Returns:
        The shell exit code (128 + signal for signal termination). The caller's
        configuration is unchanged.
    """
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    log_dir = Path(cfg.runner.logger.log_path).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    with _handle_sigterm():
        caps, pipeline_stage_num = tune_before_training(cfg, log_dir, training_script)
        with open_dict(cfg):
            cfg.mps = {"enabled": False, "managed": bool(caps)}
            if pipeline_stage_num is not None:
                cfg.rollout.pipeline_stage_num = pipeline_stage_num
            cfg.runner.logger.log_path = str(log_dir)
            cfg.hydra = {
                "run": {"dir": str(log_dir)},
                "output_subdir": None,
                "job": {"chdir": False},
            }
        # Freeze the composed configuration so edits during calibration cannot change training.
        OmegaConf.save(cfg, log_dir / "training.yaml", resolve=True)
        command = [
            sys.executable,
            str(training_script),
            "--config-path",
            str(log_dir),
            "--config-name",
            "training",
        ]
        gpu_indices = _resolve_mps_gpu_indices(cfg) if caps else None
        with mps_session(
            log_dir,
            group_caps=_resolve_group_caps(cfg, caps),
            gpu_indices=gpu_indices,
        ) as environment:
            returncode = _run_child(command, _child_launch_environment(environment))
    return returncode if returncode >= 0 else 128 - returncode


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


def _probe(environment: dict[str, str], *, mps: bool = False) -> dict:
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
) -> dict:
    """Measure SM limits using fresh CUDA contexts in probe subprocesses.

    The launcher does not create CUDA contexts. Stop the owned MPS daemon
    after probing, before training starts.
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
    mapping = {}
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


def _check_measurement(measured: dict) -> None:
    values = [measured["window_s"], *measured["service_s"].values()]
    if any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("Calibration requires finite positive window/service times")


def search_pair(
    measure: Callable[[dict[str, int]], dict],
    *,
    mps_baseline: dict,
    min_percentage: int,
    max_trials: int,
    levels: list[int],
) -> dict:
    """Search over distinct measured SM levels with coarse 3-level and fine 1-level steps.

    Inputs have already passed configuration and measurement validation.
    The supplied 100/100 baseline counts toward max_trials.
    """
    target = min(("rollout", "env"), key=mps_baseline["service_s"].get)
    baseline = {**mps_baseline, "caps": FULL_CAPS.copy()}
    cache = {100: baseline}
    search_levels = [level for level in levels if min_percentage <= level <= 100]

    def evaluate(position: int):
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
    measure: Callable[[dict[str, int]], dict],
    search: dict,
    *,
    levels: list[int],
    reuse_search: bool = False,
) -> dict:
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


def validate_tuning(cfg: DictConfig) -> tuple[dict[str, int] | None, dict | None]:
    """Validate enabled MPS and return either fixed caps or automatic tuning settings."""
    mps = dict(cfg.get("mps") or {})
    percentages = {side: mps.get(f"{side}_percentage") for side in FULL_CAPS}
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
    _resolve_mps_gpu_indices(cfg)
    if any(value is not None for value in percentages.values()):
        return {
            side: 100
            if value is None
            else _validate_int(f"mps.{side}_percentage", value, minimum=1, maximum=100)
            for side, value in percentages.items()
        }, None
    env_train = (cfg.get("env") or {}).get("train")
    if not isinstance(env_train, Mapping):
        raise ValueError(
            "Automatic MPS tuning requires a non-null env.train config; "
            "use fixed MPS quotas"
        )
    if env_train.get("envs") is not None:
        raise ValueError(
            "Automatic MPS tuning requires a single-env env.train config; "
            "use fixed MPS quotas"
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
            "use fixed MPS quotas"
        )
    if rollout_cfg.get("prefix_feature_model") or rollout_cfg.get("rlt_feature_model"):
        raise ValueError(
            "Automatic MPS tuning does not support rollout.prefix_feature_model "
            "or rollout.rlt_feature_model; use fixed MPS quotas"
        )
    if rollout_backend != "huggingface":
        raise ValueError(
            f"Automatic MPS tuning requires rollout.rollout_backend='huggingface' "
            f"(got {rollout_backend!r}); use fixed MPS quotas for other in-process "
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
    placements = _component_placements(cfg)
    if "env" not in placements or "rollout" not in placements:
        raise ValueError(
            "MPS tuning requires matching env/rollout placement for colocated pairs"
        )
    env_gpus = _parse_placement_gpus(placements["env"])
    rollout_gpus = _parse_placement_gpus(placements["rollout"])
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
    _validate_int(
        "mps.auto_tuning.warmup_windows", settings["warmup_windows"], minimum=0
    )
    _validate_int(
        "mps.auto_tuning.measure_windows", settings["measure_windows"], minimum=1
    )
    if settings.get("window_chunks") is not None:
        _validate_int(
            "mps.auto_tuning.window_chunks", settings["window_chunks"], minimum=1
        )
    _validate_int(
        "mps.auto_tuning.validation_warmup_windows",
        settings["validation_warmup_windows"],
        minimum=0,
    )
    _validate_int(
        "mps.auto_tuning.validation_windows",
        settings["validation_windows"],
        minimum=1,
    )
    _validate_int(
        "mps.auto_tuning.min_percentage",
        settings["min_percentage"],
        minimum=1,
        maximum=99,
    )
    _validate_int("mps.auto_tuning.max_trials", settings["max_trials"], minimum=1)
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
    return None, settings


def trial_config(
    cfg, directory: Path, settings: dict, *, pipeline_stage_num: int | None = None
):
    """Create a disposable, resolved calibration config without mutating training."""
    trial = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    with open_dict(trial):
        trial.mps = {"enabled": False, "trial": True, "auto_tuning": settings}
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


def tune_before_training(
    cfg, log_dir: Path, training_script: Path
) -> tuple[dict[str, int] | None, int | None]:
    """Return (worker quotas or None, optional pipeline_stage_num override)."""
    caps, settings = validate_tuning(cfg)
    gpu_indices = _resolve_mps_gpu_indices(cfg)
    check_mps_prerequisites(gpu_indices)
    if settings is None:
        get_logger().info(f"Using configured MPS quotas {caps}; skipping calibration")
        return caps, None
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
    root = log_dir / "mps_tuning"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    resources = None

    index = 0

    def measure(
        caps,
        *,
        phase="search",
        trial_settings=None,
        use_mps=True,
        pipeline_stage_num=None,
    ):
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
            str(training_script),
            "--config-path",
            str(directory),
            "--config-name",
            "input",
        ]
        with (
            mps_session(
                directory,
                group_caps=_resolve_group_caps(config, caps) if use_mps else None,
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

    native_baseline = measure(FULL_CAPS.copy(), phase="native", use_mps=False)
    baseline = measure(FULL_CAPS.copy())
    if baseline["window_s"] > native_baseline["window_s"]:
        get_logger().info(
            f"MPS 100/100 window {baseline['window_s']:.3f}s exceeds "
            f"native {native_baseline['window_s']:.3f}s; training without MPS."
        )
        return None, None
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
    try:
        native_p1 = measure(
            FULL_CAPS.copy(),
            phase="validation",
            trial_settings=validation_settings,
            use_mps=False,
            pipeline_stage_num=1,
        )
    except _TrialOOMError as error:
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
            f"rollout.pipeline_stage_num={cfg.rollout.pipeline_stage_num}; "
            "disabling pipelining and MPS for this run (see training.yaml). "
            "Consider setting rollout.pipeline_stage_num=1 and mps.enabled=false "
            "for this workload."
        )
        return None, 1
    p1_note = (
        f", vs pipeline=1 native={native_p1['window_s']:.3f}s"
        if native_p1 is not None
        else ""
    )
    get_logger().info(
        f"MPS calibration selected {caps}; window={validation['window_s']:.3f}s, "
        f"gain vs MPS 100/100={validation['relative_window_gain']:.2%}{p1_note}"
    )
    return caps, None
