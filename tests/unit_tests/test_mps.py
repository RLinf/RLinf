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

"""Search, worker routing, and process-level MPS calibration contracts."""

import json
import os
import shutil
import signal
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from rlinf.scheduler.cluster.cluster import Cluster, ClusterEnvVar
from rlinf.scheduler.hardware.accelerators.accelerator import (
    AcceleratorType,
    AcceleratorUtil,
)
from rlinf.scheduler.hardware.accelerators.mps import (
    SESSION_ENV,
    disabled_mps_environment,
    mps_session,
    worker_environment,
)
from rlinf.scheduler.hardware.accelerators.nvidia_gpu import NvidiaGPUManager
from rlinf.scheduler.worker.worker import Worker
from toolkits.auto_mps_tuning.measurement import run_mps
from toolkits.auto_mps_tuning.tuning import (
    discover_resources,
    launch_config,
    quota_levels,
    search_pair,
    validate_pair,
    validate_tuning,
)


@pytest.mark.parametrize("target", ["env", "rollout"])
@pytest.mark.parametrize(
    "physical_sms,sm_step,expected",
    [
        (100, 1, [100, 97, 94, 96, 98]),
        (108, 2, [100, 95, 89, 93, 97]),
        (120, 4, [100, 90, 80, 87, 94]),
        (256, 2, [100, 97, 94, 96, 98]),
    ],
)
def test_search_steps_follow_hardware(target, physical_sms, sm_step, expected):
    mapping = {
        q: (physical_sms * q // (100 * sm_step)) * sm_step for q in range(10, 101)
    }
    other = "env" if target == "rollout" else "rollout"
    calls = []

    def measure(caps):
        calls.append(caps[target])
        assert caps[other] == 100
        return {
            "window_s": 10 + (caps[target] - expected[1]) ** 2,
            "service_s": {target: 2, other: 5},
        }

    search = search_pair(
        measure,
        mps_baseline=measure({"env": 100, "rollout": 100}),
        levels=quota_levels(mapping),
        min_percentage=10,
        max_trials=24,
        sm_by_percentage=mapping,
    )
    assert len(search["trials"]) == len(expected)
    assert calls == expected
    assert search["best"]["caps"][target] == expected[1]


@pytest.mark.parametrize("delta", [-0.000001, 0, 0.000001])
def test_search_crosses_plateaus_and_compares_times_directly(delta):
    calls = []

    def measure(caps):
        quota = caps["rollout"]
        calls.append(quota)
        times = {100: 10, 97: 10, 94: 10 + delta}
        return {"window_s": times.get(quota, 11), "service_s": {"rollout": 2, "env": 5}}

    mapping = {q: q for q in range(90, 101)}
    search = search_pair(
        measure,
        mps_baseline=measure({"rollout": 100, "env": 100}),
        min_percentage=90,
        max_trials=24,
        sm_by_percentage=mapping,
        levels=quota_levels(mapping),
    )
    assert calls[:3] == [100, 97, 94]
    assert len(calls) == len(set(calls))
    assert 90 not in calls
    expected = 94 if delta < 0 else 100
    assert search["best"]["caps"]["rollout"] == expected
    full = validate_pair(measure, search, levels=quota_levels(mapping))
    assert full["selected_caps"]["rollout"] == expected


@pytest.mark.parametrize("target", ["env", "rollout"])
@pytest.mark.parametrize(
    "anchor,expected", [(80, [80, 86, 100]), (93, [93, 86, 97, 100]), (100, [100, 97])]
)
@pytest.mark.parametrize("improves", [False, True])
def test_validation_checks_only_distinct_neighbors_and_control(
    target, anchor, expected, improves
):
    mapping = {
        q: 40 + 4 * sum(q >= b for b in (86, 93, 97, 99)) for q in range(80, 101)
    }
    levels = quota_levels(mapping)
    assert levels == [80, 86, 93, 97, 100]
    other = "env" if target == "rollout" else "rollout"
    best = {"caps": {target: anchor, other: 100}, "window_s": 8}
    search = {"target": target, "best": best, "trials": [best]}
    calls = []

    def measure(caps):
        calls.append(caps[target])
        assert caps[other] == 100
        optimum = 86 if improves else 100
        return {"window_s": 10 + (caps[target] - optimum) ** 2}

    result = validate_pair(measure, search, levels=levels)
    assert calls == expected
    assert result["selected_caps"][target] == min(
        expected, key=lambda q: abs(q - (86 if improves else 100))
    )
    if not improves:
        assert (result["window_s"], result["relative_window_gain"]) == (10, 0)


def test_search_budget_and_full_window_reuse():
    calls = []

    def measure(caps):
        calls.append(caps["rollout"])
        return {"window_s": caps["rollout"], "service_s": {"rollout": 2, "env": 5}}

    mapping = {80: 98, 85: 98, 90: 102, 100: 108}
    search = search_pair(
        measure,
        mps_baseline=measure({"rollout": 100, "env": 100}),
        min_percentage=80,
        max_trials=1,
        sm_by_percentage=mapping,
        levels=quota_levels(mapping),
    )
    assert calls == [100]
    assert len(search["trials"]) == 1
    result = validate_pair(
        measure, search, levels=quota_levels(mapping), reuse_search=True
    )
    assert calls == [100, 90]
    assert result["selected_caps"] == {"rollout": 90, "env": 100}


@pytest.fixture
def config(tmp_path):
    return OmegaConf.create(
        {
            "cluster": {
                "num_nodes": 1,
                "component_placement": {"actor,env,rollout": "all"},
            },
            "runner": {"logger": {"log_path": str(tmp_path / "run")}},
            "algorithm": {"loss_type": "actor_critic"},
            "actor": {
                "group_name": "Actor",
                "global_batch_size": 16,
                "model": {"num_action_chunks": 5},
            },
            "env": {
                "group_name": "Env",
                "train": {
                    "total_num_envs": 16,
                    "max_steps_per_rollout_epoch": 20,
                    "video_base_dir": "${runner.logger.log_path}/video/train",
                },
            },
            "rollout": {
                "group_name": "Rollout",
                "rollout_backend": "huggingface",
                "pipeline_stage_num": 2,
            },
            "mps": {
                "enabled": True,
                "auto_tuning": {"min_percentage": 95, "window_chunks": 1},
            },
        }
    )


@pytest.fixture
def fake_mps(monkeypatch, tmp_path):
    """Replace the external NVIDIA CLI services, recording daemon lifetimes."""
    service = (
        f"#!{sys.executable}\n"
        + r"""
import os, sys
from pathlib import Path
if Path(sys.argv[0]).name == "nvidia-smi":
    print("fake-driver" if "--query-gpu=driver_version" in sys.argv else "0, GPU-aaa, 8.0\n1, GPU-bbb, 8.0")
    sys.exit(0)
pipes = Path(os.environ["CUDA_MPS_PIPE_DIRECTORY"])
command = "-d" if "-d" in sys.argv else sys.stdin.read().strip()
with open(os.environ["FAKE_MPS_COMMANDS"], "a") as log:
    log.write(f"{pipes} {command}\n")
def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
            if fields and fields[0] == "Z":
                return False
        except OSError:
            return False
    return True

if command == "get_server_list":
    print(1234)
elif command.startswith("get_client_list"):
    client_file = pipes / "client"
    if client_file.exists():
        for line in client_file.read_text().splitlines():
            s = line.strip()
            if s.isdigit() and _pid_alive(int(s)):
                print(s)
"""
    )
    for name in ("nvidia-smi", "nvidia-cuda-mps-control"):
        executable = tmp_path / name
        executable.write_text(service)
        executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("FAKE_MPS_COMMANDS", str(tmp_path / "commands.log"))
    monkeypatch.delenv(SESSION_ENV, raising=False)
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    for key in tuple(os.environ):
        if key.startswith("CUDA_MPS_"):
            monkeypatch.delenv(key)
    return tmp_path


def test_mps_session_env_registered_in_cluster(tmp_path, monkeypatch):
    assert SESSION_ENV == Cluster.get_full_env_var_name(ClusterEnvVar.MPS_SESSION)
    assert ClusterEnvVar.MPS_SESSION in Cluster.DEFAULT_SYS_ENV_VAR
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    disabled_env = disabled_mps_environment(tmp_path)
    assert "RAY_ADDRESS" not in disabled_env


@pytest.mark.parametrize(
    "group,quota", [("Env", 80), ("Rollout", 100), ("Actor", None)]
)
@pytest.mark.parametrize("visible", ["0,1", "1"])
def test_worker_environment_injection(fake_mps, monkeypatch, group, quota, visible):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    previous = dict(os.environ)
    with mps_session(fake_mps, group_caps={"Env": 80, "Rollout": 100}) as environment:
        assert dict(os.environ) == previous
        assert "RAY_ADDRESS" not in environment
        session = json.loads(environment[SESSION_ENV])
        pipes = Path(session["pipe_directory"])
        environment.update(GROUP_NAME=group, CUDA_VISIBLE_DEVICES="1,0")
        overrides = AcceleratorUtil.get_mps_worker_env_vars(
            AcceleratorType.NV_GPU, environment
        )
        environment.update(overrides)
        if quota is None:
            assert overrides == {}
            assert not Path(environment["CUDA_MPS_PIPE_DIRECTORY"]).exists()
        else:
            assert environment["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == str(quota)
            assert environment["CUDA_VISIBLE_DEVICES"] == "GPU-bbb,GPU-aaa"
            assert environment["CUDA_MPS_PIPE_DIRECTORY"] == str(pipes)
            (pipes / "client").write_text(str(os.getpid()))
        with monkeypatch.context() as worker:
            for key, value in environment.items():
                worker.setenv(key, value)
            assert NvidiaGPUManager.get_visible_devices() == [1, 0]
            Worker.verify_mps_client(
                SimpleNamespace(_accelerator_type=AcceleratorType.NV_GPU)
            )
            Worker.verify_mps_client(
                SimpleNamespace(_accelerator_type=AcceleratorType.NO_ACCEL)
            )
    assert dict(os.environ) == previous
    assert not pipes.exists()


def test_worker_environment_guards_and_visible_devices(fake_mps, monkeypatch):
    with mps_session(fake_mps, group_caps={"Env": 80}) as environment:
        # Missing GROUP_NAME
        assert worker_environment(environment) == {}
        # Non-NVIDIA / NO_ACCEL (missing CUDA_VISIBLE_DEVICES)
        env_no_cuda = {
            k: v for k, v in environment.items() if k != "CUDA_VISIBLE_DEVICES"
        }
        env_no_cuda["GROUP_NAME"] = "Env"
        assert worker_environment(env_no_cuda) == {}
        # 0-GPU NVIDIA worker (empty CUDA_VISIBLE_DEVICES)
        env_zero_gpu = dict(env_no_cuda, CUDA_VISIBLE_DEVICES="")
        assert worker_environment(env_zero_gpu) == {}
        # Non-NVIDIA accelerators do not receive MPS overrides via AcceleratorUtil
        env_selected = dict(env_no_cuda, CUDA_VISIBLE_DEVICES="0")
        assert (
            AcceleratorUtil.get_mps_worker_env_vars(
                AcceleratorType.NO_ACCEL, env_selected
            )
            == {}
        )
        assert (
            AcceleratorUtil.get_mps_worker_env_vars(
                AcceleratorType.AMD_GPU, env_selected
            )
            == {}
        )
        # Selected group missing an active pipe directory fails clearly
        with monkeypatch.context() as worker:
            worker.setenv(SESSION_ENV, environment[SESSION_ENV])
            worker.setenv("GROUP_NAME", "Env")
            worker.setenv("CUDA_MPS_PIPE_DIRECTORY", str(fake_mps / "missing-pipes"))
            with pytest.raises(
                RuntimeError, match="missing an active CUDA_MPS_PIPE_DIRECTORY"
            ):
                AcceleratorUtil.verify_mps_client(AcceleratorType.NV_GPU)

    # Integer CUDA_VISIBLE_DEVICES works even with stale/invalid RLINF_MPS_SESSION
    with monkeypatch.context() as worker:
        worker.setenv(SESSION_ENV, "not-valid-json")
        worker.setenv("CUDA_VISIBLE_DEVICES", "1,0")
        assert NvidiaGPUManager.get_visible_devices() == [1, 0]


@pytest.mark.parametrize(
    "num_nodes,accel_type,expect_mps",
    [
        (1, AcceleratorType.NV_GPU, True),
        (2, AcceleratorType.NV_GPU, False),
        (1, AcceleratorType.NO_ACCEL, False),
    ],
)
def test_cluster_allocate_mps_guards_and_explicit_keys(
    fake_mps, monkeypatch, num_nodes, accel_type, expect_mps
):
    captured = {}

    class _FakeRemote:
        def options(self, **kwargs):
            captured["options"] = kwargs
            return self

        def remote(self, *args, **kwargs):
            return "actor-handle"

    monkeypatch.setattr(
        "rlinf.scheduler.cluster.cluster.ray.remote", lambda cls: _FakeRemote()
    )

    with mps_session(fake_mps, group_caps={"Env": 75}) as environment:
        session = json.loads(environment[SESSION_ENV])
        default_env = {
            **environment,
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "75",
            "CUDA_MPS_LOG_DIRECTORY": session["log_directory"],
        }
        nodes = [
            SimpleNamespace(
                node_rank=rank,
                alive=True,
                ray_id=f"{rank + 1:056x}",
                accelerator_type=accel_type,
                env_vars=dict(environment),
                default_env_vars=dict(default_env),
                python_interpreter_path=sys.executable,
                node_ip="127.0.0.1",
                profiler_backends=[],
            )
            for rank in range(num_nodes)
        ]
        node_group = SimpleNamespace(
            label="default",
            get_node_env_vars=lambda rank: {},
            get_node_python_interpreter_path=lambda rank: None,
        )
        cluster = Cluster.__new__(Cluster)
        cluster._cluster_cfg = None
        cluster._runtime_code_sync_strip_roots = ()
        cluster._ray_code_sync_fragment = None
        cluster._distributed_log_collector = None
        cluster._get_node_state_from_manager = lambda: (nodes, [node_group], None)
        cluster.modify_profile_context = lambda **kwargs: kwargs[
            "python_interpreter_path"
        ]
        cluster.get_profiling_env_vars_for_worker = lambda **kwargs: {}

        worker_env = {"GROUP_NAME": "Env"}
        if accel_type == AcceleratorType.NV_GPU:
            worker_env["CUDA_VISIBLE_DEVICES"] = "0"

        cluster.allocate(
            cls=object,
            worker_name="Env:0",
            worker_rank=0,
            node_rank=0,
            max_concurrency=1,
            env_vars=worker_env,
            node_group_label="default",
            disable_distributed_log=True,
            cls_args=(),
            cls_kwargs={},
        )
        runtime_env_vars = captured["options"]["runtime_env"]["env_vars"]
        if expect_mps:
            assert runtime_env_vars["CUDA_VISIBLE_DEVICES"] == "GPU-aaa"
            assert (
                runtime_env_vars["CUDA_MPS_PIPE_DIRECTORY"] == session["pipe_directory"]
            )
            assert runtime_env_vars["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "75"
            assert (
                runtime_env_vars["CUDA_MPS_LOG_DIRECTORY"] == session["log_directory"]
            )
        else:
            assert (
                runtime_env_vars.get("CUDA_MPS_PIPE_DIRECTORY")
                != session["pipe_directory"]
            )
            assert runtime_env_vars.get("CUDA_VISIBLE_DEVICES") != "GPU-aaa"


@pytest.mark.parametrize(
    "error_kind,expected_log",
    [
        ("timeout", "MPS daemon shutdown timed out"),
        ("called_process_error", "MPS daemon shutdown failed"),
        ("os_error", "MPS daemon shutdown failed"),
    ],
)
@pytest.mark.parametrize("training_fails", [False, True])
def test_session_shutdown_errors_preserve_primary_and_cleanup(
    fake_mps, monkeypatch, caplog, error_kind, expected_log, training_fails
):
    run = subprocess.run

    def run_with_shutdown_error(command, **kwargs):
        if command == ["nvidia-cuda-mps-control"] and kwargs.get("input") == "quit\n":
            if error_kind == "timeout":
                raise subprocess.TimeoutExpired(command, kwargs["timeout"])
            if error_kind == "called_process_error":
                raise subprocess.CalledProcessError(
                    1, command, stderr="Cannot find MPS control daemon process"
                )
            raise OSError("broken pipe")
        return run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", run_with_shutdown_error)
    outcome = (
        pytest.raises(RuntimeError, match="training failed")
        if training_fails
        else nullcontext()
    )
    with outcome:
        with mps_session(
            fake_mps, group_caps={"Env": 80, "Rollout": 100}
        ) as environment:
            pipes = Path(json.loads(environment[SESSION_ENV])["pipe_directory"])
            if training_fails:
                raise RuntimeError("training failed")
    assert expected_log in caplog.text
    assert not pipes.parent.exists()


@pytest.mark.parametrize("runner_fails", [False, True])
def test_run_mps_uses_runner_cls_and_teardown_order(monkeypatch, runner_fails):
    events = []

    class _FakeHandle:
        def __init__(self, label, fail=False):
            self._label = label
            self._fail = fail

        def wait(self):
            events.append(self._label)
            if self._fail:
                raise RuntimeError(f"{self._label} failed")

    class _FakeGroup:
        def __init__(self, name, fail_stop=False):
            self._name = name
            self._fail_stop = fail_stop

        def verify_mps_client(self):
            return _FakeHandle(f"verify:{self._name}")

        def stop(self):
            return _FakeHandle(f"stop:{self._name}", fail=self._fail_stop)

    class _CustomRunner:
        def __init__(self, **kwargs):
            events.append(("init_cls", sorted(kwargs.keys())))

        def init_workers(self):
            events.append("init_workers")

        def run(self):
            events.append("run")
            if runner_fails:
                raise RuntimeError("runner boom")

    class _FakeCluster:
        def stop_distributed_log_collector(self):
            events.append("stop_log_collector")

    fake_ray = SimpleNamespace(
        is_initialized=lambda: True,
        shutdown=lambda: events.append("ray_shutdown"),
    )
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    monkeypatch.setenv(SESSION_ENV, "{}")

    cfg = OmegaConf.create({"mps": {"enabled": False, "managed": True}})
    runner_kwargs = {
        "cfg": cfg,
        "actor": _FakeGroup("actor"),
        "rollout": _FakeGroup("rollout"),
        "env": _FakeGroup("env"),
        "reward": None,
        "session_server": "srv",
        "session_router": "rtr",
    }
    aux_groups = (
        _FakeGroup("reward", fail_stop=True),
        _FakeGroup("router"),
        None,
    )

    outcome = (
        pytest.raises(RuntimeError, match="runner boom")
        if runner_fails
        else nullcontext()
    )
    with outcome:
        run_mps(
            cfg=cfg,
            cluster=_FakeCluster(),
            runner_cls=_CustomRunner,
            runner_kwargs=runner_kwargs,
            aux_groups=aux_groups,
        )

    assert events == [
        (
            "init_cls",
            [
                "actor",
                "cfg",
                "env",
                "reward",
                "rollout",
                "session_router",
                "session_server",
            ],
        ),
        "init_workers",
        "verify:rollout",
        "verify:env",
        "run",
        "stop:reward",
        "stop:router",
        "stop_log_collector",
        "ray_shutdown",
    ]


def test_validate_tuning_rejects_unsupported_modes_and_bounds(config):
    # Unsupported runners / feature models / in-process rollout backends rejected in auto mode, allowed in fixed mode
    for field, value, pattern in [
        ("algorithm.loss_type", "embodied_art", "embodied_art"),
        ("algorithm.loss_type", "embodied_refl", "embodied_refl"),
        ("algorithm.loss_type", "supermimic", "supermimic"),
        ("algorithm.loss_type", "prefix_off_policy", "prefix_off_policy"),
        ("algorithm.loss_type", "rlt_ac", "rlt_ac"),
        ("algorithm.loss_type", "rlt_td3", "rlt_td3"),
        (
            "rollout.prefix_feature_model",
            {"model_path": "/tmp/prefix"},
            "prefix_feature_model",
        ),
        ("rollout.rlt_feature_model", {"model_path": "/tmp/rlt"}, "rlt_feature_model"),
        ("rollout.rollout_backend", "phyai", "huggingface"),
    ]:
        bad = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
        OmegaConf.update(bad, field, value, merge=False)
        with pytest.raises(ValueError, match=pattern):
            validate_tuning(bad)
        bad.mps.rollout_percentage = 85
        caps, settings = validate_tuning(bad)
        assert caps == {"env": 100, "rollout": 85}
        assert settings is None

    # Subprocess rollout backend (sglang) is rejected in both auto and fixed modes
    sglang_cfg = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
    sglang_cfg.rollout.rollout_backend = "sglang"
    with pytest.raises(ValueError, match="sglang"):
        validate_tuning(sglang_cfg)
    sglang_cfg.mps.rollout_percentage = 85
    with pytest.raises(ValueError, match="sglang"):
        validate_tuning(sglang_cfg)

    # only_eval is rejected without recommending fixed quotas
    eval_cfg = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
    eval_cfg.runner.only_eval = True
    with pytest.raises(ValueError, match="only_eval") as exc_info:
        validate_tuning(eval_cfg)
    assert "fixed" not in str(exc_info.value).lower()

    # Invalid fixed percentages
    for bad_pct in (0, 101, -5, True, "80"):
        bad = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
        bad.mps.env_percentage = bad_pct
        with pytest.raises(ValueError, match="mps.env_percentage"):
            validate_tuning(bad)

    # Missing / empty group_name rejected in both auto and fixed modes
    for side in ("env", "rollout"):
        for bad_name in (None, "", "   "):
            bad = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
            bad[side].group_name = bad_name
            with pytest.raises(ValueError, match="non-empty env.group_name"):
                validate_tuning(bad)
            bad.mps.rollout_percentage = 85
            with pytest.raises(ValueError, match="non-empty env.group_name"):
                validate_tuning(bad)

    # Heterogeneous env.train.envs rejected in auto mode, allowed in fixed mode
    het = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
    het.env.train.envs = [{"name": "maniskill"}, {"name": "libero"}]
    with pytest.raises(ValueError, match="single-env"):
        validate_tuning(het)
    het.mps.rollout_percentage = 85
    caps, settings = validate_tuning(het)
    assert caps == {"env": 100, "rollout": 85}
    assert settings is None

    # Invalid auto_tuning parameters (including min_percentage=100 and non-finite timeout)
    for key, bad_val in (
        ("min_percentage", 0),
        ("min_percentage", 100),
        ("max_trials", 0),
        ("measure_windows", 0),
        ("warmup_windows", -1),
        ("trial_timeout_s", 0),
        ("trial_timeout_s", float("nan")),
        ("trial_timeout_s", float("inf")),
        ("trial_timeout_s", float("-inf")),
    ):
        bad = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
        bad.mps.auto_tuning[key] = bad_val
        with pytest.raises(ValueError, match=f"mps.auto_tuning.{key}"):
            validate_tuning(bad)


@pytest.fixture
def fake_cuda(fake_mps, monkeypatch):
    """Load a fake vendor library in probe subprocesses; keep the RLinf probe real."""
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("The fake CUDA driver requires a C compiler")
    source = fake_mps / "cuda.c"
    source.write_text(r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
int cuInit(unsigned flags) { return 0; }
int cuDeviceGetCount(int *count) {
    char *vis = getenv("CUDA_VISIBLE_DEVICES");
    if (vis != NULL) {
        if (vis[0] == '\0') {
            return 100;
        }
        int n = 1;
        for (char *p = vis; *p; ++p) {
            if (*p == ',') n++;
        }
        *count = n;
        return 0;
    }
    *count = 2;
    return 0;
}
int cuDeviceGet(int *device, int ordinal) { *device = ordinal; return 0; }
int cuDeviceGetName(char *name, int size, int device) {
    snprintf(name, size, "Fake GPU"); return 0;
}
int cuDeviceGetAttribute(int *value, int attr, int device) {
    char *quota = getenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE");
    *value = attr == 16 ? (quota ? (108 * atoi(quota) / 200) * 2 : 108) : (attr == 75 ? 8 : 0);
    return 0;
}
int cuCtxCreate_v2(void **context, unsigned flags, int device) {
    char path[4096];
    char *pipe_dir = getenv("CUDA_MPS_PIPE_DIRECTORY");
    if (pipe_dir) {
        snprintf(path, sizeof(path), "%s/client", pipe_dir);
        FILE *file = fopen(path, "w");
        if (file) { fprintf(file, "%d", getpid()); fclose(file); }
    }
    *context = (void *)1; return 0;
}
int cuCtxDestroy_v2(void *context) {
    char *pipe_dir = getenv("CUDA_MPS_PIPE_DIRECTORY");
    if (pipe_dir) {
        char path[4096];
        snprintf(path, sizeof(path), "%s/client", pipe_dir);
        unlink(path);
    }
    return 0;
}
""")
    subprocess.run(
        [
            compiler,
            "-shared",
            "-fPIC",
            str(source),
            "-o",
            str(fake_mps / "libcuda.so.1"),
        ],
        check=True,
    )
    monkeypatch.setenv(
        "LD_LIBRARY_PATH", f"{fake_mps}:{os.environ.get('LD_LIBRARY_PATH', '')}"
    )


@pytest.mark.parametrize("visible", ["", "1", "0,1"])
def test_discover_resources_ignores_cuda_visible_devices(
    fake_mps, fake_cuda, monkeypatch, visible
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    resources = discover_resources(fake_mps / f"probe-{visible or 'empty'}", 95)
    assert len(resources["devices"]) == 2
    assert resources["physical_sms"] == 108
    assert resources["sm_by_percentage"][100] == 108


@pytest.mark.parametrize(
    "mode",
    [
        "auto",
        "native",
        "fixed_env",
        "fixed_rollout",
        "signal",
        "trial_failure",
    ],
)
def test_launcher_process_flow(config, fake_mps, fake_cuda, monkeypatch, mode):
    """Exercise orchestration with real subprocesses and a deterministic workload."""
    monkeypatch.setenv("FAKE_TRAINING_MODE", mode)
    inherited_pipe = fake_mps / "inherited-pipes"
    inherited_pipe.mkdir()
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", str(inherited_pipe))
    monkeypatch.setenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "40")
    if mode.startswith("fixed_"):
        config.mps[f"{mode.removeprefix('fixed_')}_percentage"] = 80
    if mode == "signal":
        config.mps.env_percentage = 100
    original = OmegaConf.to_container(config, resolve=True)
    previous = dict(os.environ)
    script = fake_mps / "training.py"
    script.write_text(r"""
import json, os, signal, sys
from pathlib import Path
from omegaconf import OmegaConf
args = sys.argv
cfg = OmegaConf.load(Path(args[args.index("--config-path") + 1]) / (args[args.index("--config-name") + 1] + ".yaml"))
session = json.loads(os.environ.get("RLINF_MPS_SESSION", "null"))
mode = os.environ["FAKE_TRAINING_MODE"]
assert os.environ.get("RAY_ADDRESS") == "local"
assert "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE" not in os.environ
assert cfg.env.train.video_base_dir == str(Path(cfg.runner.logger.log_path) / "video/train")
assert not OmegaConf.is_interpolation(cfg.env.train, "video_base_dir")
if cfg.mps.get("trial", False):
    if mode == "trial_failure" and session:
        sys.exit(9)
    full = cfg.env.train.max_steps_per_rollout_epoch == 20
    quota = session["groups"]["Rollout"] if session else 100
    window = 10 + (quota - (99 if full else 97)) ** 2 / 100 if session else (9 if mode == "native" else 11)
    result = {"window_s": window, "service_s": {"rollout": 2, "env": 5}}
    (Path(cfg.runner.logger.log_path) / "measurement.json").write_text(json.dumps(result))
else:
    assert not cfg.mps.enabled
    assert cfg.mps.managed is (session is not None)
    Path(__file__).with_suffix(".json").write_text(json.dumps({"session": session, "pipe": os.environ["CUDA_MPS_PIPE_DIRECTORY"], "config": OmegaConf.to_container(cfg)}))
    if mode == "signal":
        os.kill(os.getpid(), signal.SIGTERM)
    sys.exit(7)
""")
    if mode == "trial_failure":
        with pytest.raises(RuntimeError, match="exited 9.*run.log"):
            launch_config(config, script)
        assert not script.with_suffix(".json").exists()
    else:
        assert launch_config(config, script) == (143 if mode == "signal" else 7)
        formal = json.loads(script.with_suffix(".json").read_text())
        expected = {
            "auto": {"Env": 100, "Rollout": 99},
            "fixed_env": {"Env": 80, "Rollout": 100},
            "fixed_rollout": {"Env": 100, "Rollout": 80},
            "signal": {"Env": 100, "Rollout": 100},
        }.get(mode)
        assert (formal["session"]["groups"] if formal["session"] else None) == expected
        assert not Path(formal["pipe"]).exists()
        assert formal["config"]["env"] == original["env"]
        assert formal["config"]["actor"] == original["actor"]
    assert dict(os.environ) == previous
    assert OmegaConf.to_container(config, resolve=True) == original
    root = Path(config.runner.logger.log_path) / "mps_tuning"
    trials = sorted(root.glob("*/input.yaml"))
    if mode in ("auto", "native", "trial_failure"):
        assert "-native-" in trials[0].parent.name
        assert "-search-" in trials[1].parent.name
        for path in trials:
            trial = OmegaConf.load(path)
            assert trial.actor.global_batch_size == 16
            assert trial.env.train.total_num_envs == 16
            assert trial.rollout.pipeline_stage_num == 2
            assert trial.env.train.max_steps_per_rollout_epoch == (
                20 if "-validation-" in path.parent.name else 5
            )
    if mode == "auto":
        assert (root / "resource_probe/resources.json").exists()
        validation = list(root.glob("*-validation-*/measurement.json"))
        assert len(validation) == 4
        assert len(list(root.glob("*/measurement.json"))) == 9
    else:
        assert len(trials) == (2 if mode in ("native", "trial_failure") else 0)
        assert not (root / "resource_probe").exists()
    commands = fake_mps / "commands.log"
    if commands.exists():
        records = [line.split() for line in commands.read_text().splitlines()]
        started = [path for path, *command in records if command == ["-d"]]
        stopped = [path for path, *command in records if command == ["quit"]]
        assert started == stopped
        assert all(not Path(path).exists() for path in started)


def test_short_mps_pipe_directories_with_long_paths(
    fake_mps, fake_cuda, monkeypatch, tmp_path
):
    """Keep CUDA_MPS_PIPE_DIRECTORY under Linux's 108-byte sun_path limit."""
    long_log_dir = tmp_path / ("a" * 60) / ("b" * 60) / "mps_tuning" / "resource_probe"
    long_log_dir.mkdir(parents=True)
    long_tmp = tmp_path / ("t" * 60) / ("u" * 60)
    long_tmp.mkdir(parents=True)
    assert len(str(long_log_dir)) > 120
    assert len(str(long_tmp)) > 120

    monkeypatch.setenv("TMPDIR", str(long_tmp))
    monkeypatch.setattr("tempfile.tempdir", None)

    disabled_env = disabled_mps_environment(long_log_dir)
    disabled_pipe = disabled_env["CUDA_MPS_PIPE_DIRECTORY"]
    assert len(os.fsencode(disabled_pipe)) <= 90
    assert disabled_pipe.startswith("/tmp/rlinf-mps-disabled-")
    assert not Path(disabled_pipe).exists()

    with mps_session(long_log_dir, group_caps={"Env": 80}) as environment:
        session = json.loads(environment[SESSION_ENV])
        pipes = Path(session["pipe_directory"])
        assert len(os.fsencode(str(pipes))) <= 90
        assert str(pipes).startswith("/tmp/rlinf-mps-")
        assert pipes.is_dir()
    assert not pipes.parent.exists()

    resources = discover_resources(long_log_dir, 95)
    assert len(resources["devices"]) == 2
    assert resources["physical_sms"] == 108


@pytest.mark.parametrize("tracking", ["client_list", "env_pipe"])
@pytest.mark.parametrize("ignore_sigterm", [False, True])
def test_mps_daemon_drains_lingering_clients(
    fake_mps, monkeypatch, caplog, tracking, ignore_sigterm
):
    """Terminate lingering private MPS clients before quit via SIGTERM/SIGKILL."""
    import rlinf.scheduler.hardware.accelerators.mps as mps_mod

    monkeypatch.setattr(mps_mod, "_CLIENT_SHUTDOWN_GRACE_S", 0.05)
    monkeypatch.setattr(mps_mod, "_CLIENT_SHUTDOWN_TERM_S", 0.30)
    monkeypatch.setattr(mps_mod, "_CLIENT_SHUTDOWN_KILL_S", 0.30)
    monkeypatch.setattr(mps_mod, "_CLIENT_POLL_INTERVAL_S", 0.02)

    child_code = (
        "import signal, time; "
        + ("signal.signal(signal.SIGTERM, signal.SIG_IGN); " if ignore_sigterm else "")
        + "print('ready', flush=True); time.sleep(60)"
    )
    proc = None
    try:
        with mps_session(fake_mps, group_caps={"Env": 80}) as environment:
            pipes = Path(json.loads(environment[SESSION_ENV])["pipe_directory"])
            child_env = dict(os.environ)
            if tracking == "env_pipe":
                child_env["CUDA_MPS_PIPE_DIRECTORY"] = str(pipes)
            proc = subprocess.Popen(
                [sys.executable, "-c", child_code],
                stdout=subprocess.PIPE,
                env=child_env,
                text=True,
            )
            assert proc.stdout.readline().strip() == "ready"
            if tracking == "client_list":
                (pipes / "client").write_text(str(proc.pid))
        rc = proc.wait(timeout=5)
        expected_sig = signal.SIGKILL if ignore_sigterm else signal.SIGTERM
        assert rc == -expected_sig
        assert "sending SIGTERM" in caplog.text
        if ignore_sigterm:
            assert "sending SIGKILL" in caplog.text
        else:
            assert "sending SIGKILL" not in caplog.text
        assert not pipes.parent.exists()
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()


def test_launcher_reuses_existing_mps_tuning_directory(
    config, fake_mps, fake_cuda, monkeypatch
):
    """Clear stale mps_tuning directories while preserving outer log_dir files."""
    log_dir = Path(config.runner.logger.log_path)
    stale_trial = log_dir / "mps_tuning" / "01-native-rollout100-env100"
    stale_trial.mkdir(parents=True)
    (stale_trial / "stale.txt").write_text("old")
    outer_log = log_dir / "run_embodiment.log"
    outer_log.write_text("outer-log")

    script = fake_mps / "training_reuse.py"
    script.write_text(r"""
import json, os, sys
from pathlib import Path
from omegaconf import OmegaConf
args = sys.argv
cfg = OmegaConf.load(Path(args[args.index("--config-path") + 1]) / (args[args.index("--config-name") + 1] + ".yaml"))
if cfg.mps.get("trial", False):
    session = json.loads(os.environ.get("RLINF_MPS_SESSION", "null"))
    window = 11 if session else 9
    (Path(cfg.runner.logger.log_path) / "measurement.json").write_text(
        json.dumps({"window_s": window, "service_s": {"rollout": 2, "env": 5}})
    )
else:
    sys.exit(0)
""")
    assert launch_config(config, script) == 0
    assert not (stale_trial / "stale.txt").exists()
    assert (stale_trial / "measurement.json").exists()
    assert outer_log.read_text() == "outer-log"


@pytest.mark.parametrize(
    "levels,optimum",
    [
        ([80, 84, 88, 92, 96, 98, 100], 96),
        ([88, 89, 91, 93, 95, 97, 99, 100], 89),
        ([88, 89, 91, 93, 95, 97, 99, 100], 99),
    ],
)
def test_search_steps_by_level_index_across_non_uniform_gaps(levels, optimum):
    """Index-based stepping climbs across non-uniform gaps and 1%-spaced levels."""
    calls = []

    def measure(caps):
        quota = caps["rollout"]
        calls.append(quota)
        return {
            "window_s": 10 + (quota - optimum) ** 2,
            "service_s": {"rollout": 2, "env": 5},
        }

    search = search_pair(
        measure,
        mps_baseline=measure({"rollout": 100, "env": 100}),
        min_percentage=levels[0],
        max_trials=24,
        levels=levels,
    )
    assert search["best"]["caps"]["rollout"] == optimum
    assert len(calls) == len(set(calls))


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_launch_config_graceful_cleanup_on_signals(config, fake_mps, tmp_path, sig):
    """SIGINT and SIGTERM let formal training run SIGTERM cleanup and quit MPS."""
    config.mps.env_percentage = 100
    config.mps.rollout_percentage = 80
    cfg_path = tmp_path / "launch_cfg.yaml"
    OmegaConf.save(config, cfg_path)

    state_file = tmp_path / "child_state.json"
    cleanup_file = tmp_path / "child_cleanup.txt"
    child_script = tmp_path / "formal_child.py"
    child_script.write_text(
        f"""
import json, os, signal, sys, time
from pathlib import Path

def _on_term(_signum, _frame):
    Path({str(cleanup_file)!r}).write_text("cleaned")
    sys.exit(0)

signal.signal(signal.SIGTERM, _on_term)
session = json.loads(os.environ["RLINF_MPS_SESSION"])
Path({str(state_file)!r}).write_text(
    json.dumps({{"pid": os.getpid(), "pipe": session["pipe_directory"]}})
)
while True:
    time.sleep(0.05)
"""
    )

    launcher_code = (
        "from pathlib import Path; from omegaconf import OmegaConf; "
        "from toolkits.auto_mps_tuning.tuning import launch_config; "
        f"raise SystemExit(launch_config(OmegaConf.load({str(cfg_path)!r}), Path({str(child_script)!r})))"
    )
    launcher = subprocess.Popen(
        [sys.executable, "-c", launcher_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        import time

        deadline = time.monotonic() + 15
        while not state_file.exists():
            assert launcher.poll() is None, (
                f"Launcher exited early ({launcher.returncode}): {launcher.stderr.read()}"
            )
            assert time.monotonic() < deadline, "Timed out waiting for child startup"
            time.sleep(0.05)

        state = json.loads(state_file.read_text())
        child_pid = state["pid"]
        pipes = Path(state["pipe"])
        assert pipes.is_dir()

        os.kill(launcher.pid, sig)
        returncode = launcher.wait(timeout=15)
        if sig == signal.SIGTERM:
            assert returncode == 128 + signal.SIGTERM
        else:
            assert returncode != 0

        assert cleanup_file.exists(), "Child did not run SIGTERM cleanup handler"
        assert not pipes.parent.exists(), "MPS pipe_root was not cleaned up"
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)

        commands = [
            line.split()
            for line in (fake_mps / "commands.log").read_text().splitlines()
        ]
        assert any(cmd == ["quit"] and path == str(pipes) for path, *cmd in commands)
    finally:
        if launcher.poll() is None:
            launcher.kill()
            launcher.wait()


def test_run_mps_runs_teardown_on_sigterm(monkeypatch):
    """SIGTERM inside run_mps triggers aux/log-collector/ray teardown."""
    events = []

    class _FakeHandle:
        def __init__(self, label):
            self._label = label

        def wait(self):
            events.append(self._label)

    class _FakeGroup:
        def __init__(self, name):
            self._name = name

        def stop(self):
            return _FakeHandle(f"stop:{self._name}")

    class _TermRunner:
        def __init__(self, **_kwargs):
            pass

        def init_workers(self):
            events.append("init_workers")

        def run(self):
            events.append("run")
            os.kill(os.getpid(), signal.SIGTERM)

    class _FakeCluster:
        def stop_distributed_log_collector(self):
            events.append("stop_log_collector")

    monkeypatch.setitem(
        sys.modules,
        "ray",
        SimpleNamespace(
            is_initialized=lambda: True,
            shutdown=lambda: events.append("ray_shutdown"),
        ),
    )
    monkeypatch.delenv(SESSION_ENV, raising=False)
    previous_handler = signal.getsignal(signal.SIGTERM)
    cfg = OmegaConf.create({"mps": {"enabled": False, "managed": True}})
    with pytest.raises(SystemExit) as exc_info:
        run_mps(
            cfg=cfg,
            cluster=_FakeCluster(),
            runner_cls=_TermRunner,
            runner_kwargs={
                "cfg": cfg,
                "actor": _FakeGroup("actor"),
                "rollout": _FakeGroup("rollout"),
                "env": _FakeGroup("env"),
                "reward": None,
            },
            aux_groups=(_FakeGroup("reward"),),
        )
    assert exc_info.value.code == 128 + signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) == previous_handler
    assert events == [
        "init_workers",
        "run",
        "stop:reward",
        "stop_log_collector",
        "ray_shutdown",
    ]
