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

"""Unit and Ray contract tests for managed NVIDIA MPS runtime and auto-tuning."""

import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml
from omegaconf import OmegaConf

from rlinf.config import resolve_mps_config, validate_cfg
from rlinf.scheduler.cluster.cluster import Cluster
from rlinf.scheduler.cluster.config import (
    ClusterConfig,
    MPSConfig,
)
from rlinf.scheduler.hardware.accelerators import nvidia_mps
from rlinf.scheduler.hardware.accelerators.accelerator import (
    AcceleratorType,
    AcceleratorUtil,
)
from rlinf.scheduler.hardware.accelerators.nvidia_gpu import NvidiaGPUManager
from rlinf.scheduler.hardware.accelerators.nvidia_mps import (
    MPS_SESSION_ENV,
    NvidiaMPSRuntime,
    check_mps_prerequisites,
    parse_placement_gpus,
)
from rlinf.scheduler.worker.worker import Worker
from toolkits.auto_mps_tuning import tuning

REPO_ROOT = Path(__file__).resolve().parents[2]


def _base_cfg(**overrides):
    cfg = {
        "cluster": {"num_nodes": 1, "component_placement": {"actor,env,rollout": "0"}},
        "runner": {
            "logger": {"log_path": "/tmp/rlinf-test-mps"},
            "use_training_pipeline": False,
            "only_eval": False,
        },
        "algorithm": {"loss_type": "actor_critic"},
        "env": {
            "group_name": "EnvGroup",
            "train": {"max_steps_per_rollout_epoch": 20, "total_num_envs": 32},
        },
        "rollout": {
            "group_name": "RolloutGroup",
            "rollout_backend": "huggingface",
            "pipeline_stage_num": 2,
        },
        "actor": {"group_name": "ActorGroup", "model": {"num_action_chunks": 2}},
        "reward": {"use_reward_model": False},
    }
    base = OmegaConf.create(cfg)
    return OmegaConf.merge(base, OmegaConf.create(overrides)) if overrides else base


def test_search_and_validation():
    """Verify SM level deduplication, coarse/fine search, and validation reuse."""
    assert tuning.quota_levels({20: 20, 30: 20, 50: 50, 90: 100, 100: 100}) == [
        20,
        50,
        100,
    ]
    with pytest.raises(ValueError):
        tuning.quota_levels({20: 40, 30: 20})

    latencies = {100: 10.0, 80: 9.0, 60: 8.5, 40: 7.5, 20: 8.8, 10: 9.5}
    fake_measure = lambda caps: {  # noqa: E731
        "window_s": latencies[caps["rollout"]],
        "service_s": {"env": 5.0, "rollout": 3.0},
    }
    levels = [10, 20, 40, 60, 80, 100]
    search = tuning.search_pair(
        fake_measure,
        mps_baseline={"window_s": 10.0, "service_s": {"env": 5.0, "rollout": 3.0}},
        min_percentage=10,
        max_trials=6,
        levels=levels,
    )
    assert search["target"] == "rollout"
    assert search["best"]["caps"] == {"env": 100, "rollout": 40}

    reused_calls, fresh_calls = [], []
    reused = tuning.validate_pair(
        lambda caps: reused_calls.append(caps) or fake_measure(caps),
        search,
        levels=levels,
        reuse_search=True,
    )
    assert reused["selected_caps"] == {"env": 100, "rollout": 40}
    assert reused["relative_window_gain"] == pytest.approx(0.25)
    assert reused_calls == []

    tuning.validate_pair(
        lambda caps: fresh_calls.append(caps) or fake_measure(caps),
        search,
        levels=levels,
        reuse_search=False,
    )
    assert {c["rollout"] for c in fresh_calls} == {20, 40, 60, 100}

    slower = tuning.validate_pair(
        lambda caps: {
            "window_s": 8.0 if caps["rollout"] == 100 else 9.0,
            "service_s": {"env": 5.0, "rollout": 3.0},
        },
        search,
        levels=levels,
    )
    assert slower["selected_caps"] == {"env": 100, "rollout": 100}


def test_resolve_mps_config_and_public_yamls(monkeypatch):
    """Verify single-entry resolve_mps_config, enabled defaults, and public YAMLs."""
    monkeypatch.setattr(
        AcceleratorUtil,
        "get_accelerator_type",
        staticmethod(lambda: AcceleratorType.NV_GPU),
    )

    # Omitted, false, empty mapping, and missing enabled all default to disabled (None).
    for disabled in (
        {},
        {"cluster": {"mps": {}}},
        {"cluster": {"mps": {"enabled": False}}},
        {"cluster": {"mps": {"enabled": None}}},
        {"cluster": {"mps": {"worker_groups": {"EnvGroup": 100}}}},
    ):
        assert resolve_mps_config(_base_cfg(**disabled)) is None
        assert ClusterConfig.from_dict_cfg(_base_cfg(**disabled).cluster).mps is None

    # Mapping with null -> 100 and GPU scoping excluding unselected actor GPU 1.
    cfg = _base_cfg(
        cluster={
            "component_placement": {"env,rollout": "0", "actor": "1"},
            "mps": {
                "enabled": True,
                "worker_groups": {"EnvGroup": None, "RolloutGroup": 89},
            },
        }
    )
    resolved = resolve_mps_config(cfg)
    assert resolved.log_dir == Path("/tmp/rlinf-test-mps/mps").resolve()
    assert resolved.worker_groups == {"EnvGroup": 100, "RolloutGroup": 89}
    assert resolved.gpu_indices == (0,)

    # Nested settings must be parsed exactly once, even when profiling is disabled.
    for enabled in (True, False):
        cfg.cluster.profiling = {
            "backend": "nsight",
            "enabled": enabled,
            "worker_groups": ["EnvGroup"],
        }
        cfg.cluster.node_groups = [{"label": "train", "node_ranks": "0"}]
        resolved = ClusterConfig.from_dict_cfg(
            {**cfg.cluster, "mps": resolve_mps_config(cfg)}
        )
        assert resolved.profiling.enabled is enabled
        assert resolved.node_groups[0].node_ranks == [0]
        assert resolved.mps.gpu_indices == (0,)

    # List form defaults to 100; group_name == "actor" still maps via env's placement.
    alias_cfg = _base_cfg(
        env={"group_name": "actor"},
        actor={"group_name": "ActorGroup"},
        cluster={
            "component_placement": {"env,rollout": "0", "actor": "1"},
            "mps": {"enabled": True, "worker_groups": ["actor", "RolloutGroup"]},
        },
    )
    assert resolve_mps_config(alias_cfg).gpu_indices == (0,)

    for bad in (
        {"cluster": {"mps": {"bogus": 1}}},
        {
            "cluster": {
                "mps": {
                    "enabled": True,
                    "worker_groups": ["EnvGroup"],
                    "gpu_indices": [0],
                }
            }
        },
        {
            "cluster": {
                "mps": {"enabled": True, "worker_groups": {"${env.group_name}": 100}}
            }
        },
        {"cluster": {"mps": {"enabled": True, "worker_groups": ["env", "rollout"]}}},
        {
            "env": {"group_name": "Sim"},
            "cluster": {"mps": {"enabled": True, "worker_groups": ["EnvGroup"]}},
        },
        {
            "cluster": {
                "num_nodes": 2,
                "mps": {"enabled": True, "worker_groups": ["EnvGroup"]},
            }
        },
        {
            "rollout": {"rollout_backend": "sglang"},
            "cluster": {"mps": {"enabled": True, "worker_groups": ["RolloutGroup"]}},
        },
    ):
        with pytest.raises(ValueError):
            resolve_mps_config(_base_cfg(**bad))

    for rel_path, expected in (
        (
            "examples/embodiment/config/maniskill_ppo_mlp_mps.yaml",
            {"EnvGroup": 100, "RolloutGroup": 100},
        ),
        (
            "examples/embodiment/config/maniskill_ppo_openpi_pi05_mps.yaml",
            {"EnvGroup": 100, "RolloutGroup": 89},
        ),
        (
            "tests/e2e_tests/embodied/maniskill_ppo_mlp_mps.yaml",
            {"EnvGroup": 100, "RolloutGroup": 100},
        ),
    ):
        raw = OmegaConf.load(REPO_ROOT / rel_path)
        assert resolve_mps_config(raw).worker_groups == expected

    # Direct ClusterConfig.from_dict_cfg rejects group names absent from component_placement.
    mlp_raw = OmegaConf.load(
        REPO_ROOT / "examples/embodiment/config/maniskill_ppo_mlp_mps.yaml"
    )
    with pytest.raises(ValueError, match="validate_cfg"):
        ClusterConfig.from_dict_cfg(mlp_raw.cluster)

    monkeypatch.setattr(
        AcceleratorUtil,
        "get_accelerator_type",
        staticmethod(lambda: AcceleratorType.NO_ACCEL),
    )
    with pytest.raises(RuntimeError, match="NVIDIA GPUs"):
        resolve_mps_config(alias_cfg)

    assert parse_placement_gpus("0-1:0-1") == (0, 1)
    assert parse_placement_gpus("all") is None
    assert parse_placement_gpus({"node_group": "node", "placement": "0"}) == ()


def test_nvidia_mps_runtime_and_worker_hooks(monkeypatch, tmp_path):
    """Verify NvidiaMPSRuntime lifecycle, UUID mapping, and WorkerMeta verifier hooks."""
    monkeypatch.setattr(
        AcceleratorUtil,
        "get_accelerator_type",
        staticmethod(lambda: AcceleratorType.NV_GPU),
    )
    assert (
        NvidiaGPUManager.create_cluster_runtime(
            ClusterConfig(num_nodes=1, component_placement={"env,rollout": "0"})
        )
        is None
    )

    commands = []
    monkeypatch.setattr(
        nvidia_mps, "check_mps_prerequisites", lambda _: {"0": "GPU-UUID-0"}
    )
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        nvidia_mps, "mps_control", lambda env, cmd: commands.append(cmd) or ""
    )

    runtime = NvidiaGPUManager.create_cluster_runtime(
        ClusterConfig(
            num_nodes=1,
            component_placement={"env,rollout": "0"},
            mps=MPSConfig(
                worker_groups={"EnvGroup": 100, "RolloutGroup": 80},
                gpu_indices=(0,),
                log_dir=tmp_path / "mps_logs",
            ),
        )
    )
    assert isinstance(runtime, NvidiaMPSRuntime)
    monkeypatch.setenv("RAY_ADDRESS", "auto")
    monkeypatch.delenv(MPS_SESSION_ENV, raising=False)

    def shutdown_workers():
        commands.append("ray shutdown")
        signal.signal(signal.SIGTERM, signal.SIG_DFL)

    runtime.start(shutdown_workers)
    runtime.on_ray_initialized(lambda: commands.append("stop logs"))
    try:
        assert os.environ["RAY_ADDRESS"] == "local"
        assert MPS_SESSION_ENV not in os.environ
        assert (
            runtime.worker_env({"GROUP_NAME": "ActorGroup", "VISIBLE_DEVICES": "0"})
            == {}
        )
        with pytest.raises(ValueError, match="outside the active session"):
            runtime.worker_env({"GROUP_NAME": "EnvGroup", "VISIBLE_DEVICES": "1"})
        rollout_env = runtime.worker_env(
            {"GROUP_NAME": "RolloutGroup", "VISIBLE_DEVICES": "0"}
        )
        assert rollout_env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "80"
        assert rollout_env["CUDA_VISIBLE_DEVICES"] == "GPU-UUID-0"

        monkeypatch.setenv(MPS_SESSION_ENV, rollout_env[MPS_SESSION_ENV])
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-UUID-0")
        assert NvidiaGPUManager.get_visible_devices() == [0]
        assert NvidiaGPUManager.get_init_verifier() is nvidia_mps.verify_mps_process

        real_pid = os.getpid()
        monkeypatch.setattr(os, "getpid", lambda: real_pid + 999)
        runtime.close()
        assert "quit" not in commands
        monkeypatch.setattr(os, "getpid", lambda: real_pid)
    finally:
        runtime.close()
    runtime.close()
    assert commands.count("quit") == 1
    assert (
        commands.index("stop logs")
        < commands.index("ray shutdown")
        < commands.index("quit")
    )
    assert not Path(rollout_env["CUDA_MPS_PIPE_DIRECTORY"]).exists()
    assert os.environ.get("RAY_ADDRESS") == "auto"

    # Even a failed start_server must release the daemon and temporary pipe.
    commands.clear()

    def fail_start(env, cmd):
        commands.append(cmd)
        if cmd.startswith("start_server"):
            raise subprocess.CalledProcessError(1, cmd)
        return ""

    monkeypatch.setattr(nvidia_mps, "mps_control", fail_start)
    with pytest.raises(subprocess.CalledProcessError):
        with nvidia_mps.mps_daemon(tmp_path, {"0": "GPU-UUID-0"}):
            pytest.fail("failed MPS server should not yield a session")
    assert commands[-1] == "quit"

    class BaseW(Worker):
        def init_worker(self):
            return "base"

    class ChildW(BaseW):
        def init_worker(self):
            return super().init_worker() + "+child"

    class AsyncW(Worker):
        async def init_worker(self):
            await asyncio.sleep(0.01)
            return "async"

    class SpyW(Worker):
        def ping(self):
            return "pong"

        @property
        def _init_verifier(self):
            raise AssertionError("non-init method must not read _init_verifier")

    partial = object.__new__(ChildW)
    assert partial.init_worker() == "base+child"
    calls = []
    partial._init_verifier = lambda: calls.append("ok")
    assert partial.init_worker() == "base+child"
    assert calls == ["ok"]

    async_w = object.__new__(AsyncW)
    async_calls = []
    async_w._init_verifier = lambda: async_calls.append("ok")

    async def _run_concurrent():
        return await asyncio.gather(async_w.init_worker(), async_w.init_worker())

    assert asyncio.run(_run_concurrent()) == ["async", "async"]
    assert len(async_calls) == 2
    assert object.__new__(SpyW).ping() == "pong"


@pytest.fixture
def mps_driver(monkeypatch, tmp_path):
    """Use the real driver lifecycle with only the external MPS service stubbed."""
    import ray

    monkeypatch.setattr(Cluster, "_instance", None, raising=False)
    monkeypatch.setattr(
        AcceleratorUtil, "get_accelerator_type", lambda: AcceleratorType.NV_GPU
    )
    monkeypatch.setattr(
        nvidia_mps, "check_mps_prerequisites", lambda _: {"0": "GPU-test"}
    )
    closed = []

    @contextmanager
    def daemon(log_dir, devices):
        try:
            yield {
                "CUDA_MPS_LOG_DIRECTORY": str(tmp_path),
                "CUDA_MPS_PIPE_DIRECTORY": str(tmp_path / "pipes"),
            }
        finally:
            closed.append(signal.getsignal(signal.SIGTERM))

    monkeypatch.setattr(nvidia_mps, "mps_daemon", daemon)
    try:
        yield closed
    finally:
        if Cluster.has_initialized():
            Cluster().close_runtime()
        if ray.is_initialized():
            ray.shutdown()


def test_cluster_signal_windows(monkeypatch, mps_driver):
    """Handle termination during daemon startup and failure during Ray startup."""
    import ray

    cfg = _base_cfg(cluster={"mps": {"enabled": True, "worker_groups": ["EnvGroup"]}})
    request = {**cfg.cluster, "mps": resolve_mps_config(cfg)}
    prev = signal.getsignal(signal.SIGTERM)
    with monkeypatch.context() as patch:
        patch.setattr(
            nvidia_mps,
            "check_mps_prerequisites",
            lambda _: os.kill(os.getpid(), signal.SIGTERM),
        )
        with pytest.raises(SystemExit) as exc:
            Cluster(cluster_cfg=request)
        assert exc.value.code == 143
        assert not Cluster.has_initialized()
        assert signal.getsignal(signal.SIGTERM) == prev

    def fail_init(**kwargs):
        raise RuntimeError("Ray failed")

    monkeypatch.setattr(ray, "init", fail_init)
    with pytest.raises(RuntimeError, match="Ray failed"):
        Cluster(cluster_cfg=request)
    assert mps_driver == [signal.SIG_IGN]
    assert not Cluster.has_initialized()
    assert signal.getsignal(signal.SIGTERM) == prev


@pytest.mark.cpu_only
def test_validate_cfg_rollback_and_reuse(mps_driver):
    """A failed validation may only release a newly created managed runtime."""
    import ray

    cfg = OmegaConf.load(
        REPO_ROOT / "tests/e2e_tests/embodied/maniskill_ppo_mlp_mps.yaml"
    )
    cfg.actor.model.add_value_head = False
    prev = signal.getsignal(signal.SIGTERM)
    with pytest.raises(AssertionError, match="add_value_head must be True"):
        validate_cfg(cfg)
    assert mps_driver == [signal.SIG_IGN]
    assert not Cluster.has_initialized() and not ray.is_initialized()
    assert signal.getsignal(signal.SIGTERM) == prev

    managed = Cluster(cluster_cfg={**cfg.cluster, "mps": resolve_mps_config(cfg)})
    assert Cluster(cluster_cfg=cfg.cluster) is managed
    with pytest.raises(AssertionError, match="add_value_head must be True"):
        validate_cfg(cfg)
    cfg.cluster.component_placement["actor,env,rollout"] = 1
    with pytest.raises(ValueError, match="conflicts"):
        validate_cfg(cfg)
    with pytest.raises(ValueError, match="conflicts"):
        Cluster(cluster_cfg=cfg.cluster)
    assert Cluster() is managed and ray.is_initialized()
    assert len(mps_driver) == 1
    managed.close_runtime()
    assert len(mps_driver) == 2

    borrowed = Cluster(num_nodes=1)
    with pytest.raises(ValueError, match="conflicts"):
        validate_cfg(cfg)
    cfg.cluster.mps.enabled = False
    with pytest.raises(AssertionError, match="add_value_head must be True"):
        validate_cfg(cfg)
    assert Cluster() is borrowed and ray.is_initialized()


def test_host_prerequisites_and_narrow_client_drain(monkeypatch, tmp_path):
    """Verify cache-independent pipe path cap, GPU checks, quit fallback, and narrow drain."""
    short_dir = Path("/var/tmp") if Path("/var/tmp").is_dir() else Path("/tmp")
    monkeypatch.setattr(tempfile, "tempdir", str(short_dir))
    assert nvidia_mps._short_temp_dir(24) == short_dir.resolve()

    long_tmp = tmp_path / ("a" * 100)
    long_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(long_tmp))
    assert nvidia_mps._short_temp_dir(24) == Path("/tmp")
    disabled_env = nvidia_mps.disabled_mps_environment(tmp_path)
    assert (
        len(disabled_env["CUDA_MPS_PIPE_DIRECTORY"].encode())
        <= nvidia_mps._MAX_MPS_PIPE_DIR_BYTES
    )

    monkeypatch.setattr(
        AcceleratorUtil,
        "get_accelerator_type",
        staticmethod(lambda: AcceleratorType.NV_GPU),
    )
    monkeypatch.setattr(nvidia_mps.shutil, "which", lambda _cmd: "/usr/bin/tool")
    monkeypatch.setattr(
        nvidia_mps.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="0, GPU-0000, 8.0\n1, MIG-1111, 8.0\n2, GPU-2222, 6.1\n",
        ),
    )
    check_mps_prerequisites(gpu_indices=(0,))
    with pytest.raises(ValueError, match="MIG"):
        check_mps_prerequisites(gpu_indices=(1,))
    with pytest.raises(ValueError, match="Volta"):
        check_mps_prerequisites(gpu_indices=(2,))

    pipe_dir = tmp_path / "mps_pipes"
    (pipe_dir / "pipes").mkdir(parents=True)
    env = {**os.environ, "CUDA_MPS_PIPE_DIRECTORY": str(pipe_dir / "pipes")}
    commands = []

    def fail_query(_env, cmd):
        commands.append(cmd)
        if cmd == "get_server_list":
            raise subprocess.CalledProcessError(1, "nvidia-cuda-mps-control")
        return ""

    monkeypatch.setattr(nvidia_mps, "mps_control", fail_query)
    nvidia_mps._stop_daemon_process(env)
    assert commands == ["get_server_list", "quit"]

    pipe_dir2 = tmp_path / "mps_pipes2"
    (pipe_dir2 / "pipes").mkdir(parents=True)
    env2 = {**os.environ, "CUDA_MPS_PIPE_DIRECTORY": str(pipe_dir2 / "pipes")}
    unrelated = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(10)"], env=env2
    )
    signalled, calls = [], 0

    def fake_control(_env, cmd):
        nonlocal calls
        if cmd == "get_server_list":
            return "55555"
        if cmd == "get_client_list 55555":
            calls += 1
            return "44444" if calls == 1 else ""
        return ""

    monkeypatch.setattr(nvidia_mps, "mps_control", fake_control)
    monkeypatch.setattr(nvidia_mps, "_CLIENT_SHUTDOWN_GRACE_S", 0.0)
    monkeypatch.setattr(nvidia_mps, "_CLIENT_SHUTDOWN_TERM_S", 0.1)
    monkeypatch.setattr(
        nvidia_mps.os, "kill", lambda pid, sig: signalled.append((pid, sig))
    )
    try:
        nvidia_mps._stop_daemon_process(env2)
        assert unrelated.poll() is None
        assert all(pid == 44444 for pid, _ in signalled)
    finally:
        unrelated.kill()
        unrelated.wait()


def test_cli_args_and_tune_config_flows(monkeypatch, tmp_path):
    """Verify CLI flags, guards, per-run preservation, outcomes, and reproducible YAML output."""
    overrides, hydra_args = tuning.parse_tuning_cli_args(
        [
            "--warmup-windows",
            "0",
            "--window-chunks",
            "none",
            "--max-trials",
            "4",
            "--config-name",
            "maniskill_ppo_mlp",
            "rollout.pipeline_stage_num=2",
        ]
    )
    assert overrides == {"warmup_windows": 0, "window_chunks": None, "max_trials": 4}
    assert hydra_args == [
        "--config-name",
        "maniskill_ppo_mlp",
        "rollout.pipeline_stage_num=2",
    ]

    monkeypatch.setattr(
        AcceleratorUtil,
        "get_accelerator_type",
        staticmethod(lambda: AcceleratorType.NV_GPU),
    )
    for bad in (
        {"rollout": {"pipeline_stage_num": 1}},
        {
            "cluster": {
                "component_placement": {"env": "0", "rollout": "1", "actor": "0"}
            }
        },
        {"rollout": {"rollout_backend": "sglang"}},
        {"runner": {"only_eval": True}},
        {"reward": {"use_reward_model": True}},
    ):
        with pytest.raises(ValueError):
            tuning.validate_auto_tuning(_base_cfg(**bad))

    tcfg = tuning.trial_config(
        _base_cfg(),
        tmp_path / "t1",
        tuning._validate_tuning_settings({"window_chunks": 2}),
        worker_groups={"EnvGroup": 100, "RolloutGroup": 80},
    )
    assert "mps" not in tcfg and "gpu_indices" not in tcfg.cluster.mps

    stub = tmp_path / "stub_trial.py"
    stub.write_text(
        "import json, os, sys\nfrom pathlib import Path\nfrom omegaconf import OmegaConf\n"
        "tdir = Path(sys.argv[sys.argv.index('--config-path') + 1])\n"
        "cfg = OmegaConf.load(tdir / 'input.yaml')\nmode = os.environ['STUB_MODE']\n"
        "if mode == 'fail': sys.exit(2)\n"
        "use_mps, p = bool(cfg.cluster.mps.enabled), int(cfg.rollout.pipeline_stage_num)\n"
        "if not use_mps and p == 1:\n"
        "    if mode == 'p1_oom': print('CUDA out of memory'); sys.exit(1)\n"
        "    win = 4.0 if mode == 'p1_faster' else 12.0\n"
        "elif not use_mps: win = 10.0\n"
        "else:\n"
        "    q = int(cfg.cluster.mps.worker_groups['RolloutGroup'])\n"
        "    win = 11.0 if mode == 'native_faster' else {100: 9.0, 80: 7.0, 50: 8.5}[q]\n"
        "(tdir / 'measurement.json').write_text(json.dumps({'window_s': win, 'service_s': {'env': 5.0, 'rollout': 3.0}}))\n"
    )
    monkeypatch.setattr(
        tuning, "check_mps_prerequisites", lambda gpu_indices=None: None
    )
    monkeypatch.setattr(
        tuning,
        "discover_resources",
        lambda d, m, gpu_indices=None: {
            "sm_by_percentage": {50: 50, 80: 80, 100: 100},
            "quota_levels": [50, 80, 100],
        },
    )
    scoped = _base_cfg(
        cluster={"component_placement": {"env,rollout": "0", "actor": "1"}}
    )
    fast = {
        "warmup_windows": 0,
        "measure_windows": 1,
        "min_percentage": 50,
        "max_trials": 4,
    }

    monkeypatch.setenv("STUB_MODE", "tuned")
    rec = tuning.tune_config(
        scoped, log_dir=tmp_path, trial_script=stub, tuning_overrides=fast
    )
    assert rec["reason"] == "mps_tuned"
    latest = tmp_path / "mps_tuning" / "recommendation.json"
    saved = json.loads(latest.read_text())

    monkeypatch.setenv("STUB_MODE", "fail")
    with pytest.raises(RuntimeError):
        tuning.tune_config(
            scoped, log_dir=tmp_path, trial_script=stub, tuning_overrides=fast
        )
    assert json.loads(latest.read_text()) == saved

    for mode, expected in (
        ("native_faster", "native_faster"),
        ("p1_faster", "pipeline_1_faster"),
        ("p1_oom", "mps_tuned"),
    ):
        monkeypatch.setenv("STUB_MODE", mode)
        assert (
            tuning.tune_config(
                scoped, log_dir=tmp_path, trial_script=stub, tuning_overrides=fast
            )["reason"]
            == expected
        )

    base_mlp = OmegaConf.load(
        REPO_ROOT / "examples/embodiment/config/maniskill_ppo_mlp.yaml"
    )
    for sample in (
        {
            "reason": "mps_tuned",
            "recommended_pipeline_stage_num": 2,
            "recommended_mps": {
                "enabled": True,
                "worker_groups": {"EnvGroup": 100, "RolloutGroup": 89},
            },
        },
        {
            "reason": "pipeline_1_faster",
            "recommended_pipeline_stage_num": 1,
            "recommended_mps": {"enabled": False},
        },
        {
            "reason": "native_faster",
            "recommended_pipeline_stage_num": 2,
            "recommended_mps": {"enabled": False},
        },
    ):
        parsed = yaml.safe_load(
            tuning._format_recommendation(sample, latest).split(":\n", 1)[1]
        )
        merged = OmegaConf.merge(base_mlp, OmegaConf.create(parsed))
        assert (
            merged.rollout.pipeline_stage_num
            == sample["recommended_pipeline_stage_num"]
        )
        assert dict(merged.cluster.mps) == sample["recommended_mps"]


@pytest.mark.cpu_only
def test_real_ray_worker_serialization_and_unpickle_safety(mps_driver):
    """Verify local Worker cloudpickle and driver unpickle safety on real Ray."""
    import ray

    from rlinf.scheduler.placement import NodePlacementStrategy

    class _DynSyncWorker(Worker):
        def init_worker(self):
            return "sync-ok"

    class _DynAsyncWorker(Worker):
        async def init_worker(self):
            return "async-ok"

    assert ray.cloudpickle.dumps(_DynSyncWorker)
    assert ray.cloudpickle.dumps(_DynAsyncWorker)

    cfg = _base_cfg(cluster={"mps": {"enabled": True, "worker_groups": ["EnvGroup"]}})
    cluster = Cluster(cluster_cfg={**cfg.cluster, "mps": resolve_mps_config(cfg)})
    for worker, name, result in (
        (_DynSyncWorker, "DynSync", "sync-ok"),
        (_DynAsyncWorker, "DynAsync", "async-ok"),
    ):
        group = worker.create_group().launch(
            cluster=cluster, name=name, placement_strategy=NodePlacementStrategy([0])
        )
        assert group.init_worker().wait() == [result]
        ray.get(ray.put(group))

    assert ray.get(ray.put(cluster)) is cluster
    cluster.close_runtime()
    assert mps_driver == [signal.SIG_IGN]
    assert not Cluster.has_initialized() and not ray.is_initialized()
