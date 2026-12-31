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

"""External MPS worker environments and standalone quota calibration."""

import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml
from omegaconf import OmegaConf

from rlinf.scheduler.cluster.config import ClusterConfig
from rlinf.scheduler.hardware.accelerators.nvidia_gpu import MPSConfig, NvidiaGPUManager
from toolkits.auto_mps_tuning import nvidia_mps, tuning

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


def test_cluster_mps_config():
    cfg = _base_cfg()
    assert ClusterConfig.from_dict_cfg(cfg.cluster).mps is None
    for disabled in (None, {}, {"enabled": False}):
        cfg.cluster.mps = disabled
        assert ClusterConfig.from_dict_cfg(cfg.cluster).mps is None
    cfg.cluster.mps = {
        "pipe_directory": "/tmp/service",
        "worker_groups": {"CustomGroup": 1, "RolloutGroup": None},
    }
    cfg.cluster.profiling = {"backend": "nsight", "enabled": False}
    parsed = ClusterConfig.from_dict_cfg(cfg.cluster)
    assert parsed.mps == MPSConfig(
        "/tmp/service", {"CustomGroup": 1, "RolloutGroup": 100}
    )
    assert ClusterConfig(**cfg.cluster).mps == parsed.mps
    assert not parsed.profiling.enabled
    cfg.cluster.num_nodes = 2
    with pytest.raises(ValueError, match="single node"):
        ClusterConfig.from_dict_cfg(cfg.cluster)


@pytest.mark.parametrize(
    "invalid",
    [
        {"worker_groups": {}},
        {"worker_groups": ["Env", "Env"]},
        {"worker_groups": {"${env.group_name}": 20}},
        {"worker_groups": {"G": False}},
        {"worker_groups": {"G": 0}},
        {"worker_groups": {"G": 101}},
        {"worker_groups": {"G": 0.5}},
        {"pipe_directory": None},
        {"pipe_directory": "relative"},
        {"enabled": "yes"},
        {"log_dir": "/tmp/old"},
    ],
)
def test_invalid_mps_config(invalid):
    options = {"pipe_directory": "/tmp/service", "worker_groups": ["G"], **invalid}
    with pytest.raises(ValueError):
        ClusterConfig.from_dict_cfg(_base_cfg(cluster={"mps": options}).cluster)


def test_external_mps_environment(monkeypatch):
    """Only opted-in groups get a pipe and UUIDs, in the original placement order."""

    def query(command, **kwargs):
        if command[0] == "nvidia-smi":
            assert "--query-gpu=index,uuid" in command
            return subprocess.CompletedProcess(command, 0, "1, GPU-b\n3, GPU-d\n")
        assert command == ["nvidia-cuda-mps-control"]
        assert kwargs["input"] == "get_server_list\n"
        assert kwargs["env"]["CUDA_MPS_PIPE_DIRECTORY"] == "/tmp/service"
        return subprocess.CompletedProcess(command, 0, "")

    cfg = _base_cfg(
        cluster={
            "mps": {
                "pipe_directory": "/tmp/service",
                "worker_groups": {"Inference": 50},
            }
        }
    )
    mps = ClusterConfig.from_dict_cfg(cfg.cluster).mps
    assert mps.worker_env({"GROUP_NAME": "ActorGroup"}) == {}
    env = {
        "GROUP_NAME": "Inference",
        "ACCELERATOR_TYPE": "NV_GPU",
        "VISIBLE_DEVICES": "3,1",
    }
    for invalid in ({"VISIBLE_DEVICES": ""}, {"ACCELERATOR_TYPE": "AMD_GPU"}):
        with pytest.raises(ValueError, match="NVIDIA GPU placement"):
            mps.worker_env({**env, **invalid})
    monkeypatch.setattr(subprocess, "run", query)
    overrides = mps.worker_env(env)
    assert overrides == {
        "CUDA_MPS_PIPE_DIRECTORY": "/tmp/service",
        "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "50",
        "CUDA_VISIBLE_DEVICES": "GPU-d,GPU-b",
    }
    for key, value in {**env, **overrides}.items():
        monkeypatch.setenv(key, value)
    assert NvidiaGPUManager.get_visible_devices() == [3, 1]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert NvidiaGPUManager.get_visible_devices() == [0]

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a, 1, stderr="no daemon"),
    )
    # Subsequent ranks reuse the device inventory. A new config checks again.
    assert (
        mps.worker_env({**env, "VISIBLE_DEVICES": "1"})["CUDA_VISIBLE_DEVICES"]
        == "GPU-b"
    )
    with pytest.raises(RuntimeError, match="Cannot reach NVIDIA MPS"):
        ClusterConfig.from_dict_cfg(cfg.cluster).mps.worker_env(env)


def test_mps_e2e_config(monkeypatch):
    monkeypatch.setenv("RLINF_TEST_MPS_PIPE", "/tmp/rlinf-mps")
    raw = OmegaConf.load(
        REPO_ROOT / "tests/e2e_tests/embodied/maniskill_ppo_mlp_mps.yaml"
    )
    mps = ClusterConfig.from_dict_cfg(raw.cluster).mps
    assert mps.worker_groups == {"EnvGroup": 100, "RolloutGroup": 89}
    assert mps.pipe_directory == "/tmp/rlinf-mps"


def test_mps_prerequisites(monkeypatch):
    """Check GPU selection and isolation of native trials."""
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", "/tmp/unrelated")
    monkeypatch.setenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "5")
    env = nvidia_mps.disabled_mps_environment()
    pipe = Path(env["CUDA_MPS_PIPE_DIRECTORY"])
    assert pipe.is_absolute() and not pipe.exists() and len(bytes(pipe)) <= 90
    assert "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE" not in env
    assert env["CUDA_MPS_PIPE_DIRECTORY"] != "/tmp/unrelated"

    monkeypatch.setattr(nvidia_mps.shutil, "which", lambda _cmd: "/usr/bin/tool")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def inventory(cmd, **kwargs):
        assert "--query-gpu=index,uuid,compute_cap,mig.mode.current" in cmd
        return subprocess.CompletedProcess(
            cmd,
            0,
            "0, GPU-0000, 8.0, Disabled\n"
            "1, GPU-1111, 8.0, Enabled\n"
            "2, GPU-2222, 6.1, [N/A]\n"
            "3, GPU-3333, 8.9, [N/A]\n"
            "4, MIG-4444, 8.0, [N/A]\n",
        )

    monkeypatch.setattr(nvidia_mps.subprocess, "run", inventory)
    assert nvidia_mps.check_mps_prerequisites((0, 3)) == {
        "0": "GPU-0000",
        "3": "GPU-3333",
    }
    for indices in ((1,), (0, 1), (4,), None):
        with pytest.raises(ValueError, match="MIG"):
            nvidia_mps.check_mps_prerequisites(indices)
    with pytest.raises(ValueError, match="Volta"):
        nvidia_mps.check_mps_prerequisites((2,))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-4444")
    with pytest.raises(ValueError, match="MIG"):
        nvidia_mps.check_mps_prerequisites((0,))


@pytest.mark.cpu_only
def test_trial_timeout_shuts_down_ray(tmp_path, monkeypatch):
    """Time out validation after it has started a real local Ray actor."""
    monkeypatch.setenv("PYTHONPATH", str(REPO_ROOT), prepend=os.pathsep)
    monkeypatch.setenv("RAY_ADDRESS", "local")
    driver = tmp_path / "driver.py"
    driver.write_text(
        """
import os
import time
from pathlib import Path

import ray
from omegaconf import OmegaConf
from toolkits.auto_mps_tuning import run_trial

@ray.remote
class Worker:
    def pid(self):
        return os.getpid()

def validate(cfg):
    ray.init(address="local", num_cpus=1, num_gpus=0, include_dashboard=False)
    actor = Worker.remote()
    Path("ready").write_text(str(ray.get(actor.pid.remote())))
    time.sleep(120)

run_trial.validate_cfg = validate
try:
    run_trial.main(OmegaConf.create({}))
finally:
    if not ray.is_initialized():
        Path("shutdown").touch()
"""
    )
    ready = tmp_path / "ready"
    with subprocess.Popen([sys.executable, str(driver)], cwd=tmp_path) as process:
        try:
            # Start the timeout after Ray is ready, independent of CI startup speed.
            deadline = time.monotonic() + 90
            while not ready.exists():
                assert process.poll() is None, (
                    "trial driver exited before Ray was ready"
                )
                assert time.monotonic() < deadline, "Ray actor did not start"
                time.sleep(0.1)
            with pytest.raises(subprocess.TimeoutExpired):
                tuning._wait_for_trial(process, timeout=0.1)
        finally:
            if process.poll() is None:
                process.kill()
    assert (tmp_path / "shutdown").exists()
    worker = Path("/proc", ready.read_text())
    deadline = time.monotonic() + 5
    while worker.exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not worker.exists()


def test_tuning_cli_path_and_budget(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    options, args = tuning.parse_tuning_cli_args(
        ["-cp", "configs", "--window-chunks=none", "--trial-timeout-s", "0.5"]
    )
    assert args == ["--config-path", str(tmp_path / "configs")]
    assert options == {"window_chunks": None, "trial_timeout_s": 0.5}
    defaults = tuning.validate_auto_tuning(_base_cfg())[0]
    assert defaults["window_chunks"] == 4
    for invalid in (
        {"min_percentage": 100},
        {"measure_windows": 0},
        {"warmup_windows": True},
        {"window_chunks": 0},
        {"trial_timeout_s": float("nan")},
    ):
        with pytest.raises(ValueError):
            tuning.validate_auto_tuning(_base_cfg(), invalid)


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
        pipe_directory=str(tmp_path / "pipes"),
    )
    assert ClusterConfig.from_dict_cfg(tcfg.cluster).mps.pipe_directory == str(
        tmp_path / "pipes"
    )
    assert tuning.validate_auto_tuning(_base_cfg())[1] == (0,)
    with pytest.raises(ValueError, match="single node"):
        tuning.validate_auto_tuning(_base_cfg(cluster={"num_nodes": 2}))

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
        tuning, "check_mps_prerequisites", lambda gpu_indices=None: {"0": "GPU-0000"}
    )
    monkeypatch.setattr(
        tuning,
        "discover_resources",
        lambda d, m, devices: {
            "sm_by_percentage": {50: 50, 80: 80, 100: 100},
            "quota_levels": [50, 80, 100],
        },
    )

    @contextmanager
    def private_daemon(log_dir, devices):
        yield {"CUDA_MPS_PIPE_DIRECTORY": str(log_dir / "private")}

    monkeypatch.setattr(tuning, "_trial_service", private_daemon)
    scoped = _base_cfg(
        cluster={
            "component_placement": {"env,rollout": "0", "actor": "1"},
            "mps": {"pipe_directory": "/tmp/external", "worker_groups": ["EnvGroup"]},
        }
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
    assert rec["gpu_indices"] == [0]
    assert "pipe_directory" not in rec["recommended_mps"]
    for path in Path(rec["run_dir"]).glob("*/input.yaml"):
        options = OmegaConf.load(path).cluster.mps
        if options.enabled:
            assert options.pipe_directory == str(path.parent / "mps" / "private")
        else:
            assert "pipe_directory" not in options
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
        result = tuning.tune_config(
            scoped, log_dir=tmp_path, trial_script=stub, tuning_overrides=fast
        )
        assert result["reason"] == expected
        assert result["recommended_pipeline_stage_num"] == (
            1 if mode == "p1_faster" else 2
        )
        assert result["recommended_mps"]["enabled"] == (mode == "p1_oom")
        if mode == "p1_oom":
            assert result["pipeline_1_oom"] and result["pipeline_1_window_s"] is None

    base_mlp = OmegaConf.load(
        REPO_ROOT / "examples/embodiment/config/maniskill_ppo_mlp.yaml"
    )
    for sample in (
        {
            "reason": "mps_tuned",
            "gpu_indices": [0],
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


@pytest.fixture
def mps_host(tmp_path, monkeypatch):
    """Emulate only the NVIDIA executables on a two-GPU host."""
    monkeypatch.setattr(nvidia_mps, "_SERVICE_BASE", tmp_path)
    monkeypatch.setattr(nvidia_mps.shutil, "which", lambda name: name)
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", "/tmp/unrelated")
    monkeypatch.setenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "5")
    state = {"commands": [], "clients": "", "running": False, "status": "ACTIVE"}

    def run(command, **kwargs):
        if command[0] == "nvidia-smi":
            if "--query-gpu=index,uuid" in command:
                return subprocess.CompletedProcess(command, 0, "0, GPU-a\n2, GPU-b\n")
            return subprocess.CompletedProcess(
                command, 0, "0, GPU-a, 8.0, Disabled\n2, GPU-b, 8.0, [N/A]\n"
            )
        assert command[0] == "nvidia-cuda-mps-control"
        env = kwargs["env"]
        assert env["CUDA_MPS_PIPE_DIRECTORY"] != "/tmp/unrelated"
        assert "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE" not in env
        cmd = kwargs.get("input", "-d").strip()
        state["commands"].append(cmd)
        output = ""
        if cmd == "-d":
            assert not state["running"]
            state["running"] = True
            state["uuids"] = env["CUDA_VISIBLE_DEVICES"]
        elif not state["running"]:
            return subprocess.CompletedProcess(command, 1, "", "no daemon")
        elif cmd == "get_server_list":
            output = "12345"
        elif cmd == "get_client_list 12345":
            output = state["clients"]
        elif cmd == "get_server_status 12345":
            output = state["status"]
            state["status"] = "ACTIVE"
            if output == "FAULT":
                state["running"] = False
        elif cmd == "quit":
            state["running"] = False
        else:
            assert cmd == f"start_server -uid {os.getuid()}"
        return subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr(subprocess, "run", run)
    return state


def test_standalone_mps_cli(tmp_path):
    """Service management must run without RLinf or installed Python packages."""
    script = REPO_ROOT / "toolkits/auto_mps_tuning/nvidia_mps.py"
    subprocess.run(
        [sys.executable, "-I", "-S", str(script), "--help"],
        cwd=tmp_path,
        capture_output=True,
        check=True,
    )


def test_service_lifecycle(mps_host, tmp_path, capsys):
    pipe = tmp_path / f"rlinf-mps-{os.getuid()}" / "default"
    mps_host["status"] = "INITIALIZING"
    for _ in range(2):
        nvidia_mps.main(["start", "--gpus", "2"])
        assert capsys.readouterr().out == (
            "Add the following settings to your training YAML:\n"
            f"cluster:\n  mps:\n    pipe_directory: {pipe}\n"
        )
    assert mps_host["commands"].count("-d") == 1
    assert mps_host["commands"].count("get_server_status 12345") == 3
    assert mps_host["uuids"] == "GPU-b"
    with pytest.raises(SystemExit):
        nvidia_mps.main(["start", "--gpus", "0"])
    assert "changing GPUs" in capsys.readouterr().err
    mps_host["clients"] = "44444\n55555"
    nvidia_mps.main(["status"])
    status = capsys.readouterr().out
    assert "ACTIVE" in status and "GPUs: 2" in status and "44444" in status
    with pytest.raises(SystemExit):
        nvidia_mps.main(["stop"])
    assert "55555" in capsys.readouterr().err
    assert "quit" not in mps_host["commands"]
    mps_host["clients"] = ""
    nvidia_mps.main(["stop"])
    nvidia_mps.main(["stop"])
    assert mps_host["commands"].count("quit") == 1
    assert not pipe.exists()


def test_service_pipe_and_tuning_yaml(mps_host, capsys):
    nvidia_mps.main(["start", "--name", "job", "--gpus", "0"])
    settings = yaml.safe_load(capsys.readouterr().out.split("\n", 1)[1])
    assert settings["cluster"]["mps"]["pipe_directory"].endswith("/job")
    result = {
        "reason": "mps_tuned",
        "gpu_indices": [0],
        "recommended_mps": {"enabled": True, "worker_groups": {"Sim": 80}},
        "recommended_pipeline_stage_num": 2,
    }
    text = tuning._format_recommendation(result, Path("recommendation.json"))
    assert "pipe_directory:" not in text
    assert "python toolkits/auto_mps_tuning/nvidia_mps.py start --gpus 0" in text
    cfg = OmegaConf.merge(
        _base_cfg(), settings, yaml.safe_load(text.split(":\n", 1)[1])
    )
    mps = ClusterConfig.from_dict_cfg(cfg.cluster).mps
    env = {"GROUP_NAME": "Sim", "VISIBLE_DEVICES": "0", "ACCELERATOR_TYPE": "NV_GPU"}
    assert mps.worker_env(env)["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "80"
    with pytest.raises(ValueError, match="covers"):
        mps.worker_env({**env, "VISIBLE_DEVICES": "2"})
    nvidia_mps.main(["stop", "--name", "job"])


def test_service_refuses_unknown_path(mps_host, tmp_path):
    directory = tmp_path / f"rlinf-mps-{os.getuid()}"
    directory.mkdir(mode=0o700)
    (directory / "default").mkdir()
    for args in [["stop"], ["start"], ["stop", "--name", "../other"]]:
        with pytest.raises(SystemExit):
            nvidia_mps.main(args)
    assert (directory / "default").exists()
    assert not mps_host["commands"]


def test_trial_service_is_temporary(mps_host, tmp_path):
    with pytest.raises(ValueError, match="test failure"):
        with tuning._trial_service(tmp_path, {"0": "GPU-a"}) as env:
            pipe = Path(env["CUDA_MPS_PIPE_DIRECTORY"])
            assert pipe.is_dir() and mps_host["running"]
            raise ValueError("test failure")
    assert not mps_host["running"]
    assert not pipe.exists()


def test_trial_quits_even_if_client_query_fails(mps_host, tmp_path):
    with pytest.raises(ValueError, match="Cannot query clients"):
        with tuning._trial_service(tmp_path, {"0": "GPU-a"}):
            mps_host["clients"] = "Cannot query clients"
    assert not mps_host["running"]


def test_trial_error_survives_daemon_failure(mps_host, tmp_path):
    with pytest.raises(RuntimeError, match="trial failed"):
        with tuning._trial_service(tmp_path, {"0": "GPU-a"}):
            mps_host["running"] = False
            raise RuntimeError("trial failed")
    assert mps_host["commands"][-1] == "quit"

    # A cleanup failure after an otherwise successful trial must still surface.
    with pytest.raises(subprocess.CalledProcessError):
        with tuning._trial_service(tmp_path, {"0": "GPU-a"}):
            mps_host["running"] = False


def test_failed_start_and_stale_pipe(mps_host, capsys):
    mps_host["status"] = "FAULT"
    with pytest.raises(SystemExit):
        nvidia_mps.main(["start"])
    failed = capsys.readouterr()
    assert not failed.out and "FAULT" in failed.err and "server.log" in failed.err
    assert mps_host["commands"][-1] == "quit"
    assert not mps_host["running"]
    nvidia_mps.main(["status"])
    assert capsys.readouterr().out == "STOPPED\n"
    nvidia_mps.main(["start"])
    assert mps_host["uuids"] == "GPU-a,GPU-b"
    nvidia_mps.main(["stop"])


@pytest.mark.parametrize("gpu", ["9", "-1", "abc", "0,"])
def test_invalid_gpu_does_not_start_daemon(mps_host, gpu):
    with pytest.raises(SystemExit):
        nvidia_mps.main(["start", "--gpus", gpu])
    assert not mps_host["commands"]


def test_unreadable_client_list_blocks_stop(mps_host):
    nvidia_mps.main(["start", "--gpus", "0"])
    mps_host["clients"] = "Cannot query clients"
    with pytest.raises(SystemExit):
        nvidia_mps.main(["stop"])
    assert "quit" not in mps_host["commands"]
    mps_host["clients"] = ""
    nvidia_mps.main(["stop"])
