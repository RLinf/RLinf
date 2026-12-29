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
import signal
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import hydra
import pytest
import yaml
from omegaconf import OmegaConf

from rlinf.scheduler.cluster.config import ClusterConfig
from rlinf.scheduler.hardware.accelerators.accelerator import (
    AcceleratorType,
    AcceleratorUtil,
)
from rlinf.scheduler.hardware.accelerators.nvidia_gpu import NvidiaGPUManager
from rlinf.scheduler.hardware.accelerators.nvidia_mps import MPSConfig
from toolkits.auto_mps_tuning import launch, tuning
from toolkits.auto_mps_tuning import mps as nvidia_mps
from toolkits.auto_mps_tuning.mps import check_mps_prerequisites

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
            return subprocess.CompletedProcess(
                command, 0, "1, GPU-b, 8.0\n3, GPU-d, 8.0\n"
            )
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


def test_mps_examples():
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
        mps = ClusterConfig.from_dict_cfg(raw.cluster).mps
        assert mps.worker_groups == expected
        assert mps.pipe_directory == "/tmp/rlinf-mps"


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
    nvidia_mps._stop_daemon_process(env2)
    assert signalled == [(44444, signal.SIGTERM)]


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

    monkeypatch.setattr(tuning, "mps_daemon", private_daemon)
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
    assert rec["recommended_mps"]["pipe_directory"] == "/tmp/external"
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
                "pipe_directory": "/tmp/rlinf-mps",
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


@pytest.mark.parametrize(
    "mode,expected_stages",
    [("tuned", 2), ("native", 1), ("manual", 3), ("override", 4)],
)
@pytest.mark.parametrize(
    "previous",
    ["", "  mps: {worker_groups: [Old]}\n", "  mps: {worker_groups: {Old: 10}}\n"],
)
def test_launch_mps_training(tmp_path, monkeypatch, mode, expected_stages, previous):
    (tmp_path / "recipe.yaml").write_text(
        f"cluster:\n  num_nodes: 1\n{previous}rollout:\n  pipeline_stage_num: 3\n"
    )
    enabled = mode != "native"
    groups = {"EnvGroup": 100, "RolloutGroup": 89}
    if mode in ("manual", "override"):
        args = ["--quota", "EnvGroup=100", "--quota", "RolloutGroup=89"]
        if mode == "manual":
            args.extend(["--gpus", "2"])
    else:
        rec = tmp_path / "recommendation.json"
        rec.write_text(
            json.dumps(
                {
                    "recommended_pipeline_stage_num": 2 if enabled else 1,
                    "recommended_mps": {
                        "enabled": True,
                        "pipe_directory": "/tmp/external",
                        "worker_groups": groups,
                    }
                    if enabled
                    else {"enabled": False},
                    "gpu_indices": [2],
                }
            )
        )
        args = ["--recommendation", str(rec)]
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", "/tmp/external")
    monkeypatch.setenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "20")
    monkeypatch.setattr(
        AcceleratorUtil, "get_accelerator_type", lambda: AcceleratorType.NV_GPU
    )
    commands = []

    def nvidia_cli(command, **kwargs):
        assert enabled
        if command[0] == "nvidia-smi":
            output = "0, GPU-0, 8.0\n2, GPU-2, 8.0\n"
        else:
            assert command[0] == "nvidia-cuda-mps-control"
            expected_gpus = "GPU-0,GPU-2" if mode == "override" else "GPU-2"
            assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == expected_gpus
            pipe = kwargs["env"]["CUDA_MPS_PIPE_DIRECTORY"]
            assert pipe != "/tmp/external" and Path(pipe).is_dir()
            commands.append((kwargs.get("input", "-d").strip(), pipe))
            output = ""
        return subprocess.CompletedProcess(command, 0, stdout=output)

    monkeypatch.setattr(subprocess, "run", nvidia_cli)
    monkeypatch.setattr(nvidia_mps.shutil, "which", lambda name: name)
    out = tmp_path / "child.json"
    code = launch.main(
        [
            *args,
            "--",
            sys.executable,
            "-c",
            "import json, os, sys\n"
            "assert 'rlinf-mps-disabled-' in os.environ['CUDA_MPS_PIPE_DIRECTORY']\n"
            "assert 'CUDA_MPS_ACTIVE_THREAD_PERCENTAGE' not in os.environ\n"
            "json.dump(sys.argv[2:], open(sys.argv[1], 'w'))\n"
            "sys.exit(7)\n",
            str(out),
            "+note='two words'",
            *(["rollout.pipeline_stage_num=4"] if mode == "override" else []),
        ]
    )
    assert code == 7
    with hydra.initialize_config_dir(version_base="1.1", config_dir=str(tmp_path)):
        cfg = hydra.compose(config_name="recipe", overrides=json.loads(out.read_text()))
    assert cfg.note == "two words"
    assert cfg.rollout.pipeline_stage_num == expected_stages
    if enabled:
        pipe = cfg.cluster.mps.pipe_directory
        assert MPSConfig.parse(cfg.cluster.mps) == MPSConfig(pipe, groups)
        assert commands[0] == ("-d", pipe)
        assert commands[-1] == ("quit", pipe)
        assert not Path(pipe).exists()
    else:
        assert dict(cfg.cluster.mps) == {"enabled": False}


@pytest.mark.parametrize(
    "bad",
    [
        {"recommended_pipeline_stage_num": True},
        {"recommended_mps": {"enabled": True, "worker_groups": {"EnvGroup": 101}}},
        {"gpu_indices": [False]},
    ],
)
def test_launch_rejects_invalid_recommendation(tmp_path, monkeypatch, bad):
    rec = tmp_path / "recommendation.json"
    rec.write_text(
        json.dumps(
            {
                "recommended_pipeline_stage_num": 2,
                "recommended_mps": {
                    "enabled": True,
                    "worker_groups": {"EnvGroup": 100},
                },
                **bad,
            }
        )
    )
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: pytest.fail("unexpected GPU check")
    )
    with pytest.raises(SystemExit) as error:
        launch.main(["--recommendation", str(rec), "--", "rlinf", "train", "recipe"])
    assert error.value.code == 2


@pytest.mark.parametrize(
    "args, message",
    [
        ([], "required"),
        (["--quota", "EnvGroup=80", "--recommendation", "result.json"], "not allowed"),
        (["--quota", "EnvGroup"], "GROUP=PERCENT"),
        (["--quota", "=80"], "GROUP=PERCENT"),
        (["--quota", "EnvGroup=80.5"], "GROUP=PERCENT"),
        (["--quota", "EnvGroup=0"], "[1, 100]"),
        (["--quota", "EnvGroup=101"], "[1, 100]"),
        (["--quota", "EnvGroup=80", "--quota", " EnvGroup =90"], "Duplicate"),
    ],
)
def test_launch_rejects_invalid_quotas(args, message, capsys, monkeypatch):
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: pytest.fail("unexpected GPU check")
    )
    with pytest.raises(SystemExit) as error:
        launch.main([*args, "--", "rlinf", "train", "recipe"])
    assert error.value.code == 2
    assert message in capsys.readouterr().err
