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

"""Focused unit tests for NVIDIA MPS runtime hooks, config guards, and auto-tuning."""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from rlinf.config import validate_cfg
from rlinf.scheduler.cluster.cluster import Cluster, ClusterEnvVar
from rlinf.scheduler.hardware.accelerators.accelerator import (
    AcceleratorType,
    AcceleratorUtil,
)
from rlinf.scheduler.hardware.accelerators.nvidia_gpu import (
    MPS_SESSION_ENV,
    NvidiaGPUManager,
)
from toolkits.auto_mps_tuning.mps import (
    disabled_mps_environment,
    managed_mps_context,
    mps_session,
    validate_mps_config,
)
from toolkits.auto_mps_tuning.run_trial import run_calibration_trial
from toolkits.auto_mps_tuning.tuning import (
    discover_resources,
    quota_levels,
    search_pair,
    tune_config,
    validate_auto_tuning,
    validate_pair,
)


def _daemons(path: Path) -> tuple[list[str], list[str]]:
    lines = path.read_text().splitlines() if path.exists() else []
    started = [line.split()[0] for line in lines if line.endswith(" -d")]
    stopped = [line.split()[0] for line in lines if line.endswith(" quit")]
    return started, stopped


def _write_fake_trial_script(tmp_path: Path, body: str) -> Path:
    script = tmp_path / "fake_trial.py"
    script.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "from omegaconf import OmegaConf\n"
        "cp = Path(sys.argv[sys.argv.index('--config-path') + 1])\n"
        "cn = sys.argv[sys.argv.index('--config-name') + 1]\n"
        "cfg = OmegaConf.load(cp / f'{cn}.yaml')\n"
        "sess = json.loads(os.environ['RLINF_MPS_SESSION']) if 'RLINF_MPS_SESSION' in os.environ else None\n"
        f"{body}\n"
    )
    return script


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
    """Replace NVIDIA CLI binaries and record daemon lifetimes."""
    service = (
        f"#!{sys.executable}\n"
        + r"""
import os, sys
from pathlib import Path
if Path(sys.argv[0]).name == "nvidia-smi":
    print("fake" if "--query-gpu=driver_version" in sys.argv else "0, GPU-aaa, 8.0\n1, GPU-bbb, 8.0")
    sys.exit(0)
pipes = Path(os.environ["CUDA_MPS_PIPE_DIRECTORY"])
cmd = "-d" if "-d" in sys.argv else sys.stdin.read().strip()
with open(os.environ["FAKE_MPS_COMMANDS"], "a") as log:
    log.write(f"{pipes} {cmd}\n")
if cmd == "-d":
    with open(Path(os.environ["FAKE_MPS_COMMANDS"]).with_name("visible.log"), "a") as vlog:
        vlog.write(os.environ.get("CUDA_VISIBLE_DEVICES", "") + "\n")
if cmd == "get_server_list":
    print(1234)
elif cmd.startswith("get_client_list") and (pipes / "client").exists():
    for s in (pipes / "client").read_text().splitlines():
        if s.strip().isdigit():
            pid = int(s.strip())
            try:
                os.kill(pid, 0)
                st = Path(f"/proc/{pid}/stat")
                if not st.exists() or st.read_text().rsplit(")", 1)[1].split()[0] != "Z":
                    print(pid)
            except OSError:
                pass
"""
    )
    for name in ("nvidia-smi", "nvidia-cuda-mps-control"):
        exe = tmp_path / name
        exe.write_text(service)
        exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setattr(
        AcceleratorUtil,
        "get_accelerator_type",
        staticmethod(lambda: AcceleratorType.NV_GPU),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("FAKE_MPS_COMMANDS", str(tmp_path / "commands.log"))
    monkeypatch.delenv(MPS_SESSION_ENV, raising=False)
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    for key in [k for k in os.environ if k.startswith("CUDA_MPS_")]:
        monkeypatch.delenv(key)
    return tmp_path


@pytest.fixture
def fake_cuda(fake_mps, monkeypatch):
    """Load a fake libcuda in probe subprocesses; keep probe.py real."""
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("The fake CUDA driver requires a C compiler")
    src = fake_mps / "cuda.c"
    src.write_text(r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static int is_het_device(int d) {
    if (!getenv("FAKE_CUDA_HETEROGENEOUS")) return 0;
    char *v = getenv("CUDA_VISIBLE_DEVICES");
    if (!v) return d == 1;
    char *p = v;
    for (int i = 0; i < d; ++i) {
        p = strchr(p, ',');
        if (!p) return 0;
        p++;
    }
    return strncmp(p, "GPU-bbb", 7) == 0;
}
int cuInit(unsigned flags) { return 0; }
int cuDeviceGetCount(int *c) {
    char *v = getenv("CUDA_VISIBLE_DEVICES");
    if (v) { if (!v[0]) return 100; int n = 1; for (char *p = v; *p; ++p) if (*p == ',') n++; *c = n; return 0; }
    *c = 2; return 0;
}
int cuDeviceGet(int *d, int o) { *d = o; return 0; }
int cuDeviceGetName(char *n, int s, int d) { snprintf(n, s, "Fake GPU"); return 0; }
int cuDeviceGetAttribute(int *v, int a, int d) {
    char *q = getenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE");
    int sms = is_het_device(d) ? 80 : 108;
    *v = a == 16 ? (q ? (sms * atoi(q) / 200) * 2 : sms) : (a == 75 ? 8 : 0); return 0;
}
int cuCtxCreate_v2(void **c, unsigned f, int d) {
    char *p = getenv("CUDA_MPS_PIPE_DIRECTORY"), b[4096];
    if (p) { snprintf(b, sizeof(b), "%s/client", p); FILE *fp = fopen(b, "w"); if (fp) { fprintf(fp, "%d", getpid()); fclose(fp); } }
    *c = (void *)1; return 0;
}
int cuCtxDestroy_v2(void *c) {
    char *p = getenv("CUDA_MPS_PIPE_DIRECTORY"), b[4096];
    if (p) { snprintf(b, sizeof(b), "%s/client", p); unlink(b); } return 0;
}
""")
    subprocess.run(
        [cc, "-shared", "-fPIC", str(src), "-o", str(fake_mps / "libcuda.so.1")],
        check=True,
    )
    monkeypatch.setenv(
        "LD_LIBRARY_PATH", f"{fake_mps}:{os.environ.get('LD_LIBRARY_PATH', '')}"
    )


def test_search_and_validation():
    """Verify deterministic SM-level stepping, plateau handling, and reuse."""
    a100 = quota_levels({q: (108 * q // 200) * 2 for q in range(10, 101)})
    cases = [
        ("env", a100, 95, [100, 95, 89, 93, 97]),
        ("rollout", [80, 84, 88, 92, 96, 98, 100], 96, None),
        ("rollout", [88, 89, 91, 93, 95, 97, 99, 100], 89, None),
    ]
    for target, levels, opt, want_calls in cases:
        other = "env" if target == "rollout" else "rollout"
        calls = []

        def measure(c, t=target, o=other, k=opt, log=calls):
            log.append(c[t])
            return {"window_s": 10 + (c[t] - k) ** 2, "service_s": {t: 2, o: 5}}

        res = search_pair(
            measure,
            mps_baseline=measure({"env": 100, "rollout": 100}),
            levels=levels,
            min_percentage=levels[0],
            max_trials=24,
        )
        assert res["best"]["caps"][target] == opt and len(calls) == len(set(calls))
        if want_calls is not None:
            assert calls == want_calls

    lv = list(range(90, 101))
    for delta, want in ((-1e-6, 94), (0, 100)):

        def pmeasure(c, d=delta):
            w = {100: 10, 97: 10, 94: 10 + d}.get(c["rollout"], 11)
            return {"window_s": w, "service_s": {"rollout": 2, "env": 5}}

        s = search_pair(
            pmeasure,
            mps_baseline=pmeasure({"rollout": 100, "env": 100}),
            min_percentage=90,
            max_trials=24,
            levels=lv,
        )
        assert s["best"]["caps"]["rollout"] == want
        assert validate_pair(pmeasure, s, levels=lv)["selected_caps"]["rollout"] == want

    rlv = quota_levels({80: 98, 85: 98, 90: 102, 100: 108})
    seen = []

    def rmeasure(c):
        seen.append(c["rollout"])
        return {"window_s": c["rollout"], "service_s": {"rollout": 2, "env": 5}}

    s = search_pair(
        rmeasure,
        mps_baseline=rmeasure({"rollout": 100, "env": 100}),
        min_percentage=80,
        max_trials=1,
        levels=rlv,
    )
    out = validate_pair(rmeasure, s, levels=rlv, reuse_search=True)
    assert seen == [100, 90] and out["selected_caps"] == {"rollout": 90, "env": 100}


def test_nvidia_gpu_mps_hooks(fake_mps, monkeypatch):
    """Verify NVIDIA MPS env routing, device UUID mapping, and runtime guard."""
    assert MPS_SESSION_ENV == Cluster.get_full_env_var_name(ClusterEnvVar.MPS_SESSION)
    assert "RAY_ADDRESS" not in disabled_mps_environment(fake_mps)

    with mps_session(fake_mps / "sess", group_caps={"Env": 100, "Rollout": 70}) as env:
        rollout_env = NvidiaGPUManager.get_worker_env_vars(
            {
                MPS_SESSION_ENV: env[MPS_SESSION_ENV],
                "GROUP_NAME": "Rollout",
                "CUDA_VISIBLE_DEVICES": "0,1",
            }
        )
        assert rollout_env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "70"
        assert rollout_env["CUDA_VISIBLE_DEVICES"] == "GPU-aaa,GPU-bbb"
        assert rollout_env["CUDA_MPS_PIPE_DIRECTORY"] != env["CUDA_MPS_PIPE_DIRECTORY"]
        assert (
            NvidiaGPUManager.get_worker_env_vars(
                {
                    MPS_SESSION_ENV: env[MPS_SESSION_ENV],
                    "GROUP_NAME": "Actor",
                    "CUDA_VISIBLE_DEVICES": "0",
                }
            )
            == {}
        )
        assert (
            AcceleratorUtil.get_worker_env_vars(
                AcceleratorType.NV_GPU,
                {
                    MPS_SESSION_ENV: env[MPS_SESSION_ENV],
                    "GROUP_NAME": "Env",
                    "CUDA_VISIBLE_DEVICES": "0",
                },
            )["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"]
            == "100"
        )
        assert (
            AcceleratorUtil.get_worker_env_vars(
                AcceleratorType.NO_ACCEL,
                {
                    MPS_SESSION_ENV: env[MPS_SESSION_ENV],
                    "GROUP_NAME": "Env",
                    "CUDA_VISIBLE_DEVICES": "0",
                },
            )
            == {}
        )

        # UUID -> physical index reverse mapping under an active MPS session.
        monkeypatch.setenv(MPS_SESSION_ENV, env[MPS_SESSION_ENV])
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaa,GPU-bbb")
        assert NvidiaGPUManager.get_visible_devices() == [0, 1]
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-unknown")
        with pytest.raises(ValueError, match="Invalid MPS visible devices"):
            NvidiaGPUManager.get_visible_devices()

        # verify_worker_runtime passes when client PID is registered and fails otherwise.
        pipes = Path(rollout_env["CUDA_MPS_PIPE_DIRECTORY"])
        monkeypatch.setenv("GROUP_NAME", "Rollout")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaa")
        monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", str(pipes))
        monkeypatch.setenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "70")
        (pipes / "client").write_text(str(os.getpid()))
        NvidiaGPUManager.verify_worker_runtime()
        (pipes / "client").unlink()
        monkeypatch.setattr(
            "rlinf.scheduler.hardware.accelerators.nvidia_gpu._verify_mps_process",
            lambda: __import__(
                "rlinf.scheduler.hardware.accelerators.nvidia_gpu",
                fromlist=["wait_for_mps_clients"],
            ).wait_for_mps_clients(os.environ, {os.getpid()}, timeout_s=0.05),
        )
        with pytest.raises(TimeoutError, match="did not attach to MPS"):
            NvidiaGPUManager.verify_worker_runtime()


def test_validate_mps_and_auto_tuning_guards(config):
    """Verify formal MPS quota defaults (100/100), validate_cfg guard, and tuning checks."""

    def clone(**updates):
        c = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
        for key, value in updates.items():
            OmegaConf.update(c, key, value, force_add=True)
        return c

    # Formal training config: omitted or null quotas default to 100/100; partial defaults other side.
    assert validate_mps_config(clone(mps={"enabled": True})) == (
        {"env": 100, "rollout": 100},
        None,
    )
    assert validate_mps_config(
        clone(mps={"enabled": True, "env_percentage": None, "rollout_percentage": 89})
    ) == ({"env": 100, "rollout": 89}, None)
    assert validate_mps_config(
        clone(**{"cluster.component_placement": {"actor,env,rollout": "0,1:0-1"}})
    ) == ({"env": 100, "rollout": 100}, (0, 1))

    # validate_cfg blocks mps.enabled=True unless allow_mps=True.
    with pytest.raises(ValueError, match="synchronous embodied training"):
        validate_cfg(clone(mps={"enabled": True}))

    # Invalid formal MPS configs.
    for bad in (
        {"cluster.num_nodes": 2},
        {"env.group_name": ""},
        {"env.group_name": "Rollout"},
        {"rollout.group_name": "Actor"},
        {"rollout.rollout_backend": "sglang"},
        {"mps.env_percentage": 0},
        {"mps.rollout_percentage": 101},
        {"mps.env_percentage": True},
        {
            "cluster.component_placement": {
                "actor,rollout": "0",
                "env": {"node_group": "node", "placement": "0"},
            }
        },
        {"cluster.component_placement": {"actor,env,rollout": "bad"}},
    ):
        with pytest.raises(ValueError):
            validate_mps_config(clone(**bad))

    # Auto-tuning works even when mps.enabled is False in the YAML.
    settings, gpu_indices = validate_auto_tuning(clone(**{"mps.enabled": False}))
    assert settings["min_percentage"] == 95 and gpu_indices is None

    # Auto-tuning-specific rejections.
    for bad in (
        {"env.train": None},
        {"env.train.envs": ["a", "b"]},
        {"env.train.max_steps_per_rollout_epoch": 0},
        {"algorithm.loss_type": "embodied_refl"},
        {"rollout.prefix_feature_model": "x"},
        {"rollout.rollout_backend": "phyai_engine"},
        {"runner.use_training_pipeline": True},
        {"runner.only_eval": True},
        {"reward.use_reward_model": True},
        {"rollout.pipeline_stage_num": 1},
        {"rollout.pipeline_stage_num": None},
        {"cluster.component_placement": {"actor,env": "0", "rollout": "1"}},
        {"mps.auto_tuning.min_percentage": 100},
        {"mps.auto_tuning.max_trials": 0},
        {"mps.auto_tuning.trial_timeout_s": 0},
    ):
        with pytest.raises(ValueError):
            validate_auto_tuning(clone(**bad))


def test_mps_host_prerequisite_guards_and_probe(
    config, fake_mps, fake_cuda, monkeypatch, tmp_path
):
    """Verify host prerequisite checks, long TMPDIR paths, and GPU subset probing."""
    # Long TMPDIR still produces a short UNIX socket path and ignores shell CUDA_VISIBLE_DEVICES.
    long_tmp = tmp_path / ("t" * 95)
    long_tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(long_tmp))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    res = discover_resources(tmp_path / "probe", 95)
    assert len(res["devices"]) == 2 and res["physical_sms"] == 108

    # Heterogeneous placed GPUs fail, while scoping to homogeneous GPU 0 succeeds.
    monkeypatch.setenv("FAKE_CUDA_HETEROGENEOUS", "1")
    with pytest.raises(ValueError, match="homogeneous"):
        discover_resources(tmp_path / "het_all", 95)
    assert (
        len(discover_resources(tmp_path / "het_g0", 95, gpu_indices=(0,))["devices"])
        == 1
    )
    monkeypatch.delenv("FAKE_CUDA_HETEROGENEOUS")

    # Non-NVIDIA, missing CLI binary, MIG, and pre-Volta checks.
    monkeypatch.setattr(
        AcceleratorUtil,
        "get_accelerator_type",
        staticmethod(lambda: AcceleratorType.NO_ACCEL),
    )
    with pytest.raises(RuntimeError, match="NVIDIA GPUs"):
        with managed_mps_context(config):
            pass
    monkeypatch.setattr(
        AcceleratorUtil,
        "get_accelerator_type",
        staticmethod(lambda: AcceleratorType.NV_GPU),
    )
    real_which = shutil.which
    monkeypatch.setattr("toolkits.auto_mps_tuning.mps.shutil.which", lambda _: None)
    with pytest.raises(RuntimeError, match="nvidia-smi"):
        with managed_mps_context(config):
            pass
    monkeypatch.setattr("toolkits.auto_mps_tuning.mps.shutil.which", real_which)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-1234")
    with pytest.raises(ValueError, match="MIG"):
        with managed_mps_context(config):
            pass
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    (fake_mps / "nvidia-smi").write_text(
        f"#!{sys.executable}\nprint('0, GPU-aaa, 8.0\\n1, GPU-bbb, 6.1')\n"
    )
    with pytest.raises(ValueError, match="Volta"):
        with managed_mps_context(config):
            pass
    # Scoping placement to GPU 0 ignores pre-Volta GPU 1, while OOB GPU index fails.
    scoped = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
    OmegaConf.update(scoped, "cluster.component_placement", {"actor,env,rollout": "0"})
    with managed_mps_context(scoped) as caps:
        assert caps == {"env": 100, "rollout": 100}
    OmegaConf.update(scoped, "cluster.component_placement", {"actor,env,rollout": "2"})
    with pytest.raises(ValueError, match="not found on host"):
        with managed_mps_context(scoped):
            pass


def test_daemon_shutdown_errors_and_client_drain(fake_mps, monkeypatch, caplog):
    """Verify quit error tolerance and SIGTERM/SIGKILL client draining."""
    real = __import__(
        "toolkits.auto_mps_tuning.mps", fromlist=["mps_control"]
    ).mps_control

    def failing_quit(env, cmd, **kwargs):
        if cmd == "quit":
            raise subprocess.TimeoutExpired("nvidia-cuda-mps-control", 10)
        return real(env, cmd, **kwargs)

    monkeypatch.setattr("toolkits.auto_mps_tuning.mps.mps_control", failing_quit)
    with caplog.at_level("WARNING"):
        with mps_session(fake_mps / "timeout", group_caps={"Env": 100}):
            pass
    assert "timed out" in caplog.text

    # Lingering client ignoring SIGTERM is terminated with SIGKILL before quit.
    monkeypatch.setattr("toolkits.auto_mps_tuning.mps.mps_control", real)
    monkeypatch.setattr("toolkits.auto_mps_tuning.mps._CLIENT_SHUTDOWN_GRACE_S", 0.05)
    monkeypatch.setattr("toolkits.auto_mps_tuning.mps._CLIENT_SHUTDOWN_TERM_S", 0.1)
    monkeypatch.setattr("toolkits.auto_mps_tuning.mps._CLIENT_SHUTDOWN_KILL_S", 0.5)
    client = None
    with mps_session(fake_mps / "drain", group_caps={"Env": 100}) as env:
        pipes = Path(json.loads(env[MPS_SESSION_ENV])["pipe_directory"])
        client = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
            ]
        )
        (pipes / "client").write_text(str(client.pid))
    assert client.wait(timeout=5) == -signal.SIGKILL
    started, stopped = _daemons(fake_mps / "commands.log")
    assert len(started) == 2 and stopped == [started[1]]


def test_managed_mps_context_and_calibration_teardown(config, fake_mps, monkeypatch):
    """Verify managed_mps_context env isolation/signals and run_calibration_trial teardown."""
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", "/stale/pipe")
    with managed_mps_context(config) as caps:
        assert caps == {"env": 100, "rollout": 100}
        assert os.environ["RAY_ADDRESS"] == "local"
        assert os.environ["CUDA_MPS_PIPE_DIRECTORY"] != "/stale/pipe"
        session = json.loads(os.environ[MPS_SESSION_ENV])
        assert session["groups"] == {"Env": 100, "Rollout": 100}
    assert os.environ["CUDA_MPS_PIPE_DIRECTORY"] == "/stale/pipe"
    assert MPS_SESSION_ENV not in os.environ and "RAY_ADDRESS" not in os.environ

    # SIGTERM inside managed_mps_context raises SystemExit(143), restores env, and quits daemon.
    with pytest.raises(SystemExit) as exc:
        with managed_mps_context(config):
            os.kill(os.getpid(), signal.SIGTERM)
    assert exc.value.code == 128 + signal.SIGTERM
    started, stopped = _daemons(fake_mps / "commands.log")
    assert len(started) == 2 and started == stopped

    # run_calibration_trial verifies MPS attachment and tears down Ray on SIGTERM.
    events = []
    monkeypatch.setitem(
        sys.modules,
        "ray",
        SimpleNamespace(
            is_initialized=lambda: True, shutdown=lambda: events.append("ray_shutdown")
        ),
    )

    class _Group:
        def __init__(self, name):
            self.name = name

        def verify_accelerator_runtime(self):
            return SimpleNamespace(wait=lambda: events.append(f"verify:{self.name}"))

    class _Runner:
        def __init__(self, **kwargs):
            pass

        def init_workers(self):
            events.append("init")

        def run(self):
            events.append("run")
            os.kill(os.getpid(), signal.SIGTERM)

    monkeypatch.setattr("toolkits.auto_mps_tuning.run_trial.CalibrationRunner", _Runner)
    monkeypatch.setenv(MPS_SESSION_ENV, "{}")
    cluster = SimpleNamespace(
        stop_distributed_log_collector=lambda: events.append("stop_log")
    )
    with pytest.raises(SystemExit) as exc:
        run_calibration_trial(
            cfg=config,
            cluster=cluster,
            actor=_Group("actor"),
            rollout=_Group("rollout"),
            env=_Group("env"),
        )
    assert exc.value.code == 143
    assert events == [
        "init",
        "verify:rollout",
        "verify:env",
        "run",
        "stop_log",
        "ray_shutdown",
    ]


@pytest.mark.parametrize(
    "mode", ["tuned", "native", "p1_faster", "p1_oom", "gpu_scoping"]
)
def test_tune_config_flows_and_placement_scoping(
    config, fake_mps, fake_cuda, monkeypatch, caplog, tmp_path, mode
):
    """Verify end-to-end tune_config decisions, recommendation.json, and GPU scoping."""
    monkeypatch.setenv("FAKE_MODE", mode)
    script = _write_fake_trial_script(
        tmp_path,
        r"""
mode = os.environ["FAKE_MODE"]
assert not cfg.mps.enabled
assert os.environ.get("RAY_ADDRESS") == "local"
caps = sess["groups"] if sess else None
p_stage = cfg.rollout.pipeline_stage_num
if p_stage == 1:
    if mode == "p1_oom":
        print("torch.cuda.OutOfMemoryError: CUDA out of memory", file=sys.stderr)
        sys.exit(1)
    w = 3.0 if mode == "p1_faster" else 12.0
    m = {"window_s": w, "service_s": {"rollout": 1.0, "env": 2.0}}
elif caps is None:
    m = {"window_s": 9.0 if mode == "native" else 11.0, "service_s": {"rollout": 3.0, "env": 6.0}}
else:
    q = caps["Rollout"]
    w = 10.0 if mode == "native" else (6.0 + 0.5 * abs(q - 97))
    m = {"window_s": w, "service_s": {"rollout": 2.0, "env": 5.0}}
(Path(cfg.runner.logger.log_path) / "measurement.json").write_text(json.dumps(m))
""",
    )
    if mode == "gpu_scoping":
        OmegaConf.update(
            config, "cluster.component_placement", {"actor,env,rollout": "0"}
        )
        (fake_mps / "nvidia-smi").write_text(
            f"#!{sys.executable}\nimport sys\n"
            "print('fake' if '--query-gpu=driver_version' in sys.argv else '0, GPU-aaa, 8.0\\n1, GPU-bbb, 6.1')\n"
        )
    with caplog.at_level("WARNING"):
        rec = tune_config(config, trial_script=script)

    rec_path = (
        Path(config.runner.logger.log_path) / "mps_tuning" / "recommendation.json"
    )
    assert json.loads(rec_path.read_text()) == rec
    started, stopped = _daemons(fake_mps / "commands.log")
    assert started and started == stopped

    if mode == "native":
        assert rec["reason"] == "native_faster_than_mps_100"
        assert rec["recommended_mps"] == {"enabled": False}
    elif mode == "p1_faster":
        assert rec["reason"] == "pipeline_1_faster"
        assert rec["recommended_pipeline_stage_num"] == 1
        assert rec["recommended_mps"] == {"enabled": False}
        assert "pipeline_stage_num=1" in caplog.text
    elif mode == "p1_oom":
        assert rec["reason"] == "mps_tuned"
        assert rec["pipeline_1_oom"] is True
        assert rec["recommended_mps"] == {
            "enabled": True,
            "env_percentage": 100,
            "rollout_percentage": 97,
        }
        assert "OOMed" in caplog.text
    else:
        assert rec["reason"] == "mps_tuned"
        assert rec["recommended_mps"] == {
            "enabled": True,
            "env_percentage": 100,
            "rollout_percentage": 97,
        }
        if mode == "gpu_scoping":
            visible = (fake_mps / "visible.log").read_text().splitlines()
            assert visible and all(v == "GPU-aaa" for v in visible)


def test_tune_config_sigterm_terminates_child_and_daemon(config, fake_mps, tmp_path):
    """Verify SIGTERM during tune_config terminates active trial child and quits MPS."""
    ready = tmp_path / "ready"
    script = _write_fake_trial_script(
        tmp_path,
        f"Path({str(ready)!r}).write_text('ok')\nimport time; time.sleep(60)\n",
    )
    cfg_path = tmp_path / "cfg.yaml"
    OmegaConf.save(config, cfg_path)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; from omegaconf import OmegaConf; "
            "from toolkits.auto_mps_tuning.tuning import tune_config; "
            f"tune_config(OmegaConf.load({str(cfg_path)!r}), trial_script=Path({str(script)!r}))",
        ],
        env=os.environ.copy(),
    )
    deadline = time.monotonic() + 15
    while not ready.exists() and time.monotonic() < deadline:
        assert proc.poll() is None
        time.sleep(0.05)
    assert ready.exists()
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=15) == 128 + signal.SIGTERM
    started, stopped = _daemons(fake_mps / "commands.log")
    assert started == stopped
