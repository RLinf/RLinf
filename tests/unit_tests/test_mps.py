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
import threading
import time
from contextlib import nullcontext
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
from rlinf.scheduler.worker.worker import Worker
from toolkits.auto_mps_tuning.measurement import run_mps
from toolkits.auto_mps_tuning.mps import disabled_mps_environment, mps_session
from toolkits.auto_mps_tuning.tuning import (
    discover_resources,
    launch_config,
    quota_levels,
    search_pair,
    tune_before_training,
    validate_pair,
    validate_tuning,
)


def test_search_and_validation():
    # Index-based stepping on A100 grid and across non-uniform / 1%-spaced gaps.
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

    # Plateau direct comparison, neighbor validation, and max_trials=1 reuse.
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
    for k in [k for k in os.environ if k.startswith("CUDA_MPS_")]:
        monkeypatch.delenv(k)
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


def test_worker_routing_and_cluster_allocate(fake_mps, monkeypatch):
    assert MPS_SESSION_ENV == Cluster.get_full_env_var_name(ClusterEnvVar.MPS_SESSION)
    assert "RAY_ADDRESS" not in disabled_mps_environment(fake_mps)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    previous = dict(os.environ)
    with mps_session(fake_mps, group_caps={"Env": 80}) as base_env:
        assert dict(os.environ) == previous and "RAY_ADDRESS" not in base_env
        sess = json.loads(base_env[MPS_SESSION_ENV])
        pipes = Path(sess["pipe_directory"])
        no_cuda = {k: v for k, v in base_env.items() if k != "CUDA_VISIBLE_DEVICES"}
        assert NvidiaGPUManager.get_worker_env_vars(base_env) == {}
        assert (
            NvidiaGPUManager.get_worker_env_vars({**no_cuda, "GROUP_NAME": "Env"}) == {}
        )
        assert (
            NvidiaGPUManager.get_worker_env_vars(
                {**no_cuda, "GROUP_NAME": "Env", "CUDA_VISIBLE_DEVICES": ""}
            )
            == {}
        )
        assert (
            AcceleratorUtil.get_worker_env_vars(
                AcceleratorType.NO_ACCEL,
                {**no_cuda, "GROUP_NAME": "Env", "CUDA_VISIBLE_DEVICES": "0"},
            )
            == {}
        )

        for group, active in (("Env", True), ("Actor", False)):
            env = {**base_env, "GROUP_NAME": group, "CUDA_VISIBLE_DEVICES": "1,0"}
            ov = AcceleratorUtil.get_worker_env_vars(AcceleratorType.NV_GPU, env)
            env.update(ov)
            assert bool(ov) is active
            if active:
                assert ov["CUDA_VISIBLE_DEVICES"] == "GPU-bbb,GPU-aaa"
                assert ov["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "80"
                (pipes / "client").write_text(str(os.getpid()))
            with monkeypatch.context() as w:
                for k, v in env.items():
                    w.setenv(k, v)
                assert NvidiaGPUManager.get_visible_devices() == [1, 0]
                Worker.verify_accelerator_runtime(
                    SimpleNamespace(_accelerator_type=AcceleratorType.NV_GPU)
                )
                Worker.verify_accelerator_runtime(
                    SimpleNamespace(_accelerator_type=AcceleratorType.NO_ACCEL)
                )

        with monkeypatch.context() as w:
            w.setenv(MPS_SESSION_ENV, base_env[MPS_SESSION_ENV])
            w.setenv("GROUP_NAME", "Env")
            w.setenv("CUDA_MPS_PIPE_DIRECTORY", str(fake_mps / "missing"))
            with pytest.raises(
                RuntimeError, match="missing an active CUDA_MPS_PIPE_DIRECTORY"
            ):
                AcceleratorUtil.verify_worker_runtime(AcceleratorType.NV_GPU)

        # Cluster.allocate single-node & accelerator guards + explicit_env_keys.
        cap = {}
        fake_actor = SimpleNamespace(
            options=lambda **kw: SimpleNamespace(
                remote=lambda *a, **k: cap.update(env=kw["runtime_env"]["env_vars"])
            )
        )
        monkeypatch.setattr(
            "rlinf.scheduler.cluster.cluster.ray.remote", lambda _: fake_actor
        )
        ng = SimpleNamespace(
            label="d",
            get_node_env_vars=lambda _: {},
            get_node_python_interpreter_path=lambda _: None,
        )
        d_env = {
            **base_env,
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "80",
            "CUDA_MPS_LOG_DIRECTORY": sess["log_directory"],
        }
        for n_nodes, accel, expect in (
            (1, AcceleratorType.NV_GPU, True),
            (2, AcceleratorType.NV_GPU, False),
            (1, AcceleratorType.NO_ACCEL, False),
        ):
            nodes = [
                SimpleNamespace(
                    node_rank=r,
                    alive=True,
                    ray_id=f"{r + 1:056x}",
                    accelerator_type=accel,
                    env_vars=dict(base_env),
                    default_env_vars=dict(d_env),
                    python_interpreter_path=sys.executable,
                    node_ip="127.0.0.1",
                    profiler_backends=[],
                )
                for r in range(n_nodes)
            ]
            cl = Cluster.__new__(Cluster)
            cl._cluster_cfg = cl._ray_code_sync_fragment = (
                cl._distributed_log_collector
            ) = None
            cl._runtime_code_sync_strip_roots = ()
            cl._get_node_state_from_manager = lambda ns=nodes: (ns, [ng], None)
            cl.modify_profile_context = lambda **kw: kw["python_interpreter_path"]
            cl.get_profiling_env_vars_for_worker = lambda **kw: {}
            w_env = {"GROUP_NAME": "Env"} | (
                {"CUDA_VISIBLE_DEVICES": "0"} if accel == AcceleratorType.NV_GPU else {}
            )
            cl.allocate(object, "Env:0", 0, 0, 1, w_env, "d", True, (), {})
            assert (cap["env"].get("CUDA_MPS_PIPE_DIRECTORY") == str(pipes)) is expect
            if expect:
                assert cap["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-aaa"
                assert cap["env"]["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "80"
    assert dict(os.environ) == previous and not pipes.exists()

    with monkeypatch.context() as w:
        w.setenv(MPS_SESSION_ENV, "not-json")
        w.setenv("CUDA_VISIBLE_DEVICES", "1,0")
        assert NvidiaGPUManager.get_visible_devices() == [1, 0]


def test_daemon_shutdown_errors_and_client_drain(fake_mps, monkeypatch, caplog):
    import toolkits.auto_mps_tuning.mps as mps_mod

    orig_run = subprocess.run
    for exc, msg, fails in (
        (
            subprocess.TimeoutExpired(["nvidia-cuda-mps-control"], 60),
            "timed out",
            False,
        ),
        (
            subprocess.CalledProcessError(1, ["nvidia-cuda-mps-control"]),
            "shutdown failed",
            True,
        ),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(
                subprocess,
                "run",
                lambda cmd, **kw: (
                    (_ for _ in ()).throw(exc)
                    if cmd == ["nvidia-cuda-mps-control"]
                    and kw.get("input") == "quit\n"
                    else orig_run(cmd, **kw)
                ),
            )
            with pytest.raises(RuntimeError, match="boom") if fails else nullcontext():
                with mps_session(fake_mps, group_caps={"Env": 80}) as env:
                    pipes = Path(json.loads(env[MPS_SESSION_ENV])["pipe_directory"])
                    if fails:
                        raise RuntimeError("boom")
            assert msg in caplog.text and not pipes.parent.exists()

    for k, v in (
        ("_CLIENT_SHUTDOWN_GRACE_S", 0.05),
        ("_CLIENT_SHUTDOWN_TERM_S", 0.25),
        ("_CLIENT_SHUTDOWN_KILL_S", 0.25),
        ("_CLIENT_POLL_INTERVAL_S", 0.02),
    ):
        monkeypatch.setattr(mps_mod, k, v)
    code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ok', flush=True); time.sleep(60)"
    proc = None
    try:
        with mps_session(fake_mps, group_caps={"Env": 80}) as env:
            pipes = Path(json.loads(env[MPS_SESSION_ENV])["pipe_directory"])
            c_env = dict(os.environ, CUDA_MPS_PIPE_DIRECTORY=str(pipes))
            proc = subprocess.Popen(
                [sys.executable, "-c", code],
                stdout=subprocess.PIPE,
                env=c_env,
                text=True,
            )
            assert proc.stdout.readline().strip() == "ok"
        assert proc.wait(timeout=5) == -signal.SIGKILL
        assert "sending SIGTERM" in caplog.text and "sending SIGKILL" in caplog.text
        assert not pipes.parent.exists()
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()


@pytest.mark.parametrize(
    "outcome", ["error", "sigterm", "sigint_sigterm", "sigterm_sigint"]
)
def test_run_mps_dispatch_and_teardown(monkeypatch, outcome):
    events = []
    tid = threading.get_ident()

    def group(name, fail=False):
        def h(tag, err=False):
            def wait():
                events.append(tag)
                if outcome == "sigterm_sigint" and tag == "s:rw":
                    signal.pthread_kill(tid, signal.SIGINT)
                if err:
                    raise RuntimeError(tag)

            return SimpleNamespace(wait=wait)

        return SimpleNamespace(
            verify_accelerator_runtime=lambda: h(f"v:{name}"),
            stop=lambda: h(f"s:{name}", fail),
        )

    def runner_cls(**kw):
        events.append(("cls", sorted(kw)))

        def run():
            events.append("run")
            try:
                if outcome == "error":
                    raise RuntimeError("boom")
                if outcome == "sigint_sigterm":
                    sigs = {signal.SIGINT, signal.SIGTERM}
                    signal.pthread_sigmask(signal.SIG_BLOCK, sigs)
                    try:
                        signal.pthread_kill(tid, signal.SIGINT)
                        signal.pthread_kill(tid, signal.SIGTERM)
                    finally:
                        signal.pthread_sigmask(signal.SIG_UNBLOCK, sigs)
                    return
                signal.pthread_kill(tid, signal.SIGTERM)
            finally:
                events.append("finish")

        return SimpleNamespace(init_workers=lambda: events.append("init"), run=run)

    monkeypatch.setitem(
        sys.modules,
        "ray",
        SimpleNamespace(
            is_initialized=lambda: True, shutdown=lambda: events.append("ray")
        ),
    )
    monkeypatch.setenv(MPS_SESSION_ENV, "{}")
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)
    cfg = OmegaConf.create({"mps": {"enabled": False, "managed": True}})
    ctx = {
        "error": pytest.raises(RuntimeError, match="boom"),
        "sigterm": pytest.raises(SystemExit),
        "sigint_sigterm": pytest.raises(KeyboardInterrupt),
        "sigterm_sigint": pytest.raises(SystemExit),
    }[outcome]
    with ctx as exc:
        run_mps(
            cfg=cfg,
            cluster=SimpleNamespace(
                stop_distributed_log_collector=lambda: (
                    events.append("log"),
                    signal.pthread_kill(tid, signal.SIGTERM)
                    if outcome == "error"
                    else None,
                )
            ),
            runner_cls=runner_cls,
            runner_kwargs={
                "cfg": cfg,
                "actor": group("a"),
                "rollout": group("r"),
                "env": group("e"),
                "reward": None,
                "session_server": "s",
                "session_router": "rt",
            },
            aux_groups=(group("rw", True), group("rt"), None),
        )
    assert (outcome not in {"sigterm", "sigterm_sigint"} or exc.value.code == 143) and (
        signal.getsignal(signal.SIGTERM) == prev_sigterm
        and signal.getsignal(signal.SIGINT) == prev_sigint
    )
    assert events == [
        (
            "cls",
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
        "init",
        "v:r",
        "v:e",
        "run",
        "finish",
        "s:rw",
        "s:rt",
        "log",
        "ray",
    ]


def test_validate_tuning_guards(config):
    def clone(**updates):
        c = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
        for k, v in updates.items():
            OmegaConf.update(c, k, v, merge=False)
        return c

    for key, val, pat in [
        ("algorithm.loss_type", "embodied_art", "embodied_art"),
        ("algorithm.loss_type", "embodied_refl", "embodied_refl"),
        ("algorithm.loss_type", "supermimic", "supermimic"),
        ("algorithm.loss_type", "prefix_off_policy", "prefix_off_policy"),
        ("algorithm.loss_type", "rlt_ac", "rlt_ac"),
        ("algorithm.loss_type", "rlt_td3", "rlt_td3"),
        (
            "rollout.prefix_feature_model",
            {"model_path": "/tmp/p"},
            "prefix_feature_model",
        ),
        ("rollout.rlt_feature_model", {"model_path": "/tmp/r"}, "rlt_feature_model"),
        ("rollout.rollout_backend", "phyai", "huggingface"),
        ("env.train.envs", [{"name": "a"}], "single-env"),
    ]:
        c = clone(**{key: val})
        with pytest.raises(ValueError, match=pat):
            validate_tuning(c)
        c.mps.rollout_percentage = 85
        assert validate_tuning(c) == ({"env": 100, "rollout": 85}, None)

    for key, val, pat in [
        ("rollout.rollout_backend", "sglang", "sglang"),
        ("env.group_name", None, "non-empty"),
        ("rollout.group_name", " ", "non-empty"),
    ]:
        for extra in ({}, {"mps.rollout_percentage": 85}):
            with pytest.raises(ValueError, match=pat):
                validate_tuning(clone(**{key: val, **extra}))

    with pytest.raises(ValueError, match="only_eval") as exc:
        validate_tuning(clone(**{"runner.only_eval": True}))
    assert "fixed" not in str(exc.value).lower()

    for key, val, pat in [
        ("mps.env_percentage", 0, "mps.env_percentage"),
        ("mps.env_percentage", True, "mps.env_percentage"),
        ("mps.auto_tuning.min_percentage", 100, "min_percentage"),
        ("mps.auto_tuning.max_trials", 0, "max_trials"),
        ("mps.auto_tuning.trial_timeout_s", float("nan"), "trial_timeout_s"),
        ("mps.auto_tuning.trial_timeout_s", float("inf"), "trial_timeout_s"),
        ("rollout.pipeline_stage_num", None, "pipeline stages"),
        ("env.train", None, "env.train"),
        ("env.train", {}, "max_steps_per_rollout_epoch"),
    ]:
        with pytest.raises(ValueError, match=pat):
            validate_tuning(clone(**{key: val}))

    # Omitted pipeline_stage_num raises ValueError (not ConfigAttributeError); fixed quota allows env.train=None.
    no_stage = clone()
    del no_stage.rollout["pipeline_stage_num"]
    with pytest.raises(ValueError, match="pipeline stages"):
        validate_tuning(no_stage)
    assert validate_tuning(
        clone(**{"env.train": None, "mps.rollout_percentage": 85})
    ) == (
        {"env": 100, "rollout": 85},
        None,
    )

    # Equivalent colocated placements normalize to the same GPU set; mismatched/invalid ones fail.
    for placement in [
        {"env": 0, "rollout": "0"},
        {"env": "0-1", "rollout": "0,1"},
        {"env": "0, 1", "rollout": "0,1"},
        {"env": "1,0", "rollout": "0,1"},
        {"env": "0-1:0-3", "rollout": "0,1"},
        {"env": {"placement": "0-1"}, "rollout": "0,1"},
    ]:
        caps, settings = validate_tuning(
            clone(**{"cluster.component_placement": placement})
        )
        assert caps is None and settings is not None

    for placement in [
        {"env": "0", "rollout": "1"},
        {"env": "0", "rollout": "all"},
        {"env": "3-1", "rollout": "3-1"},
        {
            "env": {"node_group": "node", "placement": "0"},
            "rollout": {"node_group": "node", "placement": "0"},
        },
    ]:
        with pytest.raises(ValueError):
            validate_tuning(clone(**{"cluster.component_placement": placement}))

    # Fixed MPS mode also rejects node_group: node on either env or rollout.
    for placement, quota_key in [
        (
            {"env": {"node_group": "node", "placement": "0"}, "actor,rollout": 0},
            "mps.rollout_percentage",
        ),
        (
            {"env": {"node_group": "node", "placement": "0"}, "actor,rollout": "all"},
            "mps.rollout_percentage",
        ),
        (
            {"actor,env": 0, "rollout": {"node_group": "node", "placement": "0"}},
            "mps.env_percentage",
        ),
    ]:
        with pytest.raises(ValueError, match="no GPU placement"):
            validate_tuning(
                clone(**{"cluster.component_placement": placement, quota_key: 80})
            )

    # Direct validate_cfg callers (async/offline/eval entry points) reject mps.enabled=True.
    with pytest.raises(ValueError, match="train_embodied_agent.py"):
        validate_cfg(clone())


def test_probe_ignores_visible_mask_and_long_paths(
    fake_mps, fake_cuda, monkeypatch, tmp_path
):
    long_log = tmp_path / ("a" * 60) / ("b" * 60) / "mps_tuning" / "resource_probe"
    long_tmp = tmp_path / ("t" * 60) / ("u" * 60)
    long_log.mkdir(parents=True)
    long_tmp.mkdir(parents=True)
    monkeypatch.setenv("TMPDIR", str(long_tmp))
    monkeypatch.setattr("tempfile.tempdir", None)

    dp = disabled_mps_environment(long_log)["CUDA_MPS_PIPE_DIRECTORY"]
    assert len(os.fsencode(dp)) <= 90 and not Path(dp).exists()
    with mps_session(long_log, group_caps={"Env": 80}) as env:
        pipes = Path(json.loads(env[MPS_SESSION_ENV])["pipe_directory"])
        assert len(os.fsencode(str(pipes))) <= 90 and pipes.is_dir()
    assert not pipes.parent.exists()

    for mask in ("", "1"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        res = discover_resources(long_log, 95)
        assert len(res["devices"]) == 2 and res["sm_by_percentage"][100] == 108


@pytest.mark.parametrize(
    "mode",
    ["auto", "native", "fixed_env", "trial_failure", "p1_faster", "p1_oom", "p1_error"],
)
def test_launcher_process_flow(config, fake_mps, fake_cuda, monkeypatch, caplog, mode):
    """Exercise calibration orchestration, pipeline=1 validation, and daemon lifetimes."""
    monkeypatch.setenv("FAKE_TRAINING_MODE", mode)
    (fake_mps / "inherited").mkdir()
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", str(fake_mps / "inherited"))
    monkeypatch.setenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "40")
    if mode == "fixed_env":
        config.mps.env_percentage = 80

    log_dir = Path(config.runner.logger.log_path)
    stale = log_dir / "mps_tuning" / "01-native-rollout100-env100"
    stale.mkdir(parents=True)
    (stale / "stale.txt").write_text("old")
    (log_dir / "run_embodiment.log").write_text("keep")

    original, previous = OmegaConf.to_container(config, resolve=True), dict(os.environ)
    script = fake_mps / "training.py"
    script.write_text(r"""
import json, os, sys
from pathlib import Path
from omegaconf import OmegaConf
a = sys.argv
cfg = OmegaConf.load(Path(a[a.index("--config-path") + 1]) / (a[a.index("--config-name") + 1] + ".yaml"))
sess = json.loads(os.environ.get("RLINF_MPS_SESSION", "null"))
mode = os.environ["FAKE_TRAINING_MODE"]
assert os.environ.get("RAY_ADDRESS") == "local" and "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE" not in os.environ
assert cfg.env.train.video_base_dir == str(Path(cfg.runner.logger.log_path) / "video/train")
if cfg.mps.get("trial", False):
    if mode == "trial_failure" and sess:
        sys.exit(9)
    full = cfg.env.train.max_steps_per_rollout_epoch == 20
    if cfg.rollout.pipeline_stage_num == 1:
        assert sess is None and full
        if mode == "p1_oom":
            print("torch.OutOfMemoryError: CUDA out of memory", file=sys.stderr)
            sys.exit(1)
        if mode == "p1_error":
            print("unexpected error", file=sys.stderr)
            sys.exit(9)
        w = 8 if mode == "p1_faster" else 11
    else:
        q = sess["groups"]["Rollout"] if sess else 100
        w = 10 + (q - (99 if full else 97)) ** 2 / 100 if sess else (9 if mode == "native" else 11)
    (Path(cfg.runner.logger.log_path) / "measurement.json").write_text(json.dumps({"window_s": w, "service_s": {"rollout": 2, "env": 5}}))
else:
    assert not cfg.mps.enabled and cfg.mps.managed is (sess is not None)
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(
            {
                "session": sess,
                "pipe": os.environ["CUDA_MPS_PIPE_DIRECTORY"],
                "env": OmegaConf.to_container(cfg.env),
                "stage": cfg.rollout.pipeline_stage_num,
            }
        )
    )
    sys.exit(7)
""")
    if mode in ("trial_failure", "p1_error"):
        with pytest.raises(RuntimeError, match="exited 9.*run.log"):
            launch_config(config, script)
        assert not script.with_suffix(".json").exists()
    else:
        assert launch_config(config, script) == 7
        formal = json.loads(script.with_suffix(".json").read_text())
        want = {
            "auto": {"Env": 100, "Rollout": 99},
            "p1_oom": {"Env": 100, "Rollout": 99},
            "fixed_env": {"Env": 80, "Rollout": 100},
        }.get(mode)
        assert (formal["session"]["groups"] if formal["session"] else None) == want
        assert formal["stage"] == (1 if mode == "p1_faster" else 2)
        assert config.rollout.pipeline_stage_num == 2
        if mode == "p1_oom":
            assert "pipeline_stage_num=1 OOMed" in caplog.text
            assert "env.train.total_num_envs=16" in caplog.text
        if mode == "p1_faster":
            assert "disabling pipelining and MPS" in caplog.text
        assert not Path(formal["pipe"]).exists() and formal["env"] == original["env"]
    assert (
        dict(os.environ) == previous
        and (log_dir / "run_embodiment.log").read_text() == "keep"
    )
    if mode != "fixed_env":
        assert not (stale / "stale.txt").exists()
    if mode == "auto":
        root = log_dir / "mps_tuning"
        assert (root / "resource_probe/resources.json").exists() and len(
            list(root.glob("*/measurement.json"))
        ) == 10
    if (fake_mps / "commands.log").exists():
        recs = [
            line.split()
            for line in (fake_mps / "commands.log").read_text().splitlines()
        ]
        started = [p for p, *c in recs if c == ["-d"]]
        assert started == [p for p, *c in recs if c == ["quit"]] and all(
            not Path(p).exists() for p in started
        )


@pytest.mark.parametrize(
    ("sig", "pg"),
    [(signal.SIGINT, False), (signal.SIGINT, True), (signal.SIGTERM, False)],
)
def test_launch_config_signal_cleanup(config, fake_mps, tmp_path, sig, pg):
    """SIGINT, process-group SIGINT, and SIGTERM complete run_mps teardown and quit MPS."""
    config.mps.env_percentage, config.mps.rollout_percentage = 100, 80
    cfg_path, state_file, events_file, child = (
        tmp_path / "c.yaml",
        tmp_path / "s.json",
        tmp_path / "events.txt",
        tmp_path / "child.py",
    )
    OmegaConf.save(config, cfg_path)
    repo_root = str(Path(__file__).resolve().parents[2])
    wait_loop = (
        "hashlib.pbkdf2_hmac('sha256', b'k', b's', 1_000_000)"
        if pg
        else "time.sleep(0.05)"
    )
    child.write_text(
        f"import hashlib, json, os, sys, time\n"
        f"from pathlib import Path\n"
        f"from types import SimpleNamespace\n"
        f"sys.path.insert(0, {repo_root!r})\n"
        f"from omegaconf import OmegaConf\n"
        f"from toolkits.auto_mps_tuning.measurement import run_mps\n"
        f"events = Path({str(events_file)!r})\n"
        f"def log(tag, delay=0.0):\n"
        f"    if delay: time.sleep(delay)\n"
        f"    with events.open('a') as f: print(tag, file=f)\n"
        f"sys.modules['ray'] = SimpleNamespace(is_initialized=lambda: True, shutdown=lambda: log('ray'))\n"
        f"grp = SimpleNamespace(\n"
        f"    verify_accelerator_runtime=lambda: SimpleNamespace(wait=lambda: None),\n"
        f"    stop=lambda: SimpleNamespace(wait=lambda: log('aux', 0.15)),\n"
        f")\n"
        f"def runner_cls(**_kw):\n"
        f"    def run():\n"
        f"        tmp = Path({str(state_file)!r} + '.tmp')\n"
        f"        tmp.write_text(json.dumps({{'pid': os.getpid(), 'pipe': json.loads(os.environ['RLINF_MPS_SESSION'])['pipe_directory']}}))\n"
        f"        tmp.replace({str(state_file)!r})\n"
        f"        try:\n"
        f"            while True: {wait_loop}\n"
        f"        finally:\n"
        f"            log('finish')\n"
        f"    return SimpleNamespace(init_workers=lambda: None, run=run)\n"
        f"run_mps(\n"
        f"    cfg=OmegaConf.create({{'mps': {{'enabled': False, 'managed': True}}}}),\n"
        f"    cluster=SimpleNamespace(stop_distributed_log_collector=lambda: log('log', 0.15)),\n"
        f"    runner_cls=runner_cls,\n"
        f"    runner_kwargs={{'rollout': grp, 'env': grp}},\n"
        f"    aux_groups=(grp,),\n"
        f")\n"
    )
    code = (
        f"import sys; sys.path.insert(0, {repo_root!r}); "
        f"from pathlib import Path; from omegaconf import OmegaConf; "
        f"from rlinf.scheduler.hardware.accelerators.accelerator import AcceleratorType, AcceleratorUtil; "
        f"AcceleratorUtil.get_accelerator_type = staticmethod(lambda: AcceleratorType.NV_GPU); "
        f"from toolkits.auto_mps_tuning.tuning import launch_config; "
        f"raise SystemExit(launch_config(OmegaConf.load({str(cfg_path)!r}), Path({str(child)!r})))"
    )
    launcher = subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 30
        while not state_file.exists():
            assert launcher.poll() is None, launcher.stderr.read()
            assert time.monotonic() < deadline
            time.sleep(0.05)
        state = json.loads(state_file.read_text())
        pipes = Path(state["pipe"])
        if pg:
            time.sleep(0.02)
        (os.killpg if pg else os.kill)(launcher.pid, sig)
        rc = launcher.wait(timeout=15)
        assert rc == 143 if sig == signal.SIGTERM else rc != 0
        assert events_file.read_text().splitlines() == ["finish", "aux", "log", "ray"]
        assert not pipes.parent.exists()
        with pytest.raises(ProcessLookupError):
            os.kill(state["pid"], 0)
        recs = [
            line.split()
            for line in (fake_mps / "commands.log").read_text().splitlines()
        ]
        assert any(c == ["quit"] and p == str(pipes) for p, *c in recs)
    finally:
        if launcher.poll() is None:
            try:
                os.killpg(launcher.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            launcher.wait()


def test_mps_host_prerequisite_guards(config, fake_mps, monkeypatch, tmp_path):
    """Reject non-NVIDIA hosts, missing binaries, MIG, and pre-Volta GPUs before trials."""
    real_popen = subprocess.Popen
    popen_calls = []

    def guard_popen(cmd, *args, **kwargs):
        popen_calls.append(cmd)
        if not (isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "nvidia-smi"):
            raise AssertionError(f"must fail before launching {cmd!r}")
        return real_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", guard_popen)
    script = tmp_path / "train.py"

    for accel in (
        AcceleratorType.AMD_GPU,
        AcceleratorType.NPU,
        AcceleratorType.NO_ACCEL,
    ):
        monkeypatch.setattr(
            AcceleratorUtil,
            "get_accelerator_type",
            staticmethod(lambda a=accel: a),
        )
        for fixed in (False, True):
            cfg = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
            if fixed:
                cfg.mps.env_percentage = 80
            with pytest.raises(RuntimeError, match=accel.value):
                tune_before_training(cfg, tmp_path / "log", script)

    monkeypatch.setattr(
        AcceleratorUtil,
        "get_accelerator_type",
        staticmethod(lambda: AcceleratorType.NV_GPU),
    )
    real_which = shutil.which
    for missing in ("nvidia-smi", "nvidia-cuda-mps-control"):
        monkeypatch.setattr(
            shutil,
            "which",
            lambda name, m=missing: None if name == m else real_which(name),
        )
        for fixed in (False, True):
            cfg = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
            if fixed:
                cfg.mps.env_percentage = 80
            with pytest.raises(RuntimeError, match=missing):
                tune_before_training(cfg, tmp_path / "log", script)

    assert popen_calls == []
    monkeypatch.setattr(shutil, "which", real_which)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-GPU-123")
    for fixed in (False, True):
        cfg = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
        if fixed:
            cfg.mps.env_percentage = 80
        with pytest.raises(ValueError, match="MIG"):
            tune_before_training(cfg, tmp_path / "log", script)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    smi = fake_mps / "nvidia-smi"
    smi.write_text(f"#!{sys.executable}\nprint('0, GPU-aaa, 6.1')\n")
    smi.chmod(0o755)
    for fixed in (False, True):
        cfg = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
        if fixed:
            cfg.mps.env_percentage = 80
        with pytest.raises(ValueError, match="Volta"):
            tune_before_training(cfg, tmp_path / "log", script)


def test_gpu_placement_scoping(config, fake_mps, fake_cuda, monkeypatch, tmp_path):
    """Probing, prerequisite checks, and MPS daemon bind only placed GPUs."""
    monkeypatch.setenv("FAKE_CUDA_HETEROGENEOUS", "1")
    with pytest.raises(ValueError, match="homogeneous"):
        discover_resources(tmp_path / "all", 95)

    res = discover_resources(tmp_path / "g0", 95, gpu_indices=[0])
    assert len(res["devices"]) == 1 and res["sm_by_percentage"][100] == 108
    visible_log = fake_mps / "visible.log"
    assert visible_log.read_text().splitlines() == ["GPU-aaa"]

    script = fake_mps / "training_scoped.py"
    script.write_text(
        r"""
import json, os, sys
from pathlib import Path
from omegaconf import OmegaConf
a = sys.argv
cfg = OmegaConf.load(Path(a[a.index("--config-path") + 1]) / (a[a.index("--config-name") + 1] + ".yaml"))
sess = json.loads(os.environ.get("RLINF_MPS_SESSION", "null"))
if cfg.mps.get("trial", False):
    q = sess["groups"]["Rollout"] if sess else 100
    w = 10 + (q - 97) ** 2 / 100 if sess else 11
    (Path(cfg.runner.logger.log_path) / "measurement.json").write_text(
        json.dumps({"window_s": w, "service_s": {"rollout": 2, "env": 5}})
    )
else:
    Path(__file__).with_suffix(".json").write_text(json.dumps({"session": sess}))
"""
    )
    for fixed in (False, True):
        visible_log.unlink(missing_ok=True)
        cfg = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
        cfg.cluster.component_placement = {"actor,env,rollout": 0}
        cfg.runner.logger.log_path = str(tmp_path / f"run_{fixed}")
        if fixed:
            cfg.mps.env_percentage = 80
        assert launch_config(cfg, script) == 0
        out = json.loads(script.with_suffix(".json").read_text())
        assert out["session"]["devices"] == {"0": "GPU-aaa"}
        assert set(visible_log.read_text().splitlines()) == {"GPU-aaa"}

    monkeypatch.delenv("FAKE_CUDA_HETEROGENEOUS", raising=False)
    smi = fake_mps / "nvidia-smi"
    smi.write_text(
        f"#!{sys.executable}\nimport sys\n"
        "print('fake' if '--query-gpu=driver_version' in sys.argv else '0, GPU-aaa, 8.0\\n1, GPU-bbb, 6.1')\n"
    )
    smi.chmod(0o755)
    with pytest.raises(ValueError, match="Volta"):
        tune_before_training(config, tmp_path / "all_prevolta", script)

    scoped = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
    scoped.cluster.component_placement = {"actor,env,rollout": 0}
    scoped.mps.env_percentage = 80
    assert tune_before_training(scoped, tmp_path / "g0_prevolta", script) == (
        {"env": 80, "rollout": 100},
        None,
    )

    oob = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
    oob.cluster.component_placement = {"actor,env,rollout": 2}
    oob.mps.env_percentage = 80
    with pytest.raises(ValueError, match="not found on host"):
        tune_before_training(oob, tmp_path / "oob", script)
