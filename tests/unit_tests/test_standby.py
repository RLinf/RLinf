# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Verify process handoff through native Ray actors and real process failures."""

import asyncio
import contextlib
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import ray

from rlinf.scheduler.standby import StandbyPool, StandbyProcess, StandbySlot


@pytest.fixture(scope="module")
def ray_runtime():
    """Own a small local Ray runtime unless another fixture already owns one."""
    owned = not ray.is_initialized()
    if owned:
        ray.init(
            num_cpus=4,
            include_dashboard=False,
            log_to_driver=False,
            _temp_dir=tempfile.mkdtemp(prefix="ray-standby-tests-"),
            object_store_memory=150 * 1024**2,
        )
    yield
    if owned:
        ray.shutdown()


def _environment() -> dict[str, str]:
    return {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}


def _wait_stopped(pid: int, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            state = Path(f"/proc/{pid}/stat").read_text().split(")", 1)[1].split()[0]
            if state == "Z":
                return
        except (FileNotFoundError, ProcessLookupError):
            return
        if time.monotonic() > deadline:
            pytest.fail(f"Process {pid} is still running")
        time.sleep(0.02)


def test_standby_outlives_calling_thread():
    """Background preparation must survive the thread that requested it."""
    with ThreadPoolExecutor(max_workers=1) as executor:
        spare = executor.submit(StandbyProcess, ["fractions"]).result()
    try:
        spare.wait()
        assert spare.ready
    finally:
        spare.close()
    assert not spare.ready
    _wait_stopped(spare.pid)


@pytest.mark.parametrize("exit_parent", [False, True])
def test_standby_cleans_initializer_subprocesses(tmp_path, exit_parent):
    """Both explicit closure and a crashed initializer release its children."""
    marker = tmp_path / "child.pid"
    (tmp_path / "child_initializer.py").write_text(
        "import subprocess, sys\n"
        "from pathlib import Path\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"Path({str(marker)!r}).write_text(str(child.pid))\n"
    )
    spare = StandbyProcess(
        ["child_initializer"], env_vars={"PYTHONPATH": str(tmp_path)}
    )
    try:
        spare.wait()
        child = int(marker.read_text())
        if exit_parent:
            os.kill(spare.pid, signal.SIGKILL)
        else:
            spare.close()
        _wait_stopped(child)
        _wait_stopped(spare.pid)
    finally:
        spare.close()


@pytest.mark.parametrize("async_actor", [False, True])
def test_native_actor_handoff_and_fresh_state(ray_runtime, async_actor):
    """Both actor kinds reuse imports and a PID while constructing fresh state."""

    class SyncActor:
        def __init__(self, value):
            self.value = value

        def state(self):
            return os.getpid(), self.value, "fractions" in sys.modules

    class AsyncActor:
        def __init__(self, value):
            self.value = value

        async def state(self):
            return os.getpid(), self.value, "fractions" in sys.modules

    actor_class = ray.remote(num_cpus=0)(AsyncActor if async_actor else SyncActor)
    environment = _environment()
    spare = StandbyProcess(["ray", "fractions"], env_vars=environment)
    actor = None
    try:
        spare.wait()
        actor = actor_class.options(
            name=f"standby-{uuid.uuid4().hex}",
            runtime_env={"py_executable": spare.command, "env_vars": environment},
        ).remote(ray.put(17))
        pid, value, preloaded = ray.get(actor.state.remote(), timeout=30)
        assert pid == spare.pid
        assert value == 17
        assert preloaded
        spare.close()
        spare.close()
        assert ray.get(actor.state.remote()) == (pid, value, preloaded)
    finally:
        if actor is not None:
            ray.kill(actor)
        spare.close()
    _wait_stopped(spare.pid)


@pytest.mark.parametrize(
    "unavailable", ["consumed", "import_failed", "environment", "not_ready", "cwd"]
)
def test_native_actor_cold_fallback(ray_runtime, unavailable, tmp_path):
    """A missing or incompatible spare must preserve normal actor behavior."""
    environment = _environment()
    environment["STANDBY_VALUE"] = "prepared"
    modules = ["fractions"]
    if unavailable == "import_failed":
        modules = ["rlinf_missing_standby_dependency"]
    elif unavailable == "not_ready":
        module = tmp_path / "slow_standby_import.py"
        module.write_text("import time\ntime.sleep(60)\n")
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(tmp_path), os.environ.get("PYTHONPATH", "")]
        )
        modules = ["slow_standby_import"]
    spare = StandbyProcess(
        modules,
        env_vars=environment,
        cwd=str(tmp_path) if unavailable == "cwd" else None,
    )
    actors = []

    @ray.remote(num_cpus=0)
    class Actor:
        def state(self):
            return os.getpid(), os.environ["STANDBY_VALUE"]

    try:
        if unavailable == "import_failed":
            with pytest.raises(RuntimeError):
                spare.wait()
        elif unavailable != "not_ready":
            spare.wait()
        actual_env = dict(environment)
        if unavailable == "environment":
            actual_env["STANDBY_VALUE"] = "changed"
        runtime_env = {"py_executable": spare.command, "env_vars": actual_env}
        if unavailable == "consumed":
            first = Actor.options(runtime_env=runtime_env).remote()
            actors.append(first)
            assert ray.get(first.state.remote(), timeout=30)[0] == spare.pid
        actor = Actor.options(runtime_env=runtime_env).remote()
        actors.append(actor)
        pid, value = ray.get(actor.state.remote(), timeout=30)
        assert pid != spare.pid
        assert value == actual_env["STANDBY_VALUE"]
    finally:
        for actor in actors:
            ray.kill(actor)
        spare.close()
    _wait_stopped(spare.pid)


@pytest.mark.parametrize("signum", [signal.SIGKILL, signal.SIGTERM])
def test_launcher_death_terminates_activated_child(tmp_path, signum):
    """Killing Ray's lightweight launcher cannot orphan its activated child."""
    target = tmp_path / "wait.py"
    target.write_text(
        "import signal\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        'print("ready", flush=True)\nsignal.pause()\n'
    )
    environment = {**_environment(), "RAY_JOB_ID": "", "RAY_RAYLET_PID": ""}
    spare = StandbyProcess([], env_vars=environment)
    launcher = None
    try:
        spare.wait()
        launcher = subprocess.Popen(
            [*shlex.split(spare.command), str(target)],
            stdout=subprocess.PIPE,
            text=True,
            env={**os.environ, **environment},
        )
        assert launcher.stdout.readline() == "ready\n"
        launcher.send_signal(signum)
        launcher.wait(timeout=2)
        _wait_stopped(spare.pid, timeout=2)
    finally:
        if launcher is not None and launcher.poll() is None:
            launcher.kill()
            launcher.wait()
        spare.close()


def test_pool_replenishes_after_external_actor_kills(ray_runtime):
    """Each recovery consumes a fresh process, and pool closure spares actors."""
    pool = ray.remote(num_cpus=0)(StandbyPool).remote()
    environment = _environment()

    @ray.remote(num_cpus=0)
    class Actor:
        def __init__(self, version):
            self.version = version

        def state(self):
            return os.getpid(), self.version

    actor = None
    pids = []
    try:
        for version in range(3):
            ray.get(pool.prepare.remote("actor", ["fractions"], environment))
            pid = ray.get(pool.wait.remote("actor"))
            command = ray.get(pool.take.remote("actor", environment))
            assert ray.get(pool.take.remote("actor", environment)) is None
            if actor is not None:
                ray.kill(actor)
            actor = Actor.options(
                runtime_env={"py_executable": command, "env_vars": environment}
            ).remote(version)
            assert ray.get(actor.state.remote(), timeout=30) == (pid, version)
            pids.append(pid)
        ray.get(pool.close.remote(["actor"]))
        ray.kill(pool)
        pool = None
        assert ray.get(actor.state.remote()) == (pids[-1], 2)
    finally:
        if actor is not None:
            ray.kill(actor)
        if pool is not None:
            with contextlib.suppress(ray.exceptions.RayError):
                ray.get(pool.close.remote(["actor"]))
            ray.kill(pool)
    assert len(set(pids)) == 3
    for pid in pids:
        _wait_stopped(pid)


def test_pool_death_reclaims_unused_process(ray_runtime):
    """Unused children die with the pool even when Ray skips Python cleanup."""
    pool = ray.remote(num_cpus=0)(StandbyPool).remote()
    try:
        ray.get(pool.prepare.remote("unused", ["fractions"], _environment()))
        pid = ray.get(pool.wait.remote("unused"))
    finally:
        ray.kill(pool)
    _wait_stopped(pid)


@pytest.mark.parametrize("preinitialize", [False, True])
def test_gpu_actor_initializes_cuda_after_handoff(ray_runtime, tmp_path, preinitialize):
    """Preloading torch must leave native GPU placement and allocation usable."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("Requires a CUDA GPU")
    environment = {"CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "1"}
    modules = ["torch"]
    if preinitialize:
        (tmp_path / "standby_cuda_import.py").write_text(
            "import torch\ntorch.cuda.init()\n"
        )
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(tmp_path), os.environ.get("PYTHONPATH", "")]
        )
        modules = ["standby_cuda_import"]
    spare = StandbyProcess(modules, env_vars=environment)

    @ray.remote(num_cpus=0, num_gpus=1)
    class Actor:
        def __init__(self):
            import torch

            self.value = torch.tensor([17], device="cuda")

        def state(self):
            return os.getpid(), self.value.item(), self.value.device.index

    actor = None
    try:
        spare.wait()
        actor = Actor.options(
            runtime_env={"py_executable": spare.command, "env_vars": environment}
        ).remote()
        assert ray.get(actor.state.remote(), timeout=30) == (spare.pid, 17, 0)
    finally:
        if actor is not None:
            ray.kill(actor)
        spare.close()
    _wait_stopped(spare.pid)


def test_standby_runs_initializer_before_becoming_ready(tmp_path):
    """Explicit startup hooks finish in the spare before an actor claims it."""
    marker = tmp_path / "initialized"
    (tmp_path / "standby_initializer.py").write_text(
        "import os\nfrom pathlib import Path\n"
        "def prepare():\n"
        "    Path(os.environ['INITIALIZER_MARKER']).write_text(str(os.getpid()))\n"
    )
    spare = StandbyProcess(
        ["standby_initializer:prepare"],
        env_vars={"PYTHONPATH": str(tmp_path), "INITIALIZER_MARKER": str(marker)},
    )
    try:
        spare.wait()
        assert int(marker.read_text()) == spare.pid
    finally:
        spare.close()
    _wait_stopped(spare.pid)


def test_standby_reports_invalid_initializer():
    """A failed preload hook cannot expose a partially initialized spare."""
    spare = StandbyProcess(["fractions:missing_initializer"])
    try:
        with pytest.raises(RuntimeError, match="missing_initializer"):
            spare.wait()
        assert not spare.ready
    finally:
        spare.close()
    _wait_stopped(spare.pid)


def test_standby_slot_retires_only_unused_processes():
    retired = []
    slot = StandbySlot(lambda process: process != "dead", retired.append)
    slot.prepare("unused")
    slot.prepare("dead")
    assert slot.take() is None
    slot.prepare("ready")
    assert slot.take() == "ready"
    assert slot.take() is None
    slot.close()
    assert retired == ["unused", "dead"]


def test_standby_replenishment_is_shared_and_cancellable():
    """An interrupted waiter or a second request must not replace a warming slot."""

    async def check():
        created, retired = [], []
        slot = StandbySlot(lambda process: True, retired.append)
        parked = asyncio.Event()

        def spawn():
            created.append(object())
            return created[-1]

        async def warmup(process):
            await parked.wait()

        slot.replenish(spawn, warmup)
        waiter = asyncio.create_task(slot.wait())
        await asyncio.sleep(0)
        slot.replenish(spawn, warmup)
        assert len(created) == 1 and slot.take() is None
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        parked.set()
        await slot.wait()
        assert slot.take() is created[0]

        parked.clear()
        slot.replenish(spawn, warmup)
        await asyncio.sleep(0)
        await slot.aclose()
        assert retired == [created[1]]
        assert slot.take() is None

    asyncio.run(check())


def test_standby_replenishment_retries_failed_warmup():
    """A failed warmup retires only its candidate, and the slot stays usable."""

    async def check():
        retired = []
        slot = StandbySlot(lambda process: True, retired.append)

        async def warmup(process):
            if process == "first":
                raise RuntimeError("warmup failed")

        slot.replenish(lambda: "first", warmup)
        with pytest.raises(RuntimeError, match="warmup failed"):
            await slot.wait()
        slot.replenish(lambda: "second", warmup)
        await slot.wait()
        assert slot.take() == "second"
        await slot.aclose()
        assert retired == ["first"]

    asyncio.run(check())
