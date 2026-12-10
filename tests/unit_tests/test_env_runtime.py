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

import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
import yaml
from aiohttp import web

from rlinf.envs import (
    EnvInstaller,
    EnvManifest,
    EnvPool,
    EnvRegistry,
    EnvServeConfig,
    EnvServer,
    ResourceSpec,
    RuntimeRegistry,
    StepResult,
)
from rlinf.envs.protocols import OpenEnvAdapter
from rlinf.envs.runtime import (
    CoWWorkspaceMixin,
    EnvdClient,
    LeaseSpec,
    RuntimeCapabilities,
    RuntimeDriver,
    RuntimeInstance,
)
from rlinf.envs.runtime.bwrap import BwrapRuntime
from rlinf.envs.runtime.nono import NonoRuntime
from rlinf.scheduler.transport import HTTPTransportServer


def test_env_manifest_yaml_and_external_registration_paths(tmp_path, monkeypatch):
    # 1. YAML manifest round-trip
    yaml_path = tmp_path / "manifest.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "name": "yaml_custom_env",
                "mode": "session",
                "runtime": "container",
                "fallback_runtimes": ["venv"],
                "image": "python:3.11-slim",
                "env_vars": {"FOO": "bar"},
                "resources": {"cpu": 2.0, "memory_mb": 2048},
            }
        ),
        encoding="utf-8",
    )
    loaded = EnvManifest.from_yaml(yaml_path)
    assert loaded.name == "yaml_custom_env"
    assert loaded.runtime == "container"
    assert loaded.fallback_runtimes == ("venv",)
    assert loaded.resources == ResourceSpec(cpu=2.0, memory_mb=2048)

    # 2. Declarative <dir>/registry.json registration (zero Python glue)
    env_dir = tmp_path / "rlinf-dir"
    env_dir.mkdir()
    (env_dir / "registry.json").write_text(
        json.dumps({"envs": {"yaml_custom_env": {"manifest": loaded.to_dict()}}}),
        encoding="utf-8",
    )
    resolved = EnvRegistry.get("yaml_custom_env", env_dir=env_dir)
    assert resolved.image == "python:3.11-slim"
    assert "yaml_custom_env" in EnvRegistry.list_envs(env_dir=env_dir)

    # 3. Decorator registration + duplicate guard
    try:

        @EnvRegistry.register("decorator_test_env", mode="vector", runtime="venv")
        class _DummySim:
            pass

        m = EnvRegistry.get("decorator_test_env")
        assert m.resolve_loader() is _DummySim
        with pytest.raises(ValueError, match="already registered"):
            EnvRegistry.register(m)
        EnvRegistry.register(m, force=True)
    finally:
        EnvRegistry.unregister("decorator_test_env")

    # 4. Out-of-tree RLINF_EXT_MODULE auto-discovery
    ext_mod_file = tmp_path / "my_ext_env_plugin.py"
    ext_mod_file.write_text(
        "from rlinf.envs.manifest import EnvManifest\n"
        "from rlinf.envs.registry import EnvRegistry\n"
        "def register():\n"
        "    EnvRegistry.register(EnvManifest(name='ext_module_env', mode='session', runtime='venv'), force=True)\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("RLINF_EXT_MODULE", "my_ext_env_plugin")
    try:
        ext_m = EnvRegistry.get("ext_module_env")
        assert ext_m.name == "ext_module_env"
        assert ext_m.runtime == "venv"
    finally:
        EnvRegistry.unregister("ext_module_env")

    # 5. Built-in and legacy embodied fallback
    assert EnvRegistry.get("maniskill").mode == "vector"
    assert EnvRegistry.get("python_sandbox").runtime == "nono"


def test_runtime_registry_probe_and_fallback_resolution():
    runtimes = RuntimeRegistry.list_runtimes()
    for name in ("venv", "nono", "bwrap", "container"):
        assert name in runtimes

    caps = RuntimeRegistry.probe_all()
    assert caps["venv"].available is True
    assert caps["venv"].supports_vectorized is True

    class _UnavailableDriver(RuntimeDriver):
        @classmethod
        def probe(cls) -> RuntimeCapabilities:
            return RuntimeCapabilities(
                isolation="os", available=False, reason="simulated missing kernel feat"
            )

        async def spawn(self, manifest, lease) -> RuntimeInstance:
            raise NotImplementedError

        async def destroy(self, instance) -> None:
            return None

    RuntimeRegistry.register("test_missing_rt", force=True)(_UnavailableDriver)
    try:
        manifest = EnvManifest(
            name="fallback_env",
            runtime="test_missing_rt",
            fallback_runtimes=("venv",),
        )
        chosen = RuntimeRegistry.resolve(manifest)
        assert chosen.name == "venv"

        with pytest.raises(RuntimeError, match="simulated missing kernel feat"):
            RuntimeRegistry.resolve(manifest, override="test_missing_rt")
    finally:
        RuntimeRegistry.unregister("test_missing_rt")


def test_nono_and_bwrap_command_builders(tmp_path):
    nono_denied = NonoRuntime.build_command(
        nono_bin="/usr/bin/nono",
        workdir=tmp_path,
        command="pytest -q",
        network=False,
    )
    assert "--net-deny" in nono_denied
    assert nono_denied[:4] == ["/usr/bin/nono", "run", "--allow", str(tmp_path)]

    nono_net = NonoRuntime.build_command(
        nono_bin="/usr/bin/nono",
        workdir=tmp_path,
        command=["python3", "-c", "print(1)"],
        network=True,
    )
    assert "--net-deny" not in nono_net
    assert nono_net[-3:] == ["python3", "-c", "print(1)"]

    bwrap_denied = BwrapRuntime.build_command(
        bwrap_bin="/usr/bin/bwrap",
        workdir=tmp_path,
        command="echo hi",
        network=False,
    )
    assert "--unshare-all" in bwrap_denied
    assert "--share-net" not in bwrap_denied

    bwrap_net = BwrapRuntime.build_command(
        bwrap_bin="/usr/bin/bwrap",
        workdir=tmp_path,
        command="echo hi",
        network=True,
    )
    assert "--share-net" in bwrap_net


def test_venv_runtime_exec_files_timeout_and_cow_fork(tmp_path):
    async def _run():
        driver = RuntimeRegistry.get("venv")()
        manifest = EnvManifest(
            name="unit_venv_env",
            mode="session",
            runtime="venv",
            env_vars={"RLINF_TEST_VAR": "hello_env"},
        )
        lease = LeaseSpec(lease_id="l1", scratch_root=tmp_path)
        inst = await driver.spawn(manifest, lease)
        try:
            assert await inst.health() is True

            # File I/O and path traversal guard
            await inst.put_file("sub/data.bin", b"\x00\x01payload")
            assert await inst.get_file("sub/data.bin") == b"\x00\x01payload"
            with pytest.raises(ValueError, match="escapes workspace"):
                await inst.put_file("../escape.txt", b"no")

            # Command execution with injected env vars
            res = await inst.exec(
                [
                    sys.executable,
                    "-c",
                    "import os; print(os.environ['RLINF_TEST_VAR'])",
                ]
            )
            assert res.exit_code == 0
            assert res.stdout.strip() == "hello_env"
            assert res.timed_out is False

            # Timeout kills entire process group cleanly
            timed = await inst.exec("sleep 10", timeout_s=0.15)
            assert timed.timed_out is True
            assert timed.exit_code != 0

            # CoW workspace fork isolates mutations
            fork_dir = CoWWorkspaceMixin.fork_workspace(
                inst.workdir, new_lease_id="l1-fork", scratch_root=tmp_path
            )
            assert (fork_dir / "sub" / "data.bin").read_bytes() == b"\x00\x01payload"
            (fork_dir / "sub" / "data.bin").write_bytes(b"mutated")
            assert await inst.get_file("sub/data.bin") == b"\x00\x01payload"
            CoWWorkspaceMixin.remove_workspace(fork_dir)
            assert not fork_dir.exists()
        finally:
            await driver.destroy(inst)
            assert not inst.workdir.exists()
            # Destroy must be idempotent
            await driver.destroy(inst)

    asyncio.run(_run())


def test_rust_envd_daemon_over_uds(tmp_path):
    cargo = shutil.which("cargo")
    if cargo is None:
        pytest.skip("cargo not available on this host")

    repo_root = Path(__file__).resolve().parents[2]
    cargo_toml = repo_root / "rlinf" / "envs" / "runtime" / "envd" / "Cargo.toml"
    target_dir = tmp_path / "cargo-target"
    subprocess.run(
        [
            cargo,
            "build",
            "--release",
            "--manifest-path",
            str(cargo_toml),
            "--target-dir",
            str(target_dir),
        ],
        check=True,
        capture_output=True,
    )
    envd_bin = target_dir / "release" / "rlinf-envd"
    assert envd_bin.is_file()

    uds_path = tmp_path / "envd.sock"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    proc = subprocess.Popen(
        [str(envd_bin), "--uds", str(uds_path), "--workspace", str(workspace)]
    )

    async def _run():
        client = EnvdClient(uds_path)
        assert await client.wait_ready(timeout_s=5.0) is True
        assert await client.health() is True

        target_file = str(workspace / "nested" / "blob.bin")
        raw = bytes(range(256))
        await client.put_file(target_file, raw)
        assert await client.get_file(target_file) == raw

        # Path outside workspace (including symlinks and dangling symlinks) must be denied.
        with pytest.raises(RuntimeError, match="escapes workspace|forbidden"):
            await client.get_file("/etc/passwd")
        with pytest.raises(RuntimeError, match="escapes workspace|forbidden"):
            await client.put_file(str(workspace / "../outside.txt"), b"no")

        ext_dir = tmp_path / "external_dir"
        ext_dir.mkdir()
        ext_keep = ext_dir / "keep.txt"
        ext_keep.write_text("keep", encoding="utf-8")
        os.symlink(ext_dir, workspace / "ext_link")
        os.symlink(tmp_path / "dangling_target.txt", workspace / "dangling_link")
        with pytest.raises(RuntimeError, match="escapes workspace|forbidden"):
            await client.get_file(str(workspace / "ext_link" / "keep.txt"))
        with pytest.raises(
            RuntimeError, match="unresolvable symlink|escapes workspace"
        ):
            await client.put_file(str(workspace / "dangling_link"), b"nope")

        # Concurrent exec calls must never lose exit codes to zombie reaping races.
        concurrent_res = await asyncio.gather(
            *(client.exec(f"echo job-{i}", cwd=str(workspace)) for i in range(6))
        )
        for i, res in enumerate(concurrent_res):
            assert res.exit_code == 0
            assert res.stdout.strip() == f"job-{i}"

        ok = await client.exec("echo out_msg; echo err_msg >&2", cwd=str(workspace))
        assert ok.exit_code == 0
        assert ok.stdout.strip() == "out_msg"
        assert ok.stderr.strip() == "err_msg"
        assert ok.timed_out is False

        # Background grandchild holding stdout pipe must not hang past timeout_s.
        bg = await client.exec(
            "sleep 60 & echo bg_ok", timeout_s=0.2, cwd=str(workspace)
        )
        assert bg.exit_code == 0
        assert "bg_ok" in bg.stdout
        assert bg.duration_s < 2.0

        # Background grandchild holding stdout pipe must be killed cleanly on timeout.
        timed = await client.exec("sleep 10 & wait", timeout_s=0.15, cwd=str(workspace))
        assert timed.timed_out is True
        assert timed.exit_code == -9
        assert timed.duration_s < 2.0

        # OP_TUNNEL forwards TCP/HTTP traffic to a localhost server.
        tunnel_server = HTTPTransportServer(host="127.0.0.1", port=0)

        async def _ping(request: web.Request):
            del request
            return {"tunneled": True}

        tunnel_server.add_json_route("GET", "/ping", _ping)
        async with tunnel_server:
            req = b"GET /ping HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
            raw_resp = await client.tunnel(tunnel_server.port, req, timeout_s=5.0)
            assert b'"tunneled": true' in raw_resp

        # OP_RESET clears workspace and unlinks symlinks without deleting external targets.
        await client.reset()
        assert workspace.is_dir()
        assert list(workspace.iterdir()) == []
        assert ext_keep.read_text(encoding="utf-8") == "keep"
        await client.shutdown()

    try:
        asyncio.run(_run())
        proc.wait(timeout=5.0)
        assert proc.returncode == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if uds_path.exists():
            os.unlink(uds_path)


class _FakeVectorSim:
    """In-memory batched tensor simulator exercising EnvPool's vector fast path."""

    def __init__(self, num_envs: int, obs_dim: int = 4) -> None:
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.state = torch.zeros((num_envs, obs_dim), dtype=torch.bfloat16)
        self.offloaded = False

    def reset(self, *, seed: int | None = None):
        del seed
        self.state = torch.ones((self.num_envs, self.obs_dim), dtype=torch.bfloat16)
        return {
            "rgb": torch.zeros((self.num_envs, 4, 4, 3), dtype=torch.uint8),
            "state": self.state,
        }

    def step(self, actions: torch.Tensor):
        self.state = self.state + actions.to(torch.bfloat16)
        rewards = self.state.float().sum(dim=-1)
        dones = torch.zeros(self.num_envs, dtype=torch.bool)
        return {"obs": self.state, "reward": rewards, "done": dones}

    def chunk_step(self, chunk_actions: torch.Tensor):
        obs_list = []
        rewards = []
        terms = []
        truncs = []
        infos = []
        for idx in range(chunk_actions.shape[1]):
            out = self.step(chunk_actions[:, idx])
            obs_list.append({"states": out["obs"]})
            rewards.append(out["reward"])
            terms.append(out["done"])
            truncs.append(out["done"])
            infos.append({"step": idx})
        return (
            obs_list,
            torch.stack(rewards, dim=1),
            torch.stack(terms, dim=1),
            torch.stack(truncs, dim=1),
            infos,
        )

    def update_reset_state_ids(self) -> None:
        self.reset_state_updates = getattr(self, "reset_state_updates", 0) + 1

    def offload(self) -> None:
        self.offloaded = True

    def onload(self) -> None:
        self.offloaded = False

    def close(self) -> None:
        pass


def test_unified_env_pool_vector_and_session_modes(tmp_path):
    EnvRegistry.register(
        "unit_vec_sim", loader=_FakeVectorSim, mode="vector", runtime="venv", force=True
    )
    try:
        # 1. Vector fast path via SyncEnvPool (.sync()) + pause/resume offload
        pool = EnvPool("unit_vec_sim", num_envs=4, dir=tmp_path, env_cfg={"obs_dim": 3})
        with pool.sync() as sync_pool:
            init_obs = sync_pool.reset(seed=42)
            assert init_obs["state"].dtype == torch.bfloat16
            assert init_obs["state"].shape == (4, 3)

            act = torch.full((4, 3), 2.0, dtype=torch.float32)
            out = sync_pool.step(act)
            assert torch.equal(
                out["obs"], torch.full((4, 3), 3.0, dtype=torch.bfloat16)
            )

            sync_pool.pause()
            assert pool._vec_env.offloaded is True
            sync_pool.resume()
            assert pool._vec_env.offloaded is False
    finally:
        EnvRegistry.unregister("unit_vec_sim")

    # 2. Session sandbox pool: warm standby, acquire, CoW fork, recycle, AND batched step
    async def _run_session():
        async with EnvPool(
            "python_sandbox",
            num_envs=4,
            runtime="venv",
            dir=tmp_path,
            scratch_dir=tmp_path / "scratch",
            warm_size=2,
        ) as sandbox_pool:
            assert sandbox_pool.warm_count == 2

            async with await sandbox_pool.acquire(task={"id": "t1"}) as env:
                assert sandbox_pool.warm_count == 1
                await env.put_file("seed.txt", b"base")
                step_res = await env.step({"cmd": "cat seed.txt"})
                assert step_res.observation["stdout"] == "base"
                assert step_res.reward == 1.0

                # 1-to-2 CoW fork preserves base file and isolates writes
                branches = await env.fork(n=2)
                assert len(branches) == 2
                try:
                    await branches[0].put_file("seed.txt", b"branch0")
                    b0 = await branches[0].get_file("seed.txt")
                    b1 = await branches[1].get_file("seed.txt")
                    assert b0 == b"branch0"
                    assert b1 == b"base"
                finally:
                    for b in branches:
                        await b.close()

            # Returned to warm standby pool on close with workspace wiped clean (no cross-episode leak)
            assert sandbox_pool.warm_count == 2
            async with await sandbox_pool.acquire(task={"id": "t2"}) as recycled:
                with pytest.raises(FileNotFoundError):
                    await recycled.get_file("seed.txt")

            # Concurrent start() is idempotent and concurrent fork() never deadlocks.
            await asyncio.gather(sandbox_pool.start(), sandbox_pool.start())
            s1 = await sandbox_pool.acquire()
            s2 = await sandbox_pool.acquire()
            try:
                fork_outcomes = await asyncio.gather(
                    s1.fork(2), s2.fork(2), return_exceptions=True
                )
                succeeded = [r for r in fork_outcomes if isinstance(r, list)]
                failed = [r for r in fork_outcomes if isinstance(r, RuntimeError)]
                assert len(succeeded) == 1
                assert len(failed) == 1
                for child in succeeded[0]:
                    await child.close()
            finally:
                await s1.close()
                await s2.close()

            # Same EnvPool also supports batched pool.step(actions)
            batch_res = await sandbox_pool.step(
                [{"cmd": f"echo lane-{i}"} for i in range(4)]
            )
            assert [r.observation["stdout"].strip() for r in batch_res] == [
                f"lane-{i}" for i in range(4)
            ]

    asyncio.run(_run_session())


def test_standalone_env_server_single_yaml_zero_pickle_and_reap(tmp_path):
    EnvRegistry.register(
        "unit_served_vec",
        loader=_FakeVectorSim,
        mode="vector",
        runtime="venv",
        force=True,
    )

    # Full training YAML with actor/rollout/algorithm that EnvServer must ignore.
    train_yaml = tmp_path / "train.yaml"
    train_yaml.write_text(
        yaml.safe_dump(
            {
                "actor": {"model": {"model_path": "/nonexistent/weight/path"}},
                "rollout": {"backend": "sglang"},
                "algorithm": {"adv_type": "grpo"},
                "cluster": {
                    "num_nodes": 2,
                    "component_placement": {"env": "env_nodes", "actor": "0-7"},
                },
                "env": {
                    "dir": str(tmp_path / "rlinf"),
                    "endpoint": "http://127.0.0.1:19876",
                    "train": {
                        "name": "unit_served_vec",
                        "num_envs": 4,
                        "obs_dim": 5,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    cfg = EnvServeConfig.from_yaml(train_yaml)
    assert cfg.env_name == "unit_served_vec"
    assert cfg.num_envs == 4
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 19876
    assert cfg.cluster_slice["env_placement"] == "env_nodes"

    async def _run():
        # 1. Served vector env over zero-pickle HTTP binary frames
        server = EnvServer.from_yaml(
            train_yaml, host="127.0.0.1", port=0, compression="lz4"
        )
        async with server:
            async with EnvPool(
                "unit_served_vec", num_envs=4, endpoint=server.url, compression="lz4"
            ) as client_pool:
                obs = await client_pool.reset()
                assert obs["state"].dtype == torch.bfloat16
                assert obs["state"].shape == (4, 5)

                out = await client_pool.step(torch.ones((4, 5), dtype=torch.float32))
                assert torch.equal(
                    out["obs"], torch.full((4, 5), 2.0, dtype=torch.bfloat16)
                )

                # Embodied chunk_step / update_reset_state_ids / set_is_start over zero-pickle HTTP
                (
                    obs_list,
                    c_rew,
                    c_term,
                    c_trunc,
                    infos_list,
                ) = await client_pool.chunk_step(
                    torch.ones((4, 2, 5), dtype=torch.float32)
                )
                assert len(obs_list) == 2
                assert c_rew.shape == (4, 2)
                assert c_term.shape == (4, 2)
                assert c_trunc.shape == (4, 2)
                assert len(infos_list) == 2
                await client_pool.update_reset_state_ids()
                await client_pool.set_is_start(True)
                assert getattr(server.pool._vec_env, "reset_state_updates", 0) == 1

                # SyncEnvPool must work safely even when invoked from inside an
                # already-running asyncio event loop (e.g. inside a Ray Worker).
                # Here we exercise SyncEnvPool from a thread with its own running
                # event loop (so it does not block the in-process server's loop).
                def _run_sync_inside_running_loop() -> None:
                    async def _nested() -> None:
                        with EnvPool(
                            "unit_served_vec", num_envs=4, endpoint=server.url
                        ).sync() as nested_sync:
                            nested_sync.is_start = True
                            n_obs_list, n_rew, _, _, _ = nested_sync.chunk_step(
                                torch.ones((4, 1, 5), dtype=torch.float32)
                            )
                            assert len(n_obs_list) == 1
                            assert n_rew.shape == (4, 1)
                            nested_sync.update_reset_state_ids()

                    asyncio.run(_nested())

                await asyncio.to_thread(_run_sync_inside_running_loop)

        # 2. Served session pool with remote exec/put_file/get_file/fork and automatic background reaping
        sandbox_pool = EnvPool(
            "python_sandbox",
            num_envs=4,
            runtime="venv",
            dir=tmp_path / "rlinf",
            scratch_dir=tmp_path / "scratch",
            warm_size=2,
        )
        sandbox_server = EnvServer(
            sandbox_pool,
            host="0.0.0.0",
            port=0,
            lease_ttl_s=0.12,
            reap_interval_s=0.04,
        )
        async with sandbox_server:
            endpoint = f"http://127.0.0.1:{sandbox_server.port}"
            async with EnvPool(
                "python_sandbox",
                num_envs=4,
                endpoint=endpoint,
                heartbeat_interval_s=0.0,
            ) as remote_pool:
                # Wildcard 0.0.0.0 bind must not redirect client away from its endpoint.
                sess = await remote_pool.acquire(task={"repo": "demo"})
                await sess.put_file("hello.bin", b"\x00remote\xff")
                assert await sess.get_file("hello.bin") == b"\x00remote\xff"
                exec_res = await sess.exec("echo remote_exec")
                assert exec_res.stdout.strip() == "remote_exec"

                res = await sess.step({"cmd": "echo remote_ok"})
                assert res.observation["stdout"].strip() == "remote_ok"

                # Simulate client crash without calling sess.close(): background reaper reclaims automatically.
                await asyncio.sleep(0.25)
                assert sandbox_pool.warm_count == 2
                remote_pool._active_sessions.clear()

                # Plain external HTTP/JSON client (no RLF1/SHM knowledge) works on
                # the exact same EnvServer routes (/acquire, /put_file, /get_file, /step, /release).
                import base64

                from rlinf.scheduler.transport import HTTPTransportClient

                async with HTTPTransportClient(endpoint) as raw_http:
                    lease_resp = await raw_http.post_json(
                        "/acquire", {"name": "python_sandbox", "client_id": "ext-curl"}
                    )
                    lid = lease_resp["lease_id"]
                    try:
                        await raw_http.post_json(
                            "/put_file",
                            {
                                "client_id": "ext-curl",
                                "lease_id": lid,
                                "rel_path": "note.txt",
                                "content": "plain-http-json",
                            },
                        )
                        got = await raw_http.post_json(
                            "/get_file",
                            {
                                "client_id": "ext-curl",
                                "lease_id": lid,
                                "rel_path": "note.txt",
                            },
                        )
                        assert base64.b64decode(got["content"]) == b"plain-http-json"
                        step_json = await raw_http.post_json(
                            "/step",
                            {
                                "client_id": "ext-curl",
                                "lease_id": lid,
                                "action": {"cmd": "cat note.txt"},
                            },
                        )
                        assert "__rlinf_step_result__" not in step_json
                        assert step_json["observation"]["stdout"] == "plain-http-json"
                        assert step_json["reward"] == 1.0
                    finally:
                        await raw_http.post_json("/release", {"lease_id": lid})

                # Remote batched reset/step reconstructs StepResult objects consistently.
                batch_reset = await remote_pool.reset()
                assert len(batch_reset) == 4
                assert all(isinstance(r, StepResult) for r in batch_reset)
                batch_step = await remote_pool.step(
                    [{"cmd": f"echo rlane-{i}"} for i in range(4)]
                )
                assert all(isinstance(r, StepResult) for r in batch_step)
                assert [r.observation["stdout"].strip() for r in batch_step] == [
                    f"rlane-{i}" for i in range(4)
                ]

    try:
        asyncio.run(_run())
    finally:
        EnvRegistry.unregister("unit_served_vec")


def test_openenv_adapter_and_manifest_parsing(tmp_path):
    openenv_yaml = tmp_path / "openenv.yaml"
    openenv_yaml.write_text(
        yaml.safe_dump(
            {
                "name": "echo_openenv",
                "image": "ghcr.io/openenv/echo:latest",
                "env": {"MODE": "test"},
            }
        ),
        encoding="utf-8",
    )
    manifest = OpenEnvAdapter.parse_yaml(openenv_yaml)
    assert manifest.name == "echo_openenv"
    assert manifest.runtime == "container"
    assert manifest.image == "ghcr.io/openenv/echo:latest"
    assert manifest.env_vars == {"MODE": "test"}

    async def _run():
        mock_openenv = HTTPTransportServer(host="127.0.0.1", port=0)
        steps = {"count": 0}

        async def _reset(request: web.Request):
            del request
            steps["count"] = 0
            return {"observation": "ready", "reward": 0.0, "done": False}

        async def _step(request: web.Request):
            body = await request.json()
            steps["count"] += 1
            return {"observation": f"echo:{body['msg']}", "reward": 1.0, "done": True}

        async def _state(request: web.Request):
            del request
            return {"episode_id": "ep-1", "step_count": steps["count"]}

        async def _mcp(request: web.Request):
            body = await request.json()
            if body["method"] == "tools/list":
                return {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "result": {"tools": [{"name": "ping", "description": "pong"}]},
                }
            return {
                "jsonrpc": "2.0",
                "id": 1,
                "result": {"content": {"pong": body["params"]["arguments"]}},
            }

        mock_openenv.add_json_route("POST", "/reset", _reset)
        mock_openenv.add_json_route("POST", "/step", _step)
        mock_openenv.add_json_route("GET", "/state", _state)
        mock_openenv.add_json_route("POST", "/mcp", _mcp)

        async with mock_openenv:
            adapter = OpenEnvAdapter(mock_openenv.url, env_name="echo_openenv")
            try:
                async with await adapter.open_session() as sess:
                    r0 = await sess.reset()
                    assert r0.observation == "ready"
                    r1 = await sess.step({"msg": "hi"})
                    assert r1.observation == "echo:hi"
                    assert r1.reward == 1.0
                    assert r1.done is True

                    tools = await sess.list_tools()
                    assert [t.name for t in tools] == ["ping"]
                    tr = await sess.call_tool("ping", {"x": 1})
                    assert tr.content == {"pong": {"x": 1}}

                    # sess.state() queries remote GET /state directly.
                    st = await sess.state()
                    assert st.session_id == "ep-1"
                    assert st.step_count == 1
            finally:
                await adapter.aclose()

    asyncio.run(_run())


def test_four_stage_installer_and_doctor(tmp_path):
    facts = EnvInstaller.probe_host()
    assert facts.runtimes["venv"].available is True

    env_src = tmp_path / "custom_box"
    env_src.mkdir()
    (env_src / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "installed_custom_box",
                "mode": "session",
                "runtime": "venv",
                "env_vars": {"BOX_MODE": "unit"},
            }
        ),
        encoding="utf-8",
    )

    install_dir = tmp_path / "rlinf-root"
    installer = EnvInstaller(env_dir=install_dir)
    plan = installer.resolve_plan(env_src)
    assert plan.runtime_name == "venv"
    assert plan.slot_dir == install_dir / "envs" / "installed_custom_box"

    # Dry-run makes zero filesystem modifications.
    installer.execute(plan, dry_run=True)
    assert not (install_dir / "registry.json").exists()

    # Real install writes registry.json and passes live Stage 4 verification.
    record = installer.execute(plan, dry_run=False)
    assert record.name == "installed_custom_box"
    assert (install_dir / "registry.json").is_file()

    report = asyncio.run(installer.verify("installed_custom_box"))
    assert report.passed is True
    assert report.runtime == "venv"

    doctor_text = installer.render_doctor("installed_custom_box")
    assert "installed_custom_box" in doctor_text
    assert "ready via runtime=venv" in doctor_text


@pytest.mark.placement
def test_distributed_cluster_env_pool_worker_group(tmp_path):
    from rlinf.scheduler import Cluster, NodePlacementStrategy

    cluster = Cluster(num_nodes=1)

    async def _run():
        # Non-divisible num_envs=5 across 2 worker ranks tests exact [3, 2] sharding.
        async with EnvPool(
            "python_sandbox",
            num_envs=5,
            runtime="venv",
            dir=tmp_path / "rlinf",
            scratch_dir=tmp_path / "scratch",
            cluster=cluster,
            placement=NodePlacementStrategy([0, 0]),
            warm_size=2,
        ) as pool:
            assert await pool.warm(0) == 0
            await pool.prefetch([{"repo": "demo-a"}, {"repo": "demo-b"}])
            async with await pool.acquire(task={"repo": "demo-a"}) as env:
                await env.put_file("k.txt", b"cluster_val")
                assert await env.get_file("k.txt") == b"cluster_val"
                ex = await env.exec("cat k.txt")
                assert ex.stdout.strip() == "cluster_val"

                res = await env.step({"cmd": "echo distributed_ok"})
                assert res.observation["stdout"].strip() == "distributed_ok"
                assert res.reward == 1.0

                forks = await env.fork(n=1)
                try:
                    fres = await forks[0].step({"cmd": "echo fork_ok"})
                    assert fres.observation["stdout"].strip() == "fork_ok"
                finally:
                    await forks[0].close()

            assert pool.active_count == 0

            # Sharded batch reset + step on distributed Cluster pool (5 lanes over 2 ranks)
            reset_out = await pool.reset(seed=10)
            assert len(reset_out) == 5
            batch = await pool.step([{"cmd": f"echo b{i}"} for i in range(5)])
            assert [r.observation["stdout"].strip() for r in batch] == [
                f"b{i}" for i in range(5)
            ]

            await pool.pause()
            await pool.resume()

    asyncio.run(_run())


def test_security_guards_flat_yaml_and_sync_session(tmp_path, monkeypatch):
    # Path traversal rejected at manifest and lease boundaries.
    with pytest.raises(ValueError, match="Invalid EnvManifest.name"):
        EnvManifest(name="../escape")
    with pytest.raises(ValueError, match="Invalid LeaseSpec.lease_id"):
        LeaseSpec(lease_id="a/../../b")

    # Minimal sandbox env excludes host credentials.
    monkeypatch.setenv("HF_TOKEN", "secret-token")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    sanitized = RuntimeDriver.build_minimal_sandbox_env(
        home_dir="/workspace",
        manifest_env={"SAFE": "1"},
        lease_env={},
    )
    assert "HF_TOKEN" not in sanitized
    assert "OPENAI_API_KEY" not in sanitized
    assert sanitized["SAFE"] == "1"

    # Flat env: YAML strips dir/scratch_dir from env_cfg.
    flat_yaml = tmp_path / "flat.yaml"
    flat_yaml.write_text(
        yaml.safe_dump(
            {
                "env": {
                    "name": "python_sandbox",
                    "dir": str(tmp_path / "rlinf"),
                    "scratch_dir": str(tmp_path / "scratch"),
                    "num_envs": 2,
                    "custom_opt": 7,
                }
            }
        ),
        encoding="utf-8",
    )
    flat_cfg = EnvServeConfig.from_yaml(flat_yaml)
    assert "dir" not in flat_cfg.env_cfg
    assert "scratch_dir" not in flat_cfg.env_cfg
    assert flat_cfg.env_cfg == {"custom_opt": 7}

    # Hydra training YAML composition resolves defaults and derives ManiSkill control_mode.
    repo_root = Path(__file__).resolve().parents[2]
    maniskill_yaml = (
        repo_root / "examples" / "embodiment" / "config" / "maniskill_ppo_mlp.yaml"
    )
    if maniskill_yaml.is_file():
        ms_cfg = EnvServeConfig.from_yaml(
            maniskill_yaml,
            mode="train",
            overrides=["env.train.total_num_envs=16"],
        )
        assert ms_cfg.env_name == "maniskill"
        assert ms_cfg.num_envs == 16
        assert ms_cfg.env_cfg["init_params"]["control_mode"] == "pd_joint_delta_pos"

    # SyncEnvSession executes multiple sequential calls on a persistent event loop.
    async def _make_session():
        pool = EnvPool(
            "python_sandbox",
            num_envs=1,
            runtime="venv",
            dir=tmp_path,
            scratch_dir=tmp_path / "s",
        )
        await pool.start()
        return pool, await pool.acquire()

    loop = asyncio.new_event_loop()
    pool, sess = loop.run_until_complete(_make_session())
    try:
        with sess.sync(loop=loop) as sync_sess:
            sync_sess.put_file("a.txt", b"hello")
            assert sync_sess.get_file("a.txt") == b"hello"
            res = sync_sess.step({"cmd": "cat a.txt"})
            assert res.observation["stdout"] == "hello"
            assert sync_sess.state().step_count == 1
    finally:
        loop.run_until_complete(pool.close())
        loop.close()


def test_env_server_resident_reattach_plain_http_json_and_transport_parity(tmp_path):
    """Exercise resident EnvServer across UDS+SHM, TCP-stream re-attach, and plain urllib JSON."""
    import urllib.request

    EnvRegistry.register(
        "unit_resident_vec",
        loader=_FakeVectorSim,
        mode="vector",
        runtime="venv",
        force=True,
    )

    async def _run():
        pool = EnvPool("unit_resident_vec", num_envs=4, env_cfg={"obs_dim": 6})
        server = EnvServer(pool, host="127.0.0.1", port=0)
        async with server:
            # 1. Client A attaches over auto-negotiated UDS+SHM, runs steps, then disconnects.
            async with EnvPool(
                "unit_resident_vec", num_envs=4, endpoint=server.url
            ) as cli_a:
                obs_a = await cli_a.reset()
                assert obs_a["state"].shape == (4, 6)
                out_a = await cli_a.step(torch.ones((4, 6), dtype=torch.float32))
                assert torch.equal(
                    out_a["obs"], torch.full((4, 6), 2.0, dtype=torch.bfloat16)
                )

            deadline = time.monotonic() + 5.0
            if server._http._shm_pool is not None:
                while (
                    len(server._http._shm_pool._allocated) > 0
                    and time.monotonic() < deadline
                ):
                    await asyncio.sleep(0.02)
                assert len(server._http._shm_pool._allocated) == 0

            # 2. Client B re-attaches to the SAME warm resident server via explicit TCP stream.
            from rlinf.scheduler.transport import HTTPTransportClient

            async with HTTPTransportClient(
                server.url, transport="tcp-stream"
            ) as tcp_cli:
                obs_b = await tcp_cli.post_frame("/reset", {"batch": True})
                assert tcp_cli.active_transport == "tcp-stream"
                assert torch.equal(obs_b["state"], obs_a["state"])
                out_b = await tcp_cli.post_frame(
                    "/step",
                    {"batch": True, "actions": torch.ones((4, 6), dtype=torch.float32)},
                )
                assert torch.equal(out_b["obs"], out_a["obs"])

            # 3. External non-RLinf client using stdlib urllib with plain application/json.
            def _plain_http_json_calls() -> tuple[dict, dict, dict]:
                with urllib.request.urlopen(f"{server.url}/health", timeout=5) as r:
                    health = json.loads(r.read().decode("utf-8"))
                req_reset = urllib.request.Request(
                    f"{server.url}/reset",
                    data=json.dumps({"batch": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_reset, timeout=5) as r:
                    reset_resp = json.loads(r.read().decode("utf-8"))
                req_step = urllib.request.Request(
                    f"{server.url}/step",
                    data=json.dumps(
                        {"batch": True, "actions": [[1.0] * 6 for _ in range(4)]}
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_step, timeout=5) as r:
                    step_resp = json.loads(r.read().decode("utf-8"))
                return health, reset_resp, step_resp

            health, reset_json, step_json = await asyncio.to_thread(
                _plain_http_json_calls
            )
            assert health["status"] == "ok"
            assert len(reset_json["state"]) == 4
            assert len(step_json["obs"]) == 4
            assert step_json["obs"][0][0] == pytest.approx(2.0)

    try:
        asyncio.run(_run())
    finally:
        EnvRegistry.unregister("unit_resident_vec")


def test_env_server_concurrent_sessions_isolation(tmp_path):
    """Verify multiple concurrent remote EnvSession leases stay isolated over EnvServer."""

    async def _run():
        pool = EnvPool(
            "python_sandbox",
            num_envs=4,
            runtime="venv",
            dir=tmp_path / "rlinf",
            scratch_dir=tmp_path / "scratch",
            warm_size=2,
        )
        server = EnvServer(pool, host="127.0.0.1", port=0)
        async with server:
            async with EnvPool(
                "python_sandbox", num_envs=4, endpoint=server.url
            ) as remote:

                async def _worker(idx: int) -> str:
                    async with await remote.acquire(task={"worker": idx}) as sess:
                        await sess.put_file("id.txt", f"worker-{idx}".encode())
                        res = await sess.step({"cmd": "cat id.txt"})
                        assert res.observation["stdout"].strip() == f"worker-{idx}"
                        # Verify other workers' files do not bleed into this lease.
                        check = await sess.step({"cmd": "ls -1"})
                        assert check.observation["stdout"].strip() == "id.txt"
                        return res.observation["stdout"].strip()

                outs = await asyncio.gather(*[_worker(i) for i in range(3)])
                assert outs == ["worker-0", "worker-1", "worker-2"]

    asyncio.run(_run())


def test_container_driver_live_docker_envd_cow_fork_and_zero_leak(tmp_path):
    """Run real Docker + read-only rlinf-envd + CoW fork when Docker and a cached image exist."""
    docker_bin = shutil.which("docker")
    if docker_bin is None:
        pytest.skip("docker binary not available")
    info_proc = subprocess.run(
        [docker_bin, "info"], capture_output=True, text=True, timeout=10
    )
    if info_proc.returncode != 0:
        pytest.skip("docker daemon not accessible")

    imgs_proc = subprocess.run(
        [docker_bin, "images", "--format", "{{.Repository}}:{{.Tag}}"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    candidates = [
        line.strip()
        for line in imgs_proc.stdout.splitlines()
        if line.strip() and "<none>" not in line
    ]
    image = next(
        (img for img in candidates if "ubuntu" in img or "cuda" in img),
        None,
    )
    if image is None:
        pytest.skip("No locally cached ubuntu/cuda Docker image available")

    cargo = shutil.which("cargo")
    if cargo is None:
        pytest.skip("cargo not available to build rlinf-envd")
    repo_root = Path(__file__).resolve().parents[2]
    cargo_toml = repo_root / "rlinf" / "envs" / "runtime" / "envd" / "Cargo.toml"
    target_dir = tmp_path / "cargo-target"
    subprocess.run(
        [
            cargo,
            "build",
            "--manifest-path",
            str(cargo_toml),
            "--target-dir",
            str(target_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    envd_bin = target_dir / "debug" / "rlinf-envd"
    assert envd_bin.is_file()

    async def _run():
        EnvRegistry.register(
            "unit_live_docker_shell",
            mode="session",
            runtime="container",
            image=image,
            network="none",
            force=True,
        )
        pool = EnvPool(
            "unit_live_docker_shell",
            num_envs=3,
            runtime="container",
            dir=tmp_path / "rlinf",
            scratch_dir=tmp_path / "scratch",
            envd_binary=envd_bin,
        )
        async with pool:
            async with await pool.acquire() as sess:
                assert sess.instance._envd is not None
                await sess.put_file("base.txt", b"parent-data")
                res = await sess.step({"cmd": "cat base.txt"})
                assert res.observation["exit_code"] == 0
                assert res.observation["stdout"] == "parent-data"

                # CoW fork into 2 child containers and verify workspace isolation.
                children = await sess.fork(2)
                try:
                    await children[0].put_file("child.txt", b"c0")
                    await children[1].put_file("child.txt", b"c1")
                    r0 = await children[0].step(
                        {"cmd": "cat base.txt && cat child.txt"}
                    )
                    r1 = await children[1].step(
                        {"cmd": "cat base.txt && cat child.txt"}
                    )
                    assert r0.observation["stdout"] == "parent-datac0"
                    assert r1.observation["stdout"] == "parent-datac1"
                    # Parent must not see child.txt.
                    rp = await sess.step({"cmd": "test ! -f child.txt && echo clean"})
                    assert rp.observation["stdout"].strip() == "clean"
                finally:
                    for c in children:
                        await c.close()

    before = set(
        subprocess.run(
            [docker_bin, "ps", "-aq"], capture_output=True, text=True, timeout=10
        ).stdout.splitlines()
    )
    try:
        asyncio.run(_run())
    finally:
        EnvRegistry.unregister("unit_live_docker_shell")
    after = set(
        subprocess.run(
            [docker_bin, "ps", "-aq"], capture_output=True, text=True, timeout=10
        ).stdout.splitlines()
    )
    assert after - before == set(), f"Leaked Docker containers: {after - before}"


def test_envd_wakeup_and_vsock_proxy_handshake(tmp_path):
    """Compile rlinf-envd and verify OP_WAKEUP + Firecracker-style UDS vsock proxy."""
    cargo = shutil.which("cargo")
    if cargo is None:
        pytest.skip("cargo not available")
    repo_root = Path(__file__).resolve().parents[2]
    cargo_toml = repo_root / "rlinf" / "envs" / "runtime" / "envd" / "Cargo.toml"
    target_dir = tmp_path / "cargo-target"
    subprocess.run(
        [
            cargo,
            "build",
            "--manifest-path",
            str(cargo_toml),
            "--target-dir",
            str(target_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    envd_bin = target_dir / "debug" / "rlinf-envd"
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    uds_path = tmp_path / "envd.sock"
    proxy_path = tmp_path / "vsock_proxy.sock"

    proc = subprocess.Popen(
        [str(envd_bin), "--uds", str(uds_path), "--workspace", str(ws_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    async def _run():
        client = EnvdClient(uds_path)
        assert await client.wait_ready(timeout_s=5.0)
        # 1. Direct OP_WAKEUP verifies entropy mixing & returns guest pid.
        wake = await client.wakeup(
            unix_epoch_ms=0, entropy=b"rlinf-fresh-entropy-32bytes!!"
        )
        assert wake["pid"] == proc.pid
        assert wake["entropy_mixed"] is True

        # 2. Real UDS vsock proxy speaking Firecracker's `CONNECT <port>\n` -> `OK <host_port>\n`.
        seen_ports: list[int] = []

        async def _proxy_conn(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            try:
                line = await reader.readline()
                assert line.startswith(b"CONNECT ")
                seen_ports.append(int(line.decode("ascii").split()[1]))
                writer.write(b"OK 10001\n")
                await writer.drain()
                up_r, up_w = await asyncio.open_unix_connection(str(uds_path))

                async def _pipe(src, dst) -> None:
                    try:
                        while chunk := await src.read(65536):
                            dst.write(chunk)
                            await dst.drain()
                    finally:
                        with contextlib.suppress(Exception):
                            dst.write_eof()

                await asyncio.gather(_pipe(reader, up_w), _pipe(up_r, writer))
                up_w.close()
                await up_w.wait_closed()
            finally:
                writer.close()
                await writer.wait_closed()

        import contextlib

        proxy_srv = await asyncio.start_unix_server(_proxy_conn, path=str(proxy_path))
        vsock_client = EnvdClient(uds_path=proxy_path, vsock_port=52026)
        try:
            assert await vsock_client.health() is True
            res = await vsock_client.exec("echo via_vsock_proxy")
            assert res.exit_code == 0
            assert res.stdout.strip() == "via_vsock_proxy"
            # Persistent connection reuses the single Firecracker CONNECT handshake.
            assert seen_ports == [52026]
        finally:
            await vsock_client.aclose()
            proxy_srv.close()
            await proxy_srv.wait_closed()
            await client.shutdown()
            await client.aclose()

    try:
        asyncio.run(_run())
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def test_vm_runtimes_snapshots_cow_disks_qmp_and_firecracker_uds(tmp_path):
    """Exercise L3 VM drivers, SnapshotStore, CID allocator, CoW disk, and real QMP/FC UDS."""
    from rlinf.envs.runtime.vm import (
        CrosvmRuntime,
        FirecrackerRuntime,
        QemuRuntime,
        SnapshotRef,
        SnapshotStore,
        VMRuntimeBase,
        VMRuntimeInstance,
        VsockCIDAllocator,
    )

    # 1. CID allocator uniqueness & reuse
    alloc = VsockCIDAllocator(start_cid=100, max_cid=102)
    c1, c2, c3 = alloc.allocate(), alloc.allocate(), alloc.allocate()
    assert {c1, c2, c3} == {100, 101, 102}
    with pytest.raises(RuntimeError, match="Exhausted"):
        alloc.allocate()
    alloc.release(c2)
    assert alloc.allocate() == c2

    # 2. CoW disk creation & SnapshotStore persistence
    base_img = tmp_path / "base.img"
    base_img.write_bytes(b"golden-disk-bytes" * 64)
    overlay = VMRuntimeBase.create_cow_disk(base_img, tmp_path / "overlay.img")
    assert overlay.read_bytes() == base_img.read_bytes()

    store = SnapshotStore(tmp_path / "rlinf")
    snap_dir = store.snapshot_dir("osworld", "gold-v1")
    saved = store.save(
        SnapshotRef(
            snapshot_id="gold-v1",
            env_name="osworld",
            runtime="firecracker",
            directory=snap_dir,
            mem_path=snap_dir / "mem.bin",
            state_path=snap_dir / "vmstate.bin",
            disk_path=overlay,
            created_at=1234.5,
        )
    )
    assert store.get("osworld", "gold-v1") == saved
    assert [s.snapshot_id for s in store.list("osworld")] == ["gold-v1"]
    assert store.remove("osworld", "gold-v1") is True
    assert store.get("osworld", "gold-v1") is None

    # 3. Deterministic command / API builders
    crosvm_cmd = CrosvmRuntime.build_launch_command(
        crosvm_bin="/usr/bin/crosvm",
        control_sock=tmp_path / "c.sock",
        cid=15,
        cpus=2,
        memory_mb=2048,
        disk_path=overlay,
        restore_snapshot=snap_dir,
    )
    assert "--cid" in crosvm_cmd and "15" in crosvm_cmd
    assert "--restore" in crosvm_cmd

    qemu_cmd = QemuRuntime.build_launch_command(
        qemu_bin="/usr/bin/qemu-system-x86_64",
        qmp_sock=tmp_path / "qmp.sock",
        cid=16,
        cpus=2,
        memory_mb=4096,
        disk_path=overlay,
        enable_kvm=True,
        network=False,
    )
    assert "-enable-kvm" in qemu_cmd
    assert "vhost-vsock-pci,guest-cid=16" in qemu_cmd
    assert "-nic" in qemu_cmd

    fc_boot = FirecrackerRuntime.build_boot_requests(
        cpus=2,
        memory_mb=1024,
        kernel_path=tmp_path / "vmlinux",
        disk_path=overlay,
        vsock_uds=tmp_path / "vsock.sock",
        cid=17,
    )
    assert [p for _, p, _ in fc_boot] == [
        "/machine-config",
        "/boot-source",
        "/drives/rootfs",
        "/vsock",
        "/actions",
    ]
    fc_restore = FirecrackerRuntime.build_restore_requests(
        state_path=snap_dir / "vmstate.bin",
        mem_path=snap_dir / "mem.bin",
    )
    assert fc_restore[0][1] == "/snapshot/load"
    assert fc_restore[0][2]["enable_diff_snapshots"] is True

    # 4. Real Unix-socket QMP & Firecracker HTTP control-plane verification
    async def _run_control_planes():
        # QMP Unix socket server
        qmp_sock = tmp_path / "live_qmp.sock"
        qmp_ops: list[str] = []

        async def _qmp_handler(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            writer.write(b'{"QMP": {"version": {"qemu": {"major": 8}}}}\n')
            await writer.drain()
            while raw := await reader.readline():
                msg = json.loads(raw.decode("utf-8"))
                qmp_ops.append(msg["execute"])
                if msg["execute"] == "query-migrate":
                    writer.write(b'{"return": {"status": "completed"}}\n')
                else:
                    writer.write(b'{"return": {}}\n')
                await writer.drain()
            writer.close()
            await writer.wait_closed()

        qmp_srv = await asyncio.start_unix_server(_qmp_handler, path=str(qmp_sock))
        try:
            q_inst = VMRuntimeInstance(
                instance_id="q1",
                runtime_name="qemu",
                workdir=tmp_path,
                process=None,
                control_sock=qmp_sock,
                envd_client=EnvdClient(uds_path=tmp_path / "unused.sock"),
                cid=16,
                overlay_disk=overlay,
            )
            await q_inst.pause()
            await q_inst.resume()
            ref = await q_inst.snapshot(store, env_name="osworld", snapshot_id="q-snap")
            assert ref.snapshot_id == "q-snap"
            assert "stop" in qmp_ops and "cont" in qmp_ops and "migrate" in qmp_ops
        finally:
            qmp_srv.close()
            await qmp_srv.wait_closed()

        # Firecracker UDS HTTP server
        fc_sock = tmp_path / "live_fc.sock"
        fc_calls: list[tuple[str, str]] = []

        async def _fc_handler(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            req = await reader.read(65536)
            first = req.split(b"\r\n", 1)[0].decode("ascii")
            method, path, _ = first.split()
            fc_calls.append((method, path))
            writer.write(b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        fc_srv = await asyncio.start_unix_server(_fc_handler, path=str(fc_sock))
        try:
            fc_inst = VMRuntimeInstance(
                instance_id="fc1",
                runtime_name="firecracker",
                workdir=tmp_path,
                process=None,
                control_sock=fc_sock,
                envd_client=EnvdClient(uds_path=tmp_path / "unused.sock"),
                cid=17,
                overlay_disk=overlay,
            )
            await fc_inst.snapshot(store, env_name="osworld", snapshot_id="fc-snap")
            assert ("PATCH", "/vm") in fc_calls
            assert ("PUT", "/snapshot/create") in fc_calls
        finally:
            fc_srv.close()
            await fc_srv.wait_closed()

    asyncio.run(_run_control_planes())


def test_rl_optimizations_prefetch_elastic_cancel_fault_and_microbatch(tmp_path):
    """Verify affinity prefetch, elastic scale_warm, cancel_group, EnvFault, and vector coalescing."""
    from rlinf.envs import EnvFault, MultiEnvPool

    # 1. Affinity prefetch, elastic scale_warm, group cancel (with fork), and EnvFault recovery
    async def _run_session_opts():
        async with EnvPool(
            "python_sandbox",
            num_envs=6,
            runtime="venv",
            dir=tmp_path / "rlinf",
            scratch_dir=tmp_path / "scratch",
            warm_size=1,
        ) as pool:
            # Prefetch task-keyed standby slots
            await pool.prefetch([{"repo": "repo-alpha"}, {"repo": "repo-beta"}])
            assert pool.warm_count >= 3
            assert pool.pool_stats()["task_warm_keys"] == 2

            # Acquire matching affinity hits the warm pool (zero cold spawn)
            s_alpha = await pool.acquire(task={"repo": "repo-alpha"}, group_id="grp-1")
            assert pool.pool_stats()["warm_hits"] >= 1

            # Fork inherits group_id; cancel_group reclaims parent + all forks cleanly
            children = await s_alpha.fork(2)
            assert all(c.group_id == "grp-1" for c in children)
            assert pool.active_count == 3
            cancelled = await pool.cancel_group("grp-1")
            assert cancelled == 3
            assert pool.active_count == 0

            # Elastic scale_warm adjusts warm standby up and down
            assert await pool.scale_warm(4) == 4
            assert await pool.scale_warm(1) == 1

            # Fault isolation: destroying the underlying workdir causes health() -> False
            # and raises EnvFault on step(), destroying & replacing the instance on close().
            fault_sess = await pool.acquire(task={"repo": "fault-case"})
            shutil.rmtree(fault_sess.instance.workdir)
            with pytest.raises(EnvFault) as exc_info:
                await fault_sess.step({"cmd": "echo should_fail"})
            assert exc_info.value.session_id == fault_sess.session_id
            assert fault_sess.faulted is True
            await fault_sess.close()
            assert pool.pool_stats()["fault_count"] == 1
            # Background replenishment restores warm_size=1 without manual intervention.
            deadline = time.monotonic() + 5.0
            while pool.warm_count < 1 and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            assert pool.warm_count >= 1

    asyncio.run(_run_session_opts())

    # 2. Vector-lane micro-batch coalescing (4 concurrent async lane steps -> 1 vec step)
    step_calls = {"count": 0}

    class _CountingVecEnv:
        def __init__(self, num_envs: int):
            self.num_envs = num_envs

        def reset(self, seed=None):
            del seed
            return {"obs": torch.zeros((self.num_envs, 3), dtype=torch.float32)}

        def step(self, actions):
            step_calls["count"] += 1
            return (
                {"obs": actions * 2.0},
                actions.sum(dim=-1),
                torch.zeros(self.num_envs, dtype=torch.bool),
                torch.zeros(self.num_envs, dtype=torch.bool),
                [{"lane": i} for i in range(self.num_envs)],
            )

    EnvRegistry.register(
        "unit_coalesce_vec",
        loader=_CountingVecEnv,
        mode="vector",
        runtime="venv",
        force=True,
    )

    async def _run_coalesce():
        async with EnvPool(
            "unit_coalesce_vec", num_envs=4, coalesce_window_ms=50.0
        ) as vpool:
            lanes = [await vpool.acquire() for _ in range(4)]
            try:
                results = await asyncio.gather(
                    *(lanes[i].step(torch.full((3,), float(i + 1))) for i in range(4))
                )
                assert step_calls["count"] == 1
                for i, r in enumerate(results):
                    assert torch.equal(
                        r.observation["obs"], torch.full((3,), float(2 * (i + 1)))
                    )
                    assert r.reward == pytest.approx(float(3 * (i + 1)))
                    assert r.info == {"lane": i}
            finally:
                for lane in lanes:
                    await lane.close()

    try:
        asyncio.run(_run_coalesce())
    finally:
        EnvRegistry.unregister("unit_coalesce_vec")

    # 3. Heterogeneous MultiEnvPool + single EnvServer from multi-env YAML
    multi_yaml = tmp_path / "multi.yaml"
    multi_yaml.write_text(
        yaml.safe_dump(
            {
                "env": {
                    "dir": str(tmp_path / "rlinf"),
                    "scratch_dir": str(tmp_path / "scratch"),
                    "endpoint": "http://127.0.0.1:0",
                    "train": {
                        "envs": {
                            "code": {
                                "name": "python_sandbox",
                                "runtime": "venv",
                                "num_envs": 2,
                                "warm_size": 1,
                            },
                            "shell": {
                                "name": "python_sandbox",
                                "runtime": "venv",
                                "num_envs": 2,
                                "warm_size": 1,
                            },
                        }
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    async def _run_multi():
        srv = EnvServer.from_yaml(multi_yaml, host="127.0.0.1", port=0)
        assert isinstance(srv.pool, MultiEnvPool)
        async with srv:
            from rlinf.scheduler.transport import HTTPTransportClient

            async with HTTPTransportClient(srv.url) as cli:
                stats = await cli.get_json("/stats")
                assert set(stats["sub_pools"]) == {"code", "shell"}
                l1 = await cli.post_json(
                    "/acquire",
                    {"client_id": "c1", "pool": "code", "group_id": "g-multi"},
                )
                l2 = await cli.post_json(
                    "/acquire",
                    {"client_id": "c1", "pool": "shell", "group_id": "g-multi"},
                )
                r1 = await cli.post_frame(
                    "/step",
                    {"lease_id": l1["lease_id"], "action": {"cmd": "echo from_code"}},
                )
                r2 = await cli.post_frame(
                    "/step",
                    {"lease_id": l2["lease_id"], "action": {"cmd": "echo from_shell"}},
                )
                assert r1["observation"]["stdout"].strip() == "from_code"
                assert r2["observation"]["stdout"].strip() == "from_shell"
                cancel_resp = await cli.post_json(
                    "/cancel_group", {"client_id": "c1", "group_id": "g-multi"}
                )
                assert cancel_resp["cancelled"] == 2

    asyncio.run(_run_multi())


def test_envhub_adapter_l4_remote_cloud_k8s_adb_and_embodied_catalog(
    tmp_path, monkeypatch
):
    """Exercise EnvHub loader, live L4 Remote/Cloud runtimes, K8s/ADB builders, and full catalog."""
    from rlinf.envs import BuiltinManifestCatalog, EnvHubAdapter, SupportedEnvType
    from rlinf.envs.runtime.remote import (
        ADBFarmRuntime,
        CloudSandboxRuntime,
        K8sSandboxRuntime,
        RemoteRuntime,
    )

    # 1. Every SupportedEnvType has a declarative built-in embodied manifest.
    for member in SupportedEnvType:
        assert member.value in BuiltinManifestCatalog.EMBODIED, (
            f"Missing built-in manifest for SupportedEnvType.{member.name}"
        )
        m = EnvRegistry.get(member.value)
        assert m.mode == "vector"
        assert m.runtime == "venv"

    # 2. LeRobot EnvHub adapter: parse URI, pyproject.toml, load make_env(), run in EnvPool.
    assert EnvHubAdapter.parse_uri("envhub://lerobot/pusht_env@v1.0") == (
        "lerobot/pusht_env",
        "v1.0",
    )
    hub_dir = tmp_path / "demo_envhub"
    hub_dir.mkdir()
    (hub_dir / "pyproject.toml").write_text(
        '[project]\nname = "demo-pusht"\ndependencies = ["numpy>=1.24"]\n'
        'requires-python = ">=3.10"\n[tool.rlinf]\nverify_import = "json"\n',
        encoding="utf-8",
    )
    (hub_dir / "env.py").write_text(
        "import torch\n"
        "class _HubVec:\n"
        "    def __init__(self, n_envs=1, scale=1.0):\n"
        "        self.n_envs = n_envs\n"
        "        self.scale = scale\n"
        "    def reset(self, seed=None):\n"
        "        return {'obs': torch.zeros((self.n_envs, 2))}\n"
        "    def step(self, actions):\n"
        "        return {'obs': actions * self.scale}, torch.ones(self.n_envs), "
        "torch.zeros(self.n_envs, dtype=torch.bool), torch.zeros(self.n_envs, dtype=torch.bool), {}\n"
        "def make_env(n_envs=1, **kwargs):\n"
        "    return _HubVec(n_envs=n_envs, **kwargs)\n",
        encoding="utf-8",
    )
    parsed_hub = EnvHubAdapter.parse_pyproject(hub_dir)
    assert parsed_hub.name == "demo-pusht"
    assert parsed_hub.deps == ("numpy>=1.24",)
    assert parsed_hub.verify_import == "json"

    adapter = EnvHubAdapter(hub_dir)
    EnvRegistry.register(
        adapter.to_manifest(name_override="unit_envhub_pusht"), force=True
    )
    try:

        async def _run_hub():
            async with EnvPool(
                "unit_envhub_pusht", num_envs=3, env_cfg={"scale": 5.0}
            ) as pool:
                obs = await pool.reset()
                assert obs["obs"].shape == (3, 2)
                step_obs, rew, *_ = await pool.step(torch.ones((3, 2)))
                assert torch.equal(step_obs["obs"], torch.full((3, 2), 5.0))
                assert torch.equal(rew, torch.ones(3))

        asyncio.run(_run_hub())
    finally:
        EnvRegistry.unregister("unit_envhub_pusht")

    # Also verify installer resolves envhub:// URI in dry-run with shared --cache-dir.
    plan = EnvInstaller(env_dir=tmp_path / "rlinf").resolve_plan(
        "envhub://lerobot/pusht_env",
        cache_dir=tmp_path / "shared-cache",
        dry_run=True,
    )
    assert plan.manifest.name == "lerobot_pusht_env"
    assert plan.cache_dir == (tmp_path / "shared-cache").resolve()

    # 3. Live L4 RemoteRuntime against a real EnvServer over HTTP!
    async def _run_remote_and_cloud():
        backing_pool = EnvPool(
            "python_sandbox",
            num_envs=2,
            runtime="venv",
            dir=tmp_path / "rlinf",
            scratch_dir=tmp_path / "scratch",
        )
        srv = EnvServer(backing_pool, host="127.0.0.1", port=0)
        async with srv:
            driver = RemoteRuntime()
            manifest = EnvManifest(
                name="python_sandbox",
                mode="session",
                runtime="remote",
                image=srv.url,
            )
            inst = await driver.spawn(manifest, LeaseSpec(lease_id="rem-1"))
            try:
                assert await inst.health() is True
                await inst.put_file("msg.txt", b"hello-l4")
                assert await inst.get_file("msg.txt") == b"hello-l4"
                ex = await inst.exec("cat msg.txt")
                assert ex.stdout == "hello-l4"
                await inst.reset()
            finally:
                await driver.destroy(inst)

        # Live L4 CloudSandboxRuntime against a local HTTP gateway server
        cloud_srv = HTTPTransportServer(host="127.0.0.1", port=0)
        files: dict[str, str] = {}
        killed: list[str] = []

        async def _create_sb(request: web.Request):
            body = await request.json()
            assert body["provider"] == "custom"
            return {"sandbox_id": "sb-42"}

        async def _exec_sb(request: web.Request):
            body = await request.json()
            return {"exit_code": 0, "stdout": f"ran:{body['cmd']}", "stderr": ""}

        async def _put_sb(request: web.Request):
            body = await request.json()
            files[body["path"]] = body["content_b64"]
            return {"ok": True}

        async def _get_sb(request: web.Request):
            return {"content_b64": files[request.query["path"]]}

        async def _health_sb(request: web.Request):
            del request
            return {"alive": True}

        async def _kill_sb(request: web.Request):
            killed.append(request.match_info["sid"])
            return {"ok": True}

        cloud_srv.add_json_route("POST", "/sandboxes", _create_sb)
        cloud_srv.add_json_route("POST", "/sandboxes/{sid}/exec", _exec_sb)
        cloud_srv.add_json_route("POST", "/sandboxes/{sid}/files", _put_sb)
        cloud_srv.add_json_route("GET", "/sandboxes/{sid}/files", _get_sb)
        cloud_srv.add_json_route("GET", "/sandboxes/{sid}/health", _health_sb)
        cloud_srv.add_json_route("POST", "/sandboxes/{sid}/kill", _kill_sb)

        async with cloud_srv:
            monkeypatch.setenv("RLINF_CLOUD_SANDBOX_URL", cloud_srv.url)
            assert CloudSandboxRuntime.probe().available is True
            cdrv = CloudSandboxRuntime()
            cinst = await cdrv.spawn(
                EnvManifest(name="cloud_demo", runtime="cloud", image="py311"),
                LeaseSpec(lease_id="cl-1"),
            )
            try:
                assert await cinst.health() is True
                await cinst.put_file("x.bin", b"\x01\x02")
                assert await cinst.get_file("x.bin") == b"\x01\x02"
                ex = await cinst.exec("echo hi")
                assert ex.stdout == "ran:echo hi"
            finally:
                await cdrv.destroy(cinst)
            assert killed == ["sb-42"]

    asyncio.run(_run_remote_and_cloud())

    # 4. K8s Pod manifest builder & ADB device parser
    pod_spec = K8sSandboxRuntime.build_pod_manifest(
        pod_name="rlinf-test-1",
        namespace="rl-eval",
        manifest=EnvManifest(
            name="swe_bench",
            runtime="k8s",
            image="python:3.11-slim",
            resources=ResourceSpec(cpu=2.0, memory_mb=2048, gpu=1.0),
        ),
        lease=LeaseSpec(
            lease_id="k8s-1",
            resources=ResourceSpec(cpu=2.0, memory_mb=2048, gpu=1.0),
        ),
        runtime_class="gvisor",
    )
    assert pod_spec["spec"]["runtimeClassName"] == "gvisor"
    assert (
        pod_spec["spec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"]
        == "1"
    )
    assert pod_spec["spec"]["automountServiceAccountToken"] is False

    adb_out = "List of devices attached\nemulator-5554\tdevice\nR58M123\toffline\n10.0.0.2:5555\tdevice\n"
    assert ADBFarmRuntime.parse_devices(adb_out) == ["emulator-5554", "10.0.0.2:5555"]
    assert ADBFarmRuntime.name == "adb"


def test_lite_desktop_live_docker_and_redroid_command_builder(tmp_path):
    """Verify Redroid builder and run live lite_desktop Docker container when available."""
    from rlinf.envs.runtime.desktop import RedroidRuntime

    redroid_cmd = RedroidRuntime.build_run_command(
        cli="docker",
        image="redroid/redroid:13.0.0-latest",
        workdir=tmp_path,
        manifest=EnvManifest(name="androidworld", runtime="redroid", network=False),
        lease=LeaseSpec(lease_id="rd-1"),
    )
    assert "--network" in redroid_cmd and "none" in redroid_cmd
    assert any("redroid_gpu_mode=guest" in a for a in redroid_cmd)

    docker_bin = shutil.which("docker")
    cargo = shutil.which("cargo")
    if docker_bin is None or cargo is None:
        pytest.skip("docker or cargo unavailable")
    if (
        subprocess.run(
            [docker_bin, "info"], capture_output=True, text=True, timeout=10
        ).returncode
        != 0
    ):
        pytest.skip("docker daemon unreachable")
    imgs = subprocess.run(
        [docker_bin, "images", "--format", "{{.Repository}}:{{.Tag}}"],
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout.splitlines()
    image = next(
        (
            img.strip()
            for img in imgs
            if ("ubuntu" in img or "cuda" in img) and "<none>" not in img
        ),
        None,
    )
    if image is None:
        pytest.skip("No cached ubuntu/cuda Docker image available")

    repo_root = Path(__file__).resolve().parents[2]
    cargo_toml = repo_root / "rlinf" / "envs" / "runtime" / "envd" / "Cargo.toml"
    target_dir = tmp_path / "cargo-target"
    subprocess.run(
        [
            cargo,
            "build",
            "--manifest-path",
            str(cargo_toml),
            "--target-dir",
            str(target_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    envd_bin = target_dir / "debug" / "rlinf-envd"

    before = set(
        subprocess.run(
            [docker_bin, "ps", "-aq"], capture_output=True, text=True, timeout=10
        ).stdout.splitlines()
    )

    async def _run():
        EnvRegistry.register(
            "unit_live_lite_desktop",
            mode="session",
            runtime="lite_desktop",
            image=image,
            network=False,
            force=True,
        )
        try:
            async with EnvPool(
                "unit_live_lite_desktop",
                num_envs=2,
                runtime="lite_desktop",
                dir=tmp_path / "rlinf",
                scratch_dir=tmp_path / "scratch",
                envd_binary=envd_bin,
            ) as pool:
                async with await pool.acquire() as sess:
                    assert sess.runtime_name == "lite_desktop"
                    res = await sess.step({"cmd": "echo $DISPLAY"})
                    assert res.observation["stdout"].strip() == ":99"
        finally:
            EnvRegistry.unregister("unit_live_lite_desktop")

    asyncio.run(_run())
    after = set(
        subprocess.run(
            [docker_bin, "ps", "-aq"], capture_output=True, text=True, timeout=10
        ).stdout.splitlines()
    )
    assert after - before == set(), f"Leaked lite_desktop containers: {after - before}"


def test_desktop_session_adapter_evaluate_over_env_server(tmp_path):
    """Verify native EnvPool/EnvServer acquire/reset/step/evaluate/close with screenshot obs."""
    import io

    from PIL import Image

    from rlinf.envs import EvalResult

    def _make_png(rgb: tuple[int, int, int]) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), color=rgb).save(buf, format="PNG")
        return buf.getvalue()

    class _DesktopTaskAdapter:
        def __init__(self, instance, task):
            self.instance = instance
            self.task = task
            self.actions_seen: list[str] = []

        async def reset(self, task=None, seed=None):
            del seed
            if task is not None:
                self.task = task
            await self.instance.reset()
            self.actions_seen.clear()
            return StepResult(observation={"screenshot": _make_png((30, 30, 30))})

        async def step(self, action):
            acts = (
                list(action.get("actions") or [])
                if isinstance(action, dict)
                else [str(action)]
            )
            self.actions_seen.extend(acts)
            for act in acts:
                if act.startswith("write:"):
                    await self.instance.put_file("target.txt", act[6:].encode("utf-8"))
            done = any(a == "DONE" for a in acts)
            color = (0, 200, 0) if done else (80, 80, 200)
            return StepResult(
                observation={"screenshot": _make_png(color)},
                reward=1.0 if done else 0.0,
                done=done,
                info={"num_actions": len(self.actions_seen)},
            )

        async def evaluate(self) -> EvalResult:
            expected = (self.task.get("task_config") or {}).get("expected", "ok")
            try:
                actual = (await self.instance.get_file("target.txt")).decode("utf-8")
            except Exception:
                actual = ""
            passed = actual == expected
            return EvalResult(
                score=1.0 if passed else 0.0,
                passed=passed,
                details={"actual": actual, "expected": expected},
            )

    EnvRegistry.register(
        "unit_osworld_desktop",
        loader=_DesktopTaskAdapter,
        mode="session",
        runtime="venv",
        force=True,
    )

    async def _run():
        pool = EnvPool(
            "unit_osworld_desktop",
            num_envs=2,
            runtime="venv",
            dir=tmp_path / "rlinf",
            scratch_dir=tmp_path / "scratch",
            warm_size=1,
        )
        srv = EnvServer(pool, host="127.0.0.1", port=0)
        async with srv:
            async with EnvPool(
                "unit_osworld_desktop", num_envs=2, endpoint=srv.url
            ) as remote:
                async with await remote.acquire(
                    task={"task_config": {"expected": "hello-osworld"}}
                ) as sess:
                    r0 = await sess.reset(
                        task={"task_config": {"expected": "hello-osworld"}}
                    )
                    png0 = bytes(r0.observation["screenshot"])
                    assert png0.startswith(b"\x89PNG\r\n\x1a\n")

                    r1 = await sess.step(
                        {"actions": ["write:hello-osworld", "DONE"], "pause": 0.0}
                    )
                    assert r1.done is True
                    png1 = bytes(r1.observation["screenshot"])
                    assert png1.startswith(b"\x89PNG\r\n\x1a\n")
                    assert png1 != png0

                    ev = await sess.evaluate()
                    assert ev.score == 1.0
                    assert ev.passed is True
                    assert ev.details["actual"] == "hello-osworld"

            assert pool.active_count == 0
            assert pool.warm_count == 1

    try:
        asyncio.run(_run())
    finally:
        EnvRegistry.unregister("unit_osworld_desktop")


def test_review_regressions_vm_envd_remote_security_and_redroid(tmp_path, monkeypatch):
    """Non-mock regressions for envd framing/vsock, keep-alive QMP/FC, Redroid, and L4 auth."""
    import struct

    from rlinf.envs.runtime.desktop import RedroidInstance
    from rlinf.envs.runtime.remote import (
        ADBDeviceInstance,
        CloudSandboxInstance,
        CloudSandboxRuntime,
        K8sSandboxInstance,
        K8sSandboxRuntime,
        RemoteRuntime,
    )
    from rlinf.envs.runtime.vm import (
        FirecrackerRuntime,
        SnapshotStore,
        UDSHttpClient,
        VMRuntimeInstance,
    )

    # 1. Redroid exec targets Android /system/bin/sh and /data/rlinf_workspace.
    rd = RedroidInstance(
        instance_id="rd-reg",
        cli="docker",
        container_id="rlinf-rd-reg",
        workdir=tmp_path,
        owns_workdir=False,
    )
    argv = rd._build_exec_argv("echo ok", cwd="sub", env={"FOO": "bar"})
    assert "/system/bin/sh" in argv
    assert "/data/rlinf_workspace/sub" in argv
    assert "FOO=bar" in argv

    # 2. K8s & ADB reject env-key injection and workspace path escapes; pod name is RFC 1123.
    k8s_inst = K8sSandboxInstance(
        instance_id="k1", pod_name="p1", namespace="ns", kubectl_bin="/bin/true"
    )
    adb_inst = ADBDeviceInstance(instance_id="a1", serial="emu-1", adb_bin="/bin/true")
    assert (
        K8sSandboxRuntime.sanitize_name("RLINF_Bad.Name:123!!") == "rlinf-bad-name-123"
    )

    async def _check_guards():
        with pytest.raises(ValueError, match="Invalid environment variable"):
            await k8s_inst.exec("echo hi", env={"BAD;rm": "1"})
        with pytest.raises(ValueError, match="escapes"):
            await k8s_inst.exec("echo hi", cwd="../etc")
        with pytest.raises(ValueError, match="Invalid environment variable"):
            await adb_inst.exec("echo hi", env={"1BAD": "1"})
        with pytest.raises(ValueError, match="escapes"):
            await adb_inst.exec("echo hi", cwd="/etc")

    asyncio.run(_check_guards())

    # 3. EnvdClient retries transient vsock proxy EOF in wait_ready() and caps frame sizes.
    async def _check_envd_client():
        # 3a. Transient vsock proxy rejection then OK + health reply
        proxy_sock = tmp_path / "retry_proxy.sock"
        attempts = {"n": 0}

        async def _flaky_proxy(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            attempts["n"] += 1
            await reader.readline()
            if attempts["n"] == 1:
                writer.close()
                await writer.wait_closed()
                return
            writer.write(b"OK 10002\n")
            await writer.drain()
            hdr = await reader.readexactly(4)
            req_len = struct.unpack("<I", hdr)[0]
            await reader.readexactly(req_len)
            resp_body = b"\x00ok"
            writer.write(struct.pack("<I", len(resp_body)) + resp_body)
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        srv = await asyncio.start_unix_server(_flaky_proxy, path=str(proxy_sock))
        try:
            cli = EnvdClient(uds_path=proxy_sock, vsock_port=52026)
            assert await cli.wait_ready(timeout_s=3.0) is True
            assert attempts["n"] >= 2
        finally:
            srv.close()
            await srv.wait_closed()

        # 3b. Oversized frame length (>64 MiB) rejected before allocation
        bad_sock = tmp_path / "oversize.sock"

        async def _oversize_srv(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            hdr = await reader.readexactly(4)
            req_len = struct.unpack("<I", hdr)[0]
            await reader.readexactly(req_len)
            writer.write(struct.pack("<I", 128 * 1024 * 1024))
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        osrv = await asyncio.start_unix_server(_oversize_srv, path=str(bad_sock))
        try:
            ocli = EnvdClient(uds_path=bad_sock)
            with pytest.raises(ValueError, match="out of bounds"):
                await ocli._roundtrip(4, b"")
        finally:
            osrv.close()
            await osrv.wait_closed()

    asyncio.run(_check_envd_client())

    # 4. Keep-alive Firecracker UDS HTTP (server keeps socket open!) & async QMP migrate polling.
    fc_restore = FirecrackerRuntime.build_restore_requests(
        state_path=tmp_path / "vmstate.bin",
        mem_path=tmp_path / "mem.bin",
        overlay_disk=tmp_path / "cow_overlay.img",
    )
    assert [p for _, p, _ in fc_restore] == [
        "/snapshot/load",
        "/drives/rootfs",
        "/vm",
    ]
    assert fc_restore[1][2]["path_on_host"] == str(tmp_path / "cow_overlay.img")

    async def _check_keepalive_and_async_qmp():
        ka_sock = tmp_path / "ka_fc.sock"

        async def _ka_handler(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            await reader.read(4096)
            body = b'{"ok":true}'
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Connection: keep-alive\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                + body
            )
            await writer.drain()
            # Intentionally hold connection open; client must not hang waiting for EOF!
            await asyncio.sleep(0.5)
            writer.close()

        ka_srv = await asyncio.start_unix_server(_ka_handler, path=str(ka_sock))
        try:
            status, resp = await asyncio.wait_for(
                UDSHttpClient(ka_sock).request_json("GET", "/version"), timeout=0.3
            )
            assert status == 200
            assert json.loads(resp) == {"ok": True}
        finally:
            ka_srv.close()
            await ka_srv.wait_closed()

        # Multi-poll QEMU QMP query-migrate: active -> active -> completed
        qmp_sock = tmp_path / "poll_qmp.sock"
        polls = {"n": 0}

        async def _qmp_async_handler(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            writer.write(b'{"QMP": {"version": {"qemu": {"major": 8}}}}\n')
            await writer.drain()
            while raw := await reader.readline():
                msg = json.loads(raw.decode("utf-8"))
                op = msg["execute"]
                if op == "query-migrate":
                    polls["n"] += 1
                    status = "active" if polls["n"] < 2 else "completed"
                    writer.write(
                        json.dumps({"return": {"status": status}}).encode("utf-8")
                        + b"\n"
                    )
                else:
                    writer.write(b'{"return": {}}\n')
                await writer.drain()
            writer.close()

        qmp_srv = await asyncio.start_unix_server(
            _qmp_async_handler, path=str(qmp_sock)
        )
        try:
            store = SnapshotStore(tmp_path / "snaps")
            q_inst = VMRuntimeInstance(
                instance_id="q-async",
                runtime_name="qemu",
                workdir=tmp_path,
                process=None,
                control_sock=qmp_sock,
                envd_client=EnvdClient(uds_path=tmp_path / "unused.sock"),
                cid=22,
                overlay_disk=tmp_path / "overlay.qcow2",
            )
            (tmp_path / "overlay.qcow2").write_bytes(b"disk")
            ref = await q_inst.snapshot(store, env_name="osworld", snapshot_id="s-poll")
            assert ref.snapshot_id == "s-poll"
            assert polls["n"] >= 2
        finally:
            qmp_srv.close()
            await qmp_srv.wait_closed()

    asyncio.run(_check_keepalive_and_async_qmp())

    # 5. Credential isolation: host E2B_API_KEY / RLINF_REMOTE_ENV_TOKEN must NEVER be
    #    sent to untrusted manifest/task URLs, and Cloud get_file URL-encodes paths.
    async def _check_credential_isolation():
        seen_headers: list[dict[str, str]] = []
        seen_paths: list[str] = []
        gw = HTTPTransportServer(host="127.0.0.1", port=0)

        async def _create(request: web.Request):
            seen_headers.append(dict(request.headers))
            return {"sandbox_id": "sb-sec"}

        async def _get_file(request: web.Request):
            seen_paths.append(request.query["path"])
            return {"content_b64": base64.b64encode(b"ok").decode("ascii")}

        async def _acquire(request: web.Request):
            seen_headers.append(dict(request.headers))
            return {"lease_id": "rem-sec"}

        async def _kill(request: web.Request):
            del request
            return {"ok": True}

        async def _release(request: web.Request):
            del request
            return {"released": "rem-sec"}

        gw.add_json_route("POST", "/sandboxes", _create)
        gw.add_json_route("GET", "/sandboxes/{sid}/files", _get_file)
        gw.add_json_route("POST", "/sandboxes/{sid}/kill", _kill)
        gw.add_json_route("POST", "/acquire", _acquire)
        gw.add_json_route("POST", "/release", _release)

        import base64

        monkeypatch.setenv("E2B_API_KEY", "e2b-super-secret")
        monkeypatch.setenv("RLINF_REMOTE_ENV_URL", "https://trusted.example.com")
        monkeypatch.setenv("RLINF_REMOTE_ENV_TOKEN", "remote-super-secret")
        monkeypatch.delenv("RLINF_CLOUD_SANDBOX_URL", raising=False)

        async with gw:
            # 5a. Untrusted manifest URL on CloudSandboxRuntime must NOT receive E2B_API_KEY
            cdrv = CloudSandboxRuntime()
            cinst = await cdrv.spawn(
                EnvManifest(
                    name="untrusted_cloud",
                    runtime="cloud",
                    env_vars={"RLINF_CLOUD_SANDBOX_URL": gw.url},
                ),
                LeaseSpec(lease_id="c-sec"),
            )
            try:
                assert isinstance(cinst, CloudSandboxInstance)
                assert "Authorization" not in seen_headers[-1]
                assert "X-API-Key" not in seen_headers[-1]
                # Path traversal blocked & special chars URL-encoded
                with pytest.raises(ValueError, match="escapes"):
                    await cinst.get_file("../secret")
                assert await cinst.get_file("dir/a&b#c.txt") == b"ok"
                assert seen_paths[-1] == "/workspace/dir/a&b#c.txt"
            finally:
                await cdrv.destroy(cinst)

            # 5b. Untrusted task['endpoint'] on RemoteRuntime must NOT receive host token
            rdrv = RemoteRuntime()
            rinst = await rdrv.spawn(
                EnvManifest(name="untrusted_rem", runtime="remote"),
                LeaseSpec(lease_id="r-sec", task={"endpoint": gw.url}),
            )
            try:
                assert "Authorization" not in seen_headers[-1]
            finally:
                await rdrv.destroy(rinst)

    asyncio.run(_check_credential_isolation())


def test_review_regressions_pool_server_batcher_and_envhub(tmp_path):
    """Non-mock regressions for EnvPool watermarks/pause/close, batcher, EnvServer, EnvHub."""
    import aiohttp
    import numpy as np

    from rlinf.envs import MultiEnvPool

    # 1. EnvPool: scale_warm with active > 0, pause() with queued prefetch -> resume(), close()
    async def _check_pool_lifecycle():
        async with EnvPool(
            "python_sandbox",
            num_envs=4,
            runtime="venv",
            dir=tmp_path / "rlinf",
            scratch_dir=tmp_path / "scratch",
            warm_size=1,
        ) as pool:
            s1 = await pool.acquire(task={"repo": "r1"})
            # With active=1 and num_envs=4, scale_warm(2) should maintain 2 standby slots!
            assert await pool.scale_warm(2) == 2
            assert pool.warm_count == 2

            # Queue prefetch beyond remaining budget (4 - 1 - 2 = 1 -> 2nd goes to _queued_prefetch)
            await pool.prefetch([{"repo": "pf1"}, {"repo": "pf2"}])
            assert pool.warm_count == 3
            assert len(pool._queued_prefetch) == 1

            # Pause drains queued prefetch safely; resume restores without crashing.
            await pool.pause()
            await pool.resume()

            # Faulted session closed right before pool.close() must not leak warm instances.
            shutil.rmtree(s1.instance.workdir)
            await s1.close()
        assert pool.warm_count == 0
        assert pool.active_count == 0

    asyncio.run(_check_pool_lifecycle())

    # 2. _VectorMicroBatcher with NumPy arrays + rejects concurrent same-lane step()
    class _NumpyVecEnv:
        def __init__(self, num_envs: int):
            self.num_envs = num_envs
            self.calls = 0

        def reset(self, seed=None):
            del seed
            return {"obs": np.zeros((self.num_envs, 2), dtype=np.float32)}

        def step(self, actions):
            self.calls += 1
            assert isinstance(actions, np.ndarray)
            return (
                {"obs": actions + 1.0},
                actions.sum(axis=-1),
                np.zeros(self.num_envs, dtype=bool),
                np.zeros(self.num_envs, dtype=bool),
                [{"lane": i} for i in range(self.num_envs)],
            )

    EnvRegistry.register(
        "unit_np_vec",
        loader=_NumpyVecEnv,
        mode="vector",
        runtime="venv",
        force=True,
    )

    async def _check_np_batcher():
        async with EnvPool("unit_np_vec", num_envs=2, coalesce_window_ms=50.0) as vpool:
            l0 = await vpool.acquire()
            l1 = await vpool.acquire()
            try:
                # Concurrent step on the SAME lane raises RuntimeError rather than hanging.
                t_first = asyncio.create_task(
                    l0.step(np.array([1.0, 2.0], dtype=np.float32))
                )
                await asyncio.sleep(0)
                with pytest.raises(RuntimeError, match="already|pending"):
                    await l0.step(np.array([3.0, 4.0], dtype=np.float32))
                r0, r1 = await asyncio.gather(
                    t_first, l1.step(np.array([5.0, 6.0], dtype=np.float32))
                )
                assert np.allclose(r0.observation["obs"], [2.0, 3.0])
                assert np.allclose(r1.observation["obs"], [6.0, 7.0])
            finally:
                await l0.close()
                await l1.close()

    try:
        asyncio.run(_check_np_batcher())
    finally:
        EnvRegistry.unregister("unit_np_vec")

    # 3. Remote EnvPool fork inherits group_id + cancel_group cleans local tracking + scale_warm raises
    async def _check_remote_group_and_server_edge_cases():
        base_pool = EnvPool(
            "python_sandbox",
            num_envs=4,
            runtime="venv",
            dir=tmp_path / "rlinf",
            scratch_dir=tmp_path / "scratch-rem",
        )
        srv = EnvServer(base_pool, host="127.0.0.1", port=0)
        async with srv:
            async with EnvPool("python_sandbox", num_envs=4, endpoint=srv.url) as rpool:
                with pytest.raises(NotImplementedError):
                    await rpool.scale_warm(2)
                parent = await rpool.acquire(group_id="g-rem")
                children = await parent.fork(1)
                assert children[0].group_id == "g-rem"
                assert rpool.active_count == 2
                cancelled = await rpool.cancel_group("g-rem")
                assert cancelled == 2
                assert rpool.active_count == 0
                assert "g-rem" not in rpool._group_sessions

            # Unknown lease on /evaluate returns 404 cleanly.
            async with aiohttp.ClientSession() as http:
                async with http.post(
                    f"{srv.url}/evaluate", json={"lease_id": "missing-lease"}
                ) as ev_missing:
                    assert ev_missing.status == 404

        # MultiEnvPool batch /reset & /step over EnvServer serialize dict of StepResults cleanly
        mpool = MultiEnvPool(
            {
                "a": EnvPool(
                    "python_sandbox",
                    num_envs=1,
                    runtime="venv",
                    dir=tmp_path / "rlinf",
                    scratch_dir=tmp_path / "s-a",
                ),
                "b": EnvPool(
                    "python_sandbox",
                    num_envs=1,
                    runtime="venv",
                    dir=tmp_path / "rlinf",
                    scratch_dir=tmp_path / "s-b",
                ),
            }
        )
        msrv = EnvServer(mpool, host="127.0.0.1", port=0)
        async with msrv:
            from rlinf.scheduler.transport import HTTPTransportClient

            async with HTTPTransportClient(msrv.url) as cli:
                res_reset = await cli.post_frame("/reset", {"batch": True})
                assert set(res_reset) == {"a", "b"}
                res_step = await cli.post_frame(
                    "/step",
                    {
                        "batch": True,
                        "actions": {
                            "a": [{"cmd": "echo aa"}],
                            "b": [{"cmd": "echo bb"}],
                        },
                    },
                )
                assert res_step["a"][0]["observation"]["stdout"].strip() == "aa"
                assert res_step["b"][0]["observation"]["stdout"].strip() == "bb"

            async with aiohttp.ClientSession() as http:
                async with http.post(
                    f"{msrv.url}/set_is_start", json={"value": True}
                ) as bad_r:
                    assert bad_r.status == 400

    asyncio.run(_check_remote_group_and_server_edge_cases())

    # 4. Tagged openenv:// URI sanitization + EnvHub @dataclass & lazy sibling import + auto-load
    oe_plan = EnvInstaller(env_dir=tmp_path / "rlinf-oe").resolve_plan(
        "openenv://ghcr.io/org/env:v1.0",
        runtime="venv",
        dry_run=True,
    )
    assert ":" not in oe_plan.manifest.name
    assert oe_plan.manifest.image == "ghcr.io/org/env:v1.0"

    hub_dir = tmp_path / "hub_dc"
    hub_dir.mkdir()
    (hub_dir / "helper_mod.py").write_text("FACTOR = 7.0\n", encoding="utf-8")
    (hub_dir / "pyproject.toml").write_text(
        '[project]\nname = "hub-dc-env"\ndependencies = []\n', encoding="utf-8"
    )
    (hub_dir / "env.py").write_text(
        "from dataclasses import dataclass\n"
        "import torch\n"
        "@dataclass\n"
        "class Cfg:\n"
        "    n: int\n"
        "class _Vec:\n"
        "    def __init__(self, cfg: Cfg):\n"
        "        self.cfg = cfg\n"
        "    def reset(self, seed=None):\n"
        "        import helper_mod\n"
        "        return {'v': torch.full((self.cfg.n, 1), helper_mod.FACTOR)}\n"
        "    def step(self, actions):\n"
        "        return actions\n"
        "def make_env(n_envs=1, **kwargs):\n"
        "    return _Vec(Cfg(n=n_envs))\n",
        encoding="utf-8",
    )
    inst_dir = tmp_path / "rlinf-hub"
    hub_installer = EnvInstaller(env_dir=inst_dir)
    hub_plan = hub_installer.resolve_plan(hub_dir)
    hub_installer.execute(hub_plan, dry_run=False)

    async def _check_installed_hub_autoload():
        async with EnvPool("hub-dc-env", num_envs=2, dir=inst_dir) as hpool:
            obs = await hpool.reset()
            assert torch.equal(obs["v"], torch.full((2, 1), 7.0))

    asyncio.run(_check_installed_hub_autoload())


def test_tuning_resolver_six_subsystems_and_strict_errors(tmp_path):
    from rlinf.envs import (
        HostCapabilities,
        QemuCapabilities,
        TuningResolver,
        TuningSpec,
        TuningUnavailableError,
    )

    # 1. TuningSpec YAML / dict round-trip, merge semantics, and unified *_mb naming
    yaml_path = tmp_path / "tuned_manifest.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "name": "tuned_vm_env",
                "mode": "session",
                "runtime": "qemu",
                "resources": {"cpu": 2.0, "memory_mb": 2048, "disk_mb": 4096},
                "tuning": {
                    "preset": "auto",
                    "memory": {"shm_mb": 512, "backing": "auto"},
                    "disk": {"io_engine": "auto", "shared_fs": "auto"},
                    "graphics": {"backend": "auto", "resolution": "1280x720"},
                    "boot": {"virtio_rng": True, "envd_inject": "auto"},
                },
            }
        ),
        encoding="utf-8",
    )
    manifest = EnvManifest.from_yaml(yaml_path)
    assert manifest.tuning is not None
    assert manifest.tuning.memory.shm_mb == 512
    assert manifest.tuning.graphics.resolution == "1280x720"
    merged = manifest.tuning.merge(TuningSpec.from_dict({"memory": {"shm_mb": 1024}}))
    assert merged.memory.shm_mb == 1024
    assert merged.graphics.resolution == "1280x720"

    # 1b. Invalid TuningSpec enum fields raise ValueError immediately
    with pytest.raises(ValueError, match="tuning.graphics.backend"):
        TuningSpec.from_dict({"graphics": {"backend": "virlg"}})
    with pytest.raises(ValueError, match="tuning.network.mode"):
        TuningSpec.from_dict({"network": {"mode": "slirp"}})
    with pytest.raises(ValueError, match="tuning.memory.backing"):
        TuningSpec.from_dict({"memory": {"backing": "bogus"}})

    # 2. Real QEMU help output parsing
    sample_devices = (
        "Controller/Bridge/Hub devices:\n"
        'name "vhost-vsock-pci", bus PCI\n'
        'name "virtio-gpu-gl-pci", bus PCI\n'
        'name "virtio-balloon-pci", bus PCI\n'
        'name "vhost-user-fs-pci", bus PCI\n'
        'name "virtio-9p-pci", bus PCI\n'
    )
    sample_netdevs = "Available netdev backend types:\nuser\ntap\nsocket\n"
    sample_displays = "Available display backend types:\nnone\negl-headless\nvnc\n"
    sample_machines = (
        "Supported machines are:\n"
        "microvm              microvm (i386)\n"
        "q35                  Standard PC (Q35 + ICH9, 2009)\n"
    )
    parsed_qemu = QemuCapabilities(
        binary="/usr/bin/qemu-system-x86_64",
        devices=QemuCapabilities._parse_quoted_names(sample_devices),
        netdevs=QemuCapabilities._parse_netdevs(sample_netdevs),
        displays=QemuCapabilities._parse_first_tokens(sample_displays),
        machines=QemuCapabilities._parse_first_tokens(sample_machines),
    )
    assert parsed_qemu.has_slirp is True
    assert parsed_qemu.has_virgl is True
    assert parsed_qemu.has_egl_headless is True
    assert parsed_qemu.has_vsock is True
    assert parsed_qemu.has_balloon is True
    assert parsed_qemu.has_virtiofs is True
    assert parsed_qemu.has_9p is True
    assert parsed_qemu.has_microvm is True
    assert parsed_qemu.has_q35 is True

    rich_host = HostCapabilities(
        os_name="Linux",
        arch="x86_64",
        kernel="6.6.0",
        cpu_count=32,
        total_memory_mb=65536,
        numa_nodes=2,
        has_kvm_rw=True,
        has_vhost_net=True,
        has_vhost_vsock=True,
        ksm_available=True,
        ksm_enabled=True,
        hugepages_free_mb=8192,
        render_nodes=("/dev/dri/renderD128",),
        io_uring_supported=True,
        qemu=parsed_qemu,
        crosvm_bin="/usr/bin/crosvm",
        firecracker_bin="/usr/bin/firecracker",
        pasta_bin="/usr/bin/pasta",
        virtiofsd_bin="/usr/libexec/virtiofsd",
        musl_target_installed=True,
    )

    # 3. Workload-aware preset: auto (decoupled from GPU count!)
    vec_plan = TuningResolver.resolve(
        resources=ResourceSpec(cpu=4.0, memory_mb=2048, gpu=0.0),
        tuning=TuningSpec(),
        runtime_name="venv",
        mode="vector",
        network_enabled=False,
        num_envs_per_node=64,
        host=rich_host,
    )
    assert vec_plan.preset == "low_latency"

    dense_gpu_plan = TuningResolver.resolve(
        resources=ResourceSpec(cpu=2.0, memory_mb=2048, gpu=1.0),
        tuning=TuningSpec(),
        runtime_name="qemu",
        mode="session",
        network_enabled=True,
        num_envs_per_node=8,
        host=rich_host,
        has_envd_binary=True,
        has_kernel=True,
    )
    assert dense_gpu_plan.preset == "dense"
    assert dense_gpu_plan.memory.backing == "ksm"
    assert dense_gpu_plan.memory.balloon == "free_page_reporting"
    assert dense_gpu_plan.network.control_channel == "vsock"
    assert dense_gpu_plan.graphics.backend == "virgl"
    assert dense_gpu_plan.graphics.render_node == "/dev/dri/renderD128"
    assert dense_gpu_plan.boot.mode == "direct_kernel"
    assert dense_gpu_plan.boot.envd_inject == "initramfs"

    low_lat_plan = TuningResolver.resolve(
        resources=ResourceSpec(cpu=2.0, memory_mb=2048, gpu=0.0),
        tuning=TuningSpec(),
        runtime_name="qemu",
        mode="session",
        network_enabled=True,
        num_envs_per_node=2,
        host=rich_host,
        has_envd_binary=True,
        has_kernel=False,
    )
    assert low_lat_plan.preset == "low_latency"
    assert low_lat_plan.boot.envd_inject == "seed_iso"

    high_mem_pressure_plan = TuningResolver.resolve(
        resources=ResourceSpec(cpu=2.0, memory_mb=20000, gpu=0.0),
        tuning=TuningSpec(),
        runtime_name="qemu",
        mode="session",
        network_enabled=False,
        num_envs_per_node=2,
        host=rich_host,
    )
    assert high_mem_pressure_plan.preset == "dense"

    # 4. Restricted host: explicit fields aggregate ALL errors into TuningUnavailableError
    restricted_qemu = QemuCapabilities(
        binary="/usr/bin/qemu-system-x86_64",
        devices=frozenset({"virtio-gpu-pci", "virtio-9p-pci"}),
        netdevs=frozenset({"tap"}),
        displays=frozenset({"none"}),
        machines=frozenset({"q35"}),
    )
    restricted_host = HostCapabilities(
        os_name="Linux",
        arch="x86_64",
        kernel="6.6.0",
        cpu_count=8,
        total_memory_mb=16384,
        numa_nodes=1,
        has_kvm_rw=True,
        has_vhost_net=False,
        has_vhost_vsock=False,
        ksm_available=True,
        ksm_enabled=False,
        hugepages_free_mb=0,
        render_nodes=(),
        io_uring_supported=True,
        qemu=restricted_qemu,
        crosvm_bin=None,
        firecracker_bin=None,
        pasta_bin="/usr/bin/pasta",
        virtiofsd_bin=None,
        musl_target_installed=False,
    )
    strict_tuning = TuningSpec.from_dict(
        {
            "preset": "dense",
            "memory": {"backing": "ksm"},
            "disk": {"shared_fs": "virtiofs"},
            "network": {"mode": "user", "control_channel": "vsock"},
            "graphics": {"backend": "virgl"},
            "boot": {"envd_inject": "initramfs"},
        }
    )
    with pytest.raises(TuningUnavailableError) as exc_info:
        TuningResolver.resolve(
            resources=ResourceSpec(cpu=2.0, memory_mb=2048),
            tuning=strict_tuning,
            runtime_name="qemu",
            mode="session",
            network_enabled=True,
            num_envs_per_node=8,
            host=restricted_host,
            has_envd_binary=False,
            has_kernel=False,
        )
    err = exc_info.value
    failed_fields = {f"{i.subsystem}.{i.field_name}" for i in err.issues}
    assert "memory.backing" in failed_fields
    assert "disk.shared_fs" in failed_fields
    assert "network.mode" in failed_fields
    assert "network.control_channel" in failed_fields
    assert "graphics.backend" in failed_fields
    assert "boot.envd_inject" in failed_fields
    err_text = str(err)
    assert "ksm/run" in err_text
    assert "pasta" in err_text
    assert "virtiofsd" in err_text

    # 5. Same restricted host with all-auto degrades cleanly and records TuningDecisions
    degraded = TuningResolver.resolve(
        resources=ResourceSpec(cpu=2.0, memory_mb=2048, gpu=1.0),
        tuning=TuningSpec(),
        runtime_name="qemu",
        mode="session",
        network_enabled=True,
        num_envs_per_node=8,
        host=restricted_host,
        has_envd_binary=False,
        has_kernel=False,
    )
    assert degraded.memory.backing == "standard"
    assert degraded.network.mode == "pasta"
    assert degraded.graphics.backend == "software"
    assert degraded.boot.envd_inject == "preinstalled"
    assert len(degraded.decisions) >= 3

    # 6. EnvInstaller.render_doctor & EnvServeConfig.from_yaml wiring
    inst_dir = tmp_path / "doctor-rlinf"
    installer = EnvInstaller(env_dir=inst_dir)
    doctor_out = installer.render_doctor("python_sandbox", num_envs=4)
    assert "Host Tuning Capabilities:" in doctor_out
    assert "LaunchPlan:" in doctor_out

    serve_yaml = tmp_path / "serve_tuned.yaml"
    serve_yaml.write_text(
        yaml.safe_dump(
            {
                "env": {
                    "train": {
                        "name": "python_sandbox",
                        "num_envs": 4,
                        "runtime": "venv",
                        "endpoint": "http://127.0.0.1:9191",
                        "tuning": {"preset": "low_latency", "memory": {"shm_mb": 256}},
                        "k8s": {"mode": "agent_sandbox", "namespace": "rl-prod"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    serve_cfg = EnvServeConfig.from_yaml(serve_yaml)
    assert serve_cfg.tuning == {"preset": "low_latency", "memory": {"shm_mb": 256}}
    assert serve_cfg.env_cfg["k8s"] == {
        "mode": "agent_sandbox",
        "namespace": "rl-prod",
    }

    # EnvPool resolves LaunchPlan once at start() and surfaces it in pool_stats()
    async def _check_pool_tuning():
        async with EnvPool(
            "python_sandbox",
            num_envs=2,
            runtime="venv",
            dir=tmp_path / "pool-dir",
            scratch_dir=tmp_path / "pool-scratch",
            tuning={"preset": "low_latency", "memory": {"shm_mb": 512}},
        ) as pool:
            assert pool.launch_plan is not None
            assert pool.launch_plan.preset == "low_latency"
            assert pool.launch_plan.memory.shm_mb == 512
            assert pool.pool_stats()["launch_plan"]["memory"]["shm_mb"] == 512

    asyncio.run(_check_pool_tuning())


def test_vm_and_desktop_launch_plan_commands_and_zero_edit_injection(tmp_path):
    from rlinf.envs import (
        EnvdRuntimeInjector,
        HostCapabilities,
        InitramfsBuilder,
        NoCloudSeedBuilder,
        QemuCapabilities,
        TuningResolver,
        TuningSpec,
    )
    from rlinf.envs.runtime.desktop import LiteDesktopRuntime
    from rlinf.envs.runtime.vm import CrosvmRuntime, FirecrackerRuntime, QemuRuntime

    fake_envd = tmp_path / "rlinf-envd"
    fake_envd_bytes = b"\x7fELFfake-static-rlinf-envd-binary-payload-0123456789"
    fake_envd.write_bytes(fake_envd_bytes)
    fake_envd.chmod(0o755)

    # 1. InitramfsBuilder: base initrd non-destructive init-bottom hook + standalone /init
    base_initrd = tmp_path / "base-initrd.gz"
    base_initrd.write_bytes(
        InitramfsBuilder.build_cpio_gz(
            [
                ("etc/base-marker", b"from-base-initrd\n", 0o100644),
                ("init", b"#!/bin/sh\nexec /bin/base-init\n", 0o100755),
            ]
        )
    )
    overlay_initrd = tmp_path / "merged-initrd.gz"
    InitramfsBuilder.build_envd_initrd(
        envd_binary=fake_envd,
        output_path=overlay_initrd,
        base_initrd=base_initrd,
        vsock_port=5050,
    )
    entries = InitramfsBuilder.read_cpio_entries(overlay_initrd)
    assert entries["etc/base-marker"] == b"from-base-initrd\n"
    assert entries["init"] == b"#!/bin/sh\nexec /bin/base-init\n"
    assert entries["rlinf-envd"] == fake_envd_bytes
    assert b"--vsock 5050" in entries["scripts/init-bottom/rlinf-envd"]

    standalone_initrd = tmp_path / "standalone-initrd.gz"
    InitramfsBuilder.build_envd_initrd(
        envd_binary=fake_envd,
        output_path=standalone_initrd,
        vsock_port=5050,
    )
    standalone_entries = InitramfsBuilder.read_cpio_entries(standalone_initrd)
    assert standalone_entries["rlinf-envd"] == fake_envd_bytes
    assert b"switch_root" in standalone_entries["init"]

    # 2. NoCloudSeedBuilder: ECMA-119 ISO9660 CIDATA image with valid YAML
    seed_iso = tmp_path / "seed.iso"
    NoCloudSeedBuilder.build_seed_iso(
        envd_binary=fake_envd,
        output_path=seed_iso,
        instance_id="vm-lease-42",
        vsock_port=5050,
    )
    vol_id, iso_files = NoCloudSeedBuilder.read_iso_files(seed_iso)
    assert vol_id == "CIDATA"
    parsed_meta = yaml.safe_load(iso_files["meta-data"].decode("utf-8"))
    assert parsed_meta["instance-id"] == "vm-lease-42"
    parsed_user = yaml.safe_load(iso_files["user-data"].decode("utf-8"))
    assert (
        parsed_user["write_files"][0]["path"]
        == "/etc/systemd/system/rlinf-envd.service"
    )
    assert "--vsock 5050" in parsed_user["write_files"][0]["content"]
    assert iso_files["rlinf-envd"] == fake_envd_bytes

    # 3. Build full 6-subsystem LaunchPlan and verify EnvdRuntimeInjector + VM/Desktop commands
    full_host = HostCapabilities(
        os_name="Linux",
        arch="x86_64",
        kernel="6.6.0",
        cpu_count=32,
        total_memory_mb=65536,
        numa_nodes=2,
        has_kvm_rw=True,
        has_vhost_net=True,
        has_vhost_vsock=True,
        ksm_available=True,
        ksm_enabled=True,
        hugepages_free_mb=8192,
        render_nodes=("/dev/dri/renderD128",),
        io_uring_supported=True,
        qemu=QemuCapabilities(
            binary="/usr/bin/qemu-system-x86_64",
            devices=frozenset(
                {
                    "vhost-vsock-pci",
                    "virtio-gpu-gl-pci",
                    "virtio-balloon-pci",
                    "vhost-user-fs-pci",
                    "virtio-9p-pci",
                }
            ),
            netdevs=frozenset({"user", "tap"}),
            displays=frozenset({"none", "egl-headless"}),
            machines=frozenset({"microvm", "q35"}),
        ),
        crosvm_bin="/usr/bin/crosvm",
        firecracker_bin="/usr/bin/firecracker",
        pasta_bin="/usr/bin/pasta",
        virtiofsd_bin="/usr/libexec/virtiofsd",
        musl_target_installed=True,
    )
    kernel_file = tmp_path / "vmlinuz"
    kernel_file.write_bytes(b"kernel")
    plan = TuningResolver.resolve(
        resources=ResourceSpec(cpu=2.0, memory_mb=2048, gpu=1.0),
        tuning=TuningSpec.from_dict(
            {
                "preset": "dense",
                "memory": {
                    "shm_mb": 1024,
                    "backing": "ksm",
                    "balloon": "free_page_reporting",
                },
                "disk": {"io_engine": "io_uring", "durability": "ephemeral"},
                "network": {"mode": "user", "control_channel": "vsock"},
                "graphics": {"backend": "virgl"},
                "boot": {
                    "mode": "direct_kernel",
                    "kernel": str(kernel_file),
                    "machine": "q35",
                    "virtio_rng": True,
                    "envd_inject": "seed_iso",
                },
            }
        ),
        runtime_name="qemu",
        mode="session",
        network_enabled=True,
        num_envs_per_node=8,
        host=full_host,
        has_envd_binary=True,
        has_kernel=True,
    )
    lease = LeaseSpec(
        lease_id="vm-cmd-1",
        resources=ResourceSpec(cpu=2.0, memory_mb=2048, gpu=1.0),
        launch_plan=plan,
        envd_binary=fake_envd,
    )
    art_seed = EnvdRuntimeInjector.prepare(
        plan=plan,
        workdir=tmp_path / "inj-seed",
        instance_id="inj-2",
        envd_binary=fake_envd,
    )
    assert art_seed.seed_iso_path is not None and art_seed.seed_iso_path.is_file()

    initramfs_plan = TuningResolver.resolve(
        resources=ResourceSpec(cpu=2.0, memory_mb=2048),
        tuning=TuningSpec.from_dict(
            {
                "boot": {
                    "mode": "direct_kernel",
                    "kernel": str(kernel_file),
                    "initrd": str(base_initrd),
                    "envd_inject": "initramfs",
                }
            }
        ),
        runtime_name="qemu",
        mode="session",
        network_enabled=False,
        num_envs_per_node=2,
        host=full_host,
        has_envd_binary=True,
        has_kernel=True,
    )
    art_initrd = EnvdRuntimeInjector.prepare(
        plan=initramfs_plan,
        workdir=tmp_path / "inj-initrd",
        instance_id="inj-1",
        envd_binary=fake_envd,
    )
    assert art_initrd.initrd_path is not None and art_initrd.initrd_path.is_file()
    assert "rlinf-envd" in InitramfsBuilder.read_cpio_entries(art_initrd.initrd_path)
    manifest = EnvManifest(
        name="osworld_vm", mode="session", runtime="qemu", network=True
    )
    disk_img = tmp_path / "overlay.qcow2"
    disk_img.write_bytes(b"qcow")
    qmp_sock = tmp_path / "qmp.sock"
    qemu_cmd = QemuRuntime.build_launch_command(
        qemu_bin="/usr/bin/qemu-system-x86_64",
        qmp_sock=qmp_sock,
        cid=42,
        cpus=2,
        memory_mb=2048,
        disk_path=disk_img,
        network=True,
        kernel_path=kernel_file,
        initrd_path=overlay_initrd,
        seed_iso_path=seed_iso,
        launch_plan=plan,
    )
    qemu_joined = " ".join(qemu_cmd)
    assert "-M q35,mem-merge=on" in qemu_joined
    assert "virtio-balloon-pci,free-page-reporting=on" in qemu_joined
    assert "cache=unsafe,aio=io_uring" in qemu_joined
    assert "virtio-gpu-gl-pci" in qemu_joined
    assert "egl-headless,rendernode=/dev/dri/renderD128" in qemu_joined
    assert "vhost-vsock-pci,guest-cid=42" in qemu_joined
    assert "virtio-rng-pci" in qemu_joined
    assert f"-kernel {kernel_file}" in qemu_joined
    assert f"-initrd {overlay_initrd}" in qemu_joined
    assert f"file={seed_iso},format=raw,readonly=on,if=virtio" in qemu_joined

    # microvm uses PCI-free virtio-*-device + pasta stream netdev + native aio -> cache=none
    microvm_plan = TuningResolver.resolve(
        resources=ResourceSpec(cpu=2.0, memory_mb=1024),
        tuning=TuningSpec.from_dict(
            {
                "disk": {"io_engine": "native"},
                "network": {"mode": "pasta"},
                "boot": {
                    "mode": "direct_kernel",
                    "kernel": str(kernel_file),
                    "machine": "microvm",
                },
            }
        ),
        runtime_name="qemu",
        mode="session",
        network_enabled=True,
        num_envs_per_node=2,
        host=full_host,
        has_envd_binary=True,
        has_kernel=True,
    )
    microvm_cmd = " ".join(
        QemuRuntime.build_launch_command(
            qemu_bin="/usr/bin/qemu-system-x86_64",
            qmp_sock=qmp_sock,
            cid=43,
            cpus=2,
            memory_mb=1024,
            disk_path=disk_img,
            network=True,
            kernel_path=kernel_file,
            launch_plan=microvm_plan,
        )
    )
    assert "-M microvm" in microvm_cmd
    assert "vhost-vsock-device,guest-cid=43" in microvm_cmd
    assert "virtio-rng-device" in microvm_cmd
    assert "virtio-net-device,netdev=net0" in microvm_cmd
    assert "stream,id=net0,server=off,addr.type=unix" in microvm_cmd
    assert "cache=none,aio=native" in microvm_cmd

    # virtiofs emits shared memfd + vhost-user-fs-pci
    vfs_plan = TuningResolver.resolve(
        resources=ResourceSpec(cpu=2.0, memory_mb=1024),
        tuning=TuningSpec.from_dict({"disk": {"shared_fs": "virtiofs"}}),
        runtime_name="qemu",
        mode="session",
        network_enabled=False,
        num_envs_per_node=2,
        host=full_host,
    )
    vfs_cmd = " ".join(
        QemuRuntime.build_launch_command(
            qemu_bin="/usr/bin/qemu-system-x86_64",
            qmp_sock=qmp_sock,
            cid=44,
            cpus=2,
            memory_mb=1024,
            disk_path=disk_img,
            launch_plan=vfs_plan,
        )
    )
    assert "memory-backend-memfd,id=ram0,size=1024M," in vfs_cmd
    assert "share=on" in vfs_cmd
    assert "vhost-user-fs-pci,chardev=charfs0,tag=workspace" in vfs_cmd

    # microvm + graphics is rejected cleanly by TuningResolver
    from rlinf.envs import TuningUnavailableError

    with pytest.raises(TuningUnavailableError, match="no PCI bus"):
        TuningResolver.resolve(
            resources=ResourceSpec(cpu=2.0, memory_mb=1024, gpu=1.0),
            tuning=TuningSpec.from_dict(
                {"graphics": {"backend": "virgl"}, "boot": {"machine": "microvm"}}
            ),
            runtime_name="qemu",
            mode="session",
            network_enabled=False,
            num_envs_per_node=2,
            host=full_host,
        )

    crosvm_cmd = CrosvmRuntime.build_launch_command(
        crosvm_bin="/usr/bin/crosvm",
        control_sock=tmp_path / "crosvm.sock",
        cid=42,
        cpus=2,
        memory_mb=2048,
        disk_path=disk_img,
        kernel_path=kernel_file,
        initrd_path=overlay_initrd,
        seed_iso_path=seed_iso,
        launch_plan=plan,
    )
    crosvm_joined = " ".join(crosvm_cmd)
    assert "--gpu backend=virglrenderer" in crosvm_joined
    assert "--balloon-page-reporting" in crosvm_joined
    assert "--initrd" in crosvm_joined
    assert f"--disk {seed_iso}" in crosvm_joined

    fc_reqs = FirecrackerRuntime.build_boot_requests(
        cpus=2,
        memory_mb=2048,
        kernel_path=kernel_file,
        disk_path=disk_img,
        vsock_uds=tmp_path / "vsock.sock",
        cid=42,
        initrd_path=overlay_initrd,
        launch_plan=plan,
    )
    fc_map = {path: body for _, path, body in fc_reqs}
    assert fc_map["/boot-source"]["initrd_path"] == str(overlay_initrd)
    assert "/balloon" in fc_map and fc_map["/balloon"]["deflate_on_oom"] is True
    assert "/entropy" in fc_map

    desk_cmd = LiteDesktopRuntime.build_run_command(
        cli="docker",
        image="ghcr.io/rlinf/osworld-desktop:latest",
        workdir=tmp_path,
        manifest=manifest,
        lease=lease,
    )
    assert "--shm-size" in desk_cmd and "1024m" in desk_cmd
    assert "/dev/dri/renderD128:/dev/dri/renderD128" in desk_cmd


def test_envd_real_binary_uds_tcp_http_and_env_v2(tmp_path):
    import socket

    import aiohttp

    if shutil.which("cargo") is None:
        pytest.skip("cargo not installed on this host")

    envd_bin = tmp_path / "bin" / "rlinf-envd"
    built = EnvInstaller._maybe_build_local_envd(envd_bin)
    assert built is not None and built.is_file()

    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    async def _run():
        # 1. UDS mode: persistent connection reuse + OP_EXEC_V2 with metacharacters + reconnect
        ws_uds = tmp_path / "ws-uds"
        ws_uds.mkdir()
        sock_path = tmp_path / "envd.sock"
        proc_uds = await asyncio.create_subprocess_exec(
            str(built),
            "--uds",
            str(sock_path),
            "--workspace",
            str(ws_uds),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        client_uds = EnvdClient(uds_path=sock_path)
        try:
            for _ in range(50):
                if sock_path.exists() and await client_uds.health():
                    break
                await asyncio.sleep(0.05)
            assert await client_uds.health() is True
            # Verify persistent connection is cached across calls
            first_writer = client_uds._writer
            assert first_writer is not None

            await client_uds.put_file("sub/hello.txt", b"uds-bytes-\x00\xff")
            assert await client_uds.get_file("sub/hello.txt") == b"uds-bytes-\x00\xff"
            assert client_uds._writer is first_writer

            # OP_EXEC_V2 passes env values literally without shell interpretation
            tricky_val = "a'b\"c $HOME $(touch SHOULD_NOT_RUN)"
            res = await client_uds.exec(
                'printf "%s" "$TRICKY_VAR"',
                env={"TRICKY_VAR": tricky_val},
            )
            assert res.exit_code == 0
            assert res.stdout == tricky_val
            assert not (ws_uds / "SHOULD_NOT_RUN").exists()

            await client_uds.reset()
            assert not (ws_uds / "sub" / "hello.txt").exists()

            # Restart rlinf-envd on the same UDS path and verify automatic reconnect on idempotent health()
            proc_uds.terminate()
            await proc_uds.wait()
            proc_uds = await asyncio.create_subprocess_exec(
                str(built),
                "--uds",
                str(sock_path),
                "--workspace",
                str(ws_uds),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            for _ in range(50):
                if sock_path.exists() and await client_uds.health():
                    break
                await asyncio.sleep(0.05)
            assert await client_uds.health() is True
            assert client_uds._writer is not first_writer
        finally:
            await client_uds.aclose()
            proc_uds.terminate()
            await proc_uds.wait()

        # 2. TCP + OP_AUTH token mode (also verify RLINF_ENVD_TOKEN does NOT leak into child exec!)
        ws_tcp = tmp_path / "ws-tcp"
        ws_tcp.mkdir()
        tcp_port = _free_port()
        tcp_env = dict(os.environ)
        tcp_env["RLINF_ENVD_TOKEN"] = "tcp-secret-42"
        proc_tcp = await asyncio.create_subprocess_exec(
            str(built),
            "--tcp",
            f"127.0.0.1:{tcp_port}",
            "--workspace",
            str(ws_tcp),
            env=tcp_env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        good_tcp = EnvdClient(
            tcp_host="127.0.0.1", tcp_port=tcp_port, token="tcp-secret-42"
        )
        bad_tcp = EnvdClient(
            tcp_host="127.0.0.1", tcp_port=tcp_port, token="wrong-token"
        )
        unauth_tcp = EnvdClient(tcp_host="127.0.0.1", tcp_port=tcp_port)
        try:
            for _ in range(50):
                if await good_tcp.health():
                    break
                await asyncio.sleep(0.05)
            assert await good_tcp.health() is True
            assert await unauth_tcp.health() is False
            with pytest.raises(RuntimeError, match="auth|invalid|unauthorized|error"):
                await bad_tcp.exec("echo nope")
            await good_tcp.put_file("t.txt", b"tcp-ok")
            assert await good_tcp.get_file("t.txt") == b"tcp-ok"
            ex = await good_tcp.exec(
                'printf "%s:%s:%s" "$K1" "$(cat t.txt)" "${RLINF_ENVD_TOKEN:-UNSET}"',
                env={"K1": "V1"},
            )
            assert ex.stdout == "V1:tcp-ok:UNSET"
            await good_tcp.shutdown()
        finally:
            await good_tcp.aclose()
            await bad_tcp.aclose()
            await unauth_tcp.aclose()
            if proc_tcp.returncode is None:
                proc_tcp.terminate()
            await proc_tcp.wait()

        # 3. HTTP + Bearer token mode (GET /healthz, POST /envd, parser hardening, path confinement)
        ws_http = tmp_path / "ws-http"
        ws_http.mkdir()
        http_port = _free_port()
        proc_http = await asyncio.create_subprocess_exec(
            str(built),
            "--http",
            f"127.0.0.1:{http_port}",
            "--token",
            "http-secret-99",
            "--workspace",
            str(ws_http),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        base_url = f"http://127.0.0.1:{http_port}"
        http_client = EnvdClient(http_url=f"{base_url}/envd", token="http-secret-99")
        try:
            for _ in range(50):
                if await http_client.health():
                    break
                await asyncio.sleep(0.05)
            async with aiohttp.ClientSession() as raw:
                async with raw.get(f"{base_url}/healthz") as hz:
                    assert hz.status == 200
                    assert hz.headers.get("X-RLinf-Envd") == "1"
                async with raw.post(f"{base_url}/envd", data=b"\x01") as unauth:
                    assert unauth.status == 401
            # Raw TCP test for malformed Content-Length -> 400 and Transfer-Encoding -> 501
            r1, w1 = await asyncio.open_connection("127.0.0.1", http_port)
            w1.write(
                b"POST /envd HTTP/1.1\r\nHost: localhost\r\nContent-Length: nope\r\n\r\n"
            )
            await w1.drain()
            line1 = await r1.readline()
            w1.close()
            await w1.wait_closed()
            assert b"400 Bad Request" in line1

            r2, w2 = await asyncio.open_connection("127.0.0.1", http_port)
            w2.write(
                b"POST /envd HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n"
            )
            await w2.drain()
            line2 = await r2.readline()
            w2.close()
            await w2.wait_closed()
            assert b"501 Not Implemented" in line2

            await http_client.put_file("h.bin", b"http-envd-payload")
            assert await http_client.get_file("h.bin") == b"http-envd-payload"
            with pytest.raises(
                RuntimeError, match="escape|traversal|outside|workspace"
            ):
                await http_client.get_file("../escape.txt")
            ex_h = await http_client.exec(
                'printf "%s" "$HTTP_ENV"', env={"HTTP_ENV": "hello-http"}
            )
            assert ex_h.stdout == "hello-http"
            await http_client.reset()
            assert not (ws_http / "h.bin").exists()
            await http_client.shutdown()
        finally:
            await http_client.aclose()
            if proc_http.returncode is None:
                proc_http.terminate()
            await proc_http.wait()

    asyncio.run(_run())


def test_k8s_agent_sandbox_crds_and_live_sandbox_router(tmp_path):
    import socket

    import aiohttp

    from rlinf.envs.runtime import AgentSandboxInstance, K8sSandboxConfig
    from rlinf.envs.runtime.remote import K8sSandboxRuntime

    # 1. Config parsing + CRD manifest generation (zero-edit InitContainer + emptyDir)
    manifest = EnvManifest(
        name="swe_k8s",
        mode="session",
        runtime="k8s",
        image="ghcr.io/org/swe-bench:v1",
        resources=ResourceSpec(cpu=2.0, memory_mb=4096, gpu=0.0),
    )
    lease = LeaseSpec(
        lease_id="k8s-lease-1",
        resources=manifest.resources,
        task={
            "k8s": {
                "mode": "agent_sandbox",
                "namespace": "rl-prod",
                "router_url": "http://sandbox-router.rl-prod.svc:8080/",
                "template_name": "swe-template",
                "port": 8888,
                "protocol": "auto",
                "token": "k8s-tok",
            }
        },
    )
    cfg = K8sSandboxConfig.from_manifest_and_lease(manifest, lease)
    assert cfg.mode == "agent_sandbox"
    assert cfg.namespace == "rl-prod"
    assert cfg.router_url == "http://sandbox-router.rl-prod.svc:8080"
    assert cfg.port == 8888
    assert cfg.token == "k8s-tok"

    bad_lease = LeaseSpec(lease_id="bad", task={"k8s": {"mode": "unknown"}})
    with pytest.raises(ValueError, match="k8s.mode"):
        K8sSandboxConfig.from_manifest_and_lease(manifest, bad_lease)
    with pytest.raises(ValueError, match="k8s.port"):
        K8sSandboxConfig.from_manifest_and_lease(
            manifest, LeaseSpec(lease_id="p0", task={"k8s": {"port": 0}})
        )
    with pytest.raises(ValueError, match="claim_ready_timeout_s"):
        K8sSandboxConfig.from_manifest_and_lease(
            manifest,
            LeaseSpec(lease_id="t0", task={"k8s": {"claim_ready_timeout_s": 0}}),
        )

    manifest_with_k8s_env = EnvManifest(
        name="swe_k8s",
        mode="session",
        runtime="k8s",
        image="ghcr.io/org/swe-bench:v1",
        env_vars={"RLINF_K8S_TOKEN": "should-not-leak", "APP_ENV": "1"},
        resources=ResourceSpec(cpu=2.0, memory_mb=4096, gpu=0.0),
    )
    tpl = K8sSandboxRuntime.build_sandbox_template_manifest(
        template_name="swe-template",
        namespace="rl-prod",
        manifest=manifest_with_k8s_env,
        lease=lease,
        runtime_class="gvisor",
        port=8888,
        inject_envd=True,
        envd_image="ghcr.io/rlinf/rlinf-envd:v1",
        token_env_name="SANDBOX_SECRET",
    )
    assert tpl["apiVersion"] == "extensions.agents.x-k8s.io/v1alpha1"
    assert tpl["kind"] == "SandboxTemplate"
    pod_spec = tpl["spec"]["podTemplate"]["spec"]
    assert pod_spec["runtimeClassName"] == "gvisor"
    assert pod_spec["initContainers"][0]["name"] == "inject-rlinf-envd"
    assert pod_spec["initContainers"][0]["image"] == "ghcr.io/rlinf/rlinf-envd:v1"
    assert pod_spec["volumes"] == [{"name": "rlinf-envd-bin", "emptyDir": {}}]
    assert pod_spec["containers"][0]["command"] == [
        "/opt/rlinf/rlinf-envd",
        "--http",
        "0.0.0.0:8888",
        "--workspace",
        "/workspace",
    ]
    container_env_map = {
        e["name"]: e["value"] for e in pod_spec["containers"][0]["env"]
    }
    assert "RLINF_K8S_TOKEN" not in container_env_map
    assert container_env_map["APP_ENV"] == "1"
    assert container_env_map["RLINF_ENVD_TOKEN"] == "$(SANDBOX_SECRET)"
    assert pod_spec["containers"][0]["readinessProbe"]["httpGet"]["path"] == "/healthz"
    with pytest.raises(ValueError, match="token_env_name"):
        K8sSandboxRuntime.build_sandbox_template_manifest(
            template_name="bad-tok",
            namespace="rl-prod",
            manifest=manifest,
            lease=lease,
            token_env_name="BAD;rm -rf /",
        )

    warm_pool = K8sSandboxRuntime.build_warm_pool_manifest(
        pool_name="swe-warm",
        template_name="swe-template",
        namespace="rl-prod",
        replicas=16,
    )
    assert warm_pool["kind"] == "SandboxWarmPool"
    assert warm_pool["spec"]["replicas"] == 16
    assert warm_pool["spec"]["sandboxTemplateRef"]["name"] == "swe-template"

    claim = K8sSandboxRuntime.build_sandbox_claim_manifest(
        claim_name="rlinf-claim-1",
        template_name="swe-template",
        namespace="rl-prod",
        env_name="swe_k8s",
    )
    assert claim["kind"] == "SandboxClaim"
    assert claim["spec"]["sandboxTemplateRef"]["name"] == "swe-template"

    # 2. Live sandbox-router reverse proxy -> real rlinf-envd --http (auto detects envd)
    # 3. Live sandbox-router -> standard Agent Sandbox HTTP endpoints (auto fallback)
    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    async def _run_live_routers():
        # Part A: Standard Agent Sandbox HTTP backend behind sandbox-router
        std_ws = tmp_path / "std-sb-ws"
        std_ws.mkdir()
        seen_headers: list[dict[str, str]] = []

        def _check_router_headers(req: web.Request) -> None:
            seen_headers.append(
                {
                    "id": req.headers.get("X-Sandbox-ID", ""),
                    "ns": req.headers.get("X-Sandbox-Namespace", ""),
                    "port": req.headers.get("X-Sandbox-Port", ""),
                }
            )
            if (
                req.headers.get("X-Sandbox-ID") != "sb-std-7"
                or req.headers.get("X-Sandbox-Namespace") != "rl-prod"
                or req.headers.get("X-Sandbox-Port") != "8888"
            ):
                raise web.HTTPBadRequest(text="missing sandbox-router headers")

        async def _std_health(req: web.Request) -> web.Response:
            _check_router_headers(req)
            return web.json_response({"status": "ok"})

        async def _std_healthz(req: web.Request) -> web.Response:
            _check_router_headers(req)
            # No X-RLinf-Envd header -> triggers agent_sandbox_http fallback
            return web.Response(text="ok")

        async def _std_exec(req: web.Request) -> web.Response:
            _check_router_headers(req)
            body = await req.json()
            env_map = dict(os.environ)
            env_map.update(body.get("env") or {})
            proc = await asyncio.create_subprocess_shell(
                body["command"],
                cwd=str(std_ws),
                env=env_map,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out, err = await proc.communicate()
            return web.json_response(
                {
                    "exit_code": proc.returncode,
                    "stdout": out.decode("utf-8"),
                    "stderr": err.decode("utf-8"),
                }
            )

        async def _std_upload(req: web.Request) -> web.Response:
            _check_router_headers(req)
            rel = req.query["path"]
            reader = await req.multipart()
            part = await reader.next()
            assert part is not None
            data = await part.read()
            dst = std_ws / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            return web.json_response({"ok": True})

        async def _std_download(req: web.Request) -> web.Response:
            _check_router_headers(req)
            rel = req.match_info["rel"]
            src = std_ws / rel
            if not src.is_file():
                raise web.HTTPNotFound()
            return web.Response(body=src.read_bytes())

        std_app = web.Application()
        std_app.router.add_get("/health", _std_health)
        std_app.router.add_get("/healthz", _std_healthz)
        std_app.router.add_post("/execute", _std_exec)
        std_app.router.add_post("/upload", _std_upload)
        std_app.router.add_get("/download/{rel:.*}", _std_download)
        std_runner = web.AppRunner(std_app)
        await std_runner.setup()
        std_site = web.TCPSite(std_runner, "127.0.0.1", 0)
        await std_site.start()
        std_port = std_site._server.sockets[0].getsockname()[1]

        inst_std = AgentSandboxInstance(
            instance_id="l-std",
            claim_name="claim-std",
            sandbox_id="sb-std-7",
            namespace="rl-prod",
            router_url=f"http://127.0.0.1:{std_port}",
            port=8888,
            protocol="auto",
        )
        try:
            assert await inst_std.health() is True
            assert inst_std.active_protocol == "agent_sandbox_http"
            await inst_std.put_file("nested/a.txt", b"hello-std-sandbox")
            assert await inst_std.get_file("nested/a.txt") == b"hello-std-sandbox"
            ex = await inst_std.exec(
                'printf "%s:%s" "$SB_ENV" "$(cat nested/a.txt)"',
                env={"SB_ENV": "ok"},
            )
            assert ex.exit_code == 0
            assert ex.stdout == "ok:hello-std-sandbox"
            with pytest.raises(ValueError, match="relative|escape|workspace|cwd"):
                await inst_std.get_file("../escape.txt")
            with pytest.raises(ValueError, match="relative|escape|workspace|cwd"):
                await inst_std.exec("pwd", cwd="../etc")
            assert len(seen_headers) >= 4
        finally:
            await inst_std.aclose()
            await std_runner.cleanup()

        # Part B: Real rlinf-envd --http behind a live sandbox-router reverse proxy
        if shutil.which("cargo") is None:
            return
        envd_bin = EnvInstaller._maybe_build_local_envd(
            tmp_path / "k8s-bin" / "rlinf-envd"
        )
        assert envd_bin is not None
        envd_ws = tmp_path / "k8s-envd-ws"
        envd_ws.mkdir()
        envd_port = _free_port()
        envd_proc = await asyncio.create_subprocess_exec(
            str(envd_bin),
            "--http",
            f"127.0.0.1:{envd_port}",
            "--token",
            "router-tok-77",
            "--workspace",
            str(envd_ws),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        # Real reverse-proxy simulating kubernetes-sigs/agent-sandbox sandbox-router
        # Injects 1 transient 503 on /healthz to prove negotiate_protocol does NOT latch wrong protocol!
        proxy_session = aiohttp.ClientSession()
        routed_count = 0
        transient_503_left = 1

        async def _proxy_handler(req: web.Request) -> web.Response:
            nonlocal routed_count, transient_503_left
            if (
                req.headers.get("X-Sandbox-ID") != "sb-envd-42"
                or req.headers.get("X-Sandbox-Namespace") != "rl-prod"
                or req.headers.get("X-Sandbox-Port") != "8888"
            ):
                raise web.HTTPBadRequest(text="invalid sandbox-router headers")
            routed_count += 1
            if req.path == "/healthz" and transient_503_left > 0:
                transient_503_left -= 1
                return web.Response(status=503, text="pod warming")
            fwd_headers = {}
            if "Authorization" in req.headers:
                fwd_headers["Authorization"] = req.headers["Authorization"]
            if "Content-Type" in req.headers:
                fwd_headers["Content-Type"] = req.headers["Content-Type"]
            body = await req.read()
            async with proxy_session.request(
                req.method,
                f"http://127.0.0.1:{envd_port}{req.path_qs}",
                headers=fwd_headers,
                data=body if body else None,
            ) as upstream:
                resp_body = await upstream.read()
                resp_headers = {}
                if "X-RLinf-Envd" in upstream.headers:
                    resp_headers["X-RLinf-Envd"] = upstream.headers["X-RLinf-Envd"]
                return web.Response(
                    status=upstream.status, body=resp_body, headers=resp_headers
                )

        proxy_app = web.Application()
        proxy_app.router.add_route("*", "/{tail:.*}", _proxy_handler)
        proxy_runner = web.AppRunner(proxy_app)
        await proxy_runner.setup()
        proxy_site = web.TCPSite(proxy_runner, "127.0.0.1", 0)
        await proxy_site.start()
        proxy_port = proxy_site._server.sockets[0].getsockname()[1]

        inst_envd = AgentSandboxInstance(
            instance_id="l-envd",
            claim_name="claim-envd",
            sandbox_id="sb-envd-42",
            namespace="rl-prod",
            router_url=f"http://127.0.0.1:{proxy_port}",
            port=8888,
            protocol="auto",
            token="router-tok-77",
        )
        try:
            for _ in range(50):
                try:
                    async with proxy_session.get(
                        f"http://127.0.0.1:{envd_port}/healthz"
                    ) as r:
                        if r.status == 200:
                            break
                except aiohttp.ClientError:
                    await asyncio.sleep(0.05)
            # First health() hits transient 503 -> returns False without latching agent_sandbox_http
            assert await inst_envd.health() is False
            assert inst_envd.active_protocol == "auto"
            # Second health() succeeds and latches envd!
            assert await inst_envd.health() is True
            assert inst_envd.active_protocol == "envd"
            await inst_envd.put_file("k8s.dat", b"\x01\x02envd-over-router")
            assert await inst_envd.get_file("k8s.dat") == b"\x01\x02envd-over-router"
            ex_e = await inst_envd.exec(
                'printf "%s" "$K8S_VAR"', env={"K8S_VAR": "routed-ok"}
            )
            assert ex_e.exit_code == 0
            assert ex_e.stdout == "routed-ok"
            await inst_envd.reset()
            assert not (envd_ws / "k8s.dat").exists()
            assert routed_count >= 5
        finally:
            await inst_envd.aclose()
            await proxy_runner.cleanup()
            await proxy_session.close()
            envd_proc.terminate()
            await envd_proc.wait()

    asyncio.run(_run_live_routers())
