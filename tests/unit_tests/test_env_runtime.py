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
    SyncEnvPool,
)
from rlinf.envs.runtime import (
    CoWWorkspaceMixin,
    EnvdClient,
    LeaseSpec,
    OpenEnvAdapter,
    RuntimeCapabilities,
    RuntimeDriver,
    RuntimeInstance,
)
from rlinf.envs.runtime.drivers.bwrap import BwrapRuntime
from rlinf.envs.runtime.drivers.nono import NonoRuntime
from rlinf.scheduler import HTTPClient, HTTPServer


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
        "from rlinf.envs import EnvManifest, EnvRegistry\n"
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
    cargo_toml = (
        repo_root / "rlinf" / "envs" / "runtime" / "drivers" / "envd" / "Cargo.toml"
    )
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
        tunnel_server = HTTPServer(host="127.0.0.1", port=0)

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
            # already-running asyncio event loop (e.g. inside a Ray Worker),
            # after the previous exclusive batch client has released the server.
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
            lease_ttl_s=1.5,
            reap_interval_s=0.05,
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
                deadline = asyncio.get_running_loop().time() + 3.0
                while (
                    sandbox_pool.warm_count < 2
                    and asyncio.get_running_loop().time() < deadline
                ):
                    await asyncio.sleep(0.05)
                assert sandbox_pool.warm_count == 2
                remote_pool._active_sessions.clear()

                # Plain external HTTP/JSON client (no RLF1/SHM knowledge) works on
                # the exact same EnvServer routes (/acquire, /put_file, /get_file, /step, /release).
                import base64

                async with HTTPClient(endpoint) as raw_http:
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
        mock_openenv = HTTPServer(host="127.0.0.1", port=0)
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
            while len(server._http._connections) > 0 and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            assert len(server._http._connections) == 0

            # 2. Client B re-attaches to the SAME warm resident server via WebSocket stream.
            async with HTTPClient(server.url, transport="ws-stream") as ws_cli:
                obs_b = await ws_cli.post_frame("/reset", {"batch": True})
                assert ws_cli.negotiated_transport == "ws-stream"
                assert torch.equal(obs_b["state"], obs_a["state"])
                out_b = await ws_cli.post_frame(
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
    cargo_toml = (
        repo_root / "rlinf" / "envs" / "runtime" / "drivers" / "envd" / "Cargo.toml"
    )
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
            network=False,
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


def test_sync_env_pool_local_vector_affinity_and_attr_passthrough():
    """Local vector SyncEnvPool runs on the calling thread and forwards env hooks."""
    import threading

    from rlinf.envs.utils import get_env_attr

    caller_tid = threading.get_ident()
    observed_tids: list[int] = []

    class _LocalVectorSim:
        def __init__(self, num_envs: int, **_kwargs):
            self.num_envs = num_envs
            self.seed = 42
            self.is_start = False
            self.closed = False
            self.reset_state_updates = 0
            observed_tids.append(threading.get_ident())

        def reset(self):
            observed_tids.append(threading.get_ident())
            return {"state": torch.zeros((self.num_envs, 2))}, {}

        def chunk_step(self, actions):
            observed_tids.append(threading.get_ident())
            return (
                {"state": actions[:, 0]},
                torch.ones((self.num_envs, 1)),
                torch.zeros((self.num_envs, 1), dtype=torch.bool),
                torch.zeros((self.num_envs, 1), dtype=torch.bool),
                [{}],
            )

        def update_reset_state_ids(self):
            self.reset_state_updates += 1

        def set_eval_budget_steps(self, steps: int):
            self.budget = steps

        def close(self):
            self.closed = True

    class _OffloadableVectorSim(_LocalVectorSim):
        def __init__(self, num_envs: int, **_kwargs):
            super().__init__(num_envs, **_kwargs)
            self.offloaded = False

        def offload(self):
            self.offloaded = True

        def onload(self):
            self.offloaded = False

    EnvRegistry.register(
        "unit_local_vec_no_offload",
        mode="vector",
        runtime="venv",
        loader=_LocalVectorSim,
        force=True,
    )
    EnvRegistry.register(
        "unit_local_vec_with_offload",
        mode="vector",
        runtime="venv",
        loader=_OffloadableVectorSim,
        force=True,
    )
    try:
        sync_env = EnvPool(
            "unit_local_vec_no_offload",
            num_envs=3,
            env_cfg={},
        ).sync()
        sync_env.start()
        assert isinstance(sync_env, SyncEnvPool)
        assert sync_env._direct_local is True
        assert sync_env._loop is None

        sync_env.is_start = True
        assert sync_env.env.is_start is True
        obs, _ = sync_env.reset()
        assert obs["state"].shape == (3, 2)
        next_obs, _, _, _, _ = sync_env.chunk_step(torch.ones((3, 1, 2)))
        assert float(next_obs["state"][0, 0]) == pytest.approx(1.0)
        sync_env.update_reset_state_ids()
        assert sync_env.env.reset_state_updates == 1
        assert observed_tids == [caller_tid, caller_tid, caller_tid]
        assert get_env_attr(sync_env, "seed") == 42
        assert callable(get_env_attr(sync_env, "set_eval_budget_steps"))
        # Must NOT advertise offload when the local simulator lacks it.
        assert get_env_attr(sync_env, "offload") is None
        inner_ref = sync_env.env
        sync_env.close()
        assert inner_ref.closed is True

        # Offloadable simulator exposes offload/onload through get_env_attr,
        # and SyncEnvPool.pause()/resume() enforce idempotency.
        offload_env = EnvPool(
            "unit_local_vec_with_offload",
            num_envs=2,
            env_cfg={},
        ).sync()
        offload_env.start()
        assert callable(get_env_attr(offload_env, "offload"))
        offload_env.pause()
        assert offload_env.env.offloaded is True
        offload_env.resume()
        assert offload_env.env.offloaded is False
        offload_env.close()
    finally:
        EnvRegistry.unregister("unit_local_vec_no_offload")
        EnvRegistry.unregister("unit_local_vec_with_offload")


def test_env_session_closed_isolation_and_vector_acquire_guard(tmp_path: Path):
    """Closed EnvSession must not access recycled sandboxes; multi-lane vector acquire raises."""

    async def _run() -> None:
        pool = EnvPool(
            "python_sandbox",
            num_envs=1,
            runtime="venv",
            dir=tmp_path / "envdir",
            scratch_dir=tmp_path / "scratch",
            warm_size=1,
        )
        async with pool:
            sess_a = await pool.acquire()
            await sess_a.put_file("secret.txt", b"caller-a")
            await sess_a.close()
            assert sess_a.instance is None

            sess_b = await pool.acquire()
            await sess_b.put_file("secret.txt", b"caller-b")
            # Stale handle from Caller A must be rejected on every mutating/IO method.
            with pytest.raises(RuntimeError, match="closed"):
                await sess_a.exec("cat secret.txt")
            with pytest.raises(RuntimeError, match="closed"):
                await sess_a.get_file("secret.txt")
            with pytest.raises(RuntimeError, match="closed"):
                await sess_a.put_file("secret.txt", b"pwned")
            with pytest.raises(RuntimeError, match="closed"):
                await sess_a.reset()
            with pytest.raises(RuntimeError, match="closed"):
                await sess_a.step("echo hi")
            with pytest.raises(RuntimeError, match="closed"):
                await sess_a.fork(1)
            # Caller B's workspace remained untouched.
            assert await sess_b.get_file("secret.txt") == b"caller-b"
            await sess_b.close()

            # Concurrent warm() must never oversubscribe num_envs.
            counts = await asyncio.gather(pool.warm(1), pool.warm(1), pool.warm(1))
            assert max(counts) <= 1
            assert pool.warm_count <= 1

    asyncio.run(_run())

    class _DummyVec:
        def __init__(self, num_envs: int = 2) -> None:
            self.num_envs = num_envs

        def reset(self, seed=None):
            del seed
            return torch.zeros((self.num_envs, 2))

        def step(self, actions):
            return actions, torch.zeros(self.num_envs), torch.zeros(self.num_envs), {}

        def close(self):
            pass

    EnvRegistry.register(
        "unit_vec_multi_lane_guard",
        mode="vector",
        runtime="venv",
        loader=_DummyVec,
        force=True,
    )
    try:

        async def _check_vec_guard() -> None:
            vec_pool = EnvPool("unit_vec_multi_lane_guard", num_envs=2, env_cfg={})
            async with vec_pool:
                with pytest.raises(NotImplementedError, match="lockstep vector"):
                    await vec_pool.acquire()

        asyncio.run(_check_vec_guard())
    finally:
        EnvRegistry.unregister("unit_vec_multi_lane_guard")


@pytest.mark.parametrize(
    "transport", ["connection", "ws-stream", "http-frame", "http-json"]
)
def test_env_server_binary_file_io_and_rpc_error_across_all_transports(
    tmp_path: Path, transport: str
):
    """Binary put_file/get_file and RPCError(404) must work identically across all 4 transports."""
    from rlinf.scheduler import RPCError

    binary_payload = bytes(range(256)) * 4 + b"\x00\xff\xfe\xfd"

    async def _run() -> None:
        local_pool = EnvPool(
            "python_sandbox",
            num_envs=2,
            runtime="venv",
            dir=tmp_path / "envdir",
            scratch_dir=tmp_path / "scratch",
            warm_size=1,
        )
        server = EnvServer(local_pool, host="127.0.0.1", port=0, lease_ttl_s=60.0)
        async with server:
            remote_pool = EnvPool(
                "python_sandbox",
                num_envs=2,
                endpoint=server.url,
                transport=transport,  # type: ignore[arg-type]
            )
            async with remote_pool:
                sess = await remote_pool.acquire()
                await sess.put_file("blob.bin", binary_payload)
                got = await sess.get_file("blob.bin")
                assert got == binary_payload
                await sess.close()

                # Batch reset() / step() must return StepResult objects across ALL 4 transports,
                # including http-json (Env-M1), and clean remote close must free server batch slots (Env-M4).
                batch_reset = await remote_pool.reset()
                assert len(batch_reset) == 2
                assert all(isinstance(r, StepResult) for r in batch_reset)
                batch_step = await remote_pool.step(
                    [{"cmd": "echo a"}, {"cmd": "echo b"}]
                )
                assert len(batch_step) == 2
                assert all(isinstance(r, StepResult) for r in batch_step)

                # Unknown lease returns transport-agnostic RPCError(404) across ALL 4 transports (R2-M6).
                assert remote_pool._http_client is not None
                with pytest.raises(RPCError) as exc_info:
                    await remote_pool._http_client.post_frame(
                        "/get_file",
                        {"lease_id": "missing-lease", "rel_path": "blob.bin"},
                    )
                assert exc_info.value.status == 404
            # Clean remote_pool.__aexit__ must immediately release server batch sessions.
            assert len(local_pool._batch_sessions) == 0

    asyncio.run(_run())


def test_env_server_batch_reaping_and_distributed_merge_and_config_validation(
    tmp_path: Path,
):
    """Verify EnvServer batch reaping, DistributedEnvPoolBackend vector/chunk merge, and config validation."""
    from typing import Any

    import numpy as np
    from omegaconf import OmegaConf

    from rlinf.config import resolve_embodied_env_defaults, validate_env_runtime_cfg
    from rlinf.envs.runtime.ray_pool import DistributedEnvPoolBackend

    # 1. Batch session reaping on client expiry (C6).
    async def _check_batch_reap() -> None:
        pool = EnvPool(
            "python_sandbox",
            num_envs=2,
            runtime="venv",
            dir=tmp_path / "envdir",
            scratch_dir=tmp_path / "scratch",
            warm_size=0,
        )
        server = EnvServer(
            pool, host="127.0.0.1", port=0, lease_ttl_s=0.05, reap_interval_s=10.0
        )
        async with server:
            remote = EnvPool("python_sandbox", num_envs=2, endpoint=server.url)
            await remote.start()
            try:
                await remote.reset()
                assert len(pool._batch_sessions) == 2
                # Stop client heartbeat to simulate crash, wait past lease_ttl_s, reap.
                if remote._heartbeat_task is not None:
                    remote._heartbeat_task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await remote._heartbeat_task
                    remote._heartbeat_task = None
                await asyncio.sleep(0.1)
                reclaimed = await server.reap_expired_clients()
                assert reclaimed >= 2
                assert len(pool._batch_sessions) == 0
            finally:
                await remote.close()

    asyncio.run(_check_batch_reap())

    # 2. DistributedEnvPoolBackend tuple, np.ndarray, and chunk_step merging (C4).
    s0 = (
        {"img": torch.zeros((2, 3)), "arr": np.ones((2, 1))},
        torch.tensor([1.0, 2.0]),
        torch.tensor([False, True]),
        torch.tensor([False, False]),
        {"k": np.array([10, 20])},
    )
    s1 = (
        {"img": torch.ones((2, 3)), "arr": np.full((2, 1), 2.0)},
        torch.tensor([3.0, 4.0]),
        torch.tensor([True, False]),
        torch.tensor([False, True]),
        {"k": np.array([30, 40])},
    )
    merged = DistributedEnvPoolBackend._merge_shard_outputs([s0, s1])
    assert isinstance(merged, tuple) and len(merged) == 5
    assert merged[0]["img"].shape == (4, 3)
    assert np.array_equal(merged[0]["arr"], np.array([[1.0], [1.0], [2.0], [2.0]]))
    assert np.array_equal(merged[4]["k"], np.array([10, 20, 30, 40]))

    chunk_s0 = (
        [{"obs": torch.zeros((2, 4))}, {"obs": torch.ones((2, 4))}],
        torch.zeros((2, 2)),
        torch.zeros((2, 2), dtype=torch.bool),
        torch.zeros((2, 2), dtype=torch.bool),
        [{"step": np.array([0, 1])}, {"step": np.array([2, 3])}],
    )
    chunk_s1 = (
        [{"obs": torch.full((2, 4), 2.0)}, {"obs": torch.full((2, 4), 3.0)}],
        torch.ones((2, 2)),
        torch.ones((2, 2), dtype=torch.bool),
        torch.zeros((2, 2), dtype=torch.bool),
        [{"step": np.array([4, 5])}, {"step": np.array([6, 7])}],
    )
    merged_chunk = DistributedEnvPoolBackend._merge_chunk_step_outputs(
        [chunk_s0, chunk_s1]
    )
    assert (
        len(merged_chunk[0]) == 2
    )  # chunk_size preserved (NOT world_size * chunk_size)
    assert merged_chunk[0][0]["obs"].shape == (4, 4)
    assert merged_chunk[0][1]["obs"].shape == (4, 4)
    assert np.array_equal(merged_chunk[4][0]["step"], np.array([0, 1, 4, 5]))

    # 3. Config validation & embodied eval defaults (M2).
    with pytest.raises(ValueError, match="transport_compression"):
        validate_env_runtime_cfg(
            OmegaConf.create({"env": {"transport_compression": "bogus"}})
        )
    with pytest.raises(ValueError, match="HTTP/HTTPS"):
        validate_env_runtime_cfg(
            OmegaConf.create({"env": {"train": {"endpoint": "ftp://bad:1234"}}})
        )
    eval_cfg: dict[str, Any] = {
        "use_fixed_reset_state_ids": True,
        "init_params": {"control_mode": None},
    }
    resolve_embodied_env_defaults(
        "maniskill",
        eval_cfg,
        {"actor": {"model": {"policy_setup": "panda-ee-dpos"}}},
        mode="eval",
    )
    assert eval_cfg["_reconfigure_on_full_reset"] is True
    assert eval_cfg["init_params"]["control_mode"] == "pd_ee_delta_pos"

    # 4. Round 2 regressions: asymmetric embodied infos merge, env_cfgs validation,
    #    EnvServeConfig list endpoint + transport stripping, SyncEnvSession double-close,
    #    EnvPool close waking blocked acquire(), and EnvWorker._shutdown(unregister=False).
    asym_s0 = {
        "success": torch.tensor([True, False]),
        "_final_info": torch.tensor([True, False]),
        "final_info": {"episode": {"return": torch.tensor([1.5, 0.0])}},
        "final_observation": torch.ones((2, 3)),
        "scalar_metric": torch.tensor(1.0),
    }
    asym_s1 = {
        "success": torch.tensor([False, False]),
        "final_info": None,
        "final_observation": None,
        "scalar_metric": torch.tensor(2.0),
    }
    merged_asym = DistributedEnvPoolBackend._merge_shard_outputs(
        [asym_s0, asym_s1], shard_sizes=[2, 2]
    )
    assert torch.equal(
        merged_asym["success"], torch.tensor([True, False, False, False])
    )
    assert torch.equal(
        merged_asym["_final_info"], torch.tensor([True, False, False, False])
    )
    assert torch.allclose(
        merged_asym["final_info"]["episode"]["return"],
        torch.tensor([1.5, 0.0, 0.0, 0.0]),
    )
    assert merged_asym["final_observation"].shape == (4, 3)
    assert torch.allclose(merged_asym["scalar_metric"], torch.tensor([1.0, 2.0]))

    with pytest.raises(ValueError, match="non-empty list"):
        validate_env_runtime_cfg(OmegaConf.create({"env": {"train": {"endpoint": []}}}))
    with pytest.raises(ValueError, match="transport_compression"):
        validate_env_runtime_cfg(
            OmegaConf.create(
                {
                    "env": {
                        "train": {"envs": {"sim_a": {"transport_compression": "bogus"}}}
                    }
                }
            )
        )

    list_ep_yaml = tmp_path / "list_ep.yaml"
    list_ep_yaml.write_text(
        "env:\n"
        "  train:\n"
        "    name: python_sandbox\n"
        "    num_envs: 2\n"
        "    transport_compression: lz4\n"
        "    endpoint:\n"
        "      - http://127.0.0.1:9101\n"
        "      - http://127.0.0.1:9102\n",
        encoding="utf-8",
    )
    serve_cfg = EnvServeConfig.from_yaml(list_ep_yaml, mode="train")
    assert serve_cfg.port == 9101
    assert "transport_compression" not in serve_cfg.env_cfg

    empty_ep_yaml = tmp_path / "empty_ep.yaml"
    empty_ep_yaml.write_text(
        "env:\n  train:\n    name: python_sandbox\n    endpoint: []\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-empty"):
        EnvServeConfig.from_yaml(empty_ep_yaml, mode="train")

    # SyncEnvPool.start() failure must clean up its background thread/loop without leaking.
    bad_sync_pool = EnvPool("nonexistent_env_for_sync_rollback", num_envs=1).sync()
    with pytest.raises(KeyError):
        bad_sync_pool.start()
    assert bad_sync_pool._loop is None and bad_sync_pool._thread is None

    # SyncEnvSession double-close idempotency (Env-M6) and EnvPool close wakes blocked acquire (Env-C2).
    async def _check_close_races() -> None:
        pool_race = EnvPool(
            "python_sandbox",
            num_envs=1,
            runtime="venv",
            dir=tmp_path / "race_envdir",
            scratch_dir=tmp_path / "race_scratch",
            warm_size=0,
        )
        await pool_race.start()
        s1 = await pool_race.acquire()
        waiter = asyncio.create_task(pool_race.acquire())
        await asyncio.sleep(0.05)
        assert not waiter.done()
        await asyncio.wait_for(pool_race.close(), timeout=3.0)
        with pytest.raises(RuntimeError, match="closed|closing"):
            await asyncio.wait_for(waiter, timeout=2.0)
        await s1.close()

    asyncio.run(_check_close_races())

    # SyncEnvSession double-close idempotency (Env-M6).
    async def _acquire_for_sync() -> tuple[EnvPool, Any]:
        p = EnvPool(
            "python_sandbox",
            num_envs=1,
            runtime="venv",
            dir=tmp_path / "sync_sess_dir",
            scratch_dir=tmp_path / "sync_sess_scratch",
        )
        await p.start()
        return p, await p.acquire()

    p_sync_owner, raw_sess = asyncio.run(_acquire_for_sync())
    try:
        with raw_sess.sync() as s_sync:
            s_sync.close()  # explicit close before __exit__ double-close
    finally:
        asyncio.run(p_sync_owner.close())

    # EnvWorker._shutdown accepts unregister=False matching Worker._shutdown contract (Env-C1).
    import inspect

    from rlinf.workers.env.env_worker import EnvWorker

    sig = inspect.signature(EnvWorker._shutdown)
    assert "unregister" in sig.parameters
    assert sig.parameters["unregister"].default is True

    # Round 4 regressions:
    # (a) Vector env without .close() (e.g. WorldModelEnv/G1MimicEnv) closes cleanly,
    # (b) reset()/step() clears _paused so repeated offload()/pause() cycles keep working,
    # (c) Hydra YAML with unset actor ${oc.env:...} + env.runtime/warm_size inheritance + combined placement.
    offload_calls = 0

    class _NoCloseOffloadVecEnv:
        def __init__(self, num_envs: int, **_kw: Any) -> None:
            self.num_envs = num_envs

        def reset(self, **_kw: Any) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
            return {"obs": torch.zeros((self.num_envs, 2))}, {}

        def step(
            self, actions: Any
        ) -> tuple[
            dict[str, torch.Tensor],
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            dict[str, Any],
        ]:
            del actions
            return (
                {"obs": torch.ones((self.num_envs, 2))},
                torch.zeros(self.num_envs),
                torch.zeros(self.num_envs, dtype=torch.bool),
                torch.zeros(self.num_envs, dtype=torch.bool),
                {},
            )

        def offload(self) -> None:
            nonlocal offload_calls
            offload_calls += 1

    EnvRegistry.register(
        "unit_no_close_vec",
        mode="vector",
        runtime="venv",
        loader=_NoCloseOffloadVecEnv,
        force=True,
    )
    try:
        with EnvPool("unit_no_close_vec", num_envs=2).sync() as vec_sync:
            vec_sync.reset()
            vec_sync.offload()
            assert offload_calls == 1
            # Stepping auto-onloads -> clears _paused so the next offload() runs again!
            vec_sync.step(torch.zeros((2, 1)))
            vec_sync.offload()
            assert offload_calls == 2
        # Exiting context manager on _NoCloseOffloadVecEnv must succeed with no AttributeError.
    finally:
        EnvRegistry.unregister("unit_no_close_vec")

    hydra_dir = tmp_path / "hydra_serve_test"
    hydra_dir.mkdir()
    (hydra_dir / "base_actor.yaml").write_text(
        "model:\n"
        "  policy_setup: panda-ee-dpos\n"
        "  model_path: ${oc.env:RLINF_UNSET_MODEL_PATH_TEST}\n",
        encoding="utf-8",
    )
    train_yaml = hydra_dir / "train_cfg.yaml"
    train_yaml.write_text(
        "defaults:\n"
        "  - base_actor@actor\n"
        "  - _self_\n"
        "cluster:\n"
        "  num_nodes: 1\n"
        "  component_placement:\n"
        "    actor, env: all\n"
        "env:\n"
        "  runtime: bwrap\n"
        "  warm_size: 1\n"
        "  train:\n"
        "    name: python_sandbox\n"
        "    num_envs: 4\n",
        encoding="utf-8",
    )
    parsed_hydra = EnvServeConfig.from_yaml(train_yaml, mode="train")
    assert parsed_hydra.runtime == "bwrap"
    assert parsed_hydra.warm_size == 1
    assert parsed_hydra.cluster_slice.get("env_placement") == "all"

    # Round 5 regressions:
    # (a) All-None intermediate chunk_step frames merge to None (not [None, None]),
    # (b) EnvServer.stop() completes promptly while another client is blocked in /acquire.
    assert DistributedEnvPoolBackend._merge_shard_outputs([None, None]) is None
    chunk_none = DistributedEnvPoolBackend._merge_chunk_step_outputs(
        [([None, {"x": torch.zeros((2, 1))}],), ([None, {"x": torch.ones((2, 1))}],)],
        shard_sizes=[2, 2],
    )
    assert chunk_none[0][0] is None
    assert chunk_none[0][1]["x"].shape == (4, 1)

    async def _check_server_stop_wakes_blocked_acquire() -> None:
        p_srv = EnvPool(
            "python_sandbox",
            num_envs=1,
            runtime="venv",
            dir=tmp_path / "stop_envdir",
            scratch_dir=tmp_path / "stop_scratch",
            warm_size=0,
        )
        srv = EnvServer(p_srv, host="127.0.0.1", port=0, lease_ttl_s=60.0)
        await srv.start()
        cli_a = EnvPool("python_sandbox", num_envs=1, endpoint=srv.url)
        cli_b = EnvPool("python_sandbox", num_envs=1, endpoint=srv.url)
        try:
            sess_a = await cli_a.acquire()
            blocked_acq = asyncio.create_task(cli_b.acquire())
            await asyncio.sleep(0.08)
            assert not blocked_acq.done()
            await asyncio.wait_for(srv.stop(), timeout=3.0)
            with pytest.raises(Exception):
                await asyncio.wait_for(blocked_acq, timeout=2.0)
            try:
                await sess_a.close()
            except Exception:
                pass
        finally:
            await cli_a.close()
            await cli_b.close()

    asyncio.run(_check_server_stop_wakes_blocked_acquire())


def test_env_server_exclusive_batch_ownership_and_shard_validation(tmp_path):
    """F5 & F6: Exclusive batch ownership (409 on conflict) and shard sizing/endpoint validation."""
    from rlinf.scheduler import RPCError, TransportError

    @EnvRegistry.register(
        "unit_counter_owned", mode="vector", runtime="venv", force=True
    )
    class _CounterOwnedEnv:
        def __init__(self, num_envs: int = 1, **_kw):
            self.num_envs = num_envs
            self.count = torch.zeros(num_envs, dtype=torch.float32)
            self.is_start = True

        def reset(self, seed=None):
            del seed
            self.count.zero_()
            return {"count": self.count.clone()}, {}

        def step(self, actions):
            self.count += torch.as_tensor(actions, dtype=torch.float32)
            done = torch.zeros(self.num_envs, dtype=torch.bool)
            return (
                {"count": self.count.clone()},
                self.count.clone(),
                done,
                done.clone(),
                {},
            )

        def update_reset_state_ids(self):
            return None

    async def _run() -> None:
        pool = EnvPool("unit_counter_owned", num_envs=2)
        srv = EnvServer(pool, host="127.0.0.1", port=0, lease_ttl_s=60.0)
        async with srv:
            # F6: Mismatched num_envs or env name must be rejected on start().
            with pytest.raises(ValueError, match="expected 1"):
                async with EnvPool("unit_counter_owned", num_envs=1, endpoint=srv.url):
                    pass
            with pytest.raises(ValueError, match="serves environment"):
                async with EnvPool("other_env_name", num_envs=2, endpoint=srv.url):
                    pass

            # F5: Client A owns the batch exclusively; Client B gets 409 on all mutations.
            cli_a = EnvPool("unit_counter_owned", num_envs=2, endpoint=srv.url)
            cli_b = EnvPool("unit_counter_owned", num_envs=2, endpoint=srv.url)
            await cli_a.start()
            await cli_b.start()
            try:
                await cli_a.reset()
                obs1, _, _, _, _ = await cli_a.step(torch.ones(2))
                assert float(obs1["count"][0]) == 1.0

                with pytest.raises(RPCError) as exc_r:
                    await cli_b.reset()
                assert exc_r.value.status == 409
                with pytest.raises(RPCError) as exc_s:
                    await cli_b.step(torch.ones(2))
                assert exc_s.value.status == 409
                with pytest.raises(RPCError) as exc_c:
                    await cli_b.chunk_step(torch.ones((2, 2)))
                assert exc_c.value.status == 409
                with pytest.raises(TransportError) as exc_st:
                    await cli_b.set_is_start(False)
                assert exc_st.value.status == 409
                with pytest.raises(TransportError) as exc_u:
                    await cli_b.update_reset_state_ids()
                assert exc_u.value.status == 409

                # Client A's state was untouched and advances cleanly to 2.0.
                obs2, _, _, _, _ = await cli_a.step(torch.ones(2))
                assert float(obs2["count"][0]) == 2.0
            finally:
                await cli_a.close()

            # After Client A releases on close(), Client B can claim the batch cleanly.
            try:
                obs_b, _ = await cli_b.reset()
                assert float(obs_b["count"][0]) == 0.0
            finally:
                await cli_b.close()

    try:
        asyncio.run(_run())
    finally:
        EnvRegistry.unregister("unit_counter_owned")

    # F6: Training YAML with pipeline_stage_num=2 derives shard size 512 and seed_offset.
    repo_root = Path(__file__).resolve().parents[2]
    maniskill_yaml = repo_root / "examples/embodiment/config/maniskill_ppo_mlp.yaml"
    cfg_s0 = EnvServeConfig.from_yaml(
        maniskill_yaml,
        mode="train",
        shard_index=0,
        overrides=["rollout.pipeline_stage_num=2"],
    )
    cfg_s1 = EnvServeConfig.from_yaml(
        maniskill_yaml,
        mode="train",
        shard_index=1,
        overrides=["rollout.pipeline_stage_num=2"],
    )
    assert cfg_s0.num_envs == 512
    assert cfg_s0.seed_offset == 0
    assert cfg_s0.total_num_processes == 2
    assert cfg_s1.num_envs == 512
    assert cfg_s1.seed_offset == 1
    assert cfg_s1.total_num_processes == 2


def test_relative_dir_isolated_wheel_vector_and_installed_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """F8, F9, F12: Relative dir normalization, isolated vector venv, and installed runtime default."""
    import zipfile

    # Build a minimal pure-Python wheel installed ONLY into the isolated slot venv.
    whl_path = tmp_path / "rlinf_iso_demo-0.1.0-py3-none-any.whl"
    pkg_code = (
        "class IsoVecEnv:\n"
        "    def __init__(self, num_envs=1, **_kw):\n"
        "        self.num_envs = num_envs\n"
        "        self.is_start = True\n"
        "        self.val = [0.0] * num_envs\n"
        "    def reset(self, seed=None):\n"
        "        self.val = [0.0] * self.num_envs\n"
        "        return {'val': list(self.val)}, {}\n"
        "    def step(self, actions):\n"
        "        self.val = [v + float(a) for v, a in zip(self.val, actions)]\n"
        "        done = [False] * self.num_envs\n"
        "        return {'val': list(self.val)}, list(self.val), done, list(done), {}\n"
        "    def close(self):\n"
        "        pass\n"
    )
    with zipfile.ZipFile(whl_path, "w") as zf:
        zf.writestr("rlinf_iso_demo/__init__.py", pkg_code)
        zf.writestr(
            "rlinf_iso_demo-0.1.0.dist-info/METADATA",
            "Metadata-Version: 2.1\nName: rlinf-iso-demo\nVersion: 0.1.0\n",
        )
        zf.writestr(
            "rlinf_iso_demo-0.1.0.dist-info/WHEEL",
            "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        zf.writestr("rlinf_iso_demo-0.1.0.dist-info/RECORD", "")

    # F8: Session env with relative dir="slots" must import wheel from session workspace.
    session_manifest_dir = tmp_path / "iso_sess_src"
    session_manifest_dir.mkdir()
    (session_manifest_dir / "manifest.yaml").write_text(
        f"name: iso_sess_demo\n"
        f"mode: session\n"
        f"runtime: venv\n"
        f"deps:\n"
        f"  - {whl_path}\n"
        f"verify_import: rlinf_iso_demo\n",
        encoding="utf-8",
    )

    # F9: Vector env with wheel only in isolated venv.
    vec_manifest_dir = tmp_path / "iso_vec_src"
    vec_manifest_dir.mkdir()
    (vec_manifest_dir / "manifest.yaml").write_text(
        f"name: iso_vec_demo\n"
        f"mode: vector\n"
        f"runtime: venv\n"
        f"loader: rlinf_iso_demo:IsoVecEnv\n"
        f"deps:\n"
        f"  - {whl_path}\n"
        f"verify_import: rlinf_iso_demo\n",
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    installer = EnvInstaller(env_dir="slots")
    plan_s = installer.resolve_plan(str(session_manifest_dir), runtime="venv")
    installer.execute(plan_s)
    assert installer.verify_sync("iso_sess_demo", runtime="venv").passed

    plan_v = installer.resolve_plan(str(vec_manifest_dir), runtime="venv")
    installer.execute(plan_v)
    assert installer.verify_sync("iso_vec_demo", runtime="venv").passed

    # F12: Install python_sandbox with explicit --runtime venv; pool without runtime= must honor venv.
    plan_ps = installer.resolve_plan("python_sandbox", runtime="venv")
    installer.execute(plan_ps)

    async def _verify_all() -> None:
        # F8: Relative dir="slots" resolves to absolute path before spawning.
        async with EnvPool("iso_sess_demo", num_envs=1, dir="slots") as p_sess:
            async with await p_sess.acquire() as sess:
                res = await sess.exec(
                    "python -c \"import rlinf_iso_demo; print('SESS_OK')\""
                )
                assert res.exit_code == 0, f"stderr={res.stderr}"
                assert "SESS_OK" in res.stdout

        # F9: Async EnvPool launches isolated vector env in slot Python.
        async with EnvPool("iso_vec_demo", num_envs=2, dir="slots") as p_vec:
            obs, _ = await p_vec.reset()
            assert obs == {"val": [0.0, 0.0]}
            next_obs, rew, term, trunc, _ = await p_vec.step([2.0, 3.0])
            assert next_obs == {"val": [2.0, 3.0]}
            assert rew == [2.0, 3.0]
            obs_list, c_rew, c_term, c_trunc, _ = await p_vec.chunk_step(
                torch.ones((2, 2))
            )
            assert len(obs_list) == 2
            assert c_rew.shape == (2, 2)
            assert c_term.dtype == torch.bool and c_trunc.dtype == torch.bool

        # F12: Opening python_sandbox from installed dir without runtime= honors venv.
        async with EnvPool("python_sandbox", num_envs=1, dir="slots") as p_ps:
            await p_ps.start()
            assert p_ps._driver is not None
            assert p_ps._driver.name == "venv"

    asyncio.run(_verify_all())

    # F9: SyncEnvPool also launches isolated vector env cleanly.
    with EnvPool("iso_vec_demo", num_envs=2, dir="slots").sync() as sync_vec:
        obs, _ = sync_vec.reset()
        assert obs == {"val": [0.0, 0.0]}
        _, rew, _, _, _ = sync_vec.step([4.0, 5.0])
        assert rew == [4.0, 5.0]


def test_external_env_embodied_validation_action_prep_and_docs_examples(tmp_path: Path):
    """F10 & F11: External EnvRegistry envs work with embodied validation/prepare_actions & EN/ZH docs run."""
    import re

    from rlinf.envs.action_utils import prepare_actions

    # F10: External registration + action_preparer + default chunk_step.
    @EnvRegistry.register(
        "unit_ext_embodied",
        mode="vector",
        runtime="venv",
        action_preparer=lambda raw_chunk_actions, **_kw: raw_chunk_actions * 2.0,
        force=True,
    )
    class _ExtEmbodiedEnv:
        def __init__(self, num_envs: int = 1, **_kw):
            self.num_envs = num_envs
            self.state = torch.zeros((num_envs, 1), dtype=torch.float32)

        def reset(self):
            self.state.zero_()
            return {"state": self.state.clone()}, {}

        def step(self, actions):
            self.state += torch.as_tensor(actions, dtype=torch.float32)
            done = torch.zeros(self.num_envs, dtype=torch.bool)
            return (
                {"state": self.state.clone()},
                self.state.squeeze(-1).clone(),
                done,
                done.clone(),
                {},
            )

    try:
        assert EnvRegistry.resolve_supported_env_type("unit_ext_embodied") is None
        with pytest.raises(ValueError):
            EnvRegistry.resolve_supported_env_type("definitely_nonexistent_env_xyz")

        prepared = prepare_actions(
            raw_chunk_actions=torch.ones((2, 3, 1)),
            env_type="unit_ext_embodied",
            model_type="mlp_policy",
            num_action_chunks=3,
            action_dim=1,
        )
        assert float(prepared[0, 0, 0]) == 2.0

        with EnvPool("unit_ext_embodied", num_envs=2).sync() as pool:
            pool.reset()
            obs_list, c_rew, c_term, c_trunc, _ = pool.chunk_step(prepared)
            assert len(obs_list) == 3
            assert c_rew.shape == (2, 3)
            assert float(c_rew[0, -1]) == 6.0
            assert torch.logical_or(c_term, c_trunc).shape == (2, 3)
    finally:
        EnvRegistry.unregister("unit_ext_embodied")

    # F11: Execute the exact Python examples from BOTH EN and ZH extending/env_runtime.rst.
    repo_root = Path(__file__).resolve().parents[2]
    for rel_doc in (
        "docs/source-en/rst_source/extending/env_runtime.rst",
        "docs/source-zh/rst_source/extending/env_runtime.rst",
    ):
        rst_text = (repo_root / rel_doc).read_text(encoding="utf-8")
        py_blocks = re.findall(
            r"\.\. code-block:: python\n\n((?:   .*\n|\n)+)", rst_text
        )
        assert len(py_blocks) == 2, (
            f"Expected 2 python blocks in {rel_doc}, got {len(py_blocks)}"
        )
        env_code = "\n".join(
            line[3:] if line.startswith("   ") else line
            for line in py_blocks[0].splitlines()
        )
        drv_code = "\n".join(
            line[3:] if line.startswith("   ") else line
            for line in py_blocks[1].splitlines()
        )

        EnvRegistry.unregister("counter_vec")
        ns_env: dict = {}
        ns_drv: dict = {}
        try:
            exec(compile(env_code, f"{rel_doc}:env", "exec"), ns_env)
            exec(compile(drv_code, f"{rel_doc}:driver", "exec"), ns_drv)

            with EnvPool("counter_vec", num_envs=4).sync() as p_doc:
                obs, _ = p_doc.reset()
                next_obs, reward, done, _, _ = p_doc.step(torch.ones((4, 1)))
                assert next_obs["state"].shape == (4, 1)
                assert float(reward[0]) == 1.0

            driver_cls = RuntimeRegistry.get("prefix_demo")
            caps = driver_cls.probe()
            assert caps.available is True
            assert caps.isolation == "none"

            async def _run_driver() -> None:
                drv = driver_cls()
                inst = await drv.spawn(
                    EnvManifest(
                        name="doc_test_sandbox", mode="session", runtime="prefix_demo"
                    ),
                    LeaseSpec(lease_id="doc-lease-1", scratch_root=tmp_path),
                )
                try:
                    res = await inst.exec("echo DOC_DRV_OK")
                    assert res.exit_code == 0 and "DOC_DRV_OK" in res.stdout
                finally:
                    await drv.destroy(inst)

            asyncio.run(_run_driver())
        finally:
            EnvRegistry.unregister("counter_vec")
            RuntimeRegistry.unregister("prefix_demo")


def test_chunk_step_snapshots_inplace_mutated_buffers():
    """F1: Default sequential chunk_step clones in-place mutated step buffers."""

    @EnvRegistry.register("unit_inplace_vec", mode="vector", runtime="venv", force=True)
    class _InPlaceVecEnv:
        def __init__(self, num_envs: int = 1, **_kw):
            self.num_envs = num_envs
            self._state = torch.zeros((num_envs, 1), dtype=torch.float32)
            self._term = torch.zeros(num_envs, dtype=torch.bool)
            self._trunc = torch.zeros(num_envs, dtype=torch.bool)
            self._step_count = 0

        def reset(self):
            self._state.zero_()
            self._term.zero_()
            self._trunc.zero_()
            self._step_count = 0
            return {"state": self._state}, {}

        def step(self, actions):
            self._step_count += 1
            self._state += torch.as_tensor(actions, dtype=torch.float32)
            self._term.fill_(self._step_count == 3)
            self._trunc.fill_(self._step_count == 2)
            return (
                {"state": self._state},
                self._state.squeeze(-1),
                self._term,
                self._trunc,
                {"step_state": self._state},
            )

    try:
        with EnvPool("unit_inplace_vec", num_envs=2).sync() as pool:
            pool.reset()
            obs_list, c_rew, c_term, c_trunc, infos = pool.chunk_step(
                torch.ones((2, 3, 1), dtype=torch.float32)
            )
            assert c_rew[0].tolist() == [1.0, 2.0, 3.0]
            assert c_rew[1].tolist() == [1.0, 2.0, 3.0]
            assert [float(o["state"][0, 0]) for o in obs_list] == [1.0, 2.0, 3.0]
            assert [float(i["step_state"][0, 0]) for i in infos] == [1.0, 2.0, 3.0]
            assert c_term[0].tolist() == [False, False, True]
            assert c_trunc[0].tolist() == [False, True, False]
    finally:
        EnvRegistry.unregister("unit_inplace_vec")


def test_env_server_vector_lease_exclusivity_and_cancelled_acquire_no_leak(
    tmp_path: Path,
):
    """F2 & F3: Exclusive vector lease ownership and no permit leak on cancelled acquire."""
    from urllib.parse import urlparse

    from rlinf.scheduler import RPCError, TransportError

    @EnvRegistry.register(
        "unit_excl_counter_vec", mode="vector", runtime="venv", force=True
    )
    class _ExclCounterVecEnv:
        def __init__(self, num_envs: int = 1, **_kw):
            self.num_envs = num_envs
            self._state = torch.zeros((num_envs, 1), dtype=torch.float32)

        def reset(self):
            self._state.zero_()
            return {"state": self._state.clone()}, {}

        def step(self, actions):
            self._state += torch.as_tensor(actions, dtype=torch.float32)
            done = torch.zeros(self.num_envs, dtype=torch.bool)
            return (
                {"state": self._state.clone()},
                self._state.squeeze(-1).clone(),
                done,
                done.clone(),
                {},
            )

    async def _check_f2_vector_exclusivity() -> None:
        pool = EnvPool("unit_excl_counter_vec", num_envs=1)
        server = EnvServer(pool, host="127.0.0.1", port=0, lease_ttl_s=60.0)
        async with server:
            cli_a = EnvPool("unit_excl_counter_vec", num_envs=1, endpoint=server.url)
            cli_b = EnvPool("unit_excl_counter_vec", num_envs=1, endpoint=server.url)
            await cli_a.start()
            await cli_b.start()
            try:
                # 1. Client A claims batch ownership and advances counter to 1.
                await cli_a.reset()
                _, rew1, _, _, _ = await cli_a.step(torch.ones((1, 1)))
                assert float(rew1[0]) == 1.0

                # 2. Client B cannot acquire a lease on the vector simulator while A owns batch.
                with pytest.raises(TransportError, match="409"):
                    await cli_b.acquire()

                # Client A's simulator state is untouched.
                _, rew2, _, _, _ = await cli_a.step(torch.ones((1, 1)))
                assert float(rew2[0]) == 2.0

                # 3. Release Client A's batch ownership; Client B now acquires lane-0.
                await cli_a.close()
                sess_b = await cli_b.acquire()
                await sess_b.reset()
                r_b1 = await sess_b.step(torch.ones((1, 1)))
                assert float(r_b1.reward[0]) == 1.0

                # 4. A new Client A cannot run batch reset/step or mutate Client B's lease.
                cli_a2 = EnvPool(
                    "unit_excl_counter_vec", num_envs=1, endpoint=server.url
                )
                await cli_a2.start()
                try:
                    with pytest.raises(RPCError) as batch_exc:
                        await cli_a2.reset()
                    assert batch_exc.value.status == 409

                    assert cli_a2._http_client is not None
                    with pytest.raises(RPCError) as lease_exc:
                        await cli_a2._http_client.post_frame(
                            "/reset",
                            {
                                "client_id": cli_a2._client_id,
                                "lease_id": sess_b.session_id,
                            },
                        )
                    assert lease_exc.value.status == 409

                    with pytest.raises(TransportError, match="409"):
                        await cli_a2._http_client.post_json(
                            "/release",
                            {
                                "client_id": cli_a2._client_id,
                                "lease_id": sess_b.session_id,
                            },
                        )

                    # Client B's active lane is still intact.
                    r_b2 = await sess_b.step(torch.ones((1, 1)))
                    assert float(r_b2.reward[0]) == 2.0
                finally:
                    await cli_a2.close()
                await sess_b.close()
            finally:
                await cli_a.close()
                await cli_b.close()

    async def _check_f3_cancelled_acquire() -> None:
        pool = EnvPool(
            "python_sandbox",
            num_envs=1,
            runtime="venv",
            dir=tmp_path / "f3_env",
            scratch_dir=tmp_path / "f3_scratch",
            warm_size=0,
        )
        server = EnvServer(pool, host="127.0.0.1", port=0, lease_ttl_s=60.0)
        async with server:
            cli_a = EnvPool("python_sandbox", num_envs=1, endpoint=server.url)
            cli_c = EnvPool("python_sandbox", num_envs=1, endpoint=server.url)
            await cli_a.start()
            await cli_c.start()
            try:
                # Hold the only slot so the second /acquire blocks waiting for capacity.
                sess_a = await cli_a.acquire()
                assert pool._available_permits == 0

                parsed = urlparse(server.url)
                reader, writer = await asyncio.open_connection(
                    parsed.hostname or "127.0.0.1", parsed.port or 80
                )
                body = (
                    b'{"client_id":"cancelled-cli","name":"python_sandbox","task":{}}'
                )
                req = (
                    b"POST /acquire HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n"
                    b"Content-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                    + body
                )
                writer.write(req)
                await writer.drain()
                # Let the server enter _acquire and park on _reserve_permits, then drop TCP.
                await asyncio.sleep(0.1)
                writer.close()
                await writer.wait_closed()
                del reader
                await asyncio.sleep(0.05)

                # Release slot 0; the cancelled /acquire must NOT leak a lease or permit.
                await sess_a.close()
                await asyncio.sleep(0.15)
                assert len(server._leases) == 0
                assert pool._available_permits == 1

                # A legitimate client immediately acquires the freed slot.
                sess_c = await asyncio.wait_for(cli_c.acquire(), timeout=3.0)
                try:
                    res = await sess_c.exec("echo F3_OK")
                    assert res.exit_code == 0 and "F3_OK" in res.stdout
                finally:
                    await sess_c.close()
            finally:
                await cli_a.close()
                await cli_c.close()

    try:
        asyncio.run(_check_f2_vector_exclusivity())
        asyncio.run(_check_f3_cancelled_acquire())
    finally:
        EnvRegistry.unregister("unit_excl_counter_vec")


def test_directory_installed_env_prepare_actions_and_remote_session_batch_size(
    tmp_path: Path, monkeypatch
):
    """F6 & F7: Directory-installed prepare_actions and remote session batch_size/400 errors."""
    from rlinf.envs.action_utils import prepare_actions
    from rlinf.scheduler import RPCError

    def _install_manifest_dir(base_dir: Path, env_name: str) -> None:
        src_dir = tmp_path / f"src_{env_name}"
        src_dir.mkdir(parents=True, exist_ok=True)
        (src_dir / "manifest.yaml").write_text(
            f"name: {env_name}\nmode: vector\nruntime: venv\nloader: dummy_mod:make_env\n",
            encoding="utf-8",
        )
        installer = EnvInstaller(env_dir=base_dir)
        plan = installer.resolve_plan(str(src_dir), runtime="venv")
        installer.execute(plan)

    # F6: Installed env in default .rlinf AND in a custom dir resolves in prepare_actions().
    monkeypatch.chdir(tmp_path)
    _install_manifest_dir(tmp_path / ".rlinf", "unit_dir_default_env")
    custom_dir = tmp_path / "custom_slots"
    _install_manifest_dir(custom_dir, "unit_dir_custom_env")

    raw_actions = torch.ones((2, 3, 4), dtype=torch.float32)
    out_default = prepare_actions(
        raw_chunk_actions=raw_actions,
        env_type="unit_dir_default_env",
        model_type="mlp_policy",
        num_action_chunks=3,
        action_dim=4,
    )
    assert torch.equal(torch.as_tensor(out_default), raw_actions)

    out_custom_arg = prepare_actions(
        raw_chunk_actions=raw_actions,
        env_type="unit_dir_custom_env",
        model_type="mlp_policy",
        num_action_chunks=3,
        action_dim=4,
        env_dir=custom_dir,
    )
    assert torch.equal(torch.as_tensor(out_custom_arg), raw_actions)

    out_custom_cfg = prepare_actions(
        raw_chunk_actions=raw_actions,
        env_type="unit_dir_custom_env",
        model_type="mlp_policy",
        num_action_chunks=3,
        action_dim=4,
        env_cfg={"dir": str(custom_dir)},
    )
    assert torch.equal(torch.as_tensor(out_custom_cfg), raw_actions)

    # F7: Remote num_envs=2 client against num_envs=4 session server works; mismatched actions -> 400.
    async def _check_f7_remote_batch_size() -> None:
        pool = EnvPool(
            "python_sandbox",
            num_envs=4,
            runtime="venv",
            dir=tmp_path / "f7_env",
            scratch_dir=tmp_path / "f7_scratch",
            warm_size=0,
        )
        server = EnvServer(pool, host="127.0.0.1", port=0)
        async with server:
            for transport_mode in ("connection", "http-frame"):
                remote = EnvPool(
                    "python_sandbox",
                    num_envs=2,
                    endpoint=server.url,
                    transport=transport_mode,
                )
                async with remote:
                    reset_res = await remote.reset()
                    assert len(reset_res) == 2
                    step_res = await remote.step(
                        [{"cmd": "echo one"}, {"cmd": "echo two"}]
                    )
                    assert len(step_res) == 2
                    assert all(isinstance(r, StepResult) for r in step_res)

                    # Mismatched action count must return HTTP 400 (not HTTP 500).
                    with pytest.raises(RPCError) as exc_info:
                        await remote.step(
                            [{"cmd": "echo 1"}, {"cmd": "echo 2"}, {"cmd": "echo 3"}]
                        )
                    assert exc_info.value.status == 400

    asyncio.run(_check_f7_remote_batch_size())


def test_placement_parser_install_rollback_tilde_dir_endpoint_validation_and_gpu_device(
    tmp_path: Path, monkeypatch
):
    """PR review F2, F4, F5, F9, F10: placement parser, install rollback, tilde dir, endpoint check, remote GPU device."""
    import io
    import json

    from omegaconf import OmegaConf

    from rlinf.cli.main import main as rlinf_cli_main
    from rlinf.config import validate_env_runtime_cfg
    from rlinf.envs import EnvServeConfig

    # J-F4: Scheduler resource_ranks:process_ranks semantics & GenieSim shard counts.
    assert EnvServeConfig._infer_placement_world_size("0-0:0-3") == 4
    assert EnvServeConfig._infer_placement_world_size("0-0:0-1") == 2
    assert EnvServeConfig._infer_placement_world_size("0-3") == 4
    assert EnvServeConfig._infer_placement_world_size("0-1:0-3,2-3:4-7") == 8
    assert (
        EnvServeConfig._infer_placement_world_size(
            {"node_group": "rollout", "placement": "0-0:0-3"}
        )
        == 4
    )
    monkeypatch.setenv("GENIESIM_HOST_0", "127.0.0.1")
    repo_root = Path(__file__).resolve().parents[2]
    for cfg_name, expected_shards in (
        ("geniesim_multitask4_ppo_openpi_pi05.yaml", 4),
        ("geniesim_multitask6_ppo_openpi_pi05.yaml", 6),
        ("geniesim_multitask10_ppo_openpi_pi05.yaml", 12),
    ):
        cfg_path = repo_root / "examples" / "embodiment" / "config" / cfg_name
        if cfg_path.is_file():
            served_cfg = EnvServeConfig.from_yaml(cfg_path)
            assert served_cfg.total_num_processes == expected_shards, (
                f"{cfg_name}: expected {expected_shards} shards, got {served_cfg.total_num_processes}"
            )

    # F9: Top-level env.endpoint rejected when both train and eval are active without per-mode endpoints.
    with pytest.raises(ValueError, match="Top-level env.endpoint"):
        validate_env_runtime_cfg(
            OmegaConf.create(
                {
                    "env": {
                        "endpoint": "http://127.0.0.1:9000",
                        "train": {"total_num_envs": 64},
                        "eval": {"total_num_envs": 8},
                    },
                    "runner": {"val_check_interval": 1, "only_eval": False},
                }
            )
        )
    # Allowed when eval is disabled (val_check_interval=0) or per-mode endpoints are provided.
    validate_env_runtime_cfg(
        OmegaConf.create(
            {
                "env": {
                    "endpoint": "http://127.0.0.1:9000",
                    "train": {"total_num_envs": 64},
                    "eval": {"total_num_envs": 8},
                },
                "runner": {"val_check_interval": 0, "only_eval": False},
            }
        )
    )

    # F5: Failed verification during `rlinf env install` rolls back registry.json and slot dir.
    bad_src = tmp_path / "bad_verify_env"
    bad_src.mkdir()
    (bad_src / "manifest.yaml").write_text(
        "name: unit_bad_verify_env\nmode: session\nruntime: venv\nverify_import: definitely_missing_pkg_xyz_999\n",
        encoding="utf-8",
    )
    install_dir = tmp_path / "rollback_dir"
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    monkeypatch.setenv("_RLINF_ENV_DELEGATED", "1")
    rc = rlinf_cli_main(
        [
            "env",
            "install",
            str(bad_src),
            "--runtime",
            "venv",
            "--dir",
            str(install_dir),
        ],
        stream=out_buf,
        err_stream=err_buf,
    )
    assert rc == 1
    assert "Installed unit_bad_verify_env" not in out_buf.getvalue()
    assert not (install_dir / "envs" / "unit_bad_verify_env").exists()
    reg_file = install_dir / "registry.json"
    if reg_file.is_file():
        reg_data = json.loads(reg_file.read_text(encoding="utf-8"))
        assert "unit_bad_verify_env" not in (reg_data.get("envs") or {})

    # F10: Tilde paths (`~/...`) work consistently in EnvRegistry.list_envs().
    monkeypatch.setenv("HOME", str(tmp_path))
    good_src = tmp_path / "tilde_env_src"
    good_src.mkdir()
    (good_src / "manifest.yaml").write_text(
        "name: unit_tilde_env\nmode: session\nruntime: venv\n",
        encoding="utf-8",
    )
    installer = EnvInstaller(env_dir="~/.rlinf_tilde_test")
    plan = installer.resolve_plan("~/tilde_env_src/manifest.yaml", runtime="venv")
    installer.execute(plan)
    assert "unit_tilde_env" in EnvRegistry.list_envs(env_dir="~/.rlinf_tilde_test")

    # F2: Remote SyncEnvPool preserves caller's active non-zero CUDA device on its background thread.
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:

        @EnvRegistry.register(
            "unit_gpu_vec_f2", mode="vector", runtime="venv", force=True
        )
        class _GpuVecEnv:
            def __init__(self, num_envs: int = 1, **_kw):
                self.num_envs = num_envs

            def reset(self):
                return {"obs": torch.ones((self.num_envs, 4), device="cuda:0")}, {}

            def step(self, actions):
                t = torch.as_tensor(actions, device="cuda:0", dtype=torch.float32)
                done = torch.zeros(self.num_envs, dtype=torch.bool, device="cuda:0")
                return (
                    {"obs": t + 1.0},
                    torch.ones(self.num_envs, device="cuda:0"),
                    done,
                    done,
                    {},
                )

        import threading

        ready_ev = threading.Event()
        stop_ev = threading.Event()
        url_box: list[str] = []

        def _serve_gpu() -> None:
            async def _run_srv() -> None:
                torch.cuda.set_device(0)
                srv = EnvServer(
                    EnvPool("unit_gpu_vec_f2", num_envs=2),
                    host="127.0.0.1",
                    port=0,
                )
                async with srv:
                    url_box.append(srv.url)
                    ready_ev.set()
                    while not stop_ev.is_set():
                        await asyncio.sleep(0.05)

            asyncio.run(_run_srv())

        srv_thread = threading.Thread(target=_serve_gpu, daemon=True)
        srv_thread.start()
        prev_dev = torch.cuda.current_device()
        try:
            assert ready_ev.wait(timeout=10.0)
            torch.cuda.set_device(1)
            with EnvPool(
                "unit_gpu_vec_f2", num_envs=2, endpoint=url_box[0]
            ).sync() as remote:
                obs, _ = remote.reset()
                assert obs["obs"].device == torch.device("cuda:1")
        finally:
            torch.cuda.set_device(prev_dev)
            stop_ev.set()
            srv_thread.join(timeout=5.0)
            EnvRegistry.unregister("unit_gpu_vec_f2")


def test_env_worker_endpoint_reinstall_concurrent_lock_sync_affinity_and_ray_partial_batch(
    tmp_path: Path, monkeypatch
):
    """A-F1, A-F2, A-F4, A-F5, J-F2, J-F3: EnvWorker endpoint, reinstall deps, concurrent lock, calling-thread affinity, Ray partial batch."""
    import json
    import subprocess
    import threading
    import zipfile

    from omegaconf import OmegaConf

    from rlinf.envs.layout import EnvLayout
    from rlinf.workers.env.env_worker import EnvWorker

    # A-F5: Calling SyncEnvPool.reset()/step() WITHOUT start() preserves calling-thread affinity.
    caller_tid = threading.get_ident()
    recorded_tids: list[int] = []

    @EnvRegistry.register(
        "unit_thread_affinity_vec", mode="vector", runtime="venv", force=True
    )
    class _ThreadAffinityVec:
        def __init__(self, num_envs: int = 1, **_kw):
            self.num_envs = num_envs
            recorded_tids.append(threading.get_ident())

        def reset(self):
            recorded_tids.append(threading.get_ident())
            return {"x": torch.zeros((self.num_envs, 1))}, {}

        def step(self, actions):
            recorded_tids.append(threading.get_ident())
            done = torch.zeros(self.num_envs, dtype=torch.bool)
            return (
                {"x": torch.as_tensor(actions)},
                torch.ones(self.num_envs),
                done,
                done,
                {},
            )

    try:
        sync_pool = EnvPool("unit_thread_affinity_vec", num_envs=2).sync()
        try:
            sync_pool.reset()
            sync_pool.step(torch.ones((2, 1)))
            assert sync_pool._direct_local is True
            assert recorded_tids == [caller_tid, caller_tid, caller_tid]
        finally:
            sync_pool.close()

        # m6: Wrapping an already-started local vector EnvPool preserves _direct_local.
        prestarted = EnvPool("unit_thread_affinity_vec", num_envs=2)
        asyncio.run(prestarted.start())
        sp2 = prestarted.sync()
        try:
            assert sp2._direct_local is True
            recorded_tids.clear()
            sp2.reset()
            assert recorded_tids == [caller_tid]
        finally:
            sp2.close()
    finally:
        EnvRegistry.unregister("unit_thread_affinity_vec")

    # A-F1 & A-F4: EnvWorker._setup_env_and_wrappers with endpoint (and redirected worker_url local_device).
    @EnvRegistry.register(
        "unit_ew_served_vec", mode="vector", runtime="venv", force=True
    )
    class _ServedVecEnv:
        def __init__(self, num_envs: int = 1, **_kw):
            self.num_envs = num_envs
            self._dev = "cuda:0" if torch.cuda.is_available() else "cpu"

        def reset(self):
            return {"obs": torch.ones((self.num_envs, 2), device=self._dev)}, {}

        def step(self, actions):
            done = torch.zeros(self.num_envs, dtype=torch.bool, device=self._dev)
            return (
                {"obs": torch.ones((self.num_envs, 2), device=self._dev) * 2.0},
                torch.ones(self.num_envs, device=self._dev),
                done,
                done,
                {},
            )

    srv_ready = threading.Event()
    srv_stop = threading.Event()
    srv_port_box: list[int] = []

    def _serve_vec() -> None:
        async def _run_srv() -> None:
            if torch.cuda.is_available():
                torch.cuda.set_device(0)
            # Advertise localhost while client connects via 127.0.0.1 to trigger A-F4 redirect path.
            srv = EnvServer(
                EnvPool("unit_ew_served_vec", num_envs=1),
                host="127.0.0.1",
                port=0,
            )
            async with srv:
                srv._advertise_url = f"http://localhost:{srv.port}"
                srv_port_box.append(srv.port)
                srv_ready.set()
                while not srv_stop.is_set():
                    await asyncio.sleep(0.05)

        asyncio.run(_run_srv())

    t_srv = threading.Thread(target=_serve_vec, daemon=True)
    t_srv.start()
    try:
        assert srv_ready.wait(timeout=10.0)
        ep = f"http://127.0.0.1:{srv_port_box[0]}"

        # A-F1: EnvWorker._setup_env_and_wrappers must use self.torch_device_type (never self.device_type).
        mode_cfg = OmegaConf.create(
            {
                "env_type": "unit_ew_served_vec",
                "total_num_envs": 1,
                "endpoint": ep,
                "video_cfg": {"save_video": False},
            }
        )
        from rlinf.scheduler.hardware import AcceleratorType

        worker = object.__new__(EnvWorker)
        worker.cfg = OmegaConf.create({"env": {"train": mode_cfg}})
        worker.stage_num = 1
        worker._worker_info = None
        worker._rank = 0
        worker._accelerator_type = (
            AcceleratorType.NV_GPU
            if torch.cuda.is_available()
            else AcceleratorType.NO_ACCEL
        )
        worker.torch_platform = torch.cuda if torch.cuda.is_available() else None
        worker.torch_device_type = "cuda" if torch.cuda.is_available() else "cpu"
        assignment = EnvLayout(mode_cfg, 1, "env.train").assign(0)
        envs = worker._setup_env_and_wrappers(
            assignment, mode_cfg=mode_cfg, num_envs_per_stage=1, insert_delay=False
        )
        try:
            obs, _ = envs[0].reset()
            assert obs["obs"].shape == (1, 2)
        finally:
            envs[0].close()

        # A-F4: Redirected session client (127.0.0.1 -> localhost) preserves local_device="cuda:1".
        if torch.cuda.is_available() and torch.cuda.device_count() >= 2:

            async def _check_redirect_device() -> None:
                async with EnvPool(
                    "unit_ew_served_vec",
                    num_envs=1,
                    endpoint=ep,
                    local_device="cuda:1",
                ) as cli:
                    sess = await cli.acquire()
                    try:
                        step_res = await sess.reset()
                        assert step_res.observation[0]["obs"].device == torch.device(
                            "cuda:1"
                        )
                    finally:
                        await sess.close()

            asyncio.run(_check_redirect_device())
    finally:
        srv_stop.set()
        t_srv.join(timeout=5.0)
        EnvRegistry.unregister("unit_ew_served_vec")

    # A-F2 & J-F3: Reinstall with Python deps succeeds AND concurrent failed install never deletes a successful one.
    whl_path = tmp_path / "rlinf_reinstall_demo-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(whl_path, "w") as zf:
        zf.writestr("rlinf_reinstall_demo.py", "VAL = 42\n")
        zf.writestr(
            "rlinf_reinstall_demo-0.1.0.dist-info/METADATA",
            "Metadata-Version: 2.1\nName: rlinf-reinstall-demo\nVersion: 0.1.0\n",
        )
        zf.writestr(
            "rlinf_reinstall_demo-0.1.0.dist-info/WHEEL",
            "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        zf.writestr("rlinf_reinstall_demo-0.1.0.dist-info/RECORD", "")

    good_src = tmp_path / "reinstall_good"
    good_src.mkdir()
    (good_src / "manifest.yaml").write_text(
        f"name: unit_reinstall_demo\nmode: session\nruntime: venv\ndeps:\n  - {whl_path}\nverify_import: rlinf_reinstall_demo\n",
        encoding="utf-8",
    )
    bad_src = tmp_path / "reinstall_bad"
    bad_src.mkdir()
    (bad_src / "manifest.yaml").write_text(
        "name: unit_reinstall_demo\nmode: session\nruntime: venv\nverify_import: missing_mod_concurrent_999\n",
        encoding="utf-8",
    )

    inst_dir = tmp_path / "reinstall_slots"
    installer = EnvInstaller(env_dir=inst_dir)
    plan1 = installer.resolve_plan(str(good_src), runtime="venv")
    rec1, rep1 = installer.install(plan1, verify=True)
    assert rep1 is not None and rep1.passed
    # A-F2: Re-installing with deps into existing slot succeeds without uv venv exit code 2.
    rec2, rep2 = installer.install(plan1, verify=True)
    assert rep2 is not None and rep2.passed
    assert Path(rec2.slot_dir).is_dir()

    # J-F3: Concurrent failing install vs successful install serialized by per-env flock; good install survives.
    env_vars = dict(os.environ, _RLINF_ENV_DELEGATED="1")
    p_bad = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "rlinf.cli",
            "env",
            "install",
            str(bad_src),
            "--runtime",
            "venv",
            "--dir",
            str(inst_dir),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env_vars,
    )
    p_good = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "rlinf.cli",
            "env",
            "install",
            str(good_src),
            "--runtime",
            "venv",
            "--dir",
            str(inst_dir),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env_vars,
    )
    _, _ = p_bad.communicate(timeout=45)
    _, _ = p_good.communicate(timeout=45)
    assert p_bad.returncode == 1
    assert p_good.returncode == 0
    # Whether bad ran before or after good, good's slot & registry entry MUST remain intact.
    assert (inst_dir / "envs" / "unit_reinstall_demo" / "bin" / "python").is_file()
    reg_data = json.loads((inst_dir / "registry.json").read_text(encoding="utf-8"))
    assert "unit_reinstall_demo" in (reg_data.get("envs") or {})

    # J-F2, M2 & M3: Partial batch on Ray-backed server, remote reset(batch_size=k)->step(), and ndarray batch validation.
    import numpy as np

    from rlinf.envs.runtime.ray_pool import DistributedEnvPoolBackend
    from rlinf.scheduler import Cluster, NodePlacementStrategy

    with pytest.raises(ValueError, match="leading batch dimension"):
        DistributedEnvPoolBackend._slice_shard_actions(
            np.ones((5, 2), dtype=np.float32), 1, [4]
        )

    async def _check_ray_partial_batch() -> None:
        cluster = Cluster(num_nodes=1)
        ray_pool = EnvPool(
            "python_sandbox",
            num_envs=4,
            runtime="venv",
            dir=tmp_path / "ray_j2_dir",
            scratch_dir=tmp_path / "ray_j2_scratch",
            cluster=cluster,
            placement=NodePlacementStrategy([0, 0]),
            warm_size=0,
        )
        server = EnvServer(ray_pool, host="127.0.0.1", port=0)
        async with server:
            # J-F2: num_envs=2 remote client on 4-slot Ray server.
            async with EnvPool(
                "python_sandbox", num_envs=2, endpoint=server.url
            ) as remote:
                resets = await remote.reset()
                assert len(resets) == 2
                steps = await remote.step(
                    [{"cmd": "echo ray_a"}, {"cmd": "echo ray_b"}]
                )
                assert len(steps) == 2
                assert "ray_a" in steps[0].observation["stdout"]
                assert "ray_b" in steps[1].observation["stdout"]

            # M2: num_envs=4 remote client calling reset(batch_size=2) or step(batch_size=2) preserves batch_size.
            async with EnvPool(
                "python_sandbox", num_envs=4, endpoint=server.url
            ) as remote4:
                resets2 = await remote4.reset(
                    batch_size=2, tasks=[{"id": "partial-task"}]
                )
                assert len(resets2) == 2
                steps2 = await remote4.step(
                    [{"cmd": "echo m2_a"}, {"cmd": "echo m2_b"}]
                )
                assert len(steps2) == 2

            async with EnvPool(
                "python_sandbox", num_envs=4, endpoint=server.url
            ) as remote4_step_first:
                s1 = await remote4_step_first.step(
                    [{"cmd": "echo s1_a"}, {"cmd": "echo s1_b"}], batch_size=2
                )
                assert len(s1) == 2
                s2 = await remote4_step_first.step(
                    [{"cmd": "echo s2_a"}, {"cmd": "echo s2_b"}]
                )
                assert len(s2) == 2

    asyncio.run(_check_ray_partial_batch())
