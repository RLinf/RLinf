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
    BwrapSandbox,
    ContainerSandbox,
    EnvInstaller,
    EnvManifest,
    EnvPool,
    EnvRegistry,
    EnvServeConfig,
    EnvServer,
    NonoSandbox,
    ResourceSpec,
    SandboxRegistry,
    StepResult,
    SyncEnvPool,
    VenvSandbox,
)
from rlinf.envs.pool import OpenEnvAdapter
from rlinf.envs.sandbox import (
    CoWWorkspaceMixin,
    EnvdClient,
    LeaseSpec,
    LocalWorkspaceSandbox,
    Sandbox,
    SandboxCapabilities,
)
from rlinf.scheduler import HTTPClient, HTTPServer


def test_env_manifest_yaml_and_external_registration_paths(tmp_path, monkeypatch):
    # 1. YAML manifest round-trip
    yaml_path = tmp_path / "manifest.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "name": "yaml_custom_env",
                "mode": "session",
                "sandbox": "container",
                "image": "python:3.11-slim",
                "env_vars": {"FOO": "bar"},
                "resources": {"cpu": 2.0, "memory_mb": 2048},
            }
        ),
        encoding="utf-8",
    )
    loaded = EnvManifest.from_yaml(yaml_path)
    assert loaded.name == "yaml_custom_env"
    assert loaded.sandbox == "container"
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

        @EnvRegistry.register("decorator_test_env", mode="vector", sandbox="venv")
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
        "    EnvRegistry.register(EnvManifest(name='ext_module_env', mode='session', sandbox='venv'), force=True)\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("RLINF_EXT_MODULE", "my_ext_env_plugin")
    try:
        ext_m = EnvRegistry.get("ext_module_env")
        assert ext_m.name == "ext_module_env"
        assert ext_m.sandbox == "venv"
    finally:
        EnvRegistry.unregister("ext_module_env")

    # 5. Built-in and legacy embodied fallback
    assert EnvRegistry.get("maniskill").mode == "vector"
    assert EnvRegistry.get("python_sandbox").sandbox == "nono"


def test_sandbox_registry_probe_and_fail_fast_resolution():
    sandboxes = SandboxRegistry.list_sandboxes()
    for name in ("venv", "nono", "bwrap", "container"):
        assert name in sandboxes

    caps = SandboxRegistry.probe_all()
    assert caps["venv"].available is True
    assert caps["venv"].supports_vectorized is True

    class _UnavailableSandbox(LocalWorkspaceSandbox):
        @classmethod
        def probe(cls) -> SandboxCapabilities:
            return SandboxCapabilities(
                isolation="os", available=False, reason="simulated missing kernel feat"
            )

        async def start(self, manifest=None, lease=None) -> Sandbox:
            raise NotImplementedError

        async def exec(self, command, *, timeout_s=30.0, cwd=None, env=None):
            raise NotImplementedError

    SandboxRegistry.register("test_missing_sbx", force=True)(_UnavailableSandbox)
    try:
        manifest = EnvManifest(
            name="fail_fast_env",
            sandbox="test_missing_sbx",
        )
        # No silent fallback: unavailable manifest sandbox fails fast.
        with pytest.raises(RuntimeError, match="simulated missing kernel feat"):
            SandboxRegistry.resolve(manifest)

        # Explicit available typed blueprint succeeds and returns a fresh clone.
        chosen = SandboxRegistry.resolve(manifest, override=VenvSandbox())
        assert isinstance(chosen, VenvSandbox)
        assert chosen.name == "venv"

        with pytest.raises(RuntimeError, match="simulated missing kernel feat"):
            SandboxRegistry.resolve(manifest, override=_UnavailableSandbox())

        # Literal strings are rejected in Python APIs.
        with pytest.raises(TypeError, match="Sandbox instance"):
            SandboxRegistry.resolve(manifest, override="venv")  # type: ignore[arg-type]

        # SandboxRegistry.from_config constructs typed blueprints and rejects unknown fields.
        cfg_sb = SandboxRegistry.from_config(
            {
                "type": "container",
                "image": "python:3.11-slim",
                "cpu": 2.0,
                "memory_mb": 2048,
                "network": False,
                "warm_size": 3,
            }
        )
        assert isinstance(cfg_sb, ContainerSandbox)
        assert cfg_sb.to_config() == {
            "type": "container",
            "image": "python:3.11-slim",
            "cpu": 2.0,
            "memory_mb": 2048,
            "network": False,
            "warm_size": 3,
        }
        with pytest.raises(ValueError, match="Invalid fields"):
            SandboxRegistry.from_config({"type": "venv", "bogus_field": 1})
    finally:
        SandboxRegistry.unregister("test_missing_sbx")


def test_nono_and_bwrap_command_builders(tmp_path):
    nono_denied = NonoSandbox.build_command(
        nono_bin="/usr/bin/nono",
        workdir=tmp_path,
        command="pytest -q",
        network=False,
    )
    assert "--net-deny" in nono_denied
    assert nono_denied[:4] == ["/usr/bin/nono", "run", "--allow", str(tmp_path)]

    nono_net = NonoSandbox.build_command(
        nono_bin="/usr/bin/nono",
        workdir=tmp_path,
        command=["python3", "-c", "print(1)"],
        network=True,
    )
    assert "--net-deny" not in nono_net
    assert nono_net[-3:] == ["python3", "-c", "print(1)"]

    bwrap_denied = BwrapSandbox.build_command(
        bwrap_bin="/usr/bin/bwrap",
        workdir=tmp_path,
        command="echo hi",
        network=False,
    )
    assert "--unshare-all" in bwrap_denied
    assert "--share-net" not in bwrap_denied

    bwrap_net = BwrapSandbox.build_command(
        bwrap_bin="/usr/bin/bwrap",
        workdir=tmp_path,
        command="echo hi",
        network=True,
    )
    assert "--share-net" in bwrap_net


def test_venv_sandbox_exec_files_timeout_and_cow_fork(tmp_path):
    async def _run():
        manifest = EnvManifest(
            name="unit_venv_env",
            mode="session",
            sandbox="venv",
            env_vars={"RLINF_TEST_VAR": "hello_env"},
        )
        lease = LeaseSpec(lease_id="l1", scratch_root=tmp_path)
        inst = VenvSandbox()
        await inst.start(manifest, lease)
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
            await inst.close()
            assert not inst.workdir.exists()
            # Close must be idempotent
            await inst.close()

    asyncio.run(_run())


def test_rust_envd_daemon_over_uds(tmp_path):
    cargo = shutil.which("cargo")
    if cargo is None:
        pytest.skip("cargo not available on this host")

    repo_root = Path(__file__).resolve().parents[2]
    cargo_toml = repo_root / "rlinf" / "envs" / "sandbox" / "envd" / "Cargo.toml"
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
        "unit_vec_sim", loader=_FakeVectorSim, mode="vector", sandbox="venv", force=True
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
            sandbox=VenvSandbox(),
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
        sandbox="venv",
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
                        "env_type": "unit_served_vec",
                        "total_num_envs": 4,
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
            sandbox=VenvSandbox(),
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
                        await raw_http.post_json(
                            "/release", {"client_id": "ext-curl", "lease_id": lid}
                        )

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
    assert manifest.sandbox == "container"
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
    assert facts.sandboxes["venv"].available is True

    env_src = tmp_path / "custom_box"
    env_src.mkdir()
    (env_src / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "installed_custom_box",
                "mode": "session",
                "sandbox": "venv",
                "env_vars": {"BOX_MODE": "unit"},
            }
        ),
        encoding="utf-8",
    )

    install_dir = tmp_path / "rlinf-root"
    installer = EnvInstaller(env_dir=install_dir)
    plan = installer.resolve_plan(env_src)
    assert plan.sandbox_name == "venv"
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
    assert report.sandbox == "venv"

    doctor_text = installer.render_doctor("installed_custom_box")
    assert "installed_custom_box" in doctor_text
    assert "ready via sandbox=venv" in doctor_text


@pytest.mark.placement
def test_distributed_cluster_env_pool_worker_group(tmp_path):
    from rlinf.scheduler import Cluster, NodePlacementStrategy

    cluster = Cluster(num_nodes=1)

    async def _run():
        # Non-divisible num_envs=5 across 2 worker ranks tests exact [3, 2] sharding.
        async with EnvPool(
            "python_sandbox",
            num_envs=5,
            sandbox=VenvSandbox(env_vars={"RAY_SB_VAR": "from_ray_bp"}),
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
                ex = await env.exec("cat k.txt && echo -n ':' && echo $RAY_SB_VAR")
                assert ex.stdout.strip() == "cluster_val:from_ray_bp"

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
    sanitized = Sandbox.build_minimal_sandbox_env(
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
                    "env_type": "python_sandbox",
                    "dir": str(tmp_path / "rlinf"),
                    "scratch_dir": str(tmp_path / "scratch"),
                    "total_num_envs": 2,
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
            sandbox=VenvSandbox(),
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
        sandbox="venv",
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
            sandbox=VenvSandbox(),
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
    cargo_toml = repo_root / "rlinf" / "envs" / "sandbox" / "envd" / "Cargo.toml"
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
            sandbox="container",
            image=image,
            network=False,
            force=True,
        )
        pool = EnvPool(
            "unit_live_docker_shell",
            num_envs=3,
            sandbox=ContainerSandbox(image=image, network=False),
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
        sandbox="venv",
        loader=_LocalVectorSim,
        force=True,
    )
    EnvRegistry.register(
        "unit_local_vec_with_offload",
        mode="vector",
        sandbox="venv",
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
            sandbox=VenvSandbox(),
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
        sandbox="venv",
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
            sandbox=VenvSandbox(),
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

    from rlinf.config import resolve_embodied_env_defaults, validate_env_sandbox_cfg
    from rlinf.envs.pool.ray_pool import DistributedEnvPoolBackend

    # 1. Batch session reaping on client expiry (C6).
    async def _check_batch_reap() -> None:
        pool = EnvPool(
            "python_sandbox",
            num_envs=2,
            sandbox=VenvSandbox(),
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
        validate_env_sandbox_cfg(
            OmegaConf.create({"env": {"transport_compression": "bogus"}})
        )
    with pytest.raises(ValueError, match="HTTP/HTTPS"):
        validate_env_sandbox_cfg(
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
        validate_env_sandbox_cfg(OmegaConf.create({"env": {"train": {"endpoint": []}}}))
    with pytest.raises(ValueError, match="transport_compression"):
        validate_env_sandbox_cfg(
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
        "    env_type: python_sandbox\n"
        "    total_num_envs: 2\n"
        "    transport_compression: lz4\n"
        "    endpoint:\n"
        "      - http://127.0.0.1:9101\n"
        "      - http://127.0.0.1:9102\n",
        encoding="utf-8",
    )
    serve_cfg = EnvServeConfig.from_yaml(list_ep_yaml, mode="train")
    assert serve_cfg.port == 9101
    assert serve_cfg.num_envs == 1
    assert serve_cfg.num_shards == 2
    assert "transport_compression" not in serve_cfg.env_cfg

    empty_ep_yaml = tmp_path / "empty_ep.yaml"
    empty_ep_yaml.write_text(
        "env:\n  train:\n    env_type: python_sandbox\n    endpoint: []\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-empty"):
        EnvServeConfig.from_yaml(empty_ep_yaml, mode="train")

    # Retired YAML aliases (name / num_envs) must not be silently accepted.
    retired_alias_yaml = tmp_path / "retired_alias.yaml"
    retired_alias_yaml.write_text(
        "env:\n  train:\n    name: python_sandbox\n    num_envs: 2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Expected 'env.train.env_type'"):
        EnvServeConfig.from_yaml(retired_alias_yaml, mode="train")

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
            sandbox=VenvSandbox(),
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
            sandbox=VenvSandbox(),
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
    # (c) Hydra YAML with unset actor ${oc.env:...} + env.sandbox/warm_size inheritance + combined placement.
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
        sandbox="venv",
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
        "sandboxes:\n"
        "  iso_box:\n"
        "    type: bwrap\n"
        "    warm_size: 1\n"
        "env:\n"
        "  sandbox: iso_box\n"
        "  train:\n"
        "    env_type: python_sandbox\n"
        "    total_num_envs: 4\n",
        encoding="utf-8",
    )
    parsed_hydra = EnvServeConfig.from_yaml(train_yaml, mode="train")
    assert isinstance(parsed_hydra.sandbox, BwrapSandbox)
    assert parsed_hydra.sandbox.name == "bwrap"
    assert parsed_hydra.num_envs == 4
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
            sandbox=VenvSandbox(),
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
        "unit_counter_owned", mode="vector", sandbox="venv", force=True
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


def test_relative_dir_isolated_wheel_vector_and_installed_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """F8, F9, F12: Relative dir normalization, isolated vector venv, and installed sandbox default."""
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
        f"sandbox: venv\n"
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
        f"sandbox: venv\n"
        f"loader: rlinf_iso_demo:IsoVecEnv\n"
        f"deps:\n"
        f"  - {whl_path}\n"
        f"verify_import: rlinf_iso_demo\n",
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    installer = EnvInstaller(env_dir="slots")
    plan_s = installer.resolve_plan(str(session_manifest_dir), sandbox=VenvSandbox())
    installer.execute(plan_s)
    assert installer.verify_sync("iso_sess_demo", sandbox=VenvSandbox()).passed

    plan_v = installer.resolve_plan(str(vec_manifest_dir), sandbox=VenvSandbox())
    installer.execute(plan_v)
    assert installer.verify_sync("iso_vec_demo", sandbox=VenvSandbox()).passed

    # F12: Install python_sandbox with explicit --sandbox venv; pool without sandbox= must honor venv.
    plan_ps = installer.resolve_plan("python_sandbox", sandbox=VenvSandbox())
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

        # F12: Opening python_sandbox from installed dir without sandbox= honors venv.
        async with EnvPool("python_sandbox", num_envs=1, dir="slots") as p_ps:
            await p_ps.start()
            assert p_ps._sandbox_template is not None
            assert p_ps._sandbox_template.name == "venv"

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
        sandbox="venv",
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

    # F11: Execute the exact Python examples from BOTH EN and ZH extending/env_pool.rst.
    repo_root = Path(__file__).resolve().parents[2]
    for rel_doc in (
        "docs/source-en/rst_source/extending/env_pool.rst",
        "docs/source-zh/rst_source/extending/env_pool.rst",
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

            sandbox_cls = SandboxRegistry.get("prefix_demo")
            caps = sandbox_cls.probe()
            assert caps.available is True
            assert caps.isolation == "none"

            async def _run_custom_sandbox() -> None:
                # Works directly as a standalone async context manager.
                async with sandbox_cls() as standalone_sb:
                    res_s = await standalone_sb.exec("echo DOC_STANDALONE_OK")
                    assert res_s.exit_code == 0 and "DOC_STANDALONE_OK" in res_s.stdout

                # Also works via manifest + lease lifecycle (EnvPool path).
                sb = sandbox_cls()
                await sb.start(
                    EnvManifest(
                        name="doc_test_sandbox", mode="session", sandbox="prefix_demo"
                    ),
                    LeaseSpec(lease_id="doc-lease-1", scratch_root=tmp_path),
                )
                try:
                    res = await sb.exec("echo DOC_SB_OK")
                    assert res.exit_code == 0 and "DOC_SB_OK" in res.stdout
                finally:
                    await sb.close()

            asyncio.run(_run_custom_sandbox())
        finally:
            EnvRegistry.unregister("counter_vec")
            SandboxRegistry.unregister("prefix_demo")


def test_chunk_step_snapshots_inplace_mutated_buffers():
    """F1: Default sequential chunk_step clones in-place mutated step buffers."""

    @EnvRegistry.register("unit_inplace_vec", mode="vector", sandbox="venv", force=True)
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
        "unit_excl_counter_vec", mode="vector", sandbox="venv", force=True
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
            sandbox=VenvSandbox(),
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
            f"name: {env_name}\nmode: vector\nsandbox: venv\nloader: dummy_mod:make_env\n",
            encoding="utf-8",
        )
        installer = EnvInstaller(env_dir=base_dir)
        plan = installer.resolve_plan(str(src_dir), sandbox=VenvSandbox())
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
            sandbox=VenvSandbox(),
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
    from rlinf.config import validate_env_sandbox_cfg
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
        validate_env_sandbox_cfg(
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
    validate_env_sandbox_cfg(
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
        "name: unit_bad_verify_env\nmode: session\nsandbox: venv\nverify_import: definitely_missing_pkg_xyz_999\n",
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
            "--sandbox",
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
        "name: unit_tilde_env\nmode: session\nsandbox: venv\n",
        encoding="utf-8",
    )
    installer = EnvInstaller(env_dir="~/.rlinf_tilde_test")
    plan = installer.resolve_plan(
        "~/tilde_env_src/manifest.yaml", sandbox=VenvSandbox()
    )
    installer.execute(plan)
    assert "unit_tilde_env" in EnvRegistry.list_envs(env_dir="~/.rlinf_tilde_test")

    # F2: Remote SyncEnvPool preserves caller's active non-zero CUDA device on its background thread.
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:

        @EnvRegistry.register(
            "unit_gpu_vec_f2", mode="vector", sandbox="venv", force=True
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
        "unit_thread_affinity_vec", mode="vector", sandbox="venv", force=True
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
        "unit_ew_served_vec", mode="vector", sandbox="venv", force=True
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
        f"name: unit_reinstall_demo\nmode: session\nsandbox: venv\ndeps:\n  - {whl_path}\nverify_import: rlinf_reinstall_demo\n",
        encoding="utf-8",
    )
    bad_src = tmp_path / "reinstall_bad"
    bad_src.mkdir()
    (bad_src / "manifest.yaml").write_text(
        "name: unit_reinstall_demo\nmode: session\nsandbox: venv\nverify_import: missing_mod_concurrent_999\n",
        encoding="utf-8",
    )

    inst_dir = tmp_path / "reinstall_slots"
    installer = EnvInstaller(env_dir=inst_dir)
    plan1 = installer.resolve_plan(str(good_src), sandbox=VenvSandbox())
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
            "--sandbox",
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
            "--sandbox",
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

    from rlinf.envs.pool.ray_pool import DistributedEnvPoolBackend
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
            sandbox=VenvSandbox(),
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


def test_remote_batch_release_and_rejected_request_ownership_rollback(tmp_path: Path):
    """F4, F5, F6: Remote batch release, failed initial request rollback, and shard validation."""
    import urllib.request

    async def _run() -> None:
        # 1. F4: Open remote client release_batch_sessions() releases server ownership while staying open.
        async with EnvServer(
            EnvPool(
                "python_sandbox",
                num_envs=1,
                sandbox=VenvSandbox(),
                dir=tmp_path / "f4_dir",
                scratch_dir=tmp_path / "f4_scratch",
                warm_size=0,
            ),
            host="127.0.0.1",
            port=0,
        ) as srv1:
            async with EnvPool(
                "python_sandbox", num_envs=1, endpoint=srv1.url
            ) as cli_a:
                resets = await cli_a.reset(batch_size=1)
                assert len(resets) == 1

                # While cli_a owns the batch, cli_b must be rejected (HTTP 409 / ownership error).
                async with EnvPool(
                    "python_sandbox", num_envs=1, endpoint=srv1.url
                ) as cli_b:
                    with pytest.raises(RuntimeError, match="owned by client|HTTP 409"):
                        await cli_b.reset(batch_size=1)

                    # Releasing from cli_a while cli_a stays open frees server ownership immediately.
                    released = await cli_a.release_batch_sessions()
                    assert released == 1

                    # Wait briefly so cli_a's background heartbeat (if any) cannot re-claim batch.
                    await asyncio.sleep(0.15)
                    health = await asyncio.to_thread(
                        lambda: json.loads(
                            urllib.request.urlopen(f"{srv1.url}/health", timeout=5)
                            .read()
                            .decode("utf-8")
                        )
                    )
                    assert health["batch_owner"] is None
                    assert health["active"] == 0

                    # cli_b immediately claims and steps without HTTP 409.
                    resets_b = await cli_b.reset(batch_size=1)
                    assert len(resets_b) == 1
                    assert await cli_b.release_batch_sessions() == 1

            # SyncEnvPool.release_batch_sessions() works identically over HTTP.
            sync_a = EnvPool("python_sandbox", num_envs=1, endpoint=srv1.url).sync()
            sync_b = EnvPool("python_sandbox", num_envs=1, endpoint=srv1.url).sync()
            try:
                await asyncio.to_thread(sync_a.start)
                await asyncio.to_thread(sync_b.start)
                await asyncio.to_thread(sync_a.reset, batch_size=1)
                assert await asyncio.to_thread(sync_a.release_batch_sessions) == 1
                res_b = await asyncio.to_thread(sync_b.reset, batch_size=1)
                assert len(res_b) == 1
            finally:
                await asyncio.to_thread(sync_a.close)
                await asyncio.to_thread(sync_b.close)

        # 2. F5: Rejected initial reset/step/phase requests roll back exclusive ownership.
        async with EnvServer(
            EnvPool(
                "python_sandbox",
                num_envs=2,
                sandbox=VenvSandbox(),
                dir=tmp_path / "f5_dir",
                scratch_dir=tmp_path / "f5_scratch",
                warm_size=0,
            ),
            host="127.0.0.1",
            port=0,
        ) as srv2:

            def _fetch_health(url: str) -> dict:
                with urllib.request.urlopen(f"{url}/health", timeout=5) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            async with EnvPool(
                "python_sandbox", num_envs=2, endpoint=srv2.url
            ) as cli_bad:
                # Invalid batch_size=3 on 2-slot server -> rejected and ownership rolled back.
                with pytest.raises(
                    RuntimeError, match="batch_size <= 2|exceeds|capacity|HTTP 400"
                ):
                    await cli_bad.reset(batch_size=3)

                health = await asyncio.to_thread(_fetch_health, srv2.url)
                assert health["batch_owner"] is None
                assert health["active"] == 0

                async with EnvPool(
                    "python_sandbox", num_envs=2, endpoint=srv2.url
                ) as cli_good:
                    res = await cli_good.reset(batch_size=2)
                    assert len(res) == 2
                    assert await cli_good.release_batch_sessions() == 2

                # Invalid initial step (batch_size=3) also rolls back ownership.
                with pytest.raises(
                    RuntimeError, match="batch_size <= 2|exceeds|capacity|HTTP 400"
                ):
                    await cli_bad.step(
                        [{"cmd": "echo 1"}, {"cmd": "echo 2"}, {"cmd": "echo 3"}],
                        batch_size=3,
                    )
                health2 = await asyncio.to_thread(_fetch_health, srv2.url)
                assert health2["batch_owner"] is None
                assert health2["active"] == 0

                # Invalid initial /phase action also rolls back ownership and returns HTTP 400.
                with pytest.raises(RuntimeError, match="HTTP 400|Expected phase"):
                    await cli_bad._http_client.post_json(
                        "/phase",
                        {"phase": "bogus_phase", "client_id": cli_bad._client_id},
                    )
                health3 = await asyncio.to_thread(_fetch_health, srv2.url)
                assert health3["batch_owner"] is None

                async with EnvPool(
                    "python_sandbox", num_envs=2, endpoint=srv2.url
                ) as cli_good2:
                    assert len(await cli_good2.reset(batch_size=2)) == 2

                # Anonymous (missing/None client_id) cannot bypass lease ownership.
                owner_sess = await cli_bad.acquire()
                try:
                    for path, payload in (
                        ("/exec", {"lease_id": owner_sess.session_id, "command": "id"}),
                        ("/fork", {"lease_id": owner_sess.session_id, "n": 1}),
                        ("/release", {"lease_id": owner_sess.session_id}),
                    ):
                        with pytest.raises(RuntimeError, match="409|owned"):
                            await cli_bad._http_client.post_json(path, payload)
                finally:
                    await owner_sess.close()

        # 2b. Concurrent local batch reset never deadlocks and bad-len step leaks zero sessions.
        async with EnvPool(
            "python_sandbox",
            num_envs=2,
            sandbox=VenvSandbox(),
            dir=tmp_path / "f2d_dir",
            scratch_dir=tmp_path / "f2d_scratch",
            warm_size=0,
        ) as local_p:
            res_a, res_b = await asyncio.wait_for(
                asyncio.gather(
                    local_p.reset(batch_size=2), local_p.reset(batch_size=2)
                ),
                timeout=10.0,
            )
            assert len(res_a) == 2 and len(res_b) == 2
            assert await local_p.release_batch_sessions() == 2
            with pytest.raises(ValueError, match="Expected 2 actions"):
                await local_p.step([{"cmd": "echo one"}])
            assert local_p.active_count == 0

        # 3. F6 + F4b/F4c: Shard validation, pause->reset onload(), and cancelled remote reset cleanup.
        lifecycle_counts = {"offload": 0, "onload": 0, "delay_reset": False}

        @EnvRegistry.register(
            "unit_f6_shard_vec", mode="vector", sandbox="venv", force=True
        )
        class _ShardVecEnv:
            def __init__(self, num_envs: int = 2, **_kw):
                self.num_envs = num_envs

            def offload(self):
                lifecycle_counts["offload"] += 1

            def onload(self):
                lifecycle_counts["onload"] += 1

            def reset(self):
                if lifecycle_counts["delay_reset"]:
                    time.sleep(0.2)
                return {"obs": torch.zeros((self.num_envs, 2))}, {}

            def step(self, actions):
                del actions
                done = torch.zeros(self.num_envs, dtype=torch.bool)
                return (
                    {"obs": torch.ones((self.num_envs, 2))},
                    torch.zeros(self.num_envs),
                    done,
                    done,
                    {},
                )

        try:
            async with EnvServer(
                EnvPool(
                    "unit_f6_shard_vec",
                    num_envs=2,
                    seed_offset=0,
                    total_num_processes=1,
                ),
                host="127.0.0.1",
                port=0,
            ) as srv_shard:
                # Wrong seed_offset and total_num_processes must fail on start().
                with pytest.raises(ValueError, match="seed_offset"):
                    async with EnvPool(
                        "unit_f6_shard_vec",
                        num_envs=2,
                        seed_offset=1,
                        total_num_processes=2,
                        endpoint=srv_shard.url,
                    ):
                        pass

                with pytest.raises(ValueError, match="total_num_processes"):
                    async with EnvPool(
                        "unit_f6_shard_vec",
                        num_envs=2,
                        seed_offset=0,
                        total_num_processes=2,
                        endpoint=srv_shard.url,
                    ):
                        pass

                with pytest.raises(ValueError, match="seed_offset"):
                    async with EnvPool(
                        "unit_f6_shard_vec",
                        num_envs=2,
                        seed_offset=1,
                        total_num_processes=1,
                        endpoint=srv_shard.url,
                    ):
                        pass

                # Matching shard metadata and omitted metadata both connect cleanly.
                async with EnvPool(
                    "unit_f6_shard_vec",
                    num_envs=2,
                    seed_offset=0,
                    total_num_processes=1,
                    endpoint=srv_shard.url,
                ) as matched:
                    obs, _ = await matched.reset()
                    assert obs["obs"].shape == (2, 2)

                async with EnvPool(
                    "unit_f6_shard_vec",
                    num_envs=2,
                    endpoint=srv_shard.url,
                ) as unspecified:
                    obs, _ = await unspecified.reset()
                    assert obs["obs"].shape == (2, 2)
                    # Pause then disconnect: next client's reset must call onload().
                    await unspecified.pause()
                    assert lifecycle_counts["offload"] == 1
                    assert lifecycle_counts["onload"] == 0

                async with EnvPool(
                    "unit_f6_shard_vec",
                    num_envs=2,
                    endpoint=srv_shard.url,
                ) as after_pause:
                    obs, _ = await after_pause.reset()
                    assert obs["obs"].shape == (2, 2)
                    assert lifecycle_counts["onload"] == 1

                # Cancelled in-flight initial remote reset still releases on close().
                lifecycle_counts["delay_reset"] = True
                try:
                    async with EnvPool(
                        "unit_f6_shard_vec",
                        num_envs=2,
                        endpoint=srv_shard.url,
                    ) as cli_cancel:
                        reset_task = asyncio.create_task(cli_cancel.reset())
                        await asyncio.sleep(0.05)
                        reset_task.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await reset_task
                finally:
                    lifecycle_counts["delay_reset"] = False

                health_post_cancel = await asyncio.to_thread(
                    _fetch_health, srv_shard.url
                )
                assert health_post_cancel["batch_owner"] is None
                async with EnvPool(
                    "unit_f6_shard_vec",
                    num_envs=2,
                    endpoint=srv_shard.url,
                ) as cli_after_cancel:
                    obs, _ = await cli_after_cancel.reset()
                    assert obs["obs"].shape == (2, 2)
        finally:
            EnvRegistry.unregister("unit_f6_shard_vec")

    asyncio.run(_run())


@pytest.mark.placement
def test_ray_env_pool_interleaved_batch_and_leases_never_deadlock(tmp_path: Path):
    """F2: Unified shard accounting lets Ray batch ops and individual leases interleave cleanly."""
    from rlinf.scheduler import Cluster, NodePlacementStrategy

    async def _run() -> None:
        cluster = Cluster(num_nodes=1)
        async with EnvPool(
            "python_sandbox",
            num_envs=2,
            sandbox=VenvSandbox(),
            dir=tmp_path / "f2_dir",
            scratch_dir=tmp_path / "f2_scratch",
            cluster=cluster,
            placement=NodePlacementStrategy([0, 0]),
            warm_size=0,
        ) as pool:
            # 1. Batch reset(1) then individual acquire() on 2x1 shards completes promptly.
            r1 = await asyncio.wait_for(pool.reset(batch_size=1), timeout=10.0)
            assert len(r1) == 1
            sess = await asyncio.wait_for(pool.acquire(), timeout=10.0)
            try:
                step_b = await asyncio.wait_for(
                    pool.step([{"cmd": "echo batch_ok"}]), timeout=10.0
                )
                step_l = await asyncio.wait_for(
                    sess.step({"cmd": "echo lease_ok"}), timeout=10.0
                )
                assert "batch_ok" in step_b[0].observation["stdout"]
                assert "lease_ok" in step_l.observation["stdout"]

                # Both shards full -> fork(1) must fail fast instead of deadlocking.
                with pytest.raises(RuntimeError, match="capacity"):
                    await asyncio.wait_for(sess.fork(1), timeout=5.0)

                # Third acquire() blocks until batch is released, then wakes immediately.
                waiter = asyncio.create_task(pool.acquire())
                await asyncio.sleep(0.1)
                assert not waiter.done()
                released = await pool.release_batch_sessions()
                assert released == 1
                sess2 = await asyncio.wait_for(waiter, timeout=10.0)
                await sess2.close()
            finally:
                await sess.close()

            # 2. Reverse order: individual acquire() first, then batch reset(1).
            sess_first = await asyncio.wait_for(pool.acquire(), timeout=10.0)
            try:
                r2 = await asyncio.wait_for(pool.reset(batch_size=1), timeout=10.0)
                assert len(r2) == 1
                step_r2 = await asyncio.wait_for(
                    pool.step([{"cmd": "echo rev_batch"}]), timeout=10.0
                )
                assert "rev_batch" in step_r2[0].observation["stdout"]
                assert await pool.release_batch_sessions() == 1
            finally:
                await sess_first.close()

            # 3. Cancelled in-flight Ray acquire() reclaims worker lease without leaking permits.
            cancelled_task = asyncio.create_task(pool.acquire())
            await asyncio.sleep(0.005)
            cancelled_task.cancel()
            try:
                early_sess = await cancelled_task
                await early_sess.close()
            except asyncio.CancelledError:
                pass
            s_a = await asyncio.wait_for(pool.acquire(), timeout=10.0)
            s_b = await asyncio.wait_for(pool.acquire(), timeout=10.0)
            await s_a.close()
            await s_b.close()

            # 4. Invalid action length on uninitialized batch fails fast without allocating sessions.
            with pytest.raises(ValueError, match="Expected 2 actions"):
                await pool.step([{"cmd": "echo wrong_len"}])
            s_c = await asyncio.wait_for(pool.acquire(), timeout=10.0)
            s_d = await asyncio.wait_for(pool.acquire(), timeout=10.0)
            await s_c.close()
            await s_d.close()

    asyncio.run(_run())


def test_extension_module_runs_once_across_scheduler_and_env_registry(
    tmp_path: Path,
):
    """F3: Shared extension loader runs register() once without force=True across scheduler and EnvRegistry."""
    plugin_dir = tmp_path / "ext_once_pkg"
    plugin_dir.mkdir()
    (plugin_dir / "ext_once_a.py").write_text(
        "from rlinf.envs import EnvManifest, EnvRegistry\n"
        "CALL_COUNT = 0\n"
        "def register():\n"
        "    global CALL_COUNT\n"
        "    CALL_COUNT += 1\n"
        "    EnvRegistry.register(\n"
        "        EnvManifest(name='unit_ext_once_a', mode='session', sandbox='venv')\n"
        "    )\n",
        encoding="utf-8",
    )
    (plugin_dir / "ext_once_b.py").write_text(
        "from rlinf.envs import EnvManifest, EnvRegistry\n"
        "CALL_COUNT = 0\n"
        "def register():\n"
        "    global CALL_COUNT\n"
        "    CALL_COUNT += 1\n"
        "    EnvRegistry.register(\n"
        "        EnvManifest(name='unit_ext_once_b', mode='session', sandbox='venv')\n"
        "    )\n"
        "    # Re-entrant EnvRegistry.get() during register() must not deadlock or re-run.\n"
        "    assert EnvRegistry.get('unit_ext_once_a').name == 'unit_ext_once_a'\n",
        encoding="utf-8",
    )

    # Run in a fresh subprocess so module-level load caches start completely clean,
    # mimicking a real Ray worker calling load_user_extension_module() before EnvPool.
    script = (
        "import asyncio, os, sys\n"
        "from rlinf.scheduler.cluster.utils import load_user_extension_module\n"
        "from rlinf.envs import EnvPool, EnvRegistry, VenvSandbox\n"
        "load_user_extension_module()\n"
        "load_user_extension_module()\n"
        "m_a = EnvRegistry.get('unit_ext_once_a')\n"
        "m_b = EnvRegistry.get('unit_ext_once_b')\n"
        "assert m_a.sandbox == 'venv' and m_b.sandbox == 'venv'\n"
        "async def _check():\n"
        "    async with EnvPool('python_sandbox', num_envs=1, sandbox=VenvSandbox()) as pool:\n"
        "        assert pool.num_envs == 1\n"
        "asyncio.run(_check())\n"
        "import ext_once_a, ext_once_b\n"
        "assert ext_once_a.CALL_COUNT == 1, f'ext_once_a ran {ext_once_a.CALL_COUNT} times'\n"
        "assert ext_once_b.CALL_COUNT == 1, f'ext_once_b ran {ext_once_b.CALL_COUNT} times'\n"
        "print('EXT_ONCE_OK')\n"
    )
    env = dict(os.environ)
    env["RLINF_EXT_MODULE"] = "ext_once_a,ext_once_b"
    env["PYTHONPATH"] = f"{plugin_dir}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "EXT_ONCE_OK" in proc.stdout


class _F1NoopWorker(__import__("rlinf.scheduler", fromlist=["Worker"]).Worker):
    """Minimal Ray Worker used by F1 runner teardown tests."""

    def init_worker(self):
        return None

    def set_global_step(self, step):
        del step
        return None


@pytest.mark.placement
def test_embodied_runners_release_resident_server_on_normal_and_error_exit(
    tmp_path: Path,
):
    """F1: EmbodiedRunner and EmbodiedEvalRunner shut down EnvWorker and free EnvServer immediately."""
    import threading
    import urllib.request

    from omegaconf import OmegaConf

    from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner
    from rlinf.runners.embodied_runner import EmbodiedRunner
    from rlinf.scheduler import Cluster, NodePlacementStrategy
    from rlinf.workers.env.env_worker import EnvWorker

    @EnvRegistry.register(
        "unit_f1_resident_vec", mode="vector", sandbox="venv", force=True
    )
    class _ResidentVecEnv:
        def __init__(self, num_envs: int = 2, **_kw):
            self.num_envs = num_envs

        def reset(self):
            return {
                "main_images": torch.zeros((self.num_envs, 4, 4, 3), dtype=torch.uint8)
            }, {}

        def step(self, actions):
            del actions
            done = torch.zeros(self.num_envs, dtype=torch.bool)
            return (
                {
                    "main_images": torch.zeros(
                        (self.num_envs, 4, 4, 3), dtype=torch.uint8
                    )
                },
                torch.zeros(self.num_envs),
                done,
                done,
                {},
            )

    env_dir = tmp_path / "f1_env_dir"
    env_dir.mkdir()
    (env_dir / "registry.json").write_text(
        json.dumps(
            {
                "envs": {
                    "unit_f1_resident_vec": {
                        "sandbox": "venv",
                        "manifest": {
                            "name": "unit_f1_resident_vec",
                            "mode": "vector",
                            "sandbox": "venv",
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    srv_ready = threading.Event()
    srv_stop = threading.Event()
    srv_url_box: list[str] = []

    def _run_server() -> None:
        async def _serve() -> None:
            srv = EnvServer(
                EnvPool("unit_f1_resident_vec", num_envs=2),
                host="127.0.0.1",
                port=0,
            )
            async with srv:
                srv_url_box.append(srv.url)
                srv_ready.set()
                while not srv_stop.is_set():
                    await asyncio.sleep(0.05)

        asyncio.run(_serve())

    t_srv = threading.Thread(target=_run_server, daemon=True)
    t_srv.start()

    def _health(url: str) -> dict:
        with urllib.request.urlopen(f"{url}/health", timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _assert_fresh_client_can_reset(url: str) -> None:
        async def _probe() -> None:
            async with EnvPool("unit_f1_resident_vec", num_envs=2, endpoint=url) as cli:
                obs, _ = await cli.reset()
                assert obs["main_images"].shape == (2, 4, 4, 3)

        asyncio.run(_probe())

    def _make_cfg(url: str, *, max_epochs: int, only_eval: bool = False):
        return OmegaConf.create(
            {
                "cluster": {
                    "num_nodes": 1,
                    "component_placement": {
                        "actor": "0",
                        "rollout": "0",
                        "env": "0",
                    },
                },
                "runner": {
                    "task_type": "embodied",
                    "only_eval": only_eval,
                    "max_epochs": max_epochs,
                    "max_steps": max_epochs,
                    "val_check_interval": -1,
                    "save_interval": -1,
                    "log_interval": 1,
                    "resume_dir": None,
                    "weight_sync_interval": 1,
                    "logger": {
                        "log_path": str(tmp_path / "logs"),
                        "project_name": "unit",
                        "experiment_name": "f1",
                        "logger_backends": [],
                    },
                },
                "algorithm": {
                    "rollout_epoch": 1,
                    "loss_type": "actor_critic",
                },
                "actor": {
                    "model": {
                        "model_type": "mlp_policy",
                        "num_action_chunks": 1,
                        "action_dim": 4,
                    }
                },
                "rollout": {
                    "pipeline_stage_num": 1,
                    "enable_offload": False,
                    "model": {
                        "model_type": "mlp_policy",
                        "num_action_chunks": 1,
                        "action_dim": 4,
                    },
                },
                "env": {
                    "train": {
                        "env_type": "unit_f1_resident_vec",
                        "dir": str(env_dir),
                        "endpoint": url,
                        "total_num_envs": 2,
                        "rollout_epoch": 1,
                        "max_steps_per_rollout_epoch": 2,
                        "max_episode_steps": 2,
                        "auto_reset": True,
                        "ignore_terminations": False,
                        "video_cfg": {"save_video": False},
                    },
                    "eval": {
                        "env_type": "unit_f1_resident_vec",
                        "dir": str(env_dir),
                        "endpoint": url,
                        "total_num_envs": 2,
                        "rollout_epoch": 1,
                        "max_steps_per_rollout_epoch": 2,
                        "max_episode_steps": 2,
                        "auto_reset": True,
                        "ignore_terminations": False,
                        "video_cfg": {"save_video": False},
                    },
                },
            }
        )

    try:
        assert srv_ready.wait(timeout=10.0)
        url = srv_url_box[0]
        cluster = Cluster(num_nodes=1)
        placement = NodePlacementStrategy([0])
        actor_grp = _F1NoopWorker.create_group().launch(
            cluster=cluster, placement_strategy=placement, name="f1_stub_actor"
        )
        rollout_grp = _F1NoopWorker.create_group().launch(
            cluster=cluster, placement_strategy=placement, name="f1_stub_rollout"
        )
        try:
            # (a) Normal EmbodiedRunner completion releases the resident server immediately.
            cfg_ok = _make_cfg(url, max_epochs=0)
            env_grp_1 = EnvWorker.create_group(cfg_ok).launch(
                cluster=cluster, placement_strategy=placement, name="f1_env_normal"
            )
            runner_ok = EmbodiedRunner(
                cfg=cfg_ok,
                actor=actor_grp,
                rollout=rollout_grp,
                env=env_grp_1,
            )
            runner_ok.init_workers()
            assert _health(url)["batch_owner"] is not None
            runner_ok.run()
            assert _health(url)["batch_owner"] is None
            _assert_fresh_client_can_reset(url)

            # (b) Exceptional EmbodiedRunner.run() exit still releases the resident server.
            cfg_err = _make_cfg(url, max_epochs=1)
            env_grp_2 = EnvWorker.create_group(cfg_err).launch(
                cluster=cluster, placement_strategy=placement, name="f1_env_error"
            )
            runner_err = EmbodiedRunner(
                cfg=cfg_err,
                actor=actor_grp,
                rollout=rollout_grp,
                env=env_grp_2,
            )
            runner_err.init_workers()
            assert _health(url)["batch_owner"] is not None

            def _boom_sync():
                raise RuntimeError("simulated train boom")

            runner_err.update_rollout_weights = _boom_sync
            with pytest.raises(RuntimeError, match="simulated train boom"):
                runner_err.run()
            assert _health(url)["batch_owner"] is None
            _assert_fresh_client_can_reset(url)

            # (c) Partial init_workers() failure after env_handle.wait() also releases EnvServer.
            cfg_resume_fail = _make_cfg(url, max_epochs=0)
            cfg_resume_fail.runner.resume_dir = str(tmp_path / "global_step_1")
            env_grp_3 = EnvWorker.create_group(cfg_resume_fail).launch(
                cluster=cluster, placement_strategy=placement, name="f1_env_init_fail"
            )
            runner_init_fail = EmbodiedRunner(
                cfg=cfg_resume_fail,
                actor=actor_grp,
                rollout=rollout_grp,
                env=env_grp_3,
            )
            with pytest.raises(AssertionError, match="does not exist"):
                runner_init_fail.init_workers()
            assert _health(url)["batch_owner"] is None
            _assert_fresh_client_can_reset(url)

            # (d) EmbodiedEvalRunner exceptional exit shuts down EnvWorker cleanly.
            cfg_eval = _make_cfg(url, max_epochs=1, only_eval=True)
            env_grp_4 = EnvWorker.create_group(cfg_eval).launch(
                cluster=cluster, placement_strategy=placement, name="f1_env_eval"
            )
            eval_runner = EmbodiedEvalRunner(
                cfg=cfg_eval,
                rollout=rollout_grp,
                env=env_grp_4,
            )
            eval_runner.init_workers()

            def _boom_eval():
                raise RuntimeError("eval boom")

            eval_runner.evaluate = _boom_eval
            with pytest.raises(RuntimeError, match="eval boom"):
                eval_runner.run()
            assert env_grp_4._is_shut_down is True
            assert _health(url)["batch_owner"] is None
            _assert_fresh_client_can_reset(url)

            # (e) OfflineRunner releases resident server on normal and error exit.
            from rlinf.runners.offline_runner import OfflineRunner

            cfg_off = _make_cfg(url, max_epochs=0, only_eval=False)
            cfg_off.runner.val_check_interval = 1
            env_grp_5 = EnvWorker.create_group(cfg_off).launch(
                cluster=cluster, placement_strategy=placement, name="f1_env_offline"
            )
            off_runner = OfflineRunner(
                cfg=cfg_off,
                actor=actor_grp,
                env=env_grp_5,
                rollout=rollout_grp,
            )
            off_runner.init_workers()
            off_runner.run()
            assert env_grp_5._is_shut_down is True
            assert _health(url)["batch_owner"] is None
            _assert_fresh_client_can_reset(url)
        finally:
            actor_grp.shutdown()
            rollout_grp.shutdown()
    finally:
        srv_stop.set()
        t_srv.join(timeout=5.0)
        EnvRegistry.unregister("unit_f1_resident_vec")

    # (f) WorkerGroup.shutdown() when ray is uninitialized must not boot a ghost Ray cluster.
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import ray\n"
                "from rlinf.scheduler import Worker, WorkerGroup\n"
                "assert not ray.is_initialized()\n"
                "wg = WorkerGroup(Worker, (), {})\n"
                "wg._workers = [WorkerGroup.WorkerRank(worker=object(), rank=0)]\n"
                "wg.shutdown()\n"
                "assert wg._is_shut_down and wg._workers == []\n"
                "assert not ray.is_initialized()\n"
                "print('NO_GHOST_RAY_OK')\n"
            ),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert probe.returncode == 0, f"stdout={probe.stdout}\nstderr={probe.stderr}"
    assert "NO_GHOST_RAY_OK" in probe.stdout


def test_wheel_packages_envd_rust_crate_sources(tmp_path: Path):
    """F8: Built wheel ships rlinf-envd Cargo manifest, lockfile, and Rust sources."""
    import zipfile

    repo_root = Path(__file__).resolve().parents[2]
    wheel_dir = tmp_path / "wheelhouse"
    wheel_dir.mkdir()
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import setuptools.build_meta as bm, sys; "
                "print(bm.build_wheel(sys.argv[1]))"
            ),
            str(wheel_dir),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Wheel build failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )
    wheels = list(wheel_dir.glob("rlinf-*.whl"))
    assert len(wheels) == 1, f"Expected 1 wheel in {wheel_dir}, got {wheels}"

    with zipfile.ZipFile(wheels[0], "r") as zf:
        names = set(zf.namelist())
        for required in (
            "rlinf/envs/sandbox/envd/Cargo.toml",
            "rlinf/envs/sandbox/envd/Cargo.lock",
            "rlinf/envs/sandbox/envd/src/main.rs",
        ):
            assert required in names, (
                f"Missing {required} in built wheel {wheels[0].name}"
            )

        extract_dir = tmp_path / "extracted_wheel"
        zf.extractall(extract_dir)

    # Verify EnvInstaller imported strictly from the extracted wheel locates Cargo.toml
    # (and builds rlinf-envd when cargo is present on the host).
    out_bin = tmp_path / "built-envd" / "rlinf-envd"
    probe_script = (
        "from pathlib import Path\n"
        "import shutil, sys\n"
        "import rlinf.envs.install.installer as inst_mod\n"
        "from rlinf.envs.install.installer import EnvInstaller\n"
        "extract_root = Path(sys.argv[1]).resolve()\n"
        "assert extract_root in Path(inst_mod.__file__).resolve().parents, inst_mod.__file__\n"
        "crate_toml = Path(inst_mod.__file__).resolve().parent.parent / 'sandbox' / 'envd' / 'Cargo.toml'\n"
        "assert crate_toml.is_file(), f'Missing {crate_toml}'\n"
        "target = Path(sys.argv[2])\n"
        "if shutil.which('cargo'):\n"
        "    built = EnvInstaller._maybe_build_local_envd(target)\n"
        "    assert built is not None and built.is_file(), f'envd build failed from wheel: {built}'\n"
        "print('WHEEL_ENVD_OK')\n"
    )
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    clean_env["PYTHONPATH"] = str(extract_dir)
    probe = subprocess.run(
        [sys.executable, "-c", probe_script, str(extract_dir), str(out_bin)],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert probe.returncode == 0, (
        f"Wheel envd check failed:\nstdout={probe.stdout}\nstderr={probe.stderr}"
    )
    assert "WHEEL_ENVD_OK" in probe.stdout


def test_typed_sandbox_blueprint_standalone_and_top_level_sandboxes_yaml(
    tmp_path: Path,
):
    """Verify standalone Sandbox lifecycle, strict typed EnvPool API, and top-level sandboxes: YAML."""
    from omegaconf import OmegaConf

    from rlinf.config import validate_env_sandbox_cfg

    async def _run_sandbox_contracts() -> None:
        # 1. Standalone async context manager lifecycle.
        sb = VenvSandbox(env_vars={"STANDALONE_KEY": "ok_val"})
        assert sb.is_started is False
        async with sb as running:
            assert running is sb
            assert sb.is_started is True
            assert await sb.health() is True
            await sb.put_file("note.txt", b"hello-standalone")
            assert await sb.get_file("note.txt") == b"hello-standalone"
            res = await sb.exec(
                [sys.executable, "-c", "import os; print(os.environ['STANDALONE_KEY'])"]
            )
            assert res.exit_code == 0 and res.stdout.strip() == "ok_val"

            # Passing an already-started Sandbox to EnvPool fails fast.
            with pytest.raises(ValueError, match="unstarted Sandbox"):
                EnvPool("python_sandbox", num_envs=1, sandbox=sb)

            await sb.reset()
            with pytest.raises(FileNotFoundError):
                await sb.get_file("note.txt")

        assert await sb.health() is False
        assert sb.workdir is not None and not sb.workdir.exists()
        # Re-starting a spent sandbox fails fast; close() stays idempotent.
        with pytest.raises(RuntimeError, match="already been started"):
            await sb.start()
        await sb.close()

        # 2. Literal strings are rejected by EnvPool(..., sandbox=...).
        with pytest.raises(TypeError, match="Sandbox instance"):
            EnvPool("python_sandbox", num_envs=1, sandbox="venv")  # type: ignore[arg-type]

        # 3. Blueprint warm_size and env_vars propagate cleanly into EnvPool leases.
        blueprint = VenvSandbox(env_vars={"POOL_SB_VAR": "from_blueprint"}, warm_size=1)
        async with EnvPool(
            "python_sandbox",
            num_envs=2,
            sandbox=blueprint,
            dir=tmp_path / "bp_dir",
            scratch_dir=tmp_path / "bp_scratch",
        ) as pool:
            assert pool.warm_count == 1
            assert blueprint.is_started is False
            async with await pool.acquire() as sess:
                res = await sess.exec(
                    [
                        sys.executable,
                        "-c",
                        "import os; print(os.environ['POOL_SB_VAR'])",
                    ]
                )
                assert res.exit_code == 0 and res.stdout.strip() == "from_blueprint"

    asyncio.run(_run_sandbox_contracts())

    # 4. Top-level sandboxes: YAML validation and EnvServeConfig resolution.
    valid_cfg = OmegaConf.create(
        {
            "sandboxes": {
                "dev": {
                    "type": "container",
                    "image": "python:3.11-slim",
                    "cpu": 2.0,
                    "memory_mb": 2048,
                    "network": False,
                    "env_vars": {"APP_ENV": "rl"},
                    "warm_size": 2,
                }
            },
            "env": {
                "train": {
                    "env_type": "python_sandbox",
                    "total_num_envs": 4,
                    "sandbox": "dev",
                }
            },
        }
    )
    validate_env_sandbox_cfg(valid_cfg)

    cfg_yaml = tmp_path / "top_level_sandboxes.yaml"
    cfg_yaml.write_text(OmegaConf.to_yaml(valid_cfg), encoding="utf-8")
    serve_cfg = EnvServeConfig.from_yaml(cfg_yaml, mode="train")
    assert isinstance(serve_cfg.sandbox, ContainerSandbox)
    assert serve_cfg.sandbox.image == "python:3.11-slim"
    assert serve_cfg.sandbox.cpu == 2.0
    assert serve_cfg.sandbox.memory_mb == 2048
    assert serve_cfg.sandbox.network is False
    assert serve_cfg.sandbox.env_vars == {"APP_ENV": "rl"}
    assert serve_cfg.warm_size == 2

    # Unknown sandbox reference fails fast.
    with pytest.raises(ValueError, match="unknown sandbox 'missing'"):
        validate_env_sandbox_cfg(
            OmegaConf.create(
                {
                    "sandboxes": {"sim": {"type": "venv"}},
                    "env": {"train": {"sandbox": "missing"}},
                }
            )
        )

    # Inline mapping under env.train.sandbox is rejected (must reference top-level sandboxes:).
    with pytest.raises(ValueError, match="top-level 'sandboxes:'"):
        validate_env_sandbox_cfg(
            OmegaConf.create({"env": {"train": {"sandbox": {"type": "venv"}}}})
        )

    # Unknown field inside top-level sandboxes entry fails fast.
    with pytest.raises(ValueError, match="Invalid fields"):
        validate_env_sandbox_cfg(
            OmegaConf.create({"sandboxes": {"bad": {"type": "venv", "nope": 1}}})
        )

    # Unsupported resource limits on bwrap / nono fail fast instead of silently ignoring.
    with pytest.raises(ValueError, match="Invalid fields"):
        validate_env_sandbox_cfg(
            OmegaConf.create({"sandboxes": {"bad_bw": {"type": "bwrap", "cpu": 2}}})
        )
    with pytest.raises(ValueError, match="Invalid fields"):
        validate_env_sandbox_cfg(
            OmegaConf.create(
                {"sandboxes": {"bad_nono": {"type": "nono", "memory_mb": 512}}}
            )
        )

    # Strict type validation: string "false" must NOT coerce to network=True; bool-as-int rejected.
    with pytest.raises(ValueError, match="boolean network"):
        ContainerSandbox(network="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cpu"):
        ContainerSandbox(cpu=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mapping for env_vars"):
        VenvSandbox(env_vars=["A=1"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty string for python"):
        VenvSandbox(python="  ")
    with pytest.raises(ValueError, match="non-empty string for image"):
        ContainerSandbox(image="")

    # Instance prepare() honors blueprint image override.
    prep_art = ContainerSandbox(image="custom/repo:v1").prepare(
        EnvManifest(name="prep_demo", mode="session", sandbox="container"),
        tmp_path,
    )
    assert prep_art.image == "custom/repo:v1"

    # VenvSandbox with nonexistent python fails cleanly without leaking workspace or marking started.
    bad_py_scratch = tmp_path / "bad_py_scratch"
    bad_py_sb = VenvSandbox(python=str(tmp_path / "does_not_exist_py"))
    with pytest.raises(FileNotFoundError, match="does not exist"):
        asyncio.run(
            bad_py_sb.start(
                lease=LeaseSpec(lease_id="bad-py", scratch_root=bad_py_scratch)
            )
        )
    assert bad_py_sb.is_started is False
    assert not bad_py_scratch.exists()

    # Local vector env rejects non-vectorized sandbox override instead of ignoring it;
    # unregistered installed sandbox raises RuntimeError (not raw KeyError).
    async def _check_vector_and_missing_installed() -> None:
        if ContainerSandbox.probe().available:
            with pytest.raises(ValueError, match="does not support local vectorized"):
                async with EnvPool("maniskill", num_envs=1, sandbox=ContainerSandbox()):
                    pass

        bad_reg_dir = tmp_path / "bad_reg_dir"
        bad_reg_dir.mkdir()
        (bad_reg_dir / "registry.json").write_text(
            json.dumps(
                {
                    "envs": {
                        "python_sandbox": {
                            "sandbox": "unregistered_sbx_xyz",
                            "manifest": EnvRegistry.get("python_sandbox").to_dict(),
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="unregistered_sbx_xyz"):
            async with EnvPool("python_sandbox", num_envs=1, dir=bad_reg_dir):
                pass

        # ContainerSandbox.start() failure leaves is_started=False and leaks zero workspaces.
        if ContainerSandbox.probe().available:
            c_scratch = tmp_path / "c_rollback_scratch"
            c_sb = ContainerSandbox(image="nonexistent.invalid/rlinf-missing:never")
            with pytest.raises(RuntimeError, match="Failed to start container"):
                await c_sb.start(
                    lease=LeaseSpec(lease_id="c-fail", scratch_root=c_scratch)
                )
            assert c_sb.is_started is False
            assert not (c_scratch / "ws-c-fail").exists()

    asyncio.run(_check_vector_and_missing_installed())

    # Out-of-tree RLINF_EXT_MODULE custom sandbox works in EnvServeConfig.from_yaml() and CLI install.
    ext_sb_dir = tmp_path / "ext_sb_pkg"
    ext_sb_dir.mkdir()
    (ext_sb_dir / "ext_sb_mod.py").write_text(
        "from rlinf.envs import SandboxRegistry\n"
        "from rlinf.envs.sandbox import LocalWorkspaceSandbox, SandboxCapabilities\n"
        "def register():\n"
        "    @SandboxRegistry.register('ext_unit_sbx', force=True)\n"
        "    class ExtUnitSandbox(LocalWorkspaceSandbox):\n"
        "        @classmethod\n"
        "        def probe(cls):\n"
        "            return SandboxCapabilities(isolation='none', available=True, supports_fork=True)\n"
        "        async def start(self, manifest=None, lease=None):\n"
        "            self._require_unstarted()\n"
        "            self._init_local_workspace(self._resolve_lease(manifest, lease))\n"
        "            return self\n"
        "        async def exec(self, command, *, timeout_s=30.0, cwd=None, env=None):\n"
        "            argv = ['/bin/sh', '-c', command] if isinstance(command, str) else list(command)\n"
        "            return await self.run_subprocess_exec(argv, cwd=self.workdir, env=dict(self._runtime_env), timeout_s=timeout_s)\n",
        encoding="utf-8",
    )
    ext_yaml = tmp_path / "ext_sb_cfg.yaml"
    ext_yaml.write_text(
        "sandboxes:\n"
        "  custom:\n"
        "    type: ext_unit_sbx\n"
        "    warm_size: 1\n"
        "env:\n"
        "  train:\n"
        "    env_type: python_sandbox\n"
        "    total_num_envs: 2\n"
        "    sandbox: custom\n",
        encoding="utf-8",
    )
    ext_script = (
        "import sys\n"
        "from rlinf.envs import EnvServeConfig, SandboxRegistry\n"
        "cfg = EnvServeConfig.from_yaml(sys.argv[1], mode='train')\n"
        "assert cfg.sandbox is not None and cfg.sandbox.name == 'ext_unit_sbx'\n"
        "assert cfg.warm_size == 1\n"
        "assert 'ext_unit_sbx' in SandboxRegistry.list_sandboxes()\n"
        "print('EXT_SBX_OK')\n"
    )
    ext_env = dict(os.environ)
    ext_env["RLINF_EXT_MODULE"] = "ext_sb_mod"
    ext_env["PYTHONPATH"] = f"{ext_sb_dir}:{ext_env.get('PYTHONPATH', '')}"
    ext_proc = subprocess.run(
        [sys.executable, "-c", ext_script, str(ext_yaml)],
        env=ext_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert ext_proc.returncode == 0, (
        f"stdout={ext_proc.stdout}\nstderr={ext_proc.stderr}"
    )
    assert "EXT_SBX_OK" in ext_proc.stdout


@pytest.mark.placement
def test_cluster_sharding_vector_sandbox_installer_and_split_yaml(tmp_path):
    """F2-F7: cluster EnvServer sharding, vector fail-fast, builtins, installer, split YAML."""
    from rlinf.envs import BwrapSandbox, EnvServer, NonoSandbox
    from rlinf.scheduler import Cluster

    # F4: every built-in env manifest must reference a registered sandbox.
    registered_sandboxes = set(SandboxRegistry.list_sandboxes())
    assert "osworld" not in EnvRegistry._BUILTINS
    for bname, bmanifest in EnvRegistry._BUILTINS.items():
        assert bmanifest.sandbox in registered_sandboxes, (
            f"Built-in env {bname!r} references unregistered sandbox {bmanifest.sandbox!r}"
        )

    # F6: EnvInstaller.resolve_plan only provisions rlinf-envd for sandboxes with uses_envd=True.
    installer = EnvInstaller(env_dir=tmp_path / "envd_gate_root")
    assert ContainerSandbox.probe().uses_envd is True
    assert BwrapSandbox.probe().uses_envd is False
    assert NonoSandbox.probe().uses_envd is False
    assert VenvSandbox.probe().uses_envd is False
    assert (
        installer.resolve_plan("python_sandbox", sandbox=VenvSandbox()).envd_target
        is None
    )
    if BwrapSandbox.probe().available:
        assert (
            installer.resolve_plan("python_sandbox", sandbox=BwrapSandbox()).envd_target
            is None
        )
    if NonoSandbox.probe().available:
        assert (
            installer.resolve_plan("python_sandbox", sandbox=NonoSandbox()).envd_target
            is None
        )
    if ContainerSandbox.probe().available:
        assert (
            installer.resolve_plan("swe_bench", sandbox=ContainerSandbox()).envd_target
            is not None
        )

    # F5: EnvInstaller.verify uses VenvSandbox.python_executable instead of hardcoded python3.
    bin_dir = tmp_path / "custom_py_bin"
    bin_dir.mkdir()
    decoy_py3 = bin_dir / "python3"
    decoy_py3.write_text("#!/bin/sh\necho DECOY_PYTHON3_CALLED >&2\nexit 42\n")
    decoy_py3.chmod(0o755)
    custom_py = bin_dir / "python-custom"
    custom_py.symlink_to(sys.executable)
    verify_manifest = EnvManifest(
        name="f5_custom_py_verify",
        mode="session",
        sandbox="venv",
        verify_import="json",
    )
    rep = asyncio.run(
        installer.verify(
            "f5_custom_py_verify",
            sandbox=VenvSandbox(python=str(custom_py)),
            manifest=verify_manifest,
        )
    )
    assert rep.passed is True, rep.detail

    # F3: empty env_cfg for built-in vector env fails fast (never falls through to shell sessions);
    # string vector loaders honor VenvSandbox.env_vars; callable/builtin reject unsupported overrides.
    async def _check_f3() -> None:
        with pytest.raises(ValueError, match="non-empty env_cfg"):
            async with EnvPool("maniskill", num_envs=2):
                pass
        with pytest.raises(ValueError, match="non-empty env_cfg"):
            EnvPool("maniskill", num_envs=2).sync().start()

        # Built-in vector env rejects VenvSandbox(env_vars=...) and distinct python.
        with pytest.raises(ValueError, match="cannot isolate sandbox env_vars"):
            async with EnvPool(
                "maniskill",
                num_envs=1,
                sandbox=VenvSandbox(env_vars={"RLINF_F3_VAR": "x"}),
                env_cfg={"total_num_envs": 1},
            ):
                pass
        with pytest.raises(ValueError, match="cannot use a different Python"):
            async with EnvPool(
                "maniskill",
                num_envs=1,
                sandbox=VenvSandbox(python=str(custom_py)),
                env_cfg={"total_num_envs": 1},
            ):
                pass

        # Callable vector loader rejects VenvSandbox(env_vars=...) instead of silently ignoring.
        EnvRegistry.register(
            EnvManifest(
                name="f3_callable_vec",
                mode="vector",
                sandbox="venv",
                loader=lambda num_envs, **kw: object(),
            ),
            force=True,
        )
        with pytest.raises(ValueError, match="cannot isolate env_vars"):
            async with EnvPool(
                "f3_callable_vec",
                num_envs=2,
                sandbox=VenvSandbox(env_vars={"RLINF_F3_VAR": "x"}),
            ):
                pass

        # String module:attr vector loader honors VenvSandbox(env_vars=...) via subprocess.
        vec_mod_dir = tmp_path / "f3_str_vec_pkg"
        vec_mod_dir.mkdir()
        (vec_mod_dir / "f3_vec_mod.py").write_text(
            "import os\n"
            "class ProbeVecEnv:\n"
            "    def __init__(self, num_envs, **kwargs):\n"
            "        self.num_envs = num_envs\n"
            "        self.val = os.environ.get('RLINF_F3_SB_VAR')\n"
            "    def reset(self):\n"
            "        return {'seen': self.val}, {}\n"
            "    def step(self, action):\n"
            "        return {'seen': self.val}, [1.0], [False], [False], {}\n"
            "    def close(self):\n"
            "        pass\n",
            encoding="utf-8",
        )
        sys.path.insert(0, str(vec_mod_dir))
        prev_pp = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = (
            f"{vec_mod_dir}:{prev_pp}" if prev_pp else str(vec_mod_dir)
        )
        try:
            EnvRegistry.register(
                EnvManifest(
                    name="f3_str_vec",
                    mode="vector",
                    sandbox="venv",
                    loader="f3_vec_mod:ProbeVecEnv",
                ),
                force=True,
            )
            async with EnvPool(
                "f3_str_vec",
                num_envs=2,
                sandbox=VenvSandbox(env_vars={"RLINF_F3_SB_VAR": "from_sandbox"}),
            ) as vpool:
                obs, _ = await vpool.reset()
                assert obs["seen"] == "from_sandbox"
        finally:
            sys.path.remove(str(vec_mod_dir))
            if prev_pp is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = prev_pp

    asyncio.run(_check_f3())

    # F7: Hydra composition resolves only the requested mode split so unset env vars in the
    # unused split do not break EnvServeConfig.from_yaml.
    hydra_dir = tmp_path / "f7_hydra"
    hydra_dir.mkdir()
    (hydra_dir / "base_split.yaml").write_text(
        "train:\n"
        "  env_type: python_sandbox\n"
        "  total_num_envs: 2\n"
        "  only_train_var: ${oc.env:RLINF_F7_UNSET_TRAIN_ONLY}\n"
        "eval:\n"
        "  env_type: python_sandbox\n"
        "  total_num_envs: 4\n"
        "  only_eval_var: ${oc.env:RLINF_F7_UNSET_EVAL_ONLY}\n",
        encoding="utf-8",
    )
    (hydra_dir / "split_cfg.yaml").write_text(
        "defaults:\n"
        "  - base_split@env\n"
        "  - _self_\n"
        "env:\n"
        "  train:\n"
        "    only_train_var: ok_train\n",
        encoding="utf-8",
    )
    train_cfg = EnvServeConfig.from_yaml(hydra_dir / "split_cfg.yaml", mode="train")
    assert train_cfg.num_envs == 2
    assert train_cfg.env_cfg["only_train_var"] == "ok_train"

    (hydra_dir / "split_eval_cfg.yaml").write_text(
        "defaults:\n"
        "  - base_split@env\n"
        "  - _self_\n"
        "env:\n"
        "  eval:\n"
        "    only_eval_var: ok_eval\n",
        encoding="utf-8",
    )
    eval_cfg = EnvServeConfig.from_yaml(hydra_dir / "split_eval_cfg.yaml", mode="eval")
    assert eval_cfg.num_envs == 4
    assert eval_cfg.env_cfg["only_eval_var"] == "ok_eval"

    # F2: EnvServer.from_yaml(..., cluster=cluster) must not double-divide total_num_envs.
    cluster_yaml = tmp_path / "f2_cluster.yaml"
    cluster_yaml.write_text(
        "cluster:\n"
        "  num_nodes: 1\n"
        "  component_placement:\n"
        "    env:\n"
        "      node_group: node\n"
        "      placement: 0:0-1\n"
        "sandboxes:\n"
        "  v:\n"
        "    type: venv\n"
        "env:\n"
        "  train:\n"
        "    env_type: python_sandbox\n"
        "    total_num_envs: 6\n"
        "    sandbox: v\n",
        encoding="utf-8",
    )
    # Single-process shard config divides 6 across 2 inferred ranks -> 3 per shard.
    single_cfg = EnvServeConfig.from_yaml(cluster_yaml, mode="train")
    assert single_cfg.num_shards == 2
    assert single_cfg.num_envs == 3

    # Cluster-backed EnvServer preserves all 6 envs and shards [3, 3] across the 2 workers.
    cluster = Cluster(num_nodes=1)

    async def _check_f2() -> None:
        srv = EnvServer.from_yaml(
            cluster_yaml,
            mode="train",
            host="127.0.0.1",
            port=0,
            dir_override=str(tmp_path / "f2_dir"),
            cluster=cluster,
        )
        async with srv:
            assert srv.pool.num_envs == 6
            assert srv.pool._ray_backend is not None
            assert srv.pool._ray_backend._world_size == 2
            assert srv.pool._ray_backend._shard_sizes == [3, 3]

    asyncio.run(_check_f2())


@pytest.mark.placement
def test_warm_cancel_no_leak_loader_num_envs_ray_sharding_and_bwrap_probe(
    tmp_path, monkeypatch
):
    """Wave-2 F3-F6: warm cancel cleanup, loader num_envs strip, Ray sharding, bwrap start probe."""
    import uuid

    from rlinf.envs import BwrapSandbox, EnvServer
    from rlinf.envs.pool.ray_pool import DistributedEnvPoolBackend, EnvPoolWorker
    from rlinf.envs.sandbox import LocalWorkspaceSandbox, SandboxCapabilities
    from rlinf.scheduler import Cluster, NodePlacementStrategy

    # F3: cancelling EnvPool._warm_local() mid-gather closes already-started sandboxes.
    started_instances: list[LocalWorkspaceSandbox] = []
    first_started = asyncio.Event()
    block_second = asyncio.Event()

    @SandboxRegistry.register("f3_cancel_warm_sbx", force=True)
    class _CancelWarmSandbox(LocalWorkspaceSandbox):
        @classmethod
        def probe(cls) -> SandboxCapabilities:
            return SandboxCapabilities(
                isolation="none", available=True, supports_fork=True
            )

        async def start(
            self,
            manifest: EnvManifest | None = None,
            lease: LeaseSpec | None = None,
        ) -> "_CancelWarmSandbox":
            self._require_unstarted()
            idx = len(started_instances)
            if idx == 0:
                self._init_local_workspace(self._resolve_lease(manifest, lease))
                started_instances.append(self)
                first_started.set()
                return self
            await block_second.wait()
            self._init_local_workspace(self._resolve_lease(manifest, lease))
            started_instances.append(self)
            return self

        async def exec(
            self,
            command,
            *,
            timeout_s: float = 30.0,
            cwd: str | None = None,
            env: dict[str, str] | None = None,
        ):
            raise NotImplementedError

    async def _check_warm_cancel() -> None:
        pool = EnvPool(
            "python_sandbox",
            num_envs=2,
            sandbox=_CancelWarmSandbox(),
            dir=tmp_path / "f3_dir",
            scratch_dir=tmp_path / "f3_scratch",
            warm_size=0,
        )
        await pool.start()
        try:
            warm_task = asyncio.create_task(pool.warm(2))
            await asyncio.wait_for(first_started.wait(), timeout=5.0)
            await asyncio.sleep(0.02)
            warm_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await warm_task
            assert len(started_instances) == 1
            assert started_instances[0]._alive is False
            assert await started_instances[0].health() is False
            assert (
                started_instances[0].workdir is None
                or not started_instances[0].workdir.exists()
            )
            assert pool._warming_count == 0
            assert pool.warm_count == 0
        finally:
            await pool.close()

    asyncio.run(_check_warm_cancel())

    # F4: custom vector loaders do not fail when env_cfg also carries 'num_envs'.
    loader_mod_dir = tmp_path / "f4_loader_pkg"
    loader_mod_dir.mkdir()
    (loader_mod_dir / "f4_loader_mod.py").write_text(
        "class F4VecEnv:\n"
        "    def __init__(self, num_envs, extra=0):\n"
        "        self.num_envs = num_envs\n"
        "        self.extra = extra\n"
        "    def reset(self):\n"
        "        return {'n': self.num_envs, 'extra': self.extra}, {}\n"
        "    def step(self, action):\n"
        "        return {'n': self.num_envs}, [1.0] * self.num_envs, [False] * self.num_envs, [False] * self.num_envs, {}\n"
        "    def close(self):\n"
        "        pass\n",
        encoding="utf-8",
    )
    sys.path.insert(0, str(loader_mod_dir))
    prev_pp = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = (
        f"{loader_mod_dir}:{prev_pp}" if prev_pp else str(loader_mod_dir)
    )
    try:
        EnvRegistry.register(
            EnvManifest(
                name="f4_num_envs_vec",
                mode="vector",
                sandbox="venv",
                loader="f4_loader_mod:F4VecEnv",
            ),
            force=True,
        )
        f4_yaml = tmp_path / "f4_serve.yaml"
        f4_yaml.write_text(
            "env:\n"
            "  train:\n"
            "    env_type: f4_num_envs_vec\n"
            "    total_num_envs: 2\n"
            "    num_envs: 99\n"
            "    extra: 7\n",
            encoding="utf-8",
        )

        async def _check_f4() -> None:
            # In-process string loader via EnvServer.from_yaml (where env_cfg contains num_envs=99)
            async with EnvServer.from_yaml(f4_yaml, host="127.0.0.1", port=0) as srv:
                obs, _ = await srv.pool.reset()
                assert obs == {"n": 2, "extra": 7}
            # Subprocess string loader with VenvSandbox(env_vars=...)
            async with EnvPool(
                "f4_num_envs_vec",
                num_envs=3,
                sandbox=VenvSandbox(env_vars={"F4_SUB": "1"}),
                env_cfg={"num_envs": 77, "extra": 11},
            ) as sub_pool:
                obs_sub, _ = await sub_pool.reset()
                assert obs_sub == {"n": 3, "extra": 11}

        asyncio.run(_check_f4())
    finally:
        sys.path.remove(str(loader_mod_dir))
        if prev_pp is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = prev_pp

    # F5: asymmetric shard-0 None merges cleanly; EnvPoolWorker passes worker_info & active shard count.
    merged_dict = DistributedEnvPoolBackend._merge_shard_outputs(
        [None, {"a": [1, 2], "t": torch.tensor([3.0, 4.0])}],
        shard_sizes=[0, 2],
    )
    assert isinstance(merged_dict, dict)
    assert merged_dict["a"] == [1, 2]
    assert torch.equal(merged_dict["t"], torch.tensor([3.0, 4.0]))

    merged_t = DistributedEnvPoolBackend._merge_shard_outputs(
        [None, torch.tensor([5.0, 6.0])], shard_sizes=[0, 2]
    )
    assert torch.equal(merged_t, torch.tensor([5.0, 6.0]))

    # Live Ray EnvPoolWorker with world_size=2 and shard_num_envs=[1, 0] -> active_shards=1,
    # worker_info populated, seed_offset=0 on rank 0, and rank 1 idle (pool=None).
    cluster = Cluster(num_nodes=1)

    class _ProbeEnvPoolWorker(EnvPoolWorker):
        def probe_pool_meta(self):
            if self._pool is None:
                return (False, None, None, None)
            return (
                True,
                self._pool._worker_info is not None,
                self._pool._total_num_processes,
                self._pool._seed_offset,
            )

    group = _ProbeEnvPoolWorker.create_group(
        env_name="python_sandbox",
        shard_num_envs=[1, 0],
        sandbox=VenvSandbox(),
        env_dir=str(tmp_path / "f5_dir"),
        scratch_dir=str(tmp_path / "f5_scratch"),
        warm_size=[0, 0],
    ).launch(
        cluster,
        name=f"f5_worker_info_probe_{uuid.uuid4().hex[:6]}",
        placement_strategy=NodePlacementStrategy([0, 0]),
    )
    try:
        worker_meta = group.probe_pool_meta().wait()
        assert worker_meta == [(True, True, 1, 0), (False, None, None, None)]
    finally:
        group.shutdown()

    # F6: BwrapSandbox.start() probes host namespace support up front instead of failing at exec().
    monkeypatch.setattr(
        BwrapSandbox,
        "probe",
        classmethod(
            lambda cls: SandboxCapabilities(
                isolation="os",
                supports_fork=True,
                available=False,
                reason="bwrap namespace check failed: Permission denied",
            )
        ),
    )
    bwrap_scratch = tmp_path / "f6_bwrap_scratch"
    bwrap_sb = BwrapSandbox()
    with pytest.raises(RuntimeError, match="bwrap sandbox unavailable"):
        asyncio.run(
            bwrap_sb.start(
                lease=LeaseSpec(lease_id="f6-bwrap", scratch_root=bwrap_scratch)
            )
        )
    assert bwrap_sb.is_started is False
    assert not bwrap_scratch.exists()


def test_wave3_ray_placement_container_entrypoint_sync_pool_nono_and_rtc(
    tmp_path: Path, monkeypatch
):
    """Wave-3 F3-F5, F7-F9: alive node-group placement, container --entrypoint, SyncEnvPool, nono probe, RTC registry."""
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    from rlinf.envs import ContainerSandbox, NonoSandbox
    from rlinf.envs.pool.ray_pool import DistributedEnvPoolBackend
    from rlinf.envs.sandbox import SandboxCapabilities
    from rlinf.scheduler.cluster.node import NodeGroupInfo, NodeInfo
    from rlinf.workers.env.rtc_env_worker import RTCEnvWorker

    # F3: _resolve_strategy skips dead nodes and preserves named node_group_label.
    def _make_node(rank: int, *, alive: bool) -> NodeInfo:
        return NodeInfo(
            node_labels=[],
            node_rank=rank,
            ray_id=f"ray-node-{rank}",
            node_ip=f"10.0.0.{rank + 1}",
            num_cpus=8,
            python_interpreter_path=sys.executable,
            default_env_vars={},
            env_vars={},
            hardware_resources=[],
            alive=alive,
        )

    nodes = [
        _make_node(0, alive=False),
        _make_node(1, alive=True),
        _make_node(2, alive=True),
    ]
    default_ng = NodeGroupInfo(label=NodeGroupInfo.DEFAULT_GROUP_LABEL, nodes=nodes)
    sim_ng = NodeGroupInfo(label="sim_nodes", nodes=[nodes[0], nodes[2]])
    dead_ng = NodeGroupInfo(label="dead_only", nodes=[nodes[0]])
    groups = {
        default_ng.label: default_ng,
        sim_ng.label: sim_ng,
        dead_ng.label: dead_ng,
    }

    class _MiniCluster:
        @property
        def alive_node_ranks(self) -> list[int]:
            return [n.node_rank for n in nodes if n.alive]

        def get_node_group(
            self, label: str | None = NodeGroupInfo.DEFAULT_GROUP_LABEL
        ) -> NodeGroupInfo | None:
            key = NodeGroupInfo.DEFAULT_GROUP_LABEL if label is None else str(label)
            return groups.get(key)

        def get_node_info(self, node_rank: int) -> NodeInfo:
            return nodes[node_rank]

    mini_cluster = _MiniCluster()

    # Default placement skips dead node 0 -> places on alive nodes [1, 2].
    be_default = DistributedEnvPoolBackend(
        env_name="python_sandbox", num_envs=4, cluster=mini_cluster, placement=None
    )
    strat_default = be_default._resolve_strategy()
    placements_default = strat_default.get_placement(mini_cluster)
    assert [p.cluster_node_rank for p in placements_default] == [1, 2]

    # Named node group skips dead node 0, preserves node_group_label='sim_nodes', places on node 2.
    for placement_arg in ("sim_nodes", {"node_group": "sim_nodes"}):
        be_named = DistributedEnvPoolBackend(
            env_name="python_sandbox",
            num_envs=2,
            cluster=mini_cluster,
            placement=placement_arg,
        )
        strat_named = be_named._resolve_strategy()
        placements_named = strat_named.get_placement(mini_cluster)
        assert [p.cluster_node_rank for p in placements_named] == [2]
        assert [p.node_group_label for p in placements_named] == ["sim_nodes"]

    # Group with no alive nodes fails fast with RuntimeError.
    be_dead = DistributedEnvPoolBackend(
        env_name="python_sandbox",
        num_envs=1,
        cluster=mini_cluster,
        placement="dead_only",
    )
    with pytest.raises(RuntimeError, match="no alive nodes"):
        be_dead._resolve_strategy()

    # F4: ContainerSandbox fallback (no envd) overrides ENTRYPOINT with --entrypoint /bin/sh.
    captured_argvs: list[tuple[str, ...]] = []

    class _FakeProc:
        def __init__(self, stdout: bytes = b"cid-f4\n", rc: int = 0) -> None:
            self._stdout = stdout
            self.returncode = rc

        async def communicate(self) -> tuple[bytes, bytes]:
            return self._stdout, b""

    async def _fake_exec(*argv: str, **_kw) -> _FakeProc:
        captured_argvs.append(tuple(str(a) for a in argv))
        return _FakeProc()

    monkeypatch.setattr(
        ContainerSandbox, "_detect_cli", classmethod(lambda cls: ("docker", None))
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

    async def _check_f4_container_entrypoint() -> None:
        sb = ContainerSandbox(image="python:3.11-slim")
        await sb.start(
            manifest=EnvManifest(
                name="f4_img", mode="session", sandbox="container", image="custom:ep"
            ),
            lease=LeaseSpec(
                lease_id="f4-ep",
                scratch_root=tmp_path / "f4_container_scratch",
                envd_binary=None,
            ),
        )
        try:
            assert captured_argvs
            run_argv = captured_argvs[0]
            ep_idx = run_argv.index("--entrypoint")
            assert run_argv[ep_idx : ep_idx + 5] == (
                "--entrypoint",
                "/bin/sh",
                "python:3.11-slim",
                "-c",
                "sleep infinity",
            )
        finally:
            await sb.close()

    asyncio.run(_check_f4_container_entrypoint())

    # F5 & F8: Local session SyncEnvPool exposes seed/offload/onload and rejects unsupported reset kwargs.
    with EnvPool(
        "python_sandbox",
        num_envs=2,
        sandbox=VenvSandbox(),
        dir=tmp_path / "f5_dir",
        scratch_dir=tmp_path / "f5_scratch",
        seed_offset=7,
    ).sync() as sync_sess_pool:
        assert sync_sess_pool.seed == 7
        assert callable(sync_sess_pool.offload)
        assert callable(sync_sess_pool.onload)
        sync_sess_pool.offload()
        sync_sess_pool.onload()
        reset_results = sync_sess_pool.reset()
        assert len(reset_results) == 2
        with pytest.raises(TypeError, match="does not support extra arguments"):
            sync_sess_pool.reset(options={"mode": "bad"})
        with pytest.raises(TypeError, match="does not support extra arguments"):
            sync_sess_pool.reset("unexpected_positional")

    # F7: NonoSandbox.start() probes availability up front and leaks no workspace on failure.
    monkeypatch.setattr(
        NonoSandbox,
        "probe",
        classmethod(
            lambda cls: SandboxCapabilities(
                isolation="os",
                supports_fork=True,
                available=False,
                reason="Linux kernel 5.4 < 5.13 (Landlock unavailable)",
            )
        ),
    )
    nono_scratch = tmp_path / "f7_nono_scratch"
    nono_sb = NonoSandbox()
    with pytest.raises(RuntimeError, match="nono sandbox unavailable"):
        asyncio.run(
            nono_sb.start(
                lease=LeaseSpec(lease_id="f7-nono", scratch_root=nono_scratch)
            )
        )
    assert nono_sb.is_started is False
    assert not nono_scratch.exists()

    # F9: RTCEnvWorker._assert_rtc_eval_supported accepts custom EnvRegistry env without ValueError.
    EnvRegistry.register(
        EnvManifest(name="unit_w3_rtc_env", mode="vector", sandbox="venv"),
        force=True,
    )
    try:
        rtc_stub = SimpleNamespace(
            cfg=OmegaConf.create(
                {
                    "runner": {
                        "rtc": {
                            "enabled": True,
                            "chunk_pause_seconds": 0.0,
                            "inject_delay_ms": 0.0,
                            "fixed_delay_steps": 0,
                        }
                    },
                    "actor": {"model": {"model_type": "openpi"}},
                    "env": {"eval": {"env_type": "unit_w3_rtc_env"}},
                }
            ),
            stage_num=1,
            eval_num_envs_per_stage=1,
            eval_assignment=SimpleNamespace(
                cfg=OmegaConf.create({"env_type": "unit_w3_rtc_env"})
            ),
        )
        RTCEnvWorker._assert_rtc_eval_supported(rtc_stub)
    finally:
        EnvRegistry.unregister("unit_w3_rtc_env")


def test_pause_resume_lifecycle_across_acquire_fork_warm_release_and_vector_pipe(
    tmp_path: Path,
):
    """Wave-4 F1 & F3: EnvPool/ContainerSandbox pause/resume lifecycle and _SubprocessVectorEnv _write_exact."""
    import subprocess

    from rlinf.envs import ContainerSandbox
    from rlinf.envs.pool.pool import _SubprocessVectorEnv
    from rlinf.envs.sandbox import (
        ExecResult,
        LocalWorkspaceSandbox,
        SandboxCapabilities,
    )

    # F1 (part 1): Strict non-idempotent pausable sandbox (mirrors raw `docker pause/unpause`
    # failures when called out of order) verifies all EnvPool pause/resume transitions.
    fail_pause_on_instance_idx: list[int] = []
    created_instances: list[LocalWorkspaceSandbox] = []

    @SandboxRegistry.register("w4_strict_pausable", force=True)
    class _StrictPausableSandbox(LocalWorkspaceSandbox):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.paused = False
            self.reset_calls = 0

        @classmethod
        def probe(cls) -> SandboxCapabilities:
            return SandboxCapabilities(
                isolation="none",
                supports_fork=True,
                supports_pause=True,
                available=True,
            )

        async def start(
            self,
            manifest: EnvManifest | None = None,
            lease: LeaseSpec | None = None,
        ) -> "_StrictPausableSandbox":
            self._require_unstarted()
            self._init_local_workspace(self._resolve_lease(manifest, lease))
            self.paused = False
            created_instances.append(self)
            return self

        async def health(self) -> bool:
            return self._alive and not self.paused

        async def reset(self) -> None:
            if self.paused:
                raise RuntimeError("Cannot reset paused instance")
            self.reset_calls += 1

        async def pause(self) -> None:
            self._require_alive()
            if self.paused:
                raise RuntimeError("Instance is already paused")
            if len(created_instances) in fail_pause_on_instance_idx and (
                self is created_instances[-1]
            ):
                raise RuntimeError("Simulated pause failure")
            self.paused = True

        async def resume(self) -> None:
            self._require_alive()
            if not self.paused:
                raise RuntimeError("Instance is not paused")
            self.paused = False

        async def exec(
            self,
            command,
            *,
            timeout_s: float = 30.0,
            cwd: str | None = None,
            env: dict[str, str] | None = None,
        ) -> ExecResult:
            if self.paused:
                return ExecResult(exit_code=1, stdout="", stderr="instance is paused")
            return ExecResult(exit_code=0, stdout="RUNNING\n", stderr="")

    async def _check_strict_pause_lifecycle() -> None:
        # 1. warm_size=1: pause() -> acquire() auto-resumes warm standby so exec succeeds.
        async with EnvPool(
            "python_sandbox",
            num_envs=2,
            sandbox=_StrictPausableSandbox(),
            dir=tmp_path / "w4_p1_dir",
            scratch_dir=tmp_path / "w4_p1_scratch",
            warm_size=1,
        ) as pool:
            await pool.pause()
            assert pool._paused is True
            sess = await pool.acquire()
            assert pool._paused is False
            res = await sess.exec("echo hi")
            assert res.exit_code == 0 and "RUNNING" in res.stdout
            await sess.close()

        # 2. warm_size=0: pause() -> acquire() -> resume() never crashes on unpaused instance.
        async with EnvPool(
            "python_sandbox",
            num_envs=2,
            sandbox=_StrictPausableSandbox(),
            dir=tmp_path / "w4_p2_dir",
            scratch_dir=tmp_path / "w4_p2_scratch",
            warm_size=0,
        ) as pool:
            await pool.pause()
            sess = await pool.acquire()
            assert pool._paused is False
            await pool.resume()
            assert (await sess.exec("echo ok")).exit_code == 0
            await sess.close()

        # 3. Active session: pause() -> sess.fork(1) auto-resumes; resume() stays clean.
        async with EnvPool(
            "python_sandbox",
            num_envs=2,
            sandbox=_StrictPausableSandbox(),
            dir=tmp_path / "w4_p3_dir",
            scratch_dir=tmp_path / "w4_p3_scratch",
            warm_size=0,
        ) as pool:
            parent = await pool.acquire()
            await pool.pause()
            assert parent.instance.paused is True
            children = await parent.fork(1)
            assert pool._paused is False
            assert parent.instance.paused is False
            assert children[0].instance.paused is False
            await pool.resume()
            await children[0].close()
            await parent.close()

        # 4. pause() -> warm() / prefetch() -> resume() only unpauses actually-paused instances.
        async with EnvPool(
            "python_sandbox",
            num_envs=3,
            sandbox=_StrictPausableSandbox(),
            dir=tmp_path / "w4_p4_dir",
            scratch_dir=tmp_path / "w4_p4_scratch",
            warm_size=1,
        ) as pool:
            await pool.pause()
            first_warm = pool._warm_standby[0]
            assert first_warm.paused is True
            await pool.warm(2)
            assert len(pool._warm_standby) == 2
            assert pool._warm_standby[1].paused is False
            await pool.prefetch([{}, {}, {}])
            assert len(pool._warm_standby) == 3
            await pool.resume()
            assert pool._paused is False
            assert all(not inst.paused for inst in pool._warm_standby)

        # 5. Releasing a paused session skips recycling/reset and closes cleanly.
        async with EnvPool(
            "python_sandbox",
            num_envs=2,
            sandbox=_StrictPausableSandbox(),
            dir=tmp_path / "w4_p5_dir",
            scratch_dir=tmp_path / "w4_p5_scratch",
            warm_size=1,
        ) as pool:
            sess = await pool.acquire()
            inst = sess.instance
            await pool.pause()
            assert inst.paused is True
            await sess.close()
            assert inst.reset_calls == 0
            assert inst._alive is False
            await pool.resume()
            assert pool._paused is False

        # 6. Partial pause failure rolls back already-paused instances atomically.
        created_instances.clear()
        fail_pause_on_instance_idx.clear()
        async with EnvPool(
            "python_sandbox",
            num_envs=2,
            sandbox=_StrictPausableSandbox(),
            dir=tmp_path / "w4_p6_dir",
            scratch_dir=tmp_path / "w4_p6_scratch",
            warm_size=0,
        ) as pool:
            s1 = await pool.acquire()
            s2 = await pool.acquire()
            fail_pause_on_instance_idx.append(len(created_instances))
            with pytest.raises(RuntimeError, match="Simulated pause failure"):
                await pool.pause()
            assert pool._paused is False
            assert s1.instance.paused is False
            assert s2.instance.paused is False
            await s1.close()
            await s2.close()
        fail_pause_on_instance_idx.clear()

        # 7. Vector mode: pause() offloads _vec_env; acquire() auto-resumes (calls onload()).
        offload_log: list[str] = []

        @EnvRegistry.register(
            "w4_offload_vec", mode="vector", sandbox="venv", force=True
        )
        class _OffloadVecEnv:
            def __init__(self, num_envs: int = 1, **_kw):
                self.num_envs = num_envs

            def offload(self):
                offload_log.append("offload")

            def onload(self):
                offload_log.append("onload")

            def reset(self):
                return {"v": [0] * self.num_envs}, {}

            def step(self, actions):
                return (
                    {"v": [1] * self.num_envs},
                    [1.0] * self.num_envs,
                    [False] * self.num_envs,
                    [False] * self.num_envs,
                    {},
                )

            def close(self):
                pass

        try:
            async with EnvPool("w4_offload_vec", num_envs=1) as vec_pool:
                await vec_pool.pause()
                assert offload_log == ["offload"]
                lane = await vec_pool.acquire()
                assert vec_pool._paused is False
                assert offload_log == ["offload", "onload"]
                await lane.close()
        finally:
            EnvRegistry.unregister("w4_offload_vec")

    try:
        asyncio.run(_check_strict_pause_lifecycle())
    finally:
        SandboxRegistry.unregister("w4_strict_pausable")

    # F1 (part 2): Live Docker ContainerSandbox check when Docker + native-arch image are present.
    if ContainerSandbox.probe().available:
        import platform

        arch_map = {
            "x86_64": "amd64",
            "amd64": "amd64",
            "aarch64": "arm64",
            "arm64": "arm64",
        }
        host_arch = arch_map.get(platform.machine().lower(), platform.machine().lower())
        img_proc = subprocess.run(
            ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"],
            capture_output=True,
            text=True,
            check=False,
        )
        docker_img: str | None = None
        for line in img_proc.stdout.splitlines():
            cand = line.strip()
            if not cand or "<none>" in cand:
                continue
            arch_proc = subprocess.run(
                ["docker", "image", "inspect", "-f", "{{.Architecture}}", cand],
                capture_output=True,
                text=True,
                check=False,
            )
            if arch_proc.returncode == 0 and arch_proc.stdout.strip() == host_arch:
                docker_img = cand
                break
        if docker_img is not None:

            async def _check_live_docker_pause() -> None:
                async with EnvPool(
                    "python_sandbox",
                    num_envs=2,
                    sandbox=ContainerSandbox(image=docker_img),
                    dir=tmp_path / "w4_docker_dir",
                    scratch_dir=tmp_path / "w4_docker_scratch",
                    warm_size=1,
                    envd_binary=None,
                ) as dpool:
                    standby = dpool._warm_standby[0]
                    await dpool.pause()
                    assert await standby.health() is False
                    # Idempotent ContainerSandbox pause/resume calls do not fail.
                    await standby.pause()
                    # Warming a second container while paused + resume() must not crash.
                    await dpool.warm(2)
                    await dpool.resume()
                    assert await standby.health() is True
                    # Pause again, then acquire() must auto-resume standby before exec.
                    await dpool.pause()
                    assert await standby.health() is False
                    sess = await dpool.acquire()
                    assert await sess.instance.health() is True
                    res = await sess.exec("echo DOCKER_PAUSE_OK")
                    assert res.exit_code == 0 and "paused" not in res.stderr.lower()
                    await sess.instance.resume()
                    await sess.close()

            asyncio.run(_check_live_docker_pause())

    # F3: _SubprocessVectorEnv._write_exact handles short writes and large payloads (> 512 KiB).
    class _ChunkedRawFile:
        def __init__(self, chunk_size: int = 17) -> None:
            self.chunk_size = chunk_size
            self.buf = bytearray()
            self.calls = 0

        def write(self, data: memoryview) -> int:
            self.calls += 1
            n = min(len(data), self.chunk_size)
            self.buf.extend(data[:n])
            return n

    fake_sub = _SubprocessVectorEnv.__new__(_SubprocessVectorEnv)
    fake_raw = _ChunkedRawFile(chunk_size=17)
    fake_sub._w_file = fake_raw
    payload_bytes = bytes(range(256)) * 4
    fake_sub._write_exact(payload_bytes)
    assert bytes(fake_raw.buf) == payload_bytes
    assert fake_raw.calls > 1

    # Also round-trip a > 512 KiB payload through a real _SubprocessVectorEnv pipe.
    big_mod_dir = tmp_path / "w4_big_vec"
    big_mod_dir.mkdir()
    (big_mod_dir / "w4_big_mod.py").write_text(
        "class BigPipeEnv:\n"
        "    def __init__(self, num_envs=1):\n"
        "        self.num_envs = num_envs\n"
        "    def reset(self):\n"
        "        return {'blob': b'A' * (600 * 1024)}, {}\n"
        "    def step(self, action):\n"
        "        return {'n': len(action['blob'])}, [1.0], [False], [False], {}\n"
        "    def close(self):\n"
        "        pass\n",
        encoding="utf-8",
    )
    prev_pp = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = (
        f"{big_mod_dir}:{prev_pp}" if prev_pp else str(big_mod_dir)
    )
    try:
        sub_env = _SubprocessVectorEnv(
            python_executable=Path(sys.executable),
            loader_spec="w4_big_mod:BigPipeEnv",
            num_envs=1,
            env_cfg={},
        )
        try:
            obs, _ = sub_env.reset()
            assert len(obs["blob"]) == 600 * 1024
            next_obs, _, _, _, _ = sub_env.step({"blob": b"B" * (600 * 1024)})
            assert next_obs == {"n": 600 * 1024}
        finally:
            sub_env.close()
    finally:
        if prev_pp is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = prev_pp


def test_remote_acquire_fork_close_race_and_action_shape_validation(tmp_path: Path):
    """Wave-5 F2, F3, F4: remote acquire/fork vs close lease cleanup, action slicing/chunk validation."""
    import numpy as np

    from rlinf.envs.pool.ray_pool import DistributedEnvPoolBackend

    # F2: Concurrent remote acquire() and fork() racing with EnvPool.close() must raise
    # RuntimeError (not AssertionError) and release every granted server-side lease.
    async def _check_remote_close_races() -> None:
        # 1. Concurrent remote acquire() vs close()
        srv_pool = EnvPool(
            "python_sandbox",
            num_envs=2,
            sandbox=VenvSandbox(),
            dir=tmp_path / "w5_acq_dir",
            scratch_dir=tmp_path / "w5_acq_scratch",
            warm_size=0,
        )
        server = EnvServer(srv_pool, host="127.0.0.1", port=0, lease_ttl_s=60.0)
        acq_entered = asyncio.Event()
        acq_release = asyncio.Event()
        orig_acquire = srv_pool.acquire

        async def _gated_acquire(*args, **kwargs):
            sess = await orig_acquire(*args, **kwargs)
            acq_entered.set()
            await acq_release.wait()
            return sess

        srv_pool.acquire = _gated_acquire  # type: ignore[method-assign]
        async with server:
            remote = EnvPool("python_sandbox", num_envs=2, endpoint=server.url)
            await remote.start()
            acq_task = asyncio.create_task(remote.acquire())
            await asyncio.wait_for(acq_entered.wait(), timeout=5.0)
            close_task = asyncio.create_task(remote.close())
            await asyncio.sleep(0.05)
            acq_release.set()
            with pytest.raises(RuntimeError, match="closed during acquire"):
                await acq_task
            await close_task
            assert len(server._leases) == 0
            assert len(srv_pool._active_sessions) == 0
            assert srv_pool._available_permits == 2

        # 2. Concurrent remote fork(2) vs close()
        srv_pool2 = EnvPool(
            "python_sandbox",
            num_envs=3,
            sandbox=VenvSandbox(),
            dir=tmp_path / "w5_fork_dir",
            scratch_dir=tmp_path / "w5_fork_scratch",
            warm_size=0,
        )
        server2 = EnvServer(srv_pool2, host="127.0.0.1", port=0, lease_ttl_s=60.0)
        async with server2:
            remote2 = EnvPool("python_sandbox", num_envs=3, endpoint=server2.url)
            await remote2.start()
            parent = await remote2.acquire()
            server_parent = server2._leases[parent.session_id]
            fork_entered = asyncio.Event()
            fork_release = asyncio.Event()
            orig_fork = server_parent.fork

            async def _gated_fork(n: int):
                children = await orig_fork(n)
                fork_entered.set()
                await fork_release.wait()
                return children

            server_parent.fork = _gated_fork  # type: ignore[method-assign]
            fork_task = asyncio.create_task(parent.fork(2))
            await asyncio.wait_for(fork_entered.wait(), timeout=5.0)
            close_task2 = asyncio.create_task(remote2.close())
            await asyncio.sleep(0.05)
            fork_release.set()
            with pytest.raises(RuntimeError, match="closed during fork"):
                await fork_task
            await close_task2
            assert len(server2._leases) == 0
            assert len(srv_pool2._active_sessions) == 0
            assert srv_pool2._available_permits == 3

    asyncio.run(_check_remote_close_races())

    # F3: _slice_shard_actions rejects str/bytes/bytearray instead of slicing characters across shards.
    for bad_action in (
        "eval",
        b"bytes",
        bytearray(b"ab"),
        {"actions": torch.zeros((4, 2)), "mode": "eval"},
    ):
        with pytest.raises(TypeError, match="Expected batch actions"):
            DistributedEnvPoolBackend._slice_shard_actions(bad_action, 2, [2, 2])
        with pytest.raises(TypeError, match="Expected batch actions"):
            DistributedEnvPoolBackend._slice_shard_actions(bad_action, 1, [4])

    # F4: chunk_step validates ndim >= 2 and non-empty chunks for both Tensor and ndarray.
    @EnvRegistry.register("w5_chunk_val_vec", mode="vector", sandbox="venv", force=True)
    class _ChunkValVecEnv:
        def __init__(self, num_envs: int = 2, **_kw):
            self.num_envs = num_envs

        def reset(self):
            return {"s": torch.zeros((self.num_envs, 1))}, {}

        def step(self, actions):
            done = torch.zeros(self.num_envs, dtype=torch.bool)
            return (
                {"s": torch.ones((self.num_envs, 1))},
                torch.ones(self.num_envs),
                done,
                done.clone(),
                {},
            )

        def close(self):
            pass

    try:
        with EnvPool("w5_chunk_val_vec", num_envs=2).sync() as vpool:
            vpool.reset()
            with pytest.raises(ValueError, match="shape \\[num_envs, chunk_size"):
                vpool.chunk_step(torch.ones((2,)))
            with pytest.raises(ValueError, match="shape \\[num_envs, chunk_size"):
                vpool.chunk_step(np.ones((2,), dtype=np.float32))
            with pytest.raises(ValueError, match="at least one action step"):
                vpool.chunk_step(torch.ones((2, 0, 1)))
            with pytest.raises(ValueError, match="at least one action step"):
                vpool.chunk_step([])
    finally:
        EnvRegistry.unregister("w5_chunk_val_vec")


@pytest.mark.placement
def test_wave6_readonly_reset_ray_chunk_step_close_recovery_container_pause_and_prefetch(
    tmp_path: Path,
):
    """Wave-6 F2-F8: non-root 0555 reset, Ray session chunk_step & prefetch, close recovery, paused ContainerSandbox, pre-start pause."""
    import shutil
    import subprocess
    import tempfile

    from rlinf.envs import ContainerSandbox
    from rlinf.envs.pool.ray_pool import DistributedEnvPoolBackend
    from rlinf.envs.sandbox.envd import EnvdClient
    from rlinf.scheduler import Cluster, NodePlacementStrategy

    # F2 (part 1): CoWWorkspaceMixin.clear_directory & remove_workspace clear 0555 dirs even as non-root.
    py_clear_code = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "from rlinf.envs.sandbox.base import CoWWorkspaceMixin\n"
        "root = Path(sys.argv[1])\n"
        "ext = root / 'ext_ro'\n"
        "ext.mkdir()\n"
        "(ext / 'keep.txt').write_text('keep', encoding='utf-8')\n"
        "os.chmod(ext / 'keep.txt', 0o444)\n"
        "os.chmod(ext, 0o555)\n"
        "ws = root / 'ws'\n"
        "ws.mkdir()\n"
        "ro = ws / 'ro_cache' / 'nested'\n"
        "ro.mkdir(parents=True)\n"
        "(ro / 'pkg.go').write_text('secret', encoding='utf-8')\n"
        "os.chmod(ro / 'pkg.go', 0o444)\n"
        "os.chmod(ro, 0o555)\n"
        "os.chmod(ws / 'ro_cache', 0o555)\n"
        "os.symlink(ext, ws / 'ext_link')\n"
        "CoWWorkspaceMixin.clear_directory(ws)\n"
        "assert list(ws.iterdir()) == [], f'leftover: {list(ws.iterdir())}'\n"
        "assert (ext / 'keep.txt').read_text(encoding='utf-8') == 'keep'\n"
        "ro2 = ws / 'ro2'\n"
        "ro2.mkdir()\n"
        "(ro2 / 'a').write_text('x', encoding='utf-8')\n"
        "os.chmod(ro2 / 'a', 0o444)\n"
        "os.chmod(ro2, 0o555)\n"
        "CoWWorkspaceMixin.remove_workspace(ws)\n"
        "assert not ws.exists()\n"
        "os.chmod(ext, 0o700)\n"
        "os.chmod(ext / 'keep.txt', 0o600)\n"
        "print('NONROOT_COW_OK')\n"
    )
    cow_tmp = Path(tempfile.mkdtemp(prefix="rlinf-w6-cow-", dir="/tmp"))
    try:
        popen_kw: dict = {}
        if os.geteuid() == 0:
            os.chmod(cow_tmp, 0o777)
            popen_kw["user"] = 65534
        res_cow = subprocess.run(
            [sys.executable, "-c", py_clear_code, str(cow_tmp)],
            capture_output=True,
            text=True,
            timeout=30,
            **popen_kw,
        )
        assert res_cow.returncode == 0, f"{res_cow.stdout}\n{res_cow.stderr}"
        assert "NONROOT_COW_OK" in res_cow.stdout
    finally:
        shutil.rmtree(cow_tmp, ignore_errors=True)

    # F2 (part 2): Live Rust rlinf-envd reset as non-root removes 0555 dir without touching external symlink target.
    cargo = shutil.which("cargo")
    cargo_toml = (
        Path(__file__).resolve().parents[2]
        / "rlinf"
        / "envs"
        / "sandbox"
        / "envd"
        / "Cargo.toml"
    )
    if cargo and cargo_toml.is_file():
        envd_run_tmp = Path(tempfile.mkdtemp(prefix="rlinf-w6-envd-", dir="/tmp"))
        envd_target = envd_run_tmp / "target"
        try:
            subprocess.run(
                [
                    cargo,
                    "build",
                    "--manifest-path",
                    str(cargo_toml),
                    "--target-dir",
                    str(envd_target),
                    "--locked",
                    "--offline",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            envd_bin = envd_target / "debug" / "rlinf-envd"
            assert envd_bin.is_file()
            envd_ws = envd_run_tmp / "ws"
            envd_ext = envd_run_tmp / "ext_ro"
            envd_ws.mkdir(parents=True)
            envd_ext.mkdir(parents=True)
            (envd_ext / "keep.txt").write_text("ext_keep", encoding="utf-8")
            uds_path = envd_run_tmp / "envd.sock"
            envd_popen_kw: dict = {}
            if os.geteuid() == 0:
                os.chmod(envd_run_tmp, 0o777)
                os.chmod(envd_target, 0o755)
                os.chmod(envd_target / "debug", 0o755)
                os.chmod(envd_bin, 0o755)
                os.chmod(envd_ws, 0o777)
                os.chmod(envd_ext, 0o755)
                envd_popen_kw["user"] = 65534
            envd_proc = subprocess.Popen(
                [str(envd_bin), "--uds", str(uds_path), "--workspace", str(envd_ws)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **envd_popen_kw,
            )
            try:

                async def _check_envd_ro_reset() -> None:
                    cli = EnvdClient(uds_path)
                    assert await cli.wait_ready(timeout_s=5.0)
                    r1 = await cli.exec(
                        f"mkdir -p ro_cache/sub && echo secret_ep1 > ro_cache/sub/data.txt "
                        f"&& chmod 0444 ro_cache/sub/data.txt && chmod 0555 ro_cache/sub && chmod 0555 ro_cache "
                        f"&& ln -s {envd_ext} ext_link"
                    )
                    assert r1.exit_code == 0, r1.stderr
                    await cli.reset()
                    r2 = await cli.exec("ls -A")
                    assert r2.exit_code == 0 and r2.stdout.strip() == "", (
                        f"Expected empty workspace after reset, got {r2.stdout!r}"
                    )
                    assert (envd_ext / "keep.txt").read_text(
                        encoding="utf-8"
                    ) == "ext_keep"
                    await cli.shutdown()

                asyncio.run(_check_envd_ro_reset())
            finally:
                envd_proc.terminate()
                try:
                    envd_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    envd_proc.kill()
                    envd_proc.wait(timeout=5)
        finally:
            shutil.rmtree(envd_run_tmp, ignore_errors=True)

    # F3 & F6: DistributedEnvPoolBackend session-mode chunk_step honors active batch_size
    # and prefetch() balances no-affinity tasks across all shards in parallel.
    async def _check_ray_chunk_step_and_prefetch() -> None:
        cluster = Cluster(num_nodes=1)
        backend = DistributedEnvPoolBackend(
            env_name="python_sandbox",
            num_envs=4,
            cluster=cluster,
            placement=NodePlacementStrategy([0, 0]),
            sandbox=VenvSandbox(),
            env_dir=tmp_path / "w6_ray_dir",
            scratch_dir=tmp_path / "w6_ray_scratch",
            warm_size=0,
        )
        await backend.start()
        try:
            # F3: Session-mode chunk_step fails fast on the driver with NotImplementedError
            # without dispatching to Ray workers or mutating permit accounting.
            with pytest.raises(NotImplementedError, match="chunk_step"):
                await backend.chunk_step(torch.zeros((4, 2, 1)))
            assert backend._batch_active is False
            assert sum(backend._shard_batch) == 0

            await backend.reset(batch_size=2)
            assert sum(backend._shard_batch) == 2
            with pytest.raises(NotImplementedError, match="chunk_step"):
                await backend.chunk_step(torch.zeros((2, 2, 1)))
            assert sum(backend._shard_batch) == 2
            await backend.release_batch_sessions()

            # F6: prefetch() distributes 4 no-affinity tasks evenly (2 per shard), not all to rank 0.
            recorded: dict[int, int] = {}
            orig_exec_on = backend._group.execute_on

            class _SpyHandle:
                def __init__(self, rank: int, inner):
                    self._rank = rank
                    self._inner = inner

                def prefetch_shard(self, shard_tasks):
                    recorded[self._rank] = len(shard_tasks)
                    return self._inner.prefetch_shard(shard_tasks)

            backend._group.execute_on = lambda rank, **kw: _SpyHandle(
                rank, orig_exec_on(rank, **kw)
            )
            await backend.prefetch([{}, {}, {}, {}])
            assert recorded == {0: 2, 1: 2}
        finally:
            await backend.close()

    asyncio.run(_check_ray_chunk_step_and_prefetch())

    # F4: EnvPool.close() recovers cleanly even when vec_env.close() raises.
    @EnvRegistry.register("w6_bad_close_vec", mode="vector", sandbox="venv", force=True)
    class _BadCloseVecEnv:
        def __init__(self, num_envs: int = 1, **_kw):
            self.num_envs = num_envs

        def reset(self):
            return {"v": [0] * self.num_envs}, {}

        def step(self, actions):
            return {"v": [1]}, [1.0], [False], [False], {}

        def close(self):
            raise RuntimeError("boom during vec_env.close")

    try:

        async def _check_close_recovery() -> None:
            pool = EnvPool("w6_bad_close_vec", num_envs=1)
            await pool.start()
            await pool.close()
            assert pool._started is False
            assert pool._vec_env is None
            await pool.start()
            obs, _ = await pool.reset()
            assert obs == {"v": [0]}
            await pool.close()

        asyncio.run(_check_close_recovery())
    finally:
        EnvRegistry.unregister("w6_bad_close_vec")

    # F5: Paused ContainerSandbox fails fast on exec/put_file/get_file/reset without hanging on envd.
    sb = ContainerSandbox(image="python:3.11-slim")
    sb._started = True
    sb._alive = True
    sb._paused = True
    sb.instance_id = "paused-sb"
    sb.workdir = tmp_path

    async def _check_paused_container_failfast() -> None:
        with pytest.raises(RuntimeError, match="is paused"):
            await sb.exec("echo hi")
        with pytest.raises(RuntimeError, match="is paused"):
            await sb.put_file("a.txt", b"x")
        with pytest.raises(RuntimeError, match="is paused"):
            await sb.get_file("a.txt")
        with pytest.raises(RuntimeError, match="is paused"):
            await sb.reset()

    asyncio.run(_check_paused_container_failfast())

    # F8: EnvPool.pause() before start() syncs remote server and is a clean no-op locally.
    async def _check_prestart_pause() -> None:
        local_unstarted = EnvPool(
            "python_sandbox",
            num_envs=1,
            sandbox=VenvSandbox(),
            dir=tmp_path / "w6_p_local_dir",
            scratch_dir=tmp_path / "w6_p_local_scratch",
            warm_size=0,
        )
        await local_unstarted.pause()
        assert local_unstarted._started is False
        assert local_unstarted._paused is False

        srv_pool = EnvPool(
            "python_sandbox",
            num_envs=1,
            sandbox=VenvSandbox(),
            dir=tmp_path / "w6_p_srv_dir",
            scratch_dir=tmp_path / "w6_p_srv_scratch",
            warm_size=0,
        )
        server = EnvServer(srv_pool, host="127.0.0.1", port=0)
        async with server:
            cli = EnvPool("python_sandbox", num_envs=1, endpoint=server.url)
            try:
                await cli.pause()
                assert cli._started is True
                assert cli._paused is True
                assert srv_pool._paused is True
                await cli.resume()
                assert cli._paused is False
                assert srv_pool._paused is False
            finally:
                await cli.close()

    asyncio.run(_check_prestart_pause())


def test_wave8_nonroot_container_envd_exec_tunnel_behavior_and_bwrap(
    tmp_path: Path, monkeypatch
):
    """Wave-8 M4, m7, m8, m9: non-root ContainerSandbox, BehaviorEnv serve config, envd exec/tunnel, bwrap probe."""
    import platform as platform_mod
    import shutil
    import subprocess
    import tempfile
    import time

    from aiohttp import web

    from rlinf.envs import EnvServeConfig
    from rlinf.envs.sandbox import BwrapSandbox, ContainerSandbox
    from rlinf.envs.sandbox.base import LeaseSpec
    from rlinf.envs.sandbox.envd import EnvdClient

    # m7: BehaviorEnv YAML preserves total_num_envs and tolerates worker_info=None.
    repo_root = Path(__file__).resolve().parents[2]
    behavior_yaml = (
        repo_root / "examples" / "embodiment" / "config" / "behavior_ppo_openpi.yaml"
    )
    if behavior_yaml.is_file():
        serve_cfg = EnvServeConfig.from_yaml(behavior_yaml)
        assert "total_num_envs" in serve_cfg.env_cfg
        assert (
            serve_cfg.env_cfg["total_num_envs"]
            == serve_cfg.num_envs * serve_cfg.total_num_processes
        )

    # m9: BwrapSandbox.probe() passes the runtime --bind <dir> /workspace --chdir /workspace flags.
    seen_bwrap_argv: list[list[str]] = []

    def _fake_bwrap_run(argv, **_kw):
        seen_bwrap_argv.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/bwrap" if name == "bwrap" else None
    )
    monkeypatch.setattr(subprocess, "run", _fake_bwrap_run)
    bwrap_caps = BwrapSandbox.probe()
    assert bwrap_caps.available is True
    assert seen_bwrap_argv and "--bind" in seen_bwrap_argv[0]
    assert "/workspace" in seen_bwrap_argv[0]
    assert "--chdir" in seen_bwrap_argv[0]
    monkeypatch.undo()

    # m8: rlinf-envd handle_exec does not hang past timeout_ms on setsid grandchildren,
    # and handle_tunnel completes HTTP/1.1 keep-alive responses immediately.
    envd_bin: Path | None = None
    cargo_bin = shutil.which("cargo")
    envd_manifest = repo_root / "rlinf" / "envs" / "sandbox" / "envd" / "Cargo.toml"
    if cargo_bin is not None and envd_manifest.is_file():
        target_dir = tmp_path / "envd_target"
        build = subprocess.run(
            [
                cargo_bin,
                "build",
                "--manifest-path",
                str(envd_manifest),
                "--target-dir",
                str(target_dir),
                "--locked",
                "--offline",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert build.returncode == 0, f"cargo build failed:\n{build.stderr}"
        envd_bin = target_dir / "debug" / "rlinf-envd"
        assert envd_bin.is_file()

        # Run live rlinf-envd daemon for m8 checks.
        uds_dir = Path(tempfile.mkdtemp(prefix="rlinf-w8-ed-", dir="/tmp"))
        ws_dir = tmp_path / "envd_ws"
        ws_dir.mkdir()
        uds_path = uds_dir / "envd.sock"
        daemon = subprocess.Popen(
            [str(envd_bin), "--uds", str(uds_path), "--workspace", str(ws_dir)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:

            async def _check_envd_m8() -> None:
                client = EnvdClient(uds_path)
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if uds_path.exists() and await client.health():
                        break
                    await asyncio.sleep(0.05)
                assert await client.health()

                # Detached setsid grandchild must NOT hang exec past timeout_s.
                t0 = time.monotonic()
                res = await client.exec(
                    'setsid sh -c "sleep 6" & echo parent-done',
                    timeout_s=0.3,
                )
                elapsed = time.monotonic() - t0
                assert elapsed < 1.5, f"setsid exec hung for {elapsed:.2f}s"
                assert res.exit_code == 0
                assert "parent-done" in res.stdout

                # HTTP/1.1 keep-alive tunnel response must return immediately (not wait timeout_s).
                app = web.Application()

                async def _ping(_req: web.Request) -> web.Response:
                    return web.Response(text="pong")

                app.router.add_get("/ping", _ping)
                runner = web.AppRunner(app)
                await runner.setup()
                site = web.TCPSite(runner, "127.0.0.1", 0)
                await site.start()
                port = int(site._server.sockets[0].getsockname()[1])
                try:
                    t1 = time.monotonic()
                    raw = await client.tunnel(
                        port,
                        b"GET /ping HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
                        timeout_s=3.0,
                    )
                    tunnel_elapsed = time.monotonic() - t1
                    assert tunnel_elapsed < 0.8, (
                        f"HTTP/1.1 keep-alive tunnel stalled {tunnel_elapsed:.2f}s"
                    )
                    assert b"200 OK" in raw and raw.endswith(b"pong")
                finally:
                    await runner.cleanup()

            asyncio.run(_check_envd_m8())
        finally:
            daemon.terminate()
            try:
                daemon.wait(timeout=3)
            except subprocess.TimeoutExpired:
                daemon.kill()
                daemon.wait(timeout=3)
            shutil.rmtree(uds_dir, ignore_errors=True)

    # M4: ContainerSandbox works with a non-root OCI image (USER 1000:1000) + rlinf-envd.
    docker_bin = shutil.which("docker")
    if docker_bin is not None and envd_bin is not None:
        info = subprocess.run(
            [docker_bin, "info"], capture_output=True, text=True, check=False
        )
        if info.returncode == 0:
            host_arch = {
                "x86_64": "amd64",
                "aarch64": "arm64",
                "arm64": "arm64",
            }.get(platform_mod.machine().lower(), platform_mod.machine().lower())
            imgs = subprocess.run(
                [docker_bin, "images", "--format", "{{.Repository}}:{{.Tag}}"],
                capture_output=True,
                text=True,
                check=False,
            )
            base_image: str | None = None
            for cand in imgs.stdout.splitlines():
                if not cand or "<none>" in cand:
                    continue
                arch_p = subprocess.run(
                    [docker_bin, "image", "inspect", "-f", "{{.Architecture}}", cand],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if arch_p.returncode == 0 and arch_p.stdout.strip() == host_arch:
                    base_image = cand
                    break
            if base_image is not None:
                tag = f"rlinf-w8-nonroot-{os.getpid()}:test"
                ctx_dir = tmp_path / "nonroot_ctx"
                ctx_dir.mkdir()
                (ctx_dir / "Dockerfile").write_text(
                    f"FROM {base_image}\nUSER 1000:1000\n",
                    encoding="utf-8",
                )
                build_img = subprocess.run(
                    [docker_bin, "build", "-q", "-t", tag, str(ctx_dir)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert build_img.returncode == 0, (
                    f"docker build failed: {build_img.stderr}"
                )
                if build_img.returncode == 0:
                    try:

                        async def _check_nonroot_container() -> None:
                            sb = ContainerSandbox(image=tag)
                            lease = LeaseSpec(
                                lease_id="w8_nonroot",
                                scratch_root=tmp_path / "nonroot_scratch",
                                envd_binary=envd_bin,
                            )
                            await sb.start(lease=lease)
                            try:
                                uid_res = await sb.exec("id -u")
                                assert uid_res.exit_code == 0
                                assert uid_res.stdout.strip() == "1000"
                                await sb.put_file("hello.txt", b"nonroot-ok\n")
                                assert await sb.get_file("hello.txt") == b"nonroot-ok\n"
                                w_res = await sb.exec(
                                    "echo append >> /workspace/hello.txt"
                                )
                                assert w_res.exit_code == 0
                                assert (
                                    await sb.get_file("hello.txt")
                                    == b"nonroot-ok\nappend\n"
                                )
                            finally:
                                await sb.close()

                        asyncio.run(_check_nonroot_container())
                    finally:
                        subprocess.run(
                            [docker_bin, "rmi", "-f", tag],
                            capture_output=True,
                            check=False,
                        )


def test_wave9_custom_dir_serve_subprocess_hang_close_and_scalar_chunk_step(
    tmp_path: Path,
):
    """Wave-9 M4, M5, m8: custom --dir serve config, hung subprocess vector close timeout, 0-D scalar chunk_step."""
    import sys
    import time

    from rlinf.envs import EnvServeConfig
    from rlinf.envs.pool.pool import _SubprocessVectorEnv

    # M4: External manifest installed under custom --dir parses with total_num_envs.
    src_dir = tmp_path / "src_w9_custom"
    src_dir.mkdir()
    (src_dir / "manifest.yaml").write_text(
        "name: w9_custom_dir_env\nmode: vector\nsandbox: venv\nloader: dummy_mod:make_env\n",
        encoding="utf-8",
    )
    custom_dir = tmp_path / "custom_rlinf_dir"
    installer = EnvInstaller(env_dir=custom_dir)
    installer.execute(installer.resolve_plan(str(src_dir), sandbox=VenvSandbox()))
    cfg_yaml = tmp_path / "w9_serve.yaml"
    cfg_yaml.write_text(
        "env:\n  train:\n    env_type: w9_custom_dir_env\n    total_num_envs: 4\n",
        encoding="utf-8",
    )
    serve_cfg = EnvServeConfig.from_yaml(cfg_yaml, dir_override=str(custom_dir))
    assert serve_cfg.env_name == "w9_custom_dir_env"
    assert serve_cfg.num_envs == 4
    assert "total_num_envs" not in serve_cfg.env_cfg

    # M5: _SubprocessVectorEnv.close() terminates a hung child within its timeout instead of deadlocking.
    mod_dir = tmp_path / "w9_hung_mod"
    mod_dir.mkdir()
    (mod_dir / "hung_vec_env.py").write_text(
        "import time\n"
        "class _HungEnv:\n"
        "    def __init__(self, num_envs=1):\n"
        "        self.num_envs = num_envs\n"
        "    def reset(self):\n"
        "        return {'v': [0]}, {}\n"
        "    def step(self, actions):\n"
        "        return {'v': [1]}, [1.0], [False], [False], {}\n"
        "    def close(self):\n"
        "        time.sleep(30)\n"
        "def make_env(num_envs=1):\n"
        "    return _HungEnv(num_envs=num_envs)\n",
        encoding="utf-8",
    )
    prev_py = os.environ.get("PYTHONPATH", "")
    sub_env = _SubprocessVectorEnv(
        python_executable=Path(sys.executable),
        loader_spec="hung_vec_env:make_env",
        num_envs=1,
        env_cfg={},
        env_vars={
            "PYTHONPATH": f"{mod_dir}:{prev_py}" if prev_py else str(mod_dir),
        },
    )
    t0 = time.monotonic()
    sub_env.close()
    elapsed = time.monotonic() - t0
    assert elapsed < 5.0, f"_SubprocessVectorEnv.close() hung for {elapsed:.2f}s"
    assert sub_env._proc.poll() is not None

    # m8: EnvPool._run_local_vec_chunk_step handles 0-D scalar reward/done tensors without IndexError.
    @EnvRegistry.register("w9_scalar_vec", mode="vector", sandbox="venv", force=True)
    class _ScalarVecEnv:
        def __init__(self, num_envs: int = 1, **_kw):
            self.num_envs = num_envs
            self.t = 0

        def reset(self):
            self.t = 0
            return {"s": torch.tensor([0.0])}, {}

        def step(self, _actions):
            self.t += 1
            return (
                {"s": torch.tensor([float(self.t)])},
                torch.tensor(float(self.t)),
                torch.tensor(self.t >= 2),
                torch.tensor(False),
                {"step": self.t},
            )

    try:

        async def _check_scalar_chunk() -> None:
            pool = EnvPool("w9_scalar_vec", num_envs=1)
            async with pool:
                await pool.reset()
                obs_list, rew, term, trunc, infos = await pool.chunk_step(
                    torch.zeros((1, 2, 1))
                )
                assert len(obs_list) == 2 and len(infos) == 2
                assert rew.shape == (1, 2)
                assert torch.equal(rew, torch.tensor([[1.0, 2.0]]))
                assert term.shape == (1, 2)
                assert torch.equal(term, torch.tensor([[False, True]]))
                assert trunc.shape == (1, 2)
                assert torch.equal(trunc, torch.tensor([[False, False]]))

        asyncio.run(_check_scalar_chunk())
    finally:
        EnvRegistry.unregister("w9_scalar_vec")


def test_wave10_ray_error_policy_seed_offset_subvec_compression_and_envd(
    tmp_path: Path,
):
    """Wave-10 C1, M2, M4, M5, m7, m8, m9: distributed ErrorPolicy.RAISE & seeds, SubVec seed proxy, YAML compression, envd env/signal/tunnel."""
    import shutil
    import subprocess
    import tempfile
    import time

    from rlinf.cli.env import EnvCLI
    from rlinf.envs import EnvServeConfig, EnvServer
    from rlinf.envs.sandbox.envd import EnvdClient

    # m7: reward=None does not raise TypeError.
    sr = EnvPool._dict_to_step_result(
        {"observation": {"x": 1}, "reward": None, "done": False}
    )
    assert sr.observation == {"x": 1} and sr.reward == 0.0 and sr.done is False

    # M5: EnvServeConfig + EnvServer.from_yaml honor YAML transport_compression, and CLI defaults to None.
    comp_yaml = tmp_path / "comp.yaml"
    comp_yaml.write_text(
        "env:\n"
        "  transport_compression: lz4\n"
        "  train:\n"
        "    env_type: python_sandbox\n"
        "    total_num_envs: 2\n"
        "    transport_compression: zstd\n",
        encoding="utf-8",
    )
    cfg = EnvServeConfig.from_yaml(comp_yaml)
    assert cfg.transport_compression == "zstd"
    srv_yaml = EnvServer.from_yaml(comp_yaml)
    assert srv_yaml._codec.compression == "zstd"
    srv_override = EnvServer.from_yaml(comp_yaml, compression="lz4")
    assert srv_override._codec.compression == "lz4"

    import argparse

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    EnvCLI.register_subparser(sub)
    parsed = parser.parse_args(["env", "serve", "--config", str(comp_yaml)])
    assert parsed.compression is None

    # M4: SyncEnvPool over _SubprocessVectorEnv exposes .seed fallback and proxies child attributes.
    mod_dir = tmp_path / "w10_subvec_mod"
    mod_dir.mkdir()
    (mod_dir / "w10_subvec.py").write_text(
        "class _Vec:\n"
        "    custom_tag = 'subvec-attr-ok'\n"
        "    def __init__(self, num_envs=1):\n"
        "        self.num_envs = num_envs\n"
        "    def reset(self):\n"
        "        return {'v': [0] * self.num_envs}, {}\n"
        "    def step(self, actions):\n"
        "        return {'v': [1] * self.num_envs}, [1.0] * self.num_envs, [False] * self.num_envs, [False] * self.num_envs, {}\n"
        "def make_vec(num_envs=1):\n"
        "    return _Vec(num_envs=num_envs)\n",
        encoding="utf-8",
    )
    prev_py = os.environ.get("PYTHONPATH", "")
    sub_py = f"{mod_dir}:{prev_py}" if prev_py else str(mod_dir)
    EnvRegistry.register(
        "w10_subvec_env",
        mode="vector",
        sandbox="venv",
        loader="w10_subvec:make_vec",
        force=True,
    )
    try:
        pool = EnvPool(
            "w10_subvec_env",
            num_envs=2,
            sandbox=VenvSandbox(env_vars={"PYTHONPATH": sub_py}),
            seed_offset=7,
        )
        sync_pool = pool.sync()
        sync_pool.start()
        try:
            assert type(pool._vec_env).__name__ == "_SubprocessVectorEnv"
            assert sync_pool.seed == 7
            assert sync_pool.custom_tag == "subvec-attr-ok"
            with pytest.raises(AttributeError):
                _ = sync_pool.nonexistent_attr_xyz
        finally:
            sync_pool.close()
    finally:
        EnvRegistry.unregister("w10_subvec_env")

    # m8 & m9: rlinf-envd exec(env=...), signal exit code (-9), and handle_tunnel total deadline.
    repo_root = Path(__file__).resolve().parents[2]
    cargo_bin = shutil.which("cargo")
    envd_manifest = repo_root / "rlinf" / "envs" / "sandbox" / "envd" / "Cargo.toml"
    if cargo_bin is not None and envd_manifest.is_file():
        target_dir = tmp_path / "w10_envd_target"
        build = subprocess.run(
            [
                cargo_bin,
                "build",
                "--manifest-path",
                str(envd_manifest),
                "--target-dir",
                str(target_dir),
                "--locked",
                "--offline",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert build.returncode == 0, f"cargo build failed:\n{build.stderr}"
        envd_bin = target_dir / "debug" / "rlinf-envd"
        uds_dir = Path(tempfile.mkdtemp(prefix="rlinf-w10-ed-", dir="/tmp"))
        ws_dir = tmp_path / "w10_envd_ws"
        ws_dir.mkdir()
        uds_path = uds_dir / "envd.sock"
        daemon = subprocess.Popen(
            [str(envd_bin), "--uds", str(uds_path), "--workspace", str(ws_dir)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:

            async def _check_envd_w10() -> None:
                client = EnvdClient(uds_path)
                assert await client.wait_ready(timeout_s=5.0)

                # m8: per-call env vars execute through rlinf-envd.
                env_res = await client.exec(
                    'printf "%s:%s" "$W10_A" "$W10_B"',
                    env={"W10_A": "alpha", "W10_B": "beta"},
                )
                assert env_res.exit_code == 0 and env_res.stdout == "alpha:beta"

                # m9a: signal termination preserves -sig exit code.
                sig_res = await client.exec("kill -9 $$")
                assert sig_res.exit_code == -9

                # m9b: trickle TCP server respects total deadline instead of per-read timeout reset.
                async def _trickle_handler(
                    _reader: asyncio.StreamReader, writer: asyncio.StreamWriter
                ) -> None:
                    try:
                        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 50\r\n\r\n")
                        await writer.drain()
                        for _ in range(12):
                            await asyncio.sleep(0.2)
                            writer.write(b"x")
                            await writer.drain()
                    except Exception:
                        pass
                    finally:
                        writer.close()

                trickle_srv = await asyncio.start_server(
                    _trickle_handler, "127.0.0.1", 0
                )
                port = int(trickle_srv.sockets[0].getsockname()[1])
                try:
                    t0 = time.monotonic()
                    raw = await client.tunnel(
                        port,
                        b"GET /trickle HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
                        timeout_s=0.6,
                    )
                    elapsed = time.monotonic() - t0
                    assert elapsed < 1.3, (
                        f"Trickle tunnel exceeded total deadline: {elapsed:.2f}s"
                    )
                    assert b"HTTP/1.1 200 OK" in raw
                finally:
                    trickle_srv.close()
                    await trickle_srv.wait_closed()

            asyncio.run(_check_envd_w10())
        finally:
            daemon.terminate()
            try:
                daemon.wait(timeout=3)
            except subprocess.TimeoutExpired:
                daemon.kill()
                daemon.wait(timeout=3)
            shutil.rmtree(uds_dir, ignore_errors=True)

    # C1 & M2: Distributed Ray EnvPool surfaces worker exceptions (without killing driver)
    # and forwards seed_offset & total_num_processes to worker shards.
    from rlinf.scheduler import Cluster

    cluster = Cluster(num_nodes=1)

    async def _check_ray_c1_m2() -> None:
        pool = EnvPool(
            "python_sandbox",
            num_envs=2,
            cluster=cluster,
            sandbox=VenvSandbox(),
            dir=tmp_path / "w10_ray_dir",
            scratch_dir=tmp_path / "w10_ray_scratch",
            seed_offset=3,
            total_num_processes=5,
        )
        async with pool:
            backend = pool._ray_backend
            assert backend is not None
            assert backend._seed_offset == 3
            assert backend._total_num_processes == 5
            assert backend._group is not None
            shard_info = (
                await backend._call_all(backend._group).start_shard().async_wait()
            )
            assert shard_info[0]["seed_offset"] == 3
            assert shard_info[0]["total_num_processes"] == 5

            sess = await pool.acquire()
            try:
                with pytest.raises(FileNotFoundError):
                    await sess.get_file("does_not_exist_w10.txt")
                # Driver and worker shard stay healthy after worker-side error.
                ok_res = await sess.exec("echo RAY_STILL_ALIVE")
                assert ok_res.exit_code == 0 and "RAY_STILL_ALIVE" in ok_res.stdout
            finally:
                await sess.close()

    asyncio.run(_check_ray_c1_m2())


def test_wave11_remote_http_and_ray_session_state_eval_tools_and_sync_close(
    tmp_path: Path,
):
    """Wave-11 M2 & m1: remote HTTP & Ray sessions forward state/evaluate/list_tools/call_tool; SyncEnvPool.close closes pre-started pools."""
    from rlinf.envs import (
        EnvServer,
        EnvSession,
        EnvState,
        EvalResult,
        ToolResult,
        ToolSchema,
    )
    from rlinf.scheduler import Cluster

    # M2 (HTTP): EnvServer + remote EnvPool forward state/evaluate/list_tools/call_tool
    # over both binary Connection and plain http-json transports.
    async def _check_http_session_parity() -> None:
        base_pool = EnvPool(
            "python_sandbox",
            num_envs=2,
            sandbox=VenvSandbox(),
            dir=tmp_path / "w11_http_dir",
            scratch_dir=tmp_path / "w11_http_scratch",
            warm_size=0,
        )
        orig_acquire = base_pool.acquire

        async def _acquire_with_handlers(task=None) -> EnvSession:
            sess = await orig_acquire(task=task)

            async def _state(s: EnvSession) -> EnvState:
                return EnvState(
                    session_id=s.session_id,
                    env_name=s.env_name,
                    sandbox=s.sandbox_name,
                    step_count=99,
                    extra={"server_side": True},
                )

            async def _eval(_s: EnvSession) -> EvalResult:
                return EvalResult(score=0.95, passed=True, details={"k": 1})

            async def _tools(_s: EnvSession) -> list[ToolSchema]:
                return [
                    ToolSchema(
                        name="grader",
                        description="grade solution",
                        input_schema={"type": "object"},
                    )
                ]

            async def _call_tool(
                s: EnvSession, name: str, arguments: dict
            ) -> ToolResult:
                if name == "grader":
                    return ToolResult(
                        content={"grade": "A", "arg": arguments.get("x")},
                        is_error=False,
                        metadata={"by": "server"},
                    )
                raise KeyError(f"Unknown tool {name!r} on EnvSession {s.session_id!r}.")

            sess._state_handler = _state
            sess._eval_handler = _eval
            sess._tools_handler = _tools
            sess._tool_call_handler = _call_tool
            return sess

        base_pool.acquire = _acquire_with_handlers  # type: ignore[method-assign]
        server = EnvServer(base_pool, host="127.0.0.1", port=0)
        async with server:
            for transport_mode in ("connection", "http-json"):
                remote = EnvPool(
                    "python_sandbox",
                    num_envs=2,
                    endpoint=server.url,
                    transport=transport_mode,
                )
                async with remote:
                    async with await remote.acquire() as rs:
                        st = await rs.state()
                        assert isinstance(st, EnvState)
                        assert st.step_count == 99 and st.extra == {"server_side": True}

                        ev = await rs.evaluate()
                        assert isinstance(ev, EvalResult)
                        assert ev.score == 0.95 and ev.passed is True
                        assert ev.details == {"k": 1}

                        tools = await rs.list_tools()
                        assert len(tools) == 1 and isinstance(tools[0], ToolSchema)
                        assert tools[0].name == "grader"

                        tr = await rs.call_tool("grader", {"x": 7})
                        assert isinstance(tr, ToolResult)
                        assert tr.content == {"grade": "A", "arg": 7}
                        assert tr.is_error is False and tr.metadata == {"by": "server"}

                        with pytest.raises(KeyError, match="Unknown tool"):
                            await rs.call_tool("missing_tool", {})

    asyncio.run(_check_http_session_parity())

    # m1: SyncEnvPool.close() closes an already-started non-local EnvPool even when _loop is None.
    prestarted = EnvPool(
        "python_sandbox",
        num_envs=1,
        sandbox=VenvSandbox(),
        dir=tmp_path / "w11_sync_dir",
        scratch_dir=tmp_path / "w11_sync_scratch",
        warm_size=0,
    )
    asyncio.run(prestarted.start())
    assert prestarted._started is True
    sp = prestarted.sync()
    assert sp._loop is None
    sp.close()
    assert prestarted._started is False

    # M2 (Distributed Ray): acquired sessions forward state/evaluate/list_tools/call_tool to worker shard.
    cluster = Cluster(num_nodes=1)

    async def _check_ray_session_parity() -> None:
        pool = EnvPool(
            "python_sandbox",
            num_envs=2,
            cluster=cluster,
            sandbox=VenvSandbox(),
            dir=tmp_path / "w11_ray_dir",
            scratch_dir=tmp_path / "w11_ray_scratch",
            warm_size=0,
        )
        async with pool:
            async with await pool.acquire() as sess:
                assert sess._state_handler is not None
                assert sess._eval_handler is not None
                assert sess._tools_handler is not None
                assert sess._tool_call_handler is not None

                await sess.step({"cmd": "echo step1"})
                st = await sess.state()
                assert isinstance(st, EnvState) and st.step_count == 1

                tools = await sess.list_tools()
                assert any(t.name == "exec" for t in tools)

                tr = await sess.call_tool("exec", {"cmd": "echo ray_tool_ok"})
                assert isinstance(tr, ToolResult) and not tr.is_error
                assert "ray_tool_ok" in str(tr.content["stdout"])

                with pytest.raises(KeyError, match="Unknown tool"):
                    await sess.call_tool("missing_ray_tool", {})

                ev = await sess.evaluate()
                assert isinstance(ev, EvalResult)

    asyncio.run(_check_ray_session_parity())


def test_wave12_workspace_uid_and_subprocess_unpicklable_methods(tmp_path: Path):
    """Per-UID 0700 default scratch root and _SubprocessVectorEnv method proxy on unpicklable simulators."""
    import stat

    from rlinf.envs.pool.pool import _SubprocessVectorEnv
    from rlinf.envs.sandbox.base import CoWWorkspaceMixin

    ws_default = CoWWorkspaceMixin.create_workspace(lease_id=f"w12-{os.getpid()}")
    try:
        assert ws_default.parent.name == f"rlinf-env-workspaces-{os.getuid()}"
        assert stat.S_IMODE(ws_default.parent.lstat().st_mode) == 0o700
    finally:
        CoWWorkspaceMixin.remove_workspace(ws_default)

    mod_dir = tmp_path / "w12_unpicklable_pkg"
    mod_dir.mkdir()
    (mod_dir / "unpicklable_sim.py").write_text(
        "import threading\n"
        "class FakeUnpicklableSim:\n"
        "    def __init__(self, num_envs=2):\n"
        "        self.num_envs = num_envs\n"
        "        self.seed = 42\n"
        "        self.sim_lock = threading.Lock()\n"
        "        self._rollout_infos = None\n"
        "    def reset(self, *args, **kwargs):\n"
        "        return {'obs': [0.0] * self.num_envs}, {}\n"
        "    def step(self, actions):\n"
        "        return {'obs': [1.0] * self.num_envs}, [0.0] * self.num_envs, [False] * self.num_envs, [False] * self.num_envs, {}\n"
        "    def capture_image(self):\n"
        "        with self.sim_lock:\n"
        "            return 'frame_from_subprocess'\n"
        "    def set_rollout_infos(self, infos):\n"
        "        with self.sim_lock:\n"
        "            self._rollout_infos = dict(infos)\n"
        "    def get_rollout_infos(self):\n"
        "        return self._rollout_infos\n"
        "def make_sim(num_envs=2, **kwargs):\n"
        "    return FakeUnpicklableSim(num_envs=num_envs)\n"
    )
    sub = _SubprocessVectorEnv(
        python_executable=Path(sys.executable),
        loader_spec="unpicklable_sim:make_sim",
        num_envs=2,
        env_cfg={},
        env_vars={"PYTHONPATH": f"{mod_dir}:{os.environ.get('PYTHONPATH', '')}"},
    )
    try:
        assert sub.seed == 42
        assert hasattr(sub, "capture_image") is True
        assert sub.capture_image() == "frame_from_subprocess"
        assert hasattr(sub, "set_rollout_infos") is True
        sub.set_rollout_infos({"step": 7})
        assert sub.get_rollout_infos() == {"step": 7}
        assert hasattr(sub, "sim_lock") is False
        assert hasattr(sub, "does_not_exist") is False
    finally:
        sub.close()
