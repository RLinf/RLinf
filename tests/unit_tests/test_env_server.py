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

"""Unit and integration tests for EnvServer, EnvClient, Sandboxes, and EnvInstaller."""

from __future__ import annotations

import asyncio
import functools
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import uuid
import warnings
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from rlinf.envs import (
    AgentEnv,
    BatchVectorEnv,
    BwrapSandbox,
    ContainerSandbox,
    Env,
    EnvClient,
    EnvManifest,
    EnvRegistry,
    EnvServer,
    EvalResult,
    IsolationLevel,
    LocalSandbox,
    LocalWorkspaceSandbox,
    NonoSandbox,
    OpenEnvAdapter,
    ProcessConfig,
    ProcessSandbox,
    ResourceSpec,
    Sandbox,
    SandboxCapabilities,
    SandboxedEnv,
    SandboxRegistry,
    SandboxSpec,
    ShardConfig,
    ShellEnv,
    SyncEnvClient,
    VectorEnv,
    register_env,
    tool,
)
from rlinf.envs.process.host import ProcessEnv
from rlinf.envs.sandbox import ExecResult
from rlinf.envs.sim.g1_mimic.constants import ACTION_DIM
from rlinf.envs.utils import get_env_attr
from rlinf.scheduler.connection.http import RPCError

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Reusable top-level test environments (importable across subprocesses & Ray)
# ---------------------------------------------------------------------------


class CounterEnv(Env):
    """Simple single-instance environment with typed methods and state cloning."""

    def __init__(self) -> None:
        self.pos = 0
        self.tag = "init"
        self.is_start = False

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, int], dict[str, Any]]:
        self.pos = int(seed or 0)
        return {"pos": self.pos}, {"is_start": self.is_start, "options": options}

    def step(
        self, action: Any
    ) -> tuple[dict[str, int], float, bool, bool, dict[str, Any]]:
        self.pos += int(action)
        return {"pos": self.pos}, float(self.pos), False, False, {"tag": self.tag}

    def set_tag(self, value: str) -> str:
        self.tag = value
        return self.tag

    def get_tag(self) -> str:
        return self.tag

    def evaluate(self, sample: dict[str, Any] | None = None) -> EvalResult:
        target = int((sample or {}).get("target", 10))
        hit = self.pos >= target
        return EvalResult(
            reward=1.0 if hit else 0.0, success=hit, info={"pos": self.pos}
        )

    def _private_secret(self) -> str:
        return "must-not-be-reachable"


class NoisyCounterEnv(CounterEnv):
    """CounterEnv emitting >128 KiB to stderr/stdout on step() to test pipe draining."""

    def step(
        self, action: Any
    ) -> tuple[dict[str, int], float, bool, bool, dict[str, Any]]:
        sys.stderr.write("x" * (130 * 1024) + "\n")
        sys.stderr.flush()
        return super().step(action)


class StoppableEvalEnv(VectorEnv):
    """VectorEnv testing cooperative request_stop(), close_env() errors, and finalize_eval_results."""

    supports_cooperative_stop = True

    def __init__(
        self,
        cfg: Any = None,
        num_envs: int = 1,
        seed_offset: int = 0,
        total_num_processes: int = 1,
        worker_info: Any = None,
    ) -> None:
        del cfg, seed_offset, total_num_processes, worker_info
        self.num_envs = int(num_envs)
        self._stop_event = threading.Event()
        self.closed = False
        self.fail_on_close = False

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        del seed
        self._stop_event.clear()
        wait_s = float((options or {}).get("block_s", 0.0))
        if wait_s > 0.0:
            interrupted = self._stop_event.wait(timeout=wait_s)
            return {"interrupted": interrupted}, {}
        return {"interrupted": False}, {}

    def step(self, action: Any):
        del action
        return {"interrupted": False}, 0.0, False, False, {}

    def request_stop(self) -> None:
        self._stop_event.set()

    def set_fail_on_close(self, fail: bool) -> None:
        self.fail_on_close = bool(fail)

    def finalize_eval_results(
        self, cfg: Any, env_results: list[dict | None], step: int | None = None
    ) -> tuple[dict[str, float], str | None]:
        cfg_obj = cfg if isinstance(cfg, DictConfig) else OmegaConf.create(cfg)
        return {"count": float(len(env_results)), "step": float(step or 0)}, str(
            cfg_obj.env.eval.env_type
        )

    def close(self) -> None:
        self.closed = True
        if self.fail_on_close:
            raise RuntimeError("robot park timeout")


class StatefulSandboxEnv(SandboxedEnv):
    """Python Env paired with a non-venv sandbox supporting get_state/load_state."""

    def __init__(self) -> None:
        self.counter = 0

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        del options
        self.counter = int(seed or 0)
        return {"counter": self.counter}, {}

    def step(self, action: Any):
        self.counter += int(action)
        return {"counter": self.counter}, float(self.counter), False, False, {}

    def get_state(self) -> dict[str, int]:
        return {"counter": self.counter}

    def load_state(self, state: dict[str, int]) -> None:
        self.counter = int(state["counter"])


class TrackingWorkspaceSandbox(LocalWorkspaceSandbox):
    """In-memory-tracked local workspace sandbox verifying fork, cleanup, and task options."""

    name = "tracking_ws"
    created_instances: list[TrackingWorkspaceSandbox] = []

    @classmethod
    def probe(cls) -> SandboxCapabilities:
        return SandboxCapabilities(isolation="none", available=True)

    async def start(
        self, manifest: EnvManifest | None = None, spec: SandboxSpec | None = None
    ) -> TrackingWorkspaceSandbox:
        self._require_unstarted()
        resolved = self._resolve_spec(manifest, spec)
        self.captured_task = dict(resolved.task)
        self._init_local_workspace(resolved)
        type(self).created_instances.append(self)
        return self

    async def exec(
        self,
        command: Any,
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        del timeout_s, cwd, env
        self._require_alive()
        text = command if isinstance(command, str) else " ".join(command)
        return ExecResult(exit_code=0, stdout=text, stderr="")


class VectorSimEnv(VectorEnv):
    """Batched GPU/CPU tensor environment mimicking an embodied simulator."""

    supports_cooperative_stop = True

    def __init__(
        self,
        cfg: Any = None,
        num_envs: int = 4,
        seed_offset: int = 0,
        total_num_processes: int = 1,
        worker_info: Any = None,
    ) -> None:
        del cfg, worker_info
        self.num_envs = int(num_envs)
        self.seed_offset = int(seed_offset)
        self.total_num_processes = int(total_num_processes)
        self.device = torch.device("cpu")
        self.is_start = False
        self.offloaded = False
        self.reset_state_updates = 0
        self.step_count = 0

    def spec(self) -> dict[str, Any]:
        return {
            "num_envs": self.num_envs,
            "seed_offset": self.seed_offset,
            "total_num_processes": self.total_num_processes,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
        env_ids: Any = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        del options
        was_start = self.is_start
        self.is_start = False
        base = float((seed or 0) + self.seed_offset)
        obs = {"states": torch.full((self.num_envs, 4), base, dtype=torch.float32)}
        return obs, {
            "seed_offset": self.seed_offset,
            "is_start": was_start,
            "env_ids": env_ids,
        }

    def step(self, actions: torch.Tensor):
        self.step_count += 1
        t = torch.as_tensor(actions, dtype=torch.float32)
        obs = {"states": t + float(self.seed_offset)}
        rew = t.sum(dim=-1)
        term = torch.zeros(self.num_envs, dtype=torch.bool)
        trunc = torch.zeros(self.num_envs, dtype=torch.bool)
        return obs, rew, term, trunc, {"step": self.step_count}

    def chunk_step(self, chunk_actions: torch.Tensor):
        self.step_count += 1
        t = torch.as_tensor(chunk_actions, dtype=torch.float32)
        obs = [{"states": t[:, 0] + float(self.seed_offset)}]
        rew = torch.ones((self.num_envs, 1), dtype=torch.float32)
        term = torch.zeros((self.num_envs, 1), dtype=torch.bool)
        trunc = torch.zeros((self.num_envs, 1), dtype=torch.bool)
        return obs, rew, term, trunc, [{"step": self.step_count}]

    def update_reset_state_ids(self) -> int:
        self.reset_state_updates += 1
        return self.reset_state_updates

    def offload(self) -> None:
        self.offloaded = True

    def onload(self) -> None:
        self.offloaded = False

    def is_offloaded(self) -> bool:
        return self.offloaded


class FailingFirstResetEnv(Env):
    """Fails when options['fail'] is True so rollback behavior can be tested."""

    def reset(self, *, seed=None, options=None):
        del seed
        if options and options.get("fail"):
            raise RuntimeError("boom during reset")
        return {"ok": True}, {}

    def step(self, action):
        return {"ok": action}, 0.0, False, False, {}


class PhysicalHoldEnv(Env):
    """Physical robot contract: close() must be called on idle timeout or server close."""

    physical = True
    close_calls: int = 0

    def reset(self, *, seed=None, options=None):
        del seed, options
        return {"qpos": [0.0]}, {}

    def step(self, action):
        return {"qpos": [float(action)]}, 0.0, False, False, {}

    def close(self) -> None:
        type(self).close_calls += 1


class FakeG1MimicContractEnv(VectorEnv):
    """Lightweight CPU env matching G1MimicEnv's exact fine-grained contract."""

    def __init__(
        self,
        cfg: Any = None,
        num_envs: int = 2,
        seed_offset: int = 0,
        total_num_processes: int = 1,
        worker_info: Any = None,
    ) -> None:
        del cfg, seed_offset, total_num_processes, worker_info
        self.num_envs = int(num_envs)
        self.device = torch.device("cpu")
        self.encoding_dim = 6
        self.state_dim = 10
        self.motion_ends = torch.tensor([50, 100], dtype=torch.long)
        self.probs_history: list[torch.Tensor] = []
        self._steps = 0

    def spec(self) -> dict[str, Any]:
        return {
            "num_envs": self.num_envs,
            "device": str(self.device),
            "encoding_dim": self.encoding_dim,
            "state_dim": self.state_dim,
            "motion_ends": self.motion_ends.tolist(),
        }

    def set_reset_probs(self, probs: torch.Tensor) -> None:
        self.probs_history.append(probs.detach().cpu().clone())

    def get_probs_update_count(self) -> int:
        return len(self.probs_history)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
        env_ids: Any = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        del seed, options, env_ids
        obs = self.observe()
        return {"states": torch.cat((obs["enc"], obs["goal"]), dim=-1)}, {}

    def observe(self) -> dict[str, torch.Tensor]:
        return {
            "enc": torch.ones((self.num_envs, self.encoding_dim), dtype=torch.float32),
            "goal": torch.zeros((self.num_envs, 4), dtype=torch.float32),
        }

    def step(self, action: torch.Tensor) -> dict[str, torch.Tensor]:
        self._steps += 1
        return {
            "state": torch.zeros((self.num_envs, self.state_dim), dtype=torch.float32),
            "action": action.clone(),
            "prev_action": torch.zeros_like(action),
            "motion_time": torch.full((self.num_envs,), self._steps, dtype=torch.long),
            "terminated": torch.zeros(self.num_envs, dtype=torch.bool),
            "truncated": torch.zeros(self.num_envs, dtype=torch.bool),
            "sim_context": torch.zeros((self.num_envs, 3), dtype=torch.float32),
            "reward": torch.ones(self.num_envs, dtype=torch.float32),
            "pd_target": action.clone(),
            "scored_frame": torch.full(
                (self.num_envs,), self._steps % 99, dtype=torch.long
            ),
            "clip_end": torch.zeros(self.num_envs, dtype=torch.bool),
            "timed_out": torch.zeros(self.num_envs, dtype=torch.bool),
        }

    def consume_metrics(self) -> dict[str, float]:
        return {
            "sim/reward_mean": 1.0,
            "sim/terminal_rate": 0.0,
            "sim/episodes_finished": float(self._steps),
        }


# ---------------------------------------------------------------------------
# 1. Zero-torch & zero-ray standalone pure-Python guarantee
# ---------------------------------------------------------------------------


def test_env_server_client_and_sandboxes_run_without_torch_or_ray(tmp_path: Path):
    """Importing and running EnvServer/EnvClient/LocalSandbox/Installer needs zero torch or ray."""
    script = textwrap.dedent(
        f"""
        import asyncio, sys
        from importlib.abc import MetaPathFinder
        from pathlib import Path

        class _BlockTorchRay(MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname.split(".", 1)[0] in ("torch", "ray"):
                    raise ImportError(f"Blocked optional dependency: {{fullname}}")
                return None

        sys.meta_path.insert(0, _BlockTorchRay())

        from rlinf.envs import (
            Env, EvalResult, EnvServer, EnvClient, SyncEnvClient,
            EnvInstaller, EnvManifest, EnvRegistry, SandboxRegistry,
            LocalSandbox, ProcessSandbox, ShellEnv, OpenEnvAdapter, register_env,
        )

        class _Grid(Env):
            def __init__(self):
                self.x = 0
            def reset(self, *, seed=None, options=None):
                self.x = int(seed or 0)
                return {{"x": self.x}}, {{}}
            def step(self, action):
                self.x += int(action)
                return {{"x": self.x}}, float(self.x), False, False, {{}}
            def add_bonus(self, n):
                self.x += int(n)
                return self.x

        async def _run():
            async with EnvServer(_Grid, num_envs=4) as srv:
                async with srv.client() as c:
                    obs, _ = await c.reset(seed=2)
                    assert obs == {{"x": 2}}
                    assert await c.add_bonus(3) == 5
                    branches = await c.fork(2)
                    o0, *_ = await branches[0].step(10)
                    o1, *_ = await branches[1].step(20)
                    assert o0 == {{"x": 15}} and o1 == {{"x": 25}}
                    for b in branches:
                        await b.close()

        asyncio.run(_run())

        with EnvClient.launch(_Grid, num_envs=2).sync() as sc:
            obs, _ = sc.reset(seed=7)
            assert obs == {{"x": 7}}
            assert sc.add_bonus(1) == 8

        env_dir = Path({str(tmp_path / "inst")!r})
        installer = EnvInstaller(env_dir=env_dir)
        mfile = Path({str(tmp_path / "manifest.yaml")!r})
        mfile.write_text("name: pure_py_env\\nloader: rlinf.envs.shell:ShellEnv\\nsandbox: local\\n", encoding="utf-8")
        plan = installer.resolve_plan(mfile)
        rec, rep = installer.install(plan)
        assert rep is not None and rep.passed

        assert "torch" not in sys.modules
        assert "ray" not in sys.modules
        print("PURE_PYTHON_OK")
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "PURE_PYTHON_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Constructor contract, from_name, from_yaml, multi-slot, and typed RPC
# ---------------------------------------------------------------------------


def test_env_server_rejects_string_constructor_and_supports_from_name_and_from_yaml(
    tmp_path: Path,
):
    with pytest.raises(TypeError, match="EnvServer.from_name"):
        EnvServer("maniskill")

    @register_env("unit_counter_env", override=True)
    class _RegCounter(CounterEnv):
        pass

    try:

        async def _run():
            async with EnvServer.from_name("unit_counter_env", num_envs=2) as srv:
                async with srv.client() as c:
                    obs, _ = await c.reset(seed=5)
                    assert obs == {"pos": 5}
                    assert await c.set_tag("reg") == "reg"
                    res = await c.evaluate({"target": 5})
                    assert res.success and res.reward == 1.0

            cfg_path = tmp_path / "train.yaml"
            cfg_path.write_text(
                textwrap.dedent(
                    """
                    sandboxes:
                      sim_proc:
                        type: process
                        num_threads: 2
                    rollout:
                      pipeline_stage_num: 2
                    env:
                      train:
                        env_type: unit_counter_env
                        total_num_envs: 4
                        sandbox: sim_proc
                    """
                ),
                encoding="utf-8",
            )
            async with EnvServer.from_yaml(cfg_path, split="train") as ysrv:
                health = await ysrv.client().health()
                assert health["env_name"] == "unit_counter_env"
                assert health["capacity"] >= 2

        asyncio.run(_run())
    finally:
        EnvRegistry.unregister("unit_counter_env")


def test_single_process_multi_instance_typed_rpc_security_and_is_start():
    async def _run():
        async with EnvServer(
            VectorSimEnv,
            num_envs=[3, 3],
            shard=ShardConfig(seed_offset=10, total_num_processes=4),
        ) as srv:
            assert srv.num_envs == 6
            assert srv.env_sizes == (3, 3)
            assert len(srv) == 2
            async with srv.client() as root:
                assert root.num_envs == 6
                assert len(root) == 2
                assert root.supports_cooperative_stop is True
                assert "update_reset_state_ids" in root.methods
                assert "_private_secret" not in root.methods
                assert get_env_attr(root, "nonexistent_attr") is None
                assert callable(get_env_attr(root, "offload"))

                stage0 = root[0]
                stage1 = root[1]
                assert stage0.num_envs == 3
                assert stage1.num_envs == 3

                obs0, info0 = await stage0.reset(seed=1, env_ids=[0, 2], is_start=True)
                obs1, info1 = await stage1.reset(seed=1)

                assert info0["seed_offset"] == 10
                assert info0["is_start"] is True
                assert info0["env_ids"] == [0, 2]
                assert info1["seed_offset"] == 11
                assert info1["is_start"] is False
                torch.testing.assert_close(obs0["states"], torch.full((3, 4), 11.0))
                torch.testing.assert_close(obs1["states"], torch.full((3, 4), 12.0))

                # Subsequent reset without is_start leaves the flag cleared.
                _, info0_next = await stage0.reset(seed=1)
                assert info0_next["is_start"] is False

                # Transparent typed RPC hits only the owning env instance.
                assert await stage0.update_reset_state_ids() == 1
                assert await stage0.update_reset_state_ids() == 2
                assert await stage1.update_reset_state_ids() == 1

                # Direct /rpc attempt against a private method is rejected with 403.
                http = stage0._get_http_client(stage0.url)
                with pytest.raises(RPCError) as exc_info:
                    await http.post(
                        "/rpc",
                        {
                            "client_id": stage0.client_id,
                            "env_index": stage0.env_index,
                            "method": "_private_secret",
                        },
                    )
                assert exc_info.value.status == 403

                # Phase pause / resume calls offload / onload on server instances.
                await root.pause()
                assert await stage0.is_offloaded() is True
                assert await stage1.is_offloaded() is True
                await root.resume()
                assert await stage0.is_offloaded() is False

                # Closing stage0 releases only stage0; stage1 stays usable.
                await stage0.close()
                obs1_step, rew1, *_ = await stage1.step(torch.ones((3, 4)))
                assert rew1.shape == (3,)
                assert obs1_step["states"].shape == (3, 4)

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. Single-lock allocation accounting, release, idle timeout, and shard validation
# ---------------------------------------------------------------------------


def test_lease_isolation_rollback_release_and_no_batch_env_deadlock():
    async def _run():
        # Rejected out-of-range env_index on 2-env server does NOT retain ownership.
        async with EnvServer(CounterEnv, num_envs=2) as srv:
            async with srv.client() as bad_client, srv.client() as good_client:
                http = bad_client._get_http_client(srv.url)
                with pytest.raises(RPCError) as exc_info:
                    await http.post(
                        "/reset", {"client_id": bad_client.client_id, "env_index": 5}
                    )
                assert exc_info.value.status == 400
                obs, _ = await good_client.reset(seed=1)
                assert obs == {"pos": 1}

                # F2: Mixing dynamic reset() and explicit client[i] never deadlocks;
                # index 0 is taken by good_client, so bad_client claiming index 1 succeeds,
                # while claiming index 0 fails cleanly with 409.
                env0 = bad_client[0]
                with pytest.raises(RPCError) as c_exc:
                    await env0.reset()
                assert c_exc.value.status == 409
                env1 = bad_client[1]
                obs1, _ = await env1.reset(seed=20)
                assert obs1 == {"pos": 20}

                # F4: release() frees good_client's env immediately while client stays open.
                assert await good_client.release() == 1
                obs0_reclaimed, _ = await env0.reset(seed=99)
                assert obs0_reclaimed == {"pos": 99}

        # F5: Exception inside reset() preserves client allocation until released/closed.
        async with EnvServer(FailingFirstResetEnv, num_envs=1) as srv:
            async with srv.client() as c1, srv.client() as c2:
                with pytest.raises(RuntimeError, match="boom during reset"):
                    await c1.reset(options={"fail": True})
                with pytest.raises(RPCError) as busy_err:
                    await c2.reset()
                assert busy_err.value.status == 409
                # c1 can retry on its retained allocation or release for c2.
                obs_retry, _ = await c1.reset()
                assert obs_retry == {"ok": True}
                assert await c1.release() == 1
                obs, _ = await c2.reset()
                assert obs == {"ok": True}

        # F6: Expected shard metadata mismatch fails fast on connect().
        async with EnvServer(
            VectorSimEnv,
            num_envs=2,
            shard=ShardConfig(seed_offset=0, total_num_processes=1),
        ) as srv:
            bad = EnvClient(srv.url)
            with pytest.raises(ValueError, match="Shard metadata mismatch"):
                await bad.connect(
                    expected_env_name="VectorSimEnv",
                    expected_seed_offset=1,
                    expected_total_num_processes=2,
                )
            await bad.close()

    asyncio.run(_run())


def test_physical_env_hold_called_on_lease_expiry_and_immediate_release_on_close():
    PhysicalHoldEnv.close_calls = 0

    async def _run():
        async with EnvServer(PhysicalHoldEnv, num_envs=1, idle_timeout_s=0.4) as srv:
            c1 = EnvClient(srv.url, heartbeat_interval_s=0.0)
            await c1.reset()
            # Server is occupied while c1 holds the allocation.
            async with srv.client() as c2:
                with pytest.raises(RPCError) as exc_info:
                    await c2.reset()
                assert exc_info.value.status == 409
                # Wait past idle_timeout_s so reaper reclaims c1 and retires/closes physical env.
                await asyncio.sleep(0.9)
                assert PhysicalHoldEnv.close_calls >= 1
                obs, _ = await c2.reset()
                assert obs == {"qpos": [0.0]}
            # c2 closed cleanly -> physical env retired immediately and next client claims fresh instance.
            async with srv.client() as c3:
                obs3, _ = await c3.reset()
                assert obs3 == {"qpos": [0.0]}
            c1._allocation = None
            await c1.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. Sandbox fork(), workspace isolation, cancel_group, and pure-Python Sandboxes
# ---------------------------------------------------------------------------


def test_sandbox_server_exec_files_cow_fork_and_cancel_group():
    async def _run():
        async with EnvServer.from_name(
            "shell",
            num_envs=6,
            warm_size=1,
            sandbox=LocalSandbox(),
        ) as srv:
            assert srv.warm_count == 1
            async with srv.client() as root:
                await root.reset(group_id="g1")
                await root.put_file("data/seed.txt", b"base-state")
                assert await root.get_file("data/seed.txt") == b"base-state"
                res = await root.exec(["python3", "-c", "print(2 + 40)"])
                assert res.exit_code == 0 and res.stdout.strip() == "42"
                step_obs, rew, term, trunc, step_info = await root.step(
                    ["python3", "-c", "print('shell-step')"]
                )
                assert step_obs.strip() == "shell-step"
                assert rew == 0.0 and not term and not trunc
                assert step_info["exit_code"] == 0

                # Path traversal must be rejected with HTTP 400.
                with pytest.raises(RPCError) as trav:
                    await root.put_file("../escape.txt", b"bad")
                assert trav.value.status == 400

                # CoW fork into 2 independent branches + recursive fork.
                b0, b1 = await root.fork(2)
                await b0.put_file("data/seed.txt", b"branch-0")
                assert await root.get_file("data/seed.txt") == b"base-state"
                assert await b1.get_file("data/seed.txt") == b"base-state"
                assert await b0.get_file("data/seed.txt") == b"branch-0"

                (grandchild,) = await b0.fork(1)
                assert await grandchild.get_file("data/seed.txt") == b"branch-0"

                # Start an unrelated allocation in group g2, then cancel g1.
                async with srv.client() as other:
                    await other.reset(group_id="g2")
                    cancelled = await root.cancel_group("g1")
                    assert cancelled == 4  # root + b0 + b1 + grandchild
                    h = await other.health()
                    assert h["active_envs"] == 1
                    await other.put_file("alive.txt", b"yes")
                    assert await other.get_file("alive.txt") == b"yes"

    asyncio.run(_run())


def test_pure_python_sandboxes_config_commands_and_no_envd():
    # ContainerSandbox must have zero envd fields/mounts.
    caps = ContainerSandbox.probe()
    assert not hasattr(caps, "uses_envd")
    sb = ContainerSandbox(
        image="python:3.11-slim",
        cpu=2.0,
        memory_mb=2048,
        pids_limit=128,
        network=False,
        warm_size=2,
    )
    roundtrip = SandboxRegistry.from_config(sb.to_config())
    assert isinstance(roundtrip, ContainerSandbox)
    assert roundtrip.image == "python:3.11-slim"
    assert roundtrip.cpu == 2.0
    assert roundtrip.memory_mb == 2048

    spec = SandboxSpec(
        instance_id="demo-1", resources=ResourceSpec(cpu=2.0, memory_mb=2048)
    )
    run_cmd = sb.build_run_command(
        cli="/usr/bin/docker",
        image="python:3.11-slim",
        workdir=Path("/tmp/ws-demo"),
        spec=spec,
        network=False,
        env_vars={"FOO": "bar"},
    )
    assert "/workspace:rw" in " ".join(run_cmd)
    assert "--network" in run_cmd and "none" in run_cmd
    assert all("envd" not in tok for tok in run_cmd)

    exec_cmd = ContainerSandbox.build_exec_command(
        cli="/usr/bin/docker",
        container_id="cid123",
        command=["python3", "-V"],
        cwd_in_container="/workspace/sub",
        env={"A": "1"},
    )
    assert exec_cmd[:4] == ["/usr/bin/docker", "exec", "-w", "/workspace/sub"]
    assert "A=1" in exec_cmd

    # Nono and Bwrap command construction.
    nono_cmd = NonoSandbox.build_command(
        nono_bin="/usr/bin/nono",
        workdir=Path("/tmp/ws"),
        command="echo hi",
        network=False,
    )
    assert "--net-deny" in nono_cmd
    bwrap_cmd = BwrapSandbox.build_command(
        bwrap_bin="/usr/bin/bwrap",
        workdir=Path("/tmp/ws"),
        command=["echo", "hi"],
        network=False,
    )
    assert "--unshare-all" in bwrap_cmd and "--share-net" not in bwrap_cmd


# ---------------------------------------------------------------------------
# 5. Isolated --dir .venv launch (zero parent proxy) & single-call RLINF_EXT_MODULE
# ---------------------------------------------------------------------------


def test_isolated_dir_venv_spawns_direct_child_server_without_parent_proxy(
    tmp_path: Path,
):
    env_dir = tmp_path / "rlinf_dir"
    bin_dir = env_dir / "envs" / "iso_counter" / "bin"
    bin_dir.mkdir(parents=True)
    # A small wrapper script acting as an isolated Python executable distinct from sys.executable.
    wrapper_py = bin_dir / "python"
    wrapper_py.write_text(
        f'#!/bin/sh\nexec {sys.executable} "$@"\n',
        encoding="utf-8",
    )
    wrapper_py.chmod(0o755)

    reg_data = {
        "version": 1,
        "envs": {
            "iso_counter": {
                "sandbox": None,
                "slot_dir": str(env_dir / "envs" / "iso_counter"),
                "manifest": {
                    "name": "iso_counter",
                    "loader": f"{CounterEnv.__module__}:CounterEnv",
                },
                "installed_at": 0.0,
            }
        },
    }
    (env_dir / "registry.json").write_text(json.dumps(reg_data), encoding="utf-8")

    async def _run():
        async with EnvServer.from_name("iso_counter", num_envs=2, dir=env_dir) as srv:
            # Parent spawned child directly and holds no local HTTPServer proxy!
            assert srv._child_proc is not None
            assert srv._http_server is None
            async with srv.client() as c:
                obs, _ = await c.reset(seed=33)
                assert obs == {"pos": 33}
                assert await c.set_tag("isolated") == "isolated"
                obs2, r, *_ = await c.step(7)
                assert obs2 == {"pos": 40} and r == 40.0

    asyncio.run(_run())


def test_extension_module_register_runs_exactly_once(tmp_path: Path, monkeypatch):
    ext_mod = tmp_path / "ext_once_test_mod.py"
    ext_mod.write_text(
        textwrap.dedent(
            """
            from rlinf.envs import EnvManifest, EnvRegistry

            CALLS = 0

            def register():
                global CALLS
                CALLS += 1
                EnvRegistry.register(
                    EnvManifest(name="ext_once_env", sandbox="local")
                )
            """
        ),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("RLINF_EXT_MODULE", "ext_once_test_mod")
    try:
        from rlinf.scheduler.cluster.utils import load_user_extension_module

        load_user_extension_module()
        EnvRegistry.load_external()
        SandboxRegistry._ensure_loaded()
        import ext_once_test_mod

        assert ext_once_test_mod.CALLS == 1
        assert EnvRegistry.get("ext_once_env").name == "ext_once_env"
    finally:
        EnvRegistry.unregister("ext_once_env")
        sys.modules.pop("ext_once_test_mod", None)


# ---------------------------------------------------------------------------
# 6. Top-level sandboxes: YAML, EnvWorker, SuperMimicEnvWorker, and OpenEnv
# ---------------------------------------------------------------------------


def test_sandboxes_yaml_parsing_and_validation():
    from rlinf.config import validate_env_sandbox_cfg

    cfg = OmegaConf.create(
        {
            "sandboxes": {
                "sim_proc": {
                    "type": "process",
                    "num_threads": 2,
                    "rpc_timeout_s": 60.0,
                },
                "ws": {"type": "local"},
                "dev": {"type": "container", "image": "python:3.11-slim", "cpu": 4},
            },
            "env": {
                "train": {
                    "env_type": "maniskill",
                    "python": "/opt/venv/maniskill/bin/python",
                    "sandbox": "sim_proc",
                    "transport_compression": "none",
                },
                "eval": {
                    "env_type": "shell",
                    "sandbox": "dev",
                    "endpoint": "http://127.0.0.1:8000",
                },
            },
        }
    )
    validate_env_sandbox_cfg(cfg)
    sbs = SandboxRegistry.parse_named_configs(cfg.sandboxes)
    resolved_proc = SandboxRegistry.resolve_named_ref("sim_proc", sbs)
    assert isinstance(resolved_proc, ProcessSandbox)
    assert resolved_proc.num_threads == 2
    assert resolved_proc.rpc_timeout_s == 60.0
    assert isinstance(SandboxRegistry.resolve_named_ref("ws", sbs), LocalSandbox)
    assert isinstance(SandboxRegistry.resolve_named_ref("dev", sbs), ContainerSandbox)

    bad_cfg = OmegaConf.create(
        {"env": {"train": {"env_type": "maniskill", "sandbox": "missing"}}}
    )
    with pytest.raises(ValueError, match="unknown sandbox 'missing'"):
        validate_env_sandbox_cfg(bad_cfg)


def test_env_worker_server_side_insert_delay_and_resident_server_release(monkeypatch):
    from rlinf.envs.layout import EnvLayout
    from rlinf.workers.env.env_worker import EnvWorker

    monkeypatch.setitem(
        EnvRegistry._MANIFESTS,
        "maniskill",
        EnvManifest(name="maniskill", batched=True, loader=VectorSimEnv),
    )

    # 1. Auto-launched EnvServer with server-side InsertDelay wrapper + async wait_delay.
    train_cfg = OmegaConf.create(
        {
            "env_type": "maniskill",
            "total_num_envs": 4,
            "max_steps_per_rollout_epoch": 4,
            "max_episode_steps": 4,
            "auto_reset": True,
            "ignore_terminations": False,
            "video_cfg": {"save_video": False},
        }
    )
    worker = object.__new__(EnvWorker)
    worker.cfg = OmegaConf.create(
        {
            "env": {
                "delay_sampler": {"type": "constant", "delay": 0.005},
                "train": train_cfg,
            }
        }
    )
    worker.stage_num = 2
    worker._rank = 0
    worker._worker_info = None
    worker.env_list = []
    worker.eval_env_list = []
    worker.torch_platform = None
    worker.train_assignment = EnvLayout(train_cfg, 1, "env.train").assign(0)

    worker.env_list = worker._setup_env_and_wrappers(
        worker.train_assignment,
        num_envs_per_stage=2,
        insert_delay=True,
        split="train",
    )
    try:
        assert len(worker.env_list) == 2
        assert all(isinstance(e, SyncEnvClient) for e in worker.env_list)
        assert "wait_delay" in worker.env_list[0].methods
        assert "insert_delay_metrics" in worker.env_list[0].methods
        obs, _ = worker.env_list[0].reset()
        assert obs["states"].shape == (2, 4)
        asyncio.run(worker._maybe_wait_env_delay(0))
        delays = worker.env_list[0].insert_delay_metrics()
        assert delays.numel() == 1
    finally:
        worker._close_env_clients()

    # 2. Connecting EnvWorker to a resident EnvServer and releasing immediately on _close_env_clients().
    async def _run_resident():
        async with EnvServer(
            VectorSimEnv,
            num_envs=[2, 2],
            shard=ShardConfig(seed_offset=0, total_num_processes=2),
            name="maniskill",
        ) as resident:
            res_cfg = OmegaConf.create(
                {
                    "env_type": "maniskill",
                    "total_num_envs": 4,
                    "endpoint": resident.url,
                    "max_steps_per_rollout_epoch": 4,
                    "max_episode_steps": 4,
                    "auto_reset": True,
                    "ignore_terminations": False,
                    "video_cfg": {"save_video": False},
                }
            )
            w = object.__new__(EnvWorker)
            w.cfg = OmegaConf.create({"env": {"train": res_cfg}})
            w.stage_num = 2
            w._rank = 0
            w._worker_info = None
            w.env_list = []
            w.eval_env_list = []
            w.torch_platform = None
            w.train_assignment = EnvLayout(res_cfg, 1, "env.train").assign(0)

            w.env_list = await asyncio.to_thread(
                w._setup_env_and_wrappers,
                w.train_assignment,
                2,
                False,
                split="train",
            )
            await asyncio.to_thread(w.env_list[0].reset)
            await asyncio.to_thread(w.env_list[1].reset)
            h_busy = await resident.client().health()
            assert h_busy["active_envs"] == 2

            # Teardown releases allocations immediately so another client can reset right away.
            await asyncio.to_thread(w._close_env_clients)
            h_free = await resident.client().health()
            assert h_free["active_envs"] == 0

    asyncio.run(_run_resident())


def test_supermimic_worker_drives_env_via_sync_env_client_and_pushes_reset_probs(
    tmp_path: Path,
):
    """SuperMimicEnvWorker runs ReturnResetSampler locally and pushes probs over SyncEnvClient."""
    from rlinf.algorithms.supermimic.reset_sampler import (
        RECORD_STEPS,
        ReturnResetSampler,
    )

    with EnvClient.launch(FakeG1MimicContractEnv, num_envs=2).sync() as root:
        env = root[0]
        spec = env.spec
        assert spec["encoding_dim"] == 6
        assert spec["state_dim"] == 10
        motion_ends = torch.tensor(spec["motion_ends"], dtype=torch.long)
        sampler = ReturnResetSampler(motion_ends, env.num_envs, torch.device("cpu"))
        env.set_reset_probs(sampler.probs)
        assert env.get_probs_update_count() == 1

        action = torch.zeros((env.num_envs, ACTION_DIM), dtype=torch.float32)
        for _ in range(RECORD_STEPS):
            obs = env.observe()
            assert obs["enc"].shape == (2, 6)
            transition = env.step(action)
            refreshed = sampler.record(
                transition["scored_frame"],
                transition["reward"],
                transition["terminated"],
                transition["clip_end"],
                transition["timed_out"],
            )
            if refreshed:
                env.set_reset_probs(sampler.probs)

        assert env.get_probs_update_count() == 2

        # Checkpoint round-trip via worker state_dict format.
        ckpt = {"reset_sampler": sampler.state_dict()}
        sampler2 = ReturnResetSampler(motion_ends, env.num_envs, torch.device("cpu"))
        sampler2.load_state_dict(ckpt["reset_sampler"])
        torch.testing.assert_close(sampler2.probs, sampler.probs)
        env.set_reset_probs(sampler2.probs)
        assert env.get_probs_update_count() == 3


def test_openenv_adapter_speaks_plain_json_to_openenv_server(tmp_path: Path):
    from rlinf.scheduler.connection.http import HTTPServer

    oe_yaml = tmp_path / "openenv.yaml"
    oe_yaml.write_text("name: oe_demo\nimage: python:3.11-slim\n", encoding="utf-8")
    manifest = OpenEnvAdapter.parse_yaml(oe_yaml)
    assert manifest.name == "oe_demo" and manifest.sandbox == "container"

    async def _run():
        env_state = {"pos": 0, "steps": 0}
        mock_openenv = HTTPServer(host="127.0.0.1", port=0)

        async def _reset(payload: Any) -> dict[str, Any]:
            env_state["pos"] = int((payload or {}).get("seed") or 0)
            env_state["steps"] = 0
            return {"observation": {"pos": env_state["pos"]}, "info": {}}

        async def _step(payload: Any) -> dict[str, Any]:
            act = int((payload or {}).get("action", 0))
            env_state["pos"] += act
            env_state["steps"] += 1
            return {
                "observation": {"pos": env_state["pos"]},
                "reward": float(env_state["pos"]),
                "done": False,
                "truncated": False,
                "info": {},
            }

        async def _state() -> dict[str, Any]:
            return {
                "episode_id": "ep-1",
                "env_name": "counter",
                "step_count": env_state["steps"],
            }

        mock_openenv.post("/reset", _reset)
        mock_openenv.post("/step", _step)
        mock_openenv.get("/state", _state)
        await mock_openenv.start()
        try:
            async with OpenEnvAdapter(mock_openenv.url, env_name="counter") as adapter:
                obs, _ = await adapter.reset(seed=4)
                assert obs == {"pos": 4}
                obs2, reward, done, trunc, _ = await adapter.step(3)
                assert obs2 == {"pos": 7}
                assert reward == 7.0 and done is False and trunc is False
                state = await adapter.state()
                assert state.episode_id == "ep-1" and state.step_count == 1
        finally:
            await mock_openenv.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 7. Multi-shard Ray Cluster placement test (single-URL head discovery)
# ---------------------------------------------------------------------------


@pytest.mark.placement
def test_env_server_cluster_shards_single_url_discovery():
    from rlinf.scheduler import Cluster, NodePlacementStrategy

    cluster = Cluster(num_nodes=1)
    placement = NodePlacementStrategy([0, 0])

    async def _run():
        async with EnvServer(
            VectorSimEnv,
            num_envs=2,
            cluster=cluster,
            placement=placement,
        ) as srv:
            async with EnvClient(srv.url) as client:
                health = await client.health()
                assert len(health["envs"]) == 2
                # Two distinct shard URLs discovered from one head URL.
                assert health["envs"][0]["url"] != health["envs"][1]["url"]
                assert health["envs"][0]["seed_offset"] == 0
                assert health["envs"][1]["seed_offset"] == 1

                s0 = client[0]
                s1 = client[1]
                assert s0.url == health["envs"][0]["url"]
                assert s1.url == health["envs"][1]["url"]

                obs0, info0 = await s0.reset(seed=5)
                obs1, info1 = await s1.reset(seed=5)
                assert info0["seed_offset"] == 0
                assert info1["seed_offset"] == 1
                torch.testing.assert_close(obs0["states"], torch.full((2, 4), 5.0))
                torch.testing.assert_close(obs1["states"], torch.full((2, 4), 6.0))
                assert await s0.update_reset_state_ids() == 1
                assert await s1.update_reset_state_ids() == 1

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 8. Regression tests for venv symlinks, pipe draining, allocations, stop, Hydra YAML
# ---------------------------------------------------------------------------


def test_venv_symlink_identity_subprocess_logs_and_callable_loader(tmp_path: Path):
    from rlinf.cli.env import EnvCLI
    from rlinf.cli.launcher import VenvResolver

    # Two distinct virtualenvs whose bin/python symlinks share the same base CPython binary.
    venv_a = tmp_path / "venv_a"
    venv_b = tmp_path / "venv_b"
    for v in (venv_a, venv_b):
        (v / "bin").mkdir(parents=True)
        (v / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
        (v / "bin" / "python").symlink_to(sys.executable)
        (v / "bin" / "python3").symlink_to(sys.executable)

    # Same venv python vs python3 match; two distinct venvs do NOT match.
    assert VenvResolver.python_env_identity(
        venv_a / "bin" / "python"
    ) == VenvResolver.python_env_identity(venv_a / "bin" / "python3")
    assert VenvResolver.python_env_identity(
        venv_a / "bin" / "python"
    ) != VenvResolver.python_env_identity(venv_b / "bin" / "python")
    assert not EnvCLI._current_python_is(venv_a / "bin" / "python")

    # Isolated subprocess with callable loader, bare int device, and >128 KiB child stderr output.
    wrapper_py = tmp_path / "iso_py_wrapper"
    wrapper_py.write_text(
        f'#!/bin/sh\nexec {sys.executable} "$@"\n',
        encoding="utf-8",
    )
    wrapper_py.chmod(0o755)

    async def _run():
        async with EnvServer(
            NoisyCounterEnv,
            num_envs=1,
            python=str(wrapper_py),
            device=0 if torch.cuda.is_available() else "cpu",
        ) as srv:
            assert srv._child_proc is not None
            async with srv.client() as c:
                obs, _ = await c.reset(seed=5)
                assert obs == {"pos": 5}
                # Step writes >128 KiB to stderr; must drain cleanly without deadlocking.
                obs2, reward, *_ = await asyncio.wait_for(c.step(3), timeout=10.0)
                assert obs2 == {"pos": 8} and reward == 8.0

    asyncio.run(_run())


def test_lease_release_pause_bounds_and_multi_shard_failover():
    async def _run():
        # 1. Dynamic release clears env affinity, out-of-range env_index on /pause fails 400,
        #    and missing client_id on /reset or /step fails 400.
        async with EnvServer(CounterEnv, num_envs=2) as srv:
            # Dynamic release clears env affinity so re-reset picks any free instance.
            async with srv.client() as c1, srv.client() as c2:
                await c1.reset(seed=1)
                assert c1.env_index == 0
                assert await c1.release() == 1
                assert c1.env_index is None
                await c2.reset(seed=2)
                assert c2.env_index == 0
                await c1.reset(seed=3)
                assert c1.env_index == 1
                o_still, *_ = await c1.step(4)
                assert o_still == {"pos": 7}

            http = srv.client()._get_http_client(srv.url)
            try:
                with pytest.raises(RPCError) as pause_err:
                    await http.post("/pause", {"env_index": 99})
                assert pause_err.value.status == 400
                with pytest.raises(RPCError) as missing_reset_err:
                    await http.post("/reset", {"seed": 1})
                assert missing_reset_err.value.status == 400
                with pytest.raises(RPCError) as missing_step_err:
                    await http.post("/step", {"action": 1})
                assert missing_step_err.value.status == 400
            finally:
                await http.close()

        # 2. Pre-reset call with explicit env_index on session server must reject without leaking env.
        async with EnvServer(CounterEnv, num_envs=1) as srv1:
            async with srv1.client() as root:
                with pytest.raises(RPCError) as pre_err:
                    await root[0].step(1)
                assert pre_err.value.status == 404
                health = await root.health()
                assert health["active_envs"] == 0

        # 3. Multi-shard EnvClient.reset() fails over past full shard 0 to free shard 1.
        async with (
            EnvServer(CounterEnv, num_envs=1) as s0,
            EnvServer(CounterEnv, num_envs=1) as s1,
        ):
            async with (
                EnvClient([s0.url, s1.url]) as c1,
                EnvClient([s0.url, s1.url]) as c2,
            ):
                await c1.reset(seed=1)
                obs2, _ = await c2.reset(seed=2)
                assert obs2 == {"pos": 2}
                assert c1.url != c2.url

    asyncio.run(_run())


def test_cooperative_stop_unblocks_eval_and_close_env_and_worker_helpers(monkeypatch):
    from rlinf.envs.layout import EnvLayout
    from rlinf.workers.env.env_worker import EnvWorker

    # 1. Cooperative request_stop() unblocks blocked reset() immediately + close_env() surfaces errors.
    with EnvClient.launch(StoppableEvalEnv, num_envs=1).sync() as root:
        env0 = root[0]
        result_box: list[Any] = []

        def _blocked_reset() -> None:
            result_box.append(env0.reset(options={"block_s": 10.0}))

        t = threading.Thread(target=_blocked_reset)
        t0 = time.monotonic()
        t.start()
        time.sleep(0.15)
        env0.request_stop()
        t.join(timeout=3.0)
        elapsed = time.monotonic() - t0
        assert not t.is_alive()
        assert elapsed < 3.0
        assert result_box and result_box[0][0] == {"interrupted": True}

        # finalize_eval_results passes OmegaConf DictConfig over SyncEnvClient cleanly.
        w = object.__new__(EnvWorker)
        w.cfg = OmegaConf.create({"env": {"eval": {"env_type": "stoppable_eval"}}})
        w.eval_env_list = [env0]
        w._active_proxy_eval_tasks = {}
        w._eval_future = None
        w.should_stop = False
        w.log_info = lambda *_a, **_kw: None
        summary, tag = w.finalize_eval_results([{"ok": 1}], step=7)
        assert summary == {"count": 1.0, "step": 7.0}
        assert tag == "stoppable_eval"

        # close_eval_envs() calls close_env(), runs server-side close(), and propagates close() error.
        env0.set_fail_on_close(True)
        with pytest.raises(RPCError, match="robot park timeout"):
            asyncio.run(w.close_eval_envs())

    # 2. _maybe_wait_env_delay() works cleanly on ws-stream and http-frame transports (no cross-loop error).
    monkeypatch.setitem(
        EnvRegistry._MANIFESTS,
        "maniskill",
        EnvManifest(name="maniskill", batched=True, loader=VectorSimEnv),
    )
    for transport in ("ws-stream", "http-frame"):
        train_cfg = OmegaConf.create(
            {
                "env_type": "maniskill",
                "total_num_envs": 2,
                "max_steps_per_rollout_epoch": 2,
                "max_episode_steps": 2,
                "auto_reset": True,
                "ignore_terminations": False,
                "video_cfg": {"save_video": False},
            }
        )
        from rlinf.envs.wrappers import build_wrappers_from_cfg

        with EnvClient.launch(
            VectorSimEnv,
            num_envs=2,
            transport=transport,
            shard=ShardConfig(
                seed_offset=0,
                total_num_processes=1,
            ),
            wrappers=build_wrappers_from_cfg(
                {}, delay_sampler={"type": "constant", "delay": 0.005}
            ),
        ).sync() as root:
            assert root.wrappers == ("InsertDelay",)
            stage = root[0]
            assert stage.wrappers == ("InsertDelay",)
            stage.reset()
            w = object.__new__(EnvWorker)
            w.cfg = OmegaConf.create({"env": {"train": train_cfg}})
            w.env_list = [stage]
            w.train_assignment = EnvLayout(train_cfg, 1, "env.train").assign(0)
            asyncio.run(w._maybe_wait_env_delay(0))
            assert stage.insert_delay_metrics().numel() == 1


def test_from_yaml_composes_hydra_defaults_and_enforces_sandboxes_schema(
    tmp_path: Path,
):
    # Real Hydra training YAML with defaults: composes env.train and derives control_mode.
    hydra_yaml = REPO_ROOT / "examples/embodiment/config/maniskill_ppo_openvla.yaml"
    srv = EnvServer.from_yaml(hydra_yaml, split="train")
    assert srv.name == "maniskill"
    assert srv._env_cfg.init_params.control_mode is not None
    assert len(srv) == 2

    # EnvServer.from_yaml enforces the same sandboxes: schema as rlinf/config.py.
    bad_yaml = tmp_path / "bad_sandbox.yaml"
    bad_yaml.write_text(
        textwrap.dedent(
            """
            env:
              train:
                env_type: shell
                sandbox: local
            """
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="references unknown sandbox 'local'"):
        EnvServer.from_yaml(bad_yaml, split="train")


def test_fork_stateful_sandbox_cleanup_task_options_container_env_and_cli_execv(
    tmp_path: Path, monkeypatch
):
    from rlinf.cli.env import EnvCLI

    TrackingWorkspaceSandbox.created_instances.clear()

    async def _run():
        # 1. Forking stateful env with non-venv sandbox reuses forked sandbox & cleans up on release.
        async with EnvServer(
            StatefulSandboxEnv,
            num_envs=2,
            sandbox=TrackingWorkspaceSandbox(),
        ) as srv:
            async with srv.client() as c:
                await c.reset(seed=10, options={"tag": "v2"})
                assert len(TrackingWorkspaceSandbox.created_instances) == 1
                assert TrackingWorkspaceSandbox.created_instances[0].captured_task == {
                    "tag": "v2"
                }
                await c.put_file("state.txt", b"parent-data")
                (b0,) = await c.fork(1)
                # Exactly 2 sandboxes created (parent + 1 forked branch, no duplicate/leak).
                assert len(TrackingWorkspaceSandbox.created_instances) == 2
                assert await b0.get_file("state.txt") == b"parent-data"
                obs, *_ = await b0.step(5)
                assert obs == {"counter": 15}
                await b0.close()
                # Forked branch sandbox is closed on branch release.
                assert not await TrackingWorkspaceSandbox.created_instances[1].health()

    asyncio.run(_run())
    for sb_inst in TrackingWorkspaceSandbox.created_instances:
        assert not asyncio.run(sb_inst.health())

    # 2. ContainerSandbox build_run_command overrides ENTRYPOINT and reset() does not re-clone parent.
    sb = ContainerSandbox(image="python:3.11-slim")
    run_cmd = sb.build_run_command(
        cli="docker",
        image="python:3.11-slim",
        workdir=tmp_path,
        spec=SandboxSpec(instance_id="c1", resources=ResourceSpec()),
        network=False,
        env_vars={},
    )
    ep_idx = run_cmd.index("--entrypoint")
    assert run_cmd[ep_idx + 1] == ""
    assert run_cmd[ep_idx + 2] == "python:3.11-slim"

    ws = tmp_path / "container_ws"
    ws.mkdir()
    (ws / "secret.txt").write_text("tenant-a", encoding="utf-8")
    sb.workdir = ws
    sb._started = True
    sb._alive = True
    asyncio.run(sb.reset())
    assert not (ws / "secret.txt").exists()

    # 3. ContainerSandbox.exec() preserves host CLI env (e.g. DOCKER_HOST).
    captured_env: dict[str, str] = {}

    async def _fake_exec(argv, *, cwd, env, timeout_s=30.0, active_procs=None):
        del argv, cwd, timeout_s, active_procs
        captured_env.update(env)
        return ExecResult(exit_code=0, stdout="ok", stderr="")

    monkeypatch.setenv("DOCKER_HOST", "unix:///custom/docker.sock")
    monkeypatch.setattr(sb, "run_subprocess_exec", _fake_exec)
    sb._cli = "docker"
    sb.container_id = "cid-123"
    asyncio.run(sb.exec("echo hi"))
    assert captured_env.get("DOCKER_HOST") == "unix:///custom/docker.sock"

    # 4. EnvCLI skips delegation when _RLINF_ENV_CLI_DELEGATED=1 even with --venv set.
    monkeypatch.setenv("_RLINF_ENV_CLI_DELEGATED", "1")
    dummy_args = type("Args", (), {"venv": tmp_path / "other_venv"})()
    assert (
        EnvCLI._maybe_delegate_to_venv(
            dummy_args,
            raw_env_args=["serve", "--venv", str(tmp_path / "other_venv")],
            repo_root=REPO_ROOT,
            stream=sys.stdout,
            err_stream=sys.stderr,
        )
        is None
    )


def test_gym_wrapper_rpc_isolation_is_start_and_async_reset_filtering():
    import gymnasium as gym

    class OffloadableGymEnv(gym.Env):
        def __init__(self) -> None:
            super().__init__()
            self.num_envs = 2
            self.is_start = False
            self.offloaded = False
            self.last_is_start: bool | None = None

        def reset(
            self, *, seed: int | None = None, options: dict[str, Any] | None = None
        ):
            del seed, options
            self.last_is_start = self.is_start
            return {"obs": torch.zeros(2, 3)}, {"is_start": self.is_start}

        def step(self, action: Any):
            del action
            return (
                {"obs": torch.ones(2, 3)},
                torch.ones(2),
                torch.zeros(2, dtype=torch.bool),
                torch.zeros(2, dtype=torch.bool),
                {},
            )

        def offload(self) -> bool:
            self.offloaded = True
            return True

        def was_offloaded(self) -> bool:
            return self.offloaded

    class AsyncMinimalResetEnv(Env):
        def __init__(self) -> None:
            self.is_start = False

        async def reset(self, *, seed: int | None = None):
            return {"seed": seed, "is_start": self.is_start}, {}

        async def step(self, action: Any):
            return {"a": action}, 1.0, False, False, {}

    from rlinf.envs.wrappers import build_wrappers_from_cfg

    # 1. InsertDelay(gym.Env) hides Gymnasium wrapper-introspection methods from RPC,
    #    forwards is_start, and emits zero Gymnasium deprecation warnings.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with EnvClient.launch(
            OffloadableGymEnv,
            num_envs=2,
            shard=ShardConfig(
                seed_offset=0,
                total_num_processes=1,
            ),
            wrappers=build_wrappers_from_cfg(
                {}, delay_sampler={"type": "constant", "delay": 0.001}
            ),
        ).sync() as root:
            env0 = root[0]
            assert env0.wrappers == ("InsertDelay",)
            assert "get_wrapper_attr" not in env0.methods
            assert "has_wrapper_attr" not in env0.methods
            assert "set_wrapper_attr" not in env0.methods

            _, info = env0.reset(is_start=True)
            assert info["is_start"] is True

            offload_fn = get_env_attr(env0, "offload")
            assert callable(offload_fn)
            assert offload_fn() is True
            assert env0.was_offloaded() is True
            assert callable(get_env_attr(env0, "insert_delay_metrics"))
            assert get_env_attr(env0, "nonexistent", default="fallback") == "fallback"

    gym_deprecations = [
        w
        for w in caught
        if "gymnasium" in str(w.filename) or "wrapper" in str(w.message).lower()
    ]
    assert not gym_deprecations

    # 2. Async reset() filters unsupported kwargs and applies is_start identically to sync reset().
    async def _run_async():
        async with EnvServer(AsyncMinimalResetEnv, num_envs=1) as srv:
            async with srv.client() as c:
                obs, _ = await c.reset(
                    seed=17,
                    options={"ignored": True},
                    env_ids=[0],
                    is_start=True,
                )
                assert obs == {"seed": 17, "is_start": True}

    asyncio.run(_run_async())


def test_lease_fencing_on_stop_close_env_and_reset_cancel_race():
    entered = threading.Event()
    proceed = threading.Event()

    class SlowResetEnv(Env):
        def reset(
            self, *, seed: int | None = None, options: dict[str, Any] | None = None
        ):
            del options
            entered.set()
            proceed.wait(timeout=5.0)
            return {"seed": seed}, {}

        def step(self, action: Any):
            return {"a": action}, 0.0, False, False, {}

    async def _run():
        # 1. Cross-client /stop and /close_env must return HTTP 409 and preserve owner's env.
        async with EnvServer(StoppableEvalEnv, num_envs=[1, 1]) as srv:
            async with srv.client() as root:
                c1 = root[0]
                c2 = EnvClient(srv.url, env_index=0)
                try:
                    await c1.reset()
                    await c2.connect()
                    with pytest.raises(RPCError) as stop_err:
                        await c2.stop()
                    assert stop_err.value.status == 409
                    with pytest.raises(RPCError) as close_err:
                        await c2.close_env()
                    assert close_err.value.status == 409
                    # Owner c1 still owns env 0 intact and was not interrupted by c2.
                    obs, *_ = await c1.step(1)
                    assert obs == {"interrupted": False}
                finally:
                    await c2.close()

        # 2. cancel_group() during slow reset() fences out the stale reset with HTTP 410.
        async with EnvServer(SlowResetEnv, num_envs=1) as srv:
            async with srv.client() as c1, srv.client() as admin:
                reset_task = asyncio.create_task(
                    c1.reset(seed=9, group_id="race-group")
                )
                await asyncio.to_thread(entered.wait, 5.0)
                assert entered.is_set()
                cancelled = await admin.cancel_group("race-group")
                assert cancelled == 1
                proceed.set()
                with pytest.raises(RPCError) as race_err:
                    await reset_task
                assert race_err.value.status == 410
                health = await admin.health()
                assert health["active_envs"] == 0

    asyncio.run(_run())


def test_client_cleanup_on_close_env_and_failed_connect():
    # 1. Root SyncEnvClient.close_env() tears down HTTP clients, managed server, and loop runner.
    client = EnvClient.launch(CounterEnv, num_envs=1).sync()
    client.connect()
    srv = client.async_client._managed_server
    assert srv is not None
    client.reset(seed=3)
    client.close_env()
    assert client.async_client._shared_clients == {}
    assert client.async_client._managed_server is None
    assert srv._closed is True
    assert client._runner._closed is True

    # 2. Failed EnvClient.connect() closes any managed server it started and HTTP sessions.
    async def _run_failed_connect():
        c = EnvClient.launch(CounterEnv, num_envs=1)
        managed = c._managed_server
        assert managed is not None
        with pytest.raises(ValueError, match="Expected environment 'wrong_env'"):
            await c.connect(expected_env_name="wrong_env")
        assert c._shared_clients == {}
        assert c._managed_server is None
        assert managed._closed is True

    asyncio.run(_run_failed_connect())

    # 3. Failed `with SyncEnvClient` entry cleans up loop runner too.
    bad = EnvClient("http://127.0.0.1:1", timeout_s=0.5).sync()
    with pytest.raises(Exception):
        with bad:
            pass
    assert bad._runner._closed is True


def test_register_env_decorator_fork_guard_phase_cache_and_config_contracts(
    tmp_path: Path, monkeypatch
):
    from rlinf.cli.launcher import VenvResolver
    from rlinf.config import validate_env_sandbox_cfg
    from rlinf.envs.install.installer import EnvInstaller
    from rlinf.envs.serving.inspector import _EnvInspector
    from rlinf.scheduler import Worker

    # 1. @register_env with image= always works as a class decorator (F8).
    try:

        @register_env(
            "unit_container_decorator_env",
            sandbox="container",
            image="python:3.11-slim",
            override=True,
        )
        class DecoratedContainerEnv(Env):
            def reset(self, *, seed=None, options=None):
                del seed, options
                return {"ok": True}, {}

            def step(self, action):
                return {"a": action}, 0.0, False, False, {}

        assert isinstance(DecoratedContainerEnv, type)
        manifest = EnvRegistry.get("unit_container_decorator_env")
        assert manifest.loader is DecoratedContainerEnv
        assert manifest.image == "python:3.11-slim"
    finally:
        EnvRegistry.unregister("unit_container_decorator_env")

    # 2. Heterogeneous envs: rejects mode-level serving fields and accepts per-env fields (F9).
    bad_hetero = OmegaConf.create(
        {
            "sandboxes": {"sim": {"type": "local"}},
            "env": {
                "train": {
                    "sandbox": "sim",
                    "envs": {
                        "a": {"env_type": "maniskill", "total_num_envs": 4},
                        "b": {"env_type": "libero", "total_num_envs": 4},
                    },
                }
            },
        }
    )
    with pytest.raises(ValueError, match="cannot be set at mode level"):
        validate_env_sandbox_cfg(bad_hetero)

    good_hetero = OmegaConf.create(
        {
            "sandboxes": {"sim": {"type": "local"}},
            "env": {
                "train": {
                    "envs": {
                        "a": {
                            "env_type": "maniskill",
                            "total_num_envs": 4,
                            "python": "/opt/venv/maniskill/bin/python",
                            "sandbox": "sim",
                        },
                        "b": {
                            "env_type": "libero",
                            "total_num_envs": 4,
                            "endpoint": "http://127.0.0.1:8001",
                        },
                    }
                }
            },
        }
    )
    validate_env_sandbox_cfg(good_hetero)

    # 3. VenvResolver discovers <repo>/.rlinf/venv when .venv is absent (F10).
    fake_repo = tmp_path / "repo"
    rlinf_venv_py = fake_repo / ".rlinf" / "venv" / "bin" / "python"
    rlinf_venv_py.parent.mkdir(parents=True)
    rlinf_venv_py.write_text("#!/bin/sh\n", encoding="utf-8")
    rlinf_venv_py.chmod(0o755)
    py_path, resolved_venv = VenvResolver.resolve_python(fake_repo, base_env={})
    assert Path(py_path) == rlinf_venv_py.resolve()
    assert resolved_venv == (fake_repo / ".rlinf" / "venv").resolve()

    # 4. fork() rejects Python Env + Sandbox without get_state/load_state with HTTP 400 (F11),
    #    and /phase uses cached sandbox caps + preserves global phase on single-slot calls (F12).
    class UnforkableSandboxEnv(SandboxedEnv):
        def reset(self, *, seed=None, options=None):
            del seed, options
            return {"ready": True}, {}

        def step(self, action):
            return {"a": action}, 0.0, False, False, {}

        def offload(self) -> None:
            return None

        def onload(self) -> None:
            return None

    probe_calls = 0
    orig_probe = TrackingWorkspaceSandbox.probe

    @classmethod
    def _counting_probe(cls):
        nonlocal probe_calls
        probe_calls += 1
        return orig_probe()

    async def _run_fork_and_phase():
        nonlocal probe_calls
        async with EnvServer(
            UnforkableSandboxEnv,
            num_envs=2,
            sandbox=TrackingWorkspaceSandbox(),
        ) as srv:
            async with srv.client() as root:
                s0 = root[0]
                await s0.reset()
                with pytest.raises(RPCError) as fork_err:
                    await s0.fork(1)
                assert fork_err.value.status == 400
                assert (await root.health())["active_envs"] == 1

                # /pause must not re-invoke Sandbox.probe() and skips uninitialized slots.
                probe_calls = 0
                monkeypatch.setattr(TrackingWorkspaceSandbox, "probe", _counting_probe)
                await s0.pause()
                assert probe_calls == 0
                assert (await root.health())["paused_envs"] == 1
                await root.pause()
                assert probe_calls == 0
                assert (await root.health())["paused_envs"] == 1
                s1 = root[1]
                await s1.reset()
                await root.pause()
                assert probe_calls == 0
                assert (await root.health())["paused_envs"] == 2

        # 5. EnvInstaller.install() and ainstall() work inside a running event loop (F14).
        env_dir = tmp_path / "async_installer_dir"
        manifest_dir = tmp_path / "async_manifest"
        manifest_dir.mkdir()
        (manifest_dir / "manifest.yaml").write_text(
            "name: async_loop_env\nloader: rlinf.envs.shell:ShellEnv\nsandbox: local\n",
            encoding="utf-8",
        )
        installer = EnvInstaller(env_dir=env_dir)
        plan = installer.resolve_plan(manifest_dir)
        rec1, rep1 = installer.install(plan, verify=True)
        assert rec1.name == "async_loop_env" and rep1 is not None and rep1.passed
        rec2, rep2 = await installer.ainstall(plan, verify=True)
        assert rec2.name == "async_loop_env" and rep2 is not None and rep2.passed

        # 6. ContainerSandbox fails fast on missing image template keys (F14).
        monkeypatch.setattr(
            ContainerSandbox,
            "_detect_cli",
            staticmethod(lambda: ("/usr/bin/docker", None)),
        )
        with pytest.raises(ValueError, match="instance_id"):
            await ContainerSandbox(image="swebench/{instance_id}:latest").start(
                spec=SandboxSpec(instance_id="tpl1", task={})
            )

    asyncio.run(_run_fork_and_phase())

    # 7. Integer device without accelerator raises clear ValueError instead of hardcoding cuda (F14).
    if Worker.torch_platform is not None:
        monkeypatch.setattr(Worker.torch_platform, "is_available", lambda: False)
    with pytest.raises(ValueError, match="without an active accelerator"):
        _EnvInspector.normalize_device(0)


def test_from_yaml_embodied_recipes_and_spec_file_serve_entrypoint(
    tmp_path: Path, monkeypatch
):
    # 1. Real embodied Hydra YAMLs work without pre-set EMBODIED_PATH/REPO_PATH/LINGBOT_VLA_PATH
    #    and handle null total_num_envs cleanly (F4).
    for var in ("EMBODIED_PATH", "REPO_PATH", "EVALUATIONS_PATH", "LINGBOT_VLA_PATH"):
        monkeypatch.delenv(var, raising=False)

    beh_srv = EnvServer.from_yaml(
        REPO_ROOT / "examples/embodiment/config/behavior_ppo_openpi.yaml",
        split="train",
    )
    assert beh_srv.name == "behavior"

    dosw_srv = EnvServer.from_yaml(
        REPO_ROOT / "examples/embodiment/config/dosw1_collect_data.yaml",
        split="eval",
    )
    assert dosw_srv.num_envs == 1

    lingbot_srv = EnvServer.from_yaml(
        REPO_ROOT
        / "examples/embodiment/config/robotwin_click_bell_grpo_lingbotvla.yaml",
        split="train",
    )
    assert lingbot_srv.name == "robotwin"

    # 2. `python -m rlinf.cli env list` runs cleanly (validates `-m rlinf.cli` delegation target, F2).
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    cli_proc = subprocess.run(
        [sys.executable, "-m", "rlinf.cli", "env", "list", "--dir", str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=20.0,
        check=False,
    )
    assert cli_proc.returncode == 0, cli_proc.stderr
    assert "shell" in cli_proc.stdout
    assert "python_sandbox" not in cli_proc.stdout
    assert "swe_bench" not in cli_proc.stdout

    # 3. `rlinf env serve` execve spec-file launch runs without ready_file, prints banner,
    #    serves HTTP /health, unlinks spec, and exits cleanly on SIGTERM (F2).
    spec_dir = tmp_path / "serve_spec"
    spec_dir.mkdir()
    spec_path = spec_dir / "spec.json"
    srv = EnvServer(CounterEnv, num_envs=1, host="127.0.0.1", port=0)
    srv.write_launch_spec(
        spec_path,
        ready_path=None,
        announce_banner=True,
        unlink_spec=True,
    )
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "rlinf.envs.serving.process",
            "--spec-file",
            str(spec_path),
        ],
        env=srv.build_subprocess_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        banner = proc.stdout.readline().strip()
        assert banner.startswith("Serving env=") and " at http://" in banner
        url = banner.split(" at ", 1)[1].strip()
        assert not spec_path.exists()
        with EnvClient(url).sync() as c:
            obs, _ = c.reset(seed=12)
            assert obs == {"pos": 12}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


def test_wildcard_host_preserves_client_url():
    async def _run():
        # Binding 0.0.0.0 must not overwrite remote client URL with 127.0.0.1 on /health or /fork (F1).
        async with EnvServer(CounterEnv, num_envs=3, host="0.0.0.0", port=0) as srv:
            port = int(srv.url.rsplit(":", 1)[1])
            remote_url = f"http://127.0.0.2:{port}"
            async with EnvClient(remote_url) as c:
                assert c.url == remote_url
                assert all(entry["url"] == remote_url for entry in c.envs)
                obs, _ = await c.reset(seed=5)
                assert obs == {"pos": 5}
                assert c.url == remote_url
                (branch,) = await c.fork(1)
                assert branch.url == remote_url
                b_obs, *_ = await branch.step(2)
                assert b_obs == {"pos": 7}
                await branch.close()

    asyncio.run(_run())


def test_cooperative_stop_keyboard_interrupt():
    # Cooperative-stop KeyboardInterrupt (like DualARX5BaseEnv) maps cleanly back to
    # KeyboardInterrupt without killing EnvServer's loop or deadlocking SyncEnvClient.close() (F3).
    stop_evt = threading.Event()
    entered_evt = threading.Event()
    closed_flag: list[bool] = []

    class InterruptibleRobotEnv(Env):
        supports_cooperative_stop = True

        def reset(self, *, seed=None, options=None):
            del seed, options
            entered_evt.set()
            stop_evt.wait(timeout=5.0)
            if stop_evt.is_set():
                raise KeyboardInterrupt("ARX5 controlled stop requested")
            return {"ok": True}, {}

        def step(self, action):
            return {"a": action}, 0.0, False, False, {}

        def request_stop(self) -> None:
            stop_evt.set()

        def close(self) -> None:
            closed_flag.append(True)

    caught_exc: list[BaseException] = []
    with EnvClient.launch(InterruptibleRobotEnv, num_envs=1).sync() as root:
        env0 = root[0]

        def _run_reset() -> None:
            try:
                env0.reset()
            except BaseException as exc:
                caught_exc.append(exc)

        t = threading.Thread(target=_run_reset)
        t.start()
        assert entered_evt.wait(timeout=5.0)
        env0.request_stop()
        t.join(timeout=5.0)
        assert not t.is_alive()
        assert len(caught_exc) == 1 and isinstance(caught_exc[0], KeyboardInterrupt)
        assert "ARX5 controlled stop requested" in str(caught_exc[0])
        # Close and context exit must complete without hanging or deadlocking.
        env0.close_env()
    assert closed_flag == [True]


@pytest.mark.placement
def test_isolated_cluster_shard_discovery(tmp_path: Path):
    from rlinf.scheduler import Cluster

    # Cluster EnvServer with an isolated --dir venv advertises child envs and methods (F2).
    env_dir = tmp_path / "iso_cluster_dir"
    venv_dir = env_dir / "envs" / "iso_cluster_counter"
    (venv_dir / "bin").mkdir(parents=True)
    (venv_dir / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    py_wrapper = venv_dir / "bin" / "python"
    py_wrapper.write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n', encoding="utf-8")
    py_wrapper.chmod(0o755)

    manifest = EnvManifest(
        name="iso_cluster_counter",
        loader="test_env_server:CounterEnv",
    )

    async def _run_cluster():
        cluster = Cluster(num_nodes=1)
        async with EnvServer.from_manifest(
            manifest,
            num_envs=2,
            dir=env_dir,
            cluster=cluster,
        ) as srv:
            async with srv.client() as c:
                health = await c.health()
                assert health["capacity"] == 2
                assert len(health["envs"]) == 2
                assert "set_tag" in health["methods"]
                obs, _ = await c.reset(seed=9)
                assert obs == {"pos": 9}
                assert await c.set_tag("cluster-ok") == "cluster-ok"

    asyncio.run(_run_cluster())


def test_reset_fork_cancel_race_atomic_cleanup_and_fork_task_preservation():
    gate_started: asyncio.Event | None = None
    gate_release: asyncio.Event | None = None
    slow_mode = False
    created: list[SlowTaskSandbox] = []

    class SlowTaskSandbox(LocalWorkspaceSandbox):
        name = "slow_task_sb"

        @classmethod
        def probe(cls) -> SandboxCapabilities:
            return SandboxCapabilities(
                isolation="none",
                supports_pause=False,
                available=True,
            )

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.captured_task: dict[str, Any] = {}

        async def start(self, manifest=None, spec=None):
            nonlocal gate_started, gate_release
            resolved = self._resolve_spec(manifest, spec)
            self.captured_task = dict(resolved.task)
            self._init_local_workspace(resolved)
            created.append(self)
            if slow_mode and gate_started is not None and gate_release is not None:
                gate_started.set()
                await gate_release.wait()
            return self

        async def exec(self, command, *, timeout_s=30.0, cwd=None, env=None):
            del command, timeout_s, cwd, env
            return ExecResult(exit_code=0, stdout="ok", stderr="")

    async def _run():
        nonlocal gate_started, gate_release, slow_mode
        manifest = EnvManifest(
            name="slow_task_env",
            loader=ShellEnv,
            sandbox="slow_task_sb",
        )
        # 1. cancel_group() during slow sandbox start in _handle_reset cleans up without leak (F4).
        async with EnvServer.from_manifest(
            manifest, num_envs=3, sandbox=SlowTaskSandbox()
        ) as srv:
            async with srv.client() as c1, srv.client() as admin:
                gate_started = asyncio.Event()
                gate_release = asyncio.Event()
                slow_mode = True
                created.clear()
                reset_task = asyncio.create_task(
                    c1.reset(group_id="g-reset", options={"instance_id": "a1"})
                )
                await asyncio.wait_for(gate_started.wait(), timeout=5.0)
                assert await admin.cancel_group("g-reset") == 1
                gate_release.set()
                with pytest.raises(RPCError) as err:
                    await reset_task
                assert err.value.status == 410
                assert not srv._pool.envs[0].owners
                assert not srv._pool.envs[0].sandboxes
                assert len(created) == 1
                assert not await created[0].health()
                assert (
                    created[0].workdir is not None and not created[0].workdir.exists()
                )

                # 2. cancel_group() during slow sandbox start in _handle_fork cleans up without leak (F4).
                slow_mode = False
                created.clear()
                await c1.reset(group_id="g-fork", options={"instance_id": "a2"})
                assert len(created) == 1
                gate_started = asyncio.Event()
                gate_release = asyncio.Event()
                slow_mode = True
                fork_task = asyncio.create_task(c1.fork(1))
                await asyncio.wait_for(gate_started.wait(), timeout=5.0)
                assert await admin.cancel_group("g-fork") >= 1
                gate_release.set()
                with pytest.raises(RPCError) as fork_err:
                    await fork_task
                assert fork_err.value.status == 409
                assert all(not e.owners and not e.sandboxes for e in srv._pool.envs)
                for sb in created:
                    assert not await sb.health()
                    assert sb.workdir is not None and not sb.workdir.exists()

                # 3. fork() preserves task/last_options and step_count on pure sandboxes and recursive forks (F5).
                slow_mode = False
                created.clear()
                await c1.reset(options={"instance_id": "django__42"})
                await c1.step("echo step1")
                (b0,) = await c1.fork(1)
                assert created[-1].captured_task == {"instance_id": "django__42"}
                assert srv._pool.envs[b0.env_index].step_count == 1
                assert srv._pool.envs[b0.env_index].last_options == {
                    "instance_id": "django__42"
                }
                (b1,) = await b0.fork(1)
                assert created[-1].captured_task == {"instance_id": "django__42"}
                assert srv._pool.envs[b1.env_index].step_count == 1
                await b1.close()
                await b0.close()

    asyncio.run(_run())


def test_build_subprocess_env_activates_venv_and_cli_serve_delegation(
    tmp_path: Path, monkeypatch
):
    from rlinf.cli.env import EnvCLI

    # 1. build_subprocess_env() activates the target venv via VenvResolver.load_activate_env (F7).
    target_venv = tmp_path / "sim_venv"
    (target_venv / "bin").mkdir(parents=True)
    (target_venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    target_py = target_venv / "bin" / "python"
    target_py.write_text("#!/bin/sh\n", encoding="utf-8")
    target_py.chmod(0o755)
    (target_venv / "bin" / "activate").write_text(
        textwrap.dedent(
            f"""
            export VIRTUAL_ENV="{target_venv}"
            export PATH="{target_venv / "bin"}:$PATH"
            export CUSTOM_SIM_VAR="from_activate"
            """
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("VIRTUAL_ENV", "/opt/venv/parent_fake")
    monkeypatch.setenv(
        "PATH", f"/opt/venv/parent_fake/bin:{os.environ.get('PATH', '')}"
    )
    srv = EnvServer(CounterEnv, num_envs=1)
    child_env = srv.build_subprocess_env(target_py)
    assert child_env["VIRTUAL_ENV"] == str(target_venv.resolve())
    assert child_env["PATH"].split(os.pathsep)[0] == str(
        (target_venv / "bin").resolve()
    )
    assert child_env["CUSTOM_SIM_VAR"] == "from_activate"

    # 2. EnvCLI._maybe_delegate_to_venv replaces the process via os.execve on POSIX
    #    with standard streams (no orphaned serve children on SIGTERM), and falls back
    #    to subprocess.run when custom streams are supplied (F3).
    import io

    fake_repo = tmp_path / "repo"
    (fake_repo / "rlinf").mkdir(parents=True)
    (fake_repo / "examples").mkdir(parents=True)
    repo_venv = fake_repo / ".venv"
    (repo_venv / "bin").mkdir(parents=True)
    (repo_venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    repo_py = repo_venv / "bin" / "python"
    repo_py.write_text("#!/bin/sh\n", encoding="utf-8")
    repo_py.chmod(0o755)

    class _ExecIntercept(BaseException):
        pass

    exec_calls: list[tuple[str, list[str], dict[str, str]]] = []

    def _fake_execve(path, argv, env):
        exec_calls.append((path, list(argv), dict(env)))
        raise _ExecIntercept()

    captured_cmd: list[str] = []

    def _fake_run(cmd, **_kw):
        captured_cmd.extend(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    monkeypatch.delenv("_RLINF_ENV_CLI_DELEGATED", raising=False)
    monkeypatch.setattr(os, "execve", _fake_execve)
    monkeypatch.setattr(subprocess, "run", _fake_run)
    args = type(
        "Args",
        (),
        {
            "env_command": "serve",
            "venv": None,
            "env_dir": None,
            "cluster": True,
        },
    )()
    with pytest.raises(_ExecIntercept):
        EnvCLI._maybe_delegate_to_venv(
            args,
            raw_env_args=["serve", "--config", "cfg.yaml", "--cluster"],
            repo_root=fake_repo,
            stream=sys.stdout,
            err_stream=sys.stderr,
        )
    assert len(exec_calls) == 1
    exec_path, exec_argv, exec_env = exec_calls[0]
    assert exec_path == str(repo_py.resolve())
    assert exec_argv[:5] == [str(repo_py.resolve()), "-m", "rlinf.cli", "env", "serve"]
    assert exec_env["_RLINF_ENV_CLI_DELEGATED"] == "1"

    out_buf, err_buf = io.StringIO(), io.StringIO()
    rc = EnvCLI._maybe_delegate_to_venv(
        args,
        raw_env_args=["serve", "--config", "cfg.yaml", "--cluster"],
        repo_root=fake_repo,
        stream=out_buf,
        err_stream=err_buf,
    )
    assert rc == 0
    assert captured_cmd[:5] == [
        str(repo_py.resolve()),
        "-m",
        "rlinf.cli",
        "env",
        "serve",
    ]

    # 3. EnvCLI.handle reports missing dependencies cleanly without a raw traceback (F9).
    monkeypatch.setattr(
        EnvCLI,
        "_maybe_delegate_to_venv",
        classmethod(lambda cls, *a, **kw: None),
    )

    def _raise_missing_yaml(*_a, **_kw):
        raise ModuleNotFoundError("No module named 'yaml'", name="yaml")

    monkeypatch.setattr(EnvCLI, "_dispatch", staticmethod(_raise_missing_yaml))
    err_missing = io.StringIO()
    rc_missing = EnvCLI.handle(
        args,
        raw_env_args=["doctor"],
        repo_root=fake_repo,
        stream=io.StringIO(),
        err_stream=err_missing,
    )
    assert rc_missing == 1
    assert "'yaml'" in err_missing.getvalue()
    assert "--venv" in err_missing.getvalue()


def test_maniskill_offload_forwarding_worker_info_serialization_and_resolve_env_cls_none(
    tmp_path: Path,
):
    from rlinf.envs.serving.inspector import _EnvInspector
    from rlinf.envs.serving.process import IsolatedVenvProcess
    from rlinf.robotics.discovery.registry import RobotInfo
    from rlinf.scheduler.hardware import AcceleratorType, HardwareInfo
    from rlinf.scheduler.manager.worker_manager import WorkerInfo

    # 1. Explicit forwarding methods on delegating wrappers are discoverable by _EnvInspector (F1).
    class _DelegatingOffloadWrapper:
        def __init__(self, inner):
            self._inner = inner

        def reset(self, *args, **kwargs):
            return self._inner.reset(*args, **kwargs)

        def step(self, *args, **kwargs):
            return self._inner.step(*args, **kwargs)

        def chunk_step(self, *args, **kwargs):
            return self._inner.chunk_step(*args, **kwargs)

        def update_reset_state_ids(self):
            return self._inner.update_reset_state_ids()

        def capture_image(self):
            return self._inner.capture_image()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    wrapper_exported = _EnvInspector.collect_class_methods(_DelegatingOffloadWrapper)
    assert "update_reset_state_ids" in wrapper_exported
    assert "capture_image" in wrapper_exported

    if (
        importlib.util.find_spec("gymnasium") is not None
        and importlib.util.find_spec("sapien") is not None
        and importlib.util.find_spec("mani_skill") is not None
    ):
        from rlinf.envs.sim.maniskill.maniskill_env import ManiskillEnv

        assert _EnvInspector.supports_state_offload(ManiskillEnv)
        exported = _EnvInspector.collect_class_methods(ManiskillEnv)
        assert "update_reset_state_ids" in exported
        assert "capture_image" in exported
        assert "get_state" in exported and "load_state" in exported

    # 2. serialize_worker_info preserves GPU HardwareInfo and rejects RobotInfo subclasses (F2).
    gpu_wi = WorkerInfo(
        address=None,
        actor_name="env-0",
        rank=0,
        group_world_size=1,
        cluster_node_rank=0,
        accelerator_type=AcceleratorType.NV_GPU,
        accelerator_model="NVIDIA_A100",
        accelerator_rank=0,
        node_ip="127.0.0.1",
        node_port=0,
        available_accelerators=[0],
        hardware_infos=[HardwareInfo(type="Accelerator", model="NVIDIA_A100")],
    )
    serialized = _EnvInspector.serialize_worker_info(gpu_wi)
    assert serialized is not None
    assert serialized["hardware_infos"] == [
        {"type": "Accelerator", "model": "NVIDIA_A100"}
    ]

    # Also verify live isolated-subprocess launch succeeds with GPU HardwareInfo in WorkerInfo.
    wrapper_py = tmp_path / "gpu_wi_py"
    wrapper_py.write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n', encoding="utf-8")
    wrapper_py.chmod(0o755)

    async def _run_gpu_wi_subprocess():
        async with EnvServer(
            CounterEnv,
            num_envs=1,
            python=str(wrapper_py),
            shard=ShardConfig(seed_offset=0, total_num_processes=1, worker_info=gpu_wi),
        ) as srv:
            async with srv.client() as c:
                obs, _ = await c.reset(seed=4)
                assert obs == {"pos": 4}

    asyncio.run(_run_gpu_wi_subprocess())

    robot_wi = WorkerInfo(
        address=None,
        actor_name="env-0",
        rank=0,
        group_world_size=1,
        cluster_node_rank=0,
        accelerator_type=AcceleratorType.NV_GPU,
        accelerator_model="NVIDIA_A100",
        accelerator_rank=0,
        node_ip="127.0.0.1",
        node_port=0,
        available_accelerators=[0],
        hardware_infos=[
            RobotInfo(type="Robot", model="franka", config={"ip": "1.2.3.4"})
        ],
    )
    with pytest.raises(RuntimeError, match="RobotInfo"):
        _EnvInspector.serialize_worker_info(robot_wi)

    # 3. EnvRegistry.get("maniskill").resolve_env_cls(None) never raises AttributeError (F7).
    try:
        cls = EnvRegistry.get("maniskill").resolve_env_cls(None)
        assert cls.__name__ == "ManiskillEnv"
    except ImportError:
        pass

    # 4. IsolatedVenvProcess.write_json_atomic publishes cleanly with no leftover temp files (F8).
    ready_file = tmp_path / "ready.json"
    IsolatedVenvProcess.write_json_atomic(
        ready_file, {"url": "http://127.0.0.1:9000", "slots": []}
    )
    assert (
        json.loads(ready_file.read_text(encoding="utf-8"))["url"]
        == "http://127.0.0.1:9000"
    )
    assert [p.name for p in tmp_path.iterdir() if p.name != "gpu_wi_py"] == [
        "ready.json"
    ]


def test_lock_free_ttl_reap_displaced_fork_close_recursive_fork_and_tainted_container(
    tmp_path: Path, monkeypatch
):
    from types import SimpleNamespace

    from rlinf.envs.serving.cluster import EnvServerShardWorker

    # 1. TTL expiry on a wedged physical slot interrupts via request_stop() and closes
    #    without deadlocking unrelated slots (F3).
    step_entered = threading.Event()
    step_release = threading.Event()
    stop_called = threading.Event()
    close_called = threading.Event()

    class WedgedPhysicalEnv(Env):
        physical = True

        def reset(self, *, seed=None, options=None):
            del seed, options
            return {"ok": True}, {}

        def step(self, action):
            if action == "block":
                step_entered.set()
                step_release.wait(timeout=5.0)
            return {"action": action}, 0.0, False, False, {}

        def request_stop(self) -> None:
            stop_called.set()
            step_release.set()

        def close(self) -> None:
            close_called.set()

    # 2. Tracking session env verifies _handle_fork closes displaced env on reused slot (F4).
    next_eid = 0
    closed_eids: list[int] = []

    class TrackingSessionEnv(Env):
        def __init__(self) -> None:
            nonlocal next_eid
            self.eid = next_eid
            next_eid += 1
            self.val = 0

        def reset(self, *, seed=None, options=None):
            del options
            self.val = int(seed or 0)
            return {"val": self.val, "eid": self.eid}, {}

        def step(self, action):
            self.val += int(action)
            return {"val": self.val}, float(self.val), False, False, {}

        def close(self) -> None:
            closed_eids.append(self.eid)

    async def _run():
        # F3: Wedged env 0 expires while blocked; request_stop()+close() fire and env 1 keeps stepping.
        async with EnvServer(
            WedgedPhysicalEnv, num_envs=2, idle_timeout_s=0.3
        ) as phys_srv:
            async with (
                EnvClient(phys_srv.url, heartbeat_interval_s=0.0) as c1,
                EnvClient(phys_srv.url, heartbeat_interval_s=0.05) as c2,
            ):
                await c1.reset()
                await c2.reset()
                blocked_task = asyncio.create_task(c1.step("block"))
                await asyncio.to_thread(step_entered.wait, 5.0)
                assert step_entered.is_set()
                assert await asyncio.to_thread(stop_called.wait, 3.0)
                assert await asyncio.to_thread(close_called.wait, 3.0)
                obs2, *_ = await asyncio.wait_for(c2.step("fast"), timeout=2.0)
                assert obs2 == {"action": "fast"}
                with pytest.raises(RPCError) as blocked_err:
                    await asyncio.wait_for(blocked_task, timeout=2.0)
                assert blocked_err.value.status == 409

        # F4: _handle_fork closes displaced env on reused slot.
        closed_eids.clear()
        async with EnvServer(TrackingSessionEnv, num_envs=2) as track_srv:
            async with track_srv.client() as c1, track_srv.client() as c2:
                await c1.reset(seed=1)
                await c2.reset(seed=2)
                assert await c2.release() == 1
                (branch,) = await c1.fork(1)
                assert 1 in closed_eids
                await branch.close()

        # F5: Closing intermediate forked branch keeps grandchildren alive and trims root views.
        async with EnvServer(CounterEnv, num_envs=4) as fork_srv:
            async with fork_srv.client() as root:
                await root.reset(seed=10)
                (b0,) = await root.fork(1)
                (gc,) = await b0.fork(1)
                assert b0 in root._child_views and gc in root._child_views
                await b0.close()
                assert b0 not in root._child_views
                obs_gc, *_ = await gc.step(5)
                assert obs_gc == {"pos": 15}
                assert gc in root._child_views
            async with fork_srv.client() as check_c:
                assert (await check_c.health())["active_envs"] == 0

        # F9: ContainerSandbox.exec() timeout taints the container so health() is False.
        sb = ContainerSandbox(image="python:3.11-slim")
        sb._cli = "docker"
        sb.container_id = "cid-taint"
        sb.workdir = tmp_path
        sb._started = True
        sb._alive = True

        async def _fake_timeout(argv, *, cwd, env, timeout_s=30.0, active_procs=None):
            del argv, cwd, env, timeout_s, active_procs
            return ExecResult(exit_code=-9, stdout="", stderr="", timed_out=True)

        monkeypatch.setattr(sb, "run_subprocess_exec", _fake_timeout)
        res = await sb.exec("sleep 999", timeout_s=0.1)
        assert res.timed_out is True
        assert await sb.health() is False

    asyncio.run(_run())

    # F6: EnvServerShardWorker.start_shard() injects shard rank via ShardConfig/WrapperContext
    # without mutating spec.
    w = object.__new__(EnvServerShardWorker)
    w._rank = 2
    w._world_size = 3
    w._worker_info = SimpleNamespace(node_ip="127.0.0.1")
    w._server = None
    w._loop = None
    w._thread = None
    monkeypatch.setattr(
        EnvServerShardWorker, "has_accelerator", property(lambda _s: False)
    )
    spec = {
        "manifest": EnvManifest(
            name="shard_rank_test",
            loader="test_env_server:CounterEnv",
        ).to_dict(),
        "num_envs": 1,
        "seed_offset": 0,
        "dir": str(tmp_path),
        "warm_size": 0,
        "compression": "none",
        "device": None,
        "idle_timeout_s": 30.0,
        "wrappers": [
            {
                "target": "test_env_server:_ContextEchoWrapper",
                "kwargs": {"tag": "shard"},
            }
        ],
    }
    w._shard_spec = spec
    try:
        info = w.start_shard()
        assert info["rank"] == 2
        assert w._server is not None
        assert w._server._rank == 2
        assert w._server.wrappers == ("_ContextEchoWrapper",)
        assert "rank" not in spec["wrappers"][0]["kwargs"]
        with EnvClient(info["url"]).sync() as shard_cli:
            assert shard_cli.wrappers == ("_ContextEchoWrapper",)
            _, rst_info = shard_cli.reset(seed=5)
            assert rst_info["wrapper_ctx"] == {
                "tag": "shard",
                "rank": 2,
                "num_envs": 1,
                "env_index": 0,
                "seed_offset": 2,
            }
    finally:
        w.stop_shard()


def test_env_client_launch_in_process_zero_copy_preserves_server_contracts():
    """EnvClient.launch() dispatches zero-copy in-process while preserving all EnvServer contracts."""
    import numpy as np

    from rlinf.scheduler.connection.http import RPCError

    stop_evt = threading.Event()
    entered_evt = threading.Event()

    class _ZeroCopyEnv(Env):
        supports_cooperative_stop = True

        def __init__(self) -> None:
            self.buf = np.arange(16, dtype=np.float32)
            self._secret = "hidden"

        def reset(self, *, seed=None, options=None):
            del seed
            if options and options.get("wait_stop"):
                entered_evt.set()
                stop_evt.wait(timeout=5.0)
                if stop_evt.is_set():
                    raise KeyboardInterrupt("cooperative stop")
            if options and options.get("sleep_s"):
                time.sleep(float(options["sleep_s"]))
            return {"buf": self.buf}, {}

        def step(self, action):
            return {"buf": self.buf, "action": action}, 1.0, False, False, {}

        def _private_op(self):
            return self._secret

        def request_stop(self) -> None:
            stop_evt.set()

    async def _run():
        # 1. Default transport="auto" on managed in-process EnvServer uses zero-copy dispatch.
        async with EnvClient.launch(_ZeroCopyEnv, num_envs=2) as root:
            srv = root._managed_server
            assert srv is not None
            hc = root._get_http_client(srv.url)
            assert hc.transport == "in-process"

            s0 = root[0]
            s1 = root[1]
            obs0, _ = await s0.reset()
            obs1, _ = await s1.reset()
            assert obs0["buf"] is srv._pool.envs[0].env.buf
            assert obs1["buf"] is srv._pool.envs[1].env.buf
            step_obs, rew, *_ = await s0.step(7)
            assert step_obs["buf"] is srv._pool.envs[0].env.buf
            assert rew == 1.0

            # Whitelist enforcement (403) still applies identically.
            with pytest.raises(RPCError) as exc_info:
                await s0._invoke_rpc("_private_op", (), {})
            assert exc_info.value.status == 403

            # Timeout enforcement still raises TimeoutError.
            s0._timeout_s = 0.05
            with pytest.raises(TimeoutError):
                await s0.reset(options={"sleep_s": 0.4})
            s0._timeout_s = 30.0

            # External EnvClient(url) connecting to the same server still uses real HTTP/Connection wire transport.
            async with EnvClient(srv.url) as ext:
                await ext.connect()
                ext_hc = ext._get_http_client(srv.url)
                assert ext_hc.transport != "in-process"

        # 2. Explicit non-auto transport still uses real wire HTTPClient.
        async with EnvClient.launch(
            _ZeroCopyEnv, num_envs=1, transport="http-json"
        ) as json_client:
            srv = json_client._managed_server
            assert srv is not None
            assert json_client._get_http_client(srv.url).transport == "http-json"
            obs, _ = await json_client.reset()
            assert obs["buf"] is not srv._pool.envs[0].env.buf

    asyncio.run(_run())

    # 3. SyncEnvClient + cooperative /stop -> KeyboardInterrupt preserves _LoopRunner liveness.
    stop_evt.clear()
    entered_evt.clear()
    with EnvClient.launch(_ZeroCopyEnv, num_envs=1).sync() as sync_client:
        sync_client.connect()
        assert (
            sync_client.async_client._get_http_client(sync_client.url).transport
            == "in-process"
        )
        t = threading.Thread(
            target=lambda: (entered_evt.wait(timeout=5.0), sync_client.stop()),
            daemon=True,
        )
        t.start()
        with pytest.raises(KeyboardInterrupt):
            sync_client.reset(options={"wait_stop": True})
        t.join(timeout=5.0)
        # Subsequent call succeeds cleanly on the same SyncEnvClient.
        obs, _ = sync_client.reset()
        assert (
            obs["buf"] is sync_client.async_client._managed_server._pool.envs[0].env.buf
        )


def test_review_lifecycle_concurrency_shards_task_sandbox_and_plain_overrides(
    tmp_path: Path, monkeypatch
):
    from rlinf.envs.serving.cluster import EnvServerShardWorker
    from rlinf.envs.serving.inspector import _YamlConfigLoader
    from rlinf.scheduler.hardware import AcceleratorType
    from rlinf.scheduler.manager.worker_manager import WorkerInfo

    # 1. Multi-shard session EnvServerShardWorker derives env/seed offsets from
    #    normalized shard env counts, preventing cross-shard collisions (F4).
    shard_spec = {
        "manifest": EnvManifest(
            name="shard_session_demo",
            loader=ShellEnv,
            sandbox="local",
        ).to_dict(),
        "num_envs": 4,
        "sandbox": SandboxRegistry.serialize_blueprints({"default": LocalSandbox()}),
        "dir": str(tmp_path / "rlinf_root"),
        "warm_size": 0,
        "env_cfg": None,
        "compression": "none",
        "device": None,
        "idle_timeout_s": 60.0,
        "seed_offset": 0,
        "wrappers": [],
    }
    shard_workers: list[EnvServerShardWorker] = []
    shard_envs: list[dict[str, Any]] = []
    try:
        for rank in range(2):
            w = object.__new__(EnvServerShardWorker)
            w._shard_spec = dict(shard_spec)
            w._server = None
            w._loop = None
            w._thread = None
            w._rank = rank
            w._world_size = 2
            w._accelerator_type = AcceleratorType.NO_ACCEL
            w._worker_info = WorkerInfo(
                address=None,
                actor_name=f"shard-{rank}",
                rank=rank,
                group_world_size=2,
                cluster_node_rank=0,
                accelerator_type=AcceleratorType.NO_ACCEL,
                accelerator_model="",
                accelerator_rank=0,
                node_ip="127.0.0.1",
                node_port=0,
                available_accelerators=[],
                hardware_infos=[],
            )
            shard_workers.append(w)
            info = w.start_shard()
            shard_envs.extend(info["envs"])
        assert [e["global_index"] for e in shard_envs] == list(range(8))
        assert [e["seed_offset"] for e in shard_envs] == list(range(8))
        assert [e["total_num_processes"] for e in shard_envs] == [8] * 8
    finally:
        for w in shard_workers:
            w.stop_shard()

    # 2. Concurrent reset() calls on the same client serialize init without leaking (F5).
    init_stats = {"created": 0, "closed": 0}

    class _SlowInitEnv(Env):
        def __init__(self) -> None:
            time.sleep(0.05)
            init_stats["created"] += 1
            self.eid = init_stats["created"]

        def reset(self, *, seed=None, options=None):
            del seed, options
            return {"eid": self.eid}, {}

        def step(self, action):
            return {"eid": self.eid, "a": action}, 0.0, False, False, {}

        def close(self) -> None:
            init_stats["closed"] += 1

    # 3. _handle_close_env holds the releasing sentinel until async close() finishes (F6).
    close_events: list[str] = []
    close_started = asyncio.Event()
    allow_close_finish = asyncio.Event()

    class _SlowCloseEnv(Env):
        def __init__(self) -> None:
            close_events.append("init")

        def reset(self, *, seed=None, options=None):
            del seed, options
            close_events.append("reset")
            return {"ok": True}, {}

        def step(self, action):
            return {"a": action}, 0.0, False, False, {}

        async def close(self) -> None:
            close_events.append("close_start")
            close_started.set()
            await allow_close_finish.wait()
            close_events.append("close_end")

    # 4. Physical async Env retires via async def close() on release (F7).
    async_phys_events: list[str] = []

    class _AsyncPhysicalEnv(Env):
        physical = True

        def reset(self, *, seed=None, options=None):
            del seed, options
            return {"ok": True}, {}

        def step(self, action):
            return {"a": action}, 0.0, False, False, {}

        async def close(self) -> None:
            async_phys_events.append("close")

    # 5. Task change on second reset(options=...) replaces sandbox, and warm_size > 0
    #    skips prefill for templated container images (F8).
    seen_tasks: list[dict[str, Any]] = []
    task_sandboxes: list[LocalWorkspaceSandbox] = []

    class _RecordingTaskSandbox(LocalWorkspaceSandbox):
        name = "recording_task_sb"

        def requires_task_start(self, manifest=None) -> bool:
            del manifest
            return True

        @classmethod
        def probe(cls):
            return SandboxCapabilities(
                isolation="none",
                supports_pause=False,
                available=True,
            )

        async def start(self, manifest=None, spec=None):
            self._require_unstarted()
            resolved = self._resolve_spec(manifest, spec)
            self._init_local_workspace(resolved)
            seen_tasks.append(dict(resolved.task))
            task_sandboxes.append(self)
            return self

        async def exec(self, command, *, timeout_s=30.0, cwd=None, env=None):
            del command, timeout_s, cwd, env
            return ExecResult(exit_code=0, stdout="ok", stderr="")

    async def _run_async_checks():
        # F5: concurrent resets on one client
        async with EnvServer(_SlowInitEnv, num_envs=1) as srv:
            async with srv.client() as c:
                (o1, _), (o2, _) = await asyncio.gather(c.reset(), c.reset())
                assert o1 == {"eid": 1}
                assert o2 == {"eid": 1}
                assert init_stats["created"] == 1
        assert init_stats["closed"] == 1

        # F6: close_env blocks concurrent claim until async close completes
        close_events.clear()
        close_started.clear()
        allow_close_finish.clear()
        async with EnvServer(_SlowCloseEnv, num_envs=1) as srv:
            async with srv.client() as c1, srv.client() as c2:
                await c1.reset()
                close_task = asyncio.create_task(c1.close_env())
                try:
                    await asyncio.wait_for(close_started.wait(), timeout=5.0)
                    health_mid = await srv._handle_health()
                    assert health_mid["active_envs"] == 0
                    with pytest.raises(RPCError) as err:
                        await c2.reset()
                    assert err.value.status == 409
                finally:
                    allow_close_finish.set()
                await close_task
                await c2.reset()
        assert close_events == [
            "init",
            "reset",
            "close_start",
            "close_end",
            "init",
            "reset",
            "close_start",
            "close_end",
        ]

        # F7: Physical async Env retires cleanly via async close() on allocation release,
        # and EnvServer.close() awaits async close() on still-active physical envs.
        async_phys_events.clear()
        srv_phys = EnvServer(_AsyncPhysicalEnv, num_envs=1)
        await srv_phys.start()
        async with srv_phys.client() as c:
            await c.reset()
        assert async_phys_events == ["close"]
        async_phys_events.clear()
        c_live = srv_phys.client()
        await c_live.reset()
        await srv_phys.close()
        assert async_phys_events == ["close"]
        c_live._allocation = None
        await c_live.close()

        # F8a: second reset with different options replaces sandbox and closes old one
        seen_tasks.clear()
        task_sandboxes.clear()
        task_manifest = EnvManifest(
            name="recording_task_env",
            loader=ShellEnv,
            sandbox="recording_task_sb",
        )
        async with EnvServer.from_manifest(
            task_manifest, num_envs=1, sandbox=_RecordingTaskSandbox()
        ) as srv:
            async with srv.client() as c:
                await c.reset(options={"task_id": "issue_1"})
                assert len(task_sandboxes) == 1
                assert await task_sandboxes[0].health()
                await c.reset(options={"task_id": "issue_2"})
                assert len(task_sandboxes) == 2
                assert not await task_sandboxes[0].health()
                assert await task_sandboxes[1].health()
                # Repeating the same task reuses the active sandbox.
                await c.reset(options={"task_id": "issue_2"})
                assert len(task_sandboxes) == 2
                assert seen_tasks == [
                    {"task_id": "issue_1"},
                    {"task_id": "issue_2"},
                ]

        # F8b: warm_size > 0 with templated container image does not crash start()
        # (stub host CLI detection so the test is independent of Docker/Podman in PATH).
        monkeypatch.setattr(
            ContainerSandbox,
            "_detect_cli",
            staticmethod(lambda: ("/usr/bin/docker", None)),
        )
        tpl_manifest = EnvManifest(
            name="templated_img_env",
            loader=ShellEnv,
            sandbox="container",
            image="repo/{task_id}:latest",
        )
        async with EnvServer.from_manifest(
            tpl_manifest,
            num_envs=1,
            sandbox=ContainerSandbox(image="repo/{task_id}:latest"),
            warm_size=1,
        ) as srv:
            assert srv.warm_count == 0

        # F8c: task-independent sandboxes pop warm pool, reuse across options changes,
        # and recycle back into the warm pool on release.
        warm_manifest = EnvManifest(
            name="warm_local_env", loader=ShellEnv, sandbox="local"
        )
        async with EnvServer.from_manifest(
            warm_manifest, num_envs=2, sandbox=LocalSandbox(), warm_size=2
        ) as srv:
            assert srv.warm_count == 2
            async with srv.client() as c:
                _, info1 = await c.reset(options={"instruction": "solve task 1"})
                assert srv.warm_count == 1
                _, info2 = await c.reset(options={"instruction": "solve task 2"})
                assert info2["workdir"] == info1["workdir"]
                assert srv.warm_count == 1
            assert srv.warm_count == 2

    asyncio.run(_run_async_checks())

    # 6. Plain-YAML fallback applies dotlist overrides when omegaconf is unavailable (F10).
    plain_yaml = tmp_path / "plain_env.yaml"
    plain_yaml.write_text(
        "env:\n  train:\n    env_type: dummy\n    total_num_envs: 2\n",
        encoding="utf-8",
    )
    monkeypatch.setitem(sys.modules, "omegaconf", None)
    slices = _YamlConfigLoader.load_slices(
        plain_yaml,
        split="train",
        overrides=["env.train.total_num_envs=8", "+env.train.extra_flag=true"],
    )
    assert slices["split_dict"]["total_num_envs"] == 8
    assert slices["split_dict"]["extra_flag"] is True
    with pytest.raises(ValueError, match="key=value"):
        _YamlConfigLoader.load_slices(
            plain_yaml, split="train", overrides=["malformed_override"]
        )


def test_collocated_placement_container_isolation_teardown_shield_phase_and_async_fork(
    tmp_path: Path, monkeypatch
):
    from rlinf.envs.install.installer import EnvInstaller
    from rlinf.envs.serving.inspector import _YamlConfigLoader

    # 1. Combined comma-separated cluster.component_placement keys detect "env" (F2).
    colloc_yaml = tmp_path / "collocated_env.yaml"
    colloc_yaml.write_text(
        "cluster:\n"
        "  num_nodes: 1\n"
        "  component_placement:\n"
        "    actor,env,rollout: 0-1\n"
        "env:\n"
        "  train:\n"
        "    env_type: dummy\n"
        "    total_num_envs: 4\n",
        encoding="utf-8",
    )
    slices_oc = _YamlConfigLoader.load_slices(
        colloc_yaml, split="train", overrides=None
    )
    assert slices_oc["placement_component"] == "env"
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "omegaconf", None)
        slices_plain = _YamlConfigLoader.load_slices(
            colloc_yaml, split="train", overrides=None
        )
        assert slices_plain["placement_component"] == "env"

    no_env_yaml = tmp_path / "no_env_placement.yaml"
    no_env_yaml.write_text(
        "cluster:\n"
        "  component_placement:\n"
        "    actor,rollout: 0-1\n"
        "env:\n"
        "  train:\n"
        "    env_type: dummy\n"
        "    total_num_envs: 2\n",
        encoding="utf-8",
    )
    assert (
        _YamlConfigLoader.load_slices(no_env_yaml, split="train", overrides=None)[
            "placement_component"
        ]
        is None
    )

    # 2. ContainerSandbox marks executed containers non-recyclable while keeping
    #    health() True mid-episode, closes them on reset/release, and replenishes warm pool (F3).
    monkeypatch.setattr(
        ContainerSandbox,
        "_detect_cli",
        staticmethod(lambda: ("/usr/bin/docker", None)),
    )
    started_cids: list[str] = []
    removed_cids: list[str] = []

    async def _fake_run_cli(self, argv):
        if argv[1] == "run":
            cid = f"cid-{len(started_cids) + 1}"
            started_cids.append(cid)
            return 0, f"{cid}\n", ""
        if argv[1] == "inspect":
            cid = argv[-1]
            return (
                (0, "true false\n", "") if cid not in removed_cids else (1, "", "gone")
            )
        if argv[1] == "rm":
            removed_cids.append(argv[-1])
            return 0, "", ""
        return 0, "", ""

    async def _fake_exec(self, argv, *, cwd, env, timeout_s, active_procs=None):
        del argv, cwd, env, timeout_s, active_procs
        return ExecResult(exit_code=0, stdout="ok", stderr="")

    monkeypatch.setattr(ContainerSandbox, "_run_cli", _fake_run_cli)
    monkeypatch.setattr(ContainerSandbox, "run_subprocess_exec", _fake_exec)

    # 3. EnvServer.close() drains in-flight reaper teardowns instead of cancelling them (F4).
    teardown_state = {"started": False, "completed": False, "cancelled": False}

    # 4. Unpinned EnvClient.pause()/resume() scopes to the caller's active allocation (F5).
    phase_log: list[tuple[int, str]] = []
    next_eid = {"val": 0}

    class _TrackOffloadEnv(Env):
        def __init__(self) -> None:
            next_eid["val"] += 1
            self.eid = next_eid["val"]

        def reset(self, *, seed=None, options=None):
            del seed, options
            return {"eid": self.eid}, {}

        def step(self, action):
            return {"eid": self.eid, "a": action}, 0.0, False, False, {}

        async def offload(self) -> None:
            phase_log.append((self.eid, "offload"))

        async def onload(self) -> None:
            phase_log.append((self.eid, "onload"))

    # 5. Async get_state()/load_state() work seamlessly in _handle_fork() (F7).
    class _AsyncStateEnv(Env):
        def __init__(self) -> None:
            self.pos = 0

        def reset(self, *, seed=None, options=None):
            del options
            self.pos = int(seed or 0)
            return {"pos": self.pos}, {}

        def step(self, action):
            self.pos += int(action)
            return {"pos": self.pos}, 0.0, False, False, {}

        async def get_state(self) -> dict[str, int]:
            await asyncio.sleep(0)
            return {"pos": self.pos}

        async def load_state(self, state: dict[str, int]) -> None:
            await asyncio.sleep(0)
            self.pos = int(state["pos"])

    async def _run_async():
        # F3: executed ContainerSandbox is healthy mid-episode, not recycled on release/reset
        c_manifest = EnvManifest(
            name="container_warm_demo",
            loader=ShellEnv,
            sandbox="container",
            image="python:3.11-slim",
        )
        async with EnvServer.from_manifest(
            c_manifest,
            num_envs=2,
            sandbox=ContainerSandbox(image="python:3.11-slim"),
            warm_size=1,
        ) as srv:
            assert started_cids == ["cid-1"]
            assert srv.warm_count == 1
            async with srv.client() as c:
                await c.reset()
                sb1 = srv._pool.envs[0].sandboxes.get("default")
                assert sb1 is not None and sb1.container_id == "cid-1"
                assert sb1.is_recyclable() is True
                await c.exec("echo hi > /tmp/ep1")
                assert await sb1.health() is True
                assert sb1.is_recyclable() is False
                # Second reset on same client replaces executed container instead of reusing it.
                await c.reset()
                assert "cid-1" in removed_cids
                sb2 = srv._pool.envs[0].sandboxes.get("default")
                assert sb2 is not None and sb2.container_id != "cid-1"
                await c.exec("echo hi2 > /tmp/ep2")
            # Release closed executed container cid-2 and replenished warm pool with a fresh cid.
            assert "cid-2" in removed_cids
            if srv._runtime.warm_refill_task is not None:
                await srv._runtime.warm_refill_task
            warm_default = srv._runtime.warm_sandboxes_by_role.get("default", [])
            assert len(warm_default) == 1
            assert warm_default[0].container_id not in removed_cids

        # F4: EnvServer.close() shields and awaits in-flight reaper teardown
        close_started = asyncio.Event()

        class _SlowCloseSandbox(LocalWorkspaceSandbox):
            name = "slow_close_reap_sb"

            @classmethod
            def probe(cls):
                return SandboxCapabilities(
                    isolation="none",
                    supports_pause=False,
                    available=True,
                )

            async def start(self, manifest=None, spec=None):
                self._require_unstarted()
                self._init_local_workspace(self._resolve_spec(manifest, spec))
                return self

            async def exec(self, command, *, timeout_s=30.0, cwd=None, env=None):
                del command, timeout_s, cwd, env
                return ExecResult(exit_code=0, stdout="", stderr="")

            async def close(self) -> None:
                teardown_state["started"] = True
                close_started.set()
                try:
                    await asyncio.sleep(0.15)
                except asyncio.CancelledError:
                    teardown_state["cancelled"] = True
                    raise
                await super().close()
                teardown_state["completed"] = True

        reap_manifest = EnvManifest(
            name="reap_shield_demo",
            loader=ShellEnv,
            sandbox="slow_close_reap_sb",
        )
        srv_reap = EnvServer.from_manifest(
            reap_manifest,
            num_envs=1,
            sandbox=_SlowCloseSandbox(),
            idle_timeout_s=0.1,
        )
        await srv_reap.start()
        c_reap = EnvClient(srv_reap.url, heartbeat_interval_s=0.0)
        await c_reap.reset()
        await asyncio.wait_for(close_started.wait(), timeout=5.0)
        await srv_reap.close()
        assert teardown_state == {
            "started": True,
            "completed": True,
            "cancelled": False,
        }
        await c_reap.close()

        # F5: unpinned pause()/resume() scopes to caller's active allocation; unallocated admin broadcasts
        phase_log.clear()
        async with EnvServer(_TrackOffloadEnv, num_envs=2) as srv_phase:
            async with (
                srv_phase.client() as c1,
                srv_phase.client() as c2,
                srv_phase.client() as admin,
            ):
                o1, _ = await c1.reset()
                o2, _ = await c2.reset()
                assert o1["eid"] != o2["eid"]
                await c1.pause()
                assert phase_log == [(o1["eid"], "offload")]
                await c1.resume()
                assert phase_log == [(o1["eid"], "offload"), (o1["eid"], "onload")]
                phase_log.clear()
                await admin.pause()
                assert sorted(phase_log) == [
                    (o1["eid"], "offload"),
                    (o2["eid"], "offload"),
                ]

        # F6: EnvInstaller.verify() succeeds for templated container images without task keys
        installer = EnvInstaller(env_dir=tmp_path / "inst_root")
        tpl_manifest = EnvManifest(
            name="templated_verify_demo",
            loader=ShellEnv,
            sandbox="container",
            image="python:{ver}-slim",
        )
        report = await installer.verify(
            "templated_verify_demo",
            sandbox=ContainerSandbox(image="python:{ver}-slim"),
            manifest=tpl_manifest,
        )
        assert report.passed is True
        assert "deferred" in report.detail

        # F7: _handle_fork() awaits async get_state()/load_state()
        async with EnvServer(_AsyncStateEnv, num_envs=3) as srv_fork:
            async with srv_fork.client() as c:
                await c.reset(seed=7)
                await c.step(5)
                (b0,) = await c.fork(1)
                obs, *_ = await b0.step(3)
                assert obs == {"pos": 15}
                await b0.close()

    asyncio.run(_run_async())


def test_unbounded_timeout_and_nested_omegaconf_interpolation(monkeypatch):
    from rlinf.envs.layout import EnvLayout
    from rlinf.envs.serving.inspector import _EnvInspector
    from rlinf.workers.env.env_worker import EnvWorker

    class _SlowResetEnv(Env):
        def reset(self, *, seed=None, options=None):
            del options
            time.sleep(0.08)
            return {"seed": seed}, {}

        def step(self, action):
            return {"action": action}, 1.0, False, False, {}

        def request_stop(self) -> None:
            return None

    async def _run_timeout_checks():
        # Bounded timeout rejects a slow reset.
        async with EnvClient.launch(_SlowResetEnv, timeout_s=0.02) as bounded:
            with pytest.raises(TimeoutError):
                await bounded.reset(seed=1)

        # Unbounded timeout_s=None completes reset/step/stop/release without TypeError.
        async with EnvClient.launch(_SlowResetEnv, timeout_s=None) as unbounded:
            obs, _ = await unbounded.reset(seed=7)
            assert obs == {"seed": 7}
            obs2, reward, *_ = await unbounded.step("go")
            assert obs2 == {"action": "go"} and reward == 1.0
            assert await unbounded.stop() == 1
            assert await unbounded.release() == 1

        # Network client with timeout_s=None also supports reset/step/release.
        async with EnvServer(_SlowResetEnv, num_envs=1) as srv:
            async with srv.client(timeout_s=None) as net_client:
                obs, _ = await net_client.reset(seed=9)
                assert obs == {"seed": 9}
                assert await net_client.release() == 1

    asyncio.run(_run_timeout_checks())

    # EnvWorker local launch disables the 120s request cutoff to match direct calls.
    monkeypatch.setitem(
        EnvRegistry._MANIFESTS,
        "maniskill",
        EnvManifest(name="maniskill", batched=True, loader=VectorSimEnv),
    )
    train_cfg = OmegaConf.create(
        {
            "env_type": "maniskill",
            "total_num_envs": 2,
            "max_steps_per_rollout_epoch": 2,
            "max_episode_steps": 2,
            "auto_reset": True,
            "ignore_terminations": False,
            "video_cfg": {"save_video": False},
        }
    )
    worker = object.__new__(EnvWorker)
    worker.cfg = OmegaConf.create({"env": {"train": train_cfg}})
    worker.stage_num = 1
    worker._rank = 0
    worker._worker_info = None
    worker.env_list = []
    worker.eval_env_list = []
    worker.torch_platform = None
    worker.train_assignment = EnvLayout(train_cfg, 1, "env.train").assign(0)
    worker.env_list = worker._setup_env_and_wrappers(
        worker.train_assignment,
        num_envs_per_stage=2,
        insert_delay=False,
        split="train",
    )
    try:
        assert worker.env_list[0].async_client._timeout_s is None
        obs, _ = worker.env_list[0].reset()
        assert obs["states"].shape == (2, 4)
    finally:
        worker._close_env_clients()

    # _EnvInspector.to_cfg_obj keeps attached DictConfigs bound to root interpolations
    # while still converting plain dicts into DictConfig.
    root_cfg = OmegaConf.create(
        {
            "runner": {"logger": {"log_path": "/tmp/rlinf-run"}},
            "env": {
                "train": {
                    "video_cfg": {
                        "save_video": True,
                        "video_base_dir": "${runner.logger.log_path}/video",
                        "nested": {"out": "${runner.logger.log_path}/nested"},
                    }
                }
            },
        }
    )
    preserved = _EnvInspector.to_cfg_obj(root_cfg.env.train.video_cfg)
    assert preserved is root_cfg.env.train.video_cfg
    assert preserved.video_base_dir == "/tmp/rlinf-run/video"
    assert preserved.nested.out == "/tmp/rlinf-run/nested"

    wrapped_plain = _EnvInspector.to_cfg_obj({"save_video": False, "fps": 15})
    assert OmegaConf.is_config(wrapped_plain)
    assert wrapped_plain.fps == 15


class _StatefulProcessEnv(Env):
    """Real single-instance env supporting state snapshot/restore for BatchVectorEnv tests."""

    def __init__(self, slot: int = 0) -> None:
        self.slot = slot
        self.pos = slot * 10
        self.flag = True

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None:
            self.pos = int(seed)
        else:
            self.pos = self.slot * 10
        tag = (options or {}).get("tag", "default")
        return {"vec": np.array([self.pos, self.slot], dtype=np.float32)}, {"tag": tag}

    def step(self, action: Any):
        delta = int(action)
        self.pos += delta
        return (
            {"vec": np.array([self.pos, self.slot], dtype=np.float32)},
            float(delta),
            self.pos >= 100,
            False,
            {"slot": self.slot, "pid": os.getpid()},
        )

    def set_flag(self, enabled: bool) -> bool:
        self.flag = bool(enabled)
        return self.flag

    def add_pair(self, base: int, delta: int) -> int:
        self.pos += base + delta
        return self.pos

    def sleep_and_pid(self, delay: float) -> int:
        time.sleep(delay)
        return os.getpid()

    def apply_fn(self, fn) -> int:
        self.pos = int(fn(self.pos))
        return self.pos

    def maybe_fail(self, fail_slot: int) -> int:
        if self.slot == fail_slot:
            raise ValueError(f"boom on slot {self.slot}")
        return self.pos

    def make_tensor_payload(self, use_cuda: bool = False) -> dict[str, Any]:
        cpu_t = torch.arange(4, dtype=torch.float32) + float(self.pos)
        cpu_t.share_memory_()
        out: dict[str, Any] = {"cpu": cpu_t}
        if use_cuda and torch.cuda.is_available():
            out["cuda"] = torch.arange(4, dtype=torch.float32, device="cuda") + float(
                self.pos
            )
        return out

    def make_large_payload(self) -> dict[str, Any]:
        return {
            "tensor": torch.full((64, 64, 32), float(self.pos), dtype=torch.float32),
            "array": np.full((128, 128, 6), self.pos % 256, dtype=np.uint8),
        }

    def get_state(self) -> bytes:
        return json.dumps(
            {"slot": self.slot, "pos": self.pos, "flag": self.flag}
        ).encode()

    def load_state(self, state: bytes) -> None:
        data = json.loads(state.decode())
        self.slot = int(data["slot"])
        self.pos = int(data["pos"])
        self.flag = bool(data["flag"])


@pytest.mark.parametrize("in_process", [False, True])
def test_batch_vector_env_broadcast_scatter_subset_indexing_and_errors(
    in_process: bool,
):
    from rlinf.envs import BatchVectorEnv, per_env

    fns = [functools.partial(_StatefulProcessEnv, i) for i in range(3)]
    with BatchVectorEnv(fns, in_process=in_process) as group:
        assert len(group) == 3
        assert group.in_process is in_process

        # Broadcast to all workers.
        assert group.set_flag(False) == [False, False, False]

        # Broadcast + per_env scatter simultaneously.
        assert group.add_pair(1, per_env([10, 20, 30])) == [11, 31, 51]

        # Single-worker bare return + negative index.
        assert group[0].add_pair(0, 5) == 16
        assert group[-1].add_pair(0, 4) == 55
        with pytest.raises(IndexError):
            _ = group[5]

        # Subset targeting in custom order, numpy scalar/array, duplicate index, and empty.
        assert group.on(np.array([2, 0])).add_pair(0, per_env([1, 2])) == [56, 18]
        assert group.on(np.int64(1)).add_pair(0, 2) == [33]
        assert group.on([0, 0]).add_pair(0, per_env([1, 2])) == [19, 21]
        assert group.on([]).set_flag(True) == []

        # Cloudpickled local closure passed via per_env().
        closures = [lambda x, k=k: x + k for k in (100, 200, 300)]
        assert group.apply_fn(per_env(closures)) == [121, 233, 356]

        # Invalid per_env length fails before sending; pipes stay clean.
        with pytest.raises(ValueError, match="expected 3"):
            group.add_pair(0, per_env([1, 2]))

        # Remote exception preserves exception type and keeps pipes synchronized.
        with pytest.raises(ValueError, match="boom on slot 1"):
            group.maybe_fail(1)
        assert group.add_pair(0, 0) == [121, 233, 356]

        # Subprocess mode executes scatter-gather in parallel across workers.
        if not in_process:
            t0 = time.monotonic()
            pids = group.sleep_and_pid(0.12)
            elapsed = time.monotonic() - t0
            assert len(set(pids)) == 3
            assert os.getpid() not in pids
            assert elapsed < 0.32

    assert group.is_closed
    with pytest.raises(RuntimeError, match="closed"):
        group.set_flag(True)


def test_batch_vector_env_respawn_offload_and_tensor_ownership():
    from rlinf.envs import BatchVectorEnv, per_env

    fns = [functools.partial(_StatefulProcessEnv, i) for i in range(2)]
    with BatchVectorEnv(fns, offload="process_respawn") as group:
        pids_before = group.sleep_and_pid(0.0)
        assert group.add_pair(0, per_env([7, 13])) == [7, 23]

        # Receive CPU shared (and CUDA if available) tensors before offload.
        use_cuda = torch.cuda.is_available()
        tensors = group.make_tensor_payload(use_cuda=use_cuda)

        # Offload saves state and terminates workers.
        group.offload(keep_state=True)
        assert group.is_offloaded
        assert group.has_saved_state
        # Detached tensors remain valid after child processes exit.
        torch.testing.assert_close(
            tensors[0]["cpu"], torch.tensor([7.0, 8.0, 9.0, 10.0])
        )
        if use_cuda:
            torch.testing.assert_close(
                tensors[1]["cuda"].cpu(), torch.tensor([23.0, 24.0, 25.0, 26.0])
            )

        # Explicit onload respawns fresh worker processes and restores exact state.
        assert group.onload() is True
        assert not group.is_offloaded
        pids_after = group.sleep_and_pid(0.0)
        assert set(pids_before).isdisjoint(set(pids_after))
        assert group.add_pair(0, 0) == [7, 23]

        # Auto-onload triggers transparently on any method call after offload.
        group.offload(keep_state=True)
        assert group.add_pair(0, 1) == [8, 24]
        assert not group.is_offloaded

        # keep_state=False drops saved state and respawns cleanly from scratch.
        group.offload(keep_state=False)
        assert group.onload() is False
        assert group.add_pair(0, 0) == [0, 10]


def test_process_sandbox_batch_vector_env_and_migrated_worker_wrappers():
    from rlinf.envs import (
        BatchVectorEnv,
        ProcessSandbox,
        SandboxRegistry,
        per_env,
    )
    from rlinf.envs.sim.robocasa.utils import RobocasaWorkerEnv

    # 1. ProcessSandbox is registered as a hosting sandbox (supports_env_host=True, supports_exec=False),
    #    and built-in isaaclab / polaris manifests declare sandbox="process" cleanly.
    assert "process" in SandboxRegistry.list_sandboxes()
    proc_caps = ProcessSandbox.probe()
    assert proc_caps.supports_env_host is True
    assert proc_caps.supports_exec is False
    assert EnvRegistry.get("isaaclab").sandbox == "process"
    assert EnvRegistry.get("polaris").sandbox == "process"
    assert EnvRegistry.get("libero").sandbox is None
    assert EnvRegistry.get("shell").sandbox == "nono"

    # 2. BatchVectorEnv wraps Env × N transparently in subprocess mode with offload.
    with BatchVectorEnv(
        [functools.partial(_StatefulProcessEnv, i) for i in range(3)],
        offload="process_respawn",
    ) as vec:
        assert vec.num_envs == 3
        obs, info = vec.reset(seed=10, options={"tag": "init"})
        np.testing.assert_array_equal(
            obs["vec"], np.array([[10, 0], [11, 1], [12, 2]], dtype=np.float32)
        )
        assert [item["tag"] for item in info["per_env"]] == ["init", "init", "init"]

        obs2, rewards, terms, truncs, _ = vec.step([1, 2, 3])
        np.testing.assert_array_equal(
            obs2["vec"], np.array([[11, 0], [13, 1], [15, 2]], dtype=np.float32)
        )
        assert rewards == [1.0, 2.0, 3.0]
        assert terms == [False, False, False] and truncs == [False, False, False]

        # Partial reset + chunk_step + offload/onload.
        partial_obs, _ = vec.reset(seed=[50], env_ids=[1])
        np.testing.assert_array_equal(
            partial_obs["vec"], np.array([[50, 1]], dtype=np.float32)
        )
        chunk_obs, chunk_rews, _, _, _ = vec.chunk_step([[1, 2], [3, 4], [5, 6]])
        assert len(chunk_obs) == 2
        assert chunk_rews == [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]

        vec.offload(keep_state=True)
        assert vec.onload() is True
        obs3, *_ = vec.step([0, 0, 0])
        np.testing.assert_array_equal(
            obs3["vec"], np.array([[14, 0], [57, 1], [26, 2]], dtype=np.float32)
        )

    # 3. Migrated RobocasaWorkerEnv + _IsaacLabWorkerEnv work over BatchVectorEnv / ProcessEnv.
    class _FakeRobocasaSim:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.closed = False

        def reset(self):
            return {"tag": self.tag}

        def step(self, action):
            return {"tag": self.tag, "a": action}, 1.0, False, {}

        def _check_success(self):
            return self.tag == "reconfigured"

        def get_ep_meta(self):
            return {"lang": self.tag}

        def close(self):
            self.closed = True

    with BatchVectorEnv(
        [
            functools.partial(RobocasaWorkerEnv, lambda t=t: _FakeRobocasaSim(t))
            for t in ("a", "b")
        ]
    ) as rc_group:
        reset_out = rc_group.call("reset")
        assert [r[1]["ep_meta"]["lang"] for r in reset_out] == ["a", "b"]
        rc_group.on([1]).reconfigure(
            per_env([lambda: _FakeRobocasaSim("reconfigured")])
        )
        step_out = rc_group.call("step", per_env([1, 2]))
        assert [r[3]["success"] for r in step_out] == [False, True]
        assert [r[3]["ep_meta"]["lang"] for r in step_out] == ["a", "reconfigured"]

    class _FakeSimApp:
        def __init__(self, log_file: str) -> None:
            self._log_file = log_file

        def close(self) -> None:
            Path(self._log_file).write_text("sim_app_closed", encoding="utf-8")

    class _FakeIsaacEnv:
        device = torch.device("cpu")

        def reset(self, seed=None, env_ids=None):
            return {
                "seed": seed,
                "ids": env_ids.tolist() if env_ids is not None else None,
            }, {}

        def step(self, action):
            return (
                {"act": action},
                torch.ones(2),
                torch.zeros(2, dtype=torch.bool),
                torch.zeros(2, dtype=torch.bool),
                {},
            )

        def close(self) -> None:
            return None

    with tempfile.TemporaryDirectory() as tmpdir:
        marker = str(Path(tmpdir) / "closed.txt")
        proc_sb = ProcessSandbox()

        class _FakeIsaacVectorEnv(VectorEnv):
            num_envs = 2
            device = torch.device("cpu")

            def __init__(self, log_file: str) -> None:
                self._env = _FakeIsaacEnv()
                self._sim_app = _FakeSimApp(log_file)

            def reset(self, *, seed=None, options=None, env_ids=None):
                del options
                return self._env.reset(seed=seed, env_ids=env_ids)

            def step(self, actions):
                return self._env.step(actions)

            def close(self) -> None:
                self._env.close()
                self._sim_app.close()

        with proc_sb.host_env(
            functools.partial(_FakeIsaacVectorEnv, marker), default_num_envs=2
        ) as worker:
            obs, _ = worker.reset(seed=7, env_ids=torch.tensor([0, 1]))
            assert obs == {"seed": 7, "ids": [0, 1]}
            step_obs, rew, *_ = worker.step(torch.tensor([1.0, 2.0]))
            torch.testing.assert_close(step_obs["act"], torch.tensor([1.0, 2.0]))
            torch.testing.assert_close(rew, torch.ones(2))
        assert Path(marker).read_text(encoding="utf-8") == "sim_app_closed"


def test_phase2_standalone_zero_torch_zero_ray_import(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[2]
    ext_file = tmp_path / "standalone_ext_probe.py"
    ext_file.write_text(
        "from rlinf.envs import EnvManifest, EnvRegistry\n"
        "def register():\n"
        "    EnvRegistry.register(EnvManifest(name='standalone_ext_env', sandbox='local'))\n",
        encoding="utf-8",
    )
    script = """
import sys
from rlinf.envs.sandbox import LocalSandbox, SandboxRegistry

assert "msgpack" not in sys.modules, "sandbox import must not pull msgpack"
assert "numpy" not in sys.modules, "sandbox import must not pull numpy"
assert "torch" not in sys.modules, "sandbox import must not pull torch"
assert "ray" not in sys.modules, "sandbox import must not pull ray"
assert "local" in SandboxRegistry.list_sandboxes()
assert "process" in SandboxRegistry.list_sandboxes()
assert "venv" not in SandboxRegistry.list_sandboxes()
assert SandboxRegistry.get("local") is LocalSandbox
assert SandboxRegistry.get("process").probe().supports_env_host is True
assert "msgpack" not in sys.modules, "SandboxRegistry must stay pure Python"
assert "torch" not in sys.modules, "RLINF_EXT_MODULE load must not pull torch"
assert "ray" not in sys.modules, "RLINF_EXT_MODULE load must not pull ray"

from rlinf.envs import (
    BatchVectorEnv,
    Env,
    EnvRegistry,
    ProcessConfig,
    ProcessSandbox,
    ShellEnv,
    WrapperContext,
    WrapperSpec,
    build_wrappers_from_cfg,
    per_env,
)

built_specs = build_wrappers_from_cfg(
    {"video_cfg": {"save_video": True, "video_base_dir": "/tmp"}}
)
assert [s.display_name for s in built_specs] == ["RecordVideo"]
assert "torch" not in sys.modules, "torch should not be imported"
assert "ray" not in sys.modules, "ray should not be imported"
assert "imageio" not in sys.modules, "imageio should not be imported"
assert "gymnasium" not in sys.modules, "gymnasium should not be imported"
assert "maniskill" in EnvRegistry.list_envs()
assert "standalone_ext_env" in EnvRegistry.list_envs()
assert EnvRegistry.get("libero").batched is True

class TinyEnv(Env):
    def __init__(self, base=0):
        self.val = base
    def reset(self, *, seed=None, options=None):
        self.val = int(seed or 0)
        return self.val, {}
    def step(self, action):
        self.val += int(action)
        return self.val, float(action), False, False, {}
    def render_big(self):
        import numpy as np
        return np.full((128, 128, 6), self.val, dtype=np.uint8)
    def get_state(self):
        return str(self.val).encode()
    def load_state(self, state):
        self.val = int(state.decode())

with BatchVectorEnv(TinyEnv, num_envs=2, offload="process_respawn") as vec:
    obs, _ = vec.reset(seed=5)
    assert obs == [5, 6]
    obs, rew, *_ = vec.step([2, 3])
    assert obs == [7, 9] and rew == [2.0, 3.0]
    # Exercise LocalConnection SHM path (> 64 KiB) without importing torch or ray.
    frames = vec.render_big()
    assert len(frames) == 2 and frames[0].shape == (128, 128, 6) and int(frames[0][0, 0, 0]) == 7
    assert int(frames[1][0, 0, 0]) == 9
    vec.offload(keep_state=True)
    assert vec.onload() is True
    obs, *_ = vec.step([1, 1])
    assert obs == [8, 10]

assert "torch" not in sys.modules, "torch must stay unloaded after BatchVectorEnv run"
assert "ray" not in sys.modules, "ray must stay unloaded after BatchVectorEnv run"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(repo_root),
        env={
            **os.environ,
            "PYTHONPATH": f"{tmp_path}{os.pathsep}{repo_root}",
            "RLINF_EXT_MODULE": "standalone_ext_probe",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Standalone check failed:\n{proc.stdout}\n{proc.stderr}"
    )


class _StateOffloadVectorEnv(VectorEnv):
    """Minimal stateful VectorEnv with get_state/load_state for EnvServer offload tests."""

    metadata: dict[str, Any] = {"render_fps": 10}

    def __init__(
        self,
        cfg: Any = None,
        num_envs: int = 2,
        seed_offset: int = 0,
        total_num_processes: int = 1,
        worker_info: Any = None,
    ) -> None:
        del total_num_processes, worker_info
        self.cfg = cfg
        self.num_envs = int(num_envs)
        self.seed = 100 + int(seed_offset)
        self.reset_count = 0
        self.step_count = 0
        self._initialized = False

    def reset(
        self, seed: Any = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        del seed, options
        self._initialized = True
        self.reset_count += 1
        self.step_count = 0
        obs = {"main_images": np.zeros((self.num_envs, 4, 4, 3), dtype=np.uint8)}
        return obs, {"pid": os.getpid()}

    def step(self, action: Any = 1):
        self.step_count += int(action)
        obs = {
            "main_images": np.full(
                (self.num_envs, 4, 4, 3), self.step_count % 256, dtype=np.uint8
            )
        }
        return (
            obs,
            np.ones(self.num_envs, dtype=np.float32),
            np.zeros(self.num_envs, dtype=bool),
            np.zeros(self.num_envs, dtype=bool),
            {"pid": os.getpid()},
        )

    def counts(self) -> tuple[int, int, int]:
        return self.reset_count, self.step_count, os.getpid()

    def get_state(self) -> bytes | None:
        if not self._initialized:
            return None
        return json.dumps(
            {"reset_count": self.reset_count, "step_count": self.step_count}
        ).encode()

    def load_state(self, state: bytes) -> None:
        data = json.loads(state.decode())
        self.reset_count = int(data["reset_count"])
        self.step_count = int(data["step_count"])
        self._initialized = True

    def close(self) -> None:
        return None


def test_phase2_review_regressions_process_group_sandbox_server_and_batch_vec():
    import inspect

    from rlinf.envs import BatchVectorEnv, per_env

    # F3: Scatter serialization failure on worker > 0 still drains earlier workers.
    with BatchVectorEnv(
        [functools.partial(_StatefulProcessEnv, i) for i in range(2)]
    ) as group:
        with pytest.raises(TypeError):
            group.add_pair(0, per_env([10, threading.Lock()]))
        # Worker 0 received 10 and was drained; worker 1 was never sent the lock.
        assert group.add_pair(0, per_env([1, 2])) == [11, 12]

    # F7: EnvServer.from_manifest honors a custom manifest reusing a built-in name.
    custom_manifest = EnvManifest(name="libero", batched=True, loader=VectorSimEnv)

    async def _check_custom_manifest():
        async with EnvServer.from_manifest(custom_manifest, num_envs=2) as srv:
            assert srv._runtime.resolve_factory() is VectorSimEnv
            async with srv.client() as client:
                obs, _ = await client.reset(seed=9)
                torch.testing.assert_close(obs["states"], torch.full((2, 4), 9.0))

    asyncio.run(_check_custom_manifest())

    # F8: BatchVectorEnv over LocalConnection returns owned tensors/arrays that
    # survive child offload/termination and leaves no orphaned /dev/shm segments.
    with BatchVectorEnv(
        [functools.partial(_StatefulProcessEnv, 3)],
        offload="process_respawn",
    ) as group:
        # F5: onload() exposes no dead `force` knob on BatchVectorEnv.
        assert "force" not in inspect.signature(group.onload).parameters
        large_cpu = group[0].make_large_payload()
        assert not large_cpu["tensor"].is_shared()
        peer_pool = group._pool._conns[0]._peer_pool_name
        assert peer_pool is not None
        group.offload(keep_state=False)
        torch.testing.assert_close(
            large_cpu["tensor"], torch.full((64, 64, 32), 30.0, dtype=torch.float32)
        )
        assert int(large_cpu["array"][0, 0, 0]) == 30
        assert not Path(f"/dev/shm/{peer_pool}").exists()

    # F9: BatchVectorEnv accepts numpy integral seeds, rejects bool, has no _last_obs.
    with BatchVectorEnv(
        [functools.partial(_StatefulProcessEnv, i) for i in range(2)],
        in_process=True,
    ) as vec:
        assert not hasattr(vec, "_last_obs")
        obs, _ = vec.reset(seed=np.int64(42))
        np.testing.assert_array_equal(
            obs["vec"], np.array([[42, 0], [43, 1]], dtype=np.float32)
        )
        with pytest.raises(TypeError, match="seed"):
            vec.reset(seed=True)


def test_phase2_review_regressions_sim_closures_and_d4rl_seed(tmp_path: Path):
    import cloudpickle

    from rlinf.envs.sim.isaaclab.tasks.stack_cube import IsaaclabStackCubeEnv
    from rlinf.envs.sim.robocasa.robocasa_env import RobocasaEnv

    # F1: RobocasaEnv.get_env_fns() does not capture self and imports robocasa in child.
    rc = object.__new__(RobocasaEnv)
    rc.num_envs = 1
    rc.task_ids = np.array([0], dtype=np.int32)
    rc.task_names = ["PnPCounterToCab"]
    rc.env_seeds = [123]
    rc.cfg = OmegaConf.create(
        {
            "image_space": "2views",
            "init_params": {"camera_widths": 64, "camera_heights": 64},
            "robot_name": "PandaOmron",
        }
    )
    rc._poison_lock = threading.Lock()
    rc_fns = rc.get_env_fns()
    # Fails with TypeError if env_fn accidentally closes over `self`.
    assert cloudpickle.dumps(rc_fns[0])

    # Run rc_fns[0] inside a fresh spawned child with stub robocasa + robosuite packages
    # to confirm `import robocasa` executes before `robosuite.make`.
    stub_dir = tmp_path / "stub_pkgs"
    (stub_dir / "robocasa").mkdir(parents=True)
    (stub_dir / "robosuite").mkdir(parents=True)
    (stub_dir / "robocasa" / "__init__.py").write_text(
        "IMPORTED = True\n", encoding="utf-8"
    )
    (stub_dir / "robosuite" / "__init__.py").write_text(
        textwrap.dedent(
            """
            import sys

            def make(**kwargs):
                assert "robocasa" in sys.modules, "robocasa must be imported before robosuite.make"
                return kwargs
            """
        ),
        encoding="utf-8",
    )
    (stub_dir / "robosuite" / "controllers.py").write_text(
        "def load_composite_controller_config(controller=None, robot=None):\n"
        "    return {'controller': controller, 'robot': robot}\n",
        encoding="utf-8",
    )
    payload_path = tmp_path / "rc_fn.pkl"
    payload_path.write_bytes(cloudpickle.dumps(rc_fns[0]))
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import cloudpickle, pathlib; "
                f"fn = cloudpickle.loads(pathlib.Path({str(payload_path)!r}).read_bytes()); "
                "res = fn(); "
                "assert res['env_name'] == 'PnPCounterToCab' "
                "and res['camera_names'] == ['robot0_agentview_left', 'robot0_eye_in_hand']"
            ),
        ],
        env={
            **os.environ,
            "PYTHONPATH": f"{stub_dir}{os.pathsep}{REPO_ROOT}",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Robocasa child check failed:\n{proc.stderr}"

    # StackCube _make_env_function() must not capture self either.
    sc = object.__new__(IsaaclabStackCubeEnv)
    sc.isaaclab_env_id = "Isaac-Stack-Cube-Franka-IK-Rel-v0"
    sc.seed = 7
    sc.cfg = OmegaConf.create(
        {
            "init_params": {
                "num_envs": 2,
                "wrist_cam": {"height": 64, "width": 64},
                "table_cam": {"height": 64, "width": 64},
            }
        }
    )
    sc._poison_lock = threading.Lock()
    sc_fn = sc._make_env_function()
    assert cloudpickle.dumps(sc_fn)

    # F6: CalvinEnv.get_env_fns() must not capture self (tested in isolated subprocess
    # with stub calvin packages so dummy CI runners stay untouched).
    calvin_stub = tmp_path / "calvin_stubs"
    (calvin_stub / "calvin_env").mkdir(parents=True)
    (calvin_stub / "calvin_agent" / "evaluation").mkdir(parents=True)
    (calvin_stub / "calvin_env" / "__init__.py").write_text("", encoding="utf-8")
    (calvin_stub / "calvin_agent" / "__init__.py").write_text("", encoding="utf-8")
    (calvin_stub / "calvin_agent" / "evaluation" / "__init__.py").write_text(
        "", encoding="utf-8"
    )
    (calvin_stub / "calvin_agent" / "evaluation" / "utils.py").write_text(
        "def get_env_state_for_initial_condition(*a, **kw):\n    return None, None\n"
        "def temp_seed(*a, **kw):\n    return None\n",
        encoding="utf-8",
    )
    (calvin_stub / "calvin_agent" / "evaluation" / "multistep_sequences.py").write_text(
        "def flatten(*a, **kw):\n    return []\n"
        "def get_sequences_for_state2(*a, **kw):\n    return []\n",
        encoding="utf-8",
    )
    calvin_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import threading, cloudpickle
                from rlinf.envs.sim.calvin.calvin_gym_env import CalvinEnv

                env = object.__new__(CalvinEnv)
                env.seed_offset = 3
                env.num_envs = 1
                env.get_env_fn_params = lambda: [{"show_gui": False}]
                env._poison_lock = threading.Lock()
                fns = env.get_env_fns()
                assert cloudpickle.dumps(fns[0])
                """
            ),
        ],
        env={
            **os.environ,
            "PYTHONPATH": f"{calvin_stub}{os.pathsep}{REPO_ROOT}",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert calvin_proc.returncode == 0, (
        f"Calvin closure check failed:\n{calvin_proc.stderr}"
    )

    # F4: _D4RLWorkerEnv delivers seeds to both **kwargs wrappers (Gymnasium/TimeLimit)
    # and legacy .seed() + 0-arg reset() Gym envs.
    d4rl_stub = tmp_path / "d4rl_stubs"
    d4rl_stub.mkdir(parents=True)
    (d4rl_stub / "d4rl.py").write_text("", encoding="utf-8")
    (d4rl_stub / "gym.py").write_text(
        textwrap.dedent(
            """
            import numpy as np

            class Env:
                pass

            class _WrappedGymnasiumEnv:
                def __init__(self):
                    self.last_seed = None
                def reset(self, **kwargs):
                    self.last_seed = kwargs.get("seed")
                    return np.array([self.last_seed or -1], dtype=np.float32), {}
                def close(self):
                    return None

            class _LegacyGymEnv:
                def __init__(self):
                    self.last_seed = None
                def seed(self, s):
                    self.last_seed = s
                def reset(self):
                    return np.array([self.last_seed or -1], dtype=np.float32)
                def close(self):
                    return None

            def make(name, **kwargs):
                if name == "wrapped":
                    return _WrappedGymnasiumEnv()
                return _LegacyGymEnv()
            """
        ),
        encoding="utf-8",
    )
    d4rl_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import functools
                import numpy as np
                from rlinf.envs import BatchVectorEnv
                from rlinf.envs.sim.d4rl.d4rl_env import _D4RLWorkerEnv

                with BatchVectorEnv(
                    [
                        functools.partial(_D4RLWorkerEnv, "wrapped", None),
                        functools.partial(_D4RLWorkerEnv, "legacy", None),
                    ],
                    in_process=True,
                ) as g:
                    out = g.call("reset", seed=77)
                    assert np.allclose(out[0], [77.0]), f"wrapped seed lost: {out[0]}"
                    assert np.allclose(out[1], [77.0]), f"legacy seed lost: {out[1]}"
                """
            ),
        ],
        env={
            **os.environ,
            "PYTHONPATH": f"{d4rl_stub}{os.pathsep}{REPO_ROOT}",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert d4rl_proc.returncode == 0, f"D4RL seed check failed:\n{d4rl_proc.stderr}"


class _TuningProbeEnv(Env):
    """Top-level Env reporting child OS thread/affinity/env-var and parent PID."""

    def reset(self, *, seed: Any = None, options: Any = None):
        del seed, options
        return self.probe(), {}

    def step(self, action: Any):
        del action
        return self.probe(), 0.0, False, False, {}

    def probe(self) -> dict[str, Any]:
        affinity = (
            sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None
        )
        return {
            "pid": os.getpid(),
            "ppid": os.getppid(),
            "omp": os.environ.get("OMP_NUM_THREADS"),
            "mkl": os.environ.get("MKL_NUM_THREADS"),
            "tag": os.environ.get("RLINF_PROC_TUNING_TAG"),
            "mujoco_gl": os.environ.get("MUJOCO_GL"),
            "pyopengl": os.environ.get("PYOPENGL_PLATFORM"),
            "lp_threads": os.environ.get("LP_NUM_THREADS"),
            "shader_cache": os.environ.get("MESA_SHADER_CACHE_DIR"),
            "affinity": affinity,
        }


class _ManagedBatchTuningEnv(BatchVectorEnv[_TuningProbeEnv]):
    """BatchVectorEnv subclass reading ``ProcessConfig.from_cfg(cfg)``."""

    def __init__(
        self,
        num_envs: int = 2,
        process: Any = None,
        cfg: Any = None,
    ) -> None:
        resolved_process = (
            process if process is not None else ProcessConfig.from_cfg(cfg)
        )
        super().__init__(_TuningProbeEnv, num_envs=num_envs, process=resolved_process)


class _CfgForwardManagedEnv(VectorEnv):
    """Simulated multi-process env with manages_subprocesses=True reading cfg.process."""

    def __init__(self, cfg: Any = None, num_envs: int = 2, **_kwargs: Any) -> None:
        self.cfg = cfg
        self.num_envs = int(num_envs)
        self.received_process = ProcessConfig.from_cfg(cfg)

    def reset(self, *, seed: Any = None, options: Any = None, env_ids: Any = None):
        del seed, options, env_ids
        return {"pid": os.getpid()}, {}

    def step(self, actions: Any):
        del actions
        return (
            {"pid": os.getpid()},
            [0.0] * self.num_envs,
            [False] * self.num_envs,
            [False] * self.num_envs,
            {},
        )

    def get_received_process(self) -> dict[str, Any] | None:
        return (
            self.received_process.to_dict()
            if self.received_process is not None
            else None
        )


def test_env_server_auto_state_offload_preserves_state_and_record_video_wrapper(
    tmp_path: Path,
):
    """enable_offload=True auto-enables ProcessEnv respawn offload with RecordVideo outside."""
    from rlinf.envs.process import OffloadMode
    from rlinf.envs.serving.inspector import _EnvInspector
    from rlinf.envs.wrappers import build_wrappers_from_cfg

    video_dir = tmp_path / "videos"
    wrapper_specs = build_wrappers_from_cfg(
        {
            "video_cfg": {
                "save_video": True,
                "video_base_dir": str(video_dir),
                "info_on_video": False,
            }
        }
    )

    async def _run():
        async with EnvServer(
            _StateOffloadVectorEnv,
            num_envs=2,
            env_cfg={"enable_offload": True},
            wrappers=wrapper_specs,
        ) as srv:
            assert srv.wrappers == ("RecordVideo",)
            hosted_env = srv._pool.envs[0].env
            proc_env = _EnvInspector.find_process_env(hosted_env)
            assert proc_env is not None
            assert proc_env.offload_mode is OffloadMode.PROCESS_RESPAWN
            assert type(hosted_env).__name__ == "RecordVideo"

            async with srv.client() as root:
                assert root.wrappers == ("RecordVideo",)
                assert "offload" in root.methods and "onload" in root.methods
                env0 = root[0]
                # Pre-reset offload succeeds cleanly via get_state() -> None.
                await env0.offload()
                assert proc_env.is_offloaded is True
                assert proc_env.has_saved_state is False
                assert await env0.onload() is False

                await env0.reset()
                await env0.step(5)
                rc1, sc1, pid1 = await env0.counts()
                assert (rc1, sc1) == (1, 5) and pid1 != os.getpid()
                buffered_before = len(hosted_env.render_images)
                assert buffered_before >= 2

                # Offload snapshots state and terminates child; RecordVideo frames survive.
                await env0.offload()
                assert proc_env.is_offloaded is True
                assert proc_env.has_saved_state is True
                assert len(hosted_env.render_images) == buffered_before

                # Onload respawns a fresh child process and restores exact state.
                assert await env0.onload() is True
                rc2, sc2, pid2 = await env0.counts()
                assert (rc2, sc2) == (1, 5)
                assert pid2 != pid1 and pid2 != os.getpid()

                # Calling onload() again while already running preserves state.
                assert await env0.onload() is False
                rc3, sc3, pid3 = await env0.counts()
                assert (rc3, sc3, pid3) == (1, 5, pid2)

                # Subsequent step continues from restored state and keeps appending video frames.
                await env0.step(2)
                rc4, sc4, _ = await env0.counts()
                assert (rc4, sc4) == (1, 7)
                assert len(hosted_env.render_images) > buffered_before

    asyncio.run(_run())


def test_process_config_os_tuning_and_process_sandbox_hosting():
    """ProcessConfig applies OS tuning in ProcessSandbox and BatchVectorEnv children."""
    from rlinf.envs import BatchVectorEnv, ProcessConfig, ProcessSandbox
    from rlinf.envs.serving.inspector import _EnvInspector

    chosen_cores: tuple[int, ...] | None = None
    if hasattr(os, "sched_getaffinity"):
        avail = sorted(os.sched_getaffinity(0))
        if avail:
            chosen_cores = (avail[0],)

    cfg = ProcessConfig(
        num_threads=2,
        cpu_affinity=chosen_cores,
        env_vars={"RLINF_PROC_TUNING_TAG": "tuned"},
    )
    proc_sb = ProcessSandbox(
        num_threads=2,
        cpu_affinity=chosen_cores,
        env_vars={"RLINF_PROC_TUNING_TAG": "tuned"},
    )

    # 1. ProcessSandbox applies num_threads, env_vars, and cpu_affinity inside child.
    with proc_sb.clone().host_env(_TuningProbeEnv) as penv:
        info = penv.probe()
        assert info["pid"] != os.getpid()
        assert info["ppid"] == os.getpid()
        assert info["omp"] == "2" and info["mkl"] == "2"
        assert info["tag"] == "tuned"
        if chosen_cores is not None:
            assert info["affinity"] == list(chosen_cores)

    # 2. BatchVectorEnv applies the same ProcessConfig to all worker children.
    with BatchVectorEnv(_TuningProbeEnv, num_envs=2, process=cfg) as vec:
        infos = vec.probe()
        assert len(infos) == 2
        for info in infos:
            assert info["pid"] != os.getpid()
            assert info["ppid"] == os.getpid()
            assert info["omp"] == "2" and info["mkl"] == "2"
            assert info["tag"] == "tuned"
            if chosen_cores is not None:
                assert info["affinity"] == list(chosen_cores)

    # 3. EnvServer hosts both Env and VectorEnv cleanly in ProcessSandbox, while
    #    BatchVectorEnv subclasses run in-process on EnvServer with their own pool.
    async def _run():
        async with EnvServer(
            _TuningProbeEnv,
            num_envs=2,
            sandbox=proc_sb,
        ) as proc_srv:
            async with proc_srv.client() as root:
                obs0, _ = await root[0].reset()
                obs1, _ = await root[1].reset()
                assert obs0["pid"] != os.getpid() and obs1["pid"] != os.getpid()
                assert obs0["pid"] != obs1["pid"]
                assert obs0["omp"] == "2" and obs0["tag"] == "tuned"
                if chosen_cores is not None:
                    assert obs0["affinity"] == list(chosen_cores)

        async with EnvServer(
            _ManagedBatchTuningEnv,
            num_envs=2,
            env_cfg={"process": cfg.to_dict()},
        ) as batch_srv:
            assert _EnvInspector.find_process_env(batch_srv._pool.envs[0].env) is None
            async with batch_srv.client() as client:
                obs_batch, _ = await client.reset()
                assert len(obs_batch["pid"]) == 2
                assert all(pid != os.getpid() for pid in obs_batch["pid"])
                assert obs_batch["ppid"] == [os.getpid(), os.getpid()]
                assert obs_batch["omp"] == ["2", "2"]
                assert obs_batch["tag"] == ["tuned", "tuned"]

    asyncio.run(_run())


def test_process_config_resolve_pool_numa_threads_and_software_render(
    tmp_path, monkeypatch
):
    """ProcessConfig.resolve_pool auto-tunes threads, NUMA affinity, and Mesa env vars."""
    from types import SimpleNamespace

    from rlinf.envs import BatchVectorEnv, HostCapabilities, ProcessConfig

    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.delenv("PYOPENGL_PLATFORM", raising=False)
    monkeypatch.delenv("LP_NUM_THREADS", raising=False)
    monkeypatch.delenv("RLINF_MANAGED_LP_NUM_THREADS", raising=False)
    monkeypatch.delenv("MESA_SHADER_CACHE_DIR", raising=False)
    monkeypatch.delenv("VK_ICD_FILENAMES", raising=False)
    monkeypatch.delenv("VK_DRIVER_FILES", raising=False)
    monkeypatch.delenv("NODE_LOCAL_RANK", raising=False)
    monkeypatch.delenv("NODE_LOCAL_WORLD_SIZE", raising=False)

    # Kunpeng-920 shape: 192 cores across 8 NUMA nodes, 64 total local workers.
    kunpeng_host = HostCapabilities(
        os_name="Linux",
        arch="aarch64",
        kernel="5.10.0",
        cpu_count=192,
        available_cpus=tuple(range(192)),
        numa_cpus=tuple(tuple(range(i * 24, (i + 1) * 24)) for i in range(8)),
        total_memory_mb=524288,
        has_kvm_rw=False,
        render_nodes=(),
        has_hardware_graphics=False,
        software_vulkan_icd="/usr/share/vulkan/icd.d/lvp_icd.aarch64.json",
        has_osmesa=True,
        default_shader_cache_dir=str(tmp_path / "kunpeng_cache"),
    )
    stage0 = ProcessConfig.resolve_pool(
        num_workers=32,
        worker_offset=0,
        total_local_workers=64,
        render_api="opengl",
        host=kunpeng_host,
    )
    stage1 = ProcessConfig.resolve_pool(
        num_workers=32,
        worker_offset=32,
        total_local_workers=64,
        render_api="opengl",
        host=kunpeng_host,
    )
    assert len(stage0) == 32 and len(stage1) == 32
    all_cfgs = stage0 + stage1
    assert all(cfg.num_threads == 1 for cfg in all_cfgs)
    # 192 / 64 = 3 cores/worker -> LP_NUM_THREADS = clamp(3 - 1, 1, 4) = 2.
    assert all(cfg.env_vars["LP_NUM_THREADS"] == "2" for cfg in all_cfgs)
    assert all(cfg.env_vars["MUJOCO_GL"] == "osmesa" for cfg in all_cfgs)
    assert all(cfg.env_vars["PYOPENGL_PLATFORM"] == "osmesa" for cfg in all_cfgs)
    assert all(
        cfg.env_vars["MESA_SHADER_CACHE_DIR"] == str(tmp_path / "kunpeng_cache")
        for cfg in all_cfgs
    )
    # Disjoint 3-core NUMA-local spans covering all 192 cores cleanly.
    spans = [cfg.cpu_affinity for cfg in all_cfgs]
    assert all(span is not None and len(span) == 3 for span in spans)
    flat_cores = [core for span in spans for core in span]
    assert sorted(flat_cores) == list(range(192))
    # Every worker's span stays within a single 24-core NUMA node.
    for span in spans:
        assert len({core // 24 for core in span}) == 1

    # Asymmetric container cpuset (14 cores on node 0, 42 on node 1) allocates
    # 16 + 48 workers proportionally and shares each node's local cores when
    # workers outnumber cores on a node.
    asym_host = HostCapabilities(
        os_name="Linux",
        arch="x86_64",
        kernel="6.8.0",
        cpu_count=56,
        available_cpus=tuple(range(14)) + tuple(range(32, 74)),
        numa_cpus=(tuple(range(14)), tuple(range(32, 74))),
        total_memory_mb=131072,
        has_kvm_rw=False,
        render_nodes=(),
        has_hardware_graphics=True,
        software_vulkan_icd=None,
        has_osmesa=True,
        default_shader_cache_dir=str(tmp_path / "asym_cache"),
    )
    asym_cfgs = ProcessConfig.resolve_pool(
        num_workers=64,
        total_local_workers=64,
        host=asym_host,
    )
    node0_workers = [c for c in asym_cfgs if c.cpu_affinity == tuple(range(14))]
    node1_workers = [c for c in asym_cfgs if c.cpu_affinity == tuple(range(32, 74))]
    assert len(node0_workers) == 16 and len(node1_workers) == 48

    # Explicit user overrides win over automatic defaults.
    custom = ProcessConfig.resolve_pool(
        ProcessConfig(
            num_threads=4,
            cpu_affinity=(0, 1),
            env_vars={"LP_NUM_THREADS": "1", "MUJOCO_GL": "egl"},
        ),
        num_workers=2,
        total_local_workers=64,
        render_api="opengl",
        host=kunpeng_host,
    )
    assert all(cfg.num_threads == 4 for cfg in custom)
    assert all(cfg.cpu_affinity == (0, 1) for cfg in custom)
    assert all(cfg.env_vars["LP_NUM_THREADS"] == "1" for cfg in custom)
    assert all(cfg.env_vars["MUJOCO_GL"] == "egl" for cfg in custom)

    # Hardware-graphics host leaves software rendering env vars untouched.
    nv_host = HostCapabilities(
        os_name="Linux",
        arch="x86_64",
        kernel="6.8.0",
        cpu_count=64,
        available_cpus=tuple(range(64)),
        numa_cpus=(tuple(range(64)),),
        total_memory_mb=131072,
        has_kvm_rw=False,
        render_nodes=("/dev/dri/renderD128",),
        has_hardware_graphics=True,
        software_vulkan_icd="/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
        has_osmesa=True,
        default_shader_cache_dir=str(tmp_path / "nv_cache"),
    )
    nv_cfgs = ProcessConfig.resolve_pool(
        num_workers=4,
        render_api="opengl",
        host=nv_host,
    )
    assert all(cfg.num_threads == 1 for cfg in nv_cfgs)
    assert all(cfg.cpu_affinity is None for cfg in nv_cfgs)
    assert all(cfg.env_vars == {} for cfg in nv_cfgs)

    # Multi-node local_worker_layout uses NODE_LOCAL_RANK / NODE_LOCAL_WORLD_SIZE.
    monkeypatch.setenv("NODE_LOCAL_WORLD_SIZE", "2")
    monkeypatch.setenv("NODE_LOCAL_RANK", "1")
    w_info = SimpleNamespace(group_world_size=4)
    # 4 workers across 2 nodes, 2 stages/worker -> total_num_processes = 8,
    # stage 1 on node-local rank 1 gets local_proc_idx = 1*2 + 1 = 3 out of 4.
    offset, total_local = ProcessConfig.local_worker_layout(
        16,
        seed_offset=5,
        total_num_processes=8,
        worker_info=w_info,
    )
    assert (offset, total_local) == (48, 64)

    # Real multi-process BatchVectorEnv applies per-worker affinity, OMP=1, and
    # software rendering env vars strictly inside child processes without mutating
    # the parent environment.
    monkeypatch.delenv("NODE_LOCAL_RANK", raising=False)
    monkeypatch.delenv("NODE_LOCAL_WORLD_SIZE", raising=False)
    parent_omp_before = os.environ.get("OMP_NUM_THREADS")
    avail = (
        tuple(sorted(os.sched_getaffinity(0)))
        if hasattr(os, "sched_getaffinity")
        else (0, 1, 2, 3)
    )
    if len(avail) >= 2:
        half = len(avail) // 2
        sim_numa = (avail[:half], avail[half:])
    else:
        sim_numa = (avail,)
    cache_dir = tmp_path / "child_mesa_cache"
    sim_soft_host = HostCapabilities(
        os_name="Linux",
        arch="x86_64",
        kernel="6.8.0",
        cpu_count=len(avail),
        available_cpus=avail,
        numa_cpus=sim_numa,
        total_memory_mb=16384,
        has_kvm_rw=False,
        render_nodes=(),
        has_hardware_graphics=False,
        software_vulkan_icd=None,
        has_osmesa=True,
        default_shader_cache_dir=str(cache_dir),
    )
    with BatchVectorEnv(
        _TuningProbeEnv,
        num_envs=2,
        render_api="opengl",
        host=sim_soft_host,
    ) as vec:
        infos = vec.probe()
        assert len(infos) == 2
        assert all(info["omp"] == "1" for info in infos)
        assert all(info["mujoco_gl"] == "osmesa" for info in infos)
        assert all(info["pyopengl"] == "osmesa" for info in infos)
        assert all(info["shader_cache"] == str(cache_dir) for info in infos)
        assert all(int(info["lp_threads"]) >= 1 for info in infos)
        assert cache_dir.is_dir()
        if len(sim_numa) == 2 and hasattr(os, "sched_getaffinity"):
            assert set(infos[0]["affinity"]).isdisjoint(set(infos[1]["affinity"]))
            assert set(infos[0]["affinity"]).issubset(set(sim_numa[0]))
            assert set(infos[1]["affinity"]).issubset(set(sim_numa[1]))
    assert os.environ.get("OMP_NUM_THREADS") == parent_omp_before
    assert "MUJOCO_GL" not in os.environ


class _SlowFastProcessEnv:
    """Worker env for timeout desync and faulted-group recovery tests."""

    def __init__(self, slot: int = 0) -> None:
        self.slot = slot
        self.count = 0

    def slow(self, delay: float) -> str:
        time.sleep(delay)
        return "FROM_SLOW"

    def fast(self) -> str:
        return "FROM_FAST"

    def bump(self, tag: str = "") -> tuple[int, int, str]:
        self.count += 1
        return self.slot, self.count, tag

    def crash(self) -> None:
        os._exit(9)

    def slow_or_crash(self, delay: float, do_crash: bool) -> str:
        if do_crash:
            os._exit(9)
        time.sleep(delay)
        return "DONE"

    def get_state(self) -> bytes:
        return b"ok"

    def load_state(self, state: bytes) -> None:
        del state

    def close(self) -> None:
        return None


class _InterruptOnPickle:
    """Raises KeyboardInterrupt during Phase-1 scatter pickling."""

    def __reduce__(self):
        raise KeyboardInterrupt("simulated interrupt during scatter")


def _raise_on_unpickle() -> Any:
    raise RuntimeError("corrupt worker payload")


class _BadUnpickle:
    """Pickles cleanly on parent, then raises during child pipe recv() unpickling."""

    def __reduce__(self):
        return (_raise_on_unpickle, ())


class _FailOnceLoadEnv:
    """Worker env whose first load_state() fails once across respawned processes."""

    def __init__(self, marker_path: str) -> None:
        self._marker_path = marker_path
        self.v = 0

    def add(self, delta: int) -> int:
        self.v += int(delta)
        return self.v

    def get_v(self) -> int:
        return self.v

    def get_state(self) -> bytes:
        return json.dumps({"v": self.v}).encode()

    def load_state(self, state: bytes) -> None:
        marker = Path(self._marker_path)
        if not marker.exists():
            marker.write_text("failed_once", encoding="utf-8")
            raise RuntimeError("transient load_state failure")
        self.v = int(json.loads(state.decode())["v"])

    def close(self) -> None:
        return None


class _InitDelayOrFailEnv:
    """Worker env that either sleeps during __init__ or fails immediately."""

    def __init__(
        self, delay: float, fail: bool, marker_path: str | None = None
    ) -> None:
        if delay > 0:
            time.sleep(delay)
            if marker_path is not None:
                Path(marker_path).write_text("completed", encoding="utf-8")
        if fail:
            raise ValueError("fast init failure")

    def close(self) -> None:
        return None


def _custom_policy_validator(env_cfg: Any, **_kwargs: Any) -> None:
    env_cfg["policy_applied"] = True


def _load_vector_sim_env(_env_cfg: Any = None) -> type[VectorSimEnv]:
    return VectorSimEnv


class _ActionAdaptVectorEnv(VectorEnv):
    """VectorEnv overriding prepare_actions() to verify server-side action RPC."""

    def __init__(self, cfg: Any = None, num_envs: int = 1, **_kwargs: Any) -> None:
        self.cfg = cfg
        self.num_envs = int(num_envs)
        self.last_actions: Any = None

    @staticmethod
    def prepare_actions(raw_chunk_actions: Any, context: Any) -> Any:
        arr = np.asarray(raw_chunk_actions, dtype=np.float32).copy()
        scale = float(context.env_cfg.get("scale", 2.0)) if context.env_cfg else 2.0
        arr *= scale
        if not context.is_openpi:
            arr[..., -1] *= -1.0
        return arr

    def reset(self, *, seed: Any = None, options: Any = None, env_ids: Any = None):
        del seed, options, env_ids
        return {"obs": np.zeros((self.num_envs, 2), dtype=np.float32)}, {}

    def step(self, actions: Any):
        self.last_actions = actions
        return (
            {"obs": np.zeros((self.num_envs, 2), dtype=np.float32)},
            np.ones(self.num_envs, dtype=np.float32),
            np.zeros(self.num_envs, dtype=bool),
            np.zeros(self.num_envs, dtype=bool),
            {},
        )

    def chunk_step(self, chunk_actions: Any):
        self.last_actions = chunk_actions
        payload = (
            chunk_actions["actions"]
            if isinstance(chunk_actions, dict)
            else chunk_actions
        )
        return (
            [{"obs": payload}],
            np.ones((self.num_envs, 1), dtype=np.float32),
            np.zeros((self.num_envs, 1), dtype=bool),
            np.zeros((self.num_envs, 1), dtype=bool),
            [{"executed": payload}],
        )


def test_phase2_round2_regressions_timeout_onload_rollback_and_fast_init_fail(
    tmp_path: Path,
):
    from rlinf.envs import BatchVectorEnv

    # F1: Timeout tears down workers and faults pool instead of returning stale replies.
    with BatchVectorEnv(
        [_SlowFastProcessEnv], rpc_timeout_s=30.0, offload="process_respawn"
    ) as group:
        group._pool._rpc_timeout_s = 0.4
        with pytest.raises(TimeoutError):
            group.slow(2.0)
        time.sleep(0.2)
        with pytest.raises(RuntimeError, match="timed out"):
            group.fast()
        with pytest.raises(RuntimeError, match="offload\\(keep_state=False\\)"):
            group.offload(keep_state=True)
        # Explicit stateless offload + onload recovers cleanly.
        group._pool._rpc_timeout_s = 30.0
        group.offload(keep_state=False)
        assert group.onload() is False
        assert group.fast() == ["FROM_FAST"]

    # F3: onload() preserves _saved_states and kills un-restored workers if load_state fails.
    marker = str(tmp_path / "fail_once.txt")
    with BatchVectorEnv(
        [functools.partial(_FailOnceLoadEnv, marker)], offload="process_respawn"
    ) as group:
        assert group.add(42) == [42]
        group.offload(keep_state=True)
        assert group.is_offloaded is True and group.has_saved_state is True
        with pytest.raises(RuntimeError, match="transient load_state failure"):
            group.onload()
        assert group.is_offloaded is True
        assert group.has_saved_state is True
        assert group._pool._procs == []
        # Retrying onload() restores the preserved state cleanly.
        assert group.onload() is True
        assert group.get_v() == [42]

    # F4: Startup fails fast regardless of whether worker 0 or worker 1 fails first.
    # Use a 30s slow worker + completion marker so slow ARM64/NPU spawn imports
    # never flake while still proving the slow worker was aborted early.
    for order_idx, specs in enumerate(
        ([(0.0, True), (30.0, False)], [(30.0, False), (0.0, True)])
    ):
        slow_marker = tmp_path / f"slow_init_done_{order_idx}.txt"
        t0 = time.monotonic()
        with pytest.raises(ValueError, match="fast init failure"):
            BatchVectorEnv(
                [
                    functools.partial(
                        _InitDelayOrFailEnv, d, f, str(slow_marker) if d > 0 else None
                    )
                    for d, f in specs
                ]
            )
        assert not slow_marker.exists()
        assert time.monotonic() - t0 < 25.0

    # Round-3 F1: KeyboardInterrupt during Phase-1 scatter faults the pool instead
    # of leaving stale replies in earlier workers' pipes.
    from rlinf.envs import per_env

    with BatchVectorEnv(
        [functools.partial(_SlowFastProcessEnv, i) for i in range(2)],
        offload="process_respawn",
    ) as group:
        with pytest.raises(KeyboardInterrupt, match="simulated interrupt"):
            group.bump(per_env(["STALE", _InterruptOnPickle()]))
        assert group._pool._procs == []
        with pytest.raises(RuntimeError, match="interrupted"):
            group.bump("FRESH")
        group.offload(keep_state=False)
        assert group.onload() is False
        assert group.bump("FRESH") == [(0, 1, "FRESH"), (1, 1, "FRESH")]

    # Round-3 F2 + Round-4 F2: Worker crash reaps exitcode, terminates surviving
    # workers, and faults both RPC calls and onload().
    with BatchVectorEnv(
        [functools.partial(_SlowFastProcessEnv, i) for i in range(2)],
        offload="process_respawn",
    ) as group:
        with pytest.raises(RuntimeError, match="exitcode=9"):
            group.on([1]).crash()
        assert group._pool._procs == []
        with pytest.raises(RuntimeError, match="disconnected"):
            group.bump("AFTER_CRASH")
        with pytest.raises(RuntimeError, match="disconnected"):
            group.onload()
        group.offload(keep_state=False)
        assert group.onload() is False
        assert group.bump("RECOVERED") == [(0, 1, "RECOVERED"), (1, 1, "RECOVERED")]

    # Round-4 F1: Worker recv() unpickling failure emits explicit "fatal" tag,
    # raises the error, tears down surviving siblings, and faults the pool.
    with BatchVectorEnv(
        [functools.partial(_SlowFastProcessEnv, i) for i in range(2)],
        offload="process_respawn",
    ) as group:
        with pytest.raises(RuntimeError, match="corrupt worker payload"):
            group.bump(per_env([_BadUnpickle(), "ok"]))
        assert group._pool._procs == []
        with pytest.raises(RuntimeError, match="failed fatally"):
            group.bump("AFTER_FATAL")
        group.offload(keep_state=False)
        assert group.onload() is False
        assert group.bump("FRESH") == [(0, 1, "FRESH"), (1, 1, "FRESH")]

    # Round-4 F3 + F4: Phase-2 wait detects worker 1 crash fast even while worker 0
    # is slow, and offload='none' fault message omits offload(keep_state=False).
    with BatchVectorEnv(
        [functools.partial(_SlowFastProcessEnv, i) for i in range(2)],
        offload="none",
    ) as group:
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="exitcode=9"):
            group.slow_or_crash(per_env([10.0, 0.0]), per_env([False, True]))
        assert time.monotonic() - t0 < 5.0
        assert group._pool._procs == []
        with pytest.raises(RuntimeError) as exc_info:
            group.fast()
        assert "close() it." in str(exc_info.value)
        assert "offload(keep_state=False)" not in str(exc_info.value)


def test_phase2_round2_regressions_dir_registry_builtin_inheritance_and_policy(
    tmp_path: Path,
):
    from rlinf.envs import (
        ActionContext,
        EnvConfigPolicy,
        LazyEnvLoader,
        OffloadMode,
        SandboxMode,
        StartMethod,
        register_env,
    )
    from rlinf.envs.serving.inspector import _EnvInspector
    from rlinf.envs.sim.libero.libero_env import LiberoEnv

    env_dir = tmp_path / "rlinf_dir"
    env_dir.mkdir(parents=True)
    reg_data = {
        "version": 1,
        "envs": {
            # Minimal built-in entry omitting batched and loader.
            "libero": {
                "sandbox": None,
                "slot_dir": str(env_dir / "envs" / "libero"),
                "manifest": {
                    "name": "libero",
                    "deps": ["custom-dep"],
                },
                "installed_at": 0.0,
            },
            # Built-in name with explicit custom loader: must NOT inherit built-in class.
            "calvin": {
                "sandbox": None,
                "slot_dir": str(env_dir / "envs" / "calvin"),
                "manifest": {
                    "name": "calvin",
                    "batched": True,
                    "loader": f"{VectorSimEnv.__module__}:VectorSimEnv",
                },
                "installed_at": 0.0,
            },
        },
    }
    (env_dir / "registry.json").write_text(json.dumps(reg_data), encoding="utf-8")

    # Minimal built-in dir manifest preserves batched=True and LazyEnvLoader.
    libero_m = EnvRegistry.get("libero", env_dir=env_dir)
    builtin_libero = EnvRegistry.get("libero")
    assert libero_m.batched is True
    assert libero_m.deps == ("custom-dep",)
    assert libero_m.loader == builtin_libero.loader
    assert isinstance(libero_m.loader, LazyEnvLoader)

    # LiberoEnv.prepare_actions inverts OpenVLA gripper sign (1.0 -> -1.0) directly.
    raw_action = np.ones((1, 1, 7), dtype=np.float32)
    prepared = LiberoEnv.prepare_actions(
        raw_action,
        ActionContext(model_type="openvla", num_action_chunks=1, action_dim=7),
    )
    assert float(prepared[0, 0, -1]) == pytest.approx(-1.0)

    # Explicit custom loader replaces the built-in class cleanly.
    calvin_srv = EnvServer.from_name("calvin", num_envs=2, dir=env_dir)
    assert calvin_srv._runtime.resolve_factory() is VectorSimEnv

    # LazyEnvLoader round-trips across remote serialization (subprocess / cluster wire format).
    lazy_manifest = EnvManifest(
        name="lazy_wire_demo",
        batched=True,
        loader=LazyEnvLoader(_load_vector_sim_env),
    )
    wire = lazy_manifest.to_dict(strict_loader=True, context="UnitTest")
    assert wire["batched"] is True
    assert wire["loader"] == {
        "lazy_resolver": f"{_load_vector_sim_env.__module__}:{_load_vector_sim_env.__qualname__}"
    }
    restored = EnvManifest.from_dict(wire)
    assert restored.batched is True
    assert isinstance(restored.loader, LazyEnvLoader)
    assert restored.resolve_env_cls() is VectorSimEnv

    # Unimportable lambdas and bound instance methods are rejected under strict_loader=True,
    # and string lazy_resolvers stay lazy until resolve_env_cls().
    with pytest.raises(ValueError, match="top-level importable"):
        EnvManifest(name="bad_lambda", loader=lambda: None).to_dict(
            strict_loader=True, context="UnitTest"
        )
    bound_holder = _SlowFastProcessEnv()
    with pytest.raises(ValueError, match="top-level importable"):
        EnvManifest(name="bad_bound", loader=bound_holder.fast).to_dict(
            strict_loader=True, context="UnitTest"
        )
    deferred = EnvManifest.from_dict(
        {
            "name": "deferred_venv_env",
            "batched": None,
            "loader": {"lazy_resolver": "nonexistent_venv_only_pkg.mod:load_env"},
        }
    )
    assert deferred.batched is False
    assert isinstance(deferred.loader, LazyEnvLoader)
    assert deferred.to_dict()["loader"] == {
        "lazy_resolver": "nonexistent_venv_only_pkg.mod:load_env"
    }
    with pytest.raises(TypeError, match="EnvManifest.batched"):
        EnvManifest.from_dict({"name": "bad_batched_str", "batched": "true"})

    # EnvConfigPolicy registers separately from EnvManifest, @register_env infers
    # batched=True for VectorEnv subclasses (and False for Env), and policy runs in from_yaml().
    @register_env(
        "unit_policy_env",
        config_policy=EnvConfigPolicy(
            supports_offload=False,
            validate=_custom_policy_validator,
        ),
        override=True,
    )
    class _PolicyDemoEnv(VectorSimEnv):
        pass

    @register_env("unit_inferred_single_env", override=True)
    class _SingleDemoEnv(CounterEnv):
        pass

    try:
        assert EnvRegistry.get("unit_policy_env").batched is True
        assert EnvRegistry.get("unit_inferred_single_env").batched is False
        assert (
            EnvRegistry.get_config_policy("unit_policy_env").supports_offload is False
        )
        yaml_file = tmp_path / "policy_demo.yaml"
        yaml_file.write_text(
            textwrap.dedent(
                """
                env:
                  train:
                    env_type: unit_policy_env
                    total_num_envs: 2
                """
            ),
            encoding="utf-8",
        )
        srv = EnvServer.from_yaml(yaml_file)
        assert srv._env_cfg.policy_applied is True
    finally:
        EnvRegistry.unregister("unit_policy_env")
        EnvRegistry.unregister("unit_inferred_single_env")

    with pytest.raises(TypeError, match="batched"):
        register_env("bad_batched_reg", batched="yes")  # type: ignore[arg-type]

    # Enums are real (str, Enum) subclasses with clear members, and resolve_sandboxes returns SandboxMode.
    assert issubclass(SandboxMode, str) and SandboxMode("inject") is SandboxMode.INJECT
    assert _EnvInspector.resolve_sandboxes("c", CounterEnv, None)[1] is SandboxMode.NONE
    assert (
        _EnvInspector.resolve_sandboxes("c", CounterEnv, {"default": ProcessSandbox()})[
            1
        ]
        is SandboxMode.HOST
    )
    assert (
        _EnvInspector.resolve_sandboxes("s", ShellEnv, {"default": LocalSandbox()})[1]
        is SandboxMode.INJECT
    )
    assert issubclass(OffloadMode, str) and OffloadMode("none") is OffloadMode.NONE
    assert issubclass(StartMethod, str) and StartMethod("spawn") is StartMethod.SPAWN
    assert (
        issubclass(IsolationLevel, str)
        and IsolationLevel("container") is IsolationLevel.CONTAINER
    )


def test_num_envs_sequence_indexing_and_server_side_prepare_actions_rpc():
    from rlinf.envs import ActionContext

    # 1. Validation of num_envs int | Sequence[int] for batched vs non-batched envs.
    assert EnvServer.normalize_env_sizes(True, 8) == (8,)
    assert EnvServer.normalize_env_sizes(True, [3, 5]) == (3, 5)
    assert EnvServer.normalize_env_sizes(False, 3) == (1, 1, 1)
    assert EnvServer.normalize_env_sizes(False, [1, 1]) == (1, 1)

    with pytest.raises(ValueError, match="Non-batched"):
        EnvServer.normalize_env_sizes(False, [2, 2])
    with pytest.raises(ValueError, match="non-empty"):
        EnvServer.normalize_env_sizes(True, [])
    with pytest.raises(ValueError, match="num_envs > 0"):
        EnvServer.normalize_env_sizes(True, 0)
    with pytest.raises(TypeError):
        EnvServer.normalize_env_sizes(True, True)
    with pytest.raises(TypeError, match="batched"):
        EnvServer.normalize_env_sizes("vector", 4)  # type: ignore[arg-type]

    async def _run():
        # 2. Asymmetric vector num_envs=[3, 5] with client[i], negative indexing, len(), iteration.
        async with EnvServer(VectorSimEnv, num_envs=[3, 5]) as srv:
            assert srv.num_envs == 8
            assert srv.env_sizes == (3, 5)
            assert len(srv) == 2
            async with srv.client() as root:
                assert root.num_envs == 8
                assert len(root) == 2
                handles = list(root)
                assert [h.num_envs for h in handles] == [3, 5]
                assert root[-1].num_envs == 5
                obs0, _ = await root[0].reset(seed=1)
                obs1, _ = await root[1].reset(seed=1)
                assert obs0["states"].shape == (3, 4)
                assert obs1["states"].shape == (5, 4)
                with pytest.raises(IndexError):
                    _ = root[2]

        # 3. Server-side prepare_actions via POST /prepare_actions and single-RPC chunk_step.
        ctx_openvla = ActionContext(
            model_type="openvla", num_action_chunks=1, action_dim=3
        )
        ctx_openpi = ActionContext(
            model_type="openpi", num_action_chunks=1, action_dim=3
        )
        raw = np.array([[[1.0, 2.0, 0.5]]], dtype=np.float32)

        from rlinf.envs.wrappers import build_wrappers_from_cfg

        async with EnvServer(
            _ActionAdaptVectorEnv,
            num_envs=1,
            env_cfg={"scale": 3.0},
            wrappers=build_wrappers_from_cfg(
                {}, delay_sampler={"type": "constant", "delay": 0.001}
            ),
        ) as srv:
            async with srv.client() as root:
                env0 = root[0]
                await env0.reset()

                # Standalone prepare_actions RPC (works through InsertDelay wrapper + server env_cfg).
                adapted = await env0.prepare_actions(raw, ctx_openvla)
                np.testing.assert_allclose(adapted, [[[3.0, 6.0, -1.5]]])

                # Single-RPC chunk_step(raw, action_context=...) adapts on server before stepping.
                obs_list, *_ = await env0.chunk_step(raw, action_context=ctx_openpi)
                np.testing.assert_allclose(obs_list[0]["obs"], [[[3.0, 6.0, 1.5]]])

                # Dict action payload with "raw_actions" populates "actions" without mutating caller dict.
                dict_payload = {"raw_actions": raw, "meta": "keep"}
                obs_list_dict, *_ = await env0.chunk_step(
                    dict_payload, action_context=ctx_openvla
                )
                np.testing.assert_allclose(
                    obs_list_dict[0]["obs"], [[[3.0, 6.0, -1.5]]]
                )
                assert "actions" not in dict_payload

    asyncio.run(_run())


def test_review_regressions_fork_eof_manifest_roundtrip_and_smooth_intervene(
    tmp_path: Path,
):
    """Cover fork FD isolation, built-in/lazy manifest persistence, and smooth_intervene messaging."""
    import multiprocessing as mp

    from rlinf.envs import (
        BatchVectorEnv,
        EnvInstaller,
        EnvManifest,
        EnvRegistry,
    )
    from rlinf.envs.manifest import LazyEnvLoader

    # 1. BatchVectorEnv(start_method="fork") closes inherited parent sockets in
    #    children so closing the parent connection delivers EOF immediately.
    if "fork" in mp.get_all_start_methods():
        group = BatchVectorEnv(
            [functools.partial(_SlowFastProcessEnv, i) for i in range(3)],
            start_method="fork",
        )
        try:
            assert group.fast() == ["FROM_FAST", "FROM_FAST", "FROM_FAST"]
            procs = list(group._pool._procs)
            for conn in group._pool._conns:
                conn.close()
            for proc in procs:
                proc.join(timeout=5.0)
                assert not proc.is_alive(), (
                    "fork worker hung after parent closed socket"
                )
        finally:
            group.close()

    # 2. Tight RPC deadline raises TimeoutError (not worker disconnect / BlockingIOError).
    with BatchVectorEnv(
        [functools.partial(_SlowFastProcessEnv, i) for i in range(2)],
        rpc_timeout_s=30.0,
    ) as group:
        group._pool._rpc_timeout_s = 0.0
        with pytest.raises(TimeoutError):
            group.fast()

    # 3. Minimal built-in manifest YAML installed via EnvInstaller keeps batched=True
    #    and loader; custom lazy_resolver manifest survives to_dict() + registry.json.
    env_dir = tmp_path / "env_root"
    installer = EnvInstaller(env_dir=env_dir)

    libero_yaml = tmp_path / "libero_manifest.yaml"
    libero_yaml.write_text("name: libero\n", encoding="utf-8")
    plan_libero = installer.resolve_plan(libero_yaml)
    assert plan_libero.manifest.batched is True
    assert plan_libero.sandbox is None
    assert isinstance(plan_libero.manifest.loader, LazyEnvLoader)
    installer.install(plan_libero, verify=False)
    reloaded_libero = EnvRegistry.get("libero", env_dir=env_dir)
    assert reloaded_libero.batched is True
    assert isinstance(reloaded_libero.loader, LazyEnvLoader)

    custom_yaml = tmp_path / "custom_lazy.yaml"
    custom_yaml.write_text(
        "\n".join(
            [
                "name: custom_lazy_sim",
                "batched: true",
                "loader:",
                "  lazy_resolver: rlinf.envs.sim.libero:load_libero",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    parsed_custom = EnvManifest.from_yaml(custom_yaml)
    roundtrip = EnvManifest.from_dict(parsed_custom.to_dict())
    assert isinstance(roundtrip.loader, LazyEnvLoader)
    plan_custom = installer.resolve_plan(custom_yaml)
    installer.install(plan_custom, verify=False)
    reloaded_custom = EnvRegistry.get("custom_lazy_sim", env_dir=env_dir)
    assert reloaded_custom.batched is True
    assert isinstance(reloaded_custom.loader, LazyEnvLoader)

    # 4. SmoothInterveneController rejects non-physical env_type with updated 'real' hint.
    from omegaconf import OmegaConf

    from rlinf.utils.env_helpers.smooth_intervene import SmoothInterveneController

    bad_cfg = OmegaConf.create(
        {
            "algorithm": {
                "loss_type": "embodied_dagger",
                "dagger": {"online_lerobot": {"enabled": True}},
            },
            "env": {
                "train": {
                    "env_type": "libero",
                    "smooth_intervene": {"enabled": True},
                }
            },
        }
    )
    with pytest.raises(ValueError, match="env.train.env_type='real'"):
        SmoothInterveneController.from_cfg(
            bad_cfg,
            stage_num=1,
            train_num_envs_per_stage=1,
            enable_train=True,
        )

    # 5. Default Env/VectorEnv prepare_actions converts bfloat16 tensors to float32 numpy.
    from rlinf.envs import ActionContext, BatchVectorEnv, Env, VectorEnv

    class _MinimalEnv(Env):
        def reset(self, *, seed=None, options=None):
            return {"seed": seed}, {}

        def step(self, action):
            return action, 0.0, False, False, {}

    class _MinimalVectorEnv(VectorEnv):
        num_envs = 2

        def reset(self, *, seed=None, options=None, env_ids=None):
            return np.zeros((2, 3), dtype=np.float32), {}

        def step(self, actions):
            return (
                actions,
                np.zeros(2),
                np.zeros(2, dtype=bool),
                np.zeros(2, dtype=bool),
                {},
            )

    ctx = ActionContext(model_type="openpi", num_action_chunks=2, action_dim=3)
    raw_bf16 = torch.ones((2, 2, 3), dtype=torch.bfloat16)
    out_env = _MinimalEnv().prepare_actions(raw_bf16, ctx)
    out_vec = _MinimalVectorEnv().prepare_actions(raw_bf16, ctx)
    assert isinstance(out_env, np.ndarray) and out_env.dtype == np.float32
    assert isinstance(out_vec, np.ndarray) and out_vec.dtype == np.float32

    with BatchVectorEnv(_MinimalEnv, num_envs=4, in_process=True) as bv:
        prepared = bv.prepare_actions(torch.ones((4, 2, 3), dtype=torch.bfloat16), ctx)
        assert isinstance(prepared, np.ndarray) and prepared.dtype == np.float32
        chunk_obs, *_ = bv.chunk_step(prepared)
        assert len(chunk_obs) == 2
        # BatchVectorEnv normalizes negative env_ids before computing per-env seeds and rejects bools.
        obs_neg, _ = bv.reset(seed=100, env_ids=[-1])
        assert obs_neg == {"seed": [103]}
        with pytest.raises(TypeError):
            bv.reset(env_ids=[True])

    with pytest.raises(ValueError, match="Expected offload in"):
        BatchVectorEnv(_MinimalEnv, num_envs=1, in_process=True, offload="bad_mode")

    # 6. EnvClient.__getitem__ caches views per index so repeated indexing/iteration
    #    reuses one allocation without HTTP 409, and explicit close evicts the cached view.
    async def _check_client_indexing():
        async with EnvServer(CounterEnv, num_envs=2) as srv:
            async with srv.client() as root:
                assert root[0] is root[0]
                assert root[-1] is root[1]
                assert root[0][0] is root[0]
                obs0, _ = await root[0].reset(seed=10)
                assert obs0 == {"pos": 10}
                obs1, *_ = await root[0].step(3)
                assert obs1 == {"pos": 13}
                for env in root:
                    await env.reset(seed=5)
                stepped = [await env.step(2) for env in root]
                assert [res[0] for res in stepped] == [{"pos": 7}, {"pos": 7}]

                # Separate root client still sees strict allocation isolation (HTTP 409).
                async with srv.client() as other:
                    with pytest.raises(RPCError) as exc_info:
                        await other[0].reset(seed=1)
                    assert exc_info.value.status == 409

                # Explicitly closing a cached view evicts it; re-indexing mints a fresh handle.
                old_v0 = root[0]
                await old_v0.close()
                new_v0 = root[0]
                assert new_v0 is not old_v0
                obs_reopen, _ = await new_v0.reset(seed=42)
                assert obs_reopen == {"pos": 42}

    asyncio.run(_check_client_indexing())

    with EnvClient.launch(CounterEnv, num_envs=2).sync() as sync_root:
        assert sync_root[0].reset(seed=7)[0] == {"pos": 7}
        assert sync_root[0].step(4)[0] == {"pos": 11}

    # 7. LocalWorkspaceSandbox.start() initializes _runtime_env for inherited exec().
    from rlinf.envs.sandbox import (
        IsolationLevel,
        LocalWorkspaceSandbox,
        SandboxCapabilities,
    )

    class _MinimalLocalSandbox(LocalWorkspaceSandbox):
        name = "minimal_local_test"

        @classmethod
        def probe(cls) -> SandboxCapabilities:
            return SandboxCapabilities(isolation=IsolationLevel.NONE, available=True)

    async def _check_local_sandbox_env():
        sb = _MinimalLocalSandbox(env_vars={"CUSTOM_SB_VAR": "from_sandbox"})
        await sb.start()
        try:
            res = await sb.exec('printf "V=%s" "$CUSTOM_SB_VAR"')
            assert res.exit_code == 0 and res.stdout == "V=from_sandbox"
        finally:
            await sb.close()

    asyncio.run(_check_local_sandbox_env())

    # 8. EnvClient.fork() binds each branch to a single-entry env_table,
    #    EnvServer preserves configured device across reset(), and connect()
    #    validates expected_env_name on every seed shard.
    async def _check_fork_device_and_seed_validation():
        async with (
            EnvServer(CounterEnv, num_envs=4, name="fork_a", device="cpu") as srv_a,
            EnvServer(CounterEnv, num_envs=1, name="fork_b", device="cpu") as srv_b,
        ):
            async with srv_a.client() as root:
                await root[0].reset(seed=5)
                assert srv_a.meta["device"] == "cpu"
                async with srv_a.client() as second:
                    assert str(second.device) == "cpu"

                b0, b1 = await root[0].fork(2)
                assert len(b0) == 1 and len(b1) == 1
                assert b0[0] is b0 and b1[0] is b1
                assert b0.envs[0]["env_index"] == b0.env_index
                assert b1.envs[0]["env_index"] == b1.env_index
                obs_b0, *_ = await b0[0].step(3)
                assert obs_b0 == {"pos": 8}

            mixed = EnvClient([srv_a.url, srv_b.url])
            try:
                with pytest.raises(
                    ValueError, match="Expected environment 'fork_b', got 'fork_a'"
                ):
                    await mixed.connect(expected_env_name="fork_b")
                with pytest.raises(
                    ValueError, match="Expected environment 'fork_a', got 'fork_b'"
                ):
                    await mixed.connect()
            finally:
                await mixed.close()

    asyncio.run(_check_fork_device_and_seed_validation())

    # 9. BatchVectorEnv rejects float/str/dict/bool boundary misuse.
    with BatchVectorEnv(_MinimalEnv, num_envs=2, in_process=True) as bv_strict:
        with pytest.raises(TypeError):
            _ = bv_strict[0.9]  # type: ignore[index]
        with pytest.raises(TypeError):
            _ = bv_strict["0"]  # type: ignore[index]
        with pytest.raises(TypeError):
            bv_strict.on("01")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            bv_strict.reset(seed="42")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            bv_strict.step({"arm": 1, "gripper": 2})
    with pytest.raises(TypeError):
        BatchVectorEnv(_MinimalEnv, num_envs=True, in_process=True)  # type: ignore[arg-type]

    # 10. EnvInstaller.resolve_plan installs deps regardless of sandbox=None/LocalSandbox;
    #     EnvCLI returns exit code 2 on bad --venv.
    from rlinf.cli.env import EnvCLI

    dep_manifest = tmp_path / "dep_explicit_py.yaml"
    dep_manifest.write_text(
        "name: dep_explicit_py\nloader: uninstalled_pkg.env:CustomEnv\ndeps:\n  - packaging\n",
        encoding="utf-8",
    )
    plan_unsandboxed = installer.resolve_plan(dep_manifest)
    assert plan_unsandboxed.sandbox is None
    assert plan_unsandboxed.install_venv_deps is True
    plan_local = installer.resolve_plan(dep_manifest, sandbox=LocalSandbox())
    assert isinstance(plan_local.sandbox, LocalSandbox)
    assert plan_local.install_venv_deps is True

    import argparse
    import io

    cli_parser = argparse.ArgumentParser()
    EnvCLI.register_subparser(cli_parser.add_subparsers(dest="cmd", required=True))

    out_buf, err_buf = io.StringIO(), io.StringIO()
    bad_venv_args = cli_parser.parse_args(
        ["env", "list", "--dir", str(tmp_path), "--venv", str(tmp_path / "missing_v")]
    )
    rc_bad = EnvCLI.handle(
        bad_venv_args,
        raw_env_args=["list"],
        repo_root=tmp_path,
        stream=out_buf,
        err_stream=err_buf,
    )
    assert rc_bad == 2 and "error:" in err_buf.getvalue()

    out_list, err_list = io.StringIO(), io.StringIO()
    ok_list_args = cli_parser.parse_args(["env", "list", "--dir", str(tmp_path)])
    rc_list = EnvCLI.handle(
        ok_list_args,
        raw_env_args=["list"],
        repo_root=tmp_path,
        stream=out_list,
        err_stream=err_list,
    )
    assert rc_list == 0 and "libero" in out_list.getvalue()


class _SubprocessLifecycleEnv(Env):
    """Top-level Env for testing ProcessEnv / EnvServer(sandbox=ProcessSandbox()) across spawn."""

    def __init__(self, *, seed_offset: int = 0, fail_close: bool = False) -> None:
        self.seed_offset = int(seed_offset)
        self.fail_close = bool(fail_close)
        self.pos = 0
        self.events: list[str] = []

    @classmethod
    def static_spec(cls, cfg: Any = None) -> dict[str, Any]:
        return {"kind": "subprocess_demo", "tag": getattr(cfg, "tag", "default")}

    def reset(
        self, *, seed: int | None = None
    ) -> tuple[dict[str, int], dict[str, Any]]:
        self.pos = int(seed or 0) + self.seed_offset
        return {"pos": self.pos, "pid": os.getpid()}, {"seed_offset": self.seed_offset}

    def step(self, action: Any):
        if action == "hang":
            time.sleep(30.0)
        if action == "boom":
            raise ValueError("child step error")
        self.pos += int(action)
        return {"pos": self.pos, "pid": os.getpid()}, float(self.pos), False, False, {}

    def get_pid(self) -> int:
        return os.getpid()

    def close(self) -> None:
        if self.fail_close:
            raise RuntimeError("subprocess close error")


def test_process_env_lifecycle_error_propagation_nonblocking_close_and_timeout():
    """ProcessEnv forwards RPCs, filters reset kwargs, propagates errors, and force-kills hung children."""
    with ProcessEnv(_SubprocessLifecycleEnv) as penv:
        assert penv.is_alive and penv.is_healthy and not penv.is_closed
        assert penv.physical is False
        assert penv.reset_signature_info == (False, frozenset({"seed"}))
        child_pid = penv.get_pid()
        assert child_pid != os.getpid()

        obs, info = penv.reset(seed=10)
        assert obs == {"pos": 10, "pid": child_pid}
        assert info == {"seed_offset": 0}
        obs2, rew, *_ = penv.step(5)
        assert obs2["pos"] == 15 and rew == 15.0

        with pytest.raises(ValueError, match="child step error"):
            penv.step("boom")
        # Child remains usable after non-fatal step error.
        assert penv.get_pid() == child_pid

    assert not penv.is_alive and penv.is_closed

    # Graceful close() propagates child close() error while still terminating child.
    fail_penv = ProcessEnv(functools.partial(_SubprocessLifecycleEnv, fail_close=True))
    with pytest.raises(RuntimeError, match="subprocess close error"):
        fail_penv.close()
    assert not fail_penv.is_alive and fail_penv.is_closed

    # close() unblocks a hung child RPC immediately without blocking behind _rpc_lock.
    hung = ProcessEnv(_SubprocessLifecycleEnv)
    err_box: list[BaseException] = []

    def _run_hang() -> None:
        try:
            hung.step("hang")
        except BaseException as exc:
            err_box.append(exc)

    worker = threading.Thread(target=_run_hang, daemon=True)
    worker.start()
    time.sleep(0.2)
    t0 = time.monotonic()
    hung.close()
    elapsed = time.monotonic() - t0
    worker.join(timeout=3.0)
    assert elapsed < 4.0
    assert not worker.is_alive()
    assert not hung.is_alive
    assert err_box and isinstance(err_box[0], RuntimeError)

    # Tight rpc_timeout_s raises TimeoutError (and triggers SIGUSR1 dump path) then faults cleanly.
    timed = ProcessEnv(_SubprocessLifecycleEnv, rpc_timeout_s=30.0)
    try:
        timed._rpc_timeout_s = 0.15
        with pytest.raises(TimeoutError):
            timed.step("hang")
        assert not timed.is_alive
    finally:
        timed.close()


def test_env_server_sandbox_modes_venv_process_sandbox_and_injected_sandbox(
    tmp_path: Path,
):
    """Venv isolation + unified Sandbox modes (Mode A hosted / Mode B injected) compose cleanly."""
    # Invalid combinations fail fast at construction time.
    with pytest.raises(ValueError, match="does not support host_env"):
        EnvServer(CounterEnv, sandbox=LocalSandbox())
    with pytest.raises(ValueError, match="does not support command/file execution"):
        EnvServer(ShellEnv, sandbox=ProcessSandbox())
    with pytest.raises(ValueError, match="requires an injected sandbox"):
        EnvServer(ShellEnv)
    with pytest.raises(ValueError, match="must declare an Env or VectorEnv"):
        EnvServer.from_manifest(EnvManifest(name="empty_env"))

    # Venv + Mode B (injected LocalSandbox): isolated Python server + per-instance workspace.
    wrapper_py = tmp_path / "layer1_py"
    wrapper_py.write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n', encoding="utf-8")
    wrapper_py.chmod(0o755)

    async def _run():
        async with EnvServer(
            StatefulSandboxEnv,
            num_envs=1,
            python=str(wrapper_py),
            sandbox=LocalSandbox(),
        ) as iso_srv:
            assert iso_srv._child_proc is not None
            async with iso_srv.client() as c:
                await c.reset(seed=7)
                await c.put_file("hello.txt", b"venv+injected")
                assert await c.get_file("hello.txt") == b"venv+injected"
                res = await c.exec(["cat", "hello.txt"])
                assert res.exit_code == 0 and res.stdout == "venv+injected"

        # Mode A (hosted in ProcessSandbox): each hosted instance gets its own child process,
        # preserves static_spec, filters reset kwargs, stays warm on release (and spawns a
        # fresh child after explicit close_env()), and shuts down promptly if a child call hangs.
        async with EnvServer(
            _SubprocessLifecycleEnv,
            num_envs=2,
            sandbox=ProcessSandbox(),
            env_cfg=OmegaConf.create({"tag": "v2"}),
        ) as sub_srv:
            async with sub_srv.client() as root:
                # static_spec is advertised on /health before any reset().
                assert root.spec == {"kind": "subprocess_demo", "tag": "v2"}
                # Reset passes extra env_ids kwarg; ProcessSandbox filters to child's reset(seed=...).
                obs0, info0 = await root[0].reset(seed=10, env_ids=[0])
                obs1, info1 = await root[1].reset(seed=10)
                assert obs0["pid"] != os.getpid()
                assert obs1["pid"] != os.getpid()
                assert obs0["pid"] != obs1["pid"]
                assert info0["seed_offset"] == 0 and info1["seed_offset"] == 1
                assert obs0["pos"] == 10 and obs1["pos"] == 11

                # Releasing a non-physical subprocess env keeps it warm; close_env() retires it.
                await root[0].release()
                obs0_warm, _ = await root[0].reset(seed=1)
                assert obs0_warm["pid"] == obs0["pid"]
                await root[0].close_env()
                obs0_next, _ = await root[0].reset(seed=1)
                assert obs0_next["pid"] != obs0["pid"]

                # Starting a hung step on instance 1 does not stall EnvServer.close().
                hung_task = asyncio.create_task(root[1].step("hang"))
                await asyncio.sleep(0.2)
                t0 = time.monotonic()
                await sub_srv.close()
                assert time.monotonic() - t0 < 5.0
                try:
                    await asyncio.wait_for(hung_task, timeout=3.0)
                except Exception:
                    pass

        # Mode A also works on VectorEnv (unified Sandbox for both Env and VectorEnv).
        async with EnvServer(
            _StateOffloadVectorEnv,
            num_envs=2,
            sandbox=ProcessSandbox(num_threads=2),
        ) as vec_proc_srv:
            async with vec_proc_srv.client() as root:
                await root[0].reset()
                await root[0].step(3)
                rc, sc, pid = await root[0].counts()
                assert (rc, sc) == (1, 3) and pid != os.getpid()

        # F1: ProcessSandbox fails fast on unsupported Sandbox resource/network fields.
        with pytest.raises(ValueError, match="Invalid fields for ProcessSandbox"):
            SandboxRegistry.from_config({"type": "process", "memory_mb": 4096})
        with pytest.raises(ValueError, match="Invalid fields for ProcessSandbox"):
            SandboxRegistry.from_config({"type": "process", "network": False})

        # F2: Mode A forwards manifest.env_vars to ProcessSandbox, and async-started
        #     ProcessSandbox allows hosting one environment cleanly.
        env_manifest = EnvManifest(
            name="manifest_env_probe",
            loader=_TuningProbeEnv,
            sandbox="process",
            env_vars={"RLINF_PROC_TUNING_TAG": "from_manifest"},
        )
        async with EnvServer.from_manifest(env_manifest, num_envs=1) as manifest_srv:
            async with manifest_srv.client() as c:
                obs, _ = await c.reset()
                assert obs["pid"] != os.getpid()
                assert obs["tag"] == "from_manifest"

        async with ProcessSandbox(
            env_vars={"RLINF_PROC_TUNING_TAG": "from_async_ctx"}
        ) as ctx_sb:
            hosted = ctx_sb.host_env(_TuningProbeEnv)
            assert hosted.probe()["tag"] == "from_async_ctx"
            with pytest.raises(RuntimeError, match="already hosting"):
                ctx_sb.host_env(_TuningProbeEnv)

        # F3: Minimal built-in manifests inherit built-in sandbox unless explicitly overridden.
        assert (
            EnvRegistry.from_raw_manifest({"name": "isaaclab", "deps": ["foo"]}).sandbox
            == "process"
        )
        assert EnvRegistry.from_raw_manifest({"name": "shell"}).sandbox == "nono"
        assert (
            EnvRegistry.from_raw_manifest({"name": "isaaclab", "sandbox": None}).sandbox
            is None
        )

        # F4: EnvServer.from_yaml inherits top-level env.sandbox and env.warm_size (EnvWorker parity).
        top_yaml = tmp_path / "top_env_defaults.yaml"
        top_yaml.write_text(
            textwrap.dedent(
                """
                sandboxes:
                  ws_default:
                    type: local
                env:
                  sandbox: ws_default
                  warm_size: 1
                  train:
                    env_type: shell
                    total_num_envs: 2
                """
            ),
            encoding="utf-8",
        )
        async with EnvServer.from_yaml(top_yaml, split="train") as top_srv:
            assert top_srv.warm_count == 1
            assert isinstance(top_srv._sandbox_blueprints["default"], LocalSandbox)

    asyncio.run(_run())


def test_env_lifecycle_physical_close_static_spec_inflight_guard_and_session_context():
    """Verify static_spec, async Env, physical active-cancel/drain ordering, and session context."""
    events: list[str] = []
    step_started = asyncio.Event()

    class _AsyncLifecycleEnv(Env):
        physical = True

        def __init__(
            self,
            *,
            cfg: Any = None,
            seed_offset: int = 0,
            total_num_processes: int = 1,
        ) -> None:
            self.cfg = cfg
            self.seed_offset = seed_offset
            self.total_num_processes = total_num_processes

        @classmethod
        def static_spec(cls, cfg: Any = None) -> dict[str, Any]:
            return {"mode": "async", "prefix": (cfg or {}).get("prefix", "none")}

        async def reset(self, *, seed: int | None = None, options: Any = None):
            del options
            events.append(f"reset:{self.seed_offset}:{seed}")
            return {
                "seed": seed,
                "seed_offset": self.seed_offset,
                "total": self.total_num_processes,
                "prefix": self.cfg["prefix"],
            }, {}

        async def step(self, action: Any):
            events.append(f"step_start:{action}")
            step_started.set()
            try:
                if action == "wait":
                    await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                events.append(f"step_cancelled:{action}")
                raise
            events.append(f"step_end:{action}")
            return {"a": action}, 1.0, False, False, {}

        async def close(self) -> None:
            events.append("close")

    # Sync blocking Env with no request_stop(): OS worker thread stays tracked until exit.
    sync_started = threading.Event()
    sync_release = threading.Event()

    class _SyncBlockingEnv(Env):
        def reset(self, *, seed: int | None = None, options: Any = None):
            del options
            return {"seed": seed}, {}

        def step(self, action: Any):
            return {"a": action}, 0.0, False, False, {}

        def chunk_step(self, actions: Any):
            sync_started.set()
            sync_release.wait(timeout=5.0)
            return {"chunk": actions}

    async def _run():
        # 1. Async physical Env: static_spec pre-reset, session cfg/seed_offset,
        #    and active cancellation before close() on allocation release.
        async with EnvServer(
            _AsyncLifecycleEnv,
            num_envs=2,
            env_cfg={"prefix": "sess"},
            shard=ShardConfig(seed_offset=10, total_num_processes=4),
        ) as srv:
            async with srv.client() as root:
                assert root.spec == {"mode": "async", "prefix": "sess"}
                assert "static_spec" not in root.methods

                o0, _ = await root[0].reset(seed=1)
                o1, _ = await root[1].reset(seed=2)
                assert o0 == {
                    "seed": 1,
                    "seed_offset": 10,
                    "total": 4,
                    "prefix": "sess",
                }
                assert o1 == {
                    "seed": 2,
                    "seed_offset": 11,
                    "total": 4,
                    "prefix": "sess",
                }

                # Invoking excluded lifecycle hook over /rpc returns 404.
                with pytest.raises(RPCError) as rpc_err:
                    await root[0]._invoke_rpc("static_spec", (), {})
                assert rpc_err.value.status == 404

                # Releasing an idle physical env retires (closes) it rather than reusing warm.
                events.clear()
                assert await root[1].release() == 1
                assert events == ["close"]
                assert srv._pool.envs[1].env is None

                # Start a blocked async step() on physical env 0, then release its allocation.
                # Release actively cancels the async task before running close().
                events.clear()
                step_task = asyncio.create_task(root[0].step("wait"))
                await asyncio.wait_for(step_started.wait(), timeout=2.0)
                assert await asyncio.wait_for(root[0].release(), timeout=2.0) == 1
                with pytest.raises(RPCError) as step_err:
                    await asyncio.wait_for(step_task, timeout=2.0)
                assert step_err.value.status == 409
                assert events == [
                    "step_start:wait",
                    "step_cancelled:wait",
                    "close",
                ]
                assert srv._pool.envs[0].env is None

                # Now env 0 is cleanly free and recreates a fresh instance for the next client.
                async with srv.client() as c_new:
                    o_new, _ = await c_new[0].reset(seed=5)
                    assert o_new["seed"] == 5

        # 2. Uninterruptible sync worker thread: release stays RELEASING (409 to new client)
        #    until the OS thread truly exits, even though the awaiting coroutine was cancelled.
        async with EnvServer(_SyncBlockingEnv, num_envs=1) as plain_srv:
            async with plain_srv.client() as c1, plain_srv.client() as c2:
                await c1.reset(seed=1)
                chunk_task = asyncio.create_task(c1.chunk_step([1, 2]))
                assert await asyncio.to_thread(sync_started.wait, 2.0)
                rel_task = asyncio.create_task(c1.release())
                with pytest.raises(RPCError) as chunk_err:
                    await asyncio.wait_for(chunk_task, timeout=2.0)
                assert chunk_err.value.status == 409
                # Coroutine already unwound, but OS thread is still inside chunk_step -> 409!
                with pytest.raises(RPCError) as busy_plain:
                    await c2.reset(seed=2)
                assert busy_plain.value.status == 409
                sync_release.set()
                assert await asyncio.wait_for(rel_task, timeout=2.0) == 1
                # Once the OS thread exits, c2 claims cleanly.
                o2, _ = await c2.reset(seed=2)
                assert o2 == {"seed": 2}

    asyncio.run(_run())


class _DeviceMethodWorker:
    """Child worker defining ``def device(self)`` (like ``_IsaacLabWorkerEnv``)."""

    def device(self) -> torch.device:
        return torch.device("cpu")

    def reset(self) -> tuple[int, dict[str, Any]]:
        return 0, {}

    def step(self, action: Any):
        return action, 0.0, False, False, {}

    def close(self) -> None:
        return None


class _InternalProcessSimAdapter(VectorEnv):
    """Sim adapter storing internal ProcessEnv on ``self.env`` (like IsaaclabBaseEnv)."""

    def __init__(self, cfg: Any = None, num_envs: int = 2, **_kwargs: Any) -> None:
        self.cfg = cfg
        self.num_envs = int(num_envs)
        self.env = ProcessEnv(_DeviceMethodWorker)
        self.device = self.env.call("device")

    def reset(self, *, seed: Any = None, options: Any = None, env_ids: Any = None):
        del seed, options, env_ids
        return self.env.reset()

    def step(self, actions: Any):
        return self.env.step(actions)

    def close(self) -> None:
        self.env.close()


class _InternalBatchSimAdapter(VectorEnv):
    """Sim adapter storing internal BatchVectorEnv on ``self.env`` (like LiberoEnv)."""

    def __init__(self, cfg: Any = None, num_envs: int = 2, **_kwargs: Any) -> None:
        self.cfg = cfg
        self.num_envs = int(num_envs)
        self.device = torch.device("cpu")
        self.env = BatchVectorEnv(
            _StatefulProcessEnv, num_envs=self.num_envs, in_process=True
        )

    def reset(self, *, seed: Any = None, options: Any = None, env_ids: Any = None):
        return self.env.reset(seed=seed, options=options, env_ids=env_ids)

    def step(self, actions: Any):
        return self.env.step(actions)

    def close(self) -> None:
        self.env.close()


class _OffloadOnlyEnv(Env):
    """Env defining ``offload(clear_cache=...)`` without ``onload()`` (like RoboTwinEnv)."""

    def __init__(self) -> None:
        self.offload_calls: list[bool] = []

    def reset(self, *, seed: Any = None, options: Any = None):
        del seed, options
        return {"ok": True}, {}

    def step(self, action: Any):
        return {"a": action}, 0.0, False, False, {}

    def offload(self, clear_cache: bool = True) -> list[bool]:
        self.offload_calls.append(bool(clear_cache))
        return list(self.offload_calls)

    def get_offload_calls(self) -> list[bool]:
        return list(self.offload_calls)


class _VectorStaticSpecEnv(VectorEnv):
    """VectorEnv whose ``static_spec(cfg)`` depends on ``cfg`` (without storing ``self.cfg``)."""

    def __init__(self, num_envs: int = 2, **_kwargs: Any) -> None:
        self.num_envs = int(num_envs)

    @classmethod
    def static_spec(cls, cfg: Any = None) -> dict[str, Any]:
        tag = (
            cfg["tag"]
            if isinstance(cfg, dict) and "tag" in cfg
            else getattr(cfg, "tag", "MISSING_CFG")
        )
        return {"tag": tag}

    def reset(self, *, seed: Any = None, options: Any = None, env_ids: Any = None):
        del seed, options, env_ids
        return {"ok": True}, {}

    def step(self, actions: Any):
        del actions
        return (
            {"ok": True},
            [0.0] * self.num_envs,
            [False] * self.num_envs,
            [False] * self.num_envs,
            {},
        )


class _OptOutStateOffloadEnv(_StateOffloadVectorEnv):
    """Subclass inheriting get_state/load_state that explicitly opts out (like ManiskillRLTEnv)."""

    supports_state_offload = False


class _FailOnceSpawnEnv(Env):
    """Fails __init__ once when marker file exists, for ProcessEnv.onload() retry test."""

    def __init__(self, fail_marker: str) -> None:
        p = Path(fail_marker)
        if p.exists():
            p.unlink()
            raise RuntimeError("transient spawn init failure")
        self.val = 1

    def reset(self, *, seed: Any = None, options: Any = None):
        del options
        self.val = int(seed or 1)
        return self.val, {}

    def step(self, action: Any):
        self.val += int(action)
        return self.val, 0.0, False, False, {}

    def get_state(self) -> bytes:
        return str(self.val).encode()

    def load_state(self, state: bytes) -> None:
        self.val = int(state.decode())


class _CoopStopBoundaryEnv(VectorEnv):
    """Cooperative-stop env that must fail fast if wrapped in ProcessEnv."""

    num_envs = 1
    supports_cooperative_stop = True

    def reset(self, *, seed: Any = None, options: Any = None, env_ids: Any = None):
        del seed, options, env_ids
        return {"ok": True}, {}

    def step(self, actions: Any):
        del actions
        return {"ok": True}, [0.0], [False], [False], {}

    def request_stop(self) -> None:
        pass


class _UserNetErrAndAttrsEnv(Env):
    """Spawn-safe env testing recoverable user socket/EOF errors and forwarded attrs."""

    rewards_at_chunk_end = True

    def __init__(self) -> None:
        self.seed = 77
        self.is_start = True

    def reset(self, *, seed: Any = None, options: Any = None):
        del seed, options
        return "ready", {}

    def step(self, action: Any):
        if action == "conn_reset":
            raise ConnectionResetError("upstream reset")
        if action == "eof":
            raise EOFError("upstream eof")
        return action, 1.0, False, False, {}


class _SecretMethodWorkerEnv(Env):
    """Worker env with a private method to verify BatchVectorEnv /rpc boundary."""

    def reset(self, *, seed: Any = None, options: Any = None):
        del seed, options
        return 0, {}

    def step(self, action: Any):
        return action, 0.0, False, False, {}

    def _secret(self) -> str:
        return "private"


class _HostedSecretBatchEnv(BatchVectorEnv[_SecretMethodWorkerEnv]):
    def __init__(self) -> None:
        super().__init__(_SecretMethodWorkerEnv, num_envs=2, in_process=True)


class _AsyncInProcessEnv(Env):
    """Async env testing synchronous in-process execution and close()."""

    def __init__(self) -> None:
        self.closed = False

    async def reset(self, *, seed: Any = None, options: Any = None):
        del seed, options
        await asyncio.sleep(0)
        return 0, {}

    async def step(self, action: Any):
        await asyncio.sleep(0)
        return action + 1, 1.0, False, False, {}

    async def close(self) -> None:
        await asyncio.sleep(0)
        self.closed = True


def test_process_consolidation_audit_regressions(tmp_path: Path):
    """Regression coverage for wrapper walking, offload-only hooks, spawn retry, static_spec, and opt-out."""
    from rlinf.envs.serving.inspector import _EnvInspector

    # 1. ProcessEnv/BatchVectorEnv reject process=False cleanly with ValueError.
    with pytest.raises(ValueError, match="process=False"):
        ProcessEnv(_OffloadOnlyEnv, process=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="process=False"):
        BatchVectorEnv(_StatefulProcessEnv, num_envs=1, process=False)  # type: ignore[arg-type]

    # 2. Failed ProcessEnv.onload() during _spawn() does NOT wedge ProcessEnv.
    fail_marker = tmp_path / "fail_next_spawn.flag"
    with ProcessEnv(
        functools.partial(_FailOnceSpawnEnv, str(fail_marker)),
        offload="process_respawn",
    ) as penv:
        penv.reset(seed=7)
        penv.offload(keep_state=True)
        fail_marker.write_text("1", encoding="utf-8")
        with pytest.raises(RuntimeError, match="transient spawn init failure"):
            penv.onload()
        # Retry succeeds and restores the preserved state cleanly.
        assert penv.onload() is True
        obs, *_ = penv.step(3)
        assert obs == 10

    # 3. KeyboardInterrupt during ProcessEnv recv faults the child instead of returning stale replies.
    with ProcessEnv(_SlowFastProcessEnv, offload="process_respawn") as penv:
        orig_recv = penv._conn.recv  # type: ignore[union-attr]

        def _interrupt_once(*args: Any, **kwargs: Any):
            penv._conn.recv = orig_recv  # type: ignore[union-attr]
            raise KeyboardInterrupt("simulated recv interrupt")

        penv._conn.recv = _interrupt_once  # type: ignore[union-attr]
        with pytest.raises(KeyboardInterrupt, match="simulated recv interrupt"):
            penv.slow(0.05)
        with pytest.raises(RuntimeError, match="interrupted"):
            penv.fast()
        penv.offload(keep_state=False)
        assert penv.onload() is False
        assert penv.fast() == "FROM_FAST"

    async def _run():
        # 4. Internal ProcessEnv with def device(self) on self.env does not corrupt client.device.
        async with EnvServer(_InternalProcessSimAdapter, num_envs=2) as isaac_srv:
            async with isaac_srv.client() as c:
                assert c.device == torch.device("cpu")

        # 5. Internal BatchVectorEnv on self.env + direct BatchVectorEnv(offload="none")
        #    never leak offload/onload/on/normalize_indices or crash client.pause().
        async with EnvServer(_InternalBatchSimAdapter, num_envs=2) as lib_srv:
            async with lib_srv.client() as c:
                assert not (
                    {"offload", "onload", "on", "normalize_indices"} & c.methods
                )
                await c.pause()

        async with EnvServer(_ManagedBatchTuningEnv, num_envs=2) as batch_srv:
            async with batch_srv.client() as c:
                assert not (
                    {"offload", "onload", "on", "normalize_indices"} & c.methods
                )
                await c.pause()

        # 6. Env defining offload(clear_cache=...) without onload() works under ProcessSandbox.
        async with EnvServer(
            _OffloadOnlyEnv, num_envs=1, sandbox=ProcessSandbox()
        ) as off_srv:
            async with off_srv.client() as c:
                assert "offload" in c.methods and "onload" not in c.methods
                await c.reset()
                assert await c.offload(clear_cache=False) == [False]
                await c.pause()
                assert await c.get_offload_calls() == [False, True]

        # 7. VectorEnv with cfg-dependent static_spec(cfg) preserves spec under ProcessSandbox.
        async with EnvServer(
            _VectorStaticSpecEnv,
            num_envs=2,
            sandbox=ProcessSandbox(),
            env_cfg={"tag": "v2"},
        ) as spec_srv:
            async with spec_srv.client() as c:
                assert c.spec == {"tag": "v2"}

        # 8. Subclass with supports_state_offload = False is NOT auto-wrapped by enable_offload=True.
        async with EnvServer(
            _OptOutStateOffloadEnv,
            num_envs=2,
            env_cfg={"enable_offload": True},
        ) as opt_out_srv:
            assert _EnvInspector.find_process_env(opt_out_srv._pool.envs[0].env) is None

        # 9. enable_offload=True upgrades explicit ProcessSandbox(num_threads=2) to
        #    process_respawn while preserving OS tuning, and write_launch_spec serializes it cleanly.
        async with EnvServer(
            _StateOffloadVectorEnv,
            num_envs=2,
            sandbox=ProcessSandbox(num_threads=2),
            env_cfg={"enable_offload": True},
        ) as offload_proc_srv:
            spec_proc = tmp_path / "spec_proc.json"
            offload_proc_srv.write_launch_spec(spec_proc)
            spec_data = json.loads(spec_proc.read_text(encoding="utf-8"))
            assert spec_data["sandbox"]["default"]["type"] == "process"
            assert spec_data["sandbox"]["default"]["num_threads"] == 2
            proc_env = _EnvInspector.find_process_env(
                offload_proc_srv._pool.envs[0].env
            )
            assert proc_env is not None and proc_env.supports_offload
            assert proc_env.process_config.num_threads == 2

    asyncio.run(_run())

    # 10. _ProcessWorker.close_env awaits async def close() without leaking coroutines,
    #     and maniskill_rlt rejects enable_offload in config policy.
    from rlinf.envs.process.worker import _ProcessWorker

    class _AsyncCloseEnv:
        def __init__(self) -> None:
            self.closed = False

        async def close(self) -> None:
            self.closed = True

    async_env = _AsyncCloseEnv()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ProcessWorker.close_env(async_env, suppress_errors=True)
    assert async_env.closed is True
    assert not [w for w in caught if "was never awaited" in str(w.message)]
    assert EnvRegistry.get_config_policy("maniskill_rlt").supports_offload is False


def test_process_boundary_rpc_isolation_offload_parity_and_async_in_process():
    """Verify ProcessEnv cooperative-stop rejection, BatchVectorEnv /rpc isolation,
    recoverable user network errors, offload(keep_state=False) parity, wrapper attrs,
    ProcessConfig validation, and async in-process execution."""
    from rlinf.envs import per_env
    from rlinf.envs.utils import get_env_attr
    from rlinf.scheduler.connection.http import HTTPClient

    # 1. ProcessEnv and EnvServer(process=True) fail fast on cooperative-stop envs.
    with pytest.raises(ValueError, match="cooperative stop"):
        ProcessEnv(_CoopStopBoundaryEnv)

    # 2. User ConnectionResetError / EOFError stays recoverable without killing ProcessEnv,
    #    error text has single parentheses, and wrapper attrs (rewards_at_chunk_end, seed) propagate.
    with ProcessEnv(_UserNetErrAndAttrsEnv) as penv:
        assert penv.seed == 77
        assert get_env_attr(penv, "rewards_at_chunk_end", False) is True
        with pytest.raises(RuntimeError, match=r"in step\(\): upstream reset"):
            penv.step("conn_reset")
        with pytest.raises(RuntimeError, match=r"in step\(\): upstream eof"):
            penv.step("eof")
        assert penv.is_alive is True
        assert penv.step("ok")[0] == "ok"

    # 3. BatchVectorEnv.offload(keep_state=False) clears saved state even when already offloaded.
    with BatchVectorEnv(
        [functools.partial(_StatefulProcessEnv, i) for i in range(2)],
        offload="process_respawn",
    ) as bv:
        bv.reset()
        bv.call("step", per_env([3, 4]))
        bv.offload(keep_state=True)
        assert bv.has_saved_state is True
        bv.offload(keep_state=False)
        assert bv.has_saved_state is False
        assert bv.onload() is False

    # 4. ProcessConfig rejects NaN/inf timeouts and invalid from_dict container types cleanly.
    for bad_timeout in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite rpc_timeout_s"):
            ProcessConfig(rpc_timeout_s=bad_timeout)
    with pytest.raises(TypeError, match="cpu_affinity"):
        ProcessConfig.from_dict({"cpu_affinity": 0})
    with pytest.raises(TypeError, match="cpu_affinity"):
        ProcessConfig.from_dict({"cpu_affinity": "01"})
    with pytest.raises(TypeError, match="env_vars"):
        ProcessConfig.from_dict({"env_vars": 123})
    resolved = ProcessConfig.resolve(
        ProcessConfig(num_threads=2, env_vars={"A": "1"}),
        env_vars={"B": "2"},
        cpu_affinity=[0, 1],
    )
    assert resolved.num_threads == 2
    assert resolved.env_vars == {"A": "1", "B": "2"}
    assert resolved.cpu_affinity == (0, 1)

    # 5. BatchVectorEnv(in_process=True) awaits async methods/close on sync threads.
    async_instances: list[_AsyncInProcessEnv] = []

    def _make_async() -> _AsyncInProcessEnv:
        inst = _AsyncInProcessEnv()
        async_instances.append(inst)
        return inst

    with BatchVectorEnv(_make_async, num_envs=2, in_process=True) as abv:
        obs, _ = abv.reset()
        assert obs == [0, 0]
        obs, _, _, _, _ = abv.step([4, 9])
        assert obs == [5, 10]
    assert all(inst.closed for inst in async_instances)

    # 6. EnvServer excludes BatchVectorEnv.call from /rpc, rejects cooperative-stop + ProcessSandbox,
    #    and sync in-process async calls fail fast inside a running asyncio event loop.
    async def _run_async() -> None:
        with pytest.raises(ValueError, match="cooperative stop"):
            async with EnvServer(_CoopStopBoundaryEnv, sandbox=ProcessSandbox()):
                pass

        async with EnvServer(_HostedSecretBatchEnv) as srv:
            assert "call" not in srv.allowed_methods
            assert "on" not in srv.allowed_methods
            assert "normalize_indices" not in srv.allowed_methods
            async with EnvClient(srv.url) as client:
                await client.connect()
                await client.reset()
                assert not hasattr(client, "call")
                async with HTTPClient(srv.url) as raw_http:
                    with pytest.raises(RPCError) as exc_info:
                        await raw_http.post(
                            "/rpc",
                            {
                                "client_id": client.client_id,
                                "env_index": client.env_index,
                                "method": "call",
                                "args": ["_secret"],
                                "kwargs": {},
                            },
                        )
                    assert exc_info.value.status == 404

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            abv_in_loop = BatchVectorEnv(
                _AsyncInProcessEnv, num_envs=1, in_process=True
            )
            with pytest.raises(RuntimeError, match="event loop is running"):
                abv_in_loop.step([1])
            abv_in_loop.close()
        assert not [w for w in caught if "was never awaited" in str(w.message)]

    asyncio.run(_run_async())


class _NativePhaseCounterEnv(Env):
    """Stateful env with native offload/onload counters for ProcessSandbox phase tests."""

    def __init__(self) -> None:
        self.offload_count = 0
        self.onload_count = 0

    def reset(self, *, seed: int | None = None, options: Any = None):
        del seed, options
        return {"ok": True}, {}

    def step(self, action: Any):
        return {"a": action}, 0.0, False, False, {}

    def offload(self) -> None:
        self.offload_count += 1

    def onload(self) -> None:
        self.onload_count += 1

    def phase_counts(self) -> tuple[int, int]:
        return self.offload_count, self.onload_count


def test_hosted_sandbox_ownership_install_validation_and_env_hygiene(
    tmp_path: Path, monkeypatch
):
    """Verify hosted Sandbox lifecycle/endpoints, single-source install validation,
    isolated subprocess env hygiene, single-probe resolution, and IsolationLevel str."""
    import threading

    from rlinf.envs.install.installer import EnvInstaller
    from rlinf.envs.sandbox import (
        BwrapSandbox,
        ContainerSandbox,
        IsolationLevel,
        LocalSandbox,
        ProcessSandbox,
        Sandbox,
        SandboxCapabilities,
    )
    from rlinf.envs.serving.process import IsolatedVenvProcess

    # F5: IsolationLevel formats as its lowercase value under Python 3.11+.
    assert f"{IsolationLevel.OS}" == "os"
    assert f"{IsolationLevel.CONTAINER}" == "container"
    assert f"{IsolationLevel.NONE}" == "none"

    # F1a: Custom hosted Sandbox (supports_env_host=True, supports_pause=True)
    #      retains ownership in EnvServer across endpoints, pause/resume, fork,
    #      wrapper-failure rollback, and close.
    host_events: list[tuple[str, str]] = []
    probe_counter = {"count": 0}

    class _HostedStatefulEnv(Env):
        def __init__(self) -> None:
            self.value = 0
            self.env_offloads = 0
            self.closed = False

        def reset(self, *, seed: int | None = None, options: Any = None):
            del options
            self.value = int(seed or 0)
            return {"value": self.value}, {}

        def step(self, action: Any):
            self.value += int(action)
            return {"value": self.value}, 1.0, False, False, {}

        def get_state(self) -> dict[str, int]:
            return {"value": self.value}

        def load_state(self, state: dict[str, int]) -> None:
            self.value = int(state["value"])

        def offload(self) -> None:
            self.env_offloads += 1

        def close(self) -> None:
            self.closed = True

    class _EndpointHostSandbox(Sandbox):
        name = "endpoint_host_test"

        @classmethod
        def probe(cls) -> SandboxCapabilities:
            probe_counter["count"] += 1
            return SandboxCapabilities(
                isolation=IsolationLevel.VM,
                supports_pause=True,
                supports_env_host=True,
                supports_exec=False,
                available=True,
            )

        def host_env(
            self,
            env_fn: Any,
            *,
            manifest: EnvManifest | None = None,
            spec: SandboxSpec | None = None,
            default_num_envs: int = 1,
            cfg: Any = None,
            device: Any = None,
        ) -> Any:
            del default_num_envs, cfg, device
            resolved = self._resolve_spec(manifest, spec)
            self.instance_id = resolved.instance_id
            self._started = True
            self._alive = True
            host_events.append(("host_env", self.instance_id))
            return env_fn()

        async def start(
            self,
            manifest: EnvManifest | None = None,
            spec: SandboxSpec | None = None,
        ) -> _EndpointHostSandbox:
            self._require_unstarted()
            resolved = self._resolve_spec(manifest, spec)
            self.instance_id = resolved.instance_id
            self._started = True
            self._alive = True
            return self

        async def health(self) -> bool:
            return self._alive

        async def pause(self) -> None:
            self._require_alive()
            assert self.instance_id is not None
            host_events.append(("pause", self.instance_id))

        async def resume(self) -> None:
            self._require_alive()
            assert self.instance_id is not None
            host_events.append(("resume", self.instance_id))

        async def close(self) -> None:
            if not self._alive and not self._started:
                return
            self._alive = False
            if self.instance_id is not None:
                host_events.append(("close", self.instance_id))

    async def _run_async() -> None:
        # F4a: EnvServer.from_manifest probes Sandbox exactly once.
        probe_counter["count"] = 0
        hosted_manifest = EnvManifest(
            name="endpoint_hosted_demo",
            loader=_HostedStatefulEnv,
        )
        async with EnvServer.from_manifest(
            hosted_manifest,
            num_envs=2,
            sandbox=_EndpointHostSandbox(),
        ) as srv:
            assert probe_counter["count"] == 1
            async with srv.client() as c:
                obs, _ = await c.reset(seed=5)
                assert obs == {"value": 5}
                host_starts = [e[1] for e in host_events if e[0] == "host_env"]
                assert len(host_starts) == 1
                first_id = host_starts[0]

                # Hosted sandbox does not expose exec/put_file/get_file.
                with pytest.raises(RPCError) as exec_err:
                    await c.exec("echo hi")
                assert exec_err.value.status == 400

                # Second reset keeps the hosted sandbox warm instead of replacing it.
                await c.reset(seed=10)
                assert len([e for e in host_events if e[0] == "host_env"]) == 1
                assert len([e for e in host_events if e[0] == "close"]) == 0

                # Pause/resume routes through host_sandbox (single owner, no env.offload).
                await c.pause()
                await c.resume()
                assert ("pause", first_id) in host_events
                assert ("resume", first_id) in host_events
                assert srv._pool.envs[0].env.env_offloads == 0

                # Fork creates a fresh hosted branch and closes it on release.
                await c.step(4)
                (branch,) = await c.fork(1)
                branch_starts = [e[1] for e in host_events if e[0] == "host_env"]
                assert len(branch_starts) == 2
                branch_id = branch_starts[1]
                assert branch_id != first_id
                b_obs, *_ = await branch.step(3)
                assert b_obs == {"value": 17}
                await branch.close()
                assert ("close", branch_id) in host_events
                assert ("close", first_id) not in host_events

                # Release keeps the non-forked hosted slot warm for reuse.
                await c.release()
                assert ("close", first_id) not in host_events
                obs_reused, _ = await c.reset(seed=1)
                assert obs_reused == {"value": 1}
                assert len([e for e in host_events if e[0] == "host_env"]) == 2

        # Closing EnvServer closes the primary hosted sandbox too.
        assert ("close", first_id) in host_events

        # F1b: Wrapper-init failure rolls back and closes the newly created host_sandbox.
        rollback_events: list[str] = []

        class _RollbackHostSandbox(_EndpointHostSandbox):
            name = "rollback_host_test"

            async def close(self) -> None:
                rollback_events.append("closed")
                await super().close()

        def _failing_wrapper(env: Any) -> Any:
            del env
            raise RuntimeError("wrapper boom")

        async with EnvServer(
            _HostedStatefulEnv,
            num_envs=1,
            sandbox=_RollbackHostSandbox(),
            wrappers=[_failing_wrapper],
        ) as fail_srv:
            async with fail_srv.client() as fc:
                with pytest.raises(RPCError, match="wrapper boom"):
                    await fc.reset()
        assert rollback_events == ["closed"]

        # F1c: ProcessSandbox preserves blueprint env_vars, rejects post-close host/pause/resume,
        #      and invokes native offload/onload exactly once per /phase transition in EnvServer.
        proc_sb = ProcessSandbox(env_vars={"PROC_BLUEPRINT": "1"})
        await proc_sb.start(
            manifest=EnvManifest(
                name="proc_bp_check",
                loader=_NativePhaseCounterEnv,
                env_vars={"FROM_MANIFEST": "2"},
            )
        )
        assert proc_sb.env_vars == {"PROC_BLUEPRINT": "1"}
        assert proc_sb.process_config.env_vars == {"PROC_BLUEPRINT": "1"}
        await proc_sb.close()
        with pytest.raises(RuntimeError, match="already been closed"):
            proc_sb.host_env(_NativePhaseCounterEnv)
        with pytest.raises(RuntimeError, match="not running"):
            await proc_sb.pause()
        with pytest.raises(RuntimeError, match="not running"):
            await proc_sb.resume()

        async with EnvServer(
            _NativePhaseCounterEnv,
            num_envs=1,
            sandbox=ProcessSandbox(),
        ) as native_phase_srv:
            async with native_phase_srv.client() as nc:
                await nc.reset()
                await nc.pause()
                await nc.resume()
                assert await nc.phase_counts() == (1, 1)

        # F2: OpenEnvAdapter installs a servable ShellEnv manifest, while EnvInstaller
        #     rejects loaderless and sandbox-incompatible manifests across plan/verify/doctor.
        inst_root = tmp_path / "inst_validate"
        installer = EnvInstaller(env_dir=inst_root)

        oe_dir = tmp_path / "oe_pkg"
        oe_dir.mkdir()
        (oe_dir / "openenv.yaml").write_text(
            "name: oe_servable_demo\nimage: python:3.11-slim\n",
            encoding="utf-8",
        )
        oe_plan = installer.resolve_plan(oe_dir, sandbox=LocalSandbox())
        assert oe_plan.manifest.loader is ShellEnv
        _, oe_rep = await installer.ainstall(oe_plan, verify=True)
        assert oe_rep is not None and oe_rep.passed
        async with EnvServer.from_name(
            "oe_servable_demo",
            num_envs=1,
            dir=inst_root,
            sandbox=LocalSandbox(),
        ) as oe_srv:
            async with oe_srv.client() as oec:
                await oec.reset()
                res = await oec.exec("echo oe_ok")
                assert res.exit_code == 0 and res.stdout.strip() == "oe_ok"

        loaderless_yaml = tmp_path / "loaderless.yaml"
        loaderless_yaml.write_text(
            "name: loaderless_env\nsandbox: local\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="must declare an Env or VectorEnv loader"):
            installer.resolve_plan(loaderless_yaml)

        with pytest.raises(ValueError, match="supports_exec=False"):
            installer.resolve_plan("shell", sandbox=ProcessSandbox())
        with pytest.raises(ValueError, match="supports_exec=False"):
            await installer.verify("shell", sandbox=ProcessSandbox())

        bad_host_manifest = EnvManifest(
            name="bad_host_combo",
            loader=_NativePhaseCounterEnv,
            sandbox="local",
        )
        EnvRegistry.register(bad_host_manifest)
        try:
            with pytest.raises(ValueError, match="supports_env_host=False"):
                installer.resolve_plan("bad_host_combo")
            doctor_txt = installer.render_doctor("bad_host_combo")
            assert "Target 'bad_host_combo': NOT READY" in doctor_txt
            assert "supports_env_host=False" in doctor_txt
            assert "IsolationLevel." not in doctor_txt
            assert "[os]" in doctor_txt or "[none]" in doctor_txt
        finally:
            EnvRegistry.unregister("bad_host_combo")

        # F3: Isolated subprocess env activates the target venv and preserves
        #     manifest_env_vars without injecting host PYTHONPATH or sandbox.env_vars.
        fake_py = tmp_path / "iso_venv" / "bin" / "python"
        fake_py.parent.mkdir(parents=True)
        fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
        iso_env = IsolatedVenvProcess.build_env(
            fake_py,
            manifest_env_vars={"PYTHONPATH": "/custom/pkg", "MF_VAR": "ok"},
        )
        assert iso_env["PYTHONPATH"] == "/custom/pkg"
        assert iso_env["MF_VAR"] == "ok"

        # EnvInstaller resolves --no-deps rlinf install args from PEP 610 / package metadata.
        import importlib.metadata as _imeta

        class _FakeDist:
            def __init__(self, version: str, direct_url: dict[str, Any] | None) -> None:
                self.version = version
                self._direct = (
                    json.dumps(direct_url) if direct_url is not None else None
                )

            def read_text(self, filename: str) -> str | None:
                return self._direct if filename == "direct_url.json" else None

        with monkeypatch.context() as mp_meta:
            mp_meta.setattr(
                _imeta,
                "distribution",
                lambda name: _FakeDist(
                    "0.5.0",
                    {"url": "file:///workspace/RLinf", "dir_info": {"editable": True}},
                ),
            )
            assert EnvInstaller._resolve_rlinf_install_args() == [
                "-e",
                "/workspace/RLinf",
            ]
            mp_meta.setattr(
                _imeta,
                "distribution",
                lambda name: _FakeDist(
                    "0.5.0",
                    {
                        "url": "https://github.com/RLinf/RLinf.git",
                        "vcs_info": {"vcs": "git", "commit_id": "abc1234"},
                    },
                ),
            )
            assert EnvInstaller._resolve_rlinf_install_args() == [
                "git+https://github.com/RLinf/RLinf.git@abc1234"
            ]
            mp_meta.setattr(
                _imeta,
                "distribution",
                lambda name: _FakeDist("0.5.0", None),
            )
            assert EnvInstaller._resolve_rlinf_install_args() == ["rlinf==0.5.0"]

            def _missing_dist(name: str) -> Any:
                raise _imeta.PackageNotFoundError(name)

            mp_meta.setattr(_imeta, "distribution", _missing_dist)
            assert EnvInstaller._resolve_rlinf_install_args() is None

        # EnvCLI._maybe_delegate_to_venv works outside any git checkout (installed package mode).
        from rlinf.cli.env import EnvCLI

        standalone_dir = tmp_path / "standalone_pkg_cwd"
        standalone_dir.mkdir()
        standalone_venv = standalone_dir / "custom_venv"
        standalone_py = standalone_venv / "bin" / "python"
        standalone_py.parent.mkdir(parents=True)
        standalone_py.write_text("#!/bin/sh\n", encoding="utf-8")
        standalone_py.chmod(0o755)
        captured_delegated: list[tuple[list[str], dict[str, str]]] = []
        with monkeypatch.context() as mp_cli:
            mp_cli.delenv("_RLINF_ENV_CLI_DELEGATED", raising=False)
            mp_cli.delenv("REPO_PATH", raising=False)
            mp_cli.delenv("RLINF_REPO_PATH", raising=False)
            mp_cli.delenv("PYTHONPATH", raising=False)
            mp_cli.chdir(standalone_dir)
            mp_cli.setattr(
                subprocess,
                "run",
                lambda cmd, **kw: (
                    captured_delegated.append((list(cmd), dict(kw["env"]))),
                    subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
                )[1],
            )
            no_venv_args = type(
                "Args",
                (),
                {
                    "env_command": "serve",
                    "venv": None,
                    "env_dir": None,
                    "cluster": False,
                },
            )()
            assert (
                EnvCLI._maybe_delegate_to_venv(
                    no_venv_args,
                    raw_env_args=["serve", "shell"],
                    repo_root=standalone_dir,
                    stream=io.StringIO(),
                    err_stream=io.StringIO(),
                )
                is None
            )
            with_venv_args = type(
                "Args",
                (),
                {
                    "env_command": "serve",
                    "venv": standalone_venv,
                    "env_dir": None,
                    "cluster": False,
                },
            )()
            rc_pkg = EnvCLI._maybe_delegate_to_venv(
                with_venv_args,
                raw_env_args=["serve", "shell"],
                repo_root=standalone_dir,
                stream=io.StringIO(),
                err_stream=io.StringIO(),
            )
            assert rc_pkg == 0
            assert len(captured_delegated) == 1
            del_cmd, del_env = captured_delegated[0]
            assert del_cmd[:4] == [
                str(standalone_py.resolve()),
                "-m",
                "rlinf.cli",
                "env",
            ]
            assert "PYTHONPATH" not in del_env
            assert "REPO_PATH" not in del_env

        sb_env_manifest = EnvManifest(
            name="sb_leak_check",
            loader=ShellEnv,
            env_vars={"MF_ONLY": "yes"},
        )
        sb_srv = EnvServer.from_manifest(
            sb_env_manifest,
            num_envs=1,
            sandbox=LocalSandbox(env_vars={"SB_ONLY": "secret"}),
        )
        srv_sub_env = sb_srv.build_subprocess_env()
        assert srv_sub_env["MF_ONLY"] == "yes"
        assert "SB_ONLY" not in srv_sub_env

        # F4b: BwrapSandbox.start() and ContainerSandbox.start() offload probe/_detect_cli
        #      off the asyncio event loop thread.
        loop_tid = threading.get_ident()
        bwrap_probe_tids: list[int] = []
        container_detect_tids: list[int] = []

        def _fake_bwrap_probe(cls_or_self: Any = None) -> SandboxCapabilities:
            del cls_or_self
            bwrap_probe_tids.append(threading.get_ident())
            return SandboxCapabilities(
                isolation=IsolationLevel.OS,
                available=False,
                reason="probe_thread_check",
            )

        def _fake_container_detect() -> tuple[str | None, str]:
            container_detect_tids.append(threading.get_ident())
            return None, "detect_thread_check"

        monkeypatch.setattr(BwrapSandbox, "probe", classmethod(_fake_bwrap_probe))
        monkeypatch.setattr(
            ContainerSandbox, "_detect_cli", staticmethod(_fake_container_detect)
        )
        with pytest.raises(RuntimeError, match="probe_thread_check"):
            await BwrapSandbox().start()
        with pytest.raises(RuntimeError, match="detect_thread_check"):
            await ContainerSandbox(image="python:3.11-slim").start()
        assert bwrap_probe_tids and bwrap_probe_tids[0] != loop_tid
        assert container_detect_tids and container_detect_tids[0] != loop_tid

    asyncio.run(_run_async())


def test_serving_config_batch_lease_phase_reinstall_and_writable_actions(
    tmp_path: Path,
):
    """Verify env.process inheritance/rejection, single-instance batch allocation enforcement,
    per-slot phase reporting, concurrent close, unsandboxed reinstall verify,
    ProcessEnv.onload arg validation, and non-aliasing ActionContext.to_numpy."""
    from rlinf.envs.env import ActionContext
    from rlinf.envs.install.installer import EnvInstaller

    # 1. ProcessConfig.parse(False) rejects booleans instead of silently spawning subprocesses.
    with pytest.raises(ValueError, match="process=False"):
        ProcessConfig.parse(False, path="env.train.process")
    with pytest.raises(ValueError, match="process=False"):
        ProcessConfig.from_cfg({"process": False}, path="env.train.process")

    # 2. ActionContext.to_numpy(..., copy=True) never aliases caller CPU tensors and
    #    always returns a writable copy for read-only transport NumPy arrays.
    src_tensor = torch.tensor(
        [[[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.25]]], dtype=torch.float32
    )
    orig_snapshot = src_tensor.clone()
    copied = ActionContext.to_numpy(src_tensor, copy=True)
    copied[..., -1] = 1.0
    assert torch.equal(src_tensor, orig_snapshot)

    ro_arr = np.array([[[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, -0.5]]], dtype=np.float32)
    ro_arr.setflags(write=False)
    writable = ActionContext.to_numpy(ro_arr)
    assert writable.flags.writeable
    writable[..., -1] = -1.0
    assert float(ro_arr[0, 0, -1]) == -0.5

    # 3. ProcessEnv.onload under PROCESS_RESPAWN rejects unexpected arguments.
    with ProcessEnv(_StatefulProcessEnv, offload="process_respawn") as penv:
        penv.reset()
        penv.offload()
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            penv.onload(force=True)
        assert penv.onload() is True

    # 4. Top-level env.process is inherited in EnvServer.from_yaml and applied to ProcessSandbox.
    proc_yaml = tmp_path / "top_process_inherit.yaml"
    proc_yaml.write_text(
        textwrap.dedent(
            """
            env:
              process:
                num_threads: 2
                env_vars:
                  RLINF_PROC_TUNING_TAG: from_top_process
              train:
                env_type: top_proc_probe
                total_num_envs: 1
            """
        ),
        encoding="utf-8",
    )
    EnvRegistry.register(
        EnvManifest(
            name="top_proc_probe",
            loader=_TuningProbeEnv,
            sandbox="process",
        )
    )

    async def _run_async() -> None:
        try:
            async with EnvServer.from_yaml(proc_yaml, split="train") as proc_srv:
                async with proc_srv.client() as pc:
                    obs, _ = await pc.reset()
                    assert obs["tag"] == "from_top_process"
                    assert obs["omp"] == "2"
        finally:
            EnvRegistry.unregister("top_proc_probe")

        # 5. Re-installing an env as unsandboxed over a previously sandboxed slot does not
        #    read the stale registry.json sandbox during pre-commit verify().
        inst_root = tmp_path / "reinstall_root"
        installer = EnvInstaller(env_dir=inst_root)
        sb_manifest_file = tmp_path / "reinst_sb.yaml"
        sb_manifest_file.write_text(
            "name: reinst_demo\nloader: rlinf.envs.shell:ShellEnv\nsandbox: local\n",
            encoding="utf-8",
        )
        _, rep_sb = await installer.ainstall(
            installer.resolve_plan(sb_manifest_file), verify=True
        )
        assert rep_sb is not None and rep_sb.passed

        unsb_manifest_file = tmp_path / "reinst_unsb.yaml"
        unsb_manifest_file.write_text(
            "name: reinst_demo\nloader: test_env_server:CounterEnv\n",
            encoding="utf-8",
        )
        plan_unsb = installer.resolve_plan(unsb_manifest_file)
        assert plan_unsb.sandbox is None
        _, rep_unsb = await installer.ainstall(plan_unsb, verify=True)
        assert rep_unsb is not None and rep_unsb.passed and rep_unsb.sandbox is None

        # 6. Active-allocation pause/resume updates /health paused_envs for pausable envs,
        #    and concurrent close() calls await the same teardown.
        class _PausableCounterEnv(CounterEnv):
            def offload(self) -> None:
                return None

            def onload(self) -> None:
                return None

        async with EnvServer(_PausableCounterEnv, num_envs=2) as srv:
            async with srv.client() as root:
                await root[0].reset(seed=1)
                await root[1].reset(seed=2)
                await root[0].pause()
                assert (await root.health())["paused_envs"] == 1
                await root[1].pause()
                assert (await root.health())["paused_envs"] == 2
                await root[0].resume()
                await root[1].resume()
                assert (await root.health())["paused_envs"] == 0

            # Concurrent close() calls both wait for shutdown completion.
            close_done: list[bool] = []

            async def _wait_close() -> None:
                await srv.close()
                close_done.append(srv._http_server is None and len(srv._pool.envs) == 0)

            await asyncio.gather(_wait_close(), _wait_close())
            assert close_done == [True, True]

    asyncio.run(_run_async())


def test_launch_spec_sandbox_inheritance_phase_rollback_start_close_race_and_container_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Round 2 serving, sandbox, and lifecycle invariants."""
    from rlinf.envs.process import OffloadMode
    from rlinf.envs.sandbox import SandboxMode
    from rlinf.envs.serving.process import IsolatedVenvProcess

    # 1. _build_launch_spec preserves default sandbox inheritance so isolated venvs
    #    and Ray shards still honor env_cfg.process, while explicit sandbox= overrides win.
    proc_manifest = EnvManifest(
        name="proc_default_vec",
        batched=True,
        sandbox="process",
        loader="test_env_server:_StateOffloadVectorEnv",
    )
    proc_cfg_dict = {
        "process": {
            "offload": "process_respawn",
            "num_threads": 2,
            "rpc_timeout_s": 45.0,
        }
    }
    default_srv = EnvServer.from_manifest(
        proc_manifest,
        num_envs=4,
        env_cfg=proc_cfg_dict,
        dir=tmp_path,
    )
    default_spec = default_srv._build_launch_spec(context="test")
    assert default_spec["sandbox"] is None
    rebuilt_default = EnvServer.from_manifest(
        EnvManifest.from_dict(default_spec["manifest"]),
        num_envs=default_spec["num_envs"],
        sandbox=None,
        env_cfg=default_spec["env_cfg"],
        dir=tmp_path,
    )
    eff_sbs, eff_mode, _ = rebuilt_default._runtime.resolve_sandboxes_mode(
        _StateOffloadVectorEnv
    )
    eff_sb = next(iter(eff_sbs.values()))
    assert eff_mode is SandboxMode.HOST
    assert isinstance(eff_sb, ProcessSandbox)
    assert eff_sb.offload is OffloadMode.PROCESS_RESPAWN
    assert eff_sb.num_threads == 2
    assert eff_sb.rpc_timeout_s == 45.0

    explicit_srv = EnvServer.from_manifest(
        proc_manifest,
        num_envs=4,
        sandbox=ProcessSandbox(offload=OffloadMode.NONE, num_threads=4),
        env_cfg=proc_cfg_dict,
        dir=tmp_path,
    )
    explicit_spec = explicit_srv._build_launch_spec(context="test")
    assert isinstance(explicit_spec["sandbox"], dict)
    rebuilt_explicit = EnvServer.from_manifest(
        EnvManifest.from_dict(explicit_spec["manifest"]),
        num_envs=explicit_spec["num_envs"],
        sandbox=SandboxRegistry.deserialize_blueprints(explicit_spec["sandbox"]),
        env_cfg=explicit_spec["env_cfg"],
        dir=tmp_path,
    )
    exp_sbs, exp_mode, _ = rebuilt_explicit._runtime.resolve_sandboxes_mode(
        _StateOffloadVectorEnv
    )
    exp_sb = next(iter(exp_sbs.values()))
    assert exp_mode is SandboxMode.HOST
    assert isinstance(exp_sb, ProcessSandbox)
    assert exp_sb.offload is OffloadMode.NONE
    assert exp_sb.num_threads == 4

    async def _run_async() -> None:
        # 2. Failed _handle_pause leaves failed slots unpaused.
        fail_flags = {"slot": 0}

        class _SelectiveFailPhaseEnv(Env):
            def __init__(self) -> None:
                self.slot_id = fail_flags["slot"]
                fail_flags["slot"] += 1

            def reset(self, *, seed=None, options=None):
                del seed, options
                return {"slot": self.slot_id}, {}

            def step(self, action):
                return {"slot": self.slot_id, "action": action}, 0.0, False, False, {}

            async def offload(self) -> None:
                if self.slot_id == 1:
                    raise RuntimeError("offload boom on slot 1")

            async def onload(self) -> None:
                return None

        async with EnvServer(_SelectiveFailPhaseEnv, num_envs=2) as srv:
            async with srv.client() as root:
                await root[0].reset(seed=1)
                await root[1].reset(seed=2)
                with pytest.raises(RuntimeError, match="offload boom on slot 1"):
                    await srv._handle_pause({})
                health = await root.health()
                assert health["paused_envs"] == 1
                assert srv._pool.envs[0].paused is True
                assert srv._pool.envs[1].paused is False

        # Single failing slot remains unpaused completely.
        fail_flags["slot"] = 1
        async with EnvServer(_SelectiveFailPhaseEnv, num_envs=1) as single_srv:
            async with single_srv.client() as c:
                await c.reset(seed=1)
                with pytest.raises(RPCError):
                    await c.pause()
                assert (await c.health())["paused_envs"] == 0

        # 3. Concurrent close() while start() is mid-flight cancels startup and leaks nothing.
        entered_start = asyncio.Event()
        release_start = asyncio.Event()

        class _SlowWarmSandbox(LocalSandbox):
            async def start(self, manifest=None, spec=None):
                del manifest, spec
                entered_start.set()
                await release_start.wait()
                return self

        class _InjectedEnv(SandboxedEnv):
            def reset(self, *, seed=None, options=None):
                del seed, options
                return {"ok": True}, {}

            def step(self, action):
                return {"action": action}, 0.0, False, False, {}

        racing_srv = EnvServer(
            _InjectedEnv,
            num_envs=1,
            sandbox=_SlowWarmSandbox(),
            warm_size=1,
        )
        start_task = asyncio.create_task(racing_srv.start())
        await asyncio.wait_for(entered_start.wait(), timeout=5.0)
        await racing_srv.close()
        assert racing_srv._closed is True
        assert racing_srv._started is False
        assert racing_srv._http_server is None
        assert racing_srv._pool.reaper_task is None
        assert racing_srv.warm_count == 0
        with pytest.raises(RuntimeError, match="closed during startup"):
            await start_task

        # 4. ContainerSandbox.start() cancellation removes owned workdir and runs rm -f
        #    using the unique per-attempt container name.
        run_entered = asyncio.Event()
        rm_calls: list[list[str]] = []
        created_workdirs: list[Path] = []
        started_names: list[str] = []

        async def _blocking_run_cli(self, argv):
            if len(argv) >= 2 and argv[1] == "run":
                v_idx = argv.index("-v")
                created_workdirs.append(Path(argv[v_idx + 1].split(":", 1)[0]))
                name_idx = argv.index("--name")
                started_names.append(argv[name_idx + 1])
                run_entered.set()
                await asyncio.Future()
            if len(argv) >= 2 and argv[1] == "rm":
                rm_calls.append(list(argv))
            return 0, "", ""

        monkeypatch.setattr(
            ContainerSandbox,
            "_detect_cli",
            staticmethod(lambda: ("/usr/bin/docker", None)),
        )
        monkeypatch.setattr(ContainerSandbox, "_run_cli", _blocking_run_cli)

        scratch_dir = tmp_path / "container_cancel"
        sb = ContainerSandbox(image="python:3.11-slim")
        sb_task = asyncio.create_task(
            sb.start(
                spec=SandboxSpec(
                    instance_id="cancel-case", scratch_root=str(scratch_dir)
                )
            )
        )
        await asyncio.wait_for(run_entered.wait(), timeout=5.0)
        assert len(created_workdirs) == 1
        assert len(started_names) == 1
        assert started_names[0].startswith("rlinf-cancel-case-")
        expected_workdir = created_workdirs[0]
        assert expected_workdir.is_dir()
        sb_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await sb_task
        assert not expected_workdir.exists()
        assert any(
            cmd[:3] == ["/usr/bin/docker", "rm", "-f"] and cmd[-1] == started_names[0]
            for cmd in rm_calls
        )

        # 5. IsolatedVenvProcess.start() offloads terminate_sync off the event loop thread.
        loop_tid = threading.get_ident()
        term_tids: list[int] = []
        proc_owner = IsolatedVenvProcess()
        orig_terminate = proc_owner.terminate_sync

        def _recording_terminate() -> None:
            term_tids.append(threading.get_ident())
            orig_terminate()

        monkeypatch.setattr(proc_owner, "terminate_sync", _recording_terminate)
        iso_task = asyncio.create_task(
            proc_owner.start(
                sys.executable,
                write_spec=lambda sp, rp: sp.write_text("{}", encoding="utf-8"),
                env=os.environ.copy(),
                timeout_s=5.0,
            )
        )
        await asyncio.sleep(0.02)
        iso_task.cancel()
        with pytest.raises((asyncio.CancelledError, RuntimeError)):
            await iso_task
        assert term_tids and term_tids[0] != loop_tid

    asyncio.run(_run_async())


def test_cancel_during_env_build_restart_closed_poisoned_send_fault_and_spec_dir_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Round 3 lifecycle, cancellation, poison-faulting, and temp-dir cleanup invariants."""
    from rlinf.envs.process import ProcessEnv
    from rlinf.envs.serving.process import IsolatedVenvProcess

    async def _run_async() -> None:
        # 1. Restarting a started-then-closed EnvServer must raise RuntimeError.
        srv = EnvServer(CounterEnv, num_envs=1)
        await srv.start()
        await srv.close()
        with pytest.raises(RuntimeError, match="Cannot restart a closed EnvServer"):
            await srv.start()

        # 2. close() racing with slow VectorEnv construction keeps the event loop
        #    responsive and closes the constructed env once its thread settles.
        build_entered = threading.Event()
        lifecycle: list[str] = []

        class _SlowCloseTrackVecEnv(VectorEnv):
            def __init__(self, num_envs: int = 1) -> None:
                self.num_envs = num_envs
                build_entered.set()
                time.sleep(0.25)
                lifecycle.append("created")

            def reset(self, *, seed=None, options=None):
                del seed, options
                return {"v": np.zeros(self.num_envs, dtype=np.float32)}, {}

            def step(self, actions):
                del actions
                z = np.zeros(self.num_envs, dtype=np.float32)
                b = np.zeros(self.num_envs, dtype=bool)
                return {"v": z}, z, b, b, {}

            def close(self) -> None:
                lifecycle.append("closed")

        slow_srv = EnvServer(_SlowCloseTrackVecEnv, num_envs=1)
        ticks = 0
        stop_ticker = asyncio.Event()

        async def _ticker() -> None:
            nonlocal ticks
            while not stop_ticker.is_set():
                ticks += 1
                await asyncio.sleep(0.02)

        ticker_task = asyncio.create_task(_ticker())
        start_task = asyncio.create_task(slow_srv.start())
        while not build_entered.is_set():
            await asyncio.sleep(0.01)
        await slow_srv.close()
        stop_ticker.set()
        await ticker_task
        with pytest.raises(RuntimeError, match="closed during startup"):
            await start_task
        assert lifecycle == ["created", "closed"]
        assert ticks >= 5, f"Event loop stalled during close(): only {ticks} ticks"

        # 3. Cancelling _handle_reset during ProcessSandbox.host_env() closes the child cleanly.
        cloned_sandboxes: list[ProcessSandbox] = []
        orig_clone = ProcessSandbox.clone

        def _tracking_clone(self: ProcessSandbox) -> ProcessSandbox:
            cloned = orig_clone(self)
            cloned_sandboxes.append(cloned)
            return cloned

        monkeypatch.setattr(ProcessSandbox, "clone", _tracking_clone)

        host_entered = threading.Event()
        orig_host_env = ProcessSandbox.host_env

        def _slow_host_env(self: ProcessSandbox, factory, **kwargs):
            host_entered.set()
            time.sleep(0.2)
            return orig_host_env(self, factory, **kwargs)

        monkeypatch.setattr(ProcessSandbox, "host_env", _slow_host_env)

        async with EnvServer(
            CounterEnv,
            num_envs=1,
            sandbox=ProcessSandbox(start_method="fork"),
        ) as host_srv:
            await host_srv._handle_allocate({"client_id": "cancel-host"})
            reset_task = asyncio.create_task(
                host_srv._handle_reset({"client_id": "cancel-host", "seed": 1})
            )
            while not host_entered.is_set():
                await asyncio.sleep(0.01)
            reset_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await reset_task
            assert cloned_sandboxes
            for sb in cloned_sandboxes:
                assert not sb.is_alive
                assert sb._hosted_env is None

        # 4. IsolatedVenvProcess.start() removes spec_dir even if write_spec raises.
        created_dirs: list[Path] = []
        proc_owner = IsolatedVenvProcess()

        def _failing_write_spec(sp: Path, rp: Path) -> None:
            del rp
            created_dirs.append(sp.parent)
            (sp.parent / ".ready.json-leftover.tmp").write_text(
                "partial", encoding="utf-8"
            )
            raise ValueError("unserializable spec")

        with pytest.raises(ValueError, match="unserializable spec"):
            await proc_owner.start(
                sys.executable,
                write_spec=_failing_write_spec,
                env=os.environ.copy(),
            )
        assert len(created_dirs) == 1
        assert not created_dirs[0].exists()

    asyncio.run(_run_async())

    # 5. ProcessEnv and BatchVectorEnv fault on poisoned RuntimeError from conn.send()
    #    while remaining healthy on clean Phase-1 encode errors (conn.closed == False).
    pe = ProcessEnv(CounterEnv, process=ProcessConfig(start_method="fork"))
    try:
        pe.reset(seed=0)
        with pytest.raises(TypeError):
            pe.step(threading.Lock())
        assert pe._faulted_reason is None
        obs, _, _, _, _ = pe.step(1)
        assert obs["pos"] == 1

        orig_conn = pe._conn
        assert orig_conn is not None

        def _poison_send(*args, **kwargs):
            del args, kwargs
            orig_conn.close()
            raise RuntimeError("Unexpected LocalConnection ACK kind 99")

        monkeypatch.setattr(orig_conn, "send", _poison_send)
        with pytest.raises(RuntimeError, match="Unexpected LocalConnection ACK"):
            pe.step(2)
        assert pe._faulted_reason is not None
        assert pe._proc is None or not pe._proc.is_alive()
    finally:
        pe.close()

    bve = BatchVectorEnv(
        CounterEnv, num_envs=2, process=ProcessConfig(start_method="fork")
    )
    try:
        bve.reset(seed=0)
        with pytest.raises(TypeError):
            bve.step([1, threading.Lock()])
        assert bve._pool._faulted_reason is None
        obs_b, _, _, _, _ = bve.step([1, 1])
        assert list(obs_b["pos"]) == [2, 2]

        conn1 = bve._pool._conns[1]

        def _poison_pool_send(*args, **kwargs):
            del args, kwargs
            conn1.close()
            raise RuntimeError("Unexpected LocalConnection ACK kind 99")

        monkeypatch.setattr(conn1, "send", _poison_pool_send)
        with pytest.raises(RuntimeError, match="Unexpected LocalConnection ACK"):
            bve.step([1, 1])
        assert bve._pool._faulted_reason is not None
        assert all(not p.is_alive() for p in bve._pool._procs)
    finally:
        bve.close()

    # 6. Importing rlinf.envs.serving.inspector (used by spawned ProcessEnv children)
    #    must not eagerly pull aiohttp or torch via rlinf/envs/serving/__init__.py.
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from rlinf.envs.serving.inspector import _EnvInspector; "
                "assert _EnvInspector is not None; "
                "assert 'aiohttp' not in sys.modules, 'aiohttp eagerly imported'; "
                "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
                "print('LAZY_SERVING_OK')"
            ),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "LAZY_SERVING_OK" in res.stdout


def test_default_unbounded_timeouts_and_opt_in_lease_reaping():
    """Default server/client/sandbox timeouts are None; explicit TTL enables auto-heartbeat."""
    sb_offload = ProcessSandbox().with_offload()
    assert sb_offload.rpc_timeout_s is None
    sb_timed = ProcessSandbox().with_offload(rpc_timeout_s=45.0)
    assert sb_timed.rpc_timeout_s == 45.0

    async def _run() -> None:
        # 1. Default EnvServer disables idle reaping and default EnvClient disables
        #    both request timeout and background heartbeat tasks.
        async with EnvServer(CounterEnv, num_envs=1) as srv:
            assert srv._idle_timeout_s is None
            assert srv._pool.reaper_task is None
            async with EnvClient(srv.url) as client:
                assert client._timeout_s is None
                assert client._heartbeat_interval_s is None
                obs, _ = await client.reset(seed=3)
                assert obs["pos"] == 3
                assert client._server_idle_timeout_s is None
                assert client._heartbeat_task is None
                obs2, *_ = await client.step(2)
                assert obs2["pos"] == 5
            async with srv.client() as helper_client:
                assert helper_client._timeout_s is None

        # 2. Explicit server idle_timeout_s activates reaping and client auto-heartbeats
        #    at ttl / 3 so active allocations stay alive past idle_timeout_s.
        async with EnvServer(CounterEnv, num_envs=1, idle_timeout_s=0.45) as ttl_srv:
            assert ttl_srv._idle_timeout_s == pytest.approx(0.45)
            assert ttl_srv._pool.reaper_task is not None
            async with EnvClient(ttl_srv.url) as auto_hb:
                assert auto_hb._heartbeat_interval_s is None
                await auto_hb.reset(seed=1)
                assert auto_hb._server_idle_timeout_s == pytest.approx(0.45)
                assert auto_hb._effective_heartbeat_interval_s() == pytest.approx(0.15)
                assert auto_hb._heartbeat_task is not None
                await asyncio.sleep(0.65)
                obs3, *_ = await auto_hb.step(4)
                assert obs3["pos"] == 5

        # 3. Sandbox exec defaults to timeout_s=None while explicit timeout_s still kills.
        async with EnvClient.launch("shell", sandbox=LocalSandbox()) as shell_client:
            await shell_client.reset()
            ok = await shell_client.exec([sys.executable, "-c", "print('ok')"])
            assert ok.exit_code == 0
            assert ok.timed_out is False
            assert ok.stdout.strip() == "ok"

            timed = await shell_client.exec(
                [sys.executable, "-c", "import time; time.sleep(5)"],
                timeout_s=0.15,
            )
            assert timed.timed_out is True

    asyncio.run(_run())


class _TagObsWrapper:
    """Plain non-gym wrapper appending a tag to observations without wrapper_ctx."""

    def __init__(self, env: Any, *, tag: str) -> None:
        self.env = env
        self._tag = tag

    def reset(self, **kwargs: Any):
        obs, info = self.env.reset(**kwargs)
        info = dict(info)
        info.setdefault("tags", []).append(self._tag)
        return obs, info

    def step(self, action: Any):
        obs, reward, term, trunc, info = self.env.step(action)
        info = dict(info)
        info.setdefault("tags", []).append(self._tag)
        return obs, reward, term, trunc, info

    def close(self) -> None:
        self.env.close()


class _ContextEchoWrapper:
    """Wrapper declaring ``wrapper_ctx`` to verify automatic runtime context injection."""

    def __init__(
        self,
        env: Any,
        *,
        tag: str = "ctx",
        wrapper_ctx: Any = None,
    ) -> None:
        self.env = env
        self._tag = tag
        self._ctx = wrapper_ctx

    def reset(self, **kwargs: Any):
        obs, info = self.env.reset(**kwargs)
        info = dict(info)
        info["wrapper_ctx"] = (
            {
                "tag": self._tag,
                "rank": self._ctx.rank,
                "num_envs": self._ctx.num_envs,
                "env_index": self._ctx.env_index,
                "seed_offset": self._ctx.seed_offset,
            }
            if self._ctx is not None
            else None
        )
        return obs, info

    def step(self, action: Any):
        return self.env.step(action)

    def close(self) -> None:
        self.env.close()


def test_env_server_generic_wrappers_composition_context_yaml_and_serialization(
    tmp_path: Path,
) -> None:
    """Verify generic wrappers=[...], WrapperContext, YAML wrappers, and launch-spec serialization."""
    from rlinf.envs import WrapperSpec

    # 1. Ordered composition with WrapperSpec, functools.partial, and plain callable;
    #    health() and client.wrappers expose exact inner -> outer names.
    async def _run() -> None:
        def _lambda_tag(env: Any) -> Any:
            return _TagObsWrapper(env, tag="outer_fn")

        async with EnvClient.launch(
            CounterEnv,
            num_envs=2,
            shard=ShardConfig(seed_offset=10, total_num_processes=4, rank=3),
            wrappers=[
                WrapperSpec(_TagObsWrapper, kwargs={"tag": "inner"}),
                functools.partial(_ContextEchoWrapper, tag="mid"),
                _lambda_tag,
            ],
        ) as root:
            assert root.wrappers == (
                "_TagObsWrapper",
                "_ContextEchoWrapper",
                "_lambda_tag",
            )
            health = await root.health()
            assert health["wrappers"] == [
                "_TagObsWrapper",
                "_ContextEchoWrapper",
                "_lambda_tag",
            ]
            slot1 = root[1]
            assert slot1.wrappers == (
                "_TagObsWrapper",
                "_ContextEchoWrapper",
                "_lambda_tag",
            )
            _, info = await slot1.reset(seed=7)
            assert info["tags"] == ["inner", "outer_fn"]
            assert info["wrapper_ctx"] == {
                "tag": "mid",
                "rank": 3,
                "num_envs": 1,
                "env_index": 1,
                "seed_offset": 11,
            }

        # 2. EnvServer.from_yaml defaults to zero wrappers when none are enabled,
        #    and loads generic declarative YAML wrappers: [...] when present.
        @register_env("unit_yaml_wrap_counter", override=True)
        class _YamlCounter(CounterEnv):
            pass

        try:
            plain_yaml = tmp_path / "plain_env.yaml"
            plain_yaml.write_text(
                "env:\n  train:\n    env_type: unit_yaml_wrap_counter\n    total_num_envs: 1\n",
                encoding="utf-8",
            )
            plain_srv = EnvServer.from_yaml(plain_yaml, split="train")
            assert plain_srv.wrappers == ()

            wrapped_yaml = tmp_path / "wrapped_env.yaml"
            wrapped_yaml.write_text(
                textwrap.dedent(
                    """
                    env:
                      train:
                        env_type: unit_yaml_wrap_counter
                        total_num_envs: 1
                        wrappers:
                          - target: test_env_server:_TagObsWrapper
                            tag: yaml_inner
                          - target: test_env_server:_ContextEchoWrapper
                            tag: yaml_outer
                    """
                ),
                encoding="utf-8",
            )
            async with EnvServer.from_yaml(wrapped_yaml, split="train") as yaml_srv:
                assert yaml_srv.wrappers == ("_TagObsWrapper", "_ContextEchoWrapper")
                async with yaml_srv.client() as c:
                    assert c.wrappers == ("_TagObsWrapper", "_ContextEchoWrapper")
                    _, yinfo = await c.reset(seed=2)
                    assert yinfo["tags"] == ["yaml_inner"]
                    assert yinfo["wrapper_ctx"]["tag"] == "yaml_outer"
        finally:
            EnvRegistry.unregister("unit_yaml_wrap_counter")

    asyncio.run(_run())

    # 3. Launch spec serializes top-level WrapperSpec / partial cleanly and rejects lambdas.
    serializable_srv = EnvServer(
        CounterEnv,
        shard=ShardConfig(rank=4),
        wrappers=[
            functools.partial(_TagObsWrapper, tag="p"),
            WrapperSpec(_ContextEchoWrapper, kwargs={"tag": "s"}, name="CtxWrap"),
        ],
    )
    spec = serializable_srv._build_launch_spec(context="UnitTest")
    assert spec["rank"] == 4
    assert spec["wrappers"] == [
        {"target": "test_env_server:_TagObsWrapper", "kwargs": {"tag": "p"}},
        {
            "target": "test_env_server:_ContextEchoWrapper",
            "kwargs": {"tag": "s"},
            "name": "CtxWrap",
        },
    ]

    lambda_srv = EnvServer(CounterEnv, wrappers=[lambda e: _TagObsWrapper(e, tag="x")])
    with pytest.raises(ValueError, match="top-level importable"):
        lambda_srv._build_launch_spec(context="UnitTest")


class _SlottedPureWrapper:
    """Plain Python wrapper with __slots__ and non-.env attribute (no gym dependency)."""

    __slots__ = ("_inner", "calls")

    def __init__(self, env: Any) -> None:
        self._inner = env
        self.calls = 0

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        self.calls += 1
        return self._inner.reset(**kwargs)

    def step(self, action: Any) -> Any:
        self.calls += 1
        return self._inner.step(action)

    def wrapper_ping(self) -> tuple[str, int]:
        return ("pong", self.calls)

    def close(self) -> None:
        self._inner.close()


class _StateOffloadSim(VectorEnv):
    """Minimal batched VectorEnv supporting get_state/load_state offload."""

    def __init__(self, num_envs: int = 2) -> None:
        self.num_envs = num_envs
        self._val = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
        env_ids: Any = None,
    ) -> tuple[dict[str, int], dict[str, Any]]:
        del options, env_ids
        self._val = int(seed or 0)
        return {"val": self._val}, {}

    def step(
        self, actions: Any
    ) -> tuple[dict[str, int], float, bool, bool, dict[str, Any]]:
        self._val += int(actions)
        return {"val": self._val}, float(self._val), False, False, {}

    def env_ping(self) -> int:
        return self._val

    def get_state(self) -> bytes:
        return str(self._val).encode("utf-8")

    def load_state(self, state: bytes) -> None:
        self._val = int(state.decode("utf-8"))


class _ClassMethodWrapper:
    """Top-level wrapper with bound classmethod factory for display_name parity tests."""

    def __init__(self, env: Any) -> None:
        self.env = env

    @classmethod
    def from_cfg(cls, env: Any) -> _ClassMethodWrapper:
        return cls(env)

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        return self.env.reset(**kwargs)

    def step(self, action: Any) -> Any:
        return self.env.step(action)

    def close(self) -> None:
        self.env.close()


def test_plain_python_wrapper_chain_discovery_process_offload_and_rollback() -> None:
    """Verify plain-Python wrapper traversal, startup methods, rollback, and display_name parity."""
    from rlinf.envs import WrapperSpec
    from rlinf.envs.serving.inspector import _EnvInspector

    # 1. Bound classmethod display_name stays identical across to_dict() -> from_dict().
    cm_spec = WrapperSpec(_ClassMethodWrapper.from_cfg)
    assert cm_spec.display_name == "_ClassMethodWrapper"
    roundtripped = WrapperSpec.from_dict(cm_spec.to_dict())
    assert roundtripped.display_name == "_ClassMethodWrapper"

    # 2. Non-batched Env + slotted plain-Python wrapper:
    #    - client.methods exposes BOTH wrapper_ping and inner CounterEnv methods before reset()
    #    - inner RPC, evaluate(), and fork() work cleanly through the non-gym wrapper
    async def _run() -> None:
        async with EnvClient.launch(
            CounterEnv,
            num_envs=2,
            wrappers=[_SlottedPureWrapper],
        ) as root:
            assert "wrapper_ping" in root.methods
            assert "set_tag" in root.methods
            assert "get_tag" in root.methods
            await root.reset(seed=5)
            assert await root.wrapper_ping() == ("pong", 1)
            assert await root.set_tag("wrapped") == "wrapped"
            assert await root.get_tag() == "wrapped"
            ev = await root.evaluate({"target": 5})
            assert ev.success is True
            (branch,) = await root.fork(1)
            await branch.step(3)
            assert await branch.get_tag() == "wrapped"
            assert await branch.wrapper_ping() == ("pong", 2)
            assert await root.wrapper_ping() == ("pong", 1)

        # 3. Batched VectorEnv + ProcessSandbox(offload=process_respawn) + plain-Python wrapper:
        #    - find_process_env locates ProcessEnv across the non-gym wrapper
        #    - inner RPC + offload/onload respawn preserve outer wrapper state
        async with EnvClient.launch(
            _StateOffloadSim,
            num_envs=2,
            sandbox=ProcessSandbox(offload="process_respawn"),
            wrappers=[_SlottedPureWrapper],
        ) as sim:
            assert "wrapper_ping" in sim.methods
            assert "env_ping" in sim.methods
            assert "offload" in sim.methods
            assert "onload" in sim.methods
            assert sim._managed_server is not None
            entry0 = sim._managed_server._pool.envs[0]
            assert (
                _EnvInspector.find_process_env(entry0.env, layers=entry0.env_layers)
                is not None
            )
            await sim.reset(seed=10)
            await sim.step(7)
            assert await sim.env_ping() == 17
            assert await sim.wrapper_ping() == ("pong", 2)
            await sim.pause()
            await sim.resume()
            assert await sim.env_ping() == 17
            assert await sim.wrapper_ping() == ("pong", 2)

        # 4. Partial-failure rollback closes already-constructed inner wrappers cleanly
        #    without leaking them or double-closing raw_env.
        events: list[str] = []

        class _TrackedEnv(CounterEnv):
            def close(self) -> None:
                events.append("raw_close")

        class _InnerWrapper:
            def __init__(self, env: Any) -> None:
                self.env = env
                events.append("inner_init")

            def close(self) -> None:
                events.append("inner_close")
                self.env.close()

        class _BoomWrapper:
            def __init__(self, env: Any) -> None:
                del env
                raise RuntimeError("outer wrapper failed")

        # EnvServer rollback on partial wrapper failure (single close, no double-close)
        async with EnvClient.launch(
            _TrackedEnv,
            num_envs=1,
            wrappers=[_InnerWrapper, _BoomWrapper],
        ) as fail_client:
            with pytest.raises(RPCError, match="outer wrapper failed"):
                await fail_client.reset()
        assert events == ["inner_init", "inner_close", "raw_close"]

        # Async close() rollback when an outer wrapper's close() raises still closes inner raw_env.
        async_events: list[str] = []

        class _AsyncCloseRawEnv(Env):
            def reset(self, *, seed=None, options=None):
                del seed, options
                return {"ok": True}, {}

            def step(self, action):
                return {"a": action}, 0.0, False, False, {}

            async def close(self) -> None:
                await asyncio.sleep(0)
                async_events.append("raw_async_close")

        class _RaisingCloseWrapper:
            def __init__(self, env: Any) -> None:
                self.env = env
                async_events.append("wrapper_init")

            def close(self) -> None:
                async_events.append("wrapper_close_boom")
                raise RuntimeError("wrapper close boom")

        async with EnvClient.launch(
            _AsyncCloseRawEnv,
            num_envs=1,
            wrappers=[_RaisingCloseWrapper, _BoomWrapper],
        ) as async_fail_client:
            with pytest.raises(RPCError, match="outer wrapper failed"):
                await async_fail_client.reset()
        assert async_events == ["wrapper_init", "wrapper_close_boom", "raw_async_close"]

    asyncio.run(_run())


def test_physical_vector_env_and_manifest_physical_retire_on_release() -> None:
    """Verify VectorEnv(physical=True) and manifest physical=True retire via close() on release."""
    vec_closes: list[str] = []
    gym_closes: list[str] = []

    class _PhysicalVectorSim(VectorEnv):
        physical = True

        def __init__(self, num_envs: int = 1) -> None:
            self.num_envs = num_envs

        def reset(self, *, seed=None, options=None, env_ids=None):
            del seed, options, env_ids
            return {"ok": True}, {}

        def step(self, actions):
            del actions
            return {"ok": True}, 0.0, False, False, {}

        def close(self) -> None:
            vec_closes.append("closed")

    class _PlainPhysicalGymLike:
        """Non-Env/non-VectorEnv class registered with manifest physical=True (like RealWorldEnv)."""

        def __init__(self, num_envs: int = 1) -> None:
            self.num_envs = num_envs

        def reset(self, **kwargs: Any):
            del kwargs
            return {"ok": True}, {}

        def step(self, action: Any):
            del action
            return {"ok": True}, 0.0, False, False, {}

        def close(self) -> None:
            gym_closes.append("closed")

    async def _run() -> None:
        async with EnvClient.launch(_PhysicalVectorSim, num_envs=1) as c1:
            await c1.reset()
            await c1.release()
        assert vec_closes == ["closed"]

        manifest = EnvManifest(
            name="unit_physical_gym_like",
            batched=True,
            physical=True,
            loader=_PlainPhysicalGymLike,
        )
        async with EnvServer.from_manifest(manifest, num_envs=1) as srv:
            async with srv.client() as c2:
                await c2.reset()
                await c2.release()
                assert srv._pool.envs[0].env is None
        assert gym_closes == ["closed"]

    asyncio.run(_run())


def test_env_registry_discovery_is_import_order_invariant() -> None:
    """Verify importing in-tree sim packages before or after @register_env stays order-invariant."""
    repo_root = str(Path(__file__).resolve().parents[2])
    env = {**os.environ, "PYTHONPATH": repo_root}

    # Order A: direct import of built-in sim before user override
    script_a = textwrap.dedent(
        """
        import rlinf.envs.sim.maniskill
        from rlinf.envs import Env, EnvRegistry, register_env

        try:
            @register_env("maniskill")
            class _ShouldFail(Env):
                def reset(self, *, seed=None, options=None):
                    return {}, {}
                def step(self, action):
                    return {}, 0.0, False, False, {}
            raise AssertionError("Expected duplicate registration without override=True to fail")
        except ValueError:
            pass

        @register_env("maniskill", override=True)
        class UserManiskill(Env):
            def reset(self, *, seed=None, options=None):
                return {}, {}
            def step(self, action):
                return {}, 0.0, False, False, {}

        assert EnvRegistry.get("maniskill").resolve_env_cls() is UserManiskill
        assert "libero" in EnvRegistry.list_envs()
        assert EnvRegistry.get("maniskill").resolve_env_cls() is UserManiskill
        """
    )
    res_a = subprocess.run(
        [sys.executable, "-B", "-c", script_a],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_a.returncode == 0, res_a.stderr

    # Order B: user override BEFORE importing in-tree sim package
    script_b = textwrap.dedent(
        """
        from rlinf.envs import Env, EnvManifest, EnvRegistry, ShellEnv, register_env

        try:
            @register_env("maniskill")
            class _ShouldFailEarly(Env):
                def reset(self, *, seed=None, options=None):
                    return {}, {}
                def step(self, action):
                    return {}, 0.0, False, False, {}
            raise AssertionError("Expected duplicate registration without override=True to fail")
        except ValueError:
            pass

        @register_env("maniskill", override=True)
        class EarlyUserManiskill(Env):
            def reset(self, *, seed=None, options=None):
                return {}, {}
            def step(self, action):
                return {}, 0.0, False, False, {}

        import rlinf.envs.sim.maniskill
        assert EnvRegistry.get("maniskill").resolve_env_cls() is EarlyUserManiskill
        assert "libero" in EnvRegistry.list_envs()
        assert EnvRegistry.get("maniskill").resolve_env_cls() is EarlyUserManiskill

        # Reusing ShellEnv via EnvRegistry.register registers and unregisters cleanly.
        EnvRegistry.register(EnvManifest(name="custom_shell_alias", loader=ShellEnv))
        assert "custom_shell_alias" in EnvRegistry.list_envs()
        EnvRegistry.unregister("custom_shell_alias")
        assert "custom_shell_alias" not in EnvRegistry.list_envs()
        """
    )
    res_b = subprocess.run(
        [sys.executable, "-B", "-c", script_b],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_b.returncode == 0, res_b.stderr


class _LegacyGymBatchedSim:
    """Plain non-VectorEnv batched simulator testing explicit batched=True and is_start."""

    def __init__(self, num_envs: int = 1, seed_offset: int = 0) -> None:
        self.num_envs = int(num_envs)
        self.seed_offset = int(seed_offset)
        self.is_start = False

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, int], dict[str, Any]]:
        del options
        was_start = self.is_start
        self.is_start = False
        return (
            {"num_envs": self.num_envs, "seed": int(seed or 0) + self.seed_offset},
            {"is_start": was_start, "seed_offset": self.seed_offset},
        )

    def step(
        self, action: Any
    ) -> tuple[dict[str, int], float, bool, bool, dict[str, Any]]:
        return {"action": int(action)}, 1.0, False, False, {}

    def close(self) -> None:
        return None


def test_batched_flag_process_is_start_daemon_preserve_and_narrow_exports() -> None:
    """Verify explicit batched=True, wrapped ProcessEnv is_start forwarding, daemon preservation, and exports."""
    import rlinf.envs as envs_pkg
    from rlinf.envs.manifest import EnvManifest as ManifestCls
    from rlinf.envs.process import OffloadMode
    from rlinf.envs.wrappers import build_wrappers_from_cfg

    # 1. Narrowed top-level exports exclude internal DTOs and EnvPhase; manifest lives in rlinf.envs.manifest.
    assert envs_pkg.EnvManifest is ManifestCls
    for removed_name in (
        "EnvPhase",
        "HostFacts",
        "VerifyReport",
        "OpenEnvState",
        "ToolSchema",
    ):
        assert removed_name not in envs_pkg.__all__
        assert not hasattr(envs_pkg, removed_name)

    # 2. ProcessSandbox.with_offload preserves daemon=True instead of clobbering it.
    sb = ProcessSandbox(daemon=True, num_threads=2).with_offload(
        OffloadMode.PROCESS_RESPAWN
    )
    assert sb.daemon is True
    assert sb.num_threads == 2
    assert sb.offload is OffloadMode.PROCESS_RESPAWN
    assert sb.with_offload(OffloadMode.NONE, daemon=False).daemon is False

    # 3. EnvClient.launch("shell", batched=True) rejects redundant batched override on registered names.
    with pytest.raises(ValueError, match="Cannot pass batched="):
        EnvClient.launch("shell", batched=True)

    # 4. EnvServer / EnvClient.launch accept batched=True for non-VectorEnv simulators, and
    #    reset(is_start=True) propagates cleanly across outer wrappers into ProcessSandbox children.
    async def _run() -> None:
        async with EnvClient.launch(
            _LegacyGymBatchedSim,
            batched=True,
            num_envs=[2, 2],
            sandbox=ProcessSandbox(),
            wrappers=build_wrappers_from_cfg(
                {}, delay_sampler={"type": "constant", "delay": 0.001}
            ),
        ) as root:
            assert len(root) == 2
            assert root.num_envs == 4
            assert root[0].num_envs == 2
            assert root[1].num_envs == 2

            obs0, info0 = await root[0].reset(seed=10, is_start=True)
            assert obs0 == {"num_envs": 2, "seed": 10}
            assert info0["is_start"] is True
            _, info0_next = await root[0].reset(seed=10)
            assert info0_next["is_start"] is False

            obs1, info1 = await root[1].reset(seed=10)
            assert obs1 == {"num_envs": 2, "seed": 11}
            assert info1["is_start"] is False

    asyncio.run(_run())


class _MarkerPhysicalEnv(Env):
    """Physical env writing close markers to disk for in-process retirement tests."""

    physical = True

    def __init__(self, marker_path: str) -> None:
        self._marker_path = Path(marker_path)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        del seed, options
        return {"ready": True}, {}

    def step(
        self, action: Any
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        return {"action": action}, 0.0, False, False, {}

    def close(self) -> None:
        with self._marker_path.open("a", encoding="utf-8") as fh:
            fh.write("close\n")


class _StatefulRespawnEnv(Env):
    """Stateful single-instance env supporting ProcessSandbox process_respawn offload."""

    def __init__(self) -> None:
        self._total = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, int], dict[str, Any]]:
        del options
        self._total = int(seed or 0)
        return {"total": self._total}, {}

    def step(
        self, action: Any
    ) -> tuple[dict[str, int], float, bool, bool, dict[str, Any]]:
        self._total += int(action)
        return {"total": self._total}, float(self._total), False, False, {}

    def get_state(self) -> bytes:
        return str(self._total).encode("utf-8")

    def load_state(self, state: bytes) -> None:
        self._total = int(state.decode("utf-8"))


class _PartialSpecEnv(Env):
    """Env with static_spec and custom method wrapped in functools.partial."""

    def __init__(self, scale: int = 1) -> None:
        self._scale = int(scale)

    @classmethod
    def static_spec(cls, cfg: Any = None) -> dict[str, Any]:
        del cfg
        return {"kind": "partial_spec"}

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, int], dict[str, Any]]:
        del seed, options
        return {"scale": self._scale}, {}

    def step(
        self, action: Any
    ) -> tuple[dict[str, int], float, bool, bool, dict[str, Any]]:
        return {"scaled": int(action) * self._scale}, 0.0, False, False, {}

    def custom_scale(self, value: int) -> int:
        return int(value) * self._scale


class _TaskReplaceSandbox(LocalSandbox):
    """Injected sandbox requiring fresh startup whenever task options change."""

    def requires_task_start(self, manifest: EnvManifest | None = None) -> bool:
        del manifest
        return True

    @classmethod
    def probe(cls):
        caps = super().probe()
        return SandboxCapabilities(
            isolation=caps.isolation,
            supports_pause=True,
            supports_env_host=caps.supports_env_host,
            supports_exec=caps.supports_exec,
            available=True,
        )

    async def pause(self) -> None:
        return None

    async def resume(self) -> None:
        return None


def test_physical_hold_paused_state_partial_factory_and_caller_registration(
    tmp_path: Path,
) -> None:
    """Verify physical hold(), paused_envs accuracy, partial factory inspection, and caller registration."""
    import functools

    from rlinf.envs.process import OffloadMode
    from rlinf.envs.serving.inspector import _EnvInspector
    from rlinf.envs.shell import ShellEnv

    # 1. NF4: functools.partial (including nested partial) preserves supports_state_offload.
    nested_partial = functools.partial(functools.partial(_StatefulRespawnEnv))
    assert _EnvInspector.supports_state_offload(nested_partial) is True
    assert _EnvInspector.extract_factory_spec(
        functools.partial(_PartialSpecEnv, scale=3)
    ) == {"kind": "partial_spec"}

    # 2. Unified single-table registration requires explicit override=True for replacing built-ins.
    orig_shell_manifest = EnvRegistry.get("shell")
    try:
        register_env("user_shell_alias", sandbox="local")(ShellEnv)
        assert EnvRegistry.get("user_shell_alias").sandbox == "local"
        EnvRegistry.unregister("user_shell_alias")
        assert "user_shell_alias" not in EnvRegistry.list_envs()

        with pytest.raises(ValueError, match="already registered"):
            register_env("shell", sandbox="local")(ShellEnv)
        register_env("shell", sandbox="local", override=True)(ShellEnv)
        assert EnvRegistry.get("shell").sandbox == "local"
    finally:
        EnvRegistry.unregister("user_shell_alias")
        EnvRegistry.register(orig_shell_manifest, override=True)
    assert EnvRegistry.get("shell").sandbox == "nono"

    async def _run() -> None:
        # 3. NF1: physical env retires via close() for lambda factory, from_manifest(physical=False),
        #    lazy @register_env, and ProcessSandbox.
        p_lambda = tmp_path / "close_lambda.txt"
        async with EnvServer(lambda: _MarkerPhysicalEnv(str(p_lambda))) as srv:
            async with srv.client() as c:
                await c.reset()
                await c.release()
                assert p_lambda.read_text(encoding="utf-8").splitlines() == ["close"]
        assert p_lambda.read_text(encoding="utf-8").splitlines() == ["close"]

        p_manifest = tmp_path / "close_manifest.txt"
        manifest = EnvManifest(
            name="unit_phys_manifest_default",
            loader=functools.partial(_MarkerPhysicalEnv, str(p_manifest)),
        )
        assert manifest.physical is False
        async with EnvServer.from_manifest(manifest) as srv:
            async with srv.client() as c:
                await c.reset()
                await c.release()
                assert p_manifest.read_text(encoding="utf-8").splitlines() == ["close"]
        assert p_manifest.read_text(encoding="utf-8").splitlines() == ["close"]

        p_lazy = tmp_path / "close_lazy.txt"

        @register_env("unit_lazy_phys_env", lazy=True, override=True)
        def _load_lazy_phys(_cfg: Any = None) -> Any:
            return functools.partial(_MarkerPhysicalEnv, str(p_lazy))

        try:
            async with EnvServer.from_name("unit_lazy_phys_env") as srv:
                async with srv.client() as c:
                    await c.reset()
                    await c.release()
                    assert p_lazy.read_text(encoding="utf-8").splitlines() == ["close"]
            assert p_lazy.read_text(encoding="utf-8").splitlines() == ["close"]
        finally:
            EnvRegistry.unregister("unit_lazy_phys_env")

        p_proc = tmp_path / "close_proc.txt"
        with pytest.raises(ValueError, match="Cannot host physical environment"):
            EnvServer(
                functools.partial(_MarkerPhysicalEnv, str(p_proc)),
                sandbox=ProcessSandbox(),
            )
        with pytest.raises(ValueError, match="Cannot host a physical environment"):
            ProcessEnv(functools.partial(_MarkerPhysicalEnv, str(p_proc)))

        # 4. NF3: paused_envs excludes uninitialized slots, clears on ProcessEnv auto-onload,
        #    and clears when a paused sandbox is replaced on task change.
        async with EnvServer(
            _StatefulRespawnEnv,
            num_envs=3,
            sandbox=ProcessSandbox(offload=OffloadMode.PROCESS_RESPAWN),
        ) as srv:
            async with srv.client() as root:
                s0 = root[0]
                await s0.reset(seed=5)
                await root.pause()
                assert (await root.health())["paused_envs"] == 1
                assert srv._pool.envs[0].paused is True
                assert srv._pool.envs[1].paused is False
                assert srv._pool.envs[2].paused is False

                obs, _, _, _, _ = await s0.step(7)
                assert obs == {"total": 12}
                assert srv._pool.envs[0].paused is False
                assert (await root.health())["paused_envs"] == 0

        async with EnvServer(
            ShellEnv,
            num_envs=1,
            sandbox=_TaskReplaceSandbox(),
        ) as srv:
            async with srv.client() as c:
                await c.reset(options={"task": "a"})
                await c.pause()
                assert (await c.health())["paused_envs"] == 1
                await c.reset(options={"task": "b"})
                assert srv._pool.envs[0].paused is False
                assert (await c.health())["paused_envs"] == 0

        # 5. NF4: EnvServer(functools.partial(...)) exposes methods and static_spec before reset().
        async with EnvServer(
            functools.partial(_PartialSpecEnv, scale=3),
            num_envs=2,
        ) as srv:
            async with srv.client() as root:
                assert "custom_scale" in root.methods
                assert root.spec == {"kind": "partial_spec"}
                await root[0].reset()
                assert await root[0].custom_scale(4) == 12

    asyncio.run(_run())


class _FailingStateBatchedEnv(VectorEnv):
    """Batched env whose get_state() fails so fork rollback behavior can be verified."""

    def __init__(self, num_envs: int = 2) -> None:
        self.num_envs = int(num_envs)
        self.closed = False

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
        env_ids: Any = None,
    ) -> tuple[list[int], dict[str, Any]]:
        del seed, options, env_ids
        return [0] * self.num_envs, {}

    def step(
        self, action: Any
    ) -> tuple[list[Any], list[float], list[bool], list[bool], dict[str, Any]]:
        del action
        return (
            [1] * self.num_envs,
            [0.0] * self.num_envs,
            [False] * self.num_envs,
            [False] * self.num_envs,
            {},
        )

    def get_state(self) -> bytes:
        raise RuntimeError("get_state boom")

    def load_state(self, state: bytes) -> None:
        del state

    def close(self) -> None:
        self.closed = True


class _KwargResetAndIsStartEnv(Env):
    """Env with both an is_start attribute and a distinct reset(..., is_start=...) kwarg."""

    def __init__(self) -> None:
        self.is_start = False

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
        is_start: Any = "unset",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        del seed, options
        attr_val = self.is_start
        self.is_start = False
        return {"attr_is_start": attr_val, "kwarg_is_start": is_start}, {}

    def step(
        self, action: Any
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        return {"a": action}, 0.0, False, False, {}


class _SlowStartupCloseMarkerEnv(VectorEnv):
    """Batched env sleeping during __init__ and writing a close marker on close()."""

    def __init__(self, num_envs: int = 1, cfg: Any = None) -> None:
        self.num_envs = int(num_envs)
        started_path = Path(cfg["started_path"])
        self._closed_path = Path(cfg["closed_path"])
        started_path.write_text("started\n", encoding="utf-8")
        time.sleep(0.6)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        del seed, options
        return [0] * self.num_envs, {}

    def step(self, action: Any):
        del action
        return [0] * self.num_envs, [0.0], [False], [False], {}

    def close(self) -> None:
        self._closed_path.write_text("closed\n", encoding="utf-8")


def test_clean_review_f1_to_f11_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify F1-F11 root-cause fixes across fork, client, cluster, pause, yaml, venv, installer, ProcessEnv, and registry."""
    import signal
    import subprocess

    from aiohttp import web

    from rlinf.envs.install import EnvInstaller
    from rlinf.envs.manifest import ResourceSpec
    from rlinf.envs.process import OffloadMode, ProcessConfig, ProcessEnv
    from rlinf.envs.process.worker import _ProcessWorker
    from rlinf.envs.sandbox import (
        ExecResult,
        IsolationLevel,
        Sandbox,
    )
    from rlinf.envs.shell import ShellEnv
    from rlinf.envs.wrappers.insert_delay import InsertDelay
    from rlinf.scheduler.connection.http import TransportError

    # F5: EnvServer.from_yaml() rejects non-divisible total_num_envs instead of silently truncating/inflating.
    bad_batched_yaml = tmp_path / "bad_batched.yaml"
    bad_batched_yaml.write_text(
        "env:\n  train:\n    env_type: simple\n    total_num_envs: 6\n"
        "rollout:\n  pipeline_stage_num: 4\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be a positive multiple"):
        EnvServer.from_yaml(bad_batched_yaml, split="train")

    bad_single_yaml = tmp_path / "bad_single.yaml"
    bad_single_yaml.write_text(
        "env:\n  train:\n    env_type: shell\n    total_num_envs: 1\n"
        "rollout:\n  pipeline_stage_num: 2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="rollout.pipeline_stage_num"):
        EnvServer.from_yaml(bad_single_yaml, split="train")

    # F8: cluster != None defers host-binary Sandbox.probe() to worker nodes while cluster=None fails fast.
    probe_calls = {"count": 0}

    class _UnavailableWorkerOnlySandbox(Sandbox):
        name = "unit_worker_only_unavail"

        @classmethod
        def probe(cls) -> SandboxCapabilities:
            probe_calls["count"] += 1
            return SandboxCapabilities(
                isolation=IsolationLevel.OS,
                available=False,
                reason="worker-only binary missing on head node",
            )

        async def start(self, manifest=None, spec=None):
            del manifest, spec
            return self

        async def exec(self, command, *, timeout_s=None, cwd=None, env=None):
            del command, timeout_s, cwd, env
            raise NotImplementedError

        async def health(self) -> bool:
            return True

        async def close(self) -> None:
            return None

    class _FakeCluster:
        num_nodes = 2

    SandboxRegistry.register("unit_worker_only_unavail", _UnavailableWorkerOnlySandbox)
    try:
        worker_manifest = EnvManifest(
            name="unit_worker_only_env",
            sandbox="unit_worker_only_unavail",
            loader=ShellEnv,
        )
        cluster_srv = EnvServer.from_manifest(worker_manifest, cluster=_FakeCluster())
        assert probe_calls["count"] == 0
        assert isinstance(
            cluster_srv._sandbox_blueprints["default"], _UnavailableWorkerOnlySandbox
        )
        with pytest.raises(RuntimeError, match="worker-only binary missing"):
            EnvServer.from_manifest(worker_manifest)
        assert probe_calls["count"] == 1
    finally:
        SandboxRegistry.unregister("unit_worker_only_unavail")

    # F10: EnvRegistry.from_raw_manifest() inherits all omitted fields and merges env_vars.
    base_manifest = EnvManifest(
        name="unit_full_inherit_env",
        batched=True,
        sandbox="local",
        loader=ShellEnv,
        physical=True,
        image="python:3.11-slim",
        deps=("numpy",),
        env_vars={"A": "1", "B": "2"},
        network=True,
        resources=ResourceSpec(cpu=4.0, memory_mb=8192),
        python="/opt/base/bin/python",
        verify_import="math",
    )
    EnvRegistry.register(base_manifest, override=True)
    try:
        merged = EnvRegistry.from_raw_manifest(
            {
                "name": "unit_full_inherit_env",
                "deps": ["pyyaml"],
                "env_vars": {"B": "9", "C": "3"},
            }
        )
        assert merged.batched is True
        assert merged.sandbox == "local"
        assert merged.loader is ShellEnv
        assert merged.physical is True
        assert merged.image == "python:3.11-slim"
        assert merged.deps == ("pyyaml",)
        assert merged.env_vars == {"A": "1", "B": "9", "C": "3"}
        assert merged.network is True
        assert merged.resources.cpu == 4.0 and merged.resources.memory_mb == 8192
        assert merged.python == "/opt/base/bin/python"
        assert merged.verify_import == "math"
    finally:
        EnvRegistry.unregister("unit_full_inherit_env")

    # F9: ProcessEnv implements is_start property and never strips child reset(..., is_start=...) kwargs.
    with ProcessEnv(_KwargResetAndIsStartEnv) as proc_env:
        obs_kw, _ = proc_env.reset(is_start="from_user_kwarg")
        assert obs_kw == {"attr_is_start": False, "kwarg_is_start": "from_user_kwarg"}

        proc_env.is_start = True
        assert proc_env.is_start is True
        obs_prop, _ = proc_env.reset()
        assert proc_env.is_start is False
        assert obs_prop == {"attr_is_start": True, "kwarg_is_start": "unset"}

        wrapped = InsertDelay(proc_env, {"type": "constant", "delay": 0.001})
        wrapped.is_start = True
        assert proc_env.is_start is True
        obs_wrapped, _ = wrapped.reset()
        assert obs_wrapped == {"attr_is_start": True, "kwarg_is_start": "unset"}

    # F11: _ProcessPool._invoke_parallel dumps hung child tracebacks on send() TimeoutError.
    dump_calls: list[tuple[str, str]] = []
    orig_dump = _ProcessWorker.dump_hung_child_tracebacks

    def _spy_dump(proc, *, label, action, timeout_s):
        dump_calls.append((label, action))
        return orig_dump(proc, label=label, action=action, timeout_s=timeout_s)

    monkeypatch.setattr(_ProcessWorker, "dump_hung_child_tracebacks", _spy_dump)
    with BatchVectorEnv(
        [CounterEnv],
        process=ProcessConfig(rpc_timeout_s=30.0),
    ) as batch_env:

        def _timeout_send(*args, **kwargs):
            del args, kwargs
            raise TimeoutError("simulated send timeout")

        monkeypatch.setattr(batch_env._pool._conns[0], "send", _timeout_send)
        with pytest.raises(TimeoutError, match="timed out sending reset"):
            batch_env.reset()
    assert any("sending reset()" in action for _, action in dump_calls)

    # F6: IsolatedVenvProcess cancels server.start() on SIGTERM and runs server.close().
    started_marker = tmp_path / "iso_started.txt"
    closed_marker = tmp_path / "iso_closed.txt"
    spec_path = tmp_path / "iso_cancel_spec.json"
    ready_path = tmp_path / "iso_cancel_ready.json"
    srv_for_spec = EnvServer(
        _SlowStartupCloseMarkerEnv,
        batched=True,
        num_envs=[1, 1],
        env_cfg={
            "started_path": str(started_marker),
            "closed_path": str(closed_marker),
        },
        dir=tmp_path,
    )
    srv_for_spec.write_launch_spec(spec_path, ready_path=ready_path)
    sub_env = dict(os.environ)
    sub_env["PYTHONPATH"] = f"{REPO_ROOT}:{REPO_ROOT / 'tests' / 'unit_tests'}"
    iso_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "rlinf.envs.serving.process",
            "--spec-file",
            str(spec_path),
        ],
        env=sub_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not started_marker.exists() and time.monotonic() < deadline:
            assert iso_proc.poll() is None, (
                f"Subprocess exited early: {iso_proc.stderr.read().decode() if iso_proc.stderr else ''}"
            )
            time.sleep(0.02)
        assert started_marker.exists()
        iso_proc.send_signal(signal.SIGTERM)
        rc = iso_proc.wait(timeout=10.0)
        assert rc == 0
        assert closed_marker.exists()
    finally:
        if iso_proc.poll() is None:
            iso_proc.kill()
            iso_proc.wait(timeout=5.0)

    async def _run_async() -> None:
        # F1a: Forking while parent is still inside slow __init__ returns HTTP 409 instead of b_env=None.
        init_entered = threading.Event()
        init_release = threading.Event()

        class _SlowInitForkEnv(Env):
            def __init__(self) -> None:
                init_entered.set()
                init_release.wait(timeout=5.0)

            def reset(self, *, seed=None, options=None):
                del seed, options
                return {"ok": True}, {}

            def step(self, action):
                return {"a": action}, 0.0, False, False, {}

        async with EnvServer(_SlowInitForkEnv, num_envs=2) as srv:
            async with srv.client() as root:
                s0 = root[0]
                reset_task = asyncio.create_task(s0.reset())
                assert await asyncio.to_thread(init_entered.wait, 5.0)
                try:
                    with pytest.raises(RPCError) as fork_exc:
                        await s0.fork(1)
                    assert fork_exc.value.status == 409
                finally:
                    init_release.set()
                await reset_task

        # F1b: Heterogeneous num_envs=[2, 4] rejects fork when no matching-size free slot exists.
        async with EnvServer(
            _LegacyGymBatchedSim, batched=True, num_envs=[2, 4]
        ) as srv:
            async with srv.client() as root:
                await root[0].reset()
                with pytest.raises(RPCError) as het_exc:
                    await root[0].fork(1)
                assert het_exc.value.status == 409

        # F1c: Failed get_state() during fork rollback preserves pre-existing warm env on idle slot.
        async with EnvServer(
            _FailingStateBatchedEnv, batched=True, num_envs=[2, 2]
        ) as srv:
            warm_slot1_env = srv._pool.envs[1].env
            assert warm_slot1_env is not None
            async with srv.client() as root:
                await root[0].reset()
                with pytest.raises(RPCError, match="get_state boom"):
                    await root[0].fork(1)
            assert srv._pool.envs[1].env is warm_slot1_env
            assert warm_slot1_env.closed is False

        # F2: Failed managed connect() closes the client (no zombie reconnect), and unconnected close_env() succeeds.
        bad_client = EnvClient.launch(_LegacyGymBatchedSim, batched=True, num_envs=2)
        with pytest.raises(ValueError, match="Expected environment 'wrong_name'"):
            await bad_client.connect(expected_env_name="wrong_name")
        with pytest.raises(RuntimeError, match="EnvClient has been closed"):
            await bad_client.connect()

        unconnected = EnvClient.launch(_LegacyGymBatchedSim, batched=True, num_envs=2)
        await unconnected.close_env()
        assert unconnected._closed is True

        # F3: EnvClient.stop() handles non-JSON 502 via TransportError, and connect() rejects degraded /health.
        app = web.Application()

        async def _degraded_health(_req):
            return web.json_response(
                {
                    "status": "degraded",
                    "unreachable_shards": ["http://127.0.0.1:9"],
                    "env_name": "demo",
                    "envs": [],
                }
            )

        async def _plain_502_stop(_req):
            return web.Response(status=502, text="Bad Gateway")

        app.router.add_get("/health", _degraded_health)
        app.router.add_post("/stop", _plain_502_stop)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        mock_url = f"http://127.0.0.1:{port}"
        try:
            c_stop = EnvClient(mock_url)
            try:
                with pytest.raises(TransportError):
                    await c_stop.stop()
            finally:
                await c_stop.close()
            c_deg = EnvClient(mock_url)
            try:
                with pytest.raises(RPCError) as deg_exc:
                    await c_deg.connect()
                assert deg_exc.value.status == 503
            finally:
                await c_deg.close()
        finally:
            await runner.cleanup()

        # F4: ProcessSandbox(offload="none") without offload hook stays paused_envs=0 after pause().
        async with EnvServer(
            _LegacyGymBatchedSim,
            batched=True,
            num_envs=2,
            sandbox=ProcessSandbox(offload=OffloadMode.NONE),
        ) as srv:
            async with srv.client() as c:
                await c.reset()
                await c.pause()
                assert srv._pool.envs[0].paused is False
                assert (await c.health())["paused_envs"] == 0

        # F7: EnvInstaller.verify() checks host venv verify_import outside restricted LocalWorkspaceSandbox.
        inst_dir = tmp_path / "f7_env_dir"
        venv_bin = inst_dir / "envs" / "host_verify_env" / "bin"
        venv_bin.mkdir(parents=True)
        (venv_bin / "python").symlink_to(sys.executable)
        exec_commands: list[Any] = []

        class _StrictWorkspaceSandbox(LocalSandbox):
            name = "strict_workspace_test"

            async def exec(self, command, *, timeout_s=None, cwd=None, env=None):
                del timeout_s, cwd, env
                exec_commands.append(command)
                if str(inst_dir) in str(command):
                    return ExecResult(
                        exit_code=1, stdout="", stderr="blocked host env_dir"
                    )
                return ExecResult(exit_code=0, stdout="rlinf-env-ok\n", stderr="")

        installer = EnvInstaller(env_dir=inst_dir)
        rep = await installer.verify(
            "host_verify_env",
            sandbox=_StrictWorkspaceSandbox(),
            manifest=EnvManifest(
                name="host_verify_env",
                loader=ShellEnv,
                verify_import="math",
            ),
        )
        assert rep.passed is True, rep.detail
        assert exec_commands == ["echo rlinf-env-ok"]

    asyncio.run(_run_async())


class _EvalBatchedLeaseEnv(VectorEnv):
    """Batched env implementing evaluate() and chunk_step() to verify allocation activation and snapshots."""

    def __init__(self, num_envs: int = 2) -> None:
        self.num_envs = int(num_envs)
        self.offloaded = False

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        del seed, options
        self.offloaded = False
        return [0] * self.num_envs, {}

    def step(self, action: Any):
        del action
        self.offloaded = False
        return (
            [1] * self.num_envs,
            [0.0] * self.num_envs,
            [False] * self.num_envs,
            [False] * self.num_envs,
            {},
        )

    def evaluate(self, sample: dict[str, Any] | None = None) -> EvalResult:
        del sample
        return EvalResult(reward=1.0, success=True)

    def offload(self) -> None:
        self.offloaded = True

    def onload(self) -> None:
        self.offloaded = False


def test_round2_design_fixes_leases_torchfree_device_pause_registry_and_snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify R2-F1..R2-F5: indexed auto-allocate release, torch-free device hint, unified pause, plugin registry, and snapshot safety."""
    from rlinf.envs import ActionContext
    from rlinf.envs.install import EnvInstaller
    from rlinf.envs.sandbox import ContainerSandbox
    from rlinf.envs.shell import ShellEnv

    # R2-F4: Installing an out-of-tree plugin with a sandbox override persists it cleanly as single source of truth.
    @register_env("unit_r2_plugin_env", sandbox="nono", override=True)
    class _PluginNonoEnv(ShellEnv):
        pass

    inst_dir = tmp_path / "r2_plugin_install"
    installer = EnvInstaller(env_dir=inst_dir)
    try:
        plan = installer.resolve_plan("unit_r2_plugin_env", sandbox=LocalSandbox())
        assert plan.manifest.sandbox == "local"
        record, rep = installer.install(plan, verify=True)
        assert rep is not None and rep.passed
        assert record.sandbox == "local"
        assert record.manifest["sandbox"] == "local"

        resolved = EnvRegistry.get("unit_r2_plugin_env", env_dir=inst_dir)
        assert resolved.sandbox == "local"
        assert resolved.loader is _PluginNonoEnv

        plan2 = installer.resolve_plan("unit_r2_plugin_env")
        assert plan2.sandbox_name == "local"
        assert plan2.manifest.sandbox == "local"
    finally:
        EnvRegistry.unregister("unit_r2_plugin_env")

    # R2-F3d: Paused ContainerSandbox is never recyclable or reported healthy for warm standby.
    csb = ContainerSandbox(image="python:3.11-slim")
    csb._alive = True
    csb.container_id = "fake-cid"
    csb._cli = "docker"
    assert csb.is_recyclable() is True
    csb._paused = True
    assert csb.is_recyclable() is False

    async def _run_async() -> None:
        assert await csb.health() is False

        # R2-F1: evaluate() on a bound initialized slot activates _allocation and releases on close().
        async with EnvServer(
            _EvalBatchedLeaseEnv, batched=True, num_envs=[2, 2]
        ) as srv:
            async with EnvClient(srv.url, env_index=0) as c1:
                ev = await c1.evaluate()
                assert ev.success is True
                assert c1._allocation is not None
            assert len(srv._pool.allocations) == 0
            async with EnvClient(srv.url, env_index=0) as c2:
                obs, _ = await c2.reset()
                assert obs == [0, 0]

        # R2-F2 / R3-F2: Torch-free process ignores inherited GPU device hint on BOTH server and client.
        import rlinf.scheduler.connection.http as _http_mod

        monkeypatch.setattr(_http_mod, "_torch", None)
        async with EnvServer(CounterEnv, num_envs=1, device="cuda:0") as srv:
            async with srv.client(transport="http-json") as c:
                health = await c.health()
                assert health["meta"]["device"] is None
                obs, _ = await c.reset(seed=3)
                assert obs == {"pos": 3}
            async with EnvClient(
                srv.url, device="cuda:0", transport="http-json"
            ) as c_direct:
                obs2, _ = await c_direct.reset(seed=7)
                assert obs2 == {"pos": 7}
        monkeypatch.undo()

        # R2-F3a/b/c: Non-pausable envs stay paused_envs=0; outer wrappers run on ProcessSandbox pause/resume;
        #             reset()/step() clears paused_envs on custom-offload envs.
        async with EnvServer(CounterEnv, num_envs=1) as srv:
            async with srv.client() as c:
                await c.reset()
                await c.pause()
                assert (await c.health())["paused_envs"] == 0

        wrapper_events: list[str] = []

        class _OffloadHookWrapper:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def reset(self, *args: Any, **kwargs: Any) -> Any:
                return self._inner.reset(*args, **kwargs)

            def step(self, action: Any) -> Any:
                return self._inner.step(action)

            def offload(self) -> None:
                wrapper_events.append("offload")
                self._inner.offload()

            def onload(self) -> None:
                wrapper_events.append("onload")
                self._inner.onload()

            def close(self) -> None:
                self._inner.close()

        async with EnvServer(
            _StatefulRespawnEnv,
            num_envs=1,
            sandbox=ProcessSandbox(offload="process_respawn"),
            wrappers=[_OffloadHookWrapper],
        ) as srv:
            async with srv.client() as c:
                await c.reset(seed=2)
                await c.pause()
                assert (await c.health())["paused_envs"] == 1
                await c.resume()
                assert (await c.health())["paused_envs"] == 0
        assert wrapper_events == ["offload", "onload"]

        async with EnvServer(_EvalBatchedLeaseEnv, batched=True, num_envs=2) as srv:
            async with srv.client() as c:
                await c.reset()
                await c.pause()
                assert (await c.health())["paused_envs"] == 1
                await c.step([0, 0])
                assert (await c.health())["paused_envs"] == 0
                await c.pause()
                assert (await c.health())["paused_envs"] == 1
                await c.reset()
                assert (await c.health())["paused_envs"] == 0

        # R2-F5: Non-integer env_index returns HTTP 400 (not 500), and chunk_step uses a slot snapshot
        #        so concurrent /close_env during prepare_actions cannot crash with NoneType.
        prep_entered = asyncio.Event()
        prep_release = asyncio.Event()

        class _SlowPrepareChunkEnv(VectorEnv):
            def __init__(self, num_envs: int = 1) -> None:
                self.num_envs = int(num_envs)

            def reset(self, *, seed=None, options=None):
                del seed, options
                return [0], {}

            def step(self, action):
                return [action], [0.0], [False], [False], {}

            async def prepare_actions(self, raw_actions, ctx):
                del ctx
                prep_entered.set()
                await prep_release.wait()
                return raw_actions

            def chunk_step(self, actions):
                return {"chunk": actions}

        async with EnvServer(_SlowPrepareChunkEnv, batched=True, num_envs=1) as srv:
            with pytest.raises(RPCError) as bad_idx_exc:
                await srv._handle_step(
                    {"client_id": "l1", "env_index": "abc", "action": 1}
                )
            assert bad_idx_exc.value.status == 400

            async with srv.client() as root:
                c0 = root[0]
                await c0.reset()
                ctx = ActionContext(
                    model_type="openpi", num_action_chunks=1, action_dim=1
                )
                chunk_task = asyncio.create_task(
                    c0.chunk_step([[0.0]], action_context=ctx)
                )
                await asyncio.wait_for(prep_entered.wait(), timeout=5.0)
                close_task = asyncio.create_task(
                    srv._handle_close_env({"client_id": c0.client_id, "env_index": 0})
                )
                await asyncio.sleep(0.05)
                prep_release.set()
                with pytest.raises(RPCError) as chunk_close_err:
                    await chunk_task
                assert chunk_close_err.value.status == 409
                await close_task

        # R3-F1: Concurrent cancel_group during fork() does not leak branch instances or over-count cancelled allocations.
        fork_entered = asyncio.Event()
        fork_release = asyncio.Event()

        class _SlowForkStateEnv(Env):
            def __init__(self) -> None:
                self.pos = 0

            def reset(self, *, seed=None, options=None):
                del options
                self.pos = int(seed or 0)
                return {"pos": self.pos}, {}

            def step(self, action):
                self.pos += int(action)
                return {"pos": self.pos}, 0.0, False, False, {}

            async def get_state(self) -> dict[str, int]:
                fork_entered.set()
                await fork_release.wait()
                return {"pos": self.pos}

            async def load_state(self, state: dict[str, int]) -> None:
                self.pos = int(state["pos"])

        async with EnvServer(_SlowForkStateEnv, num_envs=3) as srv:
            async with srv.client() as c_parent, srv.client() as c_admin:
                await c_parent.reset(seed=5, group_id="g-r3-fork")
                fork_task = asyncio.create_task(c_parent.fork(2))
                await asyncio.wait_for(fork_entered.wait(), timeout=5.0)
                cancelled_count = await c_admin.cancel_group("g-r3-fork")
                assert cancelled_count == 3
                fork_release.set()
                with pytest.raises(RPCError) as fork_exc:
                    await fork_task
                assert fork_exc.value.status == 409
                assert all(e.is_free and not e.is_busy for e in srv._pool.envs)
                # All 3 slots remain immediately claimable after cancelled fork.
                clients = [srv.client() for _ in range(3)]
                try:
                    for idx, cli in enumerate(clients):
                        await cli.connect()
                        obs_i, _ = await cli.reset(seed=idx)
                        assert obs_i == {"pos": idx}
                finally:
                    for cli in clients:
                        await cli.close()

        # R3-F3: EnvServer.serve_forever() cancels an in-progress start() on stop_event and always closes.
        start_entered = asyncio.Event()
        closed_called = False
        srv_cancel = EnvServer(CounterEnv, num_envs=1)

        async def _slow_start() -> EnvServer[Any]:
            start_entered.set()
            await asyncio.sleep(60.0)
            return srv_cancel

        orig_close = srv_cancel.close

        async def _tracking_close() -> None:
            nonlocal closed_called
            closed_called = True
            await orig_close()

        monkeypatch.setattr(srv_cancel, "start", _slow_start)
        monkeypatch.setattr(srv_cancel, "close", _tracking_close)
        stop_evt = asyncio.Event()
        ready_called = False

        def _mark_ready(_srv: Any) -> None:
            nonlocal ready_called
            ready_called = True

        serve_task = asyncio.create_task(
            srv_cancel.serve_forever(on_ready=_mark_ready, stop_event=stop_evt)
        )
        await asyncio.wait_for(start_entered.wait(), timeout=5.0)
        stop_evt.set()
        await asyncio.wait_for(serve_task, timeout=5.0)
        assert ready_called is False
        assert closed_called is True

        # R4-F1: Pre-reset ops on an initialized bound env allocate cleanly, keep ownership
        # across failed ops, and release on close() so subsequent clients can claim it.
        class _BatchedNoEvalEnv(VectorEnv):
            def __init__(self, num_envs: int = 2) -> None:
                self.num_envs = int(num_envs)

            def reset(self, *, seed=None, options=None):
                del options
                val = int(seed or 0)
                return [val] * self.num_envs, {}

            def step(self, action):
                return (
                    [action] * self.num_envs,
                    [0.0] * self.num_envs,
                    [False] * self.num_envs,
                    [False] * self.num_envs,
                    {},
                )

        async with EnvServer(_BatchedNoEvalEnv, batched=True, num_envs=[2]) as srv:
            async with EnvClient(srv.url, env_index=0) as c_fail:
                with pytest.raises(RPCError) as eval_err:
                    await c_fail.evaluate()
                assert eval_err.value.status == 400
                assert c_fail._allocation is not None
                assert len(srv._pool.allocations) == 1

                with pytest.raises(RPCError) as fork_err:
                    await c_fail.fork(1)
                assert fork_err.value.status == 409
                assert c_fail._allocation is not None
                assert len(srv._pool.allocations) == 1

            assert len(srv._pool.allocations) == 0
            assert srv._pool.envs[0].is_free is True

            async with EnvClient(srv.url, env_index=0) as c_next:
                obs_ok, _ = await c_next.reset(seed=2)
                assert obs_ok == [2, 2]

        # R4-F2: External task cancellation of serve_forever() during start() cancels child tasks with no unhandled exceptions.
        loop_exceptions: list[dict[str, Any]] = []
        loop = asyncio.get_running_loop()
        prev_handler = loop.get_exception_handler()
        loop.set_exception_handler(lambda _loop, ctx: loop_exceptions.append(ctx))
        try:
            ext_start_entered = asyncio.Event()
            srv_ext = EnvServer(CounterEnv, num_envs=1)

            async def _slow_start_impl() -> None:
                ext_start_entered.set()
                await asyncio.sleep(60.0)

            monkeypatch.setattr(srv_ext, "_start_impl", _slow_start_impl)
            ext_task = asyncio.create_task(srv_ext.serve_forever())
            await asyncio.wait_for(ext_start_entered.wait(), timeout=5.0)
            ext_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await ext_task
            await asyncio.sleep(0)
            assert loop_exceptions == []
        finally:
            loop.set_exception_handler(prev_handler)

        # R4-F3: EnvRegistry.from_raw_manifest() loads RLINF_EXT_MODULE plugins before inheriting base fields.
        ext_mod_dir = tmp_path / "r4_ext_pkg"
        ext_mod_dir.mkdir()
        (ext_mod_dir / "r4_ext_plugin.py").write_text(
            "from rlinf.envs import Env, register_env\n"
            "@register_env('unit_r4_ext_sim')\n"
            "class UnitR4ExtSim(Env):\n"
            "    def reset(self, *, seed=None, options=None):\n"
            "        return {'ok': True}, {}\n"
            "    def step(self, action):\n"
            "        return {'a': action}, 0.0, False, False, {}\n",
            encoding="utf-8",
        )
        monkeypatch.syspath_prepend(str(ext_mod_dir))
        monkeypatch.setenv("RLINF_EXT_MODULE", "r4_ext_plugin")
        try:
            inherited = EnvRegistry.from_raw_manifest(
                {"name": "unit_r4_ext_sim", "sandbox": "local"}
            )
            assert inherited.loader is not None
            assert inherited.sandbox == "local"
        finally:
            EnvRegistry.unregister("unit_r4_ext_sim")
            sys.modules.pop("r4_ext_plugin", None)

    asyncio.run(_run_async())

    # Review F1: IsolatedVenvProcess reaps grandchildren via process-group kill
    # and terminates managed isolated servers on parent SIGKILL without affecting
    # standalone rlinf env serve specs (parent_pid=None).
    import contextlib
    import signal

    from rlinf.envs.serving.process import IsolatedVenvProcess

    standalone_spec = tmp_path / "standalone_spec.json"
    EnvServer(CounterEnv, num_envs=1).write_launch_spec(standalone_spec)
    assert json.loads(standalone_spec.read_text(encoding="utf-8"))["parent_pid"] is None

    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        if sys.platform == "linux":
            try:
                stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
                state = stat.rsplit(")", 1)[1].strip().split()[0]
                if state in {"Z", "X"}:
                    return False
            except OSError:
                return False
        return True

    # 1. Forced terminate_sync() reaps non-daemon grandchildren in the isolated process group.
    gc_pid_file = tmp_path / "grandchild.pid"
    child_script = tmp_path / "ignore_term_with_grandchild.py"
    child_script.write_text(
        "import pathlib, signal, subprocess, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"pathlib.Path({str(gc_pid_file)!r}).write_text(str(gc.pid), encoding='utf-8')\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    proc_owner = IsolatedVenvProcess()
    proc_owner.proc = subprocess.Popen(
        [sys.executable, str(child_script)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    grandchild_pid: int | None = None
    try:
        deadline = time.monotonic() + 5.0
        while not gc_pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert gc_pid_file.exists()
        grandchild_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
        child_pid = proc_owner.proc.pid
        assert _pid_alive(child_pid) and _pid_alive(grandchild_pid)
        proc_owner.terminate_sync()
        deadline = time.monotonic() + 2.0
        while _pid_alive(grandchild_pid) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not _pid_alive(child_pid)
        assert not _pid_alive(grandchild_pid)
    finally:
        proc_owner.terminate_sync()
        if grandchild_pid is not None and _pid_alive(grandchild_pid):
            with contextlib.suppress(OSError):
                os.kill(grandchild_pid, signal.SIGKILL)

    # 2. On Linux, SIGKILL of the parent tears down the managed isolated EnvServer via PR_SET_PDEATHSIG.
    if sys.platform == "linux":
        import shlex

        from rlinf.scheduler.connection.http import SyncHTTPClient

        wrapper_py = tmp_path / "alt_python.sh"
        wrapper_py.write_text(
            f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n',
            encoding="utf-8",
        )
        wrapper_py.chmod(0o755)

        parent_info_file = tmp_path / "pdeath_parent_info.json"
        parent_script = tmp_path / "pdeath_parent.py"
        parent_script.write_text(
            "import asyncio, json, pathlib\n"
            "from rlinf.envs.sandbox import LocalSandbox\n"
            "from rlinf.envs.serving.server import EnvServer\n"
            "from rlinf.envs.shell import ShellEnv\n"
            "async def main():\n"
            f"    srv = EnvServer(ShellEnv, num_envs=1, sandbox=LocalSandbox(), python={str(wrapper_py)!r})\n"
            "    await srv.start()\n"
            "    assert srv._isolated_proc is not None and srv._isolated_proc.proc is not None\n"
            f"    pathlib.Path({str(parent_info_file)!r}).write_text(\n"
            "        json.dumps({'child_pid': srv._isolated_proc.proc.pid, 'url': srv.url}),\n"
            "        encoding='utf-8',\n"
            "    )\n"
            "    await asyncio.sleep(60)\n"
            "asyncio.run(main())\n",
            encoding="utf-8",
        )
        parent_env = dict(os.environ)
        parent_env["PYTHONPATH"] = f"{REPO_ROOT}:{REPO_ROOT / 'tests' / 'unit_tests'}"
        parent_proc = subprocess.Popen(
            [sys.executable, str(parent_script)],
            env=parent_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        iso_child_pid: int | None = None
        try:
            deadline = time.monotonic() + 15.0
            while not parent_info_file.exists() and time.monotonic() < deadline:
                assert parent_proc.poll() is None, (
                    parent_proc.stderr.read().decode("utf-8", errors="replace")
                    if parent_proc.stderr is not None
                    else ""
                )
                time.sleep(0.05)
            assert parent_info_file.exists()
            info = json.loads(parent_info_file.read_text(encoding="utf-8"))
            iso_child_pid = int(info["child_pid"])
            assert _pid_alive(iso_child_pid)
            with SyncHTTPClient(
                info["url"], transport="http-json", timeout_s=5.0
            ) as health_client:
                health_payload = health_client.get("/health")
                assert health_payload["status"] == "ok"

            os.kill(parent_proc.pid, signal.SIGKILL)
            parent_proc.wait(timeout=5.0)

            deadline = time.monotonic() + 10.0
            while _pid_alive(iso_child_pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not _pid_alive(iso_child_pid)
        finally:
            if parent_proc.poll() is None:
                parent_proc.kill()
                parent_proc.wait(timeout=5.0)
            if iso_child_pid is not None and _pid_alive(iso_child_pid):
                with contextlib.suppress(OSError):
                    os.killpg(iso_child_pid, signal.SIGKILL)


class _PhysicalProcessHookEnv(Env):
    """Simulated physical env inside ProcessSandbox logging lifecycle hooks to a file."""

    physical = True

    def __init__(self, cfg: Any = None) -> None:
        self._log_path = Path(str(cfg["log_path"]))

    def _record(self, tag: str) -> None:
        with self._log_path.open("a", encoding="utf-8") as fp:
            fp.write(f"{os.getpid()}:{tag}\n")

    def reset(self, *, seed: int | None = None, options: Any = None):
        del seed, options
        return {"pid": os.getpid()}, {}

    def step(self, action: Any):
        sleep_s = float(action)
        if sleep_s > 0:
            time.sleep(sleep_s)
        return {"pid": os.getpid()}, 0.0, False, False, {}

    def close(self) -> None:
        self._record("close")


class _HelperSpawningEnv(Env):
    """Child env spawning a native helper subprocess during reset() for process-group kill tests."""

    def __init__(self, helper_pid_file: str) -> None:
        self._helper_pid_file = Path(helper_pid_file)
        self._helper: subprocess.Popen[bytes] | None = None

    def reset(self, *, seed: int | None = None, options: Any = None):
        del seed, options
        if self._helper is None:
            self._helper = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(60)"]
            )
            self._helper_pid_file.write_text(str(self._helper.pid), encoding="utf-8")
        return {"pid": os.getpid()}, {}

    def step(self, action: Any):
        time.sleep(float(action))
        return {"ok": True}, 0.0, False, False, {}


class _PointReachDefaultChunkEnv(VectorEnv):
    """Minimal VectorEnv without custom chunk_step(), matching extending/new_env.rst."""

    def __init__(self, num_envs: int = 4) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device("cpu")
        self.pos = torch.zeros(self.num_envs, 2)

    def reset(
        self, *, seed: int | None = None, options: Any = None, env_ids: Any = None
    ):
        del seed, options, env_ids
        self.pos.zero_()
        return {"states": self.pos.clone()}, {}

    def step(self, actions: Any):
        act = torch.as_tensor(actions, dtype=torch.float32)
        assert act.shape == (self.num_envs, 2)
        self.pos = self.pos + 0.1 * act
        reward = -torch.linalg.norm(self.pos, dim=-1)
        terminated = torch.zeros(self.num_envs, dtype=torch.bool)
        truncated = torch.zeros(self.num_envs, dtype=torch.bool)
        return {"states": self.pos.clone()}, reward, terminated, truncated, {}


def test_review_f1_to_f8_physical_teardown_reset_lease_struct_pgid_container_chunk_and_ttl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify F1-F8: fail-closed physical teardown, initial reset allocation tracking, struct process inherit, ProcessEnv pgid kill, container name safety, default VectorEnv.chunk_step, and CLI/YAML idle_timeout_s."""
    import argparse
    import contextlib
    import signal

    from omegaconf import OmegaConf

    from rlinf.cli.env import EnvCLI
    from rlinf.envs.layout import EnvAssignment
    from rlinf.envs.process import ProcessEnv
    from rlinf.envs.sandbox import ContainerSandbox, SandboxSpec
    from rlinf.workers.env.env_worker import EnvWorker

    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        if sys.platform == "linux":
            try:
                stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
                if stat.rsplit(")", 1)[1].strip().split()[0] in {"Z", "X"}:
                    return False
            except OSError:
                return False
        return True

    # F3: Inheriting top-level env.process into a structured DictConfig split does not raise ConfigKeyError.
    struct_cfg = OmegaConf.create(
        {
            "env": {
                "process": {"num_threads": 2},
                "train": {"env_type": "shell", "total_num_envs": 1},
            }
        }
    )
    OmegaConf.set_struct(struct_cfg, True)
    fake_worker = object.__new__(EnvWorker)
    fake_worker.cfg = struct_cfg
    fake_worker.stage_num = 1
    fake_worker._rank = 0
    fake_worker._worker_info = None
    captured_env_cfg: list[Any] = []

    def _fake_launch(env_type: str, **kwargs: Any) -> Any:
        captured_env_cfg.append(kwargs["env_cfg"])
        raise RuntimeError("stop-after-capture")

    monkeypatch.setattr(EnvClient, "launch", staticmethod(_fake_launch))
    with pytest.raises(RuntimeError, match="stop-after-capture"):
        fake_worker._launch_local_env(
            assignment=EnvAssignment(
                name=None, cfg=struct_cfg.env.train, rank=0, world_size=1
            ),
            num_envs_per_stage=1,
            insert_delay=False,
            split="train",
            compression="none",
            worker_device=None,
            cleanup_stack=contextlib.ExitStack(),
        )
    monkeypatch.undo()
    assert len(captured_env_cfg) == 1
    assert captured_env_cfg[0].process.num_threads == 2
    assert "process" not in struct_cfg.env.train

    # F4: Forced ProcessEnv teardown during a blocked step reaps helper subprocesses via process group.
    helper_pid_file = tmp_path / "proc_helper.pid"
    penv = ProcessEnv(
        lambda: _HelperSpawningEnv(str(helper_pid_file)),
        process=ProcessConfig(),
    )
    helper_pid: int | None = None
    try:
        penv.reset()
        helper_pid = int(helper_pid_file.read_text(encoding="utf-8").strip())
        assert _pid_alive(helper_pid)

        def _blocked_step() -> None:
            with contextlib.suppress(RuntimeError):
                penv.step(60.0)

        step_thread = threading.Thread(target=_blocked_step, daemon=True)
        step_thread.start()
        time.sleep(0.1)
        penv.close()
        step_thread.join(timeout=5.0)
        deadline = time.monotonic() + 2.0
        while _pid_alive(helper_pid) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not _pid_alive(helper_pid)
    finally:
        penv.close()
        if helper_pid is not None and _pid_alive(helper_pid):
            with contextlib.suppress(OSError):
                os.kill(helper_pid, signal.SIGKILL)

    # F8: EnvServer.from_yaml reads idle_timeout_s and `rlinf env serve` exposes --idle-timeout.
    ttl_yaml = tmp_path / "ttl_env.yaml"
    ttl_yaml.write_text(
        "sandboxes:\n  local_sb:\n    type: local\n"
        "env:\n  train:\n    env_type: shell\n    total_num_envs: 1\n    sandbox: local_sb\n",
        encoding="utf-8",
    )
    srv_yaml_ttl = EnvServer.from_yaml(
        ttl_yaml, overrides=["+env.train.idle_timeout_s=60"]
    )
    assert srv_yaml_ttl._idle_timeout_s == 60.0
    srv_explicit_ttl = EnvServer.from_yaml(
        ttl_yaml, idle_timeout_s=30.0, overrides=["+env.train.idle_timeout_s=60"]
    )
    assert srv_explicit_ttl._idle_timeout_s == 30.0
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    EnvCLI.register_subparser(sub)
    parsed_serve = parser.parse_args(
        ["env", "serve", "--config", str(ttl_yaml), "--idle-timeout", "45"]
    )
    assert parsed_serve.idle_timeout_s == 45.0

    async def _run_async() -> None:
        # F1: ProcessSandbox/ProcessEnv reject physical=True environments so busy teardown
        # never SIGKILLs physical hardware mid-step without close(); in-process physical
        # environments with cooperative request_stop() abort active steps before close()
        # across release(), close_env(), and cancel_group().
        hook_log = tmp_path / "phys_hooks.log"
        with pytest.raises(ValueError, match="Cannot host physical environment"):
            EnvServer(
                _PhysicalProcessHookEnv,
                num_envs=1,
                sandbox=ProcessSandbox(),
                env_cfg={"log_path": str(hook_log)},
            )
        with pytest.raises(ValueError, match="Cannot host a physical environment"):
            ProcessEnv(
                functools.partial(_PhysicalProcessHookEnv, {"log_path": str(hook_log)})
            )

        coop_events: list[str] = []
        coop_started = threading.Event()

        class _CoopPhysicalEnv(Env):
            physical = True

            def __init__(self) -> None:
                self._stop = threading.Event()

            def reset(self, *, seed: int | None = None, options: Any = None):
                del seed, options
                self._stop.clear()
                return {"ok": True}, {}

            def step(self, action: Any):
                del action
                coop_events.append("step_start")
                coop_started.set()
                if self._stop.wait(timeout=5.0):
                    coop_events.append("step_aborted")
                    raise InterruptedError("stopped cooperatively")
                coop_events.append("step_completed")
                return {"ok": True}, 0.0, False, False, {}

            def request_stop(self) -> None:
                coop_events.append("request_stop")
                self._stop.set()

            def close(self) -> None:
                coop_events.append("close")

        async with EnvServer(_CoopPhysicalEnv, num_envs=1) as phys_srv:
            for trigger in ("release", "close_env", "cancel_group"):
                coop_events.clear()
                coop_started.clear()
                async with phys_srv.client() as c_phys, phys_srv.client() as c_adm:
                    await c_phys.reset(group_id="g-phys")
                    step_t = asyncio.create_task(c_phys.step(1))
                    await asyncio.to_thread(coop_started.wait, 5.0)
                    if trigger == "release":
                        await c_phys.release()
                    elif trigger == "close_env":
                        await c_phys.close_env()
                    else:
                        assert await c_adm.cancel_group("g-phys") == 1
                    with contextlib.suppress(Exception):
                        await step_t
                assert phys_srv._pool.envs[0].env is None
                assert coop_events == [
                    "step_start",
                    "request_stop",
                    "step_aborted",
                    "close",
                ], f"Unexpected cooperative stop sequence for {trigger}: {coop_events}"

        # F2: Timed-out initial reset is released on close(), and short TTL stays alive via heartbeat during initial reset.
        class _SlowResetEnv(Env):
            def reset(self, *, seed: int | None = None, options: Any = None):
                del seed, options
                time.sleep(0.6)
                return {"ok": True}, {}

            def step(self, action: Any):
                return {"a": action}, 0.0, False, False, {}

        async with EnvServer(_SlowResetEnv, num_envs=1) as srv_no_ttl:
            async with EnvClient(
                srv_no_ttl.url, transport="http-json", timeout_s=0.15
            ) as c_to:
                with pytest.raises((TimeoutError, asyncio.TimeoutError)):
                    await c_to.reset()
            assert (await srv_no_ttl.client().health())["active_envs"] == 0
            # Wait for the timed-out 0.6s reset to unwind, then verify next client claims cleanly.
            await asyncio.sleep(0.6)
            async with EnvClient(srv_no_ttl.url, transport="http-json") as c_after:
                obs_after, _ = await c_after.reset()
                assert obs_after == {"ok": True}

        async with EnvServer(_SlowResetEnv, num_envs=1, idle_timeout_s=0.3) as srv_ttl:
            async with EnvClient(srv_ttl.url, transport="http-json") as c_live:
                obs_live, _ = await c_live.reset()
                assert obs_live == {"ok": True}
                assert (await c_live.health())["active_envs"] == 1

        # F5: ContainerSandbox.start() exit 125 does not run rm -f against an existing container name.
        recorded_cmds: list[list[str]] = []

        async def _dup_run_cli(self, argv):
            recorded_cmds.append(list(argv))
            if len(argv) >= 2 and argv[1] == "run":
                return 125, "", "Conflict. The container name is already in use"
            return 0, "", ""

        monkeypatch.setattr(
            ContainerSandbox,
            "_detect_cli",
            staticmethod(lambda: ("/usr/bin/docker", None)),
        )
        monkeypatch.setattr(ContainerSandbox, "_run_cli", _dup_run_cli)
        sb_dup = ContainerSandbox(image="python:3.11-slim")
        with pytest.raises(RuntimeError, match="Failed to start container"):
            await sb_dup.start(
                spec=SandboxSpec(
                    instance_id="duplicate", scratch_root=str(tmp_path / "dup_sb")
                )
            )
        assert len(recorded_cmds) == 1 and recorded_cmds[0][1] == "run"
        name_val = recorded_cmds[0][recorded_cmds[0].index("--name") + 1]
        assert name_val.startswith("rlinf-duplicate-") and name_val != "rlinf-duplicate"

        # F6: Default VectorEnv.chunk_step() slices [num_envs, chunk_len, action_dim] for PointReachEnv-style envs.
        async with EnvClient.launch(
            _PointReachDefaultChunkEnv, batched=True, num_envs=4
        ) as c_chunk:
            obs0, _ = await c_chunk.reset()
            assert obs0["states"].shape == (4, 2)
            obs_list, rewards, terms, truncs, infos = await c_chunk.chunk_step(
                torch.ones(4, 2, 2)
            )
            assert len(obs_list) == 2 and len(infos) == 2
            assert obs_list[-1]["states"].shape == (4, 2)
            assert rewards.shape == (4, 2)
            assert terms.shape == (4, 2)
            assert truncs.shape == (4, 2)

    asyncio.run(_run_async())


class _CrashingProcessEnv(Env):
    """Child env that exits with code 47 on demand to exercise faulted-slot retirement."""

    def reset(self, *, seed: int | None = None, options: Any = None):
        del seed, options
        return {"pid": os.getpid()}, {}

    def step(self, action: Any):
        if action == "crash":
            os._exit(47)
        return {"pid": os.getpid(), "a": action}, 0.0, False, False, {}


class _DeviceProbeProcessEnv(Env):
    """Child env reporting current accelerator device across spawn and respawn."""

    def __init__(self, *, cfg: Any = None) -> None:
        del cfg
        self.val = 0

    def reset(self, *, seed: int | None = None, options: Any = None):
        del options
        self.val = int(seed or 0)
        return self._state_obs(), {}

    def _state_obs(self) -> dict[str, Any]:
        import torch

        cur_dev = (
            int(torch.cuda.current_device()) if torch.cuda.is_available() else None
        )
        return {"pid": os.getpid(), "val": self.val, "cuda_dev": cur_dev}

    def step(self, action: Any):
        self.val += int(action)
        return self._state_obs(), 0.0, False, False, {}

    def get_state(self) -> bytes:
        return json.dumps({"val": self.val}).encode("utf-8")

    def load_state(self, state: bytes) -> None:
        self.val = int(json.loads(state.decode("utf-8"))["val"])


class _AsyncChunkVectorEnv(VectorEnv):
    """Batched VectorEnv with async def step() inheriting default chunk_step()."""

    def __init__(self, *, num_envs: int = 4, **_kwargs: Any) -> None:
        self.num_envs = int(num_envs)
        self.pos = torch.zeros(self.num_envs, 2, dtype=torch.float32)

    async def reset(
        self, *, seed: int | None = None, options: Any = None, env_ids: Any = None
    ):
        del seed, options, env_ids
        self.pos = torch.zeros(self.num_envs, 2, dtype=torch.float32)
        return {"states": self.pos.clone()}, {}

    async def step(self, actions: Any):
        act = torch.as_tensor(actions, dtype=torch.float32)
        self.pos = self.pos + act
        rewards = torch.ones(self.num_envs, dtype=torch.float32)
        terminated = torch.zeros(self.num_envs, dtype=torch.bool)
        truncated = torch.zeros(self.num_envs, dtype=torch.bool)
        return {"states": self.pos.clone()}, rewards, terminated, truncated, {}


class _DocGridGoalEnv(Env):
    """Single-instance env matching docs/source-*/extending/new_env.rst."""

    def __init__(self) -> None:
        self.pos = 0

    def reset(self, *, seed: int | None = None, options: Any = None):
        del seed, options
        self.pos = 0
        return {"pos": self.pos}, {}

    def step(self, action: Any):
        self.pos += int(action)
        done = self.pos >= 4
        return {"pos": self.pos}, (1.0 if done else 0.0), done, False, {}


class _DocMultiGridSimulator(VectorEnv):
    """Batched wrapper matching the documented BatchVectorEnv + torch.as_tensor pattern."""

    def __init__(self, cfg: Any = None, num_envs: int = 4, **_kwargs: Any) -> None:
        self.num_envs = int(num_envs)
        self.device = "cpu"
        self.env = BatchVectorEnv(
            _DocGridGoalEnv,
            num_envs=self.num_envs,
            in_process=True,
            process=ProcessConfig.from_cfg(cfg),
        )

    def reset(
        self, *, seed: int | None = None, options: Any = None, env_ids: Any = None
    ):
        return self.env.reset(seed=seed, options=options, env_ids=env_ids)

    def step(self, actions: Any):
        obs, rewards, terminated, truncated, info = self.env.step(actions)
        return (
            obs,
            torch.as_tensor(rewards, dtype=torch.float32),
            torch.as_tensor(terminated, dtype=torch.bool),
            torch.as_tensor(truncated, dtype=torch.bool),
            info,
        )

    def close(self) -> None:
        self.env.close()


def test_review_r6_invariants_physical_real_device_lease_fork_fault_watchdog_and_async_chunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify F1-F10 invariants: physical VectorEnv hold/retire, side-effect-free real resolve_plan, ProcessSandbox device binding, pre-reset op timeout release, dropped fork GC release, atomic fork TTL, faulted ProcessEnv recovery, nested watchdog reaping, async chunk_step, and documented MultiGridSimulator tensors."""
    import contextlib
    import gc
    import shlex
    import signal

    from rlinf.envs.install.installer import EnvInstaller
    from rlinf.envs.real import env as real_env_mod
    from rlinf.envs.real import load_tasks

    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        if sys.platform == "linux":
            try:
                stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
                if stat.rsplit(")", 1)[1].strip().split()[0] in {"Z", "X"}:
                    return False
            except OSError:
                return False
        return True

    # F2: Resolving/loading real env metadata does not trigger RealWorldEnv.realworld_setup().
    setup_calls: list[str] = []
    monkeypatch.setattr(
        real_env_mod.RealWorldEnv,
        "realworld_setup",
        staticmethod(lambda: setup_calls.append("called")),
    )
    import rlinf.envs.real as real_pkg

    monkeypatch.setattr(real_pkg, "_loaded", False)
    load_tasks()
    plan = EnvInstaller().resolve_plan("real")
    assert plan is not None
    assert setup_calls == []
    monkeypatch.undo()

    # F1: Physical VectorEnv retires via close() on release/cancel/close_env after in-flight step stops.
    class _PhysicalVecNoHold(VectorEnv):
        physical = True

        def __init__(self, *, num_envs: int = 1, **_kwargs: Any) -> None:
            self.num_envs = int(num_envs)
            self.closed = False

        def reset(self, *, seed=None, options=None, env_ids=None):
            del seed, options, env_ids
            return {"ok": True}, {}

        def step(self, actions: Any):
            return {"a": actions}, 0.0, False, False, {}

        def close(self) -> None:
            self.closed = True

    async def _run_async() -> None:
        # F1a: Physical VectorEnv is closed/retired on release, never reused warm.
        async with EnvServer(_PhysicalVecNoHold, num_envs=1) as srv_no_hold:
            async with srv_no_hold.client() as c1:
                await c1.reset()
                inst1 = srv_no_hold._pool.envs[0].env
                assert inst1 is not None
            assert srv_no_hold._pool.envs[0].env is None
            assert inst1.closed is True

        # F1b: In-process physical VectorEnv released/cancelled mid-step waits for the
        # active step to finish before running close() (strictly action -> close, never out of order).
        mid_events: list[str] = []

        class _MidStepPhysicalVec(VectorEnv):
            physical = True

            def __init__(self, *, num_envs: int = 1, **_kwargs: Any) -> None:
                self.num_envs = int(num_envs)
                self.instance_tag = object()

            def reset(self, *, seed=None, options=None, env_ids=None):
                del seed, options, env_ids
                return {"ok": True}, {}

            def step(self, actions: Any):
                del actions
                time.sleep(0.3)
                mid_events.append("action")
                return {"ok": True}, 0.0, False, False, {}

            def close(self) -> None:
                mid_events.append("close")

        async with EnvServer(_MidStepPhysicalVec, num_envs=1) as srv_mid:
            async with srv_mid.client() as c1:
                await c1.reset()
                first_inst = srv_mid._pool.envs[0].env
                step_task = asyncio.create_task(c1.step(1))
                await asyncio.sleep(0.05)
                await c1.release()
                with contextlib.suppress(Exception):
                    await step_task
            assert srv_mid._pool.envs[0].env is None
            assert mid_events == ["action", "close"]
            async with srv_mid.client() as c2:
                await c2.reset()
                assert srv_mid._pool.envs[0].env is not first_inst

        # F3: ProcessSandbox receives and preserves EnvServer's device across spawn and offload/onload respawn.
        target_dev = (
            "cuda:1"
            if torch.cuda.is_available() and torch.cuda.device_count() >= 2
            else ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        async with EnvServer(
            _DeviceProbeProcessEnv,
            num_envs=1,
            device=target_dev,
            sandbox=ProcessSandbox(offload="process_respawn"),
        ) as srv_dev:
            async with srv_dev.client() as c_dev:
                obs_a, _ = await c_dev.reset(seed=7)
                proc_env = srv_dev._pool.envs[0].env
                assert proc_env._device == target_dev
                if target_dev.startswith("cuda:"):
                    expected_idx = int(target_dev.split(":")[1])
                    assert obs_a["cuda_dev"] == expected_idx
                await c_dev.offload()
                await c_dev.onload()
                obs_b, *_ = await c_dev.step(3)
                assert obs_b["val"] == 10
                assert obs_b["pid"] != obs_a["pid"]
                if target_dev.startswith("cuda:"):
                    assert obs_b["cuda_dev"] == int(target_dev.split(":")[1])

        # F4: Timed-out pre-reset op on indexed client[0] still releases auto-allocated instance on close().
        class _SlowPreResetOpEnv(VectorEnv):
            def __init__(self, *, num_envs: int = 1, **_kwargs: Any) -> None:
                self.num_envs = int(num_envs)

            def reset(self, *, seed=None, options=None, env_ids=None):
                del seed, options, env_ids
                return {"ok": True}, {}

            def step(self, actions: Any):
                del actions
                time.sleep(0.5)
                return {"ok": True}, 0.0, False, False, {}

        async with EnvServer(_SlowPreResetOpEnv, num_envs=1) as srv_pre:
            async with EnvClient(
                srv_pre.url, transport="http-json", timeout_s=0.15
            ) as c_pre:
                with pytest.raises((TimeoutError, asyncio.TimeoutError)):
                    await c_pre[0].step(1)
            assert (await srv_pre.client().health())["active_envs"] == 0

        # F5: Dropped fork branch handles are strongly tracked so root.close() releases them after GC.
        async with EnvServer(CounterEnv, num_envs=2) as srv_gc:
            async with srv_gc.client() as c_root:
                await c_root.reset(seed=1)
                await c_root.fork(1)  # Intentionally drop returned branch list.
                gc.collect()
                assert (await c_root.health())["active_envs"] == 2
            assert (await srv_gc.client().health())["active_envs"] == 0

        # F6: Slow fork(2) publishes all branches atomically after load_state() so branch 0 never expires mid-fork.
        class _SlowForkStateEnv(Env):
            def __init__(self) -> None:
                self.val = 0

            def reset(self, *, seed=None, options=None):
                del options
                self.val = int(seed or 0)
                return {"val": self.val}, {}

            def step(self, action: Any):
                self.val += int(action)
                return {"val": self.val}, 0.0, False, False, {}

            def get_state(self) -> bytes:
                return json.dumps({"val": self.val}).encode("utf-8")

            def load_state(self, state: bytes) -> None:
                time.sleep(0.25)
                self.val = int(json.loads(state.decode("utf-8"))["val"])

        async with EnvServer(
            _SlowForkStateEnv, num_envs=3, idle_timeout_s=0.35
        ) as srv_fk:
            async with srv_fk.client() as c_fk:
                await c_fk.reset(seed=5)
                b0, b1 = await c_fk.fork(2)
                o0, *_ = await b0.step(1)
                o1, *_ = await b1.step(2)
                assert o0 == {"val": 6}
                assert o1 == {"val": 7}
                await b0.close()
                await b1.close()

        # F7 + ProcessSandbox.health(): Crashed ProcessEnv reports unhealthy, is retired on release, and is replaced on same-client reset.
        async with EnvServer(
            _CrashingProcessEnv, num_envs=1, sandbox=ProcessSandbox()
        ) as srv_crash:
            async with srv_crash.client() as c_crash1:
                o_before, _ = await c_crash1.reset()
                pid_before = o_before["pid"]
                host_sb = srv_crash._pool.envs[0].sandboxes.get("default")
                assert host_sb is not None and await host_sb.health() is True
                with pytest.raises(RPCError):
                    await c_crash1.step("crash")
                assert await host_sb.health() is False
            assert srv_crash._pool.envs[0].env is None
            async with srv_crash.client() as c_crash2:
                o_after, _ = await c_crash2.reset()
                pid_after = o_after["pid"]
                assert pid_after != pid_before
                with pytest.raises(RPCError):
                    await c_crash2.step("crash")
                o_same_lease, _ = await c_crash2.reset()
                assert o_same_lease["pid"] != pid_after

        # Direct ProcessSandbox.health() detects silently killed child process before any RPC runs,
        # while staying healthy when intentionally offloaded via offload='process_respawn'.
        sb_offload = ProcessSandbox(offload="process_respawn")
        hosted_off = sb_offload.host_env(_DeviceProbeProcessEnv)
        try:
            assert await sb_offload.health() is True
            hosted_off.offload()
            assert await sb_offload.health() is True
            hosted_off.onload()
            assert await sb_offload.health() is True
            assert hosted_off._proc is not None and hosted_off._proc.pid is not None
            os.kill(hosted_off._proc.pid, signal.SIGKILL)
            hosted_off._proc.join(timeout=2.0)
            assert await sb_offload.health() is False
        finally:
            await sb_offload.close()

        # F8: Abruptly killing IsolatedVenvProcess reaps nested ProcessSandbox _ProcessWorker and its helper.
        wrapper_py = tmp_path / "r6_alt_python.sh"
        wrapper_py.write_text(
            f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n',
            encoding="utf-8",
        )
        wrapper_py.chmod(0o755)
        nested_helper_file = tmp_path / "nested_helper.pid"
        nested_worker_file = tmp_path / "nested_worker.pid"
        nested_env_mod = tmp_path / "r6_nested_env.py"
        nested_env_mod.write_text(
            "import os, pathlib, subprocess, sys, time\n"
            "from rlinf.envs.env import Env\n"
            "from rlinf.envs.registry import register_env\n"
            "@register_env('r6_nested_watchdog_env', batched=False)\n"
            "class NestedWatchdogEnv(Env):\n"
            "    def __init__(self, *, cfg=None):\n"
            "        self.cfg = cfg or {}\n"
            "        self._helper = None\n"
            "    def reset(self, *, seed=None, options=None):\n"
            "        del seed, options\n"
            "        pathlib.Path(self.cfg['worker_pid_file']).write_text(str(os.getpid()), encoding='utf-8')\n"
            "        self._helper = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "        pathlib.Path(self.cfg['helper_pid_file']).write_text(str(self._helper.pid), encoding='utf-8')\n"
            "        return {'pid': os.getpid()}, {}\n"
            "    def step(self, action):\n"
            "        time.sleep(float(action))\n"
            "        return {'ok': True}, 0.0, False, False, {}\n",
            encoding="utf-8",
        )
        prev_ext = os.environ.get("RLINF_EXT_MODULE")
        prev_pp = os.environ.get("PYTHONPATH")
        monkeypatch.setenv("RLINF_EXT_MODULE", "r6_nested_env")
        monkeypatch.setenv(
            "PYTHONPATH",
            f"{tmp_path}:{REPO_ROOT}:{REPO_ROOT / 'tests' / 'unit_tests'}"
            + (f":{prev_pp}" if prev_pp else ""),
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        import importlib

        importlib.import_module("r6_nested_env")
        iso_srv = EnvServer.from_name(
            "r6_nested_watchdog_env",
            num_envs=1,
            sandbox=ProcessSandbox(),
            python=str(wrapper_py),
            env_cfg={
                "worker_pid_file": str(nested_worker_file),
                "helper_pid_file": str(nested_helper_file),
            },
        )
        worker_pid: int | None = None
        helper_pid: int | None = None
        try:
            await iso_srv.start()
            async with iso_srv.client() as c_iso:
                await c_iso.reset()
                worker_pid = int(nested_worker_file.read_text(encoding="utf-8").strip())
                helper_pid = int(nested_helper_file.read_text(encoding="utf-8").strip())
                assert _pid_alive(worker_pid) and _pid_alive(helper_pid)
                step_task = asyncio.create_task(c_iso.step(15.0))
                try:
                    await asyncio.sleep(0.15)
                    assert (
                        iso_srv._isolated_proc is not None
                        and iso_srv._isolated_proc.proc is not None
                    )
                    # Simulate abrupt SIGKILL of the isolated EnvServer process.
                    os.kill(iso_srv._isolated_proc.proc.pid, signal.SIGKILL)
                    await asyncio.to_thread(iso_srv._isolated_proc.proc.wait, 15.0)
                finally:
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(step_task, timeout=5.0)
            deadline = time.monotonic() + 10.0
            while (
                _pid_alive(worker_pid) or _pid_alive(helper_pid)
            ) and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            assert not _pid_alive(worker_pid)
            assert not _pid_alive(helper_pid)
        finally:
            await iso_srv.close()
            for pid in (worker_pid, helper_pid):
                if pid is not None and _pid_alive(pid):
                    with contextlib.suppress(OSError):
                        os.kill(pid, signal.SIGKILL)
            EnvRegistry.unregister("r6_nested_watchdog_env")
            sys.modules.pop("r6_nested_env", None)
            if prev_ext is None:
                monkeypatch.delenv("RLINF_EXT_MODULE", raising=False)

        # F9: Default VectorEnv.chunk_step() awaits async def step() cleanly.
        async with EnvClient.launch(
            _AsyncChunkVectorEnv, batched=True, num_envs=4
        ) as c_async_chunk:
            obs0, _ = await c_async_chunk.reset()
            assert obs0["states"].shape == (4, 2)
            obs_list, rewards, terms, truncs, infos = await c_async_chunk.chunk_step(
                torch.ones(4, 2, 2)
            )
            assert len(obs_list) == 2 and len(infos) == 2
            assert rewards.shape == (4, 2)
            assert torch.logical_or(terms, truncs).shape == (4, 2)

        # F10: Documented MultiGridSimulator returns batched tensors compatible with EnvWorker.
        async with EnvClient.launch(
            _DocMultiGridSimulator, batched=True, num_envs=4
        ) as c_doc_grid:
            await c_doc_grid.reset()
            obs_list, rewards, terms, truncs, infos = await c_doc_grid.chunk_step(
                torch.ones(4, 2, dtype=torch.int64)
            )
            assert len(obs_list) == 2 and len(infos) == 2
            assert isinstance(rewards, torch.Tensor) and rewards.shape == (4, 2)
            assert isinstance(terms, torch.Tensor) and terms.shape == (4, 2)
            assert isinstance(truncs, torch.Tensor) and truncs.shape == (4, 2)
            assert torch.logical_or(terms, truncs).shape == (4, 2)

    asyncio.run(_run_async())


class _CwdProbeEnv(Env):
    """Child env reporting its working directory for ProcessConfig.cwd tests."""

    def reset(self, *, seed: int | None = None, options: Any = None):
        del seed, options
        return {"cwd": os.getcwd(), "pid": os.getpid()}, {}

    def step(self, action: Any):
        del action
        return {"cwd": os.getcwd(), "pid": os.getpid()}, 0.0, False, False, {}


class _LargeStateOffloadEnv(Env):
    """Child env returning a >256 MiB state snapshot to verify large offload IPC."""

    def __init__(self, nbytes: int = 270_000_000) -> None:
        self._nbytes = int(nbytes)
        self._restored_len = 0
        self._restored_edges: tuple[int, int] = (0, 0)

    def reset(self, *, seed: int | None = None, options: Any = None):
        del seed, options
        return {"pid": os.getpid()}, {}

    def step(self, action: Any):
        del action
        return (
            {
                "restored_len": self._restored_len,
                "edges": self._restored_edges,
                "pid": os.getpid(),
            },
            0.0,
            False,
            False,
            {},
        )

    def get_state(self) -> bytes:
        buf = bytearray(self._nbytes)
        buf[0] = 19
        buf[-1] = 83
        return bytes(buf)

    def load_state(self, state: bytes) -> None:
        self._restored_len = len(state)
        self._restored_edges = (state[0], state[-1])


class _DocPointReachEnv(VectorEnv):
    """Exact PointReachEnv example from extending/new_env.rst."""

    def __init__(
        self,
        cfg: Any,
        num_envs: int,
        seed_offset: int = 0,
        total_num_processes: int = 1,
        worker_info: Any = None,
    ) -> None:
        del total_num_processes, worker_info
        self.cfg = cfg
        self.num_envs = num_envs
        self.seed = cfg.seed + seed_offset
        self.max_episode_steps = cfg.max_episode_steps
        self.auto_reset = bool(getattr(cfg, "auto_reset", False))
        self.device = torch.device("cpu")
        self._generator = torch.Generator(device=self.device).manual_seed(self.seed)

        self.pos = torch.zeros(self.num_envs, 2, device=self.device)
        self.target = torch.zeros(self.num_envs, 2, device=self.device)
        self.elapsed_steps = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )

    def _get_obs(self) -> dict[str, torch.Tensor]:
        return {"states": torch.cat([self.pos, self.target], dim=-1)}

    def reset(self, *, seed=None, options=None, env_ids=None):
        del options
        if seed is not None:
            self._generator.manual_seed(seed)
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(
                env_ids, dtype=torch.long, device=self.device
            ).reshape(-1)
        self.pos[ids] = 0.0
        self.target[ids] = (
            torch.rand(len(ids), 2, generator=self._generator, device=self.device) * 2.0
            - 1.0
        )
        self.elapsed_steps[ids] = 0
        return self._get_obs(), {}

    def step(self, actions: torch.Tensor | np.ndarray):
        actions = torch.as_tensor(
            actions, dtype=torch.float32, device=self.device
        ).clamp(-1.0, 1.0)
        self.pos = self.pos + 0.1 * actions
        self.elapsed_steps += 1

        dist = torch.linalg.norm(self.pos - self.target, dim=-1)
        reward = -dist
        terminated = dist < 0.05
        truncated = self.elapsed_steps >= self.max_episode_steps
        obs = self._get_obs()
        info = {"distance": dist, "success": terminated}
        if self.auto_reset:
            done_ids = torch.nonzero(terminated | truncated, as_tuple=False).squeeze(-1)
            if done_ids.numel() > 0:
                info["final_observation"] = {k: v.clone() for k, v in obs.items()}
                info["final_info"] = {
                    "episode": {
                        "success_once": terminated.clone(),
                        "episode_len": self.elapsed_steps.clone(),
                    }
                }
                obs, _ = self.reset(env_ids=done_ids)
        return obs, reward, terminated, truncated, info


def test_review_r7_concurrency_sandbox_kill_daemon_fork_cwd_health_and_point_reach(
    tmp_path: Path,
) -> None:
    """Verify R7 root-cause concurrency, sandbox cancellation, daemon=False, fork ownership, cwd, is_healthy, >256 MiB offload, and PointReachEnv."""
    import signal

    # 1. GH-F4 (exit safety): ProcessEnv (default daemon=False) cleans up via Finalize
    #    on process exit even if caller forgets close(), without hanging at p.join().
    exit_script = textwrap.dedent(
        """
        from rlinf.envs import Env
        from rlinf.envs.process import ProcessEnv

        class _NoCloseEnv(Env):
            def reset(self, *, seed=None, options=None):
                return {"ok": True}, {}
            def step(self, action):
                return {"a": action}, 0.0, False, False, {}

        penv = ProcessEnv(_NoCloseEnv)
        assert penv.process_config.daemon is False
        assert penv.reset()[0] == {"ok": True}
        print("NO_CLOSE_EXIT_OK")
        """
    )
    sub_res = subprocess.run(
        [sys.executable, "-c", exit_script],
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert sub_res.returncode == 0, sub_res.stderr
    assert "NO_CLOSE_EXIT_OK" in sub_res.stdout

    # 2. GH-F3 (offload >256 MiB): ProcessEnv respawn transfers a >256 MiB state snapshot cleanly.
    with ProcessEnv(_LargeStateOffloadEnv, offload="process_respawn") as large_penv:
        obs0, _ = large_penv.reset()
        pid0 = obs0["pid"]
        large_penv.offload(keep_state=True)
        assert large_penv.onload() is True
        obs1, *_ = large_penv.step(0)
        assert obs1["pid"] != pid0
        assert obs1["restored_len"] == 270_000_000
        assert obs1["edges"] == (19, 83)

    # 3. GH-F5 & GH-F7: Documented 2-scene PointReachEnv preserves unaffected scenes on
    #    reset(env_ids=[0]), implements auto_reset, works with chunk_step(), and exposes
    #    default VectorEnv.update_reset_state_ids() for EnvWorker.finish_rollout().
    pr_cfg = OmegaConf.create({"seed": 7, "max_episode_steps": 1, "auto_reset": True})
    with EnvClient.launch(
        _DocPointReachEnv, batched=True, num_envs=2, env_cfg=pr_cfg
    ).sync() as pr_client:
        obs0, _ = pr_client.reset(seed=7)
        s0_states = obs0["states"].clone()
        # Move both scenes away from origin with auto_reset temporarily tested across steps.
        obs1, rew1, term1, trunc1, info1 = pr_client.step(
            torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        )
        assert bool(trunc1.all())
        assert "final_observation" in info1
        assert "final_info" in info1 and "episode" in info1["final_info"]
        assert torch.equal(
            info1["final_info"]["episode"]["episode_len"],
            torch.tensor([1, 1], dtype=torch.long),
        )
        assert torch.allclose(
            info1["final_observation"]["states"][:, :2],
            torch.tensor([[0.1, 0.0], [0.1, 0.0]]),
        )
        # Auto-reset returned fresh origin positions so step 2 ends at 0.1, not 0.2.
        assert torch.allclose(obs1["states"][:, :2], torch.zeros(2, 2))
        obs2, _, _, trunc2, info2 = pr_client.step(
            torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        )
        assert bool(trunc2.all())
        assert torch.allclose(
            info2["final_observation"]["states"][:, :2],
            torch.tensor([[0.1, 0.0], [0.1, 0.0]]),
        )
        assert s0_states.shape == (2, 4)

        # Verify default VectorEnv.chunk_step() and update_reset_state_ids() over SyncEnvClient.
        chunk_obs, chunk_rew, chunk_term, chunk_trunc, chunk_info = (
            pr_client.chunk_step(torch.ones(2, 2, 2))
        )
        assert len(chunk_obs) == 2 and len(chunk_info) == 2
        assert chunk_rew.shape == (2, 2)
        assert chunk_term.shape == (2, 2) and chunk_trunc.shape == (2, 2)
        assert (
            "final_info" in chunk_info[-1] and "episode" in chunk_info[-1]["final_info"]
        )
        chunk_dones = torch.logical_or(chunk_term, chunk_trunc)
        assert chunk_dones.any()
        assert "intervene_action" not in chunk_info[-1]["final_info"]
        for key, val in chunk_info[-1]["final_info"]["episode"].items():
            assert val[chunk_dones[:, -1]].cpu().shape == (2,), key
        assert pr_client.update_reset_state_ids() is None

    # Indexed reset(env_ids=[0]) preserves scene 1 position, target, and elapsed_steps.
    pr_cfg_manual = OmegaConf.create(
        {"seed": 11, "max_episode_steps": 50, "auto_reset": False}
    )
    with EnvClient.launch(
        _DocPointReachEnv, batched=True, num_envs=2, env_cfg=pr_cfg_manual
    ).sync() as pr_manual:
        pr_manual.reset(seed=11)
        moved_obs, *_ = pr_manual.step(torch.tensor([[1.0, 1.0], [1.0, 1.0]]))
        moved_obs, *_ = pr_manual.step(torch.tensor([[1.0, 1.0], [1.0, 1.0]]))
        moved_obs, *_ = pr_manual.step(torch.tensor([[1.0, 1.0], [1.0, 1.0]]))
        before_states = moved_obs["states"].clone()
        assert torch.allclose(before_states[:, :2], torch.full((2, 2), 0.3))
        partial_obs, _ = pr_manual.reset(env_ids=[0])
        assert torch.allclose(partial_obs["states"][0, :2], torch.zeros(2))
        assert torch.allclose(partial_obs["states"][1], before_states[1])

    async def _run_async() -> None:
        # 4. GH-F2: Cancelling ShellEnv + LocalSandbox + warm_size=1 during `sleep 13` kills the
        #    command process group promptly and never lets the old command touch the next client.
        marker = tmp_path / "stray_after_cancel.txt"
        async with EnvServer.from_name(
            "shell", num_envs=2, warm_size=1, sandbox=LocalSandbox()
        ) as shell_srv:
            async with shell_srv.client() as c1, shell_srv.client() as admin:
                await c1.reset(group_id="g-kill")
                exec_task = asyncio.create_task(
                    c1.exec(f"sleep 13 && echo LEAK > {marker}")
                )
                await asyncio.sleep(0.2)
                t0 = time.monotonic()
                assert await admin.cancel_group("g-kill") == 1
                assert time.monotonic() - t0 < 3.0
                with pytest.raises(RPCError) as exec_err:
                    await asyncio.wait_for(exec_task, timeout=2.0)
                assert exec_err.value.status == 409
                # Warm sandbox is immediately safe and clean for the next client.
                async with shell_srv.client() as c2:
                    await c2.reset()
                    res2 = await c2.exec("echo clean")
                    assert res2.exit_code == 0 and res2.stdout.strip() == "clean"
            assert not marker.exists()

        # 5. Per-env op_lock serializes concurrent async step() calls on the same allocation.
        active_now = 0
        max_concurrent = 0

        class _ConcurrentAsyncEnv(Env):
            async def reset(self, *, seed=None, options=None):
                del seed, options
                return {"ok": True}, {}

            async def step(self, action):
                nonlocal active_now, max_concurrent
                active_now += 1
                max_concurrent = max(max_concurrent, active_now)
                try:
                    await asyncio.sleep(0.08)
                finally:
                    active_now -= 1
                return {"a": action}, 0.0, False, False, {}

        async with EnvServer(_ConcurrentAsyncEnv, num_envs=1) as conc_srv:
            async with conc_srv.client() as c_conc:
                await c_conc.reset()
                r1, r2 = await asyncio.gather(c_conc.step(1), c_conc.step(2))
                assert r1[0] == {"a": 1} and r2[0] == {"a": 2}
                assert max_concurrent == 1

        # 6. GH-F4: Default ProcessSandbox() (daemon=False) hosts MultiGridSimulator (which uses BatchVectorEnv).
        async with EnvClient.launch(
            _DocMultiGridSimulator,
            batched=True,
            num_envs=2,
            sandbox=ProcessSandbox(),
        ) as nested_client:
            obs_n, _ = await nested_client.reset()
            assert list(obs_n["pos"]) == [0, 0]
            obs_n2, *_ = await nested_client.step(torch.ones(2, dtype=torch.int64))
            assert list(obs_n2["pos"]) == [1, 1]

        # 7. GH-F8: ProcessConfig.cwd / ProcessSandbox(cwd=...) sets child cwd without changing parent cwd.
        child_dir = tmp_path / "ext_sim_checkout"
        child_dir.mkdir()
        parsed_proc = ProcessConfig.parse({"cwd": str(child_dir)})
        assert parsed_proc is not None and parsed_proc.cwd == str(child_dir)
        parent_cwd_before = os.getcwd()
        async with EnvClient.launch(
            _CwdProbeEnv, num_envs=1, sandbox=ProcessSandbox(cwd=child_dir)
        ) as cwd_client:
            obs_cwd, _ = await cwd_client.reset()
            assert Path(obs_cwd["cwd"]).resolve() == child_dir.resolve()
        assert os.getcwd() == parent_cwd_before

        # 8. Local-F2: Silently SIGKILL'd ProcessSandbox child is detected by is_healthy and replaced
        #    on both same-client reset() and next-client release()+reset().
        async with EnvServer(
            _CwdProbeEnv, num_envs=1, sandbox=ProcessSandbox()
        ) as kill_srv:
            async with kill_srv.client() as c_k1:
                obs_k1, _ = await c_k1.reset()
                pid_k1 = obs_k1["pid"]
                proc_env1 = kill_srv._pool.envs[0].env
                sb1 = kill_srv._pool.envs[0].sandboxes.get("default")
                assert proc_env1 is not None and sb1 is not None
                assert proc_env1.is_healthy is True and await sb1.health() is True
                os.kill(pid_k1, signal.SIGKILL)
                deadline = time.monotonic() + 2.0
                while proc_env1.is_alive and time.monotonic() < deadline:
                    await asyncio.sleep(0.02)
                assert proc_env1.is_healthy is False
                assert await sb1.health() is False
                # Same-client reset() detects unhealthy child and respawns transparently.
                obs_k2, _ = await c_k1.reset()
                pid_k2 = obs_k2["pid"]
                assert pid_k2 != pid_k1
                # Kill again before release(): _detach_lease_locked retires it immediately.
                os.kill(pid_k2, signal.SIGKILL)
                proc_env2 = kill_srv._pool.envs[0].env
                deadline = time.monotonic() + 2.0
                while (
                    proc_env2 is not None
                    and proc_env2.is_alive
                    and time.monotonic() < deadline
                ):
                    await asyncio.sleep(0.02)
            assert kill_srv._pool.envs[0].env is None
            async with kill_srv.client() as c_k2:
                obs_k3, _ = await c_k2.reset()
                assert obs_k3["pid"] != pid_k2

        # 9. GH-F6a: Slow displaced warm-env cleanup during fork() does not expire branch TTL.
        class _SlowCloseForkEnv(Env):
            def __init__(self) -> None:
                self.val = 0

            def reset(self, *, seed=None, options=None):
                del options
                self.val = int(seed or 0)
                return {"val": self.val}, {}

            def step(self, action):
                self.val += int(action)
                return {"val": self.val}, 0.0, False, False, {}

            def get_state(self) -> dict[str, int]:
                return {"val": self.val}

            def load_state(self, state: dict[str, int]) -> None:
                self.val = int(state["val"])

            async def close(self) -> None:
                await asyncio.sleep(0.6)

        async with EnvServer(
            _SlowCloseForkEnv, num_envs=2, idle_timeout_s=0.32
        ) as fork_ttl_srv:
            async with fork_ttl_srv.client() as warm_c:
                await warm_c.reset(seed=10)
            async with fork_ttl_srv.client() as parent_c:
                await parent_c.reset(seed=5)
                (branch_c,) = await parent_c.fork(1)
                obs_b, *_ = await branch_c.step(3)
                assert obs_b == {"val": 8}
                await branch_c.close()

        # 10. GH-F6b: Timed-out client fork() with idle_timeout_s=None releases allocated branch
        #     so closing parent leaves active_envs == 0 and destination env free.
        class _SlowLoadStateEnv(Env):
            def __init__(self) -> None:
                self.val = 0

            def reset(self, *, seed=None, options=None):
                del options
                self.val = int(seed or 0)
                return {"val": self.val}, {}

            def step(self, action):
                self.val += int(action)
                return {"val": self.val}, 0.0, False, False, {}

            def get_state(self) -> dict[str, int]:
                return {"val": self.val}

            async def load_state(self, state: dict[str, int]) -> None:
                await asyncio.sleep(0.65)
                self.val = int(state["val"])

        async with EnvServer(_SlowLoadStateEnv, num_envs=2) as fork_to_srv:
            async with EnvClient(
                fork_to_srv.url, transport="http-json", timeout_s=0.2
            ) as p_to:
                await p_to.reset(seed=1)
                with pytest.raises((TimeoutError, asyncio.TimeoutError)):
                    await p_to.fork(1)
            # After parent closes, both parent and unconfirmed branch must be released.
            await asyncio.sleep(0.1)
            async with fork_to_srv.client() as probe_c:
                h = await probe_c.health()
                assert h["active_envs"] == 0
                o_a, _ = await probe_c[0].reset(seed=2)
                o_b, _ = await probe_c[1].reset(seed=3)
                assert o_a == {"val": 2} and o_b == {"val": 3}

    asyncio.run(_run_async())


class _BlockingProcessRpcEnv(Env):
    """Child env with a blocking RPC used to verify close() does not mark faulted."""

    def reset(self, *, seed: int | None = None, options: Any = None):
        del seed, options
        return {"ok": True}, {}

    def step(self, action: Any):
        del action
        return {"ok": True}, 0.0, False, False, {}

    def slow(self) -> str:
        time.sleep(10.0)
        return "done"


def test_review_r8_fork_preclaim_double_cancel_pause_race_deferred_close_and_fault_flag(
    tmp_path: Path,
) -> None:
    """Verify F1 (pre-claim fork release, double-cancel rollback, pause/fork races), F2 (deferred teardown), and F4 (ProcessEnv close fault flag)."""

    # F4: ProcessEnv.close() interrupting a blocked RPC leaves is_closed=True, is_faulted=False.
    pe = ProcessEnv(_BlockingProcessRpcEnv)
    assert pe.reset()[0] == {"ok": True}
    rpc_errors: list[BaseException] = []

    def _run_slow() -> None:
        try:
            pe.slow()
        except BaseException as exc:
            rpc_errors.append(exc)

    rpc_thread = threading.Thread(target=_run_slow, daemon=True)
    rpc_thread.start()
    time.sleep(0.15)
    pe.close()
    rpc_thread.join(timeout=5.0)
    assert not rpc_thread.is_alive()
    assert rpc_errors, "Expected interrupted RPC to fail when closed"
    assert pe.is_closed is True
    assert pe.is_faulted is False
    assert pe.is_healthy is False

    async def _run_async() -> None:
        # F1.1: Pre-claim /release while /fork is queued on parent_entry.op_lock must
        # prevent committing the branch allocation across both http-frame and ws-stream.
        step_entered = asyncio.Event()
        step_release = asyncio.Event()

        class _QueuedForkEnv(Env):
            def __init__(self) -> None:
                self.val = 0

            def reset(self, *, seed=None, options=None):
                del options
                self.val = int(seed or 0)
                return {"val": self.val}, {}

            async def step(self, action):
                step_entered.set()
                await step_release.wait()
                self.val += int(action)
                return {"val": self.val}, 0.0, False, False, {}

            def get_state(self) -> dict[str, int]:
                return {"val": self.val}

            def load_state(self, state: dict[str, int]) -> None:
                self.val = int(state["val"])

        for transport_mode in ("http-frame", "ws-stream"):
            step_entered = asyncio.Event()
            step_release = asyncio.Event()
            async with EnvServer(_QueuedForkEnv, num_envs=2) as srv:
                async with EnvClient(
                    srv.url, transport=transport_mode, timeout_s=5.0
                ) as parent_c:
                    await parent_c.reset(seed=7)
                    step_task = asyncio.create_task(parent_c.step(1))
                    await asyncio.wait_for(step_entered.wait(), timeout=5.0)
                    # Queue fork() behind op_lock, then cancel it after batch allocation.
                    fork_task = asyncio.create_task(parent_c.fork(1))
                    for _ in range(100):
                        if len(srv._pool.allocations) >= 2:
                            break
                        await asyncio.sleep(0.01)
                    assert len(srv._pool.allocations) == 2, (
                        "Expected fork() to allocate target branch before /fork"
                    )
                    fork_task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await fork_task
                    step_release.set()
                    await step_task
                await asyncio.sleep(0.05)
                assert srv._pool.allocations == {}
                assert all(e.is_free for e in srv._pool.envs)

        # F1.2: Double-cancel during fork(3) cleanup (releasing b0 then b1 while
        # b0 rollback closes a slow sandbox) must not leak sandboxes or mark env 1 free early.
        load_entered = asyncio.Event()
        close_entered = asyncio.Event()
        close_release = asyncio.Event()
        created_sbs: list[LocalSandbox] = []

        class _SlowCloseLocalSandbox(LocalSandbox):
            async def start(self, manifest=None, spec=None):
                res = await super().start(manifest=manifest, spec=spec)
                created_sbs.append(self)
                return res

            async def close(self) -> None:
                if load_entered.is_set() and not close_entered.is_set():
                    close_entered.set()
                    await close_release.wait()
                await super().close()

        class _DoubleCancelForkEnv(SandboxedEnv):
            def reset(self, *, seed=None, options=None):
                del seed, options
                return {"ok": True}, {}

            def step(self, action):
                del action
                return {"ok": True}, 0.0, False, False, {}

            def get_state(self) -> dict[str, int]:
                return {"s": 1}

            async def load_state(self, state: dict[str, int]) -> None:
                del state
                load_entered.set()
                await asyncio.sleep(10.0)

        async with EnvServer(
            _DoubleCancelForkEnv,
            num_envs=4,
            dir=tmp_path / "dbl_cancel",
            sandbox=_SlowCloseLocalSandbox(),
        ) as dbl_srv:
            try:
                async with dbl_srv.client() as parent_c, dbl_srv.client() as admin_c:
                    await parent_c.reset()
                    admin_http = admin_c._get_http_client(dbl_srv.url)
                    await admin_http.post(
                        "/allocate",
                        {
                            "client_ids": ["b0", "b1", "b2"],
                            "source_client_id": parent_c.client_id,
                        },
                    )
                    fork_call = asyncio.create_task(
                        parent_c._post_op(
                            "/fork",
                            {"target_client_ids": ["b0", "b1", "b2"]},
                        )
                    )
                    await asyncio.wait_for(load_entered.wait(), timeout=5.0)
                    rel0 = asyncio.create_task(
                        admin_http.post("/release", {"client_id": "b0"})
                    )
                    await asyncio.wait_for(close_entered.wait(), timeout=5.0)
                    # Second branch release arrives right in the middle of rollback cleanup.
                    rel1 = asyncio.create_task(
                        admin_http.post("/release", {"client_id": "b1"})
                    )
                    await asyncio.sleep(0.05)
                    # While b0's rollback sandbox close is still running, env 1 must remain
                    # busy/non-free so no new client can claim it early.
                    assert dbl_srv._pool.envs[1].is_busy is True
                    assert dbl_srv._pool.envs[1].is_free is False
                    async with dbl_srv.client() as early_c:
                        with pytest.raises(RPCError) as early_err:
                            await early_c[1].reset()
                        assert early_err.value.status == 409
                    close_release.set()
                    await asyncio.gather(rel0, rel1)
                    with pytest.raises(RPCError) as fork_err:
                        await fork_call
                    assert fork_err.value.status == 409
                    await admin_http.post("/release", {"client_id": "b2"})
                    assert all(e.is_free for e in dbl_srv._pool.envs[1:])
                    for sb in created_sbs[1:]:
                        assert not await sb.health()
                        assert sb.workdir is not None and not sb.workdir.exists()
            finally:
                close_release.set()

        # F1.3a & F1.3b: _set_paused and _handle_fork serialize cleanly in both directions.
        offload_entered = asyncio.Event()
        offload_release = asyncio.Event()
        hydrate_entered = asyncio.Event()
        hydrate_release = asyncio.Event()
        race_events: list[str] = []

        class _PauseForkRaceEnv(Env):
            def __init__(self) -> None:
                self.closed = False
                self.hydrating = False
                self.offloading = False

            def reset(self, *, seed=None, options=None):
                del seed, options
                return {"ok": True}, {}

            def step(self, action):
                del action
                return {"ok": True}, 0.0, False, False, {}

            def get_state(self) -> dict[str, int]:
                return {"ok": 1}

            async def load_state(self, state: dict[str, int]) -> None:
                del state
                self.hydrating = True
                hydrate_entered.set()
                await hydrate_release.wait()
                self.hydrating = False

            async def offload(self) -> None:
                if self.hydrating:
                    race_events.append("offload_during_hydrate")
                self.offloading = True
                offload_entered.set()
                await offload_release.wait()
                if self.closed:
                    race_events.append("closed_during_offload")
                self.offloading = False

            def close(self) -> None:
                self.closed = True
                if self.offloading:
                    race_events.append("close_during_offload")

        # Direction A: pause() running offload() on FREE warm slot 1 while fork(1) runs.
        hydrate_release.set()
        async with EnvServer(_PauseForkRaceEnv, num_envs=2) as race_a_srv:
            async with race_a_srv.client() as c0, race_a_srv.client() as c1:
                await c0[0].reset()
                await c1[1].reset()
            # Instance 0 and instance 1 are now FREE warm envs; re-allocate instance 0.
            try:
                async with (
                    race_a_srv.client() as parent_c,
                    race_a_srv.client() as admin_c,
                ):
                    await parent_c[0].reset()
                    pause_task = asyncio.create_task(admin_c[1].pause())
                    await asyncio.wait_for(offload_entered.wait(), timeout=5.0)
                    # While slot 1 is running offload(), it is NOT free so fork(1) must not steal it.
                    with pytest.raises(RPCError) as busy_err:
                        await parent_c[0].fork(1)
                    assert busy_err.value.status == 409
                    offload_release.set()
                    await pause_task
                    assert race_a_srv._pool.envs[1].paused is True
                    # Once pause completes, fork(1) succeeds cleanly and branch is NOT paused.
                    (branch_c,) = await parent_c[0].fork(1)
                    assert race_a_srv._pool.envs[1].paused is False
                    await branch_c.close()
            finally:
                offload_release.set()
        assert race_events == []

        # Direction B: server-wide pause() (client_id="") starts on instance 0 while fork(1)
        # claims and hydrates slot 2; pause() must skip uncommitted slot 2.
        offload_entered = asyncio.Event()
        offload_release = asyncio.Event()
        hydrate_entered = asyncio.Event()
        hydrate_release = asyncio.Event()
        async with EnvServer(_PauseForkRaceEnv, num_envs=3) as race_b_srv:
            async with race_b_srv.client() as warm_c:
                await warm_c[0].reset()
                await warm_c[2].reset()
            try:
                async with (
                    race_b_srv.client() as parent_c,
                    race_b_srv.client() as admin_c,
                ):
                    await parent_c[1].reset()
                    # Server-wide pause() enters offload() on slot 0 first.
                    srv_pause = asyncio.create_task(admin_c.pause())
                    await asyncio.wait_for(offload_entered.wait(), timeout=5.0)
                    # Fork from slot 1 claims slot 2 and blocks in load_state().
                    fork_task = asyncio.create_task(parent_c[1].fork(1))
                    await asyncio.wait_for(hydrate_entered.wait(), timeout=5.0)
                    # Release slot 0 offload so server-wide pause proceeds to slot 1 & slot 2.
                    offload_release.set()
                    await asyncio.sleep(0.1)
                    hydrate_release.set()
                    (b_c,) = await fork_task
                    await srv_pause
                    await b_c.close()
            finally:
                offload_release.set()
                hydrate_release.set()
        assert race_events == []

        # F2: Stuck worker thread exceeding 5s drain timeout keeps injected sandbox workdir
        # alive until thread exits, and EnvServer.close() waits for deferred env/sandbox close.
        step_started = threading.Event()
        workdir_when_resumed: list[bool] = []
        env_closed: list[bool] = []

        class _StuckThreadSandboxEnv(SandboxedEnv):
            def reset(self, *, seed=None, options=None):
                del seed, options
                return {"ok": True}, {}

            def step(self, action):
                del action
                step_started.set()
                time.sleep(5.4)
                assert self.sandbox.workdir is not None
                workdir_when_resumed.append(self.sandbox.workdir.exists())
                return {"ok": True}, 0.0, False, False, {}

            def close(self) -> None:
                env_closed.append(True)

        deferred_srv = EnvServer(
            _StuckThreadSandboxEnv,
            num_envs=1,
            dir=tmp_path / "deferred_sb",
            sandbox=LocalSandbox(),
        )
        await deferred_srv.start()
        try:
            async with deferred_srv.client() as c_def:
                await c_def.reset()
                sb_ref = deferred_srv._pool.envs[0].sandboxes.get("default")
                assert sb_ref is not None and sb_ref.workdir is not None
                sb_workdir = sb_ref.workdir
                step_task = asyncio.create_task(c_def.step(1))
                await asyncio.to_thread(step_started.wait, 5.0)
                # Release triggers 5.0s drain timeout -> deferred release scheduled.
                await c_def.release()
                assert deferred_srv._pool.envs[0].is_releasing is True
                assert sb_workdir.exists(), (
                    "Sandbox workdir must stay intact while thread runs"
                )
                # Closing the server now must wait for the thread and run deferred close().
                await deferred_srv.close()
                with pytest.raises(Exception):
                    await step_task
                assert workdir_when_resumed == [True]
                assert env_closed == [True]
                assert not sb_workdir.exists()
        finally:
            await deferred_srv.close()

        # F1b: Cancelling a second reset() mid-displaced_env.close() must still close
        # the displaced non-recyclable sandbox cleanly (no permanent sandbox leak).
        disp_close_entered = asyncio.Event()
        disp_close_release = asyncio.Event()
        reset_sbs: list[Any] = []

        class _NonRecyclableTrackedSandbox(LocalSandbox):
            def __init__(self) -> None:
                super().__init__()
                self.closed_flag = False

            def is_recyclable(self) -> bool:
                return False

            async def start(self, manifest=None, spec=None):
                res = await super().start(manifest=manifest, spec=spec)
                reset_sbs.append(self)
                return res

            async def close(self) -> None:
                self.closed_flag = True
                await super().close()

        class _SlowDisplacedResetEnv(SandboxedEnv):
            def reset(self, *, seed=None, options=None):
                del seed, options
                return {"ok": True}, {}

            def step(self, action):
                del action
                return {"ok": True}, 0.0, False, False, {}

            async def close(self) -> None:
                if not disp_close_entered.is_set():
                    disp_close_entered.set()
                    await disp_close_release.wait()

        async with EnvServer(
            _SlowDisplacedResetEnv,
            num_envs=1,
            dir=tmp_path / "reset_disp",
            sandbox=_NonRecyclableTrackedSandbox(),
        ) as reset_disp_srv:
            try:
                async with EnvClient(
                    reset_disp_srv.url, transport="http-frame", timeout_s=5.0
                ) as c_disp:
                    await c_disp.reset()
                    reset2_task = asyncio.create_task(c_disp.reset())
                    await asyncio.wait_for(disp_close_entered.wait(), timeout=5.0)
                    # Cancel reset2 via allocation release while displaced env.close() is running.
                    rel_task = asyncio.create_task(c_disp.release())
                    await asyncio.sleep(0.05)
                    # Slot must not be FREE while displaced sandbox close is pending.
                    assert reset_disp_srv._pool.envs[0].is_free is False
                    disp_close_release.set()
                    await rel_task
                    with pytest.raises(RPCError):
                        await reset2_task
            finally:
                disp_close_release.set()
        assert len(reset_sbs) == 2
        assert all(sb.closed_flag for sb in reset_sbs)
        assert all(
            sb.workdir is not None and not sb.workdir.exists() for sb in reset_sbs
        )

        # F2 (R9): Unpinned client-scoped pause() queued on op_lock must NOT pause the instance
        # if that allocation is released to FREE before pause() acquires op_lock.
        stale_step_entered = asyncio.Event()
        stale_step_release = asyncio.Event()
        stale_offloads: list[str] = []

        class _StalePauseEnv(Env):
            def reset(self, *, seed=None, options=None):
                del seed, options
                return {"ok": True}, {}

            async def step(self, action):
                del action
                stale_step_entered.set()
                await stale_step_release.wait()
                return {"ok": True}, 0.0, False, False, {}

            async def offload(self) -> None:
                stale_offloads.append("offload")

        async with EnvServer(_StalePauseEnv, num_envs=1) as stale_pause_srv:
            try:
                async with (
                    stale_pause_srv.client() as c_stale,
                    stale_pause_srv.client() as c_http,
                ):
                    await c_stale.reset()
                    client_a = c_stale.client_id
                    assert client_a
                    step_t = asyncio.create_task(c_stale.step(1))
                    await asyncio.wait_for(stale_step_entered.wait(), timeout=5.0)
                    # Queue an unpinned client-scoped /pause behind op_lock.
                    pause_t = asyncio.create_task(
                        c_http._get_http_client(stale_pause_srv.url).post(
                            "/pause", {"client_id": client_a}
                        )
                    )
                    await asyncio.sleep(0.05)
                    # Release client_a -> cancels step and returns instance 0 to FREE (owner=None).
                    await c_stale.release()
                    with pytest.raises(RPCError):
                        await step_t
                    pause_reply = await pause_t
                    assert pause_reply["count"] == 0
                    assert stale_pause_srv._pool.envs[0].is_free is True
                    assert stale_pause_srv._pool.envs[0].paused is False
                    assert stale_offloads == []
            finally:
                stale_step_release.set()

    asyncio.run(_run_async())


class _LoggedInitCloseEnv(Env):
    """Test env recording init and close events to a file."""

    def __init__(self, log_path: str, *, delay_s: float = 0.0) -> None:
        self._log_path = Path(log_path)
        if delay_s > 0.0:
            time.sleep(delay_s)
        self._append("init")

    def _append(self, tag: str) -> None:
        with self._log_path.open("a", encoding="utf-8") as fp:
            fp.write(f"{tag}\n")

    def reset(self, *, seed: int | None = None, options: Any = None):
        del seed, options
        return {"ok": True}, {}

    def step(self, action: Any):
        return {"action": action}, 0.0, False, False, {}

    def close(self) -> None:
        self._append("close")


class _LoggedPhysicalEnv(_LoggedInitCloseEnv):
    physical = True


class _LoggedPhysicalSubEnv(_LoggedPhysicalEnv):
    """Subclass inheriting physical=True without re-declaring it locally."""


class _LoggedCoopStopEnv(_LoggedInitCloseEnv):
    def request_stop(self) -> None:
        self._append("stop")


def test_subprocess_hosts_reject_physical_and_coop_stop_without_killing_env(
    tmp_path: Path,
) -> None:
    """ProcessEnv, ProcessSandbox, and BatchVectorEnv reject physical/coop-stop envs before spawn or after graceful close()."""
    from rlinf.envs.serving.inspector import _EnvInspector

    # 1. Statically detectable physical / inherited-physical / cooperative-stop factories
    #    are rejected BEFORE spawning any child process (so __init__ never runs).
    for label, make_host in (
        (
            "process_env_partial",
            lambda p: ProcessEnv(functools.partial(_LoggedPhysicalEnv, str(p))),
        ),
        (
            "process_env_subclass",
            lambda p: ProcessEnv(functools.partial(_LoggedPhysicalSubEnv, str(p))),
        ),
        (
            "batch_single_physical",
            lambda p: BatchVectorEnv(
                functools.partial(_LoggedPhysicalEnv, str(p)), num_envs=2
            ),
        ),
        (
            "batch_subclass_physical",
            lambda p: BatchVectorEnv(
                functools.partial(_LoggedPhysicalSubEnv, str(p)), num_envs=2
            ),
        ),
        (
            "batch_mixed_physical",
            lambda p: BatchVectorEnv(
                [
                    functools.partial(_LoggedInitCloseEnv, str(p)),
                    functools.partial(_LoggedPhysicalEnv, str(p)),
                ]
            ),
        ),
    ):
        log_file = tmp_path / f"static_{label}.log"
        with pytest.raises(ValueError, match="Cannot host a physical environment"):
            make_host(log_file)
        assert not log_file.exists(), (
            f"{label} unexpectedly constructed env before rejection"
        )

    for label, make_host in (
        (
            "process_env_coop",
            lambda p: ProcessEnv(functools.partial(_LoggedCoopStopEnv, str(p))),
        ),
        (
            "batch_coop",
            lambda p: BatchVectorEnv(
                functools.partial(_LoggedCoopStopEnv, str(p)), num_envs=2
            ),
        ),
    ):
        log_file = tmp_path / f"static_{label}.log"
        with pytest.raises(ValueError, match="cooperative stop"):
            make_host(log_file)
        assert not log_file.exists(), (
            f"{label} unexpectedly constructed env before rejection"
        )

    # 2. Direct ProcessSandbox.host_env() / start() reject physical manifests before spawning.
    sb_log = tmp_path / "sb_manifest_phys.log"
    phys_manifest = EnvManifest(name="direct_phys_manifest", physical=True)
    with pytest.raises(ValueError, match="Cannot host physical environment"):
        ProcessSandbox().host_env(
            lambda: _LoggedInitCloseEnv(str(sb_log)),
            manifest=phys_manifest,
        )
    assert not sb_log.exists()
    with pytest.raises(ValueError, match="Cannot host physical environment"):
        asyncio.run(ProcessSandbox().start(manifest=phys_manifest))

    # 3. Opaque factories returning physical/coop-stop envs close cleanly inside the
    #    child BEFORE rejection (never killed without running close()).
    opaque_pe_log = tmp_path / "opaque_pe_phys.log"
    with pytest.raises(ValueError, match="Cannot host a physical environment"):
        ProcessEnv(lambda: _LoggedPhysicalEnv(str(opaque_pe_log)))
    assert opaque_pe_log.read_text(encoding="utf-8").splitlines() == ["init", "close"]

    opaque_coop_log = tmp_path / "opaque_pe_coop.log"
    with pytest.raises(ValueError, match="cooperative stop"):
        ProcessEnv(lambda: _LoggedCoopStopEnv(str(opaque_coop_log)))
    assert opaque_coop_log.read_text(encoding="utf-8").splitlines() == ["init", "close"]

    # 4. Opaque BatchVectorEnv factories (both all-physical with staggered init and
    #    mixed normal + physical) close EVERY constructed worker cleanly on rejection.
    b0_log = tmp_path / "opaque_batch_p0.log"
    b1_log = tmp_path / "opaque_batch_p1.log"
    with pytest.raises(ValueError, match="Cannot host a physical environment"):
        BatchVectorEnv(
            [
                lambda: _LoggedPhysicalEnv(str(b0_log)),
                lambda: _LoggedPhysicalEnv(str(b1_log), delay_s=0.15),
            ]
        )
    assert b0_log.read_text(encoding="utf-8").splitlines() == ["init", "close"]
    assert b1_log.read_text(encoding="utf-8").splitlines() == ["init", "close"]

    m_norm_log = tmp_path / "opaque_batch_mixed_norm.log"
    m_phys_log = tmp_path / "opaque_batch_mixed_phys.log"
    with pytest.raises(ValueError, match="Cannot host a physical environment"):
        BatchVectorEnv(
            [
                lambda: _LoggedInitCloseEnv(str(m_norm_log)),
                lambda: _LoggedPhysicalEnv(str(m_phys_log), delay_s=0.1),
            ]
        )
    assert m_norm_log.read_text(encoding="utf-8").splitlines() == ["init", "close"]
    assert m_phys_log.read_text(encoding="utf-8").splitlines() == ["init", "close"]

    # 5. BatchVectorEnv(in_process=True) hosts physical envs safely in-process, marks the
    #    instance physical (without making the BatchVectorEnv class physical), and closes cleanly.
    inproc_logs = [tmp_path / f"inproc_phys_{i}.log" for i in range(2)]
    assert BatchVectorEnv.physical is False
    assert _EnvInspector.is_physical(BatchVectorEnv) is False
    with BatchVectorEnv(
        [functools.partial(_LoggedPhysicalEnv, str(p)) for p in inproc_logs],
        in_process=True,
    ) as vec:
        assert vec.physical is True
        assert _EnvInspector.is_physical(vec) is True
        obs, _ = vec.reset()
        assert obs == {"ok": [True, True]}
        obs, _, _, _, _ = vec.step([1, 2])
        assert obs == {"action": [1, 2]}
    for p in inproc_logs:
        assert p.read_text(encoding="utf-8").splitlines() == ["init", "close"]


def test_installer_verify_uses_host_slot_venv_for_non_local_sandbox(
    tmp_path: Path,
) -> None:
    """EnvInstaller.verify() imports verify_import in the installed slot venv even for non-LocalWorkspaceSandbox backends."""
    from rlinf.envs.install.installer import EnvInstaller
    from rlinf.envs.sandbox import (
        ExecResult,
        IsolationLevel,
        Sandbox,
        SandboxCapabilities,
        SandboxRegistry,
    )

    exec_commands: list[Any] = []

    class _RecordingExternalSandbox(Sandbox):
        name = "test_external_exec_sb"

        @classmethod
        def probe(cls) -> SandboxCapabilities:
            return SandboxCapabilities(
                isolation=IsolationLevel.CONTAINER,
                supports_exec=True,
                available=True,
            )

        async def start(self, manifest=None, spec=None):
            del manifest, spec
            return self

        async def exec(self, command, *, cwd=None, env=None, timeout_s=None):
            del cwd, env, timeout_s
            exec_commands.append(command)
            if "importlib" in str(command):
                return ExecResult(
                    exit_code=1,
                    stdout="",
                    stderr="should not run verify_import inside external exec when slot venv exists",
                    duration_s=0.0,
                )
            return ExecResult(
                exit_code=0, stdout="rlinf-env-ok\n", stderr="", duration_s=0.0
            )

        async def health(self) -> bool:
            return True

        async def close(self) -> None:
            return None

    SandboxRegistry.register(_RecordingExternalSandbox.name, _RecordingExternalSandbox)
    try:
        env_dir = tmp_path / "env_root"
        slot_bin = env_dir / "envs" / "demo_ext" / "bin"
        slot_bin.mkdir(parents=True)
        py_link = slot_bin / "python"
        py_link.symlink_to(sys.executable)

        installer = EnvInstaller(env_dir)

        ok_manifest = EnvManifest(
            name="demo_ext",
            loader="rlinf.envs.shell:ShellEnv",
            sandbox=_RecordingExternalSandbox.name,
            verify_import="json",
        )
        ok_report = asyncio.run(
            installer.verify(ok_manifest.name, manifest=ok_manifest)
        )
        assert ok_report.passed, ok_report.detail
        assert exec_commands == ["echo rlinf-env-ok"]

        exec_commands.clear()
        bad_manifest = EnvManifest(
            name="demo_ext",
            loader="rlinf.envs.shell:ShellEnv",
            sandbox=_RecordingExternalSandbox.name,
            verify_import="_rlinf_nonexistent_verify_pkg_xyz",
        )
        bad_report = asyncio.run(
            installer.verify(bad_manifest.name, manifest=bad_manifest)
        )
        assert not bad_report.passed
        assert "exit=1" in bad_report.detail
        assert exec_commands == []
    finally:
        SandboxRegistry.unregister(_RecordingExternalSandbox.name)


def test_realworld_env_request_stop_interrupts_chunk_step() -> None:
    """RealWorldEnv.request_stop() stops chunk_step() between actions even when the wrapped task has no request_stop()."""
    from types import SimpleNamespace

    import gymnasium as gym

    from rlinf.envs.real.env import RealWorldEnv

    entered_step0 = threading.Event()
    release_step0 = threading.Event()
    events: list[str] = []

    class _BlockingNoStopTask(gym.Env):
        task_description = "dummy real task"

        def __init__(self) -> None:
            self.observation_space = gym.spaces.Dict(
                {
                    "state": gym.spaces.Dict(
                        {
                            "pos": gym.spaces.Box(
                                -10.0, 10.0, shape=(2,), dtype=np.float32
                            )
                        }
                    ),
                    "frames": gym.spaces.Dict(
                        {
                            "main": gym.spaces.Box(
                                0, 255, shape=(2, 2, 3), dtype=np.uint8
                            )
                        }
                    ),
                }
            )
            self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

        def _obs(self) -> dict[str, Any]:
            return {
                "state": {"pos": np.zeros(2, dtype=np.float32)},
                "frames": {"main": np.zeros((2, 2, 3), dtype=np.uint8)},
            }

        def reset(self, *, seed=None, options=None):
            del seed, options
            events.append("reset")
            return self._obs(), {}

        def step(self, action):
            del action
            events.append("step")
            if len([e for e in events if e == "step"]) == 1:
                entered_step0.set()
                release_step0.wait(timeout=3.0)
            return self._obs(), 0.0, False, False, {}

        def close(self) -> None:
            events.append("close")

    class _TestRealWorldEnv(RealWorldEnv):
        @classmethod
        def _ensure_realworld_setup(cls) -> None:
            return None

        def _create_env(self, env_idx: int) -> gym.Env:
            del env_idx
            return _BlockingNoStopTask()

    cfg = OmegaConf.create(
        {
            "seed": 0,
            "video_cfg": {},
            "use_fixed_reset_state_ids": False,
            "auto_reset": False,
            "ignore_terminations": False,
            "group_size": 1,
            "main_image_key": "main",
            "max_episode_steps": 10,
            "override_cfg": {},
        }
    )

    env = _TestRealWorldEnv(
        cfg, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=None
    )
    try:
        assert env.supports_cooperative_stop is False
        env.reset()

        chunk_error: list[BaseException] = []

        def _run_chunk() -> None:
            try:
                env.chunk_step(np.zeros((1, 5, 2), dtype=np.float32))
            except BaseException as exc:
                chunk_error.append(exc)

        t = threading.Thread(target=_run_chunk, daemon=True)
        t.start()
        assert entered_step0.wait(timeout=3.0)
        env.request_stop()
        release_step0.set()
        t.join(timeout=3.0)
        assert not t.is_alive()
        assert len(chunk_error) == 1 and isinstance(chunk_error[0], KeyboardInterrupt)
        assert events.count("step") == 1

        # Stop latch is monotonic (matching DualARX5Env): subsequent reset() must
        # immediately raise KeyboardInterrupt without re-entering inner reset().
        resets_before = events.count("reset")
        with pytest.raises(KeyboardInterrupt, match="RealWorldEnv stop requested"):
            env.reset()
        assert events.count("reset") == resets_before
    finally:
        env.close()
    assert "close" in events

    # Fresh RealWorldEnv: stop arriving mid-reset() or inside _handle_auto_reset()
    # raises KeyboardInterrupt before completing reset, and partial-init close()
    # works via class-level _closed = False.
    env_mid = _TestRealWorldEnv(
        cfg, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=None
    )
    try:
        orig_inner_reset = env_mid.env.reset

        def _stop_mid_reset(*args: Any, **kwargs: Any):
            res = orig_inner_reset(*args, **kwargs)
            env_mid.request_stop()
            return res

        env_mid.env.reset = _stop_mid_reset
        with pytest.raises(KeyboardInterrupt, match="RealWorldEnv stop requested"):
            env_mid.reset()

        # Once latched, _handle_auto_reset() also aborts before touching inner reset().
        resets_after_latch = events.count("reset")
        with pytest.raises(KeyboardInterrupt, match="RealWorldEnv stop requested"):
            env_mid._handle_auto_reset(
                np.array([True]),
                {"states": torch.zeros((1, 2))},
                {},
            )
        assert events.count("reset") == resets_after_latch
    finally:
        env_mid.close()

    partial_closed: list[str] = []
    partial_env = object.__new__(RealWorldEnv)
    partial_env.env = SimpleNamespace(close=lambda: partial_closed.append("closed"))
    partial_env.close()
    partial_env.close()
    assert partial_closed == ["closed"]

    # SandboxedEnv rejects declaring `sandbox` in __init__ at class definition time.
    with pytest.raises(TypeError, match="must not declare a 'sandbox' parameter"):

        class _BadSandboxedInit(SandboxedEnv):
            def __init__(self, sandbox: Any) -> None:
                del sandbox

            def reset(self, *, seed=None, options=None):
                del seed, options
                return {}, {}

            def step(self, action: Any):
                del action
                return {}, 0.0, False, False, {}

    # BatchVectorEnv hides offload/onload when supports_offload=False and rejects empty chunks.
    with BatchVectorEnv(CounterEnv, num_envs=2, in_process=True) as vec:
        assert vec.supports_offload is False
        assert not hasattr(vec, "offload")
        assert not hasattr(vec, "onload")
        vec.reset()
        with pytest.raises(ValueError, match="Expected positive chunk length"):
            vec.chunk_step([[], []])


def test_local_sandbox_reaps_lingering_background_processes(tmp_path: Path) -> None:
    """LocalSandbox.reset() and close() kill lingering background processes spawned by prior exec() calls."""
    import contextlib
    import signal

    from rlinf.envs.sandbox import LocalSandbox, SandboxSpec

    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        if sys.platform == "linux":
            try:
                stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
                if stat_text.rsplit(")", 1)[1].strip().split()[0] in {"Z", "X"}:
                    return False
            except OSError:
                return False
        return True

    async def _run() -> None:
        sb = LocalSandbox()
        spawned_pids: list[int] = []
        try:
            await sb.start(
                spec=SandboxSpec(instance_id="bg-reap-test", workdir=tmp_path / "ws")
            )
            res1 = await sb.exec(["sh", "-c", "sleep 60 >/dev/null 2>&1 & echo $!"])
            assert res1.exit_code == 0, res1.stderr
            pid1 = int(res1.stdout.strip())
            spawned_pids.append(pid1)
            assert _pid_alive(pid1)

            await sb.reset()
            deadline = time.monotonic() + 2.0
            while _pid_alive(pid1) and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            assert not _pid_alive(pid1)

            res2 = await sb.exec(["sh", "-c", "sleep 60 >/dev/null 2>&1 & echo $!"])
            assert res2.exit_code == 0, res2.stderr
            pid2 = int(res2.stdout.strip())
            spawned_pids.append(pid2)
            assert _pid_alive(pid2)

            await sb.close()
            deadline = time.monotonic() + 2.0
            while _pid_alive(pid2) and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            assert not _pid_alive(pid2)
        finally:
            for pid in spawned_pids:
                with contextlib.suppress(OSError):
                    os.kill(pid, signal.SIGKILL)
            with contextlib.suppress(Exception):
                await sb.close()

    asyncio.run(_run())


def test_busy_coop_stop_env_interrupted_on_release() -> None:
    """Releasing an allocation while a non-physical cooperative-stop env is blocked triggers request_stop() promptly."""
    entered = threading.Event()
    events: list[str] = []

    class _BlockingCoopEnv(Env):
        physical = False

        def __init__(self) -> None:
            self._stop = threading.Event()

        def reset(self, *, seed=None, options=None):
            del seed, options
            self._stop.clear()
            return {"ok": True}, {}

        def step(self, action: Any):
            del action
            entered.set()
            if self._stop.wait(timeout=10.0):
                raise KeyboardInterrupt("stopped")
            return {"ok": True}, 0.0, False, False, {}

        def request_stop(self) -> None:
            events.append("request_stop")
            self._stop.set()

        def close(self) -> None:
            events.append("close")

    async def _run() -> None:
        async with EnvServer(_BlockingCoopEnv, num_envs=1) as server:
            client = EnvClient(server.url)
            await client.reset()

            step_task = asyncio.create_task(client.step(0))
            await asyncio.to_thread(entered.wait, 3.0)
            assert entered.is_set()

            t0 = time.monotonic()
            await client.close()
            elapsed = time.monotonic() - t0
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(step_task, timeout=3.0)

            assert elapsed < 3.0, (
                f"release took {elapsed:.2f}s (expected prompt cooperative stop)"
            )
            assert events == ["request_stop", "close"]

            # Slot is cleanly available for the next client.
            async with EnvClient(server.url) as next_client:
                obs, _ = await next_client.reset()
                assert obs == {"ok": True}

    import contextlib

    asyncio.run(_run())


def test_fork_rejects_physical_environment() -> None:
    """EnvServer rejects fork() on physical=True environments (both class attribute and manifest flag) with HTTP 400."""

    class _ClassPhysicalEnv(Env):
        physical = True

        def reset(self, *, seed=None, options=None):
            del seed, options
            return {"v": 1}, {}

        def step(self, action: Any):
            return {"v": action}, 0.0, False, False, {}

    class _PlainEnv(Env):
        def reset(self, *, seed=None, options=None):
            del seed, options
            return {"v": 1}, {}

        def step(self, action: Any):
            return {"v": action}, 0.0, False, False, {}

    EnvRegistry.register(
        EnvManifest(name="test_manifest_phys_fork", loader=_PlainEnv, physical=True)
    )

    async def _run() -> None:
        for label, server in (
            ("class_physical", EnvServer(_ClassPhysicalEnv, num_envs=2)),
            (
                "manifest_physical",
                EnvServer.from_name("test_manifest_phys_fork", num_envs=2),
            ),
        ):
            async with server:
                async with EnvClient(server.url) as client:
                    await client.reset()
                    with pytest.raises(
                        Exception, match="Cannot fork physical environment"
                    ):
                        await client.fork(1)
                    # Original physical allocation remains usable after rejected fork.
                    obs, _, _, _, _ = await client.step(42)
                    assert obs == {"v": 42}, label

    try:
        asyncio.run(_run())
    finally:
        EnvRegistry.unregister("test_manifest_phys_fork")


class _UnserializableReturnEnv(Env):
    """Test env returning an unpicklable generator from a custom RPC method."""

    def reset(self, *, seed=None, options=None):
        del seed, options
        return {"ok": True}, {}

    def step(self, action: Any):
        return {"action": action}, 0.0, False, False, {}

    def bad_return(self) -> Any:
        return (i for i in range(3))

    def echo(self, value: Any) -> Any:
        return value


def test_physical_attr_setsid_timeout_workdir_local_close_container_worker_and_cfg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify F1-F9: RealWorldEnv.physical, setsid timeout drain, explicit workdir resolve, LocalConnection.close wakeup, ContainerSandbox cleanup, worker serialization error survival, non-contiguous GPU IPC, and flexible cfg access."""
    import contextlib
    import signal
    from types import SimpleNamespace

    from rlinf.envs.env import ActionContext
    from rlinf.envs.real.env import RealWorldEnv
    from rlinf.envs.sandbox import ContainerSandbox, LocalSandbox, SandboxSpec
    from rlinf.envs.sandbox.base import CoWWorkspaceMixin
    from rlinf.envs.serving.inspector import _EnvInspector
    from rlinf.envs.sim.world_model.env import WorldModelEnv
    from rlinf.scheduler.connection.local import LocalConnection

    # F1: RealWorldEnv declares physical = True directly on the class.
    assert RealWorldEnv.physical is True
    assert _EnvInspector.is_physical(RealWorldEnv) is True
    with pytest.raises(ValueError, match="Cannot host a physical environment"):
        ProcessEnv(RealWorldEnv)

    # F3: CoWWorkspaceMixin.create_workspace resolves relative explicit_workdir.
    rel_target = Path("rel_ws_f3_test")
    monkeypatch.chdir(tmp_path)
    resolved_ws = CoWWorkspaceMixin.create_workspace(
        instance_id="rel-ws-test", explicit_workdir=rel_target
    )
    assert resolved_ws.is_absolute()
    assert resolved_ws == (tmp_path / rel_target).resolve()

    # F4: LocalConnection.close() wakes a thread blocked in recv().
    conn_a, conn_b = LocalConnection.pair()
    recv_errors: list[BaseException] = []

    def _blocked_recv() -> None:
        try:
            conn_a.recv()
        except BaseException as exc:
            recv_errors.append(exc)

    t_recv = threading.Thread(target=_blocked_recv, daemon=True)
    t_recv.start()
    time.sleep(0.1)
    t0 = time.monotonic()
    conn_a.close()
    t_recv.join(timeout=2.0)
    conn_b.close()
    assert not t_recv.is_alive(), "LocalConnection.close() did not wake blocked recv()"
    assert time.monotonic() - t0 < 2.0
    assert len(recv_errors) == 1

    # F7: Unserializable RPC return value raises on caller without faulting ProcessEnv worker.
    with ProcessEnv(_UnserializableReturnEnv) as penv:
        assert penv.reset()[0] == {"ok": True}
        with pytest.raises(TypeError, match="generator"):
            penv.bad_return()
        assert penv.is_healthy is True
        assert penv.step(7)[0] == {"action": 7}

    # F9: prepare_actions / load_isaaclab accept both Mapping and attribute-based cfg objects,
    # while legacy RoboCasa string action_space ("12d"/"7d") stays on the legacy mapping path.
    from rlinf.envs.sim.robocasa.robocasa_env import RobocasaEnv
    from rlinf.envs.sim.robocasa365.robocasa365_env import Robocasa365Env

    ns_cfg = SimpleNamespace(wm_env_type="robotwin")
    wm_actions = WorldModelEnv.prepare_actions(
        np.ones((1, 2, 7), dtype=np.float32),
        ActionContext(
            model_type="openpi", num_action_chunks=2, action_dim=7, env_cfg=ns_cfg
        ),
    )
    assert wm_actions.shape == (1, 2, 7)

    raw_12d = np.full((2, 4, 12), 0.25, dtype=np.float32)
    rc_12d = RobocasaEnv.prepare_actions(
        raw_12d,
        ActionContext(
            model_type="openpi",
            num_action_chunks=4,
            action_dim=12,
            policy="12d",
            env_cfg={"action_space": "12d"},
        ),
    )
    assert rc_12d.shape == (2, 4, 12)
    assert np.allclose(rc_12d, raw_12d)

    raw_7d = np.full((2, 4, 7), 0.3, dtype=np.float32)
    rc_7d = RobocasaEnv.prepare_actions(
        raw_7d,
        ActionContext(
            model_type="openpi",
            num_action_chunks=4,
            action_dim=7,
            policy="7d",
            env_cfg={"action_space": "7d"},
        ),
    )
    assert rc_7d.shape == (2, 4, 12)

    rc365_ns = Robocasa365Env.prepare_actions(
        raw_12d,
        ActionContext(
            model_type="openpi",
            num_action_chunks=4,
            action_dim=12,
            env_cfg=SimpleNamespace(
                action_space=SimpleNamespace(
                    env_action_dim=12, binarize_gripper_control=True
                )
            ),
        ),
    )
    assert rc365_ns.shape == (2, 4, 12)
    assert np.all(rc365_ns[..., 6] == -1.0) and np.all(rc365_ns[..., 11] == -1.0)

    # F2 & F5: setsid grandchild timeout drain + ContainerSandbox empty stdout / non-zero cleanup.
    async def _run_async() -> None:
        # F2: Command spawning a setsid grandchild that holds stdout open still returns promptly on timeout.
        pid_file = tmp_path / "setsid_grandchild.pid"
        sb = LocalSandbox()
        grandchild_pid: int | None = None
        try:
            await sb.start(
                spec=SandboxSpec(
                    instance_id="setsid-to", workdir=tmp_path / "setsid_ws"
                )
            )
            t_start = time.monotonic()
            res = await sb.exec(
                [
                    "sh",
                    "-c",
                    f"setsid sh -c 'echo $$ > {pid_file}; sleep 30' & wait",
                ],
                timeout_s=0.3,
            )
            elapsed = time.monotonic() - t_start
            assert res.timed_out is True
            assert elapsed < 4.0, f"timeout drain hung for {elapsed:.2f}s"
            if pid_file.is_file():
                text = pid_file.read_text(encoding="utf-8").strip()
                if text.isdigit():
                    grandchild_pid = int(text)
        finally:
            await sb.close()
            if grandchild_pid is not None:
                with contextlib.suppress(OSError):
                    os.kill(grandchild_pid, signal.SIGKILL)

        # F5: Empty stdout on rc=0 and non-zero rc=126 both trigger rm -f cleanup.
        monkeypatch.setattr(
            ContainerSandbox,
            "_detect_cli",
            staticmethod(lambda: ("/usr/bin/docker", None)),
        )
        for label, cli_reply, expected_err in (
            ("empty_stdout", (0, "   \n", ""), "returned no container ID"),
            ("nonzero_126", (126, "", "exec failed"), "Failed to start container"),
        ):
            cmds: list[list[str]] = []

            async def _fake_cli(self, argv, _reply=cli_reply, _cmds=cmds):
                _cmds.append(list(argv))
                if len(argv) >= 2 and argv[1] == "run":
                    return _reply
                return 0, "", ""

            monkeypatch.setattr(ContainerSandbox, "_run_cli", _fake_cli)
            sb_c = ContainerSandbox(image="python:3.11-slim")
            with pytest.raises(RuntimeError, match=expected_err):
                await sb_c.start(
                    spec=SandboxSpec(
                        instance_id=f"c-{label}", scratch_root=str(tmp_path / label)
                    )
                )
            assert [c[1] for c in cmds] == ["run", "rm"], (label, cmds)

        # F5 (cidfile written even on rc=125): cleans up exact created container ID.
        cmds_cid: list[list[str]] = []

        async def _cid_125_cli(self, argv):
            cmds_cid.append(list(argv))
            if len(argv) >= 2 and argv[1] == "run":
                cid_idx = argv.index("--cidfile") + 1
                Path(argv[cid_idx]).write_text("deadbeef1234\n", encoding="utf-8")
                return 125, "", "port allocation failed after create"
            return 0, "", ""

        monkeypatch.setattr(ContainerSandbox, "_run_cli", _cid_125_cli)
        sb_cid = ContainerSandbox(image="python:3.11-slim")
        with pytest.raises(RuntimeError, match="Failed to start container"):
            await sb_cid.start(
                spec=SandboxSpec(
                    instance_id="c-cid125", scratch_root=str(tmp_path / "cid125")
                )
            )
        assert cmds_cid[1][1:] == ["rm", "-f", "-v", "deadbeef1234"]

    asyncio.run(_run_async())

    # F8: Single non-contiguous GPU tensor IPC transfer across processes preserves values cleanly.
    if torch.cuda.is_available():
        src = torch.arange(24, device="cuda", dtype=torch.float32).reshape(4, 6).T
        assert not src.is_contiguous()
        with ProcessEnv(_UnserializableReturnEnv) as gpu_penv:
            echoed = gpu_penv.echo(src)
            assert echoed.device.type == "cuda"
            assert torch.equal(echoed, src.contiguous())


def test_physical_first_rpc_rollback_and_close_env_drain(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """First-RPC rollback surfaces physical close() errors on stop and /close_env drains physical ops unboundedly."""
    import contextlib
    import logging

    # 1. Cooperative stop during reset() on a physical env keeps allocation so close_env() surfaces close errors.
    # must surface close() parking errors instead of swallowing them behind KeyboardInterrupt.
    entered_reset = threading.Event()
    stop_event = threading.Event()
    close_calls: list[str] = []

    class _ParkingFailOnStopEnv(Env):
        physical = True

        def reset(self, *, seed=None, options=None):
            del seed, options
            entered_reset.set()
            stop_event.wait(timeout=3.0)
            raise KeyboardInterrupt("robot stop requested")

        def step(self, action):
            del action
            return {}, 0.0, False, False, {}

        def request_stop(self) -> None:
            stop_event.set()

        def close(self) -> None:
            close_calls.append("close")
            raise RuntimeError("arm parking failed")

    # 2. Non-stop failure during first RPC preserves the root exception and logs rollback close() error.
    class _ResetAndCloseFailEnv(Env):
        physical = True

        def reset(self, *, seed=None, options=None):
            del seed, options
            raise ValueError("sensor init failed")

        def step(self, action):
            del action
            return {}, 0.0, False, False, {}

        def close(self) -> None:
            raise RuntimeError("rollback close failed")

    # 3. Explicit /close_env on a physical env passes timeout_s=None to wait_idle(),
    # synchronously waits for the active op, and surfaces close() errors; /release stays bounded.
    entered_step = threading.Event()
    release_step = threading.Event()
    step_done = threading.Event()

    class _SlowPhysicalNoStopEnv(Env):
        physical = True

        def __init__(self, *, fail_close: bool = True) -> None:
            self._fail_close = fail_close

        def reset(self, *, seed=None, options=None):
            del seed, options
            return {"ok": True}, {}

        def step(self, action):
            del action
            entered_step.set()
            release_step.wait(timeout=3.0)
            step_done.set()
            return {"ok": True}, 0.0, False, False, {}

        def close(self) -> None:
            if self._fail_close:
                raise RuntimeError("physical park error")

    async def _run() -> None:
        # Case 1: cooperative stop during first reset() raises KeyboardInterrupt while
        # retaining the allocation; explicit close_env() owns physical close() and surfaces
        # arm parking errors directly.
        async with EnvServer(_ParkingFailOnStopEnv, host="127.0.0.1", port=0) as srv1:
            async with EnvClient(srv1.url) as client1:

                async def _trigger_stop() -> None:
                    assert await asyncio.to_thread(entered_reset.wait, 3.0)
                    await client1.request_stop()

                stop_task = asyncio.create_task(_trigger_stop())
                with pytest.raises(KeyboardInterrupt, match="robot stop requested"):
                    await client1.reset()
                await stop_task
                assert close_calls == []
                assert srv1._pool.envs[0].state.value == "allocated"
                with pytest.raises(
                    RuntimeError, match="Environment close failed: arm parking failed"
                ):
                    await client1.close_env()
            assert close_calls == ["close"]
            assert srv1._pool.envs[0].state.value == "free"
            assert srv1._pool.envs[0].env is None

        # Case 2: non-stop reset() failure raises the root error while keeping allocation;
        # closing the client retires the physical env and logs close() failure with traceback.
        with caplog.at_level(logging.ERROR, logger="rlinf.envs.serving.runtime"):
            async with EnvServer(
                _ResetAndCloseFailEnv, host="127.0.0.1", port=0
            ) as srv2:
                async with EnvClient(srv2.url) as client2:
                    with pytest.raises(RuntimeError, match="sensor init failed"):
                        await client2.reset()
                    assert srv2._pool.envs[0].state.value == "allocated"
        rb_recs = [
            rec for rec in caplog.records if "rollback close failed" in rec.message
        ]
        assert len(rb_recs) == 1
        assert rb_recs[0].exc_info is not None
        assert isinstance(rb_recs[0].exc_info[1], RuntimeError)
        assert "rollback close failed" in str(rb_recs[0].exc_info[1])

        # Case 3a: explicit /close_env on physical env waits with timeout_s=None and propagates close() error.
        async with EnvServer(
            lambda: _SlowPhysicalNoStopEnv(fail_close=True),
            host="127.0.0.1",
            port=0,
        ) as srv3:
            entry = srv3._pool.envs[0]
            recorded_timeouts: list[float | None] = []
            orig_wait_idle = entry.wait_idle

            async def _spy_wait_idle(timeout_s: float | None = None) -> bool:
                recorded_timeouts.append(timeout_s)
                return await orig_wait_idle(timeout_s=timeout_s)

            entry.wait_idle = _spy_wait_idle  # type: ignore[method-assign]

            async with EnvClient(srv3.url) as client3:
                await client3.reset()
                step_task = asyncio.create_task(client3.step(1))
                assert await asyncio.to_thread(entered_step.wait, 3.0)

                async def _unblock_soon() -> None:
                    await asyncio.sleep(0.15)
                    release_step.set()

                unblock_task = asyncio.create_task(_unblock_soon())
                with pytest.raises(
                    RuntimeError, match="Environment close failed: physical park error"
                ):
                    await client3.close_env()
                await unblock_task
                with contextlib.suppress(Exception):
                    await step_task
                assert step_done.is_set()
                assert recorded_timeouts == [None]

        # Case 3b: ordinary /release keeps bounded 5.0s drain timeout even on a physical env.
        entered_step.clear()
        release_step.clear()
        step_done.clear()
        async with EnvServer(
            lambda: _SlowPhysicalNoStopEnv(fail_close=False),
            host="127.0.0.1",
            port=0,
        ) as srv4:
            entry4 = srv4._pool.envs[0]
            release_timeouts: list[float | None] = []
            orig_wait_idle4 = entry4.wait_idle

            async def _spy_wait_idle4(timeout_s: float | None = None) -> bool:
                release_timeouts.append(timeout_s)
                return await orig_wait_idle4(timeout_s=timeout_s)

            entry4.wait_idle = _spy_wait_idle4  # type: ignore[method-assign]

            async with EnvClient(srv4.url) as client4:
                await client4.reset()
                step_task = asyncio.create_task(client4.step(1))
                assert await asyncio.to_thread(entered_step.wait, 3.0)
                release_step.set()
                await client4.release()
                with contextlib.suppress(Exception):
                    await step_task
                assert release_timeouts == [5.0]

        # Case 4: EnvWorker.close_eval_envs() surfaces first-RPC rollback close() error from pending _eval_future.
        from rlinf.workers.env.env_worker import EnvWorker

        entered_reset.clear()
        stop_event.clear()
        close_calls.clear()
        sync_root = await asyncio.to_thread(
            lambda: EnvClient.launch(_ParkingFailOnStopEnv, num_envs=1).sync()
        )
        try:
            await asyncio.to_thread(sync_root.connect)
            sync_env = sync_root[0]
            worker = object.__new__(EnvWorker)
            worker.eval_env_list = [sync_env]
            worker.should_stop = False
            worker._active_proxy_eval_tasks = {}
            worker.log_info = lambda *_a, **_kw: None
            worker._eval_future = asyncio.get_running_loop().run_in_executor(
                None, sync_env.reset
            )
            assert await asyncio.to_thread(entered_reset.wait, 3.0)
            with pytest.raises(
                RPCError, match="Environment close failed: arm parking failed"
            ):
                await worker.close_eval_envs()
        finally:
            await asyncio.to_thread(sync_root.close)

        # Case 5: Cancelling schedule_deferred_release() propagates CancelledError without running subsequent sb.close().
        from rlinf.envs.serving.server import _EnvState

        close_started = asyncio.Event()
        never_release = asyncio.Event()
        sb_events: list[str] = []

        class _HangingAsyncCloseEnv:
            async def close(self) -> None:
                close_started.set()
                await never_release.wait()

        class _RecordingSandbox:
            async def close(self) -> None:
                sb_events.append("sb_closed")

        async with EnvServer(_ResetAndCloseFailEnv, host="127.0.0.1", port=0) as srv6:
            entry6 = srv6._pool.envs[0]
            entry6.state = _EnvState.RELEASING
            srv6._runtime.schedule_deferred_release(
                entry6,
                env_to_close=_HangingAsyncCloseEnv(),
                env_layers=(),
                sandboxes=(_RecordingSandbox(),),
            )
            deferred_task = next(iter(srv6._runtime.deferred_releases))
            await asyncio.wait_for(close_started.wait(), timeout=3.0)
            deferred_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await deferred_task
            assert sb_events == []
            assert entry6.state is _EnvState.FREE

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Serving extensions: warm on_release, chunk_step, query, group_pinned,
# cancelled-group tombstones, multi-device ProcessSandbox, federated head
# ---------------------------------------------------------------------------


class WarmSessionQueryEnv(Env):
    """Top-level session env testing raw-bytes obs, depth-local query, chunk_step, and on_release."""

    def __init__(self) -> None:
        self.pos = 0
        self.reset_count = 0
        self.release_count = 0
        self.close_count = 0
        self.fail_on_release = False
        self.last_options: dict[str, Any] | None = None
        self._depth_cache: np.ndarray | None = None
        self.pid = os.getpid()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        self.reset_count += 1
        self.pos = int(seed or 0)
        self.last_options = dict(options) if isinstance(options, dict) else None
        self.fail_on_release = bool((options or {}).get("fail_on_release", False))
        self._depth_cache = np.full((4, 4), float(self.pos + 1), dtype=np.float32)
        png_bytes = b"\x89PNG\r\n\x1a\n" + f"pos={self.pos}".encode()
        return (
            {"rgb_png": png_bytes, "pos": self.pos},
            {
                "pid": self.pid,
                "release_count": self.release_count,
                "reset_count": self.reset_count,
                "options": self.last_options,
                "visible_devices_env": {
                    k: v
                    for k, v in os.environ.items()
                    if k.endswith("_VISIBLE_DEVICES") and not k.startswith("RAY_")
                },
            },
        )

    def step(
        self, action: Any
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self.pos += int(action)
        terminated = self.pos >= 5
        return (
            {"pos": self.pos},
            float(action),
            terminated,
            False,
            {"pos": self.pos},
        )

    def query(self, kind: str, **params: Any) -> dict[str, Any]:
        if kind == "backproject":
            assert self._depth_cache is not None
            u = int(params.get("u", 0))
            v = int(params.get("v", 0))
            return {"depth": float(self._depth_cache[v, u]), "pid": self.pid}
        if kind == "stats":
            return {
                "reset_count": self.reset_count,
                "release_count": self.release_count,
                "close_count": self.close_count,
                "has_depth_cache": self._depth_cache is not None,
                "last_options": self.last_options,
                "pid": self.pid,
            }
        raise ValueError(f"Unknown query kind {kind!r}.")

    def on_release(self) -> None:
        self.release_count += 1
        self._depth_cache = None
        if self.fail_on_release:
            raise RuntimeError("on_release boom")

    def close(self) -> None:
        self.close_count += 1


class GroupPinnedWarmSessionEnv(WarmSessionQueryEnv):
    """WarmSessionQueryEnv subclass declaring group_pinned routing via static_spec."""

    @classmethod
    def static_spec(cls, cfg: Any = None) -> dict[str, Any]:
        del cfg
        return {"group_pinned": True, "kind": "rgbd_session"}


class AsyncChunkWarmEnv(Env):
    """Async Env verifying async Env.chunk_step() early stop and async on_release()."""

    def __init__(self) -> None:
        self.pos = 0
        self.release_count = 0

    async def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, int], dict[str, Any]]:
        del options
        self.pos = int(seed or 0)
        return {"pos": self.pos}, {"release_count": self.release_count}

    async def step(
        self, action: Any
    ) -> tuple[dict[str, int], float, bool, bool, dict[str, Any]]:
        await asyncio.sleep(0)
        self.pos += int(action)
        return {"pos": self.pos}, float(action), self.pos >= 4, False, {"pos": self.pos}

    async def on_release(self) -> None:
        await asyncio.sleep(0)
        self.release_count += 1


def test_warm_on_release_chunk_step_query_group_pinned_and_cancelled_group_tombstone():
    # 1. Direct sync + async Env.chunk_step() returns unified 5-tuple with early termination.
    sync_env = WarmSessionQueryEnv()
    sync_env.reset(seed=1)
    obs_c, rews_c, terms_c, truncs_c, infos_c = sync_env.chunk_step([1, 2, 10, 99])
    assert len(obs_c) == 3
    assert obs_c[-1]["pos"] == 14
    assert rews_c == [1.0, 2.0, 10.0]
    assert terms_c == [False, False, True]
    assert truncs_c == [False, False, False]
    assert len(infos_c) == 3
    with pytest.raises(ValueError, match="non-empty"):
        sync_env.chunk_step([])
    with pytest.raises(TypeError, match="sequence of actions"):
        sync_env.chunk_step("not-an-action-list")

    async def _check_async_chunk() -> None:
        async_env = AsyncChunkWarmEnv()
        await async_env.reset(seed=1)
        obs_a, rews_a, terms_a, truncs_a, infos_a = await async_env.chunk_step(
            [1, 3, 100]
        )
        assert len(obs_a) == 2
        assert obs_a[-1]["pos"] == 5
        assert rews_a == [1.0, 3.0]
        assert terms_a == [False, True]
        assert truncs_a == [False, False]
        assert len(infos_a) == 2

    asyncio.run(_check_async_chunk())

    async def _run() -> None:
        # 2. In-process warm on_release, raw bytes obs, depth-local query, and tombstone fencing.
        async with EnvServer(WarmSessionQueryEnv, num_envs=1) as srv:
            async with srv.client() as client:
                await client.connect()
                assert "on_release" not in client.methods
                assert "chunk_step" not in client.methods
                assert "query" in client.methods

                # Client-side group_id conflict check.
                with pytest.raises(ValueError, match="Conflicting group_id"):
                    await client.reset(group_id="g1", options={"group_id": "g2"})

                # Empty/None cancel_group is a no-op and does not poison subsequent resets.
                assert await client.cancel_group("") == 0
                assert await client.cancel_group(None) == 0

                obs0, info0 = await client.reset(seed=2, group_id="ep-1")
                assert isinstance(obs0["rgb_png"], bytes)
                assert obs0["rgb_png"].startswith(b"\x89PNG")
                assert info0["release_count"] == 0

                # Depth stays inside env process; query reads cached depth over /rpc.
                bp = await client.query("backproject", u=1, v=2)
                assert bp["depth"] == pytest.approx(3.0)

                # chunk_step over /chunk_step stops early on termination with 5-tuple contract.
                obs_s, rews_s, terms_s, truncs_s, infos_s = await client.chunk_step(
                    [2, 2, 10]
                )
                assert len(obs_s) == 2
                assert obs_s[-1]["pos"] == 6
                assert rews_s == [2.0, 2.0]
                assert terms_s == [False, True]
                assert truncs_s == [False, False]
                assert len(infos_s) == 2

                # Warm release triggers on_release() without calling close().
                assert await client.release() == 1
                obs1, info1 = await client.reset(seed=0, group_id="ep-2")
                assert obs1["pos"] == 0
                assert info1["release_count"] == 1
                stats = await client.query("stats")
                assert stats["reset_count"] == 2
                assert stats["release_count"] == 1
                assert stats["close_count"] == 0

                # Server-side conflicting group_id vs options["group_id"] raises HTTP 400.
                http = client._get_http_client(srv.url)
                with pytest.raises(RPCError) as bad_gid:
                    await http.post(
                        "/reset",
                        {
                            "client_id": "conflict-check",
                            "group_id": "a",
                            "options": {"group_id": "b"},
                        },
                    )
                assert bad_gid.value.status == 400

                # cancel_group releases the active allocation (running on_release) and rejects
                # late /reset for the cancelled group via both group_id and options["group_id"] with HTTP 410.
                assert await client.cancel_group("ep-2") == 1
                with pytest.raises(RPCError) as late_top:
                    await client.reset(group_id="ep-2")
                assert late_top.value.status == 410
                with pytest.raises(RPCError) as late_opt:
                    await client.reset(options={"group_id": "ep-2"})
                assert late_opt.value.status == 410

                # Failing on_release() retires the warm instance fail-closed (next reset spawns fresh).
                _, info2 = await client.reset(
                    seed=0, group_id="ep-3", options={"fail_on_release": True}
                )
                assert info2["release_count"] == 2
                assert info2["reset_count"] == 3
                assert await client.release() == 1
                _, info_fresh = await client.reset(seed=0, group_id="ep-4")
                assert info_fresh["reset_count"] == 1
                assert info_fresh["release_count"] == 0

        # 3. group_pinned deterministic shard routing & options["group_id"] propagation.
        async with (
            EnvServer(GroupPinnedWarmSessionEnv, num_envs=2) as s0,
            EnvServer(GroupPinnedWarmSessionEnv, num_envs=2) as s1,
        ):
            shard_urls = [s0.url, s1.url]
            async with (
                EnvClient(shard_urls) as c_even_a,
                EnvClient(shard_urls) as c_even_b,
                EnvClient(shard_urls) as c_odd,
            ):
                _, info_ea = await c_even_a.reset(group_id=42)
                _, info_eb = await c_even_b.reset(group_id="42")
                _, info_odd = await c_odd.reset(group_id=43)
                assert c_even_a.url == s0.url
                assert c_even_b.url == s0.url
                assert c_odd.url == s1.url
                assert info_ea["options"] == {"group_id": "42"}
                assert info_eb["options"] == {"group_id": "42"}
                assert info_odd["options"] == {"group_id": "43"}

    asyncio.run(_run())


def test_multi_device_process_sandbox_federated_head_and_load_aware_refresh():
    # 1. Boundary validation & ProcessSandbox(isolate_device=True) config round-trip.
    with pytest.raises(ValueError, match="ProcessSandbox"):
        EnvServer(WarmSessionQueryEnv, num_envs=2, device=["cpu", "cpu"])
    with pytest.raises(TypeError, match="sequence of endpoint URLs"):
        EnvServer.from_endpoints("http://127.0.0.1:8000")
    with pytest.raises(ValueError, match="at least one non-empty"):
        EnvServer.from_endpoints([])

    sb_iso = ProcessSandbox(isolate_device=True)
    assert sb_iso.isolate_device is True
    sb_iso_rt = SandboxRegistry.from_config(sb_iso.to_config())
    assert isinstance(sb_iso_rt, ProcessSandbox)
    assert sb_iso_rt.isolate_device is True
    assert ProcessSandbox().isolate_device is False

    async def _run() -> None:
        # 2. Multi-device ProcessSandbox isolates child processes & runs on_release over IPC.
        async with EnvServer(
            WarmSessionQueryEnv,
            num_envs=2,
            sandbox=ProcessSandbox(isolate_device=True),
            device=["cpu", "cpu"],
        ) as proc_srv:
            async with proc_srv.client() as root:
                assert root._device is None
                h = await root.health()
                assert h["free_envs"] == 2
                assert h["unhealthy_envs"] == 0
                assert h["meta"]["device"] is None
                assert h["meta"]["devices"] == ["cpu", "cpu"]
                assert root.device is None
                assert str(root[0].device) == "cpu"
                assert str(root[1].device) == "cpu"
                assert [e["device"] for e in h["envs"]] == ["cpu", "cpu"]
                assert [e["device"] for e in root.envs] == ["cpu", "cpu"]
                assert "on_release" not in root.methods
                assert "query" in root.methods

                _, info0 = await root[0].reset(seed=3)
                _, info1 = await root[1].reset(seed=4)
                h_after = await root.health()
                assert h_after["meta"]["device"] is None
                assert h_after["meta"]["devices"] == ["cpu", "cpu"]
                assert root.device is None
                pid0, pid1 = info0["pid"], info1["pid"]
                assert pid0 != os.getpid()
                assert pid1 != os.getpid()
                assert pid0 != pid1
                bp0 = await root[0].query("backproject", u=0, v=0)
                assert bp0["depth"] == pytest.approx(4.0)
                assert bp0["pid"] == pid0

                # Releasing env 0 invokes on_release() inside child process without respawning.
                assert await root[0].release() == 1
                _, info0_next = await root[0].reset(seed=1)
                assert info0_next["pid"] == pid0
                assert info0_next["release_count"] == 1
                stats0 = await root[0].query("stats")
                assert stats0["close_count"] == 0

        # 2b. On multi-GPU hosts (CUDA, ROCm, etc.), ProcessSandbox(isolate_device=True)
        # isolates each child's visible-devices env var to its assigned physical GPU.
        if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
            from rlinf.scheduler.hardware.accelerators import (
                AcceleratorType,
                AcceleratorUtil,
            )

            raw_accel = AcceleratorUtil.get_accelerator_type()
            accel_type = (
                raw_accel
                if isinstance(raw_accel, AcceleratorType)
                else AcceleratorType(raw_accel)
            )
            parent_visible = [
                str(v) for v in AcceleratorUtil.get_visible_devices(accel_type)
            ]
            expected_phys = (
                [parent_visible[0], parent_visible[1]]
                if len(parent_visible) >= 2
                else ["0", "1"]
            )
            expected_env_key = next(
                k
                for k in AcceleratorUtil.get_accelerator_env_var(accel_type, ["0"])
                if k.endswith("_VISIBLE_DEVICES") and not k.startswith("RAY_")
            )
            async with EnvServer(
                WarmSessionQueryEnv,
                num_envs=2,
                sandbox=ProcessSandbox(isolate_device=True),
                device=["cuda:0", "cuda:1"],
            ) as gpu_iso_srv:
                async with gpu_iso_srv.client() as gpu_root:
                    assert gpu_root.device is None
                    assert gpu_root[0].device == torch.device("cuda:0")
                    assert gpu_root[1].device == torch.device("cuda:1")
                    _, ginfo0 = await gpu_root[0].reset(seed=0)
                    _, ginfo1 = await gpu_root[1].reset(seed=1)
                    assert (
                        ginfo0["visible_devices_env"].get(expected_env_key)
                        == expected_phys[0]
                    )
                    assert (
                        ginfo1["visible_devices_env"].get(expected_env_key)
                        == expected_phys[1]
                    )
                    assert gpu_iso_srv._pool.envs[0].env._device == "cuda:0"
                    assert gpu_iso_srv._pool.envs[1].env._device == "cuda:0"

        # 3. Ray-free federated head discovery, consistency check, load-aware routing & failover.
        s0 = EnvServer(WarmSessionQueryEnv, num_envs=1)
        s1 = EnvServer(WarmSessionQueryEnv, num_envs=1)
        s_other = EnvServer(CounterEnv, num_envs=1)
        await s0.start()
        await s1.start()
        await s_other.start()
        s0_url = s0.url
        s1_url = s1.url
        head = EnvServer.from_endpoints([s0_url, s1_url])
        try:
            # Mismatched backend env names must fail fast on federated startup.
            bad_head = EnvServer.from_endpoints([s0_url, s_other.url])
            with pytest.raises(ValueError, match="Expected all federated EnvServer"):
                await bad_head.start()

            await head.start()
            async with EnvClient(head.url) as probe:
                head_health = await probe.health()
                assert head_health["status"] == "ok"
                assert head_health["capacity"] == 2
                assert head_health["free_envs"] == 2
                assert len(head_health["shards"]) == 2
                assert {e["url"] for e in head_health["envs"]} == {s0_url, s1_url}

            # Occupy s0 so s1 is the only shard with free_envs == 1.
            async with EnvClient(s0_url) as occupier:
                await occupier.reset(group_id="hold-s0")
                async with EnvClient(head.url) as smart_client:
                    await smart_client.reset(group_id="g-smart")
                    assert smart_client.url == s1_url
                    assert await smart_client.release() == 1
                    assert smart_client._shard_free_envs[s1_url] >= 1

                    # Kill s0 while head & s1 remain healthy.
                    await occupier.close()
                    await s0.close()

                    degraded_health = await smart_client.health()
                    assert degraded_health["status"] == "degraded"
                    assert degraded_health["unreachable_shards"] == [s0_url]
                    # Topology indices remain stable while live free_envs reflects healthy s1.
                    assert degraded_health["capacity"] == 2
                    assert degraded_health["free_envs"] == 1
                    assert [
                        (sh["url"], sh["healthy"]) for sh in degraded_health["shards"]
                    ] == [(s0_url, False), (s1_url, True)]

                    # Fresh connect() keeps strict degraded rejection (HTTP 503).
                    with pytest.raises(RPCError) as degraded_err:
                        async with EnvClient(head.url) as fresh_client:
                            await fresh_client.connect()
                    assert degraded_err.value.status == 503

                    # Live client refreshes topology, marks s0 unhealthy, and routes to surviving s1.
                    await smart_client.refresh()
                    assert [e["url"] for e in smart_client.envs] == [s0_url, s1_url]
                    assert smart_client._unique_shard_urls(include_unhealthy=False) == [
                        s1_url
                    ]
                    await smart_client.reset(group_id="g-survive")
                    assert smart_client.url == s1_url
                    assert await smart_client.cancel_group("g-survive") == 1
        finally:
            await head.close()
            await s0.close()
            await s1.close()
            await s_other.close()

    asyncio.run(_run())


def test_env_cli_serve_backends_and_device_validation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import argparse

    from rlinf.cli.env import EnvCLI

    monkeypatch.setenv("_RLINF_ENV_CLI_DELEGATED", "1")
    parser = argparse.ArgumentParser()
    EnvCLI.register_subparser(parser.add_subparsers(dest="cmd", required=True))

    for bad_argv in (
        ["env", "serve"],
        ["env", "serve", "--config", "a.yaml", "--backends", "http://127.0.0.1:8000"],
        ["env", "serve", "--backends", "http://127.0.0.1:8000", "--cluster"],
        ["env", "serve", "--backends", "http://127.0.0.1:8000", "--device", "cpu"],
        ["env", "serve", "--backends", "http://127.0.0.1:8000", "--idle-timeout", "30"],
        ["env", "serve", "a=1", "--backends", "http://127.0.0.1:8000"],
        ["env", "serve", "--config", "a.yaml", "--device", " , "],
    ):
        args = parser.parse_args(bad_argv)
        out_buf, err_buf = io.StringIO(), io.StringIO()
        rc = EnvCLI.handle(
            args,
            raw_env_args=bad_argv[1:],
            repo_root=tmp_path,
            stream=out_buf,
            err_stream=err_buf,
        )
        assert rc == 2, (bad_argv, err_buf.getvalue())

    captured: dict[str, Any] = {}

    class _FakeServer:
        url = "http://127.0.0.1:9999"
        target_python = None

        def format_banner(self) -> str:
            return "fake-env-server-ready"

        async def serve_forever(self, *, on_ready: Any = None) -> None:
            if callable(on_ready):
                on_ready(self)
            captured["served"] = True

    def _fake_from_endpoints(endpoints, **kwargs):
        captured["endpoints"] = list(endpoints)
        captured["kwargs"] = dict(kwargs)
        return _FakeServer()

    def _fake_from_yaml(config, **kwargs):
        captured["config"] = config
        captured["yaml_kwargs"] = dict(kwargs)
        return _FakeServer()

    monkeypatch.setattr(EnvServer, "from_endpoints", staticmethod(_fake_from_endpoints))
    monkeypatch.setattr(EnvServer, "from_yaml", staticmethod(_fake_from_yaml))

    fed_argv = [
        "env",
        "serve",
        "--backends",
        "http://10.0.0.1:8000",
        "http://10.0.0.2:8000",
        "--port",
        "8100",
    ]
    out_fed, err_fed = io.StringIO(), io.StringIO()
    assert (
        EnvCLI.handle(
            parser.parse_args(fed_argv),
            raw_env_args=fed_argv[1:],
            repo_root=tmp_path,
            stream=out_fed,
            err_stream=err_fed,
        )
        == 0
    )
    assert captured["endpoints"] == ["http://10.0.0.1:8000", "http://10.0.0.2:8000"]
    assert captured["kwargs"]["port"] == 8100
    assert "fake-env-server-ready" in out_fed.getvalue()

    dev_argv = ["env", "serve", "--config", "demo.yaml", "--device", "cuda:0,cuda:1"]
    out_dev, err_dev = io.StringIO(), io.StringIO()
    assert (
        EnvCLI.handle(
            parser.parse_args(dev_argv),
            raw_env_args=dev_argv[1:],
            repo_root=tmp_path,
            stream=out_dev,
            err_stream=err_dev,
        )
        == 0
    )
    assert captured["config"] == "demo.yaml"
    assert captured["yaml_kwargs"]["device"] == ["cuda:0", "cuda:1"]


class OffloadableWarmEnv(WarmSessionQueryEnv):
    """Picklable warm Env with custom on_release and get_state/load_state for offload tests."""

    def get_state(self) -> bytes:
        return f"{self.pos}:{self.reset_count}:{self.release_count}".encode()

    def load_state(self, state: bytes) -> None:
        pos_s, reset_s, rel_s = state.decode().split(":")
        self.pos = int(pos_s)
        self.reset_count = int(reset_s)
        self.release_count = int(rel_s)


class ArrayActionWarmEnv(Env):
    """Env accepting 1D vector actions (numpy/torch) for chunk_step + prepare_actions tests."""

    def __init__(self) -> None:
        self.total = 0.0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        del options
        self.total = float(seed or 0)
        return {"total": self.total}, {}

    def step(
        self, action: Any
    ) -> tuple[dict[str, float], float, bool, bool, dict[str, Any]]:
        delta = float(np.asarray(action).sum())
        self.total += delta
        done = self.total >= 5.0
        return {"total": self.total}, delta, done, False, {"total": self.total}


class DynamicMetaEnv(Env):
    """Env exposing instance-level device, spec(), and cooperative stop once initialized."""

    def __init__(self) -> None:
        self.device = "cpu"
        self.supports_cooperative_stop = True

    def spec(self) -> dict[str, Any]:
        return {"dynamic_tag": "initialized", "obs_dim": 7}

    def request_stop(self) -> None:
        return None

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, int], dict[str, Any]]:
        del options
        return {"seed": int(seed or 0)}, {}

    def step(
        self, action: Any
    ) -> tuple[dict[str, int], float, bool, bool, dict[str, Any]]:
        return {"action": int(action)}, 0.0, False, False, {}


class _IsolatedDeviceMetaEnv(Env):
    """Spawn-safe env reporting child-local cuda:0 under isolated single-GPU ProcessSandbox."""

    def __init__(self, *, emit_cuda_tensor: bool = False) -> None:
        self.device = "cuda:0"
        self._emit_cuda_tensor = emit_cuda_tensor

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        del options
        obs: dict[str, Any] = {"seed": int(seed or 0)}
        if self._emit_cuda_tensor:
            import torch

            obs["tensor"] = torch.tensor([float(seed or 0)], device="cuda:0")
        return obs, {}

    def step(
        self, action: Any
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        return {"action": int(action)}, 0.0, False, False, {}


def test_pr2161_review_regressions(monkeypatch: pytest.MonkeyPatch):
    from rlinf.envs.env import ActionContext
    from rlinf.envs.manifest import EnvManifest
    from rlinf.envs.process.config import ProcessConfig
    from rlinf.envs.serving.inspector import _EnvInspector

    # 1. F2: Env.chunk_step() accepts 1D+ np.ndarray and torch.Tensor, rejects 0D/empty,
    #    and works end-to-end with EnvClient.chunk_step(..., action_context=...).
    arr_env = ArrayActionWarmEnv()
    arr_env.reset(seed=0)
    obs_np, rews_np, terms_np, truncs_np, _ = arr_env.chunk_step(
        np.array([[1.0, 1.0], [2.0, 2.0], [9.0, 9.0]], dtype=np.float32)
    )
    assert len(obs_np) == 2
    assert obs_np[-1]["total"] == pytest.approx(6.0)
    assert rews_np == [pytest.approx(2.0), pytest.approx(4.0)]
    assert terms_np == [False, True]
    assert truncs_np == [False, False]

    arr_env.reset(seed=0)
    obs_pt, rews_pt, terms_pt, _, _ = arr_env.chunk_step(
        torch.tensor([[1.0, 2.0], [1.0, 2.0], [5.0, 5.0]], dtype=torch.float32)
    )
    assert len(obs_pt) == 2
    assert obs_pt[-1]["total"] == pytest.approx(6.0)
    assert rews_pt == [pytest.approx(3.0), pytest.approx(3.0)]
    assert terms_pt == [False, True]

    with pytest.raises(ValueError, match="0D scalar"):
        arr_env.chunk_step(np.array(1.0))
    with pytest.raises(ValueError, match="0D scalar"):
        arr_env.chunk_step(torch.tensor(1.0))
    with pytest.raises(ValueError, match="non-empty"):
        arr_env.chunk_step(np.empty((0, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="non-empty"):
        arr_env.chunk_step(torch.empty((0, 2), dtype=torch.float32))

    # 2. F10: ProcessConfig.isolate_device round-trip & EnvRuntimeManager.resolve_sandbox_mode preservation.
    pcfg = ProcessConfig(num_threads=2, isolate_device=True)
    assert pcfg.isolate_device is True
    assert pcfg.to_dict()["isolate_device"] is True
    assert ProcessConfig.from_dict(pcfg.to_dict()).isolate_device is True
    assert (
        ProcessConfig.resolve(ProcessConfig(), isolate_device=True).isolate_device
        is True
    )
    with pytest.raises(TypeError, match="isolate_device"):
        ProcessConfig(isolate_device="yes")  # type: ignore[arg-type]

    sb_from_cfg = ProcessSandbox.from_process_config(pcfg)
    assert sb_from_cfg.isolate_device is True
    assert (
        ProcessSandbox.from_process_config(
            ProcessConfig(), isolate_device=True
        ).isolate_device
        is True
    )
    sb_offload = sb_from_cfg.with_offload("process_respawn")
    assert sb_offload.isolate_device is True

    manifest_proc = EnvManifest(
        name="warm_proc_iso",
        batched=False,
        sandbox="process",
        loader=WarmSessionQueryEnv,
    )
    srv_yaml_iso = EnvServer.from_manifest(
        manifest_proc,
        num_envs=1,
        env_cfg={"process": {"num_threads": 2, "isolate_device": True}},
    )
    eff_sbs, _, _ = srv_yaml_iso._runtime.resolve_sandboxes_mode(WarmSessionQueryEnv)
    eff_sb = next(iter(eff_sbs.values()))
    assert isinstance(eff_sb, ProcessSandbox)
    assert eff_sb.isolate_device is True
    assert eff_sb.num_threads == 2

    # 3. Zero-torch guard: set_thread_device("cuda:0") does not import torch when absent.
    saved_torch = sys.modules.get("torch")
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    try:
        _EnvInspector.set_thread_device("cuda:0")
        assert "torch" not in sys.modules
    finally:
        if saved_torch is not None:
            sys.modules["torch"] = saved_torch

    async def _run() -> None:
        # 1b. F2 end-to-end: EnvClient.chunk_step with ActionContext on single-instance Env.
        async with EnvServer(ArrayActionWarmEnv, num_envs=1) as arr_srv:
            async with arr_srv.client() as arr_client:
                await arr_client.reset(seed=0)
                obs_r, rews_r, terms_r, truncs_r, _ = await arr_client.chunk_step(
                    torch.tensor([[1.0, 2.0], [2.0, 1.0], [9.0, 9.0]]),
                    action_context=ActionContext(
                        model_type="test",
                        num_action_chunks=3,
                        action_dim=2,
                    ),
                )
                assert len(obs_r) == 2
                assert obs_r[-1]["total"] == pytest.approx(6.0)
                assert rews_r == [pytest.approx(3.0), pytest.approx(3.0)]
                assert terms_r == [False, True]
                assert truncs_r == [False, False]

        # 4. F1 + F4 + F7: Head-only discovery recovery, HTTP 410 no-failover/no-refresh,
        #    409 capacity no-refresh, and group_pinned active client re-routing on new group_id.
        async with (
            EnvServer(GroupPinnedWarmSessionEnv, num_envs=1) as s0,
            EnvServer(GroupPinnedWarmSessionEnv, num_envs=1) as s1,
        ):
            async with EnvServer.from_endpoints([s0.url, s1.url]) as head:
                async with EnvClient(head.url) as client:
                    # F1: Marking every discovered shard unhealthy must NOT fall back to head.url.
                    client._unhealthy_urls = {s0.url, s1.url}
                    assert client._unique_shard_urls(include_unhealthy=False) == []
                    # cancel_group probes real shards (never head.url) and clears healthy shards.
                    assert await client.cancel_group("nonexistent-group") == 0
                    assert client._unhealthy_urls == set()

                    # Marking all shards unhealthy again: reset() triggers refresh() from head.url
                    # instead of posting /reset to head.url (which would 404).
                    client._unhealthy_urls = {s0.url, s1.url}
                    _, info_rec = await client.reset(seed=1, group_id=42)
                    assert client.url == s0.url
                    assert info_rec["options"] == {"group_id": "42"}

                    # F7: Reusing an active unindexed group_pinned client for a new group_id
                    # hashing to another shard automatically releases s0 and routes to s1.
                    _, info_reroute = await client.reset(seed=2, group_id=43)
                    assert client.url == s1.url
                    assert info_reroute["options"] == {"group_id": "43"}
                    assert (await s0._handle_health())["active_envs"] == 0
                    assert (await s1._handle_health())["active_envs"] == 1
                    assert await client.release() == 1

            # F4: Cancelled group returns HTTP 410 and NEVER fails over to another shard,
            # NEVER zeroes _shard_free_envs, and NEVER calls refresh().
            async with (
                EnvServer(WarmSessionQueryEnv, num_envs=1) as p0,
                EnvServer(WarmSessionQueryEnv, num_envs=1) as p1,
            ):
                async with EnvClient([p0.url, p1.url]) as c_f4:
                    # Cancel group "g-dead" only on p0, then force p0 first in candidate order.
                    await c_f4._get_http_client(p0.url).post(
                        "/cancel_group", {"group_id": "g-dead"}
                    )
                    c_f4._rr_counter = 0
                    c_f4._shard_free_envs = {p0.url: 2, p1.url: 1}
                    refresh_calls = 0
                    orig_refresh = c_f4.refresh

                    async def _counting_refresh():
                        nonlocal refresh_calls
                        refresh_calls += 1
                        return await orig_refresh()

                    c_f4.refresh = _counting_refresh  # type: ignore[method-assign]
                    with pytest.raises(RPCError) as f4_err:
                        await c_f4.reset(group_id="g-dead")
                    assert f4_err.value.status == 410
                    assert refresh_calls == 0
                    assert c_f4._shard_free_envs[p0.url] == 2
                    assert (await p1._handle_health())["active_envs"] == 0

                    # Pure capacity-full 409 across all shards must NOT trigger refresh().
                    async with EnvClient(p0.url) as occ0, EnvClient(p1.url) as occ1:
                        await occ0.reset()
                        await occ1.reset()
                        with pytest.raises(RPCError) as cap_err:
                            await c_f4.reset(group_id="g-live")
                        assert cap_err.value.status == 409
                        assert refresh_calls == 0

        # 5. F5: Releasing an offloaded ProcessSandbox(offload="process_respawn") slot keeps it
        #    offloaded without respawning and drops stale saved snapshot state.
        async with EnvServer(
            OffloadableWarmEnv,
            num_envs=1,
            sandbox=ProcessSandbox(offload="process_respawn"),
        ) as offload_srv:
            async with offload_srv.client() as oc:
                _, info_before = await oc.reset(seed=2)
                pid_before = info_before["pid"]
                await oc.step(1)
                await oc.pause()
                proc_env = offload_srv._pool.envs[0].env
                assert proc_env.is_offloaded is True
                assert proc_env.is_alive is False
                assert proc_env.has_saved_state is True

                assert await oc.release() == 1
                assert proc_env.is_offloaded is True
                assert proc_env.is_alive is False
                assert proc_env.has_saved_state is False
                h_off = await oc.health()
                assert h_off["free_envs"] == 1
                assert h_off["paused_envs"] == 1

                # Next reset respawns a fresh child cleanly without stale episode state.
                _, info_after = await oc.reset(seed=0)
                assert info_after["pid"] != pid_before
                assert info_after["reset_count"] == 1
                assert info_after["release_count"] == 0

        # 6. F6: Allocation is confirmed before slow /reset runs, so a reset timeout
        #    leaves deterministic ownership on slow_s0 (no uncertain allocation tracking);
        #    release() cleanly frees slow_s0 before switching to fast_s1, and close_env()
        #    closes the allocated shard directly.
        slow_gate = asyncio.Event()
        slow_entered = asyncio.Event()
        block_first_shard = True

        class _GatedAsyncResetEnv(Env):
            def __init__(self, should_block: bool = False) -> None:
                self._should_block = should_block

            async def reset(self, *, seed=None, options=None):
                del seed, options
                if self._should_block and block_first_shard:
                    slow_entered.set()
                    await slow_gate.wait()
                return {"ok": True}, {}

            async def step(self, action):
                return {"a": action}, 0.0, False, False, {}

        async with (
            EnvServer(
                lambda: _GatedAsyncResetEnv(should_block=True),
                name="gated_reset_env",
                num_envs=1,
            ) as slow_s0,
            EnvServer(
                lambda: _GatedAsyncResetEnv(should_block=False),
                name="gated_reset_env",
                num_envs=1,
            ) as fast_s1,
        ):
            async with EnvClient(
                [slow_s0.url, fast_s1.url], transport="http-json", timeout_s=5.0
            ) as mc:
                # Force slow_s0 first so /allocate succeeds on slow_s0 and /reset times out.
                mc._timeout_s = 0.25
                mc._rr_counter = 0
                mc._shard_free_envs = {slow_s0.url: 2, fast_s1.url: 1}
                with pytest.raises((TimeoutError, asyncio.TimeoutError)):
                    await mc.reset()
                assert slow_entered.is_set()
                assert mc._allocation is not None
                assert mc._allocation.url == slow_s0.url

                # Release gate so slow_s0 finishes reset while mc deterministically owns slow_s0;
                # release() frees slow_s0 and next reset() allocates on fast_s1 cleanly.
                slow_gate.set()
                await asyncio.sleep(0.05)
                assert (await slow_s0._handle_health())["active_envs"] == 1

                mc._timeout_s = 5.0
                assert await mc.release() == 1
                assert (await slow_s0._handle_health())["active_envs"] == 0
                mc._shard_free_envs = {slow_s0.url: 0, fast_s1.url: 2}
                await mc.reset(seed=1)
                assert mc.url == fast_s1.url
                assert (await slow_s0._handle_health())["active_envs"] == 0
                assert (await fast_s1._handle_health())["active_envs"] == 1

            # Also verify close_env() closes the allocated slow_s0 directly after a reset timeout.
            slow_gate.clear()
            slow_entered.clear()
            mc2 = EnvClient(
                [slow_s0.url, fast_s1.url], transport="http-json", timeout_s=5.0
            )
            await mc2.connect()
            mc2._timeout_s = 0.25
            mc2._rr_counter = 0
            mc2._shard_free_envs = {slow_s0.url: 2, fast_s1.url: 1}
            with pytest.raises((TimeoutError, asyncio.TimeoutError)):
                await mc2.reset()
            slow_gate.set()
            await asyncio.sleep(0.05)
            assert (await slow_s0._handle_health())["active_envs"] == 1
            mc2._timeout_s = 5.0
            await mc2.close_env()
            assert (await slow_s0._handle_health())["active_envs"] == 0

        # 7. F8: Degraded multi-seed refresh preserves env_table length & global_index, and
        #    meta merge never lets an uninitialized shard clobber an initialized shard's meta.
        dm0 = EnvServer(DynamicMetaEnv, num_envs=1)
        dm1 = EnvServer(DynamicMetaEnv, num_envs=1)
        await dm0.start()
        await dm1.start()
        dm0_url = dm0.url
        dm1_url = dm1.url
        try:
            # Initialize only dm0 so dm1 stays uninitialized (spec={}, device=None, coop=False).
            async with dm0.client() as init0:
                await init0.reset()
                await init0.release()

            async with EnvServer.from_endpoints([dm0_url, dm1_url]) as meta_head:
                async with EnvClient(meta_head.url) as head_c:
                    assert head_c.spec == {"dynamic_tag": "initialized", "obs_dim": 7}
                    assert head_c.supports_cooperative_stop is True
                    assert str(head_c.device) == "cpu"

            async with EnvClient([dm0_url, dm1_url]) as direct_c:
                assert len(direct_c.envs) == 2
                assert direct_c.spec == {"dynamic_tag": "initialized", "obs_dim": 7}
                assert direct_c.supports_cooperative_stop is True
                assert str(direct_c.device) == "cpu"

                # Kill dm0 and refresh direct multi-seed client: env_table must NOT shrink
                # and client[1] must continue routing to dm1 without IndexError or drift.
                await dm0.close()
                await direct_c.refresh()
                assert len(direct_c.envs) == 2
                assert [e["url"] for e in direct_c.envs] == [dm0_url, dm1_url]
                assert [e["global_index"] for e in direct_c.envs] == [0, 1]
                assert dm0_url in direct_c._unhealthy_urls
                assert direct_c.spec == {"dynamic_tag": "initialized", "obs_dim": 7}
                assert direct_c.supports_cooperative_stop is True
                obs_dm1, _ = await direct_c[1].reset(seed=7)
                assert obs_dm1 == {"seed": 7}
        finally:
            await dm0.close()
            await dm1.close()

        # 8a. Multi-device indexed child views (root[i]) and direct env_index clients
        #     expose their bound instance's assigned device while root.device stays None.
        async with EnvServer(
            WarmSessionQueryEnv,
            num_envs=2,
            sandbox=ProcessSandbox(isolate_device=True),
            device=["cuda:0", "cuda:1"],
        ) as md_srv:
            async with md_srv.client() as md_root:
                assert md_root.device is None
                assert md_root[0].device == torch.device("cuda:0")
                assert md_root[1].device == torch.device("cuda:1")
                await md_root[0].refresh()
                assert md_root[0].device == torch.device("cuda:0")
            async with md_srv.client(env_index=1) as md_direct:
                assert md_direct.device == torch.device("cuda:1")

        # 8b. Transient POST /release failure retains _allocation so subsequent
        #     close()/release()/reset() retries cleanly, while shard-unavailable errors
        #     clear _allocation instead of pinning dead URLs.
        async with EnvServer(WarmSessionQueryEnv, num_envs=1) as rel_srv:
            rc = EnvClient(rel_srv.url, transport="http-json")
            await rc.connect()
            await rc.reset(seed=1)
            assert rc._allocation is not None
            assert rc._allocation.url == rel_srv.url

            http_rc = rc._get_http_client(rel_srv.url)
            orig_post = http_rc.post
            fail_once = {"release": True}

            async def _flaky_release_post(path, payload=None, *, timeout_s=None):
                if path == "/release" and fail_once["release"]:
                    fail_once["release"] = False
                    raise TimeoutError("transient release timeout")
                return await orig_post(path, payload, timeout_s=timeout_s)

            http_rc.post = _flaky_release_post  # type: ignore[method-assign]
            with pytest.raises(TimeoutError, match="transient release timeout"):
                await rc.release()
            assert rc._allocation is not None
            assert rc._allocation.url == rel_srv.url
            assert (await rel_srv._handle_health())["active_envs"] == 1

            # Subsequent close() retries releasing the retained allocation cleanly.
            await rc.close()
            assert rc._allocation is None
            assert (await rel_srv._handle_health())["active_envs"] == 0

            # Subsequent reset() reuses the retained allocation without double-allocating.
            rc2 = EnvClient(rel_srv.url, transport="http-json")
            try:
                await rc2.connect()
                await rc2.reset(seed=2)
                http_rc2 = rc2._get_http_client(rel_srv.url)
                orig_post2 = http_rc2.post
                fail_once2 = {"release": True}

                async def _flaky_release_post2(path, payload=None, *, timeout_s=None):
                    if path == "/release" and fail_once2["release"]:
                        fail_once2["release"] = False
                        raise TimeoutError("transient release timeout")
                    return await orig_post2(path, payload, timeout_s=timeout_s)

                http_rc2.post = _flaky_release_post2  # type: ignore[method-assign]
                with pytest.raises(TimeoutError, match="transient release timeout"):
                    await rc2.release()
                assert rc2._allocation is not None
                assert (await rel_srv._handle_health())["active_envs"] == 1

                await rc2.reset(seed=3)
                assert rc2._allocation is not None
                assert (await rel_srv._handle_health())["active_envs"] == 1
            finally:
                await rc2.close()
            assert (await rel_srv._handle_health())["active_envs"] == 0

            # Shard-unavailable release error clears _allocation without pinning dead URLs.
            rc3 = EnvClient(rel_srv.url, transport="http-json")
            try:
                await rc3.connect()
                await rc3.reset(seed=4)
                http_rc3 = rc3._get_http_client(rel_srv.url)
                orig_post3 = http_rc3.post

                async def _down_release_post(path, payload=None, *, timeout_s=None):
                    if path == "/release":
                        raise ConnectionError("shard unreachable")
                    return await orig_post3(path, payload, timeout_s=timeout_s)

                http_rc3.post = _down_release_post  # type: ignore[method-assign]
                with pytest.raises(ConnectionError, match="shard unreachable"):
                    await rc3.release()
                assert rc3._allocation is None
            finally:
                await rc3.close()

        # 9a. Indexed child views (root[i]) sync _unhealthy_urls, _shard_free_envs, and
        #     _ordered_shard_urls from _root_client on refresh(), so reset() recovers
        #     after a transient shard error when the shard stays at the same URL.
        async with (
            EnvServer(WarmSessionQueryEnv, num_envs=1) as view_s0,
            EnvServer(WarmSessionQueryEnv, num_envs=1) as view_s1,
        ):
            async with EnvServer.from_endpoints([view_s0.url, view_s1.url]) as v_head:
                async with EnvClient(v_head.url, transport="http-json") as v_root:
                    view0 = v_root[0]
                    http_v0 = view0._get_http_client(view_s0.url)
                    orig_v0_post = http_v0.post
                    fail_once_v0 = {"allocate": True}

                    async def _flaky_view0_post(path, payload=None, *, timeout_s=None):
                        if path == "/allocate" and fail_once_v0["allocate"]:
                            fail_once_v0["allocate"] = False
                            raise ConnectionError("shard restarted")
                        return await orig_v0_post(path, payload, timeout_s=timeout_s)

                    http_v0.post = _flaky_view0_post  # type: ignore[method-assign]
                    obs_v0, _ = await view0.reset(seed=9)
                    assert obs_v0["pos"] == 9
                    assert view0.url == view_s0.url
                    assert view0._unhealthy_urls == set()
                    assert view0._ordered_shard_urls == v_root._ordered_shard_urls
                    assert view0._shard_free_envs == {view_s0.url: 0, view_s1.url: 1}
                    await view0.refresh()
                    assert view0._shard_free_envs == v_root._shard_free_envs

        # 9b. Single non-zero device under ProcessSandbox(isolate_device=True) keeps
        #     the server's logical device in meta["device"] instead of child-local cuda:0.
        has_two_gpus = torch.cuda.is_available() and torch.cuda.device_count() >= 2
        async with EnvServer(
            functools.partial(_IsolatedDeviceMetaEnv, emit_cuda_tensor=has_two_gpus),
            num_envs=1,
            sandbox=ProcessSandbox(isolate_device=True),
            device="cuda:1",
        ) as iso_single_srv:
            async with iso_single_srv.client() as iso_c:
                assert iso_c.device == torch.device("cuda:1")
                obs_iso, _ = await iso_c.reset(seed=5)
                assert obs_iso["seed"] == 5
                assert iso_c.device == torch.device("cuda:1")
                assert "devices" not in iso_c._meta
                assert iso_c[0].device == torch.device("cuda:1")
                if has_two_gpus:
                    assert obs_iso["tensor"].device == torch.device("cuda:1")
            async with EnvClient(iso_single_srv.url) as iso_c_new:
                assert iso_c_new.device == torch.device("cuda:1")
                assert iso_c_new[0].device == torch.device("cuda:1")

    asyncio.run(_run())


def test_explicit_allocate_and_separated_execution_lifecycle() -> None:
    """Verify explicit /allocate separation, idempotent allocation, and fork failure cleanup."""

    class _FailOnSecondLoadEnv(Env):
        def __init__(self) -> None:
            self.val = 0

        def reset(self, *, seed: int | None = None, options: Any = None):
            del options
            self.val = int(seed or 0)
            return {"val": self.val}, {}

        def step(self, action: Any):
            self.val += int(action)
            return {"val": self.val}, 0.0, False, False, {}

        def get_state(self) -> dict[str, int]:
            return {"val": self.val}

        def load_state(self, state: dict[str, int]) -> None:
            if state["val"] == -1:
                raise RuntimeError("branch hydration failed")
            self.val = int(state["val"])

    async def _run() -> None:
        # 1. Raw /reset and /step require an explicit /allocate first (HTTP 404).
        async with EnvServer(CounterEnv, num_envs=2) as srv:
            async with srv.client() as c1, srv.client() as c2:
                http = c1._get_http_client(srv.url)
                with pytest.raises(RPCError) as no_alloc_reset:
                    await http.post("/reset", {"client_id": "unallocated"})
                assert no_alloc_reset.value.status == 404
                with pytest.raises(RPCError) as no_alloc_step:
                    await http.post("/step", {"client_id": "unallocated", "action": 1})
                assert no_alloc_step.value.status == 404

                # Explicit allocate() is idempotent and reserves the instance before reset().
                assert await c1.allocate(group_id="g-explicit") is c1
                assert c1.env_index == 0
                assert await c1.allocate(group_id="g-explicit") is c1
                assert len(srv._pool.allocations) == 1
                assert (await c1.health())["active_envs"] == 1

                # Calling reset() after allocate() runs directly on the reserved instance.
                obs, _ = await c1.reset(seed=10)
                assert obs == {"pos": 10}
                assert c1.env_index == 0

                # Second client allocates the other free instance.
                await c2.allocate()
                assert c2.env_index == 1
                assert len(srv._pool.allocations) == 2

                assert await c1.release() == 1
                assert c1.env_index is None
                assert len(srv._pool.allocations) == 1

                # F5: unknown match_num_envs is ignored rather than causing HTTP 500.
                batch_reply = await http.post(
                    "/allocate",
                    {"client_ids": ["b-extra"], "match_num_envs": "not-an-int"},
                )
                assert len(batch_reply["allocations"]) == 1
                assert await http.post("/release", {"client_id": "b-extra"}) == {
                    "released": 1
                }

        # 2. Fork failure releases all batch-allocated branches cleanly while preserving parent.
        async with EnvServer(_FailOnSecondLoadEnv, num_envs=3) as fork_srv:
            async with fork_srv.client() as parent:
                await parent.reset(seed=-1)
                with pytest.raises(RuntimeError, match="branch hydration failed"):
                    await parent.fork(2)
                assert len(fork_srv._pool.allocations) == 1
                assert fork_srv._pool.envs[0].is_active is True
                assert fork_srv._pool.envs[1].is_free is True
                assert fork_srv._pool.envs[2].is_free is True
                # Parent allocation remains usable after failed fork.
                obs_ok, _ = await parent.reset(seed=5)
                assert obs_ok == {"val": 5}
                b0, b1 = await parent.fork(2)
                assert (await b0.step(1))[0] == {"val": 6}
                assert (await b1.step(2))[0] == {"val": 7}
                await b0.close()
                await b1.close()

        # 3. F3 + heartbeat cleanup: explicit allocate() re-tags group_id, enforces 410,
        #    recovers after server-side reclamation, and release() stops _heartbeat_task.
        async with EnvServer(CounterEnv, num_envs=2, idle_timeout_s=5.0) as retag_srv:
            async with retag_srv.client() as c, retag_srv.client() as other:
                await c.allocate(group_id="g1")
                assert c._heartbeat_task is not None
                await c.reset(seed=1)
                # Re-tag existing allocation to g2 via explicit allocate().
                await c.allocate(group_id="g2")
                assert retag_srv._pool.allocations[c.client_id].group_id == "g2"
                assert await other.cancel_group("g1") == 0
                assert await other.cancel_group("g2") == 1
                assert retag_srv._pool.allocations == {}

                # Re-allocating into cancelled g2 fails with HTTP 410.
                with pytest.raises(RPCError) as cancelled_err:
                    await c.allocate(group_id="g2")
                assert cancelled_err.value.status == 410

                # Another client takes env[0]; explicit allocate(group_id="g3") detects
                # reclamation + 409 on env[0] and cleanly allocates free env[1].
                await other.allocate(group_id="g-other")
                assert other.env_index == 0
                await c.allocate(group_id="g3")
                assert c.env_index == 1
                obs3, _ = await c.reset(seed=3)
                assert obs3 == {"pos": 3}

                # release() stops the background heartbeat task.
                assert await c.release() == 1
                assert c._heartbeat_task is None

        # 4. F1a: close() racing an in-flight /allocate on root[0] must not leak the slot.
        alloc_entered = asyncio.Event()
        alloc_release = asyncio.Event()
        close_race_srv = EnvServer(CounterEnv, num_envs=1)
        orig_alloc = close_race_srv._handle_allocate

        async def _gated_allocate(payload: Any) -> dict[str, Any]:
            alloc_entered.set()
            await alloc_release.wait()
            return await orig_alloc(payload)

        close_race_srv._handle_allocate = _gated_allocate  # type: ignore[method-assign]
        async with close_race_srv:
            async with close_race_srv.client() as root:
                child = root[0]
                alloc_task = asyncio.create_task(child.allocate())
                try:
                    await asyncio.wait_for(alloc_entered.wait(), timeout=3.0)
                    await child.close()
                finally:
                    alloc_release.set()
                with pytest.raises(RuntimeError, match="closed"):
                    await alloc_task
                assert child._closed is True
                assert child._allocation is None
                assert close_race_srv._pool.allocations == {}
                assert close_race_srv._pool.envs[0].is_free is True

        # 5. F1b: Concurrent 404 reset() retries on a multi-shard client do not orphan shards.
        async with (
            EnvServer(CounterEnv, num_envs=1) as s0,
            EnvServer(CounterEnv, num_envs=1) as s1,
        ):
            async with EnvClient([s0.url, s1.url]) as multi_c:
                await multi_c.reset(seed=1)
                # Reclaim on server side behind the client's back.
                await multi_c.cancel_group("noop")
                for srv_i in (s0, s1):
                    async with srv_i._pool.lock:
                        srv_i._pool.detach_client_locked(multi_c.client_id)
                res_a, res_b = await asyncio.gather(
                    multi_c.reset(seed=10),
                    multi_c.reset(seed=20),
                )
                assert res_a[0]["pos"] in (10, 20)
                assert res_b[0]["pos"] in (10, 20)
                total_allocs = len(s0._pool.allocations) + len(s1._pool.allocations)
                assert total_allocs == 1

        # 6. F2a: root.close() racing fork() Phase 3 releases all allocated branches cleanly.
        fork_entered = asyncio.Event()
        fork_release = asyncio.Event()

        class _GatedForkEnv(Env):
            def reset(self, *, seed: int | None = None, options: Any = None):
                del seed, options
                return {"v": 0}, {}

            def step(self, action: Any):
                return {"v": int(action)}, 0.0, False, False, {}

            async def get_state(self) -> dict[str, int]:
                fork_entered.set()
                await fork_release.wait()
                return {"v": 0}

            def load_state(self, state: dict[str, int]) -> None:
                del state

        async with EnvServer(_GatedForkEnv, num_envs=3) as fork_close_srv:
            root_c = EnvClient(fork_close_srv.url)
            await root_c.connect()
            child0 = root_c[0]
            await child0.reset()
            fork_task = asyncio.create_task(child0.fork(2))
            try:
                await asyncio.wait_for(fork_entered.wait(), timeout=3.0)
                await root_c.close()
                with pytest.raises(Exception):
                    await fork_task
            finally:
                fork_release.set()
            assert fork_close_srv._pool.allocations == {}
            assert all(e.is_free for e in fork_close_srv._pool.envs)

        # 7. F2b: Cooperative stop during fork() translates 499 to KeyboardInterrupt and releases branches.
        stop_entered = threading.Event()
        stop_requested = threading.Event()

        class _StoppableForkEnv(Env):
            def reset(self, *, seed: int | None = None, options: Any = None):
                del seed, options
                return {"v": 1}, {}

            def step(self, action: Any):
                return {"v": int(action)}, 0.0, False, False, {}

            def request_stop(self) -> None:
                stop_requested.set()

            def get_state(self) -> dict[str, int]:
                stop_entered.set()
                assert stop_requested.wait(timeout=3.0)
                raise KeyboardInterrupt("stopped during fork")

            def load_state(self, state: dict[str, int]) -> None:
                del state

        async with EnvServer(_StoppableForkEnv, num_envs=2) as stop_fork_srv:
            async with stop_fork_srv.client() as sc:
                await sc.reset()

                async def _send_stop() -> None:
                    assert await asyncio.to_thread(stop_entered.wait, 3.0)
                    await sc.stop()

                stopper = asyncio.create_task(_send_stop())
                with pytest.raises(KeyboardInterrupt, match="stopped during fork"):
                    await sc.fork(1)
                await stopper
                assert len(stop_fork_srv._pool.allocations) == 1
                assert stop_fork_srv._pool.envs[1].is_free is True

        # 8. F4: fork() from indexed view and recursive fork preserve device and seed metadata.
        class _StateMetaEnv(Env):
            def reset(self, *, seed: int | None = None, options: Any = None):
                del seed, options
                return {"v": 0}, {}

            def step(self, action: Any):
                return {"v": int(action)}, 0.0, False, False, {}

            def get_state(self) -> dict[str, int]:
                return {"v": 0}

            def load_state(self, state: dict[str, int]) -> None:
                del state

        async with EnvServer(
            _StateMetaEnv,
            num_envs=3,
            device=["cpu", "cuda:0", "cuda:1"],
            sandbox=ProcessSandbox(isolate_device=False),
            shard=ShardConfig(seed_offset=10, total_num_processes=3),
        ) as meta_srv:
            async with meta_srv.client() as meta_root:
                view0 = meta_root[0]
                await view0.reset()
                (b1,) = await view0.fork(1)
                assert b1.env_index == 1
                assert str(b1.device) == "cuda:0"
                assert b1.envs[0]["seed_offset"] == 11
                assert b1.envs[0]["total_num_processes"] == 3
                (b2,) = await b1.fork(1)
                assert b2.env_index == 2
                assert str(b2.device) == "cuda:1"
                assert b2.envs[0]["seed_offset"] == 12
                assert b2.envs[0]["total_num_processes"] == 3
                await b2.close()
                await b1.close()

        # 9. Round-2 F1a: close() racing in-flight http-json /allocate on multi-shard
        #    must release the committed allocation and never repopulate _shared_clients.
        s0_committed = asyncio.Event()
        s0_reply_gate = asyncio.Event()
        s0_r2 = EnvServer(CounterEnv, num_envs=1)
        orig_s0_alloc = s0_r2._handle_allocate

        async def _commit_then_pause_alloc(payload: Any) -> dict[str, Any]:
            res = await orig_s0_alloc(payload)
            s0_committed.set()
            await s0_reply_gate.wait()
            return res

        s0_r2._handle_allocate = _commit_then_pause_alloc  # type: ignore[method-assign]
        async with s0_r2, EnvServer(CounterEnv, num_envs=1) as s1_r2:
            c_r2 = EnvClient([s0_r2.url, s1_r2.url], transport="http-json")
            await c_r2.connect()
            alloc_r2_task = asyncio.create_task(c_r2.allocate())
            try:
                await asyncio.wait_for(s0_committed.wait(), timeout=3.0)
                await c_r2.close()
            finally:
                s0_reply_gate.set()
            with pytest.raises(RuntimeError, match="closed"):
                await alloc_r2_task
            assert s0_r2._pool.allocations == {}
            assert s1_r2._pool.allocations == {}
            assert c_r2._shared_clients == {}

        # 10. Round-2 F1b: _release_remote_ids() falls back to a temporary HTTPClient
        #     when root.close() closes cached mid-loop across both auto and http-json.
        for transport_mode in ("auto", "http-json"):
            b0_entered = asyncio.Event()
            b0_gate = asyncio.Event()
            rel_srv = EnvServer(CounterEnv, num_envs=2)
            orig_rel = rel_srv._handle_release

            async def _gated_release(
                payload: Any,
                _orig: Any = orig_rel,
                _entered: asyncio.Event = b0_entered,
                _gate: asyncio.Event = b0_gate,
            ) -> dict[str, Any]:
                if isinstance(payload, dict) and payload.get("client_id") == "fb-0":
                    _entered.set()
                    await _gate.wait()
                return await _orig(payload)

            rel_srv._handle_release = _gated_release  # type: ignore[method-assign]
            async with rel_srv:
                rc = EnvClient(rel_srv.url, transport=transport_mode)
                await rc.connect()
                http_rc = rc._get_http_client(rel_srv.url)
                await http_rc.post("/allocate", {"client_ids": ["fb-0", "fb-1"]})
                assert len(rel_srv._pool.allocations) == 2
                rel_task = asyncio.create_task(
                    rc._release_remote_ids(rel_srv.url, ("fb-0", "fb-1"))
                )
                try:
                    await asyncio.wait_for(b0_entered.wait(), timeout=3.0)
                    await rc.close()
                finally:
                    b0_gate.set()
                await rel_task
                assert rel_srv._pool.allocations == {}
                assert all(e.is_free for e in rel_srv._pool.envs)

        # 11. Round-2 F1c: concurrent close() calls coalesce and wait for slow on_release().
        on_rel_entered = asyncio.Event()
        on_rel_gate = asyncio.Event()

        class _SlowReleaseEnv(Env):
            def reset(self, *, seed: int | None = None, options: Any = None):
                del seed, options
                return {"v": 0}, {}

            def step(self, action: Any):
                return {"v": int(action)}, 0.0, False, False, {}

            async def on_release(self) -> None:
                on_rel_entered.set()
                await on_rel_gate.wait()

        async with EnvServer(_SlowReleaseEnv, num_envs=1) as coal_srv:
            coal_c = EnvClient(coal_srv.url)
            await coal_c.connect()
            await coal_c.reset()
            close1 = asyncio.create_task(coal_c.close())
            await asyncio.wait_for(on_rel_entered.wait(), timeout=3.0)
            close2 = asyncio.create_task(coal_c.close())
            await asyncio.sleep(0.05)
            assert not close2.done()
            assert coal_srv._pool.envs[0].is_free is False
            on_rel_gate.set()
            await asyncio.gather(close1, close2)
            assert coal_srv._pool.envs[0].is_free is True

    asyncio.run(_run())

    # 3. SyncEnvClient.allocate() exposes the identical explicit allocation contract.
    with EnvClient.launch(CounterEnv, num_envs=1).sync() as sync_c:
        assert sync_c.allocate() is sync_c
        assert sync_c.env_index == 0
        obs, _ = sync_c.reset(seed=4)
        assert obs == {"pos": 4}
        assert sync_c.release() == 1
        assert sync_c.env_index is None


def _install_fake_docker_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, fail_port: bool = False
) -> Path:
    """Install a fake ``docker`` CLI on PATH to test ContainerSandbox at the process edge."""
    bin_dir = tmp_path / ("fakebin_fail" if fail_port else "fakebin_ok")
    bin_dir.mkdir(exist_ok=True)
    log_file = tmp_path / ("rm_fail.log" if fail_port else "rm_ok.log")
    cid = "cid-port-fail" if fail_port else "cid-port-ok"
    port_body = (
        'sys.stderr.write("no port mapped\\n"); sys.exit(1)'
        if fail_port
        else 'print("127.0.0.1:41001" if sys.argv[3] == "8000/tcp" else "127.0.0.1:41002")'
    )
    script = bin_dir / "docker"
    script.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "cmd = sys.argv[1] if len(sys.argv) > 1 else ''\n"
        "if cmd == 'info':\n"
        "    print('26.1.0')\n"
        "elif cmd == 'run':\n"
        f"    print({cid!r})\n"
        "elif cmd == 'port':\n"
        f"    {port_body}\n"
        "elif cmd == 'rm':\n"
        f"    with pathlib.Path({str(log_file)!r}).open('a') as f:\n"
        "        f.write(sys.argv[-1] + '\\n')\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    return log_file


def test_sandbox_ports_and_container_port_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Sandbox.ports validation, Local/Bwrap/Nono checks, and ContainerSandbox CLI port mapping."""
    from rlinf.envs.sandbox import (
        BwrapSandbox,
        ContainerSandbox,
        LocalSandbox,
        NonoSandbox,
        SandboxSpec,
    )

    with pytest.raises(ValueError, match="Expected port in"):
        SandboxSpec(instance_id="bad-port", ports={"http": 0})
    with pytest.raises(ValueError, match="Expected port in"):
        SandboxSpec(instance_id="bad-port-hi", ports={"http": 70000})
    with pytest.raises(ValueError, match="Invalid"):
        SandboxSpec(instance_id="bad-name", ports={"../evil": 8080})

    sb_local = LocalSandbox(ports={"api": 8080, "metrics": 9090})
    assert sb_local.to_config()["ports"] == {"api": 8080, "metrics": 9090}
    cloned_local = LocalSandbox.from_config(sb_local.to_config())

    c_net_on = ContainerSandbox(
        image="python:3.11-slim",
        ports={"http": 8000, "db": 5432},
        network=True,
        publish_host="0.0.0.0",
    )
    assert c_net_on.to_config()["publish_host"] == "0.0.0.0"
    cmd = c_net_on.build_run_command(
        cli="docker",
        image="python:3.11-slim",
        workdir=Path("/tmp/ws-test"),
        spec=SandboxSpec(instance_id="c-on", ports={"http": 8000, "db": 5432}),
        network=True,
        env_vars={},
    )
    assert "0.0.0.0::8000" in cmd and "0.0.0.0::5432" in cmd
    cmd_v6 = ContainerSandbox(
        image="python:3.11-slim", ports={"http": 8000}, network=True, publish_host="::1"
    ).build_run_command(
        cli="docker",
        image="python:3.11-slim",
        workdir=Path("/tmp/ws-test"),
        spec=SandboxSpec(instance_id="c-v6", ports={"http": 8000}),
        network=True,
        env_vars={},
    )
    assert "[::1]::8000" in cmd_v6
    assert (
        ContainerSandbox._parse_published_port_line(
            "0.0.0.0:41001", fallback_host="::1"
        )
        == "[::1]:41001"
    )
    assert (
        ContainerSandbox._parse_published_port_line(
            "0.0.0.0:41001", fallback_host="[::]"
        )
        == "127.0.0.1:41001"
    )

    async def _run():
        await cloned_local.start()
        assert cloned_local.endpoints == {
            "api": "127.0.0.1:8080",
            "metrics": "127.0.0.1:9090",
        }
        await cloned_local.close()
        assert cloned_local.endpoints == {}

        for sb in (
            BwrapSandbox(ports={"api": 8080}, network=False),
            NonoSandbox(ports={"api": 8080}, network=False),
        ):
            with pytest.raises(ValueError, match="cannot expose ports"):
                await sb.start()

        manifest = EnvManifest(name="port_test", image="python:3.11-slim")
        ok_log = _install_fake_docker_cli(tmp_path, monkeypatch, fail_port=False)
        c_ok = ContainerSandbox(
            image="python:3.11-slim", ports={"http": 8000, "db": 5432}, network=True
        )
        await c_ok.start(manifest)
        assert c_ok.endpoints == {"http": "127.0.0.1:41001", "db": "127.0.0.1:41002"}
        await c_ok.close()
        assert c_ok.endpoints == {}
        assert "cid-port-ok" in ok_log.read_text(encoding="utf-8").splitlines()

        fail_log = _install_fake_docker_cli(tmp_path, monkeypatch, fail_port=True)
        c_fail = ContainerSandbox(
            image="python:3.11-slim", ports={"http": 8000}, network=True
        )
        with pytest.raises(RuntimeError, match="Failed resolving published port"):
            await c_fail.start(manifest)
        assert "cid-port-fail" in fail_log.read_text(encoding="utf-8").splitlines()
        assert c_fail.endpoints == {}

    asyncio.run(_run())


class _MultiSandboxAppDbEnv(AgentEnv):
    """Multi-sandbox AgentEnv exercising app + db roles, endpoints, @tool, and fork state."""

    max_clients = 1
    required_sandboxes = ("app", "db")

    def __init__(self) -> None:
        self.expected_token = "ok"

    async def setup(self, sample: dict[str, Any]) -> dict[str, Any]:
        self.expected_token = str(sample.get("token", "ok"))
        await self.sandboxes["db"].put_file(
            "seed.txt", f"{self.expected_token}\n".encode("utf-8")
        )
        await self.sandboxes["app"].put_file(
            "config.txt", f"db={self.endpoints['db'].get('pg', '')}\n".encode("utf-8")
        )
        return {"prompt": f"Copy {self.expected_token} into app/out.txt"}

    @tool
    async def read_db_seed(self) -> str:
        """Read the seeded value from the database sandbox."""
        return (await self.sandboxes["db"].get_file("seed.txt")).decode("utf-8").strip()

    @tool(name="write_app_output", description="Write text into app/out.txt.")
    async def write_output(self, content: str, repeat: int = 1) -> str:
        text = content * repeat
        await self.sandboxes["app"].put_file("out.txt", text.encode("utf-8"))
        return f"wrote {len(text)} bytes"

    @tool
    def failing_tool(self, reason: str) -> str:
        """Raise an error to test MCP isError reporting."""
        raise RuntimeError(f"boom: {reason}")

    @tool
    def lookup_key(self, key: str) -> str:
        """Raise KeyError inside a tool body to verify MCP returns isError=True."""
        return {"present": "ok"}[key]

    async def evaluate(self, sample: dict[str, Any] | None = None) -> EvalResult:
        del sample
        try:
            actual = (
                (await self.sandboxes["app"].get_file("out.txt"))
                .decode("utf-8")
                .strip()
            )
        except FileNotFoundError:
            return EvalResult(reward=0.0, success=False, info={"reason": "missing"})
        ok = actual == self.expected_token
        return EvalResult(
            reward=1.0 if ok else 0.0, success=ok, info={"actual": actual}
        )

    def get_state(self) -> dict[str, str]:
        return {"expected_token": self.expected_token}

    def load_state(self, state: dict[str, str]) -> None:
        self.expected_token = str(state["expected_token"])


class _SingleSandboxCodeRLVREnv(AgentEnv):
    """Single-sandbox Code RLVR AgentEnv without fork state hooks."""

    max_clients = 1
    required_sandboxes = ("code",)

    def __init__(self) -> None:
        self.tests_code = "assert solve(2, 3) == 5\n"

    async def setup(self, sample: dict[str, Any]) -> str:
        self.tests_code = str(sample.get("tests", "assert solve(2, 3) == 5\n"))
        return str(sample.get("prompt", "Implement solve(a, b) in solution.py"))

    @tool
    async def write_solution(self, code: str) -> str:
        """Write Python source into solution.py."""
        await self.sandboxes["code"].put_file("solution.py", code.encode("utf-8"))
        return "saved"

    async def evaluate(self, sample: dict[str, Any] | None = None) -> EvalResult:
        tests = str((sample or {}).get("tests", self.tests_code))
        runner = f"from solution import *\n{tests}\nprint('PASS')\n"
        res = await self.sandboxes["code"].exec(
            [sys.executable, "-c", runner], timeout_s=10.0
        )
        passed = res.exit_code == 0 and "PASS" in res.stdout
        return EvalResult(reward=1.0 if passed else 0.0, success=passed)


def test_agent_env_contract_and_atomic_rollback():
    """AgentEnv sandbox_mode contract (HOST/NONE/INJECT) and atomic multi-sandbox rollback."""
    from rlinf.envs import AgentEnv, LocalSandbox, ProcessSandbox, SandboxMode, tool

    with pytest.raises(TypeError, match="must not declare"):

        class _BadAgentInit(AgentEnv):
            required_sandboxes = ("code",)

            def __init__(self, sandboxes: Any) -> None:
                self.x = sandboxes

            async def setup(self, sample: dict[str, Any]) -> Any:
                return sample

            async def evaluate(self, sample: dict[str, Any] | None = None) -> float:
                return 0.0

    with pytest.raises(TypeError, match="cannot set sandbox_mode"):

        class _ConflictingModeEnv(AgentEnv):
            sandbox_mode = SandboxMode.HOST
            required_sandboxes = ("desktop",)

            def setup(self, sample: dict[str, Any]) -> Any:
                return sample

            def evaluate(self, sample: dict[str, Any] | None = None) -> float:
                return 0.0

    # M2: Catch classic missing-comma string typo in required_sandboxes and validate sandbox_mode.
    with pytest.raises(TypeError, match="sequence of role name"):

        class _StrReqTypoEnv(AgentEnv):
            required_sandboxes = "app"  # type: ignore[assignment]

            def setup(self, sample: dict[str, Any]) -> Any:
                return sample

            def evaluate(self, sample: dict[str, Any] | None = None) -> float:
                return 0.0

    with pytest.raises(TypeError, match="must be a SandboxMode"):

        class _BadModeEnv(AgentEnv):
            sandbox_mode = "bogus"  # type: ignore[assignment]

            def setup(self, sample: dict[str, Any]) -> Any:
                return sample

            def evaluate(self, sample: dict[str, Any] | None = None) -> float:
                return 0.0

    class _StrInjectModeEnv(AgentEnv):
        sandbox_mode = "inject"  # type: ignore[assignment]

        def setup(self, sample: dict[str, Any]) -> Any:
            return sample

        def evaluate(self, sample: dict[str, Any] | None = None) -> float:
            return 0.0

    assert _StrInjectModeEnv.sandbox_mode is SandboxMode.INJECT
    assert _StrInjectModeEnv._sandbox_init_param == "sandboxes"

    class _DefaultHostAgentEnv(AgentEnv):
        def __init__(self) -> None:
            self.value = 0

        def setup(self, sample: dict[str, Any]) -> dict[str, Any]:
            self.value = int(sample.get("start", 1))
            return {"value": self.value}

        @tool
        def add(self, delta: int) -> int:
            """Add delta to value."""
            self.value += delta
            return self.value

        def evaluate(self, sample: dict[str, Any] | None = None) -> float:
            del sample
            return float(self.value)

    class _NoSandboxAgentEnv(AgentEnv):
        sandbox_mode = SandboxMode.NONE

        def setup(self, sample: dict[str, Any]) -> str:
            return str(sample.get("q", ""))

        def evaluate(self, sample: dict[str, Any] | None = None) -> float:
            del sample
            return 1.0

    assert _DefaultHostAgentEnv.sandbox_mode is SandboxMode.HOST
    assert _MultiSandboxAppDbEnv.sandbox_mode is SandboxMode.INJECT
    assert _NoSandboxAgentEnv.sandbox_mode is SandboxMode.NONE

    # Default HOST-mode AgentEnv rejects injected sandboxes but runs in-process or under ProcessSandbox.
    with pytest.raises(ValueError, match="required_sandboxes"):
        _DefaultHostAgentEnv.resolve_sandboxes({"default": LocalSandbox()})
    assert _DefaultHostAgentEnv.resolve_sandboxes(None) == ({}, SandboxMode.NONE)
    _, proc_mode = _DefaultHostAgentEnv.resolve_sandboxes({"default": ProcessSandbox()})
    assert proc_mode is SandboxMode.HOST
    with pytest.raises(ValueError, match="SandboxMode.NONE"):
        _NoSandboxAgentEnv.resolve_sandboxes({"default": ProcessSandbox()})

    async def _run_host_agent() -> None:
        async with EnvServer(_DefaultHostAgentEnv, num_envs=1) as host_srv:
            async with host_srv.client() as hc:
                obs, info = await hc.reset(options={"start": 10})
                assert obs == {"value": 10} and info == {}
                assert [t["function"]["name"] for t in hc.openai_tools] == ["add"]
                assert await hc.call_tool("add", {"delta": 5}) == 15
                step_obs, _, _, _, _ = await hc.step(
                    {"tool": "add", "arguments": '{"delta": 2}'}
                )
                assert step_obs == 17
                assert (await hc.evaluate()).reward == 17.0
                with pytest.raises(Exception, match="no injected sandboxes"):
                    await hc.step({"command": "echo hi"})

    asyncio.run(_run_host_agent())

    with pytest.raises(TypeError, match="not sandbox="):
        _MultiSandboxAppDbEnv(sandbox=LocalSandbox())  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="missing required sandbox roles"):
        _MultiSandboxAppDbEnv(sandboxes={"app": LocalSandbox()})

    direct_env = _MultiSandboxAppDbEnv(
        sandboxes={"app": LocalSandbox(), "db": LocalSandbox()}
    )
    assert not hasattr(direct_env, "sandbox")
    assert set(direct_env.sandboxes.keys()) == {"app", "db"}

    started_roles: list[str] = []
    closed_roles: list[str] = []

    class _TrackingLocalSandbox(LocalSandbox):
        name = "tracking_local_rollback"

        def __init__(
            self, *, tag: str = "ok", fail_start: bool = False, **kw: Any
        ) -> None:
            super().__init__(**kw)
            self.tag = tag
            self.fail_start = fail_start

        def to_config(self) -> dict[str, Any]:
            return {
                **super().to_config(),
                "tag": self.tag,
                "fail_start": self.fail_start,
            }

        async def start(self, manifest: Any = None, spec: Any = None) -> None:
            if self.fail_start:
                raise RuntimeError(f"intentional start failure for {self.tag}")
            await super().start(manifest, spec)
            started_roles.append(self.tag)

        async def close(self) -> None:
            was_started = self.is_started
            await super().close()
            if was_started:
                closed_roles.append(self.tag)

    async def _run():
        async with EnvServer(
            _MultiSandboxAppDbEnv,
            num_envs=1,
            sandbox={
                "app": _TrackingLocalSandbox(tag="app"),
                "db": _TrackingLocalSandbox(tag="db", fail_start=True),
            },
        ) as fail_srv:
            async with fail_srv.client() as c_fail:
                with pytest.raises(RPCError, match="intentional start failure for db"):
                    await c_fail.reset(options={"token": "x"})
            assert started_roles == ["app"]
            assert closed_roles == ["app"]

    asyncio.run(_run())


def test_agent_env_multi_sandbox_lifecycle_fork_and_group_views():
    """Warm pool, per-role ops, fork, cancel_group, close_env cleanup, and default_group_id on views."""
    from rlinf.envs import LocalSandbox

    async def _run():
        async with EnvServer(
            _MultiSandboxAppDbEnv,
            num_envs=4,
            warm_size=2,
            sandbox={
                "app": LocalSandbox(ports={"http": 8080}),
                "db": LocalSandbox(ports={"pg": 5432}),
            },
        ) as srv:
            assert srv.warm_count == 2
            async with srv.client() as c:
                obs, info = await c.reset(
                    options={"token": "alpha"}, group_id="g-multi"
                )
                assert "alpha" in obs["prompt"]
                assert c.endpoints == {
                    "app": {"http": "127.0.0.1:8080"},
                    "db": {"pg": "127.0.0.1:5432"},
                }
                assert info["endpoints"] == c.endpoints
                assert "setup" not in srv.allowed_methods

                with pytest.raises(RPCError, match="multiple sandboxes"):
                    await c.exec(["echo", "hi"])

                seed_bytes = await c.get_file("seed.txt", sandbox="db")
                assert seed_bytes.decode("utf-8").strip() == "alpha"
                await c.put_file("out.txt", seed_bytes, sandbox="app")
                res_app = await c.exec(["cat", "out.txt"], sandbox="app")
                assert res_app.exit_code == 0 and res_app.stdout.strip() == "alpha"
                assert (await c.evaluate()).success is True

                b0, b1 = await c.fork(2)
                try:
                    assert b0.endpoints == c.endpoints
                    assert b0.mcp_url is not None and b0.client_id in b0.mcp_url
                    await b0.put_file("out.txt", b"wrong\n", sandbox="app")
                    assert (await b0.evaluate()).success is False
                    assert (await b1.evaluate()).success is True
                finally:
                    await b0.close()
                    await b1.close()

                sleep_task = asyncio.create_task(
                    c.exec(
                        [sys.executable, "-c", "import time; time.sleep(30)"],
                        sandbox="app",
                    )
                )
                await asyncio.sleep(0.25)
                assert await c.cancel_group("g-multi") == 1
                with pytest.raises(RPCError):
                    await asyncio.wait_for(sleep_task, timeout=3.0)

            # close_env() clears cached endpoints, tools, and mcp_url.
            c_close = srv.client()
            await c_close.connect()
            await c_close.reset(options={"token": "close_clear"})
            assert c_close.endpoints and c_close.tools and c_close.mcp_url is not None
            await c_close.close_env()
            assert c_close.endpoints == {} and c_close.tools == ()
            assert c_close.mcp_url is None

            # default_group_id propagates through indexed views (client[0]).
            async with EnvClient(srv.url, default_group_id="grp-bound") as root_c:
                await root_c.connect()
                view = root_c[0]
                await view.reset(options={"token": "bound"})
                assert await root_c.cancel_group("grp-bound") == 1

        with EnvClient.launch(
            _MultiSandboxAppDbEnv,
            num_envs=1,
            sandbox={
                "app": LocalSandbox(ports={"http": 8081}),
                "db": LocalSandbox(ports={"pg": 5433}),
            },
        ).sync() as sync_env:
            sync_env.reset(options={"token": "sync_tok"})
            assert sync_env.endpoints["db"] == {"pg": "127.0.0.1:5433"}
            seed_val = (
                sync_env.get_file("seed.txt", sandbox="db").decode("utf-8").strip()
            )
            sync_env.put_file("out.txt", seed_val, sandbox="app")
            assert sync_env.evaluate().success is True

    asyncio.run(_run())


def test_agent_env_yaml_and_installer(tmp_path: Path):
    """Multi-sandbox YAML/compression, explicit blueprint codec, EnvInstaller artifacts, and fork fail-fast."""
    import json

    from rlinf.envs import (
        BwrapSandbox,
        EnvInstaller,
        EnvRegistry,
        LocalSandbox,
        SandboxRegistry,
        register_env,
    )
    from rlinf.envs.sandbox.base import ArtifactRef

    reg_name = f"appdb_yaml_{uuid.uuid4().hex[:8]}"
    register_env(reg_name, sandbox={"app": "local", "db": "local"}, override=True)(
        _MultiSandboxAppDbEnv
    )
    art_sb_name = f"image_art_sb_{uuid.uuid4().hex[:8]}"

    class _ImageArtifactSandbox(LocalSandbox):
        def prepare(self, manifest: EnvManifest, env_dir: Path) -> ArtifactRef:
            del manifest
            return ArtifactRef(
                path=env_dir / "img_marker",
                image="app:v1",
                metadata={"driver": "custom"},
            )

    SandboxRegistry.register(art_sb_name, _ImageArtifactSandbox)

    async def _run():
        try:
            # Explicit blueprint codec preserves role names including "type",
            # and EnvManifest.from_dict rejects null sandbox entries.
            payload = SandboxRegistry.serialize_blueprints(
                {"type": LocalSandbox(ports={"http": 8000}), "db": LocalSandbox()}
            )
            restored = SandboxRegistry.deserialize_blueprints(payload)
            assert isinstance(restored, dict) and set(restored) == {"type", "db"}
            assert restored["type"].ports == {"http": 8000}
            with pytest.raises(ValueError, match="non-empty sandbox type"):
                EnvManifest.from_dict({"name": "bad_null_sb", "sandbox": {"app": None}})

            installer = EnvInstaller(env_dir=tmp_path / "inst")
            plan = installer.resolve_plan(reg_name)
            assert plan.manifest.sandbox == {"app": "local", "db": "local"}
            assert (await installer.verify(reg_name)).passed is True

            # Public install() persists per-role sandbox metadata and image in registry.json.
            plan_art = installer.resolve_plan(
                reg_name,
                sandbox={"app": _ImageArtifactSandbox(), "db": LocalSandbox()},
            )
            record, _ = installer.install(plan_art, verify=False)
            assert record.sandbox == {"app": art_sb_name, "db": "local"}
            reg_data = json.loads(
                (tmp_path / "inst" / "registry.json").read_text(encoding="utf-8")
            )
            env_entry = reg_data["envs"][reg_name]
            assert env_entry["artifact"]["image"] == "app:v1"
            assert set(env_entry["artifact"]["metadata"]["sandboxes"].keys()) == {
                "app",
                "db",
            }

            yaml_map = tmp_path / "multi_map.yaml"
            yaml_map.write_text(
                textwrap.dedent(
                    f"""
                    sandboxes:
                      webapp: {{type: local, ports: {{http: 8000}}}}
                      postgres: {{type: local, ports: {{pg: 5432}}}}
                    env:
                      transport_compression: lz4
                      train:
                        env_type: {reg_name}
                        total_num_envs: 2
                        sandbox: {{app: webapp, db: postgres}}
                    """
                ),
                encoding="utf-8",
            )
            async with EnvServer.from_yaml(yaml_map, split="train") as y_srv:
                assert y_srv.compression == "lz4"
                async with EnvClient(y_srv.url, transport="http-frame") as yc:
                    await yc.reset(options={"token": "from_yaml"})
                    assert yc.endpoints["app"] == {"http": "127.0.0.1:8000"}
                    assert yc.endpoints["db"] == {"pg": "127.0.0.1:5432"}
        finally:
            EnvRegistry.unregister(reg_name)
            SandboxRegistry.unregister(art_sb_name)

        # AgentEnv without get_state/load_state fails fast on fork().
        code_sb: Sandbox = (
            BwrapSandbox() if BwrapSandbox.probe().available else LocalSandbox()
        )
        async with EnvServer(
            _SingleSandboxCodeRLVREnv, num_envs=2, sandbox=code_sb
        ) as code_srv:
            async with code_srv.client() as cc:
                await cc.reset(options={"tests": "assert solve(6, 7) == 42"})
                await cc.step(
                    {
                        "tool": "write_solution",
                        "arguments": {"code": "def solve(a, b):\n    return a * b\n"},
                    }
                )
                assert (await cc.evaluate()).success is True
                with pytest.raises(RPCError, match="get_state"):
                    await cc.fork(1)

    asyncio.run(_run())


def test_tool_decorator_schema_and_binding():
    """@tool JSON Schema, Annotated/Args descriptions, OpenAI conversion, ToolResult, and MRO shadowing."""
    import base64
    from typing import Annotated, Literal

    from rlinf.envs import (
        AgentEnv,
        ToolArgumentError,
        ToolResult,
        ToolSpec,
        local_only,
        tool,
    )

    class _SchemaEnv(AgentEnv):
        async def setup(self, sample: dict[str, Any]) -> str:
            return str(sample)

        async def evaluate(self, sample: dict[str, Any] | None = None) -> float:
            return 1.0

        @tool
        async def search(
            self,
            query: Annotated[str, "Inline query description"],
            limit: int = 5,
            mode: Literal["fast", "full"] = "fast",
            opt_mode: Literal["fast", "full"] | None = None,
            tags: list[Annotated[str, "tag item"]] | None = None,
        ) -> list[str]:
            """Search items by query.

            Returns matching records ranked by relevance.

            Args:
                query: Fallback docstring description overridden by Annotated.
                limit (int): Maximum number of results
                    returned per call.
                mode: Search depth mode.
            """
            return [query, str(limit), mode, str(opt_mode), str(tags)]

        @tool
        @staticmethod
        def static_add(a: int, b: int) -> int:
            """Add two integers."""
            return a + b

        @tool
        @classmethod
        def cls_name(cls, prefix: str = "") -> str:
            """Return prefixed class name."""
            return f"{prefix}{cls.__name__}"

        @tool
        def flex(self, a: int, **extra: Any) -> dict[str, Any]:
            """Accept arbitrary keyword options."""
            return {"a": a, **extra}

        @tool
        def bare_containers(self, items: list, cfg: dict) -> int:
            """Process bare list and dict containers.

            Args:
                items: Input items.
                cfg: Config mapping.

            Trailing paragraph outside Args must not attach to cfg.
            """
            return len(items) + len(cfg)

    by_name = {spec.name: spec for spec in ToolSpec.collect(_SchemaEnv)}
    assert set(by_name) == {
        "search",
        "static_add",
        "cls_name",
        "flex",
        "bare_containers",
    }
    bare_props = by_name["bare_containers"].input_schema["properties"]
    assert bare_props["items"] == {
        "type": "array",
        "items": {},
        "description": "Input items.",
    }
    assert bare_props["cfg"] == {
        "type": "object",
        "description": "Config mapping.",
    }
    search_spec = by_name["search"]
    assert search_spec.description == (
        "Search items by query.\n\nReturns matching records ranked by relevance."
    )
    assert search_spec.input_schema["required"] == ["query"]
    assert search_spec.input_schema["properties"]["query"] == {
        "type": "string",
        "description": "Inline query description",
    }
    assert search_spec.input_schema["properties"]["limit"] == {
        "type": "integer",
        "description": "Maximum number of results returned per call.",
        "default": 5,
    }
    assert search_spec.input_schema["properties"]["mode"] == {
        "enum": ["fast", "full"],
        "type": "string",
        "description": "Search depth mode.",
        "default": "fast",
    }
    assert search_spec.input_schema["properties"]["opt_mode"] == {
        "anyOf": [
            {"enum": ["fast", "full"], "type": "string"},
            {"type": "null"},
        ],
        "default": None,
    }
    assert search_spec.input_schema["properties"]["tags"] == {
        "type": ["array", "null"],
        "items": {"type": "string"},
        "default": None,
    }
    # OpenAI function schema round-trip.
    openai_dict = search_spec.to_openai_dict()
    assert openai_dict["type"] == "function"
    assert openai_dict["function"]["name"] == "search"
    assert openai_dict["function"]["parameters"] == search_spec.input_schema
    round_trip = ToolSpec.from_openai_dict(openai_dict)
    assert round_trip.name == "search"
    assert round_trip.description == search_spec.description
    assert round_trip.input_schema == search_spec.input_schema

    # Argument normalization (mapping, JSON string, empty/None, invalid JSON).
    assert ToolSpec.normalize_arguments('{"query": "hi", "limit": 2}') == {
        "query": "hi",
        "limit": 2,
    }
    assert ToolSpec.normalize_arguments("  ") == {}
    assert ToolSpec.normalize_arguments(None) == {}
    with pytest.raises(ToolArgumentError, match="Invalid JSON"):
        ToolSpec.normalize_arguments("{bad json", tool_name="search")
    with pytest.raises(ToolArgumentError, match="Expected JSON object"):
        ToolSpec.normalize_arguments("[1, 2]", tool_name="search")

    # ToolResult formatting helpers: raw-byte multi-image blocks + optional RL step metadata.
    text_res = ToolResult.from_value({"k": 1})
    assert text_res.to_text() == '{"k": 1}'
    assert text_res.to_message(tool_call_id="call_1", name="lookup") == {
        "role": "tool",
        "content": '{"k": 1}',
        "tool_call_id": "call_1",
        "name": "lookup",
    }
    img_res = ToolResult.image(b"png", text="cam0", structured_content={"w": 64})
    assert img_res.content[1]["data"] == b"png"
    assert img_res.raw_images() == [b"png"]
    assert ToolResult.from_dict(img_res.to_dict()) == img_res
    img_msg = img_res.to_message()
    assert img_msg["role"] == "tool" and isinstance(img_msg["content"], list)
    assert img_msg["content"][0] == {"type": "text", "text": "cam0"}
    assert img_msg["content"][1]["type"] == "image_url"
    assert img_msg["content"][1]["image_url"]["url"] == (
        f"data:image/png;base64,{base64.b64encode(b'png').decode('ascii')}"
    )

    multi_res = ToolResult.images(
        [b"left", b"right"],
        mime_type=["image/png", "image/jpeg"],
        text="dual",
        reward=0.75,
        terminated=True,
        truncated=False,
        info={"progress_score": 0.75},
    )
    assert multi_res.raw_images() == [b"left", b"right"]
    assert ToolResult.from_dict(multi_res.to_dict()) == multi_res
    assert ToolResult.from_value(multi_res, is_error=True).reward == 0.75
    mcp_multi = multi_res.to_mcp_dict()
    assert "reward" not in mcp_multi and "terminated" not in mcp_multi
    assert "truncated" not in mcp_multi and "info" not in mcp_multi
    assert mcp_multi["content"][1]["data"] == base64.b64encode(b"left").decode("ascii")
    assert mcp_multi["content"][2]["mimeType"] == "image/jpeg"
    assert ToolResult.from_dict(mcp_multi).raw_images() == [b"left", b"right"]
    with pytest.raises(ValueError, match="mime_type sequence"):
        ToolResult.images([b"a", b"b"], mime_type=["image/png"])
    with pytest.raises(TypeError, match=r"ToolResult\.image\(\)"):
        ToolResult.images(b"single_png")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"ToolResult\.image\(\)"):
        ToolResult.images("single_b64")  # type: ignore[arg-type]

    assert by_name["static_add"].input_schema["required"] == ["a", "b"]
    assert by_name["cls_name"].input_schema["properties"] == {
        "prefix": {"type": "string", "default": ""}
    }
    assert "additionalProperties" not in by_name["flex"].input_schema
    by_name["flex"].validate_arguments({"a": 1, "z": 2})
    with pytest.raises(ToolArgumentError):
        by_name["search"].validate_arguments({"unknown": 1})

    class _OverrideWithoutToolEnv(_SchemaEnv):
        async def search(self, query: str) -> list[str]:  # type: ignore[override]
            return [query]

    assert "search" not in {s.name for s in ToolSpec.collect(_OverrideWithoutToolEnv)}

    class _PosOnlyEnv(AgentEnv):
        async def setup(self, sample: dict[str, Any]) -> str:
            return ""

        async def evaluate(self, sample: dict[str, Any] | None = None) -> float:
            return 0.0

        @tool
        def bad_pos(self, x: int, /) -> int:
            return x

    with pytest.raises(TypeError, match="positional-only"):
        ToolSpec.collect(_PosOnlyEnv)

    with pytest.raises(ValueError, match="cannot combine @tool with @local_only"):

        class _BadComboEnv(AgentEnv):
            async def setup(self, sample: dict[str, Any]) -> str:
                return ""

            async def evaluate(self, sample: dict[str, Any] | None = None) -> float:
                return 0.0

            @tool
            @local_only
            def secret(self) -> str:
                return "x"


def test_mcp_streamable_http_protocol():
    """Live MCP Streamable HTTP (2025-03-26) routing, error semantics, batching, and DELETE ownership."""
    from rlinf.envs import AgentEnv, LocalSandbox, SandboxMode
    from rlinf.envs.mcp import MCPDispatcher
    from rlinf.scheduler.connection.http import HTTPResponse, HTTPServer

    assert HTTPServer._response_to_rpc_envelope(
        HTTPResponse(
            200,
            {"Content-Type": "application/json; charset=utf-8"},
            b'{"ok": 1}',
        )
    ) == {"__ok__": {"ok": 1}}

    class _NoToolsEnv(AgentEnv):
        sandbox_mode = SandboxMode.INJECT

        async def setup(self, sample: dict[str, Any]) -> str:
            return "no tools"

        async def evaluate(self, sample: dict[str, Any] | None = None) -> float:
            return 1.0

    async def _run():
        async with EnvServer(_NoToolsEnv, num_envs=1, sandbox=LocalSandbox()) as nt_srv:
            async with nt_srv.client() as nt_c:
                await nt_c.reset()
                assert nt_c.tools == () and nt_c.mcp_url is None

        async with EnvServer(
            _MultiSandboxAppDbEnv,
            num_envs=2,
            sandbox={"app": LocalSandbox(), "db": LocalSandbox()},
        ) as srv:
            async with srv.client() as env, aiohttp.ClientSession() as http:
                await env.reset(options={"token": "mcp_secret"})
                mcp_url = env.mcp_url
                assert mcp_url == f"{srv.url}/mcp/{env.client_id}"

                # Unknown session -> 404 even on initialize.
                async with http.post(
                    f"{srv.url}/mcp/nonexistent-client",
                    json={"jsonrpc": "2.0", "id": 0, "method": "initialize"},
                ) as resp:
                    assert resp.status == 404

                # initialize, notification (202), ID-bearing notifications/* (-32601), ping, tools/list.
                async with http.post(
                    mcp_url,
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {},
                    },
                ) as resp:
                    assert (await resp.json())["result"][
                        "protocolVersion"
                    ] == MCPDispatcher.PROTOCOL_VERSION
                async with http.post(
                    mcp_url,
                    json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                ) as resp:
                    assert resp.status == 202
                async with http.post(
                    mcp_url,
                    json={"jsonrpc": "2.0", "id": 11, "method": "notifications/x"},
                ) as resp:
                    assert (await resp.json())["error"]["code"] == -32601
                async with http.post(
                    mcp_url, json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
                ) as resp:
                    assert {
                        t["name"] for t in (await resp.json())["result"]["tools"]
                    } == {
                        "read_db_seed",
                        "write_app_output",
                        "failing_tool",
                        "lookup_key",
                    }

                # tools/call chaining + runtime RuntimeError & KeyError -> isError=True.
                async with http.post(
                    mcp_url,
                    json={
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {"name": "read_db_seed", "arguments": {}},
                    },
                ) as resp:
                    seed_text = (await resp.json())["result"]["content"][0]["text"]
                    assert seed_text == "mcp_secret"
                async with http.post(
                    mcp_url,
                    json={
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {
                            "name": "write_app_output",
                            "arguments": {"content": seed_text, "repeat": 1},
                        },
                    },
                ) as resp:
                    assert (await resp.json())["result"]["isError"] is False
                for req_id, name, args in (
                    (6, "failing_tool", {"reason": "bad"}),
                    (60, "lookup_key", {"key": "missing"}),
                ):
                    async with http.post(
                        mcp_url,
                        json={
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "method": "tools/call",
                            "params": {"name": name, "arguments": args},
                        },
                    ) as resp:
                        assert (await resp.json())["result"]["isError"] is True

                # Bad kwargs & unknown tool -> JSON-RPC -32602; batch skips notifications.
                for req_id, name, args in (
                    (61, "write_app_output", {"unknown_arg": 1}),
                    (7, "does_not_exist", {}),
                ):
                    async with http.post(
                        mcp_url,
                        json={
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "method": "tools/call",
                            "params": {"name": name, "arguments": args},
                        },
                    ) as resp:
                        assert (await resp.json())["error"]["code"] == -32602
                async with http.post(
                    mcp_url,
                    json=[
                        {"jsonrpc": "2.0", "id": 8, "method": "ping"},
                        {"jsonrpc": "2.0", "method": "notifications/initialized"},
                        {"jsonrpc": "2.0", "id": 9, "method": "tools/list"},
                    ],
                ) as resp:
                    assert [item["id"] for item in await resp.json()] == [8, 9]

                # DELETE returns 204 without dropping allocation so evaluate() succeeds.
                async with http.delete(mcp_url) as resp:
                    assert resp.status == 204
                assert (await env.evaluate()).success is True

            # Closed client session returns HTTP 404.
            async with aiohttp.ClientSession() as http2:
                async with http2.post(
                    mcp_url, json={"jsonrpc": "2.0", "id": 10, "method": "tools/list"}
                ) as resp:
                    assert resp.status == 404

    asyncio.run(_run())


class _ProcessHostedToolEnv(AgentEnv):
    """Module-level HOST-mode AgentEnv for verifying @tool + ToolResult across ProcessSandbox IPC."""

    def __init__(self) -> None:
        self.mode = "idle"
        self.extra_enabled = False

    def setup(self, sample: dict[str, Any]) -> dict[str, Any]:
        self.mode = str(sample.get("mode", "ready"))
        self.extra_enabled = False
        return {"mode": self.mode}

    def evaluate(self, sample: dict[str, Any] | None = None) -> float:
        del sample
        return 1.0

    async def step(self, action: Any):
        if isinstance(action, dict) and action.get("enable_extra"):
            self.extra_enabled = True
            return {"mode": self.mode}, 0.0, False, False, {}
        return await super().step(action)

    def list_tools(self):
        from rlinf.envs import ToolSpec

        specs = list(ToolSpec.collect(self))
        if self.extra_enabled:
            specs.append(
                ToolSpec(
                    name="capture_camera",
                    description="Capture an RGB frame.",
                    input_schema={"type": "object", "properties": {}},
                    annotations={"readOnlyHint": True},
                )
            )
        return tuple(specs)

    def call_tool(self, name: str, arguments: dict[str, Any] | str | None = None):
        from rlinf.envs import ToolResult

        if name == "capture_camera" and self.extra_enabled:
            return ToolResult.image(
                b"\x89PNG\r\n",
                mime_type="image/png",
                text=f"mode={self.mode}",
                structured_content={"mode": self.mode},
            )
        return super().call_tool(name, arguments)

    @tool(
        annotations={"readOnlyHint": True},
        output_schema={
            "type": "object",
            "properties": {"mode": {"type": "string"}},
        },
    )
    def get_mode(self) -> dict[str, str]:
        """Return current mode."""
        return {"mode": self.mode}

    @tool
    def crash_child(self) -> str:
        """Crash the subprocess worker to test infra error propagation."""
        os._exit(137)


def test_env_tools_dynamic_multimodal_and_process_sandbox():
    """@tool metadata, dynamic list_tools/call_tool, ToolResult, EnvClient tool API, and ProcessSandbox."""
    import base64

    from rlinf.envs import (
        ProcessSandbox,
        ToolArgumentError,
        ToolResult,
        ToolSpec,
        tool,
    )
    from rlinf.scheduler.connection.http import RPCError

    class _PlainToolEnv(Env):
        def __init__(self) -> None:
            self.count = 0

        def reset(
            self, *, seed: int | None = None, options: dict[str, Any] | None = None
        ):
            del seed, options
            self.count = 0
            return {"count": 0}, {}

        def step(self, action: Any):
            self.count += int(action)
            return {"count": self.count}, 0.0, False, False, {}

        @tool(
            annotations={"readOnlyHint": True, "idempotentHint": True},
            output_schema={
                "type": "object",
                "properties": {"value": {"type": "integer"}},
            },
        )
        def read_count(self) -> dict[str, Any]:
            """Read counter with a payload containing a 'content' key."""
            return {"value": self.count, "content": "plain-dict-field"}

    class _DynamicToolkitEnv(Env):
        def __init__(self) -> None:
            self.mounted: dict[str, ToolSpec] = {}
            self.last_target: str | None = None

        def reset(
            self, *, seed: int | None = None, options: dict[str, Any] | None = None
        ):
            del seed, options
            self.mounted = {
                "inspect_scene": ToolSpec(
                    name="inspect_scene",
                    description="Capture a camera observation.",
                    input_schema={
                        "type": "object",
                        "properties": {"camera": {"type": "string"}},
                        "required": ["camera"],
                    },
                    annotations={"readOnlyHint": True},
                )
            }
            self.last_target = None
            return {"mounted": sorted(self.mounted)}, {}

        def step(self, action: Any):
            if isinstance(action, dict) and "mount" in action:
                name = str(action["mount"])
                self.mounted[name] = ToolSpec(
                    name=name,
                    description=f"Dynamic tool {name}.",
                    input_schema={
                        "type": "object",
                        "properties": {"target": {"type": "string"}},
                        "required": ["target"],
                    },
                )
            return {"mounted": sorted(self.mounted)}, 0.0, False, False, {}

        def list_tools(self) -> tuple[ToolSpec, ...]:
            return tuple(self.mounted.values())

        def call_tool(
            self, name: str, arguments: dict[str, Any] | str | None = None
        ) -> Any:
            args = ToolSpec.normalize_arguments(arguments, tool_name=name)
            if name not in self.mounted:
                raise ToolArgumentError(f"Unknown dynamic tool {name!r}.")
            if name == "inspect_scene":
                cam = str(args.get("camera", "front"))
                return ToolResult.image(
                    b"fake-png-bytes",
                    mime_type="image/png",
                    text=f"frame from {cam}",
                    structured_content={"camera": cam, "objects": ["cup"]},
                )
            if name == "grasp":
                self.last_target = str(args["target"])
                return ToolResult.text(
                    f"grasped {self.last_target}",
                    structured_content={"target": self.last_target},
                )
            return ToolResult.text("error", is_error=True)

    async def _run():
        # 1. Plain unsandboxed Env with @tool annotations/output_schema and dict non-collision.
        async with EnvServer(_PlainToolEnv, num_envs=1) as plain_srv:
            async with plain_srv.client() as env, aiohttp.ClientSession() as http:
                await env.reset()
                assert env.mcp_url == f"{plain_srv.url}/mcp/{env.client_id}"
                assert len(env.tools) == 1
                assert env.tools[0]["annotations"] == {
                    "readOnlyHint": True,
                    "idempotentHint": True,
                }
                assert env.tools[0]["outputSchema"] == {
                    "type": "object",
                    "properties": {"value": {"type": "integer"}},
                }
                async with http.post(
                    env.mcp_url,
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                ) as resp:
                    listed = (await resp.json())["result"]["tools"]
                    assert listed[0]["annotations"]["readOnlyHint"] is True
                    assert listed[0]["outputSchema"]["type"] == "object"
                await env.step(3)
                async with http.post(
                    env.mcp_url,
                    json={
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {"name": "read_count", "arguments": {}},
                    },
                ) as resp:
                    call_res = (await resp.json())["result"]
                    assert call_res["isError"] is False
                    assert len(call_res["content"]) == 1
                    assert call_res["content"][0]["type"] == "text"
                    assert "plain-dict-field" in call_res["content"][0]["text"]
                    assert "structuredContent" not in call_res

        # 2. Dynamic list_tools/call_tool via both EnvClient and MCP, ToolResult.image, and fork.
        async with EnvServer(_DynamicToolkitEnv, num_envs=2) as dyn_srv:
            async with dyn_srv.client() as env, aiohttp.ClientSession() as http:
                await env.reset()
                assert env.mcp_url == f"{dyn_srv.url}/mcp/{env.client_id}"
                assert [t["name"] for t in env.tools] == ["inspect_scene"]
                assert [t["function"]["name"] for t in env.openai_tools] == [
                    "inspect_scene"
                ]

                # Mid-episode tool mount refreshes both EnvClient.list_tools()/openai_tools and MCP.
                await env.step({"mount": "grasp"})
                fresh_specs = await env.list_tools()
                assert [s.name for s in fresh_specs] == ["inspect_scene", "grasp"]
                assert [t["function"]["name"] for t in env.openai_tools] == [
                    "inspect_scene",
                    "grasp",
                ]
                # Direct EnvClient.call_tool() preserves raw bytes in ToolResult and accepts JSON-string arguments.
                direct_img = await env.call_tool("inspect_scene", '{"camera": "wrist"}')
                assert isinstance(direct_img, ToolResult)
                assert direct_img.content[1]["data"] == b"fake-png-bytes"
                assert direct_img.raw_images() == [b"fake-png-bytes"]
                assert direct_img.structured_content == {
                    "camera": "wrist",
                    "objects": ["cup"],
                }
                with pytest.raises(ToolArgumentError, match="Unknown dynamic tool"):
                    await env.call_tool("missing_tool", {})
                err_res = await env.call_tool("missing_tool", {}, raise_on_error=False)
                assert isinstance(err_res, ToolResult) and err_res.is_error is True

                async with http.post(
                    env.mcp_url,
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                ) as resp:
                    names = [t["name"] for t in (await resp.json())["result"]["tools"]]
                    assert names == ["inspect_scene", "grasp"]

                # Multimodal image + text + structuredContent response.
                async with http.post(
                    env.mcp_url,
                    json={
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "inspect_scene",
                            "arguments": {"camera": "wrist"},
                        },
                    },
                ) as resp:
                    res = (await resp.json())["result"]
                    assert res["isError"] is False
                    assert res["content"] == [
                        {"type": "text", "text": "frame from wrist"},
                        {
                            "type": "image",
                            "data": base64.b64encode(b"fake-png-bytes").decode("ascii"),
                            "mimeType": "image/png",
                        },
                    ]
                    assert res["structuredContent"] == {
                        "camera": "wrist",
                        "objects": ["cup"],
                    }

                # Unknown dynamic tool returns JSON-RPC -32602.
                async with http.post(
                    env.mcp_url,
                    json={
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {"name": "missing_tool", "arguments": {}},
                    },
                ) as resp:
                    assert (await resp.json())["error"]["code"] == -32602

                # Forked branch inherits dynamic tools and advertises its own mcp_url.
                (branch,) = await env.fork(1)
                try:
                    assert branch.mcp_url == f"{dyn_srv.url}/mcp/{branch.client_id}"
                    assert [t["name"] for t in branch.tools] == [
                        "inspect_scene",
                        "grasp",
                    ]
                    async with http.post(
                        branch.mcp_url,
                        json={
                            "jsonrpc": "2.0",
                            "id": 4,
                            "method": "tools/call",
                            "params": {
                                "name": "grasp",
                                "arguments": {"target": "mug"},
                            },
                        },
                    ) as resp:
                        b_res = (await resp.json())["result"]
                        assert b_res["structuredContent"] == {"target": "mug"}
                finally:
                    await branch.close()

        # 3. ProcessSandbox-hosted AgentEnv exposes @tool, dynamic list_tools, ToolResult, and -32602.
        async with EnvServer(
            _ProcessHostedToolEnv, num_envs=1, sandbox=ProcessSandbox()
        ) as proc_srv:
            async with (
                EnvClient(proc_srv.url, transport="http-json") as env,
                aiohttp.ClientSession() as http,
            ):
                await env.reset(options={"mode": "subproc"})
                assert env.mcp_url == f"{proc_srv.url}/mcp/{env.client_id}"
                assert env.tools[0]["annotations"] == {"readOnlyHint": True}
                assert [t["name"] for t in env.tools] == ["get_mode", "crash_child"]

                await env.step({"enable_extra": True})
                # EnvClient.list_tools() & call_tool() preserve ToolResult even over http-json.
                proc_specs = await env.list_tools()
                assert [s.name for s in proc_specs] == [
                    "get_mode",
                    "crash_child",
                    "capture_camera",
                ]
                cam_res = await env.call_tool("capture_camera", {})
                assert isinstance(cam_res, ToolResult)
                assert isinstance(cam_res.content[1]["data"], bytes)
                assert cam_res.raw_images() == [b"\x89PNG\r\n"]
                assert cam_res.structured_content == {"mode": "subproc"}
                assert cam_res.to_message()["content"][0] == {
                    "type": "text",
                    "text": "mode=subproc",
                }
                with pytest.raises(ToolArgumentError, match="Unknown tool"):
                    await env.call_tool("no_such_tool", {})

                async with http.post(
                    env.mcp_url,
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                ) as resp:
                    names = [t["name"] for t in (await resp.json())["result"]["tools"]]
                    assert names == ["get_mode", "crash_child", "capture_camera"]

                async with http.post(
                    env.mcp_url,
                    json={
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {"name": "capture_camera", "arguments": {}},
                    },
                ) as resp:
                    res = (await resp.json())["result"]
                    assert res["isError"] is False
                    assert res["content"][0] == {"type": "text", "text": "mode=subproc"}
                    assert res["content"][1]["type"] == "image"
                    assert res["structuredContent"] == {"mode": "subproc"}

                # ToolArgumentError survives ProcessEnv IPC as JSON-RPC -32602.
                async with http.post(
                    env.mcp_url,
                    json={
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {"name": "no_such_tool", "arguments": {}},
                    },
                ) as resp:
                    assert (await resp.json())["error"]["code"] == -32602

                # M1: Crashed ProcessEnv raises RPCError(503) even with raise_on_error=False,
                # and subsequent MCP tools/call returns JSON-RPC -32000 instead of isError=True.
                with pytest.raises(RPCError) as crash_exc:
                    await env.call_tool("crash_child", {}, raise_on_error=False)
                assert crash_exc.value.status == 503
                async with http.post(
                    env.mcp_url,
                    json={
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {"name": "get_mode", "arguments": {}},
                    },
                ) as resp:
                    dead_body = await resp.json()
                    assert dead_body["error"]["code"] == -32000

        # 4. Dynamic list_tools() -> () suppresses static @tool methods, on_release()
        #    retirement clears cached_tools, and http-json client.list_tools() returns ToolSpec.
        class _SuppressedAndReleaseEnv(Env):
            def __init__(self) -> None:
                self.suppress = True

            def reset(self, *, seed=None, options=None):
                del seed
                self.suppress = bool((options or {}).get("suppress", True))
                return {}, {}

            def step(self, action):
                del action
                return {}, 0.0, False, False, {}

            @tool
            def secret(self) -> str:
                """Static tool hidden when suppress=True."""
                return "hidden"

            def list_tools(self):
                return () if self.suppress else super().list_tools()

            def on_release(self) -> None:
                raise RuntimeError("retire me")

        async with EnvServer(_SuppressedAndReleaseEnv, num_envs=1) as sup_srv:
            async with EnvClient(sup_srv.url, transport="http-json") as sc:
                await sc.reset(options={"suppress": True})
                assert sc.tools == ()
                assert sc.openai_tools == []
                assert sc.mcp_url is None
                await sc.reset(options={"suppress": False})
                assert [t["name"] for t in sc.tools] == ["secret"]
                rpc_tools = await sc.list_tools()
                assert len(rpc_tools) == 1 and isinstance(rpc_tools[0], ToolSpec)
                assert rpc_tools[0].name == "secret"
                assert sc.openai_tools[0]["function"]["name"] == "secret"
                assert await sc.call_tool("secret") == "hidden"
            assert sup_srv._pool.envs[0].env is None
            assert sup_srv._pool.envs[0].cached_tools is None

        # 5. Outer wrapper @tool takes precedence through EnvClient.list_tools()/call_tool() and SyncEnvClient.
        class _WrapperToolOverlay:
            def __init__(self, inner: Env) -> None:
                self.env = inner

            def reset(self, *, seed=None, options=None):
                return self.env.reset(seed=seed, options=options)

            def step(self, action):
                return self.env.step(action)

            @tool
            def overlay_ping(self, tag: str) -> str:
                """Wrapper-provided tool."""
                return f"overlay:{tag}"

        async with EnvServer(
            _PlainToolEnv, num_envs=1, wrappers=[_WrapperToolOverlay]
        ) as wrap_srv:
            async with wrap_srv.client() as wc:
                await wc.reset()
                spec_names = [s.name for s in await wc.list_tools()]
                assert spec_names == ["overlay_ping", "read_count"]
                assert await wc.call_tool("overlay_ping", {"tag": "v1"}) == "overlay:v1"

            def _run_sync_check() -> None:
                with EnvClient(wrap_srv.url).sync() as sync_c:
                    sync_c.reset()
                    assert [t["function"]["name"] for t in sync_c.openai_tools] == [
                        "overlay_ping",
                        "read_count",
                    ]
                    assert [s.name for s in sync_c.list_tools()] == [
                        "overlay_ping",
                        "read_count",
                    ]
                    assert (
                        sync_c.call_tool("overlay_ping", {"tag": "sync"})
                        == "overlay:sync"
                    )

            await asyncio.to_thread(_run_sync_check)

        # 6. Dynamic list_tools/call_tool wrapper (F3), warm on_release tool refresh (m1),
        #    and MCP tools/list exception handling in single/batch requests (M3).
        class _DynamicWrapperOverlay:
            def __init__(self, inner: Env) -> None:
                self.env = inner

            def reset(self, *, seed=None, options=None):
                return self.env.reset(seed=seed, options=options)

            def step(self, action):
                return self.env.step(action)

            def list_tools(self) -> tuple[ToolSpec, ...]:
                return (
                    ToolSpec(
                        name="wrapped_dyn",
                        description="Wrapper dynamic tool.",
                        input_schema={"type": "object", "properties": {}},
                    ),
                )

            def call_tool(self, name: str, arguments: dict[str, Any] | None = None):
                del arguments
                if name == "wrapped_dyn":
                    return "from-dynamic-wrapper"
                raise ToolArgumentError(f"Unknown wrapped tool {name!r}.")

        async with EnvServer(
            _PlainToolEnv, num_envs=1, wrappers=[_DynamicWrapperOverlay]
        ) as dyn_wrap_srv:
            async with dyn_wrap_srv.client() as dwc:
                await dwc.reset()
                assert [t["name"] for t in dwc.tools] == ["wrapped_dyn"]
                assert await dwc.call_tool("wrapped_dyn") == "from-dynamic-wrapper"

        class _WarmReleaseDynamicEnv(Env):
            def __init__(self) -> None:
                self.unlocked = False
                self.fail_list = False

            def reset(self, *, seed=None, options=None):
                del seed
                self.unlocked = bool((options or {}).get("unlock", False))
                self.fail_list = bool((options or {}).get("fail_list", False))
                return {}, {}

            def step(self, action):
                del action
                return {}, 0.0, False, False, {}

            def list_tools(self):
                if self.fail_list:
                    raise RuntimeError("tool registry down")
                if not self.unlocked:
                    return ()
                return (
                    ToolSpec(
                        name="ep_secret",
                        description="Episode-only tool.",
                        input_schema={"type": "object", "properties": {}},
                    ),
                )

            def on_release(self) -> None:
                self.unlocked = False
                self.fail_list = False

        async with EnvServer(_WarmReleaseDynamicEnv, num_envs=1) as rel_srv:
            async with rel_srv.client() as c1:
                await c1.reset(options={"unlock": True})
                assert [t["name"] for t in c1.tools] == ["ep_secret"]
            # Warm instance ran on_release(); next client allocate() must NOT see stale ep_secret.
            async with rel_srv.client() as c2:
                await c2.allocate()
                assert c2.tools == () and c2.mcp_url is None
                await c2.reset(options={"unlock": True})
                assert c2.mcp_url is not None
                # Now induce a dynamic list_tools() exception and verify JSON-RPC -32000 in batch.
                rel_srv._pool.envs[0].env.fail_list = True
                async with aiohttp.ClientSession() as http:
                    async with http.post(
                        c2.mcp_url,
                        json=[
                            {"jsonrpc": "2.0", "id": 1, "method": "ping"},
                            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                        ],
                    ) as resp:
                        assert resp.status == 200
                        batch = await resp.json()
                        assert batch[0] == {"jsonrpc": "2.0", "id": 1, "result": {}}
                        assert batch[1]["id"] == 2
                        assert batch[1]["error"]["code"] == -32000
                        assert "tool registry down" in batch[1]["error"]["message"]

        # 7. Env-subclassed passthrough wrapper does not shadow inner dynamic tools,
        #    duck-typed non-Env class with @tool still resolves, ToolResult RL step
        #    metadata + multi-image raw bytes round-trip, and allocate_wait_s backs off on 409.
        class _EnvPassthroughWrapper(Env):
            def __init__(self, inner: Env) -> None:
                self.env = inner

            def reset(self, *, seed=None, options=None):
                return self.env.reset(seed=seed, options=options)

            def step(self, action):
                return self.env.step(action)

        async with EnvServer(
            _DynamicToolkitEnv, num_envs=1, wrappers=[_EnvPassthroughWrapper]
        ) as pass_srv:
            async with pass_srv.client() as pc:
                await pc.reset()
                assert [t["name"] for t in pc.tools] == ["inspect_scene"]
                res = await pc.call_tool("inspect_scene", {"camera": "head"})
                assert isinstance(res, ToolResult)
                assert res.raw_images() == [b"fake-png-bytes"]

        class _DuckTypedToolEnv:
            def reset(self, *, seed=None, options=None):
                del seed, options
                return "ok", {}

            def step(self, action):
                del action
                return "ok", 0.0, False, False, {}

            @tool
            def ping(self, x: int) -> int:
                """Return x + 1."""
                return x + 1

        async with EnvServer(_DuckTypedToolEnv, num_envs=1) as duck_srv:
            async with duck_srv.client() as dc:
                await dc.reset()
                assert [s.name for s in await dc.list_tools()] == ["ping"]
                assert await dc.call_tool("ping", {"x": 4}) == 5

        class _MultiImageRLAgentEnv(AgentEnv):
            max_clients = 1

            def setup(self, sample: dict[str, Any]) -> ToolResult:
                del sample
                return ToolResult.image(b"init_cam", text="ready")

            @tool
            def move(self, dx: float) -> ToolResult:
                """Move and return two camera frames plus step RL metadata."""
                return ToolResult.images(
                    [b"cam_left", b"cam_right"],
                    mime_type=["image/png", "image/jpeg"],
                    text=f"moved {dx}",
                    reward=0.5,
                    terminated=True,
                    truncated=False,
                    info={"progress_score": 0.5, "dx": dx},
                )

            def evaluate(self, sample: dict[str, Any] | None = None) -> float:
                del sample
                return 0.5

        async with EnvServer(_MultiImageRLAgentEnv, num_envs=1) as rl_srv:
            # Verify raw bytes + RL metadata over binary, http-json, and http-msgpack
            # across both call_tool() and AgentEnv.step({"tool": ...}) (F5).
            for transport in ("auto", "http-json", "http-msgpack"):
                async with EnvClient(rl_srv.url, transport=transport) as rc:
                    reset_obs, _ = await rc.reset()
                    assert isinstance(reset_obs, ToolResult)
                    assert reset_obs.raw_images() == [b"init_cam"]
                    assert reset_obs.content[0]["text"] == "ready"
                    tool_res = await rc.call_tool("move", {"dx": 0.25})
                    assert isinstance(tool_res, ToolResult)
                    assert tool_res.content[1]["data"] == b"cam_left"
                    assert tool_res.content[2]["data"] == b"cam_right"
                    assert tool_res.raw_images() == [b"cam_left", b"cam_right"]
                    assert tool_res.reward == 0.5
                    assert tool_res.terminated is True
                    assert tool_res.truncated is False
                    assert tool_res.info == {"progress_score": 0.5, "dx": 0.25}

                    step_obs, rew, term, trunc, info = await rc.step(
                        {"tool": "move", "arguments": {"dx": 0.25}}
                    )
                    assert isinstance(step_obs, ToolResult)
                    assert step_obs.raw_images() == [b"cam_left", b"cam_right"]
                    assert rew == 0.5 and term is True and trunc is False
                    assert info["tool"] == "move" and info["progress_score"] == 0.5

                    (
                        chunk_obs,
                        chunk_rews,
                        chunk_terms,
                        chunk_truncs,
                        chunk_infos,
                    ) = await rc.chunk_step(
                        [{"tool": "move", "arguments": {"dx": 0.25}}]
                    )
                    assert len(chunk_obs) == 1
                    assert isinstance(chunk_obs[0], ToolResult)
                    assert chunk_obs[0].raw_images() == [b"cam_left", b"cam_right"]
                    assert chunk_rews == [0.5]
                    assert chunk_terms == [True]
                    assert chunk_truncs == [False]
                    assert (
                        chunk_infos[0]["tool"] == "move"
                        and chunk_infos[0]["progress_score"] == 0.5
                    )

            # Factory-wrapped gymnasium.Wrapper exposes inner tools via walk_chain (F4).
            import gymnasium

            class _GymToolEnv(gymnasium.Env):
                def reset(self, *, seed=None, options=None):
                    del seed, options
                    return "ok", {}

                def step(self, action):
                    del action
                    return "ok", 0.0, False, False, {}

                @tool
                def ping(self, x: int) -> int:
                    """Return x + 1."""
                    return x + 1

            class _FactoryGymWrapper(gymnasium.Wrapper):
                pass

            async with EnvServer(
                lambda: _FactoryGymWrapper(_GymToolEnv()), num_envs=1
            ) as fw_srv:
                async with fw_srv.client() as fwc:
                    await fwc.reset()
                    assert [t["name"] for t in fwc.tools] == ["ping"]
                    assert [s.name for s in await fwc.list_tools()] == ["ping"]
                    assert await fwc.call_tool("ping", {"x": 5}) == 6

            # Verify allocate_wait_s / wait_s validation (finite non-negative) & backoff
            # on initial allocate, 404 reset retry (F6), and mixed 409+503 shards.
            with pytest.raises(ValueError, match="finite non-negative allocate_wait_s"):
                EnvClient(rl_srv.url, allocate_wait_s=-1.0)
            with pytest.raises(ValueError, match="finite non-negative allocate_wait_s"):
                EnvClient(rl_srv.url, allocate_wait_s=True)
            with pytest.raises(ValueError, match="finite non-negative allocate_wait_s"):
                EnvClient(rl_srv.url, allocate_wait_s=float("nan"))
            with pytest.raises(ValueError, match="finite non-negative allocate_wait_s"):
                EnvClient(rl_srv.url, allocate_wait_s=float("inf"))

            async with rl_srv.client() as holder:
                await holder.allocate(group_id="g_hold")
                # Fast-fail when allocate_wait_s=0.0 (default).
                async with EnvClient(rl_srv.url) as fast_fail:
                    with pytest.raises(RPCError) as exc_409:
                        await fast_fail.allocate()
                    assert exc_409.value.status == 409

                # Waiter backs off across 409s and acquires once holder releases.
                async def _release_soon() -> None:
                    await asyncio.sleep(0.15)
                    await holder.release()

                releaser = asyncio.create_task(_release_soon())
                try:
                    async with EnvClient(rl_srv.url, allocate_wait_s=3.0) as waiter:
                        await waiter.reset(group_id="g_stale")
                        assert waiter.env_index == 0
                        # Reclaim waiter's slot via cancel_group, occupy it with holder,
                        # and verify reset(allocate_wait_s=...) waits through 409 on 404 retry (F6).
                        await waiter.cancel_group("g_stale")
                        await holder.allocate(group_id="g_occupy")

                        async def _release_again() -> None:
                            await asyncio.sleep(0.15)
                            await holder.release()

                        rel2 = asyncio.create_task(_release_again())
                        try:
                            await waiter.reset(group_id="g_new", allocate_wait_s=2.0)
                            assert waiter.env_index == 0
                        finally:
                            await rel2
                finally:
                    await releaser

                # Mixed 409 (healthy saturated shard) + 503/connection-error (dead shard):
                # waiter still backs off and acquires the healthy shard once freed.
                dead_srv = EnvServer(_MultiImageRLAgentEnv, num_envs=1)
                await dead_srv.start()
                dead_url = dead_srv.url
                await holder.allocate(group_id="g_mixed")
                async with EnvClient(
                    [rl_srv.url, dead_url], allocate_wait_s=3.0
                ) as mixed_waiter:
                    await mixed_waiter.connect()
                    # Stop shard B after discovery so shard A returns 409 and shard B is unreachable.
                    await dead_srv.close()

                    async def _release_mixed() -> None:
                        await asyncio.sleep(0.15)
                        await holder.release()

                    rel3 = asyncio.create_task(_release_mixed())
                    try:
                        await mixed_waiter.allocate()
                        assert mixed_waiter.env_index == 0
                    finally:
                        await rel3

        # 8. Heterogeneous env.train.envs.<name> support in EnvServer.from_cfg / from_yaml
        #    and per-env placement component resolution (env_<name> -> env fallback).
        from rlinf.envs.serving.inspector import _YamlConfigLoader

        hetero_alpha = f"hetero_cfg_a_{uuid.uuid4().hex[:8]}"
        hetero_beta = f"hetero_cfg_b_{uuid.uuid4().hex[:8]}"
        register_env(hetero_alpha, override=True)(_PlainToolEnv)
        register_env(hetero_beta, override=True)(_DynamicToolkitEnv)
        try:
            hetero_cfg = {
                "cluster": {
                    "component_placement": {
                        "env": "0",
                        "env_beta": "1",
                    }
                },
                "env": {
                    "train": {
                        "envs": {
                            "alpha": {
                                "env_type": hetero_alpha,
                                "total_num_envs": 1,
                            },
                            "beta": {
                                "env_type": hetero_beta,
                                "total_num_envs": 2,
                            },
                        }
                    }
                },
            }
            with pytest.raises(ValueError, match="pass env_name="):
                EnvServer.from_cfg(hetero_cfg, split="train")
            with pytest.raises(ValueError, match="env.train.envs.missing"):
                EnvServer.from_cfg(hetero_cfg, split="train", env_name="missing")

            slices_alpha = _YamlConfigLoader.extract_slices_from_cfg(
                hetero_cfg, split="train", env_name="alpha"
            )
            slices_beta = _YamlConfigLoader.extract_slices_from_cfg(
                hetero_cfg, split="train", env_name="beta"
            )
            assert slices_alpha["placement_component"] == "env"
            assert slices_beta["placement_component"] == "env_beta"

            # F8: Selecting env_name resolves only that node, ignoring unset ${oc.env:...}
            # interpolations in unrelated sibling envs.
            from omegaconf import OmegaConf

            sibling_oc = OmegaConf.create(
                {
                    "env": {
                        "train": {
                            "envs": {
                                "alpha": {
                                    "env_type": hetero_alpha,
                                    "bad_path": "${oc.env:RLINF_UNSET_SIBLING_VAR_XYZ}",
                                },
                                "beta": {
                                    "env_type": hetero_beta,
                                    "total_num_envs": 1,
                                },
                            }
                        }
                    }
                }
            )
            slices_sib = _YamlConfigLoader.extract_slices_from_cfg(
                sibling_oc, split="train", env_name="beta"
            )
            assert slices_sib["split_dict"]["env_type"] == hetero_beta

            async with EnvServer.from_cfg(
                hetero_cfg, split="train", env_name="beta"
            ) as h_srv:
                async with h_srv.client() as hc:
                    await hc.reset()
                    assert [t["name"] for t in hc.tools] == ["inspect_scene"]
        finally:
            EnvRegistry.unregister(hetero_alpha)
            EnvRegistry.unregister(hetero_beta)

        # 9. F1: agent_env and mcp import cleanly with aiohttp/msgpack/torch/ray blocked.
        probe_script = (
            "import sys\n"
            "for mod in ('aiohttp', 'msgpack', 'torch', 'ray'):\n"
            "    sys.modules[mod] = None\n"
            "from rlinf.envs import AgentEnv, ToolArgumentError, ToolResult, ToolSpec, tool\n"
            "from rlinf.envs.mcp import MCPDispatcher\n"
            "assert MCPDispatcher.PROTOCOL_VERSION == '2025-03-26'\n"
            "print('PURE_IMPORT_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe_script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0 and "PURE_IMPORT_OK" in proc.stdout, (
            f"Pure import probe failed: {proc.stderr}"
        )

    asyncio.run(_run())


def test_container_service_options_readiness_warm_concurrency_and_client_timeouts(
    tmp_path: Path, monkeypatch
):
    """ContainerSandbox service options, readiness probes, non-recycling, warm concurrency, and per-call timeout_s."""
    from rlinf.envs import (
        AgentEnv,
        ContainerSandbox,
        LocalSandbox,
        SandboxMode,
        SandboxRegistry,
    )
    from rlinf.envs.sandbox.base import SandboxSpec

    # 1. ContainerSandbox options: build_run_command, to_config/from_config round-trip, validation.
    kvm_sb = ContainerSandbox(
        image="happysixd/osworld-docker:latest",
        network=True,
        ports={"api": 5000, "vnc": 8006},
        keep_entrypoint=True,
        devices=["/dev/kvm"],
        volumes=["/data/Ubuntu.qcow2:/System.qcow2:ro"],
        tmpfs=["/storage:rw,size=8g"],
        cap_add=["NET_ADMIN"],
        shm_size="2g",
        readiness_probe={
            "type": "http",
            "port": "api",
            "path": "/screenshot",
            "expected_status": 200,
            "interval_s": 0.05,
        },
        start_timeout_s=30.0,
    )
    cfg_dict = kvm_sb.to_config()
    restored_sb = SandboxRegistry.from_config(cfg_dict)
    assert isinstance(restored_sb, ContainerSandbox)
    assert restored_sb.keep_entrypoint is True
    assert restored_sb.devices == ("/dev/kvm",)
    assert restored_sb.volumes == ("/data/Ubuntu.qcow2:/System.qcow2:ro",)
    assert restored_sb.tmpfs == ("/storage:rw,size=8g",)
    assert restored_sb.cap_add == ("NET_ADMIN",)
    assert restored_sb.shm_size == "2g"
    assert restored_sb.start_timeout_s == 30.0
    assert restored_sb.readiness_probe == {
        "type": "http",
        "port": "api",
        "path": "/screenshot",
        "expected_status": [200],
        "interval_s": 0.05,
    }
    assert restored_sb.is_recyclable() is False

    argv = restored_sb.build_run_command(
        cli="docker",
        image="happysixd/osworld-docker:latest",
        workdir=tmp_path,
        spec=SandboxSpec(instance_id="osw-1", ports={"api": 5000, "vnc": 8006}),
        network=True,
        env_vars={"DISPLAY": ":0"},
    )
    assert "--entrypoint" not in argv
    assert "-w" not in argv
    assert argv[-1] == "happysixd/osworld-docker:latest"
    assert "--shm-size" in argv and "2g" in argv
    assert "--device" in argv and "/dev/kvm" in argv
    assert "/data/Ubuntu.qcow2:/System.qcow2:ro" in argv
    assert "--tmpfs" in argv and "/storage:rw,size=8g" in argv
    assert "--cap-add" in argv and "NET_ADMIN" in argv

    default_argv = ContainerSandbox(image="python:3.11-slim").build_run_command(
        cli="docker",
        image="python:3.11-slim",
        workdir=tmp_path,
        spec=SandboxSpec(instance_id="def-1"),
        network=False,
        env_vars={},
    )
    assert "-w" in default_argv and "/workspace" in default_argv
    assert "--cpus" in default_argv and "--memory" in default_argv
    assert "--pids-limit" in default_argv

    # DinD / non-delegated cgroup v2 opt-out: enforce_resource_limits=False omits cgroup flags.
    dind_sb = ContainerSandbox(
        image="happysixd/osworld-docker:latest",
        devices=["/dev/kvm"],
        tmpfs=["/storage:rw,size=8g"],
        shm_size="2g",
        enforce_resource_limits=False,
    )
    dind_restored = SandboxRegistry.from_config(dind_sb.to_config())
    assert isinstance(dind_restored, ContainerSandbox)
    assert dind_restored.enforce_resource_limits is False
    assert dind_restored.clone().enforce_resource_limits is False
    dind_argv = dind_restored.build_run_command(
        cli="docker",
        image="happysixd/osworld-docker:latest",
        workdir=tmp_path,
        spec=SandboxSpec(instance_id="dind-1"),
        network=True,
        env_vars={},
    )
    assert "--cpus" not in dind_argv
    assert "--memory" not in dind_argv
    assert "--pids-limit" not in dind_argv
    assert "--device" in dind_argv and "--tmpfs" in dind_argv
    assert "--shm-size" in dind_argv
    with pytest.raises(ValueError, match="enforce_resource_limits"):
        ContainerSandbox(enforce_resource_limits="false")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="not declared in ports"):
        ContainerSandbox(
            ports={"api": 5000},
            readiness_probe={"type": "tcp", "port": "missing"},
        )
    with pytest.raises(ValueError, match="not declared in ports"):
        ContainerSandbox(
            network=True,
            readiness_probe={"type": "http", "port": "api"},
        )
    with pytest.raises(ValueError, match="Unexpected field"):
        ContainerSandbox(
            ports={"api": 5000},
            readiness_probe={"type": "tcp", "port": "api", "path": "/health"},
        )

    async def _run():
        # 2. Readiness probes (HTTP + TCP + early container exit rollback + timeout rollback).
        monkeypatch.setattr(
            ContainerSandbox,
            "_detect_cli",
            staticmethod(lambda: ("/usr/bin/docker", None)),
        )

        # Start a local HTTP server that returns 503 once, then 200.
        probe_hits = {"n": 0}

        async def _http_handler(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ):
            await reader.read(1024)
            probe_hits["n"] += 1
            if probe_hits["n"] == 1:
                writer.write(
                    b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n"
                )
            else:
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        probe_srv = await asyncio.start_server(_http_handler, "127.0.0.1", 0)
        probe_port = probe_srv.sockets[0].getsockname()[1]

        started_cids: list[str] = []
        removed_cids: list[str] = []
        rm_argvs: list[list[str]] = []
        running_state = {"alive": True}

        async def _fake_run_cli(self, cli_argv):
            if cli_argv[1] == "run":
                cid = f"svc-{len(started_cids) + 1}"
                started_cids.append(cid)
                return 0, f"{cid}\n", ""
            if cli_argv[1] == "port":
                return 0, f"127.0.0.1:{probe_port}\n", ""
            if cli_argv[1] == "inspect":
                cid = cli_argv[-1]
                if not running_state["alive"] or cid in removed_cids:
                    if (
                        "--format" in cli_argv
                        and "Paused" in cli_argv[cli_argv.index("--format") + 1]
                    ):
                        return 0, "false false\n", ""
                    return 0, "false\n", ""
                if (
                    "--format" in cli_argv
                    and "Paused" in cli_argv[cli_argv.index("--format") + 1]
                ):
                    return 0, "true false\n", ""
                return 0, "true\n", ""
            if cli_argv[1] == "rm":
                rm_argvs.append(list(cli_argv))
                removed_cids.append(cli_argv[-1])
                return 0, "", ""
            return 0, "", ""

        monkeypatch.setattr(ContainerSandbox, "_run_cli", _fake_run_cli)

        try:
            # F4: Failing in build_run_command() before container start must NOT invoke docker rm.
            bad_net_sb = ContainerSandbox(
                image="svc:latest", network=False, ports={"api": 5000}
            )
            with pytest.raises(ValueError, match="network=False"):
                await bad_net_sb.start()
            assert rm_argvs == []
            http_sb = ContainerSandbox(
                image="svc:latest",
                network=True,
                keep_entrypoint=True,
                ports={"api": 5000},
                readiness_probe={
                    "type": "http",
                    "port": "api",
                    "path": "/screenshot",
                    "interval_s": 0.02,
                },
                start_timeout_s=5.0,
            )
            await http_sb.start()
            assert probe_hits["n"] >= 2
            assert http_sb.endpoints == {"api": f"127.0.0.1:{probe_port}"}
            assert http_sb.is_recyclable() is False
            await http_sb.close()

            # Early container exit fails fast and removes the container.
            running_state["alive"] = False
            exited_sb = ContainerSandbox(
                image="svc:latest",
                network=True,
                keep_entrypoint=True,
                ports={"api": 5000},
                readiness_probe={
                    "type": "http",
                    "port": "api",
                    "path": "/never",
                    "expected_status": 204,
                    "interval_s": 0.05,
                },
                start_timeout_s=10.0,
            )
            with pytest.raises(RuntimeError, match="exited before passing readiness"):
                await exited_sb.start()
            assert started_cids[-1] in removed_cids

            # Port-only service container is NOT recycled on release or second reset.
            running_state["alive"] = True

            class _PortOnlyAgentEnv(AgentEnv):
                max_clients = 1
                sandbox_mode = SandboxMode.INJECT

                async def setup(self, sample: dict[str, Any]) -> str:
                    del sample
                    return self.endpoints["default"]["api"]

                async def evaluate(self, sample: dict[str, Any] | None = None) -> float:
                    del sample
                    return 1.0

            started_cids.clear()
            removed_cids.clear()
            port_sb = ContainerSandbox(
                image="svc:latest",
                network=True,
                keep_entrypoint=True,
                ports={"api": 5000},
                readiness_probe={"type": "tcp", "port": "api", "interval_s": 0.02},
                start_timeout_s=5.0,
            )
            async with EnvServer(
                _PortOnlyAgentEnv, num_envs=1, sandbox=port_sb, warm_size=1
            ) as svc_srv:
                assert len(started_cids) == 1
                async with svc_srv.client() as c:
                    await c.reset()
                    first_cid = started_cids[0]
                    # Second reset without exec() replaces the port-only container.
                    await c.reset()
                    assert first_cid in removed_cids
                    assert len(started_cids) >= 2
                # Releasing closes the second container too instead of recycling it, with -v.
                assert started_cids[1] in removed_cids
                assert rm_argvs and all("-v" in cmd for cmd in rm_argvs)
        finally:
            probe_srv.close()
            await probe_srv.wait_closed()

        # 3. Configurable warm_concurrency, cold-start throttling, headroom OOM cap,
        #    concurrent close_all(), warm_background validation, and EnvClient.new_session().
        from omegaconf import OmegaConf

        from rlinf.config import validate_env_sandbox_cfg

        with pytest.raises(ValueError, match="warm_background"):
            validate_env_sandbox_cfg(
                OmegaConf.create({"env": {"train": {"warm_background": "false"}}})
            )
        with pytest.raises(ValueError, match="warm_concurrency"):
            validate_env_sandbox_cfg(
                OmegaConf.create({"env": {"train": {"warm_concurrency": 0}}})
            )
        for bad_idle in (-5, 0, True, float("inf"), float("nan")):
            with pytest.raises(ValueError, match="idle_timeout_s"):
                validate_env_sandbox_cfg(
                    OmegaConf.create(
                        {
                            "env": {
                                "train": {
                                    "env_type": "shell",
                                    "idle_timeout_s": bad_idle,
                                }
                            }
                        }
                    )
                )
        with pytest.raises(ValueError, match="idle_timeout_s"):
            validate_env_sandbox_cfg(
                OmegaConf.create(
                    {
                        "env": {
                            "train": {
                                "idle_timeout_s": 60.0,
                                "envs": {"a": {"env_type": "shell"}},
                            }
                        }
                    }
                )
            )
        with pytest.raises(ValueError, match="device"):
            validate_env_sandbox_cfg(
                OmegaConf.create(
                    {
                        "env": {
                            "train": {
                                "device": "cpu",
                                "envs": {"a": {"env_type": "shell"}},
                            }
                        }
                    }
                )
            )
        with pytest.raises(ValueError, match="warm_background"):
            EnvServer.from_cfg(
                OmegaConf.create(
                    {
                        "env": {
                            "train": {"env_type": "shell", "warm_background": "false"}
                        }
                    }
                ),
                split="train",
            )

        active = 0
        peak = 0
        close_active = 0
        close_peak = 0

        class _SlowStartSandbox(LocalSandbox):
            def __init__(self, delay_s: float = 0.06) -> None:
                super().__init__()
                self._delay_s = delay_s

            def clone(self):
                return _SlowStartSandbox(self._delay_s)

            async def start(self, manifest=None, spec=None):
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                try:
                    await asyncio.sleep(self._delay_s)
                    return await super().start(manifest, spec)
                finally:
                    active -= 1

            async def close(self) -> None:
                nonlocal close_active, close_peak
                close_active += 1
                close_peak = max(close_peak, close_active)
                try:
                    await asyncio.sleep(0.05)
                    await super().close()
                finally:
                    close_active -= 1

        async with EnvServer(
            ShellEnv,
            num_envs=4,
            sandbox=_SlowStartSandbox(0.06),
            warm_size=4,
            warm_concurrency=2,
        ) as warm_srv:
            assert warm_srv.warm_count == 4
            assert peak == 2
        # close_all() tears down warm sandboxes concurrently.
        assert close_peak >= 2

        # Cold starts on an empty warm pool respect warm_concurrency, and refill caps standby
        # at (num_envs - active) so total active + warm never exceeds num_envs.
        active = 0
        peak = 0
        async with EnvServer(
            ShellEnv,
            num_envs=4,
            sandbox=_SlowStartSandbox(0.06),
            warm_size=3,
            warm_background=True,
            warm_concurrency=2,
        ) as bg_srv:
            assert bg_srv.warm_count < 3
            deadline = time.monotonic() + 5.0
            while bg_srv.warm_count < 3 and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            assert bg_srv.warm_count == 3
            assert peak == 2

        active = 0
        peak = 0
        async with EnvServer(
            ShellEnv,
            num_envs=3,
            sandbox=_SlowStartSandbox(0.06),
            warm_size=3,
            warm_concurrency=2,
        ) as cap_srv:
            async with cap_srv.client() as c1, cap_srv.client() as c2:
                await c1.reset()
                await c2.reset()
                # 2 active out of 3 total -> headroom is 1, refill must NOT overshoot to 3.
                await cap_srv._runtime.fill_warm_pool(3)
                assert cap_srv.warm_count == 1

        # Cold burst with warm_size=0 still respects warm_concurrency semaphore.
        active = 0
        peak = 0
        async with EnvServer(
            ShellEnv,
            num_envs=4,
            sandbox=_SlowStartSandbox(0.06),
            warm_size=0,
            warm_concurrency=2,
        ) as cold_srv:
            async with EnvClient(cold_srv.url) as root_c:
                sessions = [root_c.new_session() for _ in range(4)]
                try:
                    await asyncio.gather(*(s.reset() for s in sessions))
                    assert peak <= 2
                finally:
                    await asyncio.gather(*(s.close() for s in sessions))
                assert len(root_c._child_views) == 0

        # Multi-shard EnvClient.new_session() shares discovery & round-robins across shards.
        async with (
            EnvServer(ShellEnv, num_envs=2, sandbox=LocalSandbox()) as s1,
            EnvServer(ShellEnv, num_envs=2, sandbox=LocalSandbox()) as s2,
        ):
            async with EnvClient([s1.url, s2.url]) as multi_root:
                s_a = multi_root.new_session()
                s_b = multi_root.new_session()
                try:
                    await s_a.allocate()
                    await s_b.allocate()
                    assert s_a._allocation is not None and s_b._allocation is not None
                    assert {s_a._allocation.url, s_b._allocation.url} == {
                        s1.url.rstrip("/"),
                        s2.url.rstrip("/"),
                    }
                    assert s_a._shared_clients is multi_root._shared_clients
                finally:
                    await s_a.close()
                    await s_b.close()

        # Burst under warm_background=True with overlapping cold + warm boots (F3):
        # live active + standby warm sandboxes never exceed num_envs even when
        # warm_concurrency > warm_size and cold callers overlap with background warm boots.
        async with EnvServer(
            ShellEnv,
            num_envs=4,
            sandbox=_SlowStartSandbox(0.08),
            warm_size=2,
            warm_background=True,
            warm_concurrency=4,
        ) as overlap_srv:
            await asyncio.sleep(0.02)
            async with EnvClient(overlap_srv.url) as overlap_root:
                sessions = [overlap_root.new_session() for _ in range(4)]
                try:
                    await asyncio.gather(*(s.reset() for s in sessions))
                    await asyncio.sleep(0.15)
                    h = await overlap_root.health()
                    assert h["active_envs"] == 4
                    assert h["warm_count"] == 0
                finally:
                    await asyncio.gather(*(s.close() for s in sessions))

        # F9: warm_size=0 without explicit warm_concurrency does NOT throttle lightweight
        # LocalSandbox cold starts to 4.
        active = 0
        peak = 0
        async with EnvServer(
            ShellEnv,
            num_envs=6,
            sandbox=_SlowStartSandbox(0.08),
            warm_size=0,
        ) as unthrottled_srv:
            async with EnvClient(unthrottled_srv.url) as u_root:
                sessions = [u_root.new_session() for _ in range(6)]
                try:
                    await asyncio.gather(*(s.reset() for s in sessions))
                    assert peak == 6
                finally:
                    await asyncio.gather(*(s.close() for s in sessions))

        # Burst under warm_background=True with warm_concurrency=1: queued cold callers
        # reuse warm containers that finish while waiting on _warm_semaphore.
        boot_count = 0

        class _CountingSlowSandbox(_SlowStartSandbox):
            def clone(self):
                return _CountingSlowSandbox(self._delay_s)

            async def start(self, manifest=None, spec=None):
                nonlocal boot_count
                boot_count += 1
                return await super().start(manifest, spec)

        async with EnvServer(
            ShellEnv,
            num_envs=2,
            sandbox=_CountingSlowSandbox(0.12),
            warm_size=2,
            warm_background=True,
            warm_concurrency=1,
        ) as burst_srv:
            # Let the first background warm boot acquire the single semaphore slot.
            await asyncio.sleep(0.03)
            async with EnvClient(burst_srv.url) as burst_root:
                s1 = burst_root.new_session()
                s2 = burst_root.new_session()
                try:
                    await asyncio.gather(s1.reset(), s2.reset())
                    assert boot_count == 2
                    assert burst_srv.warm_count == 0
                finally:
                    await asyncio.gather(s1.close(), s2.close())

        # F2: Uncommitted sandboxes popped from warm pool stay tracked through slow
        # env.__init__() so concurrent warm boots never overshoot num_envs.
        class _SlowInitInjectEnv(AgentEnv):
            max_clients = 1
            sandbox_mode = SandboxMode.INJECT

            def __init__(self) -> None:
                time.sleep(0.15)

            async def setup(self, sample: dict[str, Any]) -> str:
                del sample
                return "ok"

            async def evaluate(self, sample: dict[str, Any] | None = None) -> float:
                del sample
                return 1.0

        async with EnvServer(
            _SlowInitInjectEnv,
            num_envs=2,
            sandbox=_SlowStartSandbox(0.08),
            warm_size=2,
            warm_background=True,
            warm_concurrency=2,
        ) as f2_srv:
            await asyncio.sleep(0.10)
            async with EnvClient(f2_srv.url) as f2_root:
                s1 = f2_root.new_session()
                s2 = f2_root.new_session()
                try:
                    await asyncio.gather(s1.reset(), s2.reset())
                    await asyncio.sleep(0.15)
                    h2 = await f2_root.health()
                    assert h2["active_envs"] == 2
                    assert h2["warm_count"] == 0
                finally:
                    await asyncio.gather(s1.close(), s2.close())

        # F3: Deferred teardown refills warm pool AFTER entry transitions RELEASING -> FREE.
        class _NonRecyclableLocalSandbox(LocalSandbox):
            def clone(self):
                return _NonRecyclableLocalSandbox()

            def is_recyclable(self) -> bool:
                return False

        async with EnvServer(
            ShellEnv,
            num_envs=1,
            sandbox=_NonRecyclableLocalSandbox(),
            warm_size=1,
        ) as f3_srv:
            assert f3_srv.warm_count == 1
            async with f3_srv.client() as f3_c:
                await f3_c.reset()
                assert f3_srv.warm_count == 0
            # Normal release transitions RELEASING -> FREE before scheduling refill.
            deadline = time.monotonic() + 3.0
            while f3_srv.warm_count < 1 and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            assert f3_srv.warm_count == 1

            # Deferred release path also refills once the stuck worker thread exits.
            from rlinf.envs.serving.pool import _EnvState

            entry0 = f3_srv._pool.envs[0]
            sb_popped = await f3_srv._runtime._pop_healthy_warm_sandbox("default")
            assert sb_popped is not None
            gate = threading.Event()
            stuck_fut = entry0.submit_sync(gate.wait, 5.0)
            async with f3_srv._pool.lock:
                entry0.state = _EnvState.RELEASING
            f3_srv._runtime.schedule_deferred_release(
                entry0,
                env_to_close=None,
                env_layers=(),
                sandboxes=(sb_popped,),
            )
            await asyncio.sleep(0.05)
            assert f3_srv.warm_count == 0
            gate.set()
            await stuck_fut
            deadline = time.monotonic() + 3.0
            while f3_srv.warm_count < 1 and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            assert entry0.state is _EnvState.FREE
            assert f3_srv.warm_count == 1

        # F1: Aborted static-spec 2-rank Connection raises TransportError (never RuntimeError)
        # so EnvClient dead-shard failover always recognizes it as unavailable.
        from rlinf.scheduler.connection.http import HTTPClient, HTTPServer
        from rlinf.scheduler.transport.errors import TransportError

        f1_srv = HTTPServer(host="127.0.0.1", port=0)
        f1_srv.post("/echo", lambda p: p)
        async with f1_srv:
            async with HTTPClient(f1_srv.url, transport="connection") as f1_cli:
                assert await f1_cli.post("/echo", {"x": 1}) == {"x": 1}
                conn = f1_cli._handles.conn
                assert conn is not None
                conn._aborted_event.set()
                with pytest.raises(TransportError):
                    conn.send({"x": 2})
                # Racing second call after spec cleared still raises TransportError.
                with pytest.raises(TransportError):
                    conn.send({"x": 3})

        # Isolated env venv with torch installed but without omegaconf starts HTTPServer
        # cleanly and negotiates ws-stream instead of failing on AccelPlane/omegaconf.
        no_omegaconf_script = (
            "import asyncio, sys\n"
            "sys.modules['omegaconf'] = None\n"
            "from rlinf.scheduler.connection.http import HTTPServer, HTTPClient\n"
            "async def main():\n"
            "    srv = HTTPServer(host='127.0.0.1', port=0)\n"
            "    srv.post('/ping', lambda p: {'ok': True, 'n': p['n']})\n"
            "    assert 'connection' not in srv.transport_capabilities()['protocols']\n"
            "    async with srv:\n"
            "        async with HTTPClient(srv.url, transport='auto') as cli:\n"
            "            res = await cli.post('/ping', {'n': 7})\n"
            "            assert res == {'ok': True, 'n': 7}\n"
            "            assert cli._negotiated_transport == 'ws-stream'\n"
            "    print('TORCH_WITHOUT_OMEGACONF_OK')\n"
            "asyncio.run(main())\n"
        )
        probe = subprocess.run(
            [sys.executable, "-c", no_omegaconf_script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert probe.returncode == 0 and "TORCH_WITHOUT_OMEGACONF_OK" in probe.stdout, (
            f"torch-without-omegaconf probe failed: {probe.stderr}"
        )

        # close() cancels an in-flight background warm refill immediately instead of hanging.
        cancel_srv = EnvServer(
            ShellEnv,
            num_envs=1,
            sandbox=_SlowStartSandbox(2.5),
            warm_size=1,
            warm_background=True,
        )
        await cancel_srv.start()
        await asyncio.sleep(0.05)
        t0 = time.monotonic()
        await cancel_srv.close()
        assert time.monotonic() - t0 < 0.8

        # 4. Per-call timeout_s on EnvClient.reset() / step() / chunk_step() / evaluate().
        class _TimedEnv(Env):
            async def reset(self, *, seed=None, options=None):
                del seed
                delay = float((options or {}).get("delay", 0.0))
                if delay > 0:
                    await asyncio.sleep(delay)
                return {"ok": True}, {}

            async def step(self, action):
                delay = (
                    float(action.get("delay", 0.0)) if isinstance(action, dict) else 0.0
                )
                if delay > 0:
                    await asyncio.sleep(delay)
                return {"ok": True}, 0.0, False, False, {}

            async def evaluate(self, sample=None):
                delay = float((sample or {}).get("delay", 0.0))
                if delay > 0:
                    await asyncio.sleep(delay)
                return EvalResult(reward=1.0, success=True)

        async with EnvServer(_TimedEnv, num_envs=2) as timed_srv:
            # F2: A short-timeout new_session() behind head discovery must NOT poison
            # the shared shard HTTPClient timeout for later unlimited sessions.
            async with EnvServer.from_endpoints([timed_srv.url]) as head_srv:
                async with EnvClient(
                    head_srv.url, transport="http-frame", timeout_s=None
                ) as head_root:
                    s_short = head_root.new_session(timeout_s=0.12)
                    s_long = head_root.new_session(timeout_s=None)
                    try:
                        await s_short.reset()
                        await s_long.reset()
                        obs_l, *_ = await s_long.step({"delay": 0.25})
                        assert obs_l == {"ok": True}
                    finally:
                        await s_short.close()
                        await s_long.close()

            # Invalid timeout_s fails before allocating a server slot.
            async with EnvClient(timed_srv.url, transport="http-json") as bad_c:
                with pytest.raises(ValueError, match="positive timeout_s"):
                    await bad_c.reset(timeout_s=0.0)
                assert (await bad_c.health())["active_envs"] == 0

            # Client default timeout is short (0.08s), but reset() overrides to 2.0s.
            async with EnvClient(
                timed_srv.url, transport="http-json", timeout_s=0.08
            ) as c:
                obs, _ = await c.reset(options={"delay": 0.15}, timeout_s=2.0)
                assert obs == {"ok": True}
                # step() with explicit short per-call timeout fails fast.
                with pytest.raises((TimeoutError, asyncio.TimeoutError)):
                    await c.step({"delay": 0.25}, timeout_s=0.05)
                # Wait briefly for server op to finish, then verify evaluate(timeout_s=2.0).
                await asyncio.sleep(0.25)
                ev = await c.evaluate({"delay": 0.15}, timeout_s=2.0)
                assert ev.success is True
                with pytest.raises(ValueError, match="positive timeout_s"):
                    await c.step({}, timeout_s=0.0)

    asyncio.run(_run())


def test_warm_pool_concurrent_recycle_refill_env_device_and_idle_timeout():
    async def _run():
        counts = {"starts": 0, "closes": 0}

        class _CountingLocalSandbox(LocalSandbox):
            def __init__(self, *, reset_delay_s: float = 0.0) -> None:
                super().__init__()
                self._reset_delay_s = reset_delay_s

            def clone(self):
                return _CountingLocalSandbox(reset_delay_s=self._reset_delay_s)

            async def start(self, manifest=None, spec=None):
                counts["starts"] += 1
                return await super().start(manifest, spec)

            async def reset(self):
                if self._reset_delay_s > 0:
                    await asyncio.sleep(self._reset_delay_s)
                await super().reset()

            async def close(self):
                counts["closes"] += 1
                await super().close()

        class _MultiRoleEnv(AgentEnv):
            max_clients = 1
            required_sandboxes = ("a", "b", "c")

            async def setup(self, sample=None):
                del sample
                return {"roles": sorted(self.sandboxes)}, {}

            async def evaluate(self, sample=None):
                del sample
                return EvalResult(reward=1.0, success=True)

        # 1. Concurrent multi-role teardown (cancel_group) recycles all healthy sandboxes
        # instead of destroying peers that are also RELEASING.
        async with EnvServer(
            _MultiRoleEnv,
            num_envs=4,
            warm_size=4,
            sandbox={
                "a": _CountingLocalSandbox(reset_delay_s=0.02),
                "b": _CountingLocalSandbox(reset_delay_s=0.02),
                "c": _CountingLocalSandbox(reset_delay_s=0.02),
            },
        ) as multi_srv:
            assert counts["starts"] == 12
            assert multi_srv.warm_count == 4
            async with EnvClient(multi_srv.url) as root:
                sessions = [root.new_session() for _ in range(4)]
                try:
                    await asyncio.gather(*(s.reset(group_id="g1") for s in sessions))
                    assert multi_srv.warm_count == 0
                    cancelled = await root.cancel_group("g1")
                    assert cancelled == 4
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline:
                        if (
                            multi_srv.warm_count == 4
                            and not multi_srv._runtime.pending_teardowns
                        ):
                            break
                        await asyncio.sleep(0.02)
                    assert multi_srv.warm_count == 4
                    assert counts["starts"] == 12
                    assert counts["closes"] == 0
                finally:
                    await asyncio.gather(*(s.close() for s in sessions))

        # 2. Non-recyclable teardowns (close_env and forked branch release) still
        # replenish the warm pool once their slot returns to FREE.
        counts["starts"] = 0
        counts["closes"] = 0
        async with EnvServer(
            ShellEnv,
            num_envs=3,
            warm_size=2,
            sandbox=_CountingLocalSandbox(),
        ) as refill_srv:
            assert counts["starts"] == 2
            assert refill_srv.warm_count == 2
            async with EnvClient(refill_srv.url) as root:
                s1 = root.new_session()
                try:
                    await s1.reset()
                    assert refill_srv.warm_count == 1
                    await s1.close_env()
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline:
                        if refill_srv.warm_count == 2:
                            break
                        await asyncio.sleep(0.02)
                    assert refill_srv.warm_count == 2
                    assert counts["closes"] == 1
                    assert counts["starts"] == 3
                finally:
                    await s1.close()

                # Forked branch cannot be recycled in place, yet releasing it refills.
                s2 = root.new_session()
                s3 = root.new_session()
                try:
                    await s2.reset()
                    await s3.reset()
                    assert refill_srv.warm_count == 0
                    (branch,) = await s2.fork(1)
                    try:
                        assert refill_srv.warm_count == 0
                        closes_before_branch = counts["closes"]
                        await branch.release()
                        deadline = time.monotonic() + 3.0
                        while time.monotonic() < deadline:
                            if refill_srv.warm_count == 1:
                                break
                            await asyncio.sleep(0.02)
                        assert refill_srv.warm_count == 1
                        assert counts["closes"] == closes_before_branch + 1
                    finally:
                        await branch.close()
                finally:
                    await s3.close()
                    await s2.close()

        # 2b. Mid-init env.__init__ failure and mid-init cancel_group both replenish
        # the warm pool after closing the popped warm sandbox.
        fail_once = {"failed": False}

        class _FailOnceInitEnv(AgentEnv):
            max_clients = 1
            required_sandboxes = ("default",)

            def __init__(self) -> None:
                super().__init__()
                if not fail_once["failed"]:
                    fail_once["failed"] = True
                    raise RuntimeError("boom during init")

            async def setup(self, sample=None):
                del sample
                return "ok", {}

            async def evaluate(self, sample=None):
                del sample
                return EvalResult(reward=1.0, success=True)

        async with EnvServer(
            _FailOnceInitEnv,
            num_envs=1,
            warm_size=1,
            sandbox=_CountingLocalSandbox(),
        ) as fail_srv:
            assert fail_srv.warm_count == 1
            async with EnvClient(fail_srv.url) as root:
                s = root.new_session()
                try:
                    with pytest.raises(RPCError, match="boom during init"):
                        await s.reset()
                    assert fail_srv.warm_count == 0
                    await s.release()
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline and fail_srv.warm_count < 1:
                        await asyncio.sleep(0.02)
                    assert fail_srv.warm_count == 1
                finally:
                    await s.close()

        init_started = threading.Event()
        init_release = threading.Event()

        class _BlockingInitEnv(AgentEnv):
            max_clients = 1
            required_sandboxes = ("default",)

            def __init__(self) -> None:
                super().__init__()
                init_started.set()
                init_release.wait(timeout=2.0)

            async def setup(self, sample=None):
                del sample
                return "ok", {}

            async def evaluate(self, sample=None):
                del sample
                return EvalResult(reward=1.0, success=True)

        async with EnvServer(
            _BlockingInitEnv,
            num_envs=1,
            warm_size=1,
            sandbox=_CountingLocalSandbox(),
        ) as cancel_init_srv:
            assert cancel_init_srv.warm_count == 1
            async with EnvClient(cancel_init_srv.url) as root:
                s = root.new_session()
                try:
                    reset_task = asyncio.create_task(s.reset(group_id="g_mid_init"))
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline and not init_started.is_set():
                        await asyncio.sleep(0.01)
                    assert init_started.is_set()
                    assert cancel_init_srv.warm_count == 0
                    cancel_task = asyncio.create_task(root.cancel_group("g_mid_init"))
                    await asyncio.sleep(0.03)
                    init_release.set()
                    await cancel_task
                    with pytest.raises((RPCError, asyncio.CancelledError)):
                        await reset_task
                    deadline = time.monotonic() + 3.0
                    while (
                        time.monotonic() < deadline and cancel_init_srv.warm_count < 1
                    ):
                        await asyncio.sleep(0.02)
                    assert cancel_init_srv.warm_count == 1
                finally:
                    init_release.set()
                    await s.close()

        # 2c. Lost-wakeup guard: if a slot frees while an active refill task is closing
        # an unkept warm sandbox (returning created == 0), _warm_refill_pending forces
        # a follow-up fill pass instead of stranding warm_count at 0.
        warm_start_entered = asyncio.Event()
        allow_warm_start = asyncio.Event()
        unkept_closing = asyncio.Event()
        allow_unkept_close = asyncio.Event()
        start_idx = {"n": 0}

        class _SlowCloseOnFirstWarmSandbox(LocalSandbox):
            def __init__(self) -> None:
                super().__init__()
                self._start_seq = 0

            def clone(self):
                return _SlowCloseOnFirstWarmSandbox()

            async def start(self, manifest=None, spec=None):
                start_idx["n"] += 1
                self._start_seq = start_idx["n"]
                if self._start_seq == 1:
                    warm_start_entered.set()
                    await allow_warm_start.wait()
                return await super().start(manifest, spec)

            async def close(self):
                if self._start_seq == 1:
                    unkept_closing.set()
                    await allow_unkept_close.wait()
                await super().close()

        async with EnvServer(
            ShellEnv,
            num_envs=1,
            warm_size=1,
            warm_background=True,
            warm_concurrency=2,
            sandbox=_SlowCloseOnFirstWarmSandbox(),
        ) as wakeup_srv:
            await asyncio.wait_for(warm_start_entered.wait(), timeout=2.0)
            async with EnvClient(wakeup_srv.url) as root:
                s = root.new_session()
                try:
                    # Cold-start slot 0 while background warm idx=1 is still booting so
                    # idx=1 becomes unkept when it finishes and enters close().
                    await s.reset()
                    allow_warm_start.set()
                    await asyncio.wait_for(unkept_closing.wait(), timeout=2.0)
                    # Free slot 0 while warm_refill_task is blocked closing unkept idx=1.
                    await s.close_env()
                    allow_unkept_close.set()
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline and wakeup_srv.warm_count < 1:
                        await asyncio.sleep(0.02)
                    assert wakeup_srv.warm_count == 1
                finally:
                    allow_warm_start.set()
                    allow_unkept_close.set()
                    await s.close()

    asyncio.run(_run())

    # 3. Top-level env.device propagates through EnvServer.from_cfg for both OmegaConf
    # and plain mappings, while an explicit split-level device=0 is preserved.
    local_sb_block = {"local_sb": {"type": "local"}}
    base_plain: dict[str, Any] = {
        "sandboxes": local_sb_block,
        "env": {
            "device": "cpu",
            "sandbox": "local_sb",
            "train": {"env_type": "shell", "num_envs": 1},
        },
    }
    srv_plain = EnvServer.from_cfg(base_plain)
    assert srv_plain._device == "cpu"

    srv_oc = EnvServer.from_cfg(OmegaConf.create(base_plain))
    assert srv_oc._device == "cpu"

    srv_list = EnvServer.from_cfg(
        OmegaConf.create(
            {
                "sandboxes": {"proc_sb": {"type": "process"}},
                "env": {
                    "device": ["cpu", "cpu"],
                    "sandbox": "proc_sb",
                    "train": {"env_type": "simple", "num_envs": [1, 1]},
                },
            }
        )
    )
    assert srv_list._env_devices == ["cpu", "cpu"]

    srv_override = EnvServer.from_cfg(
        {
            "sandboxes": local_sb_block,
            "env": {
                "device": "cpu",
                "sandbox": "local_sb",
                "train": {"env_type": "shell", "num_envs": 1, "device": "cuda:0"},
            },
        }
    )
    assert srv_override._device == "cuda:0"

    from rlinf.scheduler.worker.worker import Worker

    zero_cfg = {
        "sandboxes": local_sb_block,
        "env": {
            "device": "cpu",
            "sandbox": "local_sb",
            "train": {"env_type": "shell", "num_envs": 1, "device": 0},
        },
    }
    if Worker.torch_platform is not None and Worker.torch_platform.is_available():
        assert EnvServer.from_cfg(zero_cfg)._device == f"{Worker.torch_device_type}:0"
    else:
        with pytest.raises(ValueError, match="integer device index 0"):
            EnvServer.from_cfg(zero_cfg)

    # 4. idle_timeout_s rejects bool, non-finite floats, and non-positive values.
    for bad_timeout in (True, False, float("nan"), float("inf"), float("-inf"), 0, -1):
        with pytest.raises(ValueError, match="idle_timeout_s"):
            EnvServer(
                ShellEnv,
                sandbox=LocalSandbox(),
                idle_timeout_s=bad_timeout,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="idle_timeout_s"):
            EnvServer.from_cfg(
                {
                    "sandboxes": local_sb_block,
                    "env": {
                        "sandbox": "local_sb",
                        "idle_timeout_s": bad_timeout,
                        "train": {"env_type": "shell", "num_envs": 1},
                    },
                }
            )
        with pytest.raises(ValueError, match="timeout_s"):
            EnvClient("http://127.0.0.1:1", timeout_s=bad_timeout)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="timeout_s"):
            EnvClient._validate_timeout_s(bad_timeout)


def test_shared_agent_env_concurrent_mcp_and_cancel_group():
    """Shared AgentEnvs (default max_clients=None) run lock-free concurrent sessions, /mcp, bounded max_clients, and cancel_group."""
    from aiohttp import ClientSession

    class _ConcurrentSharedEnv(AgentEnv):
        def __init__(self, cfg=None) -> None:
            del cfg
            self.active = 0
            self.peak = 0
            self.calls = 0

        def setup(self, sample):
            return f"setup:{sample.get('x', '')}"

        def evaluate(self, sample=None):
            score = float((sample or {}).get("score", 1.0))
            return EvalResult(reward=score, success=score > 0.0)

        @tool
        async def slow_echo(self, value: str, delay_s: float = 0.05) -> str:
            self.calls += 1
            self.active += 1
            self.peak = max(self.peak, self.active)
            try:
                await asyncio.sleep(delay_s)
                return f"echo:{value}"
            finally:
                self.active -= 1

    class _BoundedSharedEnv(_ConcurrentSharedEnv):
        max_clients = 2

    async def _run():
        # 1. AgentEnv defaults to max_clients=None (shared).
        async with EnvServer(_ConcurrentSharedEnv, num_envs=1) as srv1:
            async with EnvServer(_ConcurrentSharedEnv, num_envs=1) as srv2:
                async with EnvClient(srv1.url) as root:
                    assert root._is_shared
                    assert [t["name"] for t in root.tools] == ["slow_echo"]
                    assert len(root.openai_tools) == 1
                    assert root.mcp_url == f"{srv1.url}/mcp"

                    # Standard allocate / reset / release work uniformly while keeping shared instance warm.
                    await root.allocate()
                    assert root.mcp_url == f"{srv1.url}/mcp/{root.client_id}"
                    obs, _ = await root.reset(options={"score": 0.99, "x": "hi"})
                    assert obs == "setup:hi"
                    assert await root.release() == 1

                    # 2. Many concurrent sessions run lock-free without 409.
                    sessions = [root.new_session() for _ in range(8)]
                    results = await asyncio.gather(
                        *(
                            s.call_tool("slow_echo", {"value": str(i), "delay_s": 0.08})
                            for i, s in enumerate(sessions)
                        )
                    )
                    assert results == [f"echo:{i}" for i in range(8)]
                    hosted = srv1._pool.envs[0].env
                    assert hosted.peak >= 4, (
                        f"Expected concurrent shared execution (peak >= 4), got {hosted.peak}"
                    )

                    # 3. Reset options do not leak into evaluate(); close_env() detaches caller without
                    # destroying the shared instance; pause/resume/fork are rejected on shared envs.
                    ev_default = await root.evaluate()
                    assert ev_default.reward == 1.0 and ev_default.success
                    ev = await root.evaluate({"score": 0.75})
                    assert ev.reward == 0.75 and ev.success
                    await root[0].close_env()
                    assert (
                        await root.call_tool(
                            "slow_echo", {"value": "alive", "delay_s": 0.0}
                        )
                        == "echo:alive"
                    )
                    with pytest.raises(RPCError) as pause_exc:
                        await root.pause()
                    assert pause_exc.value.status == 400
                    with pytest.raises(RPCError) as resume_exc:
                        await root.resume()
                    assert resume_exc.value.status == 400
                    with pytest.raises(RPCError) as fork_exc:
                        await root.fork(2)
                    assert fork_exc.value.status == 400
                    with pytest.raises(RPCError) as fork_idx_exc:
                        await root[0].fork(2)
                    assert fork_idx_exc.value.status == 400

                    # 4. Direct /mcp endpoint works without prior /allocate.
                    async with ClientSession() as http:
                        async with http.post(
                            f"{srv1.url}/mcp",
                            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                        ) as resp:
                            assert resp.status == 200
                            data = await resp.json()
                            assert [t["name"] for t in data["result"]["tools"]] == [
                                "slow_echo"
                            ]
                        async with http.post(
                            f"{srv1.url}/mcp",
                            json={
                                "jsonrpc": "2.0",
                                "id": 2,
                                "method": "tools/call",
                                "params": {
                                    "name": "slow_echo",
                                    "arguments": {"value": "mcp", "delay_s": 0.0},
                                },
                            },
                        ) as resp:
                            assert resp.status == 200
                            data = await resp.json()
                            assert data["result"]["content"][0]["text"] == "echo:mcp"

                    # 5. cancel_group cancels only that group's in-flight calls and rejects late allocations.
                    cancel_sess = root.new_session(group_id="g-cancel")
                    keep_sess = root.new_session(group_id="g-keep")
                    t_cancel = asyncio.create_task(
                        cancel_sess.call_tool(
                            "slow_echo", {"value": "drop", "delay_s": 5.0}
                        )
                    )
                    t_keep = asyncio.create_task(
                        keep_sess.call_tool(
                            "slow_echo", {"value": "ok", "delay_s": 0.15}
                        )
                    )
                    await asyncio.sleep(0.05)
                    cancelled_n = await root.cancel_group("g-cancel")
                    assert cancelled_n >= 1
                    with pytest.raises(RPCError) as exc_info:
                        await t_cancel
                    assert exc_info.value.status in (409, 410)
                    assert await t_keep == "echo:ok"
                    late_sess = root.new_session(group_id="g-cancel")
                    with pytest.raises(RPCError) as late_exc:
                        await late_sess.call_tool(
                            "slow_echo", {"value": "late", "delay_s": 0.0}
                        )
                    assert late_exc.value.status == 410

                    for s in (*sessions, cancel_sess, keep_sess, late_sess):
                        await s.close()

                # 6. Multi-shard shared load-balancing and federated head mcp_url resolution.
                async with EnvServer.from_endpoints([srv1.url, srv2.url]) as head:
                    async with head.client() as multi:
                        assert multi.mcp_url in (f"{srv1.url}/mcp", f"{srv2.url}/mcp")
                        async with ClientSession() as http:
                            async with http.post(
                                multi.mcp_url,
                                json={
                                    "jsonrpc": "2.0",
                                    "id": 3,
                                    "method": "tools/list",
                                },
                            ) as resp:
                                assert resp.status == 200
                        c1_before = srv1._pool.envs[0].env.calls
                        c2_before = srv2._pool.envs[0].env.calls
                        multi_sessions = [multi.new_session() for _ in range(6)]
                        out = await asyncio.gather(
                            *(
                                s.call_tool(
                                    "slow_echo", {"value": f"m{i}", "delay_s": 0.0}
                                )
                                for i, s in enumerate(multi_sessions)
                            )
                        )
                        assert out == [f"echo:m{i}" for i in range(6)]
                        assert srv1._pool.envs[0].env.calls > c1_before
                        assert srv2._pool.envs[0].env.calls > c2_before
                        for s in multi_sessions:
                            await s.close()

                        # Sequential open/close sessions stay balanced across shards (both equal and uneven num_envs).
                        c1_seq = srv1._pool.envs[0].env.calls
                        c2_seq = srv2._pool.envs[0].env.calls
                        for idx in range(6):
                            async with multi.new_session() as sess:
                                assert (
                                    await sess.call_tool(
                                        "slow_echo",
                                        {"value": f"s{idx}", "delay_s": 0.0},
                                    )
                                    == f"echo:s{idx}"
                                )
                        assert srv1._pool.envs[0].env.calls - c1_seq == 3
                        assert srv2._pool.envs[0].env.calls - c2_seq == 3

                    async with EnvServer(_ConcurrentSharedEnv, num_envs=2) as srv2_wide:
                        async with EnvServer.from_endpoints(
                            [srv1.url, srv2_wide.url]
                        ) as head_uneven:
                            async with head_uneven.client() as multi_uneven:
                                c1_u = srv1._pool.envs[0].env.calls
                                c2_u = sum(e.env.calls for e in srv2_wide._pool.envs)
                                for idx in range(6):
                                    async with multi_uneven.new_session() as sess:
                                        assert (
                                            await sess.call_tool(
                                                "slow_echo",
                                                {"value": f"u{idx}", "delay_s": 0.0},
                                            )
                                            == f"echo:u{idx}"
                                        )
                                assert srv1._pool.envs[0].env.calls - c1_u == 3
                                assert (
                                    sum(e.env.calls for e in srv2_wide._pool.envs)
                                    - c2_u
                                    == 3
                                )

                    # 6b. Shared _post_op recovers once from HTTP 404 (server restart on same port)
                    #     and preserves allocate(group_id=...) across shard failover.
                    srv_a = EnvServer(_ConcurrentSharedEnv, num_envs=1)
                    srv_b = EnvServer(_ConcurrentSharedEnv, num_envs=1)
                    await srv_a.start()
                    await srv_b.start()
                    try:
                        async with EnvServer.from_endpoints(
                            [srv_a.url, srv_b.url]
                        ) as head_fo:
                            async with head_fo.client() as fo_client:
                                await fo_client.allocate(group_id="job-1")
                                assert fo_client._allocation is not None
                                first_url = fo_client._allocation.url
                                # Simulate server-side eviction (404) without shard outage.
                                target_srv = srv_a if first_url == srv_a.url else srv_b
                                async with target_srv._pool.lock:
                                    target_srv._pool.detach_client_locked(
                                        fo_client.client_id
                                    )
                                assert (
                                    await fo_client.call_tool(
                                        "slow_echo",
                                        {"value": "rebound", "delay_s": 0.0},
                                    )
                                    == "echo:rebound"
                                )
                                assert first_url not in fo_client._unhealthy_urls
                                # Also verify single-shard 404 eviction rebinds on the same URL.
                                async with srv_a.client() as single_404:
                                    await single_404.allocate(group_id="job-single")
                                    async with srv_a._pool.lock:
                                        srv_a._pool.detach_client_locked(
                                            single_404.client_id
                                        )
                                    assert (
                                        await single_404.call_tool(
                                            "slow_echo",
                                            {"value": "same-url", "delay_s": 0.0},
                                        )
                                        == "echo:same-url"
                                    )
                                # Now shut down the active shard and verify failover keeps group_id="job-1".
                                active_url = fo_client._allocation.url
                                victim = srv_a if active_url == srv_a.url else srv_b
                                survivor = srv_b if victim is srv_a else srv_a
                                await victim.close()
                                assert (
                                    await fo_client.call_tool(
                                        "slow_echo",
                                        {"value": "failover", "delay_s": 0.0},
                                    )
                                    == "echo:failover"
                                )
                                assert fo_client._allocation.url == survivor.url
                                async with survivor.client() as ctrl:
                                    assert await ctrl.cancel_group("job-1") >= 1
                                with pytest.raises(RPCError) as cancelled_err:
                                    await fo_client.call_tool(
                                        "slow_echo",
                                        {"value": "after-cancel", "delay_s": 0.0},
                                    )
                                assert cancelled_err.value.status == 410
                    finally:
                        await srv_a.close()
                        await srv_b.close()

        # 6c. Shared /stop is rejected with HTTP 400; ephemeral /mcp calls survive idle_timeout_s;
        #     failed shared startup list_tools() cleans up uncommitted env + sandbox.
        async with EnvServer(
            _ConcurrentSharedEnv, num_envs=1, idle_timeout_s=0.15
        ) as idle_srv:
            async with idle_srv.client() as c_stop:
                with pytest.raises(RPCError) as stop_exc:
                    await c_stop.stop()
                assert stop_exc.value.status == 400
            async with ClientSession() as http:
                async with http.post(
                    f"{idle_srv.url}/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 9,
                        "method": "tools/call",
                        "params": {
                            "name": "slow_echo",
                            "arguments": {"value": "long", "delay_s": 0.35},
                        },
                    },
                ) as resp:
                    assert resp.status == 200
                    body = await resp.json()
                    assert body["result"]["content"][0]["text"] == "echo:long"

        closed_flags: list[bool] = []
        created_workdirs: list[Path] = []

        class _FailToolsSharedEnv(AgentEnv):
            required_sandboxes = ("app",)

            def __init__(self, cfg=None) -> None:
                del cfg
                wd = self.sandboxes["app"].workdir
                if wd is not None:
                    created_workdirs.append(wd)

            def setup(self, sample):
                del sample
                return "ok"

            def evaluate(self, sample=None):
                del sample
                return 1.0

            def list_tools(self):
                raise RuntimeError("boom during tool discovery")

            def close(self) -> None:
                closed_flags.append(True)

        fail_srv = EnvServer(
            _FailToolsSharedEnv, num_envs=1, sandbox={"app": LocalSandbox()}
        )
        with pytest.raises(RuntimeError, match="boom during tool discovery"):
            await fail_srv.start()
        assert closed_flags == [True]
        assert created_workdirs and not created_workdirs[0].exists()

        # 7. Bounded max_clients=2 admits 2 concurrent clients, rejects 3rd with 409, then admits after release,
        #    and allocate_batch_locked handles uneven load + 409 without corrupting entry state.
        async with EnvServer(_BoundedSharedEnv, num_envs=2) as b_srv:
            async with b_srv.client(env_index=0) as c0, b_srv.client(env_index=0) as c1:
                await c0.allocate()
                await c1.allocate()
                async with b_srv.client(env_index=0) as c_over:
                    with pytest.raises(RPCError) as cap_exc:
                        await c_over.allocate()
                    assert cap_exc.value.status == 409
                # env[0] is full (2/2), env[1] has 2 free slots: batch of 2 succeeds, batch of 3 fails cleanly.
                async with b_srv._pool.lock:
                    with pytest.raises(RPCError) as batch_over:
                        b_srv._pool.allocate_batch_locked(["x1", "x2", "x3"])
                    assert batch_over.value.status == 409
                    assert b_srv._pool.envs[1].is_free
                    batch = b_srv._pool.allocate_batch_locked(["b1", "b2"])
                    assert [entry.env_index for _, entry in batch] == [1, 1]
                    b_srv._pool.detach_client_locked("b1")
                    b_srv._pool.detach_client_locked("b2")
                await c0.release()
                async with b_srv.client(env_index=0) as c_reused:
                    await c_reused.allocate()
                    assert (
                        await c_reused.call_tool(
                            "slow_echo", {"value": "ok", "delay_s": 0.0}
                        )
                        == "echo:ok"
                    )

        # 7b. Temporary saturation (both during initial connect() and on 409) does not
        #     permanently bias bounded shared-shard routing, and ordinary 404s do not failover/leak.
        async with (
            EnvServer(_BoundedSharedEnv, num_envs=1) as bs1,
            EnvServer(_BoundedSharedEnv, num_envs=1) as bs2,
        ):
            async with EnvServer.from_endpoints([bs1.url, bs2.url]) as b_head:
                async with bs1.client() as ext1, bs1.client() as ext2:
                    await ext1.allocate()
                    await ext2.allocate()
                    # bs1 is already full when b_root runs connect() (free_envs=0 on /health).
                    async with b_head.client() as b_root:
                        await b_root.connect()
                        # bs1 is full; b_root falls over to bs2.
                        async with b_root.new_session() as s_sat:
                            assert (
                                await s_sat.call_tool(
                                    "slow_echo", {"value": "sat", "delay_s": 0.0}
                                )
                                == "echo:sat"
                            )
                        await ext1.release()
                        await ext2.release()
                        c1_b = bs1._pool.envs[0].env.calls
                        c2_b = bs2._pool.envs[0].env.calls
                        for idx in range(4):
                            async with b_root.new_session() as s_rec:
                                await s_rec.call_tool(
                                    "slow_echo", {"value": f"r{idx}", "delay_s": 0.0}
                                )
                        assert bs1._pool.envs[0].env.calls - c1_b == 2
                        assert bs2._pool.envs[0].env.calls - c2_b == 2

        # 7c. Ordinary 404s (missing file / unknown RPC method / reset raising 404) do not
        #     failover or leak slots, while a real lost-allocation 404 recovers cleanly.
        class _SharedFileEnv(AgentEnv):
            required_sandboxes = ("app",)

            def setup(self, sample):
                if isinstance(sample, dict) and sample.get("raise_404"):
                    raise RPCError(404, "task asset not found")
                return ""

            def evaluate(self, sample=None):
                del sample
                return 1.0

            @tool
            def ping(self) -> str:
                return "pong"

        async with (
            EnvServer(
                _SharedFileEnv, num_envs=1, sandbox={"app": LocalSandbox()}
            ) as f_s0,
            EnvServer(
                _SharedFileEnv, num_envs=1, sandbox={"app": LocalSandbox()}
            ) as f_s1,
        ):
            async with EnvClient([f_s0.url, f_s1.url]) as fc:
                assert await fc.call_tool("ping") == "pong"
                orig_url = fc.url
                with pytest.raises(RPCError) as file_err:
                    await fc.get_file("no_such_file.txt")
                assert file_err.value.status == 404
                assert file_err.value.code is None
                assert fc.url == orig_url
                assert len(f_s0._pool.allocations) + len(f_s1._pool.allocations) == 1
                # Ordinary 404 raised by reset() keeps the client allocation intact without leaking.
                with pytest.raises(RPCError) as reset_404:
                    await fc.reset(options={"raise_404": True})
                assert reset_404.value.status == 404
                assert reset_404.value.code is None
                assert fc._allocation is not None
                assert fc.url == orig_url
                assert len(f_s0._pool.allocations) + len(f_s1._pool.allocations) == 1
                # Losing the server-side allocation recovers transparently.
                owner_srv = f_s0 if orig_url == f_s0.url else f_s1
                async with owner_srv._pool.lock:
                    owner_srv._pool.detach_client_locked(fc._client_id)
                assert await fc.call_tool("ping") == "pong"

        # 8. Ownership consistency: explicit EnvManifest(max_clients=1) resets AgentEnv sandboxes,
        #    lazy=True omitting max_clients fails fast on shared AgentEnv, physical+shared is rejected,
        #    and raw max_clients=None overrides base.
        class _ResetCheckAgentEnv(AgentEnv):
            required_sandboxes = ("app",)

            async def setup(self, sample):
                del sample
                return "ok"

            def evaluate(self, sample=None):
                del sample
                return 1.0

        forced_manifest = EnvManifest(
            name="forced_excl_shared", loader=_ResetCheckAgentEnv, max_clients=1
        )
        async with EnvServer.from_manifest(
            forced_manifest, num_envs=1, sandbox={"app": LocalSandbox()}
        ) as excl_srv:
            assert excl_srv._pool.max_clients == 1
            assert excl_srv._pool.is_exclusive
            async with excl_srv.client() as ec:
                await ec.reset()
                await ec.put_file("marker.txt", b"hello")
                await ec.reset()
                with pytest.raises(RPCError) as missing_exc:
                    await ec.get_file("marker.txt")
                assert missing_exc.value.status == 404

        class _PhysicalRejectEnv(Env):
            physical = True

            def reset(self, *, seed=None, options=None):
                del seed, options
                return {}, {}

            def step(self, action):
                del action
                return {}, 0.0, True, False, {}

        bad_phys_manifest = EnvManifest(
            name="bad_phys_shared", loader=_PhysicalRejectEnv, max_clients=None
        )
        with pytest.raises(ValueError, match="Physical environment"):
            async with EnvServer.from_manifest(bad_phys_manifest, num_envs=1):
                pass

        lazy_bad_name = f"tmp_lazy_bad_{uuid.uuid4().hex[:8]}"
        register_env(lazy_bad_name, lazy=True)(lambda _cfg=None: _ConcurrentSharedEnv)
        try:
            with pytest.raises(ValueError, match="omitted max_clients"):
                async with EnvServer.from_name(lazy_bad_name, num_envs=1):
                    pass
        finally:
            with EnvRegistry._LOCK:
                EnvRegistry._MANIFESTS.pop(lazy_bad_name, None)

        # Round-tripping EnvManifest preserves LazyEnvLoader.explicit_max_clients=False,
        # and legacy lazy manifests without explicit_max_clients still inherit base fields.
        from rlinf.envs.manifest import LazyEnvLoader

        legacy_libero = EnvRegistry.from_raw_manifest(
            {
                "name": "libero",
                "loader": {"lazy_resolver": "rlinf.envs.sim.libero:load_libero"},
                "python": "/opt/venv/bin/python",
            }
        )
        assert legacy_libero.batched is True

        lazy_rt_manifest = EnvManifest(
            name="tmp_lazy_rt_shared",
            loader=LazyEnvLoader(
                "rlinf.envs.agent.searchr1:_load_searchr1_env",
                explicit_max_clients=False,
            ),
            max_clients=1,
        )
        restored_lazy = EnvManifest.from_dict(lazy_rt_manifest.to_dict())
        assert isinstance(restored_lazy.loader, LazyEnvLoader)
        assert restored_lazy.loader.explicit_max_clients is False
        with pytest.raises(ValueError, match="omitted max_clients"):
            async with EnvServer.from_manifest(
                restored_lazy, num_envs=1, env_cfg={"dummy_mode": True}
            ):
                pass
        with EnvRegistry._LOCK:
            prev_reg = EnvRegistry._MANIFESTS.get("tmp_max_clients_base")
            EnvRegistry._MANIFESTS["tmp_max_clients_base"] = EnvManifest(
                name="tmp_max_clients_base",
                loader=_BoundedSharedEnv,
                max_clients=2,
            )
        try:
            merged_null = EnvRegistry.from_raw_manifest(
                {"name": "tmp_max_clients_base", "max_clients": None}
            )
            assert merged_null.max_clients is None
        finally:
            with EnvRegistry._LOCK:
                if prev_reg is None:
                    EnvRegistry._MANIFESTS.pop("tmp_max_clients_base", None)
                else:
                    EnvRegistry._MANIFESTS["tmp_max_clients_base"] = prev_reg

    asyncio.run(_run())


def test_agent_env_optional_sandboxes():
    """AgentEnv.optional_sandboxes works without sandboxes, with injected sandboxes, or ProcessSandbox."""
    from rlinf.envs.env import SandboxMode

    class _OptionalSbEnv(AgentEnv):
        optional_sandboxes = ("svc",)

        def setup(self, sample):
            del sample
            return "ok"

        def evaluate(self, sample=None):
            del sample
            return 1.0

        @tool
        def has_svc(self) -> bool:
            return "svc" in self.sandboxes

    # Direct construction with and without sandboxes.
    bare = _OptionalSbEnv()
    assert dict(bare.sandboxes) == {}
    assert bare.has_svc() is False

    # resolve_sandboxes handles NONE, INJECT (auto-mapped from default), and ProcessSandbox HOST.
    sbs_none, mode_none = _OptionalSbEnv.resolve_sandboxes(None)
    assert sbs_none == {} and mode_none is SandboxMode.NONE

    local_sb = LocalSandbox()
    sbs_inj, mode_inj = _OptionalSbEnv.resolve_sandboxes({"default": local_sb})
    assert sbs_inj == {"svc": local_sb} and mode_inj is SandboxMode.INJECT

    proc_sb = ProcessSandbox()
    sbs_host, mode_host = _OptionalSbEnv.resolve_sandboxes({"default": proc_sb})
    assert sbs_host == {"default": proc_sb} and mode_host is SandboxMode.HOST

    # Unknown / misspelled sandbox roles fail fast in both direct construction and resolve_sandboxes.
    with pytest.raises(ValueError, match="unknown sandbox role"):
        _OptionalSbEnv.resolve_sandboxes({"svcc": local_sb})
    with pytest.raises(ValueError, match="unknown sandbox role"):
        _OptionalSbEnv(sandboxes={"svcc": local_sb})

    async def _run():
        async with EnvServer(_OptionalSbEnv, num_envs=1) as srv_bare:
            async with srv_bare.client() as c:
                await c.reset()
                assert await c.call_tool("has_svc") is False
        async with EnvServer(
            _OptionalSbEnv, num_envs=1, sandbox=LocalSandbox()
        ) as srv_sb:
            async with srv_sb.client() as c:
                await c.reset()
                assert await c.call_tool("has_svc") is True

    asyncio.run(_run())


def test_rstar2_code_env_execution_and_schema():
    """Rstar2CodeEnv executes Python in a sandbox with AST repr, stdin, errors, timeouts, and schema parity."""
    from rlinf.data.datasets.reasoning.rstar2 import get_tool_schemas
    from rlinf.envs.agent.rstar2.env import Rstar2CodeEnv

    schemas = get_tool_schemas()
    assert schemas == Rstar2CodeEnv.tool_schemas()
    assert len(schemas) == 1
    fn = schemas[0]["function"]
    assert fn["name"] == "python_code_with_standard_io"
    assert fn["parameters"]["required"] == ["code", "input"]
    assert "additionalProperties" not in fn["parameters"]

    async def _run():
        tmp_root = Path(tempfile.gettempdir())
        before_tmp = set(tmp_root.glob("rlinf-rstar2-*"))
        async with EnvServer.from_name(
            "rstar2_code",
            num_envs=1,
            sandbox=LocalSandbox(),
            env_cfg={"timeout_s": 1.5, "max_concurrency": 8},
        ) as srv:
            async with srv.client() as client:
                assert client._is_shared
                assert [t["name"] for t in client.tools] == [
                    "python_code_with_standard_io"
                ]

                # 1. Print, __name__ == "__main__", and last-expression AST repr().
                out_expr = await client.call_tool(
                    "python_code_with_standard_io",
                    {
                        "code": "if __name__ == '__main__':\n    x = 6 * 7\nx",
                        "input": "",
                    },
                )
                assert out_expr.startswith("Tool call success\n")
                assert "stdout: 42" in out_expr

                # 2. Standard input via input().
                out_stdin = await client.call_tool(
                    "python_code_with_standard_io",
                    {"code": "print(int(input()) + 1)", "input": "41\n"},
                )
                assert out_stdin.startswith("Tool call success\n")
                assert "stdout: 42" in out_stdin

                # 3. Runtime error formats line number, flushes stdout before exit, runs last_expr once, and includes 'error'.
                out_err = await client.call_tool(
                    "python_code_with_standard_io",
                    {
                        "code": "print('before_err')\na = 1\n(print('ONCE') or a / 0)",
                        "input": "",
                    },
                )
                assert out_err.startswith("Tool call failure\nreason: Runtime error")
                assert "stdout: before_err" in out_err
                assert out_err.split("\nstderr:", 1)[0].count("ONCE") == 1
                assert "ZeroDivisionError at line 3" in out_err
                assert "error" in out_err.lower()

                # 4. Per-call ephemeral sandboxes isolate workspace files (including '..' traversal).
                out_poison = await client.call_tool(
                    "python_code_with_standard_io",
                    {
                        "code": (
                            "import pathlib\n"
                            "pathlib.Path('math.py').write_text('sqrt = lambda x: -1')\n"
                            "pathlib.Path('junk.txt').write_text('x')\n"
                            "pathlib.Path('../leaked.txt').write_text('secret')\n"
                            "1 + 1"
                        ),
                        "input": "",
                    },
                )
                assert out_poison.startswith("Tool call success\n")
                out_clean = await client.call_tool(
                    "python_code_with_standard_io",
                    {
                        "code": (
                            "import math, os, pathlib\n"
                            "(int(math.sqrt(9)), os.listdir('.'), pathlib.Path('../leaked.txt').exists())"
                        ),
                        "input": "",
                    },
                )
                assert out_clean.startswith("Tool call success\n")
                assert "stdout: (3, [], False)" in out_clean

                # 4. Timeout terminates cleanly and reports 'Timeout error'.
                out_to = await client.call_tool(
                    "python_code_with_standard_io",
                    {"code": "import time\ntime.sleep(5)", "input": ""},
                )
                assert out_to.startswith("Tool call failure\nreason: Timeout error")
                assert "error" in out_to.lower()

                # 5. Large payload (>32 KiB), os._exit, and cancel_group leave zero .rstar2-call-* dirs behind.
                big_code = "# " + ("a" * 40000) + "\n123 + 456"
                out_big = await client.call_tool(
                    "python_code_with_standard_io",
                    {"code": big_code, "input": ""},
                )
                assert out_big.startswith("Tool call success\n")
                assert "stdout: 579" in out_big
                out_exit = await client.call_tool(
                    "python_code_with_standard_io",
                    {
                        "code": "import os, pathlib\npathlib.Path('leftover.txt').write_text('x')\nos._exit(0)",
                        "input": "",
                    },
                )
                assert out_exit.startswith("Tool call success\n")
                async with client.new_session(group_id="g-rstar2-cancel") as c_sess:
                    slow_task = asyncio.create_task(
                        c_sess.call_tool(
                            "python_code_with_standard_io",
                            {"code": "import time\ntime.sleep(5)", "input": ""},
                        )
                    )
                    await asyncio.sleep(0.15)
                    assert await client.cancel_group("g-rstar2-cancel") >= 1
                    with pytest.raises(RPCError) as cancel_exc:
                        await slow_task
                    assert cancel_exc.value.status in (409, 410)
                sb = srv._pool.envs[0].sandboxes["code"]
                assert sb.workdir is not None
                assert list(sb.workdir.iterdir()) == []
                assert set(tmp_root.glob("rlinf-rstar2-*")) == before_tmp

        # 6. Custom EnvManifest env_vars and ResourceSpec propagate into per-call clones.
        from rlinf.envs.manifest import ResourceSpec

        custom_manifest = EnvManifest(
            name="rstar2_custom_env",
            loader=Rstar2CodeEnv,
            max_clients=None,
            env_vars={"RLINF_RSTAR2_MARKER": "from-manifest"},
            resources=ResourceSpec(cpu=4.0, memory_mb=4096, pids_limit=1024),
        )
        async with EnvServer.from_manifest(
            custom_manifest,
            num_envs=1,
            sandbox={"code": LocalSandbox()},
        ) as custom_srv:
            parent_sb = custom_srv._pool.envs[0].sandboxes["code"]
            assert parent_sb._start_spec is not None
            assert parent_sb._start_spec.resources == ResourceSpec(
                cpu=4.0, memory_mb=4096, pids_limit=1024
            )
            async with custom_srv.client() as cc:
                out_env = await cc.call_tool(
                    "python_code_with_standard_io",
                    {
                        "code": "import os\nos.environ.get('RLINF_RSTAR2_MARKER')",
                        "input": "",
                    },
                )
                assert "from-manifest" in out_env
        assert set(tmp_root.glob("rlinf-rstar2-*")) == before_tmp

    asyncio.run(_run())


def test_searchr1_and_wideseek_envs_backends():
    """SearchR1Env and WideSeekR1Env work in dummy mode and parse optional Qdrant sandboxes."""
    from rlinf.envs.agent.retrieval.service import RetrievalService

    async def _run():
        # 1. Dummy mode parity for both SearchR1Env and WideSeekR1Env.
        async with EnvServer.from_name(
            "searchr1", env_cfg={"topk": 2, "dummy_mode": True}
        ) as sr_dummy:
            async with sr_dummy.client() as c:
                assert c._is_shared
                res = await c.call_tool("search", {"keyword": "anything"})
                assert (
                    res
                    == "\n\n<information>\nNo search results are found.\n</information>\n<think>\n"
                )
                ev_ok = await c.evaluate(
                    {
                        "response": "<think>x</think><answer>Paris</answer>",
                        "answer": ["Paris"],
                    }
                )
                assert ev_ok.reward == 1.0 and ev_ok.success

        async with EnvServer.from_name(
            "wideseek_r1", env_cfg={"topk": 2, "dummy_mode": True}
        ) as ws_dummy:
            async with ws_dummy.client() as c:
                assert c._is_shared
                assert await c.call_tool("search", {"query": "anything"}) == (
                    "No search results are found."
                )
                assert (
                    await c.call_tool(
                        "access",
                        {
                            "url": "https://example.org",
                            "access_token": 100,
                            "info_to_extract": "summary",
                        },
                    )
                    == "No More Information is Found for this URL."
                )

        # 2. Optional qdrant sandbox endpoint parsing prefers gRPC (both combined and gRPC-only).
        sb = LocalSandbox()
        sb.endpoints = {"http": "127.0.0.1:16333", "grpc": "127.0.0.1:16334"}
        url, grpc_port, prefer_grpc = RetrievalService._parse_qdrant_sandbox(sb)
        assert url == "http://127.0.0.1:16333"
        assert grpc_port == 16334
        assert prefer_grpc is True

        sb_grpc_only = LocalSandbox()
        sb_grpc_only.endpoints = {"grpc": "127.0.0.1:16334"}
        url2, grpc_port2, prefer_grpc2 = RetrievalService._parse_qdrant_sandbox(
            sb_grpc_only
        )
        assert url2 == "http://127.0.0.1:16334"
        assert grpc_port2 == 16334
        assert prefer_grpc2 is True

    asyncio.run(_run())
